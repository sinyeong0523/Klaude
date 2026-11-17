import torch
import torch.nn.functional as F

from configs import PretrainConfig
from torch.utils.data import DataLoader

# 학습 설정값의 유효성 검증
def validate_config(config: PretrainConfig) -> None:
    batch_fields = (
        "train_batch_size",
        "eval_batch_size",
        "gradient_accumulation_steps",
    )

    for name in batch_fields:
        value = getattr(config, name)

        if type(value) is not int or value <= 0:
            raise ValueError(
                f"{name}은 1 이상의 정수여야 합니다. 현재 값: {value}"
            )

    if config.use_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("현재 CUDA 환경에서 BF16을 지원하지 않습니다.")

# Weight Decay 적용 여부를 구분하여 AdamW Optimizer 생성
def create_optimizer(
    model: torch.nn.Module,
    config: PretrainConfig,
) -> torch.optim.AdamW:
    if config.optimizer != "adamw":
        raise ValueError(f"지원하지 않는 Optimizer: {config.optimizer}")

    decay_params = []
    no_decay_params = []

    for param in model.parameters():
        if not param.requires_grad:
            continue

        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=config.adam_betas,
        eps=config.adam_eps,
    )

# 현재 학습 Step에 따른 WSD Learning Rate 계산
def get_learning_rate(
    step: int,
    total_steps: int,
    config: PretrainConfig,
) -> float:
    if total_steps < 2 or not 0 <= step < total_steps:
        raise ValueError("학습 Step 범위가 올바르지 않습니다.")

    warmup_steps = max(1, int(total_steps * config.warmup_ratio))
    decay_steps = max(1, int(total_steps * config.decay_ratio))

    if warmup_steps + decay_steps > total_steps:
        raise ValueError("Warmup과 Decay 구간의 합이 전체 Step을 초과합니다.")

    peak_lr = config.learning_rate

    # Warmup
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    # Stable
    decay_start = total_steps - decay_steps

    if step < decay_start:
        return peak_lr

    # Decay
    progress = (step - decay_start + 1) / decay_steps
    return peak_lr + (config.min_lr - peak_lr) * progress

# 다음 단어 예측을 위한 Cross Entropy Loss 계산
def compute_next_token_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    shift_logits = logits[:, :-1, :]    # 마지막 위치의 예측 제외
    shift_labels = labels[:, 1:]    # 첫 번째 토큰을 제외한 정답 선택   

    return F.cross_entropy(
        shift_logits.float().reshape(-1, shift_logits.size(-1)),    # Cross Entropy 입력 형태로 변환, Loss 계산에 FP32 사용
        shift_labels.reshape(-1),
        ignore_index=-100,
    )

# 여러 Batch의 Gradient를 누적하여 모델 파라미터 업데이트
def train_step(
    model: torch.nn.Module,
    batches: list[dict[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    config: PretrainConfig,
    step: int,
    total_steps: int,
) -> tuple[float, int]:
    if not batches:
        raise ValueError("학습할 배치가 없습니다.")

    model.train()
    device = next(model.parameters()).device

    # Batch별 유효 토큰 수 계산
    token_counts = [
        int((batch["labels"][:, 1:] != -100).sum().item())
        for batch in batches
    ]
    total_tokens = sum(token_counts)

    if total_tokens == 0:
        raise ValueError("Loss 계산에 사용할 유효 토큰이 없습니다.")

    # Learning Rate 설정
    lr = get_learning_rate(step, total_steps, config)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # Gradient 초기화
    optimizer.zero_grad(set_to_none=True)

    total_loss = torch.zeros((), device=device)

    # Batch별 Forward 및 Backward
    for batch, token_count in zip(batches, token_counts):
        if token_count == 0:
            continue

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        # BF16 Mixed Precision 기반 Forward 및 Loss 계산
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=config.use_bf16,
        ):
            logits, _ = model(input_ids, use_cache=False)
            loss = compute_next_token_loss(logits, labels)

        # 유효 토큰 수를 고려한 Gradient 누적
        (loss * token_count / total_tokens).backward()
        total_loss += loss.detach() * token_count

    # 누적 Gradient Clipping
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=config.max_grad_norm,
        error_if_nonfinite=True,
    )

    # 파라미터 업데이트
    optimizer.step()

    return (total_loss / total_tokens).item(), total_tokens

# DataLoader를 순회하며 Gradient Accumulation 기반 한 Epoch 학습
def train_one_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: PretrainConfig,
    total_steps: int,
) -> float:
    accumulation_steps = config.gradient_accumulation_steps

    if type(accumulation_steps) is not int or accumulation_steps < 1:
        raise ValueError(
            "Gradient Accumulation Step은 1 이상의 정수여야 합니다."
        )

    if type(total_steps) is not int or total_steps < 2:
        raise ValueError(
            "현재 WSD 설정에서는 전체 학습 Step이 2 이상이어야 합니다."
        )

    total_loss = 0.0
    total_tokens = 0
    optimizer_step = 0
    batches = []

    for batch in train_loader:
        batches.append(batch)

        if len(batches) < accumulation_steps:
            continue

        loss, token_count = train_step(
            model=model,
            batches=batches,
            optimizer=optimizer,
            config=config,
            step=optimizer_step,
            total_steps=total_steps,
        )

        total_loss += loss * token_count
        total_tokens += token_count
        optimizer_step += 1
        batches.clear()

        if optimizer_step >= total_steps:
            break

    # 마지막 남은 Batch 처리
    if batches and optimizer_step < total_steps:
        loss, token_count = train_step(
            model=model,
            batches=batches,
            optimizer=optimizer,
            config=config,
            step=optimizer_step,
            total_steps=total_steps,
        )

        total_loss += loss * token_count
        total_tokens += token_count
        optimizer_step += 1

    # 학습 완료 여부 확인
    if optimizer_step != total_steps:
        raise RuntimeError(
            f"계획한 학습 Step을 완료하지 못했습니다. "
            f"예상: {total_steps}, 실제: {optimizer_step}"
        )

    return total_loss / total_tokens

