import logging
from itertools import islice
from time import perf_counter

import torch
import torch.nn.functional as F

from configs import PretrainConfig
from torch.utils.data import DataLoader

from pathlib import Path
from checkpoints.checkpoint import save_checkpoint

logger = logging.getLogger(__name__)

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

# 다음 토큰 예측을 위한 Cross Entropy Loss 계산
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

# 학습 및 재개를 수행하며 Logging과 Checkpoint 관리
def train_one_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: PretrainConfig,
    total_steps: int,
    start_step: int = 0,
    initial_tokens: int = 0,
) -> float:
    accumulation_steps = config.gradient_accumulation_steps
    log_interval = config.log_interval_steps

    if type(accumulation_steps) is not int or accumulation_steps < 1:
        raise ValueError(
            "Gradient Accumulation Step은 1 이상의 정수여야 합니다."
        )

    if type(total_steps) is not int or total_steps < 2:
        raise ValueError(
            "현재 WSD 설정에서는 전체 학습 Step이 2 이상이어야 합니다."
        )

    if type(log_interval) is not int or log_interval < 1:
        raise ValueError(
            "Logging 주기는 1 이상의 정수여야 합니다."
        )

    if (
        type(config.checkpoint_interval_steps) is not int
        or config.checkpoint_interval_steps < 1
    ):
        raise ValueError(
            "Checkpoint 저장 주기는 1 이상의 정수여야 합니다."
        )

    # 학습 재개 정보 검증
    if type(start_step) is not int or not 0 <= start_step < total_steps:
        raise ValueError("학습 시작 Step이 올바르지 않습니다.")

    if type(initial_tokens) is not int or initial_tokens < 0:
        raise ValueError("초기 누적 토큰 수가 올바르지 않습니다.")

    device = next(model.parameters()).device
    data_iterator = iter(train_loader)

    # 완료한 Step에 해당하는 Batch 건너뛰기
    skip_batches = start_step * accumulation_steps

    for _ in range(skip_batches):
        try:
            next(data_iterator)
        except StopIteration:
            raise RuntimeError(
                "학습 재개 위치에 도달하기 전에 데이터가 소진되었습니다."
            ) from None

    total_loss = 0.0
    total_tokens = initial_tokens

    interval_loss = 0.0
    interval_tokens = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    interval_start = perf_counter()

    for optimizer_step in range(start_step, total_steps):
        # Gradient Accumulation을 위한 Batch 수집
        batches = list(islice(data_iterator, accumulation_steps))

        if not batches:
            raise RuntimeError(
                "계획한 학습 Step을 완료하기 전에 데이터가 소진되었습니다."
            )

        # 모델 학습 및 파라미터 업데이트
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

        interval_loss += loss * token_count
        interval_tokens += token_count

        current_step = optimizer_step + 1

        # 지정된 Step마다 학습 상태 기록
        if (
            current_step % log_interval == 0
            or current_step == total_steps
        ):
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            elapsed = perf_counter() - interval_start

            avg_loss = interval_loss / interval_tokens
            tokens_per_sec = interval_tokens / max(elapsed, 1e-9)
            lr = optimizer.param_groups[0]["lr"]

            logger.info(
                "학습 Step: %d/%d | 학습 Loss: %.4f | "
                "학습률: %.2e | 토큰/초: %.0f | 누적 토큰: %d",
                current_step,
                total_steps,
                avg_loss,
                lr,
                tokens_per_sec,
                total_tokens,
            )

            # 다음 Logging 구간 초기화
            interval_loss = 0.0
            interval_tokens = 0
            interval_start = perf_counter()

        # 지정된 Step마다 checkpoint 저장
        if (
            current_step % config.checkpoint_interval_steps == 0
            or current_step == total_steps
        ):
            checkpoint_path = (
                Path(config.checkpoint_dir)
                / f"step_{current_step:08d}.pt"
            )

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                config=config,
                global_step=current_step,
                total_steps=total_steps,
                total_tokens=total_tokens,
                path=checkpoint_path,
            )

            logger.info(
                "Checkpoint 저장 완료: %s",
                checkpoint_path,
            )

    # 이번 실행에서 처리한 토큰 기준 평균 Loss
    processed_tokens = total_tokens - initial_tokens

    if processed_tokens == 0:
        raise ValueError("이번 실행에서 처리된 학습 토큰이 없습니다.")
    
    return total_loss / processed_tokens

# Validation 데이터에 대한 평균 Loss 계산
@torch.inference_mode()
def validate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    config: PretrainConfig,
) -> float:
    was_training = model.training
    model.eval()

    device = next(model.parameters()).device
    total_loss = 0.0
    total_tokens = 0

    try:
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            # 유효 토큰 수 계산
            token_count = int(
                (labels[:, 1:] != -100).sum().item()
            )

            if token_count == 0:
                continue

            # BF16 Mixed Precision 기반 Forward 및 Loss 계산
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=config.use_bf16,
            ):
                logits, _ = model(input_ids, use_cache=False)
                loss = compute_next_token_loss(logits, labels)

            total_loss += loss.item() * token_count
            total_tokens += token_count

    finally:
        # Validation 이전 모델 모드 복원
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError(
            "Validation 데이터에 유효한 토큰이 없습니다."
        )

    return total_loss / total_tokens