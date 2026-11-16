
import torch

from configs import PretrainConfig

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
