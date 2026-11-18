import os
from dataclasses import asdict
from pathlib import Path

import torch

from configs import PretrainConfig

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: PretrainConfig,
    global_step: int,
    total_steps: int,
    total_tokens: int,
    path: str | Path,
) -> None:
    if not 0 <= global_step <= total_steps:
        raise ValueError("저장할 학습 Step이 올바르지 않습니다.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_step": global_step,
        "total_steps": total_steps,
        "total_tokens": total_tokens,
        "config": asdict(config),
    }

    temp_path = path.with_name(path.name + ".tmp")

    torch.save(checkpoint, temp_path)
    os.replace(temp_path, path)

def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: PretrainConfig,
    path: str | Path,
) -> tuple[int, int, int]:
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint 파일을 찾을 수 없습니다: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    config_fields = (
        "max_seq_len",
        "train_batch_size",
        "gradient_accumulation_steps",
        "optimizer",
        "learning_rate",
        "adam_betas",
        "adam_eps",
        "weight_decay",
        "lr_scheduler",
        "warmup_ratio",
        "decay_ratio",
        "min_lr",
        "use_bf16",
    )

    saved_config = checkpoint["config"]

    for name in config_fields:
        if getattr(config, name) != saved_config[name]:
            raise ValueError(
                f"Checkpoint와 현재 학습 설정이 다릅니다: {name}"
            )

    global_step = checkpoint["global_step"]
    total_steps = checkpoint["total_steps"]
    total_tokens = checkpoint["total_tokens"]

    if not 0 <= global_step <= total_steps:
        raise ValueError("Checkpoint의 학습 Step이 올바르지 않습니다.")

    if total_tokens < 0:
        raise ValueError("Checkpoint의 누적 토큰 수가 올바르지 않습니다.")

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return global_step, total_steps, total_tokens