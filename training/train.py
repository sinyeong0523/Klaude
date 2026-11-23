import logging
from itertools import islice
from time import perf_counter

import torch
import torch.nn.functional as F

import random
import numpy as np

from math import ceil
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Subset

from configs import (
    PretrainConfig,
    ModelConfig,
    TokenizerConfig,
    PretrainDatasetConfig,
)
from data.dataloader import new_dataloaders
from model.klaude_model import KlaudeGPT

from pathlib import Path
from checkpoints.checkpoint import save_checkpoint, load_checkpoint

logger = logging.getLogger(__name__)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_logging(log_path: str = "runs/pretrain.log") -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(path, encoding="utf-8"),
        ],
        force=True,
    )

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

    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    decay_start = total_steps - decay_steps

    if step < decay_start:
        return peak_lr

    progress = (step - decay_start + 1) / decay_steps
    return peak_lr + (config.min_lr - peak_lr) * progress

def compute_next_token_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    return F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100
    )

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

    token_counts = [
        int((batch["label_ids"] != -100).sum().item())
        for batch in batches
    ]
    total_tokens = sum(token_counts)

    if total_tokens == 0:
        raise ValueError("Loss 계산에 사용할 유효 토큰이 없습니다.")

    lr = get_learning_rate(step, total_steps, config)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    optimizer.zero_grad(set_to_none=True)

    total_loss = torch.zeros((), device=device)

    for batch, token_count in zip(batches, token_counts):
        if token_count == 0:
            continue

        input_ids = batch["input_ids"].to(device)
        labels = batch["label_ids"].to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=config.use_bf16,
        ):
            logits, _ = model(input_ids, use_cache=False)
            loss = compute_next_token_loss(logits, labels)

        (loss * token_count / total_tokens).backward()
        total_loss += loss.detach() * token_count

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=config.max_grad_norm,
        error_if_nonfinite=True,
    )

    optimizer.step()

    return (total_loss / total_tokens).item(), total_tokens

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

    if type(start_step) is not int or not 0 <= start_step < total_steps:
        raise ValueError("학습 시작 Step이 올바르지 않습니다.")

    if type(initial_tokens) is not int or initial_tokens < 0:
        raise ValueError("초기 누적 토큰 수가 올바르지 않습니다.")

    device = next(model.parameters()).device

    dataset_size = len(train_loader.dataset)

    sample_offset = (
        start_step
        * accumulation_steps
        * config.train_batch_size
    )

    if sample_offset >= dataset_size:
        raise ValueError("학습 재개 위치가 Dataset 범위를 초과했습니다.")

    generator = torch.Generator().manual_seed(config.seed)
    indices = torch.randperm(
        dataset_size,
        generator=generator,
    ).tolist()

    remaining_data = Subset(
        train_loader.dataset,
        indices[sample_offset:],
    )

    resume_loader = DataLoader(
        remaining_data,
        batch_size=config.train_batch_size,
        shuffle=False,
        collate_fn=train_loader.collate_fn,
        num_workers=config.num_workers,
        pin_memory=train_loader.pin_memory,
        generator=torch.Generator().manual_seed(config.seed),
    )

    data_iterator = iter(resume_loader)

    total_loss = 0.0
    total_tokens = initial_tokens

    interval_loss = 0.0
    interval_tokens = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    interval_start = perf_counter()

    for optimizer_step in range(start_step, total_steps):
        batches = list(islice(data_iterator, accumulation_steps))

        if not batches:
            raise RuntimeError(
                "계획한 학습 Step을 완료하기 전에 데이터가 소진되었습니다."
            )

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

            interval_loss = 0.0
            interval_tokens = 0
            interval_start = perf_counter()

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

            checkpoint_files = sorted(
                Path(config.checkpoint_dir).glob("step_*.pt")
            )

            for old_checkpoint in checkpoint_files[:-3]:
                old_checkpoint.unlink()
                logger.info(
                    "이전 Checkpoint 삭제: %s",
                    old_checkpoint,
                )

    processed_tokens = total_tokens - initial_tokens

    if processed_tokens == 0:
        raise ValueError("이번 실행에서 처리된 학습 토큰이 없습니다.")
    
    return total_loss / processed_tokens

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
            labels = batch["label_ids"].to(device)

            token_count = int(
                (labels != -100).sum().item()
            )

            if token_count == 0:
                continue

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
        model.train(was_training)

    if total_tokens == 0:
        raise ValueError(
            "Validation 데이터에 유효한 토큰이 없습니다."
        )

    return total_loss / total_tokens

if __name__ == "__main__":
    config = PretrainConfig()
    model_config = ModelConfig()
    tokenizer_config = TokenizerConfig()
    dataset_config = PretrainDatasetConfig()

    set_seed(config.seed)
    setup_logging()
    validate_config(config)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 사용할 수 없습니다.")

    device = torch.device("cuda")

    tokenizer = Tokenizer.from_file(tokenizer_config.tokenizer_path)
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)

    if vocab_size != model_config.vocab_size:
        raise ValueError("Tokenizer와 Model의 Vocabulary 크기가 다릅니다.")

    pad_token_id = tokenizer.token_to_id(tokenizer_config.pad_token)

    if pad_token_id is None:
        raise ValueError("PAD Token ID를 찾을 수 없습니다.")

    train_loader, val_loader = new_dataloaders(
        dataset_config,
        tokenizer_config,
        config,
    )

    model = KlaudeGPT(
        pad_token_id=pad_token_id,
        vocab_size=model_config.vocab_size,
        hidden_size=model_config.hidden_size,
        intermediate_size=model_config.intermediate_size,
        num_attention_heads=model_config.num_attention_heads,
        num_hidden_layers=model_config.num_hidden_layers,
        rms_norm_eps=model_config.rms_norm_eps,
    ).to(device)

    optimizer = create_optimizer(model, config)

    total_steps = ceil(
        len(train_loader) / config.gradient_accumulation_steps
    )

    if config.num_epochs != 1:
        raise ValueError("현재 실행 코드는 1 Epoch만 지원합니다.")

    test_steps = None

    if test_steps is not None:
        total_steps = min(total_steps, test_steps)
    
    resume_checkpoint = None

    start_step = 0
    initial_tokens = 0

    if resume_checkpoint is not None:
        start_step, saved_total_steps, initial_tokens = load_checkpoint(
            model=model,
            optimizer=optimizer,
            config=config,
            path=resume_checkpoint,
        )

        if saved_total_steps != total_steps:
            raise ValueError(
                "Checkpoint와 현재 전체 학습 Step이 다릅니다."
            )

        if start_step >= total_steps:
            raise ValueError("이미 학습이 완료된 Checkpoint입니다.")

        logger.info(
            "Checkpoint 복원 완료 | Step: %d/%d | 누적 토큰: %d",
            start_step,
            total_steps,
            initial_tokens,
        )

    logger.info(
        "학습 시작 | Seed: %d | Total Steps: %d",
        config.seed,
        total_steps,
    )

    train_loss = train_one_epoch(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        config=config,
        total_steps=total_steps,
        start_step=start_step,
        initial_tokens=initial_tokens,
    )

    logger.info("학습 완료 | Train Loss: %.4f", train_loss)

    if test_steps is None:
        val_loss = validate(model, val_loader, config)
        logger.info("Validation Loss: %.4f", val_loss)