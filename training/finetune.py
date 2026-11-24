import torch
from tokenizers import Tokenizer

import os
from dataclasses import asdict
from pathlib import Path

import torch.nn.functional as F

import logging
from itertools import islice

from data.dataloader import new_finetune_dataloaders
from training.train import set_seed, setup_logging

from data.dataloader import ANSWER_OPTIONS

from configs import (
    FinetuneConfig,
    ModelConfig,
    TokenizerConfig,
)


from model.klaude_model import KlaudeGPT


def load_pretrained_model(config, model_config, tokenizer_config):
    tokenizer = Tokenizer.from_file(
        tokenizer_config.tokenizer_path
    )
    pad_id = tokenizer.token_to_id(tokenizer_config.pad_token)

    model = KlaudeGPT(
        pad_token_id=pad_id,
        vocab_size=model_config.vocab_size,
        hidden_size=model_config.hidden_size,
        intermediate_size=model_config.intermediate_size,
        num_attention_heads=model_config.num_attention_heads,
        num_hidden_layers=model_config.num_hidden_layers,
        rms_norm_eps=model_config.rms_norm_eps,
    )

    checkpoint = torch.load(
        config.pretrained_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint

    return model, tokenizer

def finetune_step(model, batches, optimizer, config, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_answers = sum(
        (batch["label_ids"] != -100).sum().item()
        for batch in batches
    )
    total_loss = 0.0

    for batch in batches:
        input_ids = batch["input_ids"].to(device)
        labels = batch["label_ids"].to(device)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=config.use_bf16 and device.type == "cuda",
        ):
            logits, _ = model(input_ids, use_cache=False)

            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )

        (loss / total_answers).backward()
        total_loss += loss.detach().item()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        config.max_grad_norm,
    )
    optimizer.step()

    return total_loss / total_answers

@torch.inference_mode()
def evaluate_finetune(model, valid_loader, tokenizer, config, device):
    model.eval()

    answer_ids = [
        tokenizer.encode(answer, add_special_tokens=False).ids[0]
        for answer in ANSWER_OPTIONS
    ]

    total_loss = 0.0
    total_correct = 0
    total_answers = 0

    for batch in valid_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["label_ids"].to(device)
        lengths = batch["lengths"].to(device)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=config.use_bf16 and device.type == "cuda",
        ):
            logits, _ = model(input_ids, use_cache=False)

        batch_indices = torch.arange(
            input_ids.size(0), device=device
        )
        answer_logits = logits[
            batch_indices, lengths - 1
        ].float()
        targets = labels[batch_indices, lengths - 1]

        total_loss += F.cross_entropy(
            answer_logits,
            targets,
            reduction="sum",
        ).item()

        choice_scores = answer_logits[:, answer_ids]
        predicted_choices = choice_scores.argmax(dim=-1)

        candidate_ids = torch.tensor(answer_ids, device=device)
        predictions = candidate_ids[predicted_choices]

        total_correct += (predictions == targets).sum().item()
        total_answers += targets.numel()

    return (
        total_loss / total_answers,
        total_correct / total_answers,
    )

def save_finetune_checkpoint(
    model,
    config,
    global_step,
    valid_loss,
    valid_accuracy,
    path,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "global_step": global_step,
        "stage": "finetune",
        "config": asdict(config),
        "validation_loss": valid_loss,
        "validation_accuracy": valid_accuracy,
    }

    temp_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, path)

def main():
    config = FinetuneConfig()
    model_config = ModelConfig()
    tokenizer_config = TokenizerConfig()

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    set_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    setup_logging(config.log_path)
    logger = logging.getLogger(__name__)
    device = torch.device("cuda")

    train_loader, valid_loader = new_finetune_dataloaders(
        tokenizer_config=tokenizer_config,
        train_batch_size=config.train_batch_size,
        eval_batch_size=config.eval_batch_size,
        max_seq_len=config.max_seq_len,
        valid_ratio=config.valid_ratio,
        seed=config.seed,
    )

    model, tokenizer = load_pretrained_model(
        config, model_config, tokenizer_config
    )
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    logger.info("파인튜닝 설정: %s", asdict(config))
    logger.info(
        "학습 데이터: %d개 | 검증 데이터: %d개",
        len(train_loader.dataset),
        len(valid_loader.dataset),
    )

    baseline_loss, baseline_accuracy = evaluate_finetune(
        model, valid_loader, tokenizer, config, device
    )
    logger.info(
        "파인튜닝 전 | 검증 Loss: %.4f | 정답률: %.2f%%",
        baseline_loss,
        baseline_accuracy * 100,
    )

    global_step = 0
    best_accuracy = -1.0
    best_loss = float("inf")
    best_path = Path(config.checkpoint_dir) / "best.pt"

    for epoch in range(config.num_epochs):
        data_iterator = iter(train_loader)
        epoch_loss = 0.0
        epoch_examples = 0

        while True:
            batches = list(
                islice(
                    data_iterator,
                    config.gradient_accumulation_steps,
                )
            )
            if not batches:
                break

            loss = finetune_step(
                model, batches, optimizer, config, device
            )

            batch_examples = sum(
                batch["input_ids"].size(0)
                for batch in batches
            )
            epoch_loss += loss * batch_examples
            epoch_examples += batch_examples
            global_step += 1

            if (
                global_step == 1
                or global_step % config.log_interval_steps == 0
            ):
                logger.info(
                    "Epoch: %d/%d | Step: %d | 학습 Loss: %.4f",
                    epoch + 1,
                    config.num_epochs,
                    global_step,
                    loss,
                )

        valid_loss, valid_accuracy = evaluate_finetune(
            model, valid_loader, tokenizer, config, device
        )

        logger.info(
            "Epoch: %d 완료 | 학습 Loss: %.4f"
            " | 검증 Loss: %.4f | 정답률: %.2f%%",
            epoch + 1,
            epoch_loss / epoch_examples,
            valid_loss,
            valid_accuracy * 100,
        )

        save_finetune_checkpoint(
            model,
            config,
            global_step,
            valid_loss,
            valid_accuracy,
            Path(config.checkpoint_dir) / "last.pt",
        )

        if (
            valid_accuracy > best_accuracy
            or (
                valid_accuracy == best_accuracy
                and valid_loss < best_loss
            )
        ):
            best_accuracy = valid_accuracy
            best_loss = valid_loss

            save_finetune_checkpoint(
                model,
                config,
                global_step,
                valid_loss,
                valid_accuracy,
                best_path,
            )
            logger.info("최고 성능 체크포인트 저장: %s", best_path)

    best_checkpoint = torch.load(
        best_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(best_checkpoint["model_state_dict"])
    best_step = best_checkpoint["global_step"]
    del best_checkpoint

    save_finetune_checkpoint(
        model,
        config,
        best_step,
        best_loss,
        best_accuracy,
        config.final_checkpoint,
    )

    logger.info(
        "파인튜닝 완료 | 초기 정답률: %.2f%%"
        " | 최고 정답률: %.2f%% | 최종 모델: %s",
        baseline_accuracy * 100,
        best_accuracy * 100,
        config.final_checkpoint,
    )


if __name__ == "__main__":
    main()