import math

import torch
from torch.utils.data import DataLoader

from configs import PretrainConfig
from model.klaude_model import KlaudeGPT
from training.train import (
    compute_next_token_loss,
    create_optimizer,
    get_learning_rate,
    train_one_epoch,
    validate_config,
)


def main() -> None:
    torch.manual_seed(42)

    # 테스트용 학습 설정
    config = PretrainConfig(
        max_seq_len=16,
        train_batch_size=2,
        eval_batch_size=2,
        gradient_accumulation_steps=4,
        use_bf16=False,
    )

    validate_config(config)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 작은 KlaudeGPT 모델 생성
    model = KlaudeGPT(
        pad_token_id=0,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_hidden_layers=2,
        rms_norm_eps=1e-6,
    ).to(device)

    # 임시 데이터 생성
    tokens = torch.arange(1, 17, dtype=torch.long)

    samples = [
        {
            "input_ids": tokens.clone(),
            "labels": tokens.clone(),
        }
        for _ in range(40)
    ]

    train_loader = DataLoader(
        samples,
        batch_size=config.train_batch_size,
        shuffle=False,
    )

    optimizer = create_optimizer(model, config)
    total_steps = math.ceil(
        len(train_loader) / config.gradient_accumulation_steps
    )

    # 학습 전 Loss 및 파라미터 저장
    model.eval()

    with torch.no_grad():
        logits, _ = model(
            tokens.unsqueeze(0).to(device),
            use_cache=False,
        )
        loss_before = compute_next_token_loss(
            logits,
            tokens.unsqueeze(0).to(device),
        ).item()

    params_before = [
        param.detach().clone()
        for param in model.parameters()
    ]

    # 한 Epoch 학습
    train_loss = train_one_epoch(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        config=config,
        total_steps=total_steps,
    )

    # 학습 후 Loss 계산
    model.eval()

    with torch.no_grad():
        logits, _ = model(
            tokens.unsqueeze(0).to(device),
            use_cache=False,
        )
        loss_after = compute_next_token_loss(
            logits,
            tokens.unsqueeze(0).to(device),
        ).item()

    # 모델 파라미터 변경 여부
    parameters_updated = any(
        not torch.equal(before, after)
        for before, after in zip(
            params_before, model.parameters()
        )
    )

    # Gradient 생성 여부
    gradients_created = any(
        param.grad is not None
        for param in model.parameters()
    )

    # WSD Scheduler 검증
    warmup_lr = get_learning_rate(0, 1000, config)
    stable_lr = get_learning_rate(10, 1000, config)
    final_lr = get_learning_rate(999, 1000, config)

    assert math.isfinite(train_loss)
    assert parameters_updated
    assert gradients_created
    assert warmup_lr < stable_lr
    assert math.isclose(stable_lr, config.learning_rate)
    assert math.isclose(final_lr, config.min_lr, abs_tol=1e-10)

    print(f"실행 장치: {device}")
    print(f"학습 Step 수: {total_steps}")
    print(f"학습 전 Loss: {loss_before:.4f}")
    print(f"학습 중 평균 Loss: {train_loss:.4f}")
    print(f"학습 후 Loss: {loss_after:.4f}")
    print(f"Gradient 생성: {gradients_created}")
    print(f"파라미터 업데이트: {parameters_updated}")
    print("기본 학습 루프 검증 완료")


if __name__ == "__main__":
    main()