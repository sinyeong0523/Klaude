import math
import logging

import torch
from torch.utils.data import DataLoader

from pathlib import Path
from checkpoints.checkpoint import load_checkpoint

from configs import PretrainConfig
from model.klaude_model import KlaudeGPT
from training.train import (
    compute_next_token_loss,
    create_optimizer,
    get_learning_rate,
    train_one_epoch,
    validate,
    validate_config,
)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )

    torch.manual_seed(42)

    # 실행 장치 및 BF16 지원 여부 확인
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    # 테스트용 학습 설정
    config = PretrainConfig(
        max_seq_len=16,
        train_batch_size=2,
        eval_batch_size=2,
        gradient_accumulation_steps=4,
        use_bf16=use_bf16,
        log_interval_steps=2,
        checkpoint_interval_steps=2,
    )

    validate_config(config)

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
        for _ in range(42)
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

    # 실제 Optimizer 업데이트 횟수 검증
    actual_steps = {
        int(state["step"].item())
        for state in optimizer.state.values()
        if "step" in state
    }

    assert actual_steps == {total_steps}, (
        f"Optimizer Step 불일치: {actual_steps}"
    )

    # FP32 모델 파라미터 유지 확인
    parameter_fp32 = all(
        param.dtype == torch.float32
        for param in model.parameters()
    )

    assert parameter_fp32, "모델 파라미터가 FP32가 아닙니다."

    # Gradient dtype 확인
    gradient_fp32 = all(
        param.grad is None or param.grad.dtype == torch.float32
        for param in model.parameters()
    )

    assert gradient_fp32, "Gradient dtype이 FP32가 아닙니다."

    # Loss 및 학습 결과 검증
    assert math.isfinite(loss_before), "학습 전 Loss가 유한하지 않습니다."
    assert math.isfinite(train_loss), "학습 중 Loss가 유한하지 않습니다."
    assert math.isfinite(loss_after), "학습 후 Loss가 유한하지 않습니다."

    assert parameters_updated, "모델 파라미터가 변경되지 않았습니다."
    assert gradients_created, "Gradient가 생성되지 않았습니다."

    # WSD Scheduler 결과 검증
    assert warmup_lr < stable_lr
    assert math.isclose(stable_lr, config.learning_rate)
    assert math.isclose(final_lr, config.min_lr, abs_tol=1e-10)

    # 테스트 결과 출력
    print(f"실행 장치: {device}")
    print(f"학습 Step 수: {total_steps}")
    print(f"학습 전 Loss: {loss_before:.4f}")
    print(f"학습 중 평균 Loss: {train_loss:.4f}")
    print(f"학습 후 Loss: {loss_after:.4f}")
    print(f"Gradient 생성: {gradients_created}")
    print(f"파라미터 업데이트: {parameters_updated}")
    print(f"BF16 사용 설정: {config.use_bf16}")
    print(f"예상 Optimizer Step: {total_steps}")
    print(f"실제 Optimizer Step: {actual_steps}")
    print(f"모델 파라미터 FP32 유지: {parameter_fp32}")
    print(f"Gradient FP32 유지: {gradient_fp32}")
    print("5단계 학습 최적화 통합 테스트 완료")

    # Validation Loss 계산 테스트
    val_loader = DataLoader(
        samples,
        batch_size=config.eval_batch_size,
        shuffle=False,
    )

    model.train()

    params_before_val = [
        param.detach().clone()
        for param in model.parameters()
    ]

    val_loss = validate(
        model=model,
        val_loader=val_loader,
        config=config,
    )

    # Validation 중 파라미터 변경 여부 확인
    params_unchanged = all(
        torch.equal(before, after)
        for before, after in zip(
            params_before_val, model.parameters()
        )
    )

    assert math.isfinite(val_loss), "Validation Loss가 유한하지 않습니다."
    assert params_unchanged, "Validation 중 모델 파라미터가 변경되었습니다."
    assert model.training, "Validation 이후 학습 모드가 복원되지 않았습니다."

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"모델 파라미터 유지: {params_unchanged}")
    print("6-1 Validation Loss 계산 테스트 완료")

    # Checkpoint 저장 결과 검증
    checkpoint_path = (
        Path(config.checkpoint_dir)
        / f"step_{total_steps:08d}.pt"
    )

    assert checkpoint_path.exists(), (
        "Checkpoint 파일이 생성되지 않았습니다."
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["global_step"] == total_steps
    assert checkpoint["total_steps"] == total_steps
    assert checkpoint["total_tokens"] == 630
    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint
    assert "config" in checkpoint

    print(f"Checkpoint 저장 경로: {checkpoint_path}")
    print("6-3 Checkpoint 저장 테스트 완료")

    # Checkpoint를 이용한 학습 재개 테스트
    resume_model = KlaudeGPT(
        pad_token_id=0,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_hidden_layers=2,
        rms_norm_eps=1e-6,
    ).to(device)

    resume_optimizer = create_optimizer(resume_model, config)

    resume_path = (
        Path(config.checkpoint_dir) / "step_00000004.pt"
    )

    # Step 4 Checkpoint 복원
    start_step, saved_total_steps, saved_tokens = load_checkpoint(
        model=resume_model,
        optimizer=resume_optimizer,
        config=config,
        path=resume_path,
    )

    assert start_step == 4
    assert saved_total_steps == total_steps
    assert saved_tokens == 480

    # Step 5부터 학습 재개
    resume_loss = train_one_epoch(
        model=resume_model,
        train_loader=train_loader,
        optimizer=resume_optimizer,
        config=config,
        total_steps=saved_total_steps,
        start_step=start_step,
        initial_tokens=saved_tokens,
    )

    # 재개 후 Optimizer Step 확인
    resume_steps = {
        int(state["step"].item())
        for state in resume_optimizer.state.values()
        if "step" in state
    }

    assert resume_steps == {total_steps}
    assert math.isfinite(resume_loss)

    print(f"재개 시작 Step: {start_step}")
    print(f"재개 후 Optimizer Step: {resume_steps}")
    print(f"재개 구간 학습 Loss: {resume_loss:.4f}")
    print("6-4 Checkpoint Resume 테스트 완료")


    # 중단 없는 학습과 Resume 학습의 최종 모델 상태 비교
    tolerance = (
        {"rtol": 0.0, "atol": 0.0}
        if device.type == "cpu"
        else {"rtol": 1e-4, "atol": 1e-5}
    )

    original_model_state = model.state_dict()
    resumed_model_state = resume_model.state_dict()

    assert original_model_state.keys() == resumed_model_state.keys(), (
        "모델 상태 항목이 일치하지 않습니다."
    )

    for name, original_tensor in original_model_state.items():
        torch.testing.assert_close(
            original_tensor,
            resumed_model_state[name],
            **tolerance,
            msg=f"모델 상태가 일치하지 않습니다: {name}",
        )

    # AdamW Optimizer 상태 비교
    original_optimizer_state = optimizer.state_dict()
    resumed_optimizer_state = resume_optimizer.state_dict()

    assert (
        original_optimizer_state["param_groups"]
        == resumed_optimizer_state["param_groups"]
    ), "Optimizer 파라미터 그룹이 일치하지 않습니다."

    assert (
        original_optimizer_state["state"].keys()
        == resumed_optimizer_state["state"].keys()
    ), "Optimizer 상태 항목이 일치하지 않습니다."

    for param_id, original_state in original_optimizer_state["state"].items():
        resumed_state = resumed_optimizer_state["state"][param_id]

        assert original_state.keys() == resumed_state.keys(), (
            f"Optimizer 상태 항목이 다릅니다: {param_id}"
        )

        for name, original_value in original_state.items():
            resumed_value = resumed_state[name]

            if isinstance(original_value, torch.Tensor):
                torch.testing.assert_close(
                    original_value,
                    resumed_value,
                    **tolerance,
                    msg=f"Optimizer 상태가 다릅니다: {param_id}, {name}",
                )
            else:
                assert original_value == resumed_value, (
                    f"Optimizer 상태가 다릅니다: {param_id}, {name}"
                )

    print("최종 모델 상태 비교: 일치")
    print("최종 Optimizer 상태 비교: 일치")
    print("6-5 Checkpoint Resume 정확성 검증 완료")


if __name__ == "__main__":
    main()