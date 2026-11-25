#!/usr/bin/env bash
# ==============================================================================
# KlaudeGPT 추론 실행 스크립트 (inference.py 래퍼)
#
# [inference.py CLI Arguments 목록 및 역할]
#   --checkpoint         (str, 기본: "auto")
#                        로드할 체크포인트(.pt) 경로 ("auto"면 checkpoint_dir 최신 파일 자동 선택)

#   --prompt             (str, 기본: "The history of artificial intelligence began in")
#                        단일 입력 프롬프트 문자열 (--prompt_file 미지정 시 사용)

#   --prompt_file        (str, 기본: "")
#                        다중 프롬프트 평가 파일 경로 (.txt 또는 .jsonl)

#   --output_file        (str, 기본: "runs/generated_outputs.jsonl")
#                        생성 결과 저장 경로 (.jsonl 또는 .txt, 빈 문자열 ""이면 파일 미저장)

#   --use_chat_template  (flag, 기본: False)
#                        플래그 지정 시 구분 토큰이 없는 입력에 시스템 프롬프트와 Chat 템플릿 자동 적용

#   --system_prompt      (str, 기본: "You are a helpful assistant.")
#                        Chat Template 활성화 시 사용할 기본 시스템 프롬프트

#   --start_token        (str, 기본: "[UNUSED_0]")
#                        Chat Template 각 턴(role)의 시작 스페셜 토큰

#   --end_token          (str, 기본: "[UNUSED_1]")
#                        Chat Template 각 턴(content)의 종료 스페셜 토큰

#   --max_new_tokens     (int, 기본: 256)
#                        새로 생성할 최대 토큰 수 (1 이상의 정수)

#   --temperature        (float, 기본: 0.7)
#                        샘플링 온도 (0.0 이하이면 확률이 가장 높은 토큰만 고르는 Greedy 선택)

#   --top_k              (int, 기본: 50)
#                        상위 k개 후보 토큰만 남기는 필터링 개수 (0이면 비활성화)

#   --top_p              (float, 기본: 0.9)
#                        누적 확률 p 이하의 토큰만 남기는 Nucleus 샘플링 임계값

#   --repetition_penalty (float, 기본: 1.1)
#                        이미 등장한 토큰의 재등장을 억제하는 페널티 (1.0이면 미적용, 0 초과 실수)

#   --extra_stop_tokens  (list[str], 기본: [])
#                        기본 종료 토큰([EOS], end_token) 외에 추가로 생성을 멈출 스페셜 토큰 목록

#   --seed               (int, 기본: 42)
#                        생성 결과 재현을 위한 난수 고정 시드 값
# ==============================================================================

set -euo pipefail

# 어느 디렉토리에서 실행하든 프로젝트 루트로 이동하여 모듈 import 경로 보호
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="${PYTHONPATH:-}:."

MODE="${1:-base}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$MODE" in
  base)
    # 1. Pretraining(Base) 모델 문장 이어쓰기 테스트
    python inference/inference.py \
      --checkpoint "auto" \
      --output_file "runs/eval_base.jsonl" \
      --temperature 0.7 \
      --top_k 50 \
      --top_p 0.9 \
      --repetition_penalty 1.1 \
      "$@"
    ;;


  greedy-test)
    # 2. 디버깅용 결정론적(Greedy) 생성 테스트 (PretrainConfig.checkpoint_dir의 최신 step 자동 로드)
    python inference/inference.py \
      --checkpoint "auto" \
      --output_file "runs/eval_greedy_test.jsonl" \
      --temperature 0.0 \
      --repetition_penalty 1.0 \
      --max_new_tokens 128 \
      "$@"
    ;;

  sft-test-best)
    # 3. SFT 객관식 문제 테스트 (best.pt)
    python inference/inference.py \
      --prompt_file "runs/prompt_example/prompt_example.jsonl" \
      --checkpoint "checkpoints/finetune/best.pt" \
      --output_file "runs/inference/finetune_best_test.txt" \
      --temperature 0.0 \
      --repetition_penalty 1.0 \
      --max_new_tokens 1 \
      --eval_choices \
      "$@"
    ;;

  sft-test-last)
    # 3. SFT 객관식 문제 테스트 (last.pt)
    python inference/inference.py \
      --prompt_file "runs/prompt_example/prompt_example.jsonl" \
      --checkpoint "checkpoints/finetune/last.pt" \
      --output_file "runs/inference/finetune_last_test.txt" \
      --temperature 0.0 \
      --repetition_penalty 1.0 \
      --max_new_tokens 1 \
      --eval_choices \
      "$@"
    ;;

  -h|--help|help)
    python inference.py --help
    ;;

  *)
    echo "[Error] Mode not supported: '$MODE'"
    echo "Usage: ./run_inference.sh [base|sft-test-best|sft-test-last|greedy|help] [추가 inference.py 인자...]"
    exit 1
    ;;
esac