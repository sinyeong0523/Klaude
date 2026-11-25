import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from configs import ModelConfig, PretrainConfig, TokenizerConfig, InferenceConfig
from model.klaude_model import KlaudeGPT

from data.dataloader import ANSWER_OPTIONS

# **TODO** : checkpoint를 이용한 디버깅용 greedy generation test
# **DONE** : inference.sh 작성 완료

def set_seed(seed: int) -> None:
    """동일한 프롬프트와 시드에서 항상 같은 생성 결과를 재현하기 위해 모든 난수 생성기를 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_model_for_inference(
    checkpoint_path: str | Path | None,
    model_config: ModelConfig,
    pad_token_id: int,
    device: torch.device,
) -> tuple[KlaudeGPT, dict]:
    """체크포인트에서 학습된 모델 가중치만 불러와 추론 전용(eval) 모드로 초기화합니다."""
    # ModelConfig 내용 기반 empty mode 생성
    model = KlaudeGPT(
        pad_token_id=pad_token_id,
        vocab_size=model_config.vocab_size,
        hidden_size=model_config.hidden_size,
        intermediate_size=model_config.intermediate_size,
        num_attention_heads=model_config.num_attention_heads,
        num_hidden_layers=model_config.num_hidden_layers,
        rms_norm_eps=model_config.rms_norm_eps,
    )
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        # checkpoint CPU 메모리에 load (weights_only = True)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"]) # 모델 parameter load
        # logging을 위한 meta 정보
        meta = {
            "global_step": checkpoint.get("global_step", -1),
            "total_tokens": checkpoint.get("total_tokens", -1),
        }
    else:
        # checkpoint 없으면 KlaudeGPT.__init__에서 초기화된 랜덤 parameter 그대로 사용
        meta = {
            "global_step": 0,
            "total_tokens": 0,
        }

    model.to(device)
    model.eval()
    return model, meta


def format_messages_to_prompt(
    messages: list[dict[str, str]],
    inference_config: InferenceConfig,
) -> str:
    """JSONL의 messages 리스트([{'role': ..., 'content': ...}])를 Chat 템플릿 문자열로 변환합니다."""
    formatted = ""
    # system role 검색
    has_system = any(msg.get("role") == "system" for msg in messages)

    # system role 부재 시 system_prompt 적용
    if not has_system and inference_config.system_prompt.strip():
        formatted += (
            f"{inference_config.start_token}system\n"
            f"{inference_config.system_prompt.strip()}{inference_config.end_token}\n"
        )

    for msg in messages:
        # role 추출 (default : "user")
        role = str(msg.get("role", "user")).strip()
        # content 추출 (default : "")
        content = str(msg.get("content", ""))
        if role == "assistant" and not content.strip():
            formatted += f"{inference_config.start_token}assistant\n"
            return formatted
        # special token 사용 구분
        formatted += (
            f"{inference_config.start_token}{role}\n"
            f"{content}{inference_config.end_token}\n"
        )

    # assistant role 추가, 이후 답변 생성
    formatted += f"{inference_config.start_token}assistant\n"
    return formatted


def build_prompt_ids(
    tokenizer: Tokenizer,
    prompt: str,
    bos_token_id: int,
    max_seq_len: int,
    inference_config: InferenceConfig,
) -> list[int]:
    """프롬프트를 토크나이징하고, max_seq_len 초과 시 템플릿 뼈대를 보호하면서 입력 본문만 안전하게 절단합니다."""
    # model 답변을 고려하여 reserved_gen_tokens 길이 확보
    reserved_gen_tokens = min(inference_config.max_new_tokens, max_seq_len // 2)
    # max_seq_len - reserved_gen_tokens 만큼만 prompt를 허용
    max_prompt_len = max(1, max_seq_len - reserved_gen_tokens)

    # [Case 1] base pretraining mode, 혹은 prompt templating 완료된 입력
    if not inference_config.use_chat_template or inference_config.start_token in prompt:
        raw_ids = [bos_token_id] + tokenizer.encode(prompt).ids
        if len(raw_ids) <= max_prompt_len:
            return raw_ids
        if max_prompt_len == 1:
            return [bos_token_id]

        if inference_config.start_token in prompt:
            head_len = max_prompt_len // 2
            tail_len = max_prompt_len - head_len
            return raw_ids[:head_len] + raw_ids[-tail_len:]

        # base model 이어쓰기 시, [BOS] 유지
        return [bos_token_id] + raw_ids[1:][-(max_prompt_len - 1) :]

    # [Case 2] --use_chat_template 활성화시 role, content, assistant 개별 encoding
    prefix_text = ""
    # system role 적용
    if inference_config.system_prompt.strip():
        prefix_text += (
            f"{inference_config.start_token}system\n"
            f"{inference_config.system_prompt.strip()}{inference_config.end_token}\n"
        )
    prefix_text += f"{inference_config.start_token}user\n"  # user role 시작

    # user role 종료, assistant role 시작
    suffix_text = f"{inference_config.end_token}\n{inference_config.start_token}assistant\n"

    prefix_ids = [bos_token_id] + tokenizer.encode(prefix_text).ids
    suffix_ids = tokenizer.encode(suffix_text).ids
    user_ids = tokenizer.encode(prompt).ids

    # user role 할당 가능 최대 토큰 수 계산
    allowed_user_len = max_prompt_len - len(prefix_ids) - len(suffix_ids)
    # system prompt 길이 초과시 err
    if allowed_user_len <= 0:
        raise ValueError(
            "System 프롬프트가 너무 길어 User 질문을 수용할 토큰 공간이 부족합니다."
        )

    # token length 초과 시 head/tail 50% 절단
    if len(user_ids) > allowed_user_len:
        head_len = allowed_user_len // 2
        tail_len = allowed_user_len - head_len
        user_ids = user_ids[:head_len] + user_ids[-tail_len:]

    return prefix_ids + user_ids + suffix_ids


def sample_next_token(
    logits: torch.Tensor,
    generated_ids: list[int],
    inference_config: InferenceConfig,
) -> torch.Tensor:
    """마지막 위치의 logits 분포에서 Repetition Penalty, Temperature, Top-k, Top-p를 적용해 다음 토큰 1개를 샘플링합니다."""
    # single-precision float32로 convert (원본 : BF16)
    logits = logits.float()

    # Repetition Penalty 적용 (중복 생성 억제)
    if inference_config.repetition_penalty != 1.0 and generated_ids:
        unique_ids = torch.tensor(
            list(set(generated_ids)), device=logits.device, dtype=torch.long
        )
        scores = logits[:, unique_ids]
        scores = torch.where(
            scores < 0,
            scores * inference_config.repetition_penalty,
            scores / inference_config.repetition_penalty,
        )
        logits[:, unique_ids] = scores

    # temperature <= 0.0 : Greedy 선택
    if inference_config.temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    # temp 값 적용
    logits = logits / inference_config.temperature

    # top_k, top_p 필터링 구분
    # --top_k / --top_p arg 옵션으로 조절 가능 (top_k 우선적용)
    if inference_config.top_k > 0:
        top_k = min(inference_config.top_k, logits.size(-1))
        kth_values = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth_values, float("-inf"))

    if 0.0 < inference_config.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cumulative_probs > inference_config.top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_remove = sorted_indices_to_remove.scatter(
            dim=-1, index=sorted_indices, src=sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def compute_choice_probabilities(
    last_logits: torch.Tensor,
    tokenizer: Tokenizer,
    options: tuple[str, ...] = ANSWER_OPTIONS,
) -> dict[str, dict[str, float]]:
    """첫 생성 위치의 logits(1, vocab_size)에서 선택지(A/B/C/D)의 상대·절대 확률을 계산합니다."""
    logits_1d = last_logits[0].float()
    answer_ids = [
        tokenizer.encode(opt, add_special_tokens=False).ids[0]
        for opt in options
    ]

    choice_logits = logits_1d[answer_ids]
    rel_probs = F.softmax(choice_logits, dim=-1).tolist()

    full_probs = F.softmax(logits_1d, dim=-1)[answer_ids].tolist()

    return {
        opt: {
            "rel_prob": round(rel_p, 6),
            "vocab_prob": round(abs_p, 6),
            "logit": round(float(choice_logits[i].item()), 4),
        }
        for i, (opt, rel_p, abs_p) in enumerate(zip(options, rel_probs, full_probs))
    }


def format_choice_probabilities(
    choice_probs: dict[str, dict[str, float]],
) -> str:
    """선택지 확률 딕셔너리를 터미널 및 .txt 출력용 문자열로 변환합니다."""
    return " | ".join(
        f"{opt}: {info['rel_prob'] * 100:5.1f}% (전체 {info['vocab_prob'] * 100:4.1f}%, logit {info['logit']:+.2f})"
        for opt, info in choice_probs.items()
    )


# inference_mode
@torch.inference_mode()
def generate_text(
    model: KlaudeGPT,
    tokenizer: Tokenizer,
    prompt: str,
    bos_token_id: int,
    stop_token_ids: set[int],
    max_seq_len: int,
    use_bf16: bool,
    inference_config: InferenceConfig,
) -> dict[str, str | int]:
    """KV-Cache를 활용해 Prefill 단계와 Decode 단계로 나누어 텍스트를 자동회귀(Autoregressive) 생성합니다."""
    device = next(model.parameters()).device

    # prompt template 결정, max_seq_len 한도 반영 id list 생성
    prompt_ids = build_prompt_ids(
        tokenizer=tokenizer,
        prompt=prompt,
        bos_token_id=bos_token_id,
        max_seq_len=max_seq_len,
        inference_config=inference_config,
    )

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    all_ids = list(prompt_ids)  # 전체 생성 토큰 기록 (prompt + generated)
    new_ids: list[int] = []  # 모델 생성 토큰 기록 (generated only)

    autocast_enabled = use_bf16 and device.type == "cuda"

    # forward
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled
    ):
        # [1. Prefill] 입력된 prompt 순회, 첫 다음 토큰 샘플링
        logits, past_key_values = model(input_ids, use_cache=True)
        first_token_logits = logits[:, -1, :]

        choice_probs = None
        if inference_config.eval_choices:
            choice_probs = compute_choice_probabilities(
                last_logits=first_token_logits,
                tokenizer=tokenizer,
            )

        next_token = sample_next_token(
            logits[:, -1, :],
            generated_ids=all_ids,
            inference_config=inference_config,
        )

        # [2. Decode] 재귀적으로 반복하며 다음 토큰 샘플링
        for _ in range(inference_config.max_new_tokens):
            token_id = int(next_token.item())
            if token_id in stop_token_ids:  # break if [EOS] or [UNUSED_1]
                break

            # store tokens
            all_ids.append(token_id)
            new_ids.append(token_id)

            if len(all_ids) >= max_seq_len:  # break if max_seq_len exceeded
                break

            logits, past_key_values = model(
                next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )
            next_token = sample_next_token(
                logits[:, -1, :],
                generated_ids=all_ids,
                inference_config=inference_config,
            )

    # model 생성 토큰을 디코딩하여 최종 문자열로 변환
    response_text = tokenizer.decode(new_ids)
    formatted_prompt_text = tokenizer.decode(prompt_ids[1:])
    # raw prompt, formatted prompt, model 답변 token length return
    result: dict[str, object] = {
        "prompt": prompt,
        "formatted_prompt": formatted_prompt_text,
        "response": response_text,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(new_ids),
    }
    if choice_probs is not None:
        result["choice_probs"] = choice_probs
    return result


# prompt를 external file에서 read.
def load_prompts_from_file(
    inference_config: InferenceConfig,
) -> list[str]:
    """외부 .txt 또는 .jsonl 파일에서 평가용 프롬프트 목록을 읽어 리스트로 반환합니다."""
    path = Path(inference_config.prompt_file.strip())
    if not path.is_file():
        raise FileNotFoundError(f"프롬프트 파일을 찾을 수 없습니다: {path}")

    prompts: list[str] = []

    if path.suffix.lower() == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if "messages" in item and isinstance(item["messages"], list):
                    prompts.append(
                        format_messages_to_prompt(
                            messages=item["messages"],
                            inference_config=inference_config,
                        )
                    )
                elif "system" in item and (item.get("prompt") or item.get("instruction")):
                    user_text = str(item.get("prompt") or item.get("instruction"))
                    sys_text = str(item["system"])
                    prompts.append(
                        format_messages_to_prompt(
                            messages=[
                                {"role": "system", "content": sys_text},
                                {"role": "user", "content": user_text},
                            ],
                            inference_config=inference_config,
                        )
                    )
                else:
                    text = item.get("prompt") or item.get("instruction") or item.get("text")
                    if text:
                        prompts.append(str(text))
    else:
        content = path.read_text(encoding="utf-8").strip()
        if "\n---\n" in content:
            prompts = [p.strip() for p in content.split("\n---\n") if p.strip()]
        else:
            prompts = [line.strip() for line in content.splitlines() if line.strip()]

    if not prompts:
        raise ValueError(f"파일에서 유효한 프롬프트를 찾지 못했습니다: {path}")

    return prompts


def save_results(
    results: list[dict],
    inference_config: InferenceConfig,
) -> Path:
    """추론 결과 리스트를 확장자(.jsonl 또는 .txt)에 맞춰 파일로 저장합니다."""
    path = Path(inference_config.output_file)
    # if output_file 가 directory 인 경우 파일명 자동 지정
    if str(inference_config.output_file).endswith(("/", "\\")) or path.is_dir():
        path = path / "generated_outputs.jsonl"

    path.parent.mkdir(parents=True, exist_ok=True)

    # .jsonl : 1 JSON obj per line
    if path.suffix.lower() == ".jsonl":
        with open(path, "w", encoding="utf-8") as f:
            for row in results:
                # 비-ASCII 문자 보존
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        # .txt : 사람이 읽기 편한 형태로 저장
        with open(path, "w", encoding="utf-8") as f:
            for idx, row in enumerate(results, start=1):
                f.write(f"=== [Prompt {idx}] ===\n{row['prompt']}\n\n")
                f.write(f"--- [Response {idx}] (tokens: {row['generated_tokens']}) ---\n")
                f.write(f"{row['response']}\n")
                if "choice_probs" in row:
                    f.write(f"--- [Choice Probs {idx}] ---\n")
                    f.write(f"{format_choice_probabilities(row['choice_probs'])}\n")
                f.write(f"\n{'=' * 50}\n\n")

    return path


# CLI arguments 정의 및 기본값 설정.
# 자세한 정보는 --help 옵션으로 확인 가능, 전달
def parse_args(inference_config: InferenceConfig) -> InferenceConfig:
    """터미널 실행 시 전달받는 모든 CLI 인자를 정의하고 InferenceConfig 객체로 반환합니다."""
    parser = argparse.ArgumentParser(description="KlaudeGPT 추론 및 SFT 평가 스크립트")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=inference_config.checkpoint,
        help=f"체크포인트(.pt) 경로 (기본값: {inference_config.checkpoint} -> checkpoint_dir의 최신 파일 자동 로드)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=inference_config.prompt,
        help=f"단일 입력 프롬프트 문자열 (기본값: {inference_config.prompt})",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=inference_config.prompt_file,
        help=f"프롬프트 목록 파일 경로 (.txt 또는 .jsonl, 기본값: {inference_config.prompt_file} -> 단일 --prompt 사용)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=inference_config.output_file,
        help=f"생성 결과를 저장할 파일 경로 (.jsonl 또는 .txt, 기본값: {inference_config.output_file})",
    )
    parser.add_argument(
        "--use_chat_template",
        action="store_true",
        default=inference_config.use_chat_template,
        help=f"활성화 시 구분 토큰이 없는 질문에 기본 시스템 프롬프트와 Chat 템플릿 자동 적용 (기본값: {inference_config.use_chat_template})",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=inference_config.system_prompt,
        help=f"Chat Template 활성화 시 사용할 기본 시스템 프롬프트 (기본값: {inference_config.system_prompt})",
    )
    parser.add_argument(
        "--start_token",
        type=str,
        default=inference_config.start_token,
        help=f"Chat Template 턴 시작 스페셜 토큰 (기본값: {inference_config.start_token})",
    )
    parser.add_argument(
        "--end_token",
        type=str,
        default=inference_config.end_token,
        help=f"Chat Template 턴 종료 스페셜 토큰 (기본값: {inference_config.end_token})",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=inference_config.max_new_tokens,
        help=f"새로 생성할 최대 토큰 수 (기본값: {inference_config.max_new_tokens})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=inference_config.temperature,
        help=f"샘플링 Temperature (0.0이면 Greedy 선택, 기본값: {inference_config.temperature})",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=inference_config.top_k,
        help=f"Top-k 필터링 개수 (0이면 비활성화, 기본값: {inference_config.top_k})",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=inference_config.top_p,
        help=f"Top-p (Nucleus) 누적 확률 임계값 (기본값: {inference_config.top_p})",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=inference_config.repetition_penalty,
        help=f"반복 토큰 억제 페널티 (1.0이면 미적용, 기본값: {inference_config.repetition_penalty})",
    )
    parser.add_argument(
        "--extra_stop_tokens",
        type=str,
        nargs="*",
        default=list(inference_config.extra_stop_tokens),
        help=f"추가 종료 스페셜 토큰 목록 (기본값: {inference_config.extra_stop_tokens})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=inference_config.seed,
        help=f"난수 고정 시드 값 (기본값: {inference_config.seed})",
    )
    parser.add_argument(
        "--eval_choices",
        action="store_true",
        default=inference_config.eval_choices,
        help=f"활성화 시 첫 토큰 위치에서 A/B/C/D 선택지 확률 분포 출력 (기본값: {inference_config.eval_choices})",
    )
    args = parser.parse_args()
    return InferenceConfig(**vars(args))


if __name__ == "__main__":

    # configs.py 기반 객체 생성
    model_config = ModelConfig()
    pretrain_config = PretrainConfig()
    tokenizer_config = TokenizerConfig()

    # CLI arg parsing 및 seed fix
    # configs.py 기반 InferenceConfig default values 설정
    inference_config = parse_args(inference_config=InferenceConfig())

    if inference_config.max_new_tokens < 1:
        raise ValueError("--max_new_tokens should be 1 or greater (integer).")
    if inference_config.repetition_penalty <= 0.0:
        raise ValueError("--repetition_penalty should be a positive float.")

    set_seed(inference_config.seed)

    # device init 및 tokenizer load
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(tokenizer_config.tokenizer_path)

    # spcial token id
    pad_id = tokenizer.token_to_id(tokenizer_config.pad_token)
    bos_id = tokenizer.token_to_id(tokenizer_config.bos_token)
    eos_id = tokenizer.token_to_id(tokenizer_config.eos_token)

    # raise err if any(special token id == None)
    if pad_id is None or bos_id is None or eos_id is None:
        raise ValueError("Tokenizer에서 필수 스페셜 토큰 ID를 찾을 수 없습니다.")

    # generation 종료 토큰 set (기본: [EOS])
    stop_token_ids = {eos_id}
    end_id = tokenizer.token_to_id(inference_config.end_token)

    # 추가 종료 토큰 set ([UNUSED_1])
    if inference_config.use_chat_template:
        start_id = tokenizer.token_to_id(inference_config.start_token)
        if start_id is None or end_id is None:
            raise ValueError(
                f"Chat Template 스페셜 토큰을 찾을 수 없습니다: {inference_config.start_token}, {inference_config.end_token}"
            )

    # JSONL messages 입력 등에서도 안전하게 생성이 멈추도록 end_id가 존재하면 항상 등록
    if end_id is not None:
        stop_token_ids.add(end_id)

    # --extra_stop_tokens 로 전달된 추가 종료 토큰 (optional)
    for tok in inference_config.extra_stop_tokens:
        tok_id = tokenizer.token_to_id(tok)
        if tok_id is not None:
            stop_token_ids.add(tok_id)

    # checkpoint load
    ckpt_path: Path | None = None
    if inference_config.checkpoint == "auto":
        # ["auto"] checkpoint_dir 내 step_*.pt 를 정렬하여 최신 파일 선택
        ckpt_files = sorted(Path(pretrain_config.checkpoint_dir).glob("step_*.pt"))
        if ckpt_files:
            ckpt_path = ckpt_files[-1]
        else:
            print(
                f"[Warning] '{pretrain_config.checkpoint_dir}' not found "
                "미학습 모델 실행."
            )
    elif inference_config.checkpoint.strip():
        candidate = Path(inference_config.checkpoint)
        if candidate.is_file():
            ckpt_path = candidate
        else:
            # 인자로 전달했는데 찾지 못한 경우엔 실행하지 않음. (optional, 이후 수정 가능)
            print(
                f"[Warning] designated checkpoint ('{candidate}') not found "
                # "미학습 모델로 실행."
            )
            raise FileNotFoundError(f"Checkpoint file not found: {candidate}")

    # checkpoint load & model init
    model, meta = load_model_for_inference(
        checkpoint_path=ckpt_path,
        model_config=model_config,
        pad_token_id=pad_id,
        device=device,
    )
    ckpt_label = str(ckpt_path) if ckpt_path is not None else "untrained_init"
    # init options print
    print(
        f"[Model loaded] {ckpt_label} "
        f"(Step: {meta['global_step']}, Tokens: {meta['total_tokens']:,}, "
        f"ChatTemplate: {inference_config.use_chat_template})"
    )

    # prompt_file 존재 시, 프롬프트 목록 읽기 (default : --prompt 인자)
    prompt_file_path = (
        Path(inference_config.prompt_file.strip())
        if inference_config.prompt_file.strip()
        else None
    )

    if prompt_file_path is not None and prompt_file_path.is_file():
        if inference_config.prompt != InferenceConfig.prompt:
            print("[Info] --prompt_file designated / ignore --prompt arg.")
        prompts = load_prompts_from_file(inference_config=inference_config)
    else:
        if prompt_file_path is not None:
            print(
                f"[Warning] ('{prompt_file_path}') not found, "
                "run --prompt argument."
            )
        prompts = [inference_config.prompt]

    # text generation
    results = []
    for idx, prompt in enumerate(prompts, start=1):
        res = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            bos_token_id=bos_id,
            stop_token_ids=stop_token_ids,
            max_seq_len=pretrain_config.max_seq_len,
            use_bf16=pretrain_config.use_bf16,
            inference_config=inference_config,
        )
        # 결과 모니터링을 위한 로깅
        res["checkpoint"] = ckpt_label
        res["step"] = meta["global_step"]
        res["use_chat_template"] = inference_config.use_chat_template
        results.append(res)

        # 터미널 화면에 결과 출력
        print(f"\n[{idx}/{len(prompts)}] Prompt:\n{res['prompt']}")
        print(f"-> Response ({res['generated_tokens']} tokens):\n{res['response']}")
        if "choice_probs" in res:
            print(f"-> Choice Probs:\n{format_choice_probabilities(res['choice_probs'])}")
        print("-" * 50)

    # 결과를 파일로 저장 (지정된 경우)
    if inference_config.output_file.strip():
        saved_path = save_results(results, inference_config=inference_config)
        print(f"\n결과 저장 완료: {saved_path}")