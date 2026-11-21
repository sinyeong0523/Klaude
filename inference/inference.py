import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from configs import ModelConfig, PretrainConfig, TokenizerConfig
from model.klaude_model import KlaudeGPT

# **TODO** : 일부 인자 configs.py로 이동, CLI arg default 값 조정(에러 발생 최소화)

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
    default_system_prompt: str = "You are a helpful assistant.",
    start_token: str = "[UNUSED_0]",
    end_token: str = "[UNUSED_1]",
) -> str:
    """JSONL의 messages 리스트([{'role': ..., 'content': ...}])를 Chat 템플릿 문자열로 변환합니다."""
    formatted = ""
    # system role 검색
    has_system = any(msg.get("role") == "system" for msg in messages)

    # system role 부재 시 default_system_prompt 적용
    if not has_system and default_system_prompt.strip():
        formatted += f"{start_token}system\n{default_system_prompt.strip()}{end_token}\n"

    for msg in messages:
        # role 추출 (default : "user")
        role = str(msg.get("role", "user")).strip()
        # content 추출 (default : "")
        content = str(msg.get("content", ""))
        if role == "assistant" and not content.strip():
            formatted += f"{start_token}assistant\n"
            return formatted
        # special token 사용 구분
        formatted += f"{start_token}{role}\n{content}{end_token}\n"

    # assistant role 추가, 이후 답변 생성
    formatted += f"{start_token}assistant\n"
    return formatted


def build_prompt_ids(
    tokenizer: Tokenizer,
    prompt: str,
    bos_token_id: int,
    use_chat_template: bool = False,
    default_system_prompt: str = "You are a helpful assistant.",
    max_seq_len: int = 2048,
    max_new_tokens: int = 256,
    start_token: str = "[UNUSED_0]", # special token
    end_token: str = "[UNUSED_1]", # special token
) -> list[int]:
    """프롬프트를 토크나이징하고, max_seq_len 초과 시 템플릿 뼈대를 보호하면서 입력 본문만 안전하게 절단합니다."""
    # model 답변을 고려하여 reserved_gen_tokens 길이 확보
    reserved_gen_tokens = min(max_new_tokens, max_seq_len // 2)
    # max_seq_len - reserved_gen_tokens 만큼만 prompt를 허용
    max_prompt_len = max(1, max_seq_len - reserved_gen_tokens)

    # [Case 1] base pretraining mode, 혹은 prompt templating 완료된 입력
    if not use_chat_template or start_token in prompt:
        raw_ids = [bos_token_id] + tokenizer.encode(prompt).ids
        if len(raw_ids) <= max_prompt_len:
            return raw_ids

        if start_token in prompt:
            head_len = max_prompt_len // 2
            tail_len = max_prompt_len - head_len
            return raw_ids[:head_len] + raw_ids[-tail_len:]

        # base model 이어쓰기 시, [BOS] 유지
        return [bos_token_id] + raw_ids[1:][-(max_prompt_len - 1) :]

    # [Case 2] --user_chat_template 활성화시 role, content, assistant 개별 encoding
    prefix_text = ""
    # system role 적용
    if default_system_prompt.strip():
        prefix_text += f"{start_token}system\n{default_system_prompt.strip()}{end_token}\n"
    prefix_text += f"{start_token}user\n" # user role 시작

    # user role 종료, assistant role 시작
    suffix_text = f"{end_token}\n{start_token}assistant\n"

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
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
) -> torch.Tensor:
    """마지막 위치의 logits 분포에서 Repetition Penalty, Temperature, Top-k, Top-p를 적용해 다음 토큰 1개를 샘플링합니다."""
    # single-precision float32로 convert (원본 : BF16)
    logits = logits.float()

    # Repetition Penalty 적용 (중복 생성 억제)
    if repetition_penalty != 1.0 and generated_ids:
        unique_ids = torch.tensor(
            list(set(generated_ids)), device=logits.device, dtype=torch.long
        )
        scores = logits[:, unique_ids]
        scores = torch.where(
            scores < 0, scores * repetition_penalty, scores / repetition_penalty
        )
        logits[:, unique_ids] = scores

    # temperature <= 0.0 : Greedy 선택
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    # temp 값 적용
    logits = logits / temperature

    # top_k, top_p 필터링 구분
    # --top_k / --top_p arg 옵션으로 조절 가능 (top_k 우선적용)
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_values = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth_values, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_remove = sorted_indices_to_remove.scatter(
            dim=-1, index=sorted_indices, src=sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)

# inference_mode
# default_system_prompt, start_token, end_token 등의 인자 추후 configs.py로 이동
@torch.inference_mode()
def generate_text(
    model: KlaudeGPT,
    tokenizer: Tokenizer,
    prompt: str,
    bos_token_id: int,
    stop_token_ids: set[int],
    use_chat_template: bool = False,
    default_system_prompt: str = "You are a helpful assistant.",
    start_token: str = "[UNUSED_0]",
    end_token: str = "[UNUSED_1]",
    max_new_tokens: int = 256,
    max_seq_len: int = 2048,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    use_bf16: bool = True,
) -> dict[str, str | int]:
    """KV-Cache를 활용해 Prefill 단계와 Decode 단계로 나누어 텍스트를 자동회귀(Autoregressive) 생성합니다."""
    device = next(model.parameters()).device

    # prompt template 결정, max_seq_len 한도 반영 id list 생성
    prompt_ids = build_prompt_ids(
        tokenizer=tokenizer,
        prompt=prompt,
        bos_token_id=bos_token_id,
        use_chat_template=use_chat_template,
        default_system_prompt=default_system_prompt,
        max_seq_len=max_seq_len,
        max_new_tokens=max_new_tokens,
        start_token=start_token,
        end_token=end_token,
    )

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    all_ids = list(prompt_ids) # 전체 생성 토큰 기록 (prompt + generated)
    new_ids: list[int] = [] # 모델 생성 토큰 기록 (generated only)

    autocast_enabled = use_bf16 and device.type == "cuda"

    # forward
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled
    ):
        # [1. Prefill] 입력된 prompt 순회, 첫 다음 토큰 샘플링
        logits, past_key_values = model(input_ids, use_cache=True)
        next_token = sample_next_token(
            logits[:, -1, :],
            generated_ids=all_ids,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

        # [2. Decode] 재귀적으로 반복하며 다음 토큰 샘플링
        for _ in range(max_new_tokens):
            token_id = int(next_token.item())
            if token_id in stop_token_ids: # break if [EOS] or [UNUSED_1]
                break

            # store tokens
            all_ids.append(token_id)
            new_ids.append(token_id)

            if len(all_ids) >= max_seq_len: # break if max_seq_len exceeded
                break

            logits, past_key_values = model(
                next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )
            next_token = sample_next_token(
                logits[:, -1, :],
                generated_ids=all_ids,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )

    # model 생성 토큰을 디코딩하여 최종 문자열로 변환
    response_text = tokenizer.decode(new_ids)
    formatted_prompt_text = tokenizer.decode(prompt_ids[1:])
    # raw prompt, formatted prompt, model 답변 token length return
    return {
        "prompt": prompt,
        "formatted_prompt": formatted_prompt_text,
        "response": response_text,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(new_ids),
    }

# prompt를 external file에서 read.
# file_path, start_token, end_token 등의 인자는 추후 configs.py로 이동 (optional)
def load_prompts_from_file(
    file_path: str | Path,
    default_system_prompt: str = "You are a helpful assistant.",
    start_token: str = "[UNUSED_0]",
    end_token: str = "[UNUSED_1]",
) -> list[str]:
    """외부 .txt 또는 .jsonl 파일에서 평가용 프롬프트 목록을 읽어 리스트로 반환합니다."""
    path = Path(file_path)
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
                            default_system_prompt=default_system_prompt,
                            start_token=start_token,
                            end_token=end_token,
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
                            default_system_prompt=default_system_prompt,
                            start_token=start_token,
                            end_token=end_token,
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


def save_results(results: list[dict], output_path: str | Path) -> None:
    """추론 결과 리스트를 확장자(.jsonl 또는 .txt)에 맞춰 파일로 저장합니다."""
    path = Path(output_path)
    # if output_path 가 directory 인 경우 파일명 자동 지정
    # 이후 configs.py 로 이동
    if str(output_path).endswith(("/", "\\")) or path.is_dir():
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
                f.write(f"{row['response']}\n\n{'=' * 50}\n\n")

# CLI arguments 정의 및 기본값 설정.
# 자세한 정보는 --help 옵션으로 확인 가능, 전달
def parse_args() -> argparse.Namespace:
    """터미널 실행 시 전달받는 모든 CLI 인자를 정의하고 모든 옵션에 기본값(default)을 설정합니다."""
    parser = argparse.ArgumentParser(description="KlaudeGPT 추론 및 SFT 평가 스크립트")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="auto",
        help="체크포인트(.pt) 경로 (기본값: 'auto' -> checkpoint_dir의 최신 파일 자동 로드)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="The history of artificial intelligence began in",
        help="단일 입력 프롬프트 문자열 (기본값: 'The history of artificial intelligence began in')",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default="",
        help="프롬프트 목록 파일 경로 (.txt 또는 .jsonl, 기본값: '' -> 단일 --prompt 사용)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="runs/generated_outputs.jsonl",
        help="생성 결과를 저장할 파일 경로 (.jsonl 또는 .txt, 기본값: 'runs/generated_outputs.jsonl')",
    )
    parser.add_argument(
        "--use_chat_template",
        action="store_true",
        default=False,
        help="활성화 시 구분 토큰이 없는 질문에 기본 시스템 프롬프트와 Chat 템플릿 자동 적용 (기본값: False)",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default="You are a helpful assistant.",
        help="Chat Template 활성화 시 사용할 기본 시스템 프롬프트 (기본값: 'You are a helpful assistant.')",
    )
    parser.add_argument(
        "--start_token",
        type=str,
        default="[UNUSED_0]",
        help="Chat Template 턴 시작 스페셜 토큰 (기본값: '[UNUSED_0]')",
    )
    parser.add_argument(
        "--end_token",
        type=str,
        default="[UNUSED_1]",
        help="Chat Template 턴 종료 스페셜 토큰 (기본값: '[UNUSED_1]')",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="새로 생성할 최대 토큰 수 (기본값: 256)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="샘플링 Temperature (0.0이면 Greedy 선택, 기본값: 0.7)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="Top-k 필터링 개수 (0이면 비활성화, 기본값: 50)",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p (Nucleus) 누적 확률 임계값 (기본값: 0.9)",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.1,
        help="반복 토큰 억제 페널티 (1.0이면 미적용, 기본값: 1.1)",
    )
    parser.add_argument(
        "--extra_stop_tokens",
        type=str,
        nargs="*",
        default=[],
        help="추가 종료 스페셜 토큰 목록 (기본값: [])",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="난수 고정 시드 값 (기본값: 42)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    # CLI arg parsing 및 seed fix
    args = parse_args()

    if args.max_new_tokens < 1:
        raise ValueError("--max_new_tokens should be 1 or greater (integer).")
    if args.repetition_penalty <= 0.0:
        raise ValueError("--repetition_penalty should be a positive float.")

    set_seed(args.seed)

    # configs.py 기반 객체 생성
    model_config = ModelConfig()
    pretrain_config = PretrainConfig()
    tokenizer_config = TokenizerConfig()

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
    # 추가 종료 토큰 set ([UNUSED_1])
    if args.use_chat_template:
        start_id = tokenizer.token_to_id(args.start_token)
        end_id = tokenizer.token_to_id(args.end_token)
        if start_id is None or end_id is None:
            raise ValueError(
                f"Chat Template 스페셜 토큰을 찾을 수 없습니다: {args.start_token}, {args.end_token}"
            )
        stop_token_ids.add(end_id)

    # --extra_stop_tokens 로 전달된 추가 종료 토큰 (optional)
    for tok in args.extra_stop_tokens:
        tok_id = tokenizer.token_to_id(tok)
        if tok_id is not None:
            stop_token_ids.add(tok_id)

    # checkpoint load
    ckpt_path: Path | None = None
    if args.checkpoint == "auto":
        # ["auto"] checkpoint_dir 내 step_*.pt 를 정렬하여 최신 파일 선택
        ckpt_files = sorted(Path(pretrain_config.checkpoint_dir).glob("step_*.pt"))
        if ckpt_files:
            ckpt_path = ckpt_files[-1]
        else:
            print(
                f"[Warning] '{pretrain_config.checkpoint_dir}'not found "
                "미학습 모델 실행."
            )
    elif args.checkpoint.strip():
        candidate = Path(args.checkpoint)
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
    # init options print
    print(
        f"[모델 로드 완료] {ckpt_path or "untrained_init"} "
        f"(Step: {meta['global_step']}, Tokens: {meta['total_tokens']:,}, "
        f"ChatTemplate: {args.use_chat_template})"
    )

    # prompt_file_path 존재 시, 프롬프트 목록 읽기 (default : --prompt 인자)
    prompt_file_path = Path(args.prompt_file.strip()) if args.prompt_file.strip() else None

    if prompt_file_path is not None and prompt_file_path.is_file():
        prompts = load_prompts_from_file(
            file_path=prompt_file_path,
            default_system_prompt=args.system_prompt,
            start_token=args.start_token,
            end_token=args.end_token,
        )
    else:
        if prompt_file_path is not None:
            print(
                f"[Warning] ('{prompt_file_path}') not found, "
                "run --prompt argument."
            )
        prompts = [args.prompt]

    # text generation
    results = []
    for idx, prompt in enumerate(prompts, start=1):
        res = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            bos_token_id=bos_id,
            stop_token_ids=stop_token_ids,
            use_chat_template=args.use_chat_template,
            default_system_prompt=args.system_prompt,
            start_token=args.start_token,
            end_token=args.end_token,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=pretrain_config.max_seq_len,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            use_bf16=pretrain_config.use_bf16,
        )
        # 결과 모니터링을 위한 로깅
        res["checkpoint"] = str(ckpt_path)
        res["step"] = meta["global_step"]
        res["use_chat_template"] = args.use_chat_template
        results.append(res)

        # 터미널 화면에 결과 출력
        print(f"\n[{idx}/{len(prompts)}] Prompt:\n{res['prompt']}")
        print(f"-> Response ({res['generated_tokens']} tokens):\n{res['response']}")
        print("-" * 50)

    # 결과를 파일로 저장 (지정된 경우)
    if args.output_file.strip():
        save_results(results, args.output_file)
        print(f"\n결과 저장 완료: {args.output_file}")