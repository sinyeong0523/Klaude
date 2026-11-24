import math
from dataclasses import dataclass, field

@dataclass
class PretrainDatasetConfig:
    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    subset: str = "sample-10BT"
    text_column: str = "text"


@dataclass
class TokenizerConfig:
    pad_token: str = "[PAD]"
    bos_token: str = "[BOS]"
    eos_token: str = "[EOS]"
    cls_token: str = "[CLS]"
    vocab_size: int = 32000
    tokenizer_path: str = "tokenizer/vocab.json"


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    hidden_size: int = 1024
    intermediate_size: int = 2816
    num_attention_heads: int = 16
    num_hidden_layers: int = 21
    rms_norm_eps: float = 1e-6


@dataclass
class PretrainConfig:
    seed: int = 42
    valid_ratio: float = 0.01
    num_workers: int = 4
    
    max_seq_len: int = 2048
    num_epochs: int = 1

    train_batch_size: int = 4
    eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4

    use_bf16: bool = True
    gradient_checkpointing: bool = False
    use_torch_compile: bool = False

    optimizer: str = "adamw"
    learning_rate: float = 3e-4
    adam_betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    lr_scheduler: str = "wsd"
    warmup_ratio: float = 0.01
    decay_ratio: float = 0.20
    min_lr: float = 1e-5

    log_interval_steps: int = 90

    checkpoint_interval_steps: int = 900
    checkpoint_dir: str = "checkpoints/pretrain_full"

@dataclass
class FinetuneConfig:
    seed: int = 42
    max_seq_len: int = 2048

    valid_ratio: float = 0.02
    train_batch_size: int = 4
    eval_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    num_epochs: int = 2
    learning_rate: float = 2e-5

    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    use_bf16: bool = True

    pretrained_checkpoint: str = "../models/pretrained.pt"
    checkpoint_dir: str = "checkpoints/finetune"
    final_checkpoint: str = "../models/finetuned.pt"
    log_path: str = "runs/finetune.log"
    log_interval_steps: int = 20
    checkpoint_dir: str = "checkpoints/finetune"

@dataclass
class InferenceConfig:
    checkpoint: str = "auto"
    prompt: str = "The history of artificial intelligence began in"
    prompt_file: str = ""
    output_file: str = "runs/generated_outputs.jsonl"
    use_chat_template: bool = False
    system_prompt: str = "You are a helpful assistant."
    start_token: str = "[UNUSED_0]"
    end_token: str = "[UNUSED_1]"
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    extra_stop_tokens: list[str] = field(default_factory=list)
    seed: int = 42

    def __post_init__(self):
        if not (0 <= self.seed <= 2**32 - 1):
            raise ValueError("seed should be in range 0 - 4294967295(2**32 - 1) integer.")
        if not math.isfinite(self.temperature):
            raise ValueError("temperature should be a finite real number (not nan/inf).")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty should be a positive finite real number.")
        if not self.checkpoint.strip():
            raise ValueError("checkpoint path empty. ('auto' or valid .pt path required).")
