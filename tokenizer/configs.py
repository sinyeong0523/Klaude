from dataclasses import dataclass
from typing import Tuple

@dataclass
class TokenizerConfig:
    pad_token: str = "[PAD]"
    bos_token: str = "[BOS]"
    eos_token: str = "[EOS]"
    tokenizer_path: str = "tokenizer/vocab.json"
    vocab_size: int = 100_000

@dataclass
class PretrainDatasetConfig:
    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    subset: str = "sample-10BT"
    text_column: str = "text"

@dataclass
class PretrainConfig:
    seed: int = 42
    max_seq_len: int = 2048
    min_seq_len: int = 64 
    valid_ratio: float = 0.01

    train_batch_size: int = 8 
    eval_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    num_workers: int = 4
    use_bf16: bool = True
    gradient_checkpointing: bool = False
    use_torch_compile: bool = False

    optimizer: str = "adamw"
    learning_rate: float = 3e-3
    adam_betas: Tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    lr_scheduler: str = "wsd"
    warmup_ratio: float = 0.01 
    decay_ratio: float = 0.20
    min_lr: float = 0.0

    log_interval_steps: int = 25
    checkpoint_interval_steps: int = 300