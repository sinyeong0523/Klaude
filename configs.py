from dataclasses import dataclass


### 임시 값들


@dataclass
class PretrainDatasetConfig:
    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    subset: str = "sample-10BT"


@dataclass
class TokenizerConfig:
    pad_token: str = "[PAD]"
    bos_token: str = "[BOS]"
    eos_token: str = "[EOS]"
    cls_token: str = "[CLS]"
    vocab_size: int = 32000


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    hidden_size: int = 1024
    intermediate_size: int = 2816
    num_attention_heads: int = 16
    num_hidden_layers: int = 32
    rms_norm_eps: float = 1e-6


@dataclass
class PretrainConfig:
    valid_data_size: int = 10000
    min_length: int = 100
    max_length: int = 1024
    train_batch_size: int = 96
    eval_batch_size: int = 192
    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = True
    learning_rate: float = 2e-4
    min_lr: float = 1e-6
    warmup_steps: int = 1000
    adam_betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    num_memory_test_steps: int = 50
    seed: int = 42
