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
    # 데이터 및 학습 설정
    max_seq_len: int = 2048
    num_epochs: int = 1

    # Batch Size 및 Gradient Accumulation
    train_batch_size: int | None = None
    eval_batch_size: int | None = None
    gradient_accumulation_steps: int | None = None

    # GPU 메모리 및 실행 최적화
    use_bf16: bool = True
    gradient_checkpointing: bool = False
    use_torch_compile: bool = False

    # Optimizer 설정
    optimizer: str = "adamw"
    learning_rate: float = 3e-3
    adam_betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Learning Rate Scheduler 설정
    lr_scheduler: str = "wsd"
    warmup_ratio: float = 0.01
    decay_ratio: float = 0.20
    min_lr: float = 0.0

    # Logging 설정
    log_interval_steps: int = 100

    # Checkpoint 설정
    checkpoint_interval_steps: int = 1000
    checkpoint_dir: str = "checkpoints/saved"