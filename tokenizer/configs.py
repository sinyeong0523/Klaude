from dataclasses import dataclass
from typing import Tuple

@dataclass
class TokenizerConfig:
    pad_token: str = "[PAD]"
    bos_token: str = "[BOS]"
    eos_token: str = "[EOS]"
    tokenizer_path: str = "tokenizer/vocab.json"

@dataclass
class PretrainDatasetConfig:
    dataset_name: str = "HuggingFaceFW/fineweb-edu"
    subset: str = "sample-10BT"
    text_column: str = "text"

@dataclass
class PretrainConfig:
    seed: int = 42
    valid_data_size: int = 10_000_000