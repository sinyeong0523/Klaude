import hashlib
import json
import logging
import os
import random
import numpy as np
from array import array
from pathlib import Path

from collections import defaultdict
from functools import partial
import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from tokenizers import Tokenizer

from configs import PretrainDatasetConfig, TokenizerConfig, PretrainConfig

logger = logging.getLogger(__name__)

def _write_token_stream(
    text_batches,
    tokenizer,
    bos_id,
    eos_id,
    valid_ratio,
    seed,
    train_path,
    valid_path,
):
    rng = random.Random(seed)

    train_buffer = array("H")
    valid_buffer = array("H")

    train_count = 0
    valid_count = 0
    train_docs = 0
    valid_docs = 0

    buffer_size = 1_000_000

    with open(train_path, "wb") as train_file, \
         open(valid_path, "wb") as valid_file:

        for texts in text_batches:
            texts = [
                text for text in texts
                if isinstance(text, str) and text
            ]

            if not texts:
                continue

            encoded_batch = tokenizer.encode_batch(texts)

            for encoded in encoded_batch:
                token_ids = [bos_id] + encoded.ids + [eos_id]

                if rng.random() < valid_ratio:
                    valid_buffer.extend(token_ids)
                    valid_docs += 1
                else:
                    train_buffer.extend(token_ids)
                    train_docs += 1

                if len(train_buffer) >= buffer_size:
                    np.asarray(
                        train_buffer, dtype="<u2"
                    ).tofile(train_file)

                    train_count += len(train_buffer)
                    train_buffer = array("H")

                if len(valid_buffer) >= buffer_size:
                    np.asarray(
                        valid_buffer, dtype="<u2"
                    ).tofile(valid_file)

                    valid_count += len(valid_buffer)
                    valid_buffer = array("H")

        if train_buffer:
            np.asarray(
                train_buffer, dtype="<u2"
            ).tofile(train_file)
            train_count += len(train_buffer)

        if valid_buffer:
            np.asarray(
                valid_buffer, dtype="<u2"
            ).tofile(valid_file)
            valid_count += len(valid_buffer)

    return {
        "train_tokens": train_count,
        "valid_tokens": valid_count,
        "train_docs": train_docs,
        "valid_docs": valid_docs,
    }

class PackedTokenDataset(Dataset):
    def __init__(self, path, max_seq_len):
        self.path = str(path)
        self.max_seq_len = max_seq_len

        n_bytes = os.path.getsize(path)

        if n_bytes % 2 != 0:
            raise ValueError("토큰 파일 크기가 올바르지 않습니다.")

        self.token_count = n_bytes // 2
        self._data = None

    def __len__(self):
        return max(
            0,
            (self.token_count - 1) // self.max_seq_len
        )

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)

        if self._data is None:
            self._data = np.memmap(
                self.path,
                dtype="<u2",
                mode="r",
            )

        start = index * self.max_seq_len
        end = start + self.max_seq_len + 1

        chunk = self._data[start:end]

        input_ids = torch.tensor(
            chunk[:-1].astype(np.int64)
        )
        label_ids = torch.tensor(
            chunk[1:].astype(np.int64)
        )

        return {
            "input_ids": input_ids,
            "label_ids": label_ids,
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_data"] = None
        return state


# **WORK_IN_PROGRESS**
# tokenStream : [bos], [eos]로 문장을 구분하고 chunk 별로 concatenate.
# [pad]를 넣지 않고, chunk size를 max_seq_len + 1로 설정하여 input_ids와 label_ids를 생성.
# def process_data_tokenStream(batch, tokenizer, bos_token_id, eos_token_id, data_config, pretrain_config):
#     encode_result = tokenizer.encode_batch(batch[data_config.text_column])
#     concat_ids = []
#     # [bos]와 [eos]를 사용하여 문장을 구분하고, chunk 별로 concatenate
#     for result in encode_result:
#         if (len(result.ids) + 2) < pretrain_config.min_seq_len:
#             continue
#         elif (len(result.ids) == 0):
#             continue
#         # elif (len(result.ids) + 2) > pretrain_config.max_seq_len:
#         #     continue
#         concat_ids.extend([bos_token_id] + result.ids + [eos_token_id])
#     # chunk size를 max_seq_len + 1로 설정하여 input_ids와 label_ids를 생성
#     chunk_size = pretrain_config.max_seq_len + 1
#     total_len = len((len(concat_ids) // chunk_size) * chunk_size)
#     outputs = defaultdict(list)
#     for i in range(0, total_len, chunk_size):
#         chunk = concat_ids[i:i + chunk_size]
#         outputs["input_ids"].append(chunk[:-1])
#         outputs["label_ids"].append(chunk[1:])
#         outputs["length"].append(len(chunk) - 1)
#     return outputs

# padding 추가 방법을 긴거 기준 맞추고 동적으로 넣음
# 비효율적인 것 같아서 추후에 재작성 예정
def collater(batch):
    return {
        "input_ids": torch.stack(
            [item["input_ids"] for item in batch]
        ),
        "label_ids": torch.stack(
            [item["label_ids"] for item in batch]
        ),
    }

# **WORK_IN_PROGRESS**
# tokenStream : process_data_tokenStream 사용시 사용
# [pad]가 없기 때문에 attention_mask를 생성할 필요가 없다.
# def collater_tokenStream(batch, pad_token_id: int, label_pad_id: int = -100):
#     input_ids = torch.tensor([item["input_ids"] for item in batch], dtype=torch.long)
#     label_ids = torch.tensor([item["label_ids"] for item in batch], dtype=torch.long)
#     return {
#         "input_ids": input_ids,
#         "label_ids": label_ids,
#     }


def new_dataloaders(
    data_config: PretrainDatasetConfig,
    tokenizer_config: TokenizerConfig,
    pretrain_config: PretrainConfig,
):
    # Tokenizer 확인
    tokenizer = Tokenizer.from_file(tokenizer_config.tokenizer_path)
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)

    if vocab_size != tokenizer_config.vocab_size:
        raise ValueError("Tokenizer Vocabulary 크기가 다릅니다.")

    if vocab_size > 65536:
        raise ValueError("uint16 저장 범위를 초과했습니다.")

    bos_id = tokenizer.token_to_id(tokenizer_config.bos_token)
    eos_id = tokenizer.token_to_id(tokenizer_config.eos_token)

    if bos_id is None or eos_id is None:
        raise ValueError("BOS 또는 EOS Token ID가 없습니다.")

    if not 0 < pretrain_config.valid_ratio < 1:
        raise ValueError("Validation 비율이 올바르지 않습니다.")

    # Token Stream 저장 경로
    cache_dir = Path("runs/packed_tokens")
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_path = cache_dir / "train.bin"
    valid_path = cache_dir / "valid.bin"
    meta_path = cache_dir / "meta.json"

    # 로컬 데이터 사용 여부 및 테스트 문서 수
    data_files = (
        getattr(data_config, "data_files", None)
        or os.getenv("KLAUDE_PARQUET_GLOB")
    )

    max_docs = int(os.getenv("KLAUDE_MAX_DOCS", "0"))

    if max_docs < 0:
        raise ValueError("KLAUDE_MAX_DOCS는 0 이상이어야 합니다.")

    # 기존 캐시와 현재 설정 비교
    tokenizer_hash = hashlib.sha256(
        Path(tokenizer_config.tokenizer_path).read_bytes()
    ).hexdigest()

    expected_meta = {
        "dataset_name": data_config.dataset_name,
        "subset": data_config.subset,
        "data_files": data_files,
        "text_column": data_config.text_column,
        "tokenizer_sha256": tokenizer_hash,
        "valid_ratio": pretrain_config.valid_ratio,
        "seed": pretrain_config.seed,
        "max_docs": max_docs,
        "format_version": 1,
    }

    use_cache = False

    if (
        meta_path.exists()
        and train_path.exists()
        and valid_path.exists()
    ):
        previous = json.loads(
            meta_path.read_text(encoding="utf-8")
        )

        use_cache = (
            all(
                previous.get(key) == value
                for key, value in expected_meta.items()
            )
            and train_path.stat().st_size
                == previous.get("train_tokens", -1) * 2
            and valid_path.stat().st_size
                == previous.get("valid_tokens", -1) * 2
        )

    # 캐시가 없거나 설정이 바뀐 경우 전처리
    if not use_cache:
        logger.info("Token Stream 전처리 시작")

        if data_files:
            dataset = load_dataset(
                "parquet",
                data_files=data_files,
                split="train",
                streaming=True,
            )
        else:
            dataset = load_dataset(
                data_config.dataset_name,
                name=data_config.subset,
                split="train",
                streaming=True,
            )

        def text_batches():
            processed = 0

            for batch in dataset.iter(batch_size=256):
                texts = batch[data_config.text_column]

                if max_docs:
                    remaining = max_docs - processed

                    if remaining <= 0:
                        break

                    texts = texts[:remaining]

                processed += len(texts)
                yield texts

                if max_docs and processed >= max_docs:
                    break

        train_tmp = cache_dir / "train.tmp.bin"
        valid_tmp = cache_dir / "valid.tmp.bin"

        stats = _write_token_stream(
            text_batches(),
            tokenizer,
            bos_id,
            eos_id,
            pretrain_config.valid_ratio,
            pretrain_config.seed,
            train_tmp,
            valid_tmp,
        )

        os.replace(train_tmp, train_path)
        os.replace(valid_tmp, valid_path)

        meta_path.write_text(
            json.dumps(
                {**expected_meta, **stats},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        logger.info("Token Stream 전처리 완료: %s", stats)

    else:
        logger.info("기존 Token Stream 캐시 사용")

    # 고정 길이 Dataset 생성
    train_data = PackedTokenDataset(
        train_path,
        pretrain_config.max_seq_len,
    )

    valid_data = PackedTokenDataset(
        valid_path,
        pretrain_config.max_seq_len,
    )

    if len(train_data) == 0 or len(valid_data) == 0:
        raise ValueError("학습 또는 검증 토큰 수가 부족합니다.")

    # Train Shuffle 재현성
    train_generator = torch.Generator().manual_seed(
        pretrain_config.seed
    )

    train_loader = DataLoader(
        train_data,
        batch_size=pretrain_config.train_batch_size,
        shuffle=True,
        generator=train_generator,
        collate_fn=collater,
        num_workers=pretrain_config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    valid_loader = DataLoader(
        valid_data,
        batch_size=pretrain_config.eval_batch_size,
        shuffle=False,
        collate_fn=collater,
        num_workers=pretrain_config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, valid_loader
