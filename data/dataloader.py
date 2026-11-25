import hashlib
import json
import logging
import os
import random
import numpy as np
from array import array
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from tokenizers import Tokenizer
from functools import partial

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

def collater(batch):
    return {
        "input_ids": torch.stack(
            [item["input_ids"] for item in batch]
        ),
        "label_ids": torch.stack(
            [item["label_ids"] for item in batch]
        ),
    }

def new_dataloaders(
    data_config: PretrainDatasetConfig,
    tokenizer_config: TokenizerConfig,
    pretrain_config: PretrainConfig,
):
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

    cache_dir = Path("runs/packed_tokens")
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_path = cache_dir / "train.bin"
    valid_path = cache_dir / "valid.bin"
    meta_path = cache_dir / "meta.json"

    data_files = (
        getattr(data_config, "data_files", None)
        or os.getenv("KLAUDE_PARQUET_GLOB")
    )

    max_docs = int(os.getenv("KLAUDE_MAX_DOCS", "0"))

    if max_docs < 0:
        raise ValueError("KLAUDE_MAX_DOCS는 0 이상이어야 합니다.")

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

ANSWER_OPTIONS = ("A", "B", "C", "D")

def build_context(sample):
    choices = sample["choices"]
    if len(choices) != 4:
        raise ValueError("선택지는 4개여야 합니다.")

    return (
        f"Question: {sample['question']}\n"
        f"A. {choices[0]}\n"
        f"B. {choices[1]}\n"
        f"C. {choices[2]}\n"
        f"D. {choices[3]}\n"
        "Answer:"
    )

class FinetuneDataset(Dataset):
    def __init__(self, dataset, tokenizer, max_seq_len):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.bos_id = tokenizer.token_to_id(
            TokenizerConfig().bos_token
        )
        self.answer_ids = [
            tokenizer.encode(answer, add_special_tokens=False).ids[0]
            for answer in ANSWER_OPTIONS
        ]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        context = build_context(sample)

        context_ids = self.tokenizer.encode(context).ids
        context_ids = context_ids[-(self.max_seq_len - 1):]

        input_ids = [self.bos_id] + context_ids

        label_ids = [-100] * len(input_ids)
        label_ids[-1] = self.answer_ids[sample["answer"]]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "label_ids": torch.tensor(label_ids, dtype=torch.long),
        }

def finetune_collater(batch, pad_id):
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [item["input_ids"] for item in batch],
        batch_first=True,
        padding_value=pad_id,
    )

    label_ids = torch.nn.utils.rnn.pad_sequence(
        [item["label_ids"] for item in batch],
        batch_first=True,
        padding_value=-100,
    )

    return {
        "input_ids": input_ids,
        "label_ids": label_ids,
        "lengths": torch.tensor(
            [len(item["input_ids"]) for item in batch],
            dtype=torch.long,
        ),
    }

def new_finetune_dataloaders(
    tokenizer_config,
    train_batch_size=8,
    eval_batch_size=4,
    max_seq_len=2048,
    valid_ratio=0.02,
    seed=42,
):
    tokenizer = Tokenizer.from_file(
        tokenizer_config.tokenizer_path
    )
    pad_id = tokenizer.token_to_id(tokenizer_config.pad_token)

    dataset = load_dataset(
        "parquet",
        data_files="/data/finetuning-dataset/train.parquet",
        split="train",
    )

    split = dataset.train_test_split(
        test_size=valid_ratio,
        seed=seed,
    )

    train_data = FinetuneDataset(
        split["train"], tokenizer, max_seq_len
    )
    valid_data = FinetuneDataset(
        split["test"], tokenizer, max_seq_len
    )

    collate_fn = partial(finetune_collater, pad_id=pad_id)

    train_loader = DataLoader(
        train_data,
        batch_size=train_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate_fn,
        num_workers=0,
    )

    valid_loader = DataLoader(
        valid_data,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    return train_loader, valid_loader