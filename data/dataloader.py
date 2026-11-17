from collections import defaultdict
from functools import partial
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from tokenizers import Tokenizer

from tokenizer.configs import PretrainDatasetConfig, TokenizerConfig, PretrainConfig


def process_data(batch, tokenizer, bos_token_id, eos_token_id, data_config, pretrain_config):
    outputs = defaultdict(list)
    encode_result = tokenizer.encode_batch(batch[data_config.text_column])

    for result in encode_result:
        token_ids = [bos_token_id] + result.ids + [eos_token_id]
        token_ids = token_ids[: pretrain_config.max_seq_len + 1]

        input_ids = token_ids[:-1]
        label_ids = token_ids[1:]
        length = len(input_ids)

        if length < pretrain_config.min_seq_len:
            continue

        outputs["input_ids"].append(input_ids)
        outputs["label_ids"].append(label_ids)
        outputs["length"].append(length)

    return outputs


# paddindg 추가 방법을 긴거 기준 맞추고 동적으로 넣음
# 비효율적인 것 같아서 추후에 재작성 예정
def collater(batch, pad_token_id: int, label_pad_id: int = -100):
    max_len = max(item["length"] for item in batch)
    batch_size = len(batch)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    label_ids = torch.full((batch_size, max_len), label_pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = item["length"]
        input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
        label_ids[i, :seq_len] = torch.tensor(item["label_ids"], dtype=torch.long)
        attention_mask[i, :seq_len] = 1

    return {
        "input_ids": input_ids,
        "label_ids": label_ids,
        "attention_mask": attention_mask,
    }


def new_dataloaders(
    data_config: PretrainDatasetConfig,
    tokenizer_config: TokenizerConfig,
    pretrain_config: PretrainConfig,
):
    tokenizer = Tokenizer.from_file(tokenizer_config.tokenizer_path)
    pad_token_id = tokenizer.token_to_id(tokenizer_config.pad_token)
    bos_token_id = tokenizer.token_to_id(tokenizer_config.bos_token)
    eos_token_id = tokenizer.token_to_id(tokenizer_config.eos_token)

    dataset = load_dataset(data_config.dataset_name, name=data_config.subset, split="train")
    dataset = dataset.shuffle(seed=pretrain_config.seed)

    total_docs = len(dataset)
    valid_docs = int(total_docs * pretrain_config.valid_ratio)
    train_docs = total_docs - valid_docs

    train_data = dataset.select(range(train_docs))
    valid_data = dataset.select(range(train_docs, total_docs))

    map_fn = partial(
        process_data,
        tokenizer=tokenizer,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        data_config=data_config,
        pretrain_config=pretrain_config,
    )

    train_data = train_data.map(
        map_fn,
        batched=True,
        batch_size=256,
        remove_columns=train_data.column_names,
        num_proc=8,
    )
    valid_data = valid_data.map(
        map_fn,
        batched=True,
        batch_size=256,
        remove_columns=valid_data.column_names,
        num_proc=8,
    )

    batch_collator = partial(collater, pad_token_id=pad_token_id, label_pad_id=-100)

    train_loader = DataLoader(
        train_data,
        batch_size=pretrain_config.train_batch_size,
        shuffle=True,
        collate_fn=batch_collator,
        num_workers=pretrain_config.num_workers,
        pin_memory=True,
    )

    valid_loader = DataLoader(
        valid_data,
        batch_size=pretrain_config.eval_batch_size,
        shuffle=False,
        collate_fn=batch_collator,
        num_workers=pretrain_config.num_workers,
        pin_memory=True,
    )

    return train_loader, valid_loader