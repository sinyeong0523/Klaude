import os
from configs import PretrainDatasetConfig, TokenizerConfig
from datasets import load_dataset
from tokenizers import Tokenizer, AddedToken
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Digits, Sequence
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer


def new_tokenizer(
    tokenizer_config: TokenizerConfig,
    dataset_config: PretrainDatasetConfig
) -> Tokenizer:
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = Sequence([Digits(individual_digits=True), ByteLevel(add_prefix_space=False)])
    tokenizer.post_processor = ByteLevelProcessor(trim_offsets=False)
    tokenizer.decoder = ByteLevelDecoder()

    special_tokens = [
        AddedToken(token, special=True, normalized=False)
        for token in [
            tokenizer_config.pad_token,
            tokenizer_config.bos_token,
            tokenizer_config.eos_token,
        ]
    ]

    spare_tokens = [AddedToken(f"[UNUSED_{i}]", special=True, normalized=False) for i in range(100)]

    trainer = BpeTrainer(
        vocab_size=tokenizer_config.vocab_size,
        special_tokens=special_tokens+spare_tokens,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    def batch_iterator(batch_size=1000):
        dataset = load_dataset(
            dataset_config.dataset_name,
            name=dataset_config.subset,
            split="train",
            streaming=True,
        )
        for batch in dataset.iter(batch_size):
            yield batch[dataset_config.text_column]

    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)

    tokenizer.save(tokenizer_config.tokenizer_path)
    return tokenizer

def load_tokenizer(
    tokenizer_config: TokenizerConfig,
    dataset_config: PretrainDatasetConfig
) -> Tokenizer:
    path = tokenizer_config.tokenizer_path
    if os.path.isfile(path):
        return Tokenizer.from_file(path)
    else:
        return new_tokenizer(tokenizer_config, dataset_config)
    
# test
if __name__ == "__main__":
    tokenizer_config = TokenizerConfig()
    dataset_config = PretrainDatasetConfig()

    tokenizer = load_tokenizer(tokenizer_config, dataset_config)
    tokens = tokenizer.encode("hello world")
    print(tokens.tokens)