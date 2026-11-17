from configs import PretrainDatasetConfig, TokenizerConfig
from datasets import load_dataset
from tokenizers import Tokenizer, AddedToken
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Digits, Sequence
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer


def new_tokenizer() -> Tokenizer:
    tokenizer_config = TokenizerConfig()
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = Sequence([ByteLevel(add_prefix_space=False), Digits(individual_digits=True)])
    tokenizer.post_process = ByteLevelProcessor(train_offsets=False)
    tokenizer.decoder = ByteLevelDecoder()

    special_tokens = [
        AddedToken(token, special=True, normalized=False)
        for token in [
            tokenizer_config.pad_token,
            tokenizer_config.bos_token,
            tokenizer_config.eos_token,
        ]
    ]

    trainer = BpeTrainer(
        vocab_size=tokenizer_config.vocab_size,
        special_tokens=special_tokens,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    def batch_iterator(batch_size=1000):
        dataset_config = PretrainDatasetConfig()
        text_dataset = load_dataset(dataset_config.dataset_name, name=dataset_config.subset, split="train")
        for batch in text_dataset.iter(batch_size):
            yield batch[dataset_config.text_column]

    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)

    tokenizer.save(tokenizer_config.tokenizer_path)
    return tokenizer

# test
if __name__ == "__main__":
    tokenizer = new_tokenizer()
    tokens = tokenizer.encode("hello world")
    print(tokens.tokens)