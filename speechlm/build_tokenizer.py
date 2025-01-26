import argparse
import csv
import os
from pathlib import Path

from tokenizers import (
    Tokenizer,
    models,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import PreTrainedTokenizerFast

OVER_SIZE_LIMIT = 200_000_000

csv.field_size_limit(OVER_SIZE_LIMIT)


def check_argv():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokenization",
        default="space",
        choices=["space", "bpe"],
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--units_path",
        default="../experiment/units/LibriSpeech/train/fixed_20-128_dedup.csv",
        help="path to the units file for training BPE tokenizer",
    )
    return parser.parse_args()


def to_kanji(s: str) -> str:
    return "".join([chr(0x4E00 + int(c)) for c in s.split()])


def build_white_tokenizer(
    vocab_size: int,
    output_path: str,
):
    vocab = {str(i): i for i in range(vocab_size)}
    n = len(vocab)
    vocab["<unk>"] = n
    vocab["<pad>"] = n + 1
    vocab["<eos>"] = n + 2
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.enable_padding(pad_id=n + 1, pad_token="<pad>")
    tokenizer.add_special_tokens(["<unk>", "<pad>", "<eos>"])
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="$A <eos>",
        special_tokens=[("<eos>", tokenizer.token_to_id("<eos>"))],
    )
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    hf_tokenizer.save_pretrained(f"{output_path}")


def build_bpe_tokenizer(
    train_file: str,
    vocab_size: int,
    enable_kanji: bool,
    output_path: str,
):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=["<unk>", "<pad>", "<eos>"]
    )
    with open(train_file, "r") as f:
        reader = csv.DictReader(f)
        if enable_kanji:
            texts = [to_kanji(row["text"].strip()) for row in reader]
        else:
            texts = [row["text"].strip() for row in reader]
    tokenizer.train_from_iterator(texts, trainer)
    tokenizer.post_processor = processors.TemplateProcessing(
        single="$A <eos>",
        special_tokens=[("<eos>", tokenizer.token_to_id("<eos>"))],
    )
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    hf_tokenizer.save_pretrained(f"{output_path}")


# for testing learned tokenizer
def tokenize(tokenizer, text: str):
    encoded_input = tokenizer(text)["input_ids"]
    return tokenizer.decode(encoded_input).split()


def main():
    args = check_argv()
    output_dir = "../experiment/tokenizer"
    if args.tokenization == "space":
        output_path = f"{output_dir}/{args.vocab_size}_space"
        os.makedirs(output_path, exist_ok=True)
        build_white_tokenizer(args.vocab_size, output_path)
    else:  # "bpe"
        setting = Path(args.units_path).stem
        output_path = f"{output_dir}/{setting}_bpe{args.vocab_size}"
        os.makedirs(output_path, exist_ok=True)
        enable_kanji = False if "gold" in args.units_path else True
        build_bpe_tokenizer(args.units_path, args.vocab_size, enable_kanji, output_path)


if __name__ == "__main__":
    main()
