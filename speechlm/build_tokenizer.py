import argparse
import csv
import os
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers


def check_argv():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--setting",
        default="space",
        choices=["space", "bpe"],
    )
    parser.add_argument(
        "--unit_type",
        default="pure",
        choices=["word", "phoneme", "pure"],
    )
    parser.add_argument(
        "--K",
        type=int,
        default="2048",
    )
    parser.add_argument(
        "--bpe_vocab_size",
        type=int,
        default="1024",
    )
    parser.add_argument(
        "--units_path",
        default="/data/skando/speechLM/experiment/units/LibriSpeech/train-clean-100",
    )
    parser.add_argument(
        "--output_path",
        default="/data/skando/speechLM/experiment/tokenizer",
    )
    return parser.parse_args()


def build_bpe_tokenizer(
    train_file: str,
    output_path: str,
    vocab_size: int,
):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
    )

    with open(train_file, "r") as f:
        reader = csv.DictReader(f)
        texts = [row["text"].strip() for row in reader]
    tokenizer.train_from_iterator(texts, trainer)
    tokenizer.save(output_path)
    return tokenizer


def build_white_tokenizer(
    output_path: str,
    vocab_size: int,
):
    vocab = {str(i): i for i in range(vocab_size)}
    vocab["[UNK]"] = vocab_size
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(output_path)
    return tokenizer


# for testing
def tokenize(tokenizer: Tokenizer, text: str):
    encoding = tokenizer.encode(text)
    return encoding.tokens


def main():
    args = check_argv()
    train_file = f"{args.units_path}/{args.unit_type}-{args.K}.csv"
    if args.setting == "space":
        output_path = f"{args.output_path}/{args.unit_type}-{args.K}_space.json"
    else:
        output_path = f"{args.output_path}/{args.unit_type}-{args.K}_bpe{args.bpe_vocab_size}.json"
    os.makedirs(Path(output_path).parent, exist_ok=True)
    if args.setting == "space":
        tokenizer = build_white_tokenizer(output_path, args.K)
    else:  # "bpe"
        tokenizer = build_bpe_tokenizer(train_file, output_path, args.bpe_vocab_size)


if __name__ == "__main__":
    main()
