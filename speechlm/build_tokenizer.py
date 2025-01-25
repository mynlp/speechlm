import argparse
import csv
import os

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
        "--setting",
        default="pure-2048",
        help="setting of the unit (e.g. pure-2048, phoneme-128_dedup, word-gold)",
    )
    parser.add_argument(
        "--bpe_vocab_size",
        type=int,
        default="8192",
    )
    parser.add_argument(
        "--units_path",
        default="../experiment/units/LibriLight/small-segmented",
    )
    parser.add_argument(
        "--output_path",
        default="../experiment/tokenizer",
    )
    return parser.parse_args()


def to_kanji(s: str) -> str:
    return "".join([chr(0x4E00 + int(c)) for c in s.split()])


def build_bpe_tokenizer(
    train_file: str,
    output_path: str,
    vocab_size: int,
    enable_kanji: bool = True,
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


def build_white_tokenizer(
    output_path: str,
    vocab_size: int,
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


# for testing learned tokenizer
def tokenize(tokenizer, text: str):
    encoded_input = tokenizer(text)["input_ids"]
    return tokenizer.decode(encoded_input).split()


def main():
    args = check_argv()
    train_file = f"{args.units_path}/{args.setting}.csv"
    if args.tokenization == "space":
        unit_K = args.setting.split("-")
        assert len(unit_K) == 2, "unit_type must be like '[unit_type]-[K]'"
        if "_" in unit_K[1]:
            K = int(unit_K[1].split("_")[0])
        else:
            K = int(unit_K[1])
        output_path = f"{args.output_path}/{args.setting}_space"
        os.makedirs(output_path, exist_ok=True)
        build_white_tokenizer(output_path, K)
    else:  # "bpe"
        output_path = f"{args.output_path}/{args.setting}_bpe{args.bpe_vocab_size}"
        os.makedirs(output_path, exist_ok=True)
        enable_kanji = False if "gold" in args.setting else True
        build_bpe_tokenizer(train_file, output_path, args.bpe_vocab_size, enable_kanji)


if __name__ == "__main__":
    main()
