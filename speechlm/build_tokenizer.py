import argparse
import csv
import os

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import GPT2Tokenizer, PreTrainedTokenizerFast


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
    parser.add_argument("--dedup", action="store_true")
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
    default_tokenizer = GPT2Tokenizer.from_pretrained("facebook/opt-125m")
    default_tokenizer.save_pretrained(output_path)
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
    )

    with open(train_file, "r") as f:
        reader = csv.DictReader(f)
        texts = [row["text"].strip() for row in reader]
    tokenizer.train_from_iterator(texts, trainer)
    tokenizer.model.save(f"{output_path}")
    # tokenizer.save(f"{output_path}/tokenizer.json")


def build_white_tokenizer(
    output_path: str,
    vocab_size: int,
):
    # default_tokenizer = GPT2Tokenizer.from_pretrained("facebook/opt-125m")
    # default_tokenizer.save_pretrained(output_path)
    # clear merges.txt
    # open(f"{output_path}/merges.txt", "w").close()
    vocab = {str(i): i for i in range(vocab_size)}
    n = len(vocab)
    vocab["<unk>"] = n
    vocab["<pad>"] = n + 1
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.enable_padding(pad_id=n + 1, pad_token="<pad>")
    tokenizer.add_special_tokens(["<unk>", "<pad>"])
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
    )

    hf_tokenizer.save_pretrained(f"{output_path}")


# for testing learned tokenizer
def tokenize(tokenizer: GPT2Tokenizer, text: str):
    encoded_input = tokenizer(text)["input_ids"]
    return tokenizer.decode(encoded_input).split()


def main():
    args = check_argv()
    if args.dedup:
        setting = f"{args.unit_type}-{args.K}_dedup"
    else:
        setting = f"{args.unit_type}-{args.K}"
    train_file = f"{args.units_path}/{setting}.csv"
    if args.setting == "space":
        output_path = f"{args.output_path}/{setting}_space"
    else:
        output_path = f"{args.output_path}/{setting}_bpe{args.bpe_vocab_size}"
    os.makedirs(output_path, exist_ok=True)
    if args.setting == "space":
        build_white_tokenizer(output_path, args.K)
    else:  # "bpe"
        build_bpe_tokenizer(train_file, output_path, args.bpe_vocab_size)


if __name__ == "__main__":
    main()
