import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from transformers import AutoTokenizer

from speechlm.utils import get_logger

logger = get_logger()


color_map = {
    "word-16384_dedup": "red",
    "phoneme-16384_dedup": "blue",
    "pure-16384_dedup": "green",
    "word-gold": "black",
}


def extract_units(units_path: Path) -> list[str]:
    units: list[str] = []
    with units_path.open() as f:
        data = csv.DictReader(f)
        for row in data:
            units += [unit.strip() for unit in row["text"].split()]
    return units


def extract_units_bpe(units_path: Path, tokenizer) -> list[str]:
    units: list[str] = []
    with units_path.open() as f:
        data = csv.DictReader(f)
        for row in data:
            units += tokenizer(row["text"])["input_ids"]
    return units


def get_units_rank_freq(units: list[str]) -> tuple[list[int], list[int]]:
    print("Counting frequency of units...")
    counter = Counter(units)
    counter_sorted = sorted(counter.items(), key=lambda x: x[1], reverse=True)

    rank = [i + 1 for i in range(len(counter_sorted))]
    freq = [v for (_, v) in counter_sorted]
    return rank, freq


def plot_unit_freq(
    units_root_path: str,
    output_root_path: str,
    tokenizer_path: str,
):
    plot_path = f"{output_root_path}/compare_bpe.png"
    os.makedirs(Path(plot_path).parent, exist_ok=True)
    # NOTE: To obtain word-gold.csv, execute `utits_zipf.py` beforehand
    for setting in [
        "word-16384_dedup",
        "phoneme-16384_dedup",
        "pure-16384_dedup",
        "word-gold",
    ]:
        units_path = Path(units_root_path) / f"{setting}.csv"
        if setting != "word-gold":
            print("Extracting units...")
            units = extract_units(units_path)
            rank, freq = get_units_rank_freq(units)
        else:  #  "word-gold"
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            print("Extracting units...")
            units = extract_units_bpe(units_path, tokenizer)
            rank, freq = get_units_rank_freq(units)
        unit_type = setting.split("_")[0]
        plt.plot(
            np.log10(rank), np.log10(freq), label=unit_type, color=color_map[setting]
        )

    plt.legend()
    plt.savefig(plot_path)


def main(args: argparse.Namespace):
    plot_unit_freq(args.units_path, args.output_path, args.tokenizer_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--units_path",
        default="../../experiment/units/LibriSpeech/train-clean-360",
    )
    parser.add_argument(
        "--tokenizer_path", default="../../experiment/tokenizer/word-gold_bpe16384"
    )
    parser.add_argument(
        "--output_path",
        default="./freq-plots/LibriSpeech/train-clean-360",
    )
    args = parser.parse_args()
    main(args)
