import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
import textgrid
from matplotlib import pyplot as plt
from tqdm import tqdm

from speechlm.utils import get_logger

logger = get_logger()


color_map = {
    "64": "red",
    "128": "blue",
    "256": "green",
    "512": "orange",
    "1024": "purple",
    "2048": "brown",
    "4096": "pink",
    "8192": "cyan",
    "16384": "magenta",
    "gold": "black",
}


def get_units_rank_freq(units_path: Path):
    print("Extracting units...")
    units = extract_units(units_path)
    # logger.info(f"#(token): \t{len(units):,}")

    print("Counting frequency of units...")
    counter = Counter(units)
    counter_sorted = sorted(counter.items(), key=lambda x: x[1], reverse=True)

    rank = [i + 1 for i in range(len(counter_sorted))]
    freq = [v for (_, v) in counter_sorted]
    return rank, freq


def create_gold_units(unit_type: str, alignment_path: str, gold_path: str):
    print(f"Writing {unit_type} gold csv file...")
    with open(gold_path, "w") as f:
        f.write("id,text\n")
        for pred_path in tqdm(list(Path(alignment_path).glob("**/*.TextGrid"))):
            tg = textgrid.TextGrid.fromFile(pred_path)
            assert isinstance(tg, textgrid.TextGrid)
            if unit_type == "word":
                annotations = tg[0]
            else:  # phoneme
                annotations = tg[1]
            units = ""
            for a in annotations:
                if not a.mark:
                    continue
                units += f"{a.mark} "
            f.write(f"{pred_path.stem},{units}\n")


def plot_unit_freq(
    unit_type: str,
    units_root_path: str,
    output_root_path: str,
    alignment_path: str,
):
    plot_path = f"{output_root_path}/{unit_type}.png"
    os.makedirs(Path(plot_path).parent, exist_ok=True)
    for K in ["64", "128", "256", "512", "1024", "2048", "4096", "8192", "16384"]:
        print("K: ", K)
        units_path = Path(units_root_path) / f"{unit_type}-{K}_dedup.csv"
        rank, freq = get_units_rank_freq(units_path)
        plt.plot(np.log10(rank), np.log10(freq), label=f"K={K}", color=color_map[K])
    if unit_type == "word" or unit_type == "phoneme":
        gold_path = Path(units_path).with_stem(f"{unit_type}-gold")
        if not gold_path.exists():
            create_gold_units(unit_type, alignment_path, str(gold_path))
        print("Gold alignments")
        rank, freq = get_units_rank_freq(gold_path)
        plt.plot(np.log10(rank), np.log10(freq), label="gold", color=color_map["gold"])

    plt.legend()
    plt.savefig(plot_path)


def extract_units(units_path: Path) -> list[str]:
    units: list[str] = []
    with units_path.open() as f:
        data = csv.DictReader(f)
        for row in data:
            units += [unit.strip() for unit in row["text"].split()]
    return units


def main(args: argparse.Namespace):
    plot_unit_freq(
        args.unit_type, args.units_path, args.output_path, args.alignment_path
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unit_type",
        default="pure",
        choices=["word", "phoneme", "pure"],
    )
    parser.add_argument(
        "--units_path",
        default="/data/skando/speechLM/experiment/units/LibriSpeech/train-clean-360",
    )
    parser.add_argument(
        "--alignment_path",
        default="/data/skando/dataset/LibriSpeech-alignments/train-clean-360",
    )
    parser.add_argument(
        "--output_path",
        default="/data/skando/speechLM/speechlm/analysis/freq-plots/LibriSpeech/train-clean-360",
    )
    args = parser.parse_args()
    main(args)
