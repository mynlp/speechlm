import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from speechlm.utils import get_logger

logger = get_logger()


color_map = {
    "2048": "red",
    "4096": "blue",
    "8192": "green",
    "16384": "purple",
}


def plot_unit_freq(
    unit_type: str,
    units_path: str,
    output_path: str,
):
    plot_path = f"{output_path}/{unit_type}.png"
    os.makedirs(Path(plot_path).parent, exist_ok=True)
    for K in ["2048", "4096", "8192", "16384"]:
        print("K: ", K)
        # units: list[str] = []
        units_dedup: list[str] = []
        # units_path = Path(units_path) / f"{unit_type}-{K}.csv"
        units_dedup_path = Path(units_path) / f"{unit_type}-{K}_dedup.csv"

        print("Extracting units...")
        # units = extract_units(units_path)
        units_dedup = extract_units(units_dedup_path)

        # logger.info(f"Unit type: \t{unit_type}")
        # logger.info(f"#(token): \t{len(units):,}")
        # logger.info(f"#(token_dedup): {len(units_dedup):,}")

        print("Counting frequency of units...")
        counter = Counter(units_dedup)
        counter_sorted = sorted(counter.items(), key=lambda x: x[1], reverse=True)

        rank = [i + 1 for i in range(len(counter_sorted))]
        freq = [v for (_, v) in counter_sorted]

        plt.plot(np.log10(rank), np.log10(freq), label=f"K={K}", color=color_map[K])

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
    plot_unit_freq(args.unit_type, args.units_path, args.output_path)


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
        "--output_path",
        default="/data/skando/speechLM/speechlm/analysis/freq-plots/LibriSpeech/train-clean-360",
    )
    args = parser.parse_args()
    main(args)
