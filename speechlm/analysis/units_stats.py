import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from speechlm.utils import get_logger

logger = get_logger()


def plot_unit_freq(units: list[str], plot_path: str):
    counter = Counter(units)
    counter_sorted = sorted(counter.items(), key=lambda x: x[1], reverse=True)

    rank = [i + 1 for i in range(len(counter_sorted))]
    freq = [v for (_, v) in counter_sorted]

    plt.plot(np.log10(rank), np.log10(freq))
    os.makedirs(Path(plot_path).parent, exist_ok=True)
    plt.savefig(plot_path)
    plt.close()


def extract_units(units_path: Path) -> list[str]:
    units: list[str] = []
    with units_path.open() as f:
        data = csv.DictReader(f)
        for row in data:
            units += [unit.strip() for unit in row["text"].split()]
    return units


def main(args: argparse.Namespace):
    units: list[str] = []
    units_dedup: list[str] = []
    units_path = Path(args.units_path) / f"{args.unit_type}-{args.K}.csv"
    units_dedup_path = Path(args.units_path) / f"{args.unit_type}-{args.K}_dedup.csv"
    units = extract_units(units_path)
    units_dedup = extract_units(units_dedup_path)
    logger.info(f"Unit type: \t{args.unit_type}")
    logger.info(f"#(token): \t{len(units):,}")
    logger.info(f"#(token_dedup): {len(units_dedup):,}")
    plot_unit_freq(units, f"{args.output_path}/{args.unit_type}-{args.K}.png")
    plot_unit_freq(
        units_dedup, f"{args.output_path}/{args.unit_type}-{args.K}_dedup.png"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unit_type",
        default="pure",
        choices=["word", "phoneme", "pure"],
    )
    parser.add_argument(
        "--K",
        default="1024",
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
