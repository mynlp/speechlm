import argparse
import os
from collections import Counter
from logging import Logger
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm

from speechlm.utils import get_logger


def extract_units(unit_list: list[str], dedup: bool = False) -> list[str]:
    units: list[str] = []
    for unit in unit_list:
        if dedup:
            if len(units) == 0:
                units.append(unit)
            elif units[-1] != unit:
                units.append(unit)
        else:
            units.append(unit)
    return units


def plot_unit_freq(units: list[str], plot_path: str):
    counter = Counter(units)
    counter_sorted = sorted(counter.items(), key=lambda x: x[1], reverse=True)

    rank = [i + 1 for i in range(len(counter_sorted))]
    freq = [v for (_, v) in counter_sorted]

    plt.plot(np.log10(rank), np.log10(freq))
    os.makedirs(Path(plot_path).parent, exist_ok=True)
    plt.savefig(plot_path)
    plt.close()


def main(args: argparse.Namespace, logger: Logger):
    units: list[str] = []
    units_dedup: list[str] = []
    units_path = Path(args.units_path) / f"{args.unit_type}-{args.K}"
    for p in tqdm(list(units_path.glob("**/*.txt"))):
        with open(p) as f:
            unit_list: list[str] = [line.strip() for line in f.readlines()]
        units += extract_units(unit_list)
        units_dedup += extract_units(unit_list, dedup=True)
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
        default="2048",
    )
    parser.add_argument(
        "--units_path",
        default="/data/skando/speechLM/experiment/units/LibriSpeech/train-clean-100",
    )
    parser.add_argument(
        "--output_path",
        default="/data/skando/speechLM/speechlm/analysis/freq-plots/LibriSpeech/train-clean-100",
    )
    args = parser.parse_args()
    logger = get_logger()
    main(args, logger)
