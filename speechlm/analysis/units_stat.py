import argparse
import csv
import os
from logging import Logger
from pathlib import Path

from tqdm import tqdm

from speechlm.utils import get_logger

OVER_SIZE_LIMIT = 200_000_000

csv.field_size_limit(OVER_SIZE_LIMIT)


def get_totals(units_path: Path) -> list[int]:
    totals: list[int] = []
    with units_path.open() as f:
        data = csv.DictReader(f)
        for row in tqdm(data):
            totals.append(len(row["text"].split()))
    return totals


def get_stats(args: argparse.Namespace, K: int, dedup: bool):
    if dedup:
        units_path = Path(args.units_path) / f"{args.unit_type}-{K}_dedup.csv"
    else:
        units_path = Path(args.units_path) / f"{args.unit_type}-{K}.csv"
    totals = get_totals(units_path)
    if dedup:
        return f"{K},dedup,{sum(totals)},{round(sum(totals) / len(totals))}\n"
    else:
        return f"{K},asis,{sum(totals)},{round(sum(totals) / len(totals))}\n"


def main(args: argparse.Namespace, logger: Logger):
    csv_path = Path(f"stats/{args.dataset_name}/{args.unit_type}.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w") as f:
        f.write("K,dedup,total,avg\n")
        for K in tqdm([128, 256, 512, 1024, 2048, 4096, 8192, 16384]):
            f.write(get_stats(args, K, dedup=False))
            f.write(get_stats(args, K, dedup=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unit_type",
        default="fixed_20",
        help="fixed_20, phoneme, syllable, word, ...",
    )
    parser.add_argument(
        "--units_path",
        default="../../experiment/units/LibriSpeech/train",
    )
    parser.add_argument(
        "--dataset_name",
        default="LibriSpeech",
    )
    args = parser.parse_args()
    logger = get_logger()
    os.makedirs("stats", exist_ok=True)
    main(args, logger)
