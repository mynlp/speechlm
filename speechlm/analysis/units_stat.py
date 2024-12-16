import argparse
import csv
from logging import Logger
from pathlib import Path

from speechlm.utils import get_logger


def extract_units(units_path: Path) -> list[list[str]]:
    total_units: list[list[str]] = []
    with units_path.open() as f:
        data = csv.DictReader(f)
        for row in data:
            units = [unit.strip() for unit in row["text"].split()]
            total_units.append(units)
    return total_units


def main(args: argparse.Namespace, logger: Logger):
    K = 16
    units_path = Path(args.units_path) / f"{args.unit_type}-{K}_dedup.csv"
    total_units = extract_units(units_path)
    # flatten the list
    units = [unit for units in total_units for unit in units]
    logger.info(f"#(token): \t{len(units)}")
    logger.info(f"avg #(token): \t{len(units)/len(total_units)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unit_type",
        default="pure",
        choices=["word", "phoneme", "pure"],
    )
    parser.add_argument(
        "--units_path",
        default="/data/skando/speechLM/experiment/units/LibriLight/small-segmented",
    )
    args = parser.parse_args()
    logger = get_logger()
    main(args, logger)
