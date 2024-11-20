import argparse
from logging import Logger
from pathlib import Path

import textgrid
from tqdm import tqdm

import speechlm.eval_segmentation_kamperh as eval
from speechlm.utils import generate_aligned_path, get_logger


def get_boundaries_from_boundary_file(path: Path) -> list[bool]:
    with path.open() as f:
        # intervals should be in [10ms], so divide values (in [ms]) by 10.
        intervals = [(0, int(float(line.strip())) // 10, "") for line in f]
    return eval.intervals_to_boundaries(intervals)


def get_boundaries_from_textgrid_file(path: Path, unit: str) -> list[bool]:
    def _int_ms(time: str) -> int:
        # intervals should be in [10ms], so multiply values (in [s] = [1000ms]) by 100.
        return int(float(time) * 100)

    intervals: list[tuple[float, float, str]] = []
    tg = textgrid.TextGrid.fromFile(path)
    assert isinstance(tg, textgrid.TextGrid)
    if unit == "word":
        annotations = tg[0]
    else:  # phoneme
        annotations = tg[1]
    for a in annotations:
        if not a.mark:
            continue
        intervals.append((_int_ms(a.minTime), _int_ms(a.maxTime), a.mark))
    return eval.intervals_to_boundaries(intervals)


def evaluate(gold_root_path: Path, pred_root_path: Path, unit: str, logger: Logger):
    all_gold: list[list[float]] = []
    all_pred: list[list[float]] = []
    for pred_path in tqdm(list(pred_root_path.glob("**/*.txt"))):
        gold_path = generate_aligned_path(
            gold_root_path, pred_root_path, pred_path, ".TextGrid"
        )
        if not gold_path.exists():
            logger.info(f"Alignment not found: {gold_path.stem}")
            continue
        gold_boundaries = get_boundaries_from_textgrid_file(gold_path, unit)
        pred_boundaries = get_boundaries_from_boundary_file(pred_path)
        all_gold.append(gold_boundaries)
        all_pred.append(pred_boundaries)
    precision, recall, f = eval.score_boundaries(all_gold, all_pred, 2)
    os = eval.get_os(precision, recall)
    r_val = eval.get_rvalue(precision, recall)
    logger.info(f"Prec.:\t{precision * 100}")
    logger.info(f"Rec.:\t{recall * 100}")
    logger.info(f"F1:\t{f * 100}")
    logger.info(f"OS:\t{os}")
    logger.info(f"R-val:\t{r_val * 100}")


def main(args: argparse.Namespace, logger: Logger):
    evaluate(Path(args.gold_path), Path(args.pred_path) / args.unit, args.unit, logger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unit",
        help="choose unit type",
        default="word",
        choices=["word", "phoneme"],
    )
    parser.add_argument(
        "--pred_path",
        help="path to predicted boundaries",
        default="/data/skando/speechLM/experiment/boundaries/LibriSpeech/train-clean-100",
    )
    parser.add_argument(
        "--gold_path",
        help="path to gold boundaries (textgrid alignments)",
        default="/data/skando/dataset/LibriSpeech-alignments/train-clean-100",
    )
    args = parser.parse_args()
    logger = get_logger()

    main(args, logger)
