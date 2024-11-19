import argparse
from logging import Logger
from pathlib import Path

import textgrid
from tqdm import tqdm

import speechlm.eval_segmentation_kamperh as eval
from speechlm.utils import generate_aligned_path, get_logger


def get_boundaries_from_boundary_file(path: Path) -> list[float]:
    with path.open() as f:
        boundaries = [float(line.strip()) for line in f]
    return boundaries


def get_boundaries_from_textgrid_file(path: Path, unit: str) -> list[float]:
    boundaries: list[float] = []
    tg = textgrid.TextGrid.fromFile(path)
    assert isinstance(tg, textgrid.TextGrid)
    if unit == "word":
        annotations = tg[0]
    else:  # phoneme
        annotations = tg[1]
    for a in annotations:
        if not a.mark:
            continue
        boundaries.append(float(a.minTime) * 1000)
    return boundaries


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

    logger.info("Starting kmeans script")
    logger.info("Created output directories")

    main(args, logger)
