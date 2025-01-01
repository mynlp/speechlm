import argparse
import os
import pickle
import random
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

SECOND_THRESHOLD = 300
unit_type = "phoneme"


def sample_from_distribution(prob_dict):
    keys = list(prob_dict.keys())
    probabilities = list(prob_dict.values())

    return int(random.choices(keys, weights=probabilities, k=1)[0])


def sample_boundaries(duration: float, distribution) -> str:
    # return str: "b1 b2 b3..."
    boundaries = ""
    b = 0
    while True:
        b += sample_from_distribution(distribution)
        if b >= duration:
            break
        boundaries += f"{str(b)} "
    return boundaries.strip()


def fixed_boundaries(duration: float, average: float) -> str:
    # return str: "b1 b2 b3..."
    boundaries = ""
    b = 0
    while True:
        b += average
        if b >= duration:
            break
        boundaries += f"{str(b)} "
    return boundaries.strip()


def main(args: argparse.Namespace):
    unit_type, strategy = args.setting.split("-")
    print(unit_type, strategy)
    with open(
        f"./analysis/boundary-distribution/{unit_type}-distribution.pkl", "rb"
    ) as f:
        distribution = pickle.load(f)
    y = list(distribution.values())
    n = int(sum(y))
    average = round(sum([k * v for k, v in distribution.items()]) / n)
    print(average)

    boundary_path = Path(f"{args.output_boundary_path}/{args.setting}/boundaries.tsv")
    os.makedirs(boundary_path.parent, exist_ok=True)
    with open(boundary_path, "w") as f:
        f.write("path\tboundary\n")

    for audio_path in tqdm(list(Path(args.audio_root_path).glob("**/*.flac"))):
        audio, sr = sf.read(audio_path)
        duration = 1000 * len(audio) / sr  # (ms)
        if duration > 1000 * SECOND_THRESHOLD:
            continue
        if strategy == "sampled":
            boundaries = sample_boundaries(duration, distribution)
        else:  # strategy == "fixed"
            boundaries = fixed_boundaries(duration, average)
        with open(boundary_path, "a") as f:
            f.write(f"{audio_path}\t{boundaries.strip()}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--setting",
        default="phoneme-fixed",
        choices=["phoneme-fixed", "phoneme-sampled", "word-fixed", "word-sampled"],
    )
    parser.add_argument(
        "--audio_root_path",
        default="/work/gk77/k77035/dataset/LibriLight/small-segmented",
    )
    parser.add_argument(
        "--output_boundary_path",
        default="../experiment/boundaries/LibriLight/small-segmented",
    )
    args = parser.parse_args()
    main(args)
