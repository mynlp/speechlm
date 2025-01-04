import argparse
import os
import pickle
import random
from multiprocessing import Pool
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

SECOND_THRESHOLD = 300


def sample_from_distribution(prob_dict):
    keys = list(prob_dict.keys())
    probabilities = list(prob_dict.values())
    return int(random.choices(keys, weights=probabilities, k=1)[0])


def sample_boundaries(duration: float, distribution) -> str:
    boundaries = ""
    b = 0
    while True:
        b += sample_from_distribution(distribution)
        if b + 20 >= duration:
            break
        boundaries += f"{str(b)} "
    return boundaries.strip()


def fixed_boundaries(duration: float, average: float) -> str:
    boundaries = ""
    b = 0
    while True:
        b += average
        if b + 20 >= duration:
            break
        boundaries += f"{str(b)} "
    return boundaries.strip()


def process_audio_file(args):
    audio_path, distribution, strategy, average = args
    try:
        audio, sr = sf.read(audio_path)
        duration = int(1000 * len(audio) / sr)  # (ms)
        if duration > 1000 * SECOND_THRESHOLD:
            return None

        if strategy == "sampled":
            boundaries = sample_boundaries(duration, distribution)
        else:  # strategy == "fixed"
            boundaries = fixed_boundaries(duration, average)

        return f"{audio_path}\t{boundaries.strip()}\n"
    except Exception:
        return None


def main(args: argparse.Namespace):
    print(args.audio_root_path)
    unit_type, strategy = args.setting.split("-")
    print(unit_type, strategy)

    with open(
        f"./analysis/boundary-distribution/{unit_type}-distribution.pkl", "rb"
    ) as f:
        distribution = pickle.load(f)

    y = list(distribution.values())
    n = int(sum(y))
    average = round(sum([k * v for k, v in distribution.items()]) / n)
    print(f"Average boundary step: {average}")

    boundary_path = Path(f"{args.output_boundary_path}/{args.setting}/boundaries.tsv")
    os.makedirs(boundary_path.parent, exist_ok=True)

    audio_files = list(Path(args.audio_root_path).glob("**/*.flac"))

    with Pool(processes=args.n_process) as pool:
        tasks = [
            (audio_path, distribution, strategy, average) for audio_path in audio_files
        ]
        results = list(tqdm(pool.imap(process_audio_file, tasks), total=len(tasks)))

    with open(boundary_path, "w") as f:
        f.write("path\tboundary\n")
        for result in results:
            if result:
                f.write(result)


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
    parser.add_argument(
        "--n_process",
        type=int,
        default=64,
        help="Number of parallel processes to use.",
    )
    args = parser.parse_args()
    main(args)
