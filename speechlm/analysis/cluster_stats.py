import argparse
from collections import Counter
from pathlib import Path

from matplotlib import pyplot as plt
from tqdm import tqdm


def main(args: argparse.Namespace):
    clusters: list[str] = []
    for p in tqdm(list(Path(args.units_path).glob("**/*.txt"))):
        with p.open() as f:
            for line in f:
                clusters.append(line.strip())

    counter = Counter(clusters)
    counter_sorted = sorted(counter.items(), key=lambda x: x[1], reverse=True)

    x = [k for (k, _) in counter_sorted]
    y = [v for (_, v) in counter_sorted]

    plt.plot(x, y)
    # TODO: change output file name w.r.t. input
    plt.savefig("./plots/cluster_freq.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--units_path",
        default="/data/skando/speechLM/experiment/units/librispeech/train-clean-100",
    )
    args = parser.parse_args()
    main(args)
