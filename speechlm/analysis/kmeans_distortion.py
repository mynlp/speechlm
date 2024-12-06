import argparse
import pickle

import numpy as np
from matplotlib import pyplot as plt

from speechlm.utils import get_logger

logger = get_logger()


def main(args: argparse.Namespace):
    distortions_map = {}
    for unit_type in ["pure", "phoneme", "word"]:
        distortions = []
        if unit_type == "pure":
            Ks = [64, 128, 256, 512, 1024, 2048, 4096]
            labels = 18088388
        elif unit_type == "phoneme":
            Ks = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
            labels = 4489428
        else:  # "word"
            Ks = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
            labels = 1221077
        for K in Ks:
            with open(f"{args.kmeans_path}/{unit_type}-{K}.pickle", mode="rb") as f:
                kmeans = pickle.load(f)

            distortions.append(kmeans.inertia_ / labels)

        plt.plot(Ks, distortions, marker="o")
        plt.xlabel("Number of clusters")
        plt.ylabel("Normalized Distortion")
        plt.savefig(f"./distortion-plots/{unit_type}.png")
        plt.clf()
        plt.close()

        distortions_map[unit_type] = distortions

    Ks = [64, 128, 256, 512, 1024, 2048, 4096]
    plt.plot(
        Ks,
        np.array(distortions_map["pure"]),
        marker="o",
        label="pure",
    )
    Ks = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    plt.plot(
        Ks,
        np.array(distortions_map["phoneme"]),
        marker="o",
        label="phoneme",
    )
    plt.plot(
        Ks,
        np.array(distortions_map["word"]),
        marker="o",
        label="word",
    )
    plt.legend()
    plt.xlabel("Number of clusters")
    plt.ylabel("Normalized Distortion")
    plt.savefig("./distortion-plots/all_summary.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kmeans_path",
        help="path to output kmeans model (.pickle)",
        default="/data/skando/speechLM/experiment/kmeans",
    )
    args = parser.parse_args()

    main(args)
