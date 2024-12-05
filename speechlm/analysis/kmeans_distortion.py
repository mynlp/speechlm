import argparse
import pickle

from matplotlib import pyplot as plt

from speechlm.utils import get_logger

logger = get_logger()


def main(args: argparse.Namespace):
    # TODO: current pure
    # Ks = [
    #     "64",
    #     "128",
    #     "512",
    #     "1024",
    #     "2048",
    # ]
    # TODO: current phoneme
    # Ks = ["64", "256", "1024", "2048"]
    # TODO: current word
    Ks = ["1024", "2048", "4096", "8192", "16384"]
    distortions = []
    for K in Ks:
        with open(f"{args.kmeans_path}/{args.unit_type}-{K}.pickle", mode="rb") as f:
            kmeans = pickle.load(f)

        distortions.append(kmeans.inertia_)

    plt.plot(Ks, distortions, marker="o")
    plt.xlabel("Number of clusters")
    plt.ylabel("Distortion")
    plt.savefig(f"./distortion-plots/{args.unit_type}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kmeans_path",
        help="path to output kmeans model (.pickle)",
        default="/data/skando/speechLM/experiment/kmeans",
    )
    parser.add_argument(
        "--unit_type",
        help="Setting to train kmeans. If you set either 'phoneme', 'syllable', or 'word', don't forget to specify --boundary_path properly.",
        default="pure",
        choices=["pure", "phoneme", "word"],
    )
    args = parser.parse_args()

    main(args)
