"""_summary_
Train kmeans model for each setting.
"""

import argparse
import os
import pickle
from pathlib import Path

import pandas as pd
import torch
import torchaudio
from sklearn.cluster import MiniBatchKMeans
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from speechlm.utils import get_logger

logger = get_logger()

FRAME_MS = 20


def get_km_model(
    n_clusters: int = 50,
    init: str = "k-means++",
    max_iter: int = 100,
    batch_size: int = 10000,
    tol: float = 0.0,
    max_no_improvement: int = 100,
    n_init: int = 20,
    reassignment_ratio: float = 0.0,
):
    return MiniBatchKMeans(
        n_clusters=n_clusters,
        init=init,
        max_iter=max_iter,
        batch_size=batch_size,
        verbose=1,
        compute_labels=False,
        tol=tol,
        max_no_improvement=max_no_improvement,
        init_size=None,
        n_init=n_init,
        reassignment_ratio=reassignment_ratio,
    )


def convert_to_feat_idx(b: int):
    return int(b / FRAME_MS)


def assert_nan_inf(x: torch.Tensor, audio_id: str):
    assert not torch.isnan(x).any(), f"{audio_id}: features contain nan"
    assert not torch.isinf(x).any(), f"{audio_id}: features contain inf"


def read_boundary_file(
    boundary_path: str, units_set: set[str] = set()
) -> dict[str, list[int]]:
    boundary_dict: dict[str, list[int]] = {}
    with open(boundary_path) as f:
        for i, line in enumerate(f):
            if i == 0:
                continue
            audio_path, boundary = line.split("\t")
            # force first boundary with `0`
            boundary_dict[audio_path] = [0]
            if Path(audio_path).stem in units_set:
                continue
            if boundary.strip() != "":
                boundary_dict[audio_path] += [
                    int(b) for b in boundary.strip().split(" ")
                ]
    return boundary_dict


def get_fixed_boundaries(width: int, length: int) -> list[int]:
    # [0, width, 2 * width, 3 * width, ..., n * width]
    # where n * width < length * FRAME_MS
    # if no boundary, return [] (width => length * FRAME_MS)
    return list(range(0, length * FRAME_MS, width))


# TODO: Add stride parameter
def extract_boundary_level_features(
    features: torch.Tensor, boundaries: list[int]
) -> torch.Tensor:
    pooled_feature_list: list[torch.Tensor] = []
    idx_1 = 0
    for i in range(len(boundaries) - 1):
        idx_1 = convert_to_feat_idx(boundaries[i])
        idx_2 = convert_to_feat_idx(boundaries[i + 1])
        if idx_1 == idx_2:
            idx_2 += 1
        pooled_feature = features[idx_1:idx_2, :].mean(dim=0)
        assert pooled_feature.nelement() != 0
        pooled_feature_list.append(pooled_feature)
        idx_1 = idx_2
    if idx_1 >= features.size(0):
        idx_1 = features.size(0) - 1
    # mean pooling
    pooled_feature = features[idx_1:, :].mean(dim=0)
    assert pooled_feature.nelement() != 0
    pooled_feature_list.append(pooled_feature)
    return torch.stack(pooled_feature_list)


class AudioDataset(Dataset):
    SECOND_THRESHOLD = 300

    def __init__(self, audio_path_list: list[Path], disable_log: bool = False):
        self.dataset: list[tuple[Path, torch.Tensor]] = self.create_dataset(
            audio_path_list, disable_log
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple[Path, torch.Tensor]:
        return self.dataset[idx]

    def create_dataset(
        self, audio_path_list: list[Path], disable_log: bool
    ) -> list[tuple[Path, torch.Tensor]]:
        dataset: list[tuple[Path, torch.Tensor]] = []
        for audio_path in tqdm(audio_path_list, disable=disable_log):
            waveform, sr = torchaudio.load(str(audio_path))
            if len(waveform[0]) > sr * self.SECOND_THRESHOLD:
                continue
            dataset.append((audio_path, waveform[0]))
        return dataset


def collate_fn(batch: torch.Tensor):
    audio_paths, waveforms = zip(*batch)
    lengths = torch.Tensor([waveform.size(0) for waveform in waveforms])
    padded_waveforms = pad_sequence(waveforms, batch_first=True)
    return audio_paths, padded_waveforms, lengths


def get_embeddings(
    setting: str,
    ssl_model: str,
    audio_path_list: list[Path],
    boundary_dict: dict[str, list[int]],
    layer: int,
    batch_size: int,
    disable_log: bool = False,
) -> dict[Path, torch.Tensor]:
    if disable_log:
        logger.disabled = True
    if ssl_model == "hubert":
        bundle = torchaudio.pipelines.HUBERT_BASE
    else:
        # TBD: set `bundle` conditioned on given ssl_model
        bundle = torchaudio.pipelines.WAV2VEC2_BASE
    cuda = torch.device("cuda")
    logger.info(f"Loading {ssl_model}...")
    model = bundle.get_model()
    model.to(cuda)
    model.eval()

    logger.info("Creating DataLoader...")
    dataset = AudioDataset(audio_path_list, disable_log)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, collate_fn=collate_fn, pin_memory=True
    )

    boundary_level_features_dict: dict[Path, torch.Tensor] = {}
    logger.info("Extracting features...")

    with torch.no_grad():
        for audio_paths, waveforms, lengths in tqdm(dataloader, disable=disable_log):
            waveforms = waveforms.to(cuda)
            lengths = lengths.to(cuda)
            features_batch, length_batch = model.extract_features(
                waveforms, lengths, layer
            )

            for audio_path, features, length in zip(
                audio_paths, features_batch[-1], length_batch
            ):
                if setting == "pure":
                    assert_nan_inf(features, audio_path.stem)
                    boundary_level_features_dict[audio_path] = features.cpu()[
                        : int(length.cpu())
                    ]
                elif setting in ["phoneme", "syllable", "word"]:
                    boundaries = boundary_dict.get(str(audio_path), [])
                    if not boundaries:
                        logger.info(
                            f"Boundary file not found, so skip this case: {audio_path}"
                        )
                        continue
                    boundary_level_features = extract_boundary_level_features(
                        features.cpu()[: int(length.cpu())], boundaries
                    )
                    assert_nan_inf(boundary_level_features, audio_path.stem)
                    assert boundary_level_features.size()[0] == len(boundaries), (
                        audio_path.stem
                    )
                    boundary_level_features_dict[audio_path] = boundary_level_features
                else:
                    assert setting.startswith("fixed_")
                    width = int(setting.split("_")[1].strip())
                    boundaries = get_fixed_boundaries(width, int(length.cpu()))
                    boundary_level_features = extract_boundary_level_features(
                        features.cpu()[: int(length.cpu())], boundaries
                    )
                    assert_nan_inf(boundary_level_features, audio_path.stem)
                    assert boundary_level_features.size()[0] == len(boundaries), (
                        audio_path.stem
                    )
                    boundary_level_features_dict[audio_path] = boundary_level_features

    # Enable log again
    if disable_log:
        logger.disabled = False

    return boundary_level_features_dict


def save_units(
    kmeans: MiniBatchKMeans,
    X_dict: dict[Path, torch.Tensor],
    setting: str,
    boundary_dict: dict[str, list[int]],
    units_path: Path,
    units_dedup_path: Path,
):
    def _dedup(text: str):
        # e.g. "a a a b b a a c" -> "a b a c"
        text_list = text.split()
        dedup_text_list: list[str] = []
        for i, token in enumerate(text_list):
            if i == 0:
                dedup_text_list.append(token)
            elif dedup_text_list[-1] != token:
                dedup_text_list.append(token)
        return " ".join(dedup_text_list)

    for audio_path, X in X_dict.items():
        if setting in ["phoneme", "syllable", "word"]:
            boundaries = boundary_dict.get(str(audio_path), [])
            if len(boundaries):
                clusters = kmeans.predict(X)
            else:
                clusters = []
        else:  # pure or fixed
            clusters = kmeans.predict(X)
        with open(units_path, "a") as f, open(units_dedup_path, "a") as g:
            name = audio_path.stem
            if "," in name:
                name = '"' + name + '"'
            cluster_str = " ".join([str(c) for c in list(clusters)])
            f.write(f"{name},{cluster_str}" + "\n")
            g.write(f"{name},{_dedup(cluster_str)}" + "\n")


def train_kmeans(args: argparse.Namespace) -> None:
    logger.info("===Train Kmeans===")
    embedding_path = f"{args.kmeans_path}/embeddings-{args.setting}.npy"
    boundary_dict = read_boundary_file(args.boundary_path) if args.boundary_path else {}
    if os.path.exists(embedding_path):
        logger.info("Embeddings found. Loading...")
        with open(embedding_path, mode="rb") as f:
            X = pickle.load(f)
        logger.info(X.shape)
    else:
        logger.info(f"Extracting {args.setting} embeddings...")
        audio_path_list = list(Path(args.audio_path).glob(f"**/*.{args.extension}"))
        X_dict = get_embeddings(
            args.setting,
            args.ssl_model,
            audio_path_list,
            boundary_dict,
            args.layer,
            args.batch_size,
        )
        logger.info("Extraction finished.")
        X = torch.cat(list(X_dict.values()), dim=0).numpy().copy()
        logger.info(X.shape)
        # TODO: control saving because it eats up too many memory (52GB at the largest (=pure)).
        with open(embedding_path, mode="wb") as f:
            pickle.dump(X, f)

    logger.info("Training Kmeans...")
    kmeans = get_km_model(n_clusters=args.K)
    kmeans.fit(X)
    # Cast to float (https://github.com/pycaret/pycaret/issues/3774)
    kmeans.cluster_centers_ = kmeans.cluster_centers_.astype(float)

    os.makedirs(args.kmeans_path, exist_ok=True)
    with open(f"{args.kmeans_path}/{args.setting}-{args.K}.pickle", mode="wb") as f:
        pickle.dump(kmeans, f)


def inference_with_kmeans(args: argparse.Namespace):
    logger.info("===Inference with Kmeans===")
    os.makedirs(args.units_path, exist_ok=True)
    units_path = Path(f"{args.units_path}/{args.setting}-{args.K}.csv")
    units_dedup_path = Path(f"{args.units_path}/{args.setting}-{args.K}_dedup.csv")
    if not units_path.exists():
        with open(units_path, "w") as f:
            f.write("id,text\n")
        with open(units_dedup_path, "w") as f:
            f.write("id,text\n")
        units_set: set[str] = set()
    else:
        units_set = set(pd.read_csv(units_path)["id"])
    logger.info(f"Extracting {args.setting} embeddings...")
    with open(f"{args.kmeans_path}/{args.setting}-{args.K}.pickle", mode="rb") as f:
        kmeans = pickle.load(f)
    audio_path_list: list[Path] = []
    for p in Path(args.audio_path).glob(f"**/*.{args.extension}"):
        if p.stem not in units_set:
            audio_path_list.append(p)
    audio_path_list = sorted(audio_path_list)

    offset = 500
    base = 0
    pbar = tqdm(total=len(audio_path_list))
    # TODO: enable boundary_dict in pure setting
    boundary_dict = (
        read_boundary_file(args.boundary_path, units_set) if args.boundary_path else {}
    )
    while base < len(audio_path_list):
        audio_path_list_batch = audio_path_list[base : base + offset]
        X_dict = get_embeddings(
            args.setting,
            args.ssl_model,
            audio_path_list_batch,
            boundary_dict,
            args.layer,
            args.batch_size,
            disable_log=True,
        )
        save_units(
            kmeans,
            X_dict,
            args.setting,
            boundary_dict,
            units_path,
            units_dedup_path,
        )
        base += offset
        pbar.update(offset)


def main(args: argparse.Namespace):
    if args.mode == "train":
        train_kmeans(args)
    elif args.mode == "inference":
        inference_with_kmeans(args)
    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        help="choose mode (train or inference)",
        default="train",
        choices=["train", "inference"],
    )
    parser.add_argument(
        "--setting",
        help=(
            "Setting to train kmeans. If you set either `phoneme`, `syllable`, or `word`, don`t forget to specify --boundary_path properly."
            "For fixed boundary setting, set `fixed_N` where N is the time (ms) of each boundary."
        ),
        default="pure",
        # choices=["pure", "phoneme", "syllable", "word"],
    )
    parser.add_argument(
        "--ssl_model",
        help="Name of SSL model for extracting continuous representation",
        default="hubert",
        choices=["hubert"],  # TODO
    )
    parser.add_argument(
        "--audio_path",
        help="path to the root directory of audio files for learning kmeans / inferring with kmeans",
        default="/work/gk77/k77035/dataset/LibriSpeech/train-clean-100",
    )
    parser.add_argument(
        "--kmeans_path",
        help="path to output / load kmeans model (.pickle)",
        default="/work/gk77/k77035/speechLM/experiment/kmeans",
    )
    parser.add_argument(
        "--boundary_path",
        help="path to the root directory where the predicted boundary files are stored",
    )
    parser.add_argument(
        "--units_path",
        help="path to the root directory where to output units",
    )
    parser.add_argument(
        "--K", help="the number of clusters for K-means", default=2048, type=int
    )
    parser.add_argument(
        "--layer", help="layer of the SSL Transformer", default=9, type=int
    )
    parser.add_argument(
        "--batch_size", help="batch size for loading audio files", default=32, type=int
    )
    parser.add_argument(
        "--extension", help="audio file extension", default="flac", type=str
    )
    args = parser.parse_args()

    logger.info(args)

    logger.info("===Starting kmeans script===")
    logger.info(f"Mode:    {args.mode}")
    logger.info(f"Setting: {args.setting}")
    logger.info(f"K:       {args.K}")

    main(args)
