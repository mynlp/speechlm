from typing import List

import torch

from speechlm.kmeans import extract_boundary_level_features


def test_extract_boundary_level_features():
    features = torch.rand(int(470 / 20) + 5, 768)
    boundaries: List[float] = [0, 50, 80, 160, 250, 370, 400, 470]
    pooled_features = extract_boundary_level_features(features, boundaries)

    assert len(pooled_features) == len(boundaries)


def test_extract_boundary_level_features_narrow():
    features = torch.rand(int(30 / 20) + 5, 768)
    boundaries: List[float] = [0, 10, 20, 30]
    pooled_features = extract_boundary_level_features(features, boundaries)

    assert len(pooled_features) == len(boundaries)


def test_extract_boundary_level_features_tail():
    features = torch.rand(2, 768)
    boundaries: List[float] = [0, 20, 40]
    pooled_features = extract_boundary_level_features(features, boundaries)

    assert len(pooled_features) == len(boundaries)


def test_extract_boundary_level_features_zero():
    features = torch.rand(5, 768)
    boundaries: List[float] = [0]
    pooled_features = extract_boundary_level_features(features, boundaries)

    assert len(pooled_features) == len(boundaries)


def test_extract_boundary_level_features_nothing():
    features = torch.rand(5, 768)
    boundaries: List[float] = []
    pooled_features = extract_boundary_level_features(features, boundaries)

    assert len(pooled_features) == len(boundaries)
    assert pooled_features.size()[1] == 768
