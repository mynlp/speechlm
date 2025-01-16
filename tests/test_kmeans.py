import torch

from speechlm.kmeans import (
    extract_boundary_level_features,
    get_fixed_boundaries,
    read_boundary_file,
)


def test_read_boundary_file():
    boundary_dict = read_boundary_file("./tests/mockdata/mock_boundaries.txt")
    assert boundary_dict == {"/path/to/audio.wav": [0, 120, 140, 260]}


def test_get_fixed_boundaries():
    boundaries = get_fixed_boundaries(40, 6)
    assert boundaries == [0, 40, 80]

    boundaries = get_fixed_boundaries(80, 6)
    assert boundaries == [0, 80]

    boundaries = get_fixed_boundaries(120, 6)
    assert boundaries == [0]


def test_extract_boundary_level_features():
    features = torch.rand(int(470 / 20) + 5, 768)
    boundaries: list[int] = [0, 50, 80, 160, 250, 370, 400, 470]
    pooled_features = extract_boundary_level_features(features, boundaries)

    assert len(pooled_features) == len(boundaries)


def test_extract_boundary_level_features_narrow():
    features = torch.rand(int(30 / 20) + 5, 768)
    boundaries: list[int] = [0, 10, 20, 30]
    pooled_features = extract_boundary_level_features(features, boundaries)

    assert len(pooled_features) == len(boundaries)


def test_extract_boundary_level_features_tail():
    features = torch.rand(2, 768)
    boundaries: list[int] = [0, 20, 40]
    pooled_features = extract_boundary_level_features(features, boundaries)

    assert len(pooled_features) == len(boundaries)


def test_extract_boundary_level_features_zero():
    features = torch.rand(5, 768)
    boundaries: list[int] = [0]
    pooled_features = extract_boundary_level_features(features, boundaries)

    assert len(pooled_features) == len(boundaries)
