# Applicable to tSC, sSC

from pathlib import Path

import pandas as pd

dataset_dir = Path("../../../dataset/StoryCloze")
units_dir = Path("../../experiment/units/StoryCloze")
output_dir = Path("../../experiment/evalset/StoryCloze")

output_dir.mkdir(parents=True, exist_ok=True)


def normalize_id(id: str):
    num = id.split("_")[0].zfill(4)
    return num + "_" + "_".join(id.split("_")[1:])


def denormalize_id(id: str):
    num = str(int(id.split("_")[0]))
    return num + "_" + "_".join(id.split("_")[1:])


for sc in ["tSC", "sSC"]:
    units_path = units_dir / sc
    dataset_path = dataset_dir / sc
    output_path = output_dir / sc
    for units_csv in units_path.iterdir():
        # if "fixed" not in units_csv.name:
        #     continue
        df = pd.read_csv(units_csv)
        df["id"] = df["id"].map(normalize_id)
        df.sort_values("id", inplace=True)
        raw_texts = []
        for (_, row1), (_, row2) in zip(df[::2].iterrows(), df[1::2].iterrows()):
            id1, cor1 = row1["id"].split("_")[1:]
            id2, cor2 = row2["id"].split("_")[1:]
            assert id1 == id2
            assert cor1 == "correct"
            assert cor2 == "incorrect"
        for _, row in df.iterrows():
            text_path = dataset_path / f"{denormalize_id(row['id'])}.txt"
            with open(text_path) as f:
                raw_texts.append(f.read().strip())
        df["raw_text"] = raw_texts
        df.to_csv(output_path / units_csv.name, index=False)
