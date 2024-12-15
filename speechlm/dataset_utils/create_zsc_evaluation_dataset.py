# TODO: This is currently specific for sBLIMP, but should be generalized for any dataset

import csv
from pathlib import Path


def generate_line(d: dict[str, str], columns: str):
    columns_list = columns.strip().split(",")
    line = ""
    for column in columns_list:
        line += f"{d[column]},"
    return line[:-1] + "\n"


K = 8192
dedup = "_dedup"  # ""

dataset_path = Path("/data/skando/dataset/sLM21/syntactic/dev")
gold_csv = dataset_path / "gold.csv"
units_csv = Path(
    f"/data/skando/speechLM/experiment/units/sLM21/syntactic/dev/word-{K}{dedup}.csv"
)
output_path = Path(
    f"/data/skando/speechLM/experiment/evalset/sLM21/syntactic/dev/word-{K}{dedup}.csv"
)
output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("w") as f:
    f.write("id,text\n")

units_dict = {}
with units_csv.open() as f:
    units = csv.DictReader(f)
    for unit in units:
        units_dict[unit["id"]] = unit["text"].strip()

with gold_csv.open() as f:
    dataset = list(csv.DictReader(f))
    for incor, cor in zip(dataset[::2], dataset[1::2]):
        assert cor["id"] == incor["id"]
        assert cor["voice"] == incor["voice"]
        assert cor["correct"] == "1"
        assert incor["correct"] == "0"
        if incor["filename"] not in units_dict:
            print(f"WARNING: Skipping {incor['filename']}")
            continue
        if cor["filename"] not in units_dict:
            print(f"WARNING: Skipping {cor['filename']}")
            continue
        incor["text"] = units_dict[incor["filename"]]
        cor["text"] = units_dict[cor["filename"]]
        with open(output_path, "a") as g:
            g.write(f"{incor['filename']},{units_dict[incor['filename']]}\n")
            g.write(f"{cor['filename']},{units_dict[cor['filename']]}\n")
