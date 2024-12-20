# Applicable to sBLIMP, sWUGGY, prosAudit

import csv
from collections import defaultdict
from pathlib import Path


def generate_line(d: dict[str, str], columns: list[str]):
    line = ""
    for column in columns:
        line += f"{d[column]},"
    return line[:-1] + "\n"


# create dict for gold csv with keys (id, voice, correct)
dataset = defaultdict(lambda: defaultdict(lambda: defaultdict(dict[str, str])))
dataset_path = Path("/data/skando/dataset/sLM21/syntactic/dev")
gold_csv = dataset_path / "gold.csv"
with gold_csv.open() as f:
    reader = csv.DictReader(f)
    columns = list(reader.fieldnames)
    for row in reader:
        dataset[row["id"]][row["voice"]][row["correct"]] = row
columns.append("text")


# create evalset by concatenating units
units_path = Path("/data/skando/speechLM/experiment/units/sLM21/syntactic/dev/")
for units_csv in units_path.iterdir():
    if "csv" not in units_csv.name:
        continue
    if "dedup" not in units_csv.name:
        continue

    output_path = Path(
        f"/data/skando/speechLM/experiment/evalset/sLM21/syntactic/dev/{units_csv.name}"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    units_dict = {}
    with units_csv.open() as f:
        for unit in csv.DictReader(f):
            units_dict[unit["id"]] = unit["text"].strip()

    with output_path.open("w") as f:
        f.write(",".join(columns) + "\n")

    for id, voice_correct in dataset.items():
        for voice, correct in voice_correct.items():
            incor = correct["0"]
            cor = correct["1"]
            incor["text"] = units_dict[incor["filename"]]
            cor["text"] = units_dict[cor["filename"]]
            with open(output_path, "a") as f:
                f.write(generate_line(cor, columns))
                f.write(generate_line(incor, columns))
