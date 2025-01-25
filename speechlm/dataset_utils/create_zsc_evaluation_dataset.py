# Applicable to sBLIMP, sWUGGY, prosAudit

import csv
from collections import defaultdict
from pathlib import Path

dataset_root = Path("../../../dataset")
units_root = Path("../../experiment/units")
output_root = Path("../../experiment/evalset")


def generate_line(d: dict[str, str], columns: list[str]):
    line = ""
    for column in columns:
        line += f"{d[column]},"
    return line[:-1] + "\n"


dataset_num_mapping = {
    Path("sLM21/lexical/test"): 8,
    Path("sLM21/syntactic/test"): 2,
    Path("prosaudit/english/test"): 2,
}

for dataset_name, group_num in dataset_num_mapping.items():
    dataset_dir = dataset_root / dataset_name
    units_dir = units_root / dataset_name
    output_dir = output_root / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # create dict for gold csv with keys (id, voice, correct)
    dataset = defaultdict(lambda: defaultdict(lambda: defaultdict(dict[str, str])))
    gold_csv = dataset_dir / "gold.csv"
    with gold_csv.open() as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames)
        groups = 0
        for row in reader:
            if groups == 0:
                if row["id"] not in dataset:
                    id = row["id"]
                    dataset[id][row["voice"]][row["correct"]] = row
                else:
                    sub_id = 0
                    while id in dataset:
                        sub_id += 1
                        id = f"{row['id']}-{sub_id}"
                    dataset[id][row["voice"]][row["correct"]] = row
            elif groups < group_num:
                assert id.startswith(row["id"])
                dataset[id][row["voice"]][row["correct"]] = row
                if groups == group_num - 1:
                    groups = -1
            groups += 1
    columns.append("text")

    # create evalset by concatenating units
    for units_csv in units_dir.iterdir():
        if "csv" not in units_csv.name:
            continue
        if "fixed" not in units_csv.name:
            continue

        output_path = output_dir / units_csv.name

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
