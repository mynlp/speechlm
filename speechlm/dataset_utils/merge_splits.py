# This script merges the split files into a single file.
# Intended to be used on units csv file.

import os
from pathlib import Path

from tqdm import tqdm

path = Path("../../experiment/units/LibriLight/medium-segmented")

# list up all the files inside path
unit_files = os.listdir(path / "split0")
for unit_file in tqdm(unit_files):
    if unit_file.startswith("pure"):
        continue
    to_merge = [path / f"split{i}" / unit_file for i in range(8)]
    output_path = path / "merged" / unit_file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # merge files in to_merge into output_path
    # for 1 <= i <= 8, remove the first row and concatenate the rest of the rows
    with open(output_path, "w") as f:
        for i in range(8):
            with open(to_merge[i], "r") as g:
                if i != 0:
                    next(g)
                f.write(g.read())
