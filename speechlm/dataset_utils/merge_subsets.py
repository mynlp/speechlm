# This script merges the small, medium, and large subsets of LibriLight into a single file.

import os
from pathlib import Path

from tqdm import tqdm


def replace_line(line: str) -> str:
    # aa,bb,0 1 2 -> "aa,bb",0 1 2
    id, units = line.rsplit(",", 1)
    if "," in id:
        id = '"' + id + '"'
    return f"{id},{units}"


path = Path("../../experiment/units/LibriLight")


unit_files = os.listdir(path / "medium-segmented/merged")
unit_files = [
    f"{setting}-16384{dedup}.csv"
    for setting in ["phoneme-fixed", "phoneme-sampled", "word-fixed", "word-sampled"]
    for dedup in ["", "_dedup"]
]
for unit_file in tqdm(unit_files):
    output_path = path / unit_file
    with open(output_path, "w") as f:
        with open(path / "large-segmented/merged" / unit_file, "r") as g:
            for line in g:
                f.write(replace_line(line))
        with open(path / "medium-segmented/merged" / unit_file, "r") as g:
            i = 0
            # skip the first row
            for line in g:
                if i == 0:
                    i += 1
                    continue
                f.write(replace_line(line))
        with open(path / "small-segmented" / unit_file, "r") as g:
            i = 0
            # skip the first row
            for line in g:
                if i == 0:
                    i += 1
                    continue
                f.write(replace_line(line))
