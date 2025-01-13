# This script merges the split files into a single file.
# Intended to be used on units csv file.

from pathlib import Path

from tqdm import tqdm

path = Path("../../experiment/units/LibriLight/large-segmented")

# list up all the files inside path
N = 16
unit_files = list((path / "split0").glob("**/*.csv"))
for unit_file in tqdm(unit_files):
    unit_file_rel = unit_file.relative_to(path / "split0")
    # if unit_file_rel.stem.startswith("pure"):
    #     continue
    to_merge = [path / f"split{i}" / unit_file_rel for i in range(N)]
    output_path = path / "merged" / unit_file_rel.name

    # from pprint import pprint
    # pprint(to_merge)
    # pprint(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # merge files in to_merge into output_path
    # for 1 <= i <= N, remove the first row and concatenate the rest of the rows
    with open(output_path, "w") as f:
        for i in range(N):
            with open(to_merge[i], "r") as g:
                if i != 0:
                    next(g)
                f.write(g.read())
