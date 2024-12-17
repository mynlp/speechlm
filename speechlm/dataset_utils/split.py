# This script splits the directories inside a directory into 8 parts and moves them into 8 different directories.
# This is useful for prallelizing segmentation and k-means inference on large dataset such as LibriLight large.

import os
import shutil

# set path to the directory containing the directories to split
path = "../../../dataset/LibriLight/medium-segmented"

# create the list of directories inside path
dir_list = list(
    set(os.listdir(path))
    - set(
        ["split0", "split1", "split2", "split3", "split4", "split5", "split6", "split7"]
    )
)
n = len(dir_list)
print(n)

# split dir_list into 8 parts and move them into 8 different directories
for i in range(8):
    new_path = f"{path}/split{str(i)}"
    os.makedirs(new_path, exist_ok=True)
    if i == 7:
        new_dir_list = dir_list[n * i // 8 :]
    else:
        new_dir_list = dir_list[n * i // 8 : n * (i + 1) // 8]
    for d in new_dir_list:
        shutil.move(f"{path}/{d}", f"{new_path}/{d}")
