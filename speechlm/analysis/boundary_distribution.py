import collections
import csv
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

args = sys.argv
unit_type = args[1]
boundary_path = Path(
    f"../../experiment/boundaries/LibriSpeech/train/train-clean-100/{unit_type}/boundaries.tsv"
)

print(unit_type)
segment_width_list = []
print("reading all boundaries")
with boundary_path.open() as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        boundaries = np.array([float(b) for b in row["boundary"].strip().split(" ")])
        segment_width_list.extend(list(boundaries[1:] - boundaries[:-1]))

print("finished reading all boundaries")
c = collections.Counter(segment_width_list)
c_sorted = sorted(c.items(), key=lambda x: x[0])

# save c with pickle
with open(f"./boundary-distribution/{unit_type}-distribution.pkl", "wb") as f:
    pickle.dump(c, f)


x = [k for k, _ in c_sorted]
y = [v for _, v in c_sorted]
n = int(sum(y))
y = [v / n for v in y]
average = sum([k * v for k, v in c_sorted]) / n
freq_total = 0

print(f"average segment width: {average}")

cut = n
prob = 0
median = 0
for i in range(len(y)):
    prob += y[i]
    if prob > np.float64(0.5) and median == 0:
        median = x[i]
    if prob > np.float64(0.999):
        cut = i
        break

print(f"median segment width: {median}")

# plot x, y with line
# plt.plot(x[:cut], y[:cut])
if unit_type == "word":
    # Skip odds because they have very few values
    plt.plot(x[4:cut:2], y[4:cut:2])
else:  # phoneme
    plt.plot(x[:cut], y[:cut])
plt.xlabel("Segment width")
plt.ylabel("Probability")
plt.title("Segment width distribution")
# add note on plt
yrange = max(y) - min(y)
plt.text(x[cut // 2], 0.2 * yrange, f"Average: {average:.2f}", size="xx-large")
plt.text(x[cut // 2], 0.1 * yrange, f"Median: {median:.2f}", size="xx-large")
plt.savefig(f"./boundary-distribution/{unit_type}.png")
