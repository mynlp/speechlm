from collections import Counter, defaultdict

import pandas as pd

settings = [
    f"fixed_{MS}-{K}_dedup"
    for MS in [20, 40, 80, 120, 160, 200, 240, 280]
    for K in [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
]
dataset_path = "sLM21/syntactic/test"
seed = 0

print("setting\ttask_type\tcorrect\tincorrect")

for setting in settings:
    evalset_csv = f"../../experiment/evalset/{dataset_path}/{setting}.csv"
    df_evalset = pd.read_csv(evalset_csv)

    task_types = df_evalset["type"][0::2]

    totals = dict(Counter(task_types))

    summary = defaultdict(lambda: defaultdict(float))
    for (i, cor_case), (_, incor_case) in zip(
        df_evalset.iloc[::2].iterrows(),
        df_evalset.iloc[1::2].iterrows(),
    ):
        summary[cor_case["type"]]["correct"] += len(cor_case["text"].split())
        summary[cor_case["type"]]["incorrect"] += len(incor_case["text"].split())

    for task_type, summary_of_task_type in summary.items():
        summary_of_task_type["correct"] /= totals[task_type]
        summary_of_task_type["incorrect"] /= totals[task_type]
        print(
            f"{setting}\t{task_type}\t{summary_of_task_type['correct']}\t{summary_of_task_type['incorrect']}"
        )
