import os

import pandas as pd
import torch
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)

os.makedirs("./experiment/result", exist_ok=True)

tqdm.pandas()

unit_type = "word"
setting_column = [f"{unit_type}-{2**i}_dedup" for i in range(7, 15)]
evalset_path_dict = {
    "blimp_dev": "sLM21/syntactic/dev",
    "wuggy_dev": "sLM21/lexical/dev",
    "prosaudit_dev": "prosaudit/english/dev",
    "tSC": "StoryCloze/tSC",
    "sSC": "StoryCloze/sSC",
}


def calculate_log_likelihood(text):
    # トークン化
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to("cuda")
    input_ids = inputs["input_ids"]

    # モデルの出力
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)

    # ロス（負の対数尤度）
    log_likelihood = -outputs.loss.item()
    return log_likelihood


# [setting: {evalset: result}]
results: list[dict[str, str]] = []
for setting in setting_column:
    print(setting)
    result_dict = {"setting": setting}
    for evalset, path in evalset_path_dict.items():
        evalset_path = f"./experiment/evalset/{path}"
        # TODO: save logits for analysis
        result_path = f"./experiment/result/{path}"
        os.makedirs(result_path, exist_ok=True)

        tokenizer_path = f"./experiment/tokenizer/{setting}_space"
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

        model_path = f"./experiment/models/word-1epoch/{setting}_space"
        config = AutoConfig.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=config,
        ).to("cuda")
        model.eval()

        eval_csv = f"{evalset_path}/{setting}.csv"
        df = pd.read_csv(eval_csv)
        df["log_likelihood"] = df["text"].progress_apply(calculate_log_likelihood)

        result_csv = f"{result_path}/{setting}.csv"
        with open(result_csv, "w") as f:
            df["log_likelihood"].to_csv(f, index=False)

        log_likelihood = df["log_likelihood"].values
        correct_likelihoods = log_likelihood[::2]
        incorrect_likelihoods = log_likelihood[1::2]

        result = [
            1 if correct > incorrect else 0
            for correct, incorrect in zip(correct_likelihoods, incorrect_likelihoods)
        ]
        result_dict[evalset] = str(round(sum(result) / len(result), 2))
        print(f"{evalset}\t{str(round(sum(result) / len(result), 2))}")
    results.append(result_dict)

# write results to csv
df = pd.DataFrame(results)
df.to_csv(f"./experiment/result/result-{unit_type}.csv", index=False)
