import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--unit_type",
    default="fixed_20",
    help="fixed_20, phoneme, syllable, word, ...",
)
parser.add_argument(
    "--tokenize_mode",
    default="space",
    choices=["space", "bpe16384"],
)
parser.add_argument(
    "--seed",
    default=0,
)
args = parser.parse_args()

os.makedirs("./experiment/result", exist_ok=True)

tqdm.pandas()


def to_kanji(text: str) -> str:
    return "".join([chr(0x4E00 + int(c)) for c in text.split(" ")])


if args.tokenize_mode == "space":
    setting_column = [f"{args.unit_type}-{2**i}_dedup" for i in range(7, 7 + 8)]
else:  # bpe16384
    setting_column = [
        f"{args.unit_type}-{2**i}{dedup}"
        for i in range(6, 10)
        for dedup in ["", "_dedup"]
    ]

evalset_path_dict = {
    "blimp_test": "sLM21/syntactic/test",
    "wuggy_test": "sLM21/lexical/test",
    "prosaudit_test": "prosaudit/english/test",
    "tSC": "StoryCloze/tSC",
    "sSC": "StoryCloze/sSC",
}


def calculate_log_likelihood(text):
    # If bpe, convert to kanji
    if "bpe" in args.tokenize_mode:
        text = to_kanji(text)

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
        logits_path = f"./experiment/result/{path}/{args.seed}"
        os.makedirs(logits_path, exist_ok=True)

        if args.tokenize_mode == "space":
            K = int(setting.split("-")[1].split("_")[0])
            tokenizer = AutoTokenizer.from_pretrained(
                f"./experiment/tokenizer/{K}_{args.tokenize_mode}"
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                f"./experiment/tokenizer/{setting}_{args.tokenize_mode}"
            )

        model_path = f"./experiment/models/{args.seed}/{setting}_{args.tokenize_mode}"
        config = AutoConfig.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config=config,
        ).to("cuda")
        model.eval()

        eval_csv = f"{evalset_path}/{setting}.csv"
        df = pd.read_csv(eval_csv)
        df["log_likelihood"] = df["text"].progress_apply(calculate_log_likelihood)

        logits_csv = f"{logits_path}/{setting}.csv"
        with open(logits_csv, "w") as f:
            df["log_likelihood"].to_csv(f, index=False)

        log_likelihood = df["log_likelihood"].values
        correct_likelihoods = log_likelihood[::2]
        incorrect_likelihoods = log_likelihood[1::2]

        result = [
            1 if correct > incorrect else 0
            for correct, incorrect in zip(correct_likelihoods, incorrect_likelihoods)
        ]
        result_dict[evalset] = str(round(sum(result) / len(result), 4))
        print(f"{evalset}\t{str(round(sum(result) / len(result), 4))}")
    results.append(result_dict)

# write results to csv
df = pd.DataFrame(results)
result_path = Path(
    f"./experiment/result/{args.seed}/{args.unit_type}-{args.tokenize_mode}.csv"
)
result_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(result_path, index=False)
