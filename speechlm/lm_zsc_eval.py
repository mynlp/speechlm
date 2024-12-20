import pandas as pd
import torch
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)

tqdm.pandas()

tokenizer_path = "/data/skando/speechLM/experiment/tokenizer/word-1024_dedup_space"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

model_path = (
    "/data/skando/speechLM/experiment/models/word-1024_dedup_space/checkpoint-20700"
)
config = AutoConfig.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    config=config,
).to("cuda")
model.eval()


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


csv_file = "/data/skando/speechLM/experiment/evalset/sLM21/syntactic/dev/word-1024_dedup.csv"  # CSVファイルのパス
df = pd.read_csv(csv_file)
df["log_likelihood"] = df["text"].progress_apply(calculate_log_likelihood)

log_likelihood = df["log_likelihood"].values
correct_likelihoods = log_likelihood[::2]  # 偶数行目 (0, 2, 4, ...)
incorrect_likelihoods = log_likelihood[1::2]  # 奇数行目 (1, 3, 5, ...)

result = [
    1 if correct > incorrect else 0
    for correct, incorrect in zip(correct_likelihoods, incorrect_likelihoods)
]

print(sum(result) / len(result))
