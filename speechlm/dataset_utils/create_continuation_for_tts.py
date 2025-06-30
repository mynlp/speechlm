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


def extract_ids(ids_path):
    ids = []
    with open(ids_path, "r") as f:
        for line in f:
            wav_id, _ = line.split(maxsplit=1)
            ids.append(wav_id)
    return ids


parser = argparse.ArgumentParser()
parser.add_argument(
    "--ids_path",
    default="../../../espnet/egs2/ljspeech/tts1/data/fixed_20-128_dedup/dev/wav.scp",
    help="path to the ids file",
)
parser.add_argument(
    "--tokenizer_path",
    default="../../experiment/tokenizer/128_space",
    help="tokenizer path",
)
parser.add_argument(
    "--model_path",
    default="../../experiment/models/0/fixed_20-128_dedup_space",
    help="path to the LM model for predicting continuation",
)
parser.add_argument(
    "--max_new_tokens",
    type=int,
    default=1000,
    help="maximum number of new tokens to generate",
)
parser.add_argument(
    "--temperature",
    type=float,
    default=1.0,
    help="temperature for sampling",
)
parser.add_argument(
    "--units_path",
    default="../../experiment/units/LJSpeech-1.1/clipped/fixed_20-128_dedup.csv",
    help="path to the units file to make continuation",
)
parser.add_argument(
    "--output_path",
    default="../../experiment/units/LJSpeech-1.1/continuation/fixed_20-128_dedup.csv",
    help="path to the output file with continuation",
)
args = parser.parse_args()

os.makedirs(Path(args.output_path).parent, exist_ok=True)

tqdm.pandas()

tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
config = AutoConfig.from_pretrained(args.model_path)
model = AutoModelForCausalLM.from_pretrained(
    args.model_path,
    config=config,
).to("cuda")
model.eval()


def predict_continuation(text: str, max_new_tokens: int, temperature: float) -> str:
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        generated_ids = model.generate(
            inputs.input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(generated_ids.sequences[0])


df = pd.read_csv(args.units_path)
wav_ids = extract_ids(args.ids_path)
df_filtered = df.loc[df["id"].isin(wav_ids)].copy()
df_filtered.rename(columns={"text": "clipped_text"}, inplace=True)
df_filtered["continuation"] = df_filtered["clipped_text"].progress_apply(
    lambda x: predict_continuation(x, args.max_new_tokens, args.temperature)
)
with open(args.output_path, "w") as f:
    df_filtered.to_csv(f, index=False)
