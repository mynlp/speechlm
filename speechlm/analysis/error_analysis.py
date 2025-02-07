import pandas as pd

settings = ["fixed_20-128_dedup", "fixed_80-128_dedup", "fixed_80-16384_dedup"]
dataset_path = "sLM21/lexical/test"
seed = 0


def extract_cases(dataset_path, setting):
    correct_cases = {}
    incorrect_cases = {}
    evalset_csv = f"../../experiment/evalset/{dataset_path}/{setting}.csv"
    likelihood_csv = f"../../experiment/result/{dataset_path}/{seed}/{setting}.csv"
    df_evalset = pd.read_csv(evalset_csv)
    df_likelihood = pd.read_csv(likelihood_csv)
    columns = df_evalset.columns
    for (i, cor_case), (_, incor_case), cor_ll, incor_ll in zip(
        df_evalset.iloc[::2].iterrows(),
        df_evalset.iloc[1::2].iterrows(),
        df_likelihood["log_likelihood"][0::2],
        df_likelihood["log_likelihood"][1::2],
    ):
        if cor_ll > incor_ll:
            correct_cases[str(i)] = (cor_case, incor_case)
        else:
            incorrect_cases[str(i)] = (cor_case, incor_case)
    return columns, correct_cases, incorrect_cases


setting_cases_dict = {}
for setting in settings:
    setting_cases_dict[setting] = extract_cases(dataset_path, setting)


columns, A, _ = setting_cases_dict["fixed_20-128_dedup"]
_, B, _ = setting_cases_dict["fixed_80-16384_dedup"]
_, C, C_incor = setting_cases_dict["fixed_80-128_dedup"]

# A, B に含まれ C に含まれないキーを取得
keys_in_A_and_B_but_not_C = (A.keys() & B.keys()) - C.keys()

result_A = {k: A[k] for k in keys_in_A_and_B_but_not_C}
result_B = {k: B[k] for k in keys_in_A_and_B_but_not_C}
result_C = {k: C_incor[k] for k in keys_in_A_and_B_but_not_C}


with (
    open("./error_analysis/20-128.txt", "w") as f,
):
    f.write(f"{','.join(columns)}\n")
    for v in result_A.values():
        f.write(f"{','.join(map(str, v[0]))}\n")
        f.write(f"{','.join(map(str, v[1]))}\n")

with (
    open("./error_analysis/80-16384.txt", "w") as f,
):
    f.write(f"{','.join(columns)}\n")
    for v in result_B.values():
        f.write(f"{','.join(map(str, v[0]))}\n")
        f.write(f"{','.join(map(str, v[1]))}\n")

with (
    open("./error_analysis/80-128.txt", "w") as f,
):
    f.write(f"{','.join(columns)}\n")
    for v in result_C.values():
        f.write(f"{','.join(map(str, v[0]))}\n")
        f.write(f"{','.join(map(str, v[1]))}\n")
