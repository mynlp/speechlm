import numpy as np
import pandas as pd


def to_kanji(text: str) -> str:
    return "".join([chr(0x4E00 + int(c)) for c in text.split(" ")])


def to_num(text: str, digits: int) -> str:
    num_str = ""
    for kanji in text.split(" "):
        if kanji == "　":
            num_str += " " * (digits + 1)
        else:
            num_str += " " + str(ord(kanji) - 0x4E00).rjust(digits, " ")
    return num_str


def edit_distance_alignment(A, B):
    m, n = len(A), len(B)
    dp = np.zeros((m + 1, n + 1), dtype=int)

    # DPテーブルの初期化
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    # 編集距離の計算
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if A[i - 1] == B[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,  # 削除
                dp[i][j - 1] + 1,  # 挿入
                dp[i - 1][j - 1] + cost,
            )  # 置換

    # アラインメントの復元
    aligned_A, aligned_B = "", ""
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            aligned_A = A[i - 1] + " " + aligned_A
            aligned_B = "　 " + aligned_B
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            aligned_A = "　 " + aligned_A
            aligned_B = B[j - 1] + " " + aligned_B
            j -= 1
        else:
            aligned_A = A[i - 1] + " " + aligned_A
            aligned_B = B[j - 1] + " " + aligned_B
            i -= 1
            j -= 1

    return aligned_A.strip(), aligned_B.strip(), dp[m][n]


df_A = pd.read_csv("80-128.txt")
df_B = pd.read_csv("20-128.txt")
df_C = pd.read_csv("80-16384.txt")

total_dA, total_dB, total_dC = 0, 0, 0
n = 0
for (_, A_cor), (_, B_cor), (_, C_cor), (_, A_incor), (_, B_incor), (_, C_incor) in zip(
    df_A[::2].iterrows(),
    df_B[::2].iterrows(),
    df_C[::2].iterrows(),
    df_A[1::2].iterrows(),
    df_B[1::2].iterrows(),
    df_C[1::2].iterrows(),
):
    if A_cor["frequency"] < 100:
        continue
    A_cor_kanji = to_kanji(A_cor["text"])
    B_cor_kanji = to_kanji(B_cor["text"])
    C_cor_kanji = to_kanji(C_cor["text"])
    A_incor_kanji = to_kanji(A_incor["text"])
    B_incor_kanji = to_kanji(B_incor["text"])
    C_incor_kanji = to_kanji(C_incor["text"])
    aligned_cor, aligned_incor, dA = edit_distance_alignment(A_cor_kanji, A_incor_kanji)
    if dA > 3:
        continue
    n += 1
    print(A_cor["filename"])
    print(A_incor["filename"])
    print(A_cor["phones"])
    print(A_incor["phones"])
    print(to_num(aligned_cor, 3))
    print(to_num(aligned_incor, 3))
    aligned_cor, aligned_incor, dB = edit_distance_alignment(B_cor_kanji, B_incor_kanji)
    print(to_num(aligned_cor, 3))
    print(to_num(aligned_incor, 3))
    aligned_cor, aligned_incor, dC = edit_distance_alignment(C_cor_kanji, C_incor_kanji)
    print(to_num(aligned_cor, 5))
    print(to_num(aligned_incor, 5))
    print()
    # total_dA += dA
    # total_dB += dB
    # total_dC += dC

# print("avg. edit distance (80-128)  : ", total_dA / n)
# print("avg. edit distance (20-128)  : ", total_dB / n)
# print("avg. edit distance (80-16384): ", total_dC / n)
