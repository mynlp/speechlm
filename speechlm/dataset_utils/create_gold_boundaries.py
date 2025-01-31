import os
from pathlib import Path

import textgrid
from syllabify.syllabify import syllabify
from tqdm import tqdm


def get_boundary_str(annotations):
    return " ".join([f"{int(float(a.minTime) * 1000)}" for a in annotations])


def process_syl(syl):
    # Pick out 'sil' and 'sp'
    new_syl = []
    for s in syl:
        if "sil" in s[0] and "sp" in s[2]:
            assert s[0][0] == "sil"
            new_syl.append((["sil"], [], []))
            if s[2][-1] != "sp":  # ignore corner case where sp is not at the end
                new_syl.append((s[0][1:], s[1], s[2]))
            else:
                new_syl.append((s[0][1:], s[1], s[2][:-1]))
                new_syl.append((["sp"], [], []))
        elif "sil" in s[0]:
            assert s[0][0] == "sil"
            new_syl.append((["sil"], [], []))
            new_syl.append((s[0][1:], s[1], s[2]))
        elif "sp" in s[2]:
            if s[2][-1] != "sp":  # ignore corner case where sp is not at the end
                new_syl.append(s)
            else:
                new_syl.append((s[0], s[1], s[2][:-1]))
                new_syl.append((["sp"], [], []))
        else:
            new_syl.append(s)
    return new_syl


def get_syllable_boundary_str(annotations):
    phoneme_seq = " ".join(a.mark for a in annotations)
    syl = syllabify(phoneme_seq.split())
    processed_syl = process_syl(syl)
    # print(processed_syl)
    phoneme_b_list = get_boundary_str(annotations).split()
    syllable_b_list = []
    idx = 0
    for s in processed_syl:
        syllable_b_list.append(phoneme_b_list[idx])
        ps_in_syl = sum([len(ps) for ps in s])
        idx += ps_in_syl
    return " ".join(syllable_b_list)


def create_gold_units(alignment_path: str, boundary_path: str):
    with (
        open(f"{boundary_path}/word-gold/boundaries.csv", "w") as fw,
        open(f"{boundary_path}/syllable-gold/boundaries.csv", "w") as fs,
        open(f"{boundary_path}/phoneme-gold/boundaries.csv", "w") as fp,
    ):
        fw.write("path\tboundary\n")
        fs.write("path\tboundary\n")
        fp.write("path\tboundary\n")
        for align_path in tqdm(
            sorted(list(Path(alignment_path).glob("**/*.TextGrid")))
        ):
            tg = textgrid.TextGrid.fromFile(align_path)
            assert isinstance(tg, textgrid.TextGrid)
            word_boundary = get_boundary_str(tg[0])
            audio_path = (
                str(align_path).replace(".TextGrid", ".flac").replace("-alignments", "")
            )
            fw.write(f"{audio_path}\t{word_boundary}\n")
            syllable_boundary = get_syllable_boundary_str(tg[1])
            fs.write(f"{audio_path}\t{syllable_boundary}\n")
            phoneme_boundary = get_boundary_str(tg[1])
            fp.write(f"{audio_path}\t{phoneme_boundary}\n")


alignment_path = (
    "/work/gk77/k77035/dataset/LibriSpeech-alignments/train/train-clean-100"
)
boundary_path = (
    "/work/gk77/k77035/speechLM/experiment/boundaries/LibriSpeech/train-clean-100"
)

os.makedirs(f"{boundary_path}/word-gold", exist_ok=True)
os.makedirs(f"{boundary_path}/phoneme-gold", exist_ok=True)
os.makedirs(f"{boundary_path}/syllable-gold", exist_ok=True)

create_gold_units(alignment_path, boundary_path)
