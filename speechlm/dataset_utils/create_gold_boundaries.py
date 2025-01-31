import os
import sys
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
        # separate 'sil' and 'sp'
        if "sil" in s[0]:
            assert s[0][0] == "sil"
            new_syl.append((["sil"], [], []))
            # consider the rest
            s = (s[0][1:], s[1], s[2])
        if "sp" in s[0]:
            for i, p in enumerate(s[0]):
                if p == "sp":
                    # separate at this point
                    new_syl.append((s[0][: i + 1], [], []))
                    # consider the rest
                    s = (s[0][i + 1 :], s[1], s[2])
                    break
        if "sp" in s[2]:
            for i, p in enumerate(s[2]):
                if p == "sp":
                    new_syl.append((s[0], s[1], s[2][:i]))
                    new_syl.append((s[2][i:], [], []))
                    break
        # No 'sp' in s[2] -> No need to separate. Append as is.
        else:
            new_syl.append(s)
    return new_syl


def get_syllable_boundary_str(annotations):
    phoneme_seq = " ".join(a.mark for a in annotations)
    syl = syllabify(phoneme_seq.split())
    processed_syl = process_syl(syl)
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
        open(f"{boundary_path}/word-gold/boundaries.tsv", "w") as fw,
        open(f"{boundary_path}/syllable-gold/boundaries.tsv", "w") as fs,
        open(f"{boundary_path}/phoneme-gold/boundaries.tsv", "w") as fp,
    ):
        fw.write("path\tboundary\n")
        fs.write("path\tboundary\n")
        fp.write("path\tboundary\n")
        for align_path in tqdm(
            sorted(list(Path(alignment_path).glob("**/*.TextGrid")))
        ):
            audio_path = (
                str(align_path).replace(".TextGrid", ".flac").replace("-alignments", "")
            )
            tg = textgrid.TextGrid.fromFile(align_path)
            assert isinstance(tg, textgrid.TextGrid)
            word_boundary = get_boundary_str(tg[0])
            try:
                syllable_boundary = get_syllable_boundary_str(tg[1])
            except ValueError:  # could not syllabify
                print(audio_path)
                print(align_path)
                continue
            phoneme_boundary = get_boundary_str(tg[1])
            # fw.write(f"{audio_path}\t{word_boundary}\n")
            fs.write(f"{audio_path}\t{syllable_boundary}\n")
            # fp.write(f"{audio_path}\t{phoneme_boundary}\n")


alignment_path = sys.argv[1]
boundary_path = sys.argv[2]

os.makedirs(f"{boundary_path}/word-gold", exist_ok=True)
os.makedirs(f"{boundary_path}/phoneme-gold", exist_ok=True)
os.makedirs(f"{boundary_path}/syllable-gold", exist_ok=True)

create_gold_units(alignment_path, boundary_path)
