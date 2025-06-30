import argparse
import os
from pathlib import Path

from speechlm.utils import dedup


def check_argv():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--min_length",
        default=6,
        help="Minimum length of the audio to be processed (in sec.)",
        type=float,
    )
    parser.add_argument(
        "--clip_length",
        default=3,
        help="Clipping length (in sec.)",
        type=float,
    )
    parser.add_argument(
        "--segment_width",
        default=20,
        help="Length of the segment (in ms). The value should be a multiple of 20.",
        type=int,
    )
    parser.add_argument(
        "--units_path",
        default="../../experiment/units/LJSpeech-1.1/wavs/fixed_20-128.csv",
        help="path to the units file to be processed",
    )
    parser.add_argument(
        "--output_dir",
        default="../../experiment/units/LJSpeech-1.1/clipped",
        help="output directory",
    )
    return parser.parse_args()


def clip_units(units: str, units_per_clip_length: int) -> str:
    unit_list = units.strip().split(" ")
    return " ".join(unit_list[:units_per_clip_length])


def clip_units_file(
    units_path: str, min_length: float, clip_length: float, segment_width: int
) -> list[str]:
    def _units_per_length(length: float) -> int:
        """Calculate the number of units per given length in seconds."""
        return int(length * 1000 / segment_width)

    clipped_unit_lines = []
    units_per_min_length = _units_per_length(min_length)
    units_per_clip_length = _units_per_length(clip_length)
    with open(units_path) as f:
        for line in f:
            if line.startswith("id,text"):
                continue
            wav_id, units = line.split(",")
            if len(units.split(" ")) <= units_per_min_length:
                continue
            clipped_units = clip_units(units, units_per_clip_length)
            clipped_unit_lines.append(f"{wav_id},{clipped_units}")
    return clipped_unit_lines


def dedup_line(line: str) -> str:
    wav_id, units = line.split(",", 1)
    deduped_units = dedup(units)
    return f"{wav_id},{deduped_units}"


def main():
    args = check_argv()
    os.makedirs(args.output_dir, exist_ok=True)
    filename = Path(args.units_path).stem
    clipped_unit_lines = clip_units_file(
        args.units_path, args.min_length, args.clip_length, args.segment_width
    )
    with (
        open(f"{args.output_dir}/{filename}.csv", mode="w") as f,
        open(f"{args.output_dir}/{filename}_dedup.csv", mode="w") as f_dedup,
    ):
        f.write("id,text\n")
        f_dedup.write("id,text\n")
        for u in clipped_unit_lines:
            f.write(u + "\n")
            f_dedup.write(dedup_line(u) + "\n")


if __name__ == "__main__":
    main()
