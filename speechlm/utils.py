from logging import DEBUG, Formatter, Logger, StreamHandler, getLogger
from pathlib import Path


def get_logger() -> Logger:
    logger = getLogger(__name__)
    handler = StreamHandler()
    handler.setLevel(DEBUG)
    format = "[%(levelname)s]\t%(asctime)s\t[%(filename)s:%(lineno)d]\t%(message)s"
    handler.setFormatter(Formatter(format))
    logger.setLevel(DEBUG)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def generate_aligned_path(
    target_root_path: Path,
    source_root_path: Path,
    source_path: Path,
    extension: str = ".txt",
):
    return target_root_path / source_path.relative_to(source_root_path).with_suffix(
        extension
    )


def dedup(text: str):
    # e.g. "a a a b b a a c" -> "a b a c"
    text_list = text.split()
    dedup_text_list: list[str] = []
    for i, token in enumerate(text_list):
        if i == 0:
            dedup_text_list.append(token)
        elif dedup_text_list[-1] != token:
            dedup_text_list.append(token)
    return " ".join(dedup_text_list)


def to_kanji(text: str) -> str:
    return "".join([chr(0x4E00 + int(c)) for c in text.split(" ")])
