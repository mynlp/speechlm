from transformers import AutoTokenizer

from speechlm.build_tokenizer import tokenize
from speechlm.utils import to_kanji


def test_space_tokenization():
    tokenizer = AutoTokenizer.from_pretrained("./experiment/tokenizer/2048_space")
    text = "0 1 2 0"
    assert tokenize(tokenizer, text) == ["0", "1", "2", "0", "<eos>"]


def test_space_tokenization_digits():
    tokenizer = AutoTokenizer.from_pretrained("./experiment/tokenizer/2048_space")
    text = "111 2000 333 123"
    assert tokenize(tokenizer, text) == ["111", "2000", "333", "123", "<eos>"]


def test_bpe_tokenization():
    tokenizer = AutoTokenizer.from_pretrained(
        "./experiment/tokenizer/fixed_20-128_bpe16384"
    )
    text = to_kanji("0 1 2 0")
    assert tokenize(tokenizer, text) == ["一", "丁", "丂", "一", "<eos>"]


def test_bpe_tokenization_merge():
    tokenizer = AutoTokenizer.from_pretrained(
        "./experiment/tokenizer/fixed_20-128_bpe16384"
    )
    text = to_kanji("77 77 0")
    assert tokenize(tokenizer, text) == ["乍乍", "一", "<eos>"]


def test_space_tokenization_unk():
    tokenizer = AutoTokenizer.from_pretrained("./experiment/tokenizer/2048_space")
    text = "abc"
    assert tokenize(tokenizer, text) == ["<unk>", "<eos>"]


def test_bpe_tokenization_unk():
    tokenizer = AutoTokenizer.from_pretrained(
        "./experiment/tokenizer/fixed_20-128_bpe16384"
    )
    text = to_kanji("99999")
    assert tokenize(tokenizer, text) == ["<unk>", "<eos>"]
