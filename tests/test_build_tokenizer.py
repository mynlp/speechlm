from tokenizers import Tokenizer

from speechlm.build_tokenizer import tokenize


def test_space_tokenization():
    tokenizer = Tokenizer.from_file(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_space.json"
    )
    text = "1 2 3 1"
    assert tokenize(tokenizer, text) == ["1", "2", "3", "1"]


def test_bpe_tokenization():
    tokenizer = Tokenizer.from_file(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_bpe1024.json"
    )
    text = "1 2 3 1"
    assert tokenize(tokenizer, text) == ["1", "2", "3", "1"]


def test_bpe_tokenization_merge():
    tokenizer = Tokenizer.from_file(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_bpe1024.json"
    )
    text = "1001 1776 1"
    assert tokenize(tokenizer, text) == ["100", "1", "17", "76", "1"]


def test_space_tokenization_unk():
    tokenizer = Tokenizer.from_file(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_space.json"
    )
    text = "abc"
    assert tokenize(tokenizer, text) == ["[UNK]"]


def test_bpe_tokenization_unk():
    tokenizer = Tokenizer.from_file(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_bpe1024.json"
    )
    text = "abc"
    assert tokenize(tokenizer, text) == []
