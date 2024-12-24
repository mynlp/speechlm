from transformers import AutoTokenizer

from speechlm.build_tokenizer import tokenize


def test_space_tokenization():
    tokenizer = AutoTokenizer.from_pretrained(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_dedup_space"
    )
    text = "1 2 3 1"
    assert tokenize(tokenizer, text) == ["1", "2", "3", "1", "<eos>"]


def test_space_tokenization_digits():
    tokenizer = AutoTokenizer.from_pretrained(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_dedup_space"
    )
    text = "111 2000 333 123"
    assert tokenize(tokenizer, text) == ["111", "2000", "333", "123", "<eos>"]


def test_bpe_tokenization():
    tokenizer = AutoTokenizer.from_pretrained(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_bpe1024"
    )
    text = "1 2 3 1"
    assert tokenize(tokenizer, text) == ["1", "2", "3", "1"]


def test_bpe_tokenization_merge():
    tokenizer = AutoTokenizer.from_pretrained(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_bpe1024"
    )
    text = "1001 1776 1"
    assert tokenize(tokenizer, text) == ["100", "1", "17", "76", "1"]


def test_space_tokenization_unk():
    tokenizer = AutoTokenizer.from_pretrained(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_dedup_space"
    )
    text = "abc"
    assert tokenize(tokenizer, text) == ["<unk>", "<eos>"]


def test_bpe_tokenization_unk():
    tokenizer = AutoTokenizer.from_pretrained(
        "/data/skando/speechLM/experiment/tokenizer/pure-2048_bpe1024"
    )
    text = "abc"
    assert tokenize(tokenizer, text) == []
