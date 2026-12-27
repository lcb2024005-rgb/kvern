import pytest

from kvern.experiments.bpe import ByteBPE


def test_first_pair_and_overlap():
    tokenizer = ByteBPE.train("ababa", num_merges=1)
    assert tokenizer.merges == ((97, 98),)
    assert tokenizer.encode("ababa") == [256, 256, 97]
    assert ByteBPE.train("aaaaa", num_merges=1).encode("aaaaa") == [256, 256, 97]


def test_nested_merges_and_unseen_bytes():
    tokenizer = ByteBPE.train("abababab", num_merges=2)
    assert tokenizer.encode("abab") == [257]
    for text in ("", "abab", "a\x00b", "mill 🌊 जल", "e\u0301\n"):
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_no_repeated_pairs():
    assert ByteBPE.train("").merges == ()
    assert ByteBPE.train("abc").encode("abc") == [97, 98, 99]
    with pytest.raises(ValueError):
        ByteBPE.train("abc", -1)
