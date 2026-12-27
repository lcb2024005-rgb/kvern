import pytest

from kvern.tokenizer.tokenizer import IncrementalDetokenizer, Tokenizer


@pytest.mark.parametrize("text", ["plain text", "नमस्ते दुनिया", "ok 👩‍💻 done", "a  b\n\tc"])
def test_streamed_pieces_join_to_the_original_text(byte_tokenizer, text):
    detokenizer = IncrementalDetokenizer(byte_tokenizer)
    pieces = [detokenizer.add(t) for t in byte_tokenizer.encode(text)]
    assert "".join(pieces) + detokenizer.finish() == text
    assert not any("\ufffd" in piece for piece in pieces)


def test_character_is_held_back_until_complete(byte_tokenizer):
    detokenizer = IncrementalDetokenizer(byte_tokenizer)
    pieces = [detokenizer.add(t) for t in byte_tokenizer.encode("é")]
    assert pieces == ["", "é"]


def test_finish_releases_a_truncated_character(byte_tokenizer):
    detokenizer = IncrementalDetokenizer(byte_tokenizer)
    assert detokenizer.add(byte_tokenizer.encode("é")[0]) == ""
    assert detokenizer.finish() == "\ufffd"


def test_round_trip(byte_tokenizer):
    tokenizer = Tokenizer(byte_tokenizer)
    assert tokenizer.decode(tokenizer.encode("hello")) == "hello"
