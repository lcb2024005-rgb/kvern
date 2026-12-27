import pytest

from kvern.tokenizer.text_stream import TextStream
from kvern.tokenizer.tokenizer import Tokenizer


def run(byte_tokenizer, text, stop):
    """Feed `text` one byte at a time. Return the pieces and whether a stop text was found."""
    stream = TextStream(Tokenizer(byte_tokenizer), stop)
    pieces = [stream.add(token_id) for token_id in byte_tokenizer.encode(text)]
    return [*pieces, stream.finish()], stream.stopped


@pytest.mark.parametrize(
    "text, stop, expected, stopped",
    [
        ("hello world", (), "hello world", False),
        ("hello END more", ("END",), "hello ", True),
        ("hello EN", ("END",), "hello EN", False),
        ("hello ENxEND", ("END",), "hello ENx", True),
        ("aab", ("ab",), "a", True),
        ("one two", ("two", "one"), "", True),
        ("नमस्ते दुनिया", ("दु",), "नमस्ते ", True),
    ],
)
def test_text_ends_right_before_the_stop_text(byte_tokenizer, text, stop, expected, stopped):
    pieces, found = run(byte_tokenizer, text, stop)
    assert ("".join(pieces), found) == (expected, stopped)


def test_the_beginning_of_a_stop_text_is_never_sent(byte_tokenizer):
    pieces, _ = run(byte_tokenizer, "xEND", ("END",))
    assert pieces == ["x", "", "", "", ""]


def test_a_false_alarm_is_sent_as_soon_as_it_is_clear(byte_tokenizer):
    pieces, _ = run(byte_tokenizer, "ENx!", ("END",))
    assert pieces == ["", "", "ENx", "!", ""]
