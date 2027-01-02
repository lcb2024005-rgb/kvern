import json
from importlib import import_module
from pathlib import Path

import pytest

from kvern.experiments.characters import CharacterTokenizer


@pytest.fixture
def lesson(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks/experiments"))
    return import_module("compare_tokenizers")


def test_character_ids_use_first_occurrence_and_preserve_unicode():
    chars = CharacterTokenizer("ababa🌊é" + "e\u0301")
    assert chars.encode("baba🌊") == [1, 0, 1, 0, 2]
    assert chars.encode("é") == [3]
    assert chars.encode("e\u0301") == [4, 5]
    for text in ("", "🌊", "é", "e\u0301"):
        assert chars.decode(chars.encode(text)) == text
    with pytest.raises(ValueError, match="unseen"):
        chars.encode("z")
    for invalid in (-1, 6, True):
        with pytest.raises(ValueError, match="ID"):
            chars.decode([invalid])


def test_byte_encoders_can_split_one_character(lesson, tmp_path):
    output = tmp_path / "tokenizers.json"
    lesson.main(["--output", str(output)])
    data = json.loads(output.read_text())
    assert all(row["hf_round_trip"] for row in data["rows"])
    by_text = {row["text"]: row for row in data["rows"]}
    wave = by_text["🌊"]
    assert len(wave["characters"]) == 1
    assert len(wave["byte_bpe"]) == len(wave["hugging_face"]) == wave["utf8_bytes"] == 4
    assert len(by_text["mill mill"]["byte_bpe"]) < len("mill mill")
    assert by_text["a\n"]["byte_bpe"] != by_text["a\n"]["hugging_face"]


def test_local_tokenizer_is_loaded_without_weights_or_downloads(lesson, tmp_path, monkeypatch):
    calls = []

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return lesson.train_hf()

    monkeypatch.setattr(lesson.AutoTokenizer, "from_pretrained", load)
    with pytest.raises(SystemExit):
        lesson.main(["--tokenizer", str(tmp_path / "unknown")])
    lesson.main(["--tokenizer", str(tmp_path)])
    assert calls == [(tmp_path, {"local_files_only": True, "trust_remote_code": False})]
