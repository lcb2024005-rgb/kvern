from pathlib import Path

import pytest
from pydantic import ValidationError

from kvern.config import EngineConfig

CONFIGS = sorted((Path(__file__).parents[2] / "configs").glob("*.yaml"))


def test_partial_yaml_keeps_defaults_for_the_rest(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("generation:\n  max_new_tokens: 7\n")
    config = EngineConfig.from_yaml(path)
    assert config.generation.max_new_tokens == 7
    assert config.model.name == "Qwen/Qwen2.5-0.5B-Instruct"


def test_misspelled_key_is_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("model:\n  devise: cpu\n")
    with pytest.raises(ValidationError):
        EngineConfig.from_yaml(path)


def test_empty_yaml_gives_defaults(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("")
    assert EngineConfig.from_yaml(path) == EngineConfig()


def test_shipped_configs_exist():
    assert {p.name for p in CONFIGS} == {
        "cpu.yaml",
        "cpu-short-queue.yaml",
        "rtx2050.yaml",
        "t4.yaml",
    }


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_load(path):
    EngineConfig.from_yaml(path)
