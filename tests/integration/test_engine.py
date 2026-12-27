import pytest

from kvern.config import EngineConfig, SamplingParams
from kvern.engine import InferenceEngine
from kvern.tokenizer.tokenizer import Tokenizer


@pytest.fixture
def engine(tiny_model, byte_tokenizer):
    config = EngineConfig(generation=SamplingParams(temperature=0, max_new_tokens=12))
    return InferenceEngine(
        tiny_model, Tokenizer(byte_tokenizer), eos_token_ids=set(), config=config
    )


def test_generate_reports_usage_and_reason(engine):
    out = engine.generate("hello", chat=False)
    assert (out.prompt_tokens, out.completion_tokens, out.finish_reason) == (5, 12, "length")


def test_streamed_text_equals_non_streamed_text(engine):
    streamed = "".join(engine.stream("hello", chat=False))
    assert streamed == engine.generate("hello", chat=False).text


def test_call_parameters_override_configured_defaults(engine):
    params = SamplingParams(temperature=0, max_new_tokens=3)
    assert engine.generate("hello", params, chat=False).completion_tokens == 3
