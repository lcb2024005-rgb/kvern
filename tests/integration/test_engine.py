import pytest

from kvern.cli import main
from kvern.config import EngineConfig, SamplingParams
from kvern.engine import InferenceEngine
from kvern.exceptions import InvalidRequestError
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


def test_batch_matches_separate_calls(engine):
    prompts = ["hello", "a much longer prompt", "é"]
    batch = engine.generate_batch(prompts, chat=False)
    alone = [engine.generate(p, chat=False) for p in prompts]
    assert [(c.text, c.prompt_tokens, c.completion_tokens) for c in batch] == [
        (c.text, c.prompt_tokens, c.completion_tokens) for c in alone
    ]


def test_batch_accepts_one_setting_for_all_or_one_each(engine):
    short, long = (SamplingParams(temperature=0, max_new_tokens=n) for n in (2, 5))
    shared = engine.generate_batch(["a", "b"], short, chat=False)
    separate = engine.generate_batch(["a", "b"], [short, long], chat=False)
    assert [c.completion_tokens for c in shared] == [2, 2]
    assert [c.completion_tokens for c in separate] == [2, 5]


def test_command_line_prints_every_prompt_in_order(engine, monkeypatch, capsys):
    monkeypatch.setattr(InferenceEngine, "from_config", lambda config: engine)
    monkeypatch.setattr("sys.argv", ["kvern", "one", "two", "--raw", "--max-new-tokens", "5"])
    main()
    out = capsys.readouterr().out
    assert out.index("[1] one") < out.index("[2] two")


def test_batch_runs_no_more_than_the_configured_number_at_once(engine, monkeypatch):
    rows = []
    forward = engine.generator.executor.forward

    def recording_forward(input_ids, *args, **kwargs):
        rows.append(input_ids.shape[0])
        return forward(input_ids, *args, **kwargs)

    monkeypatch.setattr(engine.generator.executor, "forward", recording_forward)
    engine.config = EngineConfig(scheduler={"max_active_requests": 2})
    params = SamplingParams(temperature=0, max_new_tokens=3)
    done = engine.generate_batch(["a", "b", "c", "d", "e"], params, chat=False)
    assert [c.completion_tokens for c in done] == [3] * 5
    assert max(rows) == 2


def test_batch_error_names_the_bad_prompt(engine):
    with pytest.raises(InvalidRequestError, match="prompt 2 of 2.*empty"):
        engine.generate_batch(["a", ""], chat=False)
