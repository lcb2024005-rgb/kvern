import gc
import weakref

import pytest
from helpers import greedy

from kvern.cli import main
from kvern.config import EngineConfig, SamplingParams
from kvern.engine import InferenceEngine
from kvern.exceptions import InvalidRequestError
from kvern.tokenizer.tokenizer import Tokenizer


@pytest.fixture
def engine(tiny_qwen, byte_tokenizer):
    config = EngineConfig(
        generation=greedy(12),
        cache={"memory_budget_mb": 1, "block_size": 4},
        scheduler={"max_active_requests": 2, "max_waiting_requests": 2},
    )
    return InferenceEngine(tiny_qwen, Tokenizer(byte_tokenizer), config)


def is_idle(engine):
    return not engine.batcher.has_work and engine.cache.available_blocks == engine.cache.num_blocks


def test_generate_reports_usage_and_reason(engine):
    out = engine.generate("hello", chat=False)
    assert (out.prompt_tokens, out.completion_tokens, out.finish_reason) == (5, 12, "length")


def test_streamed_text_equals_non_streamed_text(engine):
    streamed = "".join(engine.stream("hello", chat=False))
    assert streamed == engine.generate("hello", chat=False).text


def test_call_parameters_override_configured_defaults(engine):
    assert engine.generate("hello", greedy(3), chat=False).completion_tokens == 3


def test_batch_matches_separate_calls_even_when_longer_than_the_queue(engine):
    prompts = ["hello", "a much longer prompt", "é", "x", "yes", "no", "maybe"]
    batch = engine.generate_batch(prompts, chat=False)
    alone = [engine.generate(p, chat=False) for p in prompts]
    assert [(c.text, c.completion_tokens) for c in batch] == [
        (c.text, c.completion_tokens) for c in alone
    ]
    assert is_idle(engine)


def test_batch_accepts_one_setting_for_all_or_one_each(engine):
    shared = engine.generate_batch(["a", "b"], greedy(2), chat=False)
    separate = engine.generate_batch(["a", "b"], [greedy(2), greedy(5)], chat=False)
    assert [c.completion_tokens for c in shared] == [2, 2]
    assert [c.completion_tokens for c in separate] == [2, 5]


def test_batch_error_names_the_bad_prompt_and_runs_nothing(engine):
    with pytest.raises(InvalidRequestError, match="prompt 2 of 2.*empty"):
        engine.generate_batch(["a", ""], chat=False)
    with pytest.raises(InvalidRequestError, match="2 prompts but 1"):
        engine.generate_batch(["a", "b"], [greedy(1)], chat=False)
    assert is_idle(engine)


def test_stop_text_ends_the_output_and_frees_the_slot(engine):
    # The random model repeats itself, so pick a piece that first appears in the middle.
    free = engine.generate("hello", greedy(40), chat=False).text
    middle = next(i for i in range(3, len(free)) if free.index(free[i : i + 2]) == i)
    stop = free[middle : middle + 2]
    params = SamplingParams(temperature=0, max_new_tokens=40, stop=[stop])
    out = engine.generate("hello", params, chat=False)
    assert (out.text, out.finish_reason) == (free[:middle], "stop")
    assert out.completion_tokens < 40
    assert "".join(engine.stream("hello", params, chat=False)) == free[:middle]
    assert is_idle(engine)


def test_completion_has_the_whole_text_without_reading_first(engine):
    expected = engine.generate("hello", chat=False)
    generation = engine.start(engine.encode("hello", chat=False))
    engine.batcher.run()
    assert generation.completion().text == expected.text
    assert generation.completion().text == expected.text
    # Asking for the summary does not take text away from a reader.
    assert generation.read() == expected.text
    assert generation.read() == ""
    assert generation.done


def test_completion_finds_a_stop_text_that_nobody_has_read_yet(engine):
    free = engine.generate("hello", greedy(12), chat=False).text
    params = SamplingParams(temperature=0, max_new_tokens=12, stop=[free[0]])
    generation = engine.start(engine.encode("hello", chat=False), params)
    engine.batcher.run()
    done = generation.completion()
    assert (done.text, done.finish_reason) == ("", "stop")
    # The stop text ended the work too, not only the text.
    assert done.completion_tokens == 1
    assert engine.generate("hello", params, chat=False).completion_tokens == 1
    assert is_idle(engine)


def test_a_failed_decoder_ends_only_its_own_request(engine, monkeypatch):
    expected = engine.generate("one", chat=False)
    good = engine.start(engine.encode("one", chat=False))
    bad = engine.start(engine.encode("two", chat=False))
    monkeypatch.setattr(bad._stream, "add", lambda token_id: 1 / 0)
    engine.batcher.run()
    assert good.completion().text == expected.text
    assert bad.read() == ""
    assert (bad.done, bad.finish_reason) == (True, "error")
    with pytest.raises(ZeroDivisionError):
        bad.completion()
    assert is_idle(engine)


@pytest.mark.parametrize("ending", ["limit", "end token", "limit, in the final flush"])
def test_a_decoder_that_fails_once_at_the_last_token_is_not_asked_again(
    engine, monkeypatch, ending
):
    prompt = engine.encode("hello", chat=False)
    token_text = engine.generate("hello", greedy(1), chat=False).text
    if ending == "end token":
        engine.batcher.eos_token_ids = frozenset(range(260))
    generation = engine.start(prompt, greedy(5 if ending == "end token" else 1))
    method = "finish" if "flush" in ending else "add"
    original, calls = getattr(generation._stream, method), []

    def fail_once(*args):
        calls.append(args)
        if len(calls) == 1:
            raise ValueError("cannot decode")
        return original(*args)

    monkeypatch.setattr(generation._stream, method, fail_once)
    engine.batcher.run()
    # The token was already text when the final flush failed. It must not come twice.
    assert generation.read() == (token_text if method == "finish" else "")
    assert generation.read() == ""
    assert (generation.done, generation.finish_reason, len(calls)) == (True, "error", 1)
    with pytest.raises(ValueError, match="cannot decode"):
        generation.completion()
    assert is_idle(engine)


def test_a_decoder_that_fails_after_a_cancellation_is_reported(engine, monkeypatch):
    generation = engine.start(engine.encode("one", chat=False))
    engine.batcher.step()
    engine.batcher.end(generation.request)
    monkeypatch.setattr(generation._stream, "finish", lambda: 1 / 0)
    generation.read()
    assert (generation.done, generation.finish_reason) == (True, "error")


def test_a_request_whose_decoder_cannot_be_made_is_not_queued(engine, monkeypatch):
    monkeypatch.setattr(engine.tokenizer, "detokenizer", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        engine.start(engine.encode("hello", chat=False))
    assert is_idle(engine)


@pytest.mark.parametrize("ending", ["cancel", "fail"])
def test_an_ended_request_is_freed_without_the_garbage_collector(engine, ending):
    gc.collect()
    gc.disable()
    try:
        generation = engine.start(engine.encode("hello", chat=False))
        engine.batcher.step()
        kept = weakref.ref(generation.request)
        if ending == "cancel":
            engine.batcher.end(generation.request)
        else:
            engine.batcher.fail_all(RuntimeError("broken"))
        del generation
        assert kept() is None
    finally:
        gc.enable()


def test_completion_is_refused_while_running(engine):
    generation = engine.start(engine.encode("hello", chat=False))
    engine.batcher.step()
    with pytest.raises(RuntimeError, match="not finished"):
        generation.completion()
    engine.batcher.run()


def test_leaving_a_stream_early_cancels_the_request(engine):
    stream = engine.stream("hello", greedy(100), chat=False)
    next(stream)
    assert engine.batcher.has_work
    stream.close()
    assert is_idle(engine)


@pytest.mark.parametrize("abandon", [lambda stream: stream.close(), lambda stream: None])
def test_a_stream_that_is_never_read_takes_up_nothing(engine, abandon):
    for _ in range(5):  # More than the queue holds.
        abandon(engine.stream("a", chat=False))
    assert is_idle(engine)
    assert engine.generate("a", chat=False).completion_tokens == 12


def test_a_bad_request_fails_when_the_stream_is_made(engine):
    with pytest.raises(InvalidRequestError, match="empty"):
        engine.stream("", chat=False)


def test_two_streams_can_be_read_in_turns(engine):
    expected = [engine.generate(p, chat=False).text for p in ("one", "two")]
    a, b = (engine.stream(p, chat=False) for p in ("one", "two"))
    texts = ["", ""]
    for piece_a in a:
        texts[0] += piece_a
        texts[1] += next(b, "")
    texts[1] += "".join(b)
    assert texts == expected


def test_a_model_failure_reaches_the_caller(engine, monkeypatch):
    def fail(*args):
        raise RuntimeError("broken")

    monkeypatch.setattr(engine.batcher.executor, "run", fail)
    with pytest.raises(RuntimeError, match="broken"):
        engine.generate("a", chat=False)
    with pytest.raises(RuntimeError, match="broken"):
        list(engine.stream("a", chat=False))
    assert is_idle(engine)


def test_command_line_prints_every_prompt_in_order(engine, monkeypatch, capsys):
    monkeypatch.setattr(InferenceEngine, "from_config", lambda config: engine)
    monkeypatch.setattr("sys.argv", ["kvern", "one", "two", "--raw", "--max-new-tokens", "5"])
    main()
    out = capsys.readouterr().out
    assert out.index("[1] one") < out.index("[2] two")
