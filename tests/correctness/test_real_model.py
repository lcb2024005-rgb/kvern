"""Checks against real Qwen weights. Run with: pytest -m real_model"""

import pytest
import torch

from kvern.config import EngineConfig, SamplingParams
from kvern.engine import InferenceEngine

pytestmark = pytest.mark.real_model

PROMPTS = [
    "What is the capital of France?",
    "Write a Python function that reverses a string.",
    "भारत की राजधानी क्या है?",
]


@pytest.fixture(scope="module")
def engine():
    return InferenceEngine.from_config(EngineConfig())


@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_output_matches_hugging_face(engine, prompt):
    ids = engine.tokenizer.encode_chat([{"role": "user", "content": prompt}])
    reference = engine.model.generate(
        torch.tensor([ids], device=engine.model.device),
        attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=engine.model.device),
        max_new_tokens=48,
        do_sample=False,
        # Qwen ships sampling defaults, including a repetition penalty. Turn them off.
        repetition_penalty=1.0,
        temperature=None,
        top_p=None,
        top_k=None,
    )[0, len(ids) :].tolist()
    params = SamplingParams(temperature=0, max_new_tokens=48)
    assert engine.generator.generate(ids, params, use_cache=True).token_ids == reference
    assert engine.generator.generate(ids, params, use_cache=False).token_ids == reference


def test_answers_a_simple_question_and_stops(engine):
    out = engine.generate(PROMPTS[0], SamplingParams(temperature=0, max_new_tokens=64))
    assert "Paris" in out.text
    assert out.finish_reason == "stop"


def test_batched_output_matches_each_prompt_alone(engine):
    ids = [engine.tokenizer.encode_chat([{"role": "user", "content": p}]) for p in PROMPTS]
    params = [SamplingParams(temperature=0, max_new_tokens=n) for n in (8, 24, 16)]
    batched = engine.generator.generate_batch(ids, params)
    alone = [engine.generator.generate(i, p) for i, p in zip(ids, params, strict=True)]
    assert [r.token_ids for r in batched] == [r.token_ids for r in alone]


def test_continuous_output_matches_each_prompt_alone(engine):
    ids = [engine.tokenizer.encode_chat([{"role": "user", "content": p}]) for p in PROMPTS]
    params = [SamplingParams(temperature=0, max_new_tokens=n) for n in (6, 20, 14)]
    batcher = engine.new_batcher()
    batcher.scheduler.max_active_requests = 2
    requests = [batcher.submit(ids[0], params[0]), batcher.submit(ids[1], params[1])]
    batcher.step()
    requests.append(batcher.submit(ids[2], params[2]))  # Arrives while the others run.
    batcher.run()
    alone = [engine.generator.generate(i, p) for i, p in zip(ids, params, strict=True)]
    assert [r.token_ids for r in requests] == [r.token_ids for r in alone]
