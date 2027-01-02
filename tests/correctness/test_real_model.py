"""Checks against real Qwen weights, on the GPU if there is one. Run with: pytest -m real_model"""

import gc

import pytest
import torch
from helpers import drain, greedy
from transformers import AutoModelForCausalLM

from kvern.config import EngineConfig, ModelConfig
from kvern.engine import InferenceEngine
from kvern.generation.generator import StaticGenerator
from kvern.models.loader import load_tokenizer, model_folder
from kvern.runtime.device import resolve_device
from kvern.tokenizer.tokenizer import Tokenizer

pytestmark = pytest.mark.real_model

# FP32 everywhere. In half precision two correct programs may differ in a close decision.
CONFIG = EngineConfig(model=ModelConfig(dtype="float32"))

PROMPTS = [
    "What is the capital of France?",
    "Write a Python function that reverses a string.",
    "भारत की राजधानी क्या है?",
]


@pytest.fixture(scope="module")
def reference():
    """What Hugging Face makes of each prompt: its token ids, the whole output, and the logits.

    Its model is gone before Kvern loads its own, so that 4 GB of free memory are enough.
    """
    config = CONFIG.model
    device = resolve_device(config.device)
    tokenizer = Tokenizer(load_tokenizer(config))
    model = AutoModelForCausalLM.from_pretrained(model_folder(config), dtype=torch.float32)
    model = model.to(device).eval()
    results = []
    for prompt in PROMPTS:
        ids = tokenizer.encode_chat([{"role": "user", "content": prompt}])
        with torch.inference_mode():
            output = model.generate(
                torch.tensor([ids], device=device),
                attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=device),
                max_new_tokens=32,
                do_sample=False,
                # Qwen ships sampling defaults, including a repetition penalty. Turn them off.
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
            )
            results.append((ids, output, model(output).logits))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


@pytest.fixture(scope="module")
def engine(reference):
    return InferenceEngine.from_config(CONFIG)


def test_logits_and_greedy_output_match_hugging_face(engine, reference):
    for prompt, (ids, output, expected) in zip(PROMPTS, reference, strict=True):
        assert engine.encode(prompt) == ids
        generated = output[0, len(ids) :].tolist()
        torch.testing.assert_close(engine.model(output), expected, atol=2e-3, rtol=1e-3)
        request = engine.batcher.submit(ids, greedy(32))
        drain(engine.batcher)
        assert request.token_ids == generated


def test_joining_a_running_batch_does_not_change_the_output(engine):
    ids = [engine.encode(prompt) for prompt in PROMPTS]
    limits = [6, 16, 12]
    requests = [engine.batcher.submit(ids[0], greedy(limits[0]))]
    engine.batcher.step()
    requests += [
        engine.batcher.submit(i, greedy(n)) for i, n in zip(ids[1:], limits[1:], strict=True)
    ]
    drain(engine.batcher)
    static = StaticGenerator(engine.batcher.executor, engine.model.config.eos_token_ids)
    alone = [static.generate(i, greedy(n)).token_ids for i, n in zip(ids, limits, strict=True)]
    assert [r.token_ids for r in requests] == alone
    assert all(r.cached_prompt_tokens for r in requests[1:])  # They share the system prompt.


def test_answers_a_simple_question_and_stops(engine):
    out = engine.generate(PROMPTS[0], greedy(64))
    assert "Paris" in out.text
    assert out.finish_reason == "stop"
