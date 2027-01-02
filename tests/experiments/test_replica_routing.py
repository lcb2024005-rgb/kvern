"""Routing estimates and Kvern's actual whole-block reuse, with no model weights."""

import pytest
import torch

from kvern.cache.kv_cache import KVCache
from kvern.experiments.replica_routing import Estimate, Replica, rank_replicas
from kvern.models.qwen import QwenConfig


def test_one_extra_token_changes_the_best_replica():
    replicas = [Replica("A", 7, tuple(range(12))), Replica("B", 0)]
    assert rank_replicas(range(8), replicas, 4) == [
        Estimate("B", 0, 8, 8),
        Estimate("A", 4, 4, 11),
    ]
    assert rank_replicas(range(9), replicas, 4) == [
        Estimate("A", 8, 1, 8),
        Estimate("B", 0, 9, 9),
    ]


@pytest.mark.parametrize("wait, winner", [(7, "warm"), (8, "warm"), (9, "idle")])
def test_a_hit_can_be_too_expensive_to_wait_for(wait, winner):
    replicas = [Replica("idle", 0), Replica("warm", wait, tuple(range(12)))]
    assert rank_replicas(range(9), replicas, 4)[0].replica == winner


def test_estimates_match_kvern_on_block_boundaries_and_changed_prefixes():
    config = QwenConfig(
        vocab_size=32,
        hidden_size=4,
        intermediate_size=8,
        num_layers=1,
        num_heads=1,
        num_kv_heads=1,
        max_context=32,
        rms_norm_eps=1e-6,
        rope_theta=10000,
        tie_word_embeddings=True,
    )
    cache = KVCache(config, num_blocks=8, block_size=4, dtype=torch.float32)
    stored = list(range(12))
    original = cache.open(stored, len(stored))
    values = torch.zeros(1, 1, len(stored), config.head_dim)
    cache.view([original], [len(stored)]).update(0, values, values)
    original.advance(stored)
    cache.close(original)
    warm = Replica("warm", 0, tuple(stored))
    prompts = [list(range(n)) for n in range(1, 15)]
    prompts.extend([stored[:i] + [31] + stored[i + 1 :] for i in range(len(stored))])
    for prompt in prompts:
        estimate = rank_replicas(prompt, [warm], cache.block_size)[0]
        actual = cache.open(prompt, len(prompt))
        assert estimate.reused_tokens == actual.length
        assert estimate.prefill_tokens == len(prompt) - actual.length >= 1
        cache.close(actual)


@pytest.mark.parametrize(
    "prompt, replicas, size",
    [
        ([], [Replica("A", 0)], 4),
        ([1], [], 4),
        ([1], [Replica("A", -1)], 4),
        ([1], [Replica("A", 0)], 0),
    ],
)
def test_invalid_workload_is_rejected(prompt, replicas, size):
    with pytest.raises(ValueError):
        rank_replicas(prompt, replicas, size)
