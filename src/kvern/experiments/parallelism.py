"""Two small CPU simulations of how a decoder can parallelize work."""

import torch
from torch import Tensor
from torch.nn import functional as F


def verify_greedy(draft: list[int], predictions: list[int]) -> list[int]:
    """Verify one speculative chunk using a causal target pass.

    predictions[i] is the target argmax after the prompt and draft[:i].
    The final prediction is a bonus token if every draft token matches.
    """
    if len(predictions) != len(draft) + 1:
        raise ValueError("need one target prediction per draft token plus one bonus")
    for i, proposal in enumerate(draft):
        if proposal != predictions[i]:
            # Subsequent logits were conditioned on the wrong token. Discard them.
            return draft[:i] + [predictions[i]]
    return draft + [predictions[-1]]


def sharded_mlp(x: Tensor, up: Tensor, down: Tensor, shards: int) -> Tensor:
    """Split the intermediate width across simulated workers, then sum their outputs."""
    if shards < 1 or up.size(0) % shards or up.size(0) != down.size(1):
        raise ValueError("the shared intermediate width must divide evenly across shards")
    partials = []
    for local_up, local_down in zip(up.chunk(shards, 0), down.chunk(shards, 1), strict=True):
        hidden = F.silu(F.linear(x, local_up))
        partials.append(F.linear(hidden, local_down))
    return torch.stack(partials).sum(dim=0)  # An all-reduce in a distributed implementation.
