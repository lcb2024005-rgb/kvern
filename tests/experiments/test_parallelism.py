import torch
from torch.nn import functional as F

from kvern.experiments.parallelism import sharded_mlp, verify_greedy


@torch.inference_mode()
def test_speculative_greedy_matches_serial_tokens(tiny_model):
    prompt = [5, 6, 7]

    def predict(tokens):
        return tiny_model(torch.tensor([tokens]), use_cache=False).logits[0].argmax(-1).tolist()

    serial = []
    for _ in range(4):
        serial.append(predict(prompt + serial)[-1])

    # A perfect draft earns the bonus. A wrong second token invalidates all later guesses.
    for draft, expected in [
        (serial[:3], serial),
        ([serial[0], (serial[1] + 1) % tiny_model.config.vocab_size, 9], serial[:2]),
    ]:
        predictions = predict(prompt + draft)[len(prompt) - 1 :]
        assert verify_greedy(draft, predictions) == expected


def test_sharded_mlp_matches_dense():
    rng = torch.Generator().manual_seed(1)
    x = torch.randn(3, 8, generator=rng)
    up = torch.randn(16, 8, generator=rng)
    down = torch.randn(8, 16, generator=rng)
    dense = F.linear(F.silu(F.linear(x, up)), down)
    torch.testing.assert_close(sharded_mlp(x, up, down, shards=4), dense)
