import torch

from kvern.config import SamplingParams
from kvern.exceptions import NumericalError
from kvern.generation.logits import (
    apply_repetition_penalty,
    apply_top_p,
    candidates,
    nucleus,
)

# Below this, dividing by the temperature could overflow, and the result is greedy anyway.
MIN_TEMPERATURE = 1e-5


class Sampler:
    """Chooses next tokens for one request. Holds that request's random state."""

    def __init__(self, params: SamplingParams):
        self.params = params
        # Sampling runs on the CPU so that a seed gives the same draws on every device.
        self.rng = torch.Generator()
        if params.seed is None:
            self.rng.seed()
        else:
            self.rng.manual_seed(params.seed)

    def draw(self) -> float:
        """A random number from [0, 1), for choosing on another device."""
        return torch.rand((), dtype=torch.float64, generator=self.rng).item()

    def sample(self, logits: torch.Tensor, previous_ids: torch.Tensor | None) -> torch.Tensor:
        """Map logits [batch, vocab] and token history [batch, length] to token ids [batch].

        The history is only needed for a repetition penalty.
        """
        params = self.params
        if not logits.isfinite().all():
            raise NumericalError("the model produced NaN or infinite scores")
        if params.repetition_penalty != 1:
            logits = apply_repetition_penalty(logits, previous_ids, params.repetition_penalty)
        if params.temperature <= MIN_TEMPERATURE:
            return logits.argmax(dim=-1)
        if params.top_k == 0 and params.top_p < 1:
            scores, token_ids = nucleus(logits / params.temperature, params.top_p)
        else:
            scores, token_ids = candidates(logits, params.top_k)
            scores = apply_top_p(scores / params.temperature, params.top_p)
        choice = torch.multinomial(scores.softmax(dim=-1), 1, generator=self.rng)
        return token_ids.gather(1, choice).squeeze(1)
