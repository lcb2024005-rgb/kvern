import torch

from kvern.config import SamplingParams
from kvern.generation.logits import (
    apply_repetition_penalty,
    apply_temperature,
    apply_top_k,
    apply_top_p,
)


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

    def sample(self, logits: torch.Tensor, previous_ids: torch.Tensor) -> torch.Tensor:
        """Map logits [batch, vocab] and token history [batch, length] to token ids [batch]."""
        params = self.params
        logits = logits.float()
        if params.repetition_penalty != 1:
            previous_ids = previous_ids.to(logits.device)
            logits = apply_repetition_penalty(logits, previous_ids, params.repetition_penalty)
        if params.temperature == 0:
            return logits.argmax(dim=-1)
        logits = apply_temperature(logits, params.temperature)
        logits = apply_top_k(logits, params.top_k)
        logits = apply_top_p(logits, params.top_p)
        probabilities = logits.softmax(dim=-1).cpu()
        return torch.multinomial(probabilities, 1, generator=self.rng).squeeze(1)
