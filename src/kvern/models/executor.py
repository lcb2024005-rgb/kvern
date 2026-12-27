import torch


class ModelExecutor:
    """Runs forward passes and returns only the logits needed to choose the next token."""

    def __init__(self, model):
        self.model = model

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def max_context(self) -> int:
        return self.model.config.max_position_embeddings

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, cache=None, use_cache: bool = True):
        """Return `(logits, cache)`, where logits has shape [batch, vocab] for the last position.

        With a cache, `input_ids` holds only the tokens that are not cached yet.
        """
        output = self.model(
            input_ids=input_ids.to(self.device),
            cache=cache,
            use_cache=use_cache,
            # Projecting every prompt position onto the vocabulary would be wasted work.
            logits_to_keep=1,
        )
        return output.logits[:, -1, :], output.cache if use_cache else None
