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

    @property
    def vocab_size(self) -> int:
        return self.model.config.vocab_size

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        cache=None,
        use_cache: bool = True,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ):
        """Return `(logits, cache)`, where logits has shape [batch, vocab] for the last position.

        With a cache, `input_ids` holds only the tokens that are not cached yet, and
        `position_ids` matches it. `attention_mask` always covers cached and new tokens.
        Both may be omitted when the batch has no padding.
        """
        output = self.model(
            input_ids=input_ids.to(self.device),
            attention_mask=None if attention_mask is None else attention_mask.to(self.device),
            position_ids=None if position_ids is None else position_ids.to(self.device),
            cache=cache,
            use_cache=use_cache,
            # Projecting every prompt position onto the vocabulary would be wasted work.
            logits_to_keep=1,
        )
        return output.logits[:, -1, :], output.cache if use_cache else None
