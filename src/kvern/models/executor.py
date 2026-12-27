import torch

from kvern.cache.kv_cache import KVCache, Sequence
from kvern.models.qwen import QwenModel


class ModelExecutor:
    """Turns lists of tokens into one model call, and returns the logits of each last token."""

    def __init__(self, model: QwenModel, max_sequence_length: int | None = None):
        self.model = model
        self._limit = max_sequence_length

    @property
    def vocab_size(self) -> int:
        return self.model.config.vocab_size

    @property
    def max_context(self) -> int:
        """The most tokens that one request may have, prompt and output together."""
        return min(self.model.config.max_context, self._limit or self.model.config.max_context)

    def run(
        self,
        token_ids: list[list[int]],
        cache: KVCache | None = None,
        sequences: list[Sequence] | None = None,
    ) -> torch.Tensor:
        """Compute rows of new tokens together and return FP32 logits [rows, vocab] on the CPU.

        With a cache, each row continues its sequence. The sequences only advance when the
        whole call succeeds. A row with NaN or infinite numbers anywhere gets NaN for all its
        logits, and its sequence does not advance, so nobody can reuse what it stored.
        """
        lengths = [len(row) for row in token_ids]
        width, device = max(lengths), self.model.device
        tokens = torch.tensor([row + [0] * (width - len(row)) for row in token_ids])
        starts = torch.tensor([s.length for s in sequences] if cache else [0] * len(lengths))
        positions = starts[:, None] + torch.arange(width)
        view = cache.view(sequences, lengths) if cache else None
        logits = self.model(
            tokens.to(device),
            # Padding may run past the last position the model knows. It is ignored anyway.
            positions.clamp(max=self.model.config.max_context - 1).to(device),
            last=torch.tensor(lengths, device=device) - 1,
            cache=view,
        )
        # Copying also waits for the GPU, so errors surface here and not after `advance`.
        logits = logits.float().cpu()
        damaged = ~logits.isfinite().all(dim=1)
        if cache:
            damaged |= view.damaged_rows().cpu()
            for sequence, row, bad in zip(sequences, token_ids, damaged.tolist(), strict=True):
                if not bad:
                    sequence.advance(row)
        return logits.masked_fill(damaged[:, None], float("nan"))
