from collections.abc import Callable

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
        logits, damaged = self._compute(token_ids, cache, sequences)
        # Copying also waits for the GPU, so errors surface here and not after `advance`.
        logits, damaged = logits.cpu(), damaged.cpu()
        self._advance(token_ids, cache, sequences, damaged.tolist())
        return logits.masked_fill(damaged[:, None], float("nan"))

    def run_and_choose(
        self,
        token_ids: list[list[int]],
        cache: KVCache | None,
        sequences: list[Sequence] | None,
        choose: Callable[[torch.Tensor], torch.Tensor],
    ) -> list[int | None]:
        """Like `run`, but pick the next tokens on the model's own device.

        `choose` maps logits [rows, vocab] to token ids [rows]. Only the ids and a mark for each
        damaged row come back to the CPU, in one transfer. Damaged rows give None.
        """
        logits, damaged = self._compute(token_ids, cache, sequences)
        # A choice based on NaN could be an invalid index, which on a GPU breaks the process.
        chosen = choose(logits.masked_fill(damaged[:, None], 0))
        chosen, damaged = torch.stack((chosen, damaged.long())).tolist()
        self._advance(token_ids, cache, sequences, damaged)
        return [None if bad else token for token, bad in zip(chosen, damaged, strict=True)]

    def _compute(self, token_ids, cache, sequences) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 logits [rows, vocab] and a mark for each damaged row, on the device."""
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
        logits = logits.float()
        damaged = ~logits.isfinite().all(dim=1)
        return logits, damaged | view.damaged_rows() if cache else damaged

    @staticmethod
    def _advance(token_ids, cache, sequences, damaged) -> None:
        if cache:
            for sequence, row, bad in zip(sequences, token_ids, damaged, strict=True):
                if not bad:
                    sequence.advance(row)
