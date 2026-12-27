from kvern.tokenizer.tokenizer import IncrementalDetokenizer, Tokenizer


class TextStream:
    """Turns output tokens into text that is safe to send, and watches for stop texts.

    A stop text can be spread over several tokens. Text that might be the beginning of one is
    held back until it is clear whether the rest follows.
    """

    def __init__(self, tokenizer: Tokenizer, stop: tuple[str, ...] = ()):
        self._detokenizer: IncrementalDetokenizer = tokenizer.detokenizer()
        self._stop = stop
        self._held = ""
        self.stopped = False

    def add(self, token_id: int) -> str:
        return self._release(self._detokenizer.add(token_id), last=False)

    def finish(self) -> str:
        """Return what was held back, now that nothing more will follow."""
        return self._release(self._detokenizer.finish(), last=True)

    def _release(self, new: str, last: bool) -> str:
        if self.stopped:
            return ""
        text = self._held + new
        found = [position for stop in self._stop if (position := text.find(stop)) >= 0]
        if found:
            self.stopped, self._held = True, ""
            return text[: min(found)]
        keep = 0 if last else self._possible_start(text)
        self._held = text[len(text) - keep :]
        return text[: len(text) - keep]

    def _possible_start(self, text: str) -> int:
        """Length of the longest end of `text` that begins one of the stop texts."""
        longest = max((len(stop) - 1 for stop in self._stop), default=0)
        for length in range(min(longest, len(text)), 0, -1):
            if any(stop.startswith(text[-length:]) for stop in self._stop):
                return length
        return 0
