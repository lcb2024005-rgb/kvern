from kvern.exceptions import InvalidRequestError

REPLACEMENT = "\ufffd"


class Tokenizer:
    def __init__(self, hf_tokenizer):
        self.hf = hf_tokenizer

    def encode(self, text: str) -> list[int]:
        return self.hf.encode(text, add_special_tokens=False)

    def encode_chat(self, messages: list[dict]) -> list[int]:
        # Validate message content before the template supplies its own turn delimiters.
        reserved = getattr(self.hf, "all_special_tokens", ())
        for message in messages:
            if any(token and token in message["content"] for token in reserved):
                raise InvalidRequestError(
                    "Chat content contains a reserved tokenizer token. "
                    "Use raw generation with chat_template=false for literal input."
                )
        text = self.hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.encode(text)

    def decode(self, token_ids: list[int]) -> str:
        return self.hf.decode(token_ids, skip_special_tokens=True)

    def detokenizer(self) -> "IncrementalDetokenizer":
        return IncrementalDetokenizer(self.hf)


class IncrementalDetokenizer:
    """Turns a stream of tokens into a stream of text.

    Tokens cannot be decoded one at a time: a character such as an emoji can span several
    tokens, and some tokenizers change spacing based on the previous token. So each step
    decodes a short window and emits only what is new, holding back incomplete characters.
    """

    def __init__(self, hf_tokenizer):
        self.hf = hf_tokenizer
        self.tokens: list[int] = []
        self.window_start = 0  # First token of the decoding window.
        self.emitted_end = 0  # Tokens before this index are already emitted.

    def _decode(self, start: int, end: int | None = None) -> str:
        return self.hf.decode(self.tokens[start:end], skip_special_tokens=True)

    def _pending(self) -> str:
        already_sent = self._decode(self.window_start, self.emitted_end)
        return self._decode(self.window_start)[len(already_sent) :]

    def add(self, token_id: int) -> str:
        self.tokens.append(token_id)
        text = self._pending()
        if not text or text.endswith(REPLACEMENT):
            return ""
        self.window_start, self.emitted_end = self.emitted_end, len(self.tokens)
        return text

    def finish(self) -> str:
        """Return text still held back, for example a character cut off by the token limit."""
        text = self._pending()
        self.window_start = self.emitted_end = len(self.tokens)
        return text
