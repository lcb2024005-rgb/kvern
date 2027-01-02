"""A small vocabulary with one ID for each Unicode code point seen in training."""


class CharacterTokenizer:
    def __init__(self, text: str):
        # Order of first appearance gives the same IDs on every run.
        self.characters = tuple(dict.fromkeys(text))
        self._ids = {char: index for index, char in enumerate(self.characters)}

    def encode(self, text: str) -> list[int]:
        try:
            return [self._ids[char] for char in text]
        except KeyError as error:
            raise ValueError(f"unseen character {error.args[0]!r}") from None

    def decode(self, ids: list[int]) -> str:
        for token in ids:
            if type(token) is not int or not 0 <= token < len(self.characters):
                raise ValueError(f"unknown character ID {token!r}")
        return "".join(self.characters[token] for token in ids)
