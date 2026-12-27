# B1 · How many tokens are in a wave?

Predict how many tokens you need to represent `🌊`. Try a character vocabulary, then two byte-pair encoders trained on the same short text. The [comparison script](../../benchmarks/experiments/compare_tokenizers.py) runs offline from the project root.

```powershell
.venv\Scripts\python benchmarks/experiments/compare_tokenizers.py --output results/experiments/tokenizers_cpu.json
```

## Build the smallest useful vocabulary

The [character tokenizer](../../src/kvern/experiments/characters.py) gives each distinct Unicode code point its own ID, in order of first appearance. Repetitions reuse an ID. Decoding looks up the characters and joins them.

```python
from kvern.experiments.characters import CharacterTokenizer

chars = CharacterTokenizer("mill 🌊")
assert chars.characters == ("m", "i", "l", " ", "🌊")
assert chars.encode("mill") == [0, 1, 2, 2]
assert chars.decode([4, 3, 0]) == "🌊 m"
```

Try `chars.encode("river")`. The first unseen character raises an error. [ByteBPE](../../src/kvern/experiments/bpe.py) starts with a token for every possible byte, so it can represent a new word before learning a single merge. The price is that one character may require several tokens.

## Read the results

The two BPE trainers start with 256 byte symbols and can learn up to 12 merges. The Hugging Face example uses its byte-level pre-tokenizer, which splits text into pieces before training. The teaching implementation counts pairs over the entire byte stream. The [recorded run](../../results/experiments/tokenizers_cpu.json) includes the training corpus, vocabulary sizes and all three lists of IDs for each sample.

| Input | UTF-8 bytes | Character IDs | ByteBPE tokens | Hugging Face tokens |
|---|---:|---:|---:|---:|
| `"mill mill"` | 9 | 9 | 2 | 2 |
| `" mill mill"` | 10 | 10 | 1 | 2 |
| `"caf\u00e9"` | 5 | 4 | 3 | 3 |
| `"cafe\u0301"` | 6 | 5 | 4 | 4 |
| `"🌊"` | 4 | 1 | 4 | 4 |

The leading space in the second row lets ByteBPE reuse its learned pair of two `" mill"` pieces. The Hugging Face trainer keeps the two pieces separate. The two spellings of café look alike, but one uses a single accented code point and the other uses an additional combining mark. Neither example normalizes the text. All seven samples decoded exactly.

**Try a checkpoint vocabulary.** Pass `--tokenizer` followed by a directory containing a local Hugging Face tokenizer. This replaces only the third column of token IDs. The script reads tokenizer files locally, disables remote code and loads no model weights. Inspect `hf_round_trip` for changes caused by normalization or unknown tokens.

In Kvern, token counts determine whether a prompt fits the context and how many KV blocks to reserve. Use the tokenizer paired with the model for those decisions. Even when two vocabularies produce the same number of tokens, the IDs can name different embedding rows.

See the [tests](../../tests/experiments/test_character_tokenizer.py) and [other inference experiments](../experiments.md).
