"""Compare character IDs and two byte-pair vocabularies, entirely offline.

python benchmarks/experiments/compare_tokenizers.py
python benchmarks/experiments/compare_tokenizers.py --tokenizer path/to/local/checkpoint
"""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from kvern.experiments.bpe import ByteBPE
from kvern.experiments.characters import CharacterTokenizer

CORPUS = "mill mill mill mill\nwater mill water mill\ncaf\u00e9 cafe\u0301 \U0001f30a"
SAMPLES = ("mill mill", " mill mill", "water mill", "caf\u00e9", "cafe\u0301", "\U0001f30a", "a\n")
MERGES = 12


def train_hf():
    """Use Hugging Face's byte alphabet and its usual word boundaries."""
    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=256 + MERGES,
        min_frequency=2,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    raw.train_from_iterator([CORPUS], trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=raw, clean_up_tokenization_spaces=False)


def compare(hf, texts=SAMPLES):
    chars = CharacterTokenizer(CORPUS)
    bpe = ByteBPE.train(CORPUS, MERGES)
    rows = []
    for text in texts:
        character_ids = chars.encode(text)
        byte_ids = bpe.encode(text)
        hf_ids = hf.encode(text, add_special_tokens=False)
        assert chars.decode(character_ids) == bpe.decode(byte_ids) == text
        rows.append(
            {
                "text": text,
                "utf8_bytes": len(text.encode()),
                "characters": character_ids,
                "byte_bpe": byte_ids,
                "hugging_face": hf_ids,
                "hf_round_trip": hf.decode(hf_ids, clean_up_tokenization_spaces=False) == text,
            }
        )
    return {
        "vocab_size": {
            "characters": len(chars.characters),
            "byte_bpe": 256 + len(bpe.merges),
            "hugging_face": len(hf),
        },
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="local Hugging Face tokenizer directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.tokenizer:
        if not args.tokenizer.is_dir():
            parser.error("--tokenizer must name an existing local directory")
        hf = AutoTokenizer.from_pretrained(
            args.tokenizer, local_files_only=True, trust_remote_code=False
        )
    else:
        hf = train_hf()
    report = {
        "hf_source": args.tokenizer.name if args.tokenizer else "trained on corpus",
        "corpus": CORPUS,
        **compare(hf),
    }
    print("| Text | UTF-8 bytes | Characters | ByteBPE | Hugging Face | HF round trip |")
    print("|---|---:|---:|---:|---:|---|")
    for row in report["rows"]:
        print(
            f"| {ascii(row['text'])} | {row['utf8_bytes']} | {len(row['characters'])} "
            f"| {len(row['byte_bpe'])} | {len(row['hugging_face'])} | {row['hf_round_trip']} |"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
