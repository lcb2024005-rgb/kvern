import argparse
import sys

from kvern.config import EngineConfig, SamplingParams
from kvern.engine import InferenceEngine
from kvern.exceptions import KvernError


def main() -> None:
    parser = argparse.ArgumentParser(prog="kvern", description="Generate text with Kvern.")
    parser.add_argument(
        "prompts", nargs="+", metavar="prompt", help="several prompts run together as one batch"
    )
    parser.add_argument("--config", help="YAML file, for example configs/cpu.yaml")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--temperature", type=float, help="0 for greedy decoding")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--repetition-penalty", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stop", action="append", help="end at this text; may be repeated")
    parser.add_argument("--raw", action="store_true", help="skip the chat template")
    args = parser.parse_args()

    # Windows consoles often default to an encoding that cannot print every language.
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        config = EngineConfig.from_yaml(args.config) if args.config else EngineConfig()
        given = {
            name: getattr(args, name)
            for name in SamplingParams.model_fields
            if getattr(args, name) is not None
        }
        params = SamplingParams(**{**config.generation.model_dump(), **given})
        engine = InferenceEngine.from_config(config)
        if len(args.prompts) == 1:
            for text in engine.stream(args.prompts[0], params, chat=not args.raw):
                print(text, end="", flush=True)
            print()
            return
        completions = engine.generate_batch(args.prompts, params, chat=not args.raw)
        for number, (prompt, done) in enumerate(zip(args.prompts, completions, strict=True), 1):
            print(f"[{number}] {prompt}\n{done.text}\n")
    except (KvernError, ValueError, OSError) as error:
        sys.exit(f"kvern: {error}")


if __name__ == "__main__":
    main()
