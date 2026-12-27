import argparse
import sys

from kvern.config import EngineConfig, SamplingParams
from kvern.engine import InferenceEngine
from kvern.exceptions import KvernError


def main() -> None:
    parser = argparse.ArgumentParser(prog="kvern", description="Generate text with Kvern.")
    parser.add_argument("prompt")
    parser.add_argument("--config", help="YAML file, for example configs/cpu.yaml")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--temperature", type=float, help="0 for greedy decoding")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--repetition-penalty", type=float)
    parser.add_argument("--seed", type=int)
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
        for text in engine.stream(args.prompt, params, chat=not args.raw):
            print(text, end="", flush=True)
        print()
    except (KvernError, ValueError, OSError) as error:
        sys.exit(f"kvern: {error}")


if __name__ == "__main__":
    main()
