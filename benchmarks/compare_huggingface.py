"""Compare Kvern with Hugging Face `generate()` on the same weights and prompts.

    python benchmarks/compare_huggingface.py --output results/huggingface_cpu.json

Both decode greedily, for different output lengths. Hugging Face runs one static batch, which
is how `generate()` works.
"""

from statistics import median
from time import perf_counter

import torch
from common import greedy, load_engine, make_batcher, make_prompts, parser, save
from transformers import AutoModelForCausalLM, StoppingCriteria

from kvern.models.loader import model_folder

OUTPUT_LENGTHS = [8, 24, 12, 16]


class OwnLimits(StoppingCriteria):
    """Mark each row as finished at its own limit."""

    def __init__(self, prompt_tokens, limits):
        self.ends = prompt_tokens + torch.tensor(limits)

    def __call__(self, input_ids, scores, **kwargs):
        return input_ids.shape[1] >= self.ends


def run_huggingface(model, prompts, limits):
    ids = torch.tensor(prompts, device=model.device)
    started = perf_counter()
    output = model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=max(limits),
        stopping_criteria=[OwnLimits(ids.shape[1], limits)],
        do_sample=False,
        repetition_penalty=1.0,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=0,
    )
    seconds = perf_counter() - started
    rows = output[:, ids.shape[1] :].tolist()
    return seconds, [row[:n] for row, n in zip(rows, limits, strict=True)]


def run_kvern(engine, prompts, limits):
    batcher = make_batcher(engine, slots=len(prompts))
    started = perf_counter()
    requests = [batcher.submit(p, greedy(n)) for p, n in zip(prompts, limits, strict=True)]
    batcher.run()
    return perf_counter() - started, [r.token_ids for r in requests]


def main():
    options = parser(__doc__)
    options.add_argument("--prompt-tokens", type=int, default=64)
    args = options.parse_args()
    engine = load_engine(args)
    reference = AutoModelForCausalLM.from_pretrained(
        model_folder(engine.config.model), dtype=engine.model.dtype
    )
    reference = reference.to(engine.model.device).eval()
    reference.generation_config.eos_token_id = None  # Output lengths are fixed.
    prompts = make_prompts(engine, len(OUTPUT_LENGTHS), args.prompt_tokens)
    run_huggingface(reference, prompts[:1], [4])  # Warm up.

    workloads = {
        "one request": (prompts[:1], [24]),
        "four requests": (prompts, OUTPUT_LENGTHS),
    }
    print("| Workload | Hugging Face tokens/s | Kvern tokens/s | Ratio |")
    print("|---|---:|---:|---:|")
    rows = []
    for name, (batch, limits) in workloads.items():
        seconds = {"huggingface": [], "kvern": []}
        for _ in range(args.repeats):
            hf_seconds, expected = run_huggingface(reference, batch, limits)
            our_seconds, output = run_kvern(engine, batch, limits)
            assert output == expected, "the two produced different tokens"
            seconds["huggingface"].append(hf_seconds)
            seconds["kvern"].append(our_seconds)
        rate = {key: sum(limits) / median(values) for key, values in seconds.items()}
        ratio = rate["kvern"] / rate["huggingface"]
        rows.append({"workload": name, "tokens_per_s": rate, "ratio": ratio, "seconds": seconds})
        print(f"| {name} | {rate['huggingface']:.1f} | {rate['kvern']:.1f} | {ratio:.2f}x |")
    save(args, engine, prompt_tokens=args.prompt_tokens, rows=rows)


if __name__ == "__main__":
    main()
