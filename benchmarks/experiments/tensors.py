"""Measure small tensor operations on one CPU thread and optionally on CUDA.

python benchmarks/experiments/tensors.py --profile --output results/experiments/tensors_cpu.json
python benchmarks/experiments/tensors.py --cuda --profile
"""

import argparse
import json
import platform
from pathlib import Path

import torch

from kvern.exceptions import DeviceUnavailableError
from kvern.experiments.tensors import SEED, SIZES, experiment, layout
from kvern.runtime.device import resolve_device


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cuda", action="store_true", help="also measure a CUDA device")
    parser.add_argument("--profile", action="store_true", help="profile the largest size")
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=[32, 128, 512])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("choose each size once")
    if not 1 <= args.repeats <= 20:
        parser.error("--repeats must be between 1 and 20")

    devices = [torch.device("cpu")]
    if args.cuda:
        try:
            devices.append(resolve_device("cuda"))
        except DeviceUnavailableError as error:
            parser.error(str(error))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        runs = [
            experiment(
                size, device, args.repeats, with_profile=args.profile and size == max(args.sizes)
            )
            for size in args.sizes
            for device in devices
        ]
    finally:
        torch.set_num_threads(threads)

    report = {
        "torch": torch.__version__,
        "seed": SEED,
        "dtype": "float32",
        "cpu_threads": 1,
        "processor": platform.processor(),
        "repeats": args.repeats,
        "gpu": torch.cuda.get_device_name() if args.cuda else None,
        "layout": layout(),
        "runs": runs,
    }
    print("| Device | Size | Operation | us/call | Effective GB/s | GFLOP/s |")
    print("|---|---:|---|---:|---:|---:|")
    for run in runs:
        for row in run["rows"]:
            print(
                f"| {run['device']} | {run['size']} | {row['operation']} | {row['median_us']:.2f} "
                f"| {row['effective_GB_per_s']:.2f} | {row['GFLOP_per_s']:.2f} |"
            )
        if run["profile"]:
            print(json.dumps(run["profile"], indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
