"""Everyday commands, the same on Windows, Linux and macOS. Run it with the Python of .venv.

    python tasks.py check          is this machine ready?
    python tasks.py download       fetch the model, about 1 GB
    python tasks.py test           lint, and the offline tests
    python tasks.py test-model     tests with the real weights
    python tasks.py serve          start the server
    python tasks.py bench          CPU benchmarks, about 20 minutes, close other programs first
    python tasks.py bench-gpu      check and measure an NVIDIA GPU
    python tasks.py charts         draw docs/assets from the recorded results
    python tasks.py monitoring     server, Prometheus and Grafana in Docker

Anything after the name goes to the command: python tasks.py test tests/unit -x
"""

import importlib.metadata as metadata
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
PYTHON = sys.executable


def run(*command: str, **environment: str) -> None:
    print("\n>", *command, flush=True)
    done = subprocess.run(command, cwd=ROOT, env={**os.environ, **environment})
    if done.returncode:
        sys.exit(done.returncode)


def check(*_) -> None:
    """Print the state of everything Kvern needs, and end with 1 if something is missing."""
    problems = []
    print("Python       ", sys.version.split()[0])
    if sys.version_info < (3, 12):  # noqa: UP036 - older versions can still run this script
        problems.append("Python 3.12 or newer is needed")
    for name in ("torch", "transformers", "fastapi", "kvern"):
        try:
            print(f"{name:<13}", metadata.version(name))
        except metadata.PackageNotFoundError:
            problems.append(f'{name} is not installed: python -m pip install -e ".[dev]"')
    if problems:
        sys.exit("\n".join(problems))
    os.environ["HF_HUB_OFFLINE"] = "1"  # Read when the library is imported below.
    import torch

    from kvern import EngineConfig
    from kvern.models.loader import model_folder

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        print("GPU          ", gpu.name, f"{gpu.total_memory / 2**30:.1f} GB")
        print("CUDA         ", torch.version.cuda, "| bfloat16:", torch.cuda.is_bf16_supported())
        torch.ones(1, device="cuda").add_(1)  # Fails here if the driver does not fit.
    else:
        reason = "CPU build of PyTorch" if torch.version.cuda is None else "no usable GPU or driver"
        print("GPU           none:", reason)
    try:
        print("Model        ", model_folder(EngineConfig().model))
    except Exception:
        problems.append("the model is not downloaded: python tasks.py download")
    if problems:
        sys.exit("\n".join(problems))
    print("Ready.")


def download(*_) -> None:
    from kvern import EngineConfig
    from kvern.models.loader import model_folder

    print(model_folder(EngineConfig().model))


def test(*options) -> None:
    run(PYTHON, "-m", "ruff", "check", ".")
    run(PYTHON, "-m", "ruff", "format", "--check", ".")
    run(PYTHON, "-m", "pytest", *options)


def test_model(*options) -> None:
    run(PYTHON, "-m", "pytest", "-m", "real_model", *options)


def serve(*options) -> None:
    run(PYTHON, "-m", "kvern.api", *(options or ("--config", "configs/cpu.yaml")))


def bench(*options) -> None:
    for name in ("step", "kv_cache", "batching", "prefix_cache", "scheduling"):
        output = f"results/local/{name}.json"
        script = f"benchmarks/benchmark_{name}.py"
        run(PYTHON, script, "--config", "configs/cpu.yaml", "--output", output, *options)


def bench_gpu(*options) -> None:
    run(PYTHON, "benchmarks/gpu_check.py", *options)


def charts(*options) -> None:
    run(PYTHON, "benchmarks/charts.py", *options)


def monitoring(*options) -> None:
    run("docker", "compose", "--profile", "monitoring", "up", "--build", *options)


COMMANDS = {
    "check": check,
    "download": download,
    "test": test,
    "test-model": test_model,
    "serve": serve,
    "bench": bench,
    "bench-gpu": bench_gpu,
    "charts": charts,
    "monitoring": monitoring,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    COMMANDS[sys.argv[1]](*sys.argv[2:])
