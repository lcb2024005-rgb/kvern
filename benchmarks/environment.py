"""Facts that a result needs to be repeated or doubted: code, model, libraries and machine."""

import ctypes
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import transformers

import kvern
from kvern.models.loader import model_folder


def _run(*command, folder=None) -> str | None:
    try:
        done = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _commit() -> dict:
    """The commit of the code that runs, which need not be the one of this script."""
    folder = Path(kvern.__file__).parent
    changes = _run("git", "status", "--porcelain", "--", ".", folder=folder)
    return {
        "commit": _run("git", "rev-parse", "HEAD", folder=folder),
        "uncommitted_source_changes": None if changes is None else bool(changes),
    }


def _processor() -> str:
    if sys.platform == "win32":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        return next(line.split(":")[1].strip() for line in lines if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def _busy_and_total() -> tuple[int, int] | None:
    """Processor time used and passed since the start, over all cores."""
    if sys.platform == "win32":
        idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
        times = (ctypes.byref(t) for t in (idle, kernel, user))
        if not ctypes.windll.kernel32.GetSystemTimes(*times):
            return None
        total = kernel.value + user.value  # Kernel time includes idle time.
        return total - idle.value, total
    try:
        values = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    except (OSError, ValueError):
        return None
    return sum(values) - values[3] - values[4], sum(values)


def background_load(seconds: float = 1.0) -> float | None:
    """The share of processor time that other programs use. Call it while doing nothing."""
    before = _busy_and_total()
    time.sleep(seconds)
    after = _busy_and_total()
    if before is None or after is None or after[1] == before[1]:
        return None
    return (after[0] - before[0]) / (after[1] - before[1])


def _gpu(device: torch.device) -> dict | None:
    if device.type != "cuda":
        return None
    query = "--query-gpu=driver_version,memory.total,pstate,power.limit"
    return {
        "name": torch.cuda.get_device_name(device),
        "memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        "cuda_runtime": torch.version.cuda,
        "nvidia_smi": _run("nvidia-smi", query, "--format=csv,noheader"),
    }


def _revision(name: str, config) -> str | None:
    """Downloaded models live in a folder named after their commit."""
    if Path(name).is_dir():
        return None
    try:
        return model_folder(config).name
    except Exception:
        return None


def describe_machine() -> dict:
    """What can be said without a model: the code, the libraries and the computer."""
    return {
        **_commit(),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "system": platform.platform(),
        "processor": _processor(),
        "logical_cores": os.cpu_count(),
        "threads": torch.get_num_threads(),
        "background_load_now": background_load(),
        "gpu": _gpu(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
    }


def describe(engine) -> dict:
    config = engine.config
    return {
        **describe_machine(),
        "model": config.model.name,
        "model_revision": _revision(config.model.name, config.model),
        "device": str(engine.model.device),
        "dtype": str(engine.model.dtype),
        "gpu": _gpu(engine.model.device),
        "kv_cache_config": config.cache.model_dump(),
        "scheduler_config": config.scheduler.model_dump(),
    }
