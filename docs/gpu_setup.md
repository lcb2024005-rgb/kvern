# GPU setup

**Kvern has not been run on a GPU yet.** This page is the plan for the first run, written for Windows, Python 3.12 and an RTX 2050 with 4 GB and driver 555.99. Everything it asks for runs locally.

## Install

Driver 555.99 comes from the time of CUDA 12.5. PyTorch brings its own CUDA libraries, and [NVIDIA's compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) lets programs built for any CUDA 12 version run on Windows drivers from 527.41 on. The `cu126` build should therefore work. CUDA 13 (`cu130`) needs driver 580 or newer.

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

This downloads about 2.6 GB. Then the rest, and the model with about 1 GB:

```powershell
.venv\Scripts\python -m pip install -e ".[dev]" nvidia-ml-py
```

```powershell
.venv\Scripts\python tasks.py download
```

```powershell
.venv\Scripts\python tasks.py check
```

The last command must name the RTX 2050. If it says `CPU build of PyTorch`, the second command did not take effect: run it again with `--force-reinstall`.

## Run

1. The offline tests. They use a tiny model on the CPU and must pass on this machine too.

   ```powershell
   .venv\Scripts\python tasks.py test
   ```

2. The GPU check. It compares scores and tokens with FP32 on the CPU, FP16 with BF16, choosing tokens on the GPU with doing it on the CPU, and records the time of a step and the memory. Close games and browsers first, and plug in the charger.

   ```powershell
   .venv\Scripts\python tasks.py bench-gpu
   ```

3. The same comparisons as on the CPU:

   ```powershell
   .venv\Scripts\python benchmarks\benchmark_batching.py --config configs/rtx2050.yaml --repeats 7 --output results/gpu/batching_modes.json
   ```

   ```powershell
   .venv\Scripts\python benchmarks\compare_huggingface.py --config configs/rtx2050.yaml --output results/gpu/huggingface.json
   ```

   This one holds two copies of the model, about 2 GB in FP16. If it stops with `CUDA out of memory`, leave it out.

4. Where the time goes:

   ```powershell
   .venv\Scripts\python benchmarks\profile_engine.py --config configs/rtx2050.yaml --output results/gpu/profile.json
   ```

5. A server under load. In one terminal:

   ```powershell
   .venv\Scripts\python tasks.py serve --config configs/rtx2050.yaml
   ```

   In another:

   ```powershell
   .venv\Scripts\python benchmarks\load_test.py --rates 1 2 4 8 --seconds 60 --max-tokens 64 --output results/gpu/load.json
   ```

## What to send back

The folder `results/gpu`, and the text of any command that failed. The files hold the model, versions, hardware, settings and timings, and no prompts of yours.

What the numbers decide:

| Result in `check.json` | Decision |
|---|---|
| `finite` is false for FP16 | Use BF16, if the GPU has it in hardware |
| `agreeing_tokens` low for one format | Use the other, or say so in the documentation |
| `sampling`: `device_against_host` at or below 1 | Change `sampling: auto` back to the CPU |
| `decode`: `cache_ms` a large part of `step_ms` | Work on the cache copy is worth it, up to a kernel that reads blocks in place |
| `memory`: `peak_bytes` far below 4 GB | Raise `memory_budget_mb` and `max_active_requests` in `configs/rtx2050.yaml` |
| `oversized_cache` is not a clear message | Fix the error handling |

## Docker

The [Dockerfile](../Dockerfile) has the build arguments for a CUDA image at its top. Its PyTorch version exists for that index, but the image has never been built.
