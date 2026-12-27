# Tensors, execution and memory

How much work does it take to move a matrix, add two matrices, or multiply them? The [experiment](../../benchmarks/experiments/tensors.py) uses the same seeded FP32 inputs for all three operations. It needs no model files. Start in the project root.

```powershell
.venv\Scripts\python benchmarks/experiments/tensors.py --profile --output results/experiments/tensors_cpu.json
```

## B2 · Which operations copy data?

```python
import torch

x = torch.arange(12, dtype=torch.float32).view(3, 4)
y = x.T
z = y.contiguous()
print(x.stride(), y.stride(), z.stride())
print((x + torch.arange(4)).sum(dim=1))
print(x @ y)
```

A stride counts how many elements to move in storage when an index increases by one. For `x[1, 2]`, the offset is `1 × 4 + 2 × 1 = 6`. For `y[2, 1]`, it is `2 × 1 + 1 × 4 = 6`. Both expressions read the same value at the same address.

| Tensor | Shape | Strides | Uses the original storage |
|---|---|---|---|
| `x` | 3 × 4 | 4, 1 | Yes |
| `y` | 4 × 3 | 1, 4 | Yes |
| `z` | 4 × 3 | 3, 1 | No |

Each tensor describes 48 bytes of values. Here there are only two distinct 48-byte allocations. Try changing `x[1, 2]` and checking both copies of the value. Only the transpose follows the change. This distinction matters when [Kvern joins scattered cache blocks](../internals.md#the-kv-cache) into a tensor for attention.

The addition broadcasts four values across three rows. Reducing each row gives `[12, 28, 44]`. Matrix multiplication instead takes pairwise dot products of the original rows. For example, the first two rows give `0×4 + 1×5 + 2×6 + 3×7 = 38`. Inspect the saved `layout` object to check both results.

## B13 · When is a GPU operation finished?

Only the CPU path was measured here. On a machine with a CUDA build of PyTorch and a compatible GPU, the following command runs both devices. It fails explicitly if CUDA is unavailable.

```powershell
.venv\Scripts\python benchmarks/experiments/tensors.py --cuda --profile --output results/experiments/tensors_cuda.json
```

The CPU can submit CUDA work and return while the device is still executing it. The [timing loop](../../src/kvern/experiments/tensors.py) warms up the operation, waits for the device, times a group of calls, then waits for completion. The CUDA report gives two wall-clock measurements per call.

- `host_return_us` ends when Python finishes the loop. It includes any waits inside the loop.
- `completed_us` also includes the final wait. This is the time used for throughput.

Compare `add` with `add_wait_each` at size 32. Both perform identical additions on the same stream. The latter waits after every call. Does the difference shrink at size 512? Compare those rows with `host_to_device` and `device_to_host` to see the cost of moving data across the link. The transfer tests reuse pinned host memory and count each transferred byte once. Pinning and allocation are outside the timer.

## B14 · Follow a temporary allocation

For a 512 × 512 FP32 matrix the payload is `512 × 512 × 4 = 1,048,576` bytes. The experiment allocates one scratch matrix, fills it and releases it. CUDA runs reset the peak counter for this exercise and record the allocator before, during and after the allocation. Compare `allocated_bytes`, the memory occupied by live tensors, with `reserved_bytes`, which also includes memory PyTorch keeps for reuse. A free tensor can leave the reserved total unchanged. The peak belongs to this exercise and includes the live input buffers. The CPU report leaves CUDA counters empty.

With `--profile`, the largest size gets a separate trace of `(a @ b) + a`. In the [CPU report](../../results/experiments/tensors_cpu.json), `aten::mm` and `aten::add` each account for 1 MiB of output storage. Self time excludes nested calls, so a wrapper such as `aten::matmul` can have little self time even when its child does most of the work. The timed operations reuse an output buffer. Profiling uses ordinary temporary results and runs separately. CUDA profiling also requires profiler support in the local PyTorch installation.

## B15 · Compare arithmetic with data movement

For square matrices with side length `n`, count a multiply and add as two floating-point operations. Count each input once and each output once. The ratio of operations to bytes is called arithmetic intensity.

| Operation | Logical bytes | Approximate operations | Operations per byte |
|---|---:|---:|---:|
| Copy | 8n² | 0 | 0 |
| Add | 12n² | n² | 1/12 |
| Matrix multiply | 12n² | 2n³ | n/6 |

In the recorded one-thread CPU run at size 512, copying took 137 µs, adding took 168 µs and multiplying took 7,721 µs per call. The addition and multiplication have the same logical byte count. The multiplication does about 1,024 times as much arithmetic, reusing each input across many products. The run measured 18.74 effective GB/s for addition and 34.77 GFLOP/s for multiplication.

The script checks results against CPU tensors before timing. It reports medians of five samples by default and saves every sample. Each sample groups 20 calls for sizes 32 and 128, or two calls for sizes 512 and 1,024. Try `--sizes 128 512 1024 --repeats 9`. The largest individual FP32 matrix takes 4 MiB. Library workspaces and the CUDA runtime use additional memory.

Effective GB/s uses the logical byte count. Cache hits, repeated reads and dispatch overhead can all affect the result. To decide whether a particular kernel saturates memory or arithmetic hardware, collect device counters on that hardware. These small experiments alone cannot establish that.

See the [tests](../../tests/experiments/test_tensors.py) and [other inference experiments](../experiments.md).
