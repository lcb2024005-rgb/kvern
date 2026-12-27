"""Exercises in tensor layout, execution and memory. All sizes are per matrix."""

from statistics import median
from time import perf_counter_ns

import torch
from torch.profiler import ProfilerActivity, profile, supported_activities

from kvern.runtime.memory import gpu_memory

SIZES = (32, 128, 512, 1024)
SEED = 43


def layout():
    """Follow the same twelve numbers through a transpose and a copy."""
    matrix = torch.arange(12, dtype=torch.float32).view(3, 4)
    transposed = matrix.T
    packed = transposed.contiguous()

    def describe(tensor):
        return {
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "contiguous": tensor.is_contiguous(),
            "shares_storage": tensor.untyped_storage().data_ptr()
            == matrix.untyped_storage().data_ptr(),
            "bytes": tensor.nbytes,
        }

    return {
        "matrix": describe(matrix),
        "transpose": describe(transposed),
        "packed": describe(packed),
        "broadcast_sum": (matrix + torch.arange(4)).sum(dim=1).tolist(),
        "gram_matrix": (matrix @ transposed).tolist(),
    }


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_calls(operation, device, calls, repeats, *, wait_each=False):
    """Compare time until the host returns with time until all the work is done."""
    operation()  # Warm up once, including first use of libraries and memory pages.
    synchronize(device)
    elapsed, submitted = [], []
    for _ in range(repeats):
        start = perf_counter_ns()
        for _ in range(calls):
            operation()
            if wait_each:
                synchronize(device)
        if device.type == "cuda":
            submitted.append((perf_counter_ns() - start) / calls / 1000)
            if not wait_each:
                synchronize(device)
        elapsed.append((perf_counter_ns() - start) / calls / 1000)
    return {
        "calls_per_sample": calls,
        "completed_us": elapsed,
        "median_us": median(elapsed),
        "host_return_us": submitted or None,
    }


def allocation(size, device):
    """Touch a scratch matrix and let it go without flushing the allocator."""
    if device.type == "cuda":
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    before = gpu_memory(device)
    scratch = torch.ones(size, size, device=device, dtype=torch.float32)
    synchronize(device)
    live, payload = gpu_memory(device), scratch.nbytes
    del scratch
    synchronize(device)
    return {
        "payload_bytes": payload,
        "cuda_before": before,
        "cuda_live": live,
        "cuda_released": gpu_memory(device),
    }


def profile_operations(a, b):
    """Profile one expression separately from the timed calls, including its temporaries."""
    activities = [ProfilerActivity.CPU]
    cuda = a.is_cuda
    if cuda:
        if ProfilerActivity.CUDA not in supported_activities():
            raise RuntimeError("CUDA profiling is unavailable in this PyTorch installation")
        activities.append(ProfilerActivity.CUDA)
    synchronize(a.device)
    with profile(activities=activities, profile_memory=True) as trace:
        result = (a @ b) + a
        synchronize(a.device)
    del result
    return [
        {
            "operation": event.key,
            "calls": event.count,
            "self_cpu_us": event.self_cpu_time_total,
            "self_cpu_bytes": event.self_cpu_memory_usage,
            "self_cuda_us": event.self_device_time_total if cuda else None,
            "self_cuda_bytes": event.self_device_memory_usage if cuda else None,
        }
        for event in trace.key_averages()
        if event.key.startswith("aten::")
    ]


@torch.inference_mode()
def experiment(size, device, repeats=5, *, with_profile=False):
    """Compare copy, addition and matrix multiplication on the same FP32 matrices."""
    if size not in SIZES or not 1 <= repeats <= 20:
        raise ValueError("choose a supported size and 1 to 20 repeats")
    # Small integers keep the products and partial sums exactly representable in FP32.
    rng = torch.Generator().manual_seed(SEED)
    left, right = torch.randint(-4, 5, (2, size, size), dtype=torch.float32, generator=rng)
    a, b = left.to(device), right.to(device)
    out = torch.empty_like(a)
    rows = []

    def run(name, operation, expected, transfers, flops, wait_each=False):
        observed = operation()
        synchronize(device)  # A nonblocking copy to host memory may still be in flight.
        torch.testing.assert_close(observed.cpu(), expected, rtol=0, atol=0)
        result = time_calls(
            operation, device, 20 if size <= 128 else 2, repeats, wait_each=wait_each
        )
        # Count logical reads and writes. Caches and the implementation affect real traffic.
        payload = transfers * a.nbytes
        seconds = result["median_us"] / 1e6
        rows.append(
            {
                "operation": name,
                **result,
                "logical_bytes": payload,
                "flops": flops,
                "flops_per_byte": flops / payload,
                "effective_GB_per_s": payload / seconds / 1e9,
                "GFLOP_per_s": flops / seconds / 1e9,
            }
        )

    run("copy", lambda: out.copy_(a), left, 2, 0)
    run("add", lambda: torch.add(a, b, out=out), left + right, 3, size**2)
    run("matmul", lambda: torch.mm(a, b, out=out), left @ right, 3, 2 * size**3)
    if device.type == "cuda":
        run("add_wait_each", lambda: torch.add(a, b, out=out), left + right, 3, size**2, True)
        host = left.pin_memory()
        run("host_to_device", lambda: out.copy_(host, non_blocking=True), left, 1, 0)
        run("device_to_host", lambda: host.copy_(b, non_blocking=True), right, 1, 0)
    return {
        "device": str(device),
        "size": size,
        "allocation": allocation(size, device),
        "rows": rows,
        "profile": profile_operations(a, b) if with_profile else None,
    }
