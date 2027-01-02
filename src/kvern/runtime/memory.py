import asyncio

import torch

UTILIZATION_TIMEOUT_S = 0.25


def gpu_memory(device: torch.device) -> dict[str, int] | None:
    """What PyTorch holds on an NVIDIA GPU, in bytes, or None on other devices.

    `allocated` is in use by tensors. `reserved` also counts what PyTorch keeps for later.
    `peak` is the most that was ever allocated. The CUDA runtime itself takes a few hundred
    megabytes more, which only `nvidia-smi` shows.
    """
    if device.type != "cuda":
        return None
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_bytes": torch.cuda.max_memory_allocated(device),
    }


def _utilization(device: torch.device) -> int | None:
    try:
        value = torch.cuda.utilization(device)
    except Exception:
        # Optional nvidia-ml-py, driver and device errors vary by installation.
        return None
    return value if type(value) is int and 0 <= value <= 100 else None


class GPUUtilization:
    """One in-flight device read per server. Never reuse a completed sample."""

    def __init__(self):
        self._pending: asyncio.Task[int | None] | None = None

    async def read(self, device: torch.device) -> int | None:
        if device.type != "cuda" or torch.version.hip or not torch.version.cuda:
            return None
        if self._pending is None or self._pending.done():
            self._pending = asyncio.create_task(asyncio.to_thread(_utilization, device))
        try:
            # A slow driver must not block the event loop. A timeout or disconnect
            # leaves this read in flight so new scrapes cannot pile up more work.
            return await asyncio.wait_for(asyncio.shield(self._pending), UTILIZATION_TIMEOUT_S)
        except TimeoutError:
            return None
