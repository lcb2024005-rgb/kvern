import torch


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
