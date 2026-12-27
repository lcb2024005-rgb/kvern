import torch

from kvern.exceptions import DeviceUnavailableError


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise DeviceUnavailableError(
            "device is set to 'cuda' but PyTorch cannot see an NVIDIA GPU. "
            "Install a CUDA build of PyTorch, or set device to 'auto' or 'cpu'."
        )
    return device


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        # Half precision halves memory on a GPU. Many CPUs only emulate it, slowly.
        return torch.float16 if device.type == "cuda" else torch.float32
    return getattr(torch, name)


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work. CUDA calls return early, so timing without this is wrong."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
