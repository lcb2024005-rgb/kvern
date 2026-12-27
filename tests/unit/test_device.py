import pytest
import torch

from kvern.exceptions import DeviceUnavailableError
from kvern.runtime.device import resolve_device, resolve_dtype


def test_auto_uses_cuda_when_present(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda")


def test_auto_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")


def test_explicit_cuda_without_a_gpu_is_an_error_not_a_silent_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(DeviceUnavailableError):
        resolve_device("cuda")


def test_auto_dtype_is_half_precision_on_gpu_and_full_on_cpu():
    assert resolve_dtype("auto", torch.device("cuda")) == torch.float16
    assert resolve_dtype("auto", torch.device("cpu")) == torch.float32


def test_explicit_dtype_is_respected():
    assert resolve_dtype("bfloat16", torch.device("cpu")) == torch.bfloat16
