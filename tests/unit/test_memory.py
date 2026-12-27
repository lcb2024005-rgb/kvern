import torch

from kvern.runtime.memory import gpu_memory


def test_there_is_no_gpu_memory_on_a_cpu():
    assert gpu_memory(torch.device("cpu")) is None


def test_the_numbers_come_from_pytorch(monkeypatch):
    asked = []

    def answer(value):
        return lambda device: asked.append(device) or value

    monkeypatch.setattr(torch.cuda, "memory_allocated", answer(1))
    monkeypatch.setattr(torch.cuda, "memory_reserved", answer(2))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", answer(3))
    device = torch.device("cuda", 0)
    assert gpu_memory(device) == {"allocated_bytes": 1, "reserved_bytes": 2, "peak_bytes": 3}
    assert asked == [device] * 3
