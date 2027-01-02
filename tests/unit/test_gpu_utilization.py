"""In-process API tests. No model load, sockets, CUDA calls or NVIDIA bindings."""

import asyncio
import math
import threading
from types import SimpleNamespace

import httpx
import pytest
import torch
from prometheus_client.parser import text_string_to_metric_families

from kvern.api.app import create_app
from kvern.config import EngineConfig
from kvern.runtime import memory


def server(monkeypatch, device):
    app = create_app(EngineConfig())
    worker = app.state.worker
    worker.state = "ready"
    worker.engine = SimpleNamespace(
        model=SimpleNamespace(device=device),
        batcher=SimpleNamespace(
            scheduler=SimpleNamespace(running=[], waiting=[], preemptions=0),
            config=SimpleNamespace(max_active_requests=1),
        ),
        cache=SimpleNamespace(
            num_blocks=2,
            available_blocks=2,
            block_bytes=8,
            bytes_per_token=2,
            allocator=SimpleNamespace(shared=0, idle=0, evictions=0),
        ),
    )
    monkeypatch.setattr("kvern.api.worker.gpu_memory", lambda _: None)
    return app


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def percent(http):
    response = await http.get("/metrics")
    response.raise_for_status()
    family = next(
        metric
        for metric in text_string_to_metric_families(response.text)
        if metric.name == "kvern_gpu_utilization_percent"
    )
    assert family.type == "gauge" and len(family.samples) == 1
    return family.samples[0].value


@pytest.mark.parametrize("device,hip", [("cpu", None), ("mps", None), ("cuda:1", "6")])
def test_other_devices_never_start_a_query(monkeypatch, device, hip):
    app = server(monkeypatch, torch.device(device))
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "cuda", "12.8")

    def forbidden(*args):
        pytest.fail("a non-NVIDIA device started a probe")

    monkeypatch.setattr(torch.cuda, "utilization", forbidden, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch.cuda, "init", forbidden)
    monkeypatch.setattr(asyncio, "to_thread", forbidden)

    async def check():
        async with client(app) as http:
            assert (await http.get("/stats")).json()["gpu_utilization_percent"] is None
            assert math.isnan(await percent(http))

    asyncio.run(check())


@pytest.fixture
def cuda(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.version, "hip", None)
    return torch.device("cuda:2")


def test_missing_pytorch_support_is_optional(monkeypatch, cuda):
    monkeypatch.delattr(torch.cuda, "utilization", raising=False)
    assert asyncio.run(memory.GPUUtilization().read(cuda)) is None


@pytest.mark.parametrize("invalid", [-1, 101, True, None, float("nan")])
def test_invalid_readings_are_unavailable(monkeypatch, cuda, invalid):
    monkeypatch.setattr(torch.cuda, "utilization", lambda _: invalid, raising=False)
    assert asyncio.run(memory.GPUUtilization().read(cuda)) is None


def test_one_device_read_per_request_and_no_stale_value(monkeypatch, cuda):
    app = server(monkeypatch, cuda)
    calls = []
    values = iter([62, 0, 91, ModuleNotFoundError("pynvml"), RuntimeError("driver"), 100])

    def read(device):
        calls.append(device)
        result = next(values)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(torch.cuda, "utilization", read, raising=False)

    async def check():
        async with client(app) as http:
            assert (await http.get("/stats")).json()["gpu_utilization_percent"] == 62
            assert await percent(http) == 0
            assert await percent(http) == 91
            assert math.isnan(await percent(http))
            assert (await http.get("/stats")).json()["gpu_utilization_percent"] is None
            assert await percent(http) == 100
            app.state.worker.state = "stopping"
            assert math.isnan(await percent(http))
            app.state.worker.engine = None
            app.state.worker.state = "loading"
            assert (await http.get("/stats")).json()["gpu_utilization_percent"] is None
            assert math.isnan(await percent(http))
        assert calls == [cuda] * 6

    asyncio.run(check())


def test_stalled_driver_cannot_block_the_loop_or_spawn_duplicate_queries(monkeypatch, cuda):
    app = server(monkeypatch, cuda)
    calls, release = [], threading.Event()

    def slow(device):
        calls.append(threading.get_ident())
        release.wait(2)
        return 50

    monkeypatch.setattr(torch.cuda, "utilization", slow, raising=False)
    monkeypatch.setattr(memory, "UTILIZATION_TIMEOUT_S", 0.05)

    async def check():
        async with client(app) as http:
            try:
                stats, gauge = await asyncio.gather(http.get("/stats"), percent(http))
                assert stats.json()["gpu_utilization_percent"] is None and math.isnan(gauge)
                assert math.isnan(await percent(http))
                assert len(calls) == 1 and calls[0] != threading.get_ident()
            finally:
                release.set()

    asyncio.run(check())
