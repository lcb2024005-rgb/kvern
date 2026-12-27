"""A real server on a real port, so that streaming and disconnects are tested for real."""

import socket
import threading
import time
from contextlib import contextmanager

import httpx
import pytest
import uvicorn
from helpers import wait_for

from kvern.api.app import create_app
from kvern.config import EngineConfig
from kvern.engine import InferenceEngine
from kvern.tokenizer.tokenizer import Tokenizer


class SlowExecutor:
    """Adds a pause to every model call, so tests can act while something is running."""

    def __init__(self, executor, seconds):
        self._executor, self.seconds, self.fail = executor, seconds, None

    def __getattr__(self, name):
        return getattr(self._executor, name)

    def run(self, *args):
        time.sleep(self.seconds)
        if self.fail:
            raise self.fail
        return self._executor.run(*args)


@pytest.fixture
def serve(tiny_qwen, byte_tokenizer):
    @contextmanager
    def serve(step_s=0.0, load=None, api_key=None, server=None, **scheduler):
        config = EngineConfig(
            generation={"temperature": 0, "max_new_tokens": 8},
            cache={"memory_budget_mb": 1, "block_size": 4},
            scheduler={"max_active_requests": 2, **scheduler},
            server=server or {},
        )

        def load_tiny():
            engine = InferenceEngine(tiny_qwen, Tokenizer(byte_tokenizer), config)
            engine.batcher.executor = SlowExecutor(engine.batcher.executor, step_s)
            return engine

        app = create_app(config, load or load_tiny, api_key)
        listener = socket.create_server(("127.0.0.1", 0))
        uvicorn_config = uvicorn.Config(app, log_config=None, timeout_graceful_shutdown=2)
        instance = uvicorn.Server(uvicorn_config)
        thread = threading.Thread(target=instance.run, args=([listener],), daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        # `trust_env=False` skips proxies and speeds up creating a client.
        with httpx.Client(base_url=url, timeout=20, trust_env=False) as client:
            client.worker = app.state.worker
            if load is None:
                wait_for(lambda: client.worker.state == "ready")
            try:
                yield client
            finally:
                instance.should_exit = True
                thread.join(15)
                assert not thread.is_alive()

    return serve
