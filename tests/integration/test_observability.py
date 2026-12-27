import json
import logging

import pytest
from helpers import wait_for
from prometheus_client.parser import text_string_to_metric_families

from kvern.api.logs import JsonFormatter, TextFormatter

HELLO = {"prompt": "hello", "chat_template": False}


def read_metrics(client):
    families = text_string_to_metric_families(client.get("/metrics").text)
    samples = [sample for family in families for sample in family.samples]
    return {(s.name, *s.labels.values()) if s.labels else s.name: s.value for s in samples}


def test_metrics_count_requests_tokens_and_reuse(serve):
    with serve() as client:
        before = read_metrics(client)
        assert before["kvern_ready"] == 1
        assert before["kvern_requests_total", "error"] == 0
        for _ in range(2):
            client.post("/v1/generate", json=HELLO)
        after = read_metrics(client)
        assert after["kvern_requests_total", "length"] == 2
        assert after["kvern_prompt_tokens_total"] == 10
        assert after["kvern_cached_prompt_tokens_total"] == 4  # One block, the second time.
        assert after["kvern_generated_tokens_total"] == 16
        assert after["kvern_time_to_first_token_seconds_count"] == 2
        assert after["kvern_inter_token_latency_seconds_count"] == 14
        assert after["kvern_request_duration_seconds_count"] == 2
        first_tokens = after["kvern_time_to_first_token_seconds_sum"]
        assert first_tokens >= after["kvern_queue_time_seconds_sum"]
        assert after["kvern_request_duration_seconds_sum"] > first_tokens
        assert after["kvern_kv_cache_used_bytes"] == 0
        assert after["kvern_kv_cache_total_bytes"] == 2**20


def test_metrics_show_load_cancellation_refusals_and_errors(serve):
    with serve(step_s=0.02, max_active_requests=1, max_waiting_requests=1) as client:
        long = {**HELLO, "max_new_tokens": 100, "stream": True}
        with client.stream("POST", "/v1/generate", json=long) as running:
            running_text = running.iter_text()  # Dropping it would close the connection.
            next(running_text)
            with client.stream("POST", "/v1/generate", json=long):
                assert client.post("/v1/generate", json=HELLO).status_code == 429
                during = read_metrics(client)
        assert (during["kvern_requests_running"], during["kvern_requests_waiting"]) == (1, 1)
        assert during["kvern_requests_rejected_total"] == 1
        assert during["kvern_kv_cache_used_bytes"] > 0
        wait_for(lambda: read_metrics(client)["kvern_requests_total", "cancelled"] == 2)
        client.worker.engine.batcher.executor.fail = RuntimeError("broken")
        client.post("/v1/generate", json=HELLO)
        assert read_metrics(client)["kvern_requests_total", "error"] == 1


def test_metrics_work_before_the_model_is_loaded(serve):
    def fail():
        raise OSError("no such model")

    with serve(load=fail) as client:
        assert read_metrics(client)["kvern_ready"] == 0


@pytest.fixture
def request_log(caplog):
    caplog.set_level(logging.INFO, "kvern.requests")
    return lambda: [r for r in caplog.records if r.name == "kvern.requests"]


def test_each_request_leaves_one_line_without_its_text(serve, request_log):
    with serve() as client:
        reply = client.post("/v1/generate", json=HELLO).json()
        client.worker.engine.batcher.executor.fail = RuntimeError("broken")
        client.post("/v1/generate", json=HELLO)
    good, bad = (json.loads(JsonFormatter().format(record)) for record in request_log())
    assert (good["request_id"], good["outcome"]) == (reply["id"], "length")
    assert (good["prompt_tokens"], good["completion_tokens"]) == (5, 8)
    assert 0 < good["ttft_ms"] <= good["duration_ms"]
    assert "hello" not in json.dumps(good)
    assert (bad["outcome"], bad["error"]) == ("error", "RuntimeError: broken")


def test_logs_for_people_show_the_same_fields():
    record = logging.LogRecord("kvern", logging.INFO, "", 0, "done", (), None)
    record.fields = {"tokens": 3}
    assert TextFormatter().format(record).endswith("kvern: done tokens=3")


def test_the_dashboard_uses_only_metrics_that_exist(serve):
    import re
    from pathlib import Path

    dashboard = json.loads(
        (Path(__file__).parents[2] / "deploy/grafana/dashboards/kvern.json").read_text()
    )
    queries = [target["expr"] for panel in dashboard["panels"] for target in panel["targets"]]
    with serve() as client:
        names = {key if isinstance(key, str) else key[0] for key in read_metrics(client)}
    used = {name for query in queries for name in re.findall(r"kvern_\w+", query)}
    assert used
    assert used <= names
