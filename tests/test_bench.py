"""Benchmark harness against a fake model server (real HTTP on localhost, no model needed)."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from amoeba_environments import bench
from amoeba_environments.null import deterministic_stream, write_stream

from conftest import default_outputs

OUTPUTS = {schema.__name__: out.model_dump_json() for schema, out in default_outputs().items()}


def tokenize(text: str) -> list[str]:
    return re.findall(r"\s*\S+|\s+", text)


class FakeServer(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def _reply(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/chat/completions"):
            name = body["response_format"]["json_schema"]["name"]
            msg = {"content": OUTPUTS[name]}
            self._reply(200, {"choices": [{"message": msg}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}})
        elif self.path == "/tokenize":
            toks = [{"id": i, "piece": t} for i, t in enumerate(tokenize(body["content"]), start=1)]
            bos = [{"id": 0, "piece": "<s>"}] if body["add_special"] else []
            self._reply(200, {"tokens": bos + toks})
        elif self.path == "/completion":
            token = body["logit_bias"][0][0]
            self._reply(200, {"completion_probabilities": [{"id": token, "logprob": -1.0}]})
        else:
            self._reply(404, {"error": "not found"})


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def _worker_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Worker subprocesses must import the same source trees as this test run."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))


def run(**kw):
    import asyncio

    return asyncio.run(bench.run_bench(**kw))


@pytest.mark.parametrize("cells", [1, 2, 4])
def test_concurrent_cells_report_rss_disk_latency(server, cells):
    doc = run(cells=cells, stream="random", steps=3, base_url=server + "/v1", scorer_url=server)
    assert doc["schema_version"] == bench.BENCH_SCHEMA_VERSION
    assert doc["config"]["cells"] == cells and len(doc["cells"]) == cells
    assert len({c["pid"] for c in doc["cells"]}) == cells  # separate processes
    for c in doc["cells"]:
        assert c["steps"] == 3 and c["step_errors"] == 0
        assert c["rss_bytes"]["peak"] > 1_000_000
        assert c["rss_bytes"]["peak"] >= c["rss_bytes"]["end"] > 0
        assert c["disk_bytes"] > 0
        for stage in ("perceive", "model", "decide", "act", "score", "total"):
            lat = c["latency_ms"][stage]
            assert lat["count"] == 3
            assert 0 <= lat["p50"] <= lat["p90"] <= lat["p99"] <= lat["max"]
        # fake scorer gives every token -1 nat, so excess = bits - H_true is finite and reported
        assert c["surprise"]["scored_steps"] == 3
        assert c["surprise"]["mean_excess_bits"] is not None
    s = doc["summary"]
    assert s["total_steps"] == 3 * cells
    assert s["rss_bytes_sum_peak"] >= s["rss_bytes_max_peak"] > 0
    assert s["latency_ms"]["total"]["count"] == 3 * cells
    json.dumps(doc)


def test_cells_get_distinct_seeds_and_databases(server, tmp_path):
    doc = run(cells=2, stream="random", steps=2, seed=7, base_url=server + "/v1", workdir=tmp_path, keep_step_logs=True)
    assert doc["cells"][0]["cell_id"] != doc["cells"][1]["cell_id"]
    logs = [[json.loads(ln) for ln in (tmp_path / f"cell-{i}.steps.jsonl").read_text().splitlines()] for i in range(2)]
    assert logs[0][0]["observation"]["text"] != logs[1][0]["observation"]["text"]
    assert (tmp_path / "cell-0.db").exists() and (tmp_path / "cell-1.db").exists()


def test_deterministic_stream_without_scorer(server):
    doc = run(cells=1, stream="deterministic", steps=2, base_url=server + "/v1")
    assert doc["cells"][0]["surprise"]["scored_steps"] == 0
    assert "score" in doc["cells"][0]["latency_ms"]


def test_jsonl_stream_ends_the_cell(server, tmp_path):
    path = tmp_path / "s.jsonl"
    write_stream(path, deterministic_stream(2))
    doc = run(cells=1, stream=str(path), steps=50, base_url=server + "/v1")
    assert doc["cells"][0]["steps"] == 2


def test_unreachable_server_is_counted_not_fatal():
    doc = run(cells=1, stream="deterministic", steps=2, base_url="http://127.0.0.1:1/v1")
    c = doc["cells"][0]
    assert c["steps"] == 0 and c["step_errors"] == 2
    assert doc["summary"]["step_errors"] == 2


def test_bad_stream_rejected():
    with pytest.raises(ValueError):
        run(cells=1, stream="nope")
    with pytest.raises(ValueError):
        run(cells=0)


def test_percentile_and_summary():
    assert bench.percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert bench.percentile([5.0], 99) == 5.0
    s = bench.latency_summary({"x": [1.0, 2.0, 3.0]})["x"]
    assert s["count"] == 3 and s["mean"] == 2.0 and s["p50"] == 2.0 and math.isclose(s["p90"], 2.8)


def test_cli_writes_json(server, tmp_path, capsys, monkeypatch):
    out = tmp_path / "r.json"
    monkeypatch.setattr(
        sys, "argv", ["bench", "-n", "2", "--stream", "deterministic", "--steps", "2", "--base-url", server + "/v1", "-o", str(out)]
    )
    bench.main()
    assert json.loads(out.read_text())["config"]["cells"] == 2
