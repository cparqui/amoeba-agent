"""Scorer, surprise wiring and step log, against a fake llama.cpp server (no model needed)."""

from __future__ import annotations

import asyncio
import json
import math
import re

import httpx
import pytest
from fastapi.testclient import TestClient
from click.testing import CliRunner

from amoeba.agent import (
    STEP_LOG_SCHEMA_VERSION,
    ActionSpec,
    Agent,
    Genome,
    LlamaScorer,
    Observation,
    ScoreError,
    Store,
    StepLog,
)
from amoeba.cli import main
from amoeba.client import Client
from amoeba.server import create_app

from conftest import FakeLLM, default_outputs

LN2 = math.log(2)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\s*\S+|\s+", text)


def fake_llama(*, routes=("/completion", "/v1/completions"), per_token: float = -1.0, calls: list | None = None):
    """A llama.cpp stand-in: every token has logprob `per_token`, the first has none (no BOS)."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if calls is not None:
            calls.append((request.url.path, body))
        if request.url.path not in routes:
            return httpx.Response(404, json={"error": "not found"})
        toks = tokenize(body["prompt"])
        lps = [None] + [per_token] * (len(toks) - 1)
        if request.url.path == "/completion":
            return httpx.Response(200, json={"prompt_probabilities": [{"token": t, "logprob": lp} for t, lp in zip(toks, lps)]})
        return httpx.Response(200, json={"choices": [{"logprobs": {"tokens": toks, "token_logprobs": lps}}]})

    return httpx.MockTransport(handler)


def run(coro):
    return asyncio.run(coro)


def test_scorer_masks_template_tokens() -> None:
    scorer = LlamaScorer("http://llama", transport=fake_llama())
    context = "World model:\n(none yet)\n\nObservation:\n"
    result = run(scorer.score(context, "food is near"))
    assert result.tokens == 3  # only the observation's words, not the scaffold
    assert result.bits == pytest.approx(3 / LN2)
    # a longer context adds template tokens but no bits
    longer = run(scorer.score(context + "x y z\n", "food is near"))
    assert longer.bits == pytest.approx(result.bits)


def test_scorer_falls_back_to_v1_echo_and_remembers() -> None:
    calls: list = []
    scorer = LlamaScorer("http://llama", transport=fake_llama(routes=("/v1/completions",), calls=calls))
    assert run(scorer.score("Observation:\n", "a b")).tokens == 2
    run(scorer.score("Observation:\n", "a b"))
    assert [p for p, _ in calls] == ["/completion", "/v1/completions", "/v1/completions"]
    assert calls[1][1]["echo"] is True and calls[0][1]["n_predict"] == 0


def test_scorer_errors() -> None:
    with pytest.raises(ScoreError):
        run(LlamaScorer("http://llama", transport=fake_llama(routes=())).score("c\n", "t"))
    down = httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("down")))
    with pytest.raises(ScoreError):
        run(LlamaScorer("http://llama", transport=down).score("c\n", "t"))


def make_agent(transport, tmp_path=None, **kw) -> Agent:
    return Agent(
        Genome.load(),
        Store(":memory:"),
        llm=FakeLLM(default_outputs()),
        scorer=LlamaScorer("http://llama", transport=transport),
        cell_id="t",
        **kw,
    )


OBS = Observation(text="You smell food to your right.", affordances=[ActionSpec(name="move_right")])


def test_step_fills_surprise_report() -> None:
    agent = make_agent(fake_llama())
    result = run(agent.step(OBS.model_copy(update={"h_true": 2.0})))
    s = result.surprise
    assert s is not None and s.content_tokens == 6
    assert s.bits_with_model == pytest.approx(6 / LN2)
    assert s.bits_without_model == pytest.approx(6 / LN2)  # fake LM ignores context
    assert s.model_value == pytest.approx(0.0)
    assert s.excess == pytest.approx(6 / LN2 - 2.0)
    assert "score" in result.timings_ms


def test_model_value_uses_world_model_context() -> None:
    """With a LM that finds the observation cheaper when relations are present, the model has value."""

    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["prompt"]
        lp = -0.5 if "(none yet)" not in prompt else -2.0
        toks = tokenize(prompt)
        return httpx.Response(200, json={"prompt_probabilities": [{"token": t, "logprob": lp} for t in toks]})

    agent = make_agent(httpx.MockTransport(handler))
    run(agent.step(OBS))  # step 1: model is empty before the update
    result = run(agent.step(OBS))  # step 2: relations exist
    s = result.surprise
    assert s.bits_with_model < s.bits_without_model and s.model_value > 0 and s.excess is None


def test_no_scorer_or_dead_scorer_leaves_surprise_none() -> None:
    agent = Agent(Genome.load(), Store(":memory:"), llm=FakeLLM(default_outputs()))
    assert run(agent.step(OBS)).surprise is None
    assert run(make_agent(fake_llama(routes=())).step(OBS)).surprise is None


def test_step_log_schema(tmp_path) -> None:
    path = tmp_path / "logs" / "steps.jsonl"
    agent = make_agent(fake_llama(), step_log=StepLog(path))
    run(agent.step(OBS))
    run(agent.step(OBS))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2]
    r = rows[0]
    assert r["schema_version"] == STEP_LOG_SCHEMA_VERSION and r["cell_id"] == "t"
    assert set(r) == {
        "schema_version", "ts", "cell_id", "step", "observation", "percept", "ops", "ops_applied",
        "surprise", "action", "action_fallback", "timings_ms", "usage", "context",
    }  # fmt: skip
    assert r["observation"]["text"] == OBS.text and r["percept"]["facts"] == ["food is to the right"]
    assert [o["op"] for o in r["ops"]] == ["ASSERT", "ASSERT"] and r["ops_applied"] == 2
    assert r["surprise"]["bits_with_model"] > 0
    assert {"perceive", "model", "decide", "act", "score", "total"} <= set(r["timings_ms"])
    assert r["usage"]["model"]["completion_tokens"] == 10 and r["context"]["relations_total"] == 2


def test_server_client_cli_roundtrip(tmp_path) -> None:
    log = tmp_path / "steps.jsonl"
    agent = make_agent(fake_llama(), step_log=StepLog(log))
    with TestClient(create_app(agent)) as http:
        client = Client(http=http)
        out = client.step(OBS.text, [{"name": "move_right"}], h_true=1.0)
        assert out["action"]["name"] == "move_right"
        assert out["surprise"]["excess"] == pytest.approx(6 / LN2 - 1.0)
        assert client.state()["step"] == 1
        # the CLI's step command goes through the same Client; route it at the test app
        import amoeba.client as client_mod

        orig = client_mod.Client.__init__
        client_mod.Client.__init__ = lambda self, base_url="", http_=None: orig(self, http=http)  # type: ignore[assignment]
        try:
            res = CliRunner().invoke(main, ["step", "food ahead", "-a", "move_right:go", "--h-true", "0.5"])
        finally:
            client_mod.Client.__init__ = orig  # type: ignore[assignment]
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["step"] == 2
    assert len(log.read_text().splitlines()) == 2


def test_genome_loads_default() -> None:
    g = Genome.load()
    assert g.name == "default" and "default" in g.programs
    assert set(g.programs["default"].prompts) == {"perceive", "model", "decide", "act"}
