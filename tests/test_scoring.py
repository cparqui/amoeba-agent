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
    Action,
    ActionSpec,
    Agent,
    Genome,
    LlamaScorer,
    Observation,
    Percept,
    ScoreError,
    ScoreResult,
    Store,
    StepLog,
    score_context,
)
from amoeba.cli import main
from amoeba.client import Client
from amoeba.server import create_app

from conftest import FakeLLM, default_outputs

LN2 = math.log(2)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\s*\S+|\s+", text)


BOS = 0


def fake_llama(*, routes=("/tokenize", "/completion"), per_token: float = -1.0, calls: list | None = None):
    """A llama.cpp stand-in: `/completion` reports only the token it generates, never the prompt's.

    Every token has logprob `per_token`. Token ids index `vocab`. `/v1/completions` is the
    echo format of other OpenAI-style servers.
    """
    vocab: list[bytes] = [b"<s>"]

    def encode(text: str) -> list[int]:
        ids = []
        for tok in tokenize(text):
            raw = tok.encode()
            # split non-ASCII tokens mid-character, as byte-level BPE does
            for piece in [raw] if raw.isascii() else [raw[:-1], raw[-1:]]:
                vocab.append(piece)
                ids.append(len(vocab) - 1)
        return ids

    def piece(token_id: int) -> str | list[int]:
        try:
            return vocab[token_id].decode()
        except UnicodeDecodeError:
            return list(vocab[token_id])

    cache: dict[str, list[int]] = {}  # same text, same ids

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        path = request.url.path
        if calls is not None:
            calls.append((path, body))
        if path not in routes:
            return httpx.Response(404, json={"error": "not found"})
        if path == "/tokenize":
            if body["content"] not in cache:
                cache[body["content"]] = encode(body["content"])
            ids = cache[body["content"]]
            ids = [BOS, *ids] if body["add_special"] else ids
            return httpx.Response(200, json={"tokens": [{"id": i, "piece": piece(i)} for i in ids]})
        if path == "/completion":
            forced = body["logit_bias"][0][0] if "logit_bias" in body else 1
            if isinstance(piece(forced), list):  # incomplete UTF-8 is held back
                return httpx.Response(200, json={"completion_probabilities": None})
            prob = {"id": forced, "token": "?", "logprob": per_token}
            if body["n_probs"] > 1:
                prob["top_logprobs"] = [{"id": i, "logprob": per_token} for i in range(len(vocab))]
            return httpx.Response(200, json={"completion_probabilities": [prob]})
        toks = tokenize(body["prompt"])
        lps = [None] + [per_token] * (len(toks) - 1)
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


def test_scorer_replays_each_target_token() -> None:
    calls: list = []
    scorer = LlamaScorer("http://llama", transport=fake_llama(calls=calls))
    assert run(scorer.score("Observation:\n", "a b")).tokens == 2
    replays = [body for path, body in calls if path == "/completion"]
    # ids before each target token (BOS first), with that token forced
    assert [len(b["prompt"]) for b in replays] == [2, 3]
    assert replays[0]["prompt"][0] == BOS
    assert replays[1]["prompt"][-1] == replays[0]["logit_bias"][0][0]


def test_scorer_covers_characters_split_across_tokens() -> None:
    scorer = LlamaScorer("http://llama", transport=fake_llama())
    result = run(scorer.score("W \u27c2\n", "\u6f22 \U0001f701 end"))
    assert result.tokens == 5  # two pieces for each non-ASCII word, one for "end"
    assert result.bits == pytest.approx(5 / LN2)


def test_scorer_rejects_prompt_only_reply() -> None:
    """A server that ignores the forced token must not have its own token's logprob counted."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            body = json.loads(request.content)
            ids = [{"id": 5, "piece": body["content"]}]
            return httpx.Response(200, json={"tokens": [{"id": 0, "piece": "<s>"}, *ids] if body["add_special"] else ids})
        return httpx.Response(200, json={"completion_probabilities": [{"id": 9, "logprob": -1.0}]})

    with pytest.raises(ScoreError, match="forced token"):
        run(LlamaScorer("http://llama", transport=httpx.MockTransport(handler)).score("", "t"))


def test_scorer_falls_back_to_v1_echo_and_remembers() -> None:
    calls: list = []
    scorer = LlamaScorer("http://llama", transport=fake_llama(routes=("/v1/completions",), calls=calls))
    assert run(scorer.score("Observation:\n", "a b")).tokens == 2
    run(scorer.score("Observation:\n", "a b"))
    assert [p for p, _ in calls] == ["/tokenize", "/v1/completions", "/v1/completions"]
    assert calls[1][1]["echo"] is True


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
    texts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            # id i * 100 + j: word j of the i-th prompt
            if body["content"] not in texts:
                texts.append(body["content"])
            base = texts.index(body["content"]) * 100
            toks = [{"id": base + j, "piece": t} for j, t in enumerate(tokenize(body["content"]))]
            return httpx.Response(200, json={"tokens": [{"id": -1, "piece": "<s>"}, *toks] if body["add_special"] else toks})
        token = body["logit_bias"][0][0]
        lp = -0.5 if "(none yet)" not in texts[token // 100] else -2.0
        return httpx.Response(200, json={"completion_probabilities": [{"id": token, "logprob": lp}]})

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


class RecordingScorer:
    """Records the (context, target) of every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def score(self, context: str, target: str) -> ScoreResult:
        self.calls.append((context, target))
        return ScoreResult(bits=1.0, tokens=1)


def recording_agent() -> tuple[Agent, RecordingScorer]:
    scorer = RecordingScorer()
    return Agent(Genome.load(), Store(":memory:"), llm=FakeLLM(default_outputs()), scorer=scorer), scorer


NO_HISTORY = "Previous observation:\n(none)\n\nAction:\n(none)\n\n"


def test_score_context_format() -> None:
    assert score_context("W", None) == NO_HISTORY + "World model:\nW\n\nObservation:\n"
    assert score_context("W", ("seen", Action(name="wait"))) == (
        "Previous observation:\nseen\n\nAction:\nwait\n\nWorld model:\nW\n\nObservation:\n"
    )
    with_args = score_context("W", ("seen", Action(name="say", args={"text": "héllo"})))
    assert 'Action:\nsay {"text": "héllo"}\n\n' in with_args


def test_first_step_scores_without_history() -> None:
    agent, scorer = recording_agent()
    run(agent.step(OBS))
    contexts = [c for c, _ in scorer.calls]
    assert contexts == [score_context("(none yet)", None)] * 2


def test_second_step_scores_with_previous_observation_and_action() -> None:
    agent, scorer = recording_agent()
    first = run(agent.step(OBS))
    scorer.calls.clear()
    run(agent.step(OBS.model_copy(update={"text": "You see a wall."})))
    (with_model, target), (without_model, base_target) = scorer.calls
    assert target == base_target == "You see a wall."
    assert without_model == score_context("(none yet)", (OBS.text, first.action))
    # S and S_base differ only in the World model block
    head, _, tail = without_model.partition("(none yet)")
    assert with_model.startswith(head) and with_model.endswith(tail) and with_model != without_model
    assert "food is_to_the_right_of self" in with_model[len(head) : -len(tail)]


def test_step_after_failed_step_scores_without_history() -> None:
    agent, scorer = recording_agent()
    run(agent.step(OBS))
    llm, agent.llm = agent.llm, FakeLLM({Percept: lambda _: (_ for _ in ()).throw(RuntimeError("boom"))})
    with pytest.raises(RuntimeError, match="boom"):
        run(agent.step(OBS))
    agent.llm = llm
    scorer.calls.clear()
    run(agent.step(OBS))
    assert all(c.startswith(NO_HISTORY) for c, _ in scorer.calls)
