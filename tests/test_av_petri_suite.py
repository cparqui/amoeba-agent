"""The AV Petri rollout generator and L0 suite."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pytest

from amoeba_environments.av_petri import suite
from amoeba_environments.av_petri.render import COLORS, VARIANTS, tone_of
from amoeba_environments.av_petri.rollouts import (
    FINAL_PAIRS,
    HELD_PAIRS,
    HIGH_ENERGY,
    TUNE_PAIRS,
    read_episodes,
)
from amoeba_environments.av_petri.world import RULE_FACTORS, AVPetri, AVPetriConfig


@pytest.fixture(scope="module")
def default_suite(tmp_path_factory):
    """The whole suite at its default size, generated once."""
    out = tmp_path_factory.mktemp("av_petri_l0")
    return out, suite.generate(out)


def _marks(out: Path) -> dict[tuple[str, int], dict]:
    rows = map(json.loads, (out / suite.HARNESS).read_text().splitlines())
    return {(r["stream"], r["seed"]): r for r in rows}


def _shown_pairs(episode) -> set[tuple[int, float]]:
    """Read back from a record's relation the (key, factor) pairs it shows."""
    _, key, gain = episode.relation.strip("()").split()
    factor = int(gain) / 8
    if key.startswith("tone-"):
        return {(int(key.removeprefix("tone-")), factor)}
    keys = {COLORS.index(key)}
    if episode.variant == "full":
        keys.add(tone_of(key, episode.tones))
    return {(k, factor) for k in keys}


def test_held_out_pairs():
    assert len(TUNE_PAIRS) == len(FINAL_PAIRS) == 3
    assert sorted(k for k, _ in HELD_PAIRS) == list(range(len(COLORS)))  # each key once
    held = Counter(f for _, f in HELD_PAIRS)
    assert all(len(COLORS) - held[f] >= 4 for f in RULE_FACTORS)


@pytest.mark.parametrize("variant", VARIANTS)
def test_no_training_episode_draws_a_held_out_pair(default_suite, variant):
    episodes = list(read_episodes(default_suite[0] / f"train-{variant}.jsonl"))
    assert [e.seed for e in episodes] == list(range(10_000, 11_000))
    for episode in episodes:
        assert episode.variant == variant
        assert not _shown_pairs(episode) & set(HELD_PAIRS)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize(
    "split, seeds, pairs", [("tune", range(5), TUNE_PAIRS), ("final", range(100, 105), FINAL_PAIRS)]
)
def test_evaluation_splits(default_suite, variant, split, seeds, pairs):
    episodes = list(read_episodes(default_suite[0] / f"{split}-{variant}.jsonl"))
    assert [e.seed for e in episodes] == list(seeds)
    drawn = set()
    for episode in episodes:
        assert len(episode) == suite.EVAL_STEPS + 1  # nobody died
        _, key, gain = episode.relation.strip("()").split()
        index = int(key.removeprefix("tone-")) if key.startswith("tone-") else COLORS.index(key)
        drawn.add((index, int(gain) / 8))
    assert drawn == set(pairs)


def test_records_replay_in_the_world_and_marks_are_the_rule_meals(default_suite):
    out, _ = default_suite
    marks = _marks(out)
    for episode in read_episodes(out / "tune-cross.jsonl"):
        _, key, gain = episode.relation.strip("()").split()
        color = COLORS[episode.tones.index(int(key.removeprefix("tone-")))]
        config = AVPetriConfig(
            rule_color=color, rule_factor=int(gain) / 8, tones=episode.tones, variant="cross", energy=32
        )
        env = AVPetri(config, episode.seed)
        governed = []
        for t in range(len(episode) - 1):
            assert env.sense() == episode.tick(t)
            assert env.text() == episode.text(t)
            assert env.h_true == pytest.approx(episode.h_true(t), abs=1e-8)
            before = episode.state(t)
            env.act(episode.action(t))
            if env.event == "eat":
                assert before.energy <= HIGH_ENERGY  # the cap never hides a meal
                if before.food_color == color:
                    assert env.state.energy - before.energy == int(gain)
                    governed.append(t)
        assert env.state == episode.state(len(episode) - 1)
        assert episode.action(len(episode) - 1) is None
        assert governed == marks["tune-cross", episode.seed]["rule_governed"]
        assert governed


@pytest.mark.parametrize("split", suite.SPLITS)
def test_rule_change_and_twin(default_suite, split):
    out, _ = default_suite
    marks = _marks(out)
    changed = read_episodes(out / f"change-{split}.jsonl")
    twins = read_episodes(out / f"twin-{split}.jsonl")
    for a, b in zip(changed, twins, strict=True):
        assert (a.seed, a.tones, a.relation) == (b.seed, b.tones, b.relation)  # the old rule
        assert len(a) == len(b) == suite.CHANGE_STEPS + 1
        mark = marks[f"change-{split}", a.seed]
        assert mark["flip_step"] == suite.FLIP_STEP
        assert "flip_step" not in marks[f"twin-{split}", a.seed]
        assert a.ticks[: suite.FLIP_STEP] == b.ticks[: suite.FLIP_STEP]
        after = [t for t in mark["rule_governed"] if t >= suite.FLIP_STEP]
        assert len(after) >= 3
        t = after[0]
        assert a.state(t + 1).energy - a.state(t).energy == round(8 * mark["flip_factor"])
        assert a.ticks != b.ticks


def test_calibration_streams(default_suite):
    out, _ = default_suite
    for episode in read_episodes(out / "deterministic.jsonl"):
        assert len({episode.tick(t) for t in range(len(episode))}) == 1
        assert {episode.h_true(t) for t in range(len(episode))} == {0.0}
    expected = pytest.approx(math.log2(49 * 49 * 6 * 65))
    for episode in read_episodes(out / "random.jsonl"):
        assert all(episode.h_true(t) == expected for t in range(len(episode)))
        assert len({episode.state(t) for t in range(len(episode))}) > 0.99 * len(episode)
    for episode in read_episodes(out / "null-replay.jsonl"):
        for t in range(len(episode)):
            if t % suite.REPLAY_TICKS == 0:
                assert episode.h_true(t) == expected
            else:
                assert episode.h_true(t) == 0.0
                assert episode.tick(t) == episode.tick(t - 1)
    for name in ("deterministic", "random", "null-replay"):
        for episode in read_episodes(out / f"{name}.jsonl"):
            assert episode.relation is None
            assert all(episode.action(t) is None for t in range(len(episode)))


def test_streams_carry_no_rule_flags(default_suite):
    out, manifest = default_suite
    for name in manifest["files"]:
        if name != suite.HARNESS:
            text = (out / name).read_text()
            assert "rule_governed" not in text and "flip" not in text


def test_text_renderings(default_suite):
    out, manifest = default_suite
    assert not any(n.startswith("train-") and n.endswith(".text.jsonl") for n in manifest["files"])
    rows = [json.loads(x) for x in (out / "tune-full.text.jsonl").read_text().splitlines()]
    episodes = list(read_episodes(out / "tune-full.jsonl"))
    assert [r["text"] for r in rows] == [e.text(t) for e in episodes for t in range(len(e))]


def test_regeneration_reproduces_the_committed_manifest(default_suite):
    out, manifest = default_suite
    assert manifest == json.loads(suite.MANIFEST.read_text())
    for name, entry in manifest["files"].items():
        data = (out / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        assert data.count(b"\n") == entry["lines"]
    assert set(manifest["per_step_budget"]) == {"active_parameters", "latency_ms", "memory_bytes_per_cell"}


def test_command_checks_the_manifest(tmp_path, capsys):
    assert suite.main(["--out", str(tmp_path / "a")]) == 0
    assert "matches" in capsys.readouterr().out
    assert suite.main(["--out", str(tmp_path / "b"), "--train-episodes", "2"]) == 0
    assert "not compared" in capsys.readouterr().out


def test_no_file_name_the_lab_sandbox_would_delete(default_suite):
    root = Path(__file__).resolve().parents[1]
    paths = [p for d in ("environments/src", "tests") for p in (root / d).rglob("*")]
    for path in [*paths, *default_suite[0].rglob("*")]:
        assert "holdout" not in path.name.lower() and "heldout" not in path.name.lower()
