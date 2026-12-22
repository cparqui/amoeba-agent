import math
from collections import Counter

import pytest
from amoeba_environments import Environment, NullEnv, deterministic_stream, random_stream, read_stream, write_stream
from amoeba_environments.line import LineWorld
from amoeba_environments.petri import PetriConfig, PetriWorld, binary_entropy


def _play(seed: int, actions: list[str]) -> list[tuple[str, float | None]]:
    w = PetriWorld(seed=seed)
    out, ev = [], ""
    for a in actions:
        if not w.alive:
            break
        o = w.observe(ev)
        out.append((o.text, o.h_true))
        ev = w.apply(a)
    return out


ACTIONS = ["move_left", "move_up", "eat", "move_right", "move_down", "eat"] * 3


def test_petri_deterministic_by_seed() -> None:
    assert _play(3, ACTIONS) == _play(3, ACTIONS)
    assert _play(3, ACTIONS) != _play(4, ACTIONS)


def test_petri_h_true_per_observation() -> None:
    cfg = PetriConfig()
    w = PetriWorld(cfg, seed=1)
    assert w.observe().h_true == pytest.approx(math.log2(48) + 1.0)
    w.apply("move_left")
    assert w.observe().h_true == pytest.approx(binary_entropy(0.1))
    w.apply("eat")  # nothing here
    assert w.observe().h_true == 0.0
    w.food = (w.x, w.y)
    w.apply("eat")
    assert w.observe().h_true == pytest.approx(cfg.spawn_entropy)


def test_petri_hidden_rule() -> None:
    cfg = PetriConfig(slip=0.0)
    for color, expected in (("red", 4), ("green", 8)):
        w = PetriWorld(cfg, seed=0)
        w.food, w.food_color = (w.x, w.y), color
        before = w.energy
        assert color in w.apply("eat")
        assert w.energy - before == expected


def test_petri_energy_and_death() -> None:
    w = PetriWorld(PetriConfig(energy=2, slip=0.0), seed=0)
    w.apply("move_left"); w.apply("move_left")
    assert not w.alive


def test_petri_config_validation() -> None:
    with pytest.raises(ValueError):
        PetriConfig(colors={"red": 0.3, "green": 0.3})
    with pytest.raises(ValueError):
        PetriConfig(rule_color="blue")


def test_deterministic_stream() -> None:
    obs = list(deterministic_stream(50))
    assert len(obs) == 50 and {o.text for o in obs} == {obs[0].text}
    assert all(o.h_true == 0.0 for o in obs)


def test_random_stream_seeded_and_analytic_h_true() -> None:
    a = [o.text for o in random_stream(20, seed=5)]
    assert a == [o.text for o in random_stream(20, seed=5)]
    assert a != [o.text for o in random_stream(20, seed=6)]
    assert all(o.h_true == pytest.approx(8 * 4.0) for o in random_stream(3, vocab=16, tokens=8))


def test_random_stream_empirical_entropy_matches_h_true() -> None:
    vocab, tokens, n = 16, 4, 20000
    obs = list(random_stream(n, seed=2, vocab=vocab, tokens=tokens))
    counts = Counter(t for o in obs for t in o.text.split())
    total = sum(counts.values())
    per_symbol = -sum(c / total * math.log2(c / total) for c in counts.values())
    assert per_symbol * tokens == pytest.approx(obs[0].h_true, abs=0.02 * obs[0].h_true)


def test_null_env_replays_jsonl(tmp_path) -> None:
    path = tmp_path / "s.jsonl"
    assert write_stream(path, random_stream(5, seed=1)) == 5
    env = NullEnv.from_jsonl(path)
    expected = read_stream(path)
    seen = []
    while env.alive:
        seen.append(env.observe())
        env.apply("wait")
    assert [o.text for o in seen] == [o.text for o in expected]
    assert all(o.h_true == expected[0].h_true for o in seen)
    with pytest.raises(StopIteration):
        env.observe()


def test_null_env_null_h_true_roundtrip(tmp_path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text('{"text": "hi", "h_true": null}\n')
    assert NullEnv.from_jsonl(path).observe().h_true is None


def test_line_conforms_with_h_true_none() -> None:
    w = LineWorld(seed=0)
    assert isinstance(w, Environment) and isinstance(PetriWorld(), Environment)
    assert isinstance(NullEnv(deterministic_stream(1)), Environment)
    assert w.observe().h_true is None


def _eat_red(w: PetriWorld) -> int:
    """Put red food under the cell, eat it, and return the energy gained."""
    w.food, w.food_color = (w.x, w.y), "red"
    before = w.energy
    w.apply("eat")
    return w.energy - before


FLIP = PetriConfig(rule_factor=0.5, flip_step=1000, flip_factor=2.0)


def test_petri_rule_flips_at_step_and_reset_restores_it() -> None:
    w = PetriWorld(FLIP, seed=0)
    gains = [_eat_red(w) for _ in range(2000)]  # world steps 0..1999
    assert gains == [4] * 1000 + [16] * 1000
    w.reset()
    assert w.rule_factor == 0.5
    assert _eat_red(w) == 4
    assert FLIP.rule_factor == 0.5


def test_petri_flip_is_reproducible_and_reset_replays() -> None:
    cfg = PetriConfig(energy=100, flip_step=5, flip_factor=2.0)

    def play(w: PetriWorld) -> list[tuple[str, float | None]]:
        out = []
        for a in ACTIONS:
            ev = w.apply(a)
            o = w.observe(ev)
            out.append((o.text, o.h_true))
        return out

    w = PetriWorld(cfg, seed=3)
    first = play(w)
    assert first == play(PetriWorld(cfg, seed=3))
    w.reset()
    assert play(w) == first


def test_petri_flip_step_not_observable() -> None:
    plain = PetriWorld(seed=3)
    flipping = PetriWorld(PetriConfig(flip_step=2, flip_factor=2.0), seed=3)
    for _ in range(5):  # no food eaten, so only the hidden rule differs
        assert plain.observe() == flipping.observe()
        plain.apply("nothing")
        flipping.apply("nothing")


@pytest.mark.parametrize("kwargs", [{"flip_step": 5}, {"flip_factor": 2.0}, {"flip_step": -1, "flip_factor": 2.0}])
def test_petri_flip_config_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        PetriConfig(**kwargs)
