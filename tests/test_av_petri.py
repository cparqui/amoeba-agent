import itertools

import pytest
from amoeba_environments import Environment
from amoeba_environments.av_petri import (
    COLORS,
    MAX_ENERGY,
    RULE_FACTORS,
    VARIANTS,
    AVPetri,
    AVPetriConfig,
    State,
    draw_episode,
    render_text,
    render_tick,
)
from amoeba_environments.av_petri.render import EVENTS
from amoeba_environments.petri import PetriWorld

from amoeba.ports import Body, MotorError, Sense

TONES = (3, 0, 5, 1, 4, 2)
ACTIONS = ["move_left", "move_up", "eat", "move_right", "move_down", "eat", "move_left"] * 2
CELLS = list(itertools.product(range(7), range(7)))
# PetriWorld(seed=3) over ACTIONS[:8], recorded before AV Petri was added.
GOLDEN = [
    (2, 3, (2, 1), "green", 19),
    (2, 2, (2, 1), "green", 18),
    (2, 2, (2, 1), "green", 17),
    (3, 2, (2, 1), "green", 16),
    (3, 3, (2, 1), "green", 15),
    (3, 3, (2, 1), "green", 14),
    (2, 3, (2, 1), "green", 13),
    (1, 3, (2, 1), "green", 12),
]


def payload(state: State, variant: str, event: str = "step") -> bytes:
    tick = render_tick(state, event, TONES, variant)
    return tick.video + tick.audio


def greedy(world: PetriWorld) -> str:
    (fx, fy), x, y = world.food, world.x, world.y
    if x != fx:
        return "move_right" if fx > x else "move_left"
    if y != fy:
        return "move_down" if fy > y else "move_up"
    return "eat"


def test_tick_shape_and_protocols() -> None:
    env = AVPetri(seed=1)
    assert isinstance(env, Sense) and isinstance(env, Body) and isinstance(env, Environment)
    tick = env.sense()
    assert tick.video_shape == (64, 64, 3) and len(tick.video) == 64 * 64 * 3
    assert tick.audio_shape == (8000, 1) and len(tick.audio) == 16000
    assert (tick.sample_rate, tick.duration) == (16000, 0.5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_same_seed_and_config_give_identical_bytes(variant: str) -> None:
    def play() -> list:
        env = AVPetri(draw_episode(7, variant), seed=7)
        ticks = [env.sense()]
        for action in ACTIONS:
            env.apply(action)
            ticks.append(env.sense())
        return ticks

    assert play() == play()


@pytest.mark.parametrize("variant", VARIANTS)
def test_distinct_positions_render_distinctly(variant: str) -> None:
    ticks = {payload(State(a, f, "red", 20), variant) for a in CELLS for f in CELLS}
    assert len(ticks) == len(CELLS) ** 2


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("agent", [(0, 0), (3, 3)])  # apart from the food, and on it
def test_distinct_keys_energies_and_events_render_distinctly(variant: str, agent) -> None:
    ticks = {
        payload(State(agent, (3, 3), color, energy), variant)
        for color in COLORS
        for energy in range(MAX_ENERGY + 1)
    }
    assert len(ticks) == len(COLORS) * (MAX_ENERGY + 1)
    for energy in (1, 40):
        sounds = {payload(State(agent, (3, 3), "red", energy), variant, e) for e in EVENTS}
        assert len(sounds) == len(EVENTS)


def test_variants_expose_what_the_table_says() -> None:
    def tick(variant: str, color: str = "red", energy: int = 40):
        return render_tick(State((0, 0), (3, 3), color, energy), "start", TONES, variant)

    colors = {v: tick(v, "red").video != tick(v, "green").video for v in VARIANTS}
    assert colors == {"full": True, "sight": True, "sound": False, "cross": False}
    tones = {v: tick(v, "red").audio != tick(v, "green").audio for v in VARIANTS}
    assert tones == {"full": True, "sight": False, "sound": True, "cross": True}
    bar = {v: tick(v, energy=40).video != tick(v, energy=41).video for v in VARIANTS}
    assert bar == {"full": True, "sight": True, "sound": False, "cross": True}
    hum = {v: tick(v, energy=40).audio != tick(v, energy=41).audio for v in VARIANTS}
    assert hum == {"full": False, "sight": False, "sound": True, "cross": False}
    low = {v: tick(v, energy=3).audio != tick(v, energy=4).audio for v in VARIANTS}
    assert low == {"full": True, "sight": False, "sound": True, "cross": False}


@pytest.mark.parametrize("variant", VARIANTS)
def test_text_holds_only_what_the_variant_exposes(variant: str) -> None:
    text = render_text(State((0, 0), (3, 3), "red", 20), "eat", TONES, variant)
    assert ("red" in text) == VARIANTS[variant].colored
    assert ("tone-3" in text) == (variant != "sight")
    env = AVPetri(AVPetriConfig(variant=variant), seed=2)
    env.world.food = (env.world.x, env.world.y)
    assert env.apply("eat") == "You ate the food."
    assert env.observe("You ate the red food.").text == env.text()


@pytest.mark.parametrize("seed", range(5))
def test_dynamics_and_h_true_match_the_petri_world(seed: int) -> None:
    config = draw_episode(seed, slip=0.3)
    env, plain = AVPetri(config, seed), PetriWorld(config.petri(), seed)
    assert env.h_true == plain.h_true
    for _ in range(60):
        if not env.alive or plain.energy >= MAX_ENERGY:
            break
        action = greedy(plain)
        env.apply(action)
        plain.apply(action)
        assert env.h_true == plain.h_true
        assert (env.state.agent, env.state.food, env.state.food_color) == ((plain.x, plain.y), plain.food, plain.food_color)
        assert env.state.energy == min(plain.energy, MAX_ENERGY)


def test_energy_is_capped() -> None:
    env = AVPetri(AVPetriConfig(energy=MAX_ENERGY, rule_factor=2.0), seed=0)
    env.world.food, env.world.food_color = (env.world.x, env.world.y), "red"
    env.apply("eat")
    assert env.state.energy == MAX_ENERGY


def test_existing_petri_sequence_is_unchanged() -> None:
    world, seen = PetriWorld(seed=3), []
    for action in ACTIONS[:8]:
        world.apply(action)
        seen.append((world.x, world.y, world.food, world.food_color, world.energy))
    assert seen == GOLDEN


def test_body_calls_and_bump() -> None:
    env = AVPetri(AVPetriConfig(slip=0.0), seed=0)
    assert [env.act("(move left)") for _ in range(4)] == [None, None, None, "bump"]
    assert env.state.agent == (0, 3) and env.state.energy == 16
    assert env.act("(eat)") is None
    with pytest.raises(MotorError):
        env.act("(move north)")
    with pytest.raises(ValueError):
        env.apply("jump")
    env.world.energy = 0
    with pytest.raises(RuntimeError):
        env.act("(eat)")


@pytest.mark.parametrize("variant", VARIANTS)
def test_true_relation_names_the_exposed_key(variant: str) -> None:
    env = AVPetri(AVPetriConfig(variant=variant, rule_color="blue", rule_factor=1.5, tones=TONES))
    key = "blue" if VARIANTS[variant].colored else "tone-5"
    assert env.true_relation == f"(gives_energy_when_eaten {key} 12)"


def test_true_relation_follows_a_rule_flip() -> None:
    env = AVPetri(AVPetriConfig(flip_step=1, flip_factor=2.0))
    assert env.true_relation == "(gives_energy_when_eaten red 4)"
    env.apply("eat")
    assert env.true_relation == "(gives_energy_when_eaten red 16)"


@pytest.mark.parametrize("variant", ["full", "cross"])
def test_draw_episode(variant: str) -> None:
    assert draw_episode(5, variant) == draw_episode(5, variant)
    drawn = [draw_episode(s, variant) for s in range(200)]
    assert {c.rule_factor for c in drawn} == set(RULE_FACTORS)
    assert {c.rule_color for c in drawn} == set(COLORS)
    assert len({c.tones for c in drawn}) > 100
    for seed in range(20):
        config = draw_episode(seed, variant, pairs=[(2, 0.25)])
        key = config.tones[COLORS.index(config.rule_color)] if variant == "cross" else COLORS.index(config.rule_color)
        assert (key, config.rule_factor) == (2, 0.25)
