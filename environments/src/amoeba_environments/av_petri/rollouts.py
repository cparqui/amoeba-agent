"""Seeded AV Petri rollouts, kept as compact state records and rendered at load time.

Held-out rule instances: six (key index, factor) pairs, fixed here before any
pretraining. A key index names a colour or, in tone-keyed variants, a tone.
Three are for tuning and three for the final split; training draws none of them.
In `full`, where the food is known by colour and tone at once, a training
episode's rule is held out under neither reading.

One episode is one JSON line:

    {"seed": 0, "variant": "full", "tones": [...], "relation": "(...)", "ticks": [...]}

and each tick is `[agent_x, agent_y, food_x, food_y, colour index, energy,
event, action, h_true]`. `event` led to the tick, `action` is the motor call
taken at it (null at the last tick, and throughout calibration streams) and
`h_true` is the entropy in bits of the draws that produced it. Transition t is
tick t's action leading to tick t + 1. Records hold no rule flags:
`rule_governed` is returned beside them, for the harness alone.

Policy: 25% random actions, otherwise walk to the food and eat. Two bands keep
the energy bar informative and the cell alive: above `HIGH_ENERGY` it only
wanders, so no meal is cut off by the energy cap, and below `LOW_ENERGY` it
heads for the food without random actions.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from amoeba.ports import Tick

from amoeba_environments.av_petri.render import (
    COLORS,
    MAX_ENERGY,
    VARIANTS,
    State,
    render_text,
    render_tick,
    tone_of,
)
from amoeba_environments.av_petri.world import RULE_FACTORS, AVPetri, AVPetriConfig, draw_episode

Pair = tuple[int, float]

TUNE_PAIRS: tuple[Pair, ...] = ((0, 0.25), (2, 1.5), (4, 0.5))
FINAL_PAIRS: tuple[Pair, ...] = ((1, 2.0), (3, 0.5), (5, 1.5))
HELD_PAIRS = TUNE_PAIRS + FINAL_PAIRS
TRAIN_PAIRS: tuple[Pair, ...] = tuple(
    (k, f) for k in range(len(COLORS)) for f in RULE_FACTORS if (k, f) not in HELD_PAIRS
)

# Chance that new food has the rule's colour. Uniform by default: a higher weight
# would tie the colour of new food to the rule, so that a rule relation could
# lower surprise without saying anything about energy.
RULE_WEIGHT = 1 / len(COLORS)
RANDOM_ACTION = 0.25
LOW_ENERGY = 32  # keeps a cell alive for 600 steps under the leanest rule
HIGH_ENERGY = MAX_ENERGY - 16  # the largest gain is 16

MOVES = ("(move up)", "(move down)", "(move left)", "(move right)")
ACTIONS = (*MOVES, "(eat)")


def pairs_of(config: AVPetriConfig) -> set[Pair]:
    """The (key index, factor) pairs under which an episode shows its rule."""
    v = VARIANTS[config.variant]
    keys = set()
    if v.colored:
        keys.add(COLORS.index(config.rule_color))
    if v.tone_per_color and (v.tone_keyed or config.variant == "full"):
        keys.add(tone_of(config.rule_color, config.tones))
    return {(k, config.rule_factor) for k in keys}


def _weighted(config: AVPetriConfig, rule_weight: float) -> AVPetriConfig:
    other = (1 - rule_weight) / (len(COLORS) - 1)
    weights = tuple(rule_weight if c == config.rule_color else other for c in COLORS)
    return replace(config, color_weights=weights)


def train_config(seed: int, variant: str, rule_weight: float = RULE_WEIGHT) -> AVPetriConfig:
    """A training episode's rule, mapping and starting energy (8 to 48)."""
    energy = random.Random(f"av-petri-energy:{seed}").randint(8, HIGH_ENERGY)
    attempt = 0
    while True:
        config = draw_episode(seed + attempt * 1_000_000_000, variant, TRAIN_PAIRS, energy=energy)
        if pairs_of(config).isdisjoint(HELD_PAIRS):
            return _weighted(config, rule_weight)
        attempt += 1


def split_config(
    seed: int, variant: str, pairs: tuple[Pair, ...], rule_weight: float = RULE_WEIGHT
) -> AVPetriConfig:
    """An evaluation episode: seeds take the split's pairs in turn."""
    config = draw_episode(seed, variant, [pairs[seed % len(pairs)]], energy=32)
    return _weighted(config, rule_weight)


def policy(env: AVPetri, rng: random.Random) -> str:
    state = env.state
    if state.energy > HIGH_ENERGY:
        return rng.choice(MOVES)
    if state.energy >= LOW_ENERGY and rng.random() < RANDOM_ACTION:
        return rng.choice(ACTIONS)
    (x, y), (fx, fy) = state.agent, state.food
    if fx != x:
        return MOVES[3] if fx > x else MOVES[2]
    if fy != y:
        return MOVES[1] if fy > y else MOVES[0]
    return "(eat)"


def tick_record(state: State, event: str, action: str | None, h_true: float) -> list:
    color = COLORS.index(state.food_color)
    # Rounded so that the files do not depend on the last digit of the platform's log2.
    return [*state.agent, *state.food, color, state.energy, event, action, round(h_true, 9)]


def rollout(config: AVPetriConfig, seed: int, steps: int) -> tuple[dict, list[int]]:
    """One episode of up to `steps` transitions (fewer if the cell dies).

    Returns the record and the harness's `rule_governed` transitions: those
    that ate food of the rule's colour.
    """
    env = AVPetri(config, seed)
    rng = random.Random(f"av-petri-policy:{seed}")
    relation = env.true_relation  # the rule as it starts; a flip does not change the record
    ticks, governed = [], []
    for t in range(steps):
        if not env.alive:
            break
        action = policy(env, rng)
        state, event, h_true = env.state, env.event, env.h_true
        ticks.append(tick_record(state, event, action, h_true))
        env.act(action)
        if env.event == "eat" and state.food_color == config.rule_color:
            governed.append(t)
    ticks.append(tick_record(env.state, env.event, None, env.h_true))
    record = {
        "seed": seed,
        "variant": config.variant,
        "tones": list(config.tones),
        "relation": relation,
        "ticks": ticks,
    }
    return record, governed


@dataclass(frozen=True)
class Episode:
    """A loaded record; ticks are rendered on demand."""

    seed: int
    variant: str
    tones: tuple[int, ...]
    relation: str | None
    ticks: tuple[tuple, ...]

    @classmethod
    def from_record(cls, record: dict) -> Episode:
        return cls(
            record["seed"],
            record["variant"],
            tuple(record["tones"]),
            record["relation"],
            tuple(tuple(t) for t in record["ticks"]),
        )

    def __len__(self) -> int:
        return len(self.ticks)

    def state(self, t: int) -> State:
        ax, ay, fx, fy, color, energy = self.ticks[t][:6]
        return State((ax, ay), (fx, fy), COLORS[color], energy)

    def action(self, t: int) -> str | None:
        return self.ticks[t][7]

    def h_true(self, t: int) -> float:
        return self.ticks[t][8]

    def tick(self, t: int) -> Tick:
        return render_tick(self.state(t), self.ticks[t][6], self.tones, self.variant)

    def text(self, t: int) -> str:
        return render_text(self.state(t), self.ticks[t][6], self.tones, self.variant)


def read_episodes(path: str | Path) -> Iterator[Episode]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield Episode.from_record(json.loads(line))
