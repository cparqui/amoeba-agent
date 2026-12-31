"""AV Petri: the petri world seen and heard.

`AVPetri` wraps a `PetriWorld` with six food colours and leaves its dynamics
alone, apart from capping energy at `MAX_ENERGY` so the frame and sound still
determine the state. `h_true` is therefore the petri world's own.

It is a `Sense` (ticks) and a `Body` (motor calls, the petri body file), and
also an `Environment` over the text rendering of the same ticks.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources

from amoeba.ports import BodySpec, Tick

from amoeba_environments.av_petri.render import (
    COLORS,
    EVENTS,
    MAX_ENERGY,
    VARIANTS,
    State,
    render_text,
    render_tick,
    tone_of,
)
from amoeba_environments.base import EnvObservation
from amoeba_environments.petri.world import AFFORDANCES, PetriConfig, PetriWorld

RULE_FACTORS = (0.25, 0.5, 1.5, 2.0)
_ACTIONS = tuple(a.name for a in AFFORDANCES)
# How the petri world's event messages begin.
_EVENT_PREFIXES = {
    "You moved": "step",
    "You slipped": "slip",
    "You bumped": "bump",
    "You ate": "eat",
    "There was nothing": "empty",
}


@dataclass(frozen=True)
class AVPetriConfig:
    """One episode: the hidden rule, the colour-to-tone mapping and the variant."""

    rule_color: str = "red"
    rule_factor: float = 0.5
    tones: tuple[int, ...] = (0, 1, 2, 3, 4, 5)  # tone index of each entry of COLORS
    variant: str = "full"
    color_weights: tuple[float, ...] = (1 / 6,) * 6
    energy: int = 20
    gain: int = 8
    slip: float = 0.1
    flip_step: int | None = None
    flip_factor: float | None = None

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}")
        if sorted(self.tones) != list(range(len(COLORS))):
            raise ValueError(f"tones must be a permutation of 0..{len(COLORS) - 1}")
        if len(self.color_weights) != len(COLORS):
            raise ValueError(f"color_weights needs {len(COLORS)} values")
        if not 0 <= self.energy <= MAX_ENERGY:
            raise ValueError(f"energy must be in 0..{MAX_ENERGY}")
        self.petri()  # the petri world's own checks

    def petri(self) -> PetriConfig:
        return PetriConfig(
            energy=self.energy,
            gain=self.gain,
            slip=self.slip,
            colors=dict(zip(COLORS, self.color_weights)),
            rule_color=self.rule_color,
            rule_factor=self.rule_factor,
            flip_step=self.flip_step,
            flip_factor=self.flip_factor,
        )


def draw_episode(
    seed: int,
    variant: str = "full",
    pairs: Sequence[tuple[int, float]] | None = None,
    **settings,
) -> AVPetriConfig:
    """Draw an episode's rule and tone mapping from `seed`.

    `pairs` limits the rule to these (key index, factor) pairs; all are allowed
    by default. A key index names a colour (its place in COLORS) or, in
    tone-keyed variants, a tone. `settings` passes on other config fields.
    """
    rng = random.Random(f"av-petri-episode:{seed}")
    tones = list(range(len(COLORS)))
    rng.shuffle(tones)
    if pairs is None:
        pairs = [(k, f) for k in range(len(COLORS)) for f in RULE_FACTORS]
    key, factor = rng.choice(list(pairs))
    color = COLORS[tones.index(key)] if VARIANTS[variant].tone_keyed else COLORS[key]
    return AVPetriConfig(
        rule_color=color, rule_factor=factor, tones=tuple(tones), variant=variant, **settings
    )


class AVPetri:
    """Seeded and fully deterministic given (config, seed, action sequence)."""

    def __init__(self, config: AVPetriConfig | None = None, seed: int = 0) -> None:
        self.config = config or AVPetriConfig()
        self.world = PetriWorld(self.config.petri(), seed)
        with resources.as_file(resources.files("amoeba_environments.petri") / "body.yaml") as path:
            self.body = BodySpec.load(path)
        self.event = "start"

    def reset(self) -> None:
        self.world.reset()
        self.event = "start"

    @property
    def alive(self) -> bool:
        return self.world.alive

    @property
    def h_true(self) -> float:
        return self.world.h_true

    @property
    def state(self) -> State:
        w = self.world
        return State((w.x, w.y), w.food, w.food_color, w.energy)

    @property
    def true_relation(self) -> str:
        """The rule in force for the next action, with the key as the variant exposes it."""
        c = self.config
        key = c.rule_color
        if VARIANTS[c.variant].tone_keyed:
            key = f"tone-{tone_of(c.rule_color, c.tones)}"
        return f"(gives_energy_when_eaten {key} {round(c.gain * self.world.rule_factor)})"

    def sense(self) -> Tick:
        return render_tick(self.state, self.event, self.config.tones, self.config.variant)

    def act(self, call: str) -> str | None:
        """Carry out `(move <dir>)` or `(eat)`; returns "bump" on a bump, else None."""
        motor = self.body.parse_call(call)
        self.apply("_".join((motor.name, *motor.args)))
        return "bump" if self.event == "bump" else None

    def apply(self, action: str) -> str:
        """Advance by one petri action; returns the event in words."""
        if action not in _ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        if not self.alive:
            raise RuntimeError("the cell has no energy left; reset the world")
        message = self.world.apply(action)
        self.world.energy = min(self.world.energy, MAX_ENERGY)
        self.event = next(e for prefix, e in _EVENT_PREFIXES.items() if message.startswith(prefix))
        return EVENTS[self.event]

    def text(self) -> str:
        return render_text(self.state, self.event, self.config.tones, self.config.variant)

    def observe(self, last_event: str = "") -> EnvObservation:
        """The current tick in words. `last_event` is ignored: the tick carries its
        own event, and a caller's text could say more than the variant exposes."""
        return EnvObservation(text=self.text(), affordances=AFFORDANCES, h_true=self.h_true)
