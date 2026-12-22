"""Petri world: grid, energy, move, eat, and one hidden rule.

One food item sits on the grid at a time, with a colour. Moving costs 1 energy
and may slip (the move fails with probability `slip`). Eating on the food gives
`gain` energy and respawns the food at a random free cell with a random colour.

Hidden rule (never stated to the cell): food of colour `rule_color` yields
`gain * rule_factor` energy instead of `gain`. The rule lives in `PetriConfig`
so Phase 1 variants (more rules) can extend it.

Optional mid-stream rule flip (off by default): set both `flip_step` and
`flip_factor` and every action from world step `flip_step` on uses
`flip_factor` in place of `rule_factor`. World steps count `apply` calls from 0.
The step and the flip are never written into observations. `reset()` returns the
world to its seeded initial state, and with it the original rule.

H_true per observation is the entropy (bits) of the random draws made while
producing it, given the prior state and the action (expectation over draws,
not the realised surprisal):
  - a move: binary_entropy(slip)
  - eating on the food: log2(other cells) + entropy of the colour distribution
  - anything else: 0
The first observation carries the entropy of the initial food draw. The
observation reveals the food's position and colour in full, so H_true is the
entropy of the observation, not merely of the hidden state.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from amoeba import ActionSpec, Agent, StepResult

from amoeba_environments.base import EnvObservation

AFFORDANCES = [
    ActionSpec(name="move_up", description="move one cell up (costs 1 energy)"),
    ActionSpec(name="move_down", description="move one cell down (costs 1 energy)"),
    ActionSpec(name="move_left", description="move one cell left (costs 1 energy)"),
    ActionSpec(name="move_right", description="move one cell right (costs 1 energy)"),
    ActionSpec(name="eat", description="eat the food at your position"),
]
_MOVES = {"move_up": (0, -1), "move_down": (0, 1), "move_left": (-1, 0), "move_right": (1, 0)}


def binary_entropy(p: float) -> float:
    """Entropy in bits of a Bernoulli(p) draw."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


@dataclass
class PetriConfig:
    width: int = 7
    height: int = 7
    energy: int = 20
    gain: int = 8
    slip: float = 0.1
    colors: dict[str, float] = field(default_factory=lambda: {"red": 0.5, "green": 0.5})
    rule_color: str = "red"
    rule_factor: float = 0.5
    flip_step: int | None = None
    flip_factor: float | None = None

    def __post_init__(self) -> None:
        if self.width * self.height < 2:
            raise ValueError("grid needs at least 2 cells")
        if not math.isclose(sum(self.colors.values()), 1.0, abs_tol=1e-9):
            raise ValueError("colour probabilities must sum to 1")
        if self.rule_color not in self.colors:
            raise ValueError(f"rule_color {self.rule_color!r} not in colors")
        if (self.flip_step is None) != (self.flip_factor is None):
            raise ValueError("flip_step and flip_factor must be set together")
        if self.flip_step is not None and self.flip_step < 0:
            raise ValueError("flip_step must be >= 0")

    @property
    def color_entropy(self) -> float:
        return -sum(p * math.log2(p) for p in self.colors.values() if p > 0)

    @property
    def spawn_entropy(self) -> float:
        """Bits for one food (re)spawn: uniform over the other cells, then colour."""
        return math.log2(self.width * self.height - 1) + self.color_entropy


class PetriWorld:
    """Seeded and fully deterministic given (config, seed, action sequence)."""

    def __init__(self, config: PetriConfig | None = None, seed: int = 0) -> None:
        self.config = config or PetriConfig()
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        """Restore the seeded initial state, including the original rule."""
        self.rng = random.Random(self.seed)
        self.steps = 0  # number of actions applied so far
        c = self.config
        self.x, self.y = c.width // 2, c.height // 2
        self.energy = c.energy
        self.food = (0, 0)
        self.food_color = ""
        self._spawn()
        self.h_true: float = c.spawn_entropy  # entropy of the initial draw

    @property
    def rule_factor(self) -> float:
        """Factor in force for the next action."""
        c = self.config
        if c.flip_step is not None and self.steps >= c.flip_step:
            return c.flip_factor
        return c.rule_factor

    @property
    def alive(self) -> bool:
        return self.energy > 0

    def _spawn(self) -> None:
        c = self.config
        cells = [(i, j) for i in range(c.width) for j in range(c.height) if (i, j) != (self.x, self.y)]
        self.food = self.rng.choice(cells)
        self.food_color = self.rng.choices(list(c.colors), weights=list(c.colors.values()))[0]

    def observe(self, last_event: str = "") -> EnvObservation:
        c = self.config
        text = (
            f"{last_event} You are at ({self.x}, {self.y}) on a {c.width}x{c.height} grid. "
            f"A {self.food_color} food is at ({self.food[0]}, {self.food[1]}). Energy: {self.energy}."
        )
        return EnvObservation(text=text.strip(), affordances=AFFORDANCES, h_true=self.h_true)

    def apply(self, action: str) -> str:
        c = self.config
        rule_factor = self.rule_factor
        self.steps += 1
        if action in _MOVES:
            self.energy -= 1
            self.h_true = binary_entropy(c.slip)
            if self.rng.random() < c.slip:
                return "You slipped and did not move."
            dx, dy = _MOVES[action]
            nx, ny = self.x + dx, self.y + dy
            if 0 <= nx < c.width and 0 <= ny < c.height:
                self.x, self.y = nx, ny
                return f"You moved {action.removeprefix('move_')}."
            return "You bumped into the edge."
        if action == "eat":
            if (self.x, self.y) == self.food:
                factor = rule_factor if self.food_color == c.rule_color else 1.0
                self.energy += round(c.gain * factor)
                eaten = self.food_color
                self._spawn()
                self.h_true = c.spawn_entropy
                return f"You ate the {eaten} food."
            self.energy -= 1
            self.h_true = 0.0
            return "There was nothing to eat."
        self.energy -= 1
        self.h_true = 0.0
        return "Nothing happened."


async def run(agent: Agent, world: PetriWorld, steps: int) -> list[tuple[StepResult, float | None]]:
    """Embody `agent` in `world`; returns each step result with that observation's H_true."""
    out: list[tuple[StepResult, float | None]] = []
    event = ""
    for _ in range(steps):
        if not world.alive:
            break
        obs = world.observe(event)
        result = await agent.step(obs)
        event = world.apply(result.action.name)
        out.append((result, obs.h_true))
    return out
