"""The shared environment interface.

Every environment exposes `H_true`: the entropy, in bits, of the observation it
just produced, conditional on the world state and the cell's action before the
random draws that shaped it. Excess bits (S - H_true) is the headline learning
metric, so environments with no known entropy report `None` rather than 0.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from amoeba import Observation


class EnvObservation(Observation):
    """An `Observation` plus the true entropy (bits) of the draw that produced it.

    Subclasses `Observation`, so it can be passed straight to `Agent.step`.
    `h_true` is None when the environment cannot say (e.g. the line world).
    """

    h_true: float | None = None


@runtime_checkable
class Environment(Protocol):
    """What the harness needs from any environment."""

    @property
    def alive(self) -> bool: ...

    def observe(self, last_event: str = "") -> EnvObservation:
        """The current observation, carrying `h_true` for it."""
        ...

    def apply(self, action: str) -> str:
        """Advance by one action; returns a short event description."""
        ...
