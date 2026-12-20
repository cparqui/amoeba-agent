"""NullEnv and calibration streams.

NullEnv ignores the cell's actions and replays a fixed observation stream, each
record carrying its `H_true`. Streams are JSONL, one object per line:
`{"text": "...", "h_true": 0.0}` (`h_true` may be null).

Calibration streams:
  - deterministic: the same observation every step, H_true = 0.
  - random: each observation is `tokens` symbols drawn i.i.d. uniformly from an
    alphabet of `vocab` symbols, so H_true = tokens * log2(vocab) bits exactly.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable, Iterator
from pathlib import Path

from amoeba import ActionSpec

from amoeba_environments.base import EnvObservation

NULL_AFFORDANCES = [ActionSpec(name="wait", description="do nothing")]


def deterministic_stream(n: int, text: str = "Nothing changes. The world is still.") -> Iterator[EnvObservation]:
    for _ in range(n):
        yield EnvObservation(text=text, affordances=NULL_AFFORDANCES, h_true=0.0)


def random_stream(n: int, seed: int = 0, vocab: int = 16, tokens: int = 8) -> Iterator[EnvObservation]:
    if vocab < 2 or tokens < 1:
        raise ValueError("vocab must be >= 2 and tokens >= 1")
    rng = random.Random(seed)
    h = tokens * math.log2(vocab)
    for _ in range(n):
        text = " ".join(f"s{rng.randrange(vocab)}" for _ in range(tokens))
        yield EnvObservation(text=text, affordances=NULL_AFFORDANCES, h_true=h)


def write_stream(path: str | Path, stream: Iterable[EnvObservation]) -> int:
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for obs in stream:
            f.write(json.dumps({"text": obs.text, "h_true": obs.h_true}) + "\n")
            count += 1
    return count


def read_stream(path: str | Path) -> list[EnvObservation]:
    out: list[EnvObservation] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out.append(EnvObservation(text=rec["text"], affordances=NULL_AFFORDANCES, h_true=rec.get("h_true")))
    return out


class NullEnv:
    """Replays a fixed stream; actions have no effect. Dies when the stream ends."""

    def __init__(self, stream: Iterable[EnvObservation]) -> None:
        self._obs = list(stream)
        self._i = 0

    @classmethod
    def from_jsonl(cls, path: str | Path) -> NullEnv:
        return cls(read_stream(path))

    @property
    def alive(self) -> bool:
        return self._i < len(self._obs)

    def observe(self, last_event: str = "") -> EnvObservation:
        if not self.alive:
            raise StopIteration("stream exhausted")
        return self._obs[self._i]

    def apply(self, action: str) -> str:
        self._i += 1
        return ""
