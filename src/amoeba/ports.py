"""A cell's ports and its body file.

A cell is a set of ports (docs/latent-pmda.md, "Cell interface: ports"). Sense
and Express are always there; Body, Drive and Peer depend on where the cell is
placed. This module holds the interfaces only, plus the body file that declares
what motor calls a body accepts.

A body file is YAML:

    name: petri
    motor:
      - (move (dir up down left right))
      - (eat)

Each signature is an s-expression: a call name followed by parameters, each a
parameter name and the values it may take. A call gives one value per parameter,
in order: `(move up)`, `(eat)`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import yaml

# --------------------------------------------------------------------------- #
# Ticks
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Tick:
    """One unit of a cell's time: a video frame and the audio that goes with it.

    `video` is uint8 pixels in row-major order with shape `video_shape`
    (height, width, channels). `audio` is signed 16-bit little-endian PCM with
    shape `audio_shape` (samples, channels). `duration` is in seconds.
    """

    video: bytes
    audio: bytes
    video_shape: tuple[int, int, int]
    audio_shape: tuple[int, int]
    sample_rate: int
    duration: float

    def __post_init__(self) -> None:
        for name, data, shape, ndim, width in (
            ("video", self.video, self.video_shape, 3, 1),
            ("audio", self.audio, self.audio_shape, 2, 2),
        ):
            if len(shape) != ndim or any(n <= 0 for n in shape):
                raise ValueError(f"{name}_shape must be {ndim} positive sizes, got {shape}")
            expected = math.prod(shape) * width
            if len(data) != expected:
                raise ValueError(f"{name} has {len(data)} bytes, shape {shape} needs {expected}")
        if self.sample_rate <= 0 or self.duration <= 0:
            raise ValueError("sample_rate and duration must be positive")


# --------------------------------------------------------------------------- #
# Ports
# --------------------------------------------------------------------------- #


@runtime_checkable
class Sense(Protocol):
    """In: camera and microphone, chunked into ticks."""

    def sense(self) -> Tick:
        """The current tick."""
        ...


@runtime_checkable
class Express(Protocol):
    """Out: rendered video and audio, one tick at a time."""

    def express(self, tick: Tick) -> None: ...


@runtime_checkable
class Body(Protocol):
    """Out and in: motor calls out; touch and proprioception in."""

    def act(self, call: str) -> str | None:
        """Carry out a motor call such as `(move up)`; returns what was felt
        (such as a bump), or None. A call outside the body's signatures raises
        `MotorError`."""
        ...


@runtime_checkable
class Drive(Protocol):
    """In: goal exemplars and limits from the genome, the swarm or a user.
    Interface only; nothing implements it yet."""

    def goals(self) -> Sequence[Tick]: ...


@runtime_checkable
class Peer(Protocol):
    """Out and in: messages to and from other cells in a colony.
    Interface only; nothing implements it yet."""

    def send(self, message: bytes) -> None: ...

    def receive(self) -> Sequence[bytes]: ...


@dataclass(frozen=True)
class Ports:
    """The set of ports a cell is built from."""

    sense: Sense
    express: Express
    body: Body | None = None
    drive: Drive | None = None
    peer: Peer | None = None


# --------------------------------------------------------------------------- #
# Body file
# --------------------------------------------------------------------------- #

_TOKEN = re.compile(r"[()]|[^\s()]+")
_ATOM = re.compile(r"[A-Za-z0-9_.+-]+")


class MotorError(ValueError):
    """A malformed signature or body file, or a call outside the signatures."""


def _parse(text: str) -> list:
    """Parse exactly one parenthesised s-expression into nested lists of atoms."""
    stack: list[list] = [[]]
    for token in _TOKEN.findall(text):
        if token == "(":
            stack.append([])
        elif token == ")":
            if len(stack) == 1:
                raise MotorError(f"unbalanced parentheses in {text!r}")
            done = stack.pop()
            stack[-1].append(done)
        elif _ATOM.fullmatch(token):
            stack[-1].append(token)
        else:
            raise MotorError(f"bad symbol {token!r} in {text!r}")
    if len(stack) != 1 or len(stack[0]) != 1 or not isinstance(stack[0][0], list):
        raise MotorError(f"expected one s-expression, got {text!r}")
    return stack[0][0]


@dataclass(frozen=True)
class Param:
    name: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class Signature:
    name: str
    params: tuple[Param, ...] = ()

    @classmethod
    def parse(cls, text: str) -> Signature:
        expr = _parse(text)
        if not expr or not isinstance(expr[0], str):
            raise MotorError(f"signature needs a call name: {text!r}")
        params = []
        for item in expr[1:]:
            if not (isinstance(item, list) and len(item) >= 2 and all(isinstance(a, str) for a in item)):
                raise MotorError(f"each parameter must be (name value ...): {text!r}")
            name, *values = item
            if len(set(values)) != len(values):
                raise MotorError(f"repeated value for {name!r}: {text!r}")
            params.append(Param(name, tuple(values)))
        if len({p.name for p in params}) != len(params):
            raise MotorError(f"repeated parameter name: {text!r}")
        return cls(expr[0], tuple(params))


@dataclass(frozen=True)
class MotorCall:
    name: str
    args: tuple[str, ...] = ()


@dataclass(frozen=True)
class BodySpec:
    """The motor signatures a body declares."""

    name: str
    motor: tuple[Signature, ...]

    def __post_init__(self) -> None:
        if not self.motor:
            raise MotorError("a body needs at least one motor signature")
        if len({s.name for s in self.motor}) != len(self.motor):
            raise MotorError("repeated motor signature name")

    @classmethod
    def load(cls, path: str | Path) -> BodySpec:
        try:
            data = yaml.safe_load(Path(path).read_text())
        except yaml.YAMLError as exc:
            raise MotorError(f"{path}: not valid YAML: {exc}") from exc
        if not (
            isinstance(data, dict)
            and set(data) == {"name", "motor"}
            and isinstance(data["name"], str)
            and isinstance(data["motor"], list)
            and all(isinstance(s, str) for s in data["motor"])
        ):
            raise MotorError(f"{path}: expected `name` (string) and `motor` (list of s-expressions)")
        return cls(data["name"], tuple(Signature.parse(s) for s in data["motor"]))

    def parse_call(self, text: str) -> MotorCall:
        """Parse a motor call and check it against the signatures."""
        expr = _parse(text)
        if not expr or not all(isinstance(a, str) for a in expr):
            raise MotorError(f"a call is (name value ...): {text!r}")
        name, *args = expr
        signature = next((s for s in self.motor if s.name == name), None)
        if signature is None:
            raise MotorError(f"body {self.name!r} has no motor call {name!r}")
        if len(args) != len(signature.params):
            raise MotorError(f"{name!r} takes {len(signature.params)} argument(s): {text!r}")
        for param, value in zip(signature.params, args):
            if value not in param.values:
                raise MotorError(f"{value!r} is not a value of {param.name!r} in {name!r}")
        return MotorCall(name, tuple(args))
