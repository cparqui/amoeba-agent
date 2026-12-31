"""AV Petri rendering: one petri state and event as a video frame, audio and text.

Everything here is a pure function of (state, event, tone mapping, variant). The
audio is synthesised in integer arithmetic from one sine table, so equal inputs
give equal bytes.

Frame (64x64 RGB): the 7x7 grid in 56x56 pixels (8 per cell, x offset 4), the
food filling its cell, the cell's own 4x4 white mark drawn over it, and an
energy bar below, one pixel per unit of energy.

Audio (0.5 s, 16 kHz mono): the event's sound in the first 100 ms, the food's
tone, and a low hum that grows louder as energy falls.

Variants, by what identifies the food (the key) and where energy shows:

    variant  key            energy          food   tones       hum
    full     colour, tone   bar (and hum)   colour per colour  when low
    sight    colour         bar             colour one common  off
    sound    tone           hum             grey   per colour  always (bar blank)
    cross    tone           bar             grey   per colour  off
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from amoeba.ports import Tick

SAMPLE_RATE = 16_000
DURATION = 0.5
SAMPLES = 8_000
FRAME = 64
GRID = 7
CELL = 8
MAX_ENERGY = 64  # one bar pixel per unit
LOW_ENERGY = 10  # `full` hums below this

COLORS = ("red", "green", "blue", "yellow", "magenta", "cyan")
_RGB = {
    "red": (220, 40, 40),
    "green": (40, 200, 60),
    "blue": (50, 80, 230),
    "yellow": (230, 220, 50),
    "magenta": (210, 50, 210),
    "cyan": (40, 210, 220),
}
_GREY = (128, 128, 128)
_SELF = (255, 255, 255)
_BAR = (255, 160, 0)

TONE_HZ = (600, 800, 1000, 1250, 1600, 2000)
COMMON_TONE_HZ = 1100
HUM_HZ = 80
_TONE_AMP = 6_000
_HUM_STEP = 100  # hum amplitude per unit of energy missing from MAX_ENERGY + 1
_EVENT_AMP = 10_000
_EVENT_SAMPLES = 1_600

EVENTS = {
    "start": "",
    "step": "You moved.",
    "slip": "You slipped and did not move.",
    "bump": "You bumped into the edge.",
    "eat": "You ate the food.",
    "empty": "There was nothing to eat.",
}
# Each event's sound is a sequence of frequencies, played in equal slices.
_EVENT_HZ = {"step": (300,), "slip": (3400, 2600), "bump": (150,), "eat": (2500, 4000), "empty": (5000,)}


@dataclass(frozen=True)
class Variant:
    name: str
    colored: bool  # food drawn in its colour, else grey
    tone_per_color: bool  # else one common tone
    bar: bool  # energy bar drawn
    hum: str  # "low", "always" or "off"

    @property
    def tone_keyed(self) -> bool:
        """The food is identified by its tone alone."""
        return not self.colored


VARIANTS = {
    v.name: v
    for v in (
        Variant("full", colored=True, tone_per_color=True, bar=True, hum="low"),
        Variant("sight", colored=True, tone_per_color=False, bar=True, hum="off"),
        Variant("sound", colored=False, tone_per_color=True, bar=False, hum="always"),
        Variant("cross", colored=False, tone_per_color=True, bar=True, hum="off"),
    )
}


@dataclass(frozen=True)
class State:
    """What a tick shows of the world."""

    agent: tuple[int, int]
    food: tuple[int, int]
    food_color: str
    energy: int

    def __post_init__(self) -> None:
        if not all(0 <= n < GRID for n in (*self.agent, *self.food)):
            raise ValueError(f"positions must be on the {GRID}x{GRID} grid")
        if self.food_color not in COLORS:
            raise ValueError(f"unknown colour {self.food_color!r}")
        if not 0 <= self.energy <= MAX_ENERGY:
            raise ValueError(f"energy must be in 0..{MAX_ENERGY}, got {self.energy}")


def tone_of(color: str, tones: Sequence[int]) -> int:
    """Tone index of a colour; `tones` holds one tone index per entry of COLORS."""
    return tones[COLORS.index(color)]


def render_video(state: State, variant: str) -> bytes:
    v = VARIANTS[variant]
    frame = np.zeros((FRAME, FRAME, 3), dtype=np.uint8)
    left = (FRAME - GRID * CELL) // 2
    fx, fy = left + state.food[0] * CELL, state.food[1] * CELL
    frame[fy : fy + CELL, fx : fx + CELL] = _RGB[state.food_color] if v.colored else _GREY
    ax, ay = left + state.agent[0] * CELL, state.agent[1] * CELL
    frame[ay + 2 : ay + CELL - 2, ax + 2 : ax + CELL - 2] = _SELF
    if v.bar:
        frame[GRID * CELL + 2 : FRAME - 1, : state.energy] = _BAR
    return frame.tobytes()


_SINE = np.array(
    [round(32767 * math.sin(2 * math.pi * i / SAMPLE_RATE)) for i in range(SAMPLE_RATE)], dtype=np.int64
)


def _wave(hz: int, amplitude: int, samples: int) -> np.ndarray:
    return _SINE[(hz * np.arange(samples)) % SAMPLE_RATE] * amplitude // 32767


def render_audio(state: State, event: str, tones: Sequence[int], variant: str) -> bytes:
    v = VARIANTS[variant]
    if event not in EVENTS:
        raise ValueError(f"unknown event {event!r}")
    hz = TONE_HZ[tone_of(state.food_color, tones)] if v.tone_per_color else COMMON_TONE_HZ
    audio = _wave(hz, _TONE_AMP, SAMPLES)
    if v.hum == "always" or (v.hum == "low" and state.energy < LOW_ENERGY):
        audio += _wave(HUM_HZ, _HUM_STEP * (MAX_ENERGY + 1 - state.energy), SAMPLES)
    if event in _EVENT_HZ:
        parts = _EVENT_HZ[event]
        length = _EVENT_SAMPLES // len(parts)
        decay = np.arange(length, 0, -1)
        for i, part in enumerate(parts):
            audio[i * length : (i + 1) * length] += _wave(part, _EVENT_AMP, length) * decay // length
    return audio.astype("<i2").tobytes()


def render_tick(state: State, event: str, tones: Sequence[int], variant: str) -> Tick:
    return Tick(
        video=render_video(state, variant),
        audio=render_audio(state, event, tones, variant),
        video_shape=(FRAME, FRAME, 3),
        audio_shape=(SAMPLES, 1),
        sample_rate=SAMPLE_RATE,
        duration=DURATION,
    )


def render_text(state: State, event: str, tones: Sequence[int], variant: str) -> str:
    """The tick in words, holding what the variant exposes and no more."""
    v = VARIANTS[variant]
    parts = [
        EVENTS[event],
        f"You are at ({state.agent[0]}, {state.agent[1]}) on a {GRID}x{GRID} grid.",
        f"A {state.food_color if v.colored else 'grey'} food is at ({state.food[0]}, {state.food[1]}).",
    ]
    if v.tone_per_color:
        parts.append(f"You hear tone-{tone_of(state.food_color, tones)}.")
    parts.append(f"Energy: {state.energy}.")
    return " ".join(p for p in parts if p)
