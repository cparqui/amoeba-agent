import subprocess
import sys
from importlib import resources

import pytest

from amoeba.ports import (
    Body,
    BodySpec,
    Express,
    MotorCall,
    MotorError,
    Ports,
    Sense,
    Signature,
    Tick,
)


def petri_body() -> BodySpec:
    with resources.as_file(resources.files("amoeba_environments.petri") / "body.yaml") as path:
        return BodySpec.load(path)


def make_tick(**changes) -> Tick:
    fields = dict(
        video=bytes(2 * 3 * 3),
        audio=bytes(4 * 1 * 2),
        video_shape=(2, 3, 3),
        audio_shape=(4, 1),
        sample_rate=8,
        duration=0.5,
    )
    return Tick(**{**fields, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"video": bytes(17)},
        {"audio": bytes(4)},
        {"video_shape": (6, 3)},
        {"audio_shape": (0, 1), "audio": b""},
        {"sample_rate": 0},
        {"duration": 0},
    ],
)
def test_tick_rejects_inconsistent_fields(changes):
    make_tick()
    with pytest.raises(ValueError):
        make_tick(**changes)


def test_petri_body_file_declares_move_and_eat():
    body = petri_body()
    assert [s.name for s in body.motor] == ["move", "eat"]
    assert body.motor[0].params[0].values == ("up", "down", "left", "right")
    assert body.parse_call("(move left)") == MotorCall("move", ("left",))
    assert body.parse_call(" ( eat ) ") == MotorCall("eat")


@pytest.mark.parametrize(
    "call",
    [
        "(jump)",
        "(move)",
        "(move north)",
        "(move up up)",
        "(move (dir up))",
        "(eat red)",
        "eat",
        "(eat",
        "(eat))",
        "(eat) (eat)",
        "()",
        "",
    ],
)
def test_call_outside_signatures_raises(call):
    with pytest.raises(MotorError):
        petri_body().parse_call(call)


@pytest.mark.parametrize(
    "text",
    [
        "()",
        "((move))",
        "(move up)",
        "(move (dir))",
        "(move (dir (up)))",
        "(move (dir up up))",
        "(move (dir up) (dir down))",
        '(say "hi")',
    ],
)
def test_bad_signature_raises(text):
    with pytest.raises(MotorError):
        Signature.parse(text)


@pytest.mark.parametrize(
    "text",
    [
        "- (eat)\n",
        "name: x\n",
        "name: x\nmotor: []\n",
        "name: x\nmotor: (eat)\n",
        "name: x\nmotor: [1]\n",
        "name: x\nmotor: ['(eat)', '(eat)']\n",
        "name: x\nmotor: ['(eat)']\nextra: 1\n",
        "name: [\n",
    ],
)
def test_bad_body_file_raises(tmp_path, text):
    path = tmp_path / "body.yaml"
    path.write_text(text)
    with pytest.raises(MotorError):
        BodySpec.load(path)


class Camera:
    def sense(self) -> Tick:
        return make_tick()


class Screen:
    def express(self, tick: Tick) -> None:
        pass


class Legs:
    def act(self, call: str) -> str | None:
        return None


def test_port_set_with_and_without_body():
    without = Ports(sense=Camera(), express=Screen())
    assert without.body is None and without.drive is None and without.peer is None
    assert isinstance(without.sense, Sense) and isinstance(without.express, Express)
    assert isinstance(Ports(sense=Camera(), express=Screen(), body=Legs()).body, Body)


def test_ports_do_not_import_numpy_or_torch():
    code = "import sys, amoeba.ports; print(sorted({'numpy', 'torch'} & set(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
