"""Tests for the experiment workflow driver's scoring and stop logic."""

import json
from pathlib import Path

import pytest

from workflows.experiment import driver

THRESHOLDS = {"precision": {"min": 0.8}, "recall": {"min": 0.8}}


def goals(holdout_cmd="hold"):
    return {"thresholds": THRESHOLDS, "holdout_margin": 0.05, "plateau": {"rounds": 3, "min_gain": 0.02},
            "max_rounds": 10, "scorer": {"tune_cmd": "tune {round_dir}", "holdout_cmd": holdout_cmd}}


@pytest.fixture
def fake(monkeypatch):
    """Replace subprocess.run: 'tune' writes metrics.json, 'hold' writes metrics_holdout.json."""
    out = {"tune": {"precision": 0.9, "recall": 0.9}, "holdout": {"precision": 0.9, "recall": 0.9}}

    class Done:
        returncode = 0

    def run(cmd, **kw):
        rd = Path(kw["stdout"].name).parent
        if cmd[0] == "tune":
            (rd / "metrics.json").write_text(json.dumps(out["tune"]))
        elif cmd[0] == "hold":
            (rd / "metrics_holdout.json").write_text(json.dumps(out["holdout"]))
        return Done()

    monkeypatch.setattr(driver.subprocess, "run", run)
    monkeypatch.setattr(driver, "save", lambda st: None)
    return out


def state():
    return {"round": 1, "shortfalls": [], "calls": []}


def round_dir(tmp_path):
    (tmp_path / "spec.json").write_text(json.dumps({"run_cmd": ["noop"]}))
    return tmp_path


def test_success_needs_the_holdout_to_pass_too(tmp_path, fake):
    with pytest.raises(driver.Halt, match="SUCCESS"):
        driver.run_and_score(state(), goals(), round_dir(tmp_path))


def test_holdout_failure_does_not_stop_the_workflow(tmp_path, fake):
    fake["holdout"] = {"precision": 0.5, "recall": 0.9}
    st = state()
    driver.run_and_score(st, goals(), round_dir(tmp_path))  # no Halt
    assert st["last_holdout_miss"] == {"precision": 0.5}


def test_holdout_margin_is_allowed(tmp_path, fake):
    fake["holdout"] = {"precision": 0.76, "recall": 0.9}  # 0.04 under 0.8, inside the 0.05 margin
    with pytest.raises(driver.Halt, match="SUCCESS"):
        driver.run_and_score(state(), goals(), round_dir(tmp_path))


def test_tuning_shortfall_is_recorded_and_skips_holdout(tmp_path, fake):
    fake["tune"] = {"precision": 0.7, "recall": 0.9}
    st = state()
    driver.run_and_score(st, goals(), round_dir(tmp_path))
    assert st["shortfalls"] == [pytest.approx(0.1)]
    assert not (tmp_path / "metrics_holdout.json").exists()


def test_plateau_halts(tmp_path, fake):
    fake["tune"] = {"precision": 0.7, "recall": 0.7}
    st = {"round": 5, "shortfalls": [0.3, 0.2, 0.2, 0.2], "calls": []}
    with pytest.raises(driver.Halt, match="plateau"):
        driver.run_and_score(st, goals(), round_dir(tmp_path))
