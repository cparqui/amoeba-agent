#!/usr/bin/env python3
"""Experiment workflow: baseline/plan -> implement -> run -> score, one step at a time.

    python -m workflows.experiment run        # start or resume the series (default e0)
    python -m workflows.experiment status
    python -m workflows.experiment pause      # finish the current step, then stop cleanly
    python -m workflows.experiment stop       # finish the current step, then stop for good

A series (workflows/experiment/series/<name>/) holds one line of experiments: its goals.yaml,
prompts that override the generic ones, protected/ scorer and gold data, rounds/ and state.
Select it with --series. Logbook: docs/logbook/<name>.md. Experiment outputs: runs/.

Claude is only called for steps that need judgment; experiments run locally and use
none of your subscription. Every step is saved before the next begins, so `run` after
a pause, a crash or a reboot continues where it left off.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SERIES = HERE / "series" / "e0"  # set by configure()
STATE = PAUSE = STOP = LOGBOOK = SERIES  # set by configure()
RUNS = ROOT.parents[2] / "runs" if ".claude" in ROOT.parts else ROOT / "runs"
TOOLS = "Read,Grep,Glob,Edit,Write,Bash(python3 -I:*),Bash(uv run:*),Bash(git diff:*),Bash(git status:*),Bash(ls:*),Bash(cat:*),Bash(head:*),Bash(wc:*)"
NEXT = {"baseline": "plan", "plan": "implement", "implement": "run", "run": "plan"}


def configure(name: str) -> None:
    global SERIES, STATE, PAUSE, STOP, LOGBOOK
    SERIES = HERE / "series" / name
    if not (SERIES / "goals.yaml").exists():
        raise SystemExit(f"no such series: {SERIES} (needs a goals.yaml)")
    STATE, PAUSE, STOP = SERIES / "state.json", SERIES / "PAUSE", SERIES / "STOP"
    LOGBOOK = ROOT / "docs" / "logbook" / f"{name}.md"


def first_step() -> str:
    return "baseline" if (SERIES / "prompts" / "baseline.md").exists() else "plan"


class Halt(Exception):
    """Stop the loop cleanly; `reason` is shown in status and the logbook footer."""


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def goals() -> dict:
    return yaml.safe_load((SERIES / "goals.yaml").read_text())


def load() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"round": 0, "step": first_step(), "failures": 0, "usage": {}, "baseline_weekly": None,
            "shortfalls": [], "calls": [], "halted": None, "protected": {}}


def save(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=2) + "\n")


def protected_hashes() -> dict[str, str]:
    d = SERIES / "protected"
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()} if d.exists() else {}


# --- Claude calls and usage ---------------------------------------------------------------


def claude(st: dict, prompt: str, model: str, label: str) -> str:
    g = goals()
    cmd = ["claude", "-p", prompt, "--model", model, "--output-format", "stream-json", "--verbose",
           "--max-budget-usd", str(g["usage"]["call_guard_usd"]), "--permission-mode", "acceptEdits",
           "--allowedTools", TOOLS, "--add-dir", str(RUNS)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    text, cost, win = "", None, None
    for line in proc.stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "rate_limit_event":
            win = (ev.get("rate_limit_info") or {}).get("unifiedWindows")
        if ev.get("type") == "result":
            text, cost = ev.get("result") or "", ev.get("total_cost_usd")
            if ev.get("is_error"):
                raise RuntimeError(f"{label}: {text[:300]}")
    if win:
        record_usage(st, win)
    if cost is None:
        raise RuntimeError(f"{label}: no result from claude: {proc.stderr[-300:]}")
    st["calls"].append({"at": now(), "round": st["round"], "step": label, "model": model, "usd_est": cost,
                        "five_hour": st["usage"].get("five_hour"), "weekly": st["usage"].get("seven_day")})
    return text


def record_usage(st: dict, win: dict) -> None:
    st["usage"] = {k: v.get("utilization") for k, v in win.items()} | {
        "resets": {k: v.get("resetsAt") for k, v in win.items()}}
    if st["baseline_weekly"] is None and st["usage"].get("seven_day") is not None:
        st["baseline_weekly"] = st["usage"]["seven_day"]


def probe(st: dict) -> None:
    """One tiny call to learn current utilization."""
    claude(st, "Reply OK", "haiku", "probe")


def check_pause_or_stop(st: dict) -> None:
    if STOP.exists():
        raise Halt("STOP file present")
    if PAUSE.exists():
        raise Halt("paused (PAUSE file present; delete it and run again to resume)")


def check_budget(st: dict) -> None:
    """Block until there is room under the ceilings, or halt if there never will be."""
    u = goals()["usage"]
    while True:
        check_pause_or_stop(st)
        if not st["usage"]:
            probe(st)
        five, week = st["usage"].get("five_hour") or 0, st["usage"].get("seven_day") or 0
        base = st["baseline_weekly"] or 0
        if week >= u["weekly_ceiling"]:
            raise Halt(f"weekly usage {week:.0%} reached the ceiling {u['weekly_ceiling']:.0%}")
        if week - base >= u["weekly_share"]:
            raise Halt(f"loop has used {week - base:.0%} of the weekly limit (share {u['weekly_share']:.0%})")
        if five < u["five_hour_ceiling"]:
            return
        wait = max(60, (st["usage"]["resets"]["five_hour"] or 0) - time.time() + 60)
        print(f"5-hour usage {five:.0%} >= {u['five_hour_ceiling']:.0%}; sleeping {wait / 60:.0f} min", flush=True)
        end = time.time() + wait
        while time.time() < end:
            check_pause_or_stop(st)
            time.sleep(30)
        st["usage"] = {}  # re-probe after the window resets


# --- Steps --------------------------------------------------------------------------------


def prompt_for(name: str, st: dict) -> str:
    own = SERIES / "prompts" / f"{name}.md"
    text = (own if own.exists() else HERE / "prompts" / f"{name}.md").read_text()
    return text.format(round=st["round"], runs_dir=RUNS, round_dir=SERIES / "rounds" / f"{st['round']:02d}",
                       logbook=LOGBOOK, goals=SERIES / "goals.yaml")


def footer(st: dict, label: str) -> None:
    c = st["calls"][-1]
    with LOGBOOK.open("a") as fh:
        fh.write(f"\n<sub>workflow: {label} by {c['model']} at {c['at']}; usage after: 5h "
                 f"{(c['five_hour'] or 0):.0%}, week {(c['weekly'] or 0):.0%}</sub>\n")


def commit(msg: str) -> None:
    subprocess.run(["git", "add", "docs", "workflows", "experiments", "tests"], cwd=ROOT, check=False)
    subprocess.run(["git", "commit", "-q", "-m", f"workflow: {msg}"], cwd=ROOT, check=False)


def do_step(st: dict) -> None:
    g, step, rd = goals(), st["step"], SERIES / "rounds" / f"{st['round']:02d}"
    rd.mkdir(parents=True, exist_ok=True)
    if step == "baseline":
        claude(st, prompt_for("baseline", st), g["models"]["analyze"], step)
        footer(st, "baseline analysis")
        st["round"], st["step"], st["failures"] = 1, "plan", 0
        commit("first logbook entry (baseline analysis)")
        save(st)
        if not g["scorer"]["tune_cmd"]:
            raise Halt("Baseline analysed. Waiting for a human-approved scorer and gold data "
                       "(set scorer.tune_cmd in goals.yaml), then run again.")
        return
    elif step == "plan":
        if not g["scorer"]["tune_cmd"]:
            raise Halt("no scorer configured (scorer.tune_cmd in goals.yaml)")
        claude(st, prompt_for("plan", st), g["models"]["plan"], step)
        footer(st, f"analysis and proposal for round {st['round']}")
    elif step == "implement":
        claude(st, prompt_for("implement", st), g["models"]["implement"], step)
    elif step == "run":
        run_and_score(st, g, rd)
    st["step"], st["failures"] = NEXT[step], 0
    if step == "run":
        st["round"] += 1
    commit(f"round {st['round']} {step}")


def run_and_score(st: dict, g: dict, rd: Path) -> None:
    spec = json.loads((rd / "spec.json").read_text())
    for name, cmd in (("run", spec["run_cmd"]), ("score", g["scorer"]["tune_cmd"].format(round_dir=rd).split())):
        with (rd / f"{name}.log").open("w") as log:
            if subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                              timeout=spec.get("timeout_s", 7200)).returncode:
                raise RuntimeError(f"{name} failed; see {rd / (name + '.log')}")
    metrics = json.loads((rd / "metrics.json").read_text())
    short = sum(max(0.0, t["min"] - metrics.get(k, 0.0)) for k, t in g["thresholds"].items())
    st["shortfalls"].append(round(short, 4))
    if short == 0:
        hold = g["scorer"]["holdout_cmd"]
        if hold and subprocess.run(hold.format(round_dir=rd).split(), cwd=ROOT).returncode == 0:
            save(st)
            raise Halt("SUCCESS: all thresholds met on the tuning split and the held-out split")
    p, s = g["plateau"], st["shortfalls"]
    if len(s) > p["rounds"] and min(s[-p["rounds"]:]) > min(s[:-p["rounds"]]) - p["min_gain"]:
        raise Halt(f"plateau: no gain of {p['min_gain']} over the last {p['rounds']} rounds")
    if st["round"] >= g["max_rounds"]:
        raise Halt(f"reached max_rounds ({g['max_rounds']})")


def run_loop() -> None:
    st = load()
    st["halted"] = None
    if st["protected"] and st["protected"] != protected_hashes():
        raise SystemExit("protected/ changed since the workflow started; refusing to continue")
    st["protected"] = protected_hashes()
    try:
        while True:
            check_budget(st)
            print(f"[{now()}] round {st['round']} step {st['step']}", flush=True)
            try:
                do_step(st)
            except Halt:
                raise
            except Exception as exc:  # noqa: BLE001
                st["failures"] += 1
                print(f"step failed ({st['failures']}): {exc}", flush=True)
                if st["failures"] >= goals()["max_consecutive_failures"]:
                    raise Halt(f"{st['failures']} failures in a row: {exc}") from exc
            save(st)
    except Halt as h:
        st["halted"] = {"reason": str(h), "at": now()}
        save(st)
        print(f"halted: {h}", flush=True)


def status() -> None:
    st = load()
    u = st["usage"]
    print(f"round {st['round']}, next step: {st['step']}, failures: {st['failures']}")
    print(f"usage: 5h {(u.get('five_hour') or 0):.0%}, week {(u.get('seven_day') or 0):.0%} "
          f"(week at start {(st['baseline_weekly'] or 0):.0%})")
    print(f"shortfall by round: {st['shortfalls']}")
    print(f"PAUSE: {PAUSE.exists()}  STOP: {STOP.exists()}  halted: {st['halted']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status", "pause", "stop", "resume"])
    ap.add_argument("--series", default="e0", help="series directory under workflows/experiment/series/")
    args = ap.parse_args()
    cmd = args.cmd
    configure(args.series)
    if cmd == "pause":
        PAUSE.touch()
    elif cmd == "stop":
        STOP.touch()
    elif cmd == "status":
        status()
    else:
        PAUSE.unlink(missing_ok=True)
        run_loop()


if __name__ == "__main__":
    sys.exit(main())
