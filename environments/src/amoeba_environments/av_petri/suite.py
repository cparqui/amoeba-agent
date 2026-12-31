"""The L0 suite: training rollouts, evaluation splits and calibration streams.

    uv run python -m amoeba_environments.av_petri.suite --out runs/av_petri_l0

writes the streams and checks them against the committed `manifest.json`
(`--write-manifest` replaces it after a deliberate change).

Streams, each a JSONL file of episode records (see `rollouts`):

  train-<variant>    seeds from 10000, training pairs only
  tune-<variant>     seeds 0-4, the three tuning pairs
  final-<variant>    seeds 100-104, the three final pairs
  change-<split>     `full` rollouts whose rule factor changes at step 300
  twin-<split>       the same seeds with the rule unchanged
  deterministic      one tick repeated: H_true = 0
  null-replay        fixed random ticks, each replayed for 20 ticks: H_true is
                     that of a random tick where a block starts, else 0
  random             states drawn independently and uniformly: known H_true

`<name>.text.jsonl` renders every stream but the training ones in words, one
tick per line. `harness/rule_governed.jsonl` marks the transitions the hidden
rule governs, and where it changed; it is for scoring only and must not reach
a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path

from amoeba_environments.av_petri.render import COLORS, GRID, MAX_ENERGY, VARIANTS, State
from amoeba_environments.av_petri.rollouts import (
    FINAL_PAIRS,
    HELD_PAIRS,
    RULE_WEIGHT,
    TUNE_PAIRS,
    Episode,
    rollout,
    split_config,
    tick_record,
    train_config,
)

MANIFEST = Path(__file__).with_name("manifest.json")
HARNESS = "harness/rule_governed.jsonl"

TRAIN_SEED = 10_000
TRAIN_EPISODES = 1_000  # per variant
TRAIN_STEPS = 64
SPLITS = {"tune": (range(0, 5), TUNE_PAIRS), "final": (range(100, 105), FINAL_PAIRS)}
EVAL_STEPS = 600  # 200 start-up steps and 400 that count
FLIP_STEP = 300
CHANGE_STEPS = 900  # long enough for several meals of the rule's colour after the flip
REPLAY_TICKS = 20

# Entropy of a uniformly drawn state: two positions, a colour and an energy.
RANDOM_H_TRUE = 2 * math.log2(GRID * GRID) + math.log2(len(COLORS)) + math.log2(MAX_ENERGY + 1)

# What the level records per step; evaluation fills these in for a candidate.
BUDGET_FIELDS = {"active_parameters": None, "latency_ms": None, "memory_bytes_per_cell": None}

Stream = Iterator[tuple[dict, dict | None]]  # (record, harness entry)


def _marks(name: str, record: dict, governed: list[int], **extra) -> dict:
    return {"stream": name, "seed": record["seed"], "rule_governed": governed, **extra}


def _train(variant: str, episodes: int, weight: float) -> Stream:
    for seed in range(TRAIN_SEED, TRAIN_SEED + episodes):
        record, governed = rollout(train_config(seed, variant, weight), seed, TRAIN_STEPS)
        yield record, _marks(f"train-{variant}", record, governed)


def _split(split: str, variant: str, weight: float) -> Stream:
    seeds, pairs = SPLITS[split]
    for seed in seeds:
        record, governed = rollout(split_config(seed, variant, pairs, weight), seed, EVAL_STEPS)
        yield record, _marks(f"{split}-{variant}", record, governed)


def _change(split: str, changed: bool, weight: float) -> Stream:
    seeds, pairs = SPLITS[split]
    name = f"{'change' if changed else 'twin'}-{split}"
    for seed in seeds:
        config = split_config(seed, "full", pairs, weight)
        extra = {}
        if changed:
            # To the far side of 1, so the change shows.
            factor = 2.0 if config.rule_factor < 1 else 0.25
            config = replace(config, flip_step=FLIP_STEP, flip_factor=factor)
            extra = {"flip_step": FLIP_STEP, "flip_factor": factor}
        record, governed = rollout(config, seed, CHANGE_STEPS)
        yield record, _marks(name, record, governed, **extra)


def _random_state(rng: random.Random) -> State:
    cell = lambda: (rng.randrange(GRID), rng.randrange(GRID))  # noqa: E731
    return State(cell(), cell(), rng.choice(COLORS), rng.randrange(MAX_ENERGY + 1))


def _calibration(kind: str) -> Stream:
    for seed in SPLITS["tune"][0]:
        rng = random.Random(f"av-petri-{kind}:{seed}")
        tones = list(range(len(COLORS)))
        rng.shuffle(tones)
        ticks = []
        for t in range(EVAL_STEPS + 1):
            if kind == "random" or t == 0 or (kind == "null-replay" and t % REPLAY_TICKS == 0):
                state = _random_state(rng)
                h_true = 0.0 if kind == "deterministic" else RANDOM_H_TRUE
            else:
                h_true = 0.0
            ticks.append(tick_record(state, "start", None, h_true))
        record = {"seed": seed, "variant": "full", "tones": tones, "relation": None, "ticks": ticks}
        yield record, None


def streams(
    train_episodes: int = TRAIN_EPISODES, rule_weight: float = RULE_WEIGHT
) -> dict[str, Stream]:
    """Every stream of the suite by name; each is generated only when read."""
    out: dict[str, Stream] = {}
    for variant in VARIANTS:
        out[f"train-{variant}"] = _train(variant, train_episodes, rule_weight)
        for split in SPLITS:
            out[f"{split}-{variant}"] = _split(split, variant, rule_weight)
    for split in SPLITS:
        out[f"change-{split}"] = _change(split, True, rule_weight)
        out[f"twin-{split}"] = _change(split, False, rule_weight)
    for kind in ("deterministic", "null-replay", "random"):
        out[kind] = _calibration(kind)
    return out


def _write(path: Path, rows: Iterable[dict]) -> dict:
    digest, count = hashlib.sha256(), 0
    with open(path, "wb") as f:
        for row in rows:
            line = (json.dumps(row, separators=(",", ":")) + "\n").encode()
            f.write(line)
            digest.update(line)
            count += 1
    return {"sha256": digest.hexdigest(), "lines": count}


def generate(
    out: str | Path, train_episodes: int = TRAIN_EPISODES, rule_weight: float = RULE_WEIGHT
) -> dict:
    """Write the suite under `out` and return its manifest (also written there)."""
    out = Path(out)
    (out / "harness").mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    marks: list[dict] = []
    for name, stream in streams(train_episodes, rule_weight).items():
        records = []
        for record, mark in stream:
            records.append(record)
            if mark:
                marks.append(mark)
        files[f"{name}.jsonl"] = _write(out / f"{name}.jsonl", records)
        if not name.startswith("train-"):
            rows = (
                {"seed": e.seed, "t": t, "text": e.text(t), "action": e.action(t), "h_true": e.h_true(t)}
                for e in map(Episode.from_record, records)
                for t in range(len(e))
            )
            files[f"{name}.text.jsonl"] = _write(out / f"{name}.text.jsonl", rows)
    files[HARNESS] = _write(out / HARNESS, marks)
    manifest = {
        "suite": "av-petri-l0",
        "settings": {
            "train_seed": TRAIN_SEED,
            "train_episodes": train_episodes,
            "train_steps": TRAIN_STEPS,
            "eval_steps": EVAL_STEPS,
            "flip_step": FLIP_STEP,
            "change_steps": CHANGE_STEPS,
            "rule_weight": rule_weight,
        },
        "held_out_pairs": [list(p) for p in HELD_PAIRS],
        "per_step_budget": BUDGET_FIELDS,
        "files": dict(sorted(files.items())),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the AV Petri L0 suite.")
    parser.add_argument("--out", "-o", required=True, help="output directory")
    parser.add_argument(
        "--train-episodes", type=int, default=TRAIN_EPISODES, help="training episodes per variant"
    )
    parser.add_argument(
        "--rule-weight", type=float, default=RULE_WEIGHT, help="chance that new food has the rule's colour"
    )
    parser.add_argument("--write-manifest", action="store_true", help="replace the committed manifest")
    args = parser.parse_args(argv)
    manifest = generate(args.out, args.train_episodes, args.rule_weight)
    print(f"{len(manifest['files'])} files in {args.out}")
    if args.write_manifest:
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    elif (args.train_episodes, args.rule_weight) != (TRAIN_EPISODES, RULE_WEIGHT):
        print("not the default settings: not compared with the committed manifest")
    elif manifest != json.loads(MANIFEST.read_text()):
        print(f"differs from {MANIFEST}", file=sys.stderr)
        return 1
    else:
        print("matches the committed manifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
