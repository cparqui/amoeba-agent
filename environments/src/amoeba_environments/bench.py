"""Benchmark harness: N concurrent cells on a calibration stream, one results JSON.

Each cell is its own OS process (the process is the cell's body), so per-cell
resident memory is real. The parent spawns the cells together, each cell runs
its stream against the model server(s) and reports its own RSS, SQLite size and
per-stage latency; the parent aggregates and writes one JSON file.
Schema: docs/bench-results.md.

    uv run python -m amoeba_environments.bench --cells 4 --stream random --steps 200 \\
        --base-url http://127.0.0.1:8080/v1 --scorer-url http://127.0.0.1:8080 --out bench.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from amoeba import Agent
from amoeba.agent import Router

from amoeba_environments.base import Environment
from amoeba_environments.null import NullEnv, deterministic_stream, random_stream

BENCH_SCHEMA_VERSION = 1
STREAMS = ("deterministic", "random")  # or a path to a JSONL stream
PERCENTILES = (50, 90, 99)


# --------------------------------------------------------------------------- #
# Measurement helpers
# --------------------------------------------------------------------------- #


def rss_bytes() -> int:
    """Current resident set size of this process, in bytes."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return peak_rss_bytes()


def peak_rss_bytes() -> int:
    """Peak resident set size of this process, in bytes."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux, bytes on macOS
    return peak if sys.platform == "darwin" else peak * 1024


def sqlite_disk_bytes(db_path: str) -> int:
    """Size on disk of a SQLite database including its -wal and -shm files."""
    if db_path == ":memory:":
        return 0
    return sum(os.path.getsize(p) for p in (db_path, db_path + "-wal", db_path + "-shm") if os.path.exists(p))


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100) of an ascending list."""
    if not sorted_values:
        raise ValueError("no values")
    k = (len(sorted_values) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def latency_summary(samples: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """Per-stage `{count, mean, p50, p90, p99, max}` in milliseconds."""
    out: dict[str, dict[str, float]] = {}
    for stage, values in samples.items():
        if not values:
            continue
        s = sorted(values)
        out[stage] = {
            "count": len(s),
            "mean": sum(s) / len(s),
            **{f"p{q}": percentile(s, q) for q in PERCENTILES},
            "max": s[-1],
        }
    return out


# --------------------------------------------------------------------------- #
# One cell (runs inside a worker process)
# --------------------------------------------------------------------------- #


def make_env(stream: str, steps: int, seed: int) -> Environment:
    if stream == "deterministic":
        return NullEnv(deterministic_stream(steps))
    if stream == "random":
        return NullEnv(random_stream(steps, seed=seed))
    return NullEnv.from_jsonl(stream)


async def run_cell(spec: dict[str, Any]) -> dict[str, Any]:
    """Run one cell to the end of its stream (or `steps`); returns its result record."""
    db_path = spec["db"]
    agent = Agent.create(
        spec.get("genome"),
        db_path=db_path,
        cell_id=spec["cell_id"],
        scorer_url=spec.get("scorer_url"),
        step_log_path=spec.get("step_log"),
        llm=Router(spec["base_url"]) if spec.get("base_url") else None,  # the Router, not the genome, holds the URL
    )
    env = make_env(spec["stream"], spec["steps"], spec["seed"])

    rss_start = rss_bytes()
    rss_samples = [rss_start]
    samples: dict[str, list[float]] = {}
    bits_with: list[float] = []
    excess: list[float] = []
    fallbacks = errors = steps = 0
    t0 = time.perf_counter()
    event = ""
    while env.alive and steps < spec["steps"]:
        obs = env.observe(event)
        try:
            result = await agent.step(obs)
        except Exception as exc:  # a failing model call must not lose the measurements so far
            errors += 1
            if errors == 1:
                print(f"cell {spec['cell_id']}: step {steps + 1} failed: {exc}", file=sys.stderr)
            if errors >= spec.get("max_errors", 5):
                break
            event = env.apply("wait")
            continue
        steps += 1
        event = env.apply(result.action.name)
        for stage, ms in result.timings_ms.items():
            samples.setdefault(stage, []).append(ms)
        fallbacks += result.action_fallback
        if result.surprise and result.surprise.bits_with_model is not None:
            bits_with.append(result.surprise.bits_with_model)
            if result.surprise.excess is not None:
                excess.append(result.surprise.excess)
        rss_samples.append(rss_bytes())
    wall = time.perf_counter() - t0

    stats = agent.store.stats()
    record: dict[str, Any] = {
        "cell_id": spec["cell_id"],
        "pid": os.getpid(),
        "steps": steps,
        "step_errors": errors,
        "action_fallbacks": fallbacks,
        "wall_s": wall,
        "steps_per_s": steps / wall if wall > 0 else 0.0,
        "rss_bytes": {
            "start": rss_start,
            "end": rss_samples[-1],
            "peak": peak_rss_bytes(),
            "max_sampled": max(rss_samples),
        },
        "disk_bytes": sqlite_disk_bytes(db_path) or stats.get("db_bytes", 0),
        "entities": stats["entities"],
        "relations": stats["relations"],
        "latency_ms": latency_summary(samples),
        "surprise": {
            "scored_steps": len(bits_with),
            "mean_bits_with_model": sum(bits_with) / len(bits_with) if bits_with else None,
            "mean_excess_bits": sum(excess) / len(excess) if excess else None,
        },
    }
    return record


def worker_main(spec_json: str) -> None:
    spec = json.loads(spec_json)
    record = asyncio.run(run_cell(spec))
    print(json.dumps(record))


# --------------------------------------------------------------------------- #
# The run (parent process)
# --------------------------------------------------------------------------- #


async def _spawn_cell(spec: dict[str, Any]) -> dict[str, Any]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "amoeba_environments.bench",
        "--worker",
        json.dumps(spec),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    lines = [ln for ln in out.decode().splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f"cell {spec['cell_id']} exited {proc.returncode}: {err.decode().strip()[-500:]}")
    record = json.loads(lines[-1])
    record["stderr"] = err.decode().strip()[-500:] or None
    return record


def _pooled_latency(cells: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Run-level latency: step-weighted mean, and worst-cell p50/p90/p99/max per stage."""
    stages: dict[str, list[dict[str, float]]] = {}
    for c in cells:
        for stage, s in c["latency_ms"].items():
            stages.setdefault(stage, []).append(s)
    out: dict[str, dict[str, float]] = {}
    for stage, ss in stages.items():
        n = sum(s["count"] for s in ss)
        out[stage] = {
            "count": n,
            "mean": sum(s["mean"] * s["count"] for s in ss) / n,
            **{f"p{q}_worst_cell": max(s[f"p{q}"] for s in ss) for q in PERCENTILES},
            "max": max(s["max"] for s in ss),
        }
    return out


async def run_bench(
    *,
    cells: int,
    stream: str = "random",
    steps: int = 100,
    seed: int = 0,
    base_url: str | None = None,
    scorer_url: str | None = None,
    genome: str | None = None,
    workdir: str | Path | None = None,
    keep_step_logs: bool = False,
) -> dict[str, Any]:
    """Run `cells` concurrent cell processes and return the results document."""
    if cells < 1:
        raise ValueError("cells must be >= 1")
    if stream not in STREAMS and not Path(stream).is_file():
        raise ValueError(f"stream must be one of {STREAMS} or an existing JSONL file, got {stream!r}")
    tmp = None if workdir else tempfile.TemporaryDirectory(prefix="amoeba-bench-")
    root = Path(workdir or tmp.name)  # type: ignore[union-attr]
    root.mkdir(parents=True, exist_ok=True)
    specs = [
        {
            "cell_id": f"bench-{i}",
            "db": str(root / f"cell-{i}.db"),
            "stream": stream,
            "steps": steps,
            "seed": seed + i,
            "base_url": base_url,
            "scorer_url": scorer_url,
            "genome": genome,
            "step_log": str(root / f"cell-{i}.steps.jsonl") if keep_step_logs else None,
        }
        for i in range(cells)
    ]
    started = time.time()
    t0 = time.perf_counter()
    try:
        records = await asyncio.gather(*(_spawn_cell(s) for s in specs))
    finally:
        if tmp:
            tmp.cleanup()
    wall = time.perf_counter() - t0
    records = sorted(records, key=lambda r: r["cell_id"])
    total_steps = sum(r["steps"] for r in records)
    return {
        "schema_version": BENCH_SCHEMA_VERSION,
        "started_at": started,
        "wall_s": wall,
        "config": {
            "cells": cells,
            "stream": stream,
            "steps_per_cell": steps,
            "seed": seed,
            "base_url": base_url,
            "scorer_url": scorer_url,
            "genome": genome,
        },
        "host": {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count()},
        "cells": records,
        "summary": {
            "total_steps": total_steps,
            "steps_per_s": total_steps / wall if wall > 0 else 0.0,
            "rss_bytes_sum_peak": sum(r["rss_bytes"]["peak"] for r in records),
            "rss_bytes_max_peak": max(r["rss_bytes"]["peak"] for r in records),
            "disk_bytes_sum": sum(r["disk_bytes"] for r in records),
            "disk_bytes_max": max(r["disk_bytes"] for r in records),
            "step_errors": sum(r["step_errors"] for r in records),
            "latency_ms": _pooled_latency(records),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run N concurrent Amoeba cells and write one results JSON.")
    parser.add_argument("--worker", metavar="SPEC_JSON", help=argparse.SUPPRESS)
    parser.add_argument("--cells", "-n", type=int, default=1, help="concurrent cells (processes)")
    parser.add_argument("--stream", default="random", help=f"{' | '.join(STREAMS)} | path to a JSONL stream")
    parser.add_argument("--steps", type=int, default=100, help="steps per cell (max)")
    parser.add_argument("--seed", type=int, default=0, help="base seed; cell i uses seed + i")
    parser.add_argument("--base-url", help="model server for the cell stages (default: the genome's)")
    parser.add_argument("--scorer-url", help="llama.cpp server for surprise scoring (default: no scoring)")
    parser.add_argument("--genome", help="genome YAML (default: packaged)")
    parser.add_argument("--workdir", help="where cell databases go (default: a temp dir, removed afterwards)")
    parser.add_argument("--step-logs", action="store_true", help="also write per-cell step logs into --workdir")
    parser.add_argument("--out", "-o", default="-", help="results JSON path (default: stdout)")
    args = parser.parse_args()

    if args.worker:
        worker_main(args.worker)
        return
    if args.step_logs and not args.workdir:
        parser.error("--step-logs needs --workdir")
    doc = asyncio.run(
        run_bench(
            cells=args.cells,
            stream=args.stream,
            steps=args.steps,
            seed=args.seed,
            base_url=args.base_url,
            scorer_url=args.scorer_url,
            genome=args.genome,
            workdir=args.workdir,
            keep_step_logs=args.step_logs,
        )
    )
    text = json.dumps(doc, indent=2)
    if args.out == "-":
        print(text)
    else:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}: {doc['summary']['total_steps']} steps, {args.cells} cells, {doc['wall_s']:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
