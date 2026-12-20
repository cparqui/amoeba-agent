#!/usr/bin/env python3
"""Import docs/roadmap.md and docs/custom-models-track.md into beads as campaign-ready epics.

    python3 scripts/import_roadmap.py --meta /path/to/beads/project            # dry run: print the plan
    python3 scripts/import_roadmap.py --meta /path/to/beads/project --apply    # create epics and dependencies

Idempotent: an epic is identified by its `roadmap:<ID>` label; existing ones are left alone (ids in labels use hyphens: A0-0-1) (changed roadmap text
is reported, not overwritten) and missing dependencies are added. Labels written, which the heliograph campaign
layer reads: initiative:<slug>, kind:experiment|build, track:A|B, rphase:<n>, roadmap:<ID>, repo:<name>,
needs:charter (experiment without a series yet), needs:plan (build epic without leaf tasks).
Each needs:charter experiment epic also gets a child task `Draft charter for <id>` (labels role:researcher, repo:amoeba-lab,
phase:charter, charter:<id>; description quotes goal, exit criteria, stop rules and datasets verbatim). The needs:charter label stays. Hand-maintained inputs live in scripts/roadmap_deps.yaml.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"


def lab(rid: str) -> str:
    """Roadmap id as it appears in a label: beads labels cannot contain dots (A0.0.1 -> A0-0-1)."""
    return rid.replace(".", "-")


@dataclass
class Epic:
    rid: str                      # roadmap id: "A1.4", "B0", "P2"
    title: str
    kind: str                     # experiment | build
    track: str | None
    rphase: int
    body: str
    repo: str
    series: str | None = None
    needs: list[str] = field(default_factory=list)
    needs_charter: bool = False
    needs_plan: bool = False
    charter: dict[str, str] = field(default_factory=dict)   # goal / exit / stop / data, quoted verbatim from the docs

    @property
    def labels(self) -> list[str]:
        out = [f"kind:{self.kind}", f"rphase:{self.rphase}", f"roadmap:{lab(self.rid)}", f"repo:{self.repo}"]
        if self.track:
            out.append(f"track:{self.track}")
        if self.kind == "build":
            out.append("phase:build")
        if self.needs_charter:
            out.append("needs:charter")   # no series yet: the campaign skips it until a human removes this label
        if self.needs_plan:
            out.append("needs:plan")      # no leaf tasks yet: /plan them first
        return out


# ---------------------------------------------------------------- parsing
def parse_roadmap(text: str) -> tuple[list[dict], list[dict]]:
    """-> (phases, experiments). phases: {n, title, deliverables[], environments[]}; experiments: {id, phase, title, text}."""
    phases: list[dict] = []
    exps: list[dict] = []
    cur: dict | None = None
    section = None
    for line in text.splitlines():
        m = re.match(r"^## Phase (\d+): (.+?)\s*$", line)
        if m:
            cur = {"n": int(m[1]), "title": m[2], "deliverables": [], "environments": []}
            phases.append(cur)
            section = None
            continue
        if line.startswith("## "):
            cur, section = None, None
            continue
        if cur is None:
            continue
        b = re.match(r"^\*\*(Deliverables|Environments|Exit criteria)\*\*\s*$", line)
        if b:
            section = b[1]
            continue
        if line.startswith("- ") and section:
            item = line[2:].strip()
            if section == "Exit criteria":
                e = re.match(r"^(A\d+(?:\.\d+)+)\s+(.*)$", item)
                if e:
                    title, _, rest = e[2].partition(":")
                    goal, exit_ = title.strip(), rest.strip()
                    if not rest or len(title) > 110:
                        title, rest = e[2][:100].rsplit(" ", 1)[0], e[2]
                        goal, exit_ = e[2].strip(), e[2].strip()
                    exps.append({"id": e[1], "phase": cur["n"], "title": title.strip(), "text": e[2].strip(),
                                 "goal": goal, "exit": exit_})
            elif section == "Deliverables":
                cur["deliverables"].append(item)
            else:
                cur["environments"].append(item)
    return phases, exps


def parse_track_b(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        m = re.match(r"^\|\s*\*\*(B\d+)\*\*\s*\|(.+)\|\s*$", line)
        if not m:
            continue
        cells = [c.strip() for c in m[2].split("|")]
        if len(cells) >= 4:
            out.append({"id": m[1], "question": cells[0], "setup": cells[1], "pass": cells[2], "counterpart": cells[3]})
    return out


def parse_gates(text: str) -> dict[str, list[str]]:
    """Decision-gate rows of docs/custom-models-track.md, verbatim, keyed by every Bn named in the gate cell.
    Continuation rows (empty Gate cell) belong to the gate above."""
    out: dict[str, list[str]] = {}
    ids: list[str] = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_table = line.strip() == "## Decision gates"
            continue
        if not in_table or not line.startswith("|") or re.match(r"^\|[\s\-|]+\|\s*$", line) or line.startswith("| Gate"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        if cells[0]:
            ids = re.findall(r"B\d+", cells[0])
        for i in ids:
            out.setdefault(i, []).append(f"{cells[0] or '(same gate)'}: {cells[1]} -> {cells[2]}")
    return out


NOT_STATED = "Not stated in the roadmap entry."


# ---------------------------------------------------------------- plan
def build_epics(roadmap_text: str, track_text: str, cfg: dict) -> list[Epic]:
    phases, exps = parse_roadmap(roadmap_text)
    notes = cfg.get("notes") or {}
    series = cfg.get("series") or {}
    no_build = set(cfg.get("no_build_dep") or [])
    epics: list[Epic] = []
    for p in phases:
        body = [f"Deliverables and environments of roadmap Phase {p['n']}: {p['title']} (docs/roadmap.md). "
                "These are build work: file leaf tasks with /plan before the campaign can run this epic.", "", "## Deliverables"]
        body += [f"- {d}" for d in p["deliverables"]] or ["- (none listed)"]
        if p["environments"]:
            body += ["", "## Environments"] + [f"- {e}" for e in p["environments"]]
        epics.append(Epic(f"P{p['n']}", f"Phase {p['n']} build: {p['title']}", "build", "A", p["n"],
                          "\n".join(body), "amoeba-agent",
                          needs=[f"P{p['n'] - 1}"] if p["n"] > 0 else [], needs_plan=True))
    for e in exps:
        body = [e["text"], "", f"Source: docs/roadmap.md, Phase {e['phase']} exit criteria."]
        if e["id"] in notes:
            body += ["", "## Notes", str(notes[e["id"]]).strip()]
        needs = list(cfg.get("needs", {}).get(e["id"], []))
        if e["id"] not in no_build:
            needs.append(f"P{e['phase']}")
        epics.append(Epic(e["id"], f"{e['id']} {e['title']}", "experiment", "A", e["phase"], "\n".join(body),
                          "amoeba-lab", series=series.get(e["id"]), needs=needs,
                          needs_charter=e["id"] not in series,
                          charter={"goal": e["goal"], "exit": e["exit"], "stop": NOT_STATED, "data": NOT_STATED,
                                   "source": "docs/roadmap.md, Phase %d exit criteria" % e["phase"]}))
    gates = parse_gates(track_text)
    rph = cfg.get("rphase") or {}
    for b in parse_track_b(track_text):
        body = [f"**Question.** {b['question']}", "", f"**Setup.** {b['setup']}", "", f"**Pass criteria.** {b['pass']}", "",
                f"**Track A counterpart.** {b['counterpart']}", "", "Source: docs/custom-models-track.md, Experiments."]
        if b["id"] in notes:
            body += ["", "## Notes", str(notes[b["id"]]).strip()]
        epics.append(Epic(b["id"], f"{b['id']} {b['question']}", "experiment", "B", int(rph.get(b["id"], 99)),
                          "\n".join(body), "amoeba-lab", series=series.get(b["id"]),
                          needs=list(cfg.get("needs", {}).get(b["id"], [])), needs_charter=b["id"] not in series,
                          charter={"goal": b["question"], "exit": b["pass"],
                                   "stop": "\n".join(gates.get(b["id"], [])) or NOT_STATED,
                                   "data": b["setup"], "source": "docs/custom-models-track.md, Experiments and Decision gates"}))
    ids = {e.rid for e in epics}
    for e in epics:
        for n in e.needs:
            if n not in ids:
                raise SystemExit(f"{e.rid} needs unknown roadmap id {n!r}")
    return epics


def description(e: Epic) -> str:
    block = {"series": e.series} if e.series else {}
    return e.body + ("\n\n```campaign\n" + yaml.safe_dump(block, default_flow_style=True).strip() + "\n```" if block else "")


# ---------------------------------------------------------------- beads
def make_br(meta: Path) -> Callable[..., Any]:
    def br(*args: str) -> Any:
        p = subprocess.run(["br", *args, "--json"], cwd=meta, capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(f"br {' '.join(args)[:100]} failed: {p.stderr.strip()[:300]}")
        return json.loads(p.stdout) if p.stdout.strip() else None
    return br


def existing(br: Callable[..., Any], initiative: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for status in ("open", "in_progress", "blocked", "closed"):
        r = br("list", "--type", "epic", "--label", f"initiative:{initiative}", "--status", status, "--limit", "0")
        for i in (r or {}).get("issues", []):
            for lb in i.get("labels") or []:
                if lb.startswith("roadmap:"):
                    out[lb[len("roadmap:"):]] = i
    return out


def charter_title(rid: str) -> str:
    return f"Draft charter for {rid}"


def charter_description(e: Epic) -> str:
    c = e.charter
    q = lambda t: "\n".join("> " + ln for ln in t.splitlines())
    return "\n".join([
        f"Draft the charter (goals.yaml, scorer, gold data) for roadmap experiment {e.rid}. "
        f"The sections below quote {c['source']} verbatim; do not paraphrase them.", "",
        "## Goal", q(c["goal"]), "", "## Exit criteria", q(c["exit"]), "",
        "## Stop rules", q(c["stop"]), "", "## Datasets", q(c["data"]), ""])


def existing_charters(br: Callable[..., Any], initiative: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for status in ("open", "in_progress", "blocked", "ready_for_merge", "closed"):
        r = br("list", "--type", "task", "--label", f"initiative:{initiative}", "--status", status, "--limit", "0")
        for i in (r or {}).get("issues", []):
            for lb in i.get("labels") or []:
                if lb.startswith("charter:"):
                    out[lb[len("charter:"):]] = i
    return out


def charter_targets(epics: list[Epic], have: dict[str, dict]) -> list[Epic]:
    """Experiment epics that carry needs:charter (new ones, or existing ones that still have the label in beads)."""
    return [e for e in epics if e.needs_charter and e.kind == "experiment"
            and (lab(e.rid) not in have or "needs:charter" in (have[lab(e.rid)].get("labels") or []))]


def plan(epics: list[Epic], have: dict[str, dict], charters: list[Epic] | None = None) -> dict:
    return {"create": [e.rid for e in epics if lab(e.rid) not in have],
            "exists": [e.rid for e in epics if lab(e.rid) in have],
            "changed": [e.rid for e in epics if lab(e.rid) in have and (have[lab(e.rid)].get("title") != e.title)],
            "edges": [(e.rid, n) for e in epics for n in e.needs],
            "charters": [e.rid for e in (charters or [])]}


def apply(epics: list[Epic], cfg: dict, br: Callable[..., Any], actor: str = "roadmap-import") -> dict:
    init = cfg["initiative"]
    have = existing(br, init)
    ids = {e.rid: have[lab(e.rid)]["id"] for e in epics if lab(e.rid) in have}
    created = []
    for e in epics:
        if lab(e.rid) in have:
            continue
        r = br("create", e.title, "--type", "epic", "--priority", "2", "--slug", "amoeba",
               "--labels", ",".join([f"initiative:{init}"] + e.labels), "--description", description(e), "--actor", actor)
        ids[e.rid] = (r[0] if isinstance(r, list) else r)["id"]
        created.append(e.rid)
    added = []
    for e in epics:
        cur = br("show", ids[e.rid])
        cur = cur[0] if isinstance(cur, list) else cur
        wired = {d["id"] for d in cur.get("dependencies") or []}
        for n in e.needs:
            if ids[n] not in wired:
                br("dep", "add", ids[e.rid], ids[n], "--actor", actor)
                added.append((e.rid, n))
    have_ch = existing_charters(br, init)
    charters = []
    for e in charter_targets(epics, have):
        if lab(e.rid) in have_ch:
            continue
        br("create", charter_title(e.rid), "--type", "task", "--priority", "2", "--parent", ids[e.rid],
           "--labels", f"initiative:{init},role:researcher,repo:amoeba-lab,phase:charter,charter:{lab(e.rid)}",
           "--description", charter_description(e), "--actor", actor)
        charters.append(e.rid)
    return {"created": created, "edges_added": added, "ids": ids, "charters_created": charters}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, help="the project whose .beads workspace receives the epics")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--deps", default=str(HERE / "roadmap_deps.yaml"))
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.deps).read_text())
    epics = build_epics((DOCS / "roadmap.md").read_text(), (DOCS / "custom-models-track.md").read_text(), cfg)
    br = make_br(Path(a.meta))
    have = existing(br, cfg["initiative"])
    have_ch = existing_charters(br, cfg["initiative"])
    todo_ch = [e for e in charter_targets(epics, have) if lab(e.rid) not in have_ch]
    pl = plan(epics, have, todo_ch)
    print(f"{len(epics)} roadmap epics: {len(pl['create'])} to create, {len(pl['exists'])} exist, {len(pl['edges'])} dependency edges")
    print(f"{len(pl['charters'])} charter tasks to create ({len(have_ch)} exist)")
    for e in epics:
        tag = "exists" if lab(e.rid) in have else "create"
        flags = ("series=" + e.series) if e.series else ("needs:charter" if e.kind == "experiment" else "needs /plan")
        print(f"  {tag:6} {e.rid:5} {e.kind:10} rphase={e.rphase:<2} {e.title[:70]}  [{flags}]  after: {','.join(e.needs) or '-'}")
    for rid in pl["changed"]:
        print(f"  note: roadmap title for {rid} differs from beads (not overwritten)")
    if a.apply:
        res = apply(epics, cfg, br)
        print(f"created {len(res['created'])} epics, added {len(res['edges_added'])} dependency edges, "
              f"created {len(res['charters_created'])} charter tasks")
    else:
        print("dry run: re-run with --apply to write to beads")
    return 0


if __name__ == "__main__":
    sys.exit(main())
