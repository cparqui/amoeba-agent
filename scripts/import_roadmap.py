#!/usr/bin/env python3
"""Import docs/roadmap.md and docs/custom-models-track.md into beads as campaign-ready epics.

    python3 scripts/import_roadmap.py --meta /path/to/beads/project            # dry run: print the plan
    python3 scripts/import_roadmap.py --meta /path/to/beads/project --apply    # create epics and dependencies

Idempotent: an epic is identified by its `roadmap:<ID>` label; existing ones are left alone (ids in labels use hyphens: A0-0-1) (changed roadmap text
is reported, not overwritten) and missing dependencies are added. Labels written, which the heliograph campaign
layer reads: initiative:<slug>, kind:experiment|build, track:A|B (`## Phase N:` builds are A, `## Build <step>:` builds are B), rphase:<n>, roadmap:<ID>, repo:<name>,
needs:charter (experiment without a series yet), needs:plan (build epic without leaf tasks).
Each needs:charter experiment epic also gets a child task `Draft charter for <id>` (labels role:researcher, repo:amoeba-lab,
phase:charter, charter:<id>; description quotes goal, exit criteria, stop rules and datasets verbatim, then ends with a
`## Where the context lives` section: the absolute path of this repo, the docs and code dirs to read, and for Track A the
roadmap's whole phase section). The needs:charter label stays.
Every epic's description also carries a fenced ```campaign block: `series:` (experiments; an existing series is kept, else the
roadmap id lowercased with dots as hyphens, A0.3 -> a0-3) and `cost:` (`gpu_h` for experiments, `build_h` for build epics;
defaults 2.0, overridable per id under `costs:` in roadmap_deps.yaml). Epics and charter tasks imported earlier get whatever of
these is missing added on --apply; anything already present is left alone. Hand-maintained inputs live in scripts/roadmap_deps.yaml.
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
REPO = HERE.parent          # the amoeba-agent repo: the project's source of truth
DOCS = REPO / "docs"
DEFAULT_GPU_H = 2.0         # estimate per experiment epic; override per id under `costs:` in roadmap_deps.yaml
DEFAULT_BUILD_H = 2.0       # estimate per P-phase build epic
CONTEXT_HEADING = "## Where the context lives"
CONTEXT_PATHS = ["docs/roadmap.md", "docs/architecture.md", "docs/latent-pmda.md", "docs/custom-models-track.md",
                 "docs/environments.md", "src/", "environments/", "experiments/", "workflows/"]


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
    phase_section: str = ""       # Track A: the roadmap's whole `## Phase N:` section, verbatim
    cost: dict[str, float] = field(default_factory=dict)    # estimate written to the campaign block

    @property
    def series_name(self) -> str | None:
        """The series named in the campaign block: an existing one is kept, else the roadmap id (A0.3 -> a0-3)."""
        if self.kind != "experiment":
            return None
        return self.series or lab(self.rid).lower()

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


def phase_sections(text: str) -> dict[int, str]:
    """Each `## Phase N:` section of the roadmap, heading included, verbatim up to the next `## ` heading."""
    out: dict[int, list[str]] = {}
    cur: list[str] | None = None
    for line in text.splitlines():
        m = re.match(r"^## Phase (\d+): ", line)
        if m:
            cur = out.setdefault(int(m[1]), [])
        elif line.startswith("## "):
            cur = None
        if cur is not None:
            cur.append(line)
    return {n: "\n".join(ls).strip() for n, ls in out.items()}


def parse_builds(text: str) -> list[dict]:
    """Main-line builds: `## Build <step>: <title>` sections (R0, W0, ...), each kept verbatim as the epic body."""
    out: list[dict] = []
    cur: dict | None = None
    for line in text.splitlines():
        m = re.match(r"^## Build ([A-Z]\d+): (.+?)\s*$", line)
        if m:
            cur = {"id": m[1], "title": m[2], "lines": []}
            out.append(cur)
        elif line.startswith("## "):
            cur = None
        elif cur is not None:
            cur["lines"].append(line)
    return out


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
    costs = cfg.get("costs") or {}
    sections = phase_sections(roadmap_text)
    renamed = cfg.get("series_name") or {}       # series to charter under a name other than the roadmap id

    def gpu(rid: str) -> dict[str, float]:
        return {"gpu_h": float(costs.get(rid, DEFAULT_GPU_H))}
    epics: list[Epic] = []
    for p in phases:
        body = [f"Deliverables and environments of roadmap Phase {p['n']}: {p['title']} (docs/roadmap.md). "
                "These are build work: file leaf tasks with /plan before the campaign can run this epic.", "", "## Deliverables"]
        body += [f"- {d}" for d in p["deliverables"]] or ["- (none listed)"]
        if p["environments"]:
            body += ["", "## Environments"] + [f"- {e}" for e in p["environments"]]
        epics.append(Epic(f"P{p['n']}", f"Phase {p['n']} build: {p['title']}", "build", "A", p["n"],
                          "\n".join(body), "amoeba-agent",
                          needs=[f"P{p['n'] - 1}"] if p["n"] > 0 else [], needs_plan=True,
                          cost={"build_h": float(costs.get(f"P{p['n']}", DEFAULT_BUILD_H))}))
    for e in exps:
        body = [e["text"], "", f"Source: docs/roadmap.md, Phase {e['phase']} exit criteria."]
        if e["id"] in notes:
            body += ["", "## Notes", str(notes[e["id"]]).strip()]
        needs = list(cfg.get("needs", {}).get(e["id"], []))
        if e["id"] not in no_build:
            needs.append(f"P{e['phase']}")
        epics.append(Epic(e["id"], f"{e['id']} {e['title']}", "experiment", "A", e["phase"], "\n".join(body),
                          "amoeba-lab", series=series.get(e["id"]), needs=needs,
                          needs_charter=e["id"] not in series, cost=gpu(e["id"]),
                          phase_section=sections.get(e["phase"], ""),
                          charter={"goal": e["goal"], "exit": e["exit"], "stop": NOT_STATED, "data": NOT_STATED,
                                   "source": "docs/roadmap.md, Phase %d exit criteria" % e["phase"]}))
    gates = parse_gates(track_text)
    rph = cfg.get("rphase") or {}
    repos = cfg.get("build_repo") or {}
    for s in parse_builds(roadmap_text):
        body = [f"Roadmap Build {s['id']}: {s['title']} (docs/roadmap.md). "
                "These are build work: file leaf tasks with /plan before the campaign can run this epic.", ""] + s["lines"]
        epics.append(Epic(s["id"], f"Build {s['id']}: {s['title']}", "build", "B", int(rph.get(s["id"], 99)),
                          "\n".join(body).strip(), repos.get(s["id"], "amoeba-agent"),
                          needs=list(cfg.get("needs", {}).get(s["id"], [])), needs_plan=True,
                          cost={"build_h": float(costs.get(s["id"], DEFAULT_BUILD_H))}))
    for b in parse_track_b(track_text):
        body = [f"**Question.** {b['question']}", "", f"**Setup.** {b['setup']}", "", f"**Pass criteria.** {b['pass']}", "",
                f"**Track A counterpart.** {b['counterpart']}", "", "Source: docs/custom-models-track.md, Experiments."]
        if b["id"] in notes:
            body += ["", "## Notes", str(notes[b["id"]]).strip()]
        epics.append(Epic(b["id"], f"{b['id']} {b['question']}", "experiment", "B", int(rph.get(b["id"], 99)),
                          "\n".join(body), "amoeba-lab", series=series.get(b["id"]) or renamed.get(b["id"]),
                          needs=list(cfg.get("needs", {}).get(b["id"], [])), needs_charter=b["id"] not in series,
                          cost=gpu(b["id"]),
                          charter={"goal": b["question"], "exit": b["pass"],
                                   "stop": "\n".join(gates.get(b["id"], [])) or NOT_STATED,
                                   "data": b["setup"], "source": "docs/custom-models-track.md, Experiments and Decision gates"}))
    ids = {e.rid for e in epics}
    for e in epics:
        for n in e.needs:
            if n not in ids:
                raise SystemExit(f"{e.rid} needs unknown roadmap id {n!r}")
    return epics


CAMPAIGN_RE = re.compile(r"```campaign[ \t]*\n(.*?)\n```", re.S)


def campaign_block(data: dict) -> str:
    return "```campaign\n" + yaml.safe_dump(data, default_flow_style=False, sort_keys=False).strip() + "\n```"


def ensure_campaign(desc: str, e: Epic) -> str:
    """Add the series name and cost estimate to the epic's campaign block. Keys already present are never
    changed, and a description that has them all is returned untouched (so a second run writes nothing)."""
    want: dict[str, Any] = {}
    if e.series_name:
        want["series"] = e.series_name
    if e.cost:
        want["cost"] = dict(e.cost)
    m = CAMPAIGN_RE.search(desc)
    if not m:
        return desc.rstrip() + "\n\n" + campaign_block(want)
    have = yaml.safe_load(m[1]) or {}
    if not isinstance(have, dict):
        return desc
    merged = dict(have)
    for k, v in want.items():
        if k not in merged:
            merged[k] = v
    if merged == have:
        return desc
    return desc[:m.start()] + campaign_block(merged) + desc[m.end():]


def description(e: Epic) -> str:
    return ensure_campaign(e.body, e)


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


def quote(t: str) -> str:
    return "\n".join(("> " + ln).rstrip() for ln in t.splitlines())


def context_section(e: Epic, repo: Path = REPO) -> str:
    """The `## Where the context lives` section: where the researcher finds what the charter must build on."""
    root = str(repo)
    paths = [p for p in CONTEXT_PATHS if (repo / p).exists()]
    ab = lambda p: f"`{root}/{p}`"
    got = set(paths)
    lines = [CONTEXT_HEADING,
             "You are working in the amoeba-lab repo, but almost everything that defines this experiment lives in its "
             f"sibling, the amoeba-agent repo, which you can read at `{root}` (read-only: never write, commit or branch "
             "there; charters and scorers go in the lab repo only). It is the project's source of truth.",
             "Read before you ask a question:"]
    if "docs/roadmap.md" in got:
        what = (f"the full plan, entry {e.rid} and the phase around it; what it unblocks and what blocks it."
                if e.track == "A" else f"the full plan; where Track B (entry {e.rid}) fits against Track A.")
        lines.append(f"- {ab('docs/roadmap.md')}: {what}")
    arch = [p for p in ("docs/architecture.md", "docs/latent-pmda.md") if p in got]
    if arch:
        lines.append(f"- {' and '.join(ab(p) for p in arch)}: the system being measured (cells, the PMDA loop, "
                     "the scorer, surprise S and excess bits S - H_true).")
    if "docs/custom-models-track.md" in got:
        lines.append(f"- {ab('docs/custom-models-track.md')}: Track B (latent models), where the B entries are defined.")
    if "docs/environments.md" in got and e.track == "B":
        lines.append(f"- {ab('docs/environments.md')}: the levels, their tuning and held-out splits, and the promotion rule.")
    code = [p for p in ("src/", "environments/", "experiments/", "workflows/") if p in got]
    if code:
        lines.append(f"- {', '.join(ab(p) for p in code)}: the code, environments and earlier experiments the "
                     "charter should build on rather than redefine.")
    lines.append("Only if something is still undefined after reading these (for example the harness it measures does "
                 "not exist yet), ask a QUESTION and name what you looked at. Do not invent thresholds, datasets or models.")
    if e.track == "A" and e.phase_section:
        lines += ["", f"### The roadmap's whole Phase {e.rphase} section, quoted", quote(e.phase_section)]
    return "\n".join(lines)


def ensure_context(desc: str, e: Epic) -> str:
    """Append the context section as the final section, unless the description already has one."""
    if CONTEXT_HEADING in desc:
        return desc
    return desc.rstrip() + "\n\n" + context_section(e) + "\n"


def charter_description(e: Epic) -> str:
    c = e.charter
    base = "\n".join([
        f"Draft the charter (goals.yaml, scorer, gold data) for roadmap experiment {e.rid}. "
        f"The sections below quote {c['source']} verbatim; do not paraphrase them.", "",
        "## Goal", quote(c["goal"]), "", "## Exit criteria", quote(c["exit"]), "",
        "## Stop rules", quote(c["stop"]), "", "## Datasets", quote(c["data"]), ""])
    return ensure_context(base, e)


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
    added, described = [], []
    for e in epics:
        cur = br("show", ids[e.rid])
        cur = cur[0] if isinstance(cur, list) else cur
        wired = {d["id"] for d in cur.get("dependencies") or []}
        if lab(e.rid) in have:      # fill in the series name and cost estimate on epics imported earlier
            old = cur.get("description") or ""
            new = ensure_campaign(old, e)
            if new != old:
                br("update", ids[e.rid], "--description", new, "--actor", actor)
                described.append(e.rid)
        for n in e.needs:
            if ids[n] not in wired:
                br("dep", "add", ids[e.rid], ids[n], "--actor", actor)
                added.append((e.rid, n))
    have_ch = existing_charters(br, init)
    charters = []
    context_added = []
    for e in charter_targets(epics, have):
        if lab(e.rid) in have_ch:    # already drafted: only add the context section if it is missing
            t = have_ch[lab(e.rid)]
            cur = br("show", t["id"])
            cur = cur[0] if isinstance(cur, list) else cur
            old = cur.get("description") or ""
            new = ensure_context(old, e)
            if new != old:
                br("update", t["id"], "--description", new, "--actor", actor)
                context_added.append(e.rid)
            continue
        br("create", charter_title(e.rid), "--type", "task", "--priority", "2", "--parent", ids[e.rid],
           "--labels", f"initiative:{init},role:researcher,repo:amoeba-lab,phase:charter,charter:{lab(e.rid)}",
           "--description", charter_description(e), "--actor", actor)
        charters.append(e.rid)
    return {"created": created, "edges_added": added, "ids": ids, "charters_created": charters,
            "descriptions_updated": described, "contexts_added": context_added}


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
        flags += f" campaign: series={e.series_name or '-'} " + " ".join(f"{k}={v:g}" for k, v in e.cost.items())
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
