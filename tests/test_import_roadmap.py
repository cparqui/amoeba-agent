import copy
import importlib.util
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("import_roadmap", ROOT / "scripts" / "import_roadmap.py")
imp = importlib.util.module_from_spec(spec)
sys.modules["import_roadmap"] = imp
spec.loader.exec_module(imp)

CFG = yaml.safe_load((ROOT / "scripts" / "roadmap_deps.yaml").read_text())
EPICS = imp.build_epics((ROOT / "docs/roadmap.md").read_text(), (ROOT / "docs/custom-models-track.md").read_text(), CFG)
BY = {e.rid: e for e in EPICS}


N_CHARTER = len([e for e in EPICS if e.needs_charter])


class FakeBr:
    def __init__(self):
        self.issues, self.deps, self.n, self.calls = {}, [], 0, []

    def __call__(self, *a):
        self.calls.append(a)
        if a[0] == "list":
            lab = a[a.index("--label") + 1]
            st = a[a.index("--status") + 1]
            ty = a[a.index("--type") + 1]
            return {"issues": [i for i in self.issues.values()
                               if lab in i["labels"] and i["status"] == st and i.get("type", "epic") == ty]}
        if a[0] == "create":
            self.n += 1
            i = {"id": f"x-{self.n}", "title": a[1], "status": "open", "labels": a[a.index("--labels") + 1].split(","),
                 "description": a[a.index("--description") + 1]}
            if "--type" in a:
                i["type"] = a[a.index("--type") + 1]
            if "--parent" in a:
                i["parent"] = a[a.index("--parent") + 1]
            self.issues[i["id"]] = i
            return i
        if a[0] == "show":
            return [dict(self.issues[a[1]], dependencies=[{"id": b} for x, b in self.deps if x == a[1]])]
        if a[0] == "update":
            self.issues[a[1]]["description"] = a[a.index("--description") + 1]
            return None
        if a[0] == "dep":
            self.deps.append((a[2], a[3]))
            return None
        raise AssertionError(a)


def test_counts_match_the_roadmap():
    assert len([e for e in EPICS if e.rid.startswith("P")]) == 7
    assert {e.rid for e in EPICS if e.rid[0] in "RW"} == {"R0", "W0", "R2", "R3"}
    assert len([e for e in EPICS if e.rid.startswith("A")]) == 44
    assert [e.rid for e in EPICS if e.rid.startswith("B")] == [f"B{i}" for i in range(24)]


def test_labels_and_series():
    a001 = BY["A0.0.1"]
    assert a001.series == "e0.0.1-vote" and not a001.needs_charter and "needs:charter" not in a001.labels
    assert "needs:charter" in BY["A1.4"].labels and "track:A" in BY["A1.4"].labels and "rphase:1" in BY["A1.4"].labels
    assert "needs:plan" in BY["P2"].labels and "kind:build" in BY["P2"].labels
    assert "track:B" in BY["B0"].labels and "rphase:0" in BY["B0"].labels


def test_dependencies():
    assert BY["A0.1"].needs == ["P0"] and BY["A0.0.1"].needs == []
    assert set(BY["A1.9"].needs) == {"A0.0.1", "A0.0.2", "P1"}
    assert set(BY["A4.4"].needs) == {"A1.9", "A4.3", "P4"}
    assert BY["A6.2"].needs == ["A2.6"] and BY["P3"].needs == ["P2"] and BY["B5"].needs == ["B4", "B11"]
    assert BY["R0"].needs == [] and "track:B" in BY["R0"].labels and BY["B3"].needs == ["R0"]
    assert BY["B4"].needs == ["B3", "R2"] and BY["B21"].needs == ["W0"] and BY["B3"].series_name == "b3-av"
    assert set(BY["B20"].needs) == {"B15", "B19"}


def campaign(desc):
    m = imp.CAMPAIGN_RE.search(desc)
    return yaml.safe_load(m[1]) if m else None


def test_description_carries_series_block_and_notes():
    d = imp.description(BY["A0.0.1"])
    assert "e0.0.1-vote" in d and "max_rounds" in d
    assert campaign(d) == {"series": "e0.0.1-vote", "cost": {"gpu_h": 2.0}}
    assert campaign(imp.description(BY["A0.3"])) == {"series": "a0-3", "cost": {"gpu_h": 2.0}}
    assert campaign(imp.description(BY["B0"])) == {"series": "b0", "cost": {"gpu_h": 2.0}}
    assert campaign(imp.description(BY["P2"])) == {"cost": {"build_h": 2.0}}


def test_cost_override_from_deps():
    cfg = dict(CFG, costs={"A0.3": 6, "P1": 4})
    by = {e.rid: e for e in imp.build_epics((ROOT / "docs/roadmap.md").read_text(),
                                            (ROOT / "docs/custom-models-track.md").read_text(), cfg)}
    assert campaign(imp.description(by["A0.3"]))["cost"] == {"gpu_h": 6.0}
    assert campaign(imp.description(by["P1"]))["cost"] == {"build_h": 4.0}
    assert campaign(imp.description(by["A0.4"]))["cost"] == {"gpu_h": 2.0}


def test_ensure_campaign_keeps_existing_values_and_is_idempotent():
    e = BY["A0.3"]
    old = "Body.\n\n```campaign\nseries: custom-name\n```\nafter"
    new = imp.ensure_campaign(old, e)
    assert campaign(new) == {"series": "custom-name", "cost": {"gpu_h": 2.0}} and new.endswith("after")
    assert imp.ensure_campaign(new, e) == new
    full = "Body.\n\n```campaign\nseries: x\ncost:\n  gpu_h: 9\n```"
    assert imp.ensure_campaign(full, e) == full
    assert imp.ensure_campaign(imp.ensure_campaign("Body", e), e).count("```campaign") == 1


def test_context_section_text():
    d = imp.charter_description(BY["A0.3"])
    assert d.rstrip().split("\n## ")[-1].startswith("Where the context lives")
    assert d.count(imp.CONTEXT_HEADING) == 1
    root = str(imp.REPO)
    assert Path(root).is_absolute() and f"`{root}`" in d and "source of truth" in d and "read-only" in d
    for p in ("docs/roadmap.md", "docs/architecture.md", "docs/latent-pmda.md", "docs/custom-models-track.md",
              "src/", "environments/", "experiments/", "workflows/"):
        assert f"`{root}/{p}`" in d
    assert "ask a QUESTION and name what you looked at" in d and "Read before you ask a question" in d
    assert "### The roadmap's whole Phase 0 section, quoted" in d
    assert "> ## Phase 0: Harness and baselines" in d and "> - A0.7 " in d and "## Phase 1" not in d


def test_context_section_only_lists_existing_paths_and_track_b_has_no_phase_quote(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "roadmap.md").write_text("x")
    (tmp_path / "src").mkdir()
    s = imp.context_section(BY["B0"], tmp_path)
    assert f"`{tmp_path}/docs/roadmap.md`" in s and f"`{tmp_path}/src/`" in s
    assert "architecture.md" not in s and "environments/" not in s and "whole Phase" not in s


def test_every_charter_task_ends_with_context_section():
    br = FakeBr()
    imp.apply(EPICS, CFG, br)
    tasks = [i for i in br.issues.values() if i.get("type") == "task"]
    assert tasks
    for t in tasks:
        assert t["description"].count(imp.CONTEXT_HEADING) == 1
        assert t["description"].split("\n## ")[-1].startswith("Where the context lives")   # the final `## ` section


def test_apply_is_idempotent_and_wires_edges():
    br = FakeBr()
    r1 = imp.apply(EPICS, CFG, br)
    assert len(r1["created"]) == 79 and len(r1["edges_added"]) == sum(len(e.needs) for e in EPICS)
    r2 = imp.apply(EPICS, CFG, br)
    assert r2["created"] == [] and r2["edges_added"] == [] and r2["charters_created"] == []
    assert len(br.issues) == 79 + N_CHARTER
    assert "initiative:amoeba-roadmap" in next(iter(br.issues.values()))["labels"]
    assert not any(c[0] == "update" for c in br.calls)
    for i in br.issues.values():
        if i.get("type") == "epic":
            assert "cost" in campaign(i["description"])


def test_unknown_dependency_is_rejected():
    import pytest
    bad = copy.deepcopy(CFG)
    bad["needs"]["A1.1"] = ["Z9"]
    with pytest.raises(SystemExit):
        imp.build_epics((ROOT / "docs/roadmap.md").read_text(), (ROOT / "docs/custom-models-track.md").read_text(), bad)


def test_labels_are_valid_for_beads():
    for e in EPICS:
        for lb in e.labels:
            assert all(c.isalnum() or c in ":-_" for c in lb), lb
    assert "roadmap:A0-0-1" in BY["A0.0.1"].labels


def test_charter_tasks_created_once_with_verbatim_quotes():
    br = FakeBr()
    r1 = imp.apply(EPICS, CFG, br)
    assert N_CHARTER > 0 and len(r1["charters_created"]) == N_CHARTER
    assert "A0.0.1" not in r1["charters_created"]          # has a series, no needs:charter
    tasks = [i for i in br.issues.values() if i.get("type") == "task"]
    assert len(tasks) == N_CHARTER
    t = next(i for i in tasks if i["title"] == "Draft charter for A1.4")
    assert {"initiative:amoeba-roadmap", "role:researcher", "repo:amoeba-lab", "phase:charter"} <= set(t["labels"])
    assert br.issues[t["parent"]]["title"].startswith("A1.4 ")
    assert "needs:charter" in br.issues[t["parent"]]["labels"]          # label is left for the heliograph pull
    assert "> PMDA beats PDA and summary memory (headline result)" in t["description"]
    tb = next(i for i in tasks if i["title"] == "Draft charter for B0")
    d = tb["description"]
    assert "> Is latent prediction error a usable surprise signal?" in d
    assert "> Spearman correlation of latent S with `H_true`" in d
    assert "The owner reviews whether Track B stays the main line" in d and "> Tiny encoder + world model" in d
    assert "Not stated in the roadmap entry." in t["description"]


def test_existing_epic_without_needs_charter_gets_no_task():
    br = FakeBr()
    imp.apply(EPICS, CFG, br)
    epic = next(i for i in br.issues.values() if "roadmap:A1-4" in i["labels"])
    epic["labels"].remove("needs:charter")
    for i in [i for i in br.issues.values() if i.get("type") == "task" and i["title"].endswith("A1.4")]:
        del br.issues[i["id"]]
    assert imp.apply(EPICS, CFG, br)["charters_created"] == []


def test_dry_run_reports_charter_count(capsys):
    br = FakeBr()
    imp.make_br = lambda meta: br
    assert imp.main(["--meta", "/x"]) == 0
    out = capsys.readouterr().out
    assert f"{N_CHARTER} charter tasks to create (0 exist)" in out and not br.issues
    imp.apply(EPICS, CFG, br)
    imp.main(["--meta", "/x"])
    assert "0 charter tasks to create" in capsys.readouterr().out


def test_older_issues_are_backfilled_once():
    br = FakeBr()
    imp.apply(EPICS, CFG, br)
    epic = next(i for i in br.issues.values() if "roadmap:A0-3" in i["labels"])
    task = next(i for i in br.issues.values() if i["title"] == "Draft charter for A0.3")
    epic["description"] = "Old body."
    task["description"] = task["description"].split(imp.CONTEXT_HEADING)[0].rstrip()
    r = imp.apply(EPICS, CFG, br)
    assert r["descriptions_updated"] == ["A0.3"] and r["contexts_added"] == ["A0.3"] and r["created"] == []
    assert campaign(epic["description"])["series"] == "a0-3" and epic["description"].startswith("Old body.")
    assert task["description"].count(imp.CONTEXT_HEADING) == 1
    n = len(br.calls)
    r = imp.apply(EPICS, CFG, br)
    assert r["descriptions_updated"] == [] and r["contexts_added"] == [] and r["charters_created"] == []
    assert not any(c[0] in ("create", "update", "dep") for c in br.calls[n:])


def test_dry_run_writes_nothing_and_shows_series_and_cost(capsys):
    br = FakeBr()
    imp.make_br = lambda meta: br
    assert imp.main(["--meta", "/x"]) == 0
    out = capsys.readouterr().out
    assert "series=a0-3 gpu_h=2" in out and "build_h=2" in out and "dry run" in out
    assert not br.issues and not any(c[0] in ("create", "update", "dep") for c in br.calls)
