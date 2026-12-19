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


class FakeBr:
    def __init__(self):
        self.issues, self.deps, self.n = {}, [], 0

    def __call__(self, *a):
        if a[0] == "list":
            lab = a[a.index("--label") + 1]
            st = a[a.index("--status") + 1]
            return {"issues": [i for i in self.issues.values() if lab in i["labels"] and i["status"] == st]}
        if a[0] == "create":
            self.n += 1
            i = {"id": f"x-{self.n}", "title": a[1], "status": "open", "labels": a[a.index("--labels") + 1].split(","),
                 "description": a[a.index("--description") + 1]}
            self.issues[i["id"]] = i
            return i
        if a[0] == "show":
            return [dict(self.issues[a[1]], dependencies=[{"id": b} for x, b in self.deps if x == a[1]])]
        if a[0] == "dep":
            self.deps.append((a[2], a[3]))
            return None
        raise AssertionError(a)


def test_counts_match_the_roadmap():
    assert len([e for e in EPICS if e.rid.startswith("P")]) == 7
    assert len([e for e in EPICS if e.rid.startswith("A")]) == 41
    assert [e.rid for e in EPICS if e.rid.startswith("B")] == [f"B{i}" for i in range(8)]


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
    assert BY["A6.2"].needs == ["A2.6"] and BY["P3"].needs == ["P2"] and BY["B5"].needs == ["B4"]


def test_description_carries_series_block_and_notes():
    d = imp.description(BY["A0.0.1"])
    assert "```campaign" in d and "e0.0.1-vote" in d and "max_rounds" in d
    assert "```campaign" not in imp.description(BY["A1.4"])


def test_apply_is_idempotent_and_wires_edges():
    br = FakeBr()
    r1 = imp.apply(EPICS, CFG, br)
    assert len(r1["created"]) == 56 and len(r1["edges_added"]) == sum(len(e.needs) for e in EPICS)
    r2 = imp.apply(EPICS, CFG, br)
    assert r2["created"] == [] and r2["edges_added"] == []
    assert len(br.issues) == 56
    assert "initiative:amoeba-roadmap" in next(iter(br.issues.values()))["labels"]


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
