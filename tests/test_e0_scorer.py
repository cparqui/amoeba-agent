"""Tests for the e0 scorer (workflows/experiment/series/e0/protected/score.py)."""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parent.parent / "workflows/experiment/series/e0/protected/score.py"
spec = importlib.util.spec_from_file_location("e0_score", PATH)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

AL = S.Aliases()


def ext(oid, triples, rep=0, ok=True):
    return {"obs_id": oid, "repeat": rep, "ok": ok,
            "triples": [dict(zip("sro", t[:3]), neg=len(t) > 3) for t in triples]}


def perfect(split):
    gold = S.load_gold(AL, split)
    out = []
    for oid, g in gold.items():
        raw = S.yaml.safe_load(S.HERE.joinpath("gold.yaml").read_text())
        item = next(i for i in raw if i["id"] == oid)
        trs = []
        for f in item["facts"]:
            spec = f if isinstance(f, dict) else {"f": f}
            if spec.get("req", True):
                trs.append([S._fix_bool(x, i) for i, x in enumerate(spec["f"])])
        out.append(ext(oid, trs))
    return gold, out


@pytest.mark.parametrize("split", ["tune", "holdout"])
def test_gold_loads_and_perfect_scores_one(split):
    gold, out = perfect(split)
    m, _ = S.score(out, gold, AL)
    for k in ("precision", "recall", "consistency", "identity_f1", "compactness", "parse_rate"):
        assert m[k] == pytest.approx(1.0), (k, m)


def test_normalisation():
    assert S.raw_name("(+2, 0)") == "2,0"
    assert S.raw_name("The Red Cup") == "red_cup"
    assert S.raw_name("0.60") == "0.6"
    assert S.raw_name("?x1") == S.UNKNOWN
    assert AL.key("door", "open", "false") == AL.key("door", "is", "open", True)
    assert AL.key("a", "caused_by", "b") == AL.key("b", "causes", "a")
    assert AL.key("cell_b", "adjacent_to", "self") == AL.key("self", "next_to", "cell_b")
    assert AL.key("light", "at_time", "noon") == AL.key("x", "time", "12:00")


def test_wrong_and_missing_triples():
    gold = S.load_gold(AL, "tune")
    out = [ext("o03", [("cup", "on", "table"), ("cup", "on", "floor")])]
    m, detail = S.score(out, {"o03": gold["o03"]}, AL)
    assert m["precision"] == 0.5          # one right, one wrong
    assert m["recall"] == 0.5             # "red" is missing
    assert [d["match"] for d in detail] == [True, False]


def test_parse_failure_counts_as_empty():
    gold = S.load_gold(AL, "tune")
    m, _ = S.score([ext("o03", [("cup", "on", "table")], ok=False)], {"o03": gold["o03"]}, AL)
    assert m["parse_rate"] == 0.0 and m["recall"] == 0.0


def test_identity_needs_a_link_between_different_names():
    gold = S.load_gold(AL, "tune")
    g = {k: gold[k] for k in ("o04", "o28")}
    two_names = [ext("o04", [("hazard", "attr", "toxin")]), ext("o28", [("toxin_patch", "at", "5,5")])]
    m, _ = S.score(two_names, g, AL)
    assert m["identity_recall"] == 0.0 and m["compactness"] == 0.5
    linked = two_names + [ext("o28", [("toxin_patch", "same_as", "hazard")])]
    linked = [two_names[0], ext("o28", [("toxin_patch", "at", "5,5"), ("toxin_patch", "same_as", "hazard")])]
    m, _ = S.score(linked, g, AL)
    assert m["identity_recall"] == 1.0 and m["identity_precision"] == 1.0 and m["compactness"] == 1.0
    wrong = [two_names[0], ext("o28", [("toxin_patch", "same_as", "door")])]
    m, _ = S.score(wrong, g, AL)
    assert m["identity_precision"] == 0.0


def test_junk_nodes_lower_compactness():
    gold = S.load_gold(AL, "tune")
    out = [ext("o03", [("cup", "on", "table"), ("cup", "attr", "red"), ("blob", "on", "thing")])]
    m, _ = S.score(out, {"o03": gold["o03"]}, AL)
    assert m["compactness"] < 1.0


def test_paraphrase_consistency_uses_equivalent_names():
    gold = S.load_gold(AL, "tune")
    g = {k: gold[k] for k in ("o03", "o10")}
    out = [ext("o03", [("red_cup", "sits_on", "table"), ("cup", "color", "red")]),
           ext("o10", [("cup", "on", "table"), ("cup", "has_property", "red")])]
    m, _ = S.score(out, g, AL)
    assert m["consistency"] == 1.0
