"""Tests for the e0.0.1 scorer (given-ontology KG construction)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "score_e001", ROOT / "workflows/experiment/series/e0.0.1/protected/score.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

ONT = {"o": {"relations": [{"pid": "creator"}, {"pid": "birthPlace"}]}}
GOLD = [
    {"id": "a", "text": "Paul Kupperberg created Arion, born in Wheeler, Texas.", "ontology": "o", "split": "tune",
     "triples": [{"s": "Arion_(comicsCharacter)", "r": "creator", "o": "Paul_Kupperberg"},
                 {"s": "Arion_(comicsCharacter)", "r": "birthPlace", "o": "\"Wheeler, Texas\""}]},
    {"id": "b", "text": "Arion was created by Paul Kupperberg.", "ontology": "o", "split": "tune",
     "triples": [{"s": "Arion_(comicsCharacter)", "r": "creator", "o": "Paul_Kupperberg"}]},
]


def ext(oid, triples, ok=True):
    return {"obs_id": oid, "repeat": 0, "ok": ok, "triples": triples}


def test_perfect_extraction_scores_one():
    m, _ = sc.score(GOLD, ONT, [
        ext("a", [{"s": "Arion", "r": "creator", "o": "Paul Kupperberg"},
                  {"s": "Arion", "r": "birthPlace", "o": "Wheeler, Texas"}]),
        ext("b", [{"s": "Arion", "r": "creator", "o": "Paul Kupperberg"}])])
    assert (m["precision"], m["recall"], m["consistency"], m["conformance"], m["parse_rate"]) == (1, 1, 1, 1, 1)
    assert m["n_shared_facts"] == 1


def test_entity_matching_is_lenient_about_form_not_meaning():
    assert sc.same_entity("Arion_(comicsCharacter)", "arion")
    assert sc.same_entity("Wheeler", "Wheeler, Texas")
    assert not sc.same_entity("Paul Kupperberg", "Jan Duursema")


def test_wrong_relation_hurts_precision_recall_and_conformance():
    m, d = sc.score(GOLD[1:], ONT, [ext("b", [{"s": "Arion", "r": "madeBy", "o": "Paul Kupperberg"}])])
    assert (m["precision"], m["recall"], m["conformance"]) == (0, 0, 0)
    assert d[0]["missed"] and d[0]["wrong"]


def test_inconsistent_shared_fact_found_in_only_one_sentence():
    m, _ = sc.score(GOLD, ONT, [ext("a", [{"s": "Arion", "r": "creator", "o": "Paul Kupperberg"}]), ext("b", [])])
    assert m["consistency"] == 0 and m["recall"] == pytest.approx(1 / 3, abs=1e-3)


def test_invented_entities_lower_grounding_and_missing_output_is_a_parse_failure():
    m, _ = sc.score(GOLD, ONT, [ext("a", [{"s": "Arion", "r": "creator", "o": "Stan Lee"}])])
    assert m["grounding"] == 0.5 and m["parse_rate"] == 0.5  # sentence b has no extraction at all


def test_data_checksum_mismatch_stops_scoring(tmp_path):
    (tmp_path / "gold.jsonl").write_text("x")
    (tmp_path / "ontologies.json").write_text("y")
    with pytest.raises(SystemExit):
        sc.verify(tmp_path)
    assert json.dumps(1)
