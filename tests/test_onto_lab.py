"""Tests for the e0.0.1 runner's prompt, grammar and parser."""

import json
import re

from experiments.ontology import onto_lab

ONT = {"relations": [{"pid": "creator", "domain": "Character", "range": "Person"},
                     {"pid": "alternativeName", "domain": "Character", "range": "string"}]}


def test_prompt_lists_every_relation_and_the_sentence():
    p = onto_lab.build_prompt("Arion was created by Paul.", ONT)
    assert "- creator (Character -> Person)" in p and "- alternativeName" in p
    assert p.rstrip().endswith("Sentence: Arion was created by Paul.")
    assert "Dune" not in p and "Dune" in onto_lab.build_prompt("x", ONT, "one")


def test_grammar_only_allows_the_ontology_relations():
    g = onto_lab.build_grammar(ONT)
    rel = re.search(r"^rel ::= (.*)$", g, re.M).group(1)
    assert rel.count("|") == 1 and "creator" in rel and "alternativeName" in rel


def test_parse_triples_accepts_good_json_and_rejects_junk():
    ok = onto_lab.parse_triples('{"triples": [{"s": "A", "r": "creator", "o": "B"}, {"s": "x"}]}')
    assert ok == [{"s": "A", "r": "creator", "o": "B"}]
    assert onto_lab.parse_triples("no json here") is None
    assert onto_lab.parse_triples('{"triples": 3}') is None


def test_runner_never_reads_gold_triples(tmp_path):
    (tmp_path / "gold.jsonl").write_text(json.dumps(
        {"id": "a", "text": "t", "ontology": "o", "split": "tune", "triples": [{"s": "SECRET", "r": "r", "o": "o"}]}) + "\n")
    g = onto_lab.load_gold(tmp_path)
    assert "triples" not in g[0] and "SECRET" not in json.dumps(g)
