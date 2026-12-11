from experiments.translation.kg_lab import build_prompt, parse_triples


def test_parse_basic_and_neg():
    raw = '{"triples": [{"s": "cup", "r": "on", "o": "table", "neg": false}, {"s": "door", "r": "open", "o": "true", "neg": true}]}'
    assert parse_triples(raw) == [{"s": "cup", "r": "on", "o": "table"}, {"s": "door", "r": "open", "o": "true", "neg": True}]


def test_parse_fenced_numbers_and_chatter():
    raw = 'Here you go:\n```json\n{"triples": [{"s": "self", "r": "energy", "o": 0.6, "neg": false}]}\n```'
    assert parse_triples(raw) == [{"s": "self", "r": "energy", "o": 0.6}]


def test_parse_failures():
    assert parse_triples("no json") is None
    assert parse_triples('{"triples": [{"s": "a"') is None
    assert parse_triples('{"other": 1}') is None
    assert parse_triples('{"triples": [{"s": "a"}, 3]}') == []


def test_prompt_keeps_json_braces():
    p = build_prompt("hello")
    assert "Text: hello" in p and '{"triples"' in p


def test_names_block_and_default_unchanged():
    from experiments.translation.kg_lab import RULES
    assert build_prompt("hi") == RULES.replace("{text}", "hi")
    p = build_prompt("hi", ["self", "cup"])
    assert "Names already in the graph: self, cup" in p and p.index("Names already") < p.index("Text: hi")


def test_update_registry():
    from experiments.translation.kg_lab import update_registry
    names = ["self", "unknown"]
    update_registry(names, [{"s": "Cup", "r": "on", "o": "table"}, {"s": "t", "r": "at", "o": "2,3"},
                            {"s": "self", "r": "energy", "o": 0.6}, {"s": "x", "r": "is", "o": "true"}])
    assert names == ["self", "table", "cup", "unknown"]
