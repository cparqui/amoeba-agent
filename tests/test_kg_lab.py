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
