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


def test_code_neg_grammar_and_prompt():
    from experiments.translation.kg_lab import GRAMMAR_CODE
    assert "neg" not in GRAMMAR_CODE and "bool" not in GRAMMAR_CODE
    p = build_prompt("hi", examples="formats", neg="code")
    assert '"neg"' not in p
    assert "Never put not, no or never" in p and "Text: hi" in p


def _t(s, r, o):
    return {"s": s, "r": r, "o": o}


def test_add_negation_english():
    from experiments.translation.kg_lab import add_negation
    out, added = add_negation("The door is not open.", [_t("door", "is", "open"), _t("door", "color", "red")])
    assert out[0].get("neg") is True and "neg" not in out[1] and len(added) == 1
    out, _ = add_negation("It is NOT the cup.", [_t("it", "is", "cup")])
    assert out[0]["neg"] is True


def test_add_negation_unmatched_and_substrings():
    from experiments.translation.kg_lab import add_negation
    out, added = add_negation("It is not certainly a cup. Nothing, know.", [_t("it", "is", "cup")])
    assert added == [] and "neg" not in out[0]
    out, added = add_negation("self is unknown", [_t("self", "is", "unknown")])
    assert added == []


def test_add_negation_json():
    from experiments.translation.kg_lab import add_negation
    text = '{"t": 3, "door": {"open": false}, "lamp": true}'
    out, added = add_negation(text, [_t("door", "open", "false"), _t("lamp", "is", "on")])
    assert out[0] == {"s": "door", "r": "is", "o": "open", "neg": True}
    assert "neg" not in out[1] and len(added) == 1
    out, _ = add_negation(text, [_t("door", "is", "open")])
    assert out[0]["neg"] is True


def test_add_negation_prefix_and_no_mutation():
    from experiments.translation.kg_lab import add_negation
    src = [_t("door", "not_open", "true"), _t("a", "is", "no_light")]
    out, added = add_negation("plain text", src)
    assert out[0]["r"] == "open" and out[0]["neg"] and out[1]["o"] == "light" and out[1]["neg"]
    assert src[0]["r"] == "not_open" and len(added) == 2


def test_prompt_keeps_json_braces():
    p = build_prompt("hello")
    assert "Text: hello" in p and '{"triples"' in p


def test_names_block_and_default_unchanged():
    from experiments.translation.kg_lab import RULES
    assert build_prompt("hi") == RULES.replace("{text}", "hi")
    p = build_prompt("hi", ["self", "cup"])
    assert "Names already in the graph: self, cup" in p and p.index("Names already") < p.index("Text: hi")


def test_formats_examples_only_added_on_request():
    from experiments.translation.kg_lab import FORMAT_EXAMPLES, RULES
    assert build_prompt("hi", None, "base") == build_prompt("hi")
    p = build_prompt("t=1 a at (2,3)", None, "formats")
    assert "Example 3" in p and "Example 4" in p and p.endswith("Text: t=1 a at (2,3)\n")
    assert p.index("Example 2") < p.index("Example 3") < p.index("Example 4") < p.rindex("Text:")
    assert p.startswith(RULES.split("Example 1")[0]) and "{text}" not in p
    for line in FORMAT_EXAMPLES.splitlines():
        if line.startswith('{"triples"'):
            assert parse_triples(line)


def test_update_registry():
    from experiments.translation.kg_lab import update_registry
    names = ["self", "unknown"]
    update_registry(names, [{"s": "Cup", "r": "on", "o": "table"}, {"s": "t", "r": "at", "o": "2,3"},
                            {"s": "self", "r": "energy", "o": 0.6}, {"s": "x", "r": "is", "o": "true"}])
    assert names == ["self", "table", "cup", "unknown"]


def test_optional_neg_prompt_and_grammar():
    import json
    from experiments.translation.kg_lab import GRAMMAR, GRAMMAR_OPT
    assert build_prompt("hi", None, "formats", "field") == build_prompt("hi", None, "formats")
    p = build_prompt("hi", None, "formats", "optional")
    assert '"neg": false' not in p and '"o": "true"' not in p
    assert '"o": "broken", "neg": true' in p and '"o": "locked", "neg": true' in p
    assert 'Otherwise leave "neg" out' in p
    for line in p.splitlines():
        if line.startswith('{"triples": [{'):
            json.loads(line)
    assert "bool" not in GRAMMAR_OPT and "bool" in GRAMMAR and "neg" in GRAMMAR_OPT


def test_parse_missing_neg():
    assert parse_triples('{"triples": [{"s": "a", "r": "is", "o": "b"}, {"s": "c", "r": "is", "o": "d", "neg": true}]}') == [
        {"s": "a", "r": "is", "o": "b"}, {"s": "c", "r": "is", "o": "d", "neg": True}]
