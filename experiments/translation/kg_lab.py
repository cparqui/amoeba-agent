"""Round-1 runner for series e0: JSON triples {s, r, o, neg} extracted under a GBNF grammar.

    python -m experiments.translation.kg_lab --config CFG --gold GOLD --model NAME --out DIR [...]

Reads only `id`, `text` and `split` from the gold file (never the facts). Writes, in --out:
`extractions.jsonl` (scorer format), `raw.jsonl`, `prompt.txt`, `grammar.gbnf`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

import yaml

from .backends import Client
from .run import Config, serving
from .syntax import strip_output

GRAMMAR = r'''root ::= "{\"triples\": [" ws (triple (", " triple){0,11})? "]}"
triple ::= "{\"s\": " str ", \"r\": " str ", \"o\": " val ", \"neg\": " bool "}" ws
val ::= str | num
str ::= "\"" [a-z0-9_.,:()+-]{1,40} "\""
num ::= "-"? [0-9]+ ("." [0-9]+)?
bool ::= "true" | "false"
ws ::= [ \n]*
'''

SYSTEM = "You turn short observations into knowledge-graph triples. Reply with JSON only."

RULES = """Write the facts stated in the text as JSON triples: {"triples": [{"s": ..., "r": ..., "o": ..., "neg": false}, ...]}

Rules:
1. One fact per triple. "s" and "o" are short names of things or values, lowercase, words joined with "_".
2. "r" is one short verb or preposition in snake_case (on, at, color, moved). It never contains the object.
3. Numbers and coordinates go in "o" as values (0.6, "2,3"). A time goes in a triple (event_or_subject, at_time, t).
4. Negation: keep the positive relation and set "neg": true.
5. If the text says two names are the same thing, add (name1, same_as, name2).
6. "you" and "self" are written "self". A thing that cannot be identified is "unknown".
7. Only facts stated in the text. Leave out qualifiers such as "probably".

Example 1
Text: At 5 the cat sat on the mat. The cat is grey.
{"triples": [{"s": "cat", "r": "on", "o": "mat", "neg": false}, {"s": "cat", "r": "at_time", "o": 5, "neg": false}, {"s": "cat", "r": "color", "o": "grey", "neg": false}]}

Example 2
Text: The lamp is not broken. The lamp is also called the light.
{"triples": [{"s": "lamp", "r": "broken", "o": "true", "neg": true}, {"s": "lamp", "r": "same_as", "o": "light", "neg": false}]}

Text: {text}
"""


FORMAT_EXAMPLES = """Example 3
Text: t=4 rover at (7,1). fuel=0.3.
{"triples": [{"s": "rover", "r": "at", "o": "7,1", "neg": false}, {"s": "rover", "r": "fuel", "o": 0.3, "neg": false}, {"s": "rover", "r": "at_time", "o": 4, "neg": false}]}

Example 4
Text: {"t": 3, "beacon": "active", "x": 8, "y": 1, "gate": {"locked": false}}
{"triples": [{"s": "beacon", "r": "is", "o": "active", "neg": false}, {"s": "beacon", "r": "at", "o": "8,1", "neg": false}, {"s": "beacon", "r": "at_time", "o": 3, "neg": false}, {"s": "gate", "r": "locked", "o": "true", "neg": true}]}

"""

GRAMMAR_OPT = GRAMMAR.replace(
    ' ", \\"neg\\": " bool ',
    ' (", \\"neg\\": true")? ',
).replace('bool ::= "true" | "false"\n', "")
assert GRAMMAR_OPT != GRAMMAR and "bool" not in GRAMMAR_OPT


def optional_neg(prompt: str) -> str:
    """Round-4 variant: `neg` only appears when true; negated examples use real objects."""
    for old, new in [
        ('"r": "broken", "o": "true", "neg": true', '"r": "is", "o": "broken", "neg": true'),
        ('"r": "locked", "o": "true", "neg": true', '"r": "is", "o": "locked", "neg": true'),
        (', "o": ..., "neg": false}', ', "o": ...}'),
        ('Negation: keep the positive relation and set "neg": true.',
         'Negation: only if the text says not, no or never, keep the positive relation and add "neg": true. Otherwise leave "neg" out.'),
    ]:
        assert old in prompt, old
        prompt = prompt.replace(old, new)
    return prompt.replace(', "neg": false', "")


GRAMMAR_CODE = GRAMMAR.replace(' ", \\"neg\\": " bool ', ' ').replace('bool ::= "true" | "false"\n', "")
assert "neg" not in GRAMMAR_CODE and "bool" not in GRAMMAR_CODE


def code_neg_prompt(prompt: str) -> str:
    """Round-5 variant: the model never sees `neg`; code adds negation afterwards."""
    prompt = optional_neg(prompt)
    old = [l for l in prompt.splitlines() if l.startswith("4. Negation")]
    assert old
    prompt = prompt.replace(old[0], '4. Negation: write only the positive fact. Never put not, no or never in "r" or "o".')
    assert prompt.count(', "neg": true') == 2
    return prompt.replace(', "neg": true', "")


_CUE = re.compile(r"\b(not|no|never)\b", re.I)
_SKIP = {"a", "an", "the", "be", "been"}
_WORD = re.compile(r"[A-Za-z0-9_]+")
_PREFIX = re.compile(r"^(not|no|never)_(.+)$")


def _false_keys(obj, acc: set[str]) -> set[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if v is False:
                acc.add(str(k).lower())
            _false_keys(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _false_keys(v, acc)
    return acc


def add_negation(text: str, triples: list[dict]) -> tuple[list[dict], list[dict]]:
    """Deterministic negation from the observation text only. Returns (triples, triples negated by code)."""
    triples = [dict(t) for t in triples]
    targets: set[str] = set()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, (dict, list)):
        targets = _false_keys(data, set())
        for t in triples:  # (s, key, "false") -> (s, is, key)
            if str(t["o"]).lower() == "false" and str(t["r"]).lower() in targets:
                t["r"], t["o"] = "is", t["r"]
    else:
        for m in _CUE.finditer(text):
            for w in _WORD.finditer(text, m.end()):
                if w.group().lower() not in _SKIP:
                    targets.add(w.group().lower())
                    break
    added = []
    for t in triples:
        hit = any(str(t[k]).lower() in targets for k in ("r", "o"))
        for k in ("r", "o"):
            m = _PREFIX.match(str(t[k]).lower())
            if m:
                t[k], hit = m.group(2), True
        if hit and not t.get("neg"):
            t["neg"] = True
            added.append(dict(t))
    return triples, added


NAMES_BLOCK = """Names already in the graph: {names}
If the text refers to one of these things, use exactly that name. If it calls a listed thing by a new name, use the listed name and add (new_name, same_as, listed_name).

"""

SEED_NAMES = ["self", "unknown"]
MAX_NAMES = 30


def build_prompt(text: str, names: list[str] | None = None, examples: str = "base", neg: str = "field") -> str:
    rules = RULES.replace("Text: {text}", FORMAT_EXAMPLES + "Text: {text}") if examples == "formats" else RULES
    block = NAMES_BLOCK.replace("{names}", ", ".join(names)) if names else ""
    out = rules.replace("Text: {text}", block + "Text: " + text)
    if neg == "code":
        return code_neg_prompt(out)
    return optional_neg(out) if neg == "optional" else out


_VALUE = re.compile(r"^-?[\d.,()\s]+$")


def update_registry(names: list[str], triples: list[dict]) -> list[str]:
    """Most-recent-first registry built only from the model's own triples (subjects, and string objects that are things)."""
    for t in triples:
        cands = [t["s"]]
        if isinstance(t["o"], str):
            cands.append(t["o"])
        for c in cands:
            c = c.strip().lower()
            if len(c) < 2 or c in ("true", "false") or _VALUE.match(c):
                continue
            if c in names:
                names.remove(c)
            names.insert(0, c)
    del names[MAX_NAMES:]
    return names


def parse_triples(raw: str) -> list[dict] | None:
    """Parse model output into scorer triples; None if it is not usable JSON."""
    txt = strip_output(raw)
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    items = data.get("triples") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None
    out = []
    for t in items:
        if not isinstance(t, dict) or not all(k in t for k in ("s", "r", "o")):
            continue
        tr = {"s": str(t["s"]), "r": str(t["r"]), "o": t["o"] if isinstance(t["o"], (int, float)) else str(t["o"])}
        if t.get("neg") is True:
            tr["neg"] = True
        out.append(tr)
    return out


def load_observations(gold: Path) -> list[dict]:
    return [{"id": g["id"], "text": g["text"], "split": g.get("split")} for g in yaml.safe_load(gold.read_text())]


async def run(ep, obs, args) -> tuple[list[dict], list[dict]]:
    client, ext, raw = Client(ep), [], []
    registry = list(SEED_NAMES)
    try:
        for o in obs:
            shown = list(registry) if args.names == "running" else None
            for r in range(args.repeats):
                c = await client.complete(
                    SYSTEM, build_prompt(o["text"], shown, args.examples, args.neg),
                    grammar={"optional": GRAMMAR_OPT, "code": GRAMMAR_CODE}.get(args.neg, GRAMMAR) if args.decoding == "constrained" else None,
                    temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed + r,
                )
                triples = parse_triples(c.text)
                neg_added = None
                if args.neg == "code" and triples is not None:
                    triples, neg_added = add_negation(o["text"], triples)
                if shown is not None and r == 0 and triples:
                    update_registry(registry, triples)
                ext.append({"obs_id": o["id"], "repeat": r, "ok": triples is not None, "triples": triples or []})
                raw.append({"obs_id": o["id"], "repeat": r, "split": o["split"], "prompt_variant": ("r02-names-running" if shown is not None else "r01-json-rules") + ("+formats" if args.examples == "formats" else "") + ("+negopt" if args.neg == "optional" else "") + ("+negcode" if args.neg == "code" else ""),
                            "neg_added": neg_added,
                            "names_shown": shown,
                            "raw": c.text, "latency_s": c.latency_s,
                            "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens})
    finally:
        await client.aclose()
    return ext, raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--decoding", choices=["free", "constrained"], default="constrained")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--names", choices=["none", "running"], default="none")
    ap.add_argument("--examples", choices=["base", "formats"], default="base")
    ap.add_argument("--neg", choices=["field", "optional", "code"], default="field")
    ap.add_argument("--limit", type=int, default=None, help="only the first N observations (smoke test)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    obs = load_observations(args.gold)[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    shown_prompt = build_prompt("{text}", SEED_NAMES if args.names == "running" else None, args.examples, args.neg)
    grammar = {"optional": GRAMMAR_OPT, "code": GRAMMAR_CODE}.get(args.neg, GRAMMAR)
    (args.out / "prompt.txt").write_text(f"[system]\n{SYSTEM}\n\n[user]\n{shown_prompt}\n[grammar]\n{grammar}")
    (args.out / "grammar.gbnf").write_text(grammar)
    with serving(cfg.endpoint(args.model), args.out) as (ep, _):
        ext, raw = asyncio.run(run(ep, obs, args))
    (args.out / "extractions.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ext))
    (args.out / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    print(f"{len(ext)} extractions, parse rate {sum(e['ok'] for e in ext) / max(len(ext), 1):.2f}")


if __name__ == "__main__":
    main()
