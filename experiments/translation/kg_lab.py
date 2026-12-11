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


def build_prompt(text: str) -> str:
    return RULES.replace("{text}", text)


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
    try:
        for o in obs:
            for r in range(args.repeats):
                c = await client.complete(
                    SYSTEM, build_prompt(o["text"]),
                    grammar=GRAMMAR if args.decoding == "constrained" else None,
                    temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed + r,
                )
                triples = parse_triples(c.text)
                ext.append({"obs_id": o["id"], "repeat": r, "ok": triples is not None, "triples": triples or []})
                raw.append({"obs_id": o["id"], "repeat": r, "split": o["split"], "prompt_variant": "r01-json-rules",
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
    ap.add_argument("--limit", type=int, default=None, help="only the first N observations (smoke test)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    obs = load_observations(args.gold)[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "prompt.txt").write_text(f"[system]\n{SYSTEM}\n\n[user]\n{RULES}\n[grammar]\n{GRAMMAR}")
    (args.out / "grammar.gbnf").write_text(GRAMMAR)
    with serving(cfg.endpoint(args.model), args.out) as (ep, _):
        ext, raw = asyncio.run(run(ep, obs, args))
    (args.out / "extractions.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ext))
    (args.out / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    print(f"{len(ext)} extractions, parse rate {sum(e['ok'] for e in ext) / max(len(ext), 1):.2f}")


if __name__ == "__main__":
    main()
