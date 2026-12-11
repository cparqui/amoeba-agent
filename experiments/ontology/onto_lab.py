"""Baseline runner for series e0.0.1: JSON triples extracted against a GIVEN ontology.

    python -m experiments.ontology.onto_lab --config CFG --model NAME --out DIR [--data data/e001] [...]

Reads only `id`, `text`, `ontology` and `split` from gold.jsonl (never the triples) and the relation lists
from ontologies.json. Writes in --out: `extractions.jsonl` (tune sentences), `extractions_holdout.jsonl`,
`raw.jsonl`, `prompt.txt`, `grammar_<ontology>.gbnf` for one example ontology.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from experiments.translation.backends import Client
from experiments.translation.run import Config, serving
from experiments.translation.syntax import strip_output

SYSTEM = "You turn sentences into knowledge-graph triples using a fixed list of relations. Reply with JSON only."

PROMPT = """Extract the facts stated in the sentence as triples (subject, relation, object).

Allowed relations, written "name (subject type -> object type)":
{relations}

Rules:
1. "r" must be one of the allowed relation names, copied exactly.
2. "s" and "o" are the names of things or values as written in the sentence.
3. Only facts the sentence states. Leave out anything it does not say.
{example}
Reply as {{"triples": [{{"s": ..., "r": ..., "o": ...}}, ...]}}

Sentence: {text}
"""

EXAMPLE = """
Example (relations: author (Book -> Person), publishedIn (Book -> Year))
Sentence: Dune was written by Frank Herbert in 1965.
{"triples": [{"s": "Dune", "r": "author", "o": "Frank Herbert"}, {"s": "Dune", "r": "publishedIn", "o": "1965"}]}
"""


def relation_lines(ont: dict) -> str:
    return "\n".join(f"- {r['pid']} ({r['domain']} -> {r['range']})" for r in ont["relations"])


def build_prompt(text: str, ont: dict, example: str = "none") -> str:
    return PROMPT.format(relations=relation_lines(ont), example=EXAMPLE if example == "one" else "", text=text)


def build_grammar(ont: dict) -> str:
    rels = " | ".join('"\\"' + r["pid"] + '\\""' for r in ont["relations"])
    return (
        'root ::= "{\\"triples\\": [" ws (triple (", " triple){0,11})? "]}"\n'
        'triple ::= "{\\"s\\": " str ", \\"r\\": " rel ", \\"o\\": " str "}" ws\n'
        f"rel ::= {rels}\n"
        'str ::= "\\"" [^"\\\\\\n]{1,60} "\\""\n'
        "ws ::= [ \\n]*\n"
    )


def parse_triples(raw: str) -> list[dict] | None:
    m = re.search(r"\{.*\}", strip_output(raw), flags=re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    items = data.get("triples") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None
    return [{k: str(t[k]) for k in ("s", "r", "o")} for t in items if isinstance(t, dict) and {"s", "r", "o"} <= set(t)]


def load_gold(data: Path) -> list[dict]:
    keep = ("id", "text", "ontology", "split")  # the triples are never read here
    return [{k: g[k] for k in keep} for g in map(json.loads, (data / "gold.jsonl").read_text().splitlines())]


async def run(ep, obs: list[dict], ontologies: dict, args) -> tuple[list[dict], list[dict]]:
    client, ext, raw = Client(ep), [], []
    grammars = {k: build_grammar(v) for k, v in ontologies.items()}
    try:
        for o in obs:
            ont = ontologies[o["ontology"]]
            c = await client.complete(
                SYSTEM, build_prompt(o["text"], ont, args.example),
                grammar=grammars[o["ontology"]] if args.decoding == "constrained" else None,
                temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed,
            )
            triples = parse_triples(c.text)
            ext.append({"obs_id": o["id"], "split": o["split"], "repeat": 0, "ok": triples is not None,
                        "triples": triples or []})
            raw.append({"obs_id": o["id"], "split": o["split"], "raw": c.text, "latency_s": c.latency_s,
                        "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens})
    finally:
        await client.aclose()
    return ext, raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", type=Path, default=Path("data/e001"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--decoding", choices=["free", "constrained"], default="constrained")
    ap.add_argument("--example", choices=["none", "one"], default="none")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--limit", type=int, default=None, help="only the first N sentences per split (smoke test)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    ontologies = json.loads((args.data / "ontologies.json").read_text())
    gold = load_gold(args.data)
    obs = [g for s in ("tune", "holdout") for g in [x for x in gold if x["split"] == s][: args.limit]]
    args.out.mkdir(parents=True, exist_ok=True)
    first = next(iter(ontologies))
    (args.out / "prompt.txt").write_text(
        f"[system]\n{SYSTEM}\n\n[user, for ontology {first}]\n{build_prompt('{text}', ontologies[first], args.example)}")
    (args.out / f"grammar_{first}.gbnf").write_text(build_grammar(ontologies[first]))
    with serving(cfg.endpoint(args.model), args.out) as (ep, _):
        ext, raw = asyncio.run(run(ep, obs, ontologies, args))
    for name, split in (("extractions.jsonl", "tune"), ("extractions_holdout.jsonl", "holdout")):
        (args.out / name).write_text("".join(json.dumps(e) + "\n" for e in ext if e["split"] == split))
    (args.out / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    print(f"{len(ext)} extractions, parse rate {sum(e['ok'] for e in ext) / max(len(ext), 1):.2f}")


if __name__ == "__main__":
    main()
