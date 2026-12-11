"""Prompt lab: one model, s-expressions, relation-schema prompts.

    python -m experiments.translation.prompt_lab CONFIG --model gemma3-1b --out DIR

Variants: `current` (the E0.0 prompt, as a baseline), `schema` (S-expressions plus
a schema for relations), `example` (schema plus one example), `closed` (schema
with a fixed list of relation names, enforced by the grammar).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from . import metrics, prompts
from .backends import Client
from .run import Config, _correct, load_jsonl, serving, translate_record
from .syntax import SYNTAXES, strip_output

SYSTEM = """\
Rewrite the observation as S-expressions, one statement per line, following this schema.

statement = (relation arg)            ; a property: (open door)
          | (relation arg arg)        ; a link, subject first: (on book shelf)
          | (not statement)
          | (and statement statement)
          | (or statement statement)
arg       = name | number | statement
name      = lowercase_word            ; self means you; ? means a thing you cannot identify
{relations}
State every fact in the observation and nothing else. Use a known name when it means the same thing."""
OPEN = "relation  = lowercase_word"
RELATIONS = ("is", "has", "at", "on", "in", "near", "direction", "distance", "color", "value", "time",
             "moves", "touches", "causes", "becomes", "certainty", "source", "part_of")
CLOSED = "relation  = " + " | ".join(RELATIONS)
EXAMPLE = """

Observation: A grey stone is not hot.
(color stone grey)
(not (hot stone))"""


def grammar_for(variant: str) -> str:
    rel = " | ".join(f'"{r}"' for r in RELATIONS) if variant == "closed" else "name"
    return "\n".join([
        r'''root ::= stmt ("\n" stmt){0,11} "\n"?''',
        r'''stmt ::= "(not " stmt ")" | "(and " stmt " " stmt ")" | "(or " stmt " " stmt ")" | "(" rel " " arg (" " arg)? ")"''',
        r'''arg  ::= name | "?" | "-"? [0-9]{1,6} ("." [0-9]{1,3})? | stmt''',
        r'''name ::= [a-z] [a-z0-9_]{0,31}''',
        f"rel  ::= {rel}",
    ])


async def translate(ep, cfg, variant, observations, repeat):
    client, rows = Client(ep), []
    syn, known = SYNTAXES["sexpr"], []
    try:
        for idx, obs in enumerate(observations):
            if variant == "current":
                system = prompts.perceive_system(syn)
                user = prompts.perceive_user(obs["content"], known[-cfg.lexicon_cap :])
                grammar = syn.grammar
            else:
                system = SYSTEM.format(relations=CLOSED if variant == "closed" else OPEN)
                system += EXAMPLE if variant == "example" else ""
                names = ", ".join(known[-cfg.lexicon_cap :]) or "(none)"
                user = f"Known names: {names}\nObservation: {obs['content']}"
                grammar = grammar_for(variant)
            c = await client.complete(system, user, grammar=grammar, temperature=cfg.temperature,
                                      max_tokens=cfg.max_tokens, seed=(cfg.seed or 0) + repeat)
            output = strip_output(c.text)
            named = output if variant == "current" else re.sub(r"\?(?=[ )])", "?x", output)
            rec = translate_record("sexpr", named)
            used = [*rec["preds"], *rec["ents"]]
            new = [s for s in used if s not in known]
            reused = [s for s in used if s in known]
            known += dict.fromkeys(new)
            rows.append({"model": ep.name, "syntax": "sexpr", "lexicon": variant, "decoding": "constrained",
                         "repeat": repeat, "idx": idx, "obs_id": obs["id"], "group": obs.get("group"),
                         "novel": bool(obs.get("novel")), "latency_s": c.latency_s,
                         "completion_tokens": c.completion_tokens, "output": output, "named": named,
                         **rec, "reused": reused, "new": new,
                         "lexicon_after": len(known)})
    finally:
        await client.aclose()
    return rows


async def judge(ep, observations, records):
    client, rows = Client(ep), []
    obs = {o["id"]: o for o in observations}
    try:
        for r in records:
            for q in obs[r["obs_id"]]["qa"]:
                c = await client.complete(
                    prompts.JUDGE_SYSTEM,
                    prompts.JUDGE_USER.format(info=r["named"] or "(nothing)", question=q["q"]),
                    temperature=0.0, max_tokens=1024,
                )
                ans = strip_output(c.text)
                rows.append({**{k: r[k] for k in (*metrics.CONDITION_KEYS, "repeat", "obs_id")}, "source": "expr",
                             "question": q["q"], "answer": ans, "correct": _correct(ans, q["a"])})
    finally:
        await client.aclose()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--model", default="gemma3-1b")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    cfg = Config.load(args.config)
    observations = load_jsonl(cfg.data)
    args.out.mkdir(parents=True, exist_ok=True)
    with serving(cfg.endpoint(args.model), args.out) as (ep, _):
        records = [r for v in ("current", "schema", "example", "closed") for rep in range(cfg.repeats)
                   for r in asyncio.run(translate(ep, cfg, v, observations, rep))]
    (args.out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    with serving(cfg.endpoint(cfg.judge), args.out) as (ep, _):
        judged = asyncio.run(judge(ep, observations, records))
    (args.out / "judge.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged))
    for row in metrics.summarize(records, judged):
        keys = ("parse_rate", "consistency", "pred_consistency", "stability", "fidelity", "completion_tokens")
        print(row["lexicon"], {k: metrics.fmt(row[k]) for k in keys})
    for r in records:
        if r["repeat"] == 0 and r["obs_id"] in ("o02", "o03", "o07", "o10", "o18", "o32"):
            print(r["lexicon"], r["obs_id"], "|", " ".join(r["output"].split())[:170])


if __name__ == "__main__":
    main()
