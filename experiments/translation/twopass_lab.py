"""Two-pass translation versus the one-pass s-expression prompt, both at temperature 0.

    python -m experiments.translation.twopass_lab CONFIG FREEFORM_DIR OUT [MODEL]

`one_pass` is the E0.0 prompt with an evolving lexicon. `two_pass` converts the saved
`triples` outputs of freeform_lab to s-expressions without seeing the original text.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from . import prompts
from .backends import Client
from .freeform_lab import ask, judge
from .run import Config, load_jsonl, serving, translate_record
from .syntax import SYNTAXES, strip_output

CONVERT = """\
Convert the list of facts into s-expressions, one per line: (relation subject object).
Keep every fact and every word that carries meaning. Add nothing.
Names are lowercase snake_case. Numbers are bare. Output only the s-expressions."""


async def translate(ep, cfg, observations, triples):
    client, syn, known, rows = Client(ep), SYNTAXES["sexpr"], [], []

    async def run(variant, obs, system, user):
        c = await client.complete(system, user, grammar=syn.grammar, temperature=0.0,
                                  max_tokens=cfg.max_tokens, seed=cfg.seed)
        rec = translate_record("sexpr", c.text)
        rows.append({"model": ep.name, "prompt": variant, "obs_id": obs["id"], "group": obs.get("group"),
                     "input": user, "output": strip_output(c.text), "ok": rec["ok"], "facts": rec["facts"]})
        return rec

    try:
        for o in observations:
            user = prompts.perceive_user(o["content"], known[-cfg.lexicon_cap :])
            rec = await run("one_pass", o, prompts.perceive_system(syn), user)
            known += [s for s in dict.fromkeys([*rec["preds"], *rec["ents"]]) if s not in known]
            await run("two_pass", o, CONVERT, triples[o["id"]])
    finally:
        await client.aclose()
    return rows


def main() -> None:
    cfg, free, out = Config.load(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    model = sys.argv[4] if len(sys.argv) > 4 else "gemma3-1b"
    observations = load_jsonl(cfg.data)
    triples = {r["obs_id"]: r["output"] for r in load_jsonl(free / "results.jsonl")
               if (r["model"], r["prompt"]) == (model, "triples")}
    out.mkdir(parents=True, exist_ok=True)
    with serving(cfg.endpoint(model), out) as (ep, _):
        rows = asyncio.run(translate(ep, cfg, observations, triples))
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with serving(cfg.endpoint(cfg.judge), out) as (ep, _):
        judged = asyncio.run(judge(ep, observations, rows))
    (out / "judge.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged))

    right = {}
    for v in ("one_pass", "two_pass"):
        recs = [r for r in rows if r["prompt"] == v]
        right[v] = [j["correct"] for j in judged if j["prompt"] == v]
        print(v, f"parse={sum(r['ok'] for r in recs) / len(recs):.2f} "
                 f"fidelity={sum(right[v]) / len(right[v]):.2f} n={len(right[v])}")
    pairs = list(zip(right["one_pass"], right["two_pass"]))
    print("only one_pass right", sum(a and not b for a, b in pairs),
          "only two_pass right", sum(b and not a for a, b in pairs))

    md = ["# One-pass versus two-pass"]
    for o in observations:
        md.append(f"\n## {o['id']}: {o['content']}\n\ntriples:\n```\n{triples[o['id']]}\n```")
        md += [f"\n{r['prompt']}:\n```\n{r['output']}\n```" for r in rows if r["obs_id"] == o["id"]]
    (out / "examples.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
