"""Free-form relation extraction: no grammar, no syntax rules.

    python -m experiments.translation.freeform_lab CONFIG OUT MODEL [MODEL ...]
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from . import prompts
from .backends import Client
from .run import Config, _correct, load_jsonl, serving
from .syntax import strip_output

PROMPTS = {
    "plain": "List all the relationships in this text.\n\nText: {text}",
    "graph": "Extract a knowledge graph from this text. List every entity and every relationship "
             "between them. Include properties, times, places, negations and uncertainty.\n\nText: {text}",
    "triples": "List every fact stated in this text, one per line, as: subject | relation | object. "
               "Add nothing that is not in the text.\n\nText: {text}",
}


async def ask(client, system, user, max_tokens):
    c = await client.complete(system, user, temperature=0.0, max_tokens=max_tokens, seed=1234)
    return strip_output(c.text)


async def extract(ep, observations, max_tokens):
    client = Client(ep)
    try:
        return [{"model": ep.name, "prompt": p, "obs_id": o["id"], "text": o["content"],
                 "output": await ask(client, "You are a helpful assistant.", t.format(text=o["content"]), max_tokens)}
                for p, t in PROMPTS.items() for o in observations]
    finally:
        await client.aclose()


async def judge(ep, observations, rows):
    client, out = Client(ep), []
    obs = {o["id"]: o for o in observations}
    try:
        for r in rows:
            for q in obs[r["obs_id"]]["qa"]:
                user = prompts.JUDGE_USER.format(info=r["output"] or "(nothing)", question=q["q"])
                ans = await ask(client, prompts.JUDGE_SYSTEM, user, 2048)
                out.append({"model": r["model"], "prompt": r["prompt"], "obs_id": r["obs_id"],
                            "question": q["q"], "answer": ans, "correct": _correct(ans, q["a"])})
    finally:
        await client.aclose()
    return out


def main() -> None:
    cfg, out, models = Config.load(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    observations = load_jsonl(cfg.data)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in models:
        with serving(cfg.endpoint(name), out) as (ep, _):
            rows += asyncio.run(extract(ep, observations, 600))
        (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with serving(cfg.endpoint(cfg.judge), out) as (ep, _):
        judged = asyncio.run(judge(ep, observations, rows))
    (out / "judge.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged))
    md = ["# Free-form extraction"]
    for o in observations:
        md.append(f"\n## {o['id']}: {o['content']}")
        md += [f"\n**{r['model']} / {r['prompt']}**\n```\n{r['output']}\n```" for r in rows if r["obs_id"] == o["id"]]
    (out / "examples.md").write_text("\n".join(md) + "\n")
    for m in models:
        for p in PROMPTS:
            v = [j["correct"] for j in judged if (j["model"], j["prompt"]) == (m, p)]
            words = [len(r["output"].split()) for r in rows if (r["model"], r["prompt"]) == (m, p)]
            print(m, p, f"fidelity={sum(v) / len(v):.2f} n={len(v)} mean_words={sum(words) / len(words):.0f}")


if __name__ == "__main__":
    main()
