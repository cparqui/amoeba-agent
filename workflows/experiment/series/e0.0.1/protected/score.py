"""Scorer for series e0.0.1 (knowledge-graph construction with a given ontology). No model is called.

    python score.py --split tune|holdout ROUND_DIR [--data data/e001]

Reads ROUND_DIR/extractions.jsonl (tune) or extractions_holdout.jsonl (holdout), one line per sentence:
    {"obs_id": "ont_1_university_test_3", "repeat": 0, "ok": true,
     "triples": [{"s": "Alan Bean", "r": "birthPlace", "o": "Wheeler, Texas"}]}
Writes ROUND_DIR/metrics.json (tune) or metrics_holdout.json (holdout), and score_detail_tune.jsonl (tune only).

Metrics (micro-averaged over the split's sentences, repeat 0):
  precision    extracted triples that match a gold triple of the same sentence
  recall       gold triples matched by an extracted triple
  conformance  extracted triples whose relation is in the sentence's ontology
  grounding    extracted entities whose words all occur in the sentence (not invented)
  consistency  facts that occur in two or more sentences: found in all of them / found in any of them
  parse_rate   sentences with usable output

Matching: relation names must be identical (case-insensitive). Entities match after normalisation (case,
accents, punctuation, "_", a "(disambiguation)" suffix) when equal or when one's words are all inside the
other's ("Wheeler" vs "Wheeler, Texas").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]


def norm(x) -> str:
    s = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"_?\([^)]*\)\s*$", "", s.strip().strip('"'))  # "Arion_(comicsCharacter)" -> "arion"
    s = re.sub(r"[^a-z0-9 ]+", " ", s.replace("_", " "))
    s = re.sub(r"^(the|a|an) ", "", " ".join(s.split()))
    return s


def same_entity(a: str, b: str) -> bool:
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ta, tb = set(na.split()), set(nb.split())
    return ta <= tb or tb <= ta


def same_triple(e: dict, g: dict) -> bool:
    return (str(e["r"]).lower() == g["r"].lower() and same_entity(e["s"], g["s"]) and same_entity(e["o"], g["o"]))


def grounded(entity, text: str) -> bool:
    words = norm(entity).split()
    return bool(words) and all(w in set(norm(text).split()) for w in words)


def score(gold: list[dict], ontologies: dict, extractions: list[dict]) -> tuple[dict, list[dict]]:
    ext = {e["obs_id"]: e for e in extractions if e.get("repeat", 0) == 0}
    n_ext = n_ext_ok = n_conf = n_ent = n_ground = n_gold = n_found = parse_ok = 0
    detail = []
    fact_hits: dict[tuple, list[bool]] = defaultdict(list)
    for g in gold:
        e = ext.get(g["id"], {"ok": False, "triples": []})
        parse_ok += bool(e["ok"])
        triples = [t for t in e["triples"] if {"s", "r", "o"} <= set(t)] if e["ok"] else []
        pids = {r["pid"].lower() for r in ontologies[g["ontology"]]["relations"]}
        right = [any(same_triple(t, gt) for gt in g["triples"]) for t in triples]
        found = [any(same_triple(t, gt) for t in triples) for gt in g["triples"]]
        n_ext += len(triples)
        n_ext_ok += sum(right)
        n_conf += sum(str(t["r"]).lower() in pids for t in triples)
        for t in triples:
            for k in ("s", "o"):
                n_ent += 1
                n_ground += grounded(t[k], g["text"])
        n_gold += len(g["triples"])
        n_found += sum(found)
        for gt, f in zip(g["triples"], found):
            fact_hits[(g["ontology"], norm(gt["s"]), gt["r"].lower(), norm(gt["o"]))].append(f)
        detail.append({"id": g["id"], "text": g["text"], "ok": bool(e["ok"]), "extracted": triples,
                       "wrong": [t for t, r in zip(triples, right) if not r],
                       "missed": [gt for gt, f in zip(g["triples"], found) if not f]})
    shared = [h for h in fact_hits.values() if len(h) >= 2 and any(h)]
    ratio = lambda a, b: round(a / b, 4) if b else 0.0  # noqa: E731
    metrics = {
        "precision": ratio(n_ext_ok, n_ext),
        "recall": ratio(n_found, n_gold),
        "conformance": ratio(n_conf, n_ext),
        "grounding": ratio(n_ground, n_ent),
        "consistency": ratio(sum(all(h) for h in shared), len(shared)),
        "parse_rate": ratio(parse_ok, len(gold)),
        "n_sentences": len(gold), "n_extracted": n_ext, "n_gold": n_gold, "n_shared_facts": len(shared),
    }
    return metrics, detail


def verify(data: Path) -> None:
    for line in (HERE / "data.sha256").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{data / name} does not match protected/data.sha256: run experiments.ontology.fetch again")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["tune", "holdout"], required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "e001")
    ap.add_argument("round_dir", type=Path)
    args = ap.parse_args()
    verify(args.data)
    gold = [g for g in map(json.loads, (args.data / "gold.jsonl").read_text().splitlines()) if g["split"] == args.split]
    ontologies = json.loads((args.data / "ontologies.json").read_text())
    src = "extractions.jsonl" if args.split == "tune" else "extractions_holdout.jsonl"
    extractions = [json.loads(line) for line in (args.round_dir / src).read_text().splitlines()]
    metrics, detail = score(gold, ontologies, extractions)
    out = "metrics.json" if args.split == "tune" else "metrics_holdout.json"
    (args.round_dir / out).write_text(json.dumps(metrics, indent=2))
    if args.split == "tune":  # no per-sentence detail for the held-out split: planners must not learn from it
        (args.round_dir / "score_detail_tune.jsonl").write_text("".join(json.dumps(d) + "\n" for d in detail))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
