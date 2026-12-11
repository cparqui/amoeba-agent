#!/usr/bin/env python3
"""Scorer for series e0: knowledge-graph quality against gold graphs. No model is used.

    python workflows/experiment/series/e0/protected/score.py [--split tune|holdout] ROUND_DIR

Reads ROUND_DIR/extractions.jsonl, one line per observation per repeat:
    {"obs_id": "o03", "repeat": 0, "ok": true,
     "triples": [{"s": "cup", "r": "on", "o": "table", "neg": false}, ...]}
`ok` is false when the output could not be turned into triples (it then counts as empty).
Writes ROUND_DIR/metrics.json and ROUND_DIR/score_detail.jsonl (per-triple verdicts).

Metrics
  precision    extracted triples that match a gold fact (optional facts count as right)
  recall       required gold facts that were extracted
  consistency  mean pairwise overlap of the graphs for paraphrases of one fact
  identity_*   same thing under different names is joined by an identity triple
  compactness  gold entities / entity nodes the model used, after merging (1 = no extras)
  parse_rate   outputs usable as triples
Not scored yet: qualifiers (probably, confidence, source), which need their own gold format.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ARTICLES = ("the_", "a_", "an_")
BOOLS_TRUE, BOOLS_FALSE = {"true", "yes"}, {"false", "no", "0", "none"}
COORD = re.compile(r"^\(?\s*\+?(-?\d+)\s*,\s*\+?(-?\d+)\s*\)?$")
UNKNOWN = "unknown"
UNKNOWN_NAMES = {"unknown", "unidentified", "unknown_object", "unknown_thing", "something", "unfamiliar_shape"}


# ---- names ----------------------------------------------------------------------------


def raw_name(x) -> str:
    """Case, article, separator and number normalisation; no alias lookup."""
    if isinstance(x, bool):
        return "true" if x else "false"
    s = str(x).strip().strip("\"'").lower()
    if s.startswith("?") or re.sub(r"[\s\-]+", "_", s) in UNKNOWN_NAMES:
        return UNKNOWN
    if m := COORD.match(s):
        return f"{m[1]},{m[2]}"
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        pass
    s = re.sub(r"[\s\-]+", "_", s)
    for a in ARTICLES:
        if s.startswith(a):
            s = s[len(a):]
    return s.strip("_.,;:") if not re.match(r"^\d+:\d+", s) else s


class Aliases:
    def __init__(self, path: Path = HERE / "aliases.yaml"):
        d = yaml.safe_load(path.read_text())
        self.entity = {raw_name(a): c for c, al in d["entities"].items() for a in al}
        self.value = {raw_name(a): raw_name(c) for c, al in d["values"].items() for a in al}
        self.rel = {raw_name(a): c for c, al in d["relations"].items() for a in al}
        self.inverse = {raw_name(k): v for k, v in d["inverse"].items()}
        self.symmetric = set(d["symmetric"])
        self.subject_free = set(d["subject_insensitive"])
        self.identity = {raw_name(a) for a in d["identity"]}
        self.value_rel = set(d["value_relations"])

    def canon_name(self, raw: str) -> str:
        return self.entity.get(raw) or self.value.get(raw) or raw

    def is_literal(self, raw: str) -> bool:
        return bool(re.match(r"^-?\d", raw)) or raw in self.value or raw in ("true", "false")

    def key(self, s, r, o, neg=False):
        """Canonical form of a triple, or ("identity", s, o) for identity statements."""
        s, r, o = raw_name(s), raw_name(r), raw_name(o)
        if r in self.identity:
            return ("identity", self.canon_name(s), self.canon_name(o))
        if r in self.inverse:
            r, s, o = self.inverse[r], o, s
        cls = self.rel.get(r)
        if cls is None and o in BOOLS_TRUE | BOOLS_FALSE:  # (door, open, false) -> not (door is open)
            neg ^= o in BOOLS_FALSE
            cls, o, r = "attr", r, "attr"
        cls = cls or r
        s, o = self.canon_name(s), self.canon_name(o)
        if cls in self.symmetric and o < s:
            s, o = o, s
        if cls in self.subject_free:
            s = "*"
        return (s, cls, o, bool(neg))


# ---- gold -----------------------------------------------------------------------------


def _fix_bool(x, pos):
    return ("on" if pos == 1 else "true") if x is True else ("off" if pos == 1 else "false") if x is False else x


def load_gold(al: Aliases, split: str | None, path: Path = HERE / "gold.yaml") -> dict[str, dict]:
    out = {}
    for item in yaml.safe_load(path.read_text()):
        if split and item["split"] != split:
            continue
        facts = []
        for f in item["facts"]:
            spec = f if isinstance(f, dict) else {"f": f}
            variants = [spec["f"], *spec.get("alts", [])]
            keys = set()
            for v in variants:
                v = [_fix_bool(x, i) for i, x in enumerate(v)]
                keys.add(al.key(v[0], v[1], v[2], len(v) > 3 and v[3] == "neg"))
            facts.append({"keys": keys, "req": spec.get("req", True), "identity": bool(spec.get("identity"))})
        out[item["id"]] = {**item, "facts": facts}
    return out


# ---- scoring --------------------------------------------------------------------------


def triple_keys(al: Aliases, triples) -> list[tuple]:
    return [al.key(t["s"], t["r"], t["o"], t.get("neg", False)) for t in triples]


def score(extractions: list[dict], gold: dict[str, dict], al: Aliases) -> tuple[dict, list[dict]]:
    by_rep: dict[int, dict[str, dict]] = defaultdict(dict)
    for e in extractions:
        if e["obs_id"] in gold:
            by_rep[e["repeat"]][e["obs_id"]] = e
    detail, per_rep = [], []
    for rep, rows in sorted(by_rep.items()):
        right = wrong = hit = need = 0
        nodes, links, id_triples = set(), [], []
        for oid, g in gold.items():
            e = rows.get(oid, {"ok": False, "triples": []})
            trs = e["triples"] if e.get("ok", True) else []
            keys = triple_keys(al, trs)
            plain = [(t, k) for t, k in zip(trs, keys) if k[0] != "identity"]
            accepted = set().union(*(f["keys"] for f in g["facts"] if not f["identity"])) if g["facts"] else set()
            for t, k in plain:
                ok = k in accepted or (k[0] == UNKNOWN and any(k[1:] == a[1:] and a[0] == UNKNOWN for a in accepted))
                right, wrong = right + ok, wrong + (not ok)
                detail.append({"rep": rep, "obs": oid, "triple": [t["s"], t["r"], t["o"]], "neg": t.get("neg", False),
                               "key": list(map(str, k)), "match": ok})
            seen = {k for _, k in plain}
            for f in g["facts"]:
                if f["req"] and not f["identity"]:
                    need += 1
                    hit += any(k in seen for k in f["keys"])
            for t in trs:
                if al.key(t["s"], t["r"], t["o"])[0] == "identity":
                    links.append((raw_name(t["s"]), raw_name(t["o"])))
                    continue
                cls = al.key(t["s"], t["r"], t["o"])[1]
                for x in ((t["s"],) if cls in al.value_rel else (t["s"], t["o"])):
                    n = raw_name(x)
                    if n != UNKNOWN and not al.is_literal(n):
                        nodes.add(n)
        # Nodes: subjects, and objects of relations that link things (not attribute values).
        p = {n: n for n in nodes | {a for l in links for a in l}}

        def find(x):
            while p[x] != x:
                p[x] = p[p[x]]
                x = p[x]
            return x

        for a, b in links:
            p[find(a)] = find(b)
        gold_of = {n: al.entity.get(n) for n in p}
        by_ent: dict[str, set] = defaultdict(set)
        for n, ent in gold_of.items():
            if ent:
                by_ent[ent].add(n)
        dups = [names for names in by_ent.values() if len(names) > 1]
        id_rec = statistics.fmean(len({find(n) for n in names}) == 1 for names in dups) if dups else 1.0
        id_ok = [bool(gold_of.get(a)) and gold_of.get(a) == gold_of.get(b) for a, b in links]
        id_prec = sum(id_ok) / len(id_ok) if id_ok else 1.0
        comps = len({find(n) for n in p if n in nodes or any(n in l for l in links)})
        per_rep.append({
            "precision": right / (right + wrong) if right + wrong else 0.0,
            "recall": hit / need if need else 0.0,
            "consistency": _consistency(rows, gold, al),
            "identity_precision": id_prec, "identity_recall": id_rec,
            "identity_f1": 2 * id_prec * id_rec / (id_prec + id_rec) if id_prec + id_rec else 0.0,
            "compactness": min(1.0, len(by_ent) / comps) if comps else 0.0,
            "parse_rate": sum(bool(rows.get(o, {}).get("ok", False)) for o in gold) / len(gold),
        })
    metrics = {k: round(statistics.fmean(r[k] for r in per_rep), 4) for k in per_rep[0]} if per_rep else {}
    metrics.update(n_obs=len(gold), n_repeats=len(per_rep))
    return metrics, detail


def _consistency(rows: dict[str, dict], gold: dict[str, dict], al: Aliases) -> float:
    """Paraphrases of one fact should give the same graph.

    Within a group, only the gold facts shared by every member are compared (members also
    carry facts of their own, like times). Triples that match no gold fact count as
    disagreement; triples that match a non-shared gold fact are ignored.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for oid, g in gold.items():
        if g.get("group"):
            groups[g["group"]].append(oid)
    sims = []
    for members in groups.values():
        ref = [f for f in gold[members[0]]["facts"] if not f["identity"]]
        core = [f for f in ref if f["req"] and all(
            any(f["keys"] & h["keys"] for h in gold[m]["facts"] if h["req"]) for m in members)]
        if not core:
            continue

        def view(oid):
            e = rows.get(oid, {"ok": False, "triples": []})
            out = set()
            for k in triple_keys(al, e["triples"] if e.get("ok", True) else []):
                hit = next((i for i, f in enumerate(core) if k in f["keys"]), None)
                if hit is not None:
                    out.add(("core", hit))
                elif not any(k in f["keys"] for f in gold[oid]["facts"]):
                    out.add(("junk", k))
            return out

        views = [view(m) for m in members]
        sims += [len(a & b) / len(a | b) if a | b else 0.0 for a, b in itertools.combinations(views, 2)]
    return statistics.fmean(sims) if sims else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("round_dir", type=Path)
    ap.add_argument("--split", default="tune", choices=["tune", "holdout"])
    ap.add_argument("--extractions", type=Path)
    a = ap.parse_args()
    src = a.extractions or a.round_dir / "extractions.jsonl"
    al = Aliases()
    extractions = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    metrics, detail = score(extractions, load_gold(al, a.split), al)
    out = "metrics.json" if a.split == "tune" else "metrics_holdout.json"
    (a.round_dir / out).write_text(json.dumps(metrics, indent=2) + "\n")
    (a.round_dir / f"score_detail_{a.split}.jsonl").write_text("".join(json.dumps(d) + "\n" for d in detail))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
