"""Download Text2KGBench (DBpedia-WebNLG part) and build the E0.0.1 gold file.

    python -m experiments.ontology.fetch [--out data/e001]

Text2KGBench (Mihindukulasooriya et al., ISWC 2023, https://zenodo.org/records/7916716) is released under
CC BY(-SA) 4.0; its DBpedia-WebNLG sentences come from WebNLG 3.0 (CC BY-NC-SA 4.0). The data is therefore
fetched at build time into a git-ignored folder and never committed. What IS committed is
`data.sha256` (next to the scorer), so the scorer can check that the gold file is the expected one.

Writes in --out:
  gold.jsonl       one line per sentence: id, text, ontology, split, triples [{s, r, o}]
  ontologies.json  {ontology_id: {title, relations: [{pid, domain, range}]}}
  data.sha256      sha256 of both files
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/7916716/files/Text2KGBench.zip/content"
PREFIX = "data/dbpedia_webnlg/"

# Whole ontologies (categories) held out, so the held-out split tests unseen categories.
HOLDOUT = ("food", "monument", "university", "writtenwork", "city")
PER_ONTOLOGY = {"tune": 14, "holdout": 16}


def build(zf: zipfile.ZipFile) -> tuple[list[dict], dict]:
    names = set(zf.namelist())
    ontologies, gold = {}, []
    for name in sorted(n for n in names if n.startswith(PREFIX + "ontologies/") and n.endswith(".json")):
        o = json.loads(zf.read(name))
        oid = o["id"]
        ontologies[oid] = {
            "title": o["title"],
            "relations": [{"pid": r["pid"], "domain": r["domain"], "range": r["range"]} for r in o["relations"]],
        }
        gt = PREFIX + f"ground_truth/{oid}_ground_truth.jsonl"
        split = "holdout" if any(h in oid for h in HOLDOUT) else "tune"
        # The first sentences of each ontology are consecutive, so they share many facts: that is what
        # the consistency metric needs. The rest of Text2KGBench is left out to keep a round to minutes.
        rows = [json.loads(line) for line in zf.read(gt).decode().splitlines()][: PER_ONTOLOGY[split]]
        for rec in rows:
            gold.append({
                "id": rec["id"], "text": rec["sent"], "ontology": oid, "split": split,
                "triples": [{"s": t["sub"], "r": t["rel"], "o": t["obj"]} for t in rec["triples"]],
            })
    return gold, ontologies


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/e001"))
    args = ap.parse_args()
    with urllib.request.urlopen(URL, timeout=120) as r:  # noqa: S310 (fixed https URL)
        zf = zipfile.ZipFile(io.BytesIO(r.read()))  # read members by name; nothing is extracted to disk
    gold, ontologies = build(zf)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gold.jsonl").write_text("".join(json.dumps(g, sort_keys=True) + "\n" for g in gold))
    (args.out / "ontologies.json").write_text(json.dumps(ontologies, indent=1, sort_keys=True))
    sums = "".join(
        f"{hashlib.sha256((args.out / f).read_bytes()).hexdigest()}  {f}\n" for f in ("gold.jsonl", "ontologies.json")
    )
    (args.out / "data.sha256").write_text(sums)
    by = {s: sum(g["split"] == s for g in gold) for s in ("tune", "holdout")}
    print(f"{len(gold)} sentences ({by}), {len(ontologies)} ontologies")


if __name__ == "__main__":
    main()
