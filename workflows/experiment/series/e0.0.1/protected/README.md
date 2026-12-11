# e0.0.1 scorer and data check (DRAFT, needs owner review)

Nothing here is edited by the workflow's agents. The driver hashes this folder and stops if it changes.

| File | What it is |
|---|---|
| `score.py` | Scores a round's extractions against Text2KGBench ground truth. No model is called |
| `data.sha256` | Checksums of `data/e001/gold.jsonl` and `ontologies.json`; `score.py` refuses to run if they differ |

## The data is not in git

Text2KGBench (CC BY-SA 4.0 licence file; Zenodo lists CC BY 4.0) is built on WebNLG 3.0 (CC BY-NC-SA 4.0), so
it is fetched, not committed. Build it once per checkout:

```
uv run python -m experiments.ontology.fetch      # writes data/e001/ (git-ignored)
```

This takes the first 14 sentences of each of 14 DBpedia-WebNLG ontologies as the `tune` split (196
sentences) and the first 16 of 5 whole ontologies (food, monument, university, writtenwork, city) as the
`holdout` split (80 sentences, categories never tuned on). Consecutive sentences share facts, which the
consistency metric needs. If the upstream data or the sampling changes, re-run fetch and update
`data.sha256` here by hand: that is a deliberate act of the owner.

## What a round must produce

`extractions.jsonl` for tune sentences and `extractions_holdout.jsonl` for held-out ones, one line each:

```json
{"obs_id": "ont_10_comicscharacter_test_1", "repeat": 0, "ok": true,
 "triples": [{"s": "Arion", "r": "creator", "o": "Paul Kupperberg"}]}
```

## Metrics

| Metric | Meaning |
|---|---|
| precision, recall | triple matches against the sentence's gold triples (same relation; subject and object equal after normalisation, or one's words contained in the other's) |
| conformance | extracted relations that are in the sentence's ontology |
| grounding | extracted entities whose words all occur in the sentence |
| consistency | facts found in two or more sentences: found in all of them / found in any of them |
| parse_rate | sentences with usable output |

## Known limits

- The gold lists the facts WebNLG's source triples hold. A true statement that is not in the gold counts as wrong.
- The entity match is lenient ("Wheeler" matches "Wheeler, Texas"); it can lift scores slightly.
- Object types are not checked, only the relation names.
- Held-out outputs are in the round folder, but the scorer writes no per-sentence held-out detail. Planners are told not to read held-out files; that is a rule, not a barrier.
- No identity metric yet: Text2KGBench has no entity registry or identity links. That needs the agent-domain set (next step).
