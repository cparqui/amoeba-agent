# e0 gold data and scorer (DRAFT, needs owner review)

Nothing here is edited by the workflow's agents. The driver hashes this folder and stops if it changes.

| File | What it is |
|---|---|
| `gold.yaml` | The correct graph for each observation: 32 in the `tune` split, 12 in `holdout` |
| `aliases.yaml` | Which names count as the same thing (entities, relations, values) |
| `score.py` | Scores a round's extractions against the gold. No model is called |

## Input a round must produce

`extractions.jsonl`, one line per observation per repeat:

```json
{"obs_id": "o03", "repeat": 0, "ok": true,
 "triples": [{"s": "cup", "r": "on", "o": "table"}, {"s": "door", "r": "open", "o": "x", "neg": true}]}
```

An identity statement is a triple whose relation is one of the `identity` names in `aliases.yaml`
(`same_as`, `also_called`, ...). `ok: false` means the output could not be turned into triples.

## Running it

```
uv run python workflows/experiment/series/e0/protected/score.py --split tune  <round_dir>
uv run python workflows/experiment/series/e0/protected/score.py --split holdout <round_dir>
```

To let the workflow use it, set in `goals.yaml`:

```yaml
scorer:
  tune_cmd: "uv run python workflows/experiment/series/e0/protected/score.py --split tune {round_dir}"
  holdout_cmd: "uv run python workflows/experiment/series/e0/protected/score.py --split holdout {round_dir}"
```

## How matching works

A triple matches a gold fact if, after normalisation, they agree on subject, relation class and
object (and on polarity). Normalisation: case, articles, separators, numbers and coordinates
(`(+2, 0)` = `2,0`), entity aliases (`red cup` = `cup`), relation aliases (`is on` is not listed,
`sits_on` is), inverse relations (`caused_by`), symmetric relations (`adjacent_to`), and
`(door, open, false)` = `not (door is open)`. Subjects of `at_time` are ignored.

## Known limits

- Qualifiers (probably, confidence, source) are not scored.
- Each fact has a fixed spelling plus listed alternatives. A correct triple that nobody listed
  counts as wrong, so read `score_detail_*.jsonl` after a run to find aliases worth adding.
- The `attr` class is broad (`is`, `has_property`, `color`, ...) so that `(cup, color, red)` and
  `(cup, is, red)` both match. This flatters precision slightly.
- 32 + 12 observations is small. Paraphrase groups are `group:` in `gold.yaml`.
- Draft baseline: gemma3-1b's free-form triples (E0.0 pilot) score precision 0.13, recall 0.08,
  consistency 0.02, compactness 0.29 on the tune split.
