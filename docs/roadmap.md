# Roadmap

Build phases and research tracks for Amoeba. Each phase adds the code and environments needed to run a group of experiments from the research agenda. Experiment IDs start with their track: Track A experiments are `A<phase>.<n>` (A0.0, A1.4, …), Track B experiments are `B<n>` (B0, B1, …). Experiments may have a further level (A0.0.1, A0.0.2) for variants of one question. Track A IDs were previously written `E<phase>.<n>` with the same numbers; MLflow experiment names, run directories and `amoeba-lab` series keep their original lowercase names (`e0.0-translation`, `runs/e0.0`) so logged history stays continuous. the experiment workflow, its series (one per experiment, named the same), gold data, scorers and logbooks live in the separate `amoeba-lab` repository (https://github.com/cparqui/amoeba-lab), which depends on this one for the model backends in `experiments/translation/`.

Environments live under `environments/src/amoeba_environments/`.

## Tracks: Track B first

The target cell is [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model used for both surprise and Decide, a graph writer accepted by predictive gain, and an action renderer.

**Track B is the program's main line.** B0 passed in amoeba-lab (branch `exp/b0-s3`, `docs/logbook/b0-s3.md`: all thresholds met on the tuning split and the held-out split, latent S at 0.082 of the LM scorer's per-step cost), so a latent world model is the primary surprise substrate, and Track A experiments whose question is about scoring move onto it (A0.3, A0.5 report both scorers). The experiment-by-experiment mapping — which Track A experiments move, which stay, and which cannot be decided until a B gate passes — is in [reframe-review.md](reframe-review.md).

- **Track A: harness on off-the-shelf models.** Phases 0–5 below. Every stage is a prompted small language model and surprise comes from a base model's log-probabilities. It tests the loop, the relational world model and colonies without training anything, and it stays the carrier of world knowledge the latent cell does not have (see Risks in [custom-models-track.md](custom-models-track.md)). Track A experiments run on the harness; as each Track B gate passes, the corresponding experiments move onto the Track B model (A0.3 and A0.5 have already moved, on B0's evidence).
- **Track B: custom models.** Experiments B0–B7 in [custom-models-track.md](custom-models-track.md). It pretrains the encoder and world model, then distills the writer, and swaps each component into the harness through an existing interface (`Scorer`, Perceive, Model, Decide) only when its gate passes. B0 has passed; B2 is in progress; B3 is chartered; B1 and B4–B7 have not started.

The tracks meet in a **hybrid cell**: Track A's SLM proposes graph edits, Track B's world model scores them and drives Decide. Track A does not pause for Track B at any gate. Note that the model that passed B0 is not yet the JEPA encoder of the target architecture — see reframe-review.md, section 1.

| Track B experiment | Question | Gates | Runs alongside | Status |
|---|---|---|---|---|
| B0 | Is latent prediction error a usable surprise signal, cheaper than LM log-probs? (about 2 weeks) | Latent `Scorer` | A0.3, A0.5 | **passed** (`exp/b0-s3`) |
| B1 | Does a three-stream (audio, video, transcript) encoder learn aligned, predictive latents on consumer hardware? | Multisensory cells | Phase 1, A6.4 | not started |
| B2 | Can a decoder read s-expressions out of latents at A0.0.1 fidelity? | Latent Perceive | A0.0.1, A1.9 | in progress (`exp/b2`; round 1 proposed, not run) |
| B3 | Does the graph earn ΔS through the conditioning path? | Hybrid cell | A1.3 | chartered (`charter/b3`; awaiting gate review) |
| B4 | Does memory keep improving prediction as the graph grows around frozen weights? | Hybrid cell | A1.1, A1.2 | not started |
| B5 | Can a learned writer replace the SLM Model stage? | Latent Model stage | A6.5 | not started |
| B6 | Does latent Decide pass the behavior suite and escape the dark room? | Latent Decide | A2.1, A2.2, A1.4 | not started |
| B7 | Do cells trained apart agree up to a rotation, enabling latent cross-verification? | Latent consensus | A4.3, A4.4 | not started |

## Phase 0: Harness and baselines

*Track B is the main line (see above): B0 passed, so Phase 0 scoring experiments report both scorers, and as B3/B4/B6 gates pass the Phase 1–2 experiments move onto the Track B model (mapping in [reframe-review.md](reframe-review.md)). Phase 6 is shared: Track B delivers its models early when its gates pass.*

Get the loop running end to end and measure its cost before measuring learning.

**Deliverables**
- `experiments/translation/`: the standalone A0.0 runs (no harness) that test whether local models can turn observations into knowledge-graph triples, and set up the first local llama.cpp models. A0.0.1 gives the model an ontology and an entity registry; A0.0.2 leaves the vocabulary open. The first A0.0 run (s-expression syntax, open lexicon) is the baseline for both. Syntax is a measured factor in A0.0, not a Track A commitment: the harness uses JSON-schema output, and s-expressions belong to Track B's trained decoders unless an SLM is fine-tuned (see Structured outputs in [architecture.md](architecture.md))
- PMDA loop in `agent.py`: stages, SQLite store, k-hop retrieval, relation operations
- Scorer backed by a llama.cpp server (prompt log-probabilities), with content-token masking
- `server.py`, `client.py`, `cli.py` implemented
- Per-step logging: percept, relation operations, surprise report, per-stage latency and tokens
- Genome loading from YAML with a `default` program

- Benchmark harness: concurrent cells per machine, resident memory and disk size per cell

**Environments**
- `petri/`: a minimal grid world with energy, movement and eating, and one hidden rule. Exposes `H_true` for each observation.
- A null environment that replays a fixed observation stream, for repeatable benchmarks.
- Calibration streams: fully deterministic (`H_true = 0`) and fully random (known `H_true`).

Observations are stochastic, so raw surprise cannot reach zero: every learning result is reported as excess bits (S − `H_true`), which is why each environment must expose `H_true`.

**Exit criteria**
- A0.0.1 KG construction with a given ontology: a local model that is given the ontology (relation names, descriptions, argument types, synonyms) and a retrieved entity registry reconstructs the knowledge graph of a statement, with parse rate and ontology conformance ≥ 95%, precision and recall ≥ 0.8 and paraphrase consistency ≥ 0.8 on held-out text, or a decision to put a fine-tuned perceiver on the critical path. A0.0 fidelity is also the constraint against surprise-gaming: once scoring happens in the internal language (multimodal percepts are scored after Perceive translates them into the internal language), a cell could lower S by translating into bland, predictable expressions, so translation fidelity must hold alongside any drop in surprise
- A0.0.2 KG construction with an open vocabulary: the same task with no ontology, so the model invents relation names. Reported as the cost of open vocabulary against A0.0.1 (gaps in precision, recall and consistency, and whether the lexicon converges). No pass mark
- A0.1 Loop latency per stage: stable latency distributions; dominant stage identified
- A0.2 Throughput and per-stage routing: a default routing configuration recorded
- A0.3 Scoring cost versus generation cost: scoring under 20% of step time, reported for both the LM scorer and the latent scorer (B0 passed on the latter: 0.082 of the LM scorer's per-step cost on held-out streams, amoeba-lab `exp/b0-s3` `docs/logbook/b0-s3.md`)
- A0.4 Prompt ordering and cache reuse: an ordering and S_base sampling rate where ΔS costs under 25% extra
- A0.5 Scorer noise floor and calibration: scorer chosen between the LM and the latent scorer; noise well under 0.1 bits per token (the latent scorer has a measured noise floor: deterministic-stream mean S ≤ 0.1 × random-stream std S, B0 `noise_floor_ok`; both scorers are reported per the B0 gate)
- A0.6 World-model growth: sublinear growth with decay; context tokens plateau within budget
- A0.7 Memory footprint per cell: cost curve recorded for sizing Phase 3–5 populations

## Phase 1: Single-cell learning

**Deliverables**
- Surprise gating (learn / revise / knowledge / ignore) and edit acceptance on a replay window, with a held-out check and size penalty λ
- Per-relation credit from sampled leave-one-out scoring
- Relevance-weighted surprise with weights in the genome
- Ablation switches: no Model stage (PDA), full-history memory, summary memory
- Evaluation scripts: excess-bits curves, credit reports, graph-overlap comparison between cells
- Fidelity guard: A0.0-style fidelity scoring of Perceive's translations runs alongside surprise, so a fall in S from degenerate translations is detected

**Environments**
- Petri variants with 1, 3 and 5 hidden rules, conditional rules, and irreducibly random events
- Rule-change dish: rule A for the first half of life, rule B for the second, with A-probes
- Distractor dish: mostly energy-irrelevant observation content plus a few relevant cues

**Exit criteria**
- A1.1 Surprise curve with one hidden rule: S falls over the lifetime and the rule appears in the model
- A1.2 Excess bits toward zero: excess bits fall toward zero without going negative
- A1.3 Model value on low-surprise steps: ΔS positive on rule-governed low-surprise steps
- A1.4 PMDA versus alternatives at equal compute: PMDA beats PDA and summary memory (headline result)
- A1.5 Size penalty sweep: an intermediate λ minimizes held-out excess bits
- A1.6 Forgetting under rule change: the held-out check limits forgetting
- A1.7 Relevance-weighted versus uniform surprise: equal or higher fitness with a smaller model
- A1.8 Ontology divergence: similar excess bits across cells with low graph overlap
- A1.9 Ontology construction: starting from the seed ontology, a cell that proposes, merges and retires relations matches the knowledge-graph quality of a fixed hand-written ontology at equal ontology size (measured as precision and recall of its graph on held-out text, plus the precision of its synonym merges). Builds on A0.0.1

A1.1–A1.4 are the experiments Track B targets first: B3 (graph ΔS, A1.3) and B4 (memory around frozen weights, A1.1/A1.2) decide whether the hybrid cell becomes the default here. B3 is chartered in amoeba-lab (`charter/b3`) and not yet run; B4 has not started. Until the B3+B4 gate passes, these run on Track A (see [reframe-review.md](reframe-review.md), section 5).

## Phase 2: Lifetime learning and embodiment

**Deliverables**
- Curiosity term in Decide to avoid the dark-room problem
- Sleep phase: merge, decay, prune, and form relations about relations
- Third-party environment adapters and baselines (AriGraph-style memory, graph-exploration baseline)
- Minimal LoRA training script (peft) on a frozen 0.6–1B base, for A2.6

**Environments**
- Behavior-suite dishes: chemotaxis, avoidance, homeostasis, habituation, association, each with scripted-optimal and random reference policies
- Dark-room dish: a safe, unchanging corner and a riskier, food-rich open area
- Long-lifetime dishes with 3 or more rules for 50,000-step runs
- TextWorld adapter (comparison with AriGraph)
- ARC-AGI-3 adapter for the public games

**Exit criteria**
- A2.1 Amoeba behavior suite: criterion reached on all five; PMDA beats PDA on habituation and association
- A2.2 Dark room and curiosity: a positive curiosity weight maximizes fitness
- A2.3 Sleep consolidation: size stays bounded with no rise in excess bits
- A2.4 Second embodiment, text games versus AriGraph: PMDA matches or beats it at small model sizes
- A2.5 Third embodiment, ARC-AGI-3: more levels or fewer actions than the exploration-only baseline
- A2.6 Verified vs unverified consolidation (mini-replication of Buehler 2026): in the line world, LoRA on a frozen 0.6–1B base trained from world-verified transitions lowers held-out excess bits, training on the cell's own unverified outputs does not, and verified + replay limits forgetting

## Phase 3: Populations and variation

**Deliverables**
- Fission with asymmetric partition of the relation store
- Genome mutation operators: numeric perturbation, LLM prompt rewrites, model-routing swaps, evolvable mutation rate
- Horizontal transfer and recombination
- Archive with quality-diversity selection (MAP-Elites style)

**Environments**
- Population dish: many cells, shared resources, energy-gated division and death; stable and periodically changing variants; more than one way to survive
- Neighbor messaging within the population dish, for horizontal transfer

**Exit criteria**
- A3.1 Inheritance schemes: Weismannian, fission and Lamarckian compared; default chosen
- A3.2 Mutation operators and evolvable mutation rate: at least one operator gives sustained gains
- A3.3 Quality-diversity versus fitness-only selection: the archive preserves niches and recovers faster
- A3.4 Horizontal transfer: useful rules spread faster without harmful ones spreading unchecked

## Phase 4: Colonies

**Deliverables**
- Cell-to-cell messaging: local transport first, then Celluler over Pear/Holepunch
- Signal actions and morphogen-style broadcasts; shared colony energy
- Expression programs selected by signals; lateral inhibition
- Consensus by cross-verification: a relation proposed by one cell is adopted only if it lowers surprise on other cells' own observations; majority voting is implemented only as a negative control

**Environments**
- Multi-resource dish: two resource types that need different senses
- Colony dish with adhesion and neighbor signaling

- Partial-view dish: cells observe different parts of the same environment

**Exit criteria**
- A4.1 Division of labor: differentiating colonies develop stable types and beat generalists
- A4.2 Lateral inhibition: type ratios move closer to the optimum
- A4.3 Consensus as a shared interface: cross-verified consensus beats naive merging, no sharing and majority voting (negative control)
- A4.4 Vocabulary construction: colonies that negotiate their message vocabulary converge on a compact shared one, with shorter messages than a fixed natural-language vocabulary at equal task success. Builds on A1.9 and A4.3

## Phase 5: Development and growth control

**Deliverables**
- Developmental program: one founder cell grows into a colony
- Target-composition homeostasis, gated division, apoptosis
- Defector (cheater) detection and resistance

**Environments**
- Development dish with damage events (random and type-targeted removal of 30% of cells)
- Defector insertion into healthy colonies
- Multi-colony competition with colony-level selection

**Exit criteria**
- A5.1 Development from one founder cell: colonies reach and hold a target composition
- A5.2 Regeneration: with a setpoint, colonies recover after losing 30% of cells
- A5.3 Cheater resistance: at least one control mechanism contains defectors
- A5.4 Germ-line emergence: whether a reproductive type emerges, or must be designed in

## Phase 6: Substrates

Weight consolidation (A6.1, A6.2) can start once A2.3 sleep consolidation and A2.6 verified consolidation work, in parallel with Phases 3–5. Because A2.6 tests the key design choice, A6.1 and A6.2 are framed as confirmations at full scale rather than open exploration.

Defaults adopted (following Buehler 2026): a shared trunk plus personal per-cell adapters, unconstrained LoRA (orthogonal constraints gave no gain there), and replay to protect earlier knowledge.

**Deliverables**
- Per-cell LoRA adapters trained during sleep, from long-confirmed relations and from high-surprise transitions
- Per-type adapters and multi-adapter serving
- Multimodal models for sensory cell types
- Trained encoders and decoders for stages, distilled from logged traces

**Environments**
- Multisensory dish: one resource visible only in images, another only in sound

**Exit criteria**
- A6.1 Graph-to-weights consolidation (confirmation, gated on A2.6): ΔS of consolidated relations falls to about zero; removing them leaves excess bits unchanged
- A6.2 Adapters learned from surprising transitions (confirmation, gated on A2.6): beats graph-only learning without more forgetting than A1.6
- A6.3 Per-type adapters for specialized cells: improve fitness at modest cost
- A6.4 Multimodal sensory cells: fitness gain justifies the latency cost
- A6.5 Trained encoders and decoders per stage: match general-model learning at a fraction of the latency

Track B covers A6.4 (B1) and A6.5 (B2, B5) earlier; when those gates pass, the Phase 6 versions become confirmations at full scale, and the multisensory dish is built when B1 starts.

## Related evidence

- B0 (amoeba-lab, branch `exp/b0-s3`): a small word-latent world model passed all B0 thresholds on the tuning split (seeds 0–2) and the held-out split (seeds 3–4) — pooled Spearman of latent S against true surprise 0.913 vs 0.379 for the LM scorer, noise floor met, every injected rule change detected within three red-food items and no later than the LM, no pre-change false alarm after warmup, at 0.082 of the LM scorer's per-step cost (`docs/logbook/b0-s3.md`, final line; scorer code `workflows/experiment/series/b0-s3/protected/score.py`). Caveats: detection is against a twin control (the changed value is new to the stream, not necessarily a rule change), the warmup constant was fitted on the same tune streams, and the passed model is a word autoencoder with copy/vocab/delta heads and a speller — not the LeJEPA encoder of latent-pmda.md. See [reframe-review.md](reframe-review.md).
- Buehler, *By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science* (alphaXiv, Dec 2026), https://www.alphaxiv.org/abs/2611.shared-representations-scientific-discovery. A frozen base model with LoRA updates from simulator-verified labels improves sharply on held-out cases while an unverified self-loop does not; swarms with a shared trunk, personal adapters and a shared board scale to 256 agents; unverified majority voting fails when a misconception is shared. This informs A2.6, A4.3 and the Phase 6 defaults. Caveats: swarm results are single-seed, all environments are deterministic simulators, and the paper is not peer reviewed. In Amoeba the verifier is the world's next observation, which is noisy, hence the reliance on excess bits.
- Balestriero & LeCun, *LeJEPA* (arXiv:2511.08544) and *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, Oct 2026); Klindt, LeCun & Balestriero, *When Does LeJEPA Learn a World Model?* (arXiv:2605.26379). These motivate Track B. Caveats and rebuttals are listed in [custom-models-track.md](custom-models-track.md).
