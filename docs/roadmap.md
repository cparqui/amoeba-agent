# Roadmap

Build phases and research tracks for Amoeba. Each phase adds the code and environments needed to run a group of experiments from the research agenda. Phases are Track A's; the main line's builds are named after the trajectory step they serve (R0, W0, R2, R3), not numbered as phases. Experiment IDs start with their track: Track A experiments are `A<phase>.<n>` (A0.0, A1.4, …), Track B experiments are `B<n>` (B0, B1, …). Experiments may have a further level (A0.0.1, A0.0.2) for variants of one question. Track A IDs were previously written `E<phase>.<n>` with the same numbers; MLflow experiment names, run directories and `amoeba-lab` series keep their original lowercase names (`e0.0-translation`, `runs/e0.0`) so logged history stays continuous. the experiment workflow, its series (one per experiment, named the same), gold data, scorers and logbooks live in the separate `amoeba-lab` repository (https://github.com/cparqui/amoeba-lab), which depends on this one for the model backends in `experiments/translation/`.

Environments live under `environments/src/amoeba_environments/`.

## Goal and hypotheses

The goal is to show that enough intelligence to run a PMDA loop can be had from **small models**, that cells built this way can be **networked into a swarm**, and that the swarm **keeps learning** through a consensus world model and selection across generations. Training and fine-tuning are part of the system (during sleep and between generations), not a separate project that has to finish first. Starting from pretrained models is expected: a claim counts if it holds for small models, whoever trained their base weights.

| | Hypothesis | Shown by |
|---|---|---|
| H0 | Small models can run the whole loop on consumer hardware | M0 |
| H1 | One cell learns, and its symbolic world model is why | M1, M2, M3 |
| H2 | Cells improve across generations by variation and selection | M5 |
| H3 | A colony with a consensus world model beats isolated cells | M6 |
| H4 | Verified experience can be trained into the weights | M4 |
| H5 | The combination keeps learning as the world changes | M7 |

## Design rules

1. **Weights are fixed while a cell is awake.** What it learns in a lifetime goes into its graph, where it can be read, shared and tested. A predictor that trains on its own stream can absorb a rule into its weights and leave the graph nothing to earn.
2. **Weights change during sleep and between generations**, from experience the world has verified.
3. **Cells share a base model.** They differ by graph and genome, and later by small adapters. This is what makes a population affordable on one GPU.
4. **The consensus world model is symbolic first.** A shared relation graph needs no training to work across cells. Latent consensus (B7) is an optimization of it.
5. **The main line is an audio-visual JEPA cell (Track B).** Track A, the cell built from prompted SLMs, is frozen as a reference: its first A1.3.1 series is the oracle for M1, and it supplies the LM-scorer arm in head-to-head comparisons and the graph writer's proposals for text. Its series and builds are on hold; a second A1.3.1 series runs only if B3 fails.
6. **Climb the ladder of [environments and levels](environments.md).** A change moves up a level only if it beats that level's baseline on the held-out split at equal or lower compute and does not regress on lower levels. The agent that graduates a level becomes its baseline.
7. **Senses come before language.** A cell's interface is a camera and a microphone in, and motor, voice and display streams out ([Cell interface](latent-pmda.md#cell-interface)). Text comes later, at L5, as a further stream and as something the world model renders, not as the substrate. Names in the cell's s-expressions are indices into a vocabulary whose size the genome caps.

## Trajectory

Two stages. First, build one audio-visual JEPA cell and make it work on level L0 (AV Petri), while the same cell learns to watch real video and predict it (W0); the L0 graduate becomes the **baseline**. Then climb the [ladder of environments](environments.md): every change has to beat the current baseline at the current level before it moves up a level.

```mermaid
flowchart LR
    R0[R0 Workbench and AV Petri] --> R1[R1 Graph lowers surprise, frozen weights]
    R0 --> W0[W0 Watch and predict]
    W0 --> C0
    R1 --> R2[R2 Memory grows in the graph]
    R2 --> R3[R3 Full cell lives and acts = L0 baseline]
    R3 --> L1[L1 AV Gridworlds and Craftax]
    L1 --> L2[L2 ARC-AGI-3]
    L2 --> L3[L3 AV physics]
    L3 --> L4[L4 SoundSpaces houses]
    L4 --> L5[L5 Language]
    R3 --> C0[C0 Split-view AV Petri]
    L1 --> C1[C1 Multi-agent Craftax]
    C0 --> C1
    C1 --> C2[C2 Melting Pot]
    L4 --> C3[C3 Continual swarm]
    C2 --> C3
    C3 --> C4[C4 Video call with a person]
    L5 --> C4
```

### Stage 1: build the baseline cell on L0

| Step | Build | Exit | Experiments | Estimate |
|---|---|---|---|---|
| **R0** | [Build R0](#build-r0-workbench-and-av-petri): AV Petri, rollouts with randomized rules, train and eval commands on the existing MLflow tracking, `Scorer` adapter. Built only as far as R1 needs | A LeWorldModel-scale predictor trains on AV Petri rollouts in under an hour on the reference machine; evaluation repeats across seeds | none | 1–2 weeks |
| **W0** | [Build W0](#build-w0-watching-pipeline): tile sampler and shards for natural video with sound; Express renderer trained on frozen latents | B21 passes: latent prediction beats copying the last tick at 0.5, 1 and 2 s on held-out video, and the rendered predictions do too | B21 | 2–3 weeks, alongside R1 |
| **R1** | Tiny trained audio-visual encoder (1–5M parameters); action- and graph-conditioned predictor with a Gaussian head; hand-written true and false rule relations | B3 passes on held-out rule instances with frozen weights, and the frozen world model meets B3's thresholds | B3; A1.3.1's first series as the oracle | 2–3 weeks |
| **R2** | [Build R2](#build-r2-graph-memory): edit acceptance (ΔJ on a replay window, held-out check); proposals from a rule enumerator, so no language model runs in the loop | B4 passes; resetting the graph restores the surprise | B4 | 2–3 weeks |
| **R3** | [Build R3](#build-r3-decide): expected-free-energy Decide; drive function in the genome; affordances as s-expression signatures | B6 passes and the cell graduates L0 (B11). It is the first baseline | B6, B11 | 2–3 weeks |

**Stop rule.** If R1 cannot get ΔS > 0 with frozen weights after 3 rounds, the owner reviews the plan. A1.3.1 then shows whether the problem is the substrate (the graph helps an LM scorer but not the latent one) or the thesis (it helps neither).

### Stage 2: climb the levels

| Level | Opens when | Experiments | Also run there |
|---|---|---|---|
| L1 AV Gridworlds, Craftax | L0 graduated | B12 | B5 (learned writer) and sleep consolidation; first populations with variation and selection |
| C0 tiled video, split-view AV Petri: the A/V bus | W0 and L0 graduated | B17 | B22 begins: what each bus adds |
| L2 ARC-AGI-3 | L1 graduated | B13 | |
| C1 tiled video, multi-agent Craftax: the latent bus | L1 and C0 graduated | B18 | B7 (alignment); B9 and B10 size the cells first |
| L3 AV physics | L2 graduated | B14 | B1: the audio-visual encoder at scale, or an adopted pretrained one |
| C2 hidden-rule gridworlds, Melting Pot: the symbol bus | C1 graduated | B19 | Cross-verified consensus, with majority voting as a control (A4.3) |
| L4 SoundSpaces houses | L3 graduated | B15 | |
| C3 continual swarm | L4 and C2 graduated | B20 | |
| L5 Language | L4 graduated | B16 | B8 and B2: text inbox and outbox |
| C4 video call with a person | C3 and L5 graduated | B23 | Fast path for turn-taking, consensus path behind it |

### Milestones on the ladder

The milestones and hypotheses keep their meaning; each is now shown at a level.

| Milestone | Shown at | Replaces, on Track A |
|---|---|---|
| M0 the loop runs on small models (H0) | R0–R3 | A0.0–A0.7 |
| M1 the graph carries signal | R1 (B3) | A1.3.1, which stays as the oracle |
| M2 one cell learns (H1) | R2 (B4), confirmed at L1 | A1.1–A1.9 |
| M3 the cell lives and acts | R3 (B6, B11) | A2.1–A2.5 |
| M4 experience becomes weights (H4) | L1 | A2.6, A6.1–A6.3 |
| M5 selection improves cells (H2) | L1 | A3.1–A3.4 |
| M6 colony consensus (H3) | C0–C2, one bus per level | A4.1–A4.5 |
| M7 continual swarm learning (H5) | C3, then C4 | A5.1–A5.5 |

Track A experiments keep their definitions in Phases 0–6 below. They are run again on the latent cell where a level needs them, with the same IDs and the level stated.

## Status (2026-12-31)

| Experiment | State |
|---|---|
| Phase 0 build (environments, scorer, step log, benchmark) | done |
| A0.0.1, A0.0.2 | closed, bar not met (A0.0.1 best tuning figures 0.69 precision, 0.69 recall against 0.8) |
| A0.1 | closed, not met |
| A0.2–A0.6 | paused (Track A frozen as reference) |
| A1.3.1 | first series not met: a true rule lowered surprise on every seed and a false rule did not, but other steps moved too much (tune only). It is the oracle for R1; a second series is on hold |
| Phase 1 build | planned, not built; on hold. Its edit acceptance is rebuilt in Build R2 |
| B0 | passed for an adaptive scorer; does not count as the latent gate. Its thresholds become part of B3's pass criteria, with frozen weights. Evidence in [reframe-review.md](reframe-review.md) |
| B1 | scoped (`amoeba-lab` `scoping/b1`), not chartered; runs at L3 |
| B2 | first series ran 10 rounds; none passes all bars; resumes at L5 |
| B3 | charter to be redone for AV Petri (R1) |
| Builds R0 and W0 | next |
| Everything else | not started |

## Tracks

The target cell is [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model used for both surprise and Decide, a graph writer accepted by predictive gain, and an action renderer.

- **Track B, the main line.** Experiments B0–B23 in [custom-models-track.md](custom-models-track.md). It builds the audio-visual JEPA cell and takes it up the ladder of levels.
- **Track A, the reference.** The prompted-SLM cell of Phases 0–6. Frozen: its first A1.3.1 series is the oracle, it gives the LM-scorer arm in head-to-head comparisons, and it proposes graph edits where the world is text. Its other work is on hold.

| Track B experiment | Question | Level | Gates |
|---|---|---|---|
| B0 | Is latent prediction error a usable surprise signal, cheaper than LM log-probs? | before L0 | Folded into R1 |
| B1 | Does an audio-visual encoder learn aligned, predictive latents on consumer hardware? | L3 | Encoder at scale |
| B2 | Can a decoder read s-expressions out of latents? | L5 | Latent Perceive for text |
| B3 | Does the graph earn ΔS through the conditioning path, with frozen weights? | L0 (R1) | M1 |
| B4 | Does memory keep improving prediction as the graph grows around frozen weights? | L0 (R2) | M2 |
| B5 | Can a learned writer replace the rule enumerator and the SLM proposer? | L1 | Latent Model stage |
| B6 | Does latent Decide pass the behavior suite and escape the dark room? | L0 (R3) | M3 |
| B7 | Do cells trained apart agree up to a rotation, enabling latent cross-verification? | C1 | Latent consensus |
| B8 | Do trained joint-embedding layers over a pretrained text model beat using that model directly? | L5 | Text stream |
| B9 | How fast does a cell's ability fall as input resolution is reduced? | before C1 | Sizing colony views |
| B10 | What is the smallest useful vocabulary (the genome's cap on symbol indices)? | before C1 | Sizing cells |
| B11 | Does the full audio-visual JEPA cell graduate L0? | L0 | First baseline |
| B12 | Does the cell graduate L1? | L1 | L2 opens |
| B13 | Does the cell graduate L2? | L2 | L3 opens |
| B14 | Does the cell graduate L3? | L3 | L4 opens |
| B15 | Does the cell graduate L4? | L4 | L5 and C3 open |
| B16 | Does the cell graduate L5? | L5 | |
| B17 | Does a colony graduate C0? | C0 | C1 opens |
| B18 | Does a colony graduate C1? | C1 | C2 opens |
| B19 | Does a colony graduate C2? | C2 | C3 opens |
| B20 | Does a swarm graduate C3? | C3 | H5 shown |
| B21 | Does a cell graduate W0 (watch the world and predict its next tick)? | W0 | C0 tiled video |
| B22 | What does each bus add: A/V, then latent, then symbol? Can cells learn to signal inside the A/V bus? | C0–C2 | The order of colony buses |
| B23 | Does a swarm graduate C4, a video call with a person? | C4 | |

## Phase 0: Harness and baselines

*Phases 0–6 define Track A's experiments. Track A is frozen as a reference (design rule 5); these definitions stay so that experiments can be run again on the latent cell under the same IDs. The main line's builds follow Phase 6.*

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
- A0.3 Scoring cost versus generation cost: scoring under 20% of step time
- A0.4 Prompt ordering and cache reuse: an ordering and S_base sampling rate where ΔS costs under 25% extra
- A0.5 Scorer noise floor and calibration: scorer chosen; noise well under 0.1 bits per token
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
- A1.3.1 Supplied rule: with a hand-written true rule in the world model, the pretrained scorer's ΔS is positive on rule-governed steps on every seed, the mean |ΔS| on other steps is at most a tenth of it, and a false rule gives no such gain. The scoring context holds the previous observation and the action
- A1.4 PMDA versus alternatives at equal compute: PMDA beats PDA and summary memory (headline result)
- A1.5 Size penalty sweep: an intermediate λ minimizes held-out excess bits
- A1.6 Forgetting under rule change: the held-out check limits forgetting
- A1.7 Relevance-weighted versus uniform surprise: equal or higher fitness with a smaller model
- A1.8 Ontology divergence: similar excess bits across cells with low graph overlap
- A1.9 Ontology construction: starting from the seed ontology, a cell that proposes, merges and retires relations matches the knowledge-graph quality of a fixed hand-written ontology at equal ontology size (measured as precision and recall of its graph on held-out text, plus the precision of its synonym merges). Builds on A0.0.1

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
- A shared position reference in messages, so a cell that sees part of a scene can say where it saw something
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
- A4.5 Many small views: a colony of cells that each see a crop or a low-resolution view matches or beats one cell that sees the whole scene, at equal total compute, on the partial-view dish (text first, then the rendered petri dish)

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
- A5.5 Continual swarm learning: across many generations with repeated rule changes, a colony using consensus, selection and consolidation recovers its excess bits after each change faster than with any one of the three switched off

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

## Build R0: Workbench and AV Petri

What the audio-visual JEPA cell needs to train and be tested on level L0, and no more than B3 needs. Models, training and evaluation live in `amoeba-lab` (`lab/latent/`); AV Petri and the cell's port interfaces live in this repository. A component moves into an `amoeba-models` package here when it passes its gate.

**Deliverables**
- The cell's ports as interfaces (Sense, Express, Body, Drive, Peer): camera and microphone ticks in, motor calls out, a body file declaring motor signatures; Body attached for AV Petri only
- Vocabulary table (index, embedding, optional label, usage) with a genome-set size cap; relations stored as indices
- Rollout generator for the petri family with at least six food colours and `rule_color`, `rule_factor` and the sound mapping drawn at random per episode, each episode paired with its true rule as a relation, and a list of held-out (colour, factor) pairs fixed before pretraining
- Train and eval commands logged to the existing MLflow tracking, with seeds and data splits recorded
- Tiny audio-visual encoder (1–5M parameters) and an action- and graph-conditioned predictor with a Gaussian head, trained with the LeJEPA objective, with the history cut to the previous tick
- Adapter from the predictor to the `Scorer` protocol, reporting S, S_base and ΔS
- Level suite for L0 (tuning and held-out splits, AV calibration streams, text renderings of the same episodes for the LM arm, per-step budget), following [environments.md](environments.md)

**Environments**
- AV Petri: the petri grid rendered as a small image, with procedural sound for steps, eating, a tone per food colour and a low-energy hum; variants with the hidden rule in sight only, in sound only, and across both

**Exit criteria**
- A LeWorldModel-scale predictor trains on AV Petri rollouts in under an hour on the reference machine, and evaluation repeats across seeds

## Build W0: Watching pipeline

What B21 needs on top of R0, kept apart so that B3 does not wait for it. W0 uses the same architecture as R0 with its own weights until both B3 and B21 have a result; sharing weights is then a change that has to pass the ratchet.

**Deliverables**
- Fetcher for licensed video with sound, with a licence and checksum record per source; media kept out of git
- Tile sampler (64×64 at several scales, weighted toward motion) that cuts video with sound into shards, with held-out videos and sources fixed first
- Express renderer trained on frozen latents
- Copy-last-tick baseline and the B21 evaluation at 0.5, 1 and 2 s

**Exit criteria**
- One source is sharded and the copy-last baseline is scored on its held-out videos

## Build R2: Graph memory

Edit acceptance for the latent cell. It takes over the learning core planned in Phase 1, which is on hold.

**Deliverables**
- Replay buffer with a latent cache, so a window can be rescored against a candidate graph
- Edit acceptance on ΔJ over the replay window, with a held-out check and size penalty λ
- Rule enumerator that proposes relations, so no language model runs in the loop
- Per-relation credit and a reset-graph ablation

**Exit criteria**
- On recorded AV Petri streams, acceptance keeps a true rule and rejects a false one

## Build R3: Decide

Action choice for the latent cell.

**Deliverables**
- Expected-free-energy Decide over the body's motor signatures
- Drive function and goal exemplars in the genome
- AV Petri behavior dishes (chemotaxis, homeostasis, dark room) with scripted-optimal and random reference policies

**Exit criteria**
- The cell lives through an AV Petri lifetime end to end with its own actions

## Related evidence

- Buehler, *By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science* (alphaXiv, Dec 2026), https://www.alphaxiv.org/abs/2611.shared-representations-scientific-discovery. A frozen base model with LoRA updates from simulator-verified labels improves sharply on held-out cases while an unverified self-loop does not; swarms with a shared trunk, personal adapters and a shared board scale to 256 agents; unverified majority voting fails when a misconception is shared. This informs A2.6, A4.3 and the Phase 6 defaults. Caveats: swarm results are single-seed, all environments are deterministic simulators, and the paper is not peer reviewed. In Amoeba the verifier is the world's next observation, which is noisy, hence the reliance on excess bits.
- Balestriero & LeCun, *LeJEPA* (arXiv:2511.08544) and *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, Oct 2026); Klindt, LeCun & Balestriero, *When Does LeJEPA Learn a World Model?* (arXiv:2605.26379). These motivate Track B. Caveats and rebuttals are listed in [custom-models-track.md](custom-models-track.md).
