# Roadmap

Build phases and research tracks for Amoeba. Each phase adds the code and environments needed to run a group of experiments from the research agenda. Experiment IDs start with their track: Track A experiments are `A<phase>.<n>` (A0.0, A1.4, …), Track B experiments are `B<n>` (B0, B1, …). Experiments may have a further level (A0.0.1, A0.0.2) for variants of one question. Track A IDs were previously written `E<phase>.<n>` with the same numbers; MLflow experiment names, run directories and `amoeba-lab` series keep their original lowercase names (`e0.0-translation`, `runs/e0.0`) so logged history stays continuous. the experiment workflow, its series (one per experiment, named the same), gold data, scorers and logbooks live in the separate `amoeba-lab` repository (https://github.com/cparqui/amoeba-lab), which depends on this one for the model backends in `experiments/translation/`.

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
5. **Track B replaces a component only when it passes its gate**, and no milestone waits on Track B. Track A with pretrained models is the direct route to every hypothesis.

## Trajectory

```mermaid
flowchart LR
    M0[M0 Loop runs on small models] --> M1[M1 The graph carries signal]
    M1 --> M2[M2 One cell learns]
    M2 --> M3[M3 Cell lives and acts]
    M2 --> M4[M4 Experience becomes weights]
    M2 --> M5[M5 Selection improves cells]
    M5 --> M6[M6 Colony consensus]
    M3 --> M7[M7 Continual swarm learning]
    M4 --> M7
    M6 --> M7
    P["Perception line (parallel)"]
    M0 --> P
```

| Milestone | Track A (on the critical path) | Track B (replaces a part when its gate passes) |
|---|---|---|
| M0 | A0.0–A0.7 | B0 (surprise), B2 (perceive) |
| M1 | A1.3.1 | B3 (world model with a graph input) |
| M2 | A1.1–A1.9 | B4 (frozen world model, growing graph) |
| M3 | A2.1–A2.5 | B6 (latent Decide) |
| M4 | A2.6, A6.1–A6.3 | B5 (learned graph writer) |
| M5 | A3.1–A3.4 | none |
| M6 | A4.1–A4.5 | B7 (latent consensus) |
| M7 | A5.1–A5.5 | none |
| Perception line, alongside M1 and M2 | A6.4, A6.5 | B1 (multisensory), B8 (text), B9 (resolution), B10 (vocabulary) |

Experiments keep their phase numbers below. Milestones say what each one is for and what has to be true before the next.

### M0: the loop runs on small models

- **Done when:** a cell steps reliably; scoring cost, noise and memory per cell are measured; and perception is accurate enough **on the observations of the environments in use**. The A0.0.1 bar (0.8 on general text) stays open and does not block M1 or M2.
- **Track B:** B0 offers a cheaper scorer; B2 a perceiver with no language model in it.
- **If it fails:** change models or quantization, or fine-tune a perceiver (the owner's decision).

### M1: the graph carries signal

- **Done when:** A1.3.1 passes. A true rule in the world model lowers surprise where it applies and nowhere else, and a false rule does not.
- **Why first:** every later milestone assumes it, and it needs no learning machinery and no training. It does need the scorer to see the previous observation and the action, as [architecture.md](architecture.md) specifies; today it sees only the world model.
- **Track B:** B3 asks the same of a small frozen world model. Start it once A1.3.1 shows what a positive result looks like.
- **If it fails:** fix how the graph reaches the scorer (rendering, prompt, model size) before building anything on top.

### M2: one cell learns (H1)

- **Build:** surprise gating, replay-window edit acceptance and credit (Phase 1 deliverables).
- **Done when:** excess bits fall toward zero (A1.1, A1.2), and PMDA beats PDA and summary memory at equal compute (**A1.4, the headline result**).
- **Track B:** B4 repeats it with all weights frozen around the hybrid writer.
- **If it fails:** this is the central claim. Review the design before going to populations.

### M3: the cell lives and acts

- **Done when:** the behavior suite passes, curiosity beats the dark room, sleep keeps the model bounded (A2.1–A2.3), and PMDA holds up in a second embodiment (A2.4, A2.5).
- **Track B:** B6 replaces prompted Decide.
- **If it fails:** populations can still start from a cell that passed M2 in environments with simple action choice.

### M4: experience becomes weights (H4)

- **Done when:** fine-tuning on verified transitions lowers held-out excess bits and self-labelled training does not (A2.6), then consolidated relations can be removed at no cost (A6.1, A6.2).
- **Start early:** A2.6 tests an assumption the whole design rests on, at small scale. Run it as soon as the training script exists.
- **Track B:** B5 distills the writer from accepted edits.
- **If it fails:** the swarm learns through its graphs and genomes only; drop sleep training from M7.

### M5: selection improves cells (H2)

- **Done when:** at least one mutation operator gives sustained gains, and an archive with inheritance recovers from change better than fitness alone (A3.1–A3.4).
- **If it fails:** run colonies (M6) from hand-written genomes.

### M6: colony consensus (H3)

- **Done when:** cross-verified consensus beats naive merging, no sharing and majority voting on the partial-view dish (A4.3), and colonies specialize and converge on a vocabulary (A4.1, A4.2, A4.4), and many cells with small views match or beat one that sees everything, at equal total compute (A4.5). Cells cooperate by exchanging graph relations, so different views need no shared embedding.
- **Track B:** B7 moves cross-verification into latent space.
- **If it fails:** share by horizontal transfer between independent cells and treat consensus as open.

### M7: continual swarm learning (H5)

- **Done when:** A5.5 passes: after each change in the world, the whole system recovers faster than it does with consensus, selection or consolidation switched off. A5.1–A5.4 establish that colonies can develop and stay healthy long enough to measure it.

### Perception line: our own joint-embedding layers

Owning the perception encoder is a goal of its own, pursued beside M1 and M2. It starts from pretrained bases and trains joint-embedding and prediction layers over them; it does not train an encoder from nothing.

- **B8, text.** Trained layers over a frozen pretrained text model, on the observations of the text environments, compared with using that model directly.
- **B1, multisensory.** Projections and a predictor over frozen pretrained audio, video and transcript stems.
- **One shared space.** B1 and B8 train separate spaces. B8 is meant as the text side of B1's: once both have run, align B8 with B1's transcript side and check that paired inputs retrieve each other.
- **B9 and B10, how small can a cell's view be?** Curves of ability against input resolution (B9) and against the number of words and relations a cell can use (B10). Run them before deciding how many cells a colony needs (A4.5).
- **Priority:** no milestone waits on this line, and M1 goes first when they compete for the GPU.
- **Adopting a result:** an encoder that passes replaces the perceptual base through the same interfaces as other Track B parts. Its weights are fixed while a cell is awake, like any other.
- **If it fails:** keep the pretrained model as it is.

## Status (2026-12-29)

| Experiment | State |
|---|---|
| Phase 0 build (environments, scorer, step log, benchmark) | done |
| A0.0.1, A0.0.2 | closed, bar not met (A0.0.1 best tuning figures 0.69 precision, 0.69 recall against 0.8) |
| A0.1 | closed, not met |
| A0.2–A0.6 | series started, open |
| B0 | passed, tuning and held-out. The passing model prices words and keeps training while it scores, so it is not the latent world model of the design and breaks design rule 1. Whether to use it as is remains open |
| B2 | first series finished; no round passes all bars |
| B3 | charter drafted; waits for its world model |
| Everything else | not started |

## Two tracks

The tracks are two ways to build the same cell. The target cell is [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model used for both surprise and Decide, a graph writer accepted by predictive gain, and an action renderer. Two tracks run in parallel toward it.

- **Track A: harness on off-the-shelf models.** Phases 0–5 below. Every stage is a prompted small language model and surprise comes from a base model's log-probabilities. It tests the loop, the relational world model and colonies without training anything.
- **Track B: custom models.** Experiments B0–B10 in [custom-models-track.md](custom-models-track.md). It adapts or trains an encoder and world model (from a pretrained perceptual base where one fits), then distills the writer, and swaps each component into the harness through an existing interface (`Scorer`, Perceive, Model, Decide) only when its gate passes.

The tracks meet in a **hybrid cell**: Track A's SLM proposes graph edits, Track B's world model scores them and drives Decide. Track A does not pause for Track B at any gate.

| Track B experiment | Question | Gates | Runs alongside |
|---|---|---|---|
| B0 | Is latent prediction error a usable surprise signal, cheaper than LM log-probs? (about 2 weeks) | Latent `Scorer` | A0.3, A0.5 |
| B1 | Does a three-stream (audio, video, transcript) encoder learn aligned, predictive latents on consumer hardware? | Multisensory cells | Phase 1, A6.4 |
| B2 | Can a decoder read s-expressions out of latents at A0.0.1 fidelity? | Latent Perceive | A0.0.1, A1.9 |
| B3 | Does the graph earn ΔS through the conditioning path? | Hybrid cell | A1.3 |
| B4 | Does memory keep improving prediction as the graph grows around frozen weights? | Hybrid cell | A1.1, A1.2 |
| B5 | Can a learned writer replace the SLM Model stage? | Latent Model stage | A6.5 |
| B6 | Does latent Decide pass the behavior suite and escape the dark room? | Latent Decide | A2.1, A2.2, A1.4 |
| B7 | Do cells trained apart agree up to a rotation, enabling latent cross-verification? | Latent consensus | A4.3, A4.4 |
| B8 | Do trained joint-embedding layers over a pretrained text model beat using that model directly? | Latent Perceive and `Scorer` for text | M1, M2 |
| B9 | How fast does a cell's ability fall as input resolution is reduced? | Sizing colony views | A4.5, A6.4 |
| B10 | What is the smallest useful vocabulary of words and relations? | Sizing cells | A1.9, A4.4 |

## Phase 0: Harness and baselines

*Phases 0–5 are Track A. Phase 6 is shared: Track B delivers its models early when its gates pass.*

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

## Related evidence

- Buehler, *By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science* (alphaXiv, Dec 2026), https://www.alphaxiv.org/abs/2611.shared-representations-scientific-discovery. A frozen base model with LoRA updates from simulator-verified labels improves sharply on held-out cases while an unverified self-loop does not; swarms with a shared trunk, personal adapters and a shared board scale to 256 agents; unverified majority voting fails when a misconception is shared. This informs A2.6, A4.3 and the Phase 6 defaults. Caveats: swarm results are single-seed, all environments are deterministic simulators, and the paper is not peer reviewed. In Amoeba the verifier is the world's next observation, which is noisy, hence the reliance on excess bits.
- Balestriero & LeCun, *LeJEPA* (arXiv:2511.08544) and *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, Oct 2026); Klindt, LeCun & Balestriero, *When Does LeJEPA Learn a World Model?* (arXiv:2605.26379). These motivate Track B. Caveats and rebuttals are listed in [custom-models-track.md](custom-models-track.md).
