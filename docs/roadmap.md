# Roadmap

Build phases and research tracks for Amoeba. Each phase adds the code and environments needed to run a group of experiments from the research agenda. Experiment IDs (E0.x, E1.x, …) refer to that agenda. Experiments may have a third level (E0.0.1, E0.0.2) for variants of one question; the experiment workflow, its series (one per experiment, named the same), gold data, scorers and logbooks live in the separate `amoeba-lab` repository (https://github.com/cparqui/amoeba-lab), which depends on this one for the model backends in `experiments/translation/`.

Environments live under `environments/src/amoeba_environments/`.

## Two tracks

The target cell is [latent PMDA](latent-pmda.md): a shared JEPA encoder, an action-conditioned latent world model used for both surprise and Decide, a graph writer accepted by predictive gain, and an action renderer. Two tracks run in parallel toward it.

- **Track A: harness on off-the-shelf models.** Phases 0–5 below. Every stage is a prompted small language model and surprise comes from a base model's log-probabilities. It tests the loop, the relational world model and colonies without training anything.
- **Track B: custom models.** Experiments J0–J7 in [custom-models-track.md](custom-models-track.md). It pretrains the encoder and world model, then distills the writer, and swaps each component into the harness through an existing interface (`Scorer`, Perceive, Model, Decide) only when its gate passes.

The tracks meet in a **hybrid cell**: Track A's SLM proposes graph edits, Track B's world model scores them and drives Decide. Track A does not pause for Track B at any gate.

| Track B experiment | Question | Gates | Runs alongside |
|---|---|---|---|
| J0 | Is latent prediction error a usable surprise signal, cheaper than LM log-probs? (about 2 weeks) | Latent `Scorer` | E0.3, E0.5 |
| J1 | Does a three-stream (audio, video, transcript) encoder learn aligned, predictive latents on consumer hardware? | Multisensory cells | Phase 1, E6.4 |
| J2 | Can a decoder read s-expressions out of latents at E0.0.1 fidelity? | Latent Perceive | E0.0.1, E1.9 |
| J3 | Does the graph earn ΔS through the conditioning path? | Hybrid cell | E1.3 |
| J4 | Does memory keep improving prediction as the graph grows around frozen weights? | Hybrid cell | E1.1, E1.2 |
| J5 | Can a learned writer replace the SLM Model stage? | Latent Model stage | E6.5 |
| J6 | Does latent Decide pass the behavior suite and escape the dark room? | Latent Decide | E2.1, E2.2, E1.4 |
| J7 | Do cells trained apart agree up to a rotation, enabling latent cross-verification? | Latent consensus | E4.3, E4.4 |

## Phase 0: Harness and baselines

*Phases 0–5 are Track A. Phase 6 is shared: Track B delivers its models early when its gates pass.*

Get the loop running end to end and measure its cost before measuring learning.

**Deliverables**
- `experiments/translation/`: the standalone E0.0 runs (no harness) that test whether local models can turn observations into knowledge-graph triples, and set up the first local llama.cpp models. E0.0.1 gives the model an ontology and an entity registry; E0.0.2 leaves the vocabulary open. The first E0.0 run (s-expression syntax, open lexicon) is the baseline for both. Syntax is a measured factor in E0.0, not a Track A commitment: the harness uses JSON-schema output, and s-expressions belong to Track B's trained decoders unless an SLM is fine-tuned (see Structured outputs in [architecture.md](architecture.md))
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
- E0.0.1 KG construction with a given ontology: a local model that is given the ontology (relation names, descriptions, argument types, synonyms) and a retrieved entity registry reconstructs the knowledge graph of a statement, with parse rate and ontology conformance ≥ 95%, precision and recall ≥ 0.8 and paraphrase consistency ≥ 0.8 on held-out text, or a decision to put a fine-tuned perceiver on the critical path. E0.0 fidelity is also the constraint against surprise-gaming: once scoring happens in the internal language (multimodal percepts are scored after Perceive translates them into the internal language), a cell could lower S by translating into bland, predictable expressions, so translation fidelity must hold alongside any drop in surprise
- E0.0.2 KG construction with an open vocabulary: the same task with no ontology, so the model invents relation names. Reported as the cost of open vocabulary against E0.0.1 (gaps in precision, recall and consistency, and whether the lexicon converges). No pass mark
- E0.1 Loop latency per stage: stable latency distributions; dominant stage identified
- E0.2 Throughput and per-stage routing: a default routing configuration recorded
- E0.3 Scoring cost versus generation cost: scoring under 20% of step time
- E0.4 Prompt ordering and cache reuse: an ordering and S_base sampling rate where ΔS costs under 25% extra
- E0.5 Scorer noise floor and calibration: scorer chosen; noise well under 0.1 bits per token
- E0.6 World-model growth: sublinear growth with decay; context tokens plateau within budget
- E0.7 Memory footprint per cell: cost curve recorded for sizing Phase 3–5 populations

## Phase 1: Single-cell learning

**Deliverables**
- Surprise gating (learn / revise / knowledge / ignore) and edit acceptance on a replay window, with a held-out check and size penalty λ
- Per-relation credit from sampled leave-one-out scoring
- Relevance-weighted surprise with weights in the genome
- Ablation switches: no Model stage (PDA), full-history memory, summary memory
- Evaluation scripts: excess-bits curves, credit reports, graph-overlap comparison between cells
- Fidelity guard: E0.0-style fidelity scoring of Perceive's translations runs alongside surprise, so a fall in S from degenerate translations is detected

**Environments**
- Petri variants with 1, 3 and 5 hidden rules, conditional rules, and irreducibly random events
- Rule-change dish: rule A for the first half of life, rule B for the second, with A-probes
- Distractor dish: mostly energy-irrelevant observation content plus a few relevant cues

**Exit criteria**
- E1.1 Surprise curve with one hidden rule: S falls over the lifetime and the rule appears in the model
- E1.2 Excess bits toward zero: excess bits fall toward zero without going negative
- E1.3 Model value on low-surprise steps: ΔS positive on rule-governed low-surprise steps
- E1.4 PMDA versus alternatives at equal compute: PMDA beats PDA and summary memory (headline result)
- E1.5 Size penalty sweep: an intermediate λ minimizes held-out excess bits
- E1.6 Forgetting under rule change: the held-out check limits forgetting
- E1.7 Relevance-weighted versus uniform surprise: equal or higher fitness with a smaller model
- E1.8 Ontology divergence: similar excess bits across cells with low graph overlap
- E1.9 Ontology construction: starting from the seed ontology, a cell that proposes, merges and retires relations matches the knowledge-graph quality of a fixed hand-written ontology at equal ontology size (measured as precision and recall of its graph on held-out text, plus the precision of its synonym merges). Builds on E0.0.1

## Phase 2: Lifetime learning and embodiment

**Deliverables**
- Curiosity term in Decide to avoid the dark-room problem
- Sleep phase: merge, decay, prune, and form relations about relations
- Third-party environment adapters and baselines (AriGraph-style memory, graph-exploration baseline)
- Minimal LoRA training script (peft) on a frozen 0.6–1B base, for E2.6

**Environments**
- Behavior-suite dishes: chemotaxis, avoidance, homeostasis, habituation, association, each with scripted-optimal and random reference policies
- Dark-room dish: a safe, unchanging corner and a riskier, food-rich open area
- Long-lifetime dishes with 3 or more rules for 50,000-step runs
- TextWorld adapter (comparison with AriGraph)
- ARC-AGI-3 adapter for the public games

**Exit criteria**
- E2.1 Amoeba behavior suite: criterion reached on all five; PMDA beats PDA on habituation and association
- E2.2 Dark room and curiosity: a positive curiosity weight maximizes fitness
- E2.3 Sleep consolidation: size stays bounded with no rise in excess bits
- E2.4 Second embodiment, text games versus AriGraph: PMDA matches or beats it at small model sizes
- E2.5 Third embodiment, ARC-AGI-3: more levels or fewer actions than the exploration-only baseline
- E2.6 Verified vs unverified consolidation (mini-replication of Buehler 2026): in the line world, LoRA on a frozen 0.6–1B base trained from world-verified transitions lowers held-out excess bits, training on the cell's own unverified outputs does not, and verified + replay limits forgetting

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
- E3.1 Inheritance schemes: Weismannian, fission and Lamarckian compared; default chosen
- E3.2 Mutation operators and evolvable mutation rate: at least one operator gives sustained gains
- E3.3 Quality-diversity versus fitness-only selection: the archive preserves niches and recovers faster
- E3.4 Horizontal transfer: useful rules spread faster without harmful ones spreading unchecked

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
- E4.1 Division of labor: differentiating colonies develop stable types and beat generalists
- E4.2 Lateral inhibition: type ratios move closer to the optimum
- E4.3 Consensus as a shared interface: cross-verified consensus beats naive merging, no sharing and majority voting (negative control)
- E4.4 Vocabulary construction: colonies that negotiate their message vocabulary converge on a compact shared one, with shorter messages than a fixed natural-language vocabulary at equal task success. Builds on E1.9 and E4.3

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
- E5.1 Development from one founder cell: colonies reach and hold a target composition
- E5.2 Regeneration: with a setpoint, colonies recover after losing 30% of cells
- E5.3 Cheater resistance: at least one control mechanism contains defectors
- E5.4 Germ-line emergence: whether a reproductive type emerges, or must be designed in

## Phase 6: Substrates

Weight consolidation (E6.1, E6.2) can start once E2.3 sleep consolidation and E2.6 verified consolidation work, in parallel with Phases 3–5. Because E2.6 tests the key design choice, E6.1 and E6.2 are framed as confirmations at full scale rather than open exploration.

Defaults adopted (following Buehler 2026): a shared trunk plus personal per-cell adapters, unconstrained LoRA (orthogonal constraints gave no gain there), and replay to protect earlier knowledge.

**Deliverables**
- Per-cell LoRA adapters trained during sleep, from long-confirmed relations and from high-surprise transitions
- Per-type adapters and multi-adapter serving
- Multimodal models for sensory cell types
- Trained encoders and decoders for stages, distilled from logged traces

**Environments**
- Multisensory dish: one resource visible only in images, another only in sound

**Exit criteria**
- E6.1 Graph-to-weights consolidation (confirmation, gated on E2.6): ΔS of consolidated relations falls to about zero; removing them leaves excess bits unchanged
- E6.2 Adapters learned from surprising transitions (confirmation, gated on E2.6): beats graph-only learning without more forgetting than E1.6
- E6.3 Per-type adapters for specialized cells: improve fitness at modest cost
- E6.4 Multimodal sensory cells: fitness gain justifies the latency cost
- E6.5 Trained encoders and decoders per stage: match general-model learning at a fraction of the latency

Track B covers E6.4 (J1) and E6.5 (J2, J5) earlier; when those gates pass, the Phase 6 versions become confirmations at full scale, and the multisensory dish is built when J1 starts.

## Related evidence

- Buehler, *By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science* (alphaXiv, Dec 2026), https://www.alphaxiv.org/abs/2611.shared-representations-scientific-discovery. A frozen base model with LoRA updates from simulator-verified labels improves sharply on held-out cases while an unverified self-loop does not; swarms with a shared trunk, personal adapters and a shared board scale to 256 agents; unverified majority voting fails when a misconception is shared. This informs E2.6, E4.3 and the Phase 6 defaults. Caveats: swarm results are single-seed, all environments are deterministic simulators, and the paper is not peer reviewed. In Amoeba the verifier is the world's next observation, which is noisy, hence the reliance on excess bits.
- Balestriero & LeCun, *LeJEPA* (arXiv:2511.08544) and *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (arXiv:2610.39302, Oct 2026); Klindt, LeCun & Balestriero, *When Does LeJEPA Learn a World Model?* (arXiv:2605.26379). These motivate Track B. Caveats and rebuttals are listed in [custom-models-track.md](custom-models-track.md).
