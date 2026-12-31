# Environments and levels

Amoeba's agents climb a ladder of environments. Each **level** is a set of environments with a frozen test suite. Single cells start at W0 (watching) and L0 (acting) and climb to L5; colonies climb levels C0–C4 once a single cell has graduated the matching level. The ladder is the program's measure of progress: a level passed is a claim shown, at that level of difficulty.

Petri world is level 0, not the program. It stays because it is the one environment where everything is known (the rule, `H_true`, the state), so it is where a failure can be diagnosed.

## One interface for every level

Each level reaches the cell through its ports ([Cell interface](latent-pmda.md#cell-interface-ports)). Sense and Express (video and audio) are always there. A level adds the ports its embodiment needs: a Body port for worlds the cell moves in (L0–L4), Peer ports for colonies (C0 on), a Drive port where something sets the cell's goals. An environment adapter renders the world into those streams and turns motor calls into the environment's own actions. A world with no sound (ARC-AGI-3) sends silence; a wall bump arrives as touch and sound, never as a reward.

## The baseline ratchet

1. **Fixed suites.** Each level has a tuning split and a held-out split (unseen rule instances, seeds, maps or games), fixed before any candidate runs on it.
2. **One baseline per level.** The baseline at a level is the best agent that has graduated it. At W0 the first baseline is copying the last tick, until a cell beats it (B21); at L0 it is the audio-visual JEPA cell built in B11. The prompted-SLM cell (Track A) is a reference, not a baseline.
3. **Promotion.** A change (a component, objective, model size, prior or communication pattern) moves up to the next level only if, on the held-out split of the current level, it beats that level's baseline by the level's margin across at least 3 seeds, at equal or lower compute per step, and stays within tolerance on the held-out suites of every lower level.
4. **Graduation.** An agent graduates a level when it also meets the level's absolute exit bar. It then becomes that level's baseline, and the next level opens.
5. **Colonies.** A colony is compared with the best single cell at equal total compute. A colony level opens when a single cell has graduated the matching single-cell level.
6. **Compute.** The reference machine is the owner's workstation. Each level records a per-step budget (active parameters, latency, memory per cell); a promotion may not exceed it without the owner's approval.
7. **No training on held-out data.** Pretraining may use any environment of the same family with randomized parameters, never the held-out instances. At L0 this is what lets the world model stay frozen while the graph carries the instance's rule.

Margins and tolerances are set in each level's charter before its first run.

## Single-cell levels

| Level | Environments | Senses | What is new | Pretraining data | Held-out split | Exit bar |
|---|---|---|---|---|---|---|
| **W0** | Watching (no body): natural video with sound, cut into 64×64 tiles at several scales, from full-resolution patches of a small region to the whole frame downsampled | Video, audio | Predicting the next tick of the real world, and showing the prediction on Express | The W0 corpus (below), randomized tiles and scales | Videos and sources not used in training | Latent prediction beats copying the last tick at horizons of 0.5, 1 and 2 s; rendered predictions beat copy-last on held-out video |
| **L0** | AV Petri (ours): the 7×7 petri grid, with at least six food colours, rendered as a small image, with procedural sound for events (steps, eating, a tone per food colour, a low-energy hum) | Video, audio | Surprise with frozen weights; the graph as memory; drives and the dark room. Variants put the hidden rule in sight only, in sound only, or across both | Rollouts from the petri family with `rule_color`, `rule_factor` and sound mapping drawn at random per episode | Rule instances never seen in pretraining | B3, B4 and B6 pass with frozen weights; the frozen world model meets B3's thresholds |
| **L1** | AV Gridworlds (ours): procedural worlds with several objects, compositional rules and scheduled rule changes. Craftax-Classic with a sound wrapper | Video, audio | Several rules at once; rules that change mid-life; long horizons; several drives (food, water, energy) | Rollouts from both families, randomized | New rule combinations; new Craftax seeds | The graph grows with the number of rules; recovery after a rule change beats the baseline; Craftax survival and achievements beat the baseline at equal environment steps |
| **L2** | ARC-AGI-3 public games | Video | Novel worlds with no stated goal; goal inference; learning from a handful of episodes | None from ARC games; L0–L1 models only | ARC-AGI-3 games not used in development | Action efficiency and levels completed beat the baseline |
| **L3** | IntPhys 2 (violation of expectation, scored by surprise). ThreeDWorld scenes with PyImpact impact sounds: passive clips first, then pushing objects | Video, audio | Real-looking 3D physics; material and mass heard before seen | Generated TDW scenes; a subset of natural audio-visual video (VGGSound or AudioSet), or a pretrained audio-visual encoder where checkpoints exist | IntPhys 2 test set; TDW scenes with new objects and materials | Violation-of-expectation accuracy beats the baseline; a relation such as `(heavy box)` lowers the surprise of its impacts |
| **L4** | SoundSpaces 2.0 houses: navigation to image and sound goals (as in AVNav-Bench) | Video, binaural audio | Embodiment in 3D, partial observability, planning over long paths | L3 models plus rollouts in training houses | Unseen houses | Success on image and sound goals beats the baseline; reported next to AVJ-WM-B, which uses an 85M predictor |
| **L5** | Speech as a third stream (transcripts); a language renderer from the world model; text worlds through that renderer | Video, audio, text | Language as something the world model renders, not its substrate | L4 models plus transcribed audio-visual data | Unseen text worlds and speakers | Defined when L4 graduates; the prompted-SLM cell is the reference |

## Colony levels

Colonies build up their communication one bus at a time ([Peer ports](latent-pmda.md#peer-ports-how-cells-talk)): first rendered audio and video, then aligned latents, then s-expressions carrying knowledge. Each level adds one bus and keeps the earlier ones.

| Level | Environments | Bus added | What is new | Exit bar |
|---|---|---|---|---|
| **C0** | Tiled video: cells each watch one tile of the same W0 video and must predict what enters their tile from a neighbour's. Split-view AV Petri: one cell hears, one sees | A/V bus | Cells helping each other predict through rendered audio and video alone | A cell's surprise on objects entering its tile falls when it receives its neighbour's Express; the colony beats the best single cell at equal total compute |
| **C1** | Tiled video; Multi-Agent Craftax; split-view AV Gridworlds | Latent bus | Alignment fitted on shared scenes (B7); division of labour | The latent bus matches or beats the A/V bus at a fraction of the bytes; specialization measured as in A4.1 |
| **C2** | Split-view AV Gridworlds with rules no single cell can observe; Melting Pot substrates | Symbol bus | A consensus world model: graph fragments accepted only if they lower each receiver's own surprise | Cross-verified consensus beats majority voting (A4.3) and finds the hidden rules; Melting Pot scenario scores beat the colony baseline |
| **C3** | Several cells navigating SoundSpaces houses, with scheduled changes at every lower level | all three | Swarm learning that continues as the world changes (H5) | After each change the swarm recovers faster than with consensus, selection or sleep consolidation switched off |
| **C4** | A video call with a person: a gateway splits the call's audio and video across receptor cells; integrator cells keep the consensus graph; effector cells render the swarm's reply on Express | all three, plus Drive from the conversation | A fast path (receptor → effector, at most about 3 hops) for turn-taking within about 300–500 ms, and a slower consensus path behind it | First: the swarm's rendered predictions of the call beat a single cell's. Then conversation, defined when L5 graduates |

## Hypotheses by level

| Hypothesis | First shown at |
|---|---|
| H0, small models run the whole loop on consumer hardware | L0 |
| H1, one cell learns, and its graph is why | L0, confirmed at L1 |
| H2, selection improves cells | L1 |
| H3, a consensus colony beats isolated cells | C2, after the A/V and latent buses of C0–C1 |
| H4, verified experience can be trained into weights | L1 (sleep between lives) |
| H5, the combination keeps learning as the world changes | C3, then C4 |

## W0: what the cell watches

W0 needs only video with sound. Each frame yields many training views: a 1920×1080 frame holds about 480 non-overlapping 64×64 tiles at full resolution, 120 at half, 28 at a quarter, 6 at an eighth and 1 for the whole frame, about 635 in all. Those views are strongly correlated, so the corpus is measured in hours and distinct scenes, not tiles; tiles are sampled with weight on motion, so empty sky and walls do not dominate. Each cell sees one tile at one scale per tick, which is the same layout a colony uses: high-resolution cells for small regions, low-resolution cells for the whole view (C0).

Compute is not the limit at this size. A 5M-parameter encoder over 256 tokens costs about 8 GFLOP per sample for a forward and backward pass, so a consumer GPU at about 10 TFLOP/s effective trains on roughly 1,000 samples a second, about 100M a day. Decoding video is the bottleneck, so tiles are cut once into shards at the tick rate.

| Source | Size | Sound | Licence | Use |
|---|---|---|---|---|
| AMI Meeting Corpus | 100 h | yes | CC BY 4.0 (fetch from Edinburgh) | close-up faces and speech, near to a video call; identifiable people, so media stays out of git |
| Own recordings (rehearsals, streets, nature in and around La Paz) | grows | yes | owned; consent from anyone recorded | the main audio-visual corpus, and the closest to a video call |
| Egocentric-10K | 10,000 h, 1080p | no | Apache 2.0 | video-only pretraining |
| HoloAssist | 166 h | yes | CDLA-Permissive-2.0 | audio-visual, hands and objects |
| Prelinger Archives | about 8,500 films | most | public domain | old, often black and white; useful for variety |
| EPIC-KITCHENS-100 | 100 h | yes | CC BY-NC 4.0, non-commercial | research only |
| Ego4D | 3,670 h | yes | licence agreement | research, under its terms |
| LAION-BVD | 10M h from platform URLs | yes | dataset released CC-BY-4.0 | check whether that covers the videos themselves before use |

**Not YouTube or TikTok downloads.** YouTube's terms prohibit unauthorized downloads and scraping, and YouTube's CEO has called downloading its videos to train a model a clear violation of them. A video's Creative Commons licence does not lift those terms. TikTok's terms have not been checked here.

## Notes on the external environments

- **Craftax** is a JAX rewrite of Crafter (pixels, 4 moves and 13 interactions, 22 achievements); its authors report 1 billion environment steps of PPO in under an hour on one GPU. It has no sound, so we add an event-sound wrapper.
- **ARC-AGI-3** launched on 25 March 2026: hundreds of turn-based game environments with no instructions, no rules and no stated goals, scored on action efficiency. It avoids language and recognizable objects, which suits an agent with no language model. No sound.
- **IntPhys 2** scores intuitive physics by violation of expectation, which is surprise, our own measure. V-JEPA was shown to be more surprised by impossible videos than by possible ones; most models are near chance on IntPhys 2.
- **ThreeDWorld** combines rendered video, physics and audio; its PyImpact module synthesizes impact sounds from collisions at runtime.
- **SoundSpaces 2.0** renders geometry-based acoustics for 3D scenes, together with matching visual observations. The audio-visual JEPA world model AVJ-WM (Meta, arXiv:2611.37579) was evaluated there on navigation to image and sound goals.
- **Melting Pot** is DeepMind's multi-agent suite: agents train on substrates and are tested zero-shot against unfamiliar co-players.
- **Natural audio-visual data.** VGGSound has about 200k ten-second YouTube clips in 309 classes; its annotations are CC BY 4.0, but the videos' copyright stays with their owners, so check terms before training on the clips. AudioSet has over 2 million clips. Audio-visual JEPA recipes to start from: AV-JEPA (LeJEPA extended to audio and video, ICML 2026), MJEPA (one encoder for both senses) and JEP-AV (ViT-B 86M and ViT-L 304M).

## Sources

- [Craftax (arXiv:2402.16801)](https://arxiv.org/abs/2402.16801); [Multi-Agent Craftax (arXiv:2511.04904)](https://arxiv.org/abs/2511.04904)
- [ARC-AGI-3 launch](https://arcprize.org/blog/arc-agi-3-launch); [ARC-AGI-3 paper (arXiv:2603.24621)](https://arxiv.org/abs/2603.24621)
- [IntPhys 2 (arXiv:2506.09849)](https://arxiv.org/abs/2506.09849); [Intuitive physics from V-JEPA (arXiv:2502.11831)](https://arxiv.org/abs/2502.11831)
- [ThreeDWorld (arXiv:2007.04954)](https://arxiv.org/abs/2007.04954)
- [SoundSpaces 2.0 (arXiv:2206.08312)](https://arxiv.org/abs/2206.08312)
- [Predicting Sight and Sound: JEP-AV and AVJ-WM (arXiv:2611.37579)](https://arxiv.org/abs/2611.37579)
- [AV-JEPA (arXiv:2607.15295)](https://arxiv.org/abs/2607.15295); [MJEPA (arXiv:2606.25225)](https://arxiv.org/abs/2606.25225)
- [Melting Pot](https://github.com/google-deepmind/meltingpot)
- [VGGSound (arXiv:2004.14368)](https://arxiv.org/abs/2004.14368)
- [YouTube: your content and third-party training](https://support.google.com/youtube/answer/15509945); [YouTube CEO on training with YouTube videos (Fortune, 2024)](https://fortune.com/2024/04/04/openai-youtube-clear-violation-terms-service-ai-sora-training/)
- [Egocentric video datasets and licences, including Egocentric-10K and HoloAssist (arXiv:2611.21938)](https://arxiv.org/abs/2611.21938); [EPIC-KITCHENS](https://epic-kitchens.github.io/2021)
- [Prelinger Archives](https://en.wikipedia.org/wiki/Prelinger_Archives); [LAION-BVD (NeurIPS 2026)](https://neurips.cc/virtual/2026/poster/139546)
