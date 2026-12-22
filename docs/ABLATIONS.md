# Ablations of the final system

The final system averages two SetProgramNets over the 8 canonical views of each wafer: **N1** = `fe_s141_ft`
(23.25 M parameters) and **N2** = `fw_s161_ft` (32.10 M). See docs/ARCHITECTURE.md.

All numbers below come from evaluating shipped checkpoints: no retraining, no test images, no leaderboard (except
the Kaggle column, which only reports submissions we made). Script: `scripts/ablate.py`; raw results:
`runs/ablation/ablation.json`; figure: `docs/figures/fig_ablation.png`.

**Evaluation sets** (`scripts/ablate.py`)
- **Set A**: 4,096 wafers rendered by our inverse generator (seed 777) from the 6,849 WM-811K wafers of the `simval`
  part of `split.npz`.
- **Set B**: 4,096 wafers rendered (seed 4242) from the training part of `split.npz`. The test was built like this,
  from pieces of the public pool.
- **520 real**: the answered competition wafers (`train.csv` + `examples.csv`). Only meaningful for networks that were
  not fine-tuned on them.

N1 and N2 were trained on all of WM-811K (`split_all.npz`), so for them both A and B are built from wafers they have
seen, rendered into new compositions. Only the ablation network `nt_s51` (§5) never saw the set-A sources.

The score is the competition metric: (mean balanced accuracy Q1–Q4 + 0.1·Q5) / 1.1.

## 1. Components of the final system

| system | set A | set B | Kaggle public |
|---|---|---|---|
| N1, one view | 0.9565 | 0.9584 | 0.954 |
| N1, 8-view average | 0.9569 | 0.9582 | 0.953 |
| N2, one view | 0.9534 | 0.9540 | – |
| N2, 8-view average | 0.9538 | 0.9536 | – |
| N1 + N2, one view | 0.9587 | 0.9615 | – |
| **N1 + N2, 8-view average (final)** | **0.9589** | **0.9622** | **0.963** |

- Averaging the two networks is the largest gain at inference: +0.002 / +0.004 over N1 on the simulated sets, +0.010
  on the public board (§6).
- N2 alone is slightly weaker than N1 on simulated wafers, yet the pair beats either network: their errors differ.
- The 8-view average changes the score by at most ±0.0007. It is there for exact rotation/flip invariance (§7), not
  for accuracy.

## 2. Training pipeline, stage by stage (N1)

| stage | network | set A | set B | 520 real |
|---|---|---|---|---|
| A: 150k steps, all WM-811K, augmentation 0.5 | `fz_s41` | 0.9480 | 0.9489 | 0.9654 |
| B: + exact continuation, 25k steps, no augmentation, checkpoint chosen on seen-source wafers | `fe_s141` | **0.9594** | **0.9607** | **0.9695** |
| C: + answer fine-tuning on the 520 real wafers, 4,000 steps | `fe_s141_ft` (N1) | 0.9565 | 0.9584 | (training data) |

N2 follows the same stages (`runs/comp2/<tag>/val_log.csv`, best rows of the monitoring set): `fw_s61` 0.9455 →
`fw_s161` 0.9564 → `fw_s161_ft`. Its comparison with N1 is in §6. Training curves: `docs/figures/fig_training.png`.

- **The exact continuation** gains +0.011 on simulated wafers and +0.004 on the real wafers. Part of that comes from
  the extra 25k steps, so we trained a control: the same start (`fz_s41`), the same 25k extra steps and the same
  fine-tuning, but with augmentation left on (`runs/comp2/compare8.log`; 4,096 wafers per set, one view):

  | 25k extra steps with | selection | report |
  |---|---|---|
  | changed defect shapes (augmentation on, `fc_s141_ft`) | 0.9491 | 0.9469 |
  | **exact style (augmentation off, `fe_s141_ft`)** | **0.9591** | **0.9559** |

  The exact style itself is therefore worth about **+0.009**.
- **Answer fine-tuning** costs 0.002–0.003 on simulated wafers, as it adapts the network to the real wafers. Its step
  count was chosen once by 4-fold cross-validation on the 520 wafers (`runs/comp2/sp_s0/ft_cv.json`): real-wafer CV
  score 0.8621 without fine-tuning, 0.8604 / 0.8611 / 0.8633 / **0.8658** after 500 / 1,000 / 2,000 / **4,000**
  steps (+0.0037). The same 4,000 steps were used for both networks.

## 3. Decision rule: balanced-accuracy optimal vs plain argmax

The metric is balanced accuracy, so every answer is argmax P(y|x)/P(y) instead of argmax P(y|x).

| system | rule | set A | set B |
|---|---|---|---|
| final (N1 + N2, 8 views) | BA-optimal (ours) | **0.9589** | **0.9622** |
| | plain argmax | 0.9583 | 0.9558 |
| N1, 8 views | BA-optimal (ours) | **0.9569** | **0.9582** |
| | plain argmax | 0.9542 | 0.9542 |
| `nt_s51_ft` (§5), 8 views | BA-optimal (ours) | **0.8666** | **0.9128** |
| | plain argmax | 0.8560 | 0.9064 |

The rule gains up to +0.006 for the final system and up to +0.011 for the weaker network: the less certain the
network, the more the prior correction matters. It needs no training.

## 4. Q2 from the exact set posterior vs independent per-type probabilities

Q2 ("which of these three types is present") is answered by summing the posterior over the 44 admissible defect sets.
The ablation uses each type's own marginal probability instead, treated as independent.

| system | set posterior (ours) | independent marginals |
|---|---|---|
| final, set A / set B | 0.9589 / 0.9622 | 0.9587 / 0.9621 |
| `nt_s51_ft`, set A / set B | 0.8666 / 0.9128 | 0.8661 / 0.9127 |

The score difference is negligible (≤ 0.0005). The value of the set program is elsewhere:
- all five answers are marginals of one joint distribution, so they rarely contradict each other. The answers are still
  chosen one question at a time, so this is measured, not guaranteed: on set A (one view) no admissible defect set fits
  the answers of 0.07% of the wafers for the final ensemble, 0.9% for `nt_s51_ft`, 1.3% for `nt_s51` and 2.3% for a
  ViT-Tiny with five independent answer heads;
- it encodes the generator's constraints (at most 3 types; Near-full and Random always alone);
- it lets answer fine-tuning learn from the 520 wafers, which have answers but no masks.

## 5. Training data: does the network need to have seen the test's pieces?

`nt_s51_ft` has N1's architecture and is trained on WM-811K **minus the 2,578 wafers the test was built from** and
minus the 6,849 `simval` wafers of set A (`split_notest.npz`; built by `pipelines/ablation/train_no_test_sources.sh`).
Its recipe is shorter than N1's: stage A only, without the exact continuation (stage B), and 500 instead of 4,000
fine-tuning steps. It is an ablation only and is not part of the final system.

| network | trained on | set A | set B | 520 real (before fine-tuning) | Kaggle public |
|---|---|---|---|---|---|
| N1 `fe_s141_ft` | all 172,950 labelled WM-811K | 0.957 | 0.958 | 0.969 (`fe_s141`) | **0.954** |
| `nt_s51_ft` | WM-811K minus the test's 2,578 source wafers | 0.867 | 0.913 | 0.867 (`nt_s51`) | 0.804 |

- N1 is 0.09 better on set A and 0.15 better on Kaggle. Most of this gap comes from having seen the source patterns
  during training: the test wafers are compositions of public WM-811K patterns, and a network that has learned those
  patterns recognises them far more reliably. The gap also contains N1's longer recipe, so it is an upper bound for
  the effect of the sources alone.
- This is also a limitation: on defect shapes it has never seen, a score near 0.87 is a more realistic expectation
  than 0.96.
  Training on WM-811K is allowed by the rules; at test time the network only sees the image.
- For `nt_s51_ft`, set A holds unseen pattern shapes and set B seen ones; its gap (0.867 vs 0.913) shows that its
  errors come from unfamiliar shapes, not from the rendering.
- On an external dataset from another fab (MixedWM38) the picture reverses; see docs/SCORING.md.

The list of the 2,578 wafers (`runs/comp2/exclude_test.txt`) comes from an earlier analysis and is not needed by the
final system. It is used only to remove training data for this ablation; it gives no answer and is not used at
inference.

## 6. How the final ensemble was chosen

**Model size.** Kaggle public scores: 8 M parameters 0.924, 16 M 0.941, 23 M (N1) 0.954. This is a history of our
systems, not a controlled test of size: the larger networks were also trained longer, and N1 adds the exact
continuation.

**A pre-registered rule for going bigger.** N2 (32 M) was trained with N1's recipe, wider (fields 48), with 100k
instead of 150k base steps. Its answer fine-tuning ran out of memory on a 32 GB GPU, so it backpropagates the
simulated and real halves of each batch one after the other (`ft_split_backward`); the gradient is the same.

The rule was written before any result existed (`runs/comp2/DECISION_RULE_1220.txt`): pick the best candidate on a
selection set (training sources, seed 4242); it replaces N1 only if it is at least +0.005 better on an independent
report set (seed 999). Single view (`runs/comp2/compare10.log`):

| candidate | parameters | selection | report |
|---|---|---|---|
| N1 `fe_s141_ft` | 23 M | 0.9590 | 0.9559 |
| N2 `fw_s161_ft` | 32 M | 0.9584 | 0.9547 |
| N2 before fine-tuning `fw_s161` | 32 M | 0.9607 | 0.9576 |
| **N1 + N2 (average)** | 55 M | **0.9629** | 0.9586 |

The best on the selection set is N1 + N2, but it gains only +0.0027 on the report set, below the +0.005 bar. By the
pre-registered rule the final would have stayed N1 (Kaggle 0.953).

**What the public leaderboard said.** We then submitted the N1 + N2 average anyway, and two larger averages that were
also better on both simulated sets (`runs/comp2/compare11.log`):

| submission (8-view averages) | networks | selection | report | Kaggle public |
|---|---|---|---|---|
| N1 only | N1 | 0.9590 | 0.9559 | 0.953 |
| **final** | N1 + N2 | 0.9629 | 0.9586 | **0.963** |
| 3-network average | + `fe_s142_ft` (N1's recipe, second seed) | 0.9633 | 0.9607 | 0.961 |
| 4-network average | + `fw_s161` | 0.9640 | 0.9609 | 0.962 |

(Selection/report columns are one view per wafer, as in all comparisons.)

- Averaging N1 and N2 gains +0.010 on the public board, more than the +0.003 the simulated sets predicted. Part of it may be
  noise (500 wafers). A possible reason is that the two networks, which differ in width and seed, make less correlated
  errors on the test wafers than on our simulated ones; we have not tested this.
- The three averages are within noise of each other on 500 public wafers (one or two wafers' worth of answers).
- **We chose N1 + N2**: the simplest average, also the best of the three on the public board.
- **Use of the leaderboard:** choosing among these three averages used the public leaderboard. Every other choice (checkpoints,
  decision rule, fine-tuning steps, the candidates themselves) was made on simulated wafers or the 520 answered wafers.

## 7. Rotation and flip invariance

Answers changed (out of 5,000) when every test image is rotated or flipped, then re-predicted:

| inference | rot 90 | rot 180 | rot 270 | flip H | flip V | transpose | anti-transpose |
|---|---|---|---|---|---|---|---|
| N1, one pass, fp16 | 26 | 29 | 28 | 29 | 26 | 28 | 27 |
| N1, one pass, fp32 | 24 | 30 | 30 | 31 | 25 | 28 | 27 |
| **final, TA kit (`inference.py`)** | **0** | **0** | **0** | **0** | **0** | **0** | **0** |

The final kit output is byte-identical for all 8 orientations (md5 `d0b71cdba6ba5d05264959605689c792`, the submitted
file).

**Why one pass is not invariant.** The p4m network is exactly equivariant at initialisation. Training makes the
per-channel GroupNorm scale and shift differ between the 8 group copies (9–16 % of |w| on average), so a trained
network is only approximately invariant. Numerical precision is not the cause: fp32 changes as many answers as fp16.
The 8 canonical views, averaged in a fixed order in float64, make the output exactly invariant.

## 8. Where the remaining errors are

Set A, 8-view average. A "missed" type is present but absent from the most likely set; a "false" type is in that set
but not present.

| type | present | N1 missed / false | N2 missed / false | **final missed / false** |
|---|---|---|---|---|
| Edge-Loc | 1,131 | 47 / 49 | 50 / 43 | **49 / 41** |
| Scratch | 1,212 | 40 / 14 | 51 / 25 | **36 / 17** |
| Loc | 1,425 | 38 / 32 | 38 / 26 | **33 / 17** |
| Edge-Ring | 1,146 | 31 / 17 | 37 / 27 | **30 / 21** |
| Center | 1,365 | 17 / 20 | 12 / 22 | **12 / 20** |
| Donut | 1,351 | 4 / 0 | 1 / 0 | **3 / 0** |
| Near-full | 143 | 0 / 0 | 0 / 0 | **0 / 0** |
| Random | 130 | 0 / 1 | 0 / 1 | **0 / 1** |
| **total errors** | | 310 | 333 | **280** |

- The exact defect set is right on 95.3 % of wafers for the final system (N1 94.7 %, N2 94.5 %).
- The ensemble cuts errors mainly on Loc (−20 vs N1) and Scratch: where the two networks disagree, the average is
  more often right.
- Errors concentrate on localised, shape-ambiguous types: Edge-Loc vs Loc vs Edge-Ring, and thin Scratches hidden by
  other patterns. These are also the WM-811K classes with the most label noise.
- Global types (Near-full, Random, Donut) are essentially solved.
- By question (final, set A): Q1 0.980, Q2 0.985, Q3 0.941, Q4 0.924, Q5 0.973. Q3 (patterns in the edge zone) and Q4
  (share of the largest pattern) are the hardest; both depend on the exact extent of overlapping patterns.
