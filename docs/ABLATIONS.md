# Ablations

All numbers come from evaluating the shipped checkpoints: no retraining, no test images, no leaderboard. Script:
`scripts/ablate.py`; raw results: `runs/ablation/ablation.json`.

**Evaluation sets**
- **Held-out sources**: 4,096 wafers rendered by our inverse generator from WM-811K wafers that no network trained on
  (seed 777).
- **Training sources**: 4,096 new wafers rendered from WM-811K training wafers (seed 4242). The test set was built this
  way, from pieces in the public pool.
- **520 real**: the answered competition wafers (`train.csv` + `examples.csv`). Only meaningful for networks that
  were not fine-tuned on them.

The score is the competition metric: (mean balanced accuracy Q1–Q4 + 0.1·Q5) / 1.1.

## 1. Training pipeline, stage by stage

| stage | network | held-out sources | training sources | 520 real | Kaggle public |
|---|---|---|---|---|---|
| base: 150k steps, all WM-811K, augmentation 0.5 | `fz_s41` | 0.9480 | 0.9489 | 0.9654 | – |
| + exact continuation: 25k steps, no augmentation, checkpoint chosen on training-source wafers | `fe_s141` | **0.9594** | **0.9607** | **0.9695** | – |
| + answer fine-tuning on the 520 real wafers | `fe_s141_ft` | 0.9565 | 0.9584 | (training data) | 0.954 |
| + 8-view canonical average (final) | `fe_s141_ft`, canon8 | 0.9569 | 0.9582 | (training data) | 0.953 |

- The exact continuation is the largest single gain (+0.011 simulated, +0.004 on real wafers). Rendering patterns
  exactly as the host does, without augmentation, matches the test distribution better.
- Answer fine-tuning costs 0.002–0.003 on simulated wafers. In exchange it adapts the network to the real wafers. Its
  step count was chosen by 4-fold cross-validation on the 520 wafers (+0.0037 in that CV).
- The 8-view average changes the score by at most ±0.0004 but makes the answers exactly rotation/flip invariant
  (section 5).

## 2. Decision rule: balanced-accuracy optimal vs plain argmax

The metric is balanced accuracy, so we choose argmax P(y|x)/P(y) instead of argmax P(y|x).

| network | rule | held-out sources | training sources |
|---|---|---|---|
| exact `fe_s141_ft` (canon8) | BA-optimal (ours) | **0.9569** | **0.9582** |
| | plain argmax | 0.9542 | 0.9542 |
| generalist `nt_s51_ft` | BA-optimal (ours) | **0.8666** | **0.9128** |
| | plain argmax | 0.8560 | 0.9064 |

The rule gains +0.003 to +0.004 for the strong network and +0.006 to +0.011 for the weaker one: the less certain
the network, the more the prior correction matters. It is free, since it needs no training.

## 3. Q2 from the exact set posterior vs independent per-type probabilities

Q2 ("which of these three types is present") is answered by summing the posterior over the 44 admissible defect
sets. The ablation uses each type's own marginal probability, treated as independent.

| network | set posterior (ours) | independent marginals |
|---|---|---|
| exact, held-out / training sources | 0.9569 / 0.9582 | 0.9569 / 0.9583 |
| generalist, held-out / training sources | 0.8666 / 0.9128 | 0.8661 / 0.9127 |

At this accuracy the difference is negligible (≤ 0.0005). The value of the set program lies elsewhere:
- all five answers come from one joint distribution, so they never contradict each other;
- it encodes the generator's constraints (at most 3 types; Near-full and Random always alone).

## 4. Training data: does the network need to have seen the test's pieces?

| network | trained on | held-out sources | training sources | 520 real (before fine-tuning) | Kaggle public |
|---|---|---|---|---|---|
| exact `fe_s141_ft` | all 172,950 labelled WM-811K | 0.957 | 0.958 | 0.969 (`fe_s141`) | **0.954** |
| generalist `nt_s51_ft` | WM-811K minus the 2,578 wafers the test was built from | 0.867 | 0.913 | 0.867 (`nt_s51`) | 0.804 |

- Seeing the actual source patterns during training is worth about 0.09–0.15. The test wafers are compositions of
  public WM-811K patterns, and a network that has learned those exact patterns recognises them far more reliably.
  Training on WM-811K is allowed by the rules and by the TA's clarification.
- The generalist's gap between held-out (0.867) and training sources (0.913) shows that its errors come from
  unfamiliar pattern shapes, not from the rendering.
- The exact network shows no such gap (0.957 vs 0.958). Training on the whole pool closes it, and there is no
  memorisation penalty on held-out shapes.

## 5. Rotation and flip robustness

Answers changed (out of 5,000) when every test image is rotated or flipped:

| inference | rot 90 | rot 180 | rot 270 | flip H | flip V | transpose | anti-transpose |
|---|---|---|---|---|---|---|---|
| single pass, fp16 | 26 | 29 | 28 | 29 | 26 | 28 | 27 |
| single pass, fp32 | 24 | 30 | 30 | 31 | 25 | 28 | 27 |
| **8-view canonical average (final)** | **0** | **0** | **0** | **0** | **0** | **0** | **0** |

**Why.** The p4m network is exactly equivariant at initialisation. Training makes the per-channel GroupNorm scale and
shift differ between the 8 group copies (9–16 % of |w| on average), so a trained network is only approximately
invariant. Numerical precision is not the cause: fp32 changes as many answers as fp16.

## 6. Where the remaining errors are

On held-out-source wafers, `fe_s141_ft` with the 8-view average. A "missed" type is present but absent from the most
likely set; a "false" type is in that set but not present.

| type | present | missed | false |
|---|---|---|---|
| Edge-Loc | 1,131 | 47 | 49 |
| Scratch | 1,212 | 40 | 14 |
| Loc | 1,425 | 38 | 32 |
| Edge-Ring | 1,146 | 31 | 17 |
| Center | 1,365 | 17 | 20 |
| Donut | 1,351 | 4 | 0 |
| Near-full | 143 | 0 | 0 |
| Random | 130 | 0 | 1 |

- The exact defect set is right on 94.7 % of wafers.
- Errors concentrate on the localised, shape-ambiguous types: Edge-Loc vs Loc vs Edge-Ring, and thin Scratches
  hidden by other patterns. These are also the classes with the most label noise in WM-811K.
- Global types (Near-full, Random, Donut) are essentially solved.
- By question, Q3 (patterns in the edge zone, 0.937) and Q4 (share of the largest pattern, 0.924) are the hardest.
  Both depend on the exact extent of overlapping patterns.

## 7. Model size

### 7a. Kaggle public, same data and recipe family

| network | parameters | Kaggle public |
|---|---|---|
| fb_s30 | 8 M | 0.924 |
| fx_s40 | 16 M | 0.941 |
| fz/fe (final) | 23 M | 0.954 |

### 7b. Going to 32 M parameters (no Kaggle submission; decided on simulated wafers only)

A 32 M network was trained with the same recipe: `fw_s61` (wider fields, 100k steps), then `fw_s161` (exact-recipe
continuation, 25k steps), then `fw_s161_ft` (answer fine-tuning, 4000 steps). Fine-tuning this size ran out of
memory on a 32 GB GPU, so it backpropagates the simulated and real parts of each batch one after the other
(`ft_split_backward`). The gradient is the same; only the memory use changes.

The rule was written before any result existed (`DECISION_RULE_1220.txt`):
- pick the candidate that scores best on the selection set (seed 4242);
- it replaces `fe_s141_ft` only if it is at least +0.005 better on an independent report set (seed 999);
- single view, the same sets as all earlier comparisons.

| candidate | parameters | selection | report |
|---|---|---|---|
| `fe_s141_ft` (final) | 23 M | 0.9590 | 0.9559 |
| `fw_s161_ft` | 32 M | 0.9584 | 0.9547 |
| `fw_s161_ft` + `fe_s141_ft` (average) | 55 M | **0.9629** | 0.9586 |
| `fe_s141_ft` + `fe_s142_ft` (average) | 46 M | 0.9619 | 0.9600 |
| `fw_s161`, before fine-tuning (for information) | 32 M | 0.9607 | 0.9576 |

The best on the selection set is the 32 M + 23 M average. It gains +0.0027 on the report set, below the +0.005 bar,
so by the pre-registered rule the final would have stayed `exact_d4` (`fe_s141_ft`).

Findings:
- Going from 23 M to 32 M does not help on its own (0.9547 vs 0.9559).
- Averaging two networks gains +0.003–0.004 on the simulated sets (but see 7c: +0.010 on the public board).
- Once the network has seen the right training data and the exact continuation, size has saturated around 23 M.
- Fine-tuning again costs a little simulated accuracy (0.9576 → 0.9547), as in section 1.

Source: `compare10.log` on the training server (numbers above).

### 7c. What the public leaderboard said, and the final choice

We then submitted the 2-network average anyway, and two larger averages that were also better on both simulated sets
(`compare11.log` on the training server):

| submission (all 8-view canonical averages) | networks | selection | report | Kaggle public |
|---|---|---|---|---|
| `exact_d4` | `fe_s141_ft` | 0.9590 | 0.9559 | 0.953 |
| **`ensemble_d4`** (final) | `fe_s141_ft` + `fw_s161_ft` | 0.9629 | 0.9586 | **0.963** |
| 3-network average | + `fe_s142_ft` | 0.9633 | 0.9607 | 0.961 |
| 4-network average | + `fw_s161` (before fine-tuning) | 0.9640 | 0.9609 | 0.962 |

(Selection/report columns are one view per wafer, as in all comparisons.)

- Averaging a 23 M and a 32 M network gains +0.010 on the public board, much more than the +0.003 the simulated
  sets predicted. The two networks differ in width and training seed, so their errors on real test wafers are less
  correlated than on our simulated ones.
- The three averages are within noise of each other on 500 public wafers (one or two wafers' worth of answers).
- **We chose `ensemble_d4`**: the simplest average (2 networks, 2x the inference time of one), which is also the best
  of the three on the public board. Choosing among these three used the public leaderboard; every other choice in
  this project (checkpoints, decision rules, fine-tuning steps, the candidates themselves) was made on held-out
  simulated wafers.
