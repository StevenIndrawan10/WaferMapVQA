# Scoring, validation and results

## The task and the metric

Each of the 1,000 test wafers has five multiple-choice questions (A–D), so a submission has 5,000 rows
(`row_id,answer`):

| | Question | Options |
|---|---|---|
| Q1 | How many different defect pattern types are present? | 0 / 1 / 2 / 3 |
| Q2 | Which of the following defect patterns is present? | three types and "None of these three patterns" |
| Q3 | How many of the defect patterns are located mainly in the edge zone? | 0 / 1 / 2 or more |
| Q4 | What share of all failing dies belongs to the single largest defect pattern? | < 38 % / 38–49 % / 49–64 % / ≥ 64 % |
| Q5 | Which is NOT a possible cause of the pattern that covers the most failing dies? | causes from `cause_reference_sheet.csv`, or "None of these apply" |

The score is `(mean of BA(Q1), BA(Q2), BA(Q3), BA(Q4) + 0.1 · BA(Q5)) / 1.1`, where BA is balanced accuracy
(the mean recall over the true answer classes). It is implemented in `prism/comp/answer.py:competition_score`.
The Kaggle public leaderboard uses 500 of the test wafers and the private leaderboard the other 500.

Because the metric is balanced accuracy, the system picks the letter that maximises `P(y|x) / P(y)`, not `P(y|x)`
(docs/ARCHITECTURE.md §7; ablation in docs/ABLATIONS.md §3).

## How we validated

All choices were made on the data below, except one: the choice among three network averages used the public
leaderboard (docs/ABLATIONS.md §6).

- **Simulated wafers** (`SimVal`, `prism/comp2/engine.py`): wafers rendered by our inverse generator from WM-811K,
  with exact answers, scored with the competition metric.
  - During training, a monitoring set (2,048 wafers, fixed seed) chooses the checkpoint (`val_log.csv`).
  - Ablations use two sets of 4,096 wafers (set A, seed 777, `simval` sources; set B, seed 4242, training sources);
    see docs/ABLATIONS.md.
  - The answer priors P(y) of the decision rule are measured on simulated wafers.
- **The 520 answered wafers** are used for answer fine-tuning, with 4-fold cross-validation choosing the step count,
  and for reporting networks that were not fine-tuned on them. They are never used for checkpoint selection.
- **Pre-registered comparison** (`scripts/compare_ensembles.py`; logs `runs/comp2/compare*.log`): a candidate is
  chosen on a selection set (seed 4242) and reported on an independent set (seed 999); we switch only if it gains
  ≥ 0.005 (`runs/comp2/DECISION_RULE_1220.txt`).

## Results of the final system

| | final system (N1 + N2, 8-view average) |
|---|---|
| networks | N1 `fe_s141_ft` (23.25 M) + N2 `fw_s161_ft` (32.10 M) |
| checkpoint selection score (`train_info.json` `best_sim`, seen-source monitoring set) | N1 0.962 (step 22k), N2 0.964 (step 25k) |
| simulated set A / set B (4,096 wafers each; sources seen in training, new mixes) | 0.9589 / 0.9622 |
| per question, set A | Q1 0.980, Q2 0.985, Q3 0.941, Q4 0.924, Q5 0.973 |
| exact defect set correct, set A | 95.3 % |
| 520 answered wafers (seen in fine-tuning, so not a test) | 1.000 |
| answers changed when every test image is rotated or flipped (7 transforms) | **0 / 5,000** |
| **Kaggle public (500 wafers)** | **0.963** |
| reference file | `reference/ensemble_d4_submission.csv`, md5 `d0b71cdba6ba5d05264959605689c792` |
| **Kaggle private (the other 500 wafers)** | **0.951** (1st place) |
| TA kit, RTX 4060, torch 2.7.1 | 277 s, 0.69 GB peak GPU memory (torch), 1,310 MiB for the whole process, agreement 1.0 |
| the same, second run | 304 s, 1,421 MiB for the whole process, agreement 1.0 |

How each component contributes, and how the ensemble was chosen: docs/ABLATIONS.md.

## Rotation and flip invariance

The TA may re-run `inference.py` on rotated or flipped test images, which changes no true answer. We ran exactly this
with the built kit (`dist/submission.zip`, the TA's `run_submission.py` setup) for all 7 non-identity transforms
(90/180/270° rotations, horizontal and vertical flips, both diagonal flips), on pixel-exact transformed copies of the
1,000 test PNGs:

| transform | identity | rot 90 | rot 180 | rot 270 | flip H | flip V | transpose | anti-transpose |
|---|---|---|---|---|---|---|---|---|
| kit output file | = submitted | identical | identical | identical | identical | identical | identical | identical |

All 8 output files have md5 `d0b71cdba6ba5d05264959605689c792`. One forward pass per wafer would change 24–31 of the
5,000 answers per transform (N1; docs/ABLATIONS.md §7). The image decoding itself is exact: all 1,000 rotated grids are
exact rotations of the originals.

## External test: MixedWM38

MixedWM38 (Wang et al., IEEE TSM 2020) is a public mixed-type wafer dataset from a **different fab** (partly
GAN-balanced; 38,015 wafers, 38 labels: 1 normal, 8 single types, 13 pairs, 12 triples, 4 with four types), never used for training or model selection (`scripts/external_mixedwm38.py`; results in `runs/ext/`).
Only questions whose answer follows from its image-level labels can be scored: Q1, Q2 (competition-style), the exact
defect set, and the largest type on 0/1-type wafers. 34,015 wafers in 34 classes within the competition's set space
(per-class mean, so every class counts equally; one view per wafer):

| network | Q1 | Q2 | exact defect set | largest type (0/1 type) |
|---|---|---|---|---|
| N1 `fe_s141_ft` | 0.652 | 0.645 | 0.351 | 0.622 |
| N2 `fw_s161_ft` | 0.679 | 0.659 | 0.373 | 0.661 |
| **final, N1 + N2** | 0.673 | 0.657 | 0.374 | 0.655 |
| `nt_s51_ft` (ablation network, docs/ABLATIONS.md §5) | **0.753** | **0.663** | **0.416** | **0.694** |

- Chance is 0.25 for Q1 and Q2. Q3 and Q4 cannot be scored (no per-pattern masks).
- For comparison, the final system scores 0.979 (Q1) and 0.985 (Q2) on 4,096 simulated WM-811K wafers (set B, one
  view).
- All networks transfer well above chance to another fab without any adaptation, but well below their in-domain
  scores.
- The ablation network, trained on less WM-811K data, transfers best. A likely reason is that the final networks,
  trained on the whole pool and for longer, are more specialised to WM-811K's pattern shapes. That helps on the
  competition and hurts on another fab.

## Kaggle public scores on the way to the final system

| submission | what | Kaggle public |
|---|---|---|
| gen-1 | first network | 0.843 |
| final_ft | SetProgramNet, clean source split | 0.903 |
| fb_s30_ft | full WM-811K pool (8 M parameters) | 0.924 |
| fx_s40_ft | larger network (16 M) | 0.941 |
| N1 `fe_s141_ft`, one pass | exact recipe, continued training (23 M) | 0.954 |
| N1, 8-view average | exactly rotation/flip invariant (16 answers differ from one pass) | 0.953 |
| 3-network / 4-network averages | see docs/ABLATIONS.md §6 | 0.961 / 0.962 |
| **final: N1 + N2, 8-view average** | mean posterior of the 23 M and 32 M networks | **0.963** |

Figure: `docs/figures/fig_kaggle.png`.
