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

Because the metric is balanced accuracy, every system picks the letter that maximises `P(y|x) / P(y)`, not
`P(y|x)` (see ARCHITECTURE.md §4).

## How we validated without the leaderboard

- **Simulated held-out wafers** (`SimVal`, `prism/comp2/engine.py`):
  - 2,048 wafers rendered by the inverse generator from the 6,849 WM-811K sources held out of training (`simval`),
    fixed seed; they are scored with the competition metric.
  - These choose checkpoints, and they give the answer priors.
  - A second set built from training sources ("seen") is how the test was built; the exact network selects on it.
- **The 520 answered wafers** are used only for answer fine-tuning (with 4-fold CV choosing the step count) and for
  reporting. They are never used for checkpoint selection.
- **Pre-registered comparison** (`scripts/compare_ensembles.py`; logs `runs/comp2/compare8.log`, `compare9.log`):
  - A candidate is chosen on a selection set (seed 4242) and reported on an independent set (seed 999).
  - We switch to a new candidate only if it gains ≥ 0.005.

## Results

| | ensemble_d4 (final) | exact_d4 | exact | generalist |
|---|---|---|---|---|
| network | mean of `fe_s141_ft` and `fw_s161_ft`, 8-view average each | `fe_s141_ft`, 8-view average | `fe_s141_ft`, one pass | `nt_s51_ft`, one pass |
| selection score of the kept checkpoint (`train_info.json` `best_sim`) | 0.962 / 0.964 (`seen` sources) | 0.962 (`seen` sources, step 22k) | 0.962 | 0.850 (held-out sources, step 62k) |
| held-out simulated score after fine-tuning (seed 777, held-out sources) | 0.959 | 0.957 | 0.957 | 0.867 |
| simulated selection / report sets (seeds 4242 / 999, training sources; one view) | 0.963 / 0.959 | 0.958 / 0.960 | 0.958 / 0.960 | – |
| 520 answered wafers after fine-tuning (seen in fine-tuning, so not a test) | 1.000 | 1.000 | 1.000 | 0.999 |
| answers changed when every test image is rotated or flipped (worst of 7 transforms) | **0 / 5,000** | **0 / 5,000** | 29 / 5,000 | – |
| **Kaggle public (500 wafers)** | **0.963** | **0.953** | **0.954** | **0.804** |
| reference file | `reference/ensemble_d4_submission.csv` | `reference/exact_d4_submission.csv` | `reference/exact_submission.csv` | `reference/generalist_submission.csv` |
| md5 of the reference file | d0b71cdba6ba5d05264959605689c792 | d0e30aae2ad1a65c4d3d7121f70b1f68 | 2cd7a0d4f9c9d357ca3b6e132504d37b | edc1d912847a97685f8019be55307671 |

`ensemble_d4` and `exact_d4` differ in 86 of the 5,000 test answers. How the ensemble became the final (pre-registered
rule, then the public board) is in docs/ABLATIONS.md §7b–7c. In the TA's kit runner on an RTX 4060 (torch 2.7.1),
`ensemble_d4` takes 331 s with 0.69 GB peak GPU memory (torch), 1 wafer x 8 views per batch, and reproduces the
reference file exactly (agreement 1.0).

`exact_d4` and `exact` differ in 16 of the 5,000 test answers. `exact_d4` runs in strict fp32 (no autocast, no TF32), about 1.5 min and 0.4 GB on an RTX 4060 in the kit (2 wafers per batch; batch sizes 8 to 256 give byte-identical answers, with torch 2.5.1 and 2.7.1).

## Rotation and flip invariance

The TA may re-run `inference.py` on rotated or flipped test images, which changes no true answer. We ran exactly this
for all 7 non-identity transforms (90/180/270° rotations, horizontal and vertical flips, both diagonal flips), on
pixel-exact transformed copies of the 1,000 test PNGs:

| transform | rot 90 | rot 180 | rot 270 | flip H | flip V | transpose | anti-transpose |
|---|---|---|---|---|---|---|---|
| `exact`, answers changed (of 5,000) | 26 | 29 | 28 | 29 | 26 | 28 | 27 |
| `exact_d4`, answers changed | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `exact_d4` kit output file (`inference.py`, RTX 4060) | identical | identical | identical | identical | identical | identical | identical |

Why `exact` is not exactly invariant is explained in ARCHITECTURE.md §3: trained GroupNorm scales break the network's
built-in symmetry slightly. The image decoding itself is exact: all 1,000 rotated grids are exact rotations of the
originals.

Does the 8-view average change accuracy? We compared it with one forward pass on the same simulated validation sets
used for all our decisions (no test data, no leaderboard; `fe_s141_ft`, 4,096 wafers each):

| simulated set | one pass | 8-view average | difference |
|---|---|---|---|
| held-out sources (seed 777) | 0.9565 | 0.9569 | +0.0004 |
| selection, training sources (seed 4242) | 0.9584 | 0.9582 | −0.0001 |
| report, training sources (seed 999) | 0.9598 | 0.9598 | −0.0001 |

The difference is within noise. We adopted the 8-view average because it makes the answers exactly invariant, not
for its score.

## What each number measures

- **SetProgramNet-Exact (0.954)** trains on every labelled WM-811K wafer, rendered into competition-style wafers.
  These include the pieces the host used for the test wafers. Training on WM-811K is allowed, but this network is
  specialised to this pool.
- **SetProgramNet-Generalist (0.804)** is the same architecture trained without any WM-811K wafer the test was
  built from:
  - The 2,578 excluded wafers are the 1,643 defect sources, 74 wafers that render to an identical pattern, and 861
    backgrounds. They are listed in `runs/comp2/exclude_test.txt`.
  - The list was produced by our withdrawn retrieval analysis (branch `archive-retrieval`). It only removes training
    data, gives no answer, and is not used at inference.
  - Its score is our estimate on wafers made of unseen pieces, and it agrees with its held-out simulated score
    (0.85–0.87).
  - On MixedWM38, an external dataset from another fab that was never used for training or selection
    (`scripts/external_mixedwm38.py`, 34 in-range classes), it is the **better** network:

| network | Q1 | Q2 | exact defect set | largest type (0/1 type) |
|---|---|---|---|---|
| exact `fe_s141_ft` | 0.652 | 0.645 | 0.351 | 0.622 |
| generalist `nt_s51_ft` | **0.753** | **0.663** | **0.416** | **0.694** |

Chance is 0.25 for Q1 and Q2. Q3 and Q4 cannot be scored on MixedWM38 (no per-pattern masks). Both networks transfer
well above chance to another fab without any adaptation, but well below their in-domain scores.

## Submission history

| submission | what | Kaggle public |
|---|---|---|
| gen-1 | first network | 0.843 |
| final_ft | SetProgramNet, clean source split | 0.903 |
| fb_s30_ft | full WM-811K pool | 0.924 |
| fx_s40_ft | larger network | 0.941 |
| exact (`fe_s141_ft`) | exact recipe, continued training | 0.954 |
| generalist (`nt_s51_ft`) | trained without any test source | 0.804 |
| (withdrawn) retrieval hybrids | reconstructed test wafers from WM-811K; not a visual method, withdrawn after the TA's 12/20 clarification; code only on branch `archive-retrieval` | 0.996, 0.998 |
| exact_d4 | exact network, 8-view average (16 answers differ from exact) | 0.953 |
| 3-network / 4-network averages | see docs/ABLATIONS.md §7c | 0.961 / 0.962 |
| **ensemble_d4** (final) | mean of the exact (23 M) and exact-large (32 M) networks, 8-view average each | **0.963** |
