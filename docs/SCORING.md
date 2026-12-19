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
- **Certificate validation** (before the decoder was run on any test wafer), on the 520 answered wafers:

| search | certified | Q1 | Q2 | Q3 | Q4 | Q5 | wrong reconstructions |
|---|---|---|---|---|---|---|---|
| pass 1 | 422 / 520 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0 |
| + pass 2 | 514 / 520 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0 |
| + pass 3 | **520 / 520** | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0 |

  The one Q5 miss is a tie in the cause sheet, not a wrong reconstruction.

## Results of the three systems

| | generalist | exact | certified_hybrid |
|---|---|---|---|
| network | `nt_s51_ft` | `fe_s141_ft` | `fe_s141_ft` |
| selection score of the kept checkpoint (`train_info.json` `best_sim`) | 0.850 (held-out sources, step 62k) | 0.962 (`seen` sources, step 22k) | – |
| held-out simulated score after fine-tuning (`eval.json` written by `predict`, `sim`) | 0.867 | 0.956 | – |
| 520 answered wafers after fine-tuning (seen in fine-tuning, so not a test) | 0.999 | 1.000 | 1.000 |
| test wafers answered by the certificate | 0 | 0 | 999 |
| **Kaggle public (500 wafers)** | **0.804** | **0.954** | **0.998** |
| reference file | `reference/generalist_submission.csv` | `reference/exact_submission.csv` | `reference/certified_hybrid_submission.csv` |
| md5 of the reference file | edc1d912847a97685f8019be55307671 | 2cd7a0d4f9c9d357ca3b6e132504d37b | bb6361bb648a3ac041bcf7395ea52fb7 |

The certificates also act as an automatic answer key for the exact network: on the 965 wafers certified by passes 1–2,
`fe_s141_ft` agrees with the certificate on 95.6 % of the 4,825 answers. On the 34 wafers that only pass 3 certifies,
it agrees on 92.4 %.

## What each number measures

- **The certified hybrid (0.998)** is close to perfect because the host built the test wafers from WM-811K pieces,
  and the decoder can find those pieces in the public pool. It measures the decoder and the recovered rendering rules.
  It does not measure recognition of new wafers. We tested this directly (`scripts/retrieval_generalization.py`,
  `scripts/external_mixedwm38.py`):

| | certified | correct when certified |
|---|---|---|
| wafers rendered from held-out WM-811K sources, sources **in** the library | 979 / 1,000 | 100 % |
| same wafers, sources **not** in the library | 2 / 300 | 100 % |
| MixedWM38 (another fab, 38,015 wafers) | 0 / 38,015 | – |

- **The exact network (0.954)** trains on every WM-811K wafer, including the pieces of the test wafers. It is
  specialised to this pool.
- **The generalist network (0.804)** trains without any WM-811K wafer the test was built from:
  - The 2,578 excluded wafers are the 1,643 defect sources, 74 wafers that render to an identical pattern, and 861
    backgrounds.
  - They are listed in `runs/comp2/exclude_test.txt`, derived from the certificates by `scripts/source_audit.py` and
    `scripts/make_split_notest.py`; no test answer is used.
  - Its score is the honest estimate on wafers made of unseen pieces, and it agrees with its held-out simulated score
    (0.85–0.87).
  - On MixedWM38 it is the **better** network (34 in-range classes):

| network | Q1 | Q2 | exact defect set | largest type (0/1 type) |
|---|---|---|---|---|
| exact `fe_s141_ft` | 0.652 | 0.645 | 0.351 | 0.622 |
| generalist `nt_s51_ft` | **0.753** | **0.663** | **0.416** | **0.694** |

Chance is 0.25 for Q1 and Q2. Q3 and Q4 cannot be scored on MixedWM38 (no per-pattern masks). See `docs/METHOD.md` §5
for the full analysis.

## Earlier submissions (history)

| submission | what | Kaggle public |
|---|---|---|
| gen-1 | first network | 0.843 |
| final_ft | SetProgramNet, clean source split | 0.903 |
| fb_s30_ft | full WM-811K pool | 0.924 |
| fx_s40_ft | larger network | 0.941 |
| exact (`fe_s141_ft`) | exact recipe, continued training | 0.954 |
| generalist (`nt_s51_ft`) | trained without any test source | 0.804 |
| final10 hybrid | certificate on 965 wafers (passes 1–2), network on 35 | 0.996 |
| **certified_hybrid** (final11) | certificate on 999 wafers (passes 1–3), network on 1 | **0.998** |
