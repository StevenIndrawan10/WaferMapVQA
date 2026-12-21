# Report and presentation guide

Everything needed for the CVPR-format report (≤ 8 pages) and the presentation, with where each number comes from.
All numbers are in the docs and the shipped result files; nothing here is new.

**Title.** SetProgramNet: Answering Wafer-Map Questions with an Exact Posterior over Defect Sets

## Key claims (one sentence each, with evidence)

| claim | number | evidence |
|---|---|---|
| A purely visual method scores 0.963 on the public leaderboard | 0.963 | docs/SCORING.md, `reference/ensemble_d4_submission.csv` |
| It is exactly invariant to rotations and flips of the test images | 0 / 5,000 answers change, 7 transforms | docs/SCORING.md "Rotation and flip invariance" |
| It is small and fast compared with VLMs | 55.35 M parameters; 331 s and 0.69 GB GPU for 1,000 wafers on an RTX 4060 | docs/SCORING.md; fine-tuned 4–9 B VLMs score 0.55–0.56 (course kickoff slides) |
| Training on rendered wafers + fine-tuning on 520 answered wafers is enough | 520 labelled wafers only | docs/ARCHITECTURE.md §2, §4 |
| The exact continuation is the largest training gain | +0.011 simulated, +0.004 real | docs/ABLATIONS.md §2 |
| Averaging two different networks helps most on real wafers | +0.010 public (vs +0.003 simulated) | docs/ABLATIONS.md §1, §6 |
| The balanced-accuracy decision rule is free accuracy | up to +0.006 (final), +0.011 (weaker network) | docs/ABLATIONS.md §3 |
| The set program makes the answers consistent | 5 answers = marginals of one posterior | docs/ARCHITECTURE.md §3, docs/ABLATIONS.md §4 |
| Seeing the public source patterns is worth ~0.15 in-domain, but costs out-of-domain | 0.954 vs 0.804 public; MixedWM38 Q1 0.652 vs 0.753 | docs/ABLATIONS.md §5, docs/SCORING.md "External test" |

## Suggested report structure (8 pages)

1. **Introduction** (0.75 p): the task, the five questions, the metric; why a VLM is a poor fit (0.55–0.56); our idea
   in one sentence; contributions (below).
2. **Related work** (0.5 p): WM-811K classification, mixed-type wafer recognition (MixedWM38), group-equivariant CNNs
   (Cohen & Welling 2016), U-Net, DETR-style queries, learning from answers through latent programs (neural module
   networks), label-shift / prior correction for balanced accuracy, the WaferMapVQA paper (docs/paper_comparison.md).
3. **Method** (2.5 p): docs/ARCHITECTURE.md §1–7, with Figure 1 (pipeline) and Figure 2 (generator samples).
4. **Experiments** (3 p): setup and metric (docs/SCORING.md); main result; ablation table (docs/ABLATIONS.md §1–4);
   training data and external test (§5, MixedWM38); ensemble choice (§6); invariance (§7); error analysis (§8).
5. **Discussion and limitations** (0.75 p): specialisation to the WM-811K pool (MixedWM38); one choice used the public
   leaderboard (§6); Q3/Q4 remain hardest; retraining is not bit-deterministic.
6. **Conclusion** (0.25 p).

**Contributions** (for the introduction):
1. An inverse generator that renders unlimited competition-style wafers with exact masks and answers from public
   WM-811K.
2. SetProgramNet: a p4m-equivariant network with an exact posterior over the 44 admissible defect sets, from which all
   five answers follow as consistent marginals, trainable from answers alone.
3. Exact rotation/flip invariance at inference by a canonical 8-view average, verified on the test images.
4. A balanced-accuracy-optimal decision rule and a two-network average, with ablations of every component.

## Tables to include

| table | source |
|---|---|
| Main result and components (N1, N2, 1 view / 8 views, set A / set B, Kaggle) | docs/ABLATIONS.md §1 |
| Training stages (A → B → C) | docs/ABLATIONS.md §2 |
| Decision rule and Q2 ablations | docs/ABLATIONS.md §3–4 |
| Training data + MixedWM38 | docs/ABLATIONS.md §5, docs/SCORING.md |
| Ensemble choice (pre-registered rule, public board) | docs/ABLATIONS.md §6 |
| Errors per defect type | docs/ABLATIONS.md §8 |
| Network sizes and training cost | docs/ARCHITECTURE.md §3–4 |

## Figures (`docs/figures/`, made by `python scripts/make_figures.py`)

| file | content | where |
|---|---|---|
| `fig_generator.png` | wafers rendered by the inverse generator (0–3 types) with their pattern masks | Method |
| `fig_training.png` | simulated score during training, N1 and N2, with the start of the exact continuation | Experiments |
| `fig_ablation.png` | components of the final system on simulated sets A and B | Experiments |
| `fig_kaggle.png` | Kaggle public score of our visual submissions over time | Experiments or slides |

The pipeline figure (test PNG → grid → two networks × 8 views → set posterior → answers) is best drawn by hand from
the diagram at the top of docs/ARCHITECTURE.md. Competition test images may not be redistributed, so example wafers in
the report should be generated ones (`fig_generator.png`).

## Presentation outline (about 12 slides)

1. Title: SetProgramNet; Kaggle public 0.963, exactly invariant to rotations and flips.
2. The task: one wafer, five questions, balanced-accuracy metric.
3. Why not a VLM: 0.55–0.56, inconsistent answers, no invariance.
4. Idea: render training wafers from WM-811K (`fig_generator.png`).
5. SetProgramNet: equivariant U-Net → 44-set posterior → five answers as marginals.
6. Training: stages A/B/C (`fig_training.png`).
7. Inference: two networks × 8 canonical views; balanced-accuracy rule.
8. Results: 0.963, and the submission history (`fig_kaggle.png`).
9. Ablations (`fig_ablation.png` + decision rule).
10. Invariance test: 8 orientations, byte-identical output.
11. Generalisation and limits: the ablation network and MixedWM38.
12. Conclusion and fairness (visual only, no lookup, reproducible kit).
