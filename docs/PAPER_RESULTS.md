# Where every result of the report comes from

```bash
python scripts/check_report.py       # CPU only, about 20 seconds, no data needed
```

This compares the numbers in the report's tables, figures and result text with the results stored in `runs/` and
recomputes the scores and bootstrap intervals from the stored answers. The full list is in
[PAPER_NUMBERS.md](PAPER_NUMBERS.md).

To recompute the stored results themselves, prepare the data (`bash pipelines/prepare_data.sh`), fetch the extra
checkpoints (`bash pipelines/get_extra_weights.sh`) and run the commands below. Times are for one RTX 4060 laptop GPU
unless noted; no command here trains a network.

| report | command | stored result |
|---|---|---|
| Table I | the task description | – |
| Table II, III, intervals, Section V-B | `python scripts/predict_set_a.py --out runs/re_set_a` (add `--check` to compare instead) | `runs/predictions/set_a/*.npz` |
| Table II, III, VLM rows | `python scripts/vlm_baseline.py eval` after training (see below) | `runs/predictions/set_a/vlm_*.npz`, `runs/vlm/` |
| Table IV, V, error analysis (V-G) | `python scripts/ablate.py runs/re_ablation` (1 h) | `runs/ablation/ablation.json` |
| Table V, row 2 (exact or varied style) | `python scripts/compare_ensembles.py --group exact=fe_s141_ft --group control=fc_s141_ft --out runs/re_compare8` | `runs/comp2/compare8/` |
| Table VI | `bash pipelines/external_test.sh` | `runs/ext/*.json` |
| Table VII, training | logs of the training runs | `runs/comp2/<tag>/train_info.json`, `val_log.csv` |
| Table VII, inference | the course's `run_submission.py` on `dist/submission.zip` | `runs/ablation/kit_report.json` |
| Figures 1–4 | `python scripts/report_figures.py` (needs Times New Roman) | `docs/figures/report/` |
| Section III, data counts | `python scripts/data_facts.py runs/re_data_facts.json` | `runs/ablation/data_facts.json` |
| Section III-C, 424 decompositions, Q3 / Q4 rules | `python scripts/comp2_make_split.py --out runs/re_split` | `runs/comp2/split.log` |
| Section V-D, cross-validation 0.862 → 0.866 | `bash pipelines/ablation/train_controls.sh cv` (training) | `runs/comp2/sp_s0/ft_cv.json` |
| Section V-D, contradicting answers | `python scripts/consistency.py runs/re_consistency.json` | `runs/ablation/consistency.json` |
| Section V-E, rotation and flip test | `python scripts/rotation_test.py runs/re_rotation.json`, then the same with `--final` | `runs/ablation/rotation.json` |
| Section VI, drift of the normalization weights | the same script | `runs/ablation/rotation.json` |
| Section VI, choice of the final system | `python scripts/compare_ensembles.py --group n1=fe_s141_ft --group both=fw_s161_ft,fe_s141_ft --out runs/re_compare10` | `runs/comp2/compare10/`, `compare11/`, `DECISION_RULE_1220.txt` |
| submitted answers | `bash pipelines/predict.sh` (10 min) | `reference/ensemble_d4_submission.csv` |

The leaderboard scores (0.963 public, 0.951 private) come from Kaggle and can only be seen there.

## Notes

- **Drift of the normalization weights (Section VI).** For a scale or shift with 8 orientation copies we take the range
  over the copies divided by the mean absolute value. The report's 9–16 % is the range over the first five
  normalization layers of N1 (scales). Over all 23 layers the scales differ by 15 % on average and the shifts by 45 %.
- **Training time (Table VII).** Stages A and B are in the logs. Stage C was timed by hand: about 10 minutes for N1 and
  2 hours for N2.
- **Interval ends** are bootstrap estimates and can move by 0.001 with another random seed.

## Training everything again

| networks | command | time (RTX 5090) |
|---|---|---|
| N1 | `FROM_SCRATCH=1 bash pipelines/train_exact.sh` | 17 h |
| N2 | `bash pipelines/train_large.sh` | 20 h |
| held-out network (Tables II, III, V, VI) | `bash pipelines/ablation/train_heldout.sh` | 17 h |
| style control, second seed, cross-validation | `bash pipelines/ablation/train_controls.sh style`, `seed2`, `cv` | 3 h, 17 h, 3 h |
| ResNet-18, ViT-Tiny | `bash pipelines/ablation/train_baselines.sh resnet18`, `vit_tiny` | 1.5 h, 7 h |
| VLM | `pip install transformers peft`, then `bash pipelines/ablation/train_baselines.sh vlm` | about 1.5 h |

GPU training is not bit-deterministic. Retrained networks give slightly different scores; the shipped checkpoints give
the numbers of the report.
