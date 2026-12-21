# Reproducing the systems

All commands run from the repository root in bash (Linux, or Git Bash on Windows). `PY=python3 bash ...` selects
another interpreter.

## 0. Environment

| | used by us | minimum |
|---|---|---|
| GPU | RTX 5090 32 GB (training, server), RTX 4060 8 GB (inference, laptop) | training: one GPU with ≥ 24 GB; inference: ≥ 6 GB |
| RAM | 8 GB container limit (server) | inference: 4 GB; training: ~700 MB per data worker |
| Software | Python 3.10/3.12, torch 2.5.1+cu121 (laptop), 2.7.1+cu128 (server) | see `requirements.txt` |

```bash
pip install -r requirements.txt
python scripts/check_env.py
```

## 1. Data

```bash
bash pipelines/prepare_data.sh
```

- Competition data goes to `data/`. If the `kaggle` CLI is installed the script downloads it; otherwise put the
  competition files there yourself.
- WM-811K comes from the official MIR Lab release, converted to `external/wm811k/wm811k.npz` (172,950 labelled
  wafers). It is used only by the training-data generator; inference never reads it.
  - With the Kaggle copy instead: `WM811K_PKL=path/LSWMD.pkl bash pipelines/prepare_data.sh`; it produces identical
    arrays.

Files shipped in `runs/` (no need to rebuild; the commands that made them are listed in §6):

| file | made by | reads |
|---|---|---|
| `runs/comp/reverse/bg_stats.json` | `scripts/comp_reverse_engineer.py` | train + examples wafers, WM-811K |
| `runs/comp2/split.npz` | `scripts/comp2_make_split.py` | WM-811K, train + examples |
| `runs/comp2/split_all.npz` | `scripts/make_split_all.py` | `split.npz` |
| `runs/comp2/exclude_test.txt`, `split_notest.npz` | our withdrawn retrieval analysis (branch `archive-retrieval`) | – (training split of the generalist only; see SCORING.md) |

## 2. Inference from the shipped checkpoints (exact reproduction)

```bash
bash pipelines/predict.sh all
```

| system | network | time (RTX 4060 / 5090) | output | expected |
|---|---|---|---|---|
| ensemble_d4 (final) | `runs/comp2/fe_s141_ft/best.pt` + `runs/comp2/fw_s161_ft/best.pt` (joined from `best.pt.part0` + `part1` by the script), 8 views each | ~4 min / ~1 min | `runs/comp2/out_ensemble_d4/submission.csv` | 5000/5000 equal to `reference/ensemble_d4_submission.csv` |
| exact_d4 | `runs/comp2/fe_s141_ft/best.pt`, 8 views | ~1 min / < 1 min | `runs/comp2/out_exact_d4/submission.csv` | 5000/5000 equal to `reference/exact_d4_submission.csv` |
| exact | `runs/comp2/fe_s141_ft/best.pt` | < 1 min | `runs/comp2/out_exact/submission.csv` | 5000/5000 equal to `reference/exact_submission.csv` |
| generalist | `runs/comp2/nt_s51_ft/best.pt` | < 1 min | `runs/comp2/out_generalist/submission.csv` | 5000/5000 equal to `reference/generalist_submission.csv` |

`predict` also writes `eval.json`, the network's held-out simulated score and its score on the 520 answered wafers.

**Rotation/flip check.** `scripts/comp2_run.py predict ... --views canon8` on a copy of `data/` whose test images
are all rotated or flipped gives a bit-identical `submission.csv`.

## 3. Training the exact network (`fe_s141_ft`)

```bash
bash pipelines/train_exact.sh                   # B + C from the shipped base network fz_s41 (~2.5 h)
FROM_SCRATCH=1 bash pipelines/train_exact.sh    # A + B + C (~17 h)
PREFIX=re_ bash pipelines/predict.sh exact_d4   # predict with the retrained network
```

The second network of `ensemble_d4` (`fw_s161_ft`, fields 48, 32.10 M parameters) is rebuilt with
`bash pipelines/train_large.sh` (same three stages; A is 100k steps; ~19 h and ~29.6 GB on one RTX 5090). Then
`PREFIX=re_ bash pipelines/predict.sh ensemble_d4`.

| stage | command (inside the script) | config | what | our time / peak GPU |
|---|---|---|---|---|
| A | `comp2_run.py train --tag fz_s41 --set seed=41` | `comp2_5090_fullxxl.yaml` | 150k steps, all WM-811K (`split_all`), aug 0.5, lr 1.5e-3, select `sim` | 13.6 h / 22.3 GB |
| B | `comp2_run.py train --tag fe_s141` | `comp2_5090_exact.yaml` | init from A, 25k steps, aug 0, lr 5e-4, seed 141, select `seen` | 2.7 h / 22.0 GB |
| C | `comp2_run.py finetune --tag fe_s141 --steps 4000` | `comp2_5090_exact.yaml` | answer fine-tuning on the 520 answered wafers | 10 min |

The 4,000 fine-tuning steps were chosen once by 4-fold CV on the reference run `sp_s0`
(`runs/comp2/sp_s0/ft_cv.json`, `ft_choice.json`) and reused.

## 4. Training the generalist network (`nt_s51_ft`)

```bash
bash pipelines/train_generalist.sh                   # uses the shipped split_notest.npz
PREFIX=re_ bash pipelines/predict.sh generalist
```

| stage | command | what | our time / peak GPU |
|---|---|---|---|
| train | `comp2_run.py train --config configs/comp2_5090_notest40.yaml --tag nt_s51 --set seed=51` | 150k steps, aug 0.5, lr 1.5e-3, select `sim` | 16.2 h / 22.0 GB |
| fine-tune | `comp2_run.py finetune --tag nt_s51` | 4-fold CV picks the steps (ours: 500), then fine-tunes | ~1 h (CV: 4 folds × up to 4,000 steps) |

`split_notest.npz` is `split.npz` with the 2,578 WM-811K wafers of `exclude_test.txt` (md5
1979aff278b95601994ab69c90b25f71) removed from its training sources.

## 5. What "consistent results" means here

| | bit-identical? |
|---|---|
| inference from the shipped checkpoints | **yes**: all four `submission.csv` files equal the submitted ones |
| `ensemble_d4` and `exact_d4` on rotated or flipped test images | **yes**: bit-identical output for all 7 transforms |
| data preparation, splits | **yes** (md5-checked) |
| retraining the networks | **no**: GPU kernels (atomics in convolutions and attention backward) and multi-process data loading are not bit-deterministic, so a retrained network differs slightly from ours. The recipe, seeds and data are the same, and the selection scores land within run-to-run noise of ours (two seeds of the same recipe: `compare9.log`, fe_s141_ft 0.9559 vs fe_s142_ft 0.9546 report score). |

The run records shipped for every network let you compare a retrained run step by step:
- `runs/comp2/<tag>/val_log.csv`: simulated scores every 2,000 steps;
- `history.json`: the losses;
- `train_info.json`: parameter count, peak memory, best score.

## 6. Exact history of our runs

`pipelines/history/` holds the scripts that produced the shipped runs on our server:

| script | system | what |
|---|---|---|
| `run_all7.sh` | exact (stage A) | `fz_s41` |
| `run_pilot8.sh`, `run_all9.sh` | exact (B, C) | `fe_s141`, its fine-tuning, the test prediction |
| `run_notest.sh` | generalist | `nt_s51` and its fine-tuning |
| `run_pred_nt.sh` | generalist | the test prediction |

They use the same `scripts/comp2_run.py` commands as `pipelines/*.sh`, with our server's paths and worker counts.

The data-preparation commands (already done; outputs shipped):

```bash
python scripts/comp_reverse_engineer.py --data data --wm external/wm811k/wm811k.npz --out runs/comp/reverse
python scripts/comp2_make_split.py                    # -> runs/comp2/split.npz (train 166,101 / simval 6,849)
python scripts/make_split_all.py                      # -> runs/comp2/split_all.npz (train = all 172,950)
```

## 7. TA Submission Kit

```bash
python submission/build_zips.py      # -> dist/ensemble_d4.zip, dist/exact_d4.zip, dist/exact.zip, dist/generalist.zip
```

Each zip follows the course kit:
- `uv sync --locked`, then `bash setup.sh`, then `uv run python inference.py --data_dir ... --output ...`.
- `setup.sh` only downloads the network weights from this repository and checks their SHA-256
  (`submission/methods/*.json`).
- `method.json` `"views": "canon8"` (ensemble_d4, exact_d4) or `"single"`; `"networks"` lists several networks
  (ensemble_d4), whose posteriors are averaged. A weight file over 100 MB has a list of part URLs; `setup.sh` joins
  the parts and checks the SHA-256 of the joined file.
- `WAFER_LOCAL_ASSETS=<folder with the .pt files>` skips the weight download.
