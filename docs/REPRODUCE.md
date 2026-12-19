# Reproducing the three systems

All commands run from the repository root in bash (Linux, or Git Bash on Windows). `PY=python3 bash ...` selects
another interpreter.

## 0. Environment

| | used by us | minimum |
|---|---|---|
| GPU | RTX 5090 32 GB (training, server), RTX 4060 8 GB (inference, laptop) | training: one GPU with ≥ 24 GB; inference: ≥ 6 GB |
| RAM | 8 GB container limit (server) | 8 GB (retrieval pass 3 peaks at ~7 GB); training: ~700 MB per data worker |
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
  wafers) and `unlab40.npz` (437,704 unlabelled wafers).
  - The labelled wafers are used by training and retrieval; the unlabelled ones only by retrieval pass 3.
  - With the Kaggle copy instead: `WM811K_PKL=path/LSWMD.pkl bash pipelines/prepare_data.sh`; it produces identical
    arrays.

Files shipped in `runs/` (no need to rebuild; the commands that made them are listed in §6):

| file | made by | reads |
|---|---|---|
| `runs/comp/reverse/bg_stats.json` | `scripts/comp_reverse_engineer.py` | train + examples wafers, WM-811K |
| `runs/comp2/split.npz` | `scripts/comp2_make_split.py` | WM-811K, train + examples |
| `runs/comp2/split_all.npz` | `scripts/make_split_all.py` | `split.npz` |
| `runs/comp2/retrieval_test*.npz` | `pipelines/retrieve_test.sh` | test images, WM-811K |
| `runs/comp2/audit_test.json`, `exclude_test.txt`, `split_notest.npz` | `source_audit.py`, `make_split_notest.py` | certificates, WM-811K |

## 2. Inference from the shipped checkpoints (exact reproduction)

```bash
bash pipelines/predict.sh all
```

| system | network | time (RTX 4060 / 5090) | output | expected |
|---|---|---|---|---|
| generalist | `runs/comp2/nt_s51_ft/best.pt` | < 1 min | `runs/comp2/out_generalist/submission.csv` | 5000/5000 equal to `reference/generalist_submission.csv` |
| exact | `runs/comp2/fe_s141_ft/best.pt` | < 1 min | `runs/comp2/out_exact/submission.csv` | 5000/5000 equal to `reference/exact_submission.csv` |
| certified_hybrid | `fe_s141_ft` + `runs/comp2/retrieval_test_all.npz` | < 1 min | `runs/comp2/out_certified_hybrid/submission.csv` | 5000/5000 equal to `reference/certified_hybrid_submission.csv` |

`predict` also writes `eval.json`, the network's held-out simulated score and its score on the 520 answered wafers.

**Recompute the certificates** (the retrieval part of certified_hybrid):

```bash
bash pipelines/retrieve_test.sh
RETRIEVAL=runs/comp2/re_retrieval_all.npz bash pipelines/predict.sh certified_hybrid
```

Expected logs (`runs/comp2/retr_test.log`, `retr_test_p3.log` are ours):

| pass | log line | time (5090 server / RTX 4060 laptop) |
|---|---|---|
| 1 | `1000/1000 solved 663` | 3 min / 12 min |
| 2 | `after wide retry: solved 965/1000` | 4 min / 16 min |
| 3 | `solved 34/35; ... conflicting explanations 1` | 3 min / ~10 min, plus ~2 min to build the library with the unlabelled wafers |

The script ends with `identical to the shipped certificates: True`. On our machines the laptop (RTX 4060) and the
server (RTX 5090) produced identical certificates.

## 3. Training the exact network (`fe_s141_ft`)

```bash
bash pipelines/train_exact.sh                   # B + C from the shipped base network fz_s41 (~2.5 h)
FROM_SCRATCH=1 bash pipelines/train_exact.sh    # A + B + C (~17 h)
PREFIX=re_ bash pipelines/predict.sh exact      # predict with the retrained network
```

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
REBUILD_SPLIT=1 bash pipelines/train_generalist.sh   # first rebuilds the excluded list from the certificates
PREFIX=re_ bash pipelines/predict.sh generalist
```

| stage | command | what | our time / peak GPU |
|---|---|---|---|
| split (optional) | `source_audit.py --split test --cert retrieval_test_all.npz` then `make_split_notest.py --split_out ...` | the 2,578 WM-811K wafers the certified test wafers were built from; removed from `split.npz` train → 163,617 sources | 5 min |
| train | `comp2_run.py train --config configs/comp2_5090_notest40.yaml --tag nt_s51 --set seed=51` | 150k steps, aug 0.5, lr 1.5e-3, select `sim` | 16.2 h / 22.0 GB |
| fine-tune | `comp2_run.py finetune --tag nt_s51` | 4-fold CV picks the steps (ours: 500), then fine-tunes | ~1 h (CV: 4 folds × up to 4,000 steps) |

We checked that rebuilding the split reproduces `exclude_test.txt` (md5 1979aff278b95601994ab69c90b25f71) and
`split_notest.npz` exactly.

## 5. What "consistent results" means here

| | bit-identical? |
|---|---|
| inference from the shipped checkpoints | **yes**: all three `submission.csv` files equal the submitted ones |
| certificates (`retrieve_test.sh`) | **yes**: identical on RTX 4060 and RTX 5090 |
| data preparation, splits, excluded list | **yes** (md5-checked) |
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
| `run_pilot8.sh`, `run_all9.sh` | exact (B, C) | `fe_s141`, its fine-tuning, `final8_exact` prediction |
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
python submission/build_zips.py      # -> dist/certified_hybrid.zip, dist/exact.zip, dist/generalist.zip
```

Each zip follows the course kit:
- `uv sync --locked`, then `bash setup.sh`, then `uv run python inference.py --data_dir ... --output ...`.
- `setup.sh` downloads the network weights from this repository and checks their SHA-256 (`submission/methods/*.json`).
  For the hybrid it also downloads WM-811K from MIR Lab and builds the library.
- `WAFER_LOCAL_ASSETS=<folder with the .pt files>` skips the weight download.
