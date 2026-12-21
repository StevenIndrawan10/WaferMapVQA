# Reproducing the final system

All commands run from the repository root in bash (Linux, or Git Bash on Windows). `PY=python3 bash ...` selects
another interpreter.

## 0. Environment

| | used by us | minimum |
|---|---|---|
| GPU | RTX 5090 32 GB (training, server), RTX 4060 8 GB (inference, laptop) | training: 24 GB for N1, 32 GB for N2; inference: 2 GB |
| RAM | 8 GB container limit (server) | inference: 4 GB; training: ~700 MB per data worker (N2 shares the WM-811K pool between workers) |
| Software | Python 3.10 / 3.12, torch 2.5.1+cu121 (laptop), 2.7.1+cu128 (server and TA kit) | see `requirements.txt` |

```bash
pip install -r requirements.txt
python scripts/check_env.py
```

## 1. Data

```bash
bash pipelines/prepare_data.sh
```

- Competition data goes to `data/`. With the `kaggle` CLI installed the script downloads it; otherwise put the
  competition files there yourself.
- WM-811K comes from the official MIR Lab release and is converted to `external/wm811k/wm811k.npz` (172,950 labelled
  wafers). Only the training-data generator reads it; inference never does. With the Kaggle copy instead:
  `WM811K_PKL=path/LSWMD.pkl bash pipelines/prepare_data.sh` (identical arrays).

Files shipped in `runs/` (no need to rebuild; the commands are in §7):

| file | made by | reads |
|---|---|---|
| `runs/comp/reverse/bg_stats.json` | `scripts/comp_reverse_engineer.py` | train + examples wafers, WM-811K |
| `runs/comp2/split.npz` | `scripts/comp2_make_split.py` | WM-811K, train + examples |
| `runs/comp2/split_all.npz` | `scripts/make_split_all.py` | `split.npz` |
| `runs/comp2/exclude_test.txt`, `split_notest.npz` | our withdrawn retrieval analysis (branch `archive-retrieval`) | used only to remove training data for the ablation network `nt_s51` (docs/ABLATIONS.md §5) |

## 2. Test predictions from the shipped checkpoints (exact reproduction)

```bash
bash pipelines/predict.sh
```

- Joins `runs/comp2/fw_s161_ft/best.pt.part0` + `part1` into `best.pt` (GitHub's 100 MB file limit; SHA-256
  `d08ef5fcd7f6de7506d27fe2060d86b8faec9035f757338360b16caf6271522b`).
- Runs N1 (`fe_s141_ft`) and N2 (`fw_s161_ft`) on the 8 canonical views of every test wafer, averages, decides.
- Writes `runs/comp2/out_ensemble_d4/submission.csv` and checks it against `reference/ensemble_d4_submission.csv`
  (the file that scored 0.963): **5000/5000 answers equal** (md5 `d0b71cdba6ba5d05264959605689c792`).
- About 4 min on an RTX 5090, 10 min on an RTX 4060. `eval.json` in the output folder holds the held-out simulated
  score.

## 3. Training N1 (`fe_s141_ft`, 23.25 M)

```bash
bash pipelines/train_exact.sh                   # stages B + C from the shipped base network fz_s41 (~3 h)
FROM_SCRATCH=1 bash pipelines/train_exact.sh    # stages A + B + C (~17 h)
```

| stage | command (inside the script) | config | what | our time / peak GPU |
|---|---|---|---|---|
| A | `comp2_run.py train --tag fz_s41 --set seed=41` | `comp2_5090_fullxxl.yaml` | 150k steps, all WM-811K (`split_all`), aug 0.5, lr 1.5e-3, select `sim` | 13.6 h / 22.3 GB |
| B | `comp2_run.py train --tag fe_s141` | `comp2_5090_exact.yaml` | from A, 25k steps, aug 0, lr 5e-4, seed 141, select `seen` | 2.7 h / 22.0 GB |
| C | `comp2_run.py finetune --tag fe_s141 --steps 4000` | `comp2_5090_exact.yaml` | answer fine-tuning on the 520 answered wafers | 10 min |

## 4. Training N2 (`fw_s161_ft`, 32.10 M)

```bash
bash pipelines/train_large.sh                   # stages A + B + C (~20 h)
```

| stage | command (inside the script) | config | what | our time / peak GPU |
|---|---|---|---|---|
| A | `comp2_run.py train --tag fw_s61 --set seed=61 steps=100000 fields=48 shared_pool=true` | `comp2_5090_fullxxl.yaml` | as N1 stage A, wider (fields 48), 100k steps | 14.1 h / 27.8 GB |
| B | `comp2_run.py train --tag fw_s161 --set seed=161 fields=48 init=.../fw_s61/best.pt` | `comp2_5090_exact.yaml` | as N1 stage B | 3.5 h / 27.8 GB |
| C | `comp2_run.py finetune --tag fw_s161 --steps 4000 --set fields=48 ft_split_backward=true` | `comp2_5090_exact.yaml` | as N1 stage C, the two halves of each batch backpropagated one after the other | ~2 h |

The 4,000 fine-tuning steps were chosen once by 4-fold CV on the 520 wafers (reference run `sp_s0`,
`runs/comp2/sp_s0/ft_cv.json`) and reused for both networks. `shared_pool` and `ft_split_backward` change memory use
only, not the data or the gradient.

Retrained networks get the prefix `re_` and never overwrite the shipped ones. Predict with both retrained networks:
`PREFIX=re_ bash pipelines/predict.sh`.

## 5. Ablations

```bash
python scripts/ablate.py runs/ablation        # evaluation only, from the shipped checkpoints (~1 h on an RTX 4060)
```

Writes `runs/ablation/ablation.json` (already shipped; entries already present are skipped, delete the file to
recompute everything). The ablation network without the test's sources is rebuilt with
`bash pipelines/ablation/train_no_test_sources.sh` (~17 h). Results: docs/ABLATIONS.md.

## 6. What is bit-identical

| | bit-identical? |
|---|---|
| test predictions from the shipped checkpoints (`predict.sh`, the TA kit) | **yes**: equal to the submitted file |
| the same, on rotated or flipped test images (all 7 transforms) | **yes** |
| data preparation, splits | **yes** (md5-checked) |
| retraining the networks | **no**: GPU kernels (atomics in convolutions and attention backward) and multi-process data loading are not bit-deterministic, so a retrained network differs slightly from ours. Recipe, seeds and data are the same, and the scores land within run-to-run noise (two seeds of N1's recipe: report score 0.9559 vs 0.9546, `runs/comp2/compare9.log`). |

The run records shipped for every network allow a step-by-step comparison with a retrained run:
`runs/comp2/<tag>/val_log.csv` (simulated and real scores every 2,000 steps), `history.json` (losses),
`train_info.json` (parameters, peak memory, best score); `runs/comp2/run_big.log` is N2's full training log.

## 7. Exact history of our runs

`pipelines/history/` holds the scripts that produced the shipped runs on our server, with its paths and worker
counts; they call the same `scripts/comp2_run.py` commands as `pipelines/*.sh`.

| script | what |
|---|---|
| `run_all7.sh` | N1 stage A (`fz_s41`) |
| `run_pilot8.sh`, `run_all9.sh` | N1 stages B and C (`fe_s141`, `fe_s141_ft`), a second seed `fe_s142_ft` for the comparisons |
| `run_big.sh` | N2 (`fw_s61` → `fw_s161` → `fw_s161_ft`); run with `STEPS=100000` |
| `run_notest.sh`, `run_pred_nt.sh` | the ablation network `nt_s51_ft` |

Comparison logs and the pre-registered decision rule: `runs/comp2/compare9.log`, `compare10.log`, `compare11.log`,
`DECISION_RULE_1220.txt` (docs/ABLATIONS.md §6).

Data preparation (already done; outputs shipped):

```bash
python scripts/comp_reverse_engineer.py --data data --wm external/wm811k/wm811k.npz --out runs/comp/reverse
python scripts/comp2_make_split.py                    # -> runs/comp2/split.npz (train 166,101 / simval 6,849)
python scripts/make_split_all.py                      # -> runs/comp2/split_all.npz (train = all 172,950)
```

## 8. TA Submission Kit

```bash
python submission/build_zips.py      # -> dist/ensemble_d4.zip
```

The zip follows the course kit (`inference.py`, `setup.sh`, `pyproject.toml`, `uv.lock`, `.python-version`,
`README.md`, plus `method.json`, `priors.json` and the `prism/` package):
- `uv sync --locked`, then `bash setup.sh`, then `uv run python inference.py --data_dir ... --output ...`.
- `setup.sh` only downloads the two weight files from this repository (N2 as two parts, joined) and checks their
  SHA-256 against `method.json`. `WAFER_LOCAL_ASSETS=<folder with fe_s141_ft.pt and fw_s161_ft.pt>` copies them from a
  local folder instead.
- `inference.py` runs 1 wafer × 8 views per batch: 0.69 GB peak GPU memory. (At 2 wafers per batch cuDNN in
  torch 2.7 picks convolution algorithms that need a 10 GB workspace for N2.)
- Checked with the TA's `run_submission.py` (docs/SCORING.md): agreement 1.0 with the reference file.
