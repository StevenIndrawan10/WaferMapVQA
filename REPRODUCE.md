# Reproducing our WaferMapVQA submission (fx_s40_ft)

This file explains how to reproduce our best Kaggle submission for the CS6550 competition **WaferMapVQA (Pilot)**, which scored **0.941 on the public leaderboard**. A person or an AI assistant can follow it without the conversation history behind it. Every command, file and number in it comes from the code and logs in this folder.

> **If you are an AI assistant reading this:** follow it step by step and do not "improve" anything while reproducing. Every change below was decided on held-out simulated data, never on the leaderboard. Read section 2 (fairness) before suggesting any new method. If something fails, fix the environment, not the method.

---

## 0. One-paragraph summary

- **What it is.** One neural network, `fx_s40_ft`. It is a D4-equivariant U-Net ("SetProgramNet", 16.0 M parameters) that predicts the five answers of each test wafer.
- **Training data.**
  - Pre-training uses only simulated wafers built from the public WM-811K dataset by our re-implementation of the competition's generator: 100k steps, fields 32, seed 40.
  - It is then fine-tuned for 4000 steps on the multiple-choice answers of the 520 labelled competition wafers.
  - Test images are only read once, at prediction time.
- **Output.** `runs/comp2/final6_fx/submission.csv`, which scored **0.941** on Kaggle.

---

## 1. Score history (why this model)

Kaggle score = (mean of Q1–Q4 accuracy + 0.1 · Q5 accuracy) / 1.1.

| Run | Submission | What changed | Kaggle public |
|---|---|---|---|
| gen-1 | w96 (old pipeline, `prism/comp`) | first generator copy | 0.843 |
| 3 | `final_ft` (3 nets, fields 16) | exact generator rules (gen-2), answer fine-tuning 4000 steps | 0.903 |
| 4 | `final4_all` (8 nets) | stronger augmentation | 0.898 |
| 5 | `final5_fb` = `fb_s30_ft` alone | **training on all 172,950 labelled WM-811K wafers** (the "full pool"), larger net (fields 24, 80k steps) | 0.924 |
| **6** | **`final6_fx` = `fx_s40_ft` alone** | **larger net: fields 32, 16.0 M params, 100k steps** | **0.941** |

`fb_s30` (`configs/comp2_5090_fullbig.yaml`) is listed for history only; you do not need it.

### Run 6 comparison (`runs/comp2/compare6.log`)

Each candidate is scored on 4096 simulated wafers built like the test, using two independent sets:
- **selection set** (seed 4242): used to choose;
- **report set** (seed 999): an independent check.

| Candidate | Selection | Report |
|---|---|---|
| fb_s30_ft | 0.9294 | 0.9288 |
| fb_s31_ft | 0.9293 | 0.9241 |
| fb_s32_ft | 0.9305 | 0.9289 |
| **fx_s40_ft** | **0.9382** | 0.9347 |
| fb3 (3 fb nets averaged) | 0.9343 | 0.9322 |
| fb3 + fx | 0.9372 | 0.9358 |
| fb30 + fx | 0.9378 | 0.9360 |

**Rule, fixed before submitting:** pick the best on the selection set, and switch to another candidate only if it is at least about 0.005 better on the report set. Under this rule the pick is `fx` alone. Leaderboard noise is about ±0.01, so we never choose by leaderboard score.

Breakdown of `fx_s40_ft` on the report set: count .955, edge .901, share .908, Q2 .966, largest .959.

Training log of `fx_s40`, at its best checkpoint (step 92000 of 100000):
- `sim` 0.9393
- `seen` 0.9411 (new wafers from training sources). The gap to `sim` is only 0.002, so there is no memorisation.
- `real` 0.9427 (the 520 labelled wafers, before fine-tuning; monitoring only).

---

## 2. Fairness (read before changing anything)

The project owner's rule: **"if it's not clear whether it's allowed, don't do it."**

**Competition rules:**
- One final submission, deadline 12/22.
- No hand-labelling, no manual test inspection, no external APIs, no leaderboard probing.
- WM-811K and MixedWM38 are explicitly allowed.
- Rule 9: a reproducibility package within 7 days, and the reproduced score must match within 0.01.
- Inference must use one GPU with peak memory ≤ 24 GB.

**What this pipeline does:**
- **Allowed:**
  - Pre-trains on simulated wafers generated from WM-811K, using all 172,950 labelled WM-811K wafers as defect/background sources.
  - Fine-tunes on the official training answers of the 520 labelled wafers (`data/train.csv` + `data/examples.csv`).
  - Chooses checkpoints and ensembles on simulated wafers only.
- **Not done:**
  - No self-training or pseudo-labels on test images. Automated use of the test images is unclear under the rules, so we treat it as not allowed.
  - No matching of test images to WM-811K source wafers.
  - No use of the leaderboard for selection.
  - No hand labels.
- **Test images** are read only by `comp2_run.py predict`.

---

## 3. Hardware and software

| | Used for this submission |
|---|---|
| GPU | 1 × RTX 5090 (32 GB) |
| Peak GPU memory, training fx_s40 | 17.7 GB (batch 256, measured, `runs/comp2/fx_s40/train_info.json`) |
| Peak GPU memory, inference | 3.16 GB (measured; printed by `predict` as `[model] ... peak GPU memory at inference`) |
| OS / shell | Linux, bash, tmux (browser VS Code IDE) |
| Python env | conda env `wafer`: Python 3, `numpy scipy pillow pyyaml`, **`torch >= 2.7` built for CUDA 12.8** (needed for RTX 50xx) |
| CPU | 4–16 data workers; each builds wafers on one core (about 700 MB RAM each) |
| Time | fx_s40 training: about 8–10 h; fine-tune: well under 1 h; predict: minutes |

The same pipeline runs on smaller GPUs with a smaller `batch_size`, but the results then differ somewhat (see section 8).

Check the environment before anything else:
```bash
python scripts/check_env.py      # must end with READY
```
It checks the torch version, CUDA, `data/*.csv`, `data/images` (1520 PNGs), `external/wm811k/wm811k.npz` and `runs/comp/reverse/bg_stats.json`.

---

## 4. Files

### 4.1 Code

**GitHub repo (`WaferMapVQA`):** it contains only the code that the steps below import, plus `reproduce.sh`, which runs them. The `run_all*.sh` scripts and patch zips exist only in the original project folder.

**Original server folder (`~/wafer_vqa_server3`):** built from
1. `bundle/wafer_vqa_server3.zip`,
2. then patches unzipped over it in order with `unzip -o`: `wafer_vqa_patch4.zip`, `wafer_vqa_patch5.zip`, `wafer_vqa_patch6.zip`.

The code in the repo is identical to that server folder (checked file by file).

| File | Role |
|---|---|
| `scripts/comp2_run.py` | driver: `train`, `finetune`, `eval`, `predict` |
| `prism/comp2/engine.py` | training loop: AdamW, cosine LR with warmup, bf16 autocast, EMA. It saves `best.pt` when `sim` improves and `resume.pt` atomically. It also has the simulated validation (`SimVal`, seed 777) and the decision rule |
| `prism/comp2/net.py` | SetProgramNet (D4-equivariant U-Net, widths f, 2f, 4f × 8 group elements; joint "set program" head) |
| `prism/comp2/gen.py`, `prism/comp2/rules.py` | wafer generator and exact competition answer rules |
| `prism/comp2/finetune.py` | answer fine-tuning (exact marginal likelihood of the 5 answers, mixed with the simulator loss) |
| `scripts/compare_ensembles.py` | selection-set / report-set comparison |
| `scripts/real_report.py` | report-only real-wafer scores from `val_log.csv` |
| `configs/comp2_5090_fullxl.yaml` | **the config of fx_s40** |
| `configs/comp2_5090.yaml` | used only for `predict`, to supply `data_root` / `work_dir`. The model's own config is stored in its checkpoint |
| `reproduce.sh` | (repo) one command: `predict` (from the checkpoint) or `all` (full rebuild) |
| `run_all6.sh` | (project folder only) the script that produced fx_s40, plus fb_s31 and fb_s32, which are not needed |

### 4.2 Data and derived files

| File | Origin | How to rebuild |
|---|---|---|
| `data/train.csv` (500 wafers × 5 Q), `data/examples.csv` (20 × 5), `data/test.csv` (1000 × 5), `data/images/*.png` (1520), `data/cause_reference_sheet.csv`, `data/sample_submission.csv` | Kaggle competition download (`wafer-map-vqa.zip`) | unzip into `data/` |
| `external/wm811k/LSWMD.pkl` | public WM-811K release (`wm811k-wafer-map.zip`) | download and unzip |
| `external/wm811k/wm811k.npz` (172,950 labelled wafers: `grids`, `label`, `lot`) | from LSWMD.pkl, through a whitelisting (safe) unpickler | `python -I scripts/convert_wm811k.py --pkl external/wm811k/LSWMD.pkl --out external/wm811k/wm811k` |
| `runs/comp/reverse/bg_stats.json` | background statistics from **training** wafers only | `python scripts/comp_reverse_engineer.py --data data --wm external/wm811k/wm811k.npz --out runs/comp/reverse` |
| `runs/comp2/split.npz` (+ `split.json`, `split.log`) | leak-free split: WM-811K sources of the labelled wafers plus 3% random whole lots are held out as `simval` | `python scripts/comp2_make_split.py` |
| `runs/comp2/split_all.npz` (`train` = 172,950, `simval` = 6,849) | full pool: `train` = old train ∪ old simval. `simval` is kept only as the training monitor, so `sim` is in-pool from run 5 on | `python scripts/make_split_all.py` |
| `runs/comp2/sp_s0/ft_choice.json` = `{"steps": 4000, "cv_run": "sp_s0"}` | step count for answer fine-tuning, chosen by 4-fold CV in run 3 (see 5.4) | from run 3, or pass `--steps 4000` directly |

The server bundle `bundle/wafer_vqa_server3.zip` already contains `wm811k.npz`, `bg_stats.json` and `split.npz`, so step 5.1 is only needed for a full rebuild from scratch.

---

## 5. Full reproduction from scratch (retraining)

Run on the GPU machine, inside tmux so an IDE disconnect does not kill the job:

```bash
tmux new -s repro          # if already inside tmux: Ctrl+B then D first
cd ~/wafer_vqa_server3
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate wafer
python scripts/check_env.py
python -W ignore scripts/comp2_test_equiv.py     # symmetry check: differences must be about 1e-6
```

### 5.1 Data preparation (skip if using the bundle's files)

```bash
python -I scripts/convert_wm811k.py --pkl external/wm811k/LSWMD.pkl --out external/wm811k/wm811k
python scripts/comp_reverse_engineer.py --data data --wm external/wm811k/wm811k.npz --out runs/comp/reverse
python scripts/comp2_make_split.py
python scripts/make_split_all.py                 # -> runs/comp2/split_all.npz (172,950 training sources)
```

### 5.2 Pre-train fx_s40 (about 8–10 h)

```bash
python -W ignore -u scripts/comp2_run.py train --config configs/comp2_5090_fullxl.yaml \
    --tag fx_s40 --set seed=40 num_workers=4
```

**Key config values (`configs/comp2_5090_fullxl.yaml`):**
- Data: `split: runs/comp2/split_all.npz`, `count_probs: [0.08, 0.22, 0.22, 0.48]`, `max_normals: 60000`.
- Network: `fields: 32`, `group: 8`, `d: 256`, `qlayers: 2`, `program: true`, `aug: 0.5`.
- Optimisation: `batch_size: 256`, `steps: 100000`, `eval_every: 2000`, `lr: 0.0015`, `weight_decay: 0.02`, `ema: 0.9995`.

**Notes:**
- `num_workers=4` was used on our server because 16 workers used too much RAM. It changes only data-loading speed, not the model.
- If it runs out of GPU memory, add `batch_size=128` (the `XLBATCH` option of `run_all6.sh`). This changes the training slightly.
- **Outputs** in `runs/comp2/fx_s40/`:
  - `val_log.csv`, with columns `step, elapsed_s, loss, sim, sim_count, sim_edge, sim_share, sim_q2, sim_largest, seen, real, Q1..Q5`;
  - `best.pt`, the EMA weights at the best `sim`;
  - `resume.pt`, `history.json`, `train_info.json`.
- **Stopped or crashed?** Run the same command again. It resumes from `resume.pt`: model, EMA, optimiser, LR schedule and step. This does not harm the result.

**Expected:** best `sim` about 0.939 near step 92k, `seen` about 0.941, `real` about 0.943. `train_info.json` reports 16.0 M parameters and 17.7 GB peak training memory (batch 256).

### 5.3 Answer fine-tuning (4000 steps)

```bash
python -W ignore -u scripts/comp2_run.py finetune --config configs/comp2_5090_fullxl.yaml \
    --tag fx_s40 --tags fx_s40 --steps 4000 --set num_workers=4
```

- Writes `runs/comp2/fx_s40_ft/best.pt` and `finetuned.json`. With `--steps` given, no cross-validation is run.
- Fine-tuning uses all 520 labelled wafers with settings `ft_lr 0.0003`, `ft_real_batch 64` and `ft_lambda 1.0`, mixed with simulator batches.
- After this step the `real` score is in-sample (1.000 for these wafers) and means nothing. Never use it to choose.

### 5.4 Where "4000 steps" comes from (optional to redo)

In run 3 (`run_all3.sh`), the network `sp_s0` (`configs/comp2_5090.yaml`, fields 16, 50k steps, clean split) was fine-tuned under 4-fold cross-validation over the 520 labelled wafers. Mean held-out-fold real score:

| Steps | 0 | 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|---|
| Real (held-out folds) | 0.8621 | 0.8604 | 0.8611 | 0.8633 | **0.8658** |

- It chose 4000 steps: CV gain +0.0037, where the requirement was a gain of at least 0.002 and a simulated-score drop of at most 0.003.
- That choice is stored in `runs/comp2/sp_s0/ft_choice.json` and was reused unchanged for every later network.
- To redo it, run `bash run_all3.sh`: it trains 3 seeds of `sp`, about 2.5 h each, then the CV.

### 5.5 Predict the test set

```bash
python -W ignore -u scripts/comp2_run.py predict --config configs/comp2_5090.yaml \
    --out runs/comp2/final6_fx --tags fx_s40_ft | tee runs/comp2/final6_fx.log
```

- Writes `runs/comp2/final6_fx/submission.csv` (5000 rows, `row_id,answer`) and `eval.json`.
- `eval.json` holds the parameter count and the peak inference GPU memory.
- The decision priors come from 4096 simulated wafers (seed 777) of the model's own `simval` pool, so no test statistics are used.

### 5.6 (Optional) The run 6 comparison

```bash
python -W ignore -u scripts/compare_ensembles.py --group "fx=fx_s40_ft" --out runs/comp2/compare_repro
```
Expected: about 0.938 on the selection set and about 0.935 on the report set. Add more `--group name=tag1,tag2` arguments to compare ensembles.

### 5.7 One-command alternative

In the repo, `reproduce.sh all` runs 5.1–5.5 in order, skipping finished parts:
```bash
WORKERS=4 bash reproduce.sh all 2>&1 | tee -a repro.log
STEPS=20 bash reproduce.sh all      # smoke test first (a few minutes, writes runs/comp2/smoke_*)
```

In the original project folder, `run_all6.sh` does all of 5.2–5.6 with checks and skip/resume logic. To train only fx:
```bash
NEW="fx_s40" WORKERS=4 bash run_all6.sh 2>&1 | tee -a run6.log
```
- The script's compare step expects `fb_s30_ft` from run 5 for the `fb30` groups. Groups with missing networks are skipped with a message.
- Skip rules: training is skipped if `train_info.json` exists, fine-tuning if `finetuned.json` exists, prediction if `submission.csv` exists. Delete those files to force a step to run again.

---

## 6. Inference-only reproduction (rule 9 package)

This is the exact way to reproduce the score: no retraining, just the saved checkpoint.

**Files needed** (beyond the code in `prism/`, `scripts/`, `configs/`):
- `runs/comp2/fx_s40_ft/best.pt`: the fine-tuned weights. Its embedded config points to the next three files.
- `external/wm811k/wm811k.npz`, `runs/comp2/split_all.npz` and `runs/comp/reverse/bg_stats.json`: needed to rebuild the simulated set that gives the decision priors.
- `data/test.csv`, `data/images/`, `data/train.csv`, `data/examples.csv` and `data/cause_reference_sheet.csv`. `predict` also prints the real-wafer score as a report.

**Command** (in the repo, `bash reproduce.sh predict` does the same):
```bash
python -W ignore -u scripts/comp2_run.py predict --config configs/comp2_5090.yaml \
    --out runs/comp2/final6_fx --tags fx_s40_ft
```

The output should match the submitted `submission.csv` row for row, apart from rare ties that bf16 or GPU differences could flip. It must score within 0.01 of the original.

**Checked on 2026-12-13:** this checkpoint, run on a different GPU (RTX 4060, torch 2.5) from this repo, gave 4999 of 5000 rows identical to the submitted file. The one differing row is a floating-point tie, worth at most 0.0002 in score.

Check it against the submitted file with:
```bash
python - <<'EOF'
import csv
a = dict(csv.reader(open("runs/comp2/final6_fx/submission.csv")))
b = dict(csv.reader(open("submitted.csv")))   # keep a copy of the file that was uploaded to Kaggle
print(sum(a[k] != b[k] for k in a), "rows differ of", len(a) - 1)
EOF
```

**Files to copy from the training server into the repo.** Paths are relative to `~/wafer_vqa_server3`; put each at the same path in the repo.

| File | Size | Why | Commit to GitHub? |
|---|---|---|---|
| `runs/comp2/fx_s40_ft/best.pt` | ~64 MB | **the model that scored 0.941**: needed for the rule-9 reproduction | yes (under GitHub's 100 MB limit) |
| `runs/comp2/fx_s40_ft/finetuned.json` | tiny | marks the fine-tune as done | yes |
| `runs/comp2/fx_s40/val_log.csv`, `train_info.json`, `history.json` | small | training evidence (best step 92000, sim/seen/real, peak memory) | yes |
| `runs/comp2/compare6.log`, `runs/comp2/compare6/compare.json` | small | selection-set / report-set comparison | yes |
| `runs/comp2/final6_fx/submission.csv`, `eval.json`, `runs/comp2/final6_fx.log` | small | the submitted predictions and inference memory | **keep locally** (`.gitignore` excludes them); do not publish test predictions while the competition is open |
| `runs/comp2/fx_s40/best.pt` | ~64 MB | pre-fine-tune weights (only to redo the fine-tune) | optional, ignored by default |

One command on the server packs all of them:
```bash
cd ~/wafer_vqa_server3 && tar czf ~/fx_s40_files.tar.gz runs/comp2/fx_s40_ft/best.pt runs/comp2/fx_s40_ft/finetuned.json \
  runs/comp2/fx_s40/val_log.csv runs/comp2/fx_s40/train_info.json runs/comp2/fx_s40/history.json \
  runs/comp2/compare6.log runs/comp2/compare6/compare.json \
  runs/comp2/final6_fx/submission.csv runs/comp2/final6_fx/eval.json runs/comp2/final6_fx.log
```
Download `~/fx_s40_files.tar.gz` (right-click it in the IDE's file explorer, then Download), then unpack it inside the repo folder: `tar xzf fx_s40_files.tar.gz`.

**Back up the checkpoint and submission** (the best result so far):
```bash
mkdir -p ~/backup_best && cp -r runs/comp2/fx_s40 runs/comp2/fx_s40_ft runs/comp2/final6_fx ~/backup_best/
```

---

## 7. Expected numbers to check against

| Where | Value |
|---|---|
| `runs/comp2/fx_s40/val_log.csv`, best row | step 92000, sim 0.9393, seen 0.9411, real 0.9427 |
| `runs/comp2/sp_s0/ft_choice.json` | `{"steps": 4000, "cv_run": "sp_s0"}` |
| compare6, `fx` | selection 0.9382, report 0.9347 |
| Kaggle public | 0.941 |
| Parameters | 16.0 M |

---

## 8. Determinism

- **Prediction** from a fixed `best.pt` is deterministic up to GPU floating-point effects.
- **Retraining** is seeded (`seed=40`, and fine-tune seed 40 from the checkpoint config), but it is not bit-identical. Multi-worker data generation, cuDNN and bf16 introduce run-to-run differences.
  - Seeds of equal size differed by about 0.005 on the report set (fb_s30/31/32: 0.9288 / 0.9241 / 0.9289).
  - So a retrained fx_s40 should land within about ±0.005 of the original on simulated data and within about 0.01 on Kaggle.
- Rule 9 is therefore satisfied with the saved checkpoint (section 6). Retraining (section 5) shows the method itself is reproducible.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `check_env.py` says torch too old | the RTX 50xx needs torch ≥ 2.7 built for CUDA 12.8 |
| CUDA out of memory in training | `--set batch_size=128` (or `XLBATCH=128` with `run_all6.sh`) |
| Out of RAM or workers killed | fewer workers: `num_workers=4` (`WORKERS=4`) |
| Job died when the browser IDE disconnected | run inside `tmux`, then rerun the same command (it resumes) |
| `$'\r': command not found` in a `.sh` file | the file has Windows line endings: `sed -i 's/\r$//' run_all6.sh` |
| `conda: command not found` | `source ~/miniconda3/etc/profile.d/conda.sh` (or `~/anaconda3/...`) first |
| A step does not run again | delete its marker file (`train_info.json`, `finetuned.json`, `submission.csv`) |

---

## 10. Next: run 7 (in progress, not yet scored)

`run_all7.sh` (in the original project folder, patch `bundle/wafer_vqa_patch7.zip`; not part of this repo) tests whether the same recipe scales further:
- **Networks:** two wider networks, `fz_s41` and `fz_s42`: fields 40, 23.25 M parameters, 150k steps, `configs/comp2_5090_fullxxl.yaml`.
- **Training memory:** estimated at about 22 GB at batch 256 (fx used 17.7 GB; activations grow with width; not measured). Use `XLBATCH=192` if it runs out of memory.
- **Time:** about 18 h per network.
- **Compares:** `fx` vs `new2` (the two fz nets) vs `fx_new` (all three) in `runs/comp2/compare7.log`.
- **Decision rule:** the same pre-registered rule as section 1.
- **Inference:** these networks stay far below the 24 GB inference limit.

**Run command:**
```bash
WORKERS=4 bash run_all7.sh 2>&1 | tee -a run7.log
```

Until compare7 shows a clear gain, the selected final submission stays `runs/comp2/final6_fx/submission.csv` (0.941).
