Group 03

# WaferMapVQA: certify-or-generalise wafer-map question answering

CS6550 final project, Kaggle competition **WaferMapVQA** (`wafer-map-vqa`). Every test wafer is a 40×40 wafer map
with five multiple-choice questions (how many defect types, which type is present, how many lie in the edge zone,
the share of the largest pattern, which cause does NOT apply). This repository holds the complete code, trained
checkpoints, logs and documentation of our three submissions, so that each one can be re-run from the checkpoint or
retrained from scratch.

## The three systems

| System (folder name) | What it is | Network checkpoint | Kaggle public |
|---|---|---|---|
| **Certified Hybrid** (`certified_hybrid`), *our selected final* | certified analysis-by-synthesis decoding over the public WM-811K pool (3 search passes, certifies 999 / 1,000 test wafers); SetProgramNet-Exact answers the wafers that cannot be certified | `runs/comp2/fe_s141_ft/best.pt` | **0.998** |
| **SetProgramNet-Exact** (`exact`) | the network alone, trained on all WM-811K wafers with the host's exact rendering recipe | `runs/comp2/fe_s141_ft/best.pt` | 0.954 |
| **SetProgramNet-Generalist** (`generalist`) | the same network, trained **without** any WM-811K wafer the test set was built from: our honest generalisation estimate | `runs/comp2/nt_s51_ft/best.pt` | 0.804 |

All three use **SetProgramNet**: a D4-equivariant (p4m) U-Net, 23.25 M parameters, whose output is one exact
posterior over the 44 admissible defect sets; all five answers are marginals of that posterior.
Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Metric, validation protocol and all results:
[docs/SCORING.md](docs/SCORING.md). Every command: [docs/REPRODUCE.md](docs/REPRODUCE.md).
The research narrative (how we got here, what is new): [docs/METHOD.md](docs/METHOD.md).

```
test PNG ─decode─► 40x40 die grid ─┬─► search public WM-811K: normal wafer ⊕ ≤3 defect patterns == grid, die for die?
                                   │        all exact explanations agree ──yes──► answers from the explanation (certified)
                                   │                                     │no
                                   └─► SetProgramNet ─► P(defect set, edge, largest, share | grid) ─► balanced-accuracy-optimal letters
```

## Quick start (about 20 minutes)

```bash
git clone https://github.com/StevenIndrawan10/WaferMapVQA.git && cd WaferMapVQA
pip install -r requirements.txt          # Python 3.10-3.12, PyTorch >= 2.5 with CUDA (RTX 50xx: torch >= 2.7, cu128)
python scripts/check_env.py
bash pipelines/prepare_data.sh           # competition data -> data/, WM-811K -> external/wm811k/ (once, ~5 min)
bash pipelines/predict.sh all            # the three test predictions from the shipped checkpoints
```

`predict.sh` writes `runs/comp2/out_<system>/submission.csv` and compares each with the submitted file in
`reference/`; all three reproduce it exactly (100 % of the 5,000 answers). The certified hybrid reads the
shipped test certificates; `bash pipelines/retrieve_test.sh` recomputes them (~12 min on a server GPU) and checks they are identical.

## Retraining

| | Command | Time (RTX 5090) | Peak GPU |
|---|---|---|---|
| Exact network from the shipped base network | `bash pipelines/train_exact.sh` | ~2.5 h | 22.0 GB |
| Exact network fully from scratch | `FROM_SCRATCH=1 bash pipelines/train_exact.sh` | ~17 h | 22.3 GB |
| Generalist network from scratch | `bash pipelines/train_generalist.sh` | ~17 h | 22.0 GB |
| Test certificates (retrieval) | `bash pipelines/retrieve_test.sh` | ~12 min | < 7 GB RAM |

Retrained networks get the tag prefix `re_` and never overwrite the shipped checkpoints; predict with them via
`PREFIX=re_ bash pipelines/predict.sh exact`. GPU training is not bit-deterministic, so a retrained network
reproduces the recipe and the score up to run-to-run noise, while the shipped checkpoints reproduce the submissions
exactly. See [docs/REPRODUCE.md](docs/REPRODUCE.md).

## TA Submission Kit

`python submission/build_zips.py` builds `dist/{certified_hybrid,exact,generalist}.zip` in the format of the course
Submission Kit (`inference.py`, `setup.sh`, `pyproject.toml`, `uv.lock`, `.python-version`, `README.md`). `setup.sh`
downloads the weights from this repository and checks their SHA-256; the hybrid also builds the WM-811K library from
the official MIR Lab release. All three passed the TA runner (`run_submission.py`) with 100 % agreement:

| zip | inference time (RTX 5090) | peak GPU (nvidia-smi) | agreement with the Kaggle submission |
|---|---|---|---|
| certified_hybrid | 681 s | 6,146 MiB | 1.0 |
| exact | 30 s | 6,146 MiB | 1.0 |
| generalist | 12 s | 6,148 MiB | 1.0 |

## Data (not in this repository)

| Where | What | Source |
|---|---|---|
| `data/` | competition files: `train.csv`, `examples.csv`, `test.csv`, `cause_reference_sheet.csv`, `sample_submission.csv`, `images/*.png` (1,520) | Kaggle competition `wafer-map-vqa` (download it yourself; the rules do not allow redistribution) |
| `external/wm811k/wm811k.npz`, `unlab40.npz` | WM-811K wafer maps (172,950 labelled, 437,704 unlabelled) | built by `pipelines/prepare_data.sh` from the official release, http://mirlab.org/dataSet/public/MIR-WM811K.zip (Wu, Jang & Chen, *IEEE Trans. Semiconductor Manufacturing* 2015). The Kaggle copy `LSWMD.pkl` gives identical files. |

## Fairness

- External data: only the public WM-811K dataset, which the competition rules allow and which we cite above.
- No test labels, no hand labelling, no self-training or pseudo-labels on test images, no remote API at inference,
  no leaderboard probing. Models and decision rules were chosen on held-out simulated wafers by rules fixed before
  each run, never by the leaderboard.
- The certified hybrid works because the host rendered the test wafers from WM-811K pieces. We measured what that
  means (docs/SCORING.md): on wafers whose sources are not in the library, retrieval certifies almost nothing, and on
  the external MixedWM38 dataset it certifies 0 of 38,015. The generalist network (0.804 here, trained without any
  test source) is the honest estimate for new wafers; we report all three systems for that reason.

## Repository map

| Path | Contents |
|---|---|
| `prism/` | the library: `comp2/` (generator, SetProgramNet, training, fine-tuning, decisions), `comp/` (data loading, answer rules, metric), `geometry.py` (D4) |
| `scripts/` | entry points: `comp2_run.py` (train / finetune / predict), `retrieve.py` (certified decoding), `merge_retrieval.py`, `source_audit.py`, `make_split_notest.py`, data conversion, checks, analysis |
| `configs/` | training configs; the three systems use `comp2_5090_fullxxl.yaml` → `comp2_5090_exact.yaml` (exact), `comp2_5090_notest40.yaml` (generalist), `comp2_5090.yaml` (prediction) |
| `pipelines/` | one-command scripts above; `pipelines/history/` holds the exact scripts that produced the shipped runs on our server |
| `runs/comp2/<tag>/` | checkpoints (`best.pt`), training logs (`val_log.csv`, `history.json`, `train_info.json`), fine-tuning choice |
| `runs/comp2/` | WM-811K index splits, excluded-source list, test certificates (`retrieval_test_*.npz`) and their logs, comparison logs |
| `runs/comp/reverse/bg_stats.json` | background statistics recovered from the training wafers (generator input) |
| `reference/` | the three submitted `submission.csv` files |
| `submission/` | TA Submission Kit sources and `build_zips.py` |
| `docs/` | architecture, scoring, reproduction guide, method narrative |

Checkpoints shipped: `fz_s41` (base network, 150k steps), `fe_s141` and `fe_s141_ft` (exact network before and after
answer fine-tuning), `nt_s51` and `nt_s51_ft` (generalist before and after), about 93 MB each.
