Group 03

# WaferMapVQA: SetProgramNet, visual question answering on wafer maps

CS6550 final project, Kaggle competition **WaferMapVQA** (`wafer-map-vqa`). Every test wafer is a wafer-map image
with five multiple-choice questions (how many defect types, which type is present, how many lie in the edge zone,
the share of the largest pattern, which cause does NOT apply). Our method answers them **from the image itself**
with one neural network, **SetProgramNet**. This repository holds the complete code, trained checkpoints, training
logs and documentation, so every result can be re-run from the checkpoints or retrained from scratch.

## The systems

| System (folder name) | What it is | Network checkpoint | Kaggle public |
|---|---|---|---|
| **SetProgramNet-Exact, D4-averaged** (`exact_d4`), *our final submission* | the Exact network; each wafer's posterior is averaged over its 8 rotations/flips in a canonical order, so rotating or flipping a test image changes no answer | `runs/comp2/fe_s141_ft/best.pt` | 0.953 |
| **SetProgramNet-Exact** (`exact`) | the same network, one forward pass per wafer | `runs/comp2/fe_s141_ft/best.pt` | 0.954 |
| **SetProgramNet-Generalist** (`generalist`) | the same architecture, trained without any WM-811K wafer the test set was built from: our estimate for wafers made of unseen pieces | `runs/comp2/nt_s51_ft/best.pt` | 0.804 |

All three are purely visual:
1. Decode the test PNG into its 40×40 die grid.
2. **SetProgramNet** (a p4m group-equivariant U-Net, 23.25 M parameters) outputs one exact posterior over the 44
   admissible defect sets, together with edge, largest-pattern and share heads.
3. All five answers are marginals of that posterior, and each letter is chosen by a balanced-accuracy rule.

Nothing is looked up at inference. No test image is compared, hashed or matched against WM-811K or any other data.
WM-811K is used only to **render training wafers**.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Ablations: [docs/ABLATIONS.md](docs/ABLATIONS.md). Metric, validation and results:
[docs/SCORING.md](docs/SCORING.md). Every command: [docs/REPRODUCE.md](docs/REPRODUCE.md).

```
test PNG ─decode─► 40x40 die grid ─► SetProgramNet (×8 rotations/flips, averaged) ─► P(defect set, edge, largest, share | image)
                                                                                    ─► balanced-accuracy-optimal letters (Q1–Q5)
```

## Quick start (about 10 minutes)

```bash
git clone https://github.com/StevenIndrawan10/WaferMapVQA.git && cd WaferMapVQA
pip install -r requirements.txt          # Python 3.10-3.12, PyTorch >= 2.5 with CUDA (RTX 50xx: torch >= 2.7, cu128)
python scripts/check_env.py
bash pipelines/prepare_data.sh           # competition data -> data/, WM-811K -> external/wm811k/ (training only)
bash pipelines/predict.sh all            # the test predictions of the three systems from the shipped checkpoints
```

`predict.sh` writes `runs/comp2/out_<system>/submission.csv` and compares each with the submitted file in
`reference/`. All three reproduce it exactly (5,000 / 5,000 answers).

**Rotation and flip check.** With `exact_d4` the output file is bit-identical when every test image is rotated by
90/180/270° or flipped. We checked all 7 transforms; see docs/SCORING.md.

## Retraining

| | Command | Time (RTX 5090) | Peak GPU |
|---|---|---|---|
| Exact network from the shipped base network | `bash pipelines/train_exact.sh` | ~3 h | 22.0 GB |
| Exact network fully from scratch | `FROM_SCRATCH=1 bash pipelines/train_exact.sh` | ~17 h | 22.3 GB |
| Generalist network from scratch | `bash pipelines/train_generalist.sh` | ~17 h | 22.0 GB |

Retrained networks get the tag prefix `re_` and never overwrite the shipped checkpoints; predict with them via
`PREFIX=re_ bash pipelines/predict.sh exact_d4`. GPU training is not bit-deterministic, so a retrained network
reproduces the recipe and the score up to run-to-run noise. The shipped checkpoints reproduce the submissions exactly.

## TA Submission Kit

`python submission/build_zips.py` builds `dist/{exact_d4,exact,generalist}.zip` in the format of the course
Submission Kit (`inference.py`, `setup.sh`, `pyproject.toml`, `uv.lock`, `.python-version`, `README.md`):
- `setup.sh` only downloads the network weights from this repository and checks their SHA-256.
- `inference.py` runs the network on the test images; peak GPU memory is under 1 GB (exact_d4, 2 wafers x 8 views per batch).

## Data (not in this repository)

| Where | What | Source |
|---|---|---|
| `data/` | competition files: `train.csv`, `examples.csv`, `test.csv`, `cause_reference_sheet.csv`, `sample_submission.csv`, `images/*.png` (1,520) | Kaggle competition `wafer-map-vqa` (download it yourself; the rules do not allow redistribution) |
| `external/wm811k/wm811k.npz` | 172,950 labelled WM-811K wafer maps, used only to render training wafers | built by `pipelines/prepare_data.sh` from the official release http://mirlab.org/dataSet/public/MIR-WM811K.zip (Wu, Jang & Chen, *IEEE Trans. Semiconductor Manufacturing* 2015); the Kaggle copy `LSWMD.pkl` gives identical files |

## Fairness

- **Inference is visual only.** The answers come from the network applied to the test image. There is no lookup,
  nearest-neighbour search, hashing or matching of test images against any data source.
- **External data:** only the public WM-811K dataset, used to render training data (allowed by the rules and the
  TA's clarification of 12/20).
- **No test labels**, no hand labelling, no self-training or pseudo-labels on test images, no remote API at
  inference, no leaderboard probing. Checkpoints and decision rules were chosen on held-out simulated wafers by rules
  fixed in advance, never by the leaderboard.
- **History.** Before the TA's clarification we also submitted a retrieval method that reconstructed test wafers
  from WM-811K. It is withdrawn and is not part of this code. Its code stays only on the branch `archive-retrieval`,
  for the record.

## Repository map

| Path | Contents |
|---|---|
| `prism/` | the library: `comp2/` (generator, SetProgramNet, training, fine-tuning, decisions), `comp/` (image decoding, questions, answer rules, metric), `geometry.py` (D4) |
| `scripts/` | `comp2_run.py` (train / finetune / eval / predict), data conversion, split building, checks, comparison, external MixedWM38 test |
| `configs/` | `comp2_5090_fullxxl.yaml` → `comp2_5090_exact.yaml` (exact), `comp2_5090_notest40.yaml` (generalist), `comp2_5090.yaml` (prediction) |
| `pipelines/` | the one-command scripts above; `pipelines/history/` holds the exact scripts that produced the shipped runs on our server |
| `runs/comp2/<tag>/` | checkpoints (`best.pt`), training logs (`val_log.csv`, `history.json`, `train_info.json`), fine-tuning choice |
| `runs/comp2/`, `runs/comp/reverse/` | WM-811K index splits and background statistics (inputs of the training-data generator), comparison logs |
| `reference/` | the submitted `submission.csv` files |
| `submission/` | TA Submission Kit sources and `build_zips.py` |
| `docs/` | architecture, scoring, reproduction guide |

Shipped checkpoints, about 89 MB each:
- `fz_s41`: the base network, 150k steps;
- `fe_s141` and `fe_s141_ft`: the Exact network before and after answer fine-tuning;
- `nt_s51` and `nt_s51_ft`: the Generalist network before and after answer fine-tuning.
