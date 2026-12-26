Group 03

# SetProgramNet: Answering Wafer-Map Questions with an Exact Posterior over Defect Sets

CS6550 final project, Kaggle competition **WaferMapVQA** (`wafer-map-vqa`). Every test wafer is a wafer-map image
with five multiple-choice questions:

1. how many defect types it has;
2. which of three listed types is present;
3. how many patterns lie in the edge zone;
4. the share of the largest pattern;
5. which cause does NOT apply.

We answer them **from the image itself** with **SetProgramNet**, a rotation/flip-equivariant network that outputs one
exact probability distribution over all 44 admissible defect sets. All five answers are computed from that
distribution.

**Final submission: Kaggle public 0.963, private 0.951 (1st place).** The output is byte-identical for every 90° rotation and flip
of the test images.

This repository holds the complete code, the trained checkpoints, the training logs, the experiments of the report and
the TA Submission Kit.

**Check the report:** `python scripts/check_report.py` compares every result in the report with the stored results in
20 seconds, without a GPU or data. [docs/PAPER_RESULTS.md](docs/PAPER_RESULTS.md) lists the command behind each table and
figure.

## The method in one picture

```
test PNG ─decode─► 40×40 die grid ─► N1 (23 M) and N2 (32 M) SetProgramNets, each on the 8 rotations/flips
         ─► averaged posterior P(defect set, edge flags, largest type, share | image)
         ─► balanced-accuracy-optimal letter for each question (Q1–Q5)
```

1. **Decode** the test PNG into its 40×40 grid of dies (off-wafer / good / failing).
2. **SetProgramNet** is a p4m group-equivariant U-Net with type queries. It predicts each defect type's mask and
   scores all 44 admissible sets (0–3 types; Near-full and Random always alone). A softmax over them gives an exact
   posterior, and edge, largest-pattern and share heads complete it.
3. **Two networks, eight views.** N1 = `fe_s141_ft` (23.25 M parameters) and N2 = `fw_s161_ft` (32.10 M) each see the
   8 rotations/flips of the wafer in a canonical order. All 16 posteriors are averaged.
4. **Answers** are marginals of that posterior (so they agree with each other on 99.9% of simulated wafers). Each letter maximises
   P(answer | image) / P(answer), which is optimal for the balanced-accuracy metric.

The networks are trained on wafers **rendered by our inverse generator** from the public WM-811K dataset: an
unlimited supply of competition-style wafers with exact masks and answers. They are then fine-tuned on the 520
answered competition wafers.

**Visual inference only.** The final system never compares, hashes or matches a test image against WM-811K or any
other data; it uses WM-811K only to render training wafers.

## Results

| | |
|---|---|
| **Kaggle public (500 wafers)** | **0.963** (N1 alone: 0.954) |
| **Kaggle private (500 wafers)** | **0.951**, 1st place |
| simulated wafers, 4,096 each (set A / set B; new mixes of WM-811K patterns the networks trained on) | 0.9589 / 0.9622 |
| exact defect set correct (simulated set A) | 95.3 % |
| rotated or flipped test images (7 transforms) | **0 of 5,000 answers change** |
| different fab without retraining (MixedWM38, Q1 / Q2 only; guessing = 0.25) | 0.673 / 0.657 |
| inference, TA kit on an RTX 4060 | 277 s for 1,000 wafers, 0.69 GB peak GPU memory |
| parameters | 55.35 M in total (vs. ≈ 3 B for a VLM; fine-tuned 4–9 B VLMs score 0.55–0.56 on this test) |

**Comparison with other models.** All models are scored on the same 4,096 simulated wafers (set A), whose defect sources
were held out from every one of them. Our row is therefore a separate 23 M network trained without those sources, not
the final system.

| model | parameters | score |
|---|---|---|
| VLM (Qwen2.5-VL-3B, SFT + GRPO), real answered wafers only | 3 B | 0.524 |
| VLM (Qwen2.5-VL-3B, SFT + GRPO), with our generated wafers | 3 B | 0.649 |
| ViT-Tiny | 5.4 M | 0.800 |
| ResNet-18 | 11.2 M | 0.843 |
| SetProgramNet, before answer fine-tuning | 23 M | 0.850 |
| **SetProgramNet, after answer fine-tuning** | 23 M | **0.867** |

The VLM saw 8,500 wafers (our compute limit); the small networks saw a continuous stream from the same generator.
ViT-Tiny and ResNet-18 got no answer fine-tuning, so their like-for-like row is 0.850. Details:
[docs/paper_comparison.md](docs/paper_comparison.md).

Ablations (every component, from the shipped checkpoints): [docs/ABLATIONS.md](docs/ABLATIONS.md). Figures of the
report: [docs/figures/report/](docs/figures/report/).

## Quick start: reproduce the submitted file (about 10 minutes)

```bash
git clone --depth 1 https://github.com/StevenIndrawan10/WaferMapVQA.git && cd WaferMapVQA
pip install -r requirements.txt          # Python 3.10–3.12, PyTorch >= 2.5 with CUDA (RTX 50xx: torch >= 2.7, cu128)
python scripts/check_env.py
bash pipelines/prepare_data.sh           # competition data -> data/, WM-811K -> external/wm811k/ (training only)
bash pipelines/predict.sh                # the test predictions from the shipped checkpoints
```

`predict.sh` writes `runs/comp2/out_ensemble_d4/submission.csv` and checks it against the submitted file
`reference/ensemble_d4_submission.csv`: all 5,000 answers are equal.

## TA Submission Kit

```bash
python submission/build_zips.py          # -> dist/submission.zip
```

The zip follows the course kit (`inference.py`, `setup.sh`, `pyproject.toml`, `uv.lock`, `.python-version`,
`README.md`):
- `setup.sh` only downloads the two weight files from this repository and checks their SHA-256. The 32 M network is
  stored as two parts because of GitHub's 100 MB file limit; they are joined and checked as one file.
- `inference.py` runs both networks on the test images, one wafer (8 views) per batch.
- Checked with the TA's `run_submission.py` (RTX 4060, torch 2.7.1): agreement 1.0 with the submitted file, on the
  original test images and on all 7 rotated/flipped copies.

## Retraining

| network | command | time (RTX 5090) | peak GPU |
|---|---|---|---|
| N1 from the shipped base network `fz_s41` | `bash pipelines/train_exact.sh` | ~3 h | 22.0 GB |
| N1 from scratch | `FROM_SCRATCH=1 bash pipelines/train_exact.sh` | ~17 h | 22.3 GB |
| N2 from scratch | `bash pipelines/train_large.sh` | ~20 h | 27.8 GB |

Retrained networks get the prefix `re_` and never overwrite the shipped ones; predict with them via
`PREFIX=re_ bash pipelines/predict.sh`. GPU training is not bit-deterministic, so a retrained network reproduces the
recipe and the score up to run-to-run noise; the shipped checkpoints reproduce the submission exactly. Every command,
stage and time: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Documentation

| file | contents |
|---|---|
| [docs/PAPER_RESULTS.md](docs/PAPER_RESULTS.md) | every table, figure and number of the report: command and stored result |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the method: input decoding, inverse generator, SetProgramNet, training recipe, 8-view invariance, decision rule |
| [docs/ABLATIONS.md](docs/ABLATIONS.md) | ablations of every component, how the ensemble was chosen, error analysis |
| [docs/SCORING.md](docs/SCORING.md) | the metric, how we validated without the leaderboard, results, external test, submission history |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | every command, from data preparation to retraining and the TA kit |
| [docs/paper_comparison.md](docs/paper_comparison.md) | related work (2023–2026) and fair comparisons: the WaferMapVQA VLM method, ResNet-18 and ViT-Tiny retrained on our data |
| [docs/figures/](docs/figures/) | figures of these documents (`scripts/make_figures.py`) and of the report (`scripts/report_figures.py`) |

## Data (not in this repository)

| where | what | source |
|---|---|---|
| `data/` | competition files: `train.csv`, `examples.csv`, `test.csv`, `cause_reference_sheet.csv`, `sample_submission.csv`, `images/*.png` (1,520) | Kaggle competition `wafer-map-vqa` (download it yourself; the rules do not allow redistribution) |
| `external/wm811k/wm811k.npz` | 172,950 labelled WM-811K wafer maps, used only to render training wafers | built by `pipelines/prepare_data.sh` from the official release http://mirlab.org/dataSet/public/MIR-WM811K.zip (Wu, Jang & Chen, *IEEE Trans. Semiconductor Manufacturing* 2015); the Kaggle copy `LSWMD.pkl` gives identical files |

## Fairness

- **Inference is visual only.** The answers come from the networks applied to the test image. There is no lookup,
  nearest-neighbour search, hashing or matching of test images against any data source.
- **External data:** only the public WM-811K dataset, used to render training data (allowed by the rules).
- **No test labels**, no hand labelling, no self-training or pseudo-labels on test images, no remote API at
  inference.
- **Model selection.** Checkpoints, the decision rule, the fine-tuning steps and the ensemble candidates were chosen on
  simulated wafers or the 520 answered wafers. One choice used the public leaderboard: among three averages that were
  all better on the simulated sets (2, 3 and 4 networks: 0.963, 0.961, 0.962 public, within noise of each other), we
  kept the simplest, which also scored best. A rule fixed in advance would have kept N1 alone (+0.0027 < +0.005).
  Details: docs/ABLATIONS.md §6.

## Repository map

| path | contents |
|---|---|
| `prism/` | the library: `comp2/` (generator, SetProgramNet, training, fine-tuning, inference engine, decisions), `comp/` (image decoding, questions, answer rules, metric), `geometry.py` (D4) |
| `scripts/` | `comp2_run.py` (train / finetune / eval / predict), `check_report.py`, `predict_set_a.py`, `ablate.py`, `consistency.py`, `rotation_test.py`, `external_mixedwm38.py`, `compare_ensembles.py`, `baseline_cnn_vit.py`, `vlm_baseline.py`, figures, data preparation |
| `configs/` | `comp2_5090_fullxxl.yaml` (stage A), `comp2_5090_exact.yaml` (stages B and C), `comp2_5090.yaml` (prediction), `comp2_5090_notest40.yaml` (held-out network), `comp2_5090_cont.yaml` (style control) |
| `pipelines/` | `predict.sh`, `prepare_data.sh`, `train_exact.sh` (N1), `train_large.sh` (N2), `external_test.sh`, `get_extra_weights.sh`; `ablation/` (held-out network, controls, baselines) |
| `runs/comp2/<tag>/` | checkpoints (`best.pt`), training logs (`val_log.csv`, `history.json`, `train_info.json`), fine-tuning records |
| `runs/comp2/` | WM-811K index splits, comparison logs (`compare*.log`), the pre-registered decision rule, N2's training log |
| `runs/predictions/set_a/` | the answers of every model on set A |
| `runs/ablation/`, `runs/ext/` | ablation, consistency, rotation and data records; MixedWM38 results |
| `runs/baseline/`, `runs/vlm/` | results and logs of the comparison models |
| `reference/` | the submitted `submission.csv` |
| `submission/` | TA Submission Kit sources and `build_zips.py` |
| `docs/` | documentation and figures |

Shipped checkpoints:

| tag | role | size |
|---|---|---|
| `fe_s141_ft` | **N1**, final | 89 MB |
| `fw_s161_ft` | **N2**, final (`best.pt.part0` + `part1`; `predict.sh` and `setup.sh` join them) | 128 MB |
| `fz_s41`, `fe_s141` | N1 after stages A and B (ablations; starting point of `train_exact.sh`) | 89 MB each |
| `nt_s51`, `nt_s51_ft` | held-out network of the model comparison (docs/ABLATIONS.md §5); not part of the final system | 89 MB each |

The checkpoints used only by comparisons and ablations (ResNet-18, ViT-Tiny, the style control, the second seed, N2 before
fine-tuning, the cross-validation network) are in the branch `extra-weights`: `bash pipelines/get_extra_weights.sh`.
