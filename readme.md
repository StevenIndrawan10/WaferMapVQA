Group 03

# WaferMapVQA: SetProgramNet

This repo holds the code for our CS6550 WaferMapVQA submission. The model is a single D4-equivariant U-Net, `fx_s40_ft` (16.0 M parameters):
- pre-trained only on simulated wafers generated from public WM-811K data;
- fine-tuned on the answers of the 520 labelled competition wafers;
- scored **0.941** on the public leaderboard.

**[REPRODUCE.md](REPRODUCE.md) is the full guide:** method, fairness rules, every command, expected numbers and troubleshooting. It is written so that a person or an AI assistant can reproduce the result from it alone.

## Quick start

```bash
pip install -r requirements.txt            # torch >= 2.7 with CUDA 12.8 for RTX 50xx GPUs
# put the data in place (not included, see below), then:
python scripts/check_env.py                # must end with READY
bash reproduce.sh predict             # from the checkpoint: runs/comp2/final6_fx/submission.csv (minutes)
bash reproduce.sh all                 # full rebuild: data prep, training (~8-10 h on an RTX 5090), fine-tuning, prediction
```

## Data (not included; download it yourself)

| Put here | What | Source |
|---|---|---|
| `data/train.csv`, `data/test.csv`, `data/examples.csv`, `data/cause_reference_sheet.csv`, `data/sample_submission.csv`, `data/images/*.png` (1520) | competition data | Kaggle competition "WaferMapVQA (Pilot)", Data tab |
| `external/wm811k/LSWMD.pkl` | WM-811K wafer maps | the public WM-811K release (`LSWMD.pkl`, about 2 GB) |

The first step of `bash reproduce.sh all` converts `LSWMD.pkl` to `external/wm811k/wm811k.npz`. For `predict`, convert it once yourself:
```bash
python -I scripts/convert_wm811k.py --pkl external/wm811k/LSWMD.pkl --out external/wm811k/wm811k
```

## What is included

| Path | |
|---|---|
| `prism/`, `scripts/`, `configs/` | only the code and configs the pipeline uses |
| `reproduce.sh` | one-command reproduction |
| `runs/comp2/split.npz`, `split_all.npz`, `split.json`, `split.log` | WM-811K index splits (leak-free split and full pool) |
| `runs/comp/reverse/bg_stats.json` | background statistics recovered from training wafers |
| `runs/comp2/sp_s0/ft_choice.json` | fine-tuning step count (4000), chosen by 4-fold cross-validation |
| `runs/comp2/fx_s40_ft/best.pt` | the trained checkpoint (64 MB), if added (see REPRODUCE.md, section 6) |

## Hardware

- **Training:** one RTX 5090 (32 GB), 17.7 GB peak memory at batch 256.
- **Inference:** one GPU, 3.16 GB peak, far below the 24 GB limit of the competition rules.
