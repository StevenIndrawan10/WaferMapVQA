# WaferMapVQA submission, Group 03

SetProgramNet: two rotation-equivariant networks answer all five questions from the wafer image. Kaggle: 0.963 public,
0.951 private. Code, training and report results: https://github.com/StevenIndrawan10/WaferMapVQA

| | |
|---|---|
| model | SetProgramNet, networks N1 and N2, each on 8 rotations / flips of the wafer; probabilities averaged |
| parameter count | 23.25 M + 32.10 M = 55.35 M |
| peak GPU memory | about 1.4 GB for the whole process (`nvidia-smi`), 0.69 GB allocated by PyTorch |
| time | about 5 minutes for the 1,000 test wafers on an RTX 4060 laptop GPU |

## How to run

```bash
uv sync --locked
bash setup.sh        # downloads the weights (222 MB) and checks their SHA-256
uv run python inference.py --data_dir <folder with test.csv, images/, cause_reference_sheet.csv> --output submission.csv
```

## Notes

- The answers come only from the test image: the image is decoded into its 40x40 die grid, the networks give one
  probability to each of the 44 possible defect sets, and every answer is computed from these.
- Trained on wafers generated from the public WM-811K data and on the 520 answered competition wafers. No pretrained
  model, no test images in training, no remote API.
- The weights are pinned to one commit of the repository.
