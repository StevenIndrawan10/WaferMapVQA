"""Build the TA Submission-Kit zips (one per system) from this repository.

    python submission/build_zips.py            -> dist/ensemble_d4.zip, dist/exact_d4.zip, dist/exact.zip, dist/generalist.zip

Each zip holds README.md, inference.py, setup.sh, pyproject.toml, uv.lock, .python-version, method.json, priors.json
and prism/ (the network and the answer rules). No weights: setup.sh downloads them from this repository (raw GitHub
link in method.json) and checks their SHA-256. Check a zip with the TA's runner:
    uv run run_submission.py dist/ensemble_d4.zip --data_dir data --reference reference/ensemble_d4_submission.csv
"""
import os
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "submission")
KIT = ["inference.py", "setup.sh", "pyproject.toml", "uv.lock", ".python-version", "priors.json"]
SYSTEMS = {
    "ensemble_d4": ("SetProgramNet ensemble: the mean posterior of SetProgramNet-Exact (fe_s141_ft, 23.25 M parameters) "
                    "and SetProgramNet-Exact-Large (fw_s161_ft, 32.1 M parameters), each averaged over the 8 "
                    "rotations/flips of each wafer in a canonical order, so rotating or flipping a test image changes "
                    "no answer", "0.963 (final submission)"),
    "exact_d4": ("SetProgramNet-Exact (fe_s141_ft), posteriors averaged over the 8 rotations/flips of each wafer in a "
                 "canonical order, so rotating or flipping a test image changes no answer", "0.953"),
    "exact": ("SetProgramNet-Exact (fe_s141_ft), one forward pass per wafer", "0.954"),
    "generalist": ("SetProgramNet-Generalist (nt_s51_ft), trained without any WM-811K wafer the test set was built "
                   "from; one forward pass per wafer", "0.804"),
}
README = """# WaferMapVQA submission: {name}

{desc}. Kaggle public leaderboard: {score}. Full code, training and documentation:
https://github.com/StevenIndrawan10/WaferMapVQA

- Visual method: every answer is predicted from the test image itself. The image is decoded into its 40x40 die
  grid; SetProgramNet (a p4m group-equivariant U-Net) outputs one posterior over the 44
  admissible defect sets, and each letter is chosen by a balanced-accuracy rule. No lookup, matching or hashing
  against WM-811K or any other data.
- Training data: wafers rendered from public WM-811K (Wu, Jang & Chen, IEEE TSM 2015) and the 520 answered
  competition wafers; not needed at inference.
- No test labels, no training on test images, no remote API at inference.

```bash
uv sync --locked
bash setup.sh        # downloads the network weights (SHA-256 checked)
uv run python inference.py --data_dir <folder with test.csv, images/, cause_reference_sheet.csv> --output submission.csv
```
"""


def build(name, out_dir):
    d = os.path.join(out_dir, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for f in KIT:
        shutil.copy(os.path.join(SUB, f), d)
    shutil.copy(os.path.join(SUB, "methods", name + ".json"), os.path.join(d, "method.json"))
    shutil.copytree(os.path.join(ROOT, "prism"), os.path.join(d, "prism"), ignore=shutil.ignore_patterns("__pycache__"))
    desc, score = SYSTEMS[name]
    with open(os.path.join(d, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(README.format(name=name, desc=desc, score=score))
    z = os.path.join(out_dir, name + ".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(d):
            for fn in sorted(files):
                p = os.path.join(root, fn)
                zf.write(p, os.path.relpath(p, d))
    shutil.rmtree(d)
    print(f"{z}: {os.path.getsize(z)} bytes")


if __name__ == "__main__":
    out = os.path.join(ROOT, "dist")
    os.makedirs(out, exist_ok=True)
    for n in SYSTEMS:
        build(n, out)
