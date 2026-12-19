"""Build the TA Submission-Kit zips (one per system) from this repository.

    python submission/build_zips.py            -> dist/generalist.zip, dist/exact.zip, dist/certified_hybrid.zip

Each zip holds README.md, inference.py, setup.sh, pyproject.toml, uv.lock, .python-version, method.json, priors.json
and the code inference.py imports (prism/ and four scripts). No weights: setup.sh downloads them from this
repository (raw GitHub link in method.json) and checks their SHA-256. Check a zip with the TA's runner:
    uv run run_submission.py dist/certified_hybrid.zip --data_dir data --reference reference/certified_hybrid_submission.csv
"""
import os
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "submission")
KIT = ["inference.py", "setup.sh", "pyproject.toml", "uv.lock", ".python-version", "priors.json"]
SCRIPTS = ["retrieve.py", "convert_wm811k.py", "extract_unlabelled.py", "_bootstrap.py"]
SYSTEMS = {
    "generalist": ("SetProgramNet trained without any WM-811K wafer the test set was built from (nt_s51_ft)", "0.804"),
    "exact": ("SetProgramNet trained on all WM-811K wafers with the host's exact recipe (fe_s141_ft)", "0.954"),
    "certified_hybrid": ("certified analysis-by-synthesis decoding over public WM-811K (3 passes); "
                         "SetProgramNet fe_s141_ft answers the wafers that cannot be certified", "0.998"),
}
README = """# WaferMapVQA submission: {name}

{desc}. Kaggle public leaderboard: {score}. Full code, training and documentation:
https://github.com/StevenIndrawan10/WaferMapVQA

- Model: SetProgramNet, a D4-equivariant (p4m) U-Net with an exact posterior over the 44 admissible defect sets;
  23.25 M parameters. Answers are marginals of that posterior, chosen by a balanced-accuracy rule.
- Peak GPU memory (nvidia-smi, TA runner): 6.0 GB. Inference time on an RTX 5090: {time}.
- External data: WM-811K (Wu, Jang & Chen, IEEE TSM 2015), http://mirlab.org/dataSet/public/MIR-WM811K.zip{ext}.
- No test labels, no training on test images, no remote API at inference.

```bash
uv sync --locked
bash setup.sh        # downloads the weights{setup}
uv run python inference.py --data_dir <folder with test.csv, images/, cause_reference_sheet.csv> --output submission.csv
```
"""


def build(name, out_dir):
    d = os.path.join(out_dir, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "scripts"))
    for f in KIT:
        shutil.copy(os.path.join(SUB, f), d)
    shutil.copy(os.path.join(SUB, "methods", name + ".json"), os.path.join(d, "method.json"))
    shutil.copytree(os.path.join(ROOT, "prism"), os.path.join(d, "prism"), ignore=shutil.ignore_patterns("__pycache__"))
    for f in SCRIPTS:
        shutil.copy(os.path.join(ROOT, "scripts", f), os.path.join(d, "scripts"))
    desc, score = SYSTEMS[name]
    hyb = name == "certified_hybrid"
    with open(os.path.join(d, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(README.format(name=name, desc=desc, score=score, time="about 11 min" if hyb else "under 1 min",
                              ext=" (downloaded and converted by setup.sh)" if hyb else " (training only)",
                              setup=" and builds the WM-811K library" if hyb else ""))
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
