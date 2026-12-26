"""Build the TA submission zip: python submission/build_zips.py -> dist/submission.zip"""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = ["README.md", "inference.py", "setup.sh", "pyproject.toml", "uv.lock", ".python-version", "priors.json", "method.json"]
TRAINING_ONLY = ("finetune.py", "evalsim.py")


def main():
    files = [(os.path.join(ROOT, "submission", f), f) for f in KIT]
    for folder, _, names in sorted(os.walk(os.path.join(ROOT, "prism"))):
        for n in sorted(names):
            if n.endswith(".py") and n not in TRAINING_ONLY:
                p = os.path.join(folder, n)
                files.append((p, os.path.relpath(p, ROOT).replace(os.sep, "/")))
    os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
    out = os.path.join(ROOT, "dist", "submission.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for src, name in files:
            info = zipfile.ZipInfo(name, (2026, 12, 26, 0, 0, 0))
            info.external_attr = (0o755 if name.endswith(".sh") else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            with open(src, "rb") as f:
                z.writestr(info, f.read().replace(b"\r\n", b"\n"))
    print(f"{out}: {len(files)} files, {os.path.getsize(out)} bytes")


if __name__ == "__main__":
    main()
