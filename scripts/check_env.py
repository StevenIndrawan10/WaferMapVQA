"""Check that this machine can run the training offline.

python scripts/check_env.py
"""
import importlib
import os
import sys

ok = True
print(f"python {sys.version.split()[0]}")
for mod, need in (("numpy", None), ("scipy", None), ("PIL", None), ("yaml", None), ("torch", None)):
    try:
        m = importlib.import_module(mod)
        v = getattr(m, "__version__", "?")
        msg = f"  {mod:6s} {v}"
        if need and tuple(int(x) for x in v.split("+")[0].split(".")[:2]) < tuple(int(x) for x in need.split(".")):
            msg += f"   <-- RTX 50xx (Blackwell) needs torch >= {need} built for CUDA 12.8"
            ok = False
        print(msg)
    except Exception as e:
        print(f"  {mod:6s} MISSING ({e.__class__.__name__})")
        ok = False

try:
    import torch
    print(f"  cuda available: {torch.cuda.is_available()}  torch cuda: {torch.version.cuda}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"  gpu: {p.name}  {p.total_memory / 2**30:.1f} GB  capability {p.major}.{p.minor}")
        x = torch.randn(256, 256, device="cuda")
        (x @ x).sum().item()  # fails here if the wheel has no kernels for this GPU (RTX 50xx needs torch>=2.7, cu128)
        print("  cuda matmul: OK")
    else:
        ok = False
except Exception as e:
    print(f"  CUDA test FAILED: {e}")
    ok = False

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for f in ("data/train.csv", "data/test.csv", "data/examples.csv", "data/cause_reference_sheet.csv",
          "external/wm811k/wm811k.npz", "runs/comp/reverse/bg_stats.json"):
    p = os.path.join(root, f)
    exists = os.path.exists(p)
    ok &= exists
    print(f"  {'ok     ' if exists else 'MISSING'} {f}")
n_img = len(os.listdir(os.path.join(root, "data/images"))) if os.path.isdir(os.path.join(root, "data/images")) else 0
print(f"  images: {n_img} (expected 1520)")
ok &= n_img >= 1520
print(f"  cpu cores: {os.cpu_count()}")
print("\nREADY" if ok else "\nNOT READY - fix the lines above")
sys.exit(0 if ok else 1)
