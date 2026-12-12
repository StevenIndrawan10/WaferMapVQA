"""Report-only: real-wafer score (520 labelled wafers; answers are never used in pre-training) of each run's
best-'sim' checkpoint and the mean of its last 5 evaluations.   python scripts/real_report.py fb_s30 fb_s31 ...
"""
import csv
import os
import sys

for t in sys.argv[1:]:
    p = os.path.join("runs/comp2", t, "val_log.csv")
    if not os.path.exists(p):
        print(f"  {t:10s} (no log)"); continue
    rows = list(csv.DictReader(open(p)))
    b = max(rows, key=lambda r: float(r["sim"]))
    last = [float(r["real"]) for r in rows[-5:]]
    print(f"  {t:10s} step {int(b['step']):6d}  sim {float(b['sim']):.4f}  seen {b.get('seen', '-')}  "
          f"real {float(b['real']):.4f}  (mean real, last {len(last)} evals {sum(last) / len(last):.4f})")
