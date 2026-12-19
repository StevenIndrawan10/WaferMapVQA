"""Does training on ALL of WM-811K help on REAL competition wafers?

The 520 labelled wafers were built by the host from WM-811K exactly like the test. Run-3/4 networks never saw their
WM-811K sources; full-pool networks (fp_*, fb_*) did, just as they will have seen the test's sources. So the 'real'
column of val_log.csv (labelled answers are NOT used in training) at matched steps measures the gain the full pool
brings to wafers built like the test.

python scripts/pilot_check.py fp_s20 sp_s0 sp_s1 sp_s2 sa_s10
"""
import csv
import os
import sys

tags = sys.argv[1:] or ["fp_s20", "sp_s0", "sp_s1", "sp_s2", "sa_s10", "sa_s11"]
logs = {}
for t in tags:
    p = os.path.join("runs/comp2", t, "val_log.csv")
    if os.path.exists(p):
        logs[t] = {int(r["step"]): r for r in csv.DictReader(open(p))}
    else:
        print(f"(no log for {t}: {p})")
if not logs:
    sys.exit("no logs found")
w = max(10, max(len(t) for t in logs) + 2)
steps = sorted(set.intersection(*[set(v) for v in logs.values()]))
print("real score (520 labelled wafers, answers never used in training) at matched steps")
print("step    " + "".join(f"{t:>{w}s}" for t in logs))
show = steps[::2] + ([steps[-1]] if steps and steps[-1] not in steps[::2] else [])
for s in show:
    print(f"{s:6d}  " + "".join(f"{float(logs[t][s]['real']):{w}.4f}" for t in logs))

print("\nbest-'sim' checkpoint of each run:")
for t, v in logs.items():
    b = max(v.values(), key=lambda r: float(r["sim"]))
    last = [float(r["real"]) for _, r in sorted(v.items())][-5:]
    print(f"  {t:{w}s} step {b['step']:>6s}  sim {b['sim']}  seen {b.get('seen', '-')}  real {b['real']}  "
          f"(mean real over the last {len(last)} evals {sum(last) / len(last):.4f})")

full = [t for t in logs if "fp_" in t or "fb_" in t]          # full-pool networks
rest = [t for t in logs if t not in full]
late = steps[len(steps) // 2:]          # second half of training, where the comparison matters
if full and rest and late:
    mean = lambda ts: sum(float(logs[t][s]["real"]) for t in ts for s in late) / (len(ts) * len(late))
    d = mean(full) - mean(rest)
    print(f"\nmean real over matched steps {late[0]}..{late[-1]}: full pool {mean(full):.4f} ({', '.join(full)})"
          f"  vs  clean {mean(rest):.4f} ({', '.join(rest)})  ->  difference {d:+.4f}")
    print("decision: " + ("GO - full pool clearly helps on wafers built like the test" if d >= 0.015 else
                          "NO-GO - gain too small to beat leaderboard noise; do not spend the long run" if d < 0.008 else
                          "UNCLEAR - small gain; send this output before deciding"))
