"""Step 0: check that the loader understands the release format and that decoding is exact.

python scripts/inspect_data.py --root data
"""
import argparse
import json
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401
import numpy as np

from prism.data.decode import decode_cached
from prism.data.loader import find_annotation_files, load_samples
from prism.data.targets import targets
from prism.measure.q4text import parse_q4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--dataset", default="auto")
    ap.add_argument("--n", type=int, default=2, help="examples per question")
    args = ap.parse_args()
    files = find_annotation_files(args.root)
    print("annotation files:")
    for f in files[:30]:
        print("  ", f)
    samples = load_samples(args.root, args.dataset)
    cnt = Counter((s.dataset, s.split) for s in samples)
    print("\nmaps per (dataset, split):", dict(cnt))
    qcnt = Counter((s.dataset, q) for s in samples for q in s.qa)
    print("questions per (dataset, qid):", dict(sorted(qcnt.items())))
    if samples:
        print("\nraw row keys of the first QA:", list(next(iter(samples[0].qa.values())).raw.keys()))
    shown = defaultdict(int)
    for s in samples:
        for q, qa in sorted(s.qa.items()):
            k = (s.dataset, q)
            if shown[k] >= args.n:
                continue
            shown[k] += 1
            print(f"\n--- {s.dataset} {q} [{s.split}] {s.image}")
            print("Q:", qa.question[:300])
            if qa.options:
                for L, t in sorted(qa.options.items()):
                    print(f"  ({L}) {t[:160]}")
            print("A:", (qa.answer or "<none>")[:500])

    for ds in ("wm38", "wm811"):
        ss = [s for s in samples if s.dataset == ds]
        if not ss:
            continue
        print(f"\n=========== {ds}: decoding / parsing sanity ===========")
        shapes = Counter()
        n_ok, n_tot = 0, 0
        unparsed = 0
        type_cnt, combo_cnt, q3_cnt = Counter(), Counter(), Counter()
        for s in ss[:3000]:
            g = decode_cached(s.image, ds)
            shapes[g.shape] += 1
            t = targets(s)
            q4 = t.get("q4")
            if q4 is not None and q4.get("N") is not None:
                n_tot += 1
                n_ok += int(q4["N"] == int((g > 0).sum()))
            if q4 is not None and not q4["clusters"] and (q4.get("n_major_raw") or 0) > 0:
                unparsed += 1
            if t.get("types") is not None:
                combo_cnt["+".join(sorted(t["types"])) or "Normal"] += 1
                for x in t["types"]:
                    type_cnt[x] += 1
            for x in t.get("q3") or []:
                q3_cnt[x] += 1
            if ds == "wm811" and t.get("cls") is None and s.split == "train":
                unparsed += 0
        print("grid shapes (top 5):", shapes.most_common(5))
        if n_tot:
            print(f"die count in Q4 text == decoded on-wafer dies: {n_ok}/{n_tot} "
                  f"({100 * n_ok / n_tot:.1f}%)  <- must be ~100%, otherwise fix decode.py")
        print("Q4 answers with clusters announced but not parsed:", unparsed)
        print("classes / combos:", combo_cnt.most_common(40))
        if q3_cnt:
            print("Q3 vocabulary (top 40):", q3_cnt.most_common(40))
        if ds == "wm811":
            miss = sum(targets(s).get("cls") is None for s in ss if s.split == "train")
            print("WM811 train maps whose class could not be read from Q2:", miss)


if __name__ == "__main__":
    main()
