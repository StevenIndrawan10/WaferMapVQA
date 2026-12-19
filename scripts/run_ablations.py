"""Ablations with identical splits, seeds and budgets. Each variant changes ONE thing.

python scripts/run_ablations.py --config configs/default.yaml --variants all
Results: <work_dir>/ablations/summary.md
"""
import argparse
import copy
import json
import os
import shutil

import _bootstrap  # noqa: F401

from prism import pipeline as P

VARIANTS = {
    "full": [],
    "no_synthesis": ["perception.synth_prob=0"],
    "strict_heldout_synth": ["perception.synth_allow_heldout=false"],
    "cnn_baseline": ["perception.mask_loss=0", "perception.synth_prob=0", "perception.loc_head=false",
                     "perception.fact_head=false"],
    "no_equivariance": ["perception.equivariant_aug=false", "perception.tta=false"],
    "no_logit_adjust": ["perception.la_tau=0", "perception.balanced_sampler=none"],
    "uncalibrated_tools": ["__no_calibration__"],
    "no_tta": ["__no_tta__"],
}


def headline(rep, ds):
    if ds == "wm38":
        keys = ["q1_acc", "q2_set_f1", "q2_exact", "q3_set_f1", "q4_field_acc", "q5_acc"]
        h = {k: rep.get(k, {}).get("mean") if rep.get(k) else None for k in keys}
        h["cluster_f1"] = rep.get("q4_fields", {}).get("cluster_f1")
        return h
    h = {k: v.get("mean") for k, v in rep.items() if isinstance(v, dict) and "mean" in v}
    c = rep.get("classification", {})
    h.update({"macro_recall": c.get("macro_recall"), "miss_rate": c.get("miss_rate"),
              "false_alarm": c.get("false_alarm_rate")})
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--variants", default="all")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    base = P.load_cfg(args.config, args.set)
    main_dir = base.get("work_dir", "runs/main")
    names = list(VARIANTS) if args.variants == "all" else args.variants.split(",")
    results = {}
    for name in names:
        ovs = VARIANTS[name]
        cfg = P.load_cfg(args.config, args.set + [o for o in ovs if not o.startswith("__")])
        cfg["work_dir"] = os.path.join(main_dir, "ablations", name)
        print(f"\n######## variant {name}: {ovs}")
        for ds in P._datasets(cfg):
            src, dst = P.wdir(base, ds), P.wdir(cfg, ds)
            for fn in ("splits.json", "q4_templates.json") + (() if "__no_calibration__" in ovs else ("tools.json", "q4_learned.pkl")):
                if os.path.exists(os.path.join(src, fn)):
                    shutil.copy(os.path.join(src, fn), os.path.join(dst, fn))
            retrain = name not in ("uncalibrated_tools", "no_tta")
            if retrain:
                P.stage_train(cfg, ds)
                P.stage_infer(cfg, ds, ("val", "heldout"))
            else:
                pdir = os.path.join(src, cfg.get("perception_tag", "perception"))
                if os.path.exists(pdir) and not os.path.exists(os.path.join(dst, "perception")):
                    shutil.copytree(pdir, os.path.join(dst, "perception"))
                if os.path.exists(os.path.join(src, "oof.pkl")):
                    shutil.copy(os.path.join(src, "oof.pkl"), os.path.join(dst, "oof.pkl"))
                P.stage_infer(cfg, ds, ("val", "heldout"), tta=False if name == "no_tta" else None)
                if name == "no_tta":  # reasoning uses TTA-free predictions too
                    for sp in ("val", "heldout"):
                        p = os.path.join(dst, f"preds_{sp}_notta.pkl")
                        if os.path.exists(p):
                            shutil.copy(p, os.path.join(dst, f"preds_{sp}.pkl"))
            P.stage_reason(cfg, ds)
            reps = P.stage_evaluate(cfg, ds)
            for sp, rep in reps.items():
                results.setdefault(name, {})[f"{ds}:{sp}"] = headline(rep, ds)
    out = os.path.join(main_dir, "ablations")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(results, f, indent=1)
    lines = []
    for key in sorted({k for r in results.values() for k in r}):
        metrics = sorted({m for r in results.values() for m in r.get(key, {})})
        lines.append(f"\n### {key}\n")
        lines.append("| variant | " + " | ".join(metrics) + " |")
        lines.append("|---|" + "---|" * len(metrics))
        for name, r in results.items():
            row = r.get(key, {})
            lines.append(f"| {name} | " + " | ".join("" if row.get(m) is None else f"{row[m]:.4f}" for m in metrics) + " |")
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
