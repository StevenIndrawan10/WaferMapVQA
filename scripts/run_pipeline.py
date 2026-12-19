"""Drive the perception -> measure -> reason pipeline.

python scripts/run_pipeline.py --config configs/default.yaml --stages all
python scripts/run_pipeline.py --config configs/default.yaml --stages train,infer,reason,evaluate --dataset wm811
Stages: splits, calibrate, train, infer, reason, evaluate, submit  (all = in this order)
"""
import argparse

import _bootstrap  # noqa: F401

from prism import pipeline as P

ORDER = ["splits", "calibrate", "train", "infer", "reason", "evaluate", "submit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--stages", default="all")
    ap.add_argument("--dataset", default=None, help="wm38 | wm811 (default: both / config)")
    ap.add_argument("--folds", type=int, default=0, help="K>1: also produce out-of-fold train predictions")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    args = ap.parse_args()
    cfg = P.load_cfg(args.config, args.set)
    if args.dataset:
        cfg["data"]["dataset"] = args.dataset
    stages = ORDER if args.stages == "all" else args.stages.split(",")
    dss = P._datasets(cfg)
    for st in stages:
        print(f"\n================ stage: {st} ================")
        if st == "splits":
            P.stage_splits(cfg)
        elif st == "calibrate":
            P.stage_calibrate(cfg)
        elif st == "train":
            for ds in dss:
                P.stage_train(cfg, ds, args.folds)
        elif st == "infer":
            for ds in dss:
                P.stage_infer(cfg, ds)
        elif st == "reason":
            for ds in dss:
                P.stage_reason(cfg, ds)
        elif st == "evaluate":
            for ds in dss:
                P.stage_evaluate(cfg, ds)
        elif st == "submit":
            for ds in dss:
                P.stage_submit(cfg, ds)
        else:
            raise SystemExit(f"unknown stage {st}")


if __name__ == "__main__":
    main()
