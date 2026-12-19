"""Reasoning-VLM stages (run after run_pipeline.py reason stage, with --folds K for OOF cards).

python scripts/run_vlm.py --stage build
python scripts/run_vlm.py --stage sft
python scripts/run_vlm.py --stage grpo
python scripts/run_vlm.py --stage predict --splits val,heldout,test
python scripts/run_vlm.py --stage route          # per-question choice on val, writes final submission
Baselines: --set vlm.with_card=false (end-to-end VLM), --stage predict --adapter none (zero-shot).
"""
import argparse
import csv
import json
import os
import pickle
import random

import _bootstrap  # noqa: F401

from prism import pipeline as P
from prism.geometry import D4, IDENTITY
from prism.vlm.data import build_records, transform_record


def vdir(cfg, tag):
    d = os.path.join(cfg.get("work_dir", "runs/main"), "vlm", tag)
    os.makedirs(d, exist_ok=True)
    return d


def _jsonl_write(recs, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def _jsonl_read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--splits", default="val,heldout,test")
    ap.add_argument("--tag", default=None, help="run name (default: card / nocard)")
    ap.add_argument("--adapter", default=None, help="adapter dir for predict (default: grpo, else sft); 'none' = zero-shot")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = P.load_cfg(args.config, args.set)
    vc = cfg["vlm"]
    with_card = vc.get("with_card", True)
    tag = args.tag or ("card" if with_card else "nocard")
    d = vdir(cfg, tag)
    dss = P._datasets(cfg)

    if args.stage == "build":
        for split in ["train"] + args.splits.split(","):
            recs = []
            for ds in dss:
                S = P.load_system(cfg, ds)
                samples = [s for s in P.get_samples(cfg, ds) if s.split == split]
                if split == "train":
                    oof_p = os.path.join(P.wdir(cfg, ds), "oof.pkl")
                    if not os.path.exists(oof_p):
                        print(f"[vlm] WARNING: no OOF predictions for {ds}; run run_pipeline.py --stages train --folds 5. "
                              "Skipping train records (cards from an in-sample model would leak).")
                        continue
                    preds = P._load(oof_p)
                else:
                    preds = P._load_preds(cfg, ds, split)
                recs += build_records(S, samples, preds, views_per_record=vc.get("views_per_record", 1) if split == "train" else 0,
                                      seed=cfg.get("seed", 0), with_card=with_card)
            if split != "train" and vc.get("test_views", 1) > 1:
                rnd = random.Random(0)
                extra = []
                for r in recs:
                    for t in rnd.sample([v for v in D4 if v != IDENTITY], vc["test_views"] - 1):
                        extra.append(transform_record(r, t))
                recs += extra
            if split == "train" and len(recs) > vc.get("sft_max_records", 60000):
                random.Random(0).shuffle(recs)
                recs = recs[: vc["sft_max_records"]]
            _jsonl_write(recs, os.path.join(d, f"{split}.jsonl"))
            print(f"[vlm] {split}: {len(recs)} records")

    elif args.stage == "sft":
        from prism.vlm.train import sft
        sft(_jsonl_read(os.path.join(d, "train.jsonl")), vc, os.path.join(d, "sft"), with_card)

    elif args.stage == "grpo":
        from prism.vlm.train import grpo
        grpo(_jsonl_read(os.path.join(d, "train.jsonl")), vc, os.path.join(d, "grpo"), os.path.join(d, "sft"), with_card)

    elif args.stage == "predict":
        from prism.vlm.train import predict, vote_views
        adapter = args.adapter
        if adapter is None:
            adapter = os.path.join(d, "grpo") if os.path.exists(os.path.join(d, "grpo")) else os.path.join(d, "sft")
        if adapter == "none":
            adapter = None
        name = "zeroshot" if adapter is None else os.path.basename(adapter.rstrip("/\\"))
        for split in args.splits.split(","):
            p = os.path.join(d, f"{split}.jsonl")
            if not os.path.exists(p):
                continue
            recs = _jsonl_read(p)
            texts = predict(recs, vc, adapter, with_card)
            final = vote_views(recs, texts)
            with open(os.path.join(d, f"answers_{name}_{split}.pkl"), "wb") as f:
                pickle.dump(final, f)
            print(f"[vlm] {split}: {len(final)} answers ({name})")

    elif args.stage == "route":
        from prism.vlm.train import route
        name = args.adapter or ("grpo" if os.path.exists(os.path.join(d, "answers_grpo_val.pkl")) else "sft")
        with open(os.path.join(d, f"answers_{name}_val.pkl"), "rb") as f:
            vlm_val = pickle.load(f)
        pipe_val, samples_val = {}, []
        for ds in dss:
            ss, ans = P.answer_split(cfg, ds, "val")
            pipe_val.update(ans)
            samples_val += ss
        choice, table = route(pipe_val, vlm_val, samples_val)
        print("[route] val scores:", json.dumps(table, indent=1))
        print("[route] choice:", choice)
        with open(os.path.join(d, "router.json"), "w") as f:
            json.dump({"choice": choice, "val": table, "vlm": name}, f, indent=1)
        tp = os.path.join(d, f"answers_{name}_test.pkl")
        if os.path.exists(tp):
            with open(tp, "rb") as f:
                vlm_test = pickle.load(f)
            rows = []
            for ds in dss:
                ss, ans = P.answer_split(cfg, ds, "test")
                for s in ss:
                    for qid, a in ans[s.uid].items():
                        if qid.startswith("_"):
                            continue
                        if choice.get(f"{ds}:{qid}") == "vlm" and (s.uid, qid) in vlm_test:
                            a = vlm_test[(s.uid, qid)]
                        rows.append({"dataset": ds, "image": os.path.basename(s.image),
                                     "id": s.meta.get("source_id") or os.path.basename(s.image),
                                     "question_id": cfg.get("submission", {}).get("question_key_format", "Q{n}").format(n=qid[1:]),
                                     "answer": a})
            out = os.path.join(cfg.get("work_dir", "runs/main"), "submission_final.csv")
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["dataset", "image", "id", "question_id", "answer"])
                w.writeheader()
                w.writerows(rows)
            print(f"[route] final routed submission -> {out}")
    else:
        raise SystemExit("unknown stage")


if __name__ == "__main__":
    main()
