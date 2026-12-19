"""Second-generation driver.

python scripts/comp2_run.py train   --config configs/comp2_5090.yaml --tag sp_s0 [--set seed=0 steps=40000]
python scripts/comp2_run.py eval    --config configs/comp2_5090.yaml --tags sp_s0 sp_s1 sp_s2
python scripts/comp2_run.py predict --config configs/comp2_5090.yaml --tags sp_s0 sp_s1 sp_s2 --out runs/comp2/final
python scripts/comp2_run.py finetune --config configs/comp2_5090.yaml --tag sp_s0 --tags sp_s0 sp_s1 sp_s2
`eval` / `predict` average the posteriors of all given runs (ensemble); --gen1 runs/comp/w96/best.pt adds the
first-generation network to the ensemble. `finetune` cross-validates answer fine-tuning on --tag, then (only if it
helps) fine-tunes every run in --tags on all labelled wafers and saves them as <tag>_ft.
"""
import argparse
import json
import os

import _bootstrap  # noqa: F401
import numpy as np
import torch
import yaml

from prism.comp.data import load_split
from prism.comp.rules import load_cause_sheet
from prism.comp2 import engine as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "predict", "finetune"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="sp_s0")
    ap.add_argument("--tags", nargs="*")
    ap.add_argument("--out", default="runs/comp2/final")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--gen1", default=None, help="first-generation best.pt to add to the ensemble")
    ap.add_argument("--steps", type=int, default=None, help="finetune: skip CV and use this many steps")
    ap.add_argument("--retrieval", default=None, help="predict: npz from scripts/retrieve.py; verified wafers use it")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    for s in a.set:
        k, v = s.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    root, work = cfg["data_root"], cfg["work_dir"]
    sheet = load_cause_sheet(os.path.join(root, "cause_reference_sheet.csv"))
    real = load_split(root, "train") + load_split(root, "examples")
    if a.cmd == "train":
        return E.train(cfg, real, sheet, os.path.join(work, a.tag))
    if a.cmd == "finetune":
        return finetune(a, cfg, real, sheet, work)

    tags = a.tags or [a.tag]
    L = [E.load(os.path.join(work, t, "best.pt")) for t in tags]
    models = [m for m, _ in L]
    if a.gen1:
        from prism.comp2.gen1 import Gen1
        g1 = Gen1(a.gen1).eval()
        models.append(g1)
        print(f"[eval] + first-generation network {a.gen1} (step {g1.ck.get('step')})")
    if any(os.path.exists(os.path.join(work, t, "finetuned.json")) for t in tags):
        print("[note] fine-tuned networks have seen the labelled wafers: their 'real' scores are in-sample; "
              "the honest estimate is in ft_cv.json")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sv = E.SimVal(L[0][1]["cfg"])
    priors = {**sv.priors, "sheet": sheet}
    rows = []
    for t, (m, ck) in zip(tags, L):
        s = sv.score([m])
        r, per, _ = E.real_score([m], real, priors)
        rows.append({"run": t, "step": ck["step"], "sim": s, "real": r, "per": per})
        print(f"[eval] {t:14s} step {ck['step']:6d} | sim {s['sim']:.4f} | real {r:.4f} " +
              " ".join(f"{q}={v:.3f}" for q, v in per.items()))
    s = sv.score(models)
    r, per, ans = E.real_score(models, real, priors)
    npar = sum(sum(p.numel() for p in m.parameters()) for m in models) / 1e6
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(f"[eval] ENSEMBLE of {len(models)} | sim {s['sim']:.4f} | real {r:.4f} " +
          " ".join(f"{q}={v:.3f}" for q, v in per.items()))
    print("[eval] real accuracy by true defect count:", json.dumps(E.breakdown(real, ans)))
    print(f"[model] {len(models)} network(s), {npar:.2f} M parameters in total, peak GPU memory at inference {peak:.2f} GB")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump({"runs": rows, "ensemble": {"sim": s, "real": r, "per": per, "by_count": E.breakdown(real, ans)},
                   "params_M": npar, "peak_inference_GB": peak, "priors": {k: sv.priors[k].tolist() for k in sv.priors}}, f,
                  indent=1)
    if a.cmd == "predict":
        test = load_split(root, "test")
        P = E.posterior(models, [w.grid for w in test])
        if a.retrieval:
            from retrieve import onehot
            z = np.load(a.retrieval)
            R = {str(i): {"count": int(z["count"][n]), "edge": int(z["edge"][n]), "share_bin": int(z["share_bin"][n]),
                          "set": int(z["set"][n]), "largest": int(z["largest"][n]), "present": z["present"][n]}
                 for n, i in enumerate(z["ids"])}
            hit = 0
            for i, w in enumerate(test):
                if w.image_id in R:
                    hit += 1
                    for k, v in onehot(R[w.image_id]).items():
                        if k in P:
                            P[k][i] = v
            print(f"[predict] verified retrieval answers {hit}/{len(test)} wafers; the network answers the rest")
        out = []
        for i, w in enumerate(test):
            d = E.decide(w.qs, {k: v[i] for k, v in P.items()}, priors)
            out += [(Q.row_id, d[q]) for q, Q in w.qs.items()]
        out.sort()
        path = os.path.join(a.out, "submission.csv")
        with open(path, "w", newline="") as f:
            f.write("row_id,answer\n" + "".join(f"{r},{x}\n" for r, x in out))
        print(f"[predict] {len(out)} rows -> {path}; mean predicted count distribution {np.round(P['count'].mean(0), 3)}")


def finetune(a, cfg, real, sheet, work):
    from prism.comp2 import finetune as FT
    base = os.path.join(work, a.tag)
    m, ck = E.load(os.path.join(base, "best.pt"))
    fcfg = {**ck["cfg"], **{k: v for k, v in cfg.items() if k.startswith("ft_") or k in ("num_workers",)}}
    if a.steps is None:
        steps, _ = FT.cross_validate(m, fcfg, real, sheet, base, folds=fcfg.get("ft_folds", 4),
                                     checkpoints=tuple(fcfg.get("ft_checkpoints", (250, 500, 1000, 2000))))
    else:
        steps = a.steps
    with open(os.path.join(base, "ft_choice.json"), "w") as f:
        json.dump({"steps": steps, "cv_run": a.tag}, f)
    if not steps:
        print("[finetune] cross-validation found no gain: the networks are NOT fine-tuned")
        return
    for t in a.tags or [a.tag]:
        out = os.path.join(work, t + "_ft")
        if os.path.exists(os.path.join(out, "finetuned.json")):
            print(f"[finetune] {t}_ft already done"); continue
        m, ck = E.load(os.path.join(work, t, "best.pt"))
        fm = FT.finetune_all(m, {**fcfg, "seed": ck["cfg"].get("seed", 0)}, real, sheet, steps, seed=ck["cfg"].get("seed", 0))
        os.makedirs(out, exist_ok=True)
        torch.save({"state_dict": fm.state_dict(), "cfg": ck["cfg"], "step": ck["step"], "ft_steps": steps},
                   os.path.join(out, "best.pt"))
        with open(os.path.join(out, "finetuned.json"), "w") as f:
            json.dump({"from": t, "steps": steps}, f)
        print(f"[finetune] {t} -> {out} ({steps} steps on all {len(real)} labelled wafers)")


if __name__ == "__main__":
    main()
