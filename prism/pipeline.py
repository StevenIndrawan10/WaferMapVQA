"""End-to-end stages. Each stage reads/writes artifacts under <work_dir>/<dataset>/ so stages can be
re-run independently (scripts/run_pipeline.py drives them).

  splits     -> splits.json                      (train / val / heldout from official train only)
  calibrate  -> tools.json, q4_templates.json, q4_learned.pkl   (WM38, fitted on train, checked on val)
  train      -> perception/best.pt  [+ oof.pkl with --folds K]
  infer      -> preds_<split>.pkl                (8-view equivariant TTA)
  reason     -> reasoner.pkl                     (fitted on train(+OOF), tuned on val)
  evaluate   -> report_<split>.json
  submit     -> submission_<dataset>.json/.csv   (official test, run once)
"""
import copy
import csv
import hashlib
import json
import math
import os
import pickle
from collections import defaultdict
from typing import Dict, List

import numpy as np
import yaml

from .constants import NORMAL, Q4_FIELDS, TYPES, WM811_CLASSES
from .data.decode import decode_cached
from .data.loader import load_from_config
from .data.splits import DEFAULT_HELDOUT, apply_splits, leakage_report, load_splits, make_splits, save_splits
from .data.targets import targets as get_targets
from .data.targets import wm811_class
from .eval.metrics import evaluate, set_f1
from .geometry import angle_to_dir
from .measure.calibrate import Calibrator
from .measure.learned import LEARNABLE, LearnedQ4, select_experts
from .measure.q4text import Q4Templates, fields_from_facts, rendered_fields
from .measure.tools import ToolParams, compute_facts, evidence_card, map_features


# ------------------------------------------------------------------------------------------- config

def load_cfg(path, overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        d = cfg
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d.setdefault(kk, {})
        d[ks[-1]] = yaml.safe_load(v)
    return cfg


def wdir(cfg, ds):
    d = os.path.join(cfg.get("work_dir", "runs/default"), ds)
    os.makedirs(d, exist_ok=True)
    return d


def _dump(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _datasets(cfg):
    ds = cfg["data"].get("dataset", "auto")
    return ["wm38", "wm811"] if ds in ("auto", "both") else [ds]


_SAMPLES = {}


def get_samples(cfg, ds):
    key = (cfg["data"]["root"], ds)
    if key not in _SAMPLES:
        c = copy.deepcopy(cfg)
        c["data"]["dataset"] = ds
        _SAMPLES[key] = load_from_config(c)
    samples = copy.deepcopy(_SAMPLES[key])
    sp = os.path.join(wdir(cfg, ds), "splits.json")
    if os.path.exists(sp):
        apply_splits(samples, load_splits(sp))
    return samples


# ------------------------------------------------------------------------------------------- splits

def stage_splits(cfg):
    for ds in _datasets(cfg):
        samples = get_samples(cfg, ds)
        if not samples:
            continue
        sc = cfg.get("splits", {})
        held = sc.get("heldout_combos", DEFAULT_HELDOUT) if ds == "wm38" else []
        sp = make_splits(samples, sc.get("val_frac", 0.15), sc.get("seed", 0), held)
        save_splits(sp, os.path.join(wdir(cfg, ds), "splits.json"))
        apply_splits(samples, sp)
        rep = leakage_report(samples)
        print(f"[{ds}] leakage report (informational, never exploited): {rep}")
        with open(os.path.join(wdir(cfg, ds), "leakage_report.json"), "w") as f:
            json.dump(rep, f, indent=1)


# ------------------------------------------------------------------------------------------- calibrate

def stage_calibrate(cfg):
    for ds in _datasets(cfg):
        if get_samples(cfg, ds):
            _calibrate(cfg, ds)


def _calibrate(cfg, ds):
    samples = get_samples(cfg, ds)
    tr = [s for s in samples if s.split == "train"]
    va = [s for s in samples if s.split == "val"]
    items = [(np.array(decode_cached(s.image, ds)), get_targets(s)["q4"]) for s in tr]
    items = [(g, p) for g, p in items if p is not None]
    if not items:
        print("[calibrate] no Q4 training answers found -> keeping default tool parameters")
        P = ToolParams()
    else:
        cc = cfg.get("calibration", {})
        P, rep = Calibrator(items, seed=cc.get("seed", 0), max_items=cc.get("max_items", 3000)).fit()
        print("[calibrate] report:", json.dumps(rep))
    out = wdir(cfg, ds)
    with open(os.path.join(out, "tools.json"), "w") as f:
        json.dump(P.to_dict(), f, indent=1)
    tmpl = Q4Templates().fit([s.qa["q4"].answer for s in tr if "q4" in s.qa and not s.qa["q4"].options])
    with open(os.path.join(out, "q4_templates.json"), "w") as f:
        json.dump(tmpl.to_dict(), f, indent=1)
    # learned per-field heads on multi-scale tool features
    if cfg.get("calibration", {}).get("learned_heads", True) and items:
        Xtr, Ytr = [], []
        for s in tr:
            t = get_targets(s)
            if t["q4_fields"] is None:
                continue
            Xtr.append(map_features(np.array(decode_cached(s.image, ds)), P))
            Ytr.append(t["q4_fields"])
        lq = LearnedQ4(seed=cfg.get("seed", 0)).fit(np.array(Xtr), Ytr)
        lq.save(os.path.join(out, "q4_learned.pkl"))
    # agreement of the calibrated rules on VAL (honest estimate)
    if va:
        acc = defaultdict(list)
        for s in va:
            t = get_targets(s)
            if t["q4_fields"] is None:
                continue
            f = rendered_fields(compute_facts(np.array(decode_cached(s.image, ds)), P), tmpl)
            for k in Q4_FIELDS:
                if t["q4_fields"].get(k) is not None:
                    acc[k].append(str(f[k]) == str(t["q4_fields"][k]))
        print("[calibrate] VAL rule agreement per field:", {k: round(float(np.mean(v)), 4) for k, v in acc.items()})


def load_tools(cfg, ds="wm38"):
    p = os.path.join(wdir(cfg, ds), "tools.json")
    if os.path.exists(p):
        with open(p) as f:
            return ToolParams.from_dict(json.load(f))
    return ToolParams()


# ------------------------------------------------------------------------------------------- perception

def _items(cfg, ds, splits):
    from .perception.dataset import build_items
    samples = [s for s in get_samples(cfg, ds) if s.split in splits]
    return build_items(samples, ds, cfg["perception"].get("pseudo_masks", True)), samples


def stage_train(cfg, ds, folds=0):
    from .perception.train import build_loc_vocab, train_one
    pc = cfg["perception"]
    items_tr, _ = _items(cfg, ds, {"train"})
    items_va, _ = _items(cfg, ds, {"val"})
    vocab = build_loc_vocab(items_tr) if (ds == "wm38" and pc.get("loc_head", True)) else None
    out = os.path.join(wdir(cfg, ds), cfg.get("perception_tag", "perception"))
    ck, score = train_one(items_tr, items_va, cfg, out, ds, vocab)
    print(f"[train:{ds}] best val score {score:.4f} -> {ck}")
    if folds and folds > 1:
        oof = {}
        groups = defaultdict(list)
        for i, it in enumerate(items_tr):
            groups[hashlib.sha1(it["grid"].tobytes()).hexdigest()].append(i)
        keys = sorted(groups)
        rng = np.random.default_rng(pc.get("seed", 0))
        rng.shuffle(keys)
        fold_of = {k: j % folds for j, k in enumerate(keys)}
        from .perception.train import load_checkpoint
        for f in range(folds):
            tr_idx = [i for k in keys if fold_of[k] != f for i in groups[k]]
            te_idx = [i for k in keys if fold_of[k] == f for i in groups[k]]
            c2 = copy.deepcopy(cfg)
            c2["perception"]["epochs"] = pc.get("oof_epochs", max(pc.get("epochs", 60) // 2, 1))
            ckf, _ = train_one([items_tr[i] for i in tr_idx], items_va, c2, os.path.join(out, f"fold{f}"), ds, vocab,
                               verbose=False)
            model, vocab_f, _ = load_checkpoint(ckf)
            preds = _predict(model, [items_tr[i]["grid"] for i in te_idx], ds, vocab_f, cfg)
            for i, p in zip(te_idx, preds):
                oof[items_tr[i]["uid"]] = p
            print(f"[train:{ds}] OOF fold {f + 1}/{folds} done ({len(te_idx)} maps)")
        _dump(oof, os.path.join(wdir(cfg, ds), "oof.pkl"))


def _predict(model, grids, ds, vocab, cfg, tta=None):
    from .perception.infer import compact, predict_grids
    pc = cfg["perception"]
    tta = pc.get("tta", True) if tta is None else tta
    size = pc.get("size_wm811", 64) if ds == "wm811" else None
    raw = predict_grids(model, grids, ds, vocab, tta=tta, size=size, batch_size=pc.get("infer_batch", 128))
    return [compact(r, g) for r, g in zip(raw, grids)]


def stage_infer(cfg, ds, splits=("val", "heldout", "test"), tta=None):
    from .perception.train import load_checkpoint
    ck = os.path.join(wdir(cfg, ds), cfg.get("perception_tag", "perception"), "best.pt")
    model, vocab, _ = load_checkpoint(ck)
    for sp in splits:
        samples = [s for s in get_samples(cfg, ds) if s.split == sp]
        if not samples:
            continue
        grids = [np.array(decode_cached(s.image, ds)) for s in samples]
        preds = _predict(model, grids, ds, vocab, cfg, tta)
        _dump({s.uid: p for s, p in zip(samples, preds)}, os.path.join(wdir(cfg, ds), f"preds_{sp}{'' if tta is not False else '_notta'}.pkl"))
        print(f"[infer:{ds}] {sp}: {len(samples)} maps")


def _load_preds(cfg, ds, split, tta=True):
    p = os.path.join(wdir(cfg, ds), f"preds_{split}{'' if tta else '_notta'}.pkl")
    return _load(p) if os.path.exists(p) else {}


# ------------------------------------------------------------------------------------------- reasoning

class System:
    """Everything needed to answer questions for one dataset."""

    def __init__(self, ds):
        self.ds = ds
        self.P = ToolParams()
        self.templates = Q4Templates()
        self.learned = None
        self.q4_experts = {}
        self.reasoner = None
        self.ranker = None
        self.vocab = None
        self.prior_lambda = 0.0
        self.log_prior = None

    # ---- WM811 class posterior with tunable prior re-weighting
    def class_probs(self, pred):
        p = np.asarray(pred["type_probs_raw"], dtype=np.float64)
        if self.log_prior is not None and self.prior_lambda:
            p = p * np.exp(self.prior_lambda * self.log_prior)
            p /= p.sum()
        return p

    def direction(self, pred, grid, facts):
        if self.ds == "wm811":
            p = self.class_probs(pred)
            c = WM811_CLASSES[int(np.argmax(p))]
            cent = pred.get("type_centroid", {}).get(c) if c != NORMAL else None
            if cent is not None and math.hypot(*cent) > 0.1:
                return angle_to_dir(math.degrees(math.atan2(cent[1], cent[0])))
        if facts and facts["clusters"]:
            w = facts["clusters"][0].where
            return w.split()[0] if w.endswith("side") else None
        return None

    def q4_fields(self, grid, facts, pred):
        """Per-field expert choice (rule / learned / net), chosen on validation."""
        fo = {}
        lp = None
        for f, e in self.q4_experts.items():
            if e == "learned" and self.learned is not None and f in self.learned.models:
                if lp is None:
                    lp = self.learned.predict(map_features(grid, self.P)[None])[0]
                fo[f] = lp.get(f)
            elif e == "net" and pred.get("fact_probs", {}).get(f) is not None:
                fo[f] = Q4_FIELDS[f][int(np.argmax(pred["fact_probs"][f]))]
        return fo

    def answer(self, sample, pred, grid) -> Dict[str, str]:
        facts = compute_facts(grid, self.P)
        a = {}
        if self.ds == "wm38":
            R = self.reasoner
            types = R.q2_types(pred["type_probs_raw"])
            a["q1"] = R.q1(types)
            a["q2"] = ", ".join(types) if types else getattr(R, "normal_q2", "None")
            a["q3"] = ", ".join(R.q3(types, pred, grid, self.vocab)) or "None"
            a["q4"] = self.templates.render(facts, self.q4_fields(grid, facts, pred))
            if "q5" in sample.qa:
                a["q5"] = R.q5(sample.qa["q5"], pred["type_probs_raw"], pred.get("type_mass", {}))[0] or "A"
            return a
        ev = {"class_probs": self.class_probs(pred), "facts": facts, "direction": self.direction(pred, grid, facts)}
        for qid, qa in sample.qa.items():
            if qa.options:
                a[qid] = self.ranker.rank(qid, qa.options, ev)[0]
        a["_pred_class"] = WM811_CLASSES[int(np.argmax(ev["class_probs"]))]
        return a

    def card(self, sample, pred, grid):
        facts = compute_facts(grid, self.P)
        per = {"type_probs": {t: float(v) for t, v in zip(TYPES, pred["type_probs_raw"][:len(TYPES)])},
               "type_area": pred.get("type_area", {})}
        if self.ds == "wm811":
            per["type_probs"] = {c: float(v) for c, v in zip(WM811_CLASSES, self.class_probs(pred))}
        tw = {}
        for t, c in (pred.get("type_centroid") or {}).items():
            if c is not None and per["type_probs"].get(t, 0) > 0.3:
                tw[t] = "centered" if math.hypot(*c) < 0.12 else angle_to_dir(math.degrees(math.atan2(c[1], c[0])))
        per["type_where"] = tw
        return evidence_card(facts, per)


def stage_reason(cfg, ds):
    from .reason.mc import OptionRanker
    from .reason.wm38 import WM38Reasoner
    from .perception.dataset import build_items
    from .perception.train import load_checkpoint
    out = wdir(cfg, ds)
    S = System(ds)
    samples = get_samples(cfg, ds)
    tr = [s for s in samples if s.split == "train"]
    va = [s for s in samples if s.split == "val"]
    preds_va = _load_preds(cfg, ds, "val")
    oof = _load(os.path.join(out, "oof.pkl")) if os.path.exists(os.path.join(out, "oof.pkl")) else None
    ck = os.path.join(out, cfg.get("perception_tag", "perception"), "best.pt")
    if os.path.exists(ck):
        _, S.vocab, _ = load_checkpoint(ck)
    report = {}
    S.P = load_tools(cfg, ds)
    if ds == "wm38":
        tp = os.path.join(out, "q4_templates.json")
        if os.path.exists(tp):
            with open(tp) as f:
                S.templates = Q4Templates.from_dict(json.load(f))
        lp = os.path.join(out, "q4_learned.pkl")
        S.learned = LearnedQ4.load(lp) if os.path.exists(lp) else None
        items_tr = build_items(tr, ds, use_pseudo_masks=False)
        summ_tr = [oof.get(it["uid"]) for it in items_tr] if oof else None
        R = WM38Reasoner().fit(items_tr, summ_tr)
        report["dominance_train_pair_acc"] = getattr(R.dom, "train_acc", None)
        items_va = [it for it in build_items(va, ds, use_pseudo_masks=False) if it["uid"] in preds_va]
        pv = [preds_va[it["uid"]] for it in items_va]
        if items_va:
            report["reasoner"] = R.tune(items_va, pv, S.vocab, {"set_f1": set_f1})
            # Q5 weights on val
            best = (-1, R.q5_w)
            va_by = {s.uid: s for s in va}
            for wc in (1.0, 2.0, 4.0, 8.0):
                for wd in (0.5, 1.0, 2.0):
                    R.q5_w = {"set": 1.0, "dom": wd, "cause": wc}
                    acc = []
                    for it, p in zip(items_va, pv):
                        s = va_by[it["uid"]]
                        if "q5" in s.qa and s.qa["q5"].answer:
                            acc.append(R.q5(s.qa["q5"], p["type_probs_raw"], p.get("type_mass", {}))[0] == s.qa["q5"].answer)
                    if acc and np.mean(acc) > best[0]:
                        best = (float(np.mean(acc)), dict(R.q5_w))
            R.q5_w = best[1]
            report["q5_val_acc"] = best[0]
            # Q4 expert selection on val
            experts = {"rule": [], "learned": [], "net": []}
            tg = []
            for it, p in zip(items_va, pv):
                t = it["targets"]["q4_fields"]
                if t is None:
                    continue
                g = it["grid"]
                facts = compute_facts(g, S.P)
                experts["rule"].append(rendered_fields(facts, S.templates))
                experts["learned"].append(S.learned.predict(map_features(g, S.P)[None])[0] if S.learned else {})
                experts["net"].append({f: Q4_FIELDS[f][int(np.argmax(v))] for f, v in p.get("fact_probs", {}).items()})
                tg.append(t)
            if tg:
                choice, table = select_experts(experts, tg, list(Q4_FIELDS))
                S.q4_experts = {f: e for f, e in choice.items() if e != "rule"}
                report["q4_expert_val_acc"] = table
                report["q4_expert_choice"] = choice
        S.reasoner = R
    else:
        cls_tr = [wm811_class(s) for s in tr]
        S.ranker = OptionRanker().fit_tables(tr, cls_tr)
        prior = np.bincount([c for c in cls_tr if c is not None], minlength=len(WM811_CLASSES)) + 1.0
        S.log_prior = np.log(prior / prior.sum())
        if oof:
            groups = defaultdict(list)
            for s, c in zip(tr, cls_tr):
                p = oof.get(s.uid)
                if p is None:
                    continue
                g = np.array(decode_cached(s.image, ds))
                ev = {"class_probs": S.class_probs(p), "facts": compute_facts(g, S.P), "direction": S.direction(p, g, None)}
                for qid, qa in s.qa.items():
                    if qa.options and qa.answer in qa.options:
                        _, _, F = S.ranker.rank(qid, qa.options, ev, loo_class=c, answer=qa.answer)
                        groups[qid].append((F, sorted(qa.options).index(qa.answer)))
            S.ranker.fit_weights(groups)
            report["ranker_fit"] = {q: len(v) for q, v in groups.items()}
        # prior re-weighting strength chosen on val (reported with per-class recall)
        if va and preds_va:
            res = {}
            for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
                S.prior_lambda = lam
                ans = {s.uid: S.answer(s, preds_va[s.uid], np.array(decode_cached(s.image, ds))) for s in va if s.uid in preds_va}
                ev = evaluate([s for s in va if s.uid in ans], ans)[ds]
                res[lam] = {"all_q_acc": ev["all_q_acc"]["mean"] if ev.get("all_q_acc") else 0,
                            "macro_recall": ev.get("classification", {}).get("macro_recall")}
            S.prior_lambda = max(res, key=lambda l: res[l]["all_q_acc"])
            report["prior_lambda_val"] = res
            report["prior_lambda"] = S.prior_lambda
    _dump(S, os.path.join(out, "system.pkl"))
    with open(os.path.join(out, "reason_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"[reason:{ds}]", json.dumps(report, default=str)[:2000])
    return S


def load_system(cfg, ds) -> System:
    return _load(os.path.join(wdir(cfg, ds), "system.pkl"))


# ------------------------------------------------------------------------------------------- evaluate / submit

def answer_split(cfg, ds, split, tta=True, system=None):
    S = system or load_system(cfg, ds)
    preds = _load_preds(cfg, ds, split, tta)
    samples = [s for s in get_samples(cfg, ds) if s.split == split and s.uid in preds]
    answers = {s.uid: S.answer(s, preds[s.uid], np.array(decode_cached(s.image, ds))) for s in samples}
    return samples, answers


def stage_evaluate(cfg, ds, splits=("val", "heldout"), tta=True, tag=""):
    reports = {}
    for sp in splits:
        samples, answers = answer_split(cfg, ds, sp, tta)
        if not samples:
            continue
        rep = evaluate(samples, answers).get(ds, {})
        reports[sp] = rep
        with open(os.path.join(wdir(cfg, ds), f"report_{sp}{tag}.json"), "w") as f:
            json.dump(rep, f, indent=1)
        print(f"[eval:{ds}:{sp}{tag}]", json.dumps({k: v for k, v in rep.items() if not isinstance(v, dict) or "mean" in v}))
    return reports


def stage_submit(cfg, ds):
    samples, answers = answer_split(cfg, ds, "test")
    if not samples:
        print(f"[submit:{ds}] no test predictions found (run stage infer with split test)")
        return
    sub = cfg.get("submission", {})
    qkey = sub.get("question_key_format", "Q{n}")
    out_json = {}
    rows = []
    for s in samples:
        key = s.meta.get("source_id") or os.path.basename(s.image)
        entry = {}
        for qid, ans in answers[s.uid].items():
            if qid.startswith("_"):
                continue
            k = qkey.format(n=qid[1:])
            entry[k] = ans
            rows.append({"image": os.path.basename(s.image), "id": key, "question_id": k, "answer": ans})
        out_json[str(key)] = entry
    d = wdir(cfg, ds)
    with open(os.path.join(d, f"submission_{ds}.json"), "w") as f:
        json.dump(out_json, f, indent=1)
    with open(os.path.join(d, f"submission_{ds}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image", "id", "question_id", "answer"])
        w.writeheader()
        w.writerows(rows)
    print(f"[submit:{ds}] wrote {len(samples)} maps -> {d}")
