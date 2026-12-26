"""Compare every number of the report with the stored results in runs/ (no GPU, no data, about 20 seconds).

python scripts/check_report.py [--markdown docs/PAPER_NUMBERS.md]
Numbers must agree to the last printed digit; bootstrap interval ends may differ by one in the last digit.
The stored results themselves are made by the scripts listed in docs/PAPER_RESULTS.md.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys

import _bootstrap  # noqa: F401
import numpy as np

from prism.comp2.gen import SETS

QS = ("Q1", "Q2", "Q3", "Q4", "Q5")
PRED = "runs/predictions/set_a/"
ROWS = []


def load(path):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def check(where, what, reported, value, digits, source):
    unit = 10 ** -digits
    ok = abs(value - reported) <= (unit if "interval" in what else 0.5 * unit) + 1e-9
    ROWS.append((where, what, f"{reported:.{digits}f}", f"{value:.{digits + 2 if digits else 0}f}", ok, source))


def score(ba):
    return (sum(ba[q] for q in QS[:4]) / 4 + 0.1 * ba["Q5"]) / 1.1


def per_question(name, W):
    """Balanced accuracy of the five questions for every row of bootstrap weights W."""
    z = np.load(PRED + name + ".npz")
    t = z if name.startswith("vlm") else np.load(PRED + "truth.npz")
    out = {}
    for q in QS:
        y = t["true_" + q] if name.startswith("vlm") else t[q]
        ok = (z[q] == y).astype(float)
        rec = [(W[:, y == c] @ ok[y == c]) / np.maximum(W[:, y == c].sum(1), 1) for c in np.unique(y)]
        out[q] = np.mean(rec, 0)
    return out


def set_a():
    n = len(np.load(PRED + "truth.npz")["Q1"])
    r = np.random.default_rng(0)
    one = np.ones((1, n))
    W = r.multinomial(n, np.ones(n) / n, 2000).astype(float)
    W500 = r.multinomial(500, np.ones(n) / n, 4000).astype(float)
    src = "runs/predictions/set_a (scripts/predict_set_a.py, vlm_baseline.py)"
    table = {"VLM, real wafers only": ("vlm_real_grpo", 0.524, 0.517, 0.531),
             "VLM, SFT": ("vlm_gen_sft", 0.641, 0.635, 0.648),
             "VLM, SFT + GRPO": ("vlm_gen_grpo", 0.649, 0.642, 0.656),
             "ViT-Tiny": ("vit_tiny", 0.800, 0.792, 0.807),
             "ResNet-18": ("resnet18", 0.843, 0.837, 0.849),
             "SetProgramNet": ("nt_s51", 0.850, 0.844, 0.856),
             "SetProgramNet + FT": ("nt_s51_ft", 0.867, 0.861, 0.873)}
    boot = {}
    for label, (name, s, lo, hi) in table.items():
        boot[name] = score(per_question(name, W))
        a, b = np.percentile(boot[name], [2.5, 97.5])
        check("Table II", label + ", score", s, score(per_question(name, one))[0], 3, src)
        check("Table II", label + ", interval low", lo, a, 3, src)
        check("Table II", label + ", interval high", hi, b, 3, src)
    for name in ("final", "fe_s141_ft"):
        boot[name] = score(per_question(name, W))
    a, b = np.percentile(boot["final"], [2.5, 97.5])
    check("Sec. V-C", "final system on set A", 0.959, score(per_question("final", one))[0], 3, src)
    check("Sec. V-C", "final system, interval low", 0.956, a, 3, src)
    check("Sec. V-C", "final system, interval high", 0.962, b, 3, src)
    for where, label, x, y, d, lo, hi in (
            ("Sec. V-B", "SetProgramNet - ResNet-18", "nt_s51", "resnet18", 0.007, 0.002, 0.012),
            ("Sec. V-B", "answer fine-tuning", "nt_s51_ft", "nt_s51", 0.017, 0.013, 0.020),
            ("Sec. V-C", "N1 + N2 - N1", "final", "fe_s141_ft", 0.002, 0.000, 0.004)):
        a, b = np.percentile(boot[x] - boot[y], [2.5, 97.5])
        diff = (score(per_question(x, one)) - score(per_question(y, one)))[0]
        check(where, label + ", difference", d, diff, 3, src)
        check(where, label + ", paired interval low", lo, a, 3, src)
        check(where, label + ", paired interval high", hi, b, 3, src)
    check("Sec. V-C", "standard deviation with 500 wafers", 0.005, score(per_question("final", W500)).std(), 3, src)
    for label, name, vals in (("VLM, SFT + GRPO", "vlm_gen_grpo", (0.707, 0.701, 0.525, 0.555, 0.920)),
                              ("ViT-Tiny", "vit_tiny", (0.828, 0.854, 0.778, 0.726, 0.831)),
                              ("ResNet-18", "resnet18", (0.869, 0.881, 0.821, 0.795, 0.860)),
                              ("SetProgramNet", "nt_s51", (0.872, 0.887, 0.830, 0.805, 0.864)),
                              ("SetProgramNet + FT", "nt_s51_ft", (0.892, 0.904, 0.841, 0.819, 0.892)),
                              ("final system", "final", (0.980, 0.985, 0.941, 0.924, 0.973))):
        ba = per_question(name, one)
        for q, v in zip(QS, vals):
            check("Sec. V-C" if name == "final" else "Table III", f"{label}, {q}", v, ba[q][0], 3, src)
    truth = np.load(PRED + "truth.npz")
    k = truth["Q1"]
    for label, name, vals in (("VLM, SFT + GRPO", "vlm_gen_grpo", {2: 0.594, 3: 0.652}),
                              ("SetProgramNet + FT", "nt_s51_ft", {0: 0.999, 1: 0.917, 2: 0.808, 3: 0.828})):
        z = np.load(PRED + name + ".npz")
        ok = np.stack([z[q] == (z["true_" + q] if name.startswith("vlm") else truth[q]) for q in QS])
        for c, v in vals.items():
            check("Figure 3", f"{label}, {c} types", v, ok[:, k == c].mean(), 3, src)


def ablations():
    src = "runs/ablation/ablation.json (scripts/ablate.py)"
    J = load("runs/ablation/ablation.json")
    A, B = "held-out sources", "training sources"
    n1, n2 = "fe_s141_ft", "fw_s161_ft"
    both = f"{n1}+{n2}"
    for label, key, a, b in (("N1, one view", n1 + "|single", 0.9565, 0.9584), ("N1, eight views", n1 + "|canon8", 0.9569, 0.9582),
                             ("N2, one view", n2 + "|single", 0.9534, 0.9540), ("N2, eight views", n2 + "|canon8", 0.9538, 0.9536),
                             ("N1 + N2, one view", both + "|single", 0.9587, 0.9615),
                             ("N1 + N2, eight views", both + "|canon8", 0.9589, 0.9622)):
        check("Table IV", label + ", set A", a, J[key][A]["score"], 4, src)
        check("Table IV", label + ", set B", b, J[key][B]["score"], 4, src)
    c8 = load("runs/comp2/compare8/compare.json")["groups"]
    cmp_src = "runs/comp2/compare8 (scripts/compare_ensembles.py)"
    s = J
    f, h = s[both + "|canon8"], s["nt_s51_ft|canon8"]
    for label, a, b, d, x, y, so in (
            ("stage B (N1, A)", 0.9480, 0.9594, 0.011, s["fz_s41|single"][A]["score"], s["fe_s141|single"][A]["score"], src),
            ("exact vs varied style (N1, report)", 0.9469, 0.9559, 0.009, c8["control"]["report"]["sim"],
             c8["exact"]["report"]["sim"], cmp_src),
            ("stage C (held-out net, A)", 0.8499, 0.8666, 0.017, score(per_question("nt_s51", np.ones((1, 4096))))[0],
             h[A]["score"], src),
            ("stage C (N1, A)", 0.9594, 0.9565, -0.003, s["fe_s141|single"][A]["score"], s[n1 + "|single"][A]["score"], src),
            ("averaging N1 and N2 (B)", 0.9582, 0.9622, 0.004, s[n1 + "|canon8"][B]["score"], f[B]["score"], src),
            ("eight views (final, A)", 0.9587, 0.9589, 0.000, s[both + "|single"][A]["score"], f[A]["score"], src),
            ("decision rule (final, B)", 0.9558, 0.9622, 0.006, f[B]["score_argmax_rule"], f[B]["score"], src),
            ("decision rule (held-out net, A)", 0.8560, 0.8666, 0.011, h[A]["score_argmax_rule"], h[A]["score"], src),
            ("Q2 from sets (final, A)", 0.9587, 0.9589, 0.000, f[A]["score_independent_q2"], f[A]["score"], src)):
        check("Table V", label + ", without", a, x, 4, so)
        check("Table V", label + ", with", b, y, 4, so)
        check("Table V", label + ", change", d, y - x, 3, so)
    check("Sec. V-C", "complete defect set correct (%)", 95.3, 100 * f[A]["set_acc"], 1, src)
    e = f[A]["type_errors"]
    for t, m, fa in (("Edge-Loc", 49, 41), ("Scratch", 36, 17), ("Edge-Ring", 30, 21), ("Loc", 33, 17)):
        check("Sec. V-G", t + ", missed", m, e[t]["missed"], 0, src)
        check("Sec. V-G", t + ", false", fa, e[t]["false"], 0, src)
    miss, false = (sum(v[k] for v in e.values()) for k in ("missed", "false"))
    check("Sec. V-G", "errors, missed", 163, miss, 0, src)
    check("Sec. V-G", "errors, false", 117, false, 0, src)
    check("Sec. V-G", "errors, total", 280, miss + false, 0, src)
    check("Sec. V-G", "errors on Donut, Near-full, Random", 4,
          sum(sum(e[t][k] for k in ("missed", "false")) for t in ("Donut", "Near-full", "Random")), 0, src)
    one = s[both + "|single"][B]
    check("Sec. V-F", "final system on set B, Q1", 0.979, one["Q1"], 3, src)
    check("Sec. V-F", "final system on set B, Q2", 0.985, one["Q2"], 3, src)
    check("Sec. V-F", "gap N1 - held-out network", 0.090, s[n1 + "|canon8"][A]["score"] - h[A]["score"], 3, src)
    cv = load("runs/comp2/sp_s0/ft_cv.json")["mean"]
    check("Sec. V-D", "cross-validation, no fine-tuning", 0.862, cv["0"]["real"], 3, "runs/comp2/sp_s0/ft_cv.json")
    check("Sec. V-D", "cross-validation, 4,000 steps", 0.866, cv["4000"]["real"], 3, "runs/comp2/sp_s0/ft_cv.json")
    c10 = load("runs/comp2/compare10/compare.json")["groups"]
    check("Sec. VI", "gain of N1 + N2 on the report set", 0.003,
          c10["big_exact1"]["report"]["sim"] - c10["exact1"]["report"]["sim"], 3, "runs/comp2/compare10")
    con = load("runs/ablation/consistency.json")
    for label, key, v, d in (("final", both, 0.07, 2), ("ViT-Tiny", "vit_tiny", 2.3, 1),
                             ("held-out, before fine-tuning", "nt_s51", 1.3, 1), ("held-out, after", "nt_s51_ft", 0.9, 1)):
        check("Sec. V-D", f"contradicting answers (%), {label}", v, 100 * con[key], d,
              "runs/ablation/consistency.json (scripts/consistency.py)")


def rotation_and_external():
    src = "runs/ablation/rotation.json (scripts/rotation_test.py)"
    J = load("runs/ablation/rotation.json")
    one = [v["changed"] for m in J if m.startswith("N1") for t, v in J[m].items() if t != "identity"]
    check("Sec. V-E", "N1, one view: fewest answers changed", 24, min(one), 0, src)
    check("Sec. V-E", "N1, one view: most answers changed", 31, max(one), 0, src)
    check("Sec. VI", "N1, one view: mean answers changed", 28, np.mean(one), 0, src)
    scale = J["group_norm_drift_N1 (one value per layer)"]["scale"]
    check("Sec. VI", "drift of the normalization scale (%), lowest of the first five layers", 9, 100 * min(scale[:5]), 0, src)
    check("Sec. VI", "drift of the normalization scale (%), highest of the first five layers", 16, 100 * max(scale[:5]), 0, src)
    fin = J["final, 8 fixed views"]
    check("Sec. V-E", "final system: most answers changed", 0, max(v["changed"] for v in fin.values()), 0, src)
    check("Sec. V-E", "final system: different output files", 1, len({v["md5"] for v in fin.values()}), 0, src)
    for name, tag, vals in (("N1", "fe_s141_ft", (0.652, 0.645, 0.351, 0.622)), ("N2", "fw_s161_ft", (0.679, 0.659, 0.373, 0.661)),
                            ("Final", "fe_s141_ft+fw_s161_ft", (0.673, 0.657, 0.374, 0.655)),
                            ("Held-out network", "nt_s51_ft", (0.753, 0.663, 0.416, 0.694))):
        path = f"runs/ext/mixed_{tag}.json"
        r = load(path)["all"]
        for k, v in zip(("Q1", "Q2", "set", "largest"), vals):
            check("Table VI", f"{name}, {k}", v, r[k][0], 3, path + " (pipelines/external_test.sh)")
        check("Table VI", f"{name}, wafers", 34015, r["Q1"][1], 0, path)


def cost_and_data():
    src = "runs/comp2/<tag>/train_info.json, val_log.csv"
    for net, stages, ft_h, par, waf, hours, peak in (("N1", ("fz_s41", "fe_s141"), 1 / 6, 23.25, 44.8, 16.5, 22.3),
                                                     ("N2", ("fw_s61", "fw_s161"), 2.0, 32.10, 32.0, 19.6, 27.8)):
        info = [load(f"runs/comp2/{t}/train_info.json") for t in stages]
        sec = 0
        for t in stages:
            with open(f"runs/comp2/{t}/val_log.csv") as f:
                sec += float(list(csv.DictReader(f))[-1]["elapsed_s"])
        check("Table VII", net + ", parameters (M)", par, info[0]["params_M"], 2, src)
        check("Table VII", net + ", training wafers (M)", waf, sum(i["steps"] for i in info) * 256 / 1e6, 1, src)
        check("Table VII", net + ", training time (h), stage C as noted in docs/REPRODUCE.md", hours, sec / 3600 + ft_h, 1, src)
        check("Table VII", net + ", peak memory in training (GB)", peak, max(i["peak_train_gpu_GB"] for i in info), 1, src)
    kit = load("runs/ablation/kit_report.json")
    check("Table VII", "seconds for 1,000 test wafers", 277, kit["seconds"], 0, "runs/ablation/kit_report.json (official script)")
    check("Table VII", "memory of the whole process (MiB)", 1310, kit["peak_vram_mib"], 0, "runs/ablation/kit_report.json (official script)")
    check("Sec. V-H", "agreement with the submitted file", 1, kit["agreement"], 0, "runs/ablation/kit_report.json (official script)")
    with open("runs/comp2/split.log", encoding="utf8") as f:
        log = f.read()
    exact = int(re.search(r"exact decompositions (\d+)", log)[1])
    q3, q4 = re.search(r"Q3 ([\d.]+)\s+Q4 ([\d.]+)", log).groups()
    src = "runs/comp2/split.log (scripts/comp2_make_split.py)"
    check("Sec. III-C", "exact decompositions", 424, exact, 0, src)
    check("Sec. III-C", "Q3 rule agrees (%)", 100, 100 * float(q3), 0, src)
    check("Sec. III-C", "Q4 rule agrees (%)", 100, 100 * float(q4), 0, src)
    check("Sec. III-C", "defect sets", 44, len(SETS), 0, "prism/comp2/gen.py")
    check("Sec. V-A", "held-out wafers", 6849, len(np.load("runs/comp2/split.npz")["simval"]), 0, "runs/comp2/split.npz")
    facts, src = load("runs/ablation/data_facts.json"), "runs/ablation/data_facts.json (scripts/data_facts.py)"
    for where, what, v, key, d in (
            ("Sec. III-B", "labelled WM-811K wafers", 172950, "wm811k_labelled", 0),
            ("Sec. III-B", "normal WM-811K wafers", 147431, "wm811k_normal", 0),
            ("Sec. III-B", "WM-811K wafers with a defect", 25519, "wm811k_defect", 0),
            ("Sec. III-B", "MixedWM38 wafers", 38015, "mixed_wafers", 0),
            ("Sec. III-B", "MixedWM38 labels", 38, "mixed_labels", 0),
            ("Sec. III-A", "same letter everywhere, score", 0.27, "constant_letter_score", 2)):
        check(where, what, v, facts[key], d, src)
    for i, v in enumerate((50, 215, 215, 40)):
        check("Sec. III-A", f"answered wafers with {i} types", v, facts["answered_by_types"][i], 0, src)
    for i, v in enumerate((1, 8, 13, 12, 4)):
        check("Sec. III-B", f"MixedWM38 labels with {i} types", v, facts["mixed_labels_by_types"][i], 0, src)
    with open("reference/ensemble_d4_submission.csv", "rb") as f:
        same = hashlib.md5(f.read()).hexdigest() == fin_md5()
    check("Sec. V-H", "submitted file = output of the final system", 1, int(same), 0, "reference/, runs/ablation/rotation.json")


def fin_md5():
    return load("runs/ablation/rotation.json")["final, 8 fixed views"]["identity"]["md5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for f in (set_a, ablations, rotation_and_external, cost_and_data):
        f()
    for where, what, rep, val, ok, _ in ROWS:
        print(f"{'ok  ' if ok else 'DIFF'} {where:11s} {what:58s} report {rep:>8s}   stored {val}")
    bad = sum(not r[4] for r in ROWS)
    print(f"\n{len(ROWS) - bad} of {len(ROWS)} numbers agree with the stored results")
    if a.markdown:
        with open(a.markdown, "w", encoding="utf8", newline="\n") as f:
            f.write("# Every number of the report and its source\n\nMade by `python scripts/check_report.py --markdown "
                    "docs/PAPER_NUMBERS.md`.\n\n| place | what | report | stored result | source |\n|---|---|---|---|---|\n")
            for where, what, rep, val, ok, src in ROWS:
                f.write(f"| {where} | {what} | {rep} | {val}{'' if ok else ' (differs)'} | {src} |\n")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
