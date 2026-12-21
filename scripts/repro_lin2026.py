"""Reproduction of Lin, Hwang & Lai, "A Multimodal Vision-Language Framework for Yield-Oriented and Explainable
Wafer Defect Reasoning" (ASMC 2026) on the CS6550 WaferMapVQA task, for a fair comparison with SetProgramNet.

Paper recipe kept: Qwen2.5-VL-3B-Instruct; each question is an independent multiple-choice instance; the model
outputs one option letter; LoRA post-training, SFT first, then GRPO with R = R_fmt + R_acc + R_dom
(R_fmt = 0.2 * valid letter, R_acc = w(Q) * correct, R_dom = -0.5 * [no defect] * [question > Q1] * wrong);
GRPO runs on a nested subset of the SFT pool; the answer is the argmax letter.

Arms
  real : the 500 labelled competition wafers only (2,500 QA)
  gen  : the 500 labelled wafers + 8,000 wafers from OUR inverse generator (training sources only) = same data
         SetProgramNet learns from, so the comparison isolates the model.
Evaluation: simulated set A (4,096 wafers, seed 777) from the 'simval' sources of split.npz, which neither arm saw.
The fair SetProgramNet counterpart is the ablation network nt_s51 (docs/ABLATIONS.md §5), which also never saw them;
the final networks were trained on all of WM-811K. Also writes a Kaggle submission file for the real test set.
Score = (mean balanced accuracy of Q1-Q4 + 0.1 * balanced accuracy of Q5) / 1.1, as in the competition.

usage (from the repository root; outputs go to ~/paperrepro):
  python scripts/repro_lin2026.py data
  python scripts/repro_lin2026.py train --arm gen --gpu 0
  python scripts/repro_lin2026.py eval  --arm gen --gpu 0 [--stage sft|grpo]
"""
import argparse, csv, json, math, os, random, sys, time

sys.path.insert(0, ".")
import numpy as np

OUT = os.path.expanduser("~/paperrepro")
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
LET = "ABCD"
NONE_Q2 = "None of these three patterns"
NONE_Q5 = "None of these apply: this wafer has no defect pattern"
COL = np.array([[0, 0, 0], [128, 128, 128], [200, 0, 0]], np.uint8)


def render(grid):
    return np.kron(COL[grid.astype(np.int64)], np.ones((8, 8, 1), np.uint8))  # 40x40 -> 320x320, exact test style


# ------------------------------------------------------------------------------------------------ data
def make_data():
    import yaml
    from prism.comp2 import engine as E
    from prism.comp2.gen import Pool, Generator
    from prism.constants import TYPES
    from prism.comp.data import load_split

    rows = list(csv.DictReader(open("data/train.csv", encoding="utf-8")))
    qtext = {r["qtype"]: r["question"] for r in rows}
    sheet = {}
    for r in csv.DictReader(open("data/cause_reference_sheet.csv", encoding="utf-8")):
        sheet.setdefault(r["pattern"], []).append(r["possible_cause"])
    causes = sorted({c for v in sheet.values() for c in v})
    opt = {"Q1": ["0", "1", "2", "3"], "Q3": ["0", "1", "2 or more"],
           "Q4": [r for r in rows if r["qtype"] == "Q4"][0]}
    opt["Q4"] = [opt["Q4"][L] for L in LET]

    def qa(grid_id, count, edge, share, q2, largest, r):
        o2 = [TYPES[s] for s in q2[0]] + [NONE_Q2]   # make_q2: index 3 = none; the competition shuffles positions
        a2 = o2[int(q2[1])]
        r.shuffle(o2)
        out = [dict(g=grid_id, q="Q1", o=opt["Q1"], a=int(count)),
               dict(g=grid_id, q="Q2", o=o2, a=o2.index(a2)),
               dict(g=grid_id, q="Q3", o=opt["Q3"], a=int(edge)),
               dict(g=grid_id, q="Q4", o=opt["Q4"], a=int(share))]
        if largest >= 8:
            o = list(r.choice(causes, 3, replace=False)) + [NONE_Q5]
            ans = NONE_Q5
        else:
            T = TYPES[largest]
            yes = list(r.choice(sheet[T], 2, replace=False))
            ans = r.choice([c for c in causes if c not in sheet[T]])
            o = yes + [ans, NONE_Q5]
        r.shuffle(o)
        out.append(dict(g=grid_id, q="Q5", o=[str(x) for x in o], a=o.index(ans)))
        for d in out:
            d["n"] = int(count)
        return out

    cfg = {**yaml.safe_load(open("configs/comp2_5090.yaml")), "split": "runs/comp2/split.npz"}
    grids, items = {}, {}
    # labelled competition wafers
    real = load_split("data", "train")
    items["real"] = []
    for w in real:
        grids[w.image_id] = w.grid
        for qt, Q in w.qs.items():
            o = [Q.options[L] for L in LET if L in Q.options]
            n = {"A": 0, "B": 1, "C": 2, "D": 3}[w.qs["Q1"].answer]
            items["real"].append(dict(g=w.image_id, q=qt, o=o, a=LET.index(Q.answer), n=n))
    # generated wafers from training sources (same generator SetProgramNet trains on)
    r = np.random.default_rng(123)
    pool = Pool(cfg["wm811k"], cfg["split"], "train", cfg.get("bg_stats"), 20000, 123)
    gen = Generator(pool, cfg.get("count_probs", (0.08, 0.22, 0.22, 0.48)), seed=123)
    items["gen"] = []
    k = 0
    for _ in range(8):
        b = gen.batch(1000)
        for i in range(1000):
            gid = f"gen{k:05d}"; k += 1
            grids[gid] = b["grid"][i].numpy().astype(np.int8)
            items["gen"] += qa(gid, b["count"][i], b["edge"][i], b["share_bin"][i],
                               E.make_q2(b["present"][i].numpy() > 0.5, r), int(b["largest"][i]), r)
    # set A: identical wafers / Q2 to SetProgramNet's report (scripts by_count.py)
    sv = E.SimVal(cfg, 4096, 777, "simval")
    items["setA"] = []
    for i in range(len(sv.grids)):
        gid = f"setA{i:05d}"
        grids[gid] = sv.grids[i].astype(np.int8)
        items["setA"] += qa(gid, sv.y["count"][i], sv.y["edge"][i], sv.y["share"][i], sv.q2[i], int(sv.largest[i]), r)
    # test
    items["test"] = []
    for w in load_split("data", "test"):
        grids[w.image_id] = w.grid
        for qt, Q in w.qs.items():
            items["test"].append(dict(g=w.image_id, q=qt, o=[Q.options[L] for L in LET if L in Q.options],
                                      a=-1, n=-1, row=Q.row_id))
    np.savez_compressed(f"{OUT}/grids.npz", **grids)
    json.dump({"qtext": qtext, "items": items}, open(f"{OUT}/items.json", "w"))
    print({k: len(v) for k, v in items.items()}, "grids", len(grids))


# ------------------------------------------------------------------------------------------------ model
def load_model(gpu, adapter=None, trainable=False):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from peft import LoraConfig, PeftModel, get_peft_model
    proc = AutoProcessor.from_pretrained(MODEL, min_pixels=320 * 320, max_pixels=336 * 336)
    proc.tokenizer.padding_side = "left"
    m = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                           device_map={"": f"cuda:{gpu}"}, attn_implementation="sdpa")
    if adapter:
        m = PeftModel.from_pretrained(m, adapter, is_trainable=trainable)
    elif trainable:
        tgt = r"model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
        m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=tgt))
    if trainable:  # non-reentrant gradient checkpointing, as in the paper's GRPO stage
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
    return m, proc


class Data:
    def __init__(self):
        d = json.load(open(f"{OUT}/items.json"))
        self.qtext, self.items = d["qtext"], d["items"]
        self.grids = dict(np.load(f"{OUT}/grids.npz"))

    def prompt(self, it):
        lines = [self.qtext[it["q"]]] + [f"{LET[j]}. {o}" for j, o in enumerate(it["o"])]
        lines.append("Answer with the option letter only.")
        return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "\n".join(lines)}]}]


def batch_inputs(proc, data, its, answers=False, dev="cuda"):
    from PIL import Image
    texts = []
    for it in its:
        msg = data.prompt(it)
        if answers:
            msg = msg + [{"role": "assistant", "content": [{"type": "text", "text": LET[it["a"]]}]}]
        texts.append(proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=not answers))
    ims = [Image.fromarray(render(data.grids[it["g"]])) for it in its]
    return proc(text=texts, images=ims, return_tensors="pt", padding=True).to(dev)


def letter_ids(proc):
    ids = [proc.tokenizer.convert_tokens_to_ids(L) for L in LET]
    assert all(isinstance(i, int) and i >= 0 for i in ids), ids
    return ids


# ------------------------------------------------------------------------------------------------ train
def train(arm, gpu, sft_epochs, grpo_n):
    import torch
    torch.manual_seed(0); random.seed(0)
    data = Data()
    pool = data.items["real"] + (data.items["gen"] if arm == "gen" else [])
    run = f"{OUT}/{arm}"; os.makedirs(run, exist_ok=True)
    log = open(f"{run}/train.log", "a")

    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

    dev = f"cuda:{gpu}"
    # ---- stage 1: SFT (cross-entropy on the answer letter and end-of-turn token)
    if not os.path.exists(f"{run}/sft/adapter_config.json"):
        m, proc = load_model(gpu, trainable=True)
        proc.tokenizer.padding_side = "right"
        m.print_trainable_parameters()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
        bs = 16
        steps = sft_epochs * math.ceil(len(pool) / bs)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * max(0.0, 1 - s / steps))
        m.train(); t0 = time.time(); st = 0
        for ep in range(sft_epochs):
            order = list(range(len(pool))); random.shuffle(order)
            for b0 in range(0, len(order), bs):
                its = [pool[i] for i in order[b0:b0 + bs]]
                x = batch_inputs(proc, data, its, answers=True, dev=dev)
                lab = torch.full_like(x["input_ids"], -100)
                L = x["attention_mask"].sum(1)  # right padding: ..., letter, <|im_end|>, \n
                for i in range(len(its)):
                    lab[i, L[i] - 3:L[i] - 1] = x["input_ids"][i, L[i] - 3:L[i] - 1]
                if st == 0:
                    P("sft target check:", proc.tokenizer.decode(x["input_ids"][0, L[0] - 3:L[0] - 1]), LET[its[0]["a"]])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(**x, labels=lab).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad(set_to_none=True); st += 1
                if st % 50 == 0:
                    P(f"sft step {st}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s")
        m.save_pretrained(f"{run}/sft")
        del m, opt; torch.cuda.empty_cache()
    # ---- stage 2: GRPO on a nested subset of the SFT pool
    if not os.path.exists(f"{run}/grpo/adapter_config.json"):
        m, proc = load_model(gpu, adapter=f"{run}/sft", trainable=True)
        m.load_adapter(f"{run}/sft", adapter_name="ref")
        m.set_adapter("default")
        for n, p in m.named_parameters():
            p.requires_grad = ".default." in n and "lora_" in n
        ids = torch.tensor(letter_ids(proc), device=dev)
        r = random.Random(1)
        sub = r.sample(pool, min(grpo_n, len(pool)))
        G, bs, beta, lr = 8, 32, 0.04, 1e-5
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
        t0 = time.time(); st = 0; nst = math.ceil(len(sub) / bs)
        for b0 in range(0, len(sub), bs):
            its = sub[b0:b0 + bs]
            x = batch_inputs(proc, data, its, dev=dev)
            with torch.no_grad():
                m.set_adapter("ref")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lref = torch.log_softmax(m(**x).logits[:, -1].float(), -1)
                m.set_adapter("default")
                for n, p in m.named_parameters():
                    p.requires_grad = ".default." in n and "lora_" in n
            m.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp = torch.log_softmax(m(**x).logits[:, -1].float(), -1)          # one-token completion
            tok = torch.multinomial(lp.detach().exp(), G, replacement=True)       # G samples per prompt
            R = torch.zeros(len(its), G, device=dev)
            for i, it in enumerate(its):
                valid = ids[:len(it["o"])]
                for g in range(G):
                    t = tok[i, g]
                    ok = bool((valid == t).any())
                    correct = ok and int((valid == t).nonzero()[0]) == it["a"]
                    R[i, g] = 0.2 * ok + 1.0 * correct
                    if it["n"] == 0 and it["q"] != "Q1" and not correct:
                        R[i, g] -= 0.5
            A = (R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-4)
            lps, lrs = lp.gather(1, tok), lref.gather(1, tok)
            kl = torch.exp(lrs - lps) - (lrs - lps) - 1                           # k3 estimator, as in GRPO
            loss = (-(A * lps) + beta * kl).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); st += 1
            if st % 20 == 0:
                P(f"grpo step {st}/{nst} reward {R.mean().item():.3f} kl {kl.mean().item():.4f} {time.time() - t0:.0f}s")
        m.save_pretrained(f"{run}/grpo", selected_adapters=["default"])
    P("done")


# ------------------------------------------------------------------------------------------------ eval
def bal(p, y):
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def evaluate(arm, gpu, stage):
    import torch
    data = Data()
    adir = f"{OUT}/{arm}/{stage}" + ("/default" if stage == "grpo" and os.path.isdir(f"{OUT}/{arm}/grpo/default") else "")
    m, proc = load_model(gpu, adapter=adir)
    m.eval()
    ids = letter_ids(proc)
    res = {}
    for part in ("setA", "test", "real"):
        its = data.items[part]
        probs = []
        with torch.no_grad():
            for b0 in range(0, len(its), 64):
                x = batch_inputs(proc, data, its[b0:b0 + 64], dev=f"cuda:{gpu}")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = m(**x).logits[:, -1].float()
                probs.append(torch.softmax(lg, -1)[:, ids].cpu().numpy())
        pr = np.concatenate(probs)
        for i, it in enumerate(its):
            pr[i, len(it["o"]):] = 0
        pred = pr.argmax(1)  # paper's rule: the most likely letter
        np.save(f"{OUT}/{arm}/{stage}_{part}_probs.npy", pr)
        if part == "test":
            with open(f"{OUT}/{arm}/submission_{arm}_{stage}.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["row_id", "answer"])
                for it, p in sorted(zip(its, pred), key=lambda z: z[0]["row"]):
                    w.writerow([it["row"], LET[p]])
            continue
        q = np.array([it["q"] for it in its]); a = np.array([it["a"] for it in its]); n = np.array([it["n"] for it in its])
        ba = {Q: bal(pred[q == Q], a[q == Q]) for Q in ("Q1", "Q2", "Q3", "Q4", "Q5")}
        score = ((ba["Q1"] + ba["Q2"] + ba["Q3"] + ba["Q4"]) / 4 + 0.1 * ba["Q5"]) / 1.1
        bycount = {str(c): float((pred[n == c] == a[n == c]).mean()) for c in range(4)}
        perq_by = {str(c): {Q: float((pred[(n == c) & (q == Q)] == a[(n == c) & (q == Q)]).mean()) for Q in ba}
                   for c in range(4)}
        res[part] = dict(score=score, ba=ba, acc_by_count=bycount, acc_by_count_per_q=perq_by,
                         valid_letter=float((pr.sum(1) > 0.5).mean()))
        print(arm, stage, part, json.dumps(res[part]), flush=True)
    json.dump(res, open(f"{OUT}/{arm}/eval_{stage}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--arm", default="gen"); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--stage", default="grpo"); ap.add_argument("--sft_epochs", type=int, default=0)
    ap.add_argument("--grpo_n", type=int, default=8648)
    a = ap.parse_args()
    if a.cmd == "data":
        make_data()
    elif a.cmd == "train":
        train(a.arm, a.gpu, a.sft_epochs or (1 if a.arm == "gen" else 3), a.grpo_n)
    else:
        evaluate(a.arm, a.gpu, a.stage)
