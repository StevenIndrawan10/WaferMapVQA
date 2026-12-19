"""SFT and GRPO for the reasoning VLM (Qwen3-VL-4B + LoRA), plus inference and routing.

GRPO is implemented directly (no TRL dependency): for each prompt we sample G answers, score them
with verifiable rewards (rewards.py), normalise rewards inside the group, and take a policy-gradient
step with a k3 KL penalty to the frozen base model (adapter disabled = reference policy).
"""
import json
import math
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch

from .model import encode_batch, generate, load_vlm
from .rewards import correctness, reward

MAX_NEW = {"q1": 4, "q2": 32, "q3": 48, "q4": 220, "q5": 4}


def _max_new(rec):
    return 4 if rec.get("options") else MAX_NEW.get(rec["qid"], 48)


def sft(records, vc, out_dir, with_card=True, val_records=None):
    torch.manual_seed(vc.get("seed", 0))
    model, proc = load_vlm(vc, train=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=vc.get("sft_lr", 1e-4), weight_decay=0.0)
    bs, acc = vc.get("sft_batch", 2), vc.get("grad_accum", 8)
    epochs = vc.get("sft_epochs", 1)
    steps = math.ceil(len(records) * epochs / (bs * acc))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * s / max(steps, 1))))
    device = next(model.parameters()).device
    model.train()
    step, t0 = 0, time.time()
    for ep in range(epochs):
        random.shuffle(records)
        for i in range(0, len(records), bs):
            enc = encode_batch(proc, records[i:i + bs], with_card, with_answer=True, device=device)
            loss = model(**enc).loss / acc
            loss.backward()
            if (i // bs + 1) % acc == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    print(f"[sft] ep {ep} step {step}/{steps} loss {loss.item() * acc:.4f} ({time.time() - t0:.0f}s)")
                if vc.get("save_every") and step % vc["save_every"] == 0:
                    model.save_pretrained(out_dir)
    model.save_pretrained(out_dir)
    proc.save_pretrained(out_dir)
    return out_dir


def _seq_logprobs(model, enc, gen_ids, pad_id):
    """Sum of log-probs of generated tokens (per sequence) and token mask."""
    ids = torch.cat([enc["input_ids"], gen_ids], 1)
    att = torch.cat([enc["attention_mask"], (gen_ids != pad_id).long()], 1)
    kw = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
    logits = model(input_ids=ids, attention_mask=att, **kw).logits
    L = gen_ids.shape[1]
    lg = logits[:, -L - 1:-1].float().log_softmax(-1)
    lp = lg.gather(-1, gen_ids[..., None]).squeeze(-1)
    mask = (gen_ids != pad_id).float()
    return lp, mask


def grpo(records, vc, out_dir, adapter, with_card=True):
    torch.manual_seed(vc.get("seed", 0))
    model, proc = load_vlm(vc, train=True, adapter=adapter)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=vc.get("grpo_lr", 1e-5))
    G = vc.get("grpo_group", 4)
    beta = vc.get("grpo_beta", 0.04)
    steps = vc.get("grpo_steps", 500)
    bs = vc.get("grpo_prompts_per_step", 2)
    pad = proc.tokenizer.pad_token_id
    log = []
    # curriculum: hard questions first get more weight -> sample uniformly over (dataset, qid)
    by_q = defaultdict(list)
    for r in records:
        by_q[(r["dataset"], r["qid"])].append(r)
    keys = list(by_q)
    for step in range(steps):
        batch = [random.choice(by_q[random.choice(keys)]) for _ in range(bs)]
        losses = []
        opt.zero_grad(set_to_none=True)
        for rec in batch:
            model.eval()  # sampling must run in eval mode (KV cache is disabled under train + checkpointing)
            with torch.no_grad():
                texts, enc, gen = generate(model, proc, [rec], with_card, max_new_tokens=_max_new(rec),
                                           do_sample=True, temperature=vc.get("grpo_temperature", 1.0),
                                           num_return_sequences=G)
            R = torch.tensor([reward(rec, t) for t in texts], dtype=torch.float32, device=gen.device)
            adv = R - R.mean()
            if vc.get("grpo_std_norm", False):
                adv = adv / (R.std() + 1e-4)
            if adv.abs().sum() < 1e-6:
                continue  # all samples equal -> no learning signal
            enc_g = {k: (v.repeat_interleave(G, 0) if torch.is_tensor(v) and v.shape[0] == 1 else v)
                     for k, v in enc.items()}
            if "pixel_values" in enc:  # images are flattened patches: repeat whole tensor
                enc_g["pixel_values"] = enc["pixel_values"].repeat(G, 1)
                enc_g["image_grid_thw"] = enc["image_grid_thw"].repeat(G, 1)
            model.train()
            lp, mask = _seq_logprobs(model, enc_g, gen, pad)
            with torch.no_grad(), model.disable_adapter():
                ref_lp, _ = _seq_logprobs(model, enc_g, gen, pad)
            ratio = torch.exp(lp - lp.detach())
            pg = -(ratio * adv[:, None]) * mask
            kl = (torch.exp(ref_lp - lp) - (ref_lp - lp) - 1) * mask
            loss = ((pg + beta * kl).sum(1) / mask.sum(1).clamp(min=1)).mean() / len(batch)
            loss.backward()
            losses.append(float(loss) * len(batch))
            log.append({"step": step, "qid": rec["qid"], "reward_mean": float(R.mean()), "reward_max": float(R.max())})
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 10 == 0:
            recent = log[-40:]
            print(f"[grpo] step {step}/{steps} loss {np.mean(losses) if losses else 0:.4f} "
                  f"reward {np.mean([l['reward_mean'] for l in recent]) if recent else 0:.3f}")
        if vc.get("save_every") and step and step % vc["save_every"] == 0:
            model.save_pretrained(out_dir)
    model.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "grpo_log.json"), "w") as f:
        json.dump(log, f)
    return out_dir


@torch.no_grad()
def predict(records, vc, adapter=None, with_card=True, bs=8):
    model, proc = load_vlm(vc, train=False, adapter=adapter)
    model.eval()
    out = []
    for i in range(0, len(records), bs):
        chunk = records[i:i + bs]
        mx = max(_max_new(r) for r in chunk)
        texts, _, _ = generate(model, proc, chunk, with_card, max_new_tokens=mx)
        out += [t.strip() for t in texts]
    return out


def vote_views(records, texts):
    """Answer-equivariant vote: map every view's answer back to the original frame and vote."""
    from ..geometry import inverse, map_text
    from ..data.answers import parse_list, parse_type_list
    groups = defaultdict(list)
    for r, t in zip(records, texts):
        v = tuple(r.get("view", (0, 0)))
        if not r.get("options"):
            t = map_text(t, inverse(v))
        groups[(r["uid"], r["qid"])].append((r, t))
    final = {}
    for key, lst in groups.items():
        r0 = lst[0][0]
        if r0.get("options"):
            # options were rewritten per view, but letters keep their meaning
            cnt = defaultdict(int)
            for _, t in lst:
                cnt[t.strip()[:1].upper()] += 1
            final[key] = max(cnt, key=cnt.get)
        elif r0["qid"] in ("q2", "q3"):
            cnt = defaultdict(int)
            for _, t in lst:
                items = parse_type_list(t) if r0["qid"] == "q2" else parse_list(t)
                for x in items:
                    cnt[x] += 1
            keep = [x for x, c in cnt.items() if c > len(lst) / 2]
            final[key] = ", ".join(keep) if keep else "None"
        else:
            cnt = defaultdict(int)
            for _, t in lst:
                cnt[t.strip()] += 1
            final[key] = max(cnt, key=cnt.get)
    return final


def route(pipeline_answers, vlm_answers, samples, val=True):
    """Pick, per (dataset, qid), the source with the higher validation score."""
    score = defaultdict(lambda: defaultdict(list))
    for s in samples:
        for qid, qa in s.qa.items():
            pa, va = pipeline_answers.get(s.uid, {}).get(qid), vlm_answers.get((s.uid, qid))
            if qa.answer is None or pa is None or va is None:
                continue  # compare both sources on exactly the same questions
            for name, ans in (("pipeline", pa), ("vlm", va)):
                score[(s.dataset, qid)][name].append(correctness(s.dataset, qid, ans, qa.answer, qa.options or None))
    table = {f"{d}:{q}": {k: float(np.mean(v)) for k, v in d2.items()} for (d, q), d2 in score.items()}
    choice = {k: max(v, key=v.get) for k, v in table.items()}
    return choice, table
