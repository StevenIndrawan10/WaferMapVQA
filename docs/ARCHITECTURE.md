# Method

The final system, `ensemble_d4`, answers every question from the test image alone:

```
test PNG ─► 40x40 die grid ─┬─► N1 = SetProgramNet fe_s141_ft (23.25 M) ─┐  each on the wafer's 8 rotations/flips,
                            └─► N2 = SetProgramNet fw_s161_ft (32.10 M) ─┘  canonical order, posteriors averaged
        ─► mean posterior P(defect set, edge count, largest type, share bin | image)
        ─► balanced-accuracy-optimal letters for Q1–Q5
```

| Part | when | what | code |
|---|---|---|---|
| 1. Inverse generator | training only | renders unlimited training wafers from public WM-811K, the way the host made the competition wafers | `prism/comp2/gen.py`, `prism/comp2/rules.py` |
| 2. SetProgramNet | training and inference | p4m group-equivariant U-Net with an exact posterior over the 44 admissible defect sets | `prism/comp2/net.py` |
| 3. Answer fine-tuning | training only | learns from the 520 answered wafers through the exact answer marginals | `prism/comp2/finetune.py` |
| 4. Canonical 8-view average | inference | makes the answers exactly invariant to rotating or flipping the image | `prism/comp2/engine.py:posterior` |
| 5. Two-network average | inference | mean of the posteriors of N1 and N2 | `prism/comp2/engine.py:posterior` |
| 6. Decision rule | inference | the letter that maximises P(y\|x)/P(y), optimal for balanced accuracy | `prism/comp2/engine.py:decide` |

At inference no test image is compared, hashed or matched against WM-811K or any other data. WM-811K is only used to
render training wafers.

## 1. Input

`prism/comp/data.py` decodes each 40×40 PNG into a die grid (0 = off wafer, 1 = pass, 2 = fail) and parses the five
questions and their options. The network input (`prism/comp2/net.py:encode`) has four channels: one-hot of the three
die states and the normalised radius `r / sqrt(area/π)` around the wafer's centre. The radius is the only coordinate
input, and it is invariant to every rotation and flip.

## 2. Inverse generator

The competition states that its wafers overlay real WM-811K defect patterns on real normal wafers. We recovered the
exact program from the 520 answered training wafers (`train.csv`, `examples.csv`):
`scripts/comp_reverse_engineer.py` decomposes them into WM-811K pieces and measures the resize, view, clipping and
visibility rules. It reads only training wafers, never a test image. Its output is `runs/comp/reverse/bg_stats.json`.

- **Resize.** Every WM-811K wafer is resized to 40×40 by centre-sampled nearest neighbour (`resize40`).
- **Background.** A normal WM-811K wafer (side ≤ 52 dies), resized, in one of the 8 D4 views.
- **Pattern.** A labelled WM-811K defect wafer of the type: keep its 8-connected failing clusters with
  ≥ max(4, 15 % of the largest cluster) dies (Near-full and Random keep all dies); resize, apply one D4 view, clip to
  the wafer, drop pieces under 8 dies.
- **Composition.** 0–3 distinct types; each keeps ≥ 15 dies, ≥ 50 % of them not shared with another pattern.
  Near-full and Random appear alone, which gives 1 + 8 + 15 + 20 = **44 admissible defect sets**.
- **Answers.** Q3 (edge zone): a pattern's largest region is judged by its centre, or by its median die radius for
  rings and very large regions, against 0.75·R. Q4: share bins at 38 / 49 / 64 %. Q5: the cause reference sheet
  applied to the largest pattern.

On the 424 answered wafers that decompose exactly, these rules reproduce Q3 and Q4 for 100 % of them.

**Training stream.** The networks never train on rendered copies of the 520 answered wafers. They train on an
unlimited stream of wafers rendered on the fly with exact masks and answers (CPU worker processes, 16 for N1 and 8 for N2; 0–3 types with
probabilities 0.08 / 0.22 / 0.22 / 0.48). Sources come from fixed splits of the WM-811K indices:

| split file | training sources | used by |
|---|---|---|
| `split_all.npz` | all 172,950 labelled wafers (the 6,849 `simval` sources are still used for monitoring) | N1, N2 |
| `split.npz` | 166,101 (6,849 held out as `simval`) | evaluation sets of `scripts/ablate.py` |
| `split_notest.npz` | 163,617, a smaller part of `split.npz` | held-out network `nt_s51`, ResNet-18, ViT-Tiny |

`aug` is the probability of a random elastic/thickness change of a pattern: 0.5 in the first training stage, 0 in
the second (the host's exact style).

## 3. SetProgramNet (`prism/comp2/net.py`)

```
grid 40x40 ─► encode (4 ch) ─► lift GConv 5x5 ─► encoder 40→20→10→5  (p4m residual blocks, fields f, 2f, 4f, 4f)
                                                   └─► group self-attention at 5x5 (tokens = position × group element)
             decoder 5→10→20→40 (U-Net skips) ─► group-pooled features ─► 8 per-type soft masks
  8 type queries ─► cross-attention over the pooled encoder memory ─► + evidence read back from each mask
                    (area, radius mean / spread, edge fraction, centre offset, max prob) ─► query layer ─► per-type vectors
  per-type vectors ─► unary u_t, pairwise v_st, count bias c_k, edge e_t, size s_t, share-bin logits
```

| | N1 `fe_s141_ft` | N2 `fw_s161_ft` |
|---|---|---|
| fields f | 40 | 48 |
| group / attention width / query layers | 8 / 256 / 2 | 8 / 256 / 2 |
| parameters | 23.25 M | 32.10 M |
| peak training memory (batch 256, bf16 autocast) | 22.3 GB | 27.8 GB |

**Exact program over defect sets.** For each of the 44 admissible sets S:

```
log P(S | x) = Σ_{t∈S} u_t + Σ_{s<t ∈ S} v_st + c_|S|   − log Z        (softmax over the 44 sets)
P(L = t | S, x)       = softmax of the size scores s_t restricted to S   (largest pattern)
P(#edge = k | S, x)   = Poisson-binomial of sigmoid(e_t), t ∈ S           (0, 1, ≥2)
P(share bin | L = t)  = softmax of the share logits of type t
```

Every answer is an exact marginal of this one joint posterior:
- Q1: P(|S|);
- Q2: the sum over the sets consistent with each option;
- Q3: Σ_S P(S)·P(#edge | S);
- Q4: Σ_t P(L = t)·P(bin | t);
- Q5: P(L = t) mapped through the cause sheet.

The five answers therefore rarely contradict each other (0.07% of simulated wafers, docs/ABLATIONS.md §4), and the 44 sets are scored
from a few shared terms (8 per type, 15 allowed pairs, 4 counts) instead of 44 separate classes.

**Training loss** (`losses`): mask BCE + Dice on the failing dies, cross-entropy over the 44 sets, largest-type
cross-entropy, per-type edge BCE and share cross-entropy, and the NLL of the Q3 and Q4 marginals.

## 4. Training recipe (both networks)

| stage | N1 | N2 | what |
|---|---|---|---|
| A. base | `fz_s41`: 150k steps | `fw_s61`: 100k steps | `split_all`, aug 0.5, AdamW lr 1.5e-3, wd 0.02, cosine, EMA 0.9995; keep the best checkpoint on held-out-source wafers (`select: sim`) |
| B. exact continuation | `fe_s141`: 25k steps from A | `fw_s161`: 25k steps from A | aug 0 (the host's exact rendering), lr 5e-4; keep the best checkpoint on wafers rendered from training sources, which is how the test was built (`select: seen`) |
| C. answer fine-tuning | `fe_s141_ft`: 4,000 steps | `fw_s161_ft`: 4,000 steps | see below |
| time on one RTX 5090 | 13.6 h + 2.7 h + 10 min | 14.1 h + 3.5 h + ~2 h | |

Checkpoints are scored every 2,000 steps on fixed simulated wafers (`runs/comp2/<tag>/val_log.csv`); the
520 answered wafers are never used to select checkpoints.

**Answer fine-tuning** (`prism/comp2/finetune.py`) is learning from denotations. The 520 answered wafers give answers,
not masks; since every answer is an exact marginal of the set posterior, the network is fine-tuned on the marginal
likelihood of the five given answers, mixed with simulated wafers (64 answered and 256 simulated per step, lr 3e-4). The step count, 4,000, was chosen
once by 4-fold cross-validation on the 520 wafers over {500, 1000, 2000, 4000} (`runs/comp2/sp_s0/ft_cv.json`) and
used for both networks. N2 backpropagates the simulated and the real half of each batch one after the other
(`ft_split_backward`): the same gradient (the loss is a sum and GroupNorm is per sample) in less memory.

## 5. Exact rotation/flip invariance: the canonical 8-view average

Every feature map of SetProgramNet is a regular representation of D4, the group convolutions permute their kernels
over the 8 rotations/reflections, the attention has no absolute position, and group pooling gives invariant features.
A freshly initialised network is invariant to 1e-7 (`scripts/comp2_test_equiv.py`).

A trained network is only approximately invariant: each `GroupNorm` has its own learnable scale and shift per channel,
and training makes them differ between the 8 rotated copies of a field (docs/ABLATIONS.md §7). With one forward pass,
rotating or flipping the test images changes about 28 of the 5,000 answers.

`engine.posterior(views="canon8")` removes this:
1. the 8 rotations/flips of the grid are sorted by their bytes, so every orientation of a wafer gives the same 8
   inputs in the same order;
2. the network runs on all 8 in strict fp32 (no autocast, no TF32), and the posteriors are averaged in float64 in
   that fixed order.

A rotated or flipped test image then gives a byte-identical output file (docs/SCORING.md). The average leaves the
simulated score almost unchanged (within ±0.0007, docs/ABLATIONS.md §1): it is a robustness guarantee, not an accuracy trick.

## 6. Two-network average

The final posterior is the plain mean of the 8-view posteriors of N1 and N2, computed in a fixed order
(`engine.posterior([N1, N2], ...)`), so it is also exactly invariant. The two networks share the architecture and the
recipe but differ in width (40 vs 48 fields), training length of stage A and seed, which makes their errors on real
test wafers partly independent. Why this pair was chosen is in docs/ABLATIONS.md §6.

## 7. Decision rule (`engine.decide`)

The metric is balanced accuracy, so for Q1, Q3 and Q4 the letter is `argmax_y P(y|x) / P(y)`, where P(y) is the
simulator's answer prior (`submission/priors.json`). Q2 sums the set posterior over the sets consistent with each
option; Q5 spreads P(largest = t) over the options that are correct if t is the largest type.
