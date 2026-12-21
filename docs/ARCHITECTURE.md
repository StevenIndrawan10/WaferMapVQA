# Architecture

All four systems (`ensemble_d4`, `exact_d4`, `exact`, `generalist`) share one pipeline and differ only in the
checkpoint(s) and in how many views of the wafer the network sees:

| Part | when | what |
|---|---|---|
| 1. Inverse generator | training only | renders unlimited training wafers from public WM-811K, exactly like the host's process |
| 2. SetProgramNet | training and inference | p4m group-equivariant network + exact posterior over the 44 defect sets |
| 3. View averaging (`ensemble_d4`, `exact_d4`) | inference | averages the posterior over the wafer's 8 rotations/flips in a canonical order |
| 3b. Network averaging (`ensemble_d4` only) | inference | averages the 8-view posteriors of two networks (23.25 M and 32.10 M parameters) |
| 4. Decision rule `decide()` | inference | balanced-accuracy-optimal letters from the posterior |

At inference the only input is the test image. Nothing is compared, hashed or matched against WM-811K or any other
data.

## 1. Input

`prism/comp/data.py` decodes each 40×40 PNG into a die grid (0 = off wafer, 1 = pass, 2 = fail) and parses the five
questions with their options. The network input (`prism/comp2/net.py:encode`) is four channels: one-hot of the three
die states plus the normalised radius `r / sqrt(area/π)` around the wafer's centre. The radius is the only coordinate
input, so it is invariant to every rotation and flip.

## 2. Inverse generator (`prism/comp2/gen.py`, `prism/comp/rules.py`)

The competition says the wafers were made by overlaying real WM-811K defect patterns on real normal wafers. From the
520 answered training wafers (`train.csv`, `examples.csv`) we recovered the program. `scripts/comp_reverse_engineer.py`
decomposes those training wafers into WM-811K pieces to measure the resize, view, clipping and visibility rules. It
reads only the training wafers, never a test image. Its output is the background statistics in
`runs/comp/reverse/bg_stats.json`.

- **Resize.** Every WM-811K wafer is resized to 40×40 by centre-sampled nearest neighbour (`resize40`).
- **Background.** A normal WM-811K wafer (side ≤ 52 dies), resized, in one of the 8 D4 views.
- **Pattern.** A labelled WM-811K defect wafer of the type:
  - keep its 8-connected failing clusters with ≥ max(4, 15 % of the largest cluster) dies (Near-full and Random keep
    all dies);
  - resize, apply one D4 view, clip to the wafer, and drop pieces under 8 dies.
- **Composition.** 0–3 distinct types. Each keeps ≥ 15 dies, ≥ 50 % of which are not shared with another pattern.
  Near-full and Random appear alone, so there are 1 + 8 + 15 + 20 = **44 admissible defect sets**.
- **Answers.**
  - Q3 edge zone: a pattern's largest region is judged by its centre, or by its median die radius for rings and very
    large regions, against 0.75·R.
  - Q4: share bins 38 / 49 / 64 %.
  - Q5: the cause reference sheet applied to the largest pattern.

On the 424 answered wafers that decompose exactly, these definitions give the correct Q3 and Q4 for 100 % of them.

**Training data.** The networks never train on the 520 answered wafers. They train on an unlimited stream of wafers
rendered on the fly, each with exact masks and answers:

- `WaferStream`: 16 CPU workers, defect count drawn with probabilities 0.08 / 0.22 / 0.22 / 0.48 for 0–3 types.
- The sources come from a fixed split of WM-811K indices:

| split file | train sources | used by |
|---|---|---|
| `split.npz` | 166,101 (6,849 held out as `simval`, including the sources of the 520 training wafers) | clean runs (history) |
| `split_all.npz` | 172,950 (all; `simval` still the same 6,849 for monitoring) | exact, exact_d4 |
| `split_notest.npz` | 163,617 = `split.npz` minus the 2,578 WM-811K wafers listed in `exclude_test.txt` | generalist |

`exclude_test.txt` lists the WM-811K wafers that the test wafers were built from. It was produced by our withdrawn
retrieval analysis (branch `archive-retrieval`) and is used here **only to remove training data**, to measure how the
network does on wafers made of pieces it has never seen. It is not used at inference and gives no answer.

`aug` is the probability of a random elastic/thickness change to a native pattern. It is 0.5 for the generalist and
the base run, and 0 for the exact continuation (the host's exact style).

## 3. SetProgramNet (`prism/comp2/net.py`)

```
grid 40x40 ─► encode (4 ch) ─► lift GConv 5x5 ─► encoder 40→20→10→5  (p4m residual blocks, fields f, 2f, 4f, 4f)
                                                   └─► group self-attention at 5x5 (tokens = position × group element)
             decoder 5→10→20→40 (U-Net skips) ─► group-pooled features ─► 8 per-type soft masks (one per defect type)
  8 type queries ─► cross-attention over pooled encoder memory ─► + evidence read back from each mask
                    (area, radius mean / spread, edge fraction, centre offset, max prob) ─► query layer ─► per-type vectors
  per-type vectors ─► unary u_t, pairwise v_st, count bias c_k, edge e_t, size s_t, share-bin logits
```

**Equivariance, and why we average over the 8 views.**
- Every feature map is a regular representation of D4. The group convolutions (`GConv`) permute their kernels over
  the 8 rotations/reflections.
- The attention has no absolute position, and pooling over the group gives invariant features.

So the architecture is invariant by construction **at initialisation**: `scripts/comp2_test_equiv.py` checks a fresh
network to 1e-7. The trained checkpoints are only approximately invariant. Each `GroupNorm` has a learnable scale and
shift per channel, and training makes these differ between the 8 rotated copies of a field (by 9–16 % on average in
`fe_s141_ft`). With one forward pass per wafer, rotating or flipping the test image therefore changes about 28 of
5,000 answers (0.5 %).

`exact_d4` and `ensemble_d4` remove this at inference (`engine.posterior(views="canon8")`):
- the 8 rotations/flips of the grid are sorted by their bytes, so every orientation of a wafer yields the same 8
  inputs in the same order;
- the network runs on all 8, and the posteriors are averaged in float64 in that fixed order.

A rotated or flipped test image then gives a bit-identical output. On held-out simulated wafers the averaging changes
the score by at most ±0.0004 (docs/SCORING.md), so it is a robustness fix, not an accuracy trick.

**Size.** `fields: 40`, `group: 8`, `d: 256`, `qlayers: 2` give 23.25 M parameters. Peak training memory is
22.3 GB at batch 256 with bf16 autocast. The second network of `ensemble_d4` (Exact-Large, `fw_s161_ft`) has
`fields: 48` and 32.10 M parameters, otherwise identical.

**Ensemble.** `ensemble_d4` computes the 8-view posterior of each network as above and takes their plain mean
(`engine.posterior(models, ...)`, float64, fixed order), so it is also exactly rotation/flip invariant. The answer
priors are the same for both networks (they come from the same simulator).

**Exact program over defect sets.** For each of the 44 admissible sets S:

```
log P(S | x) = Σ_{t∈S} u_t + Σ_{s<t ∈ S} v_st + c_|S|   − log Z        (softmax over the 44 sets)
P(L = t | S, x)       = softmax of size scores s_t restricted to S       (largest pattern)
P(#edge = k | S, x)   = Poisson-binomial of sigmoid(e_t), t ∈ S           (0, 1, ≥2)
P(share bin | L = t)  = softmax of the share logits of type t
```

Every answer is an exact marginal of this one joint posterior:
- Q1: P(|S|).
- Q2: the sum over the sets consistent with each option.
- Q3: Σ_S P(S)·P(#edge | S).
- Q4: Σ_t P(L = t)·P(bin | t).
- Q5: P(L = t) mapped through the cause sheet.

The answers are therefore always mutually consistent. The pairwise terms let the network score three-type sets it
rarely sees.

**Training loss** (`losses`):
- Mask BCE and Dice on the failing dies.
- Cross-entropy over the 44 sets.
- Largest-type cross-entropy.
- Per-type edge BCE and share cross-entropy.
- NLL of the Q3 and Q4 marginals.

Training details (`prism/comp2/engine.py:train`):
- AdamW (lr 1.5e-3, 5e-4 for the exact continuation; weight decay 0.02), cosine schedule, EMA 0.9995.
- Every 2,000 steps it scores a fixed set of held-out simulated wafers and keeps the best checkpoint.
  - `select: sim` (the default) keeps the best score on wafers built from held-out sources.
  - `select: seen` keeps the best score on wafers built from training sources, which is how the test was built.

**Answer fine-tuning** (`prism/comp2/finetune.py`): learning from denotations.
- The 520 answered wafers give answers, not masks. Every answer is an exact marginal, so the network is fine-tuned on
  the marginal likelihood of the five given answers, mixed with simulated batches (λ = 1, lr 3e-4).
- The number of steps is chosen by 4-fold cross-validation on the 520 wafers, from {500, 1000, 2000, 4000}.
  - Exact used 4,000 steps (CV of the reference run `sp_s0`).
  - Generalist used 500 steps (its own CV, `runs/comp2/nt_s51/ft_cv.json`).

## 4. Decision rule (`prism/comp2/engine.py:decide`)

The metric is balanced accuracy, so for Q1, Q3 and Q4 the letter is `argmax_y P(y|x) / P(y)`. P(y) is the
simulator's answer prior (`submission/priors.json`, computed by `SimVal`; identical for both networks).
- Q2 sums the set posterior over the sets consistent with each option.
- Q5 spreads P(largest = t) over the options that are correct if t is the largest type.

## 5. Where each system's numbers come from

| | network checkpoint | trained on (sources) | augmentation | checkpoint selection | answer fine-tuning |
|---|---|---|---|---|---|
| ensemble_d4 | mean of `fe_s141_ft` (as exact_d4) and `fw_s161_ft` ← `fw_s161` ← `fw_s61` (fields 48), both 8-view averaged | `split_all` | `fw`: 0.5 for 100k steps, then 0 for 25k | `seen` | 4,000 steps each |
| exact_d4 | `fe_s141_ft` ← `fe_s141` ← `fz_s41` (8-view average at inference) | `split_all` (all WM-811K) | 0.5 for 150k steps, then 0 for 25k | `seen` | 4,000 steps |
| exact | `fe_s141_ft` (one pass) | as exact_d4 | as exact_d4 | as exact_d4 | as exact_d4 |
| generalist | `nt_s51_ft` (one pass) | `split_notest` (no test source, no held-out source) | 0.5 | `sim` (held-out sources) | 500 steps |
