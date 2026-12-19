# Architecture

Three parts, used by the three systems as follows:

| Part | generalist | exact | certified_hybrid |
|---|---|---|---|
| 1. Inverse generator (renders training wafers exactly like the host) | trains | trains | trains |
| 2. SetProgramNet (D4-equivariant network + exact set posterior) | answers all wafers | answers all wafers | answers uncertified wafers (1 / 1,000) |
| 3. Certified analysis-by-synthesis decoder | – | – | answers certified wafers (999 / 1,000) |
| Decision rule `decide()` (balanced-accuracy optimal letters) | ✓ | ✓ | ✓ |

## 1. Input

`prism/comp/data.py` decodes each 40×40 PNG into a die grid (0 = off wafer, 1 = pass, 2 = fail) and parses the five
questions with their options. The network input (`prism/comp2/net.py:encode`) is four channels: one-hot of the three
die states plus the normalised radius `r / sqrt(area/π)` around the wafer's centre. The radius is the only coordinate
input, so it is invariant to every rotation and flip.

## 2. Inverse generator (`prism/comp2/gen.py`, `prism/comp/rules.py`)

The competition says the wafers were made by overlaying real WM-811K defect patterns on real normal wafers. From the
520 answered wafers (`train.csv`, `examples.csv`) we recovered the program (`scripts/comp_reverse_engineer.py`, which
reads only those wafers; its output is `runs/comp/reverse/bg_stats.json`):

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
| `split.npz` | 166,101 (6,849 held out as `simval`) | clean runs (history) |
| `split_all.npz` | 172,950 (all; `simval` still the same 6,849 for monitoring) | exact |
| `split_notest.npz` | 163,617 = `split.npz` minus the 2,578 WM-811K wafers the test was built from | generalist |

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

**Equivariance.**
- Every feature map is a regular representation of D4. The group convolutions (`GConv`) permute their kernels over
  the 8 rotations/reflections.
- The attention has no absolute position.
- Pooling over the group gives invariant features.

So all answers are invariant to the 8 views by construction, with no test-time augmentation
(`scripts/comp2_test_equiv.py` checks it numerically).

**Size.** `fields: 40`, `group: 8`, `d: 256`, `qlayers: 2` give 23.25 M parameters (all three systems). Peak
training memory is 22.3 GB at batch 256 with bf16 autocast.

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

## 5. Certified analysis-by-synthesis decoder (`scripts/retrieve.py`), certified_hybrid only

Given a test grid, find a background and ≤ 3 patterns from the public WM-811K pool that re-render it **die for die**.

**Library** (`Library`):
- Pattern views: the 150,880 distinct D4 views of the resized, denoised patterns of the labelled WM-811K defect
  wafers.
- Background views: the D4 views of every normal WM-811K wafer (pass 3 adds the 437,704 unlabelled wafers), indexed
  by wafer outline (adding patterns never changes the outline).
- It is built memory-lean in chunks (peak 4.3 GB RAM with the unlabelled wafers).

**Search** (`explain`):
1. Backgrounds are the library views with the grid's outline whose failing dies all fail in the grid.
2. Candidate patterns are views whose placed mask is a subset of the failing dies. One GPU matrix product scores
   every view against the grid, then the best `top` candidates are checked exactly.
3. Depth-first search over ≤ 3 patterns of distinct types. It branches on the uncovered failing die that the fewest
   candidates explain. A node is a solution when one background covers all remaining failing dies and the generator's
   visibility and solo rules hold.

**Certificate.** For each exact explanation, the answers (set, edge count, largest type, share bin) are computed with
the same rules as the generator. A wafer is certified only if every explanation found gives identical answers, and
it is then answered from that explanation (a one-hot posterior into `decide`). Otherwise the network answers.

Passes on the test (fixed rule, decided by the search itself):

| pass | wafers | candidates `top` | prefilter `tol` | nodes | backgrounds | certified after |
|---|---|---|---|---|---|---|
| 1 | all 1,000 | 1,500 | 0.5 | 2·10^4 | labelled normals | 663 |
| 2 | no exact explanation in pass 1 | 20,000 | 0.3 | 10^5 | labelled normals | 965 |
| 3 | not certified after pass 2 | 200,000 (all) | 0 | 10^6 | + 437,704 unlabelled | **999** |

One wafer has two exact explanations with different answers, so the network answers it.

The decoder reads one test wafer at a time and uses no label and no other test wafer. Before any test use it was
validated on the 520 answered wafers: 520 / 520 certified, 0 wrong reconstructions (docs/SCORING.md).
The output files are:
- `runs/comp2/retrieval_test.npz` (passes 1 + 2) and `retrieval_test_p3.npz` (pass 3);
- `retrieval_test_all.npz` (merged; read by `comp2_run.py predict --retrieval`).

## 6. Where each system's numbers come from

| | network checkpoint | trained on (sources) | augmentation | checkpoint selection | answer fine-tuning |
|---|---|---|---|---|---|
| generalist | `nt_s51_ft` | `split_notest` (no test source, no held-out source) | 0.5 | `sim` (held-out sources) | 500 steps |
| exact | `fe_s141_ft` ← `fe_s141` ← `fz_s41` | `split_all` (all WM-811K) | 0.5 for 150k steps, then 0 for 25k | `seen` | 4,000 steps |
| certified_hybrid | `fe_s141_ft` + `retrieval_test_all.npz` | as exact | as exact | as exact | as exact |
