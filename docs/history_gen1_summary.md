# Submission 1 (Kaggle public 0.843): complete summary

CS6550 final project, Kaggle competition `wafer-map-vqa`. This document describes exactly what produced the
submission that scored **0.843 on the public leaderboard**: the 96-wide PrismNet trained on the RTX 5090 server
(`runs/comp/w96`). Later work (the second generation, `prism/comp2`) is mentioned only where it corrects something
in this pipeline.

---

## 1. The task

Each test wafer is a 40×40 PNG die map (off-wafer / pass / fail) with five four-option questions:

| Q | Asks | Answer options |
|---|---|---|
| Q1 | how many defect pattern types are on the wafer | 0, 1, 2, 3 |
| Q2 | which of three listed pattern types is present | one of the three, or "none of these three" |
| Q3 | how many pattern types lie in the edge zone | 0, 1, 2 or more |
| Q4 | share of failing dies that belong to the largest pattern | <38%, 38–49%, 49–64%, ≥64% |
| Q5 | a cause question about the dominant (largest) pattern, answered with the cause reference sheet | 4 cause texts / "no defect" |

Eight pattern types: Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch.

**Metric:** balanced accuracy per question, combined as `(mean(Q1..Q4) + 0.1·Q5) / 1.1`.

**Data released:** 500 labelled training wafers (2,500 rows), 20 labelled example wafers (100 rows) and 1,000 test
wafers (5,000 rows; 500 public + 500 private leaderboard wafers). The kickoff slides say about half of the test
wafers contain three pattern types, in combinations not seen in training.

**Main difficulty:** only 520 labelled wafers, and only 40 of them (7.7%) have three types, while about half of the
test does. A model learned only from the labelled wafers would see almost no examples of the hardest and most common
test case.

---

## 2. Core idea

> The answers are not opinions: they are deterministic functions of a hidden structure (which patterns were pasted,
> and which dies each one covers). If we can recover **how the wafers were made**, we can make unlimited new wafers
> with exact answers, train a network to recover the hidden structure, and compute the five answers from it.

The pipeline therefore has four stages:

```
labelled wafers ──► 1. reverse-engineer the generator (train wafers only)
                          │  rules + background statistics
public WM-811K ──► 2. generator: real normal wafer + real defect patterns ──► unlimited wafers with exact labels
                          │
                   3. PrismNet: masks + presence + count/edge/share/largest heads (trained on generated wafers only)
                          │
test PNG ──decode──► 4. decision layer: 8-view TTA → question-specific decision rules → letters
```

No language model is used: the question texts have fixed formats, so each question maps to one prediction head and
a small decision rule.

---

## 3. Stage by stage

### 3.1 Exact decoding (`prism/data/decode.py`, `prism/comp/data.py`)
The PNG colours are mapped exactly to 0 = off-wafer, 1 = pass, 2 = fail. Questions are grouped per wafer, and the
labelled answers are turned into *partial labels* (count, edge count, share bin, presence of the three Q2 types,
candidate largest types from Q5).

### 3.2 Reverse-engineering the generator (`scripts/comp_reverse_engineer.py`, training wafers only)

1. **Backgrounds.** Every 0- or 1-type training wafer was matched to a WM-811K "none" wafer that, after a
   centre-sampled nearest-neighbour resize to 40×40 and one of the 8 rotations/flips (D4), has a failing-die set
   contained in the wafer's failing dies. **265/265 matched; all 50 normal wafers are exact copies** of a WM-811K
   wafer. So the competition wafers are WM-811K wafers, resized and rotated.
2. **Defect sources.** For 1-type wafers, the WM-811K defect wafer whose failing dies best cover the extra failing
   dies was found for **213/215 wafers; its WM-811K class agrees with the Q2 label in 98.6%**.
3. **Extraction rule.** Candidate denoising rules (keep 8-connected failing clusters ≥ `cc_min` dies; Near-full and
   Random keep everything) were scored by how often the Q3/Q4 answers they imply match the official answers. With
   `cc_min = 8`: **Q3 agreement 0.967, Q4 agreement 0.953**.
4. **Q3 rule.** Each type is judged by its largest 8-connected region; rings (Donut, Edge-Ring) and very large regions
   (≥30% of the wafer) by the median distance of their dies, other regions by their centre; "edge" means beyond
   0.75 R, with R = √(on-wafer dies / π).
5. **Background statistics** (`runs/comp/reverse/bg_stats.json`): histograms of on-wafer die count and background
   failure rate, used to re-weight the generator.

### 3.3 Generator (`prism/comp/synth.py`, rules in `prism/comp/rules.py`)
For each training sample:

1. Draw a WM-811K normal wafer (60,000 candidates), **importance-weighted** so that wafer size and background failure
   rate match the competition statistics, then apply a random D4 transform.
2. Draw the number of types k with probabilities (0.08, 0.22, 0.22, 0.48) for k = 0, 1, 2, 3, i.e. the test's stated
   mix (about half three-type wafers), not the training set's mix.
3. Draw an admissible set of k types (Near-full and Random only alone; Center+Donut and Edge-Loc+Edge-Ring forbidden,
   following the MixedWM38 convention).
4. For each type, take a random WM-811K defect wafer of that class, resize to 40×40, random D4, denoise with the
   recovered rule, clip to the wafer, and OR the failing dies onto the background.
5. Compute **exact labels** from the per-type masks: types, count, edge count (Q3 rule), share of the largest type
   and its bin, the largest type; the masks themselves are kept as segmentation targets.

Wafers are generated on the fly by 16 CPU workers, so the network never sees the same wafer twice.

### 3.4 Network: PrismNet (`prism/models/net.py`, `prism/comp/train.py`)

| Part | Details |
|---|---|
| Input | 6 channels: one-hot (off, pass, fail) + CoordConv (x, y, r) |
| Encoder | residual blocks (GroupNorm, SiLU), widths 96 / 192 / 384 / 384, dilated convolutions in the deep stages, dropout 0.1 |
| Bottleneck | one Transformer encoder layer at 1/8 resolution (global context for rings and near-full wafers) |
| Decoder | U-Net skips back to full resolution |
| Outputs | 8 per-type mask logits; mask-pooled type scores (log-sum-exp over on-wafer dies); global trunk → presence (8), count (4), edge (3), share bin (4), largest type (9 = 8 types + none) |
| Size | **15.53 M parameters**; peak GPU memory at inference **1.22 GB** |

**Losses:** asymmetric loss for multi-label presence; BCE on the pooled mask scores (multiple-instance term, weight
0.5); per-die BCE (positive weight 3) + Dice for masks; cross-entropy with label smoothing 0.05 for the four answer
heads.

**Training:** AdamW (lr 2e-3, weight decay 0.05), 1,000-step warm-up then cosine decay, batch 256, 60,000 steps,
mixed precision, gradient clipping at 2, EMA of the weights (0.999). Every 2,000 steps the EMA model is scored
(without TTA) on the 520 real labelled wafers; the best checkpoint (**step 58,000**) is kept.

### 3.5 Decision layer (`prism/comp/answer.py`, `scripts/comp_run.py`)
* **TTA:** probabilities averaged over the 8 D4 views (all five answers are invariant to rotation/flip).
* **Q1, Q3, Q4:** argmax of `log p(class) + bias(class)`. Balanced accuracy rewards each class equally, so the
  starting bias for Q1 removes the generator's count prior; the biases are then tuned by coordinate search to
  maximise balanced accuracy on the 520 real wafers.
* **Q2:** each option scored by the joint likelihood of the listed types' presence (that type present, the other two
  absent; or all three absent for "none").
* **Q5:** the cause sheet gives, for every possible largest type, which options are correct; option scores are the
  probability of the largest type, summed over the types for which the option is correct.
* **Honest estimate:** the bias tuning is 2-fold *cross-fitted* (tune on half, score on the other half, swap); the
  final biases are then fitted on all 520 wafers and saved in `decision.json`.

---

## 4. Results

| Setting (real 520 labelled wafers) | Score | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|---|
| Laptop, width 64 (7.0 M), 8-view TTA, default decisions | 0.8399 | 0.891 | 0.888 | 0.717 | 0.813 | 0.965 |
| Laptop, width 64, bias tuned (cross-fit) | 0.8463 | 0.866 | 0.888 | 0.753 | 0.830 | 0.965 |
| **Server, width 96 (15.5 M), TTA, default decisions** | **0.8626** | 0.921 | 0.912 | 0.735 | 0.838 | 0.975 |
| **Server, width 96, bias tuned (cross-fit)** | **0.8763** | 0.911 | 0.912 | 0.814 | 0.829 | 0.975 |
| **Kaggle public leaderboard (500 test wafers)** | **0.843** | | | | | |

Accuracy of the server model by true number of types (default decisions):

| Types | Wafers | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|---|
| 0 | 50 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1 | 215 | 0.944 | 0.986 | 0.940 | 0.935 | 0.991 |
| 2 | 215 | 0.865 | 0.842 | 0.805 | 0.772 | 0.967 |
| 3 | 40 | 0.875 | 0.775 | 0.725 | 0.800 | 0.900 |

For reference, the kickoff slides quote fine-tuned VLM baselines around 0.55–0.56.

### Why Kaggle (0.843) is lower than validation (0.876)
1. **Mix of the validation set.** Only 7.7% of the labelled wafers have three types, against about 48% of the test,
   and accuracy drops as the number of types grows (table above). Re-weighting a validation set to the test mix
   gave about −0.036, which alone explains most of the gap.
2. **Source overlap.** The WM-811K wafers behind the labelled wafers were *not* removed from the generator's pool
   (`exclude_lots` existed in the code but was never used), so validation wafers are built from patterns the network
   has seen. This makes validation optimistic; it is not a test leak.
3. **Selection on the same set.** The checkpoint and the decision biases were chosen on the 520 real wafers.
   Cross-fitting protects the bias estimate, but checkpoint choice adds a little optimism.

---

## 5. Fairness

What the Kaggle rules allow, and how this submission relates:

| Rule | This submission |
|---|---|
| Public external data, including original WM-811K and MixedWM38, allowed | uses WM-811K only (Wu et al., 2015); must be listed in the report |
| Pretrained models allowed | none used; trained from scratch |
| No hand-labelling or manual inspection of the test set | test wafers are read only by `predict`; no manual step |
| No external APIs / hosted models | none |
| No leaderboard probing | one submission per model; nothing tuned on the leaderboard |

Things to state honestly in the report:
* The generator rules and the decision biases were derived from the **labelled** wafers (train + examples), never
  from the test.
* Test wafers are almost certainly built from WM-811K sources that are in our training pool. This is a consequence
  of the explicitly allowed external data, and nothing in the pipeline matches test images to WM-811K.
* The validation set is not independent of training sources (section 4), so 0.876 is optimistic.
* **Reproducibility:** the generator seed includes `time.time()`, so retraining will not give bit-identical weights.
  The submission is reproduced from the saved `runs/comp/w96/best.pt` + `decision.json` (keep them).

---

## 6. Ideas and their sources

| Idea used | Source | How it is used here |
|---|---|---|
| WM-811K dataset | Wu, Jang & Chen, "Wafer map failure pattern recognition and similarity ranking for large-scale data sets", *IEEE TSM* 2015 | backgrounds and defect sources of the generator |
| Mixed-type wafer patterns, Center+Donut / Edge-Loc+Edge-Ring exclusivity | Wang et al., MixedWM38 ("Deformable convolutional networks for efficient mixed-type wafer defect pattern recognition"), *IEEE TSM* 2020 | admissible combinations in the generator |
| Synthesising mixed-type wafers from single-type ones | Kyeong & Kim, "Classification of mixed-type defect patterns in wafer bin maps using CNNs", *IEEE TSM* 2018; Shin, Kahng & Kim, "Mixup-based classification of mixed-type defect patterns in wafer bin maps", *Computers & Industrial Engineering* 2022 | the generator ORs real single-type patterns; prior work does this by synthesis or Mixup |
| Copy-paste augmentation | Dwibedi et al., "Cut, Paste and Learn", ICCV 2017; Ghiasi et al., "Simple Copy-Paste", CVPR 2021 | pasting real defect patterns on real normal wafers |
| Training on simulated data matched to the target | Tobin et al., "Domain randomization", IROS 2017 (sim-to-real) | train only on generated wafers, validate on real ones |
| Importance weighting under covariate shift | Shimodaira, *J. Statistical Planning and Inference* 2000 | re-weighting normal wafers to the competition's size / background statistics |
| Answer = program over a recovered structure | Yi et al., "Neural-Symbolic VQA", NeurIPS 2018 | predict the latent structure, compute answers with rules (Q2 / Q5 decision rules) |
| Joint segmentation + classification on wafer maps | Nag et al., "WaferSegClassNet", *Computers in Industry* 2022 | mask head + classification heads on one encoder |
| U-Net, residual blocks | Ronneberger et al., MICCAI 2015; He et al., CVPR 2016 | backbone |
| Transformer layer for global context | Vaswani et al., NeurIPS 2017 | bottleneck at 1/8 resolution |
| CoordConv | Liu et al., NeurIPS 2018 | x, y, r input channels (Q3 depends on position) |
| GroupNorm, SiLU | Wu & He, ECCV 2018; Elfwing et al., 2018 | normalisation / activation |
| Log-sum-exp pooling (weak localisation) | Pinheiro & Collobert, CVPR 2015 | pooled mask scores as a second presence signal |
| Asymmetric loss | Ridnik et al., ICCV 2021 | multi-label presence |
| Dice loss | Milletari et al., "V-Net", 3DV 2016 | mask loss |
| Label smoothing | Szegedy et al., CVPR 2016 | answer heads |
| AdamW, cosine schedule | Loshchilov & Hutter, ICLR 2019 / ICLR 2017 | optimisation |
| Weight averaging (EMA) | Polyak & Juditsky, 1992; Tarvainen & Valpola, NeurIPS 2017 | evaluated model |
| Mixed precision | Micikevicius et al., ICLR 2018 | speed / memory |
| Symmetry (D4) of the task | Cohen & Welling, "Group equivariant CNNs", ICML 2016 | D4 data augmentation and 8-view TTA |
| Balanced accuracy and prior correction | Brodersen et al., ICPR 2010; Menon et al., "Logit adjustment", ICLR 2021 | metric; removing the generator's class prior; per-class bias tuning |
| Cross-fitting | Chernozhukov et al., "Double/debiased machine learning", *Econometrics Journal* 2018 | honest estimate of the tuned decision |
| Wafer VQA with VLMs (related, not used) | Xu & Lian, "WaferSAGE", arXiv 2604.27629, 2026; Gu, Lei & Wen, "WamGLM" | contrast: they generate answers with a VLM; we compute them from a recovered structure |

Before submitting the report, check each reference's exact title, venue and year in Google Scholar; most were
written from memory and only the wafer-specific ones were checked online.

---

## 7. Novelty (honest assessment)

**Main claims**
1. **Inverting the benchmark's generative process from its own labelled answers.** The backgrounds,
   resize/rotation, denoising rule and Q3 geometry were recovered from the 520 labelled wafers (exact background
   matches 265/265, Q3/Q4 rule agreement 0.967/0.953), and the network is trained *only* on an exact re-simulation with
   exact labels. Prior wafer work synthesises mixed patterns (Kyeong & Kim 2018; Shin et al. 2022), but not by
   recovering and validating the exact process behind a target dataset's answers. This is the most distinctive part,
   with the caveat that it is specific to how this benchmark was built.
2. **VQA as structured latent prediction instead of language generation.** All five answers are computed from
   predicted masks, presence, counts and the largest type (Q5 marginalises over the largest-type distribution through
   the cause sheet). Compared with WaferSAGE / WamGLM, which generate answers with a VLM, this gives a 15.5 M-parameter
   model using 1.2 GB that scores about 0.84 against the 0.55–0.56 VLM baselines.
3. **Train on the test's mix, not the training set's.** The generator samples 48% three-type wafers and all admissible
   unseen combinations, so the network learns the case that is rare in the labelled data but common in the test.

**Supporting, not novel on their own:** U-Net + Transformer, CoordConv, D4 TTA, asymmetric / Dice losses, EMA,
background importance weighting, balanced-accuracy bias tuning with cross-fitting. These are established techniques
applied carefully.

**Do not claim:** "first" to synthesise mixed-type wafers or to segment and classify jointly (see the related work
above). Write "to our knowledge" for claim 1 only after a fuller literature search.

---

## 8. Limitations found afterwards (fixed in the second generation)
* The denoising rule was applied after resizing; the exact rule works at native WM-811K resolution with a relative
  cluster-size threshold (max(4, 0.15·largest cluster)). Many filtered patterns were therefore slightly wrong.
* Center+Donut was forbidden, but it occurs in the labelled wafers (24 pairs).
* About half of the Edge-Ring sources were larger than any wafer the competition uses.
* No hidden constraints (every type ≥15 dies, ≥50% of each type's dies exclusive), so some generated wafers were
  impossible ones.
* Validation shared sources with training and had the wrong count mix (section 4).
* Generator seed depended on the clock (not bit-reproducible).

## 9. Files
| What | Where |
|---|---|
| Generator rules, Q5 sheet logic | `prism/comp/rules.py` |
| Generator | `prism/comp/synth.py` |
| Training, losses, TTA | `prism/comp/train.py` |
| Network | `prism/models/net.py`, `prism/models/losses.py` |
| Decision rules, metric, bias tuning | `prism/comp/answer.py` |
| Train / eval / predict entry point | `scripts/comp_run.py` |
| Reverse engineering | `scripts/comp_reverse_engineer.py` |
| Server config and script | `configs/comp_5090.yaml`, `run_all.sh` |
| Model behind 0.843 (server) | `runs/comp/w96/best.pt`, `decision.json`, `val_log.csv`, `history.json` |
