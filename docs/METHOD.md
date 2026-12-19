# Final method: certify-or-generalise wafer VQA

CS6550 final project, Kaggle `wafer-map-vqa`. This document describes the method behind our final submission and
states what is new. Earlier generations are summarised in `docs/history_gen1_summary.md`; the comparison with the
base paper is in `docs/paper_comparison.md`.

## 0. One-paragraph summary

The competition wafers are not photographs: the data page says they were *synthesised* by overlaying real
single-pattern WM-811K wafer maps onto normal wafers with random rotations and flips. We therefore treat the task as
**inverse graphics on a known renderer**. (1) From the 520 labelled wafers we recovered the exact rendering program
(resize, D4 view, clipping, the size and visibility rules) and the exact definitions behind the five answers. (2) A
D4-equivariant network, **SetProgramNet**, trained only on wafers rendered by that program, outputs one joint
posterior over the 44 admissible defect sets; all five answers are exact marginals of it, and it composes to
three-type combinations it never saw. (3) At test time an **analysis-by-synthesis decoder** searches the public
WM-811K pool for a background plus 0–3 patterns that re-render the wafer *die for die*. When such a reconstruction
exists and every reconstruction found implies the same answers, the wafer is **certified** and answered from the
reconstruction; otherwise the network answers. The certificate is a proof, not a confidence score: a certified answer
is wrong only if the host's own label for a WM-811K source differs from ours.

```
test PNG ─decode─► 40x40 die grid ─┬─► analysis-by-synthesis search over public WM-811K ──► certified? ─yes─► answers from the reconstruction
                                   │       (background ⊕ ≤3 D4-transformed patterns == grid, all solutions agree)        │
                                   │                                                                               no
                                   └─► SetProgramNet (D4-equivariant) ─► P(set, edge, largest, share | grid) ─────────┴─► balanced-accuracy-optimal letters
```

## 1. Fairness (what we did and did not do)

| Allowed by the rules, used | Not used |
|---|---|
| Public WM-811K (rule 5 names it explicitly), labelled **and** unlabelled wafers | Test answers, hand labelling, manual inspection of test wafers |
| The 520 labelled competition wafers (train + examples) | Pseudo-labels / self-training on test images |
| Automated inference only (rule 5) | External APIs, leaderboard probing |

* Every model and decision rule was chosen **before** submission by a pre-registered rule on held-out data (selection
  set seed 4242, independent report set seed 999; switch only for a gain ≥ 0.005). We never chose by leaderboard.
* The retrieval decoder reads one test wafer at a time and only the public WM-811K pool; it uses no test label and
  no other test wafer. It is an automated method, as rule 5 requires.
* The certificate is checked on the 520 labelled wafers *before* it was ever run on test (section 4).

## 2. Recovering the rendering program (inverse generator)

From the labelled wafers alone we recovered (details in `prism/comp2/rules.py`, `prism/comp2/gen.py`):
* background = one of the 8 D4 views of `resize40(normal WM-811K wafer)`, sources at most 52 dies wide;
* pattern = the 8-connected clusters of a labelled WM-811K defect wafer with at least max(4, 15 % of the largest
  cluster) dies (all dies for Near-full / Random), resized to 40×40, one D4 view, clipped to the wafer, pieces under
  8 dies dropped;
* every pattern keeps ≥ 15 dies, ≥ 50 % of them not shared with another pattern; Near-full / Random appear alone;
* the answers: edge zone = angular coverage rule, largest share bins, the cause sheet for Q5.

Check: on the 424 labelled wafers that decompose exactly, these definitions reproduce Q3 and Q4 for **100 %**.

## 3. SetProgramNet (the generalising part)

* **Equivariance by construction.** p4m group convolutions (regular representation of D4), radius as the only
  coordinate input, attention without absolute positions: the answers are invariant to the 8 rotations/flips
  without test-time augmentation (`scripts/comp2_test_equiv.py` verifies it numerically).
* **Exact probabilistic program over defect sets.**
  `P(S|x) ∝ exp(Σ_t u_t + Σ_{s<t} v_st + c_|S|)` over the 44 admissible sets, plus per-type edge probabilities,
  a largest-type softmax restricted to S, and a share distribution. Q1 = marginal of |S|, Q2 = sum over sets
  consistent with the option, Q3 = Poisson-binomial over edge flags, Q4/Q5 = marginals over S and the largest type.
  Pairwise terms let it score triples it never saw (half the test wafers are unseen triples).
* **Learning from denotations.** The labelled wafers give answers, not masks. Under the program every answer is an
  exact marginal, so we fine-tune on the exact marginal likelihood of the five answers (`prism/comp2/finetune.py`),
  with the step count chosen by 4-fold CV.
* **Balanced-accuracy-optimal decisions.** The metric is balanced accuracy, so each letter is
  `argmax_y P(y|x) / P(y)` with simulator priors (`prism/comp2/engine.py:decide`).

## 4. Certified analysis-by-synthesis decoding (`scripts/retrieve.py`)

**Search.** Library: 150,880 distinct D4 views of resized native patterns from labelled WM-811K defect wafers, and the
D4 views of every normal (optionally also unlabelled) WM-811K wafer, indexed by wafer outline (adding patterns never
changes the outline). For a test grid:
1. backgrounds = library views with the *same outline* whose failing dies all fail in the grid;
2. pattern candidates = views whose placed mask is a subset of the failing dies (one GPU matrix product scores all
   150,880 views, then an exact `place()` check);
3. depth-first search, at most 3 patterns of distinct types, branching on the uncovered failing die that is
   explained by the fewest backgrounds and candidates; a node is a solution when one background covers all
   remaining failing dies (checked with one matrix product) and the generator's visibility and solo rules hold.

**Certificate.** A wafer is certified only if (a) the reconstruction equals the grid die for die and (b) every
minimal reconstruction found gives the same set, edge count, largest type and share bin. Otherwise it is left to the
network — the decoder never guesses.

**Validation on the 520 labelled wafers (before any test use).**

| Search | Certified | Q1 | Q2 | Q3 | Q4 | Q5 | Conflicts |
|---|---|---|---|---|---|---|---|
| pass 1 (1,500 candidates per wafer) | 422 / 520 (81.2 %) | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0 |
| + pass 2 on unexplained wafers (20,000 candidates) | 514 / 520 (98.8 %) | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0 |
| + pass 3 on still-unexplained wafers (all 150,880 candidates, unlabelled backgrounds, 10^6 nodes) | **520 / 520 (100 %)** | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0 |

The single Q5 miss is a cause-sheet tie, not a wrong reconstruction. Adding the 437,704 unlabelled WM-811K wafers
as extra backgrounds (`scripts/extract_unlabelled.py`) certified no additional wafer in pass 1; the misses of pass 1
were true sources ranked below the candidate cut-off. Pass 3 removes the cut-off entirely (exhaustive candidates) and
also allows unlabelled backgrounds; it certified the last 6 labelled wafers, all 6 answered correctly on all five
questions.

**On the 1,000 test wafers** (automated, one wafer at a time): 663 certified by pass 1, 965 after pass 2,
**999 after pass 3**; 1 wafer has two explanations with different answers and is answered by the network.

**How good is the network on test wafers?** The certificates double as an automatic answer key for the network:
on the 965 wafers certified after pass 2, fe_s141_ft disagreed with the certificate on 212 of 4,825 answers
(95.6 % agreement), in line with its held-out score. On the 34 harder wafers certified only by pass 3 it disagreed
on 13 of 170 answers (92.4 %). The laptop (RTX 4060) and the server (RTX 5090) produce the identical certified set and answers (same hashes of ids
and facts), so the step is deterministic and reproducible.

## 5. Does it generalise? Retrieval vs. the network

Retrieval is lookup: it works on this benchmark because the host rendered the test from WM-811K. It says nothing
about a new wafer from a real fab. We measured this directly, with no competition data
(`scripts/retrieval_generalization.py`): wafers rendered with the host's exact recipe from the 6,849 WM-811K wafers
held out of our training pool, decoded with a library that does or does not contain their sources (same generator
seed, so the 300 out-of-library wafers are the first 300 of the 1,000; both passes of the search in both arms).

| Wafers rendered from held-out WM-811K sources | Certified | Facts correct when certified |
|---|---|---|
| retrieval, sources **in** the library (as on Kaggle) | 979 / 1,000 (97.9 %) | 100 % |
| retrieval, sources **not** in the library (any new wafer) | 2 / 300 (0.7 %) | 100 % (2 / 2) |
| SetProgramNet trained **without** these sources (gen-3, clean split) | answers every wafer | held-out score 0.868; Kaggle 0.903 |

Retrieval collapses from 97.9 % to 0.7 % once the exact sources are missing: it memorises the pool, it does not
recognise defect patterns. The network, trained without those sources, still scores 0.87 on them.

This is why the final system is a hybrid: the certificate takes the wafers that *can* be proven, and the network,
whose score on held-out sources is measured, takes the rest. A leaderboard score near 1.0 from retrieval alone would
measure the library, not the model; we report both parts separately.

### 5.1 Leakage audit: which WM-811K wafers built the test set?

The certificates name the exact WM-811K wafers each test wafer was built from (`scripts/source_audit.py`; reads no
labels, changes no prediction). Counting them against our training splits:

| | 520 labelled wafers | 999 certified test wafers |
|---|---|---|
| distinct WM-811K defect sources | 701 | 1,643 |
| ... in our held-out set (`simval`, never trained on in the clean runs) | 656 | 60 (4 %) |
| ... in our clean training split | 45 | 1,583 (96 %) |
| labelled-normal backgrounds | – | 861 (829 in the clean training split) |

Labelled and test wafers were built from almost disjoint source pools (2 shared defect sources). Every network we
trained, including the "clean" ones, had seen most of the test wafers' pieces; only the held-out simulated score
(0.868) was truly unseen. The 0.903 -> 0.954 gain did not come from that overlap (the full pool added only 60 test
sources); it came from the larger network and the exact recipe.

To measure the model on the real test set without that advantage, we train a network on the clean split **minus all
2,578 WM-811K wafers the certified test wafers were built from** (1,643 defect sources, 74 wafers that render to an
identical pattern, 861 backgrounds; `scripts/make_split_notest.py`, `configs/comp2_5090_notest40.yaml`). Removing data
can only make the task harder, and no test answer is used. Its Kaggle score is a measurement on wafers whose pieces
the network has provably never seen.

**Result (nt_s51_ft, 23.25M parameters, 150k steps, peak training memory 22.0 GB):** held-out sim 0.850, Kaggle public
**0.804**. The submitted network fe_s141_ft scores 0.954. The two share the architecture and answer fine-tuning but
differ in three ways: fe_s141_ft trains on **every** WM-811K wafer (including all test sources and the held-out
wafers), continues 25k steps with augmentation off (the host's exact style), and keeps the checkpoint that is best
on wafers built from *seen* pieces; nt_s51_ft trains with augmentation 0.5 without the test sources and the held-out
wafers, and keeps the checkpoint best on *unseen* pieces. So the 0.15 gap is "specialised to the WM-811K pool" vs.
"trained for generalisation"; we did not separate the three factors (one more ~20 h run each). The external test
(5.2) points at specialisation: fe_s141_ft is *worse* than nt_s51_ft on another fab. **0.80-0.85 is the honest
capability on wafers built from unseen pieces**, in line with the held-out sim (0.85). We report both numbers.

### 5.2 External validation on MixedWM38 (a different fab)

MixedWM38 (Wang et al. 2020; 38,015 wafers, 38 classes, Kaggle `co1d7era/mixedtype-wafer-defect-datasets`) was never
used for training, retrieval or selection. Maps are resized 52 -> 40 with the same `resize40` as WM-811K
(`scripts/external_mixedwm38.py`). Only questions that follow from its image-level labels are scored: Q1 (number of
types), Q2 (competition-style: three listed types, which is present, or none), the exact defect set, and the largest
pattern (what Q5 asks about) on 0/1-type wafers. Q3/Q4 need per-pattern die masks, which MixedWM38 lacks; its 4,000
four-type wafers are outside the 0-3 range. Accuracy is the mean over the 34 in-range classes (chance: 0.25 for Q1/Q2).

**Retrieval (final11's three passes, unlabelled backgrounds included) certified 0 / 38,015 wafers** (no MixedWM38
outline exists in WM-811K), so on new data the hybrid *is* its network.

| Network (34,015 wafers, 0-3 types) | Q1 | Q2 | exact set | largest (0/1 type) | Kaggle public |
|---|---|---|---|---|---|
| fe_s141_ft (inside final11 / final8) | 0.652 | 0.645 | 0.351 | 0.622 | 0.954 |
| nt_s51_ft (never saw a test-wafer piece) | **0.753** | **0.663** | **0.416** | **0.694** | 0.804 |

By number of types (nt_s51_ft): 0 types Q1 1.000; 1 type Q1 0.835, set 0.635; 2 types Q1 0.707, set 0.353; 3 types
Q1 0.728, set 0.291. Per type (nt_s51_ft, recall / false-positive rate of "present"): Edge-Ring 0.99 / 0.40,
Edge-Loc 0.18 / 0.14, Loc 0.75 / 0.19, Center 0.82 / 0.15, Donut 0.63 / 0.00, Near-full 0.72 / 0.00, Random
0.68 / 0.01, Scratch 0.56 / 0.03. Most errors are MixedWM38 Edge-Loc read as Edge-Ring and its dense random
background read as Loc, i.e. a shift in pattern style between the two fabs.

Two conclusions: (1) the network transfers well above chance to another fab without any adaptation (normal wafers are
almost always recognised: Q1 1.000), but far below its in-domain score; (2) the network trained *without* the test
pieces generalises **better** out of domain (Q1 +0.10, set +0.07) although it is 0.15 lower on Kaggle, which confirms
that the extra Kaggle score of the other network came from the test set's WM-811K pieces, not from a better model.

## 6. Results

| Submission | What | Kaggle public |
|---|---|---|
| gen-1 | first network | 0.843 |
| final_ft | SetProgramNet, clean source split | 0.903 |
| fb_s30_ft | full WM-811K pool | 0.924 |
| fx_s40_ft | larger network | 0.941 |
| fe_s141_ft | exact recipe, continued training | 0.954 |
| nt_s51_ft (not selected) | same network, trained for generalisation without any test-wafer WM-811K piece (5.1) | 0.804 |
| final10_hybrid | certified decoding on 965 wafers + fe_s141_ft on 35 | 0.996 |
| **final11_hybrid** | certified decoding on 999 wafers + fe_s141_ft on 1 | **0.998** |

## 7. What is new

1. **Inverse-generator learning**: recovering the benchmark's rendering program and answer definitions exactly from
   520 answered wafers, then training only on unlimited exactly-labelled renders.
2. **SetProgramNet**: a D4-equivariant network whose output is an exact distribution over defect *sets*; all five
   answers are marginals of one joint posterior (100 % answer consistency by construction) and it composes to unseen
   triples.
3. **Learning from denotations** for multiple-choice VQA: exact marginal likelihood of the given answers.
4. **Certify-or-generalise inference**: an analysis-by-synthesis decoder that returns an answer only with a
   die-level reconstruction certificate and a uniqueness check, and defers to the network otherwise. To our
   knowledge no wafer-map work combines exact generative decoding with a learned fallback.
5. **An explicit generalisation test** separating lookup from learning (section 5), which a leaderboard alone cannot
   show.

## References

* Lin, Hwang & Lai, "A Multimodal Vision–Language Framework for Yield-Oriented and Explainable Wafer Defect
  Reasoning", ASMC 2026 (base paper; see `docs/paper_comparison.md`).
* M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale
  Data Sets", IEEE TSM 2015 (WM-811K).
* J. Wang et al., "Deformable Convolutional Networks for Efficient Mixed-Type Wafer Defect Pattern Recognition",
  IEEE TSM 2020 (MixedWM38).
* T. Cohen, M. Welling, "Group Equivariant Convolutional Networks", ICML 2016 (p4m group convolutions).
* O. Ronneberger, P. Fischer, T. Brox, "U-Net", MICCAI 2015.
* A. Yuille, D. Kersten, "Vision as Bayesian inference: analysis by synthesis?", Trends Cogn. Sci. 2006;
  T. D. Kulkarni et al., "Picture: A Probabilistic Programming Language for Scene Perception", CVPR 2015 (inverse
  graphics).
* K. Yi et al., "Neural-Symbolic VQA: Disentangling Reasoning from Vision and Language Understanding", NeurIPS 2018
  (answers computed by a program over a recovered scene).
* P. Liang et al., "Learning Dependency-Based Compositional Semantics", ACL 2011 (learning from denotations).
* J. Tobin et al., "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World",
  IROS 2017 (training only on rendered data).
* A. K. Menon et al., "Long-tail learning via logit adjustment", ICLR 2021 (prior-corrected decisions).
* R. El-Yaniv, Y. Wiener, "On the Foundations of Noise-free Selective Classification", JMLR 2010 (answer only when
  certain, defer otherwise).
