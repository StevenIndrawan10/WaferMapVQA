# Our method vs. Lin, Hwang & Lai (ASMC 2026), "A Multimodal Vision–Language Framework for Yield-Oriented and Explainable Wafer Defect Reasoning"

## 1. Can the numbers be compared directly? No.

| | Paper (WaferMapVQA) | Our competition (Kaggle `wafer-map-vqa`) |
|---|---|---|
| Wafers | WM-811K, 32×32, **single** label | WM-811K-based, 40×40, **0–3 pattern types per wafer** |
| Normal wafers | 85.2% of the test split (140,059 / 164,302) | 9.6% of labelled wafers (50 / 520); test ≈ 8% normal, 48% three-type |
| Questions | anomaly, class, location, description, analysis (template answers) | count, which-of-three, edge count, largest share, cause |
| Main metric | plain question accuracy | balanced accuracy, (mean Q1–Q4 + 0.1·Q5)/1.1 |
| Model | Qwen2.5-VL-3B, SFT → GRPO (≈3 B parameters) | 15.5 M-parameter CNN (1.2 GB at inference) |
| Training data | 8,648 labelled wafers (5% of WM-811K) | 520 labelled wafers + simulator built from public WM-811K |

Different data, different questions and a different metric, so "92.43% vs. our X" is **not** a fair comparison.

## 2. The fair comparisons that exist

**(a) Same test set, same metric.** The kickoff slides report that LoRA fine-tuning of 4–9B open VLMs on this
competition (the same family of method as the paper: a fine-tuned open VLM answering the MCQs) scores
**0.55–0.56**. Our first-generation model scores **0.843** on the public leaderboard. These two numbers are on the same
test wafers and metric. The slide's VLMs were fine-tuned with SFT only (no GRPO), so this compares method
families, not the paper's exact recipe.

**(b) The paper's metrics on our labelled wafers.** `scripts/paper_metrics.py` computes question accuracy, 5/5,
0/5, fatal misses (FM) and false alarms (FA) on the 520 labelled competition wafers.

| Model | Question acc. | Q1 | Q2 | Q3 | Q4 | Q5 | 5/5 | 0/5 | FM | FA | Consistent answers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Gen-1 laptop (7 M) | 85.15% | 84.04 | 87.31 | 75.77 | 83.27 | 95.38 | 0.533 | 0.000 | 1 / 470 (0.2%) | 0 / 50 (0%) | 97.3% |
| Gen-2 laptop (2.5 M, clean split) | 83.77% | 78.46 | 89.62 | 73.65 | 82.31 | 94.81 | 0.531 | 0.002 | 3 / 470 (0.6%) | 1 / 50 (2%) | 98.1% |
| Gen-1 server, 0.843 model (15.5 M) | 90.77% | 90.96 | 91.15 | 86.54 | 87.69 | 97.50 | 0.669 | 0.000 | 2 / 470 (0.4%) | 0 / 50 (0%) | 99.0% (test 99.5%) |
| **Gen-3 server, 3-seed SetProgramNet ensemble (18.9 M, clean)** | 87.81% | 84.42 | 90.38 | 81.92 | 87.12 | 95.19 | 0.637 | 0.002 | 1 / 470 (0.2%) | 0 / 50 (0%) | 98.5% (test 99.3%) |
| *Paper, SFT→GRPO (its own test set)* | *92.43%* | | | | | | *0.838* | *0.006* | *18,120* | *3,293* | |

Caveats for this table: gen-1's labelled wafers are optimistic (their WM-811K sources were in the training pool, and
the decision biases were tuned on them; the same model scores 0.889 on them but 0.843 on Kaggle). Gen-2/3 numbers
are clean: these networks never saw the labelled wafers or their WM-811K sources. The fine-tuned gen-3 networks are
not in this table because they were trained on the labelled answers (in-sample).

**(c) Reading the paper's own numbers.**
* A classifier that always answers "normal" would reach **85.2%** on the paper's anomaly stage (140,059 of 164,302
  test wafers are normal); the paper reports 86.97%.
* If FM counts wafers, 18,120 missed defective wafers out of 24,243 is a **74.7% miss rate**; FA 3,293 out of
  140,059 is 2.4%. (The paper does not say whether FM counts wafers or question instances; check before quoting.)
* Our FM rate is 0.2–0.6% and FA 0–2% on the labelled wafers. The class mix is very different, so this shows the
  operating point, not a head-to-head result.

## 3. What we take from the paper (credited in the report)
* Its **deployment metrics** (5/5, 0/5, FM, FA) are now reported for our models.
* Its **domain-logic reward** (penalising defect-related answers on normal wafers) motivated our
  **answer-consistency rate**: the share of wafers whose five predicted answers can all be true at once. Our set
  program derives all five answers from one joint distribution, so this is a natural property to measure.
* Like the paper's SFT stage, we now also learn from the labelled answers themselves (answer fine-tuning, below),
  but as an exact marginal likelihood of a latent set program rather than as next-token prediction.

## 4. Where we differ (our novelty, not taken from the paper)
* No language model: the answers are exact functions of a predicted latent structure (defect set, masks, edge
  flags, largest type), recovered from a calibrated simulator of how the benchmark was generated.
* Compositional generalisation to unseen three-type combinations through a simulator and an exact distribution over
  all 44 admissible defect sets; the paper's wafers are single-label.
* 200× fewer parameters (15.5 M vs. 3 B), trained from scratch.
* Certify-or-generalise inference: answers come with a die-level reconstruction certificate from public WM-811K when
  one exists and is unique, and from the network otherwise (`docs/method.md` §4–5). The paper's VLM gives no such
  guarantee and cannot tell a provable answer from a guess.
* An explicit test that separates lookup from learning (in-library vs out-of-library sources), so the reported score
  of the network is a generalisation score, not a memorisation score.
