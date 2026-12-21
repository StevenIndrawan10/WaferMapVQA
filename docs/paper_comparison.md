# Our method vs. Lin, Hwang & Lai (ASMC 2026), "A Multimodal Vision–Language Framework for Yield-Oriented and Explainable Wafer Defect Reasoning"

## 1. Can the numbers be compared directly? No.

| | Paper (WaferMapVQA) | Our competition (Kaggle `wafer-map-vqa`) |
|---|---|---|
| Wafers | WM-811K, 32×32, **single** label | WM-811K-based, 40×40, **0–3 pattern types per wafer** |
| Normal wafers | 85.2 % of the test split (140,059 / 164,302) | 9.6 % of the labelled wafers (50 / 520) |
| Questions | anomaly, class, location, description, analysis (template answers) | count, which-of-three, edge count, largest share, cause |
| Main metric | plain question accuracy | balanced accuracy, (mean Q1–Q4 + 0.1·Q5)/1.1 |
| Model | Qwen2.5-VL-3B, SFT → GRPO (≈ 3 B parameters) | two SetProgramNets, 23.25 M + 32.10 M = 55.35 M parameters |
| Training data | 8,648 labelled wafers (5 % of WM-811K) | 520 answered wafers + wafers rendered from public WM-811K |

Different data, questions and metric: "92.43 % vs. our X" is **not** a fair comparison.

## 2. The comparison that is fair

**Same test set, same metric.** The course kickoff slides report that LoRA fine-tuning of 4–9 B open VLMs on this
competition (the same family of method as the paper: a fine-tuned open VLM answering the multiple-choice questions)
scores **0.55–0.56**. Our final system scores **0.963** on the public leaderboard, on the same test wafers and metric.
The slides' VLMs were fine-tuned with SFT only (no GRPO), so this compares method families, not the paper's exact
recipe.

**Reading the paper's own numbers.**
- A classifier that always answers "normal" would reach **85.2 %** on the paper's anomaly stage (140,059 of 164,302
  test wafers are normal); the paper reports 86.97 %.
- If its fatal-miss count (18,120) counts wafers, that is a 74.7 % miss rate over 24,243 defective wafers; its false
  alarms (3,293 of 140,059) are 2.4 %. The paper does not say whether these count wafers or question instances.

## 3. What we take from the paper (credited in the report)

- Its domain-logic reward (penalising defect answers on normal wafers) motivated our emphasis on **answer
  consistency**: our five answers are marginals of one joint distribution, so they can always be true at once.
- Like its SFT stage, we learn from the answered wafers themselves (answer fine-tuning), but as the exact marginal
  likelihood of a latent set program rather than as next-token prediction.

## 4. Where we differ (not taken from the paper)

- No language model: the answers are exact functions of a predicted latent structure (defect set, masks, edge flags,
  largest type), learned from a simulator of how the benchmark was generated.
- Compositional generalisation to multi-type wafers through an exact distribution over all 44 admissible defect sets;
  the paper's wafers are single-label.
- About 55× fewer parameters (55 M vs. 3 B), trained from scratch.
- Group-equivariant perception (p4m convolutions) with **exact** rotation/flip invariance at inference through the
  canonical 8-view average; a VLM has no such guarantee.
- An explicit generalisation measurement: the same architecture trained without any WM-811K piece of the test wafers
  (docs/ABLATIONS.md §5) and an external test on MixedWM38 (docs/SCORING.md).
