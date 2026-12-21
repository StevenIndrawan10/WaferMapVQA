# Related work and fair comparisons

## 1. Recent related work (2023–2026) and what is new here

| line of work | recent papers | what they do | what SetProgramNet adds |
|---|---|---|---|
| wafer VLMs (multimodal LLMs) | WaferMapVQA method: Lin, Hwang & Lai, ASMC 2026; WaferSAGE (Xu & Lian, arXiv 2604.27629, 2026); WamGLM; FabGPT (arXiv 2407.10810, 2024) | a 3–7 B-parameter VLM fine-tuned with SFT and RL; each question answered on its own; WaferSAGE's training answers are written by LLMs (Gemini, DeepSeek) | one joint posterior over defect sets, so the five answers can never contradict each other; 55 M parameters; on identical training data and test wafers, 0.867 vs 0.649 (§3) |
| mixed-type classifiers (MixedWM38) | deformable convolutional Transformer (arXiv 2303.13827, 2023); knowledge distillation for low-memory devices (arXiv 2303.13974, 2023); lightweight networks (2024); tiny ViTs (arXiv 2504.02494, 2025) | a fixed list of 38 classes or 8 independent yes/no labels; no location or size answers | a score for every admissible set built from per-type and pairwise terms, so three-type combinations never seen in training still get a score; per-type masks answer the edge and share questions |
| rotation / flip handling | Kang, IEEE Access 2020 (rotation-augmented CNN); Jeong et al., Sci. Rep. 2023 (Radon features + kernel flip); DECOR, arXiv 2510.03328, 2025 (equivariant clustering) | invariant labels for classification or clustering | p4m-equivariant U-Net plus the canonical 8-view average: identical answers for a rotated or flipped wafer, including the geometric questions |
| synthetic training data | copy-paste augmentation for wafer maps (2017–2021); LLM-written QA (WaferSAGE, 2026) | generic pasting, or labels that can be wrong | the benchmark's generation and answer rules, recovered and checked on all 424 checkable labelled wafers, so every generated answer is exact |

## 2. Can the paper's own numbers be compared with ours? No.

| | Paper (WaferMapVQA) | Our competition (Kaggle `wafer-map-vqa`) |
|---|---|---|
| Wafers | WM-811K, 32×32, **single** label | WM-811K-based, 40×40, **0–3 pattern types per wafer** |
| Normal wafers | 85.2 % of the test split (140,059 / 164,302) | 9.6 % of the labelled wafers (50 / 520) |
| Questions | anomaly, class, location, description, analysis (template answers) | count, which-of-three, edge count, largest share, cause |
| Main metric | plain question accuracy | balanced accuracy, (mean Q1–Q4 + 0.1·Q5)/1.1 |
| Model | Qwen2.5-VL-3B, SFT → GRPO (≈ 3 B parameters) | two SetProgramNets, 23.25 M + 32.10 M = 55.35 M parameters |

Different data, questions and metric, so we retrained the method on our task instead (§3).

## 3. Head-to-head on identical data

All numbers on **set A**: 4,096 simulated competition wafers (seed 777) whose WM-811K defect sources were held out of
training for every model below. Score = competition formula; "by count" = mean accuracy over the five questions for
wafers with 0 / 1 / 2 / 3 defect types.

| model | parameters | training data | score | by count 0 / 1 / 2 / 3 |
|---|---|---|---|---|
| VLM (Qwen2.5-VL-3B), SFT only | 3 B | our generated wafers (same as ours) | 0.641 | .954 / .799 / .583 / .666 |
| VLM (Qwen2.5-VL-3B), SFT + GRPO | 3 B | our generated wafers (same as ours) | 0.649 | .981 / .798 / .594 / .652 |
| VLM (Qwen2.5-VL-3B), SFT + GRPO | 3 B | the 500 real answered wafers only | 0.524 | .897 / .682 / .580 / .347 |
| **SetProgramNet** (`nt_s51_ft`, canonical 8 views) | 23 M | our generated wafers + answer fine-tuning | **0.867** | .999 / .917 / .808 / .828 |

The VLM was trained with the paper's recipe (supervised fine-tuning, then GRPO with a per-question correctness
reward) by `scripts/repro_lin2026.py`. The SFT-only rows isolate what reinforcement learning adds (+0.008).

## 4. What we take from the WaferMapVQA paper

- Its domain-logic reward (penalising defect answers on normal wafers) motivated our emphasis on **answer
  consistency**: our five answers are marginals of one joint distribution, so they can always be true at once.
- Like its SFT stage, we learn from the answered wafers themselves (answer fine-tuning), but as the exact marginal
  likelihood of a latent set program rather than as next-token prediction.
