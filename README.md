# MedVernier: Calibrated Visual Clinical Reasoning via Proper-Scoring-Rule RLVR

A reproducible research codebase for studying post-training paradigms on compact multimodal medical Vision-Language Models (`Qwen/Qwen3-VL-4B-Instruct`). Specifically, we compare **Supervised Fine-Tuning (LoRA SFT)**, **Binary-Reward GRPO**, and **Brier-Calibrated GRPO** across in-domain multimodal VQA, out-of-distribution (OOD) clinical reasoning, probabilistic calibration, and input-degradation robustness under a single-GPU (24 GB VRAM) compute budget.

## Method

### 1. Brier-Calibrated GRPO (Proper-Scoring-Rule RLVR)
Standard Reinforcement Learning with Verifiable Rewards (RLVR) optimizes binary accuracy ($r \in \{0, 1\}$), which can improve task accuracy while inducing severe overconfidence on incorrect predictions—a critical failure mode in clinical decision support.

We elicit structured responses containing concise reasoning, a verifiable answer, and a verbalized probability of correctness:
```xml
<think>...</think>
<answer>...</answer>
<confidence>0.XX</confidence>
```
Let $y \in \{0, 1\}$ denote exact-match correctness and $p \in [0, 1]$ denote the model's reported confidence. We optimize the following composite reward:
$$R_{\text{cal}}(y, p) = y + \lambda \bigl(1 - (p - y)^2\bigr), \quad \lambda \in (0, 1) \text{ (default } \lambda = 0.5\text{)}$$

This formulation satisfies two key theoretical properties:
- **Anti-hack dominance:** For any $\lambda \in (0, 1)$, the lowest possible reward for a correct answer ($R_{\text{cal}}(1, 0) = 1.0$) strictly exceeds the highest possible reward for an incorrect answer ($R_{\text{cal}}(0, 0) = \lambda$), preventing degenerate policies that intentionally answer incorrectly with $p = 0$.
- **Strict properness in $p$:** For any fixed policy accuracy $q = P(y = 1 \mid x)$, the expected reward $\mathbb{E}[R_{\text{cal}}(y, p)]$ is strictly maximized at $p^* = q$, incentivizing honest uncertainty estimation alongside accuracy.

### 2. Capability-Frontier Prompt Filtering
In Group Relative Policy Optimization (GRPO), prompts whose $G$ sampled rollouts are all correct ($\text{pass@}G = 1$) or all incorrect ($\text{pass@}G = 0$) yield zero group advantage. `med-vernier-frontier` implements a `pass@k` active curriculum that retains only intermediate-difficulty prompts ($0 < \text{pass@}k < 1$), improving sample and compute efficiency.

### 3. Clinical Perturbation Stress Testing
To evaluate whether calibrated post-training adapts uncertainty under degraded inputs, the evaluation harness supports deterministic, per-example seeded perturbations (`--perturb degraded-image` via bicubic downsampling + Gaussian blur, and `--perturb noisy-text` via character noise + truncation) across severities $s \in [0, 1]$.

---

## Experimental Arms

| Arm | Config | Training Paradigm |
|---|---|---|
| **0. Base** | `configs/base.yaml` | Zero-shot `Qwen/Qwen3-VL-4B-Instruct` baseline (`results/baseline.json`) |
| **1. LoRA SFT** | `configs/sft.yaml` | 4-bit QLoRA SFT ($r=16$) on contamination-filtered VQA-RAD + PathVQA train |
| **2. Binary GRPO** | `configs/grpo_binary.yaml` | Verifiable RLVR with binary accuracy + format reward |
| **3. Brier-GRPO** | `configs/grpo_brier.yaml` | Calibration-aware RLVR with $R_{\text{cal}}$ + format reward |
| **4. Frontier Brier-GRPO** | `configs/grpo_brier_frontier.yaml` | Brier-GRPO restricted to $0 < \text{pass@4} < 1$ frontier prompts |

---

## Benchmarks & Evaluation Protocol

All evaluations run locally via batched GPU inference with deterministic parsing and full provenance logging (git SHA, seed, dataset pins, and per-example prediction JSONL).

- **In-Domain Multimodal:** `vqa_rad_test` (`flaviagiammarino/vqa-rad`), `path_vqa_test` (`flaviagiammarino/path-vqa`)
- **Out-of-Distribution Multimodal:** `medxpertqa_mm_test` (`TsinghuaC3I/MedXpertQA`, `MM` config)
- **Out-of-Distribution Text (Transfer / Forgetting):** `medqa_test` (`GBaker/MedQA-USMLE-4-options`), `pubmedqa_test` (`qiaojin/PubMedQA`, `pqa_labeled`)
- **Contamination Control:** Training splits are filtered against all evaluation sets using normalized exact-match and 13-gram word-shingle overlap (`src/med_vernier/contamination.py`), with counts saved to `contamination_report.json`.
- **Metrics:** Exact accuracy with 95% seeded bootstrap CIs, exact two-sided McNemar test vs. baseline, parse and format compliance rates, 10-bin Expected Calibration Error (ECE), Brier score, confidence AUROC, and selective accuracy at 80% coverage.

---

## Compute Budget (Single L4 24 GB GPU)

All training configs use 4-bit QLoRA ($r = 16$) with Unsloth `FastVisionModel` and vLLM rollout acceleration, fitting comfortably on a single 24 GB NVIDIA L4 GPU:

| Stage | Est. Wall-Clock (1× L4) |
|---|---|
| Local unit tests, contamination checks, table generation | CPU only |
| Arm 0: Baseline evaluation | ~30 min |
| Arm 1: LoRA SFT + evaluation | ~1.0 hr |
| Arm 2: Binary GRPO (400 steps, $G=4$) + evaluation | ~3.5 hr |
| Arm 3: Brier-GRPO (400 steps, $G=4$) + evaluation | ~3.5 hr |
| Arm 4 (optional): Frontier Brier-GRPO (300 steps, $G=4$) + evaluation | ~2.5 hr |

---

## Quickstart

### 1. Local CPU Verification

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```

### 2. Running Experiments on GPU (Colab Pro L4 or Linux GPU)

Install GPU dependencies:
```bash
pip install -e ".[gpu]"
```

Or run the provided end-to-end notebooks (each mounts Google Drive for checkpoint persistence and supports automatic runtime disconnection):
1. `notebooks/01_smoke_and_baseline_eval.ipynb` — 20-item smoke test followed by locked full baseline evaluation (`results/baseline.json`).
2. `notebooks/02_train_sft.ipynb` — Arm 1 (LoRA SFT) training and evaluation.
3. `notebooks/03_train_grpo.ipynb` — Arm 2 (`REWARD_MODE="binary"`) and Arm 3 (`REWARD_MODE="brier"`), with optional `FRONTIER_IDS` or `INIT_ADAPTER`.

### 3. Offline Paper Table Generation

Once result summaries and prediction JSONLs are collected in `results/`, generate Markdown and LaTeX (`booktabs`) comparison tables with paired McNemar significance markers:

```bash
.venv/bin/med-vernier-table --results-dir results --baseline results/baseline.json
```
