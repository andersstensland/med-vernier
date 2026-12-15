# MedVernier: Calibrated Visual Clinical Reasoning via Proper-Scoring-Rule RLVR

A reproducible research codebase for studying post-training paradigms on compact multimodal medical Vision-Language Models (`Qwen/Qwen3-VL-4B-Instruct`). Specifically, we compare **Supervised Fine-Tuning (LoRA SFT)**, **Binary-Reward GRPO**, and **Brier-Calibrated GRPO** across in-domain multimodal VQA, out-of-distribution (OOD) clinical reasoning, probabilistic calibration, and input-degradation robustness under a single-GPU (24 GB VRAM) compute budget.

## Method

### 1. $\lambda$-RLCR: Brier-Calibrated GRPO (Proper-Scoring-Rule RLVR)
Standard Reinforcement Learning with Verifiable Rewards (RLVR) optimizes binary accuracy ($r \in \{0, 1\}$), which can improve task accuracy while inducing severe overconfidence on incorrect predictions—a critical failure mode in clinical decision support.

Building on **RLCR** (Damani et al., ICLR 2026), we elicit structured responses containing concise reasoning, a verifiable answer, and a verbalized probability of correctness (using non-reserved `<reasoning>` delimiters because `Qwen3-VL-Instruct` suppresses Qwen3's reserved `<think>`/`</think>` tokens `151667`/`151668`):
```xml
<reasoning>...</reasoning>
<answer>...</answer>
<confidence>0.XX</confidence>
```
Let $y \in \{0, 1\}$ denote exact-match correctness and $p \in [0, 1]$ denote the model's reported confidence. We generalize RLCR's $y - (p - y)^2$ with a weighting parameter $\lambda \in (0, 1)$:
$$R_{\text{cal}}(y, p) = y + \lambda \bigl(1 - (p - y)^2\bigr), \quad \lambda \in (0, 1) \text{ (default } \lambda = 0.5\text{)}$$

This formulation satisfies two key theoretical properties:
- **Strict anti-hack dominance:** Whereas $\lambda = 1$ has a boundary tie $R(1, 0) = R(0, 0)$, any $\lambda \in (0, 1)$ ensures the lowest possible reward for a correct answer ($R_{\text{cal}}(1, 0) = 1.0$) strictly exceeds the highest possible reward for an incorrect answer ($R_{\text{cal}}(0, 0) = \lambda$), preventing degenerate policies that intentionally answer incorrectly with $p = 0$.
- **Strict properness in $p$:** For any fixed policy accuracy $q = P(y = 1 \mid x)$, the expected reward $\mathbb{E}[R_{\text{cal}}(y, p)]$ is strictly maximized at $p^* = q$, incentivizing honest uncertainty estimation alongside accuracy.

### 2. Stratified Capability-Frontier Curriculum
As an offline, single-GPU static analogue of **DAPO Dynamic Sampling** (Yu et al., 2025), `med-vernier-frontier` filters training prompts to intermediate-difficulty items ($0 < \text{pass@}k < 1$) while retaining a configurable stratified anchor fraction of all-easy and all-hard items (`--stratified-anchor-fraction 0.15`) so proper-scoring-rule RLVR still calibrates the probability tails ($p \to 0$ and $p \to 1$).

### 3. Clinical Perturbation & Visual-Reliance Stress Testing
To test whether calibrated RLVR mitigates progressive-degradation "behavioral mirage" (Hao et al., 2026) and blank-image shortcuts (Zafar et al., 2026), the evaluation harness supports deterministic, per-example seeded perturbations (`degraded-image`, `sensor-noise`, `contrast-shift`, `blank-image`, and `noisy-text`) across severities $s \in [0, 1]$.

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
- **Contamination Control:** Training splits are filtered against all evaluation sets using perceptual image hashing (`dHash`, Hamming $\le 4$) for multimodal scans plus normalized exact-match and 13-gram word-shingle overlap for text (`src/med_vernier/contamination.py`), with counts saved to `contamination_report.json`.
- **Metrics:** Exact accuracy with 95% seeded bootstrap CIs, Holm-Bonferroni-adjusted exact McNemar and paired bootstrap tests vs. baseline, parse/confidence compliance rates, chance-imputed **AdaECE**, **Brier score**, **Brier Skill Score**, **AUROC**, **AURC / E-AURC**, and post-hoc **Temperature / Platt scaling** baselines.

---

## Related Work & Positioning

MedVernier builds on and directly tests open questions from recent calibration and medical RLVR literature:

- **Proper-Scoring-Rule RLVR:** Generalizes **RLCR** (Damani et al., ICLR 2026) from text LLMs to multimodal clinical VQA via $\lambda \in (0,1)$ strict dominance weighting, alongside log-score ablations (**Rewarding Doubt**, Stangel et al., 2025; **LoVeC**, Zhang et al., ACL 2026; **ConRad**, MICCAI 2026, which studies CXR report generation).
- **GRPO Calibration Pathologies:** Directly tests the overconfidence and gradient-conflict critiques raised by **Bereket & Leskovec** (2025; via `--scale-rewards false`), **DCPO** (Ma et al., ICML 2026), and **DualRead** (Xie et al., 2026) under black-box vLLM serving without white-box hidden-state probes.
- **Medical VLM RLVR & Safety Audits:** Extends binary-reward medical VLM GRPO (**MedVLM-R1**, Pan et al., MICCAI 2025; **Med-R1**, Lai et al., 2025) by evaluating whether proper-scoring-rule RLVR mitigates blank-image shortcuts (**Beyond Accuracy**, Zafar et al., 2026) and progressive scan-degradation overconfidence (**Beyond the Evidence Boundary**, Hao et al., NeurIPS 2026 WMHS) across ID VQA, OOD multimodal, and OOD text transfer.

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
