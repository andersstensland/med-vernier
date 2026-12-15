# med-rlvr

**Calibrated Visual Clinical Reasoning at 4B:** A clean, reproducible, zero-bloat research codebase comparing **LoRA SFT**, **Binary GRPO**, and **Brier-Calibrated GRPO** on multimodal medical Vision-Language Models (`Qwen/Qwen3-VL-4B-Instruct`), engineered to run inside a single **Google Colab Pro L4 (24GB)** compute-unit budget (~25–35 CU total).

## What Makes This Unique (Inspired by `TraceMed`)

1. **Brier-Calibrated GRPO (Proper Scoring Rule RLVR):**
   Standard binary RLVR (`r ∈ {0, 1}`) improves accuracy but often produces dangerously overconfident medical predictions (poor ECE/Brier). We ask the VLM for `<think>...</think>`, `<answer>...</answer>`, and `<confidence>0.XX</confidence>`, and optimize an anti-hack proper scoring rule:
   $$R_{\text{cal}}(y, p) = y + \lambda \bigl(1 - (p - y)^2\bigr), \quad \lambda = 0.5$$
   - Any correct answer (`y=1, p=0` → `1.0`) strictly dominates any wrong answer (`y=0, p=0` → `0.5`), preventing intentional-wrong/zero-confidence reward hacking.
   - For any fixed policy accuracy `q = P(y=1 | x)`, $\mathbb{E}[R_{\text{cal}}]$ is strictly proper in `p` and uniquely maximized at `p* = q`.
2. **Degraded-Image & Noisy-Text Calibration Stress Test:**
   Deterministic seeded perturbations (`degraded-image` downsample + Gaussian blur; `noisy-text` typos + truncation) test whether Brier-Calibrated GRPO lowers confidence appropriately on degraded clinical scans while SFT and Binary GRPO stay overconfident.
3. **AutoData-Inspired Frontier Filtering:**
   `med-rlvr-frontier` filters training prompts to `0 < pass@k < 1` (dropping 0/4 impossible and 4/4 trivial items that have zero GRPO group advantage), cutting wasted Colab compute units while providing a clean data-efficiency ablation.

## Experimental Arms

| Arm | Config | Description |
|---|---|---|
| **0. Base** | `configs/base.yaml` | Locked zero-shot baseline (`results/baseline.json`) |
| **1. LoRA SFT** | `configs/sft.yaml` | Supervised fine-tuning on contamination-checked VQA-RAD + PathVQA train |
| **2. Binary GRPO** | `configs/grpo_binary.yaml` | Standard verifiable RLVR (`accuracy + format`) directly from Base |
| **3. Brier-GRPO** | `configs/grpo_brier.yaml` | Calibration-aware RLVR (`R_cal + format`) directly from Base |
| **4. Frontier Brier-GRPO** | `configs/grpo_brier_frontier.yaml` | Brier-GRPO restricted to `0 < pass@4 < 1` frontier prompts |

## Evaluation Suite (Zero API Cost, Local GPU / vLLM)

- **In-Domain Multimodal:** `vqa_rad_test` (`flaviagiammarino/vqa-rad`), `path_vqa_test` (`flaviagiammarino/path-vqa`)
- **Out-of-Distribution Multimodal:** `medxpertqa_mm_test` (`TsinghuaC3I/MedXpertQA`, config `MM`)
- **Out-of-Distribution Text (forgetting/transfer):** `medqa_test` (`GBaker/MedQA-USMLE-4-options`), `pubmedqa_test` (`qiaojin/PubMedQA`, `pqa_labeled`)
- **Metrics:** Exact accuracy + 95% bootstrap CI, exact McNemar p-value vs. baseline, parse/format compliance, 10-bin ECE, Brier score, confidence AUROC, and selective accuracy @ 80% coverage.

## Colab Pro L4 Compute-Unit Budget (~2.7 CU/hr)

| Stage | Target Runtime (L4) | Est. CU |
|---|---|---|
| Local CPU tests, contamination checks, table generation | Mac (local) | **0 CU** |
| Smoke test (20 items) + Arm 0 full baseline eval | ~30 min | **~1.5 CU** |
| Arm 1 (LoRA SFT) + eval | ~1.0 hr | **~2.7 CU** |
| Arm 2 (Binary GRPO, 400 steps, `G=4`) + eval | ~3.5 hr | **~10 CU** |
| Arm 3 (Brier-Calibrated GRPO, 400 steps, `G=4`) + eval | ~3.5 hr | **~10 CU** |
| Optional Arm 4 (Frontier Brier-GRPO) + degradation sweep | ~2.5 hr | **~7 CU** |
| **Total** | | **~25–35 CU** |

Every Colab notebook mounts Google Drive for checkpoint resume and ends with `google.colab.runtime.unassign()` so sessions never idle-burn compute units.

## Local CPU Setup (0 CU)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```

Generate Markdown & LaTeX (`booktabs`) comparison tables offline once results are synced from Drive:

```bash
.venv/bin/med-rlvr-table --results-dir results --baseline results/baseline.json
```

## Colab Pro Workflow

1. Open `notebooks/01_smoke_and_baseline_eval.ipynb` on a **Colab Pro L4** runtime to lock `results/baseline.json` (and optional `degraded-image` sweep).
2. Run `notebooks/02_train_sft.ipynb` for Arm 1 (LoRA SFT).
3. Run `notebooks/03_train_grpo.ipynb` with `REWARD_MODE = "binary"` (Arm 2) and `REWARD_MODE = "brier"` (Arm 3).
