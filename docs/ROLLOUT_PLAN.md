# Med-Vernier Phased Training & Rollout Plan (~1,000 Colab Pro CU)

This document defines the end-to-end compute-engineering and experimental rollout plan for `med-vernier` under a **~1,000 Google Colab Pro Compute Unit (CU)** budget. It covers GPU selection (L4 24 GB vs. A100 40 GB), the exact 1,000-CU phased budget table, hard Go/No-Go gates, canonical Google Drive + Hugging Face Hub artifact layout, experiment tracking, and Colab disconnect/resume discipline.

---

## 1. GPU Selection Strategy (L4 24 GB vs. A100 40 GB)

**Planning rates:**
- **NVIDIA L4 24 GB:** ~2.5–3.0 CU/hr (budgeted conservatively at **3.0 CU/hr**).
- **NVIDIA A100 40 GB:** ~11–15 CU/hr (budgeted conservatively at **14.0 CU/hr**).

Because A100 costs **~4.7× more CU/hr** than L4, A100 is only CU-efficient when wall-clock speedup exceeds ~4.7× **or** 24 GB VRAM is a hard bottleneck.

| Workload | Recommended GPU | Rationale |
|---|---|---|
| **Eval suite** (~7,915 items across 5 benchmarks) & perturbation sweeps | **L4 24 GB** | 4B inference is bandwidth / CPU-image-prep bound (~2.2–2.8× faster on A100 vs. 4.7× higher CU/hr). L4 is **~1.8× more CU-efficient**. With `--backend vllm`, full 5-benchmark eval on L4 drops from ~1.5–1.8 hr (~5 CU) to ~15–20 min (~1 CU). |
| **Frontier `pass@8` & RFT rollout mining** (~4k train prompts × 8) | **L4 24 GB** | Pure batched inference. With vLLM on L4, ~32k rollouts take ~2.5–3.0 hr (~9 CU) vs. ~14–18 CU on A100. |
| **4B LoRA SFT / Calibrated-RFT** (`configs/sft.yaml`, ~3.9k items, 2 epochs ≈ 480 steps) | **L4 24 GB** | 4-bit QLoRA (`r=16`, Unsloth gradient checkpointing) fits comfortably in 24 GB (~0.7–1.0 hr on L4 ≈ 2.5–3 CU; A100 is only ~2.4× faster ≈ 4.5–5 CU). |
| **Short GRPO ablations** (200 steps, `G=4`, `bare_brier`, `brier_weight`/`kl_beta`) | **L4 24 GB** | Cheap directional signal with `max_pixels: 589824`, `max_completion_length: 256`, `finetune_vision_layers: false`, and `gpu_memory_utilization: 0.45` keeping vLLM colocate under 21 GB VRAM. |
| **Hero GRPO runs** (Arms 2/3/4, RFT→GRPO, 400–600 steps, `G=8`) | **A100 40 GB** | On L4, multimodal `G=4` tightly squeezes 24 GB and increases zero-advantage variance. A100 fits `G=8`, larger KV cache, ~3.5–4.5× higher rollout throughput, finishes 600 steps in ~3 hr (well inside Colab session limits), and produces lower-variance group advantages. |
| **8B scale-up** (`Qwen3-VL-8B-Instruct` SFT + GRPO) | **A100 40 GB** | 8B weights + vision encoder + vLLM colocate KV cache + GRPO activations exceed L4 24 GB VRAM. |

---

## 2. Exact 1,000-CU Allocation Table (795 CU Active + 205 CU Contingency)

Planning rates: **L4 = 3.0 CU/hr**, **A100 = 14.0 CU/hr**. At midpoint rates (2.75 / 13.0 CU/hr), active spend drops from 795 CU to ~735 CU, yielding ~26.5% effective buffer.

| Phase | Scope & Deliverables | GPU | Est. Hrs | Rate (CU/hr) | Planned CU |
|---|---|---|---:|---:|---:|
| **Phase 0: Smoke & Pipeline Verification** | 20-item eval smoke (`results/smoke/smoke_baseline.json`), 10-step SFT + resume smoke, 10-step GRPO + resume smoke, adapter reload & VRAM/throughput check | L4 | 2.0 | 3.0 | **6** |
| **Phase 1a: Arm 0 Locked Baseline** | Full 5-benchmark eval (`baseline.json`) + `degraded-image` (`s=0.25, 0.5, 0.75`) + `noisy-text` (`s=0.25, 0.5`) | L4 | 4.0 | 3.0 | **12** |
| **Phase 1b: External Zero-Shot Reference** | Zero-shot `Qwen3-VL-8B-Instruct` (or `MedGemma-4B-IT`) on full 5-bench + stress tests | L4 | 6.0 | 3.0 | **18** |
| **Phase 2a: Frontier `pass@8` Mining** | 8× sampled rollouts (`--num-samples 8 --temperature 0.7`, native vLLM `n=8`) on contamination-checked train pool (~3.4k prompts) → `train_rollouts_k8_predictions.jsonl` + `frontier_train_ids_k8.json` (stratified 15% anchors) | L4 | 3.0 | 3.0 | **9** |
| **Phase 2b: Arm 1 Calibrated-RFT & Naive SFT (Seed 42)** | Primary Arm 1 Calibrated-RFT (`--rft-rollouts` with authentic `<reasoning>` + empirical `c/k` confidence) + optional Naive label-only SFT ablation + full 5-bench & stress evals | L4 | 7.0 | 3.0 | **21** |
| **Phase 3a: Single-Seed GRPO Pilots** | 4 arms (Binary, Brier, Stratified Frontier-Brier, RFT→Brier), seed 42, `G=8`, 400 steps (~2.0 hr each) | A100 | 8.0 | 14.0 | **112** |
| **Phase 3b: Pilot Evals** | Full 5-bench + stress evals for all 4 Phase 3a arms (run on L4, separate from A100 train session) | L4 | 8.0 | 3.0 | **24** |
| **Phase 3c: Hyperparam & Anti-Hack Ablations** | 4× 200-step `G=4` ablations (`configs/grpo_bare_brier.yaml`, `brier_weight ∈ {0.25, 0.75}`, `--scale-rewards false` unnormalized GRPO per Bereket & Leskovec 2025, `log_score`) + evals | L4 | 16.0 | 3.0 | **48** |
| **Phase 4a: Multi-Seed SFT (2 extra seeds)** | Arm 1 SFT/RFT seeds `137, 2025` (2.5 hr each) | L4 | 5.0 | 3.0 | **15** |
| **Phase 4b: Multi-Seed Hero GRPO (2 extra seeds)** | Top 3 GRPO arms × 2 extra seeds (`137, 2025`), `G=8`, 600 steps (3.0 hr each = 6 runs) | A100 | 18.0 | 14.0 | **252** |
| **Phase 4c: Multi-Seed Evals** | Full 5-bench + stress evals for all 8 extra-seed checkpoints | L4 | 16.0 | 3.0 | **48** |
| **Phase 5a: 8B Scale-Up Validation** | `Qwen3-VL-8B-Instruct` 1-seed: SFT (1.5 hr) + Brier-GRPO (4.5 hr) + Binary-GRPO (4.0 hr) | A100 | 10.0 | 14.0 | **140** |
| **Phase 5b: Deep Calibration & Robustness Suite** | 8B evals + full perturbation sweeps (`s ∈ {0.25, 0.5, 0.75, 1.0}`, image + sensor-noise + contrast-shift + blank-image $\Delta p_{\text{blank}}$ & Visual Reliance Score + noisy-text) + checkpoint trajectories (steps 100/200/400/600) + post-hoc temperature/Platt scaling | L4 | 30.0 | 3.0 | **90** |
| **Active Subtotal** | **97.0 L4 hrs (291 CU) + 36.0 A100 hrs (504 CU)** | — | **133.0** | — | **795** |
| **Contingency Buffer (20.5%)** | Colab disconnects, OOM retries, extra seed/ablation, A100 rate spikes up to 15 CU/hr | Mixed | — | — | **205** |
| **GRAND TOTAL** | | | | | **1,000** |

---

## 3. Hard Go/No-Go Gates

Never advance to the next compute tier until every criterion in the active gate passes.

### Gate G0 — After Phase 0 Smoke (6 CU spent; protects 994 CU)
1. **Zero silent data drops:** All 5 eval datasets and all train datasets load non-zero expected counts. Explicitly verify `medxpertqa_mm_test > 1,500` (if `images.zip` fails, `data.py` raises `RuntimeError`).
2. **Parser & format sanity:** On 20-item `vqa_rad_test` + `medqa_test` smoke (`results/smoke/smoke_baseline.json`), `parse_rate >= 90%`, `conf_rate >= 85%`, and manual inspection of 5 raw completions in `smoke_baseline_predictions.jsonl` confirms no truncation at `max_new_tokens=384` and no left-padding corruption.
3. **Train → Save → Resume → Reload round-trip:** Both 10-step SFT and 10-step GRPO complete with non-zero `grad_norm`, save `checkpoint-10` atomically to Drive via `--sync-dir`, resume cleanly via `--resume-from-checkpoint auto`, export `final_adapter`, and reload in `med-vernier-eval` producing distinct outputs vs. base.
4. **VRAM & throughput:** Peak VRAM `< 21.5 GB` on L4 (or `< 36 GB` on A100) and measured sec/step is within 1.5× of budget.
- **If G0 fails:** Fix the pipeline bug and re-run Phase 0 before spending any Phase 1 CU.

### Gate G1 — After Phase 1 Arm 0 Baseline (36 CU spent; protects 964 CU)
1. **Headroom & sanity:** `vqa_rad_test` and `path_vqa_test` accuracy in `(55%, 92%)`; `medqa_test > 35%`; `medxpertqa_mm_test > 20%` *(5-choice A–E = 20% random chance; locked Arm 0 `Qwen3-VL-4B-Instruct` scores 23.6%)*; `parse_rate >= 95%` on every benchmark.
2. **Calibration & perturbation signal:** Confidence std `> 0.05` (non-degenerate) or `AdaECE > 0.05` (clear miscalibration headroom); `degraded-image@0.5` drops Arm 0 accuracy by `>= 3 pp` without collapsing to random.
3. **Contamination audit:** `contamination_report.json` verified across all 5 test benchmarks (including `medxpertqa_mm_test`) with perceptual image dHash + text dedup achieving **0% post-filter residual leakage** and documented raw purge breakdown (note: `vqa_rad_train` has ~43.6% raw image overlap with `vqa_rad_test` because VQA-RAD's official splits share 315 scans, yielding ~14.3% overall raw purge and `3,377` clean train items).
4. **Immutable lock:** `baseline.json` and `baseline_predictions.jsonl` archived to both Google Drive and private HF Hub before any training begins.
- **If G1 fails:** Fix prompt/data/parser issues before launching Phase 2.

### Gate G2 — After Phase 3 Pilots (250 CU spent; protects 545 CU of Multi-Seed + 8B)
1. **RL health:** Mean reward trends upward over 400 steps; zero-advantage group fraction `< 60%`; KL divergence stays bounded (`< 0.2`); `format_ok >= 95%`.
2. **Scientific signal:** Brier-GRPO improves `AdaECE` / `Brier` / `AURC` / `Sel@80%` over Binary GRPO (which shares the exact same `include_confidence: true` prompt format) and Arm 0 without `> 2 pp` macro accuracy drop vs. Binary GRPO.
3. **Recipe lock:** Lock the winning `brier_weight`, `kl_beta`, and frontier/RFT-init configuration before committing 315 CU to Phase 4 multi-seed runs.
- **If G2 fails:** Spend contingency CU iterating on reward weighting, data mix, or curriculum rather than running 3 seeds of an underperforming recipe.

---

## 4. Canonical Google Drive + Hugging Face Hub Artifact Layout

**Rule:** Never write live Trainer checkpoints directly to Google Drive FUSE (slow random I/O and risk of corrupt partial checkpoints on disconnect). Always train to fast local SSD (`/content/work/runs/<run_id>/`) and mirror completed `checkpoint-*` directories, `train_metrics.jsonl`, and `final_adapter/` atomically to Google Drive via `--sync-dir` (`AtomicDriveSyncCallback`). Push finished adapters and locked result JSONs to a private HF Hub repo (`<user>/med-vernier-artifacts`).

```text
/content/drive/MyDrive/med-vernier/     (mirrored to <user>/med-vernier-artifacts on HF Hub)
├── env/
│   └── requirements-colab.lock         # pip freeze captured after passing Gate G0
├── data/
│   ├── hf_cache/                       # HF_HOME cache (MedXpertQA images.zip extracted once)
│   ├── train_rollouts_k8_predictions.jsonl
│   └── frontier_train_ids_k8.json      # pass@8 stratified frontier manifest (15% anchors)
├── runs/
│   └── <arm_name>/                     # e.g. grpo_brier_frontier_init_rft_sft_seed42_seed42
│       ├── config_resolved.yaml        # exact resolved hyperparameters + CLI overrides
│       ├── contamination_report.json   # dHash + text leak audit across all 5 test sets
│       ├── train_metrics.jsonl         # step-level append-only metrics
│       ├── checkpoints/
│       │   └── checkpoint-<N>/         # latest 2 checkpoints only (older pruned)
│       └── final_adapter/              # LoRA weights + processor (~80–150 MB)
└── results/
    ├── smoke/
    │   └── smoke_baseline.json         # isolated so med-vernier-table skips it
    ├── baseline.json
    ├── baseline_predictions.jsonl
    ├── <arm_name>.json
    └── <arm_name>_predictions.jsonl
```

---

## 5. Experiment Tracking (W&B + Local JSONL)

1. **Weights & Biases (`report_to: wandb`):**
   - Store `WANDB_API_KEY` (and `HF_TOKEN`) in **Colab Secrets**; notebooks `01`–`03` load them via `google.colab.userdata.get(...)` and fall back cleanly to `report_to="none"` if unset.
   - All training configs default to `report_to: wandb`.
2. **Offline-Resilient JSONL (`JsonlLoggerCallback`):**
   - Every `logging_steps` event (loss, `grad_norm`, `lr`, per-reward means/stds, `kl`, completion length, step time) is appended to `/content/work/runs/<arm_name>/train_metrics.jsonl` and atomically mirrored to `--sync-dir`, so full training curves survive even if W&B is unavailable or a runtime disconnects mid-run.

---

## 6. Colab Timeout, Disconnect & Resume Discipline

1. **Guaranteed disconnect on crash or completion:**
   - All three notebooks wrap GPU work in:
     ```python
     try:
         ...
     finally:
         drive.flush_and_unmount()
         if AUTO_DISCONNECT:
             runtime.unassign()
     ```
   - Without `try ... finally`, an unhandled OOM or network error leaves an A100 idle for up to 90 minutes (~21 CU wasted).
2. **Frequent checkpoints + automatic resume:**
   - GRPO configs set `save_steps: 25` (~10–15 min cadence) and `save_total_limit: 2`, bounding worst-case disconnect loss to ~1–3 CU.
   - Notebooks pass `--resume-from-checkpoint auto`, which discovers the highest-step `checkpoint-*` in local workdir or `--sync-dir` and resumes seamlessly.
3. **Incremental resumable evaluation:**
   - All full evaluations pass `--resume`, streaming completed `(dataset, id, sample_idx)` predictions to JSONL per batch so disconnects never lose finished items.
4. **Session hygiene & GPU decoupling:**
   - Keep each Colab session ≤ 4–6 hours (well below Colab Pro's wall-clock ceiling).
   - For A100 Hero GRPO runs (Phases 3a, 4b, 5a), set `RUN_EVAL = False` in `03_train_grpo.ipynb` so the A100 disconnects immediately after saving `final_adapter`, then run evaluations on an **L4** session (~4.7× cheaper CU/hr).
5. **Colab-safe installs & deterministic checkouts:**
   - Notebooks run `git fetch --all --tags && git checkout $GIT_REF` when `/content/med-vernier` already exists and install with verbose `pip install -e '.[gpu]'` (never `-q`, which hides PyTorch/xformers ABI mismatches).

---

## 7. Quick-Reference Phase → Notebook & Config Map

| Phase | Notebook | Primary Config / Flags |
|---|---|---|
| Phase 0 (Smoke) & Phase 1a (Baseline) | `notebooks/01_smoke_and_baseline_eval.ipynb` | `configs/base.yaml`, `RUN_SMOKE=True`, `RUN_BASELINE=True` |
| Phase 2a (`pass@8` Mining & Frontier) | `notebooks/01_smoke_and_baseline_eval.ipynb` | `RUN_PASSK_MINING=True` (`--num-samples 8 --exclude-ids-from contamination_report.json`) → `med-vernier-frontier --stratified-anchor-fraction 0.15` |
| Phase 2b & 4a (LoRA SFT / Calibrated-RFT) | `notebooks/02_train_sft.ipynb` | `configs/sft.yaml`, optional `RFT_ROLLOUTS`, `SEED ∈ {42, 137, 2025}` |
| Phase 3a & 4b (Binary / Brier / Frontier GRPO) | `notebooks/03_train_grpo.ipynb` | `configs/grpo_binary.yaml`, `configs/grpo_brier.yaml`, `configs/grpo_brier_frontier.yaml`, `SEED ∈ {42, 137, 2025}` |
| Phase 3c (Anti-Hack Bare-Brier & Log-Score Ablations) | `notebooks/03_train_grpo.ipynb` | `REWARD_MODE='bare_brier'` (`configs/grpo_bare_brier.yaml`) or `REWARD_MODE='log_score'` |
