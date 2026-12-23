# Results Audit — Section 3.1: Taxonomic Classification Performance

**Repository:** `cnn_metagenome`  
**Audit Scope:** Section 3.1 (*Taxonomic Classification Performance*: *Classification Performance on Uncorrupted Fragments* and *Computational Efficiency*)  
**Audit Mode:** Strictly read-only (zero modifications to source code, checkpoints, datasets, publication configs, or manuscript files)  
**Derived Audit Tables:**
- [section_3_1_classification_metrics.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_1_classification_metrics.csv)
- [section_3_1_computational_performance.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_1_computational_performance.csv)

**Evidence Status Legend:**
- `VERIFIED_EXECUTED`: Confirmed directly in completed, non-smoke execution artifacts (`is_smoke_test = False`, `status = COMPLETE`).
- `VERIFIED_CODE`: Confirmed in repository source code or configuration files.
- `DIVERGENT`: Confirmed discrepancy between the historical manuscript (`paper/manuscript_review.tex`) or legacy pipeline and canonical audited runs.
- `IMPLEMENTED_NOT_RUN`: Implemented in code or available on remote storage, but not executed or materialized locally for this specific slice.
- `NOT_RECOVERED`: Cannot be recovered from available artifacts without re-execution or external records.
- `NOT_APPLICABLE`: Scientifically or structurally inapplicable to the audited dataset/protocol.

---

## 1. Executive Summary

This audit consolidates all verifiable empirical results for Section 3.1 (*Taxonomic Classification Performance*) across the seven evaluated 1D-CNN configurations (five species-level models on $N = 1{,}706{,}270$ fragments across 13,683 species; two genus-level models on $N = 816{,}756$ fragments across 2,702 genera) and their GPU inference profiling.

Five findings require immediate correction before finalizing Section 3.1:

1. **Major numerical divergences in `paper/manuscript_review.tex` Table 1 (`DIVERGENT`):** The current review draft contains inflated or placeholder numbers that contradict the canonical audited run `m02-97c51b52e5344e58` (`VERIFIED_EXECUTED`, commit `9abe9f1`). Most notably:
   - `ResNet50_F` (Species, $\epsilon = 0.00$) is listed as `80.12%` Top-1 in `manuscript_review.tex`, whereas the audited checkpoint achieves **`32.86%`** (`32.8638%`, 95% CI `[32.82%, 32.91%]`), a divergence of **$-47.26$ pp**.
   - Species Top-5 accuracies in `manuscript_review.tex` are overstated by **$+5.75$ to $+14.03$ pp** across all five species models (e.g., `ResNet50` listed as `96.65%` vs audited **`90.90%`**; `ConvNeXt_Z` `82.45%` vs **`70.52%`**).
   - `ConvNeXt_T` (Species) is listed as `60.83%` Top-1 (higher than `ConvNeXt_Z` `59.18%`), whereas the audited checkpoint achieves **`58.75%`** Top-1 (slightly *below* `ConvNeXt_Z` `59.17%`), while retaining a slight advantage in Macro-F1 (`59.86%` vs `59.49%`).
   - Genus `ResNet50` is listed as `87.42%` Top-1 / `97.80%` Top-5 vs audited **`86.41%`** / **`92.55%`**.
   - Genus `ConvNeXt` historical values (`85.00%` / `92.50%` / `84.00%`) were rounded approximations; audited values are **`85.04%` Top-1**, **`92.56%` Top-5**, **`84.80%` Macro-F1**, and **`84.82%` Weighted-F1**.
2. **Complete reversal of the historical inference speed claim (`DIVERGENT`):** On the audited GPU (`NVIDIA RTX PRO 6000 Blackwell Workstation Edition`, FP32, PyTorch `2.10.0.dev20250926+cu128`, batch size 32, run `m02-prof-27d58e4c4dfb`), **1D-ConvNeXt is ~20% faster in batch latency (`4.01–4.11 ms` vs `5.07–5.09 ms`) and ~24–27% higher in throughput (`7,788–7,986 seq/s` vs `6,292–6,311 seq/s`) than 1D-ResNet50**, despite having **3.73×–6.58× more parameters** and requiring **3.47×–5.30× more peak VRAM** (`674.92 MB` vs `194.30 MB` at Species; `589.98 MB` vs `111.24 MB` at Genus). The historical claim that ResNet50 has lower latency and higher throughput is outdated on the audited hardware.
3. **Publication pipeline pointer gap for Table 2 (`DIVERGENT` / `VERIFIED_CODE`):** In `configs/publication_c06.yaml`, `T2` still points to `m02-97c51b52e5344e58/short/01/table2_profiling.csv` (which lacks `device_name`, `precision`, `pytorch_version`, and `peak_vram_mb`). Because `transform_table_2_profiling()` (`src/viral_cnn/reporting/transformations.py`, L366–367) silently falls back to `peak_vram_mb = size_mb` when `peak_vram_mb` is missing, `T2` currently reports static weight+buffer size rather than empirical peak VRAM. `T2` must be updated to `m02-prof-27d58e4c4dfb/short/01b/table2_profiling.csv` in a future non-audit commit.
4. **GFLOPs is a parameter-count heuristic, not a layer-wise FLOP profiler (`VERIFIED_CODE`):** `profile_inference_model()` computes `gflops = round((total_params * (seq_len / 256.0) * 4.0) / 1e9, 4)`. It should not be presented as an exact layer-by-layer MAC measurement.
5. **Strict scope of clean-fragment accuracy (`VERIFIED_EXECUTED`):** All seven models were evaluated on a fragment-level closed-set split where ~95.91% of sampled species test fragments share an exact 512 bp (strand-canonical) match in training (`docs/dataset_manifest.md`). Clean-fragment metrics measure closed-set fragment recognition on seen reference diversity, not genome-disjoint generalization.

---

## 2. Sources of Evidence

| Source Path | Role | Run ID / Commit | Status |
|---|---|---|---|
| `results_reproduction/runs/m02-97c51b52e5344e58/short/01/benchmark_clean_noise_summary.csv` | Canonical clean & noise classification summary (35 rows; 7 rows at $\epsilon = 0.00$) | `m02-97c51b52e5344e58` / `9abe9f1f` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-97c51b52e5344e58/short/01/c04_uncertainty.json` | Stratified fragment bootstrap 95% CIs (2,000 reps, seed 42) | `m02-97c51b52e5344e58` / `9abe9f1f` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-97c51b52e5344e58/short/01/manifest.json` | Checkpoint SHA-256 hashes, library versions, statistical scope, input shards | `m02-97c51b52e5344e58` / `9abe9f1f` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-97c51b52e5344e58/short/01/c04_completeness.json` | Cell completeness audit (`35/35` complete, `35` evidence shards) | `m02-97c51b52e5344e58` / `9abe9f1f` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-prof-27d58e4c4dfb/short/01b/table2_profiling.csv` | Canonical GPU inference & VRAM profiling (latest `01b` run, `2026-12-17`) | `m02-prof-27d58e4c4dfb` / `949031bb` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-prof-27d58e4c4dfb/short/01b/manifest.json` | Profiling configuration (`batch_size=32`, `num_warmup=5`, `num_runs=20`, `use_amp=False`) | `m02-prof-27d58e4c4dfb` / `949031bb` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-prof-d8edd00aec2d/short/01b/table2_profiling.csv` | Earlier `01b` GPU profiling run (`2026-12-13`, independent stability check) | `m02-prof-d8edd00aec2d` / `b39954ec` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/c03-20261107-03/c03-baseline-preparation/prepared/comparison_results/predictions_*_noise_00.csv` | Paired per-query clean predictions for all 5 species CNNs ($N = 273{,}660$) | `c03-20261107-03` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/c03-20261107-03/c03-baseline-preparation/prepared/preparation_manifest.json` | C03 test/train population counts, exclusions (39 no-ACGT test rows), hashes | `c03-20261107-03` | `VERIFIED_EXECUTED` |
| `src/viral_cnn/eval/metrics.py` | `compute_f1_scores` (L26–60), `compute_classification_metrics` (L63–154), `compute_paired_comparison` (L423–465) | HEAD | `VERIFIED_CODE` |
| `src/viral_cnn/eval/uncertainty.py` | `bootstrap_classification_intervals` (`c04_stratified_fragment_v1`, L11–78) | HEAD | `VERIFIED_CODE` |
| `src/viral_cnn/training/profiler.py` | `profile_inference_model` (L128–229) | HEAD | `VERIFIED_CODE` |
| `src/viral_cnn/reporting/transformations.py` | `transform_table_1_metrics` (L289–341), `transform_table_2_profiling` (L344–395) | HEAD | `VERIFIED_CODE` |
| `configs/publication_c06.yaml` | Publication item pointers `T1` (L20–64) and `T2` (L65–100) | HEAD | `VERIFIED_CODE` |
| `notebooks/reproduction/short/01b_profiling_gpu_and_vram.ipynb` | Standalone GPU/VRAM profiling notebook (Cells 1–2) | HEAD | `VERIFIED_CODE` |
| `docs/dataset_manifest.md` | Dataset provenance, split method, exact overlap audit (`95.91%` on 273,660 queries) | HEAD | `VERIFIED_EXECUTED` |
| `paper/manuscript_review.tex` | Historical v2 review manuscript Section 3.1 (L179–222) | HEAD | `DIVERGENT` |

---

## 3. Model and Checkpoint Inventory

All seven configurations evaluated in `m02-97c51b52e5344e58` (`VERIFIED_EXECUTED`) match the canonical checkpoints registered in `configs/models.yaml` and `configs/publication_c06.yaml`. Identical SHA-256 digests were used across downstream C03 (paired baselines), C09 (latent space), and C08 (composition-controlled motifs) runs for the five species models.

| Article Name | Model ID | Taxonomic Rank | Classes | Training Configuration | Checkpoint Filename | SHA-256 |
|---|---|---|---:|---|---|---|
| `ResNet50` | `resnet_clean_species` | Species | 13,683 | Supervised from scratch (clean) | `best_resnet_classifier__fast_phase4.pt` | `8512a2b69db358414418d1c221d2cb8233cb9523103973ce87cbe6bf52fae27a` |
| `ResNet50_F` | `resnet_noise_species` | Species | 13,683 | Noise-aware fine-tuning ($\epsilon=0.05$) | `finetune_noise_14.pt` | `5f716c6272d1babc5652c2b1fe880ecad5fccd9b5b8d07fa5e8b761347d043c8` |
| `ConvNeXt_Z` | `convnext_zero_species` | Species | 13,683 | Supervised from scratch (clean) | `best_convnext_phase3_restarts_v2.pt` | `6a50a4edc18006c2691e371692488b61a3034747ba7ebfe199526c5ae57b5b03` |
| `ConvNeXt_T` | `convnext_transfer_species` | Species | 13,683 | Genus-to-species transfer learning | `best_convnext_classifier_fast_phase4_2_restarts.pt` | `a2e20bd0da3f87fd4e05aff0dd12ecf2fe8b0e0e049b88315c38895f9f4f224c` |
| `ConvNeXt_F` | `convnext_noise_species` | Species | 13,683 | Transfer + noise-aware fine-tuning ($\epsilon=0.05$) | `finetune_noise_7.pt` | `6d31351a29d8285ced8ae5c2f97e9b1f639a2355a5e208910e1237187f7a0302` |
| `ResNet50` | `resnet_genus` | Genus | 2,702 | Supervised from scratch (clean) | `best_resnet_classifier__fast_phase4.pt` | `7e482ad0a1275d41f508a831d46faf911732c931579942008f7f4df9bab6327c` |
| `ConvNeXt` | `convnext_genus` | Genus | 2,702 | Supervised from scratch (clean) | `best_convnext_classifier_fast_phase4_2.pt` | `844f523bbafa3fd72b92db3eb7df8ff992db07e9273960a36790ffcb53c9a200` |

**Note on `01b` profiling checkpoints (`VERIFIED_CODE`):** In `notebooks/reproduction/short/01b_profiling_gpu_and_vram.ipynb` (Cell 2), `build_registered_model(model_name)` instantiates each model architecture directly without loading checkpoint weights (`checkpoints: {}` in `m02-prof-27d58e4c4dfb/short/01b/manifest.json`). For dense FP32 inference latency, parameter counts, and VRAM allocation, weight values do not affect execution time or memory footprint.

---

## 4. Evaluation Population

### 4.1. Species-Level Test Split (`VERIFIED_EXECUTED`)
- **Source:** `/home/mlima/workspace/cnn_kraken/processed_kraken_species_splited_parquet/test/` (256 Parquet shards, SHA-256 recorded per shard in `m02-97c51b52e5344e58/short/01/manifest.json`).
- **Total evaluated fragments:** **$N = 1{,}706{,}270$** (exact 10% stratified fragment split from 17,062,701 total fragments; `docs/dataset_manifest.md`).
- **Classes:** **13,683** declared species; **13,683** present in test (`0` absent classes; confirmed in `c04_uncertainty.json`).
- **Fragment length:** 512 bp, encoded as 4-channel A/C/G/T one-hot tensors (padding and ambiguous bases mapped to zero vectors).
- **Discarded fragments in M02:** `0` (`n_samples = 1,706,270` for all five species models). By contrast, C03 (`preparation_manifest.json`) explicitly excluded `39` test rows with missing or no-ACGT sequences (`eligible_test_rows = 1,706,231`) before stratified sampling of 20 queries/species ($N = 273{,}660$).

### 4.2. Genus-Level Test Split (`VERIFIED_EXECUTED`)
- **Total evaluated fragments:** **$N = 816{,}756$** (from 8,168,145 total genus fragments; `docs/dataset_manifest.md`).
- **Classes:** **2,702** declared genera; **2,702** present in test (`0` absent classes; confirmed in `c04_uncertainty.json`).
- **Discarded fragments in M02:** `0` (`n_samples = 816,756` for both genus models).

### 4.3. Within-Rank vs Cross-Rank Comparability (`VERIFIED_EXECUTED`)
- **Within each rank:** All five species models share the exact same $N = 1{,}706{,}270$ denominator and 13,683-class index mapping; both genus models share the exact same $N = 816{,}756$ denominator and 2,702-class index mapping.
- **Across ranks:** Species and genus splits are distinct populations with different sample counts ($1{,}706{,}270$ vs $816{,}756$) and class cardinalities ($13{,}683$ vs $2{,}702$) and must not be compared as evaluations on the same fragments.

---

## 5. Classification Performance on Uncorrupted Fragments

### 5.1. Metric Definitions and Denominators (`VERIFIED_CODE`)
Verified in `src/viral_cnn/eval/metrics.py` (`compute_f1_scores`, L26–60; `compute_classification_metrics`, L63–154):
- **Top-1 Accuracy:** Global micro-average over all $N$ test fragments: $\frac{1}{N}\sum_{i=1}^N \mathbb{I}(\hat{y}_i = y_i) \times 100$.
- **Top-5 Accuracy:** Global fraction of fragments whose true class $y_i$ appears among the five highest-logit classes: $\frac{1}{N}\sum_{i=1}^N \mathbb{I}(y_i \in \text{Top5}_i) \times 100$.
- **Per-class F1:** Computed globally from full test-split confusion counts (never averaged across batches) via the exact identity $\text{F1}_c = \frac{2\,\text{TP}_c}{\text{pred\_count}_c + \text{support}_c}$, with `zero_division = 0` when $\text{pred\_count}_c + \text{support}_c = 0$.
- **Macro-F1:** Unweighted arithmetic mean over all `num_classes` declared classes ($\frac{1}{C}\sum_{c=0}^{C-1} \text{F1}_c$). Because all declared classes are present (`13,683/13,683` species and `2,702/2,702` genera), declared-class Macro-F1 and observed-class Macro-F1 are identical.
- **Weighted-F1:** Support-weighted mean $\frac{1}{N}\sum_{c=0}^{C-1} \text{support}_c \cdot \text{F1}_c$.
- **Macro Precision / Macro Recall:** `NOT_RECOVERED` in `benchmark_clean_noise_summary.csv` and `c04_uncertainty.json` (not exported by M02; recoverable only from remote `query_evidence/*.parquet` shards).

### 5.2. Main Classification Table — Unrounded Raw Values (`VERIFIED_EXECUTED`)
Source: `results_reproduction/runs/m02-97c51b52e5344e58/short/01/c04_uncertainty.json` (`nominal_noise = 0.0`).

| Taxonomic Rank | Model | Model ID | $N$ Samples | $N$ Classes | Top-1 Acc (%) | Top-5 Acc (%) | Macro-F1 | Weighted-F1 | CE Loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Species | `ResNet50` | `resnet_clean_species` | 1,706,270 | 13,683 | 84.891606 | 90.897162 | 0.845556 | 0.845885 | 0.914089 |
| Species | `ResNet50_F` | `resnet_noise_species` | 1,706,270 | 13,683 | 32.863849 | 39.933832 | 0.334413 | 0.334536 | 5.113288 |
| Species | `ConvNeXt_Z` | `convnext_zero_species` | 1,706,270 | 13,683 | 59.173577 | 70.521488 | 0.594853 | 0.595056 | 3.026657 |
| Species | `ConvNeXt_T` | `convnext_transfer_species` | 1,706,270 | 13,683 | 58.754711 | 69.869364 | 0.598565 | 0.598732 | 3.094803 |
| Species | `ConvNeXt_F` | `convnext_noise_species` | 1,706,270 | 13,683 | 61.526370 | 71.718661 | 0.617950 | 0.618159 | 2.533193 |
| Genus | `ResNet50` | `resnet_genus` | 816,756 | 2,702 | 86.406467 | 92.554325 | 0.861719 | 0.861883 | 0.776955 |
| Genus | `ConvNeXt` | `convnext_genus` | 816,756 | 2,702 | 85.043514 | 92.564732 | 0.848032 | 0.848183 | 0.722457 |

*(Source precision confirmed against `docs/section_3_1_classification_metrics.csv`.)*

### 5.3. Manuscript-Formatted Classification Table (Percentages, 2 Decimal Places)

| Taxonomic Rank | Model | $N$ Samples | $N$ Classes | Top-1 Acc (%) | Top-5 Acc (%) | Macro-F1 (%) | Weighted-F1 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Species | `ResNet50` | 1,706,270 | 13,683 | 84.89 | 90.90 | 84.56 | 84.59 |
| Species | `ResNet50_F` | 1,706,270 | 13,683 | 32.86 | 39.93 | 33.44 | 33.45 |
| Species | `ConvNeXt_Z` | 1,706,270 | 13,683 | 59.17 | 70.52 | 59.49 | 59.51 |
| Species | `ConvNeXt_T` | 1,706,270 | 13,683 | 58.75 | 69.87 | 59.86 | 59.87 |
| Species | `ConvNeXt_F` | 1,706,270 | 13,683 | 61.53 | 71.72 | 61.80 | 61.82 |
| Genus | `ResNet50` | 816,756 | 2,702 | 86.41 | 92.55 | 86.17 | 86.19 |
| Genus | `ConvNeXt` | 816,756 | 2,702 | 85.04 | 92.56 | 84.80 | 84.82 |

---

## 6. Bootstrap Confidence Intervals

### 6.1. Bootstrap Methodology (`VERIFIED_CODE` + `VERIFIED_EXECUTED`)
Verified in `src/viral_cnn/eval/uncertainty.py` (`bootstrap_classification_intervals`, L11–78) and `m02-97c51b52e5344e58/short/01/c04_uncertainty.json`:
- **Protocol ID:** `c04_stratified_fragment_v1`.
- **Repetitions:** `2,000`.
- **Random seed:** `42` (`np.random.default_rng(42)`).
- **Confidence level:** `95%` (percentile interval: `np.quantile(draws, [0.025, 0.975])`).
- **Resampling unit and stratification:** Individual fragments resampled via multinomial draws *within each true-class stratum*, holding per-class support fixed (`strata = true_taxon_with_fixed_support`).
- **Metrics covered:** Top-1 accuracy, Top-5 accuracy, Macro-F1, and Weighted-F1.
- **Important statistical scope caveat (`VERIFIED_EXECUTED`):** As declared in `manifest.json["statistical_scope"]`, `"training_variability_estimated": false` and `"genome_identity": "unknown"`. These narrow 95% CIs ($\pm 0.04$ to $\pm 0.07$ pp) quantify **fragment-level sampling uncertainty** of a single trained checkpoint on the held-out test split; they do **not** capture training-seed variance, hyperparameter sensitivity, or genome-level clustering uncertainty.

### 6.2. Complete 95% Bootstrap Confidence Intervals ($\epsilon = 0.00$, `VERIFIED_EXECUTED`)

| Rank | Model | Top-1 Acc [95% CI] (%) | Top-5 Acc [95% CI] (%) | Macro-F1 [95% CI] (%) | Weighted-F1 [95% CI] (%) |
|---|---|---:|---:|---:|---:|
| Species | `ResNet50` | 84.89 [84.85, 84.94] | 90.90 [90.86, 90.93] | 84.56 [84.50, 84.59] | 84.59 [84.54, 84.63] |
| Species | `ResNet50_F` | 32.86 [32.82, 32.91] | 39.93 [39.89, 39.98] | 33.44 [33.36, 33.45] | 33.45 [33.37, 33.46] |
| Species | `ConvNeXt_Z` | 59.17 [59.13, 59.22] | 70.52 [70.48, 70.57] | 59.49 [59.40, 59.50] | 59.51 [59.42, 59.52] |
| Species | `ConvNeXt_T` | 58.75 [58.71, 58.80] | 69.87 [69.82, 69.91] | 59.86 [59.77, 59.87] | 59.87 [59.79, 59.88] |
| Species | `ConvNeXt_F` | 61.53 [61.48, 61.57] | 71.72 [71.67, 71.77] | 61.80 [61.71, 61.81] | 61.82 [61.73, 61.83] |
| Genus | `ResNet50` | 86.41 [86.34, 86.48] | 92.55 [92.50, 92.61] | 86.17 [86.10, 86.24] | 86.19 [86.12, 86.26] |
| Genus | `ConvNeXt` | 85.04 [84.97, 85.11] | 92.56 [92.51, 92.62] | 84.80 [84.73, 84.87] | 84.82 [84.75, 84.89] |

*Note on F1 bootstrap bias:* For species models, the point estimate of Macro-F1 sits near the upper bound of the percentile CI (e.g., `ResNet50_F`: `33.441%` vs `[33.358%, 33.449%]`), an expected finite-sample downward bias of multinomial bootstrap resampling for nonlinear ratio statistics ($\text{F1}_c$) across 13,683 strata.

---

## 7. Paired Model Comparisons

### 7.1. Full-Split Point Differences (`m02-97c51b52e5344e58`, `VERIFIED_EXECUTED`)
- **Species (`ResNet50` vs `ConvNeXt_Z`):** $+25.72$ pp Top-1 (`84.89%` vs `59.17%`), $+25.07$ pp Macro-F1.
- **Species (`ResNet50` vs `ConvNeXt_F`):** $+23.37$ pp Top-1 (`84.89%` vs `61.53%`), $+22.76$ pp Macro-F1.
- **Species (`ResNet50` vs `ResNet50_F`):** $+52.03$ pp Top-1 (`84.89%` vs `32.86%`), $+51.11$ pp Macro-F1 — demonstrating severe clean-data regression after noise-aware fine-tuning in ResNet50.
- **Species (`ConvNeXt_F` vs `ConvNeXt_Z`):** $+2.35$ pp Top-1 (`61.53%` vs `59.17%`), $+2.31$ pp Macro-F1.
- **Species (`ConvNeXt_F` vs `ConvNeXt_T`):** $+2.77$ pp Top-1 (`61.53%` vs `58.75%`), $+1.94$ pp Macro-F1.
- **Species (`ConvNeXt_Z` vs `ConvNeXt_T`):** $+0.42$ pp Top-1 (`59.17%` vs `58.75%`), but **$-0.37$ pp Macro-F1** (`59.49%` vs `59.86%`).
- **Genus (`ResNet50` vs `ConvNeXt`):** $+1.36$ pp Top-1 (`86.41%` vs `85.04%`), $+1.37$ pp Macro-F1 (`86.17%` vs `84.80%`), while **Top-5 accuracy is virtually tied** ($-0.01$ pp: `92.55%` vs `92.56%`, overlapping 95% CIs `[92.50%, 92.61%]` vs `[92.51%, 92.62%]`).

### 7.2. Paired Contingency Tables on Shared Queries (`c03-20261107-03`, $N = 273{,}660$, `VERIFIED_EXECUTED`)
Full-split per-query paired contingency tables ($N = 1{,}706{,}270$) are `IMPLEMENTED_NOT_RUN` locally because `query_evidence/*.parquet` shards reside on the remote cluster. However, exact query-aligned paired predictions are available locally for all five species CNNs on the C03 stratified clean benchmark ($N = 273{,}660$, 20 fragments per species across all 13,683 species; verified 100% `query_id` alignment):

| Model A vs Model B | $\Delta$ Acc (pp) | Both Correct | Only A Correct | Only B Correct | Both Wrong |
|---|---:|---:|---:|---:|---:|
| `ResNet50` vs `ConvNeXt_Z` | $+25.78$ | 159,675 | 72,797 | 2,261 | 38,927 |
| `ResNet50` vs `ConvNeXt_T` | $+26.17$ | 158,766 | 73,706 | 2,092 | 39,096 |
| `ResNet50` vs `ConvNeXt_F` | $+23.39$ | 166,039 | 66,433 | 2,418 | 38,770 |
| `ResNet50` vs `ResNet50_F` | $+51.97$ | 89,992 | 142,480 | 262 | 40,926 |
| `ConvNeXt_F` vs `ConvNeXt_Z` | $+2.38$ | 150,616 | 17,841 | 11,320 | 93,883 |
| `ConvNeXt_F` vs `ConvNeXt_T` | $+2.78$ | 156,040 | 12,417 | 4,818 | 100,385 |
| `ConvNeXt_Z` vs `ConvNeXt_T` | $+0.39$ | 146,813 | 15,123 | 14,045 | 97,679 |

---

## 8. Numerical Reconciliation

Comparison between `paper/manuscript_review.tex` (L181–222) and canonical audited runs (`m02-97c51b52e5344e58` for classification; `m02-prof-27d58e4c4dfb` for profiling):

| Model (Rank) | Metric | `manuscript_review.tex` | Audited Canonical | $\Delta$ (Audited $-$ Review) | Diagnosis |
|---|---|---:|---:|---:|---|
| `ResNet50` (Species) | Top-1 / Top-5 / Macro-F1 | 84.88 / 96.65 / 84.12 | **84.89 / 90.90 / 84.56** | +0.01 / **−5.75** / +0.44 pp | `DIVERGENT` (Top-5 overstated) |
| `ResNet50_F` (Species) | Top-1 / Top-5 / Macro-F1 | 80.12 / 94.30 / 79.55 | **32.86 / 39.93 / 33.44** | **−47.26 / −54.37 / −46.11** pp | `DIVERGENT` (placeholder in review.tex) |
| `ConvNeXt_Z` (Species) | Top-1 / Top-5 / Macro-F1 | 59.18 / 82.45 / 58.20 | **59.17 / 70.52 / 59.49** | −0.01 / **−11.93** / +1.29 pp | `DIVERGENT` (Top-5 overstated) |
| `ConvNeXt_T` (Species) | Top-1 / Top-5 / Macro-F1 | 60.83 / 83.90 / 59.75 | **58.75 / 69.87 / 59.86** | **−2.08 / −14.03** / +0.11 pp | `DIVERGENT` (Top-1 & Top-5 overstated) |
| `ConvNeXt_F` (Species) | Top-1 / Top-5 / Macro-F1 | 61.14 / 84.22 / 60.05 | **61.53 / 71.72 / 61.80** | +0.39 / **−12.50** / +1.75 pp | `DIVERGENT` (Top-5 overstated) |
| `ResNet50` (Genus) | Top-1 / Top-5 / Macro-F1 | 87.42 / 97.80 / 86.95 | **86.41 / 92.55 / 86.17** | **−1.01 / −5.25** / −0.78 pp | `DIVERGENT` |
| `ConvNeXt` (Genus) | Top-1 / Top-5 / Macro-F1 | 85.00 / 92.50 / 84.00 | **85.04 / 92.56 / 84.80** | +0.04 / +0.06 / +0.80 pp | `DIVERGENT` (rounded historical values) |
| `ResNet50` (Species) | Latency / Throughput | 14.5 ms / 17,650 seq/s (T2); 1.45 ms (T1) | **5.09 ms / 6,291.7 seq/s** | Incompatible hardware/protocol | `DIVERGENT` (internal T1/T2 conflict) |
| `ConvNeXt` (Species) | Latency / Throughput | 21.0 ms / 12,190 seq/s (T2); 2.10 ms (T1) | **4.05–4.11 ms / 7,788–7,898 seq/s** | Speed ranking reversed | `DIVERGENT` (ConvNeXt is faster) |

**Cross-run consistency check (`VERIFIED_EXECUTED`):** All five species Top-1 accuracies in M02 (`84.89%`, `32.86%`, `59.17%`, `58.75%`, `61.53%`) agree within $\le 0.01$ pp with the independent C09 native-head audit (`c09-20261122T165714316366`: `84.88%`, `32.86%`, `59.18%`, `58.75%`, `61.52%`) and within $\le 0.12$ pp with C03 clean predictions ($N = 273{,}660$: `84.95%`, `32.98%`, `59.17%`, `58.78%`, `61.56%`).

---

## 9. Computational Performance

### 9.1. Profiling Protocol (`VERIFIED_EXECUTED` + `VERIFIED_CODE`)
Source: `results_reproduction/runs/m02-prof-27d58e4c4dfb/short/01b/table2_profiling.csv` (commit `949031bb`, `2026-12-17T01:27:59Z`) and `src/viral_cnn/training/profiler.py` (`profile_inference_model`, L128–229).
- **Hardware:** `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (single GPU).
- **Software:** Python `3.12.9`, PyTorch `2.10.0.dev20250926+cu128`, CUDA `12.8`.
- **Precision:** `fp32` (`use_amp = False`, `torch.no_grad()`, `model.eval()`).
- **Input tensor:** Synthetic integer nucleotide tokens of shape `(32, 512)` (`batch_size = 32`, `seq_len = 512`, `dtype = torch.long`) allocated directly on GPU.
- **Timing protocol:** `5` warmup passes $\to$ `torch.cuda.synchronize()` + `torch.cuda.reset_peak_memory_stats()` $\to$ `20` synchronized forward passes timed with `time.perf_counter()`.
- **Peak VRAM:** Empirical `torch.cuda.max_memory_allocated(dev) / 1024**2` (MB).
- **Static Size (`size_mb`):** Sum of parameter and buffer bytes divided by $1024^2$.
- **Estimated GFLOPs (`VERIFIED_CODE`):** Heuristic `total_params * (seq_len / 256.0) * 4.0 / 1e9` (`profiler.py`, L175–177), **not** an empirical MAC counter.

### 9.2. Canonical GPU Profiling Table (`m02-prof-27d58e4c4dfb`, `VERIFIED_EXECUTED`)

| Rank | Model | Backbone Params | Head Params | Total Params | Static Size (MB) | Est. GFLOPs* | Peak VRAM (MB) | Batch Latency (ms, mean $\pm$ SD) | Throughput (seq/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Species | `ResNet50` | 15,955,584 | 28,036,467 | 43,992,051 | 168.02 | 0.3519 | 194.30 | 5.09 $\pm$ 0.03 | 6,291.7 |
| Species | `ResNet50_F` | 15,955,584 | 28,036,467 | 43,992,051 | 168.02 | 0.3519 | 196.18 | 5.07 $\pm$ 0.11 | 6,310.8 |
| Species | `ConvNeXt_Z` | 135,977,344 | 28,036,467 | 164,013,811 | 625.66 | 1.3121 | 674.92 | 4.06 $\pm$ 0.16 | 7,875.6 |
| Species | `ConvNeXt_T` | 135,977,344 | 28,036,467 | 164,013,811 | 625.66 | 1.3121 | 674.92 | 4.05 $\pm$ 0.06 | 7,897.8 |
| Species | `ConvNeXt_F` | 135,977,344 | 28,036,467 | 164,013,811 | 625.66 | 1.3121 | 674.92 | 4.11 $\pm$ 0.05 | 7,788.2 |
| Genus | `ResNet50` | 15,955,584 | 5,536,398 | 21,491,982 | 82.19 | 0.1719 | 111.24 | 5.08 $\pm$ 0.07 | 6,300.9 |
| Genus | `ConvNeXt` | 135,977,344 | 5,536,398 | 141,513,742 | 539.83 | 1.1321 | 589.98 | 4.01 $\pm$ 0.06 | 7,985.9 |

*\*Parameter-count heuristic (`total_params * (512 / 256) * 4 / 1e9`), not layer-wise MAC profiling.*

**Stability across independent runs (`VERIFIED_EXECUTED`):** An earlier `01b` run on the same GPU (`m02-prof-d8edd00aec2d`, `2026-12-13`) produced identical parameter counts, static sizes, and peak VRAM, and consistent latencies (`5.00–5.05 ms` ResNet50 vs `3.94–4.31 ms` ConvNeXt). The inline profiling in `m02-97c51b52e5344e58/short/01/table2_profiling.csv` also showed ConvNeXt faster than ResNet50 (`4.09–4.26 ms` vs `5.24–5.37 ms`).

**Classification head dominance (Note 31):** The 2,048-dimensional linear classification head accounts for **28,036,467 parameters** at the species level (`2,048 × 13,683 + 13,683`), representing **63.73%** of `ResNet50`'s total parameters (`43.99M`) and **17.09%** of `ConvNeXt`'s (`164.01M`). At the genus level (`2,048 × 2,702 + 2,702 = 5,536,398`), the head accounts for **25.76%** of `ResNet50` (`21.49M`) and **3.91%** of `ConvNeXt` (`141.51M`).

---

## 10. Predictive Performance and Computational Trade-offs

- **Clean accuracy vs memory footprint:** On clean 512 bp species fragments, `ResNet50` achieves the highest accuracy (`84.89%` Top-1, `84.56%` Macro-F1) with **3.73× fewer parameters** (`43.99M` vs `164.01M`) and **3.47× lower peak VRAM** (`194.30 MB` vs `674.92 MB`) than `ConvNeXt` variants.
- **Throughput vs parameter count:** On the RTX PRO 6000 Blackwell in FP32 at `batch_size = 32`, `ConvNeXt` achieves **23.8%–26.8% higher throughput** (`7,788–7,986 seq/s` vs `6,292–6,311 seq/s`) despite its larger backbone (`135.98M` vs `15.96M`), reflecting better GPU kernel utilization of ConvNeXt's depthwise/pointwise blocks relative to ResNet50's deeper sequential bottleneck stages at small batch size.
- **Confounding factors (Notes 17 and 58):** Predictive performance differences between `ResNet50` and `ConvNeXt` cannot be attributed solely to architectural inductive bias. As documented in `docs/section_2_7_methodological_audit.md`, the models were trained with distinct epoch budgets (`154` vs `95`/`117` epochs at species), dropout rates, label smoothing, optimizers/schedulers, and transfer/fine-tuning regimes.

---

## 11. Evaluation Scope and Overlap

- **Closed-set fragment split (Notes 09 and 10, `VERIFIED_EXECUTED`):** As documented in `docs/dataset_manifest.md`, the historical split partitioned individual 512 bp fragments (generated with overlapping windows and reverse complements) randomly 80/10/10 stratified by taxon (`random_state = 42`), without grouping by genome accession.
- **Measured exact overlap (`VERIFIED_EXECUTED`):** On the 273,660 C03 stratified species queries (20/species), **262,470 queries (`95.91%`)** share an exact strand-canonical 512 bp sequence with the training split, and `100%` of the 13,683 species have at least one exact match in training. Only `11,190` queries (`4.09%`) lack an exact 512 bp match, and even those may originate from overlapping windows of training genomes.
- **Interpretation boundary:** Section 3.1 must frame clean-fragment metrics strictly as **closed-set fragment classification on seen viral reference diversity**, explicitly distinguishing this from genome-disjoint generalization.

---

## 12. Historical versus Current Results

- **Historical v2 (`paper/manuscript_review.tex`):** Contained unverified or placeholder clean accuracies for `ResNet50_F` (`80.12%`), inflated Top-5 accuracies across all species models (`+5.75` to `+14.03` pp), rounded genus `ConvNeXt` figures (`85.00%`/`92.50%`/`84.00%`), an internal latency contradiction between Table 1 (`1.45`/`2.10 ms`) and Table 2 (`14.5`/`21.0 ms`), no GPU/precision/VRAM metadata, and an inverted speed ranking.
- **Current canonical reproduction (`m02-97c51b52e5344e58` + `m02-prof-27d58e4c4dfb`):** Full-split evaluations on all seven models with SHA-256 checkpoint traceability, 2,000-repetition stratified fragment bootstrap 95% CIs, and standardized GPU profiling with empirical `peak_vram_mb`, hardware, precision, and PyTorch version metadata.

---

## 13. Publication Artifact Status

| Publication Item | Current `configs/publication_c06.yaml` Source | Status | Required Action (Outside This Audit) |
|---|---|---|---|
| `T1` (Table 1) | `m02-97c51b52e5344e58/short/01/benchmark_clean_noise_summary.csv` | `VERIFIED_EXECUTED` (source canonical), **`DIVERGENT` schema** | `transform_table_1_metrics()` drops `weighted_f1`, `n_samples`, and all 95% CI bounds, and requires `latency_ms`. Update transformation or table builder to retain `weighted_f1` and 95% CIs from `c04_uncertainty.json`. |
| `T2` (Table 2) | `m02-97c51b52e5344e58/short/01/table2_profiling.csv` | **`DIVERGENT`** | Still points to `01` inline profiling, which lacks `device_name`, `precision`, `pytorch_version`, and `peak_vram_mb` (causing `transform_table_2_profiling()` L366–367 to silently copy `size_mb` into `peak_vram_mb`). Repoint `T2` to `m02-prof-27d58e4c4dfb/short/01b/table2_profiling.csv`. |

---

## 14. Reviewer Notes Resolution Matrix

| Note | Reviewer Request | Audit Resolution | Evidence Status |
|---|---|---|---|
| **30** | Numerical precision & include all 7 models (including noise-aware models on clean data & exact genus ConvNeXt) | All 7 configurations recovered at full precision (`m02-97c51b52e5344e58`); genus ConvNeXt corrected from `85.00/92.50/84.00` to `85.04/92.56/84.80` (Macro-F1) / `84.82` (Weighted-F1); `ResNet50_F` clean regression (`32.86%`) explicitly included. | `VERIFIED_EXECUTED` |
| **31** | Report GPU, precision, PyTorch version, head vs backbone parameter breakdown, and profiling conditions | Full breakdown recovered from `m02-prof-27d58e4c4dfb` (`NVIDIA RTX PRO 6000 Blackwell`, FP32, PyTorch `2.10.0.dev20250926+cu128`, batch 32, 5 warmup, 20 runs, empirical `peak_vram_mb`, explicit `backbone_params` vs `head_params`). | `VERIFIED_EXECUTED` |
| **49** | Report confidence intervals | 2,000-rep stratified fragment bootstrap 95% CIs recovered for Top-1, Top-5, Macro-F1, and Weighted-F1 for all 7 models (`c04_uncertainty.json`). | `VERIFIED_EXECUTED` |
| **51** | Report Macro-F1 alongside Weighted-F1 / accuracy | Both Macro-F1 and Weighted-F1 (plus 95% CIs) recovered globally over all declared classes (`zero_division=0`). | `VERIFIED_EXECUTED` |
| **02** | Evaluation-centered contribution | Draft frames results as a controlled empirical evaluation of trained checkpoints, without overstated novelty claims. | `VERIFIED_EXECUTED` |
| **03** | Experimental variability | Explicitly distinguishes fragment bootstrap uncertainty (`c04_stratified_fragment_v1`) from unmeasured training-seed variance (`training_variability_estimated = false`). | `VERIFIED_EXECUTED` |
| **09, 10** | Partition overlap & independence | Explicitly reports the `95.91%` exact 512 bp overlap rate (`docs/dataset_manifest.md`) and scopes claims to closed-set fragment classification. | `VERIFIED_EXECUTED` |
| **17, 58** | Training budget & configuration confounders | Explicitly notes that clean-accuracy gaps reflect combined architecture and training-regime differences (budgets, dropout, label smoothing, transfer/fine-tuning). | `VERIFIED_EXECUTED` |

---

## 15. Main Scientific Findings

1. **Clean-fragment species ranking:** On uncorrupted 512 bp species fragments ($N = 1{,}706{,}270$, 13,683 classes), standard `ResNet50` achieves the highest performance (`84.89%` Top-1, `90.90%` Top-5, `84.56%` Macro-F1), outperforming all three `ConvNeXt` species variants (`ConvNeXt_F` `61.53%`, `ConvNeXt_Z` `59.17%`, `ConvNeXt_T` `58.75%`) by `+23.37` to `+26.14` pp Top-1.
2. **Asymmetric clean-data effect of noise-aware fine-tuning:** Noise-aware fine-tuning ($\epsilon = 0.05$) caused severe clean-fragment degradation in `ResNet50_F` (`32.86%` Top-1, `−52.03` pp vs `ResNet50`), whereas `ConvNeXt_F` improved slightly over both `ConvNeXt_Z` (`+2.35` pp) and `ConvNeXt_T` (`+2.77` pp) on clean data.
3. **Near-parity at the genus level:** On genus fragments ($N = 816{,}756$, 2,702 classes), the Top-1 gap narrows to `+1.36` pp (`ResNet50` `86.41%` vs `ConvNeXt` `85.04%`), and Top-5 accuracies are statistically indistinguishable (`92.55%` vs `92.56%`).
4. **Macro-F1 closely tracks Weighted-F1:** Across all seven models, Macro-F1 and Weighted-F1 differ by $\le 0.03$ pp, reflecting relatively balanced per-class test support after stratification.
5. **Memory–latency trade-off on modern GPU:** Under standardized FP32 inference (`batch_size = 32`, RTX PRO 6000 Blackwell), `ConvNeXt` delivers ~25% higher throughput (`~7,800–7,990` vs `~6,300 seq/s`) and ~20% lower batch latency (`4.01–4.11` vs `5.07–5.09 ms`), whereas `ResNet50` uses 3.47×–5.30× less peak VRAM and 3.73×–6.58× fewer parameters.

---

## 16. Unsupported or Outdated Claims

The following statements from `paper/manuscript_review.tex` must be **removed or replaced**:
- *"ResNet50 (Noise) achieved 80.12% accuracy (94.30% Top-5, 79.55% Macro-F1) on clean fragments."* $\to$ **False/placeholder** (actual: `32.86%` / `39.93%` / `33.44%`).
- *"ResNet50 achieved 96.65% Top-5 at species and 87.42% / 97.80% at genus."* $\to$ **Outdated/overstated** (actual: `90.90%` species Top-5; `86.41%` / `92.55%` genus).
- *"Transfer learning (ConvNeXt_T) improved clean Top-1 accuracy from 59.18% to 60.83%."* $\to$ **Outdated** (actual: `ConvNeXt_T` Top-1 is `58.75%`, slightly below `ConvNeXt_Z` `59.17%`, though Macro-F1 is slightly higher: `59.86%` vs `59.49%`).
- *"ConvNeXt at genus achieved 85.00% / 92.50% / 84.00%."* $\to$ **Rounded historical approximation** (actual: `85.04%` / `92.56%` / `84.80%` Macro-F1, `84.82%` Weighted-F1).
- *"ResNet50 has 19% lower latency and 23% higher throughput than ConvNeXt (14.5 ms / 17,650 seq/s vs 21.0 ms / 12,190 seq/s)."* $\to$ **Reversed on audited hardware** (`ConvNeXt` is faster: `4.01–4.11 ms` vs `5.07–5.09 ms`).

---

## 17. Missing Information

| Item | Status | Lowest-Cost Recovery Path |
|---|---|---|
| Macro Precision & Macro Recall (M02 clean) | `NOT_RECOVERED` | Compute from remote `m02-97c51b52e5344e58/short/01/query_evidence/*_noise_0.0.parquet` shards (no model inference required). |
| Full-split ($N = 1{,}706{,}270$) paired contingency tables | `IMPLEMENTED_NOT_RUN` locally | Run `compute_paired_comparison()` over remote `query_evidence/*_noise_0.0.parquet` shards (C03 $N = 273{,}660$ paired contingency already verified locally). |
| Exact layer-wise MACs / FLOPs (e.g., `fvcore`/`thop`) | `NOT_RECOVERED` | Optional 10-second CPU script over instantiated architectures; alternatively, omit heuristic GFLOPs from Table 2 and report parameters, static size, peak VRAM, latency, and throughput. |
| AMP (FP16/BF16) and multi-batch-size latency scaling | `IMPLEMENTED_NOT_RUN` | Re-run `01b_profiling_gpu_and_vram.ipynb` with `PROFILE_USE_AMP=1` if AMP profiling is requested. |
| Training-seed variance across repeated trainings | `NOT_APPLICABLE` (single checkpoint per configuration) | Declare explicitly as a single-run limitation per Note 03. |

---

## 18. Recommended Tables and Figures

1. **Table 1 (Main Text):** Clean-fragment classification performance for all 7 models (Species $N = 1{,}706{,}270$, 13,683 classes; Genus $N = 816{,}756$, 2,702 classes), reporting Top-1 Accuracy, Top-5 Accuracy, Macro-F1, and Weighted-F1 as percentages with 2 decimal places and 95% stratified fragment bootstrap CIs (sourced from `docs/section_3_1_classification_metrics.csv`).
2. **Table 2 (Main Text):** Inference efficiency profiling for all 7 configurations on `NVIDIA RTX PRO 6000 Blackwell` (FP32, PyTorch `2.10.0.dev20250926+cu128`, batch size 32), reporting Backbone Params (M), Head Params (M), Total Params (M), Peak VRAM (MB), Batch Latency (ms, mean $\pm$ SD), and Throughput (seq/s) (sourced from `docs/section_3_1_computational_performance.csv`). Omit the heuristic `gflops` column from the main table or footnote it explicitly as a parameter-count heuristic.
3. **No new figure required for Section 3.1:** Tables 1 and 2 carry the clean-fragment and profiling results without redundancy; Figure 1 remains dedicated to noise-degradation curves in Section 3.2.

---

## 19. Proposed LaTeX Draft

```latex
\subsection{Taxonomic Classification Performance}

\subsubsection{Classification Performance on Uncorrupted Fragments}
On uncorrupted 512-bp viral fragments from the held-out species test split ($N = 1{,}706{,}270$ fragments across 13,683 species), standard \texttt{ResNet50} achieved the highest predictive performance across all metrics, reaching 84.89\% Top-1 accuracy (95\% CI: 84.85--84.94\%), 90.90\% Top-5 accuracy (90.86--90.93\%), 84.56\% Macro-F1 (84.50--84.59\%), and 84.59\% Weighted-F1 (Table~\ref{tab:clean_performance}). By contrast, all three species-level \texttt{ConvNeXt} variants scored 23.37 to 26.14 percentage points (pp) lower in Top-1 accuracy: \texttt{ConvNeXt\_Z} trained from scratch reached 59.17\% Top-1 (59.49\% Macro-F1), genus-to-species transfer (\texttt{ConvNeXt\_T}) reached 58.75\% Top-1 (59.86\% Macro-F1), and subsequent noise-aware fine-tuning (\texttt{ConvNeXt\_F}) reached 61.53\% Top-1 (61.80\% Macro-F1).

Noise-aware fine-tuning at $\epsilon = 0.05$ produced opposite clean-data effects across the two model families. Whereas \texttt{ConvNeXt\_F} gained +2.77~pp Top-1 (+1.94~pp Macro-F1) over its \texttt{ConvNeXt\_T} initialization, \texttt{ResNet50\_F} dropped by 52.03~pp to 32.86\% Top-1 accuracy (33.44\% Macro-F1, 39.93\% Top-5). Paired evaluation on the stratified C03 species subset ($N = 273{,}660$, 20 fragments per species) confirmed this asymmetry: standard \texttt{ResNet50} correctly classified 142,480 fragments missed by \texttt{ResNet50\_F}, while \texttt{ResNet50\_F} recovered only 262 fragments missed by \texttt{ResNet50}.

At the genus level ($N = 816{,}756$ fragments across 2,702 genera), the gap between architectures narrowed substantially. \texttt{ResNet50} achieved 86.41\% Top-1 accuracy (95\% CI: 86.34--86.48\%) and 86.17\% Macro-F1, compared with 85.04\% Top-1 (84.97--85.11\%) and 84.80\% Macro-F1 for \texttt{ConvNeXt} (+1.36~pp Top-1, +1.37~pp Macro-F1). Top-5 accuracy was virtually identical between the two models (92.55\% vs.\ 92.56\%, with overlapping 95\% CIs). Across all seven configurations, Macro-F1 and Weighted-F1 differed by at most 0.03~pp, reflecting balanced per-taxon support in the stratified splits.

Two scope constraints qualify these results. First, the 95\% confidence intervals come from 2,000 stratified fragment bootstrap replicates holding per-taxon support fixed; they reflect finite-sample fragment uncertainty for each evaluated checkpoint rather than training-seed variance. Second, because the training budgets, regularization schedules, and fine-tuning protocols differed across configurations, clean-accuracy differences reflect combined architectural and optimization effects. Finally, because the historical 80/10/10 partition split individual fragments rather than whole genomes---with 95.91\% of sampled species test fragments sharing an exact strand-canonical 512-bp match in training---these metrics measure closed-set fragment recognition on seen reference diversity rather than genome-disjoint generalization.

\subsubsection{Computational Efficiency}
Inference efficiency was profiled for all seven configurations on a single NVIDIA RTX PRO 6000 Blackwell Workstation Edition GPU in FP32 precision (\texttt{torch.no\_grad()}, PyTorch 2.10.0.dev20250926+cu128, CUDA 12.8) using synthetic batches of 32 sequences of length 512~bp, with 5 warmup passes followed by 20 synchronized timed forward passes (Table~\ref{tab:computational_profiling}).

Parameter counts depended strongly on both the backbone and the 2,048-dimensional linear classification head. At the species level (13,683 classes), the classification head alone contributed 28.04M parameters---accounting for 63.73\% of \texttt{ResNet50}'s 43.99M total parameters and 17.09\% of \texttt{ConvNeXt}'s 164.01M parameters. At the genus level (2,702 classes), the head shrank to 5.54M parameters, yielding 21.49M total parameters for \texttt{ResNet50} (25.76\% head) and 141.51M for \texttt{ConvNeXt} (3.91\% head). Peak allocated GPU memory followed this parameter footprint: \texttt{ResNet50} required 194.30--196.18~MB at the species level and 111.24~MB at the genus level, compared with 674.92~MB and 589.98~MB for \texttt{ConvNeXt} (3.47$\times$ and 5.30$\times$ higher, respectively).

Despite its larger parameter count and memory footprint, \texttt{ConvNeXt} executed faster per batch than \texttt{ResNet50} under standardized FP32 GPU inference. Across species variants, \texttt{ConvNeXt} averaged 4.05--4.11~ms per 32-sequence batch (7,788--7,898~seq/s) versus 5.07--5.09~ms (6,292--6,311~seq/s) for \texttt{ResNet50}, corresponding to approximately 20\% lower latency and 24--25\% higher throughput. The same pattern held at the genus level (4.01~ms and 7,986~seq/s for \texttt{ConvNeXt} vs.\ 5.08~ms and 6,301~seq/s for \texttt{ResNet50}). These timings reflect fixed-batch FP32 forward passes on the audited GPU and indicate a practical trade-off between memory efficiency (\texttt{ResNet50}) and raw batch throughput (\texttt{ConvNeXt}).
```
