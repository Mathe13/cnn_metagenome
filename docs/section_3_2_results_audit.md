# Results Audit — Section 3.2: Robustness to Sequence Corruption

**Repository:** `cnn_metagenome`  
**Audit Scope:** Section 3.2 (*Robustness to Sequence Corruption*: CNN degradation under controlled nucleotide resampling, transfer learning & noise-aware fine-tuning, paired comparison with Kraken2-flat / BLASTN / Kmer-MultinomialNB, and exact sequence overlap stratification)  
**Audit Mode:** Strictly read-only on source code, checkpoints, datasets, publication configs, and manuscript files  
**Derived Audit Tables:**
- [section_3_2_cnn_robustness.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_2_cnn_robustness.csv) (35 rows: 7 M02 models $\times$ 5 noise levels)
- [section_3_2_baseline_comparison.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_2_baseline_comparison.csv) (40 rows: all 8 C03 methods $\times$ 5 noise levels, 40/40 `COMPLETE`)
- [section_3_2_paired_comparisons.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_2_paired_comparisons.csv) (95 rows: paired discordance & 2,000-rep species-cluster bootstrap 95% CIs)
- [section_3_2_overlap_audit.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_2_overlap_audit.csv) (reconciliation of `95.94%`, `95.91%`, and `95.89%`)
- [section_3_2_overlap_stratified_performance.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_2_overlap_stratified_performance.csv) (120 rows: all 40 C03 evaluations $\times$ 3 overlap strata)

**Evidence Status Legend:** `VERIFIED_EXECUTED` | `VERIFIED_CODE` | `DIVERGENT` | `IMPLEMENTED_NOT_RUN` | `NOT_RECOVERED` | `NOT_APPLICABLE`.

---

## 1. Executive Summary

This audit consolidates all verifiable empirical evidence for Section 3.2 from two canonical, non-smoke protocols: **M02** (`m02-97c51b52e5344e58`, full test splits: $N=1{,}706{,}270$ species, $N=816{,}756$ genus) for full-split CNN robustness, and **C03** (`c03-20261107-03`, stratified paired sample: $N=273{,}660$ queries, 20 per species across 13,683 species) for controlled comparison against `Kraken2-flat`, `BLASTN`, and `Kmer-MultinomialNB` plus exact sequence overlap stratification.

Six primary findings govern the rewrite of Section 3.2:

1. **Conventional taxonomic classifiers decisively outperform all five 1D-CNN variants at every noise level (`VERIFIED_EXECUTED`, Note 05):** On the paired C03 benchmark ($N=273{,}660$) built exclusively from the CNN `train` split (13,649,826 fragments), **`BLASTN` achieves `95.81%` at $\epsilon=0.00$ and `95.44%` at $\epsilon=0.15$** (`-0.37` pp total drop, `99.94%–99.97%` coverage), and **`Kraken2-flat` achieves `89.73%` at $\epsilon=0.00$ and `57.31%` at $\epsilon=0.15$** (with coverage falling from `90.33%` to `59.16%`, while conditional accuracy among classified reads stays `~96.9%`). The most robust CNN (`ConvNeXt_F`) reaches `61.56%` at $\epsilon=0.00$ and `15.52%` at $\epsilon=0.15$ (`-79.91` pp vs `BLASTN`, 95% CI `[-80.30, -79.54]`; `-41.79` pp vs `Kraken2-flat`, 95% CI `[-42.25, -41.35]`). Any claim that 1D-CNNs are more robust to sequence corruption than `Kraken2` or `BLASTN` is **refuted** by the controlled C03 benchmark.
2. **Simple $k$-mer Naive Bayes beats all five CNNs at $\epsilon \in \{0.02, 0.05\}$, but `ConvNeXt_F` overtakes it at high noise ($\epsilon \ge 0.10$, `VERIFIED_EXECUTED`, 5/5 levels):** `Kmer-MultinomialNB` (`k=6`, `alpha=1.0`, `scikit-learn 1.7.2`, `100%` coverage) achieves **`68.62%`** ($\epsilon=0.00$), **`63.63%`** ($\epsilon=0.02$), **`51.53%`** ($\epsilon=0.05$), **`22.49%`** ($\epsilon=0.10$), and **`7.51%`** ($\epsilon=0.15$). It outperforms every CNN at $\epsilon=0.02$ (`+7.91` pp vs `ConvNeXt_F`) and $\epsilon=0.05$ (`+5.34` pp vs `ConvNeXt_F`), and outperforms all five CNNs on `no_exact_overlap` at $\epsilon \le 0.05$ (`63.54%`, `58.79%`, `47.20%`). At severe corruption, however, `ConvNeXt_F` overtakes `Kmer-MultinomialNB` by **`+7.21` pp** at $\epsilon=0.10$ (`29.69%` vs `22.49%`, 95% CI `[+6.64, +7.76]`) and **`+8.01` pp** at $\epsilon=0.15$ (`15.52%` vs `7.51%`, 95% CI `[+7.59, +8.43]`).
3. **Abrupt collapse of clean-trained `ResNet50` is confirmed, but `manuscript_review.tex` Table 3 values are `DIVERGENT` (Note 32):** On M02 ($N=1{,}706{,}270$), `ResNet50` drops from **`84.89%`** ($\epsilon=0.00$) to **`44.47%`** at $\epsilon=0.02$ (**$-40.42$ pp** from ~1.50% effective base changes, ~7.7 bases/fragment), **`13.94%`** at $\epsilon=0.05$, **`2.11%`** at $\epsilon=0.10$, and **`0.53%`** at $\epsilon=0.15$. `manuscript_review.tex` Table 3 falsely reported `68.32% / 44.14% / 11.22% / 0.30%` for `ResNet50`, `80.12% / 71.45% / 56.78% / 24.31% / 3.87%` for `ResNet50_F` (actual: **`32.86% / 27.59% / 19.90% / 9.66% / 4.04%`**), and `17.38%` for `ConvNeXt_F` at $\epsilon=0.15$ (actual: **`15.53%`**).
4. **Within the CNN family, `ConvNeXt_F` is consistently most robust under corruption (`VERIFIED_EXECUTED`):** `ConvNeXt_Z` overtakes clean `ResNet50` at $\epsilon=0.02$ (`47.96%` vs `44.47%`); transfer learning (`ConvNeXt_T`) improves corrupted accuracy over `ConvNeXt_Z` at every $\epsilon > 0$ (`+3.46` to `+9.34` pp); and noise-aware fine-tuning (`ConvNeXt_F`) improves further over `ConvNeXt_T` at all five levels (`+2.77` to `+8.80` pp, reaching `15.53%` Top-1 and `16.92%` Macro-F1 at $\epsilon=0.15$, normalized AUC `38.16%`).
5. **Exact sequence overlap reconciliation (`95.94%` vs `95.91%` vs `95.89%`, Notes 09 & 10):** Canonical C03 `exact_overlap.csv` (`c03-20261107-03`) measures **`262,544 / 273,660 = 95.9380%`** (`95.94%`) exact strand-canonical 512 bp matches in training (`11,116` unmatched = `4.0620%`, covering `7,690` of `13,683` species). `95.91%` (`262,470 / 273,660`) comes from the historical notebook (`docs/dataset_manifest.md`), and `95.89%` is an unattributed rounded summary in earlier prose.
6. **Overlap-stratified gap exposes `ResNet50`'s heavy dependence on exact matches (`VERIFIED_EXECUTED`):** At $\epsilon=0.00$, clean `ResNet50` drops by **`-25.35` pp** between `exact_overlap` (`85.98%`) and `no_exact_overlap` (`60.62%`), versus only `-5.33` to `-5.66` pp for ConvNeXt variants and `-1.42` pp for `ResNet50_F`. Even in `no_exact_overlap`, `Kraken2-flat` (`86.60%` $\to$ `55.04%`) and `BLASTN` (`84.63%` $\to$ `84.66%`) remain far above all CNNs.

---

## 2. Sources of Evidence

| Source Path | Role | Run ID / Commit | Status |
|---|---|---|---|
| `results_reproduction/runs/m02-97c51b52e5344e58/short/01/benchmark_clean_noise_summary.csv` | Full-split CNN robustness (35 cells: 7 models $\times$ 5 $\epsilon$) | `m02-97c51b52e5344e58` / `9abe9f1f` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-97c51b52e5344e58/short/01/c04_uncertainty.json` | 2,000-rep stratified fragment bootstrap 95% CIs (all 35 cells) | `m02-97c51b52e5344e58` / `9abe9f1f` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-97c51b52e5344e58/short/01/c04_completeness.json` | 35/35 complete cell verification | `m02-97c51b52e5344e58` / `9abe9f1f` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/c03-20261107-03/c03-baseline-preparation/prepared/preparation_manifest.json` | C03 query sampling, train export (13,649,826), exclusions (39 no-ACGT test) | `c03-20261107-03` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/c03-20261107-03/c03-baseline-preparation/prepared/query_manifest_noise_{00,02,05,10,15}.json` | Observed eligible positions (`83,758,777`), changed bases, SHA-256 hashes | `c03-20261107-03` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/c03-20261107-03/c03-baseline-preparation/prepared/exact_overlap.csv` | Per-query strand-canonical exact overlap audit ($N=273{,}660$) | `c03-20261107-03` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/c03-20261107-03/c03-baseline-preparation/prepared/comparison_results/predictions_*.csv` & `manifest_*.json` | Per-query predictions & manifests for 5 CNNs, Kraken2-flat, BLASTN, and Kmer-MultinomialNB (all 5 $\epsilon$, 40/40 `COMPLETE`) | `c03-20261107-03` | `VERIFIED_EXECUTED` (40/40 cells) |
| `configs/baseline_c03.yaml` | C03 baseline protocol parameters | HEAD | `VERIFIED_CODE` |
| `configs/publication_c06.yaml` | Publication pointers (`T3` and `F1` currently unset `''`) | HEAD | `VERIFIED_CODE` |
| `src/viral_cnn/baselines/{paired,overlap,kmer_baseline}.py` | Metric definitions, species-cluster bootstrap, overlap hashing, k-mer models | HEAD | `VERIFIED_CODE` |
| `docs/dataset_manifest.md`, `docs/genome_split_feasibility.md`, `docs/section_2_6_methodological_audit.md` | Historical overlap (`95.91%`), genome-split feasibility, corruption operator audit | HEAD | `VERIFIED_EXECUTED` |
| `paper/manuscript_review.tex` (L224–257) | Historical v2 Section 3.2 & Table 3 | HEAD | `DIVERGENT` |

---

## 3. Experimental Protocol Reconciliation

| Protocol | Run ID | Models / Methods | Taxonomic Rank | Population ($N$) | Noise Levels ($\epsilon$) | Corruption Operator | Execution Status | Publication Eligibility |
|---|---|---|---|---:|---|---|---|---|
| **M02** (`m02_benchmark_audit_v1`) | `m02-97c51b52e5344e58` | 5 Species CNNs + 2 Genus CNNs | Species & Genus | 1,706,270 (Sp) / 816,756 (Gen) | 0.00, 0.02, 0.05, 0.10, 0.15 | Uniform A/C/G/T resampling incl. original (`3ε/4`); preserves non-ACGT | `COMPLETE` (35/35, non-smoke) | **Canonical** for full-split CNN robustness |
| **C03** (`c03_paired_v1`) | `c03-20261107-03` | 5 Species CNNs + `Kraken2-flat` + `BLASTN` + `Kmer-MultinomialNB` | Species | 273,660 (20/species, 13,683 sp) | 0.00, 0.02, 0.05, 0.10, 0.15 (all 8 methods) | `resample_including_original_v1` (`3ε/4`), persisted per-query CSV/FASTA | `COMPLETE` (40/40, non-smoke) | **Canonical** for paired CNN vs baseline comparison & overlap stratification |
| **Historical v2** (`manuscript_review.tex`) | Unlinked legacy notebooks | 5 Species CNNs | Species | 1,706,270 (declared) | 0.00–0.15 | Legacy/mixed (divergent values) | Historical snapshot | **Ineligible** (`DIVERGENT`) |

M02 and C03 evaluate distinct populations ($1{,}706{,}270$ vs $273{,}660$ fragments) and must never be combined into a single direct quantitative comparison. Within C03, all five species CNNs match M02 full-split accuracies within $\le 0.12$ pp across all noise levels, confirming representativeness of the 20/species stratified sample.

---

## 4. Model and Checkpoint Inventory

All five species checkpoints in M02 (`m02-97c51b52e5344e58`) and C03 (`c03-20261107-03`) are **bit-for-bit identical** (verified SHA-256 digests in both manifests) and match Sections 3.1, C09 (latent space), and C08 (motifs):

| Model | Rank | Model ID | Checkpoint | SHA-256 | M02 | C03 |
|---|---|---|---|---|---|---|
| `ResNet50` | Species | `resnet_clean_species` | `best_resnet_classifier__fast_phase4.pt` | `8512a2b69db358414418d1c221d2cb8233cb9523103973ce87cbe6bf52fae27a` | Yes | Yes |
| `ResNet50_F` | Species | `resnet_noise_species` | `finetune_noise_14.pt` | `5f716c6272d1babc5652c2b1fe880ecad5fccd9b5b8d07fa5e8b761347d043c8` | Yes | Yes |
| `ConvNeXt_Z` | Species | `convnext_zero_species` | `best_convnext_phase3_restarts_v2.pt` | `6a50a4edc18006c2691e371692488b61a3034747ba7ebfe199526c5ae57b5b03` | Yes | Yes |
| `ConvNeXt_T` | Species | `convnext_transfer_species` | `best_convnext_classifier_fast_phase4_2_restarts.pt` | `a2e20bd0da3f87fd4e05aff0dd12ecf2fe8b0e0e049b88315c38895f9f4f224c` | Yes | Yes |
| `ConvNeXt_F` | Species | `convnext_noise_species` | `finetune_noise_7.pt` | `6d31351a29d8285ced8ae5c2f97e9b1f639a2355a5e208910e1237187f7a0302` | Yes | Yes |
| `ResNet50` | Genus | `resnet_genus` | `best_resnet_classifier__fast_phase4.pt` | `7e482ad0a1275d41f508a831d46faf911732c931579942008f7f4df9bab6327c` | Yes | No |
| `ConvNeXt` | Genus | `convnext_genus` | `best_convnext_classifier_fast_phase4_2.pt` | `844f523bbafa3fd72b92db3eb7df8ff992db07e9273960a36790ffcb53c9a200` | Yes | No |

---

## 5. Corruption Protocol

Verified from `query_manifest_noise_*.json` (`c03-20261107-03`), `m02-97c51b52e5344e58/short/01/manifest.json`, and `docs/section_2_6_methodological_audit.md` (`VERIFIED_EXECUTED`):

- **Operator (`resample_including_original_v1`):** Each eligible canonical A/C/G/T position is independently selected via Bernoulli($\epsilon$) and resampled uniformly from `{A, C, G, T}` (including the original base with probability $1/4$). Padding and non-ACGT ambiguous bases are **preserved** (never selected). Sequence length (512 bp) is unchanged.
- **Expected effective change rate (canonical positions):** $r_{\text{eff}} = 0.75\,\epsilon$.
- **Independent realizations (Note 33, `VERIFIED_EXECUTED`):** Both M02 (`"noise_realizations_per_rate": 1` in `manifest.json["statistical_scope"]`) and C03 execute **1 corruption realization per noise level $\epsilon$**. In C03, per-query seeds are derived deterministically via `sha256(seed:noise_rate:query_id)` (first 64 bits, `numpy.default_rng`, base `seed = 42`), producing independent masks across `(query_id, noise_rate)` pairs, and the resulting corrupted sequences are **persisted** (`queries_noise_*.csv` / `.fasta`) and shared identically across all methods.

| Nominal $\epsilon$ | Expected $r_{\text{eff}}$ ($0.75\epsilon$) | C03 Eligible Bases | C03 Observed Changed Bases | C03 Observed $r_{\text{eff}}$ | Protocol |
|---:|---:|---:|---:|---:|---|
| 0.00 | 0.000000 | 83,758,777 | 0 | 0.00000000 | `c03_paired_v1` |
| 0.02 | 0.015000 | 83,758,777 | 1,256,559 | 0.01500212 | `c03_paired_v1` |
| 0.05 | 0.037500 | 83,758,777 | 3,141,455 | 0.03750598 | `c03_paired_v1` |
| 0.10 | 0.075000 | 83,758,777 | 6,279,381 | 0.07496983 | `c03_paired_v1` |
| 0.15 | 0.112500 | 83,758,777 | 9,424,699 | 0.11252193 | `c03_paired_v1` |

*(Note: 83,758,777 eligible canonical bases across 273,660 fragments = mean `306.07` canonical A/C/G/T bases per 512-bp padded fragment; at $\epsilon=0.02$, this corresponds to a mean of `4.59` observed changed bases per fragment on C03, or `7.68` on an unpadded 512-bp fragment.)*

---

## 6. Full-Split CNN Robustness

Source: `m02-97c51b52e5344e58` (`docs/section_3_2_cnn_robustness.csv`, `VERIFIED_EXECUTED`). Species: $N = 1{,}706{,}270$ (13,683 classes); Genus: $N = 816{,}756$ (2,702 classes).

### 6.1. Top-1 Accuracy and Macro-F1 Across Noise Levels (%, 2 Decimal Places)

| Rank | Model | Metric | $\epsilon=0.00$ | $\epsilon=0.02$ | $\epsilon=0.05$ | $\epsilon=0.10$ | $\epsilon=0.15$ | Norm. AUC ($\epsilon$) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Species | `ResNet50` | Top-1 | 84.89 | 44.47 | 13.94 | 2.11 | 0.53 | 17.58 |
| Species | `ResNet50` | Macro-F1 | 84.56 | 48.97 | 18.58 | 2.92 | 0.63 | 19.83 |
| Species | `ResNet50_F` | Top-1 | 32.86 | 27.59 | 19.90 | 9.66 | 4.04 | 15.99 |
| Species | `ResNet50_F` | Macro-F1 | 33.44 | 28.44 | 20.98 | 10.34 | 4.11 | 16.69 |
| Species | `ConvNeXt_Z` | Top-1 | 59.17 | 47.96 | 31.42 | 11.51 | 3.46 | 24.73 |
| Species | `ConvNeXt_Z` | Macro-F1 | 59.49 | 49.35 | 33.97 | 13.05 | 3.53 | 26.19 |
| Species | `ConvNeXt_T` | Top-1 | 58.75 | 51.42 | 39.61 | 20.85 | 8.73 | 31.46 |
| Species | `ConvNeXt_T` | Macro-F1 | 59.86 | 53.22 | 42.35 | 23.40 | 9.41 | 33.52 |
| Species | `ConvNeXt_F` | Top-1 | 61.53 | 55.64 | 46.16 | 29.65 | 15.53 | 38.16 |
| Species | `ConvNeXt_F` | Macro-F1 | 61.79 | 56.25 | 47.46 | 31.65 | 16.92 | 39.52 |
| Genus | `ResNet50` | Top-1 | 86.41 | 50.15 | 19.85 | 5.25 | 2.22 | 21.53 |
| Genus | `ResNet50` | Macro-F1 | 86.17 | 52.84 | 23.39 | 5.93 | 2.28 | 23.15 |
| Genus | `ConvNeXt` | Top-1 | 85.04 | 68.68 | 48.11 | 22.78 | 10.07 | 39.22 |
| Genus | `ConvNeXt` | Macro-F1 | 84.80 | 68.91 | 50.12 | 26.05 | 11.66 | 41.13 |

*(Normalized AUC is trapezoidal integration over the 5 discrete $\epsilon$ levels divided by $0.15$; complementary summary only — exact raw values, Top-5, Weighted-F1, and 95% CIs are in `docs/section_3_2_cnn_robustness.csv`.)*

### 6.2. Absolute Drop (pp) and Relative Retention (%) at Key Levels

| Rank | Model | $\epsilon=0.02$ Drop / Ret. | $\epsilon=0.05$ Drop / Ret. | $\epsilon=0.10$ Drop / Ret. | $\epsilon=0.15$ Drop / Ret. |
|---|---|---:|---:|---:|---:|
| Species | `ResNet50` | −40.42 pp / 52.39% | −70.95 pp / 16.42% | −82.78 pp / 2.49% | −84.36 pp / 0.63% |
| Species | `ResNet50_F` | −5.27 pp / 83.95% | −12.96 pp / 60.56% | −23.21 pp / 29.39% | −28.83 pp / 12.28% |
| Species | `ConvNeXt_Z` | −11.21 pp / 81.05% | −27.76 pp / 53.09% | −47.66 pp / 19.45% | −55.71 pp / 5.85% |
| Species | `ConvNeXt_T` | −7.33 pp / 87.52% | −19.14 pp / 67.42% | −37.90 pp / 35.49% | −50.03 pp / 14.86% |
| Species | `ConvNeXt_F` | −5.88 pp / 90.44% | −15.36 pp / 75.03% | −31.87 pp / 48.20% | −45.99 pp / 25.24% |
| Genus | `ResNet50` | −36.26 pp / 58.04% | −66.55 pp / 22.98% | −81.16 pp / 6.07% | −84.19 pp / 2.57% |
| Genus | `ConvNeXt` | −16.36 pp / 80.76% | −36.94 pp / 56.57% | −62.26 pp / 26.79% | −74.98 pp / 11.84% |

**Clean-trained collapse & ranking inversions (Note 32):** Clean `ResNet50` suffers the steepest initial drop at $\epsilon=0.02$ (`-40.42` pp at Species, `-36.26` pp at Genus). **`ConvNeXt_Z` overtakes clean `ResNet50` immediately at $\epsilon=0.02$** (`47.96%` vs `44.47%`), and genus `ConvNeXt` overtakes genus `ResNet50` at $\epsilon=0.02$ (`68.68%` vs `50.15%`, `+18.53` pp).

---

## 7. Transfer Learning and Noise-Aware Fine-Tuning

- **Genus-to-species transfer (`ConvNeXt_T` vs `ConvNeXt_Z`, M02):** Slight Top-1 deficit on clean data (`-0.42` pp: `58.75%` vs `59.17%`, though `+0.37` pp Macro-F1), followed by **consistent gains at every corrupted level**: `+3.46` pp ($\epsilon=0.02$), `+8.19` pp ($\epsilon=0.05$), `+9.34` pp ($\epsilon=0.10$), and `+5.27` pp ($\epsilon=0.15$), raising normalized AUC from `24.73%` to `31.46%`.
- **Noise-aware fine-tuning in ConvNeXt (`ConvNeXt_F` vs `ConvNeXt_T`, M02):** Confirmed initialized from `ConvNeXt_T` (`docs/section_2_7_methodological_audit.md`). Improves at **all five levels**, including clean data: `+2.77` pp ($\epsilon=0.00$), `+4.22` pp ($\epsilon=0.02$), `+6.55` pp ($\epsilon=0.05$), `+8.80` pp ($\epsilon=0.10$), and `+6.80` pp ($\epsilon=0.15$), raising normalized AUC to `38.16%`.
- **Noise-aware fine-tuning in ResNet50 (`ResNet50_F` vs `ResNet50`, M02):** Severe clean-data cost (`-52.03` pp: `32.86%` vs `84.89%`) and still behind at $\epsilon=0.02$ (`-16.88` pp: `27.59%` vs `44.47%`); overtakes clean `ResNet50` only at $\epsilon \ge 0.05$ (`+5.96` pp at `0.05`, `+7.54` pp at `0.10`, `+3.50` pp at `0.15`), while remaining far below `ConvNeXt_F` (`4.04%` vs `15.53%` at $\epsilon=0.15$).
- **Training vs evaluation corruption operator (`VERIFIED_CODE` / `DIVERGENT`):** As established in `docs/section_2_6_methodological_audit.md`, historical noise-aware fine-tuning at nominal $\epsilon=0.05$ applied resampling to positions that could include padding tokens, whereas M02/C03 evaluation preserves non-ACGT/padding positions. Therefore, $\epsilon=0.05$ at test time shares the **same nominal corruption level** as fine-tuning, not an identical corruption operator.

---

## 8. Statistical Uncertainty

- **M02 (`c04_uncertainty.json`, `c04_completeness.json`, `VERIFIED_EXECUTED`):** All `35/35` cells complete; `2,000` stratified fragment bootstrap replicates (`seed=42`, `95%` percentile CIs, `strata = true_taxon_with_fixed_support`) for Top-1, Top-5, Macro-F1, and Weighted-F1. Half-widths are narrow ($\pm 0.01$ to $\pm 0.08$ pp) due to large $N$. Full CIs for all 35 cells are exported in `docs/section_3_2_cnn_robustness.csv`.
- **C03 (`paired.py`, `VERIFIED_EXECUTED`):** Individual accuracies use closed-form Wilson 95% CIs; paired differences use **2,000-repetition species-cluster bootstrap** (`seed=42`, resampling the 13,683 species with replacement) preserving per-query alignment (`docs/section_3_2_paired_comparisons.csv`).
- **Scope constraint (Notes 03 & 33):** Neither M02 nor C03 CIs estimate training-seed variance (`training_variability_estimated = false`) or variance across multiple independent corruption realizations (`noise_realizations_per_rate = 1`).

---

## 9. Baseline Inventory

| Baseline | Version / Config | Reference / Training Population | Query Population ($N$) | Noise Levels Completed | Execution Status |
|---|---|---|---|---|---|
| `Kraken2-flat` | `Kraken 2.17.1`, `--confidence 0.0`, 16 threads, flat 13,683-species taxonomy | CNN `train` split (`13,649,826` fragments) | 273,660 (20/species) | 0.00, 0.02, 0.05, 0.10, 0.15 | `VERIFIED_EXECUTED` (`COMPLETE`, 5/5) |
| `BLASTN` | `blastn 2.17.0+`, `-task blastn`, `-evalue 1e-5`, `-dust yes`, `-max_target_seqs 100`, `-max_hsps 1`, 16 threads | CNN `train` split (`13,649,826` fragments) | 273,660 (20/species) | 0.00, 0.02, 0.05, 0.10, 0.15 | `VERIFIED_EXECUTED` (`COMPLETE`, 5/5) |
| `Kmer-MultinomialNB` | `scikit-learn 1.7.2`, `k=6`, `alpha=1.0`, `seed=42`, `batch_size=16384` | CNN `train` split (`13,649,826` fragments) | 273,660 (20/species) | 0.00, 0.02, 0.05, 0.10, 0.15 | `VERIFIED_EXECUTED` (`COMPLETE`, 5/5) |
| `KmerCentroidClassifier` | `src/viral_cnn/baselines/kmer_baseline.py` (`k=6`, cosine centroids) | Not run on C03 | — | None | `IMPLEMENTED_NOT_RUN` |
| `Kmer-LogisticRegression` | Alias in `overlap.py` (`KMER_METHOD_ALIASES`) | Not run on C03 | — | None | `IMPLEMENTED_NOT_RUN` |

---

## 10. Baseline Reference Construction

| Method | Reference Source | Training Split Used | Reference Records | Covered Classes | Test Sequences Explicitly Included? |
|---|---|---|---:|---:|---|
| 5 Species CNNs | `processed_kraken_species_splited_parquet/train` | Yes (exact CNN train split) | 13,650,160 (raw) | 13,683 | No (but 95.94% exact fragment overlap exists) |
| `Kraken2-flat` | `references/kraken_db` built from exported train split | Yes (`source_reference_sha256: 6a09ea59...`) | 13,649,826 (334 no-ACGT excluded) | 13,683 | No (same train split as CNNs) |
| `BLASTN` | `references/blast_db/train` built from exported train split | Yes (`source_reference_sha256: 6a09ea59...`) | 13,649,826 | 13,683 | No (same train split as CNNs) |
| `Kmer-MultinomialNB` | Fitted directly on `train` Parquet split (`Kmer-MultinomialNB_k6.pkl`) | Yes (`source_reference_sha256: 6a09ea59...`) | 13,649,826 | 13,683 | No (same train split as CNNs) |

**Critical methodological distinction:** Unlike the full biological Kraken2 taxonomy (which uses LCA assignment across internal nodes), `Kraken2-flat` uses a **flat artificial taxonomy** where all 13,683 species are terminal leaves directly under the root (`taxid 1`), with unclassified (`U`) or root (`1`) mapped to `-1` (abstention). It serves as a **controlled closed-set baseline** on the identical training reference set, not a general metagenomic Kraken2 evaluation. For `BLASTN`, Top-1 is the highest-scoring hit (`-max_hsps 1`, `-max_target_seqs 100`), queries with no hit above `evalue 1e-5` abstain (`-1`), and `top1..top5` columns record ranked candidate species labels.

---

## 11. Paired C03 Query Population

- **Canonical C03 population (`c03-20261107-03`, `VERIFIED_EXECUTED`):** `273,660` queries (`20` per species across all `13,683` species), sampled deterministically (`seed=42`) from `1,706,231` eligible test rows (`39` rows excluded for missing/no-ACGT sequence). (Not the older historical `68,415`-query / 5-per-species subset.)
- **Query alignment audit (`VERIFIED_EXECUTED`):** Programmatically asserted across all `40` completed `predictions_*.csv` files that `query_id` and `label` arrays are **100% identical in order and content** to `exact_overlap.csv` (`query_ids_sha256: a1ff6374e208583cfe4425f49834dc3aec5b0c99a6b514f4f59cdb0004445648`), and all methods at a given $\epsilon$ share the exact same `query_manifest_noise_*.json` SHA-256.
- **Common evaluation population:** All 8 methods (5 CNNs + `Kraken2-flat` + `BLASTN` + `Kmer-MultinomialNB`) are compared on the exact same `273,660` queries across all 5 $\epsilon$ levels (`40/40` cells complete).

---

## 12. Baseline Performance

Source: `docs/section_3_2_baseline_comparison.csv` (`c03-20261107-03`, $N = 273{,}660$, 13,683 species, `VERIFIED_EXECUTED`). Abstentions (`-1`) are counted as incorrect in Overall Accuracy and excluded from creating a fake class in Macro-F1 (`src/viral_cnn/baselines/paired.py`).

| Method | Metric | $\epsilon=0.00$ | $\epsilon=0.02$ | $\epsilon=0.05$ | $\epsilon=0.10$ | $\epsilon=0.15$ |
|---|---|---:|---:|---:|---:|---:|
| **`BLASTN`** | Overall Acc / Macro-F1 (%) | **95.81 / 95.85** | **95.77 / 95.81** | **95.70 / 95.74** | **95.60 / 95.64** | **95.44 / 95.49** |
| `BLASTN` | Coverage / Cond. Acc (%) | 99.97 / 95.84 | 99.97 / 95.80 | 99.97 / 95.73 | 99.96 / 95.64 | 99.94 / 95.50 |
| **`Kraken2-flat`** | Overall Acc / Macro-F1 (%) | **89.73 / 92.22** | **89.04 / 91.36** | **87.20 / 89.73** | **78.75 / 84.00** | **57.31 / 68.89** |
| `Kraken2-flat` | Coverage / Cond. Acc (%) | 90.33 / 99.34 | 90.36 / 98.54 | 89.12 / 97.85 | 80.91 / 97.33 | 59.16 / 96.88 |
| **`Kmer-MultinomialNB`** | Overall Acc / Macro-F1 (%) | **68.62 / 68.90** | **63.63 / 64.65** | **51.53 / 54.98** | **22.49 / 27.33** | **7.51 / 8.54** |
| `ResNet50` | Overall Acc / Macro-F1 (%) | 84.95 / 84.60 | 44.39 / 48.67 | 13.94 / 18.29 | 2.11 / 2.83 | 0.53 / 0.61 |
| `ResNet50_F` | Overall Acc / Macro-F1 (%) | 32.98 / 33.36 | 27.67 / 28.31 | 19.90 / 20.75 | 9.57 / 10.07 | 4.03 / 3.96 |
| `ConvNeXt_Z` | Overall Acc / Macro-F1 (%) | 59.17 / 59.31 | 48.01 / 49.18 | 31.54 / 33.77 | 11.51 / 12.82 | 3.46 / 3.46 |
| `ConvNeXt_T` | Overall Acc / Macro-F1 (%) | 58.78 / 59.69 | 51.48 / 53.05 | 39.60 / 42.00 | 20.82 / 23.03 | 8.69 / 9.20 |
| `ConvNeXt_F` | Overall Acc / Macro-F1 (%) | 61.56 / 61.65 | 55.72 / 56.14 | 46.19 / 47.23 | 29.69 / 31.38 | 15.52 / 16.66 |

*(Coverage is `100.00%` for all five CNNs and `Kmer-MultinomialNB`.)*

---

## 13. Paired Statistical Comparisons

Source: `docs/section_3_2_paired_comparisons.csv` (`c03-20261107-03`, $N = 273{,}660$, 13,683 species, 2,000-rep species-cluster bootstrap, `seed=42`, `VERIFIED_EXECUTED`). Selected primary contrasts:

| $\epsilon$ | Method A | Method B | Acc A (%) | Acc B (%) | $\Delta$ (pp) | 95% CI (pp) | Discordant (%) |
|---:|---|---|---:|---:|---:|---:|---:|
| 0.00 | `ResNet50` | `BLASTN` | 84.95 | 95.81 | −10.86 | [−11.17, −10.56] | 13.99 |
| 0.00 | `ResNet50` | `Kraken2-flat` | 84.95 | 89.73 | −4.78 | [−5.12, −4.46] | 15.20 |
| 0.00 | `ResNet50` | `Kmer-MultinomialNB` | 84.95 | 68.62 | +16.33 | [+16.02, +16.63] | 22.81 |
| 0.00 | `ConvNeXt_F` | `Kmer-MultinomialNB` | 61.56 | 68.62 | −7.06 | [−7.39, −6.74] | 19.30 |
| 0.02 | `ConvNeXt_F` | `Kmer-MultinomialNB` | 55.72 | 63.63 | −7.91 | [−8.25, −7.56] | 21.82 |
| 0.05 | `ConvNeXt_F` | `Kmer-MultinomialNB` | 46.19 | 51.53 | −5.34 | [−5.75, −4.94] | 27.18 |
| 0.10 | `ConvNeXt_F` | `Kmer-MultinomialNB` | 29.69 | 22.49 | **+7.21** | [+6.64, +7.76] | 32.42 |
| 0.15 | `ConvNeXt_F` | `Kmer-MultinomialNB` | 15.52 | 7.51 | **+8.01** | [+7.59, +8.43] | 20.04 |
| 0.05 | `ConvNeXt_F` | `BLASTN` | 46.19 | 95.70 | −49.51 | [−50.16, −48.90] | 49.77 |
| 0.05 | `ConvNeXt_F` | `Kraken2-flat` | 46.19 | 87.20 | −41.01 | [−41.59, −40.45] | 42.34 |
| 0.15 | `ConvNeXt_F` | `BLASTN` | 15.52 | 95.44 | −79.91 | [−80.30, −79.54] | 79.99 |
| 0.15 | `ConvNeXt_F` | `Kraken2-flat` | 15.52 | 57.31 | −41.79 | [−42.25, −41.35] | 47.24 |
| 0.15 | `BLASTN` | `Kraken2-flat` | 95.44 | 57.31 | +38.13 | [+37.84, +38.43] | 38.32 |
| 0.00 | `ResNet50` | `ResNet50_F` | 84.95 | 32.98 | +51.97 | [+51.49, +52.43] | 52.16 |
| 0.05 | `ResNet50` | `ResNet50_F` | 13.94 | 19.90 | −5.96 | [−6.29, −5.60] | 20.37 |
| 0.15 | `ConvNeXt_F` | `ConvNeXt_T` | 15.52 | 8.69 | +6.83 | [+6.66, +7.00] | 7.75 |

---

## 14. Exact Sequence Overlap Audit

### 14.1. Reconciliation of `95.94%` vs `95.91%` vs `95.89%` (Notes 09 & 10)
Source: `docs/section_3_2_overlap_audit.csv` (`VERIFIED_EXECUTED`). Matching rule in `src/viral_cnn/baselines/overlap.py` (L45–54): uppercase `sequence_padded`, strand-canonical `min(seq, reverse_complement(seq))` SHA-256 hash against the exported training split.

| Audit Source | Run ID | Query Population | Reference Population | $N$ Total | $N$ Matched | $N$ Unmatched | Match Rate | Status |
|---|---|---|---|---:|---:|---:|---:|---|
| **C03 canonical `exact_overlap.csv`** | `c03-20261107-03` | 20/species (39 no-ACGT test excluded) | Exported CNN `train` (`13,649,826`) | 273,660 | **262,544** | **11,116** | **95.9380%** (`95.94%`) | `VERIFIED_EXECUTED` |
| Historical notebook (`docs/dataset_manifest.md`) | `historical_benchmark_cnns_kraken2_blast_overlap` | Historical 20/species sample | Historical `train` split | 273,660 | 262,470 | 11,190 | 95.9110% (`95.91%`) | `DIVERGENT` |
| Earlier prose (`docs/baseline_benchmark_protocol.md`) | `prose_summary` | Unattributed summary | `train` split | — | — | — | ~95.89% | `DIVERGENT` |

**Cause of the `74`-query difference (`262,544` vs `262,470`):** C03 excluded `39` no-ACGT test rows before deterministic hash-priority selection (`preparation_manifest.json`), slightly shifting the sampled 20-per-species query set relative to the historical notebook. **`95.94%` (`262,544 / 273,660`) is the canonical figure for C03**; it must be reported as measured on the 273,660-query stratified sample (not extrapolated as exact for all 1,706,270 fragments without auditing the full split).

### 14.2. Genome-Level Independence (`NOT_APPLICABLE` / Structural Limitation)
In `exact_overlap.csv`, `genome_in_reference_database` is `NaN` for all 273,660 rows. As documented in `docs/dataset_manifest.md` and `docs/genome_split_feasibility.md`, source genome accession IDs and genomic coordinates are absent from the short-fragment Parquet splits, making a genome-disjoint re-split infeasible on the existing fragment tables. Absence of an exact 512 bp match (`no_exact_overlap`) does **not** imply genome-disjointness, absence of overlapping windows, or unseen species.

---

## 15. Overlap-Stratified Performance

Source: `docs/section_3_2_overlap_stratified_performance.csv` (`c03-20261107-03`, `VERIFIED_EXECUTED`). Overlap status is fixed on the **uncorrupted** query sequence across all $\epsilon$:
- `exact_overlap`: $N = 262{,}544$ queries across all `13,683` species.
- `no_exact_overlap`: $N = 11{,}116$ queries across `7,690` species (`56.20%` of species; lower taxonomic coverage and lower per-species support).

| Method | $\epsilon=0.00$ Ov / No-Ov (Gap) | $\epsilon=0.02$ Ov / No-Ov (Gap) | $\epsilon=0.05$ Ov / No-Ov (Gap) | $\epsilon=0.10$ Ov / No-Ov (Gap) | $\epsilon=0.15$ Ov / No-Ov (Gap) |
|---|---:|---:|---:|---:|---:|
| **`BLASTN`** | 96.28 / 84.63 (+11.65) | 96.24 / 84.62 (+11.62) | 96.17 / 84.68 (+11.49) | 96.06 / 84.65 (+11.41) | 95.89 / 84.66 (+11.23) |
| **`Kraken2-flat`** | 89.87 / **86.60** (+3.26) | 89.18 / **85.89** (+3.28) | 87.33 / **84.13** (+3.20) | 78.88 / 75.71 (+3.17) | 57.41 / 55.04 (+2.37) |
| **`Kmer-MultinomialNB`** | 68.83 / **63.54** (+5.30) | 63.83 / **58.79** (+5.05) | 51.72 / **47.20** (+4.52) | 22.62 / 19.46 (+3.16) | 7.57 / 6.26 (+1.31) |
| `ResNet50` | 85.98 / **60.62** (**+25.35**) | 44.75 / 35.88 (+8.87) | 14.03 / 11.63 (+2.40) | 2.13 / 1.79 (+0.34) | 0.54 / 0.40 (+0.13) |
| `ResNet50_F` | 33.04 / 31.62 (+1.42) | 27.71 / 26.71 (+1.00) | 19.92 / 19.29 (+0.63) | 9.57 / 9.53 (+0.04) | 4.03 / 4.10 (−0.08) |
| `ConvNeXt_Z` | 59.40 / 53.74 (+5.66) | 48.16 / 44.46 (+3.70) | 31.61 / 29.89 (+1.71) | 11.54 / 10.89 (+0.65) | 3.45 / 3.68 (−0.23) |
| `ConvNeXt_T` | 59.00 / 53.67 (+5.33) | 51.65 / 47.40 (+4.25) | 39.69 / 37.31 (+2.39) | 20.84 / 20.42 (+0.42) | 8.69 / 8.56 (+0.14) |
| `ConvNeXt_F` | 61.78 / 56.24 (+5.54) | 55.93 / 50.94 (+4.98) | 46.30 / 43.49 (+2.82) | 29.75 / 28.36 (+1.39) | 15.53 / 15.38 (+0.14) |

**Key takeaway:** Because `no_exact_overlap` covers a subset of `7,690` species, overlap gaps reflect both exact-match dependence and taxonomic composition differences. Nonetheless, `ResNet50`'s `+25.35` pp clean gap is **4.5× larger** than `ConvNeXt`'s (`+5.33` to `+5.66` pp), and at $\epsilon=0.00$ on `no_exact_overlap`, **`ResNet50` (`60.62%`) falls below `Kmer-MultinomialNB` (`63.54%`), `BLASTN` (`84.63%`), and `Kraken2-flat` (`86.60%`)**.

---

## 16. Scientific Interpretation

1. **Initial degradation & ranking inversion:** Clean `ResNet50` loses `40.42` pp at $\epsilon=0.02$ (`1.50%` effective changes), immediately losing its lead to `ConvNeXt_Z` (`47.96%`).
2. **Fine-tuning trade-off:** Noise-aware fine-tuning benefits `ConvNeXt_F` across all $\epsilon$ (including `+2.77` pp on clean data vs `ConvNeXt_T`), whereas `ResNet50_F` suffers a `-52.03` pp clean collapse and only surpasses clean `ResNet50` at $\epsilon \ge 0.05$.
3. **Transfer learning:** `ConvNeXt_T` outperforms `ConvNeXt_Z` at every $\epsilon > 0$ (`+3.46` to `+9.34` pp), though differences are confounded with distinct training schedules and budgets (Notes 17 & 58).
4. **Conventional classifiers dominate:** On the identical training reference set, `BLASTN` (`95.44%` at $\epsilon=0.15$) and `Kraken2-flat` (`57.31%` at $\epsilon=0.15$) outperform all 1D-CNNs at every noise level and in both overlap strata. Even a 6-mer `MultinomialNB` beats all ConvNeXt species models on clean data (`68.62%`).
5. **Coverage vs accuracy in Kraken2-flat:** Kraken2-flat's decline from `89.73%` to `57.31%` at $\epsilon=0.15$ is almost entirely abstention (coverage `90.33%` $\to$ `59.16%`), while precision among classified queries remains `96.88%`.
6. **Memorization hypothesis (Note 32):** Clean `ResNet50`'s abrupt `-40.42` pp drop at $\epsilon=0.02$ together with its `+25.35` pp clean overlap gap is **compatible with** strong reliance on exact reference fragment matching, though not a standalone proof of memorization; both architectural and optimization differences may contribute.
7. **ONT error scope:** Uniform base resampling simulates substitutions only (no indels or homopolymer error bias) and does not replicate full Oxford Nanopore error profiles.

---

## 17. Historical versus Current Results

- **Historical v2 (`paper/manuscript_review.tex` Table 3):** Omitted `Kraken2`, `BLASTN`, and `k-mer` baselines entirely; reported fabricated/outdated CNN degradation curves (`ResNet50` `68.32%` at $\epsilon=0.02$ vs actual `44.47%`; `ResNet50_F` `80.12%` clean / `56.78%` at $\epsilon=0.05$ vs actual `32.86%` / `19.90%`; `ConvNeXt_F` `17.38%` at $\epsilon=0.15$ vs actual `15.53%`); omitted Genus robustness and Macro-F1.
- **Current canonical (M02 + C03):** Full-split 35-cell CNN robustness with 2,000-rep bootstrap CIs + 273,660-query paired benchmark against `BLASTN`, `Kraken2-flat`, and `Kmer-MultinomialNB` ($\epsilon=0.00$) + exact overlap stratification (`95.94%`).

---

## 18. Numerical Reconciliation

| Model / Method | Population | $\epsilon$ | `manuscript_review.tex` | Audited Canonical | $\Delta$ | Diagnosis |
|---|---|---:|---:|---:|---:|---|
| `ResNet50` (Species) | M02 (1.71M) | 0.02 / 0.05 / 0.10 / 0.15 | 68.32 / 44.14 / 11.22 / 0.30 | **44.47 / 13.94 / 2.11 / 0.53** | −23.85 / −30.20 / −9.11 / +0.23 pp | `DIVERGENT` |
| `ResNet50_F` (Species) | M02 (1.71M) | 0.00 / 0.02 / 0.05 / 0.10 / 0.15 | 80.12 / 71.45 / 56.78 / 24.31 / 3.87 | **32.86 / 27.59 / 19.90 / 9.66 / 4.04** | −47.26 / −43.86 / −36.88 / −14.65 / +0.17 pp | `DIVERGENT` |
| `ConvNeXt_Z` (Species) | M02 (1.71M) | 0.02 / 0.05 / 0.10 / 0.15 | 52.41 / 42.15 / 26.54 / 11.02 | **47.96 / 31.42 / 11.51 / 3.46** | −4.45 / −10.73 / −15.03 / −7.56 pp | `DIVERGENT` |
| `ConvNeXt_T` (Species) | M02 (1.71M) | 0.02 / 0.05 / 0.10 / 0.15 | 54.32 / 44.78 / 29.12 / 13.45 | **51.42 / 39.61 / 20.85 / 8.73** | −2.90 / −5.17 / −8.27 / −4.72 pp | `DIVERGENT` |
| `ConvNeXt_F` (Species) | M02 (1.71M) | 0.02 / 0.05 / 0.10 / 0.15 | 55.89 / 47.12 / 33.25 / 17.38 | **55.64 / 46.16 / 29.65 / 15.53** | −0.25 / −0.96 / −3.60 / −1.85 pp | `DIVERGENT` |
| Exact overlap rate | C03 (273,660) | 0.00 | 95.91% | **95.94%** (`262,544/273,660`) | +0.03 pp | `DIVERGENT` (39 no-ACGT test excluded in C03) |

---

## 19. Publication Artifact Status

- **`configs/publication_c06.yaml` (`VERIFIED_CODE`):** Both **`T3`** (`table_3_noise_degradation`) and **`F1`** (`fig_1_noise_robustness`) currently have empty pointers (`artifact: ''`, `manifest: ''`, `sha256: ''`).
- **Missing consolidated stage outputs:** Neither `short/09` (`benchmark_metrics_stratified.csv`) nor `short/10` (`decision.json`) has a completed run directory under `results_reproduction/runs/*/short/{09,10}/`. All underlying C03 raw predictions (`36/40` cells) and M02 full-split metrics (`35/35` cells) are already present locally and verified, but have not yet been wired into `T3` / `F1` in `publication_c06.yaml`.

---

## 20. Reviewer Notes Resolution Matrix

| Note | Reviewer Demand | Evidence | Status | Resolution Category | Required Manuscript Change | Additional Analysis Required | Source |
|---|---|---|---|---|---|---|---|
| **05** | Compare against Kraken2, BLASTN, and simple k-mer baseline | C03 `c03-20261107-03` (`BLASTN`, `Kraken2-flat`, `Kmer-MultinomialNB` all 5/5 `COMPLETE`, 40/40 cells) | `VERIFIED_EXECUTED` | **1** (Resolvida experimentalmente, ainda não incorporada) | Add complete C03 baseline table & prose (BLASTN/Kraken2 dominate all levels; Kmer-MultinomialNB beats all CNNs at $\epsilon \in \{0.02, 0.05\}$; `ConvNeXt_F` overtakes `Kmer-MultinomialNB` at $\epsilon \ge 0.10$) | None | `section_3_2_baseline_comparison.csv` |
| **09** | Document fragment provenance & exact overlap | C03 `exact_overlap.csv` (`95.94%`), `docs/dataset_manifest.md` | `VERIFIED_EXECUTED` | **1** (Resolvida experimentalmente, não incorporada) | Report `95.94%` (`262,544/273,660`) and absence of genome IDs | None | `section_3_2_overlap_audit.csv` |
| **10** | Partition independence & overlap-stratified evaluation | C03 `exact_overlap` vs `no_exact_overlap` across all 36 cells | `VERIFIED_EXECUTED` | **1** | Add overlap-stratified table/subsection; clarify `no_exact_overlap` $\neq$ genome-disjoint | None | `section_3_2_overlap_stratified_performance.csv` |
| **32** | Explain ResNet50's abrupt drop under corruption | M02 (`-40.42` pp at $\epsilon=0.02$) + C03 `+25.35` pp clean overlap gap | `VERIFIED_EXECUTED` | **1** + **2** (adequação textual) | Replace outdated Table 3; frame drop + overlap gap as compatible with exact-match reliance without overclaiming proof | None | `section_3_2_cnn_robustness.csv` |
| **33** | Report number of independent corruption realizations | M02 & C03 manifests (`noise_realizations_per_rate = 1`, `seed = 42`) | `VERIFIED_EXECUTED` | **2** (adequação textual) | Explicitly state single realization per $\epsilon$ as a limitation | Optional multi-seed corruption if coauthors request | `m02` & `c03` manifests |
| **49** | Report confidence intervals | M02 2,000-rep fragment bootstrap + C03 2,000-rep species-cluster bootstrap | `VERIFIED_EXECUTED` | **1** | Include 95% CIs for metrics and paired differences | None | `c04_uncertainty.json`, `section_3_2_paired_comparisons.csv` |
| **51** | Report Macro-F1 alongside accuracy | Macro-F1 recovered for all 35 M02 cells and all 36 C03 cells | `VERIFIED_EXECUTED` | **1** | Report Macro-F1 in Tables A/B/C and prose | None | `section_3_2_*.csv` |
| **02, 03, 17, 58** | Evaluation framing, single training seed, training confounders | M02 `statistical_scope`, `docs/section_2_7_methodological_audit.md` | `VERIFIED_EXECUTED` | **2** | Qualify architectural comparisons with training-regime confounders & single-run scope | None | `m02` manifest, `section_2_7` audit |

---

## 21. Missing Information

| Missing Item | Status | Lowest-Cost Recovery Path |
|---|---|---|
| Consolidated `short/09` (`benchmark_metrics_stratified.csv`) & `T3`/`F1` wiring in `publication_c06.yaml` | `IMPLEMENTED_NOT_RUN` | Run `short/09` aggregation over existing `c03-20261107-03` predictions (40/40 complete, CPU-only, minutes) and wire `T3`/`F1`. |
| Multiple independent corruption realizations per $\epsilon$ (Note 33) | `NOT_RECOVERED` (1 realization executed) | Declare explicitly as limitation, or run 3–5 seeds on C03 if coauthors require multi-realization SD. |
| Genome accession IDs for true genome-disjoint split | `NOT_APPLICABLE` on current Parquet splits | Report as structural dataset limitation (`docs/genome_split_feasibility.md`). |

---

## 22. Recommended Tables and Figures

- **Table A (Main Text — M02 Full-Split CNN Robustness):** 7 models (Species & Genus) $\times$ 5 $\epsilon$ levels reporting Top-1 Accuracy and Macro-F1 (sourced from `docs/section_3_2_cnn_robustness.csv`; full Top-5, Weighted-F1, and 95% CIs in Supplement).
- **Table B (Main Text — C03 Paired Baseline Benchmark):** `BLASTN`, `Kraken2-flat`, `Kmer-MultinomialNB` ($\epsilon=0.00$), and 5 Species CNNs on $N=273{,}660$ reporting Overall Accuracy, Macro-F1, and Coverage (sourced from `docs/section_3_2_baseline_comparison.csv`).
- **Table C (Main Text or Supplement — Overlap-Stratified Performance):** `exact_overlap` ($N=262{,}544$) vs `no_exact_overlap` ($N=11{,}116$) accuracy and gap (pp) across $\epsilon$ (`docs/section_3_2_overlap_stratified_performance.csv`).
- **Table D (Supplement — Paired Comparisons):** Species-cluster bootstrap 95% CIs and discordance proportions (`docs/section_3_2_paired_comparisons.csv`).
- **Figure 1 (Main Text):** Two-panel robustness plot: (a) M02 full-split CNN Top-1 curves (Species & Genus) with 95% CIs; (b) C03 paired CNN vs `BLASTN` / `Kraken2-flat` (+ `Kmer-MultinomialNB` at $\epsilon=0.00$) with separate coverage subplot for `Kraken2-flat` and `BLASTN`.
- **Figure 2 (Supplement or Panel c):** Overlap-stratified accuracy (`exact_overlap` vs `no_exact_overlap`) highlighting `ResNet50`'s `+25.35` pp clean gap vs ConvNeXt and baselines.

---

## 23. Unsupported Claims

The following claims from `paper/manuscript_review.tex` or earlier drafts must be **removed**:
- *"1D-CNNs (especially ConvNeXt_F) are more robust to sequence corruption than conventional classifiers (Kraken2 / BLASTN)."* $\to$ **Refuted by C03** (`BLASTN` `95.44%`, `Kraken2-flat` `57.31%` vs `ConvNeXt_F` `15.52%` at $\epsilon=0.15$).
- *"ResNet50 retains 68.32% at $\epsilon=0.02$ and 44.14% at $\epsilon=0.05$; ResNet50_F retains 80.12% clean and 56.78% at $\epsilon=0.05$; ConvNeXt_F retains 17.38% at $\epsilon=0.15$."* $\to$ **Outdated/divergent** (actual M02: `44.47%` / `13.94%`; `32.86%` / `19.90%`; `15.53%`).
- *"The `no_exact_overlap` stratum represents unseen-genome or genome-disjoint generalization."* $\to$ **Unsupported** (absence of an exact 512 bp match does not establish genome disjointness).
- *"Controlled nucleotide resampling reproduces Oxford Nanopore sequencing errors."* $\to$ **Unsupported** (substitutions only; no indels or context dependence).

---

## 24. Proposed LaTeX Draft

```latex
\subsection{Robustness to Sequence Corruption}

\subsubsection{Performance Degradation under Sequence Corruption}
Across the full held-out species test split ($N = 1{,}706{,}270$, 13,683 species), controlled nucleotide resampling caused rapid but strongly differentiated accuracy loss across architectures (Table~\ref{tab:cnn_robustness}, Figure~\ref{fig:robustness}). Standard \texttt{ResNet50} suffered the steepest initial decline, dropping by 40.42 percentage points (pp) from 84.89\% at $\epsilon = 0.00$ to 44.47\% at $\epsilon = 0.02$ (expected effective change rate $r_{\text{eff}} = 1.50\%$), and collapsing to 13.94\% at $\epsilon = 0.05$, 2.11\% at $\epsilon = 0.10$, and 0.53\% at $\epsilon = 0.15$ ($r_{\text{eff}} = 11.25\%$). Consequently, \texttt{ConvNeXt\_Z} overtook \texttt{ResNet50} immediately at $\epsilon = 0.02$ (47.96\% vs.\ 44.47\%) despite trailing by 25.72~pp on uncorrupted fragments, and all three \texttt{ConvNeXt} species variants outperformed clean-trained \texttt{ResNet50} across every corrupted condition.

A parallel inversion occurred at the genus level ($N = 816{,}756$, 2,702 genera). Clean-trained \texttt{ResNet50} fell by 36.26~pp at $\epsilon = 0.02$ (86.41\% to 50.15\%) and to 2.22\% at $\epsilon = 0.15$, whereas \texttt{ConvNeXt} retained 68.68\% at $\epsilon = 0.02$, 48.11\% at $\epsilon = 0.05$, and 10.07\% at $\epsilon = 0.15$ (normalized trapezoidal AUC 39.22\% vs.\ 21.53\%). Macro-F1 trajectories closely tracked Top-1 accuracy across all seven configurations, confirming that degradation was distributed across taxa rather than confined to high-support classes. All M02 evaluations used a single corruption realization per nominal $\epsilon$ (seed 42); the narrow 95\% bootstrap confidence intervals ($\le \pm 0.08$~pp) therefore quantify fragment sampling uncertainty rather than variance across independent corruption draws or training seeds.

\subsubsection{Effects of Transfer Learning and Noise-Aware Fine-Tuning}
Within the \texttt{ConvNeXt} species family, genus-to-species transfer (\texttt{ConvNeXt\_T}) yielded consistent gains over training from scratch (\texttt{ConvNeXt\_Z}) under corruption: +3.46~pp at $\epsilon = 0.02$, +8.19~pp at $\epsilon = 0.05$, +9.34~pp at $\epsilon = 0.10$, and +5.27~pp at $\epsilon = 0.15$ (normalized AUC 31.46\% vs.\ 24.73\%), despite a $-0.42$~pp Top-1 deficit on clean data. Noise-aware fine-tuning at nominal $\epsilon = 0.05$ (\texttt{ConvNeXt\_F}, initialized from \texttt{ConvNeXt\_T}) improved performance across all five conditions, gaining +2.77~pp on clean fragments and +4.22 to +8.80~pp under corruption to reach 15.53\% Top-1 accuracy (16.92\% Macro-F1; normalized AUC 38.16\%) at $\epsilon = 0.15$.

By contrast, noise-aware fine-tuning in \texttt{ResNet50\_F} imposed a severe clean-data penalty ($-52.03$~pp, falling to 32.86\% at $\epsilon = 0.00$) and surpassed clean-trained \texttt{ResNet50} only at $\epsilon \ge 0.05$ (19.90\% vs.\ 13.94\% at $\epsilon = 0.05$; 4.04\% vs.\ 0.53\% at $\epsilon = 0.15$), remaining well below \texttt{ConvNeXt\_F}. Because historical noise-aware fine-tuning resampled positions that could include padding tokens whereas M02 and C03 evaluation preserved non-canonical positions, test evaluation at $\epsilon = 0.05$ represents the same nominal rate rather than an identical corruption operator. Furthermore, because epoch budgets and regularization schedules differed across checkpoints, these robustness differences reflect combined architectural and training-regime effects.

\subsubsection{Comparison with Conventional Taxonomic Classifiers}
On the paired C03 benchmark ($N = 273{,}660$ queries, 20 per species across 13,683 species), where all conventional references and models were constructed exclusively from the identical CNN training split (13,649,826 fragments), alignment-based and $k$-mer-based baselines outperformed every 1D-CNN across all corruption levels (Table~\ref{tab:c03_baselines}). \texttt{BLASTN} maintained nearly constant overall accuracy from 95.81\% at $\epsilon = 0.00$ to 95.44\% at $\epsilon = 0.15$ ($-0.37$~pp total drop; coverage 99.94--99.97\%), exceeding \texttt{ConvNeXt\_F} by +34.25~pp at $\epsilon = 0.00$ and +79.91~pp at $\epsilon = 0.15$ (species-cluster bootstrap 95\% CI: [79.54, 80.30]~pp). \texttt{Kraken2-flat} achieved 89.73\% overall accuracy at $\epsilon = 0.00$ and 57.31\% at $\epsilon = 0.15$, outperforming \texttt{ConvNeXt\_F} by +41.79~pp at $\epsilon = 0.15$ (95\% CI: [41.35, 42.25]~pp). Crucially, \texttt{Kraken2-flat}'s decline under corruption was driven primarily by abstention (coverage dropping from 90.33\% to 59.16\%), whereas conditional accuracy among classified queries remained high (99.34\% to 96.88\%).

The alignment-free 6-mer Multinomial Naive Bayes baseline (\texttt{Kmer-MultinomialNB}, 100\% coverage) revealed a clear noise-regime crossover against the CNNs. At low and moderate corruption, \texttt{Kmer-MultinomialNB} reached 68.62\% Top-1 accuracy (68.90\% Macro-F1) at $\epsilon = 0.00$, 63.63\% at $\epsilon = 0.02$, and 51.53\% at $\epsilon = 0.05$---outperforming every CNN at $\epsilon = 0.02$ (+7.91~pp over \texttt{ConvNeXt\_F}, 95\% CI: [7.56, 8.25]~pp) and $\epsilon = 0.05$ (+5.34~pp, [4.94, 5.75]~pp). Under severe corruption, however, \texttt{Kmer-MultinomialNB} degraded sharply to 22.49\% at $\epsilon = 0.10$ and 7.51\% at $\epsilon = 0.15$, allowing \texttt{ConvNeXt\_F} to overtake it by +7.21~pp at $\epsilon = 0.10$ (95\% CI: [6.64, 7.76]~pp) and +8.01~pp at $\epsilon = 0.15$ ([7.59, 8.43]~pp), with \texttt{ConvNeXt\_T} also edging ahead at $\epsilon = 0.15$ (8.69\% vs.\ 7.51\%).

\subsubsection{Influence of Exact Sequence Overlap}
Auditing strand-canonical exact 512-bp matches between the 273,660 C03 queries and the training split confirmed that 262,544 queries (95.94\%, covering all 13,683 species) shared an exact match in training, whereas 11,116 queries (4.06\%, covering 7,690 species) fell in the \texttt{no\_exact\_overlap} stratum (Table~\ref{tab:overlap_stratified}). Stratifying clean performance by overlap exposed a pronounced asymmetry among CNNs: \texttt{ResNet50} dropped by 25.35~pp from 85.98\% on \texttt{exact\_overlap} to 60.62\% on \texttt{no\_exact\_overlap}, whereas \texttt{ConvNeXt} variants showed much smaller gaps (+5.33 to +5.66~pp) and \texttt{ResNet50\_F} showed +1.42~pp. This 25.35~pp overlap gap, together with \texttt{ResNet50}'s 40.42~pp collapse at $\epsilon = 0.02$, is compatible with heavy reliance on exact reference fragment matching in clean-trained \texttt{ResNet50}, although differences in taxonomic composition across strata prevent attributing the gap solely to exact-match memorization.

Importantly, the advantage of conventional classifiers persisted in the \texttt{no\_exact\_overlap} stratum: at $\epsilon = 0.00$, \texttt{Kraken2-flat} (86.60\%), \texttt{BLASTN} (84.63\%), and \texttt{Kmer-MultinomialNB} (63.54\%) all outperformed every CNN (including \texttt{ResNet50} at 60.62\% and \texttt{ConvNeXt\_F} at 56.24\%), and at $\epsilon = 0.15$ \texttt{BLASTN} (84.66\%) and \texttt{Kraken2-flat} (55.04\%) remained far above \texttt{ConvNeXt\_F} (15.38\%). Because source genome identifiers are absent from the fragment splits, \texttt{no\_exact\_overlap} measures only the absence of identical 512-bp training fragments and does not constitute a genome-disjoint or unseen-species evaluation.
```
