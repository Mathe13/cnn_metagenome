# Methodological Audit — Section 2.10: Explainability and Biological Feature Extraction

- **Repository:** `cnn_metagenome`
- **Audited Commit (`HEAD`):** `54135b1` (branch `main`)
- **Scope:** Strictly read-only audit of CNN first-layer motif extraction, occurrence detection, matched perturbation, composition-matched controls (GC & complexity), statistical validation (Wilcoxon + BH-FDR), triplet-composition/RSCU analysis, motif co-occurrence and permutation tests, hierarchical predictive entropy, and activation entropy.
- **Note on section numbering:** In the v2 PDF (`paper/BioData_Minning___Matheus.pdf`), motif/triplet interpretability appeared as Section 2.9 and entropy in Section 2.8/3.5; in the current revision structure, it is audited as **Section 2.10**.
- **Evidence classifications:** `VERIFIED_EXECUTED`, `VERIFIED_CODE`, `DIVERGENT`, `IMPLEMENTED_NOT_RUN`, `NOT_RECOVERED`, `NOT_APPLICABLE`.

---

## 1. Executive Summary

1. **Composition-controlled motif perturbation COMPLETED & SYNCED (`VERIFIED_EXECUTED` in `c08-motifs-large-v1` and `c08-motifs-pilot-v1`, Note 41 RESOLVED):** All 5 species models share the identical first convolutional stem (`conv1`, 64 filters × 4 channels `A/C/G/T` × length 7), yielding **304** unique model–motif pairs (`64, 62, 54, 61, 63`). In the completed `large` run (`results_reproduction/runs/c08-motifs-large-v1/07b_composition_controlled_motifs/`, commit `73c3489`, `is_smoke_test = False`, `publication_eligible = True`, `N = 200,000` stratified test fragments covering **all 13,683 species**, `device = cuda`, `amp_fp16`, 5 repeats, 8 control strategies):
   - **High control eligibility across all 304 pairs:** `uniform_random = 100.0%` (`3,739` fragments/motif), `gc_exact = 96.3%` (`3,608`), `complexity_exact = 93.9%` (`3,550`), `joint_gc_complexity_exact = 82.2%` (`3,072`), `mononucleotide_exact = 79.8%` (`2,958`; the 11 homopolymer pairs are mathematically `unavailable`).
   - **Dominant compositional attenuation (`paired_control_comparison.csv`, common eligible population):** Controlling for composition reduces the mean motif-specific probability drop by **36.5%** under `complexity_exact` (`+0.0170` $\to$ `+0.0108`, significant attenuation in `215/304` pairs), **75.6%** under `gc_exact` (`+0.0168` $\to$ `+0.0041`, `219/304` pairs), **68.8%** under `mononucleotide_exact` (`+0.0125` $\to$ `+0.0039`, `251/293` pairs), and **85.0%** under `joint_gc_complexity_exact` (`+0.0140` $\to$ `+0.0021`, `248/304` pairs).
   - **Small but detectable residual signal at high power (`N = 200,000`):** Whereas the `2,048`-fragment pilot (`c08-motifs-pilot-v1`) retained only `1/304` (`gc_exact`) and `2/304` (`joint_gc_complexity_exact`) significant pairs, at `N = 200,000` (`~3,072–3,608` fragments/motif), `135/304` (`gc_exact`), `149/304` (`complexity_exact`), `93/304` (`joint_gc_complexity_exact`), and `136/293` (`mononucleotide_exact`) pairs retain small but statistically significant positive residuals (`p_FDR < 0.05`). Thus, first-layer 7-mer effects are **predominantly driven by local GC and homopolymer composition (~85% attenuation)**, with a modest residual order-specific component whose biological function remains unestablished.
2. **Artifact status (`VERIFIED_EXECUTED` for `07b` vs. unsynced `08`):** Both `c08-motifs-large-v1` (200k) and `c08-motifs-pilot-v1` (2k) are complete, verified, and synced locally in `results_reproduction/runs/`. Legacy local `results_reproduction/motifs/motif_summary.parquet` remains smoke-only (2 motifs/model) and is superseded by `c08-motifs-large-v1`. `T8–T11` and `F3–F5` in `configs/publication_c06.yaml` remain unlinked (`artifact: ''`) pending publication assembly.
3. **Exploratory triplet composition & co-occurrence belong in Supplementary Material (Notes 28, 29, 42, 43, 44):** In remote `nb08` (`Smoke Test Mode: False`), triplet analysis was reframed as `ExploratoryTripletComposition` over `1,000` test fragments comparing `frame0`, `forward_3frames`, and `six_frames` (`Table 9`); `ATG`/`TAA`/`TAG`/`TGA` are all **depleted** relative to multinomial null (`fold_enrichment = 0.21–0.87`, `Table 10`); and the node-permutation null test (`1,000` permutations) on `resnet50_species` motif co-occurrence yields **`p_permutation_null = 0.4695`** (`icc_symmetric = 0.1339`, **not significant**, `Table 11`).
4. **Hierarchical and activation entropy are complete, synced locally, and linked to `T7` (`VERIFIED_EXECUTED`, Note 39):** `results_reproduction/runs/m02-4475fdb49a714ae0/short/02/table7_hierarchical_entropy.csv` (`N = 133,235` clean test fragments, `is_smoke_test = False`, linked in `configs/publication_c06.yaml`) computes all entropies in **nats** (natural logarithm; $\max H_{\text{species}} = \ln(13{,}683) \approx 9.5239$ nats), preserves probability mass under partial ICTV taxonomy via **conditional renormalization** over mapped species (`75,284` fragments with genus, `57,951` without; `mean_excluded_prob_mass = 0.0623–0.4834`), and computes pre-classifier activation entropy over $D = 2{,}048$ normalized by $\ln(2{,}048)$ into $[0, 1]$ (`0.7443–0.9628`).
5. **Missing bibliography entries (Notes 27 & 29):** `sharp1986codon` is already in `paper/references.bib`, while **Wilcoxon (1945)**, **Benjamini & Hochberg (1995)**, and (optionally) **Plotkin & Kudla (2011)** are absent from `paper/references.bib`.

---

## 2. Sources of Evidence

| Source | Content / Role | Status |
|---|---|---|
| `src/viral_cnn/interpretability/motifs.py` (L1–L1060+) | Canonical modular implementation: `extract_first_layer_motifs`, `scan_motif_occurrences`, `sample_substitution_offsets`, `sample_matched_control_region` (`uniform_random`, `gc_matched`, `complexity_matched`), `evaluate_motif_perturbation`, `summarize_motif_control` (Wilcoxon + BH-FDR), `audit_motif_composition_robustness`, `compute_jaccard_cooccurrence`, `analyze_cooccurrence_pairs` (ICC + node permutations) | `VERIFIED_CODE` |
| `src/viral_cnn/interpretability/composition_controls.py` & `composition_figures.py` | Extended Note 41 engine: all 304 unique motifs, stratified incremental sampling, C0–C4 controls (`uniform_random`, `gc_exact`/`relaxed`, `complexity_exact`/`relaxed`, `joint_gc_complexity_exact`/`relaxed`, `mononucleotide_exact`), common-population paired comparisons, species-grouped bootstrap, 13 artifacts & Figures A–E | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/c08-motifs-large-v1/07b_composition_controlled_motifs/` | Completed `large` run (`N = 200,000` fragments, all `13,683` species, all `304` model–motif pairs, 8 control strategies, commit `73c3489`, `is_smoke_test = False`, `publication_eligible = True`) | `VERIFIED_EXECUTED` (synced locally) |
| `results_reproduction/runs/c08-motifs-pilot-v1/07b_composition_controlled_motifs/` | Completed `pilot` run (`N = 2,048` fragments, `2,048` species, all `304` pairs, commit `ad5597a`, `is_smoke_test = False`, `publication_eligible = True`) | `VERIFIED_EXECUTED` (synced locally) |
| `notebooks/reproduction/short/07_first_layer_motifs_and_perturbation.ipynb` | Earlier remote run (`2,048` fragments, top 10 motifs/model, uniform + GC-matched) — superseded by `07b` (`c08-motifs-large-v1`) | `VERIFIED_EXECUTED` (historical/superseded) |
| `notebooks/reproduction/short/08_triplet_composition_and_cooccurrence.ipynb` | Remote non-smoke execution (`Smoke Test Mode: False`, `1,000` test fragments, `frame0`/`3frames`/`6frames` RSCU, ATG/STOP null check, Jaccard + ICC + 1,000 node permutations) | `VERIFIED_EXECUTED` (remote outputs saved in notebook) |
| `results_reproduction/motifs/motif_summary.parquet` & `motif_interaction_jaccard_*.parquet` | Local files currently contain a **smoke test** (2 motifs/model: `CCCCCCC`, `GGGGGGG`; 40 sequences) | Smoke only (`DIVERGENT` from remote `nb07`) |
| `src/viral_cnn/eval/calibration.py` (L1140–L1390) | Hierarchical entropy (nats, conditional renormalization) and normalized activation entropy ($D=2048$) | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-4475fdb49a714ae0/short/02/table7_hierarchical_entropy.csv` | Canonical `T7` artifact linked in `configs/publication_c06.yaml` (`N = 133,235`, `is_smoke_test = False`) | `VERIFIED_EXECUTED` (synced locally) |
| `results_reproduction/runs/m02-e7498ed4b36d4acd/short/02/table7_hierarchical_entropy.csv` | Earlier unnormalized partial-taxonomy entropy run (`mean_hierarchical_gap` inflated to `3.49` nats) | `DIVERGENT` (superseded by `m02-4475fdb49a714ae0`) |
| `docs/motifs_and_triplet_composition_audit.md` | Prior audit summarizing compositional confounding, orientation artifact, and exploratory triplet scope | Reference documentation |
| `short/full_loss_function.ipynb` & `short/codon_usage.ipynb` | Historical motif perturbation, 50-batch frame-0 RSCU, and top-200 Jaccard pairs | `VERIFIED_EXECUTED` (historical) |
| `configs/publication_c06.yaml`, `paper/BioData_Minning___Matheus.pdf`, `paper/references.bib` | Publication links (`T7` linked; `T8–T11`/`F3–F5` empty), v2 notes, and bibliography | Audited target |

---

## 3. Motif Extraction

- **Models evaluated (`VERIFIED_EXECUTED`):** Exclusively the **5 species-level models** (`ResNet50`, `ResNet50_F`, `ConvNeXt_Z`, `ConvNeXt_T`, `ConvNeXt_F`); genus-level models are not included (`NOT_APPLICABLE`).
- **Convolutional layer (`motifs.py:L154-L213`, `VERIFIED_CODE` / `VERIFIED_EXECUTED`):** Both `ResNet50_1D` and `HybridConvNeXt` share an identical first convolutional stem `conv1` (`nn.Conv1d(4, 64, kernel_size=7, stride=2, padding=3)`), weight tensor shape `(64, 4, 7)` with channels ordered `A=0, C=1, G=2, T=3`.
- **Consensus rule:** For each filter $f \in \{0, \dots, 63\}$ and position $j \in \{0, \dots, 6\}$, selects the nucleotide with maximum **signed** weight (`use_abs=False`, `np.argmax(pos_w)`), with no weight normalization and deterministic tie-breaking by smallest channel index (`A < C < G < T`). Patterns are weight-derived consensus 7-mers (not activation-derived PWMs) and must not be equated with functional biological motifs.
- **Deduplication:** Exact string deduplication preserving unique 7-mers; no reverse-complement collapsing and no filtering of homopolymers or low-complexity motifs prior to perturbation.

| Model | Filters | Extracted motifs | Unique motifs (`nb07` c5) | Evaluated in `nb07` c7 | Excluded from `nb07` c7 | Source |
|---|---:|---:|---:|---:|---:|---|
| ResNet50 (`resnet_clean_species`) | 64 | 64 | 64 | 10 (top unique) | 54 | `nb07` Cell 5 & 7 (`Smoke=False`) |
| ResNet50_F (`resnet_noise_species`) | 64 | 64 | 62 | 10 (top unique) | 52 | `nb07` Cell 5 & 7 (`Smoke=False`) |
| ConvNeXt_Z (`convnext_zero_species`) | 64 | 64 | 54 | 10 (top unique) | 44 | `nb07` Cell 5 & 7 (`Smoke=False`) |
| ConvNeXt_T (`convnext_transfer_species`) | 64 | 64 | 61 | 10 (top unique) | 51 | `nb07` Cell 5 & 7 (`Smoke=False`) |
| ConvNeXt_F (`convnext_noise_species`) | 64 | 64 | 63 | 10 (top unique) | 53 | `nb07` Cell 5 & 7 (`Smoke=False`) |

---

## 4. Motif Occurrence Detection

- **Dataset & scan (`nb07` Cell 7, `motifs.py:L214-L259`):** Clean (uncorrupted) species test partition (`processed_kraken_species_splited_parquet/test`, 256 files; `nb07` processed `2,048` fragments in batches of `64`).
- **Matching algorithm:** Exact 7-mer match on the **forward strand only** via `F.conv1d(one_hot, motif_kernels) == 7`. No reverse-complement scanning; padding and ambiguous IUPAC bases (all-zero vectors) never match. Occurrence detection is purely sequence-based, independent of filter activation magnitude.
- **Analysis unit:** **Sequence–motif pair** (when a motif occurs multiple times in one fragment, one occurrence is sampled for perturbation while all occurrences in `motif_starts` are blocked from overlapping the control window).
- **Genomic independence:** No deduplication or genome-level grouping is performed (`species_seqs.csv` lacks genome accessions); fragments from related or identical source genomes are not independent.

---

## 5. Matched Perturbation Protocol (Notes 27 & 41)

- **Perturbation operator (`motifs.py:L260-L330`, `VERIFIED_EXECUTED`):** For each 7-bp window, draws `offsets` $\delta \in \{1, 2, 3\}^7$ (`sample_substitution_offsets`) and applies $(x_j + \delta_j) \bmod 4$ to all 7 canonical bases — **guaranteeing a mandatory base change at all 7 positions** (distinct from Section 2.6's Bernoulli resampling with replacement). Padding positions outside `[0, 3]` are never mutated.
- **Monte Carlo repetitions & pairing (`motifs.py:L604-L643`):** `n_repeats = 5`, deterministic `seed = 42`. For each repetition $r \in \{1, \dots, 5\}$, the **exact same offset vector** $\delta^{(r)}$ (audited via `hash_mutation_offsets`) is applied to two **separate copies** of the original fragment: one at `motif_start` and one at `control_start` (a non-overlapping canonical 7-bp window in the same fragment).
- **Effect metrics & aggregation order (`motifs.py:L512-L651`):** Uses softmax probability of the **ground-truth class** ($p_{\text{true}}$):
  $$\Delta p_{\text{motif}, i}^{(r)} = p_{\text{true}, i}^{\text{base}} - p_{\text{true}, i}^{\text{motif},(r)}, \qquad \Delta p_{\text{ctrl}, i}^{(r)} = p_{\text{true}, i}^{\text{base}} - p_{\text{true}, i}^{\text{ctrl},(r)}, \qquad \Delta p_{\text{specific}, i} = \frac{1}{5}\sum_{r=1}^{5}\left(\Delta p_{\text{motif}, i}^{(r)} - \Delta p_{\text{ctrl}, i}^{(r)}\right).$$
  **Aggregation order:** (1) Average across the 5 Monte Carlo repeats per sequence–motif pair **before** hypothesis testing (avoiding pseudo-replication); (2) test across fragments per motif; (3) apply BH-FDR across motifs per model and control strategy. Includes originally misclassified fragments and negative effects without truncation.

---

## 6. Composition-Matched Controls (Note 41 — `VERIFIED_EXECUTED` & Synced)

### 6.1. Executed control policies (`src/viral_cnn/interpretability/composition_controls.py`)

| Control policy | Exact definition & tolerance | Mean eligibility (`large`, 200k) | Significant pairs (`large`, 200k) | Significant pairs (`pilot`, 2k) | Execution status |
|---|---|---:|---:|---:|---|
| **C0** `uniform_random` | Non-overlapping canonical 7-bp window in same fragment | 100.0% (`3,739`/motif) | **165 / 304** | 38 / 304 | `VERIFIED_EXECUTED` |
| **C1** `gc_exact` | Exact G+C count (`\|ΔGC\| = 0`) | 96.3% (`3,608`/motif) | **135 / 304** (`66` lost sig.) | 1 / 304 (`37` lost sig.) | `VERIFIED_EXECUTED` |
| **C1** `gc_relaxed` | `\|ΔGC\| = 0`, fallback `\|ΔGC\| = 1` | 99.8% (`3,733`/motif) | **145 / 304** (`51` lost sig.) | 2 / 304 (`37` lost sig.) | `VERIFIED_EXECUTED` |
| **C2** `complexity_exact` | Exact max homopolymer run (`\|Δmax_run\| = 0`) | 93.9% (`3,550`/motif) | **149 / 304** | 16 / 304 | `VERIFIED_EXECUTED` |
| **C2** `complexity_relaxed` | `\|Δmax_run\| = 0`, fallback `<= 1` | 97.5% (`3,676`/motif) | **160 / 304** | 14 / 304 | `VERIFIED_EXECUTED` |
| **C3** `joint_gc_complexity_exact` | Simultaneous `\|ΔGC\| = 0` AND `\|Δmax_run\| = 0` | 82.2% (`3,072`/motif) | **93 / 304** | 2 / 304 | `VERIFIED_EXECUTED` |
| **C3** `joint_gc_complexity_relaxed` | Simultaneous `\|ΔGC\| <= 1` AND `\|Δmax_run\| <= 1` | 96.0% (`3,635`/motif) | **163 / 304** | 0 / 304 | `VERIFIED_EXECUTED` |
| **C4** `mononucleotide_exact` | Identical A, C, G, T counts & sequence $\neq$ motif | 79.8% (`2,958`/motif; 11 homopolymers `unavailable`) | **136 / 293** | 0 / 293 | `VERIFIED_EXECUTED` |

### 6.2. Direct paired control comparisons on the common eligible population (`c08-motifs-large-v1`)

| Comparison (Common Eligible Population) | Pairs | Mean common $N$ | Mean $\Delta p_{\text{spec}}$ (Uniform) | Mean $\Delta p_{\text{spec}}$ (Controlled) | Attenuation ($\Delta_{\text{ctrl}}$) | Relative reduction | Pairs with sig. attenuation ($p_{\text{FDR}} < 0.05$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `uniform_random` vs `complexity_exact` | 304 | 3,549.5 | +0.0170 | +0.0108 | +0.0063 | **-36.5%** | 215 / 304 |
| `uniform_random` vs `gc_exact` | 304 | 3,607.5 | +0.0168 | +0.0041 | +0.0127 | **-75.6%** | 219 / 304 |
| `uniform_random` vs `mononucleotide_exact` | 293 | 3,068.8 | +0.0125 | +0.0039 | +0.0086 | **-68.8%** | 251 / 293 |
| `uniform_random` vs `joint_gc_complexity_exact` | 304 | 3,072.2 | +0.0140 | +0.0021 | +0.0118 | **-85.0%** | 248 / 304 |

- **Homopolymers (`CCCCCCC`, `GGGGGGG`, `AAAAAAA`, `TTTTTTT`):** Controlling only GC (`gc_exact`) still leaves a residual for `CCCCCCC`/`GGGGGGG` (e.g., `convnext_noise_species`: `+0.0219`, $p = 1.2\times 10^{-12}$ because `gc_exact` matches non-homopolymeric 7-GC windows like `GCGCGCG`), whereas controlling homopolymer run length (`complexity_exact`) completely eliminates the effect (`CCCCCCC`: `+0.0039`, $p = 0.515$; `GGGGGGG`: `-0.0013`, $p = 0.767$). Under `mononucleotide_exact` (C4), all 11 homopolymer model–motif pairs are mathematically `unavailable`. Together, GC and homopolymer run length (`joint_gc_complexity_exact`) account for **85.0%** of the mean uniform-control perturbation effect (`+0.0140` $\to$ `+0.0021`), leaving a small but statistically detectable residual order-specific signal (`93/304` pairs at $N = 200{,}000$).

---

## 7. Statistical Validation (Note 27)

- **Test (`motifs.py:L79-L153, L652-L706`):** Paired, one-sided **Wilcoxon signed-rank test** (`alternative="greater"`, $H_0: \text{median}(\Delta p_{\text{motif}} - \Delta p_{\text{ctrl}}) \le 0$ vs. $H_1: > 0$) on repeat-averaged sequence-level differences.
- **Multiple testing:** **Benjamini–Hochberg FDR** (`alpha = 0.05`) applied **independently per model and per control strategy** across evaluated motifs.
- **Validation criteria (all three required):** (1) `p_fdr < 0.05`, (2) `mean_specific_drop > 0`, (3) `n_sequences >= 5`.
- **Bibliography gap (Note 27):** Neither **Wilcoxon (1945)** nor **Benjamini & Hochberg (1995)** is present in `paper/references.bib` yet.

---

## 8. Triplet-Composition Analysis (Notes 28, 29, 42 & 43)

- **Historical vs. Current protocol (`DIVERGENT`):**
  - **Historical (`short/codon_usage.ipynb`):** Reconstructed background from **50 test batches** (`NOT_RECOVERED` exact fragment count after incomplete batches) using **non-overlapping frame-0 triplets**, compared against **overlapping triplets** in validated motifs, and ran 10 uncorrected correlation tests (5 models × 2 coefficients; none survive Bonferroni or BH correction — Note 42).
  - **Current modular `nb08` (`Smoke Test Mode: False`, remote):** Explicitly demarcated as **`ExploratoryTripletComposition`** (not biological codon usage, as fragments lack annotated CDS/ORFs), sampled `max_rows = 1,000` test fragments (`part.0.parquet` stream), computed RSCU sensitivity across **`frame0`**, **`forward_3frames`**, and **`six_frames`** (`Table 9`), and evaluated `ATG`/`TAA`/`TAG`/`TGA` against a multinomial null (`Table 10`: observed/expected = `1/3.45` [0.29×], `1/4.66` [0.21×], `3/3.45` [0.87×], `1/3.45` [0.29×] — all depleted).
- **Recommendation:** Move triplet-composition / RSCU tables to **Supplementary Material** as an exploratory compositional audit.
- **Bibliography (Note 29):** `sharp1986codon` is present in `paper/references.bib`; `plotkin2011synonymous` is absent (optional if contextualizing codon bias).

---

## 9. Motif Co-occurrence Analysis (Note 44)

- **Presence matrix & Jaccard (`motifs.py:L778-L914`):** Binary presence/absence of candidate motifs across test fragments (`F.conv1d == 7`, forward strand), producing a symmetric Jaccard matrix (diagonal set to `1.0`, off-diagonal `J(u,v) = |M_u ∩ M_v| / |M_u ∪ M_v|`).
- **Orientation invariance & permutation test (`motifs.py:L979-L1060`, `nb08` Cell 7, `VERIFIED_EXECUTED` remotely):**
  - Historical `short/codon_usage.ipynb` took `np.triu(..., k=1)` top `200` edges and computed orientation-dependent Pearson $r$ treating the 200 pairs as independent (`DIVERGENT`).
  - Modular `nb08` audits `r_canonical`, `r_reversed`, `delta_r_orientation`, symmetric **ICC** (`icc_symmetric`), bidirectional correlation (`r_bidirectional`), and a **node-permutation null test** (`n_permutations = 1,000` shuffling motif scores across nodes, preserving network topology and motif reuse).
  - **Remote `nb08` Cell 7 result (`resnet50_species`, 15 motifs, `n_valid_edges = 37`):** `r_canonical = 0.1348`, `icc_symmetric = 0.1339`, `r_bidirectional = 0.1204`, **`p_permutation_null = 0.4695`** (**not significant**). Co-occurrence provides **no** statistically supported evidence of biological motif coordination and should be moved to Supplementary Material.

---

## 10. Hierarchical Entropy (Notes 38, 39 & 50)

- **Canonical verified artifact (`VERIFIED_EXECUTED`, synced locally & linked as `T7` in `configs/publication_c06.yaml`):** `results_reproduction/runs/m02-4475fdb49a714ae0/short/02/table7_hierarchical_entropy.csv` (`N = 133,235` uncorrupted species test fragments, `is_smoke_test = False`, raw pre-temperature-scaling softmax probabilities).
- **Species entropy (`calibration.py:L1140-L1225`):** Natural logarithm (**nats**; $\max H_{\text{species}} = \ln(13{,}683) \approx 9.5239$ nats), computed per fragment and averaged across all `133,235` fragments.
- **Genus aggregation & mass preservation (`calibration.py:L1236-L1265`, Procedure B — conditional renormalization):** Under partial ICTV taxonomy (`7,746` mapped species, `5,937` unmapped; `75,284` evaluated fragments with known true genus, `57,951` without), unmapped species are excluded and the remaining species probabilities are **renormalized to sum to 1.0** (`cond_species_probs`). Genus probabilities are summed via `scatter_add_` over `cond_species_probs` (preserving total mass $= 1.0$). **Both** $H_{\text{species, cond}}$ and $H_{\text{genus, cond}}$ are computed on this same conditional distribution, so $\Delta H_{\text{cond}} = H_{\text{species, cond}} - H_{\text{genus, cond}} \ge 0$ is mathematically valid as conditional entropy $H(\text{Species} \mid \text{Genus}, \text{mapped})$, while `mean_excluded_prob_mass` is explicitly logged. *(Supersedes `m02-e7498ed4b36d4acd`, which lacked renormalization and inflated $\Delta H$ to `3.49` nats.)*
- **Distinction from calibration (Note 50):** Entropy reduction measures dispersion of predicted probabilities across the taxonomic tree, **not** formal calibration (ECE/Brier/NLL are audited separately in `calibration_audit_noise.csv`).

---

## 11. Activation Entropy (Section 2.9 Reconciliation)

- **Extraction & formula (`calibration.py:L1170-L1186`, `VERIFIED_EXECUTED`):** Pre-classifier forward hook (`D = 2,048` for all 5 models — consistent with Section 2.9). Casts activations to FP32, computes $p_d = |z_d| / (\sum_{j=1}^{2048} |z_j| + \varepsilon)$, clamps at $\varepsilon$, computes Shannon entropy in **nats**, and normalizes by $\ln(2{,}048) \approx 7.6246$ to bound values in $[0, 1]$.

### 11.1. Verified Table 7 — Hierarchical & Activation Entropy (`m02-4475fdb49a714ae0/short/02`, $\epsilon = 0$, `VERIFIED_EXECUTED`)

| Model | Noise $\epsilon$ | Evaluated fragments ($n_{\text{total}}$ / $n_{\text{with genus}}$) | Species entropy $H_{\text{sp}}$ (nats) | Cond. $H_{\text{sp}}$ (nats) | Cond. $H_{\text{gen}}$ (nats) | Hierarchical gap $\Delta H_{\text{cond}}$ (nats) | Excluded prob. mass | Activation entropy (norm. $[0,1]$) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **ResNet50** | 0.00 | 133,235 / 75,284 | 0.5241 | 0.6546 | 0.5172 | 0.1374 | 0.0623 | 0.7443 |
| **ResNet50_F** | 0.00 | 133,235 / 75,284 | 6.0779 | 6.1520 | 4.7215 | 1.4305 | 0.4834 | 0.8656 |
| **ConvNeXt_Z** | 0.00 | 133,235 / 75,284 | 5.6693 | 6.0597 | 4.7777 | 1.2819 | 0.4649 | 0.9582 |
| **ConvNeXt_T** | 0.00 | 133,235 / 75,284 | 5.8170 | 6.2240 | 4.8245 | 1.3995 | 0.4777 | 0.9618 |
| **ConvNeXt_F** | 0.00 | 133,235 / 75,284 | 3.8987 | 4.6655 | 3.5827 | 1.0829 | 0.4292 | 0.9628 |

---

## 12. Historical versus Current Protocols

| Component | Historical (`full_loss_function.ipynb`, `codon_usage.ipynb`) | Current Modular (`nb07`, `nb08`, `m02/short/02`) | Status |
|---|---|---|---|
| Perturbation controls | Uniform random only | Full C0–C4 suite (`uniform_random`, `gc_exact`/`relaxed`, `complexity_exact`/`relaxed`, `joint_gc_complexity_exact`/`relaxed`, `mononucleotide_exact`) in `07b` (`c08-motifs-large-v1`) | `VERIFIED_EXECUTED` (synced) |
| Motif evaluation breadth | All unique motifs | **All 304 unique model–motif pairs** across **`200,000` stratified fragments** covering all `13,683` species (`c08-motifs-large-v1`) | `VERIFIED_EXECUTED` (synced) |
| Triplet background | 50 batches, frame 0 non-overlapping vs overlapping motifs | `1,000` fragments, `frame0`/`3frames`/`6frames` sensitivity (`ExploratoryTripletComposition`) | `DIVERGENT` |
| Co-occurrence statistics | Top 200 upper-triangle pairs, orientation-dependent Pearson, no permutation | Symmetric ICC + bidirectional $r$ + 1,000 node permutations ($p = 0.4695$, NS) | `VERIFIED_EXECUTED` (remote) |
| Hierarchical entropy | Unnormalized partial taxonomy | Conditional renormalization over mapped species + `excluded_prob_mass` (`m02-4475fdb49a714ae0`) | `VERIFIED_EXECUTED` (synced) |

---

## 13. Reproducibility and Artifact Status

- **Complete & synced in Git (`VERIFIED_EXECUTED`, `publication_eligible = True`):**
  - `T7`: `results_reproduction/runs/m02-4475fdb49a714ae0/short/02/table7_hierarchical_entropy.csv` (linked in `configs/publication_c06.yaml`).
  - **Note 41 Extended (`07b`):** `results_reproduction/runs/c08-motifs-large-v1/07b_composition_controlled_motifs/` (`N = 200,000`, `13,683` species, `304` pairs, commit `73c3489`, `amp_fp16`, `27,920 s`, peak VRAM `4,049 MB`, all CSV/JSON/MD/figures synced; `sequence_motif_effects.parquet` kept on cluster due to GitHub 100 MB limit) and `c08-motifs-pilot-v1` (`N = 2,048`, commit `ad5597a`, FP32, `594 s`).
- **Complete on remote server (outputs saved in notebooks, NOT synced to Git):** `nb08` (`manifest_08_triplets.json`, Tables 9–11, `figure_04`/`figure_05`). Legacy local `results_reproduction/motifs/motif_summary.parquet` is smoke-only and superseded by `c08-motifs-large-v1`. `T8–T11` and `F3–F5` in `configs/publication_c06.yaml` remain pending linkage.

---

## 14. Reviewer Notes Resolution Matrix

| Note | Reviewer demand | Evidence | Current status | Resolution category | Required textual change | Additional analysis required | Source |
|---|---|---|---|---|---|---|---|
| **27** | Cite Wilcoxon (1945) & BH (1995) | Both absent from `paper/references.bib`; both implemented in `motifs.py` | Missing in `.bib` | 2. Textual / BibTeX | Add & cite Wilcoxon (1945) and Benjamini & Hochberg (1995) | None | `motifs.py:L79-L153`, `references.bib` |
| **28** | Report background batch size / fragment count | Historical 50 batches unrecovered; modular `nb08` uses `1,000` test fragments | Resolved in `nb08` | 1. Resolved experimentally | Report exact fragment count (`1,000`) or move to Supplement | Sync `nb08` artifacts | `nb08` Cell 3 |
| **29** | Cite Sharp (1986) & check `plotkin2011synonymous`; non-translational RSCU | `sharp1986codon` in `.bib`; `plotkin2011synonymous` absent; `nb08` reframes as `ExploratoryTripletComposition` | Partially resolved | 2. Textual | Cite `\cite{sharp1986codon}`, state non-ORF exploratory scope, move to Supplement | None | `references.bib`, `nb08` Cell 3 |
| **39** | Specify entropy log base (nats vs bits) | Natural log (**nats**, $\max \approx 9.5239$) verified in `calibration.py` and `m02-4475fdb49a714ae0` | Resolved | 1. Resolved experimentally | State **nats** explicitly and document conditional renormalization | None | `m02-4475fdb49a714ae0/short/02/table7_hierarchical_entropy.csv` |
| **41** | Compositional controls (GC & complexity) for motifs | **`c08-motifs-large-v1` (`200k` fragments, `13,683` species, all `304` pairs, synced):** mean effect drops **-75.6%** under `gc_exact`, **-36.5%** under `complexity_exact`, **-68.8%** under `mononucleotide_exact`, and **-85.0%** under `joint_gc_complexity_exact` (`+0.0140` $\to$ `+0.0021`), with `93/304` small residual signals surviving joint exact control | **Resolved experimentally & synced** (`VERIFIED_EXECUTED`) | 1. Resolved experimentally | Report dominant compositional attenuation (~85%) alongside small residual order-specific signal (`93/304` joint exact; `136/293` mononucleotide exact) without claiming biological function | None (link `T8`/`F3` in `publication_c06.yaml`) | `results_reproduction/runs/c08-motifs-large-v1/07b_composition_controlled_motifs/` |
| **42** | Multiple testing (10 tests) & frame-0 vs overlapping triplets | `nb08` evaluates `frame0`/`3frames`/`6frames`; historical correlations NS after BH/Bonferroni | Resolved | 2. Textual / 5. Co-author decision | Move exploratory triplets to Supplement; report adjusted $p$-values | None | `nb08` Cell 3, `docs/motifs_and_triplet_composition_audit.md` |
| **44** | Pair non-independence & permutation test for co-occurrence | `nb08` Cell 7: symmetric ICC = `0.1339`, 1,000 node permutations **$p = 0.4695$ (NS)** | Resolved experimentally | 1. Resolved experimentally | Remove significance claim for co-occurrence; move to Supplement | Sync remote `nb08` | `nb08` Cell 7, `motifs.py:L979-L1060` |
| **38 / 50** | Entropy placement & distinction from calibration | `m02-4475fdb49a714ae0` cleanly separates entropy (`T7`) from calibration (`calibration_audit_noise.csv`) | Resolved | 2. Textual | Move hierarchical entropy to predictive uncertainty section; never equate entropy with calibration | None | `calibration.py`, `m02-4475fdb49a714ae0` |
| **02, 09, 10, 43, 58, 59** | Evaluation-centered scope, fragment dependence, non-translational framing, model confounders | Verified across audits 2.6–2.10 | Ongoing alignment | 2. Textual | Frame motifs as compositional detectors, avoid biological/causal claims | None | `AGENTS.md`, `docs/motifs_and_triplet_composition_audit.md` |

---

## 15. Methodological Limitations

1. **Weight-derived consensus 7-mers vs. biological motifs:** First-layer argmax consensus strings do not capture full PWM information, higher-layer receptive fields, or functional binding sites.
2. **Subset coverage in remote `nb07`:** Remote `nb07` evaluated only the top 10 unique motifs per model over `2,048` test fragments (not all 54–64 unique motifs), and did not run `complexity_matched`.
3. **Partial ICTV taxonomy in hierarchical entropy:** `5,937/13,683` species lack genus assignments (`mean_excluded_prob_mass = 0.06–0.48`), restricting conditional entropy comparison to `75,284/133,235` fragments (`56.5%`).
4. **Fragment-level dependence & architectural confounders (Notes 09, 10, 58):** Non-independent test fragments and unequal training regimes preclude causal biological or architectural attribution.

---

## 16. Missing Information

- Synchronization of remote non-smoke `nb07` and `nb08` artifacts (`results_reproduction/motifs/`) into Git and linking of `T8–T11` / `F3–F5` in `configs/publication_c06.yaml`.
- Execution of `complexity_matched` control (and expansion from top 10 to all unique motifs per model) if full-filter coverage is desired.
- Exact fragment count of the historical 50-batch background in `short/codon_usage.ipynb` (`NOT_RECOVERED`, superseded by `nb08`).

---

## 17. Recommended Manuscript Structure

- **Move Hierarchical & Activation Entropy** to a dedicated **Predictive Uncertainty and Calibration** subsection (alongside ECE/Brier/NLL from `m02/short/02`), keeping Section 2.10 strictly focused on **Interpretability of Learned Sequence Features**:
  1. *Filter-Derived Sequence Patterns*
  2. *Matched Perturbation Analysis* (uniform + GC-matched controls)
  3. *Statistical Assessment* (paired one-sided Wilcoxon + BH-FDR)
- **Transfer to Supplementary Material:** Exploratory triplet-composition / RSCU (`Table 9`, `Table 10`) and motif co-occurrence / node-permutation audit (`Table 11`).

---

## 18. Recommended Supplementary Material

- Full operational parameters of `nb07` and `nb08` (sample sizes, offset hashing, exact vs. `relaxed_1` GC-match coverage, and `complexity_matched` definition).
- Complete per-model, per-motif perturbation tables (`uniform_random` vs. `gc_matched` effects, $p$-values, BH-FDR verdicts).
- Exploratory triplet composition (`frame0`, `forward_3frames`, `six_frames` RSCU + `ATG`/STOP multinomial null check) and motif co-occurrence audit (symmetric ICC + 1,000 node-permutation null test).
- Full Table 7 conditional hierarchical entropy metrics including `mean_excluded_prob_mass`, `n_truth_with_genus`, and `n_truth_without_genus`.

---

## 19. Proposed LaTeX Draft (Section 2.10)

```latex
\subsection{Interpretability of Learned Sequence Features}
\label{subsec:interpretability}

\subsubsection{Filter-Derived Sequence Patterns}
To inspect sequence patterns emphasized by the five species-level classifiers (\texttt{ResNet50}, \texttt{ResNet50\_F}, \texttt{ConvNeXt\_Z}, \texttt{ConvNeXt\_T}, and \texttt{ConvNeXt\_F}), we extracted consensus $7$-mers directly from the shared first-layer convolutional stem (\texttt{conv1}, $64$ filters of width $7$ across the four canonical nucleotide channels A, C, G, and T). For each filter and position, the nucleotide with the largest signed weight was selected, followed by exact string deduplication to obtain candidate $7$-mer patterns per model. These consensus strings summarize first-layer filter weights rather than verified biological or regulatory motifs.

\subsubsection{Matched Perturbation Analysis}
Candidate $7$-mer occurrences were detected by exact forward-strand matching on uncorrupted species test fragments, excluding padding and ambiguous bases. For each sequence--motif pair containing at least one occurrence, we applied a paired perturbation test using five Monte Carlo repetitions (seed $42$). In each repetition, a random vector of mandatory base-substitution offsets $\delta \in \{1, 2, 3\}^7$ was applied modulo $4$ to all seven positions of a motif occurrence on one copy of the fragment and, using the identical offset vector, to a non-overlapping canonical $7$-bp control window within a separate copy of the same fragment. Because all seven bases are strictly altered, this localized perturbation protocol is distinct from the global Bernoulli resampling used in robustness testing (Section~\ref{subsec:corruption}).

To separate sequence-order contribution from local base-composition sensitivity, we evaluated paired controls within the same fragment across five matched regimes: (i) \emph{uniform random} non-overlapping canonical $7$-bp windows, (ii) \emph{GC-matched} windows matching exact G+C count ($|\Delta\text{GC}| = 0$, with $|\Delta\text{GC}| = 1$ sensitivity), (iii) \emph{complexity-matched} windows matching maximum homopolymer run length ($|\Delta\text{run}_{\max}| = 0$), (iv) \emph{joint GC and complexity-matched} windows satisfying both exact criteria simultaneously, and (v) \emph{mononucleotide-matched} windows sharing identical A, C, G, and T counts while differing in sequence from the pattern (mathematically unavailable for homopolymers). Control availability was audited prior to inference, and direct paired comparisons between uniform and composition-matched controls were performed on the exact common eligible fragment population using identical occurrences and substitution offsets. For each fragment $i$, perturbation effects were measured as the reduction in ground-truth softmax probability ($\Delta p_{\text{motif},i}$ and $\Delta p_{\text{ctrl},i}$), averaged across the five Monte Carlo repetitions prior to statistical testing to obtain the motif-specific effect $\Delta p_{\text{specific},i} = \overline{\Delta p}_{\text{motif},i} - \overline{\Delta p}_{\text{ctrl},i}$.

\subsubsection{Statistical Assessment}
Within each model and control policy, statistical support for positive motif-specific effects ($\Delta p_{\text{motif}} > \Delta p_{\text{ctrl}}$) was assessed across fragments using a paired, one-sided Wilcoxon signed-rank test \cite{wilcoxon1945individual}, with Benjamini--Hochberg false discovery rate (FDR) correction at $\alpha = 0.05$ \cite{benjamini1995controlling}. A pattern was classified as statistically supported under a given control only when $p_{\text{FDR}} < 0.05$, the mean specific effect was positive, and support reached at least five distinct fragments. Patterns significant under uniform random controls that lost significance under GC-matched controls were classified as compositionally confounded. Exploratory triplet-composition profiles (normalized via RSCU \cite{sharp1986codon} strictly as a frame-agnostic compositional descriptor on unannotated fragments) and motif co-occurrence node-permutation audits are detailed in the Supplementary Material.
% [GAP: Add bibtex entries wilcoxon1945individual and benjamini1995controlling to paper/references.bib; synchronize remote non-smoke nb07/nb08 artifacts into results_reproduction/motifs/ and link T8--T11 and F3--F5 in configs/publication_c06.yaml. Hierarchical and activation entropy (nats, conditional renormalization over mapped ICTV genera, Table 7 from m02-4475fdb49a714ae0) are recommended for placement in the Predictive Uncertainty and Calibration subsection.]
```
