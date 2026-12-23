# Methodological Audit — Section 2.9: Latent Space Extraction and Cluster Analysis

- **Repository:** `cnn_metagenome`
- **Audited Commit (`HEAD`):** `54135b1` (branch `main`)
- **Scope:** Strictly read-only audit of historical (`short/ICTV_latent_space-bkp.ipynb`) and modular (`src/viral_cnn/eval/latent.py`, `notebooks/reproduction/short/06_ictv_latent_space_and_hierarchy.ipynb`, `06b_latent_visualizations.ipynb`) latent-space extraction, KNN, Silhouette, hierarchical correspondence, UMAP visualization, and linear-probe bottleneck audits.
- **Note on section numbering:** In the v2 PDF (`paper/BioData_Minning___Matheus.pdf`), this topic appeared as Section 2.8; in the current revision structure, it is audited as **Section 2.9**.
- **Evidence classifications:** `VERIFIED_EXECUTED`, `VERIFIED_CODE`, `DIVERGENT`, `IMPLEMENTED_NOT_RUN`, `NOT_RECOVERED`, `NOT_APPLICABLE`.

---

## 1. Executive Summary

1. **Both historical and modular full-scale executions exist, with major methodological divergences (`VERIFIED_EXECUTED` / `DIVERGENT`):**
   - **Historical pipeline** (`short/ICTV_latent_space-bkp.ipynb`, `VERIFIED_EXECUTED` historically): Extracted 2,048-D embeddings for all 5 species models over all `1,706,270` uncorrupted species test fragments; ran transductive 80/20 cosine 5-NN independently per rank (`Order`, `Genus`, `species`); computed CPU cosine Silhouette on **50,000** uniformly random samples; computed parent–child correlations with `min_children = 1` (`2,321` genera, `74` orders); and fitted independent 2D UMAPs on all `1,706,270` points.
   - **Current modular pipeline C09** (`notebooks/reproduction/short/06_ictv_latent_space_and_hierarchy.ipynb`, remote execution `c09-20261122T165714316366` saved in notebook outputs, `is_smoke_test = False`, `VERIFIED_EXECUTED` remotely, though artifacts are not pulled to local `results_reproduction/` and `T5`/`T6` remain empty in `configs/publication_c06.yaml`): Evaluates the same 5 species models over `1,706,270` test fragments using curated ICTV+NCBI taxonomy (`main_taxonomy_hybrid_ictv_ncbi.parquet`, mapping `7,746/13,683` species to `2,320` genera and `4,583/13,683` species to `68` orders), applies **`min_children = 3`** in hierarchical correlations (`582` genera, `46` orders), adds an **independent Linear Probe** trained strictly on frozen train/validation embeddings (`1,706,270` test samples), and subsamples **5,000** random points for Silhouette (yielding only `737` valid species classes out of `4,173` sampled — `17.66%` valid class rate, `31.28%` retained samples!).
2. **Documentation bug in embedding dimensionality (`DIVERGENT`):** `docs/latent_space_audit.md` (line 16) erroneously states `$D=768$ for ConvNeXt`. Both `ResNet50_1D` and `HybridConvNeXt` (`short/utils/models.py:L201,L282`, `src/viral_cnn/models/`) produce **2,048-dimensional** pre-classifier vectors (`VERIFIED_CODE` / `VERIFIED_EXECUTED`).
3. **Linear Probe directly tests Note 52 ("classifier head bottleneck") (`VERIFIED_EXECUTED` in `c09-20261122T165714316366`):** When a fresh linear classifier is trained on frozen train/validation embeddings and evaluated on all `1,706,270` test fragments (`13,683` species), all three ConvNeXt backbones jump from `58.75%–61.52%` (native head) to **`87.36%–87.73%`** (`+25.8 to +28.8 pp`), whereas `ResNet50` drops from `84.88%` (native head) to `69.88%` (`-15.0 pp`) and `ResNet50_F` rises from `32.86%` to `69.91%`. This **partially supports** a head/optimization mismatch in ConvNeXt under its training regime, while **not** proving isolated architectural superiority (because training budgets, fragment-level genome overlap, and regularization were not controlled).
4. **Genome-disjoint KNN is `NOT_APPLICABLE` / infeasible on current test data:** `genome_independence` in `c09-20261122T165714316366` is explicitly `"unknown: genome IDs unavailable for test fragments"`. Separating test indices into 80/20 reference/query prevents self-neighbors (`overlap = 0`) but **does not** prevent fragments from the same source genome (or reverse complements) from appearing across reference and query.
5. **Silhouette representativeness limitation RESOLVED experimentally (`VERIFIED_EXECUTED` in `c09-sil-20261220T152802`, Note 25):** Notebook `06c_stratified_silhouette.ipynb` (`results_reproduction/runs/c09-sil-20261220T152802/06c_stratified_silhouette/`, commit `7431266`, `is_smoke_test = False`, `device = cuda`, FP32 exact) re-evaluated all 5 species models directly on the archived `c09-20261122T165714316366` test embeddings under **stratified sampling** (`max_samples = 50,000`, `seed = 42`), achieving **100.0% valid-class coverage with 0 excluded singletons** at every rank (`13,683/13,683` species, `41,049` embeddings; `2,320/2,320` ICTV genera, `48,720` embeddings; `68/68` ICTV orders, `40,954` embeddings), alongside a paired `n = 50,000` random baseline (`12,053/13,683` valid species, `1,275` singletons excluded). The species-level scores under stratified and random (`n = 50,000`) sampling agree within `0.004`, confirming that the near-zero/negative Silhouette values and cross-model ranking (`ConvNeXt_F ≈ ConvNeXt_T > ConvNeXt_Z >> ResNet50 > ResNet50_F`) are not artifacts of singleton dropout.
6. **Bibliography & manuscript cleanup (Notes 21, 22, 23, 26, 36, 37):** `mcinnes2018umap` is already in `paper/references.bib`; `zheng2024evaluating` is absent from `paper/references.bib` and should only be framed as an analogy (not direct validation of supervised classifiers); no complementary clustering metrics (Davies–Bouldin, Calinski–Harabasz) were computed and generic mentions must be removed; both Pearson $r$ and Spearman $\rho$ were computed and can be reported together (or Pearson placed in Supplementary Material).

---

## 2. Sources of Evidence

| Source | Role / Content | Status |
|---|---|---|
| `short/ICTV_latent_space-bkp.ipynb` (Cells 0–26) | Historical latent extraction, UMAP (all 1.7M), GPU cosine 5-NN, CPU Silhouette (50k), parent–child Spearman & Pearson (`2,321` genera / `74` orders) | `VERIFIED_EXECUTED` (historical) |
| `src/viral_cnn/eval/latent.py` (L1–L1500+) | Modular extraction, cosine KNN with identity audit, `evaluate_genome_disjoint_knn`, `evaluate_silhouette_with_audit` (`random`/`stratified`), `calculate_taxonomic_correlations`, `LinearProbeClassifier`, `export_umap_projection` | `VERIFIED_CODE` |
| `notebooks/reproduction/short/06_ictv_latent_space_and_hierarchy.ipynb` (Cells 0–8) | Saved remote full execution `c09-20261122T165714316366` (`is_smoke_test=False`, `1,706,270` test, full train/val for linear probe, Table 5, Table 6, linear probe audit) | `VERIFIED_EXECUTED` (remote; artifacts not synced locally) |
| `notebooks/reproduction/short/06b_latent_visualizations.ipynb` & `configs/reproduction_m03.yaml` | Paired UMAP visualization workflow (`latent_umap_max_samples: 100`, `latent_umap_max_genera: 10`) | `VERIFIED_EXECUTED` (remote `n06b-*`, qualitative only) |
| `notebooks/reproduction/short/06c_stratified_silhouette.ipynb` & `results_reproduction/runs/c09-sil-20261220T152802/` | Completed full GPU FP32 stratified & paired `n=50,000` random Silhouette audit over `c09-20261122T165714316366` test embeddings (`is_smoke_test=False`, commit `7431266`, 100% class coverage, 0 singletons) | `VERIFIED_EXECUTED` (synced locally) |
| `results_reproduction/runs/c09-*` (other local dirs) | Smoke test C09 runs (`is_smoke_test = True`) | Smoke only (excluded from science) |
| `configs/models.yaml` & `configs/publication_c06.yaml` | Canonical model registry; `T5` and `T6` currently have `artifact: ''` (unlinked) | `VERIFIED_CODE` / `DIVERGENT` (unlinked) |
| `docs/latent_space_audit.md`, `docs/m03_latent_space_visualizations.md` | Prior audit notes (contains erroneous `$D=768$` for ConvNeXt on L16) | `DIVERGENT` (dim typo) |
| `paper/BioData_Minning___Matheus.pdf` (Sec. 2.8 & 3.4), `paper/manuscript_review.tex`, `paper/references.bib` | Current v2 manuscript text, reviewer notes, and 8 BibTeX entries | Audited target |

---

## 3. Embedding Extraction

### 3.1. Extraction mechanics (Historical vs. Modular)
- **Evaluated models:** Exclusively the **5 species-level models** (`ResNet50`, `ResNet50_F`, `ConvNeXt_Z`, `ConvNeXt_T`, `ConvNeXt_F`). Genus-level models (`ResNet50 Genus`, `ConvNeXt Genus`) were **not** included in either historical or C09 latent analyses (`NOT_APPLICABLE`).
- **Exact extraction point (`VERIFIED_EXECUTED`):** In `short/ICTV_latent_space-bkp.ipynb` (Cell 5, `extract_latent_features`) and `src/viral_cnn/eval/latent.py:L398` (`extract_latent_embeddings`), a forward pre-hook (`target_model.fc.register_forward_pre_hook`) captures `inputs[0]` immediately **before** the linear classification layer `fc` — i.e., **after** `AdaptiveMaxPool1d`, flatten, and `self.dropout` (which acts as identity under `model.eval()`).
- **Effective dimensionality:** **`2,048`** for all 5 models (`ResNet50_1D` and `HybridConvNeXt` both have `fc_input_features = 2048`; `docs/latent_space_audit.md:L16` citing `768` for ConvNeXt is a documentation error).
- **Inference settings:**
  - Historical (`short/ICTV_latent_space-bkp.ipynb`, Cells 0, 1, 4, 5): `model.eval()`, `torch.inference_mode()`, `torch.compile(model)`, `torch.set_float32_matmul_precision('high')`, FP32 (no `autocast`), `BATCH_SIZE = 8,192`, `DaskCuDFIntegerDataset`, stored as Parquet (`results_latent/features_<model>.parquet`, float32) paired with `umap_<model>.parquet` (`species_id`).
  - Modular C09 (`notebooks/reproduction/short/06`, Cells 1–3, `c09-20261122T165714316366`): `model.eval()`, `torch.inference_mode()`, `batch_size = 512`, `ParquetCPUDataset` across all 256 test partitions (`1,706,270` uncorrupted species test fragments, `13,683` classes), plus train (`13,650,160`) and validation (`1,706,271`) splits solely for the linear probe; stored as versioned Parquet + SHA-256 JSON manifests (`features_<variant>_<split>_<hash>.parquet`).
- **Normalization before analysis:** Raw extracted embeddings are **not** L2-normalized before storage or before UMAP; L2 normalization (`F.normalize(p=2, dim=1)`) is applied on-the-fly inside GPU cosine KNN (`ICTV_latent_space-bkp.ipynb` Cell 12; `latent.py:L551`), and cosine distance in Silhouette/UMAP normalizes internally.

### 3.2. Model-by-Model Extraction Table (`VERIFIED_EXECUTED`)

| Variant (Article) | Modular ID | Checkpoint (`configs/models.yaml`) | Extraction point | Dim | Precision / Mode | Source split & $N$ | Same fragments across models? | Storage / Normalization |
|---|---|---|---|---:|---|---|---|---|
| **ResNet50** | `resnet_clean_species` | `best_resnet_classifier__fast_phase4.pt` (`8512a2b6...`) | Pre-`fc` hook (post-pool/dropout) | 2,048 | FP32, `eval()`, `inference_mode()` | Clean species test, `1,706,270` (`13,683` cls) | Yes (`256` test parquets) | Parquet float32; L2-norm inside KNN |
| **ResNet50_F** | `resnet_noise_species` | `finetune_noise_14.pt` (`5f716c62...`) | Pre-`fc` hook (post-pool/dropout) | 2,048 | FP32, `eval()`, `inference_mode()` | Clean species test, `1,706,270` (`13,683` cls) | Yes | Parquet float32; L2-norm inside KNN |
| **ConvNeXt_Z** | `convnext_zero_species` | `best_convnext_phase3_restarts_v2.pt` (`6a50a4ed...`) | Pre-`fc` hook (post-pool/dropout) | 2,048 | FP32, `eval()`, `inference_mode()` | Clean species test, `1,706,270` (`13,683` cls) | Yes | Parquet float32; L2-norm inside KNN |
| **ConvNeXt_T** | `convnext_transfer_species` | `best_convnext_classifier_fast_phase4_2_restarts.pt` (`a2e20bd0...`) | Pre-`fc` hook (post-pool/dropout) | 2,048 | FP32, `eval()`, `inference_mode()` | Clean species test, `1,706,270` (`13,683` cls) | Yes | Parquet float32; L2-norm inside KNN |
| **ConvNeXt_F** | `convnext_noise_species` | `finetune_noise_7.pt` (`6d31351a...`) | Pre-`fc` hook (post-pool/dropout) | 2,048 | FP32, `eval()`, `inference_mode()` | Clean species test, `1,706,270` (`13,683` cls) | Yes | Parquet float32; L2-norm inside KNN |

---

## 4. KNN Evaluation Protocol (Notes 24 & 52)

### 4.1. Partitioning (`VERIFIED_EXECUTED`)
- **Origin & ratio:** Held-out species test embeddings split **80% reference / 20% query** via `sklearn.model_selection.train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)` (historical Cell 12) and stratified 80/20 split in `evaluate_cosine_knn` (`src/viral_cnn/eval/latent.py:L551`).
- **Verified executed counts in C09 (`c09-20261122T165714316366`, `nb06 Cell 04`):**
  - **Species:** `1,706,270` eligible (`0` excluded), `13,683` valid classes $\implies$ Reference = **`1,364,993`**, Query = **`341,277`**, ID overlap = **`0`**.
  - **Genus:** `965,554` eligible (`740,716` excluded due to unmapped ICTV Genus), `2,320` valid classes $\implies$ Reference = **`772,429`**, Query = **`193,125`**, ID overlap = **`0`**.
  - **Order:** `571,447` eligible (`1,134,823` excluded due to unmapped ICTV Order), `68` valid classes $\implies$ Reference = **`457,159`**, Query = **`114,288`**, ID overlap = **`0`**.
- **Shared partitioning across models:** Identical reference/query row indices per taxonomic rank across all 5 models (deterministic `seed = 42` over identical label vectors).

### 4.2. KNN Implementation (`VERIFIED_EXECUTED`)
- **$k$:** `5`.
- **Metric & normalization:** Exact cosine similarity via L2 normalization (`F.normalize(..., p=2, dim=1)`, default `eps=1e-12` preventing division by zero on zero-norm vectors) followed by exact dense matrix multiplication (`torch.mm(X_batch, X_train_t.T)`) on **GPU** (exact search, not approximate).
- **Batching / chunking:** Historical used `batch_size = 1,000` (default) / `2,000` (Cells 13–15); C09 uses bounded-workspace query chunking (`latent_knn_query_batch_size = 4,096`, `latent_knn_workspace_mb = 1,024`).
- **Voting & tie-breaking:** Unweighted uniform majority vote among the $k=5$ neighbors via `torch.mode(topk_labels, dim=1)`, which breaks ties deterministically by **smallest encoded class index (`min_index`)**. C09 also computes `KNN_Top5` ("true label appears among the 5 requested nearest-neighbor labels").
- **Missing classes in reference:** Stratified 80/20 splitting guarantees every class with $\ge 2$ samples appears in reference; singletons are excluded if any exist (`KNN_Unavailable_Reason = None` across all 15 C09 evaluations).

### 4.3. Hierarchical taxonomic evaluation — **Procedure C (`VERIFIED_EXECUTED`)**
Both historical (`short/ICTV_latent_space-bkp.ipynb`, Cells 12–15) and modular C09 (`nb06 Cell 04`) execute **Procedure C: independent KNN searches per taxonomic level** (`Species`, `Genus`, `Order`). For each level, species labels are mapped to the target rank, unmapped rows are dropped (in C09), a rank-specific stratified 80/20 split is created, and an independent 5-NN search and majority vote is performed.

### 4.4. Fragment dependence & genome-disjoint feasibility (Note 24)
- **No genome-level separation:** Neither historical nor C09 excludes identical sequences, reverse complements, or overlapping windows from the same source genome between the 80% test-reference and 20% test-query sets.
- **Infeasibility on current data (`VERIFIED_EXECUTED`):** `docs/dataset_manifest.md` and `c09-20261122T165714316366` (`"genome_independence": "unknown: genome IDs unavailable for test fragments"`) confirm that `species_seqs.csv` lacks NCBI accession IDs and genomic coordinates. Although `evaluate_genome_disjoint_knn` is implemented in `src/viral_cnn/eval/latent.py:L797` (`IMPLEMENTED_NOT_RUN`), it cannot be run on the existing test fragments without external genome-to-fragment reconstruction. Reference/query index disjointness (`overlap = 0`) eliminates self-neighbors only, **not** same-genome neighborhood inflation.

---

## 5. Silhouette Evaluation Protocol (Notes 22 & 25)

- **Implementation:** Historical (`short/ICTV_latent_space-bkp.ipynb`, Cell 12) used `sklearn.metrics.silhouette_score` and `silhouette_samples` with `metric='cosine'` on CPU; C09 (`src/viral_cnn/eval/latent.py:L919-L1055`, `compute_cosine_silhouette_fast` & `evaluate_silhouette_with_audit`) computes exact cosine Silhouette in the original **2,048-D** space.
- **Sampling & singletons (`VERIFIED_EXECUTED` across three regimes):**
  - **Historical** (`short/ICTV_latent_space-bkp.ipynb`, Cell 12): `sample_size = 50,000`, uniform random (`rng = np.random.default_rng(42)`). Singletons excluded via `mask` (`NaN` in per-cluster outputs). Exact per-model singleton counts were not printed historically (`NOT_RECOVERED` from notebook stdout).
  - **C09 initial run** (`c09-20261122T165714316366`): `n = 5,000` random samples (`737/13,683` valid species, `3,436` singletons excluded, `31.28%` sample retention).
  - **06c Stratified & Paired 50k Audit (`c09-sil-20261220T152802`, `VERIFIED_EXECUTED`, synced locally):** Reused the exact `c09-20261122T165714316366` test embeddings (`embedding_sha256s` verified in `manifest.json`) under exact IEEE FP32 GPU GEMM (`torch.set_float32_matmul_precision("highest")`), evaluating both:
    - **Stratified (`max_samples = 50,000`, `seed = 42`):** **100.0% valid-class coverage, 0 singletons excluded** across all ranks (`41,049` species embeddings = 3/species across all `13,683` species; `48,720` genus embeddings = 21/genus across all `2,320` ICTV genera; `40,954` order embeddings across all `68` ICTV orders).
    - **Paired Random (`n = 50,000`, `seed = 42`):** `12,053/13,683` valid species (`88.09%` rank coverage, `1,275` singletons excluded, `48,725` evaluated = `97.45%`); `2,304/2,320` valid genera (`99.31%`, `12` singletons); `68/68` valid orders (`100.0%`, `0` singletons).
- **Complementary metrics (Note 22):** Neither Davies–Bouldin nor Calinski–Harabasz was implemented or executed anywhere in historical or modular pipelines (`NOT_APPLICABLE`). Generic mentions of "complementary cluster-quality measures" must be removed from the manuscript.

### 5.1. Silhouette Coverage & Scores — Completed 06c Audit (`c09-sil-20261220T152802`, `VERIFIED_EXECUTED`)

| Model | Rank | Stratified Evaluated ($N$ / Valid Classes / Singletons) | Silhouette **Stratified** (`06c`) | Random 50k Evaluated ($N$ / Valid Classes / Singletons) | Silhouette **Random 50k** (`06c`) | Silhouette C09 Random 5k | Silhouette Historical 50k |
|---|---|---|---:|---|---:|---:|---:|
| ResNet50 | Species | 41,049 / **13,683 (100%)** / **0** | **-0.1822** | 48,725 / 12,053 (88.1%) / 1,275 | -0.1861 | -0.1274 | -0.1882 |
| ResNet50_F | Species | 41,049 / **13,683 (100%)** / **0** | **-0.1836** | 48,725 / 12,053 (88.1%) / 1,275 | -0.1884 | -0.1294 | -0.1887 |
| ConvNeXt_Z | Species | 41,049 / **13,683 (100%)** / **0** | **-0.0470** | 48,725 / 12,053 (88.1%) / 1,275 | -0.0484 | -0.0198 | -0.0495 |
| ConvNeXt_T | Species | 41,049 / **13,683 (100%)** / **0** | **-0.0359** | 48,725 / 12,053 (88.1%) / 1,275 | -0.0359 | -0.0074 | -0.0366 |
| ConvNeXt_F | Species | 41,049 / **13,683 (100%)** / **0** | **-0.0377** | 48,725 / 12,053 (88.1%) / 1,275 | -0.0376 | -0.0074 | -0.0376 |
| ResNet50 | Genus | 48,720 / **2,320 (100%)** / **0** | **-0.0768** | 49,988 / 2,304 (99.3%) / 12 | -0.1317 | -0.1535 | -0.1813 |
| ResNet50_F | Genus | 48,720 / **2,320 (100%)** / **0** | **-0.0921** | 49,988 / 2,304 (99.3%) / 12 | -0.1444 | -0.1628 | -0.1962 |
| ConvNeXt_Z | Genus | 48,720 / **2,320 (100%)** / **0** | **-0.0157** | 49,988 / 2,304 (99.3%) / 12 | -0.0451 | -0.0554 | -0.0781 |
| ConvNeXt_T | Genus | 48,720 / **2,320 (100%)** / **0** | **-0.0108** | 49,988 / 2,304 (99.3%) / 12 | -0.0375 | -0.0474 | -0.0739 |
| ConvNeXt_F | Genus | 48,720 / **2,320 (100%)** / **0** | **-0.0102** | 49,988 / 2,304 (99.3%) / 12 | -0.0372 | -0.0469 | -0.0728 |
| ResNet50 | Order | 40,954 / **68 (100%)** / **0** | **-0.0310** | 50,000 / 68 (100%) / 0 | -0.0444 | -0.0709 | -0.0855 |
| ResNet50_F | Order | 40,954 / **68 (100%)** / **0** | **-0.0402** | 50,000 / 68 (100%) / 0 | -0.0504 | -0.0739 | -0.0936 |
| ConvNeXt_Z | Order | 40,954 / **68 (100%)** / **0** | **-0.0076** | 50,000 / 68 (100%) / 0 | -0.0186 | -0.0256 | -0.0459 |
| ConvNeXt_T | Order | 40,954 / **68 (100%)** / **0** | **-0.0040** | 50,000 / 68 (100%) / 0 | -0.0157 | -0.0235 | -0.0483 |
| ConvNeXt_F | Order | 40,954 / **68 (100%)** / **0** | **-0.0038** | 50,000 / 68 (100%) / 0 | -0.0155 | -0.0245 | -0.0448 |

### 5.2. Representativeness resolution (Note 25)
Stratified sampling in `c09-sil-20261220T152802` completely resolves singleton dropout (`0` excluded singletons, `100.0%` valid-class coverage at Species, Genus, and Order). Crucially, at the Species level, stratified scores match paired `n = 50,000` random scores within `0.004` across all five models (and match historical `50,000` scores within `0.006`), confirming that negative/near-zero global Silhouette scores are an intrinsic geometric property of the 2,048-D representations rather than a subsampling artifact. At Genus and Order levels, equal-per-class weighting shifts Silhouette upward relative to frequency-weighted random sampling (e.g., `ConvNeXt_F` Genus `-0.0372` $\to$ `-0.0102`; `ResNet50` Genus `-0.1317` $\to$ `-0.0768`) while preserving the exact same cross-model ranking.

---

## 6. Hierarchical Correspondence Analysis (Notes 36 & 37)

- **Taxonomy mapping:** Historical used `main_taxonomy_hybrid_CLEANSED.parquet` (`short/ICTV_latent_space-bkp.ipynb`, Cell 9); C09 used `main_taxonomy_hybrid_ictv_ncbi.parquet` (`nb06 Cell 02`). Both verified zero multi-parent inconsistencies (`Species with multiple genera: 0`, `Genera with multiple orders: 0` in Cell 26).
- **Why `2,321` (historical) / `2,320` (C09) genera instead of `2,702`?** Confirmed by `nb06 Cell 08` (`taxonomy_rank_coverage`): of the `13,683` species in the species dataset, only **`7,746` species** map to a curated ICTV Genus (`5,937` species are unmapped/excluded), and those `7,746` species span **`2,320` unique genera** (`2,321` in the historical cleansed file). The `2,702` figure belongs to the separate `genus_seqs.csv` dataset, not the ICTV-mapped genera of `species_seqs.csv`. Furthermore, in C09 (`nb06 Cell 05`), `min_children = 3` filters the `2,320` genera down to **`582` multi-species genera** (and `68` orders down to **`46` multi-genus orders**), whereas the historical notebook used `min_children = 1` (`2,321` genera and `74` orders).
- **Why Silhouette parent counts varied across models historically (`2,154–2,166` genera; `73–74` orders):** Because Silhouette excluded singletons and required both child and parent Silhouette values to be non-`NaN`; minor differences in `NaN` availability across models produced slightly different parent counts.
- **Aggregation:** Unweighted arithmetic mean of child taxa metrics per parent (`groupby("Parent_Taxon").agg(Child_KNN=("KNN_Accuracy", "mean"))`), computed independently for KNN and Silhouette.
- **Pearson vs. Spearman (Note 37):** Both **Pearson $r$** and **Spearman $\rho$** (with $p$-values) were computed and saved in BOTH historical (`Cells 21–22`) and C09 (`nb06 Cell 05`). Pearson was omitted from Table 6 in the v2 manuscript despite being mentioned in Methods — either include Pearson in Table 6 / Supplementary Material or remove its mention from the main text.
- **Reconciliation of `0.8496` for `ConvNeXt_T` (Note 36):** Confirmed in `short/ICTV_latent_space-bkp.ipynb` Cell 21: `Spearman_KNN = 0.849636` (`Pearson_KNN = 0.865560`, `N = 2,321`). The historical range across the 5 models is `0.8496–0.8828` (Species→Genus) and `0.9178–0.9439` (Genus→Order), which explains why the v1 text interval `0.854–0.882` erroneously excluded `ConvNeXt_T`.

### 6.1. Consolidated Hierarchical Correlation Table (KNN)

| Model | Metric | Relationship | $N$ pairs (Hist.) | Spearman $\rho$ (Hist.) | Pearson $r$ (Hist.) | $N$ pairs (C09, $\ge 3$ children) | Spearman $\rho$ (C09) | Pearson $r$ (C09) | Source |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| ResNet50 | KNN | Species→Genus | 2,321 | 0.882810 | 0.925108 | 582 | 0.868106 | 0.843298 | Hist. c21 / C09 `nb06` c5 |
| ResNet50_F | KNN | Species→Genus | 2,321 | 0.874269 | 0.920810 | 582 | 0.863457 | 0.827991 | Hist. c21 / C09 `nb06` c5 |
| ConvNeXt_Z | KNN | Species→Genus | 2,321 | 0.864878 | 0.885775 | 582 | 0.825019 | 0.749847 | Hist. c21 / C09 `nb06` c5 |
| ConvNeXt_F | KNN | Species→Genus | 2,321 | 0.854120 | 0.864255 | 582 | 0.788368 | 0.709353 | Hist. c21 / C09 `nb06` c5 |
| ConvNeXt_T | KNN | Species→Genus | 2,321 | **0.849636** | 0.865560 | 582 | 0.790460 | 0.710116 | Hist. c21 / C09 `nb06` c5 |
| ConvNeXt_Z | KNN | Genus→Order | 74 | 0.943851 | 0.919888 | 46 | 0.934119 | 0.874979 | Hist. c22 / C09 `nb06` c5 |
| ConvNeXt_F | KNN | Genus→Order | 74 | 0.940987 | 0.913540 | 46 | 0.929517 | 0.838845 | Hist. c22 / C09 `nb06` c5 |
| ConvNeXt_T | KNN | Genus→Order | 74 | 0.937641 | 0.900400 | 46 | 0.943505 | 0.818545 | Hist. c22 / C09 `nb06` c5 |
| ResNet50 | KNN | Genus→Order | 74 | 0.935192 | 0.940225 | 46 | 0.969288 | 0.925935 | Hist. c22 / C09 `nb06` c5 |
| ResNet50_F | KNN | Genus→Order | 74 | 0.917842 | 0.912751 | 46 | 0.936479 | 0.892156 | Hist. c22 / C09 `nb06` c5 |

---

## 7. UMAP Visualization (Notes 21, 23 & 26)

- **Parameters (`VERIFIED_EXECUTED`):** `umap-learn` (`from umap import UMAP`), `n_components = 2`, `n_neighbors = 15`, `min_dist = 0.1`, `metric = 'cosine'`, `random_state = 42`, default spectral initialization, no explicit L2 pre-normalization.
- **Fit scope (`DIVERGENT` between historical and M03):**
  - **Historical (`short/ICTV_latent_space-bkp.ipynb`, Cells 6, 10, 11):** Fitted **independently per model** on **all `1,706,270` test embeddings** without pre-subsampling, colored by `Genus` and `Order`.
  - **Modular M03 (`configs/reproduction_m03.yaml`, `06b_latent_visualizations.ipynb`):** Paired visualization subsample (`latent_umap_max_samples: 100` per genus across `latent_umap_max_genera: 10`), fitted independently per model (`qualitative_disclaimer: "QUALITATIVE ONLY: independently fitted 2D projections; axes are not aligned"`).
- **Interpretation:** Because each model has an independent non-linear 2D projection, absolute coordinates, distances, and cluster areas are **not** comparable across models. UMAP is strictly qualitative visualization.
- **Bibliography (Notes 21 & 23):**
  - `mcinnes2018umap` (McInnes, Healy, & Melville, 2018, `arXiv:1802.03426`) is **already present** in `paper/references.bib` (`VERIFIED_CODE`).
  - `zheng2024evaluating` is **not** in `paper/references.bib`. As noted in Note 23, it studies unsupervised embeddings of genomic intervals rather than supervised sequence classifiers; if retained, frame strictly as an analogy ("consistent with") or omit.
- **Redundancy (Note 26):** Already resolved in v2 by removing the third repetition of the qualitative-only UMAP disclaimer.

---

## 8. KNN versus Classification Head (Note 52)

### 8.1. Quantitative comparison across all 5 species models (`VERIFIED_EXECUTED`)

| Model | Native Head Test Acc ($N=1,706,270$, clean) | Historical 5-NN Species Acc ($N_q=341,254$) | C09 5-NN Species Acc ($N_q=341,277$) | C09 Linear Probe Test Acc ($N=1,706,270$, frozen train/val) | C09 Linear Probe Macro-F1 | Probe − Native ($\Delta$ pp) |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet50** | **84.88%** (`0.848799`) | 51.96% | 52.02% | 69.88% (`0.698813`) | 69.99% | `-15.00` |
| **ResNet50_F** | **32.86%** (`0.328555`) | 53.49% | 53.54% | 69.91% (`0.699070`) | 69.70% | `+37.05` |
| **ConvNeXt_Z** | **59.18%** (`0.591757`) | 62.71% | 62.51% | **87.73%** (`0.877313`) | 87.70% | `+28.56` |
| **ConvNeXt_T** | **58.75%** (`0.587504`) | 63.01% | 62.90% | **87.50%** (`0.875012`) | 87.47% | `+28.75` |
| **ConvNeXt_F** | **61.52%** (`0.615158`) | 62.85% | 62.67% | **87.36%** (`0.873593`) | 87.34% | `+25.84` |

### 8.2. Assessment of the "classifier head bottleneck" hypothesis
- **Verdict:** **Partially supported (`VERIFIED_EXECUTED` via C09 linear probe, with strict confounders).**
- **Why partially supported:** Unlike the transductive 80/20 test KNN (which uses different decision rules, reference labels from the test set, and only 20% of test samples), the C09 `LinearProbeClassifier` (`nb06 Cell 06`, `c09-20261122T165714316366`) was trained strictly on **frozen train/validation embeddings** and evaluated on the **exact same `1,706,270` test fragments** as the native classification heads. The `+25.8 to +28.8 pp` jump for all three ConvNeXt variants (`58.8–61.5%` $\to$ `87.4–87.7%`) provides direct empirical evidence that ConvNeXt's frozen 2,048-D representations are substantially more linearly separable on this split than its native classification head achieved under its historical training schedule.
- **Why NOT conclusively proved as an architectural property:** (i) Training budgets, schedulers, label smoothing, and parameter counts differed between ResNet50 and ConvNeXt (Note 58); (ii) the 80/10/10 fragment split has ~95.91% sequence/reverse-complement overlap with training fragments (Notes 09–10), so high linear separability on this split reflects closed-set fragment memorization/recognition rather than unseen-genome generalization; (iii) the probe's lower accuracy on clean ResNet50 (`69.88%` vs `84.88%` native head) shows that a fixed-budget linear probe is itself sensitive to probe optimization hyperparameters.

---

## 9. Historical versus Current Results

| Dimension | Historical (`short/ICTV_latent_space-bkp.ipynb`) | Current C09 (`nb06`, `c09-20261122T165714316366`) | Status |
|---|---|---|---|
| Species 5-NN Top-1 | `51.96%–63.01%` | `52.02%–62.90%` (concordant within `0.2 pp`) | `VERIFIED_EXECUTED` |
| Genus 5-NN Top-1 | `67.98%–80.88%` (unfiltered `taxonomy_df`) | `57.46%–75.47%` (strict ICTV mapped `965,554` rows, `740,716` unmapped excluded) | `DIVERGENT` (taxonomy filter) |
| Order 5-NN Top-1 | `73.79%–86.50%` | `74.46%–90.51%` (strict ICTV mapped `571,447` rows, `1,134,823` excluded) | `DIVERGENT` (taxonomy filter) |
| Silhouette sample size | `50,000` random | C09: `5,000` random; **06c (`c09-sil-20261220T152802`): `50,000` stratified (100% class coverage, 0 singletons) + paired `50,000` random** | `VERIFIED_EXECUTED` (synced locally) |
| Hierarchical `N_taxa` | `2,321` genera / `74` orders (`min_children=1`) | `582` genera / `46` orders (`min_children=3`) | `DIVERGENT` |
| Linear Probe audit | Not implemented | Executed (`N=1,706,270`, ConvNeXt `87.4–87.7%`, ResNet50 `69.9%`) | `VERIFIED_EXECUTED` (remote) |
| Publication link (`publication_c06.yaml`) | Not linked | `T5` and `T6` currently empty (`artifact: ''`) | Pending sync |

---

## 10. Reproducibility and Artifact Status

- **Complete synced 06c Stratified Silhouette execution (`VERIFIED_EXECUTED`):** `run_id = c09-sil-20261220T152802`, commit `743126643516eee74b0ccb1c88952d1193f6d4a4`, timestamp `2026-12-20T18:51:30Z`, `is_smoke_test = False`, `device = cuda`, Python `3.12.9`, PyTorch `2.10.0.dev20250926+cu128`, CUDA `12.8`, `seed = 42`, `max_samples = 50,000`, `protocol = c09_stratified_silhouette_v1`. All artifacts (`table5_stratified_silhouette.csv`, `silhouette_comparison_random_vs_stratified.csv`, 15 `per_cluster_silhouette_*.csv`, `manifest.json` with SHA-256 hashes of all 5 `c09-20261122T165714316366` test embedding parquets) are committed and verified locally in `results_reproduction/runs/c09-sil-20261220T152802/06c_stratified_silhouette/`.
- **Complete remote C09 execution:** `run_id = c09-20261122T165714316366`, saved inside `notebooks/reproduction/short/06_ictv_latent_space_and_hierarchy.ipynb` (`is_smoke_test = False`, `models_evaluated = 5`, `table5_entries = 15`, `table6_entries = 10`, `probe_variants = 5`, `umap_exported = True`, `N = 1,706,270`, `seed = 42`, `genome_independence = "unknown"`). Its standalone CSV/JSON artifacts have not yet been pulled locally, and `configs/publication_c06.yaml` still has empty paths for `T5` and `T6`.
- **Implemented but not run (`IMPLEMENTED_NOT_RUN`):** `evaluate_genome_disjoint_knn` (`latent.py:L797`, blocked by missing genome IDs in test fragments).

---

## 11. Reviewer Notes Resolution Matrix

| Nota | Demanda do revisor | Evidência encontrada | Estado atual | Classificação | Alteração textual necessária | Análise complementar necessária | Arquivos relacionados |
|---|---|---|---|---|---|---|---|
| **21** | Referência original do UMAP | `mcinnes2018umap` já presente em `paper/references.bib` | Resolvida no `.bib` | 2. Resolúvel por adequação textual | Citar `\cite{mcinnes2018umap}` na Seção 2.9 | Nenhuma | `paper/references.bib` |
| **22** | Métricas complementares de agrupamento | Nenhuma (sem Davies–Bouldin/Calinski–Harabasz no código) | Pendente | 2. Resolúvel por adequação textual | Remover menção genérica a "complementary cluster-quality measures" | Nenhuma | `short/ICTV_latent_space-bkp.ipynb`, `src/viral_cnn/eval/latent.py` |
| **23** | Pertinência de `zheng2024evaluating` | Ausente de `paper/references.bib`; trata de intervalos genômicos não supervisionados | Pendente | 2. Resolúvel por adequação textual | Omitir ou manter estritamente como analogia ("consistent with") | Nenhuma | `paper/BioData_Minning___Matheus.pdf` |
| **24** | Independência entre referência e consulta KNN (transversal com Notas 09, 10) | `genome_independence = "unknown"`; sem accessions/coordenadas em `species_seqs.csv` | Limitação estrutural confirmada | 2. Resolúvel por adequação textual (4 se reconstruir dataset por genoma) | Explicitar que split 80/20 evita auto-vizinho mas não independência de genoma | Inviável sem reconstruir dataset com accessions | `docs/dataset_manifest.md`, `notebooks/reproduction/short/06` |
| **25** | Representatividade da amostra do Silhouette | **Resolvida em `c09-sil-20261220T152802` (`06c`):** estratificado `max_samples=50k` atingiu **100% de cobertura** (`13,683` espécies, `2,320` gêneros, `68` ordens, `0` singletons) e concordou com aleatório `50k` em `<= 0.004` em Species | **Resolvida experimentalmente** (`VERIFIED_EXECUTED`) | 1. Resolvida experimentalmente, ainda não incorporada | Reportar Silhouette estratificado (e sensibilidade vs. aleatório 50k no suplementar) com 100% de cobertura de classes | Nenhuma | `results_reproduction/runs/c09-sil-20261220T152802/`, `notebooks/reproduction/short/06c_stratified_silhouette.ipynb` |
| **26** | Redundância da justificativa do UMAP | 3ª repetição já removida na v2 | Resolvida | 2. Resolúvel por adequação textual | Manter única declaração qualitativa na Seção 2.9 | Nenhuma | `paper/BioData_Minning___Matheus.pdf` |
| **36** | Correlações, arredondamento (`0.8496`) e nº de táxons (`2,321` vs `2,702` vs `582`) | `0.849636` confirmado em `ICTV_latent_space-bkp.ipynb` c21; `2,320/2,321` = gêneros mapeados em ICTV; `582` = `min_children=3` em C09 | Resolvida experimentalmente | 1. Resolvida experimentalmente / 5. Decisão dos coautores (histórico `min_children=1` vs C09 `min_children=3`) | Corrigir intervalos no texto e explicar origem de `2,320/2,321` ou `582` | Sincronizar CSVs de `c09-20261122T165714316366` se adotar C09 | `short/ICTV_latent_space-bkp.ipynb` c21–22, `nb06` c5 |
| **37** | Pearson vs. Spearman | Ambos calculados em histórico e C09 | Resolvida experimentalmente | 1. Resolvida experimentalmente | Incluir Pearson $r$ no suplementar/Tabela 6 ou remover menção do texto | Nenhuma | `short/ICTV_latent_space-bkp.ipynb` c21–22, `nb06` c5 |
| **52** | Comparação KNN vs. cabeça classificadora (transversal com Nota 58) | Linear probe C09 executado (`nb06` c6): ConvNeXt `87,4–87,7%` vs cabeça `58,8–61,5%`; ResNet50 `69,9%` vs `84,9%` | Resolvida experimentalmente (remoto) | 1. Resolvida experimentalmente, ainda não incorporada | Incorporar linear probe na Seção 2.9/Resultados e qualificar fatores de confusão (Nota 58) | Sincronizar `linear_probe_audit.csv` de `c09-20261122T165714316366` | `nb06 Cell 06`, `src/viral_cnn/eval/latent.py:L1191` |

---

## 12. Methodological Limitations

1. **Transductive test-set KNN and fragment-level genome overlap (Notes 09, 10, 24):** Splitting the held-out test set 80/20 removes self-neighbors (`overlap = 0`) but does not guarantee genome-disjointness because `species_seqs.csv` lacks genome accessions/coordinates.
2. **Subsampling sensitivity in Silhouette (Note 25 — mitigated):** Uniform random sampling drops singletons (`1,275` of `13,683` species at `n = 50,000`; `3,436` at `n = 5,000`). The completed stratified Silhouette audit (`c09-sil-20261220T152802`, `100%` class coverage, `0` singletons) eliminates singleton dropout, while equal-per-class weighting shifts Genus/Order averages upward relative to frequency-weighted random sampling.
3. **Unaligned independent UMAP projections:** Separate 2D fits per model preclude cross-model comparison of distances, densities, or cluster areas.
4. **Taxonomy coverage truncation in C09:** Strict ICTV mapping retains `7,746/13,683` species for Genus (`965,554` fragments) and `4,583/13,683` for Order (`571,447` fragments), and `min_children = 3` reduces parent pairs to `582` genera and `46` orders.
5. **Uncontrolled architectural confounders (Note 58):** Differences in KNN, Silhouette, and linear-probe accuracy reflect complete trained configurations, not isolated causal effects of ResNet50 vs. ConvNeXt.

---

## 13. Missing Information

- Exact historical per-model Silhouette valid/singleton class counts from `short/ICTV_latent_space-bkp.ipynb` (`metricas_clusters_detalhados_*.csv` not committed to Git — `NOT_RECOVERED`).
- Exact `umap-learn` library version used during historical `short/ICTV_latent_space-bkp.ipynb` execution (`NOT_RECOVERED`).
- Local Git synchronization of the completed remote C09 CSV/JSON artifacts (`c09-20261122T165714316366`) and linking of `T5`/`T6` in `configs/publication_c06.yaml`.
- Co-author decision on whether publication Tables 5–6 will report the audited C09 protocol (`main_taxonomy_hybrid_ictv_ncbi.parquet`, `min_children=3`, plus stratified Silhouette rerun) or retain the historical `min_children=1` tables.

---

## 14. Recommended Manuscript Structure (Section 2.9)

Keep Section 2.9 concise and conceptual (no performance numbers):
1. **Latent Feature Extraction:** 5 species models, 2,048-D pre-classifier vectors via pre-`fc` hook in `eval()`/`inference_mode()` on clean species test fragments (`N = 1,706,270`).
2. **Local Neighborhood Consistency (Cosine $k$-NN) and Linear Probing:** Independent rank-wise 80/20 stratified reference/query cosine 5-NN (explicitly noting index-disjoint but not genome-disjoint) plus frozen train/validation linear probe to assess linear separability on the same test set.
3. **Global Separation (Silhouette) and Hierarchical Correspondence:** Cosine Silhouette in 2,048-D with explicit singleton exclusion and subsampling disclosure (removing mentions of uncomputed metrics), and unweighted parent–child metric aggregation evaluated with Spearman $\rho$ and Pearson $r$.
4. **Qualitative UMAP Visualization:** Single concise statement of 2D cosine UMAP (`mcinnes2018umap`) as qualitative-only, independent per model.

---

## 15. Recommended Supplementary Material

- Full operational parameters table (batch sizes, chunking, tie-breaking `min_index`, zero-norm epsilon, `umap-learn` parameters, linear probe hyperparameters).
- Complete Silhouette coverage table (sampled embeddings, represented classes, valid classes, excluded singletons, retained sample rate per rank).
- Complete taxonomy coverage table (`13,683` species $\to$ `7,746` mapped to `2,320` ICTV genera $\to$ `4,583` mapped to `68` ICTV orders) and sensitivity comparison between `min_children = 1` and `min_children = 3`.
- Complete Pearson $r$, Spearman $\rho$, and $p$-values for both KNN and Silhouette parent–child analyses, plus SHA-256 artifact manifest of `c09-20261122T165714316366`.

---

## 16. Proposed LaTeX Draft (Section 2.9)

```latex
\subsection{Latent Space Extraction and Cluster Analysis}
\label{subsec:latent_space}

To characterize how the five species-level classifiers (\texttt{ResNet50}, \texttt{ResNet50\_F}, \texttt{ConvNeXt\_Z}, \texttt{ConvNeXt\_T}, and \texttt{ConvNeXt\_F}) organize viral sequences prior to final classification, we extracted pre-classifier feature representations for all uncorrupted fragments in the held-out species test set ($N = 1{,}706{,}270$; $13{,}683$ species). For every model, inference was executed in evaluation mode (\texttt{model.eval()}) under \texttt{torch.inference\_mode()}, and the $2{,}048$-dimensional vector entering the final linear classification layer (after global pooling and inactive dropout) was captured via a forward pre-hook. All quantitative neighborhood, separation, and separability analyses were performed exclusively in this original $2{,}048$-dimensional feature space.

\subsubsection{Local Taxonomic Consistency ($k$-NN) and Linear Separability}
Local neighborhood consistency was evaluated using exact cosine $k$-nearest neighbors ($k = 5$) independently at the species, genus, and order levels. At each rank, test embeddings with valid curated ICTV taxonomic annotations were partitioned via stratified sampling (seed $42$) into $80\%$ reference and $20\%$ query subsets with zero index overlap. Embeddings were $L_2$-normalized prior to exact cosine similarity computation on GPU, and each query was assigned the unweighted majority-vote label of its five nearest reference neighbors (ties broken deterministically by smallest class index). Because the underlying sequence dataset is partitioned at the fragment level without genome accession identifiers, this split eliminates self-neighbors but does not enforce genome-disjointness between reference and query fragments.

To test whether discrepancies between transductive $k$-NN accuracy and native classification-head accuracy reflect representation quality versus classifier-head optimization, we additionally evaluated an independent linear probe trained exclusively on frozen training and validation embeddings and tested on the identical held-out test fragments ($N = 1{,}706{,}270$; $13{,}683$ classes).

\subsubsection{Global Separation and Parent--Child Taxonomic Correspondence}
Global class separation was quantified using the cosine Silhouette coefficient in the $2{,}048$-dimensional embedding space. Because exact pairwise distance computation across $1.7\times 10^6$ embeddings is computationally prohibitive, Silhouette scores were computed under stratified class-balanced subsampling (target budget $50{,}000$ embeddings, seed $42$), allocating $\lfloor 50{,}000 / K \rfloor \ge 2$ embeddings per eligible class to achieve $100\%$ valid-class coverage with zero excluded singletons across all three taxonomic ranks ($13{,}683$ species, $2{,}320$ ICTV-mapped genera, and $68$ ICTV-mapped orders); paired uniform random subsampling ($n = 50{,}000$) is additionally reported as a sensitivity audit in Supplementary Table~S[X].

Hierarchical correspondence was assessed for species$\to$genus and genus$\to$order transitions using the curated ICTV taxonomy. For each parent taxon, child-level metrics were aggregated by unweighted arithmetic mean and compared against the independently computed parent-level metric using both Spearman's rank correlation ($\rho$) and Pearson's correlation coefficient ($r$), treating $k$-NN and Silhouette availability independently.
% [GAP: Co-authors to confirm whether final Table 6 uses the C09 multi-child filter (min_children = 3; 582 genera, 46 orders) or the unrestricted historical mapping (min_children = 1; 2,321 genera, 74 orders).]

\subsubsection{Qualitative Visualization with UMAP}
For qualitative visualization only, $2{,}048$-dimensional test embeddings were projected into two dimensions using Uniform Manifold Approximation and Projection (UMAP) \cite{mcinnes2018umap} with cosine distance ($n_{\text{neighbors}} = 15$, $\text{min\_dist} = 0.1$, seed $42$; operational subsampling details in Supplementary Table~S[X]). Each model was projected independently; consequently, UMAP coordinates, apparent cluster areas, and inter-cluster distances are not directly comparable across models and were not used to support quantitative claims.
```
