# Composition-Controlled Motif Perturbation Experiment (`c08_composition_controlled_motifs_v1`)

- **Target:** Note 41 (Section 2.10 — Interpretability of Learned Sequence Features)
- **Protocol ID:** `c08_composition_controlled_motifs_v1`
- **Status:** Implemented and smoke-tested locally; remote real-data Pilot (`2,048` fragments) and Extended (`50,000` fragments) runs are ready for execution on the cluster (`NVIDIA RTX PRO 6000 Blackwell`, ~96 GB VRAM).
- **Strict boundaries:** No CNN retraining, no checkpoint modification, no overwrite of historical `07_first_layer_motifs_and_perturbation.ipynb` artifacts, and no modification of `configs/publication_c06.yaml` until real-data runs are validated.

---

## 1. Architecture and Modules

| Component | Path | Responsibility |
|---|---|---|
| Core modular engine | `src/viral_cnn/interpretability/composition_controls.py` | Full 64-filter motif inventory, stratified incremental fragment sampling, shared forward-strand occurrence scan, C0–C4 control matching & eligibility audit, SHA-256 deterministic shared-offset mutations, batched inference with baseline cache & per-model checkpoint/resume, strategy-specific & common-population statistics (Wilcoxon, BH-FDR, paired control difference CIs, species-grouped bootstrap), descriptive result categories, and 13-artifact + manifest generation |
| Figure generator | `src/viral_cnn/interpretability/composition_figures.py` | Generates vector PDF + PNG Figures A–E |
| Configuration | `configs/motif_composition_controls.yaml` | Declarative profiles (`smoke`, `pilot`, `extended`, `large`, `full`), variants, controls, and statistical settings |
| CLI entrypoint | `scripts/run_composition_controlled_motifs.py` | Headless remote execution with `--profile`, `--run-id`, `--resume`, `--amp`, and profile overrides |
| Orchestrator notebook | `notebooks/reproduction/short/07b_composition_controlled_motif_perturbation.ipynb` | Interactive JupyterLab orchestrator calling the modular engine |
| Automated test suite | `tests/test_composition_controlled_motifs.py` | Verifies all 20 scientific & engineering acceptance contracts |

---

## 2. Experimental Protocol Summary

### 2.1. Models and Candidate Patterns
- All 5 registered species-level checkpoints (`configs/models.yaml`): `resnet_clean_species` (64 unique motifs), `resnet_noise_species` (62), `convnext_zero_species` (54), `convnext_transfer_species` (61), `convnext_noise_species` (63) — expected total: **304 model–motif pairs**, extracted with `conv1` signed weights (`consensus_rule="max_positive"`), zero pre-filtering of homopolymers or low-complexity patterns.

### 2.2. Stratified Incremental Sampling (`seed = 42`)
- Deterministic SHA-256 priority per fragment within species strata + deterministic round-robin across species (`sample_fragments_stratified`).
- Guarantees that `pilot` (`2,048`) is an exact prefix of `extended` (`50,000`) and `large` (`200,000`), maximizing taxonomic breadth while sharing identical fragment IDs across all 5 models.

### 2.3. Control Strategies (C0–C4) and Eligibility Audit
Every control window is 7 bp, canonical `A/C/G/T` only, non-overlapping with any occurrence of the motif in the same fragment, and **never silently falls back to an unmatched region**:
- **C0 (`uniform_random`):** Uniform random canonical non-overlapping 7-bp window.
- **C1 (`gc_exact`, `gc_relaxed`):** Exact G+C count (`|ΔGC| = 0`); `gc_relaxed` records `|ΔGC| = 1` separately as `match_quality = "relaxed"`.
- **C2 (`complexity_exact`, `complexity_relaxed`, plus optional `shannon_matched`):** Longest homopolymer run length (`|Δmax_run| = 0`, relaxed `<= 1`), logging Shannon entropy (bits), distinct bases, and A/C/G/T composition. Note: max homopolymer run captures local run-length repetition, not comprehensive sequence complexity.
- **C3 (`joint_gc_complexity_exact`, `joint_gc_complexity_relaxed`):** Simultaneous exact match on G+C count and max homopolymer run (complementary due to lower eligibility).
- **C4 (`mononucleotide_exact`):** Identical individual A, C, G, T counts **and** distinct sequence from the motif. **Important:** Homopolymers (`AAAAAAA`, `CCCCCCC`, `GGGGGGG`, `TTTTTTT`) cannot have a distinct window with identical mononucleotide composition; their C4 status is strictly `unavailable` (not absence of predictive effect).

### 2.4. Mutation Protocol, Populations, and Statistics
- Mandatory 7-bp substitution (`delta in {1, 2, 3}^7`, `(x + delta) % 4`) with SHA-256 derived seeds per `(seed, fragment_id, motif, repeat_idx)` — independent of execution order, workers, or resume state.
- Pattern perturbation is computed **once** per `(fragment_id, motif, repeat_idx)` and shared across all eligible control strategies; pre/post GC and run-length shifts (`mean_abs_delta_gc_mismatch`) are logged.
- The 5 Monte Carlo repeats are averaged per `(model, fragment_id, motif, control_strategy)` **before** paired one-sided Wilcoxon signed-rank testing and Benjamini–Hochberg FDR ($\alpha = 0.05$, family = all tested motifs within `(model, control_strategy)`).
- Both **strategy-specific** and pairwise **common eligible populations** (`uniform_random` vs `gc_exact`, `complexity_exact`, `joint_gc_complexity_exact`, `mononucleotide_exact`) are audited, including direct paired control-difference tests (`Delta_control_effect = Delta_p_specific_uniform - Delta_p_specific_control`, 95% CI, BH-FDR) and support thresholds (`N >= 5, 20, 50, 100`) plus baseline-correctness stratification (`initially_correct` / `initially_incorrect`).
- Descriptive statuses replace causal labels (`supported_under_uniform_control`, `supported_under_gc_control`, `supported_under_complexity_control`, `supported_under_joint_control`, `significance_not_retained_under_gc_control`, `not_supported_under_control`, `insufficient_support`, `control_unavailable`).

---

## 3. Execution Commands (Remote Cluster)

> Run from `~/workspace/cnn_metagenome` on the remote Linux server with `NVIDIA RTX PRO 6000 Blackwell` (96 GB VRAM). Do **not** start `large` or `full` before profiling `pilot`.

### 3.1. Phase C — Real-Data Pilot (`2,048` fragments, all 5 models, all unique motifs)
```bash
SMOKE_TEST=0 REMOTE_SERVER=1 DATA_ROOT=/home/mlima/workspace \
  python3 scripts/run_composition_controlled_motifs.py \
  --profile pilot \
  --batch-size 512 \
  --run-id c08-motifs-pilot-v1
```

### 3.2. Phase D — Remote Extended Experiment (`50,000` fragments, after inspecting pilot profile)
```bash
SMOKE_TEST=0 REMOTE_SERVER=1 DATA_ROOT=/home/mlima/workspace \
  python3 scripts/run_composition_controlled_motifs.py \
  --profile extended \
  --batch-size 1024 \
  --amp \
  --run-id c08-motifs-extended-v1
```

### 3.3. Deterministic Resume (if interrupted at any model boundary)
```bash
SMOKE_TEST=0 REMOTE_SERVER=1 DATA_ROOT=/home/mlima/workspace \
  python3 scripts/run_composition_controlled_motifs.py \
  --profile extended \
  --batch-size 1024 \
  --amp \
  --run-id c08-motifs-extended-v1 \
  --resume
```

---

## 4. Computational Cost Estimation (RTX PRO 6000 Blackwell, 96 GB VRAM)

Because each `(fragment, motif)` pair triggers inference only when the motif occurs and has $\ge 1$ eligible control, total forward passes scale with **motif occurrence frequency × control eligibility**, not linearly with fragment count alone. With baseline caching and shared pattern perturbations across C0–C4:
- **Pilot (`2,048` fragments, ~304 model–motif pairs, 5 repeats):** Estimated `~10–30k` active pairs across all 5 models $\implies$ `~0.2–0.8 M` forward passes. At `~6,000–7,800 seq/s` (`table2_profiling.csv`), expected wall-clock time is **~1–3 minutes total** (`< 8 GB` VRAM at `batch_size = 512`).
- **Extended (`50,000` fragments):** Expected wall-clock time **~25–70 minutes** with `--batch-size 1024 --amp` (exact estimate to be refined from `pilot/computational_profile.json` before launching).
- **Large (`200,000`) / Full (`1,706,270`):** Multi-hour runs; opt-in only if `extended` leaves rare motifs below support thresholds.

---

## 5. Scientific Acceptance Criteria and Interpretive Limits

### Acceptance criteria for Note 41
1. `manifest.json` reports `status == "complete"`, `is_smoke_test == false`, `publication_eligible == true`, and verified SHA-256 hashes for all 5 checkpoints and all 13 artifacts.
2. `control_matching_summary.csv` quantifies exact, relaxed, and unavailable rates per motif (explicitly auditing `AAAAAAA`, `CCCCCCC`, `GGGGGGG`, `TTTTTTT`).
3. `paired_control_comparison.csv` reports direct paired differences between `uniform_random` and `gc_exact` / `complexity_exact` / `joint_gc_complexity_exact` on the exact common eligible population (separating real effect collapse from sample-size loss).
4. `sampling_sensitivity.csv` confirms stability across `N >= 5, 20, 50, 100` and baseline-correct vs. baseline-incorrect strata.

### Conclusions that CANNOT be sustained even after full execution
- **No proof of biological function:** Retention of significance under GC/complexity controls indicates sensitivity to local nucleotide ordering beyond tested compositional covariates, **not** proven regulatory, translational, or binding-site function.
- **No isolated causal architectural attribution:** Cross-model differences remain confounded by unequal training budgets, schedules, parameter counts, and regularization (Note 58).
- **No unseen-genome generalization:** Test fragments are partitioned at the fragment level without genome accessions (Notes 09–10); species-grouped bootstrap mitigates within-species clustering but does not replace genome-disjoint evaluation.
- **No identifiability of homopolymer order under C4:** Unavailability of distinct mononucleotide-matched controls for `GGGGGGG`/`CCCCCCC`/`AAAAAAA`/`TTTTTTT` is a mathematical identity, not proof of zero predictive effect.
