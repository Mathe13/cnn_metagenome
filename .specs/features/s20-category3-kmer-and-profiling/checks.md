# S20 Category 3 (k-mer C03 baseline and extended profiling) checks

Profile: light
Plan: `.specs/features/s20-category3-kmer-and-profiling/plan.md`

17 checks in 3 slices · 4 one-way doors · 0 open, of which 0 block

## Checks

### S1 - Classificadores de frequência de k-mers · 2 files · ~8 KB · ~2k

**C1** - `KmerMultinomialNBClassifier(k=6, alpha=1.0)` treinado via `fit` e via `partial_fit` produz `predict` com shape `(N,)`, dtype `int64`, e `predict_top_k(..., top_k=5)` com shape `(N, 5)`, dtype `int64` e `top1 == prediction` em todas as sequências válidas (AC 1)
Proof: `.venv/bin/python -m unittest -k test_c01_kmer_multinomial_nb_fit_partial_fit_and_top5 tests/test_s20_category3_kmer_and_profiling.py`

**C2** - `KmerLogisticRegressionClassifier(k=6, random_state=42)` treinado via `fit` e via `partial_fit` produz `predict` determinístico (shape `(N,)`, dtype `int64`) e `predict_top_k(..., top_k=5)` com `top1 == prediction` em todas as sequências válidas (AC 2)
Proof: `.venv/bin/python -m unittest -k test_c02_kmer_logistic_regression_fit_partial_fit_and_top5 tests/test_s20_category3_kmer_and_profiling.py`

**C3** - Sequências sem nenhum $k$-mer exclusivamente `A/C/G/T` (ex.: somente `N` ou `_`) retornam `-1` em `predict` e `[-1, -1, -1, -1, -1]` em `predict_top_k` tanto em `KmerMultinomialNBClassifier` quanto em `KmerLogisticRegressionClassifier` (AC 3)
Proof: `.venv/bin/python -m unittest -k test_c03_kmer_abstention_on_no_valid_kmers tests/test_s20_category3_kmer_and_profiling.py`

**C4** - `fit`/`partial_fit` com comprimentos divergentes de sequências e rótulos ou `k < 1` levantam `ValueError` (AC 4)
Proof: `.venv/bin/python -m unittest -k test_c04_kmer_validation_errors tests/test_s20_category3_kmer_and_profiling.py`

**C5** - A extração de contagens de $k$-mers ignora bases fora de `A/C/G/T` (`_`, `N`) e produz o mesmo vetor para entradas em maiúsculas e minúsculas (AC 5)
Proof: `.venv/bin/python -m unittest -k test_c05_kmer_extraction_case_insensitive_and_ignores_non_acgt tests/test_s20_category3_kmer_and_profiling.py`

### S2 - Integração C03, CLI e notebooks 09b/09 · 6 files · ~65 KB · ~16k

**C6** - `scripts/run_c03_kmer_baseline.py` com pacote `c03_paired_v1` válido (`--method Kmer-MultinomialNB`) retorna exit code `0` e grava `predictions_Kmer-MultinomialNB_noise_<tag>.csv` (colunas `query_id,label,prediction,abstention_reason,top1..top5`) e `manifest_Kmer-MultinomialNB_noise_<tag>.json` com `completion="COMPLETE"`, `abstention_policy="no valid k-mer => -1"` e `output_sha256` igual ao SHA-256 do CSV (AC 6, Door 1)
Proof: `.venv/bin/python -m unittest -k test_c06_cli_kmer_baseline_complete_run tests/test_s20_category3_kmer_and_profiling.py`

**C7** - `scripts/run_c03_kmer_baseline.py` recusa sobrescrever `predictions_<method>_noise_<tag>.csv` ou `manifest_<method>_noise_<tag>.json` já existentes com exit code não zero (`FileExistsError`) (AC 7, Door 1)
Proof: `.venv/bin/python -m unittest -k test_c07_cli_kmer_baseline_refuses_overwrite tests/test_s20_category3_kmer_and_profiling.py`

**C8** - `scripts/run_c03_kmer_baseline.py` falha com exit code não zero e não grava manifesto `COMPLETE` quando o hash de `--queries` diverge de `query_content_sha256` ou `baseline_protocol != "c03_paired_v1"` (AC 8)
Proof: `.venv/bin/python -m unittest -k test_c08_cli_kmer_baseline_rejects_bad_manifest_or_hash tests/test_s20_category3_kmer_and_profiling.py`

**C9** - `load_prepared_baseline_benchmark` e `inspect_c03_package` validam um pacote `c03_paired_v1` com 8 métodos (40 condições incluindo `Kmer-MultinomialNB`), conferindo `abstention_policy="no valid k-mer => -1"`, `abstention_reason` e rótulos em `-1..13682`, retornando `status="READY"` e `method_condition_count=40` (AC 9, Door 2)
Proof: `.venv/bin/python -m unittest -k test_c09_inspect_c03_package_40_conditions_with_kmer tests/test_s20_category3_kmer_and_profiling.py`

**C10** - `inspect_c03_package` sem `methods` sobre pacote `c03_paired_v1` clássico de 7 métodos retorna `status="READY"` e `method_condition_count=35` sem regressão (AC 10, Door 2)
Proof: `.venv/bin/python -m unittest -k test_c10_inspect_c03_package_preserves_35_conditions_default tests/test_s20_category3_kmer_and_profiling.py`

**C11** - `configs/baseline_c03.yaml` lista `Kmer-MultinomialNB`, `notebooks/reproduction/short/09b_kmer_baseline_c03.ipynb` executa em modo `REMOTE_SERVER=False` / `SMOKE_TEST=1` sem erro reutilizando `scripts/run_c03_kmer_baseline.py`, e `notebooks/reproduction/short/09_benchmark_cnns_kraken2_blast_overlap.ipynb` inclui `Kmer-MultinomialNB` quando presente no pacote `c03_paired_v1` (AC 11, Door 1)
Proof: `.venv/bin/python -m unittest -k test_c11_config_and_notebooks_09b_09_kmer_integration tests/test_s20_category3_kmer_and_profiling.py`

### S3 - Profiling estendido, notebook 01b e Tabela 2 · 4 files · ~43 KB · ~11k

**C12** - `profile_inference_model` em `device="cpu"` retorna todas as chaves existentes mais `device_name="cpu"`, `precision="fp32"`, `pytorch_version=torch.__version__` e `peak_vram_mb=0.0` (AC 12, Door 3)
Proof: `.venv/bin/python -m unittest -k test_c12_profile_inference_model_cpu_metadata tests/test_s20_category3_kmer_and_profiling.py`

**C13** - `profile_inference_model` em CUDA com `use_amp=True` (verificado via mocks CUDA quando sem GPU física) chama `reset_peak_memory_stats`, executa sob `autocast`, e retorna `device_name`, `precision="amp"`, `pytorch_version=torch.__version__` e `peak_vram_mb` calculado de `max_memory_allocated / 1024**2` (AC 13, Door 3)
Proof: `.venv/bin/python -m unittest -k test_c13_profile_inference_model_cuda_amp tests/test_s20_category3_kmer_and_profiling.py`

**C14** - `profile_inference_model` em CUDA com `use_amp=False` retorna `precision="fp32"` e `peak_vram_mb` calculado de `max_memory_allocated / 1024**2` (AC 14, Door 3)
Proof: `.venv/bin/python -m unittest -k test_c14_profile_inference_model_cuda_fp32 tests/test_s20_category3_kmer_and_profiling.py`

**C15** - `transform_table_2_profiling` preserva `peak_vram_mb` (sem sobrescrever com `size_mb`) e mantém `device_name`, `precision` e `pytorch_version` no DataFrame de saída (AC 15, Door 3)
Proof: `.venv/bin/python -m unittest -k test_c15_transform_table_2_preserves_extended_profiling tests/test_s20_category3_kmer_and_profiling.py`

**C16** - `transform_table_2_profiling` sobre DataFrame legado contendo `size_mb` sem `peak_vram_mb` continua mapeando `size_mb` para `peak_vram_mb` sem erro (AC 16)
Proof: `.venv/bin/python -m unittest -k test_c16_transform_table_2_legacy_size_mb_fallback tests/test_s20_category3_kmer_and_profiling.py`

**C17** - `notebooks/reproduction/short/01b_profiling_gpu_and_vram.ipynb` executa em modo `REMOTE_SERVER=False` / `SMOKE_TEST=1` sem erro e grava `table2_profiling.csv` (com `device_name`, `precision`, `pytorch_version`, `peak_vram_mb`) e `manifest.json` (`status="COMPLETE"`) em `results_reproduction/runs/<run_id>/short/01b/` (AC 17, Door 4)
Proof: `.venv/bin/python -m unittest -k test_c17_notebook_01b_profiling_smoke_execution tests/test_s20_category3_kmer_and_profiling.py`

## Coverage

| Set (size) | Member -> proof | Unproven |
| --- | --- | --- |
| `NB notebooks/reproduction/short/09b_kmer_baseline_c03.ipynb` statuses (4) | `200` C11 · `400` C8 · `409` C7 · `500` C8 | - |
| `CLI scripts/run_c03_kmer_baseline.py` statuses (4) | `200` C6 · `400` C8 · `409` C7 · `500` C8 | - |
| `NB notebooks/reproduction/short/01b_profiling_gpu_and_vram.ipynb` statuses (3) | `200` C17 · `400` C12 · `500` C17 | - |
| `PY viral_cnn.training.profiler.profile_inference_model` statuses (2) | `200` C12, C13, C14 · `400` C12 | - |
| Landing doors (4) | Door 1 C6, C7, C11 · Door 2 C9, C10 · Door 3 C12, C13, C14, C15 · Door 4 C17 | - |
| k-mer classifiers (2) | `KmerMultinomialNBClassifier` C1, C3 · `KmerLogisticRegressionClassifier` C2, C3 | - |
| profiling precision modes (2) | `fp32` C12, C14 · `amp` C13 | - |

- Claims naming a status code, route or response shape: C6, C7, C8, C11, C12, C13, C14, C17 - each has a proof that crosses the boundary
- No other check claims more than the single case its proof exercises

## Swept

- validation: C4, C5, C8, C9
- failure modes: C7, C8
- idempotency: C7
- authorization: n/a - local scientific CLI and notebooks, no multi-tenant auth surface
- concurrency: n/a - sequential per-condition execution into exclusive run/output paths guarded by C7
- data lifecycle: existing - isolated runs under `results_reproduction/runs/<run_id>/` without overwriting existing `c03_paired_v1` artifacts (C7, C10)
- dependency failure: C8
- state transitions: C6, C8 (manifest `RUNNING` -> `COMPLETE` / `FAILED`)
- observability: existing - `[LOG_PATH]` logging via `viral_cnn.utils.logging_utils.log_artifact_path` in CLI and notebooks

## Handoff

- S1 = ~2k (`kmer_baseline.py` + test); S2 = ~16k (`run_c03_kmer_baseline.py`, `baseline_c03.yaml`, `overlap.py`, `09b`, `09`); S3 = ~11k (`profiler.py`, `transformations.py`, `01b`); total ~29k under the 150k budget - one builder
