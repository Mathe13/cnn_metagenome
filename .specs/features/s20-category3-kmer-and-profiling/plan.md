# S20: Baseline de k-mers no protocolo C03 e profiling estendido de inferência

## Problem

O benchmark pareado de classificação viral em fragmentos curtos (`c03_paired_v1`) compara as cinco variantes de CNN 1D apenas contra ferramentas de alinhamento/árvore taxonômica (`Kraken2-flat` e `BLASTN`), sem um baseline estatístico clássico baseado em frequência de $k$-mers integrado ao mesmo protocolo de ruído e bootstrap pareado — hoje `src/viral_cnn/baselines/kmer_baseline.py` implementa apenas `KmerCentroidClassifier` (centroide por cosseno) desconectado do C03. Além disso, o profiling de inferência em `src/viral_cnn/training/profiler.py` (`profile_inference_model`) não registra o nome do dispositivo GPU (`device_name`), a precisão efetiva (`fp32`/`amp`), a versão do PyTorch (`pytorch_version`) nem a memória VRAM de pico alocada (`peak_vram_mb`), o que faz `transform_table_2_profiling` usar `size_mb` (tamanho estático dos pesos) no lugar de `peak_vram_mb`. Reexecutar os notebooks pesados originais (`short/01` completo ou re-preparar Kraken2/BLASTN/CNNs no C03) desperdiça horas de GPU quando os artefatos base (`m02-97c51b52e5344e58/short/01` e as 35 condições de `c03-20261107-03`) já estão materializados.

Quando esta mudança for entregue, o pesquisador terá dois novos notebooks leves como ponto de disparo na máquina remota — `short/09b_kmer_baseline_c03.ipynb` (que reaproveita o pacote C03 existente de 35 condições sem reexecutar Kraken2, BLASTN ou CNNs) e `short/01b_profiling_gpu_and_vram.ipynb` (que executa apenas o profiling estendido de GPU/VRAM/precisão/PyTorch sem reexecutar a avaliação de 1,7M amostras de `short/01`).

## Flow

Esta feature reutiliza a infraestrutura de manifestos e hashing do protocolo C03 em `viral_cnn.baselines.preparation` (`write_method_condition_manifest`, `sha256_file`), o pacote C03 já materializado (`c03-20261107-03`), o validador em `viral_cnn.baselines.overlap`, e o pipeline de profiling/transformação existente em `viral_cnn.training.profiler` e `viral_cnn.reporting.transformations`.

```mermaid
flowchart TD
    C03["Existing C03 package (35 conditions)"] --> NB09B["notebooks/reproduction/short/09b_kmer_baseline_c03.ipynb (door 1)"]
    NB09B --> CLI["scripts/run_c03_kmer_baseline.py (door 1)"]
    CLI --> KMER["src/viral_cnn/baselines/kmer_baseline.py (exists)"]
    KMER --> PREP["src/viral_cnn/baselines/preparation.py (exists)"]
    PREP --> OVL["src/viral_cnn/baselines/overlap.py (exists)"]
    OVL --> NB09["notebooks/reproduction/short/09_benchmark_cnns_kraken2_blast_overlap.ipynb (exists)"]

    MOD["Registered 1D-CNN models"] --> NB01B["notebooks/reproduction/short/01b_profiling_gpu_and_vram.ipynb (door 4)"]
    NB01B --> PROF["src/viral_cnn/training/profiler.py (exists)"]
    PROF --> T2["src/viral_cnn/reporting/transformations.py (exists)"]
```

## Impact

| Front | What changes |
| --- | --- |
| domain | new term: `Kmer-MultinomialNB` — identificador de método C03 para o classificador Naive Bayes multinomial sobre frequências de $k$-mers canônicos A/C/G/T, definido em `configs/baseline_c03.yaml` e `src/viral_cnn/baselines/overlap.py` |
| domain | new term: `Kmer-LogisticRegression` — identificador opcional de método C03 para regressão logística incremental (`SGDClassifier(loss="log_loss")`) sobre frequências de $k$-mers, definido em `src/viral_cnn/baselines/kmer_baseline.py` e `src/viral_cnn/baselines/overlap.py` |
| domain | existing term: `peak_vram_mb` em `transform_table_2_profiling` — antes preenchido apenas por alias de `size_mb` (tamanho estático de pesos); agora prioriza `peak_vram_mb` medido pelo profiler e usa `size_mb` somente como fallback para CSVs legados (consumido por `tests/test_c03_publication_adapters.py` e `scripts/assemble_publication.py`) |
| stored data | nothing to migrate — pacotes C03 existentes de 35 condições e o run `m02-97c51b52e5344e58/short/01` permanecem intactos; `short/09b` adiciona apenas os arquivos `predictions_Kmer-MultinomialNB_noise_*.csv` e `manifest_Kmer-MultinomialNB_noise_*.json` ao pacote C03 selecionado (ou diretório de saída) e `short/01b` gera um run isolado `results_reproduction/runs/<run_id>/short/01b/table2_profiling.csv` + `manifest.json` |

## Relations

None - no stored-data shape change

## Surface

| Route | In | Out | Status |
| --- | --- | --- | --- |
| `NB notebooks/reproduction/short/09b_kmer_baseline_c03.ipynb` | `C03_PREPARED_DIR` (default `configs/reproduction_m02.yaml`), `REMOTE_SERVER`, `SMOKE_TEST` | `predictions_Kmer-MultinomialNB_noise_<tag>.csv` · `manifest_Kmer-MultinomialNB_noise_<tag>.json` | 200, 400, 409, 500 |
| `CLI scripts/run_c03_kmer_baseline.py` | `--method`, `--train-reference`, `--queries`, `--query-manifest`, `--reference-manifest`, `--output-dir`, `--k`, `--alpha`, `--batch-size`, `--seed`, `--model-cache` | `predictions_<method>_noise_<tag>.csv` · `manifest_<method>_noise_<tag>.json` | 200, 400, 409, 500 |
| `NB notebooks/reproduction/short/01b_profiling_gpu_and_vram.ipynb` | `REMOTE_SERVER`, `SMOKE_TEST`, `BATCH_SIZE`, `USE_AMP` | `results_reproduction/runs/<run_id>/short/01b/table2_profiling.csv` · `manifest.json` | 200, 400, 500 |
| `PY viral_cnn.training.profiler.profile_inference_model` | `model`, `input_size`, `device`, `num_warmup`, `num_runs`, `use_amp` | `dict` com chaves existentes + `device_name`, `precision`, `pytorch_version`, `peak_vram_mb` | 200, 400 |

## Landing

| One-way door | Literal shape | Alternative rejected |
| --- | --- | --- |
| Door 1: notebook dedicado `short/09b` + CLI `scripts/run_c03_kmer_baseline.py` | `notebooks/reproduction/short/09b_kmer_baseline_c03.ipynb` como ponto de disparo reutilizando o pacote C03 existente (sem reexecutar Kraken2/BLASTN/CNNs), delegando à CLI `scripts/run_c03_kmer_baseline.py` com `--method {Kmer-MultinomialNB, Kmer-LogisticRegression}` e `abstention_policy="no valid k-mer => -1"` | Estender `scripts/run_c03_tool_baseline.py` ou forçar reexecução completa do pipeline C03 — acopla subprocessos binários externos ao treino Python e desperdiça tempo reexecutando artefatos prontos |
| Door 2: contrato de contagem de condições em `inspect_c03_package` | `inspect_c03_package(benchmark_dir, *, include_artifacts=False, methods=None)` valida 35 condições por padrão (7 métodos base) e `5 * len(methods)` quando `methods` inclui `Kmer-MultinomialNB` (40 condições), aceitando pacotes C03 de 35 ou 40 condições sem quebrar auditorias existentes | Fixar 40 condições obrigatórias sem parâmetro — quebraria todos os testes e pacotes C03 já materializados com 35 condições |
| Door 3: formato das novas colunas de profiling em `table2_profiling.csv` | Chaves literais `device_name` (str), `precision` (`"fp32"` ou `"amp"`), `pytorch_version` (str) e `peak_vram_mb` (float, 2 casas decimais) retornadas por `profile_inference_model` e preservadas por `transform_table_2_profiling` | Gravar metadados apenas em `manifest.json` — impede que a Tabela 2 publicada e `transform_table_2_profiling` carreguem GPU, precisão e VRAM de pico diretamente por linha |
| Door 4: notebook dedicado `short/01b_profiling_gpu_and_vram.ipynb` | Novo notebook leve sob `notebooks/reproduction/short/01b_profiling_gpu_and_vram.ipynb` com resolução autônoma de `sys.path`, `REMOTE_SERVER`/`SMOKE_TEST` (AD-017) e saída isolada `results_reproduction/runs/<run_id>/short/01b/table2_profiling.csv` + `manifest.json` compatível com C06 (`T2`) | Reexecutar `short/01_benchmark_clean_and_noise.ipynb` inteiro — exige reavaliar 1,7M amostras × 5 níveis de ruído × 7 modelos + bootstrap só para atualizar a Tabela 2 |

- Nothing else in this change is hard to reverse

## Criteria

### S1: Classificadores de frequência de k-mers (P1)

Classificadores supervisionados de frequência de $k$-mers (`MultinomialNB` e regressão logística incremental) treináveis em streaming com predição Top-1/Top-5 e abstenção determinística.

**Acceptance Criteria**

1. WHEN `KmerMultinomialNBClassifier(k=6, alpha=1.0)` é treinado via `fit` ou `partial_fit` sobre sequências A/C/G/T e rótulos inteiros THEN the system SHALL produzir predições determinísticas via `predict` (shape `(N,)`, dtype `int64`) e `predict_top_k(..., top_k=5)` (shape `(N, 5)`, dtype `int64`, com `top1 == prediction` para toda linha válida).
2. WHEN `KmerLogisticRegressionClassifier(k=6, random_state=42)` é treinado via `fit` ou `partial_fit` sobre sequências A/C/G/T e rótulos inteiros THEN the system SHALL produzir predições determinísticas via `predict` e `predict_top_k(..., top_k=5)` respeitando o mesmo contrato de saída.
3. IF uma sequência de entrada não contém nenhum $k$-mer composto exclusivamente por bases `A/C/G/T` (por exemplo, apenas `N` ou padding `_`) THEN the system SHALL retornar `-1` em `predict` e `[-1, -1, -1, -1, -1]` em `predict_top_k`.
4. IF `fit` ou `partial_fit` recebe listas de sequências e rótulos com comprimentos diferentes ou `k < 1` THEN the system SHALL levantar `ValueError`.
5. The system SHALL extrair contagens de $k$-mers ignorando caracteres fora de `A/C/G/T` (incluindo `_` e `N`) sem falhar e com o mesmo vetor de contagens independente de maiúsculas/minúsculas.

**Independent test:** treinar `KmerMultinomialNBClassifier` e `KmerLogisticRegressionClassifier` em conjunto sintético de 3 classes (via `fit` e via `partial_fit` em 2 lotes), validar recuperação de classes em sequências limpas, saída Top-5 consistente e abstenção `-1` em sequência de `N`s.

### S2: Integração do baseline de k-mers no protocolo C03 e notebook 09b/09 (P1)

Execução auditada do baseline de $k$-mers sobre condições C03 já materializadas, disparada por `short/09b_kmer_baseline_c03.ipynb` e pela CLI `scripts/run_c03_kmer_baseline.py`, com validação em `overlap.py` e suporte em `short/09`.

**Acceptance Criteria**

6. WHEN `scripts/run_c03_kmer_baseline.py` executa com um pacote C03 válido (`--method Kmer-MultinomialNB`, `--queries`, `--query-manifest`, `--reference-manifest`, `--train-reference`, `--output-dir`) THEN the system SHALL gravar `predictions_Kmer-MultinomialNB_noise_<tag>.csv` com colunas `query_id,label,prediction,abstention_reason,top1,top2,top3,top4,top5` e `manifest_Kmer-MultinomialNB_noise_<tag>.json` com `completion="COMPLETE"`, `abstention_policy="no valid k-mer => -1"`, `output_sha256` válido e `exit code 0`.
7. IF `predictions_<method>_noise_<tag>.csv` ou `manifest_<method>_noise_<tag>.json` já existir em `--output-dir` THEN `scripts/run_c03_kmer_baseline.py` SHALL recusar sobrescrita levantando `FileExistsError` (exit code não zero).
8. IF o hash de `--queries` divergir de `query_content_sha256` em `--query-manifest` ou o manifesto não declarar `baseline_protocol="c03_paired_v1"` THEN `scripts/run_c03_kmer_baseline.py` SHALL falhar com erro explícito (exit code não zero) sem emitir manifesto `COMPLETE`.
9. WHEN `load_prepared_baseline_benchmark` e `inspect_c03_package` em `src/viral_cnn/baselines/overlap.py` recebem um pacote C03 contendo `Kmer-MultinomialNB` (40 condições) THEN the system SHALL validar `abstention_policy="no valid k-mer => -1"`, `abstention_reason`, rótulos no intervalo `-1..13682` e retornar `status="READY"` com `method_condition_count=40`.
10. WHILE `methods` não é especificado em `inspect_c03_package` sobre um pacote C03 clássico de 7 métodos (35 condições) the system SHALL continuar retornando `status="READY"` e `method_condition_count=35` sem regressão.
11. The system SHALL listar `Kmer-MultinomialNB` em `configs/baseline_c03.yaml`, disponibilizar `notebooks/reproduction/short/09b_kmer_baseline_c03.ipynb` (executável em modo `REMOTE_SERVER=False` / `SMOKE_TEST=1` sem erro e reutilizando o pacote C03 existente em modo remoto) e incluir `Kmer-MultinomialNB` nas comparações pareadas de `notebooks/reproduction/short/09_benchmark_cnns_kraken2_blast_overlap.ipynb` quando presente no pacote C03.

**Independent test:** executar `scripts/run_c03_kmer_baseline.py` e `notebooks/reproduction/short/09b_kmer_baseline_c03.ipynb` sobre um fixture C03 sintético em diretório temporário, inspecionar os CSVs/manifestos gerados com `inspect_c03_package` e verificar que `test_c03_baselines.py` continua passando sem regressão.

### S3: Profiling estendido de inferência, notebook 01b e preservação na Tabela 2 (P2)

Registro de hardware (`device_name`), precisão (`precision`), versão do PyTorch (`pytorch_version`) e VRAM de pico (`peak_vram_mb`) em `profile_inference_model`, disparado por `short/01b_profiling_gpu_and_vram.ipynb` sem reexecutar `short/01`, e preservado em `transform_table_2_profiling`.

**Acceptance Criteria**

12. WHEN `profile_inference_model` executa em CPU (`device="cpu"`) THEN the system SHALL retornar todas as chaves anteriores mais `device_name="cpu"`, `precision="fp32"`, `pytorch_version=torch.__version__` e `peak_vram_mb=0.0`.
13. WHERE `device` é CUDA disponível e `use_amp=True` the system SHALL executar o benchmark sob `torch.amp.autocast(device_type="cuda")`, resetar estatísticas de memória antes do loop de medição e retornar `device_name=torch.cuda.get_device_name(dev)`, `precision="amp"`, `pytorch_version=torch.__version__` e `peak_vram_mb >= 0.0` (em MiB, via `torch.cuda.max_memory_allocated(dev) / 1024**2`).
14. WHERE `device` é CUDA disponível e `use_amp=False` the system SHALL retornar `precision="fp32"` e `peak_vram_mb >= 0.0` medido em CUDA.
15. WHEN `transform_table_2_profiling` recebe um DataFrame contendo `peak_vram_mb`, `device_name`, `precision` e `pytorch_version` THEN the system SHALL preservar `peak_vram_mb` sem sobrescrevê-lo com `size_mb` e incluir `device_name`, `precision` e `pytorch_version` na tabela de saída.
16. WHILE um DataFrame legado de entrada para `transform_table_2_profiling` contém `size_mb` mas não contém `peak_vram_mb` the system SHALL continuar mapeando `size_mb` para `peak_vram_mb` sem erro.
17. WHEN `notebooks/reproduction/short/01b_profiling_gpu_and_vram.ipynb` executa em modo `REMOTE_SERVER=False` / `SMOKE_TEST=1` THEN the system SHALL perfilar os 7 modelos registrados e gravar `table2_profiling.csv` (contendo `device_name`, `precision`, `pytorch_version` e `peak_vram_mb`) e `manifest.json` (`status="COMPLETE"`) em `results_reproduction/runs/<run_id>/short/01b/` sem executar inferência sobre os Parquets de teste.

**Independent test:** executar `notebooks/reproduction/short/01b_profiling_gpu_and_vram.ipynb` em modo `REMOTE_SERVER=False` e passar o `table2_profiling.csv` gerado por `transform_table_2_profiling`, conferindo preservação exata de `peak_vram_mb`, `device_name`, `precision` e `pytorch_version`.

## Out of scope

| Excluded | Why |
| --- | --- |
| Reexecução em GPU remota de `short/01`, `short/01b`, `short/09b`, `short/09` e `short/10` | Execução de cluster pós-merge; depende de acesso às GPUs e bancos remotos |
| Reconciliação textual de `95.91%` vs `95.89%` em `manuscript.py` e `overlap_contract.py` | Depende dos números gerados após a execução completa de `short/09` e `short/10` na máquina remota |
| Ajuste de hiperparâmetros ou retreinamento de CNNs | Fora do escopo P0 (sem retreinamento de CNNs) |

## Assumptions

| Assumption | Chosen default | Rationale | Confirmed? |
| --- | --- | --- | --- |
| Classificador primário de $k$-mers no C03 | `Kmer-MultinomialNB` com `k=6`, `alpha=1.0`, mantendo `Kmer-LogisticRegression` (`SGDClassifier(loss="log_loss")`) disponível como opção na CLI | `MultinomialNB` com `partial_fit` treina em uma passagem sobre ~15M fragmentos e 13.683 classes com ~224 MB de RAM; `LogisticRegression` L-BFGS não cabe em memória | n |
| Ponto de disparo via novos notebooks leves | Criar `short/01b_profiling_gpu_and_vram.ipynb` e `short/09b_kmer_baseline_c03.ipynb` reaproveitando artefatos já materializados | Solicitado explicitamente pelo usuário para evitar reexecução de notebooks pesados e demorados | y |

**Open questions:** none - all resolved or logged above.

## Observable

| Surface | Decision | Landing |
| --- | --- | --- |
| command `scripts/run_c03_kmer_baseline.py` | output format and verbosity | AC 6 |
| command `scripts/run_c03_kmer_baseline.py` | every flag and its default | AC 6 |
| command `scripts/run_c03_kmer_baseline.py` | exit codes | AC 6, AC 7, AC 8 |
| command `scripts/run_c03_kmer_baseline.py` | what it prints when it fails halfway | AC 8 |
| command `notebooks/reproduction/short/09b_kmer_baseline_c03.ipynb` | output format, flags and failure reporting | AC 6, AC 11 |
| command `notebooks/reproduction/short/01b_profiling_gpu_and_vram.ipynb` | output format, flags and failure reporting | AC 12, AC 17 |
| API `profile_inference_model` | response shape | AC 12, AC 13, AC 14 |
| API `profile_inference_model` | error shape and codes | existing - raises standard `RuntimeError`/`ValueError` from PyTorch on invalid device or input shape |
| API `profile_inference_model` | who may call it, versioning, rate limits | n/a - internal Python library function, not a networked service |

## Sources

- `P0_EXECUTION_ANALYSIS.md` (Categoria 3, Notas 02, 05 e 31) — define os requisitos do baseline de $k$-mers no C03 e do profiling estendido com GPU, precisão, PyTorch e peak VRAM.
- `.specs/STATE.md` (AD-011, AD-017, AD-021, AD-030, AD-045) — fixa os contratos de denominador estrito, topologia remota/smoke test, protocolo `c03_paired_v1`, bootstrap pareado e proibição de zero-filling em T2.
