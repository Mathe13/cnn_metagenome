# Auditoria Metodológica — Seção 2.6: Sequence Corruption and Sliding-Window Inference

- **Repositório:** `cnn_metagenome`
- **Commit base auditado (`HEAD`):** `54135b1` (branch `main`)
- **Escopo:** Auditoria exclusivamente de leitura das implementações históricas (`short/`, `long/`), implementações modulares (`src/viral_cnn/`), notebooks de reprodução (`notebooks/reproduction/`), artefatos e manifestos (`results_reproduction/`), documentação metodológica (`docs/`) e manuscrito v2 (`paper/manuscript_review.tex`, `paper/manuscript_submission.tex`).
- **Regime de evidência:** Nenhuma linha de código foi alterada, nenhum experimento foi executado e o manuscrito não foi editado. Todas as afirmações técnicas utilizam estritamente as classificações `VERIFIED_EXECUTED`, `VERIFIED_CODE`, `IMPLEMENTED_NOT_RUN`, `DIVERGENT`, `NOT_RECOVERED` e `NOT_APPLICABLE`.

---

## 1. Resumo Executivo

A auditoria identificou cinco pontos críticos que precisam ser conciliados antes da reescrita da Seção 2.6 do manuscrito:

1. **Divergência no mascaramento de padding durante a corrupção (`DIVERGENT`):** Na implementação histórica de treinamento e robustez (`short/finetune_resnet50_species.ipynb` e `short/finetune_convnext_species.ipynb`, célula 6, `inject_noise`), a máscara de Bernoulli era aplicada sobre todas as 512 posições do tensor de tokens, **sem excluir tokens de padding ou bases ambíguas (`index == 4`)**. Nessa implementação histórica, posições não canônicas selecionadas com probabilidade $\epsilon$ eram sobrescritas por bases canônicas uniformes $\{A, C, G, T\}$, fazendo com que a relação $r_{\text{eff}} = 0{,}75\,\epsilon$ seja exata apenas sobre posições originalmente canônicas (sobre todas as 512 posições, a taxa esperada é $(0{,}75 + 0{,}25\,p_{\text{pad}})\,\epsilon$). Na implementação modular (`src/viral_cnn/eval/noise.py:9-56`, executada em `m02-97c51b52e5344e58/short/01`) e no protocolo pareado C03 (`src/viral_cnn/baselines/preparation.py:162-211`, executado em `c03-20261107-03`), existe máscara explícita `valid_mask` preservando tokens não canônicos; nesses artefatos, as taxas empíricas observadas confirmam $0{,}75\,\epsilon$ com precisão de 4 casas decimais.
2. **Divergência no modelo de ruído do benchmark histórico de baselines (`DIVERGENT`):** O notebook histórico `short/benchmark_cnns_kraken2_blast_overlap.ipynb` (células 4 e 7) utilizou `NOISE_MODE = "substitution"` (substituição obrigatória para uma base distinta via deslocamento modular `rng.integers(1, 4)`), produzindo taxa efetiva de mutação igual a $1{,}0\,\epsilon$ com máscaras **aninhadas** entre níveis de $\epsilon$ — incompatível com o protocolo de reamostragem com reposição ($0{,}75\,\epsilon$) descrito no manuscrito. O protocolo modular C03 (`c03-20261107-03`) corrigiu essa divergência para `resample_including_original_v1` ($0{,}75\,\epsilon$, máscaras independentes por `(rate, query_id)`, `273.660` queries materializadas e validadas por SHA-256), com todas as 40 condições (`BLASTN`, `Kraken2-flat`, 5 CNNs e `Kmer-MultinomialNB`) completas (`VERIFIED_EXECUTED`), restando apenas a execução do notebook consolidador `09_benchmark_cnns_kraken2_blast_overlap.ipynb` (`IMPLEMENTED_NOT_RUN`).
3. **Realizações de corrupção e escopo dos intervalos de confiança (`VERIFIED_EXECUTED` / `NOT_RECOVERED`):** Tanto na avaliação histórica quanto nas execuções modulares M02 (`m02-97c51b52e5344e58/short/01`) e C03 (`c03-20261107-03`), foi avaliada **exatamente 1 realização de corrupção por nível de $\epsilon$** (`noise_realizations_per_rate = 1`). No protocolo histórico, as sementes por nível de $\epsilon$ não eram reinicializadas (`NOT_RECOVERED` a sequência exata de estados do RNG CUDA) e o benchmark histórico de robustez nos notebooks de fine-tuning avaliava apenas `limit_batches = 100`. Os intervalos de confiança por bootstrap (`c04_stratified_fragment_v1`, 2.000 reamostragens estratificadas por táxon, `seed=42`) quantificam exclusivamente incerteza amostral dos fragmentos do conjunto de teste para uma única realização de ruído e uma única execução de treinamento (`training_variability_estimated = False`).
4. **Regras de fronteira e desempate do *Sliding-Window Voter* (`VERIFIED_EXECUTED` / `DIVERGENT`):** Ambas as implementações (histórica e modular) utilizam janela $W = 512$ bp, passo $S = 256$ bp (50% de sobreposição) e **descartam a cauda incompleta** $r = (M - 512) \bmod 256$. Para $M < 512$, o código histórico (`long/cnn-long-voter.ipynb`, células 16–17) **descartava silenciosamente** a sequência e não convertia letras minúsculas (`.upper()` ausente); o módulo atual (`src/viral_cnn/inference/voter.py:42-77`) normaliza maiúsculas e implementa `handle_short="pad"` e `handle_short="skip"` separadamente (ambos executados em `c02-20261109T012615-2e5a72b2` com $\epsilon = 0$). Na votação majoritária, ambas utilizam `torch.mode`, desempatando deterministicamente pelo **menor índice de classe (`min_index`)**, o que introduz dependência da ordenação dos índices taxonômicos. A corrupção de sequências longas não existia no protocolo histórico (`NOT_APPLICABLE`); no módulo C02 (`audit_long.py:375-395`), está implementada antes da extração de janelas (garantindo consistência em regiões sobrepostas), mas ainda não foi executada para $\epsilon > 0$ (`IMPLEMENTED_NOT_RUN`).
5. **Definição de confiança e diagnóstico C02 (`VERIFIED_EXECUTED` / `DIVERGENT`):** No notebook histórico de comparação em sequências longas (`long/cnn-long-voter-compare.ipynb`, célula 14), a "confiança" reportada era a **média aritmética das probabilidades Top-1 por janela** ($\frac{1}{N_w}\sum_{w=1}^{N_w}\max_c p_{w,c}$), medida distinta tanto da probabilidade máxima do Softmax sobre a média de logits ($\max_c \mathrm{softmax}(\bar{z})_c$, usada em `audit_long.py:calibrate_mean_logits`) quanto da proporção de votos majoritários e de calibração formal (ECE/Brier/NLL). Na execução C02 (`c02-20261109T012615-2e5a72b2`, $N = 435{,}050$ subsequências), o mapeamento 1-based → 0-based e a equivalência FP32 em janela única foram verificados, mas o diagnóstico causal para a queda do ConvNeXt em sequências longas permanece `INCONCLUSIVE` (`"operational long-sequence observations only"`), e o status `seen_genome` segue `unknown`. O texto atual de `paper/manuscript_review.tex` (L44) e `results_reproduction/long_voter/table_12_long_voter_comparison.csv` atribui causalidade ("length bias in simulation and logit pulling in pre-softmax averaging" / "perda de calibração pré-softmax") que **não é sustentada** pelo diagnóstico C02 atual.

---

## 2. Inventário de Arquivos e Artefatos Consultados

### 2.1. Implementações históricas (`short/` e `long/`)
| Arquivo | Escopo auditado | Papel |
|---|---|---|
| `short/finetune_resnet50_species.ipynb` (células 6–13) | `inject_noise`, loop de treino/validação (`NOISE_RATE_TRAIN = 0.05`), `evaluate_robustness` (`limit_batches = 100`) | Origem histórica do fine-tuning com ruído e avaliação de robustez da ResNet50 |
| `short/finetune_convnext_species.ipynb` (células 6–13) | `inject_noise`, loop de treino/validação (`NOISE_RATE_TRAIN = 0.05`), `evaluate_robustness` | Origem histórica do fine-tuning com ruído e avaliação de robustez da ConvNeXt |
| `short/utils/train_test.py` | Loop de avaliação base (`evaluate_model`) | Utilitário histórico compartilhado de treino/teste |
| `short/benchmark.ipynb` | Avaliação histórica em fragmentos curtos | Referência histórica de benchmark sem baselines externos |
| `short/benchmark_cnns_kraken2_blast_overlap.ipynb` (células 4, 7, 11, 19–32) | `NOISE_MODE = "substitution"`, `corrupt_sequence`, `TEST_PER_CLASS = 20`, exportação de FASTAs | Origem histórica da comparação CNNs vs. Kraken2 vs. BLASTN |
| `long/cnn-long-voter.ipynb` (células 4, 16, 17, 22, 24) | `DNA_MAP`, `prepare_windows`, `evaluate_long_sequences`, `check_top5_consensus` | Origem histórica da inferência *sliding-window* em sequências longas |
| `long/cnn-long-voter-compare.ipynb` (células 1–17) | `gerar_relatorio_confiabilidade`, `calcular_confianca`, `comparar_especialistas` | Origem histórica das estatísticas de confiança, faixas de F1 e comparação ResNet50 vs. ConvNeXt em sequências longas |
| `long/long_loss_function.ipynb` | Inspeção de perda em sequências longas | Verificação de ausência de ruído ou reponderação histórica |

### 2.2. Implementações modulares (`src/viral_cnn/`)
| Arquivo | Linhas auditadas | Função / Classe |
|---|---|---|
| `src/viral_cnn/eval/noise.py` | L1–L84 | `inject_noise`, `calculate_effective_noise_rate` |
| `src/viral_cnn/eval/runner.py` | L404–L535 | `evaluate_dataloader` (gerador CPU `seed=42` por taxa, cálculo de `effective_noise`, confiança Top-1) |
| `src/viral_cnn/eval/uncertainty.py` | L1–L78 | `stratified_fragment_bootstrap` (`c04_stratified_fragment_v1`, 2.000 repetições) |
| `src/viral_cnn/m02_workflow.py` | L1–L40 | Declaração `noise_realizations_per_rate = 1`, `training_variability_estimated = False` |
| `src/viral_cnn/baselines/preparation.py` | L162–L358 | `corrupt_c03_sequence`, `prepare_c03_baseline_package` (`c03_paired_v1`, `resample_including_original_v1`) |
| `src/viral_cnn/inference/voter.py` | L1–L204 | `extract_windows`, `aggregate_window_logits`, `LongSequenceVoter`, `VoterPrediction` |
| `src/viral_cnn/inference/audit_long.py` | L31–L75, L308–L410 | Equivalência FP32 em janela única, `shared_noise_conditions`, `calibrate_mean_logits`, `stratify_long_errors`, `compare_query_and_taxon_accuracy` |

### 2.3. Notebooks de reprodução, artefatos e documentação
| Arquivo / Manifesto | Execução / Commit | Estado de evidência |
|---|---|---|
| `results_reproduction/runs/m02-97c51b52e5344e58/short/01/benchmark_clean_noise_summary.csv` | `m02-97c51b52e5344e58` (`is_smoke_test=False`, `COMPLETE`, $N=1{,}706{,}270$) | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-e7498ed4b36d4acd/short/02/calibration_audit_noise.csv` | `m02-e7498ed4b36d4acd` (`is_smoke_test=False`, `COMPLETE`) | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/c03-20261107-03/c03-baseline-preparation/prepared/preparation_manifest.json` e `query_manifest_noise_{00,02,05,10,15}.json` | `c03-20261107-03` (`is_smoke_test=False`, `COMPLETE`, `273.660` queries, 40 condições completas nos commits `7aa0e5d` e `949031b`) | `VERIFIED_EXECUTED` |
| `notebooks/reproduction/long/02_cnn_long_voter_inference.ipynb` e `03_cnn_long_voter_compare.ipynb` (saídas salvas) | `c02-20261109T012615-2e5a72b2` (commit `d40fdf6`, `is_smoke_test=False`, $N=435{,}050$, $\epsilon=0$, modos `pad` e `skip`) | `VERIFIED_EXECUTED` (apenas $\epsilon=0$) |
| `results_reproduction/long_voter/table_12_long_voter_comparison.csv` | Tabela estática local com notas editoriais não validadas pelo C02 | `DIVERGENT` |
| `docs/long_sequence_inference_audit.md` | Contrato técnico C02 e limites de inferência | Documentação de referência |
| `paper/manuscript_review.tex` e `paper/manuscript_submission.tex` | Texto atual da v2 e notas de revisão `\notavdois` | Manuscrito auditado |

---

## 3. Auditoria da Corrupção de Nucleotídeos

### 3.1. Implementação do ruído

Existem **três** implementações distintas no repositório que precisam ser tratadas separadamente:

#### A. Implementação histórica de treinamento e robustez (`short/finetune_resnet50_species.ipynb` e `short/finetune_convnext_species.ipynb`, célula 6) — `VERIFIED_CODE` / `VERIFIED_EXECUTED` (histórico)
- **Função:** `inject_noise(sequences, noise_rate, num_features=4)`.
- **Representação e momento:** Recebe tensor inteiro `sequences` de forma `(B, 512)` já alocado em GPU (`torch.long` ou inteiro com alfabeto `0=A, 1=C, 2=G, 3=T, 4=padding/ambíguo`), **antes** da camada `OneHotEmbedding`.
- **Trecho de código:**
  ```python
  mask = torch.rand(sequences.shape, device=sequences.device) < noise_rate
  random_bases = torch.randint(0, num_features, sequences.shape, device=sequences.device)
  noisy_sequences = torch.where(mask, random_bases, sequences)
  ```
- **Distribuições e propriedades:**
  - Seleção de posições: Bernoulli independente por posição e por sequência, $M_{i,j} \sim \mathrm{Bernoulli}(\epsilon)$, via `torch.rand(...) < noise_rate`.
  - Substituto: Uniforme discreto sobre $\{0, 1, 2, 3\}$ (`A, C, G, T`), $U_{i,j} \sim \mathrm{Uniform}(\{0, 1, 2, 3\})$, independente de $x_{i,j}$ e entre posições/sequências.
  - **Possibilidade de ressortear o original:** Sim. Para $x_{i,j} \in \{0, 1, 2, 3\}$, $\Pr(U_{i,j} = x_{i,j}) = 1/4$.
  - **Preservação do comprimento:** Sim; apenas substituições ponto a ponto (nenhuma inserção ou deleção).
  - **Níveis de corrupção:** Fine-tuning com `NOISE_RATE_TRAIN = 0.05` aplicado tanto ao treino (célula 9, linha 66) quanto à validação (célula 9, linha 109); avaliação de robustez com `noise_levels = [0.0, 0.02, 0.05, 0.10, 0.15]`.

#### B. Implementação modular de avaliação (`src/viral_cnn/eval/noise.py:9-56`) — `VERIFIED_EXECUTED` (`m02-97c51b52e5344e58/short/01`)
- **Função:** `inject_noise(sequences, noise_rate, num_features=4, generator=None)`.
- **Diferença estrutural em relação ao histórico:** Introduz máscara explícita de posições canônicas válidas e aceita um `torch.Generator` determinístico:
  ```python
  valid_mask = (sequences >= 0) & (sequences < num_features)
  bernoulli_mask = torch.rand(sequences.shape, device=sequences.device, generator=generator) < noise_rate
  mutation_mask = bernoulli_mask & valid_mask
  random_bases = torch.randint(0, num_features, sequences.shape, device=sequences.device, generator=generator)
  return torch.where(mutation_mask, random_bases, sequences)
  ```
- **Momento:** Aplicado ao tensor inteiro `(B, 512)` em CPU (dentro de `evaluate_dataloader`, `src/viral_cnn/eval/runner.py:456-470`) antes da transferência para GPU e antes de `OneHotEmbedding`.

#### C. Implementação de baselines — Histórico (`short/benchmark_cnns_kraken2_blast_overlap.ipynb`) vs. Modular C03 (`src/viral_cnn/baselines/preparation.py`) — `DIVERGENT`
- **Histórico (`short/benchmark_cnns_kraken2_blast_overlap.ipynb`, células 4 e 7, `VERIFIED_CODE`):** Operava sobre strings ASCII (`np.frombuffer(..., dtype="S1")`) com `NOISE_MODE = "substitution"`: para cada posição canônica `ACGT` selecionada com probabilidade $\epsilon$, aplicava deslocamento modular `shifts = rng.integers(1, 4)` sobre o alfabeto `[A, C, G, T]`, **impedindo** a escolha da base original (taxa efetiva $= 1{,}0\,\epsilon$, não $0{,}75\,\epsilon$).
- **Modular C03 (`src/viral_cnn/baselines/preparation.py:162-211`, `VERIFIED_EXECUTED` em `c03-20261107-03`):** Opera sobre strings ASCII (`resample_including_original_v1`) com máscara estrita em `ACGT` (`valid = np.isin(bases, b"ACGT")`) e ressorteio uniforme entre `{A, C, G, T}` **incluindo a base original** (`rng.integers(0, 4)`), restaurando a taxa efetiva esperada $0{,}75\,\epsilon$ antes tanto da gravação em FASTA (Kraken2/BLASTN) quanto da tokenização para CNNs e k-mers.

#### Formulação matemática real

Seja $x = (x_1, \dots, x_L)$ uma sequência de comprimento $L$ sobre o alfabeto estendido $\Sigma_{\text{ext}} = \Sigma \cup \{\perp\}$, onde $\Sigma = \{A, C, G, T\}$ (índices $0, 1, 2, 3$) e $\perp$ denota padding ou caracteres não canônicos/ambíguos (índice $4$). Para um parâmetro nominal $\epsilon \in [0, 1]$, sorteiam-se independentemente $M_j \sim \mathrm{Bernoulli}(\epsilon)$ e $U_j \sim \mathrm{Uniform}(\Sigma)$ para $j = 1, \dots, L$.

- **Implementação modular (`noise.py`, C03 `preparation.py`) — com máscara de posições válidas:**
  $$\tilde{x}_j = \begin{cases} U_j, & \text{se } M_j = 1 \text{ e } x_j \in \Sigma, \\ x_j, & \text{caso contrário.} \end{cases}$$
- **Implementação histórica de treino/robustez (`finetune_*_species.ipynb`) — sem máscara de posições válidas:**
  $$\tilde{x}_j = \begin{cases} U_j, & \text{se } M_j = 1, \\ x_j, & \text{se } M_j = 0. \end{cases}$$
- **Implementação histórica do benchmark de baselines (`benchmark_cnns_kraken2_blast_overlap.ipynb`, `NOISE_MODE="substitution"`):**
  $$\tilde{x}_j = \begin{cases} U'_j, & \text{se } M_j = 1 \text{ e } x_j \in \Sigma, \quad U'_j \sim \mathrm{Uniform}(\Sigma \setminus \{x_j\}), \\ x_j, & \text{caso contrário.} \end{cases}$$

### 3.2. Padding e bases não canônicas

| Aspecto | Histórico treino/robustez (`finetune_*.ipynb`) | Histórico baselines (`benchmark_*_overlap.ipynb`) | Modular avaliação curta (`noise.py` / `runner.py`) | Modular C03 (`preparation.py`) | Modular longa (`audit_long.py`) |
|---|---|---|---|---|---|
| Máscara de posições válidas | **Não** (`DIVERGENT`) | Sim (`np.isin(chars, BASES)`) | Sim (`0 <= x < 4`) | Sim (`np.isin(bases, b"ACGT")`) | Sim (via `noise.py`) |
| Padding / `N` / IUPAC pode ser corrompido? | **Sim** (sobrescrito por A/C/G/T) | Não (preservado) | Não (preservado) | Não (trailing `_` removido; `_` interno → `N`, preservado) | Não (preservado) |
| Condição de validade de $r_{\text{eff}} = 0{,}75\,\epsilon$ | Apenas sobre posições originalmente em $\Sigma$ | **Inválida** (taxa é $1{,}0\,\epsilon$) | **Exata** sobre posições em $\Sigma$ | **Exata** sobre posições em $\Sigma$ | **Exata** sobre posições em $\Sigma$ |

#### Condições de validade e expressão corrigida para $r_{\text{eff}}$

- **Com máscara de posições válidas (modular / C03):**
  - Condicionado a $x_j \in \Sigma$: $\Pr(\tilde{x}_j \neq x_j \mid x_j \in \Sigma) = \epsilon \cdot \frac{3}{4} = 0{,}75\,\epsilon$.
  - Condicionado a $x_j \notin \Sigma$: $\Pr(\tilde{x}_j \neq x_j \mid x_j \notin \Sigma) = 0$.
  - Sobre todas as $L$ posições de uma sequência com fração $p_{\text{pad}}$ de tokens não canônicos: $\mathbb{E}[r_{\text{all}}] = 0{,}75\,(1 - p_{\text{pad}})\,\epsilon$.
- **Sem máscara de posições válidas (histórico `finetune_*.ipynb`):**
  - Condicionado a $x_j \in \Sigma$: $\Pr(\tilde{x}_j \neq x_j \mid x_j \in \Sigma) = 0{,}75\,\epsilon$.
  - Condicionado a $x_j \notin \Sigma$ (índice 4): como $U_j \in \{0, 1, 2, 3\}$, sempre ocorre substituição quando $M_j = 1$, logo $\Pr(\tilde{x}_j \neq x_j \mid x_j \notin \Sigma) = 1{,}0\,\epsilon$.
  - Sobre todas as $L$ posições com fração $p_{\text{pad}}$ de tokens não canônicos:
    $$\mathbb{E}[r_{\text{all}}^{\text{hist}}] = \bigl(0{,}75\,(1 - p_{\text{pad}}) + 1{,}0\,p_{\text{pad}}\bigr)\,\epsilon = (0{,}75 + 0{,}25\,p_{\text{pad}})\,\epsilon.$$
  - Portanto, no treinamento histórico com $\epsilon = 0{,}05$, regiões de padding de fragmentos menores que 512 bp recebiam bases canônicas aleatórias com taxa 5%, em vez de permanecerem nulas após o one-hot.

#### Taxas efetivas observadas empiricamente (`VERIFIED_EXECUTED`)

1. **M02 Short Benchmark** (`results_reproduction/runs/m02-97c51b52e5344e58/short/01/benchmark_clean_noise_summary.csv`, $N = 1{,}706{,}270$, taxa efetiva medida sobre o primeiro lote de $\ge 16{,}384$ amostras — lote real de 40.960 fragmentos — restrita a `valid_mask`):
   | $\epsilon$ nominal | Esperado ($0{,}75\,\epsilon$) | Observado (`effective_noise`) |
   |---:|---:|---:|
   | `0.00` | `0.000000` | `0.000000` |
   | `0.02` | `0.015000` | `0.015003` |
   | `0.05` | `0.037500` | `0.037516` |
   | `0.10` | `0.075000` | `0.074946` |
   | `0.15` | `0.112500` | `0.112407` |

2. **C03 Paired Baselines** (`results_reproduction/runs/c03-20261107-03/c03-baseline-preparation/prepared/query_manifest_noise_{00,02,05,10,15}.json`, `273.660` queries, `83.758.777` bases elegíveis em `ACGT`):
   | $\epsilon$ nominal | Esperado ($0{,}75\,\epsilon$) | Bases alteradas | Observado |
   |---:|---:|---:|---:|
   | `0.00` | `0.000000` | `0` | `0.0000000` |
   | `0.02` | `0.015000` | `1.256.559` | `0.0150021` |
   | `0.05` | `0.037500` | `3.141.455` | `0.0375060` |
   | `0.10` | `0.075000` | `6.279.381` | `0.0749698` |
   | `0.15` | `0.112500` | `9.424.699` | `0.1125219` |

### 3.3. Realizações independentes e controle de aleatoriedade — Nota 33

| Propriedade | Histórico (`finetune_*.ipynb`) | Histórico (`benchmark_*_overlap.ipynb`) | Modular M02 (`runner.py` / `m02-97c51b52e5344e58`) | Modular C03 (`preparation.py` / `c03-20261107-03`) | Modular Long C02 (`audit_long.py`) |
|---|---|---|---|---|---|
| Realizações por $\epsilon$ | **1** (`VERIFIED_CODE`) | **1** (`VERIFIED_CODE`) | **1** (`VERIFIED_EXECUTED`, `noise_realizations_per_rate = 1`) | **1** (`VERIFIED_EXECUTED`) | **0** para $\epsilon>0$ (`IMPLEMENTED_NOT_RUN`); 1 para $\epsilon=0$ |
| Sementes / valores | Sem reset por $\epsilon$ (`NOT_RECOVERED` estado exato do RNG CUDA) | `SEED = 42`; `sha256(f"{SEED}:{qid}")[:8]` | `seed = 42` por taxa `r` | `seed = 42`; `sha256(f"{seed}:{rate:.2f}:{qid}")[:16]` | `seed = 42`; `sha256(f"{seed}:{rate:.12g}:{qid}")[:8] % (2**63-1)` |
| Biblioteca / RNG | PyTorch CUDA global (`torch.rand`, `torch.randint`) | NumPy `np.random.default_rng` | PyTorch CPU `torch.Generator().manual_seed(42)` | NumPy `np.random.default_rng` | PyTorch `torch.Generator` |
| Momento da inicialização | Fora de `evaluate_robustness` | Por `query_id` | Início de cada chamada `evaluate_dataloader` (um gerador por taxa `r`) | Por par `(rate, query_id)` | Por par `(rate, query_id)` |
| Máscara por sequência / batch | Independente por sequência e batch | Independente por sequência | Independente por sequência e batch (fluxo sequencial do gerador) | Independente por sequência | Independente por sequência longa (compartilhada entre janelas da mesma sequência) |
| Relação entre níveis de $\epsilon$ | Independentes | **Aninhadas** (mesma semente por `qid` gera vetor uniforme $u \in [0,1)^L$ reutilizado para todos os $\epsilon$) | Independentes (mesma semente inicial `42`, mas máscaras distintas por limiar `< r` — na prática acopladas ao mesmo fluxo uniforme por posição!) | **Independentes** (`rate` entra no hash SHA-256) | **Independentes** (`rate` entra no hash SHA-256) |
| Compartilhamento entre modelos | **Não** (cada notebook/modelo rodava sua própria chamada) | **Sim** (FASTAs persistidos) | **Sim** (cada modelo chama `evaluate_dataloader` com `seed=42` sobre partições determinísticas) | **Sim** (CSVs/FASTAs persistidos com SHA-256) | **Sim** (por design em `shared_noise_conditions`) |
| Geração vs. persistência | On-the-fly em GPU | Persistido (`test_noise_XX.fasta`) | On-the-fly em CPU (reprodutível por `seed=42`) | Persistido (`queries_noise_XX.{csv,fasta}`) | On-the-fly determinístico |

> **Observação técnica sobre o acoplamento de `evaluate_dataloader` (`src/viral_cnn/eval/runner.py:424-460`):** Em `evaluate_dataloader`, cria-se `noise_gen = torch.Generator(device="cpu").manual_seed(seed)` para **cada** `r in rates_to_run`. Como a ordem dos lotes e o consumo de números aleatórios (`torch.rand` seguido de `torch.randint` com exatamente o mesmo shape por lote) são idênticos para todo `r > 0`, as posições selecionadas em $\epsilon_1 < \epsilon_2$ satisfazem $\{u < \epsilon_1\} \subseteq \{u < \epsilon_2\}$ — ou seja, em M02 as máscaras entre níveis de $\epsilon > 0$ são **acopladas/aninhadas** (técnica de números aleatórios comuns), reduzindo variância nas diferenças entre níveis de $\epsilon$, ao passo que em C03 as máscaras são **independentes** entre níveis de $\epsilon$.

#### Separação rigorosa: bootstrap vs. realizações de corrupção vs. sementes de treinamento
- Em `src/viral_cnn/eval/uncertainty.py:11-78` (`c04_stratified_fragment_v1`, `VERIFIED_EXECUTED` em `m02-97c51b52e5344e58/short/01/c04_uncertainty.json`), os intervalos de confiança de 95% são calculados por **2.000 repetições de bootstrap estratificado por táxon** (`seed = 42`), reamostrando fragmentos dentro do conjunto de teste de **uma única realização de ruído** e **um único checkpoint treinado por modelo** (`noise_realizations_per_rate = 1`, `training_variability_estimated = False` em `src/viral_cnn/m02_workflow.py:18`).
- Portanto, os intervalos de confiança do estudo **não** estimam variabilidade entre realizações independentes de corrupção nem variabilidade entre sementes de treinamento.

### 3.4. Compatibilidade com baselines — Notas 02 e 05

| Critério | Protocolo histórico (`short/benchmark_cnns_kraken2_blast_overlap.ipynb`) | Protocolo modular C03 (`c03-20261107-03`, `src/viral_cnn/baselines/preparation.py`) |
|---|---|---|
| Mesmas queries entre métodos? | Sim no recorte do notebook (`TEST_PER_CLASS = 20`), mas protocolo de ruído divergia do benchmark principal de CNNs (`DIVERGENT`) | **Sim (`VERIFIED_EXECUTED`)**: `273.660` queries (`per_species = 20`, 13.683 espécies), `class_order_sha256 = e9710b5ad9d74b6d2a8b6cd7177cf4a625cb92172edf4950f8fdf7dba55ffadc` |
| Mesmas sequências corrompidas? | Sim entre si no notebook, mas com `NOISE_MODE = "substitution"` ($1{,}0\,\epsilon$) e máscaras aninhadas | **Sim (`VERIFIED_EXECUTED`)**: materializadas em `queries_noise_{00,02,05,10,15}.{csv,fasta}` com `query_content_sha256`, `fasta_sha256` e `query_ids_sha256` |
| Significado de $\epsilon$ igual em todos os métodos? | **Não em relação à Seção 2.6** ($1{,}0\,\epsilon$ vs. $0{,}75\,\epsilon$) | **Sim (`VERIFIED_EXECUTED`)**: `resample_including_original_v1` ($0{,}75\,\epsilon$) em todos os 8 métodos/modelos |
| Diferenças de pré-processamento | Padding `_` tratado de forma ad hoc; `NOT_RECOVERED` relatório final completo salvo | Contrato explícito `historical_padding_to_N_v1`: `_` à direita removido, `_` interno convertido em `N`, linhas sem `ACGT` excluídas |
| Execução completa vs. smoke test | `NOT_RECOVERED` (execução completa não auditada por manifesto) | **Execução completa (`is_smoke_test = False`)** para todas as 40 condições (`BLASTN`, `Kraken2-flat`, 5 CNNs em `7aa0e5d`, `Kmer-MultinomialNB` em `949031b`). Consolidação final em `notebooks/reproduction/short/09_benchmark_cnns_kraken2_blast_overlap.ipynb`: `IMPLEMENTED_NOT_RUN` |

---

## 4. Auditoria da Inferência por Sliding Window

### 4.1. Extração de janelas — Nota 16

- **Implementação histórica:** `long/cnn-long-voter.ipynb`, célula 16 (`prepare_windows(sequence, window_size=512, stride=256)`) — `VERIFIED_CODE`.
- **Implementação modular:** `src/viral_cnn/inference/voter.py:42-77` (`extract_windows(sequence, window_size=512, stride=256, handle_short="pad")`) — `VERIFIED_EXECUTED` (`c02-20261109T012615-2e5a72b2`, ambos `pad` e `skip`).

#### Parâmetros e regras exatas
- **Comprimento da janela ($W$):** `512` bp.
- **Passo / stride ($S$):** `256` bp.
- **Sobreposição entre janelas consecutivas:** `256` bp ($50\%$ de $W$).
- **Convenção de indexação e ordenação:** Indexação 0-based semiaberta $[s_k, s_k + W)$ com $s_k = k \cdot S$ para $k = 0, 1, \dots, N_w - 1$, gerada por `range(0, seq_len - window_size + 1, stride)` em ordem estritamente crescente da esquerda para a direita.
- **Fórmula exata do número de janelas ($N_w$):**
  - Para $M \ge W$:
    $$N_w(M) = \left\lfloor \frac{M - W}{S} \right\rfloor + 1 = \left\lfloor \frac{M - 512}{256} \right\rfloor + 1 = \left\lfloor \frac{M - 256}{256} \right\rfloor.$$
  - Nucleotídeos restantes na cauda:
    $$r(M) = (M - W) \bmod S = (M - 512) \bmod 256.$$
    Essa região final $[s_{N_w - 1} + W, M)$ é **descartada** (sem padding à direita e sem deslocamento da última janela para alinhar ao final da sequência), tanto no código histórico quanto no modular.
  - Para $M = W = 512$: $N_w = 1$, janela única $[0, 512)$, $r = 0$.
  - Para $M < W$ (`DIVERGENT` entre histórico e modular padrão):
    - **Histórico (`long/cnn-long-voter.ipynb`, células 16–17):** `if seq_len < window_size: return None` — a sequência é **silenciosamente ignorada** (`skip`), não entrando no denominador.
    - **Modular (`voter.py:61-69`):** Modo explícito `handle_short`:
      - `"skip"` (equivalente histórico): retorna `None` ($N_w = 0$).
      - `"pad"` (padrão modular): preenche à direita com $W - M$ tokens `4` (vetor nulo no one-hot), produzindo $N_w = 1$ janela $[0, 512)$.
- **Bases IUPAC e maiúsculas/minúsculas (`DIVERGENT`):**
  - **Histórico (`long/cnn-long-voter.ipynb`, célula 16):** `DNA_MAP = {'A': 0, 'C': 1, 'G': 2, 'T': 3}`; `[DNA_MAP.get(base, 4) for base in sequence]` **não** aplicava `.upper()` nem `.strip()`. Qualquer base minúscula (`a, c, g, t`), caractere IUPAC (`N, R, Y, ...`) ou espaço/quebra de linha virava token `4` (vetor nulo).
  - **Modular (`voter.py:55-58`):** Aplica `sequence.upper().strip()` antes do mapeamento `{A:0, C:1, G:2, T:3}`, convertendo bases IUPAC não canônicas para `4` (vetor nulo), mas preservando `a, c, g, t` minúsculas como canônicas.

#### Exemplos teóricos derivados do código ($W = 512$, $S = 256$)

| Comprimento $M$ (bp) | Modo | $N_w$ | Intervalos 0-based $[s_k, e_k)$ | Região descartada / preenchida |
|---:|---|---:|---|---|
| **500** | `skip` (histórico) | `0` | Nenhuma (`None`) | Sequência inteira descartada (500 bp) |
| **500** | `pad` (modular) | `1` | `[0, 512)` (dados em `[0, 500)`) | 12 posições preenchidas com token `4` em `[500, 512)` |
| **512** | `skip` / `pad` | `1` | `[0, 512)` | 0 bp |
| **513** | `skip` / `pad` | `1` | `[0, 512)` | 1 bp descartado: `[512, 513)` |
| **768** | `skip` / `pad` | `2` | `[0, 512)`, `[256, 768)` | 0 bp |
| **1.000** | `skip` / `pad` | `2` | `[0, 512)`, `[256, 768)` | 232 bp descartados: `[768, 1000)` |
| **1.024** | `skip` / `pad` | `3` | `[0, 512)`, `[256, 768)`, `[512, 1024)` | 0 bp |
| **10.000** | `skip` / `pad` | `38` | `[0, 512)`, `[256, 768)`, …, `[9472, 9984)` ($s_k = 256k$, $k=0\dots 37$) | 16 bp descartados: `[9984, 10000)` |

### 4.2. Corrupção das sequências longas

- **Protocolo histórico (`long/cnn-long-voter.ipynb` e `long/cnn-long-voter-compare.ipynb`):** Não possui qualquer rotina de corrupção de nucleotídeos (`NOT_APPLICABLE` historicamente — toda avaliação longa histórica foi conduzida em $\epsilon = 0$).
- **Implementação modular (`src/viral_cnn/inference/audit_long.py:375-395`, `shared_noise_conditions`):** `IMPLEMENTED_NOT_RUN` para $\epsilon > 0$.
  - **Ordem de aplicação:** A corrupção é aplicada **uma única vez à sequência longa completa, antes da extração de janelas**, usando `inject_noise` (`src/viral_cnn/eval/noise.py`) com semente determinística `local_seed = int(sha256(f"{seed}:{rate:.12g}:{qid}")[:8], 16) % (2**63 - 1)`.
  - **Consistência em sobreposições:** Como a segmentação ocorre após a corrupção, posições genômicas compartilhadas por janelas adjacentes (os 256 bp de sobreposição) apresentam **exatamente os mesmos nucleotídeos corrompidos** — não há inconsistência entre janelas nem máscaras independentes por janela.
  - **Compartilhamento:** A mesma sequência longa corrompida é compartilhada entre todos os modelos e entre ambas as estratégias de agregação (`mean_logits` e `majority_vote`).
  - **Execução real C02 (`c02-20261109T012615-2e5a72b2`):** Na execução salva em `notebooks/reproduction/long/02_cnn_long_voter_inference.ipynb`, `C02_NOISE_RATES` estava vazio, executando exclusivamente `noise_rates = [0.0]` (`VERIFIED_EXECUTED` apenas para $\epsilon = 0$).
- **Implicação metodológica:** Caso experimentos futuros com $\epsilon > 0$ em sequências longas sejam executados via `audit_long.py`, a corrupção pré-janelamento preserva a coerência física de uma única leitura/contig ruidoso (ao contrário de corromper janelas independentemente, o que forneceria ao agregador múltiplas realizações artificiais da mesma posição genômica e inflaria a robustez aparente).

### 4.3. Votação majoritária — Nota 16

- **Funções:** `evaluate_long_sequences` (`long/cnn-long-voter.ipynb`, célula 17 — `VERIFIED_CODE`) e `aggregate_window_logits` (`src/viral_cnn/inference/voter.py:79-123` — `VERIFIED_EXECUTED` em `c02-20261109T012615-2e5a72b2`).
- **Mecanismo exato:**
  - Seja $z^{(w)} \in \mathbb{R}^{C}$ o vetor de logits brutos da janela $w \in \{1, \dots, N_w\}$ ($C = 13{,}683$ para Species).
  - Cada janela emite **exatamente 1 voto duro**:
    $$\hat{y}^{(w)} = \arg\max_{c \in \{0, \dots, C-1\}} z_c^{(w)}$$
    (matematicamente equivalente a aplicar `argmax` sobre $\mathrm{softmax}(z^{(w)})$, pela monotonicidade estrita da exponencial).
  - A contagem de votos por classe é $V(c) = \sum_{w=1}^{N_w} \mathbb{I}(\hat{y}^{(w)} = c)$.
  - A classe final é computada via `torch.mode(window_winners).values.item()`:
    $$\hat{y}_{\text{vote}} = \min \left( \arg\max_{c \in \{0, \dots, C-1\}} V(c) \right).$$
- **Critério de desempate e dependência taxonômica:** `torch.mode` desempatou e continua desempatando deterministicamente pelo **menor índice numérico de classe (`min_index`)**. Como os índices correspondem à ordenação da tabela `species_name_ids.csv` (1-based subtraído de 1), empates em sequências com poucas janelas (especialmente $N_w = 2$ ou $N_w$ par) favorecem sistematicamente táxons com menor `tax_id_original`.
- **Entradas sem janelas válidas ($N_w = 0$):** No modo `skip`, a sequência retorna `None` e é descartada antes da agregação. No código modular, `aggregate_window_logits` exige `logits.ndim == 2` e `num_windows > 0` (`voter.py:96-98`).
- **Top-5 na votação (`DIVERGENT` entre histórico e modular):**
  - O voto majoritário em `voter.py` produz apenas Top-1 (`pred_majority_vote`); o Top-5 retornado em `VoterPrediction` (`top5_mean_indices`, `top5_mean_probs`) provém exclusivamente do **Mean-Logit Aggregation**.
  - No notebook histórico (`long/cnn-long-voter.ipynb`, célula 24, `check_top5_consensus`), o Top-5 de consenso foi calculado **somando as probabilidades Top-5 de cada janela por classe** (`dict_soma[c] += p`) e tomando as 5 maiores somas — uma terceira regra de agregação (soma parcial de probabilidades Top-5), distinta tanto da contagem de votos quanto da média de logits.

### 4.4. Mean-logit aggregation

- **Funções:** `evaluate_long_sequences` (`long/cnn-long-voter.ipynb`, célula 17) e `aggregate_window_logits` (`src/viral_cnn/inference/voter.py:100-103`).
- **Mecanismo exato (`VERIFIED_EXECUTED`):**
  - Agrega **logits brutos pré-Softmax** (não probabilidades) por **média aritmética simples não ponderada** ao longo da dimensão das janelas (`dim = 0`), atribuindo peso igual $1/N_w$ a cada janela:
    $$\bar{z} = \frac{1}{N_w} \sum_{w=1}^{N_w} z^{(w)} \in \mathbb{R}^{C}.$$
  - O **Softmax é aplicado somente após a agregação**:
    $$\bar{p} = \mathrm{softmax}(\bar{z}), \qquad \bar{p}_c = \frac{\exp(\bar{z}_c)}{\sum_{k=0}^{C-1} \exp(\bar{z}_k)}.$$
  - **Top-1 e Top-5:**
    $$\hat{y}_{\text{mean}} = \arg\max_{c} \bar{z}_c = \arg\max_{c} \bar{p}_c, \qquad \mathrm{Top5}_{\text{mean}} = \mathrm{topk}(\bar{p}, k=5).$$
- **Batching de sequências com números diferentes de janelas:** Tanto na implementação histórica (`long/cnn-long-voter.ipynb`, célula 17) quanto na modular (`LongSequenceVoter.predict`, `src/viral_cnn/inference/voter.py:175-204`), **cada sequência longa é processada individualmente**; apenas suas próprias $N_w$ janelas são fatiadas em mini-lotes de até `batch_size = 2048` janelas na GPU e concatenadas em `full_logits` de shape `(N_w, C)`. Portanto, **não existe padding cross-sequence** nem contaminação entre sequências com diferentes $N_w$.

---

## 5. Auditoria da Confiança e Agregação

### 5.1. Definições operacionais por protocolo (`DIVERGENT`)

| Protocolo / Artefato | Estratégia | Definição operacional no código | O que mede | Calibração formal? |
|---|---|---|---|---|
| **Histórico longo** (`long/cnn-long-voter-compare.ipynb`, célula 14, `calcular_confianca`) | Usada junto a `pred_mean_logits` | $\mathrm{Conf}_{\text{hist-long}}(x) = \frac{1}{N_w}\sum_{w=1}^{N_w} \max_c p_c^{(w)}$ (média do `janela[0]` em `window_top5_probs`) | Média das máximas probabilidades **por janela** (mesmo que as janelas votem em classes diferentes!) | **Não** |
| **Modular longo C02** (`src/viral_cnn/inference/voter.py:102` e `audit_long.py:calibrate_mean_logits`) | Mean-Logit Aggregation | $\mathrm{Conf}_{\text{mean-logit}}(x) = \max_c \mathrm{softmax}(\bar{z})_c$ (`top5_mean_probs[0]`) | Maior componente do Softmax dos logits agregados (confiança da classe predita) | **Sim** (ECE e NLL implementados em `calibrate_mean_logits`, com `probability_source = "softmax of mean pre-softmax window logits"`) |
| **Modular longo C02** (`voter.py`) | Majority Vote | Não define coluna de proporção de votos (`vote_share` ausente em `VoterPrediction`) | N/A | **Não** |
| **Modular curto M02** (`src/viral_cnn/eval/runner.py`, `m02-97c51b52e5344e58/short/01` e `m02-e7498ed4b36d4acd/short/02`) | Janela única (512 bp) | $\mathrm{Conf}_{\text{short}}(x) = \max_c \mathrm{softmax}(z)_c$ | Confiança Top-1 da classe predita | **Sim** (ECE, Brier e NLL em `m02-e7498ed4b36d4acd/short/02/calibration_audit_noise.csv`, `VERIFIED_EXECUTED`) |

### 5.2. Distinção conceitual e níveis de agregação
- **Confiança da classe predita vs. classe verdadeira vs. calibração:** Nenhuma das rotinas históricas de confiança mede a probabilidade atribuída à classe verdadeira ($p_{y_{\text{true}}}$) nem calibração probabilística formal. No histórico de sequências longas (`long/cnn-long-voter-compare.ipynb`, célula 14), a agregação ocorria em três níveis sucessivos:
  1. **Por janela:** `janela[0] = max_c softmax(z^(w))_c`.
  2. **Por subsequência:** média simples sobre as $N_w$ janelas (`np.mean(top1_probs)`).
  3. **Por espécie:** média simples das subsequências daquela espécie (`groupby('y_true').agg(Confianca_Media=('confianca', 'mean'))`).
  4. **Por faixa de F1:** média macro não ponderada sobre as espécies da faixa (`groupby('Faixa_Confiabilidade').agg(Confianca_Media_Faixa=('Confianca_Media', 'mean'))`).
- **Aderência ao manuscrito:** No manuscrito, reportar "mean confidence" em faixas de F1 para sequências longas sem explicitar que o cálculo histórico usava a média das máximas probabilidades por janela (e não $\max_c \mathrm{softmax}(\bar{z})_c$) gera ambiguidade metodológica. Além disso, o termo "calibração" só deve ser usado onde ECE, Brier ou NLL foram formalmente calculados (`m02-e7498ed4b36d4acd/short/02` e `calibrate_mean_logits` em C02).

---

## 6. Unidade Experimental e Mapeamento Taxonômico

### 6.1. Unidade experimental — Nota 47 (`VERIFIED_EXECUTED`)
- **Significado de *sample* em sequências longas:** Cada *sample* é uma **subsequência genômica longa completa** (contig/subsequência avaliada integralmente pelo Voter), **não** uma janela individual de 512 bp e **não** uma realização múltipla de ruído.
- **Cardinalidade e classificação:** Cada subsequência recebe exatamente **uma** predição final por estratégia de agregação (`pred_mean_logits` e `pred_majority_vote`).
- **Denominadores verificados em C02 (`c02-20261109T012615-2e5a72b2`, `notebooks/reproduction/long/03_cnn_long_voter_compare.ipynb`, célula 9):**
  - `table_12_n = 435,050` subsequências (`excluded = 0`).
  - **Acurácia ponderada por query (micro / global):** `0.726854` (`72,69%` para ResNet50 — coincide com o valor publicado na Tabela 12).
  - **Acurácia macro por táxon (média simples das acurácias por espécie):** `0.797340` (`79,73%` para ResNet50; diferença `+7,05 pp` em relação à ponderada por query).
- **Agregação por espécie:** Em `long/cnn-long-voter-compare.ipynb` (célula 14) e em `audit_long.py` (`compare_query_and_taxon_accuracy`), o agrupamento é feito por `y_true` (espécie verdadeira), contando subsequências (`Amostras`), acertos (`Acertos`) e F1 one-vs-rest sobre as subsequências.
- **Bootstrap:** Não há bootstrap implementado ou executado para as métricas da Tabela 12 em sequências longas (`NOT_APPLICABLE` no protocolo atual); nos fragmentos curtos (M02), o bootstrap (`c04_stratified_fragment_v1`) usa o **fragmento de 512 bp** como unidade amostral.

### 6.2. Mapeamento de classes — Nota 45 (`VERIFIED_EXECUTED` / `INCONCLUSIVE`)
- **Origem dos mapeamentos:**
  - Dataset curto / cabeças dos modelos Species: `species_name_ids.csv` (13.683 espécies, IDs 1-based `1..13683`; rótulos internos do modelo 0-based `0..13682`).
  - Dataset longo: `mapping_species_final.csv` mapeia o identificador local do dataset longo (`new_model_label` / `species_id`) para `tax_id_original` (ID 1-based de `species_name_ids.csv`), sendo o índice canônico 0-based `y_true = tax_id_original - 1`.
- **Cobertura de espécies:** O dataset longo histórico (`long/prepare database.ipynb` e `long/cnn-long-voter-compare.ipynb`, célula 14) contém **13.033–13.036 espécies** (subconjunto das 13.683 espécies das cabeças dos modelos; 647–650 espécies do treino não aparecem no conjunto longo).
- **Integridade de cabeças e compatibilidade verificada em C02 (`c02-20261109T012615-2e5a72b2`):**
  - `LongSequenceVoter._validate_head_dimensions` (`voter.py:160-174`) valida explicitamente que `model.fc.out_features` (ResNet50) ou `model.head.out_features` (ConvNeXt) coincide com `13683`.
  - A equivalência numérica entre o caminho de inferência de janela única (`predict_sequence`) e o `LongSequenceVoter` foi verificada em FP32 (`audit_long.py:31-75`, tolerância máxima `1e-5`).
  - A execução C02 (`c02-20261109T012615-2e5a72b2`) avaliou todas as 5 variantes (`resnet_clean_species`, `resnet_noise_species`, `convnext_zero_species`, `convnext_transfer_species`, `convnext_noise_species`) sob ambos os modos (`pad` e `skip`) no mesmo conjunto de `435.050` subsequências em $\epsilon = 0$.
- **Problemas confirmados vs. hipóteses não testadas para a queda do ConvNeXt (Nota 45):**
  - **Confirmado (eliminado como causa trivial no C02):** Não há incompatibilidade de dimensão da cabeça classificadora (13.683), nem divergência numérica entre o pipeline de janela única e o `LongSequenceVoter` em FP32; a diferença entre acurácia por query (`72,69%`) e macro por táxon (`79,73%`) confirma desbalanceamento de composição entre espécies (`SUPPORTED` em C02).
  - **Não comprovado (`INCONCLUSIVE` em `c02-20261109T012615-2e5a72b2`):** O diagnóstico C02 conclui explicitamente `"status": "INCONCLUSIVE", "claim": "operational long-sequence observations only"`. As hipóteses de (a) perda de calibração pré-softmax / *logit pulling* na agregação de janelas, (b) sensibilidade do ConvNeXt à distribuição de comprimentos ou conteúdo IUPAC/padding, e (c) sobreposição entre os genomas de referência do NCBI no conjunto longo e os fragmentos de treino (`seen_genome = unknown`) **permanecem hipóteses não comprovadas causalmente** e não devem ser apresentadas como causas demonstradas no manuscrito.

---

## 7. Comparação entre Implementação Histórica e Modular

| Dimensão | Implementação histórica (`short/`, `long/`) | Implementação modular (`src/viral_cnn/`) | Classificação |
|---|---|---|---|
| Máscara de padding na corrupção (`finetune_*.ipynb` vs `noise.py`) | Ausente (corrompe índice `4` para A/C/G/T) | Presente (`valid_mask = (0 <= x < 4)`) | `DIVERGENT` |
| Modelo de ruído em baselines (`benchmark_*_overlap.ipynb` vs C03) | `NOISE_MODE="substitution"` ($1{,}0\,\epsilon$), máscaras aninhadas | `resample_including_original_v1` ($0{,}75\,\epsilon$), máscaras independentes | `DIVERGENT` |
| Reprodutibilidade do RNG na avaliação curta | RNG CUDA global sem reset; `limit_batches = 100` | `torch.Generator("cpu").manual_seed(42)` por taxa; conjunto completo $N=1{,}706{,}270$ | `DIVERGENT` |
| Tratamento de $M < 512$ no Voter | Descarte silencioso (`return None`) | Explícito e auditado separadamente (`pad` e `skip`) | `DIVERGENT` |
| Normalização de minúsculas no Voter | Sem `.upper()` (`a/c/g/t` viravam token `4`) | Com `.upper().strip()` | `DIVERGENT` |
| Janela, stride e cauda incompleta ($M \ge 512$) | $W=512$, $S=256$, cauda $r=(M-512)\bmod 256$ descartada | Idêntico | `VERIFIED_EXECUTED` |
| Desempate da votação majoritária | `torch.mode` (`min_index`) | `torch.mode` (`min_index`) | `VERIFIED_EXECUTED` |
| Mean-Logit Aggregation | Média aritmética pré-Softmax (`dim=0`), sem padding cross-sequence | Idêntico | `VERIFIED_EXECUTED` |
| Top-5 em sequências longas | Soma de probs Top-5 por janela (`check_top5_consensus`) | `topk(softmax(mean_logits), 5)` | `DIVERGENT` |
| Confiança em sequências longas | Média das probs Top-1 por janela | `max(softmax(mean_logits))` + ECE/NLL (`calibrate_mean_logits`) | `DIVERGENT` |
| Corrupção em sequências longas | Inexistente (`NOT_APPLICABLE`) | Pré-janelamento determinístico (`audit_long.py`, $\epsilon>0$ não executado) | `IMPLEMENTED_NOT_RUN` |

---

## 8. Cruzamento Individual das Notas de Revisão

### Nota 02 — Enquadramento da contribuição no protocolo de avaliação
- **Demanda:** Enquadrar a contribuição metodológica no protocolo real (closed-set, fragment-level split, corrupção controlada $3\epsilon/4$, sem extrapolação indevida).
- **Evidências recuperadas:** `paper/manuscript_review.tex:L40-L46`, `results_reproduction/runs/m02-97c51b52e5344e58/short/01`, `results_reproduction/runs/c03-20261107-03`.
- **Situação atual:** Parcialmente atendida na v2 (o texto já explicita $3\epsilon/4$ e closed-set), mas o resumo ainda contém afirmação causal não sustentada sobre a queda do ConvNeXt em sequências longas (`L44`).
- **Informações faltantes:** Consolidação final do notebook `09_benchmark_cnns_kraken2_blast_overlap.ipynb` para integrar os números C03.
- **Dependência de novos experimentos:** Não exige novo treino; exige apenas rodar o notebook consolidador `09` sobre os 40 artefatos C03 já concluídos.
- **Alteração textual necessária:** Remover causalidade não provada em `L44` e qualificar a avaliação longa como diagnóstica/operacional sob `seen_genome = unknown`.
- **Critério objetivo de conclusão:** Resumo e Seção 2.6 alinhados aos contratos verificados (closed-set, split por fragmentos, $3\epsilon/4$ sobre bases canônicas, 1 realização por $\epsilon$).

### Nota 05 — Baselines sob condições equivalentes de corrupção
- **Demanda:** Garantir que CNNs, Kraken2, BLASTN (e baseline k-mer) sejam avaliados sob condições equivalentes de corrupção e mesmas queries.
- **Evidências recuperadas:** Divergência histórica confirmada em `short/benchmark_cnns_kraken2_blast_overlap.ipynb` (`NOISE_MODE="substitution"`, $1{,}0\,\epsilon$); correção executada em `c03-20261107-03` (`c03_paired_v1`, `resample_including_original_v1`, `273.660` queries, 40 condições completas com SHA-256).
- **Situação atual:** Dados empíricos completos existentes (`VERIFIED_EXECUTED`), porém ainda não consolidados na tabela/figura final do notebook `09` (`IMPLEMENTED_NOT_RUN`).
- **Informações faltantes:** Tabela consolidada final gerada por `notebooks/reproduction/short/09_benchmark_cnns_kraken2_blast_overlap.ipynb`.
- **Dependência de novos experimentos:** Apenas execução de consolidação/relatório (`09`), sem reexecução de BLASTN, Kraken2 ou CNNs.
- **Alteração textual necessária:** Documentar na Seção 2.6 o protocolo pareado C03 (`273.660` queries, `20`/espécie, `resample_including_original_v1`, hashes de integridade) e substituir quaisquer menções ao protocolo histórico divergente.
- **Critério objetivo de conclusão:** Manifesto `COMPLETE` de `short/09` com tabela pareada dos 8 métodos sob `c03-20261107-03` referenciada no manuscrito.

### Nota 15 — Posicionamento da corrupção antes da estratégia de treinamento
- **Demanda:** Garantir coerência expositiva definindo o operador de corrupção de nucleotídeos **antes** de descrever o *noise-aware fine-tuning* ($\epsilon = 0{,}05$).
- **Evidências recuperadas:** `paper/manuscript_review.tex:L109`; dependência lógica verificada em `short/finetune_*_species.ipynb` (células 6 e 9), onde `inject_noise` é definido antes do loop de fine-tuning.
- **Situação atual:** Pendente de reordenação textual na revisão da Seção 2.
- **Informações faltantes:** Nenhuma.
- **Dependência de novos experimentos:** Nenhuma.
- **Alteração textual necessária:** Posicionar a subseção *Controlled Nucleotide Corruption* imediatamente antes da subseção de estratégia de treinamento / *noise-aware fine-tuning*, explicitando a diferença histórica no tratamento de padding durante o fine-tuning.
- **Critério objetivo de conclusão:** Ordem das subseções ajustada no manuscrito sem referências adiantadas a $\epsilon$ ou $3\epsilon/4$.

### Nota 16 — Sequências menores que a janela e desempate da votação
- **Demanda:** Informar explicitamente como foram tratadas sequências com $M < W$ e qual o critério de desempate da votação majoritária (`paper/manuscript_review.tex:L112`).
- **Evidências recuperadas:** `long/cnn-long-voter.ipynb` (células 16–17), `src/viral_cnn/inference/voter.py:42-123`, execução `c02-20261109T012615-2e5a72b2` (`pad` e `skip`).
- **Situação atual:** Totalmente esclarecido por evidência de código e execução (`VERIFIED_EXECUTED`).
- **Informações faltantes:** Nenhuma para a Seção 2.6; opcionalmente reportar a contagem exata de sequências com $M < 512$ no dataset longo a partir do `manifest_01_ncbi_prep.json` remoto.
- **Dependência de novos experimentos:** Nenhuma.
- **Alteração textual necessária:** Especificar que o protocolo histórico descartava sequências com $M < 512$ bp (`skip`), que a auditoria C02 avaliou `skip` e `pad` (padding à direita com vetor nulo) separadamente, que a cauda $r = (M - 512) \bmod 256$ é descartada, e que empates na votação majoritária são resolvidos deterministicamente pelo menor índice numérico de classe (`torch.mode`, `min_index`).
- **Critério objetivo de conclusão:** Ambas as regras (tratamento de $M < W$ + cauda incompleta + desempate `min_index`) redigidas com precisão na subseção *Sliding-Window Aggregation*.

### Nota 33 — Número de realizações independentes de corrupção
- **Demanda:** Informar quantas realizações independentes de corrupção foram avaliadas por nível de $\epsilon$ e, se mais de uma, reportar média $\pm$ desvio-padrão (`paper/manuscript_review.tex:L227`).
- **Evidências recuperadas:** `src/viral_cnn/m02_workflow.py:18` (`noise_realizations_per_rate = 1`), `src/viral_cnn/eval/runner.py:424-460`, `results_reproduction/runs/m02-97c51b52e5344e58/short/01/c04_uncertainty.json`, `results_reproduction/runs/c03-20261107-03`.
- **Situação atual:** Confirmado como **1 realização por nível de $\epsilon$** em todos os experimentos executados (`VERIFIED_EXECUTED`).
- **Informações faltantes:** Variabilidade empírica entre múltiplas realizações de corrupção (caso os revisores exijam estimativa de variância de ruído, além do bootstrap de fragmentos).
- **Dependência de novos experimentos:** Nenhuma para relatar com transparência o protocolo executado (1 realização + bootstrap de fragmentos de 2.000 repetições); exigiria novas inferências apenas se o objetivo for reportar média $\pm$ desvio-padrão sobre $K \ge 3$ sementes de corrupção.
- **Alteração textual necessária:** Declarar explicitamente que cada nível de $\epsilon$ foi avaliado em **uma única realização determinística** (`seed = 42`), que as taxas efetivas empíricas foram auditadas, e que os ICs de 95% via bootstrap (2.000 repetições) refletem apenas incerteza amostral dos fragmentos do conjunto de teste.
- **Critério objetivo de conclusão:** Declaração explícita de `1 realization per epsilon` e escopo do bootstrap inserida nas Seções 2.6 e de Resultados.

### Nota 34 — Fundamentação metodológica da corrupção controlada
- **Demanda:** Fundamentar metodologicamente a corrupção controlada de nucleotídeos e delimitar claramente que ela **não** simula erros completos de sequenciamento real (como ONT/PacBio).
- **Evidências recuperadas:** `short/finetune_*_species.ipynb` (célula 6), `src/viral_cnn/eval/noise.py`, `AGENTS.md`, `paper/manuscript_review.tex:L230`.
- **Situação atual:** Código confirmado como substituição i.i.d. com reposição preservando comprimento (sem indels, sem homopolímeros, sem viés de contexto ou matriz de transição/transversão).
- **Informações faltantes:** Nenhuma.
- **Dependência de novos experimentos:** Nenhuma para a fundamentação e delimitação na Seção 2.6 (simulação realista de ONT com indels seria um experimento adicional separado).
- **Alteração textual necessária:** Apresentar a corrupção como um teste controlado de sensibilidade a substituições pontuais de comprimento fixo (com taxa efetiva esperada $3\epsilon/4$), declarando explicitamente que não modela inserções, deleções, erros dependentes de contexto ou perfis de erro específicos de plataforma (ONT/Illumina).
- **Critério objetivo de conclusão:** Escopo e limitações da perturbação explicitados na subseção *Controlled Nucleotide Corruption*.

### Nota 45 — Diagnóstico do desempenho em sequências longas
- **Demanda:** Investigar e explicar a queda acentuada dos modelos ConvNeXt em sequências longas (3,49%–20,38% vs. 58%–61% em fragmentos) e quantificar a sobreposição com genomas de referência de treino (`paper/manuscript_review.tex:L367`).
- **Evidências recuperadas:** `notebooks/reproduction/long/02_cnn_long_voter_inference.ipynb` e `03_cnn_long_voter_compare.ipynb` (`c02-20261109T012615-2e5a72b2`), `docs/long_sequence_inference_audit.md`.
- **Situação atual:** Mapeamento de classes e equivalência FP32 verificados; desbalanceamento query vs. táxon quantificado (`72,69%` vs. `79,73%`); diagnóstico causal permanece `INCONCLUSIVE` e `seen_genome` permanece `unknown`.
- **Informações faltantes:** (i) Rastreio de accessions NCBI para quantificar `seen_genome`; (ii) experimento controlado isolando causas da queda do ConvNeXt em sequências longas; (iii) remoção das justificativas causais não comprovadas em `paper/manuscript_review.tex:L44` e `table_12_long_voter_comparison.csv`.
- **Dependência de novos experimentos:** Sim, se o manuscrito quiser apresentar explicação causal (e não apenas observação operacional).
- **Alteração textual necessária:** Descrever estritamente o que foi auditado (integridade do mapeamento, equivalência FP32, diferença query-weighted vs. taxon-macro) e declarar abertamente que a causa da degradação do ConvNeXt e a fração de genomas vistos permanecem em aberto/não demonstradas.
- **Critério objetivo de conclusão:** Ausência de atribuições causais sem suporte empírico no manuscrito e registro explícito de `seen_genome = unknown` e `diagnostic_status = INCONCLUSIVE`.

### Nota 47 — Definição da unidade experimental
- **Demanda:** Definir claramente o significado de "sample" nos experimentos com sequências longas (`paper/manuscript_review.tex:L459`).
- **Evidências recuperadas:** `long/cnn-long-voter-compare.ipynb` (célula 14), `notebooks/reproduction/long/03_cnn_long_voter_compare.ipynb` (célula 9: `table_12_n = 435,050`, `query_weighted_accuracy = 0.7269`, `taxon_macro_accuracy = 0.7973`).
- **Situação atual:** Totalmente verificado (`VERIFIED_EXECUTED`): *sample* = subsequência genômica longa completa (1 classificação final por subsequência/estratégia).
- **Informações faltantes:** Nenhuma.
- **Dependência de novos experimentos:** Nenhuma.
- **Alteração textual necessária:** Definir explicitamente na Seção 2.6 que a unidade experimental da avaliação em sequências longas é a **subsequência genômica completa** ($N = 435{,}050$ no conjunto C02), e não janelas individuais de 512 bp, diferenciando acurácia ponderada por subsequência de acurácia macro por espécie.
- **Critério objetivo de conclusão:** Definição explícita de unidade experimental e denominadores na Seção 2.6 e nas legendas da Tabela 12.

### Notas 49, 50 e 51 (escopo restrito a protocolo de corrupção e unidade amostral)
- **Nota 49 (`L487`, Macro-F1):** Afeta a unidade amostral apenas ao reforçar que Macro-F1 deve ser computado sobre a mesma unidade experimental (fragmentos em M02, subsequências em C02) e mesmo denominador; em M02 já está disponível em `m02-97c51b52e5344e58/short/01/benchmark_clean_noise_summary.csv` (`VERIFIED_EXECUTED`).
- **Notas 50 e 51 (`L490`, `L493`):** Notas de coerência/referência da Discussão sem alteração direta dos operadores de corrupção ou da unidade amostral definidos na Seção 2.6 (`NOT_APPLICABLE` à definição técnica da Seção 2.6).

---

## 9. Divergências, Limitações e Informações Não Recuperadas

1. **`DIVERGENT` — Corrupção de padding no fine-tuning histórico:** `short/finetune_*_species.ipynb` (célula 6) corrompia tokens de padding (`index == 4`) em bases canônicas `{A, C, G, T}`, ao contrário de `src/viral_cnn/eval/noise.py` e `c03-20261107-03`, que preservam tokens não canônicos. Os checkpoints treinados historicamente (`finetune_noise_14.pt`, `finetune_noise_7.pt`) foram produzidos sob a regra histórica.
2. **`DIVERGENT` — Modelo de ruído do benchmark histórico de baselines:** `short/benchmark_cnns_kraken2_blast_overlap.ipynb` usava substituição obrigatória ($1{,}0\,\epsilon$) com máscaras aninhadas, divergindo do protocolo $0{,}75\,\epsilon$ do artigo e do C03.
3. **`DIVERGENT` — Acoplamento entre níveis de $\epsilon$ em M02 vs. independência em C03:** Em `runner.py` (M02), reiniciar `torch.Generator("cpu").manual_seed(42)` por taxa cria máscaras aninhadas/acopladas entre níveis de $\epsilon > 0$; em `preparation.py` (C03), a inclusão de `rate` no hash SHA-256 cria máscaras independentes entre níveis de $\epsilon$.
4. **`DIVERGENT` — Tratamento de $M < 512$ e case-sensitivity no Voter:** O código histórico descartava $M < 512$ e tratava letras minúsculas como token `4`; o código modular normaliza maiúsculas e avalia `pad` e `skip` separadamente.
5. **`DIVERGENT` — Definição de confiança e Top-5 em sequências longas:** O notebook histórico `long/cnn-long-voter-compare.ipynb` usava média das probabilidades Top-1 por janela para confiança e soma parcial de probabilidades Top-5 por janela (`check_top5_consensus`) para Top-5; o código modular usa `softmax(mean_logits)` para ambos.
6. **`DIVERGENT` — Atribuição causal não sustentada:** `paper/manuscript_review.tex:L44` e `results_reproduction/long_voter/table_12_long_voter_comparison.csv` afirmam que a queda do ConvNeXt em sequências longas se deve a *length bias* e *logit pulling* / perda de calibração pré-softmax, contrariando o veredito `INCONCLUSIVE` do C02 (`c02-20261109T012615-2e5a72b2`).
7. **`NOT_RECOVERED`:**
   - Estado exato da semente / RNG CUDA utilizado durante a execução histórica de `evaluate_robustness` e durante o fine-tuning histórico nos notebooks `short/finetune_*_species.ipynb`.
   - Composição exata de comprimentos e fração de genomas sobrepostos com o treino (`seen_genome`) para o conjunto histórico de sequências longas.
   - Estatísticas de `p_pad` (fração média de posições de padding) nos lotes do fine-tuning histórico para quantificar exatamente o desvio $0{,}25\,p_{\text{pad}}\,\epsilon$.
8. **`IMPLEMENTED_NOT_RUN`:**
   - Consolidação final do protocolo C03 em `notebooks/reproduction/short/09_benchmark_cnns_kraken2_blast_overlap.ipynb` (embora os 40 manifestos individuais estejam `COMPLETE`).
   - Corrupção com $\epsilon > 0$ em sequências longas via `audit_long.py:shared_noise_conditions` (apenas $\epsilon = 0$ foi executado em `c02-20261109T012615-2e5a72b2`).

---

## 10. Informações Verificadas que Podem Ser Incorporadas Imediatamente ao Manuscrito

- Formulação exata da corrupção por reamostragem com reposição sobre bases canônicas $\{A, C, G, T\}$ ($r_{\text{eff}} = 0{,}75\,\epsilon$), preservação de comprimento, níveis $\epsilon \in \{0, 0{,}02, 0{,}05, 0{,}10, 0{,}15\}$ e confirmação empírica em M02 ($N = 1{,}706{,}270$) e C03 (`83.758.777` bases elegíveis em `273.660` queries).
- Esclarecimento explícito de que a perturbação testa sensibilidade a substituições pontuais independentes e **não** simula erros completos de sequenciamento (indels, dependência de contexto, homopolímeros).
- Declaração de **1 realização determinística de corrupção por nível de $\epsilon$** (`seed = 42`), diferenciando-a do bootstrap estratificado de fragmentos (2.000 repetições, `c04_stratified_fragment_v1`) e da execução única de treinamento.
- Especificação completa do *Sliding-Window Voter*: $W = 512$ bp, $S = 256$ bp (50% de sobreposição), $N_w = \lfloor (M - 512)/256 \rfloor + 1$ para $M \ge 512$, descarte da cauda $r = (M - 512) \bmod 256$, tratamento de $M < 512$ (`skip` histórico; `skip` e `pad` auditados separadamente em C02), ausência de padding cross-sequence no batching, votação majoritária com 1 voto/janela e desempate determinístico por menor índice (`min_index`), e média aritmética não ponderada de logits pré-Softmax.
- Definição inequívoca de unidade experimental em sequências longas: subsequência genômica completa ($N = 435{,}050$ em C02), distinguindo acurácia ponderada por subsequência (`72,69%` ResNet50) de acurácia macro por táxon (`79,73%`).
- Reordenação da Seção 2 para posicionar a definição de corrupção antes da estratégia de *noise-aware fine-tuning* (Nota 15).

---

## 11. Informações Destinadas ao Material Suplementar

- Tabela completa de taxas efetivas empíricas observadas por nível de $\epsilon$ em M02 (`m02-97c51b52e5344e58/short/01`) e C03 (`c03-20261107-03`), incluindo hashes SHA-256 de integridade (`query_content_sha256`, `fasta_sha256`, `class_order_sha256`).
- Nota técnica detalhando a diferença histórica de mascaramento de padding durante o fine-tuning (`(0.75 + 0.25 p_pad) * epsilon`) vs. avaliação modular com preservação estrita de tokens não canônicos.
- Tabela de exemplos teóricos de janelamento para $M \in \{500, 512, 513, 768, 1{,}000, 1{,}024, 10{,}000\}$ bp sob os modos `skip` e `pad`.
- Comparação detalhada entre as definições de confiança (média das máximas probabilidades por janela no histórico vs. $\max \mathrm{softmax}(\bar{z})$ e calibração formal ECE/NLL no C02).
- Detalhamento do protocolo pareado C03 (`historical_padding_to_N_v1`, 20 queries/espécie, `273.660` queries totais, semente `sha256(f"{seed}:{rate:.2f}:{qid}")`).

---

## 12. Análises ou Experimentos Adicionais Eventualmente Necessários

1. **Prioridade alta (sem re-inferência):** Executar `notebooks/reproduction/short/09_benchmark_cnns_kraken2_blast_overlap.ipynb` sobre os 40 manifestos já concluídos de `c03-20261107-03` para fechar definitivamente a Nota 05 com tabela e figuras reprodutíveis.
2. **Condicional à demanda editorial (Nota 33):** Caso os revisores exijam dispersão entre realizações de ruído (e não apenas bootstrap de fragmentos), executar $K \ge 3$ sementes independentes de corrupção em `evaluate_dataloader` (e/ou C03) e reportar média $\pm$ desvio-padrão.
3. **Condicional à demanda editorial (Nota 45):**
   - Cruzar os accessions/sequências do conjunto longo com as referências de treino do Kraken2/NCBI para substituir `seen_genome = unknown` por uma quantificação objetiva de sobreposição.
   - Conduzir ablação controlada caso se deseje testar causalmente o papel de distribuição de comprimentos, bases IUPAC ou calibração pré-softmax na queda do ConvNeXt em sequências longas.
4. **Opcional (extensão):** Executar `audit_long.py:shared_noise_conditions` para $\epsilon > 0$ se houver interesse em reportar robustez à corrupção também em sequências longas (atualmente não reivindicada nos resultados originais).

---

## Tabela Consolidada de Auditoria

| Item metodológico | Implementação histórica | Implementação atual (`src/viral_cnn/`) | Evidência | Estado | Ação necessária |
|---|---|---|---|---|---|
| Operador de corrupção em avaliação curta | Bernoulli($\epsilon$) + Uniform(A,C,G,T) em GPU, **sem** máscara de padding (`finetune_*.ipynb` c6) | Bernoulli($\epsilon$) + Uniform(A,C,G,T) com `valid_mask` (`noise.py:9-56`) | `m02-97c51b52e5344e58/short/01/benchmark_clean_noise_summary.csv` | `DIVERGENT` / `VERIFIED_EXECUTED` (modular) | Documentar preservação de padding na avaliação e nota de divergência no fine-tuning histórico |
| Taxa efetiva $0{,}75\,\epsilon$ | Exata apenas em `ACGT`; globalmente $(0{,}75 + 0{,}25 p_{\text{pad}})\epsilon$ | Exata em `ACGT` (empírico: `0.0150`–`0.1125`) | `m02-97c51b52e5344e58` e `c03-20261107-03` | `VERIFIED_EXECUTED` | Incorporar taxas empíricas ao suplementar e explicitar domínio `ACGT` no texto |
| Realizações independentes de corrupção (Nota 33) | 1 por $\epsilon$, RNG CUDA sem reset, `limit_batches=100` | 1 por $\epsilon$, `seed=42` determinístico, conjunto completo | `m02_workflow.py:18`, `runner.py:424-460`, `c04_uncertainty.json` | `VERIFIED_EXECUTED` (1 realização) / `NOT_RECOVERED` (RNG histórico) | Declarar 1 realização por $\epsilon$ e escopo do bootstrap (fragmentos) |
| Protocolo pareado de baselines (Notas 02, 05) | `NOISE_MODE="substitution"` ($1{,}0\,\epsilon$), máscaras aninhadas (`benchmark_*_overlap.ipynb`) | `c03_paired_v1`, `resample_including_original_v1` ($0{,}75\,\epsilon$), 273.660 queries | `c03-20261107-03` (40 condições `COMPLETE`) | `DIVERGENT` (histórico) / `IMPLEMENTED_NOT_RUN` (nb `09`) | Rodar notebook `09` para consolidar os 40 artefatos C03 |
| Extração de janelas $M \ge 512$ | $W=512$, $S=256$, cauda $r$ descartada (`cnn-long-voter.ipynb` c16) | Idêntico (`voter.py:42-77`) | `c02-20261109T012615-2e5a72b2` | `VERIFIED_EXECUTED` | Incorporar fórmula $N_w$ e regra de descarte da cauda |
| Tratamento de $M < 512$ e minúsculas (Nota 16) | Descarte silencioso (`skip`), sem `.upper()` | `pad` e `skip` explícitos, com `.upper().strip()` | `voter.py:55-69`, `c02-20261109T012615-2e5a72b2` | `DIVERGENT` / `VERIFIED_EXECUTED` (C02) | Explicitar regra histórica (`skip`) e auditoria dual (`pad`/`skip`) na Seção 2.6 |
| Corrupção em sequências longas | Inexistente | Pré-janelamento determinístico (`audit_long.py:375-395`) | `notebooks/reproduction/long/02` ($\epsilon=0$ apenas) | `NOT_APPLICABLE` (histórico) / `IMPLEMENTED_NOT_RUN` ($\epsilon>0$) | Declarar que avaliação longa reportada foi em $\epsilon=0$ |
| Votação majoritária e desempate (Nota 16) | 1 voto/janela (`argmax`), `torch.mode` (`min_index`) | Idêntico (`voter.py:105-108`) | `c02-20261109T012615-2e5a72b2` | `VERIFIED_EXECUTED` | Explicitar desempate `min_index` e dependência de ordenação de índices |
| Mean-Logit Aggregation | Média aritmética pré-Softmax (`dim=0`), sem padding cross-sequence | Idêntico (`voter.py:100-103`) | `c02-20261109T012615-2e5a72b2` | `VERIFIED_EXECUTED` | Incorporar formulação matemática exata |
| Definição de confiança em sequências longas | Média das probs Top-1 por janela (`cnn-long-voter-compare.ipynb` c14) | $\max \mathrm{softmax}(\bar{z})$ + ECE/NLL (`audit_long.py`) | Código e saídas salvas | `DIVERGENT` | Explicitar definição operacional e não chamar confiança Top-1 de calibração |
| Unidade experimental em sequências longas (Nota 47) | Subsequência longa completa | Subsequência longa completa ($N=435{,}050$) | `notebooks/reproduction/long/03` c9 (`c02-20261109T012615-2e5a72b2`) | `VERIFIED_EXECUTED` | Definir *sample* = subsequência completa; reportar micro e macro |
| Diagnóstico ConvNeXt longo e `seen_genome` (Nota 45) | Queda observada sem diagnóstico causal | Cabeças e FP32 validados; `status=INCONCLUSIVE`, `seen_genome=unknown` | `c02-20261109T012615-2e5a72b2`, `docs/long_sequence_inference_audit.md` | `VERIFIED_EXECUTED` (auditoria) / `NOT_RECOVERED` (`seen_genome`) | Remover afirmação causal de `manuscript_review.tex:L44` e qualificar como observacional |

---

## Proposta de Redação em Inglês Acadêmico (Seção 2.6)

> **Nota editorial:** O rascunho abaixo utiliza exclusivamente fatos verificados nesta auditoria. Lacunas ou itens dependentes de decisão/execução adicional estão marcados explicitamente entre colchetes (`[GAP: ...]`).

### 2.6.1 Controlled Nucleotide Corruption

To evaluate sensitivity to point-level sequence perturbations under fixed fragment length, we applied a controlled nucleotide resampling operator prior to one-hot encoding. Let $x = (x_1, \dots, x_L)$ denote a nucleotide sequence of length $L = 512$ bp over the extended alphabet $\Sigma_{\text{ext}} = \Sigma \cup \{\perp\}$, where $\Sigma = \{\text{A}, \text{C}, \text{G}, \text{T}\}$ and $\perp$ represents padding or ambiguous IUPAC characters. For a nominal corruption parameter $\epsilon \in \{0.00, 0.02, 0.05, 0.10, 0.15\}$, independent indicators $M_j \sim \mathrm{Bernoulli}(\epsilon)$ and uniform substitutes $U_j \sim \mathrm{Uniform}(\Sigma)$ are drawn for each position $j \in \{1, \dots, L\}$. In the modular evaluation pipeline and the paired baseline protocol (`c03_paired_v1`), corruption is restricted to canonical positions ($x_j \in \Sigma$), preserving padding and non-canonical tokens unchanged:

$$\tilde{x}_j = \begin{cases} U_j, & \text{if } M_j = 1 \text{ and } x_j \in \Sigma, \\ x_j, & \text{otherwise.} \end{cases}$$

Because the uniform draw $U_j$ includes the original nucleotide with probability $1/4$, the expected effective base-change rate over canonical positions is $r_{\text{eff}} = \frac{3}{4}\epsilon$ (i.e., $0\%$, $1.50\%$, $3.75\%$, $7.50\%$, and $11.25\%$ for $\epsilon \in \{0.00, 0.02, 0.05, 0.10, 0.15\}$, respectively). Empirical substitution counts verified across canonical positions closely matched these theoretical rates in both the full species test evaluation ($N = 1{,}706{,}270$) and the paired baseline benchmark ($273{,}660$ queries; $83{,}758{,}777$ eligible canonical bases; Supplementary Table S[X]). We note that in the original noise-aware fine-tuning runs ($\epsilon = 0.05$ applied to both training and validation batches), the corruption mask did not exclude padding tokens, overwriting selected padding positions with canonical bases at rate $\epsilon$ (overall expected change rate $(0.75 + 0.25\,p_{\text{pad}})\,\epsilon$ for a padding fraction $p_{\text{pad}}$).

Each corruption level was evaluated using a single deterministic realization (`seed = 42`) shared across all compared models within the respective evaluation suite (`noise_realizations_per_rate = 1`). In the paired baseline suite (`c03_paired_v1`), corrupted sequences were materialized once per `(rate, query_id)` using independent SHA-256-derived seeds and verified by content hashes so that all CNN variants, Kraken 2, BLASTN, and the $k$-mer baseline received identical nucleotide inputs `[GAP: insert final consolidated C03 table reference after executing notebook short/09]`. Confidence intervals reported for short-fragment metrics are 95% stratified fragment bootstrap intervals (2,000 resamples, `seed = 42`) and therefore reflect test-set fragment sampling uncertainty for a single corruption realization and a single training run, rather than variance across independent noise realizations or training seeds `[GAP: add multi-seed corruption dispersion only if additional realizations are executed]`. Finally, because this operator performs length-preserving i.i.d. point resampling, it serves strictly as a controlled substitution-sensitivity test and does not simulate insertions, deletions, homopolymer artifacts, or context-dependent sequencing error profiles such as those of Oxford Nanopore platforms.

### 2.6.2 Sliding-Window Aggregation

To classify genomic sequences exceeding the 512 bp model input length, we applied a sliding-window inference procedure (*Voter*) with window length $W = 512$ bp and stride $S = 256$ bp (50% overlap). For any input sequence of length $M \ge 512$ bp, windows are extracted in ascending 0-based order $[s_k, s_k + 512)$ with $s_k = 256k$ for $k = 0, 1, \dots, N_w - 1$, yielding

$$N_w(M) = \left\lfloor \frac{M - 512}{256} \right\rfloor + 1$$

complete windows. Any trailing remainder of $r(M) = (M - 512) \bmod 256$ nucleotides that does not form a full 512 bp window is discarded without right-padding or shifting the final window. In the original implementation, sequences shorter than 512 bp ($M < W$) were omitted (`skip`) and lowercase letters were mapped to the non-canonical null token; in the audited modular pipeline (`c02_audit_v1`), sequences are uppercased prior to encoding and both `skip` and right-padded (`pad`, appending $512 - M$ null tokens to form a single window) policies are evaluated separately. Each long sequence is processed independently—mini-batching only its own $N_w$ windows on GPU—so cross-sequence padding does not affect window counts or aggregation. All reported long-sequence experiments were conducted on uncorrupted sequences ($\epsilon = 0$) `[GAP: long-sequence corruption at epsilon > 0 is implemented pre-windowing in audit_long.py but has not yet been executed]`.

Given raw pre-softmax logit vectors $z^{(w)} \in \mathbb{R}^{C}$ ($C = 13{,}683$ species classes) for $w = 1, \dots, N_w$, each long subsequence receives a single final prediction under two consensus rules:

1. **Mean-logit aggregation (pre-softmax average pooling):** Window logits are combined by unweighted arithmetic mean across all $N_w$ windows,
   $$\bar{z} = \frac{1}{N_w} \sum_{w=1}^{N_w} z^{(w)}, \qquad \bar{p} = \mathrm{softmax}(\bar{z}),$$
   producing Top-1 prediction $\hat{y}_{\text{mean}} = \arg\max_c \bar{z}_c$ and Top-5 predictions from $\bar{p}$.
2. **Hard majority voting:** Each window casts one vote $\hat{y}^{(w)} = \arg\max_c z_c^{(w)}$, and the sequence prediction is the mode of window votes,
   $$\hat{y}_{\text{vote}} = \min \left( \arg\max_{c \in \{0, \dots, C-1\}} \sum_{w=1}^{N_w} \mathbb{I}\!\left(\hat{y}^{(w)} = c\right) \right),$$
   where ties are broken deterministically by selecting the smallest numeric class index (`torch.mode`, `min_index`), making tied outcomes dependent on the canonical class-index ordering.

In all long-sequence evaluations, the experimental unit (*sample*) is the complete genomic subsequence ($N = 435{,}050$ subsequences in the C02 audit), rather than individual 512 bp windows. Because species support is unbalanced across long subsequences, we distinguish subsequence-weighted (micro) accuracy from taxon-macro accuracy `[GAP: report exact overlap fraction once NCBI accession matching resolves seen_genome = unknown]`. Operational confidence scores are distinguished from formal probabilistic calibration: whereas the historical long-sequence comparison summarized mean per-window maximum softmax probability ($\frac{1}{N_w}\sum_w \max_c p_c^{(w)}$), formal calibration (ECE and NLL) in the modular audit is computed directly from $\bar{p} = \mathrm{softmax}(\bar{z})$.
