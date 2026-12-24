# Auditoria de Resultados — Seção 3.7: Learned Sequence Patterns

**Projeto:** `cnn_metagenome`  
**Escopo:** Auditoria estritamente *read-only* dos resultados finais de interpretabilidade da primeira camada convolucional, perturbação pareada com controles composicionais, composição exploratória de tripletos (RSCU) e coocorrência com teste de permutação.  
**Data da auditoria:** 2026-12-23  
**Restrições respeitadas:** Nenhuma modificação em código-fonte, checkpoints, datasets, configurações de publicação (`configs/publication_c06.yaml`) ou arquivos LaTeX em `paper/`. Nenhum resultado de smoke test foi tratado como evidência científica.

---

## 1. Resumo executivo

A evidência experimental final para a Seção 3.7 divide-se em dois blocos principais com níveis distintos de maturidade e rigor:

1. **Extração de padrões da primeira camada e perturbação pareada controlada por composição (`c08-motifs-large-v1`, `VERIFIED_EXECUTED`):**  
   Execução completa não sintética sobre **200.000 fragmentos de teste não corrompidos** (512 bp, amostragem estratificada cobrindo todas as **13.683 espécies** virais), avaliando todos os **304 pares modelo–padrão únicos** extraídos dos 320 filtros da camada `conv1` (64 filtros × 5 modelos de espécie), sob **8 estratégias de controle** (C0–C4, exatas e relaxadas), 5 repetições Monte Carlo e semente `42` (48.818.861 inferências em GPU, `amp_fp16`, 27.920 s).
   - **Achado central:** A maior parte do efeito aparente de perturbação sob controle aleatório uniforme (`uniform_random`: efeito específico médio $+0{,}0177$, 165/304 padrões significativos em BH-FDR $< 0{,}05$) decorre de **confundimento composicional**. Na população comum de fragmentos elegíveis (`paired_control_comparison.csv`), controlar apenas complexidade reduz o efeito médio em **36,7%** (`+0,0170` → `+0,0108`); controlar composição mononucleotídica reduz em **69,0%** (`+0,0125` → `+0,0039`); controlar conteúdo GC exato reduz em **75,3%** (`+0,0168` → `+0,0041`, com 66/165 padrões perdendo significância); e o controle conjunto exato de GC e complexidade (`joint_gc_complexity_exact`) atenua o efeito em **84,7%** (`+0,0140` → `+0,0021`, atenuação significativa em 134/304 pares).
   - **Efeito residual pequeno, porém detectável:** Com poder estatístico elevado (~3.072 fragmentos avaliados por padrão), **93/304 padrões (30,6%)** mantêm significância positiva sob `joint_gc_complexity_exact` (BH-FDR $< 0{,}05$), mas com magnitude residual reduzida (média $+0{,}0021$ global; $+0{,}0050$ no `ResNet50`, $+0{,}0021$ no `ResNet50_F`, $+0{,}0011$ a $+0{,}0012$ nos modelos `ConvNeXt`). O piloto pareado (`c08-motifs-pilot-v1`, $N = 2{,}048$) obteve o mesmo efeito médio sob `uniform_random` ($+0{,}0179$ vs. $+0{,}0177$), confirmando que a ampliação amostral aumentou o poder para detectar efeitos residuais pequenos sem alterar a conclusão de predominância composicional.

2. **Composição exploratória de tripletos (RSCU) e coocorrência com teste de permutação (`08_triplet_composition_and_cooccurrence.ipynb`, `VERIFIED_EXECUTED` remotamente, saídas salvas no notebook):**  
   - O cálculo de tripletos sobre 1.000 fragmentos sem ORFs verificadas é explicitamente rotulado como `ExploratoryTripletComposition` (`frame0`, `forward_3frames`, `six_frames`). Nenhuma correlação RSCU por modelo foi executada no protocolo atual (`NOT_RECOVERED` / `HISTORICAL`).
   - Os tripletos `ATG`, `TAA`, `TAG` e `TGA` apresentam **depleção** em relação ao modelo nulo multinomial (*fold enrichment* de `0,29`, `0,21`, `0,87` e `0,29`).
   - Na análise de coocorrência (`resnet50_species`, 15 motivos, 37 arestas válidas, 1.000 permutações de nós), a correlação simétrica foi fraca e **estatisticamente não significativa**: $r_{\text{canonical}} = r_{\text{reversed}} = 0{,}13481$ ($\Delta r = 0{,}0$), $\text{ICC}_{\text{symmetric}} = 0{,}133853$, $r_{\text{bidirectional}} = 0{,}120375$, **$p_{\text{permutation\_null}} = 0{,}46953$**. Além disso, a identidade das matrizes de Jaccard entre variantes nos motivos compartilhados (`max_abs_difference = 0.0`) é um artefato determinístico de entrada compartilhada.

3. **Divergências críticas no manuscrito atual:**  
   As Tabelas 8, 9, 10 e 11 presentes em `paper/manuscript_review.tex` contêm valores históricos ou *placeholders* incompatíveis com `c08-motifs-large-v1` e `nb08`, e as entradas `T8`–`T11` e `F3`–`F5` em `configs/publication_c06.yaml` permanecem vazias (`''`).

---

## 2. Inventário das fontes

| Fonte | Caminho | Tipo | Status de evidência | Papel na auditoria |
|---|---|---|---|---|
| Execução principal C08 (200k) | `results_reproduction/runs/c08-motifs-large-v1/07b_composition_controlled_motifs/` | Artefatos CSV/JSON/Parquet | `VERIFIED_EXECUTED` | Fonte canônica para extração, perturbação e controles composicionais |
| Execução piloto C08 (2k) | `results_reproduction/runs/c08-motifs-pilot-v1/07b_composition_controlled_motifs/` | Artefatos CSV/JSON/Parquet | `VERIFIED_EXECUTED` | Validação de escala amostral ($N=2{,}048$ vs. $N=200{,}000$) |
| Notebook 07b | `notebooks/reproduction/short/07b_composition_controlled_motifs.ipynb` | Notebook de reprodução | `VERIFIED_EXECUTED` | Ponto de disparo da extensão C08 |
| Notebook 07 (inicial) | `notebooks/reproduction/short/07_first_layer_motifs_and_perturbation.ipynb` | Saídas salvas no notebook | `HISTORICAL` | Execução inicial remota (2.048 frags, top 10 motivos/modelo), substituída por `c08-motifs-large-v1` |
| Notebook 08 | `notebooks/reproduction/short/08_triplet_composition_and_cooccurrence.ipynb` | Saídas salvas no notebook | `VERIFIED_EXECUTED` | Única execução não sintética para tripletos (Tabelas 9–10) e coocorrência/permutação (Tabela 11); CSVs remotos ainda não sincronizados |
| Módulo de motivos | `src/viral_cnn/interpretability/motifs.py` | Código-fonte | `VERIFIED_CODE` | Definição de extração, perturbação, controles C0–C4 e validação estatística |
| Auditoria metodológica 2.10 | `docs/section_2_10_methodological_audit.md` | Documentação | `VERIFIED_CODE` | Referência de contrato metodológico e notas 27–29, 39, 41, 42, 44 |
| Config de publicação | `configs/publication_c06.yaml` | Configuração | `NOT_RECOVERED` (vazio) | `T8`–`T11` e `F3`–`F5` apontam para `''` |
| Manuscrito de revisão | `paper/manuscript_review.tex` (L358–445) | LaTeX | `DIVERGENT` | Tabelas 8–11 com valores *placeholder*/históricos e notas v2 |
| Artefato local legado | `results_reproduction/motifs/motif_summary.parquet` | Parquet local | `HISTORICAL` (smoke) | Smoke test (2 motivos/modelo) — **excluído** como evidência |

---

## 3. Identificação das execuções finais

| Experimento | Run ID | Timestamp (UTC) | Git Commit | Smoke Test | Status | População |
|---|---|---|---|---|---|---|
| C08 Perturbação controlada (principal) | `c08-motifs-large-v1` | `2026-12-21T05:06:51Z` | `73c348933943a3be6916de2d3fb0fa458611bc2b` | `False` | `complete` | 200.000 fragmentos (13.683 espécies), 304 pares |
| C08 Perturbação controlada (piloto) | `c08-motifs-pilot-v1` | `2026-12-20T20:13:23Z` | `ad5597ae9ccc10ddb415ec7f06010ed7b901f66f` | `False` | `complete` | 2.048 fragmentos (2.048 espécies), 304 pares |
| NB07 Perturbação inicial (substituída) | `nb07_remote_saved_outputs` | Não registrado nas saídas | Não registrado nas saídas | `False` | Completa no notebook | 2.048 fragmentos, 50 pares (10/modelo) |
| NB08 Tripletos e coocorrência | `nb08_remote_saved_outputs` | Não registrado nas saídas | Não registrado nas saídas | `False` | Completa no notebook | 1.000 fragmentos (tripletos); 15 motivos, 37 arestas (`resnet50_species`) |

---

## 4. Configurações e checkpoints

Todos os cinco modelos de espécie avaliados em `c08-motifs-large-v1` e `c08-motifs-pilot-v1` utilizam exatamente os **mesmos checkpoints e hashes SHA-256** auditados nas Seções 3.1, 3.2, 3.4, 3.5 e 3.6 (`VERIFIED_EXECUTED`):

| Nome no artigo | Model ID | Checkpoint | SHA-256 | Precisão (large / pilot) | Compatível com 3.1–3.6 |
|---|---|---|---|---|---|
| `ResNet50` | `resnet_clean_species` | `best_resnet_classifier__fast_phase4.pt` | `8512a2b69db358414418d1c221d2cb8233cb9523103973ce87cbe6bf52fae27a` | `amp_fp16` / `fp32` | Sim |
| `ResNet50_F` | `resnet_noise_species` | `finetune_noise_14.pt` | `5f716c6272d1babc5652c2b1fe880ecad5fccd9b5b8d07fa5e8b761347d043c8` | `amp_fp16` / `fp32` | Sim |
| `ConvNeXt_Z` | `convnext_zero_species` | `best_convnext_phase3_restarts_v2.pt` | `6a50a4edc18006c2691e371692488b61a3034747ba7ebfe199526c5ae57b5b03` | `amp_fp16` / `fp32` | Sim |
| `ConvNeXt_T` | `convnext_transfer_species` | `best_convnext_classifier_fast_phase4_2_restarts.pt` | `a2e20bd0da3f87fd4e05aff0dd12ecf2fe8b0e0e049b88315c38895f9f4f224c` | `amp_fp16` / `fp32` | Sim |
| `ConvNeXt_F` | `convnext_noise_species` | `finetune_noise_7.pt` | `6d31351a29d8285ced8ae5c2f97e9b1f639a2355a5e208910e1237187f7a0302` | `amp_fp16` / `fp32` | Sim |

*Observação:* No `nb07` e `nb08`, o modelo `resnet_clean_species` aparece sob o alias `resnet50_species`, apontando para o mesmo arquivo `best_resnet_classifier__fast_phase4.pt`.

---

## 5. Populações experimentais

- **Dataset de origem:** Partição de teste histórica do conjunto de espécies (`processed_kraken_species_splited_parquet/test`, 256 partições Parquet, 1.706.270 fragmentos de 512 bp, 13.683 espécies, sem corrupção de nucleotídeos).
- **`c08-motifs-large-v1`:** Amostragem estratificada reproduzível (`seed = 42`) de **200.000 fragmentos**, garantindo cobertura de **100% das 13.683 espécies** (`n_species_represented = 13683`). Entre 118.459 (`ConvNeXt_Z`) e 129.572 (`ResNet50_F`) fragmentos contiveram ao menos um dos padrões únicos do modelo correspondente (`n_active_fragments`), gerando 209.073 a 241.321 pares ativos fragmento–padrão por modelo.
- **`c08-motifs-pilot-v1`:** Amostragem estratificada (`seed = 42`) de **2.048 fragmentos** cobrindo **2.048 espécies distintas** (1 fragmento/espécie).
- **`nb08` (tripletos):** Amostra sequencial de **1.000 fragmentos** de `test/part.0.parquet` (sem ORFs verificadas).

---

## 6. Extração de padrões

Todos os cinco modelos compartilham um *stem* convolucional inicial de 64 filtros com 4 canais (`A/C/G/T`) e comprimento de kernel 7 (`conv1` com tensor `(64, 4, 7)`). Cada filtro gera um consenso de 7 bases por *argmax* do peso assinado (`use_abs=False`), sem exclusão prévia de homopolímeros ou regiões de baixa complexidade. Consensos duplicados no mesmo modelo são deduplicados antes da perturbação.

| Modelo | Filtros | Padrões únicos | Duplicados | GC médio (± DP) | Homopolímero máx. médio | Padrões com run ≥ 4 | Padrões com run = 7 | Entropia de Shannon média (bits) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ResNet50` | 64 | 64 | 0 | 0,569 (±0,297) | 2,67 | 14 | 2 | 1,366 |
| `ResNet50_F` | 64 | 62 | 2 | 0,551 (±0,307) | 2,65 | 15 | 2 | 1,339 |
| `ConvNeXt_Z` | 64 | 54 | 10 | 0,503 (±0,277) | 2,48 | 10 | 3 | 1,467 |
| `ConvNeXt_T` | 64 | 61 | 3 | 0,578 (±0,274) | 2,38 | 13 | 2 | 1,551 |
| `ConvNeXt_F` | 64 | 63 | 1 | 0,578 (±0,282) | 2,48 | 15 | 2 | 1,512 |
| **Total** | **320** | **304** | **16** | — | — | **67** | **11** | — |

- Entre os 304 pares modelo–padrão, existem **230 sequências 7-mer distintas**: 168 ocorrem em apenas 1 modelo, 56 em 2 modelos, 3 em 3 modelos e apenas **3 padrões** ocorrem em todos os 5 modelos.
- Existem **11 homopolímeros puros** (comprimento de corrida igual a 7, ex. `CCCCCCC`, `GGGGGGG`), para os quais a permutação exata de composição mononucleotídica (`mononucleotide_exact`) é matematicamente indistinguível do próprio motivo (razão pela qual `mononucleotide_exact` avalia 293 pares em vez de 304).
- **Interpretação:** Esses consensos são descritores derivados dos pesos de `conv1`, **não** motivos biológicos funcionalmente validados. Inventário completo em [section_3_7_pattern_inventory.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_7_pattern_inventory.csv).

---

## 7. Identificação de ocorrências

Em `c08-motifs-large-v1`, a varredura de correspondência exata na fita direta (`occurrence_scan_sec = 2679.4 s`) encontrou em média **3.738,7 fragmentos contendo o padrão** por par modelo–motivo (média de 3.633,8 a 3.892,3 fragmentos avaliados em `uniform_random` conforme o modelo). Na primeira execução do protocolo (200k), todos os 304 pares ultrapassaram amplamente o limiar mínimo de suporte ($n \ge 5$, e mesmo $n \ge 100$ na análise de sensibilidade).

---

## 8. Resultados de perturbação

Para cada ocorrência elegível, substituições obrigatórias ($\delta \in \{1,2,3\}^7$, 5 repetições Monte Carlo) foram aplicadas ao padrão e a uma janela de controle não sobreposta na **mesma sequência**, medindo-se o efeito específico sobre a probabilidade *softmax* da espécie verdadeira:
$$\Delta p_{\text{specific}} = \overline{\Delta p_{\text{motif}}} - \overline{\Delta p_{\text{ctrl}}}$$

A tabela abaixo resume os cinco modelos sob as estratégias exatas em `c08-motifs-large-v1` (tabela completa das 8 estratégias em [section_3_7_perturbation_by_model.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_7_perturbation_by_model.csv) e resultados por padrão em [section_3_7_perturbation_by_pattern.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_7_perturbation_by_pattern.csv)):

| Modelo | Estratégia de controle | Padrões avaliados | Positivos | Signif. (FDR $< 0{,}05$) | GC-confounded | Média $n$ avaliado | Efeito específico médio | Mediana | Máximo |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ResNet50` | `uniform_random` | 64 | 42 | 42 (65,6%) | 0 | 3.666,1 | +0,054415 | +0,040633 | +0,211683 |
| `ResNet50` | `complexity_exact` | 64 | 36 | 35 (54,7%) | 0 | 3.544,1 | +0,033991 | +0,028002 | +0,187086 |
| `ResNet50` | `gc_exact` | 64 | 43 | 26 (40,6%) | 24 | 3.542,0 | +0,009938 | +0,005382 | +0,059826 |
| `ResNet50` | `mononucleotide_exact` | 62 | 37 | 17 (27,4%) | 0 | 2.872,3 | +0,006835 | +0,003213 | +0,055749 |
| `ResNet50` | `joint_gc_complexity_exact` | 64 | 42 | 16 (25,0%) | 0 | 3.125,9 | +0,005031 | +0,002901 | +0,039282 |
| `ResNet50_F` | `uniform_random` | 62 | 41 | 40 (64,5%) | 0 | 3.892,3 | +0,014974 | +0,011962 | +0,114139 |
| `ResNet50_F` | `complexity_exact` | 62 | 37 | 36 (58,1%) | 0 | 3.735,3 | +0,008827 | +0,008208 | +0,040203 |
| `ResNet50_F` | `gc_exact` | 62 | 46 | 40 (64,5%) | 9 | 3.732,2 | +0,003966 | +0,002485 | +0,031134 |
| `ResNet50_F` | `mononucleotide_exact` | 60 | 43 | 32 (53,3%) | 0 | 2.998,6 | +0,002643 | +0,002376 | +0,014249 |
| `ResNet50_F` | `joint_gc_complexity_exact` | 62 | 45 | 22 (35,5%) | 0 | 3.172,0 | +0,002076 | +0,001355 | +0,018373 |
| `ConvNeXt_Z` | `uniform_random` | 54 | 31 | 26 (48,1%) | 0 | 3.871,7 | +0,006831 | +0,003241 | +0,075249 |
| `ConvNeXt_Z` | `complexity_exact` | 54 | 31 | 23 (42,6%) | 0 | 3.524,9 | +0,003092 | +0,001007 | +0,038784 |
| `ConvNeXt_Z` | `gc_exact` | 54 | 33 | 20 (37,0%) | 16 | 3.748,2 | +0,001461 | +0,000908 | +0,016755 |
| `ConvNeXt_Z` | `mononucleotide_exact` | 51 | 30 | 16 (31,4%) | 0 | 3.192,2 | +0,001568 | +0,001439 | +0,019505 |
| `ConvNeXt_Z` | `joint_gc_complexity_exact` | 54 | 29 | 18 (33,3%) | 0 | 3.118,5 | +0,001136 | +0,000468 | +0,014210 |
| `ConvNeXt_T` | `uniform_random` | 61 | 39 | 29 (47,5%) | 0 | 3.633,8 | +0,005790 | +0,002450 | +0,048149 |
| `ConvNeXt_T` | `complexity_exact` | 61 | 41 | 31 (50,8%) | 0 | 3.455,5 | +0,003014 | +0,003239 | +0,018108 |
| `ConvNeXt_T` | `gc_exact` | 61 | 34 | 22 (36,1%) | 10 | 3.517,9 | +0,001978 | +0,000699 | +0,029168 |
| `ConvNeXt_T` | `mononucleotide_exact` | 59 | 44 | 35 (59,3%) | 0 | 3.149,1 | +0,004039 | +0,004051 | +0,011892 |
| `ConvNeXt_T` | `joint_gc_complexity_exact` | 61 | 35 | 19 (31,1%) | 0 | 2.948,1 | +0,001196 | +0,000661 | +0,010812 |
| `ConvNeXt_F` | `uniform_random` | 63 | 43 | 28 (44,4%) | 0 | 3.648,8 | +0,006590 | +0,003473 | +0,048818 |
| `ConvNeXt_F` | `complexity_exact` | 63 | 48 | 24 (38,1%) | 0 | 3.484,2 | +0,003308 | +0,002759 | +0,015608 |
| `ConvNeXt_F` | `gc_exact` | 63 | 36 | 27 (42,9%) | 7 | 3.517,7 | +0,002854 | +0,000708 | +0,027727 |
| `ConvNeXt_F` | `mononucleotide_exact` | 61 | 45 | 36 (59,0%) | 0 | 3.156,8 | +0,003858 | +0,003176 | +0,014467 |
| `ConvNeXt_F` | `joint_gc_complexity_exact` | 63 | 34 | 18 (28,6%) | 0 | 3.000,0 | +0,001070 | +0,000399 | +0,010689 |

**Diferenças sistemáticas entre arquiteturas e regimes de treino:**
- `ResNet50` (limpo) exibe sensibilidade bruta quase uma ordem de grandeza maior que `ConvNeXt_*` sob `uniform_random` (`+0,0544` vs. `+0,0058`–`+0,0068`).
- O *noise-aware fine-tuning* (`ResNet50_F`) reduz em **72,5%** o efeito específico médio bruto do `ResNet50` (`+0,0544` → `+0,0150`) e reduz o número de padrões confundidos por GC de 24 para 9, sugerindo menor dependência de perturbações pontuais de 7-mers locais.
- Mesmo nos 10 padrões de maior efeito sob `joint_gc_complexity_exact` (liderados por `TTGCGCG` com `+0,0393`, IC95% `[+0,0256, +0,0526]`, e `TCTCCCC` com `+0,0388`, ambos em `ResNet50`), as magnitudes permanecem modestas (≤ 4 pontos percentuais de probabilidade).

---

## 9. Controles pareados e elegibilidade

A disponibilidade de janelas de controle elegíveis na mesma sequência foi elevada em todas as estratégias (`control_matching_summary.csv`, detalhado em [section_3_7_matched_controls.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_7_matched_controls.csv)):

| Estratégia de controle | Média de frags. com padrão | Média de frags. elegíveis | Taxa média de elegibilidade | Taxa média de match exato | Total indisponível |
|---|---:|---:|---:|---:|---:|
| `uniform_random` | 3.738,7 | 3.738,7 | 100,0% | 100,0% | 0 |
| `gc_relaxed` | 3.738,7 | 3.732,8 | 99,8% | 96,3% | 1.799 |
| `complexity_relaxed` | 3.738,7 | 3.675,8 | 97,5% | 93,9% | 19.102 |
| `gc_exact` | 3.738,7 | 3.607,5 | 96,3% | 96,3% | 39.865 |
| `joint_gc_complexity_relaxed` | 3.738,7 | 3.635,2 | 96,0% | 82,2% | 31.450 |
| `complexity_exact` | 3.738,7 | 3.549,5 | 93,9% | 93,9% | 57.511 |
| `joint_gc_complexity_exact` | 3.738,7 | 3.072,2 | 82,2% | 82,2% | 202.600 |
| `mononucleotide_exact` | 3.738,7 | 2.957,8 | 79,8% | 79,8% | 237.401 |

Para evitar viés de seleção por perda de elegibilidade, `paired_control_comparison.csv` compara `uniform_random` com cada controle composicional **estritamente sobre a interseção exata de fragmentos elegíveis** (`common_population_n`, com hash `common_population_sha256_16`).

---

## 10. Análises composicionais complementares e mini-experimentos

### 10.1. Atenuação composicional na população comum (`paired_control_comparison.csv`)

| Controle comparado vs. `uniform_random` | Pares | $N$ comum médio | Efeito médio (uniforme) | Efeito médio (controlado) | Atenuação (%) | Pares com atenuação signif. (FDR $< 0{,}05$) |
|---|---:|---:|---:|---:|---:|---:|
| `complexity_exact` | 304 | 3.549,5 | +0,017049 | +0,010796 | **−36,7%** | 107 / 304 (35,2%) |
| `mononucleotide_exact` | 293 | 3.068,8 | +0,012500 | +0,003877 | **−69,0%** | 118 / 293 (40,3%) |
| `gc_exact` | 304 | 3.607,5 | +0,016821 | +0,004149 | **−75,3%** | 138 / 304 (45,4%) |
| `joint_gc_complexity_exact` | 304 | 3.072,2 | +0,013989 | +0,002146 | **−84,7%** | 134 / 304 (44,1%) |

Por modelo, a atenuação sob `joint_gc_complexity_exact` foi consistente em todas as cinco configurações: `ResNet50` **−88,9%**, `ResNet50_F` **−81,1%**, `ConvNeXt_Z` **−74,4%**, `ConvNeXt_T` **−69,1%** e `ConvNeXt_F` **−66,6%** (ver [section_3_7_composition_controls.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_7_composition_controls.csv)).  
*Detalhe notável:* Em `ConvNeXt_T` e `ConvNeXt_F`, `mononucleotide_exact` elevou ligeiramente o efeito médio na população comum (`+0,0030` → `+0,0040` e `+0,0027` → `+0,0039`, atenuação negativa de −34,8% e −44,8%), porque a substituição por permutação exata altera a ordem das bases sem alterar o GC e produz menor queda no controle do que uma região aleatória em contextos específicos — ainda assim, a magnitude absoluta permanece inferior a `0,0041`.

### 10.2. Mini-experimentos: efeito do tamanho amostral e estratificação (`section_3_7_mini_experiments.csv`)

1. **Escala amostral (`c08-motifs-pilot-v1` $N=2{,}048$ vs. `c08-motifs-large-v1` $N=200{,}000$):**  
   O efeito médio global sob `uniform_random` praticamente não mudou (`+0,017856` no piloto vs. `+0,017720` no grande), mas o número de padrões significativos subiu de `38` → `165` (`uniform_random`), `1` → `135` (`gc_exact`) e `2` → `93` (`joint_gc_complexity_exact`). Isso explica por que o `nb07` inicial (2.048 fragmentos, 10 motivos/modelo) encontrou `0/50` padrões significativos sob GC: o desenho de 2k tinha poder insuficiente (~35 fragmentos/padrão) para detectar efeitos residuais da ordem de `0,002`–`0,005`.
2. **Sensibilidade por acerto inicial (`sampling_sensitivity.csv`):**  
   O efeito específico concentra-se quase inteiramente nos fragmentos **inicialmente classificados corretamente** (`initially_correct`: `+0,0297` em `uniform_random`, `+0,0052` em `gc_exact`, `+0,0036` em `joint_gc_complexity_exact`), sendo próximo de zero nos fragmentos inicialmente errados (`initially_incorrect`: `+0,0016`, `+0,0003`, `+0,0001`).
3. **Sensibilidade por limiar de suporte (`min_support_5/20/50/100`):**  
   Em `c08-motifs-large-v1`, os resultados são idênticos em todos os limiares de 5 a 100 (165, 135 e 93 padrões significativos), pois todos os 304 padrões excedem 100 fragmentos elegíveis.

---

## 11. Avaliação estatística

- **Teste primário:** Wilcoxon *signed-rank* pareado unilateral ($\Delta p_{\text{motif}} > \Delta p_{\text{ctrl}}$) por padrão, modelo e estratégia, com correção Benjamini–Hochberg FDR ($\alpha = 0{,}05$) dentro de cada par `(modelo, estratégia)`.
- **Intervalos de confiança:** Bootstrap padrão sobre fragmentos e bootstrap agrupado por espécie (`species_cluster_ci_lower`, `species_cluster_ci_upper`), que apresentaram estreita concordância nos principais padrões (ex.: `ResNet50::TTGCGCG` `[+0,0256, +0,0526]` vs. agrupado por espécie `[+0,0251, +0,0531]`).
- **Métricas secundárias convergentes:** `mean_delta_logp_specific`, `mean_delta_margin_specific` e `mean_delta_top1_specific` reproduzem a mesma hierarquia entre modelos e o mesmo padrão de atenuação sob controle GC e conjunto.

---

## 12. Associações com tripletos e RSCU

- **O que foi executado (`nb08`, Células 3 e 5, `VERIFIED_EXECUTED`):**  
  1. `ExploratoryTripletComposition` sobre 1.000 fragmentos de teste (`frame0`, `forward_3frames`, `six_frames`), mostrando valores quase idênticos entre quadros nos 5 tripletos exibidos na prévia (ex.: `GCA`: `1,361`, `1,393`, `1,372`; `AGA`: `2,101`, `2,067`, `2,069`), compatível com composição de fundo sem estrutura de quadro de leitura verificado.
  2. Verificação nula de `ATG`, `TAA`, `TAG` e `TGA` em padrões sem ORF confirmada (Tabela 10 do `nb08`): todos aparecem **abaixo do esperado** sob o modelo nulo multinomial (`ATG`: obs `1` vs. esp `3,45`, *fold* `0,29`; `TAA`: `1` vs. `4,66`, `0,21`; `TAG`: `3` vs. `3,45`, `0,87`; `TGA`: `1` vs. `3,45`, `0,29`).
- **O que NÃO foi executado no protocolo atual (`NOT_RECOVERED` / `HISTORICAL`):**  
  Nenhuma correlação RSCU por modelo (Spearman $\rho$ ou Pearson $r$ com correção BH-FDR) foi executada em `nb08`. Consequentemente, **`docs/section_3_7_rscu_associations.csv` não foi criado** (em cumprimento à regra contra CSVs vazios ou preenchidos artificialmente). Os valores da Tabela 9 em `paper/manuscript_review.tex` ($\rho = 0{,}11$–$0{,}18$, FDR $p = 0{,}35$–$0{,}48$) são *placeholders* sem respaldo em artefatos executados.

---

## 13. Coocorrência de padrões

No `nb07` (Célula 9) foram geradas matrizes de Jaccard $(15 \times 15)$ para os 5 modelos. No `nb08` (Célula 9, `table_11b_jaccard_variant_diagnostics.csv`), a comparação entre os 10 pares de modelos revelou um diagnóstico metodológico decisivo (`VERIFIED_EXECUTED`, em [section_3_7_cooccurrence_metrics.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_7_cooccurrence_metrics.csv)):
- 5 pares possuem sobreposição insuficiente ($\le 1$ motivo comum entre os top 15).
- Nos 5 pares com $\ge 2$ motivos em comum (ex.: `ConvNeXt_T vs ConvNeXt_F` com 9 motivos comuns e 36 pares únicos, ou `ResNet50 vs ResNet50_F` com 3 motivos comuns), **`off_diagonal_identical = True` e `max_abs_difference = 0.0`**.
- **Motivo:** Como a coocorrência de Jaccard é calculada sobre as ocorrências exatas dos 7-mers no mesmo conjunto de sequências de entrada, quaisquer dois modelos que compartilhem um conjunto de 7-mers produzirão matematicamente a **mesma** submatriz de Jaccard. Portanto, correlações altas entre matrizes de Jaccard de modelos diferentes **não** constituem evidência independente de convergência entre checkpoints.

---

## 14. Testes de permutação

Em `nb08` (Célula 7, Tabela 11, registrado em [section_3_7_permutation_results.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_7_permutation_results.csv)), o teste nulo com **1.000 permutações de nós** avaliou se motivos que coocorrem em `resnet50_species` (15 motivos, 37 arestas válidas) possuem maior similaridade de escore `mean_exploratory_triplet_rscu_in_7mer` do que o esperado por acaso:

| Modelo | Arestas válidas | Permutações | $r_{\text{canonical}}$ | $r_{\text{reversed}}$ | $\Delta r_{\text{orientation}}$ | $\text{ICC}_{\text{symmetric}}$ | $r_{\text{bidirectional}}$ | $p_{\text{permutation\_null}}$ | Conclusão |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ResNet50` | 37 | 1.000 | 0,13481 | 0,13481 | 0,0 | 0,133853 | 0,120375 | **0,46953** | **Não significativo** |

Esse resultado refuta diretamente as afirmações históricas de alta correlação ($r = 0{,}360$–$0{,}827$ na v2; $r = 0{,}62$–$0{,}79$ no *placeholder* da Tabela 11 de `manuscript_review.tex`) que ignoravam a reutilização dos mesmos motivos em múltiplos pares e o viés de composição compartilhada.

---

## 15. Reconciliação histórica

Resumo completo em [section_3_7_historical_reconciliation.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_7_historical_reconciliation.csv). As divergências centrais são:

1. **Tabela 8 (`manuscript_review.tex`):** Traz 5 linhas *placeholder* (`CCCCCCC = 0,285`, `GGGGGGG = 0,262`, etc.) incompatíveis com `c08-motifs-large-v1`. Deve ser substituída pelos resultados de `c08-motifs-large-v1`.
2. **Tabela 9 (`manuscript_review.tex`):** Traz correlações Spearman por modelo ($\rho = 0{,}11$–$0{,}18$) sem artefato correspondente. Deve ser removida ou substituída apenas pela descrição exploratória de tripletos no Material Suplementar.
3. **Tabela 10 (`manuscript_review.tex`):** Traz contagens *placeholder* (`42` e `38` motivos, `ATG = 19,05%` e `15,79%`). O `nb08` executado mostra depleção real frente ao nulo multinomial (`0,29x` para `ATG`, `0,21x`–`0,87x` para `TAA/TAG/TGA`).
4. **Tabela 11 (`manuscript_review.tex`) e v2:** Traz correlações inter-arquitetura *placeholder* ($r = 0{,}62$–$0{,}79$, FDR $p \le 3\times 10^{-4}$), enquanto o `nb08` demonstra que (i) a permutação de nós em `ResNet50` é nula ($p = 0{,}46953$) e (ii) a concordância entre variantes em motivos compartilhados é um artefato de entrada idêntica.

---

## 16. Estado das notas de revisão

| Nota | Demanda principal | Evidência atual | Status | Ação pendente |
|---|---|---|---|---|
| **27 / 28 / 29** | Rigor na extração de motivos, definição de perturbação e controles pareados | `c08-motifs-large-v1` (304 pares, 200k frags, 8 controles, BH-FDR) | **Atendida** | Vincular `T8` em `configs/publication_c06.yaml` |
| **39** | Não tratar consensos de filtro como motivos biológicos funcionais | Documentado em `section_2_10` e `c08-motifs-large-v1` (atenuação composicional de 75–85%) | **Atendida** | Manter terminologia *"filter-derived sequence patterns"* na redação |
| **41** | Controlar conteúdo GC e complexidade na perturbação de motivos | `c08-motifs-large-v1` com `gc_exact`, `complexity_exact`, `joint_gc_complexity_exact` e `mononucleotide_exact` | **Atendida** | Reportar atenuação de −75,3% (GC) e −84,7% (joint) e efeito residual pequeno |
| **42** | Múltiplos testes no RSCU e inconsistência frame-0 vs. sobrepostos | `nb08` padronizou `frame0`/`forward_3frames`/`six_frames` como `ExploratoryTripletComposition`; sem correlação por modelo executada | **Parcialmente atendida** | Remover Tabela 9 *placeholder*; manter tripletos apenas como nota exploratória/suplementar |
| **44** | Falta de p-valores, dependência de pares e ordem $(i,j)$ na coocorrência | `nb08` Cell 7 (permutação de 1.000 nós, $\Delta r = 0$, $p = 0{,}46953$) e Cell 9 (diagnóstico de entrada compartilhada) | **Atendida** | Remover Tabela 11 *placeholder*; reportar resultado nulo no suplemento (ou em 1 frase no texto) |

---

## 17. Limitações metodológicas

1. **Consensos estáticos de `conv1`:** Os 7-mers derivam apenas do *argmax* dos pesos da primeira camada, não de ativações ou interações de camadas profundas.
2. **Apenas fita direta e correspondência exata:** A busca não inclui complemento reverso nem *mismatches*.
3. **Resíduo composicional residual:** Mesmo sob `joint_gc_complexity_exact`, propriedades de ordem superior (dinucleotídeos, contexto flanqueador) não foram pareadas.
4. **Cobertura limitada de `nb08`:** A permutação de nós foi executada apenas para `resnet50_species` (top 15 motivos) e os CSVs remotos do `nb08` não foram sincronizados localmente (apenas as saídas impressas no notebook).
5. **Ausência de validação biológica independente:** Não há anotação de ORFs, sítios regulatórios ou validação experimental; nenhuma conclusão funcional biológica pode ser feita.

---

## 18. Evidências faltantes

1. **Artefatos do `nb08` sincronizados localmente (`VERIFIED_EXECUTED`):** `table_09_exploratory_rscu.csv` (64 códons), `table_10_translation_boundary_signals.csv`, `table_11_cooccurrence_synergy.csv`, `table_11b_jaccard_variant_diagnostics.csv` e `manifest_08_triplets.json` estão agora sincronizados em `notebooks/reproduction/short/results_reproduction/motifs/`, e todos os 64 códons foram incorporados a [section_3_7_triplet_profile.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_7_triplet_profile.csv).
2. **Apontamentos em `configs/publication_c06.yaml`:** `T8`–`T11` e `F3`–`F5` estão vazios.
3. **Permutação de coocorrência nos outros 4 modelos (`ResNet50_F`, `ConvNeXt_Z/T/F`):** Não executada (apenas `ResNet50` foi testado em `nb08` Cell 7). Dado o resultado nulo em `ResNet50` ($p = 0{,}47$) e a natureza exploratória da análise, **não é necessária** para publicação caso a coocorrência seja movida para o Material Suplementar.

---

## 19. Principais resultados científicos

1. Dos 320 filtros de `conv1` (64 por modelo), foram extraídos **304 padrões 7-mer únicos** (230 sequências distintas entre modelos; apenas 3 compartilhadas pelos 5 modelos; 11 homopolímeros puros).
2. Sob controle aleatório uniforme (`uniform_random`, $N = 200{,}000$), **165/304 padrões (54,3%)** mostraram queda específica significativa (BH-FDR $< 0{,}05$), com efeito médio de $+0{,}0177$ (maior no `ResNet50`: $+0{,}0544$; menor em `ConvNeXt_*`: $+0{,}0058$ a $+0{,}0068$).
3. O controle composicional na população comum de fragmentos atenuou fortemente o efeito: **−36,7%** sob `complexity_exact`, **−69,0%** sob `mononucleotide_exact`, **−75,3%** sob `gc_exact` e **−84,7%** sob `joint_gc_complexity_exact` (`+0,0140` → `+0,0021`), com atenuação estatisticamente significativa em 134/304 pares.
4. Sob o controle conjunto exato (`joint_gc_complexity_exact`), **93/304 padrões (30,6%)** retêm significância estatística (BH-FDR $< 0{,}05$), mas com efeito residual muito pequeno (média global $+0{,}0021$; máximo $+0{,}0393$ para `TTGCGCG` no `ResNet50`), indicando que os filtros da primeira camada atuam predominantemente como detectores composicionais com pequena sensibilidade residual específica de sequência.
5. O *noise-aware fine-tuning* (`ResNet50_F`) reduziu o efeito bruto de perturbação em **72,5%** frente ao `ResNet50` limpo (`+0,0544` → `+0,0150`) e reduziu padrões confundidos por GC de 24 para 9.
6. A comparação piloto ($N = 2{,}048$) vs. completo ($N = 200{,}000$) confirmou estabilidade da magnitude média (`+0,0179` vs. `+0,0177` em `uniform_random`), mostrando que o aumento de detecções significativas sob controle composicional (`2` → `93`) reflete ganho de poder estatístico, não efeito maior.
7. Os efeitos específicos concentram-se quase exclusivamente nos fragmentos inicialmente classificados corretamente (`+0,0036` vs. `+0,0001` nos incorretos sob `joint_gc_complexity_exact`).
8. Tripletos `ATG` e `TAA/TAG/TGA` são **depletados** frente ao modelo nulo multinomial (*fold enrichment* `0,21`–`0,87`), e a coocorrência de padrões sob teste de permutação de nós ($1{,}000$ permutações) **não** é significativa ($r = 0{,}1348$, $p = 0{,}46953$).

---

## 25. Recomendação editorial

### Classificação dos resultados
- **Corpo principal (Seção 3.7):**
  - Inventário sintético dos 304 padrões únicos extraídos de `conv1` (Tabela resumida por modelo).
  - Resultados de perturbação pareada e atenuação sob controles composicionais (`uniform_random`, `complexity_exact`, `gc_exact`, `mononucleotide_exact`, `joint_gc_complexity_exact`) em `c08-motifs-large-v1` (Tabela principal consolidada por modelo + figura de atenuação).
  - Comparação entre arquiteturas (`ResNet50` vs. `ConvNeXt`) e efeito do *noise-aware fine-tuning* (`ResNet50_F`).
  - Um parágrafo breve (3–4 frases) relatando os resultados negativos/exploratórios das verificações de tripletos (`ATG`/`STOP` depletados) e coocorrência (permutação de nós nula, $p = 0{,}47$).
- **Material suplementar:**
  - Inventário completo dos 320 filtros / 304 padrões (`section_3_7_pattern_inventory.csv`).
  - Tabela completa dos 2.421 testes padrão × controle com todos os p-valores, p-valores ajustados e ICs por espécie (`section_3_7_perturbation_by_pattern.csv`).
  - Taxas de elegibilidade e correspondência exata vs. relaxada (`section_3_7_matched_controls.csv`).
  - Sensibilidade ao tamanho amostral (piloto 2k vs. 200k), suporte mínimo e acerto inicial (`section_3_7_mini_experiments.csv`).
  - Perfil exploratório de tripletos (`ExploratoryTripletComposition`), depleção de `ATG`/`STOP` e detalhes completos do teste de permutação de nós e diagnóstico de Jaccard (`nb08`).
- **Resultados históricos (não incluir no manuscrito):**
  - Execução inicial do `nb07` (2.048 fragmentos, 10 motivos/modelo).
  - Correlações históricas de RSCU e coocorrência sem permutação da v2.
- **Resultados a remover:**
  - Tabelas 8, 9, 10 e 11 *placeholder* atualmente em `paper/manuscript_review.tex`.

### Recomendação sobre as subseções de RSCU e Coocorrência
**Recomendação:** **Não** manter *Triplet-Composition Association of Learned Motifs* e *Motif Co-occurrence and Triplet-Composition Similarity* como duas subseções independentes no corpo principal. Como ambas resultaram em achados negativos ou estritamente exploratórios (depleção de `ATG`/`STOP`, ausência de correlação significativa sob permutação de nós com $p = 0{,}46953$, e diagnóstico de artefato de entrada compartilhada entre variantes), mantê-las como subseções próprias daria ao manuscrito aparência de relatório técnico e inflaria o peso de análises secundárias. A estrutura recomendada é **consolidar a Seção 3.7 em torno da perturbação controlada por composição (`c08-motifs-large-v1`), resumir as verificações exploratórias negativas de tripletos e coocorrência em um único parágrafo final e deslocar suas tabelas detalhadas para o Material Suplementar**.

---

## 26. Síntese científica crítica

- **Observações quantitativas diretas (evidência experimental direta):**  
  304 padrões únicos extraídos de `conv1`; 165/304 significativos sob `uniform_random` (efeito médio $+0{,}0177$); atenuação de −75,3% sob `gc_exact` e −84,7% sob `joint_gc_complexity_exact` (efeito médio residual $+0{,}0021$, com 93/304 ainda significativos em BH-FDR $< 0{,}05$ devido ao $N = 200{,}000$); redução de 72,5% na sensibilidade bruta após fine-tuning com ruído no `ResNet50_F`.
- **Hipóteses sustentadas:**  
  (1) A sensibilidade aparente dos filtros da primeira camada sob perturbação aleatória é amplamente confundida por propriedades composicionais locais (sobretudo conteúdo GC e baixa complexidade).  
  (2) Após controle conjunto exato de GC e complexidade, persiste uma contribuição preditiva específica de sequência pequena, porém estatisticamente detectável em cerca de um terço dos padrões.  
  (3) A associação entre coocorrência de padrões e similaridade de tripletos não excede o acaso quando a dependência entre pares de nós é corrigida ($p = 0{,}46953$).
- **Resultados negativos ou inconclusivos:**  
  66/165 padrões perdem significância ao controlar GC; 211/304 não são significativos sob controle conjunto; `ATG`/`STOP` são depletados vs. nulo multinomial; coocorrência em `ResNet50` é estatisticamente nula.
- **Hipóteses não verificadas e conclusões biológicas não sustentadas:**  
  Nenhuma evidência de que os 7-mers correspondam a sítios regulatórios, sinais de iniciação/terminação traducional, uso de códons em quadro de leitura biológico ou mecanismos moleculares específicos. Os resultados medem exclusivamente **sensibilidade preditiva local** das CNNs.
- **Implicações para a Discussão:**  
  Reforçar que a interpretabilidade de filtros convolucionais iniciais em DNA metagenômico exige controles composicionais pareados rigorosos; controles aleatórios uniformes superestimam em ~6× a contribuição específica de sequência (`+0,0140` vs. `+0,0021`).
