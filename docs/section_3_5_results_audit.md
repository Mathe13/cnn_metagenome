# Auditoria de Resultados — Section 3.5: Latent Representation and Taxonomic Organization

**Repositório:** `cnn_metagenome`  
**Escopo:** Consolidação estritamente somente leitura de todas as evidências experimentais finais para a Seção 3.5 (*Latent Representation and Taxonomic Organization*), sem redigir o manuscrito final nem alterar arquivos de código, configurações ou `.tex`.  
**Artefatos tabulares derivados:**
- [section_3_5_latent_metrics.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_5_latent_metrics.csv) (`90 × 14`)
- [section_3_5_sampling_sensitivity.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_5_sampling_sensitivity.csv) (`15 × 20`)
- [section_3_5_linear_probing.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_5_linear_probing.csv) (`5 × 23`)
- [section_3_5_hierarchical_correlations.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_5_hierarchical_correlations.csv) (`10 × 17`)
- [section_3_5_population_audit.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_5_population_audit.csv) (`3 × 18`)
- [section_3_5_umap_inventory.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_5_umap_inventory.csv) (`3 × 15`)

**Legenda de evidências:** `VERIFIED_EXECUTED` | `VERIFIED_CODE` | `IMPLEMENTED_NOT_RUN` | `HISTORICAL` | `DIVERGENT` | `NOT_RECOVERED` | `NOT_APPLICABLE`.

---

## 1. Inventário das fontes consultadas

| Fonte | Papel | Run ID / Commit | Estado |
|---|---|---|---|
| `notebooks/reproduction/short/06_ictv_latent_space_and_hierarchy.ipynb` (Cells 1–8) | Execução completa C09 (extração 2.048-D, KNN 5-NN, Tabela 5, Tabela 6, Linear Probe, UMAP 100 pts) | `c09-20261122T165714316366` (saídas salvas no notebook; CSVs ainda no servidor remoto) | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/c09-sil-20261220T152802/06c_stratified_silhouette/` | Auditoria completa de Silhouette estratificado (`50k`, 100% cobertura, 0 singletons) + baseline aleatório `50k` + 15 CSVs por cluster | `c09-sil-20261220T152802` / `74312664` (sincronizado localmente) | `VERIFIED_EXECUTED` |
| `notebooks/reproduction/short/06b_latent_visualizations.ipynb` (Cells 1–5) | Painel pareado UMAP (5 variantes, 200 fragmentos pareados, 10 gêneros) | `n06b-20261123T112604247141` (saídas salvas no notebook; PNG/HTML no servidor remoto) | `VERIFIED_EXECUTED` |
| `src/viral_cnn/eval/latent.py` | Implementações modulares (`extract_latent_embeddings`, `evaluate_cosine_knn`, `evaluate_silhouette_with_audit`, `LinearProbeClassifier`, `calculate_taxonomic_correlations`, `evaluate_genome_disjoint_knn`) | HEAD | `VERIFIED_CODE` |
| `docs/section_2_9_methodological_audit.md` | Auditoria metodológica prévia da Seção 2.9 | HEAD | `VERIFIED_EXECUTED` |
| `short/ICTV_latent_space-bkp.ipynb` | Execução histórica (KNN, Silhouette 50k aleatório, correlações `min_children=1`, UMAP 1,7M) | Histórico | `HISTORICAL` |
| `configs/publication_c06.yaml` | Ponteiros de publicação (`T5`, `T6`, `F2` atualmente vazios `''`) | HEAD | `DIVERGENT` |
| `paper/manuscript_review.tex` (L299–347) | Texto e Tabelas 5–6 da v2 | HEAD | `DIVERGENT` |

---

## 2. Identificação das execuções finais

- **Análise principal (KNN, Correlações Hierárquicas, Linear Probing):** `c09-20261122T165714316366` (`notebooks/reproduction/short/06_ictv_latent_space_and_hierarchy.ipynb`, `is_smoke_test = False`, `device = cuda`, `seed = 42`, `batch_size = 512`).
- **Silhouette Score (estratificado + sensibilidade vs. aleatório 50k):** `c09-sil-20261220T152802` (`results_reproduction/runs/c09-sil-20261220T152802/06c_stratified_silhouette/`, commit `743126643516eee74b0ccb1c88952d1193f6d4a4`, `2026-12-20T18:51:30Z`, `is_smoke_test = False`, `device = cuda`, FP32 exato, reutilizando os exatos embeddings de teste de `c09-20261122T165714316366` verificados por SHA-256).
- **Visualização qualitativa UMAP:** `n06b-20261123T112604247141` (`06b_latent_visualizations.ipynb`, 200 fragmentos pareados) e `c09-20261122T165714316366` Cell 7 (100 fragmentos pareados).
- **Smoke tests descartados:** Todos os diretórios `c09-20261105*`, `c09-20261120*` e `c01-*` em `results_reproduction/runs/` possuem `is_smoke_test = True` e são excluídos da evidência científica.

---

## 3. Configurações e checkpoints

Exclusivamente as **5 configurações em nível de espécie** foram avaliadas (`ResNet50 Genus` e `ConvNeXt Genus` são `NOT_APPLICABLE` nesta seção). Os checkpoints utilizados em `c09-20261122T165714316366` e `c09-sil-20261220T152802` são **idênticos** (mesmos caminhos e hashes SHA-256) aos das Seções 3.1, 3.2 e 3.4:

| Nome no artigo | Model ID | Checkpoint | SHA-256 | Dimensão | Extração / Modo | Condição | Normalização |
|---|---|---|---|---:|---|---|---|
| `ResNet50` | `resnet_clean_species` | `best_resnet_classifier__fast_phase4.pt` | `8512a2b69db358414418d1c221d2cb8233cb9523103973ce87cbe6bf52fae27a` | 2.048 | Pre-hook antes de `fc` (pós-MaxPool/dropout inativo), `eval()`, `inference_mode()`, FP32 | Clean ($\epsilon=0.00$) | Bruto em Parquet; L2 on-the-fly no KNN e distância cosseno no Silhouette/UMAP |
| `ResNet50_F` | `resnet_noise_species` | `finetune_noise_14.pt` | `5f716c6272d1babc5652c2b1fe880ecad5fccd9b5b8d07fa5e8b761347d043c8` | 2.048 | Idem | Clean ($\epsilon=0.00$) | Idem |
| `ConvNeXt_Z` | `convnext_zero_species` | `best_convnext_phase3_restarts_v2.pt` | `6a50a4edc18006c2691e371692488b61a3034747ba7ebfe199526c5ae57b5b03` | 2.048 | Idem | Clean ($\epsilon=0.00$) | Idem |
| `ConvNeXt_T` | `convnext_transfer_species` | `best_convnext_classifier_fast_phase4_2_restarts.pt` | `a2e20bd0da3f87fd4e05aff0dd12ecf2fe8b0e0e049b88315c38895f9f4f224c` | 2.048 | Idem | Clean ($\epsilon=0.00$) | Idem |
| `ConvNeXt_F` | `convnext_noise_species` | `finetune_noise_7.pt` | `6d31351a29d8285ced8ae5c2f97e9b1f639a2355a5e208910e1237187f7a0302` | 2.048 | Idem | Clean ($\epsilon=0.00$) | Idem |

*(Observação: `docs/latent_space_audit.md` L16 citava erroneamente `D=768` para ConvNeXt; todos os 5 modelos produzem vetores de **2.048 dimensões**.)*

---

## 4. Populações experimentais

Fonte: `docs/section_3_5_population_audit.csv` (`VERIFIED_EXECUTED`, `c09-20261122T165714316366` + `c09-sil-20261220T152802`, taxonomia `main_taxonomy_hybrid_ictv_ncbi.parquet`).

| Rank | Espécies iniciais | Espécies mapeadas | Espécies excluídas | Classes no rank | Fragmentos elegíveis | Fragmentos excluídos | KNN (Ref / Query) | Silhouette estratificado ($N$ / Classes) | Silhouette aleat. 50k ($N$ / Classes) | Correlações C09 ($N$ grupos, $\ge 3$ filhos) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **Species** | 13.683 | 13.683 | 0 | **13.683** | 1.706.270 | 0 | 1.364.993 / 341.277 | 41.049 / 13.683 | 48.725 / 12.053 | — |
| **Genus** | 13.683 | 7.746 | 5.937 | **2.320** | 965.554 | 740.716 | 772.429 / 193.125 | 48.720 / 2.320 | 49.988 / 2.304 | **582** |
| **Order** | 13.683 | 4.583 | 9.100 | **68** | 571.447 | 1.134.823 | 457.159 / 114.288 | 40.954 / 68 | 50.000 / 68 | **46** |

**Reconciliação de `2.702` vs `2.321` vs `2.320` vs `582` gêneros:**
- `2.702` pertence ao dataset independente `genus_seqs.csv` (Seções 3.1–3.2), não à projeção hierárquica de `species_seqs.csv`.
- Das `13.683` espécies do split de espécie, `7.746` possuem gênero mapeado em `main_taxonomy_hybrid_ictv_ncbi.parquet` (`5.937` sem mapeamento excluídas), abrangendo **`2.320` gêneros** (`2.321` na planilha histórica `main_taxonomy_hybrid_CLEANSED.parquet`).
- Nas correlações hierárquicas C09, o filtro `min_children = 3` retém **`582` gêneros** multi-espécie (e `46` ordens multi-gênero), enquanto o histórico usava `min_children = 1` (`2.321` gêneros e `74` ordens).

---

## 5. Resultados de KNN (Local Taxonomic Consistency)

Protocolo confirmado (`VERIFIED_EXECUTED`, `c09-20261122T165714316366` Cell 4): $k = 5$, busca **exata** por similaridade cosseno em GPU (`torch.mm` após normalização $L_2$), divisão estratificada **80/20** exclusivamente dentro dos embeddings de teste (`seed = 42`), sobreposição de IDs referência–consulta = **`0`** (sem auto-vizinho), votação majoritária uniforme (`torch.mode`, desempate determinístico pelo menor índice de classe), **execução independente por nível taxonômico** (Procedimento C).

| Model | Rank | KNN Top-1 (%) | KNN Top-5 (%) | $N$ Reference | $N$ Query | Valid Classes |
|---|---|---:|---:|---:|---:|---:|
| `ResNet50` | Species | **52.02** (`0.520228`) | 69.11 | 1,364,993 | 341,277 | 13,683 |
| `ResNet50_F` | Species | **53.54** (`0.535442`) | 69.92 | 1,364,993 | 341,277 | 13,683 |
| `ConvNeXt_Z` | Species | **62.51** (`0.625126`) | 78.05 | 1,364,993 | 341,277 | 13,683 |
| `ConvNeXt_T` | Species | **62.90** (`0.629004`) | 78.41 | 1,364,993 | 341,277 | 13,683 |
| `ConvNeXt_F` | Species | **62.67** (`0.626664`) | 78.34 | 1,364,993 | 341,277 | 13,683 |
| `ResNet50` | Genus | **57.46** (`0.574623`) | 75.61 | 772,429 | 193,125 | 2,320 |
| `ResNet50_F` | Genus | **60.38** (`0.603801`) | 77.39 | 772,429 | 193,125 | 2,320 |
| `ConvNeXt_Z` | Genus | **72.82** (`0.728249`) | 86.61 | 772,429 | 193,125 | 2,320 |
| `ConvNeXt_T` | Genus | **75.41** (`0.754097`) | 88.34 | 772,429 | 193,125 | 2,320 |
| `ConvNeXt_F` | Genus | **75.47** (`0.754718`) | 88.43 | 772,429 | 193,125 | 2,320 |
| `ResNet50` | Order | **74.46** (`0.744601`) | 90.03 | 457,159 | 114,288 | 68 |
| `ResNet50_F` | Order | **78.19** (`0.781884`) | 91.90 | 457,159 | 114,288 | 68 |
| `ConvNeXt_Z` | Order | **87.71** (`0.877117`) | 96.09 | 457,159 | 114,288 | 68 |
| `ConvNeXt_T` | Order | **90.40** (`0.903979`) | 97.00 | 457,159 | 114,288 | 68 |
| `ConvNeXt_F` | Order | **90.51** (`0.905143`) | 97.00 | 457,159 | 114,288 | 68 |

**Comparações principais:**
- **ConvNeXt vs. ResNet50:** As variantes ConvNeXt superam consistentemente ResNet50 em todos os níveis: $+8.97$ a $+10.88$ pp em Species (`62.51–62.90%` vs `52.02–53.54%`), $+12.44$ a $+18.01$ pp em Genus (`72.82–75.47%` vs `57.46–60.38%`), e $+9.52$ a $+16.05$ pp em Order (`87.71–90.51%` vs `74.46–78.19%`). A ordenação histórica (`62–63%` vs `52–53%` em espécie) é confirmada; já os valores da Tabela 5 de `manuscript_review.tex` (`82.15%` / `85.30%` em espécie) são `DIVERGENT` (inflados/desatualizados).
- **Transferência e fine-tuning:** `ResNet50_F` supera `ResNet50` no KNN em todos os níveis (`+1.52`, `+2.92`, `+3.73` pp), contrastando com sua queda na cabeça nativa. Em ConvNeXt, `ConvNeXt_T` ganha sobre `ConvNeXt_Z` principalmente em Genus (`+2.58` pp) e Order (`+2.69` pp), e `ConvNeXt_F` praticamente preserva `ConvNeXt_T` ($\pm 0.23$ pp).
- **Métricas ausentes no artefato salvo:** Macro-average KNN por classe e ICs de bootstrap para KNN não foram impressos/exportados na saída salva de `nb06` (`NOT_RECOVERED` localmente; arquivos `knn_neighbors_*.parquet` residem no servidor remoto).

---

## 6. Resultados de Silhouette (Global Taxonomic Separation)

Fonte: `c09-sil-20261220T152802` (`06c_stratified_silhouette`, `VERIFIED_EXECUTED`, sincronizado localmente). Distância **cosseno** no espaço original de **2.048 dimensões** (FP32 exato em GPU, `seed = 42`), orçamento máximo `50.000`, amostragem **estratificada balanceada** atingindo **100,0% de cobertura de classes e 0 singletons excluídos** nos 3 níveis (`41.049` em Species = 3/espécie; `48.720` em Genus = 21/gênero; `40.954` em Order).

| Model | Rank | $N$ Samples | $N$ Classes | Silhouette Sample Mean | Silhouette Class Macro Mean | Cluster Median | % Clusters Negativos |
|---|---|---:|---:|---:|---:|---:|---:|
| `ResNet50` | Species | 41,049 | 13,683 | **−0.182177** | −0.182177 | −0.208120 | 93.14% |
| `ResNet50_F` | Species | 41,049 | 13,683 | **−0.183641** | −0.183641 | −0.205850 | 92.60% |
| `ConvNeXt_Z` | Species | 41,049 | 13,683 | **−0.047030** | −0.047030 | −0.073443 | 84.16% |
| `ConvNeXt_T` | Species | 41,049 | 13,683 | **−0.035893** | −0.035893 | −0.059253 | 81.69% |
| `ConvNeXt_F` | Species | 41,049 | 13,683 | **−0.037671** | −0.037671 | −0.060740 | 81.65% |
| `ResNet50` | Genus | 48,720 | 2,320 | **−0.076839** | −0.076839 | −0.083294 | 96.72% |
| `ResNet50_F` | Genus | 48,720 | 2,320 | **−0.092103** | −0.092103 | −0.094591 | 96.77% |
| `ConvNeXt_Z` | Genus | 48,720 | 2,320 | **−0.015666** | −0.015666 | −0.026438 | 76.34% |
| `ConvNeXt_T` | Genus | 48,720 | 2,320 | **−0.010759** | −0.010759 | −0.023207 | 72.54% |
| `ConvNeXt_F` | Genus | 48,720 | 2,320 | **−0.010171** | −0.010171 | −0.022449 | 72.37% |
| `ResNet50` | Order | 40,954 | 68 | **−0.030990** | −0.026598 | −0.030391 | 86.76% |
| `ResNet50_F` | Order | 40,954 | 68 | **−0.040160** | −0.032236 | −0.042273 | 83.82% |
| `ConvNeXt_Z` | Order | 40,954 | 68 | **−0.007597** | −0.002155 | −0.009770 | 66.18% |
| `ConvNeXt_T` | Order | 40,954 | 68 | **−0.003999** | **+0.002128** | −0.008294 | 63.24% |
| `ConvNeXt_F` | Order | 40,954 | 68 | **−0.003846** | **+0.002359** | −0.007537 | 63.24% |

- **Todos os Silhouette médios por amostra (15/15) permaneceram negativos**, confirmando sobreposição global substancial em 2.048 dimensões. Apenas a **média macro por classe em Order** para `ConvNeXt_T` (`+0.0021`) e `ConvNeXt_F` (`+0.0024`) cruza marginalmente acima de zero devido ao peso igual de ordens raras, enquanto `63.24%` das 68 ordens ainda têm Silhouette negativo.
- Em Species e Genus, o suporte por classe na amostra estratificada é idêntico (3 e 21), portanto `Sample Mean == Class Macro Mean`.

---

## 7. Sensibilidade à estratégia de amostragem

Fonte: `docs/section_3_5_sampling_sensitivity.csv` (`c09-sil-20261220T152802`, `VERIFIED_EXECUTED`). Compara a amostragem estratificada (`0` singletons) com a amostragem uniforme aleatória de `50.000` embeddings (mesma semente `42`, mesma agregação por amostra).

| Model | Rank | Stratified Sil | Random 50k Sil | Abs Diff | $N$ Classes Strat | $N$ Classes Rand 50k | Singletons Excl. Rand 50k | C09 Rand 5k Sil |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ResNet50` | Species | −0.1822 | −0.1861 | 0.0039 | 13,683 | 12,053 | 1,275 | −0.1274 |
| `ResNet50_F` | Species | −0.1836 | −0.1884 | 0.0047 | 13,683 | 12,053 | 1,275 | −0.1294 |
| `ConvNeXt_Z` | Species | −0.0470 | −0.0484 | 0.0014 | 13,683 | 12,053 | 1,275 | −0.0198 |
| `ConvNeXt_T` | Species | −0.0359 | −0.0359 | 0.0000 | 13,683 | 12,053 | 1,275 | −0.0074 |
| `ConvNeXt_F` | Species | −0.0377 | −0.0376 | 0.0001 | 13,683 | 12,053 | 1,275 | −0.0074 |
| `ResNet50` | Genus | −0.0768 | −0.1317 | 0.0548 | 2,320 | 2,304 | 12 | −0.1535 |
| `ResNet50_F` | Genus | −0.0921 | −0.1444 | 0.0523 | 2,320 | 2,304 | 12 | −0.1628 |
| `ConvNeXt_Z` | Genus | −0.0157 | −0.0451 | 0.0294 | 2,320 | 2,304 | 12 | −0.0554 |
| `ConvNeXt_T` | Genus | −0.0108 | −0.0375 | 0.0268 | 2,320 | 2,304 | 12 | −0.0474 |
| `ConvNeXt_F` | Genus | −0.0102 | −0.0372 | 0.0270 | 2,320 | 2,304 | 12 | −0.0469 |
| `ResNet50` | Order | −0.0310 | −0.0444 | 0.0134 | 68 | 68 | 0 | −0.0709 |
| `ResNet50_F` | Order | −0.0402 | −0.0504 | 0.0103 | 68 | 68 | 0 | −0.0739 |
| `ConvNeXt_Z` | Order | −0.0076 | −0.0186 | 0.0110 | 68 | 68 | 0 | −0.0256 |
| `ConvNeXt_T` | Order | −0.0040 | −0.0157 | 0.0117 | 68 | 68 | 0 | −0.0235 |
| `ConvNeXt_F` | Order | −0.0038 | −0.0155 | 0.0117 | 68 | 68 | 0 | −0.0245 |

**Conclusões da sensibilidade:**
1. Em **Species**, as médias estratificada e aleatória (`50k`) concordam dentro de **`0.0047`** em todos os cinco modelos, mesmo a amostragem aleatória perdendo `1.630` espécies (`1.275` singletons excluídos + `355` não sorteadas).
2. Em **Genus** e **Order**, a amostragem balanceada desloca o Silhouette para cima (`+0.027` a `+0.055` em Genus; `+0.010` a `+0.013` em Order) porque reduz o peso de táxons muito abundantes e heterogêneos.
3. A **ordenação entre modelos permanece 100% invariante** entre as estratégias (`ConvNeXt_F ≈ ConvNeXt_T > ConvNeXt_Z >> ResNet50 > ResNet50_F`) e todos os valores continuam negativos.

---

## 8. Resultados de Linear Probing

Fonte: `docs/section_3_5_linear_probing.csv` (`c09-20261122T165714316366` Cell 6 + `src/viral_cnn/eval/latent.py:L1191-L1310`, `VERIFIED_EXECUTED`).

- **Protocolo verificado:** Camada linear `nn.Linear(2048, 13683)` treinada **exclusivamente** sobre embeddings congelados do split `train` (`13.650.160` amostras), selecionada por maior acurácia no split `validation` (`1.706.271` amostras, sem acesso ao teste), selada por SHA-256 (`probe_protocol = c01_train_val_frozen_v1`) e avaliada uma única vez sobre todo o split `test` (`1.706.270` amostras, `13.683` espécies). Hiperparâmetros idênticos para todos os 5 modelos: `AdamW`, `CrossEntropyLoss`, `lr = 1e-3`, `weight_decay = 1e-4`, `epochs = 10`, `batch_size = 512`, `seed = 42`, sem normalização extra. Executado **apenas em Species** (Genus e Order: `IMPLEMENTED_NOT_RUN` / não executados).

| Model | Rank | Linear Probe Acc (%) | Linear Probe Macro-F1 (%) | Native Head Acc (%) | Probe − Native ($\Delta$ pp) | KNN-5 Acc (%) | $N$ Train | $N$ Val | $N$ Test |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ResNet50` | Species | **69.88** (`0.698813`) | 69.99 | 84.88 | **−15.00** | 52.02 | 13,650,160 | 1,706,271 | 1,706,270 |
| `ResNet50_F` | Species | **69.91** (`0.699070`) | 69.70 | 32.86 | **+37.05** | 53.54 | 13,650,160 | 1,706,271 | 1,706,270 |
| `ConvNeXt_Z` | Species | **87.73** (`0.877313`) | 87.70 | 59.18 | **+28.56** | 62.51 | 13,650,160 | 1,706,271 | 1,706,270 |
| `ConvNeXt_T` | Species | **87.50** (`0.875012`) | 87.47 | 58.75 | **+28.75** | 62.90 | 13,650,160 | 1,706,271 | 1,706,270 |
| `ConvNeXt_F` | Species | **87.36** (`0.873593`) | 87.34 | 61.52 | **+25.84** | 62.67 | 13,650,160 | 1,706,271 | 1,706,270 |

*(Top-5 accuracy, validation/test loss e época exata selecionada por modelo constam em `linear_probe_selection.json` no servidor remoto, não impressos na saída da Cell 6 — `NOT_RECOVERED` localmente.)*

---

## 9. Correspondência hierárquica

Fonte: `docs/section_3_5_hierarchical_correlations.csv` (`c09-20261122T165714316366` Cell 5, `VERIFIED_EXECUTED`). Unidade estatística: táxon pai (`min_children = 3`: `582` gêneros em Species→Genus; `46` ordens em Genus→Order). Agregação: média aritmética não ponderada do KNN Top-1 dos filhos por táxon pai. **Tanto Pearson $r$ quanto Spearman $\rho$ foram calculados.**

| Model | Metric | Level Pair | Pearson $r$ | Spearman $\rho$ | $N$ Pairs (C09) | Hist. Spearman $\rho$ ($N$) |
|---|---|---|---:|---:|---:|---:|
| `ResNet50` | KNN | Species → Genus | 0.843298 | 0.868106 | 582 | 0.882810 (2,321) |
| `ResNet50_F` | KNN | Species → Genus | 0.827991 | 0.863457 | 582 | 0.874269 (2,321) |
| `ConvNeXt_Z` | KNN | Species → Genus | 0.749847 | 0.825019 | 582 | 0.864878 (2,321) |
| `ConvNeXt_T` | KNN | Species → Genus | 0.710116 | 0.790460 | 582 | 0.849636 (2,321) |
| `ConvNeXt_F` | KNN | Species → Genus | 0.709353 | 0.788368 | 582 | 0.854120 (2,321) |
| `ResNet50` | KNN | Genus → Order | 0.925935 | 0.969288 | 46 | 0.935192 (74) |
| `ResNet50_F` | KNN | Genus → Order | 0.892156 | 0.936479 | 46 | 0.917842 (74) |
| `ConvNeXt_Z` | KNN | Genus → Order | 0.874979 | 0.934119 | 46 | 0.943851 (74) |
| `ConvNeXt_T` | KNN | Genus → Order | 0.818545 | 0.943505 | 46 | 0.937641 (74) |
| `ConvNeXt_F` | KNN | Genus → Order | 0.838845 | 0.929517 | 46 | 0.940987 (74) |

- **Dependência estrutural e afirmação histórica:** Como o KNN é executado **independentemente em cada nível** (Procedimento C, com splits 80/20 independentes por rank), um acerto individual em espécie **não implica mecanicamente** acerto em gênero na mesma consulta. Ainda assim, existe acoplamento estrutural forte porque espécies bem separadas tendem a compor gêneros com menor confusão intergenérica, especialmente sob alta sobreposição de fragmentos (~95,94%).
- **Correlações hierárquicas de Silhouette e p-valores/ICs de correlação:** Não foram exportados na Tabela 6 de C09 (`NOT_RECOVERED` na saída do notebook; no histórico existiam correlações de Silhouette sobre 2.154–2.166 gêneros).

---

## 10. UMAP e visualização qualitativa

Fonte: `docs/section_3_5_umap_inventory.csv`.
- **Execução atual destinada à publicação (`n06b-20261123T112604247141`, `06b_latent_visualizations.ipynb`, `VERIFIED_EXECUTED` remotamente):** 5 variantes de espécie, **200 fragmentos pareados** (mesmos IDs entre modelos), 10 gêneros destacados sobre fundo neutro, `umap-learn` em CPU (`n_jobs=1`), `n_components=2`, `n_neighbors=15`, `min_dist=0.1`, `metric='cosine'`, `random_state=42`, ajustes **independentes** por modelo (eixos não alinhados). Gera `umap_comparison.png` e `umap_comparison.html` (ainda no servidor remoto; imagens renderizadas dentro do notebook).
- **Execução inline C09 (`c09-20261122T165714316366` Cell 7):** 100 fragmentos pareados, mesmos hiperparâmetros.
- **Execução histórica (`short/ICTV_latent_space-bkp.ipynb`):** 1.706.270 pontos (não recomendada para publicação sem reexportação padronizada).
- **Análises complementares (PCA, dimensionalidade efetiva, pureza de vizinhança, sensibilidade a $k$, consistência sob ruído):** `NOT_APPLICABLE` / não executadas. Entropia hierárquica fica reservada à Seção 3.6.

---

## 11. Reconciliação com o manuscrito v2

A Tabela 5 e a Tabela 6 de `paper/manuscript_review.tex` (L299–347) são **`DIVERGENT`** e devem ser substituídas integralmente:
- `manuscript_review.tex` reporta apenas 2 modelos (`ResNet50 (Clean)` e `ConvNeXt (Clean)`), cita "Euclidean space" (falso — a métrica é **cosseno**), afirma Silhouette positivo em Genus (`+0.015`, `+0.022`) e Order (`+0.085`, `+0.098`) (falso — **todos os 15 valores por amostra são negativos**), reporta KNN Species de `82.15%` / `85.30%` (falso — reais são **`52.02%` / `62.51–62.90%`**), lista `2.702` gêneros e `185` ordens (falso — reais no mapeamento ICTV são **`2.320` gêneros** e **`68` ordens**), e omite completamente `ResNet50_F`, `ConvNeXt_T`, `ConvNeXt_F` e o Linear Probing.

---

## 12. Limitações metodológicas

1. **KNN transdutivo sobre fragmentos sem separação por genoma (Notas 09, 10, 24):** O split 80/20 elimina auto-vizinhos (`overlap = 0`), mas não impede fragmentos do mesmo genoma ou complementos reversos entre referência e consulta (`genome_independence = "unknown"`).
2. **Subamostragem e cobertura taxonômica:** O mapeamento estrito ICTV retém `7.746/13.683` espécies em Genus e `4.583/13.683` em Order; o filtro `min_children = 3` em correlações reduz para `582` gêneros e `46` ordens.
3. **Projeções UMAP independentes:** Coordenadas e distâncias em 2D não são comparáveis entre modelos; uso estritamente qualitativo.
4. **Fatores de confusão entre arquiteturas e treinamento (Nota 58):** Diferenças em KNN, Silhouette e Linear Probe refletem configurações treinadas completas (orçamentos de épocas, regularização, dropout, fine-tuning), não efeito causal isolado da arquitetura.

---

## 13. Estado das notas de revisão

| Nota | Demanda original | Evidência atual | Estado | Ação restante |
|---|---|---|---|---|
| **21** | Citar artigo original do UMAP | `mcinnes2018umap` presente em `paper/references.bib` | Resolvida por adequação textual | Citar no texto |
| **22** | Métricas complementares de clustering | Inexistentes (sem Davies–Bouldin/Calinski–Harabasz) | Resolvida por adequação textual | Remover menção genérica |
| **23** | Pertinência de `zheng2024evaluating` | Ausente do `.bib`; estudo não supervisionado | Resolvida por adequação textual | Omitir ou enquadrar como analogia |
| **24** | Independência referência/consulta KNN | `genome_independence = "unknown"` (sem accessions) | Resolvida por adequação textual | Declarar limitação estrutural |
| **25** | Representatividade da amostra Silhouette | `c09-sil-20261220T152802` (`06c`): 100% cobertura, 0 singletons + sensibilidade vs 50k aleatório | **Resolvida experimentalmente** | Incorporar Tabela 5 estratificada + suplementar de sensibilidade |
| **26** | Redundância da justificativa UMAP | Já limpa na v2 | Resolvida por adequação textual | Manter aviso único |
| **36** | Intervalos de correlação (`0.8496`) e nº de gêneros (`2.321` vs `2.702` vs `582`) | Reconciliado em C09 (`2.320` mapeados, `582` com $\ge 3$ filhos) e histórico (`0.849636`, `2.321`) | **Resolvida experimentalmente** / Decisão coautores (`min_children=3` vs `1`) | Explicar mapeamento ICTV e `min_children` no texto |
| **37** | Pearson $r$ vs Spearman $\rho$ | Ambos calculados em C09 e histórico | **Resolvida experimentalmente** | Reportar ambos na Tabela 6 |
| **52** | Comparação KNN vs cabeça classificadora | Linear Probe C09 (`nb06` Cell 6): ConvNeXt `87.4–87.7%` vs cabeça `58.8–61.5%`; ResNet50 `69.9%` vs `84.9%` | **Resolvida experimentalmente** | Incorporar Linear Probe e qualificar Nota 58 |

---

## 14. Evidências ainda faltantes

1. **Sincronização local (Git) dos artefatos remotos de `c09-20261122T165714316366` e `n06b-20261123T112604247141`:** Os resultados já foram executados e estão preservados nas saídas de `06_ictv_latent_space_and_hierarchy.ipynb` e `06b_latent_visualizations.ipynb`, mas os CSVs/JSONs/PNGs (`table5_latent_clustering_metrics.csv`, `table6_taxonomic_rank_correlations.csv`, `linear_probe_audit.csv`, `linear_probe_selection.json`, `umap_comparison.png`) ainda residem no servidor remoto, mantendo `T5`, `T6` e `F2` vazios em `configs/publication_c06.yaml`. *(Indispensável para fechar C06; custo computacional zero — apenas `git add -f` + `push` no servidor remoto.)*
2. **p-valores / ICs das correlações hierárquicas e Top-5/época selecionada do Linear Probe:** Recuperáveis a custo ~zero a partir dos arquivos já existentes no servidor remoto (`linear_probe_selection.json` e `knn_neighbors_*.parquet`). *(Opcional.)*
3. **Linear Probing em Genus e Order:** Não executado (`IMPLEMENTED_NOT_RUN`; apenas Species foi executado). *(Opcional — Species já responde integralmente à Nota 52.)*

---

## 15. Síntese científica crítica e organização recomendada

### Observações diretamente sustentadas pelos dados
- **Alta consistência local coexiste com sobreposição global:** Todos os 15 Silhouette médios por amostra são negativos (`-0.184` a `-0.004`), com `63.2%` a `96.8%` dos clusters apresentando Silhouette negativo, mas a acurácia local 5-NN atinge `62.5–62.9%` (Species), `72.8–75.5%` (Genus) e `87.7–90.5%` (Order) em ConvNeXt.
- **ConvNeXt domina todas as métricas de geometria latente:** Supera ResNet50 no KNN (`+9` a `+18` pp), no Silhouette (`-0.036` vs `-0.182` em Species; menos sobreposição global, invariante à amostragem estratificada vs. aleatória) e no Linear Probing (`87.4–87.7%` vs `69.9%`).
- **A informação taxonômica nas representações ConvNeXt é altamente separável linearmente (neste split):** Um classificador linear treinado sobre embeddings congelados eleva ConvNeXt em `+25.8` a `+28.8` pp acima de sua cabeça nativa (`58.8–61.5%` $\to$ `87.4–87.7%`), e eleva `ResNet50_F` em `+37.05` pp (`32.86%` $\to$ `69.91%`), enquanto `ResNet50` limpo cai `-15.00` pp (`84.88%` $\to$ `69.88%`).
- **As três variantes ConvNeXt exibem geometrias latentes muito próximas em Species** (KNN `62.51–62.90%`, Linear Probe `87.36–87.73%`, Silhouette `-0.047` a `-0.036`), apesar das diferenças de treinamento e robustez.
- **A resolução taxonômica eleva monotonicamente KNN e aproxima Silhouette de zero** de Species → Genus → Order em todos os 5 modelos.

### Interpretações plausíveis e hipóteses (não provadas causalmente)
- O salto de `+26` a `+29` pp do Linear Probe em ConvNeXt é compatível com um descompasso de otimização/regularização da cabeça classificadora nativa sob o cronograma histórico de treinamento, e não necessariamente com incapacidade representacional do backbone.
- Contudo, a queda de `-15.0` pp do Linear Probe em `ResNet50` limpo mostra que o desempenho do probe também depende do seu orçamento fixo de 10 épocas, e a alta separabilidade linear absoluta (`87.7%`) ocorre sobre um split com `95.94%` de sobreposição exata de fragmentos.
