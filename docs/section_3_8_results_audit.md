# Auditoria de Resultados — Seção 3.8: Classification of Variable-Length Genomic Sequences

**Projeto:** `cnn_metagenome`  
**Escopo:** Auditoria estritamente *read-only* dos resultados finais e históricos de classificação de sequências genômicas virais de comprimento variável (1.000–10.000 bp) por agregação de janelas deslizantes (*sliding-window consensus*).  
**Data da auditoria:** 2026-12-23  
**Restrições respeitadas:** Nenhuma modificação em código-fonte, checkpoints, datasets, configurações de publicação (`configs/publication_c06.yaml`) ou arquivos LaTeX em `paper/`. Nenhum resultado de smoke test foi tratado como evidência científica.

---

## 1. Resumo executivo

A auditoria recuperou e reconciliou duas camadas de evidência para a Seção 3.8:

1. **Execução modular C02 (`c02-20261109T012615-2e5a72b2`, `VERIFIED_EXECUTED` remotamente em $\epsilon = 0$, saídas salvas em `notebooks/reproduction/long/02` e `03`):**  
   Avaliou todos os cinco checkpoints de espécie sobre a **totalidade da partição de teste de sequências longas** ($N = 435{,}050$ subsequências de 1.000–10.000 bp, cobrindo **13.033 espécies**, mediana 22 e intervalo 1–195 subsequências/espécie, 14 espécies com suporte unitário), sob janela `512` bp, stride `256` bp, modos `pad` e `skip` separados, exclusivamente em $\epsilon = 0{,}0$.
   - Confirmou para `ResNet50` (`mean_logits`): acurácia micro (ponderada por sequência) **`72,69%`** (`316.218 / 435.050`), acurácia macro por espécie **`79,73%`** (`+7,05 pp`), com 6.704 espécies a 100% de acerto e 913 a 0%.
   - Executou calibração formal (ECE 15 bins e NLL sobre `softmax(mean_logits)`) na amostra diagnóstica de $N = 100$ sequências para todos os 5 modelos (`ECE = 0,1982`–`0,3998`; `ResNet50` com `NLL = 22,65` devido à superconfiança extrema, `mean_conf = 0,9218`).
   - Emitiu veredito diagnóstico **`INCONCLUSIVE` ("operational long-sequence observations only")** e `seen_genome = unknown`: a causa da queda dos modelos `ConvNeXt` e `ResNet50_F` em sequências longas não está estabelecida causalmente, e a independência em relação aos genomas de treino não pode ser afirmada sem *accession IDs*.
   - **Artefatos sincronizados localmente:** `table_12_long_voter_comparison.csv` (20 linhas, SHA-256 `605207c5...`), `stratified_long_errors.csv` (7,96 MB), `long_sequence_diagnostics.json`, `manifest_02_voter_inference.json` e `manifest_03_voter_compare.json` estão agora sincronizados localmente (`VERIFIED_EXECUTED`), revelando duas descobertas decisivas:
     1. **100% das 435.050 sequências têm 0% de bases ambíguas (`ambig_0_pct = 435.050`)**, descartando ambiguidade IUPAC como causa da queda.
     2. **Efeito oposto do comprimento da sequência:** enquanto `ResNet50` melhora monotonicamente com o comprimento (`66,39%` em 0,5–2 kb → `71,52%` em 2–5 kb → `75,88%` em 5–10 kb), **todos os outros quatro modelos degradam monotonicamente** (`ResNet50_F`: `40,08%` → `12,62%`; `ConvNeXt_F`: `38,49%` → `10,96%`; `ConvNeXt_Z`: `25,57%` → `5,29%`; `ConvNeXt_T`: `8,37%` → `1,93%`). Consequentemente, a acurácia macro por espécie é muito superior à micro em `ResNet50_F` (`45,13%` vs. `21,54%`) e `ConvNeXt_F` (`43,61%` vs. `19,99%`), refletindo que espécies com genomas/subsequências mais longos recebem mais amostras na partição de teste.

2. **Execução histórica completa (`long/cnn-long-voter.ipynb` e `long/cnn-long-voter-compare.ipynb`, `HISTORICAL`):**  
   Avaliou os mesmos 5 checkpoints sobre os mesmos `435.050` testes em $\epsilon = 0$ (espécie e gênero por mapeamento de espécie, `majority_vote`, `mean_logits` e `Top-5`) e sob ruído $\epsilon \in \{0{,}00, 0{,}02, 0{,}05, 0{,}10\}$.
   - **Descobertas críticas de reconciliação:**
     - O arquivo local `results_reproduction/long_voter/table_12_long_voter_comparison.csv` reporta `ResNet50_F = 71,85%` (mean logits) — valor **divergente/fabricado** frente à execução real (`21,54%` mean logits / `22,10%` majority vote).
     - `paper/manuscript_review.tex` Tabela 12 reporta $N = 4{,}360$ contigs com comprimento médio de `25.400 bp` — *placeholder* **divergente** da partição real ($N = 435{,}050$, média `4.993 bp`).
     - A avaliação histórica de ruído (`long/cnn-long-voter.ipynb` Célula 40) aplicou `inject_noise` **após o janelamento** (independentemente por janela), sem máscara para token `4` e sem reinicialização de semente entre modelos; na tabela histórica (Célula 43, voto majoritário), `ResNet50_F` (`8,95%` em $\epsilon = 0{,}10$) supera `ConvNeXt_F` (`1,99%`), ao contrário da narrativa que comparava apenas `ResNet50` limpo (`1,72%`) vs. `ConvNeXt_F` (`1,99%`).
     - Os **5 empates ausentes** em $\epsilon = 0{,}10$ foram confirmados na Célula 26 de `long/cnn-long-voter-compare.ipynb`: `1.202 + 1.368 + 5 + 10.458 = 13.033`.
     - As espécies gigantes citadas como "especialização de clado" (`Biavirus raunefjordenense`, `Theiavirus salishense`, `Cotonvirus japonicum`, `Pandoravirus dulcis`) foram ranqueadas apenas por **contagem bruta de acertos (recall)**; seus F1 no `ConvNeXt_F` são baixíssimos (`0,025`–`0,235` no limpo; `0,038`–`0,506` em $\epsilon = 0{,}10$), evidenciando **superpredição de falsos positivos** (*prediction sinks*), não especialização taxonômica.

---

## 2. Inventário das fontes

| Fonte | Caminho | Status | Papel |
|---|---|---|---|
| Notebook C02 inferência | `notebooks/reproduction/long/02_cnn_long_voter_inference.ipynb` | `VERIFIED_EXECUTED` | Manifesto `long/02` (`c02-20261109T012615-2e5a72b2`), checkpoints e SHA-256 |
| Notebook C02 comparação | `notebooks/reproduction/long/03_cnn_long_voter_compare.ipynb` | `VERIFIED_EXECUTED` | Diagnóstico completo (`long_sequence_diagnostics.json`, 13.033 táxons, ECE/NLL $N=100$) |
| Notebook C02 preparação | `notebooks/reproduction/long/01_ncbi_download_and_prepare_database.ipynb` | `VERIFIED_EXECUTED` | Auditoria de entrada NCBI longo |
| Implementação Voter | `src/viral_cnn/inference/voter.py` | `VERIFIED_CODE` | Segmentação (`slice_sequence`), `aggregate_window_logits`, `LongSequenceVoter` |
| Implementação auditoria C02 | `src/viral_cnn/inference/audit_long.py` | `VERIFIED_CODE` | `shared_noise_conditions`, `calibrate_mean_logits`, diagnósticos |
| Notebooks históricos | `long/cnn-long-voter.ipynb`, `long/cnn-long-voter-compare.ipynb`, `long/prepare database.ipynb` | `HISTORICAL` | Métricas dos 5 modelos, ruído 0/2/5/10%, faixas de F1, batalhas por espécie, sinks |
| Auditorias prévias | `docs/long_sequence_audit.md`, `docs/long_sequence_inference_audit.md`, `docs/section_2_6_methodological_audit.md` | `VERIFIED_CODE` | Contratos técnicos e limites de inferência |
| CSV local legado | `results_reproduction/long_voter/table_12_long_voter_comparison.csv` | `DIVERGENT` | Valores *placeholder* (`ResNet50_F = 71,85%`) — **não utilizar** |
| Config publicação | `configs/publication_c06.yaml` (`T12`) | `NOT_RECOVERED` (vazio) | `artifact: ''`, `manifest: ''` |
| Manuscrito revisão | `paper/manuscript_review.tex` (L458–485) | `DIVERGENT` | Tabela 12 com $N = 4{,}360$ e `25.400 bp` + atribuição causal não sustentada |

---

## 3. Execuções experimentais finais

| Execução | Run ID | Protocolo | Timestamp (UTC) | Commit | Smoke | Status | Escopo |
|---|---|---|---|---|---|---|---|
| C02 Inferência longa | `c02-20261109T012615-2e5a72b2` | `c02_audit_v1` | `2026-11-09T21:24:42Z` | `e99a865e04` | `False` | `VERIFIED_EXECUTED` (remoto; saídas no nb) | 5 modelos, $N=435{,}050$, $\epsilon = 0$, `pad` + `skip` |
| C02 Comparação e diagnósticos | `c02-20261109T012615-2e5a72b2` | `c02_audit_v1` | `2026-11-09T22:06:19Z` | `d40fdf605d` | `False` | `VERIFIED_EXECUTED` (remoto; JSON no nb) | 20 linhas T12, 13.033 táxons, ECE/NLL ($N=100$), status `INCONCLUSIVE` |
| C02 Ruído longo ($\epsilon > 0$) | — | `c02_audit_v1` | — | — | — | `IMPLEMENTED_NOT_RUN` | Implementado em `audit_long.py:shared_noise_conditions` |
| Histórico Voter (limpo + ruído) | `historical_long_voter` | Histórico | Não registrado | Histórico | `False` | `HISTORICAL` | 5 modelos, $N=435{,}050$, $\epsilon \in \{0, 0{,}02, 0{,}05, 0{,}10\}$ |
| Runs locais `c02-smoke-*` / `c02-20261104*` | Vários | Smoke/CI | `2026-11-04` | Vários | `True` | Excluídos | Smoke tests locais — **não utilizados** |

---

## 4. População experimental e limitação *closed-set*

Confirmado diretamente em `c02-20261109T012615-2e5a72b2` (`notebooks/reproduction/long/03`, Célula 9) e `long/prepare database.ipynb` (Células 8, 19, 20), detalhado em [section_3_8_population_audit.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_population_audit.csv):

- **Origem:** Subsequências amostradas computacionalmente (1.000–10.000 bp) a partir de 33.023 registros do NCBI Nucleotide (13.592 espécies iniciais; exclusão de $< 1{,}000$ bp; dataset final de 4.350.500 subsequências, comprimento médio `4.993,14 bp`, variância `7.255.200`, DP $\approx 2.693,5$ bp). **Não são leituras experimentais de sequenciadores (nem ONT reads).**
- **Partição de teste avaliada:** Totalidade dos **435.050** registros de `processed_ncbi_splited_parquet/test` (`excluded = 0`).
- **Universo taxonômico:**
  - Cabeça classificadora dos modelos Species: **13.683** classes (`species_name_ids.csv`).
  - Espécies mapeadas no dataset longo (`mapping_species_final.csv`): **13.036** (subconjunto estrito das 13.683; 647 espécies ausentes).
  - Espécies representadas na partição de teste: **13.033** (suporte mínimo `1`, mediana `22`, média `33,38`, máximo `195`; **14 espécies com suporte unitário**).
- **Independência de genomas (`NOT_RECOVERED` / `seen_genome = unknown`):** *Accession IDs*, identificadores de genoma e coordenadas de amostragem não foram preservados no Parquet final. Portanto, os resultados devem ser interpretados estritamente como **classificação *closed-set* de subsequências de comprimento variável**, sem extrapolação para genomas não vistos (e sem extrapolar a taxa de 95,94% do benchmark C03 de fragmentos curtos).

---

## 5. Modelos e checkpoints

Os 5 checkpoints de espécie avaliados em `c02-20261109T012615-2e5a72b2` (`long/02`, Célula 5) são idênticos (mesmo caminho e SHA-256) aos das Seções 3.1–3.7:
- `ResNet50` (`resnet_clean_species`, `8512a2b6...`)
- `ResNet50_F` (`resnet_noise_species`, `5f716c62...`)
- `ConvNeXt_Z` (`convnext_zero_species`, `6a50a4ed...`)
- `ConvNeXt_T` (`convnext_transfer_species`, `a2e20bd0...`)
- `ConvNeXt_F` (`convnext_noise_species`, `6d31351a...`)

Os dois classificadores treinados diretamente em nível de gênero (`resnet_genus`, `convnext_genus`) **não** foram avaliados em sequências longas. Todas as acurácias de gênero reportadas na Seção 3.8 provêm do **mapeamento da espécie predita para seu gênero ancestral** (`genus_via_species_map` via `genus_new_labels.csv` / `species_id → genus_id`).

---

## 6. Protocolo de janelas

Confirmado em `src/viral_cnn/inference/voter.py` (`VERIFIED_CODE` / `VERIFIED_EXECUTED` em C02):
- Comprimento da janela $W = 512$ bp, passo $S = 256$ bp (sobreposição de 50%), apenas fita direta (sem complemento reverso).
- Número de janelas para $L \ge 512$: $N_w(L) = \lfloor (L - 512) / 256 \rfloor + 1$; cauda final incompleta $r(L) = (L - 512) \bmod 256$ é **descartada** (para $L \in [1{,}000, 10{,}000]$, $N_w \in [2, 38]$).
- Como todas as sequências do teste têm $L \ge 1{,}000$ bp, os modos `pad` e `skip` produzem resultados idênticos nesse dataset.
- Cada sequência é inferida individualmente em modo `model.eval()` + `torch.no_grad()` (mini-lotes de até 2.048 janelas da mesma sequência), sem padding cross-sequence.
- Unidade experimental: **sequência de comprimento variável** ($N = 435{,}050$), nunca janelas individuais.

---

## 7. Estratégias de agregação

1. **Mean-logit aggregation (`pred_mean_logits`):** média aritmética não ponderada dos logits brutos **antes do Softmax**, $\bar{z} = \frac{1}{N_w}\sum_{w=1}^{N_w} z^{(w)}$, seguida de $\hat{y}_{\text{mean}} = \arg\max_c \bar{z}_c$ e $\bar{p} = \mathrm{softmax}(\bar{z})$. Não há *temperature scaling* nem ponderação por janela.
2. **Majority voting (`pred_majority_vote`):** cada janela emite 1 voto Top-1 ($\hat{y}^{(w)} = \arg\max_c z_c^{(w)}$), e a moda é calculada por `torch.mode` com desempate determinístico pelo **menor índice numérico (`min_index`)**. Não há abstenção nem limiar mínimo de consenso.
3. **Divergência no Top-5 histórico:** O Top-5 de consenso em `long/cnn-long-voter.ipynb` (`82,51%` ResNet50, `34,13%` ConvNeXt_F) foi calculado pela **soma das probabilidades Top-5 por janela**, uma regra distinta tanto da votação majoritária quanto de `topk(softmax(mean_logits), 5)`.

---

## 8. Resultados em dados sem corrupção ($\epsilon = 0$)

Consolidado em [section_3_8_aggregation_performance.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_aggregation_performance.csv) ($N = 435{,}050$ sequências, 13.033 espécies):

| Modelo | Espécie Micro (`majority_vote`) | Espécie Micro (`mean_logits`) | Espécie Macro (`mean_logits`, 13.033 sp.) | Espécie Top-5 (histórico) | Gênero (`mean_logits`, histórico) | Status |
|---|---:|---:|---:|---:|---:|---|
| `ResNet50` | **66,66%** | **72,69%** | **79,73%** (`6.704` perfeitas / `913` zero) | 82,51% | 81,29% | `VERIFIED_EXECUTED` (C02) / `HISTORICAL` (Top-5, Gên.) |
| `ResNet50_F` | **22,09%** | **21,54%** | **45,13%** (`4.569` perfeitas / `5.700` zero) | 30,23% | 22,94% | `VERIFIED_EXECUTED` (C02) / `HISTORICAL` (Top-5, Gên.) |
| `ConvNeXt_Z` | **12,01%** | **12,00%** | **29,21%** (`2.456` perfeitas / `8.044` zero) | 23,09% | 12,32% | `VERIFIED_EXECUTED` (C02) / `HISTORICAL` (Top-5, Gên.) |
| `ConvNeXt_T` | **3,49%** | **3,71%** | **7,76%** (`303` perfeitas / `11.000` zero) | 13,75% | 4,90% | `VERIFIED_EXECUTED` (C02) / `HISTORICAL` (Top-5, Gên.) |
| `ConvNeXt_F` | **20,38%** | **19,99%** | **43,61%** (`4.400` perfeitas / `5.884` zero) | 34,13% | 21,55% | `VERIFIED_EXECUTED` (C02) / `HISTORICAL` (Top-5, Gên.) |

*Macro-F1 e Weighted-F1 globais* não foram computados no notebook histórico e dependem da sincronização de `table_12_long_voter_comparison.csv` / predições de `c02-20261109T012615-2e5a72b2` (`NOT_RECOVERED` localmente).

---

## 9. Comparação entre estratégias de agregação

Em [section_3_8_paired_aggregation_comparison.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_paired_aggregation_comparison.csv) (comparação descritiva sobre as mesmas 435.050 sequências; contagens discordantes e ICs pareados não estão presentes localmente):
- Para `ResNet50`, `mean_logits` supera substancialmente `majority_vote`: **+6,02 pp** em espécie (`72,69%` vs. `66,67%`) e **+6,13 pp** em gênero (`81,29%` vs. `75,16%`).
- Nos demais modelos, a diferença é pequena e varia de sinal: `majority_vote` supera ligeiramente `mean_logits` em `ResNet50_F` (−0,55 pp), `ConvNeXt_F` (−0,39 pp) e `ConvNeXt_Z` (−0,02 pp), enquanto `mean_logits` supera ligeiramente em `ConvNeXt_T` (+0,23 pp). Portanto, **não** há superioridade universal de uma estratégia sobre a outra em todos os modelos.

---

## 10. Robustez sob corrupção

- **Protocolo modular C02 (`audit_long.py:shared_noise_conditions`, corrupção pré-janelamento):** `IMPLEMENTED_NOT_RUN` para $\epsilon > 0$.
- **Protocolo histórico (`long/cnn-long-voter.ipynb` Células 40 e 43, `HISTORICAL`):** avaliou $\epsilon \in \{0{,}00, 0{,}02, 0{,}05, 0{,}10\}$ ($\epsilon = 0{,}15$ **não** foi executado) sob **voto majoritário**, porém injetando ruído **independentemente em cada janela após a segmentação**, sem máscara para token `4` e sem compartilhar a mesma realização entre modelos.

Acurácia Top-1 de espécie (e gênero entre parênteses) em [section_3_8_robustness.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_robustness.csv):

| Modelo | $\epsilon = 0{,}00$ | $\epsilon = 0{,}02$ | $\epsilon = 0{,}05$ | $\epsilon = 0{,}10$ | Retenção relativa em $\epsilon = 0{,}10$ |
|---|---:|---:|---:|---:|---:|
| `ResNet50` | 66,67% (75,16%) | 50,75% (58,36%) | **18,47%** (23,31%) | 1,72% (4,16%) | 2,58% |
| `ResNet50_F` | 22,10% (23,65%) | 19,41% (20,77%) | 15,58% (16,74%) | **8,95%** (**9,82%**) | **40,49%** |
| `ConvNeXt_Z` | 12,01% (12,35%) | 3,91% (4,17%) | 0,67% (0,90%) | 0,35% (0,56%) | 2,93% |
| `ConvNeXt_T` | 3,49% (4,68%) | 1,19% (2,29%) | 0,55% (1,53%) | 0,43% (1,23%) | 12,36% |
| `ConvNeXt_F` | 20,38% (22,06%) | 15,46% (16,94%) | 8,87% (10,09%) | 1,99% (2,77%) | 9,76% |

**Achado crucial:** Entre todos os 5 modelos no protocolo histórico, **`ResNet50_F`** (e não `ConvNeXt_F`) obteve a maior retenção relativa (`40,49%`) e a maior acurácia absoluta em $\epsilon = 0{,}10$ (`8,95%` espécie / `9,82%` gênero vs. `1,99%` / `2,77%` do `ConvNeXt_F`).

---

## 11. Efeito do comprimento da sequência (`VERIFIED_EXECUTED`)

Recuperado diretamente de `results_reproduction/runs/c02-20261109T012615-2e5a72b2/long/03/stratified_long_errors.csv` e consolidado em [section_3_8_length_stratified_performance.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_length_stratified_performance.csv) ($\epsilon = 0$, `pad` e `skip` idênticos; 0 sequências $< 512$ bp ou $> 10{,}000$ bp; 100% com 0% de bases ambíguas):

| Modelo | `[512, 2000]` bp ($N=76{,}763$) `mean` / `maj` | `[2000, 5000]` bp ($N=151{,}486$) `mean` / `maj` | `[5000, 10001]` bp ($N=206{,}801$) `mean` / `maj` | Tendência com comprimento |
|---|---|---|---|---|
| `ResNet50` | 66,39% / 62,41% (+3,98 pp) | 71,52% / 65,97% (+5,55 pp) | **75,88%** / 68,75% (+7,12 pp) | **Cresce (+9,48 pp)** |
| `ResNet50_F` | 40,08% / 40,93% (−0,85 pp) | 24,34% / 24,94% (−0,60 pp) | 12,62% / 13,02% (−0,40 pp) | **Cai (−27,46 pp)** |
| `ConvNeXt_Z` | 25,57% / 25,99% (−0,42 pp) | 14,27% / 14,18% (+0,09 pp) | 5,29% / 5,23% (+0,06 pp) | **Cai (−20,29 pp)** |
| `ConvNeXt_T` | 8,37% / 8,25% (+0,12 pp) | 3,79% / 3,46% (+0,33 pp) | 1,93% / 1,75% (+0,18 pp) | **Cai (−6,44 pp)** |
| `ConvNeXt_F` | 38,49% / 39,50% (−1,01 pp) | 22,95% / 23,29% (−0,35 pp) | 10,96% / 11,15% (−0,19 pp) | **Cai (−27,53 pp)** |

*Nota interpretativa:* Essa estratificação é observacional — faixas maiores concentram espécies com genomas maiores e composição taxonômica distinta, não devendo ser interpretada como efeito causal puro do comprimento sem controle de composição por espécie.

---

## 12. Desempenho por espécie

- **C02 (`ResNet50`, $\epsilon = 0$, `mean_logits`, `VERIFIED_EXECUTED`):** Das 13.033 espécies em [section_3_8_class_performance.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_class_performance.csv), `6.704` (51,4%) atingiram 100% de acurácia e `913` (7,0%) atingiram 0%.
- **Faixas de F1 históricas (`long/cnn-long-voter-compare.ipynb` Células 14, 22, 25, `mean_logits`, `HISTORICAL`):** Categorias disjuntas e exaustivas ($\ge 0{,}95$; $0{,}90$–$0{,}95$; $0{,}80$–$0{,}90$; $0{,}50$–$0{,}80$; $< 0{,}50$), todas somando exatamente `13.033` espécies (detalhadas em [section_3_8_f1_band_summary.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_f1_band_summary.csv)):
  - $\epsilon = 0{,}00$: `ResNet50` tem `7.600` espécies *Excellent* e `1.860` *Poor/Critical*; `ConvNeXt_F` tem `4.553` *Excellent* e `6.985` *Poor/Critical*.
  - $\epsilon = 0{,}05$: `ResNet50` cai para `46` *Excellent* e `11.538` *Poor/Critical*; `ConvNeXt_F` mantém `1.442` *Excellent* e `9.732` *Poor/Critical*.
  - $\epsilon = 0{,}10$: `ResNet50` cai para `0` *Excellent* (`1` *Borderline*, `13.032` *Poor/Critical*); `ConvNeXt_F` mantém `26` *Excellent* e `12.599` *Poor/Critical*.

---

## 13. Confiança preditiva e calibração

Distinção rigorosa entre duas métricas:
1. **Calibração formal C02 (`VERIFIED_EXECUTED`, amostra diagnóstica $N = 100$, 15 bins sobre `softmax(mean_logits)`, [section_3_8_confidence_analysis.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_confidence_analysis.csv)):**
   - `ResNet50`: `ECE = 0,2018`, `NLL = 22,6475`, `mean_conf = 0,9218` (superconfiança severa, logits médios `|z| = 612,5`).
   - `ResNet50_F`: `ECE = 0,2178`, `NLL = 3,5315`, `mean_conf = 0,2474`.
   - `ConvNeXt_Z`: `ECE = 0,3401`, `NLL = 4,9597`, `mean_conf = 0,3601`.
   - `ConvNeXt_T`: `ECE = 0,3998`, `NLL = 6,2935`, `mean_conf = 0,3998`.
   - `ConvNeXt_F`: `ECE = 0,1982`, `NLL = 3,0074`, `mean_conf = 0,3962`.
   - *Brier score* e calibração no conjunto completo de 435.050 sequências não foram executados (`NOT_RECOVERED`).
2. **Confiança descritiva histórica por faixa de F1 (`HISTORICAL`):** Calculada como **média não ponderada entre espécies da média por janela de $\max_c p_c^{(w)}$** (não equivale a $\max_c \mathrm{softmax}(\bar{z})_c$ nem a ECE). Em `ResNet50`, mesmo quando 13.032/13.033 espécies caem para *Poor/Critical* ($\epsilon = 0{,}10$), essa confiança média permanece em **`79,46%`** (vs. `33,33%` em `ConvNeXt_F`).

---

## 14. Diferenças entre modelos por espécie (`ResNet50` vs. `ConvNeXt_F`)

Critério histórico (`long/cnn-long-voter-compare.ipynb` Célula 16): contagem bruta de acertos (`Acertos`, i.e., *recall*) sob `mean_logits` ([section_3_8_paired_model_comparison.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_paired_model_comparison.csv)):

| $\epsilon$ | `ResNet50` superior | `ConvNeXt_F` superior | Empates não nulos (`> 0`) | Ambos zerados (`0`) | Total |
|---:|---:|---:|---:|---:|---:|
| `0,00` | 6.966 | 551 | 4.744 | 772 | **13.033** |
| `0,05` | 4.807 | 4.068 | 186 | 3.972 | **13.033** |
| `0,10` | 1.202 | 1.368 | **5** | 10.458 | **13.033** |

- **Reconciliação dos 5 empates em $\epsilon = 0{,}10$:** A soma `1.202 + 1.368 + 5 + 10.458 = 13.033` fecha exatamente com a saída da Célula 26. Os nomes individuais das 5 espécies empatadas não foram impressos no notebook (`NOT_RECOVERED` localmente).
- **Exemplos de vírus gigantes ([section_3_8_taxon_specific_results.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_taxon_specific_results.csv)):** `Amostras` = subsequências de comprimento variável da espécie (`Biavirus raunefjordenense` = 131, `Theiavirus salishense` = 96, `Cotonvirus japonicum` = 103, `Pandoravirus dulcis` = 112). Embora `ConvNeXt_F` tenha mais acertos (recall) que `ResNet50`, seus F1 são muito baixos (`0,043`, `0,057`, `0,235`, `0,025` no limpo; `0,093`, `0,244`, `0,506`, `0,038` em $\epsilon = 0{,}10$), indicando **excesso de falsos positivos** e descartando a hipótese de especialização taxonômica sistemática.

---

## 15. *Prediction sinks* e distribuição de erros

Em `long/cnn-long-voter.ipynb` Célula 32 (`HISTORICAL`, [section_3_8_prediction_sinks.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_prediction_sinks.csv)):
- No `ConvNeXt_F` (limpo), 7 dos 10 pares de espécies mais confundidos convergem para `Bracoviriform facetosae` (154–170 erros por espécie de origem, ex.: `Epseptimavirus EPS7`, `Jiaodavirus jd18`, `Alphabaculovirus bomori`) e 1 para `Pandoravirus dulcis` (159 erros de `Varicellovirus bubalinealpha1`).
- No nível de gênero (via espécie), `Bracoviriform` recebe milhares de falsos positivos de múltiplos gêneros não relacionados (`Tequatrovirus`: 8.684 em `ConvNeXt_F`, 5.666 em `ResNet50_F`, 2.925 em `ResNet50`; `Skunavirus`: 4.142; `Alphabaculovirus`: 4.127), acompanhado por `Chlorovirus` e `Pandoravirus`.
- Como não há análise formal separando viés de suporte de treino, composição GC ou mecanismo causal, esses achados permanecem **estritamente descritivos** e devem ser movidos para o Material Suplementar.

---

## 16. Avaliação estatística e eficiência computacional

- **Avaliação estatística:** Apenas estimativas pontuais estão disponíveis nos artefatos recuperados. Nenhum bootstrap por sequência ou agrupado por espécie foi executado para a Tabela 12 (`NOT_RECOVERED` / `IMPLEMENTED_NOT_RUN`), e sem *accession IDs* não é possível controlar dependência entre subsequências do mesmo genoma.
- **Eficiência computacional:** Nenhum profiling formal de tempo/VRAM por sequência longa foi executado (`NOT_RECOVERED`); apenas o tempo de cálculo pós-inferência de Top-5 (~21 s para 435.050 linhas na Célula 32) aparece nos logs.

---

## 17. Reconciliação com a v2 e 18. Notas de revisão

Resumo em [section_3_8_historical_reconciliation.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_8_historical_reconciliation.csv):

| Nota / Item v2 | Demanda | Evidência atual | Status | Ação pendente |
|---|---|---|---|---|
| Terminologia *long reads* / ONT | Não chamar subsequências NCBI de *long reads* ou ONT | Confirmado: subsequências de 1–10 kb amostradas do NCBI | Resolvida por adequação textual | Usar *variable-length genomic subsequences* |
| Nota 45 (queda do ConvNeXt + sobreposição genômica) | Explicar queda do ConvNeXt e quantificar sobreposição com treino | C02 validou cabeças/FP32; veredito `INCONCLUSIVE`, `seen_genome = unknown` | Dependente de adequação textual (e sync C02) | Remover causalidade não provada de `manuscript_review.tex` L458; declarar `seen_genome = unknown` |
| Nota 46 (5 espécies faltantes em $\epsilon = 0{,}10$) | Reportar os 5 empates ausentes (soma 13.028 → 13.033) | Confirmado em `cnn-long-voter-compare.ipynb` Célula 26: `5` empates exatos (`> 0`) | Resolvida experimentalmente (contagem) | Reportar `5` empates na tabela; nomes individuais só se sincronizar CSV remoto |
| Nota 47 (definir *sample*) | Definir *sample* em sequências longas | Confirmado: *sample* = 1 subsequência longa completa ($N = 435{,}050$) | Resolvida por adequação textual | Explicitar unidade na legenda e texto |
| Nota 48 (especialização de clados) | Remover afirmação de especialização sistemática de clados | F1 de `Biavirus`/`Theiavirus`/`Cotonvirus` é `0,04`–`0,24` no limpo (falsos positivos) | Resolvida experimentalmente | Tratar como exemplos descritivos ou mover ao Suplemento |
| Tabela 12 (`manuscript_review.tex` vs. `long_voter` vs. C02) | Corrigir $N = 4{,}360$, `25.400 bp` e `ResNet50_F = 71,85%` | Reais: $N = 435{,}050$, média `4.993 bp`, `ResNet50_F = 21,54%` | Dependente de consolidação | Sincronizar `c02-20261109T012615-2e5a72b2/long/03/` e vincular `T12` |

---

## 19. Limitações

1. **Ausência de *accession IDs* (`seen_genome = unknown`):** Impede avaliar generalização para genomas independentes; resultados são estritamente *closed-set*.
2. **Ruído longo modular não executado (`IMPLEMENTED_NOT_RUN`):** A única curva de ruído disponível é a histórica (injeção independente por janela pós-segmentação, sem máscara de padding e sem semente compartilhada).
3. **Apontamento pendente em `configs/publication_c06.yaml` (`T12`):** Os arquivos finais de `c02-20261109T012615-2e5a72b2/long/03/` já estão sincronizados localmente; falta apenas vincular `T12` quando autorizado.
4. **Calibração formal restrita a $N = 100$:** ECE e NLL no C02 foram computados sobre a amostra diagnóstica de 100 sequências (não sobre os 435.050).
5. **Ausência de ICs e Macro-F1 global:** Apenas estimativas pontuais de acurácia estão disponíveis localmente.

---

## 20. Principais achados científicos

1. Sobre todas as **435.050** subsequências de teste (1–10 kb, 13.033 espécies), `ResNet50` (`mean_logits`, $\epsilon = 0$) atingiu **`72,69%`** de acurácia micro (`79,73%` macro por espécie; `82,51%` Top-5; `81,29%` em gênero via espécie) — único modelo a preservar desempenho elevado em sequências longas.
2. Todos os demais modelos apresentaram queda acentuada em $\epsilon = 0$: `ResNet50_F` (`21,54%` mean logits / `22,10%` majority), `ConvNeXt_F` (`19,99%` / `20,38%`), `ConvNeXt_Z` (`12,00%` / `12,01%`) e `ConvNeXt_T` (`3,71%` / `3,49%`). O veredito diagnóstico C02 para essa queda é **`INCONCLUSIVE`**.
3. `mean_logits` superou `majority_vote` em **+6,02 pp** no `ResNet50` (`72,69%` vs. `66,67%`), mas foi ligeiramente inferior (−0,02 a −0,55 pp) em `ResNet50_F`, `ConvNeXt_Z` e `ConvNeXt_F`.
4. Na avaliação histórica sob ruído por janela (`majority_vote`), `ResNet50` caiu de `66,67%` ($\epsilon = 0$) para `1,72%` ($\epsilon = 0{,}10$), enquanto `ResNet50_F` manteve **`8,95%`** (retenção relativa `40,49%`), superando `ConvNeXt_F` (`1,99%`).
5. Em `ResNet50`, a superconfiança extrema persiste mesmo sob colapso completo de acurácia: na calibração formal C02 ($N = 100$), `NLL = 22,65` e `mean_conf = 0,9218`; no histórico em $\epsilon = 0{,}10$, `13.032 / 13.033` espécies caem para *Poor/Critical* com confiança média por janela de **`79,46%`**.
6. Na batalha por espécie (`ResNet50` vs. `ConvNeXt_F`), ambos falham completamente (`0` acertos) em `772` espécies ($\epsilon = 0$), `3.972` ($\epsilon = 0{,}05$) e `10.458` ($\epsilon = 0{,}10$), com **5 empates não nulos** confirmados em $\epsilon = 0{,}10$.
7. Espécies gigantes onde `ConvNeXt_F` supera `ResNet50` em acertos (`Biavirus`, `Theiavirus`, `Cotonvirus`, `Pandoravirus`) exibem F1 muito baixo (`0,025`–`0,235` no limpo), refletindo superpredição de falsos positivos (assim como *prediction sinks* em `Bracoviriform`), e **não** especialização taxonômica.

---

## 29. Síntese científica crítica

- **Observações diretamente sustentadas:** `ResNet50` lidera no limpo (`72,69%` micro / `79,73%` macro); `mean_logits` ajuda substancialmente apenas `ResNet50`; `ResNet50_F`, `ConvNeXt_Z/T/F` degradam fortemente no limpo (12–22%, `ConvNeXt_T` 3,7%); `ResNet50` apresenta superconfiança severa (`NLL = 22,65` em C02); em $\epsilon = 0{,}10$ (protocolo histórico), 10.458/13.033 espécies têm 0 acertos em ambos `ResNet50` e `ConvNeXt_F` e 5 espécies empatam com acertos $> 0$.
- **Interpretações plausíveis:** A divergência entre recall alto e F1 muito baixo em vírus gigantes e `Bracoviriform` sugere colapso de predição para classes atratoras sob deslocamento de domínio/comprimento.
- **Limitações e hipóteses não verificadas:** Causalidade arquitetural da queda do `ConvNeXt` (`INCONCLUSIVE`), efeito do comprimento (`stratified_long_errors.csv` não sincronizado), robustez sob corrupção pré-janelamento (`IMPLEMENTED_NOT_RUN`) e generalização para genomas independentes (`seen_genome = unknown`).

---

## 30. Recomendação editorial

- **Estrutura recomendada:** **Reunir** as três subseções históricas (*Class-Level Performance and Confidence on Long Sequences*, *Robustness of Long-Sequence Consensus under Sequence Corruption* e *Per-Species Differences Between Architectures*) em **uma única subseção concisa 3.8 (*Classification of Variable-Length Genomic Sequences*)**. Manter três subseções separadas inflaria o manuscrito com análises baseadas em protocolo histórico de ruído pós-janelamento e exemplos descritivos sem validação causal.
- **Corpo principal (Seção 3.8):** Tabela consolidada de desempenho em $\epsilon = 0$ (`majority_vote` vs. `mean_logits` para os 5 modelos + nota de acurácia macro `79,73%` do `ResNet50`), breve resumo da calibração formal C02 (`NLL`/`ECE` e contraste de superconfiança), resumo objetivo do comportamento sob ruído (com ressalva explícita do protocolo histórico pós-janelamento, ou substituído por C02 caso venha a ser executado) e limite *closed-set* (`seen_genome = unknown`).
- **Material suplementar:** Faixas de F1 por espécie ($\epsilon = 0, 0{,}05, 0{,}10$), batalhas pareadas `ResNet50` vs. `ConvNeXt_F` (incluindo os 5 empates em $\epsilon = 0{,}10$), exemplos descritivos de vírus gigantes (mostrando recall vs. F1), análise descritiva de *prediction sinks* (`Bracoviriform`, `Pandoravirus`, `Chlorovirus`) e estratificação por comprimento (após sincronizar `stratified_long_errors.csv`).
- **A remover:** Tabela 12 *placeholder* ($N = 4{,}360$, `25.400 bp`), CSV local `results_reproduction/long_voter/table_12_long_voter_comparison.csv` (`ResNet50_F = 71,85%`), atribuições causais não provadas em `manuscript_review.tex` L458 e afirmações de especialização de clados.
