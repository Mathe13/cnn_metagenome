# Auditoria de Resultados — Section 3.6: Hierarchical Entropy Analysis

**Repositório:** `cnn_metagenome`  
**Escopo:** Auditoria estritamente somente leitura dos resultados finais de entropia preditiva, entropia hierárquica condicional e entropia normalizada das ativações latentes para a Seção 3.6 (*Hierarchical Entropy Analysis*), sem redigir o manuscrito final nem gerar figuras.  
**Artefatos tabulares derivados:**
- [section_3_6_hierarchical_entropy.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_6_hierarchical_entropy.csv) (`35 × 18`)
- [section_3_6_activation_entropy.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_6_activation_entropy.csv) (`5 × 19`)
- [section_3_6_population_audit.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_6_population_audit.csv) (`2 × 13`)
- [section_3_6_historical_reconciliation.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_6_historical_reconciliation.csv) (`20 × 10`)
- [section_3_6_calibration_entropy_comparison.csv](file:///home/matheus/Documents/cnn_metagenome/docs/section_3_6_calibration_entropy_comparison.csv) (`5 × 21`)

*(Não foi criado `section_3_6_entropy_by_noise.csv` porque a análise de entropia foi executada **exclusivamente em sequências limpas**, $\epsilon = 0.00$.)*

**Legenda de evidências:** `VERIFIED_EXECUTED` | `VERIFIED_CODE` | `IMPLEMENTED_NOT_RUN` | `HISTORICAL` | `DIVERGENT` | `NOT_RECOVERED` | `NOT_APPLICABLE`.

---

## 1. Inventário das fontes

| Fonte | Papel | Run ID / Commit | Estado |
|---|---|---|---|
| `results_reproduction/runs/m02-4475fdb49a714ae0/short/02/table7_hierarchical_entropy.csv` | Artefato canônico da Tabela 7 (`T7` em `configs/publication_c06.yaml`) com entropia condicional renormalizada | `m02-4475fdb49a714ae0` / `f1763622` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-4475fdb49a714ae0/short/02/manifest.json` & `c04_notebook_manifest.json` | Proveniência, hashes SHA-256 dos 5 checkpoints, taxonomia e ambiente (`2026-11-22T01:10:47Z`) | `m02-4475fdb49a714ae0` / `f1763622` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-4475fdb49a714ae0/short/02/calibration_audit_noise.csv` | Métricas de calibração limpa ($\epsilon=0.00$, $N=1{,}706{,}270$) para comparação com a Seção 3.4 | `m02-4475fdb49a714ae0` / `f1763622` | `VERIFIED_EXECUTED` |
| `results_reproduction/runs/m02-e7498ed4b36d4acd/short/02/table7_hierarchical_entropy.csv` | Execução anterior sem renormalização condicional (`mean_h_genus` não normalizado) | `m02-e7498ed4b36d4acd` / `ea59356c` | `HISTORICAL` / `DIVERGENT` |
| `src/viral_cnn/eval/calibration.py` (`TaxonomyEntropyAnalyzer`, L1087–1392) | Implementação matemática exata das entropias preditiva, condicional e de ativação | HEAD | `VERIFIED_CODE` |
| `notebooks/reproduction/short/02_analyze_confidence_and_calibration.ipynb` (Cells 2, 7) | Orquestração de `TaxonomyEntropyAnalyzer(..., allow_partial=True)` com `max_batches=20` em `test_loader` limpo | HEAD | `VERIFIED_CODE` |
| `configs/publication_c06.yaml` (`T7`, L183–220) | Ponteiro de publicação vinculado a `m02-4475fdb49a714ae0/short/02/table7_hierarchical_entropy.csv` | HEAD | `VERIFIED_CODE` |
| `docs/section_3_5_latent_metrics.csv` & `docs/section_3_5_linear_probing.csv` | Métricas de geometria latente para comparação descritiva | `c09-20261122T165714316366` + `c09-sil-20261220T152802` | `VERIFIED_EXECUTED` |
| `paper/manuscript_review.tex` (Tabela 7, L345–357) | Tabela 7 simplificada da v2 (apenas 2 modelos, valores divergentes) | HEAD | `DIVERGENT` |

---

## 2. Identificação da execução científica

- **Execução canônica (`VERIFIED_EXECUTED`):** `m02-4475fdb49a714ae0/short/02` (commit `f176362230b135c1fced44d522451a90a327df50`, timestamp `2026-11-22T01:10:47.972216+00:00`, `status = COMPLETE`, `is_smoke_test = False`, `seed = 42`, Python `3.12.9`, PyTorch `2.10.0.dev20250926+cu128`, CUDA `12.8`).
- **Escopo de corrupção (`VERIFIED_EXECUTED`):** Executada **exclusivamente em sequências limpas ($\epsilon = 0.00$)** em `nb02 Cell 7`. Os cinco níveis de ruído presentes em `calibration_audit_noise.csv` referem-se apenas à auditoria de calibração (Seção 3.4), não à entropia hierárquica.

---

## 3. Checkpoints e população experimental

- **Checkpoints (`VERIFIED_EXECUTED`):** Os 5 checkpoints de espécie (`resnet_clean_species`, `resnet_noise_species`, `convnext_zero_species`, `convnext_transfer_species`, `convnext_noise_species`) possuem **SHA-256 idênticos** aos das Seções 3.1, 3.2, 3.4 e 3.5.
- **Mapeamento taxonômico (`VERIFIED_EXECUTED`):**
  - `species_name_ids.csv` (`sha256: 51002670cf805a448c01b6d2c65c3dfb4038e020277f238c0a4719155c216517`, 13.683 espécies).
  - `main_taxonomy_hybrid_ictv_ncbi.parquet` (`sha256: a062cafffa378e4a54c24c9280503f1a39ff0d57198190f7cffd48d07be6dd4c`) — **exatamente o mesmo arquivo da Seção 3.5**: `7.746` espécies mapeadas em `2.320` gêneros; `5.937` espécies sem gênero mapeado (`species_to_genus = -1`, sem criação de classe residual `Unknown_Genus`).
- **População efetivamente processada (`VERIFIED_EXECUTED`):**
  - Em `nb02 Cell 7`, `analyzer.analyze_dataloader(test_loader, max_batches=20)` processou os **20 primeiros batches/partições** do split de teste de espécie, totalizando **`n_total = 133.235` fragmentos limpos** (não todos os `1.706.270` fragmentos do split completo).
  - Desses `133.235` fragmentos: **`n_truth_with_genus = 75.284` (`56.50%`)** pertencem a espécies com gênero mapeado e **`n_truth_without_genus = 57.951` (`43.50%`)** pertencem a espécies sem gênero mapeado.

---

## 4. Definições matemáticas verificadas (`src/viral_cnn/eval/calibration.py`)

1. **Entropia preditiva em nível de espécie (`mean_h_species`, L1156–1160, L1222–1223):**
   - Softmax bruto sem *temperature scaling* ($T = 1.0$) em `float32`: $p_k(x) = \text{softmax}(z(x))_k$ sobre todas as $C = 13.683$ espécies.
   - Entropia de Shannon em **nats** (logaritmo natural, $\varepsilon = 10^{-12}$):
     $$H_{\text{species}}(x) = -\sum_{k=1}^{13683} \tilde{p}_k(x)\ln \tilde{p}_k(x), \quad \tilde{p}_k(x) = \max(p_k(x), 10^{-12})$$
   - Máximo teórico: $\ln(13683) = 9.523910$ nats.
   - Agregação: **média aritmética das entropias individuais** sobre todos os $N = 133.235$ fragmentos (`np.mean(concat_species)`). Desvio padrão, mediana, quantis e ICs não são exportados por `analyze_dataloader()` (`NOT_RECOVERED`).

2. **Entropia hierárquica condicional renormalizada (`allow_partial = True`, L1243–1268, L1335–1342):**
   - Combina **Estratégia B + C**:
     - Exclui as `5.937` espécies sem gênero mapeado e aplica softmax diretamente sobre os `7.746` logits mapeados ($\mathcal{M}$):
       $$p_s^{\text{cond}}(x) = \frac{\exp(z_s(x))}{\sum_{s' \in \mathcal{M}} \exp(z_{s'}(x))} = \frac{p_s(x)}{m(x)}, \quad m(x) = \sum_{s' \in \mathcal{M}} p_{s'}(x)$$
       garantindo $\sum_{s \in \mathcal{M}} p_s^{\text{cond}}(x) = 1$ sem indeterminação $0/0$.
     - Agrega por gênero via `scatter_add_` sobre os `2.320` gêneros mapeados:
       $$q_g^{\text{cond}}(x) = \sum_{s \in g} p_s^{\text{cond}}(x), \quad \sum_{g=1}^{2320} q_g^{\text{cond}}(x) = 1$$
     - Calcula $H_{\text{species}}^{\text{cond}}(x)$, $H_{\text{genus}}^{\text{cond}}(x)$ e $\Delta H_{\text{cond}}(x) = H_{\text{species}}^{\text{cond}}(x) - H_{\text{genus}}^{\text{cond}}(x)$, e **calcula a média exclusivamente sobre os `n_truth_with_genus = 75.284` fragmentos cujo rótulo verdadeiro possui gênero mapeado**.
     - Como $g = f(s)$ é função determinística em $\mathcal{M}$ e ambas as entropias usam a mesma distribuição normalizada e os mesmos `75.284` fragmentos, a regra da cadeia vale estritamente:
       $$\Delta H_{\text{cond}}(x) = H(S \mid G, S \in \mathcal{M}, x) \ge 0$$

3. **Entropia normalizada das ativações latentes (`mean_h_activation`, L1162–1186):**
   - Capturada via forward pre-hook em `target_model.fc` ($D = 2.048$ para todos os 5 modelos, modo `eval()` sem dropout, convertida para `float32` para evitar overflow de FP16):
     $$a_j(x) = \frac{|z_j(x)|}{\sum_{i=1}^{2048} |z_i(x)| + 10^{-12}}, \quad H_{\text{act}}(x) = \frac{-\sum_{j=1}^{2048} \max(a_j(x), 10^{-12})\ln \max(a_j(x), 10^{-12})}{\ln(2048)} \in [0, 1]$$
   - Agregada como média por amostra sobre todos os `133.235` fragmentos.

---

## 5. Tratamento das classes sem mapeamento

- A massa de probabilidade excluída (`mean_excluded_prob_mass`, média sobre os `75.284` fragmentos com gênero verdadeiro mapeado) varia drasticamente entre modelos: apenas **`6.23%`** em `ResNet50` (massa mapeada `93.77%`), mas **`42.92%` a `48.34%`** em `ConvNeXt_F` (`57.08%`), `ConvNeXt_Z` (`53.51%`), `ConvNeXt_T` (`52.23%`) e `ResNet50_F` (`51.66%`) — refletindo a fração estrutural de espécies não mapeadas no espaço de saída (`5.937 / 13.683 = 43.39%`) quando a distribuição softmax é mais difusa.
- **Consequência metodológica:** Nunca subtrair `mean_h_genus_conditional` de `mean_h_species` (populações distintas: `133.235` vs `75.284`, e distribuições distintas: `13.683` vs `7.746` classes). Usar sempre `mean_gap_conditional = mean_h_species_conditional - mean_h_genus_conditional`.

---

## 6–8. Resultados consolidados (Entropia Preditiva, Hierárquica e de Ativação)

Fonte: `results_reproduction/runs/m02-4475fdb49a714ae0/short/02/table7_hierarchical_entropy.csv` (`VERIFIED_EXECUTED`, $\epsilon = 0.00$, $T = 1.0$, nats).

| Model | $H_{\text{species}}$ Total ($N=133.235$) | $\max H_{\text{species}}$ | $H_{\text{species}}^{\text{cond}}$ ($N=75.284$) | $H_{\text{genus}}^{\text{cond}}$ ($N=75.284$) | $\Delta H_{\text{cond}}$ ($N=75.284$) | Massa Mapeada | Massa Excluída | $H_{\text{act}}$ ($[0,1]$, $N=133.235$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ResNet50` | **0.5241** | 6.0987 | **0.6546** | **0.5172** | **0.1374** | **93.77%** | 6.23% | **0.7443** |
| `ResNet50_F` | **6.0779** | 9.3633 | **6.1520** | **4.7215** | **1.4305** | 51.66% | 48.34% | **0.8656** |
| `ConvNeXt_Z` | **5.6693** | 9.1216 | **6.0597** | **4.7777** | **1.2819** | 53.51% | 46.49% | **0.9582** |
| `ConvNeXt_T` | **5.8170** | 9.1567 | **6.2240** | **4.8245** | **1.3995** | 52.23% | 47.77% | **0.9618** |
| `ConvNeXt_F` | **3.8987** | 8.9755 | **4.6655** | **3.5827** | **1.0829** | 57.08% | 42.92% | **0.9628** |

- Nenhum valor de $\Delta H_{\text{cond}}$ é negativo; a identidade `mean_h_species_conditional - mean_h_genus_conditional == mean_gap_conditional` verifica-se exatamente (até `0.0001` por arredondamento de 4 casas) em todos os 5 modelos.

---

## 9. Reconciliação dos valores históricos

Fonte: `docs/section_3_6_historical_reconciliation.csv`.

| Model | $H_{\text{species}}$ (Hist. → Final) | $H_{\text{genus}}$ (Hist. → Cond. Final) | $\Delta H$ (Hist. → Cond. Final) | $H_{\text{act}}$ (Hist. → Final) | Diagnóstico |
|---|---:|---:|---:|---:|---|
| `ResNet50` | 0.5264 → **0.5241** | 0.4142 → **0.5172** | 0.1122 → **0.1374** | 0.7443 → **0.7443** | `H_species` e `H_act` concordam; `H_genus`/`Delta H` `DIVERGENT` (renormalização condicional) |
| `ResNet50_F` | 6.0811 → **6.0779** | 3.8378 → **4.7215** | 2.2432 → **1.4305** | 0.8656 → **0.8656** | Idem |
| `ConvNeXt_Z` | 5.6708 → **5.6693** | 3.3941 → **4.7777** | 2.2767 → **1.2819** | 0.9582 → **0.9582** | Idem |
| `ConvNeXt_T` | 5.8222 → **5.8170** | 3.3866 → **4.8245** | 2.4356 → **1.3995** | 0.9618 → **0.9618** | Idem |
| `ConvNeXt_F` | 3.9058 → **3.8987** | 2.1157 → **3.5827** | 1.7901 → **1.0829** | 0.9628 → **0.9628** | Idem |

*(A Tabela 7 de `paper/manuscript_review.tex` L333–341 continha placeholders totalmente inválidos: apenas 2 linhas, `ResNet50 = 0.42`, `ConvNeXt = 0.78`, e deve ser descartada.)*

---

## 10–11. Comparações descritivas com Calibração (Seção 3.4) e Espaço Latente (Seção 3.5)

Fonte: `docs/section_3_6_calibration_entropy_comparison.csv` (nota: calibração usa $N=1{,}706{,}270$; entropia usa os 20 primeiros batches $N=133{,}235$ / $75{,}284$).

| Model | Clean Acc (%) | Clean Conf | Clean ECE | Clean NLL | $H_{\text{species}}$ | $H_{\text{genus}}^{\text{cond}}$ | $\Delta H_{\text{cond}}$ | $H_{\text{act}}$ | KNN-5 Sp (%) | Sil Sp (Strat) | Linear Probe (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ResNet50` | 84.89 | 0.8659 | 0.0170 | 0.9122 | 0.5241 | 0.5172 | 0.1374 | 0.7443 | 52.02 | −0.1822 | 69.88 |
| `ResNet50_F` | 32.88 | 0.2030 | 0.1258 | 5.1133 | 6.0779 | 4.7215 | 1.4305 | 0.8656 | 53.54 | −0.1836 | 69.91 |
| `ConvNeXt_Z` | 59.18 | 0.3311 | 0.2608 | 3.0267 | 5.6693 | 4.7777 | 1.2819 | 0.9582 | 62.51 | −0.0470 | 87.73 |
| `ConvNeXt_T` | 58.76 | 0.3189 | 0.2687 | 3.0948 | 5.8170 | 4.8245 | 1.3995 | 0.9618 | 62.90 | −0.0359 | 87.50 |
| `ConvNeXt_F` | 61.53 | 0.4968 | 0.1186 | 2.5332 | 3.8987 | 3.5827 | 1.0829 | 0.9628 | 62.67 | −0.0377 | 87.36 |

- **Relação com a Seção 3.4:** Confiança média e entropia preditiva variam em direções opostas (`ResNet50`: maior confiança `0.8659`, menor entropia `0.5241`; `ResNet50_F`: menor confiança `0.2030`, maior entropia `6.0779`). A alta entropia de `ConvNeXt_Z` e `ConvNeXt_T` (`5.67–5.82 nats`) acompanha sua forte subconfiança média (`ECE 0.261–0.269`), e o fine-tuning em `ConvNeXt_F` reduz simultaneamente a entropia (`3.90 nats`) e o ECE (`0.119`). Porém, entropia não equivale a calibração: `ResNet50_F` tem a maior entropia (`6.08 nats`) com ECE intermediário (`0.126`) e pior NLL (`5.11`).
- **Relação com a Seção 3.5:** As 3 variantes ConvNeXt mantêm entropia de ativação quase constante (`0.9582–0.9628`), consistente com sua geometria latente semelhante (KNN `62.5–62.9%`, Linear Probe `87.4–87.7%`). Em `ResNet50_F`, o fine-tuning eleva $H_{\text{act}}$ (`0.7443` $\to$ `0.8656`) sem alterar o Silhouette (`-0.1822` vs `-0.1836`) nem o Linear Probe (`69.88%` vs `69.91%`), reforçando que $H_{\text{act}}$ mede uniformidade de magnitudes $L_1$, não separabilidade ou dimensionalidade efetiva.

---

## 12. Estado das notas de revisão

| Tema / Nota | Demanda da revisão | Evidência atual | Estado | Ação restante |
|---|---|---|---|---|
| Base logarítmica & $H_{\max}$ | Especificar nats ($\ln$) e $\ln(13683)=9.5239$ | Confirmado em `calibration.py:L1159` | Resolvida por adequação textual | Declarar explicitamente na Seção 2.10/3.6 |
| Fórmula e normalização de $H_{\text{act}}$ | Explicitar $|z_j|/\sum|z_i|$ e divisão por $\ln(2048)$ | Confirmado em `calibration.py:L1173–1184` | Resolvida por adequação textual | Declarar fórmula e limitar interpretação à uniformidade de magnitudes |
| Espécies sem gênero mapeado | Tratar `5.937` espécies sem gênero sem violar conservação de massa | `m02-4475fdb49a714ae0` (`allow_partial=True`, softmax condicional sobre `7.746` espécies, $N=75.284$) | **Resolvida experimentalmente** | Reportar `H_species_cond`, `H_genus_cond`, `Delta H_cond` e massa mapeada |
| Confusão entre entropia e calibração | Não usar entropia como substituto de ECE/NLL/Brier | Comparação descritiva com `calibration_audit_noise.csv` | Resolvida por adequação textual | Conectar à Seção 3.4 mantendo distinção conceitual |
| Atribuição causal à arquitetura / interpretação biológica | Evitar atribuir $H_{\text{act}}$ a "maior diversidade de features biológicas" | `ResNet50_F` sobe $H_{\text{act}}$ sem mudar Linear Probe | Resolvida por adequação textual | Remover afirmações causais/biológicas não sustentadas |

---

## 13–14. Limitações metodológicas e evidências faltantes

1. **Amostra de 20 batches (`N = 133.235` / `75.284`):** A entropia foi executada sobre os 20 primeiros batches do `test_loader` (`max_batches=20`), não sobre todos os `1.706.270` fragmentos; embora estável (`H_species` concorda em `<= 0.007 nats` e `H_act` em `0.0000` com o histórico), o denominador exato (`133.235` e `75.284`) deve ser reportado explicitamente.
2. **Apenas médias (sem DP, mediana ou ICs):** `table7_hierarchical_entropy.csv` armazena apenas médias e `max_h_species` (`NOT_RECOVERED` sem reexecução leve).
3. **Apenas sequências limpas ($\epsilon = 0.00$):** Não há entropia sob corrupção (`IMPLEMENTED_NOT_RUN`; não extrapolar para $\epsilon > 0$).
4. **Massa excluída elevada (`43–48%`) nos modelos mais difusos:** Condiciona $\Delta H_{\text{cond}}$ às `7.746` espécies mapeadas, devendo ser reportada junto com os resultados.

---

## 15. Principais achados científicos e síntese crítica

- **Observações sustentadas:** (i) `ResNet50` tem a menor entropia preditiva (`0.5241 nats`), `ResNet50_F` a maior (`6.0779 nats`); (ii) a agregação hierárquica condicional reduz a entropia em todos os 5 modelos ($\Delta H_{\text{cond}} = 0.1374$ a $1.4305$ nats); (iii) o fine-tuning produz efeitos opostos em entropia preditiva (`ResNet50_F` sobe `+5.55` nats; `ConvNeXt_F` cai `-1.92` nats vs `ConvNeXt_T`); (iv) $H_{\text{act}}$ é estável entre variantes ConvNeXt (`0.958–0.963`) e sobe em `ResNet50_F` (`0.744` $\to$ `0.866`).
- **Identidade matemática verificada:** Sob `allow_partial=True`, $\Delta H_{\text{cond}} = H_{\text{species}}^{\text{cond}} - H_{\text{genus}}^{\text{cond}} = H(S \mid G, S \in \mathcal{M}, x) \ge 0$ satisfaz estritamente a regra da cadeia.
- **Hipóteses não verificadas:** Não está demonstrado que maior $H_{\text{act}}$ implique maior dimensionalidade efetiva, independência entre canais ou maior diversidade de características biológicas.
