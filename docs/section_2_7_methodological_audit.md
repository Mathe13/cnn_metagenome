# Auditoria Metodológica — Seção 2.7: Model Training and Optimization

- **Repositório:** `cnn_metagenome`
- **Commit base auditado (`HEAD`):** `54135b1` (branch `main`)
- **Escopo:** Auditoria exclusivamente de leitura das estratégias de treinamento, proveniência de checkpoints, hiperparâmetros, regularização, reprodutibilidade, comparabilidade e referências bibliográficas dos 7 modelos avaliados nos resultados atuais.
- **Regime de evidência:** Nenhuma linha de código foi modificada, nenhum treinamento ou inferência foi executado e o manuscrito não foi editado. Todas as afirmações utilizam as classificações `VERIFIED_EXECUTED`, `VERIFIED_CODE`, `IMPLEMENTED_NOT_RUN`, `DIVERGENT`, `NOT_RECOVERED` e `NOT_APPLICABLE`.

---

## 1. Resumo Executivo

A auditoria identificou seis achados estruturais que governam a reescrita da Seção 2.7 e as tabelas de hiperparâmetros do material suplementar:

1. **Assimetria de rastreabilidade entre treinamento base e *noise-aware fine-tuning* (`NOT_RECOVERED` vs. `VERIFIED_EXECUTED`):** Os 7 checkpoints avaliados possuem hashes SHA-256 observados e consistentes nos manifestos de reprodução (`m02-97c51b52e5344e58/short/01/manifest.json`). Contudo, os **notebooks originais de treinamento base** dos 5 modelos limpos/transferidos (`ResNet50 Genus`, `ResNet50 Species`, `ConvNeXt Genus`, `ConvNeXt_Z`, `ConvNeXt_T`) **não constam no repositório Git** (`NOT_RECOVERED` no nível de código e logs por fase); apenas o utilitário compartilhado `short/utils/train_test.py` (`VERIFIED_CODE`) e os dois notebooks de *noise-aware fine-tuning* (`short/finetune_resnet50_species.ipynb` e `short/finetune_convnext_species.ipynb`, `VERIFIED_EXECUTED`) estão preservados.
2. **Três divergências objetivas no *noise-aware fine-tuning* frente ao manuscrito (`DIVERGENT`):**
   - **Ausência de *gradient clipping*:** Nenhuma das duas rotinas `train_noise_aware` (célula 8) aplica `clip_grad_norm_`, divergindo do valor `1.0` descrito na Seção 2.7 do manuscrito.
   - **Descompasso no `CosineAnnealingLR`:** Ambos os notebooks instanciaram `CosineAnnealingLR(optimizer, T_max=len(train_loader)*15, eta_min=1e-7)` ($T_{\max} \approx 50{,}000\text{–}52{,}170$), mas chamaram `lr_scheduler.step()` **uma única vez por época** (15 passos totais), mantendo a taxa de aprendizado efetivamente constante em $5 \times 10^{-5}$ (variação $< 0{,}0001\%$) sem decaimento até $10^{-7}$.
   - **Seleção manual/pós-hoc de checkpoints:** `train_noise_aware` salvava `finetune_noise_{epoch+1}.pt` ao final de cada época sem rastrear `best_val_loss` nem aplicar *early stopping*; a escolha de `finetune_noise_14.pt` (`ResNet50_F`) e `finetune_noise_7.pt` (`ConvNeXt_F`) não decorreu de seleção automática registrada em código.
3. **Divergência no *dropout* do ConvNeXt (`DIVERGENT`):** A assinatura da classe (`short/utils/models.py:L306`) usa default `0.3`; o fine-tuning histórico (`short/finetune_convnext_species.ipynb`, célula 9) instanciou explicitamente `dropout_rate=0.5`; já o registro modular (`configs/models.yaml` e `src/viral_cnn/models/registry.py`) declara `0.7` para todas as variantes ConvNeXt. Como todas as rotinas de inferência verificadas ativam `model.eval()` (`runner.py:L151,L398`, `voter.py:L157`), essa divergência não altera os logits em avaliação, mas impede afirmar que `0.7` foi usado no treinamento histórico.
4. **Divergência entre `configs/models.yaml` e o manuscrito v2 sobre *label smoothing* e *schedulers* (`DIVERGENT`):** `configs/models.yaml` atribui `label_smoothing: 0.1` e `scheduler: CosineAnnealingLR` indistintamente a todos os 7 modelos, enquanto o manuscrito v2 (`paper/BioData_Minning___Matheus.pdf`, Seções 2.7.1–2.7.5) descreve *cross-entropy* sem *label smoothing* nos modelos de gênero e no ResNet50 de espécie, além de combinações de `OneCycleLR`, `CosineAnnealingLR` e `CosineAnnealingWarmRestarts`.
5. **Comparação arquitetural não controlada (`NOT_RUN`):** O protocolo controlado `c05_controlled_scratch_v1` permanece não executado (`docs/controlled_architecture_experiment.md`). ResNet50 e ConvNeXt diferem em número de parâmetros (`43,99 M` vs. `164,01 M` em Species), orçamento de épocas (`154` vs. `95` vs. `117 + 133`), tamanho dos datasets (`13,65 M` fragmentos em Species vs. `6,53 M` em Genus), uso de *transfer learning*, *label smoothing* e *schedulers*, com **uma única execução de treinamento** por configuração (`training_variability_estimated = False`).
6. **Lacunas bibliográficas na Seção 2.7 (`DIVERGENT`):** `paper/references.bib` contém atualmente apenas 8 entradas: `loshchilov2019decoupled` (AdamW) e `gotmare2019closer` (já atualizada para ICLR 2019) estão presentes, mas faltam entradas para *label smoothing* (Szegedy et al., 2016), SGDR (Loshchilov & Hutter, 2017), OneCycleLR (Smith & Topin, 2019), AMP (Micikevicius et al., 2018) e Dropout (Srivastava et al., 2014). A entrada `toledo2020case` já não consta em `paper/references.bib` e não deve retornar à seção de *warmup*.

---

## 2. Inventário dos Modelos e Checkpoints

Todos os 7 modelos avaliados nos experimentos atuais foram verificados em `configs/models.yaml`, `src/viral_cnn/models/registry.py` e no manifesto da execução completa `m02-97c51b52e5344e58/short/01/manifest.json` (`VERIFIED_EXECUTED`).

| Modelo (artigo) | ID modular (`registry.py`) | Arquitetura | Classes | Caminho relativo do checkpoint (`models.yaml`) | Tamanho (bytes) | SHA-256 (`m02-97c51b52e5344e58`) | Notebook de treino | Checkpoint pai | Fase / Época final | Experimentos que usam o checkpoint |
|---|---|---|---:|---|---:|---|---|---|---|---|
| **ResNet50 (Genus)** | `resnet_genus` | `resnet50_1d` | 2.702 | `cnn_kraken_genus/best_resnet_classifier__fast_phase4.pt` | 86.299.170 | `7e482ad0a1275d41f508a831d46faf911732c931579942008f7f4df9bab6327c` | `NOT_RECOVERED` | Nenhum (do zero) | Fase 4 (`NOT_RECOVERED` época) | M02 (`short/01`, `short/01b`) |
| **ResNet50 (Species)** | `resnet_clean_species` | `resnet50_1d` | 13.683 | `cnn_kraken_species/checkpoints/best_resnet_classifier__fast_phase4.pt` | 176.299.879 | `8512a2b69db358414418d1c221d2cb8233cb9523103973ce87cbe6bf52fae27a` | `NOT_RECOVERED` | Nenhum (do zero) | Fase 4 (`NOT_RECOVERED` época) | M02 (`01`,`01b`,`02`), C03, C02 (`long/02–03`), C09 (latente), motivos |
| **ResNet50_F** | `resnet_noise_species` | `resnet50_1d` | 13.683 | `cnn_kraken/checkpoint_finetune_resnet/finetune_noise_14.pt` | 528.372.307 | `5f716c6272d1babc5652c2b1fe880ecad5fccd9b5b8d07fa5e8b761347d043c8` | `short/finetune_resnet50_species.ipynb` | `resnet_clean_species` | Fine-tuning, época 14/15 | M02 (`01`,`01b`,`02`), C03, C02 (`long/02–03`), C09, motivos |
| **ConvNeXt (Genus)** | `convnext_genus` | `convnext_tiny_1d` | 2.702 | `cnn_kraken/checkpoint_genus_conv/best_convnext_classifier_fast_phase4_2.pt` | 566.119.629 | `844f523bbafa3fd72b92db3eb7df8ff992db07e9273960a36790ffcb53c9a200` | `NOT_RECOVERED` | Nenhum (do zero) | Fase 4 (`NOT_RECOVERED` época) | M02 (`short/01`, `short/01b`) |
| **ConvNeXt_Z** | `convnext_zero_species` | `convnext_tiny_1d` | 13.683 | `cnn_kraken/checkpoint_species_conv_zero/best_convnext_phase3_restarts_v2.pt` | 656.118.801 | `6a50a4edc18006c2691e371692488b61a3034747ba7ebfe199526c5ae57b5b03` | `NOT_RECOVERED` | Nenhum (do zero) | `phase3_restarts_v2` (`DIVERGENT` de "Fase 5" do PDF) | M02 (`01`,`01b`,`02`), C03, C02 (`long/02–03`), C09, motivos |
| **ConvNeXt_T** | `convnext_transfer_species` | `convnext_tiny_1d` | 13.683 | `cnn_kraken/checkpoint_transfer_species_conv/best_convnext_classifier_fast_phase4_2_restarts.pt` | 656.121.415 | `a2e20bd0da3f87fd4e05aff0dd12ecf2fe8b0e0e049b88315c38895f9f4f224c` | `NOT_RECOVERED` | `convnext_genus` (reportado; log de treino ausente) | `phase4_2_restarts` (`DIVERGENT` de "Fase 6" do PDF) | M02 (`01`,`01b`,`02`), C03, C02 (`long/02–03`), C09, motivos |
| **ConvNeXt_F** | `convnext_noise_species` | `convnext_tiny_1d` | 13.683 | `cnn_kraken/checkpoint_transfer_species_conv/finetune_noise_7.pt` | 1.968.369.254 | `6d31351a29d8285ced8ae5c2f97e9b1f639a2355a5e208910e1237187f7a0302` | `short/finetune_convnext_species.ipynb` | `convnext_transfer_species` | Fine-tuning, época 7/15 | M02 (`01`,`01b`,`02`), C03, C02 (`long/02–03`), C09, motivos |

**Consistência entre experimentos:** Todos os pipelines atuais (M02 benchmark/robustez `m02-97c51b52e5344e58`, calibração `m02-e7498ed4b36d4acd`, baselines C03 `c03-20261107-03`, sequências longas C02 `c02-20261109T012615-2e5a72b2`, espaço latente C09 e interpretabilidade) consomem os mesmos caminhos canônicos declarados em `configs/models.yaml` e `src/viral_cnn/models/registry.py` (`VERIFIED_EXECUTED`).

---

## 3. Reconstrução dos Cronogramas de Treinamento

### 3.1. Limite de evidência nas fases base
Os notebooks de treinamento dos 5 modelos base não estão no repositório Git. Por isso, os hiperparâmetros fase a fase listados na Seção 2.7.1–2.7.5 do PDF v2 (`paper/BioData_Minning___Matheus.pdf`) **não podem ser independentemente confirmados por código ou logs locais**, sendo classificados como `NOT_RECOVERED` no repositório (exceto onde confirmados pela infraestrutura compartilhada `short/utils/train_test.py` ou pelos nomes dos checkpoints).

Dois indícios nominais merecem destaque:
- `ConvNeXt_Z`: o checkpoint chama-se `best_convnext_phase3_restarts_v2.pt`, enquanto o PDF v2 descreve 5 fases (com warm restarts na Fase 5). Sem o notebook de origem, não é possível reconciliar a numeração interna de fases (`DIVERGENT` / `NOT_RECOVERED`).
- `ConvNeXt_T`: o checkpoint chama-se `best_convnext_classifier_fast_phase4_2_restarts.pt`, enquanto o PDF v2 descreve 6 fases (`DIVERGENT` / `NOT_RECOVERED`).

### 3.2. Verificação dos orçamentos de treinamento e tamanho dos datasets
O manuscrito v2 reporta os seguintes totais de épocas:
- **ResNet50 — Genus:** 157 épocas ($13 + 40 + 40 + 64$) — `NOT_RECOVERED` (sem log de épocas executadas nem época do melhor checkpoint).
- **ResNet50 — Species:** 154 épocas ($10 + 40 + 40 + 64$) — `NOT_RECOVERED`.
- **ConvNeXt — Genus:** 133 épocas ($13 + 40 + 40 + 40$) — `NOT_RECOVERED`.
- **ConvNeXt_Z:** 95 épocas ($10 + 15 + 30 + 10 + 30$) — `NOT_RECOVERED`.
- **ConvNeXt_T:** 117 épocas próprias ($8 + 13 + 7 + 40 + 30 + 19$), acumulando **250 épocas** se somadas às 133 épocas do modelo pai `ConvNeXt — Genus` — `NOT_RECOVERED` (dependendo de confirmação do notebook de transferência).
- **ResNet50_F:** 15 épocas configuradas em `short/finetune_resnet50_species.ipynb` (célula 9); checkpoint avaliado é da **época 14** (`finetune_noise_14.pt`). Acumulado nominal: $154 + 14 = 168$ épocas (com a ressalva de que as 154 épocas base são `NOT_RECOVERED`). No stdout da célula 9, observam-se `3.478` atualizações de otimizador por época (`BATCH_SIZE = 4.096`), durando `14m38s` de treino + `22s` de validação ($\approx 15\text{ min/época}$), o que equivale a `48.692` atualizações até a época 14 (`52.170` em 15 épocas) e $\approx 3{,}75\text{ h}$ totais (`VERIFIED_EXECUTED`).
- **ConvNeXt_F:** 15 épocas configuradas em `short/finetune_convnext_species.ipynb` (célula 9, stdout confirma `Retomando da Época 16/15`, provando conclusão das 15 épocas); checkpoint avaliado é da **época 7** (`finetune_noise_7.pt`). Acumulado nominal: $133\text{ (Genus)} + 117\text{ (Species)} + 7\text{ (FT)} = 257$ épocas (com base `NOT_RECOVERED`).

**Custo por época entre Genus e Species (`VERIFIED_EXECUTED` em `docs/dataset_manifest.md`):**
- **Dataset Species:** `17.062.701` fragmentos totais $\implies$ split de treino (80%) = **`13.650.160` fragmentos/época**.
- **Dataset Genus:** `8.168.145` fragmentos totais $\implies$ split de treino (80%) = **`6.534.516` fragmentos/época** (**47,9%** do conjunto de Species).
Logo, 1 época de Genus processa menos da metade das amostras e atualizações de 1 época de Species; somar épocas entre níveis taxonômicos sem ponderar pelo tamanho do dataset subestima ou distorce o custo computacional real.

---

## 4. Seleção e Proveniência dos Checkpoints

### 4.1. Checkpoints base (`best_*.pt`) — `VERIFIED_CODE` / `NOT_RECOVERED` (execução)
- O utilitário histórico `short/utils/train_test.py:L459-L465` implementa seleção estritamente por **menor perda de validação (`avg_val_loss < best_val_loss`)**, gravando exclusivamente `model.state_dict()` em `best_model_path`, enquanto o arquivo de retomada `checkpoint_path` (L435–L456) grava estado completo (`epoch`, `model_state_dict`, `optimizer_state_dict`, `lr_scheduler_state_dict`, `scheduler_last_epoch`, `scaler_state_dict`, `best_val_loss`, métricas e estados RNG).
- O tamanho em bytes dos 5 checkpoints `best_*.pt` observados em `m02-97c51b52e5344e58/short/01/manifest.json` (`86 MB`, `176 MB`, `566 MB`, `656 MB`, `656 MB`) coincide com o tamanho de `state_dict` puro em FP32 (`table2_profiling.csv`: `82,19 MB`, `168,02 MB`, `539,83 MB`, `625,66 MB`), corroborando que foram gerados por `torch.save(model.state_dict(), best_model_path)` (`VERIFIED_CODE`).
- Contudo, sem os notebooks/logs de execução das fases base, a época exata selecionada, o valor de `best_val_loss` e o eventual disparo de *early stopping* (`patience`, L466–L472) permanecem `NOT_RECOVERED`.

### 4.2. Checkpoints de *noise-aware fine-tuning* (`finetune_noise_*.pt`) — `VERIFIED_EXECUTED` / `DIVERGENT`
- Em ambos os notebooks (`short/finetune_resnet50_species.ipynb` e `short/finetune_convnext_species.ipynb`, célula 8), `train_noise_aware` **não rastreava `best_val_loss`**, **não aplicava *early stopping*** e **não salvava um arquivo `best_*.pt`**. Ao final de cada época, salvava um dicionário completo (`epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `metrics`) tanto em `finetune_noise_last.pt` quanto em `finetune_noise_{epoch+1}.pt` — o que explica o tamanho ~3× maior dos arquivos (`528 MB` para `finetune_noise_14.pt` e `1.968 MB` para `finetune_noise_7.pt`).
- Portanto, a afirmação do manuscrito (`paper/manuscript_review.tex:L146`) de que todos os checkpoints foram selecionados por *minimum validation loss* **não é comprovada para `ResNet50_F` e `ConvNeXt_F`** (`DIVERGENT`): a seleção das épocas 14 e 7 foi pós-hoc/manual (e os logs completos de validação de todas as 15 épocas não constam nos outputs salvos dos notebooks — o stdout de `ResNet50_F` exibe até a época 8, e o de `ConvNeXt_F` exibe apenas `Retomando da Época 16/15`).
- **Ausência de vazamento de teste na seleção:** Em nenhum código auditado (`train_test.py`, `finetune_*.ipynb`, `src/viral_cnn/training/trainer.py`) o conjunto de teste é utilizado para seleção de checkpoint ou ajuste de hiperparâmetros (`VERIFIED_CODE`).

---

## 5. Inicialização e Transferência de Aprendizado

### 5.1. Modelos treinados do zero (`ResNet50 Genus/Species`, `ConvNeXt Genus`, `ConvNeXt_Z`)
- **Inicialização de pesos (`VERIFIED_CODE`):** Em `short/utils/models.py` (`ResNet50_1D`, L178–203; `HybridConvNeXt`, L281–316), não existe rotina customizada de inicialização (`kaiming`, `xavier` ou `trunc_normal`), empregando-se a inicialização padrão do PyTorch para `Conv1d`, `Linear`, `BatchNorm1d` e `LayerNorm1d`.
- **Congelamento durante *warmup* (`NOT_RECOVERED`):** Sem os notebooks de treinamento base, não é possível comprovar por código se o backbone permaneceu congelado ou treinável na Fase 1 dos modelos *ab initio* (Nota 17). A função auxiliar `set_bn_eval_for_freezed_layers` existe em `short/utils/train_test.py:L101-L135` (`VERIFIED_CODE`), demonstrando suporte técnico a congelamento, mas sem log de invocação por fase.

### 5.2. *Genus-to-species transfer learning* (`ConvNeXt_T`)
- **O que está verificado:** `ConvNeXt_F` carrega explicitamente `PATH_CONVNEXT_transfer = ./checkpoint_transfer_species_conv/best_convnext_classifier_fast_phase4_2_restarts.pt` (`short/finetune_convnext_species.ipynb`, célula 0 e 9 — `VERIFIED_EXECUTED`).
- **O que permanece `NOT_RECOVERED` por ausência do notebook de transferência:** Checkpoint exato de gênero usado como pai (presumivelmente `best_convnext_classifier_fast_phase4_2.pt`, 2.702 classes), código exato de substituição da camada `fc` (2.702 → 13.683), reinicialização do otimizador entre fases, taxa de *dropout* efetiva, e se houve *learning rates* diferenciais entre backbone e cabeça (o PDF v2 descreve Fase 1 de 8 épocas com backbone congelado e `lr=1e-3`, seguida de descongelamento total nas Fases 2–6).

### Cadeia real de proveniência

```mermaid
flowchart LR
    RG["ResNet50 Genus<br/>best_resnet_classifier__fast_phase4.pt<br/>(2,702 classes | ab initio)"]
    RS["ResNet50 Species<br/>best_resnet_classifier__fast_phase4.pt<br/>(13,683 classes | ab initio)"]
    RF["ResNet50_F<br/>finetune_noise_14.pt<br/>(13,683 classes | FT ep. 14/15)"]

    CG["ConvNeXt Genus<br/>best_convnext_classifier_fast_phase4_2.pt<br/>(2,702 classes | ab initio)"]
    CZ["ConvNeXt_Z<br/>best_convnext_phase3_restarts_v2.pt<br/>(13,683 classes | ab initio)"]
    CT["ConvNeXt_T<br/>best_convnext_classifier_fast_phase4_2_restarts.pt<br/>(13,683 classes | transfer)"]
    CF["ConvNeXt_F<br/>finetune_noise_7.pt<br/>(13,683 classes | FT ep. 7/15)"]

    RS -->|"VERIFIED_EXECUTED<br/>(finetune_resnet50_species.ipynb)"| RF
    CG -.->|"Reportado no manuscrito<br/>(notebook base NOT_RECOVERED)"| CT
    CT -->|"VERIFIED_EXECUTED<br/>(finetune_convnext_species.ipynb)"| CF
```

---

## 6. Regularização e Otimização

### 6.1. Dropout (`DIVERGENT`)
1. **Default da assinatura da classe (`short/utils/models.py:L179,L275,L282,L306`):** `dropout_rate=0.3` (`VERIFIED_CODE`).
2. **Notebooks históricos de avaliação e fine-tuning em `short/` e `long/`:**
   - `short/analize_convnext.ipynb` (células 13, 17, 21, 25, 29, 31): `0.5` para `ResNet50` (Genus/Species) e `0.7` para todas as variantes `ConvNeXt`.
   - `short/finetune_convnext_species.ipynb`: célula 7 instancia `convnext_tiny_1d(..., dropout_rate=0.7)` (com comentário contraditório `# Instancia com Dropout 0.5`), enquanto a **célula 9** (que executou efetivamente o fine-tuning) instancia `dropout_rate=0.5`.
   - `short/finetune_resnet50_species.ipynb` (célula 9): `dropout_rate=0.5`.
   - `long/cnn-long-voter.ipynb` (célula 9) e `long/cnn-long-voter-compare.ipynb` (célula 7): `0.5` para `ConvNeXt_Z`, `ConvNeXt_T` e `ResNet50`; `0.7` para `ConvNeXt_F`.
3. **Configuração modular atual (`configs/models.yaml`, `src/viral_cnn/models/registry.py:L38-L168`):** `0.5` para todas as variantes ResNet50 e **`0.7`** para todas as variantes ConvNeXt (`DIVERGENT` da célula 9 de `finetune_convnext_species.ipynb`).
4. **Modo de avaliação nas inferências atuais (`VERIFIED_EXECUTED`):** `model.eval()` é explicitamente chamado em `src/viral_cnn/eval/runner.py:L151,L398`, `src/viral_cnn/inference/voter.py:L157` e `src/viral_cnn/training/trainer.py:L373`, garantindo que o *dropout* permaneça desativado em todas as avaliações.

### 6.2. Label smoothing (`DIVERGENT`)
- **Fine-tuning histórico (`finetune_*_species.ipynb`, célula 9):** `torch.nn.CrossEntropyLoss(label_smoothing=0.1)` sem pesos por classe (`VERIFIED_EXECUTED`).
- **Modelos base:** `configs/models.yaml` declara `label_smoothing: 0.1` para todos os 7 modelos, enquanto o PDF v2 (Seções 2.7.1–2.7.5) declara *cross-entropy* padrão ($\alpha = 0$) para ResNet50 (Genus e Species) e ConvNeXt (Genus), e *label smoothing* ($\alpha = 0{,}1$) apenas nas fases finais de ConvNeXt_Z (Fases 3–5) e ConvNeXt_T (Fases 5–6). Sem os notebooks base, trata-se de `DIVERGENT` / `NOT_RECOVERED`, constituindo fator relevante na interpretação de diferenças de confiança e calibração (ECE/Brier/NLL).

### 6.3. Otimizadores, schedulers, *gradient clipping* e AMP
- **Otimizador:** `torch.optim.AdamW` com `betas=(0.9, 0.999)` e `eps=1e-8` (padrões do PyTorch, não sobrescritos em `finetune_*_species.ipynb`, célula 9 — `VERIFIED_EXECUTED`).
- **Scheduler no fine-tuning histórico (`DIVERGENT`):** `CosineAnnealingLR(optimizer, T_max=len(train_loader)*15, eta_min=1e-7)` instanciado com $T_{\max}$ em **passos**, mas atualizado via `lr_scheduler.step()` **por época** (célula 8). Resultado efetivo: taxa de aprendizado praticamente constante em `5e-5` durante todas as 15 épocas.
- **Schedulers nos modelos base (`OneCycleLR`, `CosineAnnealingLR`, `CosineAnnealingWarmRestarts`):** `short/utils/train_test.py:L155,L325-L327,L378-L379` suporta atualização tanto por batch (`scheduler_by_epoch=False`) quanto por época (`scheduler_by_epoch=True`), mas os parâmetros exatos de cada fase base (`div_factor`, `final_div_factor`, `total_steps`, `T_0`, `T_mult`, `scheduler_by_epoch`) são `NOT_RECOVERED` na ausência dos notebooks originais.
- **Gradient clipping (distinção entre treinamento base, fine-tuning histórico e módulo C05):**
  - **Utilitário histórico de treinamento base (`short/utils/train_test.py:L149,L311-L313` e `short/utils/train_test-bkp.py:L120,L217-L218`):** Implementa `grad_clip_norm` opcional com `scaler.unscale_(optimizer)` seguido de `torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)` (`VERIFIED_CODE`). Isso confirma que o pipeline base que treinou `ConvNeXt` e `ResNet50` suportava *gradient clipping* (compatível com o valor `1.0` reportado para o treino base do ConvNeXt), embora os notebooks base de chamada não estejam salvos em `short/` nem em `long/` (`NOT_RECOVERED` os valores exatos passados por fase).
  - **Notebooks históricos de *noise-aware fine-tuning* (`short/finetune_convnext_species.ipynb` e `short/finetune_resnet50_species.ipynb`, célula 8, L68–L75):** Confirmadamente **sem** `clip_grad_norm_` (`scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()`, `VERIFIED_EXECUTED`, `DIVERGENT` da afirmação de `1.0` em todas as etapas no manuscrito).
  - **Módulo C05 atual (`src/viral_cnn/training/config.py:L55` e `trainer.py:L159-L172`):** Define `grad_clip_norm = 1.0` como padrão (`IMPLEMENTED_NOT_RUN`).
- **AMP:** `torch.amp.autocast('cuda')` + `torch.amp.GradScaler('cuda')` confirmados em `train_test.py:L165,L291` e em ambos os notebooks de fine-tuning (`VERIFIED_EXECUTED`), além de `torch.set_float32_matmul_precision('high')` (TF32) na célula 0.

---

## 7. Noise-Aware Fine-Tuning

### 7.1. Verificação ponto a ponto dos hiperparâmetros (`short/finetune_resnet50_species.ipynb` e `short/finetune_convnext_species.ipynb`)

| Parâmetro | Manuscrito v2 | `ResNet50_F` (código real) | `ConvNeXt_F` (código real) | Estado |
|---|---|---|---|---|
| Checkpoint pai | `resnet_clean_species` / `convnext_transfer_species` | `best_resnet_classifier__fast_phase4.pt` | `best_convnext_classifier_fast_phase4_2_restarts.pt` | `VERIFIED_EXECUTED` |
| Checkpoint avaliado | — | `finetune_noise_14.pt` (época 14) | `finetune_noise_7.pt` (época 7) | `VERIFIED_EXECUTED` |
| Critério de seleção | Menor validation loss | Pós-hoc/manual (salva toda época; sem `best_val_loss`) | Pós-hoc/manual (salva toda época; sem `best_val_loss`) | `DIVERGENT` |
| Épocas configuradas | 15 | 15 (`NUM_EPOCHS_FINETUNE = 15`) | 15 (`NUM_EPOCHS_FINETUNE = 15`; concluídas 15/15) | `VERIFIED_EXECUTED` |
| Batch size (treino/val) | 4.096 | `4096` (sobrescreve `2048` na célula 0) | `4096` | `VERIFIED_EXECUTED` |
| Otimizador | AdamW | `optim.AdamW` (`betas=(0.9,0.999)`, `eps=1e-8`) | `optim.AdamW` (`betas=(0.9,0.999)`, `eps=1e-8`) | `VERIFIED_EXECUTED` |
| Learning rate inicial | $5 \times 10^{-5}$ | `5e-5` | `5e-5` | `VERIFIED_EXECUTED` |
| Weight decay | $1 \times 10^{-4}$ | `1e-4` | `1e-4` | `VERIFIED_EXECUTED` |
| Label smoothing | 0,1 | `0.1` (`CrossEntropyLoss(label_smoothing=0.1)`) | `0.1` (`CrossEntropyLoss(label_smoothing=0.1)`) | `VERIFIED_EXECUTED` |
| Dropout | não especificado | `0.5` | `0.5` (`DIVERGENT` de `0.7` em `models.yaml`) | `DIVERGENT` |
| Scheduler | `CosineAnnealingLR`, $\eta_{\min}=10^{-7}$ | `T_max=len(train_loader)*15` com `step()` **por época** (LR efetiva $\approx 5\times 10^{-5}$) | Idêntico (LR efetiva $\approx 5\times 10^{-5}$) | `DIVERGENT` |
| Gradient clipping | 1,0 | **Ausente** | **Ausente** | `DIVERGENT` |
| AMP | Habilitado | `autocast('cuda')` + `GradScaler('cuda')` + `torch.compile` | `autocast('cuda')` + `GradScaler('cuda')` + `torch.compile` | `VERIFIED_EXECUTED` |
| Backbone | Totalmente treinável | Totalmente treinável | Totalmente treinável | `VERIFIED_EXECUTED` |
| Corrupção $\epsilon$ | 0,05 fixo | `NOISE_RATE_TRAIN = 0.05` (treino e validação) | `NOISE_RATE_TRAIN = 0.05` (treino e validação) | `VERIFIED_EXECUTED` |

### 7.2. Protocolo de corrupção durante o fine-tuning (`VERIFIED_EXECUTED` / `DIVERGENT` da avaliação modular)
- Aplicada **online a cada batch** tanto no treinamento quanto na validação, com taxa nominal fixa $\epsilon = 0{,}05$ (sem mistura de sequências limpas e sem outra *data augmentation*).
- Máscaras regeneradas a cada batch/época via RNG global da GPU (`torch.rand` / `torch.randint`), sem reinicialização de semente.
- **Preservação de tokens não canônicos ausente (`DIVERGENT`):** `inject_noise` (célula 5) não mascarava tokens `index == 4`. Assim, a taxa esperada de mutação efetiva de **3,75%** ($0{,}75 \times 0{,}05$) aplica-se estritamente às posições canônicas `{A, C, G, T}`; sobre todas as 512 posições com fração $p_{\text{pad}}$ de padding/ambiguidade, a taxa esperada era $(0{,}75 + 0{,}25\,p_{\text{pad}}) \times 0{,}05$.

---

## 8. Ambiente e Reprodutibilidade — Notas 03, 13 e 49

- **Execuções independentes de treinamento:** Exatamente **1 execução** por configuração de modelo (`training_variability_estimated = False` em `src/viral_cnn/m02_workflow.py:L18`).
- **Sementes e determinismo:** Nos notebooks de fine-tuning (`short/finetune_*_species.ipynb`), **nenhuma semente** (`random.seed`, `np.random.seed`, `torch.manual_seed`) é definida na célula 0–9, nem `torch.use_deterministic_algorithms`. Nos modelos base, as sementes de treinamento são `NOT_RECOVERED`.
- **Ambiente de treinamento histórico vs. ambiente atual de avaliação:**
  - **Treinamento base:** GPU exata por fase, PyTorch e CUDA são `NOT_RECOVERED` nos arquivos do repositório (Nota 13 requer preenchimento a partir de registros externos dos autores ou declaração explícita de não recuperação por fase).
  - **Fine-tuning histórico (`short/finetune_*_species.ipynb`, stdout célula 0):** Executado no ambiente `/home/mlima/workspace/envs/rapids-new` com **Python 3.12**, **PyTorch $\ge 2.9$** (evidenciado pelo aviso de depreciação TF32 `deprecated after Pytorch 2.9` no stdout) e `torch.set_float32_matmul_precision('high')` + AMP; modelo exato de GPU `NOT_RECOVERED` no notebook.
  - **Avaliação modular atual (`m02-97c51b52e5344e58/short/01/manifest.json`):** Python `3.12.9`, PyTorch `2.10.0.dev20250926+cu128`, CUDA `12.8`, NumPy `2.2.6`, Pandas `2.3.2`, Dask `2025.7.0`, cuDF `25.08.00`, PyArrow `19.0.1` (`VERIFIED_EXECUTED`). A presença de uma GPU RTX PRO 6000 Blackwell no ambiente de avaliação **não** comprova seu uso no treinamento histórico.
- **Separação das fontes de incerteza (Nota 49):** Os intervalos de confiança de 95% reportados (`c04_stratified_fragment_v1`, 2.000 reamostragens de fragmentos) estimam **exclusivamente incerteza amostral do conjunto de teste**, não variabilidade entre sementes de treinamento (1 execução) nem variabilidade entre realizações de corrupção (1 realização por $\epsilon$).

---

## 9. Comparabilidade das Configurações — Nota 58

| Fator | ResNet50 (Species) | ResNet50_F | ConvNeXt_Z | ConvNeXt_T | ConvNeXt_F | Controlado? |
|---|---|---|---|---|---|---|
| Parâmetros totais (`table2_profiling.csv`) | `43,99 M` (`15,96 M` backbone) | `43,99 M` | `164,01 M` (`135,98 M` backbone) | `164,01 M` | `164,01 M` | **Não** (~3,7× total; ~8,5× backbone) |
| Épocas próprias (PDF v2 / FT) | 154 (`NOT_RECOVERED`) | +14/15 (`VERIFIED_EXECUTED`) | 95 (`NOT_RECOVERED`) | 117 (`NOT_RECOVERED`) | +7/15 (`VERIFIED_EXECUTED`) | **Não** |
| Épocas acumuladas (incluindo pai) | 154 | 168 | 95 | 250 (133 Genus + 117 Species) | 257 | **Não** |
| Inicialização | Do zero | `resnet_clean_species` | Do zero | Transfer de `convnext_genus` | `convnext_transfer_species` | **Não** |
| Label smoothing (base) | 0 (PDF) / 0,1 (`models.yaml`) | 0,1 | 0,1 (Fases 3–5, PDF) | 0,1 (Fases 5–6, PDF) | 0,1 | **Não** |
| Schedulers e LRs | `OneCycle` + `Cosine` + `WarmRestarts` ($\eta_{\max} \le 10^{-4}$) | `Cosine` (~constante `5e-5`) | `OneCycle` ($\eta_{\max}=4\times 10^{-3}$) + `Cosine` + `WarmRestarts` | Fixo + `Cosine` + `WarmRestarts` ($\eta_{\max} \le 10^{-3}$) | `Cosine` (~constante `5e-5`) | **Não** |
| Execuções independentes | 1 | 1 | 1 | 1 | 1 | Igual (=1), sem variância |

**Status do protocolo controlado C05 (`docs/controlled_architecture_experiment.md`):** `c05_controlled_scratch_v1` está **`NOT_RUN`** (`IMPLEMENTED_NOT_RUN` no código `src/viral_cnn/training/`). Portanto, os resultados atuais comparam **configurações completas de classificadores**, e não o efeito causal isolado da arquitetura ResNet50 vs. ConvNeXt.

---

## 10. Auditoria Bibliográfica — Notas 18, 19 e 20

### 10.1. Inventário de `paper/references.bib` (8 entradas atuais)

| Método / Referência | Necessidade (Nota) | Presente em `paper/references.bib`? | Seção alvo | Ação |
|---|---|---|---|---|
| AdamW — Loshchilov & Hutter (ICLR 2019) | Nota 18 | **Sim** (`loshchilov2019decoupled`) | 2.7 | Manter e citar |
| Warmup — Gotmare et al. (ICLR 2019) | Notas 19, 20 | **Sim** (`gotmare2019closer`, já atualizada para ICLR 2019!) | 2.7 | Manter sem atribuir afirmações sobre alta cardinalidade viral |
| `toledo2020case` | Notas 19, 20 | **Não** (já removida do `.bib`) | — | Manter removida (não trata de warmup; chave/ano divergiam `2020` vs `2019`) |
| Label smoothing — Szegedy et al. (CVPR 2016) | Nota 18 | **Não** | 2.7 | Adicionar ao `.bib` |
| SGDR / Warm restarts — Loshchilov & Hutter (ICLR 2017) | Nota 18 | **Não** | 2.7 | Adicionar ao `.bib` |
| One-cycle policy — Smith & Topin (2019) | Nota 18 | **Não** | 2.7 | Adicionar ao `.bib` |
| Mixed precision (AMP) — Micikevicius et al. (ICLR 2018) | Nota 18 | **Não** | 2.7 | Adicionar ao `.bib` |
| Dropout — Srivastava et al. (JMLR 2014) | Nota 18 | **Não** | 2.7 | Adicionar ao `.bib` |
| LayerNorm, GELU, LayerScale, PyTorch, Dask | Nota 18 | **Não** | **2.4 e 2.5** | Registrar e adicionar nas Seções 2.4/2.5 |

### 10.2. Entradas BibTeX verificáveis sugeridas para `paper/references.bib`

```bibtex
@inproceedings{szegedy2016rethinking,
  title={Rethinking the Inception Architecture for Computer Vision},
  author={Szegedy, Christian and Vanhoucke, Vincent and Ioffe, Sergey and Shlens, Jon and Wojna, Zbigniew},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={2818--2826},
  year={2016}
}

@inproceedings{loshchilov2017sgdr,
  title={{SGDR}: Stochastic Gradient Descent with Warm Restarts},
  author={Loshchilov, Ilya and Hutter, Frank},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2017}
}

@inproceedings{smith2019super,
  title={Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates},
  author={Smith, Leslie N. and Topin, Nicholay},
  booktitle={Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications},
  volume={11006},
  pages={369--386},
  organization={SPIE},
  year={2019}
}

@inproceedings{micikevicius2018mixed,
  title={Mixed Precision Training},
  author={Micikevicius, Paulius and Narang, Sharan and Alben, Jonah and Diamos, Gregory and Elsen, Erich and Garcia, David and Ginsburg, Boris and Houston, Michael and Kuchaiev, Oleksii and Venkatesh, Ganesh and Wu, Hao},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2018}
}

@article{srivastava2014dropout,
  title={Dropout: A Simple Way to Prevent Neural Networks from Overfitting},
  author={Srivastava, Nitish and Hinton, Geoffrey and Krizhevsky, Alex and Sutskever, Ilya and Salakhutdinov, Ruslan},
  journal={Journal of Machine Learning Research},
  volume={15},
  number={56},
  pages={1929--1958},
  year={2014}
}
```

---

## 11. Cruzamento Individual das Notas de Revisão

| Nota | Evidência recuperada | Situação atual | Alteração textual necessária | Análise complementar | Novo experimento | Decisão dos coautores | Critério objetivo de conclusão |
|---|---|---|---|---|---|---|---|
| **02** | `configs/models.yaml`, `m02-97c51b52e5344e58`, `c03-20261107-03` | Parcialmente atendida | Enquadrar Seção 2.7 como proveniência dos 7 classificadores avaliados (sem reivindicar otimização universal) | Não | Não | Confirmar escopo enxuto da Seção 2.7 | Seção 2.7 concisa e focada nos 7 checkpoints avaliados |
| **03** | `m02_workflow.py:L18` (`training_variability_estimated=False`), 1 checkpoint/modelo | Confirmado: 1 execução/modelo | Declarar explicitamente 1 execução de treinamento por configuração e ausência de variância entre sementes | Não | Opcional (não obrigatório para fechar redação) | Confirmar que não haverá retreinamento multi-semente | Declaração explícita na Seção 2.7 e Limitações |
| **13** | Stdout `finetune_*` (PyTorch $\ge 2.9$, Python 3.12); `m02` manifest (avaliação); GPU histórica `NOT_RECOVERED` | Incompleta para fases base | Separar ambiente de avaliação do ambiente histórico; listar GPU por fase somente onde comprovada e marcar demais como não registradas | Consultar logs externos dos autores, se existirem | Não | Coautores fornecerem tabela de GPUs históricas ou aprovarem declaração de lacuna | Tabela D suplementar sem atribuição indevida de hardware |
| **15** | `short/finetune_*_species.ipynb` c5, c8, c9; `docs/section_2_6_methodological_audit.md` | Pendente de reordenação | Definir corrupção (Seção 2.6) antes do *noise-aware fine-tuning* (Seção 2.7.3) e explicitar que o fine-tuning histórico não mascarava padding | Não | Não | Não | Ordem 2.6 $\to$ 2.7 sem referências adiantadas |
| **17** | `short/utils/train_test.py`, `short/finetune_*_species.ipynb`, `docs/dataset_manifest.md`, PDF v2 | Divergências identificadas (batch size base `NOT_RECOVERED`; FT `4096`; seleção pós-hoc no FT; orçamentos assimétricos) | Informar batch size (4.096 no FT; base se recuperado), seleção por `val_loss` no utilitário base vs. seleção pós-hoc no FT, e mover cronogramas fase-a-fase para o suplemento | Recuperar notebooks base fora do Git, se existirem | Não | Confirmar se os notebooks base ainda existem no cluster | Texto da Seção 2.7 + Tabela B/C suplementares coerentes com as evidências |
| **18** | `paper/references.bib` (faltam 5 refs da Seção 2.7) | Pendente | Citar AdamW, label smoothing, SGDR, OneCycleLR, AMP e Dropout na Seção 2.7 (e LayerNorm/GELU/LayerScale/PyTorch/Dask nas 2.4–2.5) | Não | Não | Não | 5 entradas adicionadas ao `.bib` e citadas |
| **19** | `paper/references.bib` (`gotmare2019closer`), PDF v2 Nota 19 | Parcialmente atendida | Usar `gotmare2019closer` apenas para fundamentar estabilização geral de otimização via warmup, sem extrapolação para alta cardinalidade viral | Não | Não | Não | Redação sem extrapolação não sustentada |
| **20** | `paper/references.bib` (`gotmare2019closer` já em ICLR 2019; `toledo2020case` ausente) | Atendida no `.bib` | Garantir que `toledo2020case` não apareça no texto final e usar `\cite{gotmare2019closer}` | Não | Não | Não | Zero ocorrências de `toledo2020case` ou `gotmare2018closer` |
| **49** | `src/viral_cnn/eval/uncertainty.py`, `m02_workflow.py:L18` | Confirmado | Explicitar que ICs de bootstrap (2.000 fragmentos) não medem variabilidade entre sementes de treinamento | Não | Não | Não | Distinção explícita em Métodos e Limitações |
| **58** | `docs/controlled_architecture_experiment.md` (`c05_controlled_scratch_v1 = NOT_RUN`), Tabela C | Confirmado como fator de confusão | Incluir parágrafo explícito nas Limitações declarando comparação de configurações completas, não efeito causal isolado | Não | Opcional (`c05_controlled_scratch_v1`) | Confirmar manutenção sem retreinamento controlado | Parágrafo de Limitações aprovado |

---

## 12. Divergências e Informações Não Recuperadas

1. **`NOT_RECOVERED` — Notebooks e logs originais dos 5 modelos base:** `ResNet50 Genus`, `ResNet50 Species`, `ConvNeXt Genus`, `ConvNeXt_Z` e `ConvNeXt_T` não possuem notebooks de treino no Git (`cnn_metagenome`). Permanecem não recuperados: batch size exato do treino base, congelamento do backbone no warmup dos modelos *ab initio*, época exata dos checkpoints `best_*.pt`, valores finais de `val_loss`, parâmetros completos de `OneCycleLR`/`CosineAnnealingWarmRestarts`, sementes e GPU exata por fase.
2. **`DIVERGENT` — Gradient clipping no fine-tuning:** Manuscrito declara `1.0`, mas `short/finetune_*_species.ipynb` não executa *gradient clipping*.
3. **`DIVERGENT` — Scheduler `CosineAnnealingLR` no fine-tuning:** `T_max = len(train_loader) * 15` com `step()` chamado por época manteve a LR constante em $\approx 5\times 10^{-5}$ (nunca decaiu a $10^{-7}$).
4. **`DIVERGENT` — Seleção de checkpoint no fine-tuning:** `train_noise_aware` não rastreava `best_val_loss`; `finetune_noise_14.pt` e `finetune_noise_7.pt` foram selecionados pós-hoc, sem log completo das 15 épocas salvo nos notebooks.
5. **`DIVERGENT` — Dropout do ConvNeXt:** `0.3` (default da classe) vs. `0.5` (`finetune_convnext_species.ipynb`) vs. `0.7` (`configs/models.yaml`).
6. **`DIVERGENT` — Label smoothing e schedulers em `configs/models.yaml` vs. PDF v2:** `models.yaml` atribui `label_smoothing: 0.1` e `CosineAnnealingLR` a todos os 7 modelos, divergindo das fases descritas no PDF v2.
7. **`DIVERGENT` — Numeração de fases nos nomes dos checkpoints ConvNeXt:** `best_convnext_phase3_restarts_v2.pt` (PDF lista 5 fases) e `best_convnext_classifier_fast_phase4_2_restarts.pt` (PDF lista 6 fases).
8. **`DIVERGENT` — Máscara de padding no fine-tuning histórico:** `inject_noise` corrompia posições `index == 4` (taxa $3{,}75\%$ exata apenas em bases canônicas `ACGT`).

---

## 13. Informações Prontas para Incorporação no Manuscrito

- Proveniência verificada dos 7 checkpoints avaliados, com diferenciação entre os 5 modelos base (4 *ab initio* + 1 *transfer learning* Genus→Species) e os 2 modelos submetidos a *noise-aware fine-tuning* (`ResNet50_F` a partir de `ResNet50 Species`; `ConvNeXt_F` a partir de `ConvNeXt_T`).
- Condições verificadas do *noise-aware fine-tuning*: 15 épocas configuradas, `batch_size = 4.096`, `AdamW` ($\text{lr} = 5\times 10^{-5}$, `weight_decay` $= 10^{-4}$), `CrossEntropyLoss(label_smoothing=0.1)`, `dropout = 0.5`, AMP (`autocast` + `GradScaler`) com `torch.compile`, sem *gradient clipping*, `CosineAnnealingLR` atualizado por época com $T_{\max}$ em passos (LR efetivamente constante em $5\times 10^{-5}$), corrupção online $\epsilon = 0{,}05$ em treino e validação (taxa esperada $3{,}75\%$ sobre bases canônicas, sem máscara de padding), checkpoints avaliados das épocas 14 (`ResNet50_F`) e 7 (`ConvNeXt_F`).
- Declaração explícita de **1 execução de treinamento por configuração**, separando incerteza amostral do bootstrap (fragmentos) de variabilidade entre sementes de treino.
- Enquadramento das diferenças de parâmetros (`43,99 M` vs. `164,01 M`), orçamento de épocas e tamanho de datasets (`13,65 M` vs. `6,53 M` fragmentos de treino) como fatores de confusão na seção de Limitações.
- Inclusão das 5 referências metodológicas faltantes em `paper/references.bib` e uso restrito de `gotmare2019closer`.

---

## 14. Informações Destinadas ao Material Suplementar

- **Tabela A:** Proveniência completa dos 7 checkpoints, incluindo caminhos relativos e hashes SHA-256 observados.
- **Tabela B:** Cronogramas fase a fase completos dos 7 modelos, com status explícito de evidência por linha (`VERIFIED_EXECUTED` vs. `NOT_RECOVERED` no repositório).
- **Tabela C:** Orçamento comparativo (épocas próprias, acumuladas, amostras processadas por época em Genus vs. Species, atualizações observadas no fine-tuning e número de execuções).
- **Tabela D:** Ambiente de software e hardware separando treinamento histórico vs. avaliação atual.
- **Tabela E:** Registro transparente de divergências entre implementação histórica, `configs/models.yaml` e manuscrito v2.

---

## 15. Análises Complementares Eventualmente Necessárias

1. **Recuperação documental (sem novo treino):** Verificar se os notebooks ou logs originais dos 5 modelos base ainda existem no servidor remoto (`/home/mlima/workspace`) fora do Git, para recuperar batch size base, congelamento do warmup, época dos `best_*.pt`, GPUs históricas e reconciliar os nomes `phase3_restarts_v2` / `phase4_2_restarts`.
2. **Saneamento de registro (opcional, pós-auditoria):** Atualizar `configs/models.yaml` para corrigir `dropout_rate` do `ConvNeXt_F` (`0.5`) e refletir o status `unverified` para `label_smoothing` e `scheduler` nos modelos base sem log.
3. **Experimento controlado (estritamente opcional):** Executar `c05_controlled_scratch_v1` somente se os revisores exigirem isolamento causal da arquitetura sob orçamento e regularização idênticos (não obrigatório para fechar a redação desde que a limitação seja declarada).

---

## Tabelas Consolidadas

### Tabela A — Proveniência dos modelos

| Model | Taxonomic rank | Initialization | Parent checkpoint | Evaluated checkpoint | Selection criterion | Evidence |
|---|---|---|---|---|---|---|
| ResNet50 | Genus (2,702) | From scratch (PyTorch default) | None | `cnn_kraken_genus/best_resnet_classifier__fast_phase4.pt` (`7e482ad0...`) | Minimum validation loss (`train_test.py:L459`, exact epoch `NOT_RECOVERED`) | `VERIFIED_CODE` / `NOT_RECOVERED` (base log) |
| ResNet50 | Species (13,683) | From scratch (PyTorch default) | None | `cnn_kraken_species/checkpoints/best_resnet_classifier__fast_phase4.pt` (`8512a2b6...`) | Minimum validation loss (`train_test.py:L459`, exact epoch `NOT_RECOVERED`) | `VERIFIED_CODE` / `NOT_RECOVERED` (base log) |
| ResNet50_F | Species (13,683) | Noise-aware FT | `best_resnet_classifier__fast_phase4.pt` | `cnn_kraken/checkpoint_finetune_resnet/finetune_noise_14.pt` (`5f716c62...`) | Post-hoc/manual from per-epoch saves (epoch 14/15; no `best_val_loss` tracker) | `VERIFIED_EXECUTED` (`finetune_resnet50_species.ipynb`) / `DIVERGENT` |
| ConvNeXt | Genus (2,702) | From scratch (PyTorch default) | None | `cnn_kraken/checkpoint_genus_conv/best_convnext_classifier_fast_phase4_2.pt` (`844f523b...`) | Minimum validation loss (`train_test.py:L459`, exact epoch `NOT_RECOVERED`) | `VERIFIED_CODE` / `NOT_RECOVERED` (base log) |
| ConvNeXt_Z | Species (13,683) | From scratch (PyTorch default) | None | `cnn_kraken/checkpoint_species_conv_zero/best_convnext_phase3_restarts_v2.pt` (`6a50a4ed...`) | Minimum validation loss (`train_test.py:L459`, phase/epoch `DIVERGENT` vs PDF) | `VERIFIED_CODE` / `NOT_RECOVERED` (base log) |
| ConvNeXt_T | Species (13,683) | Genus→Species transfer | `best_convnext_classifier_fast_phase4_2.pt` (reported) | `cnn_kraken/checkpoint_transfer_species_conv/best_convnext_classifier_fast_phase4_2_restarts.pt` (`a2e20bd0...`) | Minimum validation loss (`train_test.py:L459`, phase/epoch `DIVERGENT` vs PDF) | `VERIFIED_CODE` / `NOT_RECOVERED` (transfer log) |
| ConvNeXt_F | Species (13,683) | Noise-aware FT | `best_convnext_classifier_fast_phase4_2_restarts.pt` | `cnn_kraken/checkpoint_transfer_species_conv/finetune_noise_7.pt` (`6d31351a...`) | Post-hoc/manual from per-epoch saves (epoch 7/15; no `best_val_loss` tracker) | `VERIFIED_EXECUTED` (`finetune_convnext_species.ipynb`) / `DIVERGENT` |

### Tabela B — Cronogramas completos para o suplemento

| Model | Phase | Configured epochs | Completed epochs | Batch size | Optimizer | Scheduler | Initial LR | Maximum LR | Minimum LR | Weight decay | Dropout | Label smoothing | Backbone frozen | AMP | Evidence |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---:|---|---|---|
| ResNet50 (Genus) | P1 Warmup | 13 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | OneCycleLR (`pct_start=0.3`) | `NOT_RECOVERED` | `5e-6` | `NOT_RECOVERED` | `0.07` | `NOT_RECOVERED` | `0.0` (PDF) / `0.1` (`models.yaml`) | `NOT_RECOVERED` | Yes (PDF) | `NOT_RECOVERED` (PDF only) |
| ResNet50 (Genus) | P2 Init Opt | 40 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | CosineAnnealingLR | `3e-5` | `3e-5` | `1e-7` | `0.07` | `NOT_RECOVERED` | `0.0` (PDF) | No (PDF) | Yes (PDF) | `NOT_RECOVERED` (PDF only) |
| ResNet50 (Genus) | P3 Main Opt | 40 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | CosineAnnealingLR | `1e-4` | `1e-4` | `1e-7` | `0.07` | `NOT_RECOVERED` | `0.0` (PDF) | No (PDF) | Yes (PDF) | `NOT_RECOVERED` (PDF only) |
| ResNet50 (Genus) | P4 Warm Restarts | 64 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | CosineAnnealingWarmRestarts | `5e-5` | `5e-5` | `1e-7` | `0.07` | `NOT_RECOVERED` | `0.0` (PDF) | No (PDF) | Yes (PDF) | `NOT_RECOVERED` (PDF only) |
| ResNet50 (Species) | P1 Warmup | 10 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | OneCycleLR | `NOT_RECOVERED` | `5e-6` | `NOT_RECOVERED` | `0.07` | `NOT_RECOVERED` | `0.0` (PDF) | `NOT_RECOVERED` | Yes (PDF) | `NOT_RECOVERED` (PDF only) |
| ResNet50 (Species) | P2 Init Opt | 40 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | CosineAnnealingLR | `3e-5` | `3e-5` | `1e-7` | `0.07` | `NOT_RECOVERED` | `0.0` (PDF) | No (PDF) | Yes (PDF) | `NOT_RECOVERED` (PDF only) |
| ResNet50 (Species) | P3 Main Opt | 40 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | CosineAnnealingLR | `1e-4` | `1e-4` | `1e-7` | `0.07` | `NOT_RECOVERED` | `0.0` (PDF) | No (PDF) | Yes (PDF) | `NOT_RECOVERED` (PDF only) |
| ResNet50 (Species) | P4 Warm Restarts | 64 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | CosineAnnealingWarmRestarts | `5e-5` | `5e-5` | `1e-7` | `0.07` | `NOT_RECOVERED` | `0.0` (PDF) | No (PDF) | Yes (PDF) | `NOT_RECOVERED` (PDF only) |
| **ResNet50_F** | **Noise FT ($\epsilon=0.05$)** | **15** | **$\ge 14$** (ckpt ep. 14) | **4,096** | **AdamW** | **CosineAnnealingLR** ($T_{\max}$ in steps, stepped/epoch $\to \approx$ const.) | **`5e-5`** | **`5e-5`** | **$\approx 5\times 10^{-5}$** (cfg `1e-7`) | **`1e-4`** | **`0.5`** | **`0.1`** | **No** | **Yes** | **`VERIFIED_EXECUTED`** |
| ConvNeXt (Genus) | P1–P4 (13/40/40/40) | 133 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | OneCycle (`5e-6`), Cosine (`3e-5`, `1e-4`, `1e-6`) | per phase | `1e-4` | `1e-7` | `0.07` | `NOT_RECOVERED` | `0.0` (PDF) | `NOT_RECOVERED` (P1) | Yes (PDF) | `NOT_RECOVERED` (PDF only) |
| ConvNeXt_Z | P1–P5 (10/15/30/10/30) | 95 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | OneCycle (`1e-4`, `5e-6`, `4e-3`), Cosine (`1e-4`), WarmRestarts (`1e-3`, $T_0=10$) | per phase | `4e-3` | `1e-7` | `0.07` (`0.05` P3) | `NOT_RECOVERED` | `0.1` (P3–P5, PDF) | `NOT_RECOVERED` (P1–P2) | Yes (PDF) | `NOT_RECOVERED` / `DIVERGENT` (ckpt `phase3`) |
| ConvNeXt_T | P1–P6 (8/13/7/40/30/19) | 117 | `NOT_RECOVERED` | `NOT_RECOVERED` | AdamW | None (P1 `1e-3`), Cosine (`1e-5`, `3e-5`), WarmRestarts (`1e-4`, `1e-3`, `1e-4`) | per phase | `1e-3` | `1e-7` | `0.07` (`0.15` P2) | `NOT_RECOVERED` | `0.1` (P5–P6, PDF) | Yes (P1), No (P2–P6) | Yes (PDF) | `NOT_RECOVERED` / `DIVERGENT` (ckpt `phase4_2`) |
| **ConvNeXt_F** | **Noise FT ($\epsilon=0.05$)** | **15** | **15** (ckpt ep. 7) | **4,096** | **AdamW** | **CosineAnnealingLR** ($T_{\max}$ in steps, stepped/epoch $\to \approx$ const.) | **`5e-5`** | **`5e-5`** | **$\approx 5\times 10^{-5}$** (cfg `1e-7`) | **`1e-4`** | **`0.5`** | **`0.1`** | **No** | **Yes** | **`VERIFIED_EXECUTED`** |

### Tabela C — Comparação dos orçamentos

| Model | Own training epochs | Cumulative epochs | Optimization steps | Training samples processed | Training time | Independent training runs |
|---|---:|---:|---:|---:|---|---:|
| ResNet50 (Genus) | 157 (PDF, `NOT_RECOVERED`) | 157 | `NOT_RECOVERED` | $\approx 1{,}026\text{ M}$ (157 $\times$ 6,534,516) | `NOT_RECOVERED` | 1 |
| ResNet50 (Species) | 154 (PDF, `NOT_RECOVERED`) | 154 | `NOT_RECOVERED` | $\approx 2{,}102\text{ M}$ (154 $\times$ 13,650,160) | `NOT_RECOVERED` | 1 |
| **ResNet50_F** | **15 cfg / 14 sel.** (`VERIFIED_EXECUTED`) | 168 (base `NOT_RECOVERED`) | **48,692** (ep. 14) / **52,170** (15 ep.) | **191.1 M** (ep. 14) / **204.8 M** (15 ep.) | **~15 min/ep.** (~3.5–3.75 h) | 1 |
| ConvNeXt (Genus) | 133 (PDF, `NOT_RECOVERED`) | 133 | `NOT_RECOVERED` | $\approx 869\text{ M}$ (133 $\times$ 6,534,516) | `NOT_RECOVERED` | 1 |
| ConvNeXt_Z | 95 (PDF, `NOT_RECOVERED`) | 95 | `NOT_RECOVERED` | $\approx 1{,}297\text{ M}$ (95 $\times$ 13,650,160) | `NOT_RECOVERED` | 1 |
| ConvNeXt_T | 117 (PDF, `NOT_RECOVERED`) | 250 (133 Genus + 117 Species) | `NOT_RECOVERED` | $\approx 2{,}466\text{ M}$ (cumulativo nominal) | `NOT_RECOVERED` | 1 |
| **ConvNeXt_F** | **15 cfg / 7 sel.** (`VERIFIED_EXECUTED`) | 257 (base `NOT_RECOVERED`) | **~24,346** (ep. 7) / **~52,170** (15 ep.) | **95.6 M** (ep. 7) / **204.8 M** (15 ep.) | `NOT_RECOVERED` | 1 |

### Tabela D — Ambiente de treinamento

| Model | Phase | GPU | PyTorch | CUDA | Precision | Training seed | Evidence |
|---|---|---|---|---|---|---|---|
| 5 base models | Base phases | `NOT_RECOVERED` | `NOT_RECOVERED` | `NOT_RECOVERED` | AMP (PDF + `train_test.py`) | `NOT_RECOVERED` | `VERIFIED_CODE` (`train_test.py`) / `NOT_RECOVERED` |
| ResNet50_F & ConvNeXt_F | Noise-aware FT | `NOT_RECOVERED` | $\ge 2.9$ (Python 3.12, `rapids-new` env) | CUDA (exact ver. `NOT_RECOVERED`) | AMP + TF32 (`high`) + `torch.compile` | Not set (`None`) | `VERIFIED_EXECUTED` (`finetune_*.ipynb` cell 0 stdout) |
| All 7 models *(evaluation only)* | M02 / C02 / C03 eval | Cluster CUDA GPU (evaluation env) | `2.10.0.dev20250926+cu128` (Python `3.12.9`) | `12.8` | FP32 / AMP per audit | Eval seed `42` | `VERIFIED_EXECUTED` (`m02-97c51b52e5344e58/short/01/manifest.json`) |

### Tabela E — Divergências entre fontes

| Parameter | Historical implementation | Current registry (`models.yaml`) | Manuscript (v2 PDF / `.tex`) | Verified value | Status | Required action |
|---|---|---|---|---|---|---|
| Gradient clipping (Base vs. Noise FT) | Suportado em `short/utils/train_test.py:L311-L313` (treino base, notebooks base `NOT_RECOVERED`); **ausente** em `finetune_*.ipynb` c8 | `grad_clip_norm=1.0` em `src/viral_cnn/training/config.py:L55` (`IMPLEMENTED_NOT_RUN`) | `1.0` (todos os treinos) | Base: `VERIFIED_CODE` / `NOT_RECOVERED` chamada; Noise FT: **None** (`VERIFIED_EXECUTED`) | `DIVERGENT` | Restringir afirmação de gradient clipping (`1.0`) às fases base suportadas por `train_test.py` (sinalizando lacuna dos notebooks base) e remover a afirmação para o Noise FT |
| `CosineAnnealingLR` (Noise FT) | `T_max=len(loader)*15`, stepped **per epoch** | `CosineAnnealingLR` | Decays to `1e-7` | Effectively **constant `5e-5`** | `DIVERGENT` | Report actual per-epoch stepping behavior |
| Checkpoint selection (Noise FT) | Per-epoch save, no `best_val_loss` | `final_training_epoch_14` / `best_validation_epoch_7` | Minimum validation loss | Post-hoc/manual (ep. 14 & ep. 7) | `DIVERGENT` | State per-epoch saving and post-hoc selection |
| Dropout (`ConvNeXt_F`) | `0.5` (`finetune_convnext_species.ipynb` c9) | `0.7` | Not specified | **`0.5`** in Noise FT (`model.eval()` in eval) | `DIVERGENT` | Report `0.5` for FT; note `models.yaml` discrepancy |
| Label smoothing (base models) | `NOT_RECOVERED` (base notebooks absent) | `0.1` for all 7 | `0.0` (ResNet, ConvNeXt Genus); `0.1` (ConvNeXt Species late phases) | `0.1` verified only in Noise FT | `DIVERGENT` | Restrict verified claim to FT; mark base as reported/unrecovered |
| Padding corruption (Noise FT) | Corrupted (`index == 4` not masked) | Not specified | Implies $3.75\%$ overall | $3.75\%$ on `ACGT`; $(0.75+0.25p_{\text{pad}})\times 0.05$ overall | `DIVERGENT` | Qualify $3.75\%$ as canonical-base rate |
| `ConvNeXt_Z` / `ConvNeXt_T` phase count | Checkpoint names `phase3_restarts_v2` / `phase4_2_restarts` | `phase3_restart` / `phase4_restart` | 5 phases / 6 phases | `NOT_RECOVERED` without base notebooks | `DIVERGENT` | Reconcile with remote base notebooks or state checkpoint filenames transparently |

---

## 16. Proposta de Redação em Inglês Acadêmico (LaTeX)

> **Nota:** Lacunas que dependem de recuperação externa ou decisão dos coautores estão sinalizadas explicitamente com `% [GAP: ...]`.

```latex
\subsection{Model Training and Optimization}
\label{subsec:training_strategy}

\subsubsection{Model Training}
We evaluated seven 1D convolutional classifiers spanning two taxonomic ranks: two genus-level models ($C = 2{,}702$ classes; \texttt{ResNet50} and \texttt{ConvNeXt}) and five species-level models ($C = 13{,}683$ classes; \texttt{ResNet50}, \texttt{ResNet50\_F}, \texttt{ConvNeXt\_Z}, \texttt{ConvNeXt\_T}, and \texttt{ConvNeXt\_F}). All base models were trained once per configuration ($n = 1$ independent training run) on the 80\% training split ($6{,}534{,}516$ fragments for genus; $13{,}650{,}160$ fragments for species) using the AdamW optimizer \cite{loshchilov2019decoupled}, dropout regularization \cite{srivastava2014dropout}, automatic mixed-precision training \cite{micikevicius2018mixed}, and optional gradient-norm clipping in the shared base training utility (reported at threshold $1.0$, including for base \texttt{ConvNeXt} optimization). Following a multi-phase curriculum—combining initial learning-rate warmup to stabilize early optimization \cite{gotmare2019closer} via one-cycle scheduling \cite{smith2019super} with cosine annealing and warm-restart schedules \cite{loshchilov2017sgdr}—the shared training utility saved full-state resumption checkpoints each epoch and exported model weights upon achieving a new minimum validation loss on the 10\% validation split (the 10\% test split was never used for model selection). Detailed phase-by-phase schedules, nominal epoch budgets, and observed checkpoint SHA-256 hashes are consolidated in Supplementary Tables~S[X]--S[Y].
% [GAP: Base training notebooks for the five non-fine-tuned checkpoints are not archived in short/ or long/; confirm or omit base batch size, exact per-phase grad_clip_norm call arguments, warmup backbone-freezing status, exact historical GPU per phase, and reconciliation of phase numbering in ConvNeXt_Z (phase3_restarts_v2) and ConvNeXt_T (phase4_2_restarts).]

\subsubsection{Genus-to-Species Transfer Learning}
To obtain \texttt{ConvNeXt\_T}, the genus-level \texttt{ConvNeXt} backbone ($C = 2{,}702$) was adapted to species-level classification ($C = 13{,}683$) by replacing the linear classification head and continuing optimization on the species training split across a multi-phase schedule (117 species-level epochs following 133 genus-level epochs, incorporating label smoothing $\alpha = 0.1$ \cite{szegedy2016rethinking} in late phases; Supplementary Table~S[X]). In contrast, both \texttt{ResNet50} (species) and \texttt{ConvNeXt\_Z} were initialized from scratch using default PyTorch parameter initialization.
% [GAP: Exact head-adaptation script and optimizer-state reset logs for ConvNeXt_T are not archived in the repository; confirm whether the parent checkpoint was best_convnext_classifier_fast_phase4_2.pt.]

\subsubsection{Noise-Aware Fine-Tuning}
\label{subsubsec:noise_finetuning}
Noise-aware fine-tuning was applied to two species-level classifiers: \texttt{ResNet50\_F} was initialized from the clean-trained species checkpoint (\texttt{best\_resnet\_classifier\_\_fast\_phase4.pt}) and \texttt{ConvNeXt\_F} from the transfer-learned species checkpoint (\texttt{best\_convnext\_classifier\_fast\_phase4\_2\_restarts.pt}). All network parameters remained trainable with dropout set to $0.5$ in both models. Controlled nucleotide resampling (Section~\ref{subsec:corruption}) was generated online for every training and validation batch at a fixed nominal rate $\epsilon = 0.05$, corresponding to an expected $3.75\%$ effective substitution rate across canonical $\{\text{A},\text{C},\text{G},\text{T}\}$ positions. In these historical fine-tuning scripts, non-canonical padding tokens were not masked out during corruption, so selected padding positions were overwritten by uniform canonical bases at rate $\epsilon$.

Both models were configured for 15 fine-tuning epochs with batch size $4{,}096$ ($3{,}478$ optimizer updates per epoch observed for \texttt{ResNet50\_F}), AdamW (initial learning rate $5 \times 10^{-5}$, weight decay $1 \times 10^{-4}$), categorical cross-entropy with label smoothing $\alpha = 0.1$ \cite{szegedy2016rethinking}, automatic mixed precision \cite{micikevicius2018mixed}, and no gradient-norm clipping. Although a \texttt{CosineAnnealingLR} scheduler was configured with $T_{\max}$ equal to the total number of training batches across 15 epochs and $\eta_{\min} = 1 \times 10^{-7}$, it was stepped once per epoch rather than once per batch, leaving the learning rate effectively constant at $5 \times 10^{-5}$ throughout fine-tuning. Full training-state checkpoints were saved after each epoch without automated best-validation tracking; the evaluated checkpoints correspond to epoch 14 for \texttt{ResNet50\_F} (\texttt{finetune\_noise\_14.pt}) and epoch 7 for \texttt{ConvNeXt\_F} (\texttt{finetune\_noise\_7.pt}).
```

### Parágrafo curto sugerido para a seção de Limitações (Nota 58)

```latex
\paragraph{Uncontrolled Training Budgets and Architectural Confounding.}
Comparisons between 1D-ResNet50 and 1D-ConvNeXt reflect complete trained classifier configurations rather than an isolated causal comparison of backbone architectures. Beyond differing in parameter count ($43.99\text{ M}$ vs.\ $164.01\text{ M}$ at the species level), the evaluated checkpoints were produced under distinct epoch budgets (154 species epochs for \texttt{ResNet50}, 95 for \texttt{ConvNeXt\_Z}, and 117 species epochs following 133 genus epochs for \texttt{ConvNeXt\_T}, where genus epochs process $47.9\%$ as many fragments as species epochs), distinct learning-rate schedules, and non-identical regularization regimes. Moreover, each configuration was trained once ($n = 1$); the 95\% bootstrap confidence intervals reported for test metrics quantify fragment-level test-set sampling uncertainty for fixed checkpoints rather than training-seed variability. Because a controlled from-scratch comparison under matched compute and regularization (\texttt{c05\_controlled\_scratch\_v1}) has not been executed, performance and robustness differences should be interpreted strictly as properties of the evaluated model configurations.
```
