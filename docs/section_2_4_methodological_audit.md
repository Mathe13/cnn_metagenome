# Levantamento metodológico da seção 2.4

Data da inspeção: 13 de dezembro de 2026 (America/Sao_Paulo). Repositório: `cnn_metagenome`; HEAD inspecionado: `f9beec8`. Escopo: leitura de código, histórico Git, notebooks e saídas preservadas, manifestos, metadados de checkpoints e pequenos Parquets locais. Não foram executados treinamentos, inferências ou benchmarks, nem instaladas dependências.

## A. Resumo das informações recuperadas

A infraestrutura histórica lê arquivos Parquet particionados e produz lotes de índices inteiros; o modelo calcula a representação one-hot. As duas classes históricas carregam um arquivo inteiro por vez, respectivamente com cuDF e pandas/PyArrow. O treinamento com ruído configura o carregador CPU; o benchmark histórico redefine o carregador CPU pelo carregador cuDF antes do profiling. Não há Dask executando a iteração dessas classes, apesar do nome `DaskCuDFIntegerDataset`.

O percentual de 70% corresponde ao argumento `device_memory_limit` de `LocalCUDACluster`, calculado com uma capacidade de GPU digitada no notebook. Não corresponde a uma configuração explícita de RAM nem comprova um teto rígido sobre a memória de todos os processos. O uso de spill está habilitado; não há registro de seu volume efetivo.

Não foi possível atribuir as sete fases de treinamento à RTX A6000 ou à RTX PRO 6000. Existe um registro direto da PRO 6000 em um benchmark de outubro de 2026 e uma configuração comentada como A6000 na preparação de sequências longas. Esses registros não demonstram uma migração de treinamento entre GPUs. Os notebooks de treinamento limpo de ResNet/ConvNeXt e da transferência Genus→Species não foram encontrados no histórico Git consultado.

A alegação de zero-copy não está demonstrada: o carregador cuDF converte sequências para Arrow e listas Python na CPU, cria tensores CPU e copia rótulos para NumPy. Também não se pode inferir que `iloc` compartilhe buffers apenas pelo comentário do código.

Há três camadas distintas de evidência:

- **D — direta:** saída de execução preservada, conteúdo de artefato inspecionado ou operação explicitamente implementada. Código prova implementação; não prova sua execução em toda fase histórica.
- **I — indireta:** configuração, nome de checkpoint, metadados do kernel, inventário ou manifesto produzido em outra etapa. Não certifica o treinamento original.
- **F — inferida:** consequência técnica da implementação, explicitamente qualificada.

Os identificadores E abaixo permitem localizar a evidência. Células são numeradas a partir de 1, incluindo células vazias e Markdown; `execution_count` é indicado quando relevante. Caminhos são relativos à raiz do repositório.

| ID | Fonte e localização | Alcance |
|---|---|---|
| E1 | `short/utils/dna_dataset_2.py`, linhas 19–120 e 125–214 | D: implementação histórica das duas classes |
| E2 | `short/utils/dna_dataset_2-bkp.py`, linhas 12–100 | D: variante anterior, sem worker splitting e com contagem por leitura dos dados |
| E3 | `short/finetune_resnet50_species.ipynb`, células 1, 9 e 10; saída da célula 10 | D: configurações e execução parcial preservada; célula 10 tem `execution_count=null` apesar das saídas |
| E4 | `short/finetune_convnext_species.ipynb`, células 1, 9 e 10; célula 10, execução 12 | D: carregamento do baseline e retomada; nenhuma nova época nessa chamada |
| E5 | `short/benchmark.ipynb`, células 1–3 e 5–9; profiling nas células 7–9 | D: protocolo histórico, carregamento dos cinco checkpoints Species e resultados |
| E6 | `long/prepare database.ipynb`, células 2, 4, 7, 16, 25 e 31 | D: preparação NCBI long-sequence, não conversão comprovada dos CSVs Kraken de treino |
| E7 | `short/analize_convnext.ipynb`, célula 3; `long/cnn-long-voter.ipynb` e `long/long_loss_function.ipynb`, célula 3 | D: outro valor de capacidade e saída do cluster; não identifica GPU de treinamento |
| E8 | `short/benchmark_cnns_kraken2_blast_overlap.ipynb`, célula 32, execução 41, saída “Hardware atual” | D: ambiente do benchmark em `2026-10-02T12:06:30.351857+00:00` |
| E9 | `results_reproduction/runs/m02-97c51b52e5344e58/short/01/manifest.json` e `table2_profiling.csv`; notebook `notebooks/reproduction/short/01_benchmark_clean_and_noise.ipynb`, célula 5 | D: avaliação remota posterior; `is_smoke_test=false`, `scientific_reproduction_certified=false` |
| E10 | `results_reproduction/runs/m02-prof-31f78be7e582/short/01b/{manifest.json,table2_profiling.csv}`; notebook `01b_profiling_gpu_and_vram.ipynb`, células 2–3 | D: profiling CPU sintético, batch 2; não representa o benchmark original |
| E11 | `src/viral_cnn/training/profiler.py`, linhas 128–229; versão anterior em `9abe9f1:src/viral_cnn/training/profiler.py` | D: implementação atual e implementação referenciada por E9; `git_dirty=true` impede equivalência exata automática |
| E12 | `configs/models.yaml`, entradas das sete variantes; `configs/default_{species,genus}.yaml`; `requirements-cpu.txt`, linhas 1–20 | I: declarações posteriores, inclusive campos chamados `verified`; não equivalem a logs históricos |
| E13 | `short/utils/models.py`, linhas 94–119 | D: codificação one-hot dentro do modelo |
| E14 | `paper/BioData_Minning___Matheus.pdf`, seção 2.4, página impressa 6; `paper/manuscript_review.tex`, linhas 103 e 185; `src/viral_cnn/reporting/review_notes.json` | Referência editorial; não usada para comprovar execução |
| E15 | `paper/references.bib`, arquivo completo, oito entradas | D: ausência das referências PyTorch, Dask, Parquet, Arrow e RAPIDS |
| E16 | `results_reproduction/runs/c05-d6cf12333e6b/resnet50_finetune_species/outputs/{c05_manifest.json,manifest.json,training_history.csv}` e checkpoint `checkpoints/finetune_noise_last.pt` | D: execução sintética de uma época/um passo, CPU, suporte 16; não treinamento publicado |

**Limites do inventário.** Os CSVs brutos estão presentes: Species 5.326.209.167 bytes, Genus 2.570.544.541 bytes, Family 420.052.170 bytes (tamanhos observados, não contagens recalculadas). Os Parquets canônicos remotos com 256 arquivos por split e os sete checkpoints publicados não estão disponíveis nos caminhos canônicos desta cópia. Os pequenos Parquets locais e checkpoints de reprodução não os substituem. O README e `docs/inventory.md` contêm descrições que precisam ser lidas com essa distinção.

O commit `989f781` (21/10/2026) introduz juntos os notebooks históricos e as duas versões do dataset. O histórico desses arquivos não documenta a passagem de uma versão para outra durante os treinamentos. A listagem de notebooks de todas as revisões consultadas não recuperou os treinos limpos ausentes. O profiling estendido foi acrescentado em `b39954e` (13/12/2026); seus campos novos não devem ser atribuídos retrospectivamente a E5 ou E9.

## B. Configurações por modelo e fase

“NR” significa não recuperado para o treinamento histórico. Os valores declarados apenas pelo manuscrito são identificados como tal e não considerados configurações executadas.

| Modelo | Fase | Épocas | GPU | Batch size | Workers | Data loader | Precisão | Evidência |
|---|---|---|---|---|---|---|---|---|
| ResNet50 Genus | Treinamento limpo, fases originais ausentes | NR | NR | NR | NR | NR | NR; AMP declarado posteriormente | E12 (I); E9 comprova avaliação do checkpoint, não seu treino |
| ResNet50 Species | Treinamento limpo | NR; 154 mencionadas em nota editorial | NR | NR | NR | NR | NR; AMP declarado posteriormente | E12/E14 (I) |
| ResNet50 Species | Noise-aware fine-tuning | 15 configuradas; 1–8 completas e início da 9 nas saídas | NR; código direciona a um device CUDA | 4096 configurado; 2048 inicial é sobrescrito | 8 | `ParquetCPUDataset`; `DataLoader(batch_size=None)` | `torch.amp.autocast('cuda')` e `GradScaler('cuda')`; dtype AMP não explicitado | E3, células 1/9/10 (D, com limite de correspondência entre código e saídas) |
| ConvNeXt Genus | Treinamento limpo | NR; 133 mencionadas em nota editorial | NR | NR | NR | NR | NR; AMP declarado posteriormente | E12/E14 (I) |
| ConvNeXt Species Z | Treinamento do zero | NR; 95 mencionadas em nota editorial | NR | NR | NR | NR | NR; AMP declarado posteriormente | E12/E14 (I) |
| ConvNeXt Species T | Transferência Genus→Species | NR; 117 mencionadas em nota editorial | NR | NR | NR | NR | NR; AMP declarado posteriormente | E12/E14 (I); checkpoint transferido carregado em E4 |
| ConvNeXt Species F | Noise-aware fine-tuning | 15 configuradas; retomada informa início em 16/15; zero épocas novas nessa chamada | NR; código direciona a um device CUDA | 4096 configurado; 2048 sobrescrito | 8 | `ParquetCPUDataset`; `DataLoader(batch_size=None)` | `autocast('cuda')` e `GradScaler('cuda')`; dtype não explicitado | E4, células 1/9/10 (D) |

**GPUs simultâneas e mudança de hardware.** Nos dois fine-tunings há um único modelo enviado a `DEVICE`; não há `DataParallel`, DDP ou distribuição explícita de treinamento nessas rotinas. Isso é evidência de implementação para um device (F), não registro do número de GPUs usadas nas fases ausentes. O cluster de preparação tem um processo/uma thread na saída E6; oito workers do DataLoader são processos CPU e não oito GPUs. Não se recuperou transição A6000→PRO 6000 por época, modelo ou fase.

**AMP e atualização.** A rotina zera gradientes e executa backward/step/update a cada lote: não implementa acumulação de gradientes (E3/E4, célula 9). Não há dtype explícito para autocast; não se atribui FP16 ou BF16 com base em defaults. `torch.set_float32_matmul_precision('high')` está na célula 1, mas não mede a precisão efetiva de todos os kernels.

**Retomada e origem.** ResNet carrega o checkpoint limpo e a saída informa ausência de checkpoint de retomada do fine-tuning. ConvNeXt carrega o checkpoint transferido e restaura `finetune_noise_last.pt`, incluindo modelo, otimizador, scheduler, scaler e métricas; `start_epoch=15` com `epochs=15` produz loop vazio. O nome e o estado restaurado são evidência de uma execução anterior, mas suas épocas não estão registradas nessa saída. Ambas as funções salvam `last` e checkpoints numerados; não implementam seleção de “melhor” validação. O uso posterior de `finetune_noise_14.pt` e `finetune_noise_7.pt` em E5 não prova a regra de seleção declarada em E12.

**Inconsistências que impedem equivalência automática.** E3 conserva saídas até a época 9, com contagem 3478 lotes por época e barra que inicialmente estima 3333; o comprimento aproximado do dataset não certifica o número de lotes realmente emitidos. A célula de execução tem contador nulo, apesar das saídas. E4 constrói ConvNeXt com dropout 0,5, enquanto E12 registra 0,7 para a variante ruidosa. Os YAMLs gerais usam 0,3. O scheduler histórico configura `T_max=len(train_loader)*15`, mas chama `step()` uma vez por época (E3/E4, células 9/10). Registrar essas diferenças; não corrigi-las nesta auditoria.

## C. Pipeline de processamento

### Preparação dos dados e lacuna CSV→Parquet de treinamento

Os CSVs Kraken `dataset_kraken/{species,genus,family}_seqs.csv` estão disponíveis, mas não foi localizado o programa histórico que os converteu nos splits `processed_kraken_*_splited_parquet`. Permanecem não verificados o codec, esquema físico original dos labels, tamanho de row group, política de escrita, padding/truncamento e procedimento exato de split desses arquivos. O manifesto descritivo `docs/dataset_manifest.md` atribui aspectos de `long/prepare database.ipynb` ao conjunto de fragmentos; essa atribuição não é sustentada pelo destino efetivamente escrito no notebook.

E6 documenta **outro fluxo**, de sequências NCBI longas: `raw_database/final.csv` → `dask_cudf.read_csv(blocksize='100MB')` (célula 7) → transformações/geração de sequências e remapeamento → escrita de intermediários com `compression='snappy'` (células 16 e 25) → estratificação Species 80/10/10, semente 42, coleta de labels em pandas, índices e offsets globais → `repartition(npartitions=256)` → `processed_ncbi_splited_parquet/{train,test,validation}` (célula 31). As saídas remapeiam 13.036 espécies e 2.988 gêneros, distintos das 13.683/2.702 classes dos modelos curtos. A escrita final não especifica codec; Snappy nos intermediários não prova o codec final nem o dos splits Kraken.

Nesse fluxo, Dask-cuDF define operações lazy e executa partições cuDF; pandas/NumPy e sklearn materializam labels e índices para o split. `compute().to_pandas()`, coleta de classes únicas e scatter aparecem explicitamente na célula 31. Portanto, “lazy” não significa que nenhum objeto global seja materializado. A configuração suporta processamento particionado, mas não se mediu aqui o pico de RAM/VRAM ou uma razão dataset/memória que comprove execução estritamente maior que a memória disponível.

### Entrada dos modelos

E3/E4 consomem arquivos Kraken por glob, com coluna de sequência `sequence_padded` e rótulo `label`. A sequência é tratada como string durante a tokenização. Não há evidência de que os Parquets científicos armazenem matrizes one-hot ou IDs de nucleotídeos pré-calculados. O esquema do pequeno Parquet local é string + int64, mas esse arquivo tem 16 linhas e não estabelece o esquema histórico completo.

O fluxo implementado em E1 é:

1. Arquivo Parquet → DataFrame cuDF na GPU ou pandas na RAM, um arquivo inteiro por vez.
2. Slice de linhas → lista de strings Python → mapeamento A=0, C=1, G=2, T=3; qualquer outro caractere recebe 4 quando a lista de nucleotídeos tem quatro entradas.
3. Criação de tensores `torch.long` na CPU, inclusive labels.
4. No loop de fine-tuning, `inputs.to(DEVICE)` e `labels.to(DEVICE)`; corrupção aplicada aos índices já no device.
5. `OneHotEmbedding` clona os índices, converte inválidos para 4, aplica `F.one_hot(..., num_classes=5).float()`, remove o quinto canal e permuta para `(B,4,L)` (E13). Padding/ambiguidade resulta em vetor nulo para entrada limpa; a rotina de ruído pode ressorteá-lo se a posição for selecionada.

`maxlen` é guardado pelas classes E1, mas não é usado para truncar ou completar strings na iteração. Elas pressupõem entrada de comprimento compatível; não cabe atribuir-lhes o padding. A codificação one-hot aloca buffers novos, independentemente do compartilhamento eventual em algum slice anterior.

O carregamento por arquivo evita materializar todas as sequências simultaneamente, mas o consumo cresce com arquivos ativos por worker, listas/tensores temporários e prefetch. Não há leitura incremental por row group nessas classes históricas. A implementação moderna `src/viral_cnn/data/parquet_dataset.py` inclui outros caminhos e tokenização vetorizada; não deve substituir silenciosamente a descrição de E1.

## D. Configurações dos carregadores

| Característica | DaskCuDFIntegerDataset | ParquetCPUDataset | Evidência |
|---|---|---|---|
| Localização | `short/utils/dna_dataset_2.py:19` | Mesmo arquivo, linha 125 | E1, D |
| Bibliotecas de leitura | `cudf.read_parquet`; PyArrow para metadados; não usa Dask na iteração | `pd.read_parquet(engine='pyarrow', columns=[sequence,label])` | Linhas 40–46/85–86 e 147–151/182 |
| Residência | DataFrame cuDF de arquivo inteiro em memória de device; strings/labels retornam à CPU | DataFrame de duas colunas na RAM | Linhas 86–114/182–208 |
| Batches | `iloc` com stride `batch_size`, por arquivo | Mesmo particionamento por linhas | Linhas 94–98/190–194 |
| Tensores | `torch.tensor` para entradas; NumPy→`as_tensor` para labels | `torch.tensor` para entradas e labels | Linhas 105–114/197–208 |
| Transferências | Device→host por Arrow/NumPy; upload posterior no consumidor GPU | Host→device no consumidor | E1 + E3/E4 célula 9 |
| Paralelização | Workers PyTorch, se habilitados; cada um chamaria cuDF | Workers CPU; PyArrow pode ter paralelismo interno não especificado | E1 linhas 62–74/163–173 |
| Shuffle | Ordem de arquivos dentro da fatia; sem shuffle explícito de linhas | Igual | Linhas 79–81/175–176 |
| Último lote | Emitido, mesmo incompleto; não combina restos entre arquivos | Igual | `min(i+batch_size,num_rows)` |
| Falhas | Exceção de leitura ou processamento imprime erro e pula arquivo/lote | Igual | Linhas 87–89/118–120 e 183–185/212–214 |
| Uso documentado | E5 célula 3: avaliação Species, batch 8192, 0 workers; profiling usa entrada sintética, não esse loader | E3/E4: fine-tuning Species batch 4096/8 workers; E5 célula 2 é sobrescrita | D para configuração/saída; treinos limpos NR |
| Pinning/prefetch | E5: `pin_memory=False`, `prefetch_factor=None` | E3/E4: `pin_memory=True`, `prefetch_factor=2` | Não comprova sobreposição efetiva de transferência/cálculo |

### Zero-copy e alocação

Não há chamada DLPack, `from_dlpack`, `to_dlpack` nem passagem explícita CuPy→PyTorch em E1. O comentário “Slicing no cuDF é zero-copy” na linha 97 não verifica buffers, offsets ou comportamento da versão histórica. O compartilhamento desse slice específico fica **não verificado**, inclusive para strings e índice.

`to_arrow().to_pylist()` e `to_numpy()` materializam dados no host; listas Python e `torch.tensor(tokenized_list)` alocam novos objetos/buffers. `torch.as_tensor(labels_cpu)` pode compartilhar memória NumPy quando dtype/layout permitem; a conversão para `torch.long` pode exigir cópia. Isso é possível compartilhamento **CPU–CPU**, não zero-copy GPU→PyTorch (E1, F). O `.to(DEVICE)` do treinamento copia os tensores CPU para a GPU. Clone, one-hot e conversão float alocam dentro do device no forward (E13).

A variante backup E2 importa CuPy e usa `torch.as_tensor(labels_series.values, device='cuda').to(torch.long)`; pode haver interoperabilidade via interface CUDA, mas não há verificação de aliasing e a conversão de dtype pode alocar. A sequência ainda passa por Arrow/listas e é enviada de volta à GPU. Importar CuPy não demonstra que o pipeline principal o utiliza.

### Contagem de registros e seu custo

As duas implementações E1 somam `pq.read_metadata(f).num_rows`, abrindo **cada arquivo** individualmente. Não leem colunas ou decodificam linhas para essa contagem. A API PyArrow documenta leitura dos metadados do footer, e o formato Parquet inclui metadados de arquivos e row groups. [PyArrow `read_metadata`](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.read_metadata.html), [metadados Parquet](https://parquet.apache.org/docs/file-format/metadata/).

O custo depende do número de arquivos, abertura/acesso ao armazenamento e tamanho/decodificação dos footers, que podem crescer com row groups e colunas. Não é uma constante universal independente da organização e escala do dataset. Formulação adequada: “row counts were obtained from per-file Parquet metadata without scanning sequence columns”.

Se qualquer leitura falha, o método retorna `None` e `__len__` passa a devolver 1000; não há fallback que conte linhas. Mesmo quando a contagem total é correta, `ceil(total_rows/B)` pode subestimar os lotes emitidos: a iteração produz `sum_f ceil(rows_f/B)`, pois cada arquivo conserva seu resto. Isso afeta barras de progresso e configurações baseadas em `len(loader)`, não implica por si só descarte de linhas. E2, em contraste, usa `cudf.read_parquet(...).shape[0]` para contar, e seu método antigo usa pandas: ambos leem dados apesar do comentário sobre metadados. Não há prova de qual versão antecedeu cada treino.

### Worker splitting

`get_worker_info()` fornece ID e quantidade de workers. Para F arquivos e W workers, cada worker recebe a fatia `[id*ceil(F/W):min((id+1)*ceil(F/W),F)]` (E1). Isso divide **posições da lista** de forma disjunta se a mesma lista, sem caminhos repetidos, for entregue a todos. Com F não divisível por W, o último bloco é menor; com W>F, workers podem ficar vazios. Não há balanceamento por linhas/tamanho de arquivo nem sharding por rank DDP.

No uso multiprocessado, só a ordem interna de cada fatia é embaralhada; não há reatribuição global por época. Seeds e estado dos workers não estão registrados nas classes. Sem workers, `my_files=self.file_paths` e o shuffle modifica a própria lista. Um caminho repetido ou duas cópias do mesmo arquivo podem duplicar exemplos; o backup E2 não divide arquivos e duplicaria a leitura entre workers. As exceções silenciam perdas após imprimir mensagens. Não há `drop_last` implementado no dataset.

A distribuição disjunta de caminhos não remove sequências idênticas, reversas complementares ou fragmentos sobrepostos. Não comprova disjunção de genomas nem ausência de vazamento entre splits.

### LocalCUDACluster e memória

E6, célula 2: `TOTAL_GPU_MEMORY_BYTES=49140*1024*1024`, fator 0,70 e saída 33,59 “GB” (a expressão divide por `1024**3`, portanto GiB). `threads_per_worker=1`, `enable_cudf_spill=True`, `protocol='ucx'`, `enable_tcp_over_ucx=True`. O número de workers/GPUs e `memory_limit` não são explicitados; a saída registra `processes=1 threads=1, memory=0.98 TiB`. Esse campo não demonstra RAM física total nem uma fração de 70%.

E7, célula 3: capacidade digitada de `97887*1024*1024`, fator 0,70 e saída 66,91 GiB, com comentário antigo que ainda menciona A6000. A diferença numérica não identifica GPU nem migração de treino. Não há `rmm_pool_size`, limite de pool RMM, managed memory ou política de persistência explicitamente configurados nessas chamadas. Scatter de mapas/índices em E6 é distinto de persistir o dataset inteiro.

A documentação Dask-CUDA descreve `device_memory_limit` como controle do spilling device→host e distingue o spilling nativo cuDF. Trata-se de um parâmetro de gerenciamento/cache, não de uma reserva rígida para toda alocação CUDA; com cuDF spill habilitado, não se deve equiparar o valor a um teto global da VRAM. A versão histórica e seus detalhes de interação precisam ser recuperados para afirmar o mecanismo exato. [Dask-CUDA: spilling](https://docs.nvidia.com/dask-cuda/26.08/spilling/).

Não se localizaram estatísticas de spill, profiling de workers ou demonstração de estabilidade/ganho de throughput atribuível ao fator 0,70. As duas classes E1 não criam nem usam o cluster Dask durante a iteração.

## E. Ambiente computacional

Nenhuma versão completa do ambiente de **treinamento original** foi recuperada. O ambiente de benchmark remoto é documentado e deve permanecer separado. Metadados do kernel `rapids-new` nos dois fine-tunings registram Python 3.12.9 (I); caminhos de warnings confirmam Python 3.12, mas não versões exatas de PyTorch ou RAPIDS.

| Componente | Versão | Origem da informação | Status de confirmação |
|---|---|---|---|
| Sistema operacional | Linux kernel 6.8.0-139-generic, x86_64, glibc 2.39 | E8 | D, benchmark de 02/10; distribuição e SO do treino NR |
| Python | 3.12.9, conda-forge | E8/E9; metadados E3/E4 | D para avaliação; I para treino |
| PyTorch | `2.10.0.dev20250926+cu128` | E8/E9 | D, avaliação; treino NR |
| CUDA Toolkit | Toolkit instalado NR; `torch.version.cuda=12.8` registrado | E8/E9 | D para build/runtime reportado pelo PyTorch; não prova Toolkit local |
| NVIDIA Driver | NR | Não encontrado em logs pertinentes | Não recuperado |
| cuDNN | NR | Não encontrado em logs pertinentes | Não recuperado |
| Dask | 2025.7.0 | E9, `library_versions` | D, avaliação posterior |
| Dask-CUDA | NR | Imports e saídas de cluster, sem versão | Uso documentado; versão NR |
| Dask-cuDF | NR | Import e chamadas E6 | Uso documentado; não deduzir versão a partir de cuDF |
| cuDF | 25.08.00 | E9 | D, avaliação posterior |
| CuPy | NR | Imports históricos | Import não comprova versão ou uso em cada etapa |
| pandas | 2.3.2 | E9 | D, avaliação posterior |
| PyArrow | 19.0.1 | E9 | D, avaliação posterior |
| NumPy | 2.2.6 | E9 | D, avaliação posterior |

`requirements-cpu.txt` declara torch 2.14.1, NumPy 2.2.6, pandas 2.3.3 e PyArrow 25.0.1, com comentário de medição local em 03/11/2026. São requisitos posteriores, não o ambiente histórico de treino. Não foi encontrado Dockerfile ou lock/export de ambiente histórico que resolvesse as lacunas. O aviso que menciona remoção futura em RAPIDS 25.10 não permite inferir uma versão instalada.

A inspeção atual de metadados de pacotes, sem instalação, encontrou:

| Ambiente local consultado | Python | torch (distribuição) | pandas | NumPy | PyArrow | Dask/CUDA-cuDF/CuPy |
|---|---|---|---|---|---|---|
| `python3` do shell | 3.10.12 | 2.4.0+cu118 | 2.1.3 | 1.26.1 | Ausente | Não encontrados nas distribuições consultadas |
| `.venv/bin/python` | 3.10.12 | 2.14.1 | 2.3.3 | 2.2.6 | 25.0.1 | Não encontrados nas distribuições consultadas |

O kernel local reporta `Linux-6.8.0-149-generic-x86_64-with-glibc2.35`. Isso descreve apenas a inspeção atual. O manifesto sintético E10 e a inspeção atual de `torch.__version__`/`torch.version.cuda` na `.venv` registram build `2.14.1+cu130`/CUDA 13.0, mas esses valores não devem ser confundidos com as versões de avaliação remota E9 ou treinamento original.

## F. Configurações de profiling

| Modelo | GPU | Batch size | Precisão | Cabeça | Protocolo de medição | Evidência |
|---|---|---|---|---|---|---|
| ResNet50 limpa / com ruído | CUDA; modelo da GPU NR | 32 | Sem autocast explícito; parâmetros FP32 inferidos; política TF32 `high` configurada | Species, 13.683 | `eval`, `no_grad`; 15 warmups, 100 forwards; `perf_counter` com sincronização CUDA antes/depois | E5, células 1/6/7/8/9 |
| ConvNeXt Z / T / F | CUDA; modelo da GPU NR | 32 | Mesmo protocolo acima | Species, 13.683 | Igual; `torch.compile` após carregar pesos; entrada inteira `(32,512)` | E5 |
| Sete variantes, avaliação remota M02 | GPU específica NR no manifesto/CSV | 32 | Sem AMP na função referenciada; FP32 inferido | Cinco Species, dois Genus (2.702) | 5 warmups, 20 forwards, `eval`, `no_grad`, sincronização e `perf_counter` | E9; versão do profiler em `9abe9f1`, com ressalva `git_dirty=true` |
| Sete variantes, M02/01b | CPU | 2 | `fp32`, `use_amp=false` | Cinco Species, dois Genus | 1 warmup/1 repetição; inicialização sintética, sem checkpoints no manifesto | E10; não é medição científica original |

E5 confirma sucesso no carregamento dos cinco checkpoints, embora a função também admita continuar com pesos aleatórios em caso de falha. As saídas presentes registram sucesso, não acionamento desse fallback. A execução do profiling usa `input_size=(32,512)`, apesar da mensagem que anuncia dimensões `(4,512)`; os quatro canais são produzidos dentro da rede. O GPU não é identificado além de “CUDA”; o comentário “RTX 6000” não é medição de hardware.

No profiling histórico, a geração aleatória da entrada e o carregamento de checkpoint ficam fora do trecho temporizado. Disco, DataLoader, tokenização de strings e transferências de entrada ficam excluídos. O one-hot **está incluído**, pois ocorre no forward. O throughput é `32 / latência média em segundos`, não throughput CSV→Parquet→treinamento. Valores preservados em E5: ResNet limpa 3,30 ms/9686,3 seq/s; ruidosa 3,31 ms/9666,2 seq/s; ConvNeXt F 4,06 ms/7889,8 seq/s, Z 4,06 ms/7877,0 seq/s e T 4,08 ms/7844,1 seq/s. Esses resultados não demonstram aceleração do loader nem vantagem decorrente da troca de GPU.

“Size (MB)” em E5/E9 soma parâmetros e buffers e divide por `1024**2`: é footprint calculado em MiB (ResNet Species 168,02; ConvNeXt Species 625,66), não pico de VRAM ou memória de treinamento. E11 atual mede `max_memory_allocated` após warmup/reset, mas esse recurso foi adicionado depois de E9. Os CSVs E9 não contêm GPU, precisão ou pico de VRAM; E10 contém esses campos apenas para CPU/smoke test. O número “GFLOPs” do profiler modular é uma heurística `total_params*(seq_len/256)*4`, não contagem de operações por grafo nem medição física; não sustenta custo computacional exato.

E8 identifica uma RTX PRO 6000 Blackwell Workstation Edition, com memória reportada de 94,96844482421875 GiB, em **outro benchmark**, CNN/Kraken2/BLASTN, batch CNN configurado 512. Não transferir esse hardware para E5/E9 nem usar suas latências como se fossem o mesmo protocolo. O registro “Hardware atual” da célula 32 descreve o ambiente no momento da coleta, sem provar o hardware de cada evento anterior no arquivo de runtime.

## G. Auditoria das afirmações do manuscrito

As afirmações abaixo vêm da seção 2.4 do PDF E14. O TeX atual omite esse bloco e mantém notas relacionadas; a versão documental precisa ser identificada antes da reescrita.

| Afirmação | Status | Evidência | Correção recomendada |
|---|---|---|---|
| 1. Pipeline out-of-core | Parcialmente confirmada | E1 lê por arquivo; E6 usa operações particionadas/lazy, mas materializa labels/índices; ausência de pico medido | Descrever leitura particionada sem materialização de todas as sequências; explicitar os objetos globais coletados |
| 2. Alto throughput | Parcialmente confirmada | E5 mede throughput de forward com entrada residente; não mede ingestão ou treinamento completo | Reportar valores/protocolo de inferência separadamente; retirar qualificação de eficiência da engenharia de dados |
| 3. Treino iniciou na A6000 e depois PRO 6000 | Não verificável com os artefatos disponíveis | E6 tem capacidade comentada como A6000; E8 registra PRO em benchmark; falta vínculo por treino | Recuperar logs por fase ou retirar a cronologia |
| 4. Memória dos workers limitada a 70% | Incorreta como teto geral de memória | E6/E7 passam `device_memory_limit`, não `memory_limit`; valores digitados | Nomear parâmetro de gerenciamento de VRAM e spill; não afirmar teto rígido nem RAM limitada a 70% |
| 5. Mudança permitiu aumentar batch e paralelismo | Não verificável com os artefatos disponíveis | Configurações de batches diferentes pertencem a etapas diferentes; sem medição controlada antes/depois | Omitir relação causal ou documentar execução e comparação correspondentes |
| 6. DaskCuDFIntegerDataset carrega diretamente na VRAM | Parcialmente confirmada | E1 usa `cudf.read_parquet`, não `dask_cudf`; depois converte para host | Dizer que lê cada arquivo como DataFrame cuDF e devolve tensores CPU; não alegar bypass de staging/PCIe |
| 7. Loader GPU realiza zero-copy slicing | Não verificável com os artefatos disponíveis | Comentário em E1:97, sem inspeção de buffers/versão; conversões posteriores comprovadamente alocam | Retirar zero-copy; descrever slicing seguido de Arrow/listas e criação de tensores |
| 8. Loader CPU evita conflitos CUDA nos workers | Parcialmente confirmada | E1 não chama CUDA na iteração CPU; módulo ainda importa cuDF; nenhuma comparação de conflitos registrada | Dizer que mantém leitura/tokenização nos workers CPU e transfere tensores no processo consumidor |
| 9. Contagem usa apenas metadados Parquet | Confirmada por evidência para E1 | `pq.read_metadata(f).num_rows`; E2 contrasta com leitura integral | Qualificar versão; não estender ao backup ou a todos os treinos |
| 10. Custo da contagem independe do número de registros | Incorreta como afirmação irrestrita | Abertura de cada arquivo; tamanho de footers depende da organização | “Sem varrer linhas; custo dependente de arquivos, row groups, colunas e acesso aos metadados” |
| 11. Worker splitting garante subconjuntos disjuntos | Parcialmente confirmada | E1 divide posições de uma lista; E2 não divide; não há deduplicação genômica | Limitar a caminhos únicos na mesma lista e um DataLoader; não afirmar disjunção genômica |

## H. Atendimento às notas dos revisores

| Nota | Informação necessária | Informação recuperada | Pendência |
|---|---|---|---|
| Hardware por modelo/fase (E14, TeX:103) | GPU, quantidade simultânea, troca por época/checkpoint | Um device no código de fine-tuning; PRO 6000 no benchmark E8 | Logs Slurm/Jupyter, `nvidia-smi`, hostname/job e vínculo com checkpoints originais |
| Batch principal e seleção de checkpoint (TeX:123, nota correspondente em `review_notes.json`) | Batch por fase, épocas efetivas, critério | 4096/8 workers nos fine-tunings; saídas parciais/retomada | Treinos limpos; histórico integral de fine-tuning e critério para épocas 14/7 |
| Perfil computacional (TeX:185) | GPU, precisão, PyTorch e cabeça | Species 13.683, batch 32, sincronização, protocolo e versões em avaliação posterior | GPU exata e build de E5; política efetiva TF32; pico histórico de VRAM |
| Referências de infraestrutura | Paszke 2019, Rocklin 2015 | Nenhuma das duas consta do `.bib` | Incluir entradas verificadas; ver abaixo |
| Posicionar engenharia como infraestrutura | Operações efetivas e limitações | Leitura por arquivo, worker splitting, tokenização e one-hot recuperados | Retirar causalidade/eficiência sem medição e recuperar conversão Kraken |

As três notas metodológicas foram localizadas no manuscrito/repositório; referências e posicionamento também atendem à solicitação anexada, sem pressupor uma nota editorial adicional não recuperada.

**Bibliografia.** `paper/references.bib` não contém chaves para Paszke et al. (2019) ou Rocklin (2015), nem referências Parquet/Arrow/RAPIDS. São necessárias as duas referências pedidas: Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS 2019; Rocklin, *Dask: Parallel Computation with Blocked algorithms and Task Scheduling*, SciPy 2015. A primeira foi verificada nos [anais NeurIPS](https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html), e a segunda nos [anais SciPy 2015](https://proceedings.scipy.org/articles/proceedings-2015.pdf). Não foram inventadas chaves existentes nem alterado o `.bib`.

A documentação [Parquet](https://parquet.apache.org/docs/file-format/metadata/) é apropriada para estrutura e footers; [PyArrow](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.read_metadata.html) para a API empregada; [Dask-CUDA/cuDF spilling](https://docs.nvidia.com/dask-cuda/26.08/spilling/) para distinguir memória de device/host. PyTorch e Dask são essenciais por solicitação; Parquet e RAPIDS/Dask-CUDA são úteis para sustentar as descrições específicas. Uma referência geral Apache Arrow é opcional se a API PyArrow já estiver documentada. Essas fontes explicam conceitos e APIs, não comprovam versões históricas ou configurações executadas. Para citação definitiva de software, recuperar versão/release e data de acesso correspondentes.

## I. Informações não recuperadas

- GPU por fase de todos os sete modelos, número simultâneo real, datas de migração e equivalência numérica após mudança de hardware: requer logs de jobs e inventário de hardware associado a cada execução/checkpoint.
- Treinamentos limpos e transferência completos: requer notebooks/scripts originais, logs, checkpoints intermediários e configuração de lançamento, incluindo épocas, batch, workers, loader, AMP e acumulação.
- Conversão histórica dos CSVs Kraken para Parquet: requer script/notebook de preparação, manifesto por split, schema, codec, row groups, padding, sementes e identificadores. Não usar a preparação NCBI longa como substituto.
- Execução completa dos fine-tunings e escolha de checkpoints 14/7: requer `finetune_noise_last.pt` histórico, métricas e regra de seleção. E3 é parcial e E4 apenas restaura um estado já concluído.
- Ambiente histórico: export conda/pip, imagem/container e digest, driver, Toolkit, cuDNN, versões Dask-CUDA/Dask-cuDF/CuPy. Versões atuais e warnings não resolvem essa lacuna.
- Comportamento zero-copy do slice cuDF: requer versão exata e inspeção de buffers/ponteiros ou código correspondente; não foi feito novo benchmark ou teste CUDA.
- Uso efetivo de RMM/pools, memória host, spill em bytes, persistência e prefetch durante preparação: requer configuração Dask completa e logs de workers. Parâmetros omitidos não foram preenchidos com defaults.
- Pico de VRAM/RAM e custo computacional completo de treinamento/ingestão, energia e aceleração atribuída à GPU: não há medições recuperadas que sustentem essas alegações.
- Hardware/build exatos do profiling E5 e GPU da rodada E9: requer metadados contemporâneos da execução; E8 pertence a outro benchmark.

**Artefatos locais examinados que não resolvem essas lacunas.** `cnn_kraken/processed_kraken_species_splited_parquet/train.parquet` tem 16 linhas, string `sequence_padded`, label int64 e codec SNAPPY; `processed_ncbi_splited_parquet/test.parquet` também tem 16 linhas, com campos long-sequence. Os três splits Species do manifesto E16 têm o mesmo hash `14ea8c5b3ba7ee64fa33a2319f38529e88c73098524c04aa6b008d318b9f666e`: são fixtures, não evidência de vazamento histórico.

Os checkpoints `results_reproduction/checkpoints/{resnet50_noise,convnext_noise}/finetune_noise_last.pt` inspecionados com `torch.load(weights_only=True,map_location='cpu',mmap=True)` registram época 1, métricas e duração zeradas; não contêm identificação de GPU. O checkpoint C05 de E16 registra uma época/um passo efetivo, suporte 16 e execução sintética comprovada pelo manifesto. Outros checkpoints locais foram enumerados, mas seus pesos não foram todos inspecionados; não foram tratados como pesos científicos originais.

**Rastreabilidade dos checkpoints remotos.** E9 registra os hashes abaixo. São hashes reportados pelo manifesto de avaliação; os arquivos remotos não foram reabertos/recalculados nesta auditoria.

| Variante | Arquivo relativo à raiz remota | SHA-256 registrado em E9 |
|---|---|---|
| ResNet Species limpa | `cnn_kraken_species/checkpoints/best_resnet_classifier__fast_phase4.pt` | `8512a2b69db358414418d1c221d2cb8233cb9523103973ce87cbe6bf52fae27a` |
| ResNet Species ruído | `cnn_kraken/checkpoint_finetune_resnet/finetune_noise_14.pt` | `5f716c6272d1babc5652c2b1fe880ecad5fccd9b5b8d07fa5e8b761347d043c8` |
| ConvNeXt Z | `cnn_kraken/checkpoint_species_conv_zero/best_convnext_phase3_restarts_v2.pt` | `6a50a4edc18006c2691e371692488b61a3034747ba7ebfe199526c5ae57b5b03` |
| ConvNeXt T | `cnn_kraken/checkpoint_transfer_species_conv/best_convnext_classifier_fast_phase4_2_restarts.pt` | `a2e20bd0da3f87fd4e05aff0dd12ecf2fe8b0e0e049b88315c38895f9f4f224c` |
| ConvNeXt F | `cnn_kraken/checkpoint_transfer_species_conv/finetune_noise_7.pt` | `6d31351a29d8285ced8ae5c2f97e9b1f639a2355a5e208910e1237187f7a0302` |
| ResNet Genus | `cnn_kraken_genus/best_resnet_classifier__fast_phase4.pt` | `7e482ad0a1275d41f508a831d46faf911732c931579942008f7f4df9bab6327c` |
| ConvNeXt Genus | `cnn_kraken/checkpoint_genus_conv/best_convnext_classifier_fast_phase4_2.pt` | `844f523bbafa3fd72b92db3eb7df8ff992db07e9273960a36790ffcb53c9a200` |

**Como conferir sem executar experimentos.** Ler os JSONs de notebooks e suas células/saídas; usar `nl -ba short/utils/dna_dataset_2.py`, `git show 989f781:short/utils/dna_dataset_2.py`, `git show 9abe9f1:src/viral_cnn/training/profiler.py`, `git log --all --name-only -- '*.ipynb'` e abrir os manifestos E9/E10/E16. Extrair a seção original com `pdftotext -layout paper/BioData_Minning___Matheus.pdf /tmp/manuscript-audit.txt`. Essas verificações são documentais e não reproduzem resultados do artigo.

## J. Síntese factual para revisão da seção 2.4

The data-loading infrastructure used partitioned Parquet files and custom PyTorch IterableDataset implementations. Each loader read one file at a time and emitted batches of integer nucleotide indices. The CPU implementation used pandas with the PyArrow engine and converted sequence strings to CPU tensors. In the preserved noise-aware fine-tuning notebooks, this loader was configured with a batch size of 4,096, eight DataLoader workers, pinned memory, and a prefetch factor of two. Tensors were transferred to the selected device in the training loop. Sequence tokenization assigned A, C, G, and T to indices 0–3 and other characters to index 4. During noisy training, corruption was applied to these integer tensors before the model computed the four-channel one-hot representation. Uncorrupted occurrences of index 4 produced null vectors.

The cuDF implementation read Parquet files into GPU DataFrames, then converted sequence batches through Arrow and Python lists to construct CPU tensors. It therefore included host–device transfers and buffer allocations. The available implementation does not establish a zero-copy path from Parquet storage to model inputs. Worker processes were assigned non-overlapping slices of the file-path list, subject to unique paths and a consistent list across workers; this assignment does not establish genomic disjointness. Row counts were obtained from individual Parquet footers without scanning sequence columns, with overhead depending on the number of files and the size of their metadata.

A separate NCBI long-sequence preparation notebook used Dask-cuDF and LocalCUDACluster with cuDF spilling enabled. Its device_memory_limit was calculated as 70% of a manually specified GPU-memory capacity. This setting should be described as a device-memory management parameter rather than a hard cap on total worker memory. The available records do not establish which training phases ran on the RTX A6000 or RTX PRO 6000, or whether hardware changes increased training batch size or data-loading throughput. These details require the original execution logs before they can be included in the revised methods.

### Identificação dos arquivos centrais inspecionados

SHA-256 calculado nesta auditoria sobre o conteúdo local, sem executar as células:

| Arquivo | SHA-256 |
|---|---|
| `short/utils/dna_dataset_2.py` | `6f0c48127ac9f2af2ade96d9861a7b39b7704455f5659c30dd593c0e3fd4566c` |
| `short/utils/dna_dataset_2-bkp.py` | `9dfaf1d278fe6491bda48459078befd8f6becfedebb077dd7dd7fa20a90cef2f` |
| `short/finetune_resnet50_species.ipynb` | `c7dca096aa63f31cdd1f6a9d2349e814f4a2927d7a30fb3ad58f2ba62cda55a3` |
| `short/finetune_convnext_species.ipynb` | `7e50f37416f4eba4b7d9ccbd9ad1418b8e95f64afb1e24e7d972bb9643a3187c` |
| `short/benchmark.ipynb` | `03bb0b4dca0fb34ebc432c4fd40da678f89e8ae5865c05153ae409bddcaf2485` |
| `long/prepare database.ipynb` | `527d20829f60fb831e6176454da717cf56929ab638a1c45e89929e00286a157d` |
| `results_reproduction/runs/m02-97c51b52e5344e58/short/01/manifest.json` | `b57eaf915a160a810f3c61b102c023120452738352017e30153934b5d5e92211` |

**Entrega e alcance.** Apenas este relatório foi criado. Código, configurações, notebooks, pesos e manuscritos foram preservados. Nenhuma tabela/figura ou resultado científico foi recalculado. A auditoria encontrou divergências de versão documental, dropout, scheduler, contagem aproximada de lotes e completude das saídas, descritas acima. A inspeção estática e de metadados foi concluída. Os quatro notebooks centrais foram lidos como JSON válido; a entrega contém as dez seções solicitadas. Não foram executados testes automatizados, que não resolveriam as lacunas históricas desta tarefa. A auditoria não constitui reprodução dos experimentos.
