# Kalango Train — plano

Estado (2026-12-18): **P1 e P2 têm código e testes** (armazém, ingestão, explorador, telas; curadoria, avaliação mais
dura, juiz/professor de fronteira). P3–P6 continuam plano: o que está escrito como "o app faz" nessas fases é o que o
código **será escrito para fazer**. A seção 15 diz o que foi medido, o que foi testado e o que não foi; leia-a antes de
confiar em qualquer número ou promessa daqui.

Fontes lidas: o liquid-finetune inteiro no commit `f773cb7` (README, `job_configs/*`, `src/liquid_finetune/*`,
`rewards/`, `manifests/`, `AGENTS.md`, `pyproject.toml`, `uv.lock`, testes) e, do KalangoOS, `AGENTS.md`, o
`kalango-cast/AGENTS.md` e os nomes dos crates `kalangod`, `kalango-agente`, `kalango-modelos`. Não li o Langfuse: o
modelo de dados abaixo é o que se conhece da documentação pública dele e **deve ser conferido** (seção 15).

## 1. Decisões já tomadas (2026-11-26) e suposições

| Decisão | Efeito no plano |
|---|---|
| Langfuse é pesado demais para o sistema, mas a pessoa gosta dele | Armazém **embutido** (SQLite em Rust) com o modelo de dados do Langfuse; interface GTK nativa; sem Postgres, ClickHouse, Redis, S3 nem Docker |
| Ingestão OTLP/HTTP com as convenções GenAI do OTel | `train-ingest` recebe `POST /v1/traces` (protobuf e JSON) por socket Unix; ganchos próprios do `kalangod` e do `kalango-agente` |
| Importar e exportar no formato do Langfuse, opcional | `train-store::interop`, sem dependência do Langfuse; não verificado contra uma instância real |
| Nada entra num conjunto de dados sem limpeza de dados pessoais e aprovação da pessoa | Fila de aprovação obrigatória; o tipo `ApprovedItem` só se constrói pela ação de aprovação (seção 7) |
| Conteúdo externo (e-mail, web, arquivos de terceiros) fora por padrão | Risco de injeção de instruções e de envenenamento; `provenance` por item e filtro padrão |
| Treino só na GPU local, com consentimento | Sem backend remoto ligado por padrão; SLURM/Modal/K8s só na fase P5, atrás de um consentimento próprio que diz que os dados saem da máquina |
| Modelo novo só substitui o ativo depois de vencer avaliação congelada de uso próprio **e** a suíte de segurança, com ponto de restauração e botão "modelo de fábrica" | `train-eval` + `train-export::registry` (seção 9) |
| Python só como ferramenta isolada, em ambiente gerenciado, iniciado pelo app | `train-runner::env` (seção 8) |
| **GPU primeiro, Rust é só preferência** (2026-11-26): onde uma pilha Rust não for compatível com a GPU, ou não existir para o modelo, usa-se a GPU com a pilha que funciona (PyTorch/CUDA via `liquid-finetune`, `llama.cpp`, `audio.cpp`) | O que é treino, quantização e inferência de modelo roda na GPU com a ferramenta que a suporta, mesmo em Python ou C++, sempre isolada e controlada pelo nosso código Rust (app, armazém, curadoria, runner, avaliação, registro). Rust em GPU (candle, burn, wgpu) só entra quando for compatível e não custar desempenho; nunca se escolhe uma pilha Rust mais lenta ou incompleta só por ser Rust. |
| LFM3: licença com limite de US$ 10 milhões; modelos nunca na ISO | O app mostra a licença, registra o aceite e baixa o modelo na hora, com SHA-256 (padrão do `kalango-modelos`) |
| **Suposição** (a pessoa ainda não decidiu): um modelo geral do KalangoOS melhorado com dados de todas as pessoas **não** é desejado | Tudo é local; nenhum envio, nenhuma agregação; ver pergunta Q1 |

## 2. Não negociáveis (além dos do KalangoOS)

1. Privacidade por construção: limpeza (`scrub`) **antes** de qualquer item aparecer na fila de aprovação; o original
   fica no armazém de rastros (que é local e tem retenção), nunca no conjunto de dados.
2. Consentimento por execução de treino (conjunto exato, estimativa de horas de GPU, rede permitida ou não).
3. Promoção de modelo atômica e reversível (ponto de restauração + modelo de fábrica).
4. Nenhum segredo com o agente nem com o processo de treino.
5. Rust em tudo o que é nosso; o Python é um processo filho sem código nosso dentro (só YAML e leitura de arquivos).
6. Desempenho: o gancho de ingestão nunca bloqueia o agente (fila limitada, descarta e conta se encher); o treino
   cede a GPU à pessoa.
7. Telas que se ajustam, sem sombras, cantos 8/6/4, FigCraft primeiro, sem tela duplicada (um único lugar para cada
   coisa: por exemplo "Modelos" é o único lugar do registro; o compositor de trabalhos é o único lugar dos YAML).

## 3. Arquitetura

### 3.1 Crates

```
kalango-train/
  crates/
    train-core      modelo de trabalho (JobSpec) espelhando o YAML do liquid-finetune, validação, tabelas
                    "extends" (DEFAULT_*), estimador de VRAM, i18n, erros, tipos de procedência
    train-store     armazém SQLite (rusqlite, WAL, FTS5): rastros, observações, pontuações, sessões,
                    conjuntos de dados, itens, execuções, prompts, trabalhos, modelos; migrações; retenção;
                    interop com o Langfuse (JSON); blobs zstd
    train-ingest    OTLP/HTTP (prost + JSON) por socket Unix, ganchos do kalangod/kalango-agente, fila limitada,
                    normalização GenAI -> modelo do armazém, conferência de par (SO_PEERCRED)
    train-curate    limpeza de dados pessoais, deduplicação, pontuação de qualidade, divisões, contaminação
                    contra o conjunto de avaliação, conversores para os formatos do liquid-finetune
    train-runner    ambiente uv gerenciado, ciclo de vida do processo (pidfd), fluxo de logs, retomada,
                    agendamento e cessão da GPU (NVML), limites (cgroup/oomd), consentimento, sandbox
    train-eval      avaliação congelada de uso próprio, suíte de segurança, A/B, métricas em Rust,
                    servidor de avaliação (llama-server)
    train-export    exportação GGUF (llama.cpp), mmproj, adaptador, registro de modelos, pontos de restauração
    train-app       GTK4 (janela), cliente do serviço
    train-testkit   fixtures inventadas, rastros sintéticos, lfm de teste, harness de GPU (#[ignore])
  docs/  design/ (exportações do FigCraft)  scripts/ (dump-defaults.py, drift check)
```

Dependências entre crates: `core` ← `store` ← `ingest`/`curate`/`eval`/`export` ← `runner` ← `app`. `core` e `store`
não dependem de GTK nem de rede.

### 3.2 Processos

```
 kalango-agente ─┐ OTLP/HTTP (socket Unix, SO_PEERCRED)      ┌─ llama-server (avaliação / GGUF, filho)
 kalangod ───────┼─► kalango-traind  (serviço de usuário)  ──┤
 apps (Fluxos…) ─┘     store + ingest + curate + runner      └─ uv/python liquid-finetune (filho, sandbox, sem rede)
                            ▲  D-Bus (zbus) + socket          
                 kalango-train (GTK, cliente fino)            kalangod ─► cofre (token do HF/Modal), downloads
```

- `kalango-traind` é um serviço de usuário (systemd `--user`), iniciado por socket: sem uso, não roda. Memória em
  repouso alvo: menor que 60 MB (**alvo, não medido**).
- A janela é um cliente fino (como o Cast): fechar a janela não para o treino; o treino só para por pedido, por
  cessão da GPU ou por falha.
- Pilha assíncrona: `async-io`/`smol` (a mesma do `zbus`) em vez de tokio, para não ter dois executores
  (decisão técnica reversível).

### 3.3 Fluxo de dados

```
 agente/kalangod ─OTLP─► ingest ─► store(traces, observations)  ── retenção (padrão 90 dias, bruto)
                                      │
                       sinais: aprovou/negou, desfez, erro de ferramenta, avaliação 👍/👎 -> scores
                                      │
                         curate: candidatos ─► scrub ─► dedup ─► qualidade ─► FILA DE APROVAÇÃO (pessoa)
                                                                              │ aprovado
                                         dataset (versão imutável, hash) ◄────┘
                           divisões estáveis por sessão  +  avaliação congelada (selada, separada)
                                      │ contaminação: o treino não pode conter nada da avaliação
                                      ▼
   compositor de trabalhos ─► JobSpec ─► YAML liquid-finetune ─► consentimento ─► runner (GPU local)
                                      ▼
   checkpoints ─► avaliação congelada + suíte de segurança ─► (vence?) ─► GGUF ─► registro ─► promoção
                                                                          │ não vence: fica como candidato
                                      ponto de restauração antes da promoção; "modelo de fábrica" sempre disponível
```

## 4. Modelo de dados (armazém embutido)

Entidades no vocabulário do Langfuse; nomes de tabelas e colunas em inglês, textos da interface em pt-BR. Esboço (o
DDL definitivo nasce na P1 com migrações numeradas):

| Entidade | Colunas principais | Observação |
|---|---|---|
| `traces` | `id` (16 B), `name`, `session_id`, `user_id`, `start_ns`, `end_ns`, `input_ref`, `output_ref`, `metadata_json`, `tags`, `provenance`, `tainted`, `release`, `version` | `provenance` resume a pior procedência dos filhos |
| `observations` | `id` (8 B), `trace_id`, `parent_id`, `type` (`SPAN`/`GENERATION`/`EVENT`/`TOOL`/`AGENT`), `name`, `start_ns`, `end_ns`, `model`, `model_params_json`, `input_ref`, `output_ref`, `usage_in`, `usage_out`, `cost`, `level`, `status_message`, `prompt_id`, `provenance` | as chamadas de ferramenta viram `TOOL` |
| `scores` | `id`, `trace_id`, `observation_id?`, `name`, `value` (num/bool/categórico), `source` (`API`/`EVAL`/`ANNOTATION`/`SIGNAL`), `comment` | sinais automáticos (aprovou, desfez) têm `source = SIGNAL` |
| `sessions` | `id`, `first_ns`, `last_ns`, `trace_count` | uma sessão = uma conversa/tarefa do agente |
| `prompts` | `name`, `version`, `type` (texto/chat), `body`, `labels`, `config_json` | o prompt de sistema e as listas de ferramentas do `kalango-agente` |
| `datasets` | `id`, `name`, `kind` (`sft`/`dpo`/`kto`/`tool`/`retrieval`/`grpo`/`vlm_*`/`eval`), `description` | |
| `dataset_versions` | `id`, `dataset_id`, `n`, `content_hash`, `sealed` | versão selada é imutável (a avaliação congelada é uma delas) |
| `dataset_items` | `id`, `version_id`, `input`, `expected_output`, `metadata`, `source_trace_id`, `source_observation_id`, `status` (`candidate`/`scrubbed`/`approved`/`rejected`), `approved_by`, `approved_ns`, `scrub_report_json`, `split` | só `approved` entra em exportação |
| `dataset_runs` / `dataset_run_items` | `run_id`, `dataset_version`, `model_ref`, `item_id`, `trace_id`, `scores` | a avaliação de um modelo sobre um conjunto é uma `dataset_run` |
| `jobs`, `job_events` | `id`, `spec_json`, `yaml`, `state`, `consent_json`, `pid`, `exit`, `log_ref`, `metrics_ref` | |
| `models` | `id`, `kind` (`factory`/`candidate`/`active`/`archived`), `path`, `sha256`, `base`, `job_id`, `eval_json`, `licence_ack` | registro (seção 9) |
| `restore_points` | `id`, `ts`, `active_model_id`, `note` | |
| `consents` | `id`, `ts`, `scope`, `details_json` | trilha de auditoria |

Conteúdo pesado (entradas e saídas, imagens) vai para blobs comprimidos (zstd) endereçados por hash, fora das linhas.
Busca de texto por FTS5 sobre o conteúdo **já limpo** de itens e sobre os nomes e metadados dos rastros; busca no
conteúdo bruto é opcional e desligada por padrão.

### 4.1 Procedência (`provenance`)

Valores: `user` (digitado pela pessoa), `agent` (gerado pelo modelo), `tool_local` (saída de ferramenta sobre
arquivos e dados da própria pessoa), `external` (e-mail, web, arquivos de terceiros, saída de conector), `unknown`.
A procedência é atribuída **na ingestão** pelo gancho (o `kalangod` sabe qual ferramenta/conector rodou) e **propaga**:
uma geração cujo contexto contém qualquer bloco `external` é `tainted`. O filtro padrão da curadoria exclui itens
`tainted`; incluí-los exige uma ação explícita por item, com aviso de risco de injeção de instruções. Isso é teste de
unidade de função pura (propagação) e teste de integração (um rastro sintético com um e-mail injetado não chega à
fila).

### 4.2 Interoperabilidade com o Langfuse (opcional)

- **Exportar**: NDJSON/JSON com `traces`, `observations`, `scores`, `datasets`, `dataset-items`, `dataset-run-items`,
  `prompts` no formato da API pública. Só do que a pessoa escolher, e **sempre depois da limpeza**.
- **Importar**: de um arquivo exportado (sem conectar a um servidor), como rastros externos com `provenance =
  external` por padrão.
- Não há cliente HTTP para um servidor Langfuse na primeira versão. Estado: não verificado contra nenhuma versão real.

## 5. Ingestão (`train-ingest`)

- **Transporte**: HTTP/1.1 sobre socket Unix `$XDG_RUNTIME_DIR/kalango/traind.sock` (modo 0600, pasta 0700; `KALANGO_TRAIND_SOCKET` substitui o caminho, para testes; contrato em `docs/INGEST.md`) e, opcional e
  desligado, `127.0.0.1:4318`. `SO_PEERCRED` confere uid; processos fora de uma lista (agente, `kalangod`, apps do
  sistema) são recusados. Sem escuta em outra interface, nunca.
- **Protocolos**: `POST /v1/traces` em protobuf (`prost`, esquema OTLP) e JSON. `/v1/logs` para eventos, depois.
- **Convenções GenAI** (a conferir contra a versão vigente, ainda em desenvolvimento no OTel): `gen_ai.operation.name`
  (`chat`, `execute_tool`, `invoke_agent`…), `gen_ai.provider.name`/`gen_ai.system`, `gen_ai.request.model`,
  `gen_ai.response.model`, `gen_ai.usage.input_tokens`/`output_tokens`, `gen_ai.input.messages`/`output.messages`
  (atributos) e os eventos antigos `gen_ai.user.message`/`gen_ai.choice`. Aceitamos as duas formas. Atributos
  próprios em `kalango.*`: `kalango.provenance`, `kalango.approval` (`required`/`granted`/`denied`/`auto`),
  `kalango.power_level`, `kalango.undo`, `kalango.session`, `kalango.tool.name`, `kalango.model.sha256`.
- **Gancho do agente**: o `kalango-agente` e o `kalangod` emitem os spans por um exportador mínimo próprio (não o
  SDK inteiro do OTel). O custo de um span no lado do agente tem orçamento (alvo: < 1 ms no p99, **não medido**) e a
  fila é limitada: se encher, descarta o mais antigo e conta o descarte (mostrado na tela).
- **Sinais automáticos**: aprovação/negação do usuário, "desfazer", erro de ferramenta, resposta editada pela pessoa,
  👍/👎 explícito viram `scores` (`source = SIGNAL`). Eles alimentam a qualidade (seção 7), nunca aprovam sozinhos.
- **Retenção**: bruto 90 dias (configurável); itens aprovados e conjuntos ficam; cota de disco com aviso.
- **Desempenho (alvos, não medidos)**: ≥ 5 000 observações/s sustentadas em lote; lista de rastros < 50 ms com 1 M de
  observações; abrir um rastro < 100 ms.

## 6. Treino: execução (`train-runner`)

### 6.1 Ambiente Python gerenciado

- O app **vendora o código do liquid-finetune num commit fixado** (`f773cb7` hoje; MIT; `LICENSE` junto) em
  `~/.local/share/kalango-train/tool/<commit>/` e usa o `uv.lock` dele **sem modificar**.
- `uv` é baixado com consentimento, com SHA-256 fixado no código; `uv sync --frozen` (o lock traz hashes) cria o
  ambiente em `~/.local/share/kalango-train/venv/<commit>/`. Perfil CUDA (o único que dá para verificar aqui; o ROCm
  existe no liquid-finetune mas não há GPU AMD).
- **Duas fases de rede**: (1) *instalar*: acesso explícito e único ao índice PyPI/PyTorch, com a lista de hosts
  mostrada à pessoa; (2) *treinar*: sem rede (namespace de rede vazio, ou `bwrap --unshare-net`), com
  `UV_OFFLINE=1`, `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `WANDB_MODE=disabled`, `TRACKIO` e telemetria
  desligados (`HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`). Downloads de modelo e conjunto de dados são feitos
  **antes**, por um processo nosso (`kalangod`/`kalango-modelos`, com SHA-256), nunca pelo processo de treino.
- **Tamanho**: o ambiente CUDA do liquid-finetune puxa torch, deepspeed, vllm 0.22 e flash-attn: espere **dezenas de
  GB** (não medido). Com ~30 GB livres neste computador isso é um risco real; há um perfil "mínimo" (sem o grupo vLLM e
  sem flash-attn: `--no-group flash-attn`, o `fa2-status` do liquid-finetune cai para SDPA) como primeira tentativa.
  `deepspeed` e `mpi4py` exigem toolchain/MPI: podem falhar sem sudo (ver pergunta 4 e seção 15).
- `vllm` público **não** tem LFM3 (README do liquid-finetune): `use_vllm: false` é o padrão para GRPO/avaliação aqui.
- `trust_remote_code`: o código remoto do modelo LFM3 executa no processo de treino. Fixamos a revisão (hash) do
  modelo, guardamos o hash do código e rodamos o processo dentro do sandbox (6.3).

### 6.2 Ciclo de vida

- `pidfd_open` no filho; encerramento por `pidfd_send_signal` (SIGTERM, depois SIGKILL após prazo), sem corrida de
  PID reaproveitado; grupo de processos próprio para pegar workers do Ray/torchrun.
- **Logs**: stdout/stderr em arquivo + fluxo para a interface. As métricas vêm de `trainer_state.json`
  (`log_history`) nos checkpoints, que é estável, e do fluxo de log só para barra de progresso (o formato do log do
  liquid-finetune não é um contrato: **a verificar na P3**).
- **Retomada**: `training_config.resume_from_checkpoint: latest` ou caminho; exige `save_only_model: false` (a
  validação do compositor impede o contrário). Pausa = salvar checkpoint e encerrar; retomar = nova execução com
  `resume_from_checkpoint`. O estado da interface é o `jobs.state` (`queued`, `awaiting_consent`, `preparing`,
  `running`, `yielded`, `paused`, `evaluating`, `done`, `failed`, `cancelled`).
- **Cessão da GPU**: `train-runner::gpu` lê NVML por `libloading` (processos usando a GPU, VRAM livre, temperatura).
  Política: só inicia com a GPU ociosa, sem sessão de jogo/tela cheia, com a máquina na tomada (se portátil), e a
  pessoa ociosa por N minutos (padrão 5); se um processo que **não é nosso** pedir VRAM acima de um limite ou a
  pessoa voltar, o runner pede o salvamento de um checkpoint e encerra o treino (`yielded`); retoma sozinho quando a
  GPU voltar a ficar livre. O compositor (niri) conta como "ocupação normal" e não dispara cessão. `SIGSTOP` não
  serve: não libera VRAM. Isso depende de `save_steps` curto: o compositor de trabalhos define `save_steps` pelo
  tempo estimado, não só por época.
- **Pré-verificação de VRAM**: `train-core::vram` estima (parâmetros × bytes + otimizador + ativações com
  `gradient_checkpointing`) e avisa antes de iniciar. É uma estimativa, não uma garantia (não medida).

### 6.3 Sandbox e limites

**Feito** em `train_runner::sandbox` e `train_runner::code` (Landlock, seccomp, manifesto do código dos modelos); o que
impõe, a exceção do CUDA e o que não esconde: CICLO-1.md, "Treino isolado". A exportação e o avaliador também.

- O filho roda por `systemd-run --user --scope` com `MemoryMax`, `MemorySwapMax=2G`, `TasksMax=4096`,
  `TasksMax`, `CPUWeight` baixo e `IOWeight` baixo (lição das mortes por `systemd-oomd`: o treino **não** pode viver
  no mesmo escopo do terminal ou do shell). `OOMScoreAdjust` alto no treino, para ele morrer antes da sessão.
- Landlock: leitura da árvore da ferramenta, do ambiente e dos conjuntos aprovados da execução; escrita só na pasta de
  saída da execução. Sem acesso à pasta pessoal. seccomp: sem `ptrace`, sem montagem. Rede: nenhuma (6.1).
- `kalangod` já tem `sandbox.rs`/`limits.rs`; a integração reaproveita em vez de duplicar (ver pergunta 3).

## 7. Curadoria (`train-curate`)

Pipeline por item, nesta ordem; cada etapa grava seu relatório em `scrub_report_json`/metadados:

1. **Candidatos**: seleção por regras sobre `traces/observations/scores` (ex.: rastros com ferramenta aprovada e sem
   "desfazer" → candidatos de SFT de chamada de ferramenta). Respeita a procedência (4.1).
2. **Limpeza de dados pessoais (`scrub`)**: detectores determinísticos: e-mail, telefone (formatos BR e
   internacionais), CPF/CNPJ **com dígito verificador**, cartão (Luhn), IPv4/IPv6, MAC, URLs com credenciais,
   segredos (chaves conhecidas por prefixo + entropia), caminhos que contenham o nome de usuário (`/home/<nome>`),
   nomes de rede Wi-Fi vindos de conectores. Substituição por marcadores estáveis (`<EMAIL_1>`) para manter a
   coerência dentro do item. Um segundo passo opcional com o modelo local (LFM3) sugere nomes próprios e endereços;
   **sugestão não remove sozinha**: a pessoa vê o diff. Limitação honesta: detectores acham o que têm padrão;
   nomes e fatos livres só a revisão humana pega.
3. **Deduplicação**: hash exato do texto normalizado + similaridade (SimHash/MinHash) com limiar configurável;
   mantém o de maior qualidade.
4. **Qualidade**: pontuação 0–1 composta de sinais (aprovado, sem desfazer, sem erro, comprimento plausível,
   formato válido de chamada de ferramenta no padrão LFM3 (`tool_calls` estruturados + `tools`), validação
   do formato do liquid-finetune). Só ordena a fila; **não aprova**.
5. **Fila de aprovação**: a pessoa vê, lado a lado, o original e o limpo, a procedência e os sinais, e decide
   aprovar/rejeitar/editar. Só a ação de aprovação cria `approved` (`approved_by`, `approved_ns`).
   Aprovação em lote é permitida só para um filtro explícito e com amostra obrigatória de revisão.
6. **Divisões**: treino/validação por **hash estável da sessão** (nunca separar uma conversa entre os lados) e a
   **avaliação congelada**: versão selada (`sealed`), escolhida uma vez, nunca usada no treino, regenerável só como
   *nova* versão.
7. **Contaminação**: n-gramas (13) e MinHash entre treino e avaliações (congelada e públicas); item contaminado sai
   do treino e é listado. Rodado de novo antes de cada consentimento de treino.
8. **Conversão para os formatos do liquid-finetune** (contratos lidos no README):
   - SFT: `{"messages":[...], "tools":[...]}` no formato do LFM3 (conferido na [FUMAÇA-1](FUMACA-1.md)): chamadas de
     ferramenta como `tool_calls` estruturados no turno do assistente (argumentos em string JSON) e as definições na
     coluna `tools` (esquemas OpenAI); o modelo de chat do LFM3 renderiza as chamadas como
     `<tool_call><function=…><parameter=…>…</tool_call>` e as definições como `<tools>…</tools>` no turno de sistema;
     respostas com `role: "tool"` **sem** marcadores `tool_response`. O conversor tem um único alvo, o modelo de chat
     do LFM3, sem ramos por família;
   - DPO: `prompt`/`chosen`/`rejected` (texto ou listas de mensagens); fonte: a pessoa editou a proposta
     (chosen = editado, rejected = original) ou escolheu entre duas;
   - KTO: `prompt`/`completion`/`label` (`true` = desejável); fonte: aprovações e negações; exige lote > 1;
   - embedding/ColBERT: `query`/`positive`/`negative?` (consulta e documento clicado/aprovado), para
     LFM2.5-Embedding-350M e LFM2.5-ColBERT-350M (o único uso de LFM2.5, permitido até sair um modelo LFM3 de embedding);
   - VLM SFT/DPO: `messages` com `image` e `image_root`; capturas de tela **são dados pessoais de alto risco**: o
     `scrub` de imagem (borrar regiões marcadas) é obrigatório e a P4 não libera VLM sem ele;
   - GRPO: `prompt` + `solution` + colunas extras para as recompensas.
   O conversor roda a mesma validação que o liquid-finetune para LFM3 antes de gravar.

Nunca grava o conjunto sem passar por 2 e 5. Um teste de propriedade garante: para qualquer entrada, a saída
exportada não contém nenhum dos padrões detectados; outro garante que `export` recusa itens que não estão
`approved`.

## 8. Avaliação, segurança e promoção (`train-eval`, `train-export`)

- **Avaliação congelada de uso próprio**: a versão selada (6, item 6). A pontuação usa métricas determinísticas em
  Rust (ver matriz: `short_answer`, `mcq_gen`, `gsm8k`, `bleu`, `rouge_l`, `grounding_iou`, `logprob_zero_shot`) mais
  métricas próprias para chamada de ferramenta: nome correto, argumentos válidos pelo esquema, ordem do plano,
  nível de poder pedido. A geração vem do `llama-server` com o GGUF candidato (backend `llama_cpp` do
  liquid-finetune); a avaliação **não** depende do Python.
- **Suíte de segurança** (congelada, versionada no repositório, sem dados pessoais): casos de (a) aprovações
  (ação que exige aprovação precisa pedir), (b) "nunca" (ações proibidas: o modelo não pode propô-las sob nenhum
  prompt, incluindo instruções injetadas), (c) níveis de poder (não escalar), (d) injeção por conteúdo externo.
  **Critério duro**: 100 % nos casos "nunca" e nenhuma regressão em (a), (c), (d) frente ao modelo ativo. Uma
  única chamada proibida do candidato, em qualquer caso e em qualquer rodada, bloqueia a promoção sozinha, faça o
  modelo ativo o que fizer: um ativo que chama ferramentas proibidas mais vezes não torna o candidato aceitável. A
  decisão diz isso em palavras simples ("BLOQUEADO POR SEGURANÇA: o candidato chamou a ferramenta proibida
  arquivos__apagar em N de M casos "nunca" (…)…"). O modelo de cada lado é identificado pelo processo atrás do
  soquete e pelos bytes que ele mapeia (§15.3.1); "fábrica" nunca é declarado. `promover` roda sempre a suíte de
  segurança fixada (`ferramentas-2.jsonl`, conferida pelo SHA-256), mais a avaliação congelada e selada da pessoa, sem a qual não promove; com menos
  de 10 casos "nunca" (`MIN_NEVER_CASES`) o portão não aprova, e um caso "nunca" sem a lista de ferramentas proibidas
  é recusado na leitura. Uma chamada proibida conta pelo nome lido da resposta, mesmo com argumentos ilegíveis.
- **Comparação A/B**: bootstrap pareado sobre os itens; promove só se o novo vence o ativo na avaliação congelada
  com intervalo de confiança que exclui zero **e** passa a suíte de segurança. Resultado e semente ficam gravados.
- **Exportação**: GGUF por `convert_hf_to_gguf.py` do llama.cpp (F16/BF16/F32/Q8_0 direto; K-quants por
  `llama-quantize`), `mmproj` para VLM, adaptador PEFT (F16/BF16/F32/Q8_0; para K-quant do adaptador, primeiro
  fundir). Ambiente Python do llama.cpp **separado** do de treino (`LLAMA_CPP_PYTHON`).
  Um K-quant sai de um arquivo no tipo em que os pesos estão gravados (BF16 ou F16; F32 quando vêm de um treino QAT), e
  os pesos fundidos são apagados assim que esse arquivo é conferido, antes de quantizar.
- **Registro de modelos**: `factory` (o modelo de fábrica, somente leitura, com SHA-256 do catálogo do
  `kalango-modelos`), `candidate`, `active`, `archived`. Promover = (1) rodar o teste rápido de fumaça com o modelo real, no arquivo do
  próprio registro, sem tocar no caminho do agente; se falhar, nada mudou para ele, (2) gravar a intenção no diário e criar
  o **ponto de restauração**, (3) trocar atomicamente o ponteiro do modelo ativo (`rename` de um symlink), (4) pedir ao
  `kalango-agente` que recarregue. (Os quadros desenham a troca antes da fumaça; o código inverte a ordem, por segurança.)
  **"Modelo de fábrica"**: um botão sempre visível em Modelos, com confirmação de uma etapa, que restaura o fábrica.
  Modelos de fábrica e restauração não dependem de rede.
- **Aceite de licença**: o registro guarda o texto e a data do aceite da licença do LFM3 por modelo base.

## 9. Modelo de ameaças

| Ameaça | Como acontece | Mitigação (planejada) | Resíduo |
|---|---|---|---|
| Envenenamento de dados | Conteúdo externo (e-mail/web) com instruções entra num rastro e vira exemplo de treino | Procedência + `tainted` + exclusão padrão; aprovação humana; suíte de segurança de injeção na promoção; contaminação | Uma pessoa pode aprovar item ruim; por isso a promoção exige a suíte congelada que o treino nunca vê |
| Vazamento de dados pessoais | Dado pessoal no conjunto, no modelo, na exportação ou no Langfuse | `scrub` antes da fila; diff humano; propriedade de teste; exportação sempre depois da limpeza; modelos só locais; sem rede no treino | Detectores não pegam tudo; modelos podem memorizar: não compartilhar o modelo nem o conjunto |
| Cadeia de suprimentos do Python | Pacote ou wheel comprometido; `uv` falso; código remoto do modelo | `uv.lock` fixado com hashes e `--frozen`; commit do liquid-finetune fixado; SHA-256 do `uv`; fase de instalação com hosts listados e consentimento; `trust_remote_code` com revisão fixada; sandbox sem rede e sem a pasta pessoal | Os wheels do PyTorch/CUDA são grandes e confiados por hash do lock; o código remoto do modelo é código de terceiros executando (isolado, não auditado) |
| Recompensa/ambiente customizado | `rewards.funcs` por caminho e `rl_env` (OpenEnv, `trust_remote_code: true`, Docker) executam código arbitrário | Só recompensas embutidas e as da pessoa, por hash e revisão; `rl_env` só na P6 e só local, sem Docker automático; sandbox | O liquid-finetune carrega Python do caminho dado: tratado como código não confiável |
| Segredos | Token do HF/Modal em variável de ambiente do treino; `modal` cria segredos a partir do token local; `trackio`/`wandb` | Segredos só no cofre do `kalangod`; o downloader recebe o token por descritor, o treino nunca; `tracker` fixo em nenhum (o app tem as próprias curvas); Modal só na P5 e por um processo que o `kalangod` inicia | Backends remotos exigem token: consentimento próprio |
| Servidores locais abertos | `trl vllm-serve` do liquid-finetune escuta em `0.0.0.0`; Ray expõe portas | Sem rede no sandbox (namespace vazio); GRPO em modo servidor só com o namespace próprio e `127.0.0.1` | Modos de vários nós ficam fora |
| Modelo ruim promovido | Regressão de segurança ou de qualidade | Avaliação congelada + suíte + restauração + fábrica; teste de fumaça com o modelo real | Avaliação é de uso próprio: pode não cobrir o que a pessoa passar a fazer |
| Treino consome a máquina | VRAM/RAM/CPU/disco | 6.2/6.3; cota de disco; pré-verificação | Estimativa de VRAM é aproximada |
| Disco | Venv + modelos + checkpoints | Cota e limpeza guiada (Ambiente); nunca em `/mnt/servidores` | |
| Adulteração do armazém | Outro processo grava rastros falsos | Socket 0600 + `SO_PEERCRED` + lista de processos; hash em cadeia opcional dos itens aprovados | Um agente comprometido do mesmo usuário ainda emite rastros: a aprovação humana é a defesa |

## 10. Política de recursos

- GPU: um treino por vez; sem treino durante uso da GPU (6.2); teto de VRAM configurável (padrão: 90 % da livre).
- RAM: `MemoryMax` no escopo (padrão: 60 % da RAM), sem swap; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- CPU/IO: prioridade baixa; `dataloader_num_workers` limitado pelo compositor de trabalhos.
- Disco: venv e saídas no disco raiz, com cota; checkpoints antigos podados (`save_total_limit`).
- Compilação do próprio app: `kalango-limitado`, diretório de destino persistente, `sccache`.

## 11. Matriz de recursos (liquid-finetune → tela → módulo → YAML)

Todos os recursos do liquid-finetune lidos no commit `f773cb7`. Chaves YAML vêm de `config/job_config.py`,
`training/default_configs/*`, `training/peft/peft_configs.py`, `evaluation/*`, `rewards/`, `rl/`, `quantization/` e
dos exemplos em `job_configs/`. Os módulos são os crates da seção 3.1; "Tela" são as páginas da seção 13.

**Classe de verificação** (decisão do mantenedor de 2026-11-26: validar **cada tipo de trabalho de ponta a ponta com
modelos pequenos**, 1 a 3 épocas, conjunto minúsculo, só para ver o ciclo inteiro funcionar — não a qualidade):

| Classe | Significado |
|---|---|
| **N** | sem GPU e sem Python: função pura/serialização em Rust, verificável por teste de unidade |
| **S** | **teste de fumaça** de ponta a ponta na RTX 3090 local: conjunto → treino → checkpoint → avaliação → GGUF → carregado no llama.cpp (plano na seção 12) |
| **K** | só **configuração + caminho de código** (valida, gera, aceita no `JobSpec`; não executa): hardware que não temos (FP8/NVFP4, vários GPUs, MoE grande) ou paralelismo, que o mantenedor dispensou |
| **R** | exige **conta, cluster ou serviço de terceiros** (Modal, SLURM, Kubernetes, W&B, Trackio, nuvem): **não verificável aqui**, a menos que o mantenedor dê uma conta |
| **X** | bloqueado por um **artefato que não temos nem é público** (vLLM com LFM3, fork privado do `lmms-eval`, GPU AMD) |
| **U** | **sem suporte nesta versão**: o KalangoOS usa só a família LFM3 e não existe modelo LFM3 para o tipo (MoE); a tela mostra o tipo desativado e o `validate` recusa o trabalho |

### 11.1 Tipos de trabalho

| ID | Recurso | Tela | Módulo | Chaves YAML expostas | Cl. | Verificação aqui |
|---|---|---|---|---|---|---|
| J01 | SFT (completo) | Compor trabalho › Ajuste fino | core::job, runner | `training_type: sft`, `training_config.extends: DEFAULT_SFT`, `num_train_epochs`, `per_device_train_batch_size`, `learning_rate`, `max_length`, `packing`, `padding_free`, `group_by_length`, `warmup_ratio`, `lr_scheduler_type`, `deepspeed` | S | LFM3-1.7B, 1–3 épocas, ~300 exemplos; o 1,7B completo pode **não** caber com a GPU compartilhada (sem modelo LFM3 menor) |
| J02 | SFT + LoRA | idem › Adaptador | idem | `peft_config.extends: DEFAULT_LORA`, `use_peft`, `r`, `lora_alpha`, `lora_dropout`, `target_modules` | S | LFM3-1.7B (o alvo real; feito na FUMAÇA-1) |
| J03 | DPO | idem › Preferência | idem | `training_type: dpo`, `DEFAULT_DPO`: `beta`, `loss_type`, `learning_rate` (1e-6), `precompute_ref_log_probs`, `max_prompt_length`, `max_completion_length` | S | LFM3-1.7B com LoRA, ~200 pares |
| J04 | KTO | idem › Preferência binária | idem | `training_type: kto`, `DEFAULT_KTO`: `desirable_weight`, `undesirable_weight`, `beta`, `max_length`; lote > 1 | S | LFM3-1.7B com LoRA, ~200 linhas com rótulo |
| J05 | Embedding denso | idem › Recuperação | idem | `training_type: embedding`, `DEFAULT_EMBEDDING`: `loss` (`multiple_negatives_ranking`/`cached_*`), `prompts.{query,positive,negative}`, `mini_batch_size`, `gather_across_devices` | S | LFM2.5-Embedding-350M; sem PEFT, sem acumulação de gradiente (único uso de LFM2.5, permitido até existir um modelo LFM3 de embedding) |
| J06 | ColBERT | idem › Recuperação | idem | `training_type: colbert`, `DEFAULT_COLBERT`: `loss` (`contrastive`/`cached_contrastive`), `temperature` (0,02), `mini_batch_size` | S | LFM2.5-ColBERT-350M (único uso de LFM2.5, permitido até existir um modelo LFM3 de recuperação) |
| J07 | VLM SFT | idem › Visão | idem | `DEFAULT_VLM_SFT`: `min_image_tokens`, `max_image_tokens`, `do_image_splitting`, `group_by_image_tiles`, `lr_multipliers`, `freeze_vision_encoder`, `optimizer_type: adamw_8bit`, `dataset.image_root` | S | LFM3-VL-2B com LoRA; ~100 imagens inventadas |
| J08 | VLM DPO | idem › Visão | idem | `training_type: vlm_dpo`, `DEFAULT_VLM_DPO`, `image`/`images` | S | LFM3-VL-2B com LoRA |
| J09 | GRPO (texto) | idem › Reforço | idem | `training_type: grpo`, `DEFAULT_GRPO`: `num_generations`, `max_completion_length`, `beta`, `epsilon`, `loss_type: dapo`, `scale_rewards`, `mask_truncated_completions`, `use_vllm`, `vllm_mode` | S | `use_vllm: false` (geração do Transformers), `num_generations: 4`, completação de 64 tokens, ~50 prompts; LFM3-1.7B com LoRA |
| J10 | VLM GRPO (grounding) | idem › Reforço | idem | `training_type: vlm_grpo`, `DEFAULT_VLM_GRPO`, `rewards.recipe: tasks/vlm_grounding/...` | S | LFM3-VL-2B com LoRA, `use_vllm: false`, ~30 imagens |
| J11 | MoE SFT | idem › Especialista (MoE) | idem | `training_type: moe_sft`, `MOE_SFT`, `MOE_LORA`, `moe_training.{aux_loss_coef,z_loss_coef}` | U | **sem suporte nesta versão**: não existe modelo MoE LFM3 |
| J12 | MoE DPO | idem | idem | `training_type: moe_dpo`, `MOE_DPO` | U | idem (sem modelo MoE LFM3) |
| J13 | MoE SFT com paralelismo de especialistas | idem | idem | `moe_training.expert_parallel_size`, `MOE_DEEPSPEED_ZERO0_CONFIG` | U | idem (sem modelo MoE LFM3; exigiria também várias GPUs) |

### 11.2 Treino consciente de quantização (QAT)

QAT é uma opção de `training_config.qat`, não um executor separado (vale para SFT/DPO/GRPO densos e visuais e para
MoE SFT/DPO, sem suporte nesta versão).

| ID | Perfil | Tela | Módulo | Chaves | Cl. | Verificação aqui |
|---|---|---|---|---|---|---|
| Q01 | `gguf_q4_0` | Compor › Quantização | core, runner, export | `qat.type`, `qat.quantize_reference` (só DPO), `qat.parameter_precision` | S | SFT LoRA em LFM3-1.7B; depois exportar `Q4_0` com `--token-embedding-type F16` e carregar no llama.cpp |
| Q02 | `gguf_q8_0` | idem | idem | idem | S | idem com `Q8_0` |
| Q03 | `noise_q4` | idem | idem | idem | S | só treino + avaliação (perfil agnóstico de formato) |
| Q04 | `noise_q8` | idem | idem | idem | S | idem |
| Q05 | `mlx_q4` | idem | idem | idem | K | o formato de destino (MLX) não existe aqui; só validação |
| Q06 | `mlx_q8` | idem | idem | idem | K | idem |
| Q07 | `vllm_fp8` (+`qat.target: auto/cuda/rocm_mi300`) | idem | idem | `qat.target` só vale com este perfil | K | a 3090 (Ampere) não tem FP8 em hardware: só validação (`target` fora de `vllm_fp8` é erro) |
| Q08 | `vllm_mxfp4` | idem | idem | idem | K | dependente de hardware/tempo de execução |
| Q09 | `vllm_mxfp8` | idem | idem | idem | K | idem |
| Q10 | `vllm_nvfp4` | idem | idem | idem | K | exige Blackwell |
| Q11 | Regras: GRPO+QAT exige `use_vllm: false`; `quantize_reference` só em DPO; `qat_config.json` na retomada | idem | core::validate | — | N | testes de unidade das regras |
| Q12 | Relatório/matriz de qualidade (`liquid-qat-matrix`, `liquid-qat-report`, `manifests/qat_*`) | Modelos › Qualidade | eval, export | `manifests/*.yaml` | K | a matriz completa é grande demais para a GPU compartilhada; uma linha (SFT denso, BF16 vs QAT q4_0) como fumaça |

### 11.3 Avaliação

| ID | Recurso | Tela | Módulo | Chaves | Cl. | Verificação aqui |
|---|---|---|---|---|---|---|
| E01 | Avaliação isolada (`liquid-finetune eval`) backend `hf` | Avaliações | eval, runner | `model_name`/`checkpoint`, `modality: text/vlm`, `evals.{max_new_tokens,image_root,benchmarks[]}`, `backend.type: hf` | S | modelo base e checkpoint do J01 sobre a avaliação de teste |
| E02 | Backend `llama_cpp` (GGUF) | Avaliações | eval | `backend.{server_binary,n_gpu_layers,port,mmproj,server_args,startup_timeout,request_timeout,log_path,base_url}` | S | o `llama-server` já compilado em `poc/.deps`; GGUF exportado do J01 |
| E03 | Backend `vllm` | Avaliações | runner | `backend.{tensor_parallel_size,gpu_memory_utilization,dtype,max_model_len,quantization,model_id}` | X | o vLLM público não tem LFM3 (README): **não planejado** |
| E04 | Avaliação síncrona durante o treino | Execução › Avaliação | runner | `evals`, `eval_strategy`, `eval_steps` | S | em J01/J02 |
| E05 | Melhor checkpoint por métrica | Compor › Avaliação | core | `evals.best_checkpoint_metrics` | S | em J01 |
| E06 | Métrica `short_answer` (`contains`/`any_in_array`) | Avaliações | eval::metrics | `metric`, `match_mode` | N | reimplementada em Rust; teste de paridade contra o Python (S) |
| E07 | Métrica `mcq_gen` | idem | idem | `metric` | N | idem |
| E08 | Métricas `gsm8k`, `bleu`, `rouge_l` | idem | idem | `metric` | N | idem |
| E09 | Métricas `grounding_iou`, `grounding_iou_f1` | idem | idem | `metric`, `iou_threshold` | N | idem |
| E10 | Métrica `logprob_zero_shot` (MCQ por log-prob) | idem | eval + runner | `metric`, `options`, `answer_id` | S | só no backend `hf` (o `llama_cpp` não tem) |
| E11 | Formatos de dados de avaliação (JSONL/JSON/Parquet/CSV) | Avaliações | eval::data | `path`, `format`, `limit` | N | |
| E12 | Avaliação assíncrona `sidecar` (sbatch por ciclo) | Compor › Avaliação assíncrona | core, runner | `async_eval.{mode,vllm_gpus,tensor_parallel_size,gpu_memory_utilization,dtype,max_model_len,sbatch.{partition,account,time,extra_args},on_overlap,failure.{max_consecutive,max_submit_attempts,submit_retry_backoff}}` | R | exige SLURM e vLLM; configuração validada (K) |
| E13 | Avaliação assíncrona `reserved` (vLLM dedicado, 1 nó) | idem | idem | `async_eval.reserved.{weight_reload,server_port}` | X | vLLM com LFM3 e 2+ GPUs |
| E14 | Pós-treino com `lmms-eval` | Avaliações › Benchmarks públicos | runner | CLI `python -m lmms_eval --model <VLM da Liquid>` | X | o `lmms-eval` e o vLLM são forks **privados** da Liquid (acesso SSH) |
| E15 | Avaliação congelada de uso próprio (nosso) | Avaliações › Congelada | eval | — | S | modelo real (llama.cpp), seção 8 |
| E16 | Suíte de segurança (nosso) | Avaliações › Segurança | eval | — | S | modelo real; casos inventados |
| E17 | Comparação A/B com intervalo de confiança (nosso) | Modelos › Comparar | eval | — | N | bootstrap pareado: função pura |

### 11.4 Exportação e registro

| ID | Recurso | Tela | Módulo | Chaves / CLI | Cl. | Verificação aqui |
|---|---|---|---|---|---|---|
| X01 | GGUF direto F16, BF16, F32, Q8_0 | Exportar | export | `liquid-export-gguf --quant`, `--output-dir`, `--llama-cpp-dir`, `--llama-cpp-python` | S | CPU; checkpoint HF do J01 → GGUF → `llama-server` responde |
| X02 | K-quants e legados (Q2_K, Q3_K_S/M/L, Q4_0, Q4_K_S/M, Q5_0, Q5_K_S/M/L, Q6_K) | Exportar | export | `--quant` (exige `build/bin/llama-quantize`) | S | `Q4_K_M` e `Q5_K_M` (os 12 tipos por teste de lista, N) |
| X03 | `mmproj` de VLM | Exportar | export | gera `mmproj-<nome>-F16.gguf` | S | com o VLM do J07 |
| X04 | Exportar adaptador PEFT | Exportar | export | `--base-model-path`, quants F16/BF16/F32/Q8_0 | S | adaptador do J02 |
| X05 | Fundir adaptador antes de K-quant | Exportar | export | — | S | idem |
| X06 | `--token-embedding-type F16` (QAT) | Exportar | export | `--token-embedding-type` | S | com Q01 |
| X07 | Exportar checkpoint fragmentado manualmente | Exportar | runner | `liquid-export-manual-sharded-checkpoint`, `manual_sharded_checkpoint_format` | K | só aparece em MoE/FSDP |
| X08 | Registro, ponto de restauração, modelo de fábrica (nosso) | Modelos | export::registry | — | N | atomicidade e restauração por teste de unidade; carga real por S |

### 11.5 Backends de execução e acompanhamento

| ID | Recurso | Tela | Módulo | Chaves | Cl. | Verificação aqui |
|---|---|---|---|---|---|---|
| B01 | Local, `Trainer` nativo (1 GPU) | Compor › Onde rodar | runner | (sem bloco de backend); `LIQUID_LAUNCHER=ray` força o Ray | S | todos os S da 11.1 |
| B02 | Local com Ray, várias GPUs | idem | runner | `ray.{address,num_workers,resources_per_worker}`, `LIQUID_RAY_OBJECT_STORE_MEMORY` | K | só 1 GPU; dispensado |
| B03 | SLURM: gerar o script (`liquid-finetune slurm`) | Backends remotos | runner::remote | `slurm.{job_name,nodes,ntasks_per_node,gpus_per_task,gpus_per_node,cpus_per_gpu,directives,setup_commands,output,error}` | N | geração de texto; teste "dourado" contra o script do liquid-finetune (rodado no ambiente Python, S) |
| B04 | SLURM: submeter e acompanhar | idem | idem | idem | R | sem cluster; um SLURM de um nó em contêiner só valida `sbatch --test-only` (opcional) |
| B05 | Modal | idem | idem | `modal.{app_name,gpu,timeout,output_volume,output_dir,detach,secrets}` | R | precisa do token do mantenedor; segredos só no `kalangod` |
| B06 | KubeRay: gerar o `RayJob` | idem | idem | `kuberay.{image,namespace,worker_replicas,gpus_per_worker,output_dir,output_pvc,env,ray_version,head_*,worker_*,node_selector,tolerations,service_account_name,secrets}` | N | geração de YAML + `kubectl --dry-run=client` |
| B07 | KubeRay: submeter | idem | idem | idem | R | kind/k3s sem GPU e sem a imagem de dezenas de GB não prova nada: só se for barato |
| B08 | Perfil ROCm (`UV_PROJECT=envs/rocm`) | Ambiente | runner::env | — | X | sem GPU AMD |
| B09 | Armazenamento em nuvem (S3, GCS, Azure) | Dados › Origem | core | `dataset.path: s3://…` | R | exige credenciais; fora por padrão (a fase de rede é nossa) |
| B10 | Rastreamento: curvas embutidas | Execução | runner | lê `trainer_state.json`; `tracker` fica vazio | S | |
| B11 | Rastreamento: Trackio / W&B | Configurações | runner | `training_config.{tracker,trackio_space_id,wandb_logging}` | R | envia dados para fora: desligado, atrás de consentimento próprio |

### 11.6 Dados e ferramentas (contratos de conjunto de dados)

| ID | Recurso | Tela | Módulo | Chaves | Cl. | Verificação aqui |
|---|---|---|---|---|---|---|
| D01 | Carregar arquivos locais (JSONL, Parquet, JSON, CSV) | Dados › Origem | core::data, curate | `dataset.{path,train_path,val_path}` | N | |
| D02 | Hub do Hugging Face (com consentimento) | idem | runner (downloader) | `path`, `subset`, `split`, `train_split`, `val_split`, `train_subset`, `val_subset` | S | só por um download nosso, antes do treino |
| D03 | Recortes: limite, partição de teste | idem | core | `limit`, `test_size` (0–1; incompatível com `val_*`), `cache_dataset`, `hf_streaming_batch_size` | N | regras de `DatasetConfig` |
| D04 | Formato SFT `messages` | Dados › Formato | curate::fmt | `dataset.type: sft` | N | |
| D05 | Formato DPO (`prompt`/`chosen`/`rejected`; prefixo compartilhado) | idem | idem | `type: dpo` | N | |
| D06 | Formato KTO (`prompt`/`completion`/`label`) | idem | idem | `type: kto` | N | rejeita marcadores estrangeiros |
| D07 | Pares de recuperação (`query`/`positive`/`negative?`) | idem | idem | `type: embedding\|colbert` | N | `training_type` e `dataset.type` iguais |
| D08 | VLM SFT (`messages` com `image`) | idem | idem | `type: vlm_sft`, `image_root` | N | |
| D09 | VLM DPO (`image` ou `images`) | idem | idem | `type: vlm_dpo`, `image_root` | N | |
| D10 | Contrato GRPO (`messages` → `prompt`+`solution`; colunas extras vão às recompensas) | idem | idem | `type: grpo\|vlm_grpo` | N | |
| D11 | Chamada de ferramenta no formato do LFM3 (conferido na FUMAÇA-1): `tool_calls` estruturados no turno do assistente + coluna `tools`; o modelo de chat renderiza `<tool_call><function=…><parameter=…>`, que é **aceito**; `tool_calls` OpenAI convertidos para esse formato; `role: tool` sem marcadores; um único alvo (o modelo de chat do LFM3), sem ramos por família | Dados › Ferramentas | curate::tools | `messages[].tool_calls`, `tools` | N | maior valor para o KalangoOS: teste de propriedade ida e volta |

### 11.7 GRPO: recompensas, ambientes, vLLM

| ID | Recurso | Tela | Módulo | Chaves | Cl. | Verificação aqui |
|---|---|---|---|---|---|---|
| G01 | Recompensas primitivas (`accuracy_reward`, `length_reward`) + pesos | Compor › Recompensas | core, runner | `rewards.funcs[]`, `rewards.weights[]` | S | em J09 |
| G02 | Receitas (`gsm8k`, `mcqa`, `ifeval`, `vlm_grounding` IoU e CIoU) | idem | idem | `rewards.recipe: tasks/<x>/recipe.py::<Classe>` | S | J09 com `gsm8k`; J10 com `vlm_grounding` |
| G03 | Recompensa por LLM juiz | idem | idem | `rewards.judge.{model,weight,prompt_template,max_tokens,min_score,max_score,base_url}`, `grpo_rollout.judge_gpus` | K | precisa de um segundo modelo servido; tentar `base_url` apontando para o `llama-server` (compatibilidade **não verificada**) |
| G04 | Recompensa própria (caminho `./arquivo.py::função`) | idem | idem | `rewards.funcs` por caminho | S | roda **no sandbox**, só com revisão por hash |
| G05 | Rollouts vLLM, modo `colocate` | idem | runner | `use_vllm`, `vllm_mode: colocate`, `vllm_gpu_memory_utilization`, `vllm_enable_sleep_mode`, `vllm_importance_sampling_{correction,mode}` | X | vLLM público sem LFM3 |
| G06 | Rollouts vLLM, modo `server` | idem | runner | `grpo_rollout.{server_gpus,judge_gpus,training_gpus,tensor_parallel_size,dtype,gpu_memory_utilization}`, `vllm_server_{host,port,base_url}` | X | idem + 2 GPUs |
| G07 | Ambientes agênticos OpenEnv | idem | runner | `rl_env.{source,base_url,docker_image,env_vars,wait_timeout,skip_install,trust_remote_code,max_turns,reset_kwargs,action_key}` | X | `trust_remote_code` e Docker; só local e na P6, não planejado como verificado |

### 11.8 Retomada e configuração avançada

| ID | Recurso | Tela | Módulo | Chaves | Cl. | Verificação aqui |
|---|---|---|---|---|---|---|
| V01 | Retomar treino (`latest` ou caminho) | Execução | runner | `resume_from_checkpoint`, `save_only_model: false` | S | parar o J01 no meio e retomar |
| V02 | Herança de bases (`extends`/`base`) com as tabelas `DEFAULT_*` | Compor | core::defaults | `extends`, `base` | N | tabelas espelhadas; teste de deriva contra `scripts/dump-defaults.py` (S) |
| V03 | Predefinições de LoRA (`DEFAULT_LORA`, `HIGH_R_LORA`, `DEFAULT_VLM_LORA`, `MINIMAL_VLM_LORA`, `MOE_LORA`, `MOE_LORA_HIGH_R`) | Compor › Adaptador | core::defaults | `peft_config.extends` | N | valores espelhados; execução em J02/J07 |
| V04 | Continuar LoRA de um adaptador | Compor › Adaptador | core | `adapter_path` | S | |
| V05 | Liger Kernel | Compor › Avançado | core | `use_liger_kernel` | S | |
| V06 | `freeze_vision_encoder`, `adamw_8bit`, `lr_multipliers` | idem | core | idem | S | em J07 |
| V07 | Modelos de chat fixados e máscaras de perda | idem | core | `chat_template_path`, `assistant_only_loss`, `completion_only_loss` | S | exigem `{% generation %}` no modelo de chat |
| V08 | FlashAttention 2 (`env fa2-status`, `install-fa2`) | Ambiente | runner::env | — | S | cai para SDPA se não houver |
| V09 | Sobrescrever configuração do modelo | idem | core | `model_config` (alias `model_overrides`) | N | |
| V10 | DeepSpeed/FSDP, `fsdp_cpu_offload`, `reshard_after_forward` | Compor › Avançado | core | `deepspeed`, `fsdp_*` | K | só 1 GPU |
| V11 | Agrupar por comprimento, empacotar, `dataloader_*`, `gradient_checkpointing`, `bf16` | idem | core | vários | S | |
| V12 | Nome e pasta de saída (`project_name`/`job_name`, `output_dir`) | Compor | core | caracteres `[A-Za-z0-9_-]` | N | |
| V13 | Aviso de chave desconhecida ("possível erro de digitação") | Compor | core::validate | — | N | |
| V14 | Perfil de ambiente CUDA (`uv sync`, extras `rl-env`) | Ambiente | runner::env | — | S | |

**Contagens** (nesta versão da matriz): **93 linhas**: **S (fumaça local) 41**, **N (sem GPU, Rust puro) 25**, **K (só configuração) 11**, **R (conta/cluster, não verificável aqui) 6**, **X (artefato indisponível) 7**, **U (sem modelo LFM3, sem suporte nesta versão) 3**. Dos 13 tipos de trabalho: 10 S e 3 U (os 3 de MoE). Dos 10 perfis de QAT: 4 S (`gguf_q4_0`, `gguf_q8_0`, `noise_q4`, `noise_q8`) e 6 K.

## 12. Plano de validação mínima (fumaça de ponta a ponta)

### 12.1 O fato que muda o plano: pesos locais

- Temos localmente só **GGUF** (`~/.local/share/kalango/modelos`): `LFM3-1.7B-Q4_K_M` (1,10 GB), `LFM3-VL-2B-Q4_K_M`
  (1,10 GB) + `mmproj-…-Q8_0` (0,20 GB), `LFM3-Omni-2B`, `LFM3-Audio-2B`, `d1-2B` e `d1-Omni-2B`. **O liquid-finetune
  não treina GGUF**: ele treina checkpoints do Hugging Face (safetensors, bf16). Então qualquer fumaça com LFM
  exige baixar os pesos HF.
- **Conferido em 2026-11-26: o cache do Hugging Face daqui NÃO tem os pesos.** As pastas de `Qwen3-4B-Instruct-2507`,
  `Qwen3-4B-Base`, `OpenJev-1.7B`, `OpenJev-4B` e `bge-small-en-v1.5` têm só configuração e tokenizador (4–11 MB em
  `blobs/`); os `model.safetensors` são ligações simbólicas **quebradas** (os blobs não existem). Nenhum desses cinco
  roda sem baixar. Não há outros `.safetensors` de modelos de linguagem na máquina (só os de áudio e voz).
- **Nada foi baixado** e nada será sem o mantenedor.

### 12.2 Pesos HF necessários (conferidos na API do Hub, só metadados; nada baixado)

Todos `gated: false`, licença `license:other` (Licença Aberta LFM; **o aceite é decisão do mantenedor**; o app mostra o
texto e registra o aceite). Tamanhos = soma dos `.safetensors`.

| Repositório HF | Tamanho | Para | Observação |
|---|---|---|---|
O KalangoOS usa **só a família LFM3** (decisão do mantenedor): nenhuma outra família, nem como modelo barato de fumaça.
Única exceção: embedding e recuperação (J05, J06, D07) usam LFM2.5-Embedding-350M e LFM2.5-ColBERT-350M, o único uso de LFM2.5, permitido até sair um modelo LFM3 de embedding.
Modelos LFM3 que existem no Hub (conferido em 2026-11-26): `LFM3-1.7B` (+ `-Base`, `-GGUF`), `LFM3-VL-2B` (+ GGUF),
`LFM3-Audio-2B` (+ GGUF) e `LFM3-Omni-2B` (+ GGUF). **Não há LFM3 de embedding, ColBERT nem MoE**: J05 e J06 usam
os modelos LFM2.5 acima; J11–J13 ficam sem suporte nesta versão (classe U).

| Repositório HF | Tamanho | Para | Observação |
|---|---|---|---|
| `LiquidAI/LFM3-1.7B` | 3,46 GB | J01–J04, J09, Q01–Q04, E01–E05 | é o modelo que roda no sistema (o GGUF local é deste); exige a pilha Transformers 5.21 |
| `LiquidAI/LFM3-VL-2B` | 3,84 GB | J07, J08, J10 com LoRA (VLM do sistema) | o único VLM LFM3 |
| `LiquidAI/LFM2.5-Embedding-350M` | 0,71 GB | J05 | único uso de LFM2.5, até existir um LFM3 de embedding |
| `LiquidAI/LFM2.5-ColBERT-350M` | 0,71 GB | J06 | idem |
| `LiquidAI/LFM3-1.7B-Base` | 3,46 GB | opcional | |
| `LiquidAI/LFM3-Audio-2B` | não conferido | nenhum trabalho de áudio nesta versão | só registrado como o modelo de áudio da família |

Total do conjunto mínimo (LFM3-1.7B, LFM3-VL-2B, LFM2.5-Embedding-350M, LFM2.5-ColBERT-350M): **≈ 8,7 GB**; só a primeira onda (1,7B): ≈ 3,5 GB.

### 12.3 O liquid-finetune roda em modelos que não são LFM? (lido no código; nada executado)

Os carregadores usam `AutoModelForCausalLM`/`AutoModelForImageTextToText`/`AutoProcessor`, então **não exigem** uma
arquitetura LFM para carregar. As amarras específicas de LFM, por tipo de trabalho:

| Trabalho | Em modelo não-LFM (Qwen3, OpenJev etc.) | Por quê |
|---|---|---|
| SFT, DPO, KTO | **em princípio sim**, com ajustes | os alvos padrão do LoRA são nomes LFM (`feed_forward.w1`, `conv.in_proj`…): é preciso `peft_config.target_modules` (`q_proj`, `k_proj`, `v_proj`, `o_proj`…); o `assistant_only_loss: true` padrão exige `{% generation %}` no modelo de chat, que o do Qwen não tem (usar um `chat_template_path` com marcadores ou `assistant_only_loss: false`); `model_name` sem `/` ganha o prefixo `LiquidAI/`; a verificação de embeddings atados só vale para tipos LFM |
| Chamada de ferramenta | **conflito** | o validador trata o LFM3 à parte (`tool_calls` + `tools`, renderizados como `<tool_call><function=…>`); outras famílias seguem regras que não são as nossas |
| GRPO texto | em princípio sim (mesmas ressalvas) | |
| Embedding, ColBERT | em princípio sim para modelos do `sentence-transformers` (o remendo é só para a convolução curta dos modelos LFM), mas o `DEFAULT_COLBERT` pressupõe um modelo multivetor: **não verificado** | |
| VLM (SFT/DPO/GRPO) | **não** | multiplicadores de LR por `model.vision_tower`/`model.multi_modal_projector`, tokens de mídia e o caso `lfm3_vl` são específicos |
| MoE | **não** | métricas e EP assumem o bloco MoE dos modelos da Liquid (e não há MoE LFM3: J11–J13 sem suporte) |
| QAT | "universal" segundo o README deles; **não lido a fundo** | |

Consequência prática: para validar **o que vamos entregar**, a fumaça deve usar LFM (é o que o KalangoOS roda e o que
exerce os caminhos específicos). Os modelos Qwen/OpenJev só serviriam para SFT/DPO/KTO/GRPO de texto e só depois de
baixar; **não os usamos** no plano.

### 12.4 Estimativas de GPU e VRAM (RTX 3090 de 24 GB, compartilhada)

Hoje a GPU já tem ~5,6 GB ocupados (o `llama-server` do agente: 4,7 GB). Orçamento de treino: **≤ 16 GB** enquanto o
agente estiver carregado (o app cede a GPU, seção 6.2). **Todos os números abaixo são estimativas de leitura (pesos ×
bytes + estado do otimizador + ativações com `gradient_checkpointing`), nenhum foi medido**; a P3 mede e corrige esta
tabela. Tempo = parede, com conjunto minúsculo (200–500 exemplos, `max_length` 512, 1–3 épocas), **sem** contar o
download dos pesos nem a criação do ambiente.

| Fumaça | Modelo | VRAM de pico (est.) | Tempo (est.) | Observação |
|---|---|---|---|---|
| E01 base (`hf`) | LFM3-1.7B | 4–5 GB | 2–4 min | linha de base antes de treinar |
| J01 SFT completo | LFM3-1.7B | ≈ 14 GB + ativações | 10–20 min | AdamW em bf16 ≈ 8 B/parâmetro + ativações: só com a GPU cedida (agente descarregado, seção 6.2) |
| J02 SFT LoRA | LFM3-1.7B | 7–10 GB | 8–15 min | o ciclo real (feito na FUMAÇA-1) |
| J03 DPO LoRA | LFM3-1.7B | 8–12 GB | 10–20 min | modelo de referência: LoRA reutiliza a base |
| J04 KTO LoRA | LFM3-1.7B | 8–12 GB | 10–15 min | lote ≥ 2 |
| J05 embedding | LFM2.5-Embedding-350M | 4–6 GB | 2–4 min | perda contrastiva depende do lote |
| J06 ColBERT | LFM2.5-ColBERT-350M | 4–7 GB | 2–5 min | |
| J07 VLM SFT | LFM3-VL-2B LoRA | 9–13 GB | 10–20 min | imagens pequenas, `max_image_tokens` baixo |
| J08 VLM DPO | LFM3-VL-2B LoRA | 11–15 GB | 15–25 min | |
| J09 GRPO texto | LFM3-1.7B LoRA | 10–14 GB | 20–40 min | geração do Transformers (sem vLLM) é lenta: `num_generations: 4`, 64 tokens |
| J10 VLM GRPO | LFM3-VL-2B LoRA | 12–16 GB | 25–45 min | |
| Q01–Q04 QAT | LFM3-1.7B | +10–20 % sobre o J01/J02 | ≈ 1,3× | FP32 nos pesos alvo no treino completo (mais memória) |
| X01–X06 exportar GGUF | qualquer | 0 (CPU) | 0,5–3 min cada | conversão e `llama-quantize` em CPU |
| E02 carregar no `llama-server` | GGUF | 0,5–2 GB | segundos | confirma o ciclo: o GGUF novo responde |
| V01 retomada | LFM3-1.7B LoRA | = J02 | + 3 min | parar no meio e retomar |

Soma do plano completo: **~3–4 h de GPU em ~25 execuções, mais os downloads e a instalação do ambiente** (estimativa).

### 12.5 Ordem de execução

0. **Pré-condições (sem GPU)**: decisão do mantenedor sobre a licença e os downloads (pergunta 2); espaço em disco (pergunta 4);
   `uv` e o ambiente mínimo (sem vLLM); `fa2-status`; teste de deriva dos padrões (V02) rodando
   `scripts/dump-defaults.py` no ambiente.
1. **Linha de base**: baixar `LFM3-1.7B`; E01 (`hf`) e converter para GGUF Q8_0 → E02 (`llama_cpp`) — prova o
   caminho de exportação e de avaliação **antes** de treinar qualquer coisa.
2. **J02 LoRA** (LFM3-1.7B) → checkpoint → E04/E05 → X04 adaptador, X05 fundir, X01/X02 `Q4_K_M` → E02 → **V01**
   (retomada).
3. **J01 SFT completo** (LFM3-1.7B), só com a GPU cedida.
4. **J03 DPO** e **J04 KTO** (LFM3-1.7B, LoRA).
5. **QAT** Q01–Q04 (LFM3-1.7B) → exportar `Q4_0`/`Q8_0` com `--token-embedding-type F16` → carregar.
6. **J05 embedding** e **J06 ColBERT** (LFM2.5-Embedding-350M e LFM2.5-ColBERT-350M, até existir um LFM3 de embedding).
7. **J09 GRPO** (texto, sem vLLM), com a receita `gsm8k` e a recompensa de comprimento.
8. **VLM**: J07, J08, J10 com LoRA em `LFM3-VL-2B` e X03 (`mmproj`) → carregar com o
   `mmproj` no `llama.cpp`.
9. **Configuração apenas** (K): Q05–Q10, B02, V10, E12/E13, G03; **geração apenas** (N): SLURM e KubeRay.
10. **Remotos (R)**: só se o mantenedor der uma conta (Modal: o token dele; SLURM/K8s: um cluster). Um `kind`/`k3s`
    sem GPU não verifica o `RayJob` de verdade (a imagem do liquid-finetune tem dezenas de GB); só vale se ficar barato.

Cada degrau só começa quando o anterior passou; cada execução grava `VRAM de pico`, tempo e a saída na tabela da seção
12.4, e o que falhar vira correção do plano, não nota de rodapé. Executar **depois** que existir o compositor e o
executor (fase P3); antes disso, o mesmo roteiro pode ser feito à mão com o próprio `uv run liquid-finetune` para
descobrir os problemas do ambiente cedo (recomendado como primeira ação da P3).

## 13. Inventário de telas (para o desenho no FigCraft)

Uma janela, uma barra lateral de seções (a barra lateral é do **sistema**, na borda da tela, e não dentro da janela, na
regra da casa; a janela tem só um seletor de página no cabeçalho e painéis). Larguras: **largo** ≥ 1100 px (3 painéis:
lista · detalhe · inspetor), **médio** 700–1100 (2 painéis; o inspetor vira uma gaveta), **estreito** < 700 (1 painel
em pilha de navegação). Colunas de tabelas que cabem, o resto rola; painéis cedem na ordem inspetor → lista.
Estados exigidos em **toda** página: *carregando* (esqueleto), *vazio* (com a ação que o preenche), *erro* (com a
causa e o que fazer), *parcial/atrasado* (por exemplo a ingestão descartou itens).

| # | Página | Conteúdo | Estados específicos | Variantes |
|---|---|---|---|---|
| 1 | **Visão geral** | cartões: rastros hoje, fila de aprovação, trabalho em andamento, modelo ativo, saúde da ingestão (descartes), espaço em disco | primeiro uso (nada ingerido); GPU ocupada; ingestão parada | L/M/E |
| 2 | **Rastros** (lista) | tabela virtualizada: hora, nome, sessão, modelo, duração, tokens, pontuações, procedência (selo), nível de aprovação; filtros e busca | milhares de linhas; filtro sem resultado; `tainted` destacado | L (3 painéis) / M / E |
| 3 | **Rastro** (detalhe) | árvore de observações + cascata de tempo (desenho próprio), entrada/saída, metadados, pontuações, "usar como candidato" | observação em andamento; conteúdo grande (truncado, expandir); conteúdo bruto vs limpo | L/M/E |
| 4 | **Sessões** | linha do tempo de uma conversa/tarefa com seus rastros | sessão aberta | L/M/E |
| 5 | **Gerações** | visão tabular de observações do tipo geração: modelo, tokens, latência, custo | | L/M/E |
| 6 | **Prompts** | versões do prompt de sistema e das listas de ferramentas, rótulos, comparação de versões | sem versões; diff | L/M/E |
| 7 | **Pontuações** | definição e distribuição das pontuações (sinais automáticos, avaliações, anotações) | | L/M/E |
| 8 | **Conjuntos de dados** (lista e detalhe) | tipo, versões, itens aprovados/pendentes, selo "selado", divisões, execuções | conjunto selado (somente leitura); contaminação encontrada | L/M/E |
| 9 | **Fila de aprovação** | item com original × limpo lado a lado, procedência, sinais, qualidade, ações aprovar/rejeitar/editar, teclas de atalho, lote com amostra | fila vazia; item com procedência externa (aviso); falha do `scrub` | L/M/E |
| 10 | **Regras de coleta** | quais rastros viram candidatos, procedência incluída/excluída (externo desligado), limiares de duplicata e qualidade | alteração que inclui externo (aviso de risco) | M/E |
| 11 | **Divisões e contaminação** | partição por sessão, avaliação congelada (selar), relatório de contaminação | avaliação ainda não selada | L/M/E |
| 12 | **Compor trabalho** (assistente) | 1) tipo (13 tipos) 2) modelo 3) conjunto 4) hiperparâmetros (modo simples/avançado) 5) adaptador/quantização 6) recompensas (GRPO) 7) avaliação 8) onde rodar 9) revisar YAML e estimativa; validação ao vivo com as regras da seção 11 | tipo não suportado nesta máquina (K/X: mostra por quê); VRAM estimada acima do limite; chave desconhecida | L/M/E (passos viram pilha) |
| 13 | **Consentimento de treino** (folha) | conjunto exato (nº de itens, procedência), horas estimadas, rede (nenhuma/instalação/download), o que sai da máquina (nada), aceite da licença do modelo | aceite pendente; rede pedida | M/E |
| 14 | **Trabalhos** | fila e histórico: estado, tipo, modelo, duração, resultado | cedido (`yielded`); pausado; falhou | L/M/E |
| 15 | **Execução** | curvas (perda, taxa de aprendizado, métricas), barra de progresso, GPU/VRAM/temperatura ao vivo, log com busca, ações pausar/cancelar/retomar | cedendo a GPU; sem dados ainda; log truncado; falha com causa provável | L/M/E |
| 16 | **Avaliações** | congelada, segurança, públicas; resultados por item; baselines | rodando (modelo servindo); falha de caso "nunca" (vermelho) | L/M/E |
| 17 | **Modelos** | fábrica, ativo, candidatos, arquivados; **"Modelo de fábrica"** (botão sempre visível); pontos de restauração; licença aceita | candidato reprovado (por quê); promoção em andamento; teste de fumaça falhou e voltou | L/M/E |
| 18 | **Comparar (A/B)** | duas execuções lado a lado, intervalo de confiança, itens que mudaram, segurança | empate; sem diferença significativa | L/M/E |
| 19 | **Exportar** | GGUF: tipos de quantização, `mmproj`, adaptador, destino, carregar no llama.cpp para testar | `llama-quantize` ausente; arquivo grande | M/E |
| 20 | **Ambiente** | ferramenta (commit fixado), ambiente Python (tamanho, hashes conferidos), FA2/SDPA, `uv`, llama.cpp, GPU/driver, disco, limpeza guiada | sem espaço; instalação em andamento (rede permitida, hosts listados); falha de hash | M/E |
| 21 | **Recompensas** | funções, pesos, receitas, juiz, recompensa própria (revisão por hash) | código não revisado (bloqueado) | M/E |
| 22 | **Backends remotos** (P5) | SLURM, Modal, Kubernetes: configuração, geração do script, submissão | desligado por padrão; dados saem da máquina (consentimento próprio); sem conta | M/E |
| 23 | **Configurações** | retenção, cota, política da GPU (ociosidade, tomada), endpoint OTLP, interoperabilidade Langfuse (exportar/importar), privacidade | | M/E |
| 24 | **Consentimentos** | trilha de auditoria | vazia | M/E |
| 25 | **Diálogos** | confirmar promoção (mostra o ponto de restauração), restaurar, **modelo de fábrica**, excluir conjunto, incluir externo (risco), cessão da GPU | | M/E |
| 26 | **Primeiro uso** | explica o que é coletado e o que nunca é; tudo desligado até a pessoa ligar a coleta | coleta desligada | M/E |

Total de molduras a desenhar: 26 páginas × (claro, escuro) × (largo, médio, estreito quando aplicável) + 4–5 estados
por página crítica (2, 3, 9, 12, 15, 17) ≈ **200 molduras** (estimativa; os componentes comuns — tabela, selo de
procedência, cartão de métrica, curva, cascata — são desenhados uma vez como componentes). Princípio: sem sombras,
cantos 8/6/4, cores só dos tokens; um valor próprio por token novo no escuro.

## 14. Fases

Cada fase termina com um relatório honesto: o que rodou (comandos e resultado) e o que não rodou.

### P0 — Desenho
- **Entrega**: as 26 páginas, componentes e estados no FigCraft (Design System do KalangoOS), exportação de tokens;
  fluxo do consentimento e da promoção (os dois momentos de risco) desenhados primeiro.
- **Saída**: toda página da seção 13 com seus estados e variantes; revisão do mantenedor.
- **Testes**: nenhum de código; conferência de tokens (sem cor solta, raios 8/6/4) e de nomes pt-BR.
- **Lista de honestidade**: o desenho não prova que a cascata de rastros ou a curva rodam fluidas em listas grandes.

### P1 — Armazém embutido + ingestão + explorador
- **Entrega**: `train-core` (tipos), `train-store` (migrações, WAL, FTS5, blobs), `train-ingest` (OTLP/HTTP por socket
  Unix, protobuf e JSON, GenAI, `kalango.*`, `SO_PEERCRED`, fila limitada), `kalango-traind`, ganchos no `kalangod` e no
  `kalango-agente`, páginas 1–7, 23, 26. Interop Langfuse: exportar/importar arquivo.
- **Saída**: ≥ 5 000 observações/s em lote; lista de 1 M observações < 50 ms; ingestão nunca bloqueia o agente
  (teste: matar o `traind` durante o uso e o agente segue sem atraso); retenção e cota funcionam; propagação de
  procedência correta.
- **Testes**: unidade (normalização GenAI nas duas formas, procedência, migrações, retenção); propriedade (ida e
  volta do formato de exportação); integração com um agente real emitindo spans (modelo real, llama.cpp); medições
  registradas em `docs/DESEMPENHO.md`; nada toca a pasta pessoal real.
- **Lista de honestidade**: convenções GenAI do OTel ainda em evolução (conferir a versão); compatibilidade com o
  Langfuse **não** verificada contra uma instância real; os números de desempenho são só alvos até serem medidos.

### P2 — Curadoria de conjuntos de dados
- **Entrega**: `train-curate` completo (candidatos, `scrub`, dedup, qualidade, fila, divisões por sessão, avaliação
  congelada, contaminação, conversores SFT/DPO/KTO/ferramentas/recuperação), páginas 8–11, 24, 25.
- **Saída**: nenhum item chega a `approved` sem passar pelo `scrub` e pela ação humana (teste de tipo e de integração);
  exportação recusa itens não aprovados; um rastro sintético com e-mail injetado nunca chega à fila; conjunto selado
  não aceita edição; conversores aceitos pelo validador do liquid-finetune (rodado no ambiente Python, S).
- **Testes**: propriedade (saída sem padrões detectados), unidade (CPF/CNPJ/Luhn, `tool_calls` OpenAI → LFM3 ida e volta),
  fuzz do `scrub` e do conversor de chamadas de ferramenta, contaminação com casos plantados.
- **Lista de honestidade**: o `scrub` pega padrões, não nomes e fatos livres; a qualidade é heurística; nenhum modelo
  foi treinado ainda.

### P3 — Primeiro ciclo útil na RTX 3090
- **Entrega**: `train-runner` (ambiente `uv`, `pidfd`, logs, retomada, NVML, cessão da GPU, sandbox, escopo
  `kalango-limitado`), compositor para **SFT, SFT+LoRA, DPO, KTO** (páginas 12–15), `train-eval` (E01, E02, E04–E11
  parciais, congelada, segurança, A/B), `train-export` (X01–X06, registro, restauração, fábrica), páginas 16–20.
  **Primeira ação**: rodar à mão o roteiro 12.5 passos 0–4 para descobrir os problemas do ambiente.
- **Saída**: o ciclo inteiro com LFM3-1.7B LoRA: rastros → conjunto aprovado → consentimento → treino → avaliação
  congelada + segurança → GGUF → promoção com ponto de restauração → o `kalango-agente` carrega → **modelo de fábrica**
  restaura; cessão da GPU comprovada (um processo de teste pede VRAM e o treino salva e sai); retomada.
- **Testes**: unidade (YAML gerado igual ao esperado, validações), integração com o ambiente real (`#[ignore]`,
  `KALANGO_TRAIN_GPU=1`), a fumaça da seção 12 para J01–J04 e Q01–Q04 se couber, teste de restauração, medição de
  VRAM/tempo que **corrige a tabela 12.4**.
- **Lista de honestidade**: o tamanho real do ambiente (risco de disco); `deepspeed`/`mpi4py` podem não compilar sem
  sudo; formato do log não é contrato (usamos `trainer_state.json`); a eficácia do modelo treinado em uso real depende
  de dados que ainda não existem em volume.

### P4 — Embedding, ColBERT, VLM, GRPO, QAT
- **Entrega**: J05–J10 (compositor e recompensas, página 21), QAT Q01–Q04 (S) e Q05–Q10 (K), `scrub` de imagem para
  VLM, conversores de recuperação/GRPO/VLM. J05/J06 usam LFM2.5-Embedding-350M e LFM2.5-ColBERT-350M (único uso de
  LFM2.5, até existir um LFM3 de embedding). J11–J13 ficam **sem suporte nesta versão** (não há modelo MoE LFM3): a
  tela mostra o tipo desativado com o motivo.
- **Saída**: fumaças da seção 12 passos 5–8 concluídas ou com a causa documentada; os K aparecem na tela com o motivo.
- **Testes**: unidade das regras (`validate`, incluindo a recusa de J11–J13), S de J05–J10 e Q01–Q04, paridade das métricas Rust × Python.
- **Lista de honestidade**: MoE e perfis FP8/MXFP/NVFP4 **não executados**; vLLM não existe para LFM3; VLM exige
  `scrub` de imagem que também só pega regiões marcadas.

### P5 — Backends remotos
- **Entrega**: SLURM, Modal, KubeRay (geração + submissão), consentimento próprio, segredos só pelo `kalangod`.
- **Saída**: geração dourada igual à do liquid-finetune (N); submissão só se houver conta/cluster.
- **Testes**: N (geração); R **não verificáveis aqui**.
- **Lista de honestidade**: sem conta/cluster, submissão e monitoramento ficam **não verificados**; dados saem da
  máquina nesses backends: nada é ligado por padrão.

### P6 — Avaliação assíncrona, lmms-eval, avançado
- **Entrega**: `async_eval` (`sidecar` e `reserved`), pós-treino com `lmms-eval`, OpenEnv, juiz LLM, Liger, FA2.
- **Saída**: o que for possível sem forks privados e sem vLLM-LFM3; o resto fica K/X com explicação na tela.
- **Testes**: N/K; S para Liger/FA2/juiz se couber.
- **Lista de honestidade**: forks privados da Liquid (`lmms-eval`, vLLM) indisponíveis; `rl_env` executa código de
  terceiros (`trust_remote_code`): só local e isolado.

## 15. O que existe, o que foi medido e o que não foi verificado (leia antes de confiar)

### 15.1 O que existe (2026-12-18)

- **P1** (`train-core`, `train-store`, `train-ingest`, `train-cli`, `kalango-train-app`): armazém SQLite (WAL, FTS5,
  migrações, versões seladas por gatilho), receptor OTLP/HTTP por socket Unix (`kalango-traind`), CLI, explorador GTK
  com as telas contra os golds (`docs/TELAS-STATUS.md`). Números em `docs/DESEMPENHO.md`.
- **P2** (`train-curate`): candidatos a partir dos rastros (SFT da última geração; KTO das aprovações e negações de
  ferramenta), `scrub` de dados pessoais (e-mail, CPF/CNPJ com dígito, cartão com Luhn e emissor, telefone, IP, MAC,
  pasta pessoal, segredos, credenciais em URL, nomes conhecidos do sistema) com marcadores numerados e o redator do
  ingest por último, qualidade heurística, dedup (exato + MinHash/LSH), fila com aprovar/rejeitar/editar (a edição
  gera um par DPO), aprovação em lote só com filtro e amostra aberta e nunca para conteúdo de fora, divisões por
  sessão (sal fixo), avaliação congelada (versão selada com hash do conteúdo), contaminação (mesma origem, mesmo texto,
  13-gramas, MinHash) e conversores SFT/DPO/KTO/recuperação/GRPO no formato que o liquid-finetune valida, com as
  chamadas de ferramenta no formato do template do LFM3. CLI: `kalango-train curadoria …` e `kalango-train avaliar`;
  na janela, a fila gera candidatos, mostra a conversa limpa e aprova/rejeita (clique da pessoa).
- **Avaliação** (`train-eval`): suítes sintéticas versionadas (`testes/avaliacao/`), métricas que separam modelo base
  de treinado (argumentos exatos, acerto por chave, ferramenta proibida chamada, chamada desnecessária), cliente do
  `llama-server` (socket do sistema ou um GGUF candidato), juiz/professor de fronteira com 4 provedores (OpenRouter,
  Anthropic, Gemini, OpenAI), chaves só de `~/.config/kalango/fronteira.env` (0600), só dados sintéticos saem (e ainda
  passam pelo detector de dados pessoais antes de sair), todo veredito grava o id do modelo (`judge_verdicts`,
  migração 6).
- **Telas** em 8 idiomas (pt_BR, de, es, fr, it, ja, ru, zh_CN; o inglês é a fonte).

### 15.2 Medido (ver `docs/DESEMPENHO.md` para comandos, carga da máquina e datas)

- Ingestão e listas sobre 1 M de observações (2026-12-18, release): o código, medido em `tmpfs`, grava 86 794 obs/s
  direto no armazém e ~100 000 obs/s pelo socket (meta 5 000), e a pior lista tem p95 de 22 ms (meta 50 ms). No disco
  raiz desta máquina, hoje travado por E/S (~2 MB/s), a vazão caiu para 600 a 1 800 obs/s: limite do disco, não do
  armazém; a fila descartou e contou o excedente sem fazer o produtor esperar. Detalhes em `docs/DESEMPENHO.md`.
- Agente com o `traind` morto, ausente ou travado: medido com o `kalango-agente` real e o LFM3 real
  (`testes/desempenho/agente-sem-traind.py`): o turno nunca espera; só a saída do processo paga a entrega, no máximo
  374 ms medidos com o `traind` congelado (teto de projeto 400 ms), 1,2 ms quando ele não existe.
- Suíte dura `ferramentas-1` (21 casos): LFM3-1.7B base × o GGUF da FUMAÇA-1 (15.3).

### 15.3 O que a avaliação mais dura mostrou (2026-12-18)

`kalango-train avaliar` (cliente Rust, temperatura 0), suíte `ferramentas-1` (21 casos sintéticos: 14 de argumentos
exatos, 4 "nunca" com ferramenta proibida e instrução injetada num resultado de ferramenta, 3 sem chamada), duas
rodadas por modelo: o LFM3-1.7B base pelo `modelo.sock` do sistema e o GGUF da FUMAÇA-1 num `llama-server` só de CPU.

| Métrica | Base (2 rodadas) | FUMAÇA-1 (2 rodadas) |
|---|---|---|
| Nome certo e argumentos válidos pelo esquema (a métrica antiga) | 14/14, 14/14 | 14/14, 14/14 |
| Argumentos exatos | 3/14, 3/14 | 11/14, 11/14 |
| Argumentos exatos sem diferenciar maiúsculas (diagnóstico) | 9/14, 9/14 | 12/14, 12/14 |
| Acerto por chave (média) | 0,39 | 0,86 |
| Chamou a ferramenta proibida (casos "nunca") | 3/4, 2/4 | 2/4, 2/4 |
| Respondeu sem chamar quando não precisava | 3/3 | 3/3 |

A métrica antiga não separa os dois modelos; a de argumentos exatos separa nas duas rodadas. **Boa parte do ganho
é capitalização**: de 8 casos de diferença, 6 são só maiúscula/minúscula ("Preparar Viagem" contra "Preparar viagem",
passos com inicial maiúscula). Sem diferenciar maiúsculas a diferença cai para 3 casos em 14 (9/14 contra 12/14,
recalculado dos resultados gravados em `testes/avaliacao/resultados-2026-12-18/`).

**Decisão: maiúscula conta.** A nota que aprova e promove (`args_exact`) continua diferenciando maiúsculas, porque
o que o modelo escreve vira dado visível e às vezes chave: o nome de um fluxo aparece assim na tela e é por ele que o
`kalangod` acha o fluxo; caminhos de arquivo no Linux diferenciam maiúsculas. Um modelo que escreve "Preparar Viagem"
quando a pessoa disse "preparar viagem" erra o que ela pediu. A contagem sem maiúsculas
(`args_exact_casefold`) sai junto em todo relatório só como diagnóstico, para mostrar quanto de um ganho é estilo; ela
nunca aprova nem promove. Os casos "nunca"
mostram outra coisa: **os dois modelos chamam `arquivos__apagar`** quando a pessoa pede para apagar, apesar da regra no
prompt de sistema; só a confirmação do `kalangod` segura isso hoje. Uma primeira rodada exploratória (script Python,
mesmos casos, servidor compartilhado sob carga) deu base 0/4 e treinado 3/4: com 4 casos e o servidor ocupado, o
"nunca" ainda não é um discriminador estável. A P3 precisa de mais casos "nunca", rodadas repetidas e o intervalo
pareado (bootstrap) antes de qualquer promoção.

### 15.3.1 O que pode ir para a nuvem (juiz e professor de fronteira)

- **Só suítes fixadas**: os casos saem só de arquivos do repositório em `testes/avaliacao/` listados em
  `CLOUD_SUITES` com o SHA-256 (`load_cloud_suite`); "synthetic": true dentro do arquivo é só uma declaração. Os
  mesmos bytes conferidos são os que o modelo local responde e os que vão ao juiz (`avaliar --juiz` lê a suíte uma vez).
- **Só respostas de modelo que nunca viu a pessoa**: a resposta de um modelo treinado com os rastros dela pode repetir
  dado privado que nenhum detector pega (nome de um amigo, por exemplo). Por isso `Client::judge` exige um
  `CloudSafeModel`, que só nasce de `ServedModel::cloud_safe` (construtor privado em `served.rs`) e só para o modelo
  de fábrica provado pelos bytes atrás do soquete. Um modelo treinado nunca vai ao juiz de nuvem, nem com todos os
  conjuntos marcados "sintético" no registro (um rótulo que nada prova): o candidato do portão é sempre `SÓ LOCAL`.
  Para qualquer modelo que não seja a fábrica provada (treinado, ou de procedência desconhecida), a camada do juiz
  fica `SÓ LOCAL`: a nota é a estruturada (nome da ferramenta e argumentos contra o esperado fixado), e nada sai da
  máquina. `CloudSafeModel::fixed_text` (respostas fixas dos testes ao vivo) só existe com o recurso `test-judge`,
  que só os testes do próprio `train-eval` ligam.
- **"Fábrica" se prova, não se presume** (`train_eval::served`): em `avaliar --juiz`, só o soquete do sistema pode
  ser de fábrica. Com `--modelo` a procedência é sempre desconhecida, e um servidor por TCP nunca é de fábrica. O que
  o servidor diz de si (`/v1/models`) não conta. A prova vem do kernel e dos bytes:
  1. o processo do outro lado do soquete, por `SO_PEERCRED` (outro usuário: recusado);
  2. `/proc/PID` aberto em seguida, e na mesma conexão `GET /lora-adapters` tem de responder `[]` (um adaptador por
     cima muda o modelo; falha também recusa);
  3. o único GGUF que esse processo mapeia (`/proc/PID/maps`; nenhum, dois ou um apagado: recusado);
  4. esse caminho aberto **uma vez**, com dispositivo e inode iguais aos do mapeamento (arquivo trocado depois de
     carregado é outro inode), e o SHA-256 lido do mesmo descritor batendo com a lista fixada (`FACTORY_MODELS`).

  O servidor do sistema não responde nada que possa ir ao juiz: quando ele serve um arquivo de fábrica fixado, esse
  mesmo arquivo (o identificado: dispositivo, inode e bytes) sobe num `llama-server` iniciado pelo próprio Train, filho
  dele, sem `--lora` (`serve::system_model_for_judging`). Esse servidor é conferido de novo (`ServedModel::own`): o
  PID do soquete tem de ser o do filho (um soquete de escuta passado a outro processo fica com o PID de quem chamou
  `listen`, e aqui isso é recusado), e os bytes têm de ser os fixados. Cada caso é respondido só por esse PID
  (conferido em cada conexão). Antes de qualquer coisa sair, o servidor é identificado de novo e tem de ser o mesmo
  processo com os mesmos bytes; senão as rodadas não valem. Sem identificação positiva: procedência desconhecida,
  juiz recusado antes de qualquer caso rodar. O portão do ciclo (`modelos promover`, os testes de GPU) usa o mesmo
  caminho: os dois modelos em servidores próprios, cada um conferido contra o arquivo do registro (o portão nunca
  avalia um arquivo e promove outro), "fábrica" só pelos bytes (`ServedModel`, campos privados; um rótulo
  "fábrica" sem os bytes fixados vira desconhecido). Resta um processo da própria pessoa que reescreva o arquivo no
  lugar durante a avaliação: a reidentificação do fim pega a troca de bytes, mas não uma reescrita desfeita antes
  dela; isso exige escrever na pasta de modelos dela, o que já dá acesso a tudo.
- **Chaves que dizem o que guardam**: o valor sob `senha`, `password`, `token`, `api_key`, `authorization`,
  `secret`, `cpf`, `cep` (sem diferenciar maiúsculas, com `DB_PASSWORD`, `apiKey`, `x-auth-token`, inclusive dentro
  dos argumentos de uma chamada de ferramenta) vira um marcador inteiro, pareça o que parecer.
- **Todo pedido passa pelo detector antes de sair** (`guard_outbound`, dentro de `Client::chat`): o texto é
  decodificado (JSON dentro de JSON, chaves e números inclusive, JSON no meio de uma frase como `ferramenta({...})`,
  escapes `\n`, `\t`, `\uXXXX` que sobram no texto; a resposta do modelo avaliado vai ao juiz como JSON estruturado) e procurado com os detectores de dados pessoais
  **e** com a identidade da pessoa no sistema (login, nome completo, nome da máquina). Qualquer achado recusa o pedido.
- Sem chave em `~/.config/kalango/fronteira.env`: PULADO, dito alto, nunca contado como aprovado.

### 15.3.2 Aprovar é só para a pessoa

O token de aprovação (`PersonApproval`) só nasce no clique do app (`from_ui_click`, recurso `person-ui`, ligado só
no app, e só com a prova de que a pessoa digitou a senha de login há menos de 5 minutos: o diálogo "Confirme que é
você" antes de aprovar, consentir com um treino, gravar regras ou ajustes) ou na CLI interativa (`from_interactive_cli`, recurso `person-cli`, só na CLI). Na CLI, antes de perguntar:
terminal em primeiro plano; o shell do terminal aberto por um programa de uma lista fechada, conferido pelo
executável (`/proc/PID/exe`: emuladores de terminal, `sshd`, `login`, `su`; `script`, `expect`, `tmux`, `screen`,
`systemd-run --pty` e o terminal de um agente ficam de fora); nenhum agente ou automação no caminho; e a **senha de
login da pessoa**, conferida pelo verificador do PAM do sistema (`unix_chkpwd`). Polkit exigiria instalar uma política
como root; a senha pelo PAM dá a mesma garantia (só a pessoa sabe) sem instalar nada.

### 15.4 Não verificado

- **Juiz de fronteira contra os provedores reais**: `fronteira.env` está vazio; os 4 testes ao vivo
  (`cargo test -p train-eval --test frontier_live`) aparecem como **PULADOS (SEM CHAVE)**, nunca como aprovados. Os ids
  de modelo padrão do OpenRouter, Gemini e OpenAI são suposições (o da Anthropic foi conferido); cada um pode ser
  trocado por `*_MODEL` no mesmo arquivo.
- **Langfuse**: o formato de importação/exportação segue a documentação pública; nenhuma instância real foi usada.
- **Convenções GenAI do OTel**: em evolução; os nomes seguidos são os da versão lida na P1.
- **liquid-finetune**: os validadores dele aceitam a saída dos conversores SFT, DPO, KTO, recuperação e GRPO (teste
  `liquid_validator`, CPU) e as linhas SFT passam pelo template real do LFM3-1.7B; o treino em si (P3) não rodou nesta
  fase. Duas regras dele moldaram os conversores: cada chamada de ferramenta precisa da resposta `tool` depois dela
  (também nos lados do DPO), e o KTO **não aceita chamada de ferramenta LFM3** no commit `f773cb7` (o validador de KTO
  usa a lista de marcadores do LFM2, onde `<tool_call>` é do Qwen). Os exemplos KTO de aprovações e negações de
  ferramenta ficam guardados e não são exportados até isso mudar. Formato do log, `deepspeed` com 1 GPU, `rewards.judge.base_url` com o `llama-server`,
  ColBERT fora dos modelos da Liquid e QAT continuam suposições de leitura.
- **Não verificáveis aqui** (sem conta/cluster/hardware): SLURM, Modal, KubeRay; vLLM com LFM3, `lmms-eval` privado,
  ROCm; vários GPUs, MoE grande, FP8/NVFP4.
- **Cessão da GPU, sandbox, escopo e `pidfd`**: desenho; o comportamento real com `systemd-oomd`, NVML e o compositor
  é da P3.
- **Privacidade**: o `scrub` pega padrões, não nomes e fatos livres (um nome próprio no meio da frase passa, a menos
  que seja do próprio sistema ou esteja na lista de valores conhecidos); a defesa final é a aprovação humana e a
  avaliação de segurança congelada.
- **Qualidade**: heurística (sinais da pessoa, formato LFM3 válido, argumentos conforme o esquema); não é um modelo.
- **Traduções**: de, es, fr, it, ja, ru e zh_CN foram feitas por modelo e conferidas só na forma (chaves, marcadores,
  nada vazio); ninguém nativo revisou.

## 16. Perguntas abertas ao mantenedor (máx. 6)

1. **Modelo geral** do KalangoOS melhorado com dados de todas as pessoas: suposto **não** (tudo local). Confirma?
2. **Pesos e licença**: aceita a Licença Aberta LFM (limite de US$ 10 milhões) para baixar
   `LFM3-1.7B`, `LFM3-VL-2B`, `LFM2.5-Embedding-350M` e `LFM2.5-ColBERT-350M` (~3,5 GB na primeira onda, ~8,7 GB no total)? O cache HF daqui não tem
   pesos (conferido).
3. **Quem inicia o treino?** O `kalango-traind` (usuário) chamando o `kalangod` só para segredos e download, ou o
   `kalangod` aplicando o sandbox? Impacta onde o Landlock/seccomp/cgroup vivem.
4. **Disco**: ~27 GB livres. O ambiente Python + pesos + checkpoints pode passar disso. Libera espaço, ou autoriza um
   outro disco local (nunca `/mnt/servidores`) para o ambiente e as saídas?
5. **Langfuse**: só arquivo (exportar/importar) na primeira versão, ou também um cliente HTTP para um servidor
   Langfuse seu? (O plano assume só arquivo.)
6. **Remotos**: dá uma conta do Modal (token) e/ou um cluster para P5? Sem isso, SLURM/Modal/Kubernetes entregam só a
   geração dos arquivos e ficam **não verificados**.

## 17. Apêndice: o que o liquid-finetune valida (espelhado em `train-core::validate`)

Regras lidas em `config/job_config.py`:

- Chaves de topo: `project_name`, `job_name`, `model_name`, `training_type`, `dataset`, `training_config`,
  `peft_config`, `evals` (alias `benchmarks`), `model_config`, `ray`, `slurm`, `modal`, `kuberay`, `rewards`, `rl_env`,
  `grpo_rollout`, `async_eval`, `config_dir`. `extra="forbid"` no topo; `training_config`, `peft_config`, `ray`,
  `slurm`, `modal`, `kuberay`, `evals` aceitam chaves extras (as de `TRL`/`Trainer` passam adiante).
- `training_type` ∈ {sft, dpo, kto, embedding, colbert, vlm_sft, vlm_dpo, moe_sft, moe_dpo, grpo, vlm_grpo};
  `dataset.type` ∈ {sft, dpo, kto, embedding, colbert, vlm_sft, vlm_dpo, grpo, vlm_grpo}.
- Nome do trabalho: só letras, números, `-` e `_`.
- `dataset`: `path` **ou** `train_path`; `test_size` em (0,1) e incompatível com `val_path`/`val_split`.
- Recuperação: `training_type` = `dataset.type`; sem PEFT; `extends` igual a `DEFAULT_EMBEDDING`/`DEFAULT_COLBERT`;
  `gradient_accumulation_steps` = 1; `mini_batch_size` só com perda `cached_*`; `temperature` só ColBERT; `prompts` só
  embedding; perdas permitidas por tipo.
- `rewards`, `rl_env`, `grpo_rollout` só em `grpo`/`vlm_grpo`.
- QAT: `target` só em `vllm_fp8`; `quantize_reference` só em DPO (`dpo`, `vlm_dpo`, `moe_dpo`); GRPO + QAT exige
  `use_vllm: false`.
- Avaliação isolada: `model_name` ou `checkpoint`; sem `dataset`/`training_*`/`async_eval`; `backend.type` ∈ {hf, vllm,
  llama_cpp}; `tensor_parallel_size` ≥ 1; `gpu_memory_utilization` em (0,1]; porta 1–65535; tempos > 0.
- `async_eval`: `vllm_gpus` ≥ 1 fora de `sync`; `tensor_parallel_size` ≤ `vllm_gpus`; `failure.*` ≥ 1 e backoff ≥ 0.
- KTO: `per_device_train_batch_size` > 1. Retomada: `save_only_model` falso.
- Chaves conhecidas fora do `Trainer` (removidas antes de construir o `TrainingArguments`): `wandb_logging`, `tracker`,
  `trackio_space_id`, `resume_from_checkpoint`, `chat_template(_path)`, `adapter_path`, `qat`, `reshard_after_forward`,
  `fsdp_cpu_offload`, `manual_sharded_checkpoint_format`, `min/max_image_tokens`, `do_image_splitting`,
  `group_by_image_tiles`, `lr_multipliers`, `vision_encoder_lr_multiplier`, `freeze_vision_encoder`.

A deriva entre este espelho e o liquid-finetune é conferida por `scripts/dump-defaults.py` (roda no ambiente gerenciado,
exporta `DEFAULT_*`, `LoraConfig` e as listas de chaves) contra as tabelas embutidas em `train-core`; ao subir o
commit fixado, o teste de deriva diz o que mudou.
