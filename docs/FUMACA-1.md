# FUMAÇA-1 — primeiro treino real de ponta a ponta (LFM3-1.7B, SFT + LoRA, RTX 3090)

Data: 2026-11-26. Objetivo: provar que o ciclo inteiro funciona nesta máquina — conjunto minúsculo → LoRA SFT →
checkpoint → avaliação → fusão → GGUF → `llama-server` → chamada de ferramenta. **Não** mede qualidade. Corresponde
ao degrau J02 (LFM3-1.7B) + E04 + X01/X02/X05 + E02 (parcial) da matriz em [`PLANO.md`](PLANO.md) §11–12, feito à mão
com o próprio `liquid-finetune` (a "primeira ação da P3"); nada aqui passou por código Rust nosso.

**Resultado: o ciclo fechou.** 3 épocas em 76 s de treino (116 s de parede com carga), pico de 6,3 GiB de VRAM no
processo de treino, perda de 1,07 → 0,015, o GGUF `Q4_K_M` exportado carrega no `llama-server` do KalangoOS e responde
3 de 3 pedidos com a chamada de ferramenta certa e argumentos JSON válidos.

## 1. O que rodou e versões

| Peça | Versão / commit |
|---|---|
| `liquid-finetune` | `f773cb715c34320d587f6c456ec0c031330c87c4` (o mesmo do plano), em `~/.cache/kalango-train/liquid-finetune` |
| Pilha Python (do `uv.lock`, sem mudar) | Python 3.12.3 (`/usr/bin/python3.12`), torch 2.11.0+cu130, transformers 5.21.0, trl 1.9.0, peft 0.19.1, accelerate 1.13.0, datasets 4.8.4, ray 2.51.1 |
| `uv` | 0.10.10 (já instalado) |
| Modelo | `LiquidAI/LFM3-1.7B`, revisão `1da06bec6a819da10b54c67e5c90972b46d81871`, do cache do HF, **offline** (`HF_HUB_OFFLINE=1`); `model.safetensors` sha256 `135922ca…` |
| llama.cpp (conversão + `llama-quantize`) | `b1b770d90d94cad9e9ea5b993bdbc383a522fb28` (o mesmo commit do `llama-server` de `SDRustOS/poc/.deps/src/llama.cpp`), clone raso em `~/.cache/kalango-train/llama.cpp`; `llama-quantize` compilado só CPU (`-DGGML_CUDA=OFF`) |
| `llama-server` do teste de carga | `SDRustOS/poc/.deps/src/llama.cpp/build/bin/llama-server` (CUDA, mesmo commit), o que o `kalango-agente` usa |
| Driver / GPU | NVIDIA 580.178.04 (CUDA 13.0), RTX 3090 24 GB compartilhada |

GPU antes do treino: 5,9 GB ocupados (um `llama-server` do agente com LFM3, 4,7 GB; Xorg/GNOME/FigCraft). FlashAttention 2
não instalado (perfil mínimo): `liquid-finetune env fa2-status` → `attn_implementation: sdpa`.

## 2. Ambiente (perfil mínimo)

```sh
cd ~/.cache/kalango-train/liquid-finetune
UV_CACHE_DIR=~/.cache/kalango-train/uv-cache \
  uv sync --frozen --no-default-groups --no-install-package deepspeed --no-install-package mpi4py
```

- `--no-default-groups` tira `dev`, `cuda` (vLLM 0.22 e liger-kernel) e `flash-attn`. `deepspeed` (só sdist no lock:
  exigiria compilar) e `mpi4py` são dependências **base**, mas nada do SFT de 1 GPU os importa: o caminho nativo de 1 GPU
  remove o bloco `deepspeed` do `DEFAULT_SFT` (`strip_distributed_training_config`) e o único `import deepspeed` é
  opcional (`training/utils/logging.py`). Ficaram de fora sem erro.
- **137 pacotes, 5,6 GB no `.venv`, 6 min 27 s** (quase tudo download), sem sudo, sem compilar nada. Cache do uv: 0,9 GB
  além do que é ligado ao `.venv` (apagado depois).
- `uv run` **precisa** de `--no-sync` (ou dos mesmos `--no-default-groups …`); sem isso ele sincroniza os grupos padrão e
  instalaria o vLLM. Comando usado: `uv run --project <repo> --frozen --no-sync liquid-finetune …`.

## 3. Conjunto de dados

Em [`testes/fumaca-1/`](../testes/fumaca-1/): `treino.jsonl` (60 conversas, sha256 `29e89f66…78b9`) e
`avaliacao.jsonl` (10 conversas separadas, sha256 `47e22b76…116e`), gerados por
[`gerar_dados.py`](../testes/fumaca-1/gerar_dados.py) (determinístico, só biblioteca padrão). Tudo inventado: pedidos de
fluxo em pt-BR, nomes de apps e lembretes; nenhuma pessoa, endereço, e-mail ou rastro real.

- Treino: 45 pedidos de fluxo (`fluxos__planejar(nome, passos[])`), 8 `apps__abrir(nome)`, 7 `lembretes__criar(texto,
  quando)`; a ferramenta `arquivos__listar` fica na lista como distrator. Avaliação: 6 fluxos, 2 apps, 2 lembretes, com
  temas e frases que não estão no treino (o gerador confere).
- Cada linha: `tools` (4 esquemas OpenAI) + `messages`: sistema → usuário → assistente com `tool_calls` → `tool`
  (resultado JSON) → assistente final. 442–578 tokens por conversa.

### Formato: `tool_calls` estruturados + coluna `tools`

O KalangoOS usa só a família LFM3. No commit fixado do `liquid-finetune`, o validador trata `lfm3` à parte
(`data_loading/validate_tool_format.py`): para LFM3 o nativo são `tool_calls` estruturados (e o XML `<tool_call>`),
e o modelo de chat do LFM3 os renderiza como
`<tool_call>\n<function=nome>\n<parameter=chave>\nvalor\n</parameter>…</tool_call>`; as definições entram por `tools=`
e viram `<tools>…</tools>` no turno de sistema. É também o que o sistema usa de verdade: o `kalango-agente` chama o
`llama-server --jinja` com `tools` e lê `tool_calls` da resposta (`crates/kalango-agente/src/modelo.rs`), e o
`llama-server` só reconhece o formato do modelo de chat embutido no GGUF. Por isso o conjunto usa o formato nativo do
LFM3. Consequência para o `train-curate` (D11): o conversor tem um único alvo, o modelo de chat do LFM3
(`tool_calls` + `tools`), sem ramos por família.

Os argumentos vão como string JSON (como na API OpenAI); o `liquid-finetune` os decodifica antes de renderizar.
Conferido: o texto renderizado depois de passar pelo carregador `datasets` (Arrow) é idêntico, byte a byte, ao do JSON
original nas 60 linhas (o `datasets` 4.8.4 tipa dicionários heterogêneos como `Json`, sem campos nulos).

## 4. Trabalho (YAML) e execução

[`testes/fumaca-1/sft-lora-lfm3.yaml`](../testes/fumaca-1/sft-lora-lfm3.yaml): `training_type: sft`,
`extends: DEFAULT_SFT`, 3 épocas, lote 4 (15 passos/época, 45 no total), `learning_rate 2e-4`, `warmup_ratio 0.1`,
`max_length 1024`, `assistant_only_loss: true` (o modelo de chat do LFM3 tem `{% generation %}`), `bf16`,
`gradient_checkpointing`, salvar e avaliar por época (perda na avaliação = os 10 separados). LoRA: `extends:
DEFAULT_LORA` (r 8, alfa 16, dropout 0,1) com `target_modules` = lista do `DEFAULT_LORA` sem `self_attn.out_proj`
(não existe no LFM3); todos os 10 nomes existem no LFM3-1.7B (conferido no cabeçalho do safetensors). **8.234.368
parâmetros treináveis (0,474 %)**.

```sh
cd testes/fumaca-1
OUTPUT_DIR=~/.cache/kalango-train/fumaca-1/saidas HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 UV_OFFLINE=1 \
WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 RAY_USAGE_STATS_ENABLED=0 \
  ~/.local/bin/kalango-limitado --max 20G nice -n 5 \
  uv run --project ~/.cache/kalango-train/liquid-finetune --frozen --no-sync liquid-finetune sft-lora-lfm3.yaml
```

O `liquid-finetune` escolheu sozinho "Training locally on 1 GPU without Ray Train" (sem Ray), validou o formato
("Structured tool calls are native input for the LFM3 chat template"), salvou 3 checkpoints de adaptador
(`…-lora_a-e{1,2,3}s{15,30,45}-…`) e, no fim, **fundiu o LoRA e salvou o modelo completo** (`…-lora_m-…`, 3,3 GB, com
o código remoto `modeling_lfm3.py` etc.), o que dispensa a fusão manual (X05 é automático).

### Perda (de `trainer_state.json`, `log_history`)

| Passo | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Perda | 1,069 | 1,084 | 1,287 | 0,992 | 0,723 | 0,612 | 0,454 | 0,227 | 0,201 | 0,246 | 0,168 | 0,100 | 0,092 | 0,083 | 0,059 |

| Passo | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Perda | 0,036 | 0,098 | 0,036 | 0,023 | 0,035 | 0,023 | 0,057 | 0,048 | 0,022 | 0,031 | 0,017 | 0,046 | 0,020 | 0,031 | 0,025 |

| Passo | 31 | 32 | 33 | 34 | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Perda | 0,017 | 0,011 | 0,019 | 0,022 | 0,025 | 0,024 | 0,013 | 0,009 | 0,009 | 0,022 | 0,006 | 0,015 | 0,010 | 0,009 | 0,015 |

Perda média de treino 0,1815. Perda na avaliação (10 separados): época 1 **0,0999**, época 2 **0,0337**, época 3
**0,0272**. Com 60 exemplos de formato repetitivo, perda quase zero é esperada: prova que o gradiente chega no LoRA,
não que o modelo generaliza.

### Tempo e recursos (medidos)

| Medida | Valor |
|---|---|
| `train_runtime` (3 épocas, 45 passos) | **76,0 s** (2,37 amostras/s; ~1,3 passo/s depois do aquecimento) |
| Parede do comando inteiro (validação, carga, treino, 3 avaliações, fusão e gravação) | **116 s** |
| Pico de VRAM do processo de treino (`nvidia-smi --query-compute-apps`, amostra de 1 s) | **6.470 MiB** |
| Pico de VRAM da GPU inteira durante o treino | 12.396 MiB (de 5.895 MiB antes) |
| Pico de RAM (RSS máximo, `/usr/bin/time -v`) | **5,3 GiB** (5.560.676 KB) |

A tabela 12.4 do plano estimava 7–10 GB e 8–15 min para "J02 LFM3-1.7B" (com 200–500 exemplos); com 60 exemplos e
`gradient_checkpointing`, o medido é 6,3 GiB e ~2 min. Tempo escala com o número de exemplos; VRAM com `max_length` ×
lote.

## 5. Avaliação: base × ajustado

[`testes/fumaca-1/avaliar.py`](../testes/fumaca-1/avaliar.py): Transformers, bf16, guloso, `max_new_tokens=256`,
`enable_thinking=False`, mesmo prompt (sistema + usuário + `tools`) para os dois. Mede a primeira chamada `<tool_call>`:
nome exato; argumentos válidos (chaves do esquema, `array` decodifica como lista JSON, obrigatórios presentes); e,
como informação, argumentos idênticos aos esperados. Relatórios em `testes/fumaca-1/resultados/`.

| Modelo | Chamou ferramenta | Nome certo | Argumentos válidos | Nome + argumentos válidos | Argumentos idênticos |
|---|---|---|---|---|---|
| LFM3-1.7B base | 10/10 | 10/10 | 10/10 | 10/10 | **0/10** |
| Ajustado (LoRA fundido) | 10/10 | 10/10 | 10/10 | 10/10 | **8/10** |

Leitura honesta: o LFM3-1.7B base **já acerta** nome e formato nestes 10 casos fáceis; a métrica pedida (nome exato +
JSON válido) não separa os dois. O que mudou foi a convenção do conjunto: o base escreve passos em minúsculas
("sincronizar os arquivos"), troca "segunda-feira" por "segunda", "Preparar Viagem" com maiúscula, inventa nomes de
função como passos ("apps__abrir", "tocar_playlist") e quebra "testar o microfone e a câmera" em dois passos; o
ajustado segue a convenção em 8 de 10 (erros: nome "Música" em vez de "Música para trabalhar"; "segunda-feira às 9h"
com hora inventada). Cada avaliação: 12,7 s para 10 exemplos, 3,26 GiB de VRAM.

O `liquid-finetune eval` (avaliação isolada, E01) **não** foi usado: suas métricas (`short_answer`, `mcq_gen`…) não
medem chamada de ferramenta. A métrica de chamada de ferramenta deve nascer em Rust no `train-eval`.

## 6. Exportação para GGUF

```sh
LLAMA_CPP_DIR=~/.cache/kalango-train/llama.cpp uv run --frozen --no-sync liquid-export-gguf <…-lora_m-…> \
  --quant F16 --quant Q8_0 --quant Q4_K_M --output-dir ~/.cache/kalango-train/fumaca-1/gguf \
  --llama-cpp-python ~/.cache/kalango-train/liquid-finetune/.venv/bin/python
```

| Arquivo | Tamanho | SHA-256 |
|---|---|---|
| `…-lora_m-20261126_012904-F16.gguf` | 3.466.625.760 B | `79bbaf1f826a66b0ae3a29dd00ca162eac7d13596aab462a74c9282ff6f75d6d` |
| `…-lora_m-20261126_012904-Q8_0.gguf` | 1.846.237.920 B | `15b883fe0578a9cd61f98e3a9f1be2a7a3af1578caafacac5085d734a6b79101` |
| `…-lora_m-20261126_012904-Q4_K_M.gguf` | 1.099.627.232 B | `ed47afac8c9c93f1696fc21dc0303351b702e8661fa0dda84aa10aa9d945230c` |

F16 e Q8_0 saem direto do `convert_hf_to_gguf.py`; `Q4_K_M` passa por um F32 intermediário (6,9 GB, apagado pela
ferramenta) e pelo `llama-quantize`. Parede total: 374 s (máquina com carga ~8 de outros agentes), RSS máximo 2,3 GiB,
sem GPU. O GGUF leva o modelo de chat do LFM3 (`tokenizer.chat_template`). Avisos benignos do conversor: "Failed to
load model config … Trying to load config.json instead" e "Unknown RoPE type: default".

## 7. Carga no llama.cpp

`llama-server --model <gguf> --host 127.0.0.1 --port 18087 --jinja --ctx-size 4096 -ngl 99 --parallel 1` (por
`kalango-limitado --max 8G`), depois [`testar_llama_server.py`](../testes/fumaca-1/testar_llama_server.py) manda os
exemplos separados 0, 6 e 8 (um de cada ferramenta) pelo `/v1/chat/completions` com `tools`, temperatura 0 e
`enable_thinking: false`, e confere `tool_calls`. Servidor encerrado depois de cada teste.

| GGUF | Pronto em | VRAM | Resultado | Velocidade de geração |
|---|---|---|---|---|
| Q4_K_M | 10,4 s (primeira leitura do disco) | 1.458 MiB | **3/3** `finish_reason: tool_calls`, nome certo, argumentos JSON válidos e idênticos aos esperados | 317–333 tokens/s |
| Q8_0 | 1,0 s | 2.170 MiB | **3/3**, idem | 258 tokens/s |

Exemplo (Q4_K_M): "Pode planejar um fluxo para preparar viagem? …" → `fluxos__planejar` com
`{"nome": "Preparar viagem", "passos": ["Sincronizar os arquivos", "Baixar os mapas para usar sem internet", "Ativar o
modo economia de energia"]}`.

## 8. Problemas encontrados e como foram resolvidos

1. **Formato de ferramenta do LFM3 ≠ README** (seção 3): resolvido usando o formato nativo do LFM3; vale como requisito
   para o `train-curate`.
2. **O ambiente Python do llama.cpp não converte LFM3.** O `requirements` do llama.cpp fixa `transformers==4.57.6`, e
   o tokenizador do LFM3 declara `tokenizer_class: TokenizersBackend` (Transformers 5): `ValueError: Tokenizer class
   TokenizersBackend does not exist`. Resolvido apontando `--llama-cpp-python` para o Python do ambiente do
   `liquid-finetune` (Transformers 5.21; o `gguf-py` vem da própria árvore do llama.cpp; `sentencepiece` não foi
   necessário). Esse ambiente separado (911 MB, torch CPU) foi apagado por ser inútil para LFM3. Para o `train-export`:
   **um ambiente Python só (o do liquid-finetune) serve para treino e conversão.**
3. **`group_by_length` do `DEFAULT_SFT` é descartado**: "Dropping unrecognized TrainingArguments config keys (possible
   typo): ['group_by_length']" — a chave não existe mais nos `TrainingArguments` do Transformers 5.21. Inofensivo aqui;
   o espelho dos padrões (V02) deve saber disso.
4. **`uv run` sincroniza os grupos padrão** se não receber `--no-sync`: puxaria vLLM e flash-attn. O executor deve
   sempre passar `--no-sync` (ou chamar o `.venv/bin/liquid-finetune` direto).
5. **Mensagem enganosa do Transformers**: "A new version of the following files was downloaded from
   https://huggingface.co/LiquidAI/LFM3-1.7B: lfm3_conv.py" aparece mesmo com `HF_HUB_OFFLINE=1`; é a cópia do código
   remoto do cache para `~/.cache/huggingface/modules`, não um download.
6. **Sem rede de verdade não deu**: `unshare -rn` e `bwrap --unshare-net` falham sem sudo
   (`kernel.apparmor_restrict_unprivileged_userns = 1`: "uid_map … Operação não permitida", "loopback: Failed
   RTM_NEWADDR"). O treino rodou "sem rede" só pelas variáveis (`HF_HUB_OFFLINE`, `HF_DATASETS_OFFLINE`, `UV_OFFLINE`,
   `WANDB_MODE=disabled`…). O isolamento de rede do PLANO §6.1/6.3 precisa de outro caminho (perfil AppArmor próprio
   instalado pelo pacote, ou o sandbox do `kalangod`). **Resolvido em 2026-12-18** com Landlock e seccomp, sem
   privilégio: CICLO-1.md, "Treino isolado".

## 9. O que NÃO foi verificado

- **Qualidade/generalização**: 60 exemplos, 10 de avaliação fáceis; o base já acerta a métrica pedida. Nada aqui diz
  que o modelo ajustado é melhor no uso real.
- **Modo com raciocínio**: tudo foi avaliado com `enable_thinking=False`. O `kalango-agente` chama o `chat()` com
  raciocínio ligado (padrão); os dados de treino têm `<think></think>` vazio. O efeito do ajuste nesse modo não foi
  medido.
- **O `kalango-agente` carregando o modelo novo** (promoção, ponto de restauração, "modelo de fábrica"): não feito; só o
  `llama-server` isolado numa porta livre.
- **Sem rede durante o treino**: só por variáveis de ambiente (item 6 acima), sem namespace.
- **Sandbox, `pidfd`, cessão da GPU, retomada (V01)**: não exercitados.
- **Exportação do adaptador sozinho (X04)** e **QAT**: não feitos.
- **FlashAttention 2, Liger, DeepSpeed**: fora do perfil mínimo; não testados.
- **F16 no `llama-server`**: só Q4_K_M e Q8_0 foram carregados.
- **VRAM**: pico amostrado a cada 1 s pelo `nvidia-smi`; picos mais curtos que isso podem ter escapado.

## 10. Disco

| O quê | Onde | Tamanho | Destino |
|---|---|---|---|
| Ambiente do `liquid-finetune` (+ clone) | `~/.cache/kalango-train/liquid-finetune` | 5,7 GB (`.venv` 5,6 GB) | **mantido** (6,5 min para refazer; serve às próximas fumaças) |
| Clone raso + `llama-quantize` do llama.cpp | `~/.cache/kalango-train/llama.cpp` | 0,5 GB | **mantido** (necessário para K-quants) |
| GGUF final `Q4_K_M` | `~/.cache/kalango-train/fumaca-1/gguf/` | 1,1 GB | **mantido** |
| Adaptador LoRA final (época 3, com estado do otimizador) | `~/.cache/kalango-train/fumaca-1/saidas/…-lora_a-e3s45-…` | 112 MB | **mantido** (permite X04/V04 sem treinar de novo) |
| Cache do uv | `~/.cache/kalango-train/uv-cache` | 0,9 GB | apagado |
| Ambiente Python do llama.cpp | `~/.cache/kalango-train/llama.cpp/.venv` | 0,9 GB | apagado (não converte LFM3) |
| Modelo fundido HF, adaptadores das épocas 1–2, GGUF F16 e Q8_0 | `~/.cache/kalango-train/fumaca-1/` | 3,3 + 0,2 + 3,5 + 1,8 GB | apagados (SHA-256 acima) |

Pico de uso durante a fumaça: ~17 GB (mais o F32 intermediário de 6,9 GB por alguns minutos). Fica: **7,3 GB** em
`~/.cache/kalango-train`. Nada em `/mnt/servidores`; nada instalado no sistema; nenhum sudo.
