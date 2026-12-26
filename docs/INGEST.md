# Contrato de ingestão (`kalango.schema_version = 1`)

Este documento é o contrato entre **quem emite** spans (o gancho do `kalango-agente`, o `kalangod`, apps) e o
`kalango-traind` (crate `train-ingest`). Quem emite segue este texto; o receptor aceita no mínimo isto e recusa o
que o contrato proíbe. Estado: escrito antes do código da P1; o que o código não cumprir é bug de um dos lados.
Convenções GenAI do OpenTelemetry ainda estão em evolução: **não verificado contra a versão vigente do OTel**; os
nomes abaixo são os que o receptor aceita hoje.

## 1. Transporte

- Socket Unix de fluxo: `$XDG_RUNTIME_DIR/kalango/traind.sock`. O diretório `kalango/` é `0700`, o socket é `0600`.
  Se `XDG_RUNTIME_DIR` não existir o receptor **não** sobe (nunca cai para `/tmp`).
  `KALANGO_TRAIND_SOCKET=<caminho>` substitui o caminho (testes e instalações especiais; vale para o emissor e
  para o `kalango-train daemon`). A pasta do socket precisa ser nossa e `0700` (a pasta `kalango/` é apertada
  para `0700` se já existir mais aberta; qualquer outra pasta aberta é recusada, nunca alterada).
- O receptor confere `SO_PEERCRED`: só aceita conexões com o **mesmo uid** do `traind`. Outros uids são fechados
  sem resposta.
- Protocolo: HTTP/1.1 (com `Content-Length`; `Transfer-Encoding: chunked` **não** é aceito). Conexões podem ser
  reutilizadas (keep-alive).
- Não há porta TCP. Nenhuma escuta em interface de rede.

### Handshake (OPCIONAL: o receptor oferece; o emissor não precisa usar)

O emissor do `kalango-agente` **não** o implementa e funciona sem ele: basta enviar e tratar falha como descarte.

```
GET /v1/hello HTTP/1.1
```
Resposta `200` `application/json`:
```json
{"service":"kalango-traind","schema_version":1,"paused":false,"max_body_bytes":4194304}
```
Se `schema_version` do receptor for **menor** que o seu, emita no formato dele ou desligue o gancho; nunca adivinhe.
`paused: true` significa que a pessoa pausou a coleta: o gancho pode parar de montar spans (economiza CPU), mas
continuar enviando é inofensivo (o receptor descarta e conta).

### Envio

```
POST /v1/traces HTTP/1.1
Content-Type: application/x-protobuf      (ou application/json)
Content-Length: <n>
```
Corpo: `ExportTraceServiceRequest` do OTLP (protobuf, ou a forma JSON do OTLP/HTTP: ids em **hex**, `intValue` como
string ou número, `timeUnixNano` como string). Resposta `200` com `ExportTraceServiceResponse` vazio
(`{"partialSuccess":{}}` em JSON). O `200` também é devolvido quando o lote foi descartado por pausa ou fila cheia:
**o emissor nunca deve repetir o envio por causa disso**.

| Status | Significado | O que o emissor faz |
|---|---|---|
| 200 | aceito (ou descartado por pausa/fila cheia) | segue |
| 400 | corpo malformado | descarta o lote, não repete |
| 413 | corpo > 4 MiB | descarta; divida lotes (ver limites) |
| 415 | `Content-Type` não suportado | bug do emissor |
| 503 | limite de conexões | descarta o lote (não repete em laço) |

Qualquer erro de conexão (socket ausente, recusado, tempo esgotado) = **descarta o lote e segue**. O emissor
**nunca bloqueia** o agente: fila limitada própria (alvo 256 lotes), se encher descarta o mais antigo e conta;
conexão e envio numa thread separada; tempo limite de conexão e de escrita ≤ 200 ms; nova tentativa de conexão no
máximo a cada 5 s enquanto o `traind` estiver fora.

## 2. Limites

| Item | Limite | Ao exceder |
|---|---|---|
| Corpo de uma requisição | 4 MiB (4 194 304 B) | `413`, conexão fechada |
| Cabeçalhos | 16 KiB | fechada |
| Conexões simultâneas | 16 | `503` e fechada |
| Spans por requisição | 2 000 | o excedente é descartado e contado; um span com a marca de segredo (§2) **nunca** é descartado por este limite |
| Atributos por span | 128, fora os de proteção (`kalango.secret_in_context`, `kalango.content.omitted`, `kalango.tool.result_secret`, `kalango.privacy.mode`, `kalango.provenance`, `kalango.taint`), lidos antes de o limite valer; valor de string > 64 KiB é **truncado** com sufixo `…[truncated]` e `kalango.truncated=true` | truncado |
| Eventos por span | 64 (o emissor do agente manda no máximo **60** de conteúdo) | excedente descartado |
| Conteúdo por span (soma de entradas e saídas) | 256 KiB | o excedente é cortado e contado em `truncated` |
| Fila interna do receptor | 8 192 spans, descarta o **mais antigo** | contador `dropped` (visível em `kalango-train stats`) |
| Fila do emissor (agente) | 2 048 spans, descarta o mais antigo e conta | mostrado na interface |
| Rastros em andamento ao mesmo tempo | 10 000 | na varredura, os excedentes viram interrompidos: primeiro os que não têm o processo da raiz conhecido, depois os parados há mais tempo. O conteúdo deles espera como o de qualquer outro interrompido |
| Versões de um prompt registradas pelo agente | 100 por nome, 2 000 no total | no limite de um nome saem as mais antigas; no total, o texto novo não entra. Os rascunhos da pessoa não contam nem saem |
| Nova tentativa de conexão do emissor | espera 5 s, depois 10 s, depois 20 s (e fica em 20 s) | sem laço apertado |

**Strings grandes**: o emissor do agente troca qualquer string > 64 KiB por
`[omitted: N bytes, sha256 <hex>]` e põe `kalango.truncated=true` no span (mais estrito que cortar). O receptor
guarda a string **como veio** (não é segredo: o `sha256` não é redigido) e preserva a marca em
`metadata.producer_truncated`. Quem não tiver essa lógica ainda pode mandar a string cortada em 64 KiB; o receptor
também corta (`…[truncated]`) o que passar disso.

**Ordem dos spans**: o emissor manda cada filho **ao terminar** e o span raiz **por último**, possivelmente em
POSTs separados. O receptor monta a árvore em qualquer ordem: a primeira observação de um `trace_id` cria o rastro
(marcado **incompleto** até a raiz chegar e **em andamento** até tudo terminar), pais e filhos se ligam por `parent_span_id` na leitura, e as
agregações, o taint e o índice de texto são recalculados a cada lote. Não há memória do receptor: o que chegou já está
gravado; um rastro cuja raiz nunca chega fica como incompleto (`kalango-train traces ls --incomplete`) e sai pela
retenção como qualquer outro.

**Span em andamento (opcional): contrato do começo e do fim.** Para a janela mostrar o que o agente faz agora, o
emissor manda o mesmo span **duas vezes**. Quem manda só os terminados continua certo: o rastro fica em andamento do
primeiro filho até a raiz.

| | Começo | Fim |
|---|---|---|
| Quando | assim que o turno, a chamada de modelo ou a ferramenta começa | quando termina, com erro ou não; a raiz por último |
| `traceId`, `spanId`, `parentSpanId` | definitivos | os mesmos |
| `name`, `kind`, `startTimeUnixNano` | os definitivos | os mesmos |
| `endTimeUnixNano` | ausente ou `0` | a hora do fim (nunca `0`) |
| `startTimeUnixNano` | nunca `0` | nunca `0`: um span **sem começo ou sem fim** (ausente ou `0`) é tratado como em andamento e perde o conteúdo |
| Atributos | só os da lista abaixo | **todos** (§3), também os que já foram no começo: o fim substitui, não completa |
| Eventos, `status` | **nenhum** | os de §3, com o conteúdo no modo `content` |

Atributos que o começo pode levar, com os tipos de §3:

- qualquer span: `kalango.privacy.mode`, `kalango.session.id`, `kalango.agent.id`, `kalango.taint`;
- raiz: `kalango.flow.id`, `kalango.turn.index`, `kalango.release`;
- chamada de modelo: `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `kalango.prompt.name`,
  `kalango.prompt.version`;
- ferramenta: `gen_ai.operation.name`, `gen_ai.tool.name`, `gen_ai.tool.call.id`.

**O emissor nunca põe conteúdo no começo**: nem mensagens, argumentos, título (`langfuse.trace.name`), etiquetas, nem o
texto do prompt. O receptor não confia nisso: de um span em andamento ele guarda o mesmo que nos modos sem conteúdo (§4b:
números, marcas, identificadores e palavras de listas fechadas) e **descarta** o resto. Até o nome é refeito: a operação,
se for uma das conhecidas, e o modelo ou a ferramenta do próprio span. A janela mostra "Conteúdo ao terminar." Um começo
que chega depois do fim é ignorado.

**Segredo no contexto: vale para o turno inteiro.** Quando um segredo entrou no contexto do modelo, o emissor manda
`kalango.secret_in_context = true` (bool) no fim de **cada** span afetado e **sempre no fim da raiz**, sem conteúdo.
`kalango.content.omitted = "secret_in_context"` vale o mesmo.

A marca é procurada em **todos** os atributos do span, dos seus eventos e do recurso (neste caso vale para todos os spans
dele), antes de qualquer limite. Na dúvida é segredo: só `false`, `0` e os textos `"false"` e `"0"` (em qualquer caixa)
dizem que não; `true`, `1`, `"True"`, um texto qualquer, um valor vazio ou de outro tipo dizem que sim. Em
`kalango.content.omitted`, um texto diferente de `secret_in_context` não é marca, e um valor que não é texto é.
`kalango.tool.result_secret` é lido do mesmo jeito. Basta um span do rastro com a marca, e o receptor:

1. tira o conteúdo de todos os spans já guardados do rastro, inclusive os filhos que terminaram antes, o título, as
   etiquetas, os comentários das pontuações, o índice de busca, os textos de prompt que nenhum outro turno mandou igual e
   os itens de conjunto feitos dele (lista completa em §4c);
2. guarda sem conteúdo tudo o que ainda chegar dele, mesmo que um span reenviado não traga mais a marca.

Não importa a ordem, nem se vem em um lote ou em vários. Cada span fica com `metadata.content_omitted = "secret"`. Os
bytes saem do arquivo e do WAL; se um leitor estiver no meio de uma leitura, o WAL só é limpo na próxima vez. Entre o fim
de um filho e o fim da raiz, o conteúdo do filho está guardado: o emissor que já sabe do segredo não o manda.
(`kalango.tool.result_secret` continua a valer só para o próprio span.)

**Texto do prompt registrado**, num span de chamada de modelo:

- atributos `kalango.prompt.name` (string) e `kalango.prompt.version` (int, ≥ 0), no começo e no fim;
- evento `kalango.prompt.body` com o atributo `body` (string): o modelo fixo do prompt, sem os dados do turno. **Só no
  fim**, só no modo `content`, e nunca num turno com segredo no contexto;
- mande-o uma vez por turno, na primeira chamada que usa a versão. O texto só fica enquanto houver um rastro com conteúdo
  que **mandou esse mesmo texto** (usar a versão não basta), então uma única vez na vida do processo não serve. Se o texto
  mudar sem mudar a versão, o primeiro vale;
- o receptor limpa os dados pessoais no texto inteiro. Acima de 64 KiB, como veio ou depois da limpeza, o texto é
  **recusado inteiro**, nunca cortado.

**Rastro interrompido**: o receptor guarda, só enquanto o rastro está em andamento, o PID do par do socket que mandou a
**raiz** (o começo ou o fim dela) e a hora em que esse processo começou. Ele vira **interrompido** quando:

- o processo que mandou a raiz morreu. A morte de **outro** processo que mandou spans do mesmo rastro não diz nada do
  turno. Por isso mande o começo da raiz: sem ele, o receptor não sabe de quem é o turno;
- ou ficou em silêncio: 1 h sem um processo vivo conhecido, 12 h com ele vivo (um turno pode esperar a aprovação da
  pessoa), 5 min com a raiz já terminada (fecha os filhos que não terminaram);
- ou passou do limite de rastros em andamento (tabela acima).

O silêncio é contado em **tempo de receptor ligado** (relógio monotônico, somado em `receiver_clock`), nunca pela hora do
computador: acertar o relógio, suspender a máquina ou desligar o receptor não interrompe ninguém. A varredura é a cada
10 s e só começa **60 s depois de o receptor subir**; o que ela acha só é fechado numa passagem seguinte, depois de a fila
ter esvaziado o que já tinha recebido, e se nada mais daquele rastro chegou nesse meio-tempo. Um processo que manda a raiz
e sai logo depois não perde nada. A leitura faz a mesma conferência do processo, então a janela está certa com o receptor
desligado.

Se a raiz nunca terminou, ninguém confirmou que o turno estava livre de segredos. Ao virar interrompido:

1. o conteúdo de todos os spans fica **escondido na hora**, também o dos filhos terminados: os textos saem das tabelas que
   todo mundo lê e vão para `held_spans`, `held_scores` e `held_prompts`, que só o próprio armazém abre. Nenhuma leitura,
   busca, exportação (com ou sem conteúdo) nem a curadoria os devolve (`metadata.content_omitted = "interrupted"`). Os bytes
   continuam no arquivo: quem abre o banco com outro programa e lê essas três tabelas os encontra;
2. por **24 h de receptor ligado** os bytes ainda estão no arquivo. Se o fim de verdade da raiz chegar nesse prazo, sem marca
   de segredo, o rastro volta a ser inteiro, com todo o conteúdo. Se nessa hora ainda houver um filho aberto, o conteúdo
   volta quando ele fechar (ou quando a varredura o fechar, até 5 min depois). Cada span novo do rastro recomeça o prazo. A
   hora em que o turno foi escondido é gravada junto com ele: uma queda de energia não soma dias ao prazo, no máximo o
   minuto que o relógio ainda não tinha gravado;
3. passado o prazo, o conteúdo é **apagado**. Um fim que chegue depois disso ainda vale, e só o que ele traz é guardado.

Uma marca de segredo apaga na hora, mesmo no meio do prazo. Com a raiz terminada, um filho cortado não tira o conteúdo dos
outros.

**Uma raiz por rastro, e todo span pende dela.** A raiz do turno é a primeira que chegou. Outra raiz no mesmo `trace_id` é quebra
do contrato: ela e o que pende dela ficam só com a estrutura (tipo, tempos, ids, tokens), sem conteúdo, **para sempre**, e não
mudam nada do turno (nem o estado, nem o título, as etiquetas, a entrada ou a saída). Um span cujo pai ainda não chegou é normal
enquanto o turno está aberto: a estrutura dele aparece, e o texto **espera sem ser lido** (nem no rastro, nem na busca, na
exportação, na curadoria ou nos textos de prompt; `content_omitted` = `waiting_parent`) até os pais o ligarem à raiz. A decisão sai quando a raiz terminou e se passaram 5 minutos sem chegar mais
nada do rastro: o que ainda não chega à raiz pelos pais fica também só com a estrutura, e o pai que vier depois não traz o
conteúdo de volta. Um filho interrompido não mantém o turno aberto. Um span que já foi reconhecido como do turno continua
sendo, mesmo reenviado com outro pai. O rastro conta esses spans e diz por que cada um não tem conteúdo (`content_omitted` = `outside_turn`). As
pontuações dadas a eles perdem as palavras, e os textos de prompt que só eles mandaram saem. Se a raiz não termina, o turno
inteiro é um turno cortado (§4c). Um segredo em qualquer span tira o conteúdo do rastro inteiro.

Esta regra vale **só para o que o receptor recebe de um emissor vivo**. Um arquivo importado é completo (§10), e um turno que
já tinha terminado quando a regra passou a valer fica como estava: neles nada espera e nada está fora do turno.

**Um item ruim não derruba o lote.** O span ou a pontuação que o banco recusa fica de fora sozinho e é contado
(`rejected_items`); os outros entram. O que o item recusado diz do turno (um segredo, o taint, que a raiz é ele) vale mesmo
assim. Um lote que não pôde ser gravado por culpa da base (disco cheio, base ocupada) se perde inteiro, menos as marcas de
segredo dele: o receptor as guarda na memória e as aplica assim que conseguir gravar. Se ele morrer antes disso, a marca se perde.

**Números fora do possível não são guardados**, nem do receptor nem de um arquivo: tokens fora de 0 a 10⁹ por chamada e custo
que não é número, é negativo ou passa de 10⁹ contam como não ditos (0); horas antes de 1970 ou depois de 2100 viram a outra
ponta do span, ou agora; o fim nunca vem antes do começo na conta da duração; uma versão de prompt impossível conta como não
dita; uma pontuação que não é número, passa de 10¹² em módulo ou tem hora impossível é recusada sozinha. As somas não param por causa de uma
linha absurda que já estivesse na base.

Lotes recomendados: ≤ 100 spans ou ≤ 512 KiB, o que vier primeiro; envie ao fechar o turno raiz, ou a cada 1 s.

## 3. Estrutura dos spans

Recurso (`resource.attributes`): `service.name` = `kalango-agente` | `kalangod` | nome do app;
`service.version`; `kalango.schema_version = 1` (**obrigatório**; sem ele o lote é aceito mas marcado
`schema=unknown`, e valores desconhecidos de `kalango.*` são ignorados).

Ids: `trace_id` 16 bytes, `span_id` 8 bytes, aleatórios, nunca todos zero. Um turno = um `trace_id`.

### 3.1 Span raiz: um por turno de conversa

`name = "kalango.turn"`, `kind = INTERNAL`, sem `parent_span_id`. Atributos:

| Atributo | Tipo | Obrigatório | Significado |
|---|---|---|---|
| `kalango.session.id` | string | sim | id da conversa (estável entre turnos; o curador divide por ele). É um id: o que não tiver a forma `[A-Za-z0-9_.:-]` até 64 vira `id-<resumo>`, em qualquer modo (§4b) |
| `kalango.agent.id` | string | sim | id do agente / fluxo executando (`agente`, nome do fluxo…). Um nome com espaços só aparece como veio no modo `content`, depois do fim da raiz; nos outros casos vira `id-<resumo>` |
| `kalango.flow.id` | string | não | id da execução de um Fluxo, quando houver |
| `kalango.turn.index` | int | não | 0, 1, 2… dentro da sessão |
| `kalango.taint` | string[] | se houver | ver 3.4 (resumo do turno inteiro) |
| `kalango.level` | string | não | `default` \| `warning` \| `error` do turno |
| `kalango.privacy.mode` | string | sim | `none` \| `metadata` \| `content` (ver 4) |
| `kalango.user.signal` | string | não | `approve` \| `deny` \| `undo` \| `thumbs_up` \| `thumbs_down` \| `edited` (vira `score` com `source=SIGNAL`) |
| `kalango.release` | string | não | versão do sistema/agente |
| `kalango.tags` | string[] | não | etiquetas livres curtas |
| `langfuse.trace.name` | string | não | título do turno para pessoas (`enviar_email · relatório de gastos`), no lugar do nome do span raiz; pode levar palavras do pedido, então só vale no modo `content` (nos outros é ignorado) |

Eventos do raiz (só se `privacy.mode = content`): `gen_ai.user.message` com `content` (o que a pessoa pediu) e
`gen_ai.choice`/`gen_ai.assistant.message` com a resposta final.
`status`: `OK`, ou `ERROR` com `message` curta (sem conteúdo do usuário).

### 3.2 Chamada de modelo: um span filho por chamada

`name = "chat <modelo>"`, `kind = CLIENT`, pai = o raiz (ou o span do agente). Atributos:

| Atributo | Tipo | Obrigatório |
|---|---|---|
| `gen_ai.operation.name` = `chat` | string | sim |
| `gen_ai.provider.name` (ou o antigo `gen_ai.system`) | string, ex. `llama.cpp` | sim |
| `gen_ai.request.model` | string, ex. `lfm3-1.7b-q8_0` | sim |
| `gen_ai.response.model` | string | não |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | int | sim (0 se desconhecido) |
| `gen_ai.response.finish_reasons` | string[] (`stop`, `length`, `tool_calls`…) | sim |
| `gen_ai.request.temperature`, `.top_p`, `.max_tokens` | double/int | não |
| `kalango.model.sha256` | string (hex) | se conhecido |
| `kalango.prompt.name`, `kalango.prompt.version` | string, int | se vier de um prompt registrado |
| `kalango.cost.usd` | double | não (local = omita) |
| `kalango.taint` | string[] | ver 3.4 |

Conteúdo (**apenas** com `kalango.privacy.mode = content`), como **eventos** do span, nunca como atributos:

- `kalango.prompt.body`: atributo `body`, o texto do prompt registrado (o modelo fixo, sem os dados do turno) de uma
  chamada com `kalango.prompt.name` e `.version`. Só num span terminado; regras em §2.
- `gen_ai.system.message` / `gen_ai.user.message` / `gen_ai.assistant.message` / `gen_ai.tool.message`: atributo `content`
  (string; JSON serializado quando estruturado) e, quando útil, `role`. Um evento por mensagem, na ordem.
- `gen_ai.choice`: atributos `index`, `finish_reason`, `message` (JSON da resposta, inclusive `tool_calls`).
- O receptor também aceita a forma nova (`gen_ai.input.messages` / `gen_ai.output.messages` como atributos JSON);
  o gancho do agente usa **eventos**.
- Cada evento carrega `kalango.provenance` (ver 3.4) por mensagem.
- **Entrada x saída numa chamada de modelo**: todas as mensagens enviadas ao modelo, **inclusive as
  `gen_ai.assistant.message` do histórico**, são a **entrada**, na ordem em que foram enviadas. A **única** saída da
  chamada é o `gen_ai.choice` (ou, na forma por atributo, `gen_ai.output.messages`). Só no **raiz** (3.1) o
  `gen_ai.assistant.message` é a resposta final do turno (saída do rastro). O receptor guarda assim.

### 3.3 Chamada de ferramenta: um span filho por chamada

`name = "execute_tool <nome>"`, `kind = INTERNAL`, pai = o raiz (ou o span da chamada de modelo que a pediu).

| Atributo | Tipo | Obrigatório |
|---|---|---|
| `gen_ai.operation.name` = `execute_tool` | string | sim |
| `gen_ai.tool.name` e `kalango.tool.name` (iguais) | string | sim |
| `gen_ai.tool.call.id` (ou `kalango.tool.call.id`) | string: o **alias** `call_` + 16 hex minúsculos, ou um id curto (até 20 caracteres de `[A-Za-z0-9_.:-]`). Ids crus longos (parecem credenciais) não passam: são descartados e contados. O receptor o guarda na observação da ferramenta (`tool_call_id`) | se existir |
| `kalango.tool.level` | string: o nível **cru do agente** (`observar` \| `usuario` \| `sistema` \| `total`). O receptor o guarda **como veio** (também aceita `read` \| `write` \| `system` \| `dangerous`) e não o traduz | sim |
| `kalango.tool.read_only` | bool: a chamada só lê? **É daqui que se deriva `read`/`write`** (`acesso` no explorador), nunca do nível (`usuario` é o alcance das coisas da pessoa, não escrita) | sim |
| `kalango.approval` | `none` (não exigia) \| `asked` (pediu e ainda sem resposta/expirou) \| `approved` \| `denied` | sim |
| `kalango.approval.latency_ms` | int | se `asked`/`approved`/`denied` |
| `kalango.approval.auto` | bool: `true` quando a aprovação foi automática (política), enviada como `approved` | se automática; guardado em `metadata.approval_auto` |
| `kalango.undo` | bool (a pessoa desfez depois) | se ocorrer; pode vir num span `EVENT` posterior com o mesmo `tool.call.id` |
| `kalango.tool.result_secret` | bool (resultado marcado `secret`) | sim se `true` |
| `kalango.taint` | string[] | ver 3.4: o que **esta** ferramenta introduz no contexto |
| `kalango.provenance` | `tool_local` \| `external:mail` \| `external:web` \| `external:file` \| `external:tool` \| `external:paste` (o genérico `external` vira `external:unknown`) | sim |

Eventos (só com `privacy.mode = content`): `kalango.tool.args` (atributo `body`, JSON, **segredos já
redigidos na origem**) e `kalango.tool.result` (atributo `body`; **ausente** se `result_secret=true`, no lugar vai
`kalango.tool.result_omitted="secret"`). Corpo > 64 KiB: o emissor corta em 64 KiB e põe `kalango.truncated=true`.
`status = ERROR` quando a ferramenta falhou (vira sinal de qualidade).

**Resultado da ferramenta na entrada da chamada de modelo**: o evento `gen_ai.tool.message` leva o atributo
`kalango.tool.call.id` com o **mesmo alias** do span da ferramenta. O receptor o trata como rótulo (não é conteúdo):
guarda a lista deduplicada e em ordem em `metadata.tool_result_ids` da chamada de modelo **mesmo no modo só metadados**
(no modo `content` a mensagem guardada também leva `tool_call_id`; no modo `none` o rótulo é descartado e contado).
**Forma do emissor (a que vale)**: na chamada de modelo, o atributo de span `kalango.tool.call.ids` (lista de até 64
aliases, cada um validado; o excedente e os inválidos são descartados e contados) leva os ids dos resultados de ferramenta
da entrada, **em todos os modos** (o modo só metadados não manda eventos). Vai para `metadata.tool_result_ids`, junto com
os rótulos de evento acima (sem repetição). Um evento só de rótulos não conta como conteúdo removido (`content_stripped`).
Na leitura, cada id é pareado com o span de ferramenta do **mesmo rastro** que tem o mesmo `tool_call_id`
(`TraceDetail.tool_links`; `kalango-train traces show` mostra "recebeu o resultado de …" na chamada de modelo e
"resultado usado por …" na ferramenta). A ordem de chegada não importa; um id sem span correspondente não liga.

### 3.4 Procedência e taint

`kalango.provenance` por mensagem/ferramenta: `user` | `agent` | `tool_local` | `external:mail` | `external:web` |
`external:file` | `external:tool` | `external:paste` | `external:unknown` | `unknown`. Um `external` **sem tipo** (o emissor disse só
`external`) vira `external:unknown` no receptor (nunca `external:tool`): continua excluído da curadoria por padrão; se o
span também traz `kalango.taint` com tipos específicos, esses mandam e o genérico não soma um tipo espúrio. O emissor
deve mandar o tipo específico. **`external:paste`** é o texto que a pessoa **colou** no pedido vindo de outro lugar (página,
e-mail, documento): o emissor o manda na procedência do span **raiz** ou da mensagem de usuário (`gen_ai.user.message`,
atributo `kalango.provenance`). Ele introduz taint como os demais tipos externos: entra no `intro_taint` da raiz (e portanto
em toda chamada do turno, mesmo no modo só metadados, porque a etiqueta não é conteúdo) e deixa o rastro fora da curadoria
por padrão (exige a decisão explícita da pessoa, como qualquer item com taint). `kalango.taint` também aceita `external:paste`. A etiqueta `external:*` é **atribuída pelo emissor** (ele sabe qual
conector rodou).

O **span raiz** de um turno é o pedido da pessoa e **sempre** leva `kalango.provenance`, em qualquer modo: `user` (o
pedido foi digitado) ou `external:paste` (tem trecho colado). Um span sem o atributo recebe o padrão do receptor:
`unknown` numa ferramenta, `agent` nos demais (por isso um emissor antigo que não manda o atributo na raiz aparece como
`agent`). Nas mensagens de entrada das chamadas de modelo (`gen_ai.user.message`, modo conteúdo), o emissor diz de onde
veio **cada** mensagem: `user` (o que a pessoa digitou), `agent` (nota do próprio motor, como "confira a resposta") e
`external:paste` (um pedido com trecho colado, **no turno em que foi colado e em todos os seguintes** da conversa,
inclusive depois de retomada).

#### 3.4c Procedência do rastro

O rastro tem **uma** procedência (`traces.provenance`, o rótulo de `traces ls`/`show`): a **pior** entre as das suas
observações, por esta ordem total, da menos para a mais grave: `user` < `agent` < `tool_local` < `unknown` <
`external:paste` < `external:file` < `external:tool` < `external:mail` < `external:web` < `external:unknown`. Entre tipos
externos, vale o mais distante do controle da pessoa (o colado ela viu e escolheu; um arquivo, uma página ou um e-mail
o agente leu sem ela ver). Como é uma ordem total, o resultado **não depende da ordem de chegada** nem dos lotes. O
rótulo é só um resumo: **todos** os tipos ficam no `taint` do rastro (ex.: um pedido colado que leu um arquivo tem
procedência `external:file` e taint `external:file,external:paste`), e é o taint que a curadoria usa.

`kalango.taint` (lista de strings, valores `external:mail|external:web|external:file|external:tool`) vai em **todo**
span cujo contexto (entrada) contém qualquer bloco externo: se uma mensagem externa entrou no contexto do turno,
**todas as chamadas de modelo posteriores no turno e o raiz** levam o taint (o emissor propaga). O receptor calcula o
taint **por observação, em ordem de tempo**: cada uma leva o próprio (`kalango.taint`, procedência externa, procedência
das mensagens de entrada), o dos ancestrais que não são o raiz e, se for chamada de modelo, o de tudo que começou
antes dela, além do que o **raiz introduz** (veja abaixo). O **raiz** guarda dois conjuntos: o **resumo** (a união
declarada do turno inteiro, em `kalango.taint`), que **não** desce para os filhos, e o que ele **mesmo introduz**
(`intro_taint`: a procedência do próprio span raiz e a procedência das mensagens de entrada dele, por exemplo um
pedido colado de uma página web ou de um e-mail; vale mesmo no modo só metadados, porque a etiqueta não é conteúdo),
que desce para **todo filho que começa nele ou depois**. Uma chamada que ocorreu antes de o conteúdo externo chegar
(por uma ferramenta, mais tarde) continua limpa. Sem a lista = sem conteúdo externo. Na dúvida, **marque**
com o tipo mais próximo (`external:unknown` se não souber); nunca omita.

### 3.4b Atributos extras do agente (guardados, sem semântica própria no receptor)

Aceitos em qualquer span e guardados em `metadata.attrs` da observação (e, no raiz, também em
`metadata.attrs` do rastro): `kalango.gate` (na chamada forçada), `kalango.gates` (raiz), `kalango.flow.draft`,
`kalango.redactions`, `kalango.model_calls`, `kalango.tool_calls`, `kalango.input.omitted_messages` (prompt longo:
o agente mantém a mensagem de sistema + as mais recentes e diz quantas omitiu), `kalango.block.rule`,
`kalango.secret_in_context` (tira o conteúdo do turno inteiro, ver §2). Um span com `kalango.event.name` (por exemplo `blocked`) é uma observação do
tipo `EVENT`, mesmo com duração. Qualquer outro `kalango.*` desconhecido também é preservado.

### 3.5 Outros

- Falha de modelo: span `chat` com `status=ERROR`, `error.type` (use um valor da lista de §4b: fora do modo `content`
  qualquer outro vira `_OTHER`).
- Eventos soltos (`EVENT`): span de duração 0 com `kalango.event.name`.
- Atributos que o receptor não conhece são **descartados e contados** (`dropped_attrs`, ver `kalango-train stats`),
  nunca guardados como texto livre (ver 4b).

## 4. Modo de privacidade

`kalango.privacy.mode` no raiz e no recurso:

- `none`: só estrutura (ids, nomes, tempos, tokens, aprovação). Nenhum evento de conteúdo. **O agente nunca
  emite `none`**: com a gravação desligada ele não envia nada. O receptor aceita `none` mesmo assim.
- `metadata`: estrutura + nomes de ferramenta + níveis + comprimentos (`kalango.content.length`), sem texto.
- `content`: estrutura + eventos de conteúdo (3.2, 3.3). **É o padrão do gancho** (decisão do mantenedor: tudo é
  local, no próprio computador; a pessoa muda para `metadata` ou desliga a gravação em Ajustes).
  **Dados pessoais no modo `content`**: o emissor redige só **segredos** (§5); e-mails, telefones, CPFs e nomes que a
  pessoa digitou ou colou, ou que o agente leu, ficam no armazém **como vieram**. A limpeza de dados pessoais (`scrub`)
  é da curadoria (PLANO §7), antes da fila de aprovação; o original fica no armazém local, com retenção. Isso é dito
  onde o modo é escolhido (Configurações do KalangoOS › Privacidade › "O que é gravado": a linha e a dica de "Tudo"),
  no cartão "Conteúdo dos rastros" dos Ajustes do Kalango Train e em `kalango-train traces show` de um rastro com
  conteúdo.

O receptor **remove** eventos de conteúdo recebidos em spans com modo `none`/`metadata` (defesa em profundidade) e
conta em `stats.content_stripped`.

### 4b. O que o receptor guarda (lista de permissão)

- **Campos tipados** (lidos pelo nome, valores curtos: strings de metadado ficam em no máximo **256 bytes**,
  redigidas de segredos e cortadas com `…`): nome do span, modelo, ferramenta, nível, aprovação, ids de sessão/agente/
  fluxo, etiquetas (até 32), versão, tokens, tempos, procedência, taint.
- **Metadados extras** (`metadata.attrs`), só estas chaves e só escalares (ou lista de strings curtas):
  `kalango.gate`, `kalango.gates`, `kalango.flow.draft`, `kalango.redactions`, `kalango.model_calls`,
  `kalango.tool_calls`, `kalango.input.omitted_messages`, `kalango.block.rule`, `kalango.event.name`,
  `kalango.secret_in_context`, `kalango.tool.args_omitted` (no span **ou no evento** `kalango.tool.args`; o receptor o
  lê mesmo sem conteúdo, fora do modo `none`), `kalango.content.length`, `kalango.output.length`,
  `kalango.input.length` (inteiros não negativos), `kalango.{content,output,input}.length_bucket` (só estes quatro valores,
  os que o emissor manda: `<64`, `<1KiB`, `<64KiB`, `>=64KiB`; qualquer outro é descartado e contado em `dropped_attrs`),
  `kalango.approval.latency_ms`, `kalango.content.omitted` (só `final_pass` ou `secret_in_context`, os valores do emissor:
  a passada final tirou o conteúdo do span, ou o modelo viu um segredo no contexto e só metadados saem),
  `kalango.paste.ranges` (na **raiz** e no evento `gen_ai.user.message`: lista de pares `[início, fim]` de inteiros, enviada
  como texto JSON ou como lista; até 64 pares, `0 ≤ início ≤ fim` e `fim` ≤ tamanho do texto quando o evento o traz; só posições
  no pedido, nunca conteúdo; guardada em `metadata.paste_ranges` da observação e do rastro, e `traces show` diz "colado: N
  trechos"; inválida = descartada e contada; no modo `none`, descartada),
  `kalango.redactions.final` (inteiro não negativo: quantos segredos a passada final achou) e `kalango.stopped` (bool: turno
  interrompido); outro valor dessas três chaves é descartado e contado. (O id de chamada de ferramenta é campo próprio, ver 3.3.) **Qualquer outra chave** (inclusive `kalango.*` desconhecido, `http.*`, `exception.*`) é
  descartada e contada; valor não escalar numa chave permitida também.
- **Atributos de conteúdo** (`gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.system_instructions`,
  `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result`, `gen_ai.prompt*`, `gen_ai.completion*`, e qualquer chave
  terminada em `.content`, `.text`, `.arguments`, `.result`, `.body`, `.message(s)`…) e os **eventos** de conteúdo
  só são guardados no modo `content`, e só os cinco primeiros nomes têm lugar no modelo; os demais são descartados.
- **Modo `none`**: só o esqueleto (ids, nomes, tempos, modelo, tokens, ferramenta, aprovação, nível, procedência,
  taint). Sem etiquetas, sem fluxo, sem metadados extras, sem nome de prompt.
- **Onde o conteúdo não pode ficar, nenhum texto livre toma o lugar dele.** Nos modos `none` e `metadata`, num span em
  andamento e num rastro com segredo ou escondido, os textos que sobram passam por uma destas regras, ou saem:
  - listas fechadas: `error.type` (`model_error`, `tool_error`, `timeout`, `cancelled`, `interrupted`, `denied`, `blocked`,
    `not_found`, `permission_denied`, `invalid_arguments`, `rate_limited`, `connection_error`, `context_length`,
    `out_of_memory`; outro vira `_OTHER`), motivo de término (`stop`, `length`, `tool_calls`, `content_filter`, `error`;
    outro sai) e nível de ferramenta (§3.3);
  - forma de identificador, `[A-Za-z0-9_.:-]` até 64: ferramenta, prompt, modelo (só o último pedaço, se vier um caminho),
    etiquetas, versão e os textos de `metadata.attrs`, inclusive as chaves. **É uma regra de forma, não uma lista**: um
    nome de ferramenta que o emissor invente com palavras do pedido passa por ela;
  - sessão, usuário e agente que não têm essa forma viram `id-` e 16 hex de um SHA-256 com o sal da base: as mesmas palavras
    dão o mesmo id, então os turnos continuam juntos, e quem vê o id não confirma um palpite. Sessão e usuário seguem isto em
    **todos** os modos; o agente, só onde o conteúdo não pode ficar;
  - o nome do span é refeito: `kalango.turn`, `chat`, `text_completion`, `generate_content`, `embeddings`, `execute_tool`,
    `invoke_agent` ou `create_agent`, e o modelo ou a ferramenta do próprio span (`chat lfm3-1.7b`). Outro nome vira o
    fixo do tipo.
- **Texto livre do status** (`status.message`) só é guardado no modo `content`.
- **Span secreto** (`kalango.tool.result_secret=true` ou `kalango.secret_in_context=true`): **nenhum** conteúdo é
  guardado (nem argumentos, nem resultado, nem mensagens), mesmo que o emissor o tenha enviado em modo `content`;
  fica `metadata.content_omitted="secret"`. O segundo vale para o rastro inteiro (§2).
- Teto de conteúdo: 64 KiB por string e 256 KiB por span; o excedente é cortado e contado em `truncated`.

### 4c. Onde há conteúdo, e o que acontece quando o rastro perde o direito a ele

Três estados: **segredo** (algum span disse que havia um segredo no contexto; `traces.withheld` = 1), **escondido** (cortado
antes do fim da raiz, dentro do prazo de 24 h; `withheld` = 2 e uma linha em `held_traces`; os textos estão só em
`held_spans` e `held_scores`) e **apagado** (cortado, prazo
vencido; `withheld` = 2 sem a linha). Um span fora do turno (§2) não espera: perde o conteúdo, como no
segredo, mas só ele. A leitura também aplica a regra por conta própria a um rastro que acabou e
que a varredura ainda não viu.

| Lugar | Segredo | Escondido | Apagado |
|---|---|---|---|
| `observations`: entrada, saída, mensagem de status, textos livres (nome, `error.type`, motivo de término, modelo, ferramenta, metadados) | sai; o resto segue §4b | vai para `held_spans`; na tabela fica o mesmo que no segredo | igual a segredo |
| `traces`: entrada, saída, título, etiquetas, metadados livres; `trace_tags` | sai | não há: só chegam com o fim da raiz, e o rastro está escondido porque ele não chegou | sai |
| `traces`: sessão, usuário, agente; `sessions` | identificador ou resumo com sal (§4b) | igual | igual |
| `trace_fts` (índice de busca, com ou sem o conteúdo; os segmentos antigos ficam em `trace_fts_data`); `trace_tools` | linhas reescritas, e o texto antigo sai dos segmentos (`secure-delete` do FTS5) | reescritas sem os textos; voltam com o fim | linhas reescritas |
| `scores`: comentário | sai, e não entra depois | vai para `held_scores` | sai, e não entra depois |
| `scores`: id, nome e categoria | ficam os do sistema, os que a pessoa definiu e os com forma de identificador; outro vira resumo com sal | igual; o original vai para `held_scores` | igual a segredo |
| `prompts` do agente (cada linha de `prompt_sources` vale só para o texto exato que o turno mandou, por resumo com sal, e sai junto com ele) | sai, se nenhum outro turno com conteúdo mandou o mesmo texto | vai para `held_prompts` se só turnos escondidos o mandaram; em `prompts` ficam o nome e a versão | sai, se nenhum outro turno o mandou |
| `prompts` da pessoa (rascunhos) | ficam: são dela, não do turno. Se o agente tinha adotado o rascunho, sai a cópia do turno e o texto volta a ser rascunho, com outro número | ficam | ficam |
| `dataset_items` (candidatos, fila, aprovados) | apagados, **mesmo aprovados**; não entram depois. Em `withheld_items` fica só o id, o estado, a data e o motivo, e Conjuntos e Curadoria dizem quantos saíram | nunca saem de um turno cortado | nunca saem de um turno cortado |
| `dataset_items` de uma versão **selada** | o texto **sai** e fica a linha vazia: id, estado, origem, divisão e data, e em `seal_items` o resumo de como o item foi selado. É a única mudança que um item selado aceita. A nota em `withheld_items` leva o resumo com que o item foi selado, e o banco só a aceita se o turno de origem teve um segredo: um item esvaziado à mão não passa por retirado. A conferência do selo aceita exatamente isso, e exige que cada um dos outros itens seja o que foi selado; a versão aparece com "Itens retirados por conter segredo: n", conta só o que resta e deixa de valer como completa (`verify_sealed`): não serve mais de avaliação nem de treino como se estivesse inteira | não se aplica | não se aplica |
| `judge_verdicts` | não se aplica: só casos sintéticos | não se aplica | não se aplica |
| `open_traces`, `held_traces`, `receiver_clock`, `import_salt`, `counters`, `seal_items` (só ids e resumos), `chores` | não têm conteúdo | não têm | não têm |
| Páginas livres e WAL | zeradas (`secure_delete`), e o WAL é esvaziado; um leitor no meio só adia | não se aplica | zeradas |
| Janela e CLI | leem por `Store::get_trace`; o que já está na tela sai na próxima leitura | igual | igual |
| Registro do serviço | erros sem texto; um pânico diz só o arquivo e a linha | igual | igual |
| Cópia (`backup`) | feita antes: **fora do alcance** | **leva os bytes escondidos**: a cópia é o arquivo inteiro | feita antes: fora do alcance |
| Exportações, conjuntos exportados e modelos já treinados | **fora do alcance**: já saíram do armazém | não recebem nada | fora do alcance, se saíram com o turno inteiro |

**Na pasta de dados da janela.** A lista que o código usa (`kalango-train-app/src/places.rs`) tem estes lugares, e um teste
confere que todos estão aqui. "Na abertura" quer dizer toda vez que a janela abre; "Apagar tudo" faz o mesmo na hora.

| Lugar | O que guarda de um item | Quando o item é retirado |
|---|---|---|
| `train.db` | o texto (a tabela de cima) | sai na mesma transação |
| `avaliacoes/` | **nenhum texto**: o id do item, o grupo, se acertou e o nome da ferramenta chamada, mais a versão selada e o resumo dela. O texto é lido da versão selada na hora de mostrar | some da tela junto com o armazém ("retirado: o turno tinha um segredo"), e o resultado inteiro **deixa de contar** nas telas e no portão. O texto que versões antigas do app gravavam sai na abertura; um arquivo ilegível sai no "Apagar tudo" |
| `treinos/*/dados` | a cópia conferida que o treino lê | vive só enquanto a execução roda, e é apagada quando ela acaba, de qualquer jeito; o que uma janela morta deixou sai na abertura. Um item retirado no meio de um treino é avisado na tela Execução |
| `treinos/*/casa` | a pasta pessoal temporária do treinador: caches de `datasets` e do Hugging Face, temporários do sistema e do Ray | igual a `dados` |
| `treinos/*/treino.log` | **nenhum texto**: só linhas conhecidas do treinador (barra de progresso, métricas, passos, o nome de um erro e onde ele aconteceu). A mensagem de um erro só fica se for uma das conhecidas (falta de memória na GPU, por exemplo). A saída crua nunca vai para um arquivo: ela passa por um cano até o app, que grava só o que reconhece e diz quantas linhas deixou de fora | nada a fazer; o log de uma execução de versão antiga é reescrito assim na abertura |
| `treinos/*/saidas` | os pesos, que aprenderam com os itens, e a configuração, o tokenizador e os números (`trainer_state.json` sem nenhuma palavra). No fim da execução só ficam os arquivos dessa lista (`train-runner/src/kept.rs`): amostras, respostas do GRPO, cartões do modelo e o estado do otimizador são apagados | os pesos estão fora do alcance; o resto de uma execução de versão antiga sai na abertura |
| `exportacoes/` | o texto, nos arquivos que a pessoa exportou, e em `conjunto.json` o SHA-256 do identificador de cada conversa de origem | fora do alcance; mas um treino com eles é recusado, porque cada linha é comparada com a versão aprovada |
| `gguf/` | modelos exportados | fora do alcance |
| `gguf/.exportando-*` | a pasta de trabalho de uma exportação: pesos e o registro do conversor | some quando a exportação acaba; o que uma janela morta deixou, aqui ou em outra pasta que a pessoa escolheu, sai na abertura |
| `$XDG_RUNTIME_DIR/kalango-train-portao-*` | o socket e o registro do servidor de uma avaliação ou do teste de fumaça | some quando o servidor para; o de um programa morto sai na abertura e antes da próxima avaliação |
| `/tmp/kalango-train-gerador-*` | o trabalho e os arquivos para um cluster, enquanto são gerados | some quando a geração acaba; o de um programa morto sai na abertura e antes da próxima |
| `fila.json` | caminhos e opções do treino, sem texto | nada a fazer |
| `treinos-janela.json` | o mesmo, e como o treino terminou | nada a fazer |
| `treinos-fora.json` | as pastas de `treinar --pasta` em uso, sem texto | o que um `treinar` morto deixou nelas (`dados`, `casa`, log, saídas) sai na abertura da janela e no próximo `treinar` |
| `pastas-exportando.json` | as pastas em que uma exportação está gravando, sem texto | nada a fazer |

Do que um item disse, uma execução guarda só o SHA-256 dos arquivos, em `consentimento.json`, e o dos identificadores das
conversas, em `estado.json` e no registro de modelos. É por este que um item de treino retirado depois ainda conta quando se
confere se a avaliação congelada ficou fora do treino; um conjunto que perdeu itens e foi exportado sem essa anotação não passa
nessa conferência.

Uma avaliação congelada que perdeu um item não abre mais para avaliar nem para promover, na janela e na CLI: a saída é
selar uma nova versão. Treinos feitos antes desta regra deixaram cópias também em `~/.cache/huggingface/datasets`, fora da
pasta de dados: o app não mexe ali.

Entre a morte do processo e a varredura (até uns 80 s depois de o receptor subir; com ele desligado, até voltar) os textos
ainda estão nas tabelas de sempre. A leitura, a busca, os filtros (ferramenta, modelo, agente, sessão, pontuação), as listas da
janela e os textos de prompt já tratam o turno como escondido: do que não é identificador, nada aparece. Quem abre o arquivo
com outro programa lê as tabelas como estão.

As bases de antes desta regra são tratadas na própria migração 11: segredo sai, na mesma transação; um turno em andamento na
hora da atualização ganha o mesmo prazo de 24 h, e se o fim chegar volta inteiro. Sessões e usuários com palavras viram resumo em
todos os rastros. O arquivo é compactado (`VACUUM`) em
seguida, porque versões antigas gravavam sem `secure_delete`. A migração 12 faz o que faltava, também nas bases que já tinham
passado pela 11: escreve o índice de busca inteiro outra vez (os segmentos antigos guardavam as palavras de cada versão
anterior de uma linha), tira o texto dos itens selados de turnos com segredo, compacta o arquivo e esvazia o WAL. Se não houver
disco para isso, ou se um leitor estiver no meio, a base funciona e o que faltou (tabela `chores`) é tentado em cada
abertura, e o WAL também pelo receptor, a cada minuto. A migração 13 marca a raiz de cada rastro. Um
turno que já tinha terminado, importado ou não, **não perde nada** (nem por ter mais de uma raiz, nem por faltar um pai); só
são limpos os turnos com segredo e os cortados, e nos que estavam em andamento a regra da raiz (§2) passa a valer.

**Um processo antigo não grava numa base nova.** Uma janela ou CLI nova pode atualizar a base com o receptor antigo ainda
ligado, e ele continuaria a gravar pelas regras antigas. As tabelas de conteúdo têm gatilhos que só quem conhece as regras
atuais satisfaz: cada gravação dele falha com `no such function: kalango_regras_13_reinicie_o_processo_antigo`, vai para o
registro do serviço, e **os lotes dele se perdem até ele ser reiniciado**. Além disso, o que for gravado sem dizer onde está
(`observations.outside` = 4) é limpo em toda abertura para escrita, como a migração faria. Dois processos que abrem a base ao mesmo tempo não se atrapalham: um espera o outro. Quem abre só para ler (janela,
CLI, curadoria, exportação) também atualiza a base antes, sob a mesma trava; se não puder, recusa com "o banco precisa ser
atualizado: abra o Kalango Train". Nenhuma consulta conhece um formato antigo. Os textos de prompt do agente guardados até então saem todos
(não se sabe que turno os mandou) e voltam com o próximo turno que os mandar.

## 5. O que o emissor NUNCA envia

1. Segredos: tokens, chaves de API, senhas, cabeçalhos `Authorization`, cookies, conteúdo do cofre, chaves privadas.
   Redigir **na origem** (antes de montar o span). O receptor roda um detector de segredos por prefixo conhecido
   (`sk-`, `ghp_`, `hf_`, `AKIA…`, `-----BEGIN … PRIVATE KEY-----`, JWT) e **substitui por `[REDACTED]`**, mas isso é
   rede de segurança, não o contrato.
   **Nenhum dos dois garante 100 %.** O apagador da captura (`crates/kalango-agente/src/traces_redact.rs`) corta,
   antes de o span sair do processo, só o que tem forma conhecida de segredo: (1) o valor depois de um nome de senha,
   token, chave, segredo, cookie ou credencial em pares `nome=valor`, `nome: valor`, `:=`, `?=`, em JSON, YAML, TOML,
   XML (`<password>…</password>`, `key="password" value="…"`) e arquivos de configuração (`name:`/`value:` do
   Kubernetes, `ENV NOME valor`), também codificado para URL ou como entidade HTML, numa linha seguinte ou depois de
   um título; os nomes valem nos 9 idiomas da interface (password, senha, contraseña, mot de passe/mdp,
   Passwort/Kennwort, parola d'ordine, пароль, パスワード, 密码/口令), em rótulos compostos ("senha nova", "token de acesso",
   "chave de API", "пароль для входа"), em grafias trocadas (passw0rd, p@ssword, creds, passcode, psk) e disfarçados
   com caracteres invisíveis, largura total ou homóglifos; (2) frases ("minha senha é/e X", "my password is X", "set
   the password to X", "root password X", "mi contraseña es X", "mon mdp est X", "il codice di accesso è X",
   "パスワードはXです", "мой пароль X") e a resposta de um prompt de senha ("Password for ana@host: X", "[sudo] password for
   ana: X"), com frase-senha de várias palavras até o fim da oração quando o nome é de senha; com token, segredo,
   chave ou código 2FA/OTP o valor só vai quando tem forma de credencial; (3) a palavra depois de Bearer, Basic,
   Token, ApiKey ou Negotiate, mesmo fora de um rótulo, quando tem forma de credencial, e todos os valores de um
   cabeçalho Cookie/Set-Cookie; (4) linha de comando: toda flag com nome de segredo (`--password X`; depois de
   `--password-stdin` só uma palavra com forma de credencial), `mysql -p`, `sshpass -p`, `htpasswd -b`, `curl -u
   usuário:X`, `docker login -p`, `redis-cli -a`, `zip -P`, `7z`/`unrar -p`, `mongo -p`, `ssh-keygen -N`, `openssl
   -k` e `-pass pass:`, `az login -p`, `wpa_passphrase`, `vault login`, e o que é passado por pipe a `sudo -S`,
   `passwd --stdin`, `chpasswd` ou `--password-stdin`; (5) um literal com forma de credencial dentro de código numa
   linha que nomeia um segredo ou chama login (`get_secret("X")`, `os.getenv("A", "X")`, `or "X"`, `Some("X")`, `==
   "X"`, `login(user, "X")`); (6) `usuário:senha@` e um token como usuário em URLs, blocos PEM de chave privada,
   despejo de ambiente (três ou mais linhas `NOME=valor` sem `export`), prefixos conhecidos (ghp_, github_pat_, xox*,
   sk-, sk_live_, hf_, glpat-, npm_, AIza, AKIA/ASIA, JWT) e sequências longas com cara de aleatórias. Em JSON, toda
   chave com nome de segredo perde o valor de texto (inclusive signing_key, encryption_key, master_key, auth_header,
   mnemonic e, só com valor de texto, session, sessionid, otp, seed, dsn, bearer); um objeto inteiro sob uma dessas
   chaves (`{"auth": {…}}`) vai inteiro; o JSON redigido mantém o layout. **Não cobre:** um segredo sem nenhuma
   dessas formas — uma palavra solta sem rótulo; YAML em fluxo (`password_policy: {password: X}`, `token_settings:
   {x: X}`; em `token_settings: {value: banana2024}` sobra `[REDACTED] banana2024}`); uma lista YAML (`token_scopes:`
   seguido de `- banana2024`); um valor aninhado a mais de 2000 níveis (a leitura de JSON para em 128);
   `["--password","X"]` numa lista JSON; `aws ssm put-parameter --value X`; `http -a usuário:X`; `net use … /user:ana
   X`; `password: ${{ secrets.X }} X` (com espaço) e `${{ secrets.X }}'X`; um namespace só de letras com cara de
   senha (`secret_namespace: ZqkLmpQxV`) e, em texto, `secret_namespace: Prod_Secret`; `ConvertTo-SecureString "X"
   -AsPlainText` sem o nome de uma senha antes; YAML em lista ou em mapa sob um nome de segredos (`password:` e `- X`
   na linha seguinte, `secrets:` e `db: X`, `passwords:` e `ana: X`); `login ana X` numa linha de netrc sem
   `password`; `ana:X@host` sem esquema de URL; `Credenciais: ana / X`; XML escapado
   (`&lt;password&gt;X&lt;/password&gt;`); `export PASSWORD=` com o valor numa mensagem seguinte; um segundo valor
   depois de uma vírgula (`senha antiga: X, nova: Y` corta X e não Y); uma frase entre aspas com dígitos sob um nome
   que não é de segredo (`note: "banana laranja uva2024"`) ou sob `key` (`key: "alpha beta gamma9"`); a URL de um
   webhook do Slack (`hooks.slack.com/services/…`); `-p X` sem um comando conhecido; uma senha passada por posição a
   uma função ou ferramenta (`new mysqli("h","u","X","db")`, `sqlcmd -P X`, `Set-Item Env:API_TOKEN "X"`); um par
   usuário/senha numa frase (`creds are admin:Welcome1`, `ana@x.com / X`, `login: ana/X`); um rótulo com outro nome
   no meio (`Senha wifi — Casa5G: X` corta o nome da rede, não a senha); `La clave del wifi: X`; rótulos em idiomas
   fora da interface (holandês, turco, polonês, árabe, hindi, sueco, finlandês…); chave pix; PIN, CVV e códigos de
   recuperação só de dígitos fora de um rótulo de senha ou PIN; uma senha soletrada ou quebrada em várias linhas; um
   segredo depois de uma chamada ou palavra-chave de código (`await X`, `$(cat X)`, `X()`); uma senha só de letras
   depois de um nome fraco ou dentro de código. Chaves públicas (`ssh-rsa AAAA…`) não são segredo. Hex puro e UUID
   não são tratados como segredo fora de um rótulo (hash, commit, id); depois do rótulo de uma chave (`api key:`,
   `secret key:`, `chave:`, `chave da API:`, `api_key:`), um valor de 16 ou mais dígitos hexadecimais é cortado. Para
   não estragar código, uma referência inteira não é cortada: `$VAR` e `${VAR}` sem dígitos no nome (e, depois de
   `curl -u usuário:`, só uma variável de shell como `$PASSWORD` ou `${DB_PASS}`; qualquer outra palavra ali é
   cortada), `${{ … }}` com uma expressão (nomes de contexto como `secrets.X`, `matrix.os`, `github.token`, funções
   conhecidas como `format(…)`, operadores; uma string entre aspas só como operando de uma comparação,
   `github.event_name == 'push'`, ou argumento de uma função, nunca com forma de credencial, e depois do nome de uma
   senha ou PIN — colado ou com aspas e espaços no meio, numa chave JSON, num bloco YAML na linha seguinte
   (`password: |`) ou depois de um verbo (`my password is`) — também nunca um número de quatro dígitos ou mais nem
   uma frase). Um `${{ … }}` que não é expressão vai inteiro, onde quer que esteja (depois de uma flag, de Bearer,
   numa URL, num pipe, colado à flag ou a outro bloco), quando guarda um literal ou uma palavra com forma de
   credencial (`${{ 'X' }}`, `${{ secrets.X || 'X' }}`, `${{ password=X }}`) ou vem depois do nome de uma senha ou
   PIN (`pin: ${{ 482913 }}`); sem nada disso (`name: ${{ inputs.name || 'world' }}`) fica, e sob o nome de um
   segredo é cortado como valor; `{{ … }}` com um nome, uma expressão ou um caminho de campo
   (`.Values.db.passwordB64`), `${VAR}` como senha de uma URL (`postgres://app:${DB_PASSWORD}@db`), `$(comando)` que
   não seja echo/printf, um cmdlet do PowerShell conhecido que lê ou monta o segredo em vez de guardá-lo
   (`Read-Host`, `Get-Content`, `Get-Credential`, `ConvertTo-SecureString`, `Get-Secret`…), inclusive depois do nome
   de uma senha (`$password = Read-Host -AsSecureString`), ou outro verbo-substantivo seguido de um parâmetro
   (`Get-Thing -Name x`) depois de um nome que não é de senha; `password: Hunter-Two` é cortado, `os.environ[…]`,
   `process.env.X`, chamada fechada na linha, tipo, booleano (mas depois de `:` sob o nome de uma senha, `password:
   none`, `password: true`, a palavra é a senha e é cortada; `None`/`True` depois de `=` em código, o booleano de uma
   chave JSON e um ajuste sobre a senha, `password_require_symbol: true`, ficam), placeholder `<palavras>` ou `%s`,
   máscara `***`/`...`, e um nome que só fala do segredo (password_policy, token_ttl, passwordChangedAt, chaves de
   i18n como `settings.password.title`) quando o valor não tem forma de credencial, não é um literal de segredo e não
   tem dígito — sob `*_lifetime` só uma duração (`15m`, `3600`, `PT15M`, `1h30m`, `168h0m0s`, `7days`), sob
   `*_namespace` só um nome simples (`production`, `my_app`, `MyApp`, `eu-west-1`: começa com letra, cada parte entre
   `.`, `-` e `_` é só letras ou só dígitos e nenhuma é palavra de segredo) — ou, sob uma chave de tempo (a última
   palavra é at, date, time, timestamp, changed, updated, created ou since: `*_at`, `*_date`, `*_time`, `*_changed`,
   `*_updated`, `*_created`, `*_since`, passwordChangedAt), é uma data no formato AAAA-MM-DD, com hora e fuso
   opcionais (`2026-11-26T10:00:00Z`). Em JSON, um objeto ou uma lista sob um nome que descreve o segredo
   (`password_policy`, `token_scopes`, `api_key_policy`) ou que o guarda (`password_store`, `secrets`, `credentials`)
   é cortado inteiro, mesmo que só traga regras (falha fechada): um campo de nome neutro (`default`, `value`,
   `example`) pode guardar a senha. Um valor simples sobre o segredo (`password_length: 12`, `password_format:
   regex`) fica. Falsos positivos que ficam, medidos: os valores de um cookie inteiro (inclusive `theme=dark`), um
   objeto JSON sob `auth`, senhas fracas de exemplo depois de um rótulo (`password: example`, `token: changeme`,
   cortadas de propósito), um nome que começa com a palavra de um segredo sem ser um (`secret_santa: Maria`), sob
   `secrets` ou `credentials`, e também sob `*_settings`, `*_options` e `*_rules`, o objeto JSON inteiro é cortado;
   `{"password_policy": {"min_length": 12}}`, `{"token_scopes": ["read", "write"]}`, `{"password_length": {"min":
   8}}` e outros objetos ou listas de regras sob um nome de segredo são cortados inteiros; `secret_namespace:
   ns-4f9a2` (parte que mistura letras e dígitos) e um lifetime que não é duração (`secret_lifetime: never`) são
   cortados, "the --token flag" em textos que não seguem o padrão desta lista. **Medido em 26/11/2026:** das 440
   formas de teste do crítico (rodada 3) com uma senha fraca, 409 são cortadas; nas 65 da rodada 2, nenhuma vaza; na
   rodada 4 do crítico, 13 de 133 formas novas vazavam e 5,9 % de 135 textos novos eram alterados, antes das
   correções desta rodada (`${{ … }}`, prompt de senha, os nomes que só falam da senha). Falsos positivos nos corpus
   próprios: 0 de 107 na amostra da rodada 3 (o apagador foi ajustado nela), 7 de 100 numa amostra nova escrita antes
   da medição (2 de 100 depois de corrigir 5), 0 de 403 nos demais. A detecção é por forma, não por significado: é
   uma rede de segurança, e o receptor (Kalango Train) mantém o próprio detector. O modo `content` diz onde é
   escolhido que o texto fica como veio, e quem não quer arriscar usa `metadata`.
2. O conteúdo do resultado de ferramentas marcadas `secret` (envie só `kalango.tool.result_secret=true`).
3. Conteúdo bruto de arquivo acima de **64 KiB** (corte e marque `kalango.truncated`; prefira enviar só o caminho
   relativo e o tamanho).
4. Qualquer conteúdo se `privacy.mode != content`.
5. Capturas de tela, áudio, imagens (não há esquema de blob na versão 1).
6. Caminhos com o nome do usuário quando evitável (use `~/…`); o `scrub` da P2 ainda os trata, mas não conte com ele.
7. Mais de 4 MiB por requisição; atributos com chaves fora de `gen_ai.*`, `kalango.*`, `service.*`, `error.*`,
   `http.*`, `server.*`, `exception.*` (ignorados pelo receptor).

## 6. Versionamento

- `kalango.schema_version` (inteiro, recurso). Versão **1** = este documento.
- Mudanças compatíveis (atributo novo opcional) **não** mudam a versão; mudanças que alteram significado ou tornam
  obrigatório algo novo sobem para 2 e o receptor aceita 1 e 2 por pelo menos duas versões do sistema.
- Versão maior que a do receptor: o lote é aceito, atributos `kalango.*` desconhecidos são preservados em metadata,
  e o contador `stats.newer_schema` sobe.

## 7. Pausa e descarte

A pessoa pode pausar a coleta (`kalango-train pause`): enquanto pausado, spans recebidos são **descartados e
contados** (`stats.paused_dropped`), **nunca gravados**; o receptor continua respondendo `200`. O gancho do
agente deve mostrar na interface o estado (pausado, descartados, enchimento da fila).

Com a fila cheia, o receptor conta os spans descartados (`dropped`) e os **rastros** que perderam ao menos um
(`dropped_traces`, cada rastro uma vez), no total e por dia local da pessoa (tabela `daily_counters`).

## 8. Exemplo mínimo (JSON, um turno com uma chamada de modelo e uma ferramenta)

```json
{"resourceSpans":[{"resource":{"attributes":[
  {"key":"service.name","value":{"stringValue":"kalango-agente"}},
  {"key":"kalango.schema_version","value":{"intValue":"1"}}]},
 "scopeSpans":[{"scope":{"name":"kalango.agent"},"spans":[
  {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"b7ad6b7169203331","name":"kalango.turn","kind":1,
   "startTimeUnixNano":"1760000000000000000","endTimeUnixNano":"1760000002000000000",
   "attributes":[
    {"key":"kalango.session.id","value":{"stringValue":"s-1"}},
    {"key":"kalango.agent.id","value":{"stringValue":"agente"}},
    {"key":"kalango.privacy.mode","value":{"stringValue":"metadata"}}]},
  {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"00f067aa0ba902b7","parentSpanId":"b7ad6b7169203331",
   "name":"chat lfm3-1.7b","kind":3,"startTimeUnixNano":"1760000000100000000","endTimeUnixNano":"1760000001000000000",
   "attributes":[
    {"key":"gen_ai.operation.name","value":{"stringValue":"chat"}},
    {"key":"gen_ai.provider.name","value":{"stringValue":"llama.cpp"}},
    {"key":"gen_ai.request.model","value":{"stringValue":"lfm3-1.7b"}},
    {"key":"gen_ai.usage.input_tokens","value":{"intValue":"812"}},
    {"key":"gen_ai.usage.output_tokens","value":{"intValue":"64"}}]},
  {"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"53995c3f42cd8ad8","parentSpanId":"b7ad6b7169203331",
   "name":"execute_tool listar_arquivos","kind":1,"startTimeUnixNano":"1760000001000000000","endTimeUnixNano":"1760000001500000000",
   "attributes":[
    {"key":"gen_ai.operation.name","value":{"stringValue":"execute_tool"}},
    {"key":"kalango.tool.name","value":{"stringValue":"listar_arquivos"}},
    {"key":"kalango.tool.level","value":{"stringValue":"read"}},
    {"key":"kalango.tool.read_only","value":{"boolValue":true}},
    {"key":"kalango.approval","value":{"stringValue":"none"}},
    {"key":"kalango.provenance","value":{"stringValue":"tool_local"}}]}
 ]}]}]}
```

## 9. Subir o receptor para um teste de ponta a ponta

```sh
kalango-train init                   # cria a pasta de dados (0700) e o banco (0600); opcional, o daemon também cria
kalango-train daemon                 # fica em primeiro plano; Ctrl-C ou SIGTERM encerra gravando o que resta
# em outro terminal
kalango-train traces ls              # lista os rastros (use --json, --tool, --model, --tag, --incomplete…)
kalango-train traces show <prefixo>  # árvore de observações
kalango-train stats                  # totais, descartes (`dropped`), pausa, contadores
kalango-train pause | resume         # a coleta para de gravar (descarta e conta) / volta
```

Variáveis: `KALANGO_TRAIND_SOCKET` (caminho do socket), `XDG_RUNTIME_DIR` (pasta do socket padrão) e `XDG_DATA_HOME`
(dados em `$XDG_DATA_HOME/kalango/train`). Flags equivalentes: `--socket <caminho>` e `--data-dir <pasta>`.
O mesmo comando serve como unidade de usuário do systemd (`Type=notify`: o daemon avisa `READY=1` quando o socket já
está ligado).

## 10. Importar e exportar por arquivo (não é a ingestão)

`kalango-train export` e `kalango-train import` trabalham com **arquivos** (JSONL do Kalango ou o formato do Langfuse;
**não verificado contra uma instância real do Langfuse**). Regras que o armazém impõe:

Um arquivo é completo: toda observação dele é do turno, também as que não têm pai e as que citam um pai que não está no
arquivo; nada espera. O conteúdo só sai em dois casos: uma marca de segredo, que tira o do rastro inteiro, e um turno que o
próprio arquivo diz que não tinha terminado. Só o JSONL do Kalango diz isso (`"state":"open"` na raiz): o turno entra cortado
(§4c), escondido e apagado em 24 h de receptor ligado, e o resultado da importação conta quantos vieram assim. O formato do
Langfuse não o diz, nem quando foi o Train que exportou: uma observação sem `endTime` conta como terminada e entra com o texto.

- **Exportar sem conteúdo** (o padrão) **monta** cada linha só com o que se sabe seguro, em vez de tirar campos do rastro:
  tempos, tokens, custo, estado, nível, tipo, resultado da aprovação, procedência/taint, os `tool_call_id` e
  `metadata.tool_result_ids` válidos (aliases, sem conteúdo), os comprimentos e as faixas de tamanho, os valores numéricos das
  pontuações e os parâmetros numéricos `temperature`, `top_p`, `top_k` e `max_tokens`. O resto vira número ou palavra fixa:
  - sessão, agente, ferramenta, conjunto e item saem como `session-1`, `agent-1`, `tool-1`, `dataset-1`, `item-1`…; um nome
    de pontuação desconhecido vira `score`, e um id de pontuação ou de chamada que não foi feito por máquina é numerado. O mesmo nome tem o mesmo número dentro de um arquivo, e só dentro dele;
  - o modelo sai pelo nome só se for da família LFM conhecida (`is_known_model`); qualquer outro vira `outro`;
  - nomes de rastro e observação viram nomes canônicos; de um item saem o texto aprovado, o rastro e o span de origem, a
    procedência, o taint e o estado, e não saem divisão, relatório de limpeza, quem aprovou, quando, nem os metadados; mensagens de status, etiquetas, metadados, comentários, categorias,
    prompts, versão, descrição de conjunto, entradas e saídas não saem.
- Os dois formatos usam o mesmo montador (`Plain`, em `interop.rs`): um campo novo não compila, ou não sai, até alguém
  decidir o que fazer com ele. O teste `markers.rs` enche todos os campos e procura as palavras no arquivo.
- **A exceção**: os itens de conjunto **aprovados** (já limpos) saem **com o texto**, mesmo sem conteúdo, sem os metadados do
  item. O arquivo diz isso no cabeçalho (`approved_items_included: true`), o app diz ao lado do botão de exportar e o
  comando diz no fim. `--include-content` inclui o conteúdo bruto, menos o escondido, e avisa.
- **Os campos que a exportação sem conteúdo mantém têm um validador único** (`train-store::validate`), aplicado na
  importação **e** na exportação: id de sessão/agente e nome de ferramenta (`[A-Za-z0-9_.:-]`, até 64), nome de modelo
  (`[A-Za-z0-9_.:/+@-]`, até 128), id de pontuação (até 96), nível de ferramenta e motivo de término (conjuntos fixos),
  `tool_call_id` e `metadata.tool_result_ids` (alias `call_`+16 hex ou id curto), comprimentos (inteiros não negativos),
  faixas de tamanho (as quatro do emissor) e parâmetros do modelo (só numéricos). Um valor inválido numa importação é
  descartado e contado (`importado: … valores inválidos … descartados`); na exportação é descartado de novo, então nem um
  arquivo importado nem um banco adulterado escapam por esses campos. Os demais metadados importados ficam só como dado
  importado e nunca saem na exportação sem conteúdo.
- **Um segredo num arquivo vale para o rastro inteiro**: a marca (`kalango.secret_in_context` ou `kalango.content.omitted`) é
  procurada nos metadados do rastro e de cada observação, na chave plana ou dentro de `attributes` e de outros objetos, com
  a mesma leitura da ingestão (só um "não" claro é um não). Com ela, nada do conteúdo entra.
- **Importar** nunca reescreve registros locais. Um arquivo de fora (padrão) entra no seu próprio espaço de nomes: o
  rastro ganha um id novo derivado do arquivo (o original fica em `metadata.imported.original_trace_id`), toda
  pontuação vira `IMPORTED` com id prefixado `imp-<id da importação>-…` (a origem declarada no arquivo é ignorada),
  tudo é `external:file` com taint, e os itens de conjunto entram como **candidatos** (nunca aprovados, seja o que o
  arquivo disser) num conjunto cujo nome começa por `import:` (prefixo reservado: nomes locais não podem usá-lo).
  Reimportar o mesmo arquivo é idempotente.
- Um id de arquivo que não é hexadecimal (uma frase, um e-mail) vira um resumo SHA-256 **com um sal de cada base**
  (`import_salt`, sorteado na criação e nunca exportado): reimportar dá o mesmo id, e quem só vê o id não confirma um
  palpite. Os ids importados antes disso ficam como estavam.
- `--as-own` (arquivo que você mesmo exportou) conserva os ids de rastro e a procedência, mas **pula** rastros que já
  existem aqui em vez de mesclar; mesmo assim as pontuações viram `IMPORTED` e os itens viram candidatos, porque este
  armazém não assina o que exporta (sem assinatura, nada vindo de arquivo pode se passar por ação da pessoa).
- **O "não" de um arquivo vale, o "sim" não.** Na curadoria, aprovar (`approval`, `thumbs`, `tool_approval` positivos) só conta
  com `source=SIGNAL`, gravado pelo receptor. Negar conta de qualquer origem: `undo`, polegar para baixo, recusa, e também um
  valor desses nomes que não se entende. Se duas origens discordam, vale o "não". Por isso um turno desfeito continua fora
  depois de exportar e importar, e uma chamada aprovada volta sem o exemplo de aprovação (KTO).
- **Pacotes forjados são recusados inteiros**: se uma observação ou pontuação de um pacote aponta para outro rastro que
  não o do próprio pacote (por exemplo um rastro local que já existe), o pacote não entra (conta como ignorado), nos dois
  formatos e nos dois modos, antes e depois da reescrita de ids. No modo `--as-own`, a existência local é conferida para
  cada id de rastro distinto que o pacote menciona.
- **Pasta de saída** de `export` e `backup` (falha fechada): tem de ser **sua**, não ser link simbólico e **não ter
  escrita de grupo nem de outros** (nenhum bit de `0o022`; `0700`, `0750` e `0755` servem, `0775` não). Não há exceção
  para "grupo privado": não dá para provar que um grupo é só seu. Quando recusa, a mensagem diz para usar uma pasta sua
  sem escrita de grupo (`chmod g-w`) ou `0700`.
- A identidade de uma pontuação é `(rastro, id)`; uma pontuação só é atualizada pela mesma origem que a criou (um
  envio `API` não reescreve uma anotação da pessoa).
