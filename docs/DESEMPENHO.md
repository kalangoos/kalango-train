# Desempenho medido (P1)

Medido em 2026-11-25 neste computador (16 threads, NVMe, disco raiz), **build release**, durante o trabalho de outros
agentes (carga média 5 a 10 nas medições; os números oscilam com a carga: onde houve mais de uma rodada, as duas
aparecem). Os testes estão marcados `#[ignore]` e se rodam assim:

```sh
cargo test --release -p train-store  --test perf -- --ignored --nocapture   # 1 M de observações
cargo test --release -p train-ingest --test perf -- --ignored --nocapture   # socket -> armazém
```

## Vazão de ingestão

| Cenário | Resultado |
|---|---|
| Armazém direto, lotes de 2 000 observações, 1 M de observações (200 000 rastros de 5 observações, com FTS e índices) | 17,6 s a 38 s por milhão = **26 000 a 57 000 obs/s** (rodadas: 37 921, 7 679 sob carga alta, 56 749); banco de 268 MiB |
| Socket Unix de ponta a ponta (protobuf), lotes de 20 turnos (100 spans), fila grande | **~90 000 obs/s** gravadas (100 000 em 1,1 s) |
| Socket Unix, 1 turno (5 spans) por requisição, fila grande | **~91 000 obs/s** |
| Socket Unix, produtor sem espera a ~200 000 obs/s, fila padrão (8 192 spans) | o que não cabe é descartado (mais antigo primeiro) e **contado**: 47 300 de 100 000 descartados; o produtor nunca esperou |
| Latência de um POST visto pelo produtor (conexão aberta, 5 spans) | mediana **0,05 ms**, p99 0,1 ms, máx 2 ms |

Meta do plano: ≥ 5 000 obs/s. Atendida com folga (mesmo na pior rodada sob carga, 7 679 obs/s no armazém direto).
Teste de contrapressão (em teste normal, não só medição): com o gravador travado por outro processo, 200 POSTs seguem
respondendo `200` (o pior levou < 250 ms) e a fila descarta e conta.

## Explorador sobre 1 M de observações (200 000 rastros)

Lista de 50 rastros, 25 repetições cada (mediana / p95):

| Consulta | Mediana | p95 |
|---|---|---|
| Lista (mais recentes) | 0,14 ms | 0,17 ms |
| Por modelo | 0,14 ms | 0,16 ms |
| Por ferramenta (20 % dos rastros) | 1,6 ms | 1,8 ms |
| Por etiqueta (2 % dos rastros) | 8,0 ms | 10 ms |
| Por sessão | 0,07 ms | 0,16 ms |
| Por pontuação mínima | 4,0 ms | 5,5 ms |
| Janela de 1 dia | 0,12 ms | 0,19 ms |
| Só com erro | 0,04 ms | 0,06 ms |
| Modelo + ferramenta + etiqueta | 8,9 ms | 12 ms |
| Texto (FTS), termo comum (25 % dos rastros) | 27 ms | 32 ms |
| Texto (FTS), termo raro | 0,34 ms | 0,36 ms |
| Abrir um rastro por prefixo de 12 dígitos | 0,18 ms | 0,41 ms (máx) |

Meta do plano: lista < 50 ms: **atendida** (pior p95: 32 ms, a busca de texto por um termo que está em um quarto dos
rastros). Abrir um rastro < 100 ms: atendida.

Antes da correção do planejador, "por pontuação mínima" levava **1,4 s** e "por ferramenta" 35 ms: o filtro agora escolhe
entre `IN` (poucos casos) e varredura em ordem de tempo com teste por rastro (muitos casos), pela contagem limitada do
próprio filtro. Os filtros raros (erro, taint, incompleto) têm índices parciais.

Outras medidas (1 M de observações): agregação por modelo 340 a 460 ms, por ferramenta 360 a 530 ms (varrem as
observações; não são o caminho da lista), totais 60 a 80 ms, retenção de 30 dias apagando 96 320 rastros em 3 a 4 s
(268 -> 148 MiB).

## Nova rodada (2026-12-18): o código e o disco, separados

Os mesmos dois testes rodaram de novo no ramo `curadoria`, build release, com a máquina num estado ruim: disco raiz
93 % cheio, um `dockerd` travado segurando o superbloco (avisos de tarefa presa do kernel desde 00:04), pressão de E/S
"some" entre 50 % e 97 % e o disco gravando de volta ~2 MB/s. Rodaram duas vezes cada: com a pasta temporária no disco
raiz (onde o armazém fica na vida real) e em `tmpfs` (`TMPDIR=/dev/shm/…`), que tira o disco da conta e mede o código.

| Medida | `tmpfs` (código) | disco raiz travado |
|---|---|---|
| Armazém direto, 1 M de observações | **86 794 obs/s** (11,5 s) | 1 234 obs/s (810 s): o teste falha na meta |
| Socket, lotes de 20 turnos, fila grande | **100 498 obs/s** | 747 obs/s |
| Socket, 1 turno por requisição | **103 151 obs/s** | 611 obs/s |
| Socket, fila padrão (8 192), produtor a ~210 000 obs/s | 108 039 obs/s gravadas, 39 600 descartadas e contadas | 1 810 obs/s, 83 100 descartadas e contadas |
| POST visto pelo produtor (mediana / p99 / máx.) | 0,042 / 0,087 / 0,23 ms | 0,046 / 0,088 / 1,2 ms |

Explorador sobre 1 M de observações, `tmpfs` (p95): lista 0,14 ms, por ferramenta 1,35 ms, por etiqueta 8,3 ms,
modelo + ferramenta + etiqueta 8,4 ms, pontuação mínima 3,7 ms, FTS de termo comum **22 ms** (o pior), abrir um rastro
0,18 ms (máx.); agregações 328 e 369 ms, totais 78 ms, retenção de 30 dias 2,6 s (273 -> 151 MiB). Meta < 50 ms:
atendida. No disco travado o teste não chegou às consultas (parou na asserção da vazão).

Leitura honesta: **o código passa as metas com folga** (17× a de vazão, p95 pior 22 ms); **o disco desta máquina, hoje,
não**. Cada observação custa ~570 bytes gravados (banco de 273 MiB por milhão, mais o WAL); a ~2 MB/s de gravação o teto
físico fica perto de 3 500 obs/s, seja qual for o armazém. Não há o que mudar no `traind` para isso: a fila do socket
fez o que devia (o produtor nunca esperou, o excedente foi descartado e contado). O que fica para quem cuida da máquina:
liberar espaço no disco raiz e reiniciar o `dockerd` preso (precisa de root). As medidas de novembro, no mesmo disco
saudável, estão acima.

## O agente com o `traind` morto, ausente ou travado (2026-12-18)

Medido com o `kalango-agente` real (build de depuração do ramo `agentes-no-mind`, o exportador de rastros de
`kal/main`), o `kalangod` real (simulação, pasta temporária) e o LFM3-1.7B real do sistema (`modelo.sock`, nada novo na
GPU), 5 perguntas por condição (`Responda apenas com a palavra: pronto.`), máquina sob carga 40–60 e com o disco raiz
quase parado (pressão de E/S acima de 90 %: um `dockerd` travado segurando o superbloco; ver abaixo):

```sh
python3 testes/desempenho/agente-sem-traind.py --agente …/kalango-agente --kalangod …/kalangod \
        --traind …/kalango-train --n 5 --tmp <pasta temporária>
```

| `KALANGO_TRAIND_SOCKET` | turno (mediana / máx.) | do último byte ao fim do processo (mediana / máx.) |
|---|---|---|
| `traind` vivo (referência) | 1,7 s / 7,5 s | 103 ms / 291 ms |
| caminho que não existe (nunca rodou) | 3,1 s / 4,1 s | **1,2 ms / 2,6 ms** |
| socket de um `traind` que morreu (conexão recusada) | 2,7 s / 4,6 s | **112 ms / 171 ms** |
| `traind` congelado com `SIGSTOP` (aceita na fila, nunca responde) | 1,8 s / 6,4 s | **282 ms / 374 ms** |

Leitura: **o turno não espera o `traind`** em nenhuma condição (o tempo do turno é o do modelo e varia com a carga, sem
relação com a condição; cada span entra numa fila limitada e um fio próprio envia). O que o `traind` ausente custa é só
na saída do processo, que é de uma vez só (`kalango-agente perguntar`): o `flush` espera no máximo 400 ms pelo que ficou
na fila. Morto: a conexão recusa na hora e a fila se esvazia (descartando e contando). Travado: o envio espera o
tempo de E/S (200 ms) e desiste; o pior medido foi 374 ms, dentro do teto de 400 ms. Ausente: nada é gravado e a saída
é imediata. O vivo também paga a entrega (~100 ms) na saída. A resposta já foi impressa antes disso em todos os casos.
O `traind` vivo gravou 11 rastros (o aquecimento, os 5 da referência e os 5 do congelado, que estavam na fila do
socket e foram lidos quando o processo voltou com `SIGCONT`; o agente já tinha saído).

## Rastros em andamento: a ingestão antes e depois (2026-12-18, ramo `dados-telas`)

Os dois binários de `train-ingest --test perf` (release), o de antes (a674ec8) e o de depois, **alternados**, 8 rodadas
cada, em tmpfs; mediana (mínimo a máximo), em obs/s gravadas:

| Cenário | Antes | Depois |
|---|---|---|
| Lotes de 20 turnos (100 spans), fila grande | 110 294 (107 276 a 111 851) | 109 130 (106 895 a 112 179) |
| 1 turno (5 spans) por requisição, fila grande | 112 474 (106 279 a 114 719) | 113 144 (103 995 a 115 070) |
| Lotes de 20 turnos, fila padrão (8 192) | 115 010 (103 176 a 117 417) | 113 692 (107 893 a 115 345) |
| Descartados nessa última, de 100 000 | 41 450 | 41 750 |
| POST visto pelo produtor, mediana / p99 | 0,036 / 0,078 ms | 0,037 / 0,079 ms |

Sem diferença fora do ruído. A primeira versão era **20 a 25 % mais lenta** (81 883 no primeiro cenário), e a causa não
era a lógica nova: um `CHECK(state IN (0,1,2))` em cada coluna nova da migração 9. Tirados os dois, a vazão voltou; o
código só grava os três valores do enum. Esses turnos chegam inteiros (filhos e raiz no mesmo lote), que é o caso comum;
turnos enviados em pedaços, com o rastro aberto entre um lote e outro, não foram medidos.

Medido de novo, do mesmo jeito, com a remoção de verdade dos bytes apagados (`secure_delete` no banco e no índice de
texto) e o registro de prompts: 110 285, 111 850 e 114 510 obs/s, contra 110 519, 114 766 e 116 126 do binário de antes
nas mesmas rodadas (de 0,2 % a 2,5 % a menos, dentro da variação entre rodadas). O custo na retenção, que é quem apaga
muito, não foi medido, nem o de chamadas que mandam o texto do prompt.

Medido de novo com o contrato novo (span sem conteúdo no começo, segredo que tira o conteúdo do turno inteiro, rastro
cortado sem conteúdo), contra o binário de `634d29a`, alternados, 8 rodadas, com a trava de compilação presa para nenhum
outro build rodar: 105 755, 109 154 e 112 674 obs/s, contra 110 575, 114 268 e 114 346 (**de 1,5 % a 4,5 % a menos**). A
primeira versão perdia **30 %** (76 924 no primeiro cenário): os comandos do índice de texto saíam do cache e voltavam a
cada rastro. Abertos durante o lote inteiro (`TextIndex`), a vazão voltou. O custo de esconder e
apagar turnos cortados está na seção seguinte; o de um segredo em rastro já guardado não foi medido.

## Conteúdo escondido, retenção e texto do prompt (2026-12-18, ramo `dados-telas`)

O mesmo `perf.rs`, em release, contra o binário de `634d29a`: 6 rodadas alternadas, banco em tmpfs, com a trava de
compilação presa (nenhum build que use essa trava rodava junto). Medianas em observações por segundo:

| Medição | antes (`634d29a`) | depois | diferença |
|---|---|---|---|
| Socket, lotes de 20 turnos, fila grande | 110 860 | 106 741 | -3,7 % |
| Socket, 1 turno por requisição, fila grande | 112 957 | 107 286 | -5,0 % |
| Socket, lotes de 20 turnos, fila padrão | 114 510 | 110 154 | -3,8 % |
| Sem o texto do prompt | 110 248 | 107 746 | -2,3 % |
| Com o texto do prompt em cada turno | 106 029 | 104 256 | -1,7 % |
| Retenção (apagar 100 000 observações) | 34 154 | 43 668 (31 141 a 44 148) | não ficou mais lenta |

Esconder um turno cortado reescreve as linhas dele, e apagar depois das 24 h também; a ingestão espera cada lote da
varredura. Com 1000 turnos por lote (4 spans cada, texto de 900 bytes), esconder levou 508 ms de mediana (pior 756 ms) e
apagar, 477 ms (pior 683 ms). Por isso o lote (`SWEEP_BATCH`) passou a 200 turnos: esconder ficou
em 103 ms (pior 155 ms) e apagar em 95 ms (pior 152 ms). O total é quase o mesmo; o que cai é a espera de cada lote.

## O que não foi medido

- Consumo de memória do `kalango-traind` em repouso (alvo do plano: < 60 MB). Não medido.
- Custo de um span do lado do agente (alvo < 1 ms no p99): coberto pelo teste do exportador no KalangoOS
  (`a_stalled_daemon_costs_the_agent_less_than_a_millisecond_per_call`), não medido aqui.
- Armazém em disco lento ou cheio; bancos de vários GB.
