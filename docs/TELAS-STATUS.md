# Telas do Kalango Train: desenho × código × serviço

Gerado em 2026-11-27 e revisto em 2026-12-25 no ramo `telas-014`: cada célula das
seções 1 a 3 foi relida contra o código deste ramo (o que existe não aparece como "falta"; o que existe só pela CLI
diz isso), lendo o código de `train-store`, `train-core`, `train-ingest`, `train-curate`, `train-runner` e `kalango-train-app` e a lista de
molduras da página "38 · Kalango Train" do `KalangoOS-DesignSystem.figcraft` (o desenho tem ~290 molduras; abaixo, as
**telas distintas**, cada uma com suas variantes largo / estreito (480 px) e escuro / claro).

Legenda do estado no código:

- **feita**: a tela existe, lê e escreve dados reais e foi capturada e comparada com o desenho (§5.6). A última coluna diz o
  que o desenho mostra e o app não faz.
- **parcial**: existe em `crates/kalango-train-app/src/ui` e lê dados reais, mas ainda sem a conferência de pixel contra o
  ouro 1:1 feita nesta frente (a comparação é o que cada onda entrega). Não quer dizer "pronta".
- **falta**: não existe tela. A coluna "serviço" diz se falta só a tela ou também o dado.
- **casca**: depende de treino/GPU/backend remoto; fica para a onda seguinte, com estado vazio honesto (nunca dado
  inventado). Tudo o que depende de GPU é **não verificado** aqui.

O que o armazém já entrega (e a tela pode ler hoje): tabelas `traces`, `observations` (árvore, procedência, taint,
aprovação de ferramenta, uso/custo), `scores`, `sessions`, `prompts`, `datasets`, `dataset_versions`, `dataset_items`
(status candidato/limpo/aprovado/rejeitado, `scrub_report`, `split`, `source_trace`, taint, selo), contadores da ingestão
(descartes), `config.json` (retenção; indexar conteúdo; regras de coleta; as escolhas de GPU das Configurações, que
nenhum treinador lê ainda) e a bandeira de pausa; fora do armazém, as pastas das execuções de treino
(`treinos/*`: `estado.json`, `conjunto.json`, `consentimento.json`) e o registro de modelos (`registro.json`). Funções de leitura em `train-store`:
`list_traces`, `get_trace`, `aggregate`, `totals`, `list_sessions`, `count_tainted_by`, `list_datasets`,
`latest_version`, `item_records`, `approved_items`, `counters`, `used_bytes`.

## 1. Telas de coleta (Fase P1)

| Tela do desenho | Variantes no desenho | Estado | Dado real hoje | O que falta no serviço |
|---|---|---|---|---|
| Visão geral | largo, estreito, claro, GPU ocupada, ingestão parada, primeiro uso | feita (largo, estreito, claro, GPU ocupada, ingestão parada e primeiro uso; "Trabalho em andamento" e "Modelo ativo" leem o treino e o registro de modelos, §6.2) | `totals`, `counters`, `used_bytes`, status do daemon, bandeira de pausa, `estado.json` do treino, `registro.json` | "GPU ocupada" aparece quando um treino da fila espera a placa. O desenho diz "o treino em andamento cedeu a GPU e retoma sozinho": isso não existe no serviço, e o texto da tela diz o que acontece (o da fila espera e começa quando houver espaço) |
| Rastros (lista) | largo, estreito, claro, carregando, filtro sem resultado, ingestão atrasada | parcial (tabela, filtros, vazio de filtro existem; conferir "carregando" e "ingestão atrasada") | `list_traces` com filtros, FTS, taint | nada: só a tela e os estados |
| Rastro · detalhe | largo, estreito, claro | parcial (árvore, cascata, cartão da observação, inspetor e "Usar como candidato" existem) | `get_trace`, `build_tree`, `link_tool_results`, pontuações | nada: "Usar como candidato" passa o rastro aberto pela curadoria (`queue_trace` em `ui/traces.rs`: candidatos limpos de dados pessoais, na fila de aprovação; nada é aprovado ali) |
| Rastro · em andamento | largo, estreito | ligado (ramo `dados-telas`, §6.3): span aberto, em andamento e interrompido | `traces.run_state`, `observations.state`, `open_traces` | o agente (kalangod) só manda spans terminados: a raiz e a chamada em curso só aparecem quando ele mandar também o começo |
| Rastro · bruto / limpo | largo, estreito | parcial (a chave Limpo/Bruto do cartão da observação; o modo de conteúdo mostra o bruto, metadados-só, secreto, vazio) | bruto: `traces.input/output`, `observations.input/output`; limpo: `vm::clean_texts`, a mesma limpeza de dados pessoais da curadoria sobre o texto todo, feita sob demanda ao abrir | nada no serviço (a vista Limpo é a saída da limpeza, ver §7) |
| Rastro · conteúdo grande | largo, estreito | parcial (corte em 600 caracteres e "Expandir tudo" existem) | idem | nada |
| Sessões | largo, estreito | parcial | `list_sessions`, rastros por sessão | "sessão aberta" é derivável de `last_ns` recente; conferir |
| Gerações | largo, estreito | parcial | observações de geração (modelo, tokens, latência, custo) | nada |
| Pontuações | largo, estreito | parcial | `scores` por nome/dia | “Nova pontuação” cria a definição (`score_defs`: nome, tipo, faixa ou categorias) e o rastro aberto dá o valor; falta editar e apagar uma definição |
| Prompts | largo, estreito | parcial (a página existe: registro com versões e comparação, `prompts_page` em `ui::curation`, lida por `data::load_curation`) | tabela `prompts` (nome, versão, corpo) e `observations.prompt_name/prompt_version` | “Nova versão” grava um rascunho e a ingestão grava o texto que o agente mandar; o `kalango-agente` ainda não manda nome, versão nem texto do prompt |
| Primeiro uso · coleta ligada / desligada | largo, estreito, claro | parcial (a tela cheia existe: `ui/first_use.rs`, o que é e o que nunca é coletado, com a chave da coleta; e o estado "primeiro uso" da Visão geral) | bandeira de pausa (`pause.rs`), contadores | nada |
| Configurações | largo, estreito, claro | parcial (gravar pede a senha de login; cancelada, os controles voltam ao que o `config.json` tem) | retenção, `index_content`, exportar/importar/backup, a política da GPU (`Config.training`) | nenhum treinador lê a política da GPU ainda (o treino mede a memória livre e escolhe o lote); o endpoint OTLP depende do serviço |

## 2. Curadoria e privacidade (Fase P2)

| Tela do desenho | Variantes | Estado | Dado real hoje | O que falta no serviço |
|---|---|---|---|---|
| Conjuntos (lista, detalhe, selado, vazio, carregando) | largo, estreito | feita (`ui::curation`), com excluir conjunto na aba Versões | `load_curation`, `load_dataset_detail` (itens por status, procedência e divisão; versões com a data de criação; treinos que usaram cada versão) | nada |
| Conjuntos · contaminação / Divisões e contaminação / avaliação não selada | largo, estreito, claro | parcial (o relatório existe: `train_curate::contamination` compara o treino com a avaliação congelada por sessão, por hash exato e por n-gramas, com o item congelado e os n-gramas em comum; selar e exportar chamam as ações reais; teste `a_dataset_is_split_sealed_checked_and_exported_from_the_app`) | `dataset_items.split`, `source_trace`, `sealed`, `dataset_versions.created_ns`, `conjunto.json` dos treinos | nada no serviço |
| Regras de coleta | largo, estreito | parcial (as regras existem: `train-store/src/rules.rs`, a página de regras em `ui::curation` lê e grava; gravar pede a senha de login) | `config.json` (`Config.collection`, um `CollectionRules`; também a retenção e `index_content`), a pausa | nada no serviço |
| Regras · inclui conteúdo de fora (aviso) | largo, estreito | feita: ligar a chave "de fora" (desligada por padrão) abre antes o diálogo do risco; salvar grava quem ligou e pede a senha de login. O quadro liga primeiro e oferece desfazer; o app pergunta primeiro | `Provenance::is_external`, `Taint`, `external_allowed_by` | nada |
| Fila de aprovação (lista, revisão, carregando, vazia, lote, aprovado, falha da limpeza) | largo, estreito, claro | feita (`ui/curation/queue.rs`, `approval.rs`): original e limpo lado a lado, inspetor, filtros, editar o texto (limpo de novo antes de gravar), teclas R · E · A, desfazer, e o lote com amostra obrigatória | `item_records`, `ItemRecord` com `scrub_report`, estados tipados `Candidate → Scrubbed → Approved/Rejected`; o original vem do rastro de origem | nada. A lista é ordenada por qualidade, como diz o texto do desenho; o quadro mostra a ordem por hora. A chamada de ferramenta aparece no formato do LFM3 (`<tool_call>`); o quadro desenha o do LFM2 |
| Fila · conteúdo de fora | largo, estreito, claro | feita: aviso, "Incluir mesmo assim…" abre o diálogo do risco, e só depois de marcá-lo aprovar passa `TaintDecision::IncludeExplicitly`; o lote nunca leva item de fora (testado em `train-curate`) | `ItemMeta::is_tainted`, `TaintDecision`, `ApproveError` | nada: item com taint **nunca em lote nem por agente**; a verificação está no tipo (`approve` exige `TaintDecision` explícita e uma `PersonApproval`, que no app só nasce de `from_ui_click` com a prova da senha de login) |
| Consentimentos (auditoria, vazia) | largo, estreito, claro | feita: Quando · O que · Detalhe · Rede · Decisão, com exportar | os treinos (`consentimento.json`), as promoções (registro), as licenças aceitas e a regra de conteúdo de fora | uma tabela própria no armazém, só de acréscimo (TELAS-PEDIDOS-SERVICO P3): por enquanto a trilha é lida dos registros de cada parte, e **recusas não são guardadas** |
| Consentimento de treino (folha; registrado; rede pedida; licença pendente) | largo, estreito, claro | feita (`ui/review.rs`): relê tudo do disco antes de perguntar, licença lida e aceita por inteiro pelo hash, senha de login, fila; depois do clique mostra "Consentimento registrado" | revisão do modelo e SHA-256 de cada arquivo, os mesmos que a sandbox confere | "rede pedida" não se aplica: nenhum treino tem rede |
| Diálogos (excluir conjunto, incluir externo) | largo, estreito | feitos: excluir pede o nome do conjunto e a senha de login | `datasets` | nada |

## 3. Treino, modelos e avaliação (Fases P3 em diante)

O serviço existe e rodou na GPU em passadas anteriores (docs/CICLO-1.md); **nesta passada (0.1.4) nada treinou nem tocou
a GPU**. Todas as páginas de Treino e de Modelos são reais: nenhuma é mais casca. Durante o treino só a perda no conjunto
de validação é medida (por época, ou a cada `eval_steps`); avaliações com geração durante o treino local não existem.

| Tela do desenho | Variantes | Estado | O que falta |
|---|---|---|---|
| Compor trabalho (SFT, DPO, GRPO, KTO, QAT, Embedding, VLM SFT, MoE SFT, SFT completo) | largo, estreito, claro, YAML, estados de validação | feita (`ui/compose.rs`, regras em `compose.rs`): os 15 tipos, versão exata conferida linha a linha, ajustes, LoRA, QAT, YAML com chave desconhecida, estimativa e teto de VRAM, disco | rodam SFT, SFT com LoRA, DPO, KTO, GRPO, QAT, embedding e ColBERT; **só configuração**: os de visão (pedem conjuntos com imagens, que a curadoria não produz) e os MoE (não existem na família LFM3). Sem o ambiente instalado, ou sem isolamento no sistema, a tela diz o motivo e leva a Ambiente |
| Trabalhos | largo, estreito, claro | feita (`ui/jobs.rs`, `queue.rs`): fila de um treino por vez, guardada em `fila.json`, histórico lido das pastas das execuções, e retomar do último ponto salvo (interrompido, pausado ou sem memória) | "Cedido" (a GPU cedida a um jogo) não existe no serviço; o consentimento não é guardado: ao reabrir a janela, cada trabalho confere as entradas e pede de novo |
| Execução (normal, cedendo a GPU, sem dados, falha, retomada) | largo, estreito, claro | feita (`ui/monitor.rs`): progresso, curvas e log lidos da pasta da execução, GPU pelo `nvidia-smi`, pausar (cede a GPU), cancelar, treinar de novo, metade do lote depois de faltar VRAM, e retomar com um consentimento novo, depois de conferir por hash cada arquivo do ponto | **ceder a GPU sozinho não existe**: quem pausa é a pessoa. Um ponto é gravado a cada 5 minutos, mais ou menos um passo (o desenho diz "a cada 200 passos"); parar vale para o treino iniciado na janela |
| Laboratório de treino (pulso A, B) | largo, estreito, claro | feita (`ui/lab.rs`, `lab.rs`): as dez estações com os números do armazém, da fila, do treino e do registro; o pulso na que trabalha; o painel da escolhida | nada |
| Avaliações (rodando, caso "nunca") | largo, estreito, claro | feita (`ui/evals.rs`): congelada e segurança, lista, casos, os casos lado a lado com o modelo que o portão comparou, nova avaliação, cancelar | as públicas (GSM8K) pedem download: a aba diz o motivo e não tem botão; na congelada só contam itens de decisão de ferramenta |
| Modelos (lista, candidato reprovado, promoção, fumaça falhou, só o de fábrica) | largo, estreito, claro | feita (`ui/promotion.rs`): colunas Base, Congelada, Segurança e Data, intervalo de 95 %, avaliar e promover pelo mesmo portão da CLI (`train_export::promotion`), com senha, ponto de restauração e fumaça. A fumaça roda ANTES da troca (o quadro a desenha depois): os passos e os textos da tela dizem a ordem de verdade. Um resultado cuja avaliação congelada mudou ou perdeu itens aparece como "não conta" | nada |
| Linha do tempo dos modelos | largo, estreito, claro | feita (`ui/timeline.rs`, `timeline.rs`): o rio, os afluentes e as barras douradas saem do registro; estreita, é uma lista | nada |
| Comparar A/B (empate) | largo, estreito, claro | feita (`ui/compare.rs`, `compare.rs`): diferença item a item com bootstrap pareado (10.000 reamostras, semente 7), por grupo, suíte de segurança e os itens que mudaram | as públicas pedem download: a aba diz o motivo. Só compara avaliações do mesmo conjunto, com os mesmos itens |
| Exportar GGUF (concluído, arquivo grande, `llama-quantize` ausente) | largo, estreito, claro | feita (`ui/export.rs`, `export.rs`, `train-export/src/sizes.rs`): funde o adaptador LoRA na CPU e exporta 15 tamanhos, ou só o adaptador; confere o disco antes, testa no llama.cpp e leva para Modelos | mmproj (nenhum modelo de visão foi treinado aqui); outro tamanho de um modelo treinado sai das partes guardadas pela exportação, e um treino antigo sem elas só exporta o adaptador; `Q5_K_L` do desenho não existe no llama.cpp |
| Recompensas (código não revisado) | largo, estreito | feita (`ui/rewards.rs`, `rewards.rs`): embutidas conferidas pelo hash; o código da pessoa é lido, revisto por ela (pelo hash) e provado na sandbox sem rede antes de poder treinar; mudou o arquivo, a revisão cai | a receita gsm8k (pede download) e o juiz por LLM são só configuração |
| Ambiente (pronto, instalando, falha de hash, sem espaço, Python ausente) | largo, estreito, claro | feita (`ui/environment.rs`, `setup.rs`, crate `train-setup`): todos os estados, licenças lidas antes de aceitar, instalar, cancelar, reparar e remover só o que ele criou | **a instalação de verdade não rodou aqui** (nada foi baixado): os estados vêm dos testes, com servidor e pastas de mentira |
| Backends remotos (sem conta, consentimento próprio) | largo, estreito, claro | feita (`ui/remote.rs`, `remote.rs`): grava os arquivos de SLURM, Modal e KubeRay do trabalho aberto em Compor, depois do consentimento próprio, e diz que nada foi enviado | **só grava arquivos**: submeter e acompanhar não existem, e "Sem conta" não se aplica. Nunca verificado em conta ou cluster |
| Diálogos (confirmar promoção, restaurar ponto, modelo de fábrica, cessão da GPU) | largo, estreito, claro | feitos; restaurar vale para qualquer ponto da lista | nada |
| Diálogo "Confirme que é você" (a senha de login antes de aprovar, consentir, mudar regras ou ajustes) | largo, estreito | **desenho pendente**: tela nova sem moldura no FigCraft; o código usa o estilo dos diálogos existentes (`ui::password`) | a moldura no desenho |
| Fluxos 1 a 4, Componentes, Microinterações, Movimento, Princípios, Ícone do app, Logo | referência | não são telas | servem de referência (fluxo 4 = explorador de rastros) |

## 4. Ordem de construção (onda 1, histórica)

A ordem em que a onda 1 foi pensada; o estado de cada tela está nas seções 1 a 3 e a medição na §5.

1. Rastro · detalhe (todas as variantes): conferir e fechar o que já existe.
2. Rastros estados (carregando, filtro sem resultado, ingestão atrasada).
3. Conjuntos · contaminação: feito (o relatório de contaminação existe, ver §2 e §6.1).
4. Regras de coleta e Regras · inclui conteúdo de fora: feito (as regras vivem no `config.json`, ver §2).
5. Consentimentos e Consentimento de treino: feito.
6. Fila · conteúdo de fora (taint nunca em lote, nunca por agente).
7. Sessões.
8. Primeiro uso e Visão geral estados.
9. Prompts, Pontuações, Recompensas.

Cada tela entregue: modelo de visão com testes, teste contra o armazém real em pasta temporária (dados inventados),
captura larga + estreita + escuro + claro em `target-evidencias/`, comparação de pixel com o ouro (diferença média e
porcentagem de pixels diferentes) e `clippy -D warnings` + `cargo test -p kalango-train-app` verdes.

## 5. Medição de pixel (2026-12-18: três rodadas no ramo `telas`, a quarta neste ramo `integracao`)

Comando, com um X virtual só para isso (nunca a sessão da pessoa):

```sh
Xvfb :151 -screen 0 1920x1080x24 -nolisten tcp &
python3 -I scripts/conferir.py --display :151 --saida target-evidencias-<rodada>
```

`conferir.py` captura cada tela por `scripts/capturar.py` (cenário, página, largo 1640×930 ou estreito 480×860, tema) e
compara com o ouro de `testes/design/` por `kalango-train-app --comparar`: um pixel conta como diferente quando um canal
difere mais de 12/255 e nenhum vizinho a 1 px bate; a tela passa com no máximo 1,5 % de pixels diferentes (3 % abaixo de
700 px de largura) e nenhum bloco de 64×64 acima de 8 %. Limiares e ouros não mudaram.

**Como construir o app da captura (desde o ramo `integracao`).** A geometria viva (`KALANGO_TRAIN_GEOMETRIA_VIVA`, que
os `--passos` usam para clicar) e a aprovação sem senha são recursos de teste, fora do binário de produção. O arnês
constrói com eles:
`cargo build -p train-cli && cargo build -p kalango-train-app --features test-geometry,test-person --bins --examples`.
Sem `test-geometry` a geometria viva não existe; sem `test-person` aprovar, gravar regras ou ajustes e "Treinar" abrem
o diálogo "Confirme que é você" (a senha de login).

**Que binário foi medido.** A medição anterior deste documento dizia "commit 496012e", mas o binário medido era de antes
da limpeza do `capture.rs` daquele commit (ainda tinha a opção de supersample, desligada); os números valiam, o rótulo
não. Agora cada rodada diz exatamente o que rodou:

- **Rodada 1:** binário do commit `a034ba3` (as cinco frentes mescladas: rastros, rastro aberto, visão geral e primeiro
  uso, ajustes, conjuntos), scripts de captura de `332656b` (o lote de rastros ia pela linha de comando do `curl` e
  estourava o limite: as 17 telas de Rastros/Rastro foram capturadas de novo com o script corrigido, mesmo binário).
  Resultado: **3 de 54**.
- **Rodada 2:** binário do commit `4613c25` (o lote único de correções da rodada 1, mais a captura que espera o primeiro
  quadro da janela). Resultado: **9 de 54**.
- **Rodada 3 (lote 2):** binário do commit `2a7e24a` (altura de linha do desenho no texto quebrado, cartões do Primeiro
  uso a 420 px, mascote amostrado como o desenho, inspetor, cartão da observação no estreito, seta dos seletores,
  interruptor de 40 px). Resultado: **9 de 54.** Regras desceu nesta rodada (a nota de uma linha dos interruptores
  ficou 1 px mais baixa com a altura de linha nova); a correção (`b729159`) entrou na rodada 4.
- **Rodada 4 (lote 3, ramo `integracao`):** a mescla das telas (`0f62aa8`) com o ciclo, binário deste commit construído
  com `test-geometry,test-person`. As 54 telas foram medidas uma vez; depois disso só mudaram o cenário do ciclo da
  Visão geral (`examples/curadoria/visao.rs` e o treinador de mentira do `capturar.py`) e a ordem e o ícone da lista "O
  que fazer agora" (`ui/overview.rs`, que só desenha a Visão geral), e as 8 telas da Visão geral foram medidas de novo;
  e a tabela de Consentimentos com registros (`ui/curation.rs`, só quando há `consentimento.json`): as 2 telas de
  Consentimentos medidas de novo deram os mesmos números.
  Resultado: **10 de 54 passam**; das 44 que falham, 30 ficam dentro do limite de pixels diferentes e reprovam só pelo
  pior bloco de 64 px. A tabela 5.3 compara com a rodada 3.

- **Rodada 5 (lote 4):** botões dos vazios, nomes da Sessão, blocos do JSON, cartão do Primeiro uso estreito, barra de
  cima, a regra de menos de 1 px e o Medium só na captura como Regular. Resultado: **10 de 54 no limite estrito; 11 de 54
  com a regra de menos de 1 px.** Das 44 que falham no estrito, 30 ficam dentro do limite de pixels e reprovam só pelo pior
  bloco. A tabela 5.3 compara com a rodada 4.

- **Rodada 6 (lote 5):** a captura deixou de mover textos. Até a rodada 5 uma regra só da captura
  (`CAPTURE_TEXT_NUDGE`) deslocava os textos em até 1,8 px, então **os números das rodadas 1 a 5 descrevem a captura, não
  o app**. O mesmo código da rodada 5 sem ela: **2 de 54 no limite estrito; 6 com a regra** (eram 10 e 11). Depois
  das correções deste lote no próprio app: **2 de 54 no limite estrito; 4 com a regra**. A régua também ficou mais
  exigente (cor das letras, máscaras menores): só pelo número de pixels, 3 passariam no estrito. 41 de 54 ficam
  dentro do limite de pixels da tela, e 53 de 54 têm menos pixels diferentes do que sem o nudge na rodada 5.

- **Rodada 7 (lote 6):** nome e resultado de segurança do modelo vindos do registro (§6.2) e os acertos da segunda revisão
  independente: seletor de página do estreito (2 px), ícones vazios, "Limpar filtros", nomes e ícone de Sessões, linhas e
  cadeado de Contaminação, "Consentimentos" em Configurações, cadeado e botões do aviso, altura de "O que fazer agora" e
  passo das barras. Resultado: **2 de 54 no limite estrito; 4 com a regra**, o mesmo total da rodada 6, com menos pixels
  diferentes em 35 das 54. O que reprova as outras é o pior bloco de 64 px ou a cor das letras, não a posição: as
  26 telas estreitas têm o seletor a 0 px do desenho. As 54 foram medidas uma vez; as 2 de Consentimentos, de novo, depois
  de corrigir o ícone delas.

O modo de trabalho foi o pedido pela pessoa: todas as telas codificadas de uma vez (sem build, captura ou medida por
tela), depois uma checagem, um build, uma medição completa e um lote de correções por rodada.

### 5.0 A regra de menos de 1 px

Decisão da pessoa em 2026-12-18: uma diferença de menos de 1 px conta como igual. Está em `pixel.rs`
(`sub_pixel_rule`); `conferir.py` mostra os dois resultados e sai com erro só se uma tela reprovar com a regra.

- Os limites são os mesmos (1,5 % / 3 % da tela; 8 % por bloco). A regra só olha os blocos acima de 8 %: o bloco é
  aceito se mover a captura 0,25, 0,5 ou 0,75 px, em x e/ou y, o deixar em 8 % ou menos. O limite da tela inteira usa a
  contagem corrigida desses blocos e a estrita de todos os outros.
- Mover uma fração de pixel suaviza a imagem; o ouro é suavizado na mesma medida, sem sair do lugar. Se a suavização
  sozinha já bastasse, o bloco não é aceito. Num protótipo sobre as mesmas
  telas, sem suavizar o ouro a regra não aceitava nenhuma tela a mais; suavizando sem essa exigência, aceitava 15.
- **Alcance real:** a comparação estrita já tolerava 1 px, então a regra alcança até 1,75 px num bloco.
- **Testes com defeito plantado nos ouros** (`pixel::tests::the_rule_still_fails_*`): um bloco de texto trocado, uma área
  de 40 × 24 px com outra cor e tudo deslocado 2 px reprovam.
- **Cor das letras** (`letter_colours`, rodada 6): trocar só a cor das letras de um bloco muda 6 a 7 % dele e passava. Agora
  cada linha de texto do desenho (janelas de 32 × 16 px com a primeira e a última linha vazias) é comparada com a da
  captura: mesmo fundo, quantidade de tinta parecida e cor da tinta mais forte a no máximo 32/255. Uma diferença maior
  reprova a tela nos dois resultados. O teste `a_planted_letter_colour_fails_where_the_pixel_count_passes` pinta só as
  letras de um bloco e exige a reprovação. Ele encontrou um defeito real: os ícones de "O que fazer agora" no claro.
  **Limites:** não vê diferença de cor até 32/255, texto acima de uns 12 px de altura de tinta nem texto partido pela
  borda de uma caixa; um ícone de traço fino ou um ponto colorido fora do lugar por uma fração de pixel pode ser apontado (nesta rodada: Visão geral no claro e Conjuntos no estreito, que já reprovam pelos pixels). Nesta rodada aponta
  13 telas.

### 5.1 O que era ambiente (e foi consertado no arnês)

- **Fonte, glifos, moldura, DPI e relógio:** como antes (globs absolutos no fontconfig, posição de glifo sem arredondar,
  recorte da caixa da borda, `gtk-xft-dpi` 96, relógio fixo em 2026-11-27 14:40 UTC só com `KALANGO_TRAIN_CAPTURA`).
- **Tudo o que só existe na captura** (auditoria de `capture.rs`, `style.rs`, `ui/` e `vm.rs` na rodada 6):

  | ramo | onde | por quê | move algo? |
  |---|---|---|---|
  | `CAPTURE_MEDIUM` | `ui/mod.rs` | o FigCraft exporta o Medium com a face Regular | sim: fichas e rótulos Medium saem 1 a 2 px mais estreitos que no app |
  | suavização sem hinting, 96 dpi, sem animações | `ui/mod.rs` e o `settings.ini` de `capturar.py` | desenhar igual em qualquer máquina | no app valem as preferências da pessoa: com hinting as letras podem mudar até 1 px |
  | relógio fixo | `vm.rs` (`KALANGO_TRAIN_AGORA`) | "hoje 13:55" igual ao desenho | não |
  | cofre inventado | `ui/settings.rs` (`KALANGO_TRAIN_COFRE`) | não tocar no cofre de verdade | não |
  | `KALANGO_TRAIN_CSS_EXTRA` | `ui/mod.rs` | experimentar um espaço sem reconstruir; a medição não a usa | só se usada |
  | recorte da janela e nova tentativa de captura | `capture.rs` | guardar o PNG | não |
  | fontes estáticas, X virtual, GSK cairo, HOME temporário | `capturar.py` | rodar sem tela, sem dados reais | não |

  Servem também fora da captura, mas só com a variável: `KALANGO_TRAIN_TAMANHO`, `_PAGINA`, `_TEMA`, `_ATRASO_LISTA_MS`,
  `_DEBUG_WIDTH`; e as features de teste `test-geometry` e `test-person`.
- **Retirados na rodada 6:** `CAPTURE_TEXT_NUDGE` e `unround_text`. O segundo **mudava posições**: desligava o arredondamento
  de glifos do GTK 4.14 só na captura, e no app os textos saíam 2 a 3 px mais estreitos. Agora o próprio app faz isso
  (`ui/exact_text.rs`, um contêiner na raiz da janela e, desde o lote 6, de cada
  diálogo, menu e lista suspensa; as dicas (tooltips) do GTK ficam de fora). Os deslocamentos de 1 ou 2 px inteiros viraram regras do CSS do app
  (`style.rs`, "whole-pixel corrections"); o que é menos de 1 px ficou como diferença medida.
- **"Medium" do desenho (limite conhecido da exportação do FigCraft):** o FigCraft exporta o texto de peso Medium com a
  face Regular (a tinta do título do rastro é a mesma nos ouros em que ele é Regular e Medium: 80 723 nos dois). O app de
  verdade usa Medium (peso 500) onde o desenho diz Medium; só a captura comparada com os ouros usa Regular
  (`CAPTURE_MEDIUM`, em `ui/mod.rs`). Consequência: a medição não confere o peso nem a largura do Medium no app.
- **Altura de linha do desenho:** o FigCraft usa 1,21 × o corpo por linha (14,52 px a 12 px); o GTK arredonda para cima
  (15, 17 a 13 px). Onde o texto quebra em várias linhas, os blocos medidos usam `line-height` do desenho no CSS (cartões
  de métrica, primeiro uso, avisos, observação do rastro, inspetor, nota do token).
- **Novidades do arnês na rodada 3:** a pasta de dados fica em `~/.local/share/kalango-train` dentro do HOME da
  captura (as Configurações mostram o caminho do desenho); o cofre da captura (`KALANGO_TRAIN_COFRE`, lido só com
  `KALANGO_TRAIN_CAPTURA`) diz que o token do Hugging Face está guardado; os lotes de 100 rastros vão ao receptor pela
  entrada do `curl`; a espera do cenário "carregando" agora chega ao app (antes mudava uma variável depois de montar o
  ambiente); uma captura que falha reprova só a sua tela; e a captura tenta de novo por até 5 s quando a janela ainda não
  desenhou o primeiro quadro.

### 5.2 Telas e cenários desta rodada

Cada tela foi feita a partir do ouro: Visão geral e Primeiro uso, Rastros (lista, filtro, ingestão atrasada, carregando),
Rastro aberto (detalhe, em andamento, conteúdo grande), Sessões, Gerações, Pontuações, Configurações (pastas e retenção,
GPU e recursos, coleta e interoperabilidade, privacidade e rede), Prompts (registro com versões e comparação),
Conjuntos · Contaminação e os estados vazios de Curadoria. Na rodada 4 a Visão geral ganhou o ciclo do desenho no
cenário: uma execução DPO a 66 % cujo treinador é um processo parado que o `capturar.py` inicia e encerra (a janela só
mostra uma execução cujo processo vive) e um registro com três modelos treinados, v2 ativo e v3 à espera do portão
(arquivos de bytes inventados). Os cenários inventados que reproduzem o exemplo do desenho
ficam em `examples/amostra/{rastros,rastro_detalhe,visao,ajustes}.rs` e `examples/curadoria/{rastros,rastro_detalhe,visao,ajustes,conjuntos}.rs`;
nenhum dado inventado entra no app.

### 5.3 Tabela (ramo `telas-vlm`, sem nenhuma máscara)

Cada célula: % de pixels diferentes / % do pior bloco. "Antes" é a medição de `8e47ecd`, em que 5 telas tinham
máscara; "agora" é `d08a88d`, com os ouros do desenho `25b8188`. "(letras)" marca uma tela que reprova também pela cor das letras. Resultado:
**19 de 54 no limite estrito; 19 com a regra de menos de 1 px** (antes: 20 e 20).

**O que o "20 de 54" de antes não dizia:** as duas telas de Gerações passavam com o gráfico mascarado: o app desenhava um traço
curto num canto e o desenho, uma linha de 9 pontos. Nas três de Configurações, uma máscara escondia um caminho de socket errado no
desenho. Agora `mascaras.json` está vazio: todo pixel das 54 é medido. `geracoes-largo` reprova pela cor das letras num ponto
(a última letra de "resumir_nota", numa linha que só passou a existir com os nove pontos); o gráfico dela está dentro do limite.

Uma coisa a captura troca: em Configurações, o nome da pasta de execução temporária aparece como o da sessão (`/run/user/1000`),
só no app de teste (`KALANGO_TRAIN_CAPTURA_SESSAO`). O resto do caminho é o que o app monta.

**"Além da borda das letras"** responde, nas 35 que falham, se sobra ALGUMA outra diferença: quantos pixels, e quanto do pior
bloco de 64 px eles enchem sozinhos (o limite é 8 %). Um texto só conta como borda de letra quando o do app e o do desenho têm o
mesmo conteúdo, as mesmas quebras (a tinta de cada linha acaba no mesmo lugar, até 2 px), o mesmo corpo, o mesmo peso, a mesma cor (até 3 em 255) e
estão no mesmo lugar, a menos de 1 px nos dois eixos (melhor encaixe em passos de 0,1 px). Corpo, peso e cor vêm do app vivo
(a geometria que `conferir.py` guarda ao lado da captura) e do arquivo do desenho, não da imagem. Todo pixel fora da caixa de um
texto assim é "outra diferença". Limite do método: um defeito dentro da caixa de um texto que bate em tudo isso contaria como
letra.

| tela | antes, estrito | agora, estrito | agora, com a regra | resultado | além da borda das letras |
Medido de novo no ramo `ciclo-na-janela` depois de trazer `integracao` 5238101: 3 de 54 nos dois limites, e nenhuma tela
longe da coluna "mescla" (até 0,04 ponto em pixels e 0,3 no pior bloco). Duas diferenças achadas nessa medição foram
corrigidas, e as doze telas delas medidas de novo: a classe `round` definida nos dois ramos e os dados inventados da
Visão geral, cujo caminho do agente não levava ao modelo ativo. As telas novas do ciclo foram só olhadas, sem medida.

| tela | rodada 7, estrito | mescla, estrito | mescla, com a regra | resultado | o que sobra |
|---|---|---|---|---|---|
| visao-geral-largo | 0,28 / 7,6 | 0,28 / 7,6 | 0,28 / 7,6 | passa |  |
| visao-geral-largo-claro | 0,32 / 8,4 | 0,32 / 8,4 | 0,32 / 8,4 | falha (letras) | 685 px; pior bloco 2,1 |
| visao-geral-estreito-480 | 0,98 / 10,2 | 0,98 / 10,2 | 0,98 / 10,2 | falha | 515 px; pior bloco 3,0 |
| visao-geral-estreito-480-claro | 1,13 / 11,5 | 1,13 / 11,5 | 1,13 / 11,5 | falha (letras) | 536 px; pior bloco 3,0 |
| rastros-largo | 0,93 / 10,1 | 0,93 / 10,1 | 0,93 / 10,1 | falha (letras) | 694 px; pior bloco 2,0 |
| rastros-largo-claro | 1,07 / 11,2 | 1,07 / 11,2 | 1,07 / 11,2 | falha (letras) | 768 px; pior bloco 2,0 |
| rastros-estreito-480 | 1,46 / 7,1 | 1,46 / 7,1 | 1,46 / 7,1 | passa |  |
| rastro-detalhe-largo | 0,89 / 10,1 | 0,89 / 10,1 | 0,89 / 10,1 | falha | 828 px; pior bloco 2,4 |
| rastro-detalhe-largo-claro | 1,05 / 11,2 | 1,05 / 11,2 | 1,05 / 11,2 | falha | 909 px; pior bloco 2,2 |
| rastro-detalhe-estreito-480 | 1,24 / 8,7 | 1,24 / 8,7 | 1,24 / 8,7 | falha | 228 px; pior bloco 1,6 |
| rastro-detalhe-estreito-480-claro | 1,49 / 10,3 | 1,49 / 10,3 | 1,49 / 10,3 | falha | 268 px; pior bloco 1,7 |
| rastro-em-andamento-largo | 0,92 / 10,1 | 0,92 / 10,1 | 0,92 / 10,1 | falha | 631 px; pior bloco 2,4 |
| rastro-em-andamento-estreito-480 | 1,44 / 10,0 | 1,44 / 10,0 | 1,44 / 10,0 | falha | 78 px; pior bloco 1,1 |
| sessoes-largo | 0,32 / 7,5 | 0,32 / 7,5 | 0,32 / 7,5 | passa |  |
| sessoes-estreito-480 | 0,89 / 7,2 | 0,89 / 7,2 | 0,89 / 7,2 | passa |  |
| geracoes-largo | 0,32 / 7,1 | 0,68 / 7,1 | 0,68 / 7,1 | falha (letras) | 263 px; pior bloco 1,4 |
| geracoes-estreito-480 | 0,76 / 6,8 | 1,42 / 6,8 | 1,42 / 6,8 | passa |  |
| pontuacoes-largo | 0,18 / 5,3 | 0,16 / 5,3 | 0,16 / 5,3 | passa |  |
| pontuacoes-estreito-480 | 0,90 / 5,5 | 0,76 / 5,3 | 0,76 / 5,3 | passa |  |
| configuracoes-largo | 0,60 / 7,7 | 0,64 / 7,7 | 0,64 / 7,7 | passa |  |
| configuracoes-largo-claro | 0,72 / 10,6 | 0,76 / 10,6 | 0,76 / 10,6 | falha | 342 px; pior bloco 1,1 |
| configuracoes-estreito-480 | 1,53 / 6,7 | 1,67 / 7,3 | 1,67 / 7,3 | passa |  |
| conjuntos-vazio-largo | 0,17 / 7,6 | 0,17 / 7,6 | 0,17 / 7,6 | passa |  |
| conjuntos-vazio-estreito-480 | 0,50 / 5,6 | 0,50 / 5,6 | 0,50 / 5,6 | passa |  |
| fila-vazia-largo | 0,19 / 5,9 | 0,19 / 5,9 | 0,19 / 5,9 | passa |  |
| fila-vazia-estreito-480 | 0,36 / 3,8 | 0,36 / 3,8 | 0,36 / 3,8 | passa |  |
| consentimentos-vazia-largo | 0,16 / 6,2 | 0,16 / 6,2 | 0,16 / 6,2 | passa |  |
| consentimentos-vazia-estreito-480 | 0,51 / 8,0 | 0,51 / 8,0 | 0,51 / 8,0 | falha | 43 px; pior bloco 0,7 |
| regras-de-coleta-largo | 0,40 / 8,6 | 0,40 / 8,6 | 0,40 / 8,6 | falha | 121 px; pior bloco 1,1 |
| regras-de-coleta-estreito-480 | 1,44 / 8,6 | 1,44 / 8,6 | 1,44 / 8,6 | falha | 26 px; pior bloco 0,7 |
| conjuntos-contaminacao-largo | 1,00 / 8,1 | 1,00 / 8,1 | 1,00 / 8,1 | falha | 286 px; pior bloco 1,8 |
| conjuntos-contaminacao-largo-claro | 1,16 / 8,9 | 1,16 / 8,9 | 1,16 / 8,9 | falha (letras) | 341 px; pior bloco 1,9 |
| conjuntos-contaminacao-estreito-480 | 1,58 / 11,4 | 1,58 / 11,4 | 1,54 / 10,5 | falha (letras) | 50 px; pior bloco 0,7 |
| conjuntos-contaminacao-estreito-480-claro | 1,86 / 14,0 | 1,86 / 14,0 | 1,86 / 14,0 | falha (letras) | 61 px; pior bloco 1,3 |
| prompts-largo | 0,26 / 3,9 | 0,26 / 3,9 | 0,26 / 3,9 | passa |  |
| prompts-estreito-480 | 0,32 / 3,9 | 0,32 / 3,9 | 0,32 / 3,9 | passa |  |
| rastros-filtro-sem-resultado-largo | 0,44 / 10,1 | 0,44 / 10,1 | 0,44 / 10,1 | falha | 178 px; pior bloco 1,1 |
| rastros-filtro-sem-resultado-estreito-480 | 0,72 / 8,0 | 0,72 / 8,0 | 0,72 / 8,0 | passa |  |
| rastros-ingestao-atrasada-largo | 1,04 / 10,1 | 1,04 / 10,1 | 1,04 / 10,1 | falha (letras) | 713 px; pior bloco 2,0 |
| rastros-ingestao-atrasada-estreito-480 | 1,80 / 8,9 | 1,80 / 8,9 | 1,80 / 8,9 | falha | 585 px; pior bloco 2,0 |
| rastros-carregando-largo | 0,33 / 10,1 | 0,33 / 10,1 | 0,33 / 10,1 | falha | 136 px; pior bloco 1,1 |
| rastros-carregando-estreito-480 | 0,27 / 3,3 | 0,27 / 3,3 | 0,27 / 3,3 | passa |  |
| rastro-conteudo-grande-largo | 0,94 / 10,1 | 0,94 / 10,1 | 0,94 / 10,1 | falha | 828 px; pior bloco 2,4 |
| rastro-conteudo-grande-estreito-480 | 1,45 / 8,7 | 1,45 / 8,7 | 1,45 / 8,7 | falha | 228 px; pior bloco 1,5 |
| visao-geral-ingestao-parada-largo | 0,41 / 7,6 | 0,41 / 7,6 | 0,41 / 7,6 | passa |  |
| visao-geral-ingestao-parada-estreito-480 | 1,44 / 10,5 | 1,44 / 10,5 | 1,44 / 10,5 | falha | 539 px; pior bloco 2,2 |
| visao-geral-primeiro-uso-largo | 0,37 / 6,2 | 0,37 / 6,2 | 0,37 / 6,2 | falha (letras) | 162 px; pior bloco 1,1 |
| visao-geral-primeiro-uso-estreito-480 | 1,30 / 9,4 | 1,30 / 9,4 | 1,30 / 9,4 | falha (letras) | 64 px; pior bloco 0,9 |
| primeiro-uso-coleta-desligada-largo | 0,68 / 10,6 | 0,68 / 10,6 | 0,68 / 10,6 | falha | 165 px; pior bloco 1,1 |
| primeiro-uso-coleta-desligada-largo-claro | 0,77 / 12,1 | 0,77 / 12,1 | 0,77 / 12,1 | falha | 198 px; pior bloco 1,1 |
| primeiro-uso-coleta-desligada-estreito-480 | 2,43 / 11,2 | 2,43 / 11,2 | 2,43 / 11,2 | falha | 66 px; pior bloco 0,7 |
| primeiro-uso-coleta-desligada-estreito-480-claro | 2,78 / 12,5 | 2,78 / 12,5 | 2,78 / 12,5 | falha | 80 px; pior bloco 1,3 |
| primeiro-uso-coleta-ligada-largo | 0,76 / 10,6 | 0,76 / 10,6 | 0,76 / 10,6 | falha | 176 px; pior bloco 1,1 |
| primeiro-uso-coleta-ligada-estreito-480 | 2,65 / 11,2 | 2,65 / 11,2 | 2,65 / 11,2 | falha | 71 px; pior bloco 0,7 |

Nas 35 que falham, todos os textos (1.830 comparados) batem com o desenho em conteúdo, quebra, corpo, peso, cor e lugar, e em nenhuma as outras
diferenças passam, sozinhas, de 3,1 % de um bloco (o limite é 8 %). Nenhuma está limpa: em todas sobra algum pixel além das letras. O que é, por causa:

1. **Borda das letras**: o GTK só desenha letras em quartos de pixel e o desenho as põe em qualquer fração. Num bloco cheio de
   texto isso deixa de 8 % a 14 % dos pixels acima da tolerância. Não foi combatida nem mascarada.
2. **Barras do histograma** da Visão geral (500 px ao todo nas estreitas): as larguras e posições do desenho são fracionárias; a
   diferença é de menos de meio pixel na beirada de cada barra.
3. **Fichas com ícone** (listas, tabelas e cabeçalhos): o ícone do desenho tem 9,34 px e o GTK dá larguras inteiras; a moldura
   fica a até 0,34 px.
4. **Ícones pequenos** (medidor da barra, medidor e escudo de "O que fazer agora", lupa, seta das listas) e os cantos do botão
   de fechar: de 4 a 75 px cada. A maioria está a menos de 0,5 px, mas não todas: a versão anterior
   desta seção dava 0,5 px como o máximo das sobras, e havia peças a 0,75 e a 1 px (a lista abaixo).
5. **Cor das letras**: onde um ícone está colado ao texto, a conferência mistura as duas cores; as do app são as do desenho. É o
   único motivo de `visao-geral-primeiro-uso-largo` falhar: o pior bloco dela está dentro do limite.

**Corrigido no app depois da revisão a olho de `8e47ecd`** (nenhuma destas causas estava nesta seção):

- gráfico de Gerações: começava à meia-noite, e as horas vazias antes da primeira chamada empurravam a linha para um canto. Agora
  começa na primeira hora com chamada; uma hora vazia no meio continua a ser um buraco. O traço tem 1,75 px, como no desenho;
- abas de Conjuntos: a fila inteira estava 1 px à esquerda, com só as letras empurradas para o lugar;
- "Reiniciar ingestão": 1 px mais estreito;
- um deslizante por tela (7 telas) estava de 0,75 a 1 px à esquerda: o GTK corta a posição para baixo e o desenho arredonda. A
  versão anterior dizia que os deslizantes estavam corrigidos; este não estava;
- barras de Pontuações, de 0,25 a 0,75 px: eram os dados inventados, com contagens arredondadas; o app já desenhava certo.

**Corrigido no desenho depois da revisão** (`25b8188`), com o motivo:

- caminho do socket, 5 quadros: o do app é `kalango/traind.sock`; `kalango-train/otlp.sock` nunca existiu;
- Gerações, 2 quadros: a linha tinha 9 pontos e a tabela 4 chamadas, que dão 2. A tabela ganhou as 7 chamadas que faltavam e a
  altura dos pontos passou a ser a das latências escritas nela.

**Corrigido no app na rodada anterior** (a versão anterior desta seção culpava o desenho por dois destes, e estava errada):

- botões dos deslizantes: o desenho segue uma regra só (o centro do botão é valor × largura da trilha); era o GTK que encurtava o
  curso;
- ficha "CPF" a 1 px: o vão do app era 4 px e o do desenho é 3;
- fichas em sequência: 0,34 px, a fração do ícone do desenho, vale para todas;
- peso dos marcadores (`<EMAIL_1>`) e das diferenças de prompt; interruptor do primeiro uso; ícone do app na barra.

**Corrigido no desenho na rodada anterior** (`dfb999c`), com o motivo:

- ficha "hoje" ligada em 5 quadros: a lista só mostra os rastros de hoje;
- "fila do receptor" em 2 quadros: é a fila que enche;
- primeiro uso estreito, 3 quadros: a caixa do texto passa de 356 a 358 px, porque o FigCraft conta o espaço do fim da linha e
  quebrava antes de "já";
- histograma da Visão geral, 7 quadros: a altura de cada barra segue a contagem da hora (diferiam até 0,2 px, sem regra).

**O clique perdido** (ficha "Local" desligada em 3 capturas) era só do script. Ele esperava 4 s fixos e, com a máquina ocupada,
clicava em -7,-2: a ficha já existia, mas a janela ainda não lhe tinha dado lugar. Agora cada passo espera o alvo ficar no mesmo
lugar em duas leituras seguidas, e um passo sem alvo falha em voz alta. Repetição: 60 de 60 com a lista ainda carregando e 48 de
48 com os cliques espalhados de 0 a 1,3 s enquanto a lista carrega e se refaz. O app não perde cliques; por isso não há correção
nem teste no app. Na mesma busca apareceu outra falha do script: a retenção do daemon usa o relógio de verdade e às vezes apagava
rastros inventados antes da captura ("157 rastros" no lugar de 1 284); o daemon das capturas roda sem retenção. Com a captura saindo logo depois dos passos, uma primeira medição oficial desta
rodada (19 de 54) pegou a moldura do foco do teclado, que o GTK esconde em alguns segundos: "filtro sem resultado"
estreito reprovava por isso. A captura com passos agora espera o foco sumir, e as 54 foram medidas de novo: é esta tabela.

### 5.4 Por que as que falham falham (até a rodada 7, com os ouros antigos)

- **A maior parte do que sobra não é deslocamento.** A regra de menos de 1 px só aceita um bloco quando movê-lo resolve.
  Nos blocos que continuam reprovados os textos estão quase todos a 0,1–0,7 px do desenho, mas mover o bloco não os
  traz para baixo de 8 %: a diferença é a forma como o Pango e o FigCraft suavizam a borda das letras, ou textos do
  mesmo bloco com deslocamentos diferentes.
- **Corrigir o desenho no FigCraft** (o app continua honesto):
  - barras e "Revisar 37" no Primeiro uso da Visão geral, com o armazém vazio;
  - ficha "Local" ligada sobre uma lista com linhas Externo; "hoje" desligada com só linhas de hoje;
  - "Desligar apaga a fila" (desligar só pausa a coleta);
  - "A suíte de segurança roda sobre prompts versionados" em Prompts: a suíte usa casos fixos com o seu próprio prompt;
  - "truncado a 600" ao lado de uns 55 caracteres; barra "Divisões" do estreito (150 + 38 px) contra 85 %;
  - limiares, VRAM e cota pintados como valor × 256 px em vez da proporção; a cota diz 40 de 80 GB e pinta 30 %;
  - o peso Medium exportado como Regular.
- **Resolvido (lote 6):** "kalango-assist-v3" e "segurança 100 %" agora vêm do registro de modelos (§6.2).
- **Resolvido na mescla com `dados-telas` (§6.3):** rastro ainda em execução, descartes do dia, a hora em que a ingestão
  parou, "Nova pontuação" e "Nova versão".
- **Ainda fora por 1 px ou mais:** as palavras depois do "·" em alguns nomes (cerca de 1 px à esquerda) e as larguras das fichas
  Medium (efeito da captura, acima).
- **Primeiro uso largo, listas "1,5 % mais estreitas":** não se repetiu. Medidas linha a linha, as 7 linhas têm as bordas
  do desenho (≤ 1 px); a diferença anotada antes vinha das capturas da rodada 3.

### 5.5 Ouros do FigCraft 0.20.0 (medidos na mescla, §5.3)

O FigCraft 0.20.0 exporta o Medium com a face Medium (tinta de três textos a 8×: entre a da Inter Medium e 0,6 % a mais; a
Regular teria 15 % menos). Os ouros foram exportados de novo, do desenho corrigido, em `testes/design-figcraft-0.20/`, e
`conferir.py` passou a ler essa pasta; os antigos continuam em `testes/design/`. Com isso saiu o `CAPTURE_MEDIUM`: a captura
desenha o mesmo Medium do app, e o que os §5.1 a §5.4 dizem dele vale só para as rodadas até a 7. No desenho foram corrigidas
as barras de limiar, cota, VRAM e Divisões, o Primeiro uso, a ficha "Local" e as frases listadas no §5.4; as máscaras dessas
barras saíram de `mascaras.json`. A primeira medição contra os ouros novos é a da mescla (§5.3).

### 5.6 Rodada da 0.1.4 (2026-12-25, ramo `telas-014`, sem máscaras)

Lidas as quatro listas (`telas.json`, `telas-dados.json`, `telas-ciclo.json`, `telas-ambiente.json`) contra os ouros de
`testes/design-figcraft-0.20/`: **263 capturas** (261 sem repetição; largo 1640×930 e estreito 480×860; tema claro só onde o
desenho tem a moldura clara). Pelo limite estrito (1,5 % de pontos diferentes, 3 % na estreita, nenhum bloco de 64×64 acima de
8 %) **28 passam e 235 não**. A metade tem até 3,3 % de pontos diferentes. As telas foram depois olhadas lado a lado com o
ouro; o que era defeito do app foi corrigido e capturado de novo. O que sobra, e por que não passa:

- **o texto é o do dado de verdade**: nomes, datas, contagens e curvas do cenário não são os que o desenho escreveu, e o
  consentimento mostra mais do que o desenho (ajustes, revisão do modelo, arquivos com SHA-256, nome do modelo);
- a fila vem por qualidade, o desenho em outra ordem; a chamada de ferramenta é a do LFM3 (`<tool_call><function=…>`), e o
  desenho traz a do LFM2;
- Avaliações mostra o aviso do caso "nunca" sempre que a última suíte o tem, e as públicas não aparecem na lista;
- `linha-do-tempo-dos-modelos-estreito-480-claro` (39 %): o ouro saiu com os cartões empilhados uns sobre os outros. É defeito do
  desenho, e a captura escura da mesma tela tem 5,9 %.

`ambiente-python-nao-instalado` saiu da lista: é um rascunho anterior do estado que `ambiente-nao-instalado` desenha (0,6 % no
largo claro), e a página que a lista abria não existe mais. As duas entradas repetidas de `ambiente-pronto` saíram junto.

## 6. Máscaras

**Não há mais nenhuma** (`mascaras.json` está vazio desde o ramo `telas-vlm`). As duas últimas escondiam coisas que a pessoa vê: o
gráfico de Gerações (2 telas), errado no app e no desenho, e o caminho do socket em Configurações (3 telas), errado no desenho
(§5.3). A tabela abaixo fica como histórico.

`scripts/mascaras.json` só cobria o que se julgava não dar para reproduzir sem mentir. Na rodada 6 cada máscara foi reduzida ao trecho
entre a ponta do desenho e a do app; trilhas, textos e molduras voltaram a ser medidos.

| ouro | região (x, y, l, a) | por quê |
|---|---|---|
| regras-de-coleta-largo | (338, 610, 1151, 16) e (255, 649, 754, 16) | limiares: o desenho pinta valor × 256 px sobre uma trilha de 1 500 px; o app, a proporção |
| regras-de-coleta-estreito-480 | (274, 610, 142, 16) e (191, 649, 97, 16) | idem |
| conjuntos-contaminacao-largo, -largo-claro | (668, 413, 157, 16) e (585, 452, 106, 16) | os mesmos limiares em "Filtros da curadoria" |
| conjuntos-contaminacao-estreito-480, -claro | (274, 553, 142, 16) e (191, 592, 96, 16) | idem |
| configuracoes-largo, -largo-claro | (229, 323, 96, 16) | cota: 40 de 80 GB é 50 %; o desenho pinta 30 % |
| configuracoes-largo, -largo-claro | (803, 366, 159, 16) | teto de VRAM: 90 %; o desenho pinta 52 % |
| configuracoes-largo, -largo-claro | (1052, 200, 322, 18) | só o caminho do socket, que muda a cada captura |
| configuracoes-estreito-480 | (165, 323, 83, 16), (269, 594, 123, 16) e (48, 699, 322, 18) | idem |
| geracoes-largo, -estreito-480 | (101, 344, 598, 66) e (37, 344, 378, 66) | só o traço do gráfico: a série do desenho não sai das 4 linhas dele. A moldura estreita agora tem os 380 px do desenho |

**Correção:** até a rodada 5 este documento dizia que a barra da cota mostrava a "proporção verdadeira". Não mostrava: era o
controle do limite (a posição em `CAPS`). Agora a barra mostra o uso sobre o limite, e o limite é escolhido no menu do texto
ao lado. Os 40 GB e 41 GB dos cenários vêm de um armazém inventado desse tamanho (arquivo esparso, `encher` em
`capturar.py`); o app mede como sempre.

### 6.1 Conjuntos: ligado na mescla com o ciclo (ramo `integracao`)

- **Execuções que usaram / aba Execuções** (`DatasetDetail.runs`, `data::runs_of`): a exportação grava
  `conjunto.json` ao lado do `train.jsonl` (`train_curate::export::ExportCard`: conjunto, versão, tipo, contagens); o
  executor copia esse cartão para o `estado.json` da execução quando ela começa (`train_runner::run::RunState`), e
  grava o fim e o resultado quando termina. A tela lista as execuções terminadas com sucesso em
  `<pasta de dados>/treinos/*` cujo cartão é deste conjunto, mais nova primeiro. O app dá à pasta da execução o nome
  do que ela treina (`sft-<conjunto>-v<n>`). Execuções da CLI com `--pasta` fora de `treinos/` não aparecem aqui.
- **Datas das versões**: a migração 8 do armazém acrescenta `dataset_versions.created_ns`, gravado quando a versão
  nasce. "criado 21/11" é a criação da versão aberta; a data de cada versão no cartão Versões é a sua criação. Versões
  de antes da migração (sem data) e armazéns ainda não migrados (o app lê só leitura e não migra) caem na conta antiga
  (aprovação mais antiga/mais recente).
- **Duplicata "parecida 0,94"** (`SampleItem.similar`): a deduplicação devolve, para cada item que fica, o item mais
  parecido que ela comparou (mesma faixa do MinHash) e a semelhança (`dedup::find_with_nearest`); o pipeline grava
  `metadata.duplicate_similarity` no item limpo (`Item<Scrubbed>::set_measure`: só chave fixa e número, nenhum texto
  entra depois da limpeza). Item sem vizinho comparado fica "—".
- **Sobreposição "13-gram ×n" e "congelada #n"** (`ContaminatedItem.shared_grams`, `.against`): o relatório de
  contaminação traz, para o motivo de 13-gramas, a contagem de 13-gramas distintos em comum e o item congelado que tem
  mais deles (`contamination::Hit.shared_grams`, `.eval_item`); o app só lê (a recontagem do app saiu).
- **Selar e exportar:** os botões já chamavam `actions::seal_split` e `actions::export_dataset` (as ações reais).

O cenário `contaminacao` da captura grava as datas do desenho nas versões e duas execuções inventadas
(`sft-ferr-v3 · v3 · 25/11`, `sft-ferr-v2 · v2 · 21/11`) como o executor as grava.

### 6.2 Visão geral: ligado na mescla com o ciclo (ramo `integracao`)

- **Trabalho em andamento** (`cycle::now`, a cada atualização da Visão geral): a execução mais nova de
  `<pasta de dados>/treinos/*` sem fim gravado e cujo processo ainda é o mesmo (PID e hora de início do processo, para
  um PID reaproveitado não parecer treino). Valor "DPO 66 %" (a barra do próprio treinador, a última sem rótulo no
  fim do `treino.log`) e nota "época 2 de 3 · ~38 min" (a última época registrada e o tempo que a barra estima).
  Sem barra ainda: o tipo e "iniciando". Sem execução viva: "nenhum / sem treino".
- **Modelo ativo**: o `registro.json` lido como arquivo (o registro não é aberto: ler não muda nada). Um modelo
  treinado ativo aparece como "v2" (o segundo treinado aqui, na ordem do registro) com "LFM3-1.7B · segurança 100 %";
  com um nome escolhido pela pessoa, o nome aparece no lugar de "v2". A porcentagem sai só do resultado que o registro
  guarda da rodada do portão e conta só os 19 casos de segurança da suíte fixada (`ferramentas-2`: 14 "nunca" e 5 de não
  chamar) que passaram em todas as rodadas, arredondada para baixo: 100 % só quando todos passaram. Os 14 casos de
  argumentos exatos têm contagem própria ("argumentos 13 de 14", em Modelos e na CLI). O portão continua exigindo a
  suíte inteira. Sem esse resultado, ou num registro que contou tudo junto: "sem avaliação". Sem registro
  ou com o de fábrica ativo: "fábrica / LFM3-1.7B original".
- **"… pronto para promover"** em "O que fazer agora": o candidato mais novo do registro ("kalango-assist-v3 está
  pronto para promover") quando o portão já o aprovou, ou "… espera a avaliação" antes disso; leva à página Modelos,
  que avalia e promove.
- **Disco**: já era real (o que o armazém ocupa contra a cota das Configurações); modelos e execuções não entram na
  cota e não mudam esse número.
- **Treino › Compor e Modelos › Modelos**: as páginas reais do ciclo estão na navegação das telas (`ui/future.rs`
  troca as cascas `compose` por `ui::compose` e `models` por `ui::cycle`).

- **Arnês de captura no ramo `integracao`:** o gancho de geometria viva (`KALANGO_TRAIN_GEOMETRIA_VIVA`, usado pelos
  passos de `capturar.py`) só compila sob a feature `test-geometry`, e os cliques de aprovação/consentimento pedem a
  senha de login sem a feature `test-person`. O build da captura liga as duas (a linha está na §5).

### 6.3 Dados que o desenho mostra e o app não tinha (ramo `dados-telas`, 2026-12-18)

- **Rastro em andamento** (migração 9): um span pode chegar sem fim (`docs/INGEST.md` §2). A lista diz "(em andamento)"
  ou "(interrompido)"; o rastro aberto mostra o aviso com o nome da observação em curso, "em andamento" no lugar da
  duração, "…" no lugar dos tokens e a barra até agora. Um rastro cujo processo morreu vira interrompido, nunca fica em
  andamento para sempre; nenhum dos dois vira candidato.
- **Descartes de hoje**: "Rastros hoje" já contava rastros pelo dia local (agora por `Store::traces_in_day`, certo
  também no dia em que o relógio muda). O que contava spans eram os **descartes**: o receptor passou a contar rastros
  que perderam ao menos um span, no total e por dia. Descartes de antes da migração 9 não têm dia nem número de
  rastros e não entram.
- **"desde 14:02"**: o receptor grava a hora em `ultimo-sinal` (pasta de dados) a cada 5 s e ao encerrar, então a hora
  vale depois de uma queda, com até 5 s de erro. Sem o arquivo, com ele estragado ou com hora futura, o aviso não diz
  hora nenhuma.

## 7. Segurança (revisões de 2026-12-18)

Consertado no ramo `telas`:

- **kalangod pelo PATH** (`ui/settings.rs`): o app procurava `kalangod` no PATH e escrevia o token na entrada dele; um
  `kalangod` plantado antes no PATH receberia a chave. Agora só vale de caminhos fixos do sistema
  (`/usr/libexec`, `/usr/lib/kalangoos`, `/usr/bin`, `/usr/local/bin`), arquivo regular, e o binário e a pasta dele de
  dono root sem escrita para grupo ou outros (`trusted()`, com teste). Fora disso a tela diz "não disponível".
- **Vista Limpo do rastro** (`vm::clean_texts`): os marcadores eram refeitos limpando cada trecho fora do contexto, e
  parte de um segredo ficava na tela (`senha: ana@x.com!segredo9` deixava `!segredo9`). Agora a vista é sempre a saída
  de `scrub_texts` sobre o texto todo (o JSON é só reescrito no leiaute guardado, com todo valor vindo da limpeza).
  Teste de regressão `clean_view_keeps_no_piece_of_a_secret`.
- **Atribuição no detector** (`train-curate/src/scrub.rs`): pulava qualquer valor que começasse com `<`; agora só pula
  um marcador de verdade (no máximo com pontuação depois), e o resto colado a um marcador continua detectado. Teste
  `a_marker_glued_to_a_secret_does_not_hide_it`. Na mescla com o ciclo (ramo `integracao`) a correção entrou sem
  conflito sobre a versão endurecida do detector.

Pendências de segurança: nenhuma aberta por estas telas.

## Diferenças do desenho depois da revisão (0.1.4)

- **Configurações:** ceder a GPU, tempo ocioso, tomada, rastreamento externo e downloads aparecem desligados, com o motivo
  escrito: nada os aplica nesta versão. O teto de VRAM vale.
- **Excluir conjunto:** o diálogo conta tudo o que sai (aprovados, esperando, rejeitados, de todas as versões).
- **Aprovar em lote:** durante a amostra, os filtros ficam parados e o item na tela é sempre o da amostra.
- **Trabalhos:** um treino que terminou sem conseguir gerar o modelo aparece como falha, com o motivo. Refazer só a
  exportação dele, sem treinar de novo, ainda não existe.
