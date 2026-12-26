# Pedidos das telas ao serviço (train-store / train-ingest)

Cada pedido nasce de uma tela que hoje mostra um estado honesto ("ainda não disponível") porque o armazém não tem o
dado. **Nada daqui foi implementado**: são contratos propostos, para o mantenedor confirmar antes de mexer em
`train-store` ou `train-ingest`. Formato de cada pedido: tela, o que ela precisa, contrato proposto (tipos e
funções), regras de privacidade que o contrato tem de impor, como testar (dados inventados, pasta temporária).

Estado das telas que dependem destes pedidos: `docs/TELAS-STATUS.md`.

## P1. Contaminação (Conjuntos · contaminação; Divisões e contaminação)

- **Tela**: `Contamination` em Dados e curadoria (hoje: "O relatório de contaminação ainda não está disponível").
- **Precisa**: dizer, para uma versão de treino e a avaliação congelada, quantos itens se sobrepõem e quais.
- **Contrato proposto** (`train-store`, só leitura):
  `Store::contamination(train_version: i64, eval_version: i64) -> Result<ContaminationReport>` com
  `ContaminationReport { by_source_trace: Vec<Overlap>, by_session: Vec<Overlap>, by_input_hash: Vec<Overlap>,
  train_items: i64, eval_items: i64 }`; `Overlap { key: String, train_ids: Vec<String>, eval_ids: Vec<String> }`.
  O hash da entrada é calculado em `train-core` (já há hash de conteúdo da versão; falta o hash por item).
- **Regras**: relatório nunca devolve o texto dos itens, só ids e chaves; avaliação não selada devolve
  `EvalNotSealed` (a tela "avaliação ainda não selada" do desenho).
- **Teste**: dois conjuntos inventados com um item em comum (mesmo `source_trace`) e um por hash igual com
  `source_trace` diferente; relatório lista os dois, vazio quando disjuntos.

## P2. Regras de coleta (Regras de coleta; Regras · inclui conteúdo de fora)

- **Tela**: `Collection rules` (hoje: estado honesto).
- **Precisa**: ler e gravar quais procedências entram, o que vira candidato e os limiares (duplicata, qualidade).
- **Contrato proposto**: `CollectionRules` em `train-store::config` (`config.json`, campo novo `collection`, com
  `#[serde(default)]` para não quebrar arquivos antigos): `include: { user, agent, tool_local: bool, external: bool }`,
  `candidates: { approved_tool_calls: bool, edited_answers: bool, approvals_and_refusals: bool }`,
  `thresholds: { duplicate: f32, quality: f32 }`. Padrões: `external = false`.
- **Regras**: ligar `external` exige a ação explícita da pessoa (a tela mostra o aviso de risco do desenho) e grava um
  registro de auditoria (P3); nada que não seja a pessoa pode ligá-lo (nem agente, nem importação).
- **Quem aplica**: o extrator de candidatos (P4). Sem ele a regra é só configuração; a tela deve dizer isso.
- **Teste**: `Config` ida e volta; arquivo antigo sem o campo carrega com os padrões; `external` nunca vira `true`
  por `Default`.

## P3. Trilha de auditoria de consentimentos (Consentimentos; Consentimento de treino)

- **Tela**: `Consents` (hoje: "Nenhum consentimento registrado ainda", verdadeiro porque não há treino).
- **Precisa**: registrar e listar cada autorização ou recusa (treino, rede, licença, promoção, inclusão de conteúdo
  de fora).
- **Contrato proposto**: migração 6 em `schema.rs`: `consents(id INTEGER PRIMARY KEY, ts_ns INTEGER NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('train','network','license','promotion','external_rule')), decision TEXT NOT NULL
  CHECK(decision IN ('granted','denied')), subject TEXT NOT NULL, dataset_version INTEGER, detail TEXT,
  actor TEXT NOT NULL CHECK(length(trim(actor)) > 0))`, com gatilhos que **proíbem UPDATE e DELETE** (trilha só
  acrescenta). `Store::record_consent(&PersonConsent)`, onde `PersonConsent` só se constrói por
  `PersonConsent::explicit(...)` em `train-core` (como `PersonApproval`), e `Store::list_consents(limit, before)`.
- **Regras**: o texto do item nunca entra no registro; `detail` é o que a tela mostra (ex.: "licença LFM3 v1").
  Exportar a trilha segue a regra da pasta de saída.
- **Teste**: gravar e ler; UPDATE/DELETE falham; `actor` vazio falha.

## P4. Candidatos da Fila (Fila de aprovação; Fila · conteúdo de fora; Rastro · "usar como candidato")

- **Tela**: `Approval queue` (hoje lê o que já está em `dataset_items`; nada produz candidatos).
- **Precisa**: (a) criar candidatos a partir de rastros; (b) limpar (scrub) sob demanda; (c) aprovar/rejeitar.
- **Contrato proposto**:
  (a) `train-store::curate::propose(trace_id, rules: &CollectionRules) -> Result<Vec<Item<Candidate>>>`, que herda
  `provenance` e `taint` do rastro (união com os filhos) e respeita `rules.include`;
  (b) `Store::scrub_pending(version_id, &dyn Scrubber)` e uma pré-visualização pura
  `preview_scrub(&Item<Candidate>, &dyn Scrubber) -> ScrubPreview` (lado a lado "original × limpo" sem gravar);
  (c) `Store::approve(version_id, item_id, PersonApproval, TaintDecision)` e `reject(...)`: o app precisa de uma
  conexão de escrita só para estas ações, através de um processo que valide a `PersonApproval` (o daemon, não o
  app).
- **Regras (não negociáveis, já no tipo)**: item com taint **nunca** em lote e **nunca** confirmado por agente: a
  API de lote recusa itens `is_tainted()`; `approve` exige `TaintDecision` explícita por item. O aprovado nunca
  é gravado por conta própria.
- **Teste**: item externo recusado no lote e aceito no individual com decisão; falha do scrubber vira
  "falha da limpeza" (estado do desenho) e o item continua candidato.

## P5. Prompts (Prompts)

- **Tela**: `Prompts` (hoje lista os nomes e versões vistos nas observações; o registro está vazio).
- **Precisa**: versões do prompt de sistema e das listas de ferramentas, rótulos e comparação entre versões.
- **Feito**: a ingestão grava em `prompts` o texto que vem no evento `kalango.prompt.body` (INGEST §3) de uma chamada
  terminada, no modo `content` e sem segredo, depois da limpeza de dados pessoais no texto inteiro (acima de 64 KiB é recusado). "Nova versão" guarda um **rascunho da
  pessoa** (`Store::save_prompt_version`): o agente não lê esta tabela, e "em uso" continua sendo o que ele informou. Se o
  agente informar uma versão com o número de um rascunho, o rascunho passa para o próximo número livre.
- **Regras**: o texto do agente sai com o último rastro com conteúdo que o usou; o rascunho da pessoa fica.
- **Falta**: o `kalango-agente` ainda não manda `kalango.prompt.name`, `.version` nem o evento com o texto. Até mandar, a
  página só tem o que a pessoa escrever. Também não há como levar um rascunho para o agente por aqui.

## P6. Itens menores

- **Excluir conjunto** (diálogo): `Store::delete_dataset(id, PersonApproval)`; recusa conjunto selado.
- **Resumo de conjuntos em uma consulta**: o app já faz em SQL só de leitura (`data::load_curation`); se o esquema
  mudar, mover para `train-store::query`.
