//! Curation end to end on a temporary store, with invented traces in the agent's real OTLP shape (`kalango-agente`
//! `traces.rs`): ingest → candidates → scrub → queue → person → splits → frozen eval → contamination → export.

use serde_json::{json, Value};
use train_core::privacy::*;
use train_core::{DatasetKind, ObsKind, Score, ScoreSource, ScoreValue};
use train_curate::convert::Format;
use train_curate::pipeline::{curate, Options};
use train_curate::queue::{self, BatchFilter, QueueError};
use train_curate::{split, PiiScrubber};
use train_ingest::otlp::*;
use train_store::{Store, TraceDetail, TraceFilter};

fn tid(n: u8) -> Vec<u8> {
    let mut b = vec![0u8; 16];
    b[0] = n;
    b[15] = 7;
    b
}
fn sid(t: u8, n: u8) -> Vec<u8> {
    let mut b = vec![0u8; 8];
    b[0] = n;
    b[1] = t;
    b[7] = 7;
    b
}

fn span(t: u8, id: u8, parent: Option<u8>, name: &str, start: u64, attrs: Vec<KeyValue>, events: Vec<SpanEvent>) -> Span {
    Span {
        trace_id: tid(t),
        span_id: sid(t, id),
        parent_span_id: parent.map(|p| sid(t, p)).unwrap_or_default(),
        name: name.into(),
        kind: 1,
        start_time_unix_nano: start,
        end_time_unix_nano: start + 400,
        attributes: attrs,
        events,
        status: None,
    }
}

fn ev(name: &str, attrs: Vec<KeyValue>) -> SpanEvent {
    SpanEvent { time_unix_nano: 1, name: name.into(), attributes: attrs }
}

fn msg(role: &str, content: &str, prov: &str) -> SpanEvent {
    ev(
        &format!("gen_ai.{role}.message"),
        vec![kv_str("role", role), kv_str("content", content), kv_str("kalango.provenance", prov)],
    )
}

/// A name and steps that differ from trace to trace (invented): deterministic, so the tests are repeatable.
fn plan(t: u8) -> (String, Vec<String>) {
    const VERBS: [&str; 8] = ["Abrir", "Fechar", "Silenciar", "Organizar", "Copiar", "Limpar", "Mostrar", "Arquivar"];
    const THINGS: [&str; 11] = [
        "a agenda da semana",
        "o leitor de livros",
        "as fotos da viagem",
        "o terminal de comandos",
        "a playlist de estudo",
        "os mapas sem internet",
        "o caderno de receitas",
        "as notificações do celular",
        "a pasta de planilhas",
        "o painel de energia",
        "a lista de tarefas pendentes",
    ];
    let i = t as usize;
    let steps = (0..2 + i % 3)
        // (the trace's number in every step: with this small vocabulary, two traces would otherwise share 13-word runs,
        // which the contamination check rightly treats as the same text)
        .map(|k| format!("{} {} da lista {t}", VERBS[(i * 3 + k * 5) % VERBS.len()], THINGS[(i * 7 + k * 4) % THINGS.len()]))
        .collect();
    (format!("Rotina {} {}", THINGS[i % THINGS.len()].split(' ').next_back().unwrap_or(""), t), steps)
}

const SYSTEM: &str = "Você é o assistente do KalangoOS. Responda em português do Brasil e use as ferramentas quando o pedido pedir uma ação no sistema.";

/// One turn: the person asks for a flow; the model calls `fluxos__planejar`; the tool runs (approval given or
/// denied); the model answers. `extra` is mixed into the request (an e-mail, to see it scrubbed).
fn turn(t: u8, session: &str, request: &str, approval: &str, signal: Option<&str>) -> ExportTraceServiceRequest {
    let start = 1_000_000_000 * t as u64;
    let call_id = format!("call_{:016x}", t as u64 + 0xabc0);
    let (name, steps) = plan(t);
    let args = json!({"nome": name, "passos": steps}).to_string();
    let call_msg = json!({"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "fluxos__planejar", "arguments": args}}]});
    let mut root_attrs = vec![
        kv_str("kalango.session.id", session),
        kv_str("kalango.agent.id", "agente"),
        kv_str("kalango.provenance", "user"),
    ];
    if let Some(s) = signal {
        root_attrs.push(kv_str("kalango.user.signal", s));
    }
    let chat_attrs = || {
        vec![
            kv_str("gen_ai.operation.name", "chat"),
            kv_str("gen_ai.request.model", "lfm3-1.7b"),
            kv_int("gen_ai.usage.input_tokens", 100),
            kv_int("gen_ai.usage.output_tokens", 20),
        ]
    };
    let first = span(
        t,
        2,
        Some(1),
        "chat lfm3",
        start + 10,
        chat_attrs(),
        vec![
            msg("system", SYSTEM, "agent"),
            msg("user", request, "user"),
            ev(
                "gen_ai.choice",
                vec![
                    kv_int("index", 0),
                    kv_str("finish_reason", "tool_calls"),
                    kv_str("message", &call_msg.to_string()),
                    kv_str("kalango.provenance", "agent"),
                ],
            ),
        ],
    );
    let tool = span(
        t,
        3,
        Some(1),
        "execute_tool fluxos__planejar",
        start + 500,
        vec![
            kv_str("gen_ai.operation.name", "execute_tool"),
            kv_str("kalango.tool.name", "fluxos__planejar"),
            kv_str("gen_ai.tool.call.id", &call_id),
            kv_str("kalango.tool.level", "usuario"),
            kv_bool("kalango.tool.read_only", false),
            kv_str("kalango.approval", approval),
            kv_str("kalango.provenance", "tool_local"),
        ],
        vec![],
    );
    let assistant_hist = json!({"content": "", "tool_calls": call_msg["tool_calls"]}).to_string();
    let second = span(
        t,
        4,
        Some(1),
        "chat lfm3",
        start + 1000,
        chat_attrs(),
        vec![
            msg("system", SYSTEM, "agent"),
            msg("user", request, "user"),
            msg("assistant", &assistant_hist, "agent"),
            ev(
                "gen_ai.tool.message",
                vec![
                    kv_str("role", "tool"),
                    kv_str("content", "{\"ok\": true, \"passos\": 2}"),
                    kv_str("kalango.tool.call.id", &call_id),
                    kv_str("kalango.provenance", "tool_local"),
                ],
            ),
            ev(
                "gen_ai.choice",
                vec![
                    kv_int("index", 0),
                    kv_str("finish_reason", "stop"),
                    kv_str("message", &json!({"role": "assistant", "content": format!("Criei o fluxo \"{name}\" com {} passos.", steps.len())}).to_string()),
                    kv_str("kalango.provenance", "agent"),
                ],
            ),
        ],
    );
    let root = span(t, 1, None, "kalango.turn", start, root_attrs, vec![]);
    ExportTraceServiceRequest {
        resource_spans: vec![ResourceSpans {
            resource: Some(Resource {
                attributes: vec![
                    kv_str("service.name", "kalango-agente"),
                    kv_int("kalango.schema_version", 1),
                    kv_str("kalango.privacy.mode", "content"),
                ],
            }),
            scope_spans: vec![ScopeSpans { spans: vec![root, first, tool, second] }],
        }],
    }
}

fn store() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let s = Store::open(&d.path().join("train")).unwrap();
    (d, s)
}

fn ingest(s: &mut Store, req: &ExportTraceServiceRequest) {
    let n = train_ingest::normalize(req, &Default::default());
    s.ingest(&n.items, &n.scores).unwrap();
}

fn catalog() -> Vec<Value> {
    vec![json!({"type":"function","function":{"name":"fluxos__planejar","description":"Cria um fluxo.","parameters":{"type":"object","properties":{"nome":{"type":"string"},"passos":{"type":"array","items":{"type":"string"}}},"required":["nome","passos"]}}})]
}

fn person() -> PersonApproval {
    PersonApproval::for_tests("pessoa-teste", 42, ApprovalOrigin::InteractiveCli).unwrap()
}

fn all_rows_text(s: &Store, version: i64) -> String {
    s.item_records(version, None).unwrap().iter().map(|r| serde_json::to_string(r).unwrap()).collect::<Vec<_>>().join("\n")
}

#[test]
fn an_injected_email_never_reaches_the_queue_and_only_approved_items_are_exported() {
    let (d, mut s) = store();
    ingest(&mut s, &turn(1, "s-a", "Crie um fluxo de manhã e mande o resumo para fulano.teste@exemplo.com, CPF 529.982.247-25", "approved", Some("approve")));
    ingest(&mut s, &turn(2, "s-b", "Crie um fluxo para a noite que abre a agenda e o e-mail", "approved", None));
    // denied tool: no SFT (but a KTO negative)
    ingest(&mut s, &turn(3, "s-c", "Crie um fluxo que abre tudo de uma vez e roda sem parar", "denied", None));
    // undone by the person: no SFT
    ingest(&mut s, &turn(4, "s-d", "Crie um fluxo qualquer com dois passos de teste", "approved", Some("undo")));

    let sft = s.create_dataset("uso-proprio", DatasetKind::Sft, None).unwrap();
    let sft_v = s.latest_version(sft.id).unwrap().id;
    let kto = s.create_dataset("aprovacoes", DatasetKind::Kto, None).unwrap();
    let kto_v = s.latest_version(kto.id).unwrap().id;
    let scrubber = PiiScrubber::new();
    let mut opts = Options { catalog: catalog(), ..Default::default() };
    // (approvals and refusals as KTO examples: off by default, the person turns it on in the rules)
    opts.rules.candidates.approvals_and_refusals = true;
    let rep = curate(&mut s, sft_v, Some(kto_v), &scrubber, &opts).unwrap();
    assert_eq!(rep.traces, 4, "{rep:?}");
    assert!(rep.redactions >= 2, "{rep:?}");
    assert_eq!(rep.skipped.get("desfeito"), Some(&1), "{rep:?}");
    assert_eq!(rep.skipped.get("ferramenta_negada"), Some(&1), "{rep:?}");

    // the queue: 2 SFT items, scrubbed, never with the e-mail or the CPF
    let pending = queue::pending(&s, sft_v).unwrap();
    assert_eq!(pending.len(), 2, "{pending:?}");
    let raw = all_rows_text(&s, sft_v) + &all_rows_text(&s, kto_v);
    assert!(!raw.contains("exemplo.com") && !raw.contains("529.982.247-25"), "{raw}");
    assert!(raw.contains("<EMAIL_1>") && raw.contains("<CPF_1>"));
    // nothing is approved by the pipeline
    assert!(s.item_records(sft_v, Some(ItemStatus::Approved)).unwrap().is_empty());
    // KTO: the approved call (trace 1, 2, 4) and the denied one (trace 3)
    let kto_items = s.item_records(kto_v, None).unwrap();
    let labels: Vec<(String, Value, ItemStatus)> =
        kto_items.iter().map(|r| (r.id.clone(), r.metadata["label"].clone(), r.status)).collect();
    assert_eq!(kto_items.iter().filter(|r| r.metadata["label"] == json!(false)).count(), 1, "{labels:?} {rep:?}");

    // a second run makes no new candidates
    let again = curate(&mut s, sft_v, Some(kto_v), &scrubber, &opts).unwrap();
    assert_eq!(again.queued, 0, "{again:?}");
    assert!(again.already_present >= 2);

    // export with nothing approved refuses
    let out = d.path().join("saida");
    std::fs::create_dir(&out).unwrap();
    std::fs::set_permissions(&out, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
    split::assign(&mut s, sft_v, split::Fractions { validation: 0.0, eval: 0.0 }).unwrap();
    assert!(train_curate::export::export(&s, sft_v, Format::Sft, &out).is_err());

    // the person approves both; then the export carries only them, in the LFM3 form
    for e in &pending {
        queue::approve(&mut s, &e.record.id, person(), TaintDecision::Exclude).unwrap();
    }
    let rep = train_curate::export::export(&s, sft_v, Format::Sft, &out).unwrap();
    assert_eq!(rep.train, 2, "{rep:?}");
    let text = std::fs::read_to_string(out.join("train.jsonl")).unwrap();
    assert!(!text.contains("exemplo.com"));
    for line in text.lines() {
        let v: Value = serde_json::from_str(line).unwrap();
        let msgs = v["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert!(msgs.iter().any(|m| m["tool_calls"][0]["function"]["arguments"].is_string()));
        assert!(msgs.iter().any(|m| m["role"] == "tool"));
        assert_eq!(v["tools"][0]["function"]["name"], "fluxos__planejar");
    }
    use std::os::unix::fs::MetadataExt;
    assert_eq!(std::fs::metadata(out.join("train.jsonl")).unwrap().mode() & 0o777, 0o600);
    // the card says which dataset and version the files came from (a training run keeps it), and holds no content
    let card: train_curate::export::ExportCard =
        serde_json::from_str(&std::fs::read_to_string(out.join(train_curate::export::CARD_FILE)).unwrap()).unwrap();
    let version_n = s.versions_by_id(sft_v).unwrap().unwrap().n;
    assert_eq!((card.version_id, card.version, card.train, card.kind.as_str()), (sft_v, version_n, 2, "sft"));
    assert!(!card.dataset.is_empty());
    // where the items came from, as hashes: an item withdrawn later still counts for what a model trained on
    assert!(!card.origins.is_empty() && card.origins.iter().all(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit())), "{:?}", card.origins);
    assert_eq!(std::fs::metadata(out.join(train_curate::export::CARD_FILE)).unwrap().mode() & 0o777, 0o600);
}


#[test]
fn edit_makes_a_dpo_pair_batch_needs_a_sample_and_tainted_items_wait() {
    let (_d, mut s) = store();
    for t in 1..=8u8 {
        ingest(&mut s, &turn(t, &format!("s-{t}"), &format!("Crie o fluxo número {t} com agenda e e-mail"), "approved", None));
    }
    let sft = s.create_dataset("u", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(sft.id).unwrap().id;
    let dpo = s.create_dataset("p", DatasetKind::Dpo, None).unwrap();
    let dv = s.latest_version(dpo.id).unwrap().id;
    let scrubber = PiiScrubber::new();
    let mut opts = Options { catalog: catalog(), ..Default::default() };
    opts.rules.thresholds.duplicate = 1.0; // exact duplicates only: these turns are deliberately alike
    curate(&mut s, v, None, &scrubber, &opts).unwrap();
    let pending = queue::pending(&s, v).unwrap();
    assert_eq!(pending.len(), 8);

    // edit: the answer changes, the new text is scrubbed, a DPO pair appears in the other version
    let first = &pending[0].record;
    let content = ItemContent {
        input: first.input.clone(),
        expected_output: Some(json!({"role":"assistant","content":"Pronto: o fluxo foi criado. Dúvidas? escreva para suporte.teste@exemplo.com"}).to_string()),
        metadata: first.metadata.clone(),
    };
    let pair = queue::edit(&mut s, &first.id, content, &scrubber, Some(dv)).unwrap().unwrap();
    let (_, edited) = s.item_record(&first.id).unwrap().unwrap();
    assert_eq!(edited.status, ItemStatus::Scrubbed);
    assert!(edited.expected_output.unwrap().contains("<EMAIL_1>"));
    let (_, p) = s.item_record(&pair).unwrap().unwrap();
    assert_eq!(p.metadata["kind"], "dpo");
    assert!(p.metadata["rejected"].as_str().unwrap().contains("Criei o fluxo"), "{}", p.metadata);
    // a second edit: the pair takes the new answer and keeps what the model proposed
    let proposed = p.metadata["rejected"].clone();
    let again = ItemContent {
        input: first.input.clone(),
        expected_output: Some(json!({"role":"assistant","content":"Fluxo criado e ligado."}).to_string()),
        metadata: first.metadata.clone(),
    };
    assert_eq!(queue::edit(&mut s, &first.id, again, &scrubber, Some(dv)).unwrap().as_ref(), Some(&pair));
    let (_, p) = s.item_record(&pair).unwrap().unwrap();
    assert_eq!(p.metadata["rejected"], proposed);
    assert!(p.expected_output.unwrap().contains("Fluxo criado e ligado."));

    // batch: no filter → refused; filter without opening the sample → refused; after the sample → approved
    let f = BatchFilter { description: String::new(), ..Default::default() };
    assert!(matches!(queue::approve_batch(&mut s, v, &f, &[], &PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap()), Err(QueueError::NoFilter)));
    let f = BatchFilter { description: "todos os fluxos com qualidade ≥ 0,5".into(), min_quality: 0.5, kind: Some("sft".into()) };
    assert!(matches!(
        queue::approve_batch(&mut s, v, &f, &[], &PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap()),
        Err(QueueError::SampleNotReviewed { needed: 8, seen: 0 })
    ));
    let opened: Vec<String> = queue::pending(&s, v).unwrap().iter().map(|e| e.record.id.clone()).collect();
    let n = queue::approve_batch(&mut s, v, &f, &opened, &PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap()).unwrap();
    assert_eq!(n, 8);
    // an approved item cannot be rejected or edited any more
    assert!(matches!(queue::reject(&mut s, &first.id, "mudei de ideia"), Err(QueueError::NotWaiting(..))));
}

#[test]
fn frozen_eval_is_sealed_and_training_never_sees_it_or_its_neighbours() {
    let (_d, mut s) = store();
    for t in 1..=30u8 {
        let (name, steps) = plan(t);
        let request = format!("Monte a rotina {name}: {}", steps.join(", ").to_lowercase());
        ingest(&mut s, &turn(t, &format!("sessao-{t}"), &request, "approved", None));
    }
    let sft = s.create_dataset("u", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(sft.id).unwrap().id;
    let scrubber = PiiScrubber::new();
    let mut opts = Options { catalog: catalog(), ..Default::default() };
    opts.rules.thresholds.duplicate = 1.0;
    curate(&mut s, v, None, &scrubber, &opts).unwrap();
    for e in queue::pending(&s, v).unwrap() {
        queue::approve(&mut s, &e.record.id, person(), TaintDecision::Exclude).unwrap();
    }
    let (tr, va, ev) = split::assign(&mut s, v, split::Fractions { validation: 0.2, eval: 0.3 }).unwrap();
    assert_eq!(tr + va + ev, 30);
    assert!(ev > 0 && tr > 0, "{tr} {va} {ev}");
    // splitting again moves nothing
    assert_eq!(split::assign(&mut s, v, split::Fractions { validation: 0.2, eval: 0.3 }).unwrap(), (tr, va, ev));

    let frozen = split::freeze_eval(&mut s, v, "avaliacao-uso-proprio").unwrap();
    assert_eq!(frozen.items, ev);
    assert!(split::verify_sealed(&s, frozen.version_id, &frozen.content_hash).unwrap());
    // sealed: no edit, no insert, no split change, no delete
    let any = s.item_records(frozen.version_id, None).unwrap().remove(0);
    assert!(s.set_split(&any.id, Some("train")).is_err());
    let it = Item::<Approved>::from_record(any.clone()).unwrap();
    assert!(s.save_approved(frozen.version_id, &it.copy_as("intruso", None)).is_err());
    // freezing again is a new version, never a change of the sealed one
    let again = split::freeze_eval(&mut s, v, "avaliacao-uso-proprio").unwrap();
    assert_eq!(again.version_n, frozen.version_n + 1);
    assert_eq!(again.content_hash.len(), 64);

    // a training item planted with the text of an eval item (same session as well) is held back
    let (train, validation, report) = train_curate::export::training_items(&s, v).unwrap();
    assert_eq!(train.len() + validation.len(), tr + va, "{:?}", report.contaminated);
    assert_eq!(report.eval, ev);
    assert!(report.contaminated.is_empty(), "{:?}", report.contaminated);
    // now copy an eval item's text into a new training item of another session
    let eval_rec = any;
    let leaked = ItemContent { input: eval_rec.input.clone(), expected_output: eval_rec.expected_output.clone(), metadata: json!({"kind":"sft","session_id":"outra"}) };
    let meta = ItemMeta { id: "vazado".into(), source_trace: None, source_obs: None, provenance: train_core::Provenance::User, taint: train_core::Taint::NONE, split: Some("train".into()) };
    let a = Item::<Candidate>::new(meta, leaked).scrub(&scrubber, 1).unwrap().approve(person(), TaintDecision::Exclude).unwrap();
    s.save_approved(v, &a).unwrap();
    let (_, _, report) = train_curate::export::training_items(&s, v).unwrap();
    assert_eq!(report.contaminated.len(), 1, "{:?}", report.contaminated);
    assert_eq!(report.contaminated[0].item, "vazado");
    // and a sealed version is never a training source
    assert!(train_curate::export::training_items(&s, frozen.version_id).is_err());
}

#[test]
fn outside_content_is_excluded_by_default_and_needs_the_explicit_decision() {
    let (_d, mut s) = store();
    let mut req = turn(1, "s-web", "Resuma esta página e crie um fluxo", "approved", None);
    // a pasted web page in the request
    let root = &mut req.resource_spans[0].scope_spans[0].spans[0];
    root.attributes.retain(|kv| kv.key != "kalango.provenance");
    root.attributes.push(kv_str("kalango.provenance", "external:web"));
    ingest(&mut s, &req);
    let sft = s.create_dataset("u", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(sft.id).unwrap().id;
    let scrubber = PiiScrubber::new();
    let rep = curate(&mut s, v, None, &scrubber, &Options { catalog: catalog(), ..Default::default() }).unwrap();
    assert_eq!(rep.queued, 0, "{rep:?}");
    assert_eq!(rep.skipped.get("regra:external"), Some(&1), "{rep:?}");
    // with the rule turned on by the person, it enters the queue, marked; approving it needs the explicit decision
    let mut opts = Options { catalog: catalog(), ..Default::default() };
    opts.rules.set_external(true, &person());
    curate(&mut s, v, None, &scrubber, &opts).unwrap();
    let pending = queue::pending(&s, v).unwrap();
    assert_eq!(pending.len(), 1);
    assert!(pending[0].tainted);
    let id = pending[0].record.id.clone();
    // the review shows what it was made from, outside content too
    let trace = pending[0].record.source_trace.unwrap();
    assert!(train_curate::pipeline::original(&s, &id, trace).unwrap().is_some());
    assert!(matches!(queue::approve(&mut s, &id, person(), TaintDecision::Exclude), Err(QueueError::Approve(ApproveError::Tainted))));
    // and a batch never takes it
    let f = BatchFilter { description: "tudo".into(), ..Default::default() };
    assert_eq!(queue::approve_batch(&mut s, v, &f, &[], &PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap()).unwrap(), 0);
    queue::approve(&mut s, &id, person(), TaintDecision::IncludeExplicitly).unwrap();
}

/// The cleaning breaks on one candidate: the others go on to the queue, that one does not, and the report counts it.
#[test]
fn a_candidate_that_breaks_the_scrubber_is_left_out_and_counted() {
    use train_curate::pipeline::{curate_with, scrub_candidate};
    let (_d, mut s) = store();
    for t in 1..=3u8 {
        let (name, steps) = plan(t);
        let request = format!("Monte a rotina {name}: {}", steps.join(", ").to_lowercase());
        ingest(&mut s, &turn(t, &format!("sessao-{t}"), &request, "approved", None));
    }
    let ds = s.create_dataset("u", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(ds.id).unwrap().id;
    let mut opts = Options { catalog: catalog(), ..Default::default() };
    opts.rules.thresholds.duplicate = 1.0;
    let scrubber = PiiScrubber::new();
    let n = std::cell::Cell::new(0);
    let clean = |c: Item<Candidate>| {
        n.set(n.get() + 1);
        assert_ne!(n.get(), 2, "de propósito");
        scrub_candidate(c, &scrubber)
    };
    let r = curate_with(&mut s, v, None, &clean, &opts).unwrap();
    assert_eq!((r.candidates, r.queued), (3, 2), "{r:?}");
    assert_eq!(r.skipped.get("limpeza_falhou"), Some(&1));
    // its mark is there, without the text: it cannot be approved, a batch does not take it, and it can be tried again
    let broken: Vec<_> = s.item_records(v, Some(ItemStatus::Candidate)).unwrap();
    assert_eq!((broken.len(), broken[0].input.as_str(), &broken[0].expected_output), (1, "", &None));
    let id = broken[0].id.clone();
    assert!(matches!(queue::approve(&mut s, &id, person(), TaintDecision::Exclude), Err(QueueError::NotWaiting(..))));
    let rules = opts.rules.clone();
    let breaks = |_: Item<Candidate>| -> Item<Scrubbed> { panic!("de propósito") };
    assert!(!train_curate::pipeline::retry_failed(&mut s, &id, &rules, &breaks).unwrap());
    let fixed = |c: Item<Candidate>| scrub_candidate(c, &scrubber);
    assert!(train_curate::pipeline::retry_failed(&mut s, &id, &rules, &fixed).unwrap());
    let (_, r) = s.item_record(&id).unwrap().unwrap();
    assert!(r.status == ItemStatus::Scrubbed && !r.input.is_empty());
    assert!(train_curate::pipeline::retry_failed(&mut s, &id, &rules, &fixed).is_err(), "it is not broken any more");
}

/// An approval taken back leaves the item as it was before it; a dataset is deleted whole, a frozen one never.
#[test]
fn an_approval_is_taken_back_and_a_dataset_is_deleted() {
    let (_d, mut s) = store();
    let (name, steps) = plan(1);
    ingest(&mut s, &turn(1, "sessao-1", &format!("Monte a rotina {name}: {}", steps.join(", ").to_lowercase()), "approved", None));
    let ds = s.create_dataset("u", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(ds.id).unwrap().id;
    let scrubber = PiiScrubber::new();
    curate(&mut s, v, None, &scrubber, &Options { catalog: catalog(), ..Default::default() }).unwrap();
    let before = queue::pending(&s, v).unwrap()[0].record.clone();
    assert!(s.take_back(&before.id).is_err(), "nothing was approved");
    queue::approve(&mut s, &before.id, person(), TaintDecision::Exclude).unwrap();
    s.take_back(&before.id).unwrap();
    assert_eq!(s.item_record(&before.id).unwrap().unwrap().1, before);
    queue::approve(&mut s, &before.id, person(), TaintDecision::Exclude).unwrap();
    let frozen = s.create_dataset("congelada", DatasetKind::Eval, None).unwrap();
    let fv = s.latest_version(frozen.id).unwrap().id;
    let copy = s.approved_items(v).unwrap()[0].copy_as("copia", None);
    s.freeze_version(fv, &[copy]).unwrap();
    assert!(s.take_back("copia").is_err());
    assert!(s.delete_dataset("congelada").is_err());
    assert_eq!(s.approved_items(fv).unwrap().len(), 1);
    assert_eq!(s.delete_dataset("u").unwrap(), 1);
    assert!(s.dataset_by_name("u").unwrap().is_none() && s.item_record(&before.id).unwrap().is_none());
    assert!(s.delete_dataset("u").is_err());
}

/// Items of the frozen set and of the training version leave because their turn had a secret: the counts are of what
/// remains, the sealed version is not whole any more, and nothing trains on it.
#[test]
fn a_frozen_set_that_lost_items_to_a_secret_says_so() {
    let (d, mut s) = store();
    for t in 1..=30u8 {
        let (name, steps) = plan(t);
        let request = format!("Monte a rotina {name}: {}", steps.join(", ").to_lowercase());
        ingest(&mut s, &turn(t, &format!("sessao-{t}"), &request, "approved", None));
    }
    let ds = s.create_dataset("u", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(ds.id).unwrap().id;
    let mut opts = Options { catalog: catalog(), ..Default::default() };
    opts.rules.thresholds.duplicate = 1.0;
    curate(&mut s, v, None, &PiiScrubber::new(), &opts).unwrap();
    for e in queue::pending(&s, v).unwrap() {
        queue::approve(&mut s, &e.record.id, person(), TaintDecision::Exclude).unwrap();
    }
    split::assign(&mut s, v, split::Fractions { validation: 0.2, eval: 0.3 }).unwrap();
    let frozen = split::freeze_eval(&mut s, v, "avaliacao").unwrap();
    let before = train_curate::export::training_items(&s, v).unwrap().2;
    assert_eq!((before.withheld, before.frozen_withheld), (0, 0));

    let hit = s.item_records(frozen.version_id, None).unwrap().remove(0).source_trace.unwrap();
    let mut o = train_core::Observation::new(
        hit,
        train_core::SpanId::from_slice(&[99; 8]).unwrap(),
        train_core::ObsKind::Span,
        "s",
    );
    o.metadata = json!({"secret_in_context": true});
    s.ingest(&[train_store::IngestObs { obs: o, root: None }], &[]).unwrap();

    assert_eq!(s.item_records(frozen.version_id, None).unwrap().len(), frozen.items - 1);
    assert!(!split::verify_sealed(&s, frozen.version_id, &frozen.content_hash).unwrap());
    let after = train_curate::export::training_items(&s, v).unwrap().2;
    assert_eq!((after.withheld, after.frozen_withheld, after.eval), (1, 1, before.eval - 1));
    let e = train_curate::export::export(&s, frozen.version_id, Format::Sft, d.path()).unwrap_err().to_string();
    assert!(e.contains("não está completa: 1 itens"), "{e}");
}

/// What curation makes of a turn: how many good examples, and the labels of the decisions on tool calls.
fn made_of(d: &TraceDetail) -> (usize, Vec<Value>) {
    let mut rules = train_store::rules::CollectionRules::default();
    rules.candidates.approvals_and_refusals = true;
    let x = train_curate::candidates::extract(d, &rules, &catalog());
    let labels = x.kto.iter().map(|i| i.to_record().metadata["label"].clone()).collect();
    (x.sft.len(), labels)
}

fn only_trace(s: &Store) -> TraceDetail {
    let rows = s.list_traces(&TraceFilter::default(), 9, None).unwrap().rows;
    assert_eq!(rows.len(), 1);
    s.get_trace(&rows[0].id.to_hex()).unwrap().unwrap()
}

/// Any source can make curation stricter, only the receiver's own signal can make it looser.
#[test]
fn a_no_survives_an_export_and_an_import_and_a_yes_does_not() {
    use train_curate::candidates::Signals;
    use train_store::interop::{ExportOptions, Format, ImportOptions, ImportTrust};
    for (tool, signal, good, label) in [
        ("approved", Some("approve"), 1, true),
        ("approved", Some("thumbs_up"), 1, true),
        ("approved", Some("undo"), 0, true),
        ("approved", Some("thumbs_down"), 0, true),
        ("approved", Some("deny"), 0, true),
        ("denied", None, 0, false),
    ] {
        let (_d, mut s) = store();
        ingest(&mut s, &turn(1, "s-a", "Crie um fluxo para a noite", tool, signal));
        let before = only_trace(&s);
        assert_eq!(made_of(&before), (good, vec![json!(label)]), "{tool} {signal:?}");
        for fmt in [Format::Jsonl, Format::Langfuse] {
            let mut file = Vec::new();
            s.export_to(fmt, &ExportOptions { include_content: true, ..Default::default() }, &mut file).unwrap();
            let (_d2, mut other) = store();
            other.import_bytes(&file, &ImportOptions { trust: ImportTrust::AsOwn }).unwrap();
            let after = only_trace(&other);
            assert!(!after.scores.is_empty() && after.scores.iter().all(|x| x.source == ScoreSource::Imported));
            // a yes of the file approves nothing; a no still counts
            let labels = if label { vec![] } else { vec![json!(false)] };
            assert_eq!(made_of(&after), (good, labels), "{fmt:?} {tool} {signal:?}");
            let (was, now) = (Signals::of(&before), Signals::of(&after));
            assert_eq!(now.approval, was.approval.filter(|yes| !yes));
            assert_eq!(now.thumbs, was.thumbs.filter(|yes| !yes));
            assert_eq!(now.undo, was.undo);
        }
    }
}

#[test]
fn when_two_sources_disagree_the_no_wins() {
    let (_d, mut s) = store();
    ingest(&mut s, &turn(1, "s-a", "Crie um fluxo para a noite", "approved", Some("approve")));
    let d = only_trace(&s);
    assert_eq!(made_of(&d), (1, vec![json!(true)]));
    let tool = d.observations.iter().find(|o| o.kind == ObsKind::Tool).map(|o| o.id);
    // with one more score, read before and after the others
    let with = |name: &str, value: ScoreValue, source, observation_id| {
        let extra = Score {
            id: "outra".into(),
            trace_id: d.trace.id,
            observation_id,
            name: name.into(),
            value,
            source,
            comment: None,
            ts_ns: 9,
        };
        [0, d.scores.len()].map(|at| {
            let mut d = d.clone();
            d.scores.insert(at, extra.clone());
            made_of(&d)
        })
    };
    let twice = |good: usize, label: bool| [(good, vec![json!(label)]), (good, vec![json!(label)])];
    for src in [
        ScoreSource::Imported,
        ScoreSource::Api,
        ScoreSource::Annotation,
        ScoreSource::Eval,
        ScoreSource::Signal,
    ] {
        for (name, no) in [("approval", false), ("thumbs", false), ("undo", true)] {
            for v in [
                ScoreValue::Bool(no),
                ScoreValue::Num(f64::from(u8::from(no))),
                ScoreValue::Cat("sei lá".into()),
            ] {
                assert_eq!(with(name, v.clone(), src, None), twice(0, true), "{name} {v:?} {src:?}");
            }
            assert_eq!(with(name, ScoreValue::Bool(!no), src, None), twice(1, true), "{name} {src:?}");
        }
        assert_eq!(with("tool_approval", ScoreValue::Bool(false), src, tool), twice(0, false), "{src:?}");
    }
}

/// A span outside the turn (its parent never arrived) gives no candidate.
#[test]
fn curation_reads_only_what_is_of_the_turn() {
    let sources = |orphan: Option<usize>| {
        let (_d, mut s) = store();
        let mut req = turn(1, "sessao-1", "Monte a rotina zqxescondido", "approved", None);
        if let Some(n) = orphan {
            req.resource_spans[0].scope_spans[0].spans[n].parent_span_id = sid(1, 77);
        }
        ingest(&mut s, &req);
        s.advance_run_clock(std::time::Duration::from_secs(301));
        s.sweep_open().unwrap();
        let spans = only_trace(&s).observations;
        assert_eq!(spans.iter().filter(|o| o.input.is_some()).count(), if orphan.is_some() { 1 } else { 2 });
        let ds = s.create_dataset("u", DatasetKind::Sft, None).unwrap();
        let v = s.latest_version(ds.id).unwrap().id;
        curate(&mut s, v, None, &PiiScrubber::new(), &Options { catalog: catalog(), ..Default::default() }).unwrap();
        s.item_records(v, None).unwrap().iter().filter_map(|r| r.source_obs).map(|o| o.as_bytes().to_vec()).collect::<Vec<_>>()
    };
    // the two calls of the model: the first and the last span under the root
    let whole = sources(None);
    assert!(!whole.is_empty());
    for (n, id) in [(1, sid(1, 2)), (3, sid(1, 4))] {
        assert!(!sources(Some(n)).contains(&id), "{n}");
    }
    assert!([sid(1, 2), sid(1, 4)].iter().any(|id| whole.contains(id)));
}
