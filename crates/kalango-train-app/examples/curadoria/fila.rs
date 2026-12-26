//! `fila*`: the design's "Fila de aprovação" (every text invented). 37 items made by the real pipeline from invented
//! traces: the real extraction, the real scrubber and the real queue. Only the quality is set, to the design's values.
//! `fila-falha`: the cleaning of the first item breaks. `fila-segredo`: the first trace carries an invented key.
//! `ciclo-janela-laboratorio` writes a smaller queue beside the runs and the models of `scripts/dados-ciclo.py`.

use serde_json::{json, Value};
use train_core::privacy::{ApprovalOrigin, Item, PersonApproval, TaintDecision};
use train_core::DatasetKind;
use train_curate::pipeline::{curate_with, scrub_candidate, Options};
use train_curate::{queue, PiiScrubber};
use train_ingest::otlp::*;
use train_store::Store;

/// 2026-11-27 00:00 UTC: the window's "today".
const TODAY: u64 = 1_795_737_600_000_000_000;
const MINUTE: u64 = 60_000_000_000;

struct Turn {
    at: (u64, u64),
    session: String,
    ask: String,
    say: &'static str,
    tool: Option<(String, Value)>,
    /// `external:mail`, `external:web`
    outside: Option<&'static str>,
    edited: bool,
    quality: f64,
}

fn turn(at: (u64, u64), session: &str, ask: &str, tool: Option<(&str, Value)>, quality: f64) -> Turn {
    Turn {
        at,
        session: session.into(),
        ask: ask.into(),
        say: "",
        tool: tool.map(|(n, a)| (n.to_owned(), a)),
        outside: None,
        edited: false,
        quality,
    }
}

/// The eight items of the design's list, newest first.
fn designed() -> Vec<Turn> {
    let mut first = turn(
        (14, 32),
        "41c2",
        "Envia o relatório de gastos para ana.exemplo@mail.test e liga para (11) 91234-5678.",
        Some(("enviar_email", json!({"para": "ana.exemplo@mail.test", "anexo": "gastos-2026.ods"}))),
        0.86,
    );
    first.say = "Vou anexar /home/ana/Documentos/gastos-2026.ods ao e-mail. CPF do titular: 123.456.789-09.";
    let mut received = turn((13, 41), "3fa0", "resumir e-mail recebido de rui.exemplo@mail.test, bia.exemplo@mail.test, leo.exemplo@mail.test e (11) 92345-6789", None, 0.64);
    received.outside = Some("external:mail");
    received.say = "Os três pedem para mudar a reunião de sexta.";
    let mut reply = turn(
        (11, 50),
        "2b7e",
        "Responde a mensagem da Joana, no (21) 93456-7890",
        Some(("responder_mensagem", json!({"para": "Joana", "texto": "Chego às 15h, meu número é (21) 94567-8901"}))),
        0.73,
    );
    reply.edited = true;
    let mut web = turn((11, 12), "19d4", "Vê o preço do SSD e manda para loja.exemplo@mail.test", Some(("buscar_na_web", json!({"termo": "preço do SSD"}))), 0.59);
    web.outside = Some("external:web");
    vec![
        first,
        turn(
            (14, 20),
            "41c2",
            "Abre as notas da reunião que mandei para eva.exemplo@mail.test",
            Some(("abrir_arquivo", json!({"nome": "notas da reunião"}))),
            0.91,
        ),
        turn(
            (13, 58),
            "3fa0",
            "Marca o dentista na quinta, telefone (31) 95678-9012, e avisa caio.exemplo@mail.test",
            Some(("agendar", json!({"titulo": "dentista quinta"}))),
            0.78,
        ),
        received,
        turn((12, 9), "2b7e", "Organiza as fotos da pasta de baixados", Some(("mover_arquivos", json!({"de": "Downloads"}))), 0.88),
        reply,
        web,
        turn((10, 30), "19d4", "Me lembra do remédio às oito", Some(("criar_lembrete", json!({"titulo": "remédio"}))), 0.93),
    ]
}

/// The rest of the 37: short requests, all different, and of a lower quality: the queue shows the best first.
fn others(n: usize) -> Vec<Turn> {
    const THINGS: [&str; 6] = ["a música", "o volume", "a tela", "o relógio", "a janela", "o modo escuro"];
    const DOINGS: [&str; 5] = ["Aumenta", "Mostra", "Fecha", "Troca", "Pausa"];
    (0..n)
        .map(|i| {
            let ask = format!("{} {} número {}", DOINGS[i % DOINGS.len()], THINGS[(i / 5) % THINGS.len()], 100 + i * 7);
            let what = format!("{}-{}", THINGS[(i / 5) % THINGS.len()], 100 + i * 7);
            turn((9, 59 - i as u64), &format!("{:04x}", 0x5a10 + i), &ask, Some(("ajustar", json!({"alvo": what}))), 0.55)
        })
        .collect()
}

fn id(n: usize, len: usize, kind: u8) -> Vec<u8> {
    let mut b = vec![0u8; len];
    (b[0], b[1], b[len - 1]) = (0xf1, n as u8 + 1, kind);
    b
}

fn event(name: &str, attributes: Vec<KeyValue>) -> SpanEvent {
    SpanEvent { time_unix_nano: 1, name: name.into(), attributes }
}

/// The turn as the agent sends it.
fn request(n: usize, t: &Turn) -> ExportTraceServiceRequest {
    let start = TODAY + (t.at.0 * 60 + t.at.1) * MINUTE;
    let span = |kind: u8, name: &str, from: u64, attributes: Vec<KeyValue>, events: Vec<SpanEvent>| Span {
        trace_id: id(n, 16, 7),
        span_id: id(n, 8, kind),
        parent_span_id: if kind == 1 { Vec::new() } else { id(n, 8, 1) },
        name: name.into(),
        kind: 1,
        start_time_unix_nano: start + from,
        end_time_unix_nano: start + from + 400_000_000,
        attributes,
        events,
        status: None,
    };
    let mut root = vec![kv_str("kalango.session.id", &t.session), kv_str("kalango.provenance", t.outside.unwrap_or("user"))];
    if t.edited {
        root.push(kv_str("kalango.user.signal", "edited"));
    }
    let call = format!("call_{n:04}");
    let mut answer = json!({"role": "assistant", "content": t.say});
    if let Some((name, args)) = &t.tool {
        answer["tool_calls"] = json!([{"id": call, "type": "function", "function": {"name": name, "arguments": args.to_string()}}]);
    }
    let mut spans = vec![
        span(1, "kalango.turn", 0, root, vec![]),
        span(
            2,
            "chat lfm3",
            10,
            vec![
                kv_str("gen_ai.operation.name", "chat"),
                kv_str("gen_ai.request.model", "LFM3-1.7B"),
                kv_int("gen_ai.usage.input_tokens", 1_180),
                kv_int("gen_ai.usage.output_tokens", 60),
            ],
            vec![
                event(
                    "gen_ai.user.message",
                    vec![kv_str("role", "user"), kv_str("content", &t.ask), kv_str("kalango.provenance", t.outside.unwrap_or("user"))],
                ),
                event(
                    "gen_ai.choice",
                    vec![
                        kv_int("index", 0),
                        kv_str("finish_reason", if t.tool.is_some() { "tool_calls" } else { "stop" }),
                        kv_str("message", &answer.to_string()),
                        kv_str("kalango.provenance", "agent"),
                    ],
                ),
            ],
        ),
    ];
    if let Some((name, _)) = &t.tool {
        spans.push(span(
            3,
            &format!("execute_tool {name}"),
            500_000_000,
            vec![
                kv_str("gen_ai.operation.name", "execute_tool"),
                kv_str("kalango.tool.name", name),
                kv_str("gen_ai.tool.call.id", &call),
                kv_str("kalango.tool.level", "usuario"),
                kv_bool("kalango.tool.read_only", false),
                kv_str("kalango.approval", "approved"),
                kv_str("kalango.provenance", "tool_local"),
            ],
            vec![],
        ));
    }
    ExportTraceServiceRequest {
        resource_spans: vec![ResourceSpans {
            resource: Some(Resource {
                attributes: vec![
                    kv_str("service.name", "kalango-agente"),
                    kv_int("kalango.schema_version", 1),
                    kv_str("kalango.privacy.mode", "content"),
                ],
            }),
            scope_spans: vec![ScopeSpans { spans }],
        }],
    }
}

pub fn scenario(mode: &str, s: &mut Store) -> bool {
    let turns: Vec<Turn> = match mode {
        "fila" | "fila-falha" | "fila-aprovado" => designed().into_iter().chain(others(28)).collect(),
        "ciclo-janela-laboratorio" => designed(),
        _ => return false,
    };
    // oldest first: the queue shows what came last on top
    for (n, t) in turns.iter().enumerate().rev() {
        let r = train_ingest::normalize(&request(n, t), &Default::default());
        s.ingest(&r.items, &r.scores).expect("rastros");
    }
    let d = s.create_dataset("ferramentas-v3", DatasetKind::Tool, Some("inventado")).expect("conjunto");
    let v = s.latest_version(d.id).expect("versão").id;
    let by = |ts| PersonApproval::for_tests("exemplo", ts, ApprovalOrigin::Ui).expect("aprovação de exemplo");
    let mut opts = Options::default();
    opts.rules.set_external(true, &by(TODAY as i64));
    opts.rules.include.edited = true;
    opts.rules.thresholds.quality = 0.0;
    let sc = PiiScrubber::default();
    let breaks = mode == "fila-falha";
    let clean = |c: Item<train_core::privacy::Candidate>| {
        let n = c.meta().source_trace.map_or(0, |t| usize::from_str_radix(&t.to_hex()[2..4], 16).unwrap_or(1) - 1);
        assert!(!(breaks && n == 0), "limpeza de exemplo que quebra");
        let mut clean = scrub_candidate(c, &sc);
        clean.set_measure("quality", turns[n].quality);
        clean
    };
    let r = curate_with(s, v, None, &clean, &opts).expect("curadoria");
    eprintln!("{r:?}");
    if mode == "fila-aprovado" {
        let waiting = queue::pending(s, v).expect("fila");
        let last = waiting.iter().find(|e| !e.tainted && e.quality == turns[7].quality).expect("o segundo item");
        queue::approve(s, &last.record.id, by(TODAY as i64), TaintDecision::Exclude).expect("item limpo");
    }
    if mode == "ciclo-janela-laboratorio" {
        // four approved, four waiting
        let waiting = queue::pending(s, v).expect("fila");
        for (k, e) in waiting.iter().filter(|e| !e.tainted).take(4).enumerate() {
            queue::approve(s, &e.record.id, by(TODAY as i64 + k as i64), TaintDecision::Exclude).expect("item limpo");
        }
    }
    true
}
