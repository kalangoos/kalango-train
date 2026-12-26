//! Design scenarios of the trace list: invented content that reproduces the design's example for Rastros (list, filter
//! without result, late ingestion, loading). 1 284 traces in all: the design's nine of today (the first one, the
//! detail screens' trace, comes from `rastro_detalhe.rs`) and the rest spread over the two months before, so the list
//! (it opens on today) shows the nine rows and the count shows the store's total.

use serde_json::{json, Value};

use crate::sample::{self, i, list, msg, s, Turn, MS, SEC};

/// Traces in the store of these scenarios (the design's "1 284 rastros · ingestão ok").
const TOTAL: usize = 1284;

/// The design's clock (14:40:00): the rows' times are read against it, so `now - (14:40:00 - 14:20:41)` is 14:20:41
/// in the captures (`KALANGO_TRAIN_AGORA`) and stays in the past on any other day.
const DESIGN_NOW_S: i64 = 14 * 3600 + 40 * 60;

/// The requests for scenario `name`, or `None` when the name is not one of this module's.
pub fn scenario(name: &str, now_ns: i64) -> Option<Vec<Value>> {
    match name {
        // the filter without result types its search over this same list (`scripts/telas.json`)
        "rastros" | "rastros-atrasada" | "rastros-carregando" => Some(universe(now_ns)),
        _ => None,
    }
}

/// One of the design's rows of today.
struct Row {
    n: u32,
    /// `hh:mm:ss` of the design.
    at: (i64, i64, i64),
    name: &'static str,
    session: &'static str,
    ms: i64,
    tokens: (i64, i64),
    tool: &'static str,
    /// `kalango.approval` of the tool call.
    approval: &'static str,
    /// `kalango.user.signal` of the turn.
    signal: Option<&'static str>,
    /// Outside content that entered the turn (`external:mail`, `external:web`).
    taint: Option<&'static str>,
    ask: &'static str,
}

/// The design's rows 2 to 9 (row 1, `enviar_email · relatório de gastos`, is the detail screens' trace).
const ROWS: [Row; 8] = [
    Row {
        n: 0x0a1002,
        at: (14, 20, 41),
        name: "abrir_arquivo · notas da reunião",
        session: "41c2",
        ms: 1200,
        tokens: (520, 90),
        tool: "abrir_arquivo",
        approval: "approved",
        signal: None,
        taint: None,
        ask: "Abra as notas da reunião de ontem.",
    },
    Row {
        n: 0x0a1003,
        at: (13, 58, 12),
        name: "agendar · dentista quinta",
        session: "3fa0",
        ms: 2400,
        tokens: (760, 120),
        tool: "agendar",
        approval: "approved",
        signal: Some("undo"),
        taint: None,
        ask: "Marque o dentista na quinta às dez.",
    },
    Row {
        n: 0x0a1004,
        at: (13, 41, 30),
        name: "resumir e-mail recebido",
        session: "3fa0",
        ms: 5100,
        tokens: (1640, 490),
        tool: "ler_email",
        approval: "approved",
        signal: None,
        taint: Some("external:mail"),
        ask: "Resuma o e-mail que chegou agora.",
    },
    Row {
        n: 0x0a1005,
        at: (12, 9, 55),
        name: "mover_arquivos · Downloads",
        session: "2b7e",
        ms: 1900,
        tokens: (610, 110),
        tool: "mover_arquivos",
        approval: "approved",
        signal: Some("approve"),
        taint: None,
        ask: "Arrume a pasta Downloads por tipo.",
    },
    Row {
        n: 0x0a1006,
        at: (11, 50, 2),
        name: "responder mensagem · Joana",
        session: "2b7e",
        ms: 4000,
        tokens: (1160, 300),
        tool: "enviar_mensagem",
        approval: "approved",
        signal: Some("edited"),
        taint: None,
        ask: "Responda a Joana que chego às três.",
    },
    Row {
        n: 0x0a1007,
        at: (11, 12, 44),
        name: "buscar_na_web · preço do SSD",
        session: "19d4",
        ms: 6300,
        tokens: (1500, 410),
        tool: "buscar_na_web",
        approval: "none",
        signal: Some("deny"),
        taint: Some("external:web"),
        ask: "Quanto custa um SSD de 1 TB hoje?",
    },
    Row {
        n: 0x0a1008,
        at: (10, 30, 19),
        name: "criar_lembrete · remédio",
        session: "19d4",
        ms: 900,
        tokens: (290, 50),
        tool: "criar_lembrete",
        approval: "approved",
        signal: None,
        taint: None,
        ask: "Me lembre do remédio às oito da noite.",
    },
    Row {
        n: 0x0a1009,
        at: (10, 2, 33),
        name: "buscar_arquivo · fatura",
        session: "0c18",
        ms: 1600,
        tokens: (470, 90),
        tool: "buscar_arquivo",
        approval: "approved",
        signal: None,
        taint: None,
        ask: "Ache a fatura de novembro.",
    },
];

/// The model as the design names it (`LFM3-1.7B`) instead of the sample's file name.
fn design_model(t: &mut Turn) {
    for sp in &mut t.spans {
        if sp["name"].as_str().is_some_and(|n| n.starts_with("chat")) {
            sp["name"] = json!("chat LFM3-1.7B");
        }
        if let Some(attrs) = sp["attributes"].as_array_mut() {
            for a in attrs {
                if a["key"] == "gen_ai.request.model" {
                    a["value"] = json!({"stringValue": "LFM3-1.7B"});
                }
            }
        }
    }
}

fn today_turn(r: &Row, now_ns: i64) -> Turn {
    let (h, m, sec) = r.at;
    let ago = DESIGN_NOW_S - (h * 3600 + m * 60 + sec);
    let mut t = Turn::new(r.n, now_ns - ago * SEC, "content", r.session);
    let mut extra = Vec::new();
    if let Some(sig) = r.signal {
        extra.push(s("kalango.user.signal", sig));
    }
    if let Some(k) = r.taint {
        extra.push(list("kalango.taint", &[k]));
    }
    t.root(
        r.ms,
        extra,
        vec![msg("gen_ai.user.message", t.at(0), r.ask, "user")],
    );
    // the root's name is the row's title
    t.spans[0]["name"] = json!(r.name);
    let half = r.ms / 2;
    t.chat(2, 20, half, r.tokens.0, r.tokens.1, vec![], vec![]);
    let (prov, tool_extra) = match r.taint {
        Some(k) => (k, vec![list("kalango.taint", &[k])]),
        None => ("tool_local", vec![]),
    };
    t.tool(
        3,
        half + 10,
        r.ms - 30,
        r.tool,
        r.approval == "none",
        r.approval,
        prov,
        tool_extra,
        vec![],
    );
    design_model(&mut t);
    t
}

/// The older traces: two months before today, a little over 20 a day, metadata only. The first `in_41c2` of them
/// belong to session 41c2 (the design's "41c2 (3 rastros)"); the others to sessions that are not on today's list.
fn older_turn(k: usize, in_41c2: usize, now_ns: i64) -> Turn {
    const SESSIONS: [&str; 8] = [
        "7a10", "5e2c", "d317", "c0d9", "93b1", "2f6a", "b84e", "6c05",
    ];
    const TOOLS: [&str; 6] = [
        "buscar_arquivo",
        "criar_lembrete",
        "abrir_arquivo",
        "listar_arquivos",
        "agendar",
        "mover_arquivos",
    ];
    const SIGNALS: [Option<&str>; 5] =
        [Some("approve"), None, Some("thumbs_up"), None, Some("undo")];
    // from yesterday 12:40 back, one every 70 minutes
    let ago_ms = (26 * 3600 + 70 * 60 * k as i64) * 1000;
    let session = if k < in_41c2 {
        "41c2"
    } else {
        SESSIONS[k / 23 % SESSIONS.len()]
    };
    let mut t = Turn::new(
        0x0b0000 + k as u32,
        now_ns - ago_ms * MS,
        "metadata",
        session,
    );
    let extra = SIGNALS[k % SIGNALS.len()]
        .map(|sig| vec![s("kalango.user.signal", sig)])
        .unwrap_or_default();
    let ms = 900 + (k as i64 * 37) % 4000;
    t.root(ms, extra, vec![]);
    t.chat(
        2,
        20,
        ms / 2,
        280 + (k as i64 * 53) % 900,
        30 + (k as i64 * 11) % 200,
        vec![],
        vec![],
    );
    t.tool(
        3,
        ms / 2 + 10,
        ms - 20,
        TOOLS[k % TOOLS.len()],
        true,
        "none",
        "tool_local",
        vec![],
        vec![],
    );
    design_model(&mut t);
    t
}

/// Many turns of one producer in one request (the receiver takes a batch of traces at once).
fn batch(turns: &[Turn]) -> Value {
    let spans: Vec<Value> = turns.iter().flat_map(|t| t.spans.iter().cloned()).collect();
    json!({"resourceSpans": [{
        "resource": {"attributes": [
            s("service.name", "kalango-agente"),
            i("kalango.schema_version", 1),
            s("kalango.privacy.mode", "metadata"),
        ]},
        "scopeSpans": [{"scope": {"name": "kalango.agent"}, "spans": spans}]
    }]})
}

/// The traces of session `id` in some requests (their roots).
fn session_traces(reqs: &[Value], id: &str) -> usize {
    let mut traces = std::collections::HashSet::new();
    for r in reqs {
        let spans = r["resourceSpans"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|rs| rs["scopeSpans"].as_array().into_iter().flatten())
            .flat_map(|ss| ss["spans"].as_array().into_iter().flatten());
        for sp in spans {
            let in_session = sp["attributes"].as_array().is_some_and(|a| {
                a.iter()
                    .any(|kv| kv["key"] == "kalango.session.id" && kv["value"]["stringValue"] == id)
            });
            if in_session {
                traces.insert(sp["traceId"].to_string());
            }
        }
    }
    traces.len()
}

/// The whole store of the trace list's scenarios.
pub fn universe(now_ns: i64) -> Vec<Value> {
    let mut reqs = crate::rastro_detalhe::turns(now_ns);
    for r in &ROWS {
        reqs.push(sample::request(&today_turn(r, now_ns), "kalango-agente"));
    }
    // session 41c2 has three traces: the detail's, `abrir_arquivo` and older ones for what is missing
    let in_41c2 = 3usize.saturating_sub(session_traces(&reqs, "41c2"));
    let older = TOTAL.saturating_sub(reqs.len());
    let turns: Vec<Turn> = (0..older).map(|k| older_turn(k, in_41c2, now_ns)).collect();
    for chunk in turns.chunks(100) {
        reqs.push(batch(chunk));
    }
    reqs
}
