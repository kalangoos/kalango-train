//! One absurd span among good ones, through the real socket and daemon: whatever is in it, the others are stored whole.
mod common;
use common::*;
use train_core::TraceId;
use train_ingest::otlp::any_value::Value;
use train_ingest::otlp::{kv_str, AnyValue, ArrayValue, KeyValue, Span, Status};

/// Every attribute the receiver reads.
const KEYS: &[&str] = &[
    "gen_ai.operation.name", "gen_ai.provider.name", "gen_ai.system", "gen_ai.request.model", "gen_ai.request.max_tokens",
    "gen_ai.request.temperature", "gen_ai.request.top_p", "gen_ai.response.model", "gen_ai.response.finish_reasons",
    "gen_ai.tool.call.arguments", "gen_ai.tool.call.id", "gen_ai.tool.call.result", "gen_ai.tool.name",
    "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "gen_ai.usage.prompt_tokens", "gen_ai.usage.completion_tokens",
    "gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.system_instructions", "kalango.agent.id", "kalango.approval",
    "kalango.approval.latency_ms", "kalango.content.length", "kalango.cost.usd", "kalango.event.name", "kalango.flow.id",
    "kalango.level", "kalango.model_calls", "kalango.paste.ranges", "kalango.privacy.mode", "kalango.prompt.body",
    "kalango.prompt.name", "kalango.prompt.version", "kalango.provenance", "kalango.redactions", "kalango.release",
    "kalango.schema_version", "kalango.session.id", "kalango.stopped", "kalango.tags", "kalango.taint", "kalango.tool.call.ids",
    "kalango.tool_calls", "kalango.tool.level", "kalango.tool.read_only", "kalango.turn.index", "kalango.user.signal", "nunca.visto",
];

fn values() -> Vec<Option<Value>> {
    let mut v: Vec<Option<Value>> = vec![None, Some(Value::BoolValue(true)), Some(Value::BytesValue(vec![0xff; 300]))];
    v.extend([i64::MAX, i64::MIN, -1].map(|n| Some(Value::IntValue(n))));
    v.extend([f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX, -0.0, 5e-324].map(|n| Some(Value::DoubleValue(n))));
    v.extend(["", "\0", "9223372036854775807", "-1", "NaN", "{\"a\":[[[", "\u{202e}\u{feff}"].map(|s| Some(Value::StringValue(s.into()))));
    v.push(Some(Value::StringValue("é".repeat(40_000))));
    let many = (0..300).map(|_| AnyValue { value: Some(Value::IntValue(i64::MAX)) }).collect();
    v.push(Some(Value::ArrayValue(ArrayValue { values: many })));
    v
}

/// One span for each field and each absurd value of it. The numbers also come in a root, and in what its scores are made of.
fn absurd() -> Vec<Span> {
    let mut out = Vec::new();
    for key in KEYS {
        for value in values() {
            let mut s = if out.len() % 2 == 0 { root_span(250, 1_000) } else { chat_span(250, 2, 1, 1_000) };
            s.attributes.retain(|a| a.key != *key);
            s.attributes.push(KeyValue { key: (*key).into(), value: Some(AnyValue { value }) });
            out.push(s);
        }
    }
    let base = || chat_span(250, 2, 1, 1_000);
    for id in [vec![], vec![0; 8], vec![0; 16], vec![1; 3], vec![1; 400]] {
        out.push(Span { trace_id: id.clone(), ..base() });
        out.push(Span { span_id: id.clone(), ..base() });
        out.push(Span { parent_span_id: id, ..base() });
    }
    for a in [0, 1, u64::MAX, i64::MAX as u64, i64::MAX as u64 + 1] {
        for b in [0, 1, u64::MAX, i64::MAX as u64] {
            out.push(Span { start_time_unix_nano: a, end_time_unix_nano: b, ..base() });
            out.push(Span { start_time_unix_nano: a, end_time_unix_nano: b, ..root_span(250, 1_000) });
        }
        let mut e = event("gen_ai.user.message", vec![kv_str("content", "x")]);
        e.time_unix_nano = a;
        out.push(Span { events: vec![e], ..base() });
    }
    for name in [String::new(), "\0".into(), "n".repeat(200_000)] {
        out.push(Span { name: name.clone(), ..base() });
        out.push(Span { events: vec![event(&name, vec![]); 500], ..base() });
        out.push(Span { status: Some(Status { message: name, code: i32::MIN }), ..base() });
    }
    out.push(Span { kind: i32::MAX, ..base() });
    // each one its own line: sent again under one id, they would take each other's place and nothing would add up
    for (n, s) in out.iter_mut().enumerate().filter(|(_, s)| s.span_id == sid(2)) {
        s.span_id = (n as u64 + 1_000).to_be_bytes().to_vec();
    }
    out
}

#[test]
fn an_absurd_span_takes_no_other_with_it() {
    const GOOD: usize = 200;
    let env = Env::new();
    let d = train_ingest::start(env.config()).unwrap();
    let bad = absurd();
    let per_turn = bad.len().div_ceil(GOOD);
    for (n, some) in bad.chunks(per_turn).chain(std::iter::repeat(&[][..])).take(GOOD).enumerate() {
        let t = n as u8 + 1;
        let say = |who: &str| vec![event("gen_ai.user.message", vec![kv_str("content", &format!("texto bom {who} {t}"))])];
        let mut root = root_span(t, 1_000);
        root.events = say("da raiz");
        let mut chat = chat_span(t, 2, 1, 1_100);
        chat.events = say("da chamada");
        // in the same request as the good ones, before and after them, and alone
        let mut spans: Vec<Span> = some.iter().take(2).cloned().collect();
        spans.extend([chat, root]);
        spans.extend(some.iter().skip(2).take(2).cloned());
        assert_eq!(post_proto(&env.sock, &request(res("content"), spans)), 200, "{t}");
        for s in some.iter().skip(4) {
            post_proto(&env.sock, &request(res("content"), vec![s.clone()]));
        }
    }
    d.shutdown();
    let s = env.read_store();
    assert_eq!(s.counter("write_errors").unwrap(), 0);
    for n in 0..GOOD {
        let t = n as u8 + 1;
        let id = TraceId::from_slice(&tid(t)).unwrap().to_hex();
        let found = s.get_trace(&id).unwrap().unwrap_or_else(|| panic!("turn {t} is not there"));
        let texts: String = found.observations.iter().filter_map(|o| o.input.clone()).collect();
        assert!(texts.contains(&format!("texto bom da raiz {t}")) && texts.contains(&format!("texto bom da chamada {t}")), "{t}: {texts}");
    }
    let sum = s.totals().unwrap();
    assert!(sum.traces >= GOOD as i64 && sum.cost.is_finite() && sum.tok_in >= 0);
    for by in [train_store::GroupBy::Model, train_store::GroupBy::Tool, train_store::GroupBy::Day] {
        s.aggregate(by, None, None).unwrap();
    }
    s.list_traces(&Default::default(), 1000, None).unwrap();
}
