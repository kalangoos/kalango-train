//! Entrada hostil direto nos decodificadores e no normalizador: nenhum pânico, nenhum estouro de pilha.
mod common;
use common::*;
use prost::Message;
use train_ingest::normalize::{normalize, NormConfig};
use train_ingest::otlp::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn run_all(body: &[u8]) {
    if let Ok(r) = decode_protobuf(body) {
        let _ = normalize(&r, &NormConfig::default());
    }
    if let Ok(r) = decode_json(body) {
        let _ = normalize(&r, &NormConfig::default());
    }
}

#[test]
fn random_garbage_never_panics() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for i in 0..4000 {
        let n = (rng.next() % 2048) as usize;
        let mut b = rng.bytes(n);
        if i % 4 == 0 {
            // começa parecido com JSON / protobuf válido
            b.insert(0, if i % 8 == 0 { b'{' } else { 0x0a });
        }
        run_all(&b);
    }
}

#[test]
fn mutated_valid_messages_never_panic() {
    let mut rng = Rng(42);
    let good = turn(1, 1_000_000).encode_to_vec();
    let json = serde_json::to_vec(&serde_json::json!({"resourceSpans":[{"scopeSpans":[{"spans":[
        {"traceId":"01000000000000000000000000000009","spanId":"0100000000000009","name":"x",
         "attributes":[{"key":"kalango.taint","value":{"arrayValue":{"values":[{"stringValue":"external:web"}]}}}]}]}]}]}))
    .unwrap();
    for _ in 0..3000 {
        for base in [&good, &json] {
            let mut b = base.clone();
            for _ in 0..(1 + rng.next() % 8) {
                let p = (rng.next() as usize) % b.len();
                match rng.next() % 3 {
                    0 => b[p] = rng.next() as u8,
                    1 => {
                        b.remove(p);
                    }
                    _ => b.insert(p, rng.next() as u8),
                }
            }
            if rng.next().is_multiple_of(4) {
                b.truncate((rng.next() as usize) % b.len().max(1));
            }
            run_all(&b);
        }
    }
}

#[test]
fn absurd_nesting_and_sizes_are_errors_not_crashes() {
    // protobuf: AnyValue aninhado centenas de níveis (limite de recursão do prost) e campo de tamanho gigante
    let mut v = AnyValue {
        value: Some(any_value::Value::StringValue("fim".into())),
    };
    for _ in 0..500 {
        v = AnyValue {
            value: Some(any_value::Value::ArrayValue(ArrayValue { values: vec![v] })),
        };
    }
    let req = request(
        res("content"),
        vec![span(
            1,
            1,
            None,
            "r",
            1,
            2,
            vec![KeyValue {
                key: "kalango.gate".into(),
                value: Some(v),
            }],
        )],
    );
    let body = req.encode_to_vec();
    run_all(&body);
    // comprimento declarado maior que o corpo
    run_all(&[0x0a, 0xff, 0xff, 0xff, 0xff, 0x0f, 1, 2, 3]);
    // JSON profundo, enorme e com tipos trocados
    run_all("[".repeat(200_000).as_bytes());
    run_all(format!("{{\"resourceSpans\":{}}}", "[".repeat(5000)).as_bytes());
    run_all(br#"{"resourceSpans":"nao-e-lista"}"#);
    run_all(br#"{"resourceSpans":[{"scopeSpans":[{"spans":[{"traceId":123,"spanId":[],"startTimeUnixNano":-5,"endTimeUnixNano":1e400,"attributes":[{"key":1,"value":2},{"key":"a"}],"events":"x","status":7}]}]}]}"#);
    // 50 mil spans de uma vez: o teto por requisição vale
    let spans: Vec<Span> = (0..50_000)
        .map(|i| span(1, (i % 250 + 1) as u8, None, "s", 1, 2, vec![]))
        .collect();
    let n = normalize(&request(res("none"), spans), &NormConfig::default());
    assert_eq!(n.items.len(), 2000);
    assert_eq!(n.stats.span_cap_dropped, 48_000);
}

#[test]
fn timestamps_and_numbers_at_the_extremes() {
    let mut s = span(
        1,
        1,
        None,
        "r",
        u64::MAX,
        0,
        vec![
            kv_int("gen_ai.usage.input_tokens", i64::MIN),
            kv_int("kalango.turn.index", i64::MAX),
        ],
    );
    s.attributes.push(KeyValue {
        key: "kalango.cost.usd".into(),
        value: Some(AnyValue {
            value: Some(any_value::Value::DoubleValue(f64::NAN)),
        }),
    });
    let n = normalize(&request(res("metadata"), vec![s]), &NormConfig::default());
    let o = &n.items[0].obs;
    assert!(o.end_ns >= o.start_ns);
    assert_eq!(o.usage_in, 0);
    assert!(o.cost == 0.0);
}
