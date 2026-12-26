//! Medições (rode em release): `cargo test --release -p train-store --test perf -- --ignored --nocapture`.
use std::time::Instant;
use train_core::*;
use train_store::*;

const TRACES: u32 = 200_000;
const MODELS: [&str; 4] = ["lfm3-1.7b", "lfm3-vl-2b", "lfm3-audio-2b", "outro"];
const TOOLS: [&str; 10] = [
    "ls",
    "cat",
    "grep",
    "ler_email",
    "abrir",
    "salvar",
    "buscar",
    "mover",
    "apagar",
    "rede",
];

fn tid(i: u32) -> TraceId {
    let mut b = [0u8; 16];
    b[..4].copy_from_slice(&(i + 1).to_be_bytes());
    b[15] = 1;
    TraceId::from_slice(&b).unwrap()
}
fn sid(n: u8) -> SpanId {
    SpanId::from_slice(&[n, 0, 0, 0, 0, 0, 0, 1]).unwrap()
}

fn turn(i: u32, now: i64) -> Vec<IngestObs> {
    let start = now - i64::from(TRACES - i) * 25_000_000_000; // um turno a cada 25 s, ~58 dias no total
    let mut v = Vec::with_capacity(5);
    let mut root = Observation::new(tid(i), sid(1), ObsKind::Span, "kalango.turn");
    root.start_ns = start;
    root.end_ns = start + 3_000_000_000;
    root.provenance = Provenance::Agent;
    v.push(IngestObs {
        obs: root,
        root: Some(TraceFields {
            name: "kalango.turn".into(),
            session_id: Some(format!("sessao-{}", i / 10)),
            agent_id: Some("agente".into()),
            tags: vec![format!("t{}", i % 50)],
            ..Default::default()
        }),
    });
    for g in 0..2u8 {
        let mut o = Observation::new(tid(i), sid(2 + g), ObsKind::Generation, "chat");
        o.parent_id = Some(sid(1));
        o.start_ns = start + i64::from(g) * 1_000_000_000;
        o.end_ns = o.start_ns + 800_000_000;
        o.model = Some(MODELS[((i + u32::from(g)) % 4) as usize].into());
        o.usage_in = 500;
        o.usage_out = 60;
        o.provenance = Provenance::Agent;
        v.push(IngestObs { obs: o, root: None });
    }
    for t in 0..2u8 {
        let mut o = Observation::new(tid(i), sid(4 + t), ObsKind::Tool, "execute_tool");
        o.parent_id = Some(sid(1));
        o.start_ns = start + 2_000_000_000 + i64::from(t) * 100_000_000;
        o.end_ns = o.start_ns + 50_000_000;
        o.tool_name = Some(TOOLS[((i + u32::from(t) * 3) % 10) as usize].into());
        o.tool_level = Some("read".into());
        o.approval = Some(Approval::None);
        o.provenance = Provenance::ToolLocal;
        v.push(IngestObs { obs: o, root: None });
    }
    v
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 - 1.0) * p) as usize]
}

#[test]
#[ignore]
fn explorer_latency_on_one_million_observations() {
    let d = tempfile::tempdir().unwrap();
    let mut s = Store::open(&d.path().join("k/t")).unwrap();
    let now = 1_800_000_000_000_000_000i64;

    // carga em lotes de 400 turnos (2 000 observações) e mede a vazão do armazém
    let t0 = Instant::now();
    let mut total = 0usize;
    let mut i = 0;
    while i < TRACES {
        let mut batch = Vec::with_capacity(2000);
        let mut scores = Vec::new();
        for j in i..(i + 400).min(TRACES) {
            batch.extend(turn(j, now));
            if j % 10 == 0 {
                scores.push(Score {
                    id: format!("s{j}"),
                    trace_id: tid(j),
                    observation_id: None,
                    name: "util".into(),
                    value: ScoreValue::Num(f64::from(j % 100) / 100.0),
                    source: ScoreSource::Signal,
                    comment: None,
                    ts_ns: now,
                });
            }
        }
        total += s.ingest(&batch, &scores).unwrap().observations;
        i += 400;
    }
    let load = t0.elapsed().as_secs_f64();
    s.checkpoint().unwrap();
    println!(
        "STORE-INGEST: {total} observações em {load:.1} s = {:.0} obs/s (lotes de 2000)",
        total as f64 / load
    );
    println!(
        "BANCO: {:.0} MiB",
        s.used_bytes().unwrap() as f64 / 1048576.0
    );
    assert_eq!(total, 1_000_000);
    assert!(total as f64 / load >= 5000.0);

    let queries: Vec<(&str, TraceFilter)> = vec![
        ("lista (50 mais recentes)", TraceFilter::default()),
        (
            "por modelo",
            TraceFilter {
                model: Some("lfm3-vl-2b".into()),
                ..Default::default()
            },
        ),
        (
            "por ferramenta",
            TraceFilter {
                tool: Some("grep".into()),
                ..Default::default()
            },
        ),
        (
            "por etiqueta",
            TraceFilter {
                tag: Some("t7".into()),
                ..Default::default()
            },
        ),
        (
            "por sessão",
            TraceFilter {
                session: Some("sessao-123".into()),
                ..Default::default()
            },
        ),
        (
            "por pontuação mínima",
            TraceFilter {
                min_score: Some(("util".into(), 0.9)),
                ..Default::default()
            },
        ),
        (
            "janela de tempo (1 dia)",
            TraceFilter {
                from_ns: Some(now - 40 * 86_400_000_000_000),
                to_ns: Some(now - 39 * 86_400_000_000_000),
                ..Default::default()
            },
        ),
        (
            "só com erro (raro)",
            TraceFilter {
                errors_only: true,
                ..Default::default()
            },
        ),
        (
            "modelo + ferramenta + etiqueta",
            TraceFilter {
                model: Some("outro".into()),
                tool: Some("ls".into()),
                tag: Some("t3".into()),
                ..Default::default()
            },
        ),
        (
            "texto (FTS) comum",
            TraceFilter {
                text: Some("lfm3-vl".into()),
                ..Default::default()
            },
        ),
        (
            "texto (FTS) raro",
            TraceFilter {
                text: Some("sessao-777".into()),
                ..Default::default()
            },
        ),
    ];
    let mut worst_list = 0f64;
    for (name, f) in &queries {
        let mut ms = Vec::new();
        for _ in 0..25 {
            let t = Instant::now();
            let p = s.list_traces(f, 50, None).unwrap();
            ms.push(t.elapsed().as_secs_f64() * 1000.0);
            let _ = p;
        }
        let (med, p95, max) = (
            pct(&mut ms.clone(), 0.5),
            pct(&mut ms.clone(), 0.95),
            pct(&mut ms, 1.0),
        );
        println!("LISTA {name:<34} mediana {med:7.2} ms  p95 {p95:7.2} ms  máx {max:7.2} ms");
        if !name.starts_with("texto") {
            worst_list = worst_list.max(p95);
        }
    }
    // abrir um rastro (por prefixo) e agregações
    let mut ms = Vec::new();
    for k in [3u32, 4_000, 90_000, 150_000, 199_999] {
        let t = Instant::now();
        let d = s.get_trace(&tid(k).to_hex()[..12]).unwrap().unwrap();
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(d.observations.len(), 5);
    }
    println!(
        "ABRIR rastro (prefixo de 12): mediana {:.2} ms  máx {:.2} ms",
        pct(&mut ms.clone(), 0.5),
        pct(&mut ms, 1.0)
    );
    let t = Instant::now();
    let by_model = s.aggregate(GroupBy::Model, None, None).unwrap();
    println!(
        "AGREGAÇÃO por modelo (1 M obs): {:.1} ms ({} grupos)",
        t.elapsed().as_secs_f64() * 1000.0,
        by_model.len()
    );
    let t = Instant::now();
    let by_tool = s.aggregate(GroupBy::Tool, None, None).unwrap();
    println!(
        "AGREGAÇÃO por ferramenta (1 M obs): {:.1} ms ({} grupos)",
        t.elapsed().as_secs_f64() * 1000.0,
        by_tool.len()
    );
    let t = Instant::now();
    let tot = s.totals().unwrap();
    println!(
        "TOTAIS: {:.1} ms (traces={} obs={})",
        t.elapsed().as_secs_f64() * 1000.0,
        tot.traces,
        tot.observations
    );
    // retenção sobre 1 M de observações: 30 dias => cerca de metade
    let t = Instant::now();
    let rep = s
        .run_retention(
            &RetentionPolicy {
                max_age_days: 30,
                max_bytes: None,
            },
            now,
        )
        .unwrap();
    println!(
        "RETENÇÃO 30 dias: apagou {} rastros em {:.1} s ({:.0} -> {:.0} MiB)",
        rep.deleted_by_age,
        t.elapsed().as_secs_f64(),
        rep.bytes_before as f64 / 1048576.0,
        rep.bytes_after as f64 / 1048576.0
    );
    assert!(
        worst_list < 50.0,
        "uma lista passou de 50 ms no p95: {worst_list:.2}"
    );
}
