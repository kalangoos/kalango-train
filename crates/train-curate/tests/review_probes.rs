//! The probes of the blind review of f42e189, now with what they must find. (B1, the race with a process that ends, is in
//! `train-ingest/tests/live.rs`.)
use serde_json::{json, Value};
use train_core::*;
use train_curate::{pipeline, scrub::PiiScrubber};
use train_ingest::normalize::{normalize, NormConfig, Normalized};
use train_ingest::otlp::decode_json;
use train_store::interop::*;
use train_store::*;

const M: &str = "zqxabacaxi";
const H: i64 = 3_600_000_000_000;

fn h(t: u8) -> String {
    format!("{t:02x}").repeat(16)
}
fn av(v: &Value) -> Value {
    match v {
        Value::Bool(b) => json!({"boolValue": b}),
        Value::Number(n) => json!({"intValue": n.to_string()}),
        Value::Array(a) => json!({"arrayValue": {"values": a.iter().map(av).collect::<Vec<_>>()}}),
        o => json!({"stringValue": o.as_str().unwrap()}),
    }
}
fn kv(o: Value) -> Vec<Value> {
    o.as_object().unwrap().iter().map(|(k, v)| json!({"key": k, "value": av(v)})).collect()
}

#[derive(Clone)]
struct S {
    t: u8,
    id: u8,
    start: i64,
    end: i64,
    attrs: Value,
    events: Vec<(&'static str, Value)>,
}
fn sp(t: u8, id: u8, attrs: Value) -> S {
    S {
        t,
        id,
        start: 1_760_000_000_000_000_000 + id as i64,
        end: 1_760_000_001_000_000_000,
        attrs,
        events: vec![],
    }
}
fn norm(v: &[S]) -> Normalized {
    normv(v, vec![])
}
fn normv(v: &[S], extra: Vec<Value>) -> Normalized {
    let spans: Vec<Value> = v
        .iter()
        .map(|s| {
            let mut a = extra.clone();
            a.extend(kv(s.attrs.clone()));
            let ev: Vec<Value> = s
                .events
                .iter()
                .map(|(n, e)| json!({"name": n, "attributes": kv(e.clone())}))
                .collect();
            json!({
                "traceId": h(s.t),
                "spanId": format!("{:02x}", s.id).repeat(8),
                "parentSpanId": if s.id == 1 { String::new() } else { "01".repeat(8) },
                "name": format!("span{}", s.id),
                "startTimeUnixNano": s.start.to_string(),
                "endTimeUnixNano": s.end.to_string(),
                "attributes": a,
                "events": ev
            })
        })
        .collect();
    let r = json!({"resourceSpans": [{
        "resource": {"attributes": kv(json!({"kalango.schema_version": 1}))},
        "scopeSpans": [{"spans": spans}]
    }]});
    normalize(&decode_json(r.to_string().as_bytes()).ok().unwrap(), &NormConfig::default())
}
fn put(s: &mut Store, n: Normalized, who: Option<Emitter>) {
    s.ingest_from(&n.items, &n.scores, &[(n.items.len(), who)]).unwrap();
    s.save_reported_prompts(&n.prompts, &|t| t.to_owned()).unwrap();
}
fn open() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let s = Store::open(&d.path().join("d")).unwrap();
    (d, s)
}
fn me() -> Option<Emitter> {
    Emitter::of_pid(std::process::id())
}
fn dead() -> Option<Emitter> {
    let mut c = std::process::Command::new("sleep").arg("9").spawn().unwrap();
    let e = Emitter::of_pid(c.id());
    c.kill().unwrap();
    c.wait().unwrap();
    e
}
fn files(s: &Store, t: &str) -> bool {
    std::fs::read_dir(s.path().parent().unwrap()).unwrap().any(|e| {
        let b = std::fs::read(e.unwrap().path()).unwrap();
        b.windows(t.len()).any(|w| w == t.as_bytes())
    })
}
fn det(s: &Store, t: u8) -> TraceDetail {
    s.get_trace(&h(t)).unwrap().unwrap()
}
fn root(t: u8) -> S {
    let mut r = sp(
        t,
        1,
        json!({"kalango.privacy.mode": "content", "kalango.session.id": "s1",
               "kalango.agent.id": "agente", "kalango.provenance": "user"}),
    );
    r.events = vec![
        ("gen_ai.user.message", json!({"content": "pergunta final"})),
        ("gen_ai.assistant.message", json!({"content": "resposta final"})),
    ];
    r
}
fn chat(t: u8) -> S {
    let mut c = sp(
        t,
        2,
        json!({"kalango.privacy.mode": "content", "gen_ai.operation.name": "chat",
               "gen_ai.request.model": "lfm3"}),
    );
    let answer = json!({"role": "assistant", "content": format!("Os arquivos de {M} sao tres documentos.")});
    c.events = vec![
        ("gen_ai.user.message", json!({"content": format!("liste os arquivos da pasta {M} por favor")})),
        ("gen_ai.choice", json!({"message": answer.to_string()})),
    ];
    c
}
fn child_text(s: &Store, t: u8) -> bool {
    det(s, t).observations.iter().any(|o| o.input.as_deref().is_some_and(|i| i.contains(M)))
}

#[test]
fn p1a_start_and_end_zero() {
    let (_d, mut s) = open();
    let mut c = chat(1);
    c.start = 0;
    c.end = 0;
    put(&mut s, norm(&[c]), me());
    assert_eq!(det(&s, 1).observations[0].state, SpanState::Open);
    assert!(!child_text(&s, 1) && !files(&s, M));
    println!(
        "P1a span sem inicio nem fim: estado={:?} conteudo guardado={} bytes={}",
        det(&s, 1).observations[0].state,
        child_text(&s, 1),
        files(&s, M)
    );
}

#[test]
fn p1b_error_type_open() {
    let (_d, mut s) = open();
    let mut c = chat(1);
    c.end = 0;
    c.attrs["error.type"] = json!(format!("a pessoa pediu {M} para ontem"));
    put(&mut s, norm(&[c]), me());
    let d = det(&s, 1);
    assert!(!d.observations[0].metadata.to_string().contains(M) && !files(&s, M));
    println!("P1b estado={:?} meta={} bytes={}", d.observations[0].state, d.observations[0].metadata, files(&s, M));
}

#[test]
fn p1c_secret_words() {
    let (_d, mut s) = open();
    let mut c = chat(1);
    c.attrs["kalango.secret_in_context"] = json!(true);
    c.attrs["error.type"] = json!(format!("a senha e {M}"));
    c.attrs["gen_ai.response.finish_reasons"] = json!([format!("a senha e {M} viu")]);
    put(&mut s, norm(&[c, root(1)]), me());
    assert!(!files(&s, M));
    for o in det(&s, 1).observations {
        assert!(o.finish_reason.is_none() && !o.metadata.to_string().contains(M));
        println!("P1c turno secreto: finish_reason={:?} meta={}", o.finish_reason, o.metadata);
    }
}

#[test]
fn p2a_dataset() {
    let (_d, mut s) = open();
    put(&mut s, norm(&[chat(1), root(1)]), me());
    let ds = s.create_dataset("meu", DatasetKind::Sft, None).unwrap();
    let v = s.latest_version(ds.id).unwrap();
    let r = pipeline::curate(&mut s, v.id, None, &PiiScrubber::new(), &Default::default()).unwrap();
    let late = sp(1, 3, json!({"kalango.privacy.mode": "content", "kalango.secret_in_context": true}));
    put(&mut s, norm(&[late]), me());
    let it = s.item_records(v.id, None).unwrap();
    assert!(it.is_empty() && !files(&s, M));
    println!(
        "P2a {r:?}\nP2a texto no rastro={} texto no item={} estados={:?} bytes={}",
        child_text(&s, 1),
        it.iter().any(|i| i.input.contains(M)),
        it.iter().map(|i| i.status).collect::<Vec<_>>(),
        files(&s, M)
    );
}

fn withprompt(t: u8, body: bool, mode: &str) -> S {
    let mut c = chat(t);
    c.attrs["kalango.privacy.mode"] = json!(mode);
    c.attrs["kalango.prompt.name"] = json!("sistema");
    c.attrs["kalango.prompt.version"] = json!(3);
    if body {
        c.events.push(("kalango.prompt.body", json!({"body": "texto do prompt zqxprompt"})));
    }
    c
}
fn prompts(s: &Store) -> i64 {
    s.conn().query_row("SELECT count(*) FROM prompts", [], |r| r.get(0)).unwrap()
}

#[test]
fn p2b_prompt_vouched_by_metadata() {
    for other in ["nenhum", "metadata", "content"] {
        let (_d, mut s) = open();
        put(&mut s, norm(&[withprompt(1, true, "content")]), me());
        if other != "nenhum" {
            put(&mut s, norm(&[withprompt(2, false, other), root(2)]), me());
        }
        let mut r = root(1);
        r.attrs["kalango.secret_in_context"] = json!(true);
        r.events.clear();
        put(&mut s, norm(&[r]), me());
        // only another turn that sent the very same text keeps it
        assert_eq!((prompts(&s), files(&s, "zqxprompt")), (0, false), "{other}");
        println!("P2b outro turno={other}: prompts={} bytes={}", prompts(&s), files(&s, "zqxprompt"));
    }
}

#[test]
fn p2c_prompt_resent_without_name() {
    for mode in ["none", "content"] {
        let (_d, mut s) = open();
        put(&mut s, norm(&[withprompt(1, true, "content")]), me());
        let mut c = chat(1);
        c.events.clear();
        c.attrs["kalango.privacy.mode"] = json!(mode);
        c.attrs["kalango.secret_in_context"] = json!(true);
        put(&mut s, norm(&[c]), me());
        assert_eq!((prompts(&s), files(&s, "zqxprompt")), (0, false), "{mode}");
        println!("P2c reenviado em {mode}: prompts={} bytes={}", prompts(&s), files(&s, "zqxprompt"));
    }
}

#[test]
fn p2d_marker_after_128() {
    let (_d, mut s) = open();
    let mut r = root(1);
    r.attrs["kalango.secret_in_context"] = json!(true);
    let extra: Vec<Value> =
        (0..128).map(|i| json!({"key": format!("x.{i}"), "value": {"stringValue": "a"}})).collect();
    put(&mut s, norm(&[chat(1)]), me());
    put(&mut s, normv(&[r], extra), me());
    assert!(!child_text(&s, 1));
    println!("P2d marca depois do 128o atributo: conteudo fica={} estado={:?}", child_text(&s, 1), det(&s, 1).row.state);
}

#[test]
fn p2e_marker_types() {
    for v in [json!(true), json!("true"), json!(1), json!("True")] {
        let (_d, mut s) = open();
        let mut r = root(1);
        r.attrs["kalango.secret_in_context"] = v.clone();
        put(&mut s, norm(&[chat(1), r]), me());
        assert!(!child_text(&s, 1), "{v}");
        println!("P2e marca={v}: conteudo fica={}", child_text(&s, 1));
    }
}

fn late_root(s: &mut Store) -> (RunState, bool) {
    put(s, norm(&[root(1)]), me());
    (det(s, 1).row.state, child_text(s, 1))
}

/// The wall clock does not count any more: only the time the receiver ran, and the process of the root.
#[test]
fn p3_running_lost() {
    for (what, who, hours) in [
        ("controle", me(), 0),
        ("emissor saiu, raiz ainda na fila", dead(), 0),
        ("processo VIVO, 11 h ligado", me(), 11),
        ("processo VIVO, 13 h ligado", me(), 13),
        ("emissor saiu, 23 h ligado", dead(), 23),
    ] {
        let (_d, mut s) = open();
        put(&mut s, norm(&[chat(1)]), who);
        s.advance_run_clock(std::time::Duration::from_nanos((hours * H) as u64));
        s.sweep_open().unwrap();
        s.erase_held().unwrap();
        assert_eq!(late_root(&mut s), (RunState::Done, true), "P3 {what}");
    }
    let (_d, mut s) = open();
    put(&mut s, norm(&[chat(1)]), me());
    put(&mut s, norm(&[sp(1, 4, json!({"kalango.privacy.mode": "metadata"}))]), dead());
    s.sweep_open().unwrap();
    assert_eq!(late_root(&mut s), (RunState::Done, true), "a second, short process in the same trace");
}

fn old_db(dir: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).unwrap();
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    let c = rusqlite::Connection::open(dir.join("train.db")).unwrap();
    c.execute_batch("PRAGMA auto_vacuum=2; PRAGMA journal_mode=WAL;").unwrap();
    for m in &train_store::schema::MIGRATIONS[..8] {
        c.execute_batch(m).unwrap();
    }
    c.execute_batch("PRAGMA user_version=8").unwrap();
    for (t, root, secret) in [(1u8, 1, false), (2, 0, false), (3, 1, true)] {
        c.execute(
            "INSERT INTO traces(tid,id,name,start_ns,end_ns,input,output,tags,has_root,obs_count)
             VALUES(?1,?2,'titulo zqxabacaxi',1,2,'zqxabacaxi','o','[\"zqxabacaxi\"]',?3,2)",
            rusqlite::params![t, vec![t; 16], root],
        )
        .unwrap();
        c.execute("INSERT INTO trace_tags VALUES(?1,'zqxabacaxi')", [t]).unwrap();
        c.execute(
            "INSERT INTO trace_fts(rowid,name,session,agent,tags,tools,models,content_text)
             VALUES(?1,'titulo zqxabacaxi','','','zqxabacaxi','','','zqxabacaxi')",
            [t],
        )
        .unwrap();
        for n in 1..=2u8 {
            if n == 1 && root == 0 {
                continue;
            }
            let md = (secret && n == 1).then_some("{\"attrs\":{\"kalango.secret_in_context\":true}}");
            c.execute(
                "INSERT INTO observations(trace_tid,id,parent_id,kind,name,start_ns,end_ns,input,metadata)
                 VALUES(?1,?2,?3,1,'n',1,2,'zqxabacaxi',?4)",
                rusqlite::params![t, vec![n; 8], (n == 2).then(|| vec![1u8; 8]), md],
            )
            .unwrap();
        }
    }
}

#[test]
fn p7_migrate() {
    for stop in [8usize, 9, 10] {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("train");
        old_db(&dir);
        {
            let mut c = rusqlite::Connection::open(dir.join("train.db")).unwrap();
            for n in 9..=stop {
                c.execute_batch(train_store::schema::MIGRATIONS[n - 1]).unwrap();
                c.pragma_update(None, "user_version", n as i64).unwrap();
            }
            // the next one is cut before its commit
            let tx = c.transaction().unwrap();
            tx.execute_batch(train_store::schema::MIGRATIONS[stop]).unwrap();
            drop(tx);
        }
        drop(Store::open(&dir).unwrap());
        let mut s = Store::open(&dir).unwrap();
        let all = |s: &Store| [1, 2, 3].map(|t| child_text(s, t));
        println!(
            "P7 parado em {stop}: versao={} integro={} antes da varredura [pronto, sem raiz, segredo]={:?}",
            s.schema_version().unwrap(),
            s.integrity_check().unwrap(),
            all(&s)
        );
        assert_eq!(all(&s), [true, false, false], "stopped at {stop}");
        s.sweep_open().unwrap();
        s.sweep_open().unwrap();
        assert_eq!(all(&s), [true, false, false]);
        println!("P7   depois={:?} rastro 1: {} {:?}", all(&s), det(&s, 1).trace.name, det(&s, 1).trace.tags);
        let mut r = root(2);
        r.start = 1;
        put(&mut s, norm(&[r]), me());
        println!(
            "P7   turno que corria na atualizacao, raiz chega depois: {:?} conteudo do filho={}",
            det(&s, 2).row.state,
            child_text(&s, 2)
        );
        assert_eq!((det(&s, 2).row.state, child_text(&s, 2)), (RunState::Done, true), "stopped at {stop}");
    }
}

fn export(s: &Store, f: Format) -> String {
    let mut b = Vec::new();
    s.export_to(f, &ExportOptions::default(), &mut b).unwrap();
    String::from_utf8(b).unwrap()
}

#[test]
fn p4_export() {
    let (_d, mut s) = open();
    let mut c = chat(1);
    c.attrs["gen_ai.request.model"] = json!("/home/maria.souza/clientes/acme-divorcio/modelo.gguf");
    put(&mut s, norm(&[c, root(1)]), me());
    for f in [Format::Jsonl, Format::Langfuse] {
        let e = export(&s, f);
        assert!(!e.contains("maria") && e.contains("\"outro\""), "{e}");
    }

    let lf = json!({"traces": [{
        "id": "consulta maria souza", "sessionId": "maria.souza-resultado-exame", "timestamp": "2026-01-01T00:00:00Z",
        "name": "x",
        "observations": [
            {"id": "maria souza", "type": "GENERATION", "name": "g", "model": "maria@exemplo.com",
             "startTime": "2026-01-01T00:00:00Z"},
            {"id": "o2", "type": "TOOL", "name": "t", "startTime": "2026-01-01T00:00:00Z",
             "metadata": {"kalango": {"tool_name": "abrir.laudo-maria.pdf"}}}]
    }]});
    let (_d, mut s) = open();
    s.import_bytes(lf.to_string().as_bytes(), &ImportOptions::default()).unwrap();
    let e = export(&s, Format::Jsonl);
    let mut x = 0xcbf29ce484222325u64;
    for b in b"maria souza" {
        x ^= u64::from(*b);
        x = x.wrapping_mul(0x100000001b3);
    }
    for gone in ["maria", "exemplo.com", "laudo", &format!("{x:016x}")] {
        assert!(!e.contains(gone), "{gone}");
    }
    println!(
        "P4b importado: sessao={} email no modelo={} arquivo na ferramenta={} id do span = fnv sem sal do texto={}",
        e.contains("maria.souza-resultado-exame"),
        e.contains("maria@exemplo.com"),
        e.contains("abrir.laudo-maria.pdf"),
        e.contains(&format!("{x:016x}"))
    );

    let (_d, mut s) = open();
    put(&mut s, norm(&[chat(1), root(1)]), me());
    let ds = s
        .create_dataset("Processo da Maria Souza", DatasetKind::Sft, Some("divorcio da Maria"))
        .unwrap();
    let v = s.latest_version(ds.id).unwrap();
    pipeline::curate(&mut s, v.id, None, &PiiScrubber::new(), &Default::default()).unwrap();
    s.conn()
        .execute("UPDATE dataset_items SET status='approved', approved_by='pessoa', approved_ns=1, tainted_override=1", [])
        .unwrap();
    for f in [Format::Jsonl, Format::Langfuse] {
        let e = export(&s, f);
        // the approved text goes out, and the file says so
        assert!(e.contains(M) && e.contains("\"approved_items_included\":true"));
        assert!(!e.contains("Maria"), "{e}");
        println!(
            "P4c {f:?}: content_included:false={} nome do conjunto={} descricao={} texto do item={}",
            e.contains("\"content_included\":false"),
            e.contains("Processo da Maria Souza"),
            e.contains("divorcio da Maria"),
            e.contains(M)
        );
    }
}

/// Only the receiver's own signal says what the person did: a file may bring a score with the same name.
#[test]
fn a_yes_of_another_source_is_not_a_signal() {
    use train_curate::candidates::Signals;
    let (_d, mut s) = open();
    put(&mut s, norm(&[chat(1), root(1)]), me());
    let score = |id: &str, name: &str, source| Score {
        id: id.into(),
        trace_id: TraceId::from_slice(&[1; 16]).unwrap(),
        observation_id: None,
        name: name.into(),
        value: ScoreValue::Bool(true),
        source,
        comment: None,
        ts_ns: 1,
    };
    let other = [ScoreSource::Imported, ScoreSource::Api, ScoreSource::Annotation, ScoreSource::Eval];
    for (i, src) in other.into_iter().enumerate() {
        s.add_scores(&[score(&format!("a{i}"), "approval", src), score(&format!("b{i}"), "thumbs", src)]).unwrap();
    }
    assert_eq!(Signals::of(&det(&s, 1)), Signals::default());
    s.add_scores(&[score("c", "approval", ScoreSource::Signal)]).unwrap();
    assert_eq!(Signals::of(&det(&s, 1)).approval, Some(true));
}
