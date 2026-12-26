//! Decisões do contrato com o produtor (kalango-agente): níveis, aprovação automática, extras, ordem dos spans.
mod common;
use common::*;
use std::os::unix::fs::MetadataExt;
use std::time::Duration;
use train_core::*;
use train_ingest::normalize::{normalize, NormConfig};
use train_ingest::otlp::*;
use train_store::TraceFilter;

fn norm(req: &ExportTraceServiceRequest) -> train_ingest::Normalized {
    normalize(req, &NormConfig::default())
}

#[test]
fn agent_levels_are_mapped_and_auto_approval_and_extras_kept() {
    // o nível do agente é guardado como veio (D5/E2E-1): nada de traduzir para read/write
    for (agent, want) in [
        ("observar", "observar"),
        ("usuario", "usuario"),
        ("sistema", "sistema"),
        ("total", "total"),
        ("read", "read"),
    ] {
        let mut t = tool_span(1, 3, 1, 700, "x");
        t.attributes
            .retain(|k| k.key != "kalango.tool.level" && k.key != "kalango.approval");
        t.attributes.push(kv_str("kalango.tool.level", agent));
        t.attributes.push(kv_str("kalango.approval", "approved"));
        t.attributes.push(kv_bool("kalango.approval.auto", true));
        t.attributes.push(kv_str("kalango.gate", "politica-7"));
        t.attributes.push(kv_str("kalango.block.rule", "regra-2"));
        t.attributes
            .push(kv_bool("kalango.secret_in_context", true));
        let n = norm(&request(res("metadata"), vec![t]));
        let o = &n.items[0].obs;
        assert_eq!(o.tool_level.as_deref(), Some(want), "{agent}");
        assert_eq!(o.approval, Some(Approval::Approved));
        assert_eq!(o.metadata["approval_auto"], true);
        let attrs = &o.metadata["attrs"];
        assert_eq!(attrs["kalango.gate"], "politica-7");
        assert_eq!(attrs["kalango.block.rule"], "regra-2");
        assert_eq!(attrs["kalango.secret_in_context"], true);
        assert!(o.metadata.get("agent_level").is_none(), "{agent}");
        assert!(n.scores.iter().any(|s| s.name == "tool_approval"));
    }
}

#[test]
fn root_extras_land_in_trace_metadata_and_blocked_event_span() {
    let mut root = root_span(1, 50);
    root.attributes.push(kv_strs("kalango.gates", &["a", "b"]));
    root.attributes.push(kv_bool("kalango.flow.draft", true));
    root.attributes.push(kv_int("kalango.redactions", 3));
    root.attributes.push(kv_int("kalango.model_calls", 2));
    root.attributes.push(kv_int("kalango.tool_calls", 1));
    root.attributes
        .push(kv_int("kalango.input.omitted_messages", 12));
    let ev = span(
        1,
        5,
        Some(1),
        "kalango.event",
        60,
        90,
        vec![
            kv_str("kalango.event.name", "blocked"),
            kv_str("kalango.block.rule", "r"),
            kv_str("kalango.gate", "g"),
        ],
    );
    let n = norm(&request(res("metadata"), vec![root, ev]));
    let tf = n.items[0].root.as_ref().unwrap();
    assert_eq!(tf.metadata["attrs"]["kalango.redactions"], 3);
    assert_eq!(tf.metadata["attrs"]["kalango.input.omitted_messages"], 12);
    assert_eq!(tf.metadata["attrs"]["kalango.flow.draft"], true);
    assert_eq!(tf.metadata["attrs"]["kalango.model_calls"], 2);
    assert_eq!(
        n.items[1].obs.kind,
        ObsKind::Event,
        "evento 'blocked' com duração continua sendo evento"
    );
    assert_eq!(
        n.items[1].obs.metadata["attrs"]["kalango.event.name"],
        "blocked"
    );
}

#[test]
fn producer_omitted_string_form_is_stored_verbatim() {
    let omitted = "[omitted: 70000 bytes, sha256 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08]";
    let mut t = tool_span(1, 3, 1, 700, "ler");
    t.attributes.push(kv_bool("kalango.truncated", true));
    t.events = vec![event("kalango.tool.result", vec![kv_str("body", omitted)])];
    let n = norm(&request(res("content"), vec![root_span(1, 50), t]));
    let o = &n.items[1].obs;
    assert_eq!(o.output.as_deref(), Some(omitted));
    assert_eq!(o.metadata["producer_truncated"], true);
    assert_eq!(
        n.stats.secrets_redacted, 0,
        "o sha256 não pode virar [REDACTED]"
    );
}

#[test]
fn per_span_content_budget_is_256_kib() {
    let mut chat = chat_span(1, 2, 1, 100);
    chat.events = (0..60)
        .map(|i| {
            event(
                "gen_ai.user.message",
                vec![kv_str("content", &format!("{i}{}", "y".repeat(60_000)))],
            )
        })
        .collect();
    let n = norm(&request(res("content"), vec![root_span(1, 50), chat]));
    let input = n.items[1].obs.input.as_deref().unwrap();
    assert!(input.len() < 256 * 1024 + 60 * 80, "{}", input.len());
    assert!(n.stats.truncated >= 1);
}

#[test]
fn children_first_root_last_in_separate_posts_assemble_one_tree() {
    let env = Env::new();
    let d = env.start();
    let mut tool_mail = tool_span(1, 3, 1, 700, "ler_email");
    tool_mail
        .attributes
        .retain(|k| k.key != "kalango.provenance");
    tool_mail
        .attributes
        .push(kv_str("kalango.provenance", "external:mail"));
    let after = chat_span(1, 4, 1, 900);
    let before = chat_span(1, 2, 1, 100);
    // ordem de término: antes, ferramenta, depois, raiz por último; cada uma num POST
    for s in [before, tool_mail, after] {
        assert_eq!(
            post_proto(&env.sock, &request(res("metadata"), vec![s])),
            200
        );
    }
    assert!(d.wait_idle(Duration::from_secs(5)));
    {
        let s = env.read_store();
        let rows = s
            .list_traces(&TraceFilter::default(), 10, None)
            .unwrap()
            .rows;
        assert_eq!(rows.len(), 1);
        assert!(rows[0].incomplete, "sem a raiz o rastro está incompleto");
        assert_eq!(
            s.list_traces(
                &TraceFilter {
                    incomplete: Some(true),
                    ..Default::default()
                },
                10,
                None
            )
            .unwrap()
            .rows
            .len(),
            1
        );
    }
    assert_eq!(
        post_proto(&env.sock, &request(res("metadata"), vec![root_span(1, 50)])),
        200
    );
    assert!(d.wait_idle(Duration::from_secs(5)));
    let s = env.read_store();
    let rows = s
        .list_traces(&TraceFilter::default(), 10, None)
        .unwrap()
        .rows;
    assert_eq!(rows.len(), 1);
    assert!(!rows[0].incomplete);
    assert_eq!(
        (
            rows[0].name.as_str(),
            rows[0].session_id.as_deref(),
            rows[0].obs_count
        ),
        ("kalango.turn", Some("s-1"), 4)
    );
    assert!(rows[0].taint.contains(ExternalKind::Mail));
    let d = s.get_trace(&rows[0].id.to_hex()).unwrap().unwrap();
    let tree = train_store::build_tree(&d.observations);
    assert_eq!(tree.len(), 1);
    assert_eq!(tree[0].children.len(), 3);
    let by = |n: u8| {
        d.observations
            .iter()
            .find(|o| o.id.as_bytes()[0] == n)
            .unwrap()
    };
    assert!(
        by(2).taint.is_empty(),
        "geração anterior à fonte externa segue limpa mesmo chegando antes da raiz"
    );
    assert!(!by(4).taint.is_empty());
    assert!(!by(1).taint.is_empty());
}

#[test]
fn socket_path_resolution_and_override() {
    use std::ffi::OsString;
    use train_ingest::server::socket_path_from;
    let env = |pairs: Vec<(&'static str, &'static str)>| {
        move |k: &str| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| OsString::from(v))
        }
    };
    assert_eq!(
        socket_path_from(env(vec![("XDG_RUNTIME_DIR", "/run/user/1000")])).unwrap(),
        std::path::PathBuf::from("/run/user/1000/kalango/traind.sock")
    );
    assert_eq!(
        socket_path_from(env(vec![
            ("XDG_RUNTIME_DIR", "/run/user/1000"),
            ("KALANGO_TRAIND_SOCKET", "/tmp/x/s.sock")
        ]))
        .unwrap(),
        std::path::PathBuf::from("/tmp/x/s.sock")
    );
    assert!(
        socket_path_from(env(vec![])).is_none(),
        "sem XDG_RUNTIME_DIR e sem override: não sobe (nunca /tmp)"
    );
    assert!(socket_path_from(env(vec![("KALANGO_TRAIND_SOCKET", "")])).is_none());
}

#[test]
fn unsafe_socket_directories_are_refused_not_chmodded() {
    use std::os::unix::fs::PermissionsExt;
    let env = Env::new();
    let shared = env.dir.path().join("compartilhada");
    std::fs::create_dir(&shared).unwrap();
    std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut cfg = env.config();
    cfg.server.socket_path = shared.join("s.sock");
    assert!(train_ingest::start(cfg).is_err());
    assert_eq!(
        std::fs::metadata(&shared).unwrap().mode() & 0o777,
        0o755,
        "pasta alheia não é alterada"
    );
}
