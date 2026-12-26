//! View models and data reads over a temporary store filled with the invented sample of [`crate::sample`]
//! (ingested by the same normalizer the daemon uses). Nothing here touches the real home, the real traces or a
//! display (except the GTK smoke test, which is `#[ignore]` and asks for `KALANGO_TRAIN_GTK=1`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use train_core::{ObsKind, Provenance, Taint};
use train_ingest::normalize::{normalize, NormConfig};
use train_store::config::Config;
use train_store::{Store, StoreOptions};

use crate::{actions, data};
use crate::sample;
use crate::vm::{self, ContentView, Filters, Period, TaintFilter, Tone};

const HOUR: i64 = 3_600_000_000_000;

/// A store in a temporary folder with the sample ingested `now`; returns the folder and the data dir.
fn sample_store(now: i64) -> (tempfile::TempDir, PathBuf) {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("kalango/train");
    let mut s = Store::open(&dir).unwrap();
    for req in sample::requests(now) {
        let r = train_ingest::otlp::request_from_json(&req).expect("OTLP da amostra");
        let n = normalize(&r, &NormConfig::default());
        assert_eq!(n.stats.invalid_spans, 0, "a amostra segue o contrato");
        s.ingest(&n.items, &n.scores).unwrap();
    }
    (d, dir)
}

fn ro(dir: &Path) -> Store {
    let mut o: StoreOptions = Config::load(dir).store_options();
    o.read_only = true;
    Store::open_with(dir, o).unwrap()
}

/// Local noon of today: the sample's "minutes ago" and "hours ago" stay inside today whatever time the tests run.
fn now() -> i64 {
    data::local_day_start(train_core::time::now_ns()) + 12 * HOUR
}

fn detail(s: &Store, n: u32) -> data::Detail {
    data::load_detail(s, &sample::trace_hex(n))
        .unwrap()
        .expect("rastro da amostra")
}

fn page(s: &Store, f: &Filters) -> Vec<String> {
    data::load_page(s, &f.to_store(now()), 100, None)
        .unwrap()
        .items
        .iter()
        .map(|i| i.row.id.to_hex())
        .collect()
}

#[test]
fn the_call_tree_is_assembled_in_time_order_with_a_proportional_cascade() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let s = ro(&dir);
    let d = detail(&s, 1);
    let rows = vm::flatten_tree(&d.detail, &HashSet::new());
    assert_eq!(rows.len(), 6, "root + 3 model calls + 2 tools");
    assert_eq!(rows[0].depth, 0);
    assert!(rows[0].has_children);
    assert!(rows[1..].iter().all(|r| r.depth == 1));
    let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names[2], "buscar_arquivo");
    assert_eq!(names[4], "enviar_email");
    // offsets grow with the start, every bar fits in the track
    for w in rows[1..].windows(2) {
        assert!(w[0].offset <= w[1].offset);
    }
    for r in &rows {
        assert!(r.offset >= 0.0 && r.offset + r.width <= 1.0 + 1e-9, "{r:?}");
    }
    assert!(
        (rows[0].width - 1.0).abs() < 0.01,
        "the root spans the trace"
    );
    // tones: model calls accent, a read without approval teal, an approved write gold
    assert_eq!(rows[1].tone, Tone::Accent);
    assert_eq!(rows[2].tone, Tone::Ok);
    assert_eq!(rows[4].tone, Tone::Warn);
    assert!(rows[4].subtitle.contains("write") && rows[4].subtitle.contains("approval"));
    assert!(rows[2].subtitle.contains("read"));
    // collapsing the root hides its children
    let mut collapsed = HashSet::new();
    collapsed.insert(rows[0].id);
    let c = vm::flatten_tree(&d.detail, &collapsed);
    assert_eq!(c.len(), 1);
    assert!(c[0].collapsed);
}

#[test]
fn a_trace_without_its_root_is_listed_as_in_progress_with_its_children() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let s = ro(&dir);
    let d = detail(&s, 20);
    assert!(d.detail.row.incomplete);
    assert_eq!(d.detail.row.state, train_store::RunState::Running);
    let (title, _, running) = vm::progress_notice(&d.detail).unwrap();
    assert_eq!((title, running), ("In progress", true));
    let rows = vm::flatten_tree(&d.detail, &HashSet::new());
    assert_eq!(rows.len(), 2, "the two children become roots");
    // with the root there, what is missing is the parent of a call
    let mut early = d.detail.clone();
    early.observations[0].parent_id = None;
    assert!(vm::progress_notice(&early).unwrap().1.starts_with("The root has ended"));
    let f = Filters {
        incomplete_only: true,
        ..Default::default()
    };
    assert_eq!(page(&s, &f), vec![sample::trace_hex(20)]);
    let items = data::load_page(&s, &f.to_store(t), 10, None).unwrap().items;
    assert!(vm::row_view(&items[0]).name.contains("in progress"));
}

#[test]
fn filters_by_tool_model_taint_score_period_and_text() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let s = ro(&dir);
    let all = page(&s, &Filters::default());
    assert_eq!(all.len(), 15);
    let tool = page(
        &s,
        &Filters {
            tool: Some("enviar_email".into()),
            ..Default::default()
        },
    );
    assert_eq!(tool, vec![sample::trace_hex(1)]);
    let tainted = page(
        &s,
        &Filters {
            taint: TaintFilter::Tainted,
            ..Default::default()
        },
    );
    for n in [4, 5, 8] {
        assert!(
            tainted.contains(&sample::trace_hex(n)),
            "{n} has outside content"
        );
    }
    assert!(!tainted.contains(&sample::trace_hex(1)));
    let clean = page(
        &s,
        &Filters {
            taint: TaintFilter::Clean,
            ..Default::default()
        },
    );
    assert_eq!(clean.len() + tainted.len(), all.len());
    let scored = page(
        &s,
        &Filters {
            has_score: true,
            ..Default::default()
        },
    );
    assert!(scored.contains(&sample::trace_hex(1)));
    assert!(
        !scored.contains(&sample::trace_hex(2)),
        "no signal on turn 2"
    );
    let approved = page(
        &s,
        &Filters {
            min_score: Some(("approval".into(), 1.0)),
            ..Default::default()
        },
    );
    assert!(approved.contains(&sample::trace_hex(1)));
    assert!(
        !approved.contains(&sample::trace_hex(6)),
        "turn 6 was denied"
    );
    let today = page(
        &s,
        &Filters {
            period: Period::Today,
            ..Default::default()
        },
    );
    assert!(today.contains(&sample::trace_hex(1)));
    assert!(!today.contains(&sample::trace_hex(14)), "six days ago");
    let model = page(
        &s,
        &Filters {
            model: Some("lfm3-1.7b-q8_0".into()),
            ..Default::default()
        },
    );
    assert!(model.len() >= 10);
    let text = page(
        &s,
        &Filters {
            text: "buscar_na_web".into(),
            ..Default::default()
        },
    );
    assert_eq!(text, vec![sample::trace_hex(4)]);
    let f = Filters {
        tool: Some("x".into()),
        has_score: true,
        ..Default::default()
    };
    assert_eq!(f.active(), 2);
}

#[test]
fn outside_content_shows_as_external_with_its_kinds() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let s = ro(&dir);
    let items = data::load_page(&s, &Filters::default().to_store(t), 100, None)
        .unwrap()
        .items;
    let row = |n: u32| {
        let it = items
            .iter()
            .find(|i| i.row.id.to_hex() == sample::trace_hex(n))
            .unwrap();
        vm::row_view(it)
    };
    let web = row(4);
    assert!(web.tainted);
    assert_eq!(web.provenance.tone, Tone::Error);
    assert_eq!(web.provenance.text, "External");
    assert!(web.provenance.tooltip.as_deref().unwrap().contains("web"));
    let mail = row(5);
    assert!(mail
        .provenance
        .tooltip
        .as_deref()
        .unwrap()
        .contains("e-mail"));
    let paste = row(8);
    assert!(paste.tainted, "pasted text taints the turn");
    assert!(paste
        .provenance
        .tooltip
        .as_deref()
        .unwrap()
        .contains("pasted text"));
    let local = row(1);
    assert_eq!(
        (local.provenance.text.as_str(), local.provenance.tone),
        ("Local", Tone::Ok)
    );
    assert_eq!(row(6).provenance.text, "System", "the kalangod service");
    // the web tool says where its content came from; the model call after it carries the taint
    let d = detail(&s, 4);
    let tool = d
        .detail
        .observations
        .iter()
        .find(|o| o.tool_name.as_deref() == Some("buscar_na_web"))
        .unwrap();
    assert_eq!(
        tool.provenance,
        Provenance::External(train_core::ExternalKind::Web)
    );
    let v = vm::observation_view(&d.detail, tool.id, false).unwrap();
    assert!(v
        .chips
        .iter()
        .any(|c| c.text == "web" && c.tone == Tone::Error));
    let last = d
        .detail
        .observations
        .iter()
        .filter(|o| o.kind == ObsKind::Generation)
        .max_by_key(|o| o.start_ns)
        .unwrap();
    let v = vm::observation_view(&d.detail, last.id, false).unwrap();
    assert!(
        v.chips.iter().any(|c| c.text == "context: web"),
        "{:?}",
        v.chips
    );
    assert_eq!(vm::external_kind(train_core::ExternalKind::Mail), "e-mail");
    assert!(!Taint::of(train_core::ExternalKind::Paste).is_empty());
    let kv = vm::inspector(&d);
    assert!(kv
        .iter()
        .any(|(k, v)| k == "Provenance" && v.contains("web")));
}

/// The inspector says how many passages of the request were pasted (where, never what), and only when there are any.
#[test]
fn the_inspector_counts_the_pasted_passages() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let s = ro(&dir);
    let pasted = detail(&s, 8);
    assert_eq!(vm::paste_count(&pasted.detail), Some(1));
    assert!(vm::inspector(&pasted)
        .iter()
        .any(|(k, v)| k == "Pasted" && v == "1 pasted passage"));
    let typed = detail(&s, 1);
    assert_eq!(vm::paste_count(&typed.detail), None);
    assert!(!vm::inspector(&typed).iter().any(|(k, _)| k == "Pasted"));
}

/// The receiver strips content sent in metadata mode, and the view never shows text of a metadata-only trace even
/// when a (damaged or edited) row has it.
#[test]
fn metadata_only_never_shows_content() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let s = ro(&dir);
    for n in [2, 3] {
        let d = detail(&s, n);
        assert_eq!(vm::privacy_mode(&d.detail), "metadata");
        for o in &d.detail.observations {
            let v = vm::observation_view(&d.detail, o.id, true).unwrap();
            assert!(
                matches!(v.content, ContentView::MetadataOnly { .. }),
                "{v:?}"
            );
            let shown = format!("{v:?}");
            assert!(!shown.contains("TEXTO-QUE-NUNCA-PODE-APARECER"), "{shown}");
        }
    }
    // what metadata mode does keep is shown: the lengths the producer sent
    let d = detail(&s, 2);
    let chat = d
        .detail
        .observations
        .iter()
        .find(|o| o.kind == ObsKind::Generation)
        .unwrap();
    match vm::observation_view(&d.detail, chat.id, false)
        .unwrap()
        .content
    {
        ContentView::MetadataOnly { facts } => {
            assert!(facts.iter().any(|(_, v)| v.contains("212")), "{facts:?}");
            assert!(facts.iter().any(|(_, v)| v.contains("<1")), "{facts:?}");
        }
        other => panic!("{other:?}"),
    }
    // defence in depth: text in a metadata-only trace's row is still not shown
    let mut tampered = d.detail.clone();
    for o in &mut tampered.observations {
        o.input = Some("SEGREDO-ADULTERADO".into());
        o.output = Some("SEGREDO-ADULTERADO".into());
    }
    for o in &tampered.observations {
        let v = vm::observation_view(&tampered, o.id, true).unwrap();
        assert!(!format!("{v:?}").contains("SEGREDO-ADULTERADO"));
    }
}

#[test]
fn content_mode_shows_messages_links_approvals_and_cuts_long_text() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let s = ro(&dir);
    let d = detail(&s, 1);
    let obs = &d.detail.observations;
    let tool = obs
        .iter()
        .find(|o| o.tool_name.as_deref() == Some("buscar_arquivo"))
        .unwrap();
    let v = vm::observation_view(&d.detail, tool.id, false).unwrap();
    match &v.content {
        ContentView::Shown { input, output, .. } => {
            assert!(input[0].text.contains("gastos-novembro"));
            assert!(output[0].text.contains("~/Documentos"));
        }
        other => panic!("{other:?}"),
    }
    assert!(v
        .facts
        .iter()
        .any(|(k, val)| k == "access" && val == "read"));
    assert!(v.links.iter().any(|l| l.text.starts_with("result used by")));
    let reader = obs
        .iter()
        .find(|o| o.metadata.get("tool_result_ids").is_some())
        .unwrap();
    let v = vm::observation_view(&d.detail, reader.id, false).unwrap();
    assert!(v
        .links
        .iter()
        .any(|l| l.text == "received the result of buscar_arquivo" && l.target == tool.id));
    let send = obs
        .iter()
        .find(|o| o.tool_name.as_deref() == Some("enviar_email"))
        .unwrap();
    let v = vm::observation_view(&d.detail, send.id, false).unwrap();
    // the moment the person answered: the call's start plus the approval's latency (1,18 s)
    assert_eq!(
        v.approval,
        Some(format!(
            "approved by the person at {}",
            vm::clock(send.start_ns + 1_180_000_000)
        ))
    );
    assert!(v
        .facts
        .iter()
        .any(|(k, val)| k == "access" && val == "write"));
    // denied, automatic and secret
    let d6 = detail(&s, 6);
    for o in &d6.detail.observations {
        let v = vm::observation_view(&d6.detail, o.id, true).unwrap();
        assert!(!format!("{v:?}").contains("NUNCA-GUARDAR-SEGREDO"));
        match o.tool_name.as_deref() {
            Some("mover_arquivos") => {
                assert_eq!(
                    v.approval,
                    Some(format!(
                        "denied by the person at {}",
                        vm::clock(o.start_ns + 2_400_000_000)
                    ))
                )
            }
            Some("ler_cofre") => {
                assert_eq!(
                    v.approval.as_deref(),
                    Some("approved automatically (policy)")
                );
                assert_eq!(v.content, ContentView::Secret);
            }
            _ => {}
        }
    }
    // a long answer is cut to 600 characters until "Expandir tudo"
    let d5 = detail(&s, 5);
    let long = d5
        .detail
        .observations
        .iter()
        .find(|o| o.kind == ObsKind::Generation)
        .unwrap();
    match vm::observation_view(&d5.detail, long.id, false)
        .unwrap()
        .content
    {
        ContentView::Shown {
            output, truncated, ..
        } => {
            assert!(truncated);
            assert!(output[0].text.chars().count() <= vm::PREVIEW_CHARS + 1);
        }
        other => panic!("{other:?}"),
    }
    match vm::observation_view(&d5.detail, long.id, true)
        .unwrap()
        .content
    {
        ContentView::Shown {
            output, truncated, ..
        } => {
            assert!(!truncated);
            assert!(output[0].text.chars().count() > vm::PREVIEW_CHARS);
        }
        other => panic!("{other:?}"),
    }
    // the model error shows its cause
    let d7 = detail(&s, 7);
    let e = d7
        .detail
        .observations
        .iter()
        .find(|o| o.kind == ObsKind::Generation)
        .unwrap();
    let v = vm::observation_view(&d7.detail, e.id, false).unwrap();
    assert!(v
        .facts
        .iter()
        .any(|(k, val)| k == "status" && val.contains("não respondeu")));
}

#[test]
fn rows_scores_and_numbers_read_as_the_design() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let s = ro(&dir);
    let items = data::load_page(&s, &Filters::default().to_store(t), 100, None)
        .unwrap()
        .items;
    let one = items
        .iter()
        .find(|i| i.row.id.to_hex() == sample::trace_hex(1))
        .unwrap();
    let r = vm::row_view(one);
    assert_eq!(r.duration, "3,8\u{a0}s");
    assert_eq!(r.tokens, "3\u{a0}474", "812+64 + 1090+288 + 1180+40");
    assert_eq!(r.scores[0].text, "approved");
    assert_eq!(r.approval, "approved");
    assert!(r.meta_line.contains(" · 3,8\u{a0}s · "));
    let denied = items
        .iter()
        .find(|i| i.row.id.to_hex() == sample::trace_hex(6))
        .unwrap();
    assert_eq!(vm::row_view(denied).approval, "denied");
    assert_eq!(vm::row_view(denied).scores[0].tone, Tone::Error);
    assert_eq!(vm::thousands(1284), "1\u{a0}284");
    assert_eq!(vm::thousands(-1_000_000), "-1\u{a0}000\u{a0}000");
    assert_eq!(vm::bytes(41 * (1 << 30)), "41\u{a0}GB");
    assert_eq!(vm::bytes(3 * (1 << 20) / 2), "1,5\u{a0}MB");
    assert_eq!(vm::duration(120_000_000), "120\u{a0}ms");
    assert_eq!(vm::duration(124 * 1_000_000_000), "2\u{a0}min 04\u{a0}s");
    assert_eq!(
        vm::short_hex("0123456789abcdef0123456789abcdef"),
        "0123…cdef"
    );
}

#[test]
fn overview_sessions_generations_and_scores_come_from_the_store() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let s = ro(&dir);
    let o = data::load_overview(&s, &dir, t).unwrap();
    assert_eq!(o.totals.traces, 15);
    let today = page(
        &s,
        &Filters {
            period: Period::Today,
            ..Default::default()
        },
    );
    assert_eq!(o.today, today.len() as i64);
    assert!(o.today >= 7, "the recent turns are today: {}", o.today);
    assert_eq!(o.per_hour.iter().sum::<i64>(), o.today);
    assert_eq!(o.recent.len(), 5);
    assert_eq!(o.incomplete, 1);
    assert!(o.privacy_7d.content > 0 && o.privacy_7d.metadata > 0);
    assert!(o.file_bytes > 0);
    let sessions = data::load_sessions(&s, 50).unwrap();
    assert!(sessions.iter().any(|x| x.id == "s-41c2-planejamento"));
    let st = data::load_session_traces(&s, "s-41c2-planejamento").unwrap();
    assert!(st.items.len() >= 2);
    assert!(
        st.items[0].row.start_ns >= st.items[1].row.start_ns,
        "a session reads newest first, as the trace list"
    );
    assert_eq!(st.split, None, "no item of the session went to a split yet");
    let gens = data::load_generations(&s, t - 8 * 24 * HOUR, 100).unwrap();
    assert!(gens.len() >= 10);
    assert!(gens.iter().all(|g| g.model.is_some()));
    let scores = data::load_scores(&s, t, 7).unwrap();
    let approval = scores.iter().find(|x| x.name == "approval").unwrap();
    assert!(approval.total >= 4);
    assert_eq!(approval.per_day.len(), 7);
    assert_eq!(approval.per_day.iter().sum::<i64>(), approval.total);
}

#[test]
fn erasing_everything_leaves_no_trace_and_the_reader_sees_it() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let msg = crate::actions::erase_all(&dir).unwrap();
    assert!(msg.contains("15"), "{msg}");
    let s = ro(&dir);
    assert_eq!(s.totals().unwrap().traces, 0);
    assert!(page(&s, &Filters::default()).is_empty());
}

/// Opens the real window over the sample store and lets it run for a moment (needs a display).
/// `KALANGO_TRAIN_GTK=1 cargo test -p kalango-train-app gtk_smoke -- --ignored --test-threads=1`
#[test]
#[ignore]
fn gtk_smoke() {
    if std::env::var("KALANGO_TRAIN_GTK").as_deref() != Ok("1") {
        eprintln!("defina KALANGO_TRAIN_GTK=1 (e um display) para rodar");
        return;
    }
    let t = now();
    let (_d, dir) = sample_store(t);
    gtk::init().expect("GTK precisa de um display");
    use gtk::prelude::*;
    let app = gtk::Application::new(None::<&str>, gtk::gio::ApplicationFlags::NON_UNIQUE);
    app.register(None::<&gtk::gio::Cancellable>).unwrap();
    crate::ui::build(&app, dir);
    let ctx = gtk::glib::MainContext::default();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while std::time::Instant::now() < until {
        ctx.iteration(false);
    }
    let windows = app.windows();
    assert_eq!(windows.len(), 1);
    assert!(windows[0].is_visible());
    windows[0].close();
}

/// The curation pages read real rows: datasets with items by status (one with outside content), the queue, and
/// the prompt names the sample's agent reported. Every item here is invented.
#[test]
fn curation_reads_datasets_queue_and_prompts_from_the_store() {
    use train_core::privacy::{Item, ItemContent, ItemMeta};
    use train_core::{DatasetKind, ExternalKind, TraceId};
    let (_d, dir) = sample_store(now());
    {
        let mut s = Store::open(&dir).unwrap();
        let ds = s
            .create_dataset("uso-proprio", DatasetKind::Sft, None)
            .unwrap();
        let v = s.latest_version(ds.id).unwrap();
        let mk = |id: &str, p: Provenance, taint: Taint| {
            Item::new(
                ItemMeta {
                    id: id.into(),
                    source_trace: Some(TraceId::from_hex(&sample::trace_hex(1)).unwrap()),
                    source_obs: None,
                    provenance: p,
                    taint,
                    split: None,
                },
                ItemContent {
                    input: "pergunta inventada".into(),
                    expected_output: None,
                    metadata: serde_json::Value::Null,
                },
            )
        };
        s.save_candidate(v.id, &mk("item-a", Provenance::User, Taint::NONE))
            .unwrap();
        s.save_candidate(
            v.id,
            &mk(
                "item-b",
                Provenance::External(ExternalKind::Mail),
                Taint::of(ExternalKind::Mail),
            ),
        )
        .unwrap();
    }
    let c = data::load_curation(&ro(&dir)).unwrap();
    assert_eq!(c.datasets.len(), 1);
    let d = &c.datasets[0];
    assert_eq!((d.name.as_str(), d.candidate, d.approved, d.external), ("uso-proprio", 2, 0, 1));
    assert_eq!((c.pending_total, c.pending_external, c.pending.len()), (2, 1, 2));
    assert!(c.pending.iter().any(|i| i.id == "item-b" && i.tainted));
    assert!(c.pending.iter().any(|i| i.id == "item-a" && !i.tainted));
    // what is approved is the whole text: so is what the review shows
    let long = format!("{}fim", "a".repeat(30_000));
    Store::open(&dir).unwrap().conn().execute("UPDATE dataset_items SET input=?1, expected_output=?1 WHERE id='item-a'", [&long]).unwrap();
    let whole = data::load_curation(&ro(&dir)).unwrap().pending.into_iter().find(|i| i.id == "item-a").unwrap();
    assert!(whole.input == long && whole.output.as_deref() == Some(long.as_str()), "the review shows only a part");
    // the list under "Candidatos", the queue and their counts say the same, also when the turn is held back (1: a secret, 2: cut)
    for (withheld, traces, items) in [(0, 1, 2), (1, 0, 0), (2, 0, 0), (0, 1, 2)] {
        Store::open(&dir)
            .unwrap()
            .conn()
            .execute("UPDATE traces SET withheld=?1 WHERE id=(SELECT source_trace FROM dataset_items LIMIT 1)", [withheld])
            .unwrap();
        let s = ro(&dir);
        let f = train_store::TraceFilter { queued: true, ..Default::default() };
        let c = data::load_curation(&s).unwrap();
        let o = data::load_overview(&s, &dir, now()).unwrap();
        assert_eq!(s.list_traces(&f, 50, None).unwrap().rows.len(), traces, "{withheld}");
        assert_eq!((o.pending, c.pending_total, c.pending.len()), (items, items, items as usize), "{withheld}");
    }
    assert!(c.prompts.iter().any(|p| p.name == "sistema" && p.version == Some(7) && p.calls > 0));
    assert_eq!(c.prompt_versions_stored, 0, "o agente deste exemplo não manda o texto");
    let line = crate::vm_curation::queue_line(c.pending.iter().find(|i| i.id == "item-b").unwrap(), now());
    assert_eq!(line.chips.len(), 2);
}

/// A dataset goes through the app's own path: approved items, "Selar divisão" (splits by session, freezes the
/// evaluation), the contamination check against it, and the export without the contaminated item. Invented items.
#[test]
fn a_dataset_is_split_sealed_checked_and_exported_from_the_app() {
    use train_core::privacy::{Item, ItemContent, ItemMeta};
    use train_core::DatasetKind;
    let (_d, dir) = sample_store(now());
    // invented words, different in every item (no 13-word run, no similar text between two of them)
    let word = |i: usize, k: usize| {
        let mut h = ((i * 97 + k) as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (0..7)
            .map(|_| {
                h = h.rotate_left(7).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                (b'a' + (h >> 59) as u8 % 26) as char
            })
            .collect::<String>()
    };
    let text = |i: usize| format!("item {i} ") + &(0..18).map(|k| word(i, k)).collect::<Vec<_>>().join(" ");
    let name = "uso-proprio";
    let (ds, v) = {
        let mut s = Store::open(&dir).unwrap();
        let ds = s.create_dataset(name, DatasetKind::Sft, None).unwrap();
        let v = s.latest_version(ds.id).unwrap();
        (ds, v)
    };
    let add = |id: &str, session: &str, t: &str| {
        let item = Item::new(
            ItemMeta { id: id.into(), source_trace: None, source_obs: None, provenance: Provenance::User, taint: Taint::NONE, split: None },
            ItemContent {
                input: serde_json::json!({"messages": [{"role": "user", "content": t}]}).to_string(),
                expected_output: Some(serde_json::json!({"role": "assistant", "content": "feito"}).to_string()),
                metadata: serde_json::json!({"session_id": session, "quality": 0.9}),
            },
        );
        let scrubbed = train_curate::pipeline::scrub_candidate(item, &train_curate::PiiScrubber::new());
        let mut s = Store::open(&dir).unwrap();
        s.save_scrubbed(v.id, &scrubbed).unwrap();
        // the person's password typed a few minutes ago: an approval is made from it
        crate::actions::approve_item(&dir, id, false, &train_core::person::PasswordProof::for_tests("ana")).unwrap();
    };
    for i in 0..60 {
        add(&format!("it-{i}"), &format!("s-{i}"), &text(i));
    }
    let d = data::load_dataset_detail(&ro(&dir), name).unwrap();
    assert_eq!((d.approved, d.splits, d.frozen, d.contaminated.len()), (60, [0, 0, 0, 60], 0, 0));
    assert!(d.sample.iter().all(|i| i.title.contains("item ")), "{:?}", d.sample.first());

    let m = crate::actions::seal_split(&dir, v.id).unwrap();
    let d = data::load_dataset_detail(&ro(&dir), name).unwrap();
    assert_eq!(d.splits[3], 0, "todo item aprovado ganhou uma divisão");
    assert!(d.splits[0] > 30 && d.splits[2] > 0, "{:?}", d.splits);
    assert_eq!(d.frozen, d.splits[2], "{m}");
    assert!(d.contaminated.is_empty(), "{:?}", d.contaminated);
    let frozen = data::load_curation(&ro(&dir)).unwrap().datasets.into_iter().find(|x| x.sealed).unwrap();
    let f = data::load_dataset_detail(&ro(&dir), &frozen.name).unwrap();
    assert!(f.sealed && f.contaminated.is_empty() && f.versions.len() == 1);
    assert!(crate::actions::seal_split(&dir, f.version_id).is_err(), "uma versão selada não se sela de novo");

    // a new approved item that repeats a frozen one lands in training: the check finds it and training leaves it out
    let frozen_text = {
        let s = ro(&dir);
        let r = s.item_records(v.id, None).unwrap().into_iter().find(|r| r.split.as_deref() == Some("eval")).unwrap();
        serde_json::from_str::<serde_json::Value>(&r.input).unwrap()["messages"][0]["content"].as_str().unwrap().to_owned()
    };
    add("repetido", "s-nova", &frozen_text);
    Store::open(&dir).unwrap().set_split("repetido", Some("train")).unwrap();
    let d = data::load_dataset_detail(&ro(&dir), name).unwrap();
    assert_eq!(d.contaminated.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), ["repetido"]);
    // the report names the frozen item it repeats, by its position in the frozen set
    let against = d.contaminated[0].against.expect("the frozen item it repeats");
    assert!(against >= 1 && against as i64 <= d.frozen, "{against} de {}", d.frozen);
    let m = crate::actions::export_dataset(&dir, v.id, name, "sft", d.version).unwrap();
    assert!(m.contains('1'), "{m}");
    let out = std::fs::read_dir(crate::actions::default_export_dir(&dir)).unwrap().next().unwrap().unwrap().path();
    let train = std::fs::read_to_string(out.join("train.jsonl")).unwrap();
    assert_eq!(train.lines().count() as i64, d.splits[0] - 1);
    assert!(!train.contains("s-nova") && !train.contains(&frozen_text), "um item contaminado foi exportado");
    assert_eq!(ds.name, name);

    // the turn of a frozen item turns out to have a secret: its version says how many left, and counts the rest
    let total = f.versions[0].items;
    Store::open(&dir)
        .unwrap()
        .conn()
        .execute_batch(&format!(
            "DROP TRIGGER withheld_items_ins;
             INSERT INTO withheld_items(item_id,version_id,status,ts_ns,reason,row_hash)
               SELECT i.id, i.version_id, i.status, 1, 'secret', h.row_hash FROM dataset_items i
               JOIN seal_items h ON h.item_id=i.id AND h.version_id=i.version_id WHERE i.version_id={0} ORDER BY i.id LIMIT 1;
             UPDATE dataset_items SET input='', expected_output=NULL, metadata=NULL, reject_reason=NULL, scrub_report='{{}}',
               approved_by='-' WHERE id IN (SELECT item_id FROM withheld_items);",
            f.version_id
        ))
        .unwrap();
    let f = data::load_dataset_detail(&ro(&dir), &frozen.name).unwrap();
    assert_eq!((f.versions[0].items, f.versions[0].withheld, f.frozen_withheld), (total - 1, 1, 1));
    let row = data::load_curation(&ro(&dir)).unwrap().datasets.into_iter().find(|x| x.sealed).unwrap();
    assert_eq!((row.approved, row.withheld), (total - 1, 1));
}

/// A turn that was cut and nobody swept (the receiver is off): the lists say nothing of its words, only identifiers.
#[test]
fn the_lists_do_not_say_the_words_of_a_turn_that_has_not_ended() {
    let t = now();
    let (_d, dir) = sample_store(t);
    let s = Store::open(&dir).unwrap();
    s.conn()
        .execute_batch(
            "UPDATE observations SET tool_name='abrir zqxabacaxi' WHERE tool_name IS NOT NULL;
             UPDATE observations SET name='sobre zqxabacaxi', model='o zqxabacaxi' WHERE kind=1;
             UPDATE scores SET name='nota zqxabacaxi', value_text='de zqxabacaxi';
             UPDATE traces SET metadata=json_set(COALESCE(metadata,'{}'),'$.service','o zqxabacaxi');",
        )
        .unwrap();
    let said = |s: &Store| {
        let page = data::load_page(s, &Filters::default().to_store(t), 100, None).unwrap().items;
        let parts = [
            format!("{:?}", page.iter().map(|i| &i.tools).collect::<Vec<_>>()),
            format!("{:?}", page.iter().map(|i| &i.scores).collect::<Vec<_>>()),
            format!("{:?}", page.iter().map(|i| &i.service).collect::<Vec<_>>()),
            format!("{:?}", data::load_generations(s, 0, 500).unwrap()),
        ];
        parts.map(|p| p.contains("zqxabacaxi"))
    };
    assert_eq!(said(&s), [true; 4]);
    s.conn().execute("UPDATE traces SET run_state=1", []).unwrap();
    assert_eq!(said(&s), [false; 4]);
}

/// A store with no dataset: every curation list is empty (the pages show their honest empty states).
#[test]
fn curation_of_a_store_without_datasets_is_empty() {
    let (_d, dir) = sample_store(now());
    let c = data::load_curation(&ro(&dir)).unwrap();
    assert!(c.datasets.is_empty() && c.pending.is_empty() && c.pending_total == 0);
}

/// The list's one score chip: the strongest signal wins, `ok` when only the tools were allowed, nothing without
/// scores; the tooltip keeps every score.
#[test]
fn list_score_chip_sums_the_signals_up() {
    let sig = |name: &str, v: f64| data::ScoreBrief {
        name: name.into(),
        num: Some(v),
        text: None,
        kind: "bool".into(),
        source: train_core::ScoreSource::Signal,
    };
    assert_eq!(vm::score_summary(&[]), None);
    let ok = vm::score_summary(&[sig("tool_approval", 1.0)]).unwrap();
    assert_eq!((ok.text.as_str(), ok.tone), ("ok", Tone::Ok));
    let undone = vm::score_summary(&[sig("tool_approval", 1.0), sig("undo", 1.0)]).unwrap();
    assert_eq!((undone.text.as_str(), undone.tone), ("undone", Tone::Warn));
    assert!(undone.tooltip.unwrap().contains("tool approved"));
    let denied = vm::score_summary(&[sig("approval", 1.0), sig("tool_approval", 0.0)]).unwrap();
    assert_eq!((denied.text.as_str(), denied.tone), ("denied", Tone::Error));
    let edited = vm::score_summary(&[sig("approval", 1.0), sig("edited", 1.0)]).unwrap();
    assert_eq!(edited.text, "edited");
    assert_eq!(
        vm::score_summary(&[sig("approval", 1.0)]).unwrap().text,
        "approved"
    );
    assert_eq!(vm::turn_duration(900_000_000), "0,9\u{a0}s");
    assert_eq!(vm::turn_duration(3_800_000_000), "3,8\u{a0}s");
    assert_eq!(vm::turn_duration(40_000_000), "40\u{a0}ms");
}

/// The "Aprovação" column reads the dataset items made from each trace: pending, approved, left out (outside content
/// without an override, or rejected), or nothing.
#[test]
fn list_shows_where_a_trace_stands_in_the_queue() {
    use crate::data::QueueState;
    use train_core::privacy::{Item, ItemContent, ItemMeta};
    use train_core::{DatasetKind, TraceId};
    let it = |s: &str, taint: i64, over: i64| (s.to_owned(), taint, over);
    assert_eq!(QueueState::of(&[]), None);
    assert_eq!(
        QueueState::of(&[it("candidate", 0, 0)]),
        Some(QueueState::Pending)
    );
    assert_eq!(
        QueueState::of(&[it("scrubbed", 1, 0)]),
        Some(QueueState::Excluded)
    );
    assert_eq!(
        QueueState::of(&[it("scrubbed", 1, 1)]),
        Some(QueueState::Pending)
    );
    assert_eq!(
        QueueState::of(&[it("rejected", 0, 0)]),
        Some(QueueState::Excluded)
    );
    assert_eq!(
        QueueState::of(&[it("rejected", 0, 0), it("approved", 0, 0)]),
        Some(QueueState::Approved)
    );
    assert_eq!(vm::queue_label(Some(QueueState::Excluded)), "excluded");
    assert_eq!(vm::queue_label(None), "—");

    let (_d, dir) = sample_store(now());
    {
        let mut s = Store::open(&dir).unwrap();
        let ds = s
            .create_dataset("uso-proprio", DatasetKind::Sft, None)
            .unwrap();
        let v = s.latest_version(ds.id).unwrap();
        let item = Item::new(
            ItemMeta {
                id: "q1".into(),
                source_trace: Some(TraceId::from_hex(&sample::trace_hex(1)).unwrap()),
                source_obs: None,
                provenance: Provenance::User,
                taint: Taint::NONE,
                split: None,
            },
            ItemContent {
                input: "pergunta inventada".into(),
                expected_output: None,
                metadata: serde_json::Value::Null,
            },
        );
        s.save_candidate(v.id, &item).unwrap();
    }
    let s = ro(&dir);
    let items = data::load_page(&s, &Filters::default().to_store(now()), 100, None)
        .unwrap()
        .items;
    let one = sample::trace_hex(1);
    let row = items.iter().find(|i| i.row.id.to_hex() == one).unwrap();
    assert_eq!(row.queue, Some(QueueState::Pending));
    assert_eq!(vm::row_view(row).queue, "pending");
    assert!(items
        .iter()
        .filter(|i| i.row.id.to_hex() != one)
        .all(|i| i.queue.is_none()));
}

/// The "Limpo" view never shows part of a secret: the cleaning is the dataset's own, over the whole text.
#[test]
fn clean_view_keeps_no_piece_of_a_secret() {
    let out = vm::clean_texts(&["senha: ana@x.com!segredo9", r#"{"senha": "ana@x.com!segredo9"}"#]);
    for s in &out {
        assert!(!s.contains("segredo9") && !s.contains("ana@x.com"), "{s}");
    }
    let runs = vm::marker_runs(&out[0]);
    assert!(runs.iter().any(|(marker, _)| *marker), "{out:?}");
}

/// Long or marked content in the design's three-word chunks: the space between two chunks goes, a no-break space
/// (the thousands' separator) ends a word too and stays inside a chunk.
#[test]
fn content_chunks_follow_the_design() {
    let runs = vm::marker_runs(r#"{"para": "<EMAIL_1>", "assunto": "Relatório de gastos", "anexo": "gastos-2026.ods"}"#);
    let chunks: Vec<Vec<String>> = runs
        .iter()
        .map(|(m, p)| if *m { vec![(*p).to_owned()] } else { vm::word_chunks(p, 3) })
        .collect();
    assert_eq!(
        chunks.concat(),
        [
            r#"{"para": ""#,
            "<EMAIL_1>",
            r#"", "assunto": "Relatório"#,
            r#"de gastos", "anexo":"#,
            r#""gastos-2026.ods"}"#,
        ]
    );
    let cut = format!("[conteúdo grande: {} caracteres] Lorem ipsum dolor sit", vm::thousands(48_213));
    assert_eq!(
        vm::word_chunks(&cut, 3),
        ["[conteúdo grande: 48", "213 caracteres] Lorem", "ipsum dolor sit"]
    );
    assert!(vm::word_chunks("  ", 3).is_empty());
}

#[test]
fn the_markers_of_an_item_count_different_values_by_kind() {
    let m = data::markers(&[
        "para <EMAIL_1>, cópia <EMAIL_2> e <EMAIL_1> de novo; CPF <CPF_1>; em <USER>/Documentos",
        "{\"to\": \"<EMAIL_2>\", \"note\": \"<b>negrito</b> <EMAIL_x> <OUTRO_1>\"}",
    ]);
    assert_eq!(m, [("EMAIL".to_owned(), 2), ("CPF".to_owned(), 1), ("USER".to_owned(), 1)]);
}

/// A program that clicks the window does not know the person's password: approving an item and the "Train" click
/// (whose consent `actions::person` makes) refuse a proof older than a few minutes, and a wrong password gives no
/// proof at all. Nothing reaches the dataset.
#[test]
fn approving_and_training_need_the_password_typed_a_few_minutes_ago() {
    use train_core::person::{PasswordProof, PROOF_TTL};
    use train_core::privacy::{Item, ItemContent, ItemMeta};
    use train_core::DatasetKind;
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("dados");
    let v = {
        let mut s = Store::open(&dir).unwrap();
        let ds = s.create_dataset("uso-proprio", DatasetKind::Sft, None).unwrap();
        s.latest_version(ds.id).unwrap()
    };
    let item = Item::new(
        ItemMeta { id: "it-1".into(), source_trace: None, source_obs: None, provenance: Provenance::User, taint: Taint::NONE, split: None },
        ItemContent {
            input: serde_json::json!({"messages": [{"role": "user", "content": "abre a agenda"}]}).to_string(),
            expected_output: Some(serde_json::json!({"role": "assistant", "content": "feito"}).to_string()),
            metadata: serde_json::json!({"session_id": "s-1"}),
        },
    );
    let scrubbed = train_curate::pipeline::scrub_candidate(item, &train_curate::PiiScrubber::new());
    Store::open(&dir).unwrap().save_scrubbed(v.id, &scrubbed).unwrap();
    let stale = PasswordProof::for_tests_aged("ana", PROOF_TTL + std::time::Duration::from_secs(1));
    assert!(crate::actions::approve_item(&dir, "it-1", false, &stale).is_err());
    assert!(crate::actions::person(&stale).is_err(), "the Train click makes its consent here");
    assert!(PasswordProof::check("certamente-nao-e-a-senha-7f3a9c").is_err(), "a wrong password is no proof");
    let approved = Store::open(&dir).unwrap().item_records(v.id, Some(train_core::privacy::ItemStatus::Approved)).unwrap();
    assert!(approved.is_empty(), "nothing was approved");
    let fresh = PasswordProof::for_tests("ana");
    crate::actions::approve_item(&dir, "it-1", false, &fresh).unwrap();
    assert_eq!(crate::actions::person(&fresh).unwrap().approver(), "ana");
}

/// Consentimentos lists the trainings consented in the store (their records next to the runs, newest first) and keeps
/// its empty state only when there is none.
#[test]
fn the_consents_page_reads_the_runs_records() {
    use crate::vm_curation as vmc;
    let d = tempfile::tempdir().unwrap();
    assert!(vmc::training_consents(d.path()).is_empty());
    let runs = d.path().join("treinos");
    for (run, ts) in [("sft-ferramentas-v3", 2_000), ("sft-uso-proprio-v1", 3_000)] {
        std::fs::create_dir_all(runs.join(run)).unwrap();
        let record = serde_json::json!({
            "job_sha256": "ab",
            "base_model": "LiquidAI/LFM3-1.7B",
            "license": "LFM Open License v1.0\nTexto",
            "approver": "pessoa-de-teste",
            "ts_ns": ts,
            "origin": "app",
        });
        std::fs::write(runs.join(run).join("consentimento.json"), record.to_string()).unwrap();
    }
    // the run keeps the export card it trained on (train-runner's `estado.json`)
    std::fs::write(
        runs.join("sft-ferramentas-v3").join("estado.json"),
        serde_json::json!({"dataset": {"dataset": "ferramentas-v3", "version": 3, "train": 1840}}).to_string(),
    )
    .unwrap();
    // a run without a record (stopped before starting) and a broken record are not consents
    std::fs::create_dir_all(runs.join("sft-sem-registro")).unwrap();
    std::fs::create_dir_all(runs.join("sft-quebrado")).unwrap();
    std::fs::write(runs.join("sft-quebrado").join("consentimento.json"), "{").unwrap();
    let c = vmc::training_consents(d.path());
    assert_eq!(
        c.iter().map(|x| x.run.as_str()).collect::<Vec<_>>(),
        ["sft-uso-proprio-v1", "sft-ferramentas-v3"]
    );
    assert_eq!(c[0].license, "LFM Open License v1.0");
    assert_eq!(
        (c[0].base_model.as_str(), c[0].approver.as_str()),
        ("LiquidAI/LFM3-1.7B", "pessoa-de-teste")
    );
    // the design's audit columns: what, detail (the dataset, or the base model without a card), network, decision
    let rows = vmc::audit_rows(&vmc::audit(d.path(), &d.path().join("ambiente")), 10_000);
    assert_eq!(rows[0].what, "Training sft-uso-proprio-v1");
    assert_eq!(rows[0].detail, "LFM3-1.7B");
    assert_eq!(rows[1].detail, format!("ferramentas-v3 v3 · {} items", vm::thousands(1840)));
    assert_eq!((rows[1].network.as_str(), rows[1].decision.text.as_str()), ("network: none", "consented"));
    assert!(rows[0].tooltip.contains("LFM Open License v1.0") && rows[0].tooltip.contains("pessoa-de-teste"));
}

#[test]
fn an_agent_whose_name_is_held_back_is_not_called_by_its_hash() {
    assert_eq!(vm::trace_title("kalango.turn", Some("id-0123456789abcdef"), &[]), "conversation");
    assert_eq!(vm::trace_title("kalango.turn", Some("agente"), &[]), "conversation of agente");
}

#[test]
fn a_running_trace_says_what_it_is_doing_and_an_interrupted_one_says_it_stopped() {
    use train_core::{ObsKind, Observation, SpanId, SpanState, TraceId};
    use train_store::{Emitter, IngestObs, RunState, TraceFields};
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("d");
    let mut s = train_store::Store::open(&dir).unwrap();
    let start = train_core::time::now_ns() - 4_000_000_000;
    let send = |s: &mut train_store::Store, t: u8, who: Option<Emitter>| {
        let id = TraceId::from_slice(&[t; 16]).unwrap();
        let span = |n: u8, kind, name: &str, ms: (i64, Option<i64>)| {
            let mut o = Observation::new(id, SpanId::from_slice(&[n; 8]).unwrap(), kind, name);
            o.start_ns = start + ms.0 * 1_000_000;
            o.end_ns = ms.1.map_or(o.start_ns, |e| start + e * 1_000_000);
            if ms.1.is_none() {
                o.state = SpanState::Open;
            }
            if n > 1 {
                o.parent_id = SpanId::from_slice(&[1; 8]);
            }
            o
        };
        let items = [
            span(1, ObsKind::Agent, "kalango.turn", (0, None)),
            span(2, ObsKind::Generation, "plan", (100, Some(1000))),
            span(3, ObsKind::Generation, "answer", (2000, None)),
        ]
        .map(|obs| IngestObs {
            root: obs.parent_id.is_none().then(TraceFields::default),
            obs,
        });
        s.ingest_from(&items, &[], &[(3, who)]).unwrap();
        id.to_hex()
    };
    let running = send(&mut s, 1, Emitter::of_pid(std::process::id()));
    // a process that cannot exist: start 0
    let cut = send(&mut s, 2, Some(Emitter { pid: 1, start: 0 }));

    let det = data::load_detail(&s, &running).unwrap().unwrap().detail;
    let (title, text, live) = vm::progress_notice(&det).unwrap();
    assert!(live && title == "In progress" && text.contains("\"chat\"") && text.contains("tokens"), "{text}");
    let rows = vm::flatten_tree(&det, &HashSet::new());
    let got: Vec<_> = rows.iter().map(|r| (r.duration.as_str(), r.tokens.as_str())).collect();
    assert_eq!(got[0].0, "in progress");
    assert_eq!(got[2], ("in progress", "…"));
    assert_ne!(got[1].0, "in progress");
    // the open bars reach now, the end of the scale
    assert!(rows[0].width > 0.99, "{}", rows[0].width);
    assert!((rows[2].offset + rows[2].width - 1.0).abs() < 1e-6);
    assert!(rows[2].width > 0.3, "{}", rows[2].width);

    let det = data::load_detail(&s, &cut).unwrap().unwrap().detail;
    assert_eq!(det.row.state, RunState::Interrupted);
    let (title, _, live) = vm::progress_notice(&det).unwrap();
    assert_eq!((title, live), ("Interrupted", false));
    let rows = vm::flatten_tree(&det, &HashSet::new());
    assert_eq!(rows[2].duration, "interrupted");

    let only = Filters {
        incomplete_only: true,
        ..Default::default()
    };
    assert_eq!(page(&s, &only), vec![running]);
    let all = data::load_page(&s, &Filters::default().to_store(now()), 10, None).unwrap();
    let names: Vec<String> = all.items.iter().map(|i| vm::row_view(i).name).collect();
    assert_eq!(names.iter().filter(|n| n.contains("(in progress)")).count(), 1, "{names:?}");
    assert_eq!(names.iter().filter(|n| n.contains("(interrupted)")).count(), 1, "{names:?}");
}

#[test]
fn the_overview_counts_the_drops_of_today_in_traces() {
    let t = now();
    let (_d, dir) = sample_store(t);
    {
        let s = train_store::Store::open(&dir).unwrap();
        let date = train_store::day::local_date;
        s.add_counters(&[("dropped", 900), ("dropped_traces", 45)]).unwrap();
        s.add_daily_counters(date(t), &[("dropped_traces", 31), ("dropped", 620)]).unwrap();
        let yesterday = data::local_day_start(t) - 1;
        s.add_daily_counters(date(yesterday), &[("dropped_traces", 14)]).unwrap();
    }
    let o = data::load_overview(&ro(&dir), &dir, t).unwrap();
    assert_eq!(o.dropped_today, 31);
    assert_eq!((o.counters.dropped, o.counters.dropped_traces), (900, 45));
}

#[test]
fn the_stopped_receiver_says_since_when_only_if_known() {
    let d = tempfile::tempdir().unwrap();
    let since = || train_ingest::alive::last_alive_ns(d.path(), now());
    assert_eq!(since(), None);
    let t = data::local_day_start(now());
    std::fs::write(d.path().join("ultimo-sinal"), t.to_string()).unwrap();
    assert_eq!(since(), Some(t));
    assert_eq!(vm::session_clock(t, now()), vm::clock_hm(t), "today: the clock alone");
}

/// "Nova pontuação" and "Nova versão", by the path the dialogs take: scrubbed, kept, and read back by the pages.
#[test]
fn the_person_defines_gives_and_takes_back_a_score() {
    use train_core::{ScoreSource, ScoreValue};
    use train_store::registry::ScoreKind;
    let (_d, dir) = sample_store(now());
    let id = sample::trace_hex(1);
    assert!(detail(&ro(&dir), 1).score_defs.is_empty());
    actions::create_score(&dir, "clareza ana@exemplo.com", ScoreKind::Num { min: 0.0, max: 5.0 }).unwrap();
    assert!(actions::create_score(&dir, "undo", ScoreKind::Bool).is_err());
    let d = detail(&ro(&dir), 1);
    let name = d.score_defs[0].name.clone();
    assert!(name.starts_with("clareza <EMAIL"), "{name}");
    let card = |dir: &Path| {
        let all = data::load_scores(&ro(dir), now(), 7).unwrap();
        all.into_iter().find(|s| s.name == name).map(|s| (s.source, s.total, s.mean))
    };
    assert_eq!(card(&dir), Some((ScoreSource::Annotation, 0, None)), "a card before the first value");

    actions::give_score(&dir, &id, &name, Some(ScoreValue::Num(4.5))).unwrap();
    assert!(actions::give_score(&dir, &id, &name, Some(ScoreValue::Num(6.0))).is_err());
    assert_eq!(card(&dir), Some((ScoreSource::Annotation, 1, Some(4.5))));
    let chips = |dir: &Path| vm::detail_scores(&detail(&ro(dir), 1).detail.scores);
    assert!(chips(&dir).iter().any(|c| c.text.starts_with("clareza")), "{:?}", chips(&dir));
    actions::give_score(&dir, &id, &name, None).unwrap();
    assert!(!chips(&dir).iter().any(|c| c.text.starts_with("clareza")));
}

#[test]
fn a_new_prompt_version_is_listed_and_the_one_in_use_stays() {
    use crate::vm_curation::{previous_prompt, prompt_rows};
    let (_d, dir) = sample_store(now());
    let (name, v) = actions::save_prompt(&dir, "sistema", "Ajude ana@exemplo.com.").unwrap();
    assert_eq!((name.as_str(), v), ("sistema", 8));
    assert!(actions::save_prompt(&dir, "sistema", "Ajude ana@exemplo.com.").is_err(), "the same text");
    let rows = prompt_rows(&data::load_curation(&ro(&dir)).unwrap());
    let at = |v: i64| rows.iter().position(|r| r.name == "sistema" && r.version == Some(v)).unwrap();
    let new = &rows[at(8)];
    assert_eq!((new.in_use, new.seen), (false, false));
    assert!(new.body.as_deref().is_some_and(|b| b.starts_with("Ajude <EMAIL")), "{:?}", new.body);
    assert!(rows[at(7)].in_use, "the agent goes on with its own");
    assert_eq!(previous_prompt(&rows, at(8)), Some(at(7)));
}

#[test]
fn numbers_are_read_with_a_comma_or_a_point() {
    use crate::ui::write::number;
    assert_eq!((number(" 4,5 "), number("4.5"), number("-1")), (Some(4.5), Some(4.5), Some(-1.0)));
    assert_eq!((number(""), number("x"), number("inf"), number("NaN")), (None, None, None, None));
}

#[test]
fn an_open_call_says_its_content_comes_with_the_end() {
    use train_core::{Observation, SpanId, SpanState, TraceId};
    use train_store::{Emitter, IngestObs, TraceFields};
    let d = tempfile::tempdir().unwrap();
    let mut s = Store::open(&d.path().join("d")).unwrap();
    let id = SpanId::from_slice(&[1; 8]).unwrap();
    for (t, who, want) in [
        (1u8, Emitter::of_pid(std::process::id()), ContentView::Pending),
        (2, Some(Emitter { pid: 1, start: 0 }), ContentView::Cut),
    ] {
        let mut obs = Observation::new(TraceId::from_slice(&[t; 16]).unwrap(), id, ObsKind::Agent, "kalango.turn");
        obs.state = SpanState::Open;
        obs.start_ns = now();
        obs.end_ns = obs.start_ns;
        obs.input = Some("texto inventado".into());
        let root = TraceFields { metadata: serde_json::json!({"privacy_mode": "content"}), ..Default::default() };
        let hex = obs.trace_id.to_hex();
        s.ingest_from(&[IngestObs { obs, root: Some(root) }], &[], &[(1, who)]).unwrap();
        let det = data::load_detail(&s, &hex).unwrap().unwrap().detail;
        assert_eq!(vm::observation_view(&det, id, true).unwrap().content, want);
    }
}

#[test]
fn a_folder_is_not_named_after_personal_data() {
    assert_eq!(crate::actions::folder_name("uso-proprio_2"), "uso-proprio_2");
    for (name, part) in [("pedidos ana.prado@exemplo.com", "prado"), ("ligar +55 (11) 98765-4321", "98765")] {
        let f = crate::actions::folder_name(name);
        assert!(!f.contains(part) && !f.contains('/'), "{f}");
    }
}
