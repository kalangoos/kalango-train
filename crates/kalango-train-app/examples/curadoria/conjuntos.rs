//! `contaminacao`: the design's "Conjuntos · Contaminação" (every text invented). Five datasets in the design's
//! order: "ferramentas-v3" (tool calls; v1 with 1 004 items, v2 with 1 520 of which 400 in the evaluation split, v3
//! open with 1 840 approved, 37 waiting, 42 exact and 118 near duplicates and 2 310 personal-data values replaced),
//! "pref-v2" (DPO, 212), "aprov-neg-v1" (KTO, 640 and 12 waiting), the evaluation frozen from v2 by the real code
//! (400) and "recuperação-v1" (pairs, 900 and 5 waiting). Three items of v3's training split repeat frozen ones: 16
//! of 20 words of frozen #112 (four 13-grams), 14 of 18 words of #207 (two) and almost all of #331 (MinHash 0,97).
//! The window's own check finds them when it reads the dataset.

use serde_json::{json, Value};
use train_core::privacy::{ApprovalOrigin, Item, ItemContent, ItemMeta, PersonApproval, TaintDecision};
use train_core::{DatasetKind, Provenance, Taint};
use train_curate::PiiScrubber;
use train_store::Store;

const MIN: i64 = 60_000_000_000;
/// 2026-11-12 10:00, 2026-11-21 10:00 and 2026-11-21 15:00 UTC (the window's "now" is 2026-11-27 14:40).
const V1_LAST: i64 = 1_794_477_600_000_000_000;
const V2_LAST: i64 = 1_795_255_200_000_000_000;
const V3_FIRST: i64 = 1_795_273_200_000_000_000;

/// An invented word (six letters), different for every `(seed, k)`.
fn word(seed: u64, k: u64) -> String {
    let mut h = (seed.wrapping_mul(1_000_003) + k + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..6)
        .map(|_| {
            h = h.rotate_left(7).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            (b'a' + (h >> 59) as u8 % 26) as char
        })
        .collect()
}

fn words(seed: u64, n: u64) -> String {
    (0..n).map(|k| word(seed, k)).collect::<Vec<_>>().join(" ")
}

/// What the person said, and the tool call or the answer that followed.
fn content(user: &str, call: Option<(&str, Value)>, answer: Option<&str>, metadata: Value) -> ItemContent {
    let expected = match (call, answer) {
        (Some((name, args)), _) => Some(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name, "arguments": args}}]
        })),
        (None, Some(a)) => Some(json!({"role": "assistant", "content": a})),
        (None, None) => None,
    };
    ItemContent {
        input: json!({"messages": [{"role": "user", "content": user}]}).to_string(),
        expected_output: expected.map(|e| e.to_string()),
        metadata,
    }
}

/// Invented words with `emails` invented addresses among them (each one a value the scrubber replaces).
fn plain(seed: u64, emails: usize, session: &str) -> ItemContent {
    let mut user = words(seed, 8);
    for e in 0..emails {
        user += &format!(" p{seed}x{e}@exemplo.com");
    }
    user += " ";
    user += &words(seed + 1_000_000, 6);
    content(&user, None, Some("feito"), json!({"session_id": session, "quality": 0.8}))
}

fn meta(id: &str, split: Option<&str>) -> ItemMeta {
    ItemMeta {
        id: id.into(),
        source_trace: None,
        source_obs: None,
        provenance: Provenance::User,
        taint: Taint::NONE,
        split: split.map(str::to_owned),
    }
}

/// Cleaned by the real scrubber and approved at `ts`.
fn approve(s: &mut Store, sc: &PiiScrubber, v: i64, id: &str, split: Option<&str>, c: ItemContent, ts: i64) {
    let clean = Item::new(meta(id, split), c).scrub(sc, ts).expect("limpeza");
    let by = PersonApproval::for_tests("exemplo", ts, ApprovalOrigin::Ui).expect("aprovação de exemplo");
    s.save_approved(v, &clean.approve(by, TaintDecision::Exclude).expect("item limpo")).expect("item");
}

/// Cleaned and waiting for review (no personal data in it).
fn waiting(s: &mut Store, sc: &PiiScrubber, v: i64, id: &str, seed: u64) {
    let c = content(&words(seed, 12), None, Some("feito"), json!({"session_id": id, "quality": 0.7}));
    let clean = Item::new(meta(id, None), c).scrub(sc, V3_FIRST).expect("limpeza");
    s.save_scrubbed(v, &clean).expect("item na fila");
}

/// A dataset whose latest version holds `approved` plain items and `pending` waiting (`second`: in its v2).
fn simple(s: &mut Store, sc: &PiiScrubber, name: &str, kind: DatasetKind, second: bool, (approved, pending): (i64, u64), seed: u64) {
    let d = s.create_dataset(name, kind, Some("inventado")).expect("conjunto");
    let v = if second { s.new_version(d.id) } else { s.latest_version(d.id) }.expect("versão").id;
    for i in 0..approved {
        let id = format!("{name}-{i:04}");
        let split = if i % 7 == 0 { "validation" } else { "train" };
        approve(s, sc, v, &id, Some(split), plain(seed + i as u64, 0, &id), V2_LAST - (approved - i) * MIN);
    }
    for i in 0..pending {
        waiting(s, sc, v, &format!("{name}-q{i:02}"), seed + 500_000 + i);
    }
}

/// The design's "Execuções que usaram": two finished training runs of `ferramentas-v3` (v3 on 25/11, v2 on 21/11),
/// written as the runner writes them (`treinos/<run>/estado.json` with the export's card). Invented: no run happened.
pub fn runs(dir: &std::path::Path) {
    const DAY: i64 = 24 * 60 * MIN;
    for (name, version, ended) in [("sft-ferr-v3", 3, V3_FIRST + 4 * DAY), ("sft-ferr-v2", 2, V2_LAST + 3 * 60 * MIN)] {
        let work = dir.join("treinos").join(name);
        std::fs::create_dir_all(&work).expect("pasta da execução");
        let card = train_curate::export::ExportCard {
            dataset: "ferramentas-v3".into(),
            kind: "tool".into(),
            version,
            version_id: version,
            train: 1000,
            validation: 100,
            exported_ns: ended - 60 * MIN,
            origins: Vec::new(),
        };
        let st = train_runner::run::RunState {
            name: name.into(),
            kind: "sft".into(),
            epochs: 1.0,
            dataset: Some(serde_json::to_value(card).expect("cartão")),
            started_ns: ended - 30 * MIN,
            ended_ns: Some(ended),
            success: Some(true),
            ..Default::default()
        };
        std::fs::write(work.join(train_runner::run::STATE_FILE), serde_json::to_string_pretty(&st).expect("estado")).expect("estado");
    }
}

/// The design's date for a version (the store writes the real time it was created).
fn dated(s: &Store, version: i64, ns: i64) {
    s.conn().execute("UPDATE dataset_versions SET created_ns=?2 WHERE id=?1", [version, ns]).expect("data da versão");
}

pub fn scenario(s: &mut Store) {
    let sc = PiiScrubber::new();
    let tools = s.create_dataset("ferramentas-v3", DatasetKind::Tool, Some("inventado")).expect("conjunto");

    let v1 = s.latest_version(tools.id).expect("versão").id;
    dated(s, v1, V1_LAST);
    for i in 0..1004_i64 {
        let id = format!("v1-{i:04}");
        let split = if i % 10 == 0 { "validation" } else { "train" };
        approve(s, &sc, v1, &id, Some(split), plain(10_000 + i as u64, 1, &id), V1_LAST - (1003 - i) * MIN);
    }

    // v2: its first 400 items are the evaluation split the real code freezes below; three of them are repeated in v3
    let shared1 = words(901, 16);
    let shared2 = words(904, 14);
    let call1 = || Some(("listar_arquivos", json!({"pasta": "Documentos"})));
    let call2 = || Some(("agendar", json!({"evento": "reunião sexta"})));
    let summary = "Resumo: a Bia pediu o orçamento revisado até sexta à tarde.";
    let v2 = s.new_version(tools.id).expect("versão").id;
    dated(s, v2, V2_LAST);
    for i in 0..1520_i64 {
        let id = format!("v2-{i:04}");
        let split = if i < 400 { "eval" } else if i % 9 == 0 { "validation" } else { "train" };
        let m = json!({"session_id": id, "quality": 0.8});
        let c = match i {
            111 => content(&format!("{shared1} {}", words(902, 4)), call1(), None, m),
            206 => content(&format!("{shared2} {}", words(905, 4)), call2(), None, m),
            330 => content("resumir e-mail", None, Some("Resumo: a Bia pediu o orçamento revisado até sexta à tarde, abraços."), m),
            _ => plain(20_000 + i as u64, 1, &id),
        };
        approve(s, &sc, v2, &id, Some(split), c, V2_LAST - (1519 - i) * MIN);
    }

    simple(s, &sc, "pref-v2", DatasetKind::Dpo, true, (212, 0), 40_000);
    simple(s, &sc, "aprov-neg-v1", DatasetKind::Kto, false, (640, 12), 60_000);
    train_curate::split::freeze_eval(s, v2, "avaliação-congelada-2026-11").expect("congelar");
    simple(s, &sc, "recuperação-v1", DatasetKind::Retrieval, false, (900, 5), 80_000);

    // v3, the open version: the four items of the sample, the three that repeat the frozen evaluation, then the rest
    let v3 = s.new_version(tools.id).expect("versão").id;
    dated(s, v3, V3_FIRST);
    let q = |session: &str, quality: f64| json!({"session_id": session, "quality": quality});
    let mut items: Vec<(&str, ItemContent)> = vec![
        (
            "train",
            content(
                "manda o relatório de gastos com cópia para rafael.souza@exemplo.com, CPF 529.982.247-25",
                Some(("enviar_email", json!({"assunto": "relatório de gastos", "para": "ana.lima@exemplo.com"}))),
                None,
                q("v3-a", 0.86),
            ),
        ),
        (
            "train",
            content(
                "abre as notas da reunião de ontem",
                Some(("abrir_arquivo", json!({"arquivo": "notas da reunião", "pasta": "/home/ana/Documentos"}))),
                None,
                q("v3-b", 0.91),
            ),
        ),
        (
            "train",
            content(
                "marca o dentista na quinta, ligue (11) 98765-4321 para confirmar",
                Some(("agendar", json!({"evento": "dentista quinta", "quando": "quinta de manhã"}))),
                None,
                json!({"session_id": "v3-c", "quality": 0.78, "duplicate_similarity": 0.94}),
            ),
        ),
        (
            "validation",
            content(
                "move o que baixei hoje para a pasta do projeto",
                Some(("mover_arquivos", json!({"origem": "Downloads", "para": "Projetos"}))),
                None,
                q("v3-d", 0.88),
            ),
        ),
        ("train", content(&format!("{shared1} {}", words(903, 4)), call1(), None, q("v3-e", 0.82))),
        ("train", content(&format!("{shared2} {}", words(906, 4)), call2(), None, q("v3-f", 0.8))),
        ("train", content("resumir e-mail", None, Some(summary), q("v3-g", 0.84))),
    ];
    // 1 833 more: 271 in validation (272 with the sample's), 472 with two addresses (2 310 values in all)
    for i in 0..1833_u64 {
        let split = if i < 271 { "validation" } else { "train" };
        items.push((split, plain(30_000 + i, if i < 472 { 2 } else { 1 }, &format!("v3-s-{i}"))));
    }
    for (n, (split, c)) in items.into_iter().enumerate() {
        approve(s, &sc, v3, &format!("v3-{n:04}"), Some(split), c, V3_FIRST + n as i64 * MIN);
    }
    for i in 0..37 {
        waiting(s, &sc, v3, &format!("v3-q{i:02}"), 50_000 + i);
    }
    // what the pipeline left out as duplicates: 42 exact, 118 near
    for i in 0..160_u64 {
        let id = format!("v3-r{i:03}");
        let c = content(&words(70_000 + i, 12), None, Some("feito"), json!({"session_id": id}));
        let why = format!("duplicado de v3-{:04} (semelhança {})", 7 + i, if i < 42 { "1.00" } else { "0.95" });
        s.save_rejected(v3, &Item::new(meta(&id, None), c).reject(&why)).expect("duplicata");
    }
}
