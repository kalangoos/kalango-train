//! Writes an invented curation state for the window's captures and click tests: two datasets (one sealed) with
//! candidates, one cleaned item and one item with outside content. Every text here is invented.
//!
//! `curadoria <data-dir> [limpeza]` (the folder must already hold the sample store: `kalango-train ingest`). With
//! `limpeza`: one dataset whose 37 candidates are all still waiting for personal-data cleaning (the design's
//! "Fila vazia": 37 pending, none ready for review yet). With `sessoes`: one item of the design's session 41c2 in
//! the training split (run after `amostra sessoes` was ingested). With `contaminacao`: the design's "Conjuntos ·
//! Contaminação" (five datasets, a frozen evaluation and three training items that repeat it; see `conjuntos`).

use train_core::privacy::{Item, ItemContent, ItemMeta};
use train_core::{DatasetKind, ExternalKind, Provenance, Taint, TraceId};
use train_store::Store;

fn item(id: &str, p: Provenance, taint: Taint) -> Item<train_core::privacy::Candidate> {
    item_of(id, p, taint, "5a0000010000000000000000000000b1", None)
}

fn item_of(
    id: &str,
    p: Provenance,
    taint: Taint,
    trace: &str,
    split: Option<&str>,
) -> Item<train_core::privacy::Candidate> {
    Item::new(
        ItemMeta {
            id: id.into(),
            source_trace: TraceId::from_hex(trace),
            source_obs: None,
            provenance: p,
            taint,
            split: split.map(str::to_owned),
        },
        ItemContent {
            input: "pergunta inventada".into(),
            expected_output: None,
            metadata: serde_json::Value::Null,
        },
    )
}

mod ajustes;
mod ciclo_real;
mod conjuntos;
mod fila;
mod rastro_detalhe;
mod rastros;
mod visao;

fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("curadoria <pasta-de-dados>"));
    let mut s = Store::open(&dir).expect("armazém");
    // the capture script calls this with every scenario's name: the design fronts answer theirs, an unknown name
    // writes nothing
    let mode = std::env::args().nth(2);
    if let Some(m) = mode.as_deref() {
        if visao::scenario(m, &mut s)
            || ajustes::scenario(m, &mut s)
            || rastros::scenario(m, &mut s, &dir)
            || rastro_detalhe::scenario(m, &mut s)
            || ciclo_real::scenario(m, &mut s, &dir)
            || fila::scenario(m, &mut s)
        {
            return;
        }
        if !matches!(m, "curadoria" | "sessoes" | "contaminacao" | "limpeza") {
            return;
        }
    }
    if std::env::args().nth(2).as_deref() == Some("sessoes") {
        // one item of session 41c2 already went to the training split (the header says "divisão: treino")
        let d = s
            .create_dataset("ferramentas-v3", DatasetKind::Sft, Some("inventado"))
            .expect("conjunto");
        let v = s.latest_version(d.id).expect("versão");
        let it = item_of(
            "s00",
            Provenance::User,
            Taint::NONE,
            "5a0000cb0000000000000000000000b1",
            Some("train"),
        );
        s.save_candidate(v.id, &it).expect("candidato");
        return;
    }
    if std::env::args().nth(2).as_deref() == Some("contaminacao") {
        conjuntos::scenario(&mut s);
        conjuntos::runs(&dir);
        return;
    }
    if std::env::args().nth(2).as_deref() == Some("limpeza") {
        let d = s
            .create_dataset("ferramentas-v3", DatasetKind::Sft, Some("inventado"))
            .expect("conjunto");
        let v = s.latest_version(d.id).expect("versão");
        for n in 0..37 {
            s.save_candidate(v.id, &item(&format!("l{n:02}"), Provenance::User, Taint::NONE))
                .expect("candidato");
        }
        return;
    }
    let own = s
        .create_dataset("uso-proprio", DatasetKind::Sft, Some("inventado"))
        .expect("conjunto");
    let v = s.latest_version(own.id).expect("versão");
    for n in 0..5 {
        s.save_candidate(v.id, &item(&format!("c{n:02}"), Provenance::User, Taint::NONE))
            .expect("candidato");
    }
    s.save_candidate(
        v.id,
        &item(
            "m00",
            Provenance::External(ExternalKind::Mail),
            Taint::of(ExternalKind::Mail),
        ),
    )
    .expect("candidato externo");
    let second = s
        .create_dataset("avaliacao-dezembro", DatasetKind::Sft, Some("inventado"))
        .expect("conjunto");
    let v2 = s.latest_version(second.id).expect("versão");
    s.save_candidate(v2.id, &item("e00", Provenance::User, Taint::NONE))
        .expect("candidato");
    s.seal_version(v2.id).expect("selar");
}
