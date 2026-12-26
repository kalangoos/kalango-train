//! Curation state of the trace list's design scenarios (`rastros`, `rastros-atrasada`, `rastros-carregando`), written
//! after the sample was ingested: the dataset items behind the list's "Aprovação" column (two approved, four waiting
//! in the queue, two with outside content left out by default) and, for the late-ingestion one, the drop count the
//! person had already seen. Every text here is invented.

use std::path::Path;

use train_core::privacy::{
    ApprovalOrigin, Item, ItemContent, ItemMeta, PersonApproval, TaintDecision,
};
use train_core::{DatasetKind, ExternalKind, Provenance, Taint, TraceId};
use train_store::Store;

/// Writes the state of scenario `name`; `false` when the name is not one of this module's.
pub fn scenario(name: &str, s: &mut Store, data_dir: &Path) -> bool {
    if !matches!(name, "rastros" | "rastros-atrasada" | "rastros-carregando") {
        return false;
    }
    queue(s);
    if name == "rastros-atrasada" {
        // the person saw 17 drops in an earlier window; the receiver has 31 now, so the list warns about 14 (the
        // file the window reads and writes beside the store, `ui/traces.rs`)
        std::fs::write(data_dir.join("rastros-descartados-vistos"), "17").expect("descartes vistos");
    }
    true
}

/// The trace (by its root's name, `%` allowed) whose item this is.
fn trace(s: &Store, name: &str) -> Option<TraceId> {
    let hex: String = s
        .conn()
        .query_row(
            "SELECT lower(hex(id)) FROM traces WHERE name LIKE ?1 ORDER BY start_ns DESC LIMIT 1",
            [name],
            |r| r.get(0),
        )
        .ok()?;
    TraceId::from_hex(&hex)
}

fn item(
    id: &str,
    trace: Option<TraceId>,
    ask: &str,
    ext: Option<ExternalKind>,
) -> Item<train_core::privacy::Candidate> {
    Item::new(
        ItemMeta {
            id: id.into(),
            source_trace: trace,
            source_obs: None,
            provenance: ext.map_or(Provenance::User, Provenance::External),
            taint: ext.map_or(Taint::NONE, Taint::of),
            split: None,
        },
        ItemContent {
            input: serde_json::json!({"messages": [{"role": "user", "content": ask}]}).to_string(),
            expected_output: Some(
                serde_json::json!({"role": "assistant", "content": "feito"}).to_string(),
            ),
            metadata: serde_json::Value::Null,
        },
    )
}

/// The "Aprovação" column of the design's nine rows: `aprovado`, `pendente`, `excluído` or nothing (`desfeito`).
fn queue(s: &mut Store) {
    let d = s
        .create_dataset("ferramentas-v3", DatasetKind::Sft, Some("inventado"))
        .expect("conjunto");
    let v = s.latest_version(d.id).expect("versão").id;
    let approved = [
        (
            "r-abrir",
            "abrir_arquivo · notas da reunião",
            "Abra as notas da reunião de ontem.",
        ),
        (
            "r-fatura",
            "buscar_arquivo · fatura",
            "Ache a fatura de novembro.",
        ),
    ];
    for (id, name, ask) in approved {
        let t = trace(s, name);
        let clean = train_curate::pipeline::scrub_candidate(
            item(id, t, ask, None),
            &train_curate::PiiScrubber::new(),
        );
        let by = PersonApproval::for_tests("exemplo", 1, ApprovalOrigin::Ui)
            .expect("aprovação de exemplo");
        s.save_approved(
            v,
            &clean
                .approve(by, TaintDecision::Exclude)
                .expect("item limpo"),
        )
        .expect("item aprovado");
    }
    let waiting = [
        // the opened trace of the detail screens (`rastro_detalhe.rs` writes it)
        (
            "r-email",
            "enviar_email%",
            "Envie o relatório de gastos para a equipe.",
            None,
        ),
        (
            "r-mover",
            "mover_arquivos · Downloads",
            "Arrume a pasta Downloads.",
            None,
        ),
        (
            "r-joana",
            "responder mensagem · Joana",
            "Responda a Joana que chego às três.",
            None,
        ),
        (
            "r-remedio",
            "criar_lembrete · remédio",
            "Me lembre do remédio às oito.",
            None,
        ),
        // outside content: left out of training unless the person overrides it
        (
            "r-resumo",
            "resumir e-mail recebido",
            "Resuma o e-mail que chegou.",
            Some(ExternalKind::Mail),
        ),
        (
            "r-ssd",
            "buscar_na_web · preço do SSD",
            "Quanto custa um SSD de 1 TB?",
            Some(ExternalKind::Web),
        ),
    ];
    for (id, name, ask, ext) in waiting {
        let t = trace(s, name);
        s.save_candidate(v, &item(id, t, ask, ext))
            .expect("candidato");
    }
}
