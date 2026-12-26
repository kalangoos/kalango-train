//! D7 (E2E-1): o taint é por observação, em ordem de tempo; a raiz leva a união mas não a repassa a quem veio antes.
use train_core::*;
use train_store::*;

fn tid() -> TraceId {
    TraceId::from_slice(&[7; 16]).unwrap()
}
fn sid(n: u8) -> SpanId {
    SpanId::from_slice(&[n; 8]).unwrap()
}

fn root(taint: Taint) -> IngestObs {
    let mut o = Observation::new(tid(), sid(1), ObsKind::Span, "kalango.turn");
    o.start_ns = 1_000;
    o.end_ns = 9_000;
    o.provenance = Provenance::Agent;
    // como o emissor: a raiz declara a união do turno inteiro
    o.taint = taint;
    IngestObs {
        obs: o,
        root: Some(TraceFields {
            name: "kalango.turn".into(),
            ..Default::default()
        }),
    }
}
fn gen(n: u8, start: i64, taint: Taint) -> IngestObs {
    let mut o = Observation::new(tid(), sid(n), ObsKind::Generation, "chat");
    o.parent_id = Some(sid(1));
    o.start_ns = start;
    o.end_ns = start + 100;
    o.provenance = Provenance::Agent;
    o.taint = taint;
    IngestObs { obs: o, root: None }
}
fn tool(n: u8, start: i64, prov: Provenance, taint: Taint) -> IngestObs {
    let mut o = Observation::new(tid(), sid(n), ObsKind::Tool, "execute_tool x");
    o.parent_id = Some(sid(1));
    o.start_ns = start;
    o.end_ns = start + 100;
    o.tool_name = Some("x".into());
    o.provenance = prov;
    o.taint = taint;
    IngestObs { obs: o, root: None }
}

fn open() -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let s = Store::open(&d.path().join("k/t")).unwrap();
    (d, s)
}

#[test]
fn a_root_that_declares_the_turn_union_does_not_taint_calls_that_ran_before_the_external_content() {
    let file = Taint::of(ExternalKind::File);
    // ordem: chamada 1 (limpa) -> ferramenta lista (limpa) -> leitura de arquivo (externa) -> chamada 2 (viu o arquivo)
    let items = [
        gen(2, 1_100, Taint::NONE),
        tool(3, 1_300, Provenance::ToolLocal, Taint::NONE),
        tool(4, 1_500, Provenance::External(ExternalKind::File), file),
        gen(5, 1_800, file),
        root(file),
    ];
    // todas as ordens de chegada e lotes dão o mesmo resultado (a raiz chega por último, como no produtor)
    for split in [1usize, 2, 3, 4, 5] {
        let (_d, mut s) = open();
        for chunk in items.chunks(split) {
            s.ingest(chunk, &[]).unwrap();
        }
        let d = s.get_trace(&tid().to_hex()).unwrap().unwrap();
        let by = |n: u8| d.observations.iter().find(|o| o.id == sid(n)).unwrap();
        assert!(
            by(2).taint.is_empty(),
            "split {split}: a 1ª chamada de modelo veio antes da leitura"
        );
        assert!(
            by(3).taint.is_empty(),
            "split {split}: a ferramenta local anterior fica limpa"
        );
        assert!(
            !by(4).taint.is_empty(),
            "split {split}: a leitura externa é externa"
        );
        assert!(
            !by(5).taint.is_empty(),
            "split {split}: a chamada seguinte viu o conteúdo"
        );
        assert_eq!(
            by(1).taint,
            file,
            "split {split}: a raiz mantém a união do turno"
        );
        assert_eq!(d.row.taint, file);
    }
}

#[test]
fn a_model_call_is_tainted_by_its_own_declaration_and_by_earlier_non_root_content_only() {
    let mail = Taint::of(ExternalKind::Mail);
    let web = Taint::of(ExternalKind::Web);
    let (_d, mut s) = open();
    s.ingest(
        &[
            gen(2, 1_100, Taint::NONE),
            // chamada que declara ter visto e-mail (contexto vindo de turno anterior): suja só ela e as seguintes
            gen(3, 1_300, mail),
            gen(4, 1_500, Taint::NONE),
            tool(5, 1_700, Provenance::External(ExternalKind::Web), web),
            gen(6, 1_900, web),
            root(mail.union(web)),
        ],
        &[],
    )
    .unwrap();
    let d = s.get_trace(&tid().to_hex()).unwrap().unwrap();
    let by = |n: u8| d.observations.iter().find(|o| o.id == sid(n)).unwrap();
    assert!(by(2).taint.is_empty());
    assert_eq!(by(3).taint, mail);
    assert_eq!(
        by(4).taint,
        mail,
        "o histórico com e-mail continua no contexto da chamada seguinte"
    );
    assert_eq!(
        by(5).taint,
        web,
        "a ferramenta carrega o que ela própria introduz"
    );
    assert_eq!(by(6).taint, mail.union(web));
    assert_eq!(by(1).taint, mail.union(web));
}

#[test]
fn a_trace_without_external_content_stays_clean_even_if_the_root_is_empty() {
    let (_d, mut s) = open();
    s.ingest(&[gen(2, 1_100, Taint::NONE), root(Taint::NONE)], &[])
        .unwrap();
    let d = s.get_trace(&tid().to_hex()).unwrap().unwrap();
    assert!(d.observations.iter().all(|o| o.taint.is_empty()));
}

#[test]
fn what_the_root_itself_introduces_reaches_children_that_start_after_it_in_any_batch_order() {
    let web = Taint::of(ExternalKind::Web);
    let file = Taint::of(ExternalKind::File);
    let mut r = root(web.union(file));
    r.obs.intro_taint = web; // o pedido da pessoa veio colado de uma página web
    let items = [
        gen(2, 1_100, Taint::NONE),
        tool(3, 1_300, Provenance::ToolLocal, Taint::NONE),
        tool(4, 1_500, Provenance::External(ExternalKind::File), file),
        gen(5, 1_800, file),
        r,
    ];
    for split in [1usize, 2, 3, 5] {
        let (_d, mut s) = open();
        for chunk in items.chunks(split) {
            s.ingest(chunk, &[]).unwrap();
        }
        let d = s.get_trace(&tid().to_hex()).unwrap().unwrap();
        let by = |n: u8| d.observations.iter().find(|o| o.id == sid(n)).unwrap();
        assert_eq!(
            by(2).taint,
            web,
            "split {split}: toda chamada leva o que a raiz introduziu"
        );
        assert_eq!(by(3).taint, web, "split {split}");
        assert_eq!(by(4).taint, web.union(file), "split {split}");
        assert_eq!(by(5).taint, web.union(file), "split {split}");
        assert_eq!(
            by(1).taint,
            web.union(file),
            "split {split}: o resumo da raiz é a união"
        );
        assert_eq!(
            by(1).intro_taint,
            web,
            "split {split}: o que a raiz introduz fica guardado"
        );
    }
}

/// N12 (E2E-4): a pasted request (on the root) and a file read in the same turn. The trace's provenance is a single
/// label chosen by a total order (INGEST §3.4c), so it does not depend on what arrived first: `external:file`; the taint
/// keeps both kinds.
#[test]
fn a_trace_with_a_paste_and_a_file_read_has_the_same_provenance_in_any_arrival_order() {
    let paste = Taint::of(ExternalKind::Paste);
    let file = Taint::of(ExternalKind::File);
    let mut r = root(paste.union(file));
    r.obs.provenance = Provenance::External(ExternalKind::Paste);
    let items = [
        gen(2, 1_100, paste),
        tool(3, 1_300, Provenance::External(ExternalKind::File), paste.union(file)),
        gen(4, 1_800, paste.union(file)),
        r,
    ];
    let orders: [Vec<usize>; 3] = [vec![0, 1, 2, 3], vec![3, 0, 1, 2], vec![3, 2, 1, 0]];
    for order in orders {
        for split in [1usize, 4] {
            let (_d, mut s) = open();
            let seq: Vec<IngestObs> = order.iter().map(|&i| items[i].clone()).collect();
            for chunk in seq.chunks(split) {
                s.ingest(chunk, &[]).unwrap();
            }
            let d = s.get_trace(&tid().to_hex()).unwrap().unwrap();
            assert_eq!(d.trace.provenance.to_string(), "external:file", "order {order:?}, split {split}");
            assert_eq!(d.trace.taint, paste.union(file), "order {order:?}, split {split}");
        }
    }
}
