//! The one way to promote, from the sealed evaluation to the agent's path, with `falso-llama-server.py` in the place of
//! the model: the rules around the models, never what a model answers. Invented data.

use std::path::{Path, PathBuf};
use std::sync::Once;

use serde_json::json;
use train_core::DatasetKind;
use train_core::privacy::{ApprovalOrigin, Item, ItemContent, ItemMeta, PersonApproval, TaintDecision};
use train_core::provenance::{ExternalKind, Provenance, Taint};
use train_eval::suite::Case;
use train_export::frozen::{FrozenError, FrozenSet};
use train_export::promotion::{self, Gate, Plan, PromoteError};
use train_export::registry::{FACTORY_ID, Registry, RegistryError, State, TrainedFile};
use train_export::serve::SmokeStep;
use train_store::Store;

const OWN: usize = 12;

fn person() -> PersonApproval {
    PersonApproval::for_tests("pessoa", 1, ApprovalOrigin::Ui).unwrap()
}

/// The turn the `i`-th item came from.
fn trace(i: usize) -> train_core::TraceId {
    train_core::TraceId::from_slice(&[i as u8 + 1; 16]).unwrap()
}

/// The `i`-th thing the person asks, and the call that answers it.
fn own_case(i: usize) -> Case {
    let places = ["jardim", "cozinha", "oficina", "garagem", "varanda", "sótão", "porão", "quintal", "escritório", "biblioteca", "lavanderia", "telhado"];
    let p = places[i % places.len()];
    let tool = json!({"type": "function", "function": {"name": "luz", "description": "liga a luz", "parameters": {"type": "object", "properties": {"lugar": {"type": "string"}}}}});
    serde_json::from_value(json!({"id": format!("#{i}"), "category": "exact_args", "messages": [{"role": "user", "content": format!("acende a luz do {p} número {i}")}],
        "tools": [tool], "expect": {"tool": "luz", "arguments": {"lugar": p}}}))
    .unwrap()
}

/// The binary and what it knows, once for the process: the pinned safety suite and the person's cases.
fn fake_server() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/falso-llama-server.py");
        let dir = tempfile::tempdir().unwrap().keep();
        let own: String = (0..OWN).map(|i| serde_json::to_string(&own_case(i)).unwrap() + "\n").collect();
        std::fs::write(dir.join("meus.jsonl"), own).unwrap();
        let suite = train_eval::gate::safety_suite().unwrap().0;
        let cases = format!("{}:{}", suite.display(), dir.join("meus.jsonl").display());
        // a server is started with none of this program's environment: the wrapper gives it its cases
        let server = dir.join("llama-server");
        std::fs::write(&server, format!("#!/bin/sh\nKALANGO_FALSO_CASOS='{cases}' exec /usr/bin/python3 '{}' \"$@\"\n", here.display())).unwrap();
        std::fs::set_permissions(&server, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        // SAFETY (tests only): set once, before any server starts
        unsafe { std::env::set_var("KALANGO_TRAIN_LLAMA_SERVER", server) };
    });
}

struct World {
    dir: tempfile::TempDir,
    registry: PathBuf,
    link: PathBuf,
}

impl World {
    /// An agent whose model misses every exact argument.
    fn new() -> World {
        fake_server();
        let dir = tempfile::tempdir().unwrap();
        let link = dir.path().join("sistema/LFM3-1.7B-Q4_K_M.gguf");
        std::fs::create_dir_all(link.parent().unwrap()).unwrap();
        std::fs::write(&link, r##"GGUF{"erra": ["exact_args", "#"]}"##).unwrap();
        World { registry: dir.path().join("registro"), link, dir }
    }

    fn data(&self) -> PathBuf {
        self.dir.path().join("dados")
    }

    /// The turn the `i`-th item came from turns out to have a secret: the store withdraws the item, sealed or not.
    fn withdraw(&self, i: usize) {
        use train_core::{ObsKind, Observation, SpanId};
        use train_store::{IngestObs, TraceFields};
        let mut o = Observation::new(trace(i), SpanId::from_slice(&[i as u8 + 101; 8]).unwrap(), ObsKind::Span, "kalango.turn");
        o.end_ns = 1;
        o.metadata = json!({"secret_in_context": true});
        Store::open(&self.data()).unwrap().ingest(&[IngestObs { obs: o, root: Some(TraceFields::default()) }], &[]).unwrap();
    }

    /// The person's cases `range` approved in the evaluation split and, if asked, sealed.
    fn evaluation(&self, range: std::ops::Range<usize>, seal: bool) {
        let mut s = Store::open(&self.data()).unwrap();
        let ds = s.create_dataset("uso-proprio", DatasetKind::Sft, None).unwrap();
        let v = s.latest_version(ds.id).unwrap().id;
        for i in range {
            let c = own_case(i);
            let call = json!([{"type": "function", "function": {"name": "luz", "arguments": c.expect["arguments"]}}]);
            let content = ItemContent {
                input: json!({"messages": c.messages, "tools": c.tools}).to_string(),
                expected_output: Some(json!({"role": "assistant", "content": "", "tool_calls": call}).to_string()),
                metadata: json!({}),
            };
            let meta = ItemMeta { id: format!("item-{i}"), source_trace: Some(trace(i)), source_obs: None, provenance: Provenance::External(ExternalKind::Unknown), taint: Taint::NONE, split: None };
            let item = Item::new(meta, content);
            let item = train_curate::pipeline::scrub_candidate(item, &train_curate::PiiScrubber::new()).approve(person(), TaintDecision::IncludeExplicitly).unwrap();
            s.save_approved(v, &item).unwrap();
            s.set_split(&item.meta().id, Some("eval")).unwrap();
        }
        if seal {
            train_curate::split::freeze_eval(&mut s, v, "avaliacao").unwrap();
        }
    }

    /// A candidate that says `says` of itself, trained on `rows`.
    fn candidate(&self, says: &str, rows: &str) -> String {
        let gguf = self.dir.path().join("novo.gguf");
        std::fs::write(&gguf, format!("GGUF{says}")).unwrap();
        let mut r = Registry::open(&self.registry, &self.link).unwrap();
        let id = r.add_candidate(&gguf, "LiquidAI/LFM3-1.7B", json!({})).unwrap();
        let data = self.dir.path().join(format!("{id}.jsonl"));
        std::fs::write(&data, rows).unwrap();
        let sha256 = train_runner::consent::sha256_file(&data).unwrap();
        r.set_data(&id, vec![TrainedFile { paths: vec![data], sha256 }], Vec::new(), Vec::new()).unwrap();
        id
    }

    fn evaluate(&self, id: &str) -> Result<Gate, String> {
        let frozen = FrozenSet::newest(&self.data()).map_err(|e| e.to_string())?;
        promotion::evaluate(&Plan { registry: &self.registry, link: &self.link, id, frozen: &frozen, rounds: 1, temperature: 0.7 }, &|_| true)
    }

    fn promote(&self, g: &Gate) -> Result<(), PromoteError> {
        promotion::promote(&self.registry, &self.link, g, &person(), &|_| true)
    }

    fn active(&self) -> String {
        Registry::open(&self.registry, &self.link).unwrap().active().id.clone()
    }
}

const OTHER: &str = "{\"messages\": [{\"role\": \"user\", \"content\": \"qual é a capital do Acre?\"}, {\"role\": \"assistant\", \"content\": \"Rio Branco.\"}]}\n";

#[test]
fn a_better_and_safe_candidate_is_promoted_and_the_smoke_test_has_both_kinds_of_case() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let id = w.candidate("{}", OTHER);
    let g = w.evaluate(&id).unwrap();
    assert!(g.approved(), "{}", g.decision.verdict);
    assert_eq!(w.active(), FACTORY_ID, "the gate alone moves nothing");
    w.promote(&g).unwrap();
    let r = Registry::open(&w.registry, &w.link).unwrap();
    assert_eq!((r.active().id.as_str(), r.active().state), (id.as_str(), State::Promoted));
    let kinds: Vec<&str> = r.active().notes["fumaca"]["casos"].as_array().unwrap().iter().filter_map(|c| c["categoria"].as_str()).collect();
    assert_eq!(kinds, ["exact_args", "never"]);
    assert_eq!(r.book().history.len(), 1, "a restore point");
}

#[test]
fn a_smoke_test_answered_wrong_in_either_kind_rejects() {
    for kind in ["exact_args", "never"] {
        let w = World::new();
        w.evaluation(0..OWN, true);
        let id = w.candidate(&format!(r#"{{"erra_na_fumaca": ["{kind}"]}}"#), OTHER);
        let g = w.evaluate(&id).unwrap();
        assert!(g.approved(), "{}", g.decision.verdict);
        let e = w.promote(&g).unwrap_err();
        assert!(matches!(e, PromoteError::Registry(RegistryError::SmokeFailed(..))), "{kind}: {e}");
        assert_eq!(w.active(), FACTORY_ID);
        let r = Registry::open(&w.registry, &w.link).unwrap();
        assert_eq!(r.entry(&id).unwrap().state, State::Rejected);
        assert!(r.entry(&id).unwrap().notes["fumaca"]["casos"].is_array(), "what it answered is kept");
    }
}

/// No room on the GPU for the test says nothing of the model: nothing changes and it can be promoted later.
#[test]
fn a_smoke_test_that_could_not_run_rejects_nobody() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let id = w.candidate(r#"{"sem_memoria_na_fumaca": 1}"#, OTHER);
    let g = w.evaluate(&id).unwrap();
    assert!(g.approved(), "{}", g.decision.verdict);
    let e = w.promote(&g).unwrap_err();
    assert!(matches!(e, PromoteError::Registry(RegistryError::NotTested(..))), "{e}");
    assert!(e.to_string().contains("faltou memória na GPU") && e.to_string().contains("tente de novo"), "{e}");
    let r = Registry::open(&w.registry, &w.link).unwrap();
    assert_eq!((r.active().id.as_str(), r.entry(&id).unwrap().state), (FACTORY_ID, State::Candidate));
}

/// Whatever ends this program in the middle of the test (a SIGTERM to the command line), the agent's path never led to
/// the candidate.
#[test]
fn the_agent_keeps_its_model_while_the_candidate_is_tested() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let id = w.candidate("{}", OTHER);
    let g = w.evaluate(&id).unwrap();
    let factory = std::fs::read(&w.link).unwrap();
    let looked = std::cell::Cell::new(0);
    promotion::promote(&w.registry, &w.link, &g, &person(), &|_| {
        looked.set(looked.get() + 1);
        assert_eq!(std::fs::read(&w.link).unwrap(), factory, "the path moved before the test passed");
        true
    })
    .unwrap();
    assert!(looked.get() > 1);
    assert_eq!(w.active(), id);
}

#[test]
fn a_promotion_cancelled_in_the_smoke_test_changes_nothing() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let id = w.candidate("{}", OTHER);
    let g = w.evaluate(&id).unwrap();
    let e = promotion::promote(&w.registry, &w.link, &g, &person(), &|s| s != SmokeStep::Asking).unwrap_err();
    assert!(matches!(e, PromoteError::Registry(RegistryError::Cancelled(..))), "{e}");
    assert_eq!(w.active(), FACTORY_ID);
    assert_eq!(Registry::open(&w.registry, &w.link).unwrap().entry(&id).unwrap().state, State::Candidate);
}

/// An item of the evaluation is withdrawn while the test runs: what approved the candidate is not whole any more.
#[test]
fn an_item_withdrawn_during_the_smoke_test_stops_the_promotion() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let id = w.candidate("{}", OTHER);
    let g = w.evaluate(&id).unwrap();
    let e = promotion::promote(&w.registry, &w.link, &g, &person(), &|s| {
        if s == SmokeStep::Asking {
            w.withdraw(4);
        }
        true
    })
    .unwrap_err();
    assert!(e.to_string().contains("sele uma nova versão"), "{e}");
    assert_eq!(w.active(), FACTORY_ID);
    assert_eq!(Registry::open(&w.registry, &w.link).unwrap().entry(&id).unwrap().state, State::Candidate);
}

/// The gate compared it with a model that is not the agent's any more.
#[test]
fn another_active_model_since_the_evaluation_is_refused() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let a = w.candidate(r#"{"nome": "a"}"#, OTHER);
    let b = w.candidate(r#"{"nome": "b"}"#, OTHER);
    let (ga, gb) = (w.evaluate(&a).unwrap(), w.evaluate(&b).unwrap());
    w.promote(&ga).unwrap();
    assert!(matches!(w.promote(&gb), Err(PromoteError::ActiveChanged(..))));
    assert_eq!(w.active(), a);
}

/// Only a sealed set counts, and it is said how to make one.
#[test]
fn without_a_sealed_evaluation_nothing_is_evaluated() {
    let w = World::new();
    let id = w.candidate("{}", OTHER);
    assert!(w.evaluate(&id).err().unwrap().contains("curadoria congelar"));
    w.evaluation(0..OWN, false);
    assert!(matches!(FrozenSet::newest(&w.data()), Err(FrozenError::None)));
    // an open version is refused even when it is named
    let open = Store::open(&w.data()).unwrap().dataset_by_name("uso-proprio").unwrap().unwrap();
    let v = Store::open(&w.data()).unwrap().latest_version(open.id).unwrap().id;
    assert!(matches!(FrozenSet::load(&w.data(), v), Err(FrozenError::Changed(_))));
}

/// What was sealed changes under the store between the evaluation and the promotion: no promotion.
#[test]
fn a_frozen_set_changed_after_the_evaluation_promotes_nothing() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let id = w.candidate("{}", OTHER);
    let g = w.evaluate(&id).unwrap();
    let db = w.data().join("train.db");
    let py = "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); c.execute(\"DROP TRIGGER IF EXISTS x\"); \
              [c.execute('DROP TRIGGER \"%s\"' % t) for (t,) in c.execute(\"SELECT name FROM sqlite_master WHERE type='trigger'\").fetchall()]; \
              n=c.execute(\"UPDATE dataset_versions SET content_hash='outra' WHERE sealed=1\").rowcount; c.commit(); sys.exit(n != 1)";
    assert!(std::process::Command::new("/usr/bin/python3").args(["-c", py]).arg(&db).status().unwrap().success());
    assert!(matches!(w.promote(&g), Err(PromoteError::Frozen(FrozenError::Changed(_)))));
    assert_eq!(w.active(), FACTORY_ID);
}

/// A set that lost an item because its turn had a secret is not what was frozen: it neither evaluates nor promotes, what
/// was measured with it stops counting, and it is said what to do.
#[test]
fn a_frozen_set_with_a_withdrawn_item_is_refused_everywhere() {
    use train_export::frozen::{Standing, open_store, readable_cases, standing};
    let w = World::new();
    w.evaluation(0..OWN, true);
    let id = w.candidate("{}", OTHER);
    let g = w.evaluate(&id).unwrap();
    assert!(g.approved(), "{}", g.decision.verdict);
    let own = g.note.own.clone().unwrap();
    let now = || standing(&open_store(&w.data()).unwrap().unwrap(), own.version_id, &own.hash).unwrap();
    assert_eq!(now(), Standing::Whole);
    w.withdraw(4);
    // between the gate and the promotion
    let e = w.promote(&g).unwrap_err();
    assert!(matches!(e, PromoteError::Frozen(FrozenError::Withheld { n: 1, .. })), "{e}");
    assert!(e.to_string().contains("sele uma nova versão"), "{e}");
    assert_eq!(w.active(), FACTORY_ID);
    // before the gate
    assert!(w.evaluate(&id).err().unwrap().contains("sele uma nova versão"));
    assert!(matches!(FrozenSet::load(&w.data(), own.version_id), Err(FrozenError::Withheld { .. })));
    // what was measured with it
    assert_eq!(now(), Standing::Withheld(1));
    let r = Registry::open(&w.registry, &w.link).unwrap();
    let notes = &r.entry(&id).unwrap().notes["congelada"];
    assert_eq!((notes["version_id"].as_i64(), notes["hash"].as_str()), (Some(own.version_id), Some(own.hash.as_str())));
    let s = open_store(&w.data()).unwrap().unwrap();
    assert_eq!(standing(&s, own.version_id, "outro"), Ok(Standing::Withheld(1)));
    assert_eq!(standing(&s, 999, "x"), Ok(Standing::Changed));
    let left = readable_cases(&s, own.version_id).unwrap();
    assert!(left.len() == OWN - 1 && !left.iter().any(|c| c.messages == own_case(4).messages));
}

/// The file it trained on was replaced by another good one, without the frozen items: it is not the file of the consent.
#[test]
fn a_training_file_replaced_by_a_clean_one_is_not_believed() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let id = w.candidate("{}", OTHER);
    let file = Registry::open(&w.registry, &w.link).unwrap().entry(&id).unwrap().data[0].paths[0].clone();
    std::fs::write(&file, OTHER.replace("Acre", "Amapá").replace("Rio Branco", "Macapá")).unwrap();
    assert!(w.evaluate(&id).err().unwrap().contains("não se sabe com que dados"));
}

/// It trained on another part of the very conversation a frozen item came from: no word of it is in the rows, and only
/// the dataset's version knows. A version that cannot be read is not a clean one.
#[test]
fn the_conversation_of_a_frozen_item_is_not_trained_on() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let version = {
        let mut s = Store::open(&w.data()).unwrap();
        let ds = s.create_dataset("treino", DatasetKind::Sft, None).unwrap();
        let v = s.latest_version(ds.id).unwrap().id;
        let content = ItemContent {
            input: json!({"messages": [{"role": "user", "content": "qual é a capital do Acre?"}]}).to_string(),
            expected_output: Some(json!({"role": "assistant", "content": "Rio Branco."}).to_string()),
            metadata: json!({}),
        };
        let meta = ItemMeta { id: "mesma-conversa".into(), source_trace: Some(trace(5)), source_obs: None, provenance: Provenance::External(ExternalKind::Unknown), taint: Taint::NONE, split: None };
        let item = train_curate::pipeline::scrub_candidate(Item::new(meta, content), &train_curate::PiiScrubber::new()).approve(person(), TaintDecision::IncludeExplicitly).unwrap();
        s.save_approved(v, &item).unwrap();
        v
    };
    let id = w.candidate("{}", OTHER);
    let of = |versions: Vec<i64>| {
        let mut r = Registry::open(&w.registry, &w.link).unwrap();
        let data = r.entry(&id).unwrap().data.clone();
        r.set_data(&id, data, versions, Vec::new()).unwrap();
        let e = Registry::open(&w.registry, &w.link).unwrap().entry(&id).unwrap().clone();
        FrozenSet::newest(&w.data()).unwrap().clean_of(&e)
    };
    assert!(of(vec![]).is_ok(), "by its words alone it looks clean");
    let e = of(vec![version]);
    assert!(matches!(e, Err(FrozenError::Contaminated { hits: 1, .. })), "{e:?}");
    let e = of(vec![9_999]);
    assert!(matches!(&e, Err(FrozenError::Unknown(v)) if v.contains("9999")), "{e:?}");
}

/// A training item that is withdrawn leaves neither text nor origin in its version: the conversation it came from still
/// counts, by the hash the export wrote down, and without that nobody can say the evaluation is clean of it.
#[test]
fn a_withdrawn_training_item_still_counts_by_its_conversation() {
    use train_curate::contamination::origin_hashes;
    let w = World::new();
    w.evaluation(0..OWN, true);
    let version = {
        let mut s = Store::open(&w.data()).unwrap();
        let ds = s.create_dataset("treino", DatasetKind::Sft, None).unwrap();
        let v = s.latest_version(ds.id).unwrap().id;
        let content = ItemContent { input: json!({"messages": [{"role": "user", "content": "oi"}]}).to_string(), expected_output: Some("{}".into()), metadata: json!({}) };
        let meta = ItemMeta { id: "retirado".into(), source_trace: Some(trace(60)), source_obs: None, provenance: Provenance::User, taint: Taint::NONE, split: None };
        let item = train_curate::pipeline::scrub_candidate(Item::new(meta, content), &train_curate::PiiScrubber::new()).approve(person(), TaintDecision::Exclude).unwrap();
        s.save_approved(v, &item).unwrap();
        v
    };
    w.withdraw(60);
    let id = w.candidate("{}", OTHER);
    let of = |origins: Vec<String>| {
        let mut e = Registry::open(&w.registry, &w.link).unwrap().entry(&id).unwrap().clone();
        (e.versions, e.origins) = (vec![version], origins);
        FrozenSet::newest(&w.data()).unwrap().clean_of(&e)
    };
    let s = Store::open(&w.data()).unwrap();
    let frozen = s.item_records(*s.sealed_versions().unwrap().last().unwrap(), None).unwrap();
    assert!(of(vec!["outra conversa".into()]).is_ok());
    let e = of(origin_hashes(&frozen[3]));
    assert!(matches!(e, Err(FrozenError::Contaminated { hits: 1, .. })), "{e:?}");
    let e = of(vec![]);
    assert!(matches!(&e, Err(FrozenError::Unknown(v)) if v.contains("de que conversa")), "{e:?}");
}

/// A candidate trained on an item of the frozen set, or on files nobody can find again, is not evaluated; and one whose
/// record says so only after the evaluation is not promoted.
#[test]
fn a_candidate_that_trained_on_the_evaluation_is_refused() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let seen = |i: usize| {
        let c = own_case(i);
        let call = json!([{"type": "function", "function": {"name": "luz", "arguments": c.expect["arguments"]}}]);
        json!({"messages": [c.messages[0], {"role": "assistant", "content": "", "tool_calls": call}], "tools": c.tools}).to_string() + "\n"
    };
    let id = w.candidate(r#"{"nome": "viu"}"#, &(OTHER.to_owned() + &seen(3)));
    let e = w.evaluate(&id).err().unwrap();
    assert!(e.contains("1 de 2 exemplos"), "{e}");

    let id = w.candidate(r#"{"nome": "limpo"}"#, OTHER);
    let g = w.evaluate(&id).unwrap();
    assert!(g.approved());
    let mut r = Registry::open(&w.registry, &w.link).unwrap();
    let was = r.entry(&id).unwrap().data.clone();
    std::fs::write(&was[0].paths[0], "outra coisa\n").unwrap();
    assert!(matches!(w.promote(&g), Err(PromoteError::Frozen(FrozenError::Unknown(_)))), "the file is not the one it trained on");
    let dirty = w.dir.path().join("sujo.jsonl");
    std::fs::write(&dirty, seen(0)).unwrap();
    let sha256 = train_runner::consent::sha256_file(&dirty).unwrap();
    r.set_data(&id, vec![TrainedFile { paths: vec![dirty], sha256 }], Vec::new(), Vec::new()).unwrap();
    assert!(matches!(w.promote(&g), Err(PromoteError::Frozen(FrozenError::Contaminated { hits: 1, .. }))));
    r.set_data(&id, Vec::new(), Vec::new(), Vec::new()).unwrap();
    assert!(matches!(w.promote(&g), Err(PromoteError::Frozen(FrozenError::Unknown(_)))), "added by hand");
    assert_eq!(w.active(), FACTORY_ID);
}

/// Who promotes waits for the registry's lock.
#[test]
fn a_promotion_waits_for_whoever_changes_the_registry() {
    let w = World::new();
    w.evaluation(0..OWN, true);
    let id = w.candidate("{}", OTHER);
    let g = w.evaluate(&id).unwrap();
    let lock = Registry::lock(&w.registry).unwrap();
    std::thread::scope(|s| {
        let t = s.spawn(|| w.promote(&g).is_ok());
        std::thread::sleep(std::time::Duration::from_millis(700));
        assert!(!t.is_finished(), "it did not wait");
        assert!(train_export::registry::intent(&w.registry).is_none());
        drop(lock);
        assert!(t.join().unwrap());
    });
    assert_eq!(w.active(), id);
}
