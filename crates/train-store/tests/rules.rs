//! Regras de coleta: só a pessoa as escreve, conteúdo de fora fica excluído por padrão, um arquivo editado à mão não
//! liga conteúdo de fora, e o veredito respeita procedência, taint e edição. Dados inventados, pasta temporária.
use std::os::unix::fs::PermissionsExt;
use train_core::privacy::{ApprovalOrigin, PersonApproval};
use train_core::{ExternalKind, Provenance, Taint};
use train_store::config::Config;
use train_store::rules::{CollectionRules, Excluded, Verdict};

/// The data folder is 0700 in real use (the store creates it so); a bare temporary folder follows the umask, and the
/// config is written only into a folder nobody else can write to.
fn private_dir() -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    std::fs::set_permissions(d.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    d
}

fn person(name: &str) -> PersonApproval {
    PersonApproval::for_tests(name, 1_700_000_000_000_000_000, ApprovalOrigin::Ui).unwrap()
}

const MAIL: Provenance = Provenance::External(ExternalKind::Mail);

#[test]
fn by_default_outside_content_and_unknown_origin_stay_out_and_the_rest_comes_in() {
    let r = CollectionRules::default();
    assert!(!r.include.external && r.external_allowed_by.is_none());
    assert_eq!(r.verdict(Provenance::User, Taint::NONE, false), Verdict::Include);
    assert_eq!(r.verdict(Provenance::Agent, Taint::NONE, false), Verdict::Include);
    assert_eq!(r.verdict(Provenance::ToolLocal, Taint::NONE, true), Verdict::Include);
    assert_eq!(r.verdict(MAIL, Taint::of(ExternalKind::Mail), false), Verdict::Exclude(Excluded::External));
    assert_eq!(r.verdict(Provenance::Unknown, Taint::NONE, false), Verdict::Exclude(Excluded::External));
}

#[test]
fn a_taint_on_an_own_provenance_still_counts_as_outside_content() {
    let r = CollectionRules::default();
    let v = r.verdict(Provenance::User, Taint::of(ExternalKind::Web), false);
    assert_eq!(v, Verdict::Exclude(Excluded::External));
}

#[test]
fn a_hand_edited_file_cannot_turn_outside_content_on() {
    let d = private_dir();
    std::fs::write(
        d.path().join("config.json"),
        r#"{"collection":{"include":{"external":true}}}"#,
    )
    .unwrap();
    let c = Config::load(d.path());
    assert!(!c.collection.include.external, "sem registro de quem ligou, lê como desligado");
    assert_eq!(
        c.collection.verdict(MAIL, Taint::of(ExternalKind::Mail), false),
        Verdict::Exclude(Excluded::External)
    );
    // e uma marca de quem ligou sem a chave ligada não liga nada
    std::fs::write(
        d.path().join("config.json"),
        r#"{"collection":{"include":{"external":false},"external_allowed_by":{"by":"x","ts_ns":1}}}"#,
    )
    .unwrap();
    let c = Config::load(d.path());
    assert!(!c.collection.include.external && c.collection.external_allowed_by.is_none());
}

#[test]
fn the_person_turns_outside_content_on_and_the_file_says_who_and_when() {
    let d = private_dir();
    let mut c = Config::default();
    c.collection.set_external(true, &person("ana"));
    c.save(d.path(), &person("ana")).unwrap();
    let back = Config::load(d.path());
    assert!(back.collection.include.external);
    let who = back.collection.external_allowed_by.clone().unwrap();
    assert_eq!((who.by.as_str(), who.ts_ns), ("ana", 1_700_000_000_000_000_000));
    // ligada, o item de fora vira candidato (a aprovação continua exigindo a decisão explícita)
    assert_eq!(
        back.collection.verdict(MAIL, Taint::of(ExternalKind::Mail), false),
        Verdict::Include
    );
    // desligar apaga o registro
    let mut c = back;
    c.collection.set_external(false, &person("ana"));
    c.save(d.path(), &person("ana")).unwrap();
    let off = Config::load(d.path());
    assert!(!off.collection.include.external && off.collection.external_allowed_by.is_none());
}

#[test]
fn switching_provenance_and_edited_off_excludes_exactly_those() {
    let mut r = CollectionRules::default();
    r.include.user = false;
    assert_eq!(r.verdict(Provenance::User, Taint::NONE, false), Verdict::Exclude(Excluded::UserOff));
    assert_eq!(r.verdict(Provenance::Agent, Taint::NONE, false), Verdict::Include);
    r.include.system = false;
    assert_eq!(r.verdict(Provenance::ToolLocal, Taint::NONE, false), Verdict::Exclude(Excluded::SystemOff));
    let mut r = CollectionRules::default();
    r.include.edited = false;
    assert_eq!(r.verdict(Provenance::User, Taint::NONE, true), Verdict::Exclude(Excluded::EditedOff));
    assert_eq!(r.verdict(Provenance::User, Taint::NONE, false), Verdict::Include);
}

#[test]
fn thresholds_out_of_range_go_back_to_the_defaults() {
    let d = private_dir();
    std::fs::write(
        d.path().join("config.json"),
        r#"{"collection":{"thresholds":{"duplicate":7.5,"quality":-1}}}"#,
    )
    .unwrap();
    let c = Config::load(d.path());
    assert_eq!((c.collection.thresholds.duplicate, c.collection.thresholds.quality), (0.92, 0.60));
}

#[test]
fn an_old_config_without_rules_loads_with_the_defaults_and_saving_keeps_the_retention() {
    let d = private_dir();
    std::fs::write(d.path().join("config.json"), r#"{"retention":{"max_age_days":9,"max_bytes":null}}"#).unwrap();
    let mut c = Config::load(d.path());
    assert_eq!(c.collection, CollectionRules::default());
    assert_eq!(c.retention.max_age_days, 9);
    c.collection.thresholds.quality = 0.7;
    c.save(d.path(), &person("ana")).unwrap();
    let back = Config::load(d.path());
    assert_eq!((back.retention.max_age_days, back.collection.thresholds.quality), (9, 0.7));
    let mode = std::fs::metadata(d.path().join("config.json")).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);
}
