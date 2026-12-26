//! `config.json` is there and cannot be read: the stricter values apply, nothing is erased by age, and saving keeps the
//! old file. Invented data, in a temporary folder.

use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::Path;
use train_core::privacy::{ApprovalOrigin, PersonApproval};
use train_store::config::Config;
use train_store::Store;

fn folder() -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    std::fs::set_permissions(d.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    d
}

fn write(d: &Path, name: &str, text: &str) {
    std::fs::write(d.join(name), text).unwrap();
}

fn read(d: &Path, name: &str) -> String {
    std::fs::read_to_string(d.join(name)).unwrap()
}

fn ana() -> PersonApproval {
    PersonApproval::for_tests("ana", 1, ApprovalOrigin::Ui).unwrap()
}

#[test]
fn only_a_file_that_is_there_and_cannot_be_read_counts() {
    let d = folder();
    assert!(!Config::unreadable(d.path()), "no file is a first use");
    assert_eq!(Config::load(d.path()), Config::default());
    for good in [
        "{}",
        r#"{"retention":{"max_age_days":90}}"#,
        r#"{"of_a_newer_version":1}"#,
    ] {
        write(d.path(), "config.json", good);
        assert!(!Config::unreadable(d.path()), "{good}");
    }
    for bad in [
        "",
        "{",
        "[]",
        r#"{"retention":{"max_age_days":"noventa"}}"#,
        r#"{"index_content":1}"#,
        r#"{"retention":[]}"#,
        r#"{"collection":{"include":[]}}"#,
    ] {
        write(d.path(), "config.json", bad);
        assert!(Config::unreadable(d.path()), "{bad}");
        assert_eq!(Config::load(d.path()), Config::strict(), "{bad}");
    }
    std::fs::remove_file(d.path().join("config.json")).unwrap();
    symlink("nowhere", d.path().join("config.json")).unwrap();
    assert!(Config::unreadable(d.path()), "a link to nowhere");
}

#[test]
fn what_protects_the_person_is_at_its_strictest() {
    let c = Config::strict();
    assert!(!c.index_content);
    let i = c.collection.include;
    assert!(
        !i.user
            && !i.system
            && !i.edited
            && !i.external
            && c.collection.external_allowed_by.is_none()
    );
    let k = c.collection.candidates;
    assert!(!k.approved_tool_calls && !k.edited_answers && !k.approvals_and_refusals);
    assert!(!c.training.external_tracking && !c.training.downloads_with_consent);
    assert!(c.training.only_on_ac && c.training.yield_gpu);
}

#[test]
fn nothing_is_erased_by_age_while_the_file_cannot_be_read() {
    let d = folder();
    let mut s = Store::open(d.path()).unwrap();
    let now = 1_700_000_000_000_000_000;
    let (policy, _) = s
        .run_retention_of(d.path(), now)
        .unwrap()
        .expect("no file: the defaults");
    assert_eq!(policy, Config::default().retention);
    write(
        d.path(),
        "config.json",
        r#"{"retention":{"max_age_days":90}}"#,
    );
    assert_eq!(
        s.run_retention_of(d.path(), now)
            .unwrap()
            .unwrap()
            .0
            .max_age_days,
        90
    );
    write(
        d.path(),
        "config.json",
        r#"{"retention":{"max_age_days":90}"#,
    );
    assert!(s.run_retention_of(d.path(), now).unwrap().is_none());
}

#[test]
fn saving_keeps_the_old_file_and_never_writes_over_another() {
    let d = folder();
    write(d.path(), "config.json", "{ a primeira");
    write(d.path(), "config-antigo-1.json", "de outra vez");
    assert_eq!(Config::kept_name(d.path()), "config-antigo-2.json");
    Config::load(d.path()).save(d.path(), &ana()).unwrap();
    assert_eq!(read(d.path(), "config-antigo-1.json"), "de outra vez");
    assert_eq!(read(d.path(), "config-antigo-2.json"), "{ a primeira");
    assert!(!Config::unreadable(d.path()));
    // a file that reads is simply replaced
    Config::default().save(d.path(), &ana()).unwrap();
    assert_eq!(Config::kept_name(d.path()), "config-antigo-3.json");
}

#[test]
fn what_cannot_be_kept_is_not_written_over() {
    let d = folder();
    std::fs::create_dir(d.path().join("config.json")).unwrap();
    write(&d.path().join("config.json"), "dentro", "dela");
    assert!(Config::unreadable(d.path()));
    assert!(Config::default().save(d.path(), &ana()).is_err());
    assert_eq!(read(&d.path().join("config.json"), "dentro"), "dela");
}
