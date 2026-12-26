//! What the window changes, each on a short-lived thread with its own connection: the pause flag (the same file
//! `kalango-train pause` writes), the retention settings (`config.json`, read by the daemon at every retention
//! pass), retention now, erasing every trace, export, backup and import. Exports and backups follow the store's
//! output-folder rule: the folder must be the person's own, not a link, and without group or other write.

use std::io::Write;
use std::path::{Path, PathBuf};

use train_core::person::PasswordProof;
use train_core::privacy::PersonApproval;
use train_core::{ScoreValue, TraceId};
use train_curate::scrub::scrub_text;
use train_store::config::{Config, TrainingPolicy};
use train_store::registry::{Refused, ScoreKind};
use train_store::rules::CollectionRules;
use train_store::interop::{ExportOptions, Format, ImportOptions, ImportTrust};
use train_store::{RetentionPolicy, Store, StoreError};

use crate::i18n::{tr, trf};
use crate::vm::{bytes, thousands};

pub type Outcome = Result<String, String>;

/// Runs `f` on a thread and hands the outcome to `done` on the GTK main loop.
pub fn spawn<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static, done: impl FnOnce(Result<T, String>) + 'static) {
    let (tx, rx) = async_channel::bounded(1);
    std::thread::spawn(move || {
        let _ = tx.send_blocking(f());
    });
    gtk::glib::spawn_future_local(async move {
        if let Ok(o) = rx.recv().await {
            done(o);
        }
    });
}

fn msg(e: StoreError) -> String {
    match e {
        StoreError::UnsafeOutputDir(p) => trf(
            "The folder {path} is not safe for this file: it must be yours, not a link, and without group or other write (use chmod g-w,o-w, or 0700).",
            &[("path", p.display().to_string())],
        ),
        StoreError::Refused(r) => refused(r).into(),
        other => other.to_string(),
    }
}

fn refused(r: Refused) -> &'static str {
    match r {
        Refused::Name => tr("The name is empty or has more than 64 characters."),
        Refused::Taken => tr("There is already a score with this name."),
        Refused::Reserved => tr("This is the name of an automatic signal. Pick another."),
        Refused::Range => tr("The minimum must be lower than the maximum."),
        Refused::Categories => tr("Write 2 to 20 different categories, each with up to 64 characters."),
        Refused::EmptyText => tr("The text is empty."),
        Refused::LongText => tr("The text has more than 64 KiB."),
        Refused::SameText => tr("The text is the same as an existing version."),
        Refused::Value => tr("The value is outside what this score accepts."),
        Refused::Gone => tr("The trace or the score no longer exists."),
    }
}

/// Defines a score to give by hand.
pub fn create_score(dir: &Path, name: &str, kind: ScoreKind) -> Outcome {
    train_store::paths::ensure_private_dir(dir).map_err(msg)?;
    let mut s = Store::open_with(dir, Config::load(dir).store_options()).map_err(msg)?;
    let d = s.create_score_def(name, kind, &scrub_text).map_err(msg)?;
    Ok(trf("Score “{name}” created. Give it in an open trace.", &[("name", d.name)]))
}

/// Gives a trace one of those scores, or takes it back.
pub fn give_score(dir: &Path, trace: &str, name: &str, value: Option<ScoreValue>) -> Outcome {
    let id = TraceId::from_hex(trace).ok_or_else(|| refused(Refused::Gone).to_owned())?;
    open_rw(dir)?.give_score(&id, name, value.as_ref()).map_err(msg)?;
    Ok(if value.is_some() { tr("Score saved.") } else { tr("Score removed.") }.into())
}

/// Saves a new version of a prompt in the registry, scrubbed. The agent does not read it.
pub fn save_prompt(dir: &Path, name: &str, body: &str) -> Result<(String, i64), String> {
    train_store::paths::ensure_private_dir(dir).map_err(msg)?;
    let mut s = Store::open_with(dir, Config::load(dir).store_options()).map_err(msg)?;
    s.save_prompt_version(name, body, &scrub_text).map_err(msg)
}

pub fn set_paused(dir: &Path, paused: bool) -> Outcome {
    train_store::paths::ensure_private_dir(dir).map_err(msg)?;
    train_ingest::pause::set_paused(dir, paused).map_err(|e| e.to_string())?;
    Ok(if paused {
        tr("Collection paused: the receiver drops and counts, nothing is written.").into()
    } else {
        tr("Collection resumed.").into()
    })
}

/// The person's own click, as the typed proof every approval, consent and write of rules and settings asks for: made
/// only from her login password typed a few minutes ago (`ui::password`); a stale proof is refused.
pub fn person(proof: &PasswordProof) -> Result<PersonApproval, String> {
    PersonApproval::from_ui_click(proof, train_core::time::now_ns()).map_err(|e| e.to_string())
}

/// Saves the collection rules the person edited. Turning outside content on or off records who and when.
pub fn save_rules(dir: &Path, rules: CollectionRules, proof: &PasswordProof) -> Outcome {
    train_store::paths::ensure_private_dir(dir).map_err(msg)?;
    let who = person(proof)?;
    let mut c = Config::load(dir);
    let was = c.collection.include.external;
    let want = rules.include.external;
    let prior = c.collection.external_allowed_by.clone();
    c.collection = rules;
    c.collection.external_allowed_by = prior;
    if want != was {
        c.collection.set_external(want, &who);
    }
    c.save(dir, &who).map_err(msg)?;
    Ok(tr("Collection rules saved.").into())
}

/// Turns the recorded traces into candidates: cleaned of personal data, scored, deduplicated and put in the queue of
/// the "uso-proprio" set (approvals and denials of tools go to "aprovacoes", for KTO). Nothing is approved here.
pub fn curate_now(dir: &Path) -> Outcome {
    use train_core::DatasetKind;
    train_store::paths::ensure_private_dir(dir).map_err(msg)?;
    let mut s = Store::open_with(dir, Config::load(dir).store_options()).map_err(msg)?;
    let mut version = |name: &str, kind: DatasetKind| -> Result<i64, String> {
        let ds = match s.dataset_by_name(name).map_err(msg)? {
            Some(d) => d,
            None => s.create_dataset(name, kind, None).map_err(msg)?,
        };
        Ok(s.latest_version(ds.id).map_err(msg)?.id)
    };
    let sft = version("uso-proprio", DatasetKind::Sft)?;
    let kto = version("aprovacoes", DatasetKind::Kto)?;
    let opts = train_curate::pipeline::Options { rules: Config::load(dir).collection, ..Default::default() };
    let scrubber = train_curate::PiiScrubber::new().with_system_identity();
    let r = train_curate::pipeline::curate(&mut s, sft, Some(kto), &scrubber, &opts).map_err(|e| e.to_string())?;
    Ok(trf(
        "{n} new items in the queue ({r} set aside as duplicates or low quality).",
        &[("n", thousands(r.queued as i64)), ("r", thousands(r.rejected as i64))],
    ))
}

/// The person approves one item from the review pane. Outside content needs `include_external` (the person ticked
/// that they read the risk); the store refuses it otherwise.
pub fn approve_item(dir: &Path, id: &str, include_external: bool, proof: &PasswordProof) -> Outcome {
    use train_core::privacy::TaintDecision;
    let who = person(proof)?;
    let mut s = Store::open_with(dir, Config::load(dir).store_options()).map_err(msg)?;
    let decision = if include_external { TaintDecision::IncludeExplicitly } else { TaintDecision::Exclude };
    train_curate::queue::approve(&mut s, id, who, decision).map_err(|e| e.to_string())?;
    Ok(tr("Approved.").into())
}

pub fn reject_item(dir: &Path, id: &str, reason: &str) -> Outcome {
    let mut s = Store::open_with(dir, Config::load(dir).store_options()).map_err(msg)?;
    train_curate::queue::reject(&mut s, id, reason).map_err(|e| e.to_string())?;
    Ok(tr("Rejected.").into())
}

/// Saves the Configurações choices (retention and quota, GPU use while training) to `config.json`. The receiver
/// reads the retention; the GPU choices (`TrainingPolicy`) are only kept there for now: no trainer reads them yet
/// (the training run sizes its batch from the free memory it measures).
pub fn save_settings(dir: &Path, policy: RetentionPolicy, training: TrainingPolicy, proof: &PasswordProof) -> Outcome {
    train_store::paths::ensure_private_dir(dir).map_err(msg)?;
    let mut c = Config::load(dir);
    let retention_changed = c.retention != policy;
    c.retention = policy;
    c.training = training;
    c.save(dir, &person(proof)?).map_err(msg)?;
    Ok(if retention_changed {
        tr("Saved. The receiver applies it at its next retention pass (every 6 h), or now with “Apply now”.")
    } else {
        tr("Saved.")
    }
    .into())
}

fn open_rw(dir: &Path) -> Result<Store, String> {
    if !dir.join("train.db").exists() {
        return Err(tr("There is no database yet: nothing was collected.").into());
    }
    let mut o = Config::load(dir).store_options();
    o.read_only = false;
    Store::open_with(dir, o).map_err(msg)
}

pub fn retention_now(dir: &Path) -> Outcome {
    let mut s = open_rw(dir)?;
    let Some((p, r)) = s.run_retention_of(dir, train_core::time::now_ns()).map_err(msg)? else {
        return Err(tr("Nothing was erased: your settings could not be read. Save them first.").into());
    };
    Ok(trf(
        "Retention: {age} traces past {days} days and {size} over the cap erased; {before} → {after} in use.",
        &[
            ("age", thousands(r.deleted_by_age as i64)),
            ("days", p.max_age_days.to_string()),
            ("size", thousands(r.deleted_by_size as i64)),
            ("before", bytes(r.bytes_before)),
            ("after", bytes(r.bytes_after)),
        ],
    ))
}

/// Erases every trace (and its observations, scores and search index). Traces used by dataset items or pinned stay,
/// as the retention keeps them; the counters stay (they hold no content).
pub fn erase_all(dir: &Path) -> Outcome {
    let mut s = open_rw(dir)?;
    let policy = RetentionPolicy {
        max_age_days: 0,
        max_bytes: None,
    };
    let r = s.run_retention(&policy, i64::MAX).map_err(msg)?;
    crate::places::settle(dir, true)?;
    let left = s.totals().map_err(msg)?.traces;
    let mut out = trf(
        "{n} traces erased.",
        &[("n", thousands(r.deleted_by_age as i64))],
    );
    if left > 0 {
        out.push(' ');
        out.push_str(&trf(
            "{n} stay because a dataset uses them or they are pinned.",
            &[("n", thousands(left))],
        ));
    }
    Ok(out)
}

/// The month's frozen evaluation set ("avaliação-congelada-2026-12"): one dataset per month, a sealed version per seal.
fn frozen_name() -> String {
    let month = gtk::glib::DateTime::now_local()
        .ok()
        .and_then(|d| d.format("%Y-%m").ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "sem-data".into());
    format!("avaliação-congelada-{month}")
}

/// "Selar divisão": every approved item without a split gets one (a stable hash of the session, so a conversation
/// never falls on two sides), and the evaluation part is copied to a sealed dataset. Nothing is approved here, and the
/// sealed copy cannot change (the store refuses it).
pub fn seal_split(dir: &Path, version_id: i64) -> Outcome {
    let mut s = Store::open_with(dir, Config::load(dir).store_options()).map_err(msg)?;
    let approved = s
        .item_records(version_id, Some(train_core::privacy::ItemStatus::Approved))
        .map_err(msg)?;
    if s.versions_by_id(version_id).map_err(msg)?.is_some_and(|v| v.sealed) {
        return Err(tr("This version is already sealed.").into());
    }
    if approved.is_empty() {
        return Err(tr("There is no approved item to split.").into());
    }
    if approved.iter().any(|r| r.split.is_none()) {
        train_curate::split::assign(&mut s, version_id, train_curate::split::Fractions::default()).map_err(msg)?;
    }
    let f = train_curate::split::freeze_eval(&mut s, version_id, &frozen_name()).map_err(msg)?;
    Ok(trf(
        "{n} items frozen in “{name}”. Training is checked against them from now on.",
        &[("n", thousands(f.items as i64)), ("name", format!("{} v{}", frozen_name(), f.version_n))],
    ))
}

/// The name of a dataset as part of a folder name, which travels with a copy of the folder: without personal data.
pub fn folder_name(name: &str) -> String {
    let keep = |c: char| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '-' };
    scrub_text(name).chars().map(keep).collect()
}

/// The training and validation files of a dataset version (approved items, without the contaminated ones and the
/// evaluation part) in the format of its kind, in a new folder of the export folder.
pub fn export_dataset(data_dir: &Path, version_id: i64, name: &str, kind: &str, n: i64) -> Outcome {
    use train_curate::convert::Format;
    let format = match kind {
        "dpo" => Format::Dpo,
        "kto" => Format::Kto,
        "retrieval" => Format::Retrieval,
        "grpo" => Format::Grpo,
        _ => Format::Sft,
    };
    let mut o = Config::load(data_dir).store_options();
    o.read_only = true;
    let s = Store::open_with(data_dir, o).map_err(msg)?;
    let safe = folder_name(name);
    let base = default_export_dir(data_dir);
    create_export_dir(&base)?;
    let dest = base.join(format!("{safe}-v{n}-{}", stamp()));
    create_export_dir(&dest)?;
    let r = train_curate::export::export(&s, version_id, format, &dest).map_err(msg)?;
    let mut text = trf(
        "{train} training and {validation} validation items written to {path}.",
        &[("train", thousands(r.train as i64)), ("validation", thousands(r.validation as i64)), ("path", tilde(&dest))],
    );
    if !r.contaminated.is_empty() {
        text.push(' ');
        text.push_str(&trf("{n} contaminated items stayed out.", &[("n", thousands(r.contaminated.len() as i64))]));
    }
    Ok(text)
}

/// `~/.local/share/kalango/train/exportacoes` (inside the data folder).
pub fn default_export_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("exportacoes")
}

/// Creates the export folder owner-only (0700) when it does not exist.
pub fn create_export_dir(dir: &Path) -> Result<(), String> {
    train_store::paths::ensure_private_dir(dir).map_err(msg)
}

fn stamp() -> String {
    gtk::glib::DateTime::now_local()
        .ok()
        .and_then(|d| d.format("%Y%m%d-%H%M%S").ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| train_core::time::now_ns().to_string())
}

/// Exports every trace in the Langfuse format, **without content** (the store's allow-list), to a new 0600 file.
pub fn export(data_dir: &Path, folder: &Path) -> Outcome {
    let s = {
        let mut o = Config::load(data_dir).store_options();
        o.read_only = true;
        if !data_dir.join("train.db").exists() {
            return Err(tr("There is no database yet: nothing was collected.").into());
        }
        Store::open_with(data_dir, o).map_err(msg)?
    };
    let dest = folder.join(format!("kalango-train-{}.json", stamp()));
    let f = train_store::paths::create_private_output(&dest).map_err(msg)?;
    let mut w = std::io::BufWriter::new(f);
    let opts = ExportOptions {
        include_content: false,
        ..Default::default()
    };
    let st = match s.export_to(Format::Langfuse, &opts, &mut w) {
        Ok(st) => st,
        Err(e) => {
            drop(w);
            let _ = std::fs::remove_file(&dest);
            return Err(msg(e));
        }
    };
    if let Err(e) = w.flush() {
        let _ = std::fs::remove_file(&dest);
        return Err(e.to_string());
    }
    Ok(trf(
        "Exported {n} traces without content to {path}.",
        &[("n", thousands(st.traces as i64)), ("path", tilde(&dest))],
    ))
}

/// Writes the trail of the person's decisions to a new 0600 file of the export folder.
pub fn export_audit(data_dir: &Path, text: &str) -> Outcome {
    let base = default_export_dir(data_dir);
    create_export_dir(&base)?;
    let dest = base.join(format!("consentimentos-{}.jsonl", stamp()));
    let mut f = train_store::paths::create_private_output(&dest).map_err(msg)?;
    if let Err(e) = f.write_all(text.as_bytes()) {
        let _ = std::fs::remove_file(&dest);
        return Err(e.to_string());
    }
    Ok(trf("Trail exported to {path}.", &[("path", tilde(&dest))]))
}

/// Copies the whole database (with content) to a new 0600 file.
pub fn backup(data_dir: &Path, folder: &Path) -> Outcome {
    if !data_dir.join("train.db").exists() {
        return Err(tr("There is no database yet: nothing was collected.").into());
    }
    let mut o = Config::load(data_dir).store_options();
    o.read_only = true;
    let s = Store::open_with(data_dir, o).map_err(msg)?;
    let dest = folder.join(format!("kalango-train-{}.db", stamp()));
    train_store::paths::check_output_parent(&dest).map_err(msg)?;
    s.backup_to(&dest).map_err(msg)?;
    let size = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
    Ok(trf(
        "Backup of the whole database ({size}, with content) in {path}.",
        &[("size", bytes(size)), ("path", tilde(&dest))],
    ))
}

/// Imports a file (Kalango JSONL or Langfuse) as outside content (`external:file`, tainted, never approved).
pub fn import(data_dir: &Path, file: &Path) -> Outcome {
    use std::io::Read;
    let f = std::fs::File::open(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut buf = Vec::new();
    f.take(train_store::interop::MAX_IMPORT_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| e.to_string())?;
    let mut s = {
        train_store::paths::ensure_private_dir(data_dir).map_err(msg)?;
        let o = Config::load(data_dir).store_options();
        Store::open_with(data_dir, o).map_err(msg)?
    };
    let st = s
        .import_bytes(
            &buf,
            &ImportOptions {
                trust: ImportTrust::External,
            },
        )
        .map_err(msg)?;
    let mut said = trf(
        "Imported {n} traces as outside content (external:file); {skipped} skipped.",
        &[
            ("n", thousands(st.traces as i64)),
            ("skipped", thousands(st.skipped as i64)),
        ],
    );
    if st.unfinished > 0 {
        said.push(' ');
        said.push_str(&trf(
            "{n} came from turns that had not ended when the file was written: their content is hidden, and erased after 24 hours.",
            &[("n", thousands(st.unfinished as i64))],
        ));
    }
    Ok(said)
}

/// A path with the home folder shown as `~`.
pub fn tilde(p: &Path) -> String {
    match std::env::var_os("HOME").map(PathBuf::from) {
        Some(h) if p.starts_with(&h) => {
            format!("~/{}", p.strip_prefix(&h).unwrap_or(p).display())
        }
        _ => p.display().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn the_export_folder_is_created_owner_only() {
        let d = tempfile::tempdir().unwrap();
        let data = d.path().join("kalango/train");
        let ex = default_export_dir(&data);
        assert!(ex.ends_with("kalango/train/exportacoes"));
        create_export_dir(&ex).unwrap();
        let mode = std::fs::metadata(&ex).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);
    }

    #[test]
    fn a_group_writable_folder_is_refused_with_the_fix() {
        let d = tempfile::tempdir().unwrap();
        let data = d.path().join("kalango/train");
        std::fs::create_dir_all(&data).unwrap();
        Store::open(&data).unwrap();
        let open = d.path().join("aberta");
        std::fs::create_dir(&open).unwrap();
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o775)).unwrap();
        let e = export(&data, &open).unwrap_err();
        assert!(e.contains("chmod g-w"), "{e}");
        let e = backup(&data, &open).unwrap_err();
        assert!(e.contains("chmod g-w"), "{e}");
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(export(&data, &open).is_ok());
        assert!(backup(&data, &open).is_ok());
    }

    #[test]
    fn pause_and_retention_settings_land_where_the_daemon_reads_them() {
        let d = tempfile::tempdir().unwrap();
        let data = d.path().join("kalango/train");
        set_paused(&data, true).unwrap();
        assert!(train_ingest::pause::is_paused(&data));
        set_paused(&data, false).unwrap();
        assert!(!train_ingest::pause::is_paused(&data));
        let training = Config::load(&data).training;
        save_settings(
            &data,
            RetentionPolicy {
                max_age_days: 7,
                max_bytes: Some(512 << 20),
            },
            training,
            &PasswordProof::for_tests("ana"),
        )
        .unwrap();
        let c = Config::load(&data);
        assert_eq!(c.retention.max_age_days, 7);
        assert_eq!(c.retention.max_bytes, Some(512 << 20));
    }

    #[test]
    fn apply_now_erases_nothing_while_the_settings_cannot_be_read() {
        let d = tempfile::tempdir().unwrap();
        let data = d.path().join("train");
        drop(Store::open(&data).unwrap());
        assert!(retention_now(&data).is_ok());
        std::fs::write(data.join("config.json"), "{").unwrap();
        assert_eq!(retention_now(&data).unwrap_err(), tr("Nothing was erased: your settings could not be read. Save them first."));
    }
}
