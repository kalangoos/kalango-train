//! Treino › Recompensas: the Python functions GRPO may score with. They are code that runs, so each one is known by its
//! file's SHA-256: the two that come with the pinned training tool are checked against the hashes written here, and the
//! person's own run only after she read the code and said so. A changed file is blocked until she reads it again.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use train_core::privacy::PersonApproval;
use train_runner::job::Reward;

use crate::compose::{sha, write_json};
use crate::i18n::{tr, trf};

/// The tool's own files at the pinned commit (file, function, SHA-256, default weight).
const BUILT_IN: &[(&str, &str, &str, f64)] = &[
    ("accuracy.py", "accuracy_reward", "42828d9cb48b2733c8728a53e1f87ac84bfcff41f4415be43f6e0308d35ffe61", 1.0),
    ("length.py", "length_reward", "99092d3467afddf1026ec0e48a813c65a95f4d4ee2b3f2815d9f493f11b326be", 0.2),
];

/// Code longer than this is not read by a person in one sitting, nor shown.
const MAX_BYTES: u64 = 128 * 1024;

/// What the person said of one of her files.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct Note {
    /// The SHA-256 of the code she read (empty: never).
    sha256: String,
    ts_ns: i64,
    who: String,
    /// The weight of each function.
    weights: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum State {
    /// Comes with the training tool, as it was checked.
    Ready,
    /// The person read this very code.
    Reviewed,
    /// Not read yet, or changed since (the hash she read).
    Blocked(Option<String>),
    /// It cannot be reviewed as it is (a hidden character, not text): why.
    Refused(String),
    /// Exists in the training tool, and cannot be used from here: why.
    Configuration(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct RewardRow {
    /// `file.py::function` (what a draft keeps).
    pub id: String,
    pub name: String,
    pub origin: String,
    pub weight: f64,
    pub state: State,
    /// The file, when there is one.
    pub file: Option<PathBuf>,
    pub sha256: String,
}

impl RewardRow {
    /// The runner's reward, only of code that was read.
    pub fn usable(&self) -> Option<Reward> {
        matches!(self.state, State::Ready | State::Reviewed).then(|| Reward { file: self.file.clone().unwrap_or_default(), function: self.name.clone(), weight: self.weight })
    }

    pub fn own(&self) -> bool {
        matches!(self.state, State::Reviewed | State::Blocked(_))
    }
}

/// Why code of the person's does not run.
pub fn unread() -> &'static str {
    tr("this code has to be reviewed before it runs, and again when it changes.")
}

/// Where the person's own reward files are.
pub fn folder(data_dir: &Path) -> PathBuf {
    data_dir.join("recompensas")
}

fn notes_path(data_dir: &Path) -> PathBuf {
    data_dir.join("recompensas.json")
}

fn notes(data_dir: &Path) -> BTreeMap<String, Note> {
    std::fs::read(notes_path(data_dir)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// The top-level functions of a Python file that take completions, in order.
pub fn functions(code: &str) -> Vec<String> {
    code.lines()
        .filter_map(|l| {
            let (name, args) = l.strip_prefix("def ")?.split_once('(')?;
            let ok = !name.is_empty() && !name.starts_with('_') && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            (ok && args.trim_start().starts_with("completions")).then(|| name.to_owned())
        })
        .collect()
}

/// The code of a reward file: a regular file of a sane size (no link: what is read is what is hashed).
pub fn code(file: &Path) -> Result<String, String> {
    let m = std::fs::symlink_metadata(file).map_err(|e| format!("{}: {e}", file.display()))?;
    if !m.is_file() || m.len() > MAX_BYTES {
        return Err(trf("{file} is not a plain Python file of up to 128 KB.", &[("file", file.display().to_string())]));
    }
    let text = crate::plain::decode(train_runner::files::bytes(file, train_runner::files::SMALL).map_err(|e| format!("{}: {e}", file.display()))?)?;
    crate::plain::check(&text, crate::plain::CODE_LINE)?;
    Ok(text)
}

/// Every reward: the tool's, what the tool has and is not used here, and the person's.
pub fn list(data_dir: &Path) -> Vec<RewardRow> {
    let mut out = Vec::new();
    let tool = train_runner::env::Tool::locate().ok().map(|t| t.repo.join("rewards"));
    for (file, name, want, weight) in BUILT_IN {
        let path = tool.as_ref().map(|t| t.join(file));
        let have = path.as_ref().and_then(|p| code(p).ok()).map(|c| sha(c.as_bytes()));
        let state = match &have {
            Some(h) if h == want => State::Ready,
            Some(_) => State::Configuration(tr("The training tool's file is not the one that was checked.").into()),
            None => State::Configuration(tr("The training tool is not installed.").into()),
        };
        out.push(RewardRow {
            id: format!("{file}::{name}"),
            name: (*name).to_owned(),
            origin: tr("built in").into(),
            weight: *weight,
            state,
            file: path,
            sha256: have.unwrap_or_default(),
        });
    }
    let fixed = |id: &str, name: &str, origin: &str, why: &str| RewardRow {
        id: id.into(),
        name: name.into(),
        origin: origin.into(),
        weight: 1.0,
        state: State::Configuration(why.into()),
        file: None,
        sha256: String::new(),
    };
    out.push(fixed("gsm8k", tr("gsm8k recipe"), "tasks/gsm8k/recipe.py", tr("A recipe brings its own dataset from the internet, and training here only uses yours.")));
    out.push(fixed("judge", tr("LLM judge"), tr("served model (llama-server)"), tr("It needs a second model served during the training, which was not verified here.")));

    let notes = notes(data_dir);
    let mut files: Vec<PathBuf> = std::fs::read_dir(folder(data_dir))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "py"))
        .collect();
    files.sort();
    for p in files {
        let file = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let text = match crate::plain::name(&file).and_then(|_| code(&p)) {
            Ok(t) => t,
            Err(why) => {
                let name = crate::plain::shown(&file);
                out.push(RewardRow { id: name.clone(), origin: format!("./recompensas/{name}"), name, weight: 1.0, state: State::Refused(why), file: None, sha256: String::new() });
                continue;
            }
        };
        let h = sha(text.as_bytes());
        let note = notes.get(&file).cloned().unwrap_or_default();
        let state = if note.sha256 == h { State::Reviewed } else { State::Blocked(Some(note.sha256.clone()).filter(|s| !s.is_empty())) };
        for name in functions(&text) {
            out.push(RewardRow {
                id: format!("{file}::{name}"),
                origin: format!("./recompensas/{file}"),
                weight: note.weights.get(&name).copied().unwrap_or(1.0),
                state: state.clone(),
                file: Some(p.clone()),
                sha256: h.clone(),
                name,
            });
        }
    }
    out
}

/// Whether the person read the code of her file with this hash.
pub fn was_read(data_dir: &Path, file: &Path, sha256: &str) -> bool {
    let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
    file.parent() == Some(folder(data_dir).as_path()) && !sha256.is_empty() && notes(data_dir).get(&name).is_some_and(|n| n.sha256 == sha256)
}

/// Whether the code at `file` with this hash may run: the tool's own, as it was checked, and the person's, as she read it.
/// Both run in the trainer's sandbox: no network, and nothing of hers to read but the job's own copies.
pub fn may_run(data_dir: &Path, file: &Path, sha256: &str) -> bool {
    let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let of_tool = train_runner::env::Tool::locate().is_ok_and(|t| file.parent() == Some(t.repo.join("rewards").as_path()));
    was_read(data_dir, file, sha256) || of_tool && BUILT_IN.iter().any(|(f, _, want, _)| *f == name && *want == sha256)
}

/// Copies a Python file into the person's rewards. It stays blocked until she reviews it.
pub fn add(data_dir: &Path, from: &Path) -> Result<String, String> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let name = from.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_owned();
    let stem = name.strip_suffix(".py").unwrap_or_default();
    if stem.is_empty() || !stem.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err(tr("The file's name has to be letters, digits, _ or -, ending in .py.").into());
    }
    // the file she picked may be a link of hers; what is kept is a plain copy
    let real = std::fs::canonicalize(from).map_err(|e| e.to_string())?;
    let text = code(&real)?;
    if functions(&text).is_empty() {
        return Err(tr("There is no reward function in this file: it needs a def name(completions, **kwargs).").into());
    }
    let dir = folder(data_dir);
    train_store::paths::ensure_private_dir(&dir).map_err(|e| e.to_string())?;
    let to = dir.join(&name);
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&to)
        .and_then(|mut f| f.write_all(text.as_bytes()))
        .map_err(|e| if e.kind() == std::io::ErrorKind::AlreadyExists { trf("{file} is already in your rewards.", &[("file", name.clone())]) } else { e.to_string() })?;
    Ok(trf("{file} added. Review its code before using it.", &[("file", name)]))
}

/// The person read this code (`sha256`, the one shown to her) and accepts that it runs.
pub fn review(data_dir: &Path, file: &Path, sha256: &str, who: &PersonApproval) -> Result<String, String> {
    if sha(code(file)?.as_bytes()) != sha256 {
        return Err(tr("The file changed while you were reading it. Open it again.").into());
    }
    let name = file.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let mut all = notes(data_dir);
    let n = all.entry(name.clone()).or_default();
    n.sha256 = sha256.to_owned();
    n.ts_ns = who.ts_ns();
    n.who = who.approver().to_owned();
    write_json(&notes_path(data_dir), &all)?;
    Ok(trf("{file} reviewed. It can score a GRPO training.", &[("file", name)]))
}

/// "a1c4…e90f".
pub fn short(sha256: &str) -> String {
    match (sha256.get(..4), sha256.len().checked_sub(4).and_then(|n| sha256.get(n..))) {
        (Some(a), Some(b)) if sha256.len() > 8 => format!("{a}…{b}"),
        _ => sha256.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CODE: &str = "import re\n\ndef _help(x):\n    return x\n\ndef score(completions, **kw):\n    return [1.0 for _ in completions]\n";

    /// What she would not see she is not asked to accept, and it is said where it is.
    #[test]
    fn code_that_hides_something_cannot_be_reviewed() {
        let d = tempfile::tempdir().unwrap();
        let dir = folder(d.path());
        std::fs::create_dir_all(&dir).unwrap();
        for (name, text) in [("a.py", format!("{CODE}# \u{202e}fim\n").into_bytes()), ("b.py", format!("{CODE}x = '\u{200b}'\n").into_bytes()), ("c.py", [CODE.as_bytes(), b"# \xff\n"].concat()), ("d.py", format!("{CODE}y = 1{}; import os\n", " ".repeat(5000)).into_bytes())] {
            let f = dir.join(name);
            std::fs::write(&f, text).unwrap();
            assert!(code(&f).unwrap_err().contains("Line 8"), "{name}");
            let r = list(d.path()).into_iter().find(|r| r.name == name).unwrap();
            assert!(matches!(r.state, State::Refused(_)) && r.usable().is_none(), "{name}");
        }
    }

    #[test]
    fn own_code_is_blocked_until_read_and_blocked_again_when_it_changes() {
        let d = tempfile::tempdir().unwrap();
        let from = d.path().join("mine.py");
        std::fs::write(&from, CODE).unwrap();
        let data = d.path().join("dados");
        add(&data, &from).unwrap();
        assert!(add(&data, &from).is_err(), "never written over");
        let mine = |data: &Path| list(data).into_iter().find(|r| r.id == "mine.py::score").unwrap();
        let r = mine(&data);
        assert_eq!(r.state, State::Blocked(None));
        assert!(r.usable().is_none());
        let file = r.file.clone().unwrap();
        assert!(!was_read(&data, &file, &r.sha256));

        // what reviewing writes
        let mut all = BTreeMap::new();
        all.insert("mine.py".to_owned(), Note { sha256: r.sha256.clone(), ..Default::default() });
        write_json(&notes_path(&data), &all).unwrap();
        let r = mine(&data);
        assert_eq!(r.usable().unwrap().function, "score");
        assert!(was_read(&data, &file, &r.sha256) && may_run(&data, &file, &r.sha256));
        // the same hash of a file somewhere else is not what she read
        assert!(!was_read(&data, &from, &r.sha256) && !may_run(&data, &from, &r.sha256));

        std::fs::write(&file, format!("{CODE}\nimport os\n")).unwrap();
        let after = mine(&data);
        assert_eq!(after.state, State::Blocked(Some(r.sha256)));
        assert!(after.usable().is_none() && !was_read(&data, &file, &after.sha256) && !may_run(&data, &file, &after.sha256));
    }

    #[test]
    fn only_functions_that_score_completions_are_offered() {
        assert_eq!(functions(CODE), ["score"]);
        assert!(functions("def main(args):\n    pass\n").is_empty());
        assert_eq!(short("a1c4000000e90f"), "a1c4…e90f");
    }
}
