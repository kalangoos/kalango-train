//! The environment the app installed ([`root`]), and whether it is still the one that was installed: every file of it
//! was written down with its SHA-256. A run cannot write there; a disk, another program or the person can.
//!
//! `train-setup` installs and repairs. What is here is what every start of a Python asks ([`quick`]).

use std::collections::BTreeMap;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The environment in use, in [`root`]: a `Tool::repo`. It only gets this name after training a step.
pub const CURRENT: &str = "atual";
/// The standalone Python, in the environment.
pub const PYTHON_DIR: &str = ".venv";
/// What was installed, in the environment.
pub const STATE: &str = "estado.json";

/// One installed file, as it was written.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Seen {
    pub size: u64,
    /// Seconds and nanoseconds.
    pub mtime: (i64, i64),
    pub sha256: String,
    /// Where it leads, when it is a link.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
    /// The package it came from: what to fetch again if it changes.
    pub from: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct State {
    /// The manifest it was made from.
    pub manifest: String,
    pub files: BTreeMap<String, Seen>,
}

#[derive(Debug, thiserror::Error)]
pub enum Broken {
    #[error("o ambiente de treino está incompleto: {0}")]
    State(String),
    #[error("o ambiente de treino mudou desde a instalação ({0} arquivos; o primeiro é {1}): rode `kalango-train ambiente reparar`")]
    Files(usize, String),
}

/// Where the environment lives: `$XDG_DATA_HOME/kalango-train/ambiente`.
pub fn root() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let data = var("XDG_DATA_HOME").filter(|p| p.is_absolute()).unwrap_or_else(|| var("HOME").unwrap_or_else(|| "/".into()).join(".local/share"));
    data.join("kalango-train/ambiente")
}

impl State {
    pub fn read(env: &Path) -> Result<State, Broken> {
        let text = std::fs::read(env.join(STATE)).map_err(|e| Broken::State(format!("{STATE}: {e}")))?;
        serde_json::from_slice(&text).map_err(|e| Broken::State(format!("{STATE}: {e}")))
    }

    /// The files that are not as installed: changed, gone or put there later. Quick looks at size and date, and reads
    /// only the files whose date is another; whole reads every one.
    pub fn changed(&self, env: &Path, whole: bool) -> Vec<String> {
        let same = |name: &str, seen: &Seen| -> bool {
            let path = env.join(name);
            if let Some(to) = &seen.link {
                return std::fs::read_link(&path).is_ok_and(|l| l == Path::new(to));
            }
            let Ok(m) = path.symlink_metadata() else { return false };
            let dated = (m.mtime(), m.mtime_nsec()) == seen.mtime;
            m.is_file() && m.len() == seen.size && ((dated && !whole) || crate::consent::sha256_file(&path).is_ok_and(|s| s == seen.sha256))
        };
        let names: Vec<_> = self.files.iter().collect();
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get().min(8));
        let mut changed: Vec<String> = std::thread::scope(|s| {
            let parts: Vec<_> = names
                .chunks(names.len().div_ceil(threads).max(1))
                .map(|part| s.spawn(move || part.iter().filter(|(n, seen)| !same(n, seen)).map(|(n, _)| n.to_string()).collect::<Vec<_>>()))
                .collect();
            parts.into_iter().flat_map(|t| t.join().unwrap_or_else(|_| vec!["?".into()])).collect()
        });
        self.extra(env, &mut changed);
        changed
    }

    /// What nobody installed: a `.pth` or a module put there would run with the next training.
    fn extra(&self, env: &Path, changed: &mut Vec<String>) {
        let mut folders = vec![PathBuf::new()];
        while let Some(folder) = folders.pop() {
            for e in std::fs::read_dir(env.join(&folder)).into_iter().flatten().flatten() {
                let rel = folder.join(e.file_name());
                if e.file_type().is_ok_and(|t| t.is_dir()) {
                    folders.push(rel);
                } else if rel != Path::new(STATE) && !rel.to_str().is_some_and(|n| self.files.contains_key(n)) {
                    changed.push(rel.display().to_string());
                }
            }
        }
    }
}

/// Before every Python: an installed environment must be as it was installed. A folder without
/// [`STATE`] outside [`root`] is a developer's own and has nothing to compare with.
pub fn quick(env: &Path) -> Result<(), Broken> {
    if !env.join(STATE).exists() && !env.starts_with(root()) {
        return Ok(());
    }
    let state = State::read(env)?;
    match state.changed(env, false) {
        c if c.is_empty() => Ok(()),
        c => Err(Broken::Files(c.len(), crate::output::clean(&c[0]))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_changed_missing_or_added_file_is_found() {
        let dir = tempfile::tempdir().unwrap();
        let env = dir.path();
        std::fs::create_dir_all(env.join("a")).unwrap();
        let mut state = State { manifest: "m".into(), ..Default::default() };
        for name in ["a/x.py", "y.so"] {
            std::fs::write(env.join(name), name).unwrap();
            let m = env.join(name).metadata().unwrap();
            let sha256 = crate::consent::sha256_file(&env.join(name)).unwrap();
            state.files.insert(name.into(), Seen { size: m.len(), mtime: (m.mtime(), m.mtime_nsec()), sha256, link: None, from: "p".into() });
        }
        std::os::unix::fs::symlink("y.so", env.join("z")).unwrap();
        state.files.insert("z".into(), Seen { size: 0, mtime: (0, 0), sha256: String::new(), link: Some("y.so".into()), from: "p".into() });
        let save = |s: &State| std::fs::write(env.join(STATE), serde_json::to_vec(s).unwrap()).unwrap();
        save(&state);
        quick(env).unwrap();

        // only the date is another: the content decides
        std::fs::write(env.join("a/x.py"), "a/x.py").unwrap();
        quick(env).unwrap();
        // same size and date, other content: only the whole reading sees it
        let date = env.join("y.so").metadata().unwrap().modified().unwrap();
        std::fs::write(env.join("y.so"), "Y.so").unwrap();
        std::fs::File::options().write(true).open(env.join("y.so")).unwrap().set_modified(date).unwrap();
        quick(env).unwrap();
        assert_eq!(state.changed(env, true), ["y.so"]);
        std::fs::write(env.join("y.so"), "y.so").unwrap();

        std::fs::write(env.join("a/novo.pth"), "import os").unwrap();
        assert!(matches!(quick(env), Err(Broken::Files(1, f)) if f == "a/novo.pth"));
        std::fs::remove_file(env.join("a/novo.pth")).unwrap();
        std::fs::remove_file(env.join("z")).unwrap();
        std::os::unix::fs::symlink("/bin/sh", env.join("z")).unwrap();
        std::fs::write(env.join("a/x.py"), "outro").unwrap();
        assert_eq!(state.changed(env, false), ["a/x.py", "z"]);
        std::fs::write(env.join(STATE), "{").unwrap();
        assert!(matches!(quick(env), Err(Broken::State(_))));
        // a developer's own folder has no list
        std::fs::remove_file(env.join(STATE)).unwrap();
        quick(env).unwrap();
        quick(&root().join(CURRENT)).unwrap_err();
    }
}
