//! When the receiver was last alive: a small file beside the base, renewed while the socket is answered.
//!
//! It is a file and not a row because it must survive a crash of the daemon and be read while it is down, and because
//! writing it must not wait for the base.

use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const FILE: &str = "ultimo-sinal";
/// The time shown has minutes, so a few seconds of error do not change what the person reads.
const EVERY: Duration = Duration::from_secs(5);

/// The last moment (ns since the epoch) the receiver was answering. `None` when nobody knows: never ran, or the file
/// is damaged, or its time has not come yet.
pub fn last_alive_ns(data_dir: &Path, now_ns: i64) -> Option<i64> {
    let v: i64 = std::fs::read_to_string(data_dir.join(FILE))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    (v > 0 && v <= now_ns).then_some(v)
}

pub struct Heartbeat {
    dir: PathBuf,
    last: Option<Instant>,
}

impl Heartbeat {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            dir: data_dir.to_owned(),
            last: None,
        }
    }

    /// Writes the time when the last one is old. A failure is not fatal: the window says nothing about the time.
    pub fn beat(&mut self) {
        if self.last.is_none_or(|t| t.elapsed() >= EVERY) {
            self.last();
        }
    }

    /// Writes the time now (the end of a clean shutdown).
    pub fn last(&mut self) {
        self.last = Some(Instant::now());
        let _ = write(&self.dir, train_core::time::now_ns());
    }
}

/// Whole or not at all: another file, then a rename.
fn write(dir: &Path, ns: i64) -> std::io::Result<()> {
    // a name nobody had: nothing is deleted to make room for it
    let tmp = dir.join(format!("{FILE}.novo-{}-{ns}", std::process::id()));
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)?;
    let done = f.write_all(ns.to_string().as_bytes()).and_then(|_| std::fs::rename(&tmp, dir.join(FILE)));
    if done.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_moment_is_kept_and_a_bad_one_is_unknown() {
        let d = tempfile::tempdir().unwrap();
        let now = train_core::time::now_ns();
        assert_eq!(last_alive_ns(d.path(), now), None, "never ran");
        let mut h = Heartbeat::new(d.path());
        h.beat();
        let first = last_alive_ns(d.path(), i64::MAX).unwrap();
        assert!(first >= now);
        h.beat();
        assert_eq!(last_alive_ns(d.path(), i64::MAX), Some(first), "not at every turn");
        h.last();
        assert!(last_alive_ns(d.path(), i64::MAX).unwrap() > first);
        for bad in ["", "0", "-5", "14:02", "99999999999999999999999"] {
            std::fs::write(d.path().join(FILE), bad).unwrap();
            assert_eq!(last_alive_ns(d.path(), i64::MAX), None, "{bad}");
        }
        std::fs::write(d.path().join(FILE), (now + 1).to_string()).unwrap();
        assert_eq!(last_alive_ns(d.path(), now), None, "in the future");
    }
}
