//! Reading what another program wrote: only a regular file (a FIFO or a device would hang the reader), and never more
//! than a limit.

use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

/// Enough for a card, a state or a config.
pub const SMALL: u64 = 1 << 20;
/// A dataset's rows, a trainer's history.
pub const LARGE: u64 = 1 << 30;

/// Opens a regular file, without ever waiting for a writer.
pub fn open(p: &Path) -> io::Result<std::fs::File> {
    let f = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC).open(p)?;
    if !f.metadata()?.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "não é um arquivo comum"));
    }
    Ok(f)
}

/// The whole file, refused when it is longer than `max` bytes or is not UTF-8.
pub fn text(p: &Path, max: u64) -> io::Result<String> {
    String::from_utf8(bytes(p, max)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// [`text`], whatever the bytes are.
pub fn bytes(p: &Path, max: u64) -> io::Result<Vec<u8>> {
    let mut b = Vec::new();
    open(p)?.take(max + 1).read_to_end(&mut b)?;
    if b.len() as u64 > max {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("passa de {max} bytes")));
    }
    Ok(b)
}

/// The last `max` bytes, as text; empty when it cannot be read.
pub fn tail(p: &Path, max: u64) -> String {
    let read = || -> io::Result<Vec<u8>> {
        let mut f = open(p)?;
        let len = f.metadata()?.len();
        f.seek(SeekFrom::Start(len.saturating_sub(max)))?;
        let mut b = Vec::new();
        f.take(max).read_to_end(&mut b)?;
        Ok(b)
    };
    String::from_utf8_lossy(&read().unwrap_or_default()).into_owned()
}

/// Copies to a new file only this user reads and returns the SHA-256 of the bytes written.
pub fn copy_hashed(from: &Path, to: &Path) -> io::Result<String> {
    use sha2::Digest;
    let mut f = open(from)?;
    let mut out = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o400).open(to)?;
    let mut h = sha2::Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        out.write_all(&buf[..n])?;
    }
    out.sync_all()?;
    Ok(crate::consent::hex(&h.finalize()))
}

/// Takes the lock of `f` if nobody has it. It is tried for a moment: a child being started by this program has a copy of
/// every open file, a lock let go included, until it becomes its program.
pub fn try_lock(f: &std::fs::File) -> std::io::Result<bool> {
    for i in 0..5 {
        std::thread::sleep(std::time::Duration::from_millis(if i == 0 { 0 } else { 20 }));
        match f.try_lock() {
            Ok(()) => return Ok(true),
            Err(std::fs::TryLockError::WouldBlock) => {}
            Err(std::fs::TryLockError::Error(e)) => return Err(e),
        }
    }
    Ok(false)
}

/// A name for a temporary folder that says which program it is of (its PID and when it started), so whoever comes after
/// it died can take the folder away ([`sweep_dead`]). `base` ends in `-`, and so does the name.
pub fn mine(base: &str) -> String {
    let me = std::process::id();
    format!("{base}{me}-{}-", crate::run::start_time(me).unwrap_or(0))
}

fn alive(pid: u32, start: u64) -> bool {
    crate::run::start_time(pid) == Some(start)
}

/// Removes from `dir` the folders [`mine`] named for programs that are gone, the ones their record says are ours
/// ([`crate::own::finish_passing`]).
pub fn sweep_dead(dir: &Path, base: &str) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some((pid, rest)) = name.strip_prefix(base).and_then(|r| r.split_once('-')) else { continue };
        let Some((start, _)) = rest.split_once('-') else { continue };
        let (Ok(pid), Ok(start)) = (pid.parse(), start.parse()) else { continue };
        if !alive(pid, start) {
            if let Err(e) = crate::own::finish_passing(&e.path()) {
                eprintln!("kalango-train: {name}: {e}");
            }
        }
    }
}

/// Folders outside the data folder where a program of ours is writing, in a file of the data folder: what a dead one
/// left there is cleaned the next time one opens. Several programs change the list, so each change is under a lock.
pub struct Folders(PathBuf);

#[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
struct Working {
    folder: PathBuf,
    pid: u32,
    start: u64,
}

/// Struck from the list when dropped.
pub struct Noted(Folders, Working);

impl Drop for Noted {
    fn drop(&mut self) {
        if let Err(e) = self.0.strike(&self.1) {
            eprintln!("{}: {e}", self.0.0.display());
        }
    }
}

impl Folders {
    pub fn at(file: PathBuf) -> Folders {
        Folders(file)
    }

    fn read(&self) -> Vec<Working> {
        text(&self.0, SMALL).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    /// Every folder on the list.
    pub fn all(&self) -> Vec<PathBuf> {
        self.read().into_iter().map(|w| w.folder).collect()
    }

    fn change(&self, f: impl FnOnce(&mut Vec<Working>)) -> io::Result<()> {
        let private = |p: &Path, new: bool| std::fs::OpenOptions::new().write(true).create(!new).create_new(new).truncate(false).mode(0o600).open(p);
        let lock = private(&self.0.with_extension("trava"), false)?;
        lock.lock()?;
        let mut all = self.read();
        f(&mut all);
        let tmp = self.0.with_extension("novo");
        // half a file of somebody who died writing it: the lock is ours now
        let _ = std::fs::remove_file(&tmp);
        let mut out = private(&tmp, true)?;
        out.write_all(&serde_json::to_vec_pretty(&all)?)?;
        out.sync_all()?;
        std::fs::rename(&tmp, &self.0)
    }

    fn strike(&self, w: &Working) -> io::Result<()> {
        self.change(|all| {
            if let Some(i) = all.iter().position(|x| x == w) {
                all.remove(i);
            }
        })
    }

    /// To be called before anything is written in `folder`.
    pub fn note(self, folder: &Path) -> io::Result<Noted> {
        let pid = std::process::id();
        let w = Working { folder: std::path::absolute(folder)?, pid, start: crate::run::start_time(pid).unwrap_or(0) };
        self.change(|all| all.push(w.clone()))?;
        Ok(Noted(self, w))
    }

    /// Cleans with `clean` each folder a dead program was writing in; one that it says is clean leaves the list. A folder
    /// that is not there (its disk may not be in) waits for another time.
    pub fn settle(&self, clean: impl Fn(&Path) -> bool) -> io::Result<()> {
        for w in self.read().iter().filter(|w| !alive(w.pid, w.start)) {
            if w.folder.is_dir() && clean(&w.folder) {
                self.strike(w)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fifo_or_a_huge_file_is_refused_at_once() {
        let d = tempfile::tempdir().unwrap();
        let fifo = d.path().join("cano");
        let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: a valid path
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        let (tx, rx) = std::sync::mpsc::channel();
        let p = fifo.clone();
        std::thread::spawn(move || tx.send((text(&p, SMALL).is_err(), tail(&p, 10))));
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(5)).expect("the reader hung"), (true, String::new()));
        let big = d.path().join("grande");
        std::fs::File::create(&big).unwrap().set_len(SMALL * 64).unwrap();
        assert!(text(&big, SMALL).is_err());
        assert_eq!(tail(&big, 10).len(), 10);
    }

    /// Two programs changing the list at once lose nothing of each other, and only what the dead left is cleaned.
    #[test]
    fn the_list_of_folders_keeps_the_living_and_cleans_after_the_dead() {
        let d = tempfile::tempdir().unwrap();
        let list = || Folders::at(d.path().join("lista.json"));
        std::thread::scope(|t| {
            for i in 0..8 {
                let (list, dir) = (list(), d.path().join(i.to_string()));
                t.spawn(move || std::mem::forget(list.note(&dir).unwrap()));
            }
        });
        assert_eq!(list().all().len(), 8);
        let mut gone = std::process::Command::new("true").spawn().unwrap();
        let pid = gone.id();
        gone.wait().unwrap();
        list().change(|all| all.iter_mut().take(3).for_each(|w| w.pid = pid)).unwrap();
        let dead: Vec<PathBuf> = list().all()[..3].to_vec();
        std::fs::create_dir(&dead[0]).unwrap();
        std::fs::create_dir(&dead[1]).unwrap();
        let seen = std::cell::RefCell::new(Vec::new());
        list().settle(|f| { seen.borrow_mut().push(f.to_path_buf()); f == dead[0] }).unwrap();
        assert_eq!(seen.into_inner(), dead[..2], "never one of the living, nor one that is not there");
        assert!(!list().all().contains(&dead[0]) && list().all().len() == 7);

        // and the temporary folders: by the PID and the start, so a PID used again is another program
        let mine = mine("x-");
        let other = format!("x-{}-1-", std::process::id());
        let left = format!("x-{pid}-1-");
        for n in [&mine, &other, &left, &"x-sem-dono".to_string()] {
            std::fs::create_dir_all(d.path().join(n).join("dentro")).unwrap();
        }
        // without the record that says they are ours they stay, whatever the name says
        sweep_dead(d.path(), "x-");
        assert!([&mine, &other, &left].iter().all(|n| d.path().join(n).exists()));
        for n in [&mine, &other, &left] {
            std::fs::remove_dir_all(d.path().join(n)).unwrap();
            let made = crate::own::Passing::new(&d.path().canonicalize().unwrap(), n).unwrap();
            std::fs::create_dir(made.path().join("dentro")).unwrap();
            let record = made.path().join(crate::own::RECORD);
            std::mem::forget(made);
            if n != &mine {
                let text = std::fs::read_to_string(&record).unwrap();
                let kept: Vec<&str> = text.lines().filter(|l| !l.starts_with("processo ")).collect();
                std::fs::write(&record, format!("{}\nprocesso {pid} 1\n", kept.join("\n"))).unwrap();
            }
        }
        sweep_dead(d.path(), "x-");
        assert_eq!([&mine, &other, &left, &"x-sem-dono".to_string()].map(|n| d.path().join(n).exists()), [true, false, false, true]);
    }
}
