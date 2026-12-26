//! Flag de pausa: um arquivo `paused` na pasta de dados. Enquanto existir, o daemon descarta e conta os spans.

use std::fs::OpenOptions;
use std::io;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

pub fn flag_path(data_dir: &Path) -> PathBuf {
    data_dir.join("paused")
}

pub fn is_paused(data_dir: &Path) -> bool {
    std::fs::symlink_metadata(flag_path(data_dir)).is_ok()
}

pub fn set_paused(data_dir: &Path, paused: bool) -> io::Result<()> {
    let p = flag_path(data_dir);
    if paused {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&p)
        {
            Ok(_) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(()),
            Err(e) => Err(e),
        }
    } else {
        // the flag is an empty file: anything else with the name is not ours
        match std::fs::symlink_metadata(&p) {
            Ok(m) if !m.is_file() || m.len() > 0 => return Err(io::Error::other(format!("{} não é a marca de pausa: ficou como está", p.display()))),
            _ => {}
        }
        match std::fs::remove_file(&p) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }
}
