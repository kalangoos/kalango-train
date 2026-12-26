//! Caminhos XDG e permissões (pasta 0700, arquivos 0600).

use crate::{Result, StoreError};
use std::fs::{self, OpenOptions};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// `$XDG_DATA_HOME/kalango/train` (padrão `~/.local/share/kalango/train`).
pub fn default_data_dir() -> Option<PathBuf> {
    let base = match std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        Some(v) => PathBuf::from(v),
        None => PathBuf::from(std::env::var_os("HOME")?).join(".local/share"),
    };
    Some(base.join("kalango").join("train"))
}

/// `$XDG_RUNTIME_DIR/kalango`. `None` se não houver `XDG_RUNTIME_DIR` (nunca cai para `/tmp`).
pub fn default_runtime_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty())?;
    Some(PathBuf::from(base).join("kalango"))
}

pub fn set_mode(p: &Path, mode: u32) -> std::io::Result<()> {
    fs::set_permissions(p, fs::Permissions::from_mode(mode))
}

/// Cria `dir` (e os pais, com o modo padrão do sistema) e garante 0700 e dono = uid atual na própria `dir`.
pub fn ensure_private_dir(dir: &Path) -> Result<()> {
    if !dir.exists() {
        if let Some(parent) = dir.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut b = fs::DirBuilder::new();
        std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
        b.create(dir)?;
    }
    let md = fs::metadata(dir)?;
    // SAFETY: getuid não tem pré-condições.
    let me = unsafe { libc::getuid() };
    if md.uid() != me {
        return Err(StoreError::Insecure(dir.to_path_buf()));
    }
    if md.mode() & 0o077 != 0 {
        set_mode(dir, 0o700).map_err(|_| StoreError::Insecure(dir.to_path_buf()))?;
    }
    Ok(())
}

/// Cria o arquivo vazio com 0600 se não existir; se existir, exige arquivo regular nosso (nunca link) e corrige o modo.
pub fn create_private_file(p: &Path) -> Result<()> {
    match create_new_private(p) {
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let md = fs::symlink_metadata(p)?;
            // SAFETY: getuid não tem pré-condições.
            if !md.file_type().is_file() || md.uid() != unsafe { libc::getuid() } {
                return Err(StoreError::Insecure(p.to_path_buf()));
            }
            if md.mode() & 0o077 != 0 {
                set_mode(p, 0o600)?;
            }
            Ok(())
        }
        Err(e) => Err(e.into()),
    }
}

/// `O_CREAT|O_EXCL|O_NOFOLLOW` com modo 0600 já na criação (o umask só pode restringir mais).
fn create_new_private(p: &Path) -> std::io::Result<fs::File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(p)
}

/// A pasta que vai receber um arquivo de saída precisa ser: diretório de verdade (não link simbólico), **da própria
/// pessoa** e **sem escrita de grupo nem de outros** (`0o022`). Sem exceção para "grupo privado": não há como provar
/// que um grupo é só seu (membros em `gr_mem`/`gshadow`, fontes NSS), então qualquer escrita de grupo é recusada.
pub fn check_output_parent(dest: &Path) -> Result<()> {
    let parent = match dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let unsafe_dir = || StoreError::UnsafeOutputDir(parent.to_path_buf());
    let md = fs::symlink_metadata(parent).map_err(|_| unsafe_dir())?;
    // SAFETY: getuid não tem pré-condições.
    let me = unsafe { libc::getuid() };
    if md.file_type().is_symlink()
        || !md.file_type().is_dir()
        || md.uid() != me
        || md.mode() & 0o022 != 0
    {
        return Err(unsafe_dir());
    }
    Ok(())
}

/// Cria (sem sobrescrever, sem seguir links) um arquivo de saída com 0600 **desde a criação**, em pasta segura.
/// Todo arquivo que o armazém ou a CLI escrevem (exportações, backups) nasce por aqui.
pub fn create_private_output(dest: &Path) -> Result<fs::File> {
    check_output_parent(dest)?;
    create_new_private(dest).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => {
            StoreError::Invalid(format!("{} já existe", dest.display()))
        }
        _ => StoreError::Io(e),
    })
}

pub(crate) fn chmod_private_siblings(db: &Path) {
    for ext in ["-wal", "-shm"] {
        let mut s = db.as_os_str().to_owned();
        s.push(ext);
        let p = PathBuf::from(s);
        if p.exists() {
            let _ = set_mode(&p, 0o600);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_parent_policy_is_strict_and_has_no_group_exception() {
        let t = tempfile::tempdir().unwrap();
        let dir = t.path().join("saida");
        fs::create_dir(&dir).unwrap();
        let dest = dir.join("x.json");
        for (mode, ok) in [
            (0o700, true),
            (0o750, true),
            (0o755, true),
            (0o770, false),
            (0o775, false),
            (0o757, false),
            (0o777, false),
            (0o720, false),
            (0o702, false),
        ] {
            set_mode(&dir, mode).unwrap();
            assert_eq!(check_output_parent(&dest).is_ok(), ok, "{mode:o}");
        }
        // recusa com a mensagem que diz como corrigir
        set_mode(&dir, 0o775).unwrap();
        let msg = check_output_parent(&dest).unwrap_err().to_string();
        assert!(msg.contains("chmod g-w") && msg.contains("0700"), "{msg}");
        // pasta de outro dono (a raiz) nunca serve, mesmo sem escrita de grupo/outros
        assert!(check_output_parent(Path::new("/usr/x.json")).is_err());
        // pasta inexistente e não-diretório
        assert!(check_output_parent(&t.path().join("nao/existe/x.json")).is_err());
        let file = t.path().join("arquivo");
        fs::write(&file, "x").unwrap();
        assert!(check_output_parent(&file.join("x.json")).is_err());
    }

    #[test]
    fn private_dir_and_file_modes() {
        let t = tempfile::tempdir().unwrap();
        let d = t.path().join("a/b/kalango/train");
        ensure_private_dir(&d).unwrap();
        assert_eq!(fs::metadata(&d).unwrap().mode() & 0o777, 0o700);
        // pasta existente com modo aberto é corrigida
        set_mode(&d, 0o755).unwrap();
        ensure_private_dir(&d).unwrap();
        assert_eq!(fs::metadata(&d).unwrap().mode() & 0o777, 0o700);
        let f = d.join("x.db");
        create_private_file(&f).unwrap();
        assert_eq!(fs::metadata(&f).unwrap().mode() & 0o777, 0o600);
        set_mode(&f, 0o644).unwrap();
        create_private_file(&f).unwrap();
        assert_eq!(fs::metadata(&f).unwrap().mode() & 0o777, 0o600);
    }
}
