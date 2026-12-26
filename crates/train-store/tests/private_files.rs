//! Arquivos que o armazém escreve nunca existem com modo diferente de 0600; destinos suspeitos são recusados.

use std::fs;
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
use std::sync::Mutex;
use train_store::{paths, Store};

// `umask` é do processo inteiro: serializa os testes deste arquivo.
static UMASK: Mutex<()> = Mutex::new(());

struct Umask(libc::mode_t);
impl Umask {
    fn set(m: libc::mode_t) -> Self {
        // SAFETY: umask não tem pré-condições.
        Self(unsafe { libc::umask(m) })
    }
}
impl Drop for Umask {
    fn drop(&mut self) {
        // SAFETY: idem.
        unsafe { libc::umask(self.0) };
    }
}

fn mode(p: &std::path::Path) -> u32 {
    fs::symlink_metadata(p).unwrap().mode() & 0o777
}

fn seeded_store(dir: &std::path::Path) -> Store {
    let mut s = Store::open(dir).unwrap();
    let t = train_core::TraceId::from_slice(&[7; 16]).unwrap();
    let mut o = train_core::Observation::new(
        t,
        train_core::SpanId::from_slice(&[1; 8]).unwrap(),
        train_core::ObsKind::Span,
        "x",
    );
    o.end_ns = 5;
    s.ingest(&[train_store::IngestObs { obs: o, root: None }], &[])
        .unwrap();
    s
}

#[test]
fn create_private_output_is_0600_from_the_start_even_with_umask_022() {
    let _g = UMASK.lock().unwrap();
    let _u = Umask::set(0o022);
    let t = tempfile::tempdir().unwrap();
    let outdir = t.path().join("saida");
    paths::ensure_private_dir(&outdir).unwrap();
    let dest = outdir.join("out.json");
    let f = paths::create_private_output(&dest).unwrap();
    assert_eq!(f.metadata().unwrap().mode() & 0o777, 0o600);
    assert_eq!(mode(&dest), 0o600);
    // não sobrescreve nada existente
    assert!(paths::create_private_output(&dest).is_err());
}

#[test]
fn backup_never_exists_with_a_looser_mode() {
    let _g = UMASK.lock().unwrap();
    let _u = Umask::set(0o022);
    let t = tempfile::tempdir().unwrap();
    let s = seeded_store(&t.path().join("data"));
    // enche um pouco para o VACUUM INTO demorar o bastante para o sondador enxergar
    s.conn().execute_batch("CREATE TABLE junk(a); WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<300000) INSERT INTO junk SELECT randomblob(64) FROM c;").unwrap();
    let out_dir = t.path().join("out");
    paths::ensure_private_dir(&out_dir).unwrap();
    let dest = out_dir.join("backup.db");
    let stop = std::sync::atomic::AtomicBool::new(false);
    let bad = std::thread::scope(|sc| {
        let h = sc.spawn(|| {
            let mut bad = Vec::new();
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                if let Ok(md) = fs::symlink_metadata(&dest) {
                    if md.mode() & 0o777 != 0o600 {
                        bad.push(md.mode() & 0o777);
                    }
                }
            }
            bad
        });
        s.backup_to(&dest).unwrap();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        h.join().unwrap()
    });
    assert!(bad.is_empty(), "o backup apareceu com modos {bad:?}");
    assert_eq!(mode(&dest), 0o600);
    // o backup é um banco válido
    let b = Store::open_with(&out_dir.join("copy"), Default::default()).unwrap();
    drop(b);
    let c = rusqlite::Connection::open(&dest).unwrap();
    let n: i64 = c
        .query_row("SELECT COUNT(*) FROM observations", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 1);
}

#[test]
fn symlink_destination_is_refused() {
    let t = tempfile::tempdir().unwrap();
    let s = seeded_store(&t.path().join("data"));
    let out_dir = t.path().join("out");
    paths::ensure_private_dir(&out_dir).unwrap();
    let victim = t.path().join("victim");
    fs::write(&victim, "nao mexa").unwrap();
    let link = out_dir.join("backup.db");
    symlink(&victim, &link).unwrap();
    assert!(s.backup_to(&link).is_err());
    assert!(paths::create_private_output(&link).is_err());
    assert_eq!(fs::read_to_string(&victim).unwrap(), "nao mexa");
    // dangling também
    let dangling = out_dir.join("d.db");
    symlink(t.path().join("nao-existe"), &dangling).unwrap();
    assert!(s.backup_to(&dangling).is_err());
    assert!(!t.path().join("nao-existe").exists());
}

#[test]
fn symlinked_or_writable_parent_is_refused() {
    let t = tempfile::tempdir().unwrap();
    let s = seeded_store(&t.path().join("data"));
    let real = t.path().join("real");
    paths::ensure_private_dir(&real).unwrap();
    let via_link = t.path().join("link");
    symlink(&real, &via_link).unwrap();
    assert!(s.backup_to(&via_link.join("b.db")).is_err());
    assert!(paths::create_private_output(&via_link.join("e.json")).is_err());

    let open = t.path().join("open");
    fs::create_dir(&open).unwrap();
    fs::set_permissions(&open, fs::Permissions::from_mode(0o777)).unwrap();
    assert!(s.backup_to(&open.join("b.db")).is_err());
    assert!(paths::create_private_output(&open.join("e.json")).is_err());
    fs::set_permissions(&open, fs::Permissions::from_mode(0o757)).unwrap();
    assert!(
        paths::create_private_output(&open.join("e.json")).is_err(),
        "gravável por outros"
    );
    // 0o775: escrita de grupo também é recusada (sem exceção para "grupo privado")
    fs::set_permissions(&open, fs::Permissions::from_mode(0o775)).unwrap();
    assert!(paths::check_output_parent(&open.join("e.json")).is_err());
    assert!(s.backup_to(&open.join("b.db")).is_err());
    // 0o755 (sem escrita de grupo/outros, nossa) é aceita
    fs::set_permissions(&open, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(paths::check_output_parent(&open.join("e.json")).is_ok());
    assert!(!open.join("b.db").exists());
    assert!(!open.join("e.json").exists());
}

#[test]
fn failed_backup_leaves_no_file() {
    let t = tempfile::tempdir().unwrap();
    let s = seeded_store(&t.path().join("data"));
    let d = t.path().join("out");
    paths::ensure_private_dir(&d).unwrap();
    let dest = d.join("b.db");
    fs::write(&dest, "existe").unwrap();
    assert!(s.backup_to(&dest).is_err());
    assert_eq!(fs::read_to_string(&dest).unwrap(), "existe");
}

#[test]
fn db_wal_shm_and_dir_are_private() {
    let _g = UMASK.lock().unwrap();
    let _u = Umask::set(0o022);
    let t = tempfile::tempdir().unwrap();
    let dir = t.path().join("kalango/train");
    let s = seeded_store(&dir);
    assert_eq!(mode(&dir), 0o700);
    assert_eq!(mode(&dir.join("train.db")), 0o600);
    for ext in ["-wal", "-shm"] {
        let p = dir.join(format!("train.db{ext}"));
        if p.exists() {
            assert_eq!(mode(&p), 0o600, "{ext}");
        }
    }
    drop(s);
    // um train.db que é link simbólico é recusado
    let d2 = t.path().join("d2");
    paths::ensure_private_dir(&d2).unwrap();
    symlink(t.path().join("alvo"), d2.join("train.db")).unwrap();
    assert!(Store::open(&d2).is_err());
    assert!(!t.path().join("alvo").exists());
}
