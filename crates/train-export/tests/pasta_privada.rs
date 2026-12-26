//! The GPU tests' run folders (fixed names under /dev/shm by default) refuse a link planted in advance.

use std::os::unix::fs::PermissionsExt;

mod comum;
use comum::private_dir;

#[test]
fn a_link_made_in_advance_is_refused_and_a_real_folder_ends_0700() {
    let base = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    let planted = base.path().join("kalango-ciclo");
    std::os::unix::fs::symlink(elsewhere.path(), &planted).unwrap();
    let r = std::panic::catch_unwind(|| private_dir(&planted.join("e2e")));
    assert!(r.is_err(), "um link plantado não pode virar a pasta da execução");
    assert_eq!(std::fs::read_dir(elsewhere.path()).unwrap().count(), 0, "nada foi criado do outro lado do link");

    let ok = base.path().join("minha/e2e");
    private_dir(&ok);
    private_dir(&ok); // again: the same folder, still ours
    assert_eq!(std::fs::metadata(&ok).unwrap().permissions().mode() & 0o777, 0o700);
    assert_eq!(std::fs::metadata(base.path().join("minha")).unwrap().permissions().mode() & 0o777, 0o700);
}
