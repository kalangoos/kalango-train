//! Files of the person's, and links, where an export and the app's `llama-server` write. The exporter and the server are invented; no GPU.

use std::collections::BTreeMap;
use std::os::unix::fs::{MetadataExt, symlink};
use std::path::{Path, PathBuf};
use std::time::Duration;

use train_export::gguf::{ExportError, export};
use train_export::serve::LlamaServer;
use train_runner::env::Tool;

const EXPORTER: &str = r#"
import os, sys
out = sys.argv[sys.argv.index("--output-dir") + 1]
import struct
# a whole GGUF: no keys, one tensor "x" of eight 16-bit numbers
head = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + struct.pack("<Q", 1) + b"x" + struct.pack("<IQIQ", 1, 8, 1, 0)
open(os.path.join(out, "m-F16.gguf"), "wb").write(head.ljust(64, b"\0") + b"novo" * 4)
print("exportado")
"#;

/// Names, dates, inodes and contents of everything in a folder.
fn all_of(root: &Path) -> BTreeMap<PathBuf, (i64, i64, u64, Vec<u8>)> {
    let mut out = BTreeMap::new();
    let mut todo = vec![root.to_path_buf()];
    while let Some(p) = todo.pop() {
        let m = std::fs::symlink_metadata(&p).unwrap();
        if m.is_dir() {
            todo.extend(std::fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
        }
        let bytes = if m.is_file() { std::fs::read(&p).unwrap() } else { Vec::new() };
        out.insert(p, (m.mtime(), m.mtime_nsec(), m.ino(), bytes));
    }
    out
}

#[test]
fn an_export_touches_only_what_exports_made() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    let bin = root.join("ferramenta/.venv/bin");
    for f in [&bin, &root.join("llama"), &root.join("modelo"), &root.join("pessoa/.exportacao/saidas"), &root.join("pessoa/vazia")] {
        std::fs::create_dir_all(f).unwrap();
    }
    symlink("/usr/bin/python3", bin.join("python")).unwrap();
    std::fs::write(bin.join("liquid-export-gguf"), EXPORTER).unwrap();
    std::fs::write(root.join("modelo/config.json"), r#"{"model_type": "lfm2"}"#).unwrap();
    std::fs::write(root.join("modelo/model.safetensors"), "pesos").unwrap();
    for f in ["nota", ".exportacao/nota", ".exportacao/saidas/nota", "m-Q4_K_M.gguf", "exportar.log"] {
        std::fs::write(root.join("pessoa").join(f), "dela").unwrap();
    }
    symlink(root.join("pessoa"), root.join("ligado")).unwrap();
    let tool = Tool { repo: root.join("ferramenta"), memory_max: "1G".into(), llama_cpp: Some(root.join("llama")) };
    let export = |out: &str, q: &str| export(&tool, &root.join("modelo"), &[q], &root.join(out), None);

    let before = all_of(&root.join("pessoa"));
    for out in ["pessoa", "pessoa/.exportacao", "ligado", "ligado/gguf", "ligado/vazia"] {
        assert!(matches!(export(out, "Q4_K_M"), Err(ExportError::Own(_))), "{out}");
        assert_eq!(all_of(&root.join("pessoa")), before, "{out}");
    }

    let out = root.join("gguf");
    let made = export("gguf", "F16").unwrap_or_else(|e| panic!("{e}\n{}", std::fs::read_to_string(out.join("exportar.log")).unwrap_or_default()));
    assert!(std::fs::read(&made.files[0].path).unwrap().ends_with(b"novo"));
    assert!(!out.join(".exportacao").exists());
    // the same one again stops before the work, and the one there stays
    std::fs::write(&made.files[0].path, "GGUF dela").unwrap();
    assert!(matches!(export("gguf", "F16"), Err(ExportError::Exists(_))));
    // another in the same folder works, unless the converter makes a name that is taken
    let e = export("gguf", "Q8_0").unwrap_err().to_string();
    assert!(e.contains("já existe"), "{e}");
    assert_eq!(std::fs::read_to_string(&made.files[0].path).unwrap(), "GGUF dela");
    std::fs::remove_file(&made.files[0].path).unwrap();
    // a folder of hers with the name of the export's own
    std::fs::create_dir(out.join(".exportacao")).unwrap();
    std::fs::write(out.join(".exportacao/nota"), "dela").unwrap();
    assert!(export("gguf", "Q8_0").unwrap_err().to_string().contains("ficou como está"));
    assert_eq!(std::fs::read_to_string(out.join(".exportacao/nota")).unwrap(), "dela");
    std::fs::remove_dir_all(out.join(".exportacao")).unwrap();
    export("gguf", "Q8_0").unwrap();
}

#[test]
fn the_server_takes_no_name_that_is_there() {
    let d = tempfile::tempdir().unwrap();
    let at = |n: &str| d.path().join(n);
    std::fs::write(at("nota"), "dela").unwrap();
    symlink(at("nota"), at("ligado")).unwrap();
    for (sock, log) in [("ligado", "novo.log"), ("nota", "novo.log"), ("novo.sock", "ligado"), ("novo.sock", "nota")] {
        let e = LlamaServer::start(Path::new("/nao/existe.gguf"), &at(sock), &at(log), Duration::ZERO).err().expect("deveria recusar");
        assert!(e.contains("já existe"), "{e}");
    }
    assert_eq!(std::fs::read_to_string(at("nota")).unwrap(), "dela");
    assert!(std::fs::symlink_metadata(at("ligado")).unwrap().is_symlink());
}
