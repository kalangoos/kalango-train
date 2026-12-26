//! The whole installation from an invented manifest and a server of this test on 127.0.0.1: cuts, wrong hashes, files
//! that attack, repair and removal. No network, no GPU, no real package.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Cursor, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};
use tar::EntryType::{self, Fifo, Link, Regular, Symlink};
use train_runner::own::{Kept, Own, HERS};
use train_runner::installed::{self, State};
use train_setup::fetch::Failure;
use train_setup::install::{Blocker, Event, Setup, SetupError, Status, Step};
use train_setup::manifest::{Manifest, Model, ModelFile, Python, Wheel};

const SITE: &str = ".venv/lib/python3.12/site-packages";
const PROGRAM: &str = env!("CARGO_BIN_EXE_kalango-train-ambiente");

fn sha(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|b| format!("{b:02x}")).collect()
}

/// What the server does with one file.
#[derive(Clone, Default)]
struct Answer {
    bytes: Vec<u8>,
    /// Closes after this many bytes of each answer.
    cut: Option<usize>,
    /// Ignores `Range`.
    from_start: bool,
    /// Another status, with this `Location`.
    other: Option<(u16, String)>,
    /// Sends what `cut` lets it and then neither goes on nor closes.
    stuck: bool,
}

#[derive(Default)]
struct Server {
    files: Mutex<HashMap<String, Answer>>,
    /// Path and first byte of each request.
    asked: Mutex<Vec<(String, usize)>>,
}

impl Server {
    fn start() -> (Arc<Server>, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = Arc::new(Server::default());
        let s = server.clone();
        std::thread::spawn(move || {
            for c in listener.incoming().flatten() {
                let s = s.clone();
                std::thread::spawn(move || s.answer(c));
            }
        });
        (server, url)
    }

    fn answer(&self, mut c: TcpStream) -> Option<()> {
        let mut lines = BufReader::new(c.try_clone().ok()?).lines().map_while(Result::ok);
        let path = lines.next()?.split(' ').nth(1)?.trim_start_matches('/').to_owned();
        let mut from = 0;
        for l in lines.by_ref().take_while(|l| !l.is_empty()) {
            if let Some(n) = l.to_lowercase().strip_prefix("range: bytes=") {
                from = n.trim_end_matches('-').parse().ok()?;
            }
        }
        self.asked.lock().unwrap().push((path.clone(), from));
        let Some(a) = self.files.lock().unwrap().get(&path).cloned() else {
            write!(c, "HTTP/1.1 404 No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").ok()?;
            return None;
        };
        if let Some((code, to)) = a.other {
            write!(c, "HTTP/1.1 {code} Other\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").ok()?;
            return None;
        }
        let from = if a.from_start { 0 } else { from };
        let body = a.bytes.get(from..)?;
        let range = if from > 0 { format!("Content-Range: bytes {from}-{}/{}\r\n", a.bytes.len() - 1, a.bytes.len()) } else { String::new() };
        let status = if from > 0 { "206 Part" } else { "200 All" };
        write!(c, "HTTP/1.1 {status}\r\n{range}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()).ok()?;
        c.write_all(&body[..a.cut.unwrap_or(body.len()).min(body.len())]).ok()?;
        if a.stuck {
            loop {
                std::thread::park();
            }
        }
        Some(())
    }

    fn put(&self, bytes: &[u8]) -> String {
        self.files.lock().unwrap().insert(sha(bytes), Answer { bytes: bytes.to_vec(), ..Default::default() });
        sha(bytes)
    }

    fn change(&self, sha: &str, f: impl FnOnce(&mut Answer)) {
        f(self.files.lock().unwrap().get_mut(sha).unwrap());
    }

    fn asked(&self) -> Vec<(String, usize)> {
        std::mem::take(&mut *self.asked.lock().unwrap())
    }
}

/// The RECORD of these files, written by Python: the code under test is not compared with itself.
fn record(own: &str, files: &[(&str, &str)]) -> String {
    let code = "import base64,hashlib,json,sys\nfor n,t in json.load(sys.stdin):\n b=t.encode(); h=base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip('=')\n print(f'{n},sha256={h},{len(b)}')\nprint(sys.argv[1] + ',,')";
    let mut c = std::process::Command::new("/usr/bin/python3")
        .args(["-I", "-c", code, own])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    c.stdin.take().unwrap().write_all(serde_json::to_string(files).unwrap().as_bytes()).unwrap();
    String::from_utf8(c.wait_with_output().unwrap().stdout).unwrap()
}

/// A wheel with these files and, unless it brings one, the RECORD of them.
fn wheel(files: &[(&str, &str)]) -> Vec<u8> {
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let name = format!("{}-1.dist-info/RECORD", files[0].0.split('/').next().unwrap());
    let own = record(&name, files);
    let more = [(name.as_str(), own.as_str())];
    let more = if files.iter().any(|(n, _)| n.ends_with("RECORD")) { &[][..] } else { &more[..] };
    for (name, text) in files.iter().chain(more) {
        zip.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
        zip.write_all(text.as_bytes()).unwrap();
    }
    zip.finish().unwrap().into_inner()
}

/// The system's interpreter in the shape of the standalone one.
fn python(more: &[(&str, EntryType, &str)]) -> Vec<u8> {
    let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast()));
    let mut add = |name: &str, kind: EntryType, body: &[u8], link: &str| {
        let mut h = tar::Header::new_gnu();
        h.set_entry_type(kind);
        h.set_mode(0o755);
        h.set_size(body.len() as u64);
        if !link.is_empty() {
            h.set_link_name(link).unwrap();
        }
        // the name as it is, also the ones a careful writer would refuse
        h.as_gnu_mut().unwrap().name[..name.len()].copy_from_slice(name.as_bytes());
        h.set_cksum();
        tar.append(&h, body).unwrap();
    };
    add("python/bin/python3.12", Regular, &std::fs::read("/usr/bin/python3.12").unwrap(), "");
    add("python/bin/python", Symlink, b"", "python3.12");
    add("python/pyvenv.cfg", Regular, b"home = /usr/bin\n", "");
    for (name, kind, link) in more {
        add(name, *kind, b"", link);
    }
    tar.into_inner().unwrap().finish().unwrap()
}

/// Stands for the first package the proof imports: it ends the proof well if the environment has everything.
const DATASETS: &str = "import sys, torch, nvidia.lib, liquid_finetune\nassert torch.VALOR == 7 and liquid_finetune.main\nprint('treinou')\nsys.exit(0)\n";

struct Scene {
    _dir: tempfile::TempDir,
    server: Arc<Server>,
    setup: Setup,
}

/// Builds the manifest and the server from wheels given as name and bytes.
fn scene_with(wheels: Vec<(&str, Vec<u8>)>, python: Vec<u8>) -> Scene {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().canonicalize().unwrap();
    let source = base.join("sistema/liquid-finetune");
    let write = |p: PathBuf, text: &str| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    };
    for (f, text) in [
        ("COMMIT", train_runner::env::PINNED_COMMIT),
        ("pyproject.toml", "[project]"),
        ("LICENSE", "MIT"),
        ("de-fora.txt", "x"),
        ("src/liquid_finetune/__init__.py", "def main(): pass\n"),
        ("src/liquid_finetune/__pycache__/x.pyc", "x"),
    ] {
        write(source.join(f), text);
    }
    write(base.join("pci/0000/vendor"), "0x10de");
    write(base.join("pci/0000/class"), "0x030000");
    write(base.join("driver"), "NVRM");

    let (server, url) = Server::start();
    let model = [("config.json", "{}".to_owned()), ("sub/model.safetensors", "peso".repeat(50_000))]
        .iter()
        .map(|(p, t)| ModelFile { path: p.to_string(), size: t.len() as u64, sha256: server.put(t.as_bytes()) })
        .collect();
    let of = |(name, b): &(&str, Vec<u8>)| Wheel {
        name: name.to_string(),
        version: "1".into(),
        url: format!("https://files.pythonhosted.org/{name}.whl"),
        size: b.len() as u64,
        sha256: server.put(b),
        installed: 1000,
        license: "MIT".into(),
        pth: vec!["listado.pth".into()],
    };
    let manifest = Manifest {
        python: Python {
            version: "3.12".into(),
            url: "https://github.com/python".into(),
            sha256: server.put(&python),
            license: "PSF".into(),
            confirmed: false,
        },
        wheels: wheels.iter().map(of).collect(),
        models: vec![Model { id: "Org/M".into(), revision: "r1".into(), license: "LFM".into(), files: model }],
    };
    let setup = Setup {
        root: base.join("ambiente"),
        source,
        hub: base.join("hub"),
        helper: PROGRAM.into(),
        manifest,
        manifest_id: "m1".into(),
        mirror: Some(url),
        pci: base.join("pci"),
        driver: base.join("driver"),
    };
    Scene { _dir: dir, server, setup }
}

fn scene() -> Scene {
    let large = "x".repeat(300_000);
    let torch = [
        ("torch/__init__.py", "VALOR = 7\n"),
        ("torch/grande.bin", large.as_str()),
        ("t-1.data/scripts/torchrun", "#!python"),
        ("t-1.data/headers/t.h", "h"),
        ("t-1.data/data/share/t", "t"),
    ];
    let nvidia = [("n-1.data/purelib/nvidia/lib/__init__.py", ""), ("listado.pth", "")];
    let wheels = vec![("torch", wheel(&torch)), ("nvidia-x", wheel(&nvidia)), ("datasets", wheel(&[("datasets/__init__.py", DATASETS)]))];
    scene_with(wheels, python(&[]))
}

impl Scene {
    fn install(&self) -> Result<Vec<Event>, SetupError> {
        let mut events = Vec::new();
        self.setup.install(&self.setup.plan().accept("pessoa"), &AtomicBool::new(false), &mut |e| events.push(e))?;
        Ok(events)
    }

    fn torch(&self) -> String {
        self.setup.manifest.wheels[0].sha256.clone()
    }

    fn in_site(&self, name: &str) -> PathBuf {
        self.setup.root.join("atual").join(SITE).join(name)
    }

    /// Puts a file in the download folder before the installation.
    fn fetched(&self, name: &str, text: &str) {
        let own = Own::begin(&self.setup.root).unwrap();
        std::fs::write(own.make("baixados").unwrap().path().join(name), text).unwrap();
    }

    fn left(&self) -> Vec<String> {
        let mut names: Vec<_> = std::fs::read_dir(&self.setup.root).unwrap().flatten().map(|e| e.file_name().into_string().unwrap()).collect();
        // the list of what is in "atual" is named by the folder's inode
        names.retain(|n| !n.starts_with("itens-"));
        names.sort();
        names
    }
}

/// First bytes asked of one file.
fn starts(asked: &[(String, usize)], sha: &str) -> Vec<usize> {
    asked.iter().filter(|(p, _)| p == sha).map(|(_, from)| *from).collect()
}

#[test]
fn installs_proves_repairs_and_removes() {
    let s = scene();
    let current = s.setup.root.join("atual");
    let plan = s.setup.plan();
    assert_eq!(plan.blockers, []);
    assert_eq!(plan.downloads.iter().map(|(h, _)| h.as_str()).collect::<Vec<_>>(), ["files.pythonhosted.org", "github.com", "huggingface.co"]);
    assert!(s.server.asked().is_empty() && !s.setup.root.exists(), "olhar o plano não baixa nem escreve nada");
    assert_eq!(s.setup.status(true), Status::Absent);

    let events = s.install().unwrap();
    let steps: Vec<Step> = events.iter().filter_map(|e| if let Event::Step(s) = e { Some(*s) } else { None }).collect();
    assert_eq!(steps, [Step::Checking, Step::Downloading, Step::Installing, Step::Proving]);
    assert!(events.iter().any(|e| matches!(e, Event::Bytes { done, .. } if *done > 500_000)));
    assert_eq!(s.setup.status(true), Status::Ready);
    assert_eq!(s.left(), ["aceite.json", "atual", "dono", "ordem.json", "trava"]);
    // what a wheel brings for other places stays out, and so does what the source has besides its code
    let files = State::read(&current).unwrap().files;
    assert!(files.contains_key(&format!("{SITE}/nvidia/lib/__init__.py")));
    let left_out = ["torchrun", "t.h", "share", "de-fora", ".pyc"];
    assert!(!files.keys().any(|f| left_out.iter().any(|x| f.contains(x))), "{:?}", files.keys());
    let model = s.setup.hub.join("models--Org--M/snapshots/r1");
    assert_eq!(std::fs::read_to_string(model.join("sub/model.safetensors")).unwrap().len(), 200_000);
    assert_eq!(std::fs::read_to_string(s.setup.hub.join("models--Org--M/refs/main")).unwrap(), "r1");
    installed::quick(&current).unwrap();

    // again: nothing to do, nothing fetched
    s.server.asked();
    assert_eq!(s.setup.plan().download(), 0);
    s.install().unwrap();
    assert!(s.server.asked().is_empty());

    // one package changed, somebody's `.pth` added: only that package is fetched, and the rest is the same file
    let untouched = s.in_site("nvidia/lib/__init__.py");
    let before = untouched.metadata().unwrap().ino();
    std::fs::write(s.in_site("torch/__init__.py"), "VALOR = 8\n").unwrap();
    std::fs::write(s.in_site("alheio.pth"), "import os\n").unwrap();
    assert!(matches!(s.setup.status(false), Status::Broken(f) if f.len() == 2));
    assert!(installed::quick(&current).is_err(), "um treino não começa num ambiente mudado");
    std::fs::write(s.setup.root.join("atual/nota.txt"), "dela").unwrap();
    let events = s.install().unwrap();
    assert_eq!(s.server.asked(), [(s.torch(), 0)]);
    // what she added does not go on in the environment in use, and is not lost either
    let old = |name: &str| Kept { path: s.setup.root.join("velho").join(name), why: HERS.into() };
    let hers = vec![old(&format!("{SITE}/alheio.pth")), old("nota.txt")];
    assert_eq!(events.last(), Some(&Event::Stayed(hers.clone())));
    assert_eq!(std::fs::read_to_string(&hers[1].path).unwrap(), "dela");
    assert_eq!(seen(&s.setup.root.join("velho")).values().filter(|(_, b)| !b.is_empty()).count(), 2, "o resto do velho saiu");
    assert_eq!(s.setup.status(true), Status::Ready);
    assert!(!s.in_site("alheio.pth").exists());
    assert_eq!(untouched.metadata().unwrap().ino(), before);

    // removing: a file of hers beside ours, one in a folder of hers, one in the place of ours
    let python = s.in_site("torch/__init__.py");
    std::fs::remove_file(&python).unwrap();
    for (f, text) in [(s.in_site("torch/dela.py"), "a"), (s.in_site("dela/fundo/x"), "b"), (python.clone(), "c")] {
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(f, text).unwrap();
    }
    let kept = s.setup.remove(false).unwrap();
    let site = |n: &str| Kept { path: s.in_site(n), why: HERS.into() };
    let added = [site("dela/fundo/x"), site("torch/__init__.py"), site("torch/dela.py")];
    assert_eq!(kept, [&added[..], &hers[..]].concat());
    assert!(kept.iter().all(|k| k.path.is_file()));
    assert_eq!(seen(&current).values().filter(|(_, b)| !b.is_empty()).count(), 3, "só o que é dela");
    assert_eq!(s.setup.status(false), Status::Absent);
    // she takes hers away, and then everything goes
    for k in &kept {
        std::fs::remove_file(&k.path).unwrap();
    }
    std::fs::remove_dir_all(s.in_site("dela")).unwrap();
    assert_eq!(s.setup.remove(false).unwrap(), []);
    assert_eq!(s.left(), ["aceite.json", "dono", "ordem.json", "trava"]);
    assert_eq!(s.setup.status(false), Status::Absent);
    assert!(model.exists());
    assert_eq!(s.setup.remove(true).unwrap(), []);
    assert_eq!(std::fs::read_dir(&s.setup.hub).unwrap().count(), 0);
    // and it can be installed again
    s.install().unwrap();
    assert_eq!(s.setup.status(true), Status::Ready);
}

/// Everything below `dir`: path, inode, and what it holds.
fn seen(dir: &Path) -> BTreeMap<PathBuf, (u64, Vec<u8>)> {
    let mut all = BTreeMap::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        for p in std::fs::read_dir(&d).into_iter().flatten().flatten().map(|e| e.path()) {
            let m = p.symlink_metadata().unwrap();
            let holds = match () {
                _ if m.is_symlink() => std::fs::read_link(&p).unwrap().into_os_string().into_encoded_bytes(),
                _ if m.is_dir() => Vec::new(),
                _ => std::fs::read(&p).unwrap(),
            };
            if m.is_dir() {
                todo.push(p.clone());
            }
            all.insert(p, (m.ino(), holds));
        }
    }
    all
}

/// The model as the programs of Hugging Face leave it, put there by the person.
fn her_model(s: &Scene, files: &[(&str, &str)]) -> PathBuf {
    let repo = s.setup.hub.join("models--Org--M");
    for (name, text) in files {
        let (blob, link) = (repo.join("blobs").join(sha(text.as_bytes())), repo.join("snapshots/r1").join(name));
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::create_dir_all(link.parent().unwrap()).unwrap();
        std::fs::write(&blob, text).unwrap();
        std::os::unix::fs::symlink(&blob, &link).unwrap();
    }
    repo
}

#[test]
fn a_model_the_person_downloaded_is_never_deleted() {
    let s = scene();
    let repo = her_model(&s, &[("config.json", "{}"), ("sub/model.safetensors", &"peso".repeat(50_000))]);
    let before = seen(&s.setup.hub);
    s.install().unwrap();
    assert_eq!(seen(&s.setup.hub), before, "instalar não mexe no que já está certo");
    let kept = s.setup.remove(true).unwrap();
    assert_eq!(kept, [Kept { path: repo, why: HERS.into() }]);
    assert_eq!(seen(&s.setup.hub), before);
    assert_eq!(s.setup.status(false), Status::Absent);
}

#[test]
fn of_a_model_half_hers_only_our_half_goes() {
    let s = scene();
    let repo = her_model(&s, &[("config.json", "{}")]);
    std::fs::create_dir(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), "dela").unwrap();
    let before = seen(&s.setup.hub);
    s.install().unwrap();
    assert_eq!(std::fs::read_to_string(repo.join("refs/main")).unwrap(), "dela");
    let weights = std::fs::canonicalize(repo.join("snapshots/r1/sub/model.safetensors")).unwrap();
    // another revision of hers that uses the weights this app fetched
    std::fs::create_dir(repo.join("snapshots/r2")).unwrap();
    let uses = repo.join("snapshots/r2/pesos");
    std::os::unix::fs::symlink(Path::new("../../blobs").join(weights.file_name().unwrap()), &uses).unwrap();
    let kept = s.setup.remove(true).unwrap();
    assert!(kept.iter().any(|k| k.path == weights && k.why.contains("usa este")), "{kept:?}");
    assert!(kept.iter().any(|k| k.path == uses && k.why == HERS), "{kept:?}");
    assert_eq!(std::fs::read(&uses).unwrap().len(), 200_000);
    std::fs::remove_dir_all(repo.join("snapshots/r2")).unwrap();
    s.setup.remove(true).unwrap();
    assert_eq!(seen(&s.setup.hub), before);
}

/// Put there after, with the name of what this app had put.
#[test]
fn what_took_the_place_of_ours_stays() {
    let s = scene();
    s.install().unwrap();
    let repo = s.setup.hub.join("models--Org--M");
    let link = repo.join("snapshots/r1/config.json");
    std::fs::remove_file(&link).unwrap();
    std::fs::write(&link, "dela").unwrap();
    std::fs::rename(s.setup.root.join("atual"), s.setup.root.join("guardado")).unwrap();
    std::fs::create_dir(s.setup.root.join("atual")).unwrap();
    std::fs::write(s.setup.root.join("atual/x"), "dela").unwrap();
    // nor is it replaced by an installation
    assert!(matches!(s.install(), Err(SetupError::Io(..))));
    assert_eq!(std::fs::read_to_string(s.setup.root.join("atual/x")).unwrap(), "dela");
    let kept = s.setup.remove(true).unwrap();
    let paths: Vec<_> = kept.iter().map(|k| k.path.clone()).collect();
    assert_eq!(paths, [s.setup.root.join("atual"), link.clone()], "{kept:?}");
    assert_eq!(std::fs::read_to_string(&link).unwrap(), "dela");
    assert!(s.setup.root.join("guardado").is_dir() && s.setup.root.join("atual/x").exists());
}

#[test]
fn a_folder_without_our_record_is_neither_used_nor_deleted() {
    let s = scene();
    let repo = her_model(&s, &[("config.json", "{}")]);
    for name in ["atual", "novo", "velho", "baixados", "prova"] {
        std::fs::create_dir_all(s.setup.root.join(name)).unwrap();
        std::fs::write(s.setup.root.join(name).join("x"), "dela").unwrap();
    }
    let before = (seen(&s.setup.root), seen(&s.setup.hub));
    assert!(matches!(s.install(), Err(SetupError::Own(_))));
    let kept = s.setup.remove(true).unwrap();
    assert_eq!(kept.iter().map(|k| &k.path).collect::<Vec<_>>(), [&s.setup.root, &repo]);
    assert_eq!((seen(&s.setup.root), seen(&s.setup.hub)), before);
}

#[test]
fn a_cut_goes_on_from_where_it_was_also_in_another_try() {
    let s = scene();
    let half = s.setup.manifest.wheels[0].size as usize / 2 + 1;
    let model = s.setup.manifest.models[0].files[1].sha256.clone();
    s.server.change(&s.torch(), |a| a.cut = Some(half));
    // cut and cut again with nothing received: gives up, and keeps what came
    s.server.change(&model, |a| a.cut = Some(0));
    assert!(matches!(s.install(), Err(SetupError::Step(Failure::Network(_)))));
    let asked = s.server.asked();
    assert_eq!(starts(&asked, &s.torch()), [0, half], "a segunda metade é pedida a partir da primeira");
    assert_eq!(starts(&asked, &model).len(), 5);
    assert_eq!(s.setup.status(false), Status::Absent);
    // the next try asks only for what is missing
    s.server.change(&model, |a| a.cut = None);
    s.install().unwrap();
    assert_eq!(s.server.asked(), [(model, 0)]);

    // a server that does not know how to go on starts over, and the file is still the right one
    let s = scene();
    s.fetched(&format!("{}.part", s.torch()), "lixo");
    s.server.change(&s.torch(), |a| a.from_start = true);
    s.install().unwrap();
    // and a piece that is not of this file is thrown away
    let s = scene();
    s.fetched(&format!("{}.part", s.torch()), "lixo");
    s.install().unwrap();
    assert_eq!(starts(&s.server.asked(), &s.torch()), [4, 0]);
}

#[test]
fn what_is_not_the_file_is_never_installed() {
    // other bytes of the same size; more bytes than the manifest says
    let changes: [fn(&mut Vec<u8>); 2] = [|b| b[100] ^= 1, |b| b.push(0)];
    for change in changes {
        let s = scene();
        s.server.change(&s.torch(), |a| change(&mut a.bytes));
        assert!(matches!(s.install(), Err(SetupError::Step(Failure::Hash(n))) if n == "torch"));
        assert_eq!(s.setup.status(false), Status::Absent);
        assert!(!s.setup.root.join("baixados").join(s.torch()).exists());
    }
    // changed on the disk after the download
    let s = scene();
    s.fetched(&s.torch(), "outro");
    assert!(matches!(s.install(), Err(SetupError::Step(Failure::Hash(n))) if n == "torch"));
    // another place, another answer
    let s = scene();
    let answer = |code: u16, to: &str| s.server.change(&s.torch(), |a| a.other = Some((code, to.into())));
    answer(302, "https://outro.exemplo/torch.whl?assinatura");
    assert!(matches!(s.install(), Err(SetupError::Step(Failure::Host(_, to))) if to == "https://outro.exemplo/torch.whl"));
    answer(302, "http://files.pythonhosted.org/x");
    let got = s.install();
    assert!(matches!(got, Err(SetupError::Step(Failure::Host(..)))), "{got:?}");
    answer(404, "");
    assert!(matches!(s.install(), Err(SetupError::Step(Failure::Http(_, 404)))));
}

#[test]
fn a_wheel_that_attacks_is_refused() {
    let with = |extra: &[(&str, &str)]| wheel(&[&[("a/__init__.py", "x")], extra].concat());
    let two = |a: Vec<u8>, b: Vec<u8>| scene_with(vec![("a", a), ("b", b)], python(&[]));
    let other = || wheel(&[("b/__init__.py", "x")]);
    let huge = "0".repeat(6 << 20);
    let list = "p-1.dist-info/RECORD";
    let cases: Vec<(Vec<u8>, &str)> = vec![
        (with(&[("../fora.py", "x")]), "recusado"),
        (with(&[("/tmp/fora-do-treino.py", "x")]), "recusado"),
        (with(&[("a/../../fora.py", "x")]), "recusado"),
        (with(&[("a\\fora.py", "x")]), "recusado"),
        (with(&[("a-1.data/lugar/x", "x")]), "não é lugar"),
        (with(&[("a-1.data/purelib/../../x", "x")]), "recusado"),
        (with(&[("inicio.pth", "import os")]), "executaria"),
        (with(&[("a-1.data/purelib/inicio.pth", "import os")]), "executaria"),
        (with(&[("A/__init__.py", "x")]), "maiúsculas"),
        (with(&[("b/__init__.py", "x")]), "outro pacote"),
        (wheel(&[("a/zeros", &huge)]), "mais bytes"),
        (wheel(&[("a/x.py", "x"), (list, "")]), "não está no RECORD"),
        (wheel(&[("a/x.py", "x"), (list, "a/x.py,sha256=AAAA,1\n")]), "não é o que o RECORD diz"),
        (wheel(&[(list, "a/sumiu.py,sha256=AAAA,1\n")]), "que não veio"),
    ];
    for (attack, why) in cases {
        let s = two(attack, other());
        let e = s.install().unwrap_err().to_string();
        assert!(e.contains(why), "{why}: {e}");
        assert!(!s.setup.root.join("novo").exists() && s.setup.status(false) == Status::Absent);
        assert!(!s.setup.root.join("fora.py").exists() && !Path::new("/tmp/fora-do-treino.py").exists());
    }
    let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    zip.add_symlink("a/x", "/etc/passwd", zip::write::SimpleFileOptions::default()).unwrap();
    let s = two(zip.finish().unwrap().into_inner(), other());
    assert!(s.install().unwrap_err().to_string().contains("recusado"));
    // the archive of Python
    for (name, kind, link) in [
        ("python/../fora", Regular, ""),
        ("fora", Regular, ""),
        ("python/x", Symlink, "/etc/passwd"),
        ("python/x", Symlink, "../../x"),
        ("python/x", Link, "/etc/passwd"),
        ("python/x", Fifo, ""),
    ] {
        let s = scene_with(vec![], python(&[(name, kind, link)]));
        assert!(matches!(s.install(), Err(SetupError::Step(Failure::Other(_)))), "{name} {kind:?}");
    }
}

#[test]
fn an_environment_that_does_not_train_never_takes_the_place_of_one_that_does() {
    let mut s = scene();
    s.install().unwrap();
    // another version of the program, whose environment fails the proof
    let bad = wheel(&[("datasets/__init__.py", "raise SystemExit('a GPU não respondeu')\n")]);
    let w = &mut s.setup.manifest.wheels[2];
    (w.sha256, w.size) = (s.server.put(&bad), bad.len() as u64);
    let old = s.setup.plan().accept("pessoa");
    s.setup.manifest_id = "m2".into();
    assert_eq!(s.setup.status(false), Status::Old);
    assert!(matches!(s.setup.install(&old, &AtomicBool::new(false), &mut |_| {}), Err(SetupError::OtherPlan)));
    let e = s.install().unwrap_err();
    assert!(matches!(&e, SetupError::Proof(why) if why.contains("a GPU não respondeu")), "{e}");
    assert!(!s.setup.root.join("novo").exists());
    s.setup.manifest_id = "m1".into();
    assert_eq!(s.setup.status(true), Status::Ready);
}

#[test]
fn cancelling_stops_the_download_and_keeps_what_came() {
    let s = scene();
    s.server.change(&s.torch(), |a| (a.cut, a.stuck) = (Some(200), true));
    let cancel = Arc::new(AtomicBool::new(false));
    let part = s.setup.root.join("baixados").join(format!("{}.part", s.torch()));
    let (c, p) = (cancel.clone(), part.clone());
    std::thread::spawn(move || {
        while p.metadata().map_or(0, |m| m.len()) < 200 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        c.store(true, Ordering::Relaxed);
    });
    let accepted = s.setup.plan().accept("pessoa");
    let started = std::time::Instant::now();
    assert_eq!((s.setup.fetched(), s.setup.busy()), (0, false));
    let mut busy = Vec::new();
    assert!(matches!(s.setup.install(&accepted, &cancel, &mut |_| busy.push(s.setup.busy())), Err(SetupError::Canceled)));
    assert!(started.elapsed().as_secs() < 20);
    assert_eq!(part.metadata().unwrap().len(), 200);
    assert!(!busy.is_empty() && busy.iter().all(|b| *b) && !s.setup.busy());
    assert!(s.setup.fetched() >= 200);
}

#[test]
fn what_the_machine_lacks_is_told_before_anything_is_fetched() {
    let mut s = scene();
    std::fs::remove_file(&s.setup.driver).unwrap();
    assert_eq!(s.setup.plan().blockers, [Blocker::NoDriver]);
    assert!(matches!(s.install(), Err(SetupError::Blocked(Blocker::NoDriver))));
    std::fs::remove_dir_all(&s.setup.pci).unwrap();
    assert_eq!(s.setup.plan().blockers, [Blocker::NoGpu]);
    std::fs::write(&s.setup.driver, "NVRM").unwrap();
    s.setup.manifest.wheels[0].installed = 1 << 50;
    assert!(matches!(s.setup.plan().blockers[..], [Blocker::Disk { needed, free }] if needed > 1 << 50 && free < needed));
    assert!(matches!(s.install(), Err(SetupError::Blocked(Blocker::Disk { .. }))));
    assert!(s.server.asked().is_empty());
}

/// The download on a disk of 1 MB, made in a user namespace where the system allows one: it really fills up.
#[test]
fn a_full_disk_is_told_as_such() {
    let e = std::fs::write("/dev/full", "x").unwrap_err();
    assert_eq!(Failure::from(e), Failure::Disk);

    let (server, url) = Server::start();
    let hash = server.put(&vec![7; 3 << 20]);
    let dir = tempfile::tempdir().unwrap();
    let small = dir.path().join("pequeno");
    std::fs::create_dir(&small).unwrap();
    let file = dir.path().join("ordem.json");
    let item = serde_json::json!({"name": "a", "url": "https://x/a", "sha256": hash, "size": 3 << 20});
    std::fs::write(&file, serde_json::json!({"dir": small, "files": [item], "hosts": [], "mirror": url}).to_string()).unwrap();
    let script = "mount -t tmpfs -o size=1m t \"$1\" || exit 9; exec \"$2\" baixar \"$3\"";
    let out = std::process::Command::new("unshare").args(["-rm", "sh", "-c", script, "sh"]).args([&small, Path::new(PROGRAM), &file]).output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    match said.lines().last() {
        None => eprintln!("este sistema não deixa montar um disco pequeno; só o erro foi conferido"),
        Some(last) => assert_eq!(last, r#"{"Failed":"Disk"}"#),
    }
}

/// The installation step opens only what it was given: a link in the source that leads elsewhere stays closed.
#[test]
fn the_installation_reads_only_its_own_folders() {
    let s = scene();
    s.fetched("segredo", "");
    let secret = s.setup.root.join("chave");
    std::fs::write(&secret, "chave").unwrap();
    let license = s.setup.source.join("LICENSE");
    std::fs::remove_file(&license).unwrap();
    std::os::unix::fs::symlink(&secret, &license).unwrap();
    let dest = s.setup.root.join("novo");
    std::fs::create_dir(&dest).unwrap();
    let order = serde_json::json!({"dir": s.setup.root.join("baixados"), "python": null, "wheels": [], "source": s.setup.source, "dest": dest});
    let file = s.setup.root.join("ordem.json");
    std::fs::write(&file, order.to_string()).unwrap();
    let out = std::process::Command::new(PROGRAM).arg("instalar").arg(&file).output().unwrap();
    let said = String::from_utf8(out.stdout).unwrap();
    assert!(said.contains("os error 13"), "{said}");
    assert!(!dest.join("LICENSE").exists());
}
