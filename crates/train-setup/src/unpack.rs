//! The installation, inside the helper: files copied out of archives whose SHA-256 is checked first. Nothing that comes
//! in them runs, not even the scripts a wheel brings for the command line, which are left out.
//!
//! The result has the shape `train_runner::env::Tool` already knows: liquid-finetune's source and, in `.venv`, the
//! standalone Python with the packages in its own `site-packages`.

use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use train_runner::installed::{Seen, PYTHON_DIR};

use crate::fetch::Failure;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Order {
    /// Where the download left the files, by SHA-256.
    pub dir: PathBuf,
    /// None when the Python that is there is whole.
    pub python: Option<String>,
    pub wheels: Vec<Part>,
    /// liquid-finetune as the system ships it; None when the copy that is there is whole.
    pub source: Option<PathBuf>,
    pub dest: PathBuf,
}

/// A wheel to install, and how far it is trusted besides its hash.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part {
    pub name: String,
    pub sha256: String,
    /// Bytes it may take on the disk.
    pub limit: u64,
    /// Its `.pth` files, which Python runs at every start: any other one is refused.
    pub pth: Vec<String>,
}

/// What was installed ([`Made`]), in `dest` until who started this takes it.
pub const REPORT: &str = "instalado.json";

/// Every file installed, relative to `dest`, and what it came from.
pub type Made = BTreeMap<String, Seen>;

/// What the source is called in [`Seen::from`].
pub const SOURCE: &str = "liquid-finetune";
pub const PYTHON: &str = "python";

/// liquid-finetune's commands, as `uv` writes them: the trainer is started by path.
const COMMANDS: &[(&str, &str)] = &[
    ("liquid-finetune", "from liquid_finetune import main"),
    ("liquid-export-gguf", "from liquid_finetune.cli.export_gguf import main"),
];

pub fn run(order: &Order) -> Result<(), Failure> {
    let made = Mutex::new(Made::new());
    if let Some(sha256) = &order.python {
        python(&checked(&order.dir, PYTHON, sha256)?, &order.dest, &made)?;
    }
    if let Some(source) = &order.source {
        tool(source, &order.dest, &made)?;
    }
    let todo = Mutex::new(order.wheels.iter());
    let workers = std::thread::available_parallelism().map_or(2, |n| n.get().min(4));
    std::thread::scope(|s| {
        let one = || -> Result<(), Failure> {
            loop {
                let Some(part) = todo.lock().unwrap().next() else { return Ok(()) };
                let r = checked(&order.dir, &part.name, &part.sha256).and_then(|f| wheel(part, f, &order.dest, &made));
                if r.is_err() {
                    // nobody takes another
                    todo.lock().unwrap().by_ref().for_each(drop);
                    return r;
                }
            }
        };
        let threads: Vec<_> = (0..workers).map(|_| s.spawn(one)).collect();
        threads.into_iter().try_for_each(|t| t.join().unwrap_or_else(|_| Err(Failure::Other("a instalação parou".into()))))
    })?;
    let made = made.into_inner().unwrap();
    no_twins(&made)?;
    let text = serde_json::to_vec(&made).map_err(|e| Failure::Other(e.to_string()))?;
    std::fs::write(order.dest.join(REPORT), text)?;
    Ok(())
}

/// On a disk that does not tell A from a, one file would become the other; here it only means somebody tried.
fn no_twins(made: &Made) -> Result<(), Failure> {
    let mut seen = HashMap::with_capacity(made.len());
    for (name, from) in made {
        if let Some(twin) = seen.insert(name.to_ascii_lowercase(), name) {
            return Err(bad(&from.from, format!("{name} só difere de {twin} nas maiúsculas")));
        }
    }
    Ok(())
}

/// The archive, open: what is read from it afterwards is what was hashed.
fn checked(dir: &Path, name: &str, sha256: &str) -> Result<File, Failure> {
    let mut f = File::open(dir.join(sha256))?;
    let mut hash = Sha256::new();
    io::copy(&mut f, &mut hash)?;
    if hex(&hash.finalize()) != sha256 {
        return Err(Failure::Hash(name.into()));
    }
    f.rewind()?;
    Ok(f)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

fn bad(name: &str, why: impl std::fmt::Display) -> Failure {
    Failure::Other(format!("{name}: {why}"))
}

/// A path of an archive with nothing in it but names.
fn plain(p: &Path) -> bool {
    p.components().count() > 0 && p.components().all(|c| matches!(c, Component::Normal(_)))
}

/// Writes a new file and notes it down; returns its SHA-256. One that is there already is an error: no package replaces
/// another's file.
fn put(dest: &Path, rel: &Path, mut from: impl Read, executable: bool, origin: &str, made: &Mutex<Made>) -> Result<String, Failure> {
    let to = dest.join(rel);
    if let Some(p) = to.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mode = if executable { 0o755 } else { 0o644 };
    let mut out = OpenOptions::new().write(true).create_new(true).mode(mode).open(&to).map_err(|e| match e.kind() {
        io::ErrorKind::AlreadyExists => bad(origin, format!("{} já veio de outro pacote", rel.display())),
        _ => e.into(),
    })?;
    let mut hash = Sha256::new();
    let mut buf = vec![0; 1 << 16];
    loop {
        match from.read(&mut buf)? {
            0 => break,
            n => {
                out.write_all(&buf[..n])?;
                hash.update(&buf[..n]);
            }
        }
    }
    let m = out.metadata()?;
    let sha256 = hex(&hash.finalize());
    note(rel, Seen { size: m.len(), mtime: (m.mtime(), m.mtime_nsec()), sha256: sha256.clone(), link: None, from: origin.into() }, made)?;
    Ok(sha256)
}

fn note(rel: &Path, seen: Seen, made: &Mutex<Made>) -> Result<(), Failure> {
    let name = rel.to_str().ok_or_else(|| bad(&seen.from, "nome de arquivo fora do UTF-8"))?;
    made.lock().unwrap().insert(name.into(), seen);
    Ok(())
}

fn python(archive: &File, dest: &Path, made: &Mutex<Made>) -> Result<(), Failure> {
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(archive));
    for entry in tar.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        // everything is under `python/`, which here is `.venv/`
        let rel = path.strip_prefix("python").map_err(|_| bad(PYTHON, path.display()))?.to_path_buf();
        if rel.as_os_str().is_empty() {
            continue;
        }
        if !plain(&rel) {
            return Err(bad(PYTHON, path.display()));
        }
        let rel = Path::new(PYTHON_DIR).join(rel);
        let kind = entry.header().entry_type();
        if kind.is_dir() {
            std::fs::create_dir_all(dest.join(&rel))?;
        } else if kind.is_file() {
            let executable = entry.header().mode()? & 0o100 != 0;
            put(dest, &rel, &mut entry, executable, PYTHON, made)?;
        } else if kind.is_symlink() {
            let target = entry.link_name()?.ok_or_else(|| bad(PYTHON, "atalho sem destino"))?.into_owned();
            // `bin/python3 -> python3.12`: to a neighbour, never elsewhere
            if !plain(&target) {
                return Err(bad(PYTHON, format!("atalho {} para {}", rel.display(), target.display())));
            }
            let to = dest.join(&rel);
            if let Some(p) = to.parent() {
                std::fs::create_dir_all(p)?;
            }
            std::os::unix::fs::symlink(&target, &to)?;
            let link = Some(target.display().to_string());
            note(&rel, Seen { size: 0, mtime: (0, 0), sha256: String::new(), link, from: PYTHON.into() }, made)?;
        } else {
            return Err(bad(PYTHON, format!("{} não é arquivo, pasta nem atalho", path.display())));
        }
    }
    Ok(())
}

pub fn site() -> PathBuf {
    Path::new(PYTHON_DIR).join("lib/python3.12/site-packages")
}

fn wheel(part: &Part, archive: File, dest: &Path, made: &Mutex<Made>) -> Result<(), Failure> {
    let name = part.name.as_str();
    let mut zip = zip::ZipArchive::new(io::BufReader::new(archive)).map_err(|e| bad(name, e))?;
    let mut left = part.limit;
    let mut record = None;
    // what was installed, by its name in the wheel
    let mut hashes = BTreeMap::new();
    for i in 0..zip.len() {
        let mut f = zip.by_index(i).map_err(|e| bad(name, e))?;
        let inside = f.name().to_owned();
        let path = PathBuf::from(&inside);
        if !plain(&path) || f.is_symlink() || inside.contains(['\\', '\0']) {
            return Err(bad(name, format!("nome de arquivo recusado: {inside}")));
        }
        if f.is_dir() {
            continue;
        }
        let Some(rel) = installed_as(&path).map_err(|why| bad(name, why))? else { continue };
        if rel.components().count() == 1 && rel.extension().is_some_and(|e| e == "pth") && !part.pth.contains(&rel.display().to_string()) {
            return Err(bad(name, format!("traz {inside}, que o Python executaria ao iniciar")));
        }
        let executable = f.unix_mode().is_some_and(|m| m & 0o100 != 0);
        let mut counted = Counted { from: &mut f, left: &mut left };
        let place = site().join(&rel);
        if rel.ends_with("RECORD") && rel.parent().is_some_and(|p| p.extension().is_some_and(|e| e == "dist-info")) {
            let mut text = String::new();
            counted.read_to_string(&mut text).map_err(|e| over(name, e))?;
            put(dest, &place, text.as_bytes(), false, name, made)?;
            record = Some((inside, text));
            continue;
        }
        let sha256 = put(dest, &place, counted, executable, name, made).map_err(|e| match e {
            Failure::Other(why) if why == TOO_BIG => bad(name, TOO_BIG),
            e => e,
        })?;
        hashes.insert(inside, sha256);
    }
    let (own, text) = record.ok_or_else(|| bad(name, "não traz a lista dos próprios arquivos (RECORD)"))?;
    matches(&own, &text, hashes).map_err(|why| bad(name, why))
}

const TOO_BIG: &str = "abre em mais bytes do que o manifesto diz";

fn over(name: &str, e: io::Error) -> Failure {
    match Failure::from(e) {
        Failure::Other(why) => bad(name, why),
        f => f,
    }
}

/// Counts what really comes out of the archive, whatever it says about itself.
struct Counted<'a, R> {
    from: R,
    left: &'a mut u64,
}

impl<R: Read> Read for Counted<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.from.read(buf)?;
        *self.left = self.left.checked_sub(n as u64).ok_or_else(|| io::Error::other(TOO_BIG))?;
        Ok(n)
    }
}

/// The wheel's own list against what came out of it: each file in both, with the same SHA-256.
fn matches(own: &str, record: &str, mut got: BTreeMap<String, String>) -> Result<(), String> {
    for line in record.lines().filter(|l| !l.trim().is_empty()) {
        let (file, hash) = entry(line).ok_or_else(|| format!("linha do RECORD que não se lê: {line}"))?;
        // parts that are not installed have nothing to compare; the list cannot hold its own hash
        if file == own || !matches!(installed_as(Path::new(&file)), Ok(Some(_))) {
            continue;
        }
        match got.remove(&file) {
            None => return Err(format!("o RECORD lista {file}, que não veio")),
            Some(sha256) if hash.strip_prefix("sha256=") != Some(base64(&sha256).as_str()) => return Err(format!("{file} não é o que o RECORD diz")),
            Some(_) => {}
        }
    }
    // a signature of the list is made after it
    got.retain(|f, _| !f.ends_with(".dist-info/RECORD.jws") && !f.ends_with(".dist-info/RECORD.p7s"));
    got.keys().next().map_or(Ok(()), |f| Err(format!("{f} não está no RECORD")))
}

/// `name,hash,size`, the name between quotes when it has a comma.
fn entry(line: &str) -> Option<(String, String)> {
    let mut back = line.rsplitn(3, ',');
    let (_size, hash, name) = (back.next()?, back.next()?, back.next()?);
    let name = match name.strip_prefix('"').and_then(|n| n.strip_suffix('"')) {
        Some(n) => n.replace("\"\"", "\""),
        None => name.to_owned(),
    };
    Some((name, hash.to_owned()))
}

/// A hash in hexadecimal as RECORD writes it: URL-safe base64, without `=`.
fn base64(hex: &str) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let bytes: Vec<u8> = (0..hex.len() / 2).filter_map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()).collect();
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = c.iter().fold(0u32, |n, b| n << 8 | u32::from(*b)) << (8 * (3 - c.len()));
        (0..=c.len()).for_each(|i| out.push(DIGITS[(n >> (18 - 6 * i)) as usize & 63] as char));
    }
    out
}

/// Where a file of a wheel goes in `site-packages`. `x-1.0.data/` holds parts for other places: the two that are code to
/// import go along; commands, headers and manuals are not needed to train.
fn installed_as(path: &Path) -> Result<Option<PathBuf>, String> {
    let mut parts = path.components();
    let top = parts.next().map(|c| c.as_os_str().to_string_lossy().into_owned()).unwrap_or_default();
    if !top.ends_with(".data") {
        return Ok(Some(path.to_path_buf()));
    }
    match parts.next().and_then(|c| c.as_os_str().to_str()) {
        Some("purelib" | "platlib") => Ok(Some(parts.as_path().to_path_buf())),
        Some("scripts" | "headers" | "data") => Ok(None),
        _ => Err(format!("{} não é lugar que uma roda conheça", path.display())),
    }
}

fn tool(source: &Path, dest: &Path, made: &Mutex<Made>) -> Result<(), Failure> {
    let commit = train_runner::env::git_head(source).unwrap_or_default();
    if commit != train_runner::env::PINNED_COMMIT {
        return Err(bad(SOURCE, format!("commit {commit:?} em {}", source.display())));
    }
    put(dest, Path::new("COMMIT"), commit.as_bytes(), false, SOURCE, made)?;
    for f in ["pyproject.toml", "LICENSE"] {
        put(dest, Path::new(f), File::open(source.join(f))?, false, SOURCE, made)?;
    }
    let mut folders = vec![PathBuf::from("src")];
    while let Some(folder) = folders.pop() {
        for e in std::fs::read_dir(source.join(&folder))? {
            let e = e?;
            let rel = folder.join(e.file_name());
            let kind = e.file_type()?;
            if kind.is_dir() && e.file_name() != "__pycache__" {
                folders.push(rel);
            } else if kind.is_file() {
                put(dest, &rel, File::open(e.path())?, false, SOURCE, made)?;
            }
        }
    }
    // read from `site-packages`, so relative to it: the folder is renamed after the installation
    let up: PathBuf = site().components().map(|_| "..").collect();
    put(dest, &site().join("liquid_finetune.pth"), format!("{}\n", up.join("src").display()).as_bytes(), false, SOURCE, made)?;
    for (name, import) in COMMANDS {
        let text = format!("import sys\n{import}\nif __name__ == \"__main__\":\n    sys.exit(main())\n");
        put(dest, &Path::new(PYTHON_DIR).join("bin").join(name), text.as_bytes(), false, SOURCE, made)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wheel_puts_code_in_one_place_and_commands_nowhere() {
        let at = |p: &str| installed_as(Path::new(p));
        assert_eq!(at("torch/lib/libtorch.so").unwrap().unwrap(), Path::new("torch/lib/libtorch.so"));
        assert_eq!(at("x-1.0.data/purelib/nvidia/lib/a.so").unwrap().unwrap(), Path::new("nvidia/lib/a.so"));
        assert_eq!(at("x-1.0.data/scripts/x").unwrap(), None);
        assert!(at("x-1.0.data/outro/x").is_err());
        for (p, ok) in [("a/b", true), ("../a", false), ("/a", false), ("a/../../b", false), ("", false)] {
            assert_eq!(plain(Path::new(p)), ok, "{p}");
        }
        // SHA-256 of nothing, as `pip` writes it
        assert_eq!(base64("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"), "47DEQpj8HBSa-_TImW-5JCeuQeRkm5NMpJWZG3hSuFU");
        assert_eq!(entry("\"a,b.py\",sha256=x,3"), Some(("a,b.py".into(), "sha256=x".into())));
    }
}
