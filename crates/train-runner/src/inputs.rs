//! The run's own copy of its data. What trains is what was approved and nothing else: each file is copied into the
//! run's folder and the copy's SHA-256 is compared with the consent, and the images a vision dataset names are checked
//! one by one and copied too. The isolated process is only given the copies, never a path written in a dataset.
//! The copies are deleted when the run ends ([`crate::run::Run::wait`]).

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};

use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};

use crate::consent::hex;
use crate::output::Output;

/// The folder of the copies, inside the run's.
pub const DATA_DIR: &str = "dados";

/// Larger than any sensible training image; a dataset cannot fill the disk with one file.
const MAX_IMAGE: u64 = 64 << 20;

/// The images of a dataset the person consented to: where each one is, and its SHA-256.
pub type Images = BTreeMap<PathBuf, String>;

#[derive(Debug, thiserror::Error)]
pub enum InputError {
    #[error("{0} mudou depois do consentimento")]
    Changed(PathBuf),
    #[error("linha {line} de {file}: a imagem {image:?} não é aceita: {why}")]
    Image { file: PathBuf, line: usize, image: String, why: String },
    #[error("linha {line} de {file}: a imagem {image:?} não é a que a pessoa aprovou")]
    ImageChanged { file: PathBuf, line: usize, image: String },
    #[error("linha {line} de {file}: o campo {key:?} não é conhecido num conjunto com imagens")]
    Key { file: PathBuf, line: usize, key: String },
    #[error("linha {line} de {file}: {value:?} está onde um conjunto com imagens não o espera")]
    Form { file: PathBuf, line: usize, value: String },
    #[error("linha {1} de {0}: JSON inválido")]
    Json(PathBuf, usize),
    #[error("E/S em {0}: {1}")]
    Io(PathBuf, String),
}

fn io(p: &Path, e: impl std::fmt::Display) -> InputError {
    InputError::Io(p.to_path_buf(), e.to_string())
}

fn create(dir: &Output, name: &Path) -> Result<std::fs::File, InputError> {
    dir.create(name, 0o400).map_err(|e| io(&dir.path().join(name), e))
}

/// For the consent: the SHA-256 of a vision dataset and of every image it names, found by the parser and accepted by the
/// rules that copy them later.
pub fn consented_images(dataset: &Path) -> Result<(String, Images), InputError> {
    let text = std::fs::read_to_string(dataset).map_err(|e| io(dataset, e))?;
    let mut images = Images::new();
    each_image(&text, dataset, &mut |found| {
        images.insert(found.path, hex(&Sha256::digest(&found.bytes)));
        Ok(String::new())
    })?;
    Ok((hex(&Sha256::digest(text.as_bytes())), images))
}

/// Copies `from` into the new folder `here` and checks the copied bytes against `sha256`. With `images` (a vision
/// dataset), the images its rows name are copied next to it, each checked against the consent, and the rows of the copy
/// name the copies. Returns the copy of the dataset.
pub fn private_dataset(from: &Path, sha256: &str, here: &Output, images: Option<&Images>) -> Result<PathBuf, InputError> {
    let to = here.path();
    let name = Path::new(from.file_name().ok_or_else(|| io(from, "sem nome de arquivo"))?);
    let dest = to.join(name);
    let mut src = std::fs::File::open(from).map_err(|e| io(from, e))?;
    let mut out = create(here, name)?;
    let mut hash = Sha256::new();
    if let Some(images) = images {
        let mut text = String::new();
        src.read_to_string(&mut text).map_err(|e| io(from, e))?;
        hash.update(text.as_bytes());
        if hex(&hash.finalize()) != sha256 {
            return Err(InputError::Changed(from.to_path_buf()));
        }
        let folder = to.join("imagens");
        let copies = here.sub(Path::new("imagens")).map_err(|e| io(&folder, e))?;
        let mut n = 0;
        let rows = each_image(&text, from, &mut |found| {
            if images.get(&found.path) != Some(&hex(&Sha256::digest(&found.bytes))) {
                return Err(InputError::ImageChanged { file: from.to_path_buf(), line: found.line, image: shown(found.name) });
            }
            let name = format!("{n}.{}", found.ext);
            let copy = folder.join(&name);
            n += 1;
            create(&copies, Path::new(&name))?.write_all(&found.bytes).map_err(|e| io(&copy, e))?;
            Ok(copy.display().to_string())
        })?;
        out.write_all(rows.as_bytes()).map_err(|e| io(&dest, e))?;
    } else {
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = src.read(&mut buf).map_err(|e| io(from, e))?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
            out.write_all(&buf[..n]).map_err(|e| io(&dest, e))?;
        }
        if hex(&hash.finalize()) != sha256 {
            return Err(InputError::Changed(from.to_path_buf()));
        }
    }
    Ok(dest)
}

fn shown(name: &str) -> String {
    name.chars().take(200).collect()
}

/// An image a row names, accepted by the rules of [`read_image`].
struct Found<'a> {
    line: usize,
    name: &'a str,
    /// Where it is: the dataset's real folder and the way down from it.
    path: PathBuf,
    bytes: Vec<u8>,
    ext: String,
}

/// Calls `with` once for each different image the rows name, and returns the rows with each image named by what it
/// returned. Everything else keeps its exact bytes.
fn each_image(text: &str, dataset: &Path, with: &mut dyn FnMut(Found) -> Result<String, InputError>) -> Result<String, InputError> {
    let given = dataset.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let folder = given.canonicalize().map_err(|e| io(given, e))?;
    let mut names: BTreeMap<PathBuf, String> = BTreeMap::new();
    let mut out = String::with_capacity(text.len());
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let mut replace = |image: &str| -> Result<String, InputError> {
            // an image inside the row itself names no file
            if image.starts_with("data:") {
                return Ok(image.to_string());
            }
            let bad = |why: String| InputError::Image { file: dataset.to_path_buf(), line: i + 1, image: shown(image), why };
            let (rel, ext) = image_place(given, &folder, image).map_err(bad)?;
            // the same file written in several ways is one image (and one copy)
            let path = folder.join(&rel);
            if let Some(n) = names.get(&path) {
                return Ok(n.clone());
            }
            let bytes = read_image(&folder, &rel, &ext).map_err(bad)?;
            let name = with(Found { line: i + 1, name: image, path: path.clone(), bytes, ext })?;
            names.insert(path, name.clone());
            Ok(name)
        };
        let raw: &RawValue = serde_json::from_str(line).map_err(|_| InputError::Json(dataset.to_path_buf(), i + 1))?;
        rewrite(raw, Place::Row, &mut replace, &mut out).map_err(|e| match e {
            Refusal::Input(e) => e,
            Refusal::Json => InputError::Json(dataset.to_path_buf(), i + 1),
            Refusal::Key(key) => InputError::Key { file: dataset.to_path_buf(), line: i + 1, key },
            Refusal::Form(value) => InputError::Form { file: dataset.to_path_buf(), line: i + 1, value },
        })?;
        out.push('\n');
    }
    Ok(out)
}

enum Refusal {
    Json,
    Key(String),
    Form(String),
    Input(InputError),
}

/// A JSON object as written: order, repeated keys and the exact text of each value.
struct Pairs<'a>(Vec<(String, &'a RawValue)>);

impl<'de: 'a, 'a> Deserialize<'de> for Pairs<'a> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V<'a>(std::marker::PhantomData<&'a ()>);
        impl<'de: 'a, 'a> Visitor<'de> for V<'a> {
            type Value = Pairs<'a>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("um objeto")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Pairs<'a>, A::Error> {
                let mut v = Vec::new();
                while let Some(e) = m.next_entry::<String, &'de RawValue>()? {
                    v.push((e.0, e.1 as &'a RawValue));
                }
                Ok(Pairs(v))
            }
        }
        d.deserialize_map(V(std::marker::PhantomData))
    }
}

/// Where a value is in a row of a vision dataset. liquid-finetune and the image processor open more than `image` when
/// they find it (a `url`, a `video`, a `path`, messages written as a string of JSON): a row has only what is listed here,
/// in the form listed here, and anything else refuses the dataset.
#[derive(Clone, Copy)]
enum Place {
    Row,
    Messages,
    Message,
    Content,
    Item,
    ItemType,
    Text,
    Image,
    Images,
}

/// The value that goes under `key` in an object at `place`.
fn under(place: Place, key: &str) -> Option<Place> {
    Some(match (place, key) {
        (Place::Row, "messages" | "prompt" | "chosen" | "rejected") => Place::Messages,
        (Place::Row | Place::Item, "image") => Place::Image,
        (Place::Row, "images") => Place::Images,
        // what a reward compares the answer with
        (Place::Row, "solution") | (Place::Message, "role") | (Place::Item, "text") => Place::Text,
        (Place::Message, "content") => Place::Content,
        (Place::Item, "type") => Place::ItemType,
        _ => return None,
    })
}

/// Writes `raw` to `out` with the images replaced.
fn rewrite(raw: &RawValue, place: Place, replace: &mut dyn FnMut(&str) -> Result<String, InputError>, out: &mut String) -> Result<(), Refusal> {
    let json = |_| Refusal::Json;
    let text = raw.get();
    match (text.as_bytes().first(), place) {
        (Some(b'{'), Place::Row | Place::Message | Place::Item) => {
            out.push('{');
            for (i, (k, v)) in serde_json::from_str::<Pairs>(text).map_err(json)?.0.into_iter().enumerate() {
                let inside = under(place, &k).ok_or_else(|| Refusal::Key(shown(&k)))?;
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(&k).map_err(json)?);
                out.push_str(": ");
                rewrite(v, inside, replace, out)?;
            }
            out.push('}');
        }
        (Some(b'['), Place::Messages | Place::Content | Place::Images) => {
            let inside = match place {
                Place::Messages => Place::Message,
                Place::Content => Place::Item,
                _ => Place::Image,
            };
            out.push('[');
            for (i, v) in serde_json::from_str::<Vec<&RawValue>>(text).map_err(json)?.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                rewrite(v, inside, replace, out)?;
            }
            out.push(']');
        }
        (Some(b'"'), Place::Image | Place::Images) => {
            let s: String = serde_json::from_str(text).map_err(json)?;
            out.push_str(&serde_json::to_string(&replace(&s).map_err(Refusal::Input)?).map_err(json)?);
        }
        (Some(b'"'), Place::Text | Place::Content) => out.push_str(text),
        (Some(b'"'), Place::ItemType) if [r#""text""#, r#""image""#].contains(&text) => out.push_str(text),
        // a column an item does not use, as tables write it
        (Some(b'n'), Place::Image | Place::Images | Place::Text) => out.push_str(text),
        _ => return Err(Refusal::Form(shown(text))),
    }
    Ok(())
}

/// Where an image named by a dataset is, from the dataset's folder, and its extension: inside that folder, with an
/// image's name, and nothing hidden on the way.
fn image_place(given: &Path, folder: &Path, image: &str) -> Result<(PathBuf, String), String> {
    let path = Path::new(image);
    let rel = if path.is_absolute() {
        let abs = std::path::absolute(given).map_err(|e| e.to_string())?;
        path.strip_prefix(&abs).or_else(|_| path.strip_prefix(folder)).map_err(|_| "fica fora da pasta do conjunto")?
    } else {
        path
    };
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if !["png", "jpg", "jpeg", "webp", "bmp", "gif"].contains(&ext.as_str()) {
        return Err("a extensão não é de imagem".into());
    }
    let mut parts = PathBuf::new();
    for c in rel.components() {
        match c {
            Component::Normal(n) if n.as_bytes().starts_with(b".") => return Err("passa por um nome oculto".into()),
            Component::Normal(n) => parts.push(n),
            Component::CurDir => {}
            _ => return Err("fica fora da pasta do conjunto".into()),
        }
    }
    Ok((parts, ext))
}

/// The bytes of the image at `rel` ([`image_place`]): a regular file with the first bytes of an image of that type,
/// reached without following any link.
fn read_image(folder: &Path, rel: &Path, ext: &str) -> Result<Vec<u8>, String> {
    let parts: Vec<&std::ffi::OsStr> = rel.iter().collect();
    // one step at a time, each from the folder already open: nothing can be swapped for a link on the way
    let mut at = std::fs::File::open(folder).map_err(|e| e.to_string())?;
    let last = parts.len().checked_sub(1).ok_or("não é um arquivo")?;
    for (i, name) in parts.iter().enumerate() {
        let c = std::ffi::CString::new(name.as_bytes()).map_err(|_| "nome inválido")?;
        let kind = if i == last { libc::O_NONBLOCK } else { libc::O_DIRECTORY };
        // SAFETY: openat on a folder open here and a valid C string; the new descriptor is owned at once
        at = unsafe {
            let fd = libc::openat(at.as_raw_fd(), c.as_ptr(), libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | kind);
            if fd < 0 {
                let e = std::io::Error::last_os_error();
                return Err(match e.raw_os_error() {
                    Some(libc::ELOOP) | Some(libc::ENOTDIR) => "passa por um atalho".into(),
                    _ => e.to_string(),
                });
            }
            std::fs::File::from_raw_fd(fd)
        };
    }
    let meta = at.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("não é um arquivo comum".into());
    }
    let mut bytes = Vec::new();
    at.take(MAX_IMAGE + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_IMAGE {
        return Err("é grande demais".into());
    }
    let magic = match ext {
        "png" => bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "jpg" | "jpeg" => bytes.starts_with(b"\xff\xd8\xff"),
        "webp" => bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP"),
        "bmp" => bytes.starts_with(b"BM"),
        _ => bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a"),
    };
    if !magic {
        return Err("o conteúdo não é o de uma imagem desse tipo".into());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Set {
        _dir: tempfile::TempDir,
        root: PathBuf,
        data: PathBuf,
    }

    fn set() -> Set {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let data = root.join("dados");
        std::fs::create_dir_all(data.join("fotos")).unwrap();
        std::fs::write(data.join("fotos/a.bmp"), "BMa").unwrap();
        Set { _dir: dir, root, data }
    }

    fn new(p: PathBuf) -> Output {
        Output::open(p.parent().unwrap()).unwrap().new_dir(Path::new(p.file_name().unwrap())).unwrap()
    }

    fn make(s: &Set, rows: &str, name: &str) -> Result<String, InputError> {
        let f = s.data.join("train.jsonl");
        std::fs::write(&f, rows).unwrap();
        let sha = hex(&Sha256::digest(rows.as_bytes()));
        // what the consent would refuse, the copy refuses too
        let images = consented_images(&f).map(|(_, i)| i).unwrap_or_else(|_| all_of(s));
        private_dataset(&f, &sha, &new(s.root.join(name)), Some(&images)).map(|p| std::fs::read_to_string(p).unwrap())
    }

    /// A consent to whatever is there: the copy's own rules are what is tested.
    fn all_of(s: &Set) -> Images {
        [("fotos/a.bmp", "BMa")].map(|(p, b)| (s.data.join(p), hex(&Sha256::digest(b.as_bytes())))).into()
    }

    fn row(image: &str) -> String {
        format!(r#"{{"solution": "1.50", "messages": [{{"role": "user", "content": [{{"type": "image", "image": {image:?}}}, {{"text": "a.bmp", "type": "text", "image": null}}]}}]}}"#)
    }

    #[test]
    fn the_rows_point_at_private_copies_and_nothing_else_changes() {
        let s = set();
        let abs = s.data.join("fotos/a.bmp").display().to_string();
        let out = make(&s, &format!("{}\n{}\n", row("fotos/a.bmp"), row(&abs)), "run").unwrap();
        let copy = s.root.join("run/imagens/0.bmp").display().to_string();
        // the same file, named in two ways: one copy
        assert_eq!(out, format!("{}\n{}\n", row(&copy), row(&copy)));
        assert_eq!(std::fs::read(&copy).unwrap(), b"BMa");
        assert!(!Path::new(&copy).is_symlink());
        let list = make(&s, r#"{"images": ["fotos/a.bmp", "data:image/png;base64,xx"]}"#, "run2").unwrap();
        assert_eq!(list, format!("{{\"images\": [{:?}, \"data:image/png;base64,xx\"]}}\n", s.root.join("run2/imagens/0.bmp")));
    }

    /// A dataset written by somebody else, asking for what it should not.
    #[test]
    fn a_hostile_dataset_gets_no_file() {
        let s = set();
        let link = |to: &Path, at: &str| std::os::unix::fs::symlink(to, s.data.join(at)).unwrap();
        std::fs::create_dir(s.root.join(".ssh")).unwrap();
        std::fs::write(s.root.join(".ssh/id.png"), "\u{89}").unwrap();
        std::fs::write(s.root.join("fora.bmp"), "BM").unwrap();
        std::fs::create_dir(s.data.join(".oculta")).unwrap();
        std::fs::write(s.data.join(".oculta/a.bmp"), "BM").unwrap();
        std::fs::write(s.data.join(".a.bmp"), "BM").unwrap();
        std::fs::write(s.data.join("chave"), "BM").unwrap();
        std::fs::write(s.data.join("chave.png"), "-----BEGIN KEY-----").unwrap();
        std::fs::write(s.data.join("trocada.png"), "BM").unwrap();
        std::fs::create_dir(s.data.join("pasta.bmp")).unwrap();
        link(&s.data.join("fotos/a.bmp"), "atalho.bmp");
        link(&s.root.join(".ssh"), "chaves");
        link(&s.data.join("fotos"), "outras");
        let fifo = std::ffi::CString::new(s.data.join("cano.bmp").as_os_str().as_bytes()).unwrap();
        // SAFETY: mkfifo on a valid C string
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        let outside = s.root.join("fora.bmp").display().to_string();
        let up = format!("{}/../fora.bmp", s.data.display());
        for (i, (image, why)) in [
            ("../fora.bmp", "fora da pasta"),
            (&outside, "fora da pasta"),
            (&up, "fora da pasta"),
            ("/etc/passwd", "fora da pasta"),
            ("fotos/../../fora.bmp", "fora da pasta"),
            (".a.bmp", "oculto"),
            (".oculta/a.bmp", "oculto"),
            ("chave", "extensão"),
            ("", "extensão"),
            ("https://exemplo.invalid/a.png", "No such file"),
            ("chave.png", "conteúdo"),
            ("trocada.png", "conteúdo"),
            ("pasta.bmp", "arquivo comum"),
            ("cano.bmp", "arquivo comum"),
            ("atalho.bmp", "atalho"),
            ("chaves/id.png", "atalho"),
            ("outras/a.bmp", "atalho"),
        ]
        .into_iter()
        .enumerate()
        {
            let run = format!("run{i}");
            match make(&s, &format!("{}\n{}", row("fotos/a.bmp"), row(image)), &run) {
                Err(InputError::Image { line: 2, why: got, .. }) => assert!(got.contains(why), "{image}: {got}"),
                other => panic!("{image}: {other:?}"),
            }
            assert_eq!(std::fs::read_dir(s.root.join(&run).join("imagens")).unwrap().count(), 1, "{image}");
        }
    }

    #[test]
    fn data_changed_after_the_consent_is_refused() {
        let s = set();
        let f = s.data.join("x.jsonl");
        std::fs::write(&f, "{}\n").unwrap();
        let sha = hex(&Sha256::digest(b"{}\n"));
        let ok = private_dataset(&f, &sha, &new(s.root.join("a")), None).unwrap();
        assert_eq!(std::fs::read(ok).unwrap(), b"{}\n");
        std::fs::write(&f, "{\"a\": 1}\n").unwrap();
        for (i, vision) in [Some(&Images::new()), None].into_iter().enumerate() {
            assert!(matches!(private_dataset(&f, &sha, &new(s.root.join(format!("b{i}"))), vision), Err(InputError::Changed(_))));
        }
    }

    /// An image is part of what was approved: another picture in its place, with the dataset untouched, is refused.
    #[test]
    fn an_image_changed_after_the_consent_is_refused() {
        let s = set();
        let f = s.data.join("train.jsonl");
        std::fs::write(&f, format!("{}\n", row("./fotos/a.bmp"))).unwrap();
        let (sha, images) = consented_images(&f).unwrap();
        assert_eq!(images, all_of(&s));
        private_dataset(&f, &sha, &new(s.root.join("a")), Some(&images)).unwrap();
        std::fs::write(s.data.join("fotos/a.bmp"), "BMb").unwrap();
        let e = private_dataset(&f, &sha, &new(s.root.join("b")), Some(&images)).unwrap_err();
        assert!(matches!(e, InputError::ImageChanged { line: 1, .. }), "{e}");
        assert_eq!(std::fs::read_dir(s.root.join("b/imagens")).unwrap().count(), 0);
        // and one the consent never saw
        std::fs::write(s.data.join("fotos/a.bmp"), "BMa").unwrap();
        assert!(matches!(private_dataset(&f, &sha, &new(s.root.join("c")), Some(&Images::new())), Err(InputError::ImageChanged { .. })));
    }

    #[test]
    fn a_key_or_a_form_nobody_listed_is_refused() {
        let s = set();
        let item = |item: &str| format!(r#"{{"messages": [{{"role": "user", "content": [{item}]}}]}}"#);
        // (a name for each: nothing made is replaced)
        let count = std::cell::Cell::new(0);
        let next = || {
            count.set(count.get() + 1);
            format!("k{}", count.get())
        };
        let key = |rows: &str| match make(&s, rows, &next()) {
            Err(InputError::Key { line: 2, key, .. }) => key,
            other => panic!("{rows}: {other:?}"),
        };
        let good = row("fotos/a.bmp");
        for (bad, name) in [
            (item(r#"{"type": "image", "url": "https://exemplo/a.png"}"#), "url"),
            (item(r#"{"type": "text", "text": "x", "video": "/etc/passwd"}"#), "video"),
            (item(r#"{"type": "image", "path": "/etc/passwd"}"#), "path"),
            (item(r#"{"type": "image", "image_url": {"url": "https://exemplo/a.png"}}"#), "image_url"),
            (item(r#"{"type": "image", "Image": "/etc/passwd"}"#), "Image"),
            (r#"{"messages": [], "videos": ["/etc/passwd"]}"#.into(), "videos"),
            (r#"{"conversations": []}"#.into(), "conversations"),
            (r#"{"messages": [{"role": "user", "content": "x", "audio": "/etc/passwd"}]}"#.into(), "audio"),
        ] {
            assert_eq!(key(&format!("{good}\n{bad}\n")), name);
        }
        for bad in [
            item(r#"{"type": "video", "text": "x"}"#),
            item(r#"{"type": "image", "image": {"path": "/etc/passwd"}}"#),
            item(r#"{"type": "text", "text": {"image": "/etc/passwd"}}"#),
            // a string of JSON is opened later, by others
            r#"{"messages": "[{\"role\": \"user\", \"content\": [{\"type\": \"image\", \"image\": \"/etc/passwd\"}]}]"}"#.into(),
            r#"{"prompt": "x"}"#.into(),
            r#"[]"#.into(),
        ] {
            assert!(matches!(make(&s, &format!("{good}\n{bad}\n"), &next()), Err(InputError::Form { line: 2, .. })), "{bad}");
            assert!(matches!(consented_images(&s.data.join("train.jsonl")), Err(InputError::Form { line: 2, .. })), "{bad}");
        }
    }

    #[test]
    fn a_row_nested_without_end_is_refused() {
        let s = set();
        for (open, close) in [("[", "]"), ("{\"messages\":", "}")] {
            for n in [3, 200, 200_000] {
                let rows = format!("{{}}\n{}1{}", open.repeat(n), close.repeat(n));
                assert!(make(&s, &rows, &format!("r{n}{}", open.len())).is_err());
                assert!(consented_images(&s.data.join("train.jsonl")).is_err());
            }
        }
    }
}
