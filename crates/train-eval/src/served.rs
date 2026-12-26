//! Which model a local llama.cpp server is really running, bound to the process at the other end of its socket.
//!
//! What a server says about itself (`/v1/models`) proves nothing: any program can answer with the factory file's
//! name. The answer here comes from the kernel and from the bytes:
//!
//! 1. The peer of the Unix socket, by `SO_PEERCRED`: its PID and UID (another user's process is refused). A TCP
//!    endpoint has no such peer and is never identified.
//! 2. `/proc/PID` opened right away, and then, **on that same connection**, `GET /lora-adapters`, which must answer
//!    an empty list: an adapter loaded on top changes the model whatever the base file is, and a failure is not an
//!    answer. The reply also proves the peer was still alive after `/proc/PID` was opened, so a reused PID cannot
//!    answer for it.
//! 3. The one GGUF file that process maps, read from `maps` through that `/proc/PID` handle. None (the model read
//!    without `mmap`), more than one, or a deleted one: not identified.
//! 4. That path opened **once**: its device and inode must be the mapped ones (a file swapped on disk after loading
//!    is another inode), and the SHA-256 of the bytes read from that same handle must match a factory pin under the
//!    same file name.
//!
//! What remains: a process of the same user that rewrites the file in place changes both what the server runs and
//! what is hashed here; that needs write access to the person's models folder, which already gives everything.
//!
//! [`served_file`] does steps 1 to 4 for any GGUF (the bytes are hashed, whatever they are); [`identify`] adds the
//! factory pin. [`ServedModel`] is what the gate and the evaluation work with: a model behind a socket, the process
//! that answers for it, and what may be assumed about it. **Factory only by the bytes**: a registry entry or a
//! caller that says "factory" without the pinned bytes behind the socket gets [`ModelProvenance::Unknown`].

use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;

use crate::frontier::{FrontierError, ModelProvenance};
use crate::local::Endpoint;

/// A file mapping of a process: device (major, minor), inode and path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub major: u32,
    pub minor: u32,
    pub inode: u64,
    pub path: PathBuf,
}

impl Mapping {
    /// Whether a file with this `st_dev` and inode is the mapped one (same device **and** same inode).
    pub fn is_file(&self, dev: u64, ino: u64) -> bool {
        dev_major_minor(dev) == (self.major, self.minor) && ino == self.inode
    }
}

/// The model a server was identified as running.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identified {
    pub pid: i32,
    pub path: PathBuf,
    pub sha256: String,
}

/// (major, minor) of a `st_dev` (the glibc encoding, the one `/proc/PID/maps` prints in hex).
pub fn dev_major_minor(dev: u64) -> (u32, u32) {
    let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
    let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
    (major as u32, minor as u32)
}

/// Device, inode and path of one line of `/proc/PID/maps` (`address perms offset dev inode path`); `None` for a
/// mapping without a path.
fn map_line(line: &str) -> Option<(&str, &str, &str)> {
    let mut rest = line;
    let mut f = Vec::with_capacity(5);
    for _ in 0..5 {
        rest = rest.trim_start();
        let end = rest.find(' ')?;
        f.push(&rest[..end]);
        rest = &rest[end..];
    }
    let path = rest.trim_start();
    if path.is_empty() {
        return None;
    }
    Some((f[3], f[4], path))
}

/// The one GGUF file a process maps, from the text of its `maps`. Refused: none, two different files, a deleted one.
pub fn gguf_mapping(maps: &str) -> Result<Mapping, String> {
    let mut found: Vec<Mapping> = Vec::new();
    for line in maps.lines() {
        let Some((dev, inode, path)) = map_line(line) else { continue };
        if path.ends_with(".gguf (deleted)") {
            return Err(format!("o servidor roda um arquivo apagado do disco: {path}"));
        }
        if !path.ends_with(".gguf") {
            continue;
        }
        let (Some((ma, mi)), Ok(inode)) = (dev.split_once(':'), inode.parse::<u64>()) else {
            return Err(format!("linha de maps ilegível: {line}"));
        };
        let (Ok(major), Ok(minor)) = (u32::from_str_radix(ma, 16), u32::from_str_radix(mi, 16)) else {
            return Err(format!("dispositivo ilegível em maps: {dev}"));
        };
        let m = Mapping { major, minor, inode, path: PathBuf::from(path) };
        if !found.contains(&m) {
            found.push(m);
        }
    }
    match found.len() {
        0 => Err("o servidor não mapeia nenhum GGUF (modelo lido sem mmap?): não dá para conferir".into()),
        1 => Ok(found.remove(0)),
        n => Err(format!("o servidor mapeia {n} arquivos GGUF: não dá para dizer qual é o modelo")),
    }
}

/// `GET /lora-adapters` answered 200 with an empty list. Anything else (an adapter, an error, a reply that cannot be
/// read) is a refusal.
pub fn no_adapters(response: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(response).map_err(|_| "a resposta de /lora-adapters não é texto".to_string())?;
    let (head, body) = text.split_once("\r\n\r\n").ok_or("resposta HTTP de /lora-adapters incompleta")?;
    let status = head.lines().next().unwrap_or_default();
    if status.split_whitespace().nth(1) != Some("200") {
        return Err(format!("/lora-adapters respondeu {status:?}"));
    }
    if head.lines().any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:")) {
        return Err("resposta de /lora-adapters em partes: não conferida".into());
    }
    let v: Value = serde_json::from_str(body.trim()).map_err(|_| "o corpo de /lora-adapters não é JSON".to_string())?;
    match v.as_array() {
        Some(a) if a.is_empty() => Ok(()),
        Some(a) => Err(format!("{} adaptador(es) LoRA carregado(s) sobre o modelo", a.len())),
        None => Err("o corpo de /lora-adapters não é uma lista".into()),
    }
}

/// Reads one HTTP response: the head, then `Content-Length` bytes of body (the server may keep the connection open).
fn read_response(s: &mut UnixStream) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        if let Some(end) = find(&buf, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..end]).to_ascii_lowercase();
            let len = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse::<usize>()))
                .ok_or("resposta sem Content-Length")?
                .map_err(|_| "Content-Length ilegível")?;
            if len > 1 << 20 {
                return Err("resposta grande demais".into());
            }
            while buf.len() < end + 4 + len {
                let n = s.read(&mut chunk).map_err(|e| e.to_string())?;
                if n == 0 {
                    return Err("o servidor fechou a conexão no meio da resposta".into());
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            buf.truncate(end + 4 + len);
            return Ok(buf);
        }
        let n = s.read(&mut chunk).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("o servidor fechou a conexão sem responder".into());
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > 1 << 20 {
            return Err("resposta grande demais".into());
        }
    }
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

/// PID and UID of the process at the other end of a Unix socket.
pub(crate) fn peer(s: &UnixStream) -> Result<(i32, u32), String> {
    let mut c = libc::ucred { pid: 0, uid: 0, gid: 0 };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: getsockopt writes at most `len` bytes into `c`, a ucred owned here; the fd is a live socket borrowed
    // from `s` for the duration of the call.
    let r = unsafe {
        libc::getsockopt(s.as_raw_fd(), libc::SOL_SOCKET, libc::SO_PEERCRED, (&mut c as *mut libc::ucred).cast(), &mut len)
    };
    if r != 0 {
        return Err(format!("SO_PEERCRED: {}", std::io::Error::last_os_error()));
    }
    Ok((c.pid, c.uid))
}

/// `name` opened inside the directory `dir` (a `/proc/PID` handle: the same process, whatever the PID means later).
fn open_in(dir: &File, name: &str) -> Result<File, String> {
    let c = std::ffi::CString::new(name).map_err(|e| e.to_string())?;
    // SAFETY: `dir` is an open directory descriptor and `c` a NUL-terminated name; the result is checked.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), c.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
    if fd < 0 {
        return Err(format!("{name}: {}", std::io::Error::last_os_error()));
    }
    // SAFETY: `fd` is a fresh descriptor that nothing else owns.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn sha256_of(f: &mut File) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => h.update(&buf[..n]),
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// The process behind `socket` and the one GGUF it serves, hashed (steps 1 to 4 of the module notes, for any file).
pub fn served_file(socket: &Path) -> Result<Identified, String> {
    let mut s = UnixStream::connect(socket).map_err(|e| format!("{}: {e}", socket.display()))?;
    s.set_read_timeout(Some(Duration::from_secs(10))).map_err(|e| e.to_string())?;
    s.set_write_timeout(Some(Duration::from_secs(10))).map_err(|e| e.to_string())?;
    let (pid, uid) = peer(&s)?;
    // SAFETY: getuid has no preconditions and cannot fail.
    let me = unsafe { libc::getuid() };
    if uid != me || pid <= 0 {
        return Err(format!("o servidor do soquete é de outro usuário (uid {uid}) ou sem processo"));
    }
    let proc_dir = File::open(format!("/proc/{pid}")).map_err(|e| format!("/proc/{pid}: {e}"))?;
    s.write_all(b"GET /lora-adapters HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").map_err(|e| e.to_string())?;
    no_adapters(&read_response(&mut s)?)?;
    let mut maps = String::new();
    open_in(&proc_dir, "maps")?.read_to_string(&mut maps).map_err(|e| format!("maps: {e}"))?;
    let m = gguf_mapping(&maps)?;
    let mut f = File::open(&m.path).map_err(|e| format!("{}: {e}", m.path.display()))?;
    let md = f.metadata().map_err(|e| e.to_string())?;
    if !m.is_file(md.dev(), md.ino()) {
        return Err(format!("{} no disco não é o arquivo que o servidor carregou (trocado depois)", m.path.display()));
    }
    let sha256 = sha256_of(&mut f)?;
    Ok(Identified { pid, path: m.path, sha256 })
}

/// Whether an identified file is one of the factory `pins`: the same file name **and** the same SHA-256.
pub fn factory_pin(id: &Identified, pins: &[(&str, &str)]) -> Result<(), String> {
    let name = id.path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((_, pin)) = pins.iter().find(|(n, _)| *n == name) else {
        return Err(format!("{name} não está na lista dos modelos de fábrica"));
    };
    if id.sha256 != *pin {
        return Err(format!("{name}: os bytes não são os do modelo de fábrica"));
    }
    Ok(())
}

/// Identifies the model the server behind `socket` runs, against `pins` (file name, SHA-256). See the module notes.
pub fn identify(socket: &Path, pins: &[(&str, &str)]) -> Result<Identified, String> {
    let id = served_file(socket)?;
    factory_pin(&id, pins)?;
    Ok(id)
}

/// [`ModelProvenance::Factory`] only for a server identified by [`identify`] against the factory pins; anything else
/// is unknown (the reason comes with it).
pub fn served_provenance(socket: &Path, pins: &[(&str, &str)]) -> (ModelProvenance, Option<String>) {
    match identify(socket, pins) {
        Ok(_) => (ModelProvenance::Factory, None),
        Err(why) => (ModelProvenance::Unknown, Some(why)),
    }
}

/// The factory model behind `ep`, for the cloud judge. Only the system's own socket can be factory: a server the
/// person points at (`--modelo`, `chosen` here) is unknown whatever it says, and a TCP endpoint has no process to
/// check. The caller then sends every request to the identified PID ([`crate::local::chat_from`]) and identifies
/// again at the end ([`same_model`]) before anything leaves.
pub fn factory_behind(ep: &Endpoint, chosen: bool, pins: &[(&str, &str)]) -> Result<Identified, String> {
    if chosen {
        return Err("um modelo indicado com --modelo nunca conta como de fábrica: só o soquete do sistema é conferido".into());
    }
    match ep {
        Endpoint::Tcp(h) => Err(format!("{h}: um servidor por TCP não tem como provar qual modelo roda")),
        Endpoint::Unix(p) => identify(p, pins),
    }
}

/// Identifies `ep` again and requires the very same process, file and bytes as `before`.
pub fn same_model(ep: &Endpoint, before: &Identified) -> Result<(), String> {
    let Endpoint::Unix(p) = ep else { return Err("o servidor não é um soquete local".into()) };
    let now = served_file(p).map_err(|e| format!("o modelo não pôde ser conferido de novo no fim: {e}"))?;
    if now != *before {
        return Err(format!(
            "o modelo mudou durante a avaliação (processo {} → {}, bytes {} → {}): a avaliação não vale e nada vai para a nuvem",
            before.pid,
            now.pid,
            short(&before.sha256),
            short(&now.sha256)
        ));
    }
    Ok(())
}

fn short(sha256: &str) -> &str {
    &sha256[..sha256.len().min(12)]
}

/// A model whose answers may go to a cloud judge: only the factory model, proven by the bytes behind its socket. A
/// model trained on the person's traces could repeat her private data in an answer, and the detector cannot catch
/// everything (her friends' names, for one), so a trained model's answers never leave: it is graded locally (tool
/// names and arguments against the pinned expectations). Its only constructor is [`ServedModel::cloud_safe`] (the
/// field is private to this module).
#[derive(Clone, Debug)]
pub struct CloudSafeModel {
    id: String,
}

impl CloudSafeModel {
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Only for the live judge tests' fixed answers (no model wrote them): behind the `test-judge` feature, which only
    /// this crate's own tests turn on.
    #[cfg(feature = "test-judge")]
    #[doc(hidden)]
    pub fn fixed_text(id: &str) -> CloudSafeModel {
        CloudSafeModel { id: id.to_owned() }
    }
}

/// A model behind a local socket, as the gate and the evaluation see it: the process that answers for it (when it
/// could be identified) and what may be assumed about it. The fields are private: [`ModelProvenance::Factory`] comes
/// only from the bytes behind the socket matching a factory pin, never from a caller or a registry label.
#[derive(Clone, Debug)]
pub struct ServedModel {
    ep: Endpoint,
    identified: Option<Identified>,
    provenance: ModelProvenance,
    note: Option<String>,
}

impl ServedModel {
    /// The system's own socket: factory only when the process behind it serves a pinned factory file. Otherwise
    /// unknown (a promoted model trained on the person's traces is served there too), still bound to that process
    /// when its one GGUF could be read.
    pub fn system(ep: Endpoint, pins: &[(&str, &str)]) -> ServedModel {
        let found = match &ep {
            Endpoint::Unix(p) => served_file(p),
            Endpoint::Tcp(h) => Err(format!("{h}: um servidor por TCP não tem como provar qual modelo roda")),
        };
        match found {
            Ok(id) => match factory_pin(&id, pins) {
                Ok(()) => ServedModel { ep, identified: Some(id), provenance: ModelProvenance::Factory, note: None },
                Err(why) => ServedModel { ep, identified: Some(id), provenance: ModelProvenance::Unknown, note: Some(why) },
            },
            Err(why) => ServedModel { ep, identified: None, provenance: ModelProvenance::Unknown, note: Some(why) },
        }
    }

    /// A server the person named (`--modelo`): never factory, whatever it says, and not identified.
    pub fn chosen(ep: Endpoint) -> ServedModel {
        let note = "um modelo indicado com --modelo nunca conta como de fábrica: só o soquete do sistema é conferido";
        ServedModel { ep, identified: None, provenance: ModelProvenance::Unknown, note: Some(note.into()) }
    }

    /// A server started here (the child `pid`) from a file whose SHA-256 is `sha256`. The process behind the socket
    /// must be that child, not whatever answers there (a listening socket handed to another process keeps the PID of
    /// the one that called `listen`), and it must serve exactly those bytes (else the gate would judge one file and
    /// promote another). `recorded` is what the registry says the file was trained on: kept for a trained model; a
    /// "factory" label without the pinned bytes is unknown, and pinned bytes are factory whatever the label.
    pub fn own(ep: Endpoint, pid: i32, sha256: &str, recorded: ModelProvenance, pins: &[(&str, &str)]) -> Result<ServedModel, String> {
        let id = match &ep {
            Endpoint::Unix(p) => served_file(p)?,
            Endpoint::Tcp(h) => return Err(format!("{h}: o portão só usa servidores próprios em soquete local")),
        };
        if id.pid != pid {
            return Err(format!("o soquete é atendido pelo processo {}, não pelo servidor iniciado aqui ({pid})", id.pid));
        }
        if id.sha256 != sha256 {
            return Err(format!(
                "o servidor roda {} (sha256 {}), não o arquivo do registro (sha256 {}): o portão avaliaria um arquivo e promoveria outro",
                id.path.display(),
                short(&id.sha256),
                short(sha256)
            ));
        }
        let (provenance, note) = match (factory_pin(&id, pins), recorded) {
            (Ok(()), _) => (ModelProvenance::Factory, None),
            (Err(why), ModelProvenance::Factory) => (ModelProvenance::Unknown, Some(format!("registrado como de fábrica, mas não é: {why}"))),
            (Err(_), other) => (other, None),
        };
        Ok(ServedModel { ep, identified: Some(id), provenance, note })
    }

    /// For tests of what comes after the identification: a given provenance, no process behind it.
    #[cfg(test)]
    pub(crate) fn assumed(provenance: ModelProvenance) -> ServedModel {
        ServedModel { ep: Endpoint::Tcp("127.0.0.1:9".into()), identified: None, provenance, note: None }
    }

    /// For tests of the binding: a given process and bytes, unknown provenance.
    #[cfg(test)]
    pub(crate) fn bound_to(ep: Endpoint, id: Identified) -> ServedModel {
        ServedModel { ep, identified: Some(id), provenance: ModelProvenance::Unknown, note: None }
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.ep
    }

    pub fn identified(&self) -> Option<&Identified> {
        self.identified.as_ref()
    }

    pub fn provenance(&self) -> &ModelProvenance {
        &self.provenance
    }

    /// Why it is not factory (or not identified), for the report.
    pub fn note(&self) -> Option<&str> {
        self.note.as_deref()
    }

    /// The only way to a [`CloudSafeModel`]: this model, as served, is the factory model, proven by the bytes behind
    /// its socket (never by a caller or a registry label). A trained model is always judged locally, whatever its
    /// datasets are labelled: "synthetic" is a label nothing proves.
    pub fn cloud_safe(&self, id: &str) -> Result<CloudSafeModel, FrontierError> {
        match &self.provenance {
            ModelProvenance::Factory => Ok(CloudSafeModel { id: id.to_owned() }),
            ModelProvenance::Trained { datasets } => Err(FrontierError::NotCloudSafe(
                id.to_owned(),
                format!(
                    "treinado em {}: as respostas de um modelo treinado nunca vão a um juiz de nuvem",
                    if datasets.is_empty() { "conjuntos não registrados".to_owned() } else { datasets.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", ") }
                ),
            )),
            ModelProvenance::Unknown => Err(FrontierError::NotCloudSafe(id.to_owned(), "procedência desconhecida".into())),
        }
    }

    /// What is known about it, in one line for the report.
    pub fn describe(&self) -> String {
        let who = match &self.identified {
            Some(id) => format!("processo {}, {}, sha256 {}", id.pid, id.path.display(), short(&id.sha256)),
            None => "processo não identificado".to_string(),
        };
        match &self.provenance {
            ModelProvenance::Factory => format!("modelo de fábrica, conferido pelos bytes ({who})"),
            ModelProvenance::Trained { datasets } => {
                let names: Vec<&str> = datasets.iter().map(|(n, _)| n.as_str()).collect();
                format!("treinado em {} ({who})", names.join(", "))
            }
            ModelProvenance::Unknown => {
                format!("procedência desconhecida: {} ({who})", self.note.as_deref().unwrap_or("nada registrado sobre o treino"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeModel, Mapped, ONE_MAPPING, serve_once};
    use serde_json::json;

    const OK_EMPTY: &str = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nKeep-Alive: timeout=5, max=100\r\nContent-Length: 2\r\n\r\n[]";

    #[test]
    fn device_numbers_follow_the_kernel_encoding() {
        // stat of a file on nvme0n1p2 (259:2) gives 66306; /proc/PID/maps prints it as 103:02
        assert_eq!(dev_major_minor(66306), (259, 2));
        assert_eq!(dev_major_minor(0x0803), (8, 3));
        // glibc makedev for numbers past 12/20 bits
        let (ma, mi) = (0x12345u64, 0x6789au64);
        let big = ((ma & 0xfffff000) << 32) | ((ma & 0xfff) << 8) | ((mi & 0xffffff00) << 12) | (mi & 0xff);
        assert_eq!(dev_major_minor(big), (0x12345, 0x6789a));
    }

    #[test]
    fn the_file_opened_must_be_the_mapped_one() {
        let m = Mapping { major: 259, minor: 2, inode: 53477405, path: "/m/LFM3-1.7B-Q4_K_M.gguf".into() };
        assert!(m.is_file(66306, 53477405));
        // another file under the same name (swapped after loading): another inode
        assert!(!m.is_file(66306, 53477406));
        // the same inode number on another device (another disk mounted over the folder)
        assert!(!m.is_file(66305, 53477405));
        assert!(!m.is_file(0x0803, 53477405));
    }

    #[test]
    fn exactly_one_mapped_gguf_on_disk_is_accepted() {
        let one = "7f00-7f10 r--s 00000000 103:02 53477405                   /m/LFM3-1.7B-Q4_K_M.gguf\n\
                   7f10-7f20 r--s 00010000 103:02 53477405                   /m/LFM3-1.7B-Q4_K_M.gguf\n\
                   7f20-7f30 rw-p 00000000 00:00 0 \n\
                   7f30-7f40 r-xp 00000000 103:02 77                         /usr/lib/libc.so.6\n";
        let m = gguf_mapping(one).unwrap();
        assert_eq!((m.major, m.minor, m.inode), (0x103, 2, 53477405));
        assert_eq!(m.path, PathBuf::from("/m/LFM3-1.7B-Q4_K_M.gguf"));
        let with_space = "7f00-7f10 r--s 00000000 103:02 9 /m/meu modelo.gguf\n";
        assert_eq!(gguf_mapping(with_space).unwrap().path, PathBuf::from("/m/meu modelo.gguf"));
        // none (read without mmap), two files (a model and an adapter or projector), one deleted: refused
        assert!(gguf_mapping("7f20-7f30 rw-p 00000000 00:00 0 \n").is_err());
        let two = "a-b r--s 0 103:02 1 /m/a.gguf\nc-d r--s 0 103:02 2 /m/b.gguf\n";
        assert!(gguf_mapping(two).unwrap_err().contains('2'));
        let gone = "a-b r--s 0 103:02 1 /m/a.gguf (deleted)\n";
        assert!(gguf_mapping(gone).unwrap_err().contains("apagado"));
    }

    #[test]
    fn only_an_empty_adapter_list_passes() {
        no_adapters(OK_EMPTY.as_bytes()).unwrap();
        let one = "HTTP/1.1 200 OK\r\nContent-Length: 43\r\n\r\n[{\"id\":0,\"path\":\"pessoa.gguf\",\"scale\":1.0}]";
        assert!(no_adapters(one.as_bytes()).unwrap_err().contains("LoRA"));
        assert!(no_adapters(b"HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\n\r\n[]").is_err());
        assert!(no_adapters(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n[]\r\n0\r\n\r\n").is_err());
        assert!(no_adapters(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}").is_err());
        assert!(no_adapters(b"lixo").is_err());
    }

    /// The whole chain on a live socket: peer credentials, adapters, the process's own mapping, device and inode,
    /// the pinned bytes. Each way to lie is refused.
    #[test]
    fn a_served_model_is_identified_by_its_process_and_bytes() {
        let _one = ONE_MAPPING.lock().unwrap_or_else(|e| e.into_inner());
        let d = tempfile::tempdir().unwrap();
        let model = d.path().join("LFM3-teste.gguf");
        std::fs::write(&model, b"GGUF pesos de fabrica inventados").unwrap();
        let pin = train_curate::text::sha256_hex(b"GGUF pesos de fabrica inventados");
        let pins = [("LFM3-teste.gguf", pin.as_str())];
        let sock = d.path().join("modelo.sock");
        {
            let _m = Mapped::new(&model);
            // the factory bytes, mapped, no adapter: identified
            let t = serve_once(&sock, OK_EMPTY);
            let id = identify(&sock, &pins).unwrap();
            t.join().unwrap();
            assert_eq!((id.pid as u32, id.path.clone()), (std::process::id(), model.clone()));
            let t = serve_once(&sock, OK_EMPTY);
            assert_eq!(served_provenance(&sock, &pins).0, ModelProvenance::Factory);
            t.join().unwrap();
            // an adapter loaded on top
            let t = serve_once(&sock, "HTTP/1.1 200 OK\r\nContent-Length: 43\r\n\r\n[{\"id\":0,\"path\":\"pessoa.gguf\",\"scale\":1.0}]");
            assert!(identify(&sock, &pins).unwrap_err().contains("LoRA"));
            t.join().unwrap();
            // the endpoint fails
            let t = serve_once(&sock, "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n");
            assert!(identify(&sock, &pins).is_err());
            t.join().unwrap();
            // the same name with another pin (other bytes than the factory's)
            let t = serve_once(&sock, OK_EMPTY);
            let other = [("LFM3-teste.gguf", "0".repeat(64))];
            let other: Vec<(&str, &str)> = other.iter().map(|(n, h)| (*n, h.as_str())).collect();
            assert!(identify(&sock, &other).unwrap_err().contains("fábrica"));
            t.join().unwrap();
            // a name that is not pinned
            let t = serve_once(&sock, OK_EMPTY);
            assert!(identify(&sock, &[("LFM3-outro.gguf", pin.as_str())]).is_err());
            t.join().unwrap();
            // the file swapped on disk after it was loaded: the process maps a deleted inode
            let swap = d.path().join("novo.gguf");
            std::fs::write(&swap, b"GGUF pesos de fabrica inventados").unwrap();
            std::fs::rename(&swap, &model).unwrap();
            let t = serve_once(&sock, OK_EMPTY);
            assert!(identify(&sock, &pins).unwrap_err().contains("apagado"));
            t.join().unwrap();
        }
        // nothing mapped: the model cannot be checked
        let t = serve_once(&sock, OK_EMPTY);
        assert!(identify(&sock, &pins).unwrap_err().contains("mmap"));
        t.join().unwrap();
        // no server at all
        let _ = std::fs::remove_file(&sock);
        assert_eq!(served_provenance(&sock, &pins).0, ModelProvenance::Unknown);
    }

    #[test]
    fn only_the_system_socket_can_be_factory_and_it_must_stay_the_same() {
        let _one = ONE_MAPPING.lock().unwrap_or_else(|e| e.into_inner());
        let d = tempfile::tempdir().unwrap();
        let model = d.path().join("LFM3-teste.gguf");
        std::fs::write(&model, b"GGUF de fabrica").unwrap();
        let pin = train_curate::text::sha256_hex(b"GGUF de fabrica");
        let pins = [("LFM3-teste.gguf", pin.as_str())];
        let sock = d.path().join("modelo.sock");
        let ep = Endpoint::Unix(sock.clone());
        let _m = Mapped::new(&model);
        // the person pointed at it with --modelo: unknown, without even asking the server
        assert!(factory_behind(&ep, true, &pins).unwrap_err().contains("--modelo"));
        // TCP: unknown, whatever answers there
        assert!(factory_behind(&Endpoint::Tcp("127.0.0.1:9".into()), false, &pins).unwrap_err().contains("TCP"));
        // the system socket, identified, and again at the end
        let t = serve_once(&sock, OK_EMPTY);
        let id = factory_behind(&ep, false, &pins).unwrap();
        t.join().unwrap();
        let t = serve_once(&sock, OK_EMPTY);
        same_model(&ep, &id).unwrap();
        t.join().unwrap();
        // another process at the end: refused
        let other = Identified { pid: id.pid + 1, ..id.clone() };
        let t = serve_once(&sock, OK_EMPTY);
        assert!(same_model(&ep, &other).unwrap_err().contains("mudou"));
        t.join().unwrap();
        // the same process, the file rewritten in place (same inode, other bytes): refused
        std::fs::write(&model, b"GGUF de pessoa!").unwrap();
        let t = serve_once(&sock, OK_EMPTY);
        assert!(same_model(&ep, &id).unwrap_err().contains("mudou"));
        t.join().unwrap();
        assert!(same_model(&Endpoint::Tcp("127.0.0.1:9".into()), &id).is_err());
    }

    /// S6b: "factory" comes only from the bytes behind the socket, never from a label. The system's socket, a server
    /// started from a registry file, a model the person named, TCP.
    #[test]
    fn factory_comes_only_from_the_bytes_behind_the_socket() {
        let _one = ONE_MAPPING.lock().unwrap_or_else(|e| e.into_inner());
        let d = tempfile::tempdir().unwrap();
        let model = d.path().join("LFM3-teste.gguf");
        std::fs::write(&model, b"GGUF de fabrica").unwrap();
        let pin = train_curate::text::sha256_hex(b"GGUF de fabrica");
        let pins = [("LFM3-teste.gguf", pin.as_str())];
        let zeros = "0".repeat(64);
        let not_this = [("LFM3-teste.gguf", zeros.as_str())];
        let sock = d.path().join("modelo.sock");
        let ep = Endpoint::Unix(sock.clone());
        let me = std::process::id() as i32;
        let _m = Mapped::new(&model);
        let _srv = FakeModel::serve(&sock, json!({"role": "assistant", "content": "oi"}), |_| {});

        // the system's socket serving the pinned bytes: factory, bound to the process that serves them
        let s = ServedModel::system(ep.clone(), &pins);
        assert_eq!(s.provenance(), &ModelProvenance::Factory);
        assert_eq!(s.identified().map(|i| (i.pid, i.sha256.as_str())), Some((me, pin.as_str())));
        assert!(s.note().is_none());
        assert!(s.describe().starts_with("modelo de fábrica, conferido pelos bytes"), "{}", s.describe());
        // the system's socket serving other bytes (a promoted model, say): unknown, still bound to its process
        let s = ServedModel::system(ep.clone(), &not_this);
        assert_eq!(s.provenance(), &ModelProvenance::Unknown);
        assert_eq!(s.identified().map(|i| i.pid), Some(me));
        assert!(s.note().unwrap().contains("fábrica"), "{:?}", s.note());
        assert!(s.describe().starts_with("procedência desconhecida"), "{}", s.describe());

        // a server started from a registry file labelled "factory" whose bytes are not pinned: unknown
        let s = ServedModel::own(ep.clone(), me, &pin, ModelProvenance::Factory, &not_this).unwrap();
        assert_eq!(s.provenance(), &ModelProvenance::Unknown);
        assert!(s.note().unwrap().contains("registrado como de fábrica"));
        assert!(s.cloud_safe("rotulo-fabrica").is_err(), "a factory label is not the factory bytes");
        // pinned bytes are factory whatever the label says
        let s = ServedModel::own(ep.clone(), me, &pin, ModelProvenance::Unknown, &pins).unwrap();
        assert_eq!(s.provenance(), &ModelProvenance::Factory);
        assert!(s.cloud_safe("bytes-de-fabrica").is_ok());
        // a trained model keeps what the registry recorded about its data (never factory)
        let trained = ModelProvenance::Trained { datasets: vec![("testes/ciclo/conversas.jsonl".into(), true)] };
        let s = ServedModel::own(ep.clone(), me, &pin, trained.clone(), &not_this).unwrap();
        assert_eq!(s.provenance(), &trained);
        assert!(s.cloud_safe("sintetico-declarado").is_err(), "a declared 'synthetic' label never reaches the cloud");
        // the process serves other bytes than the registry's file: refused (one file judged, another promoted)
        let err = ServedModel::own(ep.clone(), me, &"1".repeat(64), ModelProvenance::Factory, &pins).unwrap_err();
        assert!(err.contains("promoveria outro"), "{err}");
        // the socket answered by another process than the child started there: refused, whatever it serves
        let err = ServedModel::own(ep.clone(), me + 1, &pin, ModelProvenance::Factory, &pins).unwrap_err();
        assert!(err.contains("não pelo servidor iniciado aqui"), "{err}");

        // a model the person named: unknown without asking it anything
        let s = ServedModel::chosen(ep.clone());
        assert_eq!((s.provenance(), s.identified()), (&ModelProvenance::Unknown, None));
        // TCP: unknown, and never a server of the gate's own
        let tcp = Endpoint::Tcp("127.0.0.1:9".into());
        let s = ServedModel::system(tcp.clone(), &pins);
        assert_eq!((s.provenance(), s.identified()), (&ModelProvenance::Unknown, None));
        assert!(s.note().unwrap().contains("TCP"));
        assert!(ServedModel::own(tcp, me, &pin, ModelProvenance::Factory, &pins).is_err());
    }
}
