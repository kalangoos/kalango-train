//! What this app may delete: only a folder it can prove it made. Never by a name, a date or a place.
//!
//! The folder a job works in keeps a record ([`RECORD`]) that only this app writes: the job's child cannot write there.
//! It says which folder it is about and each folder made in it, by inode and time of creation, taken from the folder
//! already open, once it is seen to be the one just made ([`Output::new_dir`]). So:
//!
//! - a copy of a run, with its record, is not ours: its folders are others. A run moved on the same disk still is;
//! - a folder of the person's that takes a name of ours is not ours;
//! - a record the job's child plants in its outputs speaks only of folders beside it, which that child made;
//! - a link, or another disk mounted over one of ours, is not ours, and nothing is followed into one.
//!
//! What cannot be proved is left as it is, and said. A job starts only in a new or empty folder ([`Own::begin`]).

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use crate::output::{Kind, Output};

/// The list of [`Own::note_items`], named by the folder itself: it follows the folder when it is renamed.
fn items_of(dir: &Output) -> io::Result<String> {
    let id = Id::of(&dir.itself()?)?;
    Ok(format!("itens-{}-{}", id.ino, id.born_ns))
}

/// Some 100 bytes for each of the tens of thousands of files of an environment.
const ITEMS_MAX: u64 = 64 << 20;

fn sha256(bytes: &[u8]) -> String {
    crate::consent::hex(&<sha2::Sha256 as sha2::Digest>::digest(bytes))
}

/// The record's name in the folder a job works in.
pub const RECORD: &str = "dono";
const FIRST: &str = "kalango-train 1";
/// The line of the record of a folder that does not outlive its work.
const PASSING: &str = "passageira\n";
const RECORD_MAX: u64 = 1 << 20;

#[derive(Debug, thiserror::Error)]
pub enum OwnError {
    #[error("{0} já tem arquivos, e o Kalango Train não mexe no que não criou: escolha uma pasta nova ou vazia")]
    NotEmpty(PathBuf),
    #[error("{0} é a sua pasta pessoal, ou a contém: escolha uma pasta nova dentro dela")]
    Home(PathBuf),
    #[error("{0} é a pasta de dados do Kalango Train, ou a contém: escolha outra")]
    Data(PathBuf),
    #[error("{0} é a raiz de um disco: escolha uma pasta nova dentro dele")]
    Mount(PathBuf),
    #[error("o disco de {0} não diz quando uma pasta foi criada, e sem isso não dá para saber depois o que é do Kalango Train: escolha outro")]
    NoBirth(PathBuf),
    #[error("Este disco não guarda permissões de pastas (NTFS ou exFAT). Escolha uma pasta no disco do sistema.")]
    NoModes,
    #[error("outro processo do Kalango Train está trabalhando em {0}: espere ele terminar")]
    Busy(PathBuf),
    #[error("{0}: {1}")]
    Io(PathBuf, io::Error),
}

/// A folder, whatever its name or path: no other has both, not even one made later with the inode of one that is gone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Id {
    ino: u64,
    born_ns: u128,
}

impl Id {
    fn of(m: &std::fs::Metadata) -> io::Result<Id> {
        let born = m.created()?.duration_since(UNIX_EPOCH).map_err(io::Error::other)?;
        Ok(Id { ino: m.ino(), born_ns: born.as_nanos() })
    }

    fn read(ino: &str, born: &str) -> Option<Id> {
        Some(Id { ino: ino.parse().ok()?, born_ns: born.parse().ok()? })
    }
}

/// A folder a job of this app works in. What it deletes is what it made there.
#[derive(Debug)]
pub struct Own {
    here: Output,
}

/// Whether a job can start in `work`: not there yet, or empty, and not a place that is more than a folder. Writes
/// nothing. For asking before the person consents; [`Own::begin`] asks again.
pub fn free(work: &Path) -> Result<(), OwnError> {
    let io = |e| OwnError::Io(work.to_path_buf(), e);
    let path = settled(work).map_err(io)?;
    let known = |p: Option<PathBuf>| p.and_then(|p| settled(&p).ok());
    place(&path, known(std::env::var_os("HOME").map(PathBuf::from)).as_deref(), known(data_dir()).as_deref())?;
    disk(&path)?;
    let mut there = match std::fs::read_dir(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        other => other.map_err(io)?,
    };
    match there.next() {
        None => Ok(()),
        Some(_) => Err(OwnError::NotEmpty(path)),
    }
}

/// [`free`], or a folder of ours already: for an export, which may go where another went.
pub fn usable(work: &Path) -> Result<(), OwnError> {
    if Own::open(work)?.is_some() { Ok(()) } else { free(work) }
}

/// `train_store::paths::default_data_dir`: this crate, whose helper closes the trainer in, does without the database.
fn data_dir() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    Some(var("XDG_DATA_HOME").or_else(|| Some(var("HOME")?.join(".local/share")))?.join("kalango/train"))
}

/// The real path, also of what is not there yet: the real path of the folder it would be in.
fn settled(p: &Path) -> io::Result<PathBuf> {
    let p = std::path::absolute(p)?;
    match p.canonicalize() {
        Err(e) if e.kind() == io::ErrorKind::NotFound => match (p.parent(), p.file_name()) {
            (Some(up), Some(name)) => Ok(settled(up)?.join(name)),
            _ => Err(e),
        },
        other => other,
    }
}

/// `path` as [`settled`] gives it.
fn place(path: &Path, home: Option<&Path>, data: Option<&Path>) -> Result<(), OwnError> {
    if home.is_some_and(|h| h.starts_with(path)) {
        return Err(OwnError::Home(path.into()));
    }
    if data.is_some_and(|d| d.starts_with(path)) {
        return Err(OwnError::Data(path.into()));
    }
    match is_mount(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(OwnError::Io(path.into(), e)),
        Ok(true) => Err(OwnError::Mount(path.into())),
        _ => Ok(()),
    }
}

/// Whether the disk `path` is or would be on keeps what the proof needs: the mode of a folder and when it was made.
fn disk(path: &Path) -> Result<(), OwnError> {
    use std::os::unix::ffi::OsStrExt;
    let io = |e| OwnError::Io(path.into(), e);
    let there = path.ancestors().find(|p| p.symlink_metadata().is_ok()).unwrap_or(Path::new("/"));
    let m = there.metadata().map_err(io)?;
    let c = std::ffi::CString::new(there.as_os_str().as_bytes()).map_err(|e| io(e.into()))?;
    // SAFETY: a valid C string and a zeroed struct of the right size, read only when the call says it filled it
    let kind = unsafe {
        let mut st: libc::statfs = std::mem::zeroed();
        if libc::statfs(c.as_ptr(), &mut st) != 0 {
            return Err(io(std::io::Error::last_os_error()));
        }
        st.f_type as u64
    };
    if !keeps_modes(kind, libc::major(m.dev())) {
        return Err(OwnError::NoModes);
    }
    m.created().map(drop).map_err(|_| OwnError::NoBirth(path.into()))
}

/// By the kind of the file system (`linux/magic.h` and the drivers): FAT, exFAT and NTFS are not trusted to keep one
/// mode for each folder.
fn keeps_modes(kind: u64, major: u32) -> bool {
    const FUSE: u64 = 0x6573_5546;
    // ntfs-3g is FUSE over a real disk, which a folder shared over the network is not
    !matches!(kind, 0x4d44 | 0x2011_bab0 | 0x7366_746e | 0x5346_544e) && (kind != FUSE || major == 0)
}

/// The root of something mounted, the same disk mounted twice included.
fn is_mount(path: &Path) -> io::Result<bool> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: a valid C string and a zeroed struct of the right size, read only when the call says it filled it
    let st = unsafe {
        let mut st: libc::statx = std::mem::zeroed();
        if libc::statx(libc::AT_FDCWD, c.as_ptr(), libc::AT_SYMLINK_NOFOLLOW, libc::STATX_INO, &mut st) != 0 {
            return Err(io::Error::last_os_error());
        }
        st
    };
    let root = libc::STATX_ATTR_MOUNT_ROOT as u64;
    if st.stx_attributes_mask & root == 0 {
        return Err(io::Error::other("o sistema não diz se é a raiz de um disco"));
    }
    Ok(st.stx_attributes & root != 0)
}

impl Own {
    /// For a new job: makes `work`, or takes it when it is empty ([`free`]), and writes the record in it.
    pub fn begin(work: &Path) -> Result<Own, OwnError> {
        Own::start(work, "")
    }

    /// [`Own::begin`] for a folder that is all of it to be deleted at the end ([`Own::end`]), and that the cleaning on
    /// opening deletes if the end never came.
    pub fn passing(work: &Path) -> Result<Own, OwnError> {
        Own::start(work, PASSING)
    }

    fn start(work: &Path, more: &str) -> Result<Own, OwnError> {
        free(work)?;
        let io = |e| OwnError::Io(work.to_path_buf(), e);
        let here = Output::make(work).map_err(io)?;
        // the folder that was opened, wherever the path leads now
        free(here.path())?;
        if !here.list(1).map_err(io)?.is_empty() {
            return Err(OwnError::NotEmpty(here.path().into()));
        }
        let id = here.itself().and_then(|m| Id::of(&m)).map_err(|_| OwnError::NoBirth(here.path().into()))?;
        // a second job in the same folder finds the record there and stops
        let mut f = here.start_file(Path::new(RECORD), 0o600).map_err(io)?;
        f.write_all(format!("{FIRST}\npasta {} {}\n{more}{}", id.ino, id.born_ns, who()).as_bytes()).and_then(|_| f.sync_all()).map_err(io)?;
        Ok(Own { here: here.worked_in() })
    }

    /// The folder of a job of ours. `None`: there is no record of ours, or it is about another folder; nothing there may
    /// be touched.
    pub fn open(work: &Path) -> Result<Option<Own>, OwnError> {
        let here = match Output::open(work) {
            Ok(h) => h,
            Err(e) if [io::ErrorKind::NotFound, io::ErrorKind::NotADirectory].contains(&e.kind()) => return Ok(None),
            Err(e) => return Err(OwnError::Io(work.into(), e)),
        };
        let Some(record) = record(&here) else { return Ok(None) };
        let about = record.lines().nth(1).and_then(|l| l.strip_prefix("pasta ")).and_then(|l| l.split_once(' ')).and_then(|(i, b)| Id::read(i, b));
        if about.is_none() || here.itself().and_then(|m| Id::of(&m)).ok() != about {
            return Ok(None);
        }
        Ok(Some(Own { here: here.worked_in() }))
    }

    /// [`Own::open`], or [`Own::begin`] where nothing is.
    pub fn at(work: &Path) -> Result<Own, OwnError> {
        match Own::open(work)? {
            Some(own) if own.worker().is_some_and(|pid| pid != std::process::id()) => Err(OwnError::Busy(work.into())),
            Some(own) => {
                own.note(&who()).map_err(|e| OwnError::Io(work.into(), e))?;
                Ok(own)
            }
            None => Own::begin(work),
        }
    }

    /// The folder itself: its own files are written there, and nothing in it is deleted through this.
    pub fn here(&self) -> &Output {
        &self.here
    }

    pub fn path(&self) -> &Path {
        self.here.path()
    }

    /// A new folder in it, noted while still empty. A name that is taken is an error: nothing is replaced.
    pub fn make(&self, name: &str) -> io::Result<Output> {
        let made = self.here.new_dir(one(name)?)?;
        let id = Id::of(&made.itself()?)?;
        self.note(&format!("criou {} {} {name}\n", id.ino, id.born_ns))?;
        Ok(made.made_here())
    }

    /// A folder [`Own::make`] made, where things can be deleted. `None`: there is none. The error: what has the name is
    /// not what was made.
    pub fn folder(&self, name: &str) -> io::Result<Option<Output>> {
        let at = match self.here.place(one(name)?) {
            Ok(None) => return Ok(None),
            Ok(Some(at)) => at,
            Err(_) => return Err(self.not_ours(name)),
        };
        let id = Id::of(&at.metadata()?)?;
        let want = format!("criou {} {} {name}", id.ino, id.born_ns);
        if !record(&self.here).is_some_and(|r| r.lines().any(|l| l == want)) {
            return Err(self.not_ours(name));
        }
        self.here.enter(one(name)?, &at).map(Some)
    }

    /// Deletes the folder `name` that [`Own::make`] made, with everything in it. Not there is fine. Something else with
    /// the name is left untouched, and is the error.
    pub fn delete(&self, name: &str) -> io::Result<()> {
        let gone = |e: &io::Error| e.kind() == io::ErrorKind::NotFound;
        let dir = match self.folder(name) {
            Ok(Some(dir)) => dir,
            Ok(None) => return Ok(()),
            Err(e) if gone(&e) => return Ok(()),
            Err(e) => return Err(e),
        };
        let list = items_of(&dir)?;
        if self.here.sha256(Path::new(&list)).is_ok_and(|s| self.wrote(&list, &s)) {
            self.here.drop_one(Path::new(&list), false).or_else(|e| if gone(&e) { Ok(()) } else { Err(e) })?;
        }
        // another opening of the app may be deleting the same: what it took is gone, and what it brought up from deep
        // inside after this one looked needs one more look
        let mut looks = 0;
        let done = loop {
            looks += 1;
            match dir.clear().and_then(|_| self.here.remove_empty_dir(one(name)?)) {
                Err(e) if e.kind() == io::ErrorKind::DirectoryNotEmpty && looks < 100 => {}
                Err(e) if gone(&e) => break Ok(()),
                done => break done,
            }
        };
        done.map_err(|e| io::Error::new(e.kind(), format!("{} não foi apagada: {e}", self.path().join(name).display())))
    }

    /// Gives the folder `from`, which [`Own::make`] made, the name `to`, which must be free.
    pub fn rename(&self, from: &str, to: &str) -> io::Result<()> {
        let dir = self.folder(from)?.ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
        let id = Id::of(&dir.itself()?)?;
        // noted first: if it stops here nothing has the new name, and the old one is still ours
        self.note(&format!("criou {} {} {}\n", id.ino, id.born_ns, one(to)?.display()))?;
        self.here.give(one(from)?, &self.here, one(to)?)
    }

    /// Notes everything this app put in the folder `name` it made: `files`, relative to it, and the folders they are in.
    /// From then on [`Own::delete_items`] can take the folder apart, also under another name.
    pub fn note_items<'a>(&self, name: &str, files: impl IntoIterator<Item = &'a str>) -> io::Result<()> {
        let dir = self.folder(name)?.ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
        let mut all = BTreeSet::new();
        for f in files {
            all.extend(Path::new(f).ancestors().filter(|p| !p.as_os_str().is_empty()));
        }
        let mut text = String::new();
        for rel in all {
            let id = Id::of(&dir.seen(rel)?.ok_or_else(|| io::Error::other(format!("falta {}", rel.display())))?)?;
            match rel.to_str().filter(|r| !r.contains('\n')) {
                Some(r) => text += &format!("{} {} {r}\n", id.ino, id.born_ns),
                None => return Err(io::Error::other("um nome que não pode ser anotado")),
            }
        }
        let list = items_of(&dir)?;
        self.here.write(Path::new(&list), text.as_bytes(), 0o600)?;
        self.note_file(&list, &sha256(text.as_bytes()))
    }

    /// Deletes, of the folder `name`, only what [`Own::note_items`] noted and is still the same; the folder too when
    /// nothing else is in it. Says what stays and why.
    pub fn delete_items(&self, name: &str) -> io::Result<Vec<Kept>> {
        let Some(dir) = self.folder(name)? else { return Ok(Vec::new()) };
        let list = items_of(&dir)?;
        let text = self.here.bytes(Path::new(&list), ITEMS_MAX).unwrap_or_default();
        if !self.wrote(&list, &sha256(&text)) {
            let why = "falta a lista do que o Kalango Train pôs aqui, e sem ela nada é apagado";
            return Ok(vec![Kept { path: dir.path().into(), why: why.into() }]);
        }
        let mut items = Items::new();
        for (id, rel) in String::from_utf8_lossy(&text).lines().filter_map(item) {
            items.entry(rel.to_path_buf()).or_default().push(id);
        }
        let mut stayed = prune(&dir, Path::new(""), &items, &BTreeSet::new())?;
        match self.here.remove_empty_dir(one(name)?) {
            Ok(()) => self.here.drop_one(Path::new(&list), false)?,
            Err(e) if stayed.is_empty() => stayed.push(Kept { path: dir.path().into(), why: e.to_string() }),
            Err(_) => {}
        }
        Ok(stayed)
    }

    /// The file `name`, made if missing and never replaced, to be locked.
    pub fn lock_file(&self, name: &str) -> io::Result<std::fs::File> {
        match self.here.start_file(one(name)?, 0o600) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => self.here.append(one(name)?),
            other => other,
        }
    }

    /// `folder`, which is the person's, to put things in one by one, each noted here.
    pub fn placing(&self, folder: &Path) -> io::Result<Placing<'_>> {
        Ok(Placing { own: self, out: Output::open(folder)? })
    }

    /// Notes that this app put the file `name` here, with these bytes.
    pub fn note_file(&self, name: &str, sha256: &str) -> io::Result<()> {
        let id = Id::of(&self.here.metadata(one(name)?)?)?;
        self.note(&format!("arquivo {} {} {sha256} {name}\n", id.ino, id.born_ns))
    }

    /// Whether `name` is the file of [`Own::note_file`], and `sha256`, what it has now, is what it had.
    pub fn wrote(&self, name: &str, sha256: &str) -> bool {
        let Ok(id) = one(name).and_then(|p| self.here.metadata(p)).and_then(|m| Id::of(&m)) else { return false };
        let want = format!("arquivo {} {} {sha256} {name}", id.ino, id.born_ns);
        record(&self.here).is_some_and(|r| r.lines().any(|l| l == want))
    }

    pub fn is_passing(&self) -> bool {
        record(&self.here).is_some_and(|r| r.lines().any(|l| l == PASSING.trim_end()))
    }

    /// Deletes the folders made here and then the folder itself, unless something else is in it.
    pub fn end(self) -> io::Result<()> {
        let text = record(&self.here).unwrap_or_default();
        let made: BTreeSet<&str> = text.lines().filter_map(|l| l.strip_prefix("criou ")?.splitn(3, ' ').nth(2)).collect();
        for name in made {
            self.delete(name)?;
        }
        if let Some(other) = self.here.list(1)?.into_iter().find(|e| e.rel != Path::new(RECORD)) {
            return Err(self.not_ours(&other.rel.display().to_string()));
        }
        let path = self.path().to_path_buf();
        let (up, name) = crate::output::split(&path)?;
        let same = match up.place(name)? {
            Some(at) => Id::of(&at.metadata()?)? == Id::of(&self.here.itself()?)?,
            None => false,
        };
        if !same {
            return Err(io::Error::other(format!("{} mudou de lugar: ficou como está", path.display())));
        }
        self.here.drop_one(Path::new(RECORD), false)?;
        up.remove_empty_dir(name)
    }

    /// Whether the process that last worked here is still there.
    pub fn working(&self) -> bool {
        self.worker().is_some()
    }

    fn worker(&self) -> Option<u32> {
        let text = record(&self.here).unwrap_or_default();
        let last = text.lines().filter_map(|l| l.strip_prefix("processo ")?.split_once(' ')).next_back();
        let (pid, start) = last.and_then(|(pid, start)| Some((pid.parse().ok()?, start.parse::<u64>().ok()?)))?;
        (crate::run::start_time(pid) == Some(start)).then_some(pid)
    }

    fn note(&self, line: &str) -> io::Result<()> {
        let mut f = self.here.append(Path::new(RECORD))?;
        f.write_all(line.as_bytes())?;
        f.sync_data()
    }

    fn not_ours(&self, name: &str) -> io::Error {
        io::Error::other(format!("{} não foi criada por esta execução do Kalango Train: ficou como está", self.path().join(name).display()))
    }
}

/// Something that was not deleted, and why, for the person.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    pub path: PathBuf,
    pub why: String,
}

/// A folder of the person's where this app also puts files: other programs use it too, so nothing goes by its name or by
/// the folder it is in, only what is, by inode and birth, the very thing that was put there.
pub struct Placing<'a> {
    own: &'a Own,
    out: Output,
}

impl Placing<'_> {
    fn line(&self, rel: &Path, id: Id) -> io::Result<String> {
        let path = self.out.path().join(rel);
        match path.to_str() {
            Some(p) if !p.contains('\n') => Ok(format!("pos {} {} {p}", id.ino, id.born_ns)),
            _ => Err(io::Error::other("o caminho não pode ser anotado")),
        }
    }

    fn note(&self, rel: &Path, id: Id) -> io::Result<()> {
        self.own.note(&format!("{}\n", self.line(rel, id)?))
    }

    /// Whether what has the name `rel` is what was put there.
    fn ours(&self, rel: &Path) -> io::Result<bool> {
        let Some(m) = self.out.seen(rel)? else { return Ok(false) };
        let want = self.line(rel, Id::of(&m)?)?;
        Ok(record(&self.own.here).is_some_and(|r| r.lines().any(|l| l == want)))
    }

    /// Makes the name `rel` free for a new file or link: what was put there before goes, what is the person's is an error.
    fn clear(&self, rel: &Path) -> io::Result<()> {
        match self.out.seen(rel)? {
            None => Ok(()),
            Some(m) if !m.is_dir() && self.ours(rel)? => self.out.drop_one(rel, false),
            Some(_) => {
                let path = self.out.path().join(rel);
                let why = format!("{} não é do Kalango Train e não é o que precisa estar ali: ficou como está", path.display());
                Err(io::Error::new(io::ErrorKind::AlreadyExists, why))
            }
        }
    }

    /// The folder `rel`, made where it is missing.
    pub fn folder(&self, rel: &Path) -> io::Result<()> {
        let (mut here, mut at) = (self.out.sub(Path::new(""))?, PathBuf::new());
        for part in rel.components() {
            let part = Path::new(part.as_os_str());
            at.push(part);
            here = match here.new_dir(part) {
                Ok(d) => {
                    self.note(&at, Id::of(&d.itself()?)?)?;
                    d
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => here.sub(part)?,
                Err(e) => return Err(e),
            };
        }
        Ok(())
    }

    /// Takes the file `name` of `from`, whose hash is `sha256`, to `rel`. The same bytes already there stay, whoever put
    /// them.
    pub fn file(&self, rel: &Path, from: &Output, name: &Path, sha256: &str) -> io::Result<()> {
        if self.out.seen(rel)?.is_some_and(|m| m.is_file()) && self.out.sha256(rel)? == sha256 {
            return Ok(());
        }
        self.clear(rel)?;
        let mut held = from.file(name, u64::MAX)?;
        // noted first: moving keeps the inode and the birth
        self.note(rel, Id::of(&held.metadata()?)?)?;
        match from.give(name, &self.out, rel) {
            Err(e) if e.kind() == io::ErrorKind::CrossesDevices => {}
            done => return done,
        }
        let mut f = self.out.start_file(rel, 0o600)?;
        self.note(rel, Id::of(&f.metadata()?)?)?;
        io::copy(&mut held, &mut f).and_then(|_| f.sync_all())
    }

    pub fn link(&self, rel: &Path, target: &Path) -> io::Result<()> {
        self.clear(rel)?;
        let made = self.out.new_link(rel, target)?;
        self.note(rel, Id::of(&made)?)
    }

    /// A small file. The person's stays as it is, whatever it says.
    pub fn text(&self, rel: &Path, text: &str) -> io::Result<()> {
        if self.out.seen(rel)?.is_some() && !self.ours(rel)? {
            return Ok(());
        }
        self.clear(rel)?;
        let mut f = self.out.start_file(rel, 0o600)?;
        self.note(rel, Id::of(&f.metadata()?)?)?;
        f.write_all(text.as_bytes()).and_then(|_| f.sync_all())
    }

    /// Deletes what was put in the folder `under`, piece by piece, and says what stays there and why.
    pub fn delete(&self, under: &Path) -> io::Result<Vec<Kept>> {
        if self.out.seen(under)?.is_none() {
            return Ok(Vec::new());
        }
        let mut items = Items::new();
        let text = record(&self.own.here).unwrap_or_default();
        for (id, path) in text.lines().filter_map(|l| item(l.strip_prefix("pos ")?)) {
            if let Some(rel) = path.strip_prefix(self.out.path()).ok().filter(|p| p.starts_with(under)) {
                items.entry(rel.to_path_buf()).or_default().push(id);
            }
        }
        // what a link of somebody else's leads to stays: deleting it would break what she has
        let mut used = BTreeSet::new();
        for e in self.out.sub(under)?.list(LEVELS)?.into_iter().filter(|e| e.kind == Kind::Link) {
            let rel = under.join(&e.rel);
            if !is_one(&self.out, &items, &rel)? {
                used.insert(settle(&rel.parent().unwrap_or(under).join(self.out.target(&rel)?)));
            }
        }
        prune(&self.out, under, &items, &used)
    }
}

/// Things put somewhere, each by what it is: a name may have been used more than once.
type Items = BTreeMap<PathBuf, Vec<Id>>;

/// "<ino> <born> <path>".
fn item(line: &str) -> Option<(Id, &Path)> {
    let mut parts = line.splitn(3, ' ');
    Some((Id::read(parts.next()?, parts.next()?)?, Path::new(parts.next()?)))
}

/// Whether what has the name `rel` in `out` is the one `items` tells of.
fn is_one(out: &Output, items: &Items, rel: &Path) -> io::Result<bool> {
    let (Some(ids), Some(m)) = (items.get(rel), out.seen(rel)?) else { return Ok(false) };
    Ok(ids.contains(&Id::of(&m)?))
}

/// Deletes, of the folder `under` of `out`, the `items` that are still what they were, except the `used`. What anybody
/// else put there stays, with the folders it is in. Says what stayed and why.
fn prune(out: &Output, under: &Path, items: &Items, used: &BTreeSet<PathBuf>) -> io::Result<Vec<Kept>> {
    let kept = |rel: &Path, why: &str| Kept { path: out.path().join(rel), why: why.into() };
    let (mut stayed, mut went) = (Vec::new(), false);
    // what is inside before what holds it
    for rel in items.keys().rev() {
        if !is_one(out, items, rel)? {
            continue;
        }
        if used.contains(rel) {
            stayed.push(kept(rel, "outro arquivo, que não é do Kalango Train, usa este"));
            continue;
        }
        let folder = out.seen(rel)?.is_some_and(|m| m.is_dir());
        match out.drop_one(rel, folder) {
            // what is in it is told below
            Err(e) if folder && e.kind() == io::ErrorKind::DirectoryNotEmpty => {}
            Err(e) => stayed.push(kept(rel, &e.to_string())),
            Ok(()) => went = true,
        }
    }
    if out.seen(under)?.is_none() {
        return Ok(stayed);
    }
    let left = match out.sub(under)?.list(LEVELS) {
        Ok(left) => left,
        Err(e) => {
            stayed.push(kept(under, &format!("{HERS}: {e}")));
            return Ok(stayed);
        }
    };
    // nothing of ours was there: the folder is told as one
    if !under.as_os_str().is_empty() && !went && stayed.is_empty() {
        return Ok(vec![kept(under, HERS)]);
    }
    for (i, e) in left.iter().enumerate() {
        let rel = under.join(&e.rel);
        // a folder is told by what is in it
        let holds = left.get(i + 1).is_some_and(|next| next.rel.starts_with(&e.rel));
        if !holds && !is_one(out, items, &rel)? {
            stayed.push(kept(&rel, HERS));
        }
    }
    Ok(stayed)
}

/// Why something that no record tells of stays.
pub const HERS: &str = "não foi o Kalango Train que pôs aqui";

/// How deep a folder of the person's is looked into.
const LEVELS: usize = 16;

/// `rel` without `..`, by its text.
fn settle(rel: &Path) -> PathBuf {
    let mut to = PathBuf::new();
    for part in rel.components() {
        match part {
            std::path::Component::ParentDir => drop(to.pop()),
            std::path::Component::CurDir => {}
            part => to.push(part),
        }
    }
    to
}

/// A folder for one piece of work, made now in a folder of others (the system's temporary one) under a name nobody had,
/// and gone with the value: the proof is the folder itself, open since it was made. The record in it is for whoever opens
/// next, when this program dies before ([`finish_passing`]).
pub struct Passing {
    up: Output,
    name: PathBuf,
    dir: Output,
}

impl Passing {
    pub fn new(up: &Path, name: &str) -> io::Result<Passing> {
        let up = Output::open(up)?;
        let p = Passing { dir: up.new_dir(one(name)?)?.made_here(), up, name: name.into() };
        // a disk that keeps no birth time leaves no proof, and then a killed program leaves the folder for the person
        if let Ok(id) = p.dir.itself().and_then(|m| Id::of(&m)) {
            let mut f = p.dir.start_file(Path::new(RECORD), 0o600)?;
            f.write_all(format!("{FIRST}\npasta {} {}\n{PASSING}{}", id.ino, id.born_ns, who()).as_bytes())?;
        }
        Ok(p)
    }

    pub fn here(&self) -> &Output {
        &self.dir
    }

    pub fn path(&self) -> &Path {
        self.dir.path()
    }
}

/// Deletes the [`Passing`] folder a program that is gone left at `path`; any other stays as it is. Says whether it did.
pub fn finish_passing(path: &Path) -> io::Result<bool> {
    let Ok(Some(own)) = Own::open(path) else { return Ok(false) };
    if !own.is_passing() || own.working() {
        return Ok(false);
    }
    let (up, name) = crate::output::split(path)?;
    own.here.made_here().clear()?;
    up.remove_empty_dir(name).map(|_| true)
}

impl Drop for Passing {
    fn drop(&mut self) {
        // whatever has the name now, only an empty folder goes by it
        if let Err(e) = self.dir.clear().and_then(|_| self.up.remove_empty_dir(&self.name)) {
            eprintln!("kalango-train: {} ficou para trás: {e}", self.dir.path().display());
        }
    }
}

/// The record, when a file of this user's, written by this app, is there.
fn record(here: &Output) -> Option<String> {
    let rel = Path::new(RECORD);
    // SAFETY: only reads this process's user
    let me = unsafe { libc::geteuid() };
    if here.metadata(rel).ok()?.uid() != me {
        return None;
    }
    let text = String::from_utf8(here.bytes(rel, RECORD_MAX).ok()?).ok()?;
    // a line that was not written to its end says nothing
    let whole = &text[..text.rfind('\n')? + 1];
    (whole.lines().next() == Some(FIRST)).then(|| whole.to_owned())
}

fn who() -> String {
    let me = std::process::id();
    format!("processo {me} {}\n", crate::run::start_time(me).unwrap_or(0))
}

/// A name, not a path.
fn one(name: &str) -> io::Result<&Path> {
    let p = Path::new(name);
    let mut parts = p.components();
    match (parts.next(), parts.next()) {
        (Some(std::path::Component::Normal(n)), None) if n == name && !name.contains('\n') => Ok(p),
        _ => Err(io::Error::other(format!("{name:?} não é um nome de pasta"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn root() -> (tempfile::TempDir, PathBuf) {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        (d, root)
    }

    fn put(p: PathBuf) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, "dela").unwrap();
    }

    #[test]
    fn what_was_made_here_is_deleted_and_nothing_else() {
        let (_d, r) = root();
        let own = Own::begin(&r.join("treino")).unwrap();
        let data = own.make("dados").unwrap();
        data.write(Path::new("x"), b"copia", 0o600).unwrap();
        put(r.join("treino/casa/x"));
        own.delete("dados").unwrap();
        assert!(!r.join("treino/dados").exists());
        own.delete("dados").unwrap();
        // the same name, made by the person after ours was gone, and the inode is often the same one
        put(r.join("treino/dados/x"));
        for name in ["dados", "casa"] {
            let e = own.delete(name).unwrap_err().to_string();
            assert!(e.contains("ficou como está"), "{e}");
            assert!(own.folder(name).is_err());
            assert_eq!(std::fs::read_to_string(r.join("treino").join(name).join("x")).unwrap(), "dela");
        }
        assert!(own.make("dados").is_err());
        for bad in ["", ".", "..", "a/b", "/tmp", "dados/", "a\nb"] {
            assert!(own.delete(bad).is_err() && own.make(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_copy_is_not_ours_and_a_moved_run_is() {
        let (_d, r) = root();
        let own = Own::begin(&r.join("treino")).unwrap();
        own.make("dados").unwrap().write(Path::new("x"), b"1", 0o600).unwrap();
        // the whole run copied, record and all; and the record alone put in a folder of hers
        assert!(std::process::Command::new("cp").args(["-a", "treino", "copia"]).current_dir(&r).status().unwrap().success());
        put(r.join("projeto/dados/x"));
        std::fs::copy(r.join("treino/dono"), r.join("projeto/dono")).unwrap();
        for theirs in ["copia", "projeto"] {
            assert!(Own::open(&r.join(theirs)).unwrap().is_none(), "{theirs}");
            assert!(matches!(Own::at(&r.join(theirs)), Err(OwnError::NotEmpty(_))), "{theirs}");
        }
        std::fs::rename(r.join("treino"), r.join("levada")).unwrap();
        // her folder moved into ours, over the name of ours
        std::fs::rename(r.join("levada/dados"), r.join("guardados")).unwrap();
        std::fs::rename(r.join("projeto/dados"), r.join("levada/dados")).unwrap();
        let moved = Own::open(&r.join("levada")).unwrap().unwrap();
        assert!(moved.delete("dados").is_err());
        assert!(r.join("levada/dados/x").exists());
        std::fs::rename(r.join("levada/dados"), r.join("projeto/dados")).unwrap();
        std::fs::rename(r.join("guardados"), r.join("levada/dados")).unwrap();
        moved.delete("dados").unwrap();
        assert!(!r.join("levada/dados").exists() && r.join("projeto/dados/x").exists());
    }

    /// Her folder takes the name in the instant between ours being made and being opened.
    #[test]
    fn a_folder_that_takes_the_name_of_one_just_made_is_not_ours() {
        let (_d, r) = root();
        for (case, full) in [("cheia", true), ("vazia", false)] {
            let at = r.join(case);
            std::fs::create_dir_all(at.join("dela")).unwrap();
            // only its age tells the empty one
            std::fs::set_permissions(at.join("dela"), std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
            if full {
                std::fs::write(at.join("dela/x"), "dela").unwrap();
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
            let id = Id::of(&at.join("dela").metadata().unwrap()).unwrap();
            let swap = |from: PathBuf, name: PathBuf, aside: PathBuf| {
                crate::output::meanwhile::set(move || {
                    std::fs::rename(&name, aside).unwrap();
                    std::fs::rename(from, name).unwrap();
                })
            };
            let own = Own::begin(&at.join("treino")).unwrap();
            let before = record(&own.here).unwrap();
            swap(at.join("dela"), at.join("treino/dados"), at.join("nossa"));
            let e = own.make("dados").unwrap_err().to_string();
            assert!(e.contains("ficou como está"), "{e}");
            assert_eq!(record(&own.here).unwrap(), before);
            assert!(own.delete("dados").is_err());
            // and the one whose proof is only in memory
            swap(at.join("treino/dados"), at.join("passa"), at.join("nossa-2"));
            assert!(Passing::new(&at, "passa").is_err());
            assert_eq!(Id::of(&at.join("passa").metadata().unwrap()).unwrap(), id, "{case}");
            assert_eq!(at.join("passa/x").exists(), full);
            assert!(at.join("nossa").is_dir() && at.join("nossa-2").is_dir());
        }
    }

    /// Hers takes the name of a link just placed beside her files.
    #[test]
    fn what_takes_the_name_of_a_link_just_placed_is_not_ours() {
        let (_d, r) = root();
        std::fs::create_dir(r.join("hub")).unwrap();
        put(r.join("dela"));
        symlink("dela", r.join("atalho dela")).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(100));
        let own = Own::begin(&r.join("treino")).unwrap();
        for hers in ["dela", "atalho dela"] {
            let before = record(&own.here).unwrap();
            let (from, name, aside) = (r.join(hers), r.join("hub/x"), r.join(format!("nosso {hers}")));
            crate::output::meanwhile::set(move || {
                std::fs::rename(&name, aside).unwrap();
                std::fs::rename(from, name).unwrap();
            });
            let hub = own.placing(&r.join("hub")).unwrap();
            let e = hub.link(Path::new("x"), Path::new("alvo")).unwrap_err().to_string();
            assert!(e.contains("ficou como está"), "{e}");
            assert_eq!(record(&own.here).unwrap(), before);
            hub.delete(Path::new("")).unwrap();
            assert!(r.join("hub/x").symlink_metadata().is_ok(), "{hers}");
            std::fs::rename(r.join("hub/x"), r.join(hers)).unwrap();
        }
    }

    /// Several openings of the app at once: what one deleted is not said to have stayed by another.
    #[test]
    fn deleting_the_same_at_once_leaves_nothing_to_say() {
        let (_d, r) = root();
        for round in 0..15 {
            let work = r.join(round.to_string());
            let own = Own::begin(&work).unwrap();
            let data = own.make("dados").unwrap();
            for i in 0..40 {
                data.sub(Path::new(&format!("{i}/a"))).unwrap().write(Path::new("x"), b"1", 0o600).unwrap();
            }
            for i in 0..6 {
                data.sub(Path::new(&(format!("fundo{i}/") + &"n/".repeat(60)))).unwrap();
            }
            let start = std::sync::Barrier::new(4);
            std::thread::scope(|s| {
                let one = || {
                    let own = Own::open(&work).unwrap().unwrap();
                    start.wait();
                    own.delete("dados").map_err(|e| e.to_string())
                };
                let all: Vec<_> = (0..4).map(|_| s.spawn(one)).collect();
                for t in all {
                    assert_eq!(t.join().unwrap(), Ok(()), "{round}");
                }
            });
            assert!(!work.join("dados").exists());
        }
    }

    #[test]
    fn a_disk_without_modes_is_refused_at_the_choice() {
        for (kind, major, keeps) in [
            (0xef53, 259, true),
            (0x9123_683e, 0, true),
            (0x0102_1994, 0, true),
            (0x6573_5546, 0, true),
            (0x6573_5546, 8, false),
            (0x7366_746e, 8, false),
            (0x5346_544e, 8, false),
            (0x2011_bab0, 8, false),
            (0x4d44, 259, false),
        ] {
            assert_eq!(keeps_modes(kind, major), keeps, "{kind:x} {major}");
        }
        assert_eq!(OwnError::NoModes.to_string(), "Este disco não guarda permissões de pastas (NTFS ou exFAT). Escolha uma pasta no disco do sistema.");
        // a real one, where the system starts from a FAT partition
        let mounts = std::fs::read_to_string("/proc/self/mounts").unwrap();
        if mounts.lines().any(|l| l.contains(" /boot/efi vfat ")) {
            assert!(matches!(disk(Path::new("/boot/efi")), Err(OwnError::NoModes)));
        } else {
            eprintln!("PULADO: sem partição FAT em /boot/efi");
        }
    }

    /// A disk of hers really mounted inside a folder of ours, where this user can mount one.
    #[test]
    fn a_disk_mounted_inside_is_left_alone() {
        struct Mounted(PathBuf);
        impl Drop for Mounted {
            fn drop(&mut self) {
                let _ = std::process::Command::new("fusermount3").arg("-u").arg(&self.0).status();
            }
        }
        let (_d, r) = root();
        put(r.join("dela/x"));
        let own = Own::begin(&r.join("treino")).unwrap();
        let home = own.make("casa").unwrap();
        home.sub(Path::new("a/m")).unwrap();
        home.write(Path::new("copia"), b"1", 0o600).unwrap();
        let m = r.join("treino/casa/a/m");
        let mounted = std::process::Command::new("timeout")
            .args(["20", "sshfs", "-o", "ssh_command=/bin/sh -c /usr/lib/openssh/sftp-server"])
            .arg(format!("local:{}", r.join("dela").display()))
            .arg(&m)
            .status();
        if !mounted.is_ok_and(|s| s.success()) {
            eprintln!("PULADO: este usuário não pode montar um disco aqui (sshfs)");
            return;
        }
        let guard = Mounted(m.clone());
        assert!(m.join("x").exists());
        // a disk that does not say when a folder was made is refused at the choice, with nothing written
        for at in ["nova", "nova/a"] {
            let e = free(&m.join(at));
            assert!(matches!(e, Err(OwnError::NoBirth(_))), "{e:?}");
        }
        assert_eq!(std::fs::read_dir(&m).unwrap().count(), 1);
        let e = own.delete("casa").unwrap_err().to_string();
        assert!(e.contains("a/m"), "{e}");
        assert!(r.join("dela/x").exists() && !r.join("treino/casa/copia").exists());
        drop(guard);
        own.delete("casa").unwrap();
        assert!(r.join("dela/x").exists() && !r.join("treino/casa").exists());
    }

    /// Two folders made in the same tick of the clock share the birth time: the inode tells them apart.
    #[test]
    fn one_born_with_ours_is_not_ours() {
        use std::os::unix::fs::MetadataExt;
        let (_d, r) = root();
        for (name, changed) in [("filha", "treino/dados"), ("propria", "treino")] {
            let here = r.join(name);
            let own = Own::begin(&here.join("treino")).unwrap();
            own.make("dados").unwrap().write(Path::new("x"), b"1", 0o600).unwrap();
            let ino = here.join(changed).metadata().unwrap().ino();
            let record = here.join("treino").join(RECORD);
            let text = std::fs::read_to_string(&record).unwrap();
            std::fs::write(&record, text.replace(&format!(" {ino} "), &format!(" {} ", ino + 1))).unwrap();
            let opened = Own::open(&here.join("treino")).unwrap();
            assert!(opened.is_none_or(|own| own.delete("dados").is_err()), "{name}");
            assert!(here.join("treino/dados/x").exists(), "{name}");
        }
    }

    #[test]
    fn a_link_is_neither_ours_nor_followed() {
        let (_d, r) = root();
        put(r.join("dela/dados/x"));
        let own = Own::begin(&r.join("treino")).unwrap();
        let out = own.make("saidas").unwrap();
        symlink(r.join("dela/dados"), r.join("treino/dados")).unwrap();
        symlink(r.join("dela"), r.join("treino/saidas/ligada")).unwrap();
        symlink(r.join("treino"), r.join("atalho")).unwrap();
        assert!(own.delete("dados").is_err());
        assert!(!matches!(Own::open(&r.join("atalho")), Ok(Some(_))));
        assert!(out.remove(Path::new("ligada/dados")).is_err());
        own.delete("saidas").unwrap();
        assert_eq!(std::fs::read_to_string(r.join("dela/dados/x")).unwrap(), "dela");
        assert!(r.join("treino/dados").symlink_metadata().unwrap().is_symlink());
    }

    /// A record the job's child left in its outputs, about itself and folders beside it, and one it made up.
    #[test]
    fn a_planted_record_gives_nothing_of_the_persons() {
        let (_d, r) = root();
        put(r.join("saidas/x/dados/y"));
        let id = Id::of(&std::fs::metadata(r.join("saidas/x")).unwrap()).unwrap();
        let plant = |about: Id, made: &str| std::fs::write(r.join("saidas/x/dono"), format!("{FIRST}\npasta {} {}\n{made}\n", about.ino, about.born_ns)).unwrap();
        plant(id, "criou 1 1 dados\ncriou 2 2 ../../dela");
        let own = Own::open(&r.join("saidas/x")).unwrap().unwrap();
        assert!(own.delete("dados").is_err() && own.delete("../../dela").is_err());
        plant(Id { ino: id.ino + 1, ..id }, "");
        assert!(Own::open(&r.join("saidas/x")).unwrap().is_none());
        // cut in the middle of a line, or not one at all
        for text in [format!("{FIRST}\npasta {} {}", id.ino, id.born_ns), "123 456".into(), String::new()] {
            std::fs::write(r.join("saidas/x/dono"), text).unwrap();
            assert!(Own::open(&r.join("saidas/x")).unwrap().is_none());
        }
        assert!(r.join("saidas/x/dados/y").exists());
    }

    #[test]
    fn a_job_starts_only_in_a_new_or_empty_folder() {
        let (_d, r) = root();
        std::fs::create_dir(r.join("vazia")).unwrap();
        put(r.join("cheia/x"));
        put(r.join("oculta/.x"));
        free(&r.join("vazia")).unwrap();
        Own::begin(&r.join("vazia")).unwrap();
        for full in ["vazia", "cheia", "oculta"] {
            assert!(matches!(free(&r.join(full)), Err(OwnError::NotEmpty(_))), "{full}");
            assert!(matches!(Own::begin(&r.join(full)), Err(OwnError::NotEmpty(_))), "{full}");
        }
        assert!(usable(&r.join("vazia")).is_ok() && usable(&r.join("cheia")).is_err());
        assert!(Own::at(&r.join("vazia")).unwrap().working());
        assert!(!r.join("cheia/dono").exists());
        assert!(free(&r.join("nova/a")).is_ok() && !r.join("nova").exists());
        // an empty one is not enough when it is more than a folder
        let is = |home: &str, data: &str| place(&r.join("a"), Some(&r.join(home)), Some(&r.join(data)));
        std::fs::create_dir(r.join("a")).unwrap();
        assert!(matches!(is("a", "z"), Err(OwnError::Home(_))) && matches!(is("a/b", "z"), Err(OwnError::Home(_))));
        assert!(matches!(is("z", "a"), Err(OwnError::Data(_))) && matches!(is("z", "a/b/c"), Err(OwnError::Data(_))));
        is("ab", "ab").unwrap();
        assert!(matches!(place(Path::new("/proc"), None, None), Err(OwnError::Mount(_))));
        assert!(matches!(place(Path::new("/"), None, None), Err(OwnError::Mount(_))));
    }

    /// Deep, with names the emptying uses, and with modes that close the folders to their own owner.
    #[test]
    fn what_a_hostile_child_left_goes_too() {
        use std::os::unix::fs::PermissionsExt;
        let (_d, r) = root();
        let own = Own::begin(&r.join("treino")).unwrap();
        let home = own.make("casa").unwrap();
        let mut deep = home.sub(Path::new("1")).unwrap();
        for _ in 0..3000 {
            deep = deep.sub(Path::new("1")).unwrap();
        }
        for n in ["2", "3", "4/5", "4/6"] {
            put(r.join("treino/casa").join(n).join("x"));
        }
        std::fs::set_permissions(r.join("treino/casa/4"), std::fs::Permissions::from_mode(0o000)).unwrap();
        std::fs::set_permissions(r.join("treino/casa"), std::fs::Permissions::from_mode(0o100)).unwrap();
        own.delete("casa").unwrap();
        assert!(!r.join("treino/casa").exists());
    }
}
