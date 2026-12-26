//! The one way this app reads, writes, moves and deletes in a folder an isolated process could write, now or in an
//! earlier run: run folders, exports, logs, states, results. The process inside may have left anything there, so
//! nothing is reached by a plain path: each step starts at the folder already open and goes down with `openat2` (no
//! link at any step, never out of the folder).
//!
//! Reading does not wait on a pipe, takes only a regular file, up to a size, and text comes without control characters.
//! Writing makes a new file under a temporary name and renames it over the old name: a link planted there is replaced,
//! never followed. In a folder that was only given to this app, not even a file gives way: what is there stays.
//!
//! Deleting is only for a folder this app proved it made ([`crate::own`]). Deleting a link deletes the link.
//!
//! `tests/leituras.rs` fails when a new raw read, write or delete appears in the code that handles runs.

use std::io::{self, Read, Seek, SeekFrom};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Configuration, metrics and states: none comes near this.
pub const TEXT_MAX: u64 = 4 << 20;
/// What JSON read back may hold: a value counts one and an object eight more, because that is how the memory goes (eight
/// bytes of `{"a":0}` take six hundred once read). Some tens of MiB at most.
const JSON_MAX: usize = 300_000;
/// Entries listed before the folder is refused.
const ENTRIES_MAX: usize = 20_000;

/// A folder written by an isolated process.
#[derive(Debug)]
pub struct Output {
    dir: std::fs::File,
    path: PathBuf,
    stand: Stand,
}

/// What this app may do to what is already in a folder. Only [`crate::own`] gives more than the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stand {
    /// Nothing: it is the person's as far as anyone knows.
    Given,
    /// Put a new file where an older one of its own was: the folder a job of ours works in.
    WorkedIn,
    /// Anything: this app made it, and what is in it came from this app or from a job it started.
    Made,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Dir,
    File,
    Link,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Relative to the folder.
    pub rel: PathBuf,
    pub kind: Kind,
}

/// `struct open_how` of `openat2`.
#[repr(C)]
struct OpenHow {
    flags: u64,
    mode: u64,
    resolve: u64,
}

const NO_MAGICLINKS: u64 = 0x02;
const NO_SYMLINKS: u64 = 0x04;
const BENEATH: u64 = 0x08;
/// Not into another disk mounted inside.
const NO_XDEV: u64 = 0x01;

/// Characters that can rewrite a terminal's screen or reorder what is read: control ones but tab and line feed, and
/// the invisible direction marks.
fn unsafe_to_show(c: char) -> bool {
    (c.is_control() && c != '\t' && c != '\n') || matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2069}' | '\u{feff}')
}

/// `s` safe to show. A carriage return (progress bars) becomes a new line; the other characters above disappear.
pub fn clean(s: &str) -> String {
    s.chars().map(|c| if c == '\r' { '\n' } else { c }).filter(|c| !unsafe_to_show(*c)).collect()
}

/// Reads JSON into memory no larger than [`JSON_MAX`] allows, with texts safe to show ([`clean`]) or, for what is only
/// compared, as they are.
struct Bounded<'a> {
    left: &'a std::cell::Cell<usize>,
    clean: bool,
}

impl Bounded<'_> {
    fn take<E: de::Error>(&self, n: usize) -> Result<(), E> {
        self.left.set(self.left.get().checked_sub(n).ok_or_else(|| E::custom("tem itens demais"))?);
        Ok(())
    }

    fn text(&self, s: &str) -> String {
        if self.clean { clean(s) } else { s.to_owned() }
    }
}

impl<'de> DeserializeSeed<'de> for &Bounded<'_> {
    type Value = Value;

    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        self.take(1)?;
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for &Bounded<'_> {
    type Value = Value;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("JSON")
    }
    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(self.text(v).into())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<Value, A::Error> {
        let mut out = Vec::new();
        while let Some(v) = s.next_element_seed(self)? {
            out.push(v);
        }
        Ok(out.into())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Value, A::Error> {
        self.take(8)?;
        let mut out = serde_json::Map::new();
        while let Some(k) = m.next_key::<String>()? {
            out.insert(self.text(&k), m.next_value_seed(self)?);
        }
        Ok(out.into())
    }
}

/// Only the fields `.0` of an object; the rest goes by without being kept.
struct Fields<'a>(&'a [&'a str], Bounded<'a>);

impl<'de> Visitor<'de> for Fields<'_> {
    type Value = Value;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("um objeto")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Value, A::Error> {
        let mut out = serde_json::Map::new();
        while let Some(k) = m.next_key::<String>()? {
            if self.0.contains(&k.as_str()) {
                out.insert(k, m.next_value_seed(&self.1)?);
            } else {
                m.next_value::<IgnoredAny>()?;
            }
        }
        Ok(out.into())
    }
}

/// JSON somebody else wrote, as it is, when what it holds is within [`JSON_MAX`].
pub fn bounded(bytes: &[u8]) -> io::Result<Value> {
    read_json(bytes, None, false)
}

fn read_json(from: impl Read, fields: Option<&[&str]>, clean: bool) -> io::Result<Value> {
    let left = std::cell::Cell::new(JSON_MAX);
    let seed = Bounded { left: &left, clean };
    let mut d = serde_json::Deserializer::from_reader(io::BufReader::new(from));
    let v = match fields {
        Some(f) => serde::Deserializer::deserialize_map(&mut d, Fields(f, seed)),
        None => (&seed).deserialize(&mut d),
    };
    v.and_then(|v| d.end().map(|_| v)).map_err(|e| refused(e.to_string()))
}

fn refused(why: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.into())
}

fn cstring(s: &std::ffi::OsStr) -> io::Result<std::ffi::CString> {
    std::ffi::CString::new(s.as_bytes()).map_err(|_| refused("nome inválido"))
}

/// Opens `name` inside `dir`, without any link and never out of it.
fn openat2(dir: &std::fs::File, name: &std::ffi::CStr, flags: i32, mode: u32) -> io::Result<std::fs::File> {
    open_how(dir, name, flags, mode, 0)
}

fn open_how(dir: &std::fs::File, name: &std::ffi::CStr, flags: i32, mode: u32, resolve: u64) -> io::Result<std::fs::File> {
    let how = OpenHow { flags: (flags | libc::O_CLOEXEC) as u64, mode: mode.into(), resolve: resolve | BENEATH | NO_SYMLINKS | NO_MAGICLINKS };
    for _ in 0..16 {
        // SAFETY: openat2 on a folder open here, a valid C string and a struct of the size given
        let fd = unsafe { libc::syscall(libc::SYS_openat2, dir.as_raw_fd(), name.as_ptr(), &how as *const OpenHow, size_of::<OpenHow>()) };
        if fd >= 0 {
            // SAFETY: a new descriptor, owned from here on
            return Ok(unsafe { std::fs::File::from_raw_fd(fd as i32) });
        }
        let e = io::Error::last_os_error();
        match e.raw_os_error() {
            // the kernel could not be sure nothing moved meanwhile: ask again
            Some(libc::EAGAIN) => continue,
            Some(libc::ELOOP) => return Err(refused("passa por um atalho")),
            Some(libc::EXDEV) => return Err(refused("sai da pasta")),
            _ => return Err(e),
        }
    }
    Err(refused("a pasta muda enquanto é lida"))
}

/// Makes a folder; one that is there is fine (what it is, the next open tells).
fn mkdirat(dir: &std::fs::File, name: &std::ffi::CStr, mode: u32) -> io::Result<()> {
    // SAFETY: a folder open here and a valid C string
    if unsafe { libc::mkdirat(dir.as_raw_fd(), name.as_ptr(), mode) } == 0 {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    if e.kind() == io::ErrorKind::AlreadyExists { Ok(()) } else { Err(e) }
}

/// The clock that dates a folder moves in steps of up to 10 ms, as do the dates of some disks: one made now may look this
/// much older.
const CLOCK_STEP: std::time::Duration = std::time::Duration::from_millis(20);

/// Whether the folder open at `dir` can be the one this app just made: empty, born after `since`, of the user `me` and
/// with the mode it was made with. The error: it is another, and nothing may be written down or deleted.
fn made_now(dir: &std::fs::File, since: std::time::SystemTime, me: u32) -> io::Result<()> {
    let m = dir.metadata()?;
    let born = m.created().map_err(|e| io::Error::new(e.kind(), "o disco não diz quando uma pasta foi criada, e sem isso não dá para saber se é do Kalango Train"))?;
    let ours = born >= since && m.uid() == me && m.mode() & 0o777 == 0o700;
    if ours && std::fs::read_dir(format!("/proc/self/fd/{}", dir.as_raw_fd()))?.next().is_none() {
        return Ok(());
    }
    Err(refused("a pasta que ficou com este nome não é a que o Kalango Train acabou de criar: ficou como está"))
}

/// What a test does between a folder being made and being opened.
#[cfg(test)]
pub(crate) mod meanwhile {
    type Act = Box<dyn FnOnce()>;
    thread_local!(static DO: std::cell::RefCell<Option<Act>> = const { std::cell::RefCell::new(None) });

    pub(crate) fn set(f: impl FnOnce() + 'static) {
        DO.with(|d| *d.borrow_mut() = Some(Box::new(f)));
    }

    pub(super) fn run() {
        if let Some(f) = DO.with(|d| d.borrow_mut().take()) {
            f();
        }
    }
}

/// Whether `name` is still of the file or folder `was`, and of no other.
fn still(dir: &std::fs::File, name: &std::ffi::CStr, was: &std::fs::Metadata) -> bool {
    let now = openat2(dir, name, libc::O_PATH | libc::O_NOFOLLOW, 0).and_then(|f| f.metadata());
    now.is_ok_and(|now| (now.dev(), now.ino()) == (was.dev(), was.ino()))
}

fn rename(from: &std::fs::File, old: &std::ffi::CStr, to: &std::fs::File, new: &std::ffi::CStr) -> io::Result<()> {
    // SAFETY: folders open here and valid C strings
    match unsafe { libc::renameat(from.as_raw_fd(), old.as_ptr(), to.as_raw_fd(), new.as_ptr()) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

type Rename = fn(&std::fs::File, &std::ffi::CStr, &std::fs::File, &std::ffi::CStr) -> io::Result<()>;

/// [`rename`] that replaces nothing.
fn rename_new(from: &std::fs::File, old: &std::ffi::CStr, to: &std::fs::File, new: &std::ffi::CStr) -> io::Result<()> {
    // SAFETY: folders open here and valid C strings
    if unsafe { libc::renameat2(from.as_raw_fd(), old.as_ptr(), to.as_raw_fd(), new.as_ptr(), libc::RENAME_NOREPLACE) } == 0 {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    if e.raw_os_error() != Some(libc::EINVAL) {
        return Err(e);
    }
    // a disk that cannot do it in one step
    match openat2(to, new, libc::O_PATH | libc::O_NOFOLLOW, 0) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => rename(from, old, to, new),
        Err(e) => Err(e),
        Ok(_) => Err(io::Error::from_raw_os_error(libc::EEXIST)),
    }
}

fn unlink(dir: &std::fs::File, name: &std::ffi::CStr, flags: i32) -> io::Result<()> {
    // SAFETY: a folder open here and a valid C string
    match unsafe { libc::unlinkat(dir.as_raw_fd(), name.as_ptr(), flags) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

/// Gives this user back what the mode of a folder refuses, and opens it. `d` is open only as a place (`O_PATH`). Not for
/// a file: it could be another name of one that is hers.
fn open_up(d: &std::fs::File) -> io::Result<std::fs::File> {
    use std::os::unix::fs::PermissionsExt;
    let mode = d.metadata()?.permissions().mode();
    if mode & 0o700 != 0o700 {
        // by the descriptor, which is of a folder whatever the name is now
        std::fs::set_permissions(format!("/proc/self/fd/{}", d.as_raw_fd()), std::fs::Permissions::from_mode(mode & 0o7777 | 0o700))?;
    }
    openat2(d, c".", libc::O_RDONLY | libc::O_DIRECTORY, 0)
}

/// The folder `name`, only as a place: no link, and not where another disk is mounted.
fn place(dir: &std::fs::File, name: &std::ffi::CStr) -> io::Result<std::fs::File> {
    // a test cannot mount: this name is what another disk mounted there answers
    #[cfg(test)]
    if name == c"montada" {
        return Err(io::Error::from_raw_os_error(libc::EXDEV));
    }
    open_how(dir, name, libc::O_PATH | libc::O_DIRECTORY, 0, NO_XDEV)
}

/// How deep a folder is emptied where it is, with two descriptors a level.
const DEEP: usize = 32;

/// Deletes everything in a folder this app made. What cannot be deleted does not keep the rest: the error says what stayed.
fn empty(top: &std::fs::File) -> io::Result<()> {
    let mut left = Left::default();
    empty_at(top, top, Path::new(""), 0, &mut 1, &mut left);
    if left.count == 0 {
        return Ok(());
    }
    let more = if left.count > left.said.len() { format!(" e mais {}", left.count - left.said.len()) } else { String::new() };
    Err(io::Error::other(format!("ficou {}{more}", left.said.join("; "))))
}

/// What stayed, the first few by name.
#[derive(Default)]
struct Left {
    said: Vec<String>,
    count: usize,
}

impl Left {
    fn add(&mut self, rel: &Path, e: &io::Error) {
        self.count += 1;
        if self.said.len() < 5 {
            self.said.push(format!("{} ({e})", clean(&rel.display().to_string())));
        }
    }
}

/// A folder below [`DEEP`] comes to the top before it is looked into, so however deep a run nested this takes a bounded
/// number of descriptors and stack.
fn empty_at(top: &std::fs::File, dir: &std::fs::File, rel: &Path, depth: usize, next: &mut u64, left: &mut Left) {
    // tried once and still there
    let mut stuck = std::collections::HashSet::new();
    // a listing may miss what comes or goes while it is read: again until one finds nothing new
    loop {
        let mut found = false;
        let names = match std::fs::read_dir(format!("/proc/self/fd/{}", dir.as_raw_fd())) {
            Ok(names) => names,
            // another opening of the app deletes the same: what is gone did not stay
            Err(e) if e.kind() == io::ErrorKind::NotFound => return,
            Err(e) => return left.add(rel, &e),
        };
        for e in names {
            let name = match e {
                Ok(e) => e.file_name(),
                Err(e) => return left.add(rel, &e),
            };
            if stuck.contains(&name) {
                continue;
            }
            found = true;
            let at = rel.join(&name);
            let before = left.count;
            if let Err(e) = delete_at(top, dir, &name, &at, depth, next, left) {
                // a folder that is not empty because of something inside: that was said
                if left.count == before && e.kind() != io::ErrorKind::NotFound {
                    left.add(&at, &e);
                }
                stuck.insert(name);
            }
        }
        if !found {
            return;
        }
    }
}

fn delete_at(top: &std::fs::File, dir: &std::fs::File, name: &std::ffi::OsStr, at: &Path, depth: usize, next: &mut u64, left: &mut Left) -> io::Result<()> {
    let name = cstring(name)?;
    match unlink(dir, &name, 0) {
        Err(e) if e.raw_os_error() == Some(libc::EISDIR) => {}
        done => return done,
    }
    // its own mode could refuse the move too (".." changes inside it)
    let sub = open_up(&place(dir, &name)?)?;
    if depth < DEEP {
        empty_at(top, &sub, at, depth + 1, next, left);
        return unlink(dir, &name, libc::AT_REMOVEDIR);
    }
    loop {
        let to = cstring(format!(".apagar-{next}").as_ref())?;
        *next += 1;
        match rename_new(dir, &name, top, &to) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            done => return done,
        }
    }
}

/// A link that belongs to root.
fn is_system_link(dir: &std::fs::File, name: &std::ffi::CStr) -> bool {
    // SAFETY: fstatat on a folder open here into a zeroed buffer
    unsafe {
        let mut st: libc::stat = std::mem::zeroed();
        libc::fstatat(dir.as_raw_fd(), name.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW) == 0
            && st.st_mode & libc::S_IFMT == libc::S_IFLNK
            && st.st_uid == 0
    }
}

/// For a file whose folder was given: that folder, open, and the file's name.
pub fn split(file: &Path) -> io::Result<(Output, &Path)> {
    let name = file.file_name().ok_or_else(|| refused("sem nome de arquivo"))?;
    let dir = file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    Ok((Output::open(dir)?, Path::new(name)))
}

impl Output {
    /// `path` is a folder this app made or was given; it cannot itself be a link.
    pub fn open(path: &Path) -> io::Result<Output> {
        let dir = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW).open(path)?;
        Ok(Output { dir, path: path.to_path_buf(), stand: Stand::Given })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The folder `path`, made if it is not there, to be written by this app. A link on the way is followed only if it is
    /// the system's (root's): one of this user's could have been planted by a run. [`Output::path`] is the real path.
    pub fn make(path: &Path) -> io::Result<Output> {
        let path = std::path::absolute(path)?;
        let mut dir = std::fs::File::open("/")?;
        for part in path.components().skip(1) {
            let std::path::Component::Normal(name) = part else { return Err(refused("o caminho tem \"..\"")) };
            let c = cstring(name)?;
            let open = |d: &std::fs::File| openat2(d, &c, libc::O_PATH | libc::O_DIRECTORY, 0);
            let mut next = open(&dir);
            if next.as_ref().is_err_and(|e| e.kind() == io::ErrorKind::NotFound) {
                mkdirat(&dir, &c, 0o755)?;
                next = open(&dir);
            }
            dir = match next {
                Err(_) if is_system_link(&dir, &c) => {
                    // SAFETY: openat on a folder open here and a valid C string; the descriptor is new and owned
                    unsafe {
                        let fd = libc::openat(dir.as_raw_fd(), c.as_ptr(), libc::O_PATH | libc::O_DIRECTORY | libc::O_CLOEXEC);
                        if fd < 0 {
                            return Err(io::Error::last_os_error());
                        }
                        std::fs::File::from_raw_fd(fd)
                    }
                }
                next => next.map_err(|e| io::Error::new(e.kind(), format!("{e}, em {}; use o caminho de verdade", name.to_string_lossy())))?,
            };
        }
        let dir = openat2(&dir, c".", libc::O_RDONLY | libc::O_DIRECTORY, 0)?;
        let path = std::fs::read_link(format!("/proc/self/fd/{}", dir.as_raw_fd()))?;
        Ok(Output { dir, path, stand: Stand::Given })
    }

    /// For [`crate::own`], after the proof.
    pub(crate) fn worked_in(self) -> Output {
        Output { stand: Stand::WorkedIn, ..self }
    }

    /// For [`crate::own`], after the proof.
    pub(crate) fn made_here(self) -> Output {
        Output { stand: Stand::Made, ..self }
    }

    /// What was made is made all the way down; of a folder we only work in, what is inside must be proved.
    fn inside(&self) -> Stand {
        if self.stand == Stand::Made { Stand::Made } else { Stand::Given }
    }

    /// Of the folder that is open, wherever its path leads now.
    pub(crate) fn itself(&self) -> io::Result<std::fs::Metadata> {
        self.dir.metadata()
    }

    /// The folder `name` in this one, open only as a place: to be looked at before anything is done to it. `None`: there
    /// is nothing with the name. A link, a file or another disk mounted there is an error.
    pub(crate) fn place(&self, name: &Path) -> io::Result<Option<std::fs::File>> {
        match place(&self.dir, &cstring(name.as_os_str())?) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            other => other.map(Some),
        }
    }

    /// That folder, opened whatever its mode. Only once it is known to be ours.
    pub(crate) fn enter(&self, name: &Path, at: &std::fs::File) -> io::Result<Output> {
        Ok(Output { dir: open_up(at)?, path: self.path.join(name), stand: Stand::Made })
    }

    /// The folder `name`, made now for this user only: a name that is taken is an error. The system makes a folder and
    /// opens it in two steps, by name; a folder that took the name between them is refused ([`made_now`]) and left alone.
    pub fn new_dir(&self, name: &Path) -> io::Result<Output> {
        let c = cstring(name.as_os_str())?;
        let since = std::time::SystemTime::now() - CLOCK_STEP;
        // SAFETY: a folder open here and a valid C string
        if unsafe { libc::mkdirat(self.dir.as_raw_fd(), c.as_ptr(), 0o700) } != 0 {
            let e = io::Error::last_os_error();
            return Err(if e.kind() == io::ErrorKind::AlreadyExists { io::Error::new(e.kind(), format!("{} já existe", self.path.join(name).display())) } else { e });
        }
        #[cfg(test)]
        meanwhile::run();
        let dir = openat2(&self.dir, &c, libc::O_RDONLY | libc::O_DIRECTORY, 0)?;
        let path = self.path.join(name);
        // SAFETY: only reads this process's user
        made_now(&dir, since, unsafe { libc::geteuid() }).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        Ok(Output { dir, path, stand: self.inside() })
    }

    fn at(&self, rel: &Path, flags: i32) -> io::Result<std::fs::File> {
        let name = if rel.as_os_str().is_empty() { Path::new(".") } else { rel };
        openat2(&self.dir, &cstring(name.as_os_str())?, flags | libc::O_NONBLOCK, 0)
    }

    /// The folder that holds `rel`, open, and the last name of `rel`.
    fn parent(&self, rel: &Path) -> io::Result<(std::fs::File, std::ffi::CString)> {
        let name = rel.file_name().ok_or_else(|| refused("sem nome de arquivo"))?;
        let dir = self.at(rel.parent().unwrap_or(Path::new("")), libc::O_RDONLY | libc::O_DIRECTORY)?;
        Ok((dir, cstring(name)?))
    }

    /// A folder inside this one, made (for this user only) where it is missing.
    pub fn sub(&self, rel: &Path) -> io::Result<Output> {
        let mut dir = self.dir.try_clone()?;
        for part in rel.components() {
            let std::path::Component::Normal(name) = part else { return Err(refused("sai da pasta")) };
            let c = cstring(name)?;
            mkdirat(&dir, &c, 0o700)?;
            dir = openat2(&dir, &c, libc::O_RDONLY | libc::O_DIRECTORY, 0)?;
        }
        Ok(Output { dir, path: self.path.join(rel), stand: self.inside() })
    }

    /// A folder that is inside this one already.
    pub fn dir(&self, rel: &Path) -> io::Result<Output> {
        Ok(Output { dir: self.at(rel, libc::O_RDONLY | libc::O_DIRECTORY)?, path: self.path.join(rel), stand: self.inside() })
    }

    /// Bytes this user can still write on the disk of this folder.
    pub fn free_bytes(&self) -> io::Result<u64> {
        // SAFETY: fstatvfs on a folder open here into a zeroed buffer
        unsafe {
            let mut st: libc::statvfs = std::mem::zeroed();
            match libc::fstatvfs(self.dir.as_raw_fd(), &mut st) {
                0 => Ok(st.f_bavail * st.f_frsize),
                _ => Err(io::Error::last_os_error()),
            }
        }
    }

    fn only_made(&self) -> io::Result<()> {
        if self.stand == Stand::Made { Ok(()) } else { Err(refused("não se apaga nada numa pasta que o Kalango Train não provou ter criado")) }
    }

    /// Deletes a file, a link or a folder with everything in it. Nothing there is fine. Refused in a folder that is not
    /// proved to be one this app made.
    pub fn remove(&self, rel: &Path) -> io::Result<()> {
        self.only_made()?;
        let gone = |e: io::Error| if e.kind() == io::ErrorKind::NotFound { Ok(()) } else { Err(e) };
        let (dir, name) = match self.parent(rel) {
            Ok(p) => p,
            Err(e) => return gone(e),
        };
        let done = match unlink(&dir, &name, 0) {
            Err(e) if e.raw_os_error() == Some(libc::EISDIR) => {
                place(&dir, &name).and_then(|d| open_up(&d)).and_then(|d| empty(&d)).and_then(|_| unlink(&dir, &name, libc::AT_REMOVEDIR))
            }
            done => done,
        };
        done.or_else(gone).map_err(|e| io::Error::new(e.kind(), format!("{} não foi apagada: {e}", rel.display())))
    }

    /// Deletes everything in this folder, with the same condition.
    pub(crate) fn clear(&self) -> io::Result<()> {
        self.only_made()?;
        empty(&self.dir)
    }

    /// Deletes the folder `name`, which is empty or stays.
    pub(crate) fn remove_empty_dir(&self, name: &Path) -> io::Result<()> {
        unlink(&self.dir, &cstring(name.as_os_str())?, libc::AT_REMOVEDIR)
    }

    /// What has the name `rel`, a link included.
    pub fn kind(&self, rel: &Path) -> io::Result<Option<Kind>> {
        let (dir, name) = self.parent(rel)?;
        let t = match openat2(&dir, &name, libc::O_PATH | libc::O_NOFOLLOW, 0) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            f => f?.metadata()?.file_type(),
        };
        Ok(Some(kind_of(t)))
    }

    /// Of what has the name `rel`, a link itself included.
    pub(crate) fn seen(&self, rel: &Path) -> io::Result<Option<std::fs::Metadata>> {
        if rel.as_os_str().is_empty() {
            return self.itself().map(Some);
        }
        let at = self.parent(rel).and_then(|(dir, name)| openat2(&dir, &name, libc::O_PATH | libc::O_NOFOLLOW, 0));
        match at {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            f => f?.metadata().map(Some),
        }
    }

    /// Where the link `rel` points, as it is written.
    pub(crate) fn target(&self, rel: &Path) -> io::Result<PathBuf> {
        use std::os::unix::ffi::OsStringExt;
        let (dir, name) = self.parent(rel)?;
        let mut buf = vec![0u8; libc::PATH_MAX as usize];
        // SAFETY: a folder open here, a valid C string and a buffer of the size given
        let n = unsafe { libc::readlinkat(dir.as_raw_fd(), name.as_ptr(), buf.as_mut_ptr().cast(), buf.len()) };
        if n < 0 {
            return Err(io::Error::last_os_error());
        }
        buf.truncate(n as usize);
        Ok(std::ffi::OsString::from_vec(buf).into())
    }

    /// Takes `rel` to `name` in `to`, where there must be nothing.
    pub(crate) fn give(&self, rel: &Path, to: &Output, name: &Path) -> io::Result<()> {
        let ((from, old), (dir, new)) = (self.parent(rel)?, to.parent(name)?);
        rename_new(&from, &old, &dir, &new)
    }

    /// Deletes one file, link or empty folder. Only for `own`, which proved it.
    pub(crate) fn drop_one(&self, rel: &Path, folder: bool) -> io::Result<()> {
        let (dir, name) = self.parent(rel)?;
        unlink(&dir, &name, if folder { libc::AT_REMOVEDIR } else { 0 })
    }

    /// The socket `rel`, which the caller saw appear: for [`Output::unmake`].
    pub fn made(&self, rel: &Path) -> io::Result<Made> {
        use std::os::unix::fs::FileTypeExt;
        // (a socket cannot be opened to be read: only looked at)
        let m = self.seen(rel)?.ok_or(io::ErrorKind::NotFound)?;
        if !m.file_type().is_socket() {
            return Err(refused("não é um soquete"));
        }
        Ok(Made { rel: rel.to_path_buf(), id: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()) })
    }

    /// Deletes that socket. Another thing with the name stays.
    pub fn unmake(&self, was: &Made) -> io::Result<()> {
        if self.made(&was.rel)?.id != was.id {
            return Err(refused("não é o mesmo soquete"));
        }
        let (dir, name) = self.parent(&was.rel)?;
        unlink(&dir, &name, 0)
    }

    /// A new file at `rel`, where there must be nothing, written from the start.
    pub(crate) fn start_file(&self, rel: &Path, mode: u32) -> io::Result<std::fs::File> {
        let (dir, name) = self.parent(rel)?;
        openat2(&dir, &name, libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL, mode)
    }

    /// The regular file `rel`, to write after what it has.
    pub(crate) fn append(&self, rel: &Path) -> io::Result<std::fs::File> {
        let f = self.at(rel, libc::O_WRONLY | libc::O_APPEND)?;
        if f.metadata()?.is_file() { Ok(f) } else { Err(refused("não é um arquivo comum")) }
    }

    /// A new file that takes the name `rel` once `fill` has written it. Returned open for writing. An older file gives
    /// way only where this app works ([`Stand`]).
    fn fill(&self, rel: &Path, mode: u32, fill: impl FnOnce(&mut std::fs::File) -> io::Result<()>) -> io::Result<std::fs::File> {
        self.put(rel, mode, if self.stand == Stand::Given { rename_new } else { rename }, fill)
    }

    fn put(&self, rel: &Path, mode: u32, into: Rename, fill: impl FnOnce(&mut std::fs::File) -> io::Result<()>) -> io::Result<std::fs::File> {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let n = COUNT.fetch_add(1, Relaxed);
        let (dir, name) = self.parent(rel)?;
        let tmp = cstring(format!(".novo-{}-{n}", std::process::id()).as_ref())?;
        let mut f = openat2(&dir, &tmp, libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL, mode)?;
        let was = f.metadata()?;
        let done = fill(&mut f).and_then(|_| if still(&dir, &tmp, &was) { into(&dir, &tmp, &dir, &name) } else { Err(refused("foi trocado enquanto era escrito")) });
        if let Err(e) = done {
            if still(&dir, &tmp, &was) {
                let _ = unlink(&dir, &tmp, 0);
            }
            return Err(if e.kind() == io::ErrorKind::AlreadyExists { taken(&self.path.join(rel)) } else { e });
        }
        Ok(f)
    }

    /// Writes a whole file: a reader never sees half of it.
    pub fn write(&self, rel: &Path, bytes: &[u8], mode: u32) -> io::Result<()> {
        use std::io::Write;
        self.fill(rel, mode, |f| f.write_all(bytes).and_then(|_| f.sync_all())).map(drop)
    }

    /// A new, empty file to be written as things happen (a log, a copy).
    pub fn create(&self, rel: &Path, mode: u32) -> io::Result<std::fs::File> {
        self.fill(rel, mode, |_| Ok(()))
    }

    /// A link to `target` at `rel`, where there is nothing.
    pub fn link(&self, rel: &Path, target: &Path) -> io::Result<()> {
        let (dir, name) = self.parent(rel)?;
        let target = cstring(target.as_os_str())?;
        // SAFETY: a folder open here and valid C strings
        match unsafe { libc::symlinkat(target.as_ptr(), dir.as_raw_fd(), name.as_ptr()) } {
            0 => Ok(()),
            _ => Err(io::Error::last_os_error()),
        }
    }

    /// [`Output::link`], and what was made. The system gives no hold on a link it makes: what has the name right after is
    /// taken for it only if it is a link, of this user and as new as the call, and is the error otherwise.
    pub(crate) fn new_link(&self, rel: &Path, target: &Path) -> io::Result<std::fs::Metadata> {
        let since = std::time::SystemTime::now() - CLOCK_STEP;
        self.link(rel, target)?;
        #[cfg(test)]
        meanwhile::run();
        // SAFETY: only reads this process's user
        let me = unsafe { libc::geteuid() };
        let ours = |m: &std::fs::Metadata| m.is_symlink() && m.uid() == me && m.created().is_ok_and(|b| b >= since);
        self.seen(rel)?.filter(ours).ok_or_else(|| refused(format!("{} não é o atalho que o Kalango Train acabou de criar: ficou como está", self.path.join(rel).display())))
    }

    /// A regular file of at most `max` bytes, open for reading.
    pub fn file(&self, rel: &Path, max: u64) -> io::Result<std::fs::File> {
        let f = self.at(rel, libc::O_RDONLY)?;
        let m = f.metadata()?;
        if !m.is_file() {
            return Err(refused("não é um arquivo comum"));
        }
        if m.len() > max {
            return Err(refused(format!("tem {} bytes, mais que os {max} aceitos", m.len())));
        }
        Ok(f)
    }

    pub fn bytes(&self, rel: &Path, max: u64) -> io::Result<Vec<u8>> {
        let mut v = Vec::new();
        // the size again while reading: the file may have grown since
        self.file(rel, max)?.take(max + 1).read_to_end(&mut v)?;
        if v.len() as u64 > max {
            return Err(refused("cresceu enquanto era lido"));
        }
        Ok(v)
    }

    /// The last `max` bytes as text, safe to show ([`clean`]).
    pub fn tail(&self, rel: &Path, max: u64) -> io::Result<String> {
        let mut f = self.file(rel, u64::MAX)?;
        let len = f.metadata()?.len();
        f.seek(SeekFrom::Start(len.saturating_sub(max)))?;
        let mut v = Vec::new();
        f.take(max).read_to_end(&mut v)?;
        Ok(clean(&String::from_utf8_lossy(&v)))
    }

    /// JSON whose texts are safe to show ([`clean`]), of at most `max` bytes and [`JSON_MAX`] values.
    pub fn json(&self, rel: &Path, max: u64) -> io::Result<Value> {
        read_json(self.file(rel, max)?.take(max), None, true)
    }

    /// The fields `fields` of the object in a file: [`Output::json`] without keeping the rest.
    pub fn json_fields(&self, rel: &Path, max: u64, fields: &[&str]) -> io::Result<Value> {
        read_json(self.file(rel, max)?.take(max), Some(fields), true)
    }

    /// Everything in the folder down to `depth` levels, sorted, without entering links. A name that cannot be shown
    /// refuses the folder: no tool this app runs makes one.
    pub fn list(&self, depth: usize) -> io::Result<Vec<Entry>> {
        let mut out = Vec::new();
        let mut todo = vec![(PathBuf::new(), depth)];
        while let Some((rel, left)) = todo.pop() {
            if left == 0 {
                continue;
            }
            let dir = self.at(&rel, libc::O_RDONLY | libc::O_DIRECTORY)?;
            // by the descriptor: the folder that was opened, wherever its name leads now
            for e in std::fs::read_dir(format!("/proc/self/fd/{}", dir.as_raw_fd()))? {
                let e = e?;
                if e.file_name().to_str().is_none_or(|n| n.contains('\n') || n.contains('\t') || n.chars().any(unsafe_to_show)) {
                    return Err(refused("tem um nome de arquivo que não pode ser mostrado"));
                }
                let kind = kind_of(e.file_type()?);
                let rel = rel.join(e.file_name());
                if kind == Kind::Dir {
                    todo.push((rel.clone(), left - 1));
                }
                out.push(Entry { rel, kind });
                if out.len() > ENTRIES_MAX {
                    return Err(refused("tem arquivos demais"));
                }
            }
        }
        out.sort_by(|a, b| a.rel.cmp(&b.rel));
        Ok(out)
    }

    /// Metadata of a file or folder, from the opened entry.
    pub fn metadata(&self, rel: &Path) -> io::Result<std::fs::Metadata> {
        self.at(rel, libc::O_RDONLY)?.metadata()
    }

    pub fn sha256(&self, rel: &Path) -> io::Result<String> {
        hash(&mut self.file(rel, u64::MAX)?)
    }

    /// The SHA-256 of a file, reading no more than `left` bytes, which goes down by what was read, and only while
    /// `go_on` says so: for files somebody else may still be writing.
    pub fn sha256_within(&self, rel: &Path, left: &mut u64, go_on: &dyn Fn() -> bool) -> io::Result<String> {
        let mut f = self.file(rel, *left)?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            if !go_on() {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let n = f.read(&mut buf)?;
            if n == 0 {
                return Ok(crate::consent::hex(&h.finalize()));
            }
            *left = left.checked_sub(n as u64).ok_or_else(|| refused("cresceu enquanto era lido"))?;
            h.update(&buf[..n]);
        }
    }

    /// Copies a file to `to_rel` in `to` and returns the SHA-256 of the bytes that were written there: no more than
    /// `left`, which goes down by them.
    pub fn copy(&self, rel: &Path, to: &Output, to_rel: &Path, left: &mut u64) -> io::Result<String> {
        use std::io::Write;
        let mut from = self.file(rel, *left)?;
        let mut h = Sha256::new();
        to.fill(to_rel, 0o600, |f| {
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = from.read(&mut buf)?;
                if n == 0 {
                    return f.sync_all();
                }
                *left = left.checked_sub(n as u64).ok_or_else(|| refused("cresceu enquanto era lido"))?;
                h.update(&buf[..n]);
                f.write_all(&buf[..n])?;
            }
        })?;
        Ok(crate::consent::hex(&h.finalize()))
    }

    /// Opens a file to be taken out of the folder: what is hashed is what is moved.
    pub fn hold(&self, rel: &Path) -> io::Result<Held<'_>> {
        Ok(Held { file: self.file(rel, u64::MAX)?, rel: rel.to_path_buf(), from: self })
    }
}

fn hash(f: &mut std::fs::File) -> io::Result<String> {
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    f.seek(SeekFrom::Start(0))?;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(crate::consent::hex(&h.finalize()));
        }
        h.update(&buf[..n]);
    }
}

/// A socket a program started by this app made.
#[derive(Debug)]
pub struct Made {
    rel: PathBuf,
    id: (u64, u64, i64, i64),
}

fn kind_of(t: std::fs::FileType) -> Kind {
    match () {
        _ if t.is_symlink() => Kind::Link,
        _ if t.is_dir() => Kind::Dir,
        _ if t.is_file() => Kind::File,
        _ => Kind::Other,
    }
}

fn taken(p: &Path) -> io::Error {
    io::Error::new(io::ErrorKind::AlreadyExists, format!("{} já existe, e não é trocado", p.display()))
}

/// A file of an [`Output`], open.
pub struct Held<'a> {
    file: std::fs::File,
    rel: PathBuf,
    from: &'a Output,
}

impl Held<'_> {
    pub fn sha256(&mut self) -> io::Result<String> {
        hash(&mut self.file)
    }

    /// Copies the file to `rel` in `to`, where there must be nothing, and returns its size. The file stays.
    pub fn copy_to(&mut self, to: &Output, rel: &Path) -> io::Result<u64> {
        self.file.seek(SeekFrom::Start(0))?;
        let made = to.put(rel, 0o600, rename_new, |f| io::copy(&mut self.file, f).and_then(|_| f.sync_all()))?;
        Ok(made.metadata()?.len())
    }

    /// Moves the file to `rel` in `to` (a copy when it is on another disk), where there must be nothing, and returns its
    /// size. Fails when what arrived is not the file that was opened.
    pub fn move_to(mut self, to: &Output, rel: &Path) -> io::Result<u64> {
        let (from, old) = self.from.parent(&self.rel)?;
        let (dir, new) = to.parent(rel)?;
        // whether a name is still of the file that was opened, and of no other
        let was = self.file.metadata()?;
        let same = |dir: &std::fs::File, name: &std::ffi::CStr| still(dir, name, &was);
        match rename_new(&from, &old, &dir, &new) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Err(taken(&to.path.join(rel))),
            Err(e) if e.raw_os_error() == Some(libc::EXDEV) => {
                self.file.seek(SeekFrom::Start(0))?;
                let bytes = self.copy_to(to, rel)?;
                // the same file, whole, is in its new place: this ends the move
                if !same(&from, &old) {
                    return Err(refused("foi trocado enquanto era levado"));
                }
                unlink(&from, &old, 0)?;
                return Ok(bytes);
            }
            Err(e) => return Err(e),
        }
        if same(&dir, &new) {
            return Ok(was.len());
        }
        // what came is something else, put there by this move: back to where it was
        rename_new(&dir, &new, &from, &old)?;
        Err(refused("foi trocado enquanto era levado"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a run can leave so that deleting it fails: folders their owner cannot open, and more levels than there are
    /// descriptors or stack. Files with another name elsewhere keep what they had.
    #[test]
    fn a_folder_is_deleted_however_it_was_left() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        let here = Output::open(d.path()).unwrap().made_here();
        let casa = here.sub(Path::new("casa/hf/datasets")).unwrap();
        casa.write(Path::new("texto"), b"dela", 0o600).unwrap();
        for (name, mode) in [("a", 0o300), ("b", 0), ("c", 0o500), ("d", 0o1777)] {
            let sub = casa.sub(Path::new(name)).unwrap();
            sub.write(Path::new("texto"), b"dela", 0).unwrap();
            sub.sub(Path::new("mais")).unwrap().write(Path::new("texto"), b"dela", 0).unwrap();
            for dir in [sub.path().join("mais"), sub.path().to_path_buf()] {
                std::fs::set_permissions(dir, std::fs::Permissions::from_mode(mode)).unwrap();
            }
        }
        let outside = d.path().join("fora");
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(outside.join("nota"), "dela").unwrap();
        std::fs::set_permissions(outside.join("nota"), std::fs::Permissions::from_mode(0o440)).unwrap();
        std::fs::hard_link(outside.join("nota"), casa.path().join("nota")).unwrap();
        std::os::unix::fs::symlink(&outside, casa.path().join("atalho")).unwrap();
        let mut at = openat2(&casa.dir, c".", libc::O_RDONLY | libc::O_DIRECTORY, 0).unwrap();
        for _ in 0..20_000 {
            mkdirat(&at, c"x", 0o700).unwrap();
            at = openat2(&at, c"x", libc::O_RDONLY | libc::O_DIRECTORY, 0).unwrap();
        }
        here.remove(Path::new("casa")).unwrap();
        let left: Vec<_> = std::fs::read_dir(d.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left, ["fora"]);
        assert_eq!(std::fs::metadata(outside.join("nota")).unwrap().permissions().mode() & 0o777, 0o440);
    }

    /// The entry to another disk, one every system has. The next test only imitates it.
    #[test]
    fn another_disk_is_not_entered() {
        assert_eq!(NO_XDEV, libc::RESOLVE_NO_XDEV);
        let root = std::fs::File::open("/").unwrap();
        assert!(place(&root, c"proc").unwrap_err().to_string().contains("sai da pasta"));
        place(&root, c"etc").unwrap();
    }

    /// Each thing that tells a folder just made from another, alone.
    #[test]
    fn a_folder_just_made_is_empty_new_and_of_this_user() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        // SAFETY: only reads this process's user
        let me = unsafe { libc::geteuid() };
        let (now, step) = (std::time::SystemTime::now(), CLOCK_STEP);
        let at = d.path().join("x");
        std::fs::create_dir(&at).unwrap();
        let mode = |m| std::fs::set_permissions(&at, std::fs::Permissions::from_mode(m)).unwrap();
        mode(0o700);
        let dir = std::fs::File::open(&at).unwrap();
        made_now(&dir, now - step, me).unwrap();
        assert!(made_now(&dir, now + step * 500, me).is_err(), "mais velha");
        assert!(made_now(&dir, now - step, me + 1).is_err(), "de outro");
        mode(0o755);
        assert!(made_now(&dir, now - step, me).is_err(), "outro modo");
        mode(0o700);
        std::fs::write(at.join("nota"), "dela").unwrap();
        assert!(made_now(&dir, now - step, me).unwrap_err().to_string().contains("ficou como está"), "com algo dentro");
    }

    /// Her file takes the temporary name while ours is being written: it is neither deleted nor put in our place.
    #[test]
    fn a_file_that_takes_the_temporary_name_stays() {
        for fails in [true, false] {
            let d = tempfile::tempdir().unwrap();
            let here = Output::open(d.path()).unwrap().made_here();
            let mut name = PathBuf::new();
            let e = here.fill(Path::new("log"), 0o600, |_| {
                name = std::fs::read_dir(d.path())?.next().unwrap()?.path();
                std::fs::rename(&name, d.path().join("nosso"))?;
                std::fs::write(&name, "dela")?;
                if fails { Err(io::Error::other("disco cheio")) } else { Ok(()) }
            });
            assert!(e.is_err());
            assert_eq!(std::fs::read_to_string(&name).unwrap(), "dela", "{fails}");
            assert!(!d.path().join("log").exists());
        }
    }

    /// Another disk mounted inside, on the surface and deep: it stays, alone, and is named.
    #[test]
    fn what_cannot_be_deleted_does_not_keep_the_rest() {
        let d = tempfile::tempdir().unwrap();
        let here = Output::open(d.path()).unwrap().made_here();
        let deep = "casa/".to_owned() + &"n/".repeat(DEEP + 5);
        for f in ["casa/a", "casa/montada/dela", "casa/z/montada/dela", "casa/z/y"] {
            here.sub(Path::new(f)).unwrap().write(Path::new("texto"), b"dela", 0o600).unwrap();
        }
        here.sub(Path::new(&deep)).unwrap().write(Path::new("texto"), b"dela", 0o600).unwrap();
        let e = here.remove(Path::new("casa")).unwrap_err().to_string();
        assert!(e.contains("montada") && e.contains("z/montada") && !e.contains("mais"), "{e}");
        let left: Vec<_> = here.list(9).unwrap().into_iter().map(|e| e.rel.display().to_string()).collect();
        assert_eq!(left, ["casa", "casa/montada", "casa/montada/dela", "casa/montada/dela/texto", "casa/z", "casa/z/montada", "casa/z/montada/dela", "casa/z/montada/dela/texto"]);
        // many of them are counted, not all named
        for i in 0..9 {
            here.sub(Path::new(&format!("dados/{i}/montada"))).unwrap();
        }
        assert!(here.remove(Path::new("dados")).unwrap_err().to_string().ends_with("e mais 4"));
    }

    /// A measure, not a check: 60 000 folders, flat and in a tree.
    #[test]
    #[ignore = "medida: --ignored --nocapture"]
    fn how_long_many_folders_take() {
        let d = tempfile::tempdir().unwrap();
        let here = Output::open(d.path()).unwrap().made_here();
        for (case, per) in [("planas", 60_000), ("em árvore", 250)] {
            for i in 0..60_000 {
                std::fs::create_dir_all(d.path().join(format!("casa/{}/{i}", i / per))).unwrap();
            }
            let t = std::time::Instant::now();
            here.remove(Path::new("casa")).unwrap();
            println!("{case}: {:.1} s", t.elapsed().as_secs_f64());
        }
    }

    #[test]
    fn what_cannot_be_deleted_is_said_and_where_it_is() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir(d.path().join("casa")).unwrap();
        let mode = |m| std::fs::set_permissions(d.path(), std::fs::Permissions::from_mode(m)).unwrap();
        let here = Output::open(d.path()).unwrap().made_here();
        mode(0o500);
        let e = here.remove(Path::new("casa"));
        mode(0o700);
        assert!(e.unwrap_err().to_string().starts_with("casa não foi apagada"));
        here.remove(Path::new("casa")).unwrap();
        here.remove(Path::new("casa")).unwrap();
    }

    #[test]
    fn json_is_read_only_up_to_what_it_would_take_in_memory() {
        let d = tempfile::tempdir().unwrap();
        let here = Output::open(d.path()).unwrap().made_here();
        let small = r#"{"a": [1, -2, 0.5, true, null, "x\u001b[2J\r"], "b\u202e": {"c": {}}}"#;
        here.write(Path::new("j"), small.as_bytes(), 0o600).unwrap();
        let all = serde_json::json!({"a": [1, -2, 0.5, true, null, "x[2J\n"], "b": {"c": {}}});
        assert_eq!(here.json(Path::new("j"), TEXT_MAX).unwrap(), all);
        assert_eq!(here.json_fields(Path::new("j"), TEXT_MAX, &["a"]).unwrap(), serde_json::json!({"a": all["a"]}));
        assert_eq!(bounded(small.as_bytes()).unwrap(), serde_json::from_str::<Value>(small).unwrap());
        assert!(bounded(b"{} {}").is_err() && bounded("[".repeat(200_000).as_bytes()).is_err());
        let many = format!("{{\"log_history\": [{}], \"global_step\": 3}}", vec![r#"{"a":0}"#; 400_000].join(","));
        here.write(Path::new("j"), many.as_bytes(), 0o600).unwrap();
        assert!(here.json(Path::new("j"), TEXT_MAX).unwrap_err().to_string().contains("itens demais"));
        // what is not asked for costs nothing
        assert_eq!(here.json_fields(Path::new("j"), TEXT_MAX, &["global_step"]).unwrap(), serde_json::json!({"global_step": 3}));
        assert!(here.json(Path::new("j"), 1000).is_err());
    }

    fn folder() -> (tempfile::TempDir, PathBuf) {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("saidas/a/b")).unwrap();
        std::fs::write(root.join("segredo"), r#"{"chave": 1}"#).unwrap();
        std::fs::write(root.join("saidas/a/b/m.json"), "{\"a\\u001b[2J\": [\"x\\r\\u202ey\"], \"n\": 1}").unwrap();
        (d, root)
    }

    /// What a hostile run can leave where a result is expected.
    #[test]
    fn nothing_but_a_plain_file_of_the_folder_is_read() {
        let (_d, root) = folder();
        let link = |to: &str, at: &str| std::os::unix::fs::symlink(to, root.join("saidas").join(at)).unwrap();
        link("../segredo", "relativo");
        link(root.join("segredo").to_str().unwrap(), "absoluto");
        link("a", "pasta");
        link("a/b/m.json", "dentro");
        link("/proc/self/environ", "magico");
        let fifo = std::ffi::CString::new(root.join("saidas/cano").as_os_str().as_bytes()).unwrap();
        // SAFETY: mkfifo on a valid C string
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
        let _socket = std::os::unix::net::UnixListener::bind(root.join("saidas/soquete")).unwrap();
        let o = Output::open(&root.join("saidas")).unwrap();
        let abs = root.join("segredo");
        for (name, why) in [
            ("relativo", "atalho"),
            ("absoluto", "atalho"),
            ("dentro", "atalho"),
            ("magico", "atalho"),
            ("pasta/b/m.json", "atalho"),
            ("../segredo", "sai da pasta"),
            ("a/../../segredo", "sai da pasta"),
            (abs.to_str().unwrap(), "sai da pasta"),
            ("a", "arquivo comum"),
            ("cano", "arquivo comum"),
            ("soquete", ""),
            ("nada", ""),
        ] {
            let name = Path::new(name);
            for e in [o.bytes(name, 99).err(), o.tail(name, 99).err(), o.json(name, 99).err(), o.sha256(name).err(), o.hold(name).err()] {
                let e = e.unwrap_or_else(|| panic!("{} foi lido", name.display())).to_string();
                assert!(e.contains(why), "{}: {e}", name.display());
            }
        }
        // the folder itself as a link
        std::os::unix::fs::symlink(root.join("saidas"), root.join("outra")).unwrap();
        assert!(Output::open(&root.join("outra")).is_err());
        let kinds: Vec<Kind> = o.list(9).unwrap().into_iter().map(|e| e.kind).collect();
        assert_eq!(kinds.iter().filter(|k| **k == Kind::Link).count(), 5);
        assert!(!o.list(9).unwrap().iter().any(|e| e.rel.starts_with("pasta/b")), "entrou num atalho");
        assert_eq!(o.list(1).unwrap().iter().filter(|e| e.rel.components().count() > 1).count(), 0);
    }

    #[test]
    fn sizes_are_capped_and_text_cannot_drive_the_terminal() {
        let (_d, root) = folder();
        let o = Output::open(&root.join("saidas")).unwrap();
        let m = Path::new("a/b/m.json");
        assert_eq!(o.json(m, TEXT_MAX).unwrap(), serde_json::json!({"a[2J": ["x\ny"], "n": 1}));
        let size = o.bytes(m, TEXT_MAX).unwrap().len() as u64;
        assert!(o.bytes(m, size).is_ok());
        assert!(o.bytes(m, size - 1).unwrap_err().to_string().contains("mais que"));
        std::fs::write(root.join("saidas/log"), "abc\u{1b}]0;x\u{7}\u{9b}31m\r 50%\tfim\n").unwrap();
        assert_eq!(o.tail(Path::new("log"), 999).unwrap(), "abc]0;x31m\n 50%\tfim\n");
        assert_eq!(o.tail(Path::new("log"), 4).unwrap(), "fim\n");
        std::fs::write(root.join("saidas/\u{1b}[2Jx"), "").unwrap();
        assert!(o.list(9).unwrap_err().to_string().contains("mostrado"));
    }

    #[test]
    fn what_is_moved_is_what_was_hashed() {
        let (_d, root) = folder();
        let o = Output::open(&root.join("saidas")).unwrap();
        let f = root.join("saidas/a/x.gguf");
        std::fs::write(&f, "GGUF").unwrap();
        let here = Output::open(&root).unwrap();
        // not over what is there, on this disk or another
        std::fs::write(root.join("dela"), "dela").unwrap();
        assert!(o.hold(Path::new("a/x.gguf")).unwrap().move_to(&here, Path::new("dela")).unwrap_err().to_string().contains("já existe"));
        assert!(o.hold(Path::new("a/x.gguf")).unwrap().copy_to(&here, Path::new("dela")).is_err());
        assert!(f.exists() && std::fs::read_to_string(root.join("dela")).unwrap() == "dela");
        let mut h = o.hold(Path::new("a/x.gguf")).unwrap();
        assert_eq!(h.sha256().unwrap(), crate::consent::hex(&Sha256::digest(b"GGUF")));
        assert_eq!(h.move_to(&here, Path::new("levado")).unwrap(), 4);
        assert!(!f.exists());
        // another file put in its place after it was opened
        for swap in ["arquivo", "atalho"] {
            std::fs::write(&f, "GGUF").unwrap();
            let h = o.hold(Path::new("a/x.gguf")).unwrap();
            std::fs::remove_file(&f).unwrap();
            match swap {
                "arquivo" => std::fs::write(&f, "OUTRO").unwrap(),
                _ => std::os::unix::fs::symlink(root.join("segredo"), &f).unwrap(),
            }
            assert!(h.move_to(&here, Path::new("trocado")).unwrap_err().to_string().contains("trocado"), "{swap}");
            assert!(std::fs::symlink_metadata(root.join("trocado")).is_err());
        }
        assert!(root.join("segredo").exists());
        // what came in its place went back to it
        assert!(std::fs::symlink_metadata(&f).unwrap().is_symlink());
        std::fs::remove_file(&f).unwrap();
        // another disk
        if Path::new("/dev/shm").is_dir() {
            std::fs::write(&f, "GGUF").unwrap();
            let shm = tempfile::tempdir_in("/dev/shm").unwrap();
            std::fs::write(shm.path().join("dela"), "dela").unwrap();
            let there = Output::open(shm.path()).unwrap().made_here();
            assert!(o.hold(Path::new("a/x.gguf")).unwrap().move_to(&there, Path::new("dela")).is_err());
            assert!(f.exists() && std::fs::read_to_string(shm.path().join("dela")).unwrap() == "dela");
            assert_eq!(o.hold(Path::new("a/x.gguf")).unwrap().move_to(&Output::open(shm.path()).unwrap(), Path::new("y")).unwrap(), 4);
            assert!(!f.exists());
        }
    }

    /// A link planted where something is written, deleted or made, as the file itself and as a folder on the way.
    #[test]
    fn nothing_is_written_or_deleted_through_a_planted_link() {
        let (_d, root) = folder();
        let out = root.join("saidas");
        std::fs::create_dir(root.join("pessoa")).unwrap();
        std::fs::write(root.join("pessoa/nota"), "dela").unwrap();
        let link = |to: &str, at: &str| std::os::unix::fs::symlink(root.join(to), out.join(at)).unwrap();
        let intact = || {
            assert_eq!(std::fs::read_to_string(root.join("pessoa/nota")).unwrap(), "dela");
            assert_eq!(std::fs::read_dir(root.join("pessoa")).unwrap().count(), 1);
        };
        // in a folder that was only given, nothing gives way and nothing is deleted
        let given = Output::open(&out).unwrap();
        link("pessoa/nota", "r0");
        for f in ["r0", "a/b"] {
            assert!(given.write(Path::new(f), b"app", 0o600).unwrap_err().to_string().contains("já existe"), "{f}");
            assert!(given.create(Path::new(f), 0o600).is_err(), "{f}");
            assert!(given.remove(Path::new(f)).unwrap_err().to_string().contains("não provou"), "{f}");
            assert!(given.sub(Path::new("a")).unwrap().remove(Path::new("b")).is_err());
        }
        assert!(given.clear().is_err() && out.join("a/b").is_dir());
        std::fs::remove_file(out.join("r0")).unwrap();
        let o = Output::open(&out).unwrap().made_here();
        // the file itself: the link gives way to the new file
        link("pessoa/nota", "r1");
        o.write(Path::new("r1"), b"app", 0o600).unwrap();
        link("pessoa/nota", "r2");
        o.create(Path::new("r2"), 0o600).unwrap();
        std::fs::write(out.join("a/x"), "gguf").unwrap();
        o.hold(Path::new("a/x")).unwrap().move_to(&o, Path::new("r3")).unwrap();
        for (name, text) in [("r1", "app"), ("r2", ""), ("r3", "gguf")] {
            assert!(std::fs::symlink_metadata(out.join(name)).unwrap().is_file());
            assert_eq!(std::fs::read_to_string(out.join(name)).unwrap(), text);
        }
        intact();
        // a folder on the way, or to be deleted
        link("pessoa", "dir");
        for e in [
            o.write(Path::new("dir/nota"), b"app", 0o600).err(),
            o.create(Path::new("dir/novo"), 0o600).err(),
            o.remove(Path::new("dir/nota")).err(),
            o.sub(Path::new("dir/novo")).err(),
            o.sub(Path::new("dir")).err(),
            o.link(Path::new("dir/novo"), Path::new("/x")).err(),
            o.hold(Path::new("r3")).unwrap().move_to(&o, Path::new("dir/novo")).err(),
            o.write(Path::new("../pessoa/nota"), b"app", 0o600).err(),
            o.remove(Path::new("../pessoa")).err(),
            Output::make(&out.join("dir")).err(),
            Output::make(&out.join("dir/novo")).err(),
        ] {
            let e = e.expect("passou por um atalho").to_string();
            assert!(e.contains("atalho") || e.contains("sai da pasta"), "{e}");
            intact();
        }
        // what is deleted is the link, also inside a folder
        link("pessoa", "a/b/dentro");
        o.remove(Path::new("a")).unwrap();
        o.remove(Path::new("dir")).unwrap();
        o.remove(Path::new("dir")).unwrap();
        intact();
        link("pessoa", "casa");
        assert!(o.new_dir(Path::new("casa")).unwrap_err().to_string().contains("já existe"));
        intact();
        // no temporary name is left
        assert!(std::fs::read_dir(&out).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".novo")));
    }

    #[test]
    fn a_folder_is_made_with_everything_on_the_way() {
        let (_d, root) = folder();
        let o = Output::make(&root.join("x/y/z")).unwrap();
        assert_eq!(o.path(), root.join("x/y/z"));
        assert!(Output::make(&root.join("x/../y")).is_err());
        // the system's own links are followed
        if std::fs::read_link("/bin").is_ok() {
            assert_eq!(Output::make(Path::new("/bin")).unwrap().path(), Path::new("/bin").canonicalize().unwrap());
        }
        assert!(Output::make(&root.join("segredo/x")).is_err());
    }
}
