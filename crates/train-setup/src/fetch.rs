//! The download, inside the helper: each file by HTTPS from the hosts of the manifest, into `<dir>/<sha256>.part`, which
//! takes the name `<dir>/<sha256>` only when it has that hash. A cut goes on from where it was, also in another run.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Order {
    pub dir: PathBuf,
    pub files: Vec<Item>,
    pub hosts: Vec<String>,
    /// Tests only: `http://127.0.0.1:<port>`, which answers `/<sha256>`. A release build refuses it.
    pub mirror: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Item {
    pub name: String,
    pub url: String,
    pub sha256: String,
    /// None when nobody told it before: then at most [`UNKNOWN_MAX`].
    pub size: Option<u64>,
}

/// What ended a step, for the program that started it to tell in the person's language.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, thiserror::Error)]
pub enum Failure {
    #[error("a conexão caiu: {0}")]
    Network(String),
    #[error("{0} não é o arquivo esperado (o SHA-256 é outro)")]
    Hash(String),
    #[error("não há espaço no disco")]
    Disk,
    #[error("o servidor respondeu {1} para {0}")]
    Http(String, u16),
    #[error("{0} mandou buscar em outro lugar: {1}")]
    Host(String, String),
    #[error("{0}")]
    Other(String),
}

impl From<io::Error> for Failure {
    fn from(e: io::Error) -> Failure {
        match e.kind() {
            io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded => Failure::Disk,
            _ => Failure::Other(e.to_string()),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Progress {
    pub name: String,
    pub done: u64,
    pub size: Option<u64>,
}

/// Cuts in a row, with nothing received between them, before giving up.
const CUTS: u32 = 5;
const REDIRECTS: usize = 5;
const UNKNOWN_MAX: u64 = 256 << 20;
const TELL_EVERY: Duration = Duration::from_millis(250);

/// How an attempt ended.
enum Stop {
    /// Worth going on from where it was.
    Cut(String),
    For(Failure),
}

impl From<Failure> for Stop {
    fn from(f: Failure) -> Stop {
        Stop::For(f)
    }
}

impl From<io::Error> for Stop {
    fn from(e: io::Error) -> Stop {
        Stop::For(e.into())
    }
}

pub fn run(order: &Order, say: &mut dyn FnMut(Progress)) -> Result<(), Failure> {
    if order.mirror.is_some() && !cfg!(debug_assertions) {
        return Err(Failure::Other("espelho só em testes".into()));
    }
    let agent = ureq::AgentBuilder::new()
        .redirects(0)
        .https_only(order.mirror.is_none())
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(30))
        .user_agent("kalango-train")
        .build();
    order.files.iter().try_for_each(|item| file(order, item, &agent, say))
}

fn file(order: &Order, item: &Item, agent: &ureq::Agent, say: &mut dyn FnMut(Progress)) -> Result<(), Failure> {
    let done = order.dir.join(&item.sha256);
    if let Ok(m) = done.metadata() {
        say(Progress { name: item.name.clone(), done: m.len(), size: item.size });
        return Ok(());
    }
    let part = order.dir.join(format!("{}.part", item.sha256));
    let (mut cuts, mut wrong) = (0, 0);
    loop {
        let before = part.metadata().map_or(0, |m| m.len());
        match attempt(order, item, &part, agent, say) {
            Ok(()) => {
                std::fs::rename(&part, &done)?;
                return Ok(());
            }
            Err(Stop::Cut(why)) => {
                cuts = if part.metadata().map_or(0, |m| m.len()) > before { 1 } else { cuts + 1 };
                if cuts >= CUTS {
                    return Err(Failure::Network(why));
                }
                std::thread::sleep(Duration::from_millis(if order.mirror.is_some() { 20 } else { 1000 << cuts }));
            }
            // a piece left by an older attempt may be what is wrong: once more, from the start
            Err(Stop::For(Failure::Hash(name))) => {
                std::fs::remove_file(&part)?;
                wrong += 1;
                if wrong > 1 || before == 0 {
                    return Err(Failure::Hash(name));
                }
            }
            Err(Stop::For(f)) => return Err(f),
        }
    }
}

fn attempt(order: &Order, item: &Item, part: &Path, agent: &ureq::Agent, say: &mut dyn FnMut(Progress)) -> Result<(), Stop> {
    let mut out = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(part)?;
    let mut hash = Sha256::new();
    let mut len = io::copy(&mut out, &mut hash)?;
    let limit = item.size.unwrap_or(UNKNOWN_MAX);
    if len > limit {
        return Err(Failure::Hash(item.name.clone()).into());
    }
    if item.size != Some(len) {
        let answer = ask(order, item, agent, len)?;
        if len > 0 && !goes_on(&answer, len) {
            out.set_len(0)?;
            out.rewind()?;
            (hash, len) = (Sha256::new(), 0);
        }
        let told = answer.header("content-length").and_then(|n| n.parse::<u64>().ok()).map(|n| n + len);
        if told.is_some_and(|n| n > limit || item.size.is_some_and(|s| s != n)) {
            return Err(Failure::Hash(item.name.clone()).into());
        }
        receive(item, answer.into_reader(), &mut out, &mut hash, &mut len, limit, say)?;
        if told.or(item.size).is_some_and(|n| len < n) {
            return Err(Stop::Cut("o servidor parou no meio".into()));
        }
        out.sync_all()?;
    }
    say(Progress { name: item.name.clone(), done: len, size: item.size });
    let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if got != item.sha256 {
        return Err(Failure::Hash(item.name.clone()).into());
    }
    Ok(())
}

/// Whether the server goes on from byte `from`, rather than from the start.
fn goes_on(answer: &ureq::Response, from: u64) -> bool {
    answer.status() == 206 && answer.header("content-range").is_some_and(|r| r.starts_with(&format!("bytes {from}-")))
}

fn receive(item: &Item, mut from: impl Read, out: &mut File, hash: &mut Sha256, len: &mut u64, limit: u64, say: &mut dyn FnMut(Progress)) -> Result<(), Stop> {
    let mut buf = vec![0; 1 << 16];
    let mut told = Instant::now();
    loop {
        let n = match from.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Stop::Cut(e.to_string())),
        };
        if *len + n as u64 > limit {
            return Err(Failure::Hash(item.name.clone()).into());
        }
        out.write_all(&buf[..n])?;
        hash.update(&buf[..n]);
        *len += n as u64;
        if told.elapsed() > TELL_EVERY {
            told = Instant::now();
            say(Progress { name: item.name.clone(), done: *len, size: item.size });
        }
    }
}

/// The answer for the file from byte `from` on, following only to the hosts of the order.
fn ask(order: &Order, item: &Item, agent: &ureq::Agent, from: u64) -> Result<ureq::Response, Stop> {
    let mut url = match &order.mirror {
        Some(m) => format!("{m}/{}", item.sha256),
        None => item.url.clone(),
    };
    for _ in 0..=REDIRECTS {
        allowed(order, item, &url)?;
        let mut request = agent.get(&url);
        if from > 0 {
            request = request.set("Range", &format!("bytes={from}-"));
        }
        match request.call() {
            Ok(r) if (300..400).contains(&r.status()) => {
                let to = r.header("location").unwrap_or_default().to_owned();
                // an address on the same host may come without it
                url = match to.strip_prefix('/') {
                    Some(path) if !path.starts_with('/') => format!("{}/{path}", url.splitn(4, '/').take(3).collect::<Vec<_>>().join("/")),
                    _ => to,
                };
            }
            Ok(r) => return Ok(r),
            // nothing after the last byte we have: it is whole, or it is not this file
            Err(ureq::Error::Status(416, _)) => return Err(Failure::Hash(item.name.clone()).into()),
            Err(ureq::Error::Status(code, _)) if code >= 500 || code == 429 => return Err(Stop::Cut(format!("o servidor respondeu {code}"))),
            Err(ureq::Error::Status(code, _)) => return Err(Failure::Http(item.name.clone(), code).into()),
            Err(e) => return Err(Stop::Cut(e.to_string())),
        }
    }
    Err(Failure::Host(item.name.clone(), "voltas demais".into()).into())
}

fn allowed(order: &Order, item: &Item, url: &str) -> Result<(), Failure> {
    if order.mirror.as_ref().is_some_and(|m| url.strip_prefix(m.as_str()).is_some_and(|rest| rest.starts_with('/'))) {
        return Ok(());
    }
    let host = url.strip_prefix("https://").and_then(|u| u.split(['/', '?', '#']).next()).unwrap_or_default();
    if order.hosts.iter().any(|h| h == host) {
        return Ok(());
    }
    // only the place, never the rest: it may carry a signature
    Err(Failure::Host(item.name.clone(), url.split(['?', '#']).next().unwrap_or_default().chars().take(120).collect()))
}
