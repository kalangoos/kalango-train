//! `kalango-train-ambiente baixar|instalar <ordem.json>`: closes itself in with Landlock, does one step and tells on its
//! output, a line of JSON at a time, how it goes. It is started by [`crate::install`] with an empty environment.

use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;

use landlock::{
    Access, AccessFs, AccessNet, BitFlags, CompatLevel, Compatible, NetPort, PathBeneath, PathFd, Ruleset, RulesetAttr, RulesetCreatedAttr,
    RulesetStatus, Scope, ABI,
};
use serde::{Deserialize, Serialize};

use crate::fetch::{self, Failure, Progress};
use crate::unpack;

/// The program's name: installed next to the others of Kalango Train.
pub const HELPER: &str = "kalango-train-ambiente";

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub enum Line {
    Progress(Progress),
    Failed(Failure),
    Done,
}

/// What name resolution reads, and nothing of the person's.
const NAMES: &[&str] = &[
    "/etc/resolv.conf", "/etc/hosts", "/etc/host.conf", "/etc/nsswitch.conf", "/etc/gai.conf", "/etc/ld.so.cache", "/run/systemd/resolve",
    "/usr/lib", "/lib", "/lib64",
];

pub fn main_entry(args: Vec<OsString>) -> i32 {
    let mut say = |line: &Line| {
        // whoever started it is gone: so is the reason to go on
        let text = serde_json::to_string(line).unwrap_or_default();
        if writeln!(std::io::stdout(), "{text}").is_err() {
            std::process::exit(1);
        }
    };
    match step(&args, &mut say) {
        Ok(()) => {
            say(&Line::Done);
            0
        }
        Err(f) => {
            say(&Line::Failed(f));
            1
        }
    }
}

fn step(args: &[OsString], say: &mut dyn FnMut(&Line)) -> Result<(), Failure> {
    let [mode, order] = args else { return Err(Failure::Other("uso: baixar|instalar <ordem.json>".into())) };
    let text = std::fs::read(order)?;
    let wrong = |e: serde_json::Error| Failure::Other(e.to_string());
    match mode.to_str() {
        Some("baixar") => {
            let order: fetch::Order = serde_json::from_slice(&text).map_err(wrong)?;
            let mirror = order.mirror.as_ref().and_then(|m| m.rsplit(':').next()?.parse().ok());
            confine(&NAMES.iter().map(PathBuf::from).collect::<Vec<_>>(), std::slice::from_ref(&order.dir), &[443, mirror.unwrap_or(443)])?;
            fetch::run(&order, &mut |p| say(&Line::Progress(p)))
        }
        Some("instalar") => {
            let order: unpack::Order = serde_json::from_slice(&text).map_err(wrong)?;
            let read: Vec<PathBuf> = [Some(order.dir.clone()), order.source.clone()].into_iter().flatten().collect();
            confine(&read, std::slice::from_ref(&order.dest), &[])?;
            unpack::run(&order)
        }
        _ => Err(Failure::Other("passo desconhecido".into())),
    }
}

/// From here on this process opens only these paths, connects only to these TCP ports and runs no other program.
fn confine(read: &[PathBuf], write: &[PathBuf], ports: &[u16]) -> Result<(), Failure> {
    let abi = ABI::V6;
    let err = |e: &dyn std::fmt::Display| Failure::Other(format!("Landlock: {e}"));
    let reading: BitFlags<AccessFs> = AccessFs::ReadFile | AccessFs::ReadDir;
    let writing = AccessFs::from_all(abi) & !AccessFs::Execute & !AccessFs::IoctlDev;
    let mut set = Ruleset::default()
        .set_compatibility(CompatLevel::HardRequirement)
        .handle_access(AccessFs::from_all(abi))
        .and_then(|r| r.handle_access(AccessNet::from_all(abi)))
        .and_then(|r| r.scope(Scope::from_all(abi)))
        .and_then(|r| r.create())
        .map_err(|e| err(&e))?;
    let granted = read.iter().map(|p| (p, reading, false)).chain(write.iter().map(|p| (p, writing, true)));
    for (path, access, required) in granted {
        let fd = match PathFd::new(path) {
            Ok(fd) => fd,
            Err(_) if !required && !path.exists() => continue,
            Err(e) => return Err(err(&e)),
        };
        let access = if path.is_dir() { access } else { access & AccessFs::from_file(abi) };
        set = set.add_rule(PathBeneath::new(fd, access)).map_err(|e| err(&e))?;
    }
    for port in ports {
        set = set.add_rule(NetPort::new(*port, AccessNet::ConnectTcp)).map_err(|e| err(&e))?;
    }
    let status = set.restrict_self().map_err(|e| err(&e))?;
    if status.ruleset != RulesetStatus::FullyEnforced || !status.no_new_privs {
        return Err(Failure::Other("o Landlock não foi aplicado por inteiro".into()));
    }
    Ok(())
}
