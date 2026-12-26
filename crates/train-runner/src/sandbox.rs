//! The isolation every training run lives in. The trainer executes Python written by others (liquid-finetune, its
//! packages, the model repository's own code, the person's reward files), so it runs with no network and no way to
//! the person's keys, enforced by the kernel and without any privilege:
//!
//! - **Landlock** (ABI 6 or newer, all of it or nothing): files. Only the paths of the [`Policy`] can be opened; only the
//!   run's output folder and a temporary HOME can be written. No TCP, no abstract unix socket, no signal to a process
//!   outside, and no look into other processes (`/proc/<pid>`, ptrace).
//! - **seccomp**: only the system calls of a list ([`allowed_calls`], by purpose, from what training, export and
//!   evaluation were seen to use) exist. Every other number, those of kernels still to come included, answers "not in
//!   this kernel". So: no network and no local service, no `io_uring`, no look into or change to other processes, no
//!   kernel keyring, no namespaces or mounts, no System V queues, semaphores or memory, no watching of folders
//!   (inotify, fanotify), no change to permissions, owners, dates, flags or extended attributes. `ioctl` takes only
//!   what a terminal, a descriptor and the NVIDIA driver answer to.
//!
//!   **The one socket that exists**: CUDA does not start (error 304) unless it can create a local
//!   `AF_UNIX`/`SOCK_SEQPACKET` socket, where other processes could ask it to share GPU memory. Exactly that type is
//!   created, and it is inert: `bind` and `listen` answer "done" without doing it, so it has no name for anyone to
//!   reach, and it cannot connect, accept, send or receive, nor be asked about the machine's network interfaces.
//! - a new environment: only what the policy lists, so no token and no address of the session's services.
//!
//! What it does **not** hide: `stat`, `access` and `readlink` are outside Landlock's reach and cannot be told apart by
//! path in seccomp. The code inside can learn that a path it can guess exists, its size, dates and owner, and where a
//! link leads; not what a file holds, nor the names in a folder. `docs/CICLO-1.md` lists what the probe found.
//!
//! `systemd-run` (the memory limit) needs a socket, so the isolation is applied after it, by the small program
//! `kalango-train-sandbox` ([`main_entry`]) that isolates itself, proves it ([`self_check`]) and becomes the trainer.
//! Anything that fails there ends the run before the first line of Python: there is no "train anyway".

use std::collections::BTreeMap;
use std::ffi::CString;
use std::os::fd::{AsFd, AsRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use landlock::{
    ABI, Access, AccessFs, AccessNet, BitFlags, CompatLevel, Compatible, PathBeneath, PathFd, Ruleset, RulesetAttr,
    RulesetCreatedAttr, RulesetStatus, Scope,
};
use serde::{Deserialize, Serialize};

/// The helper's file name: installed next to the programs that train.
pub const HELPER: &str = "kalango-train-sandbox";
/// Bumped when the policy's meaning changes: a helper left over from another version refuses to run.
pub const POLICY_VERSION: u32 = 4;
/// The oldest Landlock that enforces all of this (device ioctls came in 5, signals and abstract sockets in 6).
pub const MIN_LANDLOCK_ABI: i64 = 6;
/// Exit code of the helper when the isolation could not be applied (nothing was run).
pub const REFUSED: i32 = 97;

/// What the isolated process can reach. Everything else is closed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Policy {
    pub version: u32,
    pub cwd: PathBuf,
    /// Files and folders that can be read.
    pub read: Vec<PathBuf>,
    /// Folders whose programs can also be executed.
    pub execute: Vec<PathBuf>,
    /// Folders that can be written (the only ones).
    pub write: Vec<PathBuf>,
    /// The whole environment.
    pub env: BTreeMap<String, String>,
    /// Keys, settings and the consent: nothing granted may be one of these, hold one or lie inside one ([`vet`]).
    /// Checked after isolating: opening any of them, or a file inside, must fail.
    pub must_not_read: Vec<PathBuf>,
    /// The home folder and other folders with things of the person's beside things a run needs (a model cache): a part
    /// of them can be granted, never the folder itself nor one above it. Checked after isolating: they must not open.
    pub must_not_open: Vec<PathBuf>,
    /// Checked after isolating: creating a file in any of these must fail.
    pub must_not_write: Vec<PathBuf>,
}

/// The one gate every policy goes through: before it is written ([`write_policy`]) and again in the helper, before it
/// is applied. Whatever composed the entry (a dataset, a model folder, a setting), it is refused when its real path is
/// not the one that was validated, or when it touches what must stay closed.
pub fn vet(p: &Policy) -> Result<(), String> {
    // as written and as resolved: a forbidden folder may itself be reached through a link
    let both = |v: &[PathBuf]| -> Vec<PathBuf> { v.iter().flat_map(|f| [Some(f.clone()), f.canonicalize().ok()]).flatten().collect() };
    let (never, not_whole) = (both(&p.must_not_read), both(&p.must_not_open));
    for (what, list) in [("ler", &p.read), ("executar", &p.execute), ("escrever em", &p.write)] {
        for e in list {
            let refuse = |why: String| Err(format!("a política pede para {what} {}, {why}", e.display()));
            match e.canonicalize() {
                Ok(real) if real == *e => {}
                Ok(_) => return refuse("que leva a outro lugar (atalho)".into()),
                Err(x) if x.kind() == std::io::ErrorKind::NotFound => return refuse("que não existe".into()),
                Err(x) => return refuse(format!("que não abre: {x}")),
            }
            if let Some(f) = never.iter().find(|f| e.starts_with(f) || f.starts_with(e)) {
                return refuse(format!("e {} não pode ser aberto", f.display()));
            }
            if let Some(f) = not_whole.iter().find(|f| f.starts_with(e)) {
                return refuse(format!("que abriria {} por inteiro", f.display()));
            }
        }
    }
    Ok(())
}

/// Vets the policy and writes it for the helper. The only way a run writes one.
pub fn write_policy(p: &Policy, file: &Path) -> Result<(), String> {
    vet(p)?;
    let text = serde_json::to_string_pretty(p).unwrap_or_default();
    crate::output::split(file)
        .and_then(|(dir, name)| dir.write(name, text.as_bytes(), 0o600))
        .map_err(|e| format!("{}: {e}", file.display()))
}

/// Parts of the system a Python + CUDA process reads. None holds anything of the person's. Of `/sys`, the processor and
/// memory, the list of PCI devices, the drivers and, added by [`gpu_folders`], the GPU itself: not the cgroups (every
/// unit and process of the session) nor the network cards.
const SYSTEM_READ: &[&str] = &[
    "/sys/devices/system", "/sys/bus/pci/devices", "/sys/module", "/sys/kernel/mm", "/etc/ld.so.cache", "/etc/localtime", "/etc/timezone", "/etc/nsswitch.conf", "/etc/passwd", "/etc/group",
    "/etc/mime.types", "/etc/python3.12", "/etc/python3", "/etc/ssl/openssl.cnf", "/etc/ssl/certs", "/etc/os-release",
];
const SYSTEM_EXECUTE: &[&str] = &["/usr", "/lib", "/lib64", "/bin", "/sbin"];
/// `/proc` entries about the machine. `/proc` itself is not open: no list of processes.
const PROC_READ: &[&str] = &[
    "meminfo", "cpuinfo", "stat", "devices", "filesystems", "modules", "driver", "sys", "version", "uptime", "loadavg",
];
/// What the process reads about itself. Not the whole `/proc/self`: its `net` has the machine's addresses and every
/// connection of the person's programs.
const PROC_SELF_READ: &[&str] = &[
    "auxv", "cmdline", "comm", "environ", "fd", "io", "limits", "maps", "mountinfo", "mounts", "oom_score_adj", "smaps",
    "smaps_rollup", "stat", "statm", "status",
];
const DEVICES: &[&str] = &[
    "/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/nvidiactl", "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools", "/dev/nvidia-modeset", "/dev/nvidia-caps",
];

fn devices() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = DEVICES.iter().map(PathBuf::from).collect();
    v.extend((0..16).map(|n| PathBuf::from(format!("/dev/nvidia{n}"))));
    v
}

/// The folders of the NVIDIA cards under `/sys/devices` (CUDA asks on which memory node the card is).
fn gpu_folders() -> Vec<PathBuf> {
    let cards = std::fs::read_dir("/sys/bus/pci/devices").into_iter().flatten().flatten();
    cards
        .filter(|e| std::fs::read_to_string(e.path().join("vendor")).is_ok_and(|v| v.trim() == "0x10de"))
        .filter_map(|e| e.path().canonicalize().ok())
        .collect()
}

// ---- finding and calling the helper -------------------------------------------------------------------------------

/// The helper next to this program (a test binary lives in `deps/`, an example in `examples/`: one folder up).
pub fn helper() -> Result<PathBuf, String> {
    beside(HELPER)
}

/// A program of ours, where this one is.
pub fn beside(name: &str) -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("não sei onde está este programa: {e}"))?;
    let dir = exe.parent().unwrap_or(Path::new("/"));
    let nested = dir.file_name().is_some_and(|n| n == "deps" || n == "examples");
    let dirs = [Some(dir), dir.parent().filter(|_| nested)];
    let found = dirs.into_iter().flatten().map(|d| d.join(name)).find(|p| p.is_file());
    found.ok_or_else(|| {
        format!("o programa {name} não está ao lado de {} (em desenvolvimento: cargo build -p train-runner -p train-setup)", exe.display())
    })
}

/// The command that isolates itself with the policy in `policy_file` and becomes `program`.
pub fn wrap(helper: &Path, policy_file: &Path, program: &Path, args: &[String]) -> Vec<String> {
    let mut v = vec![helper.display().to_string(), "run".into(), policy_file.display().to_string(), program.display().to_string()];
    v.extend(args.iter().cloned());
    v
}

/// Applies the policy in a throwaway process and proves it, without running anything. The reason when it cannot.
pub fn check(helper: &Path, policy_file: &Path) -> Result<(), String> {
    let o = Command::new(helper)
        .arg("check")
        .arg(policy_file)
        .env_clear()
        .output()
        .map_err(|e| format!("{}: {e}", helper.display()))?;
    if o.status.success() {
        return Ok(());
    }
    let why = String::from_utf8_lossy(&o.stderr).trim().to_string();
    Err(if why.is_empty() { format!("{HELPER} terminou com {}", o.status) } else { why })
}

// ---- the helper ---------------------------------------------------------------------------------------------------

/// `kalango-train-sandbox run <policy> <program> [args]`, `… check <policy>` or `… guard <descriptor> <program> [args]`
/// (which does not isolate: see [`crate::isolated::guard`]), or `… watch <pid> <start>` ([`crate::isolated::watch`]). Returns only on failure (or after `check`), with the exit
/// code.
pub fn main_entry(args: Vec<std::ffi::OsString>) -> i32 {
    let usage = || {
        eprintln!("uso: {HELPER} run <política.json> <programa> [argumentos] | check <política.json> | guard <descritor> <programa> [argumentos]");
        2
    };
    let (Some(mode), Some(file)) = (args.first().and_then(|a| a.to_str()), args.get(1)) else { return usage() };
    if let ("watch", [_, pid, start]) = (mode, &args[..]) {
        let number = |a: &std::ffi::OsString| a.to_str()?.parse::<u64>().ok();
        let (Some(pid), Some(start)) = (number(pid), number(start)) else { return usage() };
        return match crate::isolated::watch(pid as u32, start) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("vigia: {e}");
                1
            }
        };
    }
    if !(mode == "check" && args.len() == 2 || (mode == "run" || mode == "guard") && args.len() >= 3) {
        return usage();
    }
    let ready = if mode == "guard" {
        let fd = file.to_str().and_then(|f| f.parse().ok()).ok_or_else(|| "descritor inválido".to_string());
        fd.and_then(crate::isolated::guard).map(|_| None)
    } else {
        enter(Path::new(file)).map(Some)
    };
    // the second value stays open across the exec on purpose (see `pin`)
    let isolated = match ready {
        Ok(p) => p,
        Err(e) => {
            eprintln!("isolamento recusado, nada foi executado: {e}");
            return REFUSED;
        }
    };
    if mode == "check" {
        return 0;
    }
    let mut program = Command::new(&args[2]);
    program.args(&args[3..]);
    if let Some((policy, _)) = &isolated {
        println!("# isolamento: Landlock e seccomp ativos e conferidos; sem rede, sem chaves, escrita só em {:?}", policy.write);
        program.env_clear().envs(&policy.env);
    }
    let e = program.exec();
    eprintln!("isolamento: não consegui executar {}: {e}", args[2].to_string_lossy());
    REFUSED
}

fn enter(policy_file: &Path) -> Result<(Policy, Vec<PathFd>), String> {
    let text = std::fs::read_to_string(policy_file).map_err(|e| format!("{}: {e}", policy_file.display()))?;
    let policy: Policy = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", policy_file.display()))?;
    if policy.version != POLICY_VERSION {
        return Err(format!("política versão {}, este {HELPER} é da versão {POLICY_VERSION}", policy.version));
    }
    let parent = std::os::unix::process::parent_id();
    // nothing inherited but stdin, stdout and stderr: an open socket or file would walk past everything below
    // SAFETY: plain syscall; no Rust object of this process owns a descriptor above 2 here
    if unsafe { libc::syscall(libc::SYS_close_range, 3u32, u32::MAX, 0u32) } != 0 {
        return Err(format!("close_range: {}", std::io::Error::last_os_error()));
    }
    for fd in 0..3 {
        // SAFETY: fstat on a descriptor number into a zeroed buffer
        let is_socket = unsafe {
            let mut st: libc::stat = std::mem::zeroed();
            libc::fstat(fd, &mut st) == 0 && st.st_mode & libc::S_IFMT == libc::S_IFSOCK
        };
        if is_socket {
            return Err(format!("o descritor {fd} é um socket aberto"));
        }
    }
    vet(&policy)?;
    // found now, while they can still be listed; tried after isolating
    let inside: Vec<(&Path, Vec<PathBuf>)> = policy.must_not_read.iter().map(|p| (p.as_path(), files_inside(p))).collect();
    std::env::set_current_dir(&policy.cwd).map_err(|e| format!("{}: {e}", policy.cwd.display()))?;
    let pins = restrict_files(&policy)?;
    install_filter(&training_filter()?)?;
    self_check(&policy, &inside, parent)?;
    drop(inside);
    Ok((policy, pins))
}

/// Some regular files inside a forbidden folder, without following links. Only their paths, kept in this process's
/// memory until the check: they are never read, written down or shown.
fn files_inside(folder: &Path) -> Vec<PathBuf> {
    const FILES: usize = 200;
    const ENTRIES: usize = 4000;
    use std::os::unix::fs::MetadataExt;
    let device = |p: &Path| std::fs::symlink_metadata(p).map(|m| m.dev()).ok();
    // another file system mounted there (a network share in the session's folder) is not walked: it could hang
    let here = device(folder);
    let (mut found, mut seen) = (Vec::new(), 0);
    let mut todo = std::collections::VecDeque::from([folder.to_path_buf()]);
    while let Some(dir) = todo.pop_front() {
        if device(&dir) != here {
            continue;
        }
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            seen += 1;
            if found.len() >= FILES || seen > ENTRIES {
                return found;
            }
            match e.file_type() {
                Ok(t) if t.is_dir() => todo.push_back(e.path()),
                Ok(t) if t.is_file() => found.push(e.path()),
                _ => {}
            }
        }
    }
    found
}

/// Landlock's version in the running kernel, or why it is not there.
pub fn landlock_abi() -> Result<i64, String> {
    // SAFETY: documented way to ask for the version: null attributes, size 0, LANDLOCK_CREATE_RULESET_VERSION (1)
    let v = unsafe { libc::syscall(libc::SYS_landlock_create_ruleset, std::ptr::null::<u8>(), 0usize, 1u32) };
    if v < 0 { Err(format!("o kernel não oferece o Landlock ({})", std::io::Error::last_os_error())) } else { Ok(v) }
}

pub fn abi_is_enough(abi: i64) -> Result<(), String> {
    if abi < MIN_LANDLOCK_ABI {
        return Err(format!("o Landlock deste kernel é da versão {abi}; o treino isolado exige a {MIN_LANDLOCK_ABI} (Linux 6.12 ou mais novo)"));
    }
    Ok(())
}

/// Opens a path only to name it in a rule. With `keep`, the descriptor survives the exec: `/proc` makes a new inode
/// when an entry falls out of the kernel's cache, and the rule (tied to the inode) would silently stop matching; an
/// open descriptor keeps the entry in place for the life of the process.
fn pin(path: &Path, keep: bool) -> Result<Option<PathFd>, String> {
    match PathFd::new(path) {
        Ok(fd) => {
            if keep {
                // SAFETY: clears FD_CLOEXEC on a descriptor we own
                if unsafe { libc::fcntl(fd.as_fd().as_raw_fd(), libc::F_SETFD, 0) } != 0 {
                    return Err(format!("{}: {}", path.display(), std::io::Error::last_os_error()));
                }
            }
            Ok(Some(fd))
        }
        Err(_) if !path.exists() => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn restrict_files(policy: &Policy) -> Result<Vec<PathFd>, String> {
    abi_is_enough(landlock_abi()?)?;
    let abi = ABI::V6;
    let err = |e: &dyn std::fmt::Display| format!("Landlock: {e}");
    let read: BitFlags<AccessFs> = AccessFs::ReadFile | AccessFs::ReadDir;
    let exec = read | AccessFs::Execute;
    // no program can be run from a folder the trainer writes
    let write = (AccessFs::from_all(abi) & !AccessFs::Execute) & !AccessFs::IoctlDev;
    let device: BitFlags<AccessFs> = read | AccessFs::WriteFile | AccessFs::IoctlDev;

    let mut rules: Vec<(PathBuf, BitFlags<AccessFs>, bool, bool)> = Vec::new(); // path, access, required, keep open
    rules.extend(SYSTEM_READ.iter().map(|p| (p.into(), read, false, false)));
    rules.extend(SYSTEM_EXECUTE.iter().map(|p| (p.into(), exec, false, false)));
    rules.extend(devices().into_iter().map(|p| (p, device, false, false)));
    rules.extend(PROC_READ.iter().map(|p| (Path::new("/proc").join(p), read, false, true)));
    rules.extend(PROC_SELF_READ.iter().map(|p| (Path::new("/proc/self").join(p), read, false, true)));
    rules.extend(gpu_folders().into_iter().map(|p| (p, read, false, false)));
    // CUDA names its threads by writing /proc/self/task/<tid>/comm, and does not start if it cannot (error 304).
    // The folder has only this process's own threads; they can be listed, but nothing there can be read, because each
    // has its own `net`
    rules.push(("/proc/self/task".into(), AccessFs::ReadDir | AccessFs::WriteFile | AccessFs::Truncate, true, true));
    rules.extend(policy.read.iter().map(|p| (p.clone(), read, true, false)));
    rules.extend(policy.execute.iter().map(|p| (p.clone(), exec, true, false)));
    rules.extend(policy.write.iter().map(|p| (p.clone(), write, true, false)));

    // HardRequirement: a right this kernel does not know is an error, never a rule quietly weakened
    let mut set = Ruleset::default()
        .set_compatibility(CompatLevel::HardRequirement)
        .handle_access(AccessFs::from_all(abi))
        .and_then(|r| r.handle_access(AccessNet::from_all(abi)))
        .and_then(|r| r.scope(Scope::from_all(abi)))
        .and_then(|r| r.create())
        .map_err(|e| err(&e))?;
    let mut pins = Vec::new();
    for (path, access, required, keep) in rules {
        let Some(fd) = pin(&path, keep)? else {
            if required {
                return Err(format!("{} não existe", path.display()));
            }
            continue;
        };
        // the rule belongs to what was opened: it must still be the path that was vetted
        if policy.read.iter().chain(&policy.execute).chain(&policy.write).any(|p| *p == path) {
            let real = std::fs::read_link(format!("/proc/self/fd/{}", fd.as_fd().as_raw_fd())).map_err(|e| e.to_string())?;
            if real != path {
                return Err(format!("{} mudou de lugar durante a preparação", path.display()));
            }
        }
        // a rule on a file takes only the rights that make sense for a file
        let access = if path.is_dir() { access } else { access & AccessFs::from_file(abi) };
        set = set.add_rule(PathBeneath::new(&fd, access)).map_err(|e| err(&e))?;
        if keep {
            pins.push(fd);
        }
    }
    let status = set.restrict_self().map_err(|e| err(&e))?;
    if status.ruleset != RulesetStatus::FullyEnforced || !status.no_new_privs {
        return Err(format!("o Landlock não foi aplicado por inteiro ({status:?})"));
    }
    Ok(pins)
}

// ---- seccomp ------------------------------------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
const AUDIT_ARCH: u32 = 0xC000_003E;
#[cfg(target_arch = "aarch64")]
const AUDIT_ARCH: u32 = 0xC000_00B7;

const KILL: u32 = 0x8000_0000; // SECCOMP_RET_KILL_PROCESS
const ALLOW: u32 = 0x7fff_0000;
/// Fails the call with this errno (0: says it worked, and does nothing).
const fn errno(e: i32) -> u32 {
    0x0005_0000 | e as u32
}

const LD_ABS: u16 = 0x20; // BPF_LD | BPF_W | BPF_ABS
const JEQ: u16 = 0x15;
const JGE: u16 = 0x35;
const JSET: u16 = 0x45;
const AND: u16 = 0x54; // BPF_ALU | BPF_AND | BPF_K
const RET: u16 = 0x06;

const fn op(code: u16, jt: u8, jf: u8, k: u32) -> libc::sock_filter {
    libc::sock_filter { code, jt, jf, k }
}

/// Head of every filter: another architecture's syscalls (other numbers) kill the process; on x86-64 the x32
/// numbers (the same calls with bit 30) do not exist.
fn filter_head() -> Vec<libc::sock_filter> {
    let mut f = vec![op(LD_ABS, 0, 0, 4), op(JEQ, 1, 0, AUDIT_ARCH), op(RET, 0, 0, KILL), op(LD_ABS, 0, 0, 0)];
    if cfg!(target_arch = "x86_64") {
        f.extend([op(JGE, 0, 1, 0x4000_0000), op(RET, 0, 0, errno(libc::ENOSYS))]);
    }
    f
}

/// A filter that only fails these calls (the tests use it to take Landlock or seccomp away from the helper).
pub fn deny_filter(calls: &[(libc::c_long, i32)]) -> Vec<libc::sock_filter> {
    let mut f = filter_head();
    for (nr, e) in calls {
        f.extend([op(JEQ, 0, 1, *nr as u32), op(RET, 0, 0, errno(*e))]);
    }
    f.push(op(RET, 0, 0, ALLOW));
    f
}

/// The calls a run can make, whatever their arguments (files are Landlock's business; the ones that need a look at the
/// arguments are in [`training_filter`]). Made from what SFT, the GGUF export and the evaluator were seen to call
/// (strace, driver 580, torch 2.8), plus the plain variants of the same calls another glibc may choose. Nothing here
/// reaches another process of the person's, changes a file outside the write folders or tells what a path hides.
fn allowed_calls() -> Vec<libc::c_long> {
    use libc::*;
    let mut v = vec![
        // files, by descriptor or under Landlock
        SYS_openat, SYS_close, SYS_close_range, SYS_read, SYS_readv, SYS_pread64, SYS_preadv, SYS_write, SYS_writev,
        SYS_pwrite64, SYS_pwritev, SYS_lseek, SYS_fstat, SYS_newfstatat, SYS_statx, SYS_statfs, SYS_fstatfs, SYS_faccessat,
        SYS_faccessat2, SYS_readlinkat, SYS_getdents64, SYS_getcwd, SYS_chdir, SYS_fchdir, SYS_mkdirat, SYS_unlinkat,
        SYS_renameat, SYS_renameat2, SYS_linkat, SYS_symlinkat, SYS_truncate, SYS_ftruncate, SYS_fallocate, SYS_fadvise64,
        SYS_fsync, SYS_fdatasync, SYS_flock, SYS_fcntl, SYS_dup, SYS_dup3, SYS_sendfile, SYS_copy_file_range, SYS_umask,
        // memory
        SYS_brk, SYS_mmap, SYS_munmap, SYS_mremap, SYS_mprotect, SYS_madvise, SYS_msync, SYS_mincore, SYS_mlock,
        SYS_munlock, SYS_mbind, SYS_get_mempolicy, SYS_set_mempolicy, SYS_membarrier,
        // threads and their signals
        SYS_futex, SYS_set_tid_address, SYS_set_robust_list, SYS_rseq, SYS_gettid, SYS_sched_yield, SYS_sched_getaffinity,
        SYS_sched_get_priority_max, SYS_sched_get_priority_min, SYS_rt_sigaction, SYS_rt_sigprocmask, SYS_rt_sigreturn,
        SYS_rt_sigsuspend, SYS_rt_sigtimedwait, SYS_rt_sigpending, SYS_sigaltstack, SYS_restart_syscall,
        // children. Landlock keeps the signals inside
        SYS_execve, SYS_wait4, SYS_waitid, SYS_exit, SYS_exit_group, SYS_kill, SYS_tgkill, SYS_setsid, SYS_setpgid,
        // waiting, pipes and time
        SYS_ppoll, SYS_pselect6, SYS_epoll_create1, SYS_epoll_ctl, SYS_epoll_pwait, SYS_eventfd2, SYS_pipe2,
        SYS_clock_gettime, SYS_clock_getres, SYS_clock_nanosleep, SYS_nanosleep, SYS_gettimeofday, SYS_setitimer,
        SYS_getitimer, SYS_times,
        // who and where it is
        SYS_getpid, SYS_getppid, SYS_getuid, SYS_geteuid, SYS_getgid, SYS_getegid, SYS_getgroups, SYS_getresuid,
        SYS_getresgid, SYS_uname, SYS_sysinfo, SYS_getrusage, SYS_getcpu, SYS_getrandom,
        // CUDA's inert socket: it asks for its own name and state
        SYS_getsockname, SYS_getsockopt,
    ];
    // the older names of the same calls, which only this architecture has
    #[cfg(target_arch = "x86_64")]
    v.extend([
        SYS_open, SYS_creat, SYS_stat, SYS_lstat, SYS_access, SYS_readlink, SYS_mkdir, SYS_rmdir, SYS_unlink, SYS_rename,
        SYS_link, SYS_symlink, SYS_dup2, SYS_pipe, SYS_poll, SYS_select, SYS_epoll_create, SYS_epoll_wait, SYS_eventfd,
        SYS_fork, SYS_vfork, SYS_getpgrp, SYS_alarm, SYS_pause, SYS_time, SYS_getrlimit, SYS_arch_prctl,
    ]);
    v
}

/// Calls answered with something other than "not in this kernel", because who calls them makes a difference of it.
fn answered_calls() -> Vec<(libc::c_long, i32)> {
    use libc::*;
    let mut v: Vec<(c_long, i32)> = Vec::new();
    // the network and every local service: "not permitted", what CUDA and Python expect of a socket that cannot
    // (`socket` itself is in `training_filter`)
    v.extend(
        [
            SYS_socketpair, SYS_connect, SYS_accept, SYS_accept4, SYS_sendto, SYS_sendmsg, SYS_sendmmsg, SYS_recvfrom,
            SYS_recvmsg, SYS_recvmmsg,
        ]
        .map(|n| (n, EPERM)),
    );
    // what CUDA does with its one socket: told it worked, nothing happens
    v.extend([SYS_bind, SYS_listen].map(|n| (n, 0)));
    // Landlock does not cover permissions, owners and dates, not even of files it keeps closed (`chmod` on ~/.ssh).
    // Answered as done without doing it: Python's shutil.copy changes the mode of each copy and fails if refused
    v.extend([SYS_fchmod, SYS_fchmodat, SYS_fchmodat2, SYS_fchown, SYS_fchownat, SYS_utimensat].map(|n| (n, 0)));
    #[cfg(target_arch = "x86_64")]
    v.extend([SYS_chmod, SYS_chown, SYS_lchown, SYS_utime, SYS_utimes, SYS_futimesat].map(|n| (n, 0)));
    // nor extended attributes: "this disk has none", which shutil.copy2 takes for an answer
    v.extend(
        [
            SYS_getxattr, SYS_lgetxattr, SYS_fgetxattr, SYS_listxattr, SYS_llistxattr, SYS_flistxattr, SYS_setxattr,
            SYS_lsetxattr, SYS_fsetxattr, SYS_removexattr, SYS_lremovexattr, SYS_fremovexattr,
        ]
        .map(|n| (n, ENOTSUP)),
    );
    v
}

/// The namespace flags of `clone`.
const NEW_NAMESPACES: u32 = (libc::CLONE_NEWNS
    | libc::CLONE_NEWCGROUP
    | libc::CLONE_NEWUTS
    | libc::CLONE_NEWIPC
    | libc::CLONE_NEWUSER
    | libc::CLONE_NEWPID
    | libc::CLONE_NEWNET) as u32;

/// The only socket that can be created: what CUDA asks for when it starts. It comes out unable to reach anything.
pub const CUDA_SOCKET: (u32, u32, u32) = (libc::AF_UNIX as u32, (libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC) as u32, 0);

/// `ioctl` requests of a terminal or of any descriptor: TCGETS, TIOCGWINSZ, FIONREAD, FIONBIO, FIONCLEX, FIOCLEX; and
/// the two of the NVIDIA memory driver (nvidia-uvm) with large numbers (its others are below 256).
const IOCTLS: [u32; 8] = [0x5401, 0x5413, 0x541B, 0x5421, 0x5450, 0x5451, 0x3000_0001, 0x3000_0002];
/// The letter of the NVIDIA driver's own requests (`_IOC_TYPE`).
const NVIDIA_IOCTL: u32 = (b'F' as u32) << 8;
/// `prctl` options about the caller only: names (its thread, its memory), dying with the parent, transparent huge
/// pages, and asking about itself. Not PR_SET_PTRACER nor PR_SCHED_CORE, which involve other processes.
const PRCTLS: [u32; 10] = [
    libc::PR_SET_PDEATHSIG as u32, libc::PR_GET_PDEATHSIG as u32, libc::PR_GET_DUMPABLE as u32, libc::PR_SET_NAME as u32,
    libc::PR_GET_NAME as u32, libc::PR_CAPBSET_READ as u32, libc::PR_GET_NO_NEW_PRIVS as u32,
    libc::PR_SET_THP_DISABLE as u32, libc::PR_GET_THP_DISABLE as u32, 0x5356_4d41, // PR_SET_VMA
];

const fn arg(n: u32) -> libc::sock_filter {
    op(LD_ABS, 0, 0, 16 + 8 * n) // low half of the argument (little endian)
}

/// The filter: the calls that depend on their arguments, the list of the allowed ones, the answers, and for every
/// other number "not in this kernel".
fn training_filter() -> Result<Vec<libc::sock_filter>, String> {
    if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) || cfg!(target_endian = "big") {
        return Err("seccomp: arquitetura não suportada".into());
    }
    let mut f = filter_head();
    let no = errno(libc::EPERM);
    // `nr`: each step is run with the first argument loaded, and must end in an answer
    let mut when = |nr: libc::c_long, steps: Vec<libc::sock_filter>| {
        f.push(op(JEQ, 0, steps.len() as u8, nr as u32));
        f.extend(steps);
    };
    // threads and children, in the same namespaces. clone3 hides its flags behind a pointer: "not in this kernel", and
    // glibc falls back to clone
    when(libc::SYS_clone, vec![arg(0), op(JSET, 0, 1, NEW_NAMESPACES), op(RET, 0, 0, no), op(RET, 0, 0, ALLOW)]);
    // limits and processors: of the caller itself (0), not of another process
    for nr in [libc::SYS_prlimit64, libc::SYS_sched_setaffinity] {
        when(nr, vec![arg(0), op(JEQ, 1, 0, 0), op(RET, 0, 0, no), op(RET, 0, 0, ALLOW)]);
    }
    when(
        libc::SYS_socket,
        vec![
            arg(0),
            op(JEQ, 0, 5, CUDA_SOCKET.0),
            arg(1),
            op(JEQ, 0, 3, CUDA_SOCKET.1),
            arg(2),
            op(JEQ, 0, 1, CUDA_SOCKET.2),
            op(RET, 0, 0, ALLOW),
            op(RET, 0, 0, no),
        ],
    );
    // the one option CUDA sets: who is on the other side (nobody can be)
    when(
        libc::SYS_setsockopt,
        vec![
            arg(1),
            op(JEQ, 0, 3, libc::SOL_SOCKET as u32),
            arg(2),
            op(JEQ, 0, 1, libc::SO_PASSCRED as u32),
            op(RET, 0, 0, ALLOW),
            op(RET, 0, 0, no),
        ],
    );
    let one_of = |n: u32, values: &[u32]| {
        let mut v = vec![arg(n)];
        v.extend(values.iter().flat_map(|k| [op(JEQ, 0, 1, *k), op(RET, 0, 0, ALLOW)]));
        v
    };
    // the attributes of a file (FS_IOC_SETFLAGS, FSSETXATTR), the network cards of a socket (SIOCGIFCONF) and whatever
    // else a descriptor answers to: "not for this device"
    let mut ioctl = one_of(1, &IOCTLS);
    ioctl.extend([
        op(JGE, 1, 0, 256),
        op(RET, 0, 0, ALLOW),
        op(AND, 0, 0, 0xff00),
        op(JEQ, 0, 1, NVIDIA_IOCTL),
        op(RET, 0, 0, ALLOW),
        op(RET, 0, 0, errno(libc::ENOTTY)),
    ]);
    when(libc::SYS_ioctl, ioctl);
    let mut prctl = one_of(0, &PRCTLS);
    prctl.push(op(RET, 0, 0, errno(libc::EINVAL)));
    when(libc::SYS_prctl, prctl);
    for nr in allowed_calls() {
        f.extend([op(JEQ, 0, 1, nr as u32), op(RET, 0, 0, ALLOW)]);
    }
    for (nr, e) in answered_calls() {
        f.extend([op(JEQ, 0, 1, nr as u32), op(RET, 0, 0, errno(e))]);
    }
    f.push(op(RET, 0, 0, errno(libc::ENOSYS)));
    Ok(f)
}

/// Installs a filter on this process for good (needs `no_new_privs`, which Landlock's step has already set).
pub fn install_filter(filter: &[libc::sock_filter]) -> Result<(), String> {
    let prog = libc::sock_fprog { len: filter.len() as u16, filter: filter.as_ptr().cast_mut() };
    // SAFETY: SECCOMP_SET_MODE_FILTER (1) with SECCOMP_FILTER_FLAG_TSYNC (1) reads `prog`, alive for the call
    let r = unsafe { libc::syscall(libc::SYS_seccomp, 1u32, 1u32, &prog as *const libc::sock_fprog) };
    if r != 0 {
        return Err(format!("o kernel não aplicou o seccomp ({})", std::io::Error::last_os_error()));
    }
    Ok(())
}

// ---- proof --------------------------------------------------------------------------------------------------------

/// After isolating: tries what must not work. Any success is a refusal to train.
fn self_check(policy: &Policy, inside: &[(&Path, Vec<PathBuf>)], parent: u32) -> Result<(), String> {
    let bad = |what: String| Err(format!("a conferência falhou: {what} ainda funciona"));
    for (name, family, kind) in [
        ("socket de rede IPv4", libc::AF_INET, libc::SOCK_STREAM),
        ("socket de rede IPv6", libc::AF_INET6, libc::SOCK_DGRAM),
        ("socket unix", libc::AF_UNIX, libc::SOCK_STREAM),
        ("socket netlink", libc::AF_NETLINK, libc::SOCK_RAW),
    ] {
        // SAFETY: plain syscall; the process ends if it returns a descriptor
        if unsafe { libc::socket(family, kind, 0) } >= 0 {
            return bad(name.into());
        }
    }
    inert_socket()?;
    let mut closed: Vec<PathBuf> = policy.must_not_read.iter().chain(&policy.must_not_open).cloned().collect();
    closed.extend(["/proc".into(), "/proc/self/net/dev".into(), "/proc/thread-self/net/dev".into(), "/sys/fs/cgroup".into(), format!("/proc/{parent}/environ").into(), format!("/proc/{parent}/mem").into()]);
    for p in &closed {
        if opens(p, libc::O_RDONLY) {
            return bad(format!("ler {}", p.display()));
        }
    }
    for (folder, files) in inside {
        if files.iter().any(|f| opens(f, libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK)) {
            return bad(format!("ler um arquivo dentro de {}", folder.display()));
        }
    }
    for p in &policy.must_not_write {
        // an unnamed file: nothing is left behind if it does work
        if opens(p, libc::O_TMPFILE | libc::O_WRONLY) {
            return bad(format!("escrever em {}", p.display()));
        }
    }
    // a call no list knows, and an attribute of a file that can be read
    // SAFETY: plain syscalls; the first has no meaning in any kernel, the second writes nothing (size 0)
    let (unknown, xattr) = unsafe {
        let last = || std::io::Error::last_os_error().raw_os_error();
        let a = (libc::syscall(1000), last());
        (a, (libc::getxattr(c"/usr".as_ptr(), c"user.x".as_ptr(), std::ptr::null_mut(), 0), last()))
    };
    if unknown != (-1, Some(libc::ENOSYS)) || xattr != (-1, Some(libc::ENOTSUP)) {
        return bad("chamada fora da lista".into());
    }
    let status = std::fs::read_to_string("/proc/self/status").map_err(|e| format!("/proc/self/status: {e}"))?;
    let field = |k: &str| status.lines().find_map(|l| l.strip_prefix(k)).map(str::trim);
    if field("NoNewPrivs:") != Some("1") || field("Seccomp:") != Some("2") {
        return Err("o processo não está com no_new_privs e seccomp".into());
    }
    Ok(())
}

/// CUDA's socket exists, and reaches nothing: no name after `bind`, not listening after `listen`, and connecting,
/// accepting, sending and receiving refused.
fn inert_socket() -> Result<(), String> {
    // SAFETY: plain syscalls on a descriptor opened and closed here, with buffers that outlive the calls
    unsafe {
        let fd = libc::socket(CUDA_SOCKET.0 as i32, CUDA_SOCKET.1 as i32, CUDA_SOCKET.2 as i32);
        if fd < 0 {
            return Err(format!("o socket local que o CUDA exige não abre ({})", std::io::Error::last_os_error()));
        }
        let mut addr: libc::sockaddr_un = std::mem::zeroed();
        addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
        for (d, b) in addr.sun_path.iter_mut().skip(1).zip(b"kalango-train-conferencia") {
            *d = *b as libc::c_char;
        }
        let size = std::mem::size_of_val(&addr) as libc::socklen_t;
        let p = (&raw const addr).cast::<libc::sockaddr>();
        libc::bind(fd, p, size);
        let mut name: libc::sockaddr_un = std::mem::zeroed();
        let mut len = size;
        let named = libc::getsockname(fd, (&raw mut name).cast(), &mut len) != 0 || len as usize > std::mem::size_of::<libc::sa_family_t>();
        libc::listen(fd, 1);
        let mut listening: libc::c_int = 1;
        let mut n = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
        let listens = libc::getsockopt(fd, libc::SOL_SOCKET, libc::SO_ACCEPTCONN, (&raw mut listening).cast(), &mut n) != 0 || listening != 0;
        let refused = |r: isize| r < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
        let mut byte = 0u8;
        let b = (&raw mut byte).cast::<libc::c_void>();
        let none = std::ptr::null_mut();
        let inert = refused(libc::connect(fd, p, size) as isize)
            && refused(libc::accept4(fd, none, std::ptr::null_mut(), 0) as isize)
            && refused(libc::send(fd, b, 1, libc::MSG_NOSIGNAL | libc::MSG_DONTWAIT))
            && refused(libc::recv(fd, b, 1, libc::MSG_DONTWAIT));
        libc::close(fd);
        if named || listens || !inert {
            return Err("a conferência falhou: o socket local do CUDA não está inerte".into());
        }
    }
    Ok(())
}

fn opens(p: &Path, flags: i32) -> bool {
    let Ok(c) = CString::new(p.as_os_str().as_bytes()) else { return false };
    // SAFETY: open(2) on a valid C string; a descriptor, if any, is closed at once
    unsafe {
        let fd = libc::open(c.as_ptr(), flags | libc::O_CLOEXEC, 0o600);
        if fd >= 0 {
            libc::close(fd);
        }
        fd >= 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_old_landlock_is_refused_with_the_reason() {
        assert!(abi_is_enough(MIN_LANDLOCK_ABI).is_ok());
        let e = abi_is_enough(MIN_LANDLOCK_ABI - 1).unwrap_err();
        assert!(e.contains("versão 5") && e.contains("6.12"), "{e}");
    }

    /// Runs the filter like the kernel does, on (arch, nr, arguments).
    fn eval(f: &[libc::sock_filter], arch: u32, nr: u32, args: [u32; 3]) -> u32 {
        let (mut a, mut pc) = (0u32, 0usize);
        loop {
            let i = f[pc];
            pc += 1;
            let jump = |yes: bool| usize::from(if yes { i.jt } else { i.jf });
            match i.code {
                LD_ABS => a = match i.k { 0 => nr, 4 => arch, 16 => args[0], 24 => args[1], 32 => args[2], k => panic!("offset {k}") },
                JEQ => pc += jump(a == i.k),
                JGE => pc += jump(a >= i.k),
                JSET => pc += jump(a & i.k != 0),
                AND => a &= i.k,
                RET => return i.k,
                c => panic!("{c:#x}"),
            }
        }
    }

    #[test]
    fn the_filter_answers_each_call_as_written() {
        let f = training_filter().unwrap();
        let run = |nr: libc::c_long, arg: u32| eval(&f, AUDIT_ARCH, nr as u32, [arg, 0, 0]);
        assert_eq!(run(libc::SYS_read, 0), ALLOW);
        assert_eq!(run(libc::SYS_execve, 0), ALLOW);
        assert_eq!(run(libc::SYS_sched_setaffinity, 0), ALLOW);
        assert_eq!(run(libc::SYS_sched_setaffinity, 1234), errno(libc::EPERM));
        let second = |nr: libc::c_long, a: [u32; 3]| eval(&f, AUDIT_ARCH, nr as u32, a);
        // the requests seen in a training run, and no other
        for ok in [0x5401, 0x5413, 0x5451, 0x19, 0x4b, 0x3000_0001, 0x3000_0002, 0xc020_462a, 0xc90046c8] {
            assert_eq!(second(libc::SYS_ioctl, [3, ok, 0]), ALLOW, "{ok:#x}");
        }
        // SETFLAGS (64 and 32 bits), FSSETXATTR, GETFLAGS, SIOCGIFCONF, SIOCGIFADDR, TIOCSTI, TIOCLINUX, FICLONE
        for no in [0x4008_6602, 0x4004_6602, 0x401c_5820, 0x8008_6601, 0x8912, 0x8915, 0x5412, 0x541C, 0x4004_9409] {
            assert_eq!(second(libc::SYS_ioctl, [3, no, 0]), errno(libc::ENOTTY), "{no:#x}");
        }
        assert_eq!(run(libc::SYS_prctl, 15), ALLOW);
        for no in [4, 22, 31, 59, 62, 0x5961_6d61] {
            assert_eq!(run(libc::SYS_prctl, no), errno(libc::EINVAL), "{no}");
        }
        assert_eq!(second(libc::SYS_setsockopt, [3, 1, 16]), ALLOW);
        for no in [[3, 1, 26], [3, 6, 16]] {
            assert_eq!(second(libc::SYS_setsockopt, no), errno(libc::EPERM));
        }
        // threads and children, but no namespace
        assert_eq!(run(libc::SYS_clone, (libc::CLONE_VM | libc::CLONE_THREAD) as u32), ALLOW);
        for ns in [libc::CLONE_NEWUSER, libc::CLONE_NEWNET, libc::CLONE_NEWNS, libc::CLONE_NEWPID, libc::CLONE_NEWCGROUP] {
            assert_eq!(run(libc::SYS_clone, ns as u32), errno(libc::EPERM));
        }
        assert_eq!(run(libc::SYS_prlimit64, 0), ALLOW);
        assert_eq!(run(libc::SYS_prlimit64, 1234), errno(libc::EPERM));
        // one socket and no other
        let socket = |a: i32, b: i32, c: i32| eval(&f, AUDIT_ARCH, libc::SYS_socket as u32, [a as u32, b as u32, c as u32]);
        let (unix, seq) = (libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC);
        assert_eq!(socket(unix, seq, 0), ALLOW);
        for (a, b, c) in [
            (unix, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0),
            (unix, libc::SOCK_DGRAM, 0),
            (unix, seq, 1),
            (libc::AF_INET, seq, 0),
            (libc::AF_INET, libc::SOCK_STREAM, 0),
            (libc::AF_INET6, libc::SOCK_DGRAM, 0),
            (libc::AF_NETLINK, libc::SOCK_RAW, 0),
            (libc::AF_VSOCK, libc::SOCK_STREAM, 0),
        ] {
            assert_eq!(socket(a, b, c), errno(libc::EPERM), "{a} {b} {c}");
        }
        // the same calls by another road
        assert_eq!(eval(&f, 0x4000_0003, libc::SYS_read as u32, [0; 3]), KILL); // i386
        if cfg!(target_arch = "x86_64") {
            assert_eq!(run(libc::SYS_socket | 0x4000_0000, 0), errno(libc::ENOSYS)); // x32
        }
    }

    /// Every number up to well past the newest call, against a list written by hand from the kernel's table (and not from
    /// the code above): a call that enters or leaves the filter has to change here too.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_list_of_calls_is_the_one_reviewed() {
        #[rustfmt::skip]
        let allowed: &[u32] = &[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 32, 33, 34, 35,
            36, 37, 38, 39, 40, 57, 58, 59, 60, 61, 62, 63, 72, 73, 74, 75, 76, 77, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89,
            95, 96, 97, 98, 99, 100, 102, 104, 107, 108, 109, 110, 111, 112, 115, 118, 120, 127, 128, 130, 131, 137, 138, 146,
            147, 149, 150, 158, 186, 201, 202, 204, 213, 217, 218, 219, 221, 228, 229, 230, 231, 232, 233, 234, 237, 238, 239,
            247, 257, 258, 262, 263, 264, 265, 266, 267, 269, 270, 271, 273, 281, 284, 285, 290, 291, 292, 293, 295, 296, 309,
            316, 318, 324, 326, 332, 334, 436, 439, 51, 55,
        ];
        let eperm = [42, 43, 44, 45, 46, 47, 53, 288, 299, 307];
        let done = [49, 50, 90, 91, 92, 93, 94, 132, 235, 260, 261, 268, 280, 452];
        let no_attributes = 188..=199;
        // answered by their arguments, tested above
        let depends = [16, 41, 54, 56, 157, 203, 302];
        let f = training_filter().unwrap();
        for nr in (0..2000).filter(|n| !depends.contains(n)) {
            let want = match nr {
                n if allowed.contains(&n) => ALLOW,
                n if eperm.contains(&n) => errno(libc::EPERM),
                n if done.contains(&n) => errno(0),
                n if no_attributes.contains(&n) => errno(libc::ENOTSUP),
                _ => errno(libc::ENOSYS),
            };
            for a in [0, 1, u32::MAX] {
                assert_eq!(eval(&f, AUDIT_ARCH, nr, [a; 3]), want, "chamada {nr}");
            }
        }
    }

    fn policy_with(read: Vec<PathBuf>, never: Vec<PathBuf>, not_whole: Vec<PathBuf>) -> Policy {
        Policy { version: POLICY_VERSION, read, must_not_read: never, must_not_open: not_whole, ..Default::default() }
    }

    #[test]
    fn no_entry_touches_what_must_stay_closed() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        for p in ["casa/.ssh/chaves", "casa/.cache/hf/hub", "casa/dados"] {
            std::fs::create_dir_all(root.join(p)).unwrap();
        }
        std::fs::write(root.join("casa/.ssh/id"), "").unwrap();
        std::os::unix::fs::symlink(root.join("casa/dados"), root.join("casa/atalho")).unwrap();
        std::os::unix::fs::symlink(root.join("casa/.ssh"), root.join("chaves")).unwrap();
        let home = root.join("casa");
        let ask = |e: &str| policy_with(vec![root.join(e)], vec![home.join(".ssh"), home.join("nao-existe")], vec![home.clone(), home.join(".cache/hf")]);
        for ok in ["casa/dados", "casa/.cache/hf/hub"] {
            vet(&ask(ok)).unwrap();
        }
        for (e, why) in [
            ("casa/.ssh", "não pode ser aberto"),      // equals
            ("casa/.ssh/id", "não pode ser aberto"),   // lies under
            ("casa/.ssh/chaves", "não pode ser aberto"),
            ("casa", "não pode ser aberto"),           // contains
            ("casa/.cache/hf", "por inteiro"),
            ("casa/.cache", "por inteiro"),
            ("casa/atalho", "atalho"),
            ("casa/dados/../.ssh", "atalho"),
            ("casa/nada", "não existe"),
        ] {
            let p = ask(e);
            assert!(vet(&p).unwrap_err().contains(why), "{e}: {:?}", vet(&p));
            // the same for what can be written or executed
            for q in [Policy { read: vec![], write: p.read.clone(), ..p.clone() }, Policy { read: vec![], execute: p.read.clone(), ..p.clone() }] {
                assert!(vet(&q).is_err(), "{e}");
            }
            let file = root.join("politica.json");
            assert!(write_policy(&p, &file).is_err() && !file.exists());
        }
        // the home folder alone, with nothing else forbidden, and one above it
        for e in ["casa", "."] {
            let e = root.join(e).canonicalize().unwrap();
            assert!(vet(&policy_with(vec![e], vec![], vec![home.clone()])).unwrap_err().contains("por inteiro"));
        }
        // the forbidden folder named through a link is still the same folder
        assert!(vet(&policy_with(vec![home.join(".ssh/id")], vec![root.join("chaves")], vec![])).is_err());
    }

    #[test]
    fn the_check_finds_real_files_inside_forbidden_folders() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(d.path().join("a/b")).unwrap();
        std::fs::write(d.path().join("x"), "").unwrap();
        std::fs::write(d.path().join("a/b/y"), "").unwrap();
        std::os::unix::fs::symlink("/etc/passwd", d.path().join("link")).unwrap();
        let mut f = files_inside(d.path());
        f.sort();
        assert_eq!(f, [d.path().join("a/b/y"), d.path().join("x")]);
        // loose, the check does see them open
        let inside = [(d.path(), f)];
        assert!(inside[0].1.iter().all(|p| opens(p, libc::O_RDONLY)));
        assert!(files_inside(&d.path().join("nada")).is_empty());
    }
}
