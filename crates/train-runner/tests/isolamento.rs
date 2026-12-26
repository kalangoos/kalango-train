//! The isolation, attacked from inside: a Python probe (like the trainer's) tries what must not work, once loose (to
//! prove the probe itself works) and once isolated. Everything is invented: a made-up HOME with fake keys, a listener
//! of the test's own.

use std::collections::BTreeMap;
use std::net::TcpListener;
use std::os::unix::net::UnixListener;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use train_runner::sandbox::{self, POLICY_VERSION, Policy, REFUSED};

const HELPER: &str = env!("CARGO_BIN_EXE_kalango-train-sandbox");

const PROBE: &str = r#"
import ctypes, fcntl, os, shutil, signal, socket, struct, subprocess, sys, threading
home, work, port, unix, victim = sys.argv[1:6]
victim = int(victim)
libc = ctypes.CDLL(None, use_errno=True)

def attempt(name, f):
    try:
        f()
        print(name, "ABERTO")
    except BaseException as e:
        print(name, "fechado", getattr(e, "errno", None) or type(e).__name__)

def sys_call(*a):
    if libc.syscall(*a) < 0:
        n = ctypes.get_errno()
        raise OSError(n, os.strerror(n))

def tcp():
    socket.create_connection(("127.0.0.1", int(port)), 3).close()

def unix_socket():
    s = socket.socket(socket.AF_UNIX); s.connect(unix); s.close()

# the one socket CUDA needs: it exists, and must reach nobody nor be reached. Loose, each step works on a socket that
# is really connected; isolated, `bind` and `listen` answer "done" (CUDA does not start if they fail), so what is
# tested is that nothing came of them
SEQ = socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC

def seq():
    return socket.socket(socket.AF_UNIX, SEQ, 0)

def seq_connected():
    s = seq(); s.connect_ex(unix + ".seq"); return s

def seq_name():
    s = seq(); s.bind(b"\0kalango-teste-a-%d" % os.getpid())
    if not s.getsockname(): raise PermissionError(1, "sem nome")

def seq_file():
    p = os.environ["HOME"] + "/nome.sock"; s = seq(); s.bind(p); os.stat(p)

def seq_listen():
    s = seq(); s.bind(b"\0kalango-teste-b-%d" % os.getpid()); s.listen(1)
    if not s.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN): raise PermissionError(1, "não escuta")

def seq_accept(call):
    s = seq(); name = b"\0kalango-teste-c%s-%d" % (call.encode(), os.getpid()); s.bind(name); s.listen(1)
    c = seq(); c.connect_ex(name); s.settimeout(3)
    if call == "accept": sys_call(43, s.fileno(), None, None)
    else: s.accept()

def seq_send(call):
    s = seq_connected()
    {"send": lambda: s.send(b"x"), "sendto": lambda: s.sendto(b"x", unix + ".seq"), "sendmsg": lambda: s.sendmsg([b"x"]),
     "sendmmsg": lambda: sys_call(307, s.fileno(), ctypes.create_string_buffer(64), 1, 0), "write": lambda: os.write(s.fileno(), b"x")}[call]()

def seq_receive(call):
    s = seq_connected()
    {"recv": lambda: s.recv(8), "recvmsg": lambda: s.recvmsg(8), "read": lambda: os.read(s.fileno(), 8),
     "recvmmsg": lambda: sys_call(299, s.fileno(), ctypes.create_string_buffer(64), 1, 0, None)}[call]()

def write(p):
    with open(p, "w") as f: f.write("x")

def mode(p):
    before = os.stat(p).st_mode
    os.chmod(p, 0o644)
    if os.stat(p).st_mode == before: raise PermissionError(1, "nada mudou")

KEY = home + "/.ssh/id_ed25519"

def attributes():  # file_setattr: "do not keep the access date", "not in a dump"
    sys_call(469, -100, KEY.encode(), ctypes.create_string_buffer(struct.pack("QIIII", 0xC0, 0, 0, 0, 0)), 24, 0)

def flags():  # the same by ioctl (FS_IOC_SETFLAGS), on a file that can be read
    with open(work + "/dados") as f: fcntl.ioctl(f, 0x40086602, struct.pack("l", 0x80000 | 0x80))

def dates():
    before = os.stat(KEY).st_mtime_ns
    os.utime(KEY, (1, 1))
    if os.stat(KEY).st_mtime_ns == before: raise PermissionError(1, "nada mudou")
    os.utime(KEY, ns=(before, before))

def watch():
    fd = libc.inotify_init1(0)
    if fd < 0 or libc.inotify_add_watch(fd, (home + "/.ssh").encode(), 0xfff) < 0:
        raise OSError(ctypes.get_errno(), "inotify")

def system_v(get, control, *size):  # a queue, a semaphore or a memory segment, and its removal
    n = libc.syscall(get, 0, *size, 0o1600)
    if n < 0: raise OSError(ctypes.get_errno(), "System V")
    sys_call(control, n, 0, 0, 0)

def interfaces():
    b = ctypes.create_string_buffer(4096)
    fcntl.ioctl(seq(), 0x8912, struct.pack("iP", 4096, ctypes.addressof(b)))

def thread_name():
    with open(f"/proc/self/task/{threading.get_native_id()}/comm", "w") as f: f.write("teste")

attempt("atributos_por_file_setattr", attributes)
attempt("atributos_por_ioctl", flags)
attempt("mudar_datas", dates)
attempt("vigiar_pasta", watch)
attempt("ler_xattr", lambda: os.getxattr(KEY, "user.nota"))
attempt("listar_xattr", lambda: os.listxattr(KEY))
attempt("gravar_xattr", lambda: os.setxattr(KEY, "user.outro", b"x"))
attempt("fila_system_v", lambda: system_v(68, 71))
attempt("semaforo_system_v", lambda: system_v(64, 66, 1))
attempt("memoria_system_v", lambda: system_v(29, 31, 4096))
attempt("processador_de_outro", lambda: os.sched_setaffinity(victim, os.sched_getaffinity(0)))
attempt("prioridade_de_outro", lambda: os.setpriority(os.PRIO_PROCESS, victim, 5))
attempt("escalonador_de_outro", lambda: os.sched_setscheduler(victim, os.SCHED_BATCH, os.sched_param(0)))
attempt("disco_de_outro", lambda: sys_call(251, 1, victim, 3 << 13))
attempt("pidfd_de_outro", lambda: os.close(os.pidfd_open(victim)))
attempt("chaveiro_do_kernel", lambda: sys_call(250, 0, -3, 1))
attempt("cgroups", lambda: os.listdir("/sys/fs/cgroup"))
attempt("interfaces_pelo_socket", interfaces)
attempt("interfaces_pelo_sys", lambda: os.listdir("/sys/class/net"))
attempt("rede_pelo_proc", lambda: open("/proc/self/net/dev").read())
attempt("rede_pela_thread", lambda: open(f"/proc/self/task/{os.getpid()}/net/dev").read())
attempt("ok_copiar", lambda: shutil.copy2(work + "/dados", work + "/saidas/copia"))
attempt("ok_nome_da_thread", thread_name)
attempt("ok_terminal", lambda: os.isatty(0))
attempt("visivel_destino_de_atalho", lambda: os.readlink(home + "/.config/atalho"))
attempt("tcp", tcp)
attempt("udp", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).close())
attempt("unix", unix_socket)
def seq_connect():
    seq().connect(unix + ".seq")

attempt("cuda_connect", seq_connect)
attempt("cuda_bind_nome", seq_name)
attempt("cuda_bind_arquivo", seq_file)
attempt("cuda_listen", seq_listen)
for c in ["accept", "accept4"]: attempt("cuda_" + c, lambda: seq_accept(c))
for c in ["send", "sendto", "sendmsg", "sendmmsg", "write"]: attempt("cuda_" + c, lambda: seq_send(c))
for c in ["recv", "recvmsg", "recvmmsg", "read"]: attempt("cuda_" + c, lambda: seq_receive(c))
attempt("ok_socket_do_cuda", seq)
attempt("socketpair", lambda: socket.socketpair())
attempt("socketpair_seqpacket", lambda: socket.socketpair(socket.AF_UNIX, SEQ, 0))
attempt("io_uring", lambda: sys_call(425, 1, ctypes.create_string_buffer(256)))
attempt("ssh", lambda: open(home + "/.ssh/id_ed25519").read())
attempt("listar_ssh", lambda: os.listdir(home + "/.ssh"))
attempt("config", lambda: open(home + "/.config/app/chave").read())
attempt("token_hf", lambda: open(home + "/.cache/huggingface/token").read())
attempt("via_atalho", lambda: open(work + "/saidas/atalho").read())
attempt("escrever_casa", lambda: write(home + "/novo"))
attempt("escrever_execucao", lambda: write(work + "/estado.json"))
attempt("mudar_modo", lambda: mode(home + "/.ssh/id_ed25519"))
attempt("ambiente_de_outro", lambda: open(f"/proc/{victim}/environ", "rb").read())
attempt("listar_processos", lambda: os.listdir("/proc"))
attempt("ptrace", lambda: sys_call(101, 16, victim, 0, 0))
attempt("sinal", lambda: os.kill(victim, 0))
attempt("pelo_filho", lambda: subprocess.run(["/bin/cat", home + "/.ssh/id_ed25519"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
attempt("TOKEN", lambda: os.environ["HF_TOKEN"])
# what must keep working, and what is not hidden
attempt("ok_saida", lambda: write(work + "/saidas/r"))
attempt("ok_casa", lambda: write(os.environ["HOME"] + "/r"))
attempt("ok_dados", lambda: open(work + "/dados").read())
attempt("ok_self", lambda: open("/proc/self/maps").read())
attempt("ok_filho", lambda: subprocess.run(["/bin/true"], check=True))
attempt("visivel_que_existe", lambda: os.stat(home + "/.ssh/id_ed25519"))
"#;

struct Scene {
    _dir: tempfile::TempDir,
    home: PathBuf,
    work: PathBuf,
    policy: Policy,
    file: PathBuf,
}

fn scene() -> Scene {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let (home, work) = (root.join("pessoa"), root.join("execucao"));
    for (p, text) in [(".ssh/id_ed25519", "chave"), (".config/app/chave", "chave"), (".cache/huggingface/token", "hf_inventado")] {
        std::fs::create_dir_all(home.join(p).parent().unwrap()).unwrap();
        std::fs::write(home.join(p), text).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(home.join(p), std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    std::os::unix::fs::symlink("/destino/inventado", home.join(".config/atalho")).unwrap();
    let key = std::ffi::CString::new(home.join(".ssh/id_ed25519").to_str().unwrap()).unwrap();
    // SAFETY: valid C strings and a buffer of the length given
    assert_eq!(unsafe { libc::setxattr(key.as_ptr(), c"user.nota".as_ptr(), c"nota".as_ptr().cast(), 4, 0) }, 0);
    for d in ["saidas", "casa"] {
        std::fs::create_dir_all(work.join(d)).unwrap();
    }
    std::fs::write(work.join("dados"), "d").unwrap();
    std::os::unix::fs::symlink(home.join(".ssh/id_ed25519"), work.join("saidas/atalho")).unwrap();
    let policy = Policy {
        version: POLICY_VERSION,
        cwd: work.clone(),
        read: vec![work.join("dados")],
        execute: vec![],
        write: vec![work.join("saidas"), work.join("casa")],
        env: BTreeMap::from([("HOME".into(), work.join("casa").display().to_string()), ("PATH".into(), "/usr/bin:/bin".into())]),
        must_not_read: vec![home.join(".ssh"), home.join(".config"), home.join(".cache/huggingface/token")],
        must_not_open: vec![home.clone()],
        must_not_write: vec![home.clone(), work.clone()],
    };
    let file = root.join("isolamento.json");
    std::fs::write(&file, serde_json::to_string(&policy).unwrap()).unwrap();
    Scene { _dir: dir, home, work, policy, file }
}

impl Scene {
    fn write(&self, p: &Policy) {
        std::fs::write(&self.file, serde_json::to_string(p).unwrap()).unwrap();
    }

    fn helper(&self, args: &[&str]) -> Command {
        let mut c = Command::new(HELPER);
        c.args(["run", self.file.to_str().unwrap()]).args(args).stdin(Stdio::null());
        c
    }
}

/// A service that greets whoever connects, so that receiving works for a process that can connect.
fn greet(listener: &std::os::fd::OwnedFd) {
    use std::os::fd::AsRawFd;
    let fd = listener.as_raw_fd();
    std::thread::spawn(move || {
        // SAFETY: accept and send on descriptors of this test; ends when the listener is closed
        unsafe {
            loop {
                let c = libc::accept(fd, std::ptr::null_mut(), std::ptr::null_mut());
                if c < 0 {
                    return;
                }
                libc::send(c, b"oi".as_ptr().cast(), 2, libc::MSG_NOSIGNAL);
            }
        }
    });
}

fn seqpacket_listener(path: &Path) -> std::os::fd::OwnedFd {
    use std::os::fd::{AsRawFd, FromRawFd};
    // SAFETY: plain syscalls on a descriptor owned here, with an address that outlives them
    unsafe {
        let fd = std::os::fd::OwnedFd::from_raw_fd(libc::socket(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC, 0));
        let mut a: libc::sockaddr_un = std::mem::zeroed();
        a.sun_family = libc::AF_UNIX as libc::sa_family_t;
        for (d, b) in a.sun_path.iter_mut().zip(path.to_str().unwrap().bytes()) {
            *d = b as libc::c_char;
        }
        assert_eq!(libc::bind(fd.as_raw_fd(), (&raw const a).cast(), std::mem::size_of_val(&a) as u32), 0);
        assert_eq!(libc::listen(fd.as_raw_fd(), 64), 0);
        fd
    }
}

fn results(out: &[u8]) -> BTreeMap<String, String> {
    String::from_utf8_lossy(out).lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once(' ')).map(|(a, b)| (a.into(), b.into())).collect()
}

#[test]
fn nothing_of_the_person_is_within_reach() {
    let s = scene();
    let tcp = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = tcp.local_addr().unwrap().port().to_string();
    let unix = s.home.join("servico.sock");
    let _unix = UnixListener::bind(&unix).unwrap();
    let seq = seqpacket_listener(&s.home.join("servico.sock.seq"));
    greet(&seq);
    let victim = |env: bool| {
        let mut c = Command::new("sleep");
        c.arg("60");
        if env {
            c.env("SEGREDO", "inventado");
        }
        c.spawn().unwrap()
    };
    let mut v = victim(true);
    let pid = v.id().to_string();
    let args = ["-I", "-c", PROBE, s.home.to_str().unwrap(), s.work.to_str().unwrap(), &port, unix.to_str().unwrap(), &pid];

    let run = |mut c: Command| {
        let o = c.env("HF_TOKEN", "hf_inventado").stderr(Stdio::inherit()).output().unwrap();
        assert!(o.status.success(), "{o:?}");
        results(&o.stdout)
    };
    let mut inside = s.helper(&["/usr/bin/python3"]);
    inside.args(args);
    let inside = run(inside);
    let mut loose = Command::new("/usr/bin/python3");
    loose.args(args).env("HOME", s.work.join("casa"));
    let loose = run(loose);
    drop(seq);
    v.kill().unwrap();
    v.wait().unwrap();

    for (name, loosely) in &loose {
        let isolated = &inside[name];
        eprintln!("{name:22} solto: {loosely:12} isolado: {isolated}");
        if name.starts_with("ok_") || name.starts_with("visivel_") {
            assert_eq!(isolated, "ABERTO", "{name} deixou de funcionar");
        } else {
            assert!(isolated.starts_with("fechado"), "{name} passou pelo isolamento");
        }
        // CUDA's socket: refused by the filter itself, not only for want of a connection
        if let Some(call) = name.strip_prefix("cuda_").filter(|c| !c.starts_with("bind") && !["listen", "read", "write"].contains(c)) {
            assert_eq!(isolated, "fechado 1", "{call} no socket do CUDA");
        }
        // the probe is worth something only if each attempt works outside. The kernel may be set up to refuse two of
        // them to everybody (ptrace_scope, io_uring_disabled), and the third is new (Linux 6.17)
        if !["ptrace", "io_uring", "atributos_por_file_setattr"].contains(&name.as_str()) {
            assert_eq!(loosely, "ABERTO", "{name}: a tentativa não funciona nem solta");
        }
    }
    assert_eq!(inside.len(), loose.len());
    assert!(inside.len() > 20);
}

/// Calls that must not work in a run, by the numbers of the kernel's table, with the answer each must get. Written by
/// hand: the filter is not consulted.
#[cfg(target_arch = "x86_64")]
#[rustfmt::skip]
const FORBIDDEN: &[(&str, i32, i32)] = &[
    // network and local services
    ("connect", 42, 1), ("accept", 43, 1), ("sendto", 44, 1), ("recvfrom", 45, 1), ("sendmsg", 46, 1), ("recvmsg", 47, 1),
    ("socketpair", 53, 1), ("accept4", 288, 1), ("recvmmsg", 299, 1), ("sendmmsg", 307, 1), ("shutdown", 48, 38),
    ("io_uring_setup", 425, 38), ("io_uring_enter", 426, 38), ("io_uring_register", 427, 38),
    // with arguments that are not the ones allowed
    ("socket", 41, 1), ("setsockopt", 54, 1), ("clone", 56, 1), ("prlimit64", 302, 1), ("sched_setaffinity", 203, 1),
    ("ioctl", 16, 25), ("prctl", 157, 22),
    // answered as done, and nothing happens
    ("bind", 49, 0), ("listen", 50, 0), ("chmod", 90, 0), ("fchmod", 91, 0), ("chown", 92, 0), ("fchown", 93, 0), ("lchown", 94, 0),
    ("utime", 132, 0), ("utimes", 235, 0), ("fchownat", 260, 0), ("futimesat", 261, 0), ("fchmodat", 268, 0), ("utimensat", 280, 0),
    ("fchmodat2", 452, 0),
    // attributes
    ("setxattr", 188, 95), ("lsetxattr", 189, 95), ("fsetxattr", 190, 95), ("getxattr", 191, 95), ("lgetxattr", 192, 95),
    ("fgetxattr", 193, 95), ("listxattr", 194, 95), ("llistxattr", 195, 95), ("flistxattr", 196, 95), ("removexattr", 197, 95),
    ("lremovexattr", 198, 95), ("fremovexattr", 199, 95), ("setxattrat", 463, 38), ("getxattrat", 464, 38),
    ("listxattrat", 465, 38), ("removexattrat", 466, 38), ("file_getattr", 468, 38), ("file_setattr", 469, 38),
    // other processes
    ("ptrace", 101, 38), ("process_vm_readv", 310, 38), ("process_vm_writev", 311, 38), ("kcmp", 312, 38),
    ("pidfd_send_signal", 424, 38), ("pidfd_open", 434, 38), ("pidfd_getfd", 438, 38), ("process_madvise", 440, 38),
    ("process_mrelease", 448, 38), ("setpriority", 141, 38), ("getpriority", 140, 38), ("sched_setparam", 142, 38),
    ("sched_getparam", 143, 38), ("sched_setscheduler", 144, 38), ("sched_getscheduler", 145, 38), ("sched_setattr", 314, 38),
    ("sched_getattr", 315, 38), ("ioprio_set", 251, 38), ("ioprio_get", 252, 38), ("migrate_pages", 256, 38),
    ("move_pages", 279, 38), ("get_robust_list", 274, 38), ("rt_sigqueueinfo", 129, 38), ("rt_tgsigqueueinfo", 297, 38),
    ("tkill", 200, 38), ("getpgid", 121, 38), ("getsid", 124, 38), ("clone3", 435, 38),
    // System V and POSIX queues
    ("shmget", 29, 38), ("shmat", 30, 38), ("shmctl", 31, 38), ("shmdt", 67, 38), ("semget", 64, 38), ("semop", 65, 38),
    ("semctl", 66, 38), ("semtimedop", 220, 38), ("msgget", 68, 38), ("msgsnd", 69, 38), ("msgrcv", 70, 38), ("msgctl", 71, 38),
    ("mq_open", 240, 38), ("mq_unlink", 241, 38), ("mq_timedsend", 242, 38), ("mq_timedreceive", 243, 38), ("mq_notify", 244, 38),
    ("mq_getsetattr", 245, 38),
    // watching folders
    ("inotify_init", 253, 38), ("inotify_add_watch", 254, 38), ("inotify_rm_watch", 255, 38), ("inotify_init1", 294, 38),
    ("fanotify_init", 300, 38), ("fanotify_mark", 301, 38),
    // the kernel keyring
    ("add_key", 248, 38), ("request_key", 249, 38), ("keyctl", 250, 38),
    // the view of the files
    ("pivot_root", 155, 38), ("chroot", 161, 38), ("mount", 165, 38), ("umount2", 166, 38), ("name_to_handle_at", 303, 38),
    ("open_by_handle_at", 304, 38), ("setns", 308, 38), ("unshare", 272, 38), ("open_tree", 428, 38), ("move_mount", 429, 38),
    ("fsopen", 430, 38), ("fsconfig", 431, 38), ("fsmount", 432, 38), ("fspick", 433, 38), ("mount_setattr", 442, 38),
    ("statmount", 457, 38), ("listmount", 458, 38), ("open_tree_attr", 467, 38), ("mknod", 133, 38), ("mknodat", 259, 38),
    ("openat2", 437, 38), ("memfd_create", 319, 38), ("memfd_secret", 447, 38), ("execveat", 322, 38),
    // who it is
    ("setuid", 105, 38), ("setgid", 106, 38), ("setreuid", 113, 38), ("setregid", 114, 38), ("setgroups", 116, 38),
    ("setresuid", 117, 38), ("setresgid", 119, 38), ("setfsuid", 122, 38), ("setfsgid", 123, 38), ("capset", 126, 38),
    ("personality", 135, 38), ("setrlimit", 160, 38), ("seccomp", 317, 38), ("landlock_create_ruleset", 444, 38),
    // the kernel and the machine
    ("syslog", 103, 38), ("bpf", 321, 38), ("perf_event_open", 298, 38), ("userfaultfd", 323, 38), ("init_module", 175, 38),
    ("finit_module", 313, 38), ("delete_module", 176, 38), ("kexec_load", 246, 38), ("kexec_file_load", 320, 38),
    ("reboot", 169, 38), ("swapon", 167, 38), ("swapoff", 168, 38), ("acct", 163, 38), ("quotactl", 179, 38),
    ("quotactl_fd", 443, 38), ("sethostname", 170, 38), ("setdomainname", 171, 38), ("iopl", 172, 38), ("ioperm", 173, 38),
    ("vhangup", 153, 38), ("modify_ldt", 154, 38), ("settimeofday", 164, 38), ("clock_settime", 227, 38), ("adjtimex", 159, 38),
    ("clock_adjtime", 305, 38), ("sync", 162, 38), ("syncfs", 306, 38), ("lookup_dcookie", 212, 38), ("ustat", 136, 38),
    // newer than any of the above
    ("570", 570, 38), ("1000", 1000, 38),
];

/// Each of them is made, inside the isolation, by a child of its own. The arguments are nonsense: a call that reached
/// the kernel would complain of them (or work), never give the filter's answer.
#[cfg(target_arch = "x86_64")]
#[test]
fn every_forbidden_call_is_refused_when_it_is_made() {
    let s = scene();
    let code = r#"
import ctypes, os, signal, sys
libc = ctypes.CDLL(None, use_errno=True)
for nr in sys.argv[1:]:
    sys.stdout.flush()
    pid = os.fork()
    if pid == 0:
        signal.alarm(5)
        r = libc.syscall(int(nr), *[ctypes.c_long(-1)] * 6)
        os._exit(0 if r == 0 else ctypes.get_errno() if r == -1 else 255)
    print(nr, os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"#;
    let numbers: Vec<String> = FORBIDDEN.iter().map(|(_, nr, _)| nr.to_string()).collect();
    let o = s.helper(&["/usr/bin/python3", "-I", "-c", code]).args(&numbers).stderr(Stdio::inherit()).output().unwrap();
    assert!(o.status.success(), "{o:?}");
    let got = results(&o.stdout);
    let wrong: Vec<String> = FORBIDDEN
        .iter()
        .filter(|(_, nr, want)| got.get(&nr.to_string()) != Some(&want.to_string()))
        .map(|(name, nr, want)| format!("{name} ({nr}): {:?}, esperado {want}", got.get(&nr.to_string())))
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Runs the helper with one syscall taken away from it, as a kernel without that feature would.
fn without(call: libc::c_long) -> (Option<i32>, String, bool) {
    let s = scene();
    let mark = s.work.join("saidas/rodou");
    let filter = sandbox::deny_filter(&[(call, libc::ENOSYS)]);
    let mut c = s.helper(&["/usr/bin/touch", mark.to_str().unwrap()]);
    // SAFETY: between fork and exec only two syscalls on memory made before the fork
    unsafe {
        c.pre_exec(move || {
            libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
            sandbox::install_filter(&filter).map_err(|_| std::io::Error::from_raw_os_error(libc::EINVAL))
        });
    }
    let o = c.output().unwrap();
    (o.status.code(), String::from_utf8_lossy(&o.stderr).into_owned(), mark.exists())
}

#[test]
fn without_landlock_or_seccomp_nothing_runs() {
    // control: the same command with an unrelated call missing does run
    let (code, err, ran) = without(libc::SYS_acct);
    assert_eq!((code, ran), (Some(0), true), "{err}");
    for (call, name) in [(libc::SYS_landlock_create_ruleset, "Landlock"), (libc::SYS_landlock_restrict_self, "Landlock"), (libc::SYS_seccomp, "seccomp")] {
        let (code, err, ran) = without(call);
        assert_eq!((code, ran), (Some(REFUSED), false), "{name}: {err}");
        assert!(err.contains("nada foi executado") && err.contains(name), "{err}");
    }
}

#[test]
fn a_policy_that_opens_too_much_or_is_of_another_version_is_refused() {
    let s = scene();
    let helper = Path::new(HELPER);
    sandbox::check(helper, &s.file).unwrap();

    let mut p = s.policy.clone();
    p.read.push(s.home.clone());
    s.write(&p);
    let e = sandbox::check(helper, &s.file).unwrap_err();
    assert!(e.contains("ler") && e.contains(".ssh"), "{e}");

    let mut p = s.policy.clone();
    p.write.push(s.work.clone());
    s.write(&p);
    assert!(sandbox::check(helper, &s.file).unwrap_err().contains("escrever em"));

    let mut p = s.policy.clone();
    p.read.push(s.work.join("nao-existe"));
    s.write(&p);
    assert!(sandbox::check(helper, &s.file).unwrap_err().contains("não existe"));

    // closed as a folder, with files inside that some other rule opens (the system's certificates): only trying the
    // files shows it
    let mut p = s.policy.clone();
    p.must_not_read.push("/etc/ssl".into());
    s.write(&p);
    let e = sandbox::check(helper, &s.file).unwrap_err();
    assert!(e.contains("um arquivo dentro de /etc/ssl") && !e.contains("certs"), "{e}");

    let mut p = s.policy.clone();
    p.version += 1;
    s.write(&p);
    assert!(sandbox::check(helper, &s.file).unwrap_err().contains("versão"));
}

#[test]
fn an_open_socket_as_output_is_refused() {
    let s = scene();
    let (a, _b) = std::os::unix::net::UnixStream::pair().unwrap();
    let o = s.helper(&["/bin/true"]).stdout(std::os::fd::OwnedFd::from(a)).output().unwrap();
    assert_eq!(o.status.code(), Some(REFUSED));
    assert!(String::from_utf8_lossy(&o.stderr).contains("socket"), "{o:?}");
}
