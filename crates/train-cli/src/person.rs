//! Who may approve from the command line: the person, at a terminal she opened, who also knows her own password.
//!
//! Fail closed. Every check must pass, in this order, before the confirmation is even asked:
//! 1. stdin and stdout are terminals, and this process is the terminal's foreground job;
//! 2. the terminal's session leader (the shell the terminal started) was started by a program on an **allowlist**,
//!    identified by its executable (`/proc/PID/exe`, not by the name a process gives itself): a terminal emulator,
//!    `sshd`, `login` or `su`. Anything else is refused: `script`, `expect`, `unbuffer`, `systemd-run --pty`, an
//!    agent's pseudo-terminal, and also `tmux` and `screen` (their clients cannot be resolved to a person's window);
//! 3. no process between us and that shell is a known automation driver or coding agent (a second net, by name);
//! 4. the person types **her login password**, without echo, checked by the system's PAM helper
//!    (`unix_chkpwd`, the same check the screen lock uses). A program that drives the desktop and opens a terminal
//!    window still does not know the password.
//!
//! Why not polkit: a polkit action needs a policy file installed by root; the password check through the PAM helper
//! gives the same guarantee (only the person knows the secret) without installing anything. The password check lives
//! in `train_core::person`, shared with the app, whose approvals are a click in its own window plus the same password
//! typed in a dialog (`PersonApproval::from_ui_click` needs that proof).

use std::io::{BufRead, IsTerminal, Write};

use train_core::person::{login_name, password_ok};

/// Executables (file names) allowed to start the shell of an approving terminal.
const LEADER_PARENTS: &[&str] = &[
    "gnome-terminal-server",
    "kgx",
    "ptyxis-agent",
    "ptyxis",
    "konsole",
    "xfce4-terminal",
    "kitty",
    "alacritty",
    "foot",
    "footclient",
    "wezterm-gui",
    "tilix",
    "xterm",
    "urxvt",
    "rxvt",
    "st",
    "terminology",
    "kalango-shell",
    "kalango-terminal",
    "sshd",
    "sshd-session",
    "login",
    "su",
];

/// A second net: drivers that fake a terminal, and coding agents, anywhere between us and the shell.
const AUTOMATION: &[&str] = &[
    "script", "expect", "unbuffer", "socat", "empty", "ptyrun", "pexpect", "tmux", "screen", "claude", "codex", "gemini",
    "cursor-agent", "copilot", "opencode", "aider", "goose", "grok", "agy", "magents",
];

/// One step up the process tree: pid, executable file name, argv words (file names), parent pid.
#[derive(Clone, Debug, PartialEq)]
pub struct Proc {
    pub pid: i32,
    pub exe: String,
    pub argv: Vec<String>,
    pub ppid: i32,
}

fn base(s: &str) -> String {
    s.rsplit('/').next().unwrap_or(s).trim_end_matches(" (deleted)").to_owned()
}

fn read_proc(pid: i32) -> Option<Proc> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let close = stat.rfind(')')?;
    let ppid = stat[close + 1..].split_whitespace().nth(1)?.parse().ok()?;
    // the executable, as the kernel sees it: a process cannot rename this
    let exe = std::fs::read_link(format!("/proc/{pid}/exe")).ok().map(|p| base(&p.to_string_lossy())).unwrap_or_default();
    let cmdline = std::fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    let argv = cmdline.split(|b| *b == 0).filter(|a| !a.is_empty()).take(4).map(|a| base(&String::from_utf8_lossy(a))).collect();
    Some(Proc { pid, exe, argv, ppid })
}

fn ancestry_until(pid: i32, stop: i32) -> Vec<Proc> {
    let mut out = Vec::new();
    let mut p = pid;
    while p > 1 && out.len() < 128 {
        let Some(pr) = read_proc(p) else { break };
        let at_stop = pr.pid == stop;
        p = pr.ppid;
        out.push(pr);
        if at_stop {
            break;
        }
    }
    out
}

fn automation_in(p: &Proc) -> Option<&'static str> {
    std::iter::once(&p.exe).chain(&p.argv).find_map(|w| {
        let w = w.trim_end_matches(".py");
        AUTOMATION.iter().find(|a| w == **a).copied()
    })
}

/// The rules over the process tree (pure, for tests): `chain` is this process up to the terminal's session leader;
/// `leader_parent` is the process that started that shell.
pub fn judge(chain: &[Proc], leader_parent: Option<&Proc>) -> Result<(), String> {
    let refuse = |why: String| Err(format!("aprovar é só para uma pessoa num terminal que ela abriu: {why}"));
    let Some(lp) = leader_parent else {
        return refuse("não achei quem abriu este terminal".into());
    };
    if lp.pid <= 1 || !LEADER_PARENTS.contains(&lp.exe.as_str()) {
        return refuse(format!("este terminal foi aberto por {:?}, que não é uma janela de terminal, sshd, login nem su", lp.exe));
    }
    if let Some(a) = chain.iter().chain(std::iter::once(lp)).find_map(automation_in) {
        return refuse(format!("este comando roda sob {a:?} (automação ou agente)"));
    }
    Ok(())
}

/// Checks 1 to 3 of the module doc (everything but the password).
pub fn require_person_at_terminal() -> Result<(), String> {
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err("aprovar só num terminal, por uma pessoa (nunca por script ou agente)".into());
    }
    // SAFETY: plain syscalls on fd 0 and on this process; no memory is shared.
    let (fg, pgrp, sid) = unsafe { (libc::tcgetpgrp(0), libc::getpgrp(), libc::tcgetsid(0)) };
    if fg < 0 || fg != pgrp {
        return Err("aprovar só com o comando em primeiro plano no terminal".into());
    }
    if sid <= 1 {
        return Err("aprovar só num terminal que controla esta sessão".into());
    }
    let chain = ancestry_until(std::process::id() as i32, sid);
    if chain.last().map(|p| p.pid) != Some(sid) {
        return Err("aprovar só de dentro da sessão do terminal (este processo não descende do shell dele)".into());
    }
    let leader_parent = read_proc(chain.last().map(|p| p.ppid).unwrap_or(0));
    judge(&chain, leader_parent.as_ref())
}

/// Reads a line from the terminal with echo off.
fn read_hidden(prompt: &str) -> Result<String, String> {
    print!("{prompt}");
    std::io::stdout().flush().ok();
    // SAFETY: termios on fd 0 (a terminal, checked by the caller); restored before returning.
    let mut t: libc::termios = unsafe { std::mem::zeroed() };
    if unsafe { libc::tcgetattr(0, &mut t) } != 0 {
        return Err("não consegui ler o terminal".into());
    }
    let old = t;
    t.c_lflag &= !libc::ECHO;
    unsafe { libc::tcsetattr(0, libc::TCSANOW, &t) };
    let mut line = String::new();
    let r = std::io::stdin().lock().read_line(&mut line);
    unsafe { libc::tcsetattr(0, libc::TCSANOW, &old) };
    println!();
    r.map_err(|e| e.to_string())?;
    Ok(line.trim_end_matches(['\n', '\r']).to_owned())
}

/// All four checks: a real terminal she opened, then her password. Returns her login name.
pub fn require_person_with_password() -> Result<String, String> {
    require_person_at_terminal()?;
    let user = login_name()?;
    let helper = train_core::person::helper().ok_or("o verificador de senha do sistema (unix_chkpwd) não existe: aprovar pela CLI não é possível")?;
    let pw = read_hidden(&format!("Senha de {user} (para confirmar que é você): "))?;
    if !password_ok(&user, &pw, helper)? {
        return Err("senha errada: nada foi aprovado".into());
    }
    Ok(user)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(pid: i32, exe: &str, argv: &[&str], ppid: i32) -> Proc {
        Proc { pid, exe: exe.into(), argv: argv.iter().map(|s| s.to_string()).collect(), ppid }
    }

    #[test]
    fn a_terminal_window_or_ssh_passes() {
        let chain = [p(300, "kalango-train", &["kalango-train"], 200), p(200, "zsh", &["-zsh"], 100)];
        assert!(judge(&chain, Some(&p(100, "gnome-terminal-server", &["gnome-terminal-server"], 10))).is_ok());
        assert!(judge(&chain, Some(&p(100, "sshd-session", &["sshd-session"], 1))).is_ok());
        assert!(judge(&chain, Some(&p(100, "kitty", &["kitty"], 10))).is_ok());
    }

    /// Fail closed: anything not on the list, by executable, is refused, whatever name it gives itself.
    #[test]
    fn anything_but_a_known_terminal_opener_is_refused() {
        let chain = [p(300, "kalango-train", &[], 200), p(200, "sh", &["sh", "-c", "kalango-train"], 240)];
        for opener in ["script", "python3.12", "tclsh8.6", "socat", "systemd", "tmux", "screen", "2.1.351", "node", "bash", ""] {
            assert!(judge(&chain, Some(&p(240, opener, &[], 10))).is_err(), "{opener}");
        }
        // a process that calls itself "gnome-terminal-server" but whose executable is python: refused
        assert!(judge(&chain, Some(&p(240, "python3.12", &["gnome-terminal-server"], 10))).is_err());
        assert!(judge(&chain, None).is_err());
        assert!(judge(&chain, Some(&p(1, "gnome-terminal-server", &[], 0))).is_err());
    }

    #[test]
    fn an_agent_inside_a_real_terminal_is_refused() {
        let chain = [p(300, "kalango-train", &[], 250), p(250, "2.1.351", &["claude"], 200), p(200, "zsh", &[], 100)];
        assert!(judge(&chain, Some(&p(100, "gnome-terminal-server", &[], 10))).unwrap_err().contains("claude"));
        let tmux = [p(300, "kalango-train", &[], 200), p(200, "tmux", &["tmux"], 100)];
        assert!(judge(&tmux, Some(&p(100, "gnome-terminal-server", &[], 10))).is_err());
    }

    #[test]
    fn this_test_itself_is_not_a_person() {
        if !std::io::stdin().is_terminal() {
            assert!(require_person_at_terminal().is_err());
            assert!(require_person_with_password().is_err());
        }
    }
}
