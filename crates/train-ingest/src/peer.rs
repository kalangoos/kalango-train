//! Conferência do par do socket Unix (`SO_PEERCRED`).

use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;

/// Uid do processo do outro lado, como o kernel o registrou ao conectar.
pub fn peer_uid(s: &UnixStream) -> std::io::Result<u32> {
    peer(s).map(|p| p.0)
}

/// Uid and PID of the process on the other side when it connected (PID 0: it is in another PID namespace).
pub fn peer(s: &UnixStream) -> std::io::Result<(u32, u32)> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: u32::MAX,
        gid: u32::MAX,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: `cred` e `len` são válidos e do tamanho certo durante a chamada; o fd pertence a `s`.
    let rc = unsafe {
        libc::getsockopt(
            s.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            std::ptr::addr_of_mut!(cred).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok((cred.uid, u32::try_from(cred.pid).unwrap_or(0)))
}

/// Função pura da política: só o mesmo uid do daemon é aceito.
pub fn uid_allowed(peer: u32, allowed: u32) -> bool {
    peer == allowed
}

pub fn current_uid() -> u32 {
    // SAFETY: getuid não tem pré-condições.
    unsafe { libc::getuid() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_is_exact_match() {
        assert!(uid_allowed(1000, 1000));
        assert!(!uid_allowed(0, 1000));
        assert!(!uid_allowed(1001, 1000));
        assert!(!uid_allowed(u32::MAX, 1000));
    }

    #[test]
    fn socketpair_reports_our_uid() {
        let (a, b) = UnixStream::pair().unwrap();
        assert_eq!(peer_uid(&a).unwrap(), current_uid());
        assert_eq!(peer_uid(&b).unwrap(), current_uid());
        assert_eq!(peer(&a).unwrap().1, std::process::id());
    }
}
