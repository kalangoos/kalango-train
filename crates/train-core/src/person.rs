//! The person's login password, checked by the system's PAM helper (`unix_chkpwd`, the check the screen lock uses):
//! what a program that drives the desktop, clicks buttons or opens a terminal window does not know.
//!
//! The CLI asks it at a real terminal (`train-cli`'s `person`); the app in a dialog of its own window. A
//! [`PasswordProof`] is what the app's `PersonApproval::from_ui_click` is made from: no proof, no approval. It stays
//! good for [`PROOF_TTL`] (like `sudo`), so a person approving a queue types it once, not per item.
//!
//! Only with the `person-ui`, `person-cli` or `test-person` features (and in this crate's own tests).

use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

/// The system's PAM helper, where distributions put it.
pub const CHKPWD: &[&str] = &["/usr/sbin/unix_chkpwd", "/sbin/unix_chkpwd"];

/// How long a typed password keeps approving (then it is asked again).
pub const PROOF_TTL: Duration = Duration::from_secs(5 * 60);

/// The helper that exists on this system, if any.
pub fn helper() -> Option<&'static Path> {
    CHKPWD.iter().map(Path::new).find(|p| p.exists())
}

/// The system's PAM helper checks the invoking user's own password (it refuses any other user).
pub fn password_ok(user: &str, password: &str, helper: &Path) -> Result<bool, String> {
    let mut child = std::process::Command::new(helper)
        .args([user, "nonull"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("{}: {e}", helper.display()))?;
    {
        let mut stdin = child.stdin.take().ok_or("sem entrada para o verificador de senha")?;
        stdin.write_all(password.as_bytes()).map_err(|e| e.to_string())?;
        stdin.write_all(&[0]).map_err(|e| e.to_string())?;
    }
    Ok(child.wait().map_err(|e| e.to_string())?.success())
}

/// The user this process runs as (from the system's user table, not from `$USER`).
pub fn login_name() -> Result<String, String> {
    // SAFETY: getpwuid returns a pointer into static storage, read at once and copied.
    unsafe {
        let pw = libc::getpwuid(libc::getuid());
        if pw.is_null() {
            return Err("usuário desconhecido".into());
        }
        Ok(std::ffi::CStr::from_ptr((*pw).pw_name).to_string_lossy().into_owned())
    }
}

/// Why a typed password gave no proof.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum PasswordError {
    #[error("senha errada")]
    Wrong,
    #[error("o verificador de senha do sistema (unix_chkpwd) não existe: nada pode ser aprovado")]
    NoHelper,
    #[error("a senha não pôde ser conferida: {0}")]
    System(String),
}

/// The person typed her login password and the system accepted it, at a moment. It holds no password; its fields
/// are private, so it only comes from [`PasswordProof::check`] (or the test constructors, behind `test-person`).
#[derive(Clone, Debug)]
pub struct PasswordProof {
    user: String,
    /// When it stops approving: typed + [`PROOF_TTL`].
    until: Instant,
}

impl PasswordProof {
    /// Checks `password` against the login of the user this process runs as.
    pub fn check(password: &str) -> Result<PasswordProof, PasswordError> {
        let user = login_name().map_err(PasswordError::System)?;
        let helper = helper().ok_or(PasswordError::NoHelper)?;
        if !password_ok(&user, password, helper).map_err(PasswordError::System)? {
            return Err(PasswordError::Wrong);
        }
        Ok(PasswordProof { user, until: Instant::now() + PROOF_TTL })
    }

    /// The login name the password belongs to (the approver).
    pub fn user(&self) -> &str {
        &self.user
    }

    /// Typed less than [`PROOF_TTL`] ago.
    pub fn fresh(&self) -> bool {
        Instant::now() <= self.until
    }

    /// A proof without a password (tests, and the capture harness built with `test-person`).
    #[cfg(any(test, feature = "test-person"))]
    pub fn for_tests(user: &str) -> PasswordProof {
        PasswordProof { user: user.to_owned(), until: Instant::now() + PROOF_TTL }
    }

    /// A proof typed `age` ago (to test that an old one no longer approves).
    #[cfg(any(test, feature = "test-person"))]
    pub fn for_tests_aged(user: &str, age: Duration) -> PasswordProof {
        let typed_then_until = Instant::now() + PROOF_TTL;
        PasswordProof { user: user.to_owned(), until: typed_then_until.checked_sub(age).expect("the clock goes back that far") }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wrong_password_is_refused_by_the_system_helper() {
        let Some(helper) = helper() else {
            panic!("unix_chkpwd ausente: o teste da senha não pode rodar");
        };
        let user = login_name().unwrap();
        assert!(!password_ok(&user, "certamente-nao-e-a-senha-7f3a9c", helper).unwrap());
        assert_eq!(PasswordProof::check("certamente-nao-e-a-senha-7f3a9c").unwrap_err(), PasswordError::Wrong);
    }

    #[test]
    fn a_proof_is_good_for_a_few_minutes_only() {
        assert!(PasswordProof::for_tests("ana").fresh());
        assert!(!PasswordProof::for_tests_aged("ana", PROOF_TTL + Duration::from_secs(1)).fresh());
    }
}
