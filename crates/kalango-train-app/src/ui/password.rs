//! "Confirme que é você": the person's login password before the window approves anything in her name (an item, outside
//! content, the collection rules, the settings, a training consent). A program that clicks the window does not know
//! the password; the system's PAM helper checks it (`train_core::person`). The proof is kept a few minutes, so a
//! queue of approvals asks it once.
//!
//! FigCraft: "Diálogo · confirme que é você". Built with the `test-person` feature (the capture harness only), the window takes a
//! test proof instead of asking.
#![cfg_attr(feature = "test-person", allow(unused_imports))]

use std::rc::Rc;

use gtk::prelude::*;
use train_core::person::{PasswordError, PasswordProof};

use super::dialog::Dialog;
use super::widgets::Kind;
use super::Ctx;
use crate::i18n::{tr, trf};

/// Runs `then` with a fresh proof: the one kept from a few minutes ago, or a new one after the dialog. Cancelling the
/// dialog runs nothing.
pub fn with_proof(ctx: &Rc<Ctx>, why: &str, then: impl FnOnce(PasswordProof) + 'static) {
    with_proof_or(ctx, why, then, || {});
}

/// The same, and `cancelled` runs when the person closes the dialog without a proof (a control that changed before
/// asking goes back to what is saved).
pub fn with_proof_or(
    ctx: &Rc<Ctx>,
    why: &str,
    then: impl FnOnce(PasswordProof) + 'static,
    cancelled: impl FnOnce() + 'static,
) {
    let kept = ctx.proof.borrow().clone().filter(PasswordProof::fresh);
    match kept {
        Some(p) => then(p),
        None => ask(ctx, why, then, cancelled),
    }
}

/// The capture harness (`test-person`): a test proof, no dialog.
#[cfg(feature = "test-person")]
fn ask(_ctx: &Rc<Ctx>, _why: &str, then: impl FnOnce(PasswordProof) + 'static, _cancelled: impl FnOnce() + 'static) {
    let user = train_core::person::login_name().unwrap_or_else(|_| "pessoa-de-teste".into());
    then(PasswordProof::for_tests(&user))
}

#[cfg(not(feature = "test-person"))]
fn ask(
    ctx: &Rc<Ctx>,
    why: &str,
    then: impl FnOnce(PasswordProof) + 'static,
    cancelled: impl FnOnce() + 'static,
) {
    let user = train_core::person::login_name().unwrap_or_default();
    let d = Dialog::open(
        ctx,
        tr("Confirm it is you"),
        &trf(
            "{why} Type the login password of {user}. It is checked by the system and kept for a few minutes.",
            &[("why", why.to_owned()), ("user", user)],
        ),
        tr("Confirm"),
        Kind::Primary,
    );
    let entry = gtk::PasswordEntry::new();
    entry.set_widget_name("senha-pessoa");
    entry.add_css_class("input");
    d.append(&entry);
    let then = Rc::new(std::cell::RefCell::new(Some(then)));
    // closed with the action still waiting (Cancel, the X or Escape): it will not run
    let waiting = then.clone();
    d.on_close(move || {
        if waiting.borrow_mut().take().is_some() {
            cancelled();
        }
    });
    let e2 = entry.clone();
    entry.connect_changed(move |e| {
        if !e.text().is_empty() {
            e2.remove_css_class("bad");
        }
    });
    let (yes, e2, ctx) = (d.yes.clone(), entry.clone(), ctx.clone());
    d.on_yes(move |d| {
        let pw = e2.text().to_string();
        e2.set_text("");
        if pw.is_empty() {
            return;
        }
        d.yes.set_sensitive(false);
        let (tx, rx) = async_channel::bounded::<Result<PasswordProof, PasswordError>>(1);
        // the PAM helper can take a few seconds on a wrong password: off the main loop
        std::thread::spawn(move || {
            let _ = tx.send_blocking(PasswordProof::check(&pw));
        });
        let (d, ctx, entry, then) = (d.clone(), ctx.clone(), e2.clone(), then.clone());
        gtk::glib::spawn_future_local(async move {
            let Ok(r) = rx.recv().await else { return };
            match r {
                Ok(p) => {
                    // the password was right, so it is kept; the action runs only if the dialog was not cancelled
                    // while the system checked it (closing it took the action away)
                    *ctx.proof.borrow_mut() = Some(p.clone());
                    // taken before closing, so closing does not count as a cancel
                    let f = then.borrow_mut().take();
                    d.close();
                    if let Some(f) = f {
                        f(p);
                    }
                }
                Err(e) => {
                    entry.add_css_class("bad");
                    d.refuse(&match e {
                        PasswordError::Wrong => tr("Wrong password. Try again.").to_owned(),
                        PasswordError::NoHelper => {
                            tr("The system's password checker (unix_chkpwd) is missing: nothing can be approved.").to_owned()
                        }
                        PasswordError::System(why) => trf("The password could not be checked: {why}", &[("why", why)]),
                    });
                }
            }
        });
    });
    entry.connect_activate(move |_| {
        if yes.is_sensitive() {
            yes.emit_clicked();
        }
    });
    entry.grab_focus();
}
