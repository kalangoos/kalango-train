//! "Consentimento deste treino": what one training will do, read again from the disk right before asking, and the
//! person's yes. The yes is hers (her password), for this job only: the window hands it to the runner as a
//! `ConsentedJob`, which refuses any file that changed, and puts it in the queue.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use gtk::prelude::*;
use train_runner::checkpoint;
use train_runner::job::JobSpec;

use super::compose::jobs_kind;
use super::cycle::mark;
use super::dialog::{self, Dialog};
use super::settings::background;
use super::widgets::{self, button, hbox, icon_tight, vbox, wrapping, Kind, BANNER_ICON};
use super::{Ctx, Nav, Section};
use crate::compose::{self, Review};
use crate::cycle::{self, Paths};
use crate::i18n::{tr, trf};
use crate::jobs;
use crate::queue::{self, Order};
use crate::vm::{self, thousands, Tone};

/// Reads the job again and asks. `named`: the person may name the model (a run trained again keeps the default name).
pub fn open(ctx: &Rc<Ctx>, spec: JobSpec, named: bool) {
    start(ctx, move |dir| compose::review(dir, spec, ""), named.then(String::new), None);
}

/// Goes on with the run `run`, which stopped, in another run: its newest whole point is found and read on a thread, then
/// she is asked. `from` waits meanwhile.
pub fn open_resume(ctx: &Rc<Ctx>, run: String, from: &gtk::Button) {
    let (dir, me, b, said) = (ctx.data_dir.clone(), ctx.clone(), from.clone(), from.label());
    from.set_sensitive(false);
    from.set_label(tr("Checking the saved point…"));
    background(
        move || compose::review_resume(&dir, &run, "").map(|r| (r, cycle::next_name(&Paths::for_data(&dir)))),
        move |r: Result<(Review, String), String>| {
            b.set_sensitive(true);
            b.set_label(said.as_deref().unwrap_or_default());
            match r {
                Ok((r, next)) => ask(&me, r, next, None, None),
                Err(e) => me.toast(&e, Tone::Error),
            }
        },
    );
}

/// A job a closed window left in the queue: checked whole again, then asked again.
pub fn open_left(ctx: &Rc<Ctx>, id: u64) {
    if let Some((spec, name)) = queue::asking(id) {
        start(ctx, move |dir| compose::review(dir, spec, ""), Some(name), Some(id));
    }
}

fn start(ctx: &Rc<Ctx>, read: impl FnOnce(&Path) -> Result<Review, String> + Send + 'static, name: Option<String>, left: Option<u64>) {
    let (dir, me) = (ctx.data_dir.clone(), ctx.clone());
    background(
        move || {
            let next = cycle::next_name(&Paths::for_data(&dir));
            read(&dir).map(|r| (r, next))
        },
        move |r| match r {
            Ok((r, next)) => ask(&me, r, next, name.as_deref(), left),
            Err(e) => me.toast(&e, Tone::Error),
        },
    );
}

fn ask(ctx: &Rc<Ctx>, r: Review, next: String, called: Option<&str>, left: Option<u64>) {
    let d = Dialog::open(
        ctx,
        tr("Consent to this training"),
        tr("It is for this run only. If the dataset, the settings or the model change, you are asked again."),
        if r.resumes.is_some() { tr("Consent and resume") } else { tr("Consent and train") },
        Kind::Primary,
    );
    d.yes.set_widget_name("consentir");
    d.content.set_spacing(10);

    let facts = vbox(6);
    facts.add_css_class("card");
    facts.add_css_class("facts");
    let card = r.export.card.as_ref();
    let (train, validation) = (r.check.train, r.check.validation);
    let own = r.check.approved.saturating_sub(r.check.outside);
    let mut rows = Vec::new();
    if let Some(f) = &r.resumes {
        rows.push((tr("Resumes"), resumed(f)));
    }
    rows.extend([
        (tr("Exact dataset"), card.map_or(r.export.name.clone(), |c| format!("{} · v{}", c.dataset, c.version))),
        (
            tr("Items"),
            trf(
                "{n} ({train} training · {validation} validation)",
                &[("n", thousands((train + validation) as i64)), ("train", thousands(train as i64)), ("validation", thousands(validation as i64))],
            ),
        ),
        (tr("Origin"), trf("yours {own} · from outside {outside}", &[("own", thousands(own as i64)), ("outside", thousands(r.check.outside as i64))])),
        (tr("Personal data"), tr("replaced by markers, and reviewed by you").to_owned()),
        (tr("Training"), format!("{} · {}", jobs_kind(&r.spec), r.base.short())),
        (
            tr("Base model"),
            trf("revision {revision} · {n} files checked", &[("revision", r.model.revision.chars().take(12).collect()), ("n", r.model.files.len().to_string())]),
        ),
    ]);
    if !r.images.is_empty() {
        rows.push((tr("Images"), thousands(r.images.len() as i64)));
    }
    if let Some(q) = r.spec.qat {
        rows.push(("QAT", q.name().to_owned()));
    }
    if !r.spec.rewards.is_empty() {
        rows.push((tr("Code that runs"), r.spec.rewards.iter().map(|r| r.function.clone()).collect::<Vec<_>>().join(" · ")));
    }
    rows.push((tr("Settings"), compose::settings(&r.spec).iter().map(|(k, v)| format!("{k}\u{a0}{v}")).collect::<Vec<_>>().join(" · ")));
    rows.push((
        tr("GPU time"),
        r.seconds.map_or_else(|| tr("not measured yet for this type").to_owned(), |s| trf("~{time}, from the last run of this type", &[("time", jobs::span(s.round() as u64))])),
    ));
    for (k, v) in rows {
        facts.append(&widgets::kv(k, &v));
    }
    d.append(&facts);
    d.append(&hashes(&r));

    if let Some(asked) = r.asked_batch {
        let b = widgets::Banner::new(
            Tone::Warn,
            "alert",
            tr("The batch is smaller than asked"),
            &trf("A batch of {n} does not fit in the memory that is free now. You consent to {fit}, and it trains with that.", &[("n", asked.to_string()), ("fit", r.spec.batch.to_string())]),
        );
        d.append(&b.root);
    }

    let chips = widgets::Wrap::new(6);
    chips.add(&mark(tr("runs on this computer"), Tone::Ok, Some("shield")));
    chips.add(&mark(tr("isolated · network: none"), Tone::Ok, Some("lock")));
    if let Some(f) = &r.check.frozen {
        chips.add(&mark(trf("evaluation: {name}", &[("name", f.clone())]), Tone::Info, Some("lock")));
    }
    d.append(&chips.root);

    let name = dialog::entry(called.unwrap_or_default());
    name.set_widget_name("nome-modelo");
    name.set_placeholder_text(Some(&next));
    name.set_max_length(train_export::registry::NAME_MAX as i32);
    let named = dialog::field(tr("Name of the new model (optional)"), &name);
    if called.is_some() {
        d.append(&named);
    }

    let licence = vbox(0);
    d.append(&licence);
    let r = Rc::new(RefCell::new(r));
    draw_licence(ctx, &d, &r, &licence);

    // captures only: the sheet as it is after the password, with nothing recorded
    if super::compose::captured("registrado") {
        named.set_visible(false);
        registered(ctx, &d);
        return;
    }
    let c = ctx.clone();
    d.on_yes(move |d| {
        let mut review = r.borrow().clone();
        review.name = name.text().to_string();
        let (ctx, d, named) = (c.clone(), d.clone(), named.clone());
        super::password::with_proof(&c, tr("Training on this dataset is your consent: the data, the base model and its licence."), move |proof| {
            let who = match crate::actions::person(&proof) {
                Ok(w) => w,
                Err(e) => return d.refuse(&e),
            };
            d.yes.set_sensitive(false);
            // hashing the files takes a moment
            let dir = ctx.data_dir.clone();
            background(
                move || {
                    let job = compose::consent(&review, who)?;
                    queue::add(&dir, Order { job, export: review.export, name: review.name })?;
                    if let Some(id) = left {
                        queue::remove(id);
                    }
                    Ok::<(), String>(())
                },
                move |o| match o {
                    Ok(()) => {
                        named.set_visible(false);
                        registered(&ctx, &d);
                    }
                    Err(e) => d.refuse(&e),
                },
            );
        });
    });
    d.cancel.grab_focus();
}

/// The point really used: when the newest one is damaged it is an older one than the button said, and this says so.
fn resumed(f: &checkpoint::Found) -> String {
    let n = |n: u64| thousands(n as i64);
    let run = crate::monitor::dir_name(&f.run);
    let mut s = trf("{run}, from step {n}, with a batch of {batch}, the same as before", &[("run", run), ("n", n(f.step())), ("batch", f.batch().to_string())]);
    if let Some(newer) = checkpoint::offer(&f.run).filter(|o| *o != f.step()) {
        s.push_str(". ");
        s.push_str(&trf("The point of step {n} is damaged and was not used.", &[("n", n(newer))]));
    }
    s
}

/// The SHA-256 of every file of the job, closed until asked for.
fn hashes(r: &Review) -> gtk::Expander {
    let all = compose::pinned(r);
    let text = all.iter().map(|(name, h)| format!("{h}  {name}")).collect::<Vec<_>>().join("\n");
    let sw = gtk::ScrolledWindow::new();
    sw.set_hscrollbar_policy(gtk::PolicyType::Never);
    sw.set_propagate_natural_height(true);
    sw.set_max_content_height(180);
    sw.set_child(Some(&super::cycle::code_block(&text, "text2")));
    let x = gtk::Expander::new(Some(&trf("Files you consent to, with their SHA-256 ({n})", &[("n", all.len().to_string())])));
    x.add_css_class("t12");
    x.set_widget_name("consentir-arquivos");
    x.set_child(Some(&sw));
    x
}

/// The licence's row: accepted when, or the way to read and accept it. Without it there is no training.
fn draw_licence(ctx: &Rc<Ctx>, d: &Rc<Dialog>, r: &Rc<RefCell<Review>>, at: &gtk::Box) {
    widgets::clear(at);
    let (base, licence) = {
        let r = r.borrow();
        (r.base.clone(), r.licence.clone())
    };
    let row = hbox(8);
    row.add_css_class("banner");
    let (tone, icon, text, action) = match &licence {
        Some(l) if l.accepted_ns.is_some() => {
            let when = vm::day_clock(l.accepted_ns.unwrap_or(0), crate::vm::now_ns());
            ("ok", "check", trf("Licence of {model} accepted {when}.", &[("model", base.short().into()), ("when", when)]), Some(tr("See the text")))
        }
        Some(_) => ("warn", "alert", trf("The licence of {model} was not accepted yet. Read it and accept it to go on.", &[("model", base.short().into())]), Some(tr("Read"))),
        None => ("error", "alert", trf("The licence file of {model} is not with its weights, or cannot be read as plain text, and training needs you to accept it.", &[("model", base.short().into())]), None),
    };
    row.add_css_class(tone);
    row.append(&icon_tight(icon, 12, BANNER_ICON, &[match tone {
        "ok" => "ok-fg",
        "warn" => "warn-fg",
        _ => "error-fg",
    }]));
    let t = wrapping(&text, &["t12"]);
    t.set_hexpand(true);
    t.set_valign(gtk::Align::Center);
    row.append(&t);
    d.yes.set_sensitive(licence.as_ref().is_some_and(|l| l.accepted_ns.is_some()));
    if let (Some(action), Some(l)) = (action, licence) {
        let b = button(action, Kind::Flat);
        b.set_widget_name("licenca-ler");
        let (ctx, d, r, at) = (ctx.clone(), Rc::downgrade(d), r.clone(), at.downgrade());
        b.connect_clicked(move |_| {
            let (d, r, at, ctx2) = (d.clone(), r.clone(), at.clone(), ctx.clone());
            read_licence(&ctx, base.id, l.clone(), move |now| {
                r.borrow_mut().licence = Some(now);
                if let (Some(d), Some(at)) = (d.upgrade(), at.upgrade()) {
                    draw_licence(&ctx2, &d, &r, &at);
                }
            });
        });
        row.append(&b);
    }
    at.append(&row);
}

/// The licence's whole text; the button accepts this very text, in the person's name.
fn read_licence(ctx: &Rc<Ctx>, base: &'static str, l: compose::Licence, accepted: impl Fn(compose::Licence) + 'static) {
    let short = base.rsplit('/').next().unwrap_or(base);
    let done = l.accepted_ns.is_some();
    let d = Dialog::open(ctx, &trf("Licence of {model}", &[("model", short.into())]), "", if done { tr("Close") } else { tr("I read it and accept") }, if done { Kind::Secondary } else { Kind::Primary });
    d.yes.set_widget_name("licenca-aceitar");
    d.cancel.set_visible(!done);
    let sw = gtk::ScrolledWindow::new();
    sw.set_hscrollbar_policy(gtk::PolicyType::Never);
    sw.set_propagate_natural_height(true);
    sw.set_max_content_height(420);
    sw.set_child(Some(&super::cycle::code_block(&l.text, "text2")));
    d.append(&sw);
    let (c, accepted) = (ctx.clone(), Rc::new(accepted));
    d.on_yes(move |d| {
        if done {
            return d.close();
        }
        let (ctx, d, l, accepted) = (c.clone(), d.clone(), l.clone(), accepted.clone());
        super::password::with_proof(&c, tr("Accepting the licence is yours to do: it binds whoever uses the model."), move |proof| {
            let saved = crate::actions::person(&proof).and_then(|who| compose::accept_licence(&ctx.data_dir, base, &l.text, &who).map(|_| who.ts_ns()));
            match saved {
                Ok(ns) => {
                    d.close();
                    accepted(compose::Licence { accepted_ns: Some(ns), ..l });
                }
                Err(e) => d.refuse(&e),
            }
        });
    });
}

/// The consent is recorded: the sheet keeps what was agreed to, says when, and shows where the training is now.
fn registered(ctx: &Rc<Ctx>, d: &Rc<Dialog>) {
    let when = vm::day_clock(vm::now_ns(), vm::now_ns());
    let b = widgets::Banner::new(
        Tone::Ok,
        "check",
        tr("Consent recorded"),
        &trf("Recorded {when} in the trail of consents. The training enters the queue and starts when the GPU has room, while this window is open.", &[("when", when)]),
    );
    let go = button(tr("Open Jobs"), Kind::Primary);
    go.set_widget_name("consentimento-abrir");
    let (c, g) = (ctx.clone(), Rc::downgrade(d));
    go.connect_clicked(move |_| {
        if let Some(d) = g.upgrade() {
            d.close();
        }
        c.go(Nav::Page(Section::Training, Some("jobs")));
    });
    b.actions.append(&go);
    b.set_narrow(ctx.layout.get() == super::Layout::Narrow);
    d.append(&b.root);
    d.yes.set_visible(false);
    d.cancel.set_label(tr("Close"));
    go.grab_focus();
}
