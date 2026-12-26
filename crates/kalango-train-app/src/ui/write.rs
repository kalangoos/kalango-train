//! The dialogs where the person writes something new: a score definition ("Nova pontuação"), a score for the open
//! trace, and a version of a prompt ("Nova versão"). The window stays open with what she typed when it is refused.

use std::rc::Rc;
use std::sync::{Arc, Mutex};

use gtk::prelude::*;
use train_core::ScoreValue;
use train_store::registry::{ScoreDef, ScoreKind};

use super::dialog::{entry, Dialog};
use super::widgets::{hbox, vbox, Kind};
use super::Ctx;
use crate::actions::{self, Outcome};
use crate::i18n::{tr, trf};
use crate::vm::Tone;

type Job = Box<dyn FnOnce() -> Outcome + Send>;

/// A dialog with `body` between the text and the buttons. `submit` reads the fields; `done` runs after the write went
/// through. What was refused stays written, with the reason under it.
fn form(
    ctx: &Rc<Ctx>,
    title: &str,
    text: &str,
    body: &gtk::Box,
    submit: impl Fn() -> Result<Job, String> + 'static,
    done: impl Fn() + 'static,
) {
    let d = Dialog::open(ctx, title, text, tr("Save"), Kind::Primary);
    d.append(body);
    let (ctx, done) = (ctx.clone(), Rc::new(done));
    d.on_yes(move |d| {
        let job = match submit() {
            Ok(j) => j,
            Err(e) => return d.refuse(&e),
        };
        d.refuse("");
        d.yes.set_sensitive(false);
        let (d, ctx, done) = (d.clone(), ctx.clone(), done.clone());
        actions::spawn(job, move |o| match o {
            Ok(m) => {
                d.close();
                ctx.toast(&m, Tone::Ok);
                done();
            }
            Err(e) => d.refuse(&e),
        });
    });
    body.child_focus(gtk::DirectionType::TabForward);
}

fn field(body: &gtk::Box, name: &str, w: &impl IsA<gtk::Widget>) -> gtk::Box {
    let f = super::dialog::field(name, w);
    body.append(&f);
    f
}

/// A number as people write it, with a comma or a point.
pub fn number(t: &str) -> Option<f64> {
    t.trim().replace(',', ".").parse().ok().filter(|n: &f64| n.is_finite())
}

/// "Nova pontuação": the definition of a score to give by hand.
pub fn new_score(ctx: &Rc<Ctx>, done: impl Fn() + 'static) {
    let body = vbox(12);
    let name = entry("");
    field(&body, tr("Name"), &name);
    let kind = gtk::DropDown::from_strings(&[tr("Number"), tr("Yes or no"), tr("Category")]);
    super::exact_text::exact_popup(&kind);
    field(&body, tr("Type"), &kind);
    let range = hbox(8);
    range.set_homogeneous(true);
    let (min, max) = (entry("0"), entry("1"));
    field(&range, tr("Minimum"), &min);
    field(&range, tr("Maximum"), &max);
    body.append(&range);
    let cats = entry("");
    let cats_field = field(&body, tr("Categories, separated by commas"), &cats);
    cats_field.set_visible(false);
    kind.connect_selected_notify(move |k| {
        range.set_visible(k.selected() == 0);
        cats_field.set_visible(k.selected() == 2);
    });
    let dir = ctx.data_dir.clone();
    form(
        ctx,
        tr("New score"),
        tr("A score you give by hand, in an open trace. It is yours: it does not approve anything nor change the automatic signals."),
        &body,
        move || {
            let k = match kind.selected() {
                0 => match (number(&min.text()), number(&max.text())) {
                    (Some(min), Some(max)) => ScoreKind::Num { min, max },
                    _ => return Err(tr("Write the minimum and the maximum as numbers.").into()),
                },
                1 => ScoreKind::Bool,
                _ => ScoreKind::Cat(cats.text().split(',').map(str::to_owned).collect()),
            };
            let (dir, name) = (dir.clone(), name.text().to_string());
            Ok(Box::new(move || actions::create_score(&dir, &name, k)))
        },
        done,
    );
}

/// Gives the open trace one of the person's scores; an empty value takes it back.
pub fn give_score(ctx: &Rc<Ctx>, trace: &str, defs: &[ScoreDef], done: impl Fn() + 'static) {
    let body = vbox(12);
    let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
    let pick = gtk::DropDown::from_strings(&names);
    super::exact_text::exact_popup(&pick);
    field(&body, tr("Score to give"), &pick);
    let values = gtk::Stack::new();
    values.set_vhomogeneous(false);
    let mut read: Vec<Box<dyn Fn() -> Option<Option<ScoreValue>>>> = Vec::new();
    for (i, d) in defs.iter().enumerate() {
        let col = vbox(0);
        let options = match &d.kind {
            ScoreKind::Num { min, max } => {
                let e = entry("");
                let range = [("min", min.to_string()), ("max", max.to_string())];
                field(&col, &trf("Value, from {min} to {max}", &range), &e);
                read.push(Box::new(move || {
                    let t = e.text();
                    if t.trim().is_empty() {
                        return Some(None);
                    }
                    number(&t).map(|n| Some(ScoreValue::Num(n)))
                }));
                values.add_named(&col, Some(&i.to_string()));
                continue;
            }
            ScoreKind::Bool => vec![
                (tr("yes").to_owned(), ScoreValue::Bool(true)),
                (tr("no").to_owned(), ScoreValue::Bool(false)),
            ],
            ScoreKind::Cat(c) => c.iter().map(|c| (c.clone(), ScoreValue::Cat(c.clone()))).collect(),
        };
        let texts: Vec<&str> = std::iter::once("—").chain(options.iter().map(|o| o.0.as_str())).collect();
        let dd = gtk::DropDown::from_strings(&texts);
        super::exact_text::exact_popup(&dd);
        field(&col, tr("Value"), &dd);
        read.push(Box::new(move || {
            let at = (dd.selected() as usize).checked_sub(1);
            Some(at.and_then(|i| options.get(i)).map(|o| o.1.clone()))
        }));
        values.add_named(&col, Some(&i.to_string()));
    }
    body.append(&values);
    pick.connect_selected_notify(move |p| values.set_visible_child_name(&p.selected().to_string()));
    let (dir, trace) = (ctx.data_dir.clone(), trace.to_owned());
    let names: Vec<String> = names.into_iter().map(str::to_owned).collect();
    form(
        ctx,
        tr("Give a score"),
        tr("It replaces the value you gave before. Without a value, the score leaves this trace."),
        &body,
        move || {
            let i = pick.selected() as usize;
            let (Some(name), Some(read)) = (names.get(i).cloned(), read.get(i)) else {
                return Err(tr("Pick a score.").into());
            };
            let v = read().ok_or_else(|| tr("Write the value as a number.").to_owned())?;
            let (dir, trace) = (dir.clone(), trace.clone());
            Ok(Box::new(move || actions::give_score(&dir, &trace, &name, v)))
        },
        done,
    );
}

/// "Nova versão": starts from the open version (its name and text). `done` gets the version saved.
pub fn new_prompt_version(
    ctx: &Rc<Ctx>,
    name: &str,
    text: &str,
    done: impl Fn(String, i64) + 'static,
) {
    let body = vbox(12);
    let n = entry(name);
    field(&body, tr("Name"), &n);
    let view = gtk::TextView::new();
    view.set_wrap_mode(gtk::WrapMode::WordChar);
    view.set_monospace(true);
    view.set_accepts_tab(false);
    view.buffer().set_text(text);
    let scroll = gtk::ScrolledWindow::new();
    scroll.set_hscrollbar_policy(gtk::PolicyType::Never);
    scroll.set_min_content_height(198);
    scroll.add_css_class("editor");
    scroll.set_child(Some(&view));
    field(&body, tr("Text"), &scroll);
    let dir = ctx.data_dir.clone();
    let saved: Arc<Mutex<Option<(String, i64)>>> = Arc::default();
    let out = saved.clone();
    form(
        ctx,
        tr("New version"),
        tr("It is kept only in this registry: the agent goes on with the version it uses until you change it there. Personal data and secrets are taken out before saving."),
        &body,
        move || {
            let b = view.buffer();
            let text = b.text(&b.start_iter(), &b.end_iter(), false).to_string();
            let (dir, name, out) = (dir.clone(), n.text().to_string(), out.clone());
            Ok(Box::new(move || {
                let (name, version) = actions::save_prompt(&dir, &name, &text)?;
                let msg = trf("{name} v{version} saved.", &[("name", name.clone()), ("version", version.to_string())]);
                if let Ok(mut o) = out.lock() {
                    *o = Some((name, version));
                }
                Ok(msg)
            }))
        },
        move || {
            let v = saved.lock().ok().and_then(|mut o| o.take());
            if let Some((name, version)) = v {
                done(name, version);
            }
        },
    );
}
