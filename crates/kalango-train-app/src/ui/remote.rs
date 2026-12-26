//! Treino › Backends remotos: a card for each place a job could run. Only this computer runs one; for the others the
//! page writes their files and says that it sends nothing.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use gtk::glib;
use gtk::prelude::*;

use super::cycle::{card_title, empty_page, mark, plain_card, CyclePage};
use super::export::heading;
use super::settings::background;
use super::traces::scrolled;
use super::widgets::{self, button, hbox, label, vbox, wrapping, Kind};
use super::{dialog, Ctx, Layout, Nav, Section};
use crate::i18n::{tr, trf};
use crate::remote::{self, Where, Written};
use crate::vm::Tone;

struct Page {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    sub: String,
    /// The card switched on, and what was typed in each.
    on: RefCell<Option<Where>>,
    typed: RefCell<HashMap<&'static str, Vec<String>>>,
    said: RefCell<Option<Said>>,
}

#[derive(Clone)]
enum Said {
    Writing,
    Written(Written),
    Refused(String),
}

pub fn remote_page(ctx: &Rc<Ctx>, sub: &str) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let on = std::env::var("KALANGO_TRAIN_CAPTURA_REMOTO").ok().filter(|_| cfg!(feature = "test-geometry"));
    let on = on.and_then(|k| Where::ALL.into_iter().find(|w| w.key() == k));
    if on.is_some() && ctx.composed.borrow().is_none() {
        // the pictures open this page without passing by Compor
        let m = crate::compose::Machine::read(&ctx.data_dir);
        let c = crate::compose::check(&crate::compose::Draft::new(crate::compose::Trainer::SftLora, &m), &m);
        ctx.composed.replace(c.ready().then(|| c.spec.clone()));
    }
    let me = Rc::new(Page { ctx: ctx.clone(), root: root.clone(), sub: sub.to_owned(), on: RefCell::new(on), typed: RefCell::default(), said: RefCell::default() });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.render();
        }
    });
    CyclePage { root, relayout: Rc::new(move || me.render()), home: Rc::new(|| {}) }
}

impl Page {
    fn later(self: &Rc<Self>) {
        let me = self.clone();
        glib::idle_add_local_once(move || me.render());
    }

    fn render(self: &Rc<Self>) {
        empty_page(&self.ctx, &self.root);
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        let col = vbox(14);
        col.add_css_class("page");
        let top = hbox(8);
        top.append(&heading(tr("Remote backends"), &self.sub));
        let off = mark(tr("all off"), Tone::Neutral, Some("lock"));
        off.set_valign(gtk::Align::Center);
        off.set_margin_end(4);
        top.append(&off);
        col.append(&top);
        let b = self.banner();
        b.set_narrow(narrow);
        col.append(&b.root);

        let grid = gtk::Grid::new();
        grid.set_row_spacing(10);
        grid.set_column_spacing(10);
        grid.set_halign(if narrow { gtk::Align::Fill } else { gtk::Align::Start });
        let mut cards = vec![local()];
        cards.extend(Where::ALL.into_iter().map(|w| self.card(w, narrow)));
        for (i, c) in cards.iter().enumerate() {
            let i = i as i32;
            c.set_valign(gtk::Align::Start);
            c.set_hexpand(narrow);
            c.set_size_request(if narrow { -1 } else if self.ctx.layout.get() == Layout::Wide { 520 } else { 400 }, -1);
            if narrow {
                grid.attach(c, 0, i, 1, 1);
            } else {
                grid.attach(c, i % 2, i / 2, 1, 1);
            }
        }
        col.append(&grid);
        self.root.append(&scrolled(&col));
    }

    fn banner(self: &Rc<Self>) -> widgets::Banner {
        match (&*self.said.borrow(), *self.on.borrow()) {
            (Some(Said::Written(w)), _) => {
                let names: Vec<String> = w.files.iter().filter_map(|f| Some(f.file_name()?.to_string_lossy().into_owned())).collect();
                widgets::Banner::new(
                    Tone::Ok,
                    "check",
                    tr("Files written; nothing was sent"),
                    &trf("{files}, in {folder}. Submitting them, and copying the dataset there, is up to you.", &[("files", names.join(", ")), ("folder", w.folder.display().to_string())]),
                )
            }
            (Some(Said::Refused(e)), _) => widgets::Banner::new(Tone::Error, "alert", tr("The files were not written"), e),
            (said, Some(w)) => {
                let writing = matches!(said, Some(Said::Writing));
                let spec = self.ctx.composed.borrow().clone();
                let Some(spec) = spec else {
                    let b = widgets::Banner::new(Tone::Info, "info", tr("Compose the job first"), tr("The files describe the job open in Compose, once it has no errors."));
                    let go = button(tr("Compose job"), Kind::Primary);
                    go.set_widget_name("remoto-compor");
                    let ctx = self.ctx.clone();
                    go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("compose"))));
                    b.actions.append(&go);
                    return b;
                };
                let set = spec.train_path.parent().and_then(|d| d.file_name()).unwrap_or_default().to_string_lossy().into_owned();
                let b = widgets::Banner::new(
                    Tone::Warn,
                    "cloud",
                    tr("The data would leave this computer"),
                    &trf(
                        "Kalango Train only writes the files for {place}, of the job {name} on {set}. Whoever submits them sends the dataset and the base model there. It was never verified end to end: that needs an account or a cluster.",
                        &[("place", w.title().into()), ("name", crate::plain::shown(&spec.name)), ("set", crate::plain::shown(&set))],
                    ),
                );
                let yes = button(tr("I understand, write the files"), Kind::Primary);
                yes.set_widget_name("remoto-escrever");
                yes.set_sensitive(!writing);
                let me = Rc::downgrade(self);
                yes.connect_clicked(move |_| {
                    if let Some(me) = me.upgrade() {
                        me.write(w, spec.clone());
                    }
                });
                let no = button(tr("Cancel"), Kind::Flat);
                let me = Rc::downgrade(self);
                no.connect_clicked(move |_| {
                    if let Some(me) = me.upgrade() {
                        me.on.replace(None);
                        me.later();
                    }
                });
                b.actions.append(&yes);
                b.actions.append(&no);
                b
            }
            _ => widgets::Banner::new(
                Tone::Info,
                "lock",
                tr("Everything is local"),
                tr("Kalango Train trains only on this computer. For the others it writes the files that a job there needs, and sends nothing."),
            ),
        }
    }

    fn write(self: &Rc<Self>, w: Where, spec: train_runner::job::JobSpec) {
        let typed = self.typed.borrow().get(w.key()).cloned().unwrap_or_else(|| w.asks().iter().map(|a| a.value.to_owned()).collect());
        let b = match w.backend(&typed) {
            Ok(b) => b,
            Err(e) => {
                self.said.replace(Some(Said::Refused(e)));
                return self.later();
            }
        };
        self.said.replace(Some(Said::Writing));
        self.later();
        let dir = self.ctx.data_dir.clone();
        let me = self.clone();
        background(
            move || remote::write(&dir, &spec, &b),
            move |r| {
                me.said.replace(Some(match r {
                    Ok(w) => Said::Written(w),
                    Err(e) => Said::Refused(e),
                }));
                me.render();
            },
        );
    }

    fn card(self: &Rc<Self>, w: Where, narrow: bool) -> gtk::Box {
        let on = *self.on.borrow() == Some(w);
        let c = plain_card(8);
        let head = hbox(8);
        head.append(&card_title(w.title()));
        let s = gtk::Switch::new();
        s.set_active(on);
        s.set_valign(gtk::Align::Center);
        s.set_widget_name(&format!("remoto-{}", w.key()));
        s.update_property(&[gtk::accessible::Property::Label(w.title())]);
        let me = Rc::downgrade(self);
        s.connect_active_notify(move |s| {
            if let Some(me) = me.upgrade() {
                me.on.replace(s.is_active().then_some(w));
                me.said.replace(None);
                me.later();
            }
        });
        head.append(&s);
        c.append(&head);
        let chips = widgets::Wrap::new(6);
        let leaves = || mark(tr("data leaves"), Tone::Error, Some("cloud"));
        let (text, keys) = match w {
            Where::Slurm => {
                chips.add(&mark(tr("script: written here"), Tone::Ok, None));
                chips.add(&mark(tr("submission: not verified"), Tone::Warn, Some("alert")));
                (tr("Writes the sbatch script with the same settings of liquid-finetune. Submitting and following it needs a cluster."), "slurm: job_name, nodes, gpus_per_node…")
            }
            Where::Modal => {
                chips.add(&mark(tr("not verified"), Tone::Warn, Some("alert")));
                chips.add(&mark(tr("needs an account"), Tone::Error, None));
                (tr("GPU in the cloud. Writes the job file; the account and its token stay with you."), "modal: app_name, gpu, timeout")
            }
            Where::Kubernetes => {
                chips.add(&mark(tr("YAML: written here"), Tone::Ok, None));
                chips.add(&mark(tr("submission: not verified"), Tone::Warn, Some("alert")));
                (tr("Writes the RayJob in YAML. Submitting it needs a cluster and a large image."), "kuberay: image, namespace, worker_replicas…")
            }
        };
        chips.add(&leaves());
        c.append(&wrapping(text, &["text2", "t12"]));
        c.append(&chips.root);
        if on {
            c.append(&self.form(w, narrow));
        } else {
            c.append(&label(keys, &["mono", "dim", "t11"]));
        }
        c
    }

    fn form(self: &Rc<Self>, w: Where, narrow: bool) -> gtk::Grid {
        let g = gtk::Grid::new();
        g.set_row_spacing(8);
        g.set_column_spacing(8);
        g.set_column_homogeneous(true);
        let asks = w.asks();
        let typed = self.typed.borrow().get(w.key()).cloned().unwrap_or_else(|| asks.iter().map(|a| a.value.to_owned()).collect());
        for (i, (a, t)) in asks.iter().zip(&typed).enumerate() {
            let e = dialog::entry(t);
            e.set_widget_name(&format!("remoto-{}-{}", w.key(), a.key));
            if !a.needed {
                e.set_placeholder_text(Some(tr("optional")));
            }
            let (me, all) = (Rc::downgrade(self), typed.clone());
            e.connect_changed(move |e| {
                if let Some(me) = me.upgrade() {
                    let mut m = me.typed.borrow_mut();
                    m.entry(w.key()).or_insert_with(|| all.clone())[i] = e.text().to_string();
                }
            });
            let (x, y) = if narrow { (0, i as i32) } else { (i as i32 % 2, i as i32 / 2) };
            g.attach(&dialog::field(a.name, &e), x, y, 1, 1);
        }
        g
    }
}

fn local() -> gtk::Box {
    let c = plain_card(8);
    let head = hbox(8);
    head.append(&card_title(tr("Local (1 GPU)")));
    let s = gtk::Switch::new();
    s.set_active(true);
    s.set_sensitive(false);
    s.set_valign(gtk::Align::Center);
    s.update_property(&[gtk::accessible::Property::Label(tr("Local (1 GPU)"))]);
    head.append(&s);
    c.append(&head);
    c.append(&wrapping(tr("The trainer on this computer's GPU. It is the only backend verified here."), &["text2", "t12"]));
    let chips = widgets::Wrap::new(6);
    chips.add(&mark(tr("runs here"), Tone::Ok, Some("check")));
    chips.add(&mark(tr("isolated · network: none"), Tone::Ok, Some("lock")));
    c.append(&chips.root);
    c.append(&label(tr("(no backend block)"), &["mono", "dim", "t11"]));
    c
}
