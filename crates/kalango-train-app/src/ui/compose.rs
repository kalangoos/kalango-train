//! Treino › Compor: one composer for every type of training (`crate::compose`). The steps on the left, the form in the
//! middle, and on the right the job file it makes, what is wrong with it and what it will take of this computer.
//! Nothing runs from here: the last button opens the review, where the person consents.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use gtk::glib;
use gtk::prelude::*;
use train_runner::job::Qat;

use super::cycle::{card_title, empty_page, mark, padded, plain_card, titled_panel, CyclePage};
use super::settings::{background, dropdown};
use super::traces::{panel, scrolled};
use super::widgets::{self, button, hbox, label, meter, vbox, wrapping, Kind};
use super::{dialog, Ctx, Layout, Nav, Section};
use crate::compose::{self, Checked, Draft, Estimate, Field, Fix, Machine, Problem, Trainer, Ty};
use crate::cycle;
use crate::i18n::{tr, trf};
use crate::jobs;
use crate::vm::{thousands, Tone};

const STEPS: usize = 9;

/// Captures only: what the page opens on.
pub(super) fn captured(what: &str) -> bool {
    cfg!(feature = "test-geometry") && std::env::var("KALANGO_TRAIN_CAPTURA_COMPOR").is_ok_and(|v| v == what)
}

struct Composer {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    title: String,
    machine: RefCell<Option<Machine>>,
    draft: RefCell<Option<Draft>>,
    reading: Cell<bool>,
    /// The simple form or the advanced box.
    advanced: Cell<bool>,
    /// The side shows the job file or its summary.
    summary: Cell<bool>,
    /// A narrow window shows one thing at a time: the form, or the job file.
    inside: Cell<bool>,
    step: Cell<usize>,
    /// What follows the typing, filled again without drawing the form again.
    side: RefCell<Option<gtk::Box>>,
    below: RefCell<Option<gtk::Box>>,
    review: RefCell<Option<gtk::Button>>,
    steps: RefCell<Vec<gtk::Button>>,
    sections: RefCell<Vec<(usize, gtk::Widget)>>,
    scroll: RefCell<Option<gtk::ScrolledWindow>>,
}

pub fn compose_page(ctx: &Rc<Ctx>, title: &str) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let me = Rc::new(Composer {
        ctx: ctx.clone(),
        root: root.clone(),
        title: title.to_owned(),
        machine: RefCell::default(),
        draft: RefCell::default(),
        reading: Cell::new(false),
        advanced: Cell::new(captured("avancado")),
        summary: Cell::new(false),
        inside: Cell::new(captured("yaml")),
        step: Cell::new(4),
        side: RefCell::default(),
        below: RefCell::default(),
        review: RefCell::default(),
        steps: RefCell::default(),
        sections: RefCell::default(),
        scroll: RefCell::default(),
    });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.read();
        }
    });
    // the free memory of the GPU changes by itself; the rest is read when the page opens
    let w = Rc::downgrade(&me);
    glib::timeout_add_local(Duration::from_secs(4), move || {
        let Some(me) = w.upgrade() else { return glib::ControlFlow::Break };
        if me.root.is_mapped() {
            me.look_at_gpu();
        }
        glib::ControlFlow::Continue
    });
    let w = Rc::downgrade(&me);
    let home = move || {
        if let Some(me) = w.upgrade() {
            if !captured("yaml") && me.inside.replace(false) {
                me.render();
            }
        }
    };
    CyclePage { root, relayout: Rc::new(move || me.render()), home: Rc::new(home) }
}

/// The profiles that can be checked here; the others have nowhere to run (`Qat::not_here`).
const PROFILES: [Qat; 4] = [Qat::GgufQ4_0, Qat::GgufQ8_0, Qat::NoiseQ4, Qat::NoiseQ8];

fn qat_result(q: Qat) -> &'static str {
    match q {
        Qat::GgufQ4_0 => "Q4_0 · token-embedding F16",
        Qat::GgufQ8_0 => "Q8_0",
        _ => "Q4_K_M",
    }
}

/// A number as the person writes it ("0,1"); the exponent form stays.
fn local(ty: Ty, text: &str) -> String {
    if matches!(ty, Ty::Num(..)) && !text.contains('e') {
        let sep = cycle::decimal(0.5, 1);
        text.replace('.', sep.get(1..2).unwrap_or("."))
    } else {
        text.to_owned()
    }
}

fn gb(mib: u64) -> String {
    trf("{n} GB", &[("n", cycle::decimal(mib as f64 / 1024.0, 1))])
}

fn section(n: usize, text: &str) -> gtk::Label {
    label(&format!("{n} · {text}"), &["card-title"])
}

impl Composer {
    fn read(self: &Rc<Self>) {
        if self.reading.replace(true) {
            return;
        }
        let dir = self.ctx.data_dir.clone();
        let me = Rc::downgrade(self);
        background(
            move || Machine::read(&dir),
            move |m| {
                let Some(me) = me.upgrade() else { return };
                me.reading.set(false);
                let first = me.machine.borrow().is_none();
                let same = me.machine.borrow().as_ref().is_some_and(|was| Machine { gpu: None, disk_free: None, ..was.clone() } == Machine { gpu: None, disk_free: None, ..m.clone() });
                me.keep_draft(&m);
                *me.machine.borrow_mut() = Some(m);
                if same && me.root.first_child().is_some() {
                    me.recheck();
                } else {
                    me.render();
                }
                if first && (captured("revisar") || captured("registrado")) {
                    me.open_review();
                }
            },
        );
    }

    /// The draft stays; an export or a reward that is gone leaves it.
    fn keep_draft(&self, m: &Machine) {
        let mut d = self.draft.borrow_mut();
        match d.as_mut() {
            None => {
                let first = std::env::var("KALANGO_TRAIN_CAPTURA_TIPO").ok().filter(|_| cfg!(feature = "test-geometry")).and_then(|k| Trainer::from_key(&k)).unwrap_or(Trainer::SftLora);
                let mut n = Draft::new(first, m);
                if let Some(x) = std::env::var("KALANGO_TRAIN_CAPTURA_EXTRA").ok().filter(|_| cfg!(feature = "test-geometry")) {
                    n.extra = x;
                }
                *d = Some(n);
            }
            Some(d) => {
                d.rewards.retain(|id, _| m.rewards.iter().any(|r| r.id == *id));
                if d.export_row(m).is_none() {
                    let typed = std::mem::take(&mut d.typed);
                    let (adapter, qat) = (d.adapter.clone(), d.qat);
                    d.pick(d.trainer, m);
                    (d.typed, d.adapter, d.qat) = (typed, adapter, qat);
                }
            }
        }
    }

    fn look_at_gpu(self: &Rc<Self>) {
        let me = Rc::downgrade(self);
        background(
            || train_runner::gpu::query().ok(),
            move |g| {
                let Some(me) = me.upgrade() else { return };
                let changed = me.machine.borrow_mut().as_mut().is_some_and(|m| std::mem::replace(&mut m.gpu, g.clone()) != g);
                if changed {
                    me.recheck();
                }
            },
        );
    }

    fn checked(&self) -> Option<Checked> {
        let (d, m) = (self.draft.borrow(), self.machine.borrow());
        let c = compose::check(d.as_ref()?, m.as_ref()?);
        self.ctx.composed.replace(c.ready().then(|| c.spec.clone()));
        Some(c)
    }

    /// Changes the draft without drawing the form again (the person is typing in it).
    fn edit(self: &Rc<Self>, f: impl FnOnce(&mut Draft)) {
        if let Some(d) = self.draft.borrow_mut().as_mut() {
            f(d);
        }
        self.recheck();
    }

    /// Changes the draft and draws the page again, after the click that asked for it.
    fn change(self: &Rc<Self>, f: impl FnOnce(&mut Draft, &Machine)) {
        if let (Some(d), Some(m)) = (self.draft.borrow_mut().as_mut(), self.machine.borrow().as_ref()) {
            f(d, m);
        }
        let me = self.clone();
        glib::idle_add_local_once(move || me.render());
    }

    fn render(self: &Rc<Self>) {
        let at = self.scroll.borrow().as_ref().map(|s| s.vadjustment().value());
        empty_page(&self.ctx, &self.root);
        self.side.replace(None);
        self.below.replace(None);
        self.review.replace(None);
        self.steps.take();
        self.sections.take();
        self.scroll.replace(None);
        let (Some(d), Some(m)) = (self.draft.borrow().clone(), self.machine.borrow().clone()) else { return };
        let layout = self.ctx.layout.get();
        if m.exports.is_empty() {
            self.root.append(&super::cycle::no_export_page(&self.ctx, &self.title));
            return;
        }
        let page = hbox(10);
        page.set_vexpand(true);
        if layout == Layout::Wide {
            page.append(&self.steps_panel());
        }
        let narrow = layout == Layout::Narrow;
        if !(narrow && self.inside.get()) {
            page.append(&self.form(&d, &m, narrow));
        }
        if !narrow || self.inside.get() {
            let (side, head, body) = panel(if narrow { "YAML" } else { tr("Validation and YAML") });
            head.add_css_class("titled");
            if narrow {
                side.set_hexpand(true);
                head.append(&widgets::spacer());
                let back = button(tr("Back"), Kind::Flat);
                back.set_widget_name("compor-voltar");
                let me = Rc::downgrade(self);
                back.connect_clicked(move |_| {
                    let Some(me) = me.upgrade() else { return };
                    me.inside.set(false);
                    glib::idle_add_local_once(move || me.render());
                });
                head.append(&back);
            } else {
                side.set_size_request(if layout == Layout::Wide { 400 } else { 320 }, -1);
                side.set_hexpand(false);
            }
            let col = padded(&body, 10);
            self.side.replace(Some(col));
            page.append(&side);
        }
        self.root.append(&page);
        self.recheck();
        // the form stays where it was: picking an option does not throw the person back to the top
        if let (Some(v), Some(s)) = (at, self.scroll.borrow().clone()) {
            glib::idle_add_local_once(move || s.vadjustment().set_value(v));
        }
    }

    // ------------------------------------------------------------------------------------------------------ the steps

    fn steps_panel(self: &Rc<Self>) -> gtk::Box {
        let (p, head, body) = panel(tr("Steps"));
        head.add_css_class("titled");
        p.set_size_request(230, -1);
        p.set_hexpand(false);
        let col = vbox(2);
        col.add_css_class("steps");
        let names: [&str; STEPS] = [
            tr("Type"),
            tr("Model"),
            tr("Dataset"),
            tr("Hyperparameters"),
            tr("Adapter and quantization"),
            tr("Rewards (GRPO)"),
            tr("Evaluation"),
            tr("Where to run"),
            tr("Review and consent"),
        ];
        let mut all = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let n = i + 1;
            let r = hbox(8);
            let dot = label(&n.to_string(), &["step-dot"]);
            dot.set_valign(gtk::Align::Center);
            dot.set_xalign(0.5);
            r.append(&dot);
            r.append(&widgets::ellipsized(name, &["t12"]));
            let b = gtk::Button::new();
            b.add_css_class("step");
            b.set_widget_name(&format!("passo-{n}"));
            b.set_child(Some(&r));
            let me = Rc::downgrade(self);
            b.connect_clicked(move |_| {
                if let Some(me) = me.upgrade() {
                    me.go_to(n);
                }
            });
            col.append(&b);
            all.push(b);
        }
        self.steps.replace(all);
        self.mark_steps();
        body.append(&col);
        p
    }

    fn mark_steps(&self) {
        let at = self.step.get();
        for (i, b) in self.steps.borrow().iter().enumerate() {
            let n = i + 1;
            for (class, on) in [("selected", n == at), ("past", n <= at)] {
                if on { b.add_css_class(class) } else { b.remove_css_class(class) }
            }
        }
    }

    fn go_to(self: &Rc<Self>, n: usize) {
        if n == STEPS {
            return self.open_review();
        }
        self.step.set(n);
        self.mark_steps();
        let at = self.sections.borrow().iter().find(|(k, _)| *k == n).map(|(_, w)| w.clone());
        let (Some(w), Some(s)) = (at, self.scroll.borrow().clone()) else { return };
        let Some(inner) = s.child().and_then(|v| v.first_child()) else { return };
        if let Some(p) = w.compute_point(&inner, &gtk::graphene::Point::new(0.0, 0.0)) {
            let a = s.vadjustment();
            a.set_value((f64::from(p.y()) - 12.0).clamp(0.0, (a.upper() - a.page_size()).max(0.0)));
        }
        w.child_focus(gtk::DirectionType::TabForward);
    }

    // ------------------------------------------------------------------------------------------------------- the form

    fn form(self: &Rc<Self>, d: &Draft, m: &Machine, narrow: bool) -> gtk::Box {
        let (main, head, body) = titled_panel(&self.title, tr("one composer for every type"));
        main.set_hexpand(true);
        head.append(&mark(d.trainer.title(), Tone::Accent, None));
        let col = vbox(12);
        col.add_css_class("panel-body");
        let s = scrolled(&col);
        body.append(&s);
        self.scroll.replace(Some(s));
        let here = |n: usize, w: &gtk::Widget| self.sections.borrow_mut().push((n, w.clone()));

        let t = section(1, tr("Job type"));
        col.append(&t);
        let tiles = widgets::Wrap::new(8);
        for t in Trainer::ALL {
            tiles.add(&self.tile(t, d.trainer == t, m, narrow));
        }
        here(1, tiles.root.upcast_ref());
        col.append(&tiles.root);
        if let Some(why) = d.trainer.not_here() {
            let b = widgets::Banner::new(Tone::Warn, "info", tr("Configuration only"), &why);
            b.set_narrow(narrow);
            col.append(&b.root);
        }

        // 2 and 3, side by side where they fit
        let two = if narrow { vbox(12) } else { hbox(12) };
        two.set_homogeneous(!narrow);
        let bases = compose::bases_of(d.trainer.kind());
        let names: Vec<String> = bases
            .iter()
            .map(|id| {
                let short = id.rsplit('/').next().unwrap_or(id);
                match m.base(id).and_then(|b| b.bytes) {
                    Some(n) => trf("{model} · on this computer ({size})", &[("model", short.to_owned()), ("size", cycle::gigabytes(n))]),
                    None => trf("{model} · not on this computer", &[("model", short.to_owned())]),
                }
            })
            .collect();
        let dd = dropdown(&names);
        dd.set_widget_name("compor-modelo");
        let me = Rc::downgrade(self);
        dd.connect_selected_notify(move |dd| {
            if let (Some(me), Some(id)) = (me.upgrade(), bases.get(dd.selected() as usize)) {
                me.edit(|d| d.base = id);
            }
        });
        let f = dialog::field(&format!("2 · {}", tr("Base model")), &dd);
        here(2, f.upcast_ref());
        two.append(&f);

        let fits: Vec<&cycle::ExportRow> = m.exports.iter().filter(|x| d.trainer.takes(x)).collect();
        let names: Vec<String> = if fits.is_empty() {
            vec![tr("No exported dataset of this type").into()]
        } else {
            fits.iter()
                .map(|x| {
                    let name = x.card.as_ref().map_or(x.name.clone(), |c| format!("{} · v{}", c.dataset, c.version));
                    format!("{name} · {}", trf("{n} examples", &[("n", thousands((x.rows + x.card.as_ref().map_or(0, |c| c.validation)) as i64))]))
                })
                .collect()
        };
        let dd = dropdown(&names);
        dd.set_widget_name("compor-conjunto");
        dd.set_sensitive(!fits.is_empty());
        if let Some(i) = fits.iter().position(|x| Some(&x.name) == d.export.as_ref()) {
            dd.set_selected(i as u32);
        }
        let ids: Vec<String> = fits.iter().map(|x| x.name.clone()).collect();
        let me = Rc::downgrade(self);
        dd.connect_selected_notify(move |dd| {
            if let (Some(me), Some(id)) = (me.upgrade(), ids.get(dd.selected() as usize).cloned()) {
                me.change(|d, _| d.export = Some(id));
            }
        });
        let f = dialog::field(&format!("3 · {}", tr("Dataset (exact version)")), &dd);
        here(3, f.upcast_ref());
        two.append(&f);
        col.append(&two);
        if let Some(x) = d.export_row(m) {
            col.append(&self.set_chips(x, m));
        }

        // 4
        let t = section(4, &format!("{} · {}", tr("Hyperparameters"), if d.trainer == Trainer::Sft { tr("Full SFT") } else { d.trainer.title() }));
        here(4, t.upcast_ref());
        col.append(&t);
        let me = Rc::downgrade(self);
        let (seg, tabs) = widgets::segmented(&[tr("Simple"), tr("Advanced")], |_| {});
        seg.set_halign(gtk::Align::Start);
        tabs[usize::from(self.advanced.get())].set_active(true);
        tabs[0].set_widget_name("compor-simples");
        tabs[1].set_widget_name("compor-avancado");
        tabs[1].connect_toggled(move |b| {
            let Some(me) = me.upgrade() else { return };
            if me.advanced.replace(b.is_active()) != b.is_active() {
                me.change(|_, _| {});
            }
        });
        col.append(&seg);
        col.append(&if self.advanced.get() { self.advanced_box(d) } else { self.simple_form(d, narrow) });

        // 6 comes before 5 in the design: the rewards are GRPO's heart
        if matches!(d.trainer, Trainer::Grpo | Trainer::VlmGrpo) {
            let t = section(6, tr("Rewards"));
            here(6, t.upcast_ref());
            col.append(&t);
            col.append(&self.rewards_card(d, m));
        }
        if !matches!(d.trainer, Trainer::Qat | Trainer::Embedding | Trainer::Colbert) {
            let t = section(5, tr("Adapter and quantization"));
            here(5, t.upcast_ref());
            col.append(&t);
            col.append(&self.adapter_cards(d, narrow));
        }
        let below = vbox(10);
        self.below.replace(Some(below.clone()));
        col.append(&below);

        let foot = hbox(8);
        let back = button(tr("Previous"), Kind::Flat);
        back.set_widget_name("compor-anterior");
        let me = Rc::downgrade(self);
        back.connect_clicked(move |_| {
            if let Some(me) = me.upgrade() {
                me.go_to(me.step.get().saturating_sub(1).max(1));
            }
        });
        let yaml = button(if narrow { "YAML" } else { tr("Compose advanced YAML") }, Kind::Secondary);
        yaml.set_widget_name("compor-yaml");
        let me = Rc::downgrade(self);
        yaml.connect_clicked(move |_| {
            let Some(me) = me.upgrade() else { return };
            if me.ctx.layout.get() == Layout::Narrow {
                me.inside.set(true);
            } else {
                me.advanced.set(true);
            }
            me.change(|_, _| {});
        });
        let go = button(tr("Review and consent"), Kind::Primary);
        go.set_widget_name("compor-revisar");
        let me = Rc::downgrade(self);
        go.connect_clicked(move |_| {
            if let Some(me) = me.upgrade() {
                me.open_review();
            }
        });
        if !narrow {
            foot.append(&back);
        }
        foot.append(&widgets::spacer());
        foot.append(&yaml);
        foot.append(&go);
        self.review.replace(Some(go));
        col.append(&foot);
        main
    }

    fn tile(self: &Rc<Self>, t: Trainer, on: bool, m: &Machine, narrow: bool) -> gtk::Button {
        let c = vbox(3);
        let name = widgets::ellipsized(t.title(), &["t12", "semibold"]);
        c.append(&name);
        let why = t.not_here().or_else(|| m.no_isolation.clone().or_else(|| m.tool.clone()).filter(|_| t != Trainer::Evaluation));
        let state = if why.is_none() { mark(tr("runs here"), Tone::Ok, None) } else { mark(tr("configuration only"), Tone::Warn, None) };
        state.set_halign(gtk::Align::Start);
        c.append(&state);
        c.set_valign(gtk::Align::Center);
        let b = gtk::Button::new();
        b.add_css_class("tile");
        b.set_hexpand(false);
        if on {
            b.add_css_class("on");
        }
        b.set_widget_name(&format!("tipo-{}", t.key()));
        b.set_size_request(if narrow { 130 } else { 136 }, 60);
        b.set_child(Some(&c));
        b.set_tooltip_text(why.as_deref());
        b.update_state(&[gtk::accessible::State::Pressed(if on { gtk::AccessibleTristate::True } else { gtk::AccessibleTristate::False })]);
        let me = Rc::downgrade(self);
        b.connect_clicked(move |_| {
            let Some(me) = me.upgrade() else { return };
            if t == Trainer::Evaluation {
                // evaluating a model is a page of its own
                return me.ctx.go(Nav::Page(Section::Evals, Some("evals")));
            }
            me.change(|d, m| {
                if d.trainer != t {
                    d.pick(t, m);
                }
            });
        });
        b
    }

    /// The exact version: its split, the frozen evaluation it was compared with, and what does not match any more.
    fn set_chips(&self, x: &cycle::ExportRow, m: &Machine) -> gtk::Overlay {
        let w = widgets::Wrap::with_gaps(6, 10);
        let validation = x.card.as_ref().map_or(0, |c| c.validation);
        w.add(&mark(
            trf("split: {train} training · {validation} validation", &[("train", thousands(x.rows as i64)), ("validation", thousands(validation as i64))]),
            Tone::Neutral,
            None,
        ));
        if let Some(c) = m.check(&x.name) {
            match &c.frozen {
                Some(f) => w.add(&mark(trf("evaluation: {name}", &[("name", f.clone())]), Tone::Info, Some("lock"))),
                None if c.error.is_none() => w.add(&mark(tr("no frozen evaluation yet"), Tone::Warn, Some("alert"))),
                None => {}
            }
            let (text, tone, icon) = match (&c.error, c.stale) {
                (Some(_), _) => (tr("contamination: not checked").to_owned(), Tone::Error, "alert"),
                // with no frozen evaluation there was nothing to compare with
                (_, 0) if c.frozen.is_none() => return w.root,
                (_, 0) => (trf("contamination: {n}", &[("n", "0".into())]), Tone::Ok, "check"),
                (_, n) => (trf("{n} lines changed", &[("n", thousands(n as i64))]), Tone::Error, "alert"),
            };
            w.add(&mark(text, tone, Some(icon)));
        }
        w.root
    }

    fn simple_form(self: &Rc<Self>, d: &Draft, narrow: bool) -> gtk::Widget {
        let mut all: Vec<gtk::Box> = Vec::new();
        if d.trainer == Trainer::Qat {
            let names: Vec<String> = PROFILES.iter().map(|q| q.name().to_owned()).collect();
            let dd = dropdown(&names);
            dd.add_css_class("tall");
            dd.set_widget_name("compor-qat");
            dd.set_selected(PROFILES.iter().position(|q| Some(*q) == d.qat).unwrap_or(0) as u32);
            let me = Rc::downgrade(self);
            dd.connect_selected_notify(move |dd| {
                if let (Some(me), Some(q)) = (me.upgrade(), PROFILES.get(dd.selected() as usize)) {
                    me.change(|d, _| d.qat = Some(*q));
                }
            });
            all.push(dialog::field("qat.type", &dd));
            all.push(dialog::field(tr("Export later as"), &fixed(qat_result(d.qat.unwrap_or(PROFILES[0])))));
        }
        for f in compose::fields(d.trainer) {
            all.push(self.field(&f, d));
        }
        if matches!(d.trainer, Trainer::Grpo | Trainer::VlmGrpo) {
            all.push(dialog::field("use_vllm", &fixed(tr("off (Transformers generates)"))));
        }
        if narrow {
            let c = vbox(12);
            for f in all {
                c.append(&f);
            }
            return c.upcast();
        }
        let w = widgets::Wrap::with_gaps(12, 12);
        for f in all {
            f.set_size_request(250, -1);
            f.set_hexpand(false);
            w.add(&f);
        }
        w.root.upcast()
    }

    fn field(self: &Rc<Self>, f: &Field, d: &Draft) -> gtk::Box {
        let text = d.text(f);
        let key = f.key;
        let pick = |items: &[&str], shown: &[String]| {
            let dd = dropdown(shown);
            dd.add_css_class("tall");
            dd.set_selected(items.iter().position(|i| *i == text).unwrap_or(0) as u32);
            let items: Vec<String> = items.iter().map(|s| (*s).to_owned()).collect();
            let me = Rc::downgrade(self);
            dd.connect_selected_notify(move |dd| {
                if let (Some(me), Some(v)) = (me.upgrade(), items.get(dd.selected() as usize).cloned()) {
                    me.edit(|d| {
                        d.typed.insert(key, v);
                    });
                }
            });
            dd
        };
        match f.ty {
            Ty::One(of) => {
                let dd = pick(of, &of.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>());
                dd.set_widget_name(&format!("campo-{key}"));
                dialog::field(f.name(), &dd)
            }
            Ty::Bool => {
                let dd = pick(&["true", "false"], &[tr("on").into(), tr("off").into()]);
                dd.set_widget_name(&format!("campo-{key}"));
                dialog::field(f.name(), &dd)
            }
            ty => {
                let e = dialog::entry(&local(ty, &text));
                e.add_css_class("mono");
                e.set_widget_name(&format!("campo-{key}"));
                let me = Rc::downgrade(self);
                e.connect_changed(move |e| {
                    if let Some(me) = me.upgrade() {
                        let v = e.text().to_string();
                        me.edit(|d| {
                            d.typed.insert(key, v);
                        });
                    }
                });
                dialog::field(f.name(), &e)
            }
        }
    }

    fn advanced_box(self: &Rc<Self>, d: &Draft) -> gtk::Widget {
        let c = vbox(6);
        c.append(&wrapping(tr("More settings of the training tool, one per line, as key: value. The ones of the simple form stay there."), &["muted", "t12"]));
        let t = gtk::TextView::new();
        t.set_monospace(true);
        t.set_accepts_tab(false);
        t.set_widget_name("compor-extra");
        t.update_property(&[gtk::accessible::Property::Label(tr("Advanced settings"))]);
        t.buffer().set_text(&d.extra);
        let me = Rc::downgrade(self);
        t.buffer().connect_changed(move |b| {
            if let Some(me) = me.upgrade() {
                let (a, z) = b.bounds();
                let text = b.text(&a, &z, false).to_string();
                me.edit(|d| d.extra = text);
            }
        });
        let e = vbox(0);
        e.add_css_class("editor");
        e.set_size_request(-1, 140);
        t.set_vexpand(true);
        e.append(&t);
        c.append(&e);
        c.upcast()
    }

    fn rewards_card(self: &Rc<Self>, d: &Draft, m: &Machine) -> gtk::Box {
        let c = plain_card(8);
        for r in &m.rewards {
            if matches!(r.state, crate::rewards::State::Configuration(_)) {
                continue;
            }
            let line = hbox(8);
            let on = gtk::CheckButton::new();
            on.set_widget_name(&format!("recompensa-{}", r.id));
            on.set_active(d.rewards.contains_key(&r.id));
            on.set_sensitive(r.usable().is_some() || on.is_active());
            on.update_property(&[gtk::accessible::Property::Label(&r.name)]);
            line.append(&on);
            line.append(&widgets::ellipsized(&r.name, &["t12"]));
            if r.usable().is_none() {
                line.append(&mark(tr("blocked"), Tone::Error, Some("lock")));
            }
            let w = dialog::entry(&d.rewards.get(&r.id).cloned().unwrap_or_else(|| local(Ty::Num(0.0, 1.0), &format!("{:?}", r.weight))));
            w.add_css_class("small");
            w.set_width_chars(5);
            w.set_max_width_chars(5);
            w.set_tooltip_text(Some(tr("Weight")));
            w.update_property(&[gtk::accessible::Property::Label(&trf("Weight of {name}", &[("name", r.name.clone())]))]);
            w.set_sensitive(on.is_active());
            line.append(&label(tr("weight"), &["muted", "t11"]));
            line.append(&w);
            let (me, id, entry) = (Rc::downgrade(self), r.id.clone(), w.clone());
            on.connect_toggled(move |b| {
                entry.set_sensitive(b.is_active());
                let Some(me) = me.upgrade() else { return };
                let (on, v) = (b.is_active(), entry.text().to_string());
                me.edit(|d| {
                    if on {
                        d.rewards.insert(id.clone(), v);
                    } else {
                        d.rewards.remove(&id);
                    }
                });
            });
            let (me, id) = (Rc::downgrade(self), r.id.clone());
            w.connect_changed(move |e| {
                if let Some(me) = me.upgrade() {
                    let v = e.text().to_string();
                    me.edit(|d| {
                        if let Some(w) = d.rewards.get_mut(&id) {
                            *w = v;
                        }
                    });
                }
            });
            c.append(&line);
        }
        let foot = hbox(8);
        foot.append(&wrapping(tr("Your own reward and the judge: see the Rewards page."), &["dim", "t11"]));
        let go = gtk::Button::with_label(tr("Open Rewards"));
        go.add_css_class("link");
        go.set_valign(gtk::Align::Center);
        let ctx = self.ctx.clone();
        go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("rewards"))));
        foot.append(&go);
        c.append(&foot);
        c
    }

    fn adapter_cards(self: &Rc<Self>, d: &Draft, narrow: bool) -> gtk::Box {
        let two = if narrow { vbox(12) } else { hbox(12) };
        two.set_homogeneous(!narrow);
        let switch_row = |text: &str, on: bool, name: &str| {
            let r = hbox(8);
            let l = label(text, &["t12"]);
            l.set_hexpand(true);
            r.append(&l);
            let s = gtk::Switch::new();
            s.set_active(on);
            s.set_valign(gtk::Align::Center);
            s.set_widget_name(name);
            s.update_property(&[gtk::accessible::Property::Label(text)]);
            r.append(&s);
            (r, s)
        };
        let lora = plain_card(6);
        lora.set_valign(gtk::Align::Start);
        let (r, s) = switch_row("LoRA (DEFAULT_LORA)", d.adapter.on, "compor-lora");
        lora.append(&r);
        let me = Rc::downgrade(self);
        s.connect_active_notify(move |s| {
            if let Some(me) = me.upgrade() {
                let on = s.is_active();
                me.change(|d, _| {
                    d.adapter.on = on;
                    // full and LoRA SFT are two tiles of the same form
                    d.trainer = match (d.trainer, on) {
                        (Trainer::Sft, true) => Trainer::SftLora,
                        (Trainer::SftLora, false) => Trainer::Sft,
                        (t, _) => t,
                    };
                });
            }
        });
        if d.adapter.on {
            type Slot = fn(&mut Draft) -> &mut String;
            let rows: [(&str, &str, Slot); 3] =
                [("r", &d.adapter.r, |d| &mut d.adapter.r), ("alpha", &d.adapter.alpha, |d| &mut d.adapter.alpha), ("dropout", &d.adapter.dropout, |d| &mut d.adapter.dropout)];
            for (name, value, slot) in rows {
                let line = hbox(8);
                let k = label(name, &["kv-key"]);
                k.set_size_request(110, -1);
                line.append(&k);
                let e = gtk::Entry::new();
                e.add_css_class("inline");
                e.set_text(&if name == "dropout" { local(Ty::Num(0.0, 1.0), value) } else { value.to_owned() });
                e.set_width_chars(8);
                e.set_widget_name(&format!("lora-{name}"));
                e.update_property(&[gtk::accessible::Property::Label(name)]);
                let me = Rc::downgrade(self);
                e.connect_changed(move |e| {
                    if let Some(me) = me.upgrade() {
                        let v = e.text().to_string();
                        me.edit(|d| *slot(d) = v);
                    }
                });
                line.append(&e);
                lora.append(&line);
            }
        } else {
            lora.append(&wrapping(tr("Every weight of the model is trained: it takes much more memory and disk."), &["dim", "t11"]));
        }
        two.append(&lora);

        let qat = plain_card(6);
        qat.set_valign(gtk::Align::Start);
        let (r, s) = switch_row(tr("QAT (quantization-aware)"), d.qat.is_some(), "compor-qat-liga");
        qat.append(&r);
        // the runner's own rule: QAT is for SFT, DPO and GRPO
        s.set_sensitive(d.trainer != Trainer::Kto);
        let me = Rc::downgrade(self);
        s.connect_active_notify(move |s| {
            if let Some(me) = me.upgrade() {
                let on = s.is_active();
                me.change(|d, _| d.qat = on.then_some(PROFILES[0]));
            }
        });
        if let Some(q) = d.qat {
            let names: Vec<String> = PROFILES.iter().map(|q| q.name().to_owned()).collect();
            let dd = dropdown(&names);
            dd.set_selected(PROFILES.iter().position(|p| *p == q).unwrap_or(0) as u32);
            let me = Rc::downgrade(self);
            dd.connect_selected_notify(move |dd| {
                if let (Some(me), Some(q)) = (me.upgrade(), PROFILES.get(dd.selected() as usize)) {
                    me.change(|d, _| d.qat = Some(*q));
                }
            });
            qat.append(&dd);
            qat.append(&widgets::kv(tr("Export later as"), qat_result(q)));
        }
        qat.append(&wrapping(tr("gguf_q4_0, gguf_q8_0 and noise_q4/q8 can be checked here. The MLX and vLLM profiles have nowhere to run on this computer."), &["dim", "t11"]));
        two.append(&qat);
        two
    }

    // ------------------------------------------------------------------------------------------- what follows the form

    fn recheck(self: &Rc<Self>) {
        let Some(c) = self.checked() else { return };
        if let Some(b) = self.review.borrow().as_ref() {
            b.set_sensitive(c.ready());
            b.set_tooltip_text(c.problems.iter().find(|p| p.tone == Tone::Error).map(|p| p.title.as_str()));
        }
        // a window without the side panel says the problems over the buttons
        if let Some(b) = self.below.borrow().as_ref() {
            widgets::clear(b);
            if self.ctx.layout.get() == Layout::Narrow {
                for p in c.problems.iter().filter(|p| p.title != tr("Configuration only")) {
                    b.append(&self.problem(p).root);
                }
            }
            b.set_visible(b.first_child().is_some());
        }
        let Some(side) = self.side.borrow().clone() else { return };
        widgets::clear(&side);
        let r = hbox(8);
        r.append(&card_title(tr("Generated YAML")));
        let (seg, tabs) = widgets::segmented(&[tr("Summary"), "YAML"], |_| {});
        tabs[usize::from(!self.summary.get())].set_active(true);
        tabs[0].set_widget_name("compor-resumo");
        let me = Rc::downgrade(self);
        tabs[0].connect_toggled(move |b| {
            let Some(me) = me.upgrade() else { return };
            if me.summary.replace(b.is_active()) != b.is_active() {
                glib::idle_add_local_once(move || me.recheck());
            }
        });
        r.append(&seg);
        side.append(&r);
        side.append(&if self.summary.get() { self.summary_card(&c) } else { yaml_block(&side, &c) });

        let vram = tr("Over the VRAM ceiling");
        let (over, others): (Vec<&Problem>, Vec<&Problem>) = c.problems.iter().partition(|p| p.title == vram);
        if c.problems.is_empty() {
            let b = widgets::Banner::new(Tone::Ok, "check", tr("Valid"), tr("The same rules as the training tool: base settings, types, names and combinations checked."));
            side.append(&b.root);
        }
        for p in others {
            side.append(&self.problem(p).root);
        }
        if let Some(e) = &c.estimate {
            let card = estimate_card(e);
            for p in over {
                card.append(&self.problem(p).root);
            }
            side.append(&card);
        }
    }

    fn problem(self: &Rc<Self>, p: &Problem) -> widgets::Banner {
        let b = widgets::Banner::new(p.tone, "alert", &p.title, &p.text);
        // the panel is as narrow as a small window: the button goes under the text
        b.set_narrow(true);
        let Some(fix) = p.fix.clone() else { return b };
        let (text, kind) = match &fix {
            Fix::Rename(..) => (tr("Correct it"), Kind::Secondary),
            Fix::UseLora => (tr("Switch to LoRA"), Kind::Primary),
            Fix::Datasets => (tr("Go to Datasets"), Kind::Secondary),
            Fix::Rewards => (tr("Open Rewards"), Kind::Secondary),
            Fix::Environment => (tr("Prepare the environment"), Kind::Secondary),
        };
        let go = button(text, kind);
        go.set_widget_name("compor-corrigir");
        let me = Rc::downgrade(self);
        go.connect_clicked(move |_| {
            let Some(me) = me.upgrade() else { return };
            match &fix {
                Fix::Rename(from, to) => me.change(|d, _| {
                    let form = compose::fields(d.trainer).iter().any(|f| f.key == *to);
                    let mut kept = Vec::new();
                    for line in d.extra.lines() {
                        match line.split_once(':') {
                            // a setting of the simple form goes to its field
                            Some((k, v)) if k.trim() == from && form => {
                                d.typed.insert(to, v.trim().to_owned());
                            }
                            Some((k, v)) if k.trim() == from => kept.push(format!("{to}:{v}")),
                            _ => kept.push(line.to_owned()),
                        }
                    }
                    d.extra = kept.join("\n");
                }),
                Fix::UseLora => me.change(|d, _| {
                    d.adapter.on = true;
                    if d.trainer == Trainer::Sft {
                        d.trainer = Trainer::SftLora;
                    }
                }),
                Fix::Datasets => me.ctx.go(Nav::Data(Some(crate::vm_curation::DataView::Datasets))),
                Fix::Rewards => me.ctx.go(Nav::Page(Section::Training, Some("rewards"))),
                Fix::Environment => me.ctx.go(Nav::Page(Section::Settings, Some(super::settings::ENVIRONMENT))),
            }
        });
        b.actions.append(&go);
        b
    }

    fn summary_card(&self, c: &Checked) -> gtk::Box {
        let s = &c.spec;
        let card = plain_card(6);
        let set = self.draft.borrow().as_ref().and_then(|d| d.export.clone()).unwrap_or_else(|| "—".into());
        let mut rows = vec![
            (tr("Type"), jobs_kind(s)),
            (tr("Base model"), s.base_model.rsplit('/').next().unwrap_or_default().to_owned()),
            (tr("Dataset"), set),
            (tr("Epochs"), cycle::decimal(s.epochs, if s.epochs.fract() == 0.0 { 0 } else { 2 })),
            (tr("Batch"), s.batch.to_string()),
            (tr("Learning rate"), format!("{:e}", s.learning_rate)),
            (tr("Sequences"), trf("{n} tokens", &[("n", thousands(i64::from(s.max_length)))])),
        ];
        if let Some(l) = &s.lora {
            rows.push(("LoRA", format!("r {} · alpha {} · dropout {}", l.r, l.alpha, cycle::decimal(l.dropout, 2))));
        }
        if let Some(q) = s.qat {
            rows.push(("QAT", q.name().to_owned()));
        }
        if !s.rewards.is_empty() {
            rows.push((tr("Rewards"), s.rewards.iter().map(|r| format!("{} {}", r.function, cycle::decimal(r.weight, 1))).collect::<Vec<_>>().join(" · ")));
        }
        for (k, v) in rows {
            card.append(&widgets::kv_w(k, &v, 130));
        }
        card
    }

    fn open_review(self: &Rc<Self>) {
        let Some(c) = self.checked() else { return };
        if !c.ready() {
            let why = c.problems.iter().find(|p| p.tone == Tone::Error).map(|p| format!("{}: {}", p.title, p.text)).unwrap_or_default();
            return self.ctx.toast(&why, Tone::Error);
        }
        super::review::open(&self.ctx, c.spec, true);
    }
}

/// "SFT · LoRA" of a job.
pub(super) fn jobs_kind(s: &train_runner::job::JobSpec) -> String {
    let k = s.kind.training_type().to_uppercase().replace('_', " ");
    if s.lora.is_some() { format!("{k} · LoRA") } else { k }
}

/// A value the person does not choose, in the shape of a field.
fn fixed(text: &str) -> gtk::Box {
    let b = hbox(0);
    b.add_css_class("field");
    b.set_hexpand(false);
    let l = widgets::ellipsized(text, &["muted-fg"]);
    l.set_hexpand(true);
    l.set_tooltip_text(Some(text));
    b.append(&l);
    b
}

/// The job file, its sections in the accent's colour and the lines left out of it in red.
fn yaml_block(at: &gtk::Box, c: &Checked) -> gtk::Box {
    let hex = |name: &str| {
        let t = widgets::token(at, name);
        format!("#{:02x}{:02x}{:02x}", (t.red() * 255.0) as u8, (t.green() * 255.0) as u8, (t.blue() * 255.0) as u8)
    };
    let (accent, coral) = (hex("k_accent_text"), hex("k_coral"));
    let mut lines: Vec<String> = compose::yaml(&c.spec)
        .lines()
        .map(|l| {
            let safe = glib::markup_escape_text(l);
            if !l.starts_with(' ') && l.ends_with(':') { format!("<span foreground=\"{accent}\">{safe}</span>") } else { safe.to_string() }
        })
        .collect();
    // after "training_config:" and what it extends, where they would be
    let at_config = lines.iter().position(|l| l.contains(">training_config:<")).map_or(lines.len(), |i| (i + 2).min(lines.len()));
    for l in c.dropped.iter().rev() {
        lines.insert(at_config, format!("<span foreground=\"{coral}\">  {}  # {}</span>", glib::markup_escape_text(l), glib::markup_escape_text(tr("left out"))));
    }
    let b = vbox(0);
    b.add_css_class("codeblock");
    b.add_css_class("yaml");
    let l = wrapping("", &["mono", "t11", "text2"]);
    l.set_markup(&lines.join("\n"));
    l.set_wrap_mode(gtk::pango::WrapMode::WordChar);
    l.set_selectable(true);
    l.set_widget_name("compor-arquivo");
    // the whole file scrolls in its block: what is wrong and what it takes stay in sight under it
    let s = gtk::ScrolledWindow::new();
    s.set_hscrollbar_policy(gtk::PolicyType::Never);
    s.set_propagate_natural_height(true);
    s.set_max_content_height(322);
    s.set_child(Some(&l));
    b.append(&s);
    b
}

fn estimate_card(e: &Estimate) -> gtk::Box {
    let card = plain_card(6);
    card.append(&label(tr("Estimate before starting"), &["card-title"]));
    let over = e.batch.is_none();
    let r = hbox(8);
    let k = label("VRAM", &["kv-key"]);
    k.set_hexpand(true);
    r.append(&k);
    r.append(&label(&gb(e.need_mib), &["semibold", "t12", if over { "error-fg" } else { "text" }]));
    card.append(&r);
    let at = e.need_mib as f64 / (e.free_mib.max(1)) as f64;
    card.append(&meter(Rc::new(Cell::new(at.min(1.0))), 6, if over { "k_coral" } else { "k_teal" }));
    card.append(&wrapping(&trf("free {free} · ceiling {room}", &[("free", gb(e.free_mib)), ("room", gb(e.room_mib))]), &["dim", "t11"]));
    let time = e.seconds.map_or_else(|| tr("not measured yet for this type").to_owned(), |s| trf("~{time}, from the last run of this type", &[("time", jobs::span(s.round() as u64))]));
    card.append(&widgets::kv("GPU", &time));
    if let Some(n) = e.disk_need {
        let free = e.disk_free.map(|f| format!(" · {}", trf("{size} free", &[("size", cycle::gigabytes(f))]))).unwrap_or_default();
        card.append(&widgets::kv(tr("Disk"), &format!("~{}{free}", cycle::gigabytes(n))));
    }
    card.append(&widgets::kv(tr("Runs on"), tr("this computer")));
    card
}
