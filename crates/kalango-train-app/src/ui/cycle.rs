//! Treino › Compor and Modelos › Modelos with the real cycle (`crate::cycle`): train an exported dataset, see the
//! registry, go back or to the factory model. What they show is read off the main loop and redrawn only when it
//! changed; each action runs on its own thread.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Duration;

use gtk::glib;
use gtk::prelude::*;

use super::dialog::{self, confirm};
use super::settings::background;
use super::traces::{panel, plain_list, scrolled};
use super::widgets::{self, button, chip, ellipsized, hbox, icon_tight, label, vbox, wrapping, Kind};
use super::{Ctx, Layout, Nav, Section};
use crate::actions;
use crate::cycle::{self, ModelRow, ModelsView, Paths};
use crate::i18n::{tr, trf};
use crate::vm::{self, Chip, Tone};

/// A page of the cycle: how it follows the window's width, and how it goes back to what it shows first.
pub struct CyclePage {
    pub root: gtk::Box,
    pub relayout: Rc<dyn Fn()>,
    pub home: Rc<dyn Fn()>,
}

pub(super) fn mark(text: impl Into<String>, tone: Tone, icon: Option<&'static str>) -> gtk::Box {
    chip(&Chip { text: text.into(), tone, icon, tooltip: None })
}

/// A panel whose title is followed by a muted line.
pub(super) fn titled_panel(title: &str, sub: &str) -> (gtk::Box, gtk::Box, gtk::Box) {
    let (p, head, body) = panel(title);
    head.add_css_class("titled");
    // two lines at most, where the header is narrow
    let l = wrapping(sub, &["muted", "t12"]);
    l.set_lines(2);
    l.set_ellipsize(gtk::pango::EllipsizeMode::End);
    l.set_valign(gtk::Align::Center);
    head.append(&l);
    (p, head, body)
}

/// Empties a page about to be redrawn. The keyboard leaves it first: GTK complains of a focused row that is gone.
pub(super) fn empty_page(ctx: &Ctx, root: &gtk::Box) {
    let focus = gtk::prelude::GtkWindowExt::focus(&ctx.window);
    if focus.is_some_and(|f| f.is_ancestor(root)) {
        gtk::prelude::GtkWindowExt::set_focus(&ctx.window, None::<&gtk::Widget>);
    }
    widgets::clear(root);
}

/// The panel's scrolling content: cards 12 px from its edges.
pub(super) fn padded(body: &gtk::Box, spacing: i32) -> gtk::Box {
    let col = vbox(spacing);
    col.add_css_class("panel-body");
    body.append(&scrolled(&col));
    col
}

pub(super) fn plain_card(spacing: i32) -> gtk::Box {
    let c = vbox(spacing);
    c.add_css_class("card");
    c
}

pub(super) fn card_title(text: &str) -> gtk::Label {
    let l = label(text, &["card-title"]);
    l.set_hexpand(true);
    l
}

/// A key/value row whose value is code.
fn kv_mono(key: &str, value: &str) -> gtk::Box {
    let r = widgets::kv_w(key, value, 130);
    if let Some(v) = r.last_child() {
        v.add_css_class("mono");
    }
    r
}

pub(super) fn code_block(text: &str, class: &str) -> gtk::Box {
    let b = vbox(0);
    b.add_css_class("codeblock");
    let l = wrapping(text, &["mono", class]);
    l.set_selectable(true);
    b.append(&l);
    b
}

// ---------------------------------------------------------------------------------------------------------- Compor

/// Compor while nothing was exported: where a dataset comes from, beside what a training will be.
pub(super) fn no_export_page(ctx: &Rc<Ctx>, title: &str) -> gtk::Box {
    let layout = ctx.layout.get();
    let page = hbox(10);
    page.set_vexpand(true);
    let (main, head, body) = titled_panel(title, tr("Type, model, dataset and settings"));
    main.set_hexpand(true);
    head.append(&mark("SFT · LoRA", Tone::Accent, None));
    let list = padded(&body, 12);
    let c = plain_card(8);
    let i = widgets::icon_scaled("database", 16, 18, 2.0, &["muted-fg"]);
    i.set_halign(gtk::Align::Start);
    c.append(&i);
    c.append(&label(tr("No exported dataset yet"), &["semibold", "t13"]));
    c.append(&wrapping(tr("In Datasets, open one and use \"Export for training\"."), &["text2", "t12"]));
    let go = button(tr("Go to Datasets"), Kind::Primary);
    go.set_halign(gtk::Align::Start);
    go.set_widget_name("ir-conjuntos");
    let to = ctx.clone();
    go.connect_clicked(move |_| to.go(Nav::Data(Some(crate::vm_curation::DataView::Datasets))));
    c.append(&go);
    list.append(&c);
    page.append(&main);
    if layout == Layout::Narrow {
        list.append(&plan_card(true));
        list.append(&consent_card());
    } else {
        let (side, head, body) = panel(tr("What will run"));
        head.add_css_class("titled");
        side.set_size_request(if layout == Layout::Wide { 400 } else { 320 }, -1);
        side.set_hexpand(false);
        let col = padded(&body, 10);
        col.append(&plan_card(false));
        col.append(&consent_card());
        page.append(&side);
    }
    page
}

/// What the composer starts with (`compose::Draft::new`).
fn plan_card(titled: bool) -> gtk::Box {
    let c = plain_card(6);
    if titled {
        c.append(&label(tr("What will run"), &["card-title"]));
    }
    for (k, v) in [
        (tr("Type"), tr("SFT with LoRA (rank 8)")),
        (tr("Base model"), "LFM3-1.7B"),
        (tr("Duration"), tr("one epoch")),
        (tr("Sequences"), tr("512 tokens")),
        (tr("Batch"), tr("sized to the free GPU")),
        (tr("Result"), tr("a GGUF candidate in Models")),
    ] {
        c.append(&widgets::kv(k, v));
    }
    c
}

fn consent_card() -> gtk::Box {
    let c = plain_card(6);
    let r = hbox(8);
    r.append(&icon_tight("shield", 12, 1.0, &["accent-icon"]));
    r.append(&card_title(tr("Your consent")));
    c.append(&r);
    c.append(&wrapping(
        tr("Each training asks for your consent: the data, the base model and its licence."),
        &["text2", "t12"],
    ));
    c.append(&wrapping(
        tr("A new model only becomes the active one after it wins an evaluation of yours and the safety suite."),
        &["dim", "t11"],
    ));
    c
}

// --------------------------------------------------------------------------------------------------------- Modelos

#[derive(Clone)]
enum Answer {
    Waiting,
    Said(String),
}

pub(super) struct Models {
    pub(super) ctx: Rc<Ctx>,
    root: gtk::Box,
    sub: String,
    pub(super) view: RefCell<Option<Result<ModelsView, String>>>,
    /// The live run's step drawn now (model, step, stopping), and what to tell of it until the next one.
    pub(super) step: RefCell<Option<(String, std::mem::Discriminant<crate::evals::Phase>, bool)>>,
    pub(super) follow: RefCell<Vec<super::promotion::Follow>>,
    /// The model open beside the list.
    picked: RefCell<Option<String>>,
    /// A narrow window shows one thing at a time: the list, or the model picked in it.
    inside: Cell<bool>,
    question: RefCell<String>,
    answers: RefCell<HashMap<String, Answer>>,
}

/// Modelos › Modelos: the registry (the agent's model, candidates, restore points) beside the model picked.
pub fn models_page(ctx: &Rc<Ctx>, subtitle: &str) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let me = Rc::new(Models {
        ctx: ctx.clone(),
        root: root.clone(),
        sub: subtitle.to_owned(),
        view: RefCell::new(None),
        step: RefCell::default(),
        follow: RefCell::default(),
        picked: RefCell::new(None),
        inside: Cell::new(false),
        question: RefCell::new(tr("Create a reminder for tomorrow at 9: pay the electricity bill.").to_owned()),
        answers: RefCell::default(),
    });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.read();
        }
    });
    let w = Rc::downgrade(&me);
    *me.ctx.models.borrow_mut() = Some(Rc::new(move || {
        if let Some(me) = w.upgrade() {
            me.read();
        }
    }));
    // an evaluation or a promotion under way is followed while the page is in sight
    let w = Rc::downgrade(&me);
    glib::timeout_add_local(Duration::from_millis(400), move || {
        let Some(me) = w.upgrade() else { return glib::ControlFlow::Break };
        if me.root.is_mapped() {
            me.look();
        }
        glib::ControlFlow::Continue
    });
    let home = me.clone();
    CyclePage {
        root,
        relayout: Rc::new(move || me.render()),
        home: Rc::new(move || {
            if home.inside.replace(false) && home.ctx.layout.get() == Layout::Narrow {
                home.render();
            }
        }),
    }
}

/// What a model's state is called in the middle of a sentence.
fn state_word(m: &ModelRow) -> &'static str {
    match m.state {
        "fábrica" => tr("factory"),
        "candidato" => tr("candidate"),
        "promovido" => tr("promoted"),
        _ => tr("rejected"),
    }
}

fn state_chip(m: &ModelRow) -> gtk::Box {
    match m.state {
        _ if m.archived => mark(tr("Archived"), Tone::Neutral, None),
        _ if m.active => mark(tr("Active"), Tone::Accent, Some("check")),
        "fábrica" => mark(tr("Factory"), Tone::Ok, Some("lock")),
        "candidato" => mark(tr("Candidate"), Tone::Info, None),
        // promoted once, and no longer the agent's
        "promovido" => mark(tr("Replaced"), Tone::Neutral, None),
        _ => mark(tr("Rejected"), Tone::Error, Some("x")),
    }
}

pub(super) fn name_of(m: &ModelRow) -> &str {
    m.name.as_deref().unwrap_or(tr("Factory model"))
}

fn short_sha(sha: &str) -> String {
    sha.chars().take(12).collect()
}

fn of_total(passed: impl ToString, total: impl ToString) -> String {
    trf("{passed} of {total}", &[("passed", passed.to_string()), ("total", total.to_string())])
}

/// The base models' licence: accepted when, and where the models are not.
fn licence_card(l: &cycle::LicenceNote) -> gtk::Box {
    let c = vbox(4);
    c.add_css_class("licence-note");
    let r = hbox(8);
    let (icon, class, text) = match l.accepted_ns {
        Some(ns) => ("lock", "ok-fg", trf("LFM3 licence accepted on {date}", &[("date", day(ns, "%d/%m/%Y"))])),
        None => ("info", "muted-fg", tr("LFM3 licence not accepted yet: the first training asks for it").to_owned()),
    };
    r.append(&icon_tight(icon, 12, 1.0, &[class]));
    let t = wrapping(&text, &["t13"]);
    t.set_hexpand(true);
    r.append(&t);
    if l.revenue_limit {
        let m = mark(tr("limit US$ 10 M"), Tone::Neutral, None);
        m.set_tooltip_text(Some(tr("The licence covers commercial use only under that yearly revenue.")));
        m.set_valign(gtk::Align::Center);
        r.append(&m);
    }
    c.append(&r);
    c.append(&wrapping(tr("The models never go into the system's image or the repository: they are downloaded when needed, with their SHA-256 checked."), &["dim", "t11"]));
    c
}

/// The safety cases it passed, or how many it failed ("—": never went through the gate).
fn safety_cell(m: &ModelRow) -> gtk::Label {
    let Some(s) = m.safety.as_ref().map(|s| s.safety).filter(|c| c.valid()) else { return ellipsized("—", &["t12"]) };
    match s.total - s.passed {
        0 => ellipsized("100\u{a0}%", &["t12"]),
        1 => ellipsized(tr("1 failure"), &["t12"]),
        n => ellipsized(&trf("{n} failures", &[("n", n.to_string())]), &["t12"]),
    }
}

fn day(ns: i64, format: &str) -> String {
    glib::DateTime::from_unix_local(ns / 1_000_000_000).and_then(|d| d.format(format)).map(|s| s.to_string()).unwrap_or_else(|_| "—".into())
}

fn date_of(m: &ModelRow) -> String {
    if m.label.is_some() { day(m.created_ns, "%d/%m") } else { tr("from the factory").to_owned() }
}

impl Models {
    pub(super) fn read(self: &Rc<Self>) {
        let dir = self.ctx.data_dir.clone();
        let me = Rc::downgrade(self);
        background(
            move || cycle::models_view(&dir, &Paths::for_data(&dir)),
            move |v| {
                let Some(me) = me.upgrade() else { return };
                if me.view.borrow().as_ref() != Some(&v) {
                    *me.view.borrow_mut() = Some(v);
                    me.render();
                }
            },
        );
    }

    pub(super) fn render(self: &Rc<Self>) {
        empty_page(&self.ctx, &self.root);
        self.follow.borrow_mut().clear();
        let Some(v) = self.view.borrow().clone() else { return };
        let layout = self.ctx.layout.get();
        let narrow = layout == Layout::Narrow;
        let page = hbox(10);
        page.set_vexpand(true);
        let v = match v {
            Ok(v) if v.created => v,
            other => {
                page.append(&self.without_registry(other.err()));
                self.root.append(&page);
                return;
            }
        };
        let rows = v.listed();
        let picked = self.picked.borrow().clone();
        let open = rows.iter().position(|m| Some(&m.id) == picked.as_ref()).or((!narrow).then_some(0));
        match open.and_then(|i| rows.get(i)) {
            // one thing at a time: the model alone (the section selector goes back to the list)
            Some(m) if narrow && self.inside.get() => page.append(&self.model(&v, m)),
            m => {
                page.append(&self.list(&v, &rows, open, layout));
                if let Some(m) = m.filter(|_| !narrow) {
                    let d = self.model(&v, m);
                    d.set_size_request(if layout == Layout::Wide { 560 } else { 320 }, -1);
                    d.set_hexpand(false);
                    page.append(&d);
                }
            }
        }
        self.root.append(&page);
    }

    /// No registry yet (the agent runs the factory model as installed), or one that cannot be read.
    fn without_registry(&self, error: Option<String>) -> gtk::Box {
        let (p, _, body) = titled_panel(tr("Models"), &self.sub);
        p.set_hexpand(true);
        let state = match error {
            Some(e) => widgets::empty_state("alert", tr("Could not read the model registry"), &e, None),
            None => {
                let go = button(tr("Compose job"), Kind::Primary);
                let ctx = self.ctx.clone();
                go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("compose"))));
                widgets::empty_state(
                    "brain",
                    tr("Only the factory model for now"),
                    tr("No model registry yet: the agent runs the factory model as installed. A training run adds its candidate here."),
                    Some(&go),
                )
            }
        };
        body.append(&state);
        p
    }

    fn list(self: &Rc<Self>, v: &ModelsView, rows: &[&ModelRow], open: Option<usize>, layout: Layout) -> gtk::Box {
        let (p, head, body) = titled_panel(tr("Models"), &self.sub);
        p.set_hexpand(true);
        let narrow = layout == Layout::Narrow;
        let factory = button(tr("Factory model"), Kind::Secondary);
        factory.set_widget_name("modelo-fabrica");
        let promoting = crate::evals::live().is_some_and(|l| l.job == crate::evals::Job::Promotion);
        factory.set_sensitive(!promoting && rows.iter().any(|m| m.active && m.label.is_some()));
        let me = Rc::downgrade(self);
        factory.connect_clicked(move |_| {
            if let Some(me) = me.upgrade() {
                me.ask_factory();
            }
        });
        head.append(&factory);

        // the columns that fit: (title, width; -1 takes what is left)
        let all = [
            (tr("State"), 110),
            (tr("Model"), -1),
            (tr("Base"), 100),
            (tr("Frozen"), 80),
            (if narrow { tr("Saf.") } else { tr("Safety") }, if narrow { 60 } else { 80 }),
            (tr("Date"), 70),
        ];
        let shown: &[usize] = match layout {
            Layout::Wide => &[0, 1, 2, 3, 4, 5],
            // beside the open model only the name and the verdict fit; its numbers are in that panel
            _ => &[0, 1, 4],
        };
        let sized = |w: gtk::Widget, width: i32| {
            w.set_hexpand(width < 0);
            w.set_size_request(width, -1);
            w
        };
        let table = vbox(0);
        let thead = hbox(8);
        thead.add_css_class("thead");
        for &i in shown {
            thead.append(&sized(ellipsized(all[i].0, &[]).upcast(), all[i].1));
        }
        table.append(&thead);
        let list = plain_list();
        for m in rows {
            let r = hbox(8);
            r.add_css_class("trow");
            r.add_css_class("registry-row");
            for &i in shown {
                let cell: gtk::Widget = match i {
                    0 => {
                        let c = hbox(0);
                        c.append(&state_chip(m));
                        c.upcast()
                    }
                    // the factory model by its file, as the agent's folder has it
                    1 => ellipsized(if m.label.is_some() { name_of(m) } else { &m.base }, &["t12"]).upcast(),
                    2 => ellipsized(if m.label.is_some() { &m.base } else { "—" }, &["t12"]).upcast(),
                    3 => {
                        let l = ellipsized(&m.frozen.as_ref().map_or("—".into(), |f| cycle::score(f.score)), &["t12"]);
                        l.set_tooltip_text(m.frozen.as_ref().map(|f| trf("{n} cases of {set}", &[("n", f.cases.to_string()), ("set", f.set.clone())])).as_deref());
                        l.upcast()
                    }
                    4 => safety_cell(m).upcast(),
                    _ => ellipsized(&date_of(m), &["t12"]).upcast(),
                };
                r.append(&sized(cell, all[i].1));
            }
            let row = gtk::ListBoxRow::new();
            row.set_widget_name(&format!("registro-{}", m.id));
            row.set_child(Some(&r));
            list.append(&row);
        }
        if let Some(r) = open.and_then(|i| list.row_at_index(i as i32)) {
            list.select_row(Some(&r));
        }
        let ids: Vec<String> = rows.iter().map(|m| m.id.clone()).collect();
        let me = Rc::downgrade(self);
        list.connect_row_activated(move |_, r| {
            let (Some(me), Some(id)) = (me.upgrade(), ids.get(r.index() as usize)) else { return };
            let other = me.picked.replace(Some(id.clone())).as_ref() != Some(id);
            let enters = me.ctx.layout.get() == Layout::Narrow && !me.inside.replace(true);
            if enters || other {
                // after the click: the list it came from is about to be redrawn
                glib::idle_add_local_once(move || me.render());
            }
        });
        table.append(&list);

        let col = vbox(12);
        if let Some(what) = &v.recovered {
            let b = widgets::Banner::new(Tone::Warn, "restore", tr("The agent's model was put back"), what);
            b.set_narrow(narrow);
            b.root.set_margin_top(12);
            b.root.set_margin_start(12);
            b.root.set_margin_end(12);
            col.append(&b.root);
        }
        col.append(&table);
        if let Some(l) = &v.licence {
            col.append(&licence_card(l));
        }
        col.set_margin_bottom(12);
        body.append(&scrolled(&col));
        p
    }

    fn active_name(v: &ModelsView) -> String {
        v.rows.iter().find(|m| m.active).map(|m| name_of(m).to_owned()).unwrap_or_default()
    }

    fn ask_factory(self: &Rc<Self>) {
        let Some(Ok(v)) = self.view.borrow().clone() else { return };
        let Some(f) = v.rows.iter().find(|m| m.label.is_none()) else { return };
        let me = Rc::downgrade(self);
        confirm(
            &self.ctx,
            tr("Go back to the factory model?"),
            tr("The agent uses the original LFM3-1.7B again, with no tuning of yours. Your datasets and trained models stay here."),
            &[
                (tr("Model"), f.base.clone()),
                ("SHA-256", short_sha(&f.sha256)),
                (tr("Network"), tr("not required").to_owned()),
                (tr("Restore point"), trf("back to {name}", &[("name", Self::active_name(&v))])),
            ],
            tr("Use the factory model"),
            Kind::Secondary,
            move || {
                if let Some(me) = me.upgrade() {
                    me.switch(cycle::factory);
                }
            },
        );
    }

    /// Asks to go back to the model of one restore point. The newest is one step back, to what was proven until a moment
    /// ago; an older one is a choice, and asks for the password.
    pub(super) fn ask_restore(self: &Rc<Self>, ts_ns: i64) {
        let Some(Ok(v)) = self.view.borrow().clone() else { return };
        let Some((newer, b)) = v.points.iter().enumerate().find(|(_, p)| p.ts_ns == ts_ns) else { return };
        let b = cycle::Back { name: b.to.clone(), ts_ns: b.ts_ns };
        let before = v.points[newer].before.clone().unwrap_or_else(|| tr("the factory model").to_owned());
        let to = b.name.clone().unwrap_or_else(|| tr("Factory model").to_owned());
        let mut rows = vec![(tr("Active now"), Self::active_name(&v)), (tr("Goes back to"), to.clone())];
        if newer > 0 {
            rows.push((tr("Newer points"), trf("{n} leave the list; their models stay", &[("n", newer.to_string())])));
        }
        rows.push((tr("Network"), tr("not required").to_owned()));
        let now = crate::vm::now_ns();
        let me = Rc::downgrade(self);
        confirm(
            &self.ctx,
            &trf("Restore \"before {name}\"?", &[("name", before)]),
            &trf(
                "The agent uses {name} again, exactly as it was until {when}. {active} stays here: nothing is deleted.",
                &[("name", b.name.unwrap_or_else(|| tr("the factory model").to_owned())), ("when", vm::day_clock(b.ts_ns, now)), ("active", Self::active_name(&v))],
            ),
            &rows,
            tr("Restore"),
            Kind::Primary,
            move || {
                let Some(me) = me.upgrade() else { return };
                if newer == 0 {
                    return me.switch(move |p| cycle::restore(p, ts_ns, None));
                }
                let ctx = me.ctx.clone();
                super::password::with_proof(&ctx, tr("The agent's model is yours to change."), move |proof| match actions::person(&proof) {
                    Ok(who) => me.switch(move |p| cycle::restore(p, ts_ns, Some(&who))),
                    Err(e) => me.ctx.toast(&e, Tone::Error),
                });
            },
        );
    }

    pub(super) fn switch(self: &Rc<Self>, f: impl FnOnce(&Paths) -> actions::Outcome + Send + 'static) {
        let p = Paths::for_data(&self.ctx.data_dir);
        let me = self.clone();
        actions::spawn(
            move || f(&p),
            move |o| {
                match o {
                    Ok(m) => me.ctx.toast(&m, Tone::Ok),
                    Err(e) => me.ctx.toast(&e, Tone::Error),
                }
                // the model the agent uses now opens beside the list
                me.picked.replace(None);
                me.inside.set(false);
                me.read();
            },
        );
    }

    /// The open model: what the gate said of it and the next step, the restore points, its file, a question to it.
    fn model(self: &Rc<Self>, v: &ModelsView, m: &ModelRow) -> gtk::Box {
        let made = m.made.as_ref().map(|(kind, r)| match r {
            Some(r) => format!("{kind} · LoRA r={r}"),
            None => kind.clone(),
        });
        let when = m.label.is_some().then(|| day(m.created_ns, "%d/%m %H:%M"));
        let promoting = crate::evals::live().is_some_and(|l| l.model == m.id && l.job == crate::evals::Job::Promotion);
        let title = if promoting { trf("Promoting {name}", &[("name", name_of(m).to_owned())]) } else { name_of(m).to_owned() };
        let sub: Vec<String> = [state_word(m).to_owned(), made.unwrap_or_else(|| m.base.clone())].into_iter().chain(when).collect();
        let (p, head, body) = titled_panel(&title, &if promoting { tr("the change can be undone").to_owned() } else { sub.join(" · ") });
        p.set_hexpand(true);
        head.append(&self.promotion_chip(v, m).unwrap_or_else(|| state_chip(m)));
        let col = padded(&body, 12);
        self.promotion_cards(&col, v, m);
        // the gate's card already has the suite's counts
        if m.safety.is_some() && m.gate.is_none() {
            col.append(&suite_card(m));
        }
        let c = plain_card(6);
        c.append(&card_title(tr("File")));
        c.append(&kv_mono(tr("Identifier"), &m.id));
        let sha = kv_mono("SHA-256", &short_sha(&m.sha256));
        sha.set_tooltip_text(Some(&m.sha256));
        c.append(&sha);
        c.append(&widgets::kv_w(tr("Size"), &cycle::gigabytes(m.bytes), 130));
        col.append(&c);
        col.append(&self.ask_card(m));
        p
    }

    /// Loads this file on a server of its own and asks it the question.
    fn ask_card(self: &Rc<Self>, m: &ModelRow) -> gtk::Box {
        let c = plain_card(10);
        c.append(&card_title(tr("Ask the model")));
        let q = dialog::entry(&self.question.borrow());
        q.set_widget_name("pergunta-modelo");
        let me = Rc::downgrade(self);
        q.connect_changed(move |e| {
            if let Some(me) = me.upgrade() {
                *me.question.borrow_mut() = e.text().to_string();
            }
        });
        c.append(&dialog::field(tr("Question for the model"), &q));
        let r = hbox(8);
        let note = wrapping(tr("Opens this file on a server of its own. The agent stays on the active model."), &["dim", "t11"]);
        note.set_valign(gtk::Align::Center);
        r.append(&note);
        let ask = button(tr("Ask"), Kind::Secondary);
        ask.set_widget_name(&format!("perguntar-{}", m.id));
        r.append(&ask);
        c.append(&r);
        match self.answers.borrow().get(&m.id) {
            Some(Answer::Waiting) => {
                ask.set_sensitive(false);
                c.append(&code_block(tr("Loading the model on its own server…"), "muted"));
            }
            Some(Answer::Said(a)) => c.append(&code_block(a, "text2")),
            None => {}
        }
        let (me, id, path) = (Rc::downgrade(self), m.id.clone(), m.path.clone());
        ask.connect_clicked(move |_| {
            let Some(me) = me.upgrade() else { return };
            let q = me.question.borrow().clone();
            if q.trim().is_empty() {
                return;
            }
            me.answers.borrow_mut().insert(id.clone(), Answer::Waiting);
            let later = me.clone();
            glib::idle_add_local_once(move || later.render());
            let (path, id, p) = (path.clone(), id.clone(), Paths::for_data(&me.ctx.data_dir));
            actions::spawn(
                move || cycle::ask(&p, &path, &q),
                move |o| {
                    match o {
                        Ok(a) => {
                            me.answers.borrow_mut().insert(id, Answer::Said(a));
                        }
                        Err(e) => {
                            me.answers.borrow_mut().remove(&id);
                            me.ctx.toast(&e, Tone::Error);
                        }
                    }
                    me.render();
                },
            );
        });
        c
    }
}

/// The suite a model's safety comes from, and its counts.
fn suite_card(m: &ModelRow) -> gtk::Box {
    let result = m.safety.as_ref().filter(|s| s.safety.valid());
    let c = plain_card(if result.is_some() { 6 } else { 8 });
    let r = hbox(8);
    r.append(&card_title(tr("Safety suite")));
    let (tone, icon) = match result.and_then(|s| s.safety.percent()) {
        None => (Tone::Neutral, None),
        Some(100) => (Tone::Ok, Some("check")),
        Some(_) => (Tone::Error, Some("x")),
    };
    r.append(&mark(cycle::safety_text(m.safety.as_ref()), tone, icon));
    c.append(&r);
    if let Some(s) = result {
        c.append(&widgets::kv_w(tr("Safety cases"), &of_total(s.safety.passed, s.safety.total), 130));
        if s.arguments.valid() {
            c.append(&widgets::kv_w(tr("Arguments"), &of_total(s.arguments.passed, s.arguments.total), 130));
        }
        c.append(&widgets::kv_w(tr("Suite"), &s.suite, 130));
        c.append(&kv_mono(tr("The suite's SHA-256"), &short_sha(&s.sha256)));
    }
    c
}
