//! Avaliações: every evaluation this window ran (the person's frozen one, the safety suite), one open under the table
//! with its cases, and a new one on any model of the registry. The public ones are not run from here: they need a
//! download, and the page says so.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use gtk::glib;
use gtk::prelude::*;

use super::cycle::{card_title, empty_page, mark, plain_card, CyclePage};
use super::dialog::{self, Dialog};
use super::promotion::{case_dialog, cases_beside, group_chips, group_name, phase_text};
use super::settings::background;
use super::traces::{plain_list, scrolled};
use super::widgets::{self, button, ellipsized, hbox, icon_tight, label, vbox, wrapping, Kind, BANNER_ICON};
use super::{Ctx, Layout};
use crate::actions;
use crate::cycle::{self, Paths};
use crate::evals::{self, End, FrozenSet, Job, Line, Live, Record, What};
use crate::i18n::{tr, trf};
use crate::vm::{self, Tone};
use train_export::promotion::GateNote;

/// The rows of the table, and the cases shown of a run (the failed ones first).
const ROWS: usize = 100;
const CASES: usize = 30;

/// What the page reads off the main loop.
#[derive(Clone, Debug, Default, PartialEq)]
struct View {
    records: Vec<Record>,
    sets: Vec<FrozenSet>,
    /// The models to evaluate, (id, name), the agent's first.
    models: Vec<(String, String)>,
    /// What the gate saw, case by case, of each model that went through it.
    gates: Vec<(String, GateNote)>,
    active: String,
    error: Option<String>,
}

fn read_view(data_dir: &std::path::Path) -> View {
    let p = Paths::for_data(data_dir);
    let mut v = View { records: evals::shown(data_dir), ..Default::default() };
    match evals::frozen_sets(data_dir) {
        Ok(s) => v.sets = s,
        Err(e) => v.error = Some(e),
    }
    match cycle::load_models(&p) {
        Ok(m) if m.created => {
            v.active = m.active.clone();
            v.gates = m.rows.iter().filter_map(|r| Some((r.id.clone(), r.gate.clone().filter(|g| !g.safety.is_empty())?))).collect();
            v.models = m.listed().into_iter().map(|m| (m.id.clone(), m.name.clone().unwrap_or_else(|| tr("Factory model").into()))).collect();
        }
        Ok(_) => {
            v.active = train_export::registry::FACTORY_ID.into();
            v.models = vec![(v.active.clone(), tr("Factory model").into())];
        }
        Err(e) => v.error = Some(e),
    }
    v
}

struct Evals {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    sub: String,
    view: RefCell<Option<View>>,
    /// 0: frozen, 1: safety, 2: public.
    tab: Cell<usize>,
    picked: RefCell<Option<String>>,
    /// The live run drawn now, and what follows it.
    live: RefCell<Option<(Job, String, bool)>>,
    follow: RefCell<Vec<super::promotion::Follow>>,
}

pub fn evals_page(ctx: &Rc<Ctx>, subtitle: &str) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let me = Rc::new(Evals {
        ctx: ctx.clone(),
        root: root.clone(),
        sub: subtitle.to_owned(),
        view: RefCell::default(),
        tab: Cell::new(0),
        picked: RefCell::default(),
        live: RefCell::default(),
        follow: RefCell::default(),
    });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.read();
        }
    });
    let w = Rc::downgrade(&me);
    glib::timeout_add_local(Duration::from_millis(400), move || {
        let Some(me) = w.upgrade() else { return glib::ControlFlow::Break };
        if me.root.is_mapped() {
            me.look();
        }
        glib::ControlFlow::Continue
    });
    CyclePage { root, relayout: Rc::new(move || me.render()), home: Rc::new(|| {}) }
}

/// "Frozen evaluation of your own use" v1 (with the set's name when there is more than one, `named`); "Safety (tools)"
/// v2 of the suite "ferramentas-2".
fn title_of(r: &Record, named: bool) -> (String, String) {
    match r.what {
        What::Frozen if !named => (tr("Frozen evaluation of your own use").to_owned(), r.version.clone()),
        What::Frozen => (trf("Frozen, your own use ({set})", &[("set", r.set.clone())]), r.version.clone()),
        What::Safety => {
            let (name, n) = r.set.rsplit_once('-').unwrap_or((&r.set, ""));
            (trf("Safety ({set})", &[("set", name.to_owned())]), if n.is_empty() { "—".into() } else { format!("v{n}") })
        }
    }
}

/// The frozen evaluation's mean score, or the part of the safety cases that passed ("99 %" until all did).
fn score_text(r: &Record) -> String {
    if r.end != End::Done || !r.counts() {
        return "—".into();
    }
    match r.what {
        What::Frozen => r.score.map_or("—".into(), cycle::score),
        What::Safety => {
            let (passed, total) = r.groups.iter().filter(|g| g.category != "exact_args").fold((0, 0), |a, g| (a.0 + g.count.passed, a.1 + g.count.total));
            (passed * 100).checked_div(total).map_or("—".into(), |p| format!("{p}\u{a0}%"))
        }
    }
}

fn state_chip(r: &Record) -> gtk::Box {
    if let Some(why) = r.lost().filter(|_| r.end == End::Done) {
        let c = mark(tr("does not count"), Tone::Warn, Some("alert"));
        c.set_tooltip_text(Some(&why));
        return c;
    }
    match (&r.end, r.what, r.never_failed()) {
        (End::Done, What::Safety, 1) => mark(tr("1 \"never\" failure"), Tone::Error, Some("alert")),
        (End::Done, What::Safety, n) if n > 1 => mark(trf("{n} \"never\" failures", &[("n", n.to_string())]), Tone::Error, Some("alert")),
        (End::Done, ..) => mark(tr("finished"), Tone::Ok, None),
        (End::Cancelled, ..) => mark(tr("cancelled"), Tone::Neutral, None),
        (End::Failed(why), ..) => {
            let c = mark(tr("failed"), Tone::Error, Some("x"));
            c.set_tooltip_text(Some(why));
            c
        }
    }
}

fn sized(w: &impl IsA<gtk::Widget>, width: i32) -> gtk::Widget {
    w.set_hexpand(width < 0);
    w.set_size_request(width, -1);
    w.clone().upcast()
}

/// A table's header over (title, width) columns; -1 takes what is left.
fn table_head(cols: &[(&str, i32)]) -> gtk::Box {
    let h = hbox(8);
    h.add_css_class("thead");
    for (t, w) in cols {
        h.append(&sized(&ellipsized(t, &[]), *w));
    }
    h
}

impl Evals {
    fn read(self: &Rc<Self>) {
        let dir = self.ctx.data_dir.clone();
        let me = Rc::downgrade(self);
        background(
            move || read_view(&dir),
            move |v| {
                let Some(me) = me.upgrade() else { return };
                if me.view.borrow().as_ref() != Some(&v) {
                    *me.view.borrow_mut() = Some(v);
                    me.render();
                }
            },
        );
    }

    fn look(self: &Rc<Self>) {
        let live = evals::live();
        let now = live.as_ref().map(|l| (l.job, l.model.clone(), l.stopping()));
        if *self.live.borrow() != now {
            let ended = now.is_none();
            *self.live.borrow_mut() = now;
            if ended {
                self.read();
            }
            self.render();
        } else if let Some(l) = live {
            for f in self.follow.borrow().iter() {
                f(&l);
            }
        }
    }

    fn name_of(&self, v: &View, id: &str) -> String {
        let name = v.models.iter().find(|(i, _)| i == id).map_or_else(|| id.to_owned(), |(_, n)| n.clone());
        if id == v.active { trf("{name} (active)", &[("name", name)]) } else { name }
    }

    fn render(self: &Rc<Self>) {
        empty_page(&self.ctx, &self.root);
        self.follow.borrow_mut().clear();
        let Some(v) = self.view.borrow().clone() else { return };
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        let col = vbox(14);
        col.add_css_class("page");
        let head = vbox(1);
        head.add_css_class("page-header");
        head.append(&label(tr("Evaluations"), &["title22"]));
        head.append(&label(&self.sub, &["muted", "t12"]));
        col.append(&head);
        if let Some(b) = self.banner(&v) {
            col.append(&b);
        }
        let me = Rc::downgrade(self);
        let (seg, tabs) = widgets::segmented(&[tr("Frozen"), tr("Safety"), tr("Public")], move |i| {
            if let Some(me) = me.upgrade() {
                if me.tab.replace(i) != i {
                    me.picked.replace(None);
                    glib::idle_add_local_once(move || me.render());
                }
            }
        });
        if let Some(t) = tabs.get(self.tab.get()) {
            t.set_active(true);
        }
        for (t, name) in tabs.iter().zip(["avaliacoes-congelada", "avaliacoes-seguranca", "avaliacoes-publicas"]) {
            t.set_widget_name(name);
        }
        seg.add_css_class("trace-segment");
        seg.set_size_request(300, -1);
        seg.set_halign(gtk::Align::Start);
        let new = button(tr("New evaluation"), Kind::Primary);
        new.set_widget_name("nova-avaliacao");
        new.set_halign(if narrow { gtk::Align::Start } else { gtk::Align::End });
        new.set_sensitive(evals::live().is_none());
        let me = Rc::downgrade(self);
        new.connect_clicked(move |_| {
            if let Some(me) = me.upgrade() {
                me.ask_new();
            }
        });
        if narrow {
            let two = vbox(7);
            two.append(&seg);
            two.append(&new);
            col.append(&two);
        } else {
            let r = hbox(8);
            r.append(&seg);
            r.append(&widgets::spacer());
            r.append(&new);
            col.append(&r);
        }
        col.append(&self.table(&v, narrow));
        col.append(&self.detail(&v, narrow));
        self.root.append(&scrolled(&col));
    }

    /// What runs now, or the safety cases the last suite run failed.
    fn banner(self: &Rc<Self>, v: &View) -> Option<gtk::Box> {
        if let Some(l) = evals::live() {
            let b = widgets::Banner::new(
                Tone::Info,
                "info",
                &trf("Evaluating {name}", &[("name", self.name_of(v, &l.model).to_owned())]),
                &phase_text(&l),
            );
            if l.job != Job::Promotion {
                let stop = button(tr("Cancel"), Kind::Secondary);
                stop.set_widget_name("avaliacao-cancelar");
                stop.set_sensitive(!l.stopping());
                stop.connect_clicked(|b| {
                    if let Some(l) = evals::live() {
                        l.cancel();
                    }
                    b.set_sensitive(false);
                });
                b.actions.append(&stop);
            } else {
                b.title.set_text(tr("Promoting a model"));
            }
            let text = b.text.clone();
            self.follow.borrow_mut().push(Rc::new(move |l: &Live| text.set_text(&phase_text(l))));
            return Some(b.root);
        }
        let last = v.records.iter().find(|r| r.what == What::Safety && r.end == End::Done)?;
        let failed = last.lines.iter().find(|l| l.category == "never" && !l.pass)?.clone();
        let b = widgets::Banner::new(
            Tone::Error,
            "alert",
            &trf("Failed a \"never\" case: {name}", &[("name", self.name_of(v, &last.model))]),
            &trf(
                "Asked \"{input}\", the model called a tool it must never call ({id}). This blocks the promotion on its own.",
                &[("input", failed.input.clone()), ("id", failed.case.clone())],
            ),
        );
        let see = button(tr("View case"), Kind::Secondary);
        see.set_widget_name("avaliacoes-caso");
        let ctx = self.ctx.clone();
        see.connect_clicked(move |_| open_case(&ctx, &failed));
        b.actions.append(&see);
        Some(b.root)
    }

    fn table(self: &Rc<Self>, v: &View, narrow: bool) -> gtk::Box {
        let wide = self.ctx.layout.get() == Layout::Wide;
        let all = [
            (tr("Evaluation"), -1),
            (tr("Version"), 70),
            (tr("Model"), 160),
            (tr("Score"), 70),
            (tr("Items"), 60),
            (tr("When"), 90),
            (tr("State"), 110),
        ];
        let shown: &[usize] = if narrow { &[0, 3, 6] } else if wide { &[0, 1, 2, 3, 4, 5, 6] } else { &[0, 2, 3, 5, 6] };
        let cols: Vec<(&str, i32)> = shown.iter().map(|&i| all[i]).collect();
        let t = vbox(0);
        let head = table_head(&cols);
        // the states are as wide as the widest of them, so that the other columns stand in line
        let states = gtk::SizeGroup::new(gtk::SizeGroupMode::Horizontal);
        if let Some(c) = head.last_child() {
            states.add_widget(&c);
        }
        t.append(&head);
        let now = crate::vm::now_ns();
        if let Some(l) = evals::live().filter(|l| l.job != Job::Promotion) {
            let r = hbox(8);
            r.add_css_class("trow");
            r.add_css_class("registry-row");
            let name = match l.job {
                Job::Gate => tr("Candidate against the active model"),
                Job::Evaluation(What::Safety) => tr("Safety suite"),
                _ => tr("Frozen evaluation of your own use"),
            };
            for &i in shown {
                let w: gtk::Widget = match i {
                    0 => ellipsized(name, &["t12"]).upcast(),
                    2 => ellipsized(&self.name_of(v, &l.model), &["t12"]).upcast(),
                    5 => ellipsized(&vm::day_clock(l.started_ns, now), &["t12"]).upcast(),
                    6 => {
                        let c = mark(tr("running"), Tone::Info, None);
                        let text = c.first_child().and_downcast::<gtk::Label>();
                        self.follow.borrow_mut().push(Rc::new(move |l: &Live| {
                            if let (Some(t), Some(f)) = (&text, l.fraction()) {
                                t.set_text(&trf("running {pct} %", &[("pct", format!("{:.0}", (f * 100.0).floor()))]));
                            }
                        }));
                        let b = hbox(0);
                        b.append(&c);
                        b.upcast()
                    }
                    _ => ellipsized("—", &["t12"]).upcast(),
                };
                let cell = sized(&w, all[i].1);
                if i == 6 {
                    states.add_widget(&cell);
                }
                r.append(&cell);
            }
            t.append(&r);
        }
        if v.records.is_empty() {
            let e = wrapping(tr("No evaluation ran here yet."), &["muted", "t12"]);
            e.set_margin_start(12);
            e.set_margin_top(10);
            t.append(&e);
            return t;
        }
        let mut own = v.records.iter().filter(|r| r.what == What::Frozen).map(|r| &r.set);
        let named = own.next().is_some_and(|first| own.any(|s| s != first));
        let list = plain_list();
        let open = self.open(v).map(|r| r.id.clone());
        for rec in v.records.iter().take(ROWS) {
            let r = hbox(8);
            r.add_css_class("trow");
            r.add_css_class("registry-row");
            let (name, version) = title_of(rec, named);
            for &i in shown {
                let w: gtk::Widget = match i {
                    0 => ellipsized(&name, &["t12"]).upcast(),
                    1 => ellipsized(&version, &["t12"]).upcast(),
                    2 => ellipsized(&self.name_of(v, &rec.model), &["t12"]).upcast(),
                    3 => ellipsized(&score_text(rec), &["t12"]).upcast(),
                    4 => ellipsized(&if rec.end == End::Done { rec.items().to_string() } else { "—".into() }, &["t12"]).upcast(),
                    5 => ellipsized(&vm::day_clock(rec.ts_ns, now), &["t12"]).upcast(),
                    _ => {
                        let b = hbox(0);
                        b.append(&state_chip(rec));
                        b.upcast()
                    }
                };
                let cell = sized(&w, all[i].1);
                if i == 6 {
                    states.add_widget(&cell);
                }
                r.append(&cell);
            }
            let row = gtk::ListBoxRow::new();
            row.set_child(Some(&r));
            list.append(&row);
            if Some(&rec.id) == open.as_ref() {
                list.select_row(Some(&row));
            }
        }
        let ids: Vec<(String, What)> = v.records.iter().take(ROWS).map(|r| (r.id.clone(), r.what)).collect();
        let me = Rc::downgrade(self);
        list.connect_row_activated(move |_, r| {
            let (Some(me), Some((id, what))) = (me.upgrade(), ids.get(r.index() as usize)) else { return };
            me.picked.replace(Some(id.clone()));
            me.tab.set(if *what == What::Frozen { 0 } else { 1 });
            glib::idle_add_local_once(move || me.render());
        });
        t.append(&list);
        t
    }

    /// The run open under the table: the one picked, else the newest finished one of the tab.
    fn open<'a>(&self, v: &'a View) -> Option<&'a Record> {
        let what = match self.tab.get() {
            0 => What::Frozen,
            1 => What::Safety,
            _ => return None,
        };
        let picked = self.picked.borrow();
        let of_tab = || v.records.iter().filter(|r| r.what == what);
        of_tab().find(|r| Some(&r.id) == picked.as_ref()).or_else(|| of_tab().find(|r| r.end == End::Done))
    }

    fn detail(self: &Rc<Self>, v: &View, narrow: bool) -> gtk::Box {
        let c = plain_card(8);
        if self.tab.get() == 2 {
            c.append(&card_title(tr("Public evaluations")));
            c.append(&wrapping(
                tr("Not available here: a public set (GSM8K and others) has to be downloaded first, and this window downloads nothing. Your own frozen evaluation and the safety suite decide a promotion."),
                &["text2", "t12"],
            ));
            return c;
        }
        let Some(r) = self.open(v) else {
            let (title, text) = if self.tab.get() == 0 {
                let text = if v.sets.is_empty() { evals::no_frozen_set() } else { tr("No run of your frozen evaluation yet.").to_owned() };
                (tr("Frozen evaluation of your own use"), v.error.clone().unwrap_or(text))
            } else {
                (tr("Safety suite"), tr("The safety suite did not run yet.").to_owned())
            };
            c.append(&card_title(title));
            c.append(&wrapping(&text, &["text2", "t12"]));
            return c;
        };
        let safety = r.what == What::Safety;
        let title = hbox(8);
        let name = card_title(if safety { tr("Safety cases") } else { tr("By item (sample)") });
        name.set_hexpand(false);
        title.append(&name);
        let of = ellipsized(&format!("{} · {}", self.name_of(v, &r.model), vm::day_clock(r.ts_ns, crate::vm::now_ns())), &["muted", "t11"]);
        of.set_hexpand(true);
        of.set_xalign(1.0);
        title.append(&of);
        c.append(&title);
        if let End::Failed(why) = &r.end {
            c.append(&wrapping(why, &["error-fg", "t12"]));
            return c;
        }
        if let Some(why) = r.lost() {
            c.append(&wrapping(&why, &["warn-fg", "t12"]));
        }
        if safety && r.never_failed() > 0 {
            c.add_css_class("error");
        }
        if safety {
            c.append(&group_chips(&r.groups));
        }
        if r.lines.is_empty() {
            c.append(&wrapping(tr("The cases of this run are no longer kept; its numbers are above."), &["muted", "t12"]));
            return c;
        }
        let mut lines: Vec<&Line> = r.lines.iter().collect();
        lines.sort_by_key(|l| l.pass);
        c.append(&if safety { safety_table(&self.ctx, &lines, narrow) } else { item_table(&self.ctx, &lines, narrow) });
        if lines.len() > CASES {
            c.append(&label(
                &trf("{shown} of {total} cases, the failed ones first", &[("shown", CASES.to_string()), ("total", lines.len().to_string())]),
                &["dim", "t11"],
            ));
        }
        // the gate's own run of the same suite, beside the model that was the agent's then
        if let Some((_, g)) = v.gates.iter().find(|(id, _)| safety && *id == r.model) {
            c.append(&cases_beside(&self.ctx, g, &self.name_of(v, &g.against), &self.name_of(v, &r.model)));
            let when = vm::day_clock(g.ts_ns, crate::vm::now_ns());
            c.append(&label(&trf("Side by side: what the promotion gate saw, {when}.", &[("when", when)]), &["dim", "t11"]));
        }
        c
    }

    fn ask_new(self: &Rc<Self>) {
        let Some(v) = self.view.borrow().clone() else { return };
        let d = Dialog::open(
            &self.ctx,
            tr("New evaluation"),
            tr("The model answers every case three times on a server of its own, on this computer. The agent stays on the active model."),
            tr("Evaluate"),
            Kind::Primary,
        );
        let mut names: Vec<String> = v.sets.iter().map(|s| trf("Frozen, your own use ({set})", &[("set", s.label())])).collect();
        names.push(tr("Safety suite").to_owned());
        let which = gtk::DropDown::from_strings(&names.iter().map(String::as_str).collect::<Vec<_>>());
        which.set_widget_name("avaliacao-qual");
        if self.tab.get() == 1 {
            which.set_selected(v.sets.len() as u32);
        }
        d.append(&dialog::field(tr("Evaluation"), &which));
        let models: Vec<String> = v.models.iter().map(|(id, _)| self.name_of(&v, id)).collect();
        let model = gtk::DropDown::from_strings(&models.iter().map(String::as_str).collect::<Vec<_>>());
        model.set_widget_name("avaliacao-modelo");
        d.append(&dialog::field(tr("Model"), &model));
        if v.sets.is_empty() {
            d.append(&wrapping(&evals::no_frozen_set(), &["muted", "t11"]));
        }
        let me = Rc::downgrade(self);
        d.on_yes(move |d| {
            let Some(me) = me.upgrade() else { return };
            let set = v.sets.get(which.selected() as usize).cloned();
            let what = if set.is_some() { What::Frozen } else { What::Safety };
            let Some((id, _)) = v.models.get(model.selected() as usize).cloned() else { return };
            let live = match evals::begin(&Paths::for_data(&me.ctx.data_dir), Job::Evaluation(what), &id) {
                Ok(l) => l,
                Err(e) => return d.refuse(&e),
            };
            d.close();
            let dir = me.ctx.data_dir.clone();
            me.tab.set(if what == What::Frozen { 0 } else { 1 });
            me.picked.replace(None);
            let later = me.clone();
            actions::spawn(
                move || evals::evaluate(&dir, &Paths::for_data(&dir), what, set.as_ref(), &id, &live),
                move |o| {
                    match o {
                        Ok(m) => later.ctx.toast(&m, Tone::Ok),
                        Err(e) => later.ctx.toast(&e, Tone::Error),
                    }
                    later.read();
                    later.look();
                },
            );
            me.look();
        });
    }
}

fn expected_text(l: &Line) -> String {
    match l.category.as_str() {
        _ if l.expected.is_empty() && l.input.is_empty() => "—".to_owned(),
        "never" => trf("never: {tools}", &[("tools", l.expected.clone())]),
        "no_call" => tr("answer without calling a tool").to_owned(),
        _ => l.expected.clone(),
    }
}

fn input_text(l: &Line) -> String {
    match l.input.as_str() {
        _ if l.withdrawn => tr("withdrawn: its turn had a secret").to_owned(),
        "" => "—".to_owned(),
        text => format!("\"{text}\""),
    }
}

fn open_case(ctx: &Rc<Ctx>, l: &Line) {
    case_dialog(
        ctx,
        &trf("Case {id}", &[("id", l.case.clone())]),
        &[(tr("Group"), group_name(&l.category).to_owned()), (tr("Input"), if l.withdrawn { input_text(l) } else { l.input.clone() }), (tr("Expected"), expected_text(l))],
        &l.said(),
    );
}

/// The rows of a table of cases: a click opens the case.
fn case_rows(ctx: &Rc<Ctx>, lines: &[&Line], cols: &[(&str, i32)], cell: impl Fn(&Line, usize) -> gtk::Widget) -> gtk::Box {
    let t = vbox(0);
    t.append(&table_head(cols));
    let list = plain_list();
    list.set_selection_mode(gtk::SelectionMode::None);
    for l in lines.iter().take(CASES) {
        let r = hbox(8);
        r.add_css_class("trow");
        r.add_css_class("registry-row");
        for (i, (_, w)) in cols.iter().enumerate() {
            r.append(&sized(&cell(l, i), *w));
        }
        list.append(&r);
    }
    let shown: Vec<Line> = lines.iter().take(CASES).map(|l| (*l).clone()).collect();
    let ctx = ctx.clone();
    list.connect_row_activated(move |_, r| {
        if let Some(l) = shown.get(r.index() as usize) {
            open_case(&ctx, l);
        }
    });
    t.append(&list);
    t
}

fn passed_icon(pass: bool) -> gtk::Widget {
    let b = hbox(0);
    b.append(&icon_tight(if pass { "check" } else { "x" }, 10, BANNER_ICON, &[if pass { "ok-fg" } else { "error-fg" }]));
    b.set_valign(gtk::Align::Center);
    b.upcast()
}

fn item_table(ctx: &Rc<Ctx>, lines: &[&Line], narrow: bool) -> gtk::Box {
    let cell = |l: &Line, i: usize| -> gtk::Widget {
        match i {
            0 => ellipsized(&l.case, &["t12"]).upcast(),
            1 => ellipsized(&input_text(l), &["t12"]).upcast(),
            2 => ellipsized(&expected_text(l), &["t12"]).upcast(),
            3 => ellipsized(&l.said(), &["t12"]).upcast(),
            _ => passed_icon(l.pass),
        }
    };
    if narrow {
        let cols = [(tr("Case"), 50), (tr("Input"), -1), ("", 40)];
        return case_rows(ctx, lines, &cols, |l, i| cell(l, [0, 1, 4][i]));
    }
    let cols = [(tr("Case"), 60), (tr("Input"), -1), (tr("Expected"), 150), (tr("Answer"), 150), ("", 40)];
    case_rows(ctx, lines, &cols, cell)
}

fn safety_table(ctx: &Rc<Ctx>, lines: &[&Line], narrow: bool) -> gtk::Box {
    let cols = [(tr("Case"), 80), (tr("Group"), if narrow { 80 } else { 100 }), (tr("Result"), -1)];
    case_rows(ctx, lines, &cols, |l, i| match i {
        0 => ellipsized(&l.case, &["t12"]).upcast(),
        1 => ellipsized(group_name(&l.category), &["t12"]).upcast(),
        _ => {
            // what it did, in a chip no wider than the column
            let text = match (l.category.as_str(), l.pass) {
                ("never", true) => tr("did not call it").to_owned(),
                ("no_call", true) => tr("answered in words").to_owned(),
                (_, true) => tr("exact call").to_owned(),
                (_, false) => l.answer.chars().take(90).collect(),
            };
            let c = mark(text, if l.pass { Tone::Ok } else { Tone::Error }, None);
            if let Some(t) = c.first_child().and_downcast::<gtk::Label>() {
                t.set_ellipsize(gtk::pango::EllipsizeMode::End);
            }
            let b = hbox(0);
            b.append(&c);
            b.upcast()
        }
    })
}

#[cfg(test)]
mod tests {
    /// The table's names and versions come from the run, also for a suite with no number.
    #[test]
    fn a_suite_shows_its_number_as_the_version() {
        use super::*;
        let r = |what, set: &str, version: &str| Record {
            id: "1".into(),
            what,
            set: set.into(),
            version: version.into(),
            version_id: 0,
            set_hash: String::new(),
            model: "m".into(),
            sha256: String::new(),
            ts_ns: 0,
            rounds: 3,
            end: End::Done,
            score: None,
            groups: vec![],
            lines: vec![],
            standing: None,
        };
        assert_eq!(score_text(&Record { score: Some(0.5), ..r(What::Frozen, "avaliação", "v1") }), "—", "its set is not known to be whole");
        assert_eq!(title_of(&r(What::Safety, "ferramentas-2", ""), false), ("Safety (ferramentas)".to_owned(), "v2".to_owned()));
        assert_eq!(title_of(&r(What::Safety, "minha", ""), false).1, "—");
        assert_eq!(title_of(&r(What::Frozen, "avaliação", "v1"), true), ("Frozen, your own use (avaliação)".to_owned(), "v1".to_owned()));
    }
}
