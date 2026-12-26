//! Treino › Trabalhos: the queue and the history (`crate::jobs`), beside the job picked in it.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use gtk::glib;
use gtk::prelude::*;

use super::cycle::{empty_page, mark, padded, titled_panel, CyclePage};
use super::dialog::confirm;
use super::settings::background;
use super::traces::{panel, plain_list, scrolled};
use super::widgets::{self, button, ellipsized, hbox, label, meter, vbox, wrapping, Kind};
use super::{Ctx, Layout, Nav, Section};
use crate::cycle::{self, Paths};
use crate::i18n::{tr, trf};
use crate::jobs::{self, JobRow, State};
use crate::monitor::{self, Stop};
use crate::queue;
use crate::vm::{self, thousands, Tone};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Show {
    All,
    Active,
    Done,
    Failed,
}

impl Show {
    fn has(self, r: &JobRow) -> bool {
        match self {
            Show::All => true,
            Show::Active => r.active(),
            Show::Done => matches!(r.state, State::Done | State::Wrong),
            Show::Failed => matches!(r.state, State::Failed | State::Lost),
        }
    }
}

struct Jobs {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    rows: RefCell<Option<Vec<JobRow>>>,
    /// The free GPU memory, in MiB.
    free: Cell<Option<u64>>,
    chip: RefCell<Option<gtk::Box>>,
    reading: Cell<bool>,
    show: Cell<Show>,
    picked: RefCell<Option<String>>,
    inside: Cell<bool>,
    scroll: RefCell<Option<gtk::ScrolledWindow>>,
}

pub fn jobs_page(ctx: &Rc<Ctx>) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let me = Rc::new(Jobs {
        ctx: ctx.clone(),
        root: root.clone(),
        rows: RefCell::default(),
        free: Cell::new(None),
        chip: RefCell::default(),
        reading: Cell::new(false),
        show: Cell::new(Show::All),
        picked: RefCell::default(),
        inside: Cell::new(false),
        scroll: RefCell::default(),
    });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.read();
        }
    });
    let w = Rc::downgrade(&me);
    glib::timeout_add_local(Duration::from_secs(3), move || {
        let Some(me) = w.upgrade() else { return glib::ControlFlow::Break };
        if me.root.is_mapped() {
            me.read();
        }
        glib::ControlFlow::Continue
    });
    let w = Rc::downgrade(&me);
    let home = move || {
        if let Some(me) = w.upgrade() {
            if me.inside.replace(false) {
                me.render();
            }
        }
    };
    CyclePage { root, relayout: Rc::new(move || me.render()), home: Rc::new(home) }
}

fn state_mark(s: State) -> gtk::Box {
    let (text, tone) = match s {
        State::Training => (tr("Training now"), Tone::Accent),
        State::Waiting => (tr("In the queue"), Tone::Info),
        State::Asking => (tr("Asks again"), Tone::Warn),
        State::Paused => (tr("Paused"), Tone::Neutral),
        State::Cancelled => (tr("Cancelled"), Tone::Neutral),
        State::Done => (tr("Finished"), Tone::Ok),
        State::Wrong => (tr("Went wrong"), Tone::Error),
        State::Failed => (tr("Failed"), Tone::Error),
        State::Lost => (tr("Interrupted"), Tone::Error),
    };
    mark(text, tone, None)
}

fn set_text(r: &JobRow) -> String {
    match r.rows {
        Some(n) => format!("{} ({})", r.dataset, thousands(n as i64)),
        None => r.dataset.clone(),
    }
}

fn time_text(r: &JobRow) -> String {
    r.seconds.map_or_else(|| "—".into(), jobs::span)
}

impl Jobs {
    fn read(self: &Rc<Self>) {
        if self.reading.replace(true) {
            return;
        }
        let dir = self.ctx.data_dir.clone();
        let me = Rc::downgrade(self);
        background(
            move || {
                let mut rows = jobs::list(&dir, &Paths::for_data(&dir));
                // the page is drawn again when what it says changes, not at every second of a long training
                for s in rows.iter_mut().filter(|r| r.state == State::Training).filter_map(|r| r.seconds.as_mut()) {
                    *s = if *s < 60 { *s } else { *s / 60 * 60 };
                }
                (rows, train_runner::gpu::query().ok().map(|g| g.free_mib()))
            },
            move |(rows, free)| {
                let Some(me) = me.upgrade() else { return };
                me.reading.set(false);
                me.free.set(free);
                if me.rows.borrow().as_ref() == Some(&rows) {
                    return me.free_chip();
                }
                *me.rows.borrow_mut() = Some(rows);
                me.render();
            },
        );
    }

    fn free_chip(&self) {
        if let Some(c) = self.chip.borrow().as_ref() {
            widgets::clear(c);
            let text = match self.free.get() {
                Some(n) => trf("GPU free {n} GB", &[("n", cycle::decimal(n as f64 / 1024.0, 1))]),
                None => tr("No NVIDIA GPU answered").into(),
            };
            let m = mark(text, Tone::Neutral, None);
            m.prepend(&widgets::icon_tight("cpu", 10, 0.62, &[]));
            c.append(&m);
        }
    }

    fn later(self: &Rc<Self>) {
        // after the click: what was clicked is about to be redrawn
        let me = self.clone();
        glib::idle_add_local_once(move || me.render());
    }

    fn render(self: &Rc<Self>) {
        let at = self.scroll.borrow().as_ref().map(|s| s.vadjustment().value());
        empty_page(&self.ctx, &self.root);
        self.chip.replace(None);
        self.scroll.replace(None);
        let Some(rows) = self.rows.borrow().clone() else { return };
        let layout = self.ctx.layout.get();
        let narrow = layout == Layout::Narrow;
        let open = {
            let p = self.picked.borrow();
            rows.iter().find(|r| Some(r.id()) == *p).or(if narrow { None } else { rows.iter().find(|r| self.show.get().has(r)) }).cloned()
        };
        let page = hbox(10);
        page.set_vexpand(true);
        let detail = open.as_ref().filter(|_| !narrow || self.inside.get());
        if !(narrow && detail.is_some()) {
            page.append(&self.list(&rows, open.as_ref(), layout));
        }
        if let Some(r) = detail {
            page.append(&self.detail(r, layout));
        }
        self.root.append(&page);
        if let (Some(v), Some(s)) = (at, self.scroll.borrow().clone()) {
            glib::idle_add_local_once(move || s.vadjustment().set_value(v));
        }
    }

    fn list(self: &Rc<Self>, rows: &[JobRow], open: Option<&JobRow>, layout: Layout) -> gtk::Box {
        let narrow = layout == Layout::Narrow;
        let (p, head, body) = titled_panel(tr("Jobs"), if narrow { "" } else { tr("queue and history · 1 GPU, one training at a time") });
        p.set_hexpand(true);
        let new = if narrow {
            let b = gtk::Button::new();
            b.add_css_class("round-action");
            b.set_valign(gtk::Align::Center);
            b.set_child(Some(&widgets::icon("plus", 16, &[])));
            b.set_tooltip_text(Some(tr("New job")));
            b.update_property(&[gtk::accessible::Property::Label(tr("New job"))]);
            b
        } else {
            button(tr("New job"), Kind::Primary)
        };
        new.set_widget_name("trabalhos-novo");
        let ctx = self.ctx.clone();
        new.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("compose"))));
        head.append(&new);
        if rows.is_empty() {
            let go = button(tr("Compose job"), Kind::Primary);
            let ctx = self.ctx.clone();
            go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("compose"))));
            body.append(&widgets::empty_state("cpu", tr("No training yet"), tr("What you train is listed here, with how it went."), Some(&go)));
            return p;
        }

        let col = vbox(if narrow { 8 } else { 10 });
        let shows: &[(Show, &'static str)] = &if narrow {
            vec![(Show::All, tr("All")), (Show::Active, tr("Active ones")), (Show::Failed, tr("Failures"))]
        } else {
            vec![(Show::All, tr("All")), (Show::Active, tr("Under way")), (Show::Done, tr("Finished ones")), (Show::Failed, tr("Failures"))]
        };
        let names: Vec<&str> = shows.iter().map(|s| s.1).collect();
        let (seg, tabs) = widgets::segmented(&names, |_| {});
        tabs[shows.iter().position(|s| s.0 == self.show.get()).unwrap_or(0)].set_active(true);
        for (b, (s, _)) in tabs.iter().zip(shows) {
            let (me, s) = (Rc::downgrade(self), *s);
            b.set_widget_name(&format!("trabalhos-{s:?}").to_lowercase());
            b.set_hexpand(narrow);
            b.connect_toggled(move |b| {
                let Some(me) = me.upgrade() else { return };
                if b.is_active() && me.show.replace(s) != s {
                    me.later();
                }
            });
        }
        let bar = hbox(8);
        seg.set_hexpand(narrow);
        bar.append(&seg);
        if !narrow {
            bar.append(&widgets::spacer());
            let chip = hbox(0);
            chip.set_valign(gtk::Align::Center);
            bar.append(&chip);
            self.chip.replace(Some(chip));
            self.free_chip();
        }
        col.append(&bar);
        let shown: Vec<&JobRow> = rows.iter().filter(|r| self.show.get().has(r)).collect();
        if shown.is_empty() {
            col.append(&widgets::empty_state("list", tr("No job here"), tr("No training is in this list now."), None));
        } else if narrow {
            for r in shown {
                col.append(&self.card(r));
            }
        } else {
            col.append(&self.table(&shown, open, layout));
        }
        if narrow {
            col.add_css_class("panel-body");
        }
        let s = scrolled(&col);
        body.append(&s);
        self.scroll.replace(Some(s));
        p
    }

    fn table(self: &Rc<Self>, rows: &[&JobRow], open: Option<&JobRow>, layout: Layout) -> gtk::Box {
        let all = [(tr("State"), 110), (tr("Type"), 130), (tr("Model"), 130), (tr("Dataset"), -1), (tr("Duration"), 90), (tr("Result"), 160)];
        // beside the open job a medium window has no room for the rest; it is in that panel
        let shown: &[usize] = if layout == Layout::Wide { &[0, 1, 2, 3, 4, 5] } else { &[0, 1, 3] };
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
        for r in rows {
            let line = hbox(8);
            line.add_css_class("trow");
            line.add_css_class("registry-row");
            for &i in shown {
                let cell: gtk::Widget = match i {
                    0 => {
                        let c = hbox(0);
                        c.append(&state_mark(r.state));
                        c.upcast()
                    }
                    1 => ellipsized(&r.kind, &["t12"]).upcast(),
                    2 => ellipsized(&r.base, &["t12"]).upcast(),
                    3 => ellipsized(&set_text(r), &["t12"]).upcast(),
                    4 => ellipsized(&time_text(r), &["t12"]).upcast(),
                    _ => {
                        let l = ellipsized(&r.result, &["t12"]);
                        l.set_tooltip_text(Some(&r.result));
                        l.upcast()
                    }
                };
                line.append(&sized(cell, all[i].1));
            }
            let row = gtk::ListBoxRow::new();
            row.set_widget_name(&format!("trabalho-{}", r.id()));
            row.set_child(Some(&line));
            list.append(&row);
            if open == Some(*r) {
                list.select_row(Some(&row));
            }
        }
        let ids: Vec<String> = rows.iter().map(|r| r.id()).collect();
        let me = Rc::downgrade(self);
        list.connect_row_activated(move |_, r| {
            let (Some(me), Some(id)) = (me.upgrade(), ids.get(r.index() as usize)) else { return };
            if me.picked.replace(Some(id.clone())).as_ref() != Some(id) {
                me.later();
            }
        });
        table.append(&list);
        table
    }

    fn card(self: &Rc<Self>, r: &JobRow) -> gtk::Widget {
        let c = vbox(3);
        let top = hbox(8);
        top.append(&state_mark(r.state));
        top.append(&widgets::spacer());
        top.append(&label(&time_text(r), &["muted", "t12"]));
        c.append(&top);
        let name = [r.kind.as_str(), r.base.as_str()].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" · ");
        c.append(&ellipsized(&name, &["t12", "medium"]));
        c.append(&ellipsized(&set_text(r), &["muted", "t11"]));
        let result = match &r.resume {
            Some(p) => format!("{} · {}", r.result, trf("point saved at step {n}", &[("n", thousands(p.step as i64))])),
            None => r.result.clone(),
        };
        c.append(&ellipsized(&result, &["text2", "t11"]));
        let b = gtk::Button::new();
        b.add_css_class("cardbtn");
        b.set_widget_name(&format!("trabalho-{}", r.id()));
        b.set_child(Some(&c));
        let (me, id) = (Rc::downgrade(self), r.id());
        b.connect_clicked(move |_| {
            let Some(me) = me.upgrade() else { return };
            me.picked.replace(Some(id.clone()));
            me.inside.set(true);
            me.later();
        });
        let (Some(go), Some(open)) = (self.resume_button(r), self.open_button(r, Kind::Secondary)) else {
            b.add_css_class("card");
            return b.upcast();
        };
        // the two actions are beside the button that opens the job, never inside it
        let card = vbox(8);
        card.add_css_class("card");
        b.add_css_class("bare");
        card.append(&b);
        let actions = widgets::Wrap::new(6);
        actions.add(&go);
        actions.add(&open);
        card.append(&actions.root);
        card.upcast()
    }

    /// "Go on from step N": the point is read whole before the person is asked, which takes some seconds.
    fn resume_button(self: &Rc<Self>, r: &JobRow) -> Option<gtk::Button> {
        let b = super::monitor::resume_button(&self.ctx, r.work.as_deref()?, r.resume.as_ref()?.step);
        b.set_widget_name("trabalho-retomar");
        Some(b)
    }

    fn open_button(&self, r: &JobRow, kind: Kind) -> Option<gtk::Button> {
        let work = r.work.clone()?;
        let b = button(tr("Open run"), kind);
        b.set_widget_name("trabalho-abrir");
        let ctx = self.ctx.clone();
        b.connect_clicked(move |_| {
            ctx.run.replace(Some(work.clone()));
            ctx.go(Nav::Page(Section::Training, Some("run")));
        });
        Some(b)
    }

    fn detail(self: &Rc<Self>, r: &JobRow, layout: Layout) -> gtk::Box {
        let narrow = layout == Layout::Narrow;
        let (p, head, body) = panel("");
        head.add_css_class("titled");
        widgets::clear(&head);
        let title = ellipsized(&if r.work.is_some() { r.id() } else { r.dataset.clone() }, &["panel-title"]);
        title.set_hexpand(true);
        head.append(&title);
        if narrow {
            p.set_hexpand(true);
            let back = button(tr("Back"), Kind::Flat);
            back.set_widget_name("trabalhos-voltar");
            let me = Rc::downgrade(self);
            back.connect_clicked(move |_| {
                if let Some(me) = me.upgrade() {
                    me.inside.set(false);
                    me.later();
                }
            });
            head.append(&back);
        } else {
            p.set_size_request(if layout == Layout::Wide { 380 } else { 300 }, -1);
            p.set_hexpand(false);
        }
        let col = padded(&body, 8);
        let chips = hbox(6);
        chips.append(&state_mark(r.state));
        chips.append(&mark(tr("local"), Tone::Neutral, None));
        col.append(&chips);
        let now = crate::vm::now_ns();
        let mut facts = vec![(tr("Type"), r.kind.clone()), (tr("Base model"), r.base.clone()), (tr("Dataset"), set_text(r))];
        if let Some(t) = r.started_ns {
            facts.push((tr("Started"), vm::day_clock(t, now)));
        }
        if !r.active() {
            facts.push((tr("Duration"), time_text(r)));
            facts.push((tr("Result"), r.result.clone()));
        }
        facts.push((tr("Consent"), r.consent_ns.map_or_else(|| tr("not recorded").to_owned(), |t| trf("recorded {when}", &[("when", vm::day_clock(t, now))]))));
        if let Some(p) = &r.resume {
            let step = trf("step {n}", &[("n", thousands(p.step as i64))]);
            facts.push((tr("Last point"), p.saved_ns.map_or(step.clone(), |t| format!("{step} · {}", vm::day_clock(t, now)))));
            facts.push((tr("Reason"), p.why.clone()));
        }
        for (k, v) in facts.into_iter().filter(|f| !f.1.is_empty()) {
            col.append(&widgets::kv(k, &v));
        }
        if let Some(at) = &r.at {
            col.append(&meter(Rc::new(Cell::new(f64::from(at.percent) / 100.0)), 6, "k_accent"));
            col.append(&wrapping(&at.text, &["dim", "t11"]));
        }
        if r.state == State::Waiting {
            col.append(&wrapping(&r.result, &["text2", "t12"]));
            col.append(&wrapping(tr("Closing the window keeps it here, but not its consent: it asks again after its data is checked."), &["dim", "t11"]));
        }
        if r.state == State::Asking {
            col.append(&wrapping(tr("It was in the queue when the window closed. It only trains after its data is checked again and you consent again."), &["text2", "t12"]));
        }
        if let Some(p) = &r.resume {
            col.append(&wrapping(&super::monitor::resume_text(p.step), &["dim", "t11"]));
            if p.no_memory {
                col.append(&wrapping(tr("It goes on with the same batch, so the GPU memory can run out again. Close what uses the GPU first."), &["warn", "t11"]));
            }
        }
        let actions = widgets::Wrap::new(6);
        let go = self.resume_button(r);
        let open = self.open_button(r, if go.is_some() { Kind::Secondary } else { Kind::Primary });
        for b in go.iter().chain(&open) {
            actions.add(b);
        }
        if let Some(work) = r.work.clone() {
            if r.state == State::Training && r.mine {
                let pause = button(tr("Pause"), Kind::Secondary);
                pause.set_widget_name("trabalho-pausar");
                let me = Rc::downgrade(self);
                pause.connect_clicked(move |_| {
                    let Some(me) = me.upgrade() else { return };
                    let (dir, w) = (me.ctx.data_dir.clone(), work.clone());
                    let ctx = me.ctx.clone();
                    background(
                        move || monitor::load(&dir, &Paths::for_data(&dir), Some(&w)),
                        move |run| match run.filter(|r| r.running()) {
                            Some(run) => super::monitor::ask_stop(&ctx, &run, Stop::Pause, move |_| me.read()),
                            None => ctx.toast(tr("This run already ended."), Tone::Neutral),
                        },
                    );
                });
                actions.add(&pause);
            }
        }
        if let Some(id) = r.waiting.filter(|_| r.state == State::Asking) {
            let go = button(tr("Review and consent"), Kind::Primary);
            go.set_widget_name("trabalho-consentir");
            let ctx = self.ctx.clone();
            go.connect_clicked(move |_| super::review::open_left(&ctx, id));
            actions.add(&go);
        }
        if let Some(id) = r.waiting {
            let out = button(tr("Take out of the queue"), Kind::Secondary);
            out.set_widget_name("trabalho-tirar");
            let me = Rc::downgrade(self);
            let set = r.dataset.clone();
            out.connect_clicked(move |_| {
                let Some(me) = me.upgrade() else { return };
                let m = me.clone();
                confirm(
                    &me.ctx,
                    tr("Take this training out of the queue?"),
                    tr("Its consent goes with it. To train it later, review and consent again."),
                    &[(tr("Dataset"), set.clone())],
                    tr("Take it out"),
                    Kind::Primary,
                    move || {
                        if !queue::remove(id) {
                            m.ctx.toast(tr("This training already started."), Tone::Neutral);
                        }
                        m.read();
                    },
                );
            });
            actions.add(&out);
        }
        col.append(&actions.root);
        p
    }
}
