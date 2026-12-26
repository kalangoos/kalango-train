//! Visão geral: the state of collection (the daemon from its socket and the pause flag, with the banner of the
//! design when it is stopped, paused or never used), the metric cards (traces today, approval queue, work in
//! progress, active model, ingestion, disk), traces per hour and what to do now.
//!
//! The queue and the evaluation sets come from the store; the training cycle from its files (`crate::cycle::now`):
//! the run whose trainer still lives with the trainer's own progress bar, the active model of the registry and the
//! candidates waiting for the gate. With no run and no registry the cards say "none" and "factory", the truth.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use gtk::prelude::*;

use super::widgets::{self, button, card, label, metric, vbox, Banner, Kind, Metric};
use super::{Ctx, Layout, Nav, Section};
use crate::cycle::CycleNow;
use crate::daemon::{DaemonState, Status};
use train_runner::run::Progress;
use crate::data::Overview as Data;
use crate::i18n::{tr, trf};
use crate::vm::{bytes, decimal, thousands, Tone};
use crate::vm_curation::DataView;
use crate::worker::{Answer, ReadError};

/// The factory model of KalangoOS (the GGUF `train_eval::frontier::FACTORY_MODELS` pins): the active model until a
/// trained one passes the gate and is promoted.
const FACTORY_MODEL: &str = "LFM3-1.7B";

/// The widest bar of "traces per hour" (the design: 34 px wide, 29 px narrow; 3 px between bars).
const BAR_WIDE: f64 = 33.91;
const BAR_NARROW: f64 = 28.91;
const BAR_GAP: f64 = 3.0;

/// "What to do now" keeps the most urgent rows only.
const TODO_ROWS: usize = 3;

pub struct Overview {
    pub root: gtk::ScrolledWindow,
    ctx: Rc<Ctx>,
    banner: Banner,
    banner_kind: Cell<u8>,
    cards: widgets::Packed,
    today: Metric,
    queue: Metric,
    work: Metric,
    model: Metric,
    ingest: Metric,
    disk: Metric,
    hours: Rc<RefCell<Vec<f64>>>,
    hours_grow: Rc<Cell<f64>>,
    hours_bar: Rc<Cell<f64>>,
    hours_area: gtk::DrawingArea,
    hours_empty: gtk::Label,
    todo: gtk::Box,
    pairs: gtk::Box,
    shown_today: Cell<f64>,
    first: Cell<bool>,
}

impl Overview {
    pub fn new(ctx: Rc<Ctx>) -> Rc<Self> {
        let page = vbox(14);
        page.add_css_class("page");
        let head = vbox(2);
        head.add_css_class("page-header");
        head.add_css_class("flush");
        head.append(&label(tr("Overview"), &["title22"]));
        head.append(&label(
            tr("all local · nothing leaves this machine"),
            &["muted", "t12"],
        ));
        page.append(&head);

        let banner = Banner::new(Tone::Error, "alert", "", "");
        // the design's buttons end 1 px before the banner's padding
        banner.actions.set_margin_end(1);
        banner.root.set_visible(false);
        page.append(&banner.root);

        let cards = widgets::Packed::new(262, 10);
        let today = metric(tr("Traces today"));
        let queue = metric(tr("Approval queue"));
        let work = metric(tr("Work in progress"));
        let model = metric(tr("Active model"));
        let ingest = metric(tr("Ingestion"));
        let disk = metric(tr("Disk"));
        for m in [&today, &queue, &work, &model, &ingest, &disk] {
            cards.add(&m.root);
        }
        page.append(&cards.root);

        let pairs = widgets::hbox(10);
        pairs.set_homogeneous(true);
        let (hc, hb) = card(tr("Traces per hour (today)"), 8);
        hc.set_valign(gtk::Align::Start);
        let hours = Rc::new(RefCell::new(Vec::new()));
        let hours_grow = Rc::new(Cell::new(1.0));
        let hours_bar = Rc::new(Cell::new(BAR_WIDE));
        let hours_area = hours_chart(hours.clone(), hours_grow.clone(), hours_bar.clone());
        let hours_empty = label(tr("No trace today."), &["muted", "t12"]);
        hours_empty.set_halign(gtk::Align::Center);
        hours_empty.set_valign(gtk::Align::Center);
        hours_empty.set_visible(false);
        let chart = gtk::Overlay::new();
        chart.set_child(Some(&hours_area));
        chart.add_overlay(&hours_empty);
        hb.append(&chart);
        let (tc, todo) = card(tr("What to do now"), 8);
        // the design's rows start 6 px under the title (8 between the rows)
        tc.set_spacing(6);
        todo.set_margin_bottom(2);
        tc.set_valign(gtk::Align::Start);
        pairs.append(&hc);
        pairs.append(&tc);
        page.append(&pairs);

        let root = gtk::ScrolledWindow::new();
        root.set_hscrollbar_policy(gtk::PolicyType::Never);
        root.set_child(Some(&page));
        Rc::new(Overview {
            root,
            ctx,
            banner,
            banner_kind: Cell::new(0),
            cards,
            today,
            queue,
            work,
            model,
            ingest,
            disk,
            hours,
            hours_grow,
            hours_bar,
            hours_area,
            hours_empty,
            todo,
            pairs,
            shown_today: Cell::new(0.0),
            first: Cell::new(true),
        })
    }

    pub fn apply_layout(&self, l: Layout) {
        let narrow = l == Layout::Narrow;
        // the design's cards: 262 px wide, 205 px in the narrow window (as many per line as fit)
        let w = if narrow { 205 } else { 262 };
        self.cards.set_mode(Some(w), w);
        self.banner.set_narrow(narrow);
        self.pairs.set_orientation(if narrow {
            gtk::Orientation::Vertical
        } else {
            gtk::Orientation::Horizontal
        });
        self.pairs.set_homogeneous(!narrow);
        self.hours_bar
            .set(if narrow { BAR_NARROW } else { BAR_WIDE });
        self.hours_area.queue_draw();
    }

    fn set_banner(self: &Rc<Self>, kind: u8, status: &Status) {
        if kind == 0 {
            self.banner.root.set_visible(false);
            self.banner_kind.set(0);
            return;
        }
        if self.banner_kind.get() == kind {
            return;
        }
        self.banner_kind.set(kind);
        self.banner.clear_actions();
        match kind {
            1 => {
                let text = match status.stopped_since {
                    Some(t) => trf(
                        "The trace socket has not answered since {time}. The agent keeps working; new traces are not being kept.",
                        &[("time", crate::vm::session_clock(t, crate::vm::now_ns()))],
                    ),
                    None => tr("The trace socket does not answer. The agent keeps working; new traces are not being kept.").to_owned(),
                };
                self.banner
                    .set(Tone::Error, "alert", tr("Ingestion stopped"), &text);
                let start = button(tr("Restart ingestion"), Kind::Primary);
                start.add_css_class("restart");
                let me = Rc::downgrade(self);
                start.connect_clicked(move |b| {
                    if let Some(me) = me.upgrade() {
                        b.set_sensitive(false);
                        let dir = me.ctx.data_dir.clone();
                        let me2 = me.clone();
                        let b2 = b.clone();
                        crate::actions::spawn(
                            move || {
                                crate::daemon::start(&dir)
                                    .map(|_| tr("Ingestion is running.").to_owned())
                            },
                            move |o| {
                                b2.set_sensitive(true);
                                match o {
                                    Ok(m) => me2.ctx.toast(&m, Tone::Ok),
                                    Err(e) => me2.ctx.toast(&e, Tone::Error),
                                }
                                me2.ctx.send(crate::worker::Req::Overview);
                            },
                        );
                    }
                });
                self.banner.actions.append(&start);
                self.banner.actions.append(&log_button(&self.ctx));
            }
            2 => {
                self.banner.set(
                    Tone::Warn,
                    "pause",
                    tr("Collection paused"),
                    tr("The receiver drops and counts what arrives; nothing is written until you resume."),
                );
                let resume = button(tr("Resume"), Kind::Primary);
                let ctx = self.ctx.clone();
                resume.connect_clicked(move |_| {
                    let dir = ctx.data_dir.clone();
                    let ctx2 = ctx.clone();
                    crate::actions::spawn(
                        move || crate::actions::set_paused(&dir, false),
                        move |o| {
                            match o {
                                Ok(m) => ctx2.toast(&m, Tone::Ok),
                                Err(e) => ctx2.toast(&e, Tone::Error),
                            }
                            ctx2.send(crate::worker::Req::Overview);
                        },
                    );
                });
                self.banner.actions.append(&resume);
            }
            3 => {
                self.banner.set(
                    Tone::Accent,
                    "lock",
                    tr("Nothing was collected yet"),
                    tr("Kalango Train only keeps traces after collection is on. You decide what goes in, review each item and can go back to the factory model at any time."),
                );
                let what = button(tr("What is collected"), Kind::Flat);
                let ctx = self.ctx.clone();
                what.connect_clicked(move |_| ctx.go(Nav::FirstUse));
                if status.state != DaemonState::Running {
                    let on = button(tr("Turn collection on…"), Kind::Primary);
                    let me = Rc::downgrade(self);
                    on.connect_clicked(move |_| {
                        if let Some(me) = me.upgrade() {
                            let dir = me.ctx.data_dir.clone();
                            let me2 = me.clone();
                            crate::actions::spawn(
                                move || {
                                    crate::daemon::start(&dir)
                                        .map(|_| tr("Ingestion is running.").to_owned())
                                },
                                move |o| {
                                    match o {
                                        Ok(m) => me2.ctx.toast(&m, Tone::Ok),
                                        Err(e) => me2.ctx.toast(&e, Tone::Error),
                                    }
                                    me2.ctx.send(crate::worker::Req::Overview);
                                },
                            );
                        }
                    });
                    self.banner.actions.append(&on);
                }
                self.banner.actions.append(&what);
            }
            5 => {
                self.banner.set(
                    Tone::Warn,
                    "chip",
                    tr("GPU busy"),
                    tr("Something else is using the card. The training in the queue waits and starts by itself when there is room."),
                );
                let see = button(tr("See the queue"), Kind::Secondary);
                let ctx = self.ctx.clone();
                see.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("jobs"))));
                self.banner.actions.append(&see);
            }
            _ => {
                self.banner.set(
                    Tone::Warn,
                    "alert",
                    tr("The receiver cannot start here"),
                    tr("There is no XDG_RUNTIME_DIR (nor KALANGO_TRAIND_SOCKET) for the trace socket."),
                );
            }
        }
        if self.banner.root.is_visible() {
            return;
        }
        self.banner.root.set_visible(true);
        // "Banner entra": desce de cima com mola/suave; reduced motion: fade
        let b = self.banner.root.clone();
        if crate::motion::reduced() {
            self.ctx.anims.fade_in(&b);
        } else {
            self.ctx
                .anims
                .spring(-12.0, 0.0, crate::motion::SMOOTH, move |y| {
                    b.set_margin_top(y.max(0.0) as i32);
                    b.set_opacity((1.0 + y / 12.0).clamp(0.0, 1.0));
                });
        }
    }

    /// "Trabalho em andamento" and "Modelo ativo": the run in progress ("DPO 66 %", "época 2 de 3 · ~38 min") and the
    /// agent's model ("v2", "LFM3-1.7B · passou no portão"), or none and the factory model.
    fn set_cycle(&self, c: &CycleNow) {
        match &c.training {
            None => {
                self.work.value.set_text(tr("none"));
                self.work.note.set_text(tr("no training"));
            }
            Some(t) => {
                let kind = t.kind.replace('_', " ").to_uppercase();
                match &t.progress {
                    None => {
                        self.work.value.set_text(&kind);
                        self.work.note.set_text(tr("starting"));
                    }
                    Some(p) => {
                        self.work.value.set_text(&trf(
                            "{kind} {pct}%",
                            &[("kind", kind), ("pct", p.percent().to_string())],
                        ));
                        self.work.note.set_text(&work_note(t.epochs, p));
                    }
                }
            }
        }
        widgets::tone_value(&self.work.value, None);
        match &c.active {
            None => {
                self.model.value.set_text(tr("factory"));
                self.model.note.set_text(&trf(
                    "{model} original",
                    &[("model", FACTORY_MODEL.to_owned())],
                ));
            }
            Some(m) => {
                self.model.value.set_text(m.short());
                self.model.note.set_text(&format!(
                    "{} · {}",
                    m.base,
                    crate::cycle::safety_text(m.safety.as_ref())
                ));
            }
        }
        widgets::tone_value(&self.model.value, Some(Tone::Ok));
    }

    pub fn update(self: &Rc<Self>, data: Answer<Data>, status: Status, cycle: CycleNow) {
        self.set_cycle(&cycle);
        let first_use = matches!(data, Err(ReadError::NoStore))
            || matches!(&data, Ok(d) if d.totals.traces == 0 && d.counters.received == 0);
        let kind = match (&status.state, status.paused) {
            (DaemonState::NoSocketPath, _) => 4,
            _ if first_use => 3,
            (DaemonState::Stopped, _) => 1,
            (DaemonState::Running, true) => 2,
            _ if crate::queue::waits_for_gpu().is_some() => 5,
            _ => 0,
        };
        self.set_banner(kind, &status);

        let (ingest_value, ingest_tone) = match (&status.state, status.paused) {
            (DaemonState::Running, false) => (tr("ok"), None),
            (DaemonState::Running, true) => (tr("paused"), Some(Tone::Warn)),
            (DaemonState::Stopped, _) if first_use => (tr("off"), None),
            (DaemonState::Stopped, _) => (tr("stopped"), Some(Tone::Error)),
            (DaemonState::NoSocketPath, _) => (tr("unavailable"), Some(Tone::Error)),
        };
        self.ingest.value.set_text(ingest_value);
        widgets::tone_value(&self.ingest.value, ingest_tone);
        let collecting = status.state == DaemonState::Running && !status.paused;
        let off_hint = (first_use && status.state == DaemonState::Stopped)
            .then(|| tr("turn it on in First use"));

        let d = match data {
            Ok(d) => d,
            Err(ReadError::NoStore) => {
                self.today.value.set_text("0");
                self.today.note.set_text(if collecting {
                    tr("nothing arrived yet")
                } else {
                    tr("collection off")
                });
                self.set_queue(0);
                self.ingest
                    .note
                    .set_text(off_hint.unwrap_or_else(|| tr("no database yet")));
                self.set_disk(0, train_store::RetentionPolicy::default().max_bytes);
                self.set_hours(Vec::new());
                self.fill_todo(None, true, &cycle);
                return;
            }
            Err(ReadError::Failed(e)) => {
                self.ingest.note.set_text(&e);
                return;
            }
        };
        let to = d.today as f64;
        let from = if self.first.replace(false) {
            0.0
        } else {
            self.shown_today.get()
        };
        self.shown_today.set(to);
        self.ctx
            .anims
            .count(&self.today.value, from, to, |v| thousands(v.round() as i64));
        let diff = d.today - d.yesterday;
        if first_use {
            self.today.note.set_text(if collecting {
                tr("nothing arrived yet")
            } else {
                tr("collection off")
            });
        } else if d.tainted_today > 0 {
            self.today.note.set_text(&trf(
                "{diff} since yesterday · {n} with outside content",
                &[("diff", signed(diff)), ("n", thousands(d.tainted_today))],
            ));
        } else {
            self.today
                .note
                .set_text(&trf("{diff} since yesterday", &[("diff", signed(diff))]));
        }
        self.set_queue(d.pending);
        self.ingest.note.set_text(&if let Some(h) = off_hint {
            h.to_owned()
        } else if status.paused {
            trf(
                "{n} dropped while paused",
                &[("n", thousands(d.counters.paused_dropped))],
            )
        } else if d.dropped_today > 0 {
            trf("{n} dropped today (queue full)", &[("n", thousands(d.dropped_today))])
        } else {
            trf(
                "{n} observations kept",
                &[("n", thousands(d.counters.stored))],
            )
        });
        self.set_disk(d.file_bytes, d.retention.max_bytes);
        self.set_hours(active_hours(&d.per_hour));
        self.fill_todo(Some(&d), first_use, &cycle);
    }

    fn set_queue(&self, n: i64) {
        self.queue.value.set_text(&thousands(n));
        widgets::tone_value(&self.queue.value, (n > 0).then_some(Tone::Warn));
        self.queue.note.set_text(if n > 0 {
            tr("pending review")
        } else {
            tr("nothing to review")
        });
    }

    fn set_disk(&self, used: u64, cap: Option<u64>) {
        self.disk.value.set_text(&in_unit_of(used, cap));
        self.disk.note.set_text(&match cap {
            Some(cap) => trf("of a {cap} quota", &[("cap", bytes(cap))]),
            None => tr("no quota").to_owned(),
        });
    }

    fn set_hours(&self, new_hours: Vec<f64>) {
        self.hours_empty.set_visible(new_hours.is_empty());
        let changed = *self.hours.borrow() != new_hours;
        *self.hours.borrow_mut() = new_hours;
        if changed {
            let g = self.hours_grow.clone();
            let area = self.hours_area.clone();
            self.ctx
                .anims
                .spring(0.0, 1.0, crate::motion::SLOW, move |v| {
                    g.set(v);
                    area.queue_draw();
                });
        }
    }

    /// The most urgent things the person can do, most urgent first (the banner already offers to start or resume the
    /// receiver, so that is not repeated here).
    fn fill_todo(&self, d: Option<&Data>, first_use: bool, cycle: &crate::cycle::CycleNow) {
        widgets::clear(&self.todo);
        let mut items: Vec<(&'static str, String, Nav)> = Vec::new();
        if first_use {
            items.push((
                "lock",
                tr("See what is collected and what never is").into(),
                Nav::FirstUse,
            ));
        }
        if let Some(d) = d {
            if d.pending > 0 {
                items.push((
                    "check",
                    trf(
                        "Review {n} items in the approval queue",
                        &[("n", thousands(d.pending))],
                    ),
                    Nav::Data(Some(DataView::Queue)),
                ));
            }
        }
        // a trained candidate waits for the gate (the newest one: the others are on the Models page)
        if let Some(name) = cycle.candidates.first() {
            let args = [("name", name.clone())];
            items.push((
                "gauge",
                if cycle.candidate_approved { trf("{name} is ready to promote", &args) } else { trf("{name} waits for its evaluation", &args) },
                Nav::Page(Section::Models, Some("models")),
            ));
        }
        if let Some(d) = d {
            // sealing an evaluation comes before the losses of the receiver, as the design orders them (the Ingestão
            // card already counts the dropped spans)
            for name in &d.unsealed_evals {
                items.push((
                    "shield",
                    trf(
                        "Seal the frozen evaluation of {name}",
                        &[("name", name.clone())],
                    ),
                    Nav::Data(Some(DataView::Datasets)),
                ));
            }
            if d.tainted_today > 0 {
                items.push((
                    "alert",
                    trf(
                        "See {n} traces with outside content today",
                        &[("n", thousands(d.tainted_today))],
                    ),
                    Nav::Tainted,
                ));
            }
            if d.counters.dropped > 0 {
                items.push((
                    "info",
                    trf(
                        "{n} spans dropped because the queue was full",
                        &[("n", thousands(d.counters.dropped))],
                    ),
                    Nav::Section(Section::Settings),
                ));
            }
            if d.incomplete > 0 {
                items.push((
                    "restore",
                    trf(
                        "{n} traces without their root (in progress or lost)",
                        &[("n", thousands(d.incomplete))],
                    ),
                    Nav::Section(Section::Traces),
                ));
            }
            if d.totals.traces > 0 {
                items.push((
                    "tree",
                    tr("Explore today's traces").into(),
                    Nav::Section(Section::Traces),
                ));
            }
        }
        items.push((
            "shield",
            tr("Review what is kept and for how long").into(),
            Nav::Section(Section::Settings),
        ));
        for (ic, text, nav) in items.into_iter().take(TODO_ROWS) {
            let b = gtk::Button::new();
            b.add_css_class("flat");
            b.add_css_class("todo");
            b.add_css_class("overview-todo");
            let row = widgets::hbox(7);
            // (the design draws the check as large as the other icons of the list)
            let scale = if ic == "check" { widgets::BANNER_ICON } else { 1.0 };
            row.append(&widgets::icon_scaled(ic, 12, 12, scale, &["accent-icon", ic]));
            row.append(&widgets::ellipsized(&text, &["t12"]));
            row.append(&widgets::icon("right", 8, &["muted-fg"]));
            b.set_child(Some(&row));
            let ctx = self.ctx.clone();
            b.connect_clicked(move |_| ctx.go(nav.clone()));
            self.todo.append(&b);
        }
    }
}

/// "época 2 de 3 · ~38 min": the epoch under way (the one after the last whole epoch logged, at most the total) and
/// what the trainer's bar estimates is left; without the epoch, only the time.
pub fn work_note(epochs: f64, p: &Progress) -> String {
    let total = epochs.ceil().max(1.0) as u64;
    let left = p.remaining_s.map(|s| {
        trf("~{m} min", &[("m", (s.div_ceil(60)).max(1).to_string())])
    });
    match (p.epoch, left) {
        (Some(e), Some(l)) => trf(
            "epoch {e} of {n} · {left}",
            &[("e", ((e.floor() as u64) + 1).min(total).to_string()), ("n", total.to_string()), ("left", l)],
        ),
        (Some(e), None) => trf(
            "epoch {e} of {n}",
            &[("e", ((e.floor() as u64) + 1).min(total).to_string()), ("n", total.to_string())],
        ),
        (None, Some(l)) => l,
        (None, None) => tr("starting").to_owned(),
    }
}

fn signed(n: i64) -> String {
    if n >= 0 {
        format!("+{}", thousands(n))
    } else {
        format!("−{}", thousands(-n))
    }
}

/// The hours of today from the first one with traces to the last one with traces (the design draws only those);
/// empty when there was none.
pub fn active_hours(per_hour: &[i64; 24]) -> Vec<f64> {
    match (
        per_hour.iter().position(|n| *n > 0),
        per_hour.iter().rposition(|n| *n > 0),
    ) {
        (Some(a), Some(b)) => per_hour[a..=b].iter().map(|n| *n as f64).collect(),
        _ => Vec::new(),
    }
}

/// The disk in use in the unit of the quota, so "41 GB" reads against "80 GB"; whole units from 10 up and below a
/// twentieth, one decimal in between. Plain bytes when there is no quota.
pub fn in_unit_of(used: u64, cap: Option<u64>) -> String {
    const K: f64 = 1024.0;
    let Some(cap) = cap else {
        return bytes(used);
    };
    let c = cap as f64;
    let (unit, name) = if c >= K * K * K {
        (K * K * K, "GB")
    } else if c >= K * K {
        (K * K, "MB")
    } else {
        (K, "KB")
    };
    let v = used as f64 / unit;
    let n = if !(0.05..10.0).contains(&v) {
        (v.round() as u64).to_string()
    } else {
        decimal(v, 1)
    };
    format!("{n}\u{a0}{name}")
}

/// "Traces per hour": one bar per hour, at most `max_bar` px wide, from the left; the tallest fills the height.
fn hours_chart(
    values: Rc<RefCell<Vec<f64>>>,
    grow: Rc<Cell<f64>>,
    max_bar: Rc<Cell<f64>>,
) -> gtk::DrawingArea {
    let d = gtk::DrawingArea::new();
    d.set_content_height(70);
    d.set_hexpand(true);
    d.set_draw_func(move |w, cr, width, h| {
        let v = values.borrow();
        if v.is_empty() {
            return;
        }
        let n = v.len() as f64;
        let max = v.iter().copied().fold(0.0, f64::max).max(1.0);
        let bar = ((f64::from(width) - BAR_GAP * (n - 1.0)) / n).clamp(2.0, max_bar.get());
        let accent = widgets::token(w, "k_accent");
        cr.set_source_rgba(
            f64::from(accent.red()),
            f64::from(accent.green()),
            f64::from(accent.blue()),
            f64::from(accent.alpha()),
        );
        let g = grow.get().clamp(0.0, 1.2);
        for (i, x) in v.iter().enumerate() {
            let bh = (x / max * f64::from(h) * g).max(if *x > 0.0 { 2.0 } else { 0.0 });
            if bh <= 0.0 {
                continue;
            }
            bar_path(
                cr,
                i as f64 * (bar + BAR_GAP),
                f64::from(h) - bh,
                bar,
                bh,
                2.0,
            );
            let _ = cr.fill();
        }
    });
    d
}

fn bar_path(cr: &gtk::cairo::Context, x: f64, y: f64, w: f64, h: f64, r: f64) {
    use std::f64::consts::{FRAC_PI_2, PI};
    let r = r.min(w / 2.0).min(h / 2.0).max(0.0);
    cr.new_sub_path();
    cr.arc(x + w - r, y + r, r, -FRAC_PI_2, 0.0);
    cr.arc(x + w - r, y + h - r, r, 0.0, FRAC_PI_2);
    cr.arc(x + r, y + h - r, r, FRAC_PI_2, PI);
    cr.arc(x + r, y + r, r, PI, 1.5 * PI);
    cr.close_path();
}

/// "Ver o registro": the last lines of the receiver's log, when this window started it.
pub fn log_button(ctx: &Rc<Ctx>) -> gtk::Button {
    let b = button(tr("See the log"), Kind::Flat);
    let ctx = ctx.clone();
    b.connect_clicked(move |_| {
        let text = crate::daemon::log_tail(&ctx.data_dir, 200);
        let d = super::dialog::Dialog::open(&ctx, tr("Receiver log"), "", tr("Close"), Kind::Secondary);
        d.cancel.set_visible(false);
        let view = gtk::TextView::new();
        view.set_editable(false);
        view.set_monospace(true);
        view.add_css_class("mono");
        view.buffer().set_text(if text.is_empty() {
            tr("No log: the log exists only when this window started the receiver.")
        } else {
            &text
        });
        let sw = gtk::ScrolledWindow::new();
        sw.add_css_class("editor");
        sw.set_min_content_height(320);
        sw.set_child(Some(&view));
        d.append(&sw);
        d.on_yes(|d| d.close());
        d.yes.grab_focus();
    });
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chart_keeps_the_hours_from_the_first_to_the_last_with_traces() {
        let mut h = [0i64; 24];
        assert!(active_hours(&h).is_empty());
        h[3] = 6;
        h[14] = 72;
        let v = active_hours(&h);
        assert_eq!(v.len(), 12);
        assert_eq!((v[0], v[6], v[11]), (6.0, 0.0, 72.0));
    }

    /// "época 2 de 3 · ~38 min": the epoch under way (after one and a half, the second), never past the total, and
    /// the minutes the trainer's bar says are left, rounded up.
    #[test]
    fn the_work_card_says_the_epoch_under_way_and_the_minutes_left() {
        let p = |epoch: Option<f64>, left: Option<u64>| Progress { done: 1, total: 3, elapsed_s: 10, remaining_s: left, epoch };
        assert_eq!(work_note(3.0, &p(Some(1.5), Some(37 * 60 + 5))), "epoch 2 of 3 · ~38 min");
        assert_eq!(work_note(1.0, &p(Some(1.0), Some(0))), "epoch 1 of 1 · ~1 min");
        assert_eq!(work_note(2.0, &p(Some(0.25), None)), "epoch 1 of 2");
        assert_eq!(work_note(1.0, &p(None, Some(61))), "~2 min");
        assert_eq!(work_note(1.0, &p(None, None)), "starting");
    }

    #[test]
    fn the_disk_reads_in_the_unit_of_its_quota() {
        let gb = 1024u64 * 1024 * 1024;
        assert_eq!(in_unit_of(41 * gb, Some(80 * gb)), "41\u{a0}GB");
        assert_eq!(in_unit_of(300 * 1024, Some(80 * gb)), "0\u{a0}GB");
        assert_eq!(
            in_unit_of(gb + gb / 2, Some(80 * gb)),
            format!("{}\u{a0}GB", decimal(1.5, 1))
        );
        assert_eq!(in_unit_of(2048, None), bytes(2048));
    }
}
