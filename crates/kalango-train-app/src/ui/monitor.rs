//! Treino › Execução: the run in progress, or the last one (`crate::monitor`): its progress, the curves the trainer
//! logged, the log, the GPU, and what the person can do with it — give the GPU back, go on from the last checkpoint,
//! cancel. A number that nobody measured is not shown.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use gtk::glib;
use gtk::prelude::*;

use super::cycle::{card_title, code_block, empty_page, mark, padded, plain_card, titled_panel, CyclePage};
use super::dialog::{confirm, Dialog};
use super::settings::background;
use super::traces::panel;
use super::widgets::{self, button, hbox, icon, label, meter, vbox, wrapping, Kind};
use super::{Ctx, Layout, Nav, Section};
use crate::cycle::{self, Paths};
use crate::i18n::{tr, trf};
use crate::monitor::{self, Curve, Gpu, Made, Phase, RunView, Stop};
use crate::vm::{self, thousands, Tone};

/// One look at the run and at the machine.
#[derive(Clone)]
struct Look {
    run: Option<RunView>,
    gpu: Result<Gpu, String>,
    /// The memory of the trainer's processes, while it runs.
    memory: Option<u64>,
    ceiling: Option<String>,
    /// Its data is still there, so the window can train on it again.
    again: bool,
}

/// What is drawn: a change of any of it draws the page again; the numbers change in place.
type Drawn = (Option<std::path::PathBuf>, Option<(Phase, Made, bool)>, usize, Option<u64>, bool, bool);

/// A curve on the page: its last value, its points, its drawing.
type Chart = (Curve, gtk::Label, Rc<RefCell<Vec<f64>>>, gtk::DrawingArea);

struct Parts {
    step: gtk::Label,
    percent: gtk::Label,
    at: Rc<Cell<f64>>,
    bar: gtk::DrawingArea,
    rest: gtk::Label,
    curves: Vec<Chart>,
    log: gtk::Label,
    gpu: GpuParts,
}

struct GpuParts {
    name: gtk::Label,
    util: gtk::Label,
    util_at: Rc<Cell<f64>>,
    vram: gtk::Label,
    vram_at: Rc<Cell<f64>>,
    bars: [gtk::DrawingArea; 2],
    temperature: gtk::Label,
    memory: gtk::Label,
}

struct Monitor {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    look: RefCell<Option<Look>>,
    drawn: RefCell<Option<Drawn>>,
    parts: RefCell<Option<Parts>>,
    reading: Cell<bool>,
    /// Asked to stop, and not stopped yet.
    stopping: RefCell<Option<std::path::PathBuf>>,
    find: RefCell<String>,
    /// The run opened from Trabalhos; none: the one in progress, or the last.
    picked: RefCell<Option<std::path::PathBuf>>,
}

pub fn run_page(ctx: &Rc<Ctx>) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let me = Rc::new(Monitor {
        ctx: ctx.clone(),
        root: root.clone(),
        look: RefCell::default(),
        drawn: RefCell::default(),
        parts: RefCell::default(),
        reading: Cell::new(false),
        stopping: RefCell::default(),
        find: RefCell::default(),
        picked: RefCell::default(),
    });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.read();
        }
    });
    let w = Rc::downgrade(&me);
    glib::timeout_add_local(Duration::from_secs(2), move || {
        let Some(me) = w.upgrade() else { return glib::ControlFlow::Break };
        if me.root.is_mapped() {
            me.read();
        }
        glib::ControlFlow::Continue
    });
    let w = Rc::downgrade(&me);
    let home = move || {
        let Some(me) = w.upgrade() else { return };
        me.picked.replace(me.ctx.run.take());
        me.read();
    };
    CyclePage { root, relayout: Rc::new(move || me.render()), home: Rc::new(home) }
}

fn clock(secs: u64) -> String {
    match secs {
        0..60 => trf("{n} s", &[("n", secs.to_string())]),
        60..3600 => trf("{n} min", &[("n", secs.div_ceil(60).to_string())]),
        _ => trf("{h} h {m} min", &[("h", (secs / 3600).to_string()), ("m", (secs % 3600 / 60).to_string())]),
    }
}

fn gb(mib: u64) -> String {
    cycle::decimal(mib as f64 / 1024.0, 1)
}

fn curve_name(c: Curve) -> &'static str {
    match c {
        Curve::Loss => tr("Loss"),
        Curve::Rate => tr("Learning rate"),
        Curve::Accuracy => tr("Preference accuracy (val)"),
        Curve::ValidationLoss => tr("Loss (validation)"),
        Curve::GradNorm => tr("Gradient norm"),
    }
}

fn curve_token(c: Curve) -> &'static str {
    match c {
        Curve::Loss => "k_accent",
        Curve::Rate => "k_blue",
        Curve::Accuracy | Curve::ValidationLoss => "k_teal",
        Curve::GradNorm => "k_gold",
    }
}

/// The class that writes a curve's last value in its colour.
fn curve_class(c: Curve) -> &'static str {
    match c {
        Curve::Loss => "accent-fg",
        Curve::Rate => "info-fg",
        Curve::Accuracy | Curve::ValidationLoss => "ok-fg",
        Curve::GradNorm => "warn-fg",
    }
}

fn curve_value(c: Curve, v: &[f64]) -> String {
    let Some(x) = v.last() else { return "—".into() };
    if !x.is_finite() {
        return cycle::measured(*x, |_| String::new());
    }
    match c {
        // 8,0e-05, as the trainer writes it
        Curve::Rate => {
            let e = x.abs().log10().floor();
            if *x == 0.0 || !e.is_finite() { "0".into() } else { format!("{}e{}{:02}", cycle::decimal(x / 10f64.powf(e), 1), if e < 0.0 { "-" } else { "+" }, e.abs()) }
        }
        _ => cycle::decimal(*x, if x.abs() < 10.0 { 2 } else { 1 }),
    }
}

/// "Epoch 2 of 3 · step 1 240 of 1 880".
fn step_text(r: &RunView) -> String {
    let Some(p) = &r.progress else { return tr("No step yet").into() };
    let steps = trf("step {done} of {total}", &[("done", thousands(p.done as i64)), ("total", thousands(p.total as i64))]);
    let all = r.state.epochs.ceil().max(1.0);
    match p.epoch {
        Some(e) => format!("{} · {steps}", trf("Epoch {n} of {total}", &[("n", format!("{:.0}", e.ceil().clamp(1.0, all))), ("total", format!("{all:.0}"))])),
        None => steps,
    }
}

/// What going on from the checkpoint of step `n` is.
pub(super) fn resume_text(n: u64) -> String {
    trf(
        "This starts another run with the same dataset, model and settings. The steps after {n} are done again. This run stays in the history.",
        &[("n", thousands(n as i64))],
    )
}

/// The button that asks for the consent to go on from step `n` of `work`.
pub(super) fn resume_button(ctx: &Rc<Ctx>, work: &std::path::Path, n: u64) -> gtk::Button {
    let b = button(&trf("Go on from step {n}", &[("n", thousands(n as i64))]), Kind::Primary);
    let (ctx, run) = (ctx.clone(), monitor::dir_name(work));
    b.connect_clicked(move |b| super::review::open_resume(&ctx, run.clone(), b));
    b
}

/// "~38 min left · 1,9 steps/s · a checkpoint every 5 min".
fn rest_text(r: &RunView) -> String {
    let mut out = Vec::new();
    if let Some(p) = &r.progress {
        if let Some(s) = p.remaining_s.filter(|_| r.running()) {
            out.push(trf("~{time} left", &[("time", clock(s))]));
        }
        if p.elapsed_s > 0 && p.done > 0 {
            let v = p.done as f64 / p.elapsed_s as f64;
            out.push(if v >= 1.0 {
                trf("{n} steps/s", &[("n", cycle::decimal(v, 1))])
            } else {
                trf("{n} s per step", &[("n", cycle::decimal(1.0 / v, 1))])
            });
        }
    }
    let minutes = (train_runner::checkpoint::EVERY.as_secs() / 60).to_string();
    out.push(trf("a checkpoint every {n} min", &[("n", minutes)]));
    out.join(" · ")
}

impl Monitor {
    fn read(self: &Rc<Self>) {
        if self.reading.replace(true) {
            return;
        }
        let dir = self.ctx.data_dir.clone();
        let asked = self.picked.borrow().clone();
        let work = asked.clone();
        let me = Rc::downgrade(self);
        background(
            move || {
                let p = Paths::for_data(&dir);
                let run = monitor::load(&dir, &p, work.as_deref());
                let again = run.as_ref().is_some_and(|r| cycle::exports(&dir).iter().any(|x| x.train == r.state.train_path));
                let memory = run.as_ref().filter(|r| r.running()).map(|r| monitor::memory_of(r.state.pid));
                let ceiling = train_runner::env::Tool::locate().ok().map(|t| t.memory_max);
                Look { run, gpu: monitor::gpu(), memory, ceiling, again }
            },
            move |l| {
                let Some(me) = me.upgrade() else { return };
                me.reading.set(false);
                // another run was opened while this one was being read
                if *me.picked.borrow() != asked {
                    return me.read();
                }
                if let Some(r) = &l.run {
                    if !r.running() {
                        me.stopping.replace(None);
                    }
                }
                *me.look.borrow_mut() = Some(l);
                if *me.drawn.borrow() == me.now() {
                    me.refresh();
                } else {
                    me.render();
                }
            },
        );
    }

    fn now(&self) -> Option<Drawn> {
        let l = self.look.borrow();
        let l = l.as_ref()?;
        let r = l.run.as_ref();
        Some((
            r.map(|r| r.work.clone()),
            r.map(|r| (r.phase, r.result, r.diverged().is_some())),
            r.map_or(0, |r| r.curves.len() + (r.withdrawn << 8)),
            r.and_then(|r| r.checkpoint.as_ref().map(|c| c.1)),
            r.is_some_and(|r| r.mine),
            self.stopping.borrow().is_some(),
        ))
    }

    fn render(self: &Rc<Self>) {
        empty_page(&self.ctx, &self.root);
        self.parts.replace(None);
        *self.drawn.borrow_mut() = self.now();
        let Some(look) = self.look.borrow().clone() else { return };
        let layout = self.ctx.layout.get();
        let narrow = layout == Layout::Narrow;
        let Some(r) = &look.run else {
            let (p, _, body) = titled_panel(tr("Run"), tr("Curves, progress and live log"));
            p.set_hexpand(true);
            let go = button(tr("Compose job"), Kind::Primary);
            let ctx = self.ctx.clone();
            go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("compose"))));
            body.append(&widgets::empty_state("cpu", tr("No training yet"), tr("Train an exported dataset and follow it here."), Some(&go)));
            self.root.append(&p);
            return;
        };
        let page = hbox(10);
        page.set_vexpand(true);
        let kind = r.state.kind.to_uppercase();
        let title = [Some(r.title()), Some(if r.lora.is_some() { format!("{kind} LoRA") } else { kind }), (!r.base.is_empty()).then(|| r.base.clone())];
        let (main, head, body) = titled_panel(&title.into_iter().flatten().collect::<Vec<_>>().join(" · "), "");
        if let Some(t) = head.first_child().and_downcast::<gtk::Label>() {
            // beside the buttons of a narrow window the title takes two lines
            t.set_ellipsize(gtk::pango::EllipsizeMode::End);
            t.set_xalign(0.0);
            if narrow {
                t.set_wrap(true);
                t.set_lines(2);
            }
        }
        main.set_hexpand(true);
        let (word, tone) = match r.phase {
            Phase::Loading | Phase::Training => (tr("Training now"), Tone::Accent),
            Phase::Paused => (tr("Paused"), Tone::Warn),
            Phase::Cancelled => (tr("Cancelled"), Tone::Neutral),
            Phase::Failed => (tr("Failed"), Tone::Error),
            Phase::Done if r.diverged().is_some() => (tr("Went wrong"), Tone::Error),
            Phase::Done => (tr("Finished"), Tone::Ok),
            Phase::Lost => (tr("Interrupted"), Tone::Error),
        };
        head.append(&mark(word, tone, None));
        let buttons = self.buttons(r, look.again);
        // "Pause" and "Cancel" fit a narrow header; the longer ones get a line of their own
        let in_head = !narrow || r.running();
        if in_head {
            for b in &buttons {
                head.append(b);
            }
        }
        // the log takes what is left of a window tall enough; a short one scrolls as a whole
        let col = padded(&body, 12);
        if !in_head && !buttons.is_empty() {
            let w = widgets::Wrap::new(8);
            for b in &buttons {
                w.add(b);
            }
            col.append(&w.root);
        }
        if let Some(b) = self.banner(r, look.again) {
            b.set_narrow(narrow);
            col.append(&b.root);
        }

        // progress
        let c = plain_card(6);
        let line = hbox(6);
        let step = label("", &["semibold", "t12"]);
        step.set_hexpand(true);
        let percent = label("", &["semibold", "t12"]);
        line.append(&step);
        line.append(&percent);
        c.append(&line);
        let at = Rc::new(Cell::new(0.0));
        let bar = meter(at.clone(), 8, "k_accent");
        c.append(&bar);
        let rest = wrapping("", &["dim", "t11"]);
        c.append(&rest);
        // a run that ended without a step has nothing to show here
        c.set_visible(r.progress.is_some() || r.running());
        col.append(&c);

        // curves
        let flow = widgets::Packed::new(264, 10);
        let mut curves = Vec::new();
        if r.curves.is_empty() && r.running() {
            for name in [Curve::Loss, Curve::Rate, Curve::ValidationLoss, Curve::GradNorm] {
                let c = plain_card(6);
                c.append(&label(curve_name(name), &["muted", "t11"]));
                let s = hbox(0);
                s.add_css_class("skeleton");
                s.set_size_request(-1, 84);
                c.append(&s);
                flow.add(&c);
            }
        }
        for (k, v) in &r.curves {
            let c = plain_card(6);
            let top = hbox(6);
            let t = widgets::ellipsized(curve_name(*k), &["muted", "t11"]);
            t.set_hexpand(true);
            let value = label("", &["semibold", "t12", curve_class(*k)]);
            top.append(&t);
            top.append(&value);
            c.append(&top);
            let values = Rc::new(RefCell::new(v.to_vec()));
            let chart = widgets::curve(values.clone(), 84, curve_token(*k));
            c.append(&chart);
            flow.add(&c);
            curves.push((*k, value, values, chart));
        }
        flow.root.set_visible(!r.curves.is_empty() || r.running());
        col.append(&flow.root);

        // log
        let c = plain_card(5);
        let top = hbox(8);
        let t = card_title(tr("Log"));
        t.set_hexpand(true);
        top.append(&t);
        let find = hbox(6);
        find.add_css_class("filterbox");
        find.add_css_class("trace-search");
        find.set_hexpand(false);
        find.append(&icon("search", 10, &["muted-fg"]));
        let entry = gtk::Entry::new();
        entry.set_widget_name("execucao-buscar-log");
        entry.set_placeholder_text(Some(tr("Search the log")));
        entry.set_text(&self.find.borrow());
        entry.set_hexpand(true);
        entry.set_width_chars(1);
        entry.set_max_width_chars(1);
        find.append(&entry);
        top.append(&find);
        top.append(&if r.running() { mark(tr("live"), Tone::Ok, Some("play")) } else { mark(tr("ended"), Tone::Neutral, None) });
        c.append(&top);
        let log = label("", &["mono", "run-log"]);
        log.set_selectable(true);
        log.set_valign(gtk::Align::Start);
        log.set_yalign(0.0);
        let sw = gtk::ScrolledWindow::new();
        sw.set_child(Some(&log));
        sw.set_vexpand(true);
        sw.set_min_content_height(if narrow { 220 } else { 80 });
        c.append(&sw);
        c.set_vexpand(true);
        col.append(&c);
        // the end stays in sight until the person scrolls up, and again once they are back at it
        let stick = Rc::new(Cell::new(true));
        let adj = sw.vadjustment();
        let end = |a: &gtk::Adjustment| a.upper() - a.page_size();
        if let Some(v) = sw.child().and_downcast::<gtk::Viewport>() {
            v.set_scroll_to_focus(false);
        }
        // a value that moves because the text or the box changed is not the person's scrolling
        let shape = Rc::new(Cell::new((0.0, 0.0)));
        let (s, last) = (stick.clone(), shape.clone());
        adj.connect_value_changed(move |a| {
            if last.get() == (a.upper(), a.page_size()) {
                s.set(a.value() >= end(a) - 24.0);
            }
        });
        adj.connect_changed(move |a| {
            shape.set((a.upper(), a.page_size()));
            if stick.get() {
                // after the allocation that is running, which would put the old value back
                let a = a.clone();
                glib::idle_add_local_once(move || a.set_value(end(&a)));
            }
        });
        let me = Rc::downgrade(self);
        entry.connect_changed(move |e| {
            if let Some(me) = me.upgrade() {
                *me.find.borrow_mut() = e.text().to_string();
                me.refresh_log();
            }
        });
        page.append(&main);

        // resources
        let (side, gpu) = self.resources(r, narrow);
        if narrow {
            col.append(&side);
        } else {
            let (p, head, body) = panel(tr("Resources"));
            head.add_css_class("titled");
            p.set_size_request(if layout == Layout::Wide { 330 } else { 280 }, -1);
            p.set_hexpand(false);
            padded(&body, 10).append(&side);
            page.append(&p);
        }
        self.root.append(&page);
        self.parts.replace(Some(Parts { step, percent, at, bar, rest, curves, log, gpu }));
        self.refresh();
    }

    /// The numbers of the page drawn, as they are now.
    fn refresh(&self) {
        let look = self.look.borrow();
        let parts = self.parts.borrow();
        let (Some(look), Some(p)) = (look.as_ref(), parts.as_ref()) else { return };
        let Some(r) = &look.run else { return };
        let pct = r.progress.as_ref().map_or(0, |p| p.percent());
        p.step.set_text(&step_text(r));
        p.percent.set_text(&format!("{pct}\u{a0}%"));
        p.at.set(f64::from(pct) / 100.0);
        p.bar.queue_draw();
        p.rest.set_text(&rest_text(r));
        for (k, value, values, chart) in &p.curves {
            if let Some((_, v)) = r.curves.iter().find(|(c, _)| c == k) {
                value.set_text(&curve_value(*k, v));
                if values.borrow().len() != v.len() {
                    *values.borrow_mut() = v.to_vec();
                    chart.queue_draw();
                }
            }
        }
        let g = &p.gpu;
        match &look.gpu {
            Ok(gpu) => {
                g.name.set_text(&gpu.name);
                g.util.set_text(&format!("{}\u{a0}%", gpu.util));
                g.util_at.set(f64::from(gpu.util) / 100.0);
                g.vram.set_text(&format!("{} / {} GB", gb(gpu.used_mib), gb(gpu.total_mib)));
                g.vram_at.set(gpu.used_mib as f64 / gpu.total_mib.max(1) as f64);
                g.temperature.set_text(&gpu.temperature.map_or("—".into(), |t| format!("{t}\u{a0}°C")));
            }
            Err(_) => {
                g.name.set_text(tr("No NVIDIA GPU answered"));
                for l in [&g.util, &g.vram, &g.temperature] {
                    l.set_text("—");
                }
                g.util_at.set(0.0);
                g.vram_at.set(0.0);
            }
        }
        for b in &g.bars {
            b.queue_draw();
        }
        let used = look.memory.filter(|m| *m > 0).map(|m| format!("{} GB", cycle::decimal(m as f64 / 1e9, 1)));
        let cap = look.ceiling.as_ref().map(|c| format!("{} GB", c.trim_end_matches('G')));
        g.memory.set_text(&match (used, cap) {
            (Some(u), Some(c)) => trf("{used} (limit {cap})", &[("used", u), ("cap", c)]),
            (Some(u), None) => u,
            (None, _) => "—".into(),
        });
        drop((look, parts));
        self.refresh_log();
    }

    fn refresh_log(&self) {
        let look = self.look.borrow();
        let parts = self.parts.borrow();
        let (Some(r), Some(p)) = (look.as_ref().and_then(|l| l.run.as_ref()), parts.as_ref()) else { return };
        let find = self.find.borrow().trim().to_lowercase();
        let lines: Vec<&str> = r.log.iter().map(String::as_str).filter(|l| find.is_empty() || l.to_lowercase().contains(&find)).collect();
        let text = if lines.is_empty() {
            (if find.is_empty() { tr("Nothing in the log yet.") } else { tr("No line has this text.") }).to_owned()
        } else {
            lines.join("\n")
        };
        if p.log.text() == text {
            return;
        }
        p.log.set_text(&text);
    }

    fn resources(&self, r: &RunView, titled: bool) -> (gtk::Box, GpuParts) {
        let col = vbox(10);
        if titled {
            col.append(&label(tr("Resources"), &["semibold", "t13"]));
        }
        let c = plain_card(7);
        c.append(&label(tr("GPU and memory"), &["card-title"]));
        let line = |key: &gtk::Label| {
            let r = hbox(6);
            key.set_hexpand(true);
            let v = label("—", &["semibold", "t12"]);
            r.append(key);
            r.append(&v);
            (r, v)
        };
        let name = widgets::ellipsized("", &["muted", "t11"]);
        let (row, util) = line(&name);
        c.append(&row);
        let util_at = Rc::new(Cell::new(0.0));
        let util_bar = meter(util_at.clone(), 6, "k_accent");
        c.append(&util_bar);
        let (row, vram) = line(&label("VRAM", &["muted", "t11"]));
        c.append(&row);
        let vram_at = Rc::new(Cell::new(0.0));
        let vram_bar = meter(vram_at.clone(), 6, "k_teal");
        c.append(&vram_bar);
        let (row, temperature) = line(&label(tr("Temperature"), &["muted", "t11"]));
        c.append(&row);
        let (row, memory) = line(&label(tr("Training memory (RAM)"), &["muted", "t11"]));
        c.append(&row);
        if let Some(b) = r.batch {
            c.append(&wrapping(
                &trf("Batch of {n}, sized when it started to the GPU memory that was free.", &[("n", b.to_string())]),
                &["dim", "t11"],
            ));
        }
        col.append(&c);

        let c = plain_card(6);
        c.append(&label(tr("Going on later"), &["card-title"]));
        match &r.checkpoint {
            Some((dir, step)) => {
                c.append(&widgets::kv(tr("Last point"), &trf("step {n}", &[("n", thousands(*step as i64))])));
                c.append(&widgets::kv(tr("Checkpoint"), &monitor::dir_name(dir)));
                let text = match r.offer {
                    Some(n) => resume_text(n),
                    None if r.running() => tr("The model, the optimizer and the place in the data come back from the saved point.").to_owned(),
                    None => tr("This run is not one to go on from.").to_owned(),
                };
                c.append(&wrapping(&text, &["dim", "t11"]));
            }
            None => {
                c.append(&widgets::kv(tr("Last point"), tr("none yet")));
                c.append(&wrapping(tr("The first one is written at the end of the first epoch: before it, stopping loses what was trained."), &["dim", "t11"]));
            }
        }
        if let Some((from, step)) = &r.note.from {
            c.append(&widgets::kv(tr("Continues"), &trf("{run}, from step {n}", &[("run", from.clone()), ("n", thousands(*step as i64))])));
        }
        col.append(&c);

        let c = plain_card(6);
        c.append(&label(tr("Consent"), &["card-title"]));
        let when = r.consent_ns.map_or_else(|| tr("not recorded").to_owned(), |ns| vm::day_clock(ns, crate::vm::now_ns()));
        c.append(&widgets::kv(tr("Recorded"), &when));
        c.append(&widgets::kv(tr("Runs on"), tr("this computer")));
        col.append(&c);
        let parts = GpuParts { name, util, util_at, vram, vram_at, bars: [util_bar, vram_bar], temperature, memory };
        (col, parts)
    }

    fn buttons(self: &Rc<Self>, r: &RunView, again: bool) -> Vec<gtk::Button> {
        let mut out = Vec::new();
        let stopping = self.stopping.borrow().as_ref() == Some(&r.work);
        if r.running() {
            if !r.mine {
                return out;
            }
            let pause = button(tr("Pause"), Kind::Secondary);
            pause.set_widget_name("execucao-pausar");
            let cancel = button(tr("Cancel"), Kind::Danger);
            cancel.set_widget_name("execucao-cancelar");
            for (b, how) in [(&pause, Stop::Pause), (&cancel, Stop::Cancel)] {
                b.set_sensitive(!stopping);
                let (me, run) = (Rc::downgrade(self), r.clone());
                b.connect_clicked(move |_| {
                    if let Some(me) = me.upgrade() {
                        me.ask_stop(&run, how);
                    }
                });
            }
            return vec![pause, cancel];
        }
        if again && r.phase != Phase::Done {
            if let Some(step) = r.offer {
                let b = resume_button(&self.ctx, &r.work, step);
                b.set_widget_name("execucao-retomar");
                out.push(b);
            }
            let b = button(tr("Train again"), if r.offer.is_some() { Kind::Secondary } else { Kind::Primary });
            b.set_widget_name("execucao-treinar-de-novo");
            let (me, run) = (Rc::downgrade(self), r.clone());
            b.connect_clicked(move |_| {
                if let Some(me) = me.upgrade() {
                    me.train_again(&run, None);
                }
            });
            out.push(b);
        }
        let yaml = button(tr("Open YAML"), Kind::Secondary);
        yaml.set_widget_name("execucao-yaml");
        let (ctx, text) = (self.ctx.clone(), r.yaml.clone());
        yaml.connect_clicked(move |_| {
            let d = Dialog::open(&ctx, tr("The run's job file"), "", tr("Close"), Kind::Secondary);
            let sw = gtk::ScrolledWindow::new();
            sw.set_propagate_natural_height(true);
            sw.set_max_content_height(460);
            sw.set_child(Some(&code_block(&text, "text2")));
            d.append(&sw);
            d.cancel.set_visible(false);
            d.on_yes(|d| d.close());
        });
        out.push(yaml);
        out
    }

    /// What happened to the run, when there is something to say.
    fn banner(self: &Rc<Self>, r: &RunView, again: bool) -> Option<widgets::Banner> {
        let step = r.progress.as_ref().map_or(0, |p| p.done).to_string();
        let b = match r.phase {
            _ if r.running() && self.stopping.borrow().as_ref() == Some(&r.work) => {
                widgets::Banner::new(Tone::Warn, "pause", tr("Giving the GPU back"), tr("The trainer is finishing; it is stopped in at most 15 seconds."))
            }
            // whatever else there is to say, a training that went wrong comes first
            _ if r.diverged().is_some() => {
                let title = if r.diverged().is_some_and(f64::is_nan) { tr("The loss stopped being a number: this training went wrong") } else { tr("The loss went to infinity: this training went wrong") };
                widgets::Banner::new(
                    Tone::Error,
                    "alert",
                    title,
                    if r.running() {
                        tr("What it learns from here on is of no use. Cancel it, and try a lower learning rate.")
                    } else {
                        tr("What came out of it is not to be trusted. Try a lower learning rate.")
                    },
                )
            }
            _ if r.withdrawn > 0 => widgets::Banner::new(
                Tone::Warn,
                "alert",
                &trf("{n} items of its dataset were withdrawn while it trains", &[("n", r.withdrawn.to_string())]),
                tr("Their turns had a secret. The run still has them in its own copy of the data, which is deleted when it ends. Cancel it if the model should not learn them."),
            ),
            Phase::Training | Phase::Loading if !r.mine => widgets::Banner::new(
                Tone::Info,
                "info",
                tr("Started outside this window"),
                tr("It can be followed here, and stopped only where it was started."),
            ),
            Phase::Loading => widgets::Banner::new(Tone::Info, "info", tr("Preparing"), tr("The trainer is loading the model and the data. The curves start at the first step.")),
            Phase::Training => {
                let (_, step) = r.note.from.as_ref()?;
                widgets::Banner::new(Tone::Ok, "check", &trf("Resumed from step {n}", &[("n", thousands(*step as i64))]), tr("The optimizer, the schedule and the place in the data came from the checkpoint."))
            }
            Phase::Paused => widgets::Banner::new(
                Tone::Warn,
                "pause",
                tr("Paused: the GPU was given back"),
                &match r.offer {
                    Some(n) => resume_text(n),
                    None => tr("It had no checkpoint yet: training again starts from the beginning.").to_owned(),
                },
            ),
            Phase::Failed if r.out_of_memory => {
                let b = widgets::Banner::new(
                    Tone::Error,
                    "alert",
                    &trf("Failed at step {n}: out of GPU memory", &[("n", step)]),
                    &match r.batch {
                        Some(n) if n > 1 => trf("The batch of {n} did not fit. A batch of {half} needs about half of it.", &[("n", n.to_string()), ("half", (n / 2).to_string())]),
                        _ => tr("Even a batch of one did not fit. Close what uses the GPU and train again.").to_owned(),
                    },
                );
                if let Some(n) = r.batch.filter(|n| *n > 1 && again) {
                    let go = button(tr("Apply suggestion"), Kind::Secondary);
                    go.set_widget_name("execucao-sugestao");
                    let (me, run) = (Rc::downgrade(self), r.clone());
                    go.connect_clicked(move |_| {
                        if let Some(me) = me.upgrade() {
                            me.train_again(&run, Some(n / 2));
                        }
                    });
                    b.actions.append(&go);
                }
                b
            }
            Phase::Failed => widgets::Banner::new(Tone::Error, "alert", &trf("Failed at step {n}", &[("n", step)]), tr("The end of the log says why.")),
            Phase::Lost => widgets::Banner::new(Tone::Error, "alert", tr("The run was interrupted"), tr("The trainer is gone and wrote no end: the window or the computer stopped.")),
            Phase::Done => {
                let b = match r.result {
                    Made::Making => return Some(widgets::Banner::new(Tone::Info, "info", tr("Training finished"), tr("Its result is being turned into a GGUF; the candidate shows up in Models when that ends."))),
                    Made::Missing | Made::None => return Some(widgets::Banner::new(Tone::Warn, "alert", tr("Training finished, without a model"), tr("No candidate in Models came from this run: the GGUF was not made, or was not registered."))),
                    Made::InModels => widgets::Banner::new(Tone::Ok, "check", tr("Training finished"), tr("Its candidate is in Models, where you evaluate it before promoting.")),
                };
                let go = button(tr("Open Models"), Kind::Secondary);
                let ctx = self.ctx.clone();
                go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Models, Some("models"))));
                b.actions.append(&go);
                b
            }
            Phase::Cancelled => return None,
        };
        Some(b)
    }

    fn ask_stop(self: &Rc<Self>, r: &RunView, how: Stop) {
        let (me, work) = (Rc::downgrade(self), r.work.clone());
        ask_stop(&self.ctx, r, how, move |stopping| {
            let Some(me) = me.upgrade() else { return };
            if stopping {
                me.stopping.replace(Some(work.clone()));
            }
            me.read();
        });
    }

    /// The same job from the beginning (with a smaller batch when asked): as any training, only after the person
    /// reviews it and consents again.
    fn train_again(self: &Rc<Self>, r: &RunView, batch_max: Option<u32>) {
        let Some(mut spec) = r.note.spec.clone() else {
            // a run of the command line: what it was asked is not known here, so it is composed again
            self.ctx.toast(tr("This run was not started in this window: compose it again."), Tone::Neutral);
            return self.ctx.go(Nav::Page(Section::Training, Some("compose")));
        };
        if let Some(n) = batch_max {
            spec.batch = spec.batch.min(n.max(1));
        }
        super::review::open(&self.ctx, spec, false);
    }
}

/// The facts of stopping, said before: what stays and what is lost. `done` hears whether the run is stopping.
pub(super) fn ask_stop(ctx: &Rc<Ctx>, r: &RunView, how: Stop, done: impl Fn(bool) + 'static) {
    // what was trained after the last point is done again when it goes on
    let lost = r.progress.as_ref().map_or(0, |p| p.done);
    let kept = r.checkpoint.as_ref().map(|c| c.1);
    let point = kept.map_or_else(|| tr("none yet").to_owned(), |n| trf("step {n}", &[("n", thousands(n as i64))]));
    let lost = lost.saturating_sub(if how == Stop::Pause { kept.unwrap_or(0) } else { 0 });
    let lost = if lost == 0 { tr("nothing").to_owned() } else { trf("{n} steps", &[("n", thousands(lost as i64))]) };
    let (title, text, action, kind) = if how == Stop::Pause {
        (
            tr("Give the GPU back?"),
            tr("The trainer stops and the GPU is free for other uses. Going on later starts from the last point, after you consent again."),
            tr("Give it back"),
            Kind::Primary,
        )
    } else {
        (tr("Cancel this training?"), tr("The trainer stops and no model comes out of it. The run's files stay."), tr("Cancel the training"), Kind::Danger)
    };
    let (c, work) = (ctx.clone(), r.work.clone());
    confirm(ctx, title, text, &[(tr("Last point"), point), (tr("Work lost"), lost)], action, kind, move || {
        let stopping = monitor::ask(&work, how);
        if !stopping {
            c.toast(tr("This run already ended."), Tone::Neutral);
        }
        done(stopping);
    });
}
