//! Ajustes › Ambiente: installs, puts right and removes the environment that trains. The card shows every figure, the
//! licences and NVIDIA's terms before the button that accepts them.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

use gtk::glib;
use gtk::prelude::*;
use train_setup::install::{Setup, PROOF_LOG};
use train_setup::licenses;

use super::cycle::{card_title, empty_page, mark, plain_card, CyclePage};
use super::settings::background;
use super::widgets::{self, button, hbox, kv, label, vbox, wrapping, Kind};
use super::{dialog, Ctx, Layout, Nav, Section};
use crate::i18n::{tr, trf};
use crate::setup::{self, gb, space, Figures, Seen, State, Stop};
use crate::vm::Tone;

struct Page {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    title: String,
    seen: RefCell<Option<Seen>>,
    machine: RefCell<Machine>,
    looking: Cell<bool>,
    /// The bar and its figure, moved while it downloads without making the page again.
    bar: RefCell<Option<Bar>>,
    watching: Cell<bool>,
}

/// How much of the download is done, its bar and its figure.
type Bar = (Rc<Cell<f64>>, gtk::DrawingArea, gtk::Label);

/// What this computer has besides the environment.
#[derive(Clone, Copy, Default)]
struct Machine {
    vram_mib: Option<u64>,
    server: bool,
    quantizer: bool,
}

impl Machine {
    fn read() -> Machine {
        let tool = train_runner::env::Tool::locate().ok();
        Machine {
            vram_mib: train_runner::gpu::query().ok().map(|g| g.total_mib),
            server: train_export::serve::server_binary().is_file(),
            quantizer: tool.as_ref().and_then(train_export::sizes::quantizer).is_some(),
        }
    }
}

pub fn environment_page(ctx: &Rc<Ctx>, title: &str) -> CyclePage {
    let root = vbox(0);
    let me = Rc::new(Page {
        ctx: ctx.clone(),
        root: root.clone(),
        title: title.to_owned(),
        seen: RefCell::default(),
        machine: RefCell::default(),
        looking: Cell::default(),
        bar: RefCell::default(),
        watching: Cell::default(),
    });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.look();
            me.watch();
        }
    });
    CyclePage { root, relayout: Rc::new(move || me.render()), home: Rc::new(|| {}) }
}

impl Page {
    /// Looks at the disk off the window's thread, and shows "conferindo" meanwhile the first time.
    fn look(self: &Rc<Self>) {
        #[cfg(feature = "test-geometry")]
        if let Some(seen) = invented() {
            self.machine.replace(Machine { vram_mib: Some(24_576), server: true, quantizer: true });
            self.seen.replace(Some(seen));
            return self.render();
        }
        if setup::running().is_none() && !self.looking.replace(true) {
            let w = Rc::downgrade(self);
            background(
                || (setup::look(&Setup::system()), Machine::read()),
                move |(seen, machine)| {
                    let Some(me) = w.upgrade() else { return };
                    me.looking.set(false);
                    me.seen.replace(Some(seen));
                    me.machine.replace(machine);
                    me.render();
                },
            );
        }
        self.render();
    }

    /// Follows the installation while the page is seen; it goes on by itself when the person looks elsewhere.
    fn watch(self: &Rc<Self>) {
        if setup::running().is_none() || self.watching.replace(true) {
            return;
        }
        let (w, step) = (Rc::downgrade(self), Cell::new(0));
        glib::timeout_add_local(Duration::from_millis(250), move || {
            let Some(me) = w.upgrade() else { return glib::ControlFlow::Break };
            let Some(job) = setup::running() else {
                me.watching.set(false);
                me.look();
                return glib::ControlFlow::Break;
            };
            if !me.root.is_mapped() {
                me.watching.set(false);
                return glib::ControlFlow::Break;
            }
            let State::Installing { step: now, done, total } = job.state() else { return glib::ControlFlow::Continue };
            if step.replace(now) != now {
                me.render();
            } else if let Some((at, bar, figure)) = me.bar.borrow().as_ref().filter(|_| now == 2) {
                at.set(part(done, total));
                bar.queue_draw();
                figure.set_text(&of(done, total));
            }
            glib::ControlFlow::Continue
        });
    }

    fn state(&self) -> State {
        if let Some(job) = setup::running() {
            return job.state();
        }
        match self.seen.borrow().as_ref() {
            Some(s) if !self.looking.get() => s.state.clone(),
            _ => State::Checking,
        }
    }

    fn render(self: &Rc<Self>) {
        empty_page(&self.ctx, &self.root);
        self.bar.replace(None);
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        let state = self.state();
        let col = vbox(14);
        col.add_css_class("page");
        let head = hbox(8);
        head.add_css_class("page-header");
        let title = label(&self.title, &["title22"]);
        title.set_hexpand(true);
        head.append(&title);
        let (word, tone) = chip_of(&state);
        let chip = mark(word, tone, None);
        chip.set_valign(gtk::Align::Center);
        head.append(&chip);
        col.append(&head);

        let figures = self.seen.borrow().as_ref().map(|s| s.figures.clone());
        let banner = self.banner(&state, figures.as_ref());
        banner.set_narrow(narrow && banner.actions.observe_children().n_items() > 1);
        col.append(&banner.root);
        if let Some(c) = self.stayed() {
            col.append(&c);
        }
        if let Some(f) = figures.filter(|_| state != State::Checking) {
            if let Some(p) = self.progress(&state, &f) {
                col.append(&p);
            }
            let cards = if state.installed() { self.facts(&state, &f) } else { self.plan_cards(&f) };
            let grid = gtk::Box::new(if narrow { gtk::Orientation::Vertical } else { gtk::Orientation::Horizontal }, 10);
            for c in cards {
                c.set_valign(gtk::Align::Start);
                c.set_size_request(if narrow { -1 } else { 300 }, -1);
                grid.append(&c);
            }
            if narrow {
                col.append(&grid);
            } else {
                // a window between the two sizes: the cards go to the next line instead of pushing the page
                let flow = widgets::Packed::new(300, 10);
                while let Some(c) = grid.first_child() {
                    grid.remove(&c);
                    flow.add(&c);
                }
                col.append(&flow.root);
            }
            if state.asks() {
                col.append(&self.accept(&state));
            }
        }
        self.root.append(&col);
    }

    /// What a removal or a repair did not delete, one by one with the reason.
    fn stayed(self: &Rc<Self>) -> Option<gtk::Box> {
        const SHOWN: usize = 12;
        let list = setup::kept();
        if list.is_empty() {
            return None;
        }
        let c = plain_card(5);
        c.set_widget_name("ambiente-ficou");
        c.append(&card_title(tr("Left on this computer")));
        let home = glib::home_dir();
        for k in list.iter().take(SHOWN) {
            // a file's name is the person's text: no line break or control character of it reaches the page
            let path = k.path.strip_prefix(&home).map_or_else(|_| k.path.display().to_string(), |p| format!("~/{}", p.display()));
            c.append(&wrapping(&path.replace(char::is_control, "\u{fffd}"), &["t12"]));
            c.append(&wrapping(&k.why.replace(char::is_control, " "), &["muted", "t12"]));
        }
        if list.len() > SHOWN {
            c.append(&wrapping(&trf("and {n} more", &[("n", (list.len() - SHOWN).to_string())]), &["muted", "t12"]));
        }
        let ok = button(tr("Got it"), Kind::Secondary);
        ok.set_widget_name("ambiente-entendi");
        ok.set_halign(gtk::Align::Start);
        let w = Rc::downgrade(self);
        ok.connect_clicked(move |_| {
            setup::keep(Vec::new());
            let w = w.clone();
            // after the click: the button is about to be redrawn
            glib::idle_add_local_once(move || {
                if let Some(me) = w.upgrade() {
                    me.render();
                }
            });
        });
        c.append(&ok);
        Some(c)
    }

    fn banner(self: &Rc<Self>, state: &State, f: Option<&Figures>) -> widgets::Banner {
        let new = |tone, icon, title: &str, text: &str| widgets::Banner::new(tone, icon, title, text);
        let kept = tr("What was fetched is kept, and going on starts from there.");
        match state {
            State::Checking => {
                new(Tone::Info, "cloud", tr("Checking what is already on the disk"), tr("What is there and right is not fetched again. It may take a minute."))
            }
            State::Absent => {
                let folder = f.map(|f| crate::actions::tilde(&f.root)).unwrap_or_default();
                let text = trf("Training uses Python in {folder}, apart from the system. Nothing is fetched before you install.", &[("folder", folder)]);
                new(Tone::Info, "cloud", tr("The training environment is not installed"), &text)
            }
            State::Installing { .. } => {
                let hosts = f.map(|f| f.hosts.join(", ")).unwrap_or_default();
                let text = trf("Only these servers are used: {hosts}. Training runs without network.", &[("hosts", hosts)]);
                let b = new(Tone::Info, "cloud", tr("Installing the environment"), &text);
                let stop = button(tr("Cancel"), Kind::Flat);
                stop.set_widget_name("ambiente-cancelar");
                stop.connect_clicked(|b| {
                    b.set_sensitive(false);
                    if let Some(job) = setup::running() {
                        job.cancel();
                    }
                });
                b.actions.append(&stop);
                b
            }
            State::Elsewhere => {
                let b = new(Tone::Info, "cloud", tr("Another program is installing the environment"), tr("Look again when it ends."));
                b.actions.append(&self.again(tr("Check again"), Kind::Flat));
                b
            }
            State::Stopped(stop) => {
                let (tone, title, text, action) = match stop {
                    Stop::Network => (Tone::Warn, tr("The connection dropped").to_owned(), kept.to_owned(), tr("Continue")),
                    Stop::Hash(name) => (
                        Tone::Error,
                        tr("A fetched file is not the expected one").to_owned(),
                        trf("{name}: its SHA-256 is another. The file was not used, and nothing changed in the environment.", &[("name", name.clone())]),
                        tr("Try again"),
                    ),
                    Stop::Http(name, code) => (
                        Tone::Error,
                        tr("The server refused a file").to_owned(),
                        format!("{} {kept}", trf("It answered {code} for {name}.", &[("code", code.to_string()), ("name", name.clone())])),
                        tr("Try again"),
                    ),
                    Stop::Host(name) => (
                        Tone::Error,
                        tr("A file is now at another address").to_owned(),
                        trf("{name} was sent to a server that is not on the list, so it was not fetched.", &[("name", name.clone())]),
                        tr("Try again"),
                    ),
                    Stop::NotTrained => (
                        Tone::Error,
                        tr("The environment was put together, but did not train").to_owned(),
                        tr("The small training that checks it failed. The new environment was thrown away.").to_owned(),
                        tr("Try again"),
                    ),
                    Stop::Other(why) => (Tone::Error, tr("The installation stopped").to_owned(), why.clone(), tr("Try again")),
                    _ => (Tone::Warn, tr("The installation was canceled").to_owned(), kept.to_owned(), tr("Continue")),
                };
                let b = new(tone, "alert", &title, &text);
                b.actions.append(&self.go(action));
                if *stop == Stop::NotTrained {
                    b.actions.append(&self.proof());
                }
                b
            }
            State::NoSpace { needed, free } => {
                let text = trf(
                    "The installation needs {needed} free and there are {free}. Make room and check again.",
                    &[("needed", space(*needed, true)), ("free", space(*free, false))],
                );
                let b = new(Tone::Warn, "alert", &trf("{size} of space missing", &[("size", space(needed - free, true))]), &text);
                b.actions.append(&self.again(tr("Check again"), Kind::Flat));
                b
            }
            State::Unavailable { why, version } => {
                let title = if *version { tr("Installation unavailable in this version") } else { tr("Installation unavailable on this computer") };
                new(Tone::Warn, "alert", title, why)
            }
            State::Ready => new(Tone::Ok, "check", tr("Environment ready"), tr("Installed and checked with a small training.")),
            State::Changed(0) => {
                let b = new(Tone::Warn, "alert", tr("A part of the environment is missing"), tr("Training does not start without it. Repairing fetches only what is missing or changed."));
                b.actions.append(&self.go(tr("Repair")));
                b
            }
            State::Changed(n) => {
                let title = if *n == 1 { tr("1 file of the environment changed").to_owned() } else { trf("{n} files of the environment changed", &[("n", n.to_string())]) };
                let b = new(Tone::Warn, "alert", &title, tr("Training does not start with a changed environment. Repairing fetches only what is missing or changed."));
                b.actions.append(&self.go(tr("Repair")));
                b
            }
            State::Old => {
                let b = new(Tone::Warn, "alert", tr("The environment is of another version"), tr("This version of Kalango Train trains with another list of packages. What did not change is not fetched again."));
                b.actions.append(&self.go(tr("Update")));
                b
            }
        }
    }

    fn again(self: &Rc<Self>, text: &str, kind: Kind) -> gtk::Button {
        let b = button(text, kind);
        b.set_widget_name("ambiente-conferir");
        let w = Rc::downgrade(self);
        b.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.look();
            }
        });
        b
    }

    /// The one button that installs: what it accepts is on the page it sits in.
    fn go(self: &Rc<Self>, text: &str) -> gtk::Button {
        let b = button(text, Kind::Primary);
        b.set_widget_name("ambiente-instalar");
        let w = Rc::downgrade(self);
        b.connect_clicked(move |b| {
            let Some(me) = w.upgrade() else { return };
            let Some(plan) = me.seen.borrow().as_ref().and_then(|s| s.plan.clone()) else { return };
            match train_core::person::login_name() {
                Ok(who) => {
                    b.set_sensitive(false);
                    setup::start(Setup::system(), &plan, &who);
                    me.render();
                    me.watch();
                }
                Err(e) => me.ctx.toast(&e, Tone::Error),
            }
        });
        b
    }

    fn accept(self: &Rc<Self>, state: &State) -> gtk::Box {
        let c = plain_card(0);
        let r = hbox(6);
        let text = wrapping(tr("By installing, you accept the licences and the terms. Your name and the time are recorded."), &["t12", "medium"]);
        text.set_hexpand(true);
        text.set_valign(gtk::Align::Center);
        r.append(&text);
        let no = button(tr("Not now"), Kind::Flat);
        no.set_widget_name("ambiente-agora-nao");
        let ctx = self.ctx.clone();
        no.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("compose"))));
        r.append(&no);
        let yes = self.go(tr("Install"));
        yes.set_sensitive(*state == State::Absent);
        r.append(&yes);
        c.append(&r);
        c
    }

    fn progress(&self, state: &State, f: &Figures) -> Option<gtk::Box> {
        let (title, done, total, next) = match state {
            State::Installing { step, done, total } => {
                let (name, next) = match step {
                    1 => (tr("Checking"), tr("Next: download, install and check with a small training.")),
                    2 => (tr("Downloading"), tr("Next: install and check with a small training.")),
                    3 => (tr("Installing"), tr("Next: check with a small training.")),
                    _ => (tr("Checking with a small training"), ""),
                };
                let title = trf("Step {n} of 4 · {name}", &[("n", step.to_string()), ("name", name.to_owned())]);
                // only the download is counted; the others say the step
                let (done, total) = if *step == 2 { (*done, *total) } else { (0, 0) };
                (title, done, total, next)
            }
            State::Stopped(Stop::Network | Stop::Canceled) if f.fetched > 0 => (tr("Fetched so far").to_owned(), f.fetched, f.fetched + f.fetch(), ""),
            _ => return None,
        };
        let c = plain_card(8);
        let r = hbox(6);
        r.append(&card_title(&title));
        let figure = label(&if total > 0 { of(done, total) } else { String::new() }, &["muted", "t12"]);
        r.append(&figure);
        c.append(&r);
        if total > 0 {
            let at = Rc::new(Cell::new(part(done, total)));
            let bar = widgets::meter(at.clone(), 8, "k_accent");
            bar.update_property(&[gtk::accessible::Property::Label(&title)]);
            c.append(&bar);
            self.bar.replace(Some((at, bar, figure)));
        }
        if !next.is_empty() {
            c.append(&wrapping(next, &["muted", "t12"]));
        }
        Some(c)
    }

    fn plan_cards(self: &Rc<Self>, f: &Figures) -> Vec<gtk::Box> {
        let model = f.model.rsplit('/').next().unwrap_or_default().to_owned();
        let python = format!("Python {}", f.python);
        let size = |n: u64| if n == 0 { tr("already on the disk").to_owned() } else { gb(n) };
        let total = if f.fetch() == 0 { tr("nothing").to_owned() } else { gb(f.fetch()) };
        let packages = trf("Packages ({n})", &[("n", f.packages.to_string())]);
        let fetch = facts_card(
            tr("To download"),
            &[(&packages, size(f.fetch_packages)), (&model, size(f.fetch_model)), (&python, size(f.fetch_python)), (tr("Total"), total)],
        );
        let disk = facts_card(
            tr("Disk space"),
            &[
                (tr("During"), trf("{size} free", &[("size", space(f.needed, true))])),
                (tr("Free now"), space(f.free, false)),
                (tr("Stays after"), gb(f.installed + f.model_bytes)),
            ],
        );
        let others = f.packages - f.nvidia.len();
        let terms = facts_card(
            tr("Licences"),
            &[
                (&model, f.license_of(&f.model).to_owned()),
                ("Python", f.license_of(&python).to_owned()),
                (tr("Packages"), trf("{n}, each with its own", &[("n", others.to_string())])),
            ],
        );
        let read = button(tr("Read the licences"), Kind::Secondary);
        read.set_widget_name("ambiente-licencas");
        read.set_halign(gtk::Align::Start);
        let (ctx, list) = (self.ctx.clone(), f.licenses.clone());
        read.connect_clicked(move |_| licenses_dialog(&ctx, &list));
        terms.append(&read);
        let nvidia = facts_card(
            tr("NVIDIA's terms"),
            &[
                (tr("Libraries"), trf("{n}, proprietary", &[("n", f.nvidia.len().to_string())])),
                (tr("Size"), gb(f.nvidia_bytes)),
                (tr("Condition"), tr("you accept its terms").to_owned()),
            ],
        );
        let read = button(tr("Read the terms"), Kind::Secondary);
        read.set_widget_name("ambiente-termos");
        read.set_halign(gtk::Align::Start);
        let (ctx, names) = (self.ctx.clone(), f.nvidia.clone());
        read.connect_clicked(move |_| nvidia_dialog(&ctx, &names));
        nvidia.append(&read);
        vec![fetch, disk, terms, nvidia]
    }

    fn facts(self: &Rc<Self>, state: &State, f: &Figures) -> Vec<gtk::Box> {
        let m = *self.machine.borrow();
        let there = |yes: bool| if yes { tr("present") } else { tr("missing") }.to_owned();
        let model = f.model.rsplit('/').next().unwrap_or_default().to_owned();
        let packages = if *state == State::Ready { trf("{n} checked", &[("n", f.packages.to_string())]) } else { f.packages.to_string() };
        let commit = train_runner::env::PINNED_COMMIT.get(..7).unwrap_or_default();
        let tool = facts_card(
            tr("Training tool"),
            &[
                ("Commit", trf("{commit} (pinned)", &[("commit", commit.to_owned())])),
                ("Python", f.python.clone()),
                (tr("Packages"), packages),
                (tr("Base model"), if f.fetch_model == 0 { model } else { tr("missing").to_owned() }),
            ],
        );
        let vram = m.vram_mib.map_or_else(|| "—".to_owned(), |n| format!("{} GB", n / 1024));
        let card = facts_card(tr("Graphics card"), &[(tr("Card"), if m.vram_mib.is_some() { "NVIDIA".into() } else { tr("not found").to_owned() }), (tr("Memory"), vram)]);
        let llama = facts_card("llama.cpp", &[("llama-server", there(m.server)), ("llama-quantize", there(m.quantizer))]);
        let disk = facts_card(
            tr("Disk"),
            &[(tr("Environment"), gb(f.installed)), (tr("Base model"), gb(f.model_bytes)), (tr("Free"), space(f.free, false))],
        );
        let remove = button(tr("Remove…"), Kind::Secondary);
        remove.set_widget_name("ambiente-remover");
        remove.set_halign(gtk::Align::Start);
        let (w, size) = (Rc::downgrade(self), f.installed);
        remove.connect_clicked(move |_| {
            let Some(me) = w.upgrade() else { return };
            let w = w.clone();
            dialog::confirm(
                &me.ctx,
                tr("Remove the training environment?"),
                tr("Without it no training starts. Datasets, runs and the models you made stay."),
                &[
                    (tr("Frees"), gb(size)),
                    (tr("Base model"), tr("stays (other programs may use it)").to_owned()),
                    (tr("Record"), tr("stays, with what was installed and your consent").to_owned()),
                ],
                tr("Remove"),
                Kind::Danger,
                move || {
                    let w = w.clone();
                    background(
                        || setup::remove(&Setup::system()),
                        move |done| {
                            let Some(me) = w.upgrade() else { return };
                            match done {
                                Ok(()) => me.ctx.toast(tr("Environment removed"), Tone::Ok),
                                Err(Stop::Busy) => me.ctx.toast(tr("Another program is installing the environment"), Tone::Error),
                                Err(Stop::Other(why)) => me.ctx.toast(&format!("{}: {why}", tr("The environment was not removed")), Tone::Error),
                                Err(_) => me.ctx.toast(tr("The environment was not removed"), Tone::Error),
                            }
                            me.look();
                        },
                    );
                },
            );
        });
        disk.append(&remove);
        vec![tool, card, llama, disk]
    }

    /// The log of the small training. An isolated process wrote it: it is read as such, never opened by its name.
    fn proof(&self) -> gtk::Button {
        let b = button(tr("See the log"), Kind::Flat);
        b.set_widget_name("ambiente-registro");
        let ctx = self.ctx.clone();
        b.connect_clicked(move |_| {
            let root = Setup::system().root.join(PROOF_LOG);
            let text = train_runner::output::split(&root).and_then(|(dir, name)| dir.tail(name, 64 << 10)).unwrap_or_default();
            let text = train_runner::output::clean(&text);
            reading(&ctx, tr("Log of the small training"), "", if text.trim().is_empty() { tr("No log was left.") } else { &text }, None);
        });
        b
    }
}

fn facts_card(title: &str, rows: &[(&str, String)]) -> gtk::Box {
    let c = plain_card(5);
    c.append(&card_title(title));
    for (k, v) in rows {
        c.append(&kv(k, v));
    }
    c
}

fn chip_of(s: &State) -> (&'static str, Tone) {
    match s {
        State::Checking => (tr("checking"), Tone::Info),
        State::Absent => (tr("not installed"), Tone::Warn),
        State::Installing { .. } | State::Elsewhere => (tr("installing"), Tone::Info),
        State::Stopped(Stop::Network | Stop::Canceled) => (tr("stopped halfway"), Tone::Warn),
        State::Stopped(_) => (tr("failed"), Tone::Error),
        State::NoSpace { .. } => (tr("no space"), Tone::Warn),
        State::Unavailable { .. } => (tr("unavailable"), Tone::Warn),
        State::Ready => (tr("ready to train"), Tone::Ok),
        State::Changed(_) => (tr("changed"), Tone::Warn),
        State::Old => (tr("old version"), Tone::Warn),
    }
}

fn part(done: u64, total: u64) -> f64 {
    done as f64 / total.max(1) as f64
}

/// `3,12 de 6,58 GB`.
fn of(done: u64, total: u64) -> String {
    trf("{done} of {total}", &[("done", crate::cycle::decimal(done as f64 / 1e9, 2)), ("total", gb(total))])
}

/// The height of a text to read in a dialog; the rest scrolls.
const READING: i32 = 183;

/// A long text to read, with the way to the same text on the web when there is one.
fn reading(ctx: &Rc<Ctx>, title: &str, about: &str, text: &str, web: Option<&'static str>) {
    let d = dialog::Dialog::open(ctx, title, about, tr("Close"), Kind::Secondary);
    d.cancel.set_visible(false);
    if let (Some(url), Some(foot)) = (web, d.yes.parent().and_downcast::<gtk::Box>()) {
        let open = button(tr("Open on the web"), Kind::Flat);
        open.set_widget_name("ambiente-web");
        open.set_tooltip_text(Some(url));
        let win = ctx.window.clone();
        open.connect_clicked(move |_| gtk::UriLauncher::new(url).launch(Some(&win), gtk::gio::Cancellable::NONE, |_| {}));
        foot.insert_child_after(&open, Some(&d.cancel));
    }
    if !text.is_empty() {
        let view = gtk::TextView::new();
        view.set_editable(false);
        view.set_cursor_visible(false);
        view.set_wrap_mode(gtk::WrapMode::WordChar);
        view.update_property(&[gtk::accessible::Property::Label(title)]);
        view.buffer().set_text(text);
        let sw = gtk::ScrolledWindow::new();
        sw.add_css_class("card");
        sw.add_css_class("facts");
        sw.add_css_class("reading");
        sw.set_min_content_height(READING);
        sw.set_child(Some(&view));
        d.append(&sw);
    }
    d.on_yes(|d| d.close());
    d.yes.grab_focus();
}

/// Every part with its licence; a click reads the text that comes in it.
fn licenses_dialog(ctx: &Rc<Ctx>, parts: &[(String, String)]) {
    let d = dialog::Dialog::open(ctx, tr("Licences"), tr("Each part has its own. Choose one to read the text that comes in it."), tr("Close"), Kind::Secondary);
    d.cancel.set_visible(false);
    let list = vbox(0);
    for (part, license) in parts {
        let name = part.rsplit_once(' ').map_or(part.as_str(), |(n, _)| n).to_owned();
        let texts = licenses::texts(if licenses::texts(part).is_empty() { &name } else { part });
        let python = name == "Python";
        let mut says = if license.is_empty() { tr("not declared by the package").to_owned() } else { license.lines().next().unwrap_or_default().to_owned() };
        if texts.is_empty() {
            says = format!("{says} · {}", tr("text not included"));
        }
        let row = gtk::Button::new();
        row.add_css_class("flat");
        row.add_css_class("list-row");
        let line = widgets::kv_w(part.rsplit('/').next().unwrap_or(part), &says, 150);
        line.set_valign(gtk::Align::Center);
        row.set_child(Some(&line));
        row.set_sensitive(!texts.is_empty() || python);
        let (ctx, title) = (ctx.clone(), part.clone());
        row.connect_clicked(move |_| {
            let text = texts.iter().map(|(file, t)| format!("{file}\n\n{t}")).collect::<Vec<_>>().join("\n\n");
            let about = if python { tr("The text comes with the download; until then it is on the web.") } else { tr("It is the text that comes in the package, unchanged.") };
            reading(&ctx, &title, about, &text, python.then_some(licenses::PYTHON_TERMS));
        });
        list.append(&row);
    }
    let sw = gtk::ScrolledWindow::new();
    sw.add_css_class("card");
    sw.add_css_class("facts");
    sw.add_css_class("reading");
    sw.set_min_content_height(READING);
    sw.set_child(Some(&list));
    d.append(&sw);
    d.on_yes(|d| d.close());
    d.yes.grab_focus();
}

/// The text most of NVIDIA's libraries carry, then the others', each once.
fn nvidia_dialog(ctx: &Rc<Ctx>, names: &[String]) {
    let mut texts: Vec<(String, usize)> = Vec::new();
    for t in names.iter().flat_map(|n| licenses::texts(n)).map(|(_, t)| t) {
        match texts.iter_mut().find(|(known, _)| *known == t) {
            Some((_, n)) => *n += 1,
            None => texts.push((t, 1)),
        }
    }
    texts.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    let first = texts.first().map_or(0, |(_, n)| *n);
    let about = trf(
        "They hold for {n} of the {all} libraries. It is the text that comes in the packages, unchanged; the others' follow.",
        &[("n", first.to_string()), ("all", names.len().to_string())],
    );
    let text = texts.into_iter().map(|(t, _)| t).collect::<Vec<_>>().join("\n\n────────\n\n");
    reading(ctx, tr("NVIDIA's terms"), &about, &text, Some(licenses::NVIDIA_TERMS));
}

/// The invented states of the captures (`KALANGO_TRAIN_CAPTURA_AMBIENTE`): they look at no disk and install nothing.
#[cfg(feature = "test-geometry")]
fn invented() -> Option<Seen> {
    let name = std::env::var("KALANGO_TRAIN_CAPTURA_AMBIENTE").ok()?;
    let system = Setup::system();
    let m = &system.manifest;
    let wheels = |f: fn(&train_setup::manifest::Wheel) -> u64| m.wheels.iter().map(f).sum::<u64>();
    let (packages, model, python) = (wheels(|w| w.size), 3_475_682_295, 31_457_280);
    let mut figures = Figures {
        packages: m.wheels.len(),
        fetch_packages: packages,
        fetch_model: model,
        fetch_python: python,
        needed: 14_693_765_489,
        free: 41_000_000_000,
        installed: wheels(|w| w.installed) + 157_286_400,
        model_bytes: model,
        model: m.models[0].id.clone(),
        python: m.python.version.clone(),
        nvidia: m.wheels.iter().filter(|w| w.nvidia()).map(|w| w.name.clone()).collect(),
        nvidia_bytes: m.wheels.iter().filter(|w| w.nvidia()).map(|w| w.size).sum(),
        hosts: ["files.pythonhosted.org", "huggingface.co", "github.com"].map(String::from).to_vec(),
        root: std::path::PathBuf::from(std::env::var_os("HOME")?).join(".local/share/kalango-train/ambiente"),
        ..Figures::default()
    };
    figures.licenses = vec![(format!("Python {}", m.python.version), m.python.license.clone()), (m.models[0].id.clone(), m.models[0].license.clone())];
    figures.licenses.extend(m.wheels.iter().map(|w| (format!("{} {}", w.name, w.version), w.license.clone())));
    let total = figures.fetch();
    let half = 3_120_000_000;
    let halfway = |f: &mut Figures| {
        (f.fetched, f.needed, f.free) = (half, f.needed - half, f.free - half);
        f.fetch_model = total - half;
        (f.fetch_packages, f.fetch_python) = (0, 0);
    };
    let state = match name.as_str() {
        "conferindo" => State::Checking,
        "instalando" => State::Installing { step: 2, done: half, total },
        "sem-espaco" => {
            figures.free = 11_000_000_000;
            State::NoSpace { needed: figures.needed, free: figures.free }
        }
        "indisponivel" => State::Unavailable { why: setup::why(&train_setup::install::Blocker::Unconfirmed), version: true },
        "pronto" | "reparar" => {
            (figures.fetch_packages, figures.fetch_model, figures.fetch_python) = (0, 0, 0);
            if name == "pronto" { State::Ready } else { State::Changed(3) }
        }
        "nao-treinou" => {
            (figures.fetched, figures.needed, figures.free) = (total, figures.needed - total, figures.free - total);
            (figures.fetch_packages, figures.fetch_model, figures.fetch_python) = (0, 0, 0);
            State::Stopped(Stop::NotTrained)
        }
        "sem-rede" | "cancelado" | "falha-de-hash" | "servidor-recusou" => {
            halfway(&mut figures);
            State::Stopped(match name.as_str() {
                "sem-rede" => Stop::Network,
                "cancelado" => Stop::Canceled,
                "falha-de-hash" => Stop::Hash("nvidia-cublas".into()),
                _ => Stop::Http("nvidia-cublas".into(), 403),
            })
        }
        "ficou" => {
            let dir = glib::home_dir().join(".local/share/kalango-train/ambiente/atual");
            let left = ["notas.txt", "meu-teste/dados.csv"];
            setup::keep(left.iter().map(|p| train_runner::own::Kept { path: dir.join(p), why: "não foi o Kalango Train que pôs aqui".into() }).collect());
            State::Absent
        }
        _ => State::Absent,
    };
    Some(Seen { state, figures, plan: None })
}
