//! The window: the 64 px rail with the app icon and the sections, the 48 px toolbar ("Buscar ou pedir" and the
//! window controls drawn as the sibling Kalango apps do), the pages, and the adaptive layout of the Design System:
//! **wide** ≥ 1100 px (three panes), **medium** 700–1100 (two panes, the inspector becomes a drawer), **narrow**
//! < 700 (one pane: no rail, a page selector in the toolbar, list → detail as a navigation stack).

pub mod anim;
mod curation;
mod dialog;
mod compare;
mod compose;
mod environment;
mod cycle;
mod evals;
mod future;
mod lab;
mod jobs;
mod monitor;
mod password;
mod promotion;
mod remote;
mod exact_text;
mod export;
mod first_use;
pub mod overview;
mod review;
mod rewards;
pub mod settings;
mod timeline;
pub mod traces;
pub mod widgets;
pub mod write;

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;

use gtk::glib;
use gtk::prelude::*;

use crate::daemon::Status;
use crate::i18n::tr;
use crate::vm::Tone;
use crate::worker::{Req, Resp, Worker};
use anim::Anims;
use widgets::{hbox, icon, label, vbox};

/// Width classes of the Design System.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Wide,
    Medium,
    Narrow,
}

impl Layout {
    pub fn of(width: i32) -> Layout {
        if width >= 1100 {
            Layout::Wide
        } else if width >= 700 {
            Layout::Medium
        } else {
            Layout::Narrow
        }
    }
}

/// The sections of the rail, in the design's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    Overview,
    Traces,
    Data,
    Training,
    Models,
    Evals,
    Settings,
}

impl Section {
    pub const RAIL: [Section; 6] = [
        Section::Overview,
        Section::Traces,
        Section::Data,
        Section::Training,
        Section::Models,
        Section::Evals,
    ];
    pub fn title(self) -> &'static str {
        match self {
            Section::Overview => tr("Overview"),
            Section::Traces => tr("Traces"),
            Section::Data => tr("Data and curation"),
            Section::Training => tr("Training"),
            Section::Models => tr("Models"),
            Section::Evals => tr("Evaluations"),
            Section::Settings => tr("Settings"),
        }
    }
    /// The name in the narrow page selector ("Dados", not "Dados e curadoria").
    pub fn short_title(self) -> &'static str {
        match self {
            Section::Data => tr("Data"),
            s => s.title(),
        }
    }
    fn icon(self) -> &'static str {
        match self {
            Section::Overview => "home",
            Section::Traces => "tree",
            Section::Data => "database",
            Section::Training => "cpu",
            Section::Models => "brain",
            Section::Evals => "gauge",
            Section::Settings => "gear",
        }
    }
    fn key(self) -> &'static str {
        match self {
            Section::Overview => "overview",
            Section::Traces => "traces",
            Section::Data => "data",
            Section::Training => "training",
            Section::Models => "models",
            Section::Evals => "evals",
            Section::Settings => "settings",
        }
    }
}

/// Where to go.
#[derive(Clone, Debug, PartialEq)]
pub enum Nav {
    Section(Section),
    Traces(traces::View),
    OpenTrace(String),
    Search(String),
    Session(String),
    /// A page of Dados e curadoria.
    Data(Option<crate::vm_curation::DataView>),
    /// The first-use page (what is collected, the collection switch).
    FirstUse,
    /// A page (by key) of Treino, Modelos or Avaliações.
    Page(Section, Option<&'static str>),
    /// The traces with outside content.
    Tainted,
}

/// What every page shares: the reader, the animations, the data folder and the ways back to the shell.
pub struct Ctx {
    pub window: gtk::ApplicationWindow,
    pub data_dir: PathBuf,
    pub worker: Worker,
    pub anims: Anims,
    pub layout: Cell<Layout>,
    pub status: RefCell<Option<Status>>,
    /// The person's password, typed a few minutes ago (`password::with_proof`); every approval made in the window
    /// is made from it.
    pub proof: RefCell<Option<train_core::person::PasswordProof>>,
    /// The run the Run page opens next (picked in Trabalhos).
    pub run: RefCell<Option<PathBuf>>,
    /// The model Comparar or Exportar opens with (picked in Modelos).
    pub model: RefCell<Option<String>>,
    /// The job open in Compor while it has no errors, for the remote files.
    pub composed: RefCell<Option<train_runner::job::JobSpec>>,
    /// Everything the window shows, and the dialogs open over it (`dialog`).
    pub over: gtk::Overlay,
    pub dialogs: RefCell<Vec<Rc<dialog::Dialog>>>,
    nav: Hook<dyn Fn(Nav)>,
    toast: Hook<ToastFn>,
    selectors: Hook<dyn Fn()>,
    /// Models reads the registry again: the agent went back to another model by itself.
    pub models: Hook<dyn Fn()>,
}

/// A callback the shell installs after the pages exist.
type Hook<F> = RefCell<Option<Rc<F>>>;
type ToastFn = dyn Fn(&str, Tone);

impl Ctx {
    /// The toolbar's page selector and menu follow the page shown.
    pub fn refresh_selectors(&self) {
        let f = self.selectors.borrow().clone();
        if let Some(f) = f {
            f();
        }
    }
    pub fn go(&self, n: Nav) {
        let f = self.nav.borrow().clone();
        if let Some(f) = f {
            f(n);
        }
    }
    pub fn toast(&self, text: &str, tone: Tone) {
        let f = self.toast.borrow().clone();
        if let Some(f) = f {
            f(text, tone);
        }
    }
    pub fn send(&self, r: Req) {
        self.worker.send(r);
    }
}

struct Shell {
    ctx: Rc<Ctx>,
    rail: gtk::WindowHandle,
    nav_buttons: Vec<(Section, gtk::Button, gtk::Box)>,
    stack: gtk::Stack,
    small_icon: gtk::Image,
    search: gtk::Box,
    page_button: gtk::MenuButton,
    page_label: gtk::Label,
    menu_button: gtk::MenuButton,
    section: Cell<Section>,
    overview: Rc<overview::Overview>,
    traces: Rc<traces::Explorer>,
    settings: Rc<settings::Settings>,
    data: Rc<curation::Data>,
    first_use: Rc<first_use::FirstUse>,
    futures: Vec<(Section, Rc<future::Future>)>,
    toast_box: gtk::Box,
    toast_label: gtk::Label,
    toast_serial: Cell<u64>,
}

/// The app icon (the stopwatch of the system's icon family). `half`: half a pixel to the right, in a place one pixel
/// wider (the rail is 65 px and the icon 36: its centre falls between two pixels).
pub fn app_icon(px: i32, half: bool) -> gtk::Image {
    let show = move |img: &gtk::Image| {
        let scale = img.scale_factor().max(1);
        // (on a doubled screen that centre is a whole pixel of it)
        let half = half && scale == 1;
        img.set_pixel_size(px + i32::from(half));
        if half {
            img.add_css_class("half");
        } else {
            img.remove_css_class("half");
        }
        let px = px * scale;
        let png = include_bytes!("../../../../assets/marca/icone-kalango-train.png");
        if let Some(t) = widgets::scaled_texture(png, px, half) {
            img.set_paintable(Some(&t));
        }
    };
    let img = gtk::Image::new();
    show(&img);
    img.connect_scale_factor_notify(show);
    img
}

pub fn build(app: &gtk::Application, data_dir: PathBuf) {
    let display = gtk::gdk::Display::default().expect("display");
    // pixel comparisons against the design (scripts/capturar.py): text laid out the way the design tool draws it,
    // with no hinting and glyphs at their exact (sub-pixel) positions, and no animation half way through a capture.
    // Set here, not only in settings.ini, so the capture does not depend on which settings GTK happens to read.
    if std::env::var_os("KALANGO_TRAIN_CAPTURA").is_some() {
        if let Some(settings) = gtk::Settings::default() {
            settings.set_gtk_enable_animations(false);
            settings.set_gtk_hint_font_metrics(false);
            settings.set_gtk_xft_hinting(1);
            settings.set_gtk_xft_hintstyle(Some("hintnone"));
            settings.set_gtk_xft_antialias(1);
            settings.set_gtk_xft_rgba(Some("none"));
            settings.set_gtk_xft_dpi(96 * 1024);
        }
    }
    let provider = gtk::CssProvider::new();
    // captures only: `KALANGO_TRAIN_CSS_EXTRA`, a measurement aid to try a spacing without rebuilding. The real app
    // does not read it.
    let extra = if std::env::var_os("KALANGO_TRAIN_CAPTURA").is_some() {
        std::env::var("KALANGO_TRAIN_CSS_EXTRA").unwrap_or_default()
    } else {
        String::new()
    };
    provider.load_from_string(&format!(
        "{}\nflowboxchild {{ padding: 0; }}\n{extra}",
        crate::style::css(crate::style::wants_light())
    ));
    gtk::style_context_add_provider_for_display(
        &display,
        &provider,
        gtk::STYLE_PROVIDER_PRIORITY_USER + 1,
    );

    let (w, h) = std::env::var("KALANGO_TRAIN_TAMANHO")
        .ok()
        .and_then(|s| {
            let (a, b) = s.split_once('x')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .unwrap_or((1280, 800));
    let window = gtk::ApplicationWindow::builder()
        .application(app)
        .title(tr("Kalango Train"))
        .default_width(w)
        .default_height(h)
        .build();
    window.add_css_class("train");
    window.set_icon_name(Some("os.kalango.Train"));
    // a titlebar of nothing: the window keeps the client-side frame (resize edges) and draws its own toolbar
    let no_titlebar = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    no_titlebar.set_visible(false);
    window.set_titlebar(Some(&no_titlebar));

    let (worker, answers) = Worker::start(data_dir.clone());
    let runs = crate::cycle::Paths::for_data(&data_dir);
    let anims = Anims::new(&window);
    let ctx = Rc::new(Ctx {
        window: window.clone(),
        data_dir,
        worker,
        anims,
        layout: Cell::new(Layout::of(w)),
        status: RefCell::new(None),
        proof: RefCell::new(None),
        run: RefCell::new(None),
        model: RefCell::default(),
        composed: RefCell::default(),
        over: gtk::Overlay::new(),
        dialogs: RefCell::new(Vec::new()),
        nav: RefCell::new(None),
        toast: RefCell::new(None),
        selectors: RefCell::new(None),
        models: RefCell::new(None),
    });

    // rail
    let rail = vbox(4);
    rail.add_css_class("rail");
    rail.set_size_request(64, -1);
    rail.set_hexpand(false);
    let big_icon = app_icon(36, true);
    big_icon.set_halign(gtk::Align::Center);
    rail.append(&big_icon);
    let div = hbox(0);
    div.add_css_class("divider");
    div.set_halign(gtk::Align::Center);
    rail.append(&div);
    let mut nav_buttons = Vec::new();
    let mk_nav = |s: Section| {
        let b = gtk::Button::new();
        b.add_css_class("nav");
        b.set_tooltip_text(Some(s.title()));
        b.set_halign(gtk::Align::Center);
        let ov = gtk::Overlay::new();
        let ic = icon(s.icon(), 24, &[]);
        ic.set_size_request(44, 40);
        ov.set_child(Some(&ic));
        let marker = hbox(0);
        marker.add_css_class("nav-marker");
        marker.set_halign(gtk::Align::Start);
        marker.set_valign(gtk::Align::Center);
        marker.set_visible(false);
        ov.add_overlay(&marker);
        b.set_child(Some(&ov));
        b.update_property(&[gtk::accessible::Property::Label(s.title())]);
        (s, b, marker)
    };
    for s in Section::RAIL {
        let t = mk_nav(s);
        rail.append(&t.1);
        nav_buttons.push(t);
    }
    let gap = vbox(0);
    gap.set_vexpand(true);
    rail.append(&gap);
    let t = mk_nav(Section::Settings);
    rail.append(&t.1);
    nav_buttons.push(t);
    let rail_handle = gtk::WindowHandle::new();
    rail_handle.set_child(Some(&rail));

    // toolbar
    let toolbar = hbox(5);
    toolbar.add_css_class("toolbar");
    let small_icon = app_icon(24, false);
    // (shown in the narrow window only: 10 px to the name, as the design)
    small_icon.set_margin_end(1);
    toolbar.append(&small_icon);
    toolbar.append(&label(tr("Kalango Train"), &["app-title"]));
    toolbar.append(&widgets::spacer());
    let search = hbox(8);
    search.add_css_class("searchbox");
    search.set_size_request(320, -1);
    search.set_margin_end(1);
    search.set_hexpand(false);
    search.set_valign(gtk::Align::Center);
    search.append(&icon("spark", 13, &["accent-fg"]));
    let entry = gtk::Entry::new();
    entry.set_placeholder_text(Some(tr("Search or ask the agent…")));
    entry.set_hexpand(true);
    entry.set_tooltip_text(Some(tr(
        "Searches trace names, sessions and metadata. Asking the agent from here comes with KalangoOS.",
    )));
    search.append(&entry);
    let kbd = label("Ctrl K", &["kbd"]);
    kbd.set_valign(gtk::Align::Center);
    search.append(&kbd);
    toolbar.append(&search);
    let page_label = label("", &[]);
    let page_inner = hbox(6);
    page_inner.append(&page_label);
    page_inner.append(&widgets::icon_tight("down", 8, 1.0, &["muted-fg"]));
    let page_button = gtk::MenuButton::new();
    page_button.add_css_class("pagesel");
    page_button.set_child(Some(&page_inner));
    page_button.set_valign(gtk::Align::Center);
    page_button.set_always_show_arrow(false);
    toolbar.append(&page_button);
    let menu_button = gtk::MenuButton::new();
    menu_button.add_css_class("toolbtn");
    menu_button.set_widget_name("menu-paginas");
    menu_button.set_child(Some(&icon("list", 28, &["text2"])));
    menu_button.set_valign(gtk::Align::Center);
    menu_button.set_tooltip_text(Some(tr("Pages of this section")));
    toolbar.append(&menu_button);
    let controls = hbox(6);
    controls.set_valign(gtk::Align::Center);
    for (name, tip) in [
        ("min", tr("Minimize")),
        ("max", tr("Maximize")),
        ("close", tr("Close")),
    ] {
        let b = gtk::Button::new();
        b.add_css_class("winctl");
        b.add_css_class(name);
        let ic = if name == "min" {
            widgets::icon_scaled(name, 16, 8, 1.0, &[])
        } else {
            icon(name, 16, &[])
        };
        b.set_child(Some(&ic));
        b.set_valign(gtk::Align::Center);
        b.set_tooltip_text(Some(tip));
        let win = window.clone();
        b.connect_clicked(move |_| match name {
            "min" => win.minimize(),
            "max" => {
                if win.is_maximized() {
                    win.unmaximize()
                } else {
                    win.maximize()
                }
            }
            _ => win.close(),
        });
        controls.append(&b);
    }
    toolbar.append(&controls);
    let toolbar_handle = gtk::WindowHandle::new();
    toolbar_handle.set_child(Some(&toolbar));

    // pages
    let overview = overview::Overview::new(ctx.clone());
    let traces = traces::Explorer::new(ctx.clone());
    let settings = settings::Settings::new(ctx.clone());
    let data = curation::Data::new(ctx.clone());
    let first_use = first_use::FirstUse::new(ctx.clone());
    let futures: Vec<(Section, Rc<future::Future>)> = [Section::Training, Section::Models, Section::Evals]
        .into_iter()
        .map(|s| (s, future::Future::new(ctx.clone(), s.key())))
        .collect();
    let stack = gtk::Stack::new();
    stack.set_hhomogeneous(false);
    stack.set_vhomogeneous(false);
    stack.set_transition_type(gtk::StackTransitionType::Crossfade);
    stack.set_transition_duration(if crate::motion::reduced() { 90 } else { 180 });
    stack.set_hexpand(true);
    stack.set_vexpand(true);
    stack.add_named(&overview.root, Some(Section::Overview.key()));
    stack.add_named(&traces.root, Some(Section::Traces.key()));
    stack.add_named(&settings.root, Some(Section::Settings.key()));
    stack.add_named(&data.root, Some(Section::Data.key()));
    stack.add_named(&first_use.root, Some("first-use"));
    for (sec, f) in &futures {
        stack.add_named(&f.root, Some(sec.key()));
    }
    let content = vbox(0);
    content.add_css_class("content");
    content.append(&stack);

    let main = vbox(0);
    main.set_hexpand(true);
    main.append(&toolbar_handle);
    main.append(&content);
    let root = hbox(0);
    root.append(&rail_handle);
    root.append(&main);

    // overlay: width watcher, toast
    let over = ctx.over.clone();
    over.set_child(Some(&root));
    let watcher = gtk::DrawingArea::new();
    watcher.set_can_target(false);
    watcher.set_hexpand(true);
    watcher.set_vexpand(true);
    over.add_overlay(&watcher);
    over.set_measure_overlay(&watcher, false);
    let toast_box = hbox(8);
    toast_box.add_css_class("toast");
    toast_box.set_halign(gtk::Align::Center);
    toast_box.set_valign(gtk::Align::End);
    toast_box.set_margin_bottom(16);
    toast_box.set_visible(false);
    let toast_label = widgets::wrapping("", &["t12"]);
    toast_label.set_max_width_chars(60);
    toast_box.append(&toast_label);
    over.add_overlay(&toast_box);
    window.set_child(Some(&exact_text::ExactText::new(&over)));

    let shell = Rc::new(Shell {
        ctx: ctx.clone(),
        rail: rail_handle,
        nav_buttons,
        stack,
        small_icon,
        search,
        page_button,
        page_label,
        menu_button,
        section: Cell::new(Section::Overview),
        overview,
        traces,
        settings,
        data,
        first_use,
        futures,
        toast_box,
        toast_label,
        toast_serial: Cell::new(0),
    });

    // wiring
    {
        let s = Rc::downgrade(&shell);
        *ctx.nav.borrow_mut() = Some(Rc::new(move |n| {
            if let Some(s) = s.upgrade() {
                s.navigate(n);
            }
        }));
        let s = Rc::downgrade(&shell);
        *ctx.toast.borrow_mut() = Some(Rc::new(move |t, tone| {
            if let Some(s) = s.upgrade() {
                s.show_toast(t, tone);
            }
        }));
        let s = Rc::downgrade(&shell);
        *ctx.selectors.borrow_mut() = Some(Rc::new(move || {
            if let Some(s) = s.upgrade() {
                // after the click that changed the page, never inside it (the popover being rebuilt is open)
                glib::idle_add_local_once(move || s.update_selectors());
            }
        }));
    }
    for (sec, b, _) in &shell.nav_buttons {
        let s = Rc::downgrade(&shell);
        let sec = *sec;
        b.connect_clicked(move |_| {
            if let Some(s) = s.upgrade() {
                s.navigate(Nav::Section(sec));
            }
        });
    }
    {
        let s = Rc::downgrade(&shell);
        entry.connect_activate(move |e| {
            if let Some(s) = s.upgrade() {
                s.navigate(Nav::Search(e.text().to_string()));
            }
        });
        let e2 = entry.clone();
        let sc = gtk::ShortcutController::new();
        sc.set_scope(gtk::ShortcutScope::Global);
        sc.add_shortcut(gtk::Shortcut::new(
            gtk::ShortcutTrigger::parse_string("<Control>k"),
            Some(gtk::CallbackAction::new(move |_, _| {
                e2.grab_focus();
                glib::Propagation::Stop
            })),
        ));
        window.add_controller(sc);
    }
    {
        let s = Rc::downgrade(&shell);
        watcher.connect_resize(move |_, width, _| {
            if let Some(s) = s.upgrade() {
                let l = Layout::of(width);
                if l != s.ctx.layout.get() {
                    let s2 = s.clone();
                    glib::idle_add_local_once(move || s2.apply_layout(l));
                }
            }
        });
    }
    {
        let s = Rc::downgrade(&shell);
        glib::spawn_future_local(async move {
            while let Ok(r) = answers.recv().await {
                let Some(s) = s.upgrade() else { break };
                s.dispatch(r);
            }
        });
    }
    {
        let s = Rc::downgrade(&shell);
        glib::timeout_add_seconds_local(2, move || {
            let Some(s) = s.upgrade() else {
                return glib::ControlFlow::Break;
            };
            if s.ctx.window.is_visible() {
                s.ctx.send(Req::Overview);
                if s.section.get() == Section::Traces {
                    s.traces.poll();
                }
                if s.section.get() == Section::Data {
                    s.data.refresh();
                }
            }
            glib::ControlFlow::Continue
        });
    }

    if std::env::var_os("KALANGO_TRAIN_DEBUG_WIDTH").is_some() {
        let win = window.clone();
        glib::timeout_add_seconds_local_once(4, move || {
            let threshold: i32 = std::env::var("KALANGO_TRAIN_DEBUG_WIDTH")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v| *v > 1)
                .unwrap_or(440);
            fn walk(w: &gtk::Widget, depth: usize, threshold: i32) {
                let (min, nat, _, _) = w.measure(gtk::Orientation::Horizontal, -1);
                if min > threshold {
                    eprintln!(
                        "{:depth$}{} {:?} min={min} nat={nat} vis={}",
                        "",
                        w.type_().name(),
                        w.css_classes(),
                        w.is_visible(),
                        depth = depth * 2
                    );
                }
                let mut c = w.first_child();
                while let Some(ch) = c {
                    if ch.is_visible() {
                        walk(&ch, depth + 1, threshold);
                    }
                    c = ch.next_sibling();
                }
            }
            eprintln!("window {}x{}", win.width(), win.height());
            walk(win.upcast_ref(), 0, threshold);
        });
    }
    shell.apply_layout(ctx.layout.get());
    let start = match std::env::var("KALANGO_TRAIN_PAGINA").ok().as_deref() {
        Some("rastros") => Nav::Section(Section::Traces),
        Some("ajustes") => Nav::Section(Section::Settings),
        Some(p) if p.starts_with("ajustes:") => Nav::Page(Section::Settings, settings::page_key(&p[8..])),
        Some("primeiro-uso") => Nav::FirstUse,
        Some(p) if p.starts_with("treino:") || p.starts_with("modelos:") || p.starts_with("avaliacoes:") => {
            let (sec, key) = p.split_once(':').unwrap_or_default();
            let section = match sec {
                "treino" => Section::Training,
                "modelos" => Section::Models,
                _ => Section::Evals,
            };
            let key = shell
                .future(section)
                .and_then(|f| f.pages().iter().find(|x| x.key == key).map(|x| x.key));
            Nav::Page(section, key)
        }
        Some("dados") => Nav::Section(Section::Data),
        Some(p) if p.starts_with("dados:") => {
            Nav::Data(crate::vm_curation::DataView::from_key(&p[6..]))
        }
        Some("sessoes") => Nav::Traces(traces::View::Sessions),
        Some("geracoes") => Nav::Traces(traces::View::Generations),
        Some("pontuacoes") => Nav::Traces(traces::View::Scores),
        Some(p) if p.starts_with("sessao:") => Nav::Session(p[7..].to_owned()),
        Some(p) if p.starts_with("rastro:") => Nav::OpenTrace(p[7..].to_owned()),
        Some(p) if p.starts_with("rastros:") => {
            shell.traces.select_trace(&p[8..]);
            Nav::Section(Section::Traces)
        }
        Some(p) if p.starts_with("busca:") => Nav::Search(p[6..].to_owned()),
        _ => Nav::Section(Section::Overview),
    };
    shell.navigate(start);
    ctx.send(Req::Overview);
    ctx.send(Req::FilterOptions);
    // the callbacks hold the shell weakly: the window keeps it alive for as long as it is open
    let keep = shell.clone();
    if let Err(e) = crate::queue::restore(&ctx.data_dir) {
        ctx.toast(&e, Tone::Error);
    }
    // a switch of the agent's model cut in the middle (a power cut, a kill) is put right before anything else, and said
    let (c, p) = (Rc::downgrade(&ctx), crate::cycle::Paths::for_data(&ctx.data_dir));
    let tell = move |r: Result<Option<String>, String>| {
        let Some(ctx) = c.upgrade() else { return };
        match r {
            Ok(None) => {}
            Ok(Some(m)) => {
                ctx.toast(&m, Tone::Warn);
                let again = ctx.models.borrow().clone();
                if let Some(f) = again {
                    f();
                }
            }
            Err(e) => ctx.toast(&e, Tone::Error),
        }
    };
    let dir = ctx.data_dir.clone();
    settings::background(move || (crate::cycle::recover(&p), p), move |(r, p)| {
        let whole = matches!(r, Ok(None));
        tell(r);
        // then, with time: the active model's bytes, and what a killed window left behind
        settings::background(
            move || {
                let settled = crate::places::settle(&dir, false);
                let active = if whole { crate::cycle::check_active(&p) } else { Ok(None) };
                match (active, settled) {
                    (Ok(None), Err(e)) => Err(e),
                    (a, _) => a,
                }
            },
            tell,
        );
    });
    // the queue trains wherever the person is in the window: its ends are told there
    let c = Rc::downgrade(&ctx);
    glib::timeout_add_local(std::time::Duration::from_secs(1), move || {
        let Some(ctx) = c.upgrade() else { return glib::ControlFlow::Break };
        for end in crate::queue::take_ended() {
            match end {
                Ok(m) => ctx.toast(&m, Tone::Ok),
                Err(e) => ctx.toast(&e, Tone::Error),
            }
        }
        glib::ControlFlow::Continue
    });
    let sure = Rc::new(Cell::new(false));
    window.connect_close_request(move |w| {
        let running = crate::cycle::under_way();
        if !sure.get() && (!running.is_empty() || crate::queue::busy()) {
            let mut facts = vec![(tr("Under way"), if running.is_empty() { tr("nothing").to_owned() } else { running.join(" · ") })];
            let waiting = crate::queue::waiting().len();
            if waiting > 0 {
                facts.push((tr("In the queue"), waiting.to_string()));
            }
            let (w, sure, ctx) = (w.downgrade(), sure.clone(), keep.ctx.clone());
            dialog::confirm(
                &keep.ctx,
                tr("Close with work under way?"),
                tr("Everything under way ends with the window, and a training that ends like this leaves no model. The trainings in the queue stay in it and ask for your consent again."),
                &facts,
                tr("Close anyway"),
                widgets::Kind::Danger,
                move || {
                    ctx.toast(tr("Closing: what was running is ending…"), Tone::Neutral);
                    let (w, sure) = (w.clone(), sure.clone());
                    settings::background(
                        || crate::cycle::stop_everything(std::time::Duration::from_secs(15)),
                        move |()| {
                            sure.set(true);
                            if let Some(w) = w.upgrade() {
                                w.close();
                            }
                        },
                    );
                },
            );
            return glib::Propagation::Stop;
        }
        glib::Propagation::Proceed
    });
    crate::capture::schedule(&window);
    window.present();
    let s = Rc::downgrade(&shell);
    let dir = shell.ctx.data_dir.clone();
    glib::spawn_future_local(async move {
        let said = gtk::gio::spawn_blocking(move || crate::cycle::finish_old_runs(&dir, &runs)).await.unwrap_or_default();
        if let (Some(s), false) = (s.upgrade(), said.is_empty()) {
            s.ctx.toast(&said.join("\n"), Tone::Error);
        }
    });
}

impl Shell {
    fn future(&self, s: Section) -> Option<Rc<future::Future>> {
        self.futures
            .iter()
            .find(|(x, _)| *x == s)
            .map(|(_, f)| f.clone())
    }

    fn navigate(self: &Rc<Self>, n: Nav) {
        let sec = match &n {
            Nav::Section(s) => *s,
            Nav::Data(_) => Section::Data,
            Nav::FirstUse => Section::Overview,
            Nav::Page(s, _) => *s,
            _ => Section::Traces,
        };
        self.section.set(sec);
        self.stack.set_visible_child_name(if n == Nav::FirstUse {
            "first-use"
        } else {
            sec.key()
        });
        match n {
            Nav::Section(Section::Overview) => self.ctx.send(Req::Overview),
            Nav::Section(Section::Traces) => self.traces.show(None),
            Nav::Section(Section::Settings) => self.settings.show(None),
            Nav::Section(Section::Data) => self.data.show(None),
            Nav::Data(v) => self.data.show(v),
            Nav::FirstUse => self.ctx.send(Req::Overview),
            Nav::Page(Section::Settings, k) => self.settings.show(k),
            Nav::Page(s, k) => {
                if let Some(f) = self.future(s) {
                    f.show(k);
                }
            }
            Nav::Section(s) => {
                if let Some(f) = self.future(s) {
                    f.show(None);
                }
            }
            Nav::Traces(v) => self.traces.show(Some(v)),
            Nav::OpenTrace(id) => self.traces.open(&id),
            Nav::Search(text) => self.traces.search(&text),
            Nav::Session(id) => self.traces.open_session(&id),
            Nav::Tainted => self.traces.show_tainted(),
        }
        self.ctx.refresh_selectors();
    }

    /// The section the design files the page under: the consents' audit trail is part of Ajustes and the prompts
    /// are read next to the traces, though both live in the data pages.
    fn shown_section(&self) -> Section {
        match (self.section.get(), self.data.view()) {
            (Section::Data, crate::vm_curation::DataView::Consents) => Section::Settings,
            (Section::Data, crate::vm_curation::DataView::Prompts) => Section::Traces,
            (s, _) => s,
        }
    }

    /// The narrow page selector names the section, as the design does.
    fn page_name(&self) -> String {
        self.shown_section().short_title().to_owned()
    }

    fn mark_rail(&self) {
        let sec = self.shown_section();
        for (s, b, marker) in &self.nav_buttons {
            let on = *s == sec;
            if on {
                b.add_css_class("selected");
            } else {
                b.remove_css_class("selected");
            }
            marker.set_visible(on);
        }
    }

    /// "Gerar candidatos" in the Dados menus: an action, not a page (the curation run that fills the approval queue).
    fn generate_item(&self, pop: &gtk::Popover) -> gtk::Button {
        let b = gtk::Button::with_label(tr("Generate candidates"));
        b.add_css_class("menuitem");
        b.set_widget_name("queue-generate");
        b.set_tooltip_text(Some(tr(
            "Reads the recorded traces, cleans personal data and puts new candidates here. Nothing is approved.",
        )));
        if let Some(l) = b.child().and_downcast::<gtk::Label>() {
            l.set_xalign(0.0);
        }
        let data = self.data.clone();
        let pop = pop.clone();
        b.connect_clicked(move |_| {
            pop.popdown();
            data.generate_candidates();
        });
        b
    }

    /// "Aprovar em lote…" in the Dados menus: the sheet of the batch, on the queue's page.
    fn batch_item(&self, pop: &gtk::Popover) -> gtk::Button {
        let b = gtk::Button::with_label(tr("Approve in a batch…"));
        b.add_css_class("menuitem");
        b.set_widget_name("queue-batch");
        b.set_tooltip_text(Some(tr("For an explicit filter, after you review a sample of it. Never outside content.")));
        if let Some(l) = b.child().and_downcast::<gtk::Label>() {
            l.set_xalign(0.0);
        }
        let data = self.data.clone();
        let pop = pop.clone();
        b.connect_clicked(move |_| {
            pop.popdown();
            data.batch_approval();
        });
        b
    }

    /// The narrow page selector and the toolbar menu (pages of the Rastros section).
    fn update_selectors(self: &Rc<Self>) {
        self.mark_rail();
        self.page_label.set_text(&self.page_name());
        let pop = gtk::Popover::new();
        let col = vbox(2);
        let item = |text: &str, on: bool, nav: Nav, pop: &gtk::Popover, me: &Rc<Shell>| {
            let b = gtk::Button::with_label(text);
            b.add_css_class("menuitem");
            if on {
                b.add_css_class("on");
            }
            if let Some(l) = b.child().and_downcast::<gtk::Label>() {
                l.set_xalign(0.0);
            }
            let s = Rc::downgrade(me);
            let pop = pop.clone();
            b.connect_clicked(move |_| {
                pop.popdown();
                if let Some(s) = s.upgrade() {
                    s.navigate(nav.clone());
                }
            });
            b
        };
        let current = self.section.get();
        let view = self.traces.view();
        for s in Section::RAIL.iter().chain([Section::Settings].iter()) {
            col.append(&item(
                s.title(),
                *s == current && *s != Section::Traces,
                Nav::Section(*s),
                &pop,
                self,
            ));
            if let Some(f) = self.future(*s) {
                for p in f.pages() {
                    let b = item(
                        p.title,
                        current == *s && f.key() == p.key,
                        Nav::Page(*s, Some(p.key)),
                        &pop,
                        self,
                    );
                    b.set_margin_start(12);
                    col.append(&b);
                }
            }
            if *s == Section::Settings {
                for (key, title) in settings::pages() {
                    let b = item(
                        title,
                        current == Section::Settings && self.settings.page() == key,
                        Nav::Page(Section::Settings, key),
                        &pop,
                        self,
                    );
                    b.set_margin_start(12);
                    col.append(&b);
                }
            }
            if *s == Section::Data {
                for v in crate::vm_curation::DataView::ALL {
                    let b = item(
                        v.title(),
                        current == Section::Data && self.data.view() == v,
                        Nav::Data(Some(v)),
                        &pop,
                        self,
                    );
                    b.set_margin_start(12);
                    col.append(&b);
                }
                for g in [self.generate_item(&pop), self.batch_item(&pop)] {
                    g.set_margin_start(12);
                    col.append(&g);
                }
            }
            if *s == Section::Traces {
                for v in traces::View::MENU {
                    let b = item(
                        v.title(),
                        current == Section::Traces && view.menu_group() == v,
                        Nav::Traces(v),
                        &pop,
                        self,
                    );
                    b.set_margin_start(12);
                    col.append(&b);
                }
            }
        }
        pop.set_child(Some(&exact_text::ExactText::new(&col)));
        self.page_button.set_popover(Some(&pop));

        let pop2 = gtk::Popover::new();
        let col2 = vbox(2);
        if current == Section::Data {
            col2.append(&label(tr("Data and curation"), &["menu-section"]));
            for v in crate::vm_curation::DataView::ALL {
                col2.append(&item(
                    v.title(),
                    self.data.view() == v,
                    Nav::Data(Some(v)),
                    &pop2,
                    self,
                ));
            }
            col2.append(&self.generate_item(&pop2));
            col2.append(&self.batch_item(&pop2));
        } else if current == Section::Settings {
            col2.append(&label(current.title(), &["menu-section"]));
            for (key, title) in settings::pages() {
                col2.append(&item(
                    title,
                    self.settings.page() == key,
                    Nav::Page(Section::Settings, key),
                    &pop2,
                    self,
                ));
            }
            col2.append(&item(
                tr("Consents"),
                false,
                Nav::Data(Some(crate::vm_curation::DataView::Consents)),
                &pop2,
                self,
            ));
        } else if let Some(f) = self.future(current) {
            col2.append(&label(current.title(), &["menu-section"]));
            for p in f.pages() {
                col2.append(&item(
                    p.title,
                    f.key() == p.key,
                    Nav::Page(current, Some(p.key)),
                    &pop2,
                    self,
                ));
            }
        } else {
            col2.append(&label(tr("Traces"), &["menu-section"]));
            for v in traces::View::MENU {
                col2.append(&item(
                    v.title(),
                    current == Section::Traces && view.menu_group() == v,
                    Nav::Traces(v),
                    &pop2,
                    self,
                ));
            }
        }
        pop2.set_child(Some(&exact_text::ExactText::new(&col2)));
        self.menu_button.set_popover(Some(&pop2));
    }

    fn apply_layout(self: &Rc<Self>, l: Layout) {
        self.ctx.layout.set(l);
        let narrow = l == Layout::Narrow;
        if narrow {
            self.ctx.window.add_css_class("narrow-window");
        } else {
            self.ctx.window.remove_css_class("narrow-window");
        }
        self.rail.set_visible(!narrow);
        self.small_icon.set_visible(narrow);
        self.page_button.set_visible(narrow);
        self.search.set_visible(!narrow);
        self.menu_button.set_visible(!narrow);
        self.search
            .set_size_request(if l == Layout::Wide { 320 } else { 220 }, -1);
        self.overview.apply_layout(l);
        self.traces.apply_layout(l);
        self.settings.apply_layout(l);
        self.data.apply_layout(l);
        self.first_use.apply_layout(l);
        for (_, f) in &self.futures {
            f.apply_layout();
        }
    }

    fn dispatch(self: &Rc<Self>, r: Resp) {
        match r {
            Resp::Overview(ov, status, cycle) => {
                *self.ctx.status.borrow_mut() = Some(status.clone());
                self.traces.set_overview(ov.as_ref().as_ref().ok());
                self.traces.set_status(&status);
                self.settings.set_status(&status);
                self.settings.set_data(&ov);
                self.first_use.set_status(&status);
                if let Ok(o) = ov.as_ref() {
                    self.first_use.set_retention(o.retention.max_age_days);
                }
                self.overview.update(*ov, status, *cycle);
            }
            Resp::Curation(a) => self.data.update(a),
            Resp::DatasetDetail(a) => self.data.set_detail(*a),
            Resp::Rules(r) => self.data.set_rules(*r),
            other => self.traces.dispatch(other),
        }
    }

    fn show_toast(self: &Rc<Self>, text: &str, tone: Tone) {
        self.toast_label.set_text(text);
        for t in ["ok-fg", "warn-fg", "error-fg", "info-fg"] {
            self.toast_label.remove_css_class(t);
        }
        if tone == Tone::Error {
            self.toast_label.add_css_class("error-fg");
        }
        let serial = self.toast_serial.get() + 1;
        self.toast_serial.set(serial);
        self.toast_box.set_visible(true);
        let b = self.toast_box.clone();
        // "Toast: entra por baixo (mola/rápida) e sai por fade"
        self.ctx
            .anims
            .spring(0.0, 1.0, crate::motion::FAST, move |p| {
                b.set_margin_bottom((16.0 * p).round().max(0.0) as i32);
                b.set_opacity(p.clamp(0.0, 1.0));
            });
        let s = Rc::downgrade(self);
        let secs = if tone == Tone::Error { 8 } else { 5 };
        glib::timeout_add_seconds_local_once(secs, move || {
            let Some(s) = s.upgrade() else { return };
            if s.toast_serial.get() != serial {
                return;
            }
            let b = s.toast_box.clone();
            let mut t = 0.0;
            s.ctx.anims.add(move |dt| {
                t += dt * 1000.0;
                let p = (t / crate::motion::REDUCED_MS).min(1.0);
                b.set_opacity(1.0 - p);
                if p >= 1.0 {
                    b.set_visible(false);
                }
                p < 1.0
            });
        });
    }
}
