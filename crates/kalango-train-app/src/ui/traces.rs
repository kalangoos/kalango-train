//! Rastros: the trace explorer over the real store (read-only). The table with its filters and full-text search, the
//! opened trace (compact list · call tree with the cascade and the observation card · inspector), sessions,
//! generations with the latency chart, and scores. Wide, medium (inspector in a drawer) and narrow (list → detail);
//! loading (skeleton), empty, filter-without-result, error and late-ingestion states.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::rc::Rc;

use gtk::glib;
use gtk::prelude::*;
use train_core::time::{NS_PER_DAY, NS_PER_SEC};
use train_core::{Session, SpanId};
use train_store::{Cursor, RunState};

use super::widgets::{
    self, button, card, chip, clear, ellipsized, hbox, icon, label, segmented, vbox, Banner, Kind,
};
use super::{Ctx, Layout, Nav, Section};
use crate::daemon::{DaemonState, Status};
use crate::data::{self, Detail, GenRow, ListItem, ScoreSeries, TracePage};
use crate::i18n::{tr, trf};
use crate::vm::{self, Chip, ContentView, Filters, Period, TaintFilter, Tone};
use crate::worker::{Answer, ReadError, Req, Resp};

/// The pages of the Rastros section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Table,
    Detail,
    Sessions,
    Generations,
    Scores,
}

impl View {
    pub const MENU: [View; 4] = [View::Table, View::Sessions, View::Generations, View::Scores];
    pub fn title(self) -> &'static str {
        match self {
            View::Table | View::Detail => tr("Traces"),
            View::Sessions => tr("Sessions"),
            View::Generations => tr("Generations"),
            View::Scores => tr("Scores"),
        }
    }
    pub fn menu_group(self) -> View {
        match self {
            View::Detail => View::Table,
            v => v,
        }
    }
    fn key(self) -> &'static str {
        match self {
            View::Table => "table",
            View::Detail => "detail",
            View::Sessions => "sessions",
            View::Generations => "generations",
            View::Scores => "scores",
        }
    }
}

/// A column of the table: title and width (`None` = takes the rest).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Col {
    Time,
    Name,
    Session,
    Model,
    Duration,
    Tokens,
    Scores,
    Provenance,
    Approval,
}

impl Col {
    fn title(self, narrow: bool) -> &'static str {
        match self {
            Col::Time => tr("Time"),
            Col::Name => tr("Name"),
            Col::Session => tr("Session"),
            Col::Model => tr("Model"),
            Col::Duration => tr("Dur."),
            Col::Tokens => tr("Tokens"),
            Col::Scores => tr("Scores"),
            Col::Provenance if narrow => tr("Prov."),
            Col::Provenance => tr("Provenance"),
            Col::Approval => tr("Approval"),
        }
    }
    /// `dated`: some row of the page is from another day and shows its date (`26/11 12:40`) besides the time.
    fn width(self, narrow: bool, dated: bool) -> Option<i32> {
        match self {
            // the design's 64 px (60 in narrow) hold today's `14:32:08`; a date needs 12 px more
            Col::Time => {
                let today = if narrow { 60 } else { 64 };
                Some(if dated { today + 12 } else { today })
            }
            Col::Name => None,
            Col::Session => Some(56),
            Col::Model => Some(92),
            Col::Duration => Some(50),
            Col::Tokens => Some(56),
            Col::Scores => Some(100),
            Col::Provenance => Some(90),
            Col::Approval => Some(80),
        }
    }
}

fn columns(l: Layout) -> &'static [Col] {
    match l {
        Layout::Wide => &[
            Col::Time,
            Col::Name,
            Col::Session,
            Col::Model,
            Col::Duration,
            Col::Tokens,
            Col::Scores,
            Col::Provenance,
            Col::Approval,
        ],
        Layout::Medium => &[
            Col::Time,
            Col::Name,
            Col::Model,
            Col::Duration,
            Col::Tokens,
            Col::Provenance,
        ],
        Layout::Narrow => &[Col::Time, Col::Name, Col::Provenance],
    }
}

pub(super) fn panel(title: &str) -> (gtk::Box, gtk::Box, gtk::Box) {
    let p = vbox(0);
    p.add_css_class("panel");
    let header = hbox(8);
    header.add_css_class("panel-header");
    header.append(&label(title, &["panel-title"]));
    p.append(&header);
    let body = vbox(10);
    body.set_vexpand(true);
    p.append(&body);
    (p, header, body)
}

pub(super) fn scrolled(child: &impl IsA<gtk::Widget>) -> gtk::ScrolledWindow {
    let s = gtk::ScrolledWindow::new();
    s.set_hscrollbar_policy(gtk::PolicyType::Never);
    s.set_vexpand(true);
    s.set_child(Some(child));
    s
}

pub(super) fn plain_list() -> gtk::ListBox {
    let l = gtk::ListBox::new();
    l.add_css_class("plain");
    l.set_selection_mode(gtk::SelectionMode::Single);
    l.set_activate_on_single_click(true);
    l
}

fn chip_toggle(text: &str) -> gtk::ToggleButton {
    let b = gtk::ToggleButton::with_label(text);
    b.add_css_class("chip");
    b.set_valign(gtk::Align::Center);
    b
}

/// The file (beside the store) with the count of dropped traces the person already saw: a new window warns only about
/// newer drops. (`descartes-vistos`, the older file, counted spans.)
fn seen_drops_path(data_dir: &std::path::Path) -> std::path::PathBuf {
    data_dir.join("rastros-descartados-vistos")
}

fn read_seen_drops(data_dir: &std::path::Path) -> Option<i64> {
    std::fs::read_to_string(seen_drops_path(data_dir))
        .ok()?
        .trim()
        .parse()
        .ok()
}

fn write_seen_drops(data_dir: &std::path::Path, n: i64) {
    // best effort: without it the warning only comes back in the next window
    let _ = std::fs::write(seen_drops_path(data_dir), n.to_string());
}

/// `KALANGO_TRAIN_ATRASO_LISTA_MS`: how long each request for the list waits before it goes to the reader (a slow
/// disk on purpose, for the loading screen's capture). Unset: no wait.
fn list_delay() -> Option<std::time::Duration> {
    std::env::var("KALANGO_TRAIN_ATRASO_LISTA_MS")
        .ok()?
        .parse()
        .ok()
        .map(std::time::Duration::from_millis)
}

/// The list's loading state: nine pairs of bars (a full line and a 220 px one) where the rows will be, 12 px from
/// the panel's sides, 8 px under its filters.
fn list_skeleton() -> (gtk::Box, Vec<gtk::Widget>) {
    let b = vbox(26);
    b.set_margin_top(8);
    b.set_margin_start(12);
    b.set_margin_end(12);
    let mut blocks = Vec::new();
    for _ in 0..9 {
        let r = vbox(6);
        let a = hbox(0);
        a.add_css_class("skeleton");
        a.set_size_request(-1, 12);
        a.set_hexpand(true);
        let c = hbox(0);
        c.add_css_class("skeleton");
        c.set_size_request(220, 9);
        c.set_halign(gtk::Align::Start);
        r.append(&a);
        r.append(&c);
        blocks.push(a.upcast());
        blocks.push(c.upcast());
        b.append(&r);
    }
    (b, blocks)
}

pub struct Explorer {
    pub root: gtk::Stack,
    ctx: Rc<Ctx>,
    view: Cell<View>,
    filters: RefCell<Filters>,
    gen: Cell<u64>,
    detail_gen: Cell<u64>,
    items: RefCell<Vec<ListItem>>,
    next: RefCell<Option<Cursor>>,
    loaded_once: Cell<bool>,
    selected: RefCell<Option<String>>,
    detail: RefCell<Option<Detail>>,
    sel_obs: Cell<Option<SpanId>>,
    collapsed: RefCell<HashSet<SpanId>>,
    expanded_content: Cell<bool>,
    /// The observation card shows the content as stored ("Bruto") instead of cleaned ("Limpo").
    raw_view: Cell<bool>,
    playhead: Rc<Cell<f64>>,
    status: RefCell<Option<Status>>,
    dropped: Cell<Option<i64>>,
    dropped_seen: Cell<Option<i64>>,
    dropped_today: Cell<i64>,
    /// Traces in the store (the overview's total): the count beside the filters, known before the list loads.
    total: Cell<Option<i64>>,
    shimmer_alive: Rc<Cell<bool>>,
    // table
    table_banner: Banner,
    seg: Vec<gtk::ToggleButton>,
    chip_today: gtk::ToggleButton,
    chip_local: gtk::ToggleButton,
    chip_score: gtk::ToggleButton,
    search_entry: gtk::Entry,
    options: RefCell<(Vec<String>, Vec<String>)>,
    more_box: gtk::Box,
    filter_line: gtk::Box,
    count: gtk::Label,
    table_state: gtk::Stack,
    thead: gtk::Box,
    list: gtk::ListBox,
    load_more: gtk::Button,
    skeleton_box: gtk::Box,
    empty_box: gtk::Box,
    error_banner: Banner,
    table_inspector: gtk::Box,
    // detail
    compact_panel: gtk::Box,
    compact: gtk::ListBox,
    compact_count: gtk::Label,
    d_title: gtk::Label,
    d_sub: gtk::Label,
    d_chip: gtk::Box,
    d_drawer_toggle: gtk::Button,
    d_candidate: gtk::Button,
    d_state: gtk::Stack,
    d_progress: Banner,
    tree_rows: gtk::Box,
    tree_bars: RefCell<Vec<gtk::DrawingArea>>,
    obs_card: gtk::Box,
    scores_box: gtk::Box,
    detail_inspector: gtk::Box,
    drawer: gtk::Box,
    drawer_scrim: gtk::Box,
    drawer_pos: Rc<Cell<f64>>,
    drawer_overlay: gtk::Overlay,
    // sessions
    sessions: RefCell<Vec<Session>>,
    sess_list: gtk::ListBox,
    sess_list_panel: gtk::Box,
    sess_panel: gtk::Box,
    sess_title: gtk::Label,
    sess_sub: gtk::Label,
    sess_open: gtk::Box,
    sess_rows: gtk::Box,
    sess_selected: RefCell<Option<String>>,
    // generations
    gen_period: Cell<bool>,
    gen_rows: gtk::Box,
    gen_head: gtk::Box,
    gen_data: RefCell<Vec<GenRow>>,
    latency: Rc<RefCell<Vec<Option<f64>>>>,
    latency_area: gtk::DrawingArea,
    latency_title: gtk::Label,
    // scores: the cards (260 px, 400 in the narrow window), the width of their bars and whether there is none
    scores: widgets::Packed,
    score_bars_width: Rc<Cell<i32>>,
    scores_empty: Cell<bool>,
}

impl Explorer {
    pub fn new(ctx: Rc<Ctx>) -> Rc<Self> {
        let root = gtk::Stack::new();
        // hidden pages must not impose their size on the one shown (narrow windows)
        root.set_hhomogeneous(false);
        root.set_vhomogeneous(false);
        root.set_transition_type(gtk::StackTransitionType::Crossfade);
        root.set_transition_duration(if crate::motion::reduced() { 90 } else { 180 });

        // ---- table view
        let (tpanel, theader, tbody) = panel(tr("Traces"));
        tpanel.set_hexpand(true);
        let sub = ellipsized(
            tr("every run of the agent, with its call tree"),
            &["muted", "t12"],
        );
        theader.append(&sub);
        let me_cell: Rc<RefCell<Option<std::rc::Weak<Explorer>>>> = Rc::new(RefCell::new(None));
        let mc = me_cell.clone();
        let (segbox, seg) = segmented(
            &[tr("All"), tr("Candidates"), tr("Contaminated")],
            move |i| {
                if let Some(me) = mc.borrow().as_ref().and_then(|w| w.upgrade()) {
                    me.on_segment(i);
                }
            },
        );
        // the design's three equal tabs in 300 px (96 each): the labels share the width, tighter than other tabs
        segbox.set_size_request(300, -1);
        segbox.set_homogeneous(true);
        segbox.add_css_class("trace-segment");
        seg[1].set_tooltip_text(Some(tr("Traces with an item waiting in the approval queue")));
        theader.append(&segbox);
        tbody.add_css_class("panel-body");

        let table_banner = Banner::new(Tone::Warn, "alert", "", "");
        table_banner.root.set_visible(false);
        tbody.append(&table_banner.root);

        let filter_line = hbox(6);
        let part_a = hbox(6);
        let sbox = hbox(6);
        sbox.add_css_class("filterbox");
        sbox.add_css_class("trace-search");
        sbox.set_valign(gtk::Align::Center);
        // the design's 180 px box, in every width: the chips follow it instead of being pushed to the end
        sbox.set_hexpand(false);
        sbox.append(&icon("search", 10, &["muted-fg"]));
        let search_entry = gtk::Entry::new();
        // the name the capture script clicks (`scripts/telas.json`: the filter without result is typed, as a person
        // would, over the list already open)
        search_entry.set_widget_name("rastros-busca");
        search_entry.set_placeholder_text(Some(tr("Search name, session, text")));
        search_entry.set_hexpand(true);
        // the box's CSS width (180 px with its padding) decides, not the entry's default text width
        search_entry.set_width_chars(1);
        search_entry.set_max_width_chars(1);
        sbox.append(&search_entry);
        part_a.append(&sbox);
        // the list opens on today's traces (the chip on); clearing the filters widens it to every day
        let chip_today = chip_toggle(tr("today"));
        chip_today.set_active(true);
        // (names for the capture script, `scripts/telas.json`)
        chip_today.set_widget_name("rastros-hoje");
        let chip_local = chip_toggle(tr("Local"));
        chip_local.set_widget_name("rastros-local");
        chip_local.set_tooltip_text(Some(tr("Only traces without outside content")));
        let chip_score = chip_toggle(tr("with a score"));
        part_a.append(&chip_today);
        part_a.append(&chip_local);
        part_a.append(&chip_score);
        let part_b = hbox(6);
        part_b.set_hexpand(true);
        let more = gtk::MenuButton::new();
        more.set_widget_name("rastros-mais");
        more.set_child(Some(&label(tr("More filters"), &[])));
        more.add_css_class("btnflat");
        more.add_css_class("more-filters");
        let more_box = vbox(8);
        let pop = gtk::Popover::new();
        pop.set_child(Some(&super::exact_text::ExactText::new(&more_box)));
        more.set_popover(Some(&pop));
        part_b.append(&more);
        part_b.append(&widgets::spacer());
        let count = label("", &["muted", "t11"]);
        part_b.append(&count);
        filter_line.append(&part_a);
        filter_line.append(&part_b);
        tbody.append(&filter_line);

        let table_state = gtk::Stack::new();
        table_state.set_hhomogeneous(false);
        table_state.set_vexpand(true);
        let tview = vbox(0);
        let thead = hbox(8);
        thead.add_css_class("thead");
        tview.append(&thead);
        let list = plain_list();
        let lbox = vbox(0);
        lbox.append(&list);
        let load_more = button(tr("Load more"), Kind::Flat);
        load_more.set_halign(gtk::Align::Center);
        load_more.set_margin_top(8);
        load_more.set_visible(false);
        lbox.append(&load_more);
        tview.append(&scrolled(&lbox));
        table_state.add_named(&tview, Some("table"));
        let skeleton_box = vbox(0);
        table_state.add_named(&skeleton_box, Some("loading"));
        let empty_box = vbox(0);
        empty_box.set_vexpand(true);
        table_state.add_named(&empty_box, Some("empty"));
        let error_banner = Banner::new(Tone::Error, "alert", tr("Could not read the traces"), "");
        let ebox = vbox(0);
        ebox.append(&error_banner.root);
        table_state.add_named(&ebox, Some("error"));
        tbody.append(&table_state);

        let table_inspector = vbox(0);
        table_inspector.add_css_class("panel");
        table_inspector.set_size_request(300, -1);
        table_inspector.set_hexpand(false);
        let thbox = hbox(10);
        thbox.append(&tpanel);
        thbox.append(&table_inspector);
        root.add_named(&thbox, Some(View::Table.key()));

        // ---- detail view
        let (compact_panel, cheader, cbody) = panel(tr("Traces"));
        compact_panel.set_size_request(300, -1);
        compact_panel.set_hexpand(false);
        cheader.append(&widgets::spacer());
        let compact_count = label("", &["chip", "neutral"]);
        compact_count.set_valign(gtk::Align::Center);
        cheader.append(&compact_count);
        // the design has no button back to the table here: the panel's header (its title and the count) is the
        // way back, as the page menu's "Rastros" is
        let to_table = cheader.clone();
        to_table.set_tooltip_text(Some(tr("Back to the table")));
        to_table.set_cursor_from_name(Some("pointer"));
        let compact = plain_list();
        cbody.append(&scrolled(&compact));

        let (dpanel, dheader, dbody) = panel("");
        dpanel.set_hexpand(true);
        while let Some(c) = dheader.first_child() {
            dheader.remove(&c);
        }
        // (narrow: no back arrow, as the design; the page selector goes back to the list)
        let d_title = label("", &["panel-title"]);
        d_title.set_ellipsize(gtk::pango::EllipsizeMode::End);
        dheader.append(&d_title);
        let d_sub = ellipsized("", &["muted", "t12"]);
        dheader.append(&d_sub);
        let d_chip = hbox(4);
        dheader.append(&d_chip);
        let d_drawer_toggle = button(tr("Metadata"), Kind::Secondary);
        d_drawer_toggle.add_css_class("small");
        dheader.append(&d_drawer_toggle);
        // sensitive once the opened trace makes a candidate under the person's rules (`render_detail`)
        let d_candidate = button(tr("Use as candidate"), Kind::Primary);
        d_candidate.set_sensitive(false);
        dheader.append(&d_candidate);
        let d_state = gtk::Stack::new();
        d_state.set_hhomogeneous(false);
        d_state.set_vexpand(true);
        let dcol = vbox(10);
        dcol.add_css_class("panel-body");
        let d_progress = Banner::new(Tone::Info, "play", tr("In progress"), "");
        d_progress.root.set_visible(false);
        dcol.append(&d_progress.root);
        let tree_card = vbox(6);
        tree_card.add_css_class("card");
        tree_card.add_css_class("flush");
        let th = hbox(6);
        th.add_css_class("tree-head");
        th.append(&ellipsized(tr("Call tree"), &["card-title"]));
        th.append(&label(tr("name · time · tokens"), &["dim", "t11"]));
        tree_card.append(&th);
        let tree_rows = vbox(0);
        tree_rows.add_css_class("tree-rows");
        tree_card.append(&tree_rows);
        dcol.append(&tree_card);
        let obs_card = vbox(8);
        obs_card.add_css_class("card");
        obs_card.add_css_class("obs-card");
        dcol.append(&obs_card);
        let (sc, scores_box) = card(tr("Scores"), 6);
        dcol.append(&sc);
        d_state.add_named(&scrolled(&dcol), Some("detail"));
        let (dsk, _) = widgets::skeleton(6);
        d_state.add_named(&dsk, Some("loading"));
        let dmissing = vbox(0);
        d_state.add_named(&dmissing, Some("missing"));
        dbody.append(&d_state);

        let detail_inspector = vbox(0);
        detail_inspector.add_css_class("panel");
        detail_inspector.set_size_request(300, -1);
        detail_inspector.set_hexpand(false);
        let dhbox = hbox(10);
        dhbox.append(&compact_panel);
        dhbox.append(&dpanel);
        dhbox.append(&detail_inspector);
        let drawer_overlay = gtk::Overlay::new();
        drawer_overlay.set_child(Some(&dhbox));
        let drawer_scrim = hbox(0);
        drawer_scrim.add_css_class("scrim");
        drawer_scrim.set_visible(false);
        drawer_overlay.add_overlay(&drawer_scrim);
        let drawer = vbox(0);
        drawer.add_css_class("drawer");
        drawer.set_size_request(300, -1);
        drawer.set_halign(gtk::Align::End);
        drawer.set_visible(false);
        drawer_overlay.add_overlay(&drawer);
        let drawer_pos = Rc::new(Cell::new(0.0));
        {
            let pos = drawer_pos.clone();
            let dr = drawer.clone();
            drawer_overlay.connect_get_child_position(move |ov, w| {
                if w != dr.upcast_ref::<gtk::Widget>() {
                    return None;
                }
                let width = 300;
                let x = ov.width() - (f64::from(width) * pos.get()).round() as i32;
                Some(gtk::gdk::Rectangle::new(x, 0, width, ov.height()))
            });
        }
        root.add_named(&drawer_overlay, Some(View::Detail.key()));

        // ---- sessions
        let (sess_list_panel, _, slbody) = panel(tr("Sessions"));
        sess_list_panel.set_size_request(300, -1);
        let sess_list = plain_list();
        slbody.append(&scrolled(&sess_list));
        let (sess_panel, sheader, sbody) = panel("");
        sess_panel.set_hexpand(true);
        while let Some(c) = sheader.first_child() {
            sheader.remove(&c);
        }
        // (no back arrow in the narrow layout, as in the design: choosing Sessões again in the page selector goes back
        // to the list, see `show`)
        let sess_title = label("", &["panel-title"]);
        sheader.append(&sess_title);
        let sess_sub = ellipsized("", &["muted", "t12"]);
        sheader.append(&sess_sub);
        let sess_open = hbox(0);
        sheader.append(&sess_open);
        sbody.add_css_class("panel-body");
        let sess_rows = vbox(0);
        sbody.append(&scrolled(&sess_rows));
        let shbox = hbox(10);
        shbox.append(&sess_list_panel);
        shbox.append(&sess_panel);
        root.add_named(&shbox, Some(View::Sessions.key()));

        // ---- generations
        let gpage = vbox(14);
        gpage.add_css_class("page");
        let ghead = hbox(10);
        ghead.add_css_class("page-header");
        let gt = vbox(1);
        gt.set_hexpand(true);
        gt.append(&label(tr("Generations"), &["title22"]));
        gt.append(&label(
            tr("observations of the generation kind"),
            &["muted", "t12"],
        ));
        ghead.append(&gt);
        let mc2 = me_cell.clone();
        let (gseg, _) = segmented(&[tr("Today"), tr("7 days")], move |i| {
            if let Some(me) = mc2.borrow().as_ref().and_then(|w| w.upgrade()) {
                me.gen_period.set(i == 1);
                me.request_generations();
            }
        });
        // the design centres it 1,5 px lower than the titles' middle here
        gseg.set_margin_top(3);
        ghead.append(&gseg);
        gpage.append(&ghead);
        let gtable = vbox(0);
        // the design's table starts 15 px under the page header (the header's text ends half a pixel lower than GTK's)
        gtable.set_margin_top(1);
        let gen_head = hbox(8);
        gen_head.add_css_class("thead");
        gen_head.add_css_class("gen-head");
        gtable.append(&gen_head);
        let gen_rows = vbox(0);
        gtable.append(&gen_rows);
        gpage.append(&gtable);
        let (lc, lb) = card("", 6);
        let latency_title = label(tr("Latency (ms) per hour"), &["card-title"]);
        lb.append(&latency_title);
        let latency = Rc::new(RefCell::new(Vec::new()));
        // the design's frame: 600 × 70 px, narrower when the window is
        let latency_area = widgets::line_chart(latency.clone(), 70, 600);
        lb.append(&latency_area);
        gpage.append(&lc);
        gpage.append(&widgets::wrapping(
            tr("Local model: the cost is always zero; the column exists for when you import traces from other services."),
            &["dim", "t11"],
        ));
        let gscroll = gtk::ScrolledWindow::new();
        gscroll.set_hscrollbar_policy(gtk::PolicyType::Never);
        gscroll.set_child(Some(&gpage));
        root.add_named(&gscroll, Some(View::Generations.key()));

        // ---- scores
        // (the design's cards start 15 px under the page header)
        let spage = vbox(15);
        spage.add_css_class("page");
        let shead = hbox(10);
        shead.add_css_class("page-header");
        let st = vbox(1);
        st.set_hexpand(true);
        st.append(&label(tr("Scores"), &["title22"]));
        st.append(&label(
            tr("automatic signals, evaluations and annotations"),
            &["muted", "t12"],
        ));
        shead.append(&st);
        let new_score = button(tr("New score"), Kind::Secondary);
        new_score.set_widget_name("nova-pontuacao");
        new_score.set_margin_top(2);
        let c2 = ctx.clone();
        new_score.connect_clicked(move |_| {
            let c3 = c2.clone();
            super::write::new_score(&c2, move || c3.send(Req::Scores));
        });
        shead.append(&new_score);
        spage.append(&shead);
        let scores = widgets::Packed::new(260, 10);
        spage.append(&scores.root);
        let score_bars_width = Rc::new(Cell::new(200));
        let sscroll = gtk::ScrolledWindow::new();
        sscroll.set_hscrollbar_policy(gtk::PolicyType::Never);
        sscroll.set_child(Some(&spage));
        root.add_named(&sscroll, Some(View::Scores.key()));

        let me = Rc::new(Explorer {
            root,
            ctx,
            view: Cell::new(View::Table),
            filters: RefCell::new(Filters {
                period: Period::Today,
                ..Filters::default()
            }),
            gen: Cell::new(0),
            detail_gen: Cell::new(0),
            items: RefCell::new(Vec::new()),
            next: RefCell::new(None),
            loaded_once: Cell::new(false),
            selected: RefCell::new(None),
            detail: RefCell::new(None),
            sel_obs: Cell::new(None),
            collapsed: RefCell::new(HashSet::new()),
            expanded_content: Cell::new(false),
            raw_view: Cell::new(false),
            playhead: Rc::new(Cell::new(-1.0)),
            status: RefCell::new(None),
            dropped: Cell::new(None),
            dropped_seen: Cell::new(None),
            dropped_today: Cell::new(0),
            total: Cell::new(None),
            shimmer_alive: Rc::new(Cell::new(false)),
            table_banner,
            seg,
            chip_today,
            chip_local,
            chip_score,
            search_entry,
            options: RefCell::new((Vec::new(), Vec::new())),
            more_box,
            filter_line,
            count,
            table_state,
            thead,
            list,
            load_more,
            skeleton_box,
            empty_box,
            error_banner,
            table_inspector,
            compact_panel,
            compact,
            compact_count,
            d_title,
            d_sub,
            d_chip,
            d_drawer_toggle,
            d_candidate,
            d_state,
            d_progress,
            tree_rows,
            tree_bars: RefCell::new(Vec::new()),
            obs_card,
            scores_box,
            detail_inspector,
            drawer,
            drawer_scrim,
            drawer_pos,
            drawer_overlay,
            sessions: RefCell::new(Vec::new()),
            sess_list,
            sess_list_panel,
            sess_panel,
            sess_title,
            sess_sub,
            sess_open,
            sess_rows,
            sess_selected: RefCell::new(None),
            gen_period: Cell::new(false),
            gen_rows,
            gen_head,
            gen_data: RefCell::new(Vec::new()),
            latency,
            latency_area,
            latency_title,
            scores,
            score_bars_width,
            scores_empty: Cell::new(false),
        });
        *me_cell.borrow_mut() = Some(Rc::downgrade(&me));
        fill_inspector(&me.table_inspector, None, &me.ctx);
        fill_inspector(&me.detail_inspector, None, &me.ctx);
        fill_inspector(&me.drawer, None, &me.ctx);
        me.wire(&to_table);
        me.build_more_filters();
        me
    }

    fn wire(self: &Rc<Self>, to_table: &gtk::Box) {
        let w = Rc::downgrade(self);
        let on = move |f: &dyn Fn(&Rc<Explorer>)| {
            if let Some(me) = w.upgrade() {
                f(&me);
            }
        };
        let o = on.clone();
        self.chip_today.connect_toggled(move |b| {
            let active = b.is_active();
            o(&|me| {
                me.filters.borrow_mut().period = if active { Period::Today } else { Period::All };
                me.reload();
            })
        });
        // the panel shows the filters of the moment it opens: the "hoje" chip may have changed the period since
        let more = self.more_box.ancestor(gtk::MenuButton::static_type()).and_downcast::<gtk::MenuButton>();
        if let Some(more) = more {
            let o = on.clone();
            more.set_create_popup_func(move |_| o(&|me| me.build_more_filters()));
        }
        let o = on.clone();
        self.chip_local.connect_toggled(move |b| {
            let active = b.is_active();
            o(&|me| {
                if active {
                    me.filters.borrow_mut().taint = TaintFilter::Clean;
                    if me.seg[2].is_active() {
                        me.seg[0].set_active(true);
                    }
                } else if me.filters.borrow().taint == TaintFilter::Clean {
                    me.filters.borrow_mut().taint = TaintFilter::Any;
                }
                me.reload();
            })
        });
        let o = on.clone();
        self.chip_score.connect_toggled(move |b| {
            let active = b.is_active();
            o(&|me| {
                me.filters.borrow_mut().has_score = active;
                me.reload();
            })
        });
        // search as you type, a little after the last key
        let serial = Rc::new(Cell::new(0u64));
        let o = on.clone();
        self.search_entry.connect_changed(move |e| {
            let text = e.text().to_string();
            let n = serial.get() + 1;
            serial.set(n);
            let serial = serial.clone();
            let o = o.clone();
            glib::timeout_add_local_once(std::time::Duration::from_millis(250), move || {
                if serial.get() == n {
                    o(&|me| {
                        if me.filters.borrow().text != text {
                            me.filters.borrow_mut().text = text.clone();
                            me.reload();
                        }
                    })
                }
            });
        });
        let o = on.clone();
        self.list.connect_row_activated(move |_, row| {
            let i = row.index();
            o(&|me| {
                let id = me
                    .items
                    .borrow()
                    .get(i as usize)
                    .map(|it| it.row.id.to_hex());
                if let Some(id) = id {
                    me.open(&id);
                }
            })
        });
        let o = on.clone();
        self.list.connect_row_selected(move |_, row| {
            let Some(i) = row.map(|r| r.index()) else {
                return;
            };
            o(&|me| {
                let id = me
                    .items
                    .borrow()
                    .get(i as usize)
                    .map(|it| it.row.id.to_hex());
                if let Some(id) = id {
                    if me.selected.borrow().as_deref() != Some(&id) {
                        *me.selected.borrow_mut() = Some(id.clone());
                        me.request_detail(&id);
                    }
                }
            })
        });
        let o = on.clone();
        self.compact.connect_row_activated(move |_, row| {
            let i = row.index();
            o(&|me| {
                let id = me
                    .items
                    .borrow()
                    .get(i as usize)
                    .map(|it| it.row.id.to_hex());
                if let Some(id) = id {
                    me.open(&id);
                }
            })
        });
        let o = on.clone();
        self.load_more.connect_clicked(move |_| {
            o(&|me| {
                let after = *me.next.borrow();
                if after.is_some() {
                    me.request_page(after);
                }
            })
        });
        let o = on.clone();
        let back = gtk::GestureClick::new();
        back.connect_released(move |_, _, _, _| o(&|me| me.set_view(View::Table)));
        to_table.add_controller(back);
        let o = on.clone();
        self.d_drawer_toggle
            .connect_clicked(move |_| o(&|me| me.toggle_drawer(me.drawer_pos.get() < 0.5)));
        // narrow and medium: the header's metadata line opens the drawer with the rest of them
        let o = on.clone();
        let click = gtk::GestureClick::new();
        click.connect_released(move |_, _, _, _| {
            o(&|me| {
                if me.ctx.layout.get() != Layout::Wide {
                    me.toggle_drawer(me.drawer_pos.get() < 0.5);
                }
            })
        });
        self.d_sub.add_controller(click);
        let o = on.clone();
        self.d_candidate.connect_clicked(move |b| {
            let b = b.clone();
            o(&|me| me.use_as_candidate(&b))
        });
        let o = on.clone();
        let click = gtk::GestureClick::new();
        click.connect_released(move |_, _, _, _| o(&|me| me.toggle_drawer(false)));
        self.drawer_scrim.add_controller(click);
        let o = on;
        self.sess_list.connect_row_activated(move |_, row| {
            let i = row.index();
            o(&|me| {
                let id = me.sessions.borrow().get(i as usize).map(|s| s.id.clone());
                if let Some(id) = id {
                    me.select_session(&id);
                }
            })
        });
    }

    fn build_more_filters(self: &Rc<Self>) {
        let b = &self.more_box;
        clear(b);
        b.set_margin_top(4);
        b.set_margin_bottom(4);
        b.set_margin_start(4);
        b.set_margin_end(4);
        b.append(&label(tr("Period"), &["block-label"]));
        let w = Rc::downgrade(self);
        let labels: Vec<&str> = Period::ALL.iter().map(|p| p.label()).collect();
        let (pseg, pbtns) = segmented(&labels, move |i| {
            if let Some(me) = w.upgrade() {
                // (the panel being built again for the period already chosen changes nothing)
                if me.filters.borrow().period == Period::ALL[i] {
                    return;
                }
                me.filters.borrow_mut().period = Period::ALL[i];
                me.chip_today.set_active(Period::ALL[i] == Period::Today);
                me.reload();
            }
        });
        let cur = self.filters.borrow().period;
        if let Some(i) = Period::ALL.iter().position(|p| *p == cur) {
            pbtns[i].set_active(true);
        }
        b.append(&pseg);
        for (title, which) in [(tr("Model"), 0u8), (tr("Tool"), 1u8)] {
            b.append(&label(title, &["block-label"]));
            let names = if which == 0 {
                self.options.borrow().0.clone()
            } else {
                self.options.borrow().1.clone()
            };
            let cur = if which == 0 {
                self.filters.borrow().model.clone()
            } else {
                self.filters.borrow().tool.clone()
            };
            let mut shown: Vec<String> = vec![tr("any").to_owned()];
            shown.extend(names.iter().cloned());
            let refs: Vec<&str> = shown.iter().map(String::as_str).collect();
            let dd = gtk::DropDown::from_strings(&refs);
            dd.add_css_class("select");
            super::exact_text::exact_popup(&dd);
            let at = cur
                .as_ref()
                .and_then(|c| names.iter().position(|n| n == c))
                .map_or(0, |i| i + 1);
            dd.set_selected(at as u32);
            let w = Rc::downgrade(self);
            dd.connect_selected_notify(move |dd| {
                if let Some(me) = w.upgrade() {
                    let i = dd.selected() as usize;
                    let v = (i > 0).then(|| names.get(i - 1).cloned()).flatten();
                    if which == 0 {
                        me.filters.borrow_mut().model = v;
                    } else {
                        me.filters.borrow_mut().tool = v;
                    }
                    me.reload();
                }
            });
            b.append(&dd);
        }
        b.append(&label(tr("Minimum score (name=value)"), &["block-label"]));
        let se = gtk::Entry::new();
        se.add_css_class("filterbox");
        se.set_placeholder_text(Some("approval=1"));
        if let Some((n, v)) = &self.filters.borrow().min_score {
            se.set_text(&format!("{n}={v}"));
        }
        let w = Rc::downgrade(self);
        se.connect_activate(move |e| {
            if let Some(me) = w.upgrade() {
                let t = e.text().to_string();
                let parsed = t.split_once('=').and_then(|(n, v)| {
                    let v: f64 = v.trim().replace(',', ".").parse().ok()?;
                    Some((n.trim().to_owned(), v))
                });
                if t.trim().is_empty() || parsed.is_some() {
                    me.filters.borrow_mut().min_score = parsed;
                    me.reload();
                } else {
                    me.ctx
                        .toast(tr("Use name=value, for example approval=1."), Tone::Error);
                }
            }
        });
        b.append(&se);
        for (text, which) in [
            (tr("Only in progress"), 0u8),
            (tr("Only with errors"), 1u8),
        ] {
            let c = gtk::CheckButton::with_label(text);
            c.set_widget_name(if which == 0 { "rastros-em-curso" } else { "rastros-com-erro" });
            c.set_active(if which == 0 {
                self.filters.borrow().incomplete_only
            } else {
                self.filters.borrow().errors_only
            });
            let w = Rc::downgrade(self);
            c.connect_toggled(move |c| {
                if let Some(me) = w.upgrade() {
                    if which == 0 {
                        me.filters.borrow_mut().incomplete_only = c.is_active();
                    } else {
                        me.filters.borrow_mut().errors_only = c.is_active();
                    }
                    me.reload();
                }
            });
            b.append(&c);
        }
        let clear_b = button(tr("Clear filters"), Kind::Secondary);
        let w = Rc::downgrade(self);
        clear_b.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.clear_filters();
            }
        });
        b.append(&clear_b);
    }

    fn clear_filters(self: &Rc<Self>) {
        *self.filters.borrow_mut() = Filters::default();
        self.chip_today.set_active(false);
        self.chip_local.set_active(false);
        self.chip_score.set_active(false);
        self.seg[0].set_active(true);
        self.search_entry.set_text("");
        self.build_more_filters();
        self.reload();
    }

    fn on_segment(self: &Rc<Self>, i: usize) {
        let t = match i {
            2 => TaintFilter::Tainted,
            _ => TaintFilter::Any,
        };
        if t == TaintFilter::Tainted {
            self.chip_local.set_active(false);
        }
        let queued = i == 1;
        let cur = self.filters.borrow().taint;
        let taint = cur != t && !(cur == TaintFilter::Clean && t == TaintFilter::Any);
        if taint || self.filters.borrow().queued != queued {
            let mut f = self.filters.borrow_mut();
            f.queued = queued;
            if taint {
                f.taint = t;
            }
            drop(f);
            self.reload();
        }
    }

    pub fn view(&self) -> View {
        self.view.get()
    }

    fn set_view(self: &Rc<Self>, v: View) {
        self.view.set(v);
        self.root.set_visible_child_name(v.key());
        if v != View::Detail {
            self.toggle_drawer(false);
        }
        match v {
            View::Table if !self.loaded_once.get() => self.reload(),
            View::Sessions => self.ctx.send(Req::Sessions),
            View::Generations => self.request_generations(),
            View::Scores => self.ctx.send(Req::Scores),
            _ => {}
        }
        self.apply_layout(self.ctx.layout.get());
        self.ctx.refresh_selectors();
    }

    /// Section shown from the rail: the table (or the page it was on).
    pub fn show(self: &Rc<Self>, v: Option<View>) {
        match v {
            // Sessões chosen again while a session is open in the narrow layout: back to the list (the narrow session
            // has no back arrow, as in the design)
            Some(View::Sessions)
                if self.view.get() == View::Sessions
                    && self.ctx.layout.get() == Layout::Narrow
                    && self.sess_selected.borrow().is_some() =>
            {
                *self.sess_selected.borrow_mut() = None;
                self.apply_layout(Layout::Narrow);
            }
            Some(v) => self.set_view(v),
            None => {
                let cur = self.view.get();
                self.set_view(if cur == View::Detail && self.detail.borrow().is_none() {
                    View::Table
                } else {
                    cur
                });
            }
        }
    }

    /// The toolbar's search: every day, not only today's list.
    pub fn search(self: &Rc<Self>, text: &str) {
        self.filters.borrow_mut().text = text.to_owned();
        self.search_entry.set_text(text);
        self.widen_period();
        self.set_view(View::Table);
        self.reload();
    }

    /// The overview's "contaminated" link: every day's traces with outside content.
    pub fn show_tainted(self: &Rc<Self>) {
        self.widen_period();
        self.seg[2].set_active(true);
        self.set_view(View::Table);
    }

    /// The period goes back to every day and the "hoje" chip goes off (its handler reloads too: the newest request
    /// is the one whose answer is shown).
    fn widen_period(&self) {
        self.filters.borrow_mut().period = Period::All;
        self.chip_today.set_active(false);
    }

    pub fn open(self: &Rc<Self>, id: &str) {
        if self.selected.borrow().as_deref() != Some(id) {
            self.sel_obs.set(None);
            self.collapsed.borrow_mut().clear();
            self.expanded_content.set(false);
            self.playhead.set(-1.0);
        }
        *self.selected.borrow_mut() = Some(id.to_owned());
        if self
            .detail
            .borrow()
            .as_ref()
            .map(|d| d.detail.row.id.to_hex())
            .as_deref()
            != Some(id)
        {
            self.d_state.set_visible_child_name("loading");
        }
        self.request_detail(id);
        if !self.loaded_once.get() {
            self.reload();
        }
        self.set_view(View::Detail);
        self.mark_compact();
    }

    /// The list with trace `id` already chosen (a link from elsewhere): the inspector reads that trace on its own, so
    /// it shows while the list is still loading; the row is marked once the list arrives.
    pub fn select_trace(self: &Rc<Self>, id: &str) {
        *self.selected.borrow_mut() = Some(id.to_owned());
        self.request_detail(id);
        self.set_view(View::Table);
    }

    pub fn open_session(self: &Rc<Self>, id: &str) {
        self.set_view(View::Sessions);
        self.select_session(id);
    }

    /// Called every 2 s while the section is shown.
    pub fn poll(self: &Rc<Self>) {
        match self.view.get() {
            View::Table | View::Detail => {
                if self.next.borrow().is_none() || self.items.borrow().len() <= 100 {
                    self.request_page(None);
                }
                let incomplete = self
                    .detail
                    .borrow()
                    .as_ref()
                    .is_some_and(|d| d.detail.row.state == RunState::Running);
                if self.view.get() == View::Detail && incomplete {
                    if let Some(id) = self.selected.borrow().clone() {
                        self.request_detail(&id);
                    }
                }
            }
            View::Sessions => {
                if let Some(id) = self.sess_selected.borrow().clone() {
                    self.ctx.send(Req::SessionTraces { id });
                }
            }
            _ => {}
        }
    }

    fn reload(self: &Rc<Self>) {
        *self.next.borrow_mut() = None;
        self.items.borrow_mut().clear();
        self.show_loading();
        self.request_page(None);
    }

    fn request_page(&self, after: Option<Cursor>) {
        let g = self.gen.get() + 1;
        self.gen.set(g);
        let now = crate::vm::now_ns();
        let req = Req::Page {
            gen: g,
            filter: Box::new(self.filters.borrow().to_store(now)),
            after,
        };
        match list_delay() {
            Some(d) => {
                let ctx = self.ctx.clone();
                glib::timeout_add_local_once(d, move || ctx.send(req));
            }
            None => self.ctx.send(req),
        }
    }

    fn request_detail(&self, id: &str) {
        let g = self.detail_gen.get() + 1;
        self.detail_gen.set(g);
        self.ctx.send(Req::Detail {
            gen: g,
            id: id.to_owned(),
        });
    }

    fn request_generations(&self) {
        let now = crate::vm::now_ns();
        let from = if self.gen_period.get() {
            now - 7 * NS_PER_DAY
        } else {
            data::local_day_start(now)
        };
        self.ctx.send(Req::Generations { from_ns: from });
    }

    fn show_loading(&self) {
        if self.table_state.visible_child_name().as_deref() == Some("loading") {
            return;
        }
        clear(&self.skeleton_box);
        let (sk, blocks) = list_skeleton();
        self.skeleton_box.append(&sk);
        self.table_state.set_visible_child_name("loading");
        self.shimmer_alive.set(true);
        self.ctx.anims.shimmer(blocks, self.shimmer_alive.clone());
    }

    pub fn set_status(self: &Rc<Self>, s: &Status) {
        *self.status.borrow_mut() = Some(s.clone());
        self.update_count();
        self.update_table_banner();
    }

    /// The overview's numbers the list shows: the store's total and the ingestion drops.
    pub fn set_overview(self: &Rc<Self>, ov: Option<&data::Overview>) {
        let dropped = ov.map(|o| o.counters.dropped_traces);
        self.dropped_today
            .set(ov.map_or(0, |o| o.dropped_today));
        if self.dropped_seen.get().is_none() && dropped.is_some() {
            // what the person already saw, in an earlier window too ("Ver descartes" keeps it)
            self.dropped_seen
                .set(Some(read_seen_drops(&self.ctx.data_dir).unwrap_or(0)));
        }
        self.dropped.set(dropped);
        let total = ov.map(|o| o.totals.traces);
        let was = self.total.replace(total);
        self.update_count();
        self.update_table_banner();
        // an empty list says "no trace yet" only once the store is known to be empty
        if was != total && self.table_state.visible_child_name().as_deref() == Some("empty") {
            self.empty_state();
        }
    }

    fn update_table_banner(self: &Rc<Self>) {
        let st = self.status.borrow().clone();
        let b = &self.table_banner;
        let new_drops = match (self.dropped.get(), self.dropped_seen.get()) {
            (Some(now), Some(then)) if now > then => now - then,
            _ => 0,
        };
        match st {
            Some(Status {
                state: DaemonState::Stopped,
                ..
            }) if self.loaded_once.get() && !self.items.borrow().is_empty() => {
                b.set(
                    Tone::Error,
                    "alert",
                    tr("Ingestion stopped"),
                    tr("The receiver does not answer: what is listed here is what was kept until it stopped. The agent keeps working."),
                );
                b.clear_actions();
                let go = button(tr("Open settings"), Kind::Secondary);
                let ctx = self.ctx.clone();
                go.connect_clicked(move |_| ctx.go(Nav::Section(Section::Settings)));
                b.actions.append(&go);
                b.root.set_visible(true);
            }
            Some(Status { paused: true, .. }) => {
                b.set(
                    Tone::Warn,
                    "pause",
                    tr("Collection paused"),
                    tr("New traces are dropped and counted, never written, until you resume."),
                );
                b.clear_actions();
                b.root.set_visible(true);
            }
            _ if new_drops > 0 => {
                b.set(
                    Tone::Warn,
                    "alert",
                    tr("Late ingestion"),
                    &trf(
                        "The receiver's queue filled up: {n} traces were dropped and counted ({today} today). The agent was not delayed.",
                        &[
                            ("n", vm::thousands(new_drops)),
                            ("today", vm::thousands(self.dropped_today.get())),
                        ],
                    ),
                );
                b.clear_actions();
                let go = button(tr("See the drops"), Kind::Secondary);
                let me = Rc::downgrade(self);
                go.connect_clicked(move |_| {
                    if let Some(me) = me.upgrade() {
                        // seen: the banner goes away until the queue drops more
                        let now = me.dropped.get();
                        me.dropped_seen.set(now);
                        if let Some(n) = now {
                            write_seen_drops(&me.ctx.data_dir, n);
                        }
                        me.update_table_banner();
                        me.ctx.go(Nav::Section(Section::Overview));
                    }
                });
                b.actions.append(&go);
                b.root.set_visible(true);
            }
            _ => b.root.set_visible(false),
        }
    }

    fn update_count(&self) {
        let n = self.items.borrow().len();
        let more = if self.next.borrow().is_some() {
            "+"
        } else {
            ""
        };
        let ingest = self
            .status
            .borrow()
            .as_ref()
            .map(|s| s.label().to_owned())
            .unwrap_or_else(|| "…".into());
        // the store's total, whatever the filters show (the design's "1 284 rastros · ingestão ok")
        self.count.set_text(&trf(
            "{n} traces · ingestion {state}",
            &[
                (
                    "n",
                    self.total
                        .get()
                        .map(vm::thousands)
                        .unwrap_or_else(|| "…".into()),
                ),
                ("state", ingest),
            ],
        ));
        // the compact list beside an opened trace counts the store, as the table's line does (the design's "1 284")
        self.compact_count.set_text(&match self.total.get() {
            Some(t) => vm::thousands(t),
            None => format!("{}{more}", vm::thousands(n as i64)),
        });
    }

    pub fn apply_layout(self: &Rc<Self>, l: Layout) {
        let narrow = l == Layout::Narrow;
        // the design keeps the late-ingestion action beside its text even at 480 px (the text wraps)
        self.table_banner.set_narrow(false);
        self.filter_line.set_orientation(if narrow {
            gtk::Orientation::Vertical
        } else {
            gtk::Orientation::Horizontal
        });
        // in narrow, the search line and the "Mais filtros" line stand 10 px apart
        self.filter_line.set_spacing(if narrow { 10 } else { 6 });
        if let Some(first) = self.filter_line.first_child() {
            // the search keeps the design's 180 px; in narrow the chips go next to it
            first.set_hexpand(false);
        }
        self.table_inspector.set_visible(l == Layout::Wide);
        self.detail_inspector.set_visible(l == Layout::Wide);
        self.compact_panel.set_visible(!narrow);
        // narrow: the metadata line wraps beside the title, as the design's header, and opens the drawer
        self.d_sub.set_wrap(narrow);
        // three lines of the design's 14,52 px pitch make its 44 px header; GTK's 15 px would make it 45
        if narrow {
            self.d_sub.add_css_class("detail-sub-wrapped");
        } else {
            self.d_sub.remove_css_class("detail-sub-wrapped");
        }
        self.d_sub.set_ellipsize(if narrow {
            gtk::pango::EllipsizeMode::None
        } else {
            gtk::pango::EllipsizeMode::End
        });
        self.d_sub.set_cursor_from_name(if l == Layout::Wide {
            None
        } else {
            Some("pointer")
        });
        self.d_sub.set_tooltip_text(if l == Layout::Wide {
            None
        } else {
            Some(tr("Metadata"))
        });
        self.fit_title(narrow);
        // the design's narrow chart leaves 28 px free at its right
        self.latency_area.set_margin_end(if narrow { 28 } else { 0 });
        // below the wide layout the header keeps what fits (the minimum width must let the window go narrow)
        self.d_candidate.set_visible(l == Layout::Wide);
        self.d_drawer_toggle.set_visible(l == Layout::Medium);
        if l == Layout::Wide {
            self.toggle_drawer(false);
        }
        // the design's narrow list has no segmented control (the "Local" chip and "Mais filtros" remain)
        if let Some(p) = self.seg[0].parent() {
            p.set_visible(!narrow);
        }
        let sess_open = self.sess_selected.borrow().is_some();
        self.sess_list_panel.set_visible(!narrow || !sess_open);
        self.sess_panel.set_visible(!narrow || sess_open);
        self.render_rows(false);
        self.render_generations();
        self.layout_scores();
        if let Some(d) = self.detail.borrow().as_ref() {
            let d = d.clone();
            self.render_tree(&d);
        }
    }

    /// Some row of the list started before today (its time column shows the date too).
    fn dated(&self) -> bool {
        let today = data::local_day_start(vm::now_ns());
        self.items.borrow().iter().any(|it| it.row.start_ns < today)
    }

    fn build_thead(&self) {
        clear(&self.thead);
        let l = self.ctx.layout.get();
        let narrow = l == Layout::Narrow;
        let dated = self.dated();
        for c in columns(l) {
            let lab = label(c.title(narrow), &[]);
            match c.width(narrow, dated) {
                Some(w) => lab.set_size_request(w, -1),
                None => {
                    lab.set_hexpand(true);
                }
            }
            self.thead.append(&lab);
        }
    }

    fn table_row(&self, it: &ListItem, dated: bool) -> gtk::Box {
        let rv = vm::row_view(it);
        let l = self.ctx.layout.get();
        let narrow = l == Layout::Narrow;
        let row = hbox(8);
        row.add_css_class("trow");
        row.add_css_class("trace-row");
        if rv.tainted {
            row.add_css_class("tainted");
        }
        for c in columns(l) {
            let w: gtk::Widget = match c {
                Col::Time => label(&rv.time, &["t12"]).upcast(),
                Col::Name => {
                    let n = ellipsized(&rv.name, &["t12", "tname"]);
                    if rv.errors {
                        n.add_css_class("error-fg");
                    }
                    n.upcast()
                }
                Col::Session => ellipsized(&rv.session, &["t12"]).upcast(),
                Col::Model => ellipsized(&rv.model, &["t12"]).upcast(),
                Col::Duration => label(&rv.duration, &["t12"]).upcast(),
                Col::Tokens => label(&rv.tokens, &["t12"]).upcast(),
                Col::Scores => {
                    // one chip that sums the scores up; the tooltip lists them all
                    let b = hbox(4);
                    match &rv.score {
                        Some(c) => b.append(&chip(c)),
                        None => b.append(&label("—", &["muted", "t12"])),
                    }
                    b.upcast()
                }
                Col::Provenance => {
                    let b = hbox(0);
                    b.append(&chip(&rv.provenance));
                    b.upcast()
                }
                Col::Approval => {
                    let q = ellipsized(&rv.queue, &["t12"]);
                    if rv.approval != "—" {
                        q.set_tooltip_text(Some(&trf(
                            "Tool calls: {state}",
                            &[("state", rv.approval.clone())],
                        )));
                    }
                    q.upcast()
                }
            };
            match c.width(narrow, dated) {
                Some(px) => {
                    w.set_size_request(px, -1);
                    w.set_hexpand(false);
                }
                None => w.set_hexpand(true),
            }
            row.append(&w);
        }
        row.set_tooltip_text(match rv.state {
            RunState::Running => {
                Some(tr("In progress: this turn has not ended, or a part of it has not arrived (yet)."))
            }
            RunState::Interrupted => Some(tr(
                "Interrupted: the agent stopped before this turn ended.",
            )),
            RunState::Done => None,
        });
        row
    }

    fn compact_row(&self, it: &ListItem) -> gtk::Box {
        let rv = vm::row_view(it);
        let col = vbox(3);
        col.add_css_class("litem");
        col.append(&ellipsized(&rv.name, &["medium", "t12"]));
        let line = hbox(6);
        line.append(&ellipsized(&rv.meta_line, &["muted", "t11"]));
        line.append(&chip(&rv.provenance));
        col.append(&line);
        col
    }

    fn render_rows(&self, animate_new: bool) {
        let ids_before: HashSet<String> = (0..)
            .map_while(|i| self.list.row_at_index(i))
            .filter_map(|r| r.widget_name().strip_prefix("t-").map(str::to_owned))
            .collect();
        while let Some(c) = self.list.first_child() {
            self.list.remove(&c);
        }
        while let Some(c) = self.compact.first_child() {
            self.compact.remove(&c);
        }
        self.build_thead();
        let dated = self.dated();
        let items = self.items.borrow();
        let sel = self.selected.borrow().clone();
        let mut new_rows: Vec<gtk::Widget> = Vec::new();
        for it in items.iter() {
            let id = it.row.id.to_hex();
            let r = gtk::ListBoxRow::new();
            r.set_widget_name(&format!("t-{id}"));
            r.set_child(Some(&self.table_row(it, dated)));
            self.list.append(&r);
            if animate_new && !ids_before.is_empty() && !ids_before.contains(&id) {
                new_rows.push(r.clone().upcast());
            }
            let c = gtk::ListBoxRow::new();
            c.set_child(Some(&self.compact_row(it)));
            self.compact.append(&c);
            if sel.as_deref() == Some(&id) {
                self.compact.select_row(Some(&c));
            }
        }
        drop(items);
        if let Some(id) = sel {
            let idx = self
                .items
                .borrow()
                .iter()
                .position(|it| it.row.id.to_hex() == id);
            if let Some(r) = idx.and_then(|i| self.list.row_at_index(i as i32)) {
                self.list.select_row(Some(&r));
            }
        }
        if !new_rows.is_empty() {
            self.ctx.anims.enter_rows(&new_rows);
        }
    }

    fn mark_compact(&self) {
        let sel = self.selected.borrow().clone();
        let idx = self
            .items
            .borrow()
            .iter()
            .position(|it| Some(it.row.id.to_hex()) == sel);
        match idx.and_then(|i| self.compact.row_at_index(i as i32)) {
            Some(r) => self.compact.select_row(Some(&r)),
            None => self.compact.unselect_all(),
        }
    }

    fn empty_state(self: &Rc<Self>) {
        clear(&self.empty_box);
        // filters only explain an empty list when the store has traces (the list opens on "today")
        let filtered = self.filters.borrow().active() > 0 && self.total.get() != Some(0);
        let w = if filtered {
            let b = button(tr("Clear filters"), Kind::Secondary);
            b.add_css_class("clear-filters");
            let me = Rc::downgrade(self);
            b.connect_clicked(move |_| {
                if let Some(me) = me.upgrade() {
                    me.clear_filters();
                }
            });
            widgets::empty_state(
                "search",
                tr("No trace with these filters"),
                tr("Remove a filter or widen the period. Outside (contaminated) content shows in red and stays out of training."),
                Some(&b),
            )
        } else {
            let b = button(tr("Open settings"), Kind::Secondary);
            let ctx = self.ctx.clone();
            b.connect_clicked(move |_| ctx.go(Nav::Section(Section::Settings)));
            widgets::empty_state(
                "tree",
                tr("No trace yet"),
                tr("When the agent works with collection on, each turn shows up here with its call tree."),
                Some(&b),
            )
        };
        self.empty_box.append(&w);
        self.table_state.set_visible_child_name("empty");
    }

    pub fn dispatch(self: &Rc<Self>, r: Resp) {
        match r {
            Resp::Page {
                gen,
                append,
                result,
            } => {
                if gen != self.gen.get() {
                    return;
                }
                self.shimmer_alive.set(false);
                self.on_page(append, result);
            }
            Resp::Detail { gen, result } => {
                if gen != self.detail_gen.get() {
                    return;
                }
                self.on_detail(*result);
            }
            Resp::Sessions(r) => self.on_sessions(r),
            Resp::SessionTraces { id, result } => {
                if self.sess_selected.borrow().as_deref() == Some(&id) {
                    self.on_session_traces(&id, result);
                }
            }
            Resp::Generations(r) => {
                if let Ok(rows) = r {
                    *self.gen_data.borrow_mut() = rows;
                    self.render_generations();
                }
            }
            Resp::Scores(r) => self.on_scores(r),
            Resp::FilterOptions(r) => {
                if let Ok((models, tools)) = r {
                    *self.options.borrow_mut() = (
                        models.into_iter().map(|a| a.key).collect(),
                        tools.into_iter().map(|a| a.key).collect(),
                    );
                    self.build_more_filters();
                }
            }
            Resp::Overview(..) | Resp::Curation(_) | Resp::DatasetDetail(_) | Resp::Rules(_) => {}
        }
    }

    fn on_page(self: &Rc<Self>, append: bool, result: Answer<TracePage>) {
        match result {
            Ok(page) => {
                let was_loaded = self.loaded_once.replace(true);
                if append {
                    self.items.borrow_mut().extend(page.items);
                    *self.next.borrow_mut() = page.next;
                } else {
                    // a refresh of the first page keeps what was paged in after it
                    let mut items = self.items.borrow_mut();
                    let keep_tail = items.len() > page.items.len() && self.next.borrow().is_some();
                    if keep_tail {
                        let first_ids: HashSet<i64> =
                            page.items.iter().map(|i| i.row.tid).collect();
                        let tail: Vec<ListItem> = items
                            .drain(..)
                            .filter(|i| !first_ids.contains(&i.row.tid))
                            .collect();
                        let mut merged = page.items;
                        merged.extend(tail);
                        *items = merged;
                    } else {
                        let same = items.len() == page.items.len()
                            && items.iter().zip(&page.items).all(|(a, b)| a == b);
                        if same && was_loaded {
                            drop(items);
                            self.update_count();
                            // the same answer again still ends a loading state: an empty one (a search
                            // that found nothing, twice) shows the empty state, not the skeleton
                            let shown = self.table_state.visible_child_name();
                            if self.items.borrow().is_empty() {
                                if shown.as_deref() != Some("empty") {
                                    self.empty_state();
                                }
                            } else if shown.as_deref() != Some("table") {
                                self.table_state.set_visible_child_name("table");
                            }
                            return;
                        }
                        *items = page.items;
                        *self.next.borrow_mut() = page.next;
                    }
                }
                self.load_more.set_visible(self.next.borrow().is_some());
                self.render_rows(was_loaded && !append);
                self.update_count();
                self.update_table_banner();
                if self.items.borrow().is_empty() {
                    self.empty_state();
                } else {
                    self.table_state.set_visible_child_name("table");
                    if self.selected.borrow().is_none() {
                        if let Some(r) = self.list.row_at_index(0) {
                            self.list.select_row(Some(&r));
                        }
                    }
                }
            }
            Err(ReadError::NoStore) => {
                self.loaded_once.set(true);
                self.items.borrow_mut().clear();
                self.render_rows(false);
                self.update_count();
                self.empty_state();
            }
            Err(ReadError::Failed(e)) => {
                self.error_banner.text.set_text(&e);
                self.error_banner.clear_actions();
                let again = button(tr("Try again"), Kind::Secondary);
                let me = Rc::downgrade(self);
                again.connect_clicked(move |_| {
                    if let Some(me) = me.upgrade() {
                        me.reload();
                    }
                });
                self.error_banner.actions.append(&again);
                self.table_state.set_visible_child_name("error");
            }
        }
    }

    fn on_detail(self: &Rc<Self>, r: Answer<Option<Detail>>) {
        match r {
            Ok(Some(d)) => {
                let same = self.detail.borrow().as_ref() == Some(&d);
                if same && self.d_state.visible_child_name().as_deref() == Some("detail") {
                    return;
                }
                *self.detail.borrow_mut() = Some(d.clone());
                self.render_detail(&d);
                self.d_state.set_visible_child_name("detail");
                fill_inspector(&self.table_inspector, Some(&d), &self.ctx);
                fill_inspector(&self.detail_inspector, Some(&d), &self.ctx);
                fill_inspector(&self.drawer, Some(&d), &self.ctx);
            }
            Ok(None) | Err(ReadError::NoStore) => {
                *self.detail.borrow_mut() = None;
                let missing = self
                    .d_state
                    .child_by_name("missing")
                    .and_downcast::<gtk::Box>();
                if let Some(m) = missing {
                    clear(&m);
                    m.append(&widgets::empty_state(
                        "search",
                        tr("This trace is not here anymore"),
                        tr("Retention or “Erase everything” removed it, or the id is wrong."),
                        None,
                    ));
                }
                self.d_state.set_visible_child_name("missing");
            }
            Err(ReadError::Failed(e)) => self.ctx.toast(&e, Tone::Error),
        }
    }

    /// Narrow: the title keeps its whole width (up to 240 px, then it ellipsizes) and the metadata wraps in what is
    /// left beside it, as the design's header; the wrapping line would otherwise take the width of two lines and
    /// cut the title.
    fn fit_title(&self, narrow: bool) {
        self.d_title.set_size_request(-1, -1);
        if narrow {
            let (_, natural, _, _) = self.d_title.measure(gtk::Orientation::Horizontal, -1);
            self.d_title.set_size_request(natural.min(240), -1);
        }
    }

    fn render_detail(self: &Rc<Self>, d: &Detail) {
        let det = &d.detail;
        self.d_title.set_text(&vm::trace_title(
            &det.row.name,
            det.row.agent_id.as_deref(),
            &vm::detail_tools(det),
        ));
        self.d_sub.set_text(&vm::detail_subtitle(det));
        self.fit_title(self.ctx.layout.get() == Layout::Narrow);
        clear(&self.d_chip);
        self.d_chip.append(&chip(&vm::provenance_chip(
            det.row.taint,
            det.row.provenance,
            det.trace.metadata.get("service").and_then(|v| v.as_str()),
            false,
        )));
        let notice = vm::progress_notice(det);
        if let Some((title, text, running)) = &notice {
            let (tone, icon) = if *running {
                (Tone::Info, "play")
            } else {
                (Tone::Warn, "alert")
            };
            self.d_progress.set(tone, icon, title, text);
        }
        self.d_progress.root.set_visible(notice.is_some());
        if self.sel_obs.get().is_none()
            || !det
                .observations
                .iter()
                .any(|o| Some(o.id) == self.sel_obs.get())
        {
            // the tool call that asked the person is the most telling, then the first tool call; else the root
            let mut obs: Vec<&train_core::Observation> = det.observations.iter().collect();
            obs.sort_by_key(|o| o.start_ns);
            let tool = |o: &&train_core::Observation| o.kind == train_core::ObsKind::Tool;
            let pick = obs
                .iter()
                .find(|o| {
                    tool(o)
                        && matches!(
                            o.approval,
                            Some(
                                train_core::Approval::Asked
                                    | train_core::Approval::Approved
                                    | train_core::Approval::Denied
                            )
                        )
                })
                .or_else(|| obs.iter().find(|o| tool(o)))
                .or_else(|| obs.iter().find(|o| o.parent_id.is_none()))
                .or_else(|| obs.first())
                .map(|o| o.id);
            self.sel_obs.set(pick);
        }
        self.render_tree(d);
        self.render_obs();
        clear(&self.scores_box);
        let chips = vm::detail_scores(&det.scores);
        if chips.is_empty() {
            self.scores_box
                .append(&label(tr("No score on this trace."), &["muted", "t12"]));
        } else {
            // the design's chips: 6 px apart, their lines 10 px apart when they wrap (narrow)
            let fl = widgets::Wrap::with_gaps(6, 10);
            for c in &chips {
                fl.add(&chip(c));
            }
            self.scores_box.append(&fl.root);
        }
        if !d.score_defs.is_empty() {
            let give = button(tr("Give a score"), Kind::Flat);
            give.set_widget_name("dar-pontuacao");
            give.set_halign(gtk::Align::Start);
            let (w, defs) = (Rc::downgrade(self), d.score_defs.clone());
            give.connect_clicked(move |_| {
                let Some(me) = w.upgrade() else { return };
                let Some(id) = me.selected.borrow().clone() else { return };
                let w = w.clone();
                super::write::give_score(&me.ctx, &id.clone(), &defs, move || {
                    let Some(me) = w.upgrade() else { return };
                    // the person may have opened another trace meanwhile
                    if me.selected.borrow().as_deref() == Some(id.as_str()) {
                        me.request_detail(&id);
                    }
                });
            });
            self.scores_box.append(&give);
        }
        // "Usar como candidato": what the curation would make of this trace under the person's rules
        let rules = train_store::config::Config::load(&self.ctx.data_dir).collection;
        let (eligible, why) = vm::candidate_view(det, &rules);
        self.d_candidate.set_sensitive(eligible);
        self.d_candidate.set_tooltip_text(Some(if eligible {
            tr("Cleans this trace of personal data and puts it in the review queue. Nothing is approved.")
        } else {
            why
        }));
    }

    /// "Usar como candidato": the opened trace through the curation, on a thread with its own connection.
    fn use_as_candidate(self: &Rc<Self>, b: &gtk::Button) {
        let Some(id) = self.selected.borrow().clone() else {
            return;
        };
        b.set_sensitive(false);
        let dir = self.ctx.data_dir.clone();
        let w = Rc::downgrade(self);
        crate::actions::spawn(
            move || queue_trace(&dir, &id),
            move |o| {
                let Some(me) = w.upgrade() else { return };
                match o {
                    Ok(m) => me.ctx.toast(&m, Tone::Ok),
                    Err(e) => me.ctx.toast(&e, Tone::Error),
                }
                me.d_candidate.set_sensitive(true);
            },
        );
    }

    fn render_tree(self: &Rc<Self>, d: &Detail) {
        let det = &d.detail;
        let rows = vm::flatten_tree(det, &self.collapsed.borrow());
        clear(&self.tree_rows);
        self.tree_bars.borrow_mut().clear();
        let layout = self.ctx.layout.get();
        let narrow = layout == Layout::Narrow;
        let (a, b) = vm::trace_span(det);
        for r in rows {
            let row = hbox(8);
            row.add_css_class("tree-row");
            if Some(r.id) == self.sel_obs.get() {
                row.add_css_class("selected");
            }
            // the indent of the level; a nested node with children carries its disclosure at the end of it (the
            // turn's root has none: the design's tree is always open at the top)
            let indent = hbox(0);
            let depth = r.depth as i32;
            let disclose = r.has_children && depth > 0;
            let pad = hbox(0);
            pad.set_size_request(1 + 14 * depth - if disclose { 14 } else { 0 }, -1);
            indent.append(&pad);
            row.append(&indent);
            if disclose {
                let disc = gtk::Button::new();
                disc.add_css_class("disclosure");
                disc.set_child(Some(&icon(
                    if r.collapsed { "right" } else { "down" },
                    10,
                    &[],
                )));
                disc.set_tooltip_text(Some(if r.collapsed {
                    tr("Expand")
                } else {
                    tr("Collapse")
                }));
                let w = Rc::downgrade(self);
                let id = r.id;
                disc.connect_clicked(move |_| {
                    if let Some(me) = w.upgrade() {
                        me.toggle_node(id);
                    }
                });
                indent.append(&disc);
            }
            let col = vbox(0);
            col.set_size_request(if narrow { 130 } else { 170 }, -1);
            col.set_hexpand(false);
            col.set_valign(gtk::Align::Center);
            let n = ellipsized(&r.name, &["medium", "t12"]);
            if r.error {
                n.add_css_class("error-fg");
            }
            col.append(&n);
            col.append(&ellipsized(&r.subtitle, &["muted", "t10"]));
            row.append(&col);
            let geom = Rc::new(Cell::new((r.offset, r.width)));
            let bar = widgets::cascade_bar(r.tone, r.running, geom, self.playhead.clone());
            bar.add_css_class("cascade-bar");
            let w = Rc::downgrade(self);
            let click = gtk::GestureClick::new();
            click.connect_pressed(move |g, _, x, _| {
                let Some(me) = w.upgrade() else { return };
                let width = g.widget().map(|w| w.width()).unwrap_or(1).max(1);
                me.seek(x / f64::from(width), a, b);
            });
            bar.add_controller(click);
            let w = Rc::downgrade(self);
            let drag = gtk::GestureDrag::new();
            drag.connect_drag_update(move |g, dx, _| {
                let Some(me) = w.upgrade() else { return };
                let Some((sx, _)) = g.start_point() else {
                    return;
                };
                let width = g.widget().map(|w| w.width()).unwrap_or(1).max(1);
                me.seek((sx + dx) / f64::from(width), a, b);
            });
            bar.add_controller(drag);
            self.tree_bars.borrow_mut().push(bar.clone());
            // the design's cascade is 360 px wide (160 narrow) and gives way when the panel is narrower: a
            // scroller without scrollbars around a box of that size measures the slot (natural 360, minimum
            // nothing), the bar is drawn over it; the medium layout gives the cascade what is left. (A picture of
            // that size grew with the row's height: it keeps its aspect when measured for a height.)
            let size = gtk::Box::new(gtk::Orientation::Horizontal, 0);
            size.set_size_request(if narrow { 160 } else { 360 }, widgets::CASCADE_AREA);
            let sizer = gtk::ScrolledWindow::new();
            sizer.set_policy(gtk::PolicyType::External, gtk::PolicyType::Never);
            sizer.set_propagate_natural_width(true);
            sizer.set_can_target(false);
            sizer.set_focusable(false);
            sizer.set_child(Some(&size));
            let slot = gtk::Overlay::new();
            slot.set_size_request(-1, widgets::CASCADE_AREA);
            slot.set_child(Some(&sizer));
            bar.set_hexpand(false);
            slot.add_overlay(&bar);
            slot.set_hexpand(layout == Layout::Medium);
            slot.set_valign(gtk::Align::Center);
            row.append(&slot);
            if !narrow {
                // proportional figures, as the design's ("1,1 s" is narrower than "3,8 s")
                let du = label(&r.duration, &["text2", "t11"]);
                du.set_size_request(70, -1);
                du.set_wrap(true); // "em andamento" takes two lines, as the design draws it
                du.set_max_width_chars(9);
                row.append(&du);
            }
            if self.ctx.layout.get() == Layout::Wide {
                let tk = label(&r.tokens, &["muted", "t11"]);
                tk.set_size_request(40, -1);
                row.append(&tk);
            }
            let w = Rc::downgrade(self);
            let id = r.id;
            let click = gtk::GestureClick::new();
            click.connect_released(move |_, _, _, _| {
                if let Some(me) = w.upgrade() {
                    me.select_obs(id);
                }
            });
            col.add_controller(click);
            row.set_widget_name(&format!("o-{}", r.id.to_hex()));
            self.tree_rows.append(&row);
        }
    }

    fn toggle_node(self: &Rc<Self>, id: SpanId) {
        let collapsing = !self.collapsed.borrow().contains(&id);
        let Some(d) = self.detail.borrow().clone() else {
            return;
        };
        if collapsing {
            // spring the descendants closed, then rebuild without them
            let before = vm::flatten_tree(&d.detail, &self.collapsed.borrow());
            let mut inside = HashSet::new();
            inside.insert(id);
            let mut hide = Vec::new();
            for r in &before {
                if let Some(p) = r.parent {
                    if inside.contains(&p) {
                        inside.insert(r.id);
                        hide.push(r.id.to_hex());
                    }
                }
            }
            self.collapsed.borrow_mut().insert(id);
            let mut c = self.tree_rows.first_child();
            while let Some(w) = c {
                let next = w.next_sibling();
                if hide.iter().any(|h| w.widget_name() == format!("o-{h}")) {
                    self.ctx.anims.reveal(&w, false);
                }
                c = next;
            }
            let me = Rc::downgrade(self);
            glib::timeout_add_local_once(std::time::Duration::from_millis(260), move || {
                if let Some(me) = me.upgrade() {
                    if let Some(d) = me.detail.borrow().clone() {
                        me.render_tree(&d);
                    }
                }
            });
        } else {
            let before: HashSet<String> = vm::flatten_tree(&d.detail, &self.collapsed.borrow())
                .iter()
                .map(|r| r.id.to_hex())
                .collect();
            self.collapsed.borrow_mut().remove(&id);
            self.render_tree(&d);
            let mut c = self.tree_rows.first_child();
            while let Some(w) = c {
                let name = w.widget_name();
                if !before.contains(name.trim_start_matches("o-")) {
                    w.set_visible(false);
                    self.ctx.anims.reveal(&w, true);
                }
                c = w.next_sibling();
            }
        }
    }

    /// The read head: selects the deepest observation running at that point of the cascade.
    fn seek(self: &Rc<Self>, frac: f64, a: i64, b: i64) {
        let frac = frac.clamp(0.0, 1.0);
        self.playhead.set(frac);
        let t = a + ((b - a) as f64 * frac) as i64;
        let pick = self.detail.borrow().as_ref().and_then(|d| {
            let rows = vm::flatten_tree(&d.detail, &self.collapsed.borrow());
            rows.iter()
                .filter(|r| {
                    d.detail
                        .observations
                        .iter()
                        .find(|o| o.id == r.id)
                        .is_some_and(|o| o.start_ns <= t && t <= o.end_ns.max(o.start_ns))
                })
                .max_by_key(|r| r.depth)
                .map(|r| r.id)
        });
        for bar in self.tree_bars.borrow().iter() {
            bar.queue_draw();
        }
        if let Some(id) = pick {
            if Some(id) != self.sel_obs.get() {
                self.select_obs(id);
            }
        }
    }

    fn select_obs(self: &Rc<Self>, id: SpanId) {
        if self.sel_obs.get() != Some(id) {
            self.expanded_content.set(false);
        }
        self.sel_obs.set(Some(id));
        let mut c = self.tree_rows.first_child();
        let want = format!("o-{}", id.to_hex());
        while let Some(w) = c {
            if w.widget_name() == want {
                w.add_css_class("selected");
            } else {
                w.remove_css_class("selected");
            }
            c = w.next_sibling();
        }
        self.render_obs();
    }

    fn render_obs(self: &Rc<Self>) {
        clear(&self.obs_card);
        let Some(d) = self.detail.borrow().clone() else {
            return;
        };
        let Some(id) = self.sel_obs.get() else { return };
        let raw = self.raw_view.get();
        let Some(v) = vm::observation_view_as(&d.detail, id, self.expanded_content.get(), !raw)
        else {
            return;
        };
        let shown = matches!(v.content, ContentView::Shown { .. });
        // the title, with what the facts row used to say (duration, access, level…) on hover when the content shows
        let head = hbox(8);
        let title = ellipsized(&v.title, &["card-title"]);
        let mut tip: Vec<String> = vec![v.kind.clone()];
        tip.extend(v.facts.iter().map(|(k, val)| format!("{k}: {val}")));
        title.set_tooltip_text(Some(&tip.join("\n")));
        head.append(&title);
        let w = Rc::downgrade(self);
        let (seg, btns) = segmented(&[tr("Clean"), tr("Raw")], move |i| {
            let Some(me) = w.upgrade() else { return };
            if me.raw_view.get() != (i == 1) {
                me.raw_view.set(i == 1);
                // (rebuilt after the click: the control is part of what is rebuilt)
                let w = Rc::downgrade(&me);
                glib::idle_add_local_once(move || {
                    if let Some(me) = w.upgrade() {
                        me.render_obs();
                    }
                });
            }
        });
        btns[0].set_tooltip_text(Some(tr(
            "As the personal-data cleaning leaves it, before the approval queue.",
        )));
        btns[1].set_tooltip_text(Some(tr("As recorded, only in this store.")));
        if raw {
            btns[1].set_active(true);
        }
        seg.set_visible(shown);
        head.append(&seg);
        self.obs_card.append(&head);
        if shown && raw {
            let banner = Banner::new(
                Tone::Warn,
                "alert",
                tr("Raw content, only in this store"),
                tr("It may contain personal data. Nothing here goes into a dataset: cleaning runs before the queue."),
            );
            self.obs_card.append(&banner.root);
        }
        // the content's own warnings (outside content); where it came from otherwise reads in the tree
        let warnings: Vec<&Chip> = v.chips.iter().filter(|c| c.tone == Tone::Error).collect();
        if !warnings.is_empty() {
            let fl = widgets::Wrap::new(6);
            for c in warnings {
                fl.add(&chip(c));
            }
            self.obs_card.append(&fl.root);
        }
        let mut copy_text = String::new();
        let facts_inline = !shown;
        match &v.content {
            ContentView::Shown {
                input,
                output,
                truncated,
                ..
            } => {
                for (title, blocks) in [(tr("Input"), input), (tr("Output"), output)] {
                    if blocks.is_empty() {
                        continue;
                    }
                    self.obs_card.append(&label(title, &["block-label"]));
                    let lone = blocks.len() == 1;
                    for bl in blocks {
                        let row = vbox(2);
                        if !(lone && bl.default_label()) {
                            row.append(&label(&bl.label, &["dim", "t10"]));
                        }
                        let text = if bl.cut {
                            format!(
                                "{} {}",
                                trf(
                                    "[large content: {total} characters, showing the first {n}]",
                                    &[
                                        ("total", vm::thousands(bl.total as i64)),
                                        ("n", vm::shown_chars(bl).to_string()),
                                    ],
                                ),
                                bl.text
                            )
                        } else {
                            bl.text.clone()
                        };
                        row.append(&content_text(&text, !raw, bl.cut));
                        self.obs_card.append(&row);
                        copy_text.push_str(&bl.text);
                        copy_text.push('\n');
                    }
                }
                if *truncated {
                    let (shown_n, total) = input
                        .iter()
                        .chain(output.iter())
                        .filter(|b| b.cut)
                        .max_by_key(|b| b.total)
                        .map_or((0, 0), |b| (vm::shown_chars(b), b.total));
                    let line = hbox(8);
                    let ex = button(tr("Expand all"), Kind::Flat);
                    let w = Rc::downgrade(self);
                    ex.connect_clicked(move |_| {
                        if let Some(me) = w.upgrade() {
                            me.expanded_content.set(true);
                            me.render_obs();
                        }
                    });
                    line.append(&ex);
                    line.append(&label(
                        &trf(
                            "cut at {n} of {total} characters",
                            &[
                                ("n", shown_n.to_string()),
                                ("total", vm::thousands(total as i64)),
                            ],
                        ),
                        &["dim", "t11"],
                    ));
                    self.obs_card.append(&line);
                }
            }
            ContentView::MetadataOnly { facts } => {
                let t = widgets::wrapping(
                    tr("Metadata only: the producer recorded this turn without content (privacy mode). No text was kept; this is what was:"),
                    &["text2", "t12"],
                );
                self.obs_card.append(&t);
                for (k, val) in facts {
                    self.obs_card.append(&widgets::kv(k, val));
                }
            }
            ContentView::Secret => {
                self.obs_card.append(&widgets::wrapping(
                    tr("Secret: this call, or its turn, was marked secret, so nothing of its content was kept."),
                    &["text2", "t12"],
                ));
            }
            ContentView::Pending | ContentView::Cut => {
                let t = if v.content == ContentView::Pending {
                    tr("Content when it ends.")
                } else {
                    tr("The turn was cut before its end, so its content is hidden. It is erased if the end does not arrive within 24 hours.")
                };
                self.obs_card.append(&widgets::wrapping(t, &["muted", "t12"]));
            }
            ContentView::Waiting => {
                let t = tr("Waiting for the call it belongs to: its content appears when that one arrives, and is removed if it does not.");
                self.obs_card.append(&widgets::wrapping(t, &["muted", "t12"]));
            }
            ContentView::Outside(n) => {
                let t = trf(
                    "Outside the turn: it does not come from its root, so its content was not kept. In this trace: {n}",
                    &[("n", n.to_string())],
                );
                self.obs_card.append(&widgets::wrapping(&t, &["muted", "t12"]));
            }
            ContentView::Empty => {
                self.obs_card.append(&widgets::wrapping(
                    tr("No content was kept for this observation."),
                    &["muted", "t12"],
                ));
            }
        }
        // without content to read, the facts are what there is; a failure always says why
        let failed = v.facts.iter().find(|(k, _)| k == tr("status"));
        if facts_inline || failed.is_some() {
            let facts = widgets::Wrap::new(16);
            for (k, val) in &v.facts {
                if !facts_inline && k != tr("status") {
                    continue;
                }
                let f = hbox(6);
                f.append(&label(k, &["kv-key"]));
                f.append(&label(val, &["kv-value"]));
                facts.add(&f);
            }
            self.obs_card.append(&facts.root);
        }
        for l in &v.links {
            let b = gtk::Button::with_label(&l.text);
            b.add_css_class("link");
            b.set_halign(gtk::Align::Start);
            let w = Rc::downgrade(self);
            let target = l.target;
            b.connect_clicked(move |_| {
                if let Some(me) = w.upgrade() {
                    me.select_obs(target);
                }
            });
            self.obs_card.append(&b);
        }
        // while the content is cut the card ends with "Expandir tudo" (the design): copying a preview would copy
        // less than there is, and the approval line comes back with the whole content
        let cut_now = matches!(
            &v.content,
            ContentView::Shown {
                truncated: true,
                ..
            }
        );
        let bottom = hbox(8);
        if shown && !cut_now {
            let copy = button(tr("Copy"), Kind::Flat);
            let text = copy_text.clone();
            copy.connect_clicked(move |b| {
                b.clipboard().set_text(&text);
            });
            bottom.append(&copy);
        }
        if let Some(a) = v.approval.as_ref().filter(|_| !cut_now) {
            bottom.append(&ellipsized(a, &["dim", "t11"]));
        }
        if bottom.first_child().is_some() {
            self.obs_card.append(&bottom);
        }
    }

    fn toggle_drawer(self: &Rc<Self>, open: bool) {
        let pos = self.drawer_pos.clone();
        let from = pos.get();
        let to = if open { 1.0 } else { 0.0 };
        if (from - to).abs() < 1e-3 {
            if !open {
                self.drawer.set_visible(false);
                self.drawer_scrim.set_visible(false);
            }
            return;
        }
        self.drawer.set_visible(true);
        self.drawer_scrim.set_visible(open);
        let ov = self.drawer_overlay.clone();
        let dr = self.drawer.clone();
        let reduced = crate::motion::reduced();
        if reduced {
            // "Desliza 40 px e some em 90 ms"
            pos.set(if open {
                crate::motion::REDUCED_SLIDE_PX / 300.0
            } else {
                to
            });
            ov.queue_allocate();
            if open {
                pos.set(1.0);
                self.ctx.anims.fade_in(&dr);
            } else {
                dr.set_visible(false);
            }
            ov.queue_allocate();
            return;
        }
        self.ctx
            .anims
            .spring(from, to, crate::motion::SMOOTH, move |p| {
                pos.set(p);
                ov.queue_allocate();
                if !open && p <= 0.001 {
                    dr.set_visible(false);
                }
            });
    }

    fn on_sessions(self: &Rc<Self>, r: Answer<Vec<Session>>) {
        let list = r.unwrap_or_default();
        if *self.sessions.borrow() == list && self.sess_list.first_child().is_some() {
            return;
        }
        while let Some(c) = self.sess_list.first_child() {
            self.sess_list.remove(&c);
        }
        let now = crate::vm::now_ns();
        for s in &list {
            let col = vbox(1);
            col.add_css_class("litem");
            col.add_css_class("session-item");
            col.append(&ellipsized(
                &format!(
                    "{} · {}",
                    vm::short_session(&s.id),
                    vm::day_clock(s.first_ns, now)
                ),
                &["medium", "t12"],
            ));
            let open = now - s.last_ns < 30 * 60 * NS_PER_SEC;
            let note = if open {
                trf("{n} traces · open", &[("n", vm::thousands(s.trace_count))])
            } else {
                trf("{n} traces", &[("n", vm::thousands(s.trace_count))])
            };
            col.append(&label(&note, &["muted", "t11"]));
            let r = gtk::ListBoxRow::new();
            r.set_child(Some(&col));
            self.sess_list.append(&r);
        }
        if list.is_empty() {
            let r = gtk::ListBoxRow::new();
            r.set_child(Some(&widgets::empty_state(
                "tree",
                tr("No session yet"),
                tr("A session is a conversation or task of the agent, with its turns."),
                None,
            )));
            r.set_activatable(false);
            self.sess_list.append(&r);
        }
        let first = list.first().map(|s| s.id.clone());
        *self.sessions.borrow_mut() = list;
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        if self.sess_selected.borrow().is_none() && !narrow {
            if let Some(id) = first {
                self.select_session(&id);
            }
        } else if let Some(id) = self.sess_selected.borrow().clone() {
            self.mark_session(&id);
        }
    }

    fn mark_session(&self, id: &str) {
        let idx = self.sessions.borrow().iter().position(|s| s.id == id);
        if let Some(r) = idx.and_then(|i| self.sess_list.row_at_index(i as i32)) {
            self.sess_list.select_row(Some(&r));
        }
    }

    fn select_session(self: &Rc<Self>, id: &str) {
        *self.sess_selected.borrow_mut() = Some(id.to_owned());
        self.mark_session(id);
        self.sess_title
            .set_text(&trf("Session {id}", &[("id", vm::short_session(id))]));
        self.sess_sub.set_text("");
        clear(&self.sess_open);
        clear(&self.sess_rows);
        let (sk, _) = widgets::skeleton(4);
        self.sess_rows.append(&sk);
        self.ctx.send(Req::SessionTraces { id: id.to_owned() });
        self.apply_layout(self.ctx.layout.get());
    }

    fn on_session_traces(self: &Rc<Self>, id: &str, r: Answer<data::SessionTraces>) {
        let data::SessionTraces { items, split } = r.unwrap_or_default();
        clear(&self.sess_rows);
        clear(&self.sess_open);
        let now = crate::vm::now_ns();
        // newest first, as the trace list
        if let (Some(last), Some(first)) = (items.first(), items.last()) {
            let mut sub = trf(
                "started {time} · {n} traces",
                &[
                    ("time", vm::session_clock(first.row.start_ns, now)),
                    ("n", vm::thousands(items.len() as i64)),
                ],
            );
            if let Some(sp) = &split {
                sub.push_str(" · ");
                sub.push_str(&trf("split: {split}", &[("split", vm::split_name(sp))]));
            }
            self.sess_sub.set_text(&sub);
            if now - last.row.end_ns.max(last.row.start_ns) < 30 * 60 * NS_PER_SEC
                || last.row.state == RunState::Running
            {
                self.sess_open
                    .append(&chip(&Chip::new(tr("open"), Tone::Info).icon("play")));
            }
        }
        for it in &items {
            let rv = vm::row_view(it);
            let row = hbox(0);
            row.add_css_class("session-trace");
            let dot = hbox(0);
            dot.add_css_class("dot");
            dot.set_valign(gtk::Align::Center);
            row.append(&dot);
            // the design's columns: the time 10 px after the dot, the name 15 px after the time's 39 px
            let time = label(&vm::clock_hm(it.row.start_ns), &["muted", "t11"]);
            time.set_margin_start(10);
            time.set_size_request(39, -1);
            // the texts sit on the chip's top line, as the design draws the row; the smaller time sits on the name's
            // baseline, 1 px lower (measured on both Sessões golds)
            time.set_valign(gtk::Align::Start);
            time.set_margin_top(1);
            time.set_xalign(0.0);
            row.append(&time);
            let name = ellipsized(&rv.name, &["medium", "t12"]);
            name.set_margin_start(15);
            name.set_hexpand(true);
            name.set_valign(gtk::Align::Start);
            row.append(&name);
            row.append(&chip(&vm::session_trace_chip(it)));
            let b = gtk::Button::new();
            b.add_css_class("flat");
            b.add_css_class("session-trace-button");
            b.set_child(Some(&row));
            let ctx = self.ctx.clone();
            let tid = rv.id_hex.clone();
            b.connect_clicked(move |_| ctx.go(Nav::OpenTrace(tid.clone())));
            self.sess_rows.append(&b);
        }
        if items.is_empty() {
            self.sess_rows.append(&label(
                &trf(
                    "No trace left in session {id}.",
                    &[("id", vm::short_session(id))],
                ),
                &["muted", "t12"],
            ));
        } else {
            let b = widgets::Banner::new(
                Tone::Info,
                "info",
                tr("A session is never split"),
                &trf(
                    "All the traces of {id} stay on the same side of the training/validation split.",
                    &[("id", vm::short_session(id))],
                ),
            );
            b.root.set_margin_top(2);
            b.root.add_css_class("plain");
            self.sess_rows.append(&b.root);
        }
    }

    fn render_generations(&self) {
        clear(&self.gen_head);
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        // the design's columns (the observation takes the rest of the line)
        let cols: Vec<(&str, Option<i32>)> = if narrow {
            vec![
                (tr("Time"), Some(60)),
                (tr("Observation"), None),
                (tr("Latency"), Some(70)),
            ]
        } else {
            vec![
                (tr("Time"), Some(64)),
                (tr("Observation"), None),
                (tr("Model"), Some(100)),
                (tr("Tokens (in/out)"), Some(130)),
                (tr("Latency"), Some(70)),
                (tr("Tokens/s"), Some(70)),
                (tr("Cost"), Some(60)),
            ]
        };
        for (t, w) in &cols {
            let l = ellipsized(t, &[]);
            if let Some(w) = w {
                l.set_hexpand(false);
                l.set_size_request(*w, -1);
            }
            self.gen_head.append(&l);
        }
        clear(&self.gen_rows);
        let rows = self.gen_data.borrow();
        for g in rows.iter().take(200) {
            let r = hbox(8);
            r.add_css_class("trow");
            r.add_css_class("gen-row");
            let tps = if g.duration_ns > 0 && g.tok_out > 0 {
                vm::decimal(g.tok_out as f64 / (g.duration_ns as f64 / 1e9), 0)
            } else {
                "—".into()
            };
            let cells: Vec<String> = if narrow {
                vec![
                    vm::clock(g.start_ns),
                    gen_title(g),
                    call_latency(g.duration_ns),
                ]
            } else {
                vec![
                    vm::clock(g.start_ns),
                    gen_title(g),
                    g.model.clone().unwrap_or_else(|| "—".into()),
                    format!("{} / {}", vm::thousands(g.tok_in), vm::thousands(g.tok_out)),
                    call_latency(g.duration_ns),
                    tps,
                    if g.cost > 0.0 {
                        // imported traces carry the cost in dollars (Langfuse's calculated cost)
                        format!("$ {}", vm::decimal(g.cost, 4))
                    } else {
                        tr("$0").to_owned()
                    },
                ]
            };
            for ((_, w), text) in cols.iter().zip(cells) {
                let l = match w {
                    Some(px) => {
                        // proportional figures, as the design draws every column
                        let l = ellipsized(&text, &["t12"]);
                        l.set_hexpand(false);
                        l.set_size_request(*px, -1);
                        l
                    }
                    None => ellipsized(&text, &["t12"]),
                };
                r.append(&l);
            }
            let b = gtk::Button::new();
            b.add_css_class("flat");
            b.add_css_class("trow-button");
            b.set_child(Some(&r));
            let ctx = self.ctx.clone();
            let id = g.trace_id_hex.clone();
            b.connect_clicked(move |_| ctx.go(Nav::OpenTrace(id.clone())));
            self.gen_rows.append(&b);
        }
        if rows.is_empty() {
            self.gen_rows.append(&widgets::empty_state(
                "cpu",
                tr("No model call in this period"),
                tr("Each call of the agent to a model shows up here with its tokens and latency."),
                None,
            ));
        }
        let now = crate::vm::now_ns();
        let week = self.gen_period.get();
        let (from, bucket) = if week {
            (now - 7 * NS_PER_DAY, 6 * 3600 * NS_PER_SEC)
        } else {
            (data::local_day_start(now), 3600 * NS_PER_SEC)
        };
        self.latency_title.set_text(if week {
            tr("Latency (ms) every 6 hours")
        } else {
            tr("Latency (ms) per hour")
        });
        *self.latency.borrow_mut() = data::from_first_call(data::latency_series(&rows, from, now, bucket));
        self.latency_area.queue_draw();
    }

    /// The score cards: 260 px each, as many per line as fit (the narrow window: one of 400 px, never wider than
    /// the line), or the empty state across the page.
    fn layout_scores(&self) {
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        if self.scores_empty.get() {
            self.scores.set_mode(None, 240);
        } else if narrow {
            self.scores.set_mode(Some(400), 400);
        } else {
            self.scores.set_mode(Some(260), 260);
        }
        self.score_bars_width.set(if narrow { 360 } else { 200 });
    }

    fn on_scores(self: &Rc<Self>, r: Answer<Vec<ScoreSeries>>) {
        while let Some(c) = self.scores.flow.first_child() {
            self.scores.flow.remove(&c);
        }
        let mut list = r.unwrap_or_default();
        self.scores_empty.set(list.is_empty());
        self.layout_scores();
        if list.is_empty() {
            self.scores.add(&widgets::empty_state(
                "gauge",
                tr("No score in the last 7 days"),
                tr("Approvals, denials, undo and thumbs of the agent become scores by themselves (automatic signals)."),
                None,
            ));
            return;
        }
        // the automatic signals first, the person's own scores last
        let rank = |s: train_core::ScoreSource| match s {
            train_core::ScoreSource::Signal => 0,
            train_core::ScoreSource::Eval => 1,
            train_core::ScoreSource::Api => 2,
            train_core::ScoreSource::Imported => 3,
            train_core::ScoreSource::Annotation => 4,
        };
        list.sort_by(|a, b| rank(a.source).cmp(&rank(b.source)).then_with(|| a.name.cmp(&b.name)));
        for s in list {
            // the design: 6 px from the title to the bars, 5 px from the bars to the note
            let c = vbox(5);
            c.add_css_class("card");
            let head = hbox(6);
            head.set_margin_bottom(1);
            let name = match s.name.as_str() {
                "approval" => tr("person approved").to_owned(),
                "tool_approval" => tr("tool approved by the person").to_owned(),
                "undo" => tr("undone").to_owned(),
                "thumbs" => tr("thumbs up/down").to_owned(),
                "edited" => tr("edited by the person").to_owned(),
                "quality" => tr("quality (0–1)").to_owned(),
                other => other.to_owned(),
            };
            head.append(&ellipsized(&name, &["card-title"]));
            let source = match s.source {
                train_core::ScoreSource::Signal => {
                    Chip::new(tr("automatic"), Tone::Neutral).tip(vm::score_source(s.source))
                }
                // the curation's quality is one number made of the trace's signals (train_curate::quality)
                train_core::ScoreSource::Eval if s.name == "quality" => {
                    Chip::new(tr("composite"), Tone::Neutral).tip(vm::score_source(s.source))
                }
                other => Chip::new(vm::score_source(other), Tone::Neutral),
            };
            head.append(&chip(&source));
            c.append(&head);
            let values = Rc::new(RefCell::new(s.per_day.iter().map(|x| *x as f64).collect()));
            c.append(&widgets::bars(values, self.score_bars_width.clone(), 40));
            c.append(&label(tr("distribution · last 7 days"), &["dim", "t11"]));
            // the counts the bars draw, on hover
            let mut tip = trf("{n} in 7 days · per day", &[("n", vm::thousands(s.total))]);
            if let Some(m) = s.mean {
                tip = format!("{tip} · {} {}", tr("mean"), vm::decimal(m, 2));
            }
            c.set_tooltip_text(Some(&tip));
            self.scores.add(&c);
        }
    }
}

/// The latency of a model call as the generations table reads it: tenths of a second from 0,1 s (`0,9 s`,
/// `1,1 s`), milliseconds below.
fn call_latency(ns: i64) -> String {
    if (100_000_000..60_000_000_000).contains(&ns) {
        format!("{}\u{a0}s", vm::decimal(ns as f64 / 1e9, 1))
    } else {
        vm::duration(ns)
    }
}

/// A model call as the generations table names it: the call, and the trace when it has a name of its own.
fn gen_title(g: &GenRow) -> String {
    match g.trace_name.as_str() {
        "" | "kalango.turn" => g.name.clone(),
        t => format!("{} · {t}", g.name),
    }
}

/// A piece of content in the observation card: monospace and wrapping; in the cleaned view the cleaning's markers
/// (`<EMAIL_1>`) show as chips inside the text.
///
/// A short plain piece is one label (it keeps the text's own spaces). A marked piece, or one cut to its preview
/// (`cut`), is laid out as the design draws it: a wrap of three-word chunks 3 px apart, the markers chunks of their
/// own, lines 4 px apart (each 16 px, 18 px where a marker is).
fn content_text(text: &str, clean: bool, cut: bool) -> gtk::Widget {
    let runs = if clean {
        vm::marker_runs(text)
    } else {
        Vec::new()
    };
    let marked = runs.iter().any(|(marker, _)| *marker);
    // the design's lines are 16 px boxes 4 px apart (a 20 px pitch): one label at a 20 px line height, its first and
    // last half-leadings taken back by the margins (style.rs, "content-lines"); one label keeps the text's own advances
    if !marked && !cut {
        let t = label(text, &["content-text", "content-lines"]);
        t.set_wrap(true);
        t.add_css_class("wrap");
        t.set_wrap_mode(gtk::pango::WrapMode::WordChar);
        t.set_selectable(true);
        t.set_max_width_chars(40);
        t.set_hexpand(true);
        return t.upcast();
    }
    let runs = if marked { runs } else { vec![(false, text)] };
    let flow = widgets::Wrap::with_gaps(3, 4);
    for (marker, piece) in runs {
        if marker {
            // the chip's box holds the text, so its border and fill stay on whole pixels when the text is placed
            // at a fraction of a pixel (the capture's text nudge)
            let m = hbox(0);
            m.add_css_class("pii-marker");
            m.add_css_class("chunk");
            m.append(&label(piece, &["content-text"]));
            m.set_valign(gtk::Align::Center);
            m.set_tooltip_text(Some(tr(
                "Replaced by the personal-data cleaning: the dataset gets this marker, never the value.",
            )));
            flow.add(&m);
            continue;
        }
        for chunk in vm::word_chunks(piece, 3) {
            flow.add(&label(&chunk, &["content-text", "content-chunk"]));
        }
    }
    flow.root.upcast()
}

/// "Usar como candidato": one trace through the curation, as "Gerar candidatos" does for every trace: its candidates
/// are cleaned of personal data and wait in the review queue ("uso-proprio"; the person's decisions on tools go to
/// "aprovacoes"). Nothing is approved here.
fn queue_trace(dir: &std::path::Path, id: &str) -> crate::actions::Outcome {
    use train_core::privacy::{Candidate, Item, Scrubbed};
    use train_core::DatasetKind;
    use train_curate::pipeline::{enqueue, scrub_candidate};
    let err = |e: train_store::StoreError| e.to_string();
    train_store::paths::ensure_private_dir(dir).map_err(err)?;
    let config = train_store::config::Config::load(dir);
    let mut s = train_store::Store::open_with(dir, config.store_options()).map_err(err)?;
    let Some(detail) = s.get_trace(id).map_err(err)? else {
        return Err(tr("This trace is not here anymore").to_owned());
    };
    let rules = config.collection;
    let ex = train_curate::candidates::extract(&detail, &rules, &[]);
    if ex.sft.is_empty() && ex.kto.is_empty() {
        return Err(
            tr("Nothing in this trace makes a candidate under the collection rules.").to_owned(),
        );
    }
    let mut version = |name: &str, kind: DatasetKind| -> Result<i64, String> {
        let ds = match s.dataset_by_name(name).map_err(err)? {
            Some(d) => d,
            None => s.create_dataset(name, kind, None).map_err(err)?,
        };
        Ok(s.latest_version(ds.id).map_err(err)?.id)
    };
    let sft = version("uso-proprio", DatasetKind::Sft)?;
    let kto = version("aprovacoes", DatasetKind::Kto)?;
    let scrubber = train_curate::PiiScrubber::new().with_system_identity();
    // what already made an item stays as it is (a second click queues nothing twice)
    let fresh = |s: &train_store::Store,
                 list: Vec<Item<Candidate>>|
     -> Result<Vec<Item<Scrubbed>>, String> {
        let mut out = Vec::new();
        for c in list {
            if let Some(o) = c.meta().source_obs {
                if s.has_item_from(o).map_err(err)? {
                    continue;
                }
            }
            out.push(scrub_candidate(c, &scrubber));
        }
        Ok(out)
    };
    let sft_items = fresh(&s, ex.sft)?;
    let kto_items = fresh(&s, ex.kto)?;
    if sft_items.is_empty() && kto_items.is_empty() {
        return Ok(tr("This trace is already in the review queue.").to_owned());
    }
    let t = rules.thresholds;
    let (q1, r1) = enqueue(&mut s, sft, sft_items, t.duplicate, t.quality).map_err(err)?;
    // (a denial is a useful negative example: KTO items are not held to the quality floor)
    let (q2, r2) = enqueue(&mut s, kto, kto_items, t.duplicate, 0.0).map_err(err)?;
    Ok(trf(
        "{n} new items in the queue ({r} set aside as duplicates or low quality).",
        &[
            ("n", vm::thousands((q1 + q2) as i64)),
            ("r", vm::thousands((r1 + r2) as i64)),
        ],
    ))
}

/// The inspector ("Metadados" and what the curation makes of it) of an opened trace.
fn fill_inspector(panel: &gtk::Box, d: Option<&Detail>, ctx: &Rc<Ctx>) {
    clear(panel);
    let header = hbox(8);
    header.add_css_class("panel-header");
    header.append(&label(tr("Metadata"), &["panel-title"]));
    panel.append(&header);
    let body = vbox(10);
    body.add_css_class("panel-body");
    body.add_css_class("inspector-body");
    let Some(d) = d else {
        body.append(&label(tr("Choose a trace."), &["muted", "t12"]));
        panel.append(&body);
        return;
    };
    let kv = vbox(6);
    kv.add_css_class("card");
    kv.add_css_class("inspector-kv");
    let session_key = tr("Session");
    for (k, v) in vm::inspector(d) {
        let row = widgets::kv(&k, &v);
        // the session opens on a click (the design has no separate link)
        if k == session_key {
            if let Some(sid) = d.detail.row.session_id.clone() {
                let ctx = ctx.clone();
                let click = gtk::GestureClick::new();
                click.connect_released(move |_, _, _, _| ctx.go(Nav::Session(sid.clone())));
                row.add_controller(click);
                row.set_cursor_from_name(Some("pointer"));
                row.set_tooltip_text(Some(tr("See the session")));
            }
        }
        kv.append(&row);
    }
    body.append(&kv);
    let cur = vbox(6);
    cur.add_css_class("card");
    cur.append(&label(tr("Candidate"), &["card-title"]));
    let rules = train_store::config::Config::load(&ctx.data_dir).collection;
    let (_, text) = vm::candidate_view(&d.detail, &rules);
    cur.append(&widgets::wrapping(text, &["text2", "t12"]));
    body.append(&cur);
    let sw = gtk::ScrolledWindow::new();
    sw.set_hscrollbar_policy(gtk::PolicyType::Never);
    sw.set_vexpand(true);
    sw.set_child(Some(&body));
    panel.append(&sw);
}
