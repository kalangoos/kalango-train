//! Treino › Laboratório de treino: the line from a trace to the agent's model (`crate::lab`), its working station pulsing,
//! and beside it the panel of the station that was picked. Where the ten do not fit in two rows, they are one column.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Duration;

use gtk::glib;
use gtk::prelude::*;

use super::cycle::{card_title, empty_page, mark, padded, plain_card, CyclePage};
use super::settings::background;
use super::traces::{panel, scrolled};
use super::widgets::{self, button, ellipsized, hbox, icon, label, rounded, set_rgba, token, vbox, wrapping, Kind};
use super::{Ctx, Layout, Nav, Section};
use crate::i18n::tr;
use crate::lab::{self, Link, Node, Seen, State, Station, To};
use crate::monitor::Stop;
use crate::vm::Tone;
use crate::vm_curation::DataView;

/// A station in the two rows, and the least room between two of them.
const WIDTH: i32 = 172;
const GAP: i32 = 40;
/// Beside the last station, for the pulse of the one that works.
const ROOM: i32 = 8;
/// Between the first row and the second.
const DROP: i32 = 166;

struct Page {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    nodes: RefCell<Option<Result<Vec<Node>, String>>>,
    picked: Cell<Option<Station>>,
    /// The panel in the place of the line, in a narrow window.
    inside: Cell<bool>,
    reading: Cell<bool>,
    /// Whether the two rows fit in the room the line got.
    rows: Cell<bool>,
    scroll: RefCell<Option<gtk::ScrolledWindow>>,
}

pub fn lab_page(ctx: &Rc<Ctx>) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let me = Rc::new(Page {
        ctx: ctx.clone(),
        root: root.clone(),
        nodes: RefCell::default(),
        picked: Cell::default(),
        inside: Cell::default(),
        reading: Cell::default(),
        rows: Cell::new(true),
        scroll: RefCell::default(),
    });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.read();
        }
    });
    let w = Rc::downgrade(&me);
    glib::timeout_add_local(Duration::from_secs(5), move || {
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

fn tone_class(s: State) -> &'static str {
    match s {
        State::Working => "accent",
        State::Ready => "ok",
        State::Attention => "warn",
        State::Idle => "idle",
    }
}

fn state_mark(s: State, with_icon: bool) -> gtk::Box {
    let (text, tone, icon) = match s {
        State::Working => (tr("in progress"), Tone::Accent, Some("play")),
        State::Ready => (tr("ready"), Tone::Ok, Some("check")),
        State::Attention => (tr("attention"), Tone::Warn, Some("alert")),
        State::Idle => (tr("idle"), Tone::Neutral, None),
    };
    mark(text, tone, icon.filter(|_| with_icon))
}

/// The dot in a ring of the station that works.
fn dot() -> gtk::DrawingArea {
    let d = gtk::DrawingArea::new();
    d.set_content_width(14);
    d.set_content_height(14);
    d.set_valign(gtk::Align::Center);
    d.set_draw_func(|w, cr, _, _| {
        set_rgba(cr, &token(w, "k_accent"), 1.0);
        cr.set_line_width(1.3);
        cr.arc(7.0, 7.0, 6.2, 0.0, std::f64::consts::TAU);
        let _ = cr.stroke();
        cr.arc(7.0, 7.0, 3.2, 0.0, std::f64::consts::TAU);
        let _ = cr.fill();
    });
    d
}

impl Page {
    fn read(self: &Rc<Self>) {
        if self.reading.replace(true) {
            return;
        }
        let dir = self.ctx.data_dir.clone();
        let me = Rc::downgrade(self);
        background(
            move || lab::read(&dir).map(|s: Seen| lab::nodes(&s)),
            move |nodes| {
                let Some(me) = me.upgrade() else { return };
                me.reading.set(false);
                if me.nodes.borrow().as_ref() == Some(&nodes) {
                    return;
                }
                me.nodes.replace(Some(nodes));
                me.render();
            },
        );
    }

    /// Draws again after the event that asked for it: the widget that was clicked is about to go.
    fn later(self: &Rc<Self>) {
        let w = Rc::downgrade(self);
        glib::idle_add_local_once(move || {
            if let Some(me) = w.upgrade() {
                me.render();
            }
        });
    }

    fn render(self: &Rc<Self>) {
        let at = self.scroll.borrow().as_ref().map(|s| s.vadjustment().value());
        empty_page(&self.ctx, &self.root);
        let layout = self.ctx.layout.get();
        let narrow = layout == Layout::Narrow;
        let seen = self.nodes.borrow();
        let nodes = match seen.as_ref() {
            None => return,
            Some(Err(why)) => {
                let col = vbox(14);
                col.add_css_class("page");
                col.append(&self.heading(narrow));
                col.append(&widgets::Banner::new(Tone::Error, "alert", tr("The line could not be read"), why).root);
                self.root.append(&col);
                return;
            }
            Some(Ok(n)) => n,
        };
        let picked = self.picked.get().unwrap_or_else(|| lab::first(nodes));
        let node = nodes.iter().find(|n| n.station == picked);
        if let (true, true, Some(n)) = (narrow, self.inside.get(), node) {
            self.root.append(&self.side(n, layout));
            return;
        }
        let line = self.line(nodes, picked, narrow);
        // the line keeps its place while its figures change
        if let (Some(at), Some(s)) = (at, self.scroll.borrow().as_ref()) {
            let s = s.clone();
            glib::idle_add_local_once(move || s.vadjustment().set_value(at));
        }
        if narrow {
            self.root.append(&line);
            return;
        }
        let r = hbox(0);
        r.add_css_class("lab");
        line.set_hexpand(true);
        r.append(&line);
        if let Some(n) = node {
            r.append(&self.side(n, layout));
        }
        r.set_vexpand(true);
        self.root.append(&r);
    }

    fn heading(self: &Rc<Self>, narrow: bool) -> gtk::Box {
        let r = hbox(8);
        r.add_css_class("page-header");
        r.add_css_class("lab-header");
        let t = vbox(1);
        t.set_hexpand(true);
        t.append(&label(tr("Training lab"), &["title22"]));
        let sub = if narrow { tr("live line, from the collection to the active model") } else { tr("live line · from the collection to the active model; the station that works pulses") };
        t.append(&ellipsized(sub, &["muted", "t12"]));
        r.append(&t);
        if !narrow {
            let b = button(tr("Compose job"), Kind::Primary);
            b.set_widget_name("laboratorio-compor");
            b.set_valign(gtk::Align::Center);
            let ctx = self.ctx.clone();
            b.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("compose"))));
            r.append(&b);
        }
        r
    }

    fn line(self: &Rc<Self>, nodes: &[Node], picked: Station, narrow: bool) -> gtk::Box {
        let rows = !narrow && self.rows.get();
        let col = vbox(0);
        col.add_css_class(if narrow { "page" } else { "lab-line" });
        col.append(&self.heading(narrow));

        let buttons: Vec<gtk::Button> = nodes.iter().map(|n| self.station(n, n.station == picked, rows)).collect();
        let stations = if rows { two_rows(&buttons) } else { one_column(&buttons) };
        let back = self.back(nodes, &buttons, rows);
        let over = gtk::Overlay::new();
        over.set_child(Some(&back));
        over.add_overlay(&stations);
        over.set_measure_overlay(&stations, true);
        let s = scrolled(&over);
        s.set_widget_name("laboratorio-linha");
        self.scroll.replace(Some(s.clone()));
        col.append(&s);

        if !narrow {
            let foot = widgets::Wrap::new(8);
            foot.root.add_css_class("lab-foot");
            for st in [State::Working, State::Ready, State::Attention, State::Idle] {
                foot.add(&state_mark(st, true));
            }
            let l = label(tr("Click a station to see the items, the run or the model."), &["dim", "t11"]);
            l.set_valign(gtk::Align::Center);
            foot.add(&l);
            col.append(&foot.root);
        }
        col
    }

    fn station(self: &Rc<Self>, n: &Node, picked: bool, rows: bool) -> gtk::Button {
        let top = hbox(6);
        if n.state == State::Working {
            top.append(&dot());
        } else {
            let room = hbox(0);
            room.set_size_request(14, 14);
            top.append(&room);
        }
        let title = ellipsized(&n.title, &["t12", "semibold"]);
        title.set_hexpand(true);
        top.append(&title);
        top.append(&label(&n.value, &["t12", "semibold", "station-value"]));
        let c = vbox(2);
        c.append(&top);
        c.append(&ellipsized(&n.sub, &["muted", "t11"]));
        let b = gtk::Button::new();
        b.add_css_class("station");
        b.add_css_class(tone_class(n.state));
        if picked {
            b.add_css_class("picked");
        }
        b.set_widget_name(&format!("laboratorio-{}", n.station.key()));
        b.set_child(Some(&c));
        b.update_property(&[gtk::accessible::Property::Label(&format!("{}: {}, {}", n.title, n.value, n.sub))]);
        if rows {
            b.set_size_request(WIDTH, 54);
            // the room left goes between the stations, not into them
            b.set_hexpand(false);
            b.set_valign(gtk::Align::Start);
        }
        let (me, station) = (Rc::downgrade(self), n.station);
        b.connect_clicked(move |_| {
            let Some(me) = me.upgrade() else { return };
            me.picked.set(Some(station));
            me.inside.set(true);
            me.later();
        });
        b
    }

    /// What is behind the stations: the lines between them and the pulse of the one that works. It also says when the two
    /// rows stop (or start) fitting.
    fn back(self: &Rc<Self>, nodes: &[Node], buttons: &[gtk::Button], rows: bool) -> gtk::DrawingArea {
        let d = gtk::DrawingArea::new();
        let me = Rc::downgrade(self);
        d.connect_resize(move |_, w, _| {
            let Some(me) = me.upgrade() else { return };
            let fits = w >= 5 * WIDTH + 4 * GAP + ROOM;
            if me.ctx.layout.get() != Layout::Narrow && me.rows.replace(fits) != fits {
                me.later();
            }
        });
        let flows = lab::flows(nodes);
        let working = nodes.iter().position(|n| n.state == State::Working);
        let at = Rc::new(Cell::new(0.0_f64));
        let (places, phase) = (buttons.to_vec(), at.clone());
        d.set_draw_func(move |w, cr, _, _| {
            let boxes: Vec<_> = places.iter().filter_map(|b| b.compute_bounds(w)).collect();
            if boxes.len() != places.len() {
                return;
            }
            for (i, pair) in boxes.windows(2).enumerate() {
                let (a, b) = (&pair[0], &pair[1]);
                set_rgba(cr, &token(w, if flows[i] { "k_accent" } else { "k_border" }), 1.0);
                let middle = |r: &gtk::graphene::Rect| (f64::from(r.x() + r.width() / 2.0).round(), f64::from(r.y() + r.height() / 2.0));
                let ((ax, ay), (bx, by)) = (middle(a), middle(b));
                if !rows {
                    let top = f64::from(a.y() + a.height());
                    cr.rectangle(ax - 1.0, top, 2.0, 16.0);
                    let _ = cr.fill();
                } else if (ay - by).abs() > 2.0 {
                    arrow(cr, (ax, f64::from(a.y() + a.height()) + 19.0), (ax, f64::from(b.y()) - 7.0));
                } else {
                    let (from, to) = if bx > ax { (f64::from(a.x() + a.width()) + 6.0, f64::from(b.x()) - 5.0) } else { (f64::from(a.x()) - 6.0, f64::from(b.x() + b.width()) + 5.0) };
                    arrow(cr, (from, ay + 8.0), (to, ay + 8.0));
                }
            }
            if let Some(r) = working.map(|i| &boxes[i]).filter(|_| rows) {
                let (t, more) = (phase.get(), 14.0 * phase.get());
                set_rgba(cr, &token(w, "k_accent"), 0.65 * (1.0 - t));
                cr.set_line_width(2.0);
                let m = 7.0 + more;
                rounded(cr, f64::from(r.x()) - m, f64::from(r.y()) - m, f64::from(r.width()) + 2.0 * m, f64::from(r.height()) + 2.0 * m + 16.0, 8.0);
                let _ = cr.stroke();
            }
        });
        if working.is_some() && rows && !crate::motion::reduced() {
            let start = Cell::new(None::<i64>);
            d.add_tick_callback(move |d, clock| {
                let now = clock.frame_time();
                let first = start.get().unwrap_or(now);
                start.set(Some(first));
                // one beat every 1,6 s
                let t = ((now - first) as f64 / 1_600_000.0).fract();
                at.set(crate::motion::ease_out(t));
                d.queue_draw();
                glib::ControlFlow::Continue
            });
        }
        d
    }

    fn side(self: &Rc<Self>, n: &Node, layout: Layout) -> gtk::Box {
        let (p, head, body) = panel(&n.title);
        p.set_widget_name("laboratorio-painel");
        let sub = ellipsized(tr("station picked"), &["muted", "t12"]);
        sub.set_hexpand(true);
        head.append(&sub);
        head.append(&state_mark(n.state, false));
        if layout == Layout::Narrow {
            p.set_hexpand(true);
            sub.set_visible(false);
            let back = button(tr("Back"), Kind::Flat);
            back.set_widget_name("laboratorio-voltar");
            let me = Rc::downgrade(self);
            back.connect_clicked(move |_| {
                if let Some(me) = me.upgrade() {
                    me.inside.set(false);
                    me.later();
                }
            });
            head.append(&back);
        } else {
            p.set_size_request(if layout == Layout::Wide { 340 } else { 300 }, -1);
            p.set_hexpand(false);
        }
        let col = padded(&body, 10);
        let c = plain_card(8);
        c.append(&card_title(&n.heading));
        for (k, v) in &n.facts {
            c.append(&widgets::kv(k, v));
        }
        if let Some((text, part)) = &n.progress {
            let g = vbox(6);
            let r = hbox(6);
            let l = ellipsized(text, &["t12"]);
            l.set_hexpand(true);
            r.append(&l);
            r.append(&label(&n.value, &["muted", "t12"]));
            g.append(&r);
            g.append(&widgets::meter(Rc::new(Cell::new(*part)), 4, "k_accent"));
            c.append(&g);
        }
        col.append(&c);
        for (title, links) in [(tr("Inputs"), &n.inputs), (tr("Outputs"), &n.outputs)] {
            if !links.is_empty() {
                let c = plain_card(8);
                c.append(&card_title(title));
                for l in links {
                    c.append(&self.link(l));
                }
                col.append(&c);
            }
        }
        if n.station == Station::Training && n.outputs.is_empty() && n.state == State::Working {
            col.append(&wrapping(tr("When it ends, its model enters Models as a candidate."), &["dim", "t11"]));
        }
        let actions = widgets::Wrap::new(8);
        let open = button(n.open.0, Kind::Primary);
        open.set_widget_name("laboratorio-abrir");
        let (ctx, to) = (self.ctx.clone(), n.open.1.clone());
        open.connect_clicked(move |_| go(&ctx, &to));
        actions.add(&open);
        if let Some(work) = n.stops.clone() {
            actions.add(&self.pause(work));
        }
        col.append(&actions.root);
        p
    }

    fn link(&self, l: &Link) -> gtk::Button {
        let r = hbox(6);
        r.append(&icon(l.icon, 11, &["muted"]));
        let t = ellipsized(&l.text, &["t12"]);
        t.set_hexpand(true);
        r.append(&t);
        r.append(&icon("right", 7, &["muted"]));
        let b = gtk::Button::new();
        b.add_css_class("cardbtn");
        b.add_css_class("bare");
        b.set_child(Some(&r));
        let (ctx, to) = (self.ctx.clone(), l.to.clone());
        b.connect_clicked(move |_| go(&ctx, &to));
        b
    }

    /// Pausing says what is lost and asks, as in the run's own page.
    fn pause(self: &Rc<Self>, work: PathBuf) -> gtk::Button {
        let b = button(tr("Pause"), Kind::Secondary);
        b.set_widget_name("laboratorio-pausar");
        let me = Rc::downgrade(self);
        b.connect_clicked(move |_| {
            let Some(me) = me.upgrade() else { return };
            let (dir, work, ctx) = (me.ctx.data_dir.clone(), work.clone(), me.ctx.clone());
            background(
                move || crate::monitor::load(&dir, &crate::cycle::Paths::for_data(&dir), Some(&work)),
                move |run| match run {
                    Some(run) => super::monitor::ask_stop(&ctx, &run, Stop::Pause, move |_| me.read()),
                    None => ctx.toast(tr("The run is not there any more."), Tone::Error),
                },
            );
        });
        b
    }
}

fn go(ctx: &Rc<Ctx>, to: &To) {
    let page = |s, k| ctx.go(Nav::Page(s, Some(k)));
    match to {
        To::Traces => ctx.go(Nav::Section(Section::Traces)),
        To::Queue => ctx.go(Nav::Data(Some(DataView::Queue))),
        To::Datasets => ctx.go(Nav::Data(Some(DataView::Datasets))),
        To::Consents => ctx.go(Nav::Data(Some(DataView::Consents))),
        To::Run(work) => {
            ctx.run.replace(Some(work.clone()));
            page(Section::Training, "run");
        }
        To::Jobs => page(Section::Training, "jobs"),
        To::Compose => page(Section::Training, "compose"),
        To::Evals => page(Section::Evals, "evals"),
        To::Model(_) => page(Section::Models, "models"),
    }
}

/// The first five from left to right, the others back from right to left under them.
fn two_rows(buttons: &[gtk::Button]) -> gtk::Box {
    let col = vbox(DROP);
    let (first, second) = buttons.split_at(5);
    let back: Vec<&gtk::Button> = second.iter().rev().collect();
    for row in [first.iter().collect::<Vec<_>>(), back] {
        let r = hbox(0);
        for (i, b) in row.into_iter().enumerate() {
            if i > 0 {
                r.append(&widgets::spacer());
            }
            r.append(b);
        }
        col.append(&r);
    }
    col.set_valign(gtk::Align::Start);
    col.add_css_class("lab-rows");
    col
}

fn one_column(buttons: &[gtk::Button]) -> gtk::Box {
    let col = vbox(24);
    for b in buttons {
        col.append(b);
    }
    col.set_valign(gtk::Align::Start);
    col.add_css_class("lab-column");
    col
}

fn arrow(cr: &gtk::cairo::Context, from: (f64, f64), to: (f64, f64)) {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let n = dx.hypot(dy).max(1.0);
    let (ux, uy) = (dx / n, dy / n);
    cr.set_line_width(2.0);
    cr.move_to(from.0, from.1);
    cr.line_to(to.0, to.1);
    let _ = cr.stroke();
    for side in [1.0, -1.0] {
        cr.move_to(to.0 - ux * 8.0 - uy * side * 4.0, to.1 - uy * 8.0 + ux * side * 4.0);
        cr.line_to(to.0, to.1);
        let _ = cr.stroke();
    }
}
