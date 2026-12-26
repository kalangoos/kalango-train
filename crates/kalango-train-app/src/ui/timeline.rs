//! Modelos › Linha do tempo: the river of `crate::timeline`, drawn; in a narrow window, a list along a line.

use std::cell::RefCell;
use std::rc::Rc;

use gtk::glib;
use gtk::prelude::*;

use super::cycle::{empty_page, mark, plain_card, CyclePage};
use super::export::heading;
use super::settings::background;
use super::traces::scrolled;
use super::widgets::{self, button, ellipsized, hbox, icon_tight, label, vbox, wrapping, Kind};
use super::{Ctx, Layout, Nav, Section};
use crate::cycle::{read_book, score, Paths};
use crate::i18n::{tr, trf};
use crate::timeline::{self, Fate, Node, Timeline};
use crate::vm::{self, Tone};

struct Page {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    view: RefCell<Option<Timeline>>,
}

pub fn timeline_page(ctx: &Rc<Ctx>) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let me = Rc::new(Page { ctx: ctx.clone(), root: root.clone(), view: RefCell::default() });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.read();
        }
    });
    CyclePage { root, relayout: Rc::new(move || me.render()), home: Rc::new(|| {}) }
}

fn day(ns: i64, format: &str) -> String {
    glib::DateTime::from_unix_local(ns / 1_000_000_000).and_then(|d| d.format(format)).map(|s| s.to_string()).unwrap_or_else(|_| "—".into())
}

fn token(f: Fate) -> &'static str {
    match f {
        Fate::Factory => "k_teal",
        Fate::Active => "k_accent",
        Fate::Candidate => "k_gold",
        Fate::Rejected => "k_coral",
        Fate::Replaced | Fate::PutAway => "k_muted",
    }
}

fn chip_of(f: Fate) -> gtk::Box {
    match f {
        Fate::Factory => mark(tr("Factory"), Tone::Ok, Some("lock")),
        Fate::Active => mark(tr("Active"), Tone::Accent, Some("check")),
        Fate::Candidate => mark(tr("Candidate"), Tone::Info, None),
        Fate::Rejected => mark(tr("Rejected"), Tone::Error, Some("x")),
        Fate::Replaced => mark(tr("Replaced"), Tone::Neutral, None),
        Fate::PutAway => mark(tr("Archived"), Tone::Neutral, None),
    }
}

/// The line under a model's name: its date and what is known of it.
fn detail(n: &Node) -> String {
    let score = n.score.map(|s| trf("score {score}", &[("score", score(s))]));
    let when = match n.fate {
        Fate::Factory => return format!("{} · {}", n.base, tr("read only")),
        Fate::Active => trf("active since {date}", &[("date", day(n.to, "%d/%m"))]),
        Fate::Replaced => trf("active from {from} to {to}", &[("from", day(n.from, "%d/%m")), ("to", day(n.to, "%d/%m"))]),
        _ => day(n.to, "%d/%m"),
    };
    let end = match n.fate {
        Fate::Rejected if n.failures > 0 => Some(trf("safety failures: {n}", &[("n", n.failures.to_string())])),
        Fate::Candidate => Some(if n.approved { tr("approved by the gate") } else { tr("not approved yet") }.to_owned()),
        _ => None,
    };
    std::iter::once(when).chain(score).chain(end).collect::<Vec<_>>().join(" · ")
}

fn name_of(n: &Node) -> &str {
    n.name.as_deref().unwrap_or(tr("Factory model"))
}

impl Page {
    fn read(self: &Rc<Self>) {
        let dir = self.ctx.data_dir.clone();
        let me = Rc::downgrade(self);
        background(
            move || {
                let sets = crate::evals::Standings::open(&dir);
                read_book(&Paths::for_data(&dir)).map(|b| timeline::of(&b, vm::now_ns(), &|id, hash| sets.of(id, hash).counts())).unwrap_or_default()
            },
            move |v| {
                let Some(me) = me.upgrade() else { return };
                *me.view.borrow_mut() = Some(v);
                me.render();
            },
        );
    }

    fn render(self: &Rc<Self>) {
        empty_page(&self.ctx, &self.root);
        let Some(t) = self.view.borrow().clone() else { return };
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        let col = vbox(14);
        col.add_css_class("page");
        col.set_vexpand(true);
        let top = hbox(8);
        let sub = if narrow { tr("the river is wider where the model is active") } else { tr("each version is a tributary: the river is wider where the model is active") };
        top.append(&heading(tr("Model timeline"), sub));
        if !narrow && t.nodes.len() > 1 {
            let go = button(tr("Compare versions"), Kind::Secondary);
            go.set_widget_name("linha-comparar");
            go.set_valign(gtk::Align::Center);
            go.set_margin_end(4);
            let ctx = self.ctx.clone();
            go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Models, Some("compare"))));
            top.append(&go);
        }
        col.append(&top);
        if t.nodes.is_empty() {
            col.append(&widgets::empty_state(
                "brain",
                tr("Only the factory model for now"),
                tr("No model registry yet: the agent runs the factory model as installed. A training run adds its candidate here."),
                None,
            ));
            self.root.append(&scrolled(&col));
            return;
        }
        if narrow {
            col.append(&list(&t));
        } else {
            let s = scrolled(&river(&t));
            s.set_vexpand(true);
            col.append(&s);
            let foot = hbox(8);
            foot.append(&icon_tight("restore", 11, 1.0, &["gold-fg"]));
            let l = wrapping(tr("golden bars: restore points"), &["dim", "t11"]);
            l.set_hexpand(true);
            foot.append(&l);
            foot.append(&mark(tr("factory model always available"), Tone::Ok, Some("lock")));
            foot.set_margin_bottom(8);
            col.append(&foot);
            self.root.append(&col);
            return;
        }
        self.root.append(&scrolled(&col));
    }
}

/// The models from the first to the last, each with its dot on the line.
fn list(t: &Timeline) -> gtk::Box {
    let col = vbox(8);
    let mut nodes: Vec<&Node> = t.nodes.iter().collect();
    nodes.sort_by_key(|n| (n.fate != Fate::Factory, n.to));
    for n in nodes {
        let r = hbox(10);
        let dot = gtk::DrawingArea::new();
        dot.set_content_width(14);
        let active = n.fate == Fate::Active;
        let name = token(n.fate);
        dot.set_draw_func(move |w, cr, width, height| {
            let x = f64::from(width) / 2.0;
            widgets::set_rgba(cr, &widgets::token(w, "k_accent"), 0.35);
            let line = if active { 5.0 } else { 2.0 };
            cr.rectangle(x - line / 2.0, 0.0, line, f64::from(height));
            let _ = cr.fill();
            widgets::set_rgba(cr, &widgets::token(w, name), 1.0);
            cr.arc(x, 18.0, 5.0, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();
        });
        r.append(&dot);
        let c = plain_card(4);
        c.set_hexpand(true);
        let chip = hbox(0);
        chip.append(&chip_of(n.fate));
        c.append(&chip);
        c.append(&ellipsized(name_of(n), &["semibold", "t12"]));
        c.append(&wrapping(&detail(n), &["muted", "t11"]));
        r.append(&c);
        col.append(&r);
    }
    if !t.points.is_empty() {
        let c = plain_card(4);
        let r = hbox(8);
        r.append(&icon_tight("restore", 11, 1.0, &["gold-fg"]));
        let all: Vec<String> = t.points.iter().map(point_text).collect();
        r.append(&wrapping(&format!("{}: {}", tr("Restore points"), all.join("; ")), &["text2", "t12"]));
        c.append(&r);
        col.append(&c);
    }
    col
}

fn point_text((ts, to): &(i64, Option<String>)) -> String {
    trf("{when}, back to {name}", &[("when", day(*ts, "%d/%m")), ("name", to.clone().unwrap_or_else(|| tr("the factory model").to_owned()))])
}

fn river(t: &Timeline) -> gtk::Overlay {
    let area = gtk::DrawingArea::new();
    area.set_hexpand(true);
    area.set_vexpand(true);
    let told: Vec<String> = t.nodes.iter().map(|n| format!("{}: {}", name_of(n), detail(n))).chain(t.points.iter().map(point_text)).collect();
    area.update_property(&[gtk::accessible::Property::Label(&told.join(". "))]);
    let fixed = gtk::Fixed::new();
    fixed.set_can_target(false);
    let cards: Vec<gtk::Box> = t
        .nodes
        .iter()
        .map(|n| {
            let c = vbox(3);
            c.set_size_request(timeline::LABEL.0 as i32, -1);
            let chip = hbox(0);
            chip.append(&chip_of(n.fate));
            c.append(&chip);
            // a tributary passing behind a name never makes it hard to read
            for l in [ellipsized(name_of(n), &["semibold", "t12", "over-river"]), ellipsized(&detail(n), &["dim", "t11", "over-river"])] {
                l.set_halign(gtk::Align::Start);
                l.set_max_width_chars(-1);
                c.append(&l);
            }
            fixed.put(&c, 0.0, 0.0);
            c
        })
        .collect();
    let dates: Vec<(i64, gtk::Label)> = timeline::ticks(t.start, t.end)
        .into_iter()
        .map(|ts| {
            let l = label(&day(ts, if t.end - t.start < 3 * 86_400_000_000_000 { "%d/%m %Hh" } else { "%d/%m" }), &["dim", "t11"]);
            fixed.put(&l, 0.0, 0.0);
            (ts, l)
        })
        .collect();
    let o = gtk::Overlay::new();
    o.set_child(Some(&area));
    o.add_overlay(&fixed);
    let t = Rc::new(t.clone());
    {
        let t = t.clone();
        area.connect_resize(move |area, width, height| {
            let (t, cards, dates, fixed, area) = (t.clone(), cards.clone(), dates.clone(), fixed.clone(), area.clone());
            // after the allocation under way: moving the labels asks for another one
            glib::idle_add_local_once(move || {
                let l = timeline::layout(&t, f64::from(width), 0.0);
                if area.content_height() != l.height as i32 {
                    area.set_content_height(l.height as i32);
                }
                for (c, s) in cards.iter().zip(&l.spots) {
                    fixed.move_(c, s.x, s.y);
                }
                for (ts, d) in &dates {
                    fixed.move_(d, timeline::x_of(&t, f64::from(width), *ts) - 16.0, f64::from(height) - 24.0);
                }
            });
        });
    }
    area.set_draw_func(move |w, cr, width, height| {
        let (wf, hf) = (f64::from(width), f64::from(height));
        let l = timeline::layout(&t, wf, 0.0);
        let x = |ts: i64| timeline::x_of(&t, wf, ts);
        widgets::set_rgba(cr, &widgets::token(w, "k_border"), 0.6);
        for ts in timeline::ticks(t.start, t.end) {
            cr.rectangle(x(ts).floor(), 0.0, 1.0, hf - 32.0);
            let _ = cr.fill();
        }
        // the river, from the factory model to now
        let accent = widgets::token(w, "k_accent");
        let (from, to) = (x(t.start), x(t.end));
        widgets::set_rgba(cr, &accent, 0.25);
        widgets::rounded(cr, from - 9.0, l.river - 9.0, to - from + 18.0, 18.0, 9.0);
        let _ = cr.fill();
        widgets::set_rgba(cr, &accent, 1.0);
        cr.rectangle(from, l.river - 1.5, to - from, 3.0);
        let _ = cr.fill();
        // the tributaries
        for (n, s) in t.nodes.iter().zip(&l.spots) {
            if matches!(n.fate, Fate::Factory | Fate::Active) {
                continue;
            }
            let colour = widgets::token(w, token(n.fate));
            widgets::set_rgba(cr, &colour, 0.5);
            cr.set_line_width(if n.fate == Fate::Candidate { 10.0 } else { 7.0 });
            cr.set_line_cap(gtk::cairo::LineCap::Butt);
            let middle = (s.from_x + s.end.0) / 2.0;
            cr.move_to(s.from_x, l.river);
            cr.curve_to(middle, l.river, middle, s.end.1, s.end.0, s.end.1);
            let _ = cr.stroke();
        }
        let gold = widgets::token(w, "k_gold");
        for (ts, _) in &t.points {
            widgets::set_rgba(cr, &gold, 1.0);
            cr.rectangle(x(*ts) - 1.0, l.river - 26.0, 2.0, 52.0);
            let _ = cr.fill();
        }
        let ground = widgets::token(w, "k_bg");
        for (n, s) in t.nodes.iter().zip(&l.spots) {
            let big = if n.fate == Fate::Active { 6.0 } else { 4.0 };
            widgets::set_rgba(cr, &ground, 1.0);
            cr.arc(s.end.0, s.end.1, big + 2.5, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();
            widgets::set_rgba(cr, &widgets::token(w, token(n.fate)), 1.0);
            cr.arc(s.end.0, s.end.1, big, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();
        }
    });
    o
}
