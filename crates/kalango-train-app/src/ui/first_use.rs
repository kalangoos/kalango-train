//! Primeiro uso: what is collected and what never is, and the switch that turns collection on. The switch is the
//! real one: on means the receiver runs and is not paused (the same state Ajustes shows); turning it on starts the
//! receiver or resumes it, turning it off pauses it (the receiver then drops and counts what arrives).

use std::cell::Cell;
use std::rc::Rc;

use gtk::glib;
use gtk::prelude::*;

use super::widgets::{self, button, card, chip, hbox, label, vbox, wrapping, Banner, Kind, Wrap};
use super::{Ctx, Layout, Nav, Section};
use crate::actions;
use crate::daemon::{DaemonState, Status};
use crate::i18n::{tr, trf};
use crate::vm::{Chip, Tone};
use crate::worker::Req;

pub struct FirstUse {
    pub root: gtk::ScrolledWindow,
    ctx: Rc<Ctx>,
    logo: gtk::Image,
    switch: gtk::Switch,
    guard: Cell<bool>,
    row: gtk::Box,
    primary: gtk::Button,
    kept: gtk::Label,
    cards: widgets::Packed,
    days: Cell<u32>,
    done: Banner,
}

/// The lines under "What is collected", with the retention the person has (the default until the store answers).
pub fn collected_lines(retention_days: u32) -> [String; 3] {
    [
        tr("Every run of the agent: requests, answers, tool calls, times and tokens.").to_owned(),
        tr("Whether you approved or undid an action.").to_owned(),
        trf(
            "Everything stays on this computer, kept for {days} days.",
            &[("days", retention_days.to_string())],
        ),
    ]
}

pub fn never_lines() -> [&'static str; 3] {
    [
        tr("Passwords, tokens and keys: they stay with the system."),
        tr("Nothing leaves this computer without your consent."),
        tr("Screenshots only with mandatory blur and your review."),
    ]
}

pub fn steps() -> [&'static str; 5] {
    [
        tr("1 · collection"),
        tr("2 · cleaning"),
        tr("3 · you approve"),
        tr("4 · training"),
        tr("5 · test and promotion"),
    ]
}

/// Collection is on when the receiver runs and is not paused.
pub fn collection_on(s: &Status) -> bool {
    s.state == DaemonState::Running && !s.paused
}

fn bullets(title: &str, mark: &'static str, mark_class: &str, lines: &[String]) -> gtk::Box {
    let (c, body) = card("", 6);
    // the design: the mark at the card's edge, 8 px tall (the check scaled up to the cross's height: 10,7 × 8), and
    // the title 8 px after it
    let head = hbox(8);
    let scale = if mark == "check" { 8.0 / 5.5 } else { 1.0 };
    head.append(&widgets::icon_tight(mark, 12, scale, &[mark_class]));
    head.append(&label(title, &["first-use-head"]));
    body.append(&head);
    for l in lines {
        // one text per item, the bullet in it: a wrapped line goes back under the bullet, as the design draws it
        body.append(&wrapping(&format!("• {l}"), &["text2", "t12"]));
    }
    c.set_valign(gtk::Align::Start);
    c
}

impl FirstUse {
    pub fn new(ctx: Rc<Ctx>) -> Rc<Self> {
        let page = vbox(14);
        page.add_css_class("page");
        let head = vbox(1);
        head.add_css_class("page-header");
        head.add_css_class("flush");
        head.append(&label(tr("First use"), &["title22"]));
        page.append(&head);

        // the mascot and the text centred on each other (150 px wide, 110 px narrow), the text 16 px after it
        let hero = hbox(16);
        let mascot = logo(150);
        mascot.set_valign(gtk::Align::Center);
        hero.append(&mascot);
        let col = vbox(6);
        col.set_valign(gtk::Align::Center);
        col.set_hexpand(true);
        col.append(&wrapping(
            tr("Train your assistant with what you already do"),
            &["first-use-title"],
        ));
        col.append(&wrapping(
            tr("Kalango Train keeps what the agent does, cleans personal data, lets you review every example and only then trains an adapter on your GPU. Nothing is automatic: you turn it on, review and approve."),
            &["text2", "first-use-text"],
        ));
        hero.append(&col);
        page.append(&hero);

        // the design's 420 px cards, side by side when two fit and one under the other at 480 px (the design keeps
        // them 420 there too), never wider than the line. A box gives a wrapping card the width its text asks for at
        // the height the box got (544 px for the longer list); a flow keeps the 420.
        let cards = widgets::Packed::new(420, 10);
        cards.flow.add_css_class("first-use-cards");
        page.append(&cards.root);

        let row = hbox(10);
        row.add_css_class("card");
        // the design's 2 px between the title and the line under it
        let rc = vbox(2);
        rc.set_hexpand(true);
        rc.set_valign(gtk::Align::Center);
        rc.append(&label(tr("Trace collection"), &["first-use-head"]));
        let kept = wrapping("", &["muted", "t12"]);
        rc.append(&kept);
        row.append(&rc);
        let switch = gtk::Switch::new();
        switch.set_valign(gtk::Align::Center);
        switch.set_widget_name("first-use-switch");
        row.append(&switch);
        page.append(&row);

        let (how, hbody) = card(tr("How it works"), 8);
        how.add_css_class("first-use-how");
        // the steps wrap to a new line when the window is narrow (10 px between lines, 6 px between chips: the
        // stylesheet takes 4 px back from each chip's right side)
        let chips = Wrap::new(10);
        chips.root.add_css_class("first-use-steps");
        for s in steps() {
            chips.add(&chip(&Chip::new(s, Tone::Neutral)));
        }
        hbody.append(&chips.root);
        hbody.append(&wrapping(
            tr("A new model will only become the active one after beating your own evaluation and the safety suite. It has a restore point and the \"Factory model\" button."),
            &["text2", "t12"],
        ));
        page.append(&how);

        let done = Banner::new(
            Tone::Ok,
            "check",
            tr("Collection is on"),
            tr("The first traces appear in Traces. Nothing enters a dataset without your approval."),
        );
        let to_traces = button(tr("Go to Traces"), Kind::Primary);
        done.actions.append(&to_traces);
        done.root.set_visible(false);
        page.append(&done.root);

        let actions_row = hbox(8);
        let later = button(tr("Not now"), Kind::Flat);
        later.set_widget_name("first-use-later");
        actions_row.append(&later);
        actions_row.append(&widgets::spacer());
        let primary = button(tr("Turn collection on"), Kind::Primary);
        primary.set_widget_name("first-use-on");
        actions_row.append(&primary);
        page.append(&actions_row);

        let root = gtk::ScrolledWindow::new();
        root.set_hscrollbar_policy(gtk::PolicyType::Never);
        root.set_child(Some(&page));
        let me = Rc::new(FirstUse {
            root,
            ctx,
            logo: mascot,
            switch,
            guard: Cell::new(false),
            row,
            primary,
            kept,
            cards,
            days: Cell::new(crate::data::default_retention_days()),
            done,
        });
        me.set_retention(crate::data::default_retention_days());
        me.set_status(&Status {
            socket: None,
            state: DaemonState::Stopped,
            paused: false,
            stopped_since: None,
        });

        let w = Rc::downgrade(&me);
        to_traces.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.ctx.go(Nav::Section(Section::Traces));
            }
        });
        let w = Rc::downgrade(&me);
        later.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.ctx.go(Nav::Section(Section::Overview));
            }
        });
        let w = Rc::downgrade(&me);
        me.switch.connect_state_set(move |_, on| {
            if let Some(me) = w.upgrade() {
                if !me.guard.get() {
                    me.turn(on);
                }
            }
            glib::Propagation::Proceed
        });
        let w = Rc::downgrade(&me);
        me.primary.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                if me.switch.is_active() {
                    me.ctx.go(Nav::Section(Section::Overview));
                } else {
                    me.turn(true);
                }
            }
        });
        me
    }

    /// Turns collection on (start the receiver or resume it) or off (pause), off the GTK thread.
    fn turn(self: &Rc<Self>, on: bool) {
        let dir = self.ctx.data_dir.clone();
        let st = self.ctx.status.borrow().clone();
        let ctx = self.ctx.clone();
        actions::spawn(
            move || {
                if on && st.as_ref().is_none_or(|s| s.state != DaemonState::Running) {
                    crate::daemon::start(&dir)?;
                }
                actions::set_paused(&dir, !on)
            },
            move |o| {
                match o {
                    Ok(m) => ctx.toast(&m, Tone::Ok),
                    Err(e) => ctx.toast(&e, Tone::Error),
                }
                ctx.send(Req::Overview);
            },
        );
    }

    pub fn set_retention(&self, days: u32) {
        self.days.set(days);
        self.cards.flow.remove_all();
        let collected = collected_lines(days);
        let never: Vec<String> = never_lines().iter().map(|s| (*s).to_owned()).collect();
        let made = [
            bullets(tr("What is collected"), "check", "ok-fg", &collected),
            bullets(tr("What is never collected"), "close", "error-fg", &never),
        ];
        for c in &made {
            self.cards.add(c);
        }
    }

    pub fn set_status(&self, s: &Status) {
        let on = collection_on(s);
        if self.switch.is_active() != on {
            self.guard.set(true);
            self.switch.set_active(on);
            self.switch.set_state(on);
            self.guard.set(false);
        }
        if on {
            self.row.add_css_class("on");
        } else {
            self.row.remove_css_class("on");
        }
        // the rule, the same whatever the switch shows (as the design): it starts off and only the person turns it on
        self.kept.set_text(tr(
            "Off until you turn it on. Turning it off pauses collection; what you already approved stays.",
        ));
        self.done.root.set_visible(on);
        self.primary.set_label(if on {
            tr("Done")
        } else {
            tr("Turn collection on")
        });
    }

    pub fn apply_layout(&self, l: Layout) {
        let narrow = l == Layout::Narrow;
        // the design keeps the banner's one action beside its text even at 480 px (the text wraps)
        self.done.set_narrow(false);
        set_logo_size(&self.logo, if narrow { 110 } else { 150 });
        self.set_retention(self.days.get());
    }
}

/// The mascot (assets/marca), `px` tall.
fn logo(px: i32) -> gtk::Image {
    let img = gtk::Image::new();
    img.set_valign(gtk::Align::Start);
    set_logo_size(&img, px);
    img.connect_scale_factor_notify(|i| set_logo_size(i, i.pixel_size()));
    img
}

/// Shows the mascot `px` tall, its pixels made for the screen's scale (a HiDPI screen gets its own pixels instead of
/// an upscaled texture).
fn set_logo_size(img: &gtk::Image, px: i32) {
    img.set_pixel_size(px);
    if let Some(t) = mascot_texture(px * img.scale_factor().max(1)) {
        img.set_paintable(Some(&t));
    }
}

/// The mascot's drawing at `px`.
fn mascot_texture(px: i32) -> Option<gtk::gdk::MemoryTexture> {
    widgets::scaled_texture(include_bytes!("../../../../assets/marca/logo-kalango-train.png"), px, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collection_is_on_only_when_the_receiver_runs_and_is_not_paused() {
        let s = |state, paused| Status {
            socket: None,
            state,
            paused,
            stopped_since: None,
        };
        assert!(collection_on(&s(DaemonState::Running, false)));
        assert!(!collection_on(&s(DaemonState::Running, true)));
        assert!(!collection_on(&s(DaemonState::Stopped, false)));
        assert!(!collection_on(&s(DaemonState::NoSocketPath, false)));
    }

    #[test]
    fn the_texts_use_the_real_retention_and_the_lists_have_three_lines() {
        assert!(collected_lines(45)[2].contains("45 days"));
        assert_eq!(never_lines().len(), 3);
        assert_eq!(steps().len(), 5);
    }
}
