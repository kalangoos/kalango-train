//! Treino › Recompensas: what GRPO may score with (`crate::rewards`). The person's own code is blocked until she read it
//! here, and again whenever it changes.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use gtk::gio;
use gtk::prelude::*;

use super::cycle::{code_block, empty_page, mark, plain_card, CyclePage};
use super::dialog::Dialog;
use super::settings::background;
use super::traces::{plain_list, scrolled};
use super::widgets::{self, button, ellipsized, hbox, label, vbox, wrapping, Kind};
use super::{Ctx, Layout};
use crate::compose::sha;
use crate::cycle;
use crate::i18n::{tr, trf};
use crate::rewards::{self, RewardRow, State};
use crate::vm::Tone;

struct Page {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    title: String,
    sub: String,
    rows: RefCell<Option<Vec<RewardRow>>>,
    reading: Cell<bool>,
}

pub fn rewards_page(ctx: &Rc<Ctx>, title: &str, sub: &str) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let me = Rc::new(Page { ctx: ctx.clone(), root: root.clone(), title: title.to_owned(), sub: sub.to_owned(), rows: RefCell::default(), reading: Cell::new(false) });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.read();
        }
    });
    CyclePage { root, relayout: Rc::new(move || me.render()), home: Rc::new(|| {}) }
}

impl Page {
    fn read(self: &Rc<Self>) {
        if self.reading.replace(true) {
            return;
        }
        let dir = self.ctx.data_dir.clone();
        let me = Rc::downgrade(self);
        background(
            move || rewards::list(&dir),
            move |rows| {
                let Some(me) = me.upgrade() else { return };
                me.reading.set(false);
                if me.rows.borrow().as_ref() != Some(&rows) {
                    *me.rows.borrow_mut() = Some(rows);
                    me.render();
                }
            },
        );
    }

    fn render(self: &Rc<Self>) {
        empty_page(&self.ctx, &self.root);
        let Some(rows) = self.rows.borrow().clone() else { return };
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        let col = vbox(14);
        col.add_css_class("page");
        let top = hbox(8);
        let head = vbox(1);
        head.add_css_class("page-header");
        head.set_hexpand(true);
        head.append(&label(&self.title, &["title22"]));
        head.append(&wrapping(&self.sub, &["muted", "t12"]));
        top.append(&head);
        let add = button(tr("Add"), Kind::Secondary);
        add.set_widget_name("recompensa-adicionar");
        add.set_valign(gtk::Align::Center);
        add.set_margin_end(4);
        let me = Rc::downgrade(self);
        add.connect_clicked(move |_| {
            if let Some(me) = me.upgrade() {
                me.add();
            }
        });
        top.append(&add);
        col.append(&top);

        // one banner for each file she has to read
        let mut told: Vec<&std::path::Path> = Vec::new();
        for r in &rows {
            if let State::Refused(why) = &r.state {
                let b = widgets::Banner::new(Tone::Error, "alert", tr("This file cannot be reviewed"), &format!("{}: {why}", r.name));
                col.append(&b.root);
            }
            let (State::Blocked(was), Some(file)) = (&r.state, r.file.as_deref()) else { continue };
            if told.contains(&file) {
                continue;
            }
            told.push(file);
            let name = crate::monitor::dir_name(file);
            let first = match was {
                Some(h) => trf("{file} changed since the last review (hash {old} ≠ {new}).", &[("file", name), ("old", rewards::short(h)), ("new", rewards::short(&r.sha256))]),
                None => trf("{file} was not reviewed yet (hash {new}).", &[("file", name), ("new", rewards::short(&r.sha256))]),
            };
            let b = widgets::Banner::new(
                Tone::Error,
                "lock",
                tr("Code not reviewed: blocked"),
                &format!("{first} {}", tr("Your own reward runs isolated, with no network and no personal folder, only after you review its hash.")),
            );
            let go = button(tr("Review the code"), Kind::Primary);
            go.set_widget_name("recompensa-revisar");
            let (me, r) = (Rc::downgrade(self), r.clone());
            go.connect_clicked(move |_| {
                if let Some(me) = me.upgrade() {
                    me.open(&r);
                }
            });
            b.actions.append(&go);
            col.append(&b.root);
        }
        col.append(&self.table(&rows, narrow));

        let c = plain_card(4);
        c.append(&label("rewards.judge", &["semibold", "t12"]));
        c.append(&wrapping(tr("Needs a second model served. Pointing base_url at the local llama-server was not verified yet."), &["text2", "t12"]));
        col.append(&c);
        self.root.append(&scrolled(&col));
    }

    fn state(r: &RewardRow) -> gtk::Box {
        match &r.state {
            State::Ready => mark(tr("ready to use"), Tone::Ok, Some("check")),
            State::Reviewed => mark(tr("reviewed by you"), Tone::Ok, Some("check")),
            State::Blocked(_) => mark(tr("blocked"), Tone::Error, Some("lock")),
            State::Refused(why) => {
                let m = mark(tr("refused"), Tone::Error, Some("x"));
                m.set_tooltip_text(Some(why));
                m
            }
            State::Configuration(why) => {
                let m = mark(tr("configuration only"), Tone::Warn, None);
                m.set_tooltip_text(Some(why));
                m
            }
        }
    }

    fn table(self: &Rc<Self>, rows: &[RewardRow], narrow: bool) -> gtk::Box {
        // where a function comes from does not fit in a narrow window: it is in the row's tooltip
        let (weight, state) = if narrow { (54, 110) } else { (70, 130) };
        let all = [(tr("Function"), -1), (tr("Where it comes from"), 230), (tr("Weight"), weight), (tr("State"), state)];
        let sized = |w: gtk::Widget, width: i32| {
            w.set_hexpand(width < 0);
            w.set_size_request(width, -1);
            w
        };
        // the states are as wide as the widest of them, in any language
        let states = gtk::SizeGroup::new(gtk::SizeGroupMode::Horizontal);
        let table = vbox(0);
        let thead = hbox(8);
        thead.add_css_class("thead");
        for (i, (t, w)) in all.into_iter().enumerate() {
            if narrow && i == 1 {
                continue;
            }
            let head = sized(ellipsized(t, &[]).upcast(), w);
            if i == 3 {
                states.add_widget(&head);
            }
            thead.append(&head);
        }
        table.append(&thead);
        let list = plain_list();
        list.set_selection_mode(gtk::SelectionMode::None);
        for r in rows {
            let line = hbox(8);
            line.add_css_class("trow");
            line.add_css_class("registry-row");
            line.append(&sized(ellipsized(&r.name, &["t12"]).upcast(), all[0].1));
            let from = ellipsized(&r.origin, &["t12"]);
            from.set_tooltip_text(Some(&r.origin));
            if narrow {
                line.set_tooltip_text(Some(&r.origin));
            } else {
                line.append(&sized(from.upcast(), all[1].1));
            }
            let w = hbox(0);
            w.append(&mark(cycle::decimal(r.weight, 1), Tone::Neutral, None));
            line.append(&sized(w.upcast(), all[2].1));
            let s = hbox(0);
            s.append(&Self::state(r));
            states.add_widget(&s);
            line.append(&sized(s.upcast(), all[3].1));
            let row = gtk::ListBoxRow::new();
            row.set_child(Some(&line));
            row.set_activatable(r.file.is_some());
            row.set_widget_name(&format!("recompensa-{}", r.id));
            if matches!(r.state, State::Blocked(_)) {
                line.add_css_class("attention");
            }
            list.append(&row);
        }
        let (me, rows) = (Rc::downgrade(self), rows.to_vec());
        list.connect_row_activated(move |_, l| {
            if let (Some(me), Some(r)) = (me.upgrade(), rows.get(l.index() as usize)) {
                me.open(r);
            }
        });
        table.append(&list);
        table
    }

    /// The file's code, whole; a blocked one is accepted here, by the hash of the very text shown.
    fn open(self: &Rc<Self>, r: &RewardRow) {
        let Some(file) = r.file.clone() else { return };
        let text = match rewards::code(&file) {
            Ok(t) => t,
            Err(e) => return self.ctx.toast(&e, Tone::Error),
        };
        let hash = sha(text.as_bytes());
        let ask = r.own() && !rewards::was_read(&self.ctx.data_dir, &file, &hash);
        let d = Dialog::open(
            &self.ctx,
            &crate::monitor::dir_name(&file),
            if ask { tr("This code is yours, or of whoever wrote it: accept it only if you understand it. It does not run yet.") } else { "" },
            if ask { tr("I read it and accept") } else { tr("Close") },
            if ask { Kind::Primary } else { Kind::Secondary },
        );
        d.yes.set_widget_name("recompensa-aceitar");
        d.cancel.set_visible(ask);
        d.append(&widgets::kv("SHA-256", &rewards::short(&hash)));
        let sw = gtk::ScrolledWindow::new();
        sw.set_hscrollbar_policy(gtk::PolicyType::Never);
        sw.set_propagate_natural_height(true);
        sw.set_max_content_height(420);
        sw.set_child(Some(&code_block(&text, "text2")));
        d.append(&sw);
        let me = Rc::downgrade(self);
        d.on_yes(move |d| {
            let Some(me) = me.upgrade().filter(|_| ask) else { return d.close() };
            let (d, file, hash) = (d.clone(), file.clone(), hash.clone());
            let ctx = me.ctx.clone();
            super::password::with_proof(&ctx, tr("Letting this code run is yours to decide."), move |proof| {
                match crate::actions::person(&proof).and_then(|who| rewards::review(&me.ctx.data_dir, &file, &hash, &who)) {
                    Ok(m) => {
                        d.close();
                        me.ctx.toast(&m, Tone::Ok);
                        me.read();
                    }
                    Err(e) => d.refuse(&e),
                }
            });
        });
    }

    fn add(self: &Rc<Self>) {
        let d = gtk::FileDialog::new();
        d.set_title(tr("Add a reward (Python file)"));
        let me = self.clone();
        d.open(Some(&self.ctx.window), gio::Cancellable::NONE, move |r| {
            let Ok(Some(p)) = r.map(|f| f.path()) else { return };
            match rewards::add(&me.ctx.data_dir, &p) {
                Ok(m) => {
                    me.ctx.toast(&m, Tone::Ok);
                    me.read();
                }
                Err(e) => me.ctx.toast(&e, Tone::Error),
            }
        });
    }
}
