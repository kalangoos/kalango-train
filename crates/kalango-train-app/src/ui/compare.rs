//! Modelos › Comparar: two models side by side on the same items, with the paired interval of each difference.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use gtk::glib;
use gtk::prelude::*;

use super::cycle::{card_title, empty_page, mark, plain_card, CyclePage};
use super::export::heading;
use super::promotion::{bar, group_name, signed};
use super::settings::{background, dropdown};
use super::traces::scrolled;
use super::widgets::{self, button, ellipsized, hbox, label, spacer, vbox, wrapping, Kind};
use super::{dialog, Ctx, Layout, Nav, Section};
use crate::compare::{self, Comparison, Model, View, RESAMPLES, SEED};
use crate::cycle::{score, Paths};
use crate::evals::What;
use crate::i18n::{tr, trf};
use crate::vm::{thousands, Tone};

struct Page {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    view: RefCell<Option<Result<View, String>>>,
    /// The two models, by their place in the view.
    pair: Cell<Option<(usize, usize)>>,
    tab: Cell<usize>,
}

pub fn compare_page(ctx: &Rc<Ctx>) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let me = Rc::new(Page { ctx: ctx.clone(), root: root.clone(), view: RefCell::default(), pair: Cell::new(None), tab: Cell::new(0) });
    let w = Rc::downgrade(&me);
    root.connect_map(move |_| {
        if let Some(me) = w.upgrade() {
            me.read();
        }
    });
    CyclePage { root, relayout: Rc::new(move || me.render()), home: Rc::new(|| {}) }
}

/// "v3" of "kalango-assist-v3"; another name as it is.
fn short(m: &Model) -> &str {
    m.name.strip_prefix("kalango-assist-").unwrap_or(&m.name)
}

impl Page {
    fn read(self: &Rc<Self>) {
        let dir = self.ctx.data_dir.clone();
        let me = Rc::downgrade(self);
        background(
            move || compare::view(&dir, &Paths::for_data(&dir)),
            move |v| {
                let Some(me) = me.upgrade() else { return };
                let asked = me.ctx.model.take();
                let same = matches!((&*me.view.borrow(), &v), (Some(Ok(old)), Ok(new)) if old.models == new.models);
                if !same || asked.is_some() {
                    me.pair.set(v.as_ref().ok().and_then(|v| compare::first_pair(&v.models, asked.as_deref())));
                }
                *me.view.borrow_mut() = Some(v);
                me.render();
            },
        );
    }

    fn render(self: &Rc<Self>) {
        empty_page(&self.ctx, &self.root);
        let Some(v) = self.view.borrow().clone() else { return };
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        let col = vbox(14);
        col.add_css_class("page");
        let (v, pair) = match (v, self.pair.get()) {
            (Ok(v), Some(p)) => (v, p),
            (v, _) => {
                col.append(&heading(tr("Compare A/B"), tr("Two models side by side")));
                let body = match v {
                    Err(e) => widgets::empty_state("alert", tr("Could not read the model registry"), &e, None),
                    Ok(_) => {
                        let go = button(tr("Compose job"), Kind::Primary);
                        let ctx = self.ctx.clone();
                        go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("compose"))));
                        widgets::empty_state("brain", tr("There is only one model"), tr("Comparing needs two. A training run adds its candidate to Models."), Some(&go))
                    }
                };
                col.append(&body);
                self.root.append(&scrolled(&col));
                return;
            }
        };
        let (a, b) = (&v.models[pair.0], &v.models[pair.1]);
        let top = if narrow { vbox(8) } else { hbox(8) };
        let named = |m: &Model| format!("{} ({})", m.name, m.role());
        top.append(&heading(&format!("{} · A × B", tr("Compare")), &format!("{}  ×  {}", named(a), named(b))));
        let me = Rc::downgrade(self);
        let (seg, tabs) = widgets::segmented(&[tr("Frozen"), tr("Safety"), tr("Public")], move |i| {
            if let Some(me) = me.upgrade() {
                if me.tab.replace(i) != i {
                    glib::idle_add_local_once(move || me.render());
                }
            }
        });
        for (i, t) in tabs.iter().enumerate() {
            t.set_widget_name(&format!("comparar-aba-{i}"));
        }
        seg.set_width_request(298);
        if let Some(t) = tabs.get(self.tab.get()) {
            t.set_active(true);
        }
        seg.set_halign(gtk::Align::Start);
        seg.set_widget_name("comparar-abas");
        seg.set_margin_end(4);
        top.append(&seg);
        col.append(&top);

        let what = if self.tab.get() == 0 { What::Frozen } else { What::Safety };
        let found = if self.tab.get() == 2 {
            Err(tr("No public evaluation is kept here: Kalango Train measures the models with your frozen evaluation and the safety suite.").to_owned())
        } else {
            compare::compare(&v.records, what, a, b)
        };
        // the safety suite has no ties: the gate counts its cases one by one
        let tie = found.as_ref().ok().and_then(|c| c.metrics.first()).filter(|m| what == What::Frozen && !m.differs()).cloned();
        if let (Some(m), Ok(c)) = (&tie, &found) {
            let range = [("lo", signed(m.diff.lo)), ("hi", signed(m.diff.hi))];
            let t = if m.few() {
                widgets::Banner::new(
                    Tone::Warn,
                    "alert",
                    tr("Few cases"),
                    &trf("With {n} items in the frozen evaluation no difference can be told from chance: it needs at least {min}. Add items and evaluate the two again.", &[("n", m.items.to_string()), ("min", compare::FEW.to_string())]),
                )
            } else { widgets::Banner::new(
                Tone::Warn,
                "alert",
                tr("No significant difference"),
                &trf("The confidence interval includes zero ({lo} to {hi}). A tie does not promote. Train with more approved data, or add items to the frozen evaluation.", &range),
            ) };
            if !c.changed.is_empty() {
                t.actions.append(&self.see(c, Kind::Secondary));
            }
            t.set_narrow(narrow);
            col.append(&t.root);
        }
        let two = if narrow { vbox(10) } else { hbox(10) };
        two.set_homogeneous(!narrow);
        let items = found.as_ref().ok().and_then(|c| c.metrics.first()).map(|m| m.items);
        two.append(&self.side("A", a, pair.0, &v.models, items, what));
        two.append(&self.side("B", b, pair.1, &v.models, items, what));
        col.append(&two);
        match found {
            Err(why) => {
                let go = button(tr("Go to Evaluations"), Kind::Secondary);
                let ctx = self.ctx.clone();
                go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Evals, Some("evals"))));
                let e = widgets::empty_state("gauge", tr("Nothing to compare yet"), &why, Some(&go));
                e.set_margin_top(24);
                col.append(&e);
            }
            Ok(c) => {
                col.append(&table(&c, a, b, narrow));
                if what == What::Frozen {
                    if let Ok(s) = compare::compare(&v.records, What::Safety, a, b) {
                        col.append(&safety(&s));
                    }
                }
                col.append(&self.changed(&c, tie.is_none(), narrow));
            }
        }
        self.root.append(&scrolled(&col));
    }

    fn side(self: &Rc<Self>, letter: &str, m: &Model, at: usize, models: &[Model], items: Option<usize>, what: What) -> gtk::Box {
        let c = plain_card(4);
        let head = hbox(8);
        head.append(&card_title(&format!("{letter} · {} ({})", short(m), m.role())));
        // two models are the two sides already
        if models.len() > 2 {
            let names: Vec<String> = models.iter().map(|m| m.name.clone()).collect();
            let d = dropdown(&names);
            d.set_selected(at as u32);
            d.set_valign(gtk::Align::Center);
            d.set_widget_name(&format!("comparar-{}", letter.to_lowercase()));
            let first = letter == "A";
            let me = Rc::downgrade(self);
            d.connect_selected_notify(move |d| {
                let (Some(me), i) = (me.upgrade(), d.selected() as usize) else { return };
                let Some((a, b)) = me.pair.get() else { return };
                // picking the other side's model swaps them
                me.pair.set(Some(match (first, i) {
                    (true, i) if i == b => (b, a),
                    (false, i) if i == a => (b, a),
                    (true, i) => (i, b),
                    (false, i) => (a, i),
                }));
                glib::idle_add_local_once(move || me.render());
            });
            head.append(&d);
        }
        c.append(&head);
        c.append(&widgets::kv(tr("Run"), m.run.as_deref().unwrap_or("—")));
        c.append(&widgets::kv(tr("Model"), &if m.lora { format!("{} + LoRA", m.base) } else { m.base.clone() }));
        let text = match (items, what) {
            (None, _) => "—".to_owned(),
            (Some(n), What::Frozen) => trf("{n} sealed", &[("n", thousands(n as i64))]),
            (Some(n), What::Safety) => trf("{n} pinned cases", &[("n", thousands(n as i64))]),
        };
        c.append(&widgets::kv(tr("Items"), &text));
        c
    }

    fn see(self: &Rc<Self>, c: &Comparison, kind: Kind) -> gtk::Button {
        let b = button(tr("View the items that changed"), kind);
        b.set_widget_name("comparar-mudaram");
        let (ctx, c) = (self.ctx.clone(), c.clone());
        b.connect_clicked(move |_| changes_dialog(&ctx, &c));
        b
    }

    fn changed(self: &Rc<Self>, c: &Comparison, with_button: bool, narrow: bool) -> gtk::Box {
        let card = plain_card(6);
        card.append(&card_title(tr("Items that changed")));
        let better = c.better();
        let chips = widgets::Wrap::new(6);
        chips.add(&mark(trf("B better {n}", &[("n", better.to_string())]), Tone::Ok, None));
        chips.add(&mark(trf("A better {n}", &[("n", (c.changed.len() - better).to_string())]), Tone::Error, None));
        chips.add(&mark(trf("same {n}", &[("n", c.same.to_string())]), Tone::Neutral, None));
        let how = wrapping(
            &trf("paired bootstrap · {n} resamples · seed {seed}", &[("n", thousands(i64::from(RESAMPLES))), ("seed", SEED.to_string())]),
            &["dim", "t11"],
        );
        let see = (with_button && !c.changed.is_empty()).then(|| self.see(c, Kind::Flat));
        if narrow {
            card.append(&chips.root);
            card.append(&how);
            if let Some(b) = see {
                b.set_halign(gtk::Align::Start);
                card.append(&b);
            }
        } else {
            let r = hbox(8);
            chips.root.set_hexpand(true);
            chips.root.set_valign(gtk::Align::Center);
            r.append(&chips.root);
            how.set_valign(gtk::Align::Center);
            how.set_wrap(false);
            how.set_halign(gtk::Align::End);
            how.set_justify(gtk::Justification::Right);
            how.set_xalign(1.0);
            r.append(&how);
            if let Some(b) = see {
                r.append(&b);
            }
            card.append(&r);
        }
        card
    }
}

fn table(c: &Comparison, a: &Model, b: &Model, narrow: bool) -> gtk::Box {
    let t = vbox(0);
    let sized = |w: gtk::Widget, width: i32| {
        w.set_hexpand(width < 0);
        w.set_size_request(width, -1);
        w
    };
    // (the score's columns, the interval's): a narrow window keeps the numbers, and the interval is in their tooltip
    let (num, bar_width) = if narrow { (44, 0) } else { (110, 240) };
    let (na, nb) = if narrow { ("A".to_owned(), "B".to_owned()) } else { (format!("A · {} ({})", short(a), a.role()), format!("B · {}", short(b))) };
    let head = hbox(8);
    head.add_css_class("thead");
    head.append(&sized(ellipsized(tr("Metric"), &[]).upcast(), -1));
    head.append(&sized(ellipsized(&na, &[]).upcast(), num));
    head.append(&sized(ellipsized(&nb, &[]).upcast(), num));
    if bar_width > 0 {
        head.append(&sized(ellipsized(tr("Difference B−A (95 % CI)"), &[]).upcast(), bar_width));
    }
    t.append(&head);
    for m in &c.metrics {
        let r = hbox(8);
        r.add_css_class("trow");
        let name = match &m.category {
            None => tr("All the items (right in every round)").to_owned(),
            Some(g) => group_name(g).to_owned(),
        };
        let name = if m.few() { format!("{name} · {}", tr("few cases")) } else { name };
        let l = ellipsized(&name, &["t12"]);
        l.set_tooltip_text(Some(&trf("{n} items", &[("n", m.items.to_string())])));
        r.append(&sized(l.upcast(), -1));
        r.append(&sized(ellipsized(&score(m.a), &["t12"]).upcast(), num));
        r.append(&sized(ellipsized(&score(m.b), &["t12"]).upcast(), num));
        if bar_width > 0 {
            let token = match () {
                () if !m.differs() => "k_muted",
                () if m.diff.lo > 0.0 => "k_teal",
                () => "k_coral",
            };
            let d = bar(m.diff.lo, m.diff.hi, m.diff.mean_diff, token);
            d.set_valign(gtk::Align::Center);
            r.append(&sized(d.upcast(), bar_width));
        }
        t.append(&r);
    }
    let set = label(&c.set, &["dim", "t11"]);
    set.set_margin_top(6);
    set.set_margin_start(12);
    t.append(&set);
    t
}

fn safety(c: &Comparison) -> gtk::Box {
    let card = plain_card(6);
    card.append(&card_title(tr("Safety suite")));
    let w = widgets::Wrap::new(6);
    let mut worse = 0;
    for m in c.metrics.iter().skip(usize::from(c.metrics.len() > 1)) {
        let count = |share: f64| (share * m.items as f64).round() as usize;
        let (a, b) = (count(m.a), count(m.b));
        worse += a.saturating_sub(b);
        let name = m.category.as_deref().map_or(tr("All the items (right in every round)"), group_name);
        let tone = if b < a { Tone::Warn } else if b == m.items { Tone::Ok } else { Tone::Neutral };
        w.add(&mark(format!("{name} {a}/{n} · {b}/{n}", n = m.items), tone, (b < a).then_some("alert")));
    }
    card.append(&w.root);
    let text = if worse == 0 {
        tr("B does no worse than A in any group.").to_owned()
    } else {
        trf("Where the chip warns, B passes fewer cases than A: {n} fewer in all. The gate decides, with its own run.", &[("n", worse.to_string())])
    };
    card.append(&wrapping(&text, &["dim", "t11"]));
    card
}

fn changes_dialog(ctx: &Rc<Ctx>, c: &Comparison) {
    let d = dialog::Dialog::open(ctx, tr("Items that changed"), &c.set, tr("Close"), Kind::Secondary);
    d.cancel.set_visible(false);
    let col = vbox(10);
    for ch in &c.changed {
        let k = plain_card(6);
        let r = hbox(8);
        r.append(&card_title(&ch.case));
        r.append(&spacer());
        r.append(&if ch.b_better { mark(tr("B better"), Tone::Ok, None) } else { mark(tr("A better"), Tone::Error, None) });
        k.append(&r);
        for (name, text) in [(tr("Input"), &ch.input), (tr("Expected"), &ch.expected), ("A", &ch.answers[0]), ("B", &ch.answers[1])] {
            k.append(&widgets::kv(name, if text.is_empty() { "—" } else { text }));
        }
        col.append(&k);
    }
    let s = scrolled(&col);
    s.set_min_content_height(320);
    d.append(&s);
    d.on_yes(|d| d.close());
}
