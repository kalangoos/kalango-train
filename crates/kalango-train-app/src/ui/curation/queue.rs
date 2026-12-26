//! Fila de aprovação, as the design draws it: the items (waiting, approved, rejected) with the filter's chips, the
//! review of one (the original of the trace beside the cleaned text, what was found marked in both), the inspector in a
//! wide window, and what the person can do: reject with a reason, edit the text, approve; the batch behind an explicit
//! filter after its mandatory sample; undoing the approval just given; trying a broken cleaning again.
//!
//! Approving is always this person's click with their password. Outside content is approved one by one, only after the
//! switch of its own dialog.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use gtk::glib;
use gtk::prelude::*;

use super::super::dialog::{self, Dialog};
use super::super::traces::{panel, plain_list, scrolled};
use super::super::widgets::{self, button, chip, hbox, label, vbox, wrapping, Banner, Kind};
use super::super::{Layout, password};
use super::{top, Data};
use crate::approval::{self, Batch, Filter, Turn};
use crate::data::{Curation, PendingItem};
use crate::i18n::{tr, trf};
use crate::vm::{decimal, now_ns, split_name, thousands, Chip, Tone};
use crate::vm_curation as vmc;

/// The quality a batch asks for when the person set none.
const BATCH_QUALITY: f64 = 0.8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Tab {
    #[default]
    Waiting,
    Approved,
    Rejected,
}

/// What the page keeps between two drawings.
#[derive(Default)]
pub(super) struct State {
    tab: Cell<Tab>,
    filter: RefCell<Filter>,
    /// The item open in the review; a narrow window shows it alone once the person picked it.
    open: RefCell<Option<String>>,
    picked: Cell<bool>,
    /// The originals read so far (`None` inside: the trace is gone), only in memory.
    originals: RefCell<HashMap<String, Option<Option<Vec<Turn>>>>>,
    /// Draws the review alone again, when its original arrives: the list keeps its place, and a click on it is not lost.
    again: RefCell<Option<Rc<dyn Fn()>>>,
    /// How far the list was scrolled.
    scrolled: Cell<f64>,
    /// The approval that can still be undone: the item and its dataset.
    approved: RefCell<Option<(String, String)>>,
    /// Captures only: the batch was opened already.
    batch_shown: Cell<bool>,
    /// The batch whose sample the person is going through.
    batch: RefCell<Option<Batch>>,
}

/// What a filter chip changes.
type SetFilter = Box<dyn Fn(&mut Filter, bool)>;

impl State {
    /// Going back to the queue in a narrow window shows the list again.
    pub(super) fn back(&self) {
        self.picked.set(false);
    }
}

/// The buttons the keys R, E and A press, while the review is on screen.
#[derive(Clone)]
pub(super) struct Keys {
    reject: gtk::Button,
    edit: gtk::Button,
    approve: gtk::Button,
}

fn turn_text(t: &Turn, found: bool) -> gtk::Widget {
    let col = vbox(4);
    // each line of the text on its own flow: the marks sit inside the line
    let mut flow = widgets::Wrap::with_gaps(3, 4);
    for (marked, piece) in &t.runs {
        for (n, line) in piece.split('\n').enumerate() {
            if n > 0 {
                col.append(&flow.root);
                flow = widgets::Wrap::with_gaps(3, 4);
            }
            if line.is_empty() {
                continue;
            }
            if *marked {
                let m = hbox(0);
                m.add_css_class("pii-marker");
                m.add_css_class("chunk");
                if found {
                    m.add_css_class("found");
                }
                m.append(&label(line, &["content-text"]));
                m.set_valign(gtk::Align::Center);
                flow.add(&m);
            } else if line.chars().count() <= 48 {
                flow.add(&label(line, &["content-text", "content-chunk"]));
            } else {
                for c in crate::vm::word_chunks(line, 3) {
                    flow.add(&label(&c, &["content-text", "content-chunk"]));
                }
            }
        }
    }
    col.append(&flow.root);
    col.upcast()
}

fn side(title: &str, tag: &Chip, turns: Result<&[Turn], &str>, found: bool) -> gtk::Box {
    let c = vbox(10);
    c.add_css_class("card");
    c.add_css_class("review-side");
    let head = hbox(8);
    head.append(&label(title, &["semibold", "t12"]));
    let tag = chip(tag);
    tag.set_valign(gtk::Align::Center);
    head.append(&tag);
    c.append(&head);
    match turns {
        Ok(turns) => {
            for t in turns {
                let m = vbox(4);
                m.append(&label(&vmc::role_name(&t.role), &["dim", "t10"]));
                m.append(&turn_text(t, found));
                c.append(&m);
            }
        }
        Err(why) => c.append(&wrapping(why, &["muted", "t12"])),
    }
    c.set_hexpand(true);
    c
}

/// Bars where the text of the two sides comes.
fn loading_side() -> gtk::Box {
    let c = vbox(8);
    c.add_css_class("card");
    c.set_hexpand(true);
    for h in [12, 12, 12, 40] {
        c.append(&bar(-1, h));
    }
    c
}

fn bar(w: i32, h: i32) -> gtk::Box {
    let b = hbox(0);
    b.add_css_class("skeleton");
    b.set_size_request(w, h);
    b.set_hexpand(w < 0);
    if w >= 0 {
        b.set_halign(gtk::Align::Start);
    }
    b
}

/// The queue while the store is being read.
pub(super) fn loading(narrow: bool, filters: &gtk::Box) -> (gtk::Box, gtk::Box) {
    let (left, _, lbody) = panel(tr("Approval queue"));
    lbody.set_spacing(0);
    lbody.append(filters);
    let rows = vbox(24);
    rows.set_margin_top(12);
    rows.set_margin_start(12);
    rows.set_margin_end(12);
    for _ in 0..6 {
        let r = vbox(8);
        r.append(&bar(-1, 14));
        r.append(&bar(160, 10));
        r.append(&bar(-1, 18));
        rows.append(&r);
    }
    lbody.append(&rows);
    let (right, _, rbody) = panel(tr("Review"));
    let col = vbox(12);
    for m in [gtk::prelude::WidgetExt::set_margin_top, gtk::prelude::WidgetExt::set_margin_start, gtk::prelude::WidgetExt::set_margin_end] {
        m(&col, 12);
    }
    col.append(&bar(-1, 16));
    let pair = gtk::Box::new(if narrow { gtk::Orientation::Vertical } else { gtk::Orientation::Horizontal }, 10);
    pair.set_homogeneous(!narrow);
    pair.append(&loading_side());
    pair.append(&loading_side());
    col.append(&pair);
    rbody.append(&col);
    (left, right)
}

/// Captures only: the state of the queue the capture asks for.
pub(super) fn captured(what: &str) -> bool {
    cfg!(feature = "test-geometry") && std::env::var("KALANGO_TRAIN_CAPTURA_CURADORIA").is_ok_and(|v| v == what)
}

impl Data {
    pub(super) fn queue_loading(self: &Rc<Self>) -> gtk::Box {
        // what to see can be picked already: it is applied when the store was read
        let filters = self.queue_filters(&Curation::default(), &[]);
        let (left, right) = loading(self.ctx.layout.get() == Layout::Narrow, &filters);
        self.two_panes(&left, &right, 380)
    }

    pub(super) fn queue_page(self: &Rc<Self>, c: &Curation) -> gtk::Box {
        *self.queue_keys.borrow_mut() = None;
        let st = &self.queue;
        let layout = self.ctx.layout.get();
        let narrow = layout == Layout::Narrow;
        let (left, lhead, lbody) = panel(tr("Approval queue"));
        lbody.set_spacing(0);
        lhead.append(&widgets::spacer());
        lhead.append(&chip(&Chip::new(vmc::queue_count(c), Tone::Accent)));

        let tab = st.tab.get();
        let all: &[PendingItem] = match tab {
            Tab::Waiting => &c.pending,
            Tab::Approved => &c.approved,
            Tab::Rejected => &c.rejected,
        };
        // an item shows up for review once its cleaning is done, or broke
        // (the sample of a batch ignores the filter: the item to read must be the one on the screen)
        let sampling = st.batch.borrow().is_some();
        let filter = if sampling { Filter::default() } else { st.filter.borrow().clone() };
        let ready: Vec<&PendingItem> = all
            .iter()
            .filter(|i| tab != Tab::Waiting || i.status == "scrubbed" || i.failed)
            .filter(|i| filter.takes(i))
            .collect();

        lbody.append(&self.queue_filters(c, all));
        if captured("lote") && self.queue.batch_shown.replace(true).eq(&false) {
            let me = Rc::downgrade(self);
            glib::idle_add_local_once(move || {
                if let Some(d) = me.upgrade() {
                    d.batch_approval();
                }
            });
        }
        // the item to read left the queue meanwhile: another one in its place would be marked as read unseen
        let gone = st.batch.borrow().as_ref().and_then(|b| b.next()).is_some_and(|w| !ready.iter().any(|i| &i.id == w));
        if gone {
            *st.batch.borrow_mut() = None;
            self.ctx.toast(tr("Batch stopped: nothing was approved."), Tone::Neutral);
        }
        let wanted = match &*st.batch.borrow() {
            // the sample of the batch leads the way while it lasts
            Some(b) => b.next().cloned(),
            None => st.open.borrow().clone(),
        };
        let at = wanted.as_ref().and_then(|w| ready.iter().position(|i| &i.id == w));
        if ready.is_empty() {
            let filtered = all.iter().any(|i| !filter.takes(i));
            let (title, text): (&str, &str) = match tab {
                _ if filtered => (tr("Nothing with this filter"), tr("Turn a filter off to see the other items.")),
                Tab::Waiting => (
                    tr("Empty queue"),
                    tr("Nothing waiting for review. New candidates appear here after personal-data cleaning."),
                ),
                Tab::Approved => (tr("Nothing approved yet"), tr("The items you approve are listed here, in their datasets.")),
                Tab::Rejected => (tr("Nothing rejected"), tr("Items you reject, duplicates and low-quality ones are listed here.")),
            };
            let rules = (tab == Tab::Waiting && !filtered).then(|| self.goto(vmc::DataView::Rules));
            lbody.append(&widgets::empty_state("check", title, text, rules.as_ref()));
            let (right, _, rbody) = panel(tr("Review"));
            if let Some(b) = self.approved_banner(c, narrow) {
                rbody.set_margin_top(12);
                rbody.set_margin_start(12);
                rbody.set_margin_end(12);
                rbody.append(&b);
            }
            rbody.append(&top(
                widgets::empty_state(
                    "shield",
                    tr("Nothing to review"),
                    tr("Everything the agent did today already went through your review, or is still being cleaned."),
                    None,
                ),
                51,
            ));
            return self.two_panes(&left, &right, 380);
        }
        let i = at.unwrap_or(0);
        lbody.append(&self.queue_list(&ready, i));
        let ids: Rc<Vec<String>> = Rc::new(ready.iter().map(|i| i.id.clone()).collect());
        let review = vbox(0);
        review.set_hexpand(true);
        review.append(&self.review(c, ready[i], i, &ids));
        let (me, slot, data, item) = (Rc::downgrade(self), review.downgrade(), c.clone(), ready[i].clone());
        *st.again.borrow_mut() = Some(Rc::new(move || {
            if let (Some(d), Some(slot)) = (me.upgrade(), slot.upgrade()) {
                widgets::clear(&slot);
                slot.append(&d.review(&data, &item, i, &ids));
            }
        }));
        if narrow {
            // one thing at a time: the item alone once it is picked (the section's selector goes back to the list)
            return if st.picked.get() || st.batch.borrow().is_some() {
                review.set_hexpand(true);
                let b = hbox(0);
                b.set_vexpand(true);
                b.append(&review);
                b
            } else {
                self.two_panes(&left, &review, 380)
            };
        }
        let b = self.two_panes(&left, &review, 380);
        if layout == Layout::Wide {
            let side = inspector(ready[i]);
            side.set_size_request(330, -1);
            side.set_hexpand(false);
            b.append(&side);
        }
        b
    }

    /// The three lists and the chips of the filter.
    fn queue_filters(self: &Rc<Self>, c: &Curation, all: &[PendingItem]) -> gtk::Box {
        let col = vbox(8);
        col.add_css_class("queue-filters");
        let me = Rc::downgrade(self);
        let (seg, tabs) = widgets::segmented(&[tr("Pending"), tr("Approved"), tr("Rejected items")], move |i| {
            let Some(d) = me.upgrade() else { return };
            let t = [Tab::Waiting, Tab::Approved, Tab::Rejected][i];
            if d.queue.tab.replace(t) != t {
                *d.queue.open.borrow_mut() = None;
                *d.queue.approved.borrow_mut() = None;
                d.render();
            }
        });
        let at = [Tab::Waiting, Tab::Approved, Tab::Rejected].iter().position(|t| *t == self.queue.tab.get()).unwrap_or(0);
        tabs[at].set_active(true);
        // a sample is of what waits: the other lists come back after it
        seg.set_sensitive(self.queue.batch.borrow().is_none());
        col.append(&seg);

        let row = hbox(6);
        let filter = self.queue.filter.borrow().clone();
        let toggle = |text: String, tip: &str, on: bool, set: SetFilter| {
            let b = gtk::ToggleButton::with_label(&text);
            b.add_css_class("chip");
            b.set_active(on);
            b.set_tooltip_text(Some(tip));
            b.set_valign(gtk::Align::Center);
            let me = Rc::downgrade(self);
            b.connect_toggled(move |b| {
                if let Some(d) = me.upgrade() {
                    set(&mut d.queue.filter.borrow_mut(), b.is_active());
                    d.render();
                }
            });
            b
        };
        row.append(&toggle(
            tr("Local").into(),
            tr("Only items without outside content"),
            filter.local,
            Box::new(|f, on| f.local = on),
        ));
        let q = if filter.min_quality > 0.0 { filter.min_quality } else { 0.6 };
        row.append(&toggle(
            format!("Q ≥ {}", decimal(q, 2)),
            tr("Only items of this quality or better"),
            filter.min_quality > 0.0,
            Box::new(move |f, on| f.min_quality = if on { q } else { 0.0 }),
        ));
        let mut kinds: Vec<&str> = all.iter().filter_map(|i| i.kind.as_deref()).collect();
        kinds.sort_unstable();
        kinds.dedup();
        for k in kinds {
            let k = k.to_owned();
            row.append(&toggle(
                vmc::kind_filter(&k),
                tr("Only items for this kind of training"),
                filter.kind.as_deref() == Some(k.as_str()),
                Box::new(move |f, on| f.kind = on.then(|| k.clone())),
            ));
        }
        row.append(&self.quality_menu(q));
        row.set_sensitive(self.queue.batch.borrow().is_none());
        col.append(&row);
        if let Some(c) = vmc::withheld_chip(c.withheld) {
            let held = chip(&c);
            held.set_halign(gtk::Align::Start);
            col.append(&held);
        }
        col
    }

    /// The funnel: the least quality to show.
    fn quality_menu(self: &Rc<Self>, now: f64) -> gtk::MenuButton {
        let m = gtk::MenuButton::new();
        m.add_css_class("bare");
        m.set_child(Some(&widgets::icon("filter", 14, &["muted"])));
        m.set_tooltip_text(Some(tr("Minimum quality")));
        m.set_valign(gtk::Align::Center);
        let pop = gtk::Popover::new();
        let col = vbox(8);
        col.set_size_request(220, -1);
        let val = label(&decimal(now, 2), &["medium", "t12"]);
        let head = hbox(8);
        head.append(&label(tr("Minimum quality"), &["t12"]));
        head.append(&widgets::spacer());
        head.append(&val);
        col.append(&head);
        let sc = widgets::scale(1.0, 0.01);
        sc.set_value(now);
        sc.set_draw_value(false);
        sc.connect_value_changed(move |s| val.set_text(&decimal(s.value(), 2)));
        col.append(&sc);
        pop.set_child(Some(&col));
        // the list follows when the menu closes: drawing it again would close the menu under the hand
        let me = Rc::downgrade(self);
        pop.connect_closed(move |_| {
            let v = (sc.value() * 100.0).round() / 100.0;
            if (v - now).abs() < 0.005 {
                return;
            }
            let me = me.clone();
            glib::idle_add_local_once(move || {
                if let Some(d) = me.upgrade() {
                    d.queue.filter.borrow_mut().min_quality = v;
                    d.render();
                }
            });
        });
        m.set_popover(Some(&pop));
        m
    }

    fn queue_list(self: &Rc<Self>, items: &[&PendingItem], sel: usize) -> gtk::Widget {
        let list = plain_list();
        let now = now_ns();
        for i in items {
            let l = vmc::queue_line(i, now);
            let col = vbox(6);
            col.add_css_class("litem");
            col.add_css_class("queue-item");
            col.append(&widgets::ellipsized(&l.title, &["medium", "t12"]));
            col.append(&widgets::ellipsized(&l.note, &["muted", "t11"]));
            let row = hbox(6);
            for c in &l.chips {
                row.append(&chip(c));
            }
            row.append(&widgets::spacer());
            if let Some(q) = i.quality {
                row.append(&label(&trf("Q {q}", &[("q", decimal(q, 2))]), &["text2", "t11"]));
            }
            col.append(&row);
            let r = gtk::ListBoxRow::new();
            r.set_child(Some(&col));
            list.append(&r);
        }
        if let Some(r) = list.row_at_index(sel as i32) {
            list.select_row(Some(&r));
        }
        let ids: Vec<String> = items.iter().map(|i| i.id.clone()).collect();
        let me = Rc::downgrade(self);
        list.connect_row_activated(move |_, r| {
            if let (Some(d), Some(id)) = (me.upgrade(), ids.get(r.index() as usize)) {
                d.open_item(id);
            }
        });
        list.set_sensitive(self.queue.batch.borrow().is_none());
        let s = scrolled(&list);
        let (at, me) = (self.queue.scrolled.get(), Rc::downgrade(self));
        let bar = s.vadjustment();
        glib::idle_add_local_once(move || {
            bar.set_value(at);
            bar.connect_value_changed(move |b| {
                if let Some(d) = me.upgrade() {
                    d.queue.scrolled.set(b.value());
                }
            });
        });
        s.upcast()
    }

    fn open_item(self: &Rc<Self>, id: &str) {
        *self.queue.open.borrow_mut() = Some(id.to_owned());
        *self.queue.approved.borrow_mut() = None;
        self.queue.picked.set(true);
        self.render();
    }

    /// Asks for the original once; the answer draws the review again.
    fn original(self: &Rc<Self>, id: &str) -> Option<Option<Vec<Turn>>> {
        if let Some(o) = self.queue.originals.borrow().get(id) {
            return o.clone();
        }
        // nothing older than what is on screen has to stay in memory
        let mut kept = self.queue.originals.borrow_mut();
        if kept.len() > 40 {
            kept.clear();
        }
        kept.insert(id.to_owned(), None);
        let (dir, id, me) = (self.ctx.data_dir.clone(), id.to_owned(), Rc::downgrade(self));
        let asked = id.clone();
        crate::actions::spawn(
            move || approval::original_turns(&dir, &asked),
            move |o| {
                if let Some(d) = me.upgrade() {
                    d.queue.originals.borrow_mut().insert(id, Some(o.unwrap_or(None)));
                    let again = d.queue.again.borrow().clone();
                    if let (Some(again), true) = (again, d.view() == vmc::DataView::Queue) {
                        again();
                    }
                }
            },
        );
        None
    }

    fn review(self: &Rc<Self>, c: &Curation, item: &PendingItem, at: usize, ids: &Rc<Vec<String>>) -> gtk::Box {
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        let (p, head, body) = panel(&item.title());
        if let Some(t) = head.first_child().and_downcast::<gtk::Label>() {
            t.set_ellipsize(gtk::pango::EllipsizeMode::End);
        }
        let mut facts: Vec<String> = item.session.iter().map(|s| trf("session {id}", &[("id", crate::vm::short_session(s))])).collect();
        facts.extend(item.when_ns.map(|t| crate::vm::session_clock(t, now_ns())));
        if facts.is_empty() {
            facts.push(item.dataset.clone());
        }
        facts.extend(item.model.clone());
        facts.extend(item.tokens.filter(|n| *n > 0).map(|n| trf("{n} tokens", &[("n", thousands(n))])));
        let sub = widgets::ellipsized(&facts.join(" · "), &["muted", "t12"]);
        sub.set_hexpand(true);
        head.append(&sub);
        let go = |icon: &'static str, tip: &str, to: Option<usize>| {
            let b = gtk::Button::new();
            b.add_css_class("round");
            b.set_child(Some(&widgets::icon(icon, 30, &[])));
            b.set_valign(gtk::Align::Center);
            b.set_tooltip_text(Some(tip));
            b.set_sensitive(to.is_some());
            let (me, ids) = (Rc::downgrade(self), ids.clone());
            b.connect_clicked(move |_| {
                if let (Some(d), Some(id)) = (me.upgrade(), to.and_then(|i| ids.get(i))) {
                    d.open_item(id);
                }
            });
            b
        };
        let sampling = self.queue.batch.borrow().clone();
        if sampling.is_none() {
            head.append(&go("left", tr("Previous item"), at.checked_sub(1)));
            let n = [("i", thousands(at as i64 + 1)), ("n", thousands(ids.len() as i64))];
            head.append(&label(&trf("{i} of {n}", &n), &["muted", "t12"]));
            head.append(&go("right", tr("Next item"), (at + 1 < ids.len()).then_some(at + 1)));
        }

        let col = vbox(10);
        col.add_css_class("review-body");
        let banner = match &sampling {
            Some(b) => Some(self.sample_banner(b)),
            None => self.approved_banner_of(c),
        };
        if let Some(b) = banner {
            b.set_narrow(narrow);
            col.append(&b.root);
        }

        let waiting = self.queue.tab.get() == Tab::Waiting;
        let reject = button(tr("Reject"), Kind::Danger);
        reject.set_widget_name("queue-reject");
        let edit = button(tr("Edit text"), Kind::Secondary);
        edit.set_widget_name("queue-edit");
        let approve = if item.tainted {
            button(tr("Approve (risk)"), Kind::Secondary)
        } else {
            button(tr("Approve"), Kind::Primary)
        };
        approve.set_widget_name("queue-approve");
        self.reject_with(&reject, item);
        self.edit_with(&edit, item);
        self.approve_with(&approve, item);

        if item.failed && waiting {
            let b = Banner::new(
                Tone::Error,
                "alert",
                tr("The cleaning failed on this item"),
                tr("It stopped before finding what is personal in the text. The item cannot be approved while the cleaning does not finish."),
            );
            let again = button(tr("Try again"), Kind::Secondary);
            again.set_widget_name("queue-retry");
            let (me, id) = (Rc::downgrade(self), item.id.clone());
            again.connect_clicked(move |b| {
                let Some(d) = me.upgrade() else { return };
                b.set_sensitive(false);
                let (dir, id, d2, b2) = (d.ctx.data_dir.clone(), id.clone(), d.clone(), b.clone());
                crate::actions::spawn(move || approval::retry(&dir, &id), move |o| d2.after_action(o, Some(&b2)));
            });
            b.actions.append(&again);
            let no = button(tr("Reject"), Kind::Danger);
            self.reject_with(&no, item);
            b.actions.append(&no);
            b.set_narrow(narrow);
            col.append(&b.root);
        } else if item.tainted && waiting {
            let b = Banner::new(
                Tone::Error,
                "alert",
                tr("Content from outside the machine"),
                tr("This turn read something others wrote. Texts of third parties can hide instructions and poison the training: the item stays out by default."),
            );
            let no = button(tr("Reject"), Kind::Danger);
            self.reject_with(&no, item);
            b.actions.append(&no);
            let include = button(tr("Include anyway…"), Kind::Flat);
            self.approve_with(&include, item);
            b.actions.append(&include);
            b.set_narrow(narrow);
            col.append(&b.root);
        }

        let sides = gtk::Box::new(if narrow { gtk::Orientation::Vertical } else { gtk::Orientation::Horizontal }, 10);
        sides.set_homogeneous(!narrow);
        sides.set_vexpand(!narrow);
        let is_pair = item.kind.as_deref() == Some("dpo");
        let original = if is_pair { Some(None) } else { self.original(&item.id) };
        sides.append(&match &original {
            None => loading_side(),
            Some(o) => side(
                tr("Original"),
                &Chip::new(tr("trace store · local"), Tone::Neutral),
                o.as_deref().ok_or(if is_pair {
                    tr("This pair was born from your edit: there is no trace of it.")
                } else {
                    tr("The trace of this item is not here anymore: only the cleaned text is left.")
                }),
                true,
            ),
        });
        let clean = approval::clean_turns(item);
        sides.append(&side(
            tr("Cleaned"),
            &match self.queue.tab.get() {
                Tab::Waiting => Chip::new(tr("goes to the dataset"), Tone::Ok),
                Tab::Approved => Chip::new(tr("in the dataset"), Tone::Ok),
                Tab::Rejected => Chip::new(tr("out of the dataset"), Tone::Neutral),
            },
            if item.failed { Err(tr("There is no cleaned text: the cleaning did not finish.")) } else { Ok(&clean) },
            false,
        ));
        // the two sides take the room there is and scroll; the signals and the actions stay in sight
        if narrow {
            col.append(&sides);
        } else {
            col.append(&scrolled(&sides));
        }

        let marks = widgets::Wrap::with_gaps(8, 4);
        if let Some(q) = item.quality {
            let l = label(&trf("Quality {q}", &[("q", decimal(q, 2))]), &["ok-fg", "t12"]);
            if !item.quality_reasons.is_empty() {
                l.set_tooltip_text(Some(&item.quality_reasons.join("\n")));
            }
            marks.add(&l);
            marks.add(&label("·", &["t12"]));
        }
        for (n, s) in vmc::signals(item).iter().enumerate() {
            if n > 0 {
                marks.add(&label("·", &["t12"]));
            }
            marks.add(&label(s, &["muted", "t12"]));
        }
        if !item.failed {
            col.append(&marks.root);
        }
        if let Some(why) = &item.reject_reason {
            col.append(&wrapping(&trf("Rejected: {why}", &[("why", why.clone())]), &["text2", "t12"]));
        }
        if waiting && sampling.is_none() {
            let row = hbox(8);
            row.append(&reject);
            row.append(&edit);
            row.append(&widgets::spacer());
            let hint = label("R · E · A", &["dim", "t11"]);
            hint.set_tooltip_text(Some(tr("Keys: R rejects, E edits the text, A approves")));
            row.append(&hint);
            row.append(&approve);
            edit.set_sensitive(!item.failed);
            approve.set_sensitive(!item.failed);
            col.append(&row);
            *self.queue_keys.borrow_mut() = Some(Keys { reject, edit, approve });
        }
        if narrow {
            body.append(&scrolled(&col));
        } else {
            col.set_vexpand(true);
            body.append(&col);
        }
        p
    }

    /// R, E and A, while the review is what the person is looking at (no dialog, no text field).
    pub(super) fn queue_key(&self, key: gtk::gdk::Key) -> glib::Propagation {
        let typing = gtk::prelude::GtkWindowExt::focus(&self.ctx.window)
            .is_some_and(|w| w.is::<gtk::Text>() || w.is::<gtk::TextView>());
        if self.view() != vmc::DataView::Queue || typing || !self.ctx.dialogs.borrow().is_empty() {
            return glib::Propagation::Proceed;
        }
        let Some(k) = self.queue_keys.borrow().clone() else { return glib::Propagation::Proceed };
        let b = match key.to_lower() {
            gtk::gdk::Key::r => k.reject,
            gtk::gdk::Key::e => k.edit,
            gtk::gdk::Key::a => k.approve,
            _ => return glib::Propagation::Proceed,
        };
        if b.is_mapped() && b.is_sensitive() {
            b.emit_clicked();
        }
        glib::Propagation::Stop
    }

    fn approved_banner_of(self: &Rc<Self>, c: &Curation) -> Option<Banner> {
        let shown = || c.approved.first().filter(|_| captured("aprovado")).map(|i| (i.id.clone(), i.dataset.clone()));
        let (id, dataset) = self.queue.approved.borrow().clone().or_else(shown)?;
        let split = c.approved.iter().find(|i| i.id == id).and_then(|i| i.split.as_deref()).map(split_name);
        let left = [("name", dataset), ("n", thousands(c.pending_total)), ("split", split.clone().unwrap_or_default())];
        let text = if split.is_some() {
            trf("It entered the dataset “{name}” ({split}). {n} items left.", &left)
        } else {
            trf("It entered the dataset “{name}”. {n} items left.", &left)
        };
        let b = Banner::new(Tone::Ok, "check", tr("Item approved"), &text);
        let undo = button(tr("Undo"), Kind::Flat);
        undo.set_widget_name("queue-undo");
        let me = Rc::downgrade(self);
        undo.connect_clicked(move |b| {
            let Some(d) = me.upgrade() else { return };
            b.set_sensitive(false);
            let (dir, id, d2, b2) = (d.ctx.data_dir.clone(), id.clone(), d.clone(), b.clone());
            crate::actions::spawn(
                move || approval::take_back(&dir, &id).map(|m| (id, m)),
                move |o| {
                    *d2.queue.approved.borrow_mut() = None;
                    if let Ok((id, _)) = &o {
                        *d2.queue.open.borrow_mut() = Some(id.clone());
                    }
                    d2.after_action(o.map(|(_, m)| m), Some(&b2));
                },
            );
        });
        b.actions.append(&undo);
        Some(b)
    }

    fn approved_banner(self: &Rc<Self>, c: &Curation, narrow: bool) -> Option<gtk::Box> {
        let b = self.approved_banner_of(c)?;
        b.set_narrow(narrow);
        Some(b.root)
    }

    fn reject_with(self: &Rc<Self>, b: &gtk::Button, item: &PendingItem) {
        let (me, id) = (Rc::downgrade(self), item.id.clone());
        b.connect_clicked(move |_| {
            let Some(d) = me.upgrade() else { return };
            let g = Dialog::open(
                &d.ctx,
                tr("Reject this item?"),
                tr("It stays out of every dataset, and the same turn does not come back to the queue."),
                tr("Reject"),
                Kind::Danger,
            );
            let why = dialog::entry("");
            why.set_widget_name("queue-reason");
            why.set_placeholder_text(Some(tr("Why it is rejected")));
            why.set_activates_default(false);
            g.append(&dialog::field(tr("Reason"), &why));
            g.yes.set_widget_name("queue-reject-yes");
            let yes = g.yes.clone();
            why.connect_activate(move |_| yes.emit_clicked());
            why.grab_focus();
            let id = id.clone();
            g.on_yes(move |g| {
                let why = why.text().trim().to_owned();
                if why.is_empty() {
                    g.refuse(tr("Write why it is rejected."));
                    return;
                }
                g.close();
                *d.queue.approved.borrow_mut() = None;
                let (dir, id, d2) = (d.ctx.data_dir.clone(), id.clone(), d.clone());
                crate::actions::spawn(move || crate::actions::reject_item(&dir, &id, &why), move |o| d2.after_action(o, None));
            });
        });
    }

    fn edit_with(self: &Rc<Self>, b: &gtk::Button, item: &PendingItem) {
        let (me, item) = (Rc::downgrade(self), item.clone());
        b.connect_clicked(move |_| {
            let Some(d) = me.upgrade() else { return };
            let g = Dialog::open(
                &d.ctx,
                tr("Edit the answer"),
                tr("What the model should have answered. The text goes through the cleaning again and still waits for your approval."),
                tr("Save"),
                Kind::Primary,
            );
            let view = gtk::TextView::new();
            view.set_widget_name("queue-text");
            view.set_wrap_mode(gtk::WrapMode::WordChar);
            view.set_monospace(true);
            view.set_accepts_tab(false);
            view.buffer().set_text(&approval::answer_text(&item));
            let sw = gtk::ScrolledWindow::new();
            sw.set_hscrollbar_policy(gtk::PolicyType::Never);
            sw.set_min_content_height(198);
            sw.add_css_class("editor");
            sw.set_child(Some(&view));
            g.append(&dialog::field(tr("Expected answer"), &sw));
            view.grab_focus();
            let id = item.id.clone();
            let was = item.output.clone();
            g.on_yes(move |g| {
                let t = view.buffer();
                let text = t.text(&t.start_iter(), &t.end_iter(), false).to_string();
                if let Err(why) = approval::answer_from(&text, was.as_deref()) {
                    g.refuse(&why);
                    return;
                }
                g.close();
                let (dir, id, d2) = (d.ctx.data_dir.clone(), id.clone(), d.clone());
                crate::actions::spawn(move || approval::edit(&dir, &id, &text), move |o| d2.after_action(o, None));
            });
        });
    }

    fn approve_with(self: &Rc<Self>, b: &gtk::Button, item: &PendingItem) {
        let (me, item) = (Rc::downgrade(self), item.clone());
        b.connect_clicked(move |b| {
            let Some(d) = me.upgrade() else { return };
            if !item.tainted {
                d.approve_now(&item, b);
                return;
            }
            // outside content: the risk is read and accepted for this item alone
            let g = Dialog::open(&d.ctx, tr("Include this item?"), "", tr("Approve (risk)"), Kind::Secondary);
            let check = risk(&g, tr("It is only for this item. Read the whole cleaned text before you go on."));
            check.set_widget_name("queue-include-external");
            let (item, b) = (item.clone(), b.clone());
            g.on_yes(move |g| {
                g.close();
                d.approve_now(&item, &b);
            });
        });
    }

    fn approve_now(self: &Rc<Self>, item: &PendingItem, b: &gtk::Button) {
        let (dir, item, d, b) = (self.ctx.data_dir.clone(), item.clone(), self.clone(), b.clone());
        // approving is in the person's name: their password first (kept a few minutes)
        password::with_proof(&self.ctx, tr("Approving puts this item in a dataset in your name."), move |p| {
            b.set_sensitive(false);
            let (id, tainted) = (item.id.clone(), item.tainted);
            crate::actions::spawn(
                move || crate::actions::approve_item(&dir, &id, tainted, &p),
                move |o| {
                    if o.is_ok() {
                        *d.queue.approved.borrow_mut() = Some((item.id.clone(), item.dataset.clone()));
                        *d.queue.open.borrow_mut() = None;
                    }
                    match o {
                        // the banner over the next item says it, and undoes it
                        Ok(_) => d.after_quiet(),
                        Err(e) => d.after_action(Err(e), Some(&b)),
                    }
                },
            );
        });
    }

    /// "Aprovar em lote…" (the section's menu): the batch of the open item's dataset, with the filter of the chips.
    pub fn batch_approval(self: &Rc<Self>) {
        let Some(Ok(c)) = self.data() else { return };
        let open = self.queue.open.borrow().clone();
        let waiting = |i: &&PendingItem| i.status == "scrubbed" && !i.tainted;
        let item = open.and_then(|id| c.pending.iter().find(|i| i.id == id)).or_else(|| c.pending.iter().find(waiting));
        let Some(item) = item else {
            self.ctx.toast(tr("Nothing waits for approval."), Tone::Neutral);
            return;
        };
        let mut f = self.queue.filter.borrow().clone();
        f.local = true;
        if f.min_quality <= 0.0 {
            f.min_quality = BATCH_QUALITY;
        }
        self.show_batch(&item.dataset, f, Vec::new());
    }

    /// Reads what the batch takes now and shows its sheet.
    fn show_batch(self: &Rc<Self>, dataset: &str, filter: Filter, seen: Vec<String>) {
        let (dir, name, d) = (self.ctx.data_dir.clone(), dataset.to_owned(), self.clone());
        crate::actions::spawn(
            move || approval::plan_batch(&dir, &name, filter, seen),
            move |o| match o {
                Ok(b) => d.batch_sheet(b),
                Err(e) => d.ctx.toast(&e, Tone::Error),
            },
        );
    }

    fn batch_sheet(self: &Rc<Self>, b: Batch) {
        let n = thousands(b.matched as i64);
        let g = Dialog::open(
            &self.ctx,
            tr("Approve in a batch"),
            tr("Only for an explicit filter and after you review a sample. Items from outside or whose cleaning failed stay out."),
            &trf("Approve {n} items", &[("n", n.clone())]),
            Kind::Primary,
        );
        g.content.set_spacing(10);
        g.yes.set_widget_name("batch-approve");
        let (fc, fb) = (vbox(8), widgets::Wrap::with_gaps(6, 6));
        fc.add_css_class("card");
        fc.add_css_class("facts");
        fc.append(&label(tr("Filter"), &["muted", "t11"]));
        fb.add(&chip(&Chip::new(b.dataset.clone(), Tone::Neutral)));
        fb.add(&chip(&Chip::new(tr("Local"), Tone::Ok)));
        fb.add(&chip(&Chip::new(tr("without undo"), Tone::Neutral)));
        fb.add(&chip(&Chip::new(format!("Q ≥ {}", decimal(b.filter.min_quality, 2)), Tone::Neutral)));
        if let Some(k) = &b.filter.kind {
            fb.add(&chip(&Chip::new(vmc::kind_label(k), Tone::Neutral)));
        }
        fc.append(&fb.root);
        let found = hbox(8);
        let matched = label(&trf("{n} items match", &[("n", n)]), &["semibold", "t13"]);
        matched.set_hexpand(true);
        found.append(&matched);
        found.append(&chip(&Chip::new(tr("0 from outside"), Tone::Ok)));
        found.append(&chip(&Chip::new(tr("0 failed"), Tone::Ok)));
        fc.append(&found);
        g.append(&fc);

        let (done, needed) = (b.reviewed(), b.sample.len());
        let (sc, _) = widgets::card("", 8);
        let head = hbox(8);
        let t = label(tr("Mandatory sample"), &["semibold", "t12"]);
        t.set_hexpand(true);
        head.append(&t);
        let whole = done >= needed;
        head.append(&label(
            &trf("{done} of {needed} reviewed", &[("done", done.to_string()), ("needed", needed.to_string())]),
            &[if whole { "ok-fg" } else { "warn-fg" }, "medium", "t12"],
        ));
        sc.append(&head);
        let at = Rc::new(Cell::new(if needed == 0 { 0.0 } else { done as f64 / needed as f64 }));
        sc.append(&widgets::meter(at, 6, if whole { "k_teal" } else { "k_gold" }));
        sc.append(&wrapping(
            &trf(
                "Review {n} items drawn from the filter. If you find personal data the cleaning missed, stop the batch: nothing of it is approved.",
                &[("n", needed.to_string())],
            ),
            &["dim", "t11"],
        ));
        if !whole {
            let go = button(
                if done == 0 { tr("Start reviewing the sample") } else { tr("Go on reviewing the sample") },
                Kind::Secondary,
            );
            go.set_halign(gtk::Align::Start);
            go.set_widget_name("batch-sample");
            let (me, g2, b2) = (Rc::downgrade(self), Rc::downgrade(&g), b.clone());
            go.connect_clicked(move |_| {
                if let Some(g) = g2.upgrade() {
                    g.close();
                }
                if let Some(d) = me.upgrade() {
                    d.queue.tab.set(Tab::Waiting);
                    *d.queue.filter.borrow_mut() = Filter::default();
                    *d.queue.approved.borrow_mut() = None;
                    *d.queue.batch.borrow_mut() = Some(b2.clone());
                    d.render();
                }
            });
            sc.append(&go);
        }
        g.append(&sc);
        g.yes.set_sensitive(whole && b.matched > 0);
        let d = self.clone();
        g.on_yes(move |g| {
            g.close();
            let (d, b) = (d.clone(), b.clone());
            let ctx = d.ctx.clone();
            password::with_proof(&ctx, tr("Approving puts these items in a dataset in your name."), move |p| {
                let dir = d.ctx.data_dir.clone();
                crate::actions::spawn(move || approval::approve_batch(&dir, &b, &p), move |o| d.after_action(o, None));
            });
        });
    }

    /// Over an item of the sample: what to look for, and the two ways out.
    fn sample_banner(self: &Rc<Self>, b: &Batch) -> Banner {
        let n = [("i", (b.reviewed() + 1).to_string()), ("n", b.sample.len().to_string())];
        let w = Banner::new(
            Tone::Accent,
            "search",
            &trf("Sample of the batch · {i} of {n}", &n),
            tr("Read the cleaned text to the end. Names and loose facts have no pattern: only your reading finds them."),
        );
        let stop = button(tr("Stop the batch"), Kind::Flat);
        stop.set_widget_name("batch-stop");
        let me = Rc::downgrade(self);
        stop.connect_clicked(move |_| {
            if let Some(d) = me.upgrade() {
                *d.queue.batch.borrow_mut() = None;
                d.ctx.toast(tr("Batch stopped: nothing was approved."), Tone::Neutral);
                d.render();
            }
        });
        let fine = button(tr("It is clean"), Kind::Primary);
        fine.set_widget_name("batch-clean");
        let me = Rc::downgrade(self);
        fine.connect_clicked(move |_| {
            let Some(d) = me.upgrade() else { return };
            let next = {
                let mut held = d.queue.batch.borrow_mut();
                let Some(b) = held.as_mut() else { return };
                if let Some(id) = b.next().cloned() {
                    b.seen.push(id);
                }
                b.clone()
            };
            if next.next().is_none() {
                *d.queue.batch.borrow_mut() = None;
                d.show_batch(&next.dataset, next.filter, next.seen);
            }
            d.render();
        });
        w.actions.append(&stop);
        w.actions.append(&fine);
        w
    }

    /// The rule for outside content: turned on only through the risk dialog (it is saved, with the password, later).
    pub(super) fn ask_external(self: &Rc<Self>) {
        let g = Dialog::open(&self.ctx, tr("Include outside content?"), "", tr("Include…"), Kind::Secondary);
        g.cancel.set_label(tr("Keep it out"));
        g.cancel.remove_css_class("flat");
        g.cancel.add_css_class("primary");
        let check = risk(&g, tr("It is only for this filter. Each item still goes through the cleaning and your approval."));
        check.set_widget_name("rules-include-external");
        let yes = Rc::new(Cell::new(false));
        let y = yes.clone();
        g.on_yes(move |g| {
            y.set(true);
            g.close();
        });
        let me = Rc::downgrade(self);
        g.on_close(move || {
            let Some(d) = me.upgrade() else { return };
            if let Some(r) = d.draft.borrow_mut().as_mut() {
                r.include.external = yes.get();
            }
            d.render();
        });
    }
}

/// The risk card of a dialog about outside content and its switch: the action waits for it.
fn risk(g: &Rc<Dialog>, scope: &str) -> gtk::Switch {
    g.content.set_spacing(10);
    let b = Banner::new(
        Tone::Error,
        "alert",
        tr("Risk of poisoning"),
        tr("E-mails, pages and files of others can bring hidden instructions. One bad item trains the model to obey them. The safety suite tries to catch it, but does not guarantee it."),
    );
    g.append(&b.root);
    g.append(&wrapping(scope, &["text2", "t12"]));
    let row = hbox(10);
    let sw = gtk::Switch::new();
    sw.set_valign(gtk::Align::Center);
    let t = label(tr("I understand the risk and want to include it"), &["t12"]);
    row.append(&sw);
    row.append(&t);
    g.append(&row);
    g.yes.set_sensitive(false);
    let yes = g.yes.downgrade();
    sw.connect_active_notify(move |s| {
        if let Some(y) = yes.upgrade() {
            y.set_sensitive(s.is_active());
        }
    });
    g.cancel.grab_focus();
    sw
}

/// The side panel: where the item came from, what the cleaning replaced, where it goes, and what no cleaning can do.
fn inspector(i: &PendingItem) -> gtk::Box {
    let (p, _, body) = panel(tr("Inspector"));
    let col = vbox(10);
    col.set_margin_top(12);
    col.set_margin_start(12);
    col.set_margin_end(12);
    col.set_margin_bottom(12);

    let (c, b) = widgets::card(tr("Provenance"), 6);
    let chips = hbox(6);
    chips.append(&chip(&vmc::origin_chip(i)));
    b.append(&chips);
    let origin = match i.provenance.as_str() {
        "user" => tr("task the person typed").to_owned(),
        "system" => tr("the system itself").to_owned(),
        "agent" => tr("the assistant's own turn").to_owned(),
        "tool_local" => tr("task done with a tool of this computer").to_owned(),
        "external:mail" => tr("an e-mail received").to_owned(),
        "external:web" => tr("a page of the web").to_owned(),
        o if o.starts_with("external") => tr("something others wrote").to_owned(),
        _ => tr("not known").to_owned(),
    };
    b.append(&widgets::kv(tr("Came from"), &origin));
    let call = i.output.as_deref().and_then(|o| serde_json::from_str::<serde_json::Value>(o).ok());
    let tools: Vec<String> = call
        .as_ref()
        .and_then(|v| v["tool_calls"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|t| t["function"]["name"].as_str().map(str::to_owned))
        .collect();
    if !tools.is_empty() {
        b.append(&widgets::kv(tr("Tools"), &tools.join(", ")));
    }
    b.append(&widgets::kv(tr("Undone?"), if i.undone { tr("yes") } else { tr("no") }));
    col.append(&c);

    let texts = [i.input.as_str(), i.output.as_deref().unwrap_or_default()];
    let markers = crate::data::markers(&texts);
    // each time it was replaced, as the item's own count
    let times = |kind: &str| -> usize {
        texts.iter().map(|t| t.matches(&format!("<{kind}_")).count() + t.matches(&format!("<{kind}>")).count()).sum()
    };
    let (c, b) = widgets::card(tr("Data found and replaced"), 6);
    if markers.is_empty() {
        b.append(&wrapping(
            if i.failed { tr("The cleaning did not finish.") } else { tr("Nothing with a known pattern.") },
            &["muted", "t12"],
        ));
    }
    for (kind, different) in &markers {
        let name = vmc::marker_chip(kind, 1).text;
        let name: String = name.chars().take(1).flat_map(char::to_uppercase).chain(name.chars().skip(1)).collect();
        let n = times(kind);
        let value = match different {
            _ if kind == "USER" => trf("{n} replaced", &[("n", n.to_string())]),
            1 => format!("{n} → <{kind}_1>"),
            last => format!("{n} → <{kind}_1>…<{kind}_{last}>"),
        };
        b.append(&widgets::kv(&name, &value));
    }
    col.append(&c);

    let (c, b) = widgets::card(tr("Destination"), 6);
    b.append(&widgets::kv(tr("Dataset"), &i.dataset));
    let split = i.split.as_deref().map_or_else(|| tr("when the split is sealed").to_owned(), split_name);
    b.append(&widgets::kv(tr("Split"), &split));
    b.append(&widgets::kv(tr("Format"), &vmc::kind_filter(&i.dataset_kind)));
    col.append(&c);

    let (c, b) = widgets::card(tr("An honest limit"), 6);
    b.append(&wrapping(
        tr("The cleaning finds what has a pattern. Names and loose facts only your reading catches: check the text on the right before you approve."),
        &["text2", "t12"],
    ));
    col.append(&c);
    body.append(&scrolled(&col));
    p
}
