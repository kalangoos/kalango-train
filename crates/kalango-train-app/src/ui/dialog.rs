//! The Design System's dialog, drawn inside the window: a veil over the whole page and a card 560 px wide (440 in a
//! narrow window) with a title and its close button, the content, and a footer with Cancel and the action. While it is
//! open nothing under it takes a click or the keyboard; Escape closes it.

use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

use gtk::glib;
use gtk::prelude::*;

use super::widgets::{self, button, hbox, label, vbox, wrapping, Kind};
use super::{Ctx, Layout};
use crate::i18n::tr;

/// The card's width and its distance from the top of the window's content (1 px under its border), in a wide (or medium) and in a narrow window.
const WIDE: (i32, i32) = (560, 119);
const NARROW: (i32, i32) = (440, 89);
/// The least the card keeps from the window's edges.
const EDGE: i32 = 20;

pub struct Dialog {
    pub content: gtk::Box,
    pub error: gtk::Label,
    pub yes: gtk::Button,
    pub cancel: gtk::Button,
    over: gtk::Overlay,
    layer: gtk::Overlay,
    /// What the dialog took the keyboard from, and the widget that had it.
    below: Vec<gtk::Widget>,
    focus: Option<gtk::Widget>,
    closed: RefCell<Vec<Box<dyn FnOnce()>>>,
    ctx: Weak<Ctx>,
}

/// Where the card goes in a window of `width` × `height`: centred, at the design's height while it fits (`needs` gives
/// the card's height at a width), higher in a short window.
fn place(narrow: bool, width: i32, height: i32, needs: impl Fn(i32) -> i32) -> (i32, i32, i32, i32) {
    let (w, y) = if narrow { NARROW } else { WIDE };
    let w = w.min(width - 2 * EDGE).max(1);
    let h = needs(w).min(height).max(1);
    (((width - w) / 2).max(0), y.min((height - h) / 2).max(0), w, h)
}

impl Dialog {
    /// Opens a dialog with `text` as the first line of its content. It stays open until [`Dialog::close`].
    pub fn open(ctx: &Rc<Ctx>, title: &str, text: &str, action: &str, kind: Kind) -> Rc<Dialog> {
        let over = ctx.over.clone();
        let layer = gtk::Overlay::new();
        // the window can still be moved by the veil, as by its title bar
        let veil = gtk::WindowHandle::new();
        let shade = hbox(0);
        shade.add_css_class("dialog-veil");
        shade.set_hexpand(true);
        shade.set_vexpand(true);
        veil.set_child(Some(&shade));
        layer.set_child(Some(&veil));

        let card = gtk::Box::builder()
            .orientation(gtk::Orientation::Vertical)
            .accessible_role(gtk::AccessibleRole::Dialog)
            .overflow(gtk::Overflow::Hidden)
            .build();
        card.add_css_class("dialog");
        card.update_property(&[gtk::accessible::Property::Label(title), gtk::accessible::Property::Modal(true)]);
        let head = hbox(8);
        head.add_css_class("dialog-title");
        let t = widgets::ellipsized(title, &["semibold", "t15"]);
        head.append(&t);
        let x = gtk::Button::new();
        x.add_css_class("dialog-close");
        x.set_child(Some(&widgets::icon_tight("x", 7, widgets::BANNER_ICON, &[])));
        x.set_valign(gtk::Align::Center);
        x.set_tooltip_text(Some(tr("Close")));
        head.append(&x);
        card.append(&head);
        let content = vbox(12);
        content.add_css_class("dialog-body");
        if !text.is_empty() {
            content.append(&wrapping(text, &["text2", "t12"]));
        }
        card.append(&content);
        let error = wrapping("", &["error-fg", "t11"]);
        error.set_visible(false);
        let foot = hbox(8);
        foot.add_css_class("dialog-actions");
        foot.append(&widgets::spacer());
        let cancel = button(tr("Cancel"), Kind::Flat);
        let yes = button(action, kind);
        foot.append(&cancel);
        foot.append(&yes);
        card.append(&foot);
        layer.add_overlay(&card);
        let c = Rc::downgrade(ctx);
        layer.connect_get_child_position(move |o, w| {
            let narrow = c.upgrade().is_some_and(|c| c.layout.get() == Layout::Narrow);
            let (x, y, w, h) = place(narrow, o.width(), o.height(), |at| w.measure(gtk::Orientation::Vertical, at).1);
            Some(gtk::gdk::Rectangle::new(x, y, w, h))
        });

        // the page under it, and a dialog under this one, keep what they show and lose the keyboard
        let mut below = Vec::new();
        let mut w = over.first_child();
        while let Some(ch) = w {
            if ch.can_focus() {
                ch.set_can_focus(false);
                below.push(ch.clone());
            }
            w = ch.next_sibling();
        }
        let focus = gtk::prelude::GtkWindowExt::focus(&ctx.window);
        over.add_overlay(&layer);
        over.set_measure_overlay(&layer, false);

        let d = Rc::new(Dialog {
            content,
            error,
            yes,
            cancel,
            over,
            layer,
            below,
            focus,
            closed: RefCell::new(Vec::new()),
            ctx: Rc::downgrade(ctx),
        });
        for b in [&x, &d.cancel] {
            let me = Rc::downgrade(&d);
            b.connect_clicked(move |_| {
                if let Some(d) = me.upgrade() {
                    d.close();
                }
            });
        }
        let keys = gtk::EventControllerKey::new();
        let me = Rc::downgrade(&d);
        keys.connect_key_pressed(move |_, key, _, _| match me.upgrade() {
            Some(d) if key == gtk::gdk::Key::Escape => {
                d.close();
                glib::Propagation::Stop
            }
            _ => glib::Propagation::Proceed,
        });
        d.layer.add_controller(keys);
        // the buttons' closures hold it weakly: the window's list keeps it while it is open
        ctx.dialogs.borrow_mut().push(d.clone());
        d
    }

    /// Puts `w` in the content and the place for what went wrong under everything added so far.
    pub fn append(&self, w: &impl IsA<gtk::Widget>) {
        if self.error.parent().is_some() {
            self.content.remove(&self.error);
        }
        self.content.append(w);
        self.content.append(&self.error);
    }

    /// `f` runs when the action's button is pressed (the dialog stays open: `f` closes it).
    pub fn on_yes(self: &Rc<Self>, f: impl Fn(&Rc<Dialog>) + 'static) {
        let me = Rc::downgrade(self);
        self.yes.connect_clicked(move |_| {
            if let Some(d) = me.upgrade() {
                f(&d);
            }
        });
    }

    /// `f` runs once, when the dialog closes by any way.
    #[cfg_attr(feature = "test-person", allow(dead_code))] // only the password dialog asks, and that build has none
    pub fn on_close(&self, f: impl FnOnce() + 'static) {
        self.closed.borrow_mut().push(Box::new(f));
    }

    /// Says what went wrong, under the content.
    pub fn refuse(&self, why: &str) {
        self.error.set_text(why);
        self.error.set_visible(!why.is_empty());
        self.yes.set_sensitive(true);
    }

    pub fn close(self: &Rc<Self>) {
        if self.layer.parent().is_none() {
            return;
        }
        for w in &self.below {
            w.set_can_focus(true);
        }
        self.over.remove_overlay(&self.layer);
        if let Some(f) = self.focus.as_ref().filter(|f| f.is_mapped()) {
            f.grab_focus();
        }
        if let Some(ctx) = self.ctx.upgrade() {
            ctx.dialogs.borrow_mut().retain(|d| !Rc::ptr_eq(d, self));
        }
        for f in self.closed.take() {
            f();
        }
    }
}

/// A confirmation: title, text, the facts that help to decide (key, value), Cancel and the action.
pub fn confirm(
    ctx: &Rc<Ctx>,
    title: &str,
    text: &str,
    facts: &[(&str, String)],
    action: &str,
    kind: Kind,
    on_yes: impl Fn() + 'static,
) -> gtk::Box {
    let d = Dialog::open(ctx, title, text, action, kind);
    if !facts.is_empty() {
        d.content.set_spacing(10);
        let c = vbox(6);
        c.add_css_class("card");
        c.add_css_class("facts");
        for (k, v) in facts {
            c.append(&widgets::kv(k, v));
        }
        d.append(&c);
    }
    // a second click (or Enter twice) does not run it again
    let done = Cell::new(false);
    d.on_yes(move |d| {
        if !done.replace(true) {
            d.close();
            on_yes();
        }
    });
    d.cancel.grab_focus();
    d.content.clone()
}

/// A named field: its label (12 px, muted) 6 px over the control.
pub fn field(name: &str, w: &impl IsA<gtk::Widget>) -> gtk::Box {
    let f = vbox(6);
    f.append(&label(name, &["muted", "t12"]));
    f.append(w);
    f
}

/// The Design System's text field (40 px).
pub fn entry(text: &str) -> gtk::Entry {
    let e = gtk::Entry::new();
    e.add_css_class("input");
    e.set_text(text);
    e
}

#[cfg(test)]
mod tests {
    use super::place;

    #[test]
    fn the_card_sits_where_the_design_puts_it() {
        assert_eq!(place(false, 1640, 930, |_| 211), (540, 119, 560, 211));
        assert_eq!(place(true, 480, 860, |_| 226), (20, 89, 440, 226));
    }

    /// A short window raises the card, a small one narrows it: the buttons never leave the window.
    #[test]
    fn the_card_stays_inside_a_small_window() {
        assert_eq!(place(false, 760, 400, |_| 300), (100, 50, 560, 300));
        assert_eq!(place(true, 400, 300, |w| if w < 440 { 320 } else { 280 }), (20, 0, 360, 300));
    }
}
