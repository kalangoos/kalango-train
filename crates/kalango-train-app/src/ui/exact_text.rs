//! Text at its exact advances, as the design lays it out. GTK 4.14 rounds every glyph position to whole pixels, which
//! makes a 13 px label 2 to 3 px narrower than the design's, and turns the rounding on again each time a widget's font
//! is resolved from the style sheet. The content of every window, dialog and popover goes inside this container, which
//! turns it off at the one moment that is always right: when it is measured, after the styles are resolved and before
//! any text is laid out.

use gtk::glib;
use gtk::prelude::*;
use gtk::subclass::prelude::*;

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct ExactText;

    #[glib::object_subclass]
    impl ObjectSubclass for ExactText {
        const NAME: &'static str = "KalangoExactText";
        type Type = super::ExactText;
        type ParentType = gtk::Widget;
    }

    impl ObjectImpl for ExactText {
        fn dispose(&self) {
            while let Some(c) = self.obj().first_child() {
                c.unparent();
            }
        }
    }

    impl WidgetImpl for ExactText {
        fn request_mode(&self) -> gtk::SizeRequestMode {
            let child = self.obj().first_child();
            child.map_or(gtk::SizeRequestMode::ConstantSize, |c| c.request_mode())
        }

        fn measure(&self, orientation: gtk::Orientation, for_size: i32) -> (i32, i32, i32, i32) {
            super::unround(self.obj().upcast_ref());
            let child = self.obj().first_child();
            child.map_or((0, 0, -1, -1), |c| c.measure(orientation, for_size))
        }

        fn size_allocate(&self, width: i32, height: i32, baseline: i32) {
            if let Some(c) = self.obj().first_child() {
                c.allocate(width, height, baseline, None);
            }
        }
    }
}

glib::wrapper! {
    pub struct ExactText(ObjectSubclass<imp::ExactText>)
        @extends gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl ExactText {
    pub fn new(child: &impl IsA<gtk::Widget>) -> Self {
        let me: Self = glib::Object::new();
        child.set_parent(&me);
        me
    }
}

/// The list a drop-down opens is a popover of its own, measured apart from the window: its content goes inside the same
/// container. A GTK whose drop-down is built differently keeps its list as it is.
pub fn exact_popup(d: &gtk::DropDown) {
    let mut c = d.first_child();
    while let Some(w) = c {
        c = w.next_sibling();
        let Ok(pop) = w.downcast::<gtk::Popover>() else { continue };
        if let Some(content) = pop.child() {
            pop.set_child(None::<&gtk::Widget>);
            pop.set_child(Some(&ExactText::new(&content)));
        }
    }
}

/// Each widget has its own Pango context, so the whole of `w` is walked.
fn unround(w: &gtk::Widget) {
    let pango = w.pango_context();
    if pango.is_round_glyph_positions() {
        pango.set_round_glyph_positions(false);
    }
    let mut c = w.first_child();
    while let Some(ch) = c {
        unround(&ch);
        c = ch.next_sibling();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(w: &gtk::Widget, out: &mut Vec<(String, bool)>) {
        if let Some(l) = w.downcast_ref::<gtk::Label>() {
            out.push((l.text().to_string(), l.pango_context().is_round_glyph_positions()));
        }
        let mut c = w.first_child();
        while let Some(ch) = c {
            labels(&ch, out);
            c = ch.next_sibling();
        }
    }

    fn all(w: &gtk::Widget) -> Vec<(String, bool)> {
        let mut v = Vec::new();
        labels(w, &mut v);
        v
    }

    fn spin() {
        let until = std::time::Instant::now() + std::time::Duration::from_millis(700);
        while std::time::Instant::now() < until {
            glib::MainContext::default().iteration(false);
        }
    }

    /// Dialogs, popovers and the list of a drop-down lay their text out at its exact advances too, each of them
    /// after it opens (needs a display): `KALANGO_TRAIN_GTK=1 cargo test -p kalango-train-app exact_everywhere -- --ignored`
    #[test]
    #[ignore]
    fn exact_everywhere() {
        if std::env::var("KALANGO_TRAIN_GTK").as_deref() != Ok("1") {
            eprintln!("defina KALANGO_TRAIN_GTK=1 (e um display) para rodar");
            return;
        }
        gtk::init().expect("GTK precisa de um display");
        let col = gtk::Box::new(gtk::Orientation::Vertical, 0);
        col.append(&gtk::Label::new(Some("diálogo")));
        let menu = gtk::MenuButton::new();
        let pop = gtk::Popover::new();
        pop.set_child(Some(&ExactText::new(&gtk::Label::new(Some("menu")))));
        menu.set_popover(Some(&pop));
        let dd = gtk::DropDown::from_strings(&["um", "dois"]);
        exact_popup(&dd);
        col.append(&menu);
        col.append(&dd);
        let d = gtk::Window::builder().default_width(300).default_height(200).build();
        d.set_child(Some(&ExactText::new(&col)));
        d.present();
        spin();
        assert!(all(d.upcast_ref()).contains(&("diálogo".into(), false)));
        menu.popup();
        spin();
        assert!(all(pop.upcast_ref()).contains(&("menu".into(), false)));
        menu.popdown();
        spin();
        dd.emit_by_name::<()>("activate", &[]);
        spin();
        let list = dd.last_child().and_downcast::<gtk::Popover>().expect("the drop-down's list is a popover");
        assert!(list.is_visible() && list.child().is_some_and(|c| c.is::<ExactText>()));
        let seen = all(list.upcast_ref());
        assert!(seen.contains(&("dois".into(), false)), "{seen:?}");
        dd.set_selected(1);
        spin();
        assert_eq!(dd.selected(), 1);
        d.close();
    }
}
