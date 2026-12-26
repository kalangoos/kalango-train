//! Treino › Exportar: the size, the model and the folder of a GGUF made from a model trained here.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use gtk::glib;
use gtk::prelude::*;

use super::cycle::{card_title, empty_page, plain_card, CyclePage};
use super::settings::{background, dropdown};
use super::traces::scrolled;
use super::widgets::{self, button, ellipsized, hbox, label, spacer, vbox, wrapping, Kind};
use super::{dialog, Ctx, Layout, Nav, Section};
use crate::cycle::{gigabytes, Paths};
use crate::export::{self, Made, Order, View, What};
use crate::i18n::{tr, trf};
use crate::vm::Tone;

struct Page {
    ctx: Rc<Ctx>,
    root: gtk::Box,
    sub: String,
    view: RefCell<Option<View>>,
    order: RefCell<Option<Order>>,
    /// An export under way, or how the last one ended.
    state: RefCell<Option<State>>,
}

#[derive(Clone)]
enum State {
    Working,
    Done(Made),
    Failed(String),
}

pub(super) fn heading(title: &str, sub: &str) -> gtk::Box {
    let head = vbox(1);
    head.add_css_class("page-header");
    head.set_hexpand(true);
    head.append(&label(title, &["title22"]));
    head.append(&wrapping(sub, &["muted", "t12"]));
    head
}

/// A line with a switch at its end.
pub(super) fn switch_row(text: &str, on: bool, name: &str) -> (gtk::Box, gtk::Switch) {
    let r = hbox(8);
    let l = wrapping(text, &["t12"]);
    l.set_hexpand(true);
    l.set_valign(gtk::Align::Center);
    r.append(&l);
    let s = gtk::Switch::new();
    s.set_active(on);
    s.set_valign(gtk::Align::Center);
    s.set_widget_name(name);
    s.update_property(&[gtk::accessible::Property::Label(text)]);
    r.append(&s);
    (r, s)
}

/// Captures only: an export that ended well, with the size the script says.
fn pretended() -> Option<State> {
    let bytes = std::env::var("KALANGO_TRAIN_CAPTURA_EXPORTADO").ok().filter(|_| cfg!(feature = "test-geometry"))?.parse().ok()?;
    let path = PathBuf::from("/modelos/kalango-assist-v3-Q4_K_M.gguf");
    Some(State::Done(Made { source: String::new(), path, bytes, quant: Some("Q4_K_M".into()), sha256: String::new(), answered: Some((5, 5)) }))
}

pub fn export_page(ctx: &Rc<Ctx>, sub: &str) -> CyclePage {
    let root = vbox(0);
    root.set_vexpand(true);
    let me = Rc::new(Page {
        ctx: ctx.clone(),
        root: root.clone(),
        sub: sub.to_owned(),
        view: RefCell::default(),
        order: RefCell::default(),
        state: RefCell::new(pretended()),
    });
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
        let dir = self.ctx.data_dir.clone();
        let me = Rc::downgrade(self);
        background(
            move || export::view(&dir, &Paths::for_data(&dir)),
            move |v| {
                let Some(me) = me.upgrade() else { return };
                let asked = me.ctx.model.take();
                {
                    let mut o = me.order.borrow_mut();
                    let known = |id: &String| v.sources.iter().any(|s| s.id == *id);
                    let first = || v.sources.iter().find(|s| s.adapter.is_ok()).or(v.sources.first()).map(|s| s.id.clone());
                    match o.as_mut() {
                        Some(o) => {
                            if let Some(id) = asked.filter(known).or_else(|| (!known(&o.id)).then(first).flatten()) {
                                o.id = id;
                            }
                        }
                        None => {
                            *o = asked.filter(known).or_else(first).map(|id| Order {
                                id,
                                what: What::Gguf,
                                quant: if v.quantizer { "Q4_K_M" } else { "Q8_0" }.into(),
                                folder: v.folder.clone(),
                                test: true,
                            });
                        }
                    }
                }
                *me.view.borrow_mut() = Some(v);
                me.render();
            },
        );
    }

    /// Changes what is asked for and draws it again, after the click.
    fn change(self: &Rc<Self>, f: impl FnOnce(&mut Order)) {
        if let Some(o) = self.order.borrow_mut().as_mut() {
            f(o);
        }
        if !matches!(*self.state.borrow(), Some(State::Working)) {
            self.state.replace(None);
        }
        let me = self.clone();
        glib::idle_add_local_once(move || me.render());
    }

    fn render(self: &Rc<Self>) {
        empty_page(&self.ctx, &self.root);
        let Some(v) = self.view.borrow().clone() else { return };
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        let col = vbox(14);
        col.add_css_class("page");
        col.append(&heading(tr("Export"), &self.sub));
        let Some(o) = self.order.borrow().clone() else {
            let go = button(tr("Compose job"), Kind::Primary);
            let ctx = self.ctx.clone();
            go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Training, Some("compose"))));
            let e = widgets::empty_state("cpu", tr("No trained model yet"), tr("What is exported here is a model trained on this computer, in another size."), Some(&go));
            col.append(&e);
            self.root.append(&scrolled(&col));
            return;
        };
        let working = matches!(*self.state.borrow(), Some(State::Working));
        let why = export::refusal(&v, &o);
        if let Some(b) = self.banner(&v, &o, why.as_deref()) {
            b.set_narrow(narrow);
            col.append(&b.root);
        }
        col.append(&self.sizes(&v, &o, working));
        let two = if narrow { vbox(10) } else { hbox(10) };
        two.set_homogeneous(!narrow);
        two.append(&self.source(&v, &o, working));
        two.append(&self.destination(&o, why.is_none() && !working, working));
        col.append(&two);
        self.root.append(&scrolled(&col));
    }

    fn banner(self: &Rc<Self>, v: &View, o: &Order, why: Option<&str>) -> Option<widgets::Banner> {
        match &*self.state.borrow() {
            Some(State::Working) => {
                return Some(widgets::Banner::new(
                    Tone::Info,
                    "cpu",
                    tr("Exporting"),
                    tr("It merges the adapter and converts the model on the processor. It takes some minutes; you can use the other pages."),
                ));
            }
            Some(State::Done(m)) => {
                let file = m.path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                let b = match m.answered {
                    Some((n, of)) if n == of => widgets::Banner::new(
                        Tone::Ok,
                        "check",
                        tr("Exported and loaded"),
                        &trf(
                            "{file} ({size}) answered the {n} test cases right in llama.cpp. It can become a candidate in Models.",
                            &[("file", file), ("size", gigabytes(m.bytes)), ("n", n.to_string())],
                        ),
                    ),
                    Some((n, of)) => widgets::Banner::new(
                        Tone::Warn,
                        "alert",
                        tr("Exported, with failures in the test"),
                        &trf("{file} answered {n} of {total} test cases right in llama.cpp.", &[("file", file), ("n", n.to_string()), ("total", of.to_string())]),
                    ),
                    None => widgets::Banner::new(Tone::Ok, "check", tr("Exported"), &trf("{file} ({size}) was not loaded for a test.", &[("file", m.path.display().to_string()), ("size", gigabytes(m.bytes))])),
                };
                if m.quant.is_some() {
                    let go = button(tr("Take to Models"), Kind::Primary);
                    go.set_widget_name("exportar-modelos");
                    let (me, m) = (Rc::downgrade(self), m.clone());
                    go.connect_clicked(move |b| {
                        let Some(me) = me.upgrade() else { return };
                        b.set_sensitive(false);
                        let (dir, m) = (me.ctx.data_dir.clone(), m.clone());
                        crate::actions::spawn(
                            move || export::to_models(&Paths::for_data(&dir), &m),
                            move |r| match r {
                                Ok(name) => {
                                    me.state.replace(None);
                                    me.ctx.toast(&trf("{name} is a candidate in Models.", &[("name", name)]), Tone::Ok);
                                    me.ctx.go(Nav::Page(Section::Models, Some("models")));
                                }
                                Err(e) => {
                                    me.ctx.toast(&e, Tone::Error);
                                    me.render();
                                }
                            },
                        );
                    });
                    b.actions.append(&go);
                }
                return Some(b);
            }
            Some(State::Failed(e)) => return Some(widgets::Banner::new(Tone::Error, "alert", tr("The export failed"), e)),
            None => {}
        }
        if !v.quantizer && v.error.is_none() {
            let b = widgets::Banner::new(
                Tone::Error,
                "alert",
                tr("llama-quantize is missing"),
                tr("The K sizes, Q4_0 and Q5_0 need llama.cpp's build/bin/llama-quantize, which is not in the environment. F16, BF16, F32 and Q8_0 still work (direct conversion)."),
            );
            let go = button(tr("Open Environment"), Kind::Secondary);
            let ctx = self.ctx.clone();
            go.connect_clicked(move |_| ctx.go(Nav::Page(Section::Settings, Some(super::settings::ENVIRONMENT))));
            b.actions.append(&go);
            return Some(b);
        }
        if let Some(why) = why {
            return Some(widgets::Banner::new(Tone::Error, "alert", tr("It cannot be exported like this"), why));
        }
        let w = v.sources.iter().find(|s| s.id == o.id).and_then(|s| s.weights)?;
        let size = train_export::sizes::estimate(w, &o.quant);
        (o.what == What::Gguf && size > 3 * w / 4).then(|| {
            widgets::Banner::new(
                Tone::Warn,
                "alert",
                tr("Large file"),
                &trf(
                    "{quant} of this model makes ~{size}; the disk has {free}. For everyday use, prefer Q4_K_M or Q8_0.",
                    &[("quant", o.quant.clone()), ("size", gigabytes(size)), ("free", v.free.map_or("—".into(), gigabytes))],
                ),
            )
        })
    }

    fn sizes(self: &Rc<Self>, v: &View, o: &Order, working: bool) -> gtk::Box {
        let c = plain_card(8);
        c.append(&card_title(tr("Quantization")));
        let w = widgets::Wrap::new(6);
        let order = ["F16", "BF16", "F32", "Q8_0"];
        let direct = |q: &str| order.contains(&q);
        for q in order.into_iter().chain(train_export::gguf::QUANTS.iter().copied().filter(|q| !direct(q))) {
            let b = gtk::ToggleButton::with_label(q);
            b.add_css_class("size-pick");
            b.set_widget_name(&format!("exportar-{q}"));
            b.set_active(o.quant == q && o.what == What::Gguf);
            b.set_sensitive(!working && o.what == What::Gguf && (v.quantizer || direct(q)));
            let me = Rc::downgrade(self);
            b.connect_toggled(move |_| {
                if let Some(me) = me.upgrade() {
                    me.change(|o| o.quant = q.into());
                }
            });
            w.add(&b);
        }
        c.append(&w.root);
        c.append(&wrapping(tr("F16, BF16, F32 and Q8_0 come out directly; the others go through llama-quantize."), &["dim", "t11"]));
        c
    }

    fn source(self: &Rc<Self>, v: &View, o: &Order, working: bool) -> gtk::Box {
        let c = plain_card(10);
        c.set_valign(gtk::Align::Start);
        c.append(&card_title(tr("What to export")));
        let names: Vec<String> = v.sources.iter().map(|s| s.name.clone()).collect();
        let d = dropdown(&names);
        d.set_widget_name("exportar-origem");
        d.set_sensitive(!working);
        if let Some(i) = v.sources.iter().position(|s| s.id == o.id) {
            d.set_selected(i as u32);
        }
        let ids: Vec<String> = v.sources.iter().map(|s| s.id.clone()).collect();
        let me = Rc::downgrade(self);
        d.connect_selected_notify(move |d| {
            if let (Some(me), Some(id)) = (me.upgrade(), ids.get(d.selected() as usize).cloned()) {
                me.change(|o| o.id = id);
            }
        });
        c.append(&dialog::field(tr("Source"), &d));
        let whole = o.what == What::Gguf;
        let (r, s) = switch_row(tr("Merge the adapter first (a whole model always needs it)"), whole, "exportar-fundir");
        s.set_sensitive(false);
        c.append(&r);
        let (r, s) = switch_row(tr("Make the mmproj (vision models: none was trained here)"), false, "exportar-mmproj");
        s.set_sensitive(false);
        c.append(&r);
        let (r, s) = switch_row(tr("Export only the PEFT adapter"), !whole, "exportar-adaptador");
        s.set_sensitive(!working);
        let me = Rc::downgrade(self);
        s.connect_active_notify(move |s| {
            if let Some(me) = me.upgrade() {
                let only = s.is_active();
                me.change(|o| o.what = if only { What::Adapter } else { What::Gguf });
            }
        });
        c.append(&r);
        c
    }

    fn destination(self: &Rc<Self>, o: &Order, ready: bool, working: bool) -> gtk::Box {
        let c = plain_card(10);
        c.set_valign(gtk::Align::Start);
        c.append(&card_title(tr("Destination and test")));
        let home = std::env::var("HOME").unwrap_or_default();
        let shown = o.folder.display().to_string();
        let e = dialog::entry(&match shown.strip_prefix(&home) {
            Some(rest) if home.len() > 1 => format!("~{rest}"),
            _ => shown,
        });
        e.add_css_class("mono");
        e.set_widget_name("exportar-pasta");
        e.set_sensitive(!working);
        let go = button(if o.what == What::Gguf { tr("Export GGUF") } else { tr("Export adapter") }, Kind::Primary);
        let me = Rc::downgrade(self);
        let view = self.view.borrow().clone().unwrap_or_default();
        let g = go.clone();
        e.connect_changed(move |e| {
            let Some(me) = me.upgrade() else { return };
            let text = e.text().to_string();
            let path = match text.strip_prefix("~/") {
                Some(rest) => PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(rest),
                None => PathBuf::from(text),
            };
            let mut order = me.order.borrow_mut();
            if let Some(o) = order.as_mut() {
                o.folder = path;
                g.set_sensitive(export::refusal(&view, o).is_none());
            }
        });
        c.append(&dialog::field(tr("Folder"), &e));
        let whole = o.what == What::Gguf;
        let (r, s) = switch_row(tr("Load it in llama.cpp to test"), o.test && whole, "exportar-testar");
        s.set_sensitive(!working && whole);
        let me = Rc::downgrade(self);
        s.connect_active_notify(move |s| {
            if let Some(me) = me.upgrade() {
                let on = s.is_active();
                me.change(|o| o.test = on);
            }
        });
        c.append(&r);
        c.append(&wrapping(tr("The conversion runs on the processor, with nothing downloaded. The test uses the GPU for a moment."), &["dim", "t11"]));
        let r = hbox(8);
        r.append(&spacer());
        if working {
            let l = ellipsized(tr("Exporting…"), &["muted", "t12"]);
            l.set_valign(gtk::Align::Center);
            r.append(&l);
            let stop = button(tr("Cancel"), Kind::Secondary);
            stop.set_widget_name("exportar-cancelar");
            stop.connect_clicked(|b| {
                export::cancel();
                b.set_sensitive(false);
            });
            r.append(&stop);
        }
        go.set_visible(!working);
        go.set_widget_name("exportar-gguf");
        go.set_sensitive(ready);
        let me = Rc::downgrade(self);
        go.connect_clicked(move |_| {
            if let Some(me) = me.upgrade() {
                me.start();
            }
        });
        r.append(&go);
        c.append(&r);
        c
    }

    fn start(self: &Rc<Self>) {
        let Some(o) = self.order.borrow().clone() else { return };
        self.state.replace(Some(State::Working));
        let dir = self.ctx.data_dir.clone();
        let me = self.clone();
        background(
            move || export::run(&dir, &Paths::for_data(&dir), &o),
            move |r| {
                let (text, tone) = match &r {
                    Ok(m) => (trf("Exported: {file}", &[("file", m.path.display().to_string())]), Tone::Ok),
                    Err(e) => (e.clone(), Tone::Error),
                };
                // told wherever the person is in the window; the page keeps it
                if !me.root.is_mapped() {
                    me.ctx.toast(&text, tone);
                }
                me.state.replace(Some(match r {
                    Ok(m) => State::Done(m),
                    Err(e) => State::Failed(e),
                }));
                me.render();
            },
        );
        let me = self.clone();
        glib::idle_add_local_once(move || me.render());
    }
}
