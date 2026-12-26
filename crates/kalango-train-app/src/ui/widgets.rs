//! The Design System's components ("38 · Kalango Train · componentes") as GTK builders: labels, icons, chips,
//! buttons, the segmented control, metric cards, cards, banners (avisos), the empty state, the skeleton, key/value
//! rows and the small charts. Sizes and paddings come from the FigCraft frames; colours only from the tokens.

use std::cell::RefCell;
use std::rc::Rc;

use gtk::prelude::*;

use crate::icon_data::{IconData, ICONS};
use crate::vm::{Chip, Tone};

pub fn label(text: &str, classes: &[&str]) -> gtk::Label {
    let l = gtk::Label::new(Some(text));
    l.set_xalign(0.0);
    for c in classes {
        l.add_css_class(c);
    }
    l
}

/// A label that wraps at its box's width (never widening it).
pub fn wrapping(text: &str, classes: &[&str]) -> gtk::Label {
    let l = label(text, classes);
    l.set_wrap(true);
    l.add_css_class("wrap");
    l.set_wrap_mode(gtk::pango::WrapMode::WordChar);
    l.set_max_width_chars(24);
    l.set_hexpand(true);
    l
}

/// A label that ellipsizes at the end and never asks for more than it gets.
pub fn ellipsized(text: &str, classes: &[&str]) -> gtk::Label {
    let l = label(text, classes);
    l.set_ellipsize(gtk::pango::EllipsizeMode::End);
    l.set_max_width_chars(1);
    l.set_hexpand(true);
    l
}

pub fn hbox(spacing: i32) -> gtk::Box {
    gtk::Box::new(gtk::Orientation::Horizontal, spacing)
}

pub fn vbox(spacing: i32) -> gtk::Box {
    gtk::Box::new(gtk::Orientation::Vertical, spacing)
}

pub fn spacer() -> gtk::Box {
    let b = hbox(0);
    b.set_hexpand(true);
    b
}

fn icon_data(name: &str) -> Option<&'static IconData> {
    ICONS.iter().find(|i| i.name == name)
}

/// Draws an icon of the Design System at its drawn size, centred in `px`, in the widget's CSS colour.
pub fn icon(name: &'static str, px: i32, classes: &[&str]) -> gtk::DrawingArea {
    icon_scaled(name, px, px, 1.0, classes)
}

/// An icon drawn `scale` times its vector size in a box exactly as wide (`h` tall): what follows it starts where the
/// design puts it, whatever the icon's width (a 12 px box centred the first-use cross 2 px right of the design).
pub fn icon_tight(name: &'static str, h: i32, scale: f64, classes: &[&str]) -> gtk::DrawingArea {
    let w = icon_data(name).map_or(h, |i| (i.width * scale).round() as i32);
    icon_scaled(name, w, h, scale, classes)
}

/// An icon of the design drawn `scale` times its vector size (the stroke stays 1.5 px, as the design scales its
/// empty-state icons), centred in a `w` × `h` box.
pub fn icon_scaled(name: &'static str, w: i32, h: i32, scale: f64, classes: &[&str]) -> gtk::DrawingArea {
    let d = gtk::DrawingArea::new();
    // a pixel more on each side, taken back by the class's margin: the stroke runs outside the vector's box and the
    // drawing area would cut it
    d.set_content_width(w + 2);
    d.set_content_height(h + 2);
    d.add_css_class("icon-bleed");
    d.set_valign(gtk::Align::Center);
    d.set_halign(gtk::Align::Center);
    d.set_can_target(false);
    for c in classes {
        d.add_css_class(c);
    }
    d.set_draw_func(move |w, cr, width, height| {
        let Some(ic) = icon_data(name) else { return };
        let c = w.color();
        cr.set_source_rgba(
            f64::from(c.red()),
            f64::from(c.green()),
            f64::from(c.blue()),
            f64::from(c.alpha()),
        );
        // (not rounded: the design keeps the half pixel of an icon centred in its box)
        let ox = (f64::from(width) - ic.width * scale) / 2.0;
        let oy = (f64::from(height) - ic.height * scale) / 2.0;
        cr.translate(ox, oy);
        let mut last: Option<(f64, f64)> = None;
        for s in ic.segments {
            let p = |i: usize| s[i] * scale;
            if last != Some((p(0), p(1))) {
                cr.move_to(p(0), p(1));
            }
            cr.curve_to(p(2), p(3), p(4), p(5), p(6), p(7));
            last = Some((p(6), p(7)));
        }
        if ic.fill {
            let _ = cr.fill_preserve();
        }
        if ic.stroke > 0.0 {
            cr.set_line_width(ic.stroke);
            cr.set_line_cap(gtk::cairo::LineCap::Round);
            cr.set_line_join(gtk::cairo::LineJoin::Round);
            let _ = cr.stroke();
        } else {
            cr.new_path();
        }
    });
    d
}

/// A chip (19 px, radius 4, Medium 11) with its optional icon and tooltip.
pub fn chip(c: &Chip) -> gtk::Box {
    let b = hbox(4);
    b.add_css_class("chip");
    b.add_css_class(c.tone.class());
    b.set_valign(gtk::Align::Center);
    b.set_halign(gtk::Align::Start);
    if let Some(i) = c.icon {
        // (the design draws the lock of "selado" smaller than its vector)
        b.append(&icon_tight(i, 8, if i == "lock" { 0.8 } else { 1.0 }, &[]));
        if matches!(i, "check" | "alert" | "edit") {
            // the icon's width ends in a third of a pixel, which the box rounds away: the text gives it back
            b.add_css_class("iconed");
        }
    }
    let l = gtk::Label::new(Some(&c.text));
    b.append(&l);
    if let Some(t) = &c.tooltip {
        b.set_tooltip_text(Some(t));
    }
    b
}

/// The layout `Texture::download` writes: GDK's default, premultiplied BGRA in memory order on little-endian
/// machines and ARGB on big-endian ones.
const DOWNLOAD_FORMAT: gtk::gdk::MemoryFormat = if cfg!(target_endian = "little") {
    gtk::gdk::MemoryFormat::B8g8r8a8Premultiplied
} else {
    gtk::gdk::MemoryFormat::A8r8g8b8Premultiplied
};

/// Averages each 2 × 2 block of a premultiplied four-channel image into one pixel.
fn halved(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (nw, nh) = (w / 2, h / 2);
    let mut out = Vec::with_capacity(nw * nh * 4);
    for y in 0..nh {
        for x in 0..nw {
            for c in 0..4 {
                let at = |dx: usize, dy: usize| src[((2 * y + dy) * w + 2 * x + dx) * 4 + c];
                out.push((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.0);
            }
        }
    }
    (out, nw, nh)
}

/// For each of `n` pixels, the source pixels (of `len`) it reads and their weights: two interpolated samples either
/// side of its centre, as far apart as makes them cover what the pixel covers (a box of width `step` has the variance
/// `step² / 12`, a source pixel already has `1 / 12`). `half` draws the same picture half a pixel further on, over one
/// pixel more.
fn taps(len: usize, n: usize, half: bool) -> Vec<[(usize, f32); 4]> {
    let step = len as f32 / n as f32;
    let apart = ((step * step - 1.0).max(0.0) / 12.0).sqrt();
    let last = len - 1;
    let (count, start) = if half { (n + 1, 0.0) } else { (n, 0.5) };
    (0..count)
        .map(|i| {
            let centre = (i as f32 + start) * step - 0.5;
            let sample = |at: f32| {
                let at = at.clamp(0.0, last as f32);
                let first = at.floor() as usize;
                let second = at - first as f32;
                [(first, (1.0 - second) / 2.0), ((first + 1).min(last), second / 2.0)]
            };
            let (l, r) = (sample(centre - apart), sample(centre + apart));
            [l[0], l[1], r[0], r[1]]
        })
        .collect()
}

/// A premultiplied four-channel image scaled down to `n` × `n` the way the design file scales its images: halved
/// while it is at least twice as large, then sampled (see [`taps`]). No outline loses pixels on the way.
fn smooth_downscale(src: &[u8], w: usize, h: usize, n: usize, half: bool) -> Vec<u8> {
    if w == 0 || h == 0 || n == 0 {
        return Vec::new();
    }
    let (mut px, mut w, mut h) = (src.iter().map(|v| f32::from(*v)).collect::<Vec<f32>>(), w, h);
    while w >= 2 * n && h >= 2 * n {
        (px, w, h) = halved(&px, w, h);
    }
    let (tx, ty) = (taps(w, n, half), taps(h, n, false));
    let mut out = Vec::with_capacity(tx.len() * n * 4);
    for row in &ty {
        for col in &tx {
            for c in 0..4 {
                let mut v = 0.0;
                for (y, wy) in row {
                    for (x, wx) in col {
                        v += px[(y * w + x) * 4 + c] * wy * wx;
                    }
                }
                out.push(v.round() as u8);
            }
        }
    }
    if half {
        // an empty last row: the place the texture goes in is square
        out.resize(out.len() + tx.len() * 4, 0);
    }
    out
}

/// A large drawing (the logo, the app's icon) scaled down to `px`. With `half` the texture is one pixel larger and the
/// drawing sits half a pixel to the right in it: for a place centred on half a pixel, where moving the finished
/// texture would blur it a second time.
pub fn scaled_texture(png: &'static [u8], px: i32, half: bool) -> Option<gtk::gdk::MemoryTexture> {
    let bytes = gtk::glib::Bytes::from_static(png);
    let tex = gtk::gdk::Texture::from_bytes(&bytes).ok()?;
    let w = usize::try_from(tex.width()).ok().filter(|w| *w > 0)?;
    let h = usize::try_from(tex.height()).ok().filter(|h| *h > 0)?;
    let n = usize::try_from(px).ok().filter(|n| *n > 0)?;
    let mut src = vec![0u8; w * h * 4];
    tex.download(&mut src, w * 4);
    let wide = n + usize::from(half);
    Some(gtk::gdk::MemoryTexture::new(
        px + i32::from(half),
        px + i32::from(half),
        DOWNLOAD_FORMAT,
        &gtk::glib::Bytes::from_owned(smooth_downscale(&src, w, h, n, half)),
        wide * 4,
    ))
}

/// Kinds of button of the Design System.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Primary,
    Secondary,
    Flat,
    Danger,
}

pub fn button(text: &str, kind: Kind) -> gtk::Button {
    let b = gtk::Button::with_label(text);
    b.add_css_class("btn");
    b.add_css_class(match kind {
        Kind::Primary => "primary",
        Kind::Secondary => "secondary",
        Kind::Flat => "flat",
        Kind::Danger => "danger",
    });
    b.set_valign(gtk::Align::Center);
    b
}

/// A segmented control; the first item starts on. `on_pick(index)` runs when the person picks another one.
pub fn segmented(
    items: &[&str],
    on_pick: impl Fn(usize) + 'static,
) -> (gtk::Box, Vec<gtk::ToggleButton>) {
    let b = hbox(2);
    b.add_css_class("segmented");
    b.set_valign(gtk::Align::Center);
    // the buttons share the control's width; the control itself never grows with its row
    b.set_hexpand(false);
    let on_pick = Rc::new(on_pick);
    let mut buttons: Vec<gtk::ToggleButton> = Vec::new();
    for (i, t) in items.iter().enumerate() {
        let tb = gtk::ToggleButton::with_label(t);
        tb.set_hexpand(true);
        if let Some(first) = buttons.first() {
            tb.set_group(Some(first));
        }
        if i == 0 {
            tb.set_active(true);
        }
        let f = on_pick.clone();
        tb.connect_toggled(move |tb| {
            if tb.is_active() {
                f(i);
            }
        });
        b.append(&tb);
        buttons.push(tb);
    }
    (b, buttons)
}

/// A metric card (262 px wide in the design; here at least that, as many per line as fit).
pub struct Metric {
    pub root: gtk::Box,
    pub value: gtk::Label,
    pub note: gtk::Label,
}

pub fn metric(title: &str) -> Metric {
    let root = vbox(3);
    root.add_css_class("card");
    root.add_css_class("metric");
    let title = label(title, &["metric-label"]);
    let value = label_value();
    let note = ellipsized("", &["metric-note"]);
    root.append(&title);
    root.append(&value);
    root.append(&note);
    Metric { root, value, note }
}

fn label_value() -> gtk::Label {
    let v = label("—", &["metric-value"]);
    v.set_ellipsize(gtk::pango::EllipsizeMode::End);
    v
}

/// Sets the colour of a metric's value (`warn`, `ok`, `error`, `accent`, or plain).
pub fn tone_value(l: &gtk::Label, tone: Option<Tone>) {
    for c in ["warn", "ok", "error", "accent"] {
        l.remove_css_class(c);
    }
    if let Some(t) = tone {
        l.add_css_class(t.class());
    }
}

/// A card with a title (SemiBold 12) and a body box.
pub fn card(title: &str, spacing: i32) -> (gtk::Box, gtk::Box) {
    let c = vbox(spacing);
    c.add_css_class("card");
    if !title.is_empty() {
        c.append(&label(title, &["card-title"]));
    }
    let body = vbox(spacing);
    c.append(&body);
    (c, body)
}

/// The design's banner icons are 14/11 of their drawn size (an alert of 10,5 px, a check of 9,3 px).
pub const BANNER_ICON: f64 = 14.0 / 11.0;

/// A banner (aviso): icon box, title, text and actions; the border takes the tone's colour.
pub struct Banner {
    pub root: gtk::Box,
    pub title: gtk::Label,
    pub text: gtk::Label,
    pub actions: gtk::Box,
    icon_box: gtk::Box,
    tone: RefCell<Tone>,
    /// The children of `actions`, watched to hide it while it is empty.
    _action_list: gtk::gio::ListModel,
}

/// The design draws the lock and the info sign of a banner at their own size, the others at [`BANNER_ICON`].
fn banner_icon_scale(name: &str) -> f64 {
    if matches!(name, "lock" | "info") {
        1.0
    } else {
        BANNER_ICON
    }
}

impl Banner {
    pub fn new(tone: Tone, icon_name: &'static str, title: &str, text: &str) -> Self {
        let root = hbox(12);
        root.add_css_class("banner");
        root.add_css_class(tone.class());
        // the icon and the text stay side by side; the actions go to their right, or under them when narrow
        let top = hbox(12);
        top.set_hexpand(true);
        let icon_box = hbox(0);
        icon_box.add_css_class("banner-icon");
        icon_box.set_valign(gtk::Align::Center);
        icon_box.append(&icon_scaled(icon_name, 32, 32, banner_icon_scale(icon_name), &[&format!("{}-fg", tone.class())]));
        top.append(&icon_box);
        let col = vbox(2);
        col.set_hexpand(true);
        col.set_valign(gtk::Align::Center);
        let title = label(title, &["banner-title"]);
        // a long title beside an action takes a second line, not a wider window
        title.set_wrap(true);
        let text = wrapping(text, &["banner-text"]);
        col.append(&title);
        col.append(&text);
        top.append(&col);
        root.append(&top);
        let actions = hbox(8);
        actions.set_valign(gtk::Align::Center);
        root.append(&actions);
        // without an action the text has the whole width: an empty box would still take its 12 px of spacing
        let action_list = actions.observe_children();
        actions.set_visible(false);
        let a = actions.downgrade();
        action_list.connect_items_changed(move |list, _, _, _| {
            if let Some(a) = a.upgrade() {
                a.set_visible(list.n_items() > 0);
            }
        });
        Banner {
            root,
            title,
            text,
            actions,
            icon_box,
            tone: RefCell::new(tone),
            _action_list: action_list,
        }
    }

    pub fn set(&self, tone: Tone, icon_name: &'static str, title: &str, text: &str) {
        let old = self.tone.replace(tone);
        self.root.remove_css_class(old.class());
        self.root.add_css_class(tone.class());
        while let Some(c) = self.icon_box.first_child() {
            self.icon_box.remove(&c);
        }
        self.icon_box
            .append(&icon_scaled(icon_name, 32, 32, banner_icon_scale(icon_name), &[&format!("{}-fg", tone.class())]));
        self.title.set_text(title);
        self.text.set_text(text);
    }

    /// Narrow windows: the actions go under the icon and the text (10 px below, as the design), so the banner never
    /// asks for more width than the window has.
    pub fn set_narrow(&self, narrow: bool) {
        self.root.set_orientation(if narrow {
            gtk::Orientation::Vertical
        } else {
            gtk::Orientation::Horizontal
        });
        self.root.set_spacing(if narrow { 10 } else { 12 });
        if narrow {
            self.root.add_css_class("narrow");
        } else {
            self.root.remove_css_class("narrow");
        }
        self.actions.set_halign(if narrow {
            gtk::Align::Start
        } else {
            gtk::Align::Fill
        });
    }

    pub fn clear_actions(&self) {
        while let Some(c) = self.actions.first_child() {
            self.actions.remove(&c);
        }
    }
}

/// The design's empty state: an icon (its vector scaled up, the stroke kept), a 14 px title, a 12 px muted text that
/// wraps 28 px inside the box and the action that fills the page; 9 px between each, 10 px above the action.
pub fn empty_state(
    icon_name: &'static str,
    title: &str,
    text: &str,
    action: Option<&gtk::Button>,
) -> gtk::Box {
    let b = vbox(0);
    b.set_valign(gtk::Align::Center);
    b.set_halign(gtk::Align::Fill);
    b.set_vexpand(true);
    b.add_css_class("empty-state");
    b.add_css_class(&format!("of-{icon_name}"));
    // the design scales each empty-state icon to about 20 px and tints the reassuring ones
    let (scale, tint) = match icon_name {
        "check" => (2.5, "ok-fg"),
        "shield" => (2.0, "accent-fg"),
        "search" => (2.18, "muted-fg"),
        "doc" => (1.0, "muted-fg"),
        _ => (2.0, "muted-fg"),
    };
    let (w, h) = icon_data(icon_name).map_or((24.0, 24.0), |i| (i.width * scale + 1.5, i.height * scale + 1.5));
    let ic = icon_scaled(icon_name, w.ceil() as i32, h.ceil() as i32, scale, &[tint]);
    ic.set_halign(gtk::Align::Center);
    ic.add_css_class("empty-icon");
    ic.add_css_class(&format!("icon-{icon_name}"));
    if icon_name == "search" {
        ic.add_css_class("magnifier");
    }
    b.append(&ic);
    let t = label(title, &["empty-title"]);
    t.set_halign(gtk::Align::Center);
    t.set_margin_top(9);
    b.append(&t);
    // the text wraps 28 px inside the box, centred
    let x = label(text, &["muted", "t12", "empty-text"]);
    x.set_wrap(true);
    x.add_css_class("wrap");
    x.set_wrap_mode(gtk::pango::WrapMode::WordChar);
    x.set_max_width_chars(20);
    x.set_justify(gtk::Justification::Center);
    x.set_xalign(0.5);
    x.set_halign(gtk::Align::Fill);
    x.set_margin_top(9);
    x.set_margin_start(28);
    x.set_margin_end(28);
    b.append(&x);
    if let Some(a) = action {
        a.add_css_class("empty-action");
        a.set_halign(gtk::Align::Center);
        a.set_margin_top(11);
        b.append(a);
    }
    b
}

/// Skeleton rows (two bars each, the design's loading state) and the blocks to shimmer.
pub fn skeleton(rows: usize) -> (gtk::Box, Vec<gtk::Widget>) {
    let b = vbox(16);
    b.set_margin_top(12);
    b.set_margin_start(12);
    b.set_margin_end(12);
    let mut blocks = Vec::new();
    for _ in 0..rows {
        let r = vbox(6);
        let a = hbox(0);
        a.add_css_class("skeleton");
        a.set_size_request(-1, 12);
        a.set_hexpand(true);
        let c = hbox(0);
        c.add_css_class("skeleton");
        c.set_size_request(200, 8);
        c.set_halign(gtk::Align::Start);
        r.append(&a);
        r.append(&c);
        blocks.push(a.upcast());
        blocks.push(c.upcast());
        b.append(&r);
    }
    (b, blocks)
}

/// A key/value row of the inspector (key 110 px, value wraps).
pub fn kv(key: &str, value: &str) -> gtk::Box {
    kv_w(key, value, 110)
}

/// A key/value row with a key column of `width` px.
pub fn kv_w(key: &str, value: &str, width: i32) -> gtk::Box {
    let b = hbox(8);
    let k = label(key, &["kv-key"]);
    k.set_size_request(width, -1);
    k.set_valign(gtk::Align::Start);
    let v = wrapping(value, &["kv-value"]);
    v.set_selectable(true);
    b.append(&k);
    b.append(&v);
    b
}

/// A token colour from the stylesheet (for the charts drawn by hand).
#[allow(deprecated)]
pub fn token(w: &impl IsA<gtk::Widget>, name: &str) -> gtk::gdk::RGBA {
    w.style_context()
        .lookup_color(name)
        .unwrap_or_else(|| gtk::gdk::RGBA::new(0.5, 0.5, 0.5, 1.0))
}

pub fn set_rgba(cr: &gtk::cairo::Context, c: &gtk::gdk::RGBA, alpha: f64) {
    cr.set_source_rgba(
        f64::from(c.red()),
        f64::from(c.green()),
        f64::from(c.blue()),
        f64::from(c.alpha()) * alpha,
    );
}

pub fn rounded(cr: &gtk::cairo::Context, x: f64, y: f64, w: f64, h: f64, r: f64) {
    let r = r.min(w / 2.0).min(h / 2.0).max(0.0);
    cr.new_sub_path();
    cr.arc(x + w - r, y + r, r, -std::f64::consts::FRAC_PI_2, 0.0);
    cr.arc(x + w - r, y + h - r, r, 0.0, std::f64::consts::FRAC_PI_2);
    cr.arc(
        x + r,
        y + h - r,
        r,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::PI,
    );
    cr.arc(
        x + r,
        y + r,
        r,
        std::f64::consts::PI,
        1.5 * std::f64::consts::PI,
    );
    cr.close_path();
}

/// A horizontal slider from 0 to `max`, whose knob sits on the pixel nearest to its value. GTK cuts the place down to a
/// whole pixel, so the knob could be almost one pixel short; the class `round-up` gives it back (style.rs).
pub fn scale(max: f64, step: f64) -> gtk::Scale {
    let s = gtk::Scale::with_range(gtk::Orientation::Horizontal, 0.0, max, step);
    s.connect_value_changed(settle_knob);
    // the width decides too: looked at again whenever the window is laid out
    s.connect_map(|s| {
        settle_soon(s);
        let Some(surface) = s.native().and_then(|n| n.surface()) else { return };
        let w = s.downgrade();
        let laid = surface.connect_layout(move |_, _, _| {
            if let Some(s) = w.upgrade() {
                settle_soon(&s);
            }
        });
        let once = RefCell::new(Some((surface, laid)));
        let gone = Rc::new(RefCell::new(None));
        let g = gone.clone();
        *gone.borrow_mut() = Some(s.connect_unmap(move |s| {
            if let Some((surface, laid)) = once.take() {
                surface.disconnect(laid);
            }
            if let Some(h) = g.take() {
                s.disconnect(h);
            }
        }));
    });
    s
}

/// After the layout under way, which still has the old width.
fn settle_soon(s: &gtk::Scale) {
    let w = s.downgrade();
    gtk::glib::idle_add_local_once(move || {
        if let Some(s) = w.upgrade() {
            settle_knob(&s);
        }
    });
}

fn settle_knob(s: &gtk::Scale) {
    let Some(trough) = s.first_child() else { return };
    let (a, width) = (s.adjustment(), f64::from(trough.width()));
    if rounds_up((s.value() - a.lower()) / (a.upper() - a.lower()).max(f64::EPSILON), width) {
        s.add_css_class("round-up");
    } else {
        s.remove_css_class("round-up");
    }
}

/// Whether `part` (0 to 1) of `width` px is nearer to the pixel after the one GTK cuts it down to.
fn rounds_up(part: f64, width: f64) -> bool {
    (part * width).fract() >= 0.5
}

/// Bars side by side (gap 3, radius 2, the accent colour) over at most `max_width` px of the drawing: the design's
/// score cards draw their seven days in 200 px of a 260 px card and in 360 px of the narrow window's card.
pub fn bars(values: Rc<RefCell<Vec<f64>>>, max_width: Rc<std::cell::Cell<i32>>, height: i32) -> gtk::DrawingArea {
    let d = gtk::DrawingArea::new();
    d.set_content_height(height);
    d.set_hexpand(true);
    d.set_draw_func(move |w, cr, width, h| {
        let v = values.borrow();
        if v.is_empty() {
            return;
        }
        let n = v.len() as f64;
        let gap = 3.0;
        let fw = f64::from(width.min(max_width.get()).max(1));
        let bar = ((fw - gap * (n - 1.0)) / n).max(2.0);
        let max = v.iter().cloned().fold(0.0, f64::max);
        if max <= 0.0 {
            return;
        }
        let accent = token(w, "k_accent");
        set_rgba(cr, &accent, 1.0);
        for (i, x) in v.iter().enumerate() {
            let bh = (x / max * f64::from(h)).max(if *x > 0.0 { 2.0 } else { 0.0 });
            if bh <= 0.0 {
                continue;
            }
            rounded(cr, i as f64 * (bar + gap), f64::from(h) - bh, bar, bh, 2.0);
            let _ = cr.fill();
        }
    });
    d
}

/// A line chart in a sunken frame (radius 4, the border token), at most `max_width` px wide: the latency per hour,
/// 1.75 px in the blue token, from edge to edge of the frame. `None` points leave a gap.
pub fn line_chart(
    values: Rc<RefCell<Vec<Option<f64>>>>,
    height: i32,
    max_width: i32,
) -> gtk::DrawingArea {
    let d = gtk::DrawingArea::new();
    d.set_content_height(height);
    d.set_hexpand(true);
    d.set_draw_func(move |w, cr, width, h| {
        let fw = f64::from(width.min(max_width).max(2));
        let fh = f64::from(h.max(2));
        rounded(cr, 0.5, 0.5, fw - 1.0, fh - 1.0, 4.0);
        set_rgba(cr, &token(w, "k_sunken"), 1.0);
        let _ = cr.fill_preserve();
        set_rgba(cr, &token(w, "k_border"), 1.0);
        cr.set_line_width(1.0);
        let _ = cr.stroke();
        let v = values.borrow();
        let max = v.iter().flatten().cloned().fold(0.0, f64::max);
        if v.len() < 2 || max <= 0.0 {
            return;
        }
        let blue = token(w, "k_blue");
        set_rgba(cr, &blue, 1.0);
        cr.set_line_width(1.75);
        cr.set_line_join(gtk::cairo::LineJoin::Round);
        cr.set_line_cap(gtk::cairo::LineCap::Round);
        let step = (fw - 2.0) / (v.len() as f64 - 1.0);
        let mut pen = false;
        for (i, p) in v.iter().enumerate() {
            match p {
                Some(y) => {
                    let px = 1.0 + i as f64 * step;
                    let py = 4.0 + (1.0 - y / max) * (fh - 8.0);
                    if pen {
                        cr.line_to(px, py);
                    } else {
                        cr.move_to(px, py);
                        cr.line_to(px + 0.01, py);
                    }
                    pen = true;
                }
                None => pen = false,
            }
        }
        let _ = cr.stroke();
    });
    d
}

/// A progress bar: the track in the control colour, what is done (0 to 1) in `token`, as round as it is tall.
pub fn meter(at: Rc<std::cell::Cell<f64>>, height: i32, token_name: &'static str) -> gtk::DrawingArea {
    let d = gtk::DrawingArea::new();
    d.set_content_height(height);
    d.set_hexpand(true);
    d.set_draw_func(move |w, cr, width, h| {
        let (wf, hf) = (f64::from(width), f64::from(h));
        set_rgba(cr, &token(w, "k_control"), 1.0);
        rounded(cr, 0.0, 0.0, wf, hf, hf / 2.0);
        let _ = cr.fill();
        let done = (at.get().clamp(0.0, 1.0) * wf).round();
        if done >= 1.0 {
            set_rgba(cr, &token(w, token_name), 1.0);
            rounded(cr, 0.0, 0.0, done.max(hf), hf, hf / 2.0);
            let _ = cr.fill();
        }
    });
    d
}

/// A curve of a training run in a sunken frame, from its first value to its last, over the whole width: 1.5 px in
/// `token_name`. The scale goes from the lowest value to the highest one; where the value is not a finite number the
/// curve stops.
pub fn curve(values: Rc<RefCell<Vec<f64>>>, height: i32, token_name: &'static str) -> gtk::DrawingArea {
    let d = gtk::DrawingArea::new();
    d.set_content_height(height);
    d.set_hexpand(true);
    d.set_draw_func(move |w, cr, width, h| {
        let (fw, fh) = (f64::from(width), f64::from(h));
        rounded(cr, 0.5, 0.5, fw - 1.0, fh - 1.0, 4.0);
        set_rgba(cr, &token(w, "k_sunken"), 1.0);
        let _ = cr.fill_preserve();
        set_rgba(cr, &token(w, "k_border"), 1.0);
        cr.set_line_width(1.0);
        let _ = cr.stroke();
        let v = values.borrow();
        let finite = || v.iter().copied().filter(|x| x.is_finite());
        let lo = finite().fold(f64::MAX, f64::min);
        let hi = finite().fold(f64::MIN, f64::max);
        if finite().next().is_none() {
            return;
        }
        // a flat curve runs through the middle
        let y = |x: f64| if hi > lo { 3.0 + (hi - x) / (hi - lo) * (fh - 6.0) } else { fh / 2.0 };
        set_rgba(cr, &token(w, token_name), 1.0);
        if let [only] = v.as_slice() {
            // one value so far: a point, not a line
            cr.arc(fw / 2.0, y(*only), 2.0, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();
            return;
        }
        cr.set_line_width(1.5);
        cr.set_line_join(gtk::cairo::LineJoin::Round);
        cr.set_line_cap(gtk::cairo::LineCap::Round);
        let step = (fw - 2.0) / (v.len() as f64 - 1.0);
        for (i, x) in v.iter().enumerate() {
            let px = 1.0 + i as f64 * step;
            let after = i > 0 && v[i - 1].is_finite();
            if !x.is_finite() {
                continue;
            }
            if after {
                cr.line_to(px, y(*x));
            } else {
                // a value alone between two gaps is a point (round caps)
                cr.move_to(px, y(*x));
                cr.line_to(px, y(*x));
            }
        }
        let _ = cr.stroke();
    });
    d
}

/// The track and bar of one observation in the cascade (track 22 px, sunken, radius 3; bar 10 px, radius 2,
/// opacity 0.9, or 0.5 while it is `running`). `geom` is `(offset, width)` as fractions; `playhead` is the shared read head (fraction or < 0).
///
/// As the design draws them: the track sits half a pixel down in its row (a 22 px track centred in a 27 px column),
/// so the area is 23 px tall and the track drawn from 0,5; the bar starts and ends on whole pixels, its start and
/// width each rounded down.
pub fn cascade_bar(
    tone: Tone,
    running: bool,
    geom: Rc<std::cell::Cell<(f64, f64)>>,
    playhead: Rc<std::cell::Cell<f64>>,
) -> gtk::DrawingArea {
    let d = gtk::DrawingArea::new();
    d.set_content_height(CASCADE_AREA);
    d.set_hexpand(true);
    d.set_valign(gtk::Align::Center);
    d.add_css_class(&format!("{}-fg", tone.class()));
    d.set_draw_func(move |w, cr, width, h| {
        let wf = f64::from(width);
        let track = (f64::from(h) - 0.5).min(22.0);
        let top = f64::from(h) - track - 0.5;
        let sunken = token(w, "k_sunken");
        set_rgba(cr, &sunken, 1.0);
        rounded(cr, 0.0, top, wf, track, 3.0);
        let _ = cr.fill();
        let (off, frac) = geom.get();
        let c = w.color();
        set_rgba(cr, &c, if running { 0.5 } else { 0.9 });
        let (x, bw) = bar_span(off, frac, wf);
        rounded(cr, x, top + (track - 10.0) / 2.0, bw, 10.0, 2.0);
        let _ = cr.fill();
        let p = playhead.get();
        if p >= 0.0 {
            let accent = token(w, "k_accent");
            set_rgba(cr, &accent, 1.0);
            cr.rectangle((p * wf).round() - 0.5, top, 1.0, track);
            let _ = cr.fill();
        }
    });
    d
}

/// Height of a cascade bar's area: the 22 px track and the half pixel above it.
pub const CASCADE_AREA: i32 = 23;

/// A bar's start and width in a track `wf` px wide, both rounded down to whole pixels as the design draws them (the
/// width at least 3 px and never past the track's end).
pub fn bar_span(offset: f64, frac: f64, wf: f64) -> (f64, f64) {
    // a hair over, so 104,0 computed as 103,999… still lands on 104
    let x = (offset * wf + 1e-6).floor().clamp(0.0, (wf - 3.0).max(0.0));
    let bw = (frac * wf + 1e-6).floor().max(3.0).min(wf - x);
    (x, bw)
}

/// Removes every child of a box.
pub fn clear(b: &gtk::Box) {
    while let Some(c) = b.first_child() {
        b.remove(&c);
    }
}

/// A flow box whose children are at least `min` px wide, as many per line as fit (never a fixed column count).
pub fn flow(min: i32, spacing: u32) -> gtk::FlowBox {
    let f = gtk::FlowBox::new();
    f.set_selection_mode(gtk::SelectionMode::None);
    f.set_homogeneous(true);
    f.set_max_children_per_line(24);
    f.set_min_children_per_line(1);
    f.set_column_spacing(spacing);
    f.set_row_spacing(spacing);
    f.set_valign(gtk::Align::Start);
    f.set_widget_name(&format!("flow-{min}"));
    f
}

/// A holder whose minimum width does not depend on its child (the child is laid out again for the width it gets):
/// a wrapping layout must never stop the window from getting narrower.
fn unclamped(child: &impl IsA<gtk::Widget>) -> gtk::ScrolledWindow {
    let sw = gtk::ScrolledWindow::new();
    sw.set_policy(gtk::PolicyType::External, gtk::PolicyType::Never);
    sw.set_propagate_natural_width(true);
    sw.set_propagate_natural_height(true);
    sw.set_child(Some(child));
    sw
}

/// Cards packed to the start of their lines: fixed-width cards (the design's 262 px metric cards and 460 px
/// settings cards), as many per line as fit and the rest of the line left empty, or (narrow) cards that share each
/// line, at least `min` px wide. A `FlowBox` alone spreads the leftover space between the cards, so the number of
/// columns is set from the width the flow gets.
pub struct Packed {
    pub root: gtk::Overlay,
    pub flow: gtk::FlowBox,
    width: Rc<std::cell::Cell<Option<i32>>>,
    min: Rc<std::cell::Cell<i32>>,
    last: Rc<std::cell::Cell<i32>>,
    gap: i32,
}

impl Packed {
    pub fn new(width: i32, gap: i32) -> Self {
        let flow = flow(0, gap as u32);
        flow.set_homogeneous(false);
        flow.set_halign(gtk::Align::Start);
        let root = gtk::Overlay::new();
        root.set_child(Some(&unclamped(&flow)));
        root.set_hexpand(true);
        let watcher = gtk::DrawingArea::new();
        watcher.set_can_target(false);
        root.add_overlay(&watcher);
        root.set_measure_overlay(&watcher, false);
        let p = Packed {
            root,
            flow,
            width: Rc::new(std::cell::Cell::new(Some(width))),
            min: Rc::new(std::cell::Cell::new(width)),
            last: Rc::new(std::cell::Cell::new(0)),
            gap,
        };
        let (f, w, m, last, gap) = (
            p.flow.clone(),
            p.width.clone(),
            p.min.clone(),
            p.last.clone(),
            gap,
        );
        watcher.connect_resize(move |_, width, _| {
            if width != last.get() {
                last.set(width);
                let (f, w, m) = (f.clone(), w.clone(), m.clone());
                gtk::glib::idle_add_local_once(move || columns(&f, w.get(), m.get(), width, gap));
            }
        });
        p
    }

    /// Adds a card.
    pub fn add(&self, w: &impl IsA<gtk::Widget>) {
        let c = gtk::FlowBoxChild::new();
        c.set_child(Some(w));
        c.set_focusable(false);
        self.flow.append(&c);
        self.size_child(&c);
    }

    fn size_child(&self, ch: &gtk::FlowBoxChild) {
        let width = self.width.get();
        let line = self.last.get();
        if let Some(w) = ch.child() {
            // a fixed card never wider than the line it is on (see `columns`)
            let fixed = width.map(|x| if line > 0 { x.min(line) } else { x });
            w.set_size_request(fixed.unwrap_or(self.min.get()), -1);
            w.set_hexpand(width.is_none());
            w.set_halign(if width.is_some() {
                gtk::Align::Start
            } else {
                gtk::Align::Fill
            });
        }
    }

    /// `Some(width)`: fixed cards; `None`: cards share each line, at least `min` px.
    pub fn set_mode(&self, width: Option<i32>, min: i32) {
        self.width.set(width);
        self.min.set(min);
        self.flow.set_homogeneous(width.is_none());
        self.flow.set_halign(if width.is_some() {
            gtk::Align::Start
        } else {
            gtk::Align::Fill
        });
        let mut c = self.flow.first_child();
        while let Some(ch) = c {
            if let Ok(fc) = ch.clone().downcast::<gtk::FlowBoxChild>() {
                self.size_child(&fc);
            }
            c = ch.next_sibling();
        }
        if self.last.get() > 0 {
            columns(&self.flow, width, min, self.last.get(), self.gap);
        }
    }
}

fn columns(f: &gtk::FlowBox, width: Option<i32>, min: i32, avail: i32, gap: i32) {
    let card = width.unwrap_or(min).max(1);
    let n = ((avail + gap) / (card + gap)).max(1) as u32;
    if let Some(w) = width {
        f.set_min_children_per_line(n);
        // a window narrower than the design's card: the card takes the line instead of being cut
        let fit = w.min(avail.max(1));
        let mut c = f.first_child();
        while let Some(ch) = c {
            if let Some(card) = ch
                .downcast_ref::<gtk::FlowBoxChild>()
                .and_then(|x| x.child())
            {
                card.set_size_request(fit, -1);
            }
            c = ch.next_sibling();
        }
    } else {
        f.set_min_children_per_line(1);
        // cards sharing a line get equal widths (homogeneous); one card per line keeps its own height instead of
        // every line taking the tallest card's
        f.set_homogeneous(n > 1);
    }
    f.set_max_children_per_line(n);
}

/// Items of their natural width, left to right, wrapping to a new line when the next one does not fit (chips,
/// facts). Its minimum width is its widest item, so it never widens a narrow window.
pub struct Wrap {
    pub root: gtk::Overlay,
    lines: gtk::Box,
    items: Rc<RefCell<Vec<gtk::Widget>>>,
    last: Rc<std::cell::Cell<i32>>,
    gap: i32,
}

impl Wrap {
    pub fn new(gap: i32) -> Self {
        Self::with_gaps(gap, gap)
    }

    /// `gap` between the items of a line, `line_gap` between the lines.
    pub fn with_gaps(gap: i32, line_gap: i32) -> Self {
        let lines = vbox(line_gap);
        let root = gtk::Overlay::new();
        root.set_child(Some(&unclamped(&lines)));
        root.set_hexpand(true);
        let watcher = gtk::DrawingArea::new();
        watcher.set_can_target(false);
        root.add_overlay(&watcher);
        root.set_measure_overlay(&watcher, false);
        let w = Wrap {
            root,
            lines,
            items: Rc::new(RefCell::new(Vec::new())),
            last: Rc::new(std::cell::Cell::new(0)),
            gap,
        };
        let (lines, items, last) = (w.lines.clone(), w.items.clone(), w.last.clone());
        watcher.connect_resize(move |_, width, _| {
            if width != last.get() {
                last.set(width);
                let (lines, items) = (lines.clone(), items.clone());
                gtk::glib::idle_add_local_once(move || reflow(&lines, &items.borrow(), width, gap));
            }
        });
        w
    }

    pub fn add(&self, w: &impl IsA<gtk::Widget>) {
        self.items.borrow_mut().push(w.clone().upcast());
        reflow(&self.lines, &self.items.borrow(), self.last.get(), self.gap);
    }
}

fn reflow(lines: &gtk::Box, items: &[gtk::Widget], width: i32, gap: i32) {
    for it in items {
        if let Some(p) = it.parent() {
            if let Ok(b) = p.downcast::<gtk::Box>() {
                b.remove(it);
            }
        }
    }
    clear(lines);
    // before the first allocation each item gets its own line (the minimum stays the widest item)
    let avail = width.max(0);
    let mut line = hbox(gap);
    let mut used = 0;
    for it in items {
        let w = it.measure(gtk::Orientation::Horizontal, -1).1;
        if used > 0 && used + gap + w > avail {
            lines.append(&line);
            line = hbox(gap);
            used = 0;
        }
        used += if used > 0 { gap + w } else { w };
        line.append(it);
    }
    if line.first_child().is_some() {
        lines.append(&line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(v: &[u8]) -> Vec<u8> {
        v.iter().flat_map(|v| [*v, *v, *v, 255]).collect()
    }

    #[test]
    fn a_knob_sits_on_the_nearest_pixel() {
        // the thresholds of Regras de coleta on a 1504 px track, and 90 % of 434
        assert!(rounds_up(0.92, 1504.0));
        assert!(!rounds_up(0.60, 1504.0));
        assert!(rounds_up(0.90, 434.0));
        assert!(!rounds_up(0.0, 434.0) && !rounds_up(1.0, 434.0));
    }

    #[test]
    fn a_downscale_keeps_thin_lines_and_flat_colours() {
        let flat = smooth_downscale(&grey(&[90; 49]), 7, 7, 3, false);
        assert_eq!(flat.len(), 3 * 3 * 4);
        assert!(flat.chunks(4).all(|p| p == [90, 90, 90, 255]), "{flat:?}");
        // a line one pixel wide survives a 16 to 3 reduction (taking one pixel in five lost most of them)
        for at in 0..16 {
            let img: Vec<u8> = (0..256).map(|i| if i % 16 == at { 255 } else { 0 }).collect();
            let small = smooth_downscale(&grey(&img), 16, 16, 3, false);
            let ink: u32 = small[..12].chunks(4).map(|p| u32::from(p[0])).sum();
            assert!(ink > 25, "the line at {at} left {ink}");
        }
        // half a pixel further on: one pixel more, and a centred dot ends up shared by the two in the middle
        let dot: Vec<u8> = (0..16).map(|i| if i % 4 == 1 || i % 4 == 2 { 200 } else { 0 }).collect();
        let moved = smooth_downscale(&grey(&dot), 4, 4, 4, true);
        assert_eq!(moved.len(), 5 * 5 * 4);
        assert_eq!(moved[..20].chunks(4).map(|p| p[0]).collect::<Vec<_>>(), [0, 100, 200, 100, 0]);
        assert!(smooth_downscale(&[], 0, 0, 4, false).is_empty());
    }

    #[test]
    fn the_samples_of_a_pixel_weigh_one_and_stay_inside() {
        for (len, n) in [(16, 3), (256, 150), (5, 5), (3, 8)] {
            for t in [taps(len, n, false), taps(len, n, true)].concat() {
                assert!((t.iter().map(|(_, w)| w).sum::<f32>() - 1.0).abs() < 1e-4);
                assert!(t.iter().all(|(i, w)| *i < len && *w >= 0.0));
            }
        }
    }
}
