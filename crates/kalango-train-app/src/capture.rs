//! Development and test aid: draws the window into a PNG and dumps the geometry of the named widgets, then closes.
//! Off unless `KALANGO_TRAIN_CAPTURA=<file.png>` is set (`KALANGO_TRAIN_CAPTURA_MS` waits for the data, 1500 by
//! default; `KALANGO_TRAIN_GEOMETRIA=<file.json>` writes the rectangles). The capture is `WidgetPaintable` →
//! texture → PNG, the "rápida" capture of docs/TELAS-STATUS.md.

use gtk::glib;
use gtk::prelude::*;

pub fn schedule(window: &gtk::ApplicationWindow) {
    #[cfg(feature = "test-geometry")]
    live_geometry(window);
    let Some(png) = std::env::var_os("KALANGO_TRAIN_CAPTURA") else {
        return;
    };
    let after = std::env::var("KALANGO_TRAIN_CAPTURA_MS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1500);
    let win = window.clone();
    // a script that drives the window says when it is done; `after` is then the longest wait
    #[cfg(feature = "test-geometry")]
    if let Some(done) = std::env::var_os("KALANGO_TRAIN_CAPTURA_APOS") {
        let end = std::time::Instant::now() + std::time::Duration::from_millis(u64::from(after));
        glib::timeout_add_local(std::time::Duration::from_millis(50), move || {
            // GTK shows the keyboard focus for some seconds after a key and then hides it: the picture is of the window
            // at rest, not of that moment
            if std::path::Path::new(&done).exists() && !gtk::prelude::GtkWindowExt::gets_focus_visible(&win) {
                // a window whose new content was not drawn yet is waited for, as below
                let last = std::time::Instant::now() >= end;
                if finish(&win, std::path::Path::new(&png), last) || last {
                    return glib::ControlFlow::Break;
                }
                return glib::ControlFlow::Continue;
            }
            if std::time::Instant::now() >= end {
                // without its steps the picture would be of another state: none is written
                eprintln!("kalango-train-app: captura falhou: os passos não terminaram ou a janela não sossegou");
                if let Some(app) = win.application() {
                    app.quit();
                }
                return glib::ControlFlow::Break;
            }
            glib::ControlFlow::Continue
        });
        return;
    }
    glib::timeout_add_local_once(std::time::Duration::from_millis(u64::from(after)), move || {
        let png = std::path::PathBuf::from(png);
        if finish(&win, &png, false) {
            return;
        }
        // a window not drawn yet (a loaded machine) has no content: try again for up to 5 s more
        let tries = std::cell::Cell::new(0u32);
        glib::timeout_add_local(std::time::Duration::from_millis(250), move || {
            tries.set(tries.get() + 1);
            if finish(&win, &png, tries.get() >= 20) {
                glib::ControlFlow::Break
            } else {
                glib::ControlFlow::Continue
            }
        });
    });
}

const NO_CONTENT: &str = "janela sem conteúdo";

/// Captures `win` to `png` and quits, unless the window has no content yet and this is not the `last` try; whether it
/// finished.
fn finish(win: &gtk::ApplicationWindow, png: &std::path::Path, last: bool) -> bool {
    match capture(win, png) {
        Err(e) if !last && e == NO_CONTENT => return false,
        Err(e) => eprintln!("kalango-train-app: captura falhou: {e}"),
        Ok(()) => {}
    }
    if let Some(json) = std::env::var_os("KALANGO_TRAIN_GEOMETRIA") {
        if let Err(e) = std::fs::write(&json, geometry(win)) {
            eprintln!("kalango-train-app: geometria falhou: {e}");
        }
    }
    if let Some(app) = win.application() {
        app.quit();
    }
    true
}

/// `KALANGO_TRAIN_GEOMETRIA_VIVA=<file.json>`: the rectangles of the named widgets, rewritten every 250 ms, so a
/// script that drives the window with `xdotool` knows where to click. Only in a build with the `test-geometry`
/// feature (the capture harness): the production binary has no way to tell a program where its buttons are.
#[cfg(feature = "test-geometry")]
fn live_geometry(window: &gtk::ApplicationWindow) {
    let Some(json) = std::env::var_os("KALANGO_TRAIN_GEOMETRIA_VIVA") else {
        return;
    };
    let win = window.clone();
    glib::timeout_add_local(std::time::Duration::from_millis(250), move || {
        let tmp = std::path::Path::new(&json).with_extension("tmp");
        if std::fs::write(&tmp, geometry(&win)).is_ok() {
            let _ = std::fs::rename(&tmp, &json);
        }
        glib::ControlFlow::Continue
    });
}

fn capture(win: &gtk::ApplicationWindow, path: &std::path::Path) -> Result<(), String> {
    // The design's window frame is the window's border box: the 1 px border, the rounded (transparent) corners and
    // the background, with the content inside. The window is drawn whole, at its own size (a paintable drawn at
    // another size is scaled), and its border box is cut out of it: the paintable starts at the margin box, and
    // `width()` is the content box.
    #[allow(deprecated)]
    let (margin, border, padding) = {
        let sc = win.style_context();
        (sc.margin(), sc.border(), sc.padding())
    };
    let side = |a: i16, b: i16| f32::from(a) + f32::from(b);
    let frame = gtk::graphene::Rect::new(
        f32::from(margin.left()),
        f32::from(margin.top()),
        win.width() as f32 + side(border.left(), border.right()) + side(padding.left(), padding.right()),
        win.height() as f32 + side(border.top(), border.bottom()) + side(padding.top(), padding.bottom()),
    );
    let paintable = gtk::WidgetPaintable::new(Some(win));
    let snapshot = gtk::Snapshot::new();
    paintable.snapshot(
        &snapshot,
        f64::from(paintable.intrinsic_width()),
        f64::from(paintable.intrinsic_height()),
    );
    let node = snapshot.to_node().ok_or(NO_CONTENT)?;
    let renderer = win
        .native()
        .and_then(|n| n.renderer())
        .ok_or("sem renderizador")?;
    let texture = renderer.render_texture(&node, Some(&frame));
    texture
        .save_to_png(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Style classes whose widgets are listed too (as `classe[n]`, in tree order): the layout is compared with the
/// design's geometry (`scripts/geometria.py`) without naming every widget.
const LISTED: &[&str] = &[
    "toolbar", "searchbox", "rail", "page-header", "title22", "metric", "card", "panel", "panel-header", "litem", "ds-item",
    "banner", "segmented", "chip", "btn", "nav", "trow", "thead", "empty-title", "kbd", "toolbtn", "winctl",
    "menuitem", "queue-item", "pagesel", "app-title", "metric-label", "metric-value", "metric-note", "card-title", "panel-title",
];

/// `{"nome": {"x":..,"y":..,"w":..,"h":..}}` for every widget that has a name or a listed class, relative to the window.
fn geometry(win: &gtk::ApplicationWindow) -> String {
    let mut out = serde_json::Map::new();
    let mut counts: std::collections::HashMap<&'static str, usize> = std::collections::HashMap::new();
    fn walk(
        w: &gtk::Widget,
        root: &gtk::Widget,
        out: &mut serde_json::Map<String, serde_json::Value>,
        counts: &mut std::collections::HashMap<&'static str, usize>,
    ) {
        if w.is_mapped() {
            let mut keys = Vec::new();
            let name = w.widget_name();
            if !name.is_empty() && !name.starts_with("Gtk") {
                keys.push(name.to_string());
            }
            for c in LISTED {
                if w.has_css_class(c) {
                    let n = counts.entry(c).or_insert(0);
                    keys.push(format!("{c}[{n}]"));
                    *n += 1;
                }
            }
            if !keys.is_empty() {
                if let Some(r) = w.compute_bounds(root) {
                    for k in keys {
                        out.insert(
                            k,
                            serde_json::json!({"x": r.x(), "y": r.y(), "w": r.width(), "h": r.height()}),
                        );
                    }
                }
            }
        }
        let mut c = w.first_child();
        while let Some(ch) = c {
            walk(&ch, root, out, counts);
            c = ch.next_sibling();
        }
    }
    let root: gtk::Widget = win.clone().upcast();
    walk(&root, &root, &mut out, &mut counts);
    #[cfg(feature = "test-geometry")]
    out.insert("*".into(), serde_json::Value::Array(everything(&root)));
    serde_json::to_string_pretty(&out).unwrap_or_default()
}

/// Every mapped widget with where it is drawn (its CSS transform included), and for a text where its lines really
/// start: what the design's layers are compared with.
#[cfg(feature = "test-geometry")]
fn everything(root: &gtk::Widget) -> Vec<serde_json::Value> {
    fn walk(w: &gtk::Widget, root: &gtk::Widget, path: &str, out: &mut Vec<serde_json::Value>) {
        if !w.is_mapped() || w.opacity() == 0.0 {
            return;
        }
        let mut me = w.css_name().to_string();
        for c in w.css_classes() {
            me.push('.');
            me.push_str(&c);
        }
        let path = format!("{path} > {me}");
        if let Some(r) = w.compute_bounds(root) {
            let mut v = serde_json::json!({"path": path, "x": r.x(), "y": r.y(), "w": r.width(), "h": r.height()});
            if let Some(l) = w.downcast_ref::<gtk::Label>() {
                let (layout, (x, y)) = (l.layout(), l.layout_offsets());
                if let Some(p) = w.compute_point(root, &gtk::graphene::Point::new(x as f32, y as f32)) {
                    let unit = f64::from(gtk::pango::SCALE);
                    let (_, size) = layout.extents();
                    v["text"] = layout.text().to_string().into();
                    v["tx"] = (f64::from(p.x()) + f64::from(size.x()) / unit).into();
                    v["base"] = (f64::from(p.y()) + f64::from(layout.baseline()) / unit).into();
                    v["tw"] = (f64::from(size.width()) / unit).into();
                    v["lines"] = layout.line_count().into();
                    // how the letters are drawn, to tell a different text from the same one with other edges
                    if let Some(f) = layout.font_description().or_else(|| layout.context().font_description()) {
                        let points = if f.is_size_absolute() { 1.0 } else { 96.0 / 72.0 };
                        v["size"] = (f64::from(f.size()) / unit * points).into();
                        v["weight"] = glib::translate::IntoGlib::into_glib(f.weight()).into();
                    }
                    let c = l.color();
                    v["color"] = serde_json::json!([c.red() * 255.0, c.green() * 255.0, c.blue() * 255.0, c.alpha()]);
                    v["markup"] = l.uses_markup().into();
                }
            }
            out.push(v);
        }
        let mut c = w.first_child();
        while let Some(ch) = c {
            walk(&ch, root, &path, out);
            c = ch.next_sibling();
        }
    }
    let mut out = Vec::new();
    walk(root, root, "", &mut out);
    out
}
