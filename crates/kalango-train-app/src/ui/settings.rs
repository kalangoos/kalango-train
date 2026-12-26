//! Ajustes. Two pages, both in the toolbar menu and the narrow page selector:
//!
//! - **Configurações**, as the design draws it: Pastas e retenção (data folder, retention days, disk quota),
//!   GPU e recursos, Coleta e interoperabilidade (the receiver's socket, export in the Langfuse format, import) and
//!   Privacidade e rede (outside trackers, downloads with consent, the Hugging Face token), with the Consentimentos
//!   link at the top;
//! - **Coleta, backup e limpeza**: what the app already does and the design does not draw yet, made of the same
//!   components (card, switch row, field, buttons, danger button, dialog): the receiver (start it, pause and resume
//!   with the CLI's pause flag, its log), the space in use and "Aplicar agora", the privacy mode explained
//!   read-only (the producer decides it, in KalangoOS), the database backup and its folder, and "Apagar tudo".
//!
//! What is real and what is not yet:
//! - retention and quota are `config.json`'s retention policy; "40 de 80 GB" is what the store uses of the quota;
//! - GPU e recursos and the two network switches are the person's choices for training, kept in `config.json`
//!   (`training`). Training is phase P3 and does not exist yet: nothing reads them today, and their tooltips say so;
//! - the endpoint is the receiver's real socket (`$XDG_RUNTIME_DIR/kalango/traind.sock`);
//! - the Hugging Face token lives only in kalangod's vault (`kalangod cofre`): this page asks whether it is there,
//!   hands a new one over on kalangod's stdin and asks kalangod to delete it. It never shows or keeps the token. A
//!   capture (`KALANGO_TRAIN_CAPTURA`) never asks the person's real vault: `KALANGO_TRAIN_COFRE` lists the names
//!   its invented vault holds.

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use gtk::gio;
use gtk::glib;
use gtk::prelude::*;
use train_store::config::{Config, TrainingPolicy};
use train_store::RetentionPolicy;

use super::widgets::{self, button, card, ellipsized, hbox, label, vbox, Kind};
use super::{Ctx, Layout, Nav, Section};
use crate::actions::{self, tilde};
use crate::daemon::{DaemonState, Status};
use crate::data::Overview;
use crate::i18n::{tr, trf};
use crate::vm::{bytes, thousands, Tone};
use crate::vm_curation::DataView;
use crate::worker::{Answer, Req};

const DAYS: [u32; 6] = [7, 14, 30, 90, 180, 365];
const GB: u64 = 1 << 30;
const CAPS: [Option<u64>; 11] = [
    Some(256 << 20),
    Some(512 << 20),
    Some(GB),
    Some(2 * GB),
    Some(5 * GB),
    Some(10 * GB),
    Some(20 * GB),
    Some(40 * GB),
    Some(80 * GB),
    Some(160 * GB),
    None,
];
/// Minutes of idleness before training resumes.
const IDLE: [u32; 5] = [2, 3, 5, 10, 30];
/// VRAM ceiling: the bar is the whole free memory, in steps of 5 %, and the ceiling never goes under 10 %.
const VRAM_STEPS: f64 = 20.0;
const VRAM_LEAST: f64 = 2.0;
/// The name of the Hugging Face token in kalangod's vault.
const HF_TOKEN: &str = "huggingface.token";
/// Where kalangod may live: system folders only, never `PATH` (a planted `kalangod` earlier in `PATH` would get
/// the token on its stdin).
const KALANGOD_PATHS: [&str; 4] = [
    "/usr/libexec/kalango/kalangod",
    "/usr/lib/kalangoos/kalangod",
    "/usr/bin/kalangod",
    "/usr/local/bin/kalangod",
];
/// The second page's key (`ajustes:coleta`).
pub const MORE: &str = "coleta";
/// The training environment's key (`ajustes:ambiente`).
pub const ENVIRONMENT: &str = "ambiente";

/// The pages of Ajustes for the menus: `None` is Configurações.
pub fn pages() -> [(Option<&'static str>, &'static str); 3] {
    [
        (None, tr("Configuration")),
        (Some(ENVIRONMENT), tr("Environment")),
        (Some(MORE), tr("Collection, backup and erase")),
    ]
}

/// A page key of `ajustes:<key>`.
pub fn page_key(key: &str) -> Option<&'static str> {
    [MORE, ENVIRONMENT].into_iter().find(|k| *k == key)
}

/// What kalangod's vault says about the Hugging Face token.
#[derive(Clone, Debug, PartialEq)]
enum Token {
    Checking,
    Kept,
    Absent,
    /// No trusted kalangod on this computer (see `kalangod_path`).
    Unavailable,
    Unknown(String),
}

/// Owned by root and not writable by group or others: what the binary and its folder must be.
fn trusted(uid: u32, mode: u32) -> bool {
    uid == 0 && mode & 0o022 == 0
}

/// The first of `KALANGOD_PATHS` that is a regular file (not a link) and that, with its folder, passes `trusted`.
fn kalangod_path() -> Option<PathBuf> {
    use std::os::unix::fs::MetadataExt;
    KALANGOD_PATHS
        .iter()
        .map(Path::new)
        .find(|p| {
            let Ok(m) = std::fs::symlink_metadata(p) else {
                return false;
            };
            let Some(Ok(dm)) = p.parent().map(std::fs::metadata) else {
                return false;
            };
            m.file_type().is_file() && trusted(m.uid(), m.mode()) && trusted(dm.uid(), dm.mode())
        })
        .map(Path::to_path_buf)
}

pub struct Settings {
    pub root: gtk::ScrolledWindow,
    ctx: Rc<Ctx>,
    stack: gtk::Stack,
    environment: super::cycle::CyclePage,
    flow: widgets::Packed,
    more_flow: widgets::Packed,
    guard: Cell<bool>,
    save_serial: Cell<u64>,
    // Configurações
    days: gtk::DropDown,
    /// The disk limit chosen (an index of [`CAPS`]), picked in the menu of the quota's text.
    cap: Cell<usize>,
    cap_label: gtk::Label,
    cap_menu: gtk::MenuButton,
    quota_used: Rc<Cell<f64>>,
    quota_bar: gtk::DrawingArea,
    used_bytes: Cell<Option<u64>>,
    idle: gtk::DropDown,
    power: gtk::DropDown,
    vram: gtk::Scale,
    vram_label: gtk::Label,
    socket_label: gtk::Label,
    /// `config.json` is there and cannot be read: what applies meanwhile, and what saving does with it.
    unreadable: widgets::Banner,
    token_text: gtk::Label,
    token_replace: gtk::Button,
    token_remove: gtk::Button,
    // Coleta, backup e limpeza
    receiver_state: gtk::Label,
    record: gtk::Switch,
    record_guard: Cell<bool>,
    start: gtk::Button,
    used: gtk::Label,
    days_note: gtk::Label,
    privacy_mix: gtk::Label,
    export_dir: RefCell<PathBuf>,
    export_dir_label: gtk::Label,
    export_dir_state: gtk::Label,
    erase_count: gtk::Label,
    traces: Cell<i64>,
}

/// The buttons `wire` connects.
struct Buttons {
    consents: gtk::Button,
    back: gtk::Button,
    export: gtk::Button,
    import: gtk::Button,
    apply: gtk::Button,
    backup: gtk::Button,
    choose: gtk::Button,
    erase: gtk::Button,
}

fn field(text: &str) -> (gtk::Box, gtk::Label) {
    let f = hbox(8);
    f.add_css_class("field");
    let l = ellipsized(text, &[]);
    l.set_selectable(true);
    f.append(&l);
    (f, l)
}

/// A muted caption over its control, 6 px apart, as the design stacks them in the settings cards.
fn captioned(caption: &str, control: &impl IsA<gtk::Widget>) -> gtk::Box {
    let g = vbox(6);
    g.append(&label(caption, &["muted", "t12"]));
    g.append(control);
    g
}

/// A caption with its value at the right, and the slider 2 px under them.
fn slider(caption: &str, steps: f64) -> (gtk::Box, gtk::Scale, gtk::Label) {
    // (the scale's own 6 px padding is the design's gap under the caption)
    let g = vbox(0);
    let row = hbox(8);
    row.append(&ellipsized(caption, &["t12"]));
    let value = label("", &["medium", "t12"]);
    row.append(&value);
    g.append(&row);
    let s = widgets::scale(steps, 1.0);
    s.set_draw_value(false);
    s.set_round_digits(0);
    g.append(&s);
    (g, s, value)
}

pub(super) fn dropdown(items: &[String]) -> gtk::DropDown {
    let refs: Vec<&str> = items.iter().map(String::as_str).collect();
    let d = gtk::DropDown::from_strings(&refs);
    d.add_css_class("select");
    design_arrow(&d);
    super::exact_text::exact_popup(&d);
    d
}

/// The design's thin chevron (muted, 1,4 px stroke) instead of GTK's filled arrow: GTK's own arrow node (css name
/// "arrow", in the box inside the drop-down's button) is hidden and the chevron drawn in the same 16 px box. A GTK
/// whose drop-down is built differently keeps its own arrow.
///
/// Measured on the three Configurações golds: a 9 × 4,5 px chevron whose ends sit on pixel centres, 3,5 px from the
/// box's left and 5,5 px from its top (widgets::icon rounds its offset to whole pixels, half a pixel off here).
fn design_arrow(d: &gtk::DropDown) {
    let Some(row) = d
        .first_child()
        .and_then(|button| button.first_child())
        .and_then(|c| c.downcast::<gtk::Box>().ok())
    else {
        return;
    };
    let mut child = row.first_child();
    while let Some(c) = child {
        child = c.next_sibling();
        if c.css_name() == "arrow" {
            c.set_visible(false);
            let chevron = gtk::DrawingArea::new();
            chevron.set_content_width(16);
            chevron.set_content_height(16);
            chevron.set_valign(gtk::Align::Center);
            chevron.set_can_target(false);
            chevron.add_css_class("muted-fg");
            chevron.set_draw_func(|w, cr, _, _| {
                let c = w.color();
                cr.set_source_rgba(
                    f64::from(c.red()),
                    f64::from(c.green()),
                    f64::from(c.blue()),
                    f64::from(c.alpha()),
                );
                cr.move_to(3.5, 5.5);
                cr.line_to(8.0, 10.0);
                cr.line_to(12.5, 5.5);
                cr.set_line_width(1.4);
                cr.set_line_cap(gtk::cairo::LineCap::Round);
                cr.set_line_join(gtk::cairo::LineJoin::Round);
                let _ = cr.stroke();
            });
            row.append(&chevron);
            return;
        }
    }
}

fn switch_row(title: &str, sub: &str) -> (gtk::Box, gtk::Switch, gtk::Label) {
    let row = hbox(10);
    let col = vbox(0);
    col.set_hexpand(true);
    col.append(&label(title, &["medium", "t12"]));
    let s = widgets::wrapping(sub, &["muted", "t11", "switch-sub"]);
    col.append(&s);
    row.append(&col);
    let sw = gtk::Switch::new();
    sw.set_valign(gtk::Align::Center);
    row.append(&sw);
    (row, sw, s)
}

/// The page title and subtitle with a link at the right, level with the title's second half (as the design places
/// Consentimentos; the same as Regras de coleta).
fn header(title: &str, subtitle: &str, link: &gtk::Button) -> gtk::Box {
    let row = hbox(8);
    let head = vbox(1);
    head.add_css_class("page-header");
    head.set_hexpand(true);
    head.append(&label(title, &["title22"]));
    head.append(&label(subtitle, &["muted", "t12"]));
    row.append(&head);
    link.set_valign(gtk::Align::Start);
    link.set_margin_top(8);
    link.set_margin_end(5);
    row.append(link);
    row
}

/// A card of a fixed-width flow: it keeps its own height in a line of taller cards, as the design draws them.
fn add_card(flow: &widgets::Packed, c: &gtk::Box) {
    c.set_valign(gtk::Align::Start);
    flow.add(c);
}

/// "40 de 80 GB": what the store uses of the quota, the unit once when both share it.
fn quota_text(used: Option<u64>, cap: Option<u64>) -> String {
    let Some(cap) = cap else {
        return match used {
            Some(u) => trf("{used}, no cap", &[("used", bytes(u))]),
            None => tr("no cap").to_owned(),
        };
    };
    let cap_s = bytes(cap);
    let Some(u) = used else {
        return cap_s;
    };
    let used_s = bytes(u);
    let short = match (used_s.rsplit_once('\u{a0}'), cap_s.rsplit_once('\u{a0}')) {
        (Some((n, a)), Some((_, b))) if a == b => n.to_owned(),
        _ => used_s.clone(),
    };
    trf("{used} of {cap}", &[("used", short), ("cap", cap_s)])
}

/// How much of the limit is in use, 0 to 1 (0 without a limit or before the store answers).
fn quota_share(used: Option<u64>, cap: Option<u64>) -> f64 {
    match (used, cap) {
        (Some(u), Some(c)) if c > 0 => (u as f64 / c as f64).min(1.0),
        _ => 0.0,
    }
}

/// The quota's bar: how much of the limit is in use, ending in the design's 14 px dot. It shows, it is not dragged.
fn quota_bar(share: Rc<Cell<f64>>) -> gtk::DrawingArea {
    let d = gtk::DrawingArea::new();
    d.set_content_height(14);
    d.set_hexpand(true);
    d.set_draw_func(move |w, cr, width, _| {
        let (width, r) = (f64::from(width), 7.0);
        let at = (share.get().clamp(0.0, 1.0) * width).clamp(r, (width - r).max(r));
        let pill = |x1: f64, token: &str| {
            widgets::set_rgba(cr, &widgets::token(w, token), 1.0);
            widgets::rounded(cr, 0.0, 4.0, x1, 6.0, 3.0);
            let _ = cr.fill();
        };
        pill(width, "k_control");
        pill(at, "k_accent");
        widgets::set_rgba(cr, &widgets::token(w, "k_knob"), 1.0);
        cr.arc(at, r, r, 0.0, std::f64::consts::TAU);
        let _ = cr.fill();
        // the light theme's handle is white on white: an outline inside its edge, as the switches have
        widgets::set_rgba(cr, &widgets::token(w, "k_slider_edge"), 1.0);
        cr.set_line_width(1.0);
        cr.arc(at, r, r - 0.5, 0.0, std::f64::consts::TAU);
        let _ = cr.stroke();
    });
    d
}

fn vram_percent(v: f64) -> u32 {
    5 * (v.round().clamp(VRAM_LEAST, VRAM_STEPS) as u32)
}

/// Runs `kalangod cofre <args>` (the vault lives in kalangod, never here); `input` goes to its stdin and is not
/// kept.
fn vault(args: &[&str], input: Option<String>) -> Result<String, String> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let Some(bin) = kalangod_path() else {
        return Err(tr("Not available: there is no trusted kalangod on this computer (root-owned, in a system folder), so there is no vault for the token.").to_owned());
    };
    let mut child = Command::new(&bin)
        .arg("cofre")
        .args(args)
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    if let Some(text) = input {
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
        }
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        Err(if err.is_empty() {
            tr("kalangod refused.").to_owned()
        } else {
            err
        })
    }
}

fn capturing() -> bool {
    std::env::var_os("KALANGO_TRAIN_CAPTURA").is_some()
}

/// The receiver's socket as written on the page. A capture runs in a temporary runtime folder, and shows the name of the
/// session's (`KALANGO_TRAIN_CAPTURA_SESSAO`) in its place; the rest of the path is the app's own.
fn shown_socket(path: &Path) -> String {
    #[cfg(feature = "test-geometry")]
    if let (Some(session), Some(run)) = (std::env::var_os("KALANGO_TRAIN_CAPTURA_SESSAO"), std::env::var_os("XDG_RUNTIME_DIR")) {
        if let Ok(rest) = path.strip_prefix(run) {
            return Path::new(&session).join(rest).display().to_string();
        }
    }
    path.display().to_string()
}

/// Whether the token is in kalangod's vault (a capture reads its invented vault from `KALANGO_TRAIN_COFRE`).
fn token_state() -> Token {
    if capturing() {
        let names = std::env::var("KALANGO_TRAIN_COFRE").unwrap_or_default();
        return if names.split(',').any(|n| n.trim() == HF_TOKEN) {
            Token::Kept
        } else {
            Token::Absent
        };
    }
    if kalangod_path().is_none() {
        return Token::Unavailable;
    }
    match vault(&["listar"], None) {
        Ok(out) if out.lines().any(|l| l.trim() == HF_TOKEN) => Token::Kept,
        Ok(_) => Token::Absent,
        Err(e) => Token::Unknown(e),
    }
}

/// Runs `work` off the main thread and `done` on it.
pub(super) fn background<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static, done: impl FnOnce(T) + 'static) {
    let (tx, rx) = async_channel::bounded::<T>(1);
    std::thread::spawn(move || {
        let _ = tx.send_blocking(work());
    });
    glib::spawn_future_local(async move {
        if let Ok(v) = rx.recv().await {
            done(v);
        }
    });
}

impl Settings {
    pub fn new(ctx: Rc<Ctx>) -> Rc<Self> {
        // ---- Configurações
        let page = vbox(14);
        page.add_css_class("page");
        page.add_css_class("settings-page");
        let consents = button(tr("Consents"), Kind::Flat);
        consents.add_css_class("consents");
        page.append(&header(
            tr("Configuration"),
            tr("retention, quota, GPU, collection and privacy"),
            &consents,
        ));
        let flow = widgets::Packed::new(460, 10);
        let unreadable = widgets::Banner::new(Tone::Warn, "alert", tr("Your settings could not be read"), "");
        unreadable.root.set_widget_name("ajustes-ilegiveis");
        unreadable.root.set_visible(false);
        page.append(&unreadable.root);
        page.append(&flow.root);

        // folders and retention
        let (pc, pb) = card(tr("Folders and retention"), 10);
        pc.add_css_class("slider-end");
        let (df, _) = field(&tilde(&ctx.data_dir));
        pb.append(&captioned(tr("Kalango Train data"), &df));
        let day_names: Vec<String> = DAYS
            .iter()
            .map(|d| trf("{n} days", &[("n", d.to_string())]))
            .collect();
        let days = dropdown(&day_names);
        pb.append(&captioned(tr("Keep traces for"), &days));
        let cap_label = label("", &["t12", "medium"]);
        let cap_menu = gtk::MenuButton::new();
        cap_menu.add_css_class("quota-limit");
        cap_menu.set_child(Some(&cap_label));
        cap_menu.set_always_show_arrow(false);
        cap_menu.set_tooltip_text(Some(tr("Choose the disk limit")));
        let quota_used = Rc::new(Cell::new(0.0));
        let quota_bar = quota_bar(quota_used.clone());
        let qg = vbox(4);
        let qrow = hbox(8);
        qrow.append(&ellipsized(tr("Disk quota"), &["t12"]));
        qrow.append(&cap_menu);
        qg.append(&qrow);
        qg.append(&quota_bar);
        qg.set_margin_bottom(4);
        qg.set_tooltip_text(Some(tr(
            "What the store uses of its quota. Past it, the receiver's retention pass erases the oldest traces, never those in a dataset or pinned.",
        )));
        pb.append(&qg);
        add_card(&flow, &pc);

        // GPU and resources (training's choices)
        let (gc, gb) = card(tr("GPU and resources"), 10);
        gc.add_css_class("slider-end");
        let (yrow, yield_gpu, _) = switch_row(
            tr("Yield the GPU to games and video"),
            tr("training pauses and resumes by itself"),
        );
        yrow.set_margin_top(4);
        yrow.set_margin_bottom(4);
        gb.append(&yrow);
        let idle_names: Vec<String> = IDLE
            .iter()
            .map(|m| trf("{n} minutes", &[("n", m.to_string())]))
            .collect();
        let idle = dropdown(&idle_names);
        gb.append(&captioned(tr("Idle time before resuming"), &idle));
        let power = dropdown(&[
            tr("only when plugged in").to_owned(),
            tr("on battery too").to_owned(),
        ]);
        gb.append(&captioned(tr("Plugged in"), &power));
        // nothing reads these three yet: they are shown off, and the card says so where the choice would be made
        for w in [yield_gpu.upcast_ref::<gtk::Widget>(), idle.upcast_ref(), power.upcast_ref()] {
            w.set_sensitive(false);
        }
        gb.append(&widgets::wrapping(tr("These three do not work in this version: training does not stop by itself, not even on battery. To give the GPU back, pause it in Jobs."), &["text2", "t12"]));
        let (vg, vram, vram_label) = slider(tr("VRAM ceiling"), VRAM_STEPS);
        gb.append(&vg);
        add_card(&flow, &gc);

        // collection and interoperability
        let (oc, ob) = card(tr("Collection and interoperability"), 10);
        let (sf, socket_label) = field("—");
        ob.append(&captioned(tr("OTLP endpoint (Unix socket)"), &sf));
        let er = hbox(6);
        let export = button(tr("Export (Langfuse format)"), Kind::Secondary);
        export.set_tooltip_text(Some(tr(
            "Without content (the store's allow-list), into the exports folder (page Collection, backup and erase).",
        )));
        let import = button(tr("Import"), Kind::Secondary);
        import.set_tooltip_text(Some(tr("Kalango JSONL or Langfuse. Imports come in as outside content.")));
        er.append(&export);
        er.append(&import);
        ob.append(&er);
        // the exception is said where the choice is made
        ob.append(&widgets::wrapping(tr("Approved dataset items go out with their text, already cleaned. The rest goes without content, with numbers in place of names."), &["text2", "t12"]));
        ob.append(&widgets::wrapping(
            tr("Optional and not verified against a real Langfuse instance."),
            &["dim", "t11"],
        ));
        add_card(&flow, &oc);

        // privacy and network
        let (vc, vb) = card(tr("Privacy and network"), 10);
        vb.set_spacing(0);
        let (trow, tracking, _) = switch_row(
            tr("External tracking (Trackio, W&B)"),
            tr("not in this version: no curve goes outside"),
        );
        tracking.set_sensitive(false);
        trow.set_margin_top(2);
        vb.append(&trow);
        let (drow, downloads, _) = switch_row(
            tr("Downloads with consent"),
            tr("not in this version: Hugging Face models and datasets are not downloaded here"),
        );
        downloads.set_sensitive(false);
        drow.set_margin_top(16);
        vb.append(&drow);
        let krow = hbox(10);
        krow.set_margin_top(12);
        let kleft = hbox(10);
        kleft.set_hexpand(true);
        kleft.append(&widgets::icon_scaled("lock", 8, 12, 8.0 / 7.0, &["ok-fg", "half-down"]));
        let kcol = vbox(0);
        kcol.set_hexpand(true);
        kcol.append(&label(tr("Hugging Face token"), &["medium", "t12"]));
        // three lines at the design's 1,21 line height, 13,3 px (GTK would space them 14 px apart)
        let token_text = widgets::wrapping("", &["muted", "t11", "tight-lines"]);
        kcol.append(&token_text);
        kleft.append(&kcol);
        krow.append(&kleft);
        let token_replace = button(tr("Replace"), Kind::Flat);
        let token_remove = button(tr("Remove"), Kind::Flat);
        krow.append(&token_replace);
        krow.append(&token_remove);
        vb.append(&krow);
        add_card(&flow, &vc);

        // ---- Coleta, backup e limpeza
        let more = vbox(15);
        more.add_css_class("page");
        let back = button(tr("Configuration"), Kind::Flat);
        more.append(&header(
            tr("Collection, backup and erase"),
            tr("the receiver, trace content, backup and erasing"),
            &back,
        ));
        let more_flow = widgets::Packed::new(460, 10);
        more.append(&more_flow.root);

        // receiver
        let (rc, rb) = card(tr("Collection"), 10);
        let receiver_state = label("…", &["t12"]);
        let st_row = hbox(8);
        st_row.append(&label(tr("Receiver"), &["kv-key"]));
        st_row.append(&receiver_state);
        rb.append(&st_row);
        let (srow, record, _) = switch_row(
            tr("Keep traces"),
            tr("off: the receiver drops and counts what arrives, nothing is written (the same as kalango-train pause)"),
        );
        rb.append(&srow);
        let actions_row = hbox(8);
        let start = button(tr("Start the receiver"), Kind::Primary);
        actions_row.append(&start);
        actions_row.append(&super::overview::log_button(&ctx));
        rb.append(&actions_row);
        rb.append(&widgets::wrapping(
            tr("The receiver runs as your own process, never as root, and keeps running after this window closes."),
            &["dim", "t11"],
        ));
        add_card(&more_flow, &rc);

        // space in use
        let (uc, ub) = card(tr("Space in use"), 10);
        let used = widgets::wrapping("", &["t12"]);
        ub.append(&used);
        let days_note = widgets::wrapping("", &["dim", "t11"]);
        days_note.set_visible(false);
        ub.append(&days_note);
        let apply = button(tr("Apply now"), Kind::Secondary);
        apply.set_halign(gtk::Align::Start);
        ub.append(&apply);
        ub.append(&widgets::wrapping(
            tr("The receiver applies the retention every 6 h; this applies it now."),
            &["dim", "t11"],
        ));
        add_card(&more_flow, &uc);

        // trace content (read-only)
        let (tc, tb) = card(tr("Trace content"), 8);
        tb.append(&widgets::wrapping(
            tr("Who decides whether text is kept is the producer (the agent's hook), not this window: “full content” keeps what you asked, the answers and the tools' arguments and results; “metadata only” keeps names, times, tokens, tools, approvals and sizes, never text. Secrets are cut at the source by their form (a safety net that does not catch everything) and a call marked secret keeps nothing."),
            &["text2", "t12"],
        ));
        // (the store keeps the original: personal data is cleaned at curation, not at capture; said here, not hidden)
        let personal = hbox(8);
        personal.append(&widgets::icon("alert", 12, &["warn-fg"]));
        personal.append(&widgets::wrapping(
            tr("Full content keeps personal data as it came (e-mails, phone numbers, CPFs, names you typed or pasted, or that the agent read), on this computer only. Nothing is cleaned when a trace is stored: the personal-data cleaning runs when an item goes to the approval queue, before any dataset."),
            &["text2", "t12"],
        ));
        tb.append(&personal);
        let privacy_mix = widgets::wrapping("", &["t12"]);
        tb.append(&privacy_mix);
        let where_row = hbox(8);
        where_row.append(&widgets::icon("lock", 12, &["ok-fg"]));
        where_row.append(&widgets::wrapping(
            tr("To change it: KalangoOS Settings, in the agent's trace recording. Here it is read-only."),
            &["muted", "t11"],
        ));
        tb.append(&where_row);
        add_card(&more_flow, &tc);

        // exports folder and backup
        let (ec, eb) = card(tr("Export and backup"), 10);
        eb.append(&label(tr("Exports folder"), &["muted", "t12"]));
        let export_dir = actions::default_export_dir(&ctx.data_dir);
        let (ef, export_dir_label) = field(&tilde(&export_dir));
        eb.append(&ef);
        let export_dir_state = widgets::wrapping("", &["dim", "t11"]);
        eb.append(&export_dir_state);
        let br = hbox(6);
        let backup = button(tr("Database backup"), Kind::Secondary);
        let choose = button(tr("Choose another folder…"), Kind::Flat);
        br.append(&backup);
        br.append(&choose);
        eb.append(&br);
        eb.append(&widgets::wrapping(
            tr("The export goes without content (the store's allow-list); the backup takes everything, with content. Optional and not verified against a real Langfuse instance. Imports come in as outside content."),
            &["dim", "t11"],
        ));
        add_card(&more_flow, &ec);

        // erase
        let (xc, xb) = card(tr("Erase everything"), 10);
        xc.add_css_class("danger-card");
        xb.append(&widgets::wrapping(
            tr("Erases every trace, observation and score of this computer. Traces used by a dataset or pinned stay. It cannot be undone: a backup first is a good idea."),
            &["text2", "t12"],
        ));
        let erase_count = label("", &["dim", "t11"]);
        xb.append(&erase_count);
        let erase = button(tr("Erase everything…"), Kind::Danger);
        erase.set_halign(gtk::Align::Start);
        xb.append(&erase);
        add_card(&more_flow, &xc);

        let stack = gtk::Stack::new();
        stack.set_vhomogeneous(false);
        stack.set_hhomogeneous(false);
        stack.add_named(&page, Some("main"));
        stack.add_named(&more, Some(MORE));
        let environment = super::environment::environment_page(&ctx, tr("Environment"));
        stack.add_named(&environment.root, Some(ENVIRONMENT));
        stack.set_visible_child_name("main");
        let root = gtk::ScrolledWindow::new();
        root.set_hscrollbar_policy(gtk::PolicyType::Never);
        root.set_child(Some(&stack));
        let me = Rc::new(Settings {
            root,
            ctx,
            stack,
            environment,
            flow,
            more_flow,
            guard: Cell::new(false),
            save_serial: Cell::new(0),
            days,
            cap: Cell::new(CAPS.len() - 1),
            cap_label,
            cap_menu,
            quota_used,
            quota_bar,
            used_bytes: Cell::new(None),
            idle,
            power,
            vram,
            vram_label,
            socket_label,
            unreadable,
            token_text,
            token_replace,
            token_remove,
            receiver_state,
            record,
            record_guard: Cell::new(false),
            start,
            used,
            days_note,
            privacy_mix,
            export_dir: RefCell::new(export_dir),
            export_dir_label,
            export_dir_state,
            erase_count,
            traces: Cell::new(0),
        });
        me.wire(Buttons {
            consents,
            back,
            export,
            import,
            apply,
            backup,
            choose,
            erase,
        });
        me.refresh();
        me.show_token(&Token::Checking);
        me
    }

    fn wire(self: &Rc<Self>, b: Buttons) {
        let w = Rc::downgrade(self);
        b.consents.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.ctx.go(Nav::Data(Some(DataView::Consents)));
            }
        });
        let w = Rc::downgrade(self);
        b.back.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.ctx.go(Nav::Section(Section::Settings));
            }
        });
        // the choices of the first page are saved half a second after the last change
        let w = Rc::downgrade(self);
        self.days.connect_selected_notify(move |_| {
            if let Some(me) = w.upgrade() {
                me.save_later();
            }
        });
        self.cap_menu.set_popover(Some(&self.limits_menu()));
        let w = Rc::downgrade(self);
        self.vram.connect_value_changed(move |_| {
            if let Some(me) = w.upgrade() {
                if me.vram.value() < VRAM_LEAST {
                    // (this handler runs again for the value set here)
                    me.vram.set_value(VRAM_LEAST);
                    return;
                }
                me.show_vram();
                me.save_later();
            }
        });
        let w = Rc::downgrade(self);
        self.token_replace.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.ask_token();
            }
        });
        let w = Rc::downgrade(self);
        self.token_remove.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.confirm_remove_token();
            }
        });
        let w = Rc::downgrade(self);
        self.record.connect_state_set(move |_, on| {
            if let Some(me) = w.upgrade() {
                if !me.record_guard.get() {
                    let dir = me.ctx.data_dir.clone();
                    me.run(move || actions::set_paused(&dir, !on));
                }
            }
            glib::Propagation::Proceed
        });
        let w = Rc::downgrade(self);
        self.start.connect_clicked(move |btn| {
            if let Some(me) = w.upgrade() {
                btn.set_sensitive(false);
                let dir = me.ctx.data_dir.clone();
                let b2 = btn.clone();
                let me2 = me.clone();
                actions::spawn(
                    move || {
                        crate::daemon::start(&dir).map(|_| tr("Ingestion is running.").to_owned())
                    },
                    move |o| {
                        b2.set_sensitive(true);
                        me2.report(o);
                    },
                );
            }
        });
        let w = Rc::downgrade(self);
        b.apply.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                let dir = me.ctx.data_dir.clone();
                me.run(move || actions::retention_now(&dir));
            }
        });
        let w = Rc::downgrade(self);
        b.export.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.with_folder(|dir, folder| actions::export(&dir, &folder));
            }
        });
        let w = Rc::downgrade(self);
        b.backup.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.with_folder(|dir, folder| actions::backup(&dir, &folder));
            }
        });
        let w = Rc::downgrade(self);
        b.choose.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                let d = gtk::FileDialog::new();
                d.set_title(tr("Folder for exports and backups"));
                let me2 = me.clone();
                d.select_folder(Some(&me.ctx.window), gio::Cancellable::NONE, move |r| {
                    if let Ok(Some(p)) = r.map(|f| f.path()) {
                        match train_store::paths::check_output_parent(&p.join("x")) {
                            Ok(()) => {
                                *me2.export_dir.borrow_mut() = p;
                                me2.refresh_folder();
                            }
                            Err(e) => me2.ctx.toast(&e.to_string(), Tone::Error),
                        }
                    }
                });
            }
        });
        let w = Rc::downgrade(self);
        b.import.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                let d = gtk::FileDialog::new();
                d.set_title(tr("Import traces (Kalango JSONL or Langfuse)"));
                let me2 = me.clone();
                d.open(Some(&me.ctx.window), gio::Cancellable::NONE, move |r| {
                    if let Ok(Some(p)) = r.map(|f| f.path()) {
                        let dir = me2.ctx.data_dir.clone();
                        me2.run(move || actions::import(&dir, &p));
                    }
                });
            }
        });
        let w = Rc::downgrade(self);
        b.erase.connect_clicked(move |_| {
            if let Some(me) = w.upgrade() {
                me.confirm_erase();
            }
        });
    }

    /// Shows a page (`None`: Configurações; otherwise one of `pages()`) from its top.
    pub fn show(self: &Rc<Self>, page: Option<&str>) {
        self.stack
            .set_visible_child_name(page.and_then(page_key).unwrap_or("main"));
        self.root.vadjustment().set_value(0.0);
        self.refresh();
        self.check_token();
    }

    /// The page shown, as `pages()` names it.
    pub fn page(&self) -> Option<&'static str> {
        self.stack.visible_child_name().and_then(|k| page_key(&k))
    }

    fn report(&self, o: actions::Outcome) {
        match o {
            Ok(m) => self.ctx.toast(&m, Tone::Ok),
            Err(e) => self.ctx.toast(&e, Tone::Error),
        }
        self.ctx.send(Req::Overview);
        self.refresh();
    }

    fn run(self: &Rc<Self>, f: impl FnOnce() -> actions::Outcome + Send + 'static) {
        let me = self.clone();
        actions::spawn(f, move |o| me.report(o));
    }

    /// Exports or backs up into the chosen folder, offering to create the default one (0700) when it is missing.
    fn with_folder(self: &Rc<Self>, f: fn(PathBuf, PathBuf) -> actions::Outcome) {
        let folder = self.export_dir.borrow().clone();
        let dir = self.ctx.data_dir.clone();
        if folder.exists() {
            self.run(move || f(dir, folder));
            return;
        }
        let me = self.clone();
        dialog(
            &self.ctx,
            tr("Create the exports folder?"),
            &trf(
                "{path} does not exist yet. Create it only for you (0700: nobody else can read, list or write it)?",
                &[("path", tilde(&folder))],
            ),
            tr("Create and continue"),
            Kind::Primary,
            move || {
                let folder2 = folder.clone();
                let dir2 = dir.clone();
                me.run(move || {
                    actions::create_export_dir(&folder2)?;
                    f(dir2, folder2)
                });
            },
        );
    }

    fn confirm_erase(self: &Rc<Self>) {
        let me = self.clone();
        dialog(
            &self.ctx,
            tr("Erase every trace?"),
            &trf(
                "{n} traces, with their observations, scores and search index, are erased from this computer now. Traces used by a dataset or pinned stay. This cannot be undone.",
                &[("n", thousands(self.traces.get()))],
            ),
            tr("Erase everything"),
            Kind::Danger,
            move || {
                let dir = me.ctx.data_dir.clone();
                me.run(move || actions::erase_all(&dir));
            },
        );
    }

    /// Asks kalangod's vault whether the token is there (a capture reads its invented vault at once).
    fn check_token(self: &Rc<Self>) {
        if capturing() {
            self.show_token(&token_state());
            return;
        }
        self.show_token(&Token::Checking);
        let me = self.clone();
        background(token_state, move |t| me.show_token(&t));
    }

    fn show_token(&self, t: &Token) {
        let text = match t {
            Token::Checking => tr("Asking the system vault (kalangod)…").to_owned(),
            Token::Kept => tr("Kept in the system vault (kalangod). It never shows here nor reaches training.").to_owned(),
            Token::Absent => tr("None kept. It would go to the system vault (kalangod), never here nor to training.").to_owned(),
            Token::Unavailable => tr("Not available: there is no trusted kalangod on this computer (root-owned, in a system folder), so there is no vault for the token.").to_owned(),
            Token::Unknown(e) => trf(
                "The system vault (kalangod) could not be asked: {error}",
                &[("error", e.clone())],
            ),
        };
        self.token_text.set_text(&text);
        self.token_replace.set_label(if *t == Token::Absent {
            tr("Add…")
        } else {
            tr("Replace")
        });
        self.token_replace
            .set_sensitive(matches!(t, Token::Kept | Token::Absent));
        self.token_remove.set_sensitive(*t == Token::Kept);
    }

    /// The new token goes straight to kalangod's stdin; the entry is emptied and nothing keeps it here.
    fn ask_token(self: &Rc<Self>) {
        let d = super::dialog::Dialog::open(
            &self.ctx,
            tr("Hugging Face token"),
            tr("It goes straight to the system vault (kalangod): this window does not keep it or show it again, and training never sees it."),
            tr("Keep in the vault"),
            Kind::Primary,
        );
        let entry = gtk::PasswordEntry::new();
        entry.set_show_peek_icon(true);
        entry.add_css_class("input");
        d.append(&entry);
        d.yes.set_sensitive(false);
        let yes = d.yes.clone();
        entry.connect_changed(move |e| yes.set_sensitive(!e.text().trim().is_empty()));
        let (e2, me) = (entry.clone(), self.clone());
        d.on_yes(move |d| {
            let token = e2.text().trim().to_owned();
            e2.set_text("");
            d.close();
            me.show_token(&Token::Checking);
            let me2 = me.clone();
            background(
                move || vault(&["guardar", HF_TOKEN], Some(token)).map(|_| ()),
                move |r| {
                    match r {
                        Ok(()) => me2.ctx.toast(tr("Token kept in the system vault."), Tone::Ok),
                        Err(e) => me2.ctx.toast(&e, Tone::Error),
                    }
                    me2.check_token();
                },
            );
        });
        entry.grab_focus();
    }

    fn confirm_remove_token(self: &Rc<Self>) {
        let me = self.clone();
        dialog(
            &self.ctx,
            tr("Remove the Hugging Face token?"),
            tr("kalangod deletes it from the system vault. Downloads that need it stop until you add another."),
            tr("Remove"),
            Kind::Danger,
            move || {
                me.show_token(&Token::Checking);
                let me2 = me.clone();
                background(
                    || vault(&["apagar", HF_TOKEN], None).map(|_| ()),
                    move |r| {
                        if let Err(e) = r {
                            me2.ctx.toast(&e, Tone::Error);
                        }
                        me2.check_token();
                    },
                );
            },
        );
    }

    fn training(&self) -> TrainingPolicy {
        TrainingPolicy {
            vram_cap_percent: vram_percent(self.vram.value()),
            // what nothing applies yet stays as config.json has it
            ..Config::load(&self.ctx.data_dir).training
        }
    }

    fn save_later(self: &Rc<Self>) {
        if self.guard.get() {
            return;
        }
        let n = self.save_serial.get() + 1;
        self.save_serial.set(n);
        let w = Rc::downgrade(self);
        glib::timeout_add_local_once(std::time::Duration::from_millis(500), move || {
            let Some(me) = w.upgrade() else { return };
            if me.save_serial.get() != n {
                return;
            }
            let policy = RetentionPolicy {
                max_age_days: DAYS[(me.days.selected() as usize).min(DAYS.len() - 1)],
                max_bytes: CAPS[me.cap.get()],
            };
            let training = me.training();
            let dir = me.ctx.data_dir.clone();
            let me2 = me.clone();
            let back = Rc::downgrade(&me);
            // the settings are saved in the person's name: her password first (kept a few minutes); cancelled, the
            // controls go back to what config.json holds
            super::password::with_proof_or(
                &me.ctx,
                tr("The settings are saved in your name."),
                move |p| {
                    me2.run(move || actions::save_settings(&dir, policy, training, &p));
                },
                move || {
                    if let Some(me) = back.upgrade() {
                        me.refresh();
                    }
                },
            );
        });
    }

    fn show_cap(&self) {
        let (used, cap) = (self.used_bytes.get(), CAPS[self.cap.get()]);
        self.cap_label.set_text(&quota_text(used, cap));
        self.quota_used.set(quota_share(used, cap));
        self.quota_bar.queue_draw();
    }

    /// The disk limits to choose from.
    fn limits_menu(self: &Rc<Self>) -> gtk::Popover {
        let pop = gtk::Popover::new();
        let col = vbox(2);
        for (i, cap) in CAPS.iter().enumerate() {
            let b = gtk::Button::with_label(&cap.map_or_else(|| tr("no cap").to_owned(), bytes));
            b.add_css_class("menuitem");
            let (me, p) = (Rc::downgrade(self), pop.clone());
            b.connect_clicked(move |_| {
                p.popdown();
                if let Some(me) = me.upgrade() {
                    if me.cap.replace(i) != i {
                        me.show_cap();
                        me.save_later();
                    }
                }
            });
            col.append(&b);
        }
        pop.set_child(Some(&super::exact_text::ExactText::new(&col)));
        pop
    }

    fn show_vram(&self) {
        self.vram_label.set_text(&trf(
            "{n} % of the free memory",
            &[("n", vram_percent(self.vram.value()).to_string())],
        ));
    }

    /// Re-reads `config.json` and the folders (on showing the page and after every change).
    pub fn refresh(&self) {
        let c = Config::load(&self.ctx.data_dir);
        let unreadable = Config::unreadable(&self.ctx.data_dir);
        self.unreadable.root.set_visible(unreadable);
        if unreadable {
            self.unreadable.text.set_text(&trf(
                "Kalango Train is using the defaults, with new candidates and downloads off, and erases nothing by age or size. When you save, the old file is kept as {name}.",
                &[("name", Config::kept_name(&self.ctx.data_dir))],
            ));
        }
        self.guard.set(true);
        let di = DAYS
            .iter()
            .position(|d| *d >= c.retention.max_age_days)
            .unwrap_or(DAYS.len() - 1);
        self.days.set_selected(di as u32);
        let ci = CAPS
            .iter()
            .position(|x| match (x, c.retention.max_bytes) {
                (Some(a), Some(b)) => *a >= b,
                (None, None) => true,
                _ => false,
            })
            .unwrap_or(CAPS.len() - 1);
        self.cap.set(ci);
        self.show_cap();
        let t = &c.training;
        let ii = IDLE
            .iter()
            .position(|m| *m >= t.idle_minutes)
            .unwrap_or(IDLE.len() - 1);
        self.idle.set_selected(ii as u32);
        self.power.set_selected(if t.only_on_ac { 0 } else { 1 });
        self.vram
            .set_value(f64::from(t.vram_cap_percent.clamp(10, 100) / 5));
        self.guard.set(false);
        self.show_cap();
        self.show_vram();
        let odd_days = DAYS[di] != c.retention.max_age_days;
        self.days_note.set_visible(odd_days);
        if odd_days {
            self.days_note.set_text(&trf(
                "config.json says {n} days; the list shows the nearest choice.",
                &[("n", c.retention.max_age_days.to_string())],
            ));
        }
        self.refresh_folder();
    }

    fn refresh_folder(&self) {
        let p = self.export_dir.borrow().clone();
        self.export_dir_label.set_text(&tilde(&p));
        let state = if !p.exists() {
            tr("does not exist yet: it is created only for you (0700) on the first export")
                .to_owned()
        } else {
            match train_store::paths::check_output_parent(&p.join("x")) {
                Ok(()) => {
                    use std::os::unix::fs::PermissionsExt;
                    let mode = std::fs::metadata(&p)
                        .map(|m| m.permissions().mode() & 0o777)
                        .unwrap_or(0);
                    trf(
                        "yours, without group or other write ({mode})",
                        &[("mode", format!("{mode:o}"))],
                    )
                }
                Err(e) => e.to_string(),
            }
        };
        self.export_dir_state.set_text(&state);
    }

    pub fn set_status(&self, s: &Status) {
        let (text, tone) = match (&s.state, s.paused) {
            (DaemonState::Running, false) => (tr("running, keeping traces"), "ok-fg"),
            (DaemonState::Running, true) => (tr("running, paused"), "warn-fg"),
            (DaemonState::Stopped, _) => (tr("stopped"), "error-fg"),
            (DaemonState::NoSocketPath, _) => (tr("unavailable (no XDG_RUNTIME_DIR)"), "error-fg"),
        };
        self.receiver_state.set_text(text);
        for c in ["ok-fg", "warn-fg", "error-fg"] {
            self.receiver_state.remove_css_class(c);
        }
        self.receiver_state.add_css_class(tone);
        self.socket_label.set_text(&s.socket.as_deref().map(shown_socket).unwrap_or_else(|| "—".into()));
        self.start
            .set_visible(s.state == DaemonState::Stopped && !crate::daemon::running_as_root());
        if self.record.is_active() == s.paused {
            self.record_guard.set(true);
            self.record.set_active(!s.paused);
            self.record.set_state(!s.paused);
            self.record_guard.set(false);
        }
    }

    pub fn set_data(&self, d: &Answer<Overview>) {
        let Ok(d) = d else {
            self.privacy_mix.set_text(tr("Nothing collected yet."));
            self.used.set_text(tr("No database yet."));
            self.erase_count.set_text(tr("Nothing to erase."));
            self.traces.set(0);
            self.used_bytes.set(None);
            self.show_cap();
            return;
        };
        let m = &d.privacy_7d;
        self.privacy_mix.set_text(&trf(
            "Last 7 days: {c} traces with full content, {m} metadata only, {n} structure only.",
            &[
                ("c", thousands(m.content)),
                ("m", thousands(m.metadata)),
                ("n", thousands(m.none)),
            ],
        ));
        self.used.set_text(&trf(
            "In use: {used} ({disk} on disk) · {n} traces",
            &[
                ("used", bytes(d.used_bytes)),
                ("disk", bytes(d.file_bytes)),
                ("n", thousands(d.totals.traces)),
            ],
        ));
        self.used_bytes.set(Some(d.used_bytes));
        self.show_cap();
        self.traces.set(d.totals.traces);
        self.erase_count.set_text(&trf(
            "Now: {n} traces, {o} observations.",
            &[
                ("n", thousands(d.totals.traces)),
                ("o", thousands(d.totals.observations)),
            ],
        ));
    }

    /// The cards are a flow (as many per line as fit). The narrow page fills its line with them and, as the design
    /// draws it, keeps the scrollbar's 14 px lane free at the right.
    pub fn apply_layout(&self, l: Layout) {
        (self.environment.relayout)();
        let narrow = l == Layout::Narrow;
        for f in [&self.flow, &self.more_flow] {
            f.set_mode((!narrow).then_some(460), 300);
            f.root.set_margin_end(if narrow { 14 } else { 0 });
        }
    }
}

/// A confirmation dialog in the Design System's style: title, text, Cancel and the action.
pub fn dialog(
    ctx: &Rc<Ctx>,
    title: &str,
    text: &str,
    action: &str,
    kind: Kind,
    on_yes: impl Fn() + 'static,
) {
    super::dialog::confirm(ctx, title, text, &[], action, kind, on_yes);
}

#[cfg(test)]
mod tests {
    use super::{quota_share, trusted, vram_percent, GB, VRAM_STEPS};

    /// kalangod gets the token only from a root-owned binary in a root-owned folder that nobody else can write.
    #[test]
    fn the_quota_bar_shows_use_over_limit() {
        assert_eq!(quota_share(Some(40 * GB), Some(80 * GB)), 0.5);
        assert_eq!(quota_share(Some(90 * GB), Some(80 * GB)), 1.0);
        assert_eq!(quota_share(Some(GB), None), 0.0);
        assert_eq!(quota_share(None, Some(80 * GB)), 0.0);
    }

    /// The knob sits where the number says, and the ceiling stays between 10 % and 100 %.
    #[test]
    fn the_vram_bar_is_the_whole_free_memory() {
        assert_eq!(vram_percent(18.0), 90);
        assert_eq!(18.0 / VRAM_STEPS, 0.9);
        assert_eq!(vram_percent(0.0), 10);
        assert_eq!(vram_percent(VRAM_STEPS), 100);
    }

    #[test]
    fn kalangod_must_be_root_owned_and_not_writable_by_others() {
        assert!(trusted(0, 0o100755));
        assert!(trusted(0, 0o040755));
        assert!(trusted(0, 0o100500));
        assert!(!trusted(1000, 0o100755), "owned by the person");
        assert!(!trusted(0, 0o100775), "group-writable");
        assert!(!trusted(0, 0o100757), "writable by others");
        assert!(!trusted(0, 0o041777), "a sticky /tmp-like folder");
    }
}
