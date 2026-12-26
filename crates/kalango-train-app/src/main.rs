//! Kalango Train's window: the trace explorer, the overview of collection and its settings, over the store the
//! `kalango-train daemon` writes (`$XDG_DATA_HOME/kalango/train`, read-only from here).
//!
//! `kalango-train-app [--data-dir <pasta>]`. For development and the screenshots: `KALANGO_TRAIN_TAMANHO=1640x930`
//! (window size), `KALANGO_TRAIN_PAGINA=rastros|ajustes|sessoes|geracoes|pontuacoes|rastro:<id>|busca:<texto>` (first
//! page), `KALANGO_TRAIN_TEMA=claro|escuro`, `KALANGO_TRAIN_BIN` (the `kalango-train` to start as the receiver),
//! `KALANGO_TRAIN_DEBUG_WIDTH=1` (prints the widgets whose minimum width would not fit a narrow window).

mod actions;
mod approval;
mod capture;
mod compose;
mod cycle;
mod daemon;
mod data;
mod evals;
mod i18n;
#[rustfmt::skip]
mod icon_data;
mod jobs;
mod monitor;
mod compare;
mod export;
mod lab;
mod places;
mod plain;
mod remote;
mod setup;
mod timeline;
mod queue;
mod rewards;
mod motion;
mod pixel;
#[cfg(test)]
mod sample;
mod style;
mod ui;
mod vm;
mod vm_curation;
mod vm_future;
mod worker;

#[cfg(test)]
mod tests;

use gtk::prelude::*;
use std::path::PathBuf;

fn main() -> gtk::glib::ExitCode {
    train_ingest::daemon::panics_without_text();
    let mut args = std::env::args().skip(1);
    let mut data_dir: Option<PathBuf> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--data-dir" => data_dir = args.next().map(PathBuf::from),
            "--comparar" => {
                let (Some(c), Some(g), Some(m)) = (args.next(), args.next(), args.next()) else {
                    eprintln!("kalango-train-app: --comparar <captura.png> <ouro.png> <mapa.png> [x,y,w,h ...]");
                    return gtk::glib::ExitCode::FAILURE;
                };
                // the rest are rectangles of the golden to ignore (no data in the app for them)
                let masks: Vec<(usize, usize, usize, usize)> = args
                    .by_ref()
                    .filter_map(|r| {
                        let v: Vec<usize> = r.split(',').filter_map(|n| n.parse().ok()).collect();
                        (v.len() == 4).then(|| (v[0], v[1], v[2], v[3]))
                    })
                    .collect();
                return match pixel::cli(c.as_ref(), g.as_ref(), m.as_ref(), &masks) {
                    Ok(()) => gtk::glib::ExitCode::SUCCESS,
                    Err(e) => {
                        eprintln!("kalango-train-app: {e}");
                        gtk::glib::ExitCode::FAILURE
                    }
                };
            }
            "--help" | "-h" => {
                println!("kalango-train-app [--data-dir <pasta>]");
                return gtk::glib::ExitCode::SUCCESS;
            }
            other => {
                eprintln!("kalango-train-app: argumento desconhecido: {other}");
                return gtk::glib::ExitCode::FAILURE;
            }
        }
    }
    let Some(data_dir) = data_dir.or_else(train_store::paths::default_data_dir) else {
        eprintln!("kalango-train-app: defina XDG_DATA_HOME ou HOME, ou use --data-dir");
        return gtk::glib::ExitCode::FAILURE;
    };
    let app = gtk::Application::builder()
        .application_id("os.kalango.Train")
        .flags(gtk::gio::ApplicationFlags::NON_UNIQUE)
        .build();
    app.connect_activate(move |app| ui::build(app, data_dir.clone()));
    // our own arguments were read above; GTK gets none
    app.run_with_args::<&str>(&[])
}
