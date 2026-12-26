//! One dataset (Conjuntos → a dataset), as the design's "Conjuntos · Contaminação": the list of datasets, the open
//! one in its own panel (name, versions, kind and version chips, "Selar divisão"; tabs Itens, Divisões,
//! Contaminação, Versões, Execuções) and, in a wide window, its versions and the runs that used it in a side panel.
//! Data comes from the worker (`Req::DatasetDetail`); "Seal the split" and "Export for training" run in `actions`,
//! each with its own connection.

use std::rc::Rc;

use gtk::prelude::*;

use super::super::dialog::{self, Dialog};
use super::super::settings;
use super::super::traces::{plain_list, scrolled};
use super::super::widgets::{self, button, chip, hbox, label, segmented, vbox, wrapping, Banner, Kind, Packed};
use super::super::Layout;
use super::{top, Data};
use crate::data::{ContaminatedItem, DatasetDetail, DatasetRow, SampleItem};
use crate::i18n::{tr, trf};
use crate::vm::{decimal, split_name, thousands, Chip, Tone};
use crate::vm_curation as vmc;
use crate::worker::{Answer, ReadError, Req};

/// The detail's tabs, in the design's order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Tab {
    Items,
    Splits,
    #[default]
    Contamination,
    Versions,
    Runs,
}

impl Tab {
    const ALL: [Tab; 5] = [Tab::Items, Tab::Splits, Tab::Contamination, Tab::Versions, Tab::Runs];
    fn name(self) -> &'static str {
        match self {
            Tab::Items => tr("Items"),
            Tab::Splits => tr("Splits"),
            Tab::Contamination => tr("Contamination"),
            Tab::Versions => tr("Versions"),
            Tab::Runs => tr("Runs"),
        }
    }
}

/// Which items the sample table shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Sample {
    #[default]
    Approved,
    Pending,
    Contaminated,
}

impl Sample {
    const ALL: [Sample; 3] = [Sample::Approved, Sample::Pending, Sample::Contaminated];
    fn name(self) -> &'static str {
        match self {
            Sample::Approved => tr("Approved"),
            Sample::Pending => tr("Pending"),
            Sample::Contaminated => tr("Contaminated"),
        }
    }
}

/// Rows the contamination tab's sample shows (the Itens tab shows all the sample the worker read).
const SAMPLE_ROWS: usize = 4;

/// A column of a table: its header and its width (`None`: it takes what is left).
type Col = (&'static str, Option<i32>);

impl Data {
    /// The datasets, each with its chip ("37 pend.", "em dia", "selado") and "SFT · chamada de ferramenta · 1 840
    /// itens · v3" under its name.
    pub(super) fn dataset_list(self: &Rc<Self>, datasets: &[DatasetRow], sel: Option<usize>) -> gtk::Widget {
        let list = plain_list();
        for d in datasets {
            let l = vmc::dataset_line(d);
            let col = vbox(2);
            col.add_css_class("ds-item");
            let head = hbox(6);
            let t = widgets::ellipsized(&l.title, &["ds-name"]);
            t.set_hexpand(true);
            head.append(&t);
            for c in &l.chips {
                let c = chip(c);
                c.set_valign(gtk::Align::Center);
                head.append(&c);
            }
            col.append(&head);
            col.append(&widgets::ellipsized(&l.note, &["ds-note"]));
            let r = gtk::ListBoxRow::new();
            r.set_child(Some(&col));
            list.append(&r);
        }
        if let Some(r) = sel.and_then(|i| list.row_at_index(i as i32)) {
            list.select_row(Some(&r));
        }
        let me = Rc::downgrade(self);
        let names: Vec<String> = datasets.iter().map(|d| d.name.clone()).collect();
        list.connect_row_activated(move |_, r| {
            if let Some(d) = me.upgrade() {
                let name = names.get(r.index() as usize).cloned();
                if *d.selected.borrow() != name {
                    *d.selected.borrow_mut() = name;
                    d.sample_row.set(0);
                    d.render();
                }
            }
        });
        scrolled(&list).upcast()
    }

    /// The open dataset's panel and, for a wide window, the panel of its versions.
    pub(super) fn dataset_detail(self: &Rc<Self>, d: &DatasetRow) -> (gtk::Box, gtk::Box) {
        if self.detail_asked.borrow().as_deref() != Some(d.name.as_str()) {
            *self.detail_asked.borrow_mut() = Some(d.name.clone());
            self.ctx.send(Req::DatasetDetail { name: d.name.clone() });
        }
        let answer: Option<Answer<DatasetDetail>> = self
            .detail
            .borrow()
            .as_ref()
            .filter(|(n, _)| n == &d.name)
            .map(|(_, a)| a.clone());
        let ok = match &answer {
            Some(Ok(x)) => Some(x),
            _ => None,
        };
        let narrow = self.ctx.layout.get() == Layout::Narrow;

        let (p, head) = bare_panel();
        let name = label(&d.name, &["panel-title"]);
        name.set_valign(gtk::Align::Center);
        head.append(&name);
        let sub = wrapping(
            &ok.map(|x| {
                let mut ns: Vec<i64> = x.versions.iter().map(|v| v.n).collect();
                ns.sort_unstable();
                vmc::versions_summary(&ns, x.version, x.created_ns)
            })
            .unwrap_or_default(),
            &["t12", "muted"],
        );
        sub.set_valign(gtk::Align::Center);
        head.append(&sub);
        let held = vmc::withheld_chip(d.withheld);
        if let Some(c) = held.as_ref().filter(|_| !narrow) {
            head.append(&chip(c));
        }
        head.append(&chip(&Chip::new(vmc::kind_label(&d.kind), Tone::Info)));
        head.append(&chip(&Chip::new(format!("v{}", d.version), Tone::Neutral)));
        if d.sealed {
            head.append(&chip(&Chip::new(tr("sealed"), Tone::Info).icon("lock")));
        }
        if let Some(x) = ok {
            if !x.sealed && x.approved > 0 {
                head.append(&self.seal_button(x));
            }
        }

        let tabs = hbox(2);
        tabs.set_halign(gtk::Align::Start);
        tabs.set_margin_top(8);
        tabs.set_margin_start(12);
        tabs.set_margin_end(11);
        let mut first: Option<gtk::ToggleButton> = None;
        for t in Tab::ALL {
            let b = gtk::ToggleButton::with_label(t.name());
            b.add_css_class("ds-tab");
            b.set_group(first.as_ref());
            b.set_active(t == self.detail_tab.get());
            b.set_widget_name(&format!("dataset-tab-{t:?}").to_lowercase());
            let me = Rc::downgrade(self);
            b.connect_toggled(move |b| {
                if let Some(d) = me.upgrade() {
                    if b.is_active() && d.detail_tab.get() != t {
                        d.detail_tab.set(t);
                        d.render();
                    }
                }
            });
            tabs.append(&b);
            first.get_or_insert(b);
        }
        p.append(&tabs);

        let content = vbox(12);
        content.set_margin_top(20);
        content.set_margin_start(12);
        content.set_margin_end(12);
        content.set_margin_bottom(12);
        let sw = scrolled(&content);
        p.append(&sw);
        if let Some(c) = held.as_ref().filter(|_| narrow) {
            content.append(&chip(c));
        }
        match &answer {
            None => content.append(&widgets::skeleton(4).0),
            Some(Err(ReadError::NoStore)) => {
                content.append(&wrapping(tr("There is no database yet: nothing was collected."), &["muted", "t12"]))
            }
            Some(Err(ReadError::Failed(m))) => {
                content.append(&top(widgets::empty_state("alert", tr("Could not read the dataset"), m, None), 22))
            }
            Some(Ok(x)) => match self.detail_tab.get() {
                Tab::Items => self.items_tab(&content, x, narrow),
                Tab::Splits => self.splits_tab(&content, x, narrow),
                Tab::Contamination => self.contamination_tab(&content, &sw, x, narrow),
                Tab::Versions => {
                    content.append(&versions_card(x));
                    content.append(&runs_card(x));
                    content.append(&self.delete_button(x));
                }
                Tab::Runs => content.append(&runs_card(x)),
            },
        }

        let (side, _, body) = super::super::traces::panel(tr("Versions"));
        body.set_margin_top(12);
        body.set_margin_start(12);
        body.set_margin_end(12);
        match ok {
            Some(x) => {
                body.append(&versions_card(x));
                body.append(&runs_card(x));
            }
            None => body.append(&widgets::skeleton(2).0),
        }
        (p, side)
    }

    /// "Selar divisão": every approved item gets its split and the evaluation part is frozen, after the person says so.
    fn seal_button(self: &Rc<Self>, x: &DatasetDetail) -> gtk::Button {
        let seal = button(tr("Seal the split"), Kind::Secondary);
        seal.set_widget_name("dataset-seal");
        let me = Rc::downgrade(self);
        let (unsplit, id) = (x.splits[3], x.version_id);
        seal.connect_clicked(move |_| {
            let Some(d) = me.upgrade() else { return };
            let text = if unsplit > 0 {
                trf(
                    "{n} approved items have no split yet: each conversation gets one by a stable hash, so it never falls on two sides. The evaluation part is then copied to a sealed dataset. Sealed items cannot change, and training never uses anything that repeats them.",
                    &[("n", thousands(unsplit))],
                )
            } else {
                tr("The evaluation part is copied to a sealed dataset. Sealed items cannot change, and training never uses anything that repeats them.").to_owned()
            };
            let d2 = d.clone();
            settings::dialog(&d.ctx, tr("Seal the split?"), &text, tr("Seal"), Kind::Primary, move || {
                let dir = d2.ctx.data_dir.clone();
                let d3 = d2.clone();
                crate::actions::spawn(move || crate::actions::seal_split(&dir, id), move |o| d3.after_action(o, None));
            });
        });
        seal
    }

    /// "Excluir conjunto": after typing its name. A frozen evaluation cannot be deleted, and says so.
    fn delete_button(self: &Rc<Self>, x: &DatasetDetail) -> gtk::Button {
        let b = button(tr("Delete dataset…"), Kind::Flat);
        b.set_widget_name("dataset-delete");
        b.set_halign(gtk::Align::Start);
        if x.sealed || x.versions.iter().any(|v| v.sealed) {
            b.set_sensitive(false);
            b.set_tooltip_text(Some(tr("A frozen evaluation is not deleted: the models were measured with it.")));
            return b;
        }
        let me = Rc::downgrade(self);
        let (name, runs) = (x.name.clone(), x.runs.len() as i64);
        let (all, items, waiting, rejected) = (x.all_items, x.approved, x.pending, x.rejected);
        b.connect_clicked(move |_| {
            let Some(d) = me.upgrade() else { return };
            let g = Dialog::open(
                &d.ctx,
                &trf("Delete the dataset “{name}”?", &[("name", name.clone())]),
                &trf(
                    "All {all} items go, in every version: in the current one, {items} approved, {waiting} waiting and {rejected} rejected, with your edits and reasons. {runs} training runs are linked to it. A model trained with it goes on working; only the proof of where it came from is lost.",
                    &[
                        ("all", thousands(all)),
                        ("items", thousands(items)),
                        ("waiting", thousands(waiting)),
                        ("rejected", thousands(rejected)),
                        ("runs", thousands(runs)),
                    ],
                ),
                tr("Delete dataset"),
                Kind::Danger,
            );
            let typed = dialog::entry("");
            typed.set_widget_name("dataset-delete-name");
            g.append(&dialog::field(tr("Type the name to confirm"), &typed));
            g.yes.set_widget_name("dataset-delete-yes");
            g.yes.set_sensitive(false);
            let (yes, wanted) = (g.yes.downgrade(), name.clone());
            typed.connect_changed(move |e| {
                if let Some(y) = yes.upgrade() {
                    y.set_sensitive(e.text() == wanted.as_str());
                }
            });
            typed.grab_focus();
            let name = name.clone();
            g.on_yes(move |g| {
                g.close();
                *d.selected.borrow_mut() = None;
                let (dir, name, d2) = (d.ctx.data_dir.clone(), name.clone(), d.clone());
                crate::actions::spawn(move || crate::approval::delete_dataset(&dir, &name), move |o| d2.after_action(o, None));
            });
        });
        b
    }

    /// "Exportar para treino": the training and validation files, approved items only and never the contaminated ones.
    fn export_button(self: &Rc<Self>, x: &DatasetDetail) -> gtk::Button {
        let trainable = x.splits[0] > 0;
        let export = button(tr("Export for training"), Kind::Secondary);
        export.set_widget_name("dataset-export");
        export.set_halign(gtk::Align::Start);
        export.set_sensitive(trainable);
        export.set_tooltip_text(Some(if trainable {
            tr("Writes the training and validation files (approved items only, without the contaminated ones) to the export folder.")
        } else {
            tr("Seal the split first: no approved item is in the training split yet.")
        }));
        let me = Rc::downgrade(self);
        let (name, kind, id, n) = (x.name.clone(), x.kind.clone(), x.version_id, x.version);
        export.connect_clicked(move |b| {
            if let Some(d) = me.upgrade() {
                b.set_sensitive(false);
                let dir = d.ctx.data_dir.clone();
                let (name, kind) = (name.clone(), kind.clone());
                let d2 = d.clone();
                let b2 = b.clone();
                crate::actions::spawn(
                    move || crate::actions::export_dataset(&dir, id, &name, &kind, n),
                    move |o| d2.after_action(o, Some(&b2)),
                );
            }
        });
        export
    }

    fn items_tab(self: &Rc<Self>, content: &gtk::Box, x: &DatasetDetail, narrow: bool) {
        content.append(&metrics(x, narrow));
        content.append(&self.sample_card(x, usize::MAX, narrow));
    }

    fn splits_tab(self: &Rc<Self>, content: &gtk::Box, x: &DatasetDetail, narrow: bool) {
        content.append(&split_card(x, narrow));
        if x.splits[3] > 0 {
            content.append(&wrapping(
                &trf("{n} approved items have no split yet. Sealing the split gives each one.", &[("n", thousands(x.splits[3]))]),
                &["muted", "t12"],
            ));
        }
        if !x.sealed && x.approved > 0 {
            content.append(&self.export_button(x));
        }
    }

    /// The design's "Conjuntos · Contaminação": the report's banner, the counts, the curation filters beside the
    /// splits, a sample of the items and the items left out of training.
    fn contamination_tab(self: &Rc<Self>, content: &gtk::Box, sw: &gtk::ScrolledWindow, x: &DatasetDetail, narrow: bool) {
        if x.sealed {
            content.append(&top(
                widgets::empty_state(
                    "lock",
                    tr("This is a frozen evaluation"),
                    tr("Training never uses these items, nor anything that repeats them."),
                    None,
                ),
                22,
            ));
            return;
        }
        if x.frozen_withheld > 0 {
            let b = Banner::new(
                Tone::Warn,
                "lock",
                tr("The frozen evaluation is not complete"),
                &trf(
                    "{n} of its items came from turns that had a secret and left: {left} remain. Freeze a new one to have it whole.",
                    &[("n", thousands(x.frozen_withheld)), ("left", thousands(x.frozen))],
                ),
            );
            content.append(&b.root);
        }
        let n = x.contaminated.len() as i64;
        let left_out = (n > 0).then(|| self.contaminated_card(x, narrow));
        if x.frozen == 0 && x.frozen_withheld == 0 {
            let b = Banner::new(
                Tone::Info,
                "shield",
                tr("No frozen evaluation yet"),
                tr("Seal the split to freeze its evaluation part. From then on every approved item is checked against it before training."),
            );
            content.append(&b.root);
        } else if n > 0 {
            let b = Banner::new(
                Tone::Error,
                "alert",
                &trf("Contamination found: {n} items", &[("n", thousands(n))]),
                &trf(
                    "{n} items of the training repeat 13-word stretches of the frozen evaluation. They left the training and are listed below. The report runs again before every training consent.",
                    &[("n", thousands(n))],
                ),
            );
            b.root.add_css_class("contamination-banner");
            let see = button(&trf("See the {n} items", &[("n", thousands(n))]), Kind::Secondary);
            // scrolls to the list of the items left out (weak references: the page is rebuilt on every answer)
            let (sw_w, card_w) = (sw.downgrade(), left_out.as_ref().map(|c| c.downgrade()));
            see.connect_clicked(move |_| {
                let (Some(sw), Some(card)) = (sw_w.upgrade(), card_w.as_ref().and_then(|c| c.upgrade())) else { return };
                let Some(view) = sw.child() else { return };
                if let Some(p) = card.compute_point(&view, &gtk::graphene::Point::new(0.0, 0.0)) {
                    let adj = sw.vadjustment();
                    adj.set_value(adj.value() + f64::from(p.y()));
                }
            });
            b.actions.append(&see);
            content.append(&b.root);
        } else if x.frozen > 0 {
            // with nothing left to compare against, there is no good news to give
            let b = Banner::new(
                Tone::Ok,
                "check",
                tr("No contamination"),
                &trf(
                    "Nothing in the training split repeats the {n} items of the frozen evaluation.",
                    &[("n", thousands(x.frozen))],
                ),
            );
            content.append(&b.root);
        }
        content.append(&metrics(x, narrow));
        let pair = if narrow {
            vbox(10)
        } else {
            let h = hbox(10);
            h.set_homogeneous(true);
            h
        };
        pair.append(&self.filters_card(x));
        pair.append(&split_card(x, narrow));
        content.append(&pair);
        content.append(&self.sample_card(x, SAMPLE_ROWS, narrow));
        if let Some(c) = left_out {
            content.append(&c);
        }
    }

    /// "Filtros da curadoria": the collection rules this dataset's candidates went through (the same as Regras de
    /// coleta; changed there).
    fn filters_card(&self, x: &DatasetDetail) -> gtk::Box {
        let rules = self.rules.borrow().clone().unwrap_or_default();
        let c = vbox(0);
        c.add_css_class("card");
        c.set_valign(gtk::Align::Start);
        c.add_css_class("filters");
        c.append(&label(tr("Curation filters"), &["card-title"]));
        let chips = hbox(6);
        chips.set_margin_top(10);
        chips.append(&chip(&if rules.include.external {
            Chip::new(tr("Outside content"), Tone::Error)
        } else {
            Chip::new(tr("Local"), Tone::Ok)
        }));
        if rules.candidates.approved_tool_calls {
            chips.append(&chip(&Chip::new(tr("no undo"), Tone::Neutral)));
        }
        chips.append(&chip(&Chip::new(format!("Q ≥ {}", decimal(rules.thresholds.quality, 2)), Tone::Neutral)));
        chips.append(&chip(&Chip::new(vmc::kind_filter(&x.kind), Tone::Neutral)));
        c.append(&chips);
        for (i, (title, v)) in [
            (tr("Duplicate threshold (similarity)"), rules.thresholds.duplicate),
            (tr("Minimum quality"), rules.thresholds.quality),
        ]
        .into_iter()
        .enumerate()
        {
            let row = hbox(8);
            row.set_margin_top(if i == 0 { 9 } else { 2 });
            let t = label(title, &["t12"]);
            t.set_hexpand(true);
            row.append(&t);
            let value = label(&decimal(v, 2), &["medium", "t12"]);
            row.append(&value);
            if i == 1 {
                // the design's second line already sits where GTK puts it
                t.add_css_class("as-set");
                value.add_css_class("as-set");
            }
            c.append(&row);
            // the rule as it is saved: changed in Regras de coleta, never here
            let s = widgets::scale(1.0, 0.01);
            s.set_value(v);
            s.set_draw_value(false);
            s.set_can_target(false);
            s.set_focusable(false);
            s.set_hexpand(true);
            // as drawn: the first track starts 10 px under its label's text, the second knob 7 px under its own
            s.set_margin_top(if i == 0 { 1 } else { 0 });
            c.append(&s);
        }
        let note = wrapping(tr("Quality only orders the queue. It approves nothing."), &["t11", "dim"]);
        // 10 px under the last slider, as drawn (the note's 13 px line box, style.rs ".wrap.t11")
        note.set_margin_top(2);
        c.append(&note);
        c
    }

    /// "Itens (amostra)": approved, pending or contaminated items, `rows` at most, as a table.
    fn sample_card(self: &Rc<Self>, x: &DatasetDetail, rows: usize, narrow: bool) -> gtk::Box {
        let c = vbox(8);
        c.add_css_class("card");
        let head = hbox(8);
        let title = label(tr("Items (sample)"), &["card-title"]);
        title.set_valign(gtk::Align::Center);
        title.set_hexpand(true);
        head.append(&title);
        let names: Vec<&str> = Sample::ALL.iter().map(|s| s.name()).collect();
        let me = Rc::downgrade(self);
        let (seg, buttons) = segmented(&names, move |i| {
            if let Some(d) = me.upgrade() {
                if d.sample_filter.get() != Sample::ALL[i] {
                    d.sample_filter.set(Sample::ALL[i]);
                    d.sample_row.set(0);
                    d.render();
                }
            }
        });
        seg.set_homogeneous(true);
        // 300 px as in the design: the buttons' side padding is tighter than the other segmented controls', or
        // "Contaminados" would widen the control (and a 480 px window)
        seg.add_css_class("sample-filter");
        seg.set_size_request(300, -1);
        seg.set_halign(gtk::Align::End);
        let on = Sample::ALL.iter().position(|s| *s == self.sample_filter.get()).unwrap_or(0);
        buttons[on].set_active(true);
        head.append(&seg);
        c.append(&head);

        let filter = self.sample_filter.get();
        if filter == Sample::Contaminated {
            c.append(&self.contaminated_table(&x.contaminated, rows, narrow, false));
            return c;
        }
        let items: &[SampleItem] = if filter == Sample::Approved { &x.sample } else { &x.pending_sample };
        if items.is_empty() {
            c.append(&wrapping(
                if filter == Sample::Approved {
                    tr("No item yet: approve the first ones in the approval queue.")
                } else {
                    tr("Nothing waiting for your review.")
                },
                &["muted", "t12"],
            ));
            return c;
        }
        let cols: Vec<Col> = if narrow {
            vec![(tr("Item"), None), (tr("Data"), Some(90)), ("Q", Some(36))]
        } else {
            vec![
                (tr("Item"), None),
                (tr("Personal data"), Some(130)),
                (tr("Duplicate"), Some(80)),
                ("Q", Some(40)),
                (tr("Split"), Some(70)),
            ]
        };
        let body: Vec<Vec<gtk::Widget>> = items
            .iter()
            .take(rows)
            .map(|i| {
                let mut cells: Vec<gtk::Widget> = vec![cell_text(&i.title).upcast(), marker_cell(i).upcast()];
                if !narrow {
                    let dup = i.similar.map_or_else(|| "—".to_owned(), |s| trf("similar {x}", &[("x", decimal(s, 2))]));
                    cells.push(cell_text(&dup).upcast());
                }
                cells.push(cell_text(&i.quality.map_or_else(|| "—".to_owned(), |q| decimal(q, 2))).upcast());
                if !narrow {
                    let split = match i.split.as_deref() {
                        Some("eval") => tr("evaluation").to_owned(),
                        Some(s) => split_name(s),
                        None => "—".to_owned(),
                    };
                    cells.push(cell_text(&split).upcast());
                }
                cells
            })
            .collect();
        let me = Rc::downgrade(self);
        c.append(&table(
            &cols,
            body,
            true,
            Some(self.sample_row.get()),
            Some(Box::new(move |i| {
                if let Some(d) = me.upgrade() {
                    d.sample_row.set(i);
                }
            })),
        ));
        c
    }

    /// "Itens fora do treino por contaminação" (red border).
    fn contaminated_card(&self, x: &DatasetDetail, narrow: bool) -> gtk::Box {
        let c = vbox(8);
        c.add_css_class("card");
        c.add_css_class("error");
        c.append(&label(tr("Items left out of training by contamination"), &["card-title"]));
        c.append(&self.contaminated_table(&x.contaminated, usize::MAX, narrow, true));
        c
    }

    fn contaminated_table(&self, items: &[ContaminatedItem], rows: usize, narrow: bool, against: bool) -> gtk::Widget {
        if items.is_empty() {
            return wrapping(tr("Nothing repeats the frozen evaluation."), &["muted", "t12"]).upcast();
        }
        let cols: Vec<Col> = if narrow || !against {
            vec![(tr("Item"), None), (tr("Overlap"), Some(110))]
        } else {
            vec![(tr("Item"), None), (tr("Overlap"), Some(110)), (tr("Against"), Some(140))]
        };
        let body: Vec<Vec<gtk::Widget>> = items
            .iter()
            .take(rows)
            .map(|i| {
                // the chip sits in a holder as wide as the column (the chip keeps its own width)
                let overlap = hbox(0);
                overlap.append(&chip(&Chip::new(vmc::overlap_text(&i.reason, i.shared_grams), Tone::Error)));
                let mut cells: Vec<gtk::Widget> = vec![cell_text(&i.title).upcast(), overlap.upcast()];
                if cols.len() > 2 {
                    cells.push(cell_text(&vmc::against_text(i.against)).upcast());
                }
                cells
            })
            .collect();
        table(&cols, body, false, None, None).upcast()
    }
}

/// A panel with an empty header row (the caller fills it).
fn bare_panel() -> (gtk::Box, gtk::Box) {
    let p = vbox(0);
    p.add_css_class("panel");
    let header = hbox(8);
    header.add_css_class("panel-header");
    p.append(&header);
    (p, header)
}

/// The four counts: Aprovados, Pendentes, Duplicatas (exact + near) and Dados pessoais; fixed-width cards, as many
/// per line as fit.
fn metrics(x: &DatasetDetail, narrow: bool) -> gtk::Widget {
    let p = Packed::new(if narrow { 205 } else { 172 }, 10);
    let add = |title: &str, value: String, note: &str, tone: Option<Tone>| {
        let b = vbox(0);
        b.add_css_class("card");
        b.add_css_class("ds-metric");
        b.set_valign(gtk::Align::Start);
        b.append(&label(title, &["ds-metric-label"]));
        let v = label(&value, &["ds-metric-value"]);
        v.set_ellipsize(gtk::pango::EllipsizeMode::End);
        v.set_margin_top(2);
        if let Some(t) = tone {
            v.add_css_class(&format!("{}-fg", t.class()));
        }
        b.append(&v);
        if !note.is_empty() {
            let n = widgets::ellipsized(note, &["ds-metric-note"]);
            n.set_margin_top(2);
            b.append(&n);
        }
        p.add(&b);
    };
    add(tr("Approved"), thousands(x.approved), "", None);
    add(tr("Pending"), thousands(x.pending), tr("in the queue"), (x.pending > 0).then_some(Tone::Warn));
    add(
        tr("Duplicates"),
        format!("{} + {}", thousands(x.duplicates), thousands(x.near_duplicates)),
        tr("exact + near"),
        None,
    );
    add(tr("Personal data"), thousands(x.redactions), tr("replaced by markers"), (x.redactions > 0).then_some(Tone::Ok));
    p.root.upcast()
}

/// "Divisões": the approved items by split (a bar of fixed width, each part in proportion), its legend and how
/// the split is made.
fn split_card(x: &DatasetDetail, narrow: bool) -> gtk::Box {
    let c = vbox(0);
    c.add_css_class("card");
    c.set_valign(gtk::Align::Start);
    c.append(&label(tr("Splits"), &["card-title"]));
    let parts: Vec<(&str, String, i64)> = [
        ("train", split_name("train"), x.splits[0]),
        ("validation", split_name("validation"), x.splits[1]),
        ("eval", tr("evaluation").to_owned(), x.splits[2]),
        ("none", tr("without split").to_owned(), x.splits[3]),
    ]
    .into_iter()
    .filter(|(_, _, n)| *n > 0)
    .collect();
    let total: i64 = parts.iter().map(|(_, _, n)| n).sum();
    if total > 0 {
        let gap = 2;
        let width = if narrow { 190 } else { 260 };
        let free = width - gap * (parts.len() as i32 - 1);
        let bar = hbox(gap);
        bar.set_halign(gtk::Align::Start);
        bar.set_margin_top(10);
        let mut used = 0;
        for (i, (class, _, n)) in parts.iter().enumerate() {
            let px = if i + 1 == parts.len() {
                free - used
            } else {
                ((f64::from(free) * *n as f64 / total as f64).round() as i32).max(4)
            };
            used += px;
            let seg = hbox(0);
            seg.add_css_class("ds-bar");
            seg.add_css_class(class);
            seg.set_size_request(px.max(4), 14);
            bar.append(&seg);
        }
        c.append(&bar);
        let legend = hbox(8);
        legend.set_margin_top(10);
        for (class, name, n) in &parts {
            let dot = hbox(0);
            dot.add_css_class("ds-dot");
            dot.add_css_class(class);
            dot.set_size_request(8, 8);
            dot.set_valign(gtk::Align::Center);
            legend.append(&dot);
            legend.append(&label(&format!("{name} {}", thousands(*n)), &["t12"]));
        }
        c.append(&legend);
    } else {
        let none = label("—", &["t12"]);
        none.set_margin_top(10);
        c.append(&none);
    }
    let note = wrapping(tr("By a stable hash of the session: a conversation never stays on both sides."), &["t11", "dim"]);
    // 10 px under the legend, as drawn
    note.set_margin_top(10);
    c.append(&note);
    c
}

/// The versions, newest first: "v3 atual · 1 840 itens", "v2 1 520 · 21/11".
fn versions_card(x: &DatasetDetail) -> gtk::Box {
    let c = vbox(0);
    c.add_css_class("card");
    for (i, v) in x.versions.iter().enumerate() {
        let row = hbox(6);
        if i > 0 {
            row.set_margin_top(8);
        }
        let current = v.n == x.version;
        row.append(&chip(&Chip::new(format!("v{}", v.n), if current { Tone::Accent } else { Tone::Neutral })));
        let text = if current {
            trf("current · {n} items", &[("n", thousands(v.items))])
        } else {
            match v.date_ns {
                Some(t) => format!("{} · {}", thousands(v.items), vmc::day_month(t)),
                None => thousands(v.items),
            }
        };
        row.append(&label(&text, &["t12"]));
        if v.sealed {
            row.append(&chip(&Chip::new(tr("sealed"), Tone::Info).icon("lock")));
        }
        c.append(&row);
        if v.withheld > 0 {
            let gone = trf("Items removed for holding a secret: {n}", &[("n", thousands(v.withheld))]);
            let note = wrapping(&gone, &["t11", "dim"]);
            note.set_margin_top(3);
            c.append(&note);
        }
    }
    let note = wrapping(tr("Each version is an immutable picture. Trainings keep which version they used."), &["t11", "dim"]);
    note.set_margin_top(8);
    c.append(&note);
    c
}

/// "Execuções que usaram": the training runs that used this dataset, or that none did.
fn runs_card(x: &DatasetDetail) -> gtk::Box {
    let c = vbox(6);
    c.add_css_class("card");
    c.add_css_class("runs");
    c.append(&label(tr("Runs that used it"), &["card-title"]));
    if x.runs.is_empty() {
        c.append(&wrapping(tr("No training used this dataset yet."), &["t12", "text2"]));
    }
    for r in &x.runs {
        c.append(&widgets::ellipsized(
            &format!("{} · v{} · {}", r.name, r.version, vmc::day_month(r.ended_ns)),
            &["t12", "text2"],
        ));
    }
    c
}

/// A table: the header row on the sunken background, then one row per item (`zebra`: every other row on the
/// second surface), each cell as wide as its column.
fn table(
    cols: &[Col],
    rows: Vec<Vec<gtk::Widget>>,
    zebra: bool,
    selected: Option<usize>,
    on_pick: Option<Box<dyn Fn(usize)>>,
) -> gtk::Box {
    let t = vbox(0);
    let head = hbox(8);
    head.add_css_class("ds-thead");
    for (title, width) in cols {
        let l = cell_text(title);
        sized(&l, *width);
        head.append(&l);
    }
    t.append(&head);
    let list = plain_list();
    for (i, cells) in rows.into_iter().enumerate() {
        let r = hbox(8);
        r.add_css_class("ds-row");
        for (cell, (_, width)) in cells.into_iter().zip(cols) {
            sized(&cell, *width);
            cell.set_valign(gtk::Align::Center);
            r.append(&cell);
        }
        let row = gtk::ListBoxRow::new();
        row.set_child(Some(&r));
        if zebra && i % 2 == 0 {
            row.add_css_class("zebra");
        }
        list.append(&row);
    }
    match on_pick {
        Some(f) => {
            if let Some(r) = selected.and_then(|i| list.row_at_index(i as i32)) {
                list.select_row(Some(&r));
            }
            list.connect_row_selected(move |_, r| {
                if let Some(r) = r {
                    f(r.index() as usize);
                }
            });
        }
        None => list.set_selection_mode(gtk::SelectionMode::None),
    }
    t.append(&list);
    t
}

/// A cell's text: one line, cut with an ellipsis when it does not fit its column.
fn cell_text(text: &str) -> gtk::Label {
    let l = label(text, &["t12"]);
    l.set_ellipsize(gtk::pango::EllipsizeMode::End);
    l.set_max_width_chars(1);
    l
}

/// A fixed column is exactly its width; the free one takes the rest.
fn sized(w: &impl IsA<gtk::Widget>, width: Option<i32>) {
    match width {
        Some(px) => {
            w.set_size_request(px, -1);
            w.set_hexpand(false);
        }
        None => w.set_hexpand(true),
    }
}

/// The personal data of an item: a chip per kind of marker ("e-mail ×2", "CPF"), "limpo" when nothing was
/// replaced, "not cleaned yet" for a candidate.
fn marker_cell(i: &SampleItem) -> gtk::Box {
    let b = hbox(3);
    if i.status == "candidate" {
        b.append(&chip(&Chip::new(tr("not cleaned yet"), Tone::Neutral)));
    } else if i.markers.is_empty() {
        b.append(&chip(&Chip::new(tr("clean"), Tone::Ok)));
    } else {
        for (kind, n) in &i.markers {
            b.append(&chip(&vmc::marker_chip(kind, *n)));
        }
    }
    b
}
