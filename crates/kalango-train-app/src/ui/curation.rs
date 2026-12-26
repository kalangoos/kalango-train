//! Dados e curadoria: Conjuntos, Fila de aprovação, Regras de coleta, Consentimentos, Prompts and Contamination.
//!
//! The store feeds three of them with real rows (datasets and their items by status, the items waiting for review,
//! the prompt names the agent reported); the other three have no service behind them yet and say so, with what is
//! missing (`vm_curation::unavailable`), instead of drawing rows nobody wrote. The window reads the store read-only;
//! the queue's actions (generate candidates, approve, reject) run `train-curate` on a short-lived thread with their
//! own connection, and approving is always this person's click (`PersonApproval` with origin `Ui`).

mod detail;
mod queue;

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use gtk::prelude::*;

use super::traces::{panel, plain_list, scrolled};
use super::widgets::{self, button, chip, hbox, label, vbox, Kind};
use super::{Ctx, Layout};
use train_store::rules::CollectionRules;

use crate::data::Curation;
use crate::i18n::tr;
use crate::vm::{Chip, Tone};
use crate::vm_curation::{self as vmc, DataView, Line};
use crate::worker::{Answer, ReadError, Req};

/// Writes one switch of the collection rules into the draft.
type RuleSetter = Box<dyn Fn(&mut CollectionRules, bool)>;

pub struct Data {
    pub root: gtk::Box,
    ctx: Rc<Ctx>,
    stack: gtk::Stack,
    view: Cell<DataView>,
    /// One container per page, cleared and refilled on every answer.
    bodies: Vec<(DataView, gtk::Box)>,
    answer: RefCell<Option<Answer<Curation>>>,
    selected: RefCell<Option<String>>,
    /// The detail of the selected dataset (its name and the worker's answer), the name last asked for, and the tab.
    detail: RefCell<Option<(String, Answer<crate::data::DatasetDetail>)>>,
    detail_asked: RefCell<Option<String>>,
    detail_tab: Cell<detail::Tab>,
    /// Which items the detail's sample table shows, and the row picked in it.
    sample_filter: Cell<detail::Sample>,
    sample_row: Cell<usize>,
    /// The approval queue: its list, filter, open item and batch, and what the keys R, E and A press.
    queue: queue::State,
    queue_keys: RefCell<Option<queue::Keys>>,
    /// The rules as saved, and the person's unsaved edits of them.
    rules: RefCell<Option<CollectionRules>>,
    draft: RefCell<Option<CollectionRules>>,
    /// Prompts: the version open (name and version), whether the person picked it (a narrow window then shows it
    /// alone) and the comparison's mode (`true`: unified).
    prompt_sel: RefCell<Option<(String, Option<i64>)>>,
    prompt_picked: Cell<bool>,
    prompt_unified: Cell<bool>,
}

impl Data {
    pub fn new(ctx: Rc<Ctx>) -> Rc<Self> {
        // the panel pages sit 10 px from the toolbar and the window, as the design draws them; the pages with a
        // title get the page padding in `titled`
        let root = vbox(14);
        let stack = gtk::Stack::new();
        stack.set_vexpand(true);
        stack.set_hexpand(true);
        let mut bodies = Vec::new();
        for v in DataView::ALL {
            let body = vbox(0);
            body.set_vexpand(true);
            body.append(&widgets::skeleton(3).0);
            stack.add_named(&body, Some(v.key()));
            bodies.push((v, body));
        }
        root.append(&stack);
        let data = Rc::new(Data {
            root,
            ctx,
            stack,
            view: Cell::new(DataView::Datasets),
            bodies,
            answer: RefCell::new(None),
            selected: RefCell::new(None),
            detail: RefCell::new(None),
            detail_asked: RefCell::new(None),
            detail_tab: Cell::new(detail::Tab::default()),
            sample_filter: Cell::new(detail::Sample::default()),
            sample_row: Cell::new(0),
            queue: queue::State::default(),
            queue_keys: RefCell::new(None),
            rules: RefCell::new(None),
            draft: RefCell::new(None),
            prompt_sel: RefCell::new(None),
            prompt_picked: Cell::new(false),
            prompt_unified: Cell::new(false),
        });
        let keys = gtk::EventControllerKey::new();
        let me = Rc::downgrade(&data);
        keys.connect_key_pressed(move |_, key, _, held| match me.upgrade() {
            Some(d) if held.is_empty() || held == gtk::gdk::ModifierType::LOCK_MASK => d.queue_key(key),
            _ => gtk::glib::Propagation::Proceed,
        });
        data.root.add_controller(keys);
        data
    }

    pub fn view(&self) -> DataView {
        self.view.get()
    }

    fn pick(self: &Rc<Self>, v: DataView) {
        self.view.set(v);
        // "Contaminação" is the dataset's own tab
        if v == DataView::Contamination {
            self.detail_tab.set(detail::Tab::Contamination);
        }
        self.stack.set_visible_child_name(v.key());
        self.render();
    }

    /// Shows a page (the section's own selector follows).
    pub fn show(self: &Rc<Self>, v: Option<DataView>) {
        if let Some(v) = v {
            // a narrow window shows one thing at a time: picking "Conjuntos" again goes back to the list
            if v == DataView::Datasets && self.ctx.layout.get() == Layout::Narrow {
                *self.selected.borrow_mut() = None;
            }
            if v == DataView::Prompts {
                self.prompt_picked.set(false);
            }
            if v == DataView::Queue {
                self.queue.back();
            }
            self.pick(v);
        }
        self.ctx.refresh_selectors();
        self.refresh();
    }

    pub fn refresh(&self) {
        self.ctx.send(Req::Curation);
        self.ctx.send(Req::Rules);
    }

    pub fn apply_layout(self: &Rc<Self>, _l: Layout) {
        self.render();
    }

    pub fn update(self: &Rc<Self>, a: Answer<Curation>) {
        let same = matches!((&*self.answer.borrow(), &a), (Some(x), y) if x == y);
        if same {
            return;
        }
        *self.answer.borrow_mut() = Some(a);
        // something changed (a new item, a seal): the open detail is read again
        *self.detail_asked.borrow_mut() = None;
        self.render();
    }

    /// The detail of a dataset arrived.
    pub fn set_detail(self: &Rc<Self>, a: Answer<crate::data::DatasetDetail>) {
        let name = match &a {
            Ok(d) => d.name.clone(),
            Err(_) => match self.detail_asked.borrow().clone() {
                Some(n) => n,
                None => return,
            },
        };
        let same = matches!(&*self.detail.borrow(), Some((n, old)) if *n == name && *old == a);
        *self.detail.borrow_mut() = Some((name, a));
        if !same && matches!(self.view.get(), DataView::Datasets | DataView::Contamination) {
            self.render();
        }
    }

    /// The saved rules arrived: the draft follows them unless the person is in the middle of an edit.
    pub fn set_rules(self: &Rc<Self>, r: CollectionRules) {
        let unchanged = self.rules.borrow().as_ref() == Some(&r);
        if unchanged {
            return;
        }
        let editing = match (&*self.rules.borrow(), &*self.draft.borrow()) {
            (Some(saved), Some(draft)) => saved != draft,
            _ => false,
        };
        *self.rules.borrow_mut() = Some(r.clone());
        if !editing {
            *self.draft.borrow_mut() = Some(r);
        }
        // the rules page edits them; a dataset's "Filtros da curadoria" shows them
        if matches!(self.view.get(), DataView::Rules | DataView::Datasets | DataView::Contamination) {
            self.render();
        }
    }

    fn data(&self) -> Option<Result<Curation, String>> {
        match self.answer.borrow().as_ref()? {
            Ok(c) => Some(Ok(c.clone())),
            // no database yet: nothing collected, so nothing curated
            Err(ReadError::NoStore) => Some(Ok(Curation::default())),
            Err(ReadError::Failed(m)) => Some(Err(m.clone())),
        }
    }

    /// Only the page in view is rebuilt: the others wait for their turn.
    fn render(self: &Rc<Self>) {
        let v = self.view.get();
        let Some((_, body)) = self.bodies.iter().find(|(x, _)| *x == v) else {
            return;
        };
        let Some(data) = self.data().filter(|_| !queue::captured("carregando")) else {
            if v == DataView::Queue {
                widgets::clear(body);
                body.append(&self.queue_loading());
            }
            return;
        };
        widgets::clear(body);
        let page: gtk::Widget = match (data, v) {
            (Err(m), _) => top(
                widgets::empty_state("alert", tr("Could not read the store"), &m, None),
                22,
            )
            .upcast(),
            (Ok(_), DataView::Rules) => self.rules_page().upcast(),
            (Ok(_), DataView::Consents) => self.audit_page().upcast(),
            (Ok(c), DataView::Datasets | DataView::Contamination) => self.datasets_page(&c).upcast(),
            (Ok(c), DataView::Queue) => self.queue_page(&c).upcast(),
            (Ok(c), _) => self.prompts_page(&c).upcast(),
        };
        body.append(&page);
    }

    /// The list beside its detail (10 px apart, the list `width` px wide); a narrow window shows the list alone,
    /// as the design does.
    fn two_panes(&self, left: &gtk::Box, right: &gtk::Box, width: i32) -> gtk::Box {
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        let b = hbox(10);
        b.set_vexpand(true);
        left.set_size_request(if narrow { -1 } else { width }, -1);
        left.set_hexpand(narrow);
        right.set_hexpand(true);
        b.append(left);
        if !narrow {
            b.append(right);
        }
        b
    }

    fn goto(self: &Rc<Self>, v: DataView) -> gtk::Button {
        let b = match v {
            DataView::Queue => button(tr("Go to the approval queue"), Kind::Primary),
            _ => button(tr("Open collection rules"), Kind::Secondary),
        };
        let me = Rc::downgrade(self);
        b.connect_clicked(move |_| {
            if let Some(d) = me.upgrade() {
                d.show(Some(v));
            }
        });
        b
    }

    /// Conjuntos: the list of datasets, the open one (header, tabs, the tab's content) and, in a wide window, its
    /// versions beside it. A narrow window shows the list alone until one is picked, then the dataset alone.
    fn datasets_page(self: &Rc<Self>, c: &Curation) -> gtk::Box {
        let (left, lhead, lbody) = panel(tr("Datasets"));
        lhead.append(&widgets::spacer());
        let add = gtk::Button::new();
        add.add_css_class("round");
        add.set_child(Some(&widgets::icon("plus", 30, &[])));
        add.set_valign(gtk::Align::Center);
        add.set_tooltip_text(Some(tr("Datasets are created from the approval queue")));
        let me = Rc::downgrade(self);
        add.connect_clicked(move |_| {
            if let Some(d) = me.upgrade() {
                d.show(Some(DataView::Queue));
            }
        });
        lhead.append(&add);
        if c.datasets.is_empty() {
            let (right, _, rbody) = panel(tr("Dataset"));
            lbody.append(&top(
                widgets::empty_state(
                    "database",
                    tr("No dataset yet"),
                    tr("A dataset is born when collection generates candidates and you approve the first items. Start with the approval queue."),
                    Some(&self.goto(DataView::Queue)),
                ),
                22,
            ));
            rbody.append(&hint(tr("Select or create a dataset.")));
            return self.two_panes(&left, &right, 320);
        }
        let layout = self.ctx.layout.get();
        let narrow = layout == Layout::Narrow;
        let mut sel = self.selected.borrow().clone();
        if sel.is_none() && (!narrow || self.view.get() == DataView::Contamination) {
            sel = c.datasets.first().map(|d| d.name.clone());
        }
        let idx = sel
            .as_ref()
            .and_then(|n| c.datasets.iter().position(|d| &d.name == n));
        lbody.append(&self.dataset_list(&c.datasets, idx));
        let Some(i) = idx else {
            if narrow {
                // a narrow window shows the list alone until one is picked
                return self.two_panes(&left, &vbox(0), 320);
            }
            let (right, _, rbody) = panel(tr("Dataset"));
            rbody.append(&hint(tr("Select or create a dataset.")));
            return self.two_panes(&left, &right, 320);
        };
        let (center, versions) = self.dataset_detail(&c.datasets[i]);
        if narrow {
            // one thing at a time: the dataset alone (the section selector goes back to the list)
            return center;
        }
        let b = self.two_panes(&left, &center, 320);
        if layout == Layout::Wide {
            versions.set_size_request(280, -1);
            versions.set_hexpand(false);
            b.append(&versions);
        }
        b
    }

    /// "Gerar candidatos" (the Dados section's menu): reads the recorded traces, cleans personal data and puts new
    /// candidates in the approval queue. Nothing is approved.
    pub fn generate_candidates(self: &Rc<Self>) {
        let dir = self.ctx.data_dir.clone();
        let me = self.clone();
        crate::actions::spawn(move || crate::actions::curate_now(&dir), move |o| me.after_action(o, None));
    }

    fn after_action(self: &Rc<Self>, o: crate::actions::Outcome, b: Option<&gtk::Button>) {
        match o {
            Ok(m) => self.ctx.toast(&m, Tone::Ok),
            Err(e) => self.ctx.toast(&e, Tone::Error),
        }
        if let Some(b) = b {
            b.set_sensitive(true);
        }
        *self.detail_asked.borrow_mut() = None;
        self.render();
        self.ctx.send(Req::Curation);
    }

    /// The same without a word: the page itself says what happened once it is read again.
    fn after_quiet(self: &Rc<Self>) {
        *self.detail_asked.borrow_mut() = None;
        self.ctx.send(Req::Curation);
    }

    /// The registry of prompt versions beside the comparison of the open one with the version before it. The
    /// names, versions and days are what the agent reported in its calls; the texts come only from the `prompts`
    /// table, and without them the comparison says so instead of drawing one.
    fn prompts_page(self: &Rc<Self>, c: &Curation) -> gtk::Box {
        let rows = vmc::prompt_rows(c);
        let (left, lhead, lbody) = panel(tr("Prompts"));
        lhead.append(&widgets::spacer());
        let new_version = button(tr("New version"), Kind::Secondary);
        new_version.set_widget_name("nova-versao");
        lhead.append(&new_version);
        // starts from the open version; with none, from a blank one
        let from = Rc::new(RefCell::new((String::new(), String::new())));
        let (me, f2) = (Rc::downgrade(self), from.clone());
        new_version.connect_clicked(move |_| {
            let Some(d) = me.upgrade() else { return };
            let (name, text) = f2.borrow().clone();
            let me = me.clone();
            super::write::new_prompt_version(&d.ctx, &name, &text, move |name, version| {
                if let Some(d) = me.upgrade() {
                    *d.prompt_sel.borrow_mut() = Some((name, Some(version)));
                    d.ctx.send(Req::Curation);
                }
            });
        });
        if rows.is_empty() {
            let (right, _, rbody) = panel(tr("Prompt"));
            lbody.append(&top(
                widgets::empty_state(
                    "doc",
                    tr("No prompt seen yet"),
                    tr("Prompts appear here when the agent reports the prompt name and version in its traces."),
                    None,
                ),
                22,
            ));
            rbody.append(&hint(tr("Select a version.")));
            return self.two_panes(&left, &right, 300);
        }
        let sel = self.prompt_sel.borrow().clone();
        let idx = sel
            .and_then(|(n, v)| rows.iter().position(|r| r.name == n && r.version == v))
            .or_else(|| rows.iter().position(|r| r.in_use))
            .unwrap_or(0);
        *from.borrow_mut() = (rows[idx].name.clone(), rows[idx].body.clone().unwrap_or_default());
        let prev = vmc::previous_prompt(&rows, idx);
        let now = crate::vm::now_ns();
        // the comparison with the version before, when the registry has both texts
        let pair = prev.and_then(|j| match (&rows[j].body, &rows[idx].body) {
            (Some(old), Some(new)) => Some((j, old.clone(), new.clone())),
            _ => None,
        });
        // (changes in the text, changes in the settings) against the version before
        let changes: Vec<Option<(usize, usize)>> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let j = vmc::previous_prompt(&rows, i)?;
                let (Some(o), Some(n)) = (&rows[j].body, &r.body) else { return None };
                Some((vmc::change_count(&vmc::word_diff(o, n)), vmc::config_changes(&rows[j], r)))
            })
            .collect();
        let lines: Vec<Line> = rows
            .iter()
            .zip(&changes)
            .map(|(r, c)| vmc::prompt_line(r, c.map(|(text, config)| text + config), now))
            .collect();
        let keys: Vec<(String, Option<i64>)> = rows.iter().map(|r| (r.name.clone(), r.version)).collect();
        let tips: Vec<String> = rows
            .iter()
            .zip(&changes)
            .map(|(r, c)| {
                let used = vmc::prompt_usage(r);
                let Some((text, config)) = c.filter(|(_, config)| *config > 0) else { return used };
                let parts = [("text", text.to_string()), ("config", config.to_string())];
                let what = crate::i18n::trf("Changes: {text} in the text, {config} in the settings", &parts);
                format!("{used}\n{what}")
            })
            .collect();
        let me = Rc::downgrade(self);
        lbody.append(&prompt_list(
            &lines,
            &tips,
            idx,
            Box::new(move |i| {
                if let Some(d) = me.upgrade() {
                    *d.prompt_sel.borrow_mut() = keys.get(i).cloned();
                    d.prompt_picked.set(true);
                    d.render();
                }
            }),
        ));
        let r = &rows[idx];
        let title = match prev {
            Some(j) => format!(
                "{} × v{}",
                vmc::prompt_title(r),
                rows[j].version.unwrap_or_default()
            ),
            None => vmc::prompt_title(r),
        };
        let (right, rhead, rbody) = panel(&title);
        let content = vbox(10);
        content.set_margin_top(12);
        content.set_margin_bottom(12);
        content.set_margin_start(12);
        content.set_margin_end(12);
        match (&pair, &r.body) {
            (Some((j, old, new)), _) => {
                let unified = self.prompt_unified.get();
                rhead.append(&widgets::spacer());
                let me = Rc::downgrade(self);
                let (seg, buttons) = widgets::segmented(&[tr("Side by side"), tr("Unified")], move |i| {
                    if let Some(d) = me.upgrade() {
                        if d.prompt_unified.get() != (i == 1) {
                            d.prompt_unified.set(i == 1);
                            d.render();
                        }
                    }
                });
                if unified {
                    if let Some(b) = buttons.get(1) {
                        b.set_active(true);
                    }
                }
                rhead.append(&seg);
                let old_v = rows[*j].version.unwrap_or_default();
                let new_v = r.version.unwrap_or_default();
                let (card, body) = widgets::card("", 8);
                let chips = hbox(6);
                chips.append(&chip(&Chip::new(format!("v{old_v}"), Tone::Neutral)));
                chips.append(&widgets::spacer());
                chips.append(&chip(&Chip::new(format!("v{new_v}"), Tone::Accent)));
                body.append(&chips);
                let pieces = if unified {
                    vmc::line_diff(old, new)
                } else {
                    vmc::word_diff(old, new)
                };
                body.append(&if unified {
                    line_view(&pieces)
                } else {
                    word_view(&pieces)
                });
                content.append(&card);
                let removed = pieces.iter().any(|p| matches!(p, vmc::Piece::Removed(_)));
                let legend = if removed {
                    crate::i18n::trf(
                        "Green: added in v{new}; coral and struck through: removed from v{old}.",
                        &[("new", new_v.to_string()), ("old", old_v.to_string())],
                    )
                } else {
                    crate::i18n::trf("Green: text added in v{new}.", &[("new", new_v.to_string())])
                };
                content.append(&label(&legend, &["dim", "t11"]));
            }
            (None, Some(text)) => {
                let (card, body) = widgets::card("", 8);
                let t = label(text, &["content-text"]);
                t.set_wrap(true);
                t.add_css_class("wrap");
                t.set_wrap_mode(gtk::pango::WrapMode::WordChar);
                t.set_selectable(true);
                body.append(&t);
                content.append(&card);
                content.append(&label(
                    if prev.is_some() {
                        tr("The registry does not have the text of the version before, so there is nothing to compare.")
                    } else {
                        tr("There is no earlier version of this prompt to compare with.")
                    },
                    &["dim", "t11"],
                ));
            }
            (None, None) => {
                // the registry may hold other versions' texts, just not this one's
                let text = if c.prompt_versions_stored == 0 {
                    tr("The agent reports the prompt's name and version in each call, not its text. The comparison shows once the prompt registry has the text of both versions.")
                } else {
                    tr("The prompt registry has texts of other versions, not of this one.")
                };
                content.append(&top(
                    widgets::empty_state("doc", tr("No text for this version"), text, None),
                    22,
                ));
            }
        }
        rbody.append(&scrolled(&content));
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        if narrow && self.prompt_picked.get() {
            // one thing at a time: the version alone (the section selector goes back to the list)
            return right;
        }
        self.two_panes(&left, &right, 300)
    }

    fn rules_page(self: &Rc<Self>) -> gtk::Box {
        let col = vbox(14);
        col.add_css_class("rules-page");
        let Some(draft) = self.draft.borrow().clone() else {
            col.append(&widgets::skeleton(3).0);
            return Self::titled(DataView::Rules, &col);
        };
        let saved = self.rules.borrow().clone().unwrap_or_default();
        if draft.include.external {
            let b = widgets::Banner::new(
                Tone::Error,
                "alert",
                tr("Outside content is included"),
                tr("Items with outside content can become candidates. Each one is still reviewed one by one: never in a batch, never confirmed by an agent."),
            );
            if let Some(w) = &saved.external_allowed_by {
                b.text.set_text(&format!(
                    "{} {}",
                    tr("Items with outside content can become candidates. Each one is still reviewed one by one: never in a batch, never confirmed by an agent."),
                    crate::i18n::trf("Turned on by {who}.", &[("who", w.by.clone())])
                ));
            }
            b.set_narrow(self.ctx.layout.get() == Layout::Narrow);
            col.append(&b.root);
        }
        let (c1, b1) = Self::rules_card(tr("Included provenance"));
        let rows: [(&str, &str, bool, RuleSetter); 4] = [
            (tr("Direct conversation with the person"), tr("tasks you typed"), draft.include.user, Box::new(|r, v| r.include.user = v)),
            (tr("System"), tr("tools and files of KalangoOS itself"), draft.include.system, Box::new(|r, v| r.include.system = v)),
            (tr("Edited by you"), tr("proposals you corrected (they become a preference pair)"), draft.include.edited, Box::new(|r, v| r.include.edited = v)),
            (tr("Outside (e-mail, web, third-party files)"), tr("off by default: risk of hidden instructions"), draft.include.external, Box::new(|r, v| r.include.external = v)),
        ];
        for (i, (t, s, on, set)) in rows.into_iter().enumerate() {
            let set = Rc::new(set);
            let me = Rc::downgrade(self);
            b1.append(&self.switch_row(&format!("rules-source-{i}"), t, s, on, move |v| {
                if let Some(d) = me.upgrade() {
                    if i == 3 && v {
                        // off by default: it goes on only after the person read the risk
                        d.ask_external();
                        return;
                    }
                    if let Some(r) = d.draft.borrow_mut().as_mut() {
                        set(r, v);
                    }
                    if i == 3 {
                        d.render();
                    }
                }
            }));
        }
        col.append(&c1);
        let (c2, b2) = Self::rules_card(tr("What becomes a candidate"));
        let rows: [(&str, &str, bool, RuleSetter); 3] = [
            (tr("Approved tool calls, without \"undo\""), tr("SFT of a tool call"), draft.candidates.approved_tool_calls, Box::new(|r, v| r.candidates.approved_tool_calls = v)),
            (tr("Proposals you edited"), tr("DPO: the edited one beats the original"), draft.candidates.edited_answers, Box::new(|r, v| r.candidates.edited_answers = v)),
            (tr("Approvals and refusals"), tr("KTO: desirable or undesirable"), draft.candidates.approvals_and_refusals, Box::new(|r, v| r.candidates.approvals_and_refusals = v)),
        ];
        for (i, (t, s, on, set)) in rows.into_iter().enumerate() {
            let set = Rc::new(set);
            let me = Rc::downgrade(self);
            b2.append(&self.switch_row(&format!("rules-candidate-{i}"), t, s, on, move |v| {
                if let Some(d) = me.upgrade() {
                    if let Some(r) = d.draft.borrow_mut().as_mut() {
                        set(r, v);
                    }
                }
            }));
        }
        col.append(&c2);
        let (c3, b3) = widgets::card(tr("Thresholds"), 10);
        b3.set_spacing(1);
        c3.add_css_class("thresholds");
        for (t, v, which) in [
            (tr("Duplicate (similarity)"), draft.thresholds.duplicate, 0),
            (tr("Minimum quality to enter the queue"), draft.thresholds.quality, 1),
        ] {
            let row = vbox(0);
            let head = hbox(8);
            // the design: 8 px from the text to the bar, the rows 39 px apart
            head.set_margin_bottom(1);
            head.append(&label(t, &["t12"]));
            head.append(&widgets::spacer());
            let val = label(&crate::vm::decimal(v, 2), &["medium", "t12"]);
            head.append(&val);
            row.append(&head);
            let sc = widgets::scale(1.0, 0.01);
            sc.set_value(v);
            sc.set_draw_value(false);
            sc.set_widget_name(if which == 0 { "rules-duplicate" } else { "rules-quality" });
            let me = Rc::downgrade(self);
            sc.connect_value_changed(move |s| {
                let v = (s.value() * 100.0).round() / 100.0;
                val.set_text(&crate::vm::decimal(v, 2));
                if let Some(d) = me.upgrade() {
                    if let Some(r) = d.draft.borrow_mut().as_mut() {
                        if which == 0 {
                            r.thresholds.duplicate = v;
                        } else {
                            r.thresholds.quality = v;
                        }
                    }
                }
            });
            row.append(&sc);
            b3.append(&row);
        }
        col.append(&c3);
        // in the page header, as the design places it; saving unchanged rules writes the same file
        let save = button(tr("Save"), Kind::Primary);
        save.set_widget_name("rules-save");
        let me = Rc::downgrade(self);
        save.connect_clicked(move |_| {
            if let Some(d) = me.upgrade() {
                let r = d.draft.borrow().clone().unwrap_or_default();
                let dir = d.ctx.data_dir.clone();
                let d2 = d.clone();
                // the rules (outside content among them) change in the person's name: her password first
                super::password::with_proof(&d.ctx, tr("The collection rules change in your name."), move |p| {
                    crate::actions::spawn(
                        move || crate::actions::save_rules(&dir, r, &p),
                        move |o| {
                            match o {
                                Ok(m) => d2.ctx.toast(&m, Tone::Ok),
                                Err(e) => d2.ctx.toast(&e, Tone::Error),
                            }
                            d2.ctx.send(Req::Rules);
                        },
                    );
                });
            }
        });
        let scroll = scrolled(&col);
        Self::titled_with(DataView::Rules, &scroll, Some(save.upcast_ref()))
    }

    /// A card of switch rows, spaced as the design draws Regras de coleta.
    fn rules_card(title: &str) -> (gtk::Box, gtk::Box) {
        let (c, b) = widgets::card(title, 10);
        b.set_spacing(15);
        c.add_css_class("switches");
        (c, b)
    }

    fn switch_row(&self, name: &str, title: &str, sub: &str, on: bool, f: impl Fn(bool) + 'static) -> gtk::Box {
        let row = hbox(10);
        let col = vbox(1);
        col.set_hexpand(true);
        col.append(&label(title, &["medium", "t12"]));
        col.append(&widgets::wrapping(sub, &["muted", "t11", "switch-sub"]));
        row.append(&col);
        let sw = gtk::Switch::new();
        sw.set_widget_name(name);
        sw.set_valign(gtk::Align::Center);
        sw.set_active(on);
        sw.connect_state_set(move |_, v| {
            f(v);
            gtk::glib::Propagation::Proceed
        });
        row.append(&sw);
        row
    }

    /// A page title and subtitle, as the design draws Consentimentos and Regras de coleta.
    fn titled(v: DataView, content: &impl IsA<gtk::Widget>) -> gtk::Box {
        Self::titled_with(v, content, None)
    }

    /// The same with an action at the right of the title (Consentimentos: Exportar).
    fn titled_with(v: DataView, content: &impl IsA<gtk::Widget>, action: Option<&gtk::Widget>) -> gtk::Box {
        let page = vbox(15);
        page.add_css_class("page");
        page.set_vexpand(true);
        let row = hbox(8);
        let head = vbox(1);
        head.add_css_class("page-header");
        head.set_hexpand(true);
        head.append(&label(v.title(), &["title22"]));
        head.append(&label(v.subtitle(), &["muted", "t12"]));
        row.append(&head);
        if let Some(a) = action {
            // level with the title's second half, as the design places it
            a.set_valign(gtk::Align::Start);
            a.set_margin_top(8);
            a.set_margin_end(if a.has_css_class("primary") { 4 } else { 5 });
            row.append(a);
        }
        page.append(&row);
        page.append(content);
        page
    }

    /// Consentimentos: the trail of what the person allowed, from the files that keep each decision.
    fn audit_page(self: &Rc<Self>) -> gtk::Box {
        let v = DataView::Consents;
        let rows = vmc::audit(&self.ctx.data_dir, &train_runner::installed::root());
        let export = button(tr("Export"), Kind::Flat);
        export.set_widget_name("audit-export");
        if rows.is_empty() {
            export.set_sensitive(false);
            export.set_tooltip_text(Some(tr("There is nothing to export yet.")));
            let col = top(
                widgets::empty_state(
                    "doc",
                    tr("No consent yet"),
                    tr("Every training run, environment download, licence and change of model you allow is listed here, only on this computer."),
                    None,
                ),
                39,
            );
            return Self::titled_with(v, &col, Some(export.upcast_ref()));
        }
        let narrow = self.ctx.layout.get() == Layout::Narrow;
        let cols: Vec<(&str, Option<i32>)> = if narrow {
            vec![(tr("When"), Some(90)), (tr("What"), None), (tr("Decision"), Some(100))]
        } else {
            vec![
                (tr("When"), Some(100)),
                (tr("What"), None),
                (tr("Detail"), Some(200)),
                (tr("Network"), Some(150)),
                (tr("Decision"), Some(100)),
            ]
        };
        let sized = |l: &gtk::Widget, w: Option<i32>| match w {
            Some(px) => {
                l.set_hexpand(false);
                l.set_size_request(px, -1);
            }
            None => l.set_hexpand(true),
        };
        let table = vbox(0);
        let head = hbox(8);
        head.add_css_class("thead");
        for (t, w) in &cols {
            let l = widgets::ellipsized(t, &[]);
            sized(l.upcast_ref(), *w);
            head.append(&l);
        }
        table.append(&head);
        for r in vmc::audit_rows(&rows, crate::vm::now_ns()) {
            let row = hbox(8);
            row.add_css_class("trow");
            row.set_tooltip_text(Some(&r.tooltip));
            let cells: Vec<String> =
                if narrow { vec![r.when, r.what] } else { vec![r.when, r.what, r.detail, r.network] };
            for ((_, w), text) in cols.iter().zip(cells) {
                let l = widgets::ellipsized(&text, &["t12"]);
                sized(l.upcast_ref(), *w);
                row.append(&l);
            }
            let decision = hbox(0);
            decision.set_valign(gtk::Align::Center);
            decision.append(&chip(&r.decision));
            sized(decision.upcast_ref(), cols.last().and_then(|c| c.1));
            row.append(&decision);
            table.append(&row);
        }
        table.set_valign(gtk::Align::Start);
        export.set_tooltip_text(Some(tr("Writes the trail to a file in the export folder.")));
        let me = Rc::downgrade(self);
        export.connect_clicked(move |b| {
            let Some(d) = me.upgrade() else { return };
            b.set_sensitive(false);
            let (dir, text, d2, b2) = (d.ctx.data_dir.clone(), vmc::audit_jsonl(&rows), d.clone(), b.clone());
            crate::actions::spawn(
                move || crate::actions::export_audit(&dir, &text),
                move |o| {
                    b2.set_sensitive(true);
                    match o {
                        Ok(m) => d2.ctx.toast(&m, Tone::Ok),
                        Err(e) => d2.ctx.toast(&e, Tone::Error),
                    }
                },
            );
        });
        Self::titled_with(v, &scrolled(&table), Some(export.upcast_ref()))
    }
}

/// The empty states of the panels start at the top (`margin` px below it), as the design draws them.
fn top(b: gtk::Box, margin: i32) -> gtk::Box {
    b.set_valign(gtk::Align::Start);
    b.set_vexpand(false);
    b.set_margin_top(margin);
    b
}

fn hint(text: &str) -> gtk::Label {
    let l = label(text, &["muted", "t12"]);
    l.set_halign(gtk::Align::Start);
    l.set_margin_start(12);
    l.set_margin_top(12);
    l
}

/// The registry's rows: title and chip on one line, the day under them, the open one marked.
fn prompt_list(lines: &[Line], tips: &[String], sel: usize, on_pick: Box<dyn Fn(usize)>) -> gtk::Widget {
    let list = plain_list();
    for (l, tip) in lines.iter().zip(tips) {
        let col = vbox(2);
        col.add_css_class("litem");
        col.add_css_class("prompt-item");
        let row = hbox(6);
        let t = widgets::ellipsized(&l.title, &["medium", "t12"]);
        row.append(&t);
        for c in &l.chips {
            row.append(&chip(c));
        }
        col.append(&row);
        col.append(&label(&l.note, &["muted", "t11"]));
        let r = gtk::ListBoxRow::new();
        r.set_child(Some(&col));
        r.set_tooltip_text(Some(tip));
        list.append(&r);
    }
    if let Some(r) = list.row_at_index(sel as i32) {
        list.select_row(Some(&r));
    }
    list.connect_row_activated(move |_, r| on_pick(r.index() as usize));
    scrolled(&list).upcast()
}

/// Shared text in the prompt's own font; it wraps when longer than its line.
fn diff_text(text: &str) -> gtk::Label {
    let l = label(text, &["content-text"]);
    l.set_wrap(true);
    l.add_css_class("wrap");
    l.set_wrap_mode(gtk::pango::WrapMode::WordChar);
    l
}

/// Added (or removed) text in its outlined box.
fn diff_box(text: &str, class: &str) -> gtk::Box {
    let b = hbox(0);
    b.add_css_class("diff-box");
    b.add_css_class(class);
    b.append(&diff_text(text));
    b
}

/// "Lado a lado": the newer text in order, the added pieces boxed in green and the removed ones, struck through,
/// beside the shared text where they were. Each paragraph flows on its own lines.
fn word_view(pieces: &[vmc::Piece]) -> gtk::Box {
    let col = vbox(3);
    let mut para = widgets::Wrap::new(3);
    for p in pieces {
        for (n, seg) in p.text().split('\n').enumerate() {
            if n > 0 {
                col.append(&para.root);
                para = widgets::Wrap::new(3);
            }
            match p {
                vmc::Piece::Same(_) => {
                    let t = seg.trim_end();
                    if !t.is_empty() {
                        para.add(&diff_text(t));
                    }
                }
                vmc::Piece::Added(_) | vmc::Piece::Removed(_) => {
                    let t = seg.trim();
                    if !t.is_empty() {
                        let class = if matches!(p, vmc::Piece::Added(_)) {
                            "diff-added"
                        } else {
                            "diff-removed"
                        };
                        para.add(&diff_box(t, class));
                    }
                }
            }
        }
    }
    col.append(&para.root);
    col
}

/// "Unificado": whole lines, the removed ones (−) before the added ones (+).
fn line_view(pieces: &[vmc::Piece]) -> gtk::Box {
    let col = vbox(0);
    for p in pieces {
        let (mark, class) = match p {
            vmc::Piece::Same(_) => ("  ", "diff-same"),
            vmc::Piece::Added(_) => ("+ ", "diff-added"),
            vmc::Piece::Removed(_) => ("\u{2212} ", "diff-removed"),
        };
        for line in p.text().lines() {
            let l = diff_text(&format!("{mark}{line}"));
            l.add_css_class("diff-line");
            l.add_css_class(class);
            col.append(&l);
        }
    }
    col
}
