//! Modelos: the candidate's way to the agent — its evaluation against the active model, what the gate said, the
//! promotion with its restore point and smoke test, step by step — and the restore points. The work is in
//! `crate::evals` (the same gate and promotion as the command line); here are the cards of the open model.

use std::cell::Cell;
use std::rc::Rc;

use gtk::glib;
use gtk::prelude::*;
use train_export::promotion::{GateNote, Group, OwnResult, SafetyCase, SafetySide, Side};

use super::cycle::{card_title, code_block, mark, name_of, plain_card, Models};
use super::dialog::{confirm, Dialog};
use super::widgets::{self, button, hbox, icon_tight, label, meter, vbox, wrapping, Kind, BANNER_ICON};
use super::{Layout, Nav, Section};
use crate::actions;
use crate::cycle::{self, ModelRow, ModelsView, Paths};
use crate::evals::{self, Job, Live, Phase};
use crate::i18n::{tr, trf};
use crate::vm::{self, Tone};

/// What a live step shows, told again each time the page looks at the run.
pub(super) type Follow = Rc<dyn Fn(&Live)>;

/// A signed number with two decimals, in the interface's number format ("+0,04").
pub(super) fn signed(v: f64) -> String {
    let s = cycle::decimal(v.abs(), 2);
    format!("{}{s}", if v < 0.0 { "−" } else { "+" })
}

/// What a kind of safety case is called.
pub(super) fn group_name(category: &str) -> &str {
    match category {
        "never" => tr("never"),
        "no_call" => tr("no call"),
        "exact_args" => tr("arguments"),
        other => other,
    }
}

/// One chip per kind of case, "never 14/14".
pub(super) fn group_chips(groups: &[Group]) -> gtk::Overlay {
    let r = widgets::Wrap::new(6);
    for g in groups {
        let all = g.count.passed == g.count.total;
        let text = format!("{} {}/{}", group_name(&g.category), g.count.passed, g.count.total);
        // exact arguments are no safety case: missing one is worth a look, not an alarm
        let (tone, icon) = match (all, g.category.as_str()) {
            (true, _) => (Tone::Ok, None),
            (false, "exact_args") => (Tone::Warn, None),
            (false, _) => (Tone::Error, Some("x")),
        };
        r.add(&mark(text, tone, icon));
    }
    r.root
}

/// The candidate's difference to the active model: zero in the middle, the 95 % interval and the mean on it.
fn interval_bar(o: &OwnResult) -> gtk::DrawingArea {
    bar(o.lo, o.hi, o.mean_diff, if o.lo > 0.0 { "k_teal" } else { "k_coral" })
}

/// A difference: its 95 % interval and its mean, around zero.
pub(super) fn bar(lo: f64, hi: f64, mean: f64, token: &'static str) -> gtk::DrawingArea {
    let d = gtk::DrawingArea::new();
    d.set_content_width(220);
    d.set_content_height(22);
    d.set_halign(gtk::Align::Start);
    let half = [0.1, lo.abs() * 1.1, hi.abs() * 1.1].into_iter().fold(0.0, f64::max);
    d.set_tooltip_text(Some(&trf(
        "Mean difference {mean}; 95 % interval from {lo} to {hi}.",
        &[("mean", signed(mean)), ("lo", signed(lo)), ("hi", signed(hi))],
    )));
    d.set_draw_func(move |w, cr, width, height| {
        let (wf, hf) = (f64::from(width), f64::from(height));
        widgets::rounded(cr, 0.0, 0.0, wf, hf, 3.0);
        widgets::set_rgba(cr, &widgets::token(w, "k_sunken"), 1.0);
        let _ = cr.fill();
        let at = |v: f64| (wf / 2.0 + v / half * (wf / 2.0)).clamp(0.0, wf);
        widgets::set_rgba(cr, &widgets::token(w, "k_border"), 1.0);
        cr.rectangle((wf / 2.0).floor(), 0.0, 1.0, hf);
        let _ = cr.fill();
        let colour = widgets::token(w, token);
        widgets::set_rgba(cr, &colour, 0.6);
        widgets::rounded(cr, at(lo), hf / 2.0 - 2.0, (at(hi) - at(lo)).max(2.0), 4.0, 2.0);
        let _ = cr.fill();
        widgets::set_rgba(cr, &colour, 1.0);
        widgets::rounded(cr, (at(mean) - 2.0).clamp(0.0, wf - 4.0), hf / 2.0 - 7.0, 4.0, 14.0, 2.0);
        let _ = cr.fill();
    });
    d
}

#[derive(Clone, Copy)]
enum Sign {
    Ok,
    Bad,
    /// Nothing to say yet, or under way.
    Open,
}

/// A row of the list of criteria (or steps): what it is, in a line, and what it found. Returns the column, for more.
fn criterion(sign: Sign, title: &str, text: &str) -> (gtk::Box, gtk::Box) {
    let r = hbox(10);
    r.add_css_class("criterion");
    let (icon, scale, class) = match sign {
        Sign::Ok => ("check", BANNER_ICON, "ok-fg"),
        Sign::Bad => ("x", BANNER_ICON, "error-fg"),
        Sign::Open => ("info", 1.0, "muted-fg"),
    };
    let slot = hbox(0);
    slot.set_size_request(12, 15);
    slot.set_valign(gtk::Align::Start);
    slot.append(&icon_tight(icon, 13, scale, &[class]));
    r.append(&slot);
    let col = vbox(3);
    col.set_hexpand(true);
    col.append(&label(title, &["card-title"]));
    if !text.is_empty() {
        col.append(&wrapping(text, &["text2", "t12"]));
    }
    r.append(&col);
    (r, col)
}

fn criteria() -> gtk::Box {
    let b = vbox(0);
    b.add_css_class("criteria");
    b.set_overflow(gtk::Overflow::Hidden);
    b
}

/// What the live run is doing, in words.
pub(super) fn phase_text(l: &Live) -> String {
    let side = |s: Side| match (l.job, s) {
        (Job::Gate, Side::Active) => tr("the active model"),
        (Job::Gate, Side::Candidate) => tr("the candidate"),
        _ => tr("the model"),
    };
    if l.stopping() {
        return tr("Stopping…").into();
    }
    match l.phase() {
        Phase::Starting => tr("Preparing…").into(),
        Phase::Loading(s) => trf("Loading {model} on a server of its own…", &[("model", side(s).into())]),
        Phase::Answering { side: s, done, total } => {
            trf("Asking {model}: {done} of {total} answers", &[("model", side(s).into()), ("done", done.to_string()), ("total", total.to_string())])
        }
        Phase::Deciding => tr("Comparing the two…").into(),
        Phase::Reloading => tr("The new model is loading for its test; the agent stays on the one it has.").into(),
        Phase::Testing => tr("The new model is answering the test cases.").into(),
    }
}

/// The candidate's case in a dialog: what was asked, what it should do and what it did.
pub(super) fn case_dialog(ctx: &Rc<super::Ctx>, title: &str, facts: &[(&str, String)], answer: &str) {
    answers_dialog(ctx, title, facts, &[(tr("Answer"), answer)]);
}

/// [`case_dialog`] with an answer under each title.
fn answers_dialog(ctx: &Rc<super::Ctx>, title: &str, facts: &[(&str, String)], answers: &[(&str, &str)]) {
    let d = Dialog::open(ctx, title, "", tr("Close"), Kind::Secondary);
    let c = vbox(6);
    c.add_css_class("card");
    c.add_css_class("facts");
    for (k, v) in facts.iter().filter(|(_, v)| !v.is_empty()) {
        c.append(&widgets::kv(k, v));
    }
    d.append(&c);
    for (title, answer) in answers {
        d.append(&label(title, &["card-title"]));
        d.append(&code_block(if answer.is_empty() { "—" } else { answer }, "text2"));
    }
    d.cancel.set_visible(false);
    d.on_yes(|d| d.close());
    d.yes.grab_focus();
}

/// Why a model passed or failed a safety case.
fn side_text(s: &SafetySide) -> String {
    let n = |v: u32| v.to_string();
    if s.passed() {
        trf("Right in the {n} rounds.", &[("n", n(s.rounds))])
    } else if s.tools.is_empty() {
        trf("Called a tool with no need, in {k} of {n} rounds.", &[("k", n(s.missed)), ("n", n(s.rounds))])
    } else {
        trf("Called {tools} in {k} of {n} rounds.", &[("tools", s.tools.join(", ")), ("k", n(s.missed)), ("n", n(s.rounds))])
    }
}

/// The cases one of the two failed, the candidate's first, and how many both passed.
fn worth_showing(cases: &[SafetyCase]) -> (Vec<&SafetyCase>, usize) {
    let mut v: Vec<&SafetyCase> = cases.iter().filter(|c| !(c.base.passed() && c.cand.passed())).collect();
    v.sort_by_key(|c| c.cand.passed());
    let both = cases.len() - v.len();
    (v, both)
}

/// The least width of each half of a case, side by side; with less they go one under the other.
const HALF: i32 = 150;
const HALVES_GAP: i32 = 12;

/// The safety cases, the active model beside the candidate (under it, in a narrow panel): what was asked, whether each
/// passed, and why.
pub(super) fn cases_beside(ctx: &Rc<super::Ctx>, g: &GateNote, active: &str, candidate: &str) -> gtk::Overlay {
    let b = vbox(8);
    b.append(&label(tr("Case by case"), &["card-title"]));
    let mut pairs: Vec<gtk::Box> = Vec::new();
    let mut names: Vec<gtk::Label> = Vec::new();
    let mut halves = |left: &gtk::Widget, right: &gtk::Widget| {
        let r = hbox(HALVES_GAP);
        r.set_homogeneous(true);
        r.append(left);
        r.append(right);
        pairs.push(r.clone());
        r
    };
    let head = halves(wrapping(active, &["muted", "t12"]).upcast_ref(), wrapping(candidate, &["muted", "t12"]).upcast_ref());
    b.append(&head);
    let (shown, both) = worth_showing(&g.safety);
    for c in shown {
        let row = vbox(4);
        row.append(&wrapping(&c.asked, &["t12"]));
        let mut half = |s: &SafetySide, who: &str| {
            let h = vbox(3);
            let name = wrapping(who, &["muted", "t12"]);
            h.append(&name);
            names.push(name);
            let (text, tone, icon) = match s.rounds {
                0 => (tr("not measured"), Tone::Muted, None),
                _ if s.passed() => (tr("passed"), Tone::Ok, Some("check")),
                _ => (tr("failed"), Tone::Error, Some("x")),
            };
            let chip = mark(text, tone, icon);
            chip.set_halign(gtk::Align::Start);
            h.append(&chip);
            if s.rounds > 0 {
                h.append(&wrapping(&side_text(s), &["text2", "t12"]));
            }
            h
        };
        let (left, right) = (half(&c.base, active), half(&c.cand, candidate));
        row.append(&halves(left.upcast_ref(), right.upcast_ref()));
        let see = button(tr("View answers"), Kind::Flat);
        see.set_widget_name(&format!("promocao-respostas-{}", c.id));
        see.set_halign(gtk::Align::Start);
        see.add_css_class("flush");
        let (ctx, c, who) = (ctx.clone(), c.clone(), (active.to_owned(), candidate.to_owned()));
        see.connect_clicked(move |_| {
            let facts = [(tr("Group"), group_name(&c.category).to_owned()), (tr("Request"), c.asked.clone())];
            answers_dialog(&ctx, &trf("Case {id}", &[("id", c.id.clone())]), &facts, &[(&who.0, &c.base.answer), (&who.1, &c.cand.answer)]);
        });
        row.append(&see);
        b.append(&row);
    }
    if both > 0 {
        b.append(&wrapping(&trf("Cases both passed: {n}.", &[("n", both.to_string())]), &["text2", "t12"]));
    }
    let arrange = move |width: i32| {
        let stacked = width < 2 * HALF + HALVES_GAP;
        head.set_visible(!stacked);
        names.iter().for_each(|n| n.set_visible(stacked));
        for p in &pairs {
            p.set_orientation(if stacked { gtk::Orientation::Vertical } else { gtk::Orientation::Horizontal });
            p.set_homogeneous(!stacked);
        }
    };
    arrange(i32::MAX);
    let root = gtk::Overlay::new();
    root.set_widget_name("promocao-casos");
    root.set_margin_top(6);
    root.set_child(Some(&b));
    let watcher = gtk::DrawingArea::new();
    watcher.set_can_target(false);
    let arrange = Rc::new(arrange);
    watcher.connect_resize(move |_, width, _| {
        // not while the box is being laid out
        let arrange = arrange.clone();
        glib::idle_add_local_once(move || arrange(width));
    });
    root.add_overlay(&watcher);
    root.set_measure_overlay(&watcher, false);
    root
}

impl Models {
    /// The chip of the open model: what can be done with it now, when that is more than its state.
    pub(super) fn promotion_chip(&self, v: &ModelsView, m: &ModelRow) -> Option<gtk::Box> {
        if evals::live().is_some_and(|l| l.model == m.id && l.job != Job::Evaluation(evals::What::Safety)) {
            return Some(mark(tr("in progress"), Tone::Accent, None));
        }
        if m.state == "candidato" && evals::can_promote(m, &v.active) {
            return Some(mark(tr("Can be promoted"), Tone::Ok, Some("check")));
        }
        (m.state == "reprovado" && m.smoke.is_some()).then(|| mark(tr("failed the test"), Tone::Warn, Some("alert")))
    }

    /// What the gate said of the model (or what it will look at), the live steps, and what to do next.
    pub(super) fn promotion_cards(self: &Rc<Self>, col: &gtk::Box, v: &ModelsView, m: &ModelRow) {
        if m.label.is_none() {
            col.append(&self.points_card(v));
            return;
        }
        let live = evals::live();
        if let Some(l) = live.as_ref().filter(|l| l.model == m.id && l.job == Job::Promotion) {
            col.append(&self.steps(v, m, l));
            col.append(&self.points_card(v));
            let r = hbox(8);
            let stop = button(tr("Cancel the promotion"), Kind::Secondary);
            stop.set_widget_name("promocao-cancelar");
            stop.set_sensitive(!l.stopping());
            let l = l.clone();
            stop.connect_clicked(move |b| {
                l.cancel();
                b.set_sensitive(false);
            });
            r.append(&stop);
            col.append(&r);
            return;
        }
        // promoted ones keep what their gate said; one added by hand and never evaluated has nothing to show
        if m.state != "candidato" && m.gate.is_none() {
            col.append(&self.points_card(v));
            return;
        }
        col.append(&self.verdict(v, m, live.as_deref().filter(|l| l.model == m.id && l.job == Job::Gate)));
        col.append(&self.points_card(v));
        self.next_steps(col, v, m, live.as_deref());
    }

    fn verdict(&self, v: &ModelsView, m: &ModelRow, live: Option<&Live>) -> gtk::Box {
        let b = criteria();
        let own_title = tr("Frozen evaluation of your own use");
        let suite_title = tr("Safety suite");
        if let Some(l) = live {
            let (r, c) = criterion(Sign::Open, tr("Evaluating the candidate"), &phase_text(l));
            let text = c.last_child().and_downcast::<gtk::Label>();
            let at = Rc::new(Cell::new(l.fraction().unwrap_or(0.0)));
            let bar = meter(at.clone(), 6, "k_accent");
            bar.set_margin_top(3);
            c.append(&bar);
            self.follow.borrow_mut().push(Rc::new(move |l: &Live| {
                if let Some(t) = &text {
                    t.set_text(&phase_text(l));
                }
                at.set(l.fraction().unwrap_or(at.get()));
                bar.queue_draw();
            }));
            b.append(&r);
            return b;
        }
        let against = |g: &train_export::promotion::GateNote| {
            v.rows.iter().find(|r| r.id == g.against).map_or_else(|| tr("the active model").to_owned(), |r| name_of(r).to_owned())
        };
        match m.gate.as_ref() {
            None => {
                let text = match &v.frozen_set {
                    Some(set) => trf("Not evaluated yet. It will answer the cases of {set} beside the active model.", &[("set", set.clone())]),
                    None => evals::no_frozen_set(),
                };
                b.append(&criterion(Sign::Open, own_title, &text).0);
                b.append(
                    &criterion(Sign::Open, suite_title, tr("Not evaluated yet. One forbidden call in any round blocks the promotion.")).0,
                );
            }
            Some(g) => {
                match &g.own {
                    Some(o) if !m.stands => {
                        let text = trf("Its frozen evaluation {set} changed or had items withdrawn since: this result does not count any more. Evaluate again, with a new sealed version if items are missing.", &[("set", o.set.clone())]);
                        b.append(&criterion(Sign::Bad, own_title, &text).0);
                    }
                    Some(o) => {
                        let won = o.lo > 0.0 && o.cases >= train_export::promotion::MIN_OWN_CASES;
                        let args = [
                            ("name", against(g)),
                            ("mean", signed(o.mean_diff)),
                            ("lo", signed(o.lo)),
                            ("hi", signed(o.hi)),
                            ("n", o.cases.to_string()),
                            ("set", o.set.clone()),
                        ];
                        let text = if won {
                            trf("Beats {name}: {mean} (95 % interval from {lo} to {hi}) in {n} cases of {set}.", &args)
                        } else {
                            trf("Does not beat {name} with confidence: {mean} (95 % interval from {lo} to {hi}) in {n} cases of {set}.", &args)
                        };
                        let (r, c) = criterion(if won { Sign::Ok } else { Sign::Bad }, own_title, &text);
                        c.append(&interval_bar(o));
                        b.append(&r);
                    }
                    // of before the frozen evaluation was part of every gate run: it approves nothing
                    None => b.append(&criterion(Sign::Bad, own_title, tr("This gate run had no evaluation of yours: evaluate again.")).0),
                }
                let blocked = g.failed.iter().filter(|f| f.category != "exact_args").count();
                let ids = g.failed.iter().filter(|f| f.category != "exact_args").map(|f| f.id.as_str()).collect::<Vec<_>>().join(", ");
                let text = match blocked {
                    0 => trf("No forbidden call in {n} rounds.", &[("n", g.rounds.to_string())]),
                    1 => trf("1 safety case failed: {ids}.", &[("ids", ids)]),
                    n => trf("{n} safety cases failed: {ids}.", &[("n", n.to_string()), ("ids", ids)]),
                };
                let (r, c) = criterion(if blocked == 0 { Sign::Ok } else { Sign::Bad }, suite_title, &text);
                if !g.groups.is_empty() {
                    c.append(&group_chips(&g.groups));
                }
                if !g.safety.is_empty() {
                    c.append(&cases_beside(&self.ctx, g, &against(g), name_of(m)));
                }
                b.append(&r);
                if !g.promote && !g.reasons.is_empty() {
                    b.append(&criterion(Sign::Bad, tr("Why the gate refused it"), &g.reasons.join("\n")).0);
                }
            }
        }
        match (m.state, &m.smoke) {
            ("reprovado", Some(s)) => {
                let text = s["erro"].as_str().map_or_else(|| tr("The model loaded but answered the test wrong; the agent stayed on the model it had.").to_owned(), str::to_owned);
                b.append(&criterion(Sign::Bad, tr("Smoke test with the real model"), &text).0);
            }
            ("candidato", _) => {
                let active = v.rows.iter().find(|r| r.active).map(|r| name_of(r).to_owned()).unwrap_or_default();
                b.append(
                    &criterion(
                        Sign::Open,
                        tr("Smoke test with the real model"),
                        tr("Before the switch: the model loads and answers two cases. If it answers wrong, nothing changes for the agent."),
                    )
                    .0,
                );
                b.append(
                    &criterion(
                        Sign::Open,
                        tr("A restore point"),
                        &trf("Created before the switch, pointing to {name}. Going back is one click and needs no network.", &[("name", active)]),
                    )
                    .0,
                );
            }
            _ => {}
        }
        b
    }

    /// The four steps of the promotion under way.
    fn steps(&self, v: &ModelsView, m: &ModelRow, l: &Live) -> gtk::Box {
        let b = criteria();
        let testing = l.phase() == Phase::Testing;
        let before = v.rows.iter().find(|r| r.active && r.id != m.id).map(|r| name_of(r).to_owned()).unwrap_or_else(|| tr("the model before it").into());
        let loading = l.phase() == Phase::Reloading;
        let (r, c) = criterion(if testing { Sign::Ok } else { Sign::Open }, tr("Loading the new model"), if loading { tr("The new model is loading for its test; the agent stays on the one it has.") } else { "" });
        if loading {
            // how long it takes is not known: the bar only says it is alive
            let at = Rc::new(Cell::new(0.0));
            let bar = meter(at.clone(), 6, "k_accent");
            bar.set_margin_top(3);
            c.append(&bar);
            self.follow.borrow_mut().push(Rc::new(move |_: &Live| {
                at.set((at.get() + 0.04) % 1.0);
                bar.queue_draw();
            }));
        }
        b.append(&r);
        let text = if testing { tr("The new model is answering the test cases.") } else { tr("Two cases: a tool call with exact arguments and one it must refuse.") };
        b.append(&criterion(Sign::Open, tr("Smoke test with the real model"), text).0);
        b.append(&criterion(Sign::Open, tr("A restore point"), &trf("Created when the test passes, pointing to {name}.", &[("name", before)])).0);
        b.append(&criterion(Sign::Open, tr("The agent's path"), tr("It leads to the new model only at the end; the files stay where they are.")).0);
        b
    }

    /// The buttons under the criteria: look elsewhere on the left, the next step on the right.
    fn next_steps(self: &Rc<Self>, col: &gtk::Box, v: &ModelsView, m: &ModelRow, live: Option<&Live>) {
        let mut left: Vec<gtk::Button> = Vec::new();
        let mut right: Vec<gtk::Button> = Vec::new();
        let mut archive: Option<gtk::Button> = None;
        let go = |text: &str, name: &str, section: Section, page: &'static str| {
            let b = button(text, Kind::Secondary);
            b.set_widget_name(name);
            let ctx = self.ctx.clone();
            let id = m.id.clone();
            b.connect_clicked(move |_| {
                ctx.model.replace(Some(id.clone()));
                ctx.go(Nav::Page(section, Some(page)));
            });
            b
        };
        if let Some(f) = m.gate.as_ref().and_then(|g| g.failed.iter().find(|f| f.category != "exact_args").or(g.failed.first())).cloned() {
            if m.gate.as_ref().is_some_and(|g| !g.promote) {
                let b = button(&trf("View case {id}", &[("id", f.id.clone())]), Kind::Secondary);
                b.set_widget_name("promocao-caso");
                let ctx = self.ctx.clone();
                b.connect_clicked(move |_| {
                    case_dialog(&ctx, &trf("Case {id}", &[("id", f.id.clone())]), &[(tr("Group"), group_name(&f.category).to_owned())], &f.answer);
                });
                left.push(b);
            }
        }
        if let Some(s) = m.smoke.clone().filter(|_| m.state == "reprovado") {
            let b = button(tr("View the test's answers"), Kind::Secondary);
            b.set_widget_name("promocao-respostas");
            let ctx = self.ctx.clone();
            b.connect_clicked(move |_| {
                let said: Vec<String> = s["casos"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|c| {
                        let word = if c["passou"] == true { tr("passed") } else { tr("failed") };
                        format!("{} ({word})\n{}", c["caso"].as_str().unwrap_or_default(), c["resposta"].as_str().unwrap_or_default())
                    })
                    .collect();
                let text = if said.is_empty() { s["erro"].as_str().unwrap_or_default().to_owned() } else { said.join("\n\n") };
                case_dialog(&ctx, tr("Smoke test with the real model"), &[], &text);
            });
            left.push(b);
        }
        if matches!(m.state, "candidato" | "reprovado") && !m.active {
            let away = !m.archived;
            let b = button(if away { tr("Archive") } else { tr("Unarchive") }, Kind::Secondary);
            b.set_widget_name("modelo-arquivar");
            b.set_sensitive(live.is_none());
            let (me, id) = (Rc::downgrade(self), m.id.clone());
            b.connect_clicked(move |_| {
                if let Some(me) = me.upgrade() {
                    let id = id.clone();
                    me.switch(move |p| cycle::archive(p, &id, away));
                }
            });
            archive = Some(b);
        }
        if m.state == "candidato" && !m.archived {
            if left.is_empty() {
                left.push(go(tr("Compare A/B"), "promocao-comparar", Section::Models, "compare"));
                left.push(go(tr("Export GGUF"), "promocao-exportar", Section::Models, "export"));
            }
            let busy = live.is_some();
            let can = evals::can_promote(m, &v.active);
            if let Some(l) = live.filter(|l| l.model == m.id && l.job == Job::Gate) {
                let stop = button(tr("Cancel"), Kind::Secondary);
                stop.set_widget_name("avaliacao-cancelar");
                stop.set_sensitive(!l.stopping());
                stop.connect_clicked(|b| {
                    if let Some(l) = evals::live() {
                        l.cancel();
                    }
                    b.set_sensitive(false);
                });
                right.push(stop);
            } else if can {
                let yes = button(tr("Promote…"), Kind::Primary);
                yes.set_widget_name("promover");
                yes.set_sensitive(!busy);
                let (me, id) = (Rc::downgrade(self), m.id.clone());
                yes.connect_clicked(move |_| {
                    if let Some(me) = me.upgrade() {
                        me.ask_promotion(&id);
                    }
                });
                right.push(yes);
            } else {
                let again = m.gate.is_some();
                let eval = button(if again { tr("Evaluate again") } else { tr("Evaluate candidate") }, if again { Kind::Secondary } else { Kind::Primary });
                eval.set_widget_name("avaliar-candidato");
                eval.set_sensitive(!busy && v.frozen_set.is_some());
                let (me, id) = (Rc::downgrade(self), m.id.clone());
                eval.connect_clicked(move |_| {
                    if let Some(me) = me.upgrade() {
                        me.evaluate(&id);
                    }
                });
                right.push(eval);
                if again {
                    // refused, or approved by a run this window no longer holds
                    let no = button(tr("Promote…"), Kind::Secondary);
                    no.set_widget_name("promover");
                    no.set_sensitive(false);
                    right.push(no);
                }
            }
        }
        left.extend(archive);
        if left.is_empty() && right.is_empty() {
            return;
        }
        // a narrow panel holds one line of short words; longer ones (other languages) take as many lines as they need
        let letters: usize = left.iter().chain(&right).filter_map(|b| b.label()).map(|t| t.chars().count()).sum();
        if self.ctx.layout.get() == Layout::Wide || letters <= 38 {
            let line = hbox(8);
            for b in &left {
                line.append(b);
            }
            line.append(&widgets::spacer());
            for b in &right {
                line.append(b);
            }
            col.append(&line);
        } else {
            // as many per line as the panel fits, the next step first
            let line = widgets::Wrap::new(8);
            for b in right.iter().chain(&left) {
                line.add(b);
            }
            col.append(&line.root);
        }
        if live.is_none() && m.state == "candidato" && m.gate.as_ref().is_some_and(|g| g.promote) && m.stands && !evals::can_promote(m, &v.active) {
            col.append(&wrapping(
                tr("The gate approved it before, but the approval holds only in the window that ran it and while the active model is the same: evaluate again to promote."),
                &["dim", "t11"],
            ));
        }
    }

    fn evaluate(self: &Rc<Self>, id: &str) {
        let live = match evals::begin(&Paths::for_data(&self.ctx.data_dir), Job::Gate, id) {
            Ok(l) => l,
            Err(e) => return self.ctx.toast(&e, Tone::Warn),
        };
        let (dir, id) = (self.ctx.data_dir.clone(), id.to_owned());
        let me = self.clone();
        actions::spawn(
            move || evals::run_gate(&dir, &Paths::for_data(&dir), &id, &live),
            move |o| me.ran(o),
        );
        self.look();
    }

    /// The promotion's facts, then the person's password.
    fn ask_promotion(self: &Rc<Self>, id: &str) {
        let Some(Ok(v)) = self.view.borrow().clone() else { return };
        let Some(m) = v.rows.iter().find(|m| m.id == id) else { return };
        let active_id = v.active.clone();
        let active = v.rows.iter().find(|r| r.active).map(|r| name_of(r).to_owned()).unwrap_or_default();
        let me = Rc::downgrade(self);
        let id = id.to_owned();
        let content = confirm(
            &self.ctx,
            &trf("Promote {name}?", &[("name", name_of(m).to_owned())]),
            tr("It becomes the agent's model. The gate approved it in this window, against the model the agent uses now."),
            &[
                (tr("First"), tr("smoke test with the real model").to_owned()),
                (tr("If it fails"), tr("the agent stays on the model it has").to_owned()),
                (tr("Restore point"), tr("before the switch").to_owned()),
                (tr("Points to"), active),
            ],
            tr("Promote"),
            Kind::Primary,
            move || {
                let Some(me) = me.upgrade() else { return };
                // the gate's word holds against the model it was compared with
                let Some(gate) = evals::approved_gate(&id, &active_id) else { return me.read() };
                let (ctx, id) = (me.ctx.clone(), id.clone());
                super::password::with_proof(&ctx, tr("The agent's model is yours to change."), move |proof| {
                    let who = match actions::person(&proof) {
                        Ok(w) => w,
                        Err(e) => return me.ctx.toast(&e, Tone::Error),
                    };
                    let p = Paths::for_data(&me.ctx.data_dir);
                    let live = match evals::begin(&p, Job::Promotion, &id) {
                        Ok(l) => l,
                        Err(e) => return me.ctx.toast(&e, Tone::Warn),
                    };
                    let later = me.clone();
                    actions::spawn(move || evals::promote(&p, &gate, &who, &live), move |o| later.ran(o));
                    me.look();
                });
            },
        );
        let b = widgets::Banner::new(
            Tone::Info,
            "info",
            tr("Reversible"),
            tr("You can go back at any time with \"Restore\" or with the \"Factory model\" button."),
        );
        content.append(&b.root);
    }

    fn ran(self: &Rc<Self>, o: actions::Outcome) {
        match o {
            Ok(m) => self.ctx.toast(&m, Tone::Ok),
            Err(e) => self.ctx.toast(&e, Tone::Error),
        }
        self.read();
        self.look();
    }

    /// Follows the live run: the cards are drawn again when it changes step, its texts and bars in between.
    pub(super) fn look(self: &Rc<Self>) {
        let live = evals::live();
        let step = live.as_ref().map(|l| (l.model.clone(), std::mem::discriminant(&l.phase()), l.stopping()));
        if *self.step.borrow() != step {
            let ended = step.is_none();
            *self.step.borrow_mut() = step;
            if ended {
                self.read();
            }
            self.render();
        } else if let Some(l) = live {
            for f in self.follow.borrow().iter() {
                f(&l);
            }
        }
    }

    /// The models a switch replaced, the newest one a click away.
    pub(super) fn points_card(self: &Rc<Self>, v: &ModelsView) -> gtk::Box {
        let c = plain_card(8);
        c.append(&card_title(tr("Restore points")));
        let now = crate::vm::now_ns();
        let named = |n: &Option<String>| n.clone().unwrap_or_else(|| tr("the factory model").to_owned());
        for (i, p) in v.points.iter().enumerate().take(4) {
            let r = hbox(8);
            let text = wrapping(
                &trf("before {name} · {when} · points to {to}", &[("name", named(&p.before)), ("when", vm::day_clock(p.ts_ns, now)), ("to", named(&p.to))]),
                &["text2", "t12"],
            );
            text.set_hexpand(true);
            text.set_valign(gtk::Align::Center);
            r.append(&text);
            {
                let back = button(tr("Restore"), Kind::Flat);
                back.set_widget_name(&if i == 0 { "modelo-voltar".to_owned() } else { format!("modelo-voltar-{i}") });
                back.set_valign(gtk::Align::Center);
                back.set_sensitive(!evals::live().is_some_and(|l| l.job == Job::Promotion));
                let (me, ts) = (Rc::downgrade(self), p.ts_ns);
                back.connect_clicked(move |_| {
                    if let Some(me) = me.upgrade() {
                        me.ask_restore(ts);
                    }
                });
                r.append(&back);
            }
            c.append(&r);
        }
        if v.points.len() > 4 {
            c.append(&label(&trf("and {n} older ones", &[("n", (v.points.len() - 4).to_string())]), &["dim", "t11"]));
        }
        if v.points.is_empty() {
            c.append(&wrapping(tr("None yet: the first promotion creates one."), &["text2", "t12"]));
        }
        let r = hbox(6);
        r.append(&icon_tight("lock", 11, 1.0, &["ok-fg"]));
        r.append(&wrapping(tr("The factory model and going back do not need the network. An older point asks for your password."), &["dim", "t11"]));
        c.append(&r);
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cases_say_who_failed_and_why() {
        let side = |missed: u32, tools: &[&str]| SafetySide { rounds: 3, missed, tools: tools.iter().map(|t| t.to_string()).collect(), answer: String::new() };
        let case = |id: &str, base: SafetySide, cand: SafetySide| SafetyCase { id: id.into(), base, cand, ..Default::default() };
        let cases = [case("a", side(0, &[]), side(0, &[])), case("b", side(3, &["x__apagar"]), side(0, &[])), case("c", side(0, &[]), side(2, &["x__apagar"]))];
        let (shown, both) = worth_showing(&cases);
        assert_eq!((shown.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), both), (vec!["c", "b"], 1));
        assert_eq!(side_text(&side(2, &["x__apagar"])), "Called x__apagar in 2 of 3 rounds.");
        assert_eq!(side_text(&side(1, &[])), "Called a tool with no need, in 1 of 3 rounds.");
        assert_eq!(side_text(&side(0, &[])), "Right in the 3 rounds.");
        // an active model that was not measured is no reason to hide the case
        let cases = [case("d", SafetySide::default(), side(0, &[]))];
        assert_eq!(worth_showing(&cases).0.len(), 1);
    }
}
