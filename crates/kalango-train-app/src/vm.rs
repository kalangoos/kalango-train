//! View models: how each piece of the store is shown (texts, chips, colours, the call tree with its cascade, the
//! observation detail). Pure functions over the data of [`crate::data`], tested without a display.
//!
//! The one rule that matters most here: **content is shown only when the producer sent it in content mode**. A
//! trace recorded "metadata only" shows what was recorded (sizes, tokens, tools, approvals) and says so; even if a
//! damaged or edited database had text in it, [`observation_view`] does not show it.

use std::collections::HashSet;

use serde_json::Value;
use train_core::time::{NS_PER_DAY, NS_PER_SEC};
use train_core::{
    Approval, ExternalKind, Level, ObsKind, Observation, Provenance, Score, ScoreSource,
    ScoreValue, SpanId, SpanState, Taint,
};
use train_store::{build_tree, RunState, TraceDetail, TraceFilter, TreeNode};

use crate::data::{local_day_start, Approvals, Detail, ListItem, QueueState, ScoreBrief};
use crate::i18n::{tr, trf};

/// Colour family of a chip, a bar or a banner (tokens `teal`, `gold`, `coral`, `blue`, `accent`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Neutral,
    Ok,
    Warn,
    Error,
    Info,
    Accent,
    Muted,
}

impl Tone {
    /// The CSS class for this tone.
    pub fn class(self) -> &'static str {
        match self {
            Tone::Neutral => "neutral",
            Tone::Ok => "ok",
            Tone::Warn => "warn",
            Tone::Error => "error",
            Tone::Info => "info",
            Tone::Accent => "accent",
            Tone::Muted => "muted",
        }
    }
}

/// A small label with a border (Design System "Chips de estado" / "Selo de procedência").
#[derive(Clone, Debug, PartialEq)]
pub struct Chip {
    pub text: String,
    pub tone: Tone,
    pub icon: Option<&'static str>,
    pub tooltip: Option<String>,
}

impl Chip {
    pub fn new(text: impl Into<String>, tone: Tone) -> Self {
        Chip {
            text: text.into(),
            tone,
            icon: None,
            tooltip: None,
        }
    }
    pub fn icon(mut self, icon: &'static str) -> Self {
        self.icon = Some(icon);
        self
    }
    pub fn tip(mut self, tip: impl Into<String>) -> Self {
        self.tooltip = Some(tip.into());
        self
    }
}

const NBSP: char = '\u{a0}';

/// `1284` → `1 284` (the Design System groups thousands with a space, which never breaks a line).
pub fn thousands(n: i64) -> String {
    let neg = n < 0;
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(NBSP);
        }
        out.push(c);
    }
    if neg {
        format!("-{out}")
    } else {
        out
    }
}

/// A decimal with a comma (`3,8`).
pub fn decimal(v: f64, places: usize) -> String {
    format!("{v:.places$}").replace('.', ",")
}

/// A duration as people read it: `120 ms`, `3,8 s`, `2 min 04 s`, `1 h 02 min`.
pub fn duration(ns: i64) -> String {
    let ns = ns.max(0);
    let ms = ns as f64 / 1e6;
    if ms < 1.0 && ns > 0 {
        return format!("<1{NBSP}ms");
    }
    if ms < 1000.0 {
        return format!("{}{NBSP}ms", ms.round() as i64);
    }
    let s = ms / 1000.0;
    if s < 60.0 {
        return format!("{}{NBSP}s", decimal(s, 1));
    }
    let total = s.round() as i64;
    if total < 3600 {
        return format!("{}{NBSP}min {:02}{NBSP}s", total / 60, total % 60);
    }
    format!(
        "{}{NBSP}h {:02}{NBSP}min",
        total / 3600,
        (total % 3600) / 60
    )
}

/// Bytes in the units of the Design System (`41 GB`, `12,3 MB`, `512 KB`), powers of 1024.
pub fn bytes(b: u64) -> String {
    const K: f64 = 1024.0;
    let v = b as f64;
    if v < K {
        format!("{b}{NBSP}B")
    } else if v < K * K {
        format!("{}{NBSP}KB", (v / K).round() as u64)
    } else if v < K * K * K {
        let m = v / K / K;
        if m < 10.0 {
            format!("{}{NBSP}MB", decimal(m, 1))
        } else {
            format!("{}{NBSP}MB", m.round() as u64)
        }
    } else {
        let g = v / K / K / K;
        if g < 10.0 {
            format!("{}{NBSP}GB", decimal(g, 1))
        } else {
            format!("{}{NBSP}GB", g.round() as u64)
        }
    }
}

/// The clock the screens show. Captures against the design (`KALANGO_TRAIN_CAPTURA` set) may pin it with
/// `KALANGO_TRAIN_AGORA=<unix seconds>`, so "hoje 13:55" and the day's counts read as in the design; otherwise, and
/// always for anything written, it is the real clock.
pub fn now_ns() -> i64 {
    if std::env::var_os("KALANGO_TRAIN_CAPTURA").is_some() {
        if let Some(s) = std::env::var("KALANGO_TRAIN_AGORA").ok().and_then(|v| v.parse::<i64>().ok()) {
            return s * NS_PER_SEC;
        }
    }
    train_core::time::now_ns()
}

fn local(ns: i64) -> Option<gtk::glib::DateTime> {
    gtk::glib::DateTime::from_unix_local(ns.div_euclid(NS_PER_SEC)).ok()
}

/// Local clock time `14:32:08`.
pub fn clock(ns: i64) -> String {
    local(ns)
        .and_then(|d| d.format("%H:%M:%S").ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "—".into())
}

/// The time column: `14:32:08` today, `25/11 22:59` on other days.
pub fn list_time(ns: i64, now_ns: i64) -> String {
    if ns >= local_day_start(now_ns) {
        clock(ns)
    } else {
        local(ns)
            .and_then(|d| d.format("%d/%m %H:%M").ok())
            .map(|s| s.to_string())
            .unwrap_or_else(|| "—".into())
    }
}

/// Local hour and minute `14:32`.
pub fn clock_hm(ns: i64) -> String {
    local(ns)
        .and_then(|d| d.format("%H:%M").ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "—".into())
}

/// `hoje 13:55`, `ontem 21:10` or `12/11 08:00`.
pub fn day_clock(ns: i64, now_ns: i64) -> String {
    let today = local_day_start(now_ns);
    let hm = clock_hm(ns);
    if ns >= today {
        trf("today {time}", &[("time", hm)])
    } else if ns >= local_day_start(today - 1) {
        trf("yesterday {time}", &[("time", hm)])
    } else {
        let d = local(ns)
            .and_then(|d| d.format("%d/%m").ok())
            .map(|s| s.to_string())
            .unwrap_or_default();
        format!("{d} {hm}")
    }
}

/// When a session started, in its header: the clock alone today (the list beside it says "hoje"), else as the list.
pub fn session_clock(ns: i64, now_ns: i64) -> String {
    if ns >= local_day_start(now_ns) {
        clock_hm(ns)
    } else {
        day_clock(ns, now_ns)
    }
}

/// The name of a dataset split in the interface.
pub fn split_name(s: &str) -> String {
    match s {
        "train" => tr("training").into(),
        "validation" | "val" => tr("validation").into(),
        "test" => tr("test").into(),
        other => other.to_owned(),
    }
}

/// The one chip of a trace in a session: approved by the person, failed, or fine.
pub fn session_trace_chip(it: &ListItem) -> Chip {
    let approved = it
        .scores
        .iter()
        .any(|s| s.name == "approval" && s.num.is_some_and(|v| v != 0.0));
    if approved {
        Chip::new(tr("approved"), Tone::Ok)
    } else if it.row.err_count > 0 {
        Chip::new(tr("error"), Tone::Error)
    } else {
        Chip::new(tr("ok"), Tone::Ok)
    }
}

/// `9c1f0a…b2e204` for long hex ids.
pub fn short_hex(hex: &str) -> String {
    if hex.len() <= 12 {
        hex.to_owned()
    } else {
        format!("{}…{}", &hex[..4], &hex[hex.len() - 4..])
    }
}

/// A session id as the table shows it (`41c2…`, never longer than 10 characters).
pub fn short_session(s: &str) -> String {
    if s.chars().count() <= 10 {
        s.to_owned()
    } else {
        let head: String = s.chars().take(8).collect();
        format!("{head}…")
    }
}

/// Name of an external kind in the interface.
pub fn external_kind(k: ExternalKind) -> &'static str {
    match k {
        ExternalKind::Mail => tr("e-mail"),
        ExternalKind::Web => tr("web"),
        ExternalKind::File => tr("third-party file"),
        ExternalKind::Tool => tr("connector"),
        ExternalKind::Unknown => tr("unknown source"),
        ExternalKind::Paste => tr("pasted text"),
    }
}

/// The provenance seal of a trace: `Externo` when outside content entered it (the list of kinds in the tooltip),
/// `Editado` when the person edited the answer, `Sistema` for the system's own services, `Local` otherwise.
pub fn provenance_chip(
    taint: Taint,
    provenance: Provenance,
    service: Option<&str>,
    edited: bool,
) -> Chip {
    if !taint.is_empty() || provenance.is_external() {
        let kinds: Vec<&str> = taint
            .union(provenance.taint())
            .kinds()
            .into_iter()
            .map(external_kind)
            .collect();
        return Chip::new(tr("External"), Tone::Error)
            .icon("alert")
            .tip(trf(
                "Outside content entered this context: {kinds}. Left out of training by default.",
                &[("kinds", kinds.join(", "))],
            ));
    }
    if edited {
        return Chip::new(tr("Edited"), Tone::Accent).icon("edit");
    }
    if service == Some("kalangod") {
        return Chip::new(tr("System"), Tone::Info).tip(tr("Tools and files of KalangoOS itself"));
    }
    if provenance == Provenance::Unknown {
        return Chip::new(tr("Unknown"), Tone::Neutral)
            .tip(tr("The producer did not say where this came from"));
    }
    Chip::new(tr("Local"), Tone::Ok).icon("check")
}

/// How a score is shown as a chip.
pub fn score_chip(s: &ScoreBrief) -> Chip {
    let yes = s.num.map(|v| v != 0.0);
    let chip = match (s.name.as_str(), yes) {
        ("approval", Some(true)) => Chip::new(tr("approved"), Tone::Ok),
        ("tool_approval", Some(true)) => Chip::new(tr("tool approved"), Tone::Ok),
        ("tool_approval", Some(false)) => Chip::new(tr("tool denied"), Tone::Error),
        ("approval", Some(false)) => Chip::new(tr("denied"), Tone::Error),
        ("undo", Some(true)) => Chip::new(tr("undone"), Tone::Warn),
        ("edited", Some(true)) => Chip::new(tr("edited"), Tone::Info),
        ("thumbs", Some(true)) => Chip::new(tr("liked"), Tone::Ok),
        ("thumbs", Some(false)) => Chip::new(tr("disliked"), Tone::Error),
        _ => {
            let value = match (&s.kind[..], s.num, &s.text) {
                ("bool", Some(v), _) => {
                    if v != 0.0 {
                        tr("yes").to_owned()
                    } else {
                        tr("no").to_owned()
                    }
                }
                ("cat", _, Some(t)) => t.clone(),
                (_, Some(v), _) => decimal(v, 2),
                _ => "—".into(),
            };
            Chip::new(format!("{} {value}", s.name), Tone::Accent)
        }
    };
    chip.tip(score_source(s.source))
}

/// A stored score as the chips read it.
pub fn score_brief(s: &Score) -> ScoreBrief {
    ScoreBrief {
        name: s.name.clone(),
        num: s.value.as_f64(),
        text: match &s.value {
            ScoreValue::Cat(t) => Some(t.clone()),
            _ => None,
        },
        kind: match &s.value {
            ScoreValue::Bool(_) => "bool".into(),
            ScoreValue::Cat(_) => "cat".into(),
            ScoreValue::Num(_) => "num".into(),
        },
        source: s.source,
    }
}

/// How a score reads in the "Pontuações" card of an opened trace: the person's signals in words.
pub fn detail_score_chip(s: &ScoreBrief) -> Chip {
    let yes = s.num.map(|v| v != 0.0);
    let chip = match (s.name.as_str(), yes) {
        ("approval", Some(true)) => {
            Chip::new(tr("trace approved by the person"), Tone::Ok).icon("check")
        }
        ("approval", Some(false)) => Chip::new(tr("trace denied by the person"), Tone::Error),
        ("undo", Some(false)) => Chip::new(tr("without undo"), Tone::Ok),
        ("tool_call_valid", Some(true)) => Chip::new(tr("valid call format"), Tone::Ok),
        ("tool_call_valid", Some(false)) => Chip::new(tr("invalid call format"), Tone::Error),
        ("quality", _) if s.kind == "num" => Chip::new(
            trf(
                "quality {value}",
                &[("value", decimal(s.num.unwrap_or(0.0), 2))],
            ),
            Tone::Accent,
        ),
        _ => return score_chip(s),
    };
    chip.tip(score_source(s.source))
}

/// The chips of an opened trace's "Pontuações" card: the turn's own scores (a tool call's approval or undo shows on
/// its observation), the person's approval first, then the other signals, checks, and numbers last.
pub fn detail_scores(scores: &[Score]) -> Vec<Chip> {
    let rank = |s: &Score| match s.name.as_str() {
        "approval" => 0,
        "undo" | "edited" | "thumbs" => 1,
        _ if matches!(s.value, ScoreValue::Num(_)) => 3,
        _ => 2,
    };
    let mut own: Vec<&Score> = scores
        .iter()
        .filter(|s| s.observation_id.is_none())
        .collect();
    own.sort_by_key(|s| rank(s));
    own.into_iter()
        .map(|s| detail_score_chip(&score_brief(s)))
        .collect()
}

/// Who gave a score.
pub fn score_source(s: ScoreSource) -> String {
    match s {
        ScoreSource::Signal => tr("automatic signal").into(),
        ScoreSource::Eval => tr("evaluation").into(),
        ScoreSource::Annotation => tr("person").into(),
        ScoreSource::Api => tr("API").into(),
        ScoreSource::Imported => tr("imported").into(),
    }
}

/// The "Aprovação" column: what happened to the tool calls that asked the person.
pub fn approval_summary(a: &Approvals) -> String {
    if a.denied > 0 {
        tr("denied").into()
    } else if a.asked > 0 {
        tr("no answer").into()
    } else if a.approved > 0 {
        tr("approved").into()
    } else if a.not_needed > 0 {
        tr("not needed").into()
    } else {
        "—".into()
    }
}

/// The one chip of the "Pontuações" column: what the person (or the automatic signals) said about the turn, the
/// strongest first: denied, undone, edited, approved, disliked, a tool error, liked, an evaluation or annotation
/// score, and `ok` when only positive automatic signals came (the tools that asked were allowed). The tooltip lists
/// every score of the trace.
pub fn score_summary(scores: &[ScoreBrief]) -> Option<Chip> {
    if scores.is_empty() {
        return None;
    }
    let has = |name: &str, v: bool| {
        scores
            .iter()
            .any(|s| s.name == name && s.num.map(|x| x != 0.0) == Some(v))
    };
    const SIGNALS: [&str; 6] = [
        "approval",
        "tool_approval",
        "undo",
        "edited",
        "thumbs",
        "tool_error",
    ];
    let chip = if has("approval", false) || has("tool_approval", false) {
        Chip::new(tr("denied"), Tone::Error)
    } else if has("undo", true) {
        Chip::new(tr("undone"), Tone::Warn)
    } else if has("edited", true) {
        Chip::new(tr("edited"), Tone::Info)
    } else if has("approval", true) {
        Chip::new(tr("approved"), Tone::Ok)
    } else if has("thumbs", false) {
        Chip::new(tr("disliked"), Tone::Error)
    } else if has("tool_error", true) {
        Chip::new(tr("error"), Tone::Error)
    } else if has("thumbs", true) {
        Chip::new(tr("liked"), Tone::Ok)
    } else if let Some(s) = scores.iter().find(|s| !SIGNALS.contains(&s.name.as_str())) {
        score_chip(s)
    } else {
        Chip::new(tr("ok"), Tone::Ok)
    };
    let all: Vec<String> = scores.iter().map(|s| score_chip(s).text).collect();
    Some(chip.tip(all.join(" · ")))
}

/// The "Aprovação" column: where the trace's dataset item stands (`—` when it never became a candidate).
pub fn queue_label(q: Option<QueueState>) -> String {
    match q {
        Some(QueueState::Pending) => tr("pending").into(),
        Some(QueueState::Approved) => tr("approved").into(),
        Some(QueueState::Excluded) => tr("excluded").into(),
        None => "—".into(),
    }
}

/// A turn's length in the list: tenths of a second from 0,1 s up (`0,9 s`, `3,8 s`), milliseconds below that.
pub fn turn_duration(ns: i64) -> String {
    if (100_000_000..1_000_000_000).contains(&ns) {
        format!("{}{NBSP}s", decimal(ns as f64 / 1e9, 1))
    } else {
        duration(ns)
    }
}

/// One row of the trace list, ready to show.
#[derive(Clone, Debug, PartialEq)]
pub struct RowView {
    pub id_hex: String,
    pub time: String,
    pub name: String,
    pub session: String,
    pub model: String,
    pub duration: String,
    pub tokens: String,
    pub scores: Vec<Chip>,
    /// The column's one chip (`score_summary`).
    pub score: Option<Chip>,
    pub provenance: Chip,
    /// What happened to the tool calls that asked the person (the tooltip of the "Aprovação" column).
    pub approval: String,
    /// The "Aprovação" column (`queue_label`).
    pub queue: String,
    pub tainted: bool,
    pub state: RunState,
    pub errors: bool,
    /// The compact line of the narrow list: `14:32:08 · 3,8 s · 1 240 tok`.
    pub meta_line: String,
}

/// A trace's name for people: the root's own name, or (for the generic `kalango.turn`) the tools the turn called,
/// or "conversa" when it called none.
pub fn trace_title(name: &str, agent: Option<&str>, tools: &[String]) -> String {
    match name {
        "kalango.turn" | "" if !tools.is_empty() => tools.join(" · "),
        "" => tr("(no root yet)").into(),
        "kalango.turn" => match agent.filter(|a| !train_store::ids::is_hash(a)) {
            Some(a) => trf("conversation of {agent}", &[("agent", a.to_owned())]),
            None => tr("conversation").into(),
        },
        other => other.to_owned(),
    }
}

/// The tools of an opened trace, in the order of their first call.
pub fn detail_tools(d: &TraceDetail) -> Vec<String> {
    let mut obs: Vec<&Observation> = d.observations.iter().collect();
    obs.sort_by_key(|o| o.start_ns);
    let mut out: Vec<String> = Vec::new();
    for o in obs {
        if let Some(t) = &o.tool_name {
            if !out.contains(t) {
                out.push(t.clone());
            }
        }
    }
    out
}

/// How long a span took; one that has no end says so instead of a zero.
fn span_duration(o: &Observation, format: fn(i64) -> String) -> String {
    match o.state {
        SpanState::Ended => format(o.duration_ns()),
        SpanState::Open => tr("in progress").into(),
        SpanState::Interrupted => tr("interrupted").into(),
    }
}

/// The notice over an open trace that did not finish: title, text, and whether it is still running.
pub fn progress_notice(d: &TraceDetail) -> Option<(&'static str, String, bool)> {
    match d.row.state {
        RunState::Done => None,
        RunState::Interrupted => Some((
            tr("Interrupted"),
            tr("The agent stopped before this turn ended (its process closed or went silent). The steps that had arrived stay here, without their content.").into(),
            false,
        )),
        RunState::Running => {
            // the one that started last is what the agent is doing now; the root is open the whole time
            let open = d
                .observations
                .iter()
                .filter(|o| o.state == SpanState::Open && o.parent_id.is_some())
                .max_by_key(|o| o.start_ns);
            let text = match open {
                Some(o) if o.kind == ObsKind::Generation => trf(
                    "The observation \"{name}\" is still generating tokens. The cascade and the counts update by themselves.",
                    &[("name", obs_name(o))],
                ),
                Some(o) => trf(
                    "The observation \"{name}\" has not ended yet. The cascade and the counts update by themselves.",
                    &[("name", obs_name(o))],
                ),
                None if d.observations.iter().any(|o| o.parent_id.is_none() && o.state == SpanState::Ended) => {
                    tr("The root has ended, but some calls arrived without the one they belong to. If it does not arrive in a few minutes, their content is removed.").into()
                }
                None => tr("The root of this turn has not arrived: the agent may still be working (or the root was lost). The cascade and the counts update by themselves.").into(),
            };
            Some((tr("In progress"), text, true))
        }
    }
}

pub fn row_view(it: &ListItem) -> RowView {
    let r = &it.row;
    let edited = it
        .scores
        .iter()
        .any(|s| s.name == "edited" && s.num.unwrap_or(0.0) != 0.0);
    let tokens = r.tok_in + r.tok_out;
    let dur = if r.end_ns > r.start_ns {
        turn_duration(r.end_ns.saturating_sub(r.start_ns))
    } else {
        "—".into()
    };
    let tokens_s = if tokens > 0 {
        thousands(tokens)
    } else {
        "—".into()
    };
    let mut name = trace_title(&r.name, r.agent_id.as_deref(), &it.tools);
    match r.state {
        RunState::Running => name = trf("{name} (in progress)", &[("name", name)]),
        RunState::Interrupted => name = trf("{name} (interrupted)", &[("name", name)]),
        RunState::Done => {}
    }
    RowView {
        id_hex: r.id.to_hex(),
        time: list_time(r.start_ns, now_ns()),
        session: r
            .session_id
            .as_deref()
            .map(short_session)
            .unwrap_or_else(|| "—".into()),
        model: r.model.clone().unwrap_or_else(|| "—".into()),
        meta_line: format!(
            "{} · {} · {} {}",
            list_time(r.start_ns, now_ns()),
            dur,
            tokens_s,
            tr("tok")
        ),
        duration: dur,
        tokens: tokens_s,
        scores: it.scores.iter().map(score_chip).collect(),
        score: score_summary(&it.scores),
        provenance: provenance_chip(r.taint, r.provenance, it.service.as_deref(), edited),
        approval: approval_summary(&it.approvals),
        queue: queue_label(it.queue),
        tainted: !r.taint.is_empty(),
        state: r.state,
        errors: r.err_count > 0,
        name,
    }
}

/// Time window of the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Period {
    Today,
    Days7,
    Days30,
    #[default]
    All,
}

impl Period {
    pub fn label(self) -> &'static str {
        match self {
            Period::Today => tr("today"),
            Period::Days7 => tr("7 days"),
            Period::Days30 => tr("30 days"),
            Period::All => tr("all"),
        }
    }
    pub const ALL: [Period; 4] = [Period::Today, Period::Days7, Period::Days30, Period::All];
}

/// Outside content filter (the segmented control of the list header and the "Local" chip).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TaintFilter {
    #[default]
    Any,
    /// Only traces without outside content.
    Clean,
    /// Only traces with outside content.
    Tainted,
}

/// Every filter of the trace list.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Filters {
    pub period: Period,
    pub model: Option<String>,
    pub tool: Option<String>,
    pub taint: TaintFilter,
    /// Only traces with an item waiting in the approval queue ("Candidatos").
    pub queued: bool,
    pub has_score: bool,
    /// `(score name, minimum value)`.
    pub min_score: Option<(String, f64)>,
    pub incomplete_only: bool,
    pub errors_only: bool,
    pub session: Option<String>,
    pub text: String,
}

impl Filters {
    pub fn to_store(&self, now_ns: i64) -> TraceFilter {
        let from_ns = match self.period {
            Period::Today => Some(local_day_start(now_ns)),
            Period::Days7 => Some(now_ns - 7 * NS_PER_DAY),
            Period::Days30 => Some(now_ns - 30 * NS_PER_DAY),
            Period::All => None,
        };
        let text = self.text.trim();
        TraceFilter {
            from_ns,
            model: self.model.clone(),
            tool: self.tool.clone(),
            session: self.session.clone(),
            min_score: self.min_score.clone(),
            tainted: match self.taint {
                TaintFilter::Any => None,
                TaintFilter::Clean => Some(false),
                TaintFilter::Tainted => Some(true),
            },
            queued: self.queued,
            has_score: self.has_score,
            state: self.incomplete_only.then_some(RunState::Running),
            errors_only: self.errors_only,
            text: (!text.is_empty()).then(|| text.to_owned()),
            ..Default::default()
        }
    }

    /// How many filters are on (the period counts when it is not "all").
    pub fn active(&self) -> usize {
        [
            self.period != Period::All,
            self.model.is_some(),
            self.tool.is_some(),
            self.taint != TaintFilter::Any,
            self.queued,
            self.has_score,
            self.min_score.is_some(),
            self.incomplete_only,
            self.errors_only,
            self.session.is_some(),
            !self.text.trim().is_empty(),
        ]
        .iter()
        .filter(|b| **b)
        .count()
    }
}

/// One line of the call tree with its bar in the cascade.
#[derive(Clone, Debug, PartialEq)]
pub struct TreeRowView {
    pub id: SpanId,
    pub parent: Option<SpanId>,
    pub depth: usize,
    pub name: String,
    pub subtitle: String,
    /// Start of the bar as a fraction of the trace (0..1).
    pub offset: f64,
    /// Width of the bar as a fraction of the trace (0..1, at least a sliver).
    pub width: f64,
    pub tone: Tone,
    pub duration: String,
    pub tokens: String,
    pub has_children: bool,
    pub collapsed: bool,
    pub error: bool,
    /// Still under way, with nothing inside it: its bar is drawn lighter, as it has no end yet.
    pub running: bool,
}

/// The time span the cascade covers: from the earliest start to the latest end of the trace and its observations.
pub fn trace_span(detail: &TraceDetail) -> (i64, i64) {
    let mut a = detail.row.start_ns;
    let mut b = detail.row.end_ns;
    for o in &detail.observations {
        if o.start_ns > 0 {
            a = a.min(o.start_ns);
        }
        b = b.max(o.end_ns);
    }
    if detail.row.state == RunState::Running {
        // a span still open reaches now
        b = b.max(now_ns());
    }
    if b <= a {
        b = a + 1;
    }
    (a, b)
}

fn obs_tone(o: &Observation) -> Tone {
    if o.level == Level::Error {
        return Tone::Error;
    }
    match o.kind {
        ObsKind::Generation => Tone::Accent,
        ObsKind::Tool => match o.approval {
            Some(Approval::Asked | Approval::Approved | Approval::Denied) => Tone::Warn,
            _ => Tone::Ok,
        },
        ObsKind::Event => Tone::Info,
        ObsKind::Span | ObsKind::Agent => Tone::Muted,
    }
}

/// `leitura` / `escrita`, from `tool_read_only` (never from the agent's level, which is something else).
pub fn access_label(o: &Observation) -> Option<&'static str> {
    o.access()
        .map(|a| if a == "read" { tr("read") } else { tr("write") })
}

fn obs_name(o: &Observation) -> String {
    match o.kind {
        ObsKind::Tool => o.tool_name.clone().unwrap_or_else(|| o.name.clone()),
        _ => o.name.clone(),
    }
}

fn obs_subtitle(o: &Observation, agent: Option<&str>) -> String {
    match o.kind {
        ObsKind::Generation => o.model.clone().unwrap_or_else(|| tr("model").into()),
        ObsKind::Tool => {
            let mut parts = vec![tr("tool").to_owned()];
            if let Some(a) = access_label(o) {
                parts.push(a.to_owned());
            }
            if matches!(
                o.approval,
                Some(Approval::Asked | Approval::Approved | Approval::Denied)
            ) {
                parts.push(tr("approval").to_owned());
            }
            parts.join(" · ")
        }
        ObsKind::Event => tr("event").into(),
        ObsKind::Agent => tr("agent").into(),
        ObsKind::Span => {
            if o.parent_id.is_none() {
                agent
                    .map(str::to_owned)
                    .unwrap_or_else(|| tr("agent").into())
            } else {
                tr("step").into()
            }
        }
    }
}

/// Flattens the call tree (sorted by start) into rows, skipping the children of collapsed nodes.
pub fn flatten_tree(detail: &TraceDetail, collapsed: &HashSet<SpanId>) -> Vec<TreeRowView> {
    let (a, b) = trace_span(detail);
    let span = (b - a) as f64;
    let agent = detail.row.agent_id.as_deref();
    let trace_tokens = detail.row.tok_in + detail.row.tok_out;
    let mut out = Vec::new();
    #[allow(clippy::too_many_arguments)]
    fn walk(
        n: &TreeNode,
        depth: usize,
        a: i64,
        span: f64,
        agent: Option<&str>,
        trace_tokens: i64,
        collapsed: &HashSet<SpanId>,
        out: &mut Vec<TreeRowView>,
    ) {
        let o = &n.obs;
        let start = if o.start_ns > 0 { o.start_ns } else { a };
        let offset = ((start - a) as f64 / span).clamp(0.0, 1.0);
        let len = match o.state {
            SpanState::Ended => o.duration_ns() as f64 / span,
            // open until now, or until the last thing the trace is known to have done
            SpanState::Open | SpanState::Interrupted => 1.0 - offset,
        };
        let width = len.clamp(0.004, 1.0 - offset.min(0.996));
        let mut tokens = o.usage_in + o.usage_out;
        if o.parent_id.is_none() && matches!(o.kind, ObsKind::Span | ObsKind::Agent) {
            // the root of the turn shows the turn's total (its own usage included), as the design's agent row
            tokens = trace_tokens;
        }
        let is_collapsed = collapsed.contains(&o.id);
        out.push(TreeRowView {
            id: o.id,
            parent: o.parent_id,
            depth,
            name: obs_name(o),
            subtitle: obs_subtitle(o, agent),
            offset,
            width,
            tone: obs_tone(o),
            // tenths of a second like the list (the design's "0,3 s"), milliseconds only below 0,1 s
            duration: span_duration(o, turn_duration),
            tokens: if tokens > 0 {
                thousands(tokens)
            } else if o.state == SpanState::Open && o.kind == ObsKind::Generation {
                "…".into()
            } else {
                "—".into()
            },
            has_children: !n.children.is_empty(),
            collapsed: is_collapsed,
            error: o.level == Level::Error,
            running: o.state == SpanState::Open && n.children.is_empty(),
        });
        if !is_collapsed {
            for c in &n.children {
                walk(c, depth + 1, a, span, agent, trace_tokens, collapsed, out);
            }
        }
    }
    for root in build_tree(&detail.observations) {
        walk(&root, 0, a, span, agent, trace_tokens, collapsed, &mut out);
    }
    out
}

/// What the observation card shows in place of (or as) the content.
#[derive(Clone, Debug, PartialEq)]
pub enum ContentView {
    /// Recorded in content mode: the input and output blocks.
    Shown {
        input: Vec<Block>,
        output: Vec<Block>,
        /// Some block was cut to [`PREVIEW_CHARS`] (the "Expandir tudo" button).
        truncated: bool,
        /// Total characters of the input and output.
        chars: usize,
    },
    /// The producer sent metadata only: no text was ever stored. `facts` are what it did send (lengths, sizes).
    MetadataOnly { facts: Vec<(String, String)> },
    /// The call was marked secret: nothing of its content was kept.
    Secret,
    /// The span has not ended: its content comes with its end.
    Pending,
    /// The turn was cut before its end, so its content is hidden (and erased after the grace).
    Cut,
    /// It does not descend from the root of the turn, so its content was not kept; how many of the trace are like that.
    Outside(usize),
    /// The call it belongs to did not arrive yet: its content is not shown until it does.
    Waiting,
    /// Content mode, but nothing was stored for this observation.
    Empty,
}

/// A piece of content: a message (`user`, `assistant`, `tool`…) or a tool's arguments or result.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub label: String,
    pub text: String,
    /// Characters of the whole piece (more than `text` holds when it was cut).
    pub total: usize,
    /// `text` is a preview of the piece (see [`shown_chars`]).
    pub cut: bool,
}

impl Block {
    /// The label is the plain default (`argumentos`, `resultado`, `mensagem`, `resposta`): a lone block of its section
    /// does not need it.
    pub fn default_label(&self) -> bool {
        [tr("arguments"), tr("result"), tr("message"), tr("answer")].contains(&self.label.as_str())
    }
}

/// How much of a long block is shown before "Expandir tudo" (the design's "mostrando os primeiros 600").
pub const PREVIEW_CHARS: usize = 600;

/// A tool call ↔ result link, for the card ("recebeu o resultado de …" / "resultado usado por …").
#[derive(Clone, Debug, PartialEq)]
pub struct LinkView {
    pub target: SpanId,
    pub text: String,
}

/// The observation card.
#[derive(Clone, Debug, PartialEq)]
pub struct ObsView {
    pub id: SpanId,
    pub title: String,
    pub kind: String,
    pub content: ContentView,
    /// Label → value (tokens, latency, model, access, level, finish reason, status).
    pub facts: Vec<(String, String)>,
    /// The approval line (`aprovada pela pessoa em 1,2 s`), when the call asked.
    pub approval: Option<String>,
    pub chips: Vec<Chip>,
    pub links: Vec<LinkView>,
}

/// How many passages of the request the person pasted (`metadata.paste_ranges` of the trace), when there are any.
pub fn paste_count(detail: &TraceDetail) -> Option<usize> {
    detail
        .trace
        .metadata
        .get("paste_ranges")
        .and_then(Value::as_array)
        .map(Vec::len)
        .filter(|n| *n > 0)
}

/// The privacy mode the producer used for a trace (`content`, `metadata`, `none`); unknown counts as metadata.
pub fn privacy_mode(detail: &TraceDetail) -> &str {
    detail
        .trace
        .metadata
        .get("privacy_mode")
        .and_then(Value::as_str)
        .unwrap_or("metadata")
}

/// How much of a block longer than [`PREVIEW_CHARS`] the card shows before "Expandir tudo": about a line, as the
/// design's "Lorem ipsum dolor sit amet, consectetur adipiscing elit...".
pub const LARGE_PREVIEW_CHARS: usize = 56;

/// A long block's preview: its first [`LARGE_PREVIEW_CHARS`], back to the last whole word, without the punctuation
/// before the cut, then `...`.
fn cut(text: &str, expanded: bool) -> (String, bool) {
    if expanded || text.chars().count() <= PREVIEW_CHARS {
        return (text.to_owned(), false);
    }
    let head: String = text.chars().take(LARGE_PREVIEW_CHARS).collect();
    let mid_word = text
        .chars()
        .nth(LARGE_PREVIEW_CHARS)
        .is_some_and(|c| !c.is_whitespace());
    let head = match head.rfind(char::is_whitespace) {
        Some(i) if mid_word => &head[..i],
        _ => head.as_str(),
    };
    let head = head.trim_end_matches(|c: char| c.is_whitespace() || c.is_ascii_punctuation());
    (format!("{head}..."), true)
}

/// How many characters of its piece a cut block shows (its text without the closing `...`).
pub fn shown_chars(block: &Block) -> usize {
    block
        .text
        .strip_suffix("...")
        .filter(|_| block.cut)
        .unwrap_or(&block.text)
        .chars()
        .count()
}

fn role_label(role: &str) -> String {
    match role {
        "system" => tr("system").into(),
        "user" => tr("person").into(),
        "assistant" => tr("assistant").into(),
        "tool" => tr("tool result").into(),
        other => other.to_owned(),
    }
}

/// Blocks of a stored input/output: a JSON array of messages (`{role, content}`) or choices (`{message}`) becomes
/// one block per element; anything else is one block.
fn blocks(raw: &str, default_label: &str, expanded: bool, truncated: &mut bool) -> Vec<Block> {
    let mut out = Vec::new();
    let mut push = |label: String, text: &str| {
        let (t, cut_) = cut(text, expanded);
        *truncated |= cut_;
        out.push(Block {
            label,
            text: t,
            total: text.chars().count(),
            cut: cut_,
        });
    };
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Array(items)) => {
            for it in items {
                match &it {
                    Value::String(s) => match serde_json::from_str::<Value>(s) {
                        Ok(inner @ Value::Object(_)) => {
                            message_block(&inner, default_label, &mut push)
                        }
                        _ => push(default_label.to_owned(), s),
                    },
                    Value::Object(_) => message_block(&it, default_label, &mut push),
                    other => push(default_label.to_owned(), &other.to_string()),
                }
            }
        }
        _ => push(default_label.to_owned(), raw),
    }
    out
}

fn message_block(m: &Value, default_label: &str, push: &mut impl FnMut(String, &str)) {
    let role = m.get("role").and_then(Value::as_str);
    let text = m
        .get("content")
        .map(|c| match c {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        })
        .or_else(|| {
            m.get("message").map(|c| match c {
                Value::String(s) => match serde_json::from_str::<Value>(s) {
                    Ok(v) => v
                        .get("content")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| s.clone()),
                    Err(_) => s.clone(),
                },
                other => other.to_string(),
            })
        })
        .unwrap_or_else(|| m.to_string());
    let mut label = role
        .map(role_label)
        .unwrap_or_else(|| default_label.to_owned());
    if let Some(p) = m.get("provenance").and_then(Value::as_str) {
        if p.starts_with("external") {
            label = format!("{label} · {}", tr("outside content"));
        }
    }
    push(label, &text);
}

fn metadata_facts(o: &Observation) -> Vec<(String, String)> {
    let mut facts = Vec::new();
    let attrs = o.metadata.get("attrs");
    let get = |k: &str| attrs.and_then(|a| a.get(k));
    for (key, label) in [
        ("kalango.input.length", tr("input length")),
        ("kalango.output.length", tr("output length")),
        ("kalango.content.length", tr("content length")),
    ] {
        if let Some(n) = get(key).and_then(Value::as_i64) {
            facts.push((
                label.to_owned(),
                trf("{n} characters", &[("n", thousands(n))]),
            ));
        }
    }
    for (key, label) in [
        ("kalango.input.length_bucket", tr("input size")),
        ("kalango.output.length_bucket", tr("output size")),
        ("kalango.content.length_bucket", tr("content size")),
    ] {
        if let Some(b) = get(key).and_then(Value::as_str) {
            facts.push((label.to_owned(), b.replace("KiB", "\u{a0}KiB")));
        }
    }
    if let Some(n) = get("kalango.input.omitted_messages").and_then(Value::as_i64) {
        facts.push((tr("messages left out").to_owned(), thousands(n)));
    }
    facts
}

/// Whether the person undid this observation or its turn: `undo` scores (the ingest makes one from `kalango.undo`
/// and from the `undo` signal), `None` when nothing says either way.
fn undo_state(detail: &TraceDetail, o: &Observation) -> Option<bool> {
    let mut state = None;
    for s in &detail.scores {
        if s.name != "undo" || s.observation_id.is_some_and(|id| id != o.id) {
            continue;
        }
        match s.value.as_f64() {
            Some(v) if v != 0.0 => return Some(true),
            Some(_) => state = Some(false),
            None => {}
        }
    }
    state
}

fn approval_line(o: &Observation, undo: Option<bool>) -> Option<String> {
    // when the person answered: the call waits for the answer from its start
    let answered = o
        .metadata
        .get("attrs")
        .and_then(|a| a.get("kalango.approval.latency_ms"))
        .and_then(Value::as_i64)
        .map(|ms| clock(o.start_ns + ms * 1_000_000));
    let auto = o.metadata.get("approval_auto").and_then(Value::as_bool) == Some(true);
    let mut s = match o.approval? {
        Approval::None => tr("did not need approval").to_owned(),
        Approval::Asked => tr("asked the person; no answer (or it expired)").to_owned(),
        Approval::Approved if auto => tr("approved automatically (policy)").to_owned(),
        Approval::Approved => match &answered {
            Some(t) => trf("approved by the person at {time}", &[("time", t.clone())]),
            None => tr("approved by the person").to_owned(),
        },
        Approval::Denied => match &answered {
            Some(t) => trf("denied by the person at {time}", &[("time", t.clone())]),
            None => tr("denied by the person").to_owned(),
        },
    };
    match undo {
        Some(true) => s = format!("{s} · {}", tr("undone later")),
        Some(false) if o.approval != Some(Approval::None) => {
            s = format!("{s} · {}", tr("without \"undo\""))
        }
        _ => {}
    }
    Some(s)
}

thread_local! {
    /// The curation's personal-data cleaning, built once (its patterns are compiled on first use).
    static SCRUBBER: std::cell::OnceCell<train_curate::PiiScrubber> = const { std::cell::OnceCell::new() };
}

/// The "Limpo" form of one observation's `texts` (its input and output, numbered together as one item): exactly what
/// the curation's personal-data cleaning writes into the dataset (`<EMAIL_1>` markers; JSON scrubbed decoded and
/// serialized again). Never rebuilt piece by piece: a piece cleaned out of its context can leave part of a secret in
/// clear (`senha: ana@x.com!segredo9`).
///
/// A JSON text comes back from the cleaning re-serialized (keys sorted, no spaces); it is shown in the stored
/// layout instead (its key order and spacing, as "Bruto" shows it) with every value taken from the cleaning's own
/// output: only whitespace and punctuation come from the stored text, and a key only when the cleaning kept it as it
/// was. Anything that does not line up shows the cleaning's output as it is.
pub fn clean_texts(texts: &[&str]) -> Vec<String> {
    SCRUBBER.with(|cell| {
        let sc = cell.get_or_init(|| train_curate::PiiScrubber::new().with_system_identity());
        let cleaned = sc.scrub_texts(texts).0;
        texts
            .iter()
            .zip(cleaned)
            .map(|(raw, c)| match serde_json::from_str::<Value>(&c) {
                Ok(v) if v.is_object() || v.is_array() => in_stored_layout(raw, &v).unwrap_or(c),
                _ => c,
            })
            .collect()
    })
}

/// `clean` written in the layout of `raw` (the same JSON before cleaning): whitespace and punctuation of `raw`, keys of
/// `raw` that `clean` has unchanged, every value from `clean`. `None` when the two do not line up.
fn in_stored_layout(raw: &str, clean: &Value) -> Option<String> {
    let mut r = Relay {
        s: raw,
        i: 0,
        out: String::with_capacity(raw.len()),
    };
    r.value(clean)?;
    r.space();
    (r.i == raw.len()).then_some(r.out)
}

struct Relay<'a> {
    s: &'a str,
    i: usize,
    out: String,
}

impl Relay<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.as_bytes().get(self.i).copied()
    }

    /// Copies the whitespace at the cursor.
    fn space(&mut self) {
        while let Some(c) = self.s[self.i..]
            .chars()
            .next()
            .filter(|c| c.is_whitespace())
        {
            self.out.push(c);
            self.i += c.len_utf8();
        }
    }

    /// Copies one structural byte (`{`, `:`, `,`…) if it is the one at the cursor.
    fn punct(&mut self, b: u8) -> Option<()> {
        (self.peek()? == b).then(|| {
            self.out.push(b as char);
            self.i += 1;
        })
    }

    /// The end (past the closing quote) of the JSON string at the cursor.
    fn string_end(&self) -> Option<usize> {
        let b = self.s.as_bytes();
        let mut j = self.i + 1;
        while j < b.len() {
            match b[j] {
                b'\\' => j += 2,
                b'"' => return Some(j + 1),
                _ => j += 1,
            }
        }
        None
    }

    fn value(&mut self, clean: &Value) -> Option<()> {
        self.space();
        match self.peek()? {
            b'{' => {
                let Value::Object(m) = clean else { return None };
                self.punct(b'{')?;
                self.space();
                if self.punct(b'}').is_some() {
                    return m.is_empty().then_some(());
                }
                let mut seen = 0;
                loop {
                    self.space();
                    if self.peek()? != b'"' {
                        return None;
                    }
                    let end = self.string_end()?;
                    let key: String = serde_json::from_str(&self.s[self.i..end]).ok()?;
                    let v = m.get(&key)?;
                    self.out.push_str(&serde_json::to_string(&key).ok()?);
                    self.i = end;
                    self.space();
                    self.punct(b':')?;
                    self.value(v)?;
                    seen += 1;
                    self.space();
                    if self.punct(b',').is_none() {
                        self.punct(b'}')?;
                        return (seen == m.len()).then_some(());
                    }
                }
            }
            b'[' => {
                let Value::Array(a) = clean else { return None };
                self.punct(b'[')?;
                self.space();
                if self.punct(b']').is_some() {
                    return a.is_empty().then_some(());
                }
                let mut k = 0;
                loop {
                    self.value(a.get(k)?)?;
                    k += 1;
                    self.space();
                    if self.punct(b',').is_none() {
                        self.punct(b']')?;
                        return (k == a.len()).then_some(());
                    }
                }
            }
            c => {
                // a scalar: skipped in the stored text, written from the cleaning
                let end = if c == b'"' {
                    self.string_end()?
                } else {
                    let rest = &self.s[self.i..];
                    self.i
                        + rest
                            .find(|ch: char| ch.is_whitespace() || matches!(ch, ',' | ']' | '}'))
                            .unwrap_or(rest.len())
                };
                if end == self.i {
                    return None;
                }
                self.i = end;
                self.out.push_str(&serde_json::to_string(clean).ok()?);
                Some(())
            }
        }
    }
}

/// Splits a cleaned text into plain runs (`false`) and the cleaning's markers (`true`: `<EMAIL_1>`, `<USER>`), for
/// the markers to show as chips.
pub fn marker_runs(text: &str) -> Vec<(bool, &str)> {
    let mut out = Vec::new();
    let mut plain = 0;
    let mut i = 0;
    let b = text.as_bytes();
    while i < b.len() {
        if b[i] == b'<' {
            let mut j = i + 1;
            while j < b.len()
                && (b[j].is_ascii_uppercase() || b[j].is_ascii_digit() || b[j] == b'_')
            {
                j += 1;
            }
            if j < b.len() && b[j] == b'>' && j > i + 1 && b[i + 1].is_ascii_uppercase() {
                if plain < i {
                    out.push((false, &text[plain..i]));
                }
                out.push((true, &text[i..=j]));
                i = j + 1;
                plain = i;
                continue;
            }
        }
        i += 1;
    }
    if plain < b.len() {
        out.push((false, &text[plain..]));
    }
    out
}

/// A piece of content in chunks of `per` words, as the design lays long or marked content out (each chunk a text of
/// its own, the chunks apart): a space or a no-break space ends a word; the words of a chunk keep the space between
/// them, the space between two chunks goes (the layout's gap takes its place).
pub fn word_chunks(text: &str, per: usize) -> Vec<String> {
    let mut words: Vec<(Option<char>, String)> = Vec::new();
    let mut cur = String::new();
    let mut before = None;
    for c in text.chars() {
        if c == ' ' || c == NBSP {
            if !cur.is_empty() {
                words.push((before, std::mem::take(&mut cur)));
            }
            before = Some(c);
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        words.push((before, cur));
    }
    words
        .chunks(per.max(1))
        .map(|chunk| {
            let mut s = String::new();
            for (k, (sep, w)) in chunk.iter().enumerate() {
                if k > 0 {
                    s.push(sep.unwrap_or(' '));
                }
                s.push_str(w);
            }
            s
        })
        .collect()
}

/// The card of one observation of `detail`, content as stored. `expanded` shows long content whole.
#[cfg(test)]
pub fn observation_view(detail: &TraceDetail, id: SpanId, expanded: bool) -> Option<ObsView> {
    observation_view_as(detail, id, expanded, false)
}

/// The card of one observation of `detail`; with `clean`, the content as the personal-data cleaning leaves it
/// ("Limpo", see [`clean_texts`]).
pub fn observation_view_as(
    detail: &TraceDetail,
    id: SpanId,
    expanded: bool,
    clean: bool,
) -> Option<ObsView> {
    let o = detail.observations.iter().find(|o| o.id == id)?;
    let mode = privacy_mode(detail);
    let secret = o.metadata.get("content_omitted").and_then(Value::as_str) == Some("secret");
    let result_secret = o.metadata.get("result_omitted").and_then(Value::as_str) == Some("secret");
    let content = if mode != "content" {
        // never show text from a metadata-only trace, whatever is in the row
        ContentView::MetadataOnly {
            facts: metadata_facts(o),
        }
    } else if secret {
        ContentView::Secret
    } else if o.state == SpanState::Open {
        ContentView::Pending
    } else if o.metadata.get("content_omitted").and_then(Value::as_str) == Some("interrupted") {
        ContentView::Cut
    } else if o.metadata.get("content_omitted").and_then(Value::as_str) == Some("outside_turn") {
        ContentView::Outside(detail.outside())
    } else if o.metadata.get("content_omitted").and_then(Value::as_str) == Some("waiting_parent") {
        ContentView::Waiting
    } else {
        let mut truncated = false;
        let (in_label, out_label) = if o.kind == ObsKind::Tool {
            (tr("arguments"), tr("result"))
        } else {
            (tr("message"), tr("answer"))
        };
        let (raw_in, raw_out) = (o.input.as_deref(), o.output.as_deref());
        let cleaned = clean.then(|| clean_texts(&[raw_in.unwrap_or(""), raw_out.unwrap_or("")]));
        let (src_in, src_out) = match &cleaned {
            Some(c) => (
                raw_in.map(|_| c[0].as_str()),
                raw_out.map(|_| c[1].as_str()),
            ),
            None => (raw_in, raw_out),
        };
        let input = src_in
            .map(|s| blocks(s, in_label, expanded, &mut truncated))
            .unwrap_or_default();
        let mut output = src_out
            .map(|s| blocks(s, out_label, expanded, &mut truncated))
            .unwrap_or_default();
        if result_secret && output.is_empty() {
            let text = tr("(secret result: not kept)").to_owned();
            output.push(Block {
                label: out_label.to_owned(),
                total: text.chars().count(),
                text,
                cut: false,
            });
        }
        let chars = o.input.as_deref().map_or(0, |s| s.chars().count())
            + o.output.as_deref().map_or(0, |s| s.chars().count());
        if input.is_empty() && output.is_empty() {
            ContentView::Empty
        } else {
            ContentView::Shown {
                input,
                output,
                truncated,
                chars,
            }
        }
    };
    let mut facts: Vec<(String, String)> = Vec::new();
    facts.push((tr("duration").into(), span_duration(o, duration)));
    if o.usage_in > 0 || o.usage_out > 0 {
        facts.push((
            tr("tokens (in / out)").into(),
            format!("{} / {}", thousands(o.usage_in), thousands(o.usage_out)),
        ));
        if o.usage_out > 0 && o.duration_ns() > 0 {
            let tps = o.usage_out as f64 / (o.duration_ns() as f64 / 1e9);
            facts.push((tr("tokens/s").into(), decimal(tps, 0)));
        }
    }
    if let Some(m) = &o.model {
        facts.push((tr("model").into(), m.clone()));
    }
    if let Some(a) = access_label(o) {
        facts.push((tr("access").into(), a.into()));
    }
    if let Some(l) = &o.tool_level {
        facts.push((tr("level (agent)").into(), l.clone()));
    }
    if let Some(f) = &o.finish_reason {
        facts.push((tr("finish").into(), f.clone()));
    }
    if let Some(p) = &o.prompt_name {
        let v = o
            .prompt_version
            .map(|v| format!(" v{v}"))
            .unwrap_or_default();
        facts.push((tr("prompt").into(), format!("{p}{v}")));
    }
    match o.level {
        Level::Error => {
            let why = o
                .status_message
                .clone()
                .or_else(|| {
                    o.metadata
                        .get("error_type")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| tr("error").into());
            facts.push((tr("status").into(), why));
        }
        Level::Warning => facts.push((tr("status").into(), tr("warning").into())),
        Level::Default => {}
    }
    let mut chips = Vec::new();
    match o.provenance {
        Provenance::External(k) => {
            chips.push(Chip::new(external_kind(k), Tone::Error).icon("alert"))
        }
        Provenance::User => {
            chips.push(Chip::new(tr("typed by the person"), Tone::Ok).icon("check"))
        }
        Provenance::Agent => {
            chips.push(Chip::new(tr("generated by the model"), Tone::Ok).icon("check"))
        }
        Provenance::ToolLocal => chips.push(Chip::new(tr("your files"), Tone::Ok).icon("check")),
        Provenance::Unknown => chips.push(Chip::new(tr("unknown provenance"), Tone::Neutral)),
    }
    let mut seen: HashSet<ExternalKind> = HashSet::new();
    if let Provenance::External(k) = o.provenance {
        seen.insert(k);
    }
    for k in o.taint.union(o.intro_taint).kinds() {
        if seen.insert(k) {
            chips.push(
                Chip::new(
                    trf("context: {kind}", &[("kind", external_kind(k).to_owned())]),
                    Tone::Error,
                )
                .icon("alert"),
            );
        }
    }
    let mut links = Vec::new();
    for l in &detail.tool_links {
        if l.consumer == o.id {
            links.push(LinkView {
                target: l.tool_span,
                text: trf(
                    "received the result of {tool}",
                    &[(
                        "tool",
                        l.tool_name.clone().unwrap_or_else(|| l.call_id.clone()),
                    )],
                ),
            });
        }
        if l.tool_span == o.id {
            links.push(LinkView {
                target: l.consumer,
                text: trf(
                    "result used by {call}",
                    &[("call", l.consumer_name.clone())],
                ),
            });
        }
    }
    Some(ObsView {
        id: o.id,
        title: obs_name(o),
        kind: obs_subtitle(o, detail.row.agent_id.as_deref()),
        content,
        facts,
        approval: approval_line(o, undo_state(detail, o)),
        chips,
        links,
    })
}

/// The inspector's "Metadados" card.
pub fn inspector(d: &Detail) -> Vec<(String, String)> {
    let det = &d.detail;
    let r = &det.row;
    let mut kv: Vec<(String, String)> =
        vec![(tr("ID").into(), format!("tr_{}", short_hex(&r.id.to_hex())))];
    if let Some(s) = &r.session_id {
        let v = match d.session_traces {
            Some(n) => trf(
                "{session} ({n} traces)",
                &[("session", short_session(s)), ("n", thousands(n))],
            ),
            None => short_session(s),
        };
        kv.push((tr("Session").into(), v));
    }
    kv.push((tr("Start").into(), clock(r.start_ns)));
    if let Some(a) = &r.agent_id {
        kv.push((tr("Agent").into(), a.clone()));
    }
    let mut models: Vec<String> = Vec::new();
    let mut tools: Vec<String> = Vec::new();
    let mut prompts: Vec<String> = Vec::new();
    for o in &det.observations {
        if let Some(m) = &o.model {
            if !models.contains(m) {
                models.push(m.clone());
            }
        }
        if let Some(t) = &o.tool_name {
            if !tools.contains(t) {
                tools.push(t.clone());
            }
        }
        if let Some(p) = &o.prompt_name {
            let s = match o.prompt_version {
                Some(v) => format!("{p} v{v}"),
                None => p.clone(),
            };
            if !prompts.contains(&s) {
                prompts.push(s);
            }
        }
    }
    // the model with the release of the agent that called it (`LFM3-1.7B · kalango-assist-v2`)
    let release = det.trace.release.clone();
    match (models.is_empty(), &release) {
        (false, Some(rel)) => {
            kv.push((tr("Model").into(), format!("{} · {rel}", models.join(", "))))
        }
        (false, None) => kv.push((tr("Model").into(), models.join(", "))),
        (true, Some(rel)) => kv.push((tr("Release").into(), rel.clone())),
        (true, None) => {}
    }
    if !tools.is_empty() {
        kv.push((tr("Tools").into(), tools.join(", ")));
    }
    let prov = if r.taint.is_empty() {
        tr("local").to_owned()
    } else {
        let kinds: Vec<&str> = r.taint.kinds().into_iter().map(external_kind).collect();
        trf("outside: {kinds}", &[("kinds", kinds.join(", "))])
    };
    kv.push((tr("Provenance").into(), prov));
    // what the person pasted into the request: where (character ranges), never what
    if let Some(n) = paste_count(det) {
        let v = if n == 1 {
            tr("1 pasted passage").to_owned()
        } else {
            trf("{n} pasted passages", &[("n", thousands(n as i64))])
        };
        kv.push((tr("Pasted").into(), v));
    }
    if !prompts.is_empty() {
        kv.push((tr("Prompt").into(), prompts.join(" · ")));
    }
    // the recording mode is said when it kept less than everything (the observation card shows the content otherwise)
    match privacy_mode(det) {
        "content" => {}
        "none" => kv.push((tr("Recording").into(), tr("structure only").into())),
        _ => kv.push((tr("Recording").into(), tr("metadata only").into())),
    }
    if !r.tags.is_empty() {
        kv.push((tr("Tags").into(), r.tags.join(", ")));
    }
    kv
}

/// What the curation makes of an opened trace under the person's collection `rules` (the inspector's "Candidato"
/// card and the "Usar como candidato" button): whether it makes a candidate, and why in words.
pub fn candidate_view(
    d: &TraceDetail,
    rules: &train_store::rules::CollectionRules,
) -> (bool, &'static str) {
    use train_curate::candidates::{extract, Signals, Skip};
    let ex = extract(d, rules, &[]);
    if !ex.sft.is_empty() {
        let sig = Signals::of(d);
        let tools = d.observations.iter().any(|o| o.kind == ObsKind::Tool);
        return (
            true,
            if tools && sig.approval == Some(true) && !sig.undo {
                tr("Eligible for tool-call SFT: approved and without \"undo\". It goes to cleaning and then to the approval queue.")
            } else {
                tr("Eligible for SFT. It goes to cleaning and then to the approval queue.")
            },
        );
    }
    if !ex.kto.is_empty() {
        return (
            true,
            tr("Eligible for KTO: the person's decision on a tool call. It goes to cleaning and then to the approval queue."),
        );
    }
    let why = match ex.skipped.first() {
        Some(Skip::Rule(_)) if !d.row.taint.is_empty() => tr("This trace has outside content: curation leaves it out by default (risk of hidden instructions). Including it will need an explicit action per item."),
        Some(Skip::Rule(_)) => tr("The collection rules leave this trace out."),
        Some(Skip::Error) => tr("Not a candidate: a step of this turn failed."),
        Some(Skip::Undone) => tr("Not a candidate: the person undid, denied or disliked this turn."),
        Some(Skip::DeniedTool) => tr("Not a candidate: the person denied a tool call."),
        Some(Skip::NoContent) => tr("Not a candidate: recorded without content."),
        Some(Skip::Incomplete) => tr("Not a candidate yet: the turn has not finished arriving."),
        None => tr("Nothing in this trace makes a candidate under the collection rules."),
    };
    (false, why)
}

/// The header line of an opened trace: `14:32:08 · sessão 41c2 · LFM3-1.7B · 1 240 tokens · 3,8 s`.
pub fn detail_subtitle(d: &TraceDetail) -> String {
    let r = &d.row;
    let mut parts = vec![clock(r.start_ns)];
    if let Some(s) = &r.session_id {
        parts.push(trf("session {id}", &[("id", short_session(s))]));
    }
    if let Some(m) = &r.model {
        parts.push(m.clone());
    }
    let t = r.tok_in + r.tok_out;
    if t > 0 {
        parts.push(trf("{n} tokens", &[("n", thousands(t))]));
    }
    if r.end_ns > r.start_ns {
        parts.push(duration(r.end_ns.saturating_sub(r.start_ns)));
    }
    parts.join(" · ")
}

#[cfg(test)]
mod stored_layout {
    use super::*;

    #[test]
    fn the_clean_view_keeps_the_stored_layout_and_only_the_cleaned_values() {
        let out = clean_texts(&[
            r#"{"para": "ana@exemplo.com", "assunto": "Relatório", "n": 2}"#,
            r#"{"ok": true, "id": "msg-0192"}"#,
        ]);
        assert_eq!(
            out[0],
            r#"{"para": "<EMAIL_1>", "assunto": "Relatório", "n": 2}"#
        );
        assert_eq!(out[1], r#"{"ok": true, "id": "msg-0192"}"#);
        // a value under a sensitive key goes whole, in the stored place
        let out = clean_texts(&[r#"{"senha": "ana@x.com!segredo9", "x": [1, "b"]}"#]);
        assert_eq!(out[0], r#"{"senha": "<SECRET_1>", "x": [1, "b"]}"#);
        // what does not line up shows the cleaning's own output
        assert_eq!(
            in_stored_layout(r#"{"a": 1}"#, &serde_json::json!({"b": 1})),
            None
        );
        assert_eq!(
            in_stored_layout(r#"{"a": 1} x"#, &serde_json::json!({"a": 1})),
            None
        );
    }
}
