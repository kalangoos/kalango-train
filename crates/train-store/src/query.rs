//! Consultas do explorador: lista de rastros, árvore de observações, agregações, busca de texto.

use crate::live::RunState;
use crate::{json_parse, Result, Store, StoreError};
use rusqlite::{params_from_iter, types::Value, Row};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use train_core::{
    Approval, ExternalKind, Level, ObsKind, Observation, Provenance, Score, ScoreSource,
    ScoreValue, SpanId, SpanState, Taint, Trace, TraceId,
};

#[derive(Clone, Debug, Default)]
pub struct TraceFilter {
    pub from_ns: Option<i64>,
    pub to_ns: Option<i64>,
    pub tool: Option<String>,
    pub model: Option<String>,
    pub tag: Option<String>,
    pub session: Option<String>,
    pub agent: Option<String>,
    /// `(nome da pontuação, valor mínimo)`.
    pub min_score: Option<(String, f64)>,
    pub max_score: Option<(String, f64)>,
    pub tainted: Option<bool>,
    pub errors_only: bool,
    /// Só rastros com ao menos uma pontuação (de qualquer nome e origem).
    pub has_score: bool,
    /// Só rastros com um item à espera na fila de aprovação (candidato, limpo ou não).
    pub queued: bool,
    /// `Some(true)` = só rastros sem span raiz; `Some(false)` = só completos.
    pub incomplete: Option<bool>,
    /// Only the traces in this state (running, interrupted or done).
    pub state: Option<RunState>,
    /// Busca de texto (FTS5). Veja [`fts_query`] para a sintaxe segura.
    pub text: Option<String>,
}

/// Cursor de paginação por chave: `(start_ns, tid)` do último item da página anterior.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cursor(pub i64, pub i64);

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TraceRow {
    pub tid: i64,
    pub id: TraceId,
    pub name: String,
    pub session_id: Option<String>,
    pub agent_id: Option<String>,
    pub start_ns: i64,
    pub end_ns: i64,
    pub model: Option<String>,
    pub obs_count: i64,
    pub err_count: i64,
    pub tok_in: i64,
    pub tok_out: i64,
    pub cost: f64,
    pub provenance: Provenance,
    pub taint: Taint,
    pub tags: Vec<String>,
    /// `true` enquanto o span raiz não chegou (ou se nunca chegar): rastro incompleto.
    pub incomplete: bool,
    /// Running, interrupted (it will not finish) or done, at the moment of the read.
    pub state: RunState,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Page {
    pub rows: Vec<TraceRow>,
    pub next: Option<Cursor>,
}

/// Transforma texto livre numa consulta FTS5 segura: cada palavra vira um termo entre aspas (AND implícito).
/// Evita erro de sintaxe com entrada hostil (`"`, `*`, `NEAR`, `:`…).
pub fn fts_query(text: &str) -> Option<String> {
    let terms: Vec<String> = text
        .split_whitespace()
        .map(|w| w.replace('"', ""))
        .filter(|w| !w.is_empty())
        .take(16)
        .map(|w| format!("\"{w}\""))
        .collect();
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" "))
    }
}

/// `{title}` is filled by [`Store::trace_cols`].
const TRACE_COLS: &str =
    "t.tid, t.id, {title}, t.session_id, t.agent_id, t.start_ns, t.end_ns, t.model, t.obs_count, \
     t.err_count, t.tok_in, t.tok_out, t.cost, t.provenance, t.taint, CASE WHEN t.withheld != 0 THEN '[]' ELSE t.tags END, t.has_root, t.run_state";

fn trace_row(r: &Row<'_>) -> rusqlite::Result<TraceRow> {
    let idb: Vec<u8> = r.get(1)?;
    let tags: String = r.get(15)?;
    Ok(TraceRow {
        tid: r.get(0)?,
        id: TraceId::from_slice(&idb)
            .unwrap_or_else(|| TraceId::from_slice(&[1; 16]).expect("não-zero")),
        name: r.get(2)?,
        session_id: r.get(3)?,
        agent_id: r.get(4)?,
        start_ns: r.get(5)?,
        end_ns: r.get(6)?,
        model: r.get(7)?,
        obs_count: r.get(8)?,
        err_count: r.get(9)?,
        tok_in: r.get(10)?,
        tok_out: r.get(11)?,
        cost: r.get(12)?,
        provenance: r
            .get::<_, String>(13)?
            .parse()
            .unwrap_or(Provenance::Unknown),
        taint: Taint::from_bits(r.get::<_, i64>(14)? as u8),
        tags: serde_json::from_str(&tags).unwrap_or_default(),
        incomplete: r.get::<_, i64>(16)? == 0,
        state: RunState::from_code(r.get(17)?),
    })
}

/// `user_id`, `input`, `output`, `metadata`, `release`, `version`, `withheld`.
type TraceExtras = (
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    i64,
    Option<[u8; 8]>,
);

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TraceDetail {
    pub trace: Trace,
    pub row: TraceRow,
    pub observations: Vec<Observation>,
    pub scores: Vec<Score>,
    /// Resultados de ferramenta usados como entrada de chamadas de modelo, ligados ao span da ferramenta.
    pub tool_links: Vec<ToolLink>,
}

impl TraceDetail {
    /// How many spans have no content because they do not descend from the root of the turn.
    pub fn outside(&self) -> usize {
        let says = |o: &&Observation| o.metadata.get("content_omitted").and_then(|v| v.as_str()) == Some(crate::withhold::OUTSIDE);
        self.observations.iter().filter(says).count()
    }
}

/// A chamada de modelo `consumer` recebeu como entrada o resultado da ferramenta do span `tool_span`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ToolLink {
    pub call_id: String,
    pub tool_span: SpanId,
    pub tool_name: Option<String>,
    pub consumer: SpanId,
    pub consumer_name: String,
}

/// Liga os ids de resultado (`metadata.tool_result_ids` das chamadas de modelo) aos spans de ferramenta que têm
/// o mesmo `tool_call_id` no mesmo rastro. Ids sem span correspondente não geram ligação.
pub fn link_tool_results(obs: &[Observation]) -> Vec<ToolLink> {
    let by_call: HashMap<&str, &Observation> = obs
        .iter()
        .filter_map(|o| {
            o.tool_call_id
                .as_deref()
                .filter(|_| o.kind == ObsKind::Tool)
                .map(|c| (c, o))
        })
        .collect();
    let mut out = Vec::new();
    for o in obs {
        let Some(ids) = o.metadata.get("tool_result_ids").and_then(|v| v.as_array()) else {
            continue;
        };
        for id in ids.iter().filter_map(|v| v.as_str()) {
            if let Some(t) = by_call.get(id) {
                out.push(ToolLink {
                    call_id: id.to_owned(),
                    tool_span: t.id,
                    tool_name: t.tool_name.clone(),
                    consumer: o.id,
                    consumer_name: o.name.clone(),
                });
            }
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TreeNode {
    pub obs: Observation,
    pub children: Vec<TreeNode>,
}

/// Monta a árvore (ordenada por início). Nós cujo pai não existe viram raízes; ciclos não loopam.
pub fn build_tree(obs: &[Observation]) -> Vec<TreeNode> {
    let ids: HashSet<SpanId> = obs.iter().map(|o| o.id).collect();
    let mut kids: HashMap<SpanId, Vec<usize>> = HashMap::new();
    let mut roots = Vec::new();
    for (i, o) in obs.iter().enumerate() {
        match o.parent_id {
            Some(p) if ids.contains(&p) && p != o.id => kids.entry(p).or_default().push(i),
            _ => roots.push(i),
        }
    }
    fn go(
        i: usize,
        obs: &[Observation],
        kids: &HashMap<SpanId, Vec<usize>>,
        seen: &mut HashSet<usize>,
        depth: usize,
    ) -> TreeNode {
        seen.insert(i);
        let mut children = Vec::new();
        if depth < 256 {
            if let Some(ks) = kids.get(&obs[i].id) {
                for &k in ks {
                    if !seen.contains(&k) {
                        children.push(go(k, obs, kids, seen, depth + 1));
                    }
                }
            }
        }
        TreeNode {
            obs: obs[i].clone(),
            children,
        }
    }
    let mut seen = HashSet::new();
    let mut out: Vec<TreeNode> = roots
        .into_iter()
        .map(|r| go(r, obs, &kids, &mut seen, 0))
        .collect();
    // ciclos puros (sem raiz) ficam de fora de `roots`: promove-os para não sumirem
    for i in 0..obs.len() {
        if !seen.contains(&i) {
            out.push(go(i, obs, &kids, &mut seen, 0));
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupBy {
    Model,
    Tool,
    Day,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AggRow {
    pub key: String,
    pub count: i64,
    pub tok_in: i64,
    pub tok_out: i64,
    pub cost: f64,
    pub avg_ms: f64,
    pub max_ms: f64,
    pub errors: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Totals {
    pub traces: i64,
    pub observations: i64,
    pub sessions: i64,
    pub tok_in: i64,
    pub tok_out: i64,
    pub cost: f64,
    pub errors: i64,
    pub tainted_traces: i64,
    pub first_ns: Option<i64>,
    pub last_ns: Option<i64>,
}

impl Store {
    fn trace_cols(&self) -> String {
        TRACE_COLS.replace("{title}", &self.title_sql("t"))
    }

    /// A trace written down as running may have lost its process since (or the daemon is off): looks again.
    fn settle(&self, rows: &mut [TraceRow]) -> Result<()> {
        for r in rows.iter_mut().filter(|r| r.state == RunState::Running) {
            r.state = self.state_now(r.tid)?;
            if r.state == RunState::Interrupted {
                // cut, and the sweep has not written it down: it is called what it will be called then
                let title = format!("SELECT {} FROM traces t WHERE t.tid=?1", crate::withhold::held_title());
                r.name = self.conn.prepare_cached(&title)?.query_row([r.tid], |x| x.get(0))?;
                r.tags.clear();
                self.no_words(r);
            }
        }
        Ok(())
    }

    /// The ids and the model of a trace whose content is held back, as `withhold.rs` writes them.
    fn no_words(&self, r: &mut TraceRow) {
        for id in [&mut r.session_id, &mut r.agent_id] {
            *id = crate::ids::label(&self.conn, id.as_deref());
        }
        r.model = r.model.as_deref().and_then(crate::validate::model_label);
    }

    /// `true` se a contagem (já limitada na própria consulta) é pequena.
    fn few(&self, sql: &str, p: &[Value]) -> Result<bool> {
        let c: i64 = self
            .conn
            .query_row(sql, params_from_iter(p.iter()), |r| r.get(0))?;
        Ok(c <= 20_000)
    }

    pub fn list_traces(
        &self,
        f: &TraceFilter,
        limit: usize,
        after: Option<Cursor>,
    ) -> Result<Page> {
        let limit = limit.clamp(1, 1000);
        let mut sql = format!(
            "SELECT {} FROM traces t /*IDX*/ WHERE 1=1",
            self.trace_cols()
        );
        let mut p: Vec<Value> = Vec::new();
        let mut add = |sql: &mut String, clause: &str, v: Vec<Value>| {
            sql.push_str(" AND ");
            sql.push_str(clause);
            p.extend(v);
        };
        if f.tag.is_some() {
            // the tags of a cut trace are still there until its grace ends
            add(&mut sql, "t.withheld = 0", vec![]);
        }
        if let Some(v) = f.from_ns {
            add(&mut sql, "t.start_ns >= ?", vec![v.into()]);
        }
        if let Some(v) = f.to_ns {
            add(&mut sql, "t.start_ns < ?", vec![v.into()]);
        }
        if let Some(v) = &f.model {
            add(&mut sql, "t.model = ?", vec![v.clone().into()]);
        }
        if let Some(v) = &f.session {
            add(&mut sql, "t.session_id = ?", vec![v.clone().into()]);
        }
        if let Some(v) = &f.agent {
            add(&mut sql, "t.agent_id = ?", vec![v.clone().into()]);
        }
        // words that are no identifier are only said of a trace whose content may be read
        let scored = [&f.min_score, &f.max_score].into_iter().flatten().map(|(n, _)| n);
        let free = [&f.model, &f.tool, &f.agent, &f.session]
            .into_iter()
            .flatten()
            .chain(scored)
            .any(|v| !crate::validate::is_label(v));
        // Filtros por ferramenta/etiqueta/pontuação: poucos casos => `IN` (conduz a consulta pelo índice);
        // muitos casos => varre os rastros do mais novo para o mais velho e testa cada um (acha os 50 primeiros
        // logo). A escolha usa a contagem (limitada) do filtro.
        let mut selective = false;
        let mut scan = false;
        if let Some(v) = &f.tool {
            if self.few(
                "SELECT COUNT(*) FROM (SELECT 1 FROM trace_tools WHERE tool = ?1 LIMIT 20001)",
                &[v.clone().into()],
            )? {
                selective = true;
                add(
                    &mut sql,
                    "t.tid IN (SELECT tid FROM trace_tools WHERE tool = ?)",
                    vec![v.clone().into()],
                );
            } else {
                scan = true;
                add(
                    &mut sql,
                    "EXISTS (SELECT 1 FROM trace_tools x WHERE x.tid = t.tid AND x.tool = ?)",
                    vec![v.clone().into()],
                );
            }
        }
        if let Some(v) = &f.tag {
            if self.few(
                "SELECT COUNT(*) FROM (SELECT 1 FROM trace_tags WHERE tag = ?1 LIMIT 20001)",
                &[v.clone().into()],
            )? {
                selective = true;
                add(
                    &mut sql,
                    "t.tid IN (SELECT tid FROM trace_tags WHERE tag = ?)",
                    vec![v.clone().into()],
                );
            } else {
                scan = true;
                add(
                    &mut sql,
                    "EXISTS (SELECT 1 FROM trace_tags x WHERE x.tid = t.tid AND x.tag = ?)",
                    vec![v.clone().into()],
                );
            }
        }
        for (score, op) in [(&f.min_score, ">="), (&f.max_score, "<=")] {
            let Some((n, v)) = score else { continue };
            let count_sql = format!(
                "SELECT COUNT(*) FROM (SELECT 1 FROM scores WHERE name = ?1 AND value_num {op} ?2 LIMIT 20001)"
            );
            if self.few(&count_sql, &[n.clone().into(), (*v).into()])? {
                selective = true;
                add(
                    &mut sql,
                    &format!(
                        "t.tid IN (SELECT tid FROM scores WHERE name = ? AND value_num {op} ?)"
                    ),
                    vec![n.clone().into(), (*v).into()],
                );
            } else {
                scan = true;
                add(
                    &mut sql,
                    &format!("EXISTS (SELECT 1 FROM scores s WHERE s.tid = t.tid AND s.name = ? AND s.value_num {op} ?)"),
                    vec![n.clone().into(), (*v).into()],
                );
            }
        }
        match f.tainted {
            Some(true) => add(&mut sql, "t.taint != 0", vec![]),
            Some(false) => add(&mut sql, "t.taint = 0", vec![]),
            None => {}
        }
        match f.incomplete {
            Some(true) => add(&mut sql, "t.has_root = 0", vec![]),
            Some(false) => add(&mut sql, "t.has_root = 1", vec![]),
            None => {}
        }
        if let Some(s) = f.state {
            // "!= 0" spelled out: it is what makes the partial index eligible
            let clause = match s {
                RunState::Done => "t.run_state = ?",
                _ => "t.run_state != 0 AND t.run_state = ?",
            };
            add(&mut sql, clause, vec![s.code().into()]);
        }
        if f.errors_only {
            add(&mut sql, "t.err_count > 0", vec![]);
        }
        if f.queued {
            selective = true;
            add(
                &mut sql,
                &format!(
                    "t.id IN (SELECT i.source_trace FROM dataset_items i WHERE i.source_trace IS NOT NULL AND {})",
                    self.waiting_item_sql("i")
                ),
                vec![],
            );
        }
        if f.has_score {
            add(
                &mut sql,
                "EXISTS (SELECT 1 FROM scores s WHERE s.tid = t.tid)",
                vec![],
            );
        }
        if let Some(q) = f.text.as_deref().and_then(fts_query) {
            if self.few(
                "SELECT COUNT(*) FROM (SELECT rowid FROM trace_fts WHERE trace_fts MATCH ?1 LIMIT 20001)",
                &[q.clone().into()],
            )? {
                add(
                    &mut sql,
                    "t.tid IN (SELECT rowid FROM trace_fts WHERE trace_fts MATCH ?)",
                    vec![q.into()],
                );
            } else {
                // termo comum: varre do mais novo para o mais velho e confere cada rastro no índice de texto
                add(
                    &mut sql,
                    "EXISTS (SELECT 1 FROM trace_fts x WHERE x.rowid = t.tid AND x.trace_fts MATCH ?)",
                    vec![q.into()],
                );
            }
        }
        if let Some(Cursor(s, t)) = after {
            add(
                &mut sql,
                "(t.start_ns < ? OR (t.start_ns = ? AND t.tid < ?))",
                vec![s.into(), s.into(), t.into()],
            );
        }
        sql.push_str(" ORDER BY t.start_ns DESC, t.tid DESC LIMIT ?");
        p.push(((limit + 1) as i64).into());

        let anchored = f.model.is_some()
            || f.session.is_some()
            || f.agent.is_some()
            || f.from_ns.is_some()
            || f.to_ns.is_some()
            || f.text.is_some()
            || f.errors_only
            || f.tainted == Some(true)
            || f.incomplete == Some(true);
        let idx = if scan && !selective && !anchored {
            "INDEXED BY traces_start"
        } else {
            ""
        };
        let sql = sql.replace("/*IDX*/", idx);
        let mut st = self.conn.prepare_cached(&sql)?;
        let mut rows: Vec<TraceRow> = st
            .query_map(params_from_iter(p.iter()), trace_row)?
            .collect::<std::result::Result<_, _>>()?;
        let next = if rows.len() > limit {
            rows.truncate(limit);
            rows.last().map(|r| Cursor(r.start_ns, r.tid))
        } else {
            None
        };
        let running: Vec<i64> = rows.iter().filter(|r| r.state == RunState::Running).map(|r| r.tid).collect();
        self.settle(&mut rows)?;
        if f.text.is_some() || f.tag.is_some() || free {
            // cut since the last sweep: its words are still in the tables, and no search may say they are there
            rows.retain(|r| r.state != RunState::Interrupted || !running.contains(&r.tid));
        }
        if let Some(s) = f.state {
            // the process died since the last sweep: no longer in the state asked for
            rows.retain(|r| r.state == s);
        }
        Ok(Page { rows, next })
    }

    /// Procura um rastro por id completo ou prefixo hex (mínimo 6 caracteres; ambíguo = erro).
    pub fn find_trace(&self, id_or_prefix: &str) -> Result<Option<TraceRow>> {
        let s = id_or_prefix.trim().to_ascii_lowercase();
        if s.len() < 6 || s.len() > 32 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(StoreError::Invalid(
                "id de rastro inválido (use ao menos 6 dígitos hex)".into(),
            ));
        }
        if s.len() == 32 {
            if let Some(id) = TraceId::from_hex(&s) {
                let mut st = self.conn.prepare_cached(&format!(
                    "SELECT {} FROM traces t WHERE t.id = ?1",
                    self.trace_cols()
                ))?;
                let mut rows: Vec<TraceRow> = st
                    .query_map([&id.as_bytes()[..]], trace_row)?
                    .collect::<std::result::Result<_, _>>()?;
                self.settle(&mut rows)?;
                return Ok(rows.pop());
            }
            return Ok(None);
        }
        let pad = |c: char| -> Vec<u8> {
            let mut h = s.clone();
            while h.len() < 32 {
                h.push(c);
            }
            (0..16)
                .map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap_or(0))
                .collect()
        };
        let (lo, hi) = (pad('0'), pad('f'));
        let mut st = self.conn.prepare_cached(&format!(
            "SELECT {} FROM traces t WHERE t.id >= ?1 AND t.id <= ?2 LIMIT 2",
            self.trace_cols()
        ))?;
        let mut rows: Vec<TraceRow> = st
            .query_map([lo, hi], trace_row)?
            .collect::<std::result::Result<_, _>>()?;
        self.settle(&mut rows)?;
        match rows.len() {
            0 => Ok(None),
            1 => Ok(rows.into_iter().next()),
            _ => Err(StoreError::Invalid("prefixo ambíguo".into())),
        }
    }

    /// The one way to a trace's content: the window, the CLI, the export and the curation all come through here, so what
    /// `withhold.rs` holds back is held back here too, whatever the base still has.
    pub fn get_trace(&self, id_or_prefix: &str) -> Result<Option<TraceDetail>> {
        let Some(mut row) = self.find_trace(id_or_prefix)? else {
            return Ok(None);
        };
        let full: TraceExtras = self.conn.query_row(
            "SELECT user_id, input, output, metadata, release, version, withheld, root_id FROM traces WHERE tid=?1",
            [row.tid],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                ))
            },
        )?;
        let mut trace = Trace {
            id: row.id,
            name: row.name.clone(),
            session_id: row.session_id.clone(),
            user_id: full.0,
            agent_id: row.agent_id.clone(),
            start_ns: row.start_ns,
            end_ns: row.end_ns,
            input: full.1,
            output: full.2,
            metadata: json_parse(full.3),
            tags: row.tags.clone(),
            provenance: row.provenance,
            taint: row.taint,
            release: full.4,
            version: full.5,
        };
        let mut observations = self.observations_of(row.tid, row.id)?;
        if row.state != RunState::Running {
            // the trace is over: what is still open in it will not end
            for o in observations
                .iter_mut()
                .filter(|o| o.state == SpanState::Open)
            {
                o.state = SpanState::Interrupted;
            }
        }
        use crate::withhold::{self, Why};
        let root_ended = observations
            .iter()
            .any(|o| full.7 == Some(*o.id.as_bytes()) && o.state.is_ended());
        let why = if full.6 == withhold::SECRET || observations.iter().any(withhold::marked) {
            Some(Why::Secret)
        } else if full.6 != withhold::NONE || row.state == RunState::Interrupted {
            // cut, and maybe not swept yet: the daemon may be off
            Some(Why::Cut)
        } else {
            None
        };
        for o in &mut observations {
            match why {
                Some(w) => withhold::strip(o, w),
                None if !o.state.is_ended() => withhold::strip(o, Why::Open),
                None => {}
            }
        }
        if why.is_some() || (row.state == RunState::Running && !root_ended) {
            withhold::strip_trace(&self.conn, &mut trace, &observations);
            row.name.clone_from(&trace.name);
            row.session_id.clone_from(&trace.session_id);
            row.agent_id.clone_from(&trace.agent_id);
            row.tags.clear();
        }
        let mut scores = self.scores_of(row.tid, row.id)?;
        if why.is_none() {
            // what is not of the turn, or is not known to be yet; the sweep may not have written down that it is over
            use crate::roots::{OUT, WAITS, WHOLE};
            let marks: HashMap<[u8; 8], i64> = self
                .conn
                .prepare_cached("SELECT id, outside FROM observations WHERE trace_tid=?1")?
                .query_map([row.tid], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<std::result::Result<_, _>>()?;
            let late = if row.state == RunState::Running { Why::Waiting } else { Why::Outside };
            for o in &mut observations {
                if marks.get(o.id.as_bytes()) == Some(&WAITS) {
                    withhold::strip(o, late);
                }
            }
            // in a complete file what a score was given to may be missing
            let missing = full.7.and_then(|r| marks.get(&r)) != Some(&WHOLE);
            let apart = |o: SpanId| marks.get(o.as_bytes()).map_or(missing, |m| [OUT, WAITS].contains(m));
            for s in scores.iter_mut().filter(|s| s.observation_id.is_some_and(apart)) {
                withhold::strip_score(&self.conn, s);
            }
        }
        if why.is_some() {
            scores.iter_mut().for_each(|s| withhold::strip_score(&self.conn, s));
        }
        let tool_links = link_tool_results(&observations);
        Ok(Some(TraceDetail {
            trace,
            row,
            tool_links,
            observations,
            scores,
        }))
    }

    pub(crate) fn observations_of(&self, tid: i64, trace_id: TraceId) -> Result<Vec<Observation>> {
        let mut st = self.conn.prepare_cached(
            "SELECT id,parent_id,kind,name,start_ns,end_ns,model,model_params,input,output,usage_in,usage_out,cost,level,
                    status_message,finish_reason,prompt_name,prompt_version,tool_name,tool_level,tool_read_only,approval,
                    provenance,taint,metadata,tool_call_id,intro_taint,state
             FROM observations WHERE trace_tid=?1 ORDER BY start_ns, oid",
        )?;
        let rows = st.query_map([tid], |r| {
            let idb: Vec<u8> = r.get(0)?;
            let pb: Option<Vec<u8>> = r.get(1)?;
            let mut o = Observation::new(
                trace_id,
                SpanId::from_slice(&idb)
                    .unwrap_or_else(|| SpanId::from_slice(&[1; 8]).expect("não-zero")),
                ObsKind::from_code(r.get(2)?),
                r.get::<_, String>(3)?,
            );
            o.parent_id = pb.and_then(|b| SpanId::from_slice(&b));
            o.start_ns = r.get(4)?;
            o.end_ns = r.get(5)?;
            o.model = r.get(6)?;
            o.model_params = r
                .get::<_, Option<String>>(7)?
                .and_then(|t| serde_json::from_str(&t).ok());
            o.input = r.get(8)?;
            o.output = r.get(9)?;
            o.usage_in = r.get(10)?;
            o.usage_out = r.get(11)?;
            o.cost = r.get(12)?;
            o.level = Level::from_code(r.get(13)?);
            o.status_message = r.get(14)?;
            o.finish_reason = r.get(15)?;
            o.prompt_name = r.get(16)?;
            o.prompt_version = r.get(17)?;
            o.tool_name = r.get(18)?;
            o.tool_level = r.get(19)?;
            o.tool_read_only = r.get(20)?;
            o.approval = r
                .get::<_, Option<String>>(21)?
                .and_then(|s| Approval::parse(&s));
            o.provenance = r
                .get::<_, String>(22)?
                .parse()
                .unwrap_or(Provenance::Unknown);
            o.taint = Taint::from_bits(r.get::<_, i64>(23)? as u8);
            o.metadata = json_parse(r.get(24)?);
            o.tool_call_id = r.get(25)?;
            o.intro_taint = Taint::from_bits(r.get::<_, i64>(26)? as u8);
            o.state = SpanState::from_code(r.get(27)?);
            Ok(o)
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub(crate) fn scores_of(&self, tid: i64, trace_id: TraceId) -> Result<Vec<Score>> {
        let mut st = self.conn.prepare_cached(
            "SELECT id,obs_id,name,value_num,value_text,value_kind,source,comment,ts_ns FROM scores WHERE tid=?1 ORDER BY sid",
        )?;
        let rows = st.query_map([tid], |r| {
            let kind: String = r.get(5)?;
            let num: Option<f64> = r.get(3)?;
            let value = match kind.as_str() {
                "bool" => ScoreValue::Bool(num.unwrap_or(0.0) != 0.0),
                "cat" => ScoreValue::Cat(r.get::<_, Option<String>>(4)?.unwrap_or_default()),
                _ => ScoreValue::Num(num.unwrap_or(0.0)),
            };
            Ok(Score {
                id: r.get(0)?,
                trace_id,
                observation_id: r
                    .get::<_, Option<Vec<u8>>>(1)?
                    .and_then(|b| SpanId::from_slice(&b)),
                name: r.get(2)?,
                value,
                source: ScoreSource::parse(&r.get::<_, String>(6)?),
                comment: r.get(7)?,
                ts_ns: r.get(8)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn aggregate(
        &self,
        by: GroupBy,
        from_ns: Option<i64>,
        to_ns: Option<i64>,
    ) -> Result<Vec<AggRow>> {
        // a group is never named by the words of a turn that is going on, or was cut: they are left out until it ends
        let quiet = |col: &str| {
            let words = crate::ids::not_label(col);
            format!(" AND NOT ({words} AND trace_tid IN (SELECT tid FROM traces WHERE run_state != 0))")
        };
        let quiet = match by {
            GroupBy::Model => quiet("model"),
            GroupBy::Tool => quiet("tool_name"),
            GroupBy::Day => String::new(),
        };
        let (key, filter) = match by {
            GroupBy::Model => ("model", "model IS NOT NULL AND kind=1"),
            GroupBy::Tool => ("tool_name", "tool_name IS NOT NULL"),
            GroupBy::Day => (
                "COALESCE(strftime('%Y-%m-%d', start_ns/1000000000, 'unixepoch'), '')",
                "kind=1",
            ),
        };
        let sql = format!(
            "SELECT {key}, COUNT(*), {}, {}, TOTAL(cost),
                    AVG(end_ns-start_ns)/1e6, MAX(end_ns-start_ns)/1e6, COALESCE(SUM(level=2),0)
             FROM observations WHERE {filter}{quiet} AND start_ns >= ?1 AND start_ns < ?2 GROUP BY 1 ORDER BY 2 DESC",
            crate::sum("usage_in"),
            crate::sum("usage_out")
        );
        let mut st = self.conn.prepare_cached(&sql)?;
        let rows = st.query_map(
            [from_ns.unwrap_or(i64::MIN), to_ns.unwrap_or(i64::MAX)],
            |r| {
                Ok(AggRow {
                    key: r.get(0)?,
                    count: r.get(1)?,
                    tok_in: r.get(2)?,
                    tok_out: r.get(3)?,
                    cost: r.get(4)?,
                    avg_ms: r.get::<_, Option<f64>>(5)?.unwrap_or(0.0),
                    max_ms: r.get::<_, Option<f64>>(6)?.unwrap_or(0.0),
                    errors: r.get(7)?,
                })
            },
        )?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn totals(&self) -> Result<Totals> {
        let mut t = Totals::default();
        let (tr, tin, tout, cost, err, first, last): (i64, i64, i64, f64, i64, Option<i64>, Option<i64>) =
            self.conn.query_row(
                &format!(
                    "SELECT COUNT(*), {}, {}, TOTAL(cost), {}, MIN(start_ns), MAX(end_ns) FROM traces",
                    crate::sum("tok_in"),
                    crate::sum("tok_out"),
                    crate::sum("err_count")
                ),
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?)),
            )?;
        t.traces = tr;
        t.tok_in = tin;
        t.tok_out = tout;
        t.cost = cost;
        t.errors = err;
        t.first_ns = first;
        t.last_ns = last;
        t.observations =
            self.conn
                .query_row("SELECT COALESCE(SUM(obs_count),0) FROM traces", [], |r| {
                    r.get(0)
                })?;
        t.sessions = self
            .conn
            .query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0))?;
        t.tainted_traces =
            self.conn
                .query_row("SELECT COUNT(*) FROM traces WHERE taint != 0", [], |r| {
                    r.get(0)
                })?;
        Ok(t)
    }

    pub fn list_sessions(&self, limit: usize) -> Result<Vec<train_core::Session>> {
        let mut st = self.conn.prepare_cached(
            "SELECT id, first_ns, last_ns, trace_count FROM sessions ORDER BY last_ns DESC LIMIT ?1",
        )?;
        let rows = st.query_map([limit.clamp(1, 1000) as i64], |r| {
            Ok(train_core::Session {
                id: r.get(0)?,
                first_ns: r.get(1)?,
                last_ns: r.get(2)?,
                trace_count: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Rastros contaminados por um tipo externo específico (para o filtro padrão da curadoria).
    pub fn count_tainted_by(&self, kind: ExternalKind) -> Result<i64> {
        let bit = Taint::of(kind).bits() as i64;
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM traces WHERE taint & ?1 != 0",
            [bit],
            |r| r.get(0),
        )?)
    }
}
