//! Exportação e importação **por arquivo**: JSONL nativo e o formato do Langfuse.
//!
//! **Langfuse: NÃO VERIFICADO contra uma instância real.** Os nomes de campos vêm do que se conhece da API pública
//! (`/api/public/traces/{id}` com observações e pontuações embutidas, `/api/public/ingestion` com `batch[]`,
//! conjuntos de dados e prompts). O importador é tolerante; o exportador escreve o que acreditamos ser aceito.
//! Regras de privacidade (plano 4.2): por padrão o **conteúdo** (entradas/saídas) não é exportado; itens de conjuntos
//! só saem se `approved` (portanto já limpos); a importação marca tudo como externo e nunca aprova nada.

use crate::withhold::file_says_secret;
use crate::ids::Ids;
use crate::{json_text, validate, Result, Store, StoreError, TraceFilter};
use rusqlite::OptionalExtension;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use train_core::privacy::{Candidate, Item, ItemContent, ItemMeta, ItemRecord};
use train_core::time::{from_iso, to_iso};
use train_core::{
    SpanState, Approval, DatasetKind, ExternalKind, Level, ObsKind, Observation, Provenance, Score,
    ScoreSource, ScoreValue, SpanId, Taint, Trace, TraceId,
};

pub const JSONL_FORMAT: &str = "kalango-train.jsonl";
pub const MAX_IMPORT_BYTES: u64 = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Langfuse,
    Jsonl,
}

#[derive(Clone, Debug, Default)]
pub struct ExportOptions {
    /// Inclui entradas/saídas **brutas** dos rastros. Desligado por padrão.
    pub include_content: bool,
    pub filter: TraceFilter,
    pub limit: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportTrust {
    /// Tudo vira `external:file` com taint (padrão; plano 4.2).
    External,
    /// Respeita a procedência do arquivo (só para arquivos que a própria pessoa exportou).
    AsOwn,
}

#[derive(Clone, Debug)]
pub struct ImportOptions {
    pub trust: ImportTrust,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            trust: ImportTrust::External,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportStats {
    pub traces: usize,
    pub observations: usize,
    pub scores: usize,
    pub dataset_items: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportStats {
    pub traces: usize,
    pub observations: usize,
    pub scores: usize,
    pub dataset_items: usize,
    pub skipped: usize,
    /// Valores inválidos descartados nos campos que a exportação sem conteúdo mantém (ids, nomes, níveis, rótulos).
    pub sanitized: usize,
    /// Turns that had not ended when the file was written: their content is hidden, and erased after the grace.
    pub unfinished: usize,
}

// ---------------------------------------------------------------- ids

fn fnv(data: &[u8], seed: u64) -> u64 {
    let mut h = seed;
    for b in data {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ---------------------------------------------------------------- JSON helpers

fn text_to_json(t: &Option<String>) -> Value {
    match t {
        None => Value::Null,
        Some(s) => {
            let b = s.trim_start();
            if b.starts_with('{') || b.starts_with('[') {
                if let Ok(v) = serde_json::from_str::<Value>(s) {
                    if serde_json::to_string(&v).ok().as_deref() == Some(s.as_str()) {
                        return v;
                    }
                }
            }
            Value::String(s.clone())
        }
    }
}

fn json_to_text(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        other => serde_json::to_string(other).ok(),
    }
}

fn s_of(v: &Value, k: &str) -> Option<String> {
    v.get(k).and_then(Value::as_str).map(str::to_owned)
}
fn i_of(v: &Value, k: &str) -> Option<i64> {
    v.get(k)
        .and_then(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f as i64)))
}
fn f_of(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(Value::as_f64)
}
fn t_of(v: &Value, k: &str) -> Option<i64> {
    match v.get(k)? {
        Value::String(s) => from_iso(s),
        other => other.as_i64(),
    }
}

// ---------------------------------------------------------------- escrita

fn obs_to_langfuse(o: &Observation, include_content: bool) -> Value {
    let kalango = json!({
        "tool_name": o.tool_name, "tool_level": o.tool_level, "tool_read_only": o.tool_read_only, "access": o.access(), "tool_call_id": o.tool_call_id,
        "approval": o.approval.map(Approval::as_str), "provenance": o.provenance.to_string(),
        "taint": o.taint, "finish_reason": o.finish_reason, "kind": o.kind.as_str(),
    });
    let ended = o.state.is_ended();
    let mut meta = match &o.metadata {
        Value::Object(m) => m.clone(),
        Value::Null => Map::new(),
        other => {
            let mut m = Map::new();
            m.insert("value".into(), other.clone());
            m
        }
    };
    meta.insert("kalango".into(), kalango);
    let lf_type = match o.kind {
        ObsKind::Generation => "GENERATION",
        ObsKind::Event => "EVENT",
        ObsKind::Tool => "TOOL",
        ObsKind::Agent => "AGENT",
        ObsKind::Span => "SPAN",
    };
    json!({
        "id": o.id.to_hex(), "traceId": o.trace_id.to_hex(), "type": lf_type, "name": o.name,
        "startTime": to_iso(o.start_ns), "endTime": ended.then(|| to_iso(o.end_ns)),
        "model": o.model, "modelParameters": o.model_params,
        "input": if include_content { text_to_json(&o.input) } else { Value::Null },
        "output": if include_content { text_to_json(&o.output) } else { Value::Null },
        "usage": {"input": o.usage_in, "output": o.usage_out, "total": o.usage_in + o.usage_out, "unit": "TOKENS"},
        "usageDetails": {"input": o.usage_in, "output": o.usage_out, "total": o.usage_in + o.usage_out},
        "level": o.level.as_str(), "statusMessage": o.status_message,
        "parentObservationId": o.parent_id.map(|p| p.to_hex()),
        "promptName": o.prompt_name, "promptVersion": o.prompt_version,
        "calculatedTotalCost": o.cost, "latency": ended.then(|| o.duration_ns() as f64 / 1e9),
        "metadata": Value::Object(meta),
    })
}

fn score_to_langfuse(s: &Score) -> Value {
    let (value, string_value, dt) = match &s.value {
        ScoreValue::Num(v) => (json!(v), Value::Null, "NUMERIC"),
        ScoreValue::Bool(b) => (json!(if *b { 1.0 } else { 0.0 }), Value::Null, "BOOLEAN"),
        ScoreValue::Cat(c) => (Value::Null, json!(c), "CATEGORICAL"),
    };
    json!({
        "id": s.id, "traceId": s.trace_id.to_hex(), "observationId": s.observation_id.map(|o| o.to_hex()),
        "name": s.name, "value": value, "stringValue": string_value, "dataType": dt,
        "source": s.source.as_str(), "comment": s.comment, "timestamp": to_iso(s.ts_ns),
    })
}

fn trace_to_langfuse(t: &crate::TraceDetail, include_content: bool) -> Value {
    let tr = &t.trace;
    let mut meta = match &tr.metadata {
        Value::Object(m) => m.clone(),
        _ => Map::new(),
    };
    meta.insert(
        "kalango".into(),
        json!({"agent_id": tr.agent_id, "provenance": tr.provenance.to_string(), "taint": tr.taint, "end_ns": tr.end_ns,
               "start_ns": tr.start_ns}),
    );
    json!({
        "id": tr.id.to_hex(), "timestamp": to_iso(tr.start_ns), "name": tr.name,
        "input": if include_content { text_to_json(&tr.input) } else { Value::Null },
        "output": if include_content { text_to_json(&tr.output) } else { Value::Null },
        "sessionId": tr.session_id, "userId": tr.user_id, "release": tr.release, "version": tr.version,
        "metadata": Value::Object(meta), "tags": tr.tags, "public": false, "environment": "default",
        "latency": tr.end_ns.saturating_sub(tr.start_ns).max(0) as f64 / 1e9, "totalCost": t.row.cost,
        "observations": t.observations.iter().map(|o| obs_to_langfuse(o, include_content)).collect::<Vec<_>>(),
        "scores": t.scores.iter().map(score_to_langfuse).collect::<Vec<_>>(),
    })
}

/// Exportação **sem conteúdo**: o que sai é **montado** com os campos que se sabe seguros, nunca o objeto inteiro com
/// partes retiradas, então um campo novo não sai até alguém pô-lo aqui. Ids de rastro e de span, tempos, tokens, custo,
/// nível, aprovação, procedência/taint, números e palavras de listas fechadas. Todo nome que uma pessoa ou um arquivo
/// escolheu (sessão, agente, ferramenta, conjunto) vira um número de ordem, o mesmo em toda a exportação; o modelo é
/// um dos conhecidos ou `outro`.
#[derive(Default)]
struct Plain {
    seen: HashMap<(&'static str, String), usize>,
    last: HashMap<&'static str, usize>,
}

/// The model of a content-free export that is not in the closed list.
const OTHER_MODEL: &str = "outro";

impl Plain {
    /// `name` as "what-N", the same N wherever the same name comes up.
    fn numbered(&mut self, what: &'static str, name: &str) -> String {
        let last = self.last.entry(what).or_default();
        let n = self.seen.entry((what, name.to_owned())).or_insert_with(|| {
            *last += 1;
            *last
        });
        format!("{what}-{n}")
    }

    fn call(&mut self, id: &str) -> String {
        match id.strip_prefix("call_") {
            Some(h) if h.len() == 16 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) => id.to_owned(),
            _ => self.numbered("call", id),
        }
    }

    fn observation(&mut self, o: &Observation) -> Observation {
        let mut n = Observation::new(o.trace_id, o.id, o.kind, "");
        n.parent_id = o.parent_id;
        n.start_ns = o.start_ns;
        n.end_ns = o.end_ns;
        n.state = o.state;
        n.model = o.model.as_deref().map(|m| {
            let known = validate::is_known_model(m);
            (if known { m } else { OTHER_MODEL }).to_owned()
        });
        n.model_params = o.model_params.as_ref().and_then(Value::as_object).and_then(|p| {
            let p: Map<String, Value> = ["temperature", "top_p", "top_k", "max_tokens"]
                .iter()
                .filter_map(|k| Some(((*k).to_owned(), p.get(*k).filter(|v| v.is_number())?.clone())))
                .collect();
            (!p.is_empty()).then_some(Value::Object(p))
        });
        n.usage_in = o.usage_in;
        n.usage_out = o.usage_out;
        n.cost = o.cost;
        n.level = o.level;
        n.finish_reason = o.finish_reason.clone().filter(|f| validate::FINISH_REASONS.contains(&f.as_str()));
        n.tool_name = o.tool_name.as_deref().map(|t| self.numbered("tool", t));
        n.tool_level = o.tool_level.clone().filter(|l| validate::TOOL_LEVELS.contains(&l.as_str()));
        n.tool_read_only = o.tool_read_only;
        n.tool_call_id = o.tool_call_id.as_deref().map(|c| self.call(c));
        n.approval = o.approval;
        n.provenance = o.provenance;
        n.taint = o.taint;
        n.intro_taint = o.intro_taint;
        n.metadata = validate::validated_metadata(&o.metadata).0;
        if let Some(ids) = n.metadata.get_mut("tool_result_ids").and_then(Value::as_array_mut) {
            for id in ids {
                *id = Value::String(self.call(id.as_str().unwrap_or_default()));
            }
        }
        n.name = validate::fixed_name(&n);
        n
    }

    fn score(&mut self, s: &Score) -> Score {
        let known = validate::KNOWN_SCORE_NAMES.contains(&s.name.as_str());
        Score {
            id: if known && validate::is_machine_score_id(&s.id) {
                s.id.clone()
            } else {
                // two traces may have scores with the same id: each one has its number
                let n = self.last.entry("score").or_default();
                *n += 1;
                format!("score-{n}")
            },
            trace_id: s.trace_id,
            observation_id: s.observation_id,
            name: if known { s.name.clone() } else { "score".into() },
            value: match &s.value {
                ScoreValue::Cat(_) => ScoreValue::Cat("categorical".into()),
                v => v.clone(),
            },
            source: s.source,
            comment: None,
            ts_ns: s.ts_ns,
        }
    }

    /// An approved item: its cleaned text is what the person approved to leave; of the rest only what says nothing. Every
    /// field is written out, so a new one does not compile until somebody decides it here.
    fn item(&mut self, r: ItemRecord) -> ItemRecord {
        ItemRecord {
            id: self.numbered("item", &r.id),
            status: r.status,
            input: r.input,
            expected_output: r.expected_output,
            metadata: Value::Null,
            source_trace: r.source_trace,
            source_obs: r.source_obs,
            provenance: r.provenance,
            taint: r.taint,
            split: None,
            scrub_report: None,
            approved_by: None,
            approved_ns: None,
            tainted_override: r.tainted_override,
            reject_reason: None,
        }
    }

    fn detail(&mut self, d: &crate::TraceDetail) -> crate::TraceDetail {
        let t = &d.trace;
        let mut n = Trace::new(t.id, "turn");
        n.session_id = t.session_id.as_deref().map(|s| self.numbered("session", s));
        n.agent_id = t.agent_id.as_deref().map(|a| self.numbered("agent", a));
        n.start_ns = t.start_ns;
        n.end_ns = t.end_ns;
        n.provenance = t.provenance;
        n.taint = t.taint;
        crate::TraceDetail {
            trace: n,
            row: crate::TraceRow {
                tid: 0,
                id: t.id,
                name: String::new(),
                session_id: None,
                agent_id: None,
                start_ns: t.start_ns,
                end_ns: t.end_ns,
                model: None,
                obs_count: d.row.obs_count,
                err_count: d.row.err_count,
                tok_in: d.row.tok_in,
                tok_out: d.row.tok_out,
                cost: d.row.cost,
                provenance: t.provenance,
                taint: t.taint,
                tags: Vec::new(),
                incomplete: d.row.incomplete,
                state: d.row.state,
            },
            tool_links: Vec::new(),
            observations: d.observations.iter().map(|o| self.observation(o)).collect(),
            scores: d.scores.iter().map(|s| self.score(s)).collect(),
        }
    }
}

/// One dataset as it leaves, in any format: the name, the description and the approved items.
struct PlainDataset {
    name: String,
    about: Option<String>,
    items: Vec<ItemRecord>,
}

impl Store {
    /// The approved items of each dataset that has any, through the one allow-list of [`Plain`] when the content stays.
    fn export_datasets(&self, plain: &mut Plain, include_content: bool) -> Result<Vec<(DatasetKind, PlainDataset)>> {
        let mut out = Vec::new();
        for ds in self.list_datasets()? {
            let v = self.latest_version(ds.id)?;
            let items = self.approved_items(v.id)?;
            if items.is_empty() {
                continue;
            }
            let records = items.iter().map(|it| it.to_record());
            let d = if include_content {
                PlainDataset {
                    name: ds.name,
                    about: ds.description,
                    // metadados do item não passam pelo scrub: nunca saem
                    items: records.map(|r| ItemRecord { metadata: Value::Null, ..r }).collect(),
                }
            } else {
                PlainDataset {
                    name: plain.numbered("dataset", &ds.name),
                    about: None,
                    items: records.map(|r| plain.item(r)).collect(),
                }
            };
            out.push((ds.kind, d));
        }
        Ok(out)
    }

    fn for_each_trace(
        &self,
        opts: &ExportOptions,
        mut f: impl FnMut(crate::TraceDetail) -> Result<()>,
    ) -> Result<usize> {
        let mut after = None;
        let mut n = 0usize;
        loop {
            let want = opts.limit.map_or(500, |l| (l - n).min(500));
            if want == 0 {
                break;
            }
            let page = self.list_traces(&opts.filter, want, after)?;
            for row in &page.rows {
                if let Some(d) = self.get_trace(&row.id.to_hex())? {
                    f(d)?;
                    n += 1;
                }
            }
            match page.next {
                Some(c) => after = Some(c),
                None => break,
            }
        }
        Ok(n)
    }

    pub fn export_to(
        &self,
        fmt: Format,
        opts: &ExportOptions,
        w: &mut dyn Write,
    ) -> Result<ExportStats> {
        let mut plain = Plain::default();
        let mut st = ExportStats::default();
        match fmt {
            Format::Jsonl => {
                writeln!(
                    w,
                    "{}",
                    json!({"kind": "header", "format": JSONL_FORMAT, "version": 1, "content_included": opts.include_content, "approved_items_included": true})
                )?;
                self.for_each_trace(opts, |mut d| {
                    if !opts.include_content {
                        d = plain.detail(&d);
                    }
                    st.traces += 1;
                    st.observations += d.observations.len();
                    st.scores += d.scores.len();
                    let line = json!({"kind": "trace", "trace": d.trace, "observations": d.observations, "scores": d.scores});
                    writeln!(w, "{line}")?;
                    Ok(())
                })?;
                // itens aprovados de todas as versões
                for (kind, ds) in self.export_datasets(&mut plain, opts.include_content)? {
                    for rec in ds.items {
                        st.dataset_items += 1;
                        let line = json!({"kind": "dataset_item", "dataset": ds.name, "dataset_kind": kind.as_str(), "item": rec});
                        writeln!(w, "{line}")?;
                    }
                }
            }
            Format::Langfuse => {
                write!(
                    w,
                    "{{\"format\":\"langfuse-export\",\"source\":\"kalango-train\",\"verified_against_real_instance\":false,\
                     \"content_included\":{},\"approved_items_included\":true,\"traces\":[",
                    opts.include_content
                )?;
                let mut first = true;
                self.for_each_trace(opts, |mut d| {
                    if !opts.include_content {
                        d = plain.detail(&d);
                    }
                    st.traces += 1;
                    st.observations += d.observations.len();
                    st.scores += d.scores.len();
                    if !first {
                        w.write_all(b",")?;
                    }
                    first = false;
                    let v = trace_to_langfuse(&d, opts.include_content);
                    serde_json::to_writer(&mut *w, &v)?;
                    Ok(())
                })?;
                write!(w, "],\"datasets\":[")?;
                let mut first_ds = true;
                for (kind, ds) in self.export_datasets(&mut plain, opts.include_content)? {
                    if !first_ds {
                        w.write_all(b",")?;
                    }
                    first_ds = false;
                    let arr: Vec<Value> = ds
                        .items
                        .into_iter()
                        .map(|r| {
                            json!({"id": r.id, "datasetName": ds.name, "input": text_to_json(&Some(r.input)),
                                   "expectedOutput": text_to_json(&r.expected_output), "metadata": Value::Null,
                                   "sourceTraceId": r.source_trace.map(|t| t.to_hex()),
                                   "sourceObservationId": r.source_obs.map(|t| t.to_hex()), "status": "ACTIVE"})
                        })
                        .collect();
                    st.dataset_items += arr.len();
                    let obj = json!({"name": ds.name, "description": ds.about, "metadata": {"kind": kind.as_str()}, "items": arr});
                    serde_json::to_writer(&mut *w, &obj)?;
                }
                write!(w, "],\"prompts\":[]}}")?;
                writeln!(w)?;
            }
        }
        w.flush()?;
        Ok(st)
    }

    /// Importa de bytes (conteúdo de um arquivo). Detecta o formato.
    pub fn import_bytes(&mut self, data: &[u8], opts: &ImportOptions) -> Result<ImportStats> {
        if data.len() as u64 > MAX_IMPORT_BYTES {
            return Err(StoreError::Invalid(
                "arquivo grande demais para importar".into(),
            ));
        }
        let text = std::str::from_utf8(data)
            .map_err(|_| StoreError::Invalid("o arquivo não é UTF-8".into()))?;
        let first_line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
        let is_jsonl = serde_json::from_str::<Value>(first_line)
            .ok()
            .is_some_and(|v| v.get("format").and_then(Value::as_str) == Some(JSONL_FORMAT));
        // Identifica esta importação (o mesmo arquivo dá sempre o mesmo id: reimportar é idempotente).
        let import_id = format!("{:016x}", fnv(data, 0xcbf29ce484222325));
        if is_jsonl {
            self.import_jsonl(text, opts, &import_id)
        } else {
            let v: Value = serde_json::from_str(text)
                .map_err(|e| StoreError::Invalid(format!("JSON inválido: {e}")))?;
            self.import_langfuse(&v, opts, &import_id)
        }
    }

    fn apply_trust(&mut self, d: &mut TraceBundle, opts: &ImportOptions) {
        if opts.trust == ImportTrust::External {
            let ext = Provenance::External(ExternalKind::File);
            d.trace.provenance = ext;
            d.trace.taint = Taint::of(ExternalKind::File);
            for o in &mut d.obs {
                o.provenance = ext;
                o.taint = Taint::of(ExternalKind::File);
            }
        }
    }

    fn store_bundle(
        &mut self,
        mut b: TraceBundle,
        opts: &ImportOptions,
        import_id: &str,
        st: &mut ImportStats,
    ) -> Result<()> {
        // Invariante: toda observação e toda pontuação do pacote pertence ao rastro do pacote. Um filho que aponta
        // para outro rastro (talvez um rastro local que já existe) torna o pacote forjado: recusa-o inteiro.
        if !bundle_is_consistent(&b) {
            st.skipped += 1;
            return Ok(());
        }
        // Campos que a exportação sem conteúdo mantém passam pelos mesmos validadores já aqui (nada de texto livre em
        // ids, nomes, níveis, rótulos); o que for inválido é descartado e contado.
        // before anything of the metadata is dropped
        let secret = file_says_secret(&b.trace.metadata) || b.obs.iter().any(|o| file_says_secret(&o.metadata));
        let mut bad = validate::sanitize_trace(&mut b.trace);
        for o in &mut b.obs {
            bad += validate::sanitize_observation(o);
        }
        for sc in &mut b.scores {
            bad += validate::sanitize_score(sc);
        }
        st.sanitized += bad as usize;
        match opts.trust {
            // Arquivo de fora: vive no próprio espaço de nomes; nada local pode ser reescrito.
            ImportTrust::External => {
                namespace_bundle(&mut b, import_id);
                // o mesmo invariante depois da reescrita de ids
                if !bundle_is_consistent(&b) {
                    st.skipped += 1;
                    return Ok(());
                }
            }
            // Arquivo exportado por mim: restaura rastros que faltam, nunca mescla com os que existem.
            // A conferência cobre cada id de rastro distinto que o pacote menciona.
            ImportTrust::AsOwn => {
                let ids: HashSet<TraceId> = std::iter::once(b.trace.id)
                    .chain(b.obs.iter().map(|o| o.trace_id))
                    .chain(b.scores.iter().map(|sc| sc.trace_id))
                    .collect();
                for id in ids {
                    let exists = self
                        .conn
                        .query_row(
                            "SELECT 1 FROM traces WHERE id=?1",
                            [&id.as_bytes()[..]],
                            |_| Ok(()),
                        )
                        .optional()?
                        .is_some();
                    if exists {
                        st.skipped += 1;
                        return Ok(());
                    }
                }
            }
        }
        // Em nenhum modo uma pontuação vinda de arquivo conserva a origem declarada: não há assinatura deste
        // armazém para provar que foi a pessoa, então nada de ANNOTATION/SIGNAL por importação.
        for sc in &mut b.scores {
            sc.source = ScoreSource::Imported;
        }
        self.apply_trust(&mut b, opts);
        if b.obs.is_empty() {
            // rastro sem observações (comum no Langfuse): um span sintético carrega o rastro
            let sid = SpanId::from_slice(&b.trace.id.as_bytes()[..8])
                .unwrap_or_else(|| SpanId::from_slice(&[1; 8]).expect("não-zero"));
            let mut o = Observation::new(b.trace.id, sid, ObsKind::Span, b.trace.name.clone());
            o.start_ns = b.trace.start_ns;
            o.end_ns = b.trace.end_ns.max(b.trace.start_ns);
            o.provenance = b.trace.provenance;
            o.taint = b.trace.taint;
            b.obs.push(o);
        }
        if secret {
            b.obs.iter_mut().for_each(|o| crate::withhold::mark(&mut o.metadata));
        }
        // nothing of a file is running here: what it says that had not ended when it was exported never will
        for o in b.obs.iter_mut().filter(|o| !o.state.is_ended()) {
            o.state = SpanState::Interrupted;
        }
        let root_idx = b
            .obs
            .iter()
            .position(|o| o.parent_id.is_none())
            .unwrap_or(0);
        let fields = crate::TraceFields {
            name: b.trace.name.clone(),
            session_id: b.trace.session_id.clone(),
            user_id: b.trace.user_id.clone(),
            agent_id: b.trace.agent_id.clone(),
            tags: b.trace.tags.clone(),
            release: b.trace.release.clone(),
            version: b.trace.version.clone(),
            input: b.trace.input.clone(),
            output: b.trace.output.clone(),
            metadata: b.trace.metadata.clone(),
        };
        let items: Vec<crate::IngestObs> = b
            .obs
            .into_iter()
            .enumerate()
            .map(|(i, obs)| crate::IngestObs {
                obs,
                root: (i == root_idx).then(|| fields.clone()),
            })
            .collect();
        st.unfinished += usize::from(!secret && !items[root_idx].obs.state.is_ended());
        let o = self.ingest_file(&items, &b.scores)?;
        st.observations += o.observations;
        st.scores += o.scores;
        st.skipped += o.rejected;
        st.traces += 1;
        Ok(())
    }

    fn import_jsonl(
        &mut self,
        text: &str,
        opts: &ImportOptions,
        import_id: &str,
    ) -> Result<ImportStats> {
        let mut st = ImportStats::default();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let v: Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => {
                    st.skipped += 1;
                    continue;
                }
            };
            match v.get("kind").and_then(Value::as_str) {
                Some("trace") => {
                    let parsed = (|| -> Option<TraceBundle> {
                        Some(TraceBundle {
                            trace: serde_json::from_value(v.get("trace")?.clone()).ok()?,
                            obs: serde_json::from_value(v.get("observations")?.clone()).ok()?,
                            scores: serde_json::from_value(v.get("scores")?.clone()).ok()?,
                        })
                    })();
                    match parsed {
                        Some(b) => self.store_bundle(b, opts, import_id, &mut st)?,
                        None => st.skipped += 1,
                    }
                }
                Some("dataset_item") => {
                    // Itens importados nunca chegam aprovados: voltam como candidatos externos.
                    let (name, content) = (s_of(&v, "dataset"), v.get("item"));
                    match (name, content) {
                        (Some(n), Some(it)) => {
                            let kind = s_of(&v, "dataset_kind")
                                .and_then(|k| DatasetKind::parse(&k))
                                .unwrap_or(DatasetKind::Sft);
                            let item = ImportedItem {
                                id: s_of(it, "id"),
                                input: s_of(it, "input").unwrap_or_default(),
                                expected: s_of(it, "expected_output"),
                            };
                            self.import_candidate(import_id, &n, kind, item, &mut st)?;
                        }
                        _ => st.skipped += 1,
                    }
                }
                _ => {}
            }
        }
        Ok(st)
    }

    fn import_candidate(
        &mut self,
        import_id: &str,
        dataset: &str,
        kind: DatasetKind,
        item: ImportedItem,
        st: &mut ImportStats,
    ) -> Result<()> {
        let ImportedItem {
            id,
            input,
            expected,
        } = item;
        let input = input.as_str();
        // conjunto próprio das importações, nunca o local de mesmo nome
        let name = format!("{}{dataset}", Store::IMPORT_PREFIX);
        let ds = match self.dataset_by_name(&name)? {
            Some(d) => d,
            None => self.create_dataset_unchecked(&name, kind, Some("importado de arquivo"))?,
        };
        let v = self.latest_version(ds.id)?;
        if v.sealed {
            st.skipped += 1;
            return Ok(());
        }
        let key = id.unwrap_or_else(|| input.to_owned());
        let meta = ItemMeta {
            id: format!(
                "imp-{import_id}-{}",
                self.ids()?.hex16(&key)
            ),
            source_trace: None,
            source_obs: None,
            provenance: Provenance::External(ExternalKind::File),
            taint: Taint::of(ExternalKind::File),
            split: None,
        };
        let item = Item::<Candidate>::new(
            meta,
            ItemContent {
                input: input.to_owned(),
                expected_output: expected,
                metadata: Value::Null,
            },
        );
        if !self.save_candidate_new(v.id, &item)? {
            st.skipped += 1; // já importado antes: intacto
            return Ok(());
        }
        st.dataset_items += 1;
        Ok(())
    }

    fn import_langfuse(
        &mut self,
        v: &Value,
        opts: &ImportOptions,
        import_id: &str,
    ) -> Result<ImportStats> {
        let mut st = ImportStats::default();
        let ids = self.ids()?;
        // formas aceitas: {"traces":[…]}, {"data":[…]}, [trace,…], um único trace, {"batch":[eventos]}
        let traces: Vec<&Value> = if let Some(a) = v.get("traces").and_then(Value::as_array) {
            a.iter().collect()
        } else if let Some(a) = v.get("data").and_then(Value::as_array) {
            a.iter().collect()
        } else if let Some(a) = v.as_array() {
            a.iter().collect()
        } else if v.get("observations").is_some()
            || v.get("id").is_some() && v.get("batch").is_none()
        {
            vec![v]
        } else {
            vec![]
        };
        for t in traces {
            match lf_trace(ids, t) {
                Some(b) => self.store_bundle(b, opts, import_id, &mut st)?,
                None => st.skipped += 1,
            }
        }
        if let Some(batch) = v.get("batch").and_then(Value::as_array) {
            for b in lf_batch(ids, batch) {
                self.store_bundle(b, opts, import_id, &mut st)?;
            }
        }
        if let Some(dss) = v.get("datasets").and_then(Value::as_array) {
            for ds in dss {
                let name = s_of(ds, "name").unwrap_or_else(|| "importado".into());
                let kind = ds
                    .get("metadata")
                    .and_then(|m| s_of(m, "kind"))
                    .and_then(|k| DatasetKind::parse(&k))
                    .unwrap_or(DatasetKind::Sft);
                for it in ds
                    .get("items")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let item = ImportedItem {
                        id: s_of(it, "id"),
                        input: it.get("input").and_then(json_to_text).unwrap_or_default(),
                        expected: it.get("expectedOutput").and_then(json_to_text),
                    };
                    self.import_candidate(import_id, &name, kind, item, &mut st)?;
                }
            }
        }
        Ok(st)
    }
}

/// Todas as observações e pontuações do pacote apontam para o rastro do próprio pacote?
fn bundle_is_consistent(b: &TraceBundle) -> bool {
    b.obs.iter().all(|o| o.trace_id == b.trace.id)
        && b.scores.iter().all(|s| s.trace_id == b.trace.id)
}

/// Um item de conjunto de dados lido de um arquivo (sempre vira candidato).
struct ImportedItem {
    id: Option<String>,
    input: String,
    expected: Option<String>,
}

/// Id de rastro dentro do espaço de nomes de uma importação.
fn ns_trace_id(import_id: &str, orig: &TraceId) -> TraceId {
    let key = format!("{import_id}/{}", orig.to_hex());
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&fnv(key.as_bytes(), 0xcbf29ce484222325).to_be_bytes());
    b[8..].copy_from_slice(&fnv(key.as_bytes(), 0x84222325cbf29ce4).to_be_bytes());
    TraceId::from_slice(&b).unwrap_or_else(|| TraceId::from_slice(&[1; 16]).expect("não-zero"))
}

/// Move o rastro (e suas pontuações) para o espaço de nomes da importação: novo id de rastro, ids de pontuação
/// prefixados, origem `IMPORTED` (a origem declarada no arquivo é ignorada), id original guardado nos metadados.
fn namespace_bundle(b: &mut TraceBundle, import_id: &str) {
    let orig = b.trace.id;
    let new = ns_trace_id(import_id, &orig);
    b.trace.id = new;
    for o in &mut b.obs {
        o.trace_id = new;
    }
    for s in &mut b.scores {
        s.trace_id = new;
        s.id = format!("imp-{import_id}-{}", s.id);
        s.source = ScoreSource::Imported;
    }
    let mut meta = match std::mem::take(&mut b.trace.metadata) {
        Value::Object(m) => m,
        Value::Null => Map::new(),
        other => {
            let mut m = Map::new();
            m.insert("value".into(), other);
            m
        }
    };
    meta.insert(
        "imported".into(),
        json!({"import_id": import_id, "original_trace_id": orig.to_hex()}),
    );
    b.trace.metadata = Value::Object(meta);
}

// ---------------------------------------------------------------- leitura do Langfuse

struct TraceBundle {
    trace: Trace,
    obs: Vec<Observation>,
    scores: Vec<Score>,
}

fn lf_meta(v: &Value) -> (Value, Option<Value>) {
    match v.get("metadata") {
        Some(Value::Object(m)) => {
            let mut m = m.clone();
            let k = m.remove("kalango");
            (
                if m.is_empty() {
                    Value::Null
                } else {
                    Value::Object(m)
                },
                k,
            )
        }
        Some(Value::Null) | None => (Value::Null, None),
        Some(other) => (other.clone(), None),
    }
}

fn lf_obs(ids: Ids, trace_id: TraceId, o: &Value, fallback_start: i64) -> Option<Observation> {
    let id = ids.span(&s_of(o, "id")?);
    let (meta, kal) = lf_meta(o);
    let ty = s_of(o, "type").unwrap_or_default().to_ascii_uppercase();
    let kind = match ty.as_str() {
        "GENERATION" => ObsKind::Generation,
        "EVENT" => ObsKind::Event,
        "TOOL" => ObsKind::Tool,
        "AGENT" => ObsKind::Agent,
        _ => ObsKind::Span,
    };
    let mut ob = Observation::new(trace_id, id, kind, s_of(o, "name").unwrap_or_default());
    ob.parent_id = s_of(o, "parentObservationId")
        .map(|p| ids.span(&p))
        .filter(|p| *p != id);
    ob.start_ns = t_of(o, "startTime").unwrap_or(fallback_start);
    ob.end_ns = t_of(o, "endTime").unwrap_or(ob.start_ns).max(ob.start_ns);
    ob.model = s_of(o, "model");
    ob.model_params = o.get("modelParameters").filter(|v| !v.is_null()).cloned();
    ob.input = o.get("input").and_then(json_to_text);
    ob.output = o.get("output").and_then(json_to_text);
    let usage = o.get("usageDetails").or_else(|| o.get("usage"));
    if let Some(u) = usage {
        ob.usage_in = i_of(u, "input")
            .or_else(|| i_of(u, "promptTokens"))
            .unwrap_or(0)
            .max(0);
        ob.usage_out = i_of(u, "output")
            .or_else(|| i_of(u, "completionTokens"))
            .unwrap_or(0)
            .max(0);
    }
    ob.cost = f_of(o, "calculatedTotalCost")
        .or_else(|| f_of(o, "totalCost"))
        .unwrap_or(0.0);
    if !ob.cost.is_finite() || ob.cost < 0.0 {
        ob.cost = 0.0;
    }
    ob.level = Level::parse(&s_of(o, "level").unwrap_or_default());
    ob.status_message = s_of(o, "statusMessage");
    ob.prompt_name = s_of(o, "promptName");
    ob.prompt_version = i_of(o, "promptVersion");
    ob.metadata = meta;
    if o.get("metadata").is_some_and(file_says_secret) {
        crate::withhold::mark(&mut ob.metadata);
    }
    ob.provenance = Provenance::Agent;
    if let Some(k) = kal {
        ob.tool_name = s_of(&k, "tool_name");
        ob.tool_level = s_of(&k, "tool_level");
        ob.tool_call_id = s_of(&k, "tool_call_id").filter(|c| train_core::is_tool_call_id(c));
        ob.tool_read_only = k.get("tool_read_only").and_then(Value::as_bool);
        ob.approval = s_of(&k, "approval").and_then(|a| Approval::parse(&a));
        ob.finish_reason = s_of(&k, "finish_reason");
        if let Some(p) = s_of(&k, "provenance").and_then(|p| p.parse().ok()) {
            ob.provenance = p;
        }
        if let Some(t) = k
            .get("taint")
            .and_then(|t| serde_json::from_value::<Taint>(t.clone()).ok())
        {
            ob.taint = t;
        }
        if let Some(kk) = s_of(&k, "kind").and_then(|s| ObsKind::parse(&s)) {
            ob.kind = kk;
        }
    }
    Some(ob)
}

fn lf_score(ids: Ids, trace_id: TraceId, s: &Value, i: usize) -> Option<Score> {
    let name = s_of(s, "name")?;
    let dt = s_of(s, "dataType").unwrap_or_default().to_ascii_uppercase();
    let value = match dt.as_str() {
        "CATEGORICAL" => ScoreValue::Cat(s_of(s, "stringValue").or_else(|| s_of(s, "value"))?),
        "BOOLEAN" => ScoreValue::Bool(f_of(s, "value").unwrap_or(0.0) != 0.0),
        _ => match s.get("value") {
            Some(Value::String(t)) => ScoreValue::Cat(t.clone()),
            Some(n) => ScoreValue::Num(n.as_f64().filter(|f| f.is_finite())?),
            None => return None,
        },
    };
    Some(Score {
        id: s_of(s, "id").unwrap_or_else(|| format!("imp-{}-{i}", trace_id.to_hex())),
        trace_id,
        observation_id: s_of(s, "observationId").map(|o| ids.span(&o)),
        name,
        value,
        source: ScoreSource::parse(&s_of(s, "source").unwrap_or_default()),
        comment: s_of(s, "comment"),
        ts_ns: t_of(s, "timestamp").unwrap_or(0),
    })
}

fn lf_trace(ids: Ids, t: &Value) -> Option<TraceBundle> {
    let raw_id = s_of(t, "id")?;
    let id = ids.trace(&raw_id);
    let (mut meta, kal) = lf_meta(t);
    if id.to_hex() != raw_id.replace('-', "").to_ascii_lowercase() {
        // id original preservado
        let mut m = match meta {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        m.insert("langfuse_id".into(), Value::String(raw_id));
        meta = Value::Object(m);
    }
    let ts = t_of(t, "timestamp").unwrap_or(0);
    let mut tr = Trace::new(id, s_of(t, "name").unwrap_or_default());
    tr.session_id = s_of(t, "sessionId");
    tr.user_id = s_of(t, "userId");
    tr.release = s_of(t, "release");
    tr.version = s_of(t, "version");
    tr.input = t.get("input").and_then(json_to_text);
    tr.output = t.get("output").and_then(json_to_text);
    tr.metadata = meta;
    if t.get("metadata").is_some_and(file_says_secret) {
        crate::withhold::mark(&mut tr.metadata);
    }
    tr.tags = t
        .get("tags")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_owned))
                .take(64)
                .collect()
        })
        .unwrap_or_default();
    tr.provenance = Provenance::Agent;
    let mut start = ts;
    if let Some(k) = &kal {
        tr.agent_id = s_of(k, "agent_id");
        if let Some(s) = i_of(k, "start_ns") {
            start = s;
        }
    }
    tr.start_ns = start;
    // Um filho aninhado que declara outro `traceId` é um pacote forjado: recusa o rastro inteiro.
    let stray = |v: &Value| s_of(v, "traceId").is_some_and(|raw| ids.trace(&raw) != id);
    let nested_stray = |key: &str| {
        t.get(key)
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(&stray))
    };
    if nested_stray("observations") || nested_stray("scores") {
        return None;
    }
    let mut obs: Vec<Observation> = Vec::new();
    let mut seen = HashSet::new();
    for o in t
        .get("observations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(ob) = lf_obs(ids, id, o, ts) {
            if seen.insert(ob.id) {
                obs.push(ob);
            }
        }
    }
    tr.end_ns = obs
        .iter()
        .map(|o| o.end_ns)
        .max()
        .unwrap_or(start)
        .max(start);
    if let Some(e) = kal.as_ref().and_then(|k| i_of(k, "end_ns")) {
        tr.end_ns = e.max(start);
    }
    if let Some(s) = obs.iter().map(|o| o.start_ns).min() {
        tr.start_ns = tr.start_ns.min(s);
    }
    let scores = t
        .get("scores")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .enumerate()
                .filter_map(|(i, s)| lf_score(ids, id, s, i))
                .collect()
        })
        .unwrap_or_default();
    Some(TraceBundle {
        trace: tr,
        obs,
        scores,
    })
}

/// `POST /api/public/ingestion`: lista de eventos `{type, body}`.
fn lf_batch(ids: Ids, batch: &[Value]) -> Vec<TraceBundle> {
    use std::collections::BTreeMap;
    let mut by: BTreeMap<TraceId, TraceBundle> = BTreeMap::new();
    for (i, ev) in batch.iter().enumerate() {
        let (Some(ty), Some(body)) = (s_of(ev, "type"), ev.get("body")) else {
            continue;
        };
        let tid_str = if ty == "trace-create" {
            s_of(body, "id")
        } else {
            s_of(body, "traceId")
        };
        let Some(tid_str) = tid_str else { continue };
        let tid = ids.trace(&tid_str);
        let entry = by.entry(tid).or_insert_with(|| {
            let mut t = Trace::new(tid, "");
            t.provenance = Provenance::Agent;
            TraceBundle {
                trace: t,
                obs: vec![],
                scores: vec![],
            }
        });
        match ty.as_str() {
            "trace-create" => {
                if let Some(b) = lf_trace(ids, &{
                    let mut c = body.clone();
                    if let Some(o) = c.as_object_mut() {
                        o.remove("observations");
                        o.remove("scores");
                    }
                    c
                }) {
                    let keep = std::mem::take(&mut entry.obs);
                    let ks = std::mem::take(&mut entry.scores);
                    // a later version of the trace does not take the mark back
                    let secret = file_says_secret(&entry.trace.metadata);
                    *entry = b;
                    if secret {
                        crate::withhold::mark(&mut entry.trace.metadata);
                    }
                    entry.obs = keep;
                    entry.scores = ks;
                }
            }
            "span-create" | "generation-create" | "event-create" | "span-update"
            | "generation-update" | "observation-create" => {
                let mut b = body.clone();
                if let Some(o) = b.as_object_mut() {
                    if !o.contains_key("type") {
                        let t = match ty.as_str() {
                            "generation-create" | "generation-update" => "GENERATION",
                            "event-create" => "EVENT",
                            _ => "SPAN",
                        };
                        o.insert("type".into(), json!(t));
                    }
                }
                if let Some(mut ob) = lf_obs(ids, tid, &b, 0) {
                    if entry.obs.iter().any(|x| x.id == ob.id && file_says_secret(&x.metadata)) {
                        crate::withhold::mark(&mut ob.metadata);
                    }
                    entry.obs.retain(|x| x.id != ob.id);
                    entry.obs.push(ob);
                }
            }
            "score-create" => {
                if let Some(s) = lf_score(ids, tid, body, i) {
                    entry.scores.push(s);
                }
            }
            _ => {}
        }
    }
    for b in by.values_mut() {
        let start = b.trace.start_ns.max(0);
        if let Some(s) = b.obs.iter().map(|o| o.start_ns).min() {
            b.trace.start_ns = if start == 0 { s } else { start.min(s) };
        }
        b.trace.end_ns = b
            .obs
            .iter()
            .map(|o| o.end_ns)
            .max()
            .unwrap_or(b.trace.start_ns)
            .max(b.trace.start_ns);
    }
    by.into_values().collect()
}

#[allow(dead_code)]
fn _unused(_: &Option<String>) -> Option<String> {
    json_text(&Value::Null)
}
