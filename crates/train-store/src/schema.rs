//! Migrações numeradas (`PRAGMA user_version`). Nunca edite uma migração já publicada: acrescente outra.

pub const MIGRATIONS: &[&str] = &[
    // 1: núcleo de rastros
    r#"
CREATE TABLE traces(
  tid         INTEGER PRIMARY KEY,
  id          BLOB NOT NULL UNIQUE,
  name        TEXT NOT NULL DEFAULT '',
  session_id  TEXT,
  user_id     TEXT,
  agent_id    TEXT,
  start_ns    INTEGER NOT NULL DEFAULT 0,
  end_ns      INTEGER NOT NULL DEFAULT 0,
  input       TEXT,
  output      TEXT,
  metadata    TEXT,
  tags        TEXT NOT NULL DEFAULT '[]',
  provenance  TEXT NOT NULL DEFAULT 'unknown',
  taint       INTEGER NOT NULL DEFAULT 0,
  release     TEXT,
  version     TEXT,
  model       TEXT,
  obs_count   INTEGER NOT NULL DEFAULT 0,
  err_count   INTEGER NOT NULL DEFAULT 0,
  tok_in      INTEGER NOT NULL DEFAULT 0,
  tok_out     INTEGER NOT NULL DEFAULT 0,
  cost        REAL NOT NULL DEFAULT 0,
  pinned      INTEGER NOT NULL DEFAULT 0,
  has_root    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX traces_start   ON traces(start_ns);
CREATE INDEX traces_end     ON traces(end_ns);
CREATE INDEX traces_model   ON traces(model, start_ns);
CREATE INDEX traces_session ON traces(session_id, start_ns);
CREATE INDEX traces_agent   ON traces(agent_id, start_ns);

CREATE TABLE observations(
  oid            INTEGER PRIMARY KEY,
  trace_tid      INTEGER NOT NULL REFERENCES traces(tid) ON DELETE CASCADE,
  id             BLOB NOT NULL,
  parent_id      BLOB,
  kind           INTEGER NOT NULL,
  name           TEXT NOT NULL,
  start_ns       INTEGER NOT NULL,
  end_ns         INTEGER NOT NULL,
  model          TEXT,
  model_params   TEXT,
  input          TEXT,
  output         TEXT,
  usage_in       INTEGER NOT NULL DEFAULT 0,
  usage_out      INTEGER NOT NULL DEFAULT 0,
  cost           REAL NOT NULL DEFAULT 0,
  level          INTEGER NOT NULL DEFAULT 0,
  status_message TEXT,
  finish_reason  TEXT,
  prompt_name    TEXT,
  prompt_version INTEGER,
  tool_name      TEXT,
  tool_level     TEXT,
  tool_read_only INTEGER,
  approval       TEXT,
  provenance     TEXT NOT NULL DEFAULT 'unknown',
  prov_rank      INTEGER NOT NULL DEFAULT 3,
  taint          INTEGER NOT NULL DEFAULT 0,
  own_taint      INTEGER NOT NULL DEFAULT 0,
  metadata       TEXT,
  UNIQUE(trace_tid, id)
);
CREATE INDEX obs_start ON observations(start_ns);
CREATE INDEX obs_model ON observations(model, start_ns) WHERE model IS NOT NULL;
CREATE INDEX obs_tool  ON observations(tool_name, start_ns) WHERE tool_name IS NOT NULL;

CREATE TABLE trace_tags(
  tid INTEGER NOT NULL REFERENCES traces(tid) ON DELETE CASCADE,
  tag TEXT NOT NULL,
  PRIMARY KEY(tid, tag)
) WITHOUT ROWID;
CREATE INDEX trace_tags_tag ON trace_tags(tag, tid);

CREATE TABLE trace_tools(
  tid  INTEGER NOT NULL REFERENCES traces(tid) ON DELETE CASCADE,
  tool TEXT NOT NULL,
  PRIMARY KEY(tid, tool)
) WITHOUT ROWID;
CREATE INDEX trace_tools_tool ON trace_tools(tool, tid);

CREATE TABLE scores(
  sid        INTEGER PRIMARY KEY,
  id         TEXT NOT NULL UNIQUE,
  tid        INTEGER NOT NULL REFERENCES traces(tid) ON DELETE CASCADE,
  obs_id     BLOB,
  name       TEXT NOT NULL,
  value_num  REAL,
  value_text TEXT,
  value_kind TEXT NOT NULL DEFAULT 'num',
  source     TEXT NOT NULL DEFAULT 'API',
  comment    TEXT,
  ts_ns      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX scores_tid  ON scores(tid);
CREATE INDEX scores_name ON scores(name, value_num);

CREATE TABLE sessions(
  id          TEXT PRIMARY KEY,
  first_ns    INTEGER NOT NULL,
  last_ns     INTEGER NOT NULL,
  trace_count INTEGER NOT NULL
) WITHOUT ROWID;

CREATE VIRTUAL TABLE trace_fts USING fts5(name, session, agent, tags, tools, models, content_text, tokenize='unicode61 remove_diacritics 2');

CREATE TABLE counters(
  name  TEXT PRIMARY KEY,
  value INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;

CREATE TABLE meta(
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
) WITHOUT ROWID;
"#,
    // 2: prompts, conjuntos de dados, itens (com as provas de privacidade também no SQL)
    r#"
CREATE TABLE prompts(
  name        TEXT NOT NULL,
  version     INTEGER NOT NULL,
  kind        TEXT NOT NULL CHECK(kind IN ('text','chat')),
  body        TEXT NOT NULL,
  labels      TEXT NOT NULL DEFAULT '[]',
  config      TEXT,
  PRIMARY KEY(name, version)
) WITHOUT ROWID;

CREATE TABLE datasets(
  id          INTEGER PRIMARY KEY,
  name        TEXT NOT NULL UNIQUE,
  kind        TEXT NOT NULL,
  description TEXT
);

CREATE TABLE dataset_versions(
  id           INTEGER PRIMARY KEY,
  dataset_id   INTEGER NOT NULL REFERENCES datasets(id),
  n            INTEGER NOT NULL,
  content_hash TEXT,
  sealed       INTEGER NOT NULL DEFAULT 0,
  UNIQUE(dataset_id, n)
);

CREATE TABLE dataset_items(
  id              TEXT PRIMARY KEY,
  version_id      INTEGER NOT NULL REFERENCES dataset_versions(id),
  status          TEXT NOT NULL CHECK(status IN ('candidate','scrubbed','approved','rejected')),
  input           TEXT NOT NULL,
  expected_output TEXT,
  metadata        TEXT,
  source_trace    BLOB,
  source_obs      BLOB,
  provenance      TEXT NOT NULL,
  taint           INTEGER NOT NULL DEFAULT 0,
  split           TEXT,
  scrub_report    TEXT,
  approved_by     TEXT,
  approved_ns     INTEGER,
  tainted_override INTEGER NOT NULL DEFAULT 0,
  reject_reason   TEXT,
  CHECK(status NOT IN ('scrubbed','approved') OR scrub_report IS NOT NULL),
  CHECK(status != 'approved' OR (approved_by IS NOT NULL AND length(trim(approved_by)) > 0 AND approved_ns IS NOT NULL)),
  CHECK(status != 'approved' OR taint = 0 OR tainted_override = 1)
);
CREATE INDEX dataset_items_version ON dataset_items(version_id, status);
CREATE INDEX dataset_items_source  ON dataset_items(source_trace);

-- Versão selada é imutável.
CREATE TRIGGER dataset_items_sealed_ins BEFORE INSERT ON dataset_items
WHEN (SELECT sealed FROM dataset_versions WHERE id = NEW.version_id) = 1
BEGIN SELECT RAISE(ABORT, 'versão selada é imutável'); END;
CREATE TRIGGER dataset_items_sealed_upd BEFORE UPDATE ON dataset_items
WHEN (SELECT sealed FROM dataset_versions WHERE id = OLD.version_id) = 1
BEGIN SELECT RAISE(ABORT, 'versão selada é imutável'); END;
CREATE TRIGGER dataset_items_sealed_del BEFORE DELETE ON dataset_items
WHEN (SELECT sealed FROM dataset_versions WHERE id = OLD.version_id) = 1
BEGIN SELECT RAISE(ABORT, 'versão selada é imutável'); END;
-- Um item aprovado nunca volta a outro estado nem muda de conteúdo.
CREATE TRIGGER dataset_items_approved_frozen BEFORE UPDATE ON dataset_items
WHEN OLD.status = 'approved' AND (NEW.status != 'approved' OR NEW.input != OLD.input
     OR IFNULL(NEW.expected_output,'') != IFNULL(OLD.expected_output,''))
BEGIN SELECT RAISE(ABORT, 'item aprovado não muda'); END;
"#,
    // 3: a identidade de uma pontuação é (rastro, id), não o id global
    r#"
CREATE TABLE scores_new(
  sid        INTEGER PRIMARY KEY,
  id         TEXT NOT NULL,
  tid        INTEGER NOT NULL REFERENCES traces(tid) ON DELETE CASCADE,
  obs_id     BLOB,
  name       TEXT NOT NULL,
  value_num  REAL,
  value_text TEXT,
  value_kind TEXT NOT NULL DEFAULT 'num',
  source     TEXT NOT NULL DEFAULT 'API',
  comment    TEXT,
  ts_ns      INTEGER NOT NULL DEFAULT 0,
  UNIQUE(tid, id)
);
INSERT INTO scores_new(sid,id,tid,obs_id,name,value_num,value_text,value_kind,source,comment,ts_ns)
  SELECT sid,id,tid,obs_id,name,value_num,value_text,value_kind,source,comment,ts_ns FROM scores;
DROP TABLE scores;
ALTER TABLE scores_new RENAME TO scores;
CREATE INDEX scores_tid  ON scores(tid);
CREATE INDEX scores_name ON scores(name, value_num);
"#,
    // 4: índices parciais para os filtros raros do explorador
    r#"
CREATE INDEX traces_err        ON traces(start_ns) WHERE err_count > 0;
CREATE INDEX traces_taint      ON traces(start_ns) WHERE taint != 0;
CREATE INDEX traces_incomplete ON traces(start_ns) WHERE has_root = 0;
"#,
    // 5: id (alias) da chamada de ferramenta, para ligar resultados a spans de ferramenta
    r#"
ALTER TABLE observations ADD COLUMN tool_call_id TEXT;
ALTER TABLE observations ADD COLUMN intro_taint INTEGER NOT NULL DEFAULT 0;
CREATE INDEX obs_tool_call ON observations(trace_tid, tool_call_id) WHERE tool_call_id IS NOT NULL;
"#,
    // 6: verdicts of the frontier judge (validation and teacher runs). Only synthetic cases go to a cloud model, so
    // the case text is not kept here: the case id, the hash of what was sent and the exact model id are.
    r#"
CREATE TABLE judge_verdicts(
  vid          INTEGER PRIMARY KEY,
  ts_ns        INTEGER NOT NULL,
  suite        TEXT NOT NULL,
  case_id      TEXT NOT NULL,
  subject      TEXT NOT NULL,
  provider     TEXT NOT NULL,
  model_id     TEXT NOT NULL,
  score        REAL NOT NULL CHECK(score >= 0 AND score <= 1),
  pass         INTEGER NOT NULL CHECK(pass IN (0,1)),
  rationale    TEXT NOT NULL DEFAULT '',
  request_hash TEXT NOT NULL,
  CHECK(length(trim(model_id)) > 0)
);
CREATE INDEX judge_verdicts_suite ON judge_verdicts(suite, ts_ns);
"#,
    // 7: the seal of a version is final. A sealed version cannot be unsealed, have its hash changed, or be deleted;
    // sealing always carries a 64-hex hash; no version is born sealed (it is sealed by the freeze transaction).
    r#"
CREATE TRIGGER dataset_versions_sealed_upd BEFORE UPDATE ON dataset_versions
WHEN OLD.sealed = 1
BEGIN SELECT RAISE(ABORT, 'versão selada não muda'); END;
CREATE TRIGGER dataset_versions_sealed_del BEFORE DELETE ON dataset_versions
WHEN OLD.sealed = 1
BEGIN SELECT RAISE(ABORT, 'versão selada não é apagada'); END;
CREATE TRIGGER dataset_versions_seal_needs_hash BEFORE UPDATE ON dataset_versions
WHEN NEW.sealed = 1 AND (NEW.content_hash IS NULL OR length(NEW.content_hash) != 64)
BEGIN SELECT RAISE(ABORT, 'selo sem hash'); END;
CREATE TRIGGER dataset_versions_born_sealed BEFORE INSERT ON dataset_versions
WHEN NEW.sealed != 0
BEGIN SELECT RAISE(ABORT, 'versão nasce aberta'); END;
"#,
    // 8: when each version was created (Conjuntos shows it). Versions from before stay NULL: their date is unknown.
    r#"
ALTER TABLE dataset_versions ADD COLUMN created_ns INTEGER;
"#,
    // 9: a span that started and did not end (`observations.state`: 0 ended, 1 open, 2 interrupted), where its trace is
    // (`traces.run_state`: 0 done, 1 running, 2 interrupted) and who runs it (`open_traces`, only the running ones, so
    // a finished trace costs nothing). Traces from before without a root are interrupted: whoever sent them is
    // unknown, and a span that still arrives puts them back to running. Also the counters of each local day.
    // No CHECK on the two states, on purpose: with them the whole ingestion was 20 % slower (docs/DESEMPENHO.md).
    r#"
ALTER TABLE observations ADD COLUMN state INTEGER NOT NULL DEFAULT 0;
ALTER TABLE traces ADD COLUMN run_state INTEGER NOT NULL DEFAULT 0;
UPDATE traces SET run_state = 2 WHERE has_root = 0;
CREATE INDEX traces_unfinished ON traces(start_ns) WHERE run_state != 0;
CREATE TABLE open_traces(
  tid       INTEGER PRIMARY KEY REFERENCES traces(tid) ON DELETE CASCADE,
  pid       INTEGER,
  pid_start INTEGER,
  seen_ns   INTEGER NOT NULL
);
CREATE TABLE daily_counters(
  day   INTEGER NOT NULL,
  name  TEXT NOT NULL,
  value INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(day, name)
) WITHOUT ROWID;
"#,
    // 10: a deleted text leaves the index right away, not when its segments are merged; who wrote each prompt version
    // (the agent reported it, or the person drafted it); the scores the person defined to give by hand.
    r#"
INSERT INTO trace_fts(trace_fts, rank) VALUES('secure-delete', 1);
ALTER TABLE prompts ADD COLUMN origin TEXT NOT NULL DEFAULT 'agent' CHECK(origin IN ('agent','person'));
CREATE TABLE score_defs(
  name       TEXT PRIMARY KEY COLLATE NOCASE,
  kind       TEXT NOT NULL CHECK(kind IN ('num','bool','cat')),
  min        REAL,
  max        REAL,
  categories TEXT NOT NULL DEFAULT '[]',
  CHECK(kind != 'num' OR (min IS NOT NULL AND max IS NOT NULL AND min < max))
) WITHOUT ROWID;
"#,
    // 11: the content a trace must not keep (`withheld`). What the bases from before hold is taken away in this same
    // transaction, the text index included, by `withhold::clear_old`. `prompt_sources` says which turns sent each prompt
    // text: the texts from before have none, so they go and come back with the next turn. And the id of a score given
    // by hand comes from a number, never from the name the person wrote. Silence and grace are counted in
    // `receiver_clock`: the time the receiver has been running, so neither a suspended machine nor a clock set to another
    // day ends a turn or erases a text. `held_traces`: the cut traces whose content is still here, hidden, waiting for
    // the end of the turn. Their texts are not in the tables everything reads: they are in `held_spans` and `held_scores`, so
    // no query, of today or of tomorrow, finds them. `import_salt` keys the ids made out of words. Each `prompt_sources` row
    // is bound to the very text the turn sent, and goes with it.
    r#"
ALTER TABLE traces ADD COLUMN withheld INTEGER NOT NULL DEFAULT 0;
CREATE TABLE receiver_clock(one INTEGER PRIMARY KEY CHECK(one = 1), run_ns INTEGER NOT NULL);
INSERT INTO receiver_clock VALUES(1, 0);
CREATE TABLE held_traces(
  tid       INTEGER PRIMARY KEY REFERENCES traces(tid) ON DELETE CASCADE,
  since_run INTEGER NOT NULL
);
CREATE TABLE held_spans(
  oid  INTEGER PRIMARY KEY REFERENCES observations(oid) ON DELETE CASCADE,
  tid  INTEGER NOT NULL REFERENCES traces(tid) ON DELETE CASCADE,
  body TEXT NOT NULL
);
CREATE INDEX held_spans_tid ON held_spans(tid);
CREATE TABLE held_scores(
  sid  INTEGER PRIMARY KEY REFERENCES scores(sid) ON DELETE CASCADE,
  tid  INTEGER NOT NULL REFERENCES traces(tid) ON DELETE CASCADE,
  body TEXT NOT NULL
);
CREATE INDEX held_scores_tid ON held_scores(tid);
CREATE TABLE open_traces_new(
  tid       INTEGER PRIMARY KEY REFERENCES traces(tid) ON DELETE CASCADE,
  pid       INTEGER,
  pid_start INTEGER,
  owns      INTEGER NOT NULL,
  seen_run  INTEGER NOT NULL
);
INSERT INTO open_traces_new SELECT tid, pid, pid_start, 0, 0 FROM open_traces;
DROP TABLE open_traces;
ALTER TABLE open_traces_new RENAME TO open_traces;
CREATE TABLE import_salt(one INTEGER PRIMARY KEY CHECK(one = 1), salt BLOB NOT NULL);
INSERT INTO import_salt VALUES(1, randomblob(16));
CREATE TABLE prompt_sources(
  tid     INTEGER NOT NULL REFERENCES traces(tid) ON DELETE CASCADE,
  name    TEXT NOT NULL,
  version INTEGER NOT NULL,
  digest  BLOB NOT NULL,
  PRIMARY KEY(tid, name, version)
) WITHOUT ROWID;
CREATE INDEX prompt_sources_text ON prompt_sources(name, version);
DELETE FROM prompts WHERE origin = 'agent';
-- the person typed this text too (the agent took the draft up): it goes back to being a draft, it is never deleted
ALTER TABLE prompts ADD COLUMN typed INTEGER NOT NULL DEFAULT 0;
ALTER TABLE prompts ADD COLUMN digest BLOB;
-- whatever the reason a text of the agent leaves for, the turns that sent it do not vouch for the next one
CREATE TRIGGER prompts_gone AFTER DELETE ON prompts WHEN OLD.origin = 'agent'
BEGIN DELETE FROM prompt_sources WHERE name = OLD.name AND version = OLD.version; END;
CREATE TRIGGER prompts_back AFTER UPDATE OF origin ON prompts WHEN OLD.origin = 'agent' AND NEW.origin != 'agent'
BEGIN DELETE FROM prompt_sources WHERE name = OLD.name AND version = OLD.version; END;
-- the items that left because their turn had a secret: that they existed, never what they said
CREATE TABLE withheld_items(
  item_id    TEXT PRIMARY KEY,
  version_id INTEGER NOT NULL REFERENCES dataset_versions(id),
  status     TEXT NOT NULL,
  ts_ns      INTEGER NOT NULL,
  reason     TEXT NOT NULL CHECK(reason = 'secret')
) WITHOUT ROWID;
CREATE INDEX withheld_items_version ON withheld_items(version_id);
CREATE TABLE score_defs_new(
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
  kind       TEXT NOT NULL CHECK(kind IN ('num','bool','cat')),
  min        REAL,
  max        REAL,
  categories TEXT NOT NULL DEFAULT '[]',
  CHECK(kind != 'num' OR (min IS NOT NULL AND max IS NOT NULL AND min < max))
);
INSERT INTO score_defs_new(name,kind,min,max,categories) SELECT name,kind,min,max,categories FROM score_defs;
DROP TABLE score_defs;
ALTER TABLE score_defs_new RENAME TO score_defs;
UPDATE scores SET id = 'person-' || COALESCE((SELECT d.id FROM score_defs d WHERE d.name = scores.name), 'x' || sid)
  WHERE source = 'ANNOTATION' AND id = 'person-' || name;
"#,
    // 12: what migration 11 left behind. The text index is written again whole (`clean_index`): its old segments kept the
    // words of every earlier version of a line, because `secure-delete` only covers what is deleted from then on.
    // `seal_items`: the hash of each item of a sealed version, so the text of one whose turn had a secret can go and the
    // version still proves that everything else is as it was frozen. That is the only change a sealed item accepts.
    // `held_prompts`: the prompt texts only hidden turns sent, out of the table everything reads. `chores`: the file has
    // to be written again without the old pages, tried at every opening until it is done.
    r#"
CREATE TABLE seal_items(
  version_id INTEGER NOT NULL REFERENCES dataset_versions(id),
  item_id    TEXT NOT NULL,
  row_hash   TEXT NOT NULL CHECK(length(row_hash) = 64),
  PRIMARY KEY(version_id, item_id)
) WITHOUT ROWID;
DROP TRIGGER dataset_items_sealed_upd;
CREATE TRIGGER dataset_items_sealed_upd BEFORE UPDATE ON dataset_items
WHEN (SELECT sealed FROM dataset_versions WHERE id = OLD.version_id) = 1 AND NOT (
  EXISTS(SELECT 1 FROM withheld_items w WHERE w.item_id = OLD.id)
  AND NEW.input = '' AND NEW.expected_output IS NULL AND NEW.metadata IS NULL AND NEW.reject_reason IS NULL
  AND NEW.scrub_report IS (CASE WHEN OLD.scrub_report IS NULL THEN NULL ELSE '{}' END)
  AND NEW.approved_by IS (CASE WHEN OLD.approved_by IS NULL THEN NULL ELSE '-' END)
  AND NEW.id = OLD.id AND NEW.version_id = OLD.version_id AND NEW.status = OLD.status
  AND NEW.source_trace IS OLD.source_trace AND NEW.source_obs IS OLD.source_obs AND NEW.provenance = OLD.provenance
  AND NEW.taint = OLD.taint AND NEW.split IS OLD.split AND NEW.approved_ns IS OLD.approved_ns
  AND NEW.tainted_override = OLD.tainted_override)
BEGIN SELECT RAISE(ABORT, 'versão selada é imutável'); END;
DROP TRIGGER dataset_items_approved_frozen;
CREATE TRIGGER dataset_items_approved_frozen BEFORE UPDATE ON dataset_items
WHEN OLD.status = 'approved' AND (NEW.status != 'approved' OR NEW.input != OLD.input
     OR IFNULL(NEW.expected_output,'') != IFNULL(OLD.expected_output,''))
  -- in a sealed version the trigger above says what may change
  AND (SELECT sealed FROM dataset_versions WHERE id = OLD.version_id) = 0
BEGIN SELECT RAISE(ABORT, 'item aprovado não muda'); END;
CREATE TABLE held_prompts(
  name    TEXT NOT NULL,
  version INTEGER NOT NULL,
  body    TEXT NOT NULL,
  PRIMARY KEY(name, version)
) WITHOUT ROWID;
CREATE TRIGGER held_prompts_gone AFTER DELETE ON prompts
BEGIN DELETE FROM held_prompts WHERE name = OLD.name AND version = OLD.version; END;
CREATE TABLE chores(name TEXT PRIMARY KEY) WITHOUT ROWID;
INSERT INTO chores SELECT value FROM json_each('["vacuum","wal"]')
  WHERE EXISTS(SELECT 1 FROM traces) OR EXISTS(SELECT 1 FROM dataset_items) OR EXISTS(SELECT 1 FROM prompts);
"#,
    // 13: one root per trace (`roots.rs`): `traces.root_id` is the first that arrived, `observations.outside` where the span is.
    // `prompt_sources.span`: the span that sent the text (empty: not known). `roots::adopt` goes over what is here, and
    // `only_new_writers` closes the base to a process of a version before.
    r#"
ALTER TABLE traces ADD COLUMN root_id BLOB;
CREATE INDEX obs_unsaid ON observations(trace_tid) WHERE outside = 4;
-- why an item of a sealed version left: only its turn says so, and the note keeps the hash the item was frozen with
ALTER TABLE withheld_items ADD COLUMN row_hash TEXT;
UPDATE withheld_items SET row_hash = (SELECT h.row_hash FROM seal_items h
  WHERE h.version_id = withheld_items.version_id AND h.item_id = withheld_items.item_id);
CREATE TRIGGER withheld_items_ins BEFORE INSERT ON withheld_items
WHEN (SELECT sealed FROM dataset_versions WHERE id = NEW.version_id) = 1 AND NOT (
  EXISTS(SELECT 1 FROM dataset_items i JOIN traces t ON t.id = i.source_trace
         WHERE i.id = NEW.item_id AND i.version_id = NEW.version_id AND t.withheld = 1)
  AND NEW.row_hash IS (SELECT h.row_hash FROM seal_items h WHERE h.version_id = NEW.version_id AND h.item_id = NEW.item_id))
BEGIN SELECT RAISE(ABORT, 'item de versão selada só sai por segredo no turno'); END;
CREATE TRIGGER withheld_items_upd BEFORE UPDATE ON withheld_items
BEGIN SELECT RAISE(ABORT, 'a nota de um item retirado não muda'); END;
CREATE TABLE prompt_sources_old AS SELECT tid, name, version, digest FROM prompt_sources;
DROP TABLE prompt_sources;
CREATE TABLE prompt_sources(
  tid     INTEGER NOT NULL REFERENCES traces(tid) ON DELETE CASCADE,
  name    TEXT NOT NULL,
  version INTEGER NOT NULL,
  digest  BLOB NOT NULL,
  span    BLOB NOT NULL,
  PRIMARY KEY(tid, name, version, span)
) WITHOUT ROWID;
INSERT INTO prompt_sources SELECT tid, name, version, digest, x'' FROM prompt_sources_old;
DROP TABLE prompt_sources_old;
CREATE INDEX prompt_sources_text ON prompt_sources(name, version);
"#,
];

/// The hashes of a sealed version are as final as its stamp. Created after migration 12 wrote the ones of the versions
/// sealed before it.
pub(crate) const SEAL_ITEMS_FINAL: &str = r#"
CREATE TRIGGER seal_items_ins BEFORE INSERT ON seal_items
WHEN (SELECT sealed FROM dataset_versions WHERE id = NEW.version_id) = 1
BEGIN SELECT RAISE(ABORT, 'versão selada é imutável'); END;
CREATE TRIGGER seal_items_upd BEFORE UPDATE ON seal_items
BEGIN SELECT RAISE(ABORT, 'versão selada é imutável'); END;
CREATE TRIGGER seal_items_del BEFORE DELETE ON seal_items
BEGIN SELECT RAISE(ABORT, 'versão selada é imutável'); END;
"#;

/// The migration that brought `traces.withheld`.
pub(crate) const WITHHELD: i64 = 11;
/// The migration that cleaned what the one before left in the old pages, and that lets a sealed item lose its text.
pub(crate) const CLEAN: i64 = 12;
/// The migration that gave each trace its one root.
pub(crate) const ROOTS: i64 = 13;

/// `observations.outside` is of migration 13, but the code that migration 11 runs already asks for it.
pub(crate) fn add_outside(c: &rusqlite::Connection) -> rusqlite::Result<()> {
    if !c.prepare("SELECT 1 FROM pragma_table_info('observations') WHERE name='outside'")?.exists([])? {
        c.execute_batch(&format!(
            "ALTER TABLE observations ADD COLUMN outside INTEGER NOT NULL DEFAULT {}",
            crate::roots::UNSAID
        ))?;
    }
    Ok(())
}

/// What a writer has to know to write here. A process that was already running when the base was updated does not look at its
/// version again, and would go on writing by its own rules: it does not have this function, so each write of it fails. A
/// migration that changes the rules again changes the name.
pub(crate) const RULES: &str = "kalango_regras_13_reinicie_o_processo_antigo";

pub(crate) fn know_rules(c: &rusqlite::Connection) -> rusqlite::Result<()> {
    use rusqlite::functions::FunctionFlags;
    let flags = FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC | FunctionFlags::SQLITE_INNOCUOUS;
    c.create_scalar_function(RULES, 0, flags, |_| Ok(1))
}

/// The triggers never do anything: that they name [`RULES`] is enough for the statement of who does not know it to be refused.
pub(crate) fn only_new_writers(c: &rusqlite::Connection) -> rusqlite::Result<()> {
    for t in ["traces", "observations", "scores", "prompts", "dataset_items"] {
        for op in ["INSERT", "UPDATE"] {
            c.execute_batch(&format!(
                "CREATE TRIGGER rules_{t}_{op} BEFORE {op} ON {t} WHEN 0 AND {RULES}() BEGIN SELECT 1; END;"
            ))?;
        }
    }
    Ok(())
}
