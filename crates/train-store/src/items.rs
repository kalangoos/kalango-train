//! Persistência de conjuntos de dados e itens.
//!
//! Escrita **tipada**: só há `save_candidate`, `save_scrubbed`, `save_approved` e `save_rejected`, cada um recebendo
//! o `Item<Estado>` correspondente. Não existe função que grave um registro cru com `status = approved`. As leituras
//! de itens aprovados passam por `Item::<Approved>::from_record` (revalida as provas). O SQL ainda repete as
//! provas em `CHECK`s e triggers (migração 2).

use crate::{json_parse, json_text, Result, Store, StoreError};
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::{HashMap, HashSet};
use train_core::privacy::{Approved, Candidate, Item, ItemRecord, ItemStatus, Rejected, Scrubbed};
use train_core::{Dataset, DatasetKind, DatasetVersion, Provenance, SpanId, Taint, TraceId};

/// An item that left because its turn had a secret: that it existed, how far it had gone and when it left.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WithheldItem {
    pub id: String,
    pub status: ItemStatus,
    pub ts_ns: i64,
}

impl Store {
    /// Prefixo reservado: conjuntos criados por importações de arquivo. Nomes locais não podem usá-lo.
    pub const IMPORT_PREFIX: &'static str = "import:";

    pub fn create_dataset(
        &mut self,
        name: &str,
        kind: DatasetKind,
        description: Option<&str>,
    ) -> Result<Dataset> {
        if name.starts_with(Self::IMPORT_PREFIX) {
            return Err(StoreError::Invalid(format!(
                "o prefixo {:?} é reservado às importações",
                Self::IMPORT_PREFIX
            )));
        }
        self.create_dataset_unchecked(name, kind, description)
    }

    pub(crate) fn create_dataset_unchecked(
        &mut self,
        name: &str,
        kind: DatasetKind,
        description: Option<&str>,
    ) -> Result<Dataset> {
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO datasets(name,kind,description) VALUES(?1,?2,?3)",
            params![name, kind.as_str(), description],
        )?;
        let id = tx.last_insert_rowid();
        tx.execute(
            "INSERT INTO dataset_versions(dataset_id,n,sealed,created_ns) VALUES(?1,1,0,?2)",
            params![id, train_core::time::now_ns()],
        )?;
        tx.commit()?;
        Ok(Dataset {
            id,
            name: name.into(),
            kind,
            description: description.map(str::to_owned),
        })
    }

    pub fn list_datasets(&self) -> Result<Vec<Dataset>> {
        let mut st = self
            .conn
            .prepare("SELECT id,name,kind,description FROM datasets ORDER BY id")?;
        let rows = st.query_map([], |r| {
            Ok(Dataset {
                id: r.get(0)?,
                name: r.get(1)?,
                kind: DatasetKind::parse(&r.get::<_, String>(2)?).unwrap_or(DatasetKind::Sft),
                description: r.get(3)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn latest_version(&self, dataset_id: i64) -> Result<DatasetVersion> {
        Ok(self.conn.query_row(
            "SELECT id,dataset_id,n,content_hash,sealed
             FROM dataset_versions WHERE dataset_id=?1 ORDER BY n DESC LIMIT 1",
            [dataset_id],
            |r| {
                Ok(DatasetVersion {
                    id: r.get(0)?,
                    dataset_id: r.get(1)?,
                    n: r.get(2)?,
                    content_hash: r.get(3)?,
                    sealed: r.get::<_, i64>(4)? != 0,
                })
            },
        )?)
    }

    /// A new, open version of a dataset (`n` = the last + 1). A sealed version is never reopened: changing a frozen
    /// set means a new version.
    pub fn new_version(&mut self, dataset_id: i64) -> Result<DatasetVersion> {
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let n: i64 = tx.query_row(
            "SELECT IFNULL(MAX(n),0)+1 FROM dataset_versions WHERE dataset_id=?1",
            [dataset_id],
            |r| r.get(0),
        )?;
        tx.execute(
            "INSERT INTO dataset_versions(dataset_id,n,sealed,created_ns) VALUES(?1,?2,0,?3)",
            params![dataset_id, n, train_core::time::now_ns()],
        )?;
        let id = tx.last_insert_rowid();
        tx.commit()?;
        Ok(DatasetVersion {
            id,
            dataset_id,
            n,
            content_hash: None,
            sealed: false,
        })
    }

    /// Every version of a dataset, oldest first.
    pub fn versions(&self, dataset_id: i64) -> Result<Vec<DatasetVersion>> {
        let mut st = self.conn.prepare_cached(
            "SELECT id,dataset_id,n,content_hash,sealed FROM dataset_versions WHERE dataset_id=?1 ORDER BY n",
        )?;
        let rows = st.query_map([dataset_id], |r| {
            Ok(DatasetVersion {
                id: r.get(0)?,
                dataset_id: r.get(1)?,
                n: r.get(2)?,
                content_hash: r.get(3)?,
                sealed: r.get::<_, i64>(4)? != 0,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Ids of every sealed version (the frozen evaluation sets): what training must never see.
    pub fn sealed_versions(&self) -> Result<Vec<i64>> {
        let mut st = self
            .conn
            .prepare_cached("SELECT id FROM dataset_versions WHERE sealed=1 ORDER BY id")?;
        let rows = st.query_map([], |r| r.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// One version by its id.
    pub fn versions_by_id(&self, version_id: i64) -> Result<Option<DatasetVersion>> {
        Ok(self
            .conn
            .query_row(
                "SELECT id,dataset_id,n,content_hash,sealed FROM dataset_versions WHERE id=?1",
                [version_id],
                |r| {
                    Ok(DatasetVersion {
                        id: r.get(0)?,
                        dataset_id: r.get(1)?,
                        n: r.get(2)?,
                        content_hash: r.get(3)?,
                        sealed: r.get::<_, i64>(4)? != 0,
                    })
                },
            )
            .optional()?)
    }

    /// The stamp of a version: whether it is sealed and its hash.
    fn seal_of(&self, version_id: i64) -> Result<(bool, Option<String>)> {
        self.conn
            .query_row("SELECT sealed, content_hash FROM dataset_versions WHERE id=?1", [version_id], |r| {
                Ok((r.get::<_, i64>(0)? != 0, r.get(1)?))
            })
            .optional()?
            .ok_or_else(|| StoreError::Invalid(format!("a versão {version_id} não existe")))
    }

    /// Checks a sealed version against its stamp (an open version passes); one that lost the text of an item to a secret
    /// passes when that is all that changed. Every read of a version's items runs it,
    /// so a frozen evaluation set that changed under the store is refused wherever it would be used.
    pub fn verify_seal(&self, version_id: i64) -> Result<()> {
        let (sealed, hash) = self.seal_of(version_id)?;
        if !sealed {
            return Ok(());
        }
        let records = raw_item_records(&self.conn, version_id, None)?;
        let gone = self.withheld_ids(version_id)?;
        let whole = !records.iter().any(|r| gone.contains(&r.id));
        let fine = if whole {
            hash.as_deref() == Some(seal_hash(&records).as_str())
        } else {
            // the text of some items is gone, so the stamp of the whole cannot be made again: each of the others has to be
            // the very one that was frozen, and those have to be empty and nothing else
            let mut st = self
                .conn
                .prepare_cached("SELECT item_id, row_hash FROM seal_items WHERE version_id=?1")?;
            let frozen: HashMap<String, String> = st
                .query_map([version_id], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<std::result::Result<_, _>>()?;
            // the note of one that left says the hash it had
            let notes: HashMap<String, Option<String>> = self
                .conn
                .prepare_cached("SELECT item_id, row_hash FROM withheld_items WHERE version_id=?1 AND reason='secret'")?
                .query_map([version_id], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<std::result::Result<_, _>>()?;
            frozen.len() == records.len()
                && records.iter().all(|r| match frozen.get(&r.id) {
                    Some(h) if gone.contains(&r.id) => {
                        is_erased(r) && notes.get(&r.id).is_some_and(|n| n.as_ref() == Some(h))
                    }
                    Some(h) => *h == row_hash(r),
                    None => false,
                })
        };
        if !fine {
            return Err(StoreError::Tampered(version_id));
        }
        Ok(())
    }

    /// Freezes a version in one transaction: writes the approved items, computes the hash over what was written and
    /// seals with it. Either all of it happens or none (a half-written frozen set is never left). Returns the hash.
    pub fn freeze_version(&mut self, version_id: i64, items: &[Item<Approved>]) -> Result<String> {
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        let r = (|| -> Result<String> {
            let (sealed, _) = self.seal_of(version_id)?;
            if sealed {
                return Err(StoreError::Invalid(format!("a versão {version_id} já está selada")));
            }
            for it in items {
                // sealed without it, the version would pass for whole
                if !self.upsert_item(version_id, &it.to_record(), true)? {
                    return Err(StoreError::Invalid("um dos itens veio de um turno com segredo: congele de novo".into()));
                }
            }
            self.seal_in_tx(version_id)
        })();
        match r {
            Ok(h) => {
                self.conn.execute_batch("COMMIT")?;
                Ok(h)
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }

    fn seal_in_tx(&mut self, version_id: i64) -> Result<String> {
        let records = raw_item_records(&self.conn, version_id, None)?;
        let hash = seal_hash(&records);
        write_hashes(&self.conn, version_id, &records)?;
        let n = self.conn.execute(
            "UPDATE dataset_versions SET content_hash=?2, sealed=1 WHERE id=?1 AND sealed=0",
            params![version_id, hash],
        )?;
        if n == 0 {
            return Err(StoreError::Invalid(format!("a versão {version_id} não existe ou já está selada")));
        }
        Ok(hash)
    }

    fn withheld_ids(&self, version_id: i64) -> Result<HashSet<String>> {
        Ok(self.withheld_items(version_id)?.into_iter().map(|w| w.id).collect())
    }

    /// The items of a version that left because their turn had a secret, the newest first. Of a sealed version the empty
    /// line stays in the base (`erase_sealed`), and no reading returns it.
    pub fn withheld_items(&self, version_id: i64) -> Result<Vec<WithheldItem>> {
        let mut st = self.conn.prepare_cached(
            "SELECT item_id, status, ts_ns FROM withheld_items WHERE version_id=?1 ORDER BY ts_ns DESC, item_id",
        )?;
        let rows = st.query_map([version_id], |r| {
            Ok(WithheldItem {
                id: r.get(0)?,
                status: ItemStatus::parse(&r.get::<_, String>(1)?).unwrap_or(ItemStatus::Candidate),
                ts_ns: r.get(2)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn status_counts(&self, version_id: i64) -> Result<Vec<(ItemStatus, i64)>> {
        let mut st = self.conn.prepare_cached(
            "SELECT status, COUNT(*) FROM dataset_items WHERE version_id=?1 GROUP BY status ORDER BY status",
        )?;
        let rows = st.query_map([version_id], |r| {
            Ok((
                ItemStatus::parse(&r.get::<_, String>(0)?).unwrap_or(ItemStatus::Candidate),
                r.get(1)?,
            ))
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Whether any item (in any dataset) already came from this observation: the candidate extractor runs again over
    /// the same traces without making the same candidate twice.
    pub fn has_item_from(&self, source_obs: SpanId) -> Result<bool> {
        Ok(self
            .conn
            .query_row(
                "SELECT 1 FROM dataset_items WHERE source_obs=?1 LIMIT 1",
                [source_obs.as_bytes().to_vec()],
                |_| Ok(()),
            )
            .optional()?
            .is_some())
    }

    /// One item's flat record, wherever it is.
    pub fn item_record(&self, id: &str) -> Result<Option<(i64, ItemRecord)>> {
        let version: Option<i64> = self
            .conn
            .query_row("SELECT version_id FROM dataset_items WHERE id=?1", [id], |r| r.get(0))
            .optional()?;
        let Some(v) = version else { return Ok(None) };
        Ok(self
            .item_records(v, None)?
            .into_iter()
            .find(|r| r.id == id)
            .map(|r| (v, r)))
    }

    /// Moves an item to a split (`train`, `validation`, `eval`). A sealed version refuses (SQL trigger).
    pub fn set_split(&mut self, item_id: &str, split: Option<&str>) -> Result<()> {
        let n = self.conn.execute(
            "UPDATE dataset_items SET split=?2 WHERE id=?1",
            params![item_id, split],
        )?;
        if n == 0 {
            return Err(StoreError::Invalid(format!("item {item_id:?} não existe")));
        }
        Ok(())
    }

    /// Sela a versão com o hash do que ela tem (imutável a partir daqui), numa transação. Devolve o hash.
    pub fn seal_version(&mut self, version_id: i64) -> Result<String> {
        self.freeze_version(version_id, &[])
    }

    /// `overwrite = true`: atualiza o item de mesmo id **só se estiver na mesma versão** (um id nunca "sequestra" o
    /// item de outra versão). `overwrite = false` (importações): nunca toca num item que já existe. Devolve se gravou.
    fn upsert_item(&mut self, version_id: i64, r: &ItemRecord, overwrite: bool) -> Result<bool> {
        let on_conflict = if overwrite {
            "ON CONFLICT(id) DO UPDATE SET status=excluded.status, input=excluded.input,
               expected_output=excluded.expected_output, metadata=excluded.metadata, provenance=excluded.provenance,
               taint=excluded.taint, split=excluded.split, scrub_report=excluded.scrub_report,
               approved_by=excluded.approved_by, approved_ns=excluded.approved_ns,
               tainted_override=excluded.tainted_override, reject_reason=excluded.reject_reason
             WHERE dataset_items.version_id = excluded.version_id"
        } else {
            "ON CONFLICT(id) DO NOTHING"
        };
        let sql = format!(
            "INSERT INTO dataset_items(id,version_id,status,input,expected_output,metadata,source_trace,source_obs,
               provenance,taint,split,scrub_report,approved_by,approved_ns,tainted_override,reject_reason)
             SELECT ?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16
             -- the turn may have turned out to have a secret after the item was read from it
             WHERE NOT EXISTS(SELECT 1 FROM traces WHERE id=?7 AND withheld=1)
               AND NOT EXISTS(SELECT 1 FROM withheld_items WHERE item_id=?1) {on_conflict}"
        );
        let n = self.conn.execute(
            &sql,
            params![
                r.id,
                version_id,
                r.status.as_str(),
                r.input,
                r.expected_output,
                json_text(&r.metadata),
                r.source_trace.map(|t| t.as_bytes().to_vec()),
                r.source_obs.map(|t| t.as_bytes().to_vec()),
                r.provenance.to_string(),
                r.taint.bits(),
                r.split,
                r.scrub_report
                    .as_ref()
                    .map(serde_json::to_string)
                    .transpose()?,
                r.approved_by,
                r.approved_ns,
                r.tainted_override,
                r.reject_reason,
            ],
        )?;
        let gone = n == 0
            && self
                .conn
                .prepare_cached("SELECT 1 FROM withheld_items WHERE item_id=?1")?
                .exists([&r.id])?;
        if gone || (n == 0 && self.of_secret_turn(r)?) {
            self.conn.execute(
                "INSERT OR IGNORE INTO withheld_items(item_id,version_id,status,ts_ns,reason) VALUES(?1,?2,?3,?4,'secret')",
                params![r.id, version_id, r.status.as_str(), train_core::time::now_ns()],
            )?;
            return Ok(false);
        }
        if n == 0 && overwrite {
            return Err(StoreError::Invalid(format!(
                "o id de item {:?} já existe em outra versão",
                r.id
            )));
        }
        Ok(n > 0)
    }

    /// The turn the item came from had a secret in its context.
    fn of_secret_turn(&self, r: &ItemRecord) -> Result<bool> {
        let Some(t) = r.source_trace else { return Ok(false) };
        let fine = self.no_secret_source_sql("?1");
        Ok(!self
            .conn
            .prepare_cached(&format!("SELECT {fine}"))?
            .query_row([&t.as_bytes()[..]], |r| r.get::<_, bool>(0))?)
    }

    /// Grava um candidato **só se o id ainda não existe** (usado pelas importações). `false` = já existia, intacto.
    pub fn save_candidate_new(
        &mut self,
        version_id: i64,
        item: &Item<Candidate>,
    ) -> Result<bool> {
        self.upsert_item(version_id, &item.to_record(), false)
    }

    pub fn save_candidate(&mut self, version_id: i64, item: &Item<Candidate>) -> Result<()> {
        self.upsert_item(version_id, &item.to_record(), true)
            .map(drop)
    }
    pub fn save_scrubbed(&mut self, version_id: i64, item: &Item<Scrubbed>) -> Result<()> {
        self.upsert_item(version_id, &item.to_record(), true)
            .map(drop)
    }
    /// Grava um item limpo **só se o id ainda não existe** em nenhuma versão nem estado: nunca sobrescreve uma
    /// decisão que a pessoa já tomou. `false` = já existia, intacto.
    pub fn save_scrubbed_new(&mut self, version_id: i64, item: &Item<Scrubbed>) -> Result<bool> {
        self.upsert_item(version_id, &item.to_record(), false)
    }
    pub fn save_approved(&mut self, version_id: i64, item: &Item<Approved>) -> Result<()> {
        // silence would pass for an approval
        if !self.upsert_item(version_id, &item.to_record(), true)? {
            return Err(StoreError::Invalid(
                "o turno deste item teve um segredo no contexto: o item não pode ser guardado".into(),
            ));
        }
        Ok(())
    }
    pub fn save_rejected(&mut self, version_id: i64, item: &Item<Rejected>) -> Result<()> {
        self.upsert_item(version_id, &item.to_record(), true)
            .map(drop)
    }

    /// Registros planos de uma versão (para a fila de revisão). **Não** são prova de aprovação. An item of a sealed version
    /// whose turn turned out to have a secret stays in the base (the seal) and is left out here.
    pub fn item_records(
        &self,
        version_id: i64,
        status: Option<ItemStatus>,
    ) -> Result<Vec<ItemRecord>> {
        self.verify_seal(version_id)?;
        let mut out = raw_item_records(&self.conn, version_id, status)?;
        // its trace may be gone by now (retention), so the note of the item counts by itself
        let gone = self.withheld_ids(version_id)?;
        let mut held = Vec::with_capacity(out.len());
        for r in &out {
            held.push(gone.contains(&r.id) || self.of_secret_turn(r)?);
        }
        let mut held = held.into_iter();
        out.retain(|_| !held.next().unwrap_or(false));
        Ok(out)
    }

    /// Única fonte de itens para exportação: só `approved`, revalidados.
    pub fn approved_items(&self, version_id: i64) -> Result<Vec<Item<Approved>>> {
        let mut out = Vec::new();
        for rec in self.item_records(version_id, Some(ItemStatus::Approved))? {
            let id = rec.id.clone();
            out.push(
                Item::<Approved>::from_record(rec).map_err(|e| {
                    StoreError::Invalid(format!("item {id} aprovado sem prova: {e}"))
                })?,
            );
        }
        Ok(out)
    }

    pub fn dataset_by_name(&self, name: &str) -> Result<Option<Dataset>> {
        Ok(self.list_datasets()?.into_iter().find(|d| d.name == name))
    }

    /// Deletes a dataset whole: its versions and every item of them, in one transaction. A dataset with a sealed version
    /// is a frozen evaluation and stays (the base refuses it too). Returns how many items went.
    pub fn delete_dataset(&mut self, name: &str) -> Result<usize> {
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let id: i64 = tx
            .query_row("SELECT id FROM datasets WHERE name=?1", [name], |r| r.get(0))
            .optional()?
            .ok_or_else(|| StoreError::Invalid(format!("o conjunto {name:?} não existe")))?;
        let sealed: i64 = tx.query_row(
            "SELECT COUNT(*) FROM dataset_versions WHERE dataset_id=?1 AND sealed=1",
            [id],
            |r| r.get(0),
        )?;
        if sealed > 0 {
            return Err(StoreError::Invalid(format!(
                "o conjunto {name:?} tem uma versão selada: a avaliação congelada não é apagada"
            )));
        }
        let of = "(SELECT id FROM dataset_versions WHERE dataset_id=?1)";
        tx.execute(&format!("DELETE FROM withheld_items WHERE version_id IN {of}"), [id])?;
        let n = tx.execute(&format!("DELETE FROM dataset_items WHERE version_id IN {of}"), [id])?;
        tx.execute("DELETE FROM dataset_versions WHERE dataset_id=?1", [id])?;
        tx.execute("DELETE FROM datasets WHERE id=?1", [id])?;
        tx.commit()?;
        Ok(n)
    }

    /// The person takes an approval back: the item waits for review again, with the same cleaned content and scrub report
    /// and without the approval. Only in an open version (what is frozen stays).
    pub fn take_back(&mut self, id: &str) -> Result<()> {
        let held = self.item_record(id)?.filter(|(_, r)| r.status == ItemStatus::Approved);
        let Some((version, mut r)) = held else {
            return Err(StoreError::Invalid(format!("o item {id:?} não está aprovado")));
        };
        (r.status, r.split, r.approved_by, r.approved_ns, r.tainted_override) =
            (ItemStatus::Scrubbed, None, None, None, false);
        let item = Item::<Scrubbed>::from_record(r)
            .map_err(|e| StoreError::Invalid(format!("item {id}: {e}")))?;
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        // an approved line does not change (trigger), so it leaves and comes back without the approval; a sealed version
        // refuses the first step
        let done = (|| -> Result<bool> {
            let n = self
                .conn
                .execute("DELETE FROM dataset_items WHERE id=?1 AND status='approved'", [id])?;
            Ok(n == 1 && self.upsert_item(version, &item.to_record(), false)?)
        })();
        match done {
            Ok(true) => Ok(self.conn.execute_batch("COMMIT")?),
            other => {
                let _ = self.conn.execute_batch("ROLLBACK");
                other?;
                Err(StoreError::Invalid(format!("o item {id:?} mudou enquanto isso")))
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn item_status(&self, id: &str) -> Result<Option<ItemStatus>> {
        Ok(self
            .conn
            .query_row("SELECT status FROM dataset_items WHERE id=?1", [id], |r| {
                r.get::<_, String>(0)
            })
            .optional()?
            .and_then(|s| ItemStatus::parse(&s)))
    }
}

fn raw_item_records(
    c: &Connection,
    version_id: i64,
    status: Option<ItemStatus>,
) -> Result<Vec<ItemRecord>> {
    let mut st = c.prepare_cached(
        "SELECT id,status,input,expected_output,metadata,source_trace,source_obs,provenance,taint,split,
                scrub_report,approved_by,approved_ns,tainted_override,reject_reason
         FROM dataset_items WHERE version_id=?1 AND (?2 IS NULL OR status=?2) ORDER BY id",
    )?;
    let rows = st.query_map(params![version_id, status.map(ItemStatus::as_str)], |r| {
        Ok(ItemRecord {
            id: r.get(0)?,
            status: ItemStatus::parse(&r.get::<_, String>(1)?).unwrap_or(ItemStatus::Candidate),
            input: r.get(2)?,
            expected_output: r.get(3)?,
            metadata: json_parse(r.get(4)?),
            source_trace: r
                .get::<_, Option<Vec<u8>>>(5)?
                .and_then(|b| TraceId::from_slice(&b)),
            source_obs: r
                .get::<_, Option<Vec<u8>>>(6)?
                .and_then(|b| SpanId::from_slice(&b)),
            provenance: r
                .get::<_, String>(7)?
                .parse()
                .unwrap_or(Provenance::Unknown),
            taint: Taint::from_bits(r.get::<_, i64>(8)? as u8),
            split: r.get(9)?,
            scrub_report: r
                .get::<_, Option<String>>(10)?
                .and_then(|t| serde_json::from_str(&t).ok()),
            approved_by: r.get(11)?,
            approved_ns: r.get(12)?,
            tainted_override: r.get::<_, i64>(13)? != 0,
            reject_reason: r.get(14)?,
        })
    })?;
    Ok(rows.collect::<std::result::Result<_, _>>()?)
}

/// What of an item counts for the seal: everything that defines it.
fn row_text(r: &ItemRecord) -> String {
    serde_json::json!([
        r.id,
        r.status.as_str(),
        r.input,
        r.expected_output,
        r.metadata,
        r.provenance.to_string(),
        r.taint.bits(),
        r.split,
        r.approved_by,
        r.approved_ns,
        r.tainted_override,
    ])
    .to_string()
}

fn hex(h: impl AsRef<[u8]>) -> String {
    h.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

fn row_hash(r: &ItemRecord) -> String {
    use sha2::{Digest, Sha256};
    hex(Sha256::digest(row_text(r).as_bytes()))
}

/// The hash a sealed version is stamped with: SHA-256 over every item of the version in id order, each item as the
/// JSON of everything that defines it (id, status, input, expected output, metadata, provenance, taint, split,
/// approval). Changing any of these, the expected answer included, changes the hash.
pub fn seal_hash(records: &[ItemRecord]) -> String {
    use sha2::{Digest, Sha256};
    let mut rows: Vec<String> = records.iter().map(row_text).collect();
    rows.sort();
    let mut h = Sha256::new();
    for row in &rows {
        h.update(row.as_bytes());
        h.update(b"\n");
    }
    hex(h.finalize())
}

fn write_hashes(c: &Connection, version_id: i64, records: &[ItemRecord]) -> Result<()> {
    let mut st = c.prepare_cached("INSERT INTO seal_items(version_id,item_id,row_hash) VALUES(?1,?2,?3)")?;
    for r in records {
        st.execute(params![version_id, r.id, row_hash(r)])?;
    }
    Ok(())
}

/// Migration 12: the hash of each item of the versions sealed before it. One that does not match its stamp gets none, and
/// stays refused.
pub(crate) fn hash_sealed(c: &Connection) -> Result<()> {
    let sealed: Vec<(i64, Option<String>)> = c
        .prepare("SELECT id, content_hash FROM dataset_versions WHERE sealed=1")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<std::result::Result<_, _>>()?;
    for (v, hash) in sealed {
        let records = raw_item_records(c, v, None)?;
        if hash.as_deref() == Some(seal_hash(&records).as_str()) {
            write_hashes(c, v, &records)?;
        }
    }
    Ok(())
}

/// Takes the text out of the items of sealed versions whose turn had a secret. The line stays, empty: its id, its state and
/// its origin, and the hash of what it was in `seal_items`. The schema lets a sealed item change only like this.
pub(crate) fn erase_sealed(c: &Connection) -> Result<usize> {
    Ok(c.prepare_cached(
        "UPDATE dataset_items SET input='', expected_output=NULL, metadata=NULL, reject_reason=NULL,
           scrub_report=CASE WHEN scrub_report IS NULL THEN NULL ELSE '{}' END,
           approved_by=CASE WHEN approved_by IS NULL THEN NULL ELSE '-' END
         WHERE id IN (SELECT item_id FROM withheld_items)
           AND (input!='' OR expected_output IS NOT NULL OR metadata IS NOT NULL OR reject_reason IS NOT NULL
                OR scrub_report!='{}' OR approved_by!='-')
           AND version_id IN (SELECT id FROM dataset_versions WHERE sealed=1)",
    )?
    .execute([])?)
}

/// The line [`erase_sealed`] leaves.
fn is_erased(r: &ItemRecord) -> bool {
    r.input.is_empty()
        && r.expected_output.is_none()
        && r.metadata.is_null()
        && r.reject_reason.is_none()
        && r.approved_by.as_deref().is_none_or(|b| b == "-")
}
