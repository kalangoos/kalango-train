//! Ids made out of words. A plain hash of "maria souza" could be confirmed with a list of names by whoever sees it: this one
//! is keyed with a number only this base has (`import_salt`, never exported). The same words give the same id here.

use crate::{validate, Result, Store};
use rusqlite::Connection;
use sha2::{Digest, Sha256};
use train_core::{SpanId, TraceId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ids([u8; 16]);

impl Ids {
    pub(crate) fn hash(&self, s: &str) -> [u8; 32] {
        // the key has a fixed length and comes first; the digest is cut to the size of the id, so it cannot be extended
        Sha256::new().chain_update(self.0).chain_update(s).finalize().into()
    }

    /// Id de rastro a partir de um id qualquer do Langfuse: 32 hex (com ou sem hífens) é usado; senão, hash estável.
    pub(crate) fn trace(&self, s: &str) -> TraceId {
        let compact: String = s.chars().filter(|c| *c != '-').collect();
        TraceId::from_hex(&compact)
            .or_else(|| TraceId::from_slice(&self.hash(s)[..16]))
            .unwrap_or_else(|| TraceId::from_slice(&[1; 16]).expect("não-zero"))
    }

    pub(crate) fn span(&self, s: &str) -> SpanId {
        SpanId::from_hex(s)
            .or_else(|| SpanId::from_slice(&self.hash(s)[..8]))
            .unwrap_or_else(|| SpanId::from_slice(&[1; 8]).expect("não-zero"))
    }

    pub(crate) fn hex16(&self, s: &str) -> String {
        self.hash(s)[..8].iter().map(|b| format!("{b:02x}")).collect()
    }

    /// An identifier as it is when it has the shape of one; anything else (a phrase, an e-mail) becomes `id-<hash>`.
    pub fn label(&self, s: &str) -> String {
        if validate::is_label(s) {
            s.to_owned()
        } else {
            format!("id-{}", self.hex16(s))
        }
    }
}

/// The id is one made by [`Ids::label`]: it tells turns apart and says nothing to a person.
pub fn is_hash(s: &str) -> bool {
    s.strip_prefix("id-")
        .is_some_and(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn load(c: &Connection) -> rusqlite::Result<Ids> {
    c.prepare_cached("SELECT salt FROM import_salt")?
        .query_row([], |r| r.get(0))
        .map(Ids)
}

/// [`Ids::label`] with the key of this base, read only when it is needed. A base no writer has migrated yet has no key:
/// there the words are left out.
pub(crate) fn label(c: &Connection, s: Option<&str>) -> Option<String> {
    let s = s.filter(|s| !s.is_empty())?;
    if validate::is_label(s) {
        return Some(s.to_owned());
    }
    load(c).ok().map(|ids| ids.label(s))
}

/// SQL: `col` is not an identifier by its shape (the same rule as [`validate::is_label`]).
pub(crate) fn not_label(col: &str) -> String {
    format!("({col} GLOB '*[^A-Za-z0-9_.:-]*' OR length({col}) > 64)")
}

impl Store {
    pub fn ids(&self) -> Result<Ids> {
        Ok(load(&self.conn)?)
    }
}
