//! Text normalization and stable hashes shared by deduplication, splits and contamination. Every hash here is
//! fixed by this file (FNV-1a + SplitMix64), never by the standard library's hasher, whose output may change between
//! Rust versions: a split or a contamination report must come out the same next year.

use sha2::{Digest, Sha256};

/// Lowercase, whitespace collapsed, punctuation at the edges of words dropped: two texts that differ only in
/// spacing, case or a trailing period normalize to the same string.
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        let w = word.trim_matches(|c: char| !c.is_alphanumeric() && c != '<' && c != '>' && c != '_');
        if w.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        for c in w.chars() {
            out.extend(c.to_lowercase());
        }
    }
    out
}

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Hex SHA-256: the content hash of a sealed set and of a request sent to a judge.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Exact-duplicate key: the hash of the normalized text.
pub fn exact_key(text: &str) -> u64 {
    fnv1a64(normalize(text).as_bytes())
}

/// Hashes of the word n-grams of the normalized text (shorter texts give one gram: the whole text).
pub fn ngram_hashes(text: &str, n: usize) -> Vec<u64> {
    let norm = normalize(text);
    let words: Vec<&str> = norm.split(' ').filter(|w| !w.is_empty()).collect();
    if words.is_empty() {
        return Vec::new();
    }
    if words.len() <= n {
        return vec![fnv1a64(norm.as_bytes())];
    }
    let mut out: Vec<u64> = words.windows(n).map(|w| fnv1a64(w.join(" ").as_bytes())).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// MinHash signature over word shingles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinHash(pub Vec<u64>);

pub const MINHASH_PERMUTATIONS: usize = 64;
pub const SHINGLE: usize = 3;

impl MinHash {
    pub fn of(text: &str) -> MinHash {
        let shingles = ngram_hashes(text, SHINGLE);
        let mut sig = vec![u64::MAX; MINHASH_PERMUTATIONS];
        for s in shingles {
            for (i, slot) in sig.iter_mut().enumerate() {
                let h = splitmix64(s ^ splitmix64(i as u64 + 1));
                if h < *slot {
                    *slot = h;
                }
            }
        }
        MinHash(sig)
    }

    /// Estimated Jaccard similarity of the shingle sets.
    pub fn similarity(&self, other: &MinHash) -> f64 {
        if self.0.is_empty() || self.0[0] == u64::MAX || other.0[0] == u64::MAX {
            return 0.0;
        }
        let same = self.0.iter().zip(&other.0).filter(|(a, b)| a == b).count();
        same as f64 / self.0.len() as f64
    }

    /// LSH bands (8 bands of 8 rows): two signatures sharing a band are compared; similar texts share one with high
    /// probability, so near-duplicate search is not quadratic.
    pub fn bands(&self) -> Vec<u64> {
        self.0
            .chunks(8)
            .enumerate()
            .map(|(i, rows)| {
                let mut h = splitmix64(i as u64);
                for r in rows {
                    h = splitmix64(h ^ r);
                }
                h
            })
            .collect()
    }
}

/// A number in [0, 1) from a key: stable splits ("this session is in validation") come from it.
pub fn unit_interval(key: &str, salt: &str) -> f64 {
    let h = splitmix64(fnv1a64(salt.as_bytes()) ^ fnv1a64(key.as_bytes()));
    (h >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_ignores_case_spacing_and_edge_punctuation() {
        assert_eq!(normalize("  Olá,   MUNDO!\n"), "olá mundo");
        assert_eq!(exact_key("Mova os PDFs."), exact_key("mova   os pdfs"));
        assert_ne!(exact_key("mova os pdfs"), exact_key("mova os docs"));
        assert_eq!(normalize("<EMAIL_1>"), "<email_1>");
    }

    #[test]
    fn minhash_tracks_similarity() {
        let a = MinHash::of("liste os arquivos da pasta Documentos e mova os PDFs para a pasta Relatórios agora");
        let b = MinHash::of("liste os arquivos da pasta Documentos e mova os PDFs para a pasta Relatórios hoje");
        let c = MinHash::of("qual é a previsão do tempo para amanhã em São Paulo segundo o serviço");
        assert!(a.similarity(&b) > 0.6, "{}", a.similarity(&b));
        assert!(a.similarity(&c) < 0.2, "{}", a.similarity(&c));
        assert_eq!(a.similarity(&a), 1.0);
        assert_eq!(MinHash::of("").similarity(&a), 0.0);
    }

    #[test]
    fn stable_values() {
        // fixed forever: a change here moves every split
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"a"), 0xaf63_dc4c_8601_ec8c);
        let u = unit_interval("sessao-1", "split");
        assert!((0.0..1.0).contains(&u));
        assert_eq!(u, unit_interval("sessao-1", "split"));
        assert_ne!(u, unit_interval("sessao-2", "split"));
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
