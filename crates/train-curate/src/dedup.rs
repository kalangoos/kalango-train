//! Deduplication (PLANO §7, step 3): exact (hash of the normalized text) and near (MinHash with LSH bands, Jaccard
//! threshold from the person's rules). Of each group the item with the highest quality stays.

use crate::text::{exact_key, MinHash};
use std::collections::HashMap;

/// What to compare of an item: its text after scrubbing.
#[derive(Clone, Debug)]
pub struct Entry {
    pub id: String,
    pub text: String,
    pub quality: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Duplicate {
    pub id: String,
    /// The item that stays.
    pub of: String,
    pub similarity: f64,
}

/// The items to drop as duplicates. `existing` are already in the dataset (they always stay: a new item never
/// replaces one the person may have seen); `incoming` are the new ones. `threshold` is the Jaccard similarity from
/// which two items count as the same (1.0 = exact only).
pub fn find(existing: &[Entry], incoming: &[Entry], threshold: f64) -> Vec<Duplicate> {
    find_with_nearest(existing, incoming, threshold).0
}

/// [`find`], and for each incoming item that stays, the closest item the deduplication compared it with (an item in
/// one of its MinHash bands) and their similarity, below the threshold. An item that shares no band with any other
/// has no entry: nothing came close enough to be compared.
pub fn find_with_nearest(existing: &[Entry], incoming: &[Entry], threshold: f64) -> (Vec<Duplicate>, Vec<Duplicate>) {
    let mut order: Vec<usize> = (0..incoming.len()).collect();
    // the best first, so it is the one that stays
    order.sort_by(|&a, &b| {
        incoming[b]
            .quality
            .partial_cmp(&incoming[a].quality)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(incoming[a].id.cmp(&incoming[b].id))
    });
    let mut kept: Vec<(String, u64, MinHash)> = Vec::new();
    let mut exact: HashMap<u64, String> = HashMap::new();
    let mut bands: HashMap<(usize, u64), Vec<usize>> = HashMap::new();
    let add_kept = |id: &str, text: &str, mh: MinHash, kept: &mut Vec<(String, u64, MinHash)>, exact: &mut HashMap<u64, String>, bands: &mut HashMap<(usize, u64), Vec<usize>>| {
        let k = exact_key(text);
        let idx = kept.len();
        for (b, h) in mh.bands().into_iter().enumerate() {
            bands.entry((b, h)).or_default().push(idx);
        }
        exact.entry(k).or_insert_with(|| id.to_owned());
        kept.push((id.to_owned(), k, mh));
    };
    for e in existing {
        add_kept(&e.id, &e.text, MinHash::of(&e.text), &mut kept, &mut exact, &mut bands);
    }
    let mut out = Vec::new();
    let mut nearest = Vec::new();
    for i in order {
        let e = &incoming[i];
        let k = exact_key(&e.text);
        if let Some(of) = exact.get(&k) {
            out.push(Duplicate {
                id: e.id.clone(),
                of: of.clone(),
                similarity: 1.0,
            });
            continue;
        }
        let mh = MinHash::of(&e.text);
        let mut best: Option<(f64, usize)> = None;
        for (b, h) in mh.bands().into_iter().enumerate() {
            for &j in bands.get(&(b, h)).map(Vec::as_slice).unwrap_or(&[]) {
                let sim = mh.similarity(&kept[j].2);
                if best.is_none_or(|(s, _)| sim > s) {
                    best = Some((sim, j));
                }
            }
        }
        match best {
            Some((sim, j)) if threshold < 1.0 && sim >= threshold => {
                out.push(Duplicate { id: e.id.clone(), of: kept[j].0.clone(), similarity: sim });
                continue;
            }
            Some((sim, j)) => nearest.push(Duplicate { id: e.id.clone(), of: kept[j].0.clone(), similarity: sim }),
            None => {}
        }
        add_kept(&e.id, &e.text, mh, &mut kept, &mut exact, &mut bands);
    }
    (out, nearest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(id: &str, text: &str, q: f64) -> Entry {
        Entry { id: id.into(), text: text.into(), quality: q }
    }

    #[test]
    fn exact_and_near_keep_the_best() {
        let base = "crie um fluxo chamado backup diário que copia a pasta Documentos para o disco externo toda noite";
        let incoming = vec![
            e("a", base, 0.5),
            e("b", &base.to_uppercase(), 0.9),
            e("c", &format!("{base} às 22h"), 0.6),
            e("d", "abra o aplicativo de música e toque a lista de trabalho agora mesmo por favor", 0.5),
        ];
        let d = find(&[], &incoming, 0.7);
        let ids: Vec<&str> = d.iter().map(|x| x.id.as_str()).collect();
        assert!(ids.contains(&"a"), "{d:?}");
        assert!(ids.contains(&"c"), "{d:?}");
        assert!(!ids.contains(&"b"), "the best stays");
        assert!(!ids.contains(&"d"));
        assert!(d.iter().all(|x| x.of == "b"));
        // exact only
        let d = find(&[], &incoming, 1.0);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].id, "a");
        // what stays carries its closest compared item ("parecida 0,94" on the screen): c is close to b but kept
        let (_, near) = find_with_nearest(&[], &incoming, 1.0);
        let c = near.iter().find(|n| n.id == "c").expect("c was compared with b");
        assert!(c.of == "b" && c.similarity > 0.5 && c.similarity < 1.0, "{c:?}");
        assert!(near.iter().all(|n| n.id != "b" && n.id != "a"), "the first kept had nothing to compare; a left: {near:?}");
    }

    #[test]
    fn existing_items_always_stay() {
        let d = find(&[e("old", "liste a pasta Downloads", 0.1)], &[e("new", "Liste a pasta downloads.", 1.0)], 0.9);
        assert_eq!(d, vec![Duplicate { id: "new".into(), of: "old".into(), similarity: 1.0 }]);
    }
}
