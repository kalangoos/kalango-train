//! Modelos › Comparar: two models on the very same items, from the evaluations kept (`crate::evals`). Nothing is
//! evaluated here and nothing is promoted from here: the gate has its own run and its own rule.

use std::collections::HashMap;
use std::path::Path;

use train_eval::gate::{paired_bootstrap, Interval};

use crate::cycle::{self, Paths};
use crate::evals::{self, End, Record, What};
use crate::i18n::{tr, trf};

pub const RESAMPLES: u32 = 10_000;
pub const SEED: u64 = 7;

/// A model that can be compared.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub active: bool,
    pub archived: bool,
    /// The registry's word for it (`cycle::ModelRow::state`).
    pub state: &'static str,
    pub base: String,
    /// The folder's name of the training that made it.
    pub run: Option<String>,
    pub lora: bool,
    sha256: String,
}

impl Model {
    /// What it is now, in a word.
    pub fn role(&self) -> &'static str {
        cycle::role(self.state, self.active, self.archived)
    }
}

/// With fewer items an interval says nothing (all alike, it has no width at all), and no difference is claimed.
pub const FEW: usize = train_export::promotion::MIN_OWN_CASES;

/// One line of the table: the share of the items each model got right in every round, and the paired difference.
#[derive(Clone, Debug, PartialEq)]
pub struct Metric {
    /// `None`: all of them; else the group of cases.
    pub category: Option<String>,
    pub items: usize,
    pub a: f64,
    pub b: f64,
    pub diff: Interval,
}

impl Metric {
    /// The interval leaves zero out, for better or worse.
    pub fn differs(&self) -> bool {
        !self.few() && (self.diff.lo > 0.0 || self.diff.hi < 0.0)
    }
    pub fn few(&self) -> bool {
        self.items < FEW
    }
}

/// An item one of them got right and the other did not.
#[derive(Clone, Debug, PartialEq)]
pub struct Change {
    pub case: String,
    pub input: String,
    pub expected: String,
    pub answers: [String; 2],
    pub b_better: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    /// "avaliação-congelada v1".
    pub set: String,
    pub metrics: Vec<Metric>,
    pub changed: Vec<Change>,
    pub same: usize,
}

impl Comparison {
    pub fn better(&self) -> usize {
        self.changed.iter().filter(|c| c.b_better).count()
    }
}

/// Every model with its file in the registry, as Modelos lists them.
pub fn models(p: &Paths) -> Result<Vec<Model>, String> {
    let v = cycle::load_models(p)?;
    Ok(v.listed()
        .into_iter()
        .map(|m| Model {
            id: m.id.clone(),
            name: m.name.clone().unwrap_or_else(|| tr("Factory model").to_owned()),
            active: m.active,
            archived: m.archived,
            state: m.state,
            base: m.base.clone(),
            run: m.run.clone(),
            lora: m.made.as_ref().is_some_and(|(_, r)| r.is_some()),
            sha256: m.sha256.clone(),
        })
        .collect())
}

/// The pair the page starts with: the agent's model, and `with` or the newest of the others.
pub fn first_pair(models: &[Model], with: Option<&str>) -> Option<(usize, usize)> {
    let a = models.iter().position(|m| m.active)?;
    let asked = with.and_then(|id| models.iter().position(|m| m.id == id)).filter(|b| *b != a);
    let b = asked.or_else(|| (0..models.len()).find(|i| *i != a && !models[*i].archived)).or_else(|| (0..models.len()).find(|i| *i != a))?;
    Some((a, b))
}

/// The newest evaluation both went through: the same set, the same version, the same files the registry has now, with a
/// set that still is what it was.
fn pair<'r>(records: &'r [Record], what: What, a: &Model, b: &Model) -> Option<(&'r Record, &'r Record)> {
    let of = |m: &Model| records.iter().filter(move |r| r.what == what && r.end == End::Done && r.counts() && r.model == m.id && r.sha256 == m.sha256).collect::<Vec<_>>();
    let (of_a, of_b) = (of(a), of(b));
    of_b.iter().find_map(|rb| of_a.iter().find(|ra| (&ra.set, &ra.version, &ra.set_hash) == (&rb.set, &rb.version, &rb.set_hash)).map(|ra| (*ra, *rb)))
}

/// Compares two models on what was kept of their evaluations, or says what is missing.
pub fn compare(records: &[Record], what: What, a: &Model, b: &Model) -> Result<Comparison, String> {
    let Some((ra, rb)) = pair(records, what, a, b) else {
        let of = |m: &Model| records.iter().find(|r| r.what == what && r.end == End::Done && r.model == m.id);
        if let Some(why) = of(b).or(of(a)).and_then(Record::lost) {
            return Err(why);
        }
        return Err(tr("The two models did not go through the same evaluation yet. Evaluate them with the same set, or run the candidate's gate.").into());
    };
    let set = if rb.version.is_empty() { rb.set.clone() } else { format!("{} {}", rb.set, rb.version) };
    if ra.lines.is_empty() || rb.lines.is_empty() {
        return Err(trf("The items of {set} were erased from the results: without them the difference has no interval. Evaluate the two again.", &[("set", set)]));
    }
    let left: HashMap<&str, _> = ra.lines.iter().map(|l| (l.case.as_str(), l)).collect();
    // half a comparison is none: every item has to be in both
    if left.len() != ra.lines.len() || ra.lines.len() != rb.lines.len() || rb.lines.iter().any(|l| !left.contains_key(l.case.as_str())) {
        return Err(trf("The two results of {set} do not have the same items. Evaluate the two again.", &[("set", set)]));
    }
    let lines: Vec<_> = rb.lines.iter().map(|r| (left[r.case.as_str()], r)).collect();
    let metric = |category: Option<&str>| {
        let of: Vec<_> = lines.iter().filter(|(_, r)| category.is_none_or(|c| c == r.category)).collect();
        let xs: Vec<f64> = of.iter().map(|(l, _)| f64::from(u8::from(l.pass))).collect();
        let ys: Vec<f64> = of.iter().map(|(_, r)| f64::from(u8::from(r.pass))).collect();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        Metric { category: category.map(str::to_owned), items: of.len(), a: mean(&xs), b: mean(&ys), diff: paired_bootstrap(&xs, &ys, RESAMPLES, SEED) }
    };
    let mut groups: Vec<&str> = Vec::new();
    for (_, r) in &lines {
        if !groups.contains(&r.category.as_str()) {
            groups.push(&r.category);
        }
    }
    let mut metrics = vec![metric(None)];
    if groups.len() > 1 {
        metrics.extend(groups.into_iter().map(|g| metric(Some(g))));
    }
    let changed: Vec<Change> = lines
        .iter()
        .filter(|(l, r)| l.pass != r.pass)
        .map(|(l, r)| Change {
            case: r.case.clone(),
            input: r.input.clone(),
            expected: r.expected.clone(),
            answers: [l.said(), r.said()],
            b_better: r.pass,
        })
        .collect();
    Ok(Comparison { set, metrics, same: lines.len() - changed.len(), changed })
}

/// What the page needs, read off the main loop.
#[derive(Clone, Debug, PartialEq)]
pub struct View {
    pub models: Vec<Model>,
    pub records: Vec<Record>,
}

pub fn view(data_dir: &Path, p: &Paths) -> Result<View, String> {
    Ok(View { models: models(p)?, records: evals::shown(data_dir) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evals::Line;

    fn model(id: &str, active: bool) -> Model {
        Model { id: id.into(), name: id.into(), active, archived: false, state: "candidato", base: "LFM3-1.7B".into(), run: None, lora: true, sha256: format!("sha-{id}") }
    }

    fn record(m: &str, version: &str, passes: &[bool]) -> Record {
        Record {
            id: format!("{m}-{version}"),
            what: What::Frozen,
            set: "congelada".into(),
            version: version.into(),
            version_id: 1,
            set_hash: "h".into(),
            model: m.into(),
            sha256: format!("sha-{m}"),
            ts_ns: 1,
            rounds: 3,
            end: End::Done,
            score: None,
            groups: vec![],
            lines: passes
                .iter()
                .enumerate()
                .map(|(i, p)| Line { case: format!("c{i}"), category: if i % 2 == 0 { "par" } else { "impar" }.into(), pass: *p, ..Default::default() })
                .collect(),
            standing: Some(train_export::frozen::Standing::Whole),
        }
    }

    #[test]
    fn the_difference_is_paired_item_by_item() {
        let (a, b) = (model("a", true), model("b", false));
        let mut left = vec![false; 20];
        left[0] = true;
        let mut right = vec![true; 20];
        right[0] = false;
        let c = compare(&[record("a", "v1", &left), record("b", "v1", &right)], What::Frozen, &a, &b).unwrap();
        assert_eq!((c.better(), c.changed.len(), c.same), (19, 20, 0));
        assert_eq!(c.metrics.len(), 3);
        let all = &c.metrics[0];
        assert!((all.b - all.a - all.diff.mean_diff).abs() < 1e-9 && all.differs() && all.diff.lo > 0.0);
        // the same answers: a tie, said as one
        let t = compare(&[record("a", "v1", &left), record("b", "v1", &left)], What::Frozen, &a, &b).unwrap();
        assert!(!t.metrics[0].differs() && t.changed.is_empty() && t.same == 20);
    }

    /// Three items all alike have an interval with no width: that is few cases, not a difference nor a sure tie.
    #[test]
    fn a_few_items_are_told_as_few() {
        let (a, b) = (model("a", true), model("b", false));
        let c = |n: usize| compare(&[record("a", "v1", &vec![false; n]), record("b", "v1", &vec![true; n])], What::Frozen, &a, &b).unwrap().metrics[0].clone();
        let few = c(3);
        assert!(few.diff.lo == few.diff.hi && few.few() && !few.differs());
        let enough = c(FEW);
        assert!(!enough.few() && enough.differs());
    }

    /// Each model is called by what the registry says it is.
    #[test]
    fn the_label_is_the_models_real_state() {
        let d = tempfile::tempdir().unwrap();
        let p = Paths { runs: d.path().join("t"), registry: d.path().join("registro"), link: d.path().join("m.gguf") };
        std::fs::write(&p.link, b"GGUF fabrica").unwrap();
        let mut reg = train_export::registry::Registry::open(&p.registry, &p.link).unwrap();
        for i in 0..4 {
            let c = d.path().join(format!("c{i}.gguf"));
            std::fs::write(&c, format!("GGUF {i}")).unwrap();
            reg.add_candidate(&c, "b", serde_json::json!({})).unwrap();
        }
        let file = p.registry.join("registro.json");
        let mut book: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        for (i, s) in ["promoted", "promoted", "rejected"].iter().enumerate() {
            book["entries"][i + 1]["state"] = serde_json::json!(s);
        }
        std::fs::write(&file, book.to_string()).unwrap();
        // factory active, two promoted once, one rejected, one waiting
        let mut seen: Vec<&str> = models(&p).unwrap().iter().map(Model::role).collect();
        seen.sort();
        assert_eq!(seen, ["active", "candidate", "rejected", "replaced", "replaced"]);
    }

    #[test]
    fn only_the_same_items_of_the_same_files_are_compared() {
        let (a, b) = (model("a", true), model("b", false));
        let ok = [true, false, true];
        let no = |r: &[Record]| compare(r, What::Frozen, &a, &b).is_err();
        assert!(no(&[record("a", "v1", &ok), record("b", "v2", &ok)]));
        assert!(no(&[record("a", "v1", &ok), record("b", "v1", &ok[..2])]));
        let mut other = record("b", "v1", &ok);
        other.sha256 = "outro arquivo".into();
        assert!(no(&[record("a", "v1", &ok), other]));
        let mut erased = record("b", "v1", &ok);
        erased.lines.clear();
        assert!(no(&[record("a", "v1", &ok), erased]));
        let mut withheld = record("b", "v1", &ok);
        withheld.standing = Some(train_export::frozen::Standing::Withheld(1));
        assert!(compare(&[record("a", "v1", &ok), withheld.clone()], What::Frozen, &a, &b).unwrap_err().contains("secret"));
        withheld.standing = None;
        assert!(no(&[record("a", "v1", &ok), withheld]), "not known is not whole");
        let mut cut = record("b", "v1", &ok);
        cut.end = End::Cancelled;
        assert!(no(&[record("a", "v1", &ok), cut]));
    }

    #[test]
    fn the_page_starts_with_the_active_model_and_the_one_asked_for() {
        let mut v = vec![model("ativo", true), model("velho", false), model("novo", false)];
        assert_eq!(first_pair(&v, None), Some((0, 1)));
        assert_eq!(first_pair(&v, Some("novo")), Some((0, 2)));
        assert_eq!(first_pair(&v, Some("ativo")), Some((0, 1)));
        v[1].archived = true;
        assert_eq!(first_pair(&v, None), Some((0, 2)));
        assert_eq!(first_pair(&v[..1], None), None);
    }
}
