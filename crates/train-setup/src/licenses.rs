//! The licences' own texts, as each package and the model carry them (`licencas.json`, written by
//! `scripts/ambiente-manifesto.py`): the person reads them before anything is fetched.

use std::collections::BTreeMap;
use std::sync::OnceLock;

const TEXTS: &str = include_str!("licencas.json");

/// Where Python publishes its licence, for this version.
pub const PYTHON_TERMS: &str = "https://docs.python.org/3.12/license.html";

/// Where NVIDIA publishes the terms of the CUDA libraries.
pub const NVIDIA_TERMS: &str = "https://docs.nvidia.com/cuda/eula/index.html";

#[derive(serde::Deserialize)]
struct Texts {
    texts: Vec<String>,
    /// Package or model → the files it carries, each with the place of its text in `texts`.
    of: BTreeMap<String, Vec<(String, usize)>>,
}

/// The licence of a part of the plan, by its name in the manifest (without the version): each file's name and text. Empty
/// where the package carries none, and for Python, whose text only comes with the download.
pub fn texts(name: &str) -> Vec<(String, String)> {
    // read once: the list of licences asks for every package
    static ALL: OnceLock<Texts> = OnceLock::new();
    let all = ALL.get_or_init(|| serde_json::from_str(TEXTS).expect("licencas.json vai dentro do programa"));
    let files = all.of.get(name).into_iter().flatten();
    files.filter_map(|(file, i)| Some((file.clone(), all.texts.get(*i)?.clone()))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::manifest;

    #[test]
    fn who_carries_no_text_is_known_and_the_rest_is_there() {
        let m = manifest();
        let without: Vec<String> = m.wheels.iter().filter(|w| texts(&w.name).is_empty()).map(|w| w.name.clone()).collect();
        assert_eq!(without, WITHOUT);
        assert!(m.models.iter().all(|m| texts(&m.id)[0].1.starts_with(&m.license)));
        let nvidia = texts("nvidia-cublas");
        assert!(nvidia[0].1.contains("NVIDIA") && nvidia[0].1.len() > 50_000);
        assert!(texts("python").is_empty() && texts("inventado").is_empty());
    }

    const WITHOUT: &[&str] = &["cuda-toolkit", "gradio-client", "nvidia-cusparselt-cu13", "ray", "tokenizers", "turm", "types-certifi"];
}
