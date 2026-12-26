//! The pages of Treino, Modelos and Avaliações, as the menus list them.

use crate::i18n::tr;

pub struct Page {
    pub key: &'static str,
    pub title: &'static str,
    pub subtitle: &'static str,
}

/// The pages of a section (`training`, `models`, `evals`).
pub fn pages(section: &str) -> Vec<Page> {
    match section {
        "training" => vec![
            Page {
                key: "compose",
                title: tr("Compose job"),
                subtitle: tr("Type, model, dataset and settings"),
            },
            Page {
                key: "jobs",
                title: tr("Jobs"),
                subtitle: tr("Queue and history"),
            },
            Page {
                key: "run",
                title: tr("Run"),
                subtitle: tr("Curves, progress and live log"),
            },
            Page {
                key: "lab",
                title: tr("Training lab"),
                subtitle: tr("The line from a trace to the active model"),
            },
            Page {
                key: "remote",
                title: tr("Remote backends"),
                subtitle: tr("SLURM, Modal and Kubernetes"),
            },
            Page {
                key: "rewards",
                title: tr("Rewards"),
                subtitle: tr("GRPO · functions, weights, recipes, judge and your own reward"),
            },
        ],
        "models" => vec![
            Page {
                key: "models",
                title: tr("Models list"),
                subtitle: tr("one registry · factory, active, candidates, archived"),
            },
            Page {
                key: "timeline",
                title: tr("Model timeline"),
                subtitle: tr("Promotions, rollbacks and results"),
            },
            Page {
                key: "compare",
                title: tr("Compare A/B"),
                subtitle: tr("Two runs side by side"),
            },
            Page {
                key: "export",
                title: tr("Export GGUF"),
                subtitle: tr("GGUF for llama.cpp · only what is ready"),
            },
        ],
        "evals" => vec![
            Page {
                key: "evals",
                title: tr("Evaluations list"),
                subtitle: tr("frozen, safety and public · baselines beside"),
            },
        ],
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_page_has_its_own_key_and_a_title() {
        for s in ["training", "models", "evals"] {
            let p = pages(s);
            assert!(!p.is_empty() && p.iter().all(|x| !x.title.is_empty() && !x.subtitle.is_empty()));
            let mut keys: Vec<_> = p.iter().map(|x| x.key).collect();
            keys.sort_unstable();
            keys.dedup();
            assert_eq!(keys.len(), p.len(), "chaves repetidas em {s}");
        }
        assert!(pages("nada").is_empty());
    }
}
