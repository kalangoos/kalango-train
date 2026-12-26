//! UI translations, following the KalangoOS pattern (crates/kalango-i18n, as Kalango Audio and Kalango Cast do):
//! source strings are English and double as message ids (`tr("Traces")`); each locale has a catalog (English →
//! translation) embedded in the binary; the language is the one chosen in the system (`LANGUAGE`, `LC_ALL`,
//! `LC_MESSAGES`, `LANG`); a missing language or string falls back to English.
//!
//! The eight KalangoOS languages are here: pt_BR, de, es, fr, it, ja, ru and zh_CN (English is the source). A new
//! language is one more JSON file in `locales/` and one more entry in [`CATALOGS`].
//!
//! Placeholders are named: `trf("{n} traces", &[("n", n.to_string())])`.

use std::collections::HashMap;
use std::sync::OnceLock;

/// The catalogs (`locales/<lang>/app.json`), embedded.
const CATALOGS: &[(&str, &str)] = &[
    ("pt_BR", include_str!("../locales/pt_BR/app.json")),
    ("de", include_str!("../locales/de/app.json")),
    ("es", include_str!("../locales/es/app.json")),
    ("fr", include_str!("../locales/fr/app.json")),
    ("it", include_str!("../locales/it/app.json")),
    ("ja", include_str!("../locales/ja/app.json")),
    ("ru", include_str!("../locales/ru/app.json")),
    ("zh_CN", include_str!("../locales/zh_CN/app.json")),
];

const LOCALES: &[&str] = &["pt_BR", "de", "es", "fr", "it", "ja", "ru", "zh_CN"];

static ACTIVE: OnceLock<HashMap<String, String>> = OnceLock::new();

/// Normalizes a POSIX locale (`pt_BR.UTF-8@euro`) to a catalog name; `pt` alone maps to `pt_BR`.
pub fn normalize(locale: &str) -> Option<&'static str> {
    let base = locale.split(['.', '@']).next().unwrap_or("");
    if base.is_empty() || base == "C" || base == "POSIX" {
        return None;
    }
    LOCALES.iter().copied().find(|n| *n == base).or_else(|| {
        let lang = base.split('_').next().unwrap_or("");
        LOCALES
            .iter()
            .copied()
            .find(|n| n.split('_').next() == Some(lang))
    })
}

/// The catalog chosen by the system environment (or None for English).
pub fn system_locale() -> Option<&'static str> {
    if let Ok(list) = std::env::var("LANGUAGE") {
        if let Some(l) = list.split(':').find_map(normalize) {
            return Some(l);
        }
    }
    for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(v) = std::env::var(var) {
            if !v.is_empty() {
                return normalize(&v);
            }
        }
    }
    None
}

pub fn catalog(locale: Option<&str>) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for (name, json) in CATALOGS {
        if Some(*name) == locale {
            if let Ok(m) = serde_json::from_str::<HashMap<String, String>>(json) {
                out.extend(m);
            }
        }
    }
    out
}

fn active() -> &'static HashMap<String, String> {
    // unit tests read the English source strings, whatever the machine's language
    ACTIVE.get_or_init(|| {
        if cfg!(test) {
            HashMap::new()
        } else {
            catalog(system_locale())
        }
    })
}

/// Translates a UI string (English in the source).
pub fn tr(msgid: &str) -> &str {
    match active().get(msgid) {
        Some(t) => t.as_str(),
        None => msgid,
    }
}

/// Translates and fills named placeholders (`{name}`).
pub fn trf(msgid: &str, args: &[(&str, String)]) -> String {
    let mut s = tr(msgid).to_string();
    for (k, v) in args {
        s = s.replace(&format!("{{{k}}}"), v);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::Path;

    #[test]
    fn locale_detection() {
        assert_eq!(normalize("pt_BR.UTF-8"), Some("pt_BR"));
        assert_eq!(normalize("pt_PT.UTF-8"), Some("pt_BR"));
        assert_eq!(normalize("en_US.UTF-8"), None);
        assert_eq!(normalize("C.UTF-8"), None);
        assert_eq!(normalize("de_AT.UTF-8"), Some("de"));
        assert_eq!(normalize("zh_TW.UTF-8"), Some("zh_CN"));
        assert_eq!(normalize("ja_JP.UTF-8"), Some("ja"));
    }

    /// The msgids marked in this crate's sources (`tr(`, `trf(`).
    fn used_ids() -> BTreeSet<String> {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut used = BTreeSet::new();
        let mut dirs = vec![src];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    dirs.push(p);
                    continue;
                }
                if p.extension().is_some_and(|x| x == "rs")
                    && p.file_name().is_some_and(|n| n != "i18n.rs")
                {
                    let text = std::fs::read_to_string(&p).unwrap();
                    for marker in ["tr(", "trf("] {
                        let mut rest = text.as_str();
                        while let Some(i) = rest.find(marker) {
                            let before = &rest[..i];
                            rest = &rest[i + marker.len()..];
                            if before
                                .chars()
                                .last()
                                .is_some_and(|c| c.is_alphanumeric() || c == '_')
                            {
                                continue;
                            }
                            let after = rest.trim_start();
                            let Some(body) = after.strip_prefix('"') else {
                                continue;
                            };
                            let bytes = body.as_bytes();
                            let mut end = 0;
                            while end < bytes.len()
                                && !(bytes[end] == b'"' && (end == 0 || bytes[end - 1] != b'\\'))
                            {
                                end += 1;
                            }
                            used.insert(body[..end].replace("\\\"", "\"").replace("\\n", "\n"));
                        }
                    }
                }
            }
        }
        used
    }

    /// Every string marked for translation has a pt_BR entry, no entry is left unused, and placeholders survive.
    #[test]
    fn catalog_is_complete_and_has_no_leftovers() {
        let used = used_ids();
        let pt = catalog(Some("pt_BR"));
        let missing: Vec<_> = used.iter().filter(|m| !pt.contains_key(*m)).collect();
        let unused: Vec<_> = pt.keys().filter(|k| !used.contains(*k)).collect();
        assert!(missing.is_empty(), "sem tradução pt_BR: {missing:#?}");
        assert!(unused.is_empty(), "traduções sem uso: {unused:#?}");
        for (k, v) in &pt {
            for part in k.split('{').skip(1) {
                let name = part.split('}').next().unwrap();
                assert!(
                    v.contains(&format!("{{{name}}}")),
                    "'{k}' → '{v}' perdeu {{{name}}}"
                );
            }
        }
    }

    /// Every other language has exactly the pt_BR keys, no empty value, and keeps the placeholders.
    #[test]
    fn every_language_is_complete() {
        let pt = catalog(Some("pt_BR"));
        for lang in LOCALES.iter().filter(|l| **l != "pt_BR") {
            let c = catalog(Some(lang));
            let missing: Vec<_> = pt.keys().filter(|k| !c.contains_key(*k)).collect();
            let extra: Vec<_> = c.keys().filter(|k| !pt.contains_key(*k)).collect();
            assert!(missing.is_empty() && extra.is_empty(), "{lang}: faltam {missing:?}, sobram {extra:?}");
            for (k, v) in &c {
                assert!(!v.trim().is_empty(), "{lang}: '{k}' vazio");
                for part in k.split('{').skip(1) {
                    let name = part.split('}').next().unwrap();
                    assert!(v.contains(&format!("{{{name}}}")), "{lang}: '{k}' → '{v}' perdeu {{{name}}}");
                }
            }
        }
    }
}
