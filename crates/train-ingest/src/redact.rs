//! Rede de segurança contra segredos que escaparam do emissor. O contrato (docs/INGEST.md §5) é redigir **na origem**;
//! isto só troca por `[REDACTED]` o que tem cara de segredo conhecido.

pub const MARK: &str = "[REDACTED]";

/// Prefixos genéricos: só valem no início de uma "palavra" (evita pegar `task-…`).
const PREFIXES: &[&str] = &["sk-", "hf_", "AIza", "AKIA", "ASIA"];
/// Prefixos inconfundíveis: valem mesmo colados a outros caracteres (um corte ou uma concatenação não os esconde).
const DISTINCT: &[&str] = &[
    "sk_live_",
    "sk_test_",
    "pk_live_",
    "rk_live_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "glpat-",
];
const KEYWORDS: &[&str] = &[
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "api-key",
    "authorization",
    "private_key",
    "senha",
    "pwd",
    "passphrase",
];

/// A marker the curation's scrubber wrote (`<SECRET_1>`, `<USER>`): already a replacement, not a value.
fn is_curation_marker(v: &str) -> bool {
    let Some(inner) = v.strip_prefix('<').and_then(|x| x.strip_suffix('>')) else {
        return false;
    };
    let (name, n) = inner.split_once('_').unwrap_or((inner, "1"));
    !name.is_empty()
        && name.bytes().all(|b| b.is_ascii_uppercase())
        && !n.is_empty()
        && n.bytes().all(|b| b.is_ascii_digit())
}

fn is_tok(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'=' | b'/' | b'+')
}

fn boundary_before(b: &[u8], i: usize) -> bool {
    i == 0 || !b[i - 1].is_ascii_alphanumeric()
}

/// `Some(texto)` se algo foi trocado; `None` se o texto não mudou. O segundo valor é a quantidade de trocas.
pub fn redact_secrets(s: &str) -> Option<(String, u32)> {
    let b = s.as_bytes();
    // caminho rápido: sem nenhum gatilho possível
    let lower_needed = {
        let mut any = s.contains("-----BEGIN") || s.contains("eyJ");
        if !any {
            any = PREFIXES.iter().chain(DISTINCT).any(|p| s.contains(p));
        }
        if !any {
            let l = s.to_ascii_lowercase();
            any = KEYWORDS.iter().any(|k| l.contains(k)) || l.contains("bearer ");
        }
        any
    };
    if !lower_needed {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    let lb = lower.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut n = 0u32;
    let mut i = 0usize;
    let mut last = 0usize; // início do trecho ainda não copiado
    let mut name_end = 0usize; // where the name read last ends: its other keywords do not read it again
    while i < b.len() {
        if !s.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let mut end: Option<usize> = None;
        let c = b[i];
        if c == b'-' && s[i..].starts_with("-----BEGIN") {
            // bloco PEM inteiro
            let after = i + 10;
            end = Some(match s[after..].find("-----END") {
                Some(k) => {
                    let e = after + k + 8;
                    s[e..].find("-----").map_or(s.len(), |z| e + z + 5)
                }
                None => s.len(),
            });
        } else if c == b'e' && s[i..].starts_with("eyJ") && boundary_before(b, i) {
            // JWT: três segmentos base64url
            let mut j = i;
            let mut dots = 0;
            while j < b.len()
                && (b[j].is_ascii_alphanumeric() || b[j] == b'_' || b[j] == b'-' || b[j] == b'.')
            {
                if b[j] == b'.' {
                    dots += 1;
                }
                j += 1;
            }
            if dots == 2 && j - i >= 30 {
                end = Some(j);
            }
        } else if let Some(p) = DISTINCT.iter().find(|p| s[i..].starts_with(**p)) {
            let mut j = i + p.len();
            while j < b.len() && is_tok(b[j]) {
                j += 1;
            }
            if j - (i + p.len()) >= 16 {
                end = Some(j);
            }
        } else if boundary_before(b, i) {
            for p in PREFIXES {
                if s[i..].starts_with(p) {
                    let mut j = i + p.len();
                    while j < b.len() && is_tok(b[j]) {
                        j += 1;
                    }
                    if j - (i + p.len()) >= 16 || (*p == "AKIA" || *p == "ASIA") && j - i >= 20 {
                        end = Some(j);
                    }
                    break;
                }
            }
            if end.is_none() && lb[i..].starts_with(b"bearer ") {
                let st = i + 7;
                let mut j = st;
                while j < b.len() && is_tok(b[j]) {
                    j += 1;
                }
                if j - st >= 12 {
                    out.push_str(&s[last..st]);
                    out.push_str(MARK);
                    n += 1;
                    last = j;
                    i = j;
                    continue;
                }
            }
            if end.is_none() {
                for k in KEYWORDS {
                    if lb[i..].starts_with(k.as_bytes()) {
                        // palavra-chave seguida de `:` ou `=` e um valor
                        let mut j = i + k.len();
                        // the rest of the name (`SECRET_KEY`, `senha_db`); not after "token", which also names counts
                        if *k != "token" && j < b.len() && matches!(b[j], b'_' | b'-') {
                            if j >= name_end {
                                name_end = j;
                                while name_end < b.len() && (b[name_end].is_ascii_alphanumeric() || matches!(b[name_end], b'_' | b'-')) {
                                    name_end += 1;
                                }
                            }
                            j = name_end;
                        }
                        while j < b.len() && (b[j] == b'"' || b[j] == b'\'' || b[j] == b' ') {
                            j += 1;
                        }
                        if j < b.len() && (b[j] == b':' || b[j] == b'=') {
                            j += 1;
                            while j < b.len() && (b[j] == b'"' || b[j] == b'\'' || b[j] == b' ') {
                                j += 1;
                            }
                            let mut st = j;
                            while j < b.len()
                                && !b[j].is_ascii_whitespace()
                                && !matches!(b[j], b'"' | b'\'' | b',' | b'}' | b';' | b'&')
                            {
                                j += 1;
                            }
                            // esquema de autorização: guarda "Bearer"/"Basic" e redige só a credencial
                            if lower[st..j].eq("bearer") || lower[st..j].eq("basic") {
                                let mut q = j;
                                while q < b.len() && b[q] == b' ' {
                                    q += 1;
                                }
                                if q > j && q < b.len() {
                                    st = q;
                                    j = q;
                                    while j < b.len() && is_tok(b[j]) {
                                        j += 1;
                                    }
                                }
                            }
                            // the "value" is another name (`senha: senha_db: ...`): what it names goes too
                            let blank = |c: u8| c.is_ascii_whitespace() || matches!(c, b'"' | b'\'');
                            let mut from = st;
                            while j > from {
                                let mut q = j;
                                while q < b.len() && blank(b[q]) {
                                    q += 1;
                                }
                                let apart = q < b.len() && matches!(b[q], b':' | b'=');
                                // (a `=` at the end is also how base64 ends: it counts after the name of a secret)
                                let glued = b[j - 1] == b':'
                                    || b[j - 1] == b'=' && KEYWORDS.iter().any(|k| lower[from..j].contains(k));
                                if !apart && !glued {
                                    break;
                                }
                                if apart {
                                    q += 1;
                                }
                                while q < b.len() && blank(b[q]) {
                                    q += 1;
                                }
                                from = q;
                                while q < b.len() && !blank(b[q]) && !matches!(b[q], b',' | b'}' | b';' | b'&') {
                                    q += 1;
                                }
                                if q > from {
                                    j = q;
                                }
                            }
                            if j - st >= 6 && !s[st..j].starts_with(MARK) && !is_curation_marker(&s[st..j]) {
                                out.push_str(&s[last..st]);
                                out.push_str(MARK);
                                n += 1;
                                last = j;
                                i = j;
                                end = Some(usize::MAX);
                            }
                        }
                        break;
                    }
                }
                if end == Some(usize::MAX) {
                    continue;
                }
            }
        }
        match end {
            Some(e) if e != usize::MAX => {
                out.push_str(&s[last..i]);
                out.push_str(MARK);
                n += 1;
                last = e;
                i = e;
            }
            _ => i += 1,
        }
    }
    if n == 0 {
        return None;
    }
    out.push_str(&s[last..]);
    Some((out, n))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(s: &str) -> String {
        redact_secrets(s)
            .map(|x| x.0)
            .unwrap_or_else(|| s.to_owned())
    }

    #[test]
    fn known_prefixes_and_keywords() {
        assert_eq!(r("use sk-abcdefghijklmnopqrstuvwx ok"), "use [REDACTED] ok");
        assert_eq!(r("hf_AAAAAAAAAAAAAAAAAAAAAAAAAAAA"), "[REDACTED]");
        assert_eq!(r("id AKIAIOSFODNN7EXAMPLE fim"), "id [REDACTED] fim");
        assert_eq!(
            r("Authorization: Bearer abcdefghijklmnopqrstu"),
            "Authorization: Bearer [REDACTED]"
        );
        assert_eq!(
            r(r#"{"password":"hunter2hunter2","user":"ana"}"#),
            r#"{"password":"[REDACTED]","user":"ana"}"#
        );
        assert_eq!(r("token=abcdef123456&x=1"), "token=[REDACTED]&x=1");
        assert!(
            r("-----BEGIN PRIVATE KEY-----\nMIIE\n-----END PRIVATE KEY-----\nresto")
                .ends_with("[REDACTED]\nresto")
        );
        assert_eq!(r("-----BEGIN RSA PRIVATE KEY-----\nsem fim"), "[REDACTED]");
        for name in ["DB_SENHA", "SENHA_DB", "DB_PWD", "SECRET_KEY", "senha"] {
            assert_eq!(r(&format!("{name}=girassol9")), format!("{name}=[REDACTED]"));
        }
        assert_eq!(r("token_count=123456"), "token_count=123456");
        let long = format!("senha_{}=girassol9", "x".repeat(300));
        for t in [
            "senha: senha_db: girassol9",
            "password: password = girassol9",
            "secret_key:\n  api_key: girassol9",
            "password: password= girassol9",
            "secret: \"password\": \"girassol9\"",
            "'secret': 'password' = 'girassol9'",
            "senha: pwd: senha= \"girassol9\"",
            long.as_str(),
        ] {
            assert!(!r(t).contains("girassol9"), "{t} -> {}", r(t));
        }
        // what comes after a value stays
        assert_eq!(r("secret=YWJjZGVmZw== depois"), "secret=[REDACTED] depois");
        assert_eq!(r(r#"{"senha":"girassol9","dia":"hoje"}"#), r#"{"senha":"[REDACTED]","dia":"hoje"}"#);
        // a hostile text takes time in proportion to its length
        let started = std::time::Instant::now();
        for t in ["senha_", "senha= ", "senha: ", "senha=", "senha:\""] {
            r(&t.repeat(200_000));
        }
        assert!(started.elapsed().as_secs() < 20, "{:?}", started.elapsed());
        let jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijk";
        assert_eq!(r(&format!("jwt {jwt}")), "jwt [REDACTED]");
    }

    #[test]
    fn leaves_ordinary_text_alone() {
        for s in [
            "",
            "olá mundo",
            "sk-curto",
            "a senha é segredo",
            "hf_ curto",
            "token=",
            "tokens são úteis",
            "eyJ curto",
        ] {
            assert_eq!(r(s), s, "{s:?}");
        }
        assert!(redact_secrets("nada aqui").is_none());
    }

    #[test]
    fn never_panics_on_hostile_text() {
        let mut seed = 12345u64;
        let alphabet = [
            "sk-",
            "eyJ",
            "-----BEGIN",
            "token=",
            "é",
            "\u{1F600}",
            "Bearer ",
            "AKIA",
            "\"",
            " ",
            "a",
            "9",
            ".",
            "password:",
        ];
        for _ in 0..3000 {
            let mut s = String::new();
            for _ in 0..(seed % 20) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                s.push_str(alphabet[(seed % alphabet.len() as u64) as usize]);
            }
            let _ = redact_secrets(&s);
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
        }
    }
}
