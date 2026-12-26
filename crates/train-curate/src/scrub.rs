//! Personal-data scrubbing (PLANO §7, step 2): deterministic detectors, each value replaced by a stable marker
//! (`<EMAIL_1>`) that stays the same everywhere inside one item, so the item still reads coherently.
//!
//! Detectors: e-mail (any script, `\u0040` too), phone (Brazilian and international formats), CPF and CNPJ **with
//! their check digits**, CEP, payment
//! card (Luhn and a known issuer prefix), IPv4/IPv6, MAC, credentials inside URLs, secrets (known prefixes, PEM
//! blocks, JWT, `password=`-style assignments, `Bearer`, long high-entropy tokens, and as a last pass the ingest's
//! own secret detector), paths under a home folder (`/home/<name>`), and literal values the caller knows are personal
//! (the person's own name and login, the Wi-Fi network names a connector reported).
//!
//! Honest limit: detectors find what has a pattern. Free names, places and facts are only caught by the person in
//! the review queue (and, later, by a suggestion pass of the local model, which never removes on its own).

use regex::Regex;
use std::collections::HashMap;
use std::sync::OnceLock;
use train_core::privacy::Scrubber;

/// Bumped whenever a detector changes: the scrub report of every item says which version cleaned it.
pub const SCRUBBER_VERSION: &str = "train-curate-scrub-2";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Secret,
    UrlCredentials,
    Email,
    Cnpj,
    Cpf,
    Card,
    Phone,
    Mac,
    Ipv6,
    Ipv4,
    HomePath,
    Cep,
    Known,
}

impl Kind {
    pub const ALL: [Kind; 13] = [
        Kind::Secret,
        Kind::UrlCredentials,
        Kind::Email,
        Kind::Cnpj,
        Kind::Cpf,
        Kind::Card,
        Kind::Phone,
        Kind::Mac,
        Kind::Ipv6,
        Kind::Ipv4,
        Kind::HomePath,
        Kind::Cep,
        Kind::Known,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Kind::Secret => "secret",
            Kind::UrlCredentials => "url_credentials",
            Kind::Email => "email",
            Kind::Cnpj => "cnpj",
            Kind::Cpf => "cpf",
            Kind::Card => "card",
            Kind::Phone => "phone",
            Kind::Mac => "mac",
            Kind::Ipv6 => "ipv6",
            Kind::Ipv4 => "ipv4",
            Kind::HomePath => "home_path",
            Kind::Cep => "cep",
            Kind::Known => "known_value",
        }
    }
    fn marker(self) -> &'static str {
        match self {
            Kind::Secret => "SECRET",
            Kind::UrlCredentials => "CREDENTIALS",
            Kind::Email => "EMAIL",
            Kind::Cnpj => "CNPJ",
            Kind::Cpf => "CPF",
            Kind::Card => "CARD",
            Kind::Phone => "PHONE",
            Kind::Mac => "MAC",
            Kind::Ipv6 => "IP",
            Kind::Ipv4 => "IP",
            Kind::HomePath => "USER",
            Kind::Cep => "CEP",
            Kind::Known => "PERSONAL",
        }
    }
    /// Higher wins when two detections overlap.
    fn priority(self) -> u8 {
        match self {
            Kind::Secret => 12,
            Kind::UrlCredentials => 11,
            Kind::Known => 10,
            Kind::Email => 9,
            Kind::Cnpj => 8,
            Kind::Cpf => 7,
            Kind::Card => 6,
            Kind::Mac => 5,
            Kind::Ipv6 => 4,
            Kind::Ipv4 => 3,
            Kind::Phone => 2,
            Kind::HomePath => 1,
            Kind::Cep => 1,
        }
    }
}

/// One detection inside a text: byte range, kind and the value as it will be keyed for its marker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit {
    pub start: usize,
    pub end: usize,
    pub kind: Kind,
    pub key: String,
}

struct Patterns {
    email: Regex,
    url_cred: Regex,
    cpf: Regex,
    cnpj: Regex,
    card: Regex,
    phone_br: Regex,
    phone_intl: Regex,
    cep: Regex,
    cep_labelled: Regex,
    mac: Regex,
    ipv4: Regex,
    ipv6: Regex,
    home: Regex,
    pem: Regex,
    jwt: Regex,
    prefixed: Regex,
    assign: Regex,
    bearer: Regex,
    token: Regex,
}

fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| {
        let r = |s: &str| Regex::new(s).expect("detector pattern");
        Patterns {
            // letters of any script in the local part and the domain (joão@exemplo.com); `\u0040` is the `@` escaped
            // inside JSON text
            email: r(r"(?i)\b[\p{L}\p{N}][\p{L}\p{N}._%+\-]{0,63}(?:@|\\u0040)[\p{L}\p{N}](?:[\p{L}\p{N}\-]{0,62}[\p{L}\p{N}])?(?:\.[\p{L}\p{N}](?:[\p{L}\p{N}\-]{0,62}[\p{L}\p{N}])?)*\.\p{L}{2,24}\b"),
            // scheme://user:pass@host — only the user:pass part goes
            url_cred: r(r"(?i)\b[a-z][a-z0-9+.\-]{1,15}://([^\s/@:]{1,128}:[^\s/@]{1,256})@"),
            cpf: r(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b"),
            cnpj: r(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b"),
            card: r(r"\b(?:\d[ \-]?){12,18}\d\b"),
            // Brazilian numbers, separators optional (space, dot, hyphen):
            // with the country code: +55 11 98765-4321, +5511987654321, 55 (11) 3456-7890;
            // with the area code (and the trunk 0): (11) 98765-4321, 11987654321, 011 98765-4321, 11 9 8765-4321, (11) 3456-7890, 11 3456-7890;
            // mobile alone: 98765-4321, 987654321, 9 8765 4321; landline alone only with its hyphen: 3456-7890.
            // A landline written as ten bare digits is not taken (any ten-digit number, a Unix time, would be).
            phone_br: r(concat!(
                r"(?:\+|\b)55[\s.\-]?\(?\d{2}\)?[\s.\-]?(?:9[\s.\-]?)?\d{4}[\s.\-]?\d{4}\b",
                r"|\(0?\d{2}\)[\s.\-]?(?:9[\s.\-]?)?\d{4}[\s.\-]?\d{4}\b",
                r"|\b0?\d{2}[\s.\-]?9[\s.\-]?\d{4}[\s.\-]?\d{4}\b",
                r"|\b0?\d{2}[\s.\-][2-5]\d{3}[\s.\-]?\d{4}\b",
                r"|\b9[\s.\-]?\d{4}[\s.\-]?\d{4}\b",
                r"|\b[2-5]\d{3}-\d{4}\b",
            )),
            phone_intl: r(r"\+\d{1,3}(?:[\s.\-]?\(?\d{1,4}\)?){2,5}\b"),
            // CEP: 01310-100 always; eight bare digits only after the word CEP (alone they are dates and ids)
            cep: r(r"\b\d{5}-\d{3}\b"),
            cep_labelled: r(r"(?i)\bcep\b\.?[:\s]*(\d{2}\.?\d{3}-?\d{3})\b"),
            mac: r(r"(?i)\b[0-9a-f]{2}(?:[:\-][0-9a-f]{2}){5}\b"),
            ipv4: r(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
            // any run of hex digits, colons and dots with a colon in it; [`ipv6_candidate`] keeps the ones that parse
            ipv6: r(r"(?i)[0-9a-f:.]*:[0-9a-f:.]*(?:%[0-9a-z_.\-]{1,32})?"),
            home: r(r"(?:/home|/Users|/var/home)/([^/\s\x22'`<>|:;,]{1,64})"),
            pem: r(r"-----BEGIN [A-Z ]{0,40}PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]{0,40}PRIVATE KEY-----|\z)"),
            jwt: r(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
            prefixed: r(r"(?:\b(?:sk|pk|rk)-(?:proj-|ant-|or-v1-)?[A-Za-z0-9_\-]{16,}|\bhf_[A-Za-z0-9]{20,}|\bAIza[A-Za-z0-9_\-]{30,}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{10,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[abpr]-[A-Za-z0-9\-]{10,}|glpat-[A-Za-z0-9_\-]{16,})"),
            assign: r(r#"([\w.\-]{1,64})["']?\s*[:=]\s*["']?"#),
            bearer: r(r"(?i)\b(?:bearer|basic)\s+([A-Za-z0-9._~+/\-]{12,}=*)"),
            token: r(r"[A-Za-z0-9_\-+/=]{32,}"),
        }
    })
}

fn digits(s: &str) -> Vec<u8> {
    s.bytes().filter(u8::is_ascii_digit).map(|b| b - b'0').collect()
}

/// CPF check digits (and not a run of one digit, which passes the arithmetic).
pub fn cpf_valid(s: &str) -> bool {
    let d = digits(s);
    if d.len() != 11 || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    let check = |n: usize| {
        let sum: u32 = (0..n).map(|i| d[i] as u32 * (n as u32 + 1 - i as u32)).sum();
        let r = (sum * 10) % 11;
        if r == 10 {
            0
        } else {
            r as u8
        }
    };
    check(9) == d[9] && check(10) == d[10]
}

/// CNPJ check digits.
pub fn cnpj_valid(s: &str) -> bool {
    let d = digits(s);
    if d.len() != 14 || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    let check = |n: usize| {
        let weights: &[u32] = if n == 12 {
            &[5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
        } else {
            &[6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
        };
        let sum: u32 = (0..n).map(|i| d[i] as u32 * weights[i]).sum();
        let r = sum % 11;
        if r < 2 {
            0
        } else {
            (11 - r) as u8
        }
    };
    check(12) == d[12] && check(13) == d[13]
}

/// Luhn over the digits of `s`.
pub fn luhn_valid(s: &str) -> bool {
    let d = digits(s);
    if !(13..=19).contains(&d.len()) {
        return false;
    }
    let sum: u32 = d
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &x)| {
            let x = x as u32;
            if i % 2 == 1 {
                let y = x * 2;
                if y > 9 {
                    y - 9
                } else {
                    y
                }
            } else {
                x
            }
        })
        .sum();
    sum.is_multiple_of(10)
}

/// A payment card: Luhn and a known issuer prefix (Visa, Mastercard, Amex, Discover/Elo/Hipercard ranges), which
/// keeps 16-digit ids and timestamps out.
fn card_like(s: &str) -> bool {
    let d = digits(s);
    if !luhn_valid(s) || d.iter().all(|&x| x == d[0]) {
        return false;
    }
    let p2 = d[0] * 10 + d[1];
    match d[0] {
        4 => true,
        5 => (51..=55).contains(&p2),
        2 => (22..=27).contains(&p2),
        3 => p2 == 34 || p2 == 37 || p2 == 36 || p2 == 38,
        6 => true,
        _ => false,
    }
}

fn ipv4_ok(s: &str) -> bool {
    let parts: Vec<&str> = s.split('.').collect();
    if parts.len() != 4 || parts.iter().any(|p| p.len() > 1 && p.starts_with('0')) {
        return false;
    }
    let Ok(n) = parts
        .iter()
        .map(|p| p.parse::<u16>())
        .collect::<Result<Vec<_>, _>>()
    else {
        return false;
    };
    if n.iter().any(|&x| x > 255) {
        return false;
    }
    // loopback and "any" say nothing about anybody
    !(n[0] == 127 || n == [0, 0, 0, 0] || n == [255, 255, 255, 255])
}

fn ipv6_ok(s: &str) -> bool {
    let addr = s.split('%').next().unwrap_or(s);
    addr.parse::<std::net::Ipv6Addr>().map(|a| !a.is_loopback() && !a.is_unspecified()).unwrap_or(false)
}

/// The span of an IPv6 address inside a run of hex digits, colons and dots: trailing dots and colons of the
/// sentence are dropped, the run must stand alone (not glued to a word, so `self::abc` in code is not an address)
/// and it must parse. The whole address goes, `fe80` prefix and zone included.
fn ipv6_candidate(text: &str, mut start: usize, mut end: usize) -> Option<(usize, usize)> {
    while end > start && text[..end].ends_with('.') {
        end -= 1;
    }
    while start < end && text[start..].starts_with('.') {
        start += 1;
    }
    let glued = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
    // `IP:2001:db8::1`, `host:fe80::1`: a single colon after a word labels the address; it is not part of it
    if glued(text[..start].chars().next_back()) && text[start..end].starts_with(':') && !text[start..end].starts_with("::") {
        start += 1;
    }
    if glued(text[..start].chars().next_back()) || glued(text[end..].chars().next()) {
        return None;
    }
    let s = &text[start..end];
    if s.matches(':').count() < 2 {
        return None;
    }
    if ipv6_ok(s) {
        return Some((start, end));
    }
    // a sentence colon right after the address ("em fe80::1:")
    let t = s.trim_end_matches(':');
    (t.len() < s.len() && t.matches(':').count() >= 2 && ipv6_ok(t)).then_some((start, start + t.len()))
}

/// Shannon entropy in bits per character.
fn entropy(s: &str) -> f64 {
    let mut counts = [0u32; 256];
    for b in s.bytes() {
        counts[b as usize] += 1;
    }
    let n = s.len() as f64;
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n;
            -p * p.log2()
        })
        .sum()
}

/// A long token that looks random: mixed letters and digits and high entropy. Plain hex (hashes, commit ids) and
/// words joined by `_`/`-` stay.
fn random_token(s: &str) -> bool {
    let has_upper = s.bytes().any(|b| b.is_ascii_uppercase());
    let has_lower = s.bytes().any(|b| b.is_ascii_lowercase());
    let has_digit = s.bytes().any(|b| b.is_ascii_digit());
    let is_hex = s.bytes().all(|b| b.is_ascii_hexdigit());
    if is_hex || !(has_digit && (has_upper && has_lower)) {
        return false;
    }
    entropy(s) >= 4.2
}

/// A marker this scrubber wrote (`<EMAIL_1>`, `<USER>`) starts right before `start`: it is never detected again.
/// Only genuine markers: `Nome <a@b.com>` is an e-mail in angle brackets, not a marker.
fn is_marker_at(text: &str, start: usize) -> bool {
    if !text[..start].ends_with('<') {
        return false;
    }
    let rest = &text[start..];
    if rest.starts_with("USER>") {
        return true;
    }
    Kind::ALL.iter().any(|k| {
        rest.strip_prefix(k.marker())
            .and_then(|r| r.strip_prefix('_'))
            .is_some_and(|r| {
                let n = r.bytes().take_while(u8::is_ascii_digit).count();
                n > 0 && r[n..].starts_with('>')
            })
    })
}

#[derive(Clone, Debug, Default)]
pub struct PiiScrubber {
    /// Literal personal values (own name, login, Wi-Fi names), matched without case, as whole words.
    known: Vec<String>,
    /// Each of `known` in lower case and what finds it, whatever the case of the text.
    known_re: Vec<(String, Regex)>,
}

impl PiiScrubber {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds literal values the caller knows are personal. Values shorter than 3 characters are ignored (they would
    /// eat ordinary words).
    pub fn with_known_values<I: IntoIterator<Item = S>, S: AsRef<str>>(mut self, values: I) -> Self {
        for v in values {
            let v = v.as_ref().trim();
            if v.chars().count() >= 3 && !self.known.iter().any(|k| k.eq_ignore_ascii_case(v)) {
                self.known.push(v.to_owned());
            }
        }
        // longest first, so "Ana Maria Silva" wins over "Ana"
        self.known.sort_by_key(|k| std::cmp::Reverse(k.len()));
        self.known_re = self
            .known
            .iter()
            .map(|k| (k.to_lowercase(), Regex::new(&format!("(?i){}", regex::escape(k))).expect("an escaped text")))
            .collect();
        self
    }

    /// The person's own login, full name and machine name from the system (`$USER`, the GECOS field of
    /// `/etc/passwd`, the host name).
    pub fn with_system_identity(self) -> Self {
        let mut vals = Vec::new();
        let user = std::env::var("USER").unwrap_or_default();
        if !user.is_empty() {
            vals.push(user.clone());
            if let Ok(passwd) = std::fs::read_to_string("/etc/passwd") {
                for line in passwd.lines() {
                    let f: Vec<&str> = line.split(':').collect();
                    if f.len() > 4 && f[0] == user {
                        let full = f[4].split(',').next().unwrap_or("").trim();
                        if !full.is_empty() {
                            vals.push(full.to_owned());
                            vals.extend(full.split_whitespace().filter(|w| w.chars().count() >= 4).map(str::to_owned));
                        }
                    }
                }
            }
        }
        // the machine's name (it often carries the person's name: "notebook-da-ana")
        if let Ok(h) = std::fs::read_to_string("/proc/sys/kernel/hostname").or_else(|_| std::fs::read_to_string("/etc/hostname")) {
            let h = h.trim();
            if !h.is_empty() && h != "localhost" {
                vals.push(h.to_owned());
            }
        }
        self.with_known_values(vals)
    }

    /// Every detection in `text`, overlaps resolved (the higher-priority kind wins, then the longer match).
    pub fn detect(&self, text: &str) -> Vec<Hit> {
        let p = patterns();
        let mut hits: Vec<Hit> = Vec::new();
        let mut push = |start: usize, end: usize, kind: Kind, key: &str| {
            if start < end && !is_marker_at(text, start) {
                hits.push(Hit {
                    start,
                    end,
                    kind,
                    key: key.to_owned(),
                });
            }
        };
        for m in p.pem.find_iter(text) {
            push(m.start(), m.end(), Kind::Secret, m.as_str());
        }
        for m in p.jwt.find_iter(text) {
            push(m.start(), m.end(), Kind::Secret, m.as_str());
        }
        for m in p.prefixed.find_iter(text) {
            push(m.start(), m.end(), Kind::Secret, m.as_str());
        }
        // the name decides (`DB_SENHA=`, `secret_key:`), as for the keys of a JSON. The search goes on inside the value,
        // which may hold another name (`url: x?token=...`, `credentials:` and its keys below); `seen` is where the last
        // value ended, so no text is read twice
        let mut seen = 0;
        for c in p.assign.captures_iter(text) {
            let start = c.get(0).expect("match").end();
            if start < seen || sensitive_key(c.get(1).expect("group").as_str()) != Some(Kind::Secret) {
                continue;
            }
            let rest = &text[start..];
            let v = &rest[..rest.find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';' | '}')).unwrap_or(rest.len())];
            let end = start + v.len();
            seen = end;
            if v.chars().take(4).count() < 4 {
                continue;
            }
            // only a marker already written (maybe followed by punctuation) is skipped: a value that merely starts
            // with `<` (`<minha-senha>`) or a marker glued to more of the value (`<EMAIL_1>!segredo9`) still goes
            let from = match marker_prefix_len(v) {
                Some(n) if !v[n..].chars().any(char::is_alphanumeric) => None,
                Some(n) => Some(n),
                None => Some(0),
            };
            if let Some(n) = from {
                if !v.eq_ignore_ascii_case("bearer") && !v.eq_ignore_ascii_case("basic") {
                    push(start + n, end, Kind::Secret, &v[n..]);
                }
            }
        }
        for c in p.bearer.captures_iter(text) {
            let g = c.get(1).expect("group");
            push(g.start(), g.end(), Kind::Secret, g.as_str());
        }
        for m in p.token.find_iter(text) {
            if random_token(m.as_str()) {
                push(m.start(), m.end(), Kind::Secret, m.as_str());
            }
        }
        let mut userinfo: Vec<(usize, usize)> = Vec::new();
        for c in p.url_cred.captures_iter(text) {
            let g = c.get(1).expect("group");
            userinfo.push((g.start(), g.end()));
            push(g.start(), g.end(), Kind::UrlCredentials, g.as_str());
        }
        for m in p.email.find_iter(text) {
            // `https://user:pass@host`: the `pass@host` piece is the URL's credentials (marked above), not an e-mail
            if userinfo.iter().any(|&(s, e)| m.start() >= s && m.start() < e) {
                continue;
            }
            push(m.start(), m.end(), Kind::Email, &m.as_str().to_lowercase().replace("\\u0040", "@"));
        }
        for m in p.cnpj.find_iter(text) {
            if cnpj_valid(m.as_str()) {
                push(m.start(), m.end(), Kind::Cnpj, &String::from_utf8_lossy(&digits(m.as_str()).iter().map(|d| d + b'0').collect::<Vec<_>>()));
            }
        }
        for m in p.cpf.find_iter(text) {
            if cpf_valid(m.as_str()) {
                push(m.start(), m.end(), Kind::Cpf, &String::from_utf8_lossy(&digits(m.as_str()).iter().map(|d| d + b'0').collect::<Vec<_>>()));
            }
        }
        for m in p.card.find_iter(text) {
            if card_like(m.as_str()) {
                push(m.start(), m.end(), Kind::Card, &String::from_utf8_lossy(&digits(m.as_str()).iter().map(|d| d + b'0').collect::<Vec<_>>()));
            }
        }
        for re in [&p.phone_br, &p.phone_intl] {
            for m in re.find_iter(text) {
                let n = digits(m.as_str()).len();
                if (8..=15).contains(&n) && !year_range(text, m.start(), m.as_str()) {
                    let key: String = digits(m.as_str()).iter().map(|d| (d + b'0') as char).collect();
                    // the same number with and without +55 is the same marker
                    let key = key.strip_prefix("55").filter(|k| k.len() >= 10).unwrap_or(&key).to_owned();
                    push(m.start(), m.end(), Kind::Phone, &key);
                }
            }
        }
        for m in p.mac.find_iter(text) {
            push(m.start(), m.end(), Kind::Mac, &m.as_str().to_lowercase().replace('-', ":"));
        }
        for m in p.ipv6.find_iter(text) {
            if let Some((s, e)) = ipv6_candidate(text, m.start(), m.end()) {
                push(s, e, Kind::Ipv6, &text[s..e].to_lowercase());
            }
        }
        for m in p.cep.find_iter(text) {
            push(m.start(), m.end(), Kind::Cep, &String::from_utf8_lossy(&digits(m.as_str()).iter().map(|d| d + b'0').collect::<Vec<_>>()));
        }
        for c in p.cep_labelled.captures_iter(text) {
            let g = c.get(1).expect("group");
            push(g.start(), g.end(), Kind::Cep, &String::from_utf8_lossy(&digits(g.as_str()).iter().map(|d| d + b'0').collect::<Vec<_>>()));
        }
        for m in p.ipv4.find_iter(text) {
            if ipv4_ok(m.as_str()) {
                push(m.start(), m.end(), Kind::Ipv4, m.as_str());
            }
        }
        for c in p.home.captures_iter(text) {
            let g = c.get(1).expect("group");
            if !g.as_str().starts_with('<') {
                push(g.start(), g.end(), Kind::HomePath, g.as_str());
            }
        }
        for (key, re) in &self.known_re {
            for m in re.find_iter(text) {
                let before_ok = text[..m.start()].chars().next_back().is_none_or(|c| !c.is_alphanumeric());
                let after_ok = text[m.end()..].chars().next().is_none_or(|c| !c.is_alphanumeric());
                if before_ok && after_ok {
                    push(m.start(), m.end(), Kind::Known, key);
                }
            }
        }
        resolve(hits)
    }

    /// Scrubs `texts` as one item: the same value gets the same numbered marker in all of them. A text that is JSON
    /// (an object or a list: the stored messages, tool calls) is scrubbed **decoded**: every string leaf on its own,
    /// strings that hold JSON themselves (tool arguments) recursively, and the result serialized again. Scrubbing the
    /// serialized form would let escapes (`\n`, `\t`, `\u0040`) glue a value to its neighbours and hide it.
    pub fn scrub_texts(&self, texts: &[&str]) -> (Vec<String>, u32) {
        let mut st = Numbering::default();
        let out = texts.iter().map(|t| self.scrub_one(t, &mut st)).collect();
        (out, st.total)
    }

    fn scrub_one(&self, text: &str, st: &mut Numbering) -> String {
        match as_json(text) {
            Some(mut v) => {
                self.scrub_value(&mut v, st);
                v.to_string()
            }
            None => self.scrub_plain(text, st),
        }
    }

    fn scrub_value(&self, v: &mut serde_json::Value, st: &mut Numbering) {
        use serde_json::Value;
        match v {
            Value::String(s) => {
                *s = match as_json(s) {
                    Some(mut inner) => {
                        self.scrub_value(&mut inner, st);
                        inner.to_string()
                    }
                    None => self.scrub_plain(s, st),
                }
            }
            Value::Array(a) => a.iter_mut().for_each(|x| self.scrub_value(x, st)),
            Value::Object(o) => {
                // keys too: a phone or a CPF can be a key ({"11987654321": "Ana"})
                let old = std::mem::take(o);
                for (k, mut x) in old {
                    match sensitive_key(&k) {
                        // {"senha": "x1"}, {"cep": "01310100"}: the value goes whole, whatever it looks like
                        Some(kind) if !is_empty_value(&x) && !x.as_str().is_some_and(is_genuine_marker) => {
                            let key = x.as_str().map(str::to_owned).unwrap_or_else(|| x.to_string());
                            x = Value::String(self.mark(kind, &key, st));
                        }
                        _ => self.scrub_value(&mut x, st),
                    }
                    o.insert(self.scrub_plain(&k, st), x);
                }
            }
            // a CPF or a phone stored as a number: replaced by its marker (a string)
            Value::Number(n) => {
                let text = n.to_string();
                if !self.detect(&text).is_empty() {
                    *v = Value::String(self.scrub_plain(&text, st));
                }
            }
            _ => {}
        }
    }

    fn scrub_plain(&self, text: &str, st: &mut Numbering) -> String {
        let whole = without_cut_tail(text);
        let text = whole.as_deref().unwrap_or(text);
        let hits = self.detect(text);
        let mut s = String::with_capacity(text.len());
        let mut at = 0;
        for h in hits {
            s.push_str(&text[at..h.start]);
            s.push_str(&self.mark(h.kind, &h.key, st));
            at = h.end;
        }
        s.push_str(&text[at..]);
        // last net: the ingest's own secret detector (prefixes and keywords it knows and this pass may not)
        if let Some((t, n)) = train_ingest::redact::redact_secrets(&s) {
            s = t;
            st.total += n;
        }
        s
    }

    /// The numbered marker for one value (the same value gets the same number within an item).
    fn mark(&self, kind: Kind, key: &str, st: &mut Numbering) -> String {
        st.total += 1;
        if kind == Kind::HomePath {
            return "<USER>".to_owned();
        }
        let marker = kind.marker();
        let n = *st.numbers.entry((marker, key.to_owned())).or_insert_with(|| {
            let c = st.per_marker.entry(marker).or_insert(0);
            *c += 1;
            *c
        });
        format!("<{marker}_{n}>")
    }

    /// Every detection in the decoded leaves of `text` (see [`PiiScrubber::scrub_texts`]), keys and numbers
    /// included, as `(kind, value)`; and, as a second net, in the raw text itself.
    pub fn detect_decoded(&self, text: &str) -> Vec<(Kind, String)> {
        let mut leaves = Vec::new();
        let mut found = Vec::new();
        expand_text(text, &mut leaves, &mut found, 0);
        // and the raw text itself, as a second net
        leaves.push(text.to_owned());
        found.extend(
            leaves.iter().flat_map(|l| self.detect(l).into_iter().map(move |h| (h.kind, l[h.start..h.end].to_owned()))),
        );
        found
    }
}

#[derive(Default)]
struct Numbering {
    numbers: HashMap<(&'static str, String), usize>,
    per_marker: HashMap<&'static str, usize>,
    total: u32,
}

/// `text` as JSON when it is an object or a list (a plain sentence, a number or a quoted word stays text).
fn as_json(text: &str) -> Option<serde_json::Value> {
    let t = text.trim_start();
    if !(t.starts_with('{') || t.starts_with('[')) {
        return None;
    }
    serde_json::from_str::<serde_json::Value>(text).ok().filter(|v| v.is_object() || v.is_array())
}

fn collect_leaves(v: &serde_json::Value, out: &mut Vec<String>, found: &mut Vec<(Kind, String)>, depth: usize) {
    use serde_json::Value;
    match v {
        Value::String(s) => expand_text(s, out, found, depth + 1),
        Value::Array(a) => a.iter().for_each(|x| collect_leaves(x, out, found, depth)),
        Value::Object(o) => o.iter().for_each(|(k, x)| {
            out.push(k.clone());
            match sensitive_key(k) {
                // a value under "senha" or "cpf" is personal whatever it looks like (a marker already is not)
                Some(kind) if !is_empty_value(x) && !x.as_str().is_some_and(is_genuine_marker) => {
                    found.push((kind, x.as_str().map(str::to_owned).unwrap_or_else(|| x.to_string())))
                }
                _ => collect_leaves(x, out, found, depth),
            }
        }),
        Value::Number(n) => out.push(n.to_string()),
        _ => {}
    }
}

/// One text as the detectors must see it: JSON decoded leaf by leaf; otherwise the text, the text with its escapes
/// decoded ("a\\n11987654321": the value is not glued to an 'n'), and every JSON object or list that starts inside it
/// ("notas__criar({...})") decoded too.
fn expand_text(text: &str, out: &mut Vec<String>, found: &mut Vec<(Kind, String)>, depth: usize) {
    if depth > 32 {
        out.push(text.to_owned());
        return;
    }
    if let Some(v) = as_json(text) {
        collect_leaves(&v, out, found, depth);
        return;
    }
    out.push(text.to_owned());
    let unescaped = unescape(text);
    if unescaped != text {
        out.push(unescaped);
    }
    for (i, _) in text.match_indices(['{', '[']) {
        let mut it = serde_json::Deserializer::from_str(&text[i..]).into_iter::<serde_json::Value>();
        if let Some(Ok(v)) = it.next() {
            if v.is_object() || v.is_array() {
                collect_leaves(&v, out, found, depth + 1);
            }
        }
    }
}

/// A text the receiver cut may end in half an e-mail or half a phone number, which no pattern knows: its last words go,
/// and the numbers before them. `None` when the text was not cut.
fn without_cut_tail(text: &str) -> Option<String> {
    use train_ingest::normalize::SUFFIX;
    let (body, end) = match text.strip_suffix(SUFFIX) {
        Some(b) => (b, SUFFIX),
        // a short field, cut at 256 bytes
        None => (text.strip_suffix('…').filter(|b| (253..=256).contains(&b.len()))?, "…"),
    };
    let mut floor = body.len().saturating_sub(512);
    while !body.is_char_boundary(floor) {
        floor += 1;
    }
    let mut at = body.len();
    let mut words = 0;
    while at > floor {
        let head = body[..at].trim_end();
        // past the space, however many bytes it takes (U+00A0, U+2003 and U+3000 take two or three)
        let start = head
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_whitespace())
            .map_or(0, |(i, c)| i + c.len_utf8());
        let word = &head[start..];
        if words >= 4 && !word.contains(|c: char| c.is_ascii_digit() || c == '@') {
            break;
        }
        words += 1;
        at = start.max(floor);
    }
    while !body.is_char_boundary(at) {
        at += 1;
    }
    Some(format!("{}{end}", &body[..at]))
}

/// Scrubs one text on its own, the login's identity included: what the person or the agent adds to the registry
/// (prompt texts, score names).
pub fn scrub_text(text: &str) -> String {
    static SCRUBBER: std::sync::OnceLock<PiiScrubber> = std::sync::OnceLock::new();
    let s = SCRUBBER.get_or_init(|| PiiScrubber::new().with_system_identity());
    s.scrub_texts(&[text]).0.remove(0)
}

/// The kind of value a key names when the key itself says the value is a secret or a personal number:
/// senha, password, token, api_key, authorization, secret, cpf, cep… (case and separators ignored: "DB_PASSWORD",
/// "apiKey", "x-auth-token"). Counted words like "max_tokens" are not keys of a secret.
pub fn sensitive_key(key: &str) -> Option<Kind> {
    let lower = key.to_lowercase();
    let words: Vec<String> = split_words(key);
    let has = |w: &str| words.iter().any(|x| x == w);
    for (w, kind) in [("cpf", Kind::Cpf), ("cnpj", Kind::Cnpj), ("cep", Kind::Cep)] {
        if has(w) {
            return Some(kind);
        }
    }
    const SUBSTRINGS: [&str; 9] =
        ["password", "passwd", "senha", "secret", "segredo", "credential", "passphrase", "authorization", "privatekey"];
    let mut flat: String = lower.chars().filter(|c| c.is_alphanumeric()).collect();
    // the person or the office, not a secret
    for w in ["secretari", "secretári", "secretary"] {
        flat = flat.replace(w, "");
    }
    if SUBSTRINGS.iter().any(|s| flat.contains(s))
        || ["token", "pwd", "pin", "auth", "bearer", "cookie", "apikey", "otp"].iter().any(|w| has(w))
        || flat.ends_with("apikey")
        || flat.ends_with("accesskey")
        || flat.ends_with("token")
    {
        return Some(Kind::Secret);
    }
    None
}

/// "DB_PASSWORD" → ["db", "password"]; "apiKey" → ["api", "key", "apikey"]; "x-auth-token" → ["x", "auth", "token"].
fn split_words(key: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for c in key.chars() {
        if !c.is_alphanumeric() {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
            prev_lower = false;
            continue;
        }
        if c.is_uppercase() && prev_lower && !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
        prev_lower = c.is_lowercase() || c.is_numeric();
        cur.extend(c.to_lowercase());
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    // "api_key" and "apiKey" also as one word
    let joined: Vec<String> = words.windows(2).map(|w| format!("{}{}", w[0], w[1])).collect();
    words.extend(joined);
    words
}

fn is_empty_value(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Null => true,
        serde_json::Value::String(s) => s.is_empty(),
        _ => false,
    }
}

/// A whole string that is one marker this scrubber writes (`<SECRET_1>`, `<USER>`).
fn is_genuine_marker(s: &str) -> bool {
    s == "<USER>"
        || Kind::ALL.iter().any(|k| {
            s.strip_prefix('<')
                .and_then(|r| r.strip_prefix(k.marker()))
                .and_then(|r| r.strip_prefix('_'))
                .and_then(|r| r.strip_suffix('>'))
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        })
}

/// The length of the marker this scrubber writes that `s` starts with (`<SECRET_1>` in `<SECRET_1>!x`), if any.
fn marker_prefix_len(s: &str) -> Option<usize> {
    let end = s.find('>')? + 1;
    is_genuine_marker(&s[..end]).then_some(end)
}

/// JSON string escapes decoded: `\n`, `\t`, `\r` become spaces (they separate words), `\uXXXX` its character,
/// `\"`, `\\` and `\/` their character.
fn unescape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.peek().copied() {
            Some('n' | 't' | 'r' | 'b' | 'f') => {
                chars.next();
                out.push(' ');
            }
            Some(q @ ('"' | '\\' | '/')) => {
                chars.next();
                out.push(q);
            }
            Some('u') => {
                let hex: String = chars.clone().skip(1).take(4).collect();
                match u32::from_str_radix(&hex, 16).ok().filter(|_| hex.len() == 4).and_then(char::from_u32) {
                    Some(ch) => {
                        for _ in 0..5 {
                            chars.next();
                        }
                        out.push(ch);
                    }
                    None => out.push(c),
                }
            }
            _ => out.push(c),
        }
    }
    out
}

/// Greedy choice of non-overlapping hits: by start, the higher priority and then the longer one first.
/// "o relatório de 2020-2024": a span of years, not a landline number. A bare "2052-2075" is ambiguous and stays a
/// phone (privacy first): only two years in order, at most 30 apart, right after a period word ("de", "entre",
/// "desde", "anos", …) and with no phone word ("telefone", "ligue", "fixo", …) in the few words before, are kept.
fn year_range(text: &str, start: usize, s: &str) -> bool {
    let year = |t: &str| -> Option<u32> {
        (t.len() == 4 && t.bytes().all(|b| b.is_ascii_digit()) && (t.starts_with("19") || t.starts_with("20"))).then(|| t.parse().ok()).flatten()
    };
    let Some((a, b)) = s.trim().split_once('-') else { return false };
    let (Some(a), Some(b)) = (year(a.trim()), year(b.trim())) else { return false };
    if !(b > a && b - a <= 30) {
        return false;
    }
    let before: Vec<String> = text[..start]
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .rev()
        .take(4)
        .map(str::to_lowercase)
        .collect();
    const PERIOD: &[&str] = &["de", "entre", "desde", "em", "anos", "ano", "período", "periodo", "safra", "temporada", "gestão", "mandato", "from", "between"];
    const PHONE: &[&str] = &["tel", "telefone", "fone", "ligue", "ligar", "liga", "celular", "whatsapp", "zap", "contato", "número", "numero", "fixo", "ramal"];
    before.first().is_some_and(|w| PERIOD.contains(&w.as_str())) && !before.iter().any(|w| PHONE.contains(&w.as_str()))
}

fn resolve(mut hits: Vec<Hit>) -> Vec<Hit> {
    hits.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then(b.kind.priority().cmp(&a.kind.priority()))
            .then((b.end - b.start).cmp(&(a.end - a.start)))
    });
    let mut chosen: Vec<Hit> = Vec::with_capacity(hits.len());
    for h in hits {
        if let Some(last) = chosen.last_mut() {
            if h.start < last.end {
                // overlapping: one marker covers both spans (nothing of either is left in clear); the stronger kind
                // names it
                let end = last.end.max(h.end);
                if h.kind.priority() > last.kind.priority() {
                    let start = last.start;
                    *last = h;
                    last.start = start;
                }
                last.end = end;
                continue;
            }
        }
        chosen.push(h);
    }
    // a replacement can overlap its predecessor: merge again until stable
    let mut out: Vec<Hit> = Vec::with_capacity(chosen.len());
    for h in chosen {
        if let Some(last) = out.last_mut() {
            if h.start < last.end {
                let end = last.end.max(h.end);
                if h.kind.priority() > last.kind.priority() {
                    let start = last.start;
                    *last = h;
                    last.start = start;
                }
                last.end = end;
                continue;
            }
        }
        out.push(h);
    }
    out
}

impl Scrubber for PiiScrubber {
    fn version(&self) -> String {
        SCRUBBER_VERSION.into()
    }
    fn detectors(&self) -> Vec<String> {
        Kind::ALL
            .iter()
            .filter(|k| **k != Kind::Known || !self.known.is_empty())
            .map(|k| k.name().to_owned())
            .chain(std::iter::once("ingest_secrets".to_owned()))
            .collect()
    }
    fn scrub(&self, text: &str) -> (String, u32) {
        let (mut v, n) = self.scrub_texts(&[text]);
        (v.pop().unwrap_or_default(), n)
    }
    fn scrub_many(&self, texts: &[&str]) -> (Vec<String>, u32) {
        self.scrub_texts(texts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clean(t: &str) -> String {
        PiiScrubber::new().scrub(t).0
    }

    #[test]
    fn a_value_under_a_sensitive_key_goes_whole() {
        let one = |t: &str| PiiScrubber::new().scrub_texts(&[t]).0.remove(0);
        assert_eq!(one(r#"{"senha":"x1"}"#), r#"{"senha":"<SECRET_1>"}"#);
        assert_eq!(one(r#"{"password":"abc"}"#), r#"{"password":"<SECRET_1>"}"#);
        assert_eq!(one(r#"{"cep":"01310100"}"#), r#"{"cep":"<CEP_1>"}"#);
        assert_eq!(one(r#"{"CPF":"123"}"#), r#"{"CPF":"<CPF_1>"}"#);
        assert_eq!(one(r#"{"Authorization":"Basic abc","api_key":7,"DB_PWD":"a","x-auth-token":"b"}"#),
            r#"{"Authorization":"<SECRET_1>","DB_PWD":"<SECRET_2>","api_key":"<SECRET_3>","x-auth-token":"<SECRET_4>"}"#);
        // inside the arguments string of a tool call
        let msg = r#"[{"role":"assistant","tool_calls":[{"function":{"name":"conta__entrar","arguments":"{\"senha\": \"x1\", \"cep\": \"01310100\", \"usuario\": \"ana\"}"}}]}]"#;
        let out = one(msg);
        assert!(!out.contains("x1") && !out.contains("01310100"), "{out}");
        assert!(out.contains("<SECRET_1>") && out.contains("<CEP_1>") && out.contains("ana"), "{out}");
        // counted words are not secrets; empty values and markers stay; a second pass changes nothing
        assert_eq!(one(r#"{"max_tokens":512,"author":"ana","senha":""}"#), r#"{"author":"ana","max_tokens":512,"senha":""}"#);
        assert_eq!(one(&out), out);
        // and the detector before the cloud sees them the same way
        let s = PiiScrubber::new();
        assert_eq!(s.detect_decoded(r#"{"senha":"x1"}"#)[0], (Kind::Secret, "x1".to_owned()));
        assert_eq!(s.detect_decoded(msg).len(), 2);
        assert!(s.detect_decoded(r#"{"senha":"<SECRET_1>"}"#).is_empty());
        assert!(s.detect_decoded(r#"notas__criar({"texto": "a\n11987654321"})"#).iter().any(|(k, _)| *k == Kind::Phone));
        // an escape left in plain text no longer glues an address to the letter of the escape
        assert!(s.detect_decoded(r"anotei: x\nfe80::1ff:fe23:4567:890a").iter().any(|(k, _)| *k == Kind::Ipv6));
    }

    #[test]
    fn check_digits() {
        // (invented numbers that satisfy the arithmetic)
        assert!(cpf_valid("529.982.247-25"));
        assert!(cpf_valid("52998224725"));
        assert!(!cpf_valid("529.982.247-24"));
        assert!(!cpf_valid("111.111.111-11"));
        assert!(cnpj_valid("11.222.333/0001-81"));
        assert!(!cnpj_valid("11.222.333/0001-80"));
        assert!(!cnpj_valid("00.000.000/0000-00"));
        assert!(luhn_valid("4111 1111 1111 1111"));
        assert!(!luhn_valid("4111 1111 1111 1112"));
        assert!(card_like("5500-0000-0000-0004"));
        assert!(!card_like("9111111111111111"));
    }

    #[test]
    fn each_detector() {
        assert_eq!(clean("mande para Ana.Silva+x@exemplo.com.br hoje"), "mande para <EMAIL_1> hoje");
        assert_eq!(clean("CPF 529.982.247-25."), "CPF <CPF_1>.");
        assert_eq!(clean("CPF 529.982.247-24."), "CPF 529.982.247-24.", "wrong check digit stays");
        assert_eq!(clean("CNPJ 11.222.333/0001-81"), "CNPJ <CNPJ_1>");
        assert_eq!(clean("cartão 4111 1111 1111 1111 ok"), "cartão <CARD_1> ok");
        assert_eq!(clean("ligue (11) 91234-5678"), "ligue <PHONE_1>");
        assert_eq!(clean("ligue +55 11 91234-5678"), "ligue <PHONE_1>");
        assert_eq!(clean("fixo (21) 3456-7890"), "fixo <PHONE_1>");
        assert_eq!(clean("call +1 415 555 0132"), "call <PHONE_1>");
        assert_eq!(clean("ip 192.168.0.12 e 127.0.0.1"), "ip <IP_1> e 127.0.0.1");
        assert_eq!(clean("v6 2001:db8::8a2e:370:7334 ok"), "v6 <IP_1> ok");
        assert_eq!(clean("mac aa:bb:cc:dd:ee:ff"), "mac <MAC_1>");
        assert_eq!(clean("git clone https://ana:hunter2@git.exemplo.com/r"), "git clone https://<CREDENTIALS_1>@git.exemplo.com/r");
        assert_eq!(clean("abra /home/ana/Documentos/x.txt"), "abra /home/<USER>/Documentos/x.txt");
        assert_eq!(clean(concat!("chave ghp", "_abcdefghijklmnopqrstuvwxyz0123456789")), "chave <SECRET_1>");
        assert_eq!(clean("password=hunter2-correct"), "password=<SECRET_1>");
        assert_eq!(clean("senha: correcthorse"), "senha: <SECRET_1>");
        assert_eq!(clean("Authorization: Bearer abcdefghijklmnop.qrstu"), "Authorization: Bearer <SECRET_1>");
        assert_eq!(clean("tok Zx8kQ2mP9vL4nR7tY1wB6cF3hJ5dG0sA"), "tok <SECRET_1>");
    }

    #[test]
    fn what_the_critic_found_leaking_is_caught() {
        // security review 2: values in angle brackets are values, only our own markers are exempt
        assert_eq!(clean("Nome <a@b.com>"), "Nome <<EMAIL_1>>");
        assert_eq!(clean("tel <11987654321>"), "tel <<PHONE_1>>");
        assert_eq!(clean("ip <10.1.2.3>"), "ip <<IP_1>>");
        assert_eq!(clean("já limpo: <EMAIL_1> e <USER>"), "já limpo: <EMAIL_1> e <USER>");
        // IPv6 labelled with a word and a colon, and zone ids with _ - .
        assert_eq!(clean("IP:2001:db8::1"), "IP:<IP_1>");
        assert_eq!(clean("host:fe80::1"), "host:<IP_1>");
        assert_eq!(clean("em fe80::1ff:fe23:4567:890a%wlan_0 ok"), "em <IP_1> ok");
        assert_eq!(clean("em fe80::1%eth-0.10 ok"), "em <IP_1> ok");
        // escapes in stored JSON: decoded before scrubbing
        let stored = serde_json::json!({"messages": [{"role": "user", "content": "a\n11987654321\tjoão@exemplo.com"}]}).to_string();
        let out = clean(&stored);
        assert!(!out.contains("11987654321") && !out.contains("exemplo.com"), "{out}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["messages"][0]["content"], "a\n<PHONE_1>\t<EMAIL_1>");
        // numbers and keys: a CPF or a phone stored as a JSON number, or used as a key
        let out = clean(r#"{"cpf": 12345678909, "11987654321": "Ana", "n": 3}"#);
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["cpf"], "<CPF_1>");
        assert_eq!(v["<PHONE_1>"], "Ana");
        assert_eq!(v["n"], 3);
        // the same numbers under keys that say nothing: replaced by what they look like, not by the key
        let out = clean(r#"{"x": 12345678909, "fones": [11987654321], "n": 3}"#);
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert!(!out.contains("12345678909") && !out.contains("11987654321"), "{out}");
        assert!(v["x"].is_string() && v["fones"][0].is_string() && v["n"] == 3, "{out}");
        let sc = PiiScrubber::new();
        assert!(!sc.detect_decoded(r#"{"x": 12345678909}"#).is_empty());
        assert!(!sc.detect_decoded(r#"{"11987654321": 1}"#).is_empty());
        assert_eq!(clean("o relatório de 2020-2024 tem 12 páginas"), "o relatório de 2020-2024 tem 12 páginas");
        assert_eq!(clean("mande para 2052-2075"), "mande para <PHONE_1>");
        assert_eq!(clean("o telefone de 2012-2019"), "o telefone de <PHONE_1>");
        // round 1 of the blind critic (2026-12-18): each of these came out intact or in part
        assert_eq!(clean("me liga 11987654321"), "me liga <PHONE_1>");
        assert_eq!(clean("celular 9 8765 4321."), "celular <PHONE_1>.");
        assert_eq!(clean("escreva para joão@exemplo.com"), "escreva para <EMAIL_1>");
        // stored JSON is decoded (the escape becomes '@') and written back compact
        assert_eq!(clean(r#"{"to": "bob\u0040exemplo.com"}"#), r#"{"to":"<EMAIL_1>"}"#);
        // and the escape in plain text
        assert_eq!(clean(r"mande para bob\u0040exemplo.com"), "mande para <EMAIL_1>");
        assert_eq!(clean("link fe80::1ff:fe23:4567:890a%eth0 caiu"), "link <IP_1> caiu");
        assert_eq!(clean("em fe80::1:"), "em <IP_1>:");
        // other Brazilian forms
        assert_eq!(clean("CPF 52998224725"), "CPF <CPF_1>");
        assert_eq!(clean("CNPJ 11222333000181"), "CNPJ <CNPJ_1>");
        assert_eq!(clean("tel +5511987654321"), "tel <PHONE_1>");
        assert_eq!(clean("tel 011 98765-4321"), "tel <PHONE_1>");
        assert_eq!(clean("fixo 11 3456-7890 ou 3456-7890"), "fixo <PHONE_1> ou <PHONE_2>");
        assert_eq!(clean("mora no 01310-100"), "mora no <CEP_1>");
        assert_eq!(clean("CEP: 01310100"), "CEP: <CEP_1>");
        // code is not an address
        assert_eq!(clean("use self::abc e std::fs"), "use self::abc e std::fs");
    }

    #[test]
    fn ordinary_text_stays() {
        for t in [
            "o relatório de 2020-2024 tem 12 páginas",
            "versão 1.2.3 do programa, data 2026-12-18 10:30",
            "commit 3f5979e0a1b2c3d4e5f60718293a4b5c6d7e8f90",
            "liste a pasta Documentos e mova os PDFs",
            "o pedido 1234567890123456 chegou",
            "chame fluxos.criar com nome=backup_diario",
            "a soma é 4111",
        ] {
            assert_eq!(clean(t), t, "{t}");
        }
    }

    #[test]
    fn the_same_value_gets_the_same_marker_across_texts() {
        let s = PiiScrubber::new();
        let (out, n) = s.scrub_texts(&["de a@exemplo.com para b@exemplo.com", "responder a@exemplo.com"]);
        assert_eq!(out[0], "de <EMAIL_1> para <EMAIL_2>");
        assert_eq!(out[1], "responder <EMAIL_1>");
        assert_eq!(n, 3);
    }

    #[test]
    fn the_whole_name_of_an_assignment_says_whether_its_value_is_a_secret() {
        let s = PiiScrubber::new();
        for t in ["DB_SENHA=girassol9", "SENHA_DB: girassol9", "DB_PWD=girassol9", "SECRET_KEY = 'girassol9'", "url: x?api_token=girassol9", "a: b_senha=girassol9",
            "credentials:\n  access_key: girassol9", "auth: senha: girassol9", "password: password = girassol9", "senha: YWJj= senha_db=girassol9"] {
            let (out, _) = s.scrub_texts(&[t]);
            assert!(!out[0].contains("girassol9"), "{t} -> {}", out[0]);
        }
        for t in ["Secretária: Fulana", "max_tokens=4096", "titulo: girassol9"] {
            assert_eq!(s.scrub_texts(&[t]).0[0], t);
        }
    }

    /// A hostile text takes time in proportion to its length.
    #[test]
    fn many_assignments_in_a_row_are_read_once() {
        let s = PiiScrubber::new();
        for t in ["a=".repeat(200_000), "senha=".repeat(60_000), "senha_".repeat(60_000)] {
            let started = std::time::Instant::now();
            s.scrub_texts(&[t.as_str()]);
            assert!(started.elapsed().as_secs() < 20, "{} took {:?}", &t[..6], started.elapsed());
        }
    }

    /// Letters whose lower case has another length do not switch the comparison to one that minds the case.
    #[test]
    fn known_values_are_found_next_to_letters_that_change_length() {
        let s = PiiScrubber::new().with_known_values(["Ana Maria"]);
        for t in ["\u{130} ANA MARIA", "\u{1e9e} ana maria", "\u{212a} aNA mARIA"] {
            let (out, _) = s.scrub_texts(&[t]);
            assert!(!out[0].to_lowercase().contains("ana maria"), "{}", out[0]);
        }
    }

    #[test]
    fn known_values_are_whole_words_without_case() {
        let s = PiiScrubber::new().with_known_values(["Ana Maria", "CasaDaAna-5G", "ab"]);
        assert_eq!(s.scrub("ana maria pediu; rede CasaDaAna-5G").0, "<PERSONAL_1> pediu; rede <PERSONAL_2>");
        assert_eq!(s.scrub("banana mariana").0, "banana mariana");
        assert!(s.detectors().contains(&"known_value".to_owned()));
        assert!(!PiiScrubber::new().detectors().contains(&"known_value".to_owned()));
    }

    #[test]
    fn a_marker_glued_to_a_secret_does_not_hide_it() {
        let s = PiiScrubber::new();
        // the e-mail inside the password must not leave the rest of the password in clear
        let (out, _) = s.scrub("senha: ana@x.com!segredo9");
        assert!(!out.contains("segredo9") && !out.contains("ana@x.com"), "{out}");
        // a value that only starts with `<` is not a marker
        let (out, _) = s.scrub("senha: <minha-senha-9>");
        assert!(!out.contains("minha-senha"), "{out}");
        // what a first pass left glued to a marker is found by the second
        assert!(!s.detect("senha: <EMAIL_1>!segredo9").is_empty());
        // a marker followed by punctuation is still only a marker
        assert!(s.detect("password=<SECRET_1>.").is_empty());
    }

    #[test]
    fn markers_are_never_detected_again() {
        let s = PiiScrubber::new();
        let once = s.scrub("a@exemplo.com /home/ana 529.982.247-25 password=abcdef").0;
        let (twice, n) = s.scrub(&once);
        assert_eq!(n, 0, "{once}");
        assert_eq!(once, twice);
    }

    /// The receiver cuts long texts before any of this: what the cut left of an item goes with the last words.
    #[test]
    fn an_item_split_by_the_receivers_cut_does_not_stay() {
        use train_ingest::normalize::SUFFIX;
        let s = PiiScrubber::new();
        for item in ["ana.prado@exemplo.com", "+55 (11) 98765-4321", "4111 1111 1111 1111", "12.345.678/0001-95"] {
            for at in (2..item.len()).filter(|i| item.is_char_boundary(*i)) {
                let part = &item[..at];
                let cut = format!("Primeira frase que fica aqui para sempre. Meu contato e {part}{SUFFIX}");
                let json = serde_json::json!([{"role": "user", "content": cut}]).to_string();
                for t in [&cut, &json] {
                    let out = s.scrub_texts(&[t]).0.remove(0);
                    assert!(!out.contains(part) && out.contains("Primeira frase") && out.contains(SUFFIX), "{part}: {out}");
                }
            }
        }
        // spaces of two and three bytes, near the cut and as the last thing before it
        for space in ['\u{a0}', '\u{2003}', '\u{3000}'] {
            for at in 2.."ana.prado@exemplo.com".len() {
                let part = &"ana.prado@exemplo.com"[..at];
                for end in [String::new(), space.to_string()] {
                    let cut = format!("Primeira frase que{space}fica{space}aqui{space}é{space}{part}{end}{SUFFIX}");
                    let out = s.scrub_texts(&[&cut]).0.remove(0);
                    assert!(!out.contains(part) && out.starts_with("Primeira"), "{part}: {out}");
                }
            }
        }
        // a short field (a title), and one long word
        let title = format!("{} ana.prado@exe…", "a".repeat(256 - 14));
        assert!(!s.scrub_texts(&[&title]).0[0].contains("ana.prado"));
        let word = format!("{}ana.prado@exe{SUFFIX}", "á".repeat(4000));
        assert!(!s.scrub_texts(&[&word]).0[0].contains("ana.prado"));
        // nothing is lost from a text that was not cut
        assert_eq!(s.scrub_texts(&["um dois três…"]).0[0], "um dois três…");
    }
}
