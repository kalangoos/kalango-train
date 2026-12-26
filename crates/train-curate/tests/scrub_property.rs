//! Properties of the scrubber over generated inputs (invented values only):
//! 1. none of the planted values survives, and the detectors find nothing in the output (idempotent);
//! 2. arbitrary bytes and Unicode never panic and always come out stable after one pass (fuzz).

use train_core::privacy::Scrubber;
use train_curate::text::splitmix64;
use train_curate::PiiScrubber;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = splitmix64(self.0);
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn digits(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.below(10) as u8).collect()
    }
}

fn cpf(r: &mut Rng) -> String {
    loop {
        let mut d = r.digits(9);
        if d.iter().all(|&x| x == d[0]) {
            continue;
        }
        for n in [9usize, 10] {
            let sum: u32 = (0..n).map(|i| d[i] as u32 * (n as u32 + 1 - i as u32)).sum();
            let v = (sum * 10) % 11;
            d.push(if v == 10 { 0 } else { v as u8 });
        }
        let s: String = d.iter().map(|x| (b'0' + x) as char).collect();
        return format!("{}.{}.{}-{}", &s[0..3], &s[3..6], &s[6..9], &s[9..11]);
    }
}

fn card(r: &mut Rng) -> String {
    let mut d = vec![4u8];
    d.extend(r.digits(14));
    // Luhn check digit
    let sum: u32 = d
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &x)| {
            let x = x as u32;
            if i % 2 == 0 {
                let y = x * 2;
                if y > 9 { y - 9 } else { y }
            } else {
                x
            }
        })
        .sum();
    d.push(((10 - sum % 10) % 10) as u8);
    let s: String = d.iter().map(|x| (b'0' + x) as char).collect();
    format!("{} {} {} {}", &s[0..4], &s[4..8], &s[8..12], &s[12..16])
}

fn cnpj(r: &mut Rng) -> String {
    let mut d = r.digits(8);
    d.extend([0, 0, 0, 1]);
    for w in [&[5u32, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2][..], &[6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2][..]] {
        let sum: u32 = d.iter().zip(w).map(|(&x, &w)| x as u32 * w).sum();
        let v = sum % 11;
        d.push(if v < 2 { 0 } else { (11 - v) as u8 });
    }
    let s: String = d.iter().map(|x| (b'0' + x) as char).collect();
    format!("{}.{}.{}/{}-{}", &s[0..2], &s[2..5], &s[5..8], &s[8..12], &s[12..14])
}

fn bare(v: &str) -> String {
    v.chars().filter(|c| c.is_ascii_digit()).collect()
}

/// One invented personal value, in one of the forms people paste. Brazilian forms on purpose: CPF and CNPJ with and
/// without punctuation, mobile and landline with and without country and area codes, CEP; e-mail with accents and
/// with the `@` escaped as JSON writes it; IPv6 with the `fe80` prefix.
fn planted(r: &mut Rng) -> String {
    let words = ["ana", "projeto", "relatorio", "casa", "kalango", "teste", "dados"];
    let accented = ["joão", "josé", "conceição", "andré", "müller", "ñandú", "zoë"];
    let dd = 11 + r.below(89);
    let (a, b) = (r.below(10_000), r.below(10_000));
    let l = 2 + r.below(4); // landline first digit 2..5
    let (la, lb) = (r.below(1000), r.below(10_000));
    match r.below(30) {
        0 => format!("{}.{}@exemplo{}.com.br", words[r.below(7) as usize], r.below(999), r.below(9)),
        1 => format!("{}{}@exemplo.com", accented[r.below(7) as usize], r.below(99)),
        2 => format!("{}\\u0040exemplo{}.com", words[r.below(7) as usize], r.below(9)),
        3 => cpf(r),
        4 => bare(&cpf(r)),
        5 => cnpj(r),
        6 => bare(&cnpj(r)),
        7 => card(r),
        8 => format!("({dd}) 9{a:04}-{b:04}"),
        9 => format!("{dd}9{a:04}{b:04}"),
        10 => format!("+55 {dd} 9{a:04}-{b:04}"),
        11 => format!("+55{dd}9{a:04}{b:04}"),
        12 => format!("9 {a:04} {b:04}"),
        13 => format!("9{a:04}-{b:04}"),
        14 => format!("{dd} 9 {a:04}-{b:04}"),
        15 => format!("({dd}) {l}{la:03}-{lb:04}"),
        16 => format!("{dd} {l}{la:03}-{lb:04}"),
        17 => format!("+55 {dd} {l}{la:03}-{lb:04}"),
        18 => format!("{l}{la:03}-{lb:04}"),
        19 => format!("{:05}-{:03}", r.below(100_000), r.below(1000)),
        20 => format!("CEP {:05}{:03}", r.below(100_000), r.below(1000)),
        21 => format!("fe80::{:x}:{:x}:{:x}:{:x}", 1 + r.below(0xfff), 1 + r.below(0xfff), 1 + r.below(0xfff), 1 + r.below(0xfff)),
        22 => format!("2001:db8::{:x}:{:x}", 1 + r.below(0xfff), 1 + r.below(0xfff)),
        23 => format!("10.{}.{}.{}", r.below(256), r.below(256), r.below(255) + 1),
        24 => format!("/home/{}{}/Documentos", words[r.below(7) as usize], r.below(99)),
        25 => format!("{}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}", "aa", r.below(256), r.below(256), r.below(256), r.below(256), r.below(256)),
        26 => format!("{dd} {l}{la:03} {lb:04}"),
        27 => format!("0{dd} 9{a:04}-{b:04}"),
        28 => format!("+55 ({dd}) 9{a:04}.{b:04}"),
        _ => format!(concat!("gh", "p_{}"), (0..36).map(|_| (b'a' + r.below(26) as u8) as char).collect::<String>()),
    }
}

/// The text with our markers taken out: what a reader of the scrubbed item still sees.
fn without_markers(out: &str) -> String {
    let mut s = String::new();
    let mut rest = out;
    while let Some(i) = rest.find('<') {
        s.push_str(&rest[..i]);
        match rest[i..].find('>') {
            Some(j) if rest[i + 1..i + j].chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_') => rest = &rest[i + j + 1..],
            _ => {
                s.push('<');
                rest = &rest[i + 1..];
            }
        }
    }
    s.push_str(rest);
    s
}

#[test]
fn planted_values_never_survive() {
    let s = PiiScrubber::new();
    let mut r = Rng(0xfeed_beef);
    let fillers = ["crie um fluxo", "e mande para", "o número é", "pasta", "obrigado!", "\n", "{\"a\": \"", "\"}"];
    for round in 0..6000 {
        let mut text = String::new();
        let mut values = Vec::new();
        for _ in 0..(1 + r.below(6)) {
            text.push_str(fillers[r.below(fillers.len() as u64) as usize]);
            text.push(' ');
            let v = planted(&mut r);
            text.push_str(&v);
            text.push(' ');
            values.push(v);
        }
        let (out, n) = s.scrub(&text);
        assert!(n as usize >= values.len().min(1), "round {round}: {text:?} -> {out:?}");
        for v in &values {
            // a home path keeps its folders after the user name; the name is what goes
            let core = v.strip_prefix("/home/").map(|x| x.split('/').next().unwrap().to_owned()).unwrap_or_else(|| v.clone());
            assert!(!out.contains(&core), "round {round}: {v:?} survived in {out:?}");
        }
        // stronger than "the whole value is gone": no digit at all is left outside the markers (the fillers have
        // none), so no piece of a number survives (the `fe80` of an IPv6, the last four digits of a phone), and no
        // `@` either, escaped or not
        let seen = without_markers(&out);
        assert!(!seen.chars().any(|c| c.is_ascii_digit()), "round {round}: a digit survived: {text:?} -> {out:?}");
        assert!(!seen.contains('@') && !seen.contains("u0040"), "round {round}: an e-mail piece survived: {text:?} -> {out:?}");
        assert!(!seen.to_lowercase().contains("fe80"), "round {round}: {text:?} -> {out:?}");
        assert!(s.detect(&out).is_empty(), "round {round}: detected again in {out:?}");
    }
}

/// The stored form: values planted right after `\n` and `\t` inside serialized messages, and inside tool arguments
/// that are themselves a JSON string. Scrubbing must work on the decoded text, not on the escapes.
#[test]
fn planted_values_inside_serialized_messages_never_survive() {
    let s = PiiScrubber::new();
    let mut r = Rng(0x5eed_cafe);
    let glue = ["\n", "\t", "\n\t", "\r\n", " \n"];
    for round in 0..3000 {
        let mut content = String::new();
        let mut values = Vec::new();
        for _ in 0..(1 + r.below(4)) {
            content.push_str(glue[r.below(glue.len() as u64) as usize]);
            let v = planted(&mut r);
            content.push_str(&v);
            values.push(v);
        }
        // a number and a key: a mobile number stored as a JSON number, and a bare CPF used as an object key
        let mobile: serde_json::Value = serde_json::from_str(&format!("{}9{:04}{:04}", 11 + r.below(88), r.below(10000), r.below(10000))).unwrap();
        let cpf_key = bare(&cpf(&mut r));
        values.push(cpf_key.clone());
        values.push(mobile.to_string());
        let args = serde_json::json!({"texto": format!("nota\n{}", values[0]), "contato": mobile, cpf_key: "chave"}).to_string();
        let stored = serde_json::json!({"messages": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "notas__criar", "arguments": args}}]}
        ]})
        .to_string();
        let (out, _) = s.scrub(&stored);
        let decoded: serde_json::Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("round {round}: not JSON after scrub: {e}: {out}"));
        let mut leaves = Vec::new();
        fn walk(v: &serde_json::Value, out: &mut Vec<String>) {
            match v {
                serde_json::Value::String(s) => match serde_json::from_str::<serde_json::Value>(s) {
                    Ok(inner) if inner.is_object() || inner.is_array() => walk(&inner, out),
                    _ => out.push(s.clone()),
                },
                serde_json::Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
                serde_json::Value::Object(o) => o.values().for_each(|x| walk(x, out)),
                _ => {}
            }
        }
        walk(&decoded, &mut leaves);
        // keys and numbers are leaves too
        fn keys_and_numbers(v: &serde_json::Value, out: &mut Vec<String>) {
            match v {
                serde_json::Value::String(s) => {
                    if let Ok(inner) = serde_json::from_str::<serde_json::Value>(s) {
                        if inner.is_object() || inner.is_array() {
                            keys_and_numbers(&inner, out)
                        }
                    }
                }
                serde_json::Value::Number(n) => out.push(n.to_string()),
                serde_json::Value::Array(a) => a.iter().for_each(|x| keys_and_numbers(x, out)),
                serde_json::Value::Object(o) => o.iter().for_each(|(k, x)| {
                    out.push(k.clone());
                    keys_and_numbers(x, out)
                }),
                _ => {}
            }
        }
        keys_and_numbers(&decoded, &mut leaves);
        for leaf in &leaves {
            let seen = without_markers(leaf);
            assert!(!seen.chars().any(|c| c.is_ascii_digit()), "round {round}: a digit survived in {leaf:?} ({stored})");
            assert!(!seen.contains('@'), "round {round}: an e-mail piece survived in {leaf:?} ({stored})");
            for v in &values {
                let core = v.strip_prefix("/home/").map(|x| x.split('/').next().unwrap().to_owned()).unwrap_or_else(|| v.clone());
                assert!(!leaf.contains(&core), "round {round}: {v:?} survived in {leaf:?}");
            }
        }
    }
}

#[test]
fn fuzz_arbitrary_input_is_stable_after_one_pass() {
    let s = PiiScrubber::new();
    let mut r = Rng(42);
    let pool: Vec<char> = "aZ09 .-_@:/\\\"'<>{}[]()+=\n\téçã😀\u{0}\u{202e}ﬃİ".chars().collect();
    for _ in 0..3000 {
        let len = r.below(80) as usize;
        let mut t: String = (0..len).map(|_| pool[r.below(pool.len() as u64) as usize]).collect();
        if r.below(3) == 0 {
            t.push_str(&planted(&mut r));
        }
        let (once, _) = s.scrub(&t);
        let (twice, n) = s.scrub(&once);
        assert_eq!(n, 0, "{t:?} -> {once:?} -> {twice:?}");
        assert_eq!(once, twice);
    }
}
