//! Tempo em nanossegundos desde a época Unix (`i64`, como o armazém) e formato ISO 8601 UTC.

pub type Nanos = i64;

pub const NS_PER_SEC: i64 = 1_000_000_000;
pub const NS_PER_DAY: i64 = 86_400 * NS_PER_SEC;

pub fn now_ns() -> Nanos {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_nanos()).unwrap_or(i64::MAX),
        Err(_) => 0,
    }
}

/// Converte `u64` do OTLP para `i64` sem estourar.
pub fn clamp_u64(v: u64) -> Nanos {
    i64::try_from(v).unwrap_or(i64::MAX)
}

// Algoritmo de Howard Hinnant (datas civis <-> dias desde 1970).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = if m > 2 { m - 3 } else { m + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `2025-10-09T08:53:20.123456789Z`
pub fn to_iso(ns: Nanos) -> String {
    let secs = ns.div_euclid(NS_PER_SEC);
    let frac = ns.rem_euclid(NS_PER_SEC);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{frac:09}Z",
        sod / 3600,
        sod % 3600 / 60,
        sod % 60
    )
}

/// Aceita `YYYY-MM-DDTHH:MM:SS[.f…](Z|+00:00)`; outros fusos são recusados.
pub fn from_iso(s: &str) -> Option<Nanos> {
    let b = s.as_bytes();
    if b.len() < 20 || !s.is_ascii() {
        return None;
    }
    let num = |a: usize, z: usize| -> Option<i64> { s.get(a..z)?.parse::<i64>().ok() };
    if b[4] != b'-'
        || b[7] != b'-'
        || !(b[10] == b'T' || b[10] == b' ')
        || b[13] != b':'
        || b[16] != b':'
    {
        return None;
    }
    let (y, mo, d) = (num(0, 4)?, num(5, 7)?, num(8, 10)?);
    let (h, mi, se) = (num(11, 13)?, num(14, 16)?, num(17, 19)?);
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || se > 60 {
        return None;
    }
    let mut i = 19;
    let mut frac: i64 = 0;
    if b[i] == b'.' {
        let st = i + 1;
        i = st;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let digits = &s[st..i];
        if digits.is_empty() {
            return None;
        }
        let cut = &digits[..digits.len().min(9)];
        frac = cut.parse::<i64>().ok()? * 10i64.pow(9 - cut.len() as u32);
    }
    let rest = &s[i..];
    if rest != "Z" && rest != "+00:00" && rest != "z" {
        return None;
    }
    let days = days_from_civil(y, mo as u32, d as u32);
    days.checked_mul(86_400)?
        .checked_add(h * 3600 + mi * 60 + se)?
        .checked_mul(NS_PER_SEC)?
        .checked_add(frac)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_roundtrip() {
        for ns in [
            0,
            1_760_000_000_123_456_789,
            -1,
            951_782_400_000_000_000,
            4_102_444_800 * NS_PER_SEC,
        ] {
            assert_eq!(from_iso(&to_iso(ns)), Some(ns), "{ns}");
        }
        assert_eq!(to_iso(0), "1970-01-01T00:00:00.000000000Z");
        assert_eq!(
            from_iso("2025-10-09T08:53:20Z"),
            Some(1_760_000_000 * NS_PER_SEC)
        );
        assert!(from_iso("lixo").is_none());
        assert!(from_iso("2025-13-09T08:53:20Z").is_none());
    }
}
