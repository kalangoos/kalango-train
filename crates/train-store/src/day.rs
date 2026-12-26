//! The person's local day, and the counters kept per day (how much was dropped today).

use crate::{Result, Store};
use rusqlite::params;
use train_core::time::{NS_PER_DAY, NS_PER_SEC};

fn local_tm(ns: i64) -> Option<libc::tm> {
    let t: libc::time_t = ns.div_euclid(NS_PER_SEC);
    let mut tm = std::mem::MaybeUninit::<libc::tm>::uninit();
    // SAFETY: both pointers are valid for the call; `tm` is only read when localtime_r says it filled it.
    unsafe {
        if libc::localtime_r(&t, tm.as_mut_ptr()).is_null() {
            return None;
        }
        Some(tm.assume_init())
    }
}

/// Local midnight (ns since the epoch) of the day that contains `ns`, right on the days the clock changes too.
pub fn local_day_start(ns: i64) -> i64 {
    let utc = ns - ns.rem_euclid(NS_PER_DAY);
    let Some(mut tm) = local_tm(ns) else {
        return utc;
    };
    tm.tm_hour = 0;
    tm.tm_min = 0;
    tm.tm_sec = 0;
    tm.tm_isdst = -1;
    // SAFETY: `tm` was filled by localtime_r and is ours.
    match unsafe { libc::mktime(&mut tm) } {
        -1 => utc,
        s => s * NS_PER_SEC,
    }
}

/// The local date of `ns` as a number, `20261218`.
pub fn local_date(ns: i64) -> i64 {
    local_tm(ns).map_or(0, |t| {
        (i64::from(t.tm_year) + 1900) * 10_000
            + (i64::from(t.tm_mon) + 1) * 100
            + i64::from(t.tm_mday)
    })
}

impl Store {
    /// Adds to the counters of one local day ([`local_date`]).
    pub fn add_daily_counters(&self, date: i64, deltas: &[(&str, i64)]) -> Result<()> {
        let mut st = self.conn.prepare_cached(
            "INSERT INTO daily_counters(day,name,value) VALUES(?1,?2,?3)
             ON CONFLICT(day,name) DO UPDATE SET value=value+excluded.value",
        )?;
        for (k, v) in deltas.iter().filter(|d| d.1 != 0) {
            st.execute(params![date, k, v])?;
        }
        Ok(())
    }

    /// One counter of one local day.
    pub fn daily_counter(&self, date: i64, name: &str) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COALESCE(SUM(value),0) FROM daily_counters WHERE day=?1 AND name=?2",
            params![date, name],
            |r| r.get(0),
        )?)
    }

    /// Traces (not spans) that started in the local day that contains `ns`.
    pub fn traces_in_day(&self, ns: i64) -> Result<i64> {
        let from = local_day_start(ns);
        // a day and a half after midnight is in the next day, also when this one has 23 or 25 hours
        let to = local_day_start(from + NS_PER_DAY + NS_PER_DAY / 2);
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM traces WHERE start_ns >= ?1 AND start_ns < ?2",
            [from, to],
            |r| r.get(0),
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_day_starts_at_local_midnight() {
        let now = train_core::time::now_ns();
        let d = local_day_start(now);
        assert!(d <= now && now - d < 25 * 3600 * NS_PER_SEC);
        assert_eq!(local_day_start(d), d);
        assert_eq!(local_date(d), local_date(now));
        assert_ne!(local_date(d - 1), local_date(now));
    }
}
