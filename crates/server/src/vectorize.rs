//! Map a parsed payload into the 14-dim feature vector and quantize to i8.
//!
//! Source of truth: `CONTEXT.md` §4. Sentinel `-1.0` for dims 5 and 6 when
//! `last_transaction` is null is preserved through quantization (-127 in i8).

use crate::json::{known_merchants_contains, Fields};
use rinha_index::DIMS;

const SCALE: f32 = 10_000.0;
const SENTINEL_I16: i16 = -10_000;

#[inline]
fn clamp01(x: f32) -> f32 {
    if x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

/// Computes the 14-dim feature vector (f32, in [-1, 1]) from extracted fields.
#[inline]
pub fn features(f: &Fields<'_>) -> [f32; DIMS] {
    let mut v = [0.0f32; DIMS];
    v[0] = clamp01(f.amount / 10_000.0);
    v[1] = clamp01(f.installments as f32 / 12.0);
    v[2] = if f.customer_avg_amount > 0.0 {
        clamp01((f.amount / f.customer_avg_amount) / 10.0)
    } else {
        0.0
    };

    let (h, dow) = hour_and_dow(f.requested_at);
    v[3] = h as f32 / 23.0;
    v[4] = dow as f32 / 6.0;

    if let Some(last) = &f.last_transaction {
        let minutes = minutes_between(last.timestamp, f.requested_at);
        v[5] = clamp01(minutes / 1440.0);
        v[6] = clamp01(last.km_from_current / 1000.0);
    } else {
        v[5] = -1.0;
        v[6] = -1.0;
    }

    v[7] = clamp01(f.km_from_home / 1000.0);
    v[8] = clamp01(f.tx_count_24h as f32 / 20.0);
    v[9] = if f.is_online { 1.0 } else { 0.0 };
    v[10] = if f.card_present { 1.0 } else { 0.0 };
    v[11] = if known_merchants_contains(f.known_merchants_raw, f.merchant_id) {
        0.0
    } else {
        1.0
    };
    v[12] = mcc_risk(f.merchant_mcc);
    v[13] = clamp01(f.merchant_avg_amount / 10_000.0);
    v
}

/// Quantize an f32 feature vector to i16 at scale 10_000. The corpus is
/// stored at 4-decimal precision, so this round-trip is essentially lossless.
#[inline]
pub fn quantize(v: &[f32; DIMS]) -> [i16; DIMS] {
    let mut q = [0i16; DIMS];
    for d in 0..DIMS {
        let s = (v[d] * SCALE).round();
        q[d] = if s >= i16::MAX as f32 {
            i16::MAX
        } else if s <= i16::MIN as f32 {
            i16::MIN
        } else {
            s as i16
        };
    }
    if v[5] <= -0.9999 {
        q[5] = SENTINEL_I16;
    }
    if v[6] <= -0.9999 {
        q[6] = SENTINEL_I16;
    }
    q
}

#[inline]
fn mcc_risk(mcc: &[u8]) -> f32 {
    match mcc {
        b"4511" => 0.35,
        b"5311" => 0.25,
        b"5411" => 0.15,
        b"5812" => 0.30,
        b"5912" => 0.20,
        b"5944" => 0.45,
        b"5999" => 0.50,
        b"7801" => 0.80,
        b"7802" => 0.75,
        b"7995" => 0.85,
        _ => 0.5,
    }
}

/// Parses an ISO-8601 "YYYY-MM-DDTHH:MM:SSZ" and returns (hour, day_of_week)
/// with Monday=0..Sunday=6.
#[inline]
fn hour_and_dow(ts: &[u8]) -> (u8, u8) {
    if ts.len() < 20 {
        return (0, 0);
    }
    let year = digits4(&ts[0..4]) as u32;
    let month = digits2(&ts[5..7]) as u32;
    let day = digits2(&ts[8..10]) as u32;
    let hour = digits2(&ts[11..13]);
    let dow = day_of_week(year, month, day);
    (hour, dow)
}

#[inline]
fn digits2(b: &[u8]) -> u8 {
    (b[0] - b'0') * 10 + (b[1] - b'0')
}

#[inline]
fn digits4(b: &[u8]) -> u16 {
    (b[0] - b'0') as u16 * 1000
        + (b[1] - b'0') as u16 * 100
        + (b[2] - b'0') as u16 * 10
        + (b[3] - b'0') as u16
}

/// Sakamoto-style day-of-week with Monday=0..Sunday=6.
#[inline]
fn day_of_week(y: u32, m: u32, d: u32) -> u8 {
    // Sakamoto: returns 0=Sun..6=Sat for Gregorian dates.
    const T: [u32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
    let y = if m < 3 { y - 1 } else { y };
    let sunday_first = (y + y / 4 - y / 100 + y / 400 + T[(m - 1) as usize] + d) % 7;
    // Convert: Sunday=0 -> 6, Monday=1 -> 0, ...
    if sunday_first == 0 {
        6
    } else {
        (sunday_first - 1) as u8
    }
}

/// Returns minutes between `a` and `b` (b - a) for ISO-8601 timestamps.
#[inline]
fn minutes_between(a: &[u8], b: &[u8]) -> f32 {
    let ea = epoch_seconds(a);
    let eb = epoch_seconds(b);
    let diff = eb.saturating_sub(ea);
    (diff as f32) / 60.0
}

#[inline]
fn epoch_seconds(ts: &[u8]) -> i64 {
    if ts.len() < 20 {
        return 0;
    }
    let y = digits4(&ts[0..4]) as i64;
    let m = digits2(&ts[5..7]) as i64;
    let d = digits2(&ts[8..10]) as i64;
    let h = digits2(&ts[11..13]) as i64;
    let mi = digits2(&ts[14..16]) as i64;
    let s = digits2(&ts[17..19]) as i64;
    // Days since 1970-01-01 using Howard Hinnant's algorithm.
    let year = if m <= 2 { y - 1 } else { y };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = (year - era * 400) as i64; // [0, 399]
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    let days = era * 146097 + doe - 719468;
    days * 86400 + h * 3600 + mi * 60 + s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dow_known_dates() {
        // 2026-03-11 is a Wednesday.
        assert_eq!(day_of_week(2026, 3, 11), 2);
        // 2026-01-01 is a Thursday.
        assert_eq!(day_of_week(2026, 1, 1), 3);
        // 2024-02-29 is a Thursday.
        assert_eq!(day_of_week(2024, 2, 29), 3);
    }

    #[test]
    fn minutes_basic() {
        let a = b"2026-03-11T14:58:35Z";
        let b = b"2026-03-11T20:23:35Z";
        let m = minutes_between(a, b);
        // 5h 25m = 325 minutes
        assert!((m - 325.0).abs() < 0.5, "got {}", m);
    }

    #[test]
    fn features_sentinel_path() {
        let mut f = crate::json::Fields::default();
        f.amount = 100.0;
        f.installments = 2;
        f.requested_at = b"2026-03-11T18:45:53Z";
        f.customer_avg_amount = 100.0;
        f.tx_count_24h = 1;
        f.merchant_id = b"MERC-001";
        f.merchant_mcc = b"5411";
        f.merchant_avg_amount = 200.0;
        f.is_online = false;
        f.card_present = true;
        f.km_from_home = 5.0;
        f.last_transaction = None;
        let v = features(&f);
        assert_eq!(v[5], -1.0);
        assert_eq!(v[6], -1.0);
        let q = quantize(&v);
        assert_eq!(q[5], -10_000);
        assert_eq!(q[6], -10_000);
    }
}
