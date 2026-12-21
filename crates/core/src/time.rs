//! Clock helpers without extra crates. Local time = UTC + a fixed offset in minutes (EBBI_TZ_OFFSET_MIN).

use anyhow::{Result, anyhow, bail};

pub fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

/// Civil-from-days (Howard Hinnant).
fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `YYYY-MM-DD HH:MM` in local time.
pub fn format(ts: i64, offset_min: i64) -> String {
    let local = ts + offset_min * 60;
    let (days, rem) = (local.div_euclid(86_400), local.rem_euclid(86_400));
    let (y, m, d) = civil(days);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}", rem / 3600, rem % 3600 / 60)
}

/// `+07:00` style label of the offset.
pub fn offset_label(offset_min: i64) -> String {
    let sign = if offset_min < 0 { '-' } else { '+' };
    let a = offset_min.abs();
    format!("UTC{sign}{:02}:{:02}", a / 60, a % 60)
}

/// Parses local `YYYY-MM-DD HH:MM` (also with `T` between date and time) into a unix timestamp.
pub fn parse(text: &str, offset_min: i64) -> Result<i64> {
    let nums: Vec<i64> = text
        .trim()
        .split(|c: char| !c.is_ascii_digit())
        .filter(|p| !p.is_empty())
        .map(|p| p.parse::<i64>().map_err(|_| anyhow!("bad number in `{text}`")))
        .collect::<Result<_>>()?;
    if nums.len() < 5 { bail!("time must look like `YYYY-MM-DD HH:MM`, got `{text}`"); }
    let (y, m, d, h, min) = (nums[0], nums[1], nums[2], nums[3], nums[4]);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) || !(0..24).contains(&h) || !(0..60).contains(&min) {
        bail!("date or time out of range in `{text}`");
    }
    Ok(days_from_civil(y, m, d) * 86_400 + h * 3600 + min * 60 - offset_min * 60)
}
