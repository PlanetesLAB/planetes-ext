//! Formatting helpers for durations and timestamps.

use std::time::Duration;

#[cfg(feature = "time")]
use jiff::Timestamp;

/// Local time with the time zone abbreviation and UTC offset, e.g.
/// `1970-01-01 12:00:00 UTC +00:00`.
pub const TIME_FORMAT: &str = "%Y-%m-%d %H:%M:%S %Z %:z";

/// The instant of a time written with [`TIME_FORMAT`], or `None` if `s` is not
/// such a time.
///
/// The time zone abbreviation is skipped, since the UTC offset fixes the
/// instant, and words after the offset are ignored.
///
/// # Examples
/// ```
/// use planetes_ext::time::parse_time;
///
/// let t = parse_time("1970-01-01 12:00:00 UTC +00:00").unwrap();
/// assert_eq!(t.as_second(), 43_200);
/// assert_eq!(parse_time("1970-01-01 20:00:00 CST +08:00"), Some(t));
/// assert_eq!(parse_time("1970-01-01 12:00:00"), None);
/// ```
#[cfg(feature = "time")]
#[must_use]
pub fn parse_time(s: &str) -> Option<Timestamp> {
    let words: Vec<&str> = s.split_whitespace().collect();
    let [date, time, _, offset, ..] = words.as_slice() else {
        return None;
    };
    jiff::fmt::strtime::parse("%Y-%m-%d %H:%M:%S %:z", format!("{date} {time} {offset}"))
        .and_then(|t| t.to_timestamp())
        .ok()
}

/// Formats a [`Duration`] as a compact human-readable string.
///
/// Durations below one second are shown in whole milliseconds, and durations
/// below one minute in seconds with one decimal place.
/// Longer durations add minutes, hours, and days as needed, always including
/// all smaller units.
///
/// # Examples
/// ```
/// use std::time::Duration;
/// use planetes_ext::time::format_duration;
///
/// assert_eq!(format_duration(Duration::from_millis(500)), "500ms");
/// assert_eq!(format_duration(Duration::from_millis(1500)), "1.5s");
/// assert_eq!(format_duration(Duration::from_secs(61)), "1m 1s");
/// assert_eq!(format_duration(Duration::from_secs(3661)), "1h 1m 1s");
/// assert_eq!(format_duration(Duration::from_secs(90061)), "1d 1h 1m 1s");
/// ```
#[must_use]
pub fn format_duration(d: Duration) -> String {
    let total_secs = d.as_secs();
    let millis = d.subsec_millis();

    if total_secs == 0 {
        format!("{millis}ms")
    } else if total_secs < 60 {
        format!("{total_secs}.{}s", millis / 100)
    } else if total_secs < 3600 {
        let mins = total_secs / 60;
        let secs = total_secs % 60;
        format!("{mins}m {secs}s")
    } else if total_secs < 86400 {
        let hrs = total_secs / 3600;
        let mins = (total_secs % 3600) / 60;
        let secs = total_secs % 60;
        format!("{hrs}h {mins}m {secs}s")
    } else {
        let days = total_secs / 86400;
        let hrs = (total_secs % 86400) / 3600;
        let mins = (total_secs % 3600) / 60;
        let secs = total_secs % 60;
        format!("{days}d {hrs}h {mins}m {secs}s")
    }
}
