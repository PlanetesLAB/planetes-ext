use std::time::Duration;

#[cfg(feature = "time")]
use jiff::{Timestamp, ZonedDateTime};

#[cfg(feature = "time")]
use planetes_ext::time::TIME_FORMAT;
use planetes_ext::time::format_duration;
#[cfg(feature = "time")]
use planetes_ext::time::parse_time;

#[test]
fn test_zero() {
    assert_eq!(format_duration(Duration::ZERO), "0ms");
}

#[test]
fn test_sub_second_millis() {
    assert_eq!(format_duration(Duration::from_micros(999)), "0ms");
    assert_eq!(format_duration(Duration::from_millis(1)), "1ms");
    assert_eq!(format_duration(Duration::from_millis(99)), "99ms");
    assert_eq!(format_duration(Duration::from_millis(999)), "999ms");
}

#[test]
fn test_seconds() {
    assert_eq!(format_duration(Duration::from_secs(1)), "1.0s");
    assert_eq!(format_duration(Duration::from_secs(59)), "59.0s");
    assert_eq!(format_duration(Duration::from_millis(59_999)), "59.9s");
}

#[test]
fn test_minutes() {
    assert_eq!(format_duration(Duration::from_secs(60)), "1m 0s");
    assert_eq!(format_duration(Duration::from_secs(61)), "1m 1s");
    assert_eq!(format_duration(Duration::from_secs(3599)), "59m 59s");
}

#[test]
fn test_hours() {
    assert_eq!(format_duration(Duration::from_secs(3600)), "1h 0m 0s");
    assert_eq!(format_duration(Duration::from_secs(3661)), "1h 1m 1s");
    assert_eq!(format_duration(Duration::from_secs(86_399)), "23h 59m 59s");
}

#[test]
fn test_days() {
    assert_eq!(format_duration(Duration::from_hours(24)), "1d 0h 0m 0s");
    assert_eq!(format_duration(Duration::from_secs(90_061)), "1d 1h 1m 1s");
    assert_eq!(
        format_duration(Duration::from_secs(2 * 86_400 + 3 * 3600 + 4 * 60 + 5)),
        "2d 3h 4m 5s"
    );
}

#[cfg(feature = "time")]
#[test]
fn test_parse_time_round_trip() {
    let now = ZonedDateTime::now();
    let text = now.strftime(TIME_FORMAT).to_string();
    assert_eq!(
        parse_time(&text).map(Timestamp::as_second),
        Some(now.timestamp().as_second())
    );
}

#[cfg(feature = "time")]
#[test]
fn test_parse_time_ignores_trailing_words() {
    assert_eq!(
        parse_time("1970-01-01 12:00:00 UTC +00:00 (pid 42)"),
        parse_time("1970-01-01 12:00:00 UTC +00:00")
    );
}

#[cfg(feature = "time")]
#[test]
fn test_parse_time_rejects_other_text() {
    assert_eq!(parse_time(""), None);
    assert_eq!(parse_time("?"), None);
    assert_eq!(parse_time("1970-01-01 12:00:00 UTC"), None);
    assert_eq!(parse_time("1970-13-01 12:00:00 UTC +00:00"), None);
}
