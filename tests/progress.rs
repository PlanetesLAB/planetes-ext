use std::panic;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use planetes_ext::progress::{Counter, Progress, Snapshot, Throttle};
use planetes_ext::progress::{format_count, format_eta, report_while};

#[test]
fn test_every_percent() {
    let due = |total: usize| -> Vec<usize> {
        let progress = Progress::new("test", "items", total).every_percent(10);
        (0..total)
            .filter(|&before| progress.due(before, before + 1, Duration::from_hours(1)))
            .map(|before| before + 1)
            .collect()
    };
    assert_eq!(due(300), [30, 60, 90, 120, 150, 180, 210, 240, 270, 300]);
    // A step of 31 items; the last item still prints a line.
    assert_eq!(due(301), [31, 62, 93, 124, 155, 186, 217, 248, 279, 301]);
    assert_eq!(due(5), [1, 2, 3, 4, 5]);
}

#[test]
fn test_format_count() {
    assert_eq!(format_count(0), "0");
    assert_eq!(format_count(999), "999");
    assert_eq!(format_count(1_000), "1k");
    assert_eq!(format_count(1_234), "1.2k");
    assert_eq!(format_count(999_949), "999.9k");
    assert_eq!(format_count(999_950), "1M");
    assert_eq!(format_count(1_500_000), "1.5M");
    assert_eq!(format_count(4_000_000), "4M");
}

#[test]
fn test_format_eta() {
    assert_eq!(format_eta(None), "unknown");
    assert_eq!(format_eta(Some(Duration::ZERO)), "0s");
    assert_eq!(format_eta(Some(Duration::from_millis(499))), "0s");
    assert_eq!(format_eta(Some(Duration::from_millis(500))), "1s");
    assert_eq!(format_eta(Some(Duration::from_secs(42))), "42s");
    assert_eq!(format_eta(Some(Duration::from_millis(59_600))), "1m 00s");
    assert_eq!(format_eta(Some(Duration::from_secs(185))), "3m 05s");
    assert_eq!(format_eta(Some(Duration::from_secs(3_599))), "59m 59s");
    assert_eq!(format_eta(Some(Duration::from_secs(3_600))), "1h 00m");
    assert_eq!(format_eta(Some(Duration::from_mins(127))), "2h 07m");
}

#[test]
fn test_snapshot_percent_and_eta() {
    let zero_work = Snapshot {
        finished: 0,
        total: 0,
        worked: 0,
        work: 0,
        initial: 0,
        elapsed: Duration::from_secs(1),
    };
    assert!((zero_work.percent() - 100.0).abs() < 1e-12);
    assert_eq!(zero_work.eta(), Some(Duration::ZERO));
    assert_eq!(zero_work.eta_string(), "0s");

    let no_progress = Snapshot {
        finished: 0,
        total: 100,
        worked: 0,
        work: 100,
        initial: 0,
        elapsed: Duration::from_secs(10),
    };
    assert_eq!(no_progress.eta(), None);
    assert_eq!(no_progress.eta_string(), "unknown");

    let resumed = Snapshot {
        finished: 60,
        total: 100,
        worked: 60,
        work: 100,
        initial: 50,
        elapsed: Duration::from_secs(10),
    };
    assert!((resumed.percent() - 60.0).abs() < 1e-12);
    // 10 units done in 10s -> 40 remaining take 40s.
    assert_eq!(resumed.eta(), Some(Duration::from_secs(40)));
    assert_eq!(resumed.eta_string(), "40s");
}

#[test]
fn test_counter_and_resumed() {
    let counter = Counter::new(100).resumed(40);
    assert_eq!(counter.inc(5), (40, 45));
    let snap = counter.snapshot();
    assert_eq!(snap.finished, 45);
    assert_eq!(snap.worked, 45);
    assert_eq!(snap.initial, 40);
    assert_eq!(snap.remaining_work(), 55);
}

#[test]
fn test_counter_dual_work() {
    let counter = Counter::with_work(10, 50);
    assert_eq!(counter.add(1, 0), (0, 0));
    assert_eq!(counter.add(1, 1), (0, 1));
    let snap = counter.snapshot();
    assert_eq!(snap.finished, 1);
    assert_eq!(snap.worked, 2);
    assert!((snap.percent() - 4.0).abs() < 1e-12);
}

#[test]
fn test_throttle_heartbeat_only() {
    let throttle = Throttle::heartbeat(Duration::from_secs(60));
    assert!(!throttle.check(0, 1, Duration::from_secs(59)));
    assert!(throttle.check(1, 2, Duration::from_secs(60)));
    assert!(!throttle.check(2, 3, Duration::from_secs(119)));
    assert!(throttle.check(3, 4, Duration::from_secs(120)));
}

#[test]
fn test_throttle_every_resets_heartbeat() {
    let throttle = Throttle::heartbeat(Duration::from_secs(60)).every(10);
    assert!(!throttle.check(0, 9, Duration::from_secs(50)));
    // Crossing 10 fires and resets last to 50s.
    assert!(throttle.check(9, 10, Duration::from_secs(50)));
    // 60s total is only 10s since last report, so heartbeat does not fire yet.
    assert!(!throttle.check(10, 11, Duration::from_secs(60)));
    // 110s is 60s after 50s -> heartbeat fires.
    assert!(throttle.check(11, 12, Duration::from_secs(110)));
}

#[test]
fn test_progress_format_line_raw_and_compact() {
    let snap = Snapshot {
        finished: 1_234,
        total: 4_000_000,
        worked: 2_000_000,
        work: 4_000_000,
        initial: 0,
        elapsed: Duration::from_secs(185),
    };
    let raw = Progress::new("kappa", "wavelengths", 4_000_000);
    assert_eq!(
        raw.format_line(snap),
        "kappa: 1234/4000000 wavelengths (50%), eta 3m 05s"
    );
    let compact = Progress::new("mcrt", "photons", 4_000_000).compact_counts();
    assert_eq!(
        compact.format_line(snap),
        "mcrt: 1.2k/4M photons (50%), eta 3m 05s"
    );
}

#[test]
fn test_report_while_start_tick_end() {
    let ticks = AtomicUsize::new(0);
    let value = report_while(
        Duration::from_millis(20),
        || {
            ticks.fetch_add(1, Ordering::Relaxed);
        },
        || {
            thread::sleep(Duration::from_millis(55));
            7
        },
    );
    assert_eq!(value, 7);
    // At least start + 1 periodic tick + end.
    assert!(ticks.load(Ordering::Relaxed) >= 3);
}

#[test]
fn test_report_while_stops_on_panic() {
    let ticks = AtomicUsize::new(0);
    let result = panic::catch_unwind(|| {
        report_while(
            Duration::from_secs(60),
            || {
                ticks.fetch_add(1, Ordering::Relaxed);
            },
            || -> () {
                panic!("boom");
            },
        );
    });
    assert!(result.is_err());
    // Start report ran, background thread exited without waiting 60s, end report skipped.
    assert_eq!(ticks.load(Ordering::Relaxed), 1);
}
