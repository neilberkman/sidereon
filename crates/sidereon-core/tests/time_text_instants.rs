#![cfg(sidereon_repo_tests)]
//! Text of instants whose binary64 day fraction is not exact: seconds next to
//! midnight, a leap-second day, and a sweep of random instants. Each text has
//! to state the instant itself, neither microseconds beside it nor the second
//! before it, whichever representation holds the instant and whichever writer
//! prints it.

use std::fmt::Write as _;

use sidereon_core::astro::omm;
use sidereon_core::astro::time::{
    decode_ccsds_cds, encode_ccsds_cds, instant_from_calendar, instant_from_julian_date_split,
    instant_from_unix_microseconds, instant_from_unix_nanoseconds, instant_from_unix_seconds,
    instant_to_rounded_unix_microseconds, CcsdsCdsTime, CdsDayWidth, CdsEpoch,
    CdsSubmillisResolution, Instant, Iso8601Options, LeapSecondHandling, TimeRounding, TimeScale,
};
use sidereon_core::atmosphere::Ionex;
use sidereon_core::ephemeris::{Sp3, Sp3WriteError};
use sidereon_core::ntrip::{format_gga, GgaPosition};
use sidereon_core::observation_qc::{observation_qc, render_text};
use sidereon_core::rinex::clock::RinexClock;
use sidereon_core::rinex::observations::RinexObs;

/// Days from 1970-01-01 to midnight of the dates, and the second of day.
const INSTANTS: [(&str, i64, i64); 7] = [
    ("2016-12-31T23:59:59", 17_166, 86_399),
    ("2016-12-30T23:59:59", 17_165, 86_399),
    ("2016-12-31T12:00:00", 17_166, 43_200),
    ("2007-10-03T05:30:00", 13_789, 19_800),
    ("1999-12-31T23:59:59", 10_956, 86_399),
    ("2027-06-01T00:00:00", 20_970, 0),
    // The product of this day fraction and 86,400 is less than 11.
    ("2026-06-17T00:00:11", 20_621, 11),
];

type Civil = [i64; 6];

/// Civil fields of a Unix second, found by counting whole years and months.
fn civil(unix_s: i64) -> Civil {
    let leap = |y: i64| (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let (mut day, second) = (unix_s.div_euclid(86_400), unix_s.rem_euclid(86_400));
    let mut year = 1970;
    while day >= 365 + i64::from(leap(year)) {
        day -= 365 + i64::from(leap(year));
        year += 1;
    }
    let february = 28 + i64::from(leap(year));
    let mut month = 1;
    for length in [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if day < length {
            break;
        }
        day -= length;
        month += 1;
    }
    let (hour, minute) = (second / 3_600, second / 60 % 60);
    [year, month, day + 1, hour, minute, second % 60]
}

/// `YYYY-MM-DDThh:mm:ss` with the first `digits` of the six digits of `micros`.
fn text(unix_s: i64, micros: i64, digits: usize) -> String {
    let [y, mo, d, h, mi, s] = civil(unix_s);
    let mut out = format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}");
    if digits > 0 {
        let _ = write!(out, ".{}", &format!("{micros:06}")[..digits]);
    }
    out
}

/// The instant in every representation a caller can hold it in.
fn representations(unix_s: i64, micros: i64) -> Vec<(&'static str, Instant)> {
    let scale = TimeScale::Utc;
    let [y, mo, d, h, mi, s] = civil(unix_s);
    let (day, second) = (unix_s.div_euclid(86_400), unix_s.rem_euclid(86_400));
    let unix_us = unix_s * 1_000_000 + micros;
    let fraction = |us: i64| us as f64 / 86_400.0e6;
    let us_of_day = second * 1_000_000 + micros;
    let midnight = 2_440_587.5 + day as f64;
    let parsed = |text: &str| Instant::parse_iso8601(text, scale, Iso8601Options::default());
    let mut all = vec![
        ("text", parsed(&(text(unix_s, micros, 6) + "Z")).unwrap()),
        (
            "calendar",
            instant_from_calendar(
                scale,
                y as i32,
                mo as u8,
                d as u8,
                h as u8,
                mi as u8,
                s as f64 + micros as f64 / 1.0e6,
            )
            .unwrap(),
        ),
        (
            "Unix microseconds",
            instant_from_unix_microseconds(scale, unix_us).unwrap(),
        ),
        (
            "Unix nanoseconds",
            instant_from_unix_nanoseconds(scale, i128::from(unix_us) * 1_000).unwrap(),
        ),
        (
            "split at midnight",
            instant_from_julian_date_split(scale, midnight, fraction(us_of_day)).unwrap(),
        ),
        (
            "split at noon",
            instant_from_julian_date_split(
                scale,
                midnight + 0.5,
                fraction(us_of_day - 43_200_000_000),
            )
            .unwrap(),
        ),
    ];
    if micros == 0 {
        all.push((
            "Unix seconds",
            instant_from_unix_seconds(scale, unix_s).unwrap(),
        ));
    }
    let split = all[0].1;
    let mjd = split.mjd_split().unwrap();
    all.push(("MJD", Instant::from_mjd_split(mjd).unwrap()));
    let gps_days = split.gps_coord_days().unwrap();
    all.push(("GPS days", Instant::from_gps_coord_days(gps_days).unwrap()));
    let gps_seconds = split.gps_coord_seconds_split().unwrap();
    all.push((
        "GPS seconds",
        Instant::from_gps_coord_seconds_split(gps_seconds).unwrap(),
    ));
    for (name, instant) in [("CCSDS of text", split), ("CCSDS of count", all[2].1)] {
        let code: CcsdsCdsTime = instant
            .to_ccsds_cds(
                CdsEpoch::Standard1958,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::Microseconds,
            )
            .unwrap();
        let wire = encode_ccsds_cds(code, true).unwrap();
        let decoded = decode_ccsds_cds(&wire, None, None).unwrap();
        all.push((name, Instant::from_ccsds_cds(decoded).unwrap()));
    }
    all
}

fn cases() -> impl Iterator<Item = (&'static str, i64)> {
    INSTANTS.into_iter().map(|(label, day, second)| {
        let unix_s = day * 86_400 + second;
        assert_eq!(text(unix_s, 0, 0), label);
        (label, unix_s)
    })
}

#[test]
fn iso_text_states_the_instant_at_every_precision() {
    for (label, unix_s) in cases() {
        for (name, instant) in representations(unix_s, 0) {
            let text = format!("{label} from {name}");
            assert_eq!(
                instant.to_iso8601(0).unwrap(),
                format!("{label}Z"),
                "{name}"
            );
            for digits in [3_u8, 6] {
                let zeros = "0".repeat(usize::from(digits));
                let want = format!("{label}.{zeros}Z");
                assert_eq!(instant.to_iso8601(digits).unwrap(), want, "{text}");
            }
            // A split at noon has its own rounding, a few picoseconds away.
            if name != "split at noon" {
                let full = instant.to_iso8601_full_precision().unwrap();
                assert_eq!(full, format!("{label}Z"), "{text}");
            }
        }
    }
}

#[test]
fn random_instants_go_to_text_and_back() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut below = |limit: i64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % limit as u64) as i64
    };
    for case in 0..20_000 {
        // 1972 to 2100; a quarter of the instants in the last second of a day.
        let day = 730 + below(46_751);
        let second = if case % 4 == 0 { 86_399 } else { below(86_400) };
        let unix_s = day * 86_400 + second;
        let digits = [0, 3, 6][case % 3];
        let unit = 10_i64.pow(6 - digits as u32);
        let micros = below(1_000_000) / unit * unit;
        let want = text(unix_s, micros, digits) + "Z";
        for (name, instant) in representations(unix_s, micros) {
            let got = instant.to_iso8601(digits as u8).unwrap();
            assert_eq!(got, want, "from {name}");
            let back =
                Instant::parse_iso8601(&got, TimeScale::Utc, Iso8601Options::default()).unwrap();
            let count = |instant: Instant| {
                instant_to_rounded_unix_microseconds(
                    instant,
                    TimeRounding::Nearest,
                    LeapSecondHandling::Refuse,
                )
                .unwrap()
            };
            assert_eq!(
                count(back),
                unix_s * 1_000_000 + micros,
                "{want} from {name}"
            );
        }
    }
}

const SP3_UTC: &str = "\
#cP2020  6 24  0  0  0.00000000       1 ORBIT IGS14 FIT  TST
## 2111 259200.00000000   900.00000000 59024 0.0000000000000
+    1   G01  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
%c G  cc UTC ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc
%f  1.2500000  1.025000000  0.00000000000  0.000000000000000
%f  0.0000000  0.000000000  0.00000000000  0.000000000000000
%i    0    0    0    0      0      0      0      0         0
%i    0    0    0    0      0      0      0      0         0
/* TEST
*  2020  6 24  0  0  0.00000000
PG01  15000.000000 -20000.000000   5000.000000    123.456789
EOF
";

#[test]
fn sp3_and_clock_records_state_the_instant() {
    let product = Sp3::parse(SP3_UTC.as_bytes()).unwrap();
    for (label, unix_s) in cases() {
        let [y, mo, d, h, mi, s] = civil(unix_s);
        for (name, instant) in representations(unix_s, 0) {
            let name = format!("{label} from {name}");
            let mut product = product.clone();
            product.epochs[0] = instant;
            let rows = vec![("G01".to_string(), vec![(instant, 1.0e-6)])];
            let clock = RinexClock::from_instant_series_rows(TimeScale::Utc, rows).unwrap();
            // The rounding of a split at noon can be a few picoseconds beside the
            // second. Each writer states the second or refuses such an instant.
            let noon = name.contains("noon");
            match product.to_sp3_string() {
                Err(Sp3WriteError::EpochNotRestatable { .. }) if noon => {}
                written => {
                    let written = written.unwrap();
                    let fields = format!("{y:4} {mo:2} {d:2} {h:2} {mi:2} {s:2}.00000000");
                    let first = written.starts_with(&format!("#cP{fields} "));
                    let record = written.contains(&format!("\n*  {fields}\n"));
                    assert!(first && record, "{name}: {written}");
                }
            }
            match clock.to_rinex_string() {
                Err(error) if noon => {
                    let refused = error.to_string();
                    assert!(refused.contains("cannot restate"), "{name}: {refused}");
                }
                written => {
                    let written = written.unwrap();
                    let fields = format!("{y:4} {mo:02} {d:02} {h:02} {mi:02} {s:2}.000000");
                    let line = written.lines().find(|line| line.starts_with("AS G01"));
                    assert!(line.unwrap().contains(&fields), "{name}: {written}");
                }
            }
        }
    }
}

#[test]
fn observation_files_and_reports_state_the_instant() {
    for (label, unix_s) in cases() {
        let [y, mo, d, h, mi, s] = civil(unix_s);
        let source = format!(
            "{:60}{}\n{:60}{}\n{:60}{}\n{:60}{}\n> {y:04} {mo:02} {d:02} {h:02} {mi:02} \
             {s:2}.0000000  0  1\nG01  20000000.000\n",
            "     3.05           OBSERVATION DATA    G (GPS)",
            "RINEX VERSION / TYPE",
            "G    1 C1C",
            "SYS / # / OBS TYPES",
            format!("{y:6}{mo:6}{d:6}{h:6}{mi:6}{s:5}.0000000     GPS"),
            "TIME OF FIRST OBS",
            "",
            "END OF HEADER",
        );
        let obs = RinexObs::parse(&source).unwrap();
        let written = obs.to_rinex_string().unwrap();
        let epoch = format!("> {y:04} {mo:02} {d:02} {h:02} {mi:02} {s:2}.0000000");
        let first = format!("{y:6}{mo:6}{d:6}{h:6}{mi:6}{s:5}.0000000");
        assert!(written.contains(&epoch), "{label}: {written}");
        assert!(written.contains(&first), "{label}: {written}");
        let report = render_text(&observation_qc(&obs));
        let stated = label.replace('T', " ") + ".0000000 GPS";
        assert!(report.contains(&stated), "{label}: {report}");
    }
}

#[test]
fn ionex_maps_state_the_instant() {
    let source = include_str!("fixtures/ionex/spec_example_2d.inx");
    let record = |c: Civil| {
        c.iter()
            .map(|field| format!("{field:6}"))
            .collect::<String>()
    };
    let (first, last) = (
        record([1995, 10, 15, 0, 0, 0]),
        record([1995, 10, 15, 6, 0, 0]),
    );
    for (label, unix_s) in cases() {
        let new = [unix_s, unix_s + 21_600].map(|second| record(civil(second)));
        let text = source.replace(&first, "@1").replace(&last, "@2");
        let text = text.replace("@1", &new[0]).replace("@2", &new[1]);
        let written = Ionex::parse_str(&text).unwrap().to_ionex_string().unwrap();
        let epochs: Vec<&str> = written
            .lines()
            .filter(|line| line.contains("EPOCH OF"))
            .collect();
        assert!(epochs.len() >= 4, "{label}: {written}");
        assert!(epochs[0].starts_with(&new[0]) && epochs[1].starts_with(&new[1]));
        for pair in epochs[2..].chunks(2) {
            assert!(pair[0].starts_with(&new[0]), "{label}: {written}");
            assert!(pair[1].starts_with(&new[1]), "{label}: {written}");
        }
    }
}

#[test]
fn omm_encodings_state_the_instant() {
    let source = include_str!("fixtures/omm/25544.kvn");
    for (label, _) in cases() {
        for (digits, printed) in [("", ".000000"), (".000", ".000000"), (".000001", ".000001")] {
            let text = source.replace("2026-06-17T04:32:52.099296", &format!("{label}{digits}"));
            let message = omm::parse_kvn(&text).unwrap();
            let stated = format!("{label}{printed}");
            for written in [
                omm::encode_kvn_lenient(&message).unwrap(),
                omm::encode_xml_lenient(&message).unwrap(),
                omm::encode_json(&message).unwrap(),
                omm::encode_csv(std::slice::from_ref(&message)).unwrap(),
            ] {
                assert!(written.contains(&stated), "{label}: {written}");
            }
        }
    }
}

#[test]
fn gga_times_of_day_state_every_centisecond() {
    let position = GgaPosition::default();
    for centis in (0..8_640_000_u32).step_by(7).chain(8_639_900..8_640_000) {
        let sentence = format_gga(&position, f64::from(centis) / 100.0).unwrap();
        let (second, hundredths) = (centis / 100, centis % 100);
        let time = format!(
            "$GPGGA,{:02}{:02}{:02}.{hundredths:02},",
            second / 3_600,
            second / 60 % 60,
            second % 60
        );
        let sentence = String::from_utf8(sentence).unwrap();
        assert!(sentence.starts_with(&time), "{sentence} is not {time}");
    }
}
