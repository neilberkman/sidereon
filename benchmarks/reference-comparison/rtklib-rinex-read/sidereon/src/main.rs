//! Sidereon RINEX observation and navigation parsing, one file per call, on the
//! files `rtklib_rinex_read.c` gives RTKLIB `readrnx`. Each call reads the file
//! into a string, parses it and drops the result.
//!
//! Measurements:
//! - `obs`: `rinex::observations::RinexObs::parse`;
//! - `nav`: `rinex::nav::parse_nav_file`, every record of the file;
//! - `nav-store`: `ephemeris::BroadcastEphemeris::from_nav`, the parsed records
//!   arranged for ephemeris evaluation.
//!
//! usage:
//!   sidereon_rinex_read warm obs|nav|nav-store <path> <warmup> <min> <max> <min_ms>
//!   sidereon_rinex_read cold obs|nav|nav-store <path>
//!   sidereon_rinex_read dump obs|nav <path> <output>
//!
//! `dump obs` writes one line per stated observable of every satellite record:
//! `<epoch> <sat> <code> <value bits|-> <lli|-> <ssi|->`; `dump nav` writes the
//! decoded ephemeris record count of each system, with undecoded blocks under
//! `undecoded` and non-ephemeris frames under `other`.

#[path = "../../../common/timing.rs"]
mod timing;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;

use sidereon_core::ephemeris::BroadcastEphemeris;
use sidereon_core::rinex::nav::{parse_nav_file, NavItem};
use sidereon_core::rinex::observations::RinexObs;

fn read(path: &str) -> String {
    std::fs::read_to_string(path).expect("read file")
}

fn call(what: &str, path: &str) -> usize {
    match what {
        "obs" => {
            let parsed = RinexObs::parse(&read(path)).expect("parse observation file");
            black_box(&parsed).epochs().len()
        }
        "nav" => {
            let parsed = parse_nav_file(&read(path)).expect("parse navigation file");
            black_box(&parsed).entries.len()
        }
        "nav-store" => {
            let store = BroadcastEphemeris::from_nav(&read(path)).expect("navigation store");
            black_box(&store).records().len()
        }
        other => panic!("unknown measurement {other}"),
    }
}

fn dump_obs(path: &str, output: &str) {
    let obs = RinexObs::parse(&read(path)).expect("parse observation file");
    let mut out = String::new();
    for epoch in obs.epochs() {
        let Some(t) = epoch.epoch.filter(|_| epoch.flag <= 1) else {
            continue;
        };
        let label = format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:010.7}",
            t.year, t.month, t.day, t.hour, t.minute, t.second
        );
        for (sat, values) in &epoch.sats {
            let codes = obs.obs_codes(sat.system).expect("observation codes");
            for (code, value) in codes.iter().zip(values) {
                if value.value.is_none() && value.lli.is_none() && value.ssi.is_none() {
                    continue;
                }
                let field = |v: Option<u8>| v.map_or("-".to_string(), |v| v.to_string());
                writeln!(
                    out,
                    "{label} {sat} {code} {} {} {}",
                    value
                        .value
                        .map_or("-".to_string(), |v| format!("{:016x}", v.to_bits())),
                    field(value.lli),
                    field(value.ssi)
                )
                .unwrap();
            }
        }
    }
    std::fs::write(output, out).expect("write dump");
}

fn dump_nav(path: &str, output: &str) {
    let file = parse_nav_file(&read(path)).expect("parse navigation file");
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for entry in &file.entries {
        let key = match &entry.item {
            NavItem::Ephemeris(record) => record.satellite_id.system.letter().to_string(),
            NavItem::Glonass(record) => record.satellite_id.system.letter().to_string(),
            NavItem::Sbas(record) => record.satellite_id.system.letter().to_string(),
            NavItem::Undecoded(_) => "undecoded".to_string(),
            NavItem::SystemTimeOffset(_)
            | NavItem::EarthOrientation(_)
            | NavItem::Ionosphere(_) => "other".to_string(),
        };
        *counts.entry(key).or_default() += 1;
    }
    let mut out = String::new();
    for (system, count) in counts {
        writeln!(out, "{system} {count}").unwrap();
    }
    std::fs::write(output, out).expect("write dump");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("warm") if args.len() == 8 => {
            let plan = timing::Plan::from_args(&args[4..8]);
            let (what, path) = (args[2].clone(), args[3].clone());
            let mut check = 0usize;
            timing::measure(&what, 1, plan, |_| check += call(&what, &path));
            eprintln!("checksum {check}");
        }
        Some("cold") if args.len() == 4 => {
            eprintln!("checksum {}", call(&args[2], &args[3]));
        }
        Some("dump") if args.len() == 5 && args[2] == "obs" => dump_obs(&args[3], &args[4]),
        Some("dump") if args.len() == 5 && args[2] == "nav" => dump_nav(&args[3], &args[4]),
        _ => {
            eprintln!("usage: see the header of src/main.rs");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const V3_HEADER: &str = concat!(
        "     3.04           N: GNSS NAV DATA    M: MIXED            RINEX VERSION / TYPE\n",
        "                                                            END OF HEADER\n",
    );

    const V4_HEADER: &str = concat!(
        "     4.00           N: GNSS NAV DATA    M: MIXED            RINEX VERSION / TYPE\n",
        "                                                            END OF HEADER\n",
    );

    const VALID_G02: &str = concat!(
        "G02 2022 06 08 10 00 00-6.528543308377E-04 3.410605131648E-13 0.000000000000E+00\n",
        "     9.600000000000E+01 3.384375000000E+01 4.106242470052E-09-2.157708626665E+00\n",
        "     1.812353730202E-06 2.041313482914E-02 9.221956133842E-06 5.153679471970E+03\n",
        "     2.952000000000E+05 3.594905138016E-07 2.277502707678E+00 2.756714820862E-07\n",
        "     9.659928182326E-01 2.033437500000E+02-1.414485730254E+00-7.679605600684E-09\n",
        "     5.857386840816E-11 1.000000000000E+00 2.213000000000E+03 0.000000000000E+00\n",
        "     2.800000000000E+00 0.000000000000E+00-1.769512891769E-08 9.600000000000E+01\n",
        "     2.880180000000E+05 4.000000000000E+00\n",
    );

    const VALID_R01: &str = concat!(
        "R01 2020 06 24 23 15 00 6.355904042721e-05 0.000000000000e+00 3.420000000000e+05\n",
        "     1.090894238281e+04 1.407806396484e+00-1.862645149231e-09 0.000000000000e+00\n",
        "    -2.885726074219e+03 2.795855522156e+00-0.000000000000e+00 1.000000000000e+00\n",
        "     2.288353955078e+04-3.169984817505e-01-2.793967723846e-09 0.000000000000e+00\n",
    );

    const VALID_S20: &str = concat!(
        "S20 2020 06 25 00 01 36 1.117587089539e-08 0.000000000000e+00 3.456960000000e+05\n",
        "     4.063093080000e+04 1.200000000000e-03 1.000000000000e-07 0.000000000000e+00\n",
        "    -1.126480640000e+04-2.400000000000e-03 0.000000000000e+00 4.000000000000e+00\n",
        "     2.000000000000e+01 1.000000000000e-04 0.000000000000e+00 2.200000000000e+01\n",
    );

    fn run_dump_nav(contents: &str) -> String {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sidereon-rinex-read-test-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let nav_path = dir.join("input.rnx");
        let out_path = dir.join("counts.txt");
        std::fs::write(&nav_path, contents).expect("write temp nav");
        dump_nav(
            nav_path.to_str().expect("utf-8 nav path"),
            out_path.to_str().expect("utf-8 out path"),
        );
        let output = std::fs::read_to_string(&out_path).expect("read dump");
        let _ = std::fs::remove_dir_all(&dir);
        output
    }

    #[test]
    fn dump_nav_counts_decoded_ephemeris_records_by_system() {
        let nav = format!("{V3_HEADER}{VALID_G02}{VALID_R01}{VALID_S20}");
        assert_eq!(run_dump_nav(&nav), "G 1\nR 1\nS 1\n");
    }

    #[test]
    fn dump_nav_separates_malformed_and_unknown_entries_as_undecoded() {
        let nav = format!("{V3_HEADER}stray body line before records\n{VALID_G02}")
            + concat!(
                "G04 2022 06 08 10 00 00-1.592547632754E-04 3.979039320257E-12 0.000000000000E+00\n",
                "G99 2022 06 08 10 00 00-1.592547632754E-04 3.979039320257E-12 0.000000000000E+00\n",
                "X01 2022 06 08 10 00 00 0.000000000000E+00 0.000000000000E+00 0.000000000000E+00\n",
            );
        assert_eq!(run_dump_nav(&nav), "G 1\nundecoded 4\n");
    }

    #[test]
    fn dump_nav_separates_rinex4_non_ephemeris_frames_as_other() {
        let nav = format!("{V4_HEADER}> EPH G02 LNAV\n{VALID_G02}")
            + concat!(
                "> STO G26 LNAV\n",
                "    2022 06 10 19 56 48 GPUT                                  UTC(USNO)         \n",
                "     2.952840000000E+05 9.313225746155E-10 2.664535259100E-15 0.000000000000E+00\n",
            );
        assert_eq!(run_dump_nav(&nav), "G 1\nother 1\n");
    }
}
