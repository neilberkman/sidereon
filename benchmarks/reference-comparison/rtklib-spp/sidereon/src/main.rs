//! Sidereon single-point positioning, one call per observation epoch, on the
//! inputs `rtklib_spp.c` gives RTKLIB `pntpos`.
//!
//! Two estimators are run:
//! - `default`: `positioning::solve`, the default single-point solve;
//! - `rtklib`: `positioning::solve_rtklib`, RTKLIB's single-frequency estimator.
//!
//! Inputs are assembled with `spp_inputs_from_rinex_obs` from GPS C1C, broadcast
//! ephemerides, Klobuchar ionosphere and the RTKLIB troposphere, seeded from the
//! header APPROX POSITION XYZ, before any timing starts.
//!
//! usage:
//!   sidereon_spp warm <estimator> epoch|batch <obs> <nav> <warmup> <min> <max> <min_ms>
//!   sidereon_spp cold <estimator> <obs> <nav>
//!   sidereon_spp dump <estimator> <obs> <nav> <output>

#[path = "../../../common/timing.rs"]
mod timing;

use std::fmt::Write as _;
use std::hint::black_box;

use sidereon_core::astro::time::RtklibEpoch;
use sidereon_core::ephemeris::BroadcastEphemeris;
use sidereon_core::positioning::{
    solve, solve_rtklib, spp_inputs_from_rinex_obs, Corrections, RinexSppEpochInputs,
    RinexSppOptions, RtklibSppOptions,
};
use sidereon_core::rinex::observations::{ObservationFile, SignalPolicy};
use sidereon_core::{GnssSatelliteId, GnssSystem};

#[derive(Clone, Copy, PartialEq)]
enum Estimator {
    Default,
    Rtklib,
}

struct Prepared {
    store: BroadcastEphemeris,
    epochs: Vec<RinexSppEpochInputs>,
    receive_epochs: Vec<RtklibEpoch>,
}

struct Fix {
    position_m: [f64; 3],
    clock_s: f64,
    used: Vec<GnssSatelliteId>,
}

fn prepare(obs_path: &str, nav_path: &str) -> Prepared {
    let obs_text = std::fs::read_to_string(obs_path).expect("read observation file");
    let nav_text = std::fs::read_to_string(nav_path).expect("read navigation file");
    let obs = ObservationFile::parse(&obs_text).expect("parse observation file");
    let store = BroadcastEphemeris::from_nav(&nav_text).expect("parse navigation file");
    let policy = SignalPolicy {
        codes: [(GnssSystem::Gps, vec!["C1C".to_string()])]
            .into_iter()
            .collect(),
    };
    let options = RinexSppOptions::new(policy).with_corrections(Corrections::IONO_TROPO);
    let epochs = spp_inputs_from_rinex_obs(&obs, &store, &options).expect("assemble epochs");
    let receive_epochs = epochs
        .iter()
        .map(|epoch| {
            let t = epoch.epoch;
            RtklibEpoch::from_civil(
                t.year,
                t.month.into(),
                t.day.into(),
                t.hour.into(),
                t.minute.into(),
                t.second,
            )
            .expect("receive epoch")
        })
        .collect();
    Prepared {
        store,
        epochs,
        receive_epochs,
    }
}

fn fix(prepared: &Prepared, estimator: Estimator, index: usize) -> Option<Fix> {
    let inputs = &prepared.epochs[index].inputs;
    match estimator {
        Estimator::Default => solve(&prepared.store, inputs, false).ok().map(|s| Fix {
            position_m: s.position.as_array(),
            clock_s: s.rx_clock_s,
            used: s.used_sats,
        }),
        Estimator::Rtklib => solve_rtklib(
            &prepared.store,
            inputs,
            prepared.receive_epochs[index],
            RtklibSppOptions::default(),
        )
        .ok()
        .map(|s| Fix {
            position_m: s.position_m,
            clock_s: s.gps_clock_s,
            used: s.used_satellites,
        }),
    }
}

/// The timed call: the estimator alone, its result kept from being optimised away.
fn timed(prepared: &Prepared, estimator: Estimator, index: usize) {
    let inputs = &prepared.epochs[index].inputs;
    match estimator {
        Estimator::Default => {
            black_box(solve(&prepared.store, black_box(inputs), false).ok());
        }
        Estimator::Rtklib => {
            black_box(
                solve_rtklib(
                    &prepared.store,
                    black_box(inputs),
                    prepared.receive_epochs[index],
                    RtklibSppOptions::default(),
                )
                .ok(),
            );
        }
    }
}

fn dump(prepared: &Prepared, estimator: Estimator, path: &str) {
    let mut out = String::new();
    for (index, epoch) in prepared.epochs.iter().enumerate() {
        let t = epoch.epoch;
        let result = fix(prepared, estimator, index);
        let (stat, position, clock, used) = match &result {
            Some(f) => (1, f.position_m, f.clock_s, f.used.clone()),
            None => (0, [0.0; 3], 0.0, Vec::new()),
        };
        write!(
            out,
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:010.7} {stat}",
            t.year, t.month, t.day, t.hour, t.minute, t.second
        )
        .unwrap();
        for value in position.iter().chain([clock].iter()) {
            write!(out, " {:016x}", value.to_bits()).unwrap();
        }
        let mut ids: Vec<String> = used.iter().map(ToString::to_string).collect();
        ids.sort();
        let list = if ids.is_empty() {
            "-".to_string()
        } else {
            ids.join(",")
        };
        writeln!(out, " {list}").unwrap();
    }
    std::fs::write(path, out).expect("write dump");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let estimator = |name: &str| match name {
        "default" => Estimator::Default,
        "rtklib" => Estimator::Rtklib,
        other => panic!("unknown estimator {other}"),
    };
    match args.get(1).map(String::as_str) {
        Some("warm") if args.len() == 10 => {
            let estimator = estimator(&args[2]);
            let plan = timing::Plan::from_args(&args[6..10]);
            let prepared = prepare(&args[4], &args[5]);
            let epochs = prepared.epochs.len();
            match args[3].as_str() {
                "epoch" => timing::measure("epoch", 1, plan, |i| {
                    timed(&prepared, estimator, (i % epochs as u64) as usize)
                }),
                "batch" => timing::measure("batch", epochs as u64, plan, |_| {
                    for index in 0..epochs {
                        timed(&prepared, estimator, index);
                    }
                }),
                other => panic!("unknown measurement {other}"),
            }
        }
        Some("cold") if args.len() == 5 => {
            let prepared = prepare(&args[3], &args[4]);
            let first = fix(&prepared, estimator(&args[2]), 0).expect("first epoch solves");
            black_box(first.position_m);
        }
        Some("dump") if args.len() == 6 => {
            let prepared = prepare(&args[3], &args[4]);
            dump(&prepared, estimator(&args[2]), &args[5]);
        }
        _ => {
            eprintln!("usage: see the header of src/main.rs");
            std::process::exit(2);
        }
    }
}
