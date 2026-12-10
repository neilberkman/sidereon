#![cfg(sidereon_repo_tests)]
//! `RtklibRelpos` against RTKLIB demo5 `75a2e562` `rtkpos`, epoch by epoch.
//!
//! `fixtures-generators/rtklib_relpos_oracle` records, for every forward
//! `rtkpos` call, the observations, the rover `pntpos` solution and the
//! `satposs` states that `relpos` receives, and `rtk_t` after the call. Each
//! epoch here feeds those inputs to the filter and compares every recorded
//! field with `to_bits`: the float state and covariance, the fixed state and
//! covariance, the ratio, the fix count, the status, the valid-satellite count
//! and the satellites with a valid phase on each carrier.

use serde_json::Value;
use sidereon_core::astro::time::RtklibEpoch;
use sidereon_core::rtk_filter::{
    rtklib_satellite_system, RelposAmbiguityMode, RelposEpoch, RelposMode, RelposObservation,
    RelposOptions, RelposReceiver, RelposRoverFix, RelposStatus, RtklibRelpos, RTKLIB_MAXSAT,
};
use sidereon_core::GnssSystem;

/// Seconds from 1970-01-01 00:00:00 to J2000 (2000-01-01 12:00:00).
const UNIX_TO_J2000_S: i64 = 946_728_000;

fn load(profile: &str) -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("tests/fixtures/rtk/relpos/{profile}.json"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn word(value: &Value) -> u64 {
    u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()
}

fn float(value: &Value) -> f64 {
    f64::from_bits(word(value))
}

fn words(value: &Value) -> Vec<u64> {
    value.as_array().unwrap().iter().map(word).collect()
}

fn time(value: &Value) -> RtklibEpoch {
    let whole = value[0].as_i64().unwrap() - UNIX_TO_J2000_S;
    RtklibEpoch::new(whole, float(&value[1])).unwrap()
}

fn satellite_id(sat: usize) -> String {
    let (system, prn) = rtklib_satellite_system(sat).unwrap();
    let (letter, number) = match system {
        GnssSystem::Gps => ('G', prn),
        GnssSystem::Glonass => ('R', prn),
        GnssSystem::Galileo => ('E', prn),
        GnssSystem::BeiDou => ('C', prn),
        GnssSystem::Qzss => ('J', prn - 192),
        GnssSystem::Navic => ('I', prn),
        GnssSystem::Sbas => ('S', prn - 100),
    };
    format!("{letter}{number:02}")
}

fn options(profile: &str, doc: &Value) -> RelposOptions {
    let pasa = profile.starts_with("pasa");
    let multi = profile.starts_with("wtzz_grec");
    let mut options = RelposOptions::default();
    options.mode = if profile == "wtzz_kinematic" {
        RelposMode::Kinematic
    } else {
        RelposMode::Static
    };
    options.frequencies = if profile == "pasa_l1l2" { 2 } else { 1 };
    options.systems = if multi {
        vec![
            GnssSystem::Gps,
            GnssSystem::Glonass,
            GnssSystem::Galileo,
            GnssSystem::BeiDou,
        ]
    } else {
        vec![GnssSystem::Gps]
    };
    options.beidou_ambiguities = multi;
    options.ambiguity_mode = if options.frequencies == 2 {
        RelposAmbiguityMode::Continuous
    } else {
        RelposAmbiguityMode::FixAndHold
    };
    options.elevation_mask_rad = (if pasa { 15.0 } else { 10.0 }) * (std::f64::consts::PI / 180.0);
    options.base_ecef_m = if pasa {
        [4639940.429559, -136224.81156, 4359552.50278]
    } else {
        [4075580.3566, 931854.0647, 4801568.3343]
    };
    options.solid_earth_tide = pasa;
    for receiver in 0..2 {
        for f in 0..3 {
            let offset = words(&doc["antenna_offset"][receiver][f]);
            options.antenna_offset_enu_m[receiver][f] =
                [0, 1, 2].map(|i| f64::from_bits(offset[i]));
        }
        let delta = words(&doc["antenna_delta"][receiver]);
        options.antenna_delta_enu_m[receiver] = [0, 1, 2].map(|i| f64::from_bits(delta[i]));
    }
    options
}

fn epoch_input(record: &Value, nf: usize) -> RelposEpoch {
    let spp = &record["spp"];
    let satposs = &record["satposs"];
    let mut observations = Vec::new();
    for (index, o) in record["obs"].as_array().unwrap().iter().enumerate() {
        let sat = o["sat"].as_u64().unwrap() as usize;
        let (system, prn) = rtklib_satellite_system(sat).unwrap();
        let receiver = if o["rcv"] == 1 {
            RelposReceiver::Rover
        } else {
            RelposReceiver::Base
        };
        let mut obs = RelposObservation::new(system, prn, receiver, time(&o["time"]));
        for f in 0..nf {
            obs.codes[f] = o["code"][f].as_u64().unwrap() as u8;
            obs.lli[f] = o["lli"][f].as_u64().unwrap() as u8;
            obs.frequency_hz[f] = float(&o["freq"][f]);
            obs.carrier_phase_cycles[f] = float(&o["L"][f]);
            obs.pseudorange_m[f] = float(&o["P"][f]);
        }
        if !satposs.is_null() {
            let rs = &satposs["rs"][index];
            obs.satellite_position_m = [float(&rs[0]), float(&rs[1]), float(&rs[2])];
            obs.satellite_clock_s = float(&satposs["dts"][index]);
            obs.ephemeris_variance_m2 = float(&satposs["var"][index]);
            obs.satellite_health = satposs["svh"][index].as_i64().unwrap() as i32;
        }
        observations.push(obs);
    }
    let azel = words(&spp["azel"]);
    let rr = words(&spp["rr"]);
    let mut fix = RelposRoverFix::new(
        spp["result"] == 1,
        time(&spp["time"]),
        [rr[0], rr[1], rr[2]].map(f64::from_bits),
    );
    fix.status = RelposStatus::from_rtklib_code(spp["status"].as_u64().unwrap() as u8).unwrap();
    fix.satellites = spp["ns"].as_u64().unwrap() as u8;
    fix.ratio = f32::from_bits(u32::from_str_radix(spp["ratio"].as_str().unwrap(), 16).unwrap());
    let (pairs, rest) = azel.as_chunks::<2>();
    assert!(rest.is_empty());
    fix.azimuth_elevation_rad = pairs.iter().map(|pair| pair.map(f64::from_bits)).collect();
    RelposEpoch::new(observations, fix)
}

fn check_epoch(filter: &RtklibRelpos, record: &Value, label: &str) {
    let nx = record["nx"].as_u64().unwrap() as usize;
    let state = filter.state();
    let covariance = filter.covariance();
    assert_eq!(state.len(), nx, "{label}: nx");

    let indices: Vec<usize> = record["indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i.as_u64().unwrap() as usize)
        .collect();
    let x = words(&record["x"]);
    let p = words(&record["P"]);
    let mut present = vec![false; nx];
    for (slot, &i) in indices.iter().enumerate() {
        present[i] = true;
        assert_eq!(state[i].to_bits(), x[slot], "{label}: x[{i}]");
    }
    let count = indices.len();
    for (b, &j) in indices.iter().enumerate() {
        for (a, &i) in indices.iter().enumerate() {
            assert_eq!(
                covariance[i + j * nx].to_bits(),
                p[a + b * count],
                "{label}: P[{i},{j}]"
            );
        }
    }
    for i in (0..nx).filter(|&i| !present[i]) {
        assert_eq!(state[i].to_bits(), 0, "{label}: x[{i}] is not +0");
        for j in 0..nx {
            assert_eq!(
                covariance[i + j * nx].to_bits(),
                0,
                "{label}: P[{i},{j}] is not +0"
            );
            assert_eq!(
                covariance[j + i * nx].to_bits(),
                0,
                "{label}: P[{j},{i}] is not +0"
            );
        }
    }

    let xa = words(&record["xa"]);
    let pa = words(&record["Pa"]);
    let fixed: Vec<u64> = filter.fixed_state().iter().map(|v| v.to_bits()).collect();
    let fixed_covariance: Vec<u64> = filter
        .fixed_covariance()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(fixed, xa, "{label}: xa");
    assert_eq!(fixed_covariance, pa, "{label}: Pa");

    let rr: Vec<u64> = filter
        .position_ecef_m()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(rr, words(&record["rr"]), "{label}: sol.rr");
    let rb: Vec<u64> = filter.base_ecef_m().iter().map(|v| v.to_bits()).collect();
    assert_eq!(rb, words(&record["rb"]), "{label}: rb");
    assert_eq!(
        u64::from(filter.status().rtklib_code()),
        record["status"].as_u64().unwrap(),
        "{label}: sol.stat"
    );
    assert_eq!(
        i64::from(filter.fix_count()),
        record["nfix"].as_i64().unwrap(),
        "{label}: nfix"
    );
    assert_eq!(
        format!("{:08x}", filter.ratio().to_bits()),
        record["ratio"].as_str().unwrap(),
        "{label}: sol.ratio"
    );
    assert_eq!(
        u64::from(filter.satellites()),
        record["ns"].as_u64().unwrap(),
        "{label}: sol.ns"
    );
    let mut vsat = serde_json::Map::new();
    for sat in 1..=RTKLIB_MAXSAT {
        let mask = (0..3).fold(0u64, |mask, f| {
            mask | (u64::from(filter.valid_satellite(sat, f)) << f)
        });
        if mask != 0 {
            vsat.insert(satellite_id(sat), Value::from(mask));
        }
    }
    assert_eq!(Value::Object(vsat), record["vsat"], "{label}: vsat");
}

fn run(profile: &str) -> (usize, usize) {
    let doc = load(profile);
    assert_eq!(doc["rtklib"], "75a2e56275485b21a67bd35bc94bbeb8936e1a74");
    let options = options(profile, &doc);
    let nf = options.frequencies;
    let mut filter = RtklibRelpos::new(options).unwrap();
    let mut fixed = 0;
    let records = doc["epochs"].as_array().unwrap();
    for record in records {
        let label = format!("{profile} {}", record["time"].as_str().unwrap());
        let result = filter.update(&epoch_input(record, nf)).unwrap();
        assert_eq!(
            u64::from(result),
            record["result"].as_u64().unwrap(),
            "{label}: rtkpos"
        );
        check_epoch(&filter, record, &label);
        if filter.status() == RelposStatus::Fixed {
            fixed += 1;
        }
    }
    (records.len(), fixed)
}

#[test]
fn static_gps_l1_matches_rtklib_every_epoch() {
    assert_eq!(run("wtzz_static").0, 120);
}

#[test]
fn kinematic_gps_l1_matches_rtklib_every_epoch() {
    assert_eq!(run("wtzz_kinematic").0, 120);
}

#[test]
fn static_gps_l1_on_sp3_matches_rtklib_every_epoch() {
    assert_eq!(run("wtzz_precise").0, 120);
}

/// With `pos2-gloarmode` off demo5 still passes GLONASS ambiguities to LAMBDA
/// (`manage_amb_LAMBDA` sets `glo1` unless the mode is fix-and-hold), and this
/// arc stays float at every epoch, as here.
#[test]
fn static_multi_constellation_matches_rtklib_every_epoch() {
    assert_eq!(run("wtzz_grec").0, 120);
}

/// RTKLIB demo5 reads the RINEX 3.05 GLONASS "unavailable" delay sentinel
/// (`.999999999999e+09`) as a delay, so `pntpos` fails at 94 of the 120 epochs
/// on the original navigation file. Those epochs leave the filter unchanged here
/// as in RTKLIB; the sentinel is RTKLIB's input defect, not a filter one.
#[test]
fn static_multi_constellation_with_the_delay_sentinel_matches_rtklib_every_epoch() {
    assert_eq!(run("wtzz_grec_sentinel").0, 120);
}

/// PASA/SCOA on IGS final orbits and 30 s clocks with IGS20 receiver antenna
/// offsets and the solid Earth tide.
#[test]
fn static_gps_l1_with_tides_and_antennas_matches_rtklib_every_epoch() {
    assert_eq!(run("pasa_l1").0, 240);
}

/// The same pair on L1 and L2 with continuous ambiguity resolution.
#[test]
fn static_gps_l1_l2_matches_rtklib_every_epoch() {
    assert_eq!(run("pasa_l1l2").0, 240);
}
