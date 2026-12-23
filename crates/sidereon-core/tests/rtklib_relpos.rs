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
    rtklib_satellite_system, RelposAmbiguityMode, RelposEpoch, RelposError,
    RelposGlonassAmbiguityMode, RelposMode, RelposObservation, RelposOptions, RelposReceiver,
    RelposRoverFix, RelposStatus, RtklibRelpos, RTKLIB_MAXSAT,
};
use sidereon_core::GnssSystem;

/// Seconds from 1970-01-01 00:00:00 to J2000 (2000-01-01 12:00:00).
const UNIX_TO_J2000_S: i64 = 946_728_000;

/// Satellite count (`MAXSAT`) in the committed RTKLIB demo5 `75a2e562` fixtures
/// (`NSATCMP = 46`, before BeiDou `C47`–`C63` were appended at `205..=221`).
const FIXTURE_MAXSAT: usize = 204;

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
    options.dynamics = false;
    options.glonass_ambiguity_mode = RelposGlonassAmbiguityMode::On;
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

fn map_fixture_index(index: usize) -> usize {
    if index < 3 {
        index
    } else {
        let carrier = (index - 3) / FIXTURE_MAXSAT;
        let sat_slot = (index - 3) % FIXTURE_MAXSAT;
        3 + RTKLIB_MAXSAT * carrier + sat_slot
    }
}

fn check_epoch(filter: &RtklibRelpos, record: &Value, label: &str) {
    let fixture_nx = record["nx"].as_u64().unwrap() as usize;
    assert!(
        (fixture_nx - 3).is_multiple_of(FIXTURE_MAXSAT),
        "{label}: fixture nx"
    );
    let nf = (fixture_nx - 3) / FIXTURE_MAXSAT;
    let nx = 3 + RTKLIB_MAXSAT * nf;
    let state = filter.state();
    let covariance = filter.covariance();
    assert_eq!(state.len(), nx, "{label}: nx");

    let indices: Vec<usize> = record["indices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| map_fixture_index(i.as_u64().unwrap() as usize))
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
    run_with(profile, |_| {}, None)
}

/// A change to one epoch's input and the error it must raise.
type Corruption<'a> = (usize, &'a dyn Fn(&mut RelposEpoch, &Value) -> RelposError);

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// [`run`] with the options changed by `adjust`. Where `corruption` names an
/// epoch, a changed copy of that epoch's input goes first and must be refused
/// with the error it gives, leaving the state and covariance unchanged; the
/// recorded input then follows, and that epoch and every later one must still
/// match RTKLIB.
fn run_with(
    profile: &str,
    adjust: impl Fn(&mut RelposOptions),
    corruption: Option<Corruption<'_>>,
) -> (usize, usize) {
    let doc = load(profile);
    assert_eq!(doc["rtklib"], "75a2e56275485b21a67bd35bc94bbeb8936e1a74");
    let mut options = options(profile, &doc);
    adjust(&mut options);
    let nf = options.frequencies;
    let mut filter = RtklibRelpos::new(options).unwrap();
    let mut fixed = 0;
    let records = doc["epochs"].as_array().unwrap();
    for (index, record) in records.iter().enumerate() {
        let label = format!("{profile} {}", record["time"].as_str().unwrap());
        let input = epoch_input(record, nf);
        if let Some((at, corrupt)) = corruption.filter(|(at, _)| *at == index) {
            let mut changed = input.clone();
            let expected = corrupt(&mut changed, record);
            assert_ne!(changed, input, "{label}: epoch {at} unchanged");
            let state = bits(filter.state());
            let covariance = bits(filter.covariance());
            let fixed_state = bits(filter.fixed_state());
            let status = filter.status();
            assert_eq!(filter.update(&changed), Err(expected), "{label}");
            assert_eq!(bits(filter.state()), state, "{label}: x changed");
            assert_eq!(bits(filter.covariance()), covariance, "{label}: P changed");
            assert_eq!(
                bits(filter.fixed_state()),
                fixed_state,
                "{label}: xa changed"
            );
            assert_eq!(filter.status(), status, "{label}: status changed");
        }
        let result = filter.update(&input).unwrap();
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
/// arc stays float at every epoch, as here with
/// [`RelposGlonassAmbiguityMode::On`].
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

/// The options the fixtures use: `prcopt_default` with receiver dynamics off
/// and GLONASS ambiguity resolution off, as `epochs.c` sets them.
fn supported_options() -> RelposOptions {
    let mut options = RelposOptions::default();
    options.dynamics = false;
    options.glonass_ambiguity_mode = RelposGlonassAmbiguityMode::Off;
    options
}

#[test]
fn relpos_rejects_a_lock_count_that_cannot_be_negated() {
    let mut options = supported_options();
    options.min_lock = i32::MIN;
    assert!(matches!(
        RtklibRelpos::new(options),
        Err(RelposError::InvalidOptions("min_lock cannot be negated"))
    ));
}

#[test]
fn relpos_updates_with_the_largest_initial_lock_count() {
    let profile = "wtzz_static";
    let doc = load(profile);
    let mut options = options(profile, &doc);
    options.min_lock = -i32::MAX;
    let mut filter = RtklibRelpos::new(options).unwrap();
    for epoch in doc["epochs"].as_array().unwrap() {
        filter.update(&epoch_input(epoch, 1)).unwrap();
        if filter.status() == RelposStatus::Fixed {
            break;
        }
    }
    assert_eq!(filter.status(), RelposStatus::Fixed);
}

/// The unchanged defaults run on GPS, GLONASS and Galileo data, with only the base and
/// the antennas stated. The receivers are of two makers: with the GLONASS ambiguities
/// float more epochs are fixed than with their resolution.
#[test]
fn the_default_options_run_and_fix() {
    let profile = "wtzz_grec";
    let doc = load(profile);
    let stated = options(profile, &doc);
    let mut options = RelposOptions::default();
    options.base_ecef_m = stated.base_ecef_m;
    options.antenna_offset_enu_m = stated.antenna_offset_enu_m;
    options.antenna_delta_enu_m = stated.antenna_delta_enu_m;
    let run = |options: RelposOptions| {
        let mut filter = RtklibRelpos::new(options).unwrap();
        let fixed = doc["epochs"].as_array().unwrap().iter().filter(|epoch| {
            filter.update(&epoch_input(epoch, 1)).unwrap();
            filter.status() == RelposStatus::Fixed
        });
        (fixed.count(), filter.position_ecef_m())
    };
    let (fixed, position_m) = run(options.clone());
    let gps_galileo = vec![GnssSystem::Gps, GnssSystem::Galileo];
    let (without_glonass, reference_m) = run(options.clone().with_systems(gps_galileo));
    let resolve = RelposGlonassAmbiguityMode::On;
    let (resolved, _) = run(options.with_glonass_ambiguity_mode(resolve));
    assert!(
        fixed + 3 >= without_glonass && fixed > 2 * resolved,
        "{fixed} {without_glonass} {resolved}"
    );
    for (value, reference) in position_m.iter().zip(reference_m) {
        assert!((value - reference).abs() < 0.01, "{value} {reference}");
    }
}

/// RTKLIB's `prcopt_default` has receiver dynamics and GLONASS fix-and-hold with
/// GLONASS among the systems. This filter has neither velocity and acceleration
/// states nor GLONASS inter-channel biases, so it refuses those settings rather
/// than run something else.
#[test]
fn stated_dynamics_or_glonass_fix_and_hold_are_refused() {
    let mut default = RelposOptions::default();
    assert!(!default.dynamics);
    assert_eq!(
        default.glonass_ambiguity_mode,
        RelposGlonassAmbiguityMode::Off
    );
    default.dynamics = true;
    default.glonass_ambiguity_mode = RelposGlonassAmbiguityMode::FixAndHold;
    assert_eq!(
        default.systems,
        [GnssSystem::Gps, GnssSystem::Glonass, GnssSystem::Galileo]
    );
    assert_eq!(
        RtklibRelpos::new(default.clone()).unwrap_err(),
        RelposError::InvalidOptions("receiver dynamics are not supported")
    );

    let mut options = default;
    options.dynamics = false;
    let glonass_hold =
        RelposError::InvalidOptions("GLONASS fix-and-hold with GLONASS or SBAS is not supported");
    assert_eq!(
        RtklibRelpos::new(options.clone()).unwrap_err(),
        glonass_hold
    );
    options.systems = vec![GnssSystem::Gps, GnssSystem::Sbas];
    assert_eq!(
        RtklibRelpos::new(options.clone()).unwrap_err(),
        glonass_hold
    );
    options.systems = vec![GnssSystem::Gps, GnssSystem::Galileo];
    assert!(RtklibRelpos::new(options.clone()).is_ok());

    options.systems = vec![GnssSystem::Gps, GnssSystem::Glonass];
    options.glonass_ambiguity_mode = RelposGlonassAmbiguityMode::Autocal;
    assert_eq!(
        RtklibRelpos::new(options.clone()).unwrap_err(),
        RelposError::InvalidOptions("GLONASS inter-channel bias calibration is not supported")
    );
    for mode in [
        RelposGlonassAmbiguityMode::Off,
        RelposGlonassAmbiguityMode::On,
    ] {
        options.glonass_ambiguity_mode = mode;
        assert!(RtklibRelpos::new(options.clone()).is_ok());
    }
}

/// Without GLONASS or SBAS satellites demo5 runs none of its GLONASS
/// fix-and-hold steps: `generate.sh` checks that the static run with
/// `pos2-gloarmode` fix-and-hold is byte for byte the run with it off.
#[test]
fn gps_only_glonass_fix_and_hold_matches_rtklib_every_epoch() {
    let (epochs, fixed) = run_with(
        "wtzz_static",
        |options| options.glonass_ambiguity_mode = RelposGlonassAmbiguityMode::FixAndHold,
        None,
    );
    assert_eq!((epochs, fixed), (120, 115));
}

#[test]
fn non_finite_options_are_refused() {
    type Setter = fn(&mut RelposOptions, f64);
    let cases: [(&str, Setter); 22] = [
        ("elevation_mask_rad is not finite", |o, v| {
            o.elevation_mask_rad = v
        }),
        ("phase_error_m is not finite", |o, v| o.phase_error_m = v),
        ("phase_error_elevation_m is not finite", |o, v| {
            o.phase_error_elevation_m = v
        }),
        ("phase_error_baseline_m is not finite", |o, v| {
            o.phase_error_baseline_m = v
        }),
        ("satellite_clock_stability is not finite", |o, v| {
            o.satellite_clock_stability = v
        }),
        ("initial_bias_std_cycles is not finite", |o, v| {
            o.initial_bias_std_cycles = v
        }),
        ("bias_process_noise is not finite", |o, v| {
            o.bias_process_noise = v
        }),
        ("ratio_threshold is not finite", |o, v| {
            o.ratio_threshold = v
        }),
        ("max_position_variance_m2 is not finite", |o, v| {
            o.max_position_variance_m2 = v
        }),
        ("min_ratio_threshold is not finite", |o, v| {
            o.min_ratio_threshold = v
        }),
        ("max_ratio_threshold is not finite", |o, v| {
            o.max_ratio_threshold = v
        }),
        ("ambiguity_elevation_mask_rad is not finite", |o, v| {
            o.ambiguity_elevation_mask_rad = v
        }),
        ("hold_elevation_mask_rad is not finite", |o, v| {
            o.hold_elevation_mask_rad = v
        }),
        ("slip_threshold_m is not finite", |o, v| {
            o.slip_threshold_m = v
        }),
        ("hold_variance_cycles2 is not finite", |o, v| {
            o.hold_variance_cycles2 = v
        }),
        ("max_age_s is not finite", |o, v| o.max_age_s = v),
        ("code_phase_ratio is not finite", |o, v| {
            o.code_phase_ratio[2] = v
        }),
        ("max_innovation_m is not finite", |o, v| {
            o.max_innovation_m[0] = v
        }),
        ("base_ecef_m is not finite", |o, v| o.base_ecef_m[1] = v),
        ("antenna_delta_enu_m is not finite", |o, v| {
            o.antenna_delta_enu_m[1][2] = v
        }),
        ("antenna_offset_enu_m is not finite", |o, v| {
            o.antenna_offset_enu_m[0][1][0] = v
        }),
        ("antenna_offset_enu_m is not finite", |o, v| {
            o.antenna_offset_enu_m[1][2][2] = v
        }),
    ];
    assert!(RtklibRelpos::new(supported_options()).is_ok());
    for (message, set) in cases {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut options = supported_options();
            set(&mut options, value);
            assert_eq!(
                RtklibRelpos::new(options).unwrap_err(),
                RelposError::InvalidOptions(message),
                "{message}: {value}"
            );
        }
    }
}

fn first(epoch: &RelposEpoch, receiver: RelposReceiver) -> usize {
    epoch
        .observations
        .iter()
        .position(|o| o.receiver == receiver && o.carrier_phase_cycles[0] != 0.0)
        .unwrap()
}

fn non_finite(epoch: &RelposEpoch, index: usize) -> RelposError {
    let o = &epoch.observations[index];
    RelposError::NonFiniteObservation {
        system: o.system,
        prn: o.prn,
        receiver: o.receiver,
    }
}

#[test]
fn nan_carrier_phase_is_refused_and_leaves_the_filter_unchanged() {
    let corrupt = |epoch: &mut RelposEpoch, _: &Value| {
        let i = first(epoch, RelposReceiver::Rover);
        epoch.observations[i].carrier_phase_cycles[0] = f64::NAN;
        non_finite(epoch, i)
    };
    assert_eq!(run_with("wtzz_static", |_| {}, Some((10, &corrupt))).1, 115);
}

#[test]
fn infinite_pseudorange_is_refused_and_leaves_the_filter_unchanged() {
    let corrupt = |epoch: &mut RelposEpoch, _: &Value| {
        let i = first(epoch, RelposReceiver::Base);
        epoch.observations[i].pseudorange_m[0] = f64::INFINITY;
        non_finite(epoch, i)
    };
    assert_eq!(run_with("wtzz_static", |_| {}, Some((10, &corrupt))).1, 115);
}

#[test]
fn nan_second_carrier_frequency_is_refused_and_leaves_the_filter_unchanged() {
    let corrupt = |epoch: &mut RelposEpoch, _: &Value| {
        let i = first(epoch, RelposReceiver::Rover);
        epoch.observations[i].frequency_hz[1] = f64::NAN;
        non_finite(epoch, i)
    };
    assert_eq!(run_with("pasa_l1l2", |_| {}, Some((60, &corrupt))).1, 235);
}

#[test]
fn nan_satellite_position_is_refused_and_leaves_the_filter_unchanged() {
    let corrupt = |epoch: &mut RelposEpoch, _: &Value| {
        let i = first(epoch, RelposReceiver::Rover);
        epoch.observations[i].satellite_position_m[2] = f64::NAN;
        non_finite(epoch, i)
    };
    assert_eq!(run_with("wtzz_static", |_| {}, Some((10, &corrupt))).1, 115);
}

#[test]
fn infinite_satellite_clock_is_refused_and_leaves_the_filter_unchanged() {
    let corrupt = |epoch: &mut RelposEpoch, _: &Value| {
        let i = first(epoch, RelposReceiver::Base);
        epoch.observations[i].satellite_clock_s = f64::NEG_INFINITY;
        non_finite(epoch, i)
    };
    assert_eq!(run_with("wtzz_static", |_| {}, Some((10, &corrupt))).1, 115);
}

#[test]
fn nan_ephemeris_variance_is_refused_and_leaves_the_filter_unchanged() {
    let corrupt = |epoch: &mut RelposEpoch, _: &Value| {
        let i = first(epoch, RelposReceiver::Rover);
        epoch.observations[i].ephemeris_variance_m2 = f64::NAN;
        non_finite(epoch, i)
    };
    assert_eq!(run_with("wtzz_static", |_| {}, Some((10, &corrupt))).1, 115);
}

#[test]
fn nan_rover_fix_position_is_refused_and_leaves_the_filter_unchanged() {
    let corrupt = |epoch: &mut RelposEpoch, _: &Value| {
        epoch.rover_fix.ecef_m[0] = f64::NAN;
        RelposError::NonFiniteRoverFix
    };
    assert_eq!(run_with("wtzz_static", |_| {}, Some((0, &corrupt))).1, 115);
    assert_eq!(
        run_with("wtzz_kinematic", |_| {}, Some((10, &corrupt))).1,
        108
    );
}

#[test]
fn nan_rover_elevation_is_refused_and_leaves_the_filter_unchanged() {
    let corrupt = |epoch: &mut RelposEpoch, _: &Value| {
        epoch.rover_fix.azimuth_elevation_rad[0][1] = f64::NAN;
        RelposError::NonFiniteRoverFix
    };
    assert_eq!(run_with("wtzz_static", |_| {}, Some((10, &corrupt))).1, 115);
}

#[test]
fn nan_rover_ratio_is_refused_and_leaves_the_filter_unchanged() {
    let corrupt = |epoch: &mut RelposEpoch, _: &Value| {
        epoch.rover_fix.ratio = f32::NAN;
        RelposError::NonFiniteRoverFix
    };
    assert_eq!(run_with("wtzz_static", |_| {}, Some((10, &corrupt))).1, 115);
}

/// Finite pseudoranges of opposite sign near the largest binary64 overflow
/// RTKLIB's single difference in `udbias` to infinity, which moves every phase
/// bias to minus infinity and makes the phase double differences NaN. The update
/// is refused and the filter keeps its state.
#[test]
fn overflowing_finite_pseudoranges_are_refused_and_leave_the_filter_unchanged() {
    let corrupt = |epoch: &mut RelposEpoch, record: &Value| {
        let (sat, _) = record["vsat"].as_object().unwrap().iter().next().unwrap();
        for o in &mut epoch.observations {
            let (letter, prn) = sat.split_at(1);
            let system = GnssSystem::from_letter(letter.chars().next().unwrap()).unwrap();
            if o.system == system && o.prn == prn.parse::<u16>().unwrap() {
                o.pseudorange_m[0] = match o.receiver {
                    RelposReceiver::Rover => 1.0e308,
                    _ => -1.0e308,
                };
            }
        }
        RelposError::NonFiniteState
    };
    assert_eq!(run_with("wtzz_static", |_| {}, Some((10, &corrupt))).1, 115);
}

/// `rtkpos` returns 1 after `relpos` whatever `relpos` does: with only two
/// common satellites there are two double differences, fewer than four, so
/// `relpos` stops before the filter update with no solution.
#[test]
fn update_returns_true_without_a_solution_when_relpos_stops_early() {
    let doc = load("wtzz_static");
    let record = &doc["epochs"][0];
    let options = options("wtzz_static", &doc);
    // Two of the satellites with a valid phase double difference at this epoch.
    let valid: Vec<String> = record["vsat"]
        .as_object()
        .unwrap()
        .keys()
        .take(2)
        .cloned()
        .collect();
    let mut input = epoch_input(record, 1);
    input.observations.retain(|o| {
        o.receiver == RelposReceiver::Rover || valid.contains(&format!("G{:02}", o.prn))
    });
    let base = input
        .observations
        .iter()
        .filter(|o| o.receiver == RelposReceiver::Base)
        .count();
    assert_eq!(base, 2);
    let mut filter = RtklibRelpos::new(options).unwrap();
    assert_eq!(filter.update(&input), Ok(true));
    assert_eq!(filter.status(), RelposStatus::None);
    assert_eq!(filter.relative_epochs(), 1);
}

/// Every `(satellite, carrier)` the filter reports with a valid phase.
fn valid_phases(filter: &RtklibRelpos) -> Vec<(usize, usize)> {
    (1..=RTKLIB_MAXSAT)
        .flat_map(|sat| (0..3).map(move |f| (sat, f)))
        .filter(|&(sat, f)| filter.valid_satellite(sat, f))
        .collect()
}

/// RTKLIB `rtkpos` on the first wtzz_static pair, then the next rover epoch
/// without base observations, then the rover epoch after it with the first
/// epoch's base observations, 60 s older than the rover and beyond the 30 s
/// age limit.
///
/// The rover-only call returns 1 before `relpos`: the status is none, the
/// satellite count is the rover fix's, and the phase flags are still those
/// of the relative update before it, so neither describes a phase processed
/// in that call. The stale-base call enters `relpos`, which clears every
/// flag before it stops at the age limit, and the count is again the rover
/// fix's. Only a `relpos` run counts in `relative_epochs`.
#[test]
fn rover_only_epoch_keeps_the_last_relative_phase_flags() {
    let profile = "wtzz_static_base_gap";
    let doc = load(profile);
    assert_eq!(doc["rtklib"], "75a2e56275485b21a67bd35bc94bbeb8936e1a74");
    let records = doc["epochs"].as_array().unwrap();
    assert_eq!(records.len(), 3);
    assert_eq!(records[0], load("wtzz_static")["epochs"][0]);
    let inputs: Vec<RelposEpoch> = records.iter().map(|r| epoch_input(r, 1)).collect();
    let base_count = |input: &RelposEpoch| {
        input
            .observations
            .iter()
            .filter(|o| o.receiver == RelposReceiver::Base)
            .count()
    };
    assert_eq!(base_count(&inputs[1]), 0);
    assert!(base_count(&inputs[2]) > 0);
    assert!(inputs.iter().all(|input| input.rover_fix.solved));

    let mut filter = RtklibRelpos::new(options(profile, &doc)).unwrap();
    let mut after = Vec::new();
    for (record, input) in records.iter().zip(&inputs) {
        let label = format!("{profile} {}", record["time"].as_str().unwrap());
        let result = filter.update(input).unwrap();
        assert_eq!(
            u64::from(result),
            record["result"].as_u64().unwrap(),
            "{label}: rtkpos"
        );
        check_epoch(&filter, record, &label);
        after.push((
            filter.status(),
            filter.satellites(),
            valid_phases(&filter),
            filter.relative_epochs(),
        ));
    }

    // The relative update: the count is recomputed from the valid L1 phases.
    let (status, count, ref flags, relative) = after[0];
    assert_eq!(status, RelposStatus::Float);
    assert!(!flags.is_empty());
    assert_eq!(
        usize::from(count),
        flags.iter().filter(|&&(_, f)| f == 0).count()
    );
    assert_eq!(relative, 1);

    // The solved rover epoch without a base: `rtkpos` returns before `relpos`.
    let (status, count, ref flags, relative) = after[1];
    assert_eq!(status, RelposStatus::None);
    assert_eq!(count, inputs[1].rover_fix.satellites);
    assert_ne!(count, 0, "no phase was processed, yet the count is nonzero");
    assert_eq!(flags, &after[0].2, "the flags are the previous update's");
    assert_eq!(relative, 1, "no relative epoch is counted");

    // The count follows the rover fix, not the retained flags.
    let mut probe = RtklibRelpos::new(options(profile, &doc)).unwrap();
    probe.update(&inputs[0]).unwrap();
    let mut rover_only = inputs[1].clone();
    rover_only.rover_fix.satellites = 9;
    assert_eq!(probe.update(&rover_only), Ok(true));
    assert_eq!(probe.satellites(), 9);
    assert_eq!(valid_phases(&probe), after[0].2);

    // Base observations beyond the age limit: `relpos` clears the flags first.
    let (status, count, ref flags, relative) = after[2];
    assert_eq!(status, RelposStatus::None);
    assert_eq!(count, inputs[2].rover_fix.satellites);
    assert!(flags.is_empty());
    assert_eq!(relative, 2);
}

#[test]
fn beidou_prns_47_to_63_are_numbered_without_shifting_existing_satellites() {
    use sidereon_core::rtk_filter::rtklib_satellite_number;

    // Existing RTKLIB demo5 1..=204 assignments stay unchanged.
    let pinned = [
        (GnssSystem::Gps, 1, 1),
        (GnssSystem::Gps, 32, 32),
        (GnssSystem::Glonass, 1, 33),
        (GnssSystem::Glonass, 27, 59),
        (GnssSystem::Galileo, 1, 60),
        (GnssSystem::Galileo, 36, 95),
        (GnssSystem::Qzss, 193, 96),
        (GnssSystem::Qzss, 202, 105),
        (GnssSystem::BeiDou, 1, 106),
        (GnssSystem::BeiDou, 46, 151),
        (GnssSystem::Navic, 1, 152),
        (GnssSystem::Navic, 14, 165),
        (GnssSystem::Sbas, 120, 166),
        (GnssSystem::Sbas, 158, 204),
    ];
    for (system, prn, expected) in pinned {
        assert_eq!(rtklib_satellite_number(system, prn), Some(expected));
        assert_eq!(rtklib_satellite_system(expected), Some((system, prn)));
    }

    // BeiDou ICD PRNs 47..=63 (including operational GEOs C59..C62 and C63)
    // occupy 205..=221.
    for prn in 47..=63_u16 {
        let sat = 204 + usize::from(prn - 46);
        assert_eq!(rtklib_satellite_number(GnssSystem::BeiDou, prn), Some(sat));
        assert_eq!(
            rtklib_satellite_system(sat),
            Some((GnssSystem::BeiDou, prn))
        );
    }
    assert_eq!(RTKLIB_MAXSAT, 221);
    assert_eq!(rtklib_satellite_number(GnssSystem::BeiDou, 0), None);
    assert_eq!(rtklib_satellite_number(GnssSystem::BeiDou, 64), None);
    assert_eq!(rtklib_satellite_system(0), None);
    assert_eq!(rtklib_satellite_system(RTKLIB_MAXSAT + 1), None);
}

#[test]
fn beidou_prns_above_46_filter_identically_to_equivalent_lower_prns() {
    use sidereon_core::rtk_filter::rtklib_satellite_number;

    let doc = load("wtzz_static");
    let records = doc["epochs"].as_array().unwrap();
    let mut opt = options("wtzz_static", &doc);
    opt.systems = vec![GnssSystem::BeiDou];
    opt.beidou_ambiguities = true;

    let mut lower_filter = RtklibRelpos::new(opt.clone()).unwrap();
    let mut upper_filter = RtklibRelpos::new(opt).unwrap();

    // Relabel the GPS observations of wtzz_static into BeiDou: once into
    // C01..C32 and once shifting the upper slots into C47..C63 (including
    // C59, C60, C61, C62, C63), preserving ascending satellite order.
    let mut fixed_upper = 0usize;
    for record in records.iter().take(25) {
        let base_epoch = epoch_input(record, 1);
        let mut prns: Vec<u16> = base_epoch.observations.iter().map(|o| o.prn).collect();
        prns.sort_unstable();
        prns.dedup();
        assert!(prns.len() >= 6);

        let remap = |epoch: &RelposEpoch, map_prn: &dyn Fn(usize) -> u16| -> RelposEpoch {
            let mut out = epoch.clone();
            let mut rover_obs = Vec::new();
            let mut base_obs = Vec::new();
            for (idx, mut o) in out.observations.into_iter().enumerate() {
                let rank = prns.binary_search(&o.prn).unwrap();
                o.system = GnssSystem::BeiDou;
                o.prn = map_prn(rank);
                let sat = rtklib_satellite_number(o.system, o.prn).unwrap();
                if o.receiver == RelposReceiver::Rover {
                    rover_obs.push((sat, o, out.rover_fix.azimuth_elevation_rad[idx]));
                } else {
                    base_obs.push((sat, o));
                }
            }
            rover_obs.sort_by_key(|(sat, _, _)| *sat);
            base_obs.sort_by_key(|(sat, _)| *sat);
            out.rover_fix.azimuth_elevation_rad =
                rover_obs.iter().map(|(_, _, azel)| *azel).collect();
            out.observations = rover_obs
                .into_iter()
                .map(|(_, o, _)| o)
                .chain(base_obs.into_iter().map(|(_, o)| o))
                .collect();
            out
        };

        let lower_epoch = remap(&base_epoch, &|rank| (rank as u16) + 1);
        let upper_base = prns.len() - 6;
        let upper_epoch = remap(&base_epoch, &|rank| {
            if rank < upper_base {
                (rank as u16) + 1
            } else {
                [47, 59, 60, 61, 62, 63][rank - upper_base]
            }
        });
        assert!(upper_epoch
            .observations
            .iter()
            .any(|o| o.system == GnssSystem::BeiDou && o.prn == 59));

        assert_eq!(lower_filter.update(&lower_epoch), Ok(true));
        assert_eq!(upper_filter.update(&upper_epoch), Ok(true));

        assert_eq!(upper_filter.status(), lower_filter.status());
        assert_eq!(upper_filter.satellites(), lower_filter.satellites());
        assert_eq!(upper_filter.fix_count(), lower_filter.fix_count());
        assert_eq!(
            upper_filter.ratio().to_bits(),
            lower_filter.ratio().to_bits()
        );
        assert_eq!(
            bits(&upper_filter.position_ecef_m()),
            bits(&lower_filter.position_ecef_m())
        );
        assert_eq!(
            bits(upper_filter.fixed_state()),
            bits(lower_filter.fixed_state())
        );
        assert_eq!(
            bits(upper_filter.fixed_covariance()),
            bits(lower_filter.fixed_covariance())
        );
        if upper_filter.status() == RelposStatus::Fixed {
            fixed_upper += 1;
        }
    }
    assert!(fixed_upper > 0, "expected fixed solutions using C47..C63");
    let c59 = rtklib_satellite_number(GnssSystem::BeiDou, 59).unwrap();
    assert!(upper_filter.valid_satellite(c59, 0));
}

#[test]
fn lli_upper_bits_do_not_corrupt_filter_flags_or_reset_ambiguities() {
    let doc = load("wtzz_static");
    let records = doc["epochs"].as_array().unwrap();
    let opt = options("wtzz_static", &doc);

    for upper_mask in [0x80_u8, 0x40, 0x20, 0x04, 0xFC] {
        let mut clean = RtklibRelpos::new(opt.clone()).unwrap();
        let mut masked = RtklibRelpos::new(opt.clone()).unwrap();
        for (idx, record) in records.iter().take(30).enumerate() {
            let clean_epoch = epoch_input(record, 1);
            let mut dirty_epoch = clean_epoch.clone();
            // Inject upper LLI bits on alternating epochs (including the
            // RTKLIB#673 pattern: 0x80 on epoch 1, 0x00 on epoch 2, and 0x20 on Rover).
            if idx.is_multiple_of(2) {
                for o in &mut dirty_epoch.observations {
                    if o.carrier_phase_cycles[0] != 0.0 {
                        o.lli[0] |= upper_mask;
                    }
                }
            }
            assert_eq!(clean.update(&clean_epoch), Ok(true));
            assert_eq!(masked.update(&dirty_epoch), Ok(true));
            assert_eq!(
                masked.status(),
                clean.status(),
                "mask={upper_mask:#x} ep={idx}"
            );
            assert_eq!(
                masked.fix_count(),
                clean.fix_count(),
                "mask={upper_mask:#x} ep={idx}"
            );
            assert_eq!(
                masked.ratio().to_bits(),
                clean.ratio().to_bits(),
                "mask={upper_mask:#x} ep={idx}"
            );
            assert_eq!(
                bits(masked.state()),
                bits(clean.state()),
                "mask={upper_mask:#x} ep={idx}"
            );
            assert_eq!(
                bits(masked.covariance()),
                bits(clean.covariance()),
                "mask={upper_mask:#x} ep={idx}"
            );
            assert_eq!(
                bits(&masked.position_ecef_m()),
                bits(&clean.position_ecef_m()),
                "mask={upper_mask:#x} ep={idx}"
            );
        }
        assert_eq!(masked.status(), RelposStatus::Fixed);
    }

    // Low LLI bits (0x01 slip, 0x02 half-cycle transition) still trigger slips.
    let mut normal = RtklibRelpos::new(opt.clone()).unwrap();
    let mut slipped = RtklibRelpos::new(opt).unwrap();
    let ep0 = epoch_input(&records[0], 1);
    let mut ep1 = epoch_input(&records[1], 1);
    normal.update(&ep0).unwrap();
    slipped.update(&ep0).unwrap();
    normal.update(&ep1).unwrap();
    for o in &mut ep1.observations {
        if o.receiver == RelposReceiver::Rover && o.carrier_phase_cycles[0] != 0.0 {
            o.lli[0] |= 0x01;
        }
    }
    slipped.update(&ep1).unwrap();
    assert_ne!(bits(slipped.state()), bits(normal.state()));
}

#[test]
fn instantaneous_ambiguity_gate_respects_max_position_variance_option() {
    let doc = load("pasa_l1l2");
    let records = doc["epochs"].as_array().unwrap();
    let mut default_opt = options("pasa_l1l2", &doc);
    default_opt.mode = RelposMode::Kinematic;
    default_opt.ambiguity_mode = RelposAmbiguityMode::Instantaneous;
    assert_eq!(default_opt.max_position_variance_m2, 0.25);

    let mut uncapped_opt = default_opt.clone();
    uncapped_opt.max_position_variance_m2 = f64::MAX;

    let mut gated = RtklibRelpos::new(default_opt).unwrap();
    let mut uncapped = RtklibRelpos::new(uncapped_opt).unwrap();

    let mut gated_fixes = 0usize;
    let mut uncapped_fixes = 0usize;
    let mut gated_skipped_above_threshold = 0usize;

    for record in records.iter().take(40) {
        let input = epoch_input(record, 2);
        assert_eq!(gated.update(&input), Ok(true));
        assert_eq!(uncapped.update(&input), Ok(true));

        let nx = gated.state().len();
        let p = gated.covariance();
        let posvar = (p[0] + p[1 + nx] + p[2 + 2 * nx]) / 3.0;
        if posvar > 0.25 {
            assert_eq!(gated.status(), RelposStatus::Float);
            assert_eq!(gated.ratio(), 0.0);
            gated_skipped_above_threshold += 1;
        }
        if gated.status() == RelposStatus::Fixed {
            gated_fixes += 1;
        }
        if uncapped.status() == RelposStatus::Fixed {
            uncapped_fixes += 1;
        }
    }

    assert!(
        gated_skipped_above_threshold > 0,
        "expected single-epoch kinematic float posvar > 0.25 m²"
    );
    assert!(
        uncapped_fixes > gated_fixes,
        "raising max_position_variance_m2 should enable instantaneous fixing (gated={gated_fixes}, uncapped={uncapped_fixes})"
    );
}
