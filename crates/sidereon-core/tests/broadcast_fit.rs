#![cfg(sidereon_repo_tests)]
//! Broadcast parameter sets fitted to public precise products, beside the records
//! the satellites transmitted over the same intervals.
//!
//! Two days of public data are committed crate-side:
//!
//! - 2020 day 177: the CODE MGEX final product
//!   `COD0MGXFIN_20201770000_01D_05M_ORB.SP3` and the GPS LNAV records of the IGS
//!   MGEX station file `ESBC00DNK_R_20201770000_01D_MN.rnx`;
//! - 2026 day 180: the fitted half of the IGS ultra-rapid product
//!   `IGS0OPSULT_20261791200_02D_15M_ORB.SP3`, trimmed to G01 and G03, and the LNAV
//!   and CNAV records of those two satellites from the DLR broadcast product
//!   `BRD400DLR_S_20261800000_01D_MN.rnx`.
//!
//! Each transmitted record names a satellite and a reference time. The fit takes
//! the same satellite and reference time and the message's nominal curve fit
//! interval, and `broadcast_record_fit_accuracy` reads the transmitted record
//! against the same samples. An SP3 position is the centre of mass and a
//! transmitted position the antenna phase centre, and the transmitted record was
//! fitted to a prediction, so the transmitted record carries those two differences
//! as well as its own fit and its own field widths.
//!
//! No reference implementation fits a navigation message to a trajectory (see the
//! `broadcast_fit` module documentation), so the exact results are pinned below as
//! regression locks.

use sidereon_core::astro::time::model::{GnssWeekTow, TimeScale};
use sidereon_core::broadcast_fit::{
    broadcast_record_fit_accuracy, fit_broadcast_ephemeris, quantize_broadcast_record,
    BroadcastFit, BroadcastFitAccuracy, BroadcastFitError, BroadcastFitMessage,
    BroadcastFitOptions, BroadcastQuantizeError,
};
use sidereon_core::constants::{C_M_S, GPS_EPOCH_TO_J2000_S};
use sidereon_core::ephemeris::{
    satellite_state, satellite_state_cnav, BroadcastEphemeris, BroadcastRecord, CnavRates,
    ConstellationConstants, EphemerisSource, NavMessage, SatelliteState, Sp3,
};
use sidereon_core::navigation::lnav::{self, LnavNumber, LnavOptions, LnavParams};
use sidereon_core::positioning::ClockRelativity;
use sidereon_core::{GnssSatelliteId, GnssSystem};
use std::path::PathBuf;

/// GPS week of 2020-06-25, the day of the CODE product.
const WEEK_2020_177: u32 = 2111;
/// Seconds of that week at 2020-06-25 00:00:00 GPST.
const DAY_2020_177_SOW: f64 = 345_600.0;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn broadcast(name: &str) -> BroadcastEphemeris {
    let text = std::fs::read_to_string(fixture_path(name)).expect("read broadcast NAV fixture");
    BroadcastEphemeris::from_nav(&text).expect("parse broadcast NAV")
}

fn precise(name: &str) -> Sp3 {
    let bytes = std::fs::read(fixture_path(name)).expect("read precise SP3 fixture");
    Sp3::parse(&bytes).expect("parse precise SP3")
}

fn gps(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS satellite")
}

fn message_of(record: &BroadcastRecord) -> Option<BroadcastFitMessage> {
    if record.satellite_id.system != GnssSystem::Gps {
        return None;
    }
    match record.message {
        NavMessage::GpsLnav => Some(BroadcastFitMessage::GpsLnav),
        NavMessage::GpsCnav => Some(BroadcastFitMessage::GpsCnav),
        _ => None,
    }
}

/// Largest change of the fitted position that moving every LNAV orbit field to its
/// grid can make, metres, to first order: the sum over the fields of half a scale
/// factor times the position it moves at the end of a four-hour interval
/// (`tk = 7200 s`, `A = 26 560 km`, `n = 1.4585e-4 rad/s`).
///
/// | Field | Half scale factor | Position |
/// |---|---|---|
/// | `√A` | 2⁻²⁰ √m | `2√A·δ` radial 0.010 m and `1.5·n·tk` times that along track 0.016 m |
/// | `e` | 2⁻³⁴ | `2A·δ` 0.003 m |
/// | `M0`, `Ω0`, `i0`, `ω` | 2⁻³² semicircles | `A·π·δ` 0.020 m each |
/// | `Δn`, `Ω̇`, `IDOT` | 2⁻⁴⁴ semicircles/s | `A·π·δ·tk` 0.035 m each |
/// | `Cuc`, `Cus`, `Cic`, `Cis` | 2⁻³⁰ rad | `A·δ` 0.025 m each |
/// | `Crc`, `Crs` | 2⁻⁶ m | 0.016 m each |
///
/// The sum is 0.34 m.
const LNAV_ORBIT_GRID_BOUND_M: f64 = 0.34;
/// The same for the LNAV clock: half a scale factor of `af0` (2⁻³² s, 0.070 m), of
/// `af1` over 7200 s (2⁻⁴⁴ s/s, 0.123 m) and of `af2` over 7200 s squared
/// (2⁻⁵⁶ s/s², 0.216 m), 0.41 m in all.
const LNAV_CLOCK_GRID_BOUND_M: f64 = 0.41;

struct Pooled {
    count: usize,
    position_squares: f64,
    position_max: f64,
    orbit_ure_squares: f64,
    clock_squares: f64,
    ure_squares: f64,
}

impl Pooled {
    fn new() -> Self {
        Self {
            count: 0,
            position_squares: 0.0,
            position_max: 0.0,
            orbit_ure_squares: 0.0,
            clock_squares: 0.0,
            ure_squares: 0.0,
        }
    }

    fn add(&mut self, accuracy: &BroadcastFitAccuracy) {
        self.count += 1;
        self.position_squares += accuracy.position_rms_m * accuracy.position_rms_m;
        self.position_max = self.position_max.max(accuracy.position_max_m);
        self.orbit_ure_squares += accuracy.orbit_ure_rms_m * accuracy.orbit_ure_rms_m;
        self.clock_squares += accuracy.clock_rms_m * accuracy.clock_rms_m;
        self.ure_squares += accuracy.ure_rms_m * accuracy.ure_rms_m;
    }

    fn rms(&self, squares: f64) -> f64 {
        (squares / self.count as f64).sqrt()
    }
}

/// The record a receiver holds after the ephemeris and clock values of `record`
/// are encoded into LNAV subframes 1 to 3 and decoded from them.
fn through_the_subframe_codec(record: &BroadcastRecord) -> BroadcastRecord {
    let float = LnavNumber::Float;
    let semicircles = |radians: f64| LnavNumber::Float(radians / std::f64::consts::PI);
    let zero = LnavNumber::Int(0);
    let elements = &record.elements;
    let params = LnavParams {
        week_number: LnavNumber::Int(i64::from(record.week % 1024)),
        l2_code: zero,
        l2_p_data_flag: zero,
        ura_index: zero,
        sv_health: zero,
        iodc: zero,
        tgd: float(0.0),
        toc: float(record.clock.toc_sow),
        af0: float(record.clock.af0),
        af1: float(record.clock.af1),
        af2: float(record.clock.af2),
        iode: zero,
        crs: float(elements.crs),
        delta_n: semicircles(elements.delta_n),
        m0: semicircles(elements.m0),
        cuc: float(elements.cuc),
        eccentricity: float(elements.e),
        cus: float(elements.cus),
        sqrt_a: float(elements.sqrt_a),
        toe: float(elements.toe_sow),
        fit_interval_flag: zero,
        aodo: zero,
        cic: float(elements.cic),
        omega0: semicircles(elements.omega0),
        cis: float(elements.cis),
        i0: semicircles(elements.i0),
        crc: float(elements.crc),
        omega: semicircles(elements.omega),
        omega_dot: semicircles(elements.omega_dot),
        idot: semicircles(elements.idot),
    };
    let options = LnavOptions::new(zero, zero, zero, zero, zero);
    let subframes = lnav::encode(&params, &options).expect("values fit their fields");
    let decoded = lnav::decode(&subframes[0], &subframes[1], &subframes[2])
        .expect("subframes pass their checks");
    BroadcastRecord::from_lnav(&decoded, record.satellite_id, record.week)
        .expect("a usable LNAV record")
}

fn parameter_bits(record: &BroadcastRecord) -> Vec<u64> {
    parameter_values(record)
        .into_iter()
        .map(f64::to_bits)
        .collect()
}

/// Every GPS LNAV record of 2020 day 177 whose four-hour curve fit interval lies
/// inside the CODE product: reference times from 02:00:00 through 21:55:00 GPST.
///
/// For each one the fitted set, with its fields on the LNAV grid, has a smaller RMS
/// 3D position difference from the SP3 samples than the transmitted record has.
/// Over all of them it also has the smaller largest position difference, and the
/// smaller RMS user range error without and with the clock, and the smaller RMS
/// clock difference. A single interval can have a transmitted record with a smaller
/// largest difference or user range error than the fitted set: the fit minimizes
/// the sum of squared position differences, which is neither of those.
///
/// The set on the grid is, bit for bit, the record a receiver decodes from the
/// subframes that encode the binary64 set. That includes the sign of zero: a
/// solved value within half a scale factor below zero, as the clock drift rate
/// `af2` is in about half of these fits, is transmitted as the integer zero and
/// decodes to positive zero.
#[test]
fn quantized_lnav_fit_is_closer_to_sp3_than_each_transmitted_record() {
    let nav = broadcast("nav/ESBC00DNK_R_20201770000_01D_MN.rnx");
    let sp3 = precise("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let options = BroadcastFitOptions::default();
    assert_eq!(options.fit_interval_s, 14_400.0);

    let mut fitted = Pooled::new();
    let mut transmitted = Pooled::new();
    let mut zeros_from_below = 0;
    for record in nav.records() {
        if message_of(record) != Some(BroadcastFitMessage::GpsLnav)
            || record.toe.week != WEEK_2020_177
            || !(DAY_2020_177_SOW + 7_200.0..=DAY_2020_177_SOW + 78_900.0)
                .contains(&record.toe.tow_s)
        {
            continue;
        }
        let label = format!("{} toe {} s", record.satellite_id, record.toe.tow_s);
        let fit = fit_broadcast_ephemeris(&sp3, record.satellite_id, record.toe, &options)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let record_accuracy = broadcast_record_fit_accuracy(&sp3, record, &options)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let float = &fit.float.accuracy;
        let quantized = &fit.quantized.accuracy;

        assert!(fit.status > 0, "{label}");
        assert_eq!(fit.sample_count, 49, "{label}");
        assert!(
            quantized.position_rms_m < record_accuracy.position_rms_m,
            "{label}: fitted {} m, transmitted {} m",
            quantized.position_rms_m,
            record_accuracy.position_rms_m
        );
        // The grid moves the position and the clock by no more than half a scale
        // factor of each field.
        assert!(
            (quantized.position_max_m - float.position_max_m).abs() <= LNAV_ORBIT_GRID_BOUND_M,
            "{label}"
        );
        assert!(
            (quantized.position_rms_m - float.position_rms_m).abs() <= LNAV_ORBIT_GRID_BOUND_M,
            "{label}"
        );
        assert!(
            (quantized.clock_max_m - float.clock_max_m).abs() <= LNAV_CLOCK_GRID_BOUND_M,
            "{label}"
        );
        // The least-squares solution is the minimum of the position RMS, so no
        // other set, the one on the grid included, is below it.
        assert!(float.position_rms_m <= quantized.position_rms_m, "{label}");

        assert_eq!(
            parameter_bits(&fit.quantized.record),
            parameter_bits(&through_the_subframe_codec(&fit.float.record)),
            "{label}"
        );
        zeros_from_below += parameter_values(&fit.float.record)
            .iter()
            .zip(parameter_values(&fit.quantized.record))
            .filter(|(solved, on_grid)| **solved < 0.0 && *on_grid == 0.0)
            .count();

        fitted.add(quantized);
        transmitted.add(&record_accuracy);
    }

    assert_eq!(fitted.count, 188);
    assert_eq!(zeros_from_below, 97);
    assert!(fitted.position_max < transmitted.position_max);
    assert!(fitted.rms(fitted.position_squares) < transmitted.rms(transmitted.position_squares));
    assert!(fitted.rms(fitted.orbit_ure_squares) < transmitted.rms(transmitted.orbit_ure_squares));
    assert!(fitted.rms(fitted.clock_squares) < transmitted.rms(transmitted.clock_squares));
    assert!(fitted.rms(fitted.ure_squares) < transmitted.rms(transmitted.ure_squares));
}

fn day_180_products() -> (BroadcastEphemeris, Sp3) {
    (
        broadcast("nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx"),
        precise("sp3/IGS0OPSULT_20261791200_02D_15M_ORB_G01_G03_2130_0530.SP3"),
    )
}

/// The LNAV and the CNAV record of G01 and of G03 on 2026 day 180: LNAV about
/// 02:00:00 over four hours, CNAV about 01:30:00 over three hours. Each fitted set
/// on its grid is closer to the SP3 samples than the transmitted record of the same
/// message in every RMS and in the largest position and clock difference.
#[test]
fn quantized_lnav_and_cnav_fits_are_closer_to_sp3_than_the_transmitted_records() {
    let (nav, sp3) = day_180_products();
    let mut seen = Vec::new();
    for record in nav.records() {
        let Some(message) = message_of(record) else {
            continue;
        };
        let label = format!("{} {message:?}", record.satellite_id);
        let options = BroadcastFitOptions::for_message(message);
        let fit = fit_broadcast_ephemeris(&sp3, record.satellite_id, record.toe, &options)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let transmitted = broadcast_record_fit_accuracy(&sp3, record, &options)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let fitted = &fit.quantized.accuracy;

        assert_eq!(fit.quantized.record.message, record.message, "{label}");
        assert_eq!(fit.quantized.record.toe, record.toe, "{label}");
        assert_eq!(
            fit.quantized.record.cnav.is_some(),
            record.cnav.is_some(),
            "{label}"
        );
        for (name, fitted, transmitted) in [
            (
                "position rms",
                fitted.position_rms_m,
                transmitted.position_rms_m,
            ),
            (
                "position max",
                fitted.position_max_m,
                transmitted.position_max_m,
            ),
            (
                "orbit ure rms",
                fitted.orbit_ure_rms_m,
                transmitted.orbit_ure_rms_m,
            ),
            ("clock rms", fitted.clock_rms_m, transmitted.clock_rms_m),
            ("clock max", fitted.clock_max_m, transmitted.clock_max_m),
            ("ure rms", fitted.ure_rms_m, transmitted.ure_rms_m),
        ] {
            assert!(
                fitted < transmitted,
                "{label} {name}: fitted {fitted} m, transmitted {transmitted} m"
            );
        }
        seen.push((record.satellite_id, message, fit.sample_count));
    }
    assert_eq!(
        seen,
        [
            (gps(1), BroadcastFitMessage::GpsLnav, 49),
            (gps(1), BroadcastFitMessage::GpsCnav, 37),
            (gps(3), BroadcastFitMessage::GpsLnav, 49),
            (gps(3), BroadcastFitMessage::GpsCnav, 37),
        ]
    );
}

/// The CNAV parameter set is the LNAV set with `Ȧ` and `Δṅ0` added, so over one
/// interval its least-squares minimum is not above the LNAV one. 02:00:00 GPST is on
/// both reference time grids.
#[test]
fn cnav_fit_over_the_lnav_interval_is_closer_than_the_lnav_fit() {
    let (_, sp3) = day_180_products();
    let toe = GnssWeekTow::new(TimeScale::Gpst, 2425, 93_600.0).expect("valid reference time");
    for prn in [1, 3] {
        let lnav = fit_broadcast_ephemeris(&sp3, gps(prn), toe, &BroadcastFitOptions::default())
            .expect("LNAV fit converges");
        let mut options = BroadcastFitOptions::for_message(BroadcastFitMessage::GpsCnav);
        options.fit_interval_s = 14_400.0;
        let cnav =
            fit_broadcast_ephemeris(&sp3, gps(prn), toe, &options).expect("CNAV fit converges");
        assert!(
            cnav.float.accuracy.position_rms_m < lnav.float.accuracy.position_rms_m,
            "G{prn:02}: CNAV {} m, LNAV {} m",
            cnav.float.accuracy.position_rms_m,
            lnav.float.accuracy.position_rms_m
        );
    }
}

/// A record's orbit and clock by the public evaluators: `satellite_state`, the
/// RTKLIB `eph2pos` user algorithm, for LNAV and `satellite_state_cnav`, Orekit's
/// `GNSSPropagator`, for CNAV.
fn evaluator_state(record: &BroadcastRecord, t_sow_s: f64) -> SatelliteState {
    let constants = ConstellationConstants::GPS;
    match record.cnav {
        Some(cnav) => satellite_state_cnav(
            &record.elements,
            &CnavRates {
                adot_m_s: cnav.adot_m_s,
                delta_n0_dot_rad_s2: cnav.delta_n0_dot_rad_s2,
            },
            &record.clock,
            &constants,
            t_sow_s,
            0.0,
        ),
        None => satellite_state(
            &record.elements,
            &record.clock,
            &constants,
            t_sow_s,
            0.0,
            false,
        ),
    }
    .expect("the fitted record has a state")
}

/// The reported fit error is the error of the existing broadcast evaluators. For
/// the binary64 set and the set on the grid, of an LNAV and of a CNAV fit, the
/// largest and RMS position difference and the largest clock difference are formed
/// here from the public evaluators and the SP3 product and equal the reported ones
/// bit for bit. The fitted record is also a record the broadcast store accepts, and
/// the store places the satellite where the evaluator does.
#[test]
fn reported_fit_error_is_the_error_of_the_broadcast_evaluators() {
    let (_, sp3) = day_180_products();
    let satellite = gps(1);
    for (message, tow_s) in [
        (BroadcastFitMessage::GpsLnav, 93_600.0),
        (BroadcastFitMessage::GpsCnav, 91_800.0),
    ] {
        let toe = GnssWeekTow::new(TimeScale::Gpst, 2425, tow_s).expect("valid reference time");
        let toe_j2000_s = 2425.0 * 604_800.0 + tow_s - GPS_EPOCH_TO_J2000_S;
        let options = BroadcastFitOptions::for_message(message);
        let fit = fit_broadcast_ephemeris(&sp3, satellite, toe, &options).expect("fit converges");

        for solution in [&fit.float, &fit.quantized] {
            let record = &solution.record;
            let mut position_max_m = 0.0_f64;
            let mut position_squares = 0.0_f64;
            let mut clock_max_m = 0.0_f64;
            for index in 0..fit.sample_count {
                let tk_s = options.sample_step_s * index as f64 - 0.5 * options.fit_interval_s;
                let t_j2000_s = toe_j2000_s + tk_s;
                let (source_position_m, source_clock_s) = sp3
                    .position_clock_at_j2000_s(satellite, t_j2000_s)
                    .expect("the product covers the fit interval");
                let ClockRelativity::Term(relativity_s) =
                    sp3.clock_relativity_for_state_s(satellite, t_j2000_s, source_position_m)
                else {
                    panic!("a precise clock leaves the relativistic term to the user");
                };
                let state = evaluator_state(record, tow_s + tk_s);
                let difference = [
                    state.orbit.x_m - source_position_m[0],
                    state.orbit.y_m - source_position_m[1],
                    state.orbit.z_m - source_position_m[2],
                ];
                let distance_m = (difference[0] * difference[0]
                    + difference[1] * difference[1]
                    + difference[2] * difference[2])
                    .sqrt();
                position_max_m = position_max_m.max(distance_m);
                position_squares += distance_m * distance_m;
                let clock_m = C_M_S
                    * (state.clock.dt_clock_poly_s + state.clock.dt_rel_s
                        - (source_clock_s + relativity_s));
                clock_max_m = clock_max_m.max(clock_m.abs());
            }
            let position_rms_m = (position_squares / fit.sample_count as f64).sqrt();
            assert_eq!(
                position_max_m.to_bits(),
                solution.accuracy.position_max_m.to_bits(),
                "{message:?}"
            );
            assert_eq!(
                position_rms_m.to_bits(),
                solution.accuracy.position_rms_m.to_bits(),
                "{message:?}"
            );
            assert_eq!(
                clock_max_m.to_bits(),
                solution.accuracy.clock_max_m.to_bits(),
                "{message:?}"
            );
        }

        let mut store = BroadcastEphemeris::new(vec![fit.quantized.record])
            .expect("the fitted record is a valid broadcast record");
        // A CNAV fit states no accuracy, and the latest usable record has to state one.
        store.set_selection_policy(
            sidereon_core::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference,
        );
        let (position_m, clock_s) = store
            .position_clock_at_j2000_s(satellite, toe_j2000_s + 600.0)
            .expect("the store selects the fitted record");
        let state = evaluator_state(&fit.quantized.record, tow_s + 600.0);
        assert_eq!(
            position_m.map(f64::to_bits),
            [state.orbit.x_m, state.orbit.y_m, state.orbit.z_m].map(f64::to_bits),
            "{message:?}"
        );
        assert_eq!(
            clock_s.to_bits(),
            (state.clock.dt_clock_poly_s + state.clock.dt_rel_s).to_bits(),
            "{message:?}"
        );
    }
}

/// The transmitted records are on the grid `quantize_broadcast_record` uses: each
/// ephemeris and clock field of every GPS LNAV and CNAV record of the two broadcast
/// products is a multiple of its scale factor to the precision the product prints.
///
/// A RINEX navigation value has thirteen significant digits, so the stated value is
/// within `5e-13` of the transmitted one, relative, and the nearest multiple of the
/// scale factor is the transmitted value. A scale factor coarser than the
/// transmitted one would move a field by up to half of itself, many orders more.
#[test]
fn transmitted_records_lie_on_the_quantization_grid() {
    const PRINT_RESOLUTION: f64 = 5.01e-13;
    let mut counts = [0_usize; 2];
    for name in [
        "nav/ESBC00DNK_R_20201770000_01D_MN.rnx",
        "nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx",
    ] {
        let nav = broadcast(name);
        for record in nav.records() {
            let Some(message) = message_of(record) else {
                continue;
            };
            let label = format!("{name} {} toe {} s", record.satellite_id, record.toe.tow_s);
            let quantized = quantize_broadcast_record(record)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            let stated = parameter_values(record);
            let on_grid = parameter_values(&quantized);
            assert_eq!(stated.len(), on_grid.len(), "{label}");
            for (index, (stated, on_grid)) in stated.iter().zip(&on_grid).enumerate() {
                assert!(
                    (on_grid - stated).abs() <= PRINT_RESOLUTION * stated.abs(),
                    "{label} field {index}: stated {stated:e}, on the grid {on_grid:e}"
                );
            }
            counts[usize::from(message == BroadcastFitMessage::GpsCnav)] += 1;
        }
    }
    assert_eq!(counts, [259, 2]);
}

/// A transmitted record with one field made invalid has no accuracy. The first
/// GPS LNAV record of the station file is edited one field at a time; for each
/// edit `satellite_state`, the evaluator of the record, refuses it, and
/// `broadcast_record_fit_accuracy` returns that refusal at the first sample of the
/// interval instead of a position difference.
#[test]
fn an_edited_transmitted_record_the_evaluator_refuses_has_no_accuracy() {
    let nav = broadcast("nav/ESBC00DNK_R_20201770000_01D_MN.rnx");
    let sp3 = precise("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let options = BroadcastFitOptions::default();
    let record = *nav
        .records()
        .iter()
        .find(|record| message_of(record) == Some(BroadcastFitMessage::GpsLnav))
        .expect("the station file has GPS LNAV records");
    let constants = ConstellationConstants::GPS;
    let evaluator = |record: &BroadcastRecord| {
        satellite_state(
            &record.elements,
            &record.clock,
            &constants,
            record.toe.tow_s,
            0.0,
            false,
        )
    };
    assert!(evaluator(&record).is_ok());

    type Edit = fn(&mut BroadcastRecord);
    let edits: [(&str, Edit); 6] = [
        ("sqrt_a negated", |record| {
            record.elements.sqrt_a = -record.elements.sqrt_a
        }),
        ("e negated", |record| record.elements.e = -record.elements.e),
        ("e = 1", |record| record.elements.e = 1.0),
        ("e = 1.5", |record| record.elements.e = 1.5),
        ("toe_sow = 700000", |record| {
            record.elements.toe_sow = 700_000.0
        }),
        ("toc_sow = -16", |record| record.clock.toc_sow = -16.0),
    ];
    for (label, edit) in edits {
        let mut edited = record;
        edit(&mut edited);
        let refusal = evaluator(&edited).expect_err(label);
        match broadcast_record_fit_accuracy(&sp3, &edited, &options) {
            Err(BroadcastFitError::RecordState { tk_s, source }) => {
                assert_eq!(tk_s, -7_200.0, "{label}");
                assert_eq!(source, refusal, "{label}");
            }
            other => panic!("{label}: {other:?}"),
        }
    }
}

/// The transmitted G01 CNAV record of 2026 day 180 with `√A` negated: the CNAV
/// evaluator refuses it, so it has no accuracy, and it has no place on the CNAV
/// grid, where `ΔA = (√A)² - A_ref` would have lost the sign.
#[test]
fn a_cnav_record_with_a_negative_sqrt_a_has_no_grid_and_no_accuracy() {
    let (nav, sp3) = day_180_products();
    let record = *nav
        .records()
        .iter()
        .find(|record| message_of(record) == Some(BroadcastFitMessage::GpsCnav))
        .expect("the broadcast product has GPS CNAV records");
    assert!(quantize_broadcast_record(&record).is_ok());

    let mut negated = record;
    negated.elements.sqrt_a = -record.elements.sqrt_a;
    assert_eq!(
        quantize_broadcast_record(&negated),
        Err(BroadcastQuantizeError::OutOfRange {
            field: "sqrt_a",
            value: negated.elements.sqrt_a
        })
    );
    let options = BroadcastFitOptions::for_message(BroadcastFitMessage::GpsCnav);
    let cnav = negated.cnav.expect("CNAV extension");
    let refusal = satellite_state_cnav(
        &negated.elements,
        &CnavRates {
            adot_m_s: cnav.adot_m_s,
            delta_n0_dot_rad_s2: cnav.delta_n0_dot_rad_s2,
        },
        &negated.clock,
        &ConstellationConstants::GPS,
        negated.toe.tow_s,
        0.0,
    )
    .expect_err("the CNAV evaluator refuses a negative sqrt_a");
    match broadcast_record_fit_accuracy(&sp3, &negated, &options) {
        Err(BroadcastFitError::RecordState { tk_s, source }) => {
            assert_eq!(tk_s, -5_400.0);
            assert_eq!(source, refusal);
        }
        other => panic!("{other:?}"),
    }
}

/// The fitted values of a record: elements, clock and, for CNAV, the rate terms.
fn parameter_values(record: &BroadcastRecord) -> Vec<f64> {
    let elements = &record.elements;
    let mut values = vec![
        elements.sqrt_a,
        elements.e,
        elements.m0,
        elements.delta_n,
        elements.omega0,
        elements.i0,
        elements.omega,
        elements.omega_dot,
        elements.idot,
        elements.cuc,
        elements.cus,
        elements.crc,
        elements.crs,
        elements.cic,
        elements.cis,
        record.clock.af0,
        record.clock.af1,
        record.clock.af2,
    ];
    if let Some(cnav) = record.cnav {
        values.push(cnav.adot_m_s);
        values.push(cnav.delta_n0_dot_rad_s2);
    }
    values
}

fn accuracy_values(accuracy: &BroadcastFitAccuracy) -> [f64; 8] {
    [
        accuracy.position_max_m,
        accuracy.position_rms_m,
        accuracy.orbit_ure_max_m,
        accuracy.orbit_ure_rms_m,
        accuracy.clock_max_m,
        accuracy.clock_rms_m,
        accuracy.ure_max_m,
        accuracy.ure_rms_m,
    ]
}

/// The bits of a fit: the binary64 set, the set on the grid, and the accuracy of
/// each.
fn fit_bits(fit: &BroadcastFit) -> Vec<u64> {
    let mut values = parameter_values(&fit.float.record);
    values.extend(parameter_values(&fit.quantized.record));
    values.extend(accuracy_values(&fit.float.accuracy));
    values.extend(accuracy_values(&fit.quantized.accuracy));
    values.into_iter().map(f64::to_bits).collect()
}

fn assert_locked(label: &str, fit: &BroadcastFit, expected: &[u64]) {
    let actual = fit_bits(fit);
    assert!(
        actual == expected,
        "{label}: the fit moved. Actual bits:\n{}",
        actual
            .iter()
            .map(|bits| format!("    {bits:#018x},\n"))
            .collect::<String>()
    );
}

/// Regression lock. No reference implementation gives these values; they are this
/// library's LNAV fit of G01 about 2020-06-25 06:00:00 GPST to the CODE product, in
/// the order of [`fit_bits`].
const G01_LNAV_2020_177_0600_BITS: [u64; 52] = [
    0x40b421b59e810f7f,
    0x3f847d1a3b70cf84,
    0x3ffaf2b4c8c5cad1,
    0x3e3234b7ef921dbd,
    0x4004950cb170cfc8,
    0x3fef617ef9e8c5f3,
    0x3fe96ac583ea16e6,
    0xbe41e43d1f75a6d5,
    0xbdce7e680d158c00,
    0xbec53936d326674b,
    0x3ec1a9a3a4d47765,
    0x4075e198152a3bf6,
    0xc0478f56e9235a00,
    0xbe8e76d4d6a59aac,
    0xbe4af2e85789bef2,
    0x3ef0e177a0639e33,
    0x3d9f4ac7bdd05e6e,
    0x3c52db7b5bbabf3a,
    0x40b421b59e800000,
    0x3f847d1a3c000000,
    0x3ffaf2b4c8d9733b,
    0x3e32348d7dda226a,
    0x4004950cb167af73,
    0x3fef617ef9cfe41b,
    0x3fe96ac583a19379,
    0xbe41e43ee8c6e092,
    0xbdce6f26580a8e9b,
    0xbec5380000000000,
    0x3ec1a80000000000,
    0x4075e18000000000,
    0xc047900000000000,
    0xbe8e800000000000,
    0xbe4c000000000000,
    0x3ef0e18000000000,
    0x3d9f800000000000,
    0x0000000000000000,
    0x3fd3bcc10e12b9a3,
    0x3fb8f6000c997e41,
    0x3fcae9e0487f85b3,
    0x3fad5396bf907de1,
    0x3f9577a40d1345ee,
    0x3f8464000b40a2ef,
    0x3fc98f48516d8496,
    0x3fae03451fe61f65,
    0x3fd39cc0155e5082,
    0x3fb967e9b95d05d0,
    0x3fcb56f9d1337648,
    0x3fad7cbba7f994c2,
    0x3fbe4b893279250c,
    0x3fb0cf753f56d8f6,
    0x3fd5310ddac91bf2,
    0x3fb7e7a77eaf31cc,
];

#[test]
fn lnav_fit_regression_lock() {
    let sp3 = precise("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let toe = GnssWeekTow::new(TimeScale::Gpst, WEEK_2020_177, DAY_2020_177_SOW + 21_600.0)
        .expect("valid reference time");
    let fit = fit_broadcast_ephemeris(&sp3, gps(1), toe, &BroadcastFitOptions::default())
        .expect("fit converges");
    assert_eq!((fit.status, fit.nfev, fit.njev), (3, 4, 3));
    assert_locked("G01 LNAV", &fit, &G01_LNAV_2020_177_0600_BITS);
}

/// Regression lock. This library's CNAV fit of G01 about 2026-06-29 01:30:00 GPST
/// to the IGS ultra-rapid product, in the order of [`fit_bits`].
const G01_CNAV_2026_180_0130_BITS: [u64; 56] = [
    0x40b4219afc6f5a16,
    0x3f5d725739d93bde,
    0x400805fdb34f36aa,
    0x3e337d2d237abded,
    0x3ff01969c0b41be4,
    0x3feea07d419a81cb,
    0x3fca46388abd4312,
    0xbe41c7137f7a90c7,
    0x3defe270adf1e02d,
    0x3ed4e0d05f4fee62,
    0x3ec0ab66834035d8,
    0x4075286f5e8ae7f8,
    0x40584f14b52f526b,
    0xbe4d9be672c3f4ae,
    0x3e5276261cd5e36d,
    0x3f2ee6ef76b0ff9a,
    0xbda5bf36c628734f,
    0x3c52455860e9ede1,
    0x3f6333978fcefbe7,
    0xbd206daefdc2efc9,
    0x40b4219afc708eac,
    0x3f5d725740000000,
    0x400805fdb3455afd,
    0x3e337d3de8c42e08,
    0x3ff01969c0b51a81,
    0x3feea07d41bb7d0e,
    0x3fca46388aaaa4f4,
    0xbe41c70e893a18d9,
    0x3defe1db93257c34,
    0x3ed4e10000000000,
    0x3ec0ac0000000000,
    0x4075287000000000,
    0x40584f0000000000,
    0xbe4e000000000000,
    0x3e52000000000000,
    0x3f2ee6ef80000000,
    0xbda5c00000000000,
    0x3c54000000000000,
    0x3f63340000000000,
    0xbd206e97b23812fc,
    0x3fa630b7ceec4339,
    0x3f93f66e96fe1253,
    0x3f8fc2651b6857e3,
    0x3f7591eeff9af36d,
    0x3f9e50eb7de5d1ac,
    0x3f8790cf4d3461ca,
    0x3fa4f7f78ae81b1b,
    0x3f888ee28afc547e,
    0x3fa9074fd85fe03c,
    0x3f98283e31c335b9,
    0x3f8bb5d0132f9d5e,
    0x3f777db74e0ae740,
    0x3fa0e0dd4d506433,
    0x3f885474e27f544f,
    0x3fa79f77bac48f50,
    0x3f895d3f0907f0f9,
];

#[test]
fn cnav_fit_regression_lock() {
    let (_, sp3) = day_180_products();
    let toe = GnssWeekTow::new(TimeScale::Gpst, 2425, 91_800.0).expect("valid reference time");
    let fit = fit_broadcast_ephemeris(
        &sp3,
        gps(1),
        toe,
        &BroadcastFitOptions::for_message(BroadcastFitMessage::GpsCnav),
    )
    .expect("fit converges");
    assert_eq!((fit.status, fit.nfev, fit.njev), (3, 4, 3));
    assert_locked("G01 CNAV", &fit, &G01_CNAV_2026_180_0130_BITS);
}

/// A precise product read as a source that states its epochs in another time
/// scale: at the label of an instant in `scale` it holds the state the product
/// holds at the GPS-time label of that instant, `label_minus_gps_s` earlier.
struct Relabelled<'a> {
    product: &'a Sp3,
    scale: TimeScale,
    label_minus_gps_s: f64,
}

impl EphemerisSource for Relabelled<'_> {
    fn query_time_scale(&self) -> Option<TimeScale> {
        Some(self.scale)
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.product
            .position_clock_at_j2000_s(sat, t_j2000_s - self.label_minus_gps_s)
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        self.product
            .clock_relativity_s(sat, t_j2000_s - self.label_minus_gps_s)
    }

    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        self.product.clock_relativity_for_state_s(
            sat,
            t_j2000_s - self.label_minus_gps_s,
            position_m,
        )
    }
}

/// The CODE product is in GPS time. Read as a product in TAI (19 s ahead of GPS
/// time), in UTC (18 s behind it on 2020-06-25, with TAI - UTC at 37 s), in
/// GLONASS time (UTC + 3 h) or in BeiDou time (14 s behind GPS time), it states
/// the same orbit and clock at other labels, and the fit of G01 about 06:00:00 GPS
/// time is the regression lock of the GPS-time product bit for bit. The sample
/// epochs are whole seconds, so each label is exact.
#[test]
fn a_product_in_another_time_scale_gives_the_fit_of_the_gps_time_product() {
    let sp3 = precise("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    assert_eq!(sp3.query_time_scale(), Some(TimeScale::Gpst));
    let toe = GnssWeekTow::new(TimeScale::Gpst, WEEK_2020_177, DAY_2020_177_SOW + 21_600.0)
        .expect("valid reference time");
    let options = BroadcastFitOptions::default();
    let from_gps_time =
        fit_broadcast_ephemeris(&sp3, gps(1), toe, &options).expect("fit converges");
    let transmitted = broadcast("nav/ESBC00DNK_R_20201770000_01D_MN.rnx");
    let record = transmitted
        .records()
        .iter()
        .find(|record| record.satellite_id == gps(1) && record.toe == toe)
        .expect("G01 transmitted a record about 06:00:00");
    let record_accuracy = broadcast_record_fit_accuracy(&sp3, record, &options)
        .expect("the product covers the interval");

    for (scale, label_minus_gps_s) in [
        (TimeScale::Tai, 19.0),
        (TimeScale::Utc, -18.0),
        (TimeScale::Glonasst, 10_800.0 - 18.0),
        (TimeScale::Bdt, -14.0),
    ] {
        let relabelled = Relabelled {
            product: &sp3,
            scale,
            label_minus_gps_s,
        };
        let fit = fit_broadcast_ephemeris(&relabelled, gps(1), toe, &options)
            .unwrap_or_else(|error| panic!("{scale:?}: {error}"));
        assert_eq!(
            (fit.status, fit.nfev, fit.njev),
            (from_gps_time.status, from_gps_time.nfev, from_gps_time.njev),
            "{scale:?}"
        );
        assert_locked(
            &format!("G01 LNAV from a {scale:?} product"),
            &fit,
            &G01_LNAV_2020_177_0600_BITS,
        );
        let accuracy = broadcast_record_fit_accuracy(&relabelled, record, &options)
            .unwrap_or_else(|error| panic!("{scale:?}: {error}"));
        assert_eq!(
            accuracy_values(&accuracy).map(f64::to_bits),
            accuracy_values(&record_accuracy).map(f64::to_bits),
            "{scale:?}"
        );
    }
}
