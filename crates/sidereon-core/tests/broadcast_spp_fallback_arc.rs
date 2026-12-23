//! Reference-arc validation for the first-class broadcast SPP path and the
//! precise-with-broadcast fallback entry, on the committed 2020 DOY177 IGS data:
//! ESBC00DNK GPS observations, the ESBC mixed broadcast navigation, and the COD
//! MGEX final precise SP3, all at the first observation epoch (2020-06-25
//! 00:00:00 GPST).
//!
//! What it pins:
//!
//! 1. Broadcast-vs-precise agreement: a broadcast-only SPP fix and a precise SPP
//!    fix on the same GPS C1C pseudoranges agree to within a LABELED 8 m bound at
//!    each epoch of the arc (5.66 m and 5.73 m measured). This is the physical
//!    broadcast signal-in-space accuracy delta, not a bit-exact claim (the
//!    broadcast orbit/clock is a fit/extrapolation where the precise product is
//!    post-processed, and the single-frequency model subtracts the broadcast TGD
//!    where the precise ionosphere-free clock has none; the per-satellite error
//!    partly absorbs into the receiver clock, leaving a few-metre position
//!    difference). The underlying orbit RMS is ~1-2 m and the clock RMS 0.69 m,
//!    measured directly by the `broadcast_comparison` SISRE gate.
//! 2. Precise-present byte identity: with a precise product covering the epoch,
//!    `solve_with_fallback` is bit-for-bit identical to `solve` on that SP3 and
//!    reports `FixSource::Precise` (exact).
//! 3. Fallback to broadcast: with no precise product (or none covering the
//!    epoch), `solve_with_fallback` produces the broadcast fix bit-for-bit and
//!    reports `FixSource::Broadcast` carrying the precise selection's rejection
//!    reason, never a silent substitution.
//! 4. Limits and coarse search: `solve_with_fallback_with_options` and
//!    `solve_with_doppler_velocity_with_policy` give the bits of the calls without a
//!    policy where the default limits hold, and a refused fix never changes the
//!    source.
//! 5. Separate broadcast inputs reach the broadcast solve alone and have to state the
//!    same measurement.
#![cfg(sidereon_repo_tests)]

use sidereon_core::astro::math::least_squares::SolveError;
use sidereon_core::astro::time::model::JulianDateSplit;
use sidereon_core::astro::time::split_julian_date;
use sidereon_core::astro::time::ExactEpoch;
use sidereon_core::constants::{F_L1_HZ, SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_MINUTE};
use sidereon_core::ephemeris::{BroadcastEphemeris, Sp3};
use sidereon_core::estimation::recipe::SolverRecipe;
use sidereon_core::observables::j2000_seconds_from_split;
use sidereon_core::positioning::{
    solve, solve_broadcast, solve_static, solve_with_doppler_velocity_with_options,
    solve_with_doppler_velocity_with_policy, solve_with_fallback, solve_with_fallback_with_options,
    solve_with_placement_pseudoranges_and_policy, solve_with_policy, solve_with_solver_and_policy,
    BroadcastReason, Corrections, DopplerEarthRotation, DopplerObservation, DopplerVelocityOptions,
    EphemerisSource, FallbackError, FallbackOptions, FallbackPolicyError, FixSource,
    KlobucharCoeffs, Observation, ReceiverSolution, SolveInputs, SolvePolicy, SolvePolicyError,
    SourcedSolution, SppDopplerSolution, SppError, SppPlacementOptions, StaticEpoch,
    StaticSolveError, StaticSolveOptions, SurfaceMet, MAX_COARSE_SEARCH_SEEDS,
};
use sidereon_core::quality::{
    fde_spp, FdeOptions, FdeSppOptions, SolutionValidationError, SolutionValidationOptions,
};
use sidereon_core::rinex::observations::{
    observation_values, ObsEpoch, ObsEpochTime, ObservationFilter, RinexObs,
};
use sidereon_core::staleness::{select_sp3, DegradationKind, SelectionError, StalenessPolicy};
use sidereon_core::GnssSystem;
use std::path::PathBuf;

fn fixture_path(parts: &[&str]) -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for part in parts {
        path.push(part);
    }
    path
}

fn load_text(parts: &[&str]) -> String {
    let path = fixture_path(parts);
    std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read fixture {path:?}: {err}"))
}

fn broadcast_store() -> BroadcastEphemeris {
    let nav = load_text(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    BroadcastEphemeris::from_nav(&nav).expect("parse ESBC broadcast NAV")
}

fn precise_sp3() -> Sp3 {
    let bytes = std::fs::read(fixture_path(&[
        "sp3",
        "COD0MGXFIN_20201770000_01D_05M_ORB.SP3",
    ]))
    .expect("read COD precise SP3");
    Sp3::parse(&bytes).expect("parse COD precise SP3")
}

fn precise_sp3_with_accuracy() -> Sp3 {
    let bytes = std::fs::read(fixture_path(&[
        "sp3",
        "COD0MGXFIN_20201770000_01D_05M_ORB.SP3",
    ]))
    .expect("read COD precise SP3");
    let mut with_accuracy = Vec::with_capacity(bytes.len());
    let mut records_with_accuracy = 0;
    for line in bytes.split_inclusive(|byte| *byte == b'\n') {
        if line.starts_with(b"PG01") {
            let mut record = line.strip_suffix(b"\n").unwrap_or(line).to_vec();
            record.resize(record.len().max(73), b' ');
            record[61..63].copy_from_slice(b" 0");
            record[64..66].copy_from_slice(b" 0");
            record[67..69].copy_from_slice(b" 0");
            record[70..73].copy_from_slice(b"  0");
            with_accuracy.extend_from_slice(&record);
            if line.ends_with(b"\n") {
                with_accuracy.push(b'\n');
            }
            records_with_accuracy += 1;
        } else {
            with_accuracy.extend_from_slice(line);
        }
    }
    assert!(
        records_with_accuracy > 0,
        "fixture must contain GPS G01 records"
    );
    Sp3::parse(&with_accuracy).expect("parse COD precise SP3 with G01 accuracy")
}

/// An SP3 whose coverage (2026 DOY120) lies entirely after the 2020 query epoch,
/// so the staleness selection finds no product at or before the epoch.
fn wrong_epoch_sp3() -> Sp3 {
    let bytes = std::fs::read(fixture_path(&[
        "sp3",
        "IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3",
    ]))
    .expect("read IGS 2026 SP3");
    Sp3::parse(&bytes).expect("parse IGS 2026 SP3")
}

fn civil_to_julian_split(epoch: ObsEpochTime) -> JulianDateSplit {
    let (jd_whole, fraction) = split_julian_date(
        epoch.year,
        i32::from(epoch.month),
        i32::from(epoch.day),
        i32::from(epoch.hour),
        i32::from(epoch.minute),
        epoch.second,
    );
    JulianDateSplit::new(jd_whole, fraction).expect("valid split Julian date")
}

/// Build the GPS-only first-epoch SPP inputs from the ESBC observation file.
/// Troposphere-only corrections with zero Klobuchar, matching the deterministic
/// GPS C1C configuration the SPP unit tests use on this arc.
fn first_epoch_inputs() -> SolveInputs {
    let obs = esbc_obs();
    let epoch = obs.epochs().first().expect("at least one obs epoch");
    let inputs = epoch_inputs(&obs, epoch);
    assert!(
        inputs.observations.len() >= 5,
        "need a redundant GPS set, got {}",
        inputs.observations.len()
    );
    inputs
}

fn esbc_obs() -> RinexObs {
    let obs_text = load_text(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
    RinexObs::parse(&obs_text).expect("parse ESBC observation file")
}

/// The GPS C1C SPP inputs of one ESBC epoch, as [`first_epoch_inputs`] builds them.
fn epoch_inputs(obs: &RinexObs, epoch: &ObsEpoch) -> SolveInputs {
    let time = epoch.epoch.expect("the first epoch carries a time");
    let split = civil_to_julian_split(time);
    let t_rx_j2000_s =
        j2000_seconds_from_split(split.jd_whole, split.fraction).expect("valid split");
    let sod = f64::from(time.hour) * SECONDS_PER_HOUR
        + f64::from(time.minute) * SECONDS_PER_MINUTE
        + time.second;

    let filter = ObservationFilter::from_entries([(GnssSystem::Gps, vec!["C1C".to_string()])]);
    let values = observation_values(obs, epoch, &filter).expect("observation values");
    let mut observations: Vec<Observation> = Vec::new();
    for (sat, rows) in values {
        if sat.system != GnssSystem::Gps {
            continue;
        }
        if let Some(code_m) = rows.iter().find(|r| r.code == "C1C").and_then(|r| r.value) {
            observations.push(Observation {
                satellite_id: sat,
                pseudorange_m: code_m,
            });
        }
    }

    let approx = obs.header().approx_position_m.expect("APPROX POSITION XYZ");

    SolveInputs {
        observations,
        t_rx_j2000_s,
        t_rx_second_of_day_s: sod,
        day_of_year: 177.0 + sod / SECONDS_PER_DAY,
        initial_guess: [approx[0], approx[1], approx[2], 0.0],
        corrections: Corrections {
            ionosphere: false,
            troposphere: true,
        },
        klobuchar: KlobucharCoeffs {
            alpha: [0.0; 4],
            beta: [0.0; 4],
        },
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: std::collections::BTreeMap::new(),
        met: SurfaceMet {
            pressure_hpa: 1013.25,
            temperature_k: 288.15,
            relative_humidity: 0.5,
        },
        robust: None,
        pseudorange_code: sidereon_core::positioning::PseudorangeCode::SingleFrequency,
        qzss_clock: sidereon_core::positioning::QzssClock::Gps,
        troposphere_model: sidereon_core::positioning::TroposphereModel::Rtklib,
    }
}

#[allow(clippy::disallowed_methods)] // literal exponents
fn position_delta_m(a: &ReceiverSolution, b: &ReceiverSolution) -> f64 {
    let pa = a.position.as_array();
    let pb = b.position.as_array();
    ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2)).sqrt()
}

/// Full byte-for-byte equality of two receiver solutions: every field, with the
/// float fields compared by bit pattern. The fallback's precise-present and
/// broadcast paths must reproduce the corresponding direct solve exactly, so this
/// checks the whole solution, not just the position.
fn assert_solution_bits_eq(a: &ReceiverSolution, b: &ReceiverSolution) {
    assert_eq!(a.position.x_m.to_bits(), b.position.x_m.to_bits());
    assert_eq!(a.position.y_m.to_bits(), b.position.y_m.to_bits());
    assert_eq!(a.position.z_m.to_bits(), b.position.z_m.to_bits());
    assert_eq!(a.geodetic, b.geodetic);
    assert_eq!(a.rx_clock_s.to_bits(), b.rx_clock_s.to_bits());
    assert_eq!(a.rx_clock_drift_s_s, b.rx_clock_drift_s_s);
    assert_eq!(a.system_clocks_s.len(), b.system_clocks_s.len());
    for ((a_sys, a_clk), (b_sys, b_clk)) in a.system_clocks_s.iter().zip(b.system_clocks_s.iter()) {
        assert_eq!(a_sys, b_sys);
        assert_eq!(a_clk.to_bits(), b_clk.to_bits());
    }
    assert_eq!(a.dop, b.dop);
    assert_eq!(
        a.position_covariance
            .ecef_m2
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b.position_covariance
            .ecef_m2
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        a.position_covariance
            .enu_m2
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b.position_covariance
            .enu_m2
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        a.residuals_m
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b.residuals_m
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(a.used_sats, b.used_sats);
    assert_eq!(a.rejected_sats, b.rejected_sats);
    assert_eq!(a.metadata, b.metadata);
}

/// LABELED broadcast-vs-precise accuracy delta. On identical L1 C1C pseudoranges
/// the broadcast-only and precise SPP fixes differ by the broadcast signal-in-space
/// error mapped through the geometry: the broadcast orbit error (~1-2 m RMS 3D) and
/// the broadcast clock's scatter about the precise clock (0.69 m RMS, 0.64 m with
/// the common datum removed, measured by the `broadcast_comparison` SISRE gate), plus
/// the remaining difference between the sources, the broadcast TGD the model
/// subtracts for single-frequency code where the precise ionosphere-free clock has
/// none. Both clocks carry the relativistic term. The measured delta is 5.66 m and
/// 5.73 m at the arc's two epochs; the 8 m bound is 40% above the larger, not a
/// bit-exact claim (two orbit/clock sources legitimately differ).
const BROADCAST_VS_PRECISE_POSITION_BOUND_M: f64 = 8.0;

#[test]
fn broadcast_spp_agrees_with_precise_spp_within_labeled_bound() {
    let inputs = first_epoch_inputs();
    let store = broadcast_store();
    let sp3 = precise_sp3();

    let broadcast = solve_broadcast(&store, &inputs, true).expect("broadcast-only SPP");
    let precise = solve(&sp3, &inputs, true).expect("precise SPP");

    assert!(
        broadcast.metadata.converged,
        "broadcast solve must converge"
    );
    assert!(precise.metadata.converged, "precise solve must converge");

    let delta = position_delta_m(&broadcast, &precise);
    eprintln!("broadcast-vs-precise SPP position delta = {delta:.4} m");
    // Non-tautological lower bound: a degenerate/zeroed source would collapse the
    // two solutions onto each other; a real broadcast-vs-precise pair differs.
    assert!(
        delta > 0.01,
        "broadcast and precise SPP are implausibly identical ({delta} m)"
    );
    assert!(
        delta < BROADCAST_VS_PRECISE_POSITION_BOUND_M,
        "broadcast SPP disagrees with precise SPP by {delta:.4} m \
         (> {BROADCAST_VS_PRECISE_POSITION_BOUND_M} m)"
    );
}

/// The broadcast-vs-precise SPP position delta at every epoch of the arc with at least
/// five GPS observations (two epochs, 5.66 m and 5.73 m measured), under the same
/// labeled bound. Every such epoch must solve on both sources.
#[test]
fn broadcast_vs_precise_spp_delta_over_the_arc() {
    let obs = esbc_obs();
    let store = broadcast_store();
    let sp3 = precise_sp3();
    let mut worst_m = 0.0_f64;
    let mut count = 0usize;
    for epoch in obs.epochs() {
        if epoch.epoch.is_none() {
            continue;
        }
        let inputs = epoch_inputs(&obs, epoch);
        if inputs.observations.len() < 5 {
            continue;
        }
        let broadcast = solve_broadcast(&store, &inputs, true).expect("broadcast-only SPP");
        let precise = solve(&sp3, &inputs, true).expect("precise SPP");
        let delta = position_delta_m(&broadcast, &precise);
        worst_m = worst_m.max(delta);
        count += 1;
    }
    assert_eq!(
        count, 2,
        "the arc has two epochs with five or more GPS observations"
    );
    assert!(
        worst_m < BROADCAST_VS_PRECISE_POSITION_BOUND_M,
        "max broadcast-vs-precise delta {worst_m:.4} m"
    );
}

#[test]
fn fallback_uses_precise_byte_identically_when_it_covers_the_epoch() {
    let inputs = first_epoch_inputs();
    let store = broadcast_store();
    let sp3 = precise_sp3();

    let direct = solve(&sp3, &inputs, true).expect("precise SPP");
    let products = [sp3];
    let sourced = solve_with_fallback(&products, &store, &inputs, StalenessPolicy::days(3.0), true)
        .expect("fallback solve");

    match &sourced.source {
        FixSource::Precise(meta) => {
            assert_eq!(meta.kind, DegradationKind::Exact);
            assert_eq!(meta.staleness_s, 0.0);
        }
        other => panic!("expected precise-exact source, got {other:?}"),
    }
    assert!(sourced.source.is_precise_exact());
    // The precise-present path must change no output bit versus solving the SP3
    // directly: the fallback is purely additive.
    assert_solution_bits_eq(&sourced.solution, &direct);
}

#[test]
fn sp3_selection_preserves_scalar_and_exact_accuracy_variance() {
    let inputs = first_epoch_inputs();
    let products = [precise_sp3_with_accuracy()];
    let selection = select_sp3(&products, inputs.t_rx_j2000_s, StalenessPolicy::days(3.0))
        .expect("exact SP3 selection");
    let satellite = sidereon_core::GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid GPS G01");
    let raw_accuracy = products[0]
        .record_accuracy_codes(satellite, 0)
        .expect("G01 raw record accuracy")
        .p
        .expect("G01 P-record accuracy");
    assert_eq!(raw_accuracy.axis_exponents, [Some(0); 3]);
    assert_eq!(raw_accuracy.clock_exponent, Some(0));
    let selection_epoch =
        ExactEpoch::from_binary_j2000_seconds(inputs.t_rx_j2000_s).expect("binary receive epoch");
    let state_epoch = selection_epoch
        .clone()
        .checked_sub_binary_seconds(0.071_234_567_890_123)
        .expect("binary transmit offset");

    let direct_scalar = products[0].ephemeris_variance_m2(
        satellite,
        state_epoch.j2000_seconds(),
        selection_epoch.j2000_seconds(),
    );
    let selected_scalar = selection.ephemeris_variance_m2(
        satellite,
        state_epoch.j2000_seconds(),
        selection_epoch.j2000_seconds(),
    );
    assert!(
        direct_scalar > 0.0,
        "fixture must exercise retained SP3 accuracy"
    );
    assert_eq!(selected_scalar.to_bits(), direct_scalar.to_bits());

    let direct_exact =
        products[0].ephemeris_variance_at_epoch_query(satellite, &state_epoch, &selection_epoch);
    let selected_exact =
        selection.ephemeris_variance_at_epoch_query(satellite, &state_epoch, &selection_epoch);
    assert!(
        direct_exact > 0.0,
        "fixture must exercise exact retained accuracy"
    );
    assert_eq!(selected_exact.to_bits(), direct_exact.to_bits());
}

#[test]
fn fallback_drops_to_broadcast_when_no_precise_product_is_supplied() {
    let inputs = first_epoch_inputs();
    let store = broadcast_store();

    let broadcast = solve_broadcast(&store, &inputs, true).expect("broadcast-only SPP");
    let sourced = solve_with_fallback(&[], &store, &inputs, StalenessPolicy::days(3.0), true)
        .expect("fallback solve");

    match &sourced.source {
        FixSource::Broadcast(BroadcastReason::PreciseUnavailable(rejection)) => {
            assert_eq!(*rejection, SelectionError::EmptyProductSet);
        }
        other => panic!("expected broadcast (precise-unavailable) source, got {other:?}"),
    }
    assert!(sourced.source.is_broadcast());
    assert_eq!(sourced.source.staleness(), None);
    // The broadcast fix is bit-for-bit the broadcast-only solve.
    assert_solution_bits_eq(&sourced.solution, &broadcast);
}

#[test]
fn fallback_drops_to_broadcast_when_precise_does_not_cover_the_epoch() {
    let inputs = first_epoch_inputs();
    let store = broadcast_store();

    let broadcast = solve_broadcast(&store, &inputs, true).expect("broadcast-only SPP");
    // The only precise product is from 2026; the 2020 epoch precedes it, so the
    // staleness layer has no product at or before the epoch and declines.
    let products = [wrong_epoch_sp3()];
    let sourced = solve_with_fallback(&products, &store, &inputs, StalenessPolicy::days(3.0), true)
        .expect("fallback solve");

    match &sourced.source {
        FixSource::Broadcast(BroadcastReason::PreciseUnavailable(rejection)) => {
            assert!(
                matches!(rejection, SelectionError::NoPriorProduct { .. }),
                "expected NoPriorProduct, got {rejection:?}"
            );
        }
        other => panic!("expected broadcast (precise-unavailable) source, got {other:?}"),
    }
    assert_solution_bits_eq(&sourced.solution, &broadcast);
}

/// A precise SP3 for the prior day (2020 DOY176) whose last epoch precedes the
/// DOY177 00:00 query by one 15-minute step. The staleness layer selects it as a
/// within-cap nearest-prior product, and SP3 interpolation still serves the epoch
/// one step past coverage, so the degraded precise product produces the fix.
fn prior_day_sp3() -> Sp3 {
    let bytes = std::fs::read(fixture_path(&["sp3", "GAP_G01_20201760000_15M.sp3"]))
        .expect("read prior-day SP3");
    Sp3::parse(&bytes).expect("parse prior-day SP3")
}

#[test]
fn fallback_uses_degraded_precise_when_a_stale_product_still_serves_the_epoch() {
    let inputs = first_epoch_inputs();
    let store = broadcast_store();

    // A within-cap nearest-prior precise product is selected (it precedes the
    // epoch by under the 3-day cap) and can still serve the epoch, so the degraded
    // precise product is used: the fallback does not over-eagerly drop to broadcast
    // when stale precise data is usable.
    let products = [prior_day_sp3()];
    let direct = solve(&products[0], &inputs, true).expect("degraded precise SPP");
    let sourced = solve_with_fallback(&products, &store, &inputs, StalenessPolicy::days(3.0), true)
        .expect("fallback solve");

    match &sourced.source {
        FixSource::Precise(meta) => {
            assert_eq!(meta.kind, DegradationKind::NearestPrior);
            assert!(meta.staleness_s > 0.0);
            assert!(meta.staleness_s < StalenessPolicy::days(3.0).max_staleness_s);
        }
        other => panic!("expected precise-degraded source, got {other:?}"),
    }
    assert!(sourced.source.is_precise());
    assert!(!sourced.source.is_precise_exact());
    // The degraded-precise path is bit-for-bit identical to solving the selected
    // SP3 directly.
    assert_solution_bits_eq(&sourced.solution, &direct);
}

/// GPS states of 2012, eight years before the arc: within [`wide_cap`], and
/// without a state at the epoch.
fn unserving_sp3() -> Sp3 {
    let bytes = std::fs::read(fixture_path(&["sp3", "COD16792_1030_1330.EPH"]))
        .expect("read CODE 2012 SP3");
    Sp3::parse(&bytes).expect("parse CODE 2012 SP3")
}

fn wide_cap() -> StalenessPolicy {
    StalenessPolicy::days(5000.0)
}

/// The product sets that lead to each source: covering, stale, stale without a
/// state at the epoch, and none.
fn product_sets() -> [(&'static str, Vec<Sp3>); 4] {
    [
        ("covering", vec![precise_sp3()]),
        ("stale", vec![prior_day_sp3()]),
        ("unserving", vec![unserving_sp3()]),
        ("none", Vec::new()),
    ]
}

/// Doppler rows of the epoch's satellites. The values give a velocity and state no
/// motion of the receiver.
fn doppler_rows(inputs: &SolveInputs) -> Vec<DopplerObservation> {
    inputs
        .observations
        .iter()
        .map(|observation| DopplerObservation {
            satellite_id: observation.satellite_id,
            doppler_hz: 40.0 * f64::from(observation.satellite_id.prn) - 600.0,
            carrier_hz: F_L1_HZ,
            sat_clock_drift_s_s: 0.0,
        })
        .collect()
}

/// The Doppler solves with and without a policy on the product of `products`, or on
/// broadcast without one.
fn doppler_solves(
    products: &[Sp3],
    store: &BroadcastEphemeris,
    inputs: &SolveInputs,
    policy: SolvePolicy,
) -> (
    Result<SppDopplerSolution, SppError>,
    Result<SppDopplerSolution, SolvePolicyError>,
) {
    let options = DopplerVelocityOptions::default()
        .with_earth_rotation(DopplerEarthRotation::RangeDerivative);
    let rows = doppler_rows(inputs);
    match products.first() {
        Some(sp3) => (
            solve_with_doppler_velocity_with_options(sp3, inputs, &rows, true, options),
            solve_with_doppler_velocity_with_policy(sp3, inputs, &rows, true, options, policy),
        ),
        None => (
            solve_with_doppler_velocity_with_options(store, inputs, &rows, true, options),
            solve_with_doppler_velocity_with_policy(store, inputs, &rows, true, options, policy),
        ),
    }
}

fn options() -> FallbackOptions<'static> {
    FallbackOptions::default()
        .with_staleness(wide_cap())
        .with_geodetic(true)
}

fn with_policy(
    products: &[Sp3],
    store: &BroadcastEphemeris,
    inputs: &SolveInputs,
    policy: SolvePolicy,
) -> Result<SourcedSolution, FallbackPolicyError> {
    solve_with_fallback_with_options(products, store, inputs, options().with_policy(Some(policy)))
}

/// Every field of a result; the shortest decimal form of a finite `f64` names its bits.
fn text(value: &impl std::fmt::Debug) -> String {
    format!("{value:?}")
}

#[test]
fn default_policy_keeps_solution_error_and_source() {
    let store = broadcast_store();
    let good = first_epoch_inputs();
    let mut few = good.clone();
    few.observations.truncate(3);
    let mut invalid = good.clone();
    invalid.day_of_year = 0.0;
    let default = SolvePolicy::default();
    for (name, products) in product_sets() {
        for inputs in [&good, &few, &invalid] {
            let plain = solve_with_fallback(&products, &store, inputs, wide_cap(), true);
            let no_policy = solve_with_fallback_with_options(&products, &store, inputs, options());
            let policy = with_policy(&products, &store, inputs, default);
            assert_eq!(text(&no_policy), text(&policy), "{name}");
            let same = match (&plain, &policy) {
                (Ok(plain), Ok(policy)) => text(plain) == text(policy),
                (
                    Err(FallbackError::Precise(plain)),
                    Err(FallbackPolicyError::Precise(SolvePolicyError::Solve(policy))),
                )
                | (
                    Err(FallbackError::Broadcast(plain)),
                    Err(FallbackPolicyError::Broadcast(SolvePolicyError::Solve(policy))),
                ) => text(plain) == text(policy),
                _ => false,
            };
            assert!(same, "{name}: {plain:?} against {policy:?}");

            let (plain, policy) = doppler_solves(&products, &store, inputs, default);
            let same = match (&plain, &policy) {
                (Ok(plain), Ok(policy)) => plain.velocity.is_some() && text(plain) == text(policy),
                (Err(plain), Err(SolvePolicyError::Solve(policy))) => text(plain) == text(policy),
                _ => false,
            };
            assert!(same, "{name}, Doppler: {plain:?} against {policy:?}");
        }
    }
}

/// The value a refusal reports.
fn refused_value(error: &SolutionValidationError) -> f64 {
    match *error {
        SolutionValidationError::DegenerateGeometryGdop(value)
        | SolutionValidationError::DegenerateGeometryPdop(value)
        | SolutionValidationError::ImplausiblePosition(value)
        | SolutionValidationError::NoConvergence(value) => value,
        other => panic!("no value in {other:?}"),
    }
}

#[test]
fn each_limit_refuses_the_fix_of_every_source_without_changing_it() {
    type Setter = fn(SolutionValidationOptions, f64) -> SolutionValidationOptions;
    // The name, a limit no fix meets, the next stricter value of a limit, the setter.
    type Limit = (&'static str, f64, fn(f64) -> f64, Setter);
    let limits: [Limit; 5] = [
        ("GDOP", 1e-3, f64::next_down, |o, v| {
            o.with_max_gdop(Some(v))
        }),
        ("PDOP", 1e-3, f64::next_down, |o, v| {
            o.with_max_pdop(Some(v))
        }),
        ("least radius", 8.0e6, f64::next_up, |o, v| {
            o.with_min_plausible_radius_m(v)
        }),
        ("largest radius", 6.345e6, f64::next_down, |o, v| {
            o.with_max_plausible_radius_m(v)
        }),
        ("residual", 1e-6, f64::next_down, |o, v| {
            o.with_max_converged_residual_rms_m(v)
        }),
    ];
    let store = broadcast_store();
    let inputs = first_epoch_inputs();
    for (source, products) in product_sets() {
        let plain = solve_with_fallback(&products, &store, &inputs, wide_cap(), true)
            .expect("a fix without limits");
        let precise = plain.source.is_precise();
        assert_eq!(precise, matches!(source, "covering" | "stale"));
        for (name, impossible, stricter, set) in limits {
            let policy =
                |limit| SolvePolicy::default().with_validation(set(Default::default(), limit));
            let refusal = |limit| {
                let error = with_policy(&products, &store, &inputs, policy(limit))
                    .expect_err("the limit refuses the fix");
                match error {
                    FallbackPolicyError::Precise(SolvePolicyError::Validation(e)) if precise => e,
                    FallbackPolicyError::Broadcast(SolvePolicyError::Validation(e)) if !precise => {
                        e
                    }
                    other => panic!("{source}, {name}: {other:?}"),
                }
            };
            // The limit equal to the value of the fix accepts it, the next one does not.
            let error = refusal(impossible);
            let value = refused_value(&error);
            assert_eq!(refusal(stricter(value)), error, "{source}, {name}");
            let accepted = with_policy(&products, &store, &inputs, policy(value))
                .unwrap_or_else(|e| panic!("{source}, {name}: {e}"));
            assert_eq!(text(&accepted), text(&plain), "{source}, {name}");

            if source != "unserving" {
                let (plain, accepted) = doppler_solves(&products, &store, &inputs, policy(value));
                let (plain, accepted) = (plain.expect("Doppler"), accepted.expect("Doppler"));
                assert_eq!(text(&accepted), text(&plain), "{source}, {name}, Doppler");
                match doppler_solves(&products, &store, &inputs, policy(stricter(value))).1 {
                    Err(SolvePolicyError::Validation(e)) => assert_eq!(e, error),
                    other => panic!("{source}, {name}, Doppler: {other:?}"),
                }
            }
        }
    }
}

/// The default limits hold without a policy too, and a policy without limits returns
/// the fix they refuse.
#[test]
fn each_solve_refuses_a_fix_outside_the_default_limits_unless_told_otherwise() {
    let refused = |error: &SppError| {
        matches!(error, SppError::Singular(SolveError::InvalidInput { field, .. })
            if *field == "solution residual RMS")
            && error.to_string().starts_with("implausible fix")
    };
    let unlimited = SolvePolicy::default().with_validation(SolutionValidationOptions::none());
    let store = broadcast_store();
    let mut inputs = first_epoch_inputs();
    for (k, observation) in inputs.observations.iter_mut().enumerate() {
        observation.pseudorange_m += if k % 2 == 0 { 1.0e5 } else { -1.0e5 };
    }
    for (name, products) in product_sets() {
        let fix = with_policy(&products, &store, &inputs, unlimited).expect("no limits");
        let precise = fix.source.is_precise();
        match solve_with_fallback(&products, &store, &inputs, wide_cap(), true) {
            Err(FallbackError::Precise(e)) if precise => assert!(refused(&e), "{name}: {e}"),
            Err(FallbackError::Broadcast(e)) if !precise => assert!(refused(&e), "{name}: {e}"),
            other => panic!("{name}: {other:?}"),
        }
        let no_policy = solve_with_fallback_with_options(&products, &store, &inputs, options());
        let default = with_policy(&products, &store, &inputs, SolvePolicy::default());
        assert_eq!(text(&no_policy), text(&default), "{name}");
        match (precise, default) {
            (true, Err(FallbackPolicyError::Precise(SolvePolicyError::Validation(_))))
            | (false, Err(FallbackPolicyError::Broadcast(SolvePolicyError::Validation(_)))) => {}
            (_, other) => panic!("{name}: {other:?}"),
        }
        if name != "unserving" {
            let source: &dyn EphemerisSource = match products.first() {
                Some(sp3) => sp3,
                None => &store,
            };
            let error = solve(source, &inputs, true).expect_err("the default limits");
            assert!(refused(&error), "{name}: {error}");
            assert_eq!(
                text(&solve_with_policy(source, &inputs, true, unlimited).expect("no limits")),
                text(&fix.solution)
            );
            let (doppler, unlimited) = doppler_solves(&products, &store, &inputs, unlimited);
            assert!(refused(&doppler.expect_err("the default limits")), "{name}");
            unlimited.expect("no limits");
        }
    }
    let error = solve_broadcast(&store, &inputs, true).expect_err("the default limits");
    assert!(refused(&error));

    let epoch = StaticEpoch::from_solve_inputs(inputs.clone());
    let options = StaticSolveOptions::from_solve_inputs(&inputs, true);
    for epochs in [vec![epoch.clone()], vec![epoch.clone(), epoch]] {
        match solve_static(&store, &epochs, options) {
            Err(StaticSolveError::Singular(SolveError::InvalidInput { field, .. })) => {
                assert_eq!(field, "solution residual RMS");
            }
            other => panic!("{other:?}"),
        }
        solve_static(
            &store,
            &epochs,
            options.with_validation(SolutionValidationOptions::none()),
        )
        .expect("no limits");
    }

    // The limits of the dilution of precision, on a good fix.
    let inputs = first_epoch_inputs();
    let epoch = StaticEpoch::from_solve_inputs(inputs.clone());
    for epochs in [vec![epoch.clone()], vec![epoch.clone(), epoch]] {
        let options = StaticSolveOptions::from_solve_inputs(&inputs, true);
        let fix = solve_static(&store, &epochs, options).expect("a static fix");
        let gdop = fix.geometry_quality.gdop;
        let limits = |gdop| SolutionValidationOptions::default().with_max_gdop(Some(gdop));
        let accepted = solve_static(&store, &epochs, options.with_validation(limits(gdop)));
        assert_eq!(accepted.expect("at the limit").position, fix.position);
        let limits = limits(gdop.next_down());
        match solve_static(&store, &epochs, options.with_validation(limits)) {
            Err(StaticSolveError::Singular(SolveError::InvalidInput { field, .. })) => {
                assert_eq!(field, "solution GDOP");
            }
            other => panic!("{other:?}"),
        }
    }
}

/// The prior-day product ends 900 s before the epoch, which the others cover.
#[test]
fn solves_report_the_satellites_they_extrapolated() {
    let store = broadcast_store();
    let inputs = first_epoch_inputs();
    for (name, products) in product_sets() {
        let fix = solve_with_fallback(&products, &store, &inputs, wide_cap(), true)
            .expect("a fix")
            .solution;
        if name == "stale" {
            assert!(!fix.used_sats.is_empty());
            assert_eq!(fix.extrapolated_sats, fix.used_sats);
        } else {
            assert_eq!(fix.extrapolated_sats, [], "{name}");
        }
    }

    let epochs = [StaticEpoch::from_solve_inputs(inputs.clone())];
    let options = StaticSolveOptions::from_solve_inputs(&inputs, true);
    for (product, extrapolates) in [(prior_day_sp3(), true), (precise_sp3(), false)] {
        let fix = solve_static(&product, &epochs, options).expect("a static fix");
        let reported = fix.extrapolated_sats(&product, &epochs);
        if extrapolates {
            assert_eq!(reported, fix.used_sats);
        } else {
            assert_eq!(reported, [vec![]]);
        }
    }

    // Past the 900 s no satellite has a state.
    let mut late = inputs;
    late.t_rx_j2000_s += 30.0;
    late.t_rx_second_of_day_s += 30.0;
    assert!(matches!(
        solve(&prior_day_sp3(), &late, true),
        Err(SppError::TooFewSatellites { .. })
    ));
}

#[test]
fn coarse_search_runs_on_the_selected_source() {
    let store = broadcast_store();
    let coarse = SolvePolicy::default().with_coarse_search_seeds(Some(24));
    let mut inputs = first_epoch_inputs();
    // No fix comes from this start.
    inputs.initial_guess = [1.0e30, 0.0, 0.0, 0.0];
    for (name, products) in product_sets() {
        let source: &dyn EphemerisSource = match name {
            "covering" | "stale" => &products[0],
            _ => &store,
        };
        assert!(solve_with_fallback(&products, &store, &inputs, wide_cap(), true).is_err());
        let direct = solve_with_policy(source, &inputs, true, coarse).expect("coarse search");
        let sourced = with_policy(&products, &store, &inputs, coarse).expect("coarse search");
        assert_eq!(text(&sourced.solution), text(&direct), "{name}");
        match (&sourced.source, name) {
            (FixSource::Precise(meta), "covering") => assert!(meta.kind.is_exact()),
            (FixSource::Precise(meta), "stale") => assert!(!meta.kind.is_exact()),
            (
                FixSource::Broadcast(BroadcastReason::PreciseDegradedUnusable { error, .. }),
                "unserving",
            ) => assert!(matches!(error, SppError::TooFewSatellites { .. })),
            (FixSource::Broadcast(BroadcastReason::PreciseUnavailable(_)), "none") => {}
            (other, _) => panic!("{name}: {other:?}"),
        }
        if name != "unserving" {
            let (plain, doppler) = doppler_solves(&products, &store, &inputs, coarse);
            assert!(plain.is_err());
            let doppler = doppler.expect("coarse search with Doppler");
            let velocity = doppler.velocity.as_ref().expect("a velocity");
            let mut receiver = doppler.receiver.clone();
            assert_eq!(receiver.rx_clock_drift_s_s, Some(velocity.clock_drift_s_s));
            receiver.rx_clock_drift_s_s = None;
            assert_eq!(text(&receiver), text(&direct), "{name}, Doppler");
        }
    }
}

/// The solves with their own options apply the limits and the coarse search to the
/// position they return, from a start that reaches no fix.
#[test]
fn each_solve_takes_limits_and_a_coarse_search() {
    let store = broadcast_store();
    let sp3 = precise_sp3();
    let near = first_epoch_inputs();
    let mut far = near.clone();
    far.initial_guess = [1.0e30, 0.0, 0.0, 0.0];
    let codes = std::collections::BTreeMap::new();
    type Solve<'a> =
        &'a dyn Fn(&dyn EphemerisSource, &SolveInputs, SolvePolicy) -> Result<[f64; 3], String>;
    let position = |fix: ReceiverSolution| fix.position.as_array();
    let placed: Solve<'_> = &|source, inputs, policy| {
        let placement = SppPlacementOptions::new(&codes);
        solve_with_placement_pseudoranges_and_policy(source, inputs, placement, false, policy)
            .map(position)
            .map_err(|e| e.to_string())
    };
    let trust_region: Solve<'_> = &|source, inputs, policy| {
        let solver = SolverRecipe::NalgebraTrfLegacy;
        solve_with_solver_and_policy(source, inputs, false, solver, policy)
            .map(position)
            .map_err(|e| e.to_string())
    };
    let fde: Solve<'_> = &|source, inputs, policy| {
        let options = FdeSppOptions::new(FdeOptions::default(), policy.validation)
            .with_coarse_search_seeds(policy.coarse_search_seeds);
        let fix = fde_spp(source, inputs, false, &options).map_err(|e| format!("{e:?}"))?;
        // Where the full set gives no fix, RTKLIB's search starts at the geocentre and
        // leaves out a good satellite.
        if fix.excluded.is_empty() {
            Ok(position(fix.solution))
        } else {
            Err(format!("excluded {:?}", fix.excluded))
        }
    };
    let fixed =
        |epochs: usize, source: &dyn EphemerisSource, inputs: &SolveInputs, policy: SolvePolicy| {
            let epochs = vec![StaticEpoch::from_solve_inputs(inputs.clone()); epochs];
            let options = StaticSolveOptions::from_solve_inputs(inputs, false)
                .with_validation(policy.validation)
                .with_coarse_search_seeds(policy.coarse_search_seeds);
            let fix = solve_static(source, &epochs, options).map_err(|e| e.to_string())?;
            // The same epoch twice: leaving one out changes nothing.
            if epochs.len() > 1 {
                assert!(fix
                    .per_epoch_influence
                    .iter()
                    .all(|row| row.position_delta_norm_m.is_some_and(|d| d < 1e-3)));
            }
            Ok(fix.position.as_array())
        };
    let one: Solve<'_> = &|source, inputs, policy| fixed(1, source, inputs, policy);
    let two: Solve<'_> = &|source, inputs, policy| fixed(2, source, inputs, policy);

    let plain = SolvePolicy::default();
    let coarse = plain.with_coarse_search_seeds(Some(24));
    let sources: [(&str, &dyn EphemerisSource); 2] = [("broadcast", &store), ("precise", &sp3)];
    for (source_name, source) in sources {
        for (name, solve) in [
            ("placement", placed),
            ("trust region", trust_region),
            ("FDE", fde),
            ("static, one epoch", one),
            ("static, two epochs", two),
        ] {
            let context = format!("{name}, {source_name}");
            let expected = solve(source, &near, plain).unwrap_or_else(|e| panic!("{context}: {e}"));
            assert!(solve(source, &far, plain).is_err(), "{context}");
            let found = solve(source, &far, coarse).unwrap_or_else(|e| panic!("{context}: {e}"));
            let error_m = (0..3)
                .map(|k| found[k] - expected[k])
                .map(|d| d * d)
                .sum::<f64>()
                .sqrt();
            assert!(error_m < 1e-3, "{context}: {error_m}");
            let limit = plain.validation.with_max_pdop(Some(1e-3));
            for policy in [plain, coarse] {
                assert!(
                    solve(source, &near, policy.with_validation(limit)).is_err(),
                    "{context}"
                );
            }
            for seeds in [MAX_COARSE_SEARCH_SEEDS + 1, usize::MAX] {
                let error = solve(source, &near, plain.with_coarse_search_seeds(Some(seeds)))
                    .expect_err(&context);
                assert!(error.contains("coarse_search_seeds"), "{context}: {error}");
            }
        }
    }
}

/// The options give geodetic coordinates unless the caller states `false`, and the
/// position is the same either way.
#[test]
fn geodetic_coordinates_are_on_by_default() {
    let store = broadcast_store();
    let inputs = first_epoch_inputs();
    let bits = |position: [f64; 3]| position.map(f64::to_bits);

    let start = [0, 1, 2].map(|k| inputs.initial_guess[k]);
    let options = StaticSolveOptions::default().with_initial_position_m(start);
    let epochs = [StaticEpoch::from_solve_inputs(inputs.clone())];
    let fix = |options| solve_static(&store, &epochs, options).expect("static fix");
    let (on, off) = (fix(options), fix(options.with_geodetic(false)));
    assert!(on.geodetic.is_some() && off.geodetic.is_none());
    assert_eq!(bits(on.position.as_array()), bits(off.position.as_array()));

    let options = FallbackOptions::default();
    let fix = |options| {
        solve_with_fallback_with_options(&[], &store, &inputs, options)
            .expect("broadcast fix")
            .solution
    };
    let (on, off) = (fix(options), fix(options.with_geodetic(false)));
    assert!(on.geodetic.is_some() && off.geodetic.is_none());
    assert_eq!(bits(on.position.as_array()), bits(off.position.as_array()));
}

/// The last start of these searches reaches no fix, and the error is still the limit
/// that refused the fix of the first start. The fix has a PDOP
/// above the first limit and a residual RMS of 2.0455 m, above the second, which the broadcast
/// fix meets.
#[test]
fn coarse_search_with_a_refused_fix_does_not_change_the_source() {
    let store = broadcast_store();
    let inputs = first_epoch_inputs();
    let products = [prior_day_sp3()];
    solve(&products[0], &inputs, true).expect("the first start reaches a fix");
    let limits = SolutionValidationOptions::default();
    for (validation, broadcast_accepted) in [
        (limits.with_max_pdop(Some(1e-3)), false),
        (limits.with_max_converged_residual_rms_m(2.044), true),
    ] {
        let policy = SolvePolicy::default()
            .with_validation(validation)
            .with_coarse_search_seeds(Some(6));
        let direct = solve_with_policy(&products[0], &inputs, true, policy).expect_err("refused");
        let first = solve_with_policy(
            &products[0],
            &inputs,
            true,
            SolvePolicy::default().with_validation(validation),
        )
        .expect_err("refused");
        assert!(matches!(first, SolvePolicyError::Validation(_)));
        assert_eq!(text(&direct), text(&first));
        let broadcast = solve_with_policy(&store, &inputs, true, policy);
        assert_eq!(broadcast.is_ok(), broadcast_accepted);
        match with_policy(&products, &store, &inputs, policy) {
            Err(FallbackPolicyError::Precise(error)) => assert_eq!(text(&error), text(&direct)),
            other => panic!("{other:?}"),
        }
    }
}

/// Four satellites leave no redundancy: each start that reaches a fix passes the
/// limits, and none is a candidate.
#[test]
fn coarse_search_without_a_candidate_does_not_change_the_source() {
    let store = broadcast_store();
    let products = [prior_day_sp3()];
    let all = first_epoch_inputs();
    let used = solve(&products[0], &all, true).expect("a fix").used_sats;
    let inputs = used
        .windows(4)
        .map(|four| {
            let mut inputs = all.clone();
            inputs
                .observations
                .retain(|row| four.contains(&row.satellite_id));
            inputs
        })
        .find(|inputs| {
            solve_with_policy(&products[0], inputs, true, SolvePolicy::default()).is_ok()
        })
        .expect("four satellites that give a fix inside the limits");
    // No seed besides the initial guess.
    let policy = SolvePolicy::default().with_coarse_search_seeds(Some(0));
    let result = with_policy(&products, &store, &inputs, policy);
    assert!(
        matches!(
            result,
            Err(FallbackPolicyError::Precise(
                SolvePolicyError::NoCoarseSolution
            ))
        ),
        "{result:?}"
    );
}

#[test]
fn broadcast_inputs_reach_the_broadcast_solve_alone() {
    let store = broadcast_store();
    let mut precise_inputs = first_epoch_inputs();
    precise_inputs.corrections = Corrections::IONO_TROPO;
    precise_inputs.klobuchar.alpha = [1.0e-8, 0.0, 0.0, 0.0];
    // A period so long that the amplitude acts at the epoch's local midnight.
    precise_inputs.klobuchar.beta = [4.0e5, 0.0, 0.0, 0.0];
    let mut broadcast_inputs = precise_inputs.clone();
    broadcast_inputs.klobuchar.alpha = [3.0e-8, 0.0, 0.0, 0.0];
    let mut unusable = precise_inputs.clone();
    unusable.klobuchar.alpha[0] = f64::NAN;
    for policy in [None, Some(SolvePolicy::default())] {
        let options = options().with_policy(policy);
        for (name, products) in product_sets() {
            let call = |broadcast_inputs| {
                solve_with_fallback_with_options(
                    &products,
                    &store,
                    &precise_inputs,
                    options.with_broadcast_inputs(Some(broadcast_inputs)),
                )
            };
            let sourced = call(&broadcast_inputs).expect("a fix");
            let on_precise = matches!(name, "covering" | "stale");
            assert_eq!(sourced.source.is_precise(), on_precise, "{name}");
            let direct = if on_precise {
                solve(&products[0], &precise_inputs, true)
            } else {
                solve(&store, &broadcast_inputs, true)
            };
            assert_eq!(
                text(&sourced.solution),
                text(&direct.expect("a fix")),
                "{name}"
            );
            let same = solve_with_fallback(&products, &store, &precise_inputs, wide_cap(), true)
                .expect("a fix");
            assert_eq!(text(&sourced) == text(&same), on_precise, "{name}");
            // Inputs that cannot be solved matter only where broadcast is solved on.
            match call(&unusable) {
                Ok(unread) => assert!(on_precise && text(&unread) == text(&sourced), "{name}"),
                Err(FallbackPolicyError::Broadcast(SolvePolicyError::Solve(
                    SppError::InvalidInput { field, .. },
                ))) => assert!(!on_precise && field == "klobuchar", "{name}"),
                other => panic!("{name}: {other:?}"),
            }
        }
    }
}

#[test]
fn broadcast_inputs_of_another_measurement_are_refused() {
    type Change = fn(&mut SolveInputs);
    let changes: [(&str, Change); 8] = [
        ("observations", |i| i.observations[0].pseudorange_m += 1.0),
        ("observations", |i| i.observations.swap(0, 1)),
        ("observations", |i| {
            i.observations.pop();
        }),
        ("observations", |i| {
            i.observations[0].satellite_id = i.observations[1].satellite_id;
        }),
        ("pseudorange_code", |i| {
            i.pseudorange_code = sidereon_core::positioning::PseudorangeCode::IonosphereFree;
        }),
        ("t_rx_j2000_s", |i| i.t_rx_j2000_s += 1.0),
        ("t_rx_second_of_day_s", |i| i.t_rx_second_of_day_s += 1.0),
        ("day_of_year", |i| i.day_of_year += 1.0),
    ];
    let store = broadcast_store();
    let inputs = first_epoch_inputs();
    // Refused whichever source would be used.
    for (name, products) in product_sets() {
        for (expected, change) in changes {
            let mut other = inputs.clone();
            change(&mut other);
            let options = options().with_broadcast_inputs(Some(&other));
            match solve_with_fallback_with_options(&products, &store, &inputs, options) {
                Err(FallbackPolicyError::BroadcastInputs { field }) => {
                    assert_eq!(field, expected, "{name}");
                }
                result => panic!("{name}, {expected}: {result:?}"),
            }
        }
    }
}
