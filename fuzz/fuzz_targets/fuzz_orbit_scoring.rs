#![no_main]

mod compute_common;

use std::sync::OnceLock;

use arbitrary::Arbitrary;
use compute_common::*;
use libfuzzer_sys::fuzz_target;
use sidereon_core::astro::frames::{EarthOrientation, Iers2010EarthOrientationProvider};
use sidereon_core::astro::time::model::{Instant, TimeScale};
use sidereon_core::astro::time::ValidityMode;
use sidereon_core::ephemeris::Sp3;
use sidereon_core::orbit_scoring::{
    inertial_velocity_from_earth_fixed, rtn_components, rtn_length_check_applies, score_orbit,
    score_orbit_with_earth_orientation, score_orbit_with_hermite_reference, tnw_components,
    ClockDatum, ErrorStats, GapPolicy, OrbitRegime, OrbitScoreOptions, OrbitSource,
    OrbitTrajectory, PredictedSp3, RtnComponents, ScoreEpochs, SisreWeights, TrajectorySample,
    TriadVelocity,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

/// IGS final GPS orbits, 2026-05-13 00:00 to 03:00 GPST.
const REFERENCE_SP3: &[u8] = include_bytes!(
    "../../crates/sidereon-core/tests/fixtures/sp3/IGS0OPSFIN_20261330000_03H_15M_ORB.SP3"
);
/// Seconds since J2000 of the reference's first record.
const REFERENCE_START_S: i64 = 831_902_400;

fn reference() -> &'static Sp3 {
    static REFERENCE: OnceLock<Sp3> = OnceLock::new();
    REFERENCE.get_or_init(|| Sp3::parse(REFERENCE_SP3).expect("reference SP3 fixture"))
}

#[derive(Debug, Arbitrary)]
struct Sample {
    prn: u8,
    /// Seconds after the reference's first record.
    offset_s: i16,
    position_ecef_m: [f64; 3],
    clock_s: Option<f64>,
}

#[derive(Debug, Arbitrary)]
struct Input {
    difference_m: [f64; 3],
    position_m: [f64; 3],
    velocity_m_s: [f64; 3],
    weights: [f64; 2],
    components: [f64; 3],
    clock_m: f64,
    edges_s: Vec<f64>,
    velocity_half_step_s: f64,
    origin_offset_s: i16,
    samples: Vec<Sample>,
    satellites: Vec<u8>,
    earth_fixed_triad: bool,
    unadjusted_clock: bool,
    refuse_gaps: bool,
    trajectory_epochs: bool,
}

fn gpst(offset_s: i16) -> Instant {
    let seconds = i128::from(REFERENCE_START_S) + i128::from(offset_s);
    Instant::from_nanos(TimeScale::Gpst, seconds * 1_000_000_000)
}

fn gps(prn: u8) -> Option<GnssSatelliteId> {
    GnssSatelliteId::new(GnssSystem::Gps, prn % 40).ok()
}

fn stats_values(stats: Option<ErrorStats>) -> Vec<f64> {
    stats.map_or_else(Vec::new, |s| vec![s.rms_m, s.mean_m, s.max_abs_m])
}

fuzz_target!(|data: &[u8]| {
    let Some(input) = fuzz_input::<Input>(data) else {
        return;
    };

    if let Ok(rtn) = rtn_components(input.difference_m, input.position_m, input.velocity_m_s) {
        let components = [rtn.radial_m, rtn.transverse_m, rtn.normal_m];
        assert_all_finite("orbit_scoring::rtn_components", components);
        // Check length for recovered frames and for Orekit frames built
        // without subnormal or overflowing intermediates. A finite Orekit
        // rotation can lose orthonormality when intermediates are subnormal
        // or round to zero. Its bits are still the reference in that case,
        // so only check that the components are finite.
        if rtn_length_check_applies(input.position_m, input.velocity_m_s) {
            assert_rotation_length("rtn_components", input.difference_m, components, 24.0);
        }
    }
    if let Ok(tnw) = tnw_components(input.difference_m, input.position_m, input.velocity_m_s) {
        assert_all_finite("orbit_scoring::tnw_components", tnw);
        // The TNW frame of a state and the QSW frame with the position and
        // velocity exchanged differ in signs alone, so they have the same
        // subnormal and overflowing intermediates.
        if rtn_length_check_applies(input.velocity_m_s, input.position_m) {
            assert_rotation_length("tnw_components", input.difference_m, tnw, 24.0);
        }
    }
    if let Ok(velocity) = inertial_velocity_from_earth_fixed(input.position_m, input.velocity_m_s) {
        assert_all_finite(
            "orbit_scoring::inertial_velocity_from_earth_fixed",
            velocity,
        );
    }
    let _ = OrbitRegime::from_inertial_state(input.position_m, input.velocity_m_s);
    if let Ok(weights) = SisreWeights::new(input.weights[0], input.weights[1]) {
        let components = RtnComponents {
            radial_m: input.components[0],
            transverse_m: input.components[1],
            normal_m: input.components[2],
        };
        if let Ok(value) = weights.orbit_only_m(components) {
            assert_all_finite("orbit_scoring::SisreWeights::orbit_only_m", [value]);
        }
        if let Ok(value) = weights.with_clock_m(components, input.clock_m) {
            assert_all_finite("orbit_scoring::SisreWeights::with_clock_m", [value]);
        }
    }

    let mut samples: Vec<TrajectorySample> = cap_vec(input.samples, MAX_OBS)
        .into_iter()
        .filter_map(|sample| {
            Some(TrajectorySample {
                satellite: gps(sample.prn)?,
                epoch: gpst(sample.offset_s),
                position_ecef_m: sample.position_ecef_m,
                clock_s: sample.clock_s,
            })
        })
        .collect();
    let mut satellites: Vec<GnssSatelliteId> = cap_vec(input.satellites, MAX_EPOCHS)
        .into_iter()
        .filter_map(gps)
        .collect();
    if samples.is_empty() {
        let satellite = *reference()
            .states_at(1)
            .expect("GPS epoch")
            .keys()
            .next()
            .expect("GPS record");
        if let Ok(state) = reference().state(satellite, 1) {
            let source = PredictedSp3::with_cutoff(reference(), gpst(0)).expect("GPS cutoff");
            let record = source
                .state_at_record_j2000_s(satellite, (REFERENCE_START_S + 900) as f64)
                .expect("GPS record at its epoch");
            assert_eq!(
                record.position_ecef_m.map(f64::to_bits),
                state.position.as_array().map(f64::to_bits)
            );
            assert_eq!(
                record.clock_s.map(f64::to_bits),
                state.clock_s.map(f64::to_bits)
            );
            satellites.push(satellite);
            samples.push(TrajectorySample {
                satellite,
                epoch: gpst(900),
                position_ecef_m: std::array::from_fn(|i| {
                    state.position.as_array()[i] + input.difference_m[i]
                }),
                clock_s: state.clock_s,
            });
        }
    }
    let Ok(trajectory) = OrbitTrajectory::new("IGc20", gpst(input.origin_offset_s), samples) else {
        return;
    };

    let edges = if input.edges_s.is_empty() {
        vec![0.0, 900.0, 18_000.0]
    } else {
        cap_vec(input.edges_s, MAX_VEC)
    };
    let mut options = OrbitScoreOptions::new(edges);
    options.velocity_half_step_s = input.velocity_half_step_s;
    if input.earth_fixed_triad {
        options.triad = TriadVelocity::EarthFixed;
    }
    if input.unadjusted_clock {
        options.clock_datum = ClockDatum::Unadjusted;
    }
    if input.refuse_gaps {
        options.gaps = GapPolicy::Refuse;
    }
    if input.trajectory_epochs {
        options.epochs = ScoreEpochs::Instants(trajectory.epochs());
    }

    let provider = Iers2010EarthOrientationProvider::new(vec![]).expect("empty EOP series");
    let provider = if input.refuse_gaps {
        provider
    } else {
        provider.with_validity(ValidityMode::Permissive)
    };
    for report in [
        score_orbit(&trajectory, reference(), &satellites, &options),
        score_orbit_with_earth_orientation(
            &trajectory,
            reference(),
            &satellites,
            &options,
            &provider,
        ),
        score_orbit_with_hermite_reference(
            &trajectory,
            reference(),
            &satellites,
            &options,
            (!input.earth_fixed_triad).then_some(&EarthOrientation::from_instant as &_),
        ),
    ]
    .into_iter()
    .flatten()
    {
        let coverage = report.coverage;
        assert_eq!(
            coverage.epochs,
            coverage.scored
                + coverage.outside_horizon_bins
                + coverage.no_prediction_origin
                + coverage.source_satellite_missing
                + coverage.source_epoch_missing
                + coverage.reference_satellite_missing
                + coverage.reference_epoch_missing,
            "orbit_scoring::score_orbit coverage"
        );
        assert!(coverage.clocked <= coverage.scored);
        assert!(report
            .horizon_bin_edges_s
            .windows(2)
            .all(|pair| pair[0] < pair[1]));
        assert_eq!(
            report
                .per_satellite
                .iter()
                .map(|s| s.satellite)
                .collect::<Vec<_>>(),
            satellites
        );
        let bins = report
            .per_satellite
            .iter()
            .flat_map(|score| score.bins.iter())
            .chain(report.per_system.iter().flat_map(|score| score.bins.iter()));
        for bin in bins {
            for stats in [
                bin.radial,
                bin.transverse,
                bin.normal,
                bin.orbit_3d,
                bin.sisre_orbit,
                bin.clock,
                bin.sisre,
            ] {
                assert_all_finite("orbit_scoring::score_orbit", stats_values(stats));
            }
        }
    }
});
