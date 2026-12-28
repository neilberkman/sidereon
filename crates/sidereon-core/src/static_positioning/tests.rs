//! Clean-room validation for stacked static least squares.
//!
//! Provenance: public GNSS geodesy practice solves static sessions by stacking
//! many raw range epochs into one weighted least-squares problem with a shared
//! receiver position and epoch-local receiver clocks. The fixtures below are
//! synthetic range geometries formed directly in this crate.

use std::collections::BTreeMap;

use nalgebra::{DMatrix, DVector};

use super::*;
use crate::astro::math::least_squares::jacobian_2point_with_min_steps;
use crate::dop::line_of_sight_from_az_el_deg;
use crate::spp::{
    ionosphere_for, sat_model, solve_trust_region, KlobucharCoeffs, Prepared, SatModelEnv,
    SppModelRecipe, DEFAULT_HUBER_K, DEFAULT_ROBUST_MAX_OUTER, DEFAULT_ROBUST_OUTER_TOL_M,
    DEFAULT_ROBUST_SCALE_FLOOR_M,
};

#[derive(Debug, Clone)]
struct FixedEphemeris {
    positions: BTreeMap<GnssSatelliteId, [f64; 3]>,
}

impl EphemerisSource for FixedEphemeris {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        _t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.positions
            .get(&sat)
            .copied()
            .map(|position| (position, 0.0))
    }
}

const TRUTH: [f64; 3] = [6_378_137.0, 0.0, 0.0];
const RANGE_M: f64 = 20_200_000.0;

fn gps(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS id")
}

fn galileo(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Galileo, prn).expect("valid Galileo id")
}

/// A set without a daytime term: 5 ns at the zenith at any hour.
fn flat_klobuchar() -> KlobucharCoeffs {
    KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [72_000.0, 0.0, 0.0, 0.0],
    }
}

fn options() -> StaticSolveOptions {
    StaticSolveOptions {
        initial_position_m: [TRUTH[0] + 120.0, TRUTH[1] - 80.0, TRUTH[2] + 50.0],
        with_geodetic: true,
        robust: None,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
        subproblem: TrustRegionSubproblem::default(),
        validation: crate::quality::SolutionValidationOptions::default(),
        coarse_search_seeds: None,
    }
}

fn robust_options() -> StaticSolveOptions {
    StaticSolveOptions {
        robust: Some(RobustConfig {
            huber_k: DEFAULT_HUBER_K,
            scale_floor_m: DEFAULT_ROBUST_SCALE_FLOOR_M,
            max_outer: DEFAULT_ROBUST_MAX_OUTER,
            outer_tol_m: DEFAULT_ROBUST_OUTER_TOL_M,
        }),
        ..options()
    }
}

fn sat_position(azimuth_deg: f64, elevation_deg: f64) -> [f64; 3] {
    let los = line_of_sight_from_az_el_deg(
        azimuth_deg,
        elevation_deg,
        Wgs84Geodetic {
            lat_rad: 0.0,
            lon_rad: 0.0,
            height_m: 0.0,
        },
    )
    .expect("valid LOS");
    [
        TRUTH[0] + RANGE_M * los.e_x,
        TRUTH[1] + RANGE_M * los.e_y,
        TRUTH[2] + RANGE_M * los.e_z,
    ]
}

fn epoch_angles(epoch_index: usize) -> Vec<(f64, f64)> {
    match epoch_index {
        0 => vec![
            (0.0, 58.0),
            (60.0, 47.0),
            (130.0, 42.0),
            (210.0, 53.0),
            (300.0, 38.0),
            (20.0, 32.0),
        ],
        1 => vec![
            (25.0, 55.0),
            (90.0, 44.0),
            (155.0, 49.0),
            (240.0, 36.0),
            (315.0, 46.0),
            (350.0, 31.0),
        ],
        _ => vec![
            (45.0, 51.0),
            (115.0, 39.0),
            (185.0, 56.0),
            (260.0, 43.0),
            (335.0, 35.0),
            (10.0, 48.0),
        ],
    }
}

fn make_store(epoch_count: usize) -> FixedEphemeris {
    let mut positions = BTreeMap::new();
    for epoch_index in 0..epoch_count {
        for (sat_index, (azimuth_deg, elevation_deg)) in
            epoch_angles(epoch_index).into_iter().enumerate()
        {
            let sat = gps((epoch_index * 10 + sat_index + 1) as u8);
            positions.insert(sat, sat_position(azimuth_deg, elevation_deg));
        }
    }
    FixedEphemeris { positions }
}

fn pseudorange(
    eph: &FixedEphemeris,
    sat: GnssSatelliteId,
    t_rx_j2000_s: f64,
    day_of_year: f64,
    clock_m: f64,
) -> f64 {
    let inputs = SolveInputs {
        observations: Vec::new(),
        t_rx_j2000_s,
        t_rx_second_of_day_s: 12_000.0,
        day_of_year,
        initial_guess: [TRUTH[0], TRUTH[1], TRUTH[2], clock_m],
        corrections: Corrections::NONE,
        klobuchar: flat_klobuchar(),
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: BTreeMap::new(),
        met: SurfaceMet::default(),
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    };
    let env = SatModelEnv {
        eph,
        t_rx_j2000_s,
        receive_epoch: None,
        t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
        day_of_year,
        corrections: Corrections::NONE,
        met: crate::spp::ModelMet::Stated(inputs.met),
        troposphere_model: inputs.troposphere_model,
        glonass_channels: &inputs.glonass_channels,
        model: SppModelRecipe::reference(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    sat_model(
        &env,
        sat,
        TRUTH,
        clock_m,
        RANGE_M,
        ionosphere_for(sat.system, &Prepared::stated(&inputs)),
    )
    .expect("synthetic satellite in store")
    .p_hat_m
}

fn make_epoch(
    eph: &FixedEphemeris,
    epoch_index: usize,
    clock_m: f64,
    corruptions_m: &[f64],
) -> StaticEpoch {
    let t_rx_j2000_s = 1000.0 + epoch_index as f64 * 30.0;
    let day_of_year = 120.0 + epoch_index as f64;
    let measurements = epoch_angles(epoch_index)
        .into_iter()
        .enumerate()
        .map(|(sat_index, _)| {
            let sat = gps((epoch_index * 10 + sat_index + 1) as u8);
            let corruption = corruptions_m.get(sat_index).copied().unwrap_or(0.0);
            Observation {
                satellite_id: sat,
                pseudorange_m: pseudorange(eph, sat, t_rx_j2000_s, day_of_year, clock_m)
                    + corruption,
            }
        })
        .collect();
    StaticEpoch {
        measurements,
        weights: None,
        t_rx_j2000_s,
        t_rx_second_of_day_s: 12_000.0,
        day_of_year,
        clock_initial_m: 0.0,
        corrections: Corrections::NONE,
        klobuchar: flat_klobuchar(),
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: BTreeMap::new(),
        met: SurfaceMet::default(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
    }
}

fn clean_epochs(eph: &FixedEphemeris, epoch_count: usize) -> Vec<StaticEpoch> {
    (0..epoch_count)
        .map(|epoch_index| make_epoch(eph, epoch_index, 12.0 + epoch_index as f64 * 4.0, &[]))
        .collect()
}

fn mixed_system_store_and_epoch() -> (FixedEphemeris, StaticEpoch) {
    let sats = [
        (gps(1), 0.0, 58.0),
        (gps(2), 70.0, 45.0),
        (gps(3), 150.0, 42.0),
        (gps(4), 235.0, 50.0),
        (galileo(1), 25.0, 54.0),
        (galileo(2), 105.0, 40.0),
        (galileo(3), 200.0, 47.0),
        (galileo(4), 315.0, 36.0),
    ];
    let positions = sats
        .iter()
        .map(|(sat, azimuth_deg, elevation_deg)| (*sat, sat_position(*azimuth_deg, *elevation_deg)))
        .collect::<BTreeMap<_, _>>();
    let eph = FixedEphemeris { positions };
    let t_rx_j2000_s = 1000.0;
    let day_of_year = 120.0;
    let clock_m = 12.0;
    let measurements = sats
        .iter()
        .map(|(sat, _, _)| Observation {
            satellite_id: *sat,
            pseudorange_m: pseudorange(&eph, *sat, t_rx_j2000_s, day_of_year, clock_m),
        })
        .collect();
    (
        eph,
        StaticEpoch {
            measurements,
            weights: None,
            t_rx_j2000_s,
            t_rx_second_of_day_s: 12_000.0,
            day_of_year,
            clock_initial_m: 0.0,
            corrections: Corrections::NONE,
            klobuchar: flat_klobuchar(),
            beidou_klobuchar: None,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: BTreeMap::new(),
            met: SurfaceMet::default(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        },
    )
}

fn trace3(matrix: [[f64; 3]; 3]) -> f64 {
    matrix[0][0] + matrix[1][1] + matrix[2][2]
}

fn assert_close(got: f64, want: f64, tol: f64, label: &str) {
    assert!(
        (got - want).abs() <= tol,
        "{label}: got {got:e}, want {want:e}, tol {tol:e}"
    );
}

fn assert_position_close(got: [f64; 3], want: [f64; 3], tol_m: f64) {
    for idx in 0..3 {
        assert_close(got[idx], want[idx], tol_m, "position");
    }
}

#[test]
fn single_epoch_static_matches_trust_region_spp_bits() {
    let eph = make_store(1);
    let epochs = clean_epochs(&eph, 1);
    let static_solution = solve_static(&eph, &epochs, options()).expect("static solve");
    let spp_inputs = solve_inputs_for_epoch(&epochs[0], options());
    let spp_solution = solve_trust_region(&eph, &spp_inputs, true).expect("SPP solve");

    assert_eq!(
        static_solution.position.x_m.to_bits(),
        spp_solution.position.x_m.to_bits()
    );
    assert_eq!(
        static_solution.position.y_m.to_bits(),
        spp_solution.position.y_m.to_bits()
    );
    assert_eq!(
        static_solution.position.z_m.to_bits(),
        spp_solution.position.z_m.to_bits()
    );
    assert_eq!(
        static_solution.per_epoch_clock[0].clock_s.to_bits(),
        spp_solution.rx_clock_s.to_bits()
    );
    assert_eq!(static_solution.used_sats[0], spp_solution.used_sats);
    assert_eq!(
        static_solution.metadata.iterations,
        spp_solution.metadata.iterations
    );
}

#[test]
fn single_epoch_static_extreme_uniform_weights_preserve_solution() {
    // A site where every ECEF coordinate is O(1e6 m), so the forward-difference
    // steps of the covariance design are well above the rounding of the
    // pseudorange model on every axis.
    let sky = MidLatitudeSky::new();
    let eph = &sky.eph;
    let measurements = sky.measurements.clone();
    let make_epoch = |weight: f64| sky.epoch(&measurements, vec![weight; measurements.len()]);
    let near_options = sky.near_options();

    let reference =
        solve_static(eph, &[make_epoch(1.0)], near_options).expect("unit-weight static solve");
    // Confirm the test weights straddle the unscaled normal[3][3] overflow boundary.
    let unit_weight_sum: f64 = reference.residuals_m.iter().map(|r| r.base_weight).sum();
    let boundary = f64::MAX / unit_weight_sum;
    let finite_weight = 0.95 * boundary;
    let edge_weight = 1.02 * boundary;
    let high_weight = 1.15 * boundary;
    assert!(finite_weight.is_finite() && edge_weight.is_finite() && high_weight.is_finite());
    assert!((unit_weight_sum * finite_weight).is_finite());
    assert!((unit_weight_sum * edge_weight).is_infinite());
    assert!((unit_weight_sum * high_weight).is_infinite());

    // Uniform weights leave the weighted least-squares solution unchanged, but the
    // extreme ones take a different path to it: the trust-region solve retries
    // with power-of-two weights, whose gradient exit is not scale-invariant, and
    // the settling step can run in extended exponents. The solve ends after the
    // first settling step below `SELECTION_STEP_TOL_M`, so solves that take
    // different paths agree to that stopping rule, and a residual moves by at most
    // the position change plus the clock change.
    let settled_m = crate::spp::SELECTION_STEP_TOL_M;
    let low_weight = 1.0e-305_f64;
    for weight in [low_weight, finite_weight, edge_weight, high_weight] {
        let solution = solve_static(eph, &[make_epoch(weight)], near_options)
            .unwrap_or_else(|err| panic!("weight={weight:e} failed: {err}"));
        let pos_diff = solution
            .position
            .as_array()
            .into_iter()
            .zip(reference.position.as_array())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        assert!(
            pos_diff <= settled_m,
            "weight={weight:e}: position diff {pos_diff:e} m vs unit weight"
        );
        let max_res_diff = solution
            .residuals_m
            .iter()
            .zip(&reference.residuals_m)
            .map(|(a, b)| (a.residual_m - b.residual_m).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_res_diff <= 2.0 * settled_m,
            "weight={weight:e}: max residual diff {max_res_diff:e} m vs unit weight"
        );
        let clock_diff_m =
            (solution.per_epoch_clock[0].clock_s - reference.per_epoch_clock[0].clock_s).abs()
                * C_M_S;
        assert!(
            clock_diff_m <= settled_m,
            "weight={weight:e}: clock diff {clock_diff_m:e} m vs unit weight"
        );
        for i in 0..3 {
            let expected_var = reference.covariance.position_ecef_m2[i][i] / weight;
            let actual_var = solution.covariance.position_ecef_m2[i][i];
            assert!(
                actual_var.is_finite()
                    && (actual_var - expected_var).abs() <= 1.0e-6 * expected_var,
                "weight={weight:e}: position variance[{i}] = {actual_var:e}, want {expected_var:e}"
            );
        }
    }

    // When a single satellite's subnormal weight underflows base_weight to 0.0
    // while the remaining satellites stay full rank, robust_weight_ratio must
    // stay finite (never NaN).
    let mut subnormal_epoch = make_epoch(1.0);
    subnormal_epoch.weights.as_mut().unwrap()[0] = f64::from_bits(1);
    let subnormal_sol = solve_static(eph, &[subnormal_epoch], near_options)
        .expect("single subnormal weight keeps full-rank solve finite");
    assert!(subnormal_sol
        .residuals_m
        .iter()
        .all(|r| r.robust_weight_ratio.is_finite()));

    // Uniform weight small enough for the true covariance to overflow binary64
    // must return a typed error rather than non-finite entries inside Ok.
    assert!(matches!(
        solve_static(eph, &[make_epoch(1.0e-308)], near_options),
        Err(StaticSolveError::Singular(_))
    ));
}

/// Twenty GPS satellites at 15 and 25 degrees elevation over a mid-latitude site
/// (every ECEF coordinate O(1e6 m), so single-epoch finite-difference Jacobians
/// resolve every axis), with pseudoranges from the iono-tropo model offset by
/// up to 7.5 cm.
struct MidLatitudeSky {
    eph: FixedEphemeris,
    measurements: Vec<Observation>,
    site_ecef: [f64; 3],
    t_rx_j2000_s: f64,
    day_of_year: f64,
    true_clock_m: f64,
    met: SurfaceMet,
}

impl MidLatitudeSky {
    fn new() -> Self {
        let site_ecef = [4_233_000.0_f64, 2_444_000.0, 4_084_000.0];
        let site_geo = geodetic_from_ecef(SppModelRecipe::reference().frame, site_ecef);
        let mut positions = BTreeMap::new();
        let mut measurements = Vec::new();
        let t_rx_j2000_s = 7.5e8_f64;
        let day_of_year = 180.0_f64;
        let true_clock_m = 12.0_f64;
        for i in 0..20usize {
            let sat = gps((i + 1) as u8);
            let az_deg = (i as f64) * 18.0;
            let el_deg = if i % 2 == 0 { 15.0 } else { 25.0 };
            let los = line_of_sight_from_az_el_deg(az_deg, el_deg, site_geo).expect("valid LOS");
            positions.insert(
                sat,
                [
                    site_ecef[0] + RANGE_M * los.e_x,
                    site_ecef[1] + RANGE_M * los.e_y,
                    site_ecef[2] + RANGE_M * los.e_z,
                ],
            );
        }
        let eph = FixedEphemeris { positions };
        let met = SurfaceMet::default();
        let env = SatModelEnv {
            eph: &eph,
            t_rx_j2000_s,
            receive_epoch: None,
            t_rx_second_of_day_s: 12_000.0,
            day_of_year,
            corrections: Corrections::IONO_TROPO,
            met: crate::spp::ModelMet::Stated(met),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &BTreeMap::new(),
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        let iono_inputs = SolveInputs {
            observations: Vec::new(),
            t_rx_j2000_s,
            t_rx_second_of_day_s: 12_000.0,
            day_of_year,
            initial_guess: [site_ecef[0], site_ecef[1], site_ecef[2], true_clock_m],
            corrections: Corrections::IONO_TROPO,
            klobuchar: flat_klobuchar(),
            beidou_klobuchar: None,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: BTreeMap::new(),
            met,
            robust: None,
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            qzss_clock: crate::spp::QzssClock::Gps,
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
        };
        for i in 0..20usize {
            let sat = gps((i + 1) as u8);
            let mut pr = RANGE_M + true_clock_m;
            for _ in 0..4 {
                let model = sat_model(
                    &env,
                    sat,
                    site_ecef,
                    true_clock_m,
                    pr,
                    ionosphere_for(sat.system, &Prepared::stated(&iono_inputs)),
                )
                .expect("synthetic model");
                pr = model.p_hat_m;
            }
            let offset = ((i % 4) as f64 - 1.5) * 0.05;
            measurements.push(Observation {
                satellite_id: sat,
                pseudorange_m: pr + offset,
            });
        }
        Self {
            eph,
            measurements,
            site_ecef,
            t_rx_j2000_s,
            day_of_year,
            true_clock_m,
            met,
        }
    }

    fn epoch(&self, obs: &[Observation], weights: Vec<f64>) -> StaticEpoch {
        StaticEpoch {
            t_rx_j2000_s: self.t_rx_j2000_s,
            t_rx_second_of_day_s: 12_000.0,
            day_of_year: self.day_of_year,
            measurements: obs.to_vec(),
            weights: Some(weights),
            clock_initial_m: self.true_clock_m - 0.02,
            corrections: Corrections::IONO_TROPO,
            klobuchar: flat_klobuchar(),
            beidou_klobuchar: None,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: BTreeMap::new(),
            met: self.met,
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        }
    }

    fn near_options(&self) -> StaticSolveOptions {
        StaticSolveOptions {
            initial_position_m: [
                self.site_ecef[0] + 0.05,
                self.site_ecef[1] - 0.04,
                self.site_ecef[2] + 0.03,
            ],
            ..options()
        }
    }

    fn cold_options(&self) -> StaticSolveOptions {
        StaticSolveOptions {
            initial_position_m: [0.0, 0.0, 0.0],
            ..options()
        }
    }
}

fn position_distance_m(a: &StaticSolution, b: &StaticSolution) -> f64 {
    a.position
        .as_array()
        .into_iter()
        .zip(b.position.as_array())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// A position outside the area of the only ionosphere set is that of one start.
#[test]
fn coarse_search_goes_on_after_a_start_outside_the_area_of_the_ionosphere_set() {
    let sky = MidLatitudeSky::new();
    let epochs = [sky.epoch(&sky.measurements, vec![1.0; sky.measurements.len()])];
    let options = sky.near_options().with_coarse_search_seeds(Some(3));
    let missing = || StaticSolveError::EpochInput {
        epoch_index: 0,
        source: crate::spp::MISSING_GPS_SET,
    };

    let calls = std::cell::Cell::new(0);
    let core = best_static_start(options, |_| {
        calls.set(calls.get() + 1);
        if calls.get() == 1 {
            return Err(missing());
        }
        let near = sky.near_options();
        solve_static_core(&sky.eph, &epochs, None, near, SppModelRecipe::reference())
    })
    .expect("another start succeeds");
    assert_eq!(calls.get(), 4);
    assert!(core.metadata.used_measurements > 4);

    let calls = std::cell::Cell::new(0);
    let refused = best_static_start(options, |_| {
        calls.set(calls.get() + 1);
        Err(match calls.get() {
            1 => missing(),
            _ => StaticSolveError::TooFewMeasurements {
                used: 3,
                required: 4,
            },
        })
    });
    assert_eq!(calls.get(), 4);
    assert!(matches!(
        refused,
        Err(StaticSolveError::EpochInput { epoch_index: 0, source })
            if crate::spp::is_missing_gps_set(&source)
    ));
}

#[test]
fn single_epoch_static_mid_high_mixed_and_robust_weights_preserve_solution() {
    let sky = MidLatitudeSky::new();
    let eph = &sky.eph;
    let measurements = &sky.measurements;
    let make_epoch = |obs: &[Observation], weights: Vec<f64>| sky.epoch(obs, weights);
    let near_options = sky.near_options();
    let cold_options = sky.cold_options();

    let near_reference = solve_static(
        eph,
        &[make_epoch(measurements, vec![1.0; measurements.len()])],
        near_options,
    )
    .expect("unit-weight near reference");
    let cold_reference = solve_static(
        eph,
        &[make_epoch(measurements, vec![1.0; measurements.len()])],
        cold_options,
    )
    .expect("unit-weight cold reference");

    // Mid-high weights (1e100..1e155 where unscaled TRF overflows before exponent 256)
    // and small weights (1e-15..1e-305) must preserve the solution from both near and
    // cold starts.
    for weight in [
        1.0e-305, 1.0e-150, 1.0e-20, 1.0e-15, 1.0e100, 1.0e130, 1.0e155, 1.0e200, 1.0e240, 1.0e305,
    ] {
        for (label, opts, reference) in [
            ("near", near_options, &near_reference),
            ("cold", cold_options, &cold_reference),
        ] {
            let sol = solve_static(
                eph,
                &[make_epoch(measurements, vec![weight; measurements.len()])],
                opts,
            )
            .unwrap_or_else(|err| panic!("{label} weight={weight:e} failed: {err}"));
            let pos_diff = sol
                .position
                .as_array()
                .into_iter()
                .zip(reference.position.as_array())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            // On a cold start from [0, 0, 0], xtol = 1e-14 on ||x|| ~ 6.4e6 m
            // gives an ~6.4e-8 m stopping tolerance before the final settling step.
            let step_tol = if label == "near" { 1.0e-10 } else { 1.0e-7 };
            assert!(
                pos_diff <= step_tol,
                "{label} weight={weight:e}: pos_diff={pos_diff:e} m"
            );
            let clock_diff_m =
                (sol.per_epoch_clock[0].clock_s - reference.per_epoch_clock[0].clock_s).abs()
                    * C_M_S;
            assert!(
                clock_diff_m <= step_tol,
                "{label} weight={weight:e}: clock_diff={clock_diff_m:e} m"
            );
            for i in 0..3 {
                let expected_var = reference.covariance.position_ecef_m2[i][i] / weight;
                let actual_var = sol.covariance.position_ecef_m2[i][i];
                assert!(
                    actual_var.is_finite()
                        && (actual_var - expected_var).abs() <= 1.0e-6 * expected_var,
                    "{label} weight={weight:e}: var[{i}]={actual_var:e}, want {expected_var:e}"
                );
            }
        }
    }

    // Mixed extreme + subnormal weights: 19 satellites at 1e305 and 1 satellite at
    // f64::from_bits(1) whose base_weight underflows to 0.0 must still converge to the
    // 19-satellite solution from both near and cold starts.
    let ref_19_near = solve_static(
        eph,
        &[make_epoch(
            &measurements[1..],
            vec![1.0; measurements.len() - 1],
        )],
        near_options,
    )
    .expect("19-sat near reference");
    let ref_19_cold = solve_static(
        eph,
        &[make_epoch(
            &measurements[1..],
            vec![1.0; measurements.len() - 1],
        )],
        cold_options,
    )
    .expect("19-sat cold reference");
    let mut mixed_weights = vec![1.0e305; measurements.len()];
    mixed_weights[0] = f64::from_bits(1);
    for (label, opts, ref_19) in [
        ("near", near_options, &ref_19_near),
        ("cold", cold_options, &ref_19_cold),
    ] {
        let sol = solve_static(
            eph,
            &[make_epoch(measurements, mixed_weights.clone())],
            opts,
        )
        .unwrap_or_else(|err| panic!("{label} mixed extreme+subnormal failed: {err}"));
        let pos_diff = sol
            .position
            .as_array()
            .into_iter()
            .zip(ref_19.position.as_array())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let step_tol = if label == "near" { 1.0e-10 } else { 1.0e-7 };
        assert!(
            pos_diff <= step_tol,
            "{label} mixed extreme+subnormal: pos_diff={pos_diff:e} m"
        );
        assert!(sol
            .residuals_m
            .iter()
            .all(|r| r.robust_weight_ratio.is_finite()));
        for i in 0..3 {
            let expected_var = ref_19.covariance.position_ecef_m2[i][i] / 1.0e305;
            let actual_var = sol.covariance.position_ecef_m2[i][i];
            assert!(
                actual_var.is_finite()
                    && (actual_var - expected_var).abs() <= 1.0e-6 * expected_var,
                "{label} mixed var[{i}]={actual_var:e}, want {expected_var:e}"
            );
        }
    }

    // Huber robust solves with a single 500 m outlier must run full IRLS across small
    // weights (1e-15..1e-305), mid-high weights (1e100..1e305), and mixed extreme +
    // subnormal weights rather than exiting on iteration 0 with the unrobustified fit.
    let mut outlier_obs = measurements.clone();
    outlier_obs[0].pseudorange_m += 500.0;
    let robust_near = StaticSolveOptions {
        robust: Some(RobustConfig::default()),
        ..near_options
    };
    let robust_cold = StaticSolveOptions {
        robust: Some(RobustConfig::default()),
        ..cold_options
    };
    let robust_near_ref = solve_static(
        eph,
        &[make_epoch(&outlier_obs, vec![1.0; outlier_obs.len()])],
        robust_near,
    )
    .expect("unit-weight robust near reference");
    let robust_cold_ref = solve_static(
        eph,
        &[make_epoch(&outlier_obs, vec![1.0; outlier_obs.len()])],
        robust_cold,
    )
    .expect("unit-weight robust cold reference");
    assert!(robust_near_ref.metadata.outer_iterations > 1);
    assert!(robust_near_ref.residuals_m[0].robust_weight_ratio < 0.05);

    for weight in [
        1.0e-305, 1.0e-150, 1.0e-50, 1.0e-15, 1.0e100, 1.0e155, 1.0e305,
    ] {
        for (label, opts, robust_ref) in [
            ("near", robust_near, &robust_near_ref),
            ("cold", robust_cold, &robust_cold_ref),
        ] {
            let sol = solve_static(
                eph,
                &[make_epoch(&outlier_obs, vec![weight; outlier_obs.len()])],
                opts,
            )
            .unwrap_or_else(|err| panic!("robust {label} weight={weight:e} failed: {err}"));
            assert!(
                sol.metadata.outer_iterations > 1,
                "robust {label} weight={weight:e} aborted after {} outer iteration(s)",
                sol.metadata.outer_iterations
            );
            assert_eq!(sol.metadata.status, Status::SelectionSettled);
            let pos_diff = sol
                .position
                .as_array()
                .into_iter()
                .zip(robust_ref.position.as_array())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            // Outer IRLS stops once the state step drops below DEFAULT_ROBUST_OUTER_TOL_M
            // (1e-4 m), so runs stopping one outer step apart agree within a small multiple
            // of that tolerance (versus ~300 m if robust reweighting aborts on iteration 0).
            assert!(
                pos_diff <= 5.0 * DEFAULT_ROBUST_OUTER_TOL_M,
                "robust {label} weight={weight:e}: pos_diff={pos_diff:e} m vs unit-weight robust"
            );
            assert!(
                sol.residuals_m[0].robust_weight_ratio < 0.05,
                "robust {label} weight={weight:e}: outlier ratio={}",
                sol.residuals_m[0].robust_weight_ratio
            );
        }
    }

    // Mixed extreme + subnormal weights with robust Huber enabled keep all ratios finite
    // and reject an outlier on one of the heavy satellites.
    let mut mixed_outlier_obs = measurements.clone();
    mixed_outlier_obs[1].pseudorange_m += 500.0;
    let mixed_robust_sol = solve_static(
        eph,
        &[make_epoch(&mixed_outlier_obs, mixed_weights)],
        robust_near,
    )
    .expect("mixed extreme+subnormal robust solve");
    assert!(mixed_robust_sol.metadata.outer_iterations > 1);
    assert!(mixed_robust_sol
        .residuals_m
        .iter()
        .all(|r| r.robust_weight_ratio.is_finite()));
    assert!(
        mixed_robust_sol.residuals_m[1].robust_weight_ratio < 0.05,
        "mixed_robust_sol metadata={:?}, r0={:?}, r1={:?}",
        mixed_robust_sol.metadata,
        mixed_robust_sol.residuals_m[0],
        mixed_robust_sol.residuals_m[1],
    );
}

/// A satellite weighted far below the rest still pulls a single-epoch static
/// solve through its residual when every weight is scaled up to where the
/// unscaled normal matrix overflows: uniform weight scaling leaves the weighted
/// least-squares minimizer invariant, so the scaled solve ends where the
/// unit-weight solve ends. The unit-weight settling step is RTKLIB's unscaled
/// `lsq`; the scaled one is the extended-exponent step, checked against
/// 1500-digit references in `spp::tests`.
#[test]
fn single_epoch_static_extreme_weights_keep_light_satellite_pull() {
    let sky = MidLatitudeSky::new();
    let n = sky.measurements.len();
    let unit_pattern: Vec<f64> = (0..n)
        .map(|i| if i + 1 < n { 1.0 } else { 1.0e-20 })
        .collect();
    let base = solve_static(
        &sky.eph,
        &[sky.epoch(&sky.measurements, vec![1.0; n])],
        sky.near_options(),
    )
    .expect("unit-weight solve");
    let sum_w: f64 = base.residuals_m.iter().map(|r| r.base_weight).sum();
    // Every base weight stays finite while their sum, the unscaled clock entry
    // of the normal matrix, overflows.
    let w_heavy = 2.0 * (f64::MAX / sum_w);
    assert!(base
        .residuals_m
        .iter()
        .all(|r| (r.base_weight * w_heavy).is_finite()));
    assert!((sum_w * w_heavy).is_infinite());

    // Uniform weight scaling leaves the minimizer and every exact step
    // unchanged, so the scaled and unit-weight solves differ only through
    // rounding and where their trust-region passes stop. A pass stops once its
    // step falls below xtol (xtol + ||x||), 6.4e-8 m at ||x|| ~ 6.4e6 m, with its
    // endpoint about that far from the minimizer, from the near start and from
    // [0, 0, 0] alike. The settling steps after it are Gauss-Newton steps on the
    // design [-e, 1], which draw the two endpoints together rather than apart.
    // The solves therefore end within twice the stopping distance, plus one
    // coordinate spacing per axis for the final rounding (at most 2^-30 m, every
    // coordinate being below 2^23 m): 1.3e-7 m in all.
    #[allow(clippy::disallowed_methods)] // literal exponent
    let coord_bound = 2.0_f64.powi(23);
    assert!(sky.site_ecef.iter().all(|v| v.abs() < coord_bound));
    let x_norm = sky.site_ecef.iter().map(|v| v * v).sum::<f64>().sqrt();
    let stop_m = STATIC_SOLVER.xtol * (STATIC_SOLVER.xtol + x_norm);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let tol_m = 2.0 * stop_m + 3.0_f64.sqrt() * 2.0_f64.powi(-30);
    // The outlier leaves a residual far above the default limit.
    let no_limits = crate::quality::SolutionValidationOptions::none();
    let starts = [("near", sky.near_options()), ("cold", sky.cold_options())]
        .map(|(label, options)| (label, options.with_validation(no_limits)));
    for outlier_m in [1.0e20_f64, 1.0e22] {
        let mut obs = sky.measurements.clone();
        obs[n - 1].pseudorange_m += outlier_m;
        let heavy_weights: Vec<f64> = unit_pattern.iter().map(|w| w * w_heavy).collect();
        for (label, opts) in starts {
            let reference = solve_static(&sky.eph, &[sky.epoch(&obs, unit_pattern.clone())], opts)
                .unwrap_or_else(|err| panic!("{label} outlier={outlier_m:e} unit: {err}"));
            let scaled = solve_static(&sky.eph, &[sky.epoch(&obs, heavy_weights.clone())], opts)
                .unwrap_or_else(|err| panic!("{label} outlier={outlier_m:e} scaled: {err}"));
            let pos_diff = position_distance_m(&scaled, &reference);
            assert!(
                pos_diff <= tol_m,
                "{label} outlier={outlier_m:e}: position {pos_diff:e} m from the unit-weight solve"
            );
            let clock_diff_m =
                (scaled.per_epoch_clock[0].clock_s - reference.per_epoch_clock[0].clock_s).abs()
                    * C_M_S;
            assert!(
                clock_diff_m <= tol_m,
                "{label} outlier={outlier_m:e}: clock {clock_diff_m:e} m from the unit-weight solve"
            );
        }
    }
    // The light satellite's pull is real: at 1e22 m it moves the fit by tens of
    // metres from the solve without it.
    let mut obs = sky.measurements.clone();
    obs[n - 1].pseudorange_m += 1.0e22;
    let with_pull = solve_static(
        &sky.eph,
        &[sky.epoch(&obs, unit_pattern.clone())],
        sky.near_options().with_validation(no_limits),
    )
    .expect("unit-weight solve with the 1e22 m outlier");
    let without = solve_static(
        &sky.eph,
        &[sky.epoch(&obs[..n - 1], vec![1.0; n - 1])],
        sky.near_options(),
    )
    .expect("19-satellite solve");
    assert!(position_distance_m(&with_pull, &without) > 40.0);

    // A satellite whose subnormal weight multiplier carries a 1e305 m
    // pseudorange beside nineteen satellites at the overflow scale settles where
    // it does beside nineteen at unit weight: its residual must not shift the
    // heavy residuals into subnormals.
    let mut far_obs = sky.measurements.clone();
    far_obs[n - 1].pseudorange_m = 1.0e305;
    let mut unit_weights = vec![1.0; n];
    unit_weights[n - 1] = f64::from_bits(1);
    let mut scaled_weights = vec![w_heavy; n];
    scaled_weights[n - 1] = f64::from_bits(1);
    for (label, opts) in starts {
        let reference = solve_static(&sky.eph, &[sky.epoch(&far_obs, unit_weights.clone())], opts)
            .unwrap_or_else(|err| panic!("{label} subnormal unit: {err}"));
        let scaled = solve_static(
            &sky.eph,
            &[sky.epoch(&far_obs, scaled_weights.clone())],
            opts,
        )
        .unwrap_or_else(|err| panic!("{label} subnormal scaled: {err}"));
        let pos_diff = position_distance_m(&scaled, &reference);
        assert!(
            pos_diff <= tol_m,
            "{label} subnormal: position {pos_diff:e} m from the unit-weight solve"
        );
    }
}

#[test]
fn invalid_duplicate_does_not_change_static_inputs() {
    let source = make_store(1);
    let epochs = clean_epochs(&source, 1);
    let expected = solve_static(&source, &epochs, options()).unwrap();
    for first in [false, true] {
        let mut epochs = epochs.clone();
        let invalid = Observation {
            satellite_id: epochs[0].measurements[0].satellite_id,
            pseudorange_m: f64::NAN,
        };
        if first {
            epochs[0].measurements.insert(0, invalid);
        } else {
            epochs[0].measurements.push(invalid);
        }
        assert!(validated_epoch_inputs(&source, &epochs, options()).is_ok());
        let actual = solve_static(&source, &epochs, options()).unwrap();
        assert_eq!(actual.position, expected.position);
        assert_eq!(actual.used_sats, expected.used_sats);
        assert!(actual.rejected_sats[0]
            .iter()
            .any(|rejection| rejection.satellite_id == invalid.satellite_id
                && rejection.reason == crate::spp::RejectionReason::NonFinitePseudorange));
    }
}

/// An ionosphere-corrected epoch holding a satellite whose carrier cannot be
/// resolved keeps its other satellites: the satellite is excluded and reported
/// in `rejected_sats` for its epoch, as SPP excludes it, instead of the static
/// solve failing. `R28` carries the channel `7` real IGS headers state for it;
/// `R07` has no channel at all.
#[test]
fn static_epoch_excludes_a_satellite_without_a_resolvable_carrier() {
    let mut eph = make_store(2);
    let mut epochs = clean_epochs(&eph, 2);
    for epoch in &mut epochs {
        epoch.corrections = Corrections::IONO;
    }
    let reference = solve_static(&eph, &epochs, options()).expect("GPS-only static solve");

    let r28 = GnssSatelliteId::new(GnssSystem::Glonass, 28).expect("valid GLONASS id");
    let r07 = GnssSatelliteId::new(GnssSystem::Glonass, 7).expect("valid GLONASS id");
    eph.positions.insert(r28, sat_position(10.0, 60.0));
    eph.positions.insert(r07, sat_position(190.0, 55.0));
    epochs[0].measurements.push(Observation {
        satellite_id: r28,
        pseudorange_m: RANGE_M,
    });
    epochs[0].glonass_channels.insert(28, 7);
    epochs[1].measurements.push(Observation {
        satellite_id: r07,
        pseudorange_m: RANGE_M,
    });

    let solution = solve_static(&eph, &epochs, options())
        .expect("the epochs keep their GPS satellites and solve");
    assert_eq!(solution.used_sats, reference.used_sats);
    for (epoch_index, glonass) in [(0usize, r28), (1, r07)] {
        assert_eq!(
            solution.rejected_sats[epoch_index],
            vec![RejectedSat {
                satellite_id: glonass,
                reason: crate::spp::RejectionReason::IonosphereCarrierUnresolved,
            }],
            "epoch {epoch_index} reports {glonass}"
        );
    }
    // The GPS measurements solve exactly as they do alone.
    let position_bits = |solution: &StaticSolution| {
        [
            solution.position.x_m.to_bits(),
            solution.position.y_m.to_bits(),
            solution.position.z_m.to_bits(),
        ]
    };
    assert_eq!(position_bits(&solution), position_bits(&reference));
    let clock_bits = |solution: &StaticSolution| {
        solution
            .per_epoch_clock
            .iter()
            .map(|clock| (clock.epoch_index, clock.system, clock.clock_s.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(clock_bits(&solution), clock_bits(&reference));
    let residual_bits = |solution: &StaticSolution| {
        solution
            .residuals_m
            .iter()
            .map(|row| (row.epoch_index, row.satellite_id, row.residual_m.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(residual_bits(&solution), residual_bits(&reference));
    assert_eq!(solution.metadata.iterations, reference.metadata.iterations);
    assert_eq!(
        solution.geometry_quality.gdop.to_bits(),
        reference.geometry_quality.gdop.to_bits()
    );
}

#[test]
fn single_epoch_multi_system_static_matches_trust_region_spp_bits() {
    let (eph, epoch) = mixed_system_store_and_epoch();
    let epochs = vec![epoch];
    let static_solution = solve_static(&eph, &epochs, options()).expect("static solve");
    let spp_inputs = solve_inputs_for_epoch(&epochs[0], options());
    let spp_solution = solve_trust_region(&eph, &spp_inputs, true).expect("SPP solve");

    assert_eq!(
        static_solution.position.x_m.to_bits(),
        spp_solution.position.x_m.to_bits()
    );
    assert_eq!(
        static_solution.position.y_m.to_bits(),
        spp_solution.position.y_m.to_bits()
    );
    assert_eq!(
        static_solution.position.z_m.to_bits(),
        spp_solution.position.z_m.to_bits()
    );
    assert_eq!(
        static_solution
            .per_epoch_clock
            .iter()
            .map(|clock| (clock.system, clock.clock_s.to_bits()))
            .collect::<Vec<_>>(),
        spp_solution
            .system_clocks_s
            .iter()
            .map(|(system, clock_s)| (*system, clock_s.to_bits()))
            .collect::<Vec<_>>()
    );
    assert_eq!(static_solution.used_sats[0], spp_solution.used_sats);
    assert_eq!(
        static_solution.metadata.iterations,
        spp_solution.metadata.iterations
    );
}

#[cfg(sidereon_repo_tests)]
fn number(value: &serde_json::Value) -> f64 {
    f64::from_bits(u64::from_str_radix(&value.as_str().unwrap()[2..], 16).unwrap())
}

#[cfg(sidereon_repo_tests)]
#[test]
fn stacked_sp3_matches_scipy_bits() {
    let (eph, epochs, case) = sp3_case(false);
    check_static(&eph, &epochs, &case);
}

#[cfg(sidereon_repo_tests)]
#[test]
fn stacked_sp3_large_weights() {
    let (eph, epochs, case) = sp3_case(true);
    check_static(&eph, &epochs, &case);
}

#[cfg(sidereon_repo_tests)]
#[test]
fn stacked_sp3_enu_overflow() {
    // At this scale the state fits in binary64 but the up variance does not.
    let (eph, mut epochs, case) = sp3_case(false);
    for epoch in &mut epochs {
        epoch.weights = Some(vec![2e-307; epoch.measurements.len()]);
    }
    let options = StaticSolveOptions {
        initial_position_m: std::array::from_fn(|i| number(&case["x0"][i])),
        ..Default::default()
    };
    assert!(matches!(
        solve_static(&eph, &epochs, options),
        Err(StaticSolveError::Singular(
            least_squares::SolveError::InvalidInput {
                field: "position_enu_m2",
                ..
            }
        ))
    ));
}

#[cfg(sidereon_repo_tests)]
fn sp3_case(large: bool) -> (crate::sp3::Sp3, Vec<StaticEpoch>, serde_json::Value) {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/spp_trf_solution.json")).unwrap();
    let data = &fixture["static"];
    let case = if large { &data["large_weights"] } else { data };
    let product = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(data["product"].as_str().unwrap());
    let eph = crate::sp3::Sp3::parse(&std::fs::read(product).unwrap()).unwrap();
    let x0 = &case["x0"];
    let epochs: Vec<_> = data["epochs"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, epoch)| {
            let t = epoch["t_rx_j2000_s"].as_f64().unwrap();
            let sod = 43_200.0 + (t - 646_272_000.0);
            StaticEpoch {
                measurements: epoch["measurements"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| Observation {
                        satellite_id: gps(row[0].as_u64().unwrap() as u8),
                        pseudorange_m: number(&row[1]),
                    })
                    .collect(),
                weights: large.then(|| {
                    vec![
                        number(&case["multiplier"]);
                        epoch["measurements"].as_array().unwrap().len()
                    ]
                }),
                t_rx_j2000_s: t,
                t_rx_second_of_day_s: sod,
                day_of_year: 176.0 + sod / 86_400.0,
                clock_initial_m: number(&x0[3 + i]),
                corrections: Corrections::NONE,
                klobuchar: flat_klobuchar(),
                beidou_klobuchar: None,
                galileo_nequick: None,
                sbas_iono: None,
                glonass_channels: BTreeMap::new(),
                met: SurfaceMet::default(),
                pseudorange_code: PseudorangeCode::SingleFrequency,
            }
        })
        .collect();
    (eph, epochs, case.clone())
}

#[test]
fn finite_enu_after_partial_sum_overflow() {
    // Regression lock. With v = (1,1,-3/8) the up projection is
    // u = sqrt(3/2) - 3/16. The first two terms of the up variance
    // sum to 1.75 u sqrt(3/2) > 2, but 1.75 u² < 2.
    let receiver = Wgs84Geodetic {
        lat_rad: std::f64::consts::FRAC_PI_6,
        lon_rad: std::f64::consts::FRAC_PI_4,
        height_m: 0.0,
    };
    let v = [1.0, 1.0, -0.375];
    let q = v.map(|x| v.map(|y| 1.75 * x * y));
    let unit = rotate_covariance_ecef_to_enu_m2(q, receiver).unwrap();
    #[allow(clippy::disallowed_methods)] // literal exponent
    let scale = 2f64.powi(1023);
    let large = q.map(|row| row.map(|v| v * scale));
    let rotated = rotate_covariance_ecef_to_enu_m2(large, receiver).unwrap();
    for (actual, expected) in rotated.iter().flatten().zip(unit.iter().flatten()) {
        assert_eq!(actual.to_bits(), (expected * scale).to_bits());
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn stacked_weak_gdop() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/spp_trf_solution.json")).unwrap();
    let case = &fixture["static_weak"];
    let (eph, epoch) = symmetric_epoch(case);
    check_static(&eph, &[epoch.clone(), epoch], case);
}

#[cfg(sidereon_repo_tests)]
#[test]
fn stacked_symmetric_settling() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/spp_trf_solution.json")).unwrap();
    let case = &fixture["static_symmetric"];
    let (eph, epoch) = symmetric_epoch(case);
    check_static(&eph, &[epoch.clone(), epoch.clone()], case);
    let options = StaticSolveOptions {
        initial_position_m: TRUTH,
        subproblem: TrustRegionSubproblem::SciPy,
        ..options()
    };
    let long = solve_static_without_influence(&eph, &vec![epoch; 23], options).unwrap();
    let expected = &case["long_fit"];
    for (i, x) in long.position.as_array().iter().enumerate() {
        assert_eq!(x.to_bits(), number(&expected["position_m"][i]).to_bits());
    }
    assert_eq!(long.per_epoch_clock.len(), 23);
    for (i, clock) in long.per_epoch_clock.iter().enumerate() {
        assert_eq!(
            clock.clock_s.to_bits(),
            number(&expected["clock_s"][i]).to_bits()
        );
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn stacked_small_weight_settling() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/fixtures/spp_trf_solution.json")).unwrap();
    let case = &fixture["static_symmetric"];
    let (eph, mut epoch) = symmetric_epoch(case);
    let expected = &case["small_weights"];
    epoch.weights = Some(vec![
        number(&expected["multiplier"]);
        epoch.measurements.len()
    ]);
    check_static(&eph, &[epoch.clone(), epoch], expected);
}

#[cfg(sidereon_repo_tests)]
fn symmetric_epoch(case: &serde_json::Value) -> (FixedEphemeris, StaticEpoch) {
    let mut eph = FixedEphemeris {
        positions: BTreeMap::new(),
    };
    let mut epoch = make_epoch(&make_store(1), 0, 0.0, &[]);
    epoch.measurements.clear();
    for (i, sat) in case["satellites"].as_array().unwrap().iter().enumerate() {
        let id = gps(i as u8 + 1);
        eph.positions
            .insert(id, std::array::from_fn(|j| number(&sat["position"][j])));
        epoch.measurements.push(Observation {
            satellite_id: id,
            pseudorange_m: number(&sat["code"]),
        });
    }
    (eph, epoch)
}

/// SciPy solves the frozen selection and independently fits the subsequent
/// weighted steps. The SVD uses the settled state's weights and Jacobian.
#[cfg(sidereon_repo_tests)]
fn check_static(eph: &dyn EphemerisSource, epochs: &[StaticEpoch], case: &serde_json::Value) {
    fn check(values: &[f64], expected: &serde_json::Value, field: &str) {
        let expected = expected.as_array().unwrap();
        assert_eq!(values.len(), expected.len(), "{field}");
        for (i, (&value, reference)) in values.iter().zip(expected).enumerate() {
            assert_eq!(value.to_bits(), number(reference).to_bits(), "{field}[{i}]");
        }
    }
    let options = StaticSolveOptions {
        initial_position_m: std::array::from_fn(|i| number(&case["x0"][i])),
        subproblem: TrustRegionSubproblem::SciPy,
        ..Default::default()
    };
    let inputs = validated_epoch_inputs(eph, epochs, options).unwrap();
    let model = SppModelRecipe::reference();
    let prepared = prepare_static(
        eph,
        epochs,
        &inputs,
        None,
        model,
        &StaticState::new(epochs, options),
    )
    .unwrap();
    let StaticPassEnd::Solved(fit) = solve_prepared(
        eph,
        &prepared,
        model,
        true,
        &prepared.base_weights,
        options.subproblem,
    )
    .unwrap() else {
        panic!("lost SP3 coverage");
    };
    check(fit.x.as_slice(), &case["trf_x"], "TRF");
    assert_eq!(fit.iterations + 1, case["trf_njev"]);

    let solution = solve_static(eph, epochs, options).unwrap();
    assert_eq!(
        solution.geometry_quality.gdop.to_bits(),
        number(&case["gdop"]).to_bits()
    );
    check(
        &solution.position.as_array(),
        &case["position_m"],
        "position",
    );
    assert_eq!(
        solution.metadata.iterations - fit.iterations,
        case["selection_steps"]
    );
    assert_eq!(solution.per_epoch_clock.len(), epochs.len());
    for (i, clock) in solution.per_epoch_clock.iter().enumerate() {
        assert_eq!((clock.epoch_index, clock.system), (i, GnssSystem::Gps));
        assert_eq!(
            clock.clock_s.to_bits(),
            number(&case["clock_s"][i]).to_bits(),
            "clock {i}"
        );
    }
    let mut rows = solution.residuals_m.iter();
    let mut index = 0;
    for (i, epoch) in epochs.iter().enumerate() {
        for observation in &epoch.measurements {
            let r = rows.next().unwrap();
            assert_eq!(
                (r.epoch_index, r.satellite_id),
                (i, observation.satellite_id)
            );
            let weight = number(&case["weights"][index]).to_bits();
            assert_eq!(r.base_weight.to_bits(), weight);
            assert_eq!(r.effective_weight.to_bits(), weight);
            assert_eq!(r.robust_weight_ratio.to_bits(), 1.0_f64.to_bits());
            assert_eq!(
                r.residual_m.to_bits(),
                number(&case["residual_m"][index]).to_bits()
            );
            index += 1;
        }
    }
    assert!(rows.next().is_none());
    let cov = &solution.covariance;
    assert_eq!(cov.state_m2.len(), 3 + epochs.len());
    for (i, row) in cov.state_m2.iter().enumerate() {
        check(row, &case["state_m2"][i], "state covariance");
    }
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(
                cov.position_ecef_m2[i][j].to_bits(),
                cov.state_m2[i][j].to_bits()
            );
        }
        check(
            &cov.position_enu_m2[i],
            &case["position_enu_m2"][i],
            "ENU covariance",
        );
    }
}

// The SciPy reference for this path is stacked_sp3_matches_scipy_bits.
#[test]
fn stacked_solution_recovers_truth_and_covariance_matches_hand_normal_matrix() {
    let eph = make_store(3);
    let epochs = clean_epochs(&eph, 3);
    let solution = solve_static(&eph, &epochs, options()).expect("static solve");

    assert_position_close(solution.position.as_array(), TRUTH, 2.0e-4);
    for (idx, clock) in solution.per_epoch_clock.iter().enumerate() {
        let want_m = 12.0 + idx as f64 * 4.0;
        assert_close(clock.clock_s * C_M_S, want_m, 2.0e-4, "clock");
    }

    // Dividing by c can map adjacent clock states to one reported clock_s.
    // Forward differences at those states can differ in their low bits,
    // so one of them must give the reported covariance.
    let states = solution_states(&solution);
    let matches = states.iter().any(|x| {
        let independent = independent_jacobian_covariance(&eph, &epochs, &solution, x);
        (0..independent.nrows()).all(|i| {
            (0..independent.ncols())
                .all(|j| (solution.covariance.state_m2[i][j] - independent[(i, j)]).abs() <= 1.0e-8)
        })
    });
    assert!(
        matches,
        "covariance differs at all {} reported states",
        states.len()
    );

    let hand = hand_covariance(&eph, &epochs, &solution);
    for i in 0..hand.nrows() {
        for j in 0..hand.ncols() {
            assert_close(
                solution.covariance.state_m2[i][j],
                hand[(i, j)],
                1.0e-1,
                "hand covariance",
            );
        }
    }
}

#[test]
fn covariance_shrinks_by_geometry_not_naive_epoch_count() {
    let eph = make_store(3);
    let one_epoch = clean_epochs(&eph, 1);
    let three_epochs = clean_epochs(&eph, 3);
    let single = solve_static(&eph, &one_epoch, options()).expect("single epoch");
    let stacked = solve_static(&eph, &three_epochs, options()).expect("stacked epochs");

    let single_std = trace3(single.covariance.position_ecef_m2).sqrt();
    let stacked_std = trace3(stacked.covariance.position_ecef_m2).sqrt();
    let naive_std = single_std / (3.0_f64).sqrt();

    assert!(stacked_std < single_std);
    assert!(
        (stacked_std - naive_std).abs() > single_std * 1.0e-3,
        "stacked covariance should follow geometry, not naive epoch count"
    );
}

#[test]
fn rank_deficient_geometry_returns_typed_error() {
    let mut eph = FixedEphemeris {
        positions: BTreeMap::new(),
    };
    let duplicate_los_position = sat_position(20.0, 35.0);
    let mut measurements = Vec::new();
    for prn in 1..=5 {
        let sat = gps(prn);
        eph.positions.insert(sat, duplicate_los_position);
        measurements.push(Observation {
            satellite_id: sat,
            pseudorange_m: RANGE_M + 5.0,
        });
    }
    let epoch = StaticEpoch {
        measurements,
        weights: None,
        t_rx_j2000_s: 1000.0,
        t_rx_second_of_day_s: 12_000.0,
        day_of_year: 120.0,
        clock_initial_m: 0.0,
        corrections: Corrections::NONE,
        klobuchar: flat_klobuchar(),
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: BTreeMap::new(),
        met: SurfaceMet::default(),
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
    };

    let err = solve_static(&eph, &[epoch], options()).expect_err("rank deficient");
    assert!(matches!(err, StaticSolveError::Singular(_)));
}

#[test]
fn robust_static_diagnostics_surface_bad_epoch_and_satellite() {
    let eph = make_store(3);
    let mut epochs = clean_epochs(&eph, 3);
    let bad_sat = gps(13);
    epochs[1] = make_epoch(&eph, 1, 16.0, &[80.0, -70.0, 220.0, -90.0, 65.0, -55.0]);

    let solution = solve_static(&eph, &epochs, robust_options()).expect("robust static");

    assert!(solution.metadata.outer_iterations > 0);
    let bad_row = solution
        .residuals_m
        .iter()
        .find(|row| row.satellite_id == bad_sat)
        .expect("bad satellite row");
    assert!(
        bad_row.robust_weight_ratio < 0.2,
        "bad satellite should be down-weighted"
    );

    let worst_epoch = solution
        .per_epoch_influence
        .iter()
        .min_by(|a, b| {
            a.min_robust_weight_ratio
                .total_cmp(&b.min_robust_weight_ratio)
        })
        .expect("epoch influence");
    assert_eq!(worst_epoch.epoch_index, 1);
    assert!(worst_epoch.min_robust_weight_ratio < 0.2);

    let worst_sat = solution
        .per_satellite_influence
        .iter()
        .min_by(|a, b| a.robust_weight_ratio.total_cmp(&b.robust_weight_ratio))
        .expect("satellite influence");
    assert_eq!(worst_sat.satellite_id, bad_sat);
    assert!(matches!(worst_sat.status, StaticInfluenceStatus::Solved));

    let batch_sat = solution
        .per_satellite_batch_influence
        .iter()
        .find(|influence| influence.satellite_id == bad_sat)
        .expect("batch satellite influence");
    assert_eq!(batch_sat.omitted_measurements, 1);
    assert!(batch_sat.min_robust_weight_ratio < 0.2);
}

fn independent_jacobian_covariance(
    eph: &FixedEphemeris,
    epochs: &[StaticEpoch],
    solution: &StaticSolution,
    x: &DVector<f64>,
) -> DMatrix<f64> {
    let epoch_inputs = super::validated_epoch_inputs(eph, epochs, options()).expect("epoch inputs");
    let prepared = prepare_static(
        eph,
        epochs,
        &epoch_inputs,
        None,
        SppModelRecipe::reference(),
        &super::StaticState::new(epochs, options()),
    )
    .expect("prepared");
    let weights = solution
        .residuals_m
        .iter()
        .map(|row| row.effective_weight.sqrt())
        .collect::<Vec<_>>();
    let residual = |state: &DVector<f64>| -> DVector<f64> {
        let unweighted = residual_static_unweighted(
            eph,
            &prepared,
            state.as_slice(),
            SppModelRecipe::reference(),
        )
        .expect("residuals");
        DVector::from_iterator(
            unweighted.len(),
            unweighted
                .into_iter()
                .zip(weights.iter())
                .map(|(residual_m, sqrt_weight)| residual_m * sqrt_weight),
        )
    };
    let f0 = residual(x);
    let min_steps = super::static_fd_min_steps(x.len());
    let jacobian =
        jacobian_2point_with_min_steps(residual, x, &f0, &min_steps).expect("independent jacobian");
    normal_covariance_with(&NetlibNumerics::without_contraction(), &jacobian, 1.0)
        .expect("independent covariance")
}

/// Every state whose clocks in metres divide by c to the reported clocks.
fn solution_states(solution: &StaticSolution) -> Vec<DVector<f64>> {
    let mut states = vec![solution.position.as_array().to_vec()];
    for clock in &solution.per_epoch_clock {
        let nearest = clock.clock_s * C_M_S;
        let candidates: Vec<_> = [nearest.next_down(), nearest, nearest.next_up()]
            .into_iter()
            .filter(|&m| m / C_M_S == clock.clock_s)
            .collect();
        states = states
            .iter()
            .flat_map(|state| {
                candidates.iter().map(move |&m| {
                    let mut next = state.clone();
                    next.push(m);
                    next
                })
            })
            .collect();
    }
    states.into_iter().map(DVector::from_vec).collect()
}

fn hand_covariance(
    eph: &FixedEphemeris,
    epochs: &[StaticEpoch],
    solution: &StaticSolution,
) -> DMatrix<f64> {
    let n_params = solution.covariance.state_m2.len();
    let mut design = DMatrix::zeros(solution.residuals_m.len(), n_params);
    let rx = solution.position.as_array();
    let clock_m_by_epoch = solution
        .per_epoch_clock
        .iter()
        .map(|clock| (clock.epoch_index, clock.clock_s * C_M_S))
        .collect::<BTreeMap<_, _>>();
    let clock_columns = solution
        .per_epoch_clock
        .iter()
        .enumerate()
        .map(|(clock_index, clock)| ((clock.epoch_index, clock.system), 3 + clock_index))
        .collect::<BTreeMap<_, _>>();
    for (row_index, row) in solution.residuals_m.iter().enumerate() {
        let epoch = &epochs[row.epoch_index];
        let p_meas = epoch
            .measurements
            .iter()
            .find(|measurement| measurement.satellite_id == row.satellite_id)
            .expect("measurement in epoch")
            .pseudorange_m;
        let env = SatModelEnv {
            eph,
            t_rx_j2000_s: epoch.t_rx_j2000_s,
            receive_epoch: None,
            t_rx_second_of_day_s: epoch.t_rx_second_of_day_s,
            day_of_year: epoch.day_of_year,
            corrections: epoch.corrections,
            met: crate::spp::ModelMet::Stated(epoch.met),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &epoch.glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        let inputs = solve_inputs_for_epoch(epoch, options());
        let sat = sat_model(
            &env,
            row.satellite_id,
            rx,
            clock_m_by_epoch[&row.epoch_index],
            p_meas,
            ionosphere_for(row.satellite_id.system, &Prepared::stated(&inputs)),
        )
        .expect("synthetic satellite model");
        let sat_pos = sat.sat_rot_ecef_m;
        let dx = sat_pos[0] - rx[0];
        let dy = sat_pos[1] - rx[1];
        let dz = sat_pos[2] - rx[2];
        let norm = (dx * dx + dy * dy + dz * dz).sqrt();
        let scale = row.effective_weight.sqrt();
        design[(row_index, 0)] = -dx / norm * scale;
        design[(row_index, 1)] = -dy / norm * scale;
        design[(row_index, 2)] = -dz / norm * scale;
        let clock_col = clock_columns[&(row.epoch_index, clock_system_for(row.satellite_id))];
        design[(row_index, clock_col)] = scale;
    }
    normal_covariance_with(&NetlibNumerics::without_contraction(), &design, 1.0)
        .expect("hand covariance")
}

fn clock_system_for(satellite_id: GnssSatelliteId) -> GnssSystem {
    crate::spp::clock_system(satellite_id.system, crate::spp::QzssClock::Gps)
}

// A single measurement-starved epoch (3 usable measurements) is underdetermined
// (3 meas < 4 unknowns = position3 + clock1) -> singular normal matrix -> no
// valid covariance -> rejected. Stacking N static epochs shares ONE position
// across per-epoch clocks: 3N measurements vs (3 + N) unknowns -> redundancy
// 2N-3. This proves stacking restores redundancy, yields a finite covariance,
// and recovers truth where the single snapshot cannot.
#[test]
fn starved_epochs_stack_to_recover_redundancy_and_truth() {
    let eph = make_store(3);
    let starved = |n: usize| -> Vec<StaticEpoch> {
        (0..n)
            .map(|i| {
                let mut e = make_epoch(&eph, i, 12.0 + i as f64 * 4.0, &[]);
                e.measurements.truncate(3); // starve to 3 satellites
                e
            })
            .collect()
    };

    // 1 starved epoch: 3 meas, 4 unknowns -> underdetermined -> no valid fix.
    let one = solve_static(&eph, &starved(1), options());
    match &one {
        Err(_) => {}
        Ok(s) => assert!(
            s.metadata.redundancy < 0,
            "single 3-sat epoch must be underdetermined, got redundancy {}",
            s.metadata.redundancy
        ),
    }
    eprintln!(
        "N=1 (single starved snapshot): {}",
        match &one {
            Err(e) => format!("REJECTED ({e:?})"),
            Ok(s) => format!("redundancy {}", s.metadata.redundancy),
        }
    );

    // Stacking N starved (3-sat) epochs: redundancy 2N-3, finite covariance, recovers truth.
    // (Covariance magnitude follows geometry, not naive epoch count, so it is not
    // asserted monotonic here -- see covariance_shrinks_by_geometry_not_naive_epoch_count.)
    for n in 2..=3 {
        let sol = solve_static(&eph, &starved(n), options())
            .unwrap_or_else(|e| panic!("{n} stacked 3-sat epochs should solve, got {e:?}"));
        let p = sol.position.as_array();
        #[allow(clippy::disallowed_methods)] // literal exponents
        let err_m =
            ((p[0] - TRUTH[0]).powi(2) + (p[1] - TRUTH[1]).powi(2) + (p[2] - TRUTH[2]).powi(2))
                .sqrt();
        let std_m = trace3(sol.covariance.position_ecef_m2).sqrt();
        eprintln!(
            "N={n}: redundancy {:>2}  pos_err {err_m:8.2} m  cov_std {std_m:8.2} m",
            sol.metadata.redundancy
        );
        assert_eq!(
            sol.metadata.redundancy,
            2 * n as isize - 3,
            "redundancy should be 2N-3"
        );
        assert!(
            std_m.is_finite() && std_m > 0.0,
            "stacked covariance must be finite and positive, got {std_m}"
        );
        assert!(
            err_m < 100.0,
            "stacked fix should recover truth within 100 m, got {err_m} m"
        );
    }
}

/// The Go fixture's pseudoranges come from a geometric light-time model, which iterates
/// the transmission epoch from the receiver's time tag and leaves out its clock (about
/// 0.1 ms). `tests/go_fixture_parity.rs` replays its frozen bits through that model. At
/// the replayed solution, every satellite's model in the static solve, which places the
/// transmission epoch from the pseudorange as RTKLIB `satposs` does and ranges it with
/// `geodist`, differs from the replayed one through the transmission epoch alone.
#[cfg(feature = "test-replays")]
#[test]
fn go_fixture_rtklib_placement_differs_from_the_replay_by_the_transmit_epoch_alone() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/trimmed_go_static.sp3"
    );
    let bytes = std::fs::read(path).expect("read the Go fixture SP3");
    let sp3 = crate::sp3::Sp3::parse(&bytes).expect("parse the Go fixture SP3");
    let observations = [
        (8, 23_825_519.844459895),
        (10, 22_717_690.10174763),
        (16, 20_478_653.376262885),
        (18, 21_768_335.23365917),
        (20, 21_248_327.738292538),
        (21, 20_808_709.800933376),
        (26, 21_126_481.58786735),
        (27, 21_341_367.541037586),
    ]
    .into_iter()
    .map(|(prn, pseudorange_m)| Observation {
        satellite_id: gps(prn),
        pseudorange_m,
    })
    .collect::<Vec<_>>();
    let inputs = SolveInputs {
        observations,
        t_rx_j2000_s: 646_272_000.0,
        t_rx_second_of_day_s: 43_200.0,
        day_of_year: 176.5,
        initial_guess: [4.5e6, 0.5e6, 4.5e6, 0.0],
        corrections: Corrections::NONE,
        klobuchar: flat_klobuchar(),
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: BTreeMap::new(),
        met: SurfaceMet::default(),
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    };
    let epochs = [
        StaticEpoch::from_solve_inputs(inputs.clone()),
        StaticEpoch::from_solve_inputs(inputs.clone()),
    ];
    let replay =
        solve_static_geometric_light_time_replay(&sp3, &epochs, StaticSolveOptions::default())
            .expect("replayed static solve");
    let rx = replay.position.as_array();
    let b = replay.per_epoch_clock[0].clock_s * crate::constants::C_M_S;
    let env = SatModelEnv {
        eph: &sp3,
        t_rx_j2000_s: inputs.t_rx_j2000_s,
        receive_epoch: None,
        t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
        day_of_year: inputs.day_of_year,
        corrections: inputs.corrections,
        met: crate::spp::ModelMet::Stated(inputs.met),
        troposphere_model: inputs.troposphere_model,
        glonass_channels: &inputs.glonass_channels,
        model: SppModelRecipe::geometric_light_time_replay(),
        pseudorange_code: inputs.pseudorange_code,
        placement_pseudoranges_m: None,
    };
    for observation in &inputs.observations {
        crate::spp::test_support::assert_only_the_transmit_epoch_differs(
            &sp3,
            &env,
            observation.satellite_id,
            rx,
            b,
            observation.pseudorange_m,
            &inputs.klobuchar,
            &format!("Go fixture {}", observation.satellite_id),
        );
    }
}

#[test]
fn default_options_return_geodetic_coordinates() {
    let eph = make_store(3);
    let epochs = clean_epochs(&eph, 3);
    let with = StaticSolveOptions {
        initial_position_m: options().initial_position_m,
        ..StaticSolveOptions::default()
    };
    assert!(with.with_geodetic);
    let without = StaticSolveOptions {
        with_geodetic: false,
        ..with
    };
    for count in [1, 3] {
        let with = solve_static(&eph, &epochs[..count], with).expect("default options");
        let mut without = solve_static(&eph, &epochs[..count], without).expect("no geodetic");
        assert_eq!(without.geodetic, None);
        assert!(with.geodetic.is_some());
        without.geodetic = with.geodetic;
        // `Debug` writes every float in its shortest exact form.
        assert_eq!(format!("{with:?}"), format!("{without:?}"));
    }
}

#[test]
fn robust_settings_out_of_range_are_refused() {
    let eph = make_store(2);
    let epochs = clean_epochs(&eph, 2);
    for (robust, field, kind) in crate::spp::invalid_robust_configs() {
        let options = StaticSolveOptions {
            robust: Some(robust),
            ..options()
        };
        let error = solve_static(&eph, &epochs, options).expect_err(field);
        assert!(
            matches!(error, StaticSolveError::InvalidInput { field: f, kind: k } if f == field && k == kind),
            "{field}: {error:?}"
        );
    }
}

#[test]
fn the_start_of_the_first_epoch_fills_in_a_start_not_stated() {
    let epoch = |x_m: f64| SolveInputs {
        initial_guess: [x_m, 2.0e6, 3.0e6, 40.0],
        ..SolveInputs::default()
    };
    let epochs = [epoch(1.0e6), epoch(9.0e6)];
    let unstated = StaticSolveOptions::default();
    let taken = unstated.with_start_of_first_epoch(&epochs);
    assert_eq!(taken.initial_position_m, [1.0e6, 2.0e6, 3.0e6]);
    let stated = unstated.with_initial_position_m([7.0, 8.0, 9.0]);
    let kept = stated.with_start_of_first_epoch(&epochs);
    assert_eq!(kept.initial_position_m, [7.0, 8.0, 9.0]);
    let without_epochs = unstated.with_start_of_first_epoch(&[]);
    assert_eq!(without_epochs.initial_position_m, [0.0; 3]);
}
