#![no_main]

mod compute_common;

use std::collections::BTreeMap;
use std::sync::OnceLock;

use arbitrary::Arbitrary;
use compute_common::*;
use libfuzzer_sys::fuzz_target;
use sidereon_core::{
    astro::time::RtklibEpoch,
    ephemeris::BroadcastEphemeris,
    estimation::recipe::SolverRecipe,
    geometry::{azimuth_elevation_rtklib, dop_rtklib, line_of_sight_from_az_el_deg},
    observables::{ObservableEphemerisSource, ObservableState, ObservablesError},
    positioning::{
        self, Corrections, EphemerisSource, KlobucharCoeffs, LineOfSight, Observation,
        RobustConfig, RtklibFaultExclusion, RtklibSppOptions, SolveInputs, SurfaceMet,
    },
    ppp_corrections::CivilDateTime,
    precise_positioning::raim::{
        global_test, global_test_with_geometry, per_satellite_statistics, protection_levels,
    },
    precise_positioning::{
        self, FixedAmbiguityOptions, FixedSolveConfig, FloatEpoch, FloatObservation, FloatResidual,
        FloatSolution, FloatSolveConfig, FloatSolveOptions, FloatState, FloatStatus,
        KinematicConfig, KinematicMotionModel, KinematicState, MeasurementWeights, RaimConfig,
        RaimGeometryRow, RangeCorrections, ReceiverVelocityState, TroposphereOptions,
        VelocityConfig, VelocityObservation as PppVelocityObservation, VelocityRobustConfig,
    },
    rinex::observations::{ObservationFile, SignalPolicy},
    velocity::{self, VelocityObservable, VelocityObservation, VelocitySolveOptions},
    GnssSatelliteId, GnssSystem, Wgs84Geodetic,
};

#[derive(Debug, Arbitrary)]
struct Input {
    positions: [[f64; 3]; 8],
    velocities: [[f64; 3]; 8],
    clocks: [f64; 8],
    clock_rates: [f64; 8],
    receiver: [f64; 4],
    values: Vec<f64>,
    bits: [u8; 8],
    scalars: [f64; 16],
}

struct FuzzSource {
    positions: [[f64; 3]; 8],
    velocities: [[f64; 3]; 8],
    clocks: [f64; 8],
    clock_rates: [f64; 8],
}

impl FuzzSource {
    fn idx(sat: GnssSatelliteId) -> usize {
        usize::from(sat.prn.saturating_sub(1)) % 8
    }

    fn state(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ObservableState {
        let idx = Self::idx(sat);
        let position_ecef_m = [
            self.positions[idx][0] + self.velocities[idx][0] * t_j2000_s,
            self.positions[idx][1] + self.velocities[idx][1] * t_j2000_s,
            self.positions[idx][2] + self.velocities[idx][2] * t_j2000_s,
        ];
        ObservableState {
            position_ecef_m,
            clock_s: Some(self.clocks[idx] + self.clock_rates[idx] * t_j2000_s),
        }
    }
}

impl ObservableEphemerisSource for FuzzSource {
    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        Ok(self.state(sat, t_j2000_s))
    }
}

impl EphemerisSource for FuzzSource {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let state = self.state(sat, t_j2000_s);
        Some((state.position_ecef_m, state.clock_s.unwrap_or(0.0)))
    }
}

fn gps_sat(idx: usize) -> Option<GnssSatelliteId> {
    GnssSatelliteId::new(GnssSystem::Gps, (idx as u8 % 32) + 1).ok()
}

fn observations(input: &Input) -> Vec<Observation> {
    let count = bounded_usize(input.bits[0], 0, MAX_OBS);
    (0..count)
        .filter_map(|idx| {
            Some(Observation {
                satellite_id: gps_sat(idx)?,
                pseudorange_m: input
                    .values
                    .get(idx)
                    .copied()
                    .unwrap_or(input.scalars[idx % 16]),
            })
        })
        .collect()
}

fn float_observations(input: &Input) -> Vec<FloatObservation> {
    let count = bounded_usize(input.bits[1], 0, MAX_OBS);
    (0..count)
        .filter_map(|idx| {
            let sat = gps_sat(idx)?;
            let id = sat.to_string();
            Some(FloatObservation {
                sat,
                satellite_id: id.clone(),
                ambiguity_id: id,
                code_m: input
                    .values
                    .get(idx)
                    .copied()
                    .unwrap_or(input.scalars[idx % 16]),
                phase_m: input
                    .values
                    .get(idx + MAX_OBS)
                    .copied()
                    .unwrap_or(input.scalars[(idx + 1) % 16]),
                freq1_hz: input.scalars[6],
                freq2_hz: input.scalars[7],
                glonass_channel: None,
                signals: None,
            })
        })
        .collect()
}

fn float_epoch(input: &Input) -> FloatEpoch {
    // The solves refuse an epoch that states two instants, so half of the inputs
    // state one.
    let second = input.scalars[8];
    if input.scalars[9] > 0.0 {
        return FloatEpoch {
            epoch: CivilDateTime {
                year: 2000,
                month: 1,
                day: 1,
                hour: 12,
                minute: 0,
                second,
            },
            jd_whole: 2_451_545.0,
            jd_fraction: second / 86_400.0,
            t_rx_j2000_s: second,
            observations: float_observations(input),
        };
    }
    FloatEpoch {
        epoch: CivilDateTime {
            year: 2020,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second,
        },
        jd_whole: input.scalars[9],
        jd_fraction: input.scalars[10],
        t_rx_j2000_s: input.scalars[11],
        observations: float_observations(input),
    }
}

fn ppp_state(input: &Input, epoch: &FloatEpoch) -> FloatState {
    FloatState {
        position_m: [input.receiver[0], input.receiver[1], input.receiver[2]],
        clocks_m: vec![input.receiver[3]],
        ambiguities_m: epoch
            .observations
            .iter()
            .map(|obs| (obs.ambiguity_id.clone(), input.scalars[12]))
            .collect(),
        ztd_m: input.scalars[13],
        tropo_gradient_north_m: 0.0,
        tropo_gradient_east_m: 0.0,
        residual_ionosphere_m: BTreeMap::new(),
    }
}

fn float_config(input: &Input) -> FloatSolveConfig {
    let weights = MeasurementWeights {
        code: input.scalars[0],
        phase: input.scalars[1],
        elevation_weighting: input.bits[2] & 1 == 1,
    };
    let tropo = TroposphereOptions::disabled();
    let corrections = RangeCorrections::disabled();
    let mut opts = FloatSolveOptions::default();
    opts.max_iterations = bounded_usize(input.bits[3], 1, 5);
    opts.position_tolerance_m = input.scalars[2];
    opts.clock_tolerance_m = input.scalars[3];
    opts.ambiguity_tolerance_m = input.scalars[4];
    opts.ztd_tolerance_m = input.scalars[5];
    let mut config = FloatSolveConfig::new(
        weights,
        tropo,
        corrections.clone(),
        opts,
        None,
        input.bits[4] & 1 == 1,
        false,
    );
    config.weights = weights;
    config.tropo = tropo;
    config.corrections = corrections;
    config.opts = opts;
    config.elevation_cutoff_deg = None;
    config.residual_screen = input.bits[4] & 1 == 1;
    config.estimate_residual_ionosphere = false;
    config
}

fn raim_residuals(epoch: &FloatEpoch, input: &Input) -> Vec<FloatResidual> {
    epoch
        .observations
        .iter()
        .enumerate()
        .map(|(idx, obs)| FloatResidual {
            epoch_index: 0,
            satellite_id: obs.satellite_id.clone(),
            ambiguity_id: obs.ambiguity_id.clone(),
            code_m: input.values.get(idx).copied().unwrap_or(0.0),
            phase_m: input.values.get(idx + 1).copied().unwrap_or(0.0),
            code_weight: input.scalars[0],
            phase_weight: input.scalars[1],
        })
        .collect()
}

fn finite_square(dim: usize, value: f64) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; dim]; dim];
    for (idx, row) in m.iter_mut().enumerate() {
        row[idx] = value;
    }
    m
}

fn broadcast_epoch() -> &'static (BroadcastEphemeris, SolveInputs) {
    static EPOCH: OnceLock<(BroadcastEphemeris, SolveInputs)> = OnceLock::new();
    EPOCH.get_or_init(|| {
        let nav = BroadcastEphemeris::from_nav(include_str!(
            "../../crates/sidereon-core/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
        )).expect("ESBC navigation");
        let obs = ObservationFile::parse(include_str!(
            "../../crates/sidereon-core/tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"
        )).expect("ESBC observations");
        let policy = SignalPolicy {
            codes: [
                (GnssSystem::Gps, vec!["C1C".to_owned()]),
                (GnssSystem::Glonass, vec!["C1C".to_owned()]),
                (GnssSystem::Galileo, vec!["C1C".to_owned()]),
                (GnssSystem::BeiDou, vec!["C2I".to_owned()]),
            ].into(),
        };
        let options = positioning::RinexSppOptions::new(policy)
            .with_initial_guess([3.5e6, 5.0e5, 5.3e6, 0.0]);
        let inputs = positioning::spp_inputs_from_rinex_obs(&obs, &nav, &options)
            .expect("ESBC epoch inputs").remove(0).inputs;
        (nav, inputs)
    })
}

fn check_rtklib_positioning(input: &Input, raw: &SolveInputs, receiver: [f64; 3]) {
    let angles = input.positions.map(|sat| {
        let [az, el] = azimuth_elevation_rtklib(receiver, sat);
        if az.is_finite() {
            assert!((0.0..=std::f64::consts::TAU).contains(&az));
        }
        if el.is_finite() {
            assert!(el.abs() <= std::f64::consts::FRAC_PI_2);
        }
        [az, el]
    });
    let regular_angles = input.positions.map(|[_, y, z]| {
        let sat = [26.0e6, y % 2.0e7, z % 2.0e7];
        let angles = azimuth_elevation_rtklib([6_378_137.0, 0.0, 0.0], sat);
        if sat.iter().all(|x| x.is_finite()) {
            assert!((0.0..=std::f64::consts::TAU).contains(&angles[0]));
            assert!((0.0..=std::f64::consts::FRAC_PI_2).contains(&angles[1]));
        }
        angles
    });
    let raw_angles: [[f64; 2]; 8] =
        core::array::from_fn(|i| [input.scalars[i], input.scalars[i + 8]]);
    for angles in [angles, raw_angles, regular_angles] {
        let dop = dop_rtklib(&angles, input.scalars[0]);
        assert!([dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop]
            .into_iter()
            .all(|x| x.is_finite() && x >= 0.0));
        assert!(dop.system_tdops.is_empty());
    }
    let insufficient = dop_rtklib(&regular_angles[..3], 0.0);
    assert!([
        insufficient.gdop,
        insufficient.pdop,
        insufficient.hdop,
        insufficient.vdop,
        insufficient.tdop
    ]
    .into_iter()
    .all(|x| x.to_bits() == 0));

    let (nav, nominal) = broadcast_epoch();
    let mut inputs = if input.bits[4] & 1 == 0 {
        nominal.clone()
    } else {
        raw.clone()
    };
    if input.bits[4] & 2 != 0 {
        for (obs, value) in inputs.observations.iter_mut().zip(&input.values) {
            obs.pseudorange_m = *value;
        }
    }
    if input.bits[4] & 4 != 0 {
        inputs.initial_guess = raw.initial_guess;
    }
    let whole = nominal.t_rx_j2000_s.floor();
    let nominal_epoch = RtklibEpoch::new(whole as i64, nominal.t_rx_j2000_s - whole).unwrap();
    let epoch = if input.bits[4] & 8 == 0 {
        nominal_epoch.checked_add_seconds(input.scalars[2])
    } else {
        RtklibEpoch::new(input.scalars[2] as i64, input.scalars[3])
    };
    let mut options = RtklibSppOptions::default();
    options.fault_exclusion = match input.bits[3] % 3 {
        0 => RtklibFaultExclusion::Off,
        1 => RtklibFaultExclusion::OnFailure,
        _ => RtklibFaultExclusion::Always,
    };
    if input.bits[4] & 16 != 0 {
        options.elevation_mask_rad = input.scalars[4];
    }
    if let Some(epoch) = epoch {
        if let Ok(solution) = positioning::solve_rtklib(nav, &inputs, epoch, options) {
            assert_all_finite(
                "solve_rtklib",
                solution
                    .position_m
                    .into_iter()
                    .chain(solution.inter_system_clock_s)
                    .chain([
                        solution.gps_clock_s,
                        solution.chi_square,
                        solution.dop.gdop,
                        solution.dop.pdop,
                        solution.dop.hdop,
                        solution.dop.vdop,
                        solution.dop.tdop,
                    ])
                    .chain(solution.residuals_m.iter().copied()),
            );
            assert!((1..=10).contains(&solution.iterations));
            assert!(solution.chi_square >= 0.0 && (0.0..=30.0).contains(&solution.dop.gdop));
            assert_eq!(solution.used_satellites.len(), solution.residuals_m.len());
            assert_eq!(solution.used_satellites.len(), solution.variances_m2.len());
            assert!(solution
                .variances_m2
                .iter()
                .all(|x| x.is_finite() && *x > 0.0));
            let mut ordered = inputs
                .observations
                .iter()
                .take(96)
                .map(|obs| obs.satellite_id);
            for id in solution.used_satellites {
                assert!(ordered.any(|candidate| candidate == id));
                assert_ne!(Some(id), solution.excluded);
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let Some(input) = fuzz_input::<Input>(data) else {
        return;
    };
    let source = FuzzSource {
        positions: input.positions,
        velocities: input.velocities,
        clocks: input.clocks,
        clock_rates: input.clock_rates,
    };
    let receiver = [input.receiver[0], input.receiver[1], input.receiver[2]];
    let geodetic = Wgs84Geodetic::new(input.scalars[14], input.scalars[15], input.receiver[3]);
    assert_ok_finite_or_err("Wgs84Geodetic::new", geodetic.as_ref());
    let geodetic = geodetic.ok();

    let mut robust_cfg = RobustConfig::default();
    robust_cfg.huber_k = input.scalars[5];
    robust_cfg.scale_floor_m = input.scalars[6];
    robust_cfg.max_outer = bounded_usize(input.bits[5], 1, 4);
    robust_cfg.outer_tol_m = input.scalars[7];

    let solve_inputs = SolveInputs {
        observations: observations(&input),
        t_rx_j2000_s: input.scalars[11],
        t_rx_second_of_day_s: input.scalars[8],
        day_of_year: input.scalars[9],
        initial_guess: input.receiver,
        corrections: Corrections::NONE,
        klobuchar: KlobucharCoeffs {
            alpha: [input.scalars[0]; 4],
            beta: [input.scalars[1]; 4],
        },
        galileo_nequick: None,
        beidou_klobuchar: None,
        sbas_iono: None,
        glonass_channels: BTreeMap::new(),
        met: SurfaceMet {
            pressure_hpa: input.scalars[2],
            temperature_k: input.scalars[3],
            relative_humidity: input.scalars[4],
        },
        robust: Some(robust_cfg),
        pseudorange_code: if input.bits[6] & 2 == 0 {
            positioning::PseudorangeCode::SingleFrequency
        } else {
            positioning::PseudorangeCode::IonosphereFree
        },
        qzss_clock: if input.bits[6] & 4 == 0 {
            positioning::QzssClock::Gps
        } else {
            positioning::QzssClock::Separate
        },
        troposphere_model: if input.bits[6] & 8 == 0 {
            positioning::TroposphereModel::Rtklib
        } else {
            positioning::TroposphereModel::SaastamoinenNiell
        },
    };
    check_rtklib_positioning(&input, &solve_inputs, receiver);
    assert_ok_finite_or_err(
        "positioning::solve",
        positioning::solve(&source, &solve_inputs, input.bits[6] & 1 == 1),
    );
    assert_ok_finite_or_err(
        "positioning::solve_with_solver",
        positioning::solve_with_solver(
            &source,
            &solve_inputs,
            input.bits[6] & 1 == 1,
            SolverRecipe::OwnedDeterministicTrf,
        ),
    );

    let los: Vec<LineOfSight> = cap_vec(input.positions.to_vec(), MAX_OBS)
        .into_iter()
        .map(|p| LineOfSight::new(p[0], p[1], p[2]))
        .collect();
    let weights: Vec<f64> = (0..los.len())
        .map(|idx| input.values.get(idx).copied().unwrap_or(1.0))
        .collect();
    if let Some(geodetic) = geodetic {
        assert_ok_finite_or_err(
            "positioning::dop",
            positioning::dop(&los, &weights, geodetic),
        );
        assert_ok_finite_or_err(
            "positioning::line_of_sight_from_az_el_deg",
            line_of_sight_from_az_el_deg(input.scalars[0], input.scalars[1], geodetic),
        );
    }

    let epoch = float_epoch(&input);
    let state = ppp_state(&input, &epoch);
    let config = float_config(&input);
    assert_ok_finite_or_err(
        "precise_positioning::solve_float_epoch",
        precise_positioning::solve_float_epoch(
            &source,
            epoch.clone(),
            state.clone(),
            config.clone(),
        ),
    );
    assert_ok_finite_or_err(
        "precise_positioning::solve_float_epochs",
        precise_positioning::solve_float_epochs(
            &source,
            std::slice::from_ref(&epoch),
            state.clone(),
            config.clone(),
        ),
    );
    let residuals = raim_residuals(&epoch, &input);
    let geometry: Vec<RaimGeometryRow> = residuals
        .iter()
        .enumerate()
        .map(|(idx, residual)| RaimGeometryRow {
            satellite_id: residual.satellite_id.clone(),
            line_of_sight: los
                .get(idx)
                .copied()
                .unwrap_or_else(|| LineOfSight::new(1.0, 0.0, 0.0)),
        })
        .collect();
    let mut raim_config = RaimConfig::default();
    raim_config.false_alarm_probability = input.scalars[0];
    raim_config.missed_detection_probability = input.scalars[1];
    raim_config.measurement_sigma_m = input.scalars[2];
    raim_config.chi_square_threshold = Some(input.scalars[3]);
    assert_ok_finite_or_err(
        "precise_positioning::global_test",
        global_test(&residuals, bounded_usize(input.bits[7], 1, 16), raim_config),
    );
    assert_ok_finite_or_err(
        "precise_positioning::global_test_with_geometry",
        global_test_with_geometry(&residuals, &geometry, raim_config),
    );
    assert_ok_finite_or_err(
        "precise_positioning::per_satellite_statistics",
        per_satellite_statistics(&residuals, &geometry, raim_config),
    );
    if let Some(geodetic) = geodetic {
        assert_ok_finite_or_err(
            "precise_positioning::protection_levels",
            protection_levels(&geometry, geodetic, raim_config),
        );
    }
    let posterior_variance_factor = input.scalars[14].abs();
    let float_solution = FloatSolution {
        position_m: receiver,
        epoch_clocks_m: vec![input.receiver[3]],
        ambiguities_m: state.ambiguities_m.clone(),
        residual_ionosphere_m: BTreeMap::new(),
        ztd_residual_m: Some(input.scalars[13]),
        tropo_gradient_north_m: Some(0.0),
        tropo_gradient_east_m: Some(0.0),
        tropo_gradient_covariance_m2: Some([[1.0, 0.0], [0.0, 1.0]]),
        formal_tropo_gradient_covariance_m2: Some([[1.0, 0.0], [0.0, 1.0]]),
        residuals_m: residuals.clone(),
        used_sats: epoch
            .observations
            .iter()
            .map(|obs| obs.satellite_id.clone())
            .collect(),
        iterations: bounded_usize(input.bits[3], 1, 5),
        converged: input.bits[0] & 1 == 1,
        status: FloatStatus::MaxIterations,
        code_rms_m: input.scalars[4],
        phase_rms_m: input.scalars[5],
        weighted_rms_m: input.scalars[6],
        ssr_bias_exclusions: Vec::new(),
        unplaced_observations: Vec::new(),
        solved_epoch_indices: vec![0],
        residual_screen: false,
        solve_options: sidereon_core::precise_positioning::FloatSolveOptions::default(),
        residual_screen_removals: Vec::new(),
        position_covariance: sidereon_core::dop::PositionCovariance {
            ecef_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            enu_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
        formal_position_covariance: sidereon_core::dop::PositionCovariance {
            ecef_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            enu_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
        posterior_variance_factor,
        posterior_variance_factor_estimated: input.bits[1] & 1 == 1,
        position_covariance_scale_factor: posterior_variance_factor,
        temporal_position_covariance: sidereon_core::dop::PositionCovariance {
            ecef_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            enu_m2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
        temporal_position_covariance_scale_factor: 1.0,
        temporal_correlation: sidereon_core::precise_positioning::TemporalCorrelationSummary {
            lag1_autocorrelation: 0.0,
            decorrelation_time_epochs: 0.0,
            decorrelation_time_s: None,
            nominal_sample_count: 0,
            effective_sample_count: 0.0,
            variance_inflation_factor: 1.0,
            arcs_used: 0,
        },
    };
    let ratio_threshold = input.scalars[8];
    let wavelengths_m = epoch
        .observations
        .iter()
        .map(|obs| (obs.ambiguity_id.clone(), input.scalars[7]))
        .collect();
    let offsets_m = BTreeMap::new();
    let mut ambiguity = FixedAmbiguityOptions::new(ratio_threshold);
    ambiguity.wavelengths_m = wavelengths_m;
    ambiguity.offsets_m = offsets_m;
    ambiguity.ratio_threshold = ratio_threshold;
    let mut fixed_config = FixedSolveConfig::new(
        config.weights,
        config.tropo,
        config.corrections.clone(),
        config.opts,
        None,
        ambiguity.clone(),
        false,
    );
    fixed_config.weights = config.weights;
    fixed_config.tropo = config.tropo;
    fixed_config.corrections = config.corrections.clone();
    fixed_config.opts = config.opts;
    fixed_config.elevation_cutoff_deg = None;
    fixed_config.ambiguity = ambiguity;
    fixed_config.estimate_residual_ionosphere = false;
    assert_ok_finite_or_err(
        "precise_positioning::solve_fixed_from_float",
        precise_positioning::solve_fixed_from_float(
            &source,
            std::slice::from_ref(&epoch),
            float_solution,
            fixed_config,
        ),
    );
    assert_ok_finite_or_err(
        "precise_positioning::solve_float_epoch_with_raim",
        precise_positioning::solve_float_epoch_with_raim(
            &source,
            epoch.clone(),
            state.clone(),
            config.clone(),
            raim_config,
        ),
    );

    let mut kin_state = KinematicState {
        position_m: receiver,
        clock_m: input.receiver[3],
        ztd_residual_m: input.scalars[13],
        ambiguities_m: state.ambiguities_m.clone(),
    };
    let mut kin_cov = finite_square(kin_state.dimension(), input.scalars[10]);
    let default = KinematicConfig::default();
    let mut kin_config = KinematicConfig::default();
    kin_config.initial_state = kin_state.clone();
    kin_config.initial_covariance_m2 = kin_cov.clone();
    kin_config.motion = KinematicMotionModel::ConstantVelocity {
        velocity_m_s: input.velocities[0],
    };
    kin_config.process_noise = default.process_noise;
    kin_config.new_ambiguity_variance_m2 = default.new_ambiguity_variance_m2;
    kin_config.weights = default.weights;
    kin_config.tropo = default.tropo;
    kin_config.corrections = default.corrections;
    let active: Vec<String> = epoch
        .observations
        .iter()
        .map(|obs| obs.ambiguity_id.clone())
        .collect();
    assert_ok_or_err(
        "precise_positioning::predict_kinematic_state",
        precise_positioning::predict_kinematic_state(
            &mut kin_state,
            &mut kin_cov,
            input.scalars[11],
            &active,
            &kin_config,
        ),
    );
    assert_ok_finite_or_err(
        "precise_positioning::correct_kinematic_state",
        precise_positioning::correct_kinematic_state(
            &source,
            0,
            &epoch,
            &mut kin_state,
            &mut kin_cov,
            &kin_config,
        ),
    );
    assert_ok_finite_or_err(
        "precise_positioning::solve_kinematic_ppp",
        precise_positioning::solve_kinematic_ppp(&source, std::slice::from_ref(&epoch), kin_config),
    );

    let ppp_velocity_obs: Vec<PppVelocityObservation> =
        (0..bounded_usize(input.bits[1], 0, MAX_OBS))
            .filter_map(|idx| {
                Some(PppVelocityObservation {
                    sat: gps_sat(idx)?,
                    satellite_position_m: input.positions[idx % 8],
                    satellite_velocity_m_s: input.velocities[idx % 8],
                    measured_range_rate_m_s: input.values.get(idx).copied().unwrap_or(0.0),
                    sigma_m_s: input.scalars[12],
                    satellite_clock_drift_m_s: input.clock_rates[idx % 8],
                })
            })
            .collect();
    if let Some(first) = ppp_velocity_obs.first() {
        assert_option_finite(
            "precise_positioning::predict_range_rate_m_s",
            precise_positioning::predict_range_rate_m_s(
                first,
                ReceiverVelocityState::stationary_at(receiver),
            ),
        );
    }
    let mut velocity_robust = VelocityRobustConfig::default();
    velocity_robust.huber_k = input.scalars[0];
    velocity_robust.scale_floor_m_s = input.scalars[1];
    velocity_robust.max_outer = bounded_usize(input.bits[2], 1, 4);
    velocity_robust.outer_tol_m_s = input.scalars[2];
    let mut velocity_config = VelocityConfig::default();
    velocity_config.minimum_observations = bounded_usize(input.bits[0], 1, 8);
    velocity_config.robust = Some(velocity_robust);
    assert_ok_finite_or_err(
        "precise_positioning::solve_velocity",
        precise_positioning::solve_velocity(&ppp_velocity_obs, receiver, velocity_config),
    );

    let velocity_obs: Vec<VelocityObservation> = (0..bounded_usize(input.bits[1], 0, MAX_OBS))
        .filter_map(|idx| {
            Some(VelocityObservation {
                satellite_id: gps_sat(idx)?,
                value: input.values.get(idx).copied().unwrap_or(0.0),
                carrier_hz: input.scalars[7],
                sat_clock_drift_s_s: input.clock_rates[idx % 8],
            })
        })
        .collect();
    assert_ok_finite_or_err(
        "velocity::doppler_to_range_rate",
        velocity::doppler_to_range_rate(input.scalars[0], input.scalars[1]),
    );
    assert_ok_finite_or_err(
        "velocity::range_rate_to_doppler",
        velocity::range_rate_to_doppler(input.scalars[2], input.scalars[3]),
    );
    let mut velocity_solve_opts = VelocitySolveOptions::default();
    velocity_solve_opts.observable = if input.bits[0] & 1 == 0 {
        VelocityObservable::RangeRate
    } else {
        VelocityObservable::Doppler
    };
    velocity_solve_opts.light_time = input.bits[1] & 1 == 1;
    velocity_solve_opts.sagnac = input.bits[2] & 1 == 1;
    assert_ok_finite_or_err(
        "velocity::solve",
        velocity::solve(
            &source,
            &velocity_obs,
            receiver,
            input.scalars[11],
            velocity_solve_opts,
        ),
    );
});
