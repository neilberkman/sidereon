use sidereon_core::astro::math::vec3::{dot3, norm3};
#[cfg(sidereon_repo_tests)]
use sidereon_core::astro::time::model::JulianDateSplit;
#[cfg(sidereon_repo_tests)]
use sidereon_core::astro::time::split_julian_date;
use sidereon_core::constants::{C_M_S, F_L1_HZ};
#[cfg(sidereon_repo_tests)]
use sidereon_core::constants::{SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_MINUTE};
#[cfg(sidereon_repo_tests)]
use sidereon_core::ephemeris::{BroadcastEphemeris, BroadcastSelectionPolicy};
#[cfg(sidereon_repo_tests)]
use sidereon_core::estimation::recipe::SolverRecipe;
#[cfg(sidereon_repo_tests)]
use sidereon_core::observables::j2000_seconds_from_split;
use sidereon_core::observables::{
    predict, ObservableEphemerisSource, ObservableState, ObservablesError, PredictOptions,
};
use sidereon_core::positioning::{
    solve, solve_doppler_velocity, solve_with_doppler_velocity,
    solve_with_doppler_velocity_with_options, Corrections, DopplerEarthRotation,
    DopplerObservation, DopplerVelocityInputs, DopplerVelocityOptions, EphemerisSource,
    KlobucharCoeffs, Observation, SolveInputs, SurfaceMet,
};
#[cfg(sidereon_repo_tests)]
use sidereon_core::positioning::{solve_trust_region_with_doppler_velocity, solve_with_solver};
#[cfg(sidereon_repo_tests)]
use sidereon_core::rinex::nav::parse_nav;
use sidereon_core::rinex::observations::RinexObs;
#[cfg(sidereon_repo_tests)]
use sidereon_core::rinex::observations::{
    observation_values, ObsEpoch, ObsEpochTime, ObservationFilter,
};
use sidereon_core::rinex::qc::{repair_obs_text, RepairOptions};
use sidereon_core::velocity::{range_rate_to_doppler, VelocityError};
use sidereon_core::{Error, GnssSatelliteId, GnssSystem};

#[derive(Debug, Clone, Copy)]
struct SatState {
    id: GnssSatelliteId,
    position0_m: [f64; 3],
    velocity_m_s: [f64; 3],
}

#[derive(Debug, Clone)]
struct LinearSource {
    t0_s: f64,
    sats: Vec<SatState>,
}

impl LinearSource {
    fn state(&self, sat: GnssSatelliteId, t_s: f64) -> Option<[f64; 3]> {
        let state = self.sats.iter().find(|state| state.id == sat)?;
        let dt = t_s - self.t0_s;
        Some([
            state.position0_m[0] + state.velocity_m_s[0] * dt,
            state.position0_m[1] + state.velocity_m_s[1] * dt,
            state.position0_m[2] + state.velocity_m_s[2] * dt,
        ])
    }
}

impl EphemerisSource for LinearSource {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        Some((self.state(sat, t_j2000_s)?, 0.0))
    }
}

impl sidereon_core::sbas::IssueAwareBroadcast for LinearSource {
    fn state_by_iode_at(&self, _: GnssSatelliteId, _: u8, _: f64) -> Option<([f64; 3], f64)> {
        None
    }
}

impl ObservableEphemerisSource for LinearSource {
    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        let Some(position_ecef_m) = self.state(sat, t_j2000_s) else {
            return Err(ObservablesError::NoEphemeris);
        };
        Ok(ObservableState {
            position_ecef_m,
            clock_s: Some(0.0),
        })
    }
}

fn gps(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS satellite")
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let n = norm3(v);
    [v[0] / n, v[1] / n, v[2] / n]
}

fn add_scaled(a: [f64; 3], b: [f64; 3], scale: f64) -> [f64; 3] {
    [
        a[0] + b[0] * scale,
        a[1] + b[1] * scale,
        a[2] + b[2] * scale,
    ]
}

fn synthetic_case() -> (LinearSource, [f64; 3], [f64; 3], f64) {
    let t0_s = 800_000.0;
    let receiver0_m = [6_378_137.0, 0.0, 0.0];
    let receiver_velocity_m_s = [8.0, -3.0, 2.0];
    let directions = [
        [0.75, 0.50, 0.43],
        [0.65, -0.60, 0.46],
        [0.85, 0.25, -0.46],
        [0.55, -0.10, 0.83],
        [0.70, 0.70, -0.14],
        [0.90, -0.35, 0.26],
    ];
    let sat_velocities = [
        [80.0, -320.0, 120.0],
        [-40.0, 260.0, -160.0],
        [140.0, 40.0, 210.0],
        [-180.0, -130.0, 70.0],
        [30.0, 180.0, -220.0],
        [110.0, -90.0, -140.0],
    ];
    let sats = directions
        .into_iter()
        .zip(sat_velocities)
        .enumerate()
        .map(|(index, (direction, velocity_m_s))| SatState {
            id: gps((index + 1) as u8),
            position0_m: add_scaled(receiver0_m, unit(direction), 23_000_000.0),
            velocity_m_s,
        })
        .collect();

    (
        LinearSource { t0_s, sats },
        receiver0_m,
        receiver_velocity_m_s,
        t0_s,
    )
}

fn receiver_position_at(
    receiver0_m: [f64; 3],
    velocity_m_s: [f64; 3],
    t0_s: f64,
    t_s: f64,
) -> [f64; 3] {
    add_scaled(receiver0_m, velocity_m_s, t_s - t0_s)
}

fn pseudorange_inputs(
    source: &LinearSource,
    receiver0_m: [f64; 3],
    receiver_velocity_m_s: [f64; 3],
    t0_s: f64,
    t_s: f64,
) -> SolveInputs {
    let receiver_m = receiver_position_at(receiver0_m, receiver_velocity_m_s, t0_s, t_s);
    let observations = source
        .sats
        .iter()
        .map(|sat| {
            let predicted = predict(source, sat.id, receiver_m, t_s, PredictOptions::default())
                .expect("synthetic range prediction");
            Observation {
                satellite_id: sat.id,
                pseudorange_m: predicted.geometric_range_m,
            }
        })
        .collect();
    SolveInputs {
        observations,
        t_rx_j2000_s: t_s,
        t_rx_second_of_day_s: t_s.rem_euclid(86_400.0),
        day_of_year: 100.0,
        initial_guess: [
            receiver_m[0] + 40.0,
            receiver_m[1] - 30.0,
            receiver_m[2] + 20.0,
            0.0,
        ],
        corrections: Corrections::NONE,
        klobuchar: KlobucharCoeffs {
            alpha: [0.0; 4],
            beta: [0.0; 4],
        },
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: Default::default(),
        met: SurfaceMet::default(),
        robust: None,
        pseudorange_code: sidereon_core::positioning::PseudorangeCode::SingleFrequency,
        qzss_clock: sidereon_core::positioning::QzssClock::Gps,
        troposphere_model: sidereon_core::positioning::TroposphereModel::Rtklib,
    }
}

fn doppler_observations(
    source: &LinearSource,
    receiver0_m: [f64; 3],
    receiver_velocity_m_s: [f64; 3],
    t0_s: f64,
    clock_drift_s_s: f64,
) -> Vec<DopplerObservation> {
    source
        .sats
        .iter()
        .map(|sat| {
            let predicted = predict(source, sat.id, receiver0_m, t0_s, PredictOptions::default())
                .expect("synthetic Doppler prediction");
            let range_rate_m_s = predicted.range_rate_m_s
                - dot3(predicted.los_unit, receiver_velocity_m_s)
                + C_M_S * clock_drift_s_s;
            DopplerObservation {
                satellite_id: sat.id,
                doppler_hz: range_rate_to_doppler(range_rate_m_s, F_L1_HZ)
                    .expect("range-rate to Doppler"),
                carrier_hz: F_L1_HZ,
                sat_clock_drift_s_s: 0.0,
            }
        })
        .collect()
}

fn synthetic_rinex_obs_epoch(
    source: &LinearSource,
    receiver0_m: [f64; 3],
    receiver_velocity_m_s: [f64; 3],
    t0_s: f64,
    clock_drift_s_s: f64,
) -> String {
    let mut text = String::new();
    text.push_str("3.04 OBSERVATION DATA M RINEX VERSION / TYPE\n");
    text.push_str(&obs_header_line("TEST", "MARKER NAME"));
    text.push_str(&obs_header_line(
        "PGM                 RUN                 DATE",
        "PGM / RUN BY / DATE",
    ));
    text.push_str(&obs_header_line(
        "OBS                 AGENCY",
        "OBSERVER / AGENCY",
    ));
    text.push_str(&obs_header_line(
        "REC                 TYPE                VERS",
        "REC # / TYPE / VERS",
    ));
    text.push_str(&obs_header_line("ANT                 TYPE", "ANT # / TYPE"));
    text.push_str(&obs_header_line(
        "  6378137.0000        0.0000        0.0000",
        "APPROX POSITION XYZ",
    ));
    text.push_str(&obs_header_line(
        "        0.0000        0.0000        0.0000",
        "ANTENNA: DELTA H/E/N",
    ));
    text.push_str("G 2 C1C D1C SYS / # / OBS TYPES\n");
    text.push_str(&obs_header_line(
        "  2020     1     1     0     0    0.0000000     GPS",
        "TIME OF FIRST OBS",
    ));
    text.push_str(&obs_header_line("", "END OF HEADER"));
    text.push_str(&format!(
        "> 2020 01 01 00 00  0.0000000  0{:3}\n",
        source.sats.len()
    ));

    for sat in &source.sats {
        let predicted = predict(source, sat.id, receiver0_m, t0_s, PredictOptions::default())
            .expect("synthetic RINEX prediction");
        let range_rate_m_s = predicted.range_rate_m_s
            - dot3(predicted.los_unit, receiver_velocity_m_s)
            + C_M_S * clock_drift_s_s;
        let doppler_hz =
            range_rate_to_doppler(range_rate_m_s, F_L1_HZ).expect("range-rate to Doppler");
        text.push_str(&format!(
            "{:<3}{:14.3}  {:14.3}  \n",
            sat.id, predicted.geometric_range_m, doppler_hz
        ));
    }

    text
}

fn parsed_l1_rows(obs: &RinexObs) -> (Vec<Observation>, Vec<DopplerObservation>) {
    let codes = obs.obs_codes(GnssSystem::Gps).expect("GPS code table");
    let c1c = codes.iter().position(|code| code == "C1C").expect("C1C");
    let d1c = codes.iter().position(|code| code == "D1C").expect("D1C");
    let epoch = &obs.epochs()[0];
    let mut ranges = Vec::new();
    let mut doppler = Vec::new();
    for (sat, values) in &epoch.sats {
        ranges.push(Observation {
            satellite_id: *sat,
            pseudorange_m: values[c1c].value.expect("C1C value"),
        });
        doppler.push(DopplerObservation {
            satellite_id: *sat,
            doppler_hz: values[d1c].value.expect("D1C value"),
            carrier_hz: F_L1_HZ,
            sat_clock_drift_s_s: 0.0,
        });
    }
    (ranges, doppler)
}

#[cfg(sidereon_repo_tests)]
fn fixture_text(parts: &[&str]) -> String {
    let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for part in parts {
        path.push(part);
    }
    std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read fixture {path:?}: {err}"))
}

#[cfg(sidereon_repo_tests)]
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

#[cfg(sidereon_repo_tests)]
fn j2000_seconds(epoch: ObsEpochTime) -> f64 {
    let split = civil_to_julian_split(epoch);
    j2000_seconds_from_split(split.jd_whole, split.fraction).expect("valid split Julian date")
}

#[cfg(sidereon_repo_tests)]
fn second_of_day(epoch: ObsEpochTime) -> f64 {
    f64::from(epoch.hour) * SECONDS_PER_HOUR
        + f64::from(epoch.minute) * SECONDS_PER_MINUTE
        + epoch.second
}

#[cfg(sidereon_repo_tests)]
fn esbc_epoch_rows(
    obs: &RinexObs,
    epoch: &ObsEpoch,
) -> (Vec<Observation>, Vec<DopplerObservation>) {
    let filter = ObservationFilter::from_entries([(
        GnssSystem::Gps,
        vec!["C1C".to_string(), "D1C".to_string()],
    )]);
    let values = observation_values(obs, epoch, &filter).expect("observation values");
    let mut ranges = Vec::new();
    let mut doppler = Vec::new();
    for (sat, rows) in values {
        if sat.system != GnssSystem::Gps {
            continue;
        }
        if let Some(pseudorange_m) = rows
            .iter()
            .find(|row| row.code == "C1C")
            .and_then(|row| row.value)
        {
            ranges.push(Observation {
                satellite_id: sat,
                pseudorange_m,
            });
        }
        if let Some(doppler_hz) = rows
            .iter()
            .find(|row| row.code == "D1C")
            .and_then(|row| row.value)
        {
            doppler.push(DopplerObservation {
                satellite_id: sat,
                doppler_hz,
                carrier_hz: F_L1_HZ,
                sat_clock_drift_s_s: 0.0,
            });
        }
    }
    (ranges, doppler)
}

#[cfg(sidereon_repo_tests)]
fn esbc_solve_inputs(obs: &RinexObs, epoch: &ObsEpoch) -> SolveInputs {
    let (observations, _) = esbc_epoch_rows(obs, epoch);
    assert!(
        observations.len() >= 5,
        "need a redundant GPS set, got {}",
        observations.len()
    );
    let approx = obs.header().approx_position_m.expect("APPROX POSITION XYZ");
    let time = epoch.epoch.expect("fixture epochs carry a time");
    let sod = second_of_day(time);
    SolveInputs {
        observations,
        t_rx_j2000_s: j2000_seconds(time),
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
        glonass_channels: Default::default(),
        met: SurfaceMet::default(),
        robust: None,
        pseudorange_code: sidereon_core::positioning::PseudorangeCode::SingleFrequency,
        qzss_clock: sidereon_core::positioning::QzssClock::Gps,
        troposphere_model: sidereon_core::positioning::TroposphereModel::Rtklib,
    }
}

#[test]
fn spp_doppler_velocity_matches_finite_difference_position_oracle() {
    let (source, receiver0_m, receiver_velocity_m_s, t0_s) = synthetic_case();
    let half_dt_s = 20.0;
    let before = pseudorange_inputs(
        &source,
        receiver0_m,
        receiver_velocity_m_s,
        t0_s,
        t0_s - half_dt_s,
    );
    let after = pseudorange_inputs(
        &source,
        receiver0_m,
        receiver_velocity_m_s,
        t0_s,
        t0_s + half_dt_s,
    );
    let before_solution = solve(&source, &before, false).expect("solve before epoch");
    let after_solution = solve(&source, &after, false).expect("solve after epoch");
    let before_pos = before_solution.position.as_array();
    let after_pos = after_solution.position.as_array();
    let finite_difference_m_s = [
        (after_pos[0] - before_pos[0]) / (2.0 * half_dt_s),
        (after_pos[1] - before_pos[1]) / (2.0 * half_dt_s),
        (after_pos[2] - before_pos[2]) / (2.0 * half_dt_s),
    ];

    let clock_drift_s_s = 2.0e-9;
    let doppler = doppler_observations(
        &source,
        receiver0_m,
        receiver_velocity_m_s,
        t0_s,
        clock_drift_s_s,
    );
    let velocity = solve_doppler_velocity(
        &source,
        &DopplerVelocityInputs {
            observations: doppler.clone(),
            receiver_ecef_m: receiver0_m,
            t_rx_j2000_s: t0_s,
            light_time: true,
            sagnac: true,
        },
    )
    .expect("solve Doppler velocity");

    // Regression lock. RTKLIB estvel requires satellites placed by pseudoranges.
    assert_eq!(
        velocity.velocity_m_s.map(f64::to_bits),
        [0x401fffffffffff00, 0xc008000000000020, 0x3fffffffffffff00]
    );
    assert_eq!(velocity.clock_drift_s_s.to_bits(), 0x3e212e0be826d208);
    let error_m_s = norm3([
        velocity.velocity_m_s[0] - finite_difference_m_s[0],
        velocity.velocity_m_s[1] - finite_difference_m_s[1],
        velocity.velocity_m_s[2] - finite_difference_m_s[2],
    ]);
    assert!(error_m_s < 0.10, "velocity error {error_m_s}");
    assert!((velocity.clock_drift_s_s - clock_drift_s_s).abs() < 1.0e-12);
    assert!(velocity
        .state_covariance
        .iter()
        .flatten()
        .all(|value| value.is_finite()));
    for idx in 0..4 {
        assert!(velocity.state_covariance[idx][idx] > 0.0);
    }
}

fn synthetic_rinex_inputs() -> (LinearSource, SolveInputs, Vec<DopplerObservation>, [f64; 3]) {
    let (source, receiver0_m, receiver_velocity_m_s, t0_s) = synthetic_case();
    let clock_drift_s_s = -1.5e-9;
    let rinex_text = synthetic_rinex_obs_epoch(
        &source,
        receiver0_m,
        receiver_velocity_m_s,
        t0_s,
        clock_drift_s_s,
    );
    let obs = RinexObs::parse(&rinex_text).expect("strict parse synthetic RINEX OBS");
    assert_eq!(
        obs.obs_codes(GnssSystem::Gps).expect("GPS code table"),
        ["C1C".to_string(), "D1C".to_string()]
    );
    let (ranges, doppler) = parsed_l1_rows(&obs);
    let mut inputs = pseudorange_inputs(&source, receiver0_m, receiver_velocity_m_s, t0_s, t0_s);
    inputs.observations = ranges;
    (source, inputs, doppler, receiver_velocity_m_s)
}

#[test]
fn spp_wrapper_uses_doppler_parsed_from_rinex_obs_epoch() {
    let (source, inputs, doppler, receiver_velocity_m_s) = synthetic_rinex_inputs();
    let fused = solve_with_doppler_velocity(&source, &inputs, &doppler, false)
        .expect("solve RINEX parsed Doppler epoch");
    let velocity = fused.velocity.expect("Doppler velocity solution");
    assert_eq!(fused.velocity_error, None);
    assert_eq!(
        fused.receiver.rx_clock_drift_s_s,
        Some(velocity.clock_drift_s_s)
    );

    let error_m_s = norm3([
        velocity.velocity_m_s[0] - receiver_velocity_m_s[0],
        velocity.velocity_m_s[1] - receiver_velocity_m_s[1],
        velocity.velocity_m_s[2] - receiver_velocity_m_s[2],
    ]);
    assert!(error_m_s < 0.02, "RINEX parsed velocity error {error_m_s}");
    #[cfg(sidereon_repo_tests)]
    {
        // The synthetic predictor transports the satellite. RTKLIB resdop
        // uses a different Earth rotation term, which also affects the clock.
        let reference = solve_trust_region_with_doppler_velocity(&source, &inputs, &doppler, false)
            .expect("solve at the trust-region receiver position");
        assert_estvel_bits(
            &reference.receiver,
            &reference.velocity.unwrap(),
            &estvel_fixture()["synthetic"],
            0,
        );
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn spp_estvel_skips_unknown_carriers_and_weights_l1_and_l2() {
    let (source, inputs, mut doppler, _) = synthetic_rinex_inputs();
    doppler[0].carrier_hz = 0.0;
    doppler[1].carrier_hz = sidereon_core::constants::F_L2_HZ;
    let fused =
        solve_trust_region_with_doppler_velocity(&source, &inputs, &doppler, false).unwrap();
    let velocity = fused.velocity.unwrap();
    let used: Vec<_> = doppler[1..].iter().map(|row| row.satellite_id).collect();
    assert_eq!(velocity.used_sats, used);
    assert_estvel_bits(&fused.receiver, &velocity, &estvel_fixture()["mixed"], 0);
}

#[cfg(sidereon_repo_tests)]
fn esbc_doppler_arc() -> (BroadcastEphemeris, RinexObs) {
    let nav = fixture_text(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let obs = fixture_text(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"]);
    (
        BroadcastEphemeris::from_nav(&nav).unwrap(),
        RinexObs::parse(&obs).unwrap(),
    )
}

/// RTKLIB supplies every receiver velocity and clock drift.
#[cfg(sidereon_repo_tests)]
#[test]
#[ignore = "input to generate_estvel.sh"]
fn estvel_reference_inputs() {
    use sidereon_core::observables::pseudorange_transmit_velocity_m_s;
    use std::io::Write;
    let (mut store, obs) = esbc_doppler_arc();
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let mut out = std::fs::File::create(std::env::var_os("ESTVEL_INPUTS").unwrap()).unwrap();
    for epoch in obs.epochs() {
        let inputs = esbc_solve_inputs(&obs, epoch);
        let [x, y, z] = solve_with_solver(
            &store,
            &inputs,
            false,
            SolverRecipe::ScipyHostLapackReference,
        )
        .unwrap()
        .position
        .as_array();
        writeln!(out, "{x} {y} {z}").unwrap();
    }

    let (source, inputs, doppler, _) = synthetic_rinex_inputs();
    let fix = solve_with_solver(
        &source,
        &inputs,
        false,
        SolverRecipe::ScipyHostLapackReference,
    )
    .unwrap();
    assert_eq!(fix.used_sats.len(), doppler.len());
    writeln!(out, "{}", doppler.len()).unwrap();
    for (code, d) in inputs.observations.iter().zip(doppler) {
        let sat = d.satellite_id;
        assert_eq!(code.satellite_id, sat);
        let rx = inputs.t_rx_j2000_s;
        let tx = rx - code.pseudorange_m / C_M_S;
        let [x, y, z] = source.state(sat, tx).unwrap();
        let [u, v, w] = pseudorange_transmit_velocity_m_s(&source, sat, rx, tx).unwrap();
        writeln!(out, "{} {} {x} {y} {z} {u} {v} {w}", sat.prn, d.doppler_hz).unwrap();
    }
    let [x, y, z] = fix.position.as_array();
    writeln!(out, "{x} {y} {z}").unwrap();
}

#[cfg(sidereon_repo_tests)]
fn estvel_fixture() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures-generators/rtklib_spp_oracle/estvel.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[cfg(sidereon_repo_tests)]
fn bits(field: &serde_json::Value) -> u64 {
    u64::from_str_radix(field.as_str().unwrap(), 16).unwrap()
}

#[cfg(sidereon_repo_tests)]
fn assert_estvel_bits(
    receiver: &sidereon_core::positioning::ReceiverSolution,
    velocity: &sidereon_core::velocity::VelocitySolution,
    expected: &serde_json::Value,
    index: usize,
) {
    let vector = |field: &str| std::array::from_fn(|i| bits(&expected[field][i]));
    assert_eq!(
        receiver.position.as_array().map(f64::to_bits),
        vector("position_m"),
        "receiver input at epoch {index}"
    );
    assert_eq!(
        velocity.velocity_m_s.map(f64::to_bits),
        vector("velocity_m_s"),
        "velocity at epoch {index}"
    );
    let drift = bits(&expected["drift_s_s"]);
    assert_eq!(velocity.clock_drift_s_s.to_bits(), drift, "epoch {index}");
    assert_eq!(receiver.rx_clock_drift_s_s.map(f64::to_bits), Some(drift));
}

#[cfg(sidereon_repo_tests)]
#[test]
fn spp_doppler_matches_rtklib_estvel_at_the_spp_position() {
    use sha2::{Digest, Sha256};

    let fixture = estvel_fixture();
    assert_eq!(
        fixture["rtklib"],
        "rtklibexplorer/RTKLIB demo5 75a2e56275485b21a67bd35bc94bbeb8936e1a74"
    );
    for (name, digest) in fixture["sha256"].as_object().unwrap() {
        assert_eq!(
            *digest,
            format!("{:x}", Sha256::digest(fixture_text(&[name])))
        );
    }
    let (mut store, obs) = esbc_doppler_arc();
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let epochs = fixture["epochs"].as_array().unwrap();
    assert_eq!(epochs.len(), 120);
    assert_eq!(obs.epochs().len(), epochs.len());
    for (index, (epoch, case)) in obs.epochs().iter().zip(epochs).enumerate() {
        let inputs = esbc_solve_inputs(&obs, epoch);
        let (_, mut doppler) = esbc_epoch_rows(&obs, epoch);
        let satellites = &case["satellites"];
        for row in &mut doppler {
            let sat = &satellites[row.satellite_id.to_string()];
            row.sat_clock_drift_s_s = f64::from_bits(bits(&sat["drift_s_s"]));
        }
        let used: Vec<GnssSatelliteId> = satellites
            .as_object()
            .unwrap()
            .iter()
            .filter(|(_, row)| row["used"] == true && bits(&row["doppler_hz"]) != 0)
            .map(|(id, _)| id.parse().unwrap())
            .collect();
        for (field, actual) in [
            (
                "estpos_spp",
                solve_with_doppler_velocity_with_options(
                    &store,
                    &inputs,
                    &doppler,
                    false,
                    DopplerVelocityOptions::default()
                        .with_earth_rotation(DopplerEarthRotation::RtklibResdop),
                )
                .unwrap(),
            ),
            (
                "spp",
                solve_trust_region_with_doppler_velocity(&store, &inputs, &doppler, false).unwrap(),
            ),
        ] {
            assert_eq!(actual.velocity_error, None, "{field} epoch {index}");
            let velocity = actual.velocity.unwrap();
            assert_estvel_bits(&actual.receiver, &velocity, &case[field], index);
            assert_eq!(velocity.used_sats, used, "{field} epoch {index}");
        }
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn spp_wrapper_solves_real_rinex_obs_nav_doppler_against_position_difference() {
    let nav_text = fixture_text(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]);
    let store = BroadcastEphemeris::from_nav(&nav_text).expect("parse ESBC broadcast NAV");
    let obs_text = fixture_text(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"]);
    let obs = RinexObs::parse(&obs_text).expect("parse ESBC OBS");
    assert!(
        obs.epochs().len() >= 2,
        "ESBC trim must carry two epochs for the finite difference"
    );
    let first = &obs.epochs()[0];
    let second = &obs.epochs()[1];
    let first_inputs = esbc_solve_inputs(&obs, first);
    let second_inputs = esbc_solve_inputs(&obs, second);
    let (_, doppler) = esbc_epoch_rows(&obs, first);
    assert!(
        doppler.len() >= 4,
        "need at least four real D1C rows, got {}",
        doppler.len()
    );

    let first_position = solve(&store, &first_inputs, false).expect("solve first SPP epoch");
    let second_position = solve(&store, &second_inputs, false).expect("solve second SPP epoch");
    let dt_s = second_inputs.t_rx_j2000_s - first_inputs.t_rx_j2000_s;
    assert!(dt_s > 0.0, "epochs must be increasing");
    let p0 = first_position.position.as_array();
    let p1 = second_position.position.as_array();
    let finite_difference_m_s = [
        (p1[0] - p0[0]) / dt_s,
        (p1[1] - p0[1]) / dt_s,
        (p1[2] - p0[2]) / dt_s,
    ];

    let fused = solve_with_doppler_velocity(&store, &first_inputs, &doppler, false)
        .expect("solve public SPP wrapper from real OBS plus NAV");
    let velocity = fused.velocity.expect("real Doppler velocity solution");
    assert_eq!(fused.velocity_error, None);
    assert_eq!(
        fused.receiver.rx_clock_drift_s_s,
        Some(velocity.clock_drift_s_s)
    );
    let error_m_s = norm3([
        velocity.velocity_m_s[0] - finite_difference_m_s[0],
        velocity.velocity_m_s[1] - finite_difference_m_s[1],
        velocity.velocity_m_s[2] - finite_difference_m_s[2],
    ]);
    assert!(
        error_m_s < 0.75,
        "real OBS/NAV wrapper velocity differs from SPP position difference by {error_m_s} m/s"
    );
}

#[test]
fn estvel_sbas_uses_source_velocity_at_the_end_of_coverage() {
    use sidereon_core::sbas::{
        sbas_prn_to_sat, IssueAwareBroadcast, SbasCorrectedEphemeris, SbasCorrectionStore,
    };

    struct Limited(LinearSource);
    impl EphemerisSource for Limited {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t: f64,
        ) -> Option<([f64; 3], f64)> {
            (t <= self.0.t0_s - 0.076).then_some((self.0.state(sat, t)?, 0.0))
        }
    }
    impl IssueAwareBroadcast for Limited {
        fn state_by_iode_at(&self, _: GnssSatelliteId, _: u8, _: f64) -> Option<([f64; 3], f64)> {
            None
        }

        fn broadcast_velocity_at(&self, sat: GnssSatelliteId, t: f64) -> Option<[f64; 3]> {
            self.position_clock_at_j2000_s(sat, t)?;
            Some(self.0.sats.iter().find(|s| s.id == sat)?.velocity_m_s)
        }
    }

    let (source, inputs, doppler, _) = synthetic_rinex_inputs();
    let broadcast = Limited(source);
    let corrections = SbasCorrectionStore::new();
    let sbas = SbasCorrectedEphemeris::new(&broadcast, &corrections, sbas_prn_to_sat(120).unwrap());
    let fix = solve_with_doppler_velocity(&sbas, &inputs, &doppler, false).unwrap();
    assert_eq!(fix.velocity_error, None);
    assert_eq!(fix.velocity.unwrap().used_sats, fix.receiver.used_sats);
}

#[test]
fn estvel_sbas_uses_the_scalar_sampling_interval() {
    use sidereon_core::astro::time::ExactEpoch;
    use sidereon_core::sbas::{
        sbas_prn_to_sat, IssueAwareBroadcast, SbasCorrectedEphemeris, SbasCorrectionStore,
    };

    // Positions only, within 10 ms of `t0_s`.
    struct NearReference(LinearSource);

    impl EphemerisSource for NearReference {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t: f64,
        ) -> Option<([f64; 3], f64)> {
            if (t - self.0.t0_s).abs() > 0.01 {
                return None;
            }
            self.0.position_clock_at_j2000_s(sat, t)
        }
    }

    impl IssueAwareBroadcast for NearReference {
        fn state_by_iode_at(&self, _: GnssSatelliteId, _: u8, _: f64) -> Option<([f64; 3], f64)> {
            None
        }
    }

    let t = 836_222_400.0;
    let epoch = ExactEpoch::from_binary_j2000_seconds(t).unwrap();
    let sat = gps(1);
    let velocity = [4000.0_f64, 0.0, 0.0];
    let broadcast = NearReference(LinearSource {
        t0_s: t,
        sats: vec![SatState {
            id: sat,
            position0_m: [20_000_000.0, 0.0, 0.0],
            velocity_m_s: velocity,
        }],
    });
    let corrections = SbasCorrectionStore::new();
    let sbas = SbasCorrectedEphemeris::new(&broadcast, &corrections, sbas_prn_to_sat(120).unwrap());
    // Regression lock. The source has no samples at t ± 0.5 s, so only the
    // 1 ms step can answer. Stepped by 1 ms and rounded to binary64, the
    // later scalar epoch is 8389·2⁻²³ s after t, since the spacing at 8.36e8 s
    // is 2⁻²³ s and 0.001 s is 8388.608 of those. The displacement
    // 4000·8389·2⁻²³ m = 1048625·2⁻¹⁸ m is exact at 2·10⁷ m, whose spacing is
    // 2⁻²⁸ m, so dividing by the actual interval gives exactly 4000 m/s. A
    // flat 0.001 s divisor would give about 4000.18692 m/s.
    assert_eq!(
        sbas.velocity_selected_at_epoch_query(sat, &epoch, t)
            .unwrap()
            .map(f64::to_bits),
        velocity.map(f64::to_bits)
    );
}

#[test]
fn estvel_sbas_uses_centered_difference_on_half_second_grid() {
    use sidereon_core::astro::time::ExactEpoch;
    use sidereon_core::sbas::{
        sbas_prn_to_sat, IssueAwareBroadcast, SbasCorrectedEphemeris, SbasCorrectionStore,
    };

    struct HalfSecondGrid(LinearSource);

    impl EphemerisSource for HalfSecondGrid {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t: f64,
        ) -> Option<([f64; 3], f64)> {
            if (t - self.0.t0_s) % 0.5 != 0.0 {
                return None;
            }
            self.0.position_clock_at_j2000_s(sat, t)
        }
    }

    impl IssueAwareBroadcast for HalfSecondGrid {
        fn state_by_iode_at(&self, _: GnssSatelliteId, _: u8, _: f64) -> Option<([f64; 3], f64)> {
            None
        }
    }

    let t = 836_222_400.0;
    let epoch = ExactEpoch::from_binary_j2000_seconds(t).unwrap();
    let sat = gps(1);
    let velocity = [4000.0_f64, 0.0, 0.0];
    let broadcast = HalfSecondGrid(LinearSource {
        t0_s: t,
        sats: vec![SatState {
            id: sat,
            position0_m: [20_000_000.0, 0.0, 0.0],
            velocity_m_s: velocity,
        }],
    });
    let corrections = SbasCorrectionStore::new();
    let sbas = SbasCorrectedEphemeris::new(&broadcast, &corrections, sbas_prn_to_sat(120).unwrap());
    // Regression lock. The grid has a displacement of exactly 4000 m over 1 s.
    assert_eq!(
        sbas.velocity_selected_at_epoch_query(sat, &epoch, t + 0.07)
            .unwrap()
            .map(f64::to_bits),
        velocity.map(f64::to_bits)
    );
}

#[test]
fn estvel_sbas_keeps_zero_velocity_from_identical_millisecond_samples() {
    use sidereon_core::astro::time::ExactEpoch;
    use sidereon_core::sbas::{sbas_prn_to_sat, SbasCorrectedEphemeris, SbasCorrectionStore};

    let t = 836_222_400.0;
    let epoch = ExactEpoch::from_binary_j2000_seconds(t).unwrap();
    let sat = gps(1);
    let broadcast = LinearSource {
        t0_s: t,
        sats: vec![SatState {
            id: sat,
            position0_m: [20_000_000.0, 0.0, 0.0],
            velocity_m_s: [1.0 / 1_048_576.0, 0.0, 0.0],
        }],
    };
    let corrections = SbasCorrectionStore::new();
    let sbas = SbasCorrectedEphemeris::new(&broadcast, &corrections, sbas_prn_to_sat(120).unwrap());
    // Regression lock. The 1 ms displacement is below half an ulp of the
    // position, so both samples have identical bits and RTKLIB's difference is zero.
    assert_eq!(
        sbas.velocity_selected_at_epoch_query(sat, &epoch, t + 0.07)
            .unwrap()
            .map(f64::to_bits),
        [0; 3]
    );
}

#[test]
fn estvel_rejects_three_distinct_directions() {
    let (mut source, receiver, velocity, t) = synthetic_case();
    for sat in &mut source.sats {
        sat.velocity_m_s = [1e-8, 0.0, 0.0];
    }
    source.sats[3].position0_m = source.sats[0].position0_m;
    let inputs = pseudorange_inputs(&source, receiver, velocity, t, t);
    let doppler = (1..=4)
        .map(|prn| DopplerObservation {
            satellite_id: gps(prn),
            doppler_hz: 1e-8,
            carrier_hz: F_L1_HZ,
            sat_clock_drift_s_s: 0.0,
        })
        .collect::<Vec<_>>();
    let fix = solve_with_doppler_velocity(&source, &inputs, &doppler, false).unwrap();
    assert_eq!(fix.velocity_error, Some(VelocityError::SingularGeometry));
    assert_eq!(fix.velocity, None);
    assert_eq!(fix.receiver.rx_clock_drift_s_s, None);
}

#[test]
fn estvel_rejects_coplanar_unit_directions() {
    use sidereon_core::constants::OMEGA_E_DOT_RAD_S;

    let (mut source, receiver, velocity, t) = synthetic_case();
    let offsets = [
        [20.0, 12.0, 0.0],
        [16.0, -14.0, 0.0],
        [13.0, 16.0, 0.0],
        [19.0, -8.0, 0.0],
        [12.0, 7.0, 15.0],
        [13.0, -6.0, -14.0],
    ];
    for (sat, offset) in source.sats.iter_mut().zip(offsets) {
        sat.position0_m = add_scaled(receiver, offset, 1e6);
        sat.velocity_m_s = [1e-8, 0.0, 0.0];
    }
    let mut inputs = pseudorange_inputs(&source, receiver, velocity, t, t);
    inputs.initial_guess = [receiver[0], receiver[1], receiver[2], 0.0];
    for (obs, sat) in inputs.observations.iter_mut().zip(&source.sats) {
        let [x, y, z] = std::array::from_fn(|i| sat.position0_m[i] - receiver[i]);
        obs.pseudorange_m = (z * z + y * y + x * x).sqrt()
            + OMEGA_E_DOT_RAD_S
                * (sat.position0_m[0] * receiver[1] - sat.position0_m[1] * receiver[0])
                / C_M_S;
    }
    let doppler: Vec<_> = source.sats[..4]
        .iter()
        .map(|sat| DopplerObservation {
            satellite_id: sat.id,
            doppler_hz: 1e-8,
            carrier_hz: F_L1_HZ,
            sat_clock_drift_s_s: 0.0,
        })
        .collect();

    let fix = solve_with_doppler_velocity(&source, &inputs, &doppler, false).unwrap();
    assert_eq!(fix.receiver.position.as_array(), receiver);
    assert_eq!(fix.receiver.used_sats.len(), offsets.len());
    assert_eq!(fix.velocity_error, Some(VelocityError::SingularGeometry));
    assert_eq!(fix.velocity, None);
    assert_eq!(fix.receiver.rx_clock_drift_s_s, None);
}

#[cfg(sidereon_repo_tests)]
#[test]
fn spp_estvel_iteration_limit_is_out_of_range() {
    let (source, inputs, mut doppler, _) = synthetic_rinex_inputs();
    doppler[0].doppler_hz = 1e10;
    let fix = solve_trust_region_with_doppler_velocity(&source, &inputs, &doppler, false).unwrap();
    assert_eq!(
        fix.velocity_error,
        Some(VelocityError::InvalidInput {
            field: "velocity solution",
            reason: "out of range",
        })
    );
    assert_eq!(fix.velocity, None);
    assert_eq!(fix.receiver.rx_clock_drift_s_s, None);
}

#[cfg(sidereon_repo_tests)]
#[test]
fn spp_estvel_covariance_includes_rotation_feedback() {
    let (source, inputs, mut doppler, _) = synthetic_rinex_inputs();
    let solve = |rows: &[_]| {
        solve_trust_region_with_doppler_velocity(&source, &inputs, rows, false)
            .unwrap()
            .velocity
            .unwrap()
    };
    // Regression locks for the unit-variance covariance and an independent
    // sensitivity check. RTKLIB does not publish this covariance.
    for (count, expected, sensitivity) in [
        (4, 3.1829474016025676_f64, 3.1829474016023678_f64),
        (6, 1.1645521699068266_f64, 1.1645521699068186_f64),
    ] {
        if count == 6 {
            doppler[1].carrier_hz = sidereon_core::constants::F_L2_HZ;
        }
        let rows = &mut doppler[..count];
        let solution = solve(rows);
        // A satellite drift of 1/c adds a unit range rate. The half
        // difference isolates one column of the response to observation noise.
        let mut variance = 0.0;
        for i in 0..count {
            rows[i].sat_clock_drift_s_s = 1.0 / C_M_S;
            let plus = solve(rows);
            rows[i].sat_clock_drift_s_s = -1.0 / C_M_S;
            let minus = solve(rows);
            rows[i].sat_clock_drift_s_s = 0.0;
            #[allow(clippy::disallowed_methods)] // literal exponent
            {
                variance += ((plus.velocity_m_s[1] - minus.velocity_m_s[1]) * 0.5).powi(2);
            }
        }
        assert_eq!(variance.to_bits(), sensitivity.to_bits());
        assert_eq!(
            solution.state_covariance[1][1].to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn spp_doppler_with_options_matches_default_and_flips_covariance_feedback() {
    let (source, receiver0_m, receiver_velocity_m_s, t0_s) = synthetic_case();
    let inputs = pseudorange_inputs(&source, receiver0_m, receiver_velocity_m_s, t0_s, t0_s);
    let mut doppler =
        doppler_observations(&source, receiver0_m, receiver_velocity_m_s, t0_s, 2.0e-9);

    let default_fix =
        solve_with_doppler_velocity(&source, &inputs, &doppler, false).expect("default solve");
    let explicit_default = solve_with_doppler_velocity_with_options(
        &source,
        &inputs,
        &doppler,
        false,
        DopplerVelocityOptions::default(),
    )
    .expect("explicit default solve");
    let v_def = default_fix.velocity.expect("default velocity");
    let v_exp = explicit_default.velocity.expect("explicit velocity");
    assert_eq!(
        v_def.velocity_m_s.map(f64::to_bits),
        v_exp.velocity_m_s.map(f64::to_bits)
    );
    assert_eq!(
        v_def.clock_drift_s_s.to_bits(),
        v_exp.clock_drift_s_s.to_bits()
    );
    assert_eq!(
        v_def.state_covariance.map(|row| row.map(f64::to_bits)),
        v_exp.state_covariance.map(|row| row.map(f64::to_bits))
    );

    let range_deriv_opts = DopplerVelocityOptions::default()
        .with_earth_rotation(DopplerEarthRotation::RangeDerivative);
    let corrected = solve_with_doppler_velocity_with_options(
        &source,
        &inputs,
        &doppler,
        false,
        range_deriv_opts,
    )
    .expect("range derivative solve")
    .velocity
    .expect("range derivative velocity");

    // Finite-difference sensitivity check on the RangeDerivative covariance.
    let mut diag_variance = [0.0; 3];
    for i in 0..doppler.len() {
        let orig = doppler[i].sat_clock_drift_s_s;
        doppler[i].sat_clock_drift_s_s = orig + 1.0 / C_M_S;
        let plus = solve_with_doppler_velocity_with_options(
            &source,
            &inputs,
            &doppler,
            false,
            range_deriv_opts,
        )
        .unwrap()
        .velocity
        .unwrap();
        doppler[i].sat_clock_drift_s_s = orig - 1.0 / C_M_S;
        let minus = solve_with_doppler_velocity_with_options(
            &source,
            &inputs,
            &doppler,
            false,
            range_deriv_opts,
        )
        .unwrap()
        .velocity
        .unwrap();
        doppler[i].sat_clock_drift_s_s = orig;
        for k in 0..3 {
            let d = (plus.velocity_m_s[k] - minus.velocity_m_s[k]) * 0.5;
            diag_variance[k] += d * d;
        }
    }
    for k in 0..3 {
        assert!(
            (corrected.state_covariance[k][k] - diag_variance[k]).abs() < 1.0e-10,
            "axis {k}: analytical {}, fd {}",
            corrected.state_covariance[k][k],
            diag_variance[k]
        );
    }
}

/// The Doppler shifts of rows formed as the numerical time derivative of the range that
/// the pseudorange model states, `|s - r| + (omega / c) (s_x r_y - s_y r_x)`, with the
/// satellite and the receiver both moving. The default model recovers the receiver's
/// velocity from them, RTKLIB's sign does not.
#[test]
fn default_doppler_model_recovers_the_velocity_of_a_differentiated_range() {
    let (source, receiver0_m, velocity_m_s, t0_s) = synthetic_case();
    let inputs = pseudorange_inputs(&source, receiver0_m, velocity_m_s, t0_s, t0_s);
    let omega_over_c = 7.292_115_146_7e-5 / C_M_S;
    // The model takes the satellite at its transmission epoch and the rates there.
    let rows: Vec<DopplerObservation> = source
        .sats
        .iter()
        .zip(&inputs.observations)
        .map(|(sat, code)| {
            let t_tx = t0_s - code.pseudorange_m / C_M_S;
            let at_tx = add_scaled(sat.position0_m, sat.velocity_m_s, t_tx - t0_s);
            let range = |dt: f64| {
                let s = add_scaled(at_tx, sat.velocity_m_s, dt);
                let r = add_scaled(receiver0_m, velocity_m_s, dt);
                let d = add_scaled(s, r, -1.0);
                (
                    dot3(d, d).sqrt(),
                    omega_over_c * (s[0] * r[1] - s[1] * r[0]),
                )
            };
            // The Sagnac term is differenced apart from the 23000 km distance, whose
            // rounding would hide it.
            let (h, (ahead, behind)) = (1.0, (range(1.0), range(-1.0)));
            let rate = ((ahead.0 - behind.0) + (ahead.1 - behind.1)) / (2.0 * h);
            DopplerObservation {
                satellite_id: sat.id,
                doppler_hz: range_rate_to_doppler(rate, F_L1_HZ).expect("Doppler"),
                carrier_hz: F_L1_HZ,
                sat_clock_drift_s_s: 0.0,
            }
        })
        .collect();
    let error = |options| {
        let fix = solve_with_doppler_velocity_with_options(&source, &inputs, &rows, false, options)
            .expect("solve");
        let v = fix.velocity.expect("velocity").velocity_m_s;
        let d = add_scaled(v, velocity_m_s, -1.0);
        dot3(d, d).sqrt()
    };
    let default = error(DopplerVelocityOptions::default());
    let rtklib = error(
        DopplerVelocityOptions::default().with_earth_rotation(DopplerEarthRotation::RtklibResdop),
    );
    // Rows are stored in Hz as binary32, one part in 1.7e7 of at most 1700 Hz, so
    // 2e-5 m/s a row before the geometry amplifies it.
    assert!(default < 2.0e-4, "default {default} m/s");
    assert!(
        rtklib > 5.0 * default,
        "RTKLIB {rtklib} m/s, default {default} m/s"
    );
}

#[test]
fn zero_doppler_and_stationary_satellite_leave_only_the_position() {
    let (mut source, receiver, velocity, t) = synthetic_case();
    source.sats[0].velocity_m_s = [0.0; 3];
    let inputs = pseudorange_inputs(&source, receiver, velocity, t, t);
    let mut doppler = doppler_observations(&source, receiver, velocity, t, 2.0e-9);
    doppler[1].doppler_hz = 0.0;
    let result = solve_with_doppler_velocity(&source, &inputs, &doppler[..5], false).unwrap();
    assert_eq!(result.receiver.rx_clock_drift_s_s, None);
    assert_eq!(result.velocity, None);
    assert_eq!(
        result.velocity_error,
        Some(VelocityError::TooFewSatellites {
            used: 3,
            required: 4
        })
    );
}

#[test]
fn receiver_solution_carries_optional_clock_drift_from_doppler_rows() {
    let (source, receiver0_m, receiver_velocity_m_s, t0_s) = synthetic_case();
    let inputs = pseudorange_inputs(&source, receiver0_m, receiver_velocity_m_s, t0_s, t0_s);
    let pseudorange_only = solve(&source, &inputs, false).expect("solve SPP");
    assert_eq!(pseudorange_only.rx_clock_drift_s_s, None);

    let drift_s_s = 2.0e-9;
    let doppler =
        doppler_observations(&source, receiver0_m, receiver_velocity_m_s, t0_s, drift_s_s);
    let fused =
        solve_with_doppler_velocity(&source, &inputs, &doppler, false).expect("solve fused epoch");
    let velocity = fused.velocity.expect("Doppler velocity solution");
    assert_eq!(fused.velocity_error, None);
    assert_eq!(
        fused.receiver.rx_clock_drift_s_s,
        Some(velocity.clock_drift_s_s)
    );
}

#[test]
fn receiver_solution_position_covariance_exposes_ecef_and_consistent_enu() {
    let (source, receiver0_m, receiver_velocity_m_s, t0_s) = synthetic_case();
    let inputs = pseudorange_inputs(&source, receiver0_m, receiver_velocity_m_s, t0_s, t0_s);
    let solution = solve(&source, &inputs, true).expect("solve SPP");
    let geodetic = solution.geodetic.expect("geodetic solution");
    let rotated = sidereon_core::dop::rotate_covariance_ecef_to_enu_m2(
        solution.position_covariance.ecef_m2,
        geodetic,
    )
    .expect("rotate covariance");
    for (row, (got_row, expected_row)) in solution
        .position_covariance
        .enu_m2
        .iter()
        .zip(rotated.iter())
        .enumerate()
    {
        for (col, (&got, &expected)) in got_row.iter().zip(expected_row.iter()).enumerate() {
            assert!(
                (got - expected).abs() <= 1.0e-9,
                "covariance[{row}][{col}] got {got} expected {expected}"
            );
        }
    }
}

fn obs_header_line(body: &str, label: &str) -> String {
    format!("{body:<60}{label}\n")
}

fn minimal_obs_text(version_line: &str, obs_types_line: &str, sat: &str) -> String {
    let mut text = String::new();
    text.push_str(version_line);
    text.push('\n');
    text.push_str(&obs_header_line("TEST", "MARKER NAME"));
    text.push_str(&obs_header_line(
        "PGM                 RUN                 DATE",
        "PGM / RUN BY / DATE",
    ));
    text.push_str(&obs_header_line(
        "OBS                 AGENCY",
        "OBSERVER / AGENCY",
    ));
    text.push_str(&obs_header_line(
        "REC                 TYPE                VERS",
        "REC # / TYPE / VERS",
    ));
    text.push_str(&obs_header_line("ANT                 TYPE", "ANT # / TYPE"));
    text.push_str(&obs_header_line(
        "  6378137.0000        0.0000        0.0000",
        "APPROX POSITION XYZ",
    ));
    text.push_str(&obs_header_line(
        "        0.0000        0.0000        0.0000",
        "ANTENNA: DELTA H/E/N",
    ));
    text.push_str(obs_types_line);
    text.push('\n');
    text.push_str(&obs_header_line(
        "  2020     1     1     0     0    0.0000000     GPS",
        "TIME OF FIRST OBS",
    ));
    text.push_str(&obs_header_line("", "END OF HEADER"));
    text.push_str("> 2020 01 01 00 00  0.0000000  0  1\n");
    text.push_str(&format!("{sat:<3}{:14.3}\n", 20_200_000.0));
    text
}

fn extended_count_obs_text() -> String {
    let codes = [
        "C1C", "L1C", "D1C", "S1C", "C2W", "L2W", "D2W", "S2W", "C5Q", "L5Q", "D5Q", "S5Q", "C1W",
    ];
    let mut text = String::new();
    text.push_str(
        "     3.04           OBSERVATION DATA    M                   RINEX VERSION / TYPE\n",
    );
    text.push_str(&obs_header_line("TEST", "MARKER NAME"));
    text.push_str(&obs_header_line(
        "PGM                 RUN                 DATE",
        "PGM / RUN BY / DATE",
    ));
    text.push_str(&obs_header_line(
        "OBS                 AGENCY",
        "OBSERVER / AGENCY",
    ));
    text.push_str(&obs_header_line(
        "REC                 TYPE                VERS",
        "REC # / TYPE / VERS",
    ));
    text.push_str(&obs_header_line("ANT                 TYPE", "ANT # / TYPE"));
    text.push_str(&obs_header_line(
        "  6378137.0000        0.0000        0.0000",
        "APPROX POSITION XYZ",
    ));
    text.push_str(&obs_header_line(
        "        0.0000        0.0000        0.0000",
        "ANTENNA: DELTA H/E/N",
    ));
    let mut obs_types = format!("G  {:>3}", codes.len());
    for code in &codes {
        obs_types.push_str(&format!(" {code:>3}"));
    }
    text.push_str(&obs_header_line(&obs_types, "SYS / # / OBS TYPES"));

    let mut scale_first = format!("G {:>4}  {:>2}", 10, codes.len());
    for code in &codes[..12] {
        scale_first.push_str(&format!(" {code:>3}"));
    }
    let mut scale_second = " ".repeat(10);
    for code in &codes[12..] {
        scale_second.push_str(&format!(" {code:>3}"));
    }
    text.push_str(&obs_header_line(&scale_first, "SYS / SCALE FACTOR"));
    text.push_str(&obs_header_line(&scale_second, "SYS / SCALE FACTOR"));

    // `3X,A1,I2,9I6`, continued as `6X,9I6`.
    let mut prn_first = "   G01".to_string();
    for value in 1..=9 {
        prn_first.push_str(&format!("{value:6}"));
    }
    let mut prn_second = " ".repeat(6);
    for value in 10..=13 {
        prn_second.push_str(&format!("{value:6}"));
    }
    text.push_str(&obs_header_line(&prn_first, "PRN / # OF OBS"));
    text.push_str(&obs_header_line(&prn_second, "PRN / # OF OBS"));
    text.push_str(&obs_header_line(
        "  2020     1     1     0     0    0.0000000     GPS",
        "TIME OF FIRST OBS",
    ));
    text.push_str(&obs_header_line("", "END OF HEADER"));
    text.push_str("> 2020 01 01 00 00  0.0000000  0  1\n");
    text.push_str(&format!("G01{:14.3}\n", 20_200_000.0));
    text
}

fn assert_strict_header_columns(text: &str) {
    let labels = [
        "RINEX VERSION / TYPE",
        "PGM / RUN BY / DATE",
        "MARKER NAME",
        "SYS / # / OBS TYPES",
        "END OF HEADER",
    ];
    for line in text.lines() {
        if line.contains("END OF HEADER") {
            assert_eq!(line.get(60..).unwrap_or("").trim(), "END OF HEADER");
            break;
        }
        if labels.iter().any(|label| line.contains(label)) {
            assert!(line.len() >= 60, "{line:?}");
            let label = line.get(60..).unwrap_or("").trim();
            assert!(labels.contains(&label), "{line:?}");
        }
    }
}

#[test]
fn repair_obs_text_outputs_strict_parseable_headers_for_trial_whitespace_cases() {
    let cases = [
        minimal_obs_text(
            "     3.04           OBSERVATION DATA    M                   RINEX VERSION / TYPE",
            "G    1 C1C                                                  SYS / # / OBS TYPES",
            "G01",
        ),
        minimal_obs_text(
            "3.04 OBSERVATION DATA M RINEX VERSION / TYPE",
            "G 1 C1C SYS / # / OBS TYPES",
            "G 1",
        ),
        minimal_obs_text(
            "     3.04           OBSERVATION DATA    M                      RINEX VERSION / TYPE",
            "G    1 C1C                                                     SYS / # / OBS TYPES",
            "G01",
        ),
    ];

    for case in cases {
        let repair = repair_obs_text(&case, &RepairOptions::default()).expect("repair OBS text");
        let output = repair
            .repaired
            .to_rinex_string()
            .expect("serialize RINEX OBS");
        assert_strict_header_columns(&output);
        RinexObs::parse(&output).expect("repaired output strict parses");
    }
}

#[test]
fn obs_writer_wraps_scale_factors_and_prn_counts_without_truncation() {
    let obs = RinexObs::parse(&extended_count_obs_text()).expect("parse extended count headers");
    assert_eq!(obs.header().scale_factors[0].codes.len(), 13);
    assert_eq!(
        obs.header()
            .prn_obs_counts
            .get(&gps(1))
            .expect("G01 counts")
            .len(),
        13
    );

    let output = obs.to_rinex_string().expect("serialize RINEX OBS");
    assert_eq!(
        output
            .lines()
            .filter(|line| line.get(60..).unwrap_or("").trim() == "SYS / SCALE FACTOR")
            .count(),
        2
    );
    assert_eq!(
        output
            .lines()
            .filter(|line| line.get(60..).unwrap_or("").trim() == "PRN / # OF OBS")
            .count(),
        2
    );
    let reparsed = RinexObs::parse(&output).expect("reparse wrapped headers");
    assert_eq!(reparsed.header().scale_factors[0].codes.len(), 13);
    assert_eq!(
        reparsed
            .header()
            .prn_obs_counts
            .get(&gps(1))
            .expect("G01 counts")
            .len(),
        13
    );
}

#[test]
fn obs_type_whitespace_fallback_handles_continuation_and_rejects_surplus() {
    let compact_continuation = minimal_obs_text(
        "3.04 OBSERVATION DATA M RINEX VERSION / TYPE",
        "G 3 C1C SYS / # / OBS TYPES\nL1C D1C SYS / # / OBS TYPES",
        "G01",
    );
    let obs = RinexObs::parse(&compact_continuation).expect("parse compact continuation");
    assert_eq!(
        obs.obs_codes(GnssSystem::Gps).expect("GPS codes"),
        ["C1C".to_string(), "L1C".to_string(), "D1C".to_string()]
    );

    let strict_surplus_line = obs_header_line("G    1 C1C D1C", "SYS / # / OBS TYPES");
    let strict_surplus = minimal_obs_text(
        "     3.04           OBSERVATION DATA    M                   RINEX VERSION / TYPE",
        strict_surplus_line.trim_end(),
        "G01",
    );
    let strict_error = RinexObs::parse(&strict_surplus).expect_err("strict surplus must fail");
    let compact_surplus = minimal_obs_text(
        "3.04 OBSERVATION DATA M RINEX VERSION / TYPE",
        "G 1 C1C D1C SYS / # / OBS TYPES",
        "G01",
    );
    let compact_error = RinexObs::parse(&compact_surplus).expect_err("compact surplus must fail");
    match (strict_error, compact_error) {
        (Error::Parse(strict), Error::Parse(compact)) => {
            assert!(strict.contains("lists more codes than declared"));
            assert!(compact.contains("lists more codes than declared"));
        }
        (strict, compact) => panic!("expected parse errors, got {strict:?} and {compact:?}"),
    }
}

#[test]
fn non_padded_satellite_ids_parse_equivalently_in_obs_and_nav() {
    let obs_padded = minimal_obs_text(
        "     3.04           OBSERVATION DATA    M                   RINEX VERSION / TYPE",
        "G    1 C1C                                                  SYS / # / OBS TYPES",
        "G01",
    );
    let obs_non_padded = minimal_obs_text(
        "     3.04           OBSERVATION DATA    M                   RINEX VERSION / TYPE",
        "G    1 C1C                                                  SYS / # / OBS TYPES",
        "G 1",
    );
    let padded = RinexObs::parse(&obs_padded).expect("parse padded OBS");
    let non_padded = RinexObs::parse(&obs_non_padded).expect("parse non-padded OBS");
    let padded_sat = padded.epochs()[0].sats.keys().next().copied();
    let non_padded_sat = non_padded.epochs()[0].sats.keys().next().copied();
    assert_eq!(padded_sat, Some(gps(1)));
    assert_eq!(non_padded_sat, padded_sat);

    #[cfg(sidereon_repo_tests)]
    {
        let nav_padded = include_str!("fixtures/nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx");
        let nav_non_padded = nav_padded.replacen("G01 ", "G 1 ", 1);
        let padded_nav = parse_nav(nav_padded).expect("parse padded NAV");
        let non_padded_nav = parse_nav(&nav_non_padded).expect("parse non-padded NAV");
        assert_eq!(padded_nav[0].satellite_id, gps(1));
        assert_eq!(non_padded_nav[0].satellite_id, padded_nav[0].satellite_id);
    }
}
