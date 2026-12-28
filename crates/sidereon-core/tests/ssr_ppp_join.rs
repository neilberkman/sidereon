use sidereon_core::astro::math::vec3::{cross3, dot3};
use sidereon_core::astro::time::model::{GnssWeekTow, JulianDateSplit, TimeScale};
use sidereon_core::astro::time::split_julian_date;
use sidereon_core::combinations::{ionosphere_free, ionosphere_free_phase_cycles};
use sidereon_core::constants::{C_M_S, F_L1_HZ, F_L2_HZ, GPS_EPOCH_TO_J2000_S, SECONDS_PER_WEEK};
use sidereon_core::ephemeris::{
    BroadcastEphemeris, BroadcastIssue, EphemerisSource, NavMessage, Sp3,
};
use sidereon_core::observables::{j2000_seconds_from_split, predict, PredictOptions};
use sidereon_core::positioning::{
    solve as solve_spp, spp_inputs_from_rinex_obs, Corrections, KlobucharCoeffs, RejectionReason,
    RinexSppOptions,
};
use sidereon_core::ppp_corrections::CivilDateTime;
use sidereon_core::precise_positioning::UnplacedObservationReason;
use sidereon_core::precise_positioning::{
    solve_float_epochs, FloatEpoch, FloatObservation, FloatObservationSignals, FloatSolveConfig,
    FloatSolveOptions, FloatState, MeasurementWeights, RangeCorrections, TroposphereOptions,
};
use sidereon_core::rinex::observations::{
    observation_values, ObsEpoch, ObsEpochTime, ObservationFilter, RinexObs,
};
use sidereon_core::rtcm::{
    Message, SsrClockRecord, SsrHeader, SsrKind, SsrMessage, SsrOrbitRecord, SsrStreamAssembler,
};
use sidereon_core::ssr::{
    SignalCode, SsrCorrectedEphemeris, SsrCorrectionSizePolicy, SsrCorrectionStore,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

// Real SSR fixture provenance:
// - RTCM SSR source: BKG/IGS-IP products.igs-ip.net mountpoint SSRA03IGS0,
//   registered account, captured 2026-07-07 07:07-07:42 PDT.
// - Registration citation request: Weber, Dettmering, and Gebhard (2005),
//   "Networked Transport of RTCM via Internet Protocol (Ntrip)".
// - Matching OBS URL:
//   https://igs.bkg.bund.de/root_ftp/IGS/highrate/2026/188/o/LAMA00POL_S_20261881400_15M_01S_MO.crx.gz
// - Broadcast NAV URL:
//   https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2026/188/BRDC00WRD_S_20261880000_01D_MN.rnx.gz
// - Truth SP3 URL:
//   https://igs.bkg.bund.de/root_ftp/IGS/products/2426/IGS0OPSULT_20261870600_02D_15M_ORB.SP3.gz
//   Rapid SP3 was not present in the BKG week-2426 product directory during
//   this run, so the IGS ultra-rapid SP3 is the truth product here.
//
// Trim recipes used for the committed real fixtures:
// - SSR: scan the supplied RTCM3 capture for whole frames with valid CRC24Q;
//   keep frames with 4797 <= byte offset < 18386 and message numbers
//   1059, 1060, 1065, 1066, 1242, 1243, 1260, 1261.
// - OBS: gzip -dc LAMA00POL_S_20261881400_15M_01S_MO.crx.gz > .crx; decode
//   CRINEX with sidereon_core::rinex::crinex::decode; keep RINEX epochs
//   2026-07-07 14:07:40, 14:07:50, 14:08:00, and 14:08:10 GPS.
// - NAV: gzip -dc BRDC00WRD_S_20261880000_01D_MN.rnx.gz > .rnx; keep only the
//   30 GPS LNAV records selected by real SSR IODE matching at the comparison
//   epochs, with toc/toe 230400 s except G23 and G27 at 230384 s.
// - SP3: gzip -dc IGS0OPSULT_20261870600_02D_15M_ORB.SP3.gz > .SP3; keep the
//   thirteen 15-minute epochs from 2026-07-07 12:30 through 15:30 GPS, every
//   record verbatim, with header line 1 and line 2 restated for that start
//   and count. The position interpolator takes eleven nodes (RTKLIB pephpos's
//   NMAX + 1), and a comparison epoch near 14:08 selects 12:45 through 15:15.

const REAL_GPS_WEEK: u32 = 2426;
const REAL_UPDATE_INTERVAL_S: f64 = 10.0;
const REAL_UPDATE_CENTER_OFFSET_S: f64 = REAL_UPDATE_INTERVAL_S / 2.0;

fn fixture_path(parts: &[&str]) -> PathBuf {
    parts.iter().fold(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
        |path, part| path.join(part),
    )
}

fn load_text(parts: &[&str]) -> String {
    let path = fixture_path(parts);
    std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read fixture {path:?}: {err}"))
}

fn load_sp3() -> Sp3 {
    let path = fixture_path(&["sp3", "GBM0MGXRAP_20201770000_01D_05M_ORB_120epoch.sp3"]);
    let bytes = std::fs::read(&path).unwrap_or_else(|err| panic!("read fixture {path:?}: {err}"));
    Sp3::parse(&bytes).unwrap_or_else(|err| panic!("parse SP3 {path:?}: {err}"))
}

fn load_obs() -> RinexObs {
    RinexObs::parse(&load_text(&[
        "obs",
        "ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx",
    ]))
    .expect("parse ESBC observation fixture")
}

fn load_broadcast() -> BroadcastEphemeris {
    BroadcastEphemeris::from_nav(&load_text(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]))
        .expect("parse ESBC broadcast NAV fixture")
}

fn gps_l1_l2_filter() -> ObservationFilter {
    ObservationFilter::from_entries([(
        GnssSystem::Gps,
        vec![
            "C1C".to_string(),
            "C2W".to_string(),
            "L1C".to_string(),
            "L2W".to_string(),
        ],
    )])
}

/// Tracking codes of the C1C/C2W/L1C/L2W ionosphere-free observations, read as the
/// file's RINEX version reads them.
fn gps_l1_l2_signals(system: GnssSystem, rinex_version: f64) -> FloatObservationSignals {
    let code = |name: &str| {
        SignalCode::from_rinex(system, name, rinex_version).expect("RINEX 3 observation code")
    };
    FloatObservationSignals {
        code1: code("C1C"),
        code2: code("C2W"),
        phase1: code("L1C"),
        phase2: code("L2W"),
    }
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

fn civil_datetime(epoch: ObsEpochTime) -> CivilDateTime {
    CivilDateTime {
        year: epoch.year,
        month: epoch.month,
        day: epoch.day,
        hour: epoch.hour,
        minute: epoch.minute,
        second: epoch.second,
    }
}

fn float_observations(epoch: &ObsEpoch, obs: &RinexObs) -> Vec<FloatObservation> {
    let mut out = observation_values(obs, epoch, &gps_l1_l2_filter())
        .expect("valid observation values")
        .into_iter()
        .filter_map(|(sat, rows)| {
            let token = sat.to_string();
            let mut values = BTreeMap::new();
            for row in rows {
                values.insert(row.code, row.value);
            }
            let code_m = ionosphere_free(
                values.get("C1C").and_then(|v| *v)?,
                values.get("C2W").and_then(|v| *v)?,
                F_L1_HZ,
                F_L2_HZ,
            )
            .expect("ionosphere-free code");
            let phase_m = ionosphere_free_phase_cycles(
                values.get("L1C").and_then(|v| *v)?,
                values.get("L2W").and_then(|v| *v)?,
                F_L1_HZ,
                F_L2_HZ,
            )
            .expect("ionosphere-free carrier phase");
            Some(FloatObservation {
                sat,
                satellite_id: token.clone(),
                ambiguity_id: token,
                code_m,
                phase_m,
                freq1_hz: F_L1_HZ,
                freq2_hz: F_L2_HZ,
                glonass_channel: None,
                signals: Some(gps_l1_l2_signals(sat.system, obs.header.version)),
            })
        })
        .collect::<Vec<_>>();
    out.sort_by(|a, b| a.satellite_id.cmp(&b.satellite_id));
    out
}

fn float_epoch(epoch: ObsEpochTime, observations: Vec<FloatObservation>) -> FloatEpoch {
    let split = civil_to_julian_split(epoch);
    FloatEpoch {
        epoch: civil_datetime(epoch),
        jd_whole: split.jd_whole,
        jd_fraction: split.fraction,
        t_rx_j2000_s: j2000_seconds_from_split(split.jd_whole, split.fraction)
            .expect("valid split Julian date"),
        observations,
    }
}

fn first_gps_epoch(obs: &RinexObs) -> FloatEpoch {
    let epoch = obs.epochs().first().expect("fixture has an epoch");
    let observations = float_observations(epoch, obs)
        .into_iter()
        .filter(|obs| matches!(obs.sat.system, GnssSystem::Gps))
        .collect::<Vec<_>>();
    assert!(
        observations.len() >= 6,
        "fixture epoch has only {} GPS L1/L2 rows",
        observations.len()
    );
    float_epoch(
        epoch
            .epoch
            .expect("the fixture's first epoch carries a time"),
        observations,
    )
}

fn initial_state(epochs: &[FloatEpoch], approx: [f64; 3]) -> FloatState {
    FloatState {
        position_m: [approx[0] + 100.0, approx[1] - 100.0, approx[2] + 100.0],
        clocks_m: vec![0.0; epochs.len()],
        ambiguities_m: initial_ambiguities(epochs),
        ztd_m: 0.0,
        tropo_gradient_north_m: 0.0,
        tropo_gradient_east_m: 0.0,
        residual_ionosphere_m: BTreeMap::new(),
    }
}

fn initial_ambiguities(epochs: &[FloatEpoch]) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for obs in epochs.iter().flat_map(|epoch| &epoch.observations) {
        out.entry(obs.ambiguity_id.clone())
            .or_insert(obs.phase_m - obs.code_m);
    }
    out
}

fn float_config() -> FloatSolveConfig {
    let mut opts = FloatSolveOptions::default();
    opts.max_iterations = 8;
    opts.position_tolerance_m = 1.0e-4;
    opts.clock_tolerance_m = 1.0e-4;
    opts.ambiguity_tolerance_m = 1.0e-4;
    opts.ztd_tolerance_m = 1.0e-4;
    FloatSolveConfig::new(
        MeasurementWeights {
            code: 1.0,
            phase: 100.0,
            elevation_weighting: false,
        },
        TroposphereOptions::disabled(),
        RangeCorrections::disabled(),
        opts,
        None,
        false,
        false,
    )
}

#[allow(clippy::disallowed_methods)] // literal exponents
fn position_error_m(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn rms(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "RMS needs at least one value");
    (values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64).sqrt()
}

fn gps_week_tow_to_j2000_s(week: u32, tow_s: f64) -> f64 {
    f64::from(week) * SECONDS_PER_WEEK + tow_s - GPS_EPOCH_TO_J2000_S
}

/// A synthetic RTCM SSR store whose corrections move the broadcast states at the first
/// epoch's transmission times onto the SP3 states.
///
/// The clock correction adds to the SSR-corrected clock (RTKLIB `satpos_ssr`, IGS SSR),
/// which is the broadcast polynomial less `2 r·v / c²`, without the TGD. C0 is therefore
/// the SP3 clock less that clock, read from a first store that carries the orbit
/// corrections and a zero C0. It was once `(broadcast - SP3) · c`, which fitted a clock
/// that subtracted C0 from the full broadcast clock.
fn synthetic_ssr_store(
    broadcast: &BroadcastEphemeris,
    sp3: &Sp3,
    epoch: &FloatEpoch,
    receiver_m: [f64; 3],
) -> SsrCorrectionStore {
    synthetic_ssr_store_with_radial_offset(broadcast, sp3, epoch, receiver_m, None)
}

/// [`synthetic_ssr_store`] with `offset`'s satellite's raw radial orbit field (0.1 mm)
/// moved by its amount, before the clock correction is fitted.
fn synthetic_ssr_store_with_radial_offset(
    broadcast: &BroadcastEphemeris,
    sp3: &Sp3,
    epoch: &FloatEpoch,
    receiver_m: [f64; 3],
    offset: Option<(GnssSatelliteId, i32)>,
) -> SsrCorrectionStore {
    // The first signals left their satellites just before the first record.
    let options = sp3.interpolation_options().with_extrapolate(true);
    let sp3 = &sp3.clone().with_interpolation_options(options);
    let mut orbit = Vec::new();
    let mut targets = Vec::new();
    let mut used = BTreeSet::new();
    for obs in &epoch.observations {
        if !used.insert(obs.sat) {
            continue;
        }
        let prediction = predict(sp3, obs.sat, receiver_m, epoch.t_rx_j2000_s, {
            let mut options = PredictOptions::default();
            options.carrier_hz = F_L1_HZ;
            options.light_time = true;
            options.sagnac = true;
            options
        })
        .expect("SP3 prediction");
        let t_tx = prediction.transmit_time_j2000_s;
        let record = broadcast
            .select_record_at(obs.sat, t_tx)
            .expect("broadcast record at transmit time");
        let (broadcast_position, _) = broadcast
            .position_clock_at_j2000_s(obs.sat, t_tx)
            .expect("broadcast state at transmit time");
        let sp3_state = sp3
            .position_at_j2000_seconds(obs.sat, t_tx)
            .expect("SP3 state at transmit time");
        let sp3_position = sp3_state.position.as_array();
        let sp3_clock = sp3_state.clock_s.expect("SP3 clock");
        let velocity = finite_difference_broadcast_velocity(broadcast, obs.sat, t_tx);
        let (er, ea, ec) = velocity_aligned_basis(broadcast_position, velocity);
        let delta = [
            sp3_position[0] - broadcast_position[0],
            sp3_position[1] - broadcast_position[1],
            sp3_position[2] - broadcast_position[2],
        ];
        let radial = dot3(delta, er);
        let along = dot3(delta, ea);
        let cross = dot3(delta, ec);
        orbit.push(SsrOrbitRecord {
            satellite_id: obs.sat.prn,
            iode: record.issue_of_data.expect("broadcast issue").issue,
            iod_crc: None,
            delta_radial: raw_rtcm_orbit(-radial, 1.0e-4),
            delta_along: raw_rtcm_orbit(-along, 4.0e-4),
            delta_cross: raw_rtcm_orbit(-cross, 4.0e-4),
            dot_delta_radial: 0,
            dot_delta_along: 0,
            dot_delta_cross: 0,
        });
        targets.push((obs.sat, t_tx, sp3_clock));
    }

    if let Some((sat, raw)) = offset {
        let record = orbit
            .iter_mut()
            .find(|record: &&mut SsrOrbitRecord| record.satellite_id == sat.prn)
            .expect("the offset satellite has an orbit record");
        record.delta_radial += raw;
    }

    let tow = epoch.t_rx_j2000_s + GPS_EPOCH_TO_J2000_S;
    let week = (tow / SECONDS_PER_WEEK).floor() as u32;
    let tow_s = tow - f64::from(week) * SECONDS_PER_WEEK;
    let zero_clock = targets
        .iter()
        .map(|&(sat, _, _)| SsrClockRecord {
            satellite_id: sat.prn,
            c0: 0,
            c1: 0,
            c2: 0,
        })
        .collect();
    let uncorrected = synthetic_rtcm_store(orbit.clone(), zero_clock, week, tow_s);
    // Lenient, so an offset orbit correction past RTKLIB's limit still gives the clock
    // the correction is fitted to; the clock does not read the orbit correction.
    let uncorrected_source =
        sidereon_core::ssr::SsrCorrectedEphemeris::new(broadcast, &uncorrected)
            .with_correction_size_policy(SsrCorrectionSizePolicy::Lenient);
    let clock = targets
        .iter()
        .map(|&(sat, t_tx, sp3_clock)| {
            let (_, ssr_clock) = uncorrected_source
                .corrected_state(sat, t_tx)
                .expect("SSR-corrected state with a zero clock correction");
            SsrClockRecord {
                satellite_id: sat.prn,
                c0: raw_rtcm_orbit((sp3_clock - ssr_clock) * C_M_S, 1.0e-4),
                c1: 0,
                c2: 0,
            }
        })
        .collect();
    synthetic_rtcm_store(orbit, clock, week, tow_s)
}

/// Ingest one GPS 1060 frame carrying `orbit` and `clock`, stamped `tow_s` of `week`.
fn synthetic_rtcm_store(
    orbit: Vec<SsrOrbitRecord>,
    clock: Vec<SsrClockRecord>,
    week: u32,
    tow_s: f64,
) -> SsrCorrectionStore {
    let message = Message::Ssr(SsrMessage {
        message_number: 1060,
        igs_ssr_version: None,
        system: GnssSystem::Gps,
        kind: SsrKind::CombinedOrbitClock,
        header: SsrHeader {
            epoch_time_s: tow_s.round() as u32,
            update_interval: 0,
            multiple_message: false,
            iod_ssr: 1,
            provider_id: 42,
            solution_id: 1,
            satellite_reference_datum: Some(false),
            dispersive_bias_consistency: None,
            mw_consistency: None,
            satellite_count: orbit.len() as u8,
        },
        orbit,
        clock,
        code_bias: Vec::new(),
        phase_bias: Vec::new(),
        ura: Vec::new(),
        padding_bits: Vec::new(),
    });
    let frame = message.to_frame().expect("valid synthetic SSR frame");
    let mut assembler = SsrStreamAssembler::new();
    let mut store = SsrCorrectionStore::new();
    let week_tow = GnssWeekTow::new(TimeScale::Gpst, week, tow_s).expect("valid SSR week/TOW");
    for decoded in assembler.push(&frame) {
        let decoded = decoded.expect("decode synthetic SSR frame");
        store.ingest(&decoded, week_tow).expect("ingest SSR");
    }
    assert_eq!(assembler.retained_len(), 0);
    store
}

fn raw_rtcm_orbit(value_m: f64, scale: f64) -> i32 {
    (value_m / scale).round() as i32
}

fn finite_difference_broadcast_velocity(
    broadcast: &BroadcastEphemeris,
    sat: GnssSatelliteId,
    t_j2000_s: f64,
) -> [f64; 3] {
    let p_plus = broadcast
        .position_clock_at_j2000_s(sat, t_j2000_s + 0.5)
        .expect("broadcast plus state")
        .0;
    let p_minus = broadcast
        .position_clock_at_j2000_s(sat, t_j2000_s - 0.5)
        .expect("broadcast minus state")
        .0;
    [
        (p_plus[0] - p_minus[0]) / 1.0,
        (p_plus[1] - p_minus[1]) / 1.0,
        (p_plus[2] - p_minus[2]) / 1.0,
    ]
}

fn velocity_aligned_basis(
    position: [f64; 3],
    velocity: [f64; 3],
) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let along = unit(velocity);
    let cross_track = unit(cross3(position, velocity));
    let radial = cross3(along, cross_track);
    (radial, along, cross_track)
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let n = dot3(v, v).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

fn load_real_ssr_messages() -> Vec<SsrMessage> {
    let path = fixture_path(&["ssr", "SSRA03IGS0_2026188140760_3epoch.rtcm3"]);
    let bytes = std::fs::read(&path).unwrap_or_else(|err| panic!("read fixture {path:?}: {err}"));
    let mut assembler = SsrStreamAssembler::new();
    let mut messages = Vec::new();
    for decoded in assembler.push(&bytes) {
        match decoded.expect("decode real SSR RTCM frame") {
            Message::Ssr(ssr) => messages.push(ssr),
            other => panic!("real SSR fixture must contain only SSR messages, got {other:?}"),
        }
    }
    assert_eq!(assembler.retained_len(), 0);
    messages
}

fn load_real_obs() -> RinexObs {
    RinexObs::parse(&load_text(&[
        "obs",
        "LAMA00POL_S_20261881407_04E_01S_MO.rnx",
    ]))
    .expect("parse LAMA observation fixture")
}

fn load_real_broadcast() -> BroadcastEphemeris {
    BroadcastEphemeris::from_nav(&load_text(&[
        "ssr",
        "BRDC00WRD_S_20261880000_01D_MN_GPS_SSR_20261881400.rnx",
    ]))
    .expect("parse real broadcast NAV fixture")
}

fn load_real_truth_sp3() -> Sp3 {
    let path = fixture_path(&[
        "ssr",
        "IGS0OPSULT_20261870600_02D_15M_ORB_20261881230_13E.SP3",
    ]);
    let bytes = std::fs::read(&path).unwrap_or_else(|err| panic!("read fixture {path:?}: {err}"));
    Sp3::parse(&bytes).unwrap_or_else(|err| panic!("parse SP3 {path:?}: {err}"))
}

fn assert_real_ssr_structure(messages: &[SsrMessage]) {
    let counts = messages
        .iter()
        .fold(BTreeMap::<u16, usize>::new(), |mut counts, message| {
            *counts.entry(message.message_number).or_default() += 1;
            counts
        });
    assert_eq!(
        counts,
        BTreeMap::from([
            (1059, 3),
            (1060, 6),
            (1065, 3),
            (1066, 3),
            (1242, 4),
            (1243, 4),
            (1260, 3),
            (1261, 3),
        ])
    );
    assert_eq!(messages.len(), 29);
    for message in messages {
        assert_eq!(message.header.update_interval, 3);
        assert_eq!(message.header.iod_ssr, 1);
        assert_eq!(message.header.provider_id, 0);
        assert_eq!(message.header.solution_id, 2);
    }

    let gps_epochs = gps_combined_by_epoch(messages);
    assert_eq!(
        gps_epochs.keys().copied().collect::<Vec<_>>(),
        vec![223660, 223670, 223680]
    );
    for frames in gps_epochs.values() {
        assert_eq!(frames.len(), 2);
        assert!(frames[0].header.multiple_message);
        assert!(!frames[1].header.multiple_message);
        assert_eq!(
            frames
                .iter()
                .map(|message| message.orbit.len())
                .sum::<usize>(),
            30
        );
        assert_eq!(
            frames
                .iter()
                .map(|message| message.clock.len())
                .sum::<usize>(),
            30
        );
    }

    let glonass_epochs = messages
        .iter()
        .filter(|message| message.message_number == 1066)
        .map(|message| (message.header.epoch_time_s, message.orbit.len()))
        .collect::<Vec<_>>();
    assert_eq!(glonass_epochs, [(61642, 17), (61652, 17), (61662, 17)]);

    let beidou_epochs = messages
        .iter()
        .filter(|message| message.message_number == 1261)
        .map(|message| (message.header.epoch_time_s, message.orbit.len()))
        .collect::<Vec<_>>();
    assert_eq!(beidou_epochs, [(223656, 23), (223666, 23), (223676, 23)]);
}

fn gps_combined_by_epoch(messages: &[SsrMessage]) -> BTreeMap<u32, Vec<&SsrMessage>> {
    let mut by_epoch = BTreeMap::new();
    for message in messages {
        if message.system == GnssSystem::Gps && message.kind == SsrKind::CombinedOrbitClock {
            by_epoch
                .entry(message.header.epoch_time_s)
                .or_insert_with(Vec::new)
                .push(message);
        }
    }
    by_epoch
}

#[test]
fn real_igs_ssr_corrected_gps_states_move_toward_ultra_rapid_sp3() {
    let messages = load_real_ssr_messages();
    assert_real_ssr_structure(&messages);

    let obs = load_real_obs();
    assert_eq!(obs.epochs().len(), 4);
    let first = obs.epochs()[0]
        .epoch
        .expect("the fixture's first epoch carries a time");
    assert_eq!(first.hour, 14);
    assert_eq!(first.minute, 7);
    assert_eq!(first.second, 40.0);
    assert!(
        obs.header().approx_position_m.is_some(),
        "matching observation fixture must retain LAMA station position"
    );

    let broadcast = load_real_broadcast();
    let sp3 = load_real_truth_sp3();
    let mut broadcast_position_errors_m = Vec::new();
    let mut ssr_position_errors_m = Vec::new();
    let mut broadcast_clock_errors_m = Vec::new();
    let mut ssr_clock_errors_m = Vec::new();
    let mut matched_iodes = 0usize;

    for (tow, frames) in gps_combined_by_epoch(&messages) {
        let mut store = SsrCorrectionStore::new();
        let week_tow =
            GnssWeekTow::new(TimeScale::Gpst, REAL_GPS_WEEK, f64::from(tow)).expect("GPS week/TOW");
        for frame in &frames {
            store
                .ingest_ssr(frame, week_tow)
                .expect("ingest real GPS SSR");
        }

        let query_j2000_s =
            gps_week_tow_to_j2000_s(REAL_GPS_WEEK, f64::from(tow) + REAL_UPDATE_CENTER_OFFSET_S);
        let corrected = sidereon_core::ssr::SsrCorrectedEphemeris::new(&broadcast, &store);
        let sats = store_sats_for_frames(&frames);
        assert_eq!(sats.len(), 30);

        for sat in sats {
            let orbit = store.orbit(sat).expect("real SSR orbit correction");
            assert!((orbit.update_interval_s - REAL_UPDATE_INTERVAL_S).abs() < f64::EPSILON);
            assert!(
                (orbit.ref_epoch_j2000_s - query_j2000_s).abs() < 1.0e-9,
                "SSR update index 3 must center epoch {tow} at TOW + 5 s"
            );
            let issue = BroadcastIssue {
                issue: orbit.iode,
                message: NavMessage::GpsLnav,
            };
            let record = broadcast
                .select_by_issue_at(sat, issue, NavMessage::GpsLnav, query_j2000_s)
                .unwrap_or_else(|| {
                    panic!("IODE-matched LNAV record for {sat} issue {}", orbit.iode)
                });
            assert_eq!(
                record.issue_of_data.expect("broadcast issue").issue,
                orbit.iode
            );
            matched_iodes += 1;

            let (broadcast_position, broadcast_clock_s) = broadcast
                .position_clock_at_j2000_s(sat, query_j2000_s)
                .unwrap_or_else(|| panic!("broadcast state for {sat}"));
            let (ssr_position, ssr_clock_s) = corrected
                .corrected_state(sat, query_j2000_s)
                .unwrap_or_else(|| panic!("SSR-corrected state for {sat}"));
            let truth = sp3
                .position_at_j2000_seconds(sat, query_j2000_s)
                .unwrap_or_else(|err| panic!("SP3 truth for {sat}: {err}"));
            let truth_position = truth.position.as_array();
            let truth_clock_s = truth.clock_s.expect("SP3 clock");

            broadcast_position_errors_m.push(position_error_m(broadcast_position, truth_position));
            ssr_position_errors_m.push(position_error_m(ssr_position, truth_position));
            broadcast_clock_errors_m.push((broadcast_clock_s - truth_clock_s).abs() * C_M_S);
            ssr_clock_errors_m.push((ssr_clock_s - truth_clock_s).abs() * C_M_S);
        }
    }

    assert_eq!(matched_iodes, 90);
    let broadcast_position_rms_m = rms(&broadcast_position_errors_m);
    let ssr_position_rms_m = rms(&ssr_position_errors_m);
    let broadcast_clock_rms_m = rms(&broadcast_clock_errors_m);
    let ssr_clock_rms_m = rms(&ssr_clock_errors_m);
    eprintln!(
        "real_ssr_position_rms_m broadcast={broadcast_position_rms_m:.3} ssr={ssr_position_rms_m:.3}; clock_rms_m broadcast={broadcast_clock_rms_m:.3} ssr={ssr_clock_rms_m:.3}"
    );
    assert!(
        broadcast_position_rms_m > 1.5,
        "broadcast position RMS {broadcast_position_rms_m} m must be non-vacuously large"
    );
    assert!(
        ssr_position_rms_m < 1.35,
        "SSR position RMS {ssr_position_rms_m} m must stay below the real-data bound"
    );
    assert!(
        ssr_position_rms_m + 0.4 < broadcast_position_rms_m,
        "SSR position RMS {ssr_position_rms_m} m must beat broadcast {broadcast_position_rms_m} m with margin"
    );
    assert!(broadcast_clock_rms_m.is_finite());
    assert!(ssr_clock_rms_m.is_finite());
}

fn store_sats_for_frames(frames: &[&SsrMessage]) -> BTreeSet<GnssSatelliteId> {
    let mut sats = BTreeSet::new();
    for frame in frames {
        for record in &frame.orbit {
            sats.insert(
                GnssSatelliteId::new(frame.system, record.satellite_id)
                    .expect("valid SSR satellite id"),
            );
        }
    }
    sats
}

#[test]
fn synthetic_ssr_corrected_broadcast_ppp_moves_toward_sp3_solution() {
    let sp3 = load_sp3();
    let broadcast = load_broadcast();
    let obs = load_obs();
    let approx = obs
        .header()
        .approx_position_m
        .expect("ESBC approx position");
    let epochs = vec![first_gps_epoch(&obs)];
    let reference = solve_float_epochs(
        &sp3,
        &epochs,
        initial_state(&epochs, approx),
        float_config(),
    )
    .expect("SP3 PPP reference solve");
    let broadcast_solution = solve_float_epochs(
        &broadcast,
        &epochs,
        initial_state(&epochs, approx),
        float_config(),
    )
    .expect("broadcast PPP solve");
    let store = synthetic_ssr_store(&broadcast, &sp3, &epochs[0], reference.position_m);
    let corrected = sidereon_core::ssr::SsrCorrectedEphemeris::new(&broadcast, &store);
    let ssr_solution = solve_float_epochs(
        &corrected,
        &epochs,
        initial_state(&epochs, approx),
        float_config(),
    )
    .expect("SSR-corrected PPP solve");

    let broadcast_error = position_error_m(broadcast_solution.position_m, reference.position_m);
    let ssr_error = position_error_m(ssr_solution.position_m, reference.position_m);
    eprintln!("broadcast_error_m={broadcast_error:.6} ssr_error_m={ssr_error:.6}");
    assert!(
        ssr_error + 0.05 < broadcast_error,
        "SSR error {ssr_error} m must beat broadcast error {broadcast_error} m"
    );
}

/// A radial orbit correction raised by 15 m (150000 in the 0.1 mm field), which puts
/// the correction's norm past RTKLIB's 10 m `MAXECORSSR` whatever the real correction.
const OVERSIZED_RADIAL_RAW: i32 = 150_000;

/// SPP end to end on the real IGS SSR epoch 14:07:40 and the LAMA observations of that
/// epoch, with one used satellite's radial orbit correction raised past RTKLIB's limit.
/// Under the strict default the satellite is rejected with the typed reason and the
/// epoch is solved from the other satellites, as RTKLIB `satpos_ssr` marks it unhealthy
/// and `rescode` leaves it out; the solution is the one the other satellites give with
/// the unmodified corrections. Under the lenient policy the correction is applied, the
/// satellite is used, and the source reports the correction.
#[test]
fn spp_rejects_an_oversized_real_ssr_correction_under_strict_and_applies_it_under_lenient() {
    let messages = load_real_ssr_messages();
    let obs = load_real_obs();
    let broadcast = load_real_broadcast();
    let tow = 223_660;
    let frames: Vec<SsrMessage> = gps_combined_by_epoch(&messages)
        .remove(&tow)
        .expect("real GPS SSR epoch 14:07:40")
        .into_iter()
        .cloned()
        .collect();
    let store_from = |frames: &[SsrMessage]| {
        let mut store = SsrCorrectionStore::new();
        let week_tow =
            GnssWeekTow::new(TimeScale::Gpst, REAL_GPS_WEEK, f64::from(tow)).expect("GPS week/TOW");
        for frame in frames {
            store
                .ingest_ssr(frame, week_tow)
                .expect("ingest real GPS SSR");
        }
        store
    };
    let real = store_from(&frames);
    let frame_refs: Vec<&SsrMessage> = frames.iter().collect();
    let sats = store_sats_for_frames(&frame_refs);
    let options = RinexSppOptions::default_for(&obs)
        .expect("default signal policy")
        .with_corrections(Corrections::IONO_TROPO)
        .with_satellites(sats.iter().copied());
    let mut epoch = spp_inputs_from_rinex_obs(&obs, &broadcast, &options)
        .expect("assemble LAMA SPP inputs")
        .into_iter()
        .find(|epoch| epoch.epoch_index == 0)
        .expect("the 14:07:40 epoch");
    // The navigation messages have no ionosphere coefficients.
    epoch.inputs.klobuchar = KlobucharCoeffs::GPS_2004_01_01;
    assert!(
        (epoch.inputs.t_rx_j2000_s - gps_week_tow_to_j2000_s(REAL_GPS_WEEK, f64::from(tow))).abs()
            < 1.0e-6,
        "the observation epoch is the SSR epoch"
    );

    let baseline = solve_spp(
        &SsrCorrectedEphemeris::new(&broadcast, &real),
        &epoch.inputs,
        false,
    )
    .expect("SPP on the real SSR corrections");
    assert!(baseline.used_sats.len() >= 6, "{:?}", baseline.used_sats);
    assert!(baseline.rejected_sats.iter().all(|rejected| !matches!(
        rejected.reason,
        RejectionReason::SsrCorrectionExceedsLimit(_)
    )));
    let victim = baseline.used_sats[0];

    let mut raised = frames.clone();
    let mut found = false;
    for frame in &mut raised {
        for record in &mut frame.orbit {
            if record.satellite_id == victim.prn {
                record.delta_radial += OVERSIZED_RADIAL_RAW;
                found = true;
            }
        }
    }
    assert!(found, "{victim} has a real orbit correction");
    let raised = store_from(&raised);

    let strict = SsrCorrectedEphemeris::new(&broadcast, &raised);
    let solution = solve_spp(&strict, &epoch.inputs, false)
        .expect("SPP from the satellites whose corrections apply");
    let rejected = solution
        .rejected_sats
        .iter()
        .find(|rejected| rejected.satellite_id == victim)
        .expect("the raised satellite is rejected");
    let RejectionReason::SsrCorrectionExceedsLimit(size) = rejected.reason else {
        panic!("{victim} rejected as {:?}", rejected.reason);
    };
    assert!(
        size.orbit_exceeds_limit() && size.orbit_m > 10.0,
        "{size:?}"
    );
    assert!(!solution.used_sats.contains(&victim));
    let others: Vec<GnssSatelliteId> = baseline
        .used_sats
        .iter()
        .copied()
        .filter(|sat| *sat != victim)
        .collect();
    assert_eq!(solution.used_sats, others);
    assert!(strict.oversized_corrections().is_empty());

    // The same epoch without the raised satellite, on the unmodified corrections.
    let mut without = epoch.inputs.clone();
    without
        .observations
        .retain(|observation| observation.satellite_id != victim);
    let expected = solve_spp(
        &SsrCorrectedEphemeris::new(&broadcast, &real),
        &without,
        false,
    )
    .expect("SPP without the raised satellite");
    assert_eq!(expected.used_sats, others);
    let moved = position_error_m(solution.position.as_array(), expected.position.as_array());
    assert!(
        moved < 1.0e-6,
        "the rest solves as it does alone: {moved} m"
    );

    let lenient = SsrCorrectedEphemeris::new(&broadcast, &raised)
        .with_correction_size_policy(SsrCorrectionSizePolicy::Lenient);
    let applied = solve_spp(&lenient, &epoch.inputs, false)
        .expect("SPP with the oversized correction applied");
    assert!(
        applied.used_sats.contains(&victim),
        "{:?}",
        applied.used_sats
    );
    assert!(applied
        .rejected_sats
        .iter()
        .all(|rejected| rejected.satellite_id != victim));
    let reported = lenient.oversized_corrections();
    assert!(!reported.is_empty());
    assert!(reported
        .iter()
        .all(|correction| correction.sat == victim && correction.size.orbit_m > 10.0));
}

/// PPP end to end on the ESBC epoch with the SSR store fitted to the SP3 orbits and
/// clocks, one satellite's radial orbit correction raised past RTKLIB's limit. Under the
/// strict default the satellite's observation is left out before the solve and listed in
/// `unplaced_observations` with the typed reason, and the epoch is solved from the rest,
/// as RTKLIB `pppos` leaves out a satellite `satpos_ssr` marks unhealthy; the solution is
/// the one the other observations give with the unmodified corrections. Under the lenient
/// policy the correction is applied and reported.
#[test]
fn ppp_leaves_out_an_oversized_ssr_correction_under_strict_and_applies_it_under_lenient() {
    let sp3 = load_sp3();
    let broadcast = load_broadcast();
    let obs = load_obs();
    let approx = obs
        .header()
        .approx_position_m
        .expect("ESBC approx position");
    let epochs = vec![first_gps_epoch(&obs)];
    let reference = solve_float_epochs(
        &sp3,
        &epochs,
        initial_state(&epochs, approx),
        float_config(),
    )
    .expect("SP3 PPP reference solve");
    let victim = epochs[0].observations[0].sat;
    let fitted = synthetic_ssr_store(&broadcast, &sp3, &epochs[0], reference.position_m);
    let raised = synthetic_ssr_store_with_radial_offset(
        &broadcast,
        &sp3,
        &epochs[0],
        reference.position_m,
        Some((victim, OVERSIZED_RADIAL_RAW)),
    );

    let strict = SsrCorrectedEphemeris::new(&broadcast, &raised);
    let solution = solve_float_epochs(
        &strict,
        &epochs,
        initial_state(&epochs, approx),
        float_config(),
    )
    .expect("PPP from the observations whose corrections apply");
    assert_eq!(solution.unplaced_observations.len(), 1);
    let unplaced = &solution.unplaced_observations[0];
    assert_eq!(unplaced.epoch_index, 0);
    assert_eq!(unplaced.satellite_id, victim.to_string());
    let UnplacedObservationReason::SsrCorrectionExceedsLimit(size) = unplaced.reason else {
        panic!("{victim} unplaced as {:?}", unplaced.reason);
    };
    assert!(
        size.orbit_exceeds_limit() && size.orbit_m > 10.0,
        "{size:?}"
    );
    assert!(!solution.used_sats.contains(&victim.to_string()));
    assert_eq!(solution.used_sats.len(), epochs[0].observations.len() - 1);

    // The same epoch without the raised satellite, on the unmodified corrections.
    let mut without = epochs.clone();
    without[0]
        .observations
        .retain(|observation| observation.sat != victim);
    let expected = solve_float_epochs(
        &SsrCorrectedEphemeris::new(&broadcast, &fitted),
        &without,
        initial_state(&without, approx),
        float_config(),
    )
    .expect("PPP without the raised satellite");
    assert_eq!(expected.used_sats, solution.used_sats);
    let moved = position_error_m(solution.position_m, expected.position_m);
    assert!(
        moved < 1.0e-6,
        "the rest solves as it does alone: {moved} m"
    );

    let lenient = SsrCorrectedEphemeris::new(&broadcast, &raised)
        .with_correction_size_policy(SsrCorrectionSizePolicy::Lenient);
    let applied = solve_float_epochs(
        &lenient,
        &epochs,
        initial_state(&epochs, approx),
        float_config(),
    )
    .expect("PPP with the oversized correction applied");
    assert!(applied.unplaced_observations.is_empty());
    assert!(applied.used_sats.contains(&victim.to_string()));
    let reported = lenient.oversized_corrections();
    assert!(!reported.is_empty());
    assert!(reported
        .iter()
        .all(|correction| correction.sat == victim && correction.size.orbit_m > 10.0));
}
