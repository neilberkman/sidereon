//! RINEX NAV parser coverage against the committed multi-GNSS fixture.
//!
//! Parsing is deterministic byte-to-record translation, so these are round-trip
//! and schema assertions covering counts, field ranges, message classification
//! and physical ranges from the evaluator.
//!
//! Fixture provenance (all under `tests/fixtures/nav/`; the nav-solutions/data
//! repo redistributes public IGS/MGEX products, original source CDDIS/BKG/IGS):
//!
//!   * `ESBC00DNK_R_20201770000_01D_MN.rnx`: IGS MGEX daily combined broadcast nav
//!     (RINEX 3.05 MIXED, station ESBC00DNK Esbjerg DK, 2020 DOY 177, GPS week
//!     2111). From
//!     `https://raw.githubusercontent.com/nav-solutions/data/main/NAV/V3/ESBC00DNK_R_20201770000_01D_MN.rnx.gz`
//!     (gz 285554 B sha256 3b930e79ec15c384622425a61f21f1f13f5980b9025f0a788de2882cf8898274;
//!     decompressed 2359118 B sha256
//!     ad6af3c21d2f97a0cb538a77fcf0acad5a59ade9d0987fd523b0b7d483317a4b). Committed
//!     fixture contains the original header and the GPS, Galileo and BeiDou
//!     records (1452728 B sha256
//!     069f73afc10e9c1a8b87b7fbbb774f3eb9be94fb4da4ac365cfd4356c6ebfd36; 257 GPS,
//!     1602 Galileo, 357 BeiDou records; BeiDou C05-C37 exercises GEO/IGSO/MEO).
//!   * `ESBC00DNK_R_20201770000_01D_RN.rnx`: original ESBC00DNK header and
//!     510 GLONASS broadcast records (5-line PZ-90.11 3.05 layout). The header
//!     gives a leap-second offset of 18 s.
//!   * `KMS300DNK_R_20221591000_01H_MN.rnx`: RINEX 4.00 MIXED nav, 1 hour (2022 DOY
//!     159), committed verbatim (decompressed) from nav-solutions/data NAV/V4
//!     (gz sha256 2bae4217cb71ad4a2b9c0067bd1c5b56915e42d2007a94e91eb408468cc4763f).
//!     Tests version-4 frame-marker parsing; `parse_nav` returns its 174 Keplerian
//!     records and reports its GLONASS, SBAS, STO and ION frames in `NavParse::other`.
//!   * `BRD400DLR_S_20261800000_01H_MN_trim.rnx`: RINEX 4.02 mixed broadcast
//!     product from
//!     `https://igs.bkg.bund.de/root_ftp/IGS/BRDC/2026/180/BRD400DLR_S_20261800000_01D_MN.rnx.gz`
//!     with the original header and G01/G03 LNAV+CNAV, J02 LNAV+CNAV+CNV2, and
//!     C19 CNV2 frames. The public product carries no GPS CNV2 frames.
//!   * `BRDC00GOP_R_20210010000_01D_MN.rnx`: BRDC header (GOP/Pecny)
//!     plus four records (C01, E03, R10, S36), from nav-solutions/data NAV/V3
//!     (gz sha256
//!     1bb7bb0ca70fb1e11e366abd9126881d62b238b687ace7fba360002b61a12f09). Carries
//!     IONOSPHERIC CORR for GPS/Galileo/QZSS/NavIC, with committed coverage for
//!     BeiDou (BDSA/BDSB Klobuchar-8).

use super::*;
use crate::astro::time::model::{GnssWeekTow, TimeScale};
use crate::astro::time::ExactEpoch;
use crate::broadcast::{
    satellite_state, satellite_state_cnav, ClockPolynomial, CnavRates, KeplerianElements,
};
use crate::constants::{
    C_M_S, F_L1_HZ, F_L2_HZ, SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_WEEK,
};

fn fixture_text() -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
    );
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read NAV fixture {path}: {e}"))
}

fn records() -> Vec<BroadcastRecord> {
    parse_nav(&fixture_text()).expect("parse NAV fixture")
}

fn broadcast_time(system: GnssSystem, week: u32, sow: f64) -> GnssWeekTow {
    GnssWeekTow::new(
        match system {
            GnssSystem::Galileo => TimeScale::Gst,
            GnssSystem::BeiDou => TimeScale::Bdt,
            _ => TimeScale::Gpst,
        },
        week,
        sow,
    )
    .expect("valid week/TOW")
    .normalized()
    .expect("valid normalized week/TOW")
}

fn v4_fixture_text() -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nav/KMS300DNK_R_20221591000_01H_MN.rnx"
    );
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read v4 NAV fixture {path}: {e}"))
}

fn cnav_fixture_text() -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx"
    );
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read CNAV RINEX 4 fixture {path}: {e}"))
}

fn cnav_fixture_records() -> Vec<BroadcastRecord> {
    parse_nav(&cnav_fixture_text()).expect("parse CNAV RINEX 4 fixture")
}

fn glonass_fixture_text() -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_RN.rnx"
    );
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read GLONASS fixture {path}: {e}"))
}

#[test]
fn parses_and_evaluates_glonass_records() {
    use crate::spp::EphemerisSource;

    let text = glonass_fixture_text();
    let recs = parse_glonass(&text).expect("parse GLONASS records");
    assert_eq!(recs.len(), 510, "GLONASS record count");
    assert_eq!(
        parse_leap_seconds(&text).expect("parse leap seconds"),
        Some(18.0),
        "GPS-UTC leap seconds"
    );

    // Every record's broadcast state sits on the GLONASS orbit (~25,510 km).
    for r in &recs {
        #[allow(clippy::disallowed_methods)] // literal exponents
        let radius_km =
            (r.pos_m[0].powi(2) + r.pos_m[1].powi(2) + r.pos_m[2].powi(2)).sqrt() / 1000.0;
        assert!(
            (25_000.0..26_000.0).contains(&radius_km),
            "{:?} GLONASS radius {radius_km} km out of band",
            r.satellite_id
        );
    }

    // The store evaluates a GLONASS satellite through the RK4 propagator. At the
    // record's own reference epoch (tk = 0) the position is the broadcast state,
    // so the radius is the GLONASS orbit radius.
    let store = BroadcastStore::from_nav(&text).expect("parse GLONASS NAV");
    assert_eq!(store.glonass_records().len(), 510);
    let r0 = store.glonass_records()[0];
    let t_toe_gpst = r0.toe_utc_j2000_s + 18.0; // leap seconds for 2020
    let (pos, _clk) = store
        .position_clock_at_j2000_s(r0.satellite_id, t_toe_gpst)
        .expect("GLONASS position at its toe");
    #[allow(clippy::disallowed_methods)] // literal exponents
    let radius_km = (pos[0].powi(2) + pos[1].powi(2) + pos[2].powi(2)).sqrt() / 1000.0;
    assert!(
        (25_000.0..26_000.0).contains(&radius_km),
        "evaluated GLONASS radius {radius_km} km out of band"
    );
    // tk = 0 means no integration, so the evaluated position equals the state.
    assert_eq!(
        [pos[0], pos[1], pos[2]],
        r0.pos_m,
        "tk=0 returns the broadcast state"
    );

    // A query far outside the product's coverage (a day before any record) has
    // no record within the 1800 s limit (RTKLIB `MAXDTOE_GLO`), so no ephemeris.
    assert!(
        store
            .position_clock_at_j2000_s(r0.satellite_id, t_toe_gpst - SECONDS_PER_DAY)
            .is_none(),
        "a query a day before any record is outside every validity window"
    );
}

/// The committed `ESBC00DNK_R_20201770000_01D_RN.rnx` fixture is the real
/// RINEX 3.05 GLONASS layout: a `3.05` header and FIVE physical lines per
/// record (the epoch/clock line plus FOUR broadcast-orbit lines). The fourth
/// orbit line is the one RINEX 3.05 added over 3.04 (status flags, the L1/L2
/// group-delay difference dtaun, URAI, health), and gfzrnx wrote its dtaun
/// field as the "unavailable" sentinel `.999999999999e+09`.
///
/// This locks the provenance: the file is NOT a three-line 3.04 layout, the
/// fourth orbit line IS present, and `parse_glonass` reads it as the RINEX 3.05
/// table lays it out (status flags, `ΔτN`, URAI, health flags), with the
/// `.999999999999e+09` value read as a delay that is not known.
#[test]
fn committed_rn_fixture_is_rinex_305_five_line_layout_parsed_correctly() {
    let text = glonass_fixture_text();

    // Header declares RINEX 3.05.
    let version_line = text
        .lines()
        .find(|l| l.contains("RINEX VERSION / TYPE"))
        .expect("version line");
    assert!(
        version_line.trim_start().starts_with("3.05"),
        "committed RN header must declare 3.05, got {version_line:?}"
    );

    // Re-block the body exactly as the parser does (a record starts on an
    // alpha-digit-digit line) and confirm the first GLONASS record is FIVE
    // physical lines with the 3.05 fourth-orbit dtaun sentinel on line 5.
    let body = text
        .split_once("END OF HEADER")
        .map(|(_, b)| b.trim_start_matches(['\r', '\n']))
        .expect("END OF HEADER");
    let is_record_start = |line: &str| {
        let b = line.as_bytes();
        b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1].is_ascii_digit() && b[2].is_ascii_digit()
    };
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    for line in body.lines() {
        if is_record_start(line) {
            blocks.push(vec![line]);
        } else if let Some(last) = blocks.last_mut() {
            last.push(line);
        }
    }
    let first_glonass = blocks
        .iter()
        .find(|b| b[0].starts_with('R'))
        .expect("a GLONASS record");
    assert_eq!(
        first_glonass.len(),
        5,
        "RINEX 3.05 GLONASS record is 5 physical lines (epoch + 4 orbit lines), \
         not the 4-line 3.04 layout; got {first_glonass:?}"
    );
    assert!(
        first_glonass[4].contains(".999999999999e+09"),
        "the 3.05 fourth orbit line carries the gfzrnx 'unavailable' dtaun \
         sentinel, got {:?}",
        first_glonass[4]
    );

    // The fourth orbit line is read: gfzrnx left the status and health flags
    // blank, wrote the unknown-delay value and URAI 15.
    let recs = parse_glonass(&text).expect("parse GLONASS records");
    let r01 = recs
        .iter()
        .find(|r| r.satellite_id.system == GnssSystem::Glonass && r.satellite_id.prn == 1)
        .expect("R01 present");
    assert_eq!(r01.freq_channel, 1, "R01 FDMA channel from orbit-2 field 4");
    assert_eq!(r01.sv_health, 0.0, "R01 health from orbit-1 field 4");
    assert!(r01.gamma_n.is_finite(), "R01 gamma_n parsed");
    assert!(
        r01.toe_utc_j2000_s.is_finite(),
        "R01 epoch parsed (4th orbit line did not corrupt the record stream)"
    );
    assert_eq!(r01.message_frame_time_s, Some(342_000.0));
    assert_eq!(r01.age_days, Some(0.0));
    assert_eq!(r01.status_flags, None);
    assert_eq!(r01.l1_l2_group_delay_field_s, Some(999_999_999.999));
    assert_eq!(r01.l1_l2_group_delay_s(), None);
    assert_eq!(r01.single_frequency_group_delay_s(), None);
    assert_eq!(r01.urai, Some(15.0));
    assert_eq!(r01.health_flags, None);
    assert!(r01.is_healthy());
}

#[test]
fn rtklib_glonass_code_uses_the_rinex_group_delay_field() {
    let store = BroadcastStore::from_nav(&glonass_fixture_text()).expect("GLONASS navigation");
    let satellite = GnssSatelliteId::new(GnssSystem::Glonass, 1).expect("R01");
    let epoch = crate::astro::time::RtklibEpoch::from_civil(2020, 6, 25, 0, 0, 0.0)
        .expect("observation epoch");
    let state = store
        .rtklib_spp_satellite(satellite, epoch, 24_000_000.0)
        .expect("selected GLONASS ephemeris");
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/rtklib_glonass_sentinel.json"
    ))
    .unwrap();
    let bits = u64::from_str_radix(reference["corrected_code_bits"].as_str().unwrap(), 16).unwrap();
    assert_eq!(state.code.to_bits(), bits);
}

#[test]
fn spp_solves_from_broadcast_glonass() {
    use crate::spp::{
        solve, test_support, Corrections, KlobucharCoeffs, Observation, SatModelEnv, SolveInputs,
        SppModelRecipe, SurfaceMet, ELEVATION_MASK_RAD,
    };

    // GLONASS-only store from the RN fixture.
    let store = BroadcastStore::from_nav(&glonass_fixture_text()).expect("parse GLONASS NAV");

    // 2020-06-25 12:00 GPST, mid-day so GLONASS satellites have a near-epoch
    // record. The ionosphere correction is unsupported for GLONASS (no modeled
    // single-frequency carrier), so this geometry-only solve leaves it off.
    let t_rx = 646_358_400.0_f64;
    let sod = 12.0 * SECONDS_PER_HOUR;
    let doy = 177.0;
    let x_true = [3_512_900.0, 780_500.0, 5_248_700.0, 0.0];
    let corr = Corrections::NONE;
    let kl = KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };
    let met = SurfaceMet {
        pressure_hpa: 1013.25,
        temperature_k: 288.15,
        relative_humidity: 0.5,
    };

    let mut sats: Vec<_> = store
        .glonass_records()
        .iter()
        .map(|r| r.satellite_id)
        .collect();
    sats.sort_unstable();
    sats.dedup();
    let mut observations = Vec::new();
    for sat in sats {
        let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
        let env = SatModelEnv {
            eph: &store,
            t_rx_j2000_s: t_rx,
            receive_epoch: None,
            t_rx_second_of_day_s: sod,
            day_of_year: doy,
            corrections: corr,
            met: crate::spp::ModelMet::Stated(met),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        if let Some(m) = test_support::self_consistent_model_for_test(
            &env,
            sat,
            [x_true[0], x_true[1], x_true[2]],
            x_true[3],
            &kl,
        ) {
            if m.el_rad >= ELEVATION_MASK_RAD {
                observations.push(Observation {
                    satellite_id: sat,
                    pseudorange_m: m.p_hat_m,
                });
            }
        }
    }
    assert!(
        observations.len() >= 4,
        "need >=4 visible GLONASS sats, got {}",
        observations.len()
    );

    let mut inputs = SolveInputs {
        observations,
        t_rx_j2000_s: t_rx,
        t_rx_second_of_day_s: sod,
        day_of_year: doy,
        initial_guess: [
            x_true[0] + 1000.0,
            x_true[1] - 1000.0,
            x_true[2] + 1000.0,
            0.0,
        ],
        corrections: corr,
        klobuchar: kl,
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: std::collections::BTreeMap::new(),
        met,
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    };
    // The pseudoranges the default solve predicts at the truth: RTKLIB `satposs`
    // places the satellites and `prange` takes the group delay of each satellite's
    // first record, where the store's own selection can read another record.
    inputs.observations = test_support::estpos_consistent_observations_for_test(
        &store,
        &inputs,
        [x_true[0], x_true[1], x_true[2]],
        &|_| x_true[3],
    );

    let sol = solve(&store, &inputs, true).expect("GLONASS broadcast SPP solve");
    let p = sol.position;
    #[allow(clippy::disallowed_methods)] // literal exponents
    let err =
        ((p.x_m - x_true[0]).powi(2) + (p.y_m - x_true[1]).powi(2) + (p.z_m - x_true[2]).powi(2))
            .sqrt();
    assert!(err < 1.0e-3, "recovered position off by {err} m");
    // A single-system GLONASS solve carries one receiver clock.
    assert_eq!(sol.system_clocks_s.len(), 1, "one GLONASS clock");
    assert_eq!(sol.system_clocks_s[0].0, GnssSystem::Glonass);
}

#[test]
fn beidou_uses_its_own_klobuchar_coefficients() {
    use crate::spp::{
        solve, test_support, Corrections, KlobucharCoeffs, Observation, SatModelEnv, SolveInputs,
        SppModelRecipe, SurfaceMet, ELEVATION_MASK_RAD,
    };

    // BeiDou-only store.
    let store = BroadcastStore::new(
        records()
            .into_iter()
            .filter(|r| r.satellite_id.system == GnssSystem::BeiDou)
            .collect(),
    )
    .expect("valid manual BeiDou broadcast store");
    let t_rx = 646_358_400.0_f64;
    let sod = 12.0 * SECONDS_PER_HOUR;
    let doy = 177.0;
    let x_true = [3_512_900.0, 780_500.0, 5_248_700.0];
    // The broadcast BeiDou Klobuchar-8 set (BDSA/BDSB).
    let bds = KlobucharCoeffs {
        alpha: [1.1180e-08, 2.9800e-08, -4.1720e-07, 6.5570e-07],
        beta: [1.4130e05, -5.2430e05, 1.6380e06, -4.5880e05],
    };
    let met = SurfaceMet {
        pressure_hpa: 1013.25,
        temperature_k: 288.15,
        relative_humidity: 0.5,
    };

    // Synthesize BeiDou observations with the ionosphere applied using the BeiDou
    // coefficients (the delay of the set is that on B1I).
    let mut sats: Vec<_> = store.records().iter().map(|r| r.satellite_id).collect();
    sats.sort_unstable();
    sats.dedup();
    let mut observations = Vec::new();
    for sat in sats {
        let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
        let env = SatModelEnv {
            eph: &store,
            t_rx_j2000_s: t_rx,
            receive_epoch: None,
            t_rx_second_of_day_s: sod,
            day_of_year: doy,
            corrections: Corrections::IONO,
            met: crate::spp::ModelMet::Stated(met),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        let ionosphere = crate::spp::SppIonosphere::BeidouKlobuchar(bds);
        if let Some(m) =
            test_support::self_consistent_model_with_for_test(&env, sat, x_true, 0.0, ionosphere)
        {
            if m.el_rad >= ELEVATION_MASK_RAD {
                observations.push(Observation {
                    satellite_id: sat,
                    pseudorange_m: m.p_hat_m,
                });
            }
        }
    }
    assert!(
        observations.len() >= 4,
        "need >=4 BeiDou sats, got {}",
        observations.len()
    );

    let base = |beidou_klobuchar| SolveInputs {
        observations: observations.clone(),
        t_rx_j2000_s: t_rx,
        t_rx_second_of_day_s: sod,
        day_of_year: doy,
        initial_guess: [
            x_true[0] + 1000.0,
            x_true[1] - 1000.0,
            x_true[2] + 1000.0,
            0.0,
        ],
        corrections: Corrections::IONO,
        // A GPS set without a daytime term: if BeiDou wrongly used it, the synthesized
        // delay would bias the solution.
        klobuchar: KlobucharCoeffs {
            alpha: [0.0; 4],
            beta: [72_000.0, 0.0, 0.0, 0.0],
        },
        beidou_klobuchar,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: std::collections::BTreeMap::new(),
        met,
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    };

    // With the BeiDou coefficients supplied, BeiDou uses them and the truth is
    // recovered (the applied ionosphere matches the synthesized one).
    let sol = solve(&store, &base(Some(bds)), false).expect("BeiDou-native iono solve");
    let p = sol.position;
    #[allow(clippy::disallowed_methods)] // literal exponents
    let err =
        ((p.x_m - x_true[0]).powi(2) + (p.y_m - x_true[1]).powi(2) + (p.z_m - x_true[2]).powi(2))
            .sqrt();
    assert!(
        err < 1.0e-3,
        "with BDSA/BDSB the solve recovers; off by {err} m"
    );

    // Without them, BeiDou falls back to the GPS set, so the modelled
    // ionosphere is missing and the solution is biased - proving the per-system
    // coefficients are actually used.
    let sol0 = solve(&store, &base(None), false).expect("fallback solve");
    let p0 = sol0.position;
    #[allow(clippy::disallowed_methods)] // literal exponents
    let err0 = ((p0.x_m - x_true[0]).powi(2)
        + (p0.y_m - x_true[1]).powi(2)
        + (p0.z_m - x_true[2]).powi(2))
    .sqrt();
    assert!(
        err0 > 0.1,
        "without BeiDou coeffs the unmodelled ionosphere biases the fix; off by {err0} m"
    );
}

/// At midday the GPS set on BeiDou satellites moves this fix by 6.7 cm. The
/// observations hold the delay of the BeiDou set on BeiDou and of the GPS set on GPS
/// satellites, so the solve that takes both sets of the product gives the truth.
#[test]
fn a_solve_takes_the_beidou_set_of_its_product() {
    use crate::spp::{
        solve, test_support, Corrections, KlobucharCoeffs, ModelMet, Observation, PseudorangeCode,
        QzssClock, SatModelEnv, SolveInputs, SppIonosphere, SppModelRecipe, SurfaceMet,
        TroposphereModel, ELEVATION_MASK_RAD,
    };

    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nav/BRDM00DLR_S_20201760000_01D_MN.rnx"
    ))
    .expect("navigation file");
    // The file states no coefficients: the sets of two other broadcast files.
    let sets: String = [
        "GPSA   4.6566e-09  1.4901e-08 -5.9605e-08 -1.1921E-07",
        "GPSB   8.1920e+04  9.8304e+04 -6.5536e+04 -5.2429E+05",
        "BDSA   1.1180e-08  2.9800e-08 -4.1720e-07  6.5570e-07",
        "BDSB   1.4130e+05 -5.2430e+05  1.6380e+06 -4.5880e+05",
    ]
    .iter()
    .map(|line| format!("{line:<60}IONOSPHERIC CORR\n"))
    .collect();
    let end = text.find("END OF HEADER").expect("header");
    let end = text[..end].rfind('\n').expect("header line") + 1;
    let store = BroadcastStore::from_nav(&format!("{}{sets}{}", &text[..end], &text[end..]))
        .expect("store");
    let iono = store.iono_corrections();
    let coeffs = |set: Option<KlobucharAlphaBeta>| {
        let set = set.expect("header set");
        KlobucharCoeffs {
            alpha: set.alpha,
            beta: set.beta,
        }
    };
    let (gps, bds) = (coeffs(iono.gps), coeffs(iono.beidou));
    let t_rx = crate::astro::time::civil::j2000_seconds(2020, 6, 24, 12, 0, 0.0);
    let sod = 12.0 * SECONDS_PER_HOUR;
    // Pecny.
    let x_true = [3_979_316.0, 1_050_312.0, 4_857_067.0];
    let glonass_channels = std::collections::BTreeMap::new();
    let env = SatModelEnv {
        eph: &store,
        t_rx_j2000_s: t_rx,
        receive_epoch: None,
        t_rx_second_of_day_s: sod,
        day_of_year: 176.5,
        corrections: Corrections::IONO,
        met: ModelMet::Stated(SurfaceMet::default()),
        troposphere_model: TroposphereModel::Rtklib,
        glonass_channels: &glonass_channels,
        model: SppModelRecipe::reference(),
        pseudorange_code: PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    let mut satellites: Vec<_> = store.records().iter().map(|r| r.satellite_id).collect();
    satellites.sort_unstable();
    satellites.dedup();
    let mut observations = Vec::new();
    for satellite_id in satellites {
        let set = match satellite_id.system {
            GnssSystem::Gps => SppIonosphere::Klobuchar(gps),
            GnssSystem::BeiDou => SppIonosphere::BeidouKlobuchar(bds),
            _ => continue,
        };
        let Some(model) =
            test_support::self_consistent_model_with_for_test(&env, satellite_id, x_true, 0.0, set)
        else {
            continue;
        };
        if model.el_rad >= ELEVATION_MASK_RAD {
            observations.push(Observation {
                satellite_id,
                pseudorange_m: model.p_hat_m,
            });
        }
    }
    let error_m = |beidou_klobuchar| {
        let inputs = SolveInputs {
            observations: observations.clone(),
            t_rx_j2000_s: t_rx,
            t_rx_second_of_day_s: sod,
            day_of_year: 176.5,
            initial_guess: [x_true[0], x_true[1], x_true[2], 0.0],
            corrections: Corrections::IONO,
            klobuchar: gps,
            beidou_klobuchar,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: std::collections::BTreeMap::new(),
            met: SurfaceMet::default(),
            robust: None,
            pseudorange_code: PseudorangeCode::SingleFrequency,
            qzss_clock: QzssClock::Gps,
            troposphere_model: TroposphereModel::Rtklib,
        };
        let solution = solve(&store, &inputs, false).expect("solve");
        let beidou = solution
            .used_sats
            .iter()
            .filter(|sat| sat.system == GnssSystem::BeiDou);
        assert!(beidou.count() >= 4);
        let p = solution.position;
        crate::astro::math::vec3::norm3([p.x_m - x_true[0], p.y_m - x_true[1], p.z_m - x_true[2]])
    };
    let (product, stated, gps_set) = (error_m(None), error_m(Some(bds)), error_m(Some(gps)));
    assert_eq!(product.to_bits(), stated.to_bits());
    assert!(product < 1.0e-3, "{product} m");
    assert!((gps_set - 0.0672).abs() < 1.0e-3, "{gps_set} m");
}

fn brdc_gop_text() -> String {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nav/BRDC00GOP_R_20210010000_01D_MN.rnx"
    );
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read BRDC00GOP fixture {path}: {e}"))
}

#[test]
fn parses_broadcast_ionosphere_coefficients() {
    // The main fixture carries GPS (and Galileo NeQuick) coefficients but no
    // BeiDou set.
    let esbc = parse_iono_corrections(&fixture_text()).expect("parse ESBC ionosphere header");
    let gps = esbc.gps.expect("ESBC has GPSA/GPSB");
    assert!(
        (gps.alpha[0] - 4.6566e-09).abs() < 1e-19,
        "GPSA a0 {}",
        gps.alpha[0]
    );
    assert!(
        (gps.beta[0] - 8.1920e04).abs() < 1e-3,
        "GPSB b0 {}",
        gps.beta[0]
    );
    let gal = esbc.galileo.expect("ESBC has GAL NeQuick coefficients");
    assert!((gal.ai0 - 2.8250e01).abs() < 1e-10, "GAL ai0 {}", gal.ai0);
    assert!((gal.ai1 - 7.8125e-03).abs() < 1e-12, "GAL ai1 {}", gal.ai1);
    assert!((gal.ai2 - 1.0071e-02).abs() < 1e-12, "GAL ai2 {}", gal.ai2);
    assert!(esbc.beidou.is_none(), "ESBC has no BDSA/BDSB");

    // The BRDC header carries the BeiDou Klobuchar-8 set.
    let brdc = parse_iono_corrections(&brdc_gop_text()).expect("parse BRDC ionosphere header");
    let bds = brdc.beidou.expect("BRDC00GOP has BDSA/BDSB");
    assert!(
        (bds.alpha[0] - 1.1180e-08).abs() < 1e-18,
        "BDSA a0 {}",
        bds.alpha[0]
    );
    assert!(
        (bds.alpha[2] - -4.1720e-07).abs() < 1e-17,
        "BDSA a2 {}",
        bds.alpha[2]
    );
    assert!(
        (bds.beta[0] - 1.4130e05).abs() < 1e-3,
        "BDSB b0 {}",
        bds.beta[0]
    );
    assert!(
        (bds.beta[1] - -5.2430e05).abs() < 1e-3,
        "BDSB b1 {}",
        bds.beta[1]
    );
    assert!(brdc.gps.is_some(), "BRDC00GOP also has GPSA/GPSB");
    assert!(brdc.galileo.is_some(), "BRDC00GOP also has GAL");
}

#[test]
fn broadcast_store_exposes_header_ionosphere_coefficients() {
    // from_nav captures the header coefficients; new() leaves them empty.
    let store = BroadcastStore::from_nav(&brdc_gop_text()).expect("parse BRDC00GOP");
    assert!(
        store.iono_corrections().beidou.is_some(),
        "BeiDou coeffs from header"
    );
    assert!(
        store.iono_corrections().galileo.is_some(),
        "Galileo coeffs from header"
    );

    let bare = BroadcastStore::new(vec![]).expect("empty manual broadcast store");
    assert_eq!(
        bare.iono_corrections(),
        Default::default(),
        "new() has no coeffs"
    );
}

#[test]
fn parses_rinex_v4_body_ionosphere_frames() {
    let text = v4_fixture_text();
    let parsed = parse_iono_corrections(&text).expect("parse v4 ionosphere body frames");
    let gps = parsed.gps.expect("KMS RINEX 4 fixture has GPS ION frame");
    assert!(
        (gps.alpha[0] - 1.024454832077e-08).abs() < 1e-20,
        "GPS alpha0 {}",
        gps.alpha[0]
    );
    assert!(
        (gps.alpha[3] - -1.192092895508e-07).abs() < 1e-19,
        "GPS alpha3 {}",
        gps.alpha[3]
    );
    assert!(
        (gps.beta[0] - 9.6256e04).abs() < 1e-6,
        "GPS beta0 {}",
        gps.beta[0]
    );
    assert!(
        (gps.beta[3] - -5.89824e05).abs() < 1e-5,
        "GPS beta3 {}",
        gps.beta[3]
    );

    let bds = parsed
        .beidou
        .expect("KMS RINEX 4 fixture has BeiDou ION frame");
    assert!(
        (bds.alpha[0] - 2.142041921616e-08).abs() < 1e-20,
        "BDS alpha0 {}",
        bds.alpha[0]
    );
    assert!(
        (bds.alpha[3] - 1.549720764160e-06).abs() < 1e-18,
        "BDS alpha3 {}",
        bds.alpha[3]
    );
    assert!(
        (bds.beta[0] - 1.20832e05).abs() < 1e-6,
        "BDS beta0 {}",
        bds.beta[0]
    );
    assert!(
        (bds.beta[3] - -6.5536e04).abs() < 1e-6,
        "BDS beta3 {}",
        bds.beta[3]
    );

    let gal = parsed
        .galileo
        .expect("KMS RINEX 4 fixture has Galileo ION frame");
    assert!((gal.ai0 - 7.85e01).abs() < 1e-10, "GAL ai0 {}", gal.ai0);
    assert!(
        (gal.ai1 - 5.390625e-01).abs() < 1e-12,
        "GAL ai1 {}",
        gal.ai1
    );
    assert!(
        (gal.ai2 - 2.713012695312e-02).abs() < 1e-14,
        "GAL ai2 {}",
        gal.ai2
    );

    let store = BroadcastStore::from_nav(&text).expect("parse KMS RINEX 4 fixture");
    assert_eq!(store.iono_corrections(), parsed);
}

#[test]
fn parses_a_real_rinex_v4_file() {
    let recs = parse_nav(&v4_fixture_text()).expect("parse v4 NAV fixture");
    let count = |sys| recs.iter().filter(|r| r.satellite_id.system == sys).count();
    let msg = |m| recs.iter().filter(|r| r.message == m).count();

    // Supported Keplerian records only: GPS LNAV, QZSS LNAV, Galileo I/NAV +
    // F/NAV, BeiDou D1 + D2. GLONASS (FDMA), SBAS, STO and ION frames are
    // skipped.
    assert_eq!(count(GnssSystem::Gps), 30, "GPS LNAV count");
    assert_eq!(count(GnssSystem::Qzss), 1, "QZSS LNAV count");
    assert_eq!(count(GnssSystem::Galileo), 108, "Galileo count");
    assert_eq!(count(GnssSystem::BeiDou), 36, "BeiDou count");
    assert_eq!(recs.len(), 175, "only G/J/E/C are parsed");
    assert_eq!(
        count(GnssSystem::Glonass) + count(GnssSystem::Sbas),
        0,
        "GLONASS/SBAS must be skipped"
    );

    // Message type comes from the v4 marker token.
    assert_eq!(msg(NavMessage::GpsLnav), 30);
    assert_eq!(msg(NavMessage::QzssLnav), 1);
    assert_eq!(msg(NavMessage::GalileoInav), 55);
    assert_eq!(msg(NavMessage::GalileoFnav), 53);
    assert_eq!(msg(NavMessage::BeidouD1), 33);
    assert_eq!(msg(NavMessage::BeidouD2), 3);

    // Parsed records evaluate to physical orbit radii (parser-to-evaluator sanity
    // on real v4 bytes), MEO/IGSO/GEO bands across the constellations.
    for sys in [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou] {
        let r = recs.iter().find(|r| r.satellite_id.system == sys).unwrap();
        let st = satellite_state(
            &r.elements,
            &r.clock,
            &r.constants(),
            r.elements.toe_sow,
            r.broadcast_clock_group_delay_s(),
            crate::rinex_nav::is_beidou_geo(r.satellite_id),
        )
        .expect("valid parsed v4 broadcast record");
        let p = st.orbit.position().expect("valid orbit position");
        let radius_km = (p.x_m * p.x_m + p.y_m * p.y_m + p.z_m * p.z_m).sqrt() / 1000.0;
        assert!(
            (20_000.0..50_000.0).contains(&radius_km),
            "{sys:?} v4 radius {radius_km} km out of band"
        );
    }
}

#[test]
fn parses_gps_galileo_and_beidou_records() {
    let recs = records();
    let count = |sys| recs.iter().filter(|r| r.satellite_id.system == sys).count();
    let gps = count(GnssSystem::Gps);
    let gal = count(GnssSystem::Galileo);
    let bds = count(GnssSystem::BeiDou);
    // The committed fixture is filtered to GPS + Galileo + BeiDou.
    assert_eq!(gps, 257, "GPS record count");
    assert_eq!(gal, 1602, "Galileo record count");
    assert_eq!(bds, 357, "BeiDou record count");
    assert_eq!(
        recs.len(),
        gps + gal + bds,
        "only GPS+Galileo+BeiDou are returned"
    );
}

#[test]
fn gps_record_fields_are_in_range() {
    let recs = records();
    let g01 = recs
        .iter()
        .find(|r| {
            r.satellite_id == GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite id")
        })
        .expect("a G01 record");

    assert_eq!(g01.message, NavMessage::GpsLnav);
    assert_eq!(g01.week, 2111, "GPS week 2111 for this product");
    // GPS semi-major axis ~26560 km => sqrt(a) ~ 5153.6 sqrt(m).
    assert!(
        (5100.0..5200.0).contains(&g01.elements.sqrt_a),
        "sqrt_a {}",
        g01.elements.sqrt_a
    );
    assert!(
        (0.0..0.05).contains(&g01.elements.e),
        "e {}",
        g01.elements.e
    );
    // For this record the clock and ephemeris reference epochs coincide.
    assert_eq!(g01.clock.toc_sow, g01.elements.toe_sow);
    assert_eq!(g01.sv_health, 0.0, "G01 is healthy");
    assert!(
        g01.group_delays
            .get(BroadcastGroupDelayTerm::GpsTgd)
            .expect("GPS TGD")
            .abs()
            < 1.0e-6,
        "TGD is a small delay"
    );
}

#[test]
fn galileo_messages_are_classified() {
    let recs = records();
    let gal: Vec<_> = recs
        .iter()
        .filter(|r| r.satellite_id.system == GnssSystem::Galileo)
        .collect();
    let inav = gal
        .iter()
        .filter(|r| r.message == NavMessage::GalileoInav)
        .count();
    let fnav = gal
        .iter()
        .filter(|r| r.message == NavMessage::GalileoFnav)
        .count();
    assert_eq!(inav, 821, "Galileo I/NAV record count");
    assert_eq!(fnav, 781, "Galileo F/NAV record count");
    assert_eq!(inav + fnav, gal.len(), "every Galileo record is classified");
}

#[test]
fn galileo_inav_uses_e5b_e1_bgd_for_clock() {
    use crate::spp::EphemerisSource;

    const BGD_E5A_E1_S: f64 = 1.0e-8;
    const BGD_E5B_E1_S: f64 = 2.5e-8;

    let mut lines = e01_lines();
    lines[5] = replace_orbit_field(&lines[5], 1, "1.000000000000e+00");
    lines[6] = replace_orbit_field(&lines[6], 2, "1.000000000000e-08");
    lines[6] = replace_orbit_field(&lines[6], 3, "2.500000000000e-08");
    let text = nav_text(&lines);

    let recs = parse_nav(&text).expect("parse Galileo I/NAV record");
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].message, NavMessage::GalileoInav);
    assert_eq!(
        recs[0]
            .group_delays
            .get(BroadcastGroupDelayTerm::GalileoBgdE5aE1)
            .expect("Galileo BGD E5a/E1")
            .to_bits(),
        BGD_E5A_E1_S.to_bits(),
        "Galileo BGD E5a/E1 must be preserved"
    );
    assert_eq!(
        recs[0]
            .group_delays
            .get(BroadcastGroupDelayTerm::GalileoBgdE5bE1)
            .expect("Galileo BGD E5b/E1")
            .to_bits(),
        BGD_E5B_E1_S.to_bits(),
        "Galileo BGD E5b/E1 must be preserved"
    );
    assert!(
        (recs[0].broadcast_clock_group_delay_s() - BGD_E5B_E1_S).abs() < 1.0e-20,
        "I/NAV must use BGD E5b/E1"
    );

    let store = BroadcastStore::from_nav(&text).expect("default Galileo store");
    let rec = &store.records()[0];
    // A minute after toe: RTKLIB `seleph` uses a Galileo record only after its toe.
    let t = toe_as_j2000_s(rec) + 60.0;
    let (_, clock_s) = store
        .position_clock_at_j2000_s(rec.satellite_id, t)
        .expect("I/NAV record evaluates after toe");
    let inav_state = satellite_state(
        &rec.elements,
        &rec.clock,
        &rec.constants(),
        rec.elements.toe_sow + 60.0,
        BGD_E5B_E1_S,
        false,
    )
    .expect("valid Galileo I/NAV broadcast state");
    // The store's clock is the one RTKLIB `satposs` returns, polynomial plus relativity
    // and no BGD (`eph2pos`: "without code bias (tgd or bgd)"). This test once required
    // the BGD in it; the I/NAV BGD choice now lives in the single-frequency group delay,
    // and the clock less that delay is the single-frequency `dt_clock_total_s` bit for
    // bit.
    assert_eq!(
        clock_s.to_bits(),
        (inav_state.clock.dt_clock_poly_s + inav_state.clock.dt_rel_s).to_bits(),
        "store clock is the satposs clock, without BGD"
    );
    let group_delay_s = store
        .single_frequency_group_delay_s(rec.satellite_id, t)
        .expect("I/NAV group delay");
    assert_eq!(
        group_delay_s.to_bits(),
        BGD_E5B_E1_S.to_bits(),
        "store group delay must be the I/NAV BGD"
    );
    assert_ne!(
        group_delay_s.to_bits(),
        BGD_E5A_E1_S.to_bits(),
        "the F/NAV BGD is not the I/NAV user's"
    );
    assert_eq!(
        (clock_s - group_delay_s).to_bits(),
        inav_state.clock.dt_clock_total_s.to_bits(),
        "clock less the group delay is the I/NAV single-frequency clock"
    );
}

#[test]
fn galileo_fnav_source_bit_uses_e5a_e1_bgd_for_clock() {
    const BGD_E5A_E1_S: f64 = 1.0e-8;
    const BGD_E5B_E1_S: f64 = 2.5e-8;

    let mut lines = e01_lines();
    lines[5] = replace_orbit_field(&lines[5], 1, "2.000000000000e+00");
    lines[6] = replace_orbit_field(&lines[6], 2, "1.000000000000e-08");
    lines[6] = replace_orbit_field(&lines[6], 3, "2.500000000000e-08");
    let text = nav_text(&lines);

    let recs = parse_nav(&text).expect("parse Galileo F/NAV record");
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].message, NavMessage::GalileoFnav);
    assert!(
        (recs[0].broadcast_clock_group_delay_s() - BGD_E5A_E1_S).abs() < 1.0e-20,
        "F/NAV must use BGD E5a/E1"
    );

    let store = BroadcastStore::from_nav(&text).expect("default Galileo store");
    assert!(
        store.records().is_empty(),
        "default store must still exclude Galileo F/NAV records"
    );
    assert_ne!(
        recs[0].broadcast_clock_group_delay_s().to_bits(),
        BGD_E5B_E1_S.to_bits(),
        "F/NAV source bit must not select the I/NAV BGD"
    );
}

#[test]
fn beidou_record_preserves_tgd1_and_tgd2_terms() {
    const TGD1_S: f64 = -3.25e-9;
    const TGD2_S: f64 = 7.75e-9;

    let mut lines = satellite_lines(G01_LINES, "C19");
    lines[6] = replace_orbit_field(&lines[6], 2, "-3.250000000000e-09");
    lines[6] = replace_orbit_field(&lines[6], 3, "7.750000000000e-09");
    let text = nav_text(&lines);

    let recs = parse_nav(&text).expect("parse BeiDou record");
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].message, NavMessage::BeidouD1);
    assert_eq!(
        recs[0]
            .group_delays
            .get(BroadcastGroupDelayTerm::BeidouTgd1)
            .expect("BeiDou TGD1")
            .to_bits(),
        TGD1_S.to_bits()
    );
    assert_eq!(
        recs[0]
            .group_delays
            .get(BroadcastGroupDelayTerm::BeidouTgd2)
            .expect("BeiDou TGD2")
            .to_bits(),
        TGD2_S.to_bits()
    );
    assert_eq!(
        recs[0].broadcast_clock_group_delay_s().to_bits(),
        TGD1_S.to_bits(),
        "default broadcast-clock path keeps prior TGD1 behavior"
    );
}

#[test]
fn parsed_records_evaluate_to_physical_orbit_radii() {
    let recs = records();
    // Evaluate each constellation's first record at its toe and check the ECEF
    // radius is in the expected MEO band (parser-to-evaluator sanity).
    for (system, lo_km, hi_km) in [
        (GnssSystem::Gps, 25_000.0, 27_500.0),
        (GnssSystem::Galileo, 29_000.0, 30_500.0),
    ] {
        let r = recs
            .iter()
            .find(|r| r.satellite_id.system == system)
            .expect("a record");
        let state = satellite_state(
            &r.elements,
            &r.clock,
            &r.constants(),
            r.elements.toe_sow,
            r.broadcast_clock_group_delay_s(),
            false,
        )
        .expect("valid parsed broadcast record");
        let p = state.orbit.position().expect("valid orbit position");
        let radius_km = (p.x_m * p.x_m + p.y_m * p.y_m + p.z_m * p.z_m).sqrt() / 1000.0;
        assert!(
            (lo_km..hi_km).contains(&radius_km),
            "{system:?} radius {radius_km} km out of band"
        );
    }
}

#[test]
fn spp_solves_from_broadcast_gps() {
    use crate::spp::{
        solve, test_support, Corrections, KlobucharCoeffs, Observation, SatModelEnv, SolveInputs,
        SppModelRecipe, SurfaceMet, ELEVATION_MASK_RAD,
    };

    // GPS-only store (avoids any Galileo I/NAV vs F/NAV selection ambiguity).
    let store = BroadcastStore::new(
        records()
            .into_iter()
            .filter(|r| r.satellite_id.system == GnssSystem::Gps)
            .collect(),
    )
    .expect("valid manual GPS broadcast store");

    // 2020-06-25 12:00 GPST (DOY 177 noon), as a J2000 second; mid-day so every
    // GPS satellite has a near-toe record.
    let t_rx = 646_358_400.0_f64;
    let sod = 12.0 * SECONDS_PER_HOUR;
    let doy = 177.0;
    // A true receiver on the ground near the ESBC station (Esbjerg, Denmark).
    let x_true = [3_512_900.0, 780_500.0, 5_248_700.0, 0.0];
    let corr = Corrections::NONE;
    let kl = KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };
    let met = SurfaceMet {
        pressure_hpa: 1013.25,
        temperature_k: 288.15,
        relative_humidity: 0.5,
    };

    // Synthesize one pseudorange per visible GPS satellite with the same forward
    // model the solver inverts, so the true state is the zero-residual solution.
    let mut sats: Vec<_> = store.records().iter().map(|r| r.satellite_id).collect();
    sats.sort_unstable();
    sats.dedup();
    let mut observations = Vec::new();
    for sat in sats {
        let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
        let env = SatModelEnv {
            eph: &store,
            t_rx_j2000_s: t_rx,
            receive_epoch: None,
            t_rx_second_of_day_s: sod,
            day_of_year: doy,
            corrections: corr,
            met: crate::spp::ModelMet::Stated(met),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        if let Some(m) = test_support::self_consistent_model_for_test(
            &env,
            sat,
            [x_true[0], x_true[1], x_true[2]],
            x_true[3],
            &kl,
        ) {
            if m.el_rad >= ELEVATION_MASK_RAD {
                observations.push(Observation {
                    satellite_id: sat,
                    pseudorange_m: m.p_hat_m,
                });
            }
        }
    }
    assert!(
        observations.len() >= 4,
        "need >=4 visible GPS sats, got {}",
        observations.len()
    );

    let inputs = SolveInputs {
        observations,
        t_rx_j2000_s: t_rx,
        t_rx_second_of_day_s: sod,
        day_of_year: doy,
        initial_guess: [
            x_true[0] + 1000.0,
            x_true[1] - 1000.0,
            x_true[2] + 1000.0,
            0.0,
        ],
        corrections: corr,
        klobuchar: kl,
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: std::collections::BTreeMap::new(),
        met,
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    };

    let sol = solve(&store, &inputs, true).expect("broadcast SPP solve");
    let p = sol.position;
    #[allow(clippy::disallowed_methods)] // literal exponents
    let err =
        ((p.x_m - x_true[0]).powi(2) + (p.y_m - x_true[1]).powi(2) + (p.z_m - x_true[2]).powi(2))
            .sqrt();
    assert!(err < 1.0e-3, "recovered position off by {err} m");
}

#[test]
fn rejects_a_non_navigation_header() {
    // Header labels are read from columns 61-80, where the RINEX tables place them.
    let bogus = &format!(
        "{}{}",
        header_record(
            "     3.05           OBSERVATION DATA    M",
            "RINEX VERSION / TYPE"
        ),
        header_record("", "END OF HEADER")
    );
    assert!(matches!(
        parse_nav(bogus),
        Err(NavParseError::UnsupportedHeader(_))
    ));
}

#[test]
fn reports_missing_header_end() {
    let truncated =
        "     3.05           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n";
    assert_eq!(parse_nav(truncated), Err(NavParseError::MissingHeaderEnd));
}

#[test]
fn parse_glonass_rejects_a_non_navigation_header() {
    let bogus = &format!(
        "{}{}",
        header_record(
            "     3.05           OBSERVATION DATA    M",
            "RINEX VERSION / TYPE"
        ),
        header_record("", "END OF HEADER")
    );
    assert!(matches!(
        parse_glonass(bogus),
        Err(NavParseError::UnsupportedHeader(_))
    ));
}

#[test]
fn parse_glonass_reports_missing_header_end() {
    let truncated =
        "     3.05           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n";
    assert_eq!(
        parse_glonass(truncated),
        Err(NavParseError::MissingHeaderEnd)
    );
}

// An exact GPS LNAV record block copied from the committed fixture (the v3 parser
// is already proven on this data), reused to build inline v3 and v4 inputs so the
// v4 path can be cross-checked against the v3 result. Continuation lines keep
// their fixed-column leading spaces.
const G01_LINES: &[&str] = &[
    "G01 2020 06 25 04 00 00 1.604342833161e-05 7.048583938740e-12 0.000000000000e+00",
    "     5.800000000000e+01-3.968750000000e+01 4.304822170265e-09 6.342094507864e-01",
    "    -2.177432179451e-06 1.000394229777e-02 1.937150955200e-06 5.153707128525e+03",
    "     3.600000000000e+05-1.508742570877e-07 2.572838528869e+00 1.359730958939e-07",
    "     9.806518601091e-01 3.539687500000e+02 7.941703015008e-01-8.384634967987e-09",
    "    -5.714523747137e-11 1.000000000000e+00 2.111000000000e+03 0.000000000000e+00",
    "     2.000000000000e+00 0.000000000000e+00 5.122274160385e-09 5.800000000000e+01",
    "     3.561060000000e+05 4.000000000000e+00",
];

// An exact Galileo record block whose data-source word (orbit-5 field 2 = 258,
// source bit 1 set) infers F/NAV under the v3 rule, used to show the v4 marker
// token is authoritative over that inference.
const E01_LINES: &[&str] = &[
    "E01 2020 06 24 23 30 00-8.846927667037e-04-7.972289495228e-12 0.000000000000e+00",
    "     6.100000000000e+01 1.865625000000e+01 2.656539226950e-09-1.832282909549e+00",
    "     8.568167686462e-07 9.650341235101e-05 1.049041748047e-05 5.440602037430e+03",
    "     3.438000000000e+05 1.862645149231e-09 2.123282284601e-01-1.452863216400e-07",
    "     9.828296477370e-01 1.298750000000e+02-2.778709093141e+00-5.216288707934e-09",
    "    -6.996720012901e-10 2.580000000000e+02 2.111000000000e+03",
    "     3.120000000000e+00 0.000000000000e+00-1.862645149231e-09 0.000000000000e+00",
    "     3.445400000000e+05",
];

const R01_GLONASS_LINES: &[&str] = &[
    "R01 2020 06 24 23 15 00 6.355904042721e-05 0.000000000000e+00 3.420000000000e+05",
    "     1.090894238281e+04 1.407806396484e+00-1.862645149231e-09 0.000000000000e+00",
    "    -2.885726074219e+03 2.795855522156e+00-0.000000000000e+00 1.000000000000e+00",
    "     2.288353955078e+04-3.169984817505e-01-2.793967723846e-09 0.000000000000e+00",
];

const V4_NAV_HEADER: &str =
    "     4.00           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n\
     XXX                                                         END OF HEADER\n";

const V3_NAV_HEADER: &str =
    "     3.05           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n\
     XXX                                                         END OF HEADER\n";

fn join(lines: &[&str]) -> String {
    let mut s = lines.join("\n");
    s.push('\n');
    s
}

fn gps_nav_text_with_epoch_field(start: usize, end: usize, value: &str) -> String {
    let mut lines: Vec<String> = G01_LINES.iter().map(ToString::to_string).collect();
    lines[0].replace_range(start..end, value);

    let mut text = String::from(V3_NAV_HEADER);
    for line in lines {
        text.push_str(&line);
        text.push('\n');
    }
    text
}

fn gps_nav_text_with_month(month: &str) -> String {
    gps_nav_text_with_epoch_field(9, 11, month)
}

/// A RINEX 3.04 file of GLONASS records in the four-line layout of `R01_GLONASS_LINES`.
/// These tests once used a 3.05 header; RINEX 3.05 added a fourth broadcast-orbit line to
/// the GLONASS record, which these records do not carry, and the strict reader refuses a
/// 3.05 record without it.
fn glonass_text(lines: &[String]) -> String {
    nav_text_with_version("3.04", lines)
}

fn r01_glonass_lines() -> Vec<String> {
    R01_GLONASS_LINES.iter().map(ToString::to_string).collect()
}

fn nav_text_with_version(version: &str, lines: &[String]) -> String {
    let mut text = format!(
        "{version:>9}           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n\
     XXX                                                         END OF HEADER\n"
    );
    for line in lines {
        text.push_str(line);
        text.push('\n');
    }
    text
}

fn nav_text(lines: &[String]) -> String {
    nav_text_with_version("3.05", lines)
}

fn g01_lines() -> Vec<String> {
    G01_LINES.iter().map(ToString::to_string).collect()
}

fn e01_lines() -> Vec<String> {
    E01_LINES.iter().map(ToString::to_string).collect()
}

fn satellite_lines(template: &[&str], token: &str) -> Vec<String> {
    assert_eq!(token.len(), 3);
    let mut lines: Vec<String> = template.iter().map(ToString::to_string).collect();
    lines[0].replace_range(0..3, token);
    lines
}

fn replace_orbit_field(line: &str, field_index: usize, value: &str) -> String {
    let ranges = [(4, 23), (23, 42), (42, 61), (61, 80)];
    let (start, end) = ranges[field_index];
    let field = format!("{value:>width$}", width = end - start);
    let mut out = format!("{line:<80}");
    out.replace_range(start..end, &field);
    out
}

fn blank_orbit_field(line: &str, field_index: usize) -> String {
    let ranges = [(4, 23), (23, 42), (42, 61), (61, 80)];
    let (start, end) = ranges[field_index];
    let mut out = format!("{line:<80}");
    out.replace_range(start..end, "                   ");
    out
}

fn d19_12(value: f64) -> String {
    let mut out = String::new();
    write::push_d19_12(&mut out, value);
    out
}

fn cnav_orbit_line(values: [Option<f64>; 4]) -> String {
    let mut line = String::from("    ");
    for value in values {
        match value {
            Some(value) => line.push_str(&d19_12(value)),
            None => line.push_str("                   "),
        }
    }
    line
}

fn cnav_clock_line(sat: &str, af0: f64) -> String {
    let mut line = format!("{sat:<3} 2020 06 25 04 00 00");
    line.push_str(&d19_12(af0));
    line.push_str(&d19_12(7.0e-12));
    line.push_str(&d19_12(0.0));
    line
}

fn cnav_lines_with_clock(sat: &str, af0: f64) -> Vec<String> {
    vec![
        cnav_clock_line(sat, af0),
        cnav_orbit_line([
            Some(0.125),
            Some(-39.6875),
            Some(4.304822170265e-9),
            Some(0.6342094507864),
        ]),
        cnav_orbit_line([
            Some(-2.177432179451e-6),
            Some(0.01000394229777),
            Some(1.9371509552e-6),
            Some(5153.707128525),
        ]),
        cnav_orbit_line([
            Some(360_000.0),
            Some(-1.508742570877e-7),
            Some(2.572838528869),
            Some(1.359730958939e-7),
        ]),
        cnav_orbit_line([
            Some(0.9806518601091),
            Some(353.96875),
            Some(0.7941703015008),
            Some(-8.384634967987e-9),
        ]),
        cnav_orbit_line([
            Some(-5.714523747137e-11),
            Some(1.0e-18),
            Some(0.0),
            Some(2.0),
        ]),
        cnav_orbit_line([Some(1.0), Some(0.0), Some(5.122274160385e-9), Some(4.0)]),
        cnav_orbit_line([Some(1.0e-9), Some(2.0e-9), Some(3.0e-9), Some(4.0e-9)]),
        cnav_orbit_line([Some(356_106.0), Some(2111.0), Some(5.0), None]),
    ]
}

fn cnav_lines(sat: &str) -> Vec<String> {
    cnav_lines_with_clock(sat, 2.0e-4)
}

fn cnv2_lines(sat: &str) -> Vec<String> {
    let mut lines = cnav_lines_with_clock(sat, 3.0e-4);
    lines[8] = cnav_orbit_line([Some(6.0e-9), Some(7.0e-9), None, None]);
    lines.push(cnav_orbit_line([
        Some(356_106.0),
        Some(2111.0),
        Some(1.0),
        None,
    ]));
    lines
}

fn push_owned_lines(out: &mut String, lines: &[String]) {
    for line in lines {
        out.push_str(line);
        out.push('\n');
    }
}

fn find_record(
    records: &[BroadcastRecord],
    system: GnssSystem,
    prn: u8,
    message: NavMessage,
) -> &BroadcastRecord {
    let sat = GnssSatelliteId::new(system, prn).expect("valid satellite id");
    records
        .iter()
        .find(|record| record.satellite_id == sat && record.message == message)
        .unwrap_or_else(|| panic!("missing {sat} {message:?} record"))
}

fn cnav_rates_from_record(record: &BroadcastRecord) -> CnavRates {
    let cnav = record.cnav.expect("CNAV extension");
    CnavRates {
        adot_m_s: cnav.adot_m_s,
        delta_n0_dot_rad_s2: cnav.delta_n0_dot_rad_s2,
    }
}

fn distance_m(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn cnav_record_from_legacy(
    mut record: BroadcastRecord,
    system: GnssSystem,
    prn: u8,
    message: NavMessage,
) -> BroadcastRecord {
    record.satellite_id = GnssSatelliteId::new(system, prn).expect("valid satellite id");
    record.message = message;
    // A RINEX 4 CNAV record carries no issue of data and no fit interval.
    record.issue_of_data = None;
    record.stated = StatedNavFields::default();
    record.group_delays = BroadcastGroupDelays::cnav(
        record.group_delays.gps_tgd_s,
        Some(0.0),
        Some(0.0),
        Some(0.0),
        Some(0.0),
        None,
        None,
    );
    record.cnav = Some(CnavParameters {
        adot_m_s: 0.0,
        delta_n0_dot_rad_s2: 0.0,
        top: record.toe,
        ura_ed_index: 0,
        ura_ned0_index: 0,
        ura_ned1_index: 0,
        ura_ned2_index: 0,
        transmission_time_sow: record.elements.toe_sow,
        flags: None,
    });
    record.sv_accuracy_m = cnav_ura_nominal_m(0);
    record.fit_interval_s = None;
    record
}

fn synthetic_spp_inputs(store: &BroadcastStore) -> crate::spp::SolveInputs {
    use crate::spp::{
        test_support, Corrections, KlobucharCoeffs, Observation, SatModelEnv, SolveInputs,
        SppModelRecipe, SurfaceMet, ELEVATION_MASK_RAD,
    };

    let t_rx = 646_358_400.0_f64;
    let sod = 12.0 * SECONDS_PER_HOUR;
    let doy = 177.0;
    let x_true = [3_512_900.0, 780_500.0, 5_248_700.0, 0.0];
    let corrections = Corrections::NONE;
    let klobuchar = KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };
    let met = SurfaceMet {
        pressure_hpa: 1013.25,
        temperature_k: 288.15,
        relative_humidity: 0.5,
    };

    let mut sats: Vec<_> = store
        .records()
        .iter()
        .filter(|record| record.satellite_id.system == GnssSystem::Gps)
        .map(|record| record.satellite_id)
        .collect();
    sats.sort_unstable();
    sats.dedup();

    let mut observations = Vec::new();
    for sat in sats {
        let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
        let env = SatModelEnv {
            eph: store,
            t_rx_j2000_s: t_rx,
            receive_epoch: None,
            t_rx_second_of_day_s: sod,
            day_of_year: doy,
            corrections,
            met: crate::spp::ModelMet::Stated(met),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        if let Some(model) = test_support::self_consistent_model_for_test(
            &env,
            sat,
            [x_true[0], x_true[1], x_true[2]],
            x_true[3],
            &klobuchar,
        ) {
            if model.el_rad >= ELEVATION_MASK_RAD {
                observations.push(Observation {
                    satellite_id: sat,
                    pseudorange_m: model.p_hat_m,
                });
            }
        }
    }
    assert!(
        observations.len() >= 4,
        "need >=4 visible GPS observations, got {}",
        observations.len()
    );

    SolveInputs {
        observations,
        t_rx_j2000_s: t_rx,
        t_rx_second_of_day_s: sod,
        day_of_year: doy,
        initial_guess: [
            x_true[0] + 1000.0,
            x_true[1] - 1000.0,
            x_true[2] + 1000.0,
            0.0,
        ],
        corrections,
        klobuchar,
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: std::collections::BTreeMap::new(),
        met,
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    }
}

fn assert_spp_solution_bits_eq(
    left: &crate::spp::ReceiverSolution,
    right: &crate::spp::ReceiverSolution,
) {
    assert_eq!(left.position.x_m.to_bits(), right.position.x_m.to_bits());
    assert_eq!(left.position.y_m.to_bits(), right.position.y_m.to_bits());
    assert_eq!(left.position.z_m.to_bits(), right.position.z_m.to_bits());
    assert_eq!(left.geodetic, right.geodetic);
    assert_eq!(left.rx_clock_s.to_bits(), right.rx_clock_s.to_bits());
    assert_eq!(left.system_clocks_s.len(), right.system_clocks_s.len());
    for ((left_system, left_clock), (right_system, right_clock)) in left
        .system_clocks_s
        .iter()
        .zip(right.system_clocks_s.iter())
    {
        assert_eq!(left_system, right_system);
        assert_eq!(left_clock.to_bits(), right_clock.to_bits());
    }
    assert_eq!(left.dop, right.dop);
    assert_eq!(
        left.residuals_m
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        right
            .residuals_m
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(left.used_sats, right.used_sats);
    assert_eq!(left.rejected_sats, right.rejected_sats);
    assert_eq!(left.metadata, right.metadata);
}

fn replace_fourth_orbit_field(line: &str, value: &str) -> String {
    assert_eq!(line.len(), 80);
    let field = format!("{value:>19}");
    assert_eq!(field.len(), 19);
    let mut out = line.to_string();
    out.replace_range(61..80, &field);
    out
}

fn nav_text_with_header_line(header_line: &str) -> String {
    format!(
        "     3.05           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n\
{header_line}\n\
     XXX                                                         END OF HEADER\n{}",
        join(G01_LINES)
    )
}

#[test]
fn parse_glonass_valid_nav_without_glonass_records_is_empty() {
    let recs = parse_glonass(&nav_text(&g01_lines())).expect("valid non-GLONASS NAV");
    assert!(recs.is_empty());
}

#[test]
fn glonass_missing_health_is_bad_field() {
    let mut lines = r01_glonass_lines();
    lines[1] = replace_fourth_orbit_field(&lines[1], "");

    let err = parse_glonass(&glonass_text(&lines))
        .expect_err("missing GLONASS health must not default to healthy");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "R01".to_string(),
            field: "health",
        }
    );
}

#[test]
fn glonass_bad_frequency_channel_is_bad_field() {
    let mut lines = r01_glonass_lines();
    lines[2] = replace_fourth_orbit_field(&lines[2], "not-a-number");

    let err = parse_glonass(&glonass_text(&lines))
        .expect_err("bad GLONASS frequency channel must not default to channel 0");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "R01".to_string(),
            field: "frequency channel",
        }
    );
}

#[test]
fn glonass_nonintegral_frequency_channel_is_bad_field() {
    let mut lines = r01_glonass_lines();
    lines[2] = replace_fourth_orbit_field(&lines[2], "1.5");

    let err = parse_glonass(&glonass_text(&lines))
        .expect_err("fractional GLONASS frequency channel must be a bad field");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "R01".to_string(),
            field: "frequency channel",
        }
    );
}

/// A whole-number channel outside the `-7..=6` FDMA allocation is the value the
/// record states, and the record is kept with it, as RTKLIB keeps it. Refusing
/// it discarded every GLONASS ephemeris in the file. The allocation is checked
/// where a carrier is resolved, not here.
#[test]
fn glonass_frequency_channel_outside_the_allocation_is_kept() {
    for (value, channel) in [("-8", -8), ("7", 7), ("13", 13)] {
        let mut lines = r01_glonass_lines();
        lines[2] = replace_fourth_orbit_field(&lines[2], value);

        let recs = parse_glonass(&glonass_text(&lines))
            .unwrap_or_else(|err| panic!("channel {value} is a stated integer: {err}"));
        assert_eq!(recs[0].freq_channel, channel, "channel {value}");
    }
}

/// A channel that is not a whole number fitting the record's integer field is
/// still a bad field.
#[test]
fn glonass_frequency_channel_beyond_the_integer_field_is_bad_field() {
    let mut lines = r01_glonass_lines();
    lines[2] = replace_fourth_orbit_field(&lines[2], "3.000000000000e+09");

    let err = parse_glonass(&glonass_text(&lines))
        .expect_err("a channel beyond i32 is not a channel the record can hold");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "R01".to_string(),
            field: "frequency channel",
        }
    );
}

/// The extended slot `R28` with the channel `7` real IGS products give it: the
/// record is read, the channel kept, and the store's channel map carries it
/// beside R01's. Resolving a carrier from it is the consumer's check.
#[test]
fn extended_slot_r28_with_channel_7_is_read_and_kept() {
    let mut lines = r01_glonass_lines();
    let mut r28 = satellite_lines(R01_GLONASS_LINES, "R28");
    r28[2] = replace_fourth_orbit_field(&r28[2], "7");
    lines.extend(r28);

    let recs = parse_glonass(&glonass_text(&lines)).expect("R28 with channel 7 parses");
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[1].satellite_id.to_string(), "R28");
    assert_eq!(recs[1].freq_channel, 7);

    let store = BroadcastStore::from_nav(&glonass_text(&lines)).expect("GLONASS NAV parses");
    let channels = store.glonass_frequency_channels();
    assert_eq!(channels.get(&1).copied(), Some(1));
    assert_eq!(channels.get(&28).copied(), Some(7));
    assert_eq!(
        crate::frequencies::rinex_band_frequency_hz(GnssSystem::Glonass, '1', Some(7)),
        None,
        "channel 7 is outside the FDMA allocation, so no carrier is resolved"
    );
}

#[test]
fn glonass_integral_frequency_channel_parses() {
    let mut lines = r01_glonass_lines();
    lines[2] = replace_fourth_orbit_field(&lines[2], "-7");

    let recs = parse_glonass(&glonass_text(&lines)).expect("valid GLONASS frequency channel");
    assert_eq!(recs[0].freq_channel, -7);
}

#[test]
fn unrepresentable_glonass_nav_slots_are_skipped_not_rejected() {
    // `R00` is not a satellite token - the slot range is 01..99 - so it is
    // skipped rather than rejecting the whole file. A real R01 record alongside
    // it still loads.
    let mut lines = satellite_lines(R01_GLONASS_LINES, "R00");
    lines.extend(r01_glonass_lines());

    let store = BroadcastStore::from_nav(&glonass_text(&lines))
        .unwrap_or_else(|err| panic!("slot R00 must be skipped, not reject the file: {err}"));
    assert_eq!(
        store.glonass_records().len(),
        1,
        "only the representable R01 record is kept alongside R00"
    );
    assert_eq!(
        store.glonass_records()[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Glonass, 1).expect("valid satellite id"),
        "kept record is R01 (with R00 skipped)"
    );
}

#[test]
fn extended_glonass_nav_slots_are_retained_with_their_own_data() {
    // R28 is an extended GLONASS slot that real BKG/IGS broadcast-nav files
    // carry, and R99 is the top of the slot-token range. Both are ordinary
    // satellite tokens and must be kept with their own ephemeris and channel,
    // alongside R01.
    for slot in [28u8, 99] {
        let token = format!("R{slot:02}");
        let mut lines = satellite_lines(R01_GLONASS_LINES, &token);
        lines.extend(r01_glonass_lines());

        let store = BroadcastStore::from_nav(&glonass_text(&lines))
            .unwrap_or_else(|err| panic!("slot {token} must load: {err}"));
        let records = store.glonass_records();
        assert_eq!(records.len(), 2, "{token} is kept alongside R01");

        let extended = records
            .iter()
            .find(|r| r.satellite_id.prn == slot)
            .unwrap_or_else(|| panic!("{token} record present"));
        assert_eq!(extended.satellite_id.system, GnssSystem::Glonass);
        assert_eq!(extended.satellite_id.to_string(), token);
        // Its own values, read from its own record - not a neighbour's.
        assert_eq!(
            extended.freq_channel, 1,
            "{token} keeps the channel its record carried"
        );
        assert_eq!(
            extended.clk_bias, 6.355_904_042_721e-05,
            "{token} clock bias"
        );
        assert_eq!(
            extended.pos_m[0],
            1.090_894_238_281e04 * 1_000.0,
            "{token} position X"
        );

        // The channel accessor keys by slot, so both slots are reachable.
        let channels = store.glonass_frequency_channels();
        assert_eq!(channels.get(&slot).copied(), Some(1), "{token}");
        assert_eq!(channels.get(&1).copied(), Some(1), "R01 alongside {token}");
    }
}

#[test]
fn valid_edge_glonass_nav_prn_parses_into_broadcast_store() {
    let lines = satellite_lines(R01_GLONASS_LINES, "R27");

    let store = BroadcastStore::from_nav(&glonass_text(&lines)).expect("valid GLONASS PRN parses");
    assert_eq!(store.glonass_records().len(), 1);
    assert_eq!(
        store.glonass_records()[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Glonass, 27).expect("valid satellite id")
    );
}

#[test]
fn rejects_zero_keplerian_nav_prns() {
    // The satellite-token range is 01..99, so `nn = 00` names no satellite in
    // any constellation and is a malformed PRN field, not a skip.
    for (token, template) in [("G00", G01_LINES), ("E00", E01_LINES), ("C00", G01_LINES)] {
        let lines = satellite_lines(template, token);

        let err = parse_nav(&nav_text(&lines)).expect_err("PRN 00 is not a satellite token");
        assert_eq!(
            err,
            NavParseError::BadField {
                satellite: token.to_string(),
                field: "prn",
            }
        );
    }
}

#[test]
fn keplerian_nav_prns_above_the_operational_roster_are_retained() {
    // Real products carry satellite numbers above the constellation's current
    // operational roster - the SP3-d identifier is a letter plus 01..99 and
    // says nothing about how many satellites are flying. G33, E37 and C64 must
    // load with their own ephemeris rather than being refused.
    let mut lines = satellite_lines(G01_LINES, "G33");

    let mut galileo = satellite_lines(E01_LINES, "E37");
    galileo[5] = replace_orbit_field(&galileo[5], 1, "5.120000000000e+02");
    lines.extend(galileo);
    lines.extend(satellite_lines(G01_LINES, "C64"));

    let store = BroadcastStore::from_nav(&nav_text(&lines))
        .expect("satellite numbers above the roster are ordinary tokens");
    let sats: Vec<_> = store
        .records()
        .iter()
        .map(|record| record.satellite_id)
        .collect();
    assert_eq!(sats.len(), 3);
    for expected in [
        GnssSatelliteId::new(GnssSystem::Gps, 33).expect("G33"),
        GnssSatelliteId::new(GnssSystem::Galileo, 37).expect("E37"),
        GnssSatelliteId::new(GnssSystem::BeiDou, 64).expect("C64"),
    ] {
        assert!(sats.contains(&expected), "{expected} must be retained");
    }

    // The retained record carries its own values, not a neighbour's.
    let g33 = store
        .records()
        .iter()
        .find(|r| r.satellite_id.prn == 33 && r.satellite_id.system == GnssSystem::Gps)
        .expect("G33 record present");
    let g01_store = BroadcastStore::from_nav(&nav_text(&g01_lines())).expect("G01 parses");
    let g01 = &g01_store.records()[0];
    assert_eq!(g33.elements.sqrt_a, g01.elements.sqrt_a);
    assert_eq!(g33.elements.e, g01.elements.e);
    assert_eq!(g33.clock.af0, g01.clock.af0);
    assert_eq!(g33.week, g01.week);
}

/// BeiDou GEO satellites are PRN 1-5 and 59-63 (BDS ICD; RTKLIB `eph2pos`
/// `prn<=5||prn>=59`). C62 is a real GEO satellite, so its RINEX 3 record takes
/// the D2 message; PRN 6..=58 and 64 upward do not.
#[test]
fn beidou_geo_prns_are_one_to_five_and_fifty_nine_to_sixty_three() {
    let beidou = |prn| GnssSatelliteId::new(GnssSystem::BeiDou, prn).expect("valid satellite id");
    for prn in (1..=5).chain(59..=63) {
        assert!(crate::rinex_nav::is_beidou_geo(beidou(prn)), "C{prn:02}");
    }
    for prn in [6u8, 30, 46, 58, 64, 99] {
        assert!(!crate::rinex_nav::is_beidou_geo(beidou(prn)), "C{prn:02}");
    }
    assert!(!crate::rinex_nav::is_beidou_geo(
        GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite id")
    ));

    let text = nav_text(&satellite_lines(G01_LINES, "C62"));
    let records = parse_nav(&text).expect("a C62 record parses");
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].satellite_id, beidou(62));
    assert_eq!(records[0].message, NavMessage::BeidouD2);
}

#[test]
fn valid_edge_keplerian_nav_prns_parse_into_broadcast_store() {
    let mut lines = satellite_lines(G01_LINES, "G32");

    let mut galileo = satellite_lines(E01_LINES, "E36");
    galileo[5] = replace_orbit_field(&galileo[5], 1, "5.120000000000e+02");
    lines.extend(galileo);
    lines.extend(satellite_lines(G01_LINES, "C63"));

    let store = BroadcastStore::from_nav(&nav_text(&lines)).expect("valid edge PRNs parse");
    let sats: Vec<_> = store
        .records()
        .iter()
        .map(|record| record.satellite_id)
        .collect();

    assert_eq!(sats.len(), 3);
    assert!(sats.contains(&GnssSatelliteId::new(GnssSystem::Gps, 32).expect("valid satellite id")));
    assert!(
        sats.contains(&GnssSatelliteId::new(GnssSystem::Galileo, 36).expect("valid satellite id"))
    );
    assert!(
        sats.contains(&GnssSatelliteId::new(GnssSystem::BeiDou, 63).expect("valid satellite id"))
    );
}

#[test]
fn rejects_nonfinite_orbital_field() {
    let mut lines = g01_lines();
    lines[2] = replace_orbit_field(&lines[2], 1, "NaN");

    let err = parse_nav(&nav_text(&lines)).expect_err("NaN eccentricity must be a bad field");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G01".to_string(),
            field: "e",
        }
    );
}

#[test]
fn rejects_nonintegral_nonfinite_or_oversized_week_field() {
    for value in ["2.111500000000e+03", "NaN", "4.294967296000e+09"] {
        let mut lines = g01_lines();
        lines[5] = replace_orbit_field(&lines[5], 2, value);

        let err =
            parse_nav(&nav_text(&lines)).expect_err("invalid broadcast week must be a bad field");
        assert_eq!(
            err,
            NavParseError::BadField {
                satellite: "G01".to_string(),
                field: "week",
            }
        );
    }
}

#[test]
fn rejects_malformed_galileo_data_source_word() {
    for value in ["-1.000000000000e+00", "", "not-a-number"] {
        let mut lines = e01_lines();
        lines[5] = replace_orbit_field(&lines[5], 1, value);

        let err = parse_nav(&nav_text(&lines))
            .expect_err("malformed Galileo data-source word must not cast to u32");
        assert_eq!(
            err,
            NavParseError::BadField {
                satellite: "E01".to_string(),
                field: "data sources",
            }
        );
    }
}

/// A malformed optional header record says nothing about the ephemeris records, so
/// `from_nav` keeps them, reports the record with its line, and holds no coefficient set
/// for it. This test once required `from_nav` to refuse the whole file, which lost every
/// correct record in it.
#[test]
fn from_nav_reports_malformed_header_ionosphere_coefficients_and_keeps_the_records() {
    let text = nav_text_with_header_line(
        "GPSA not-a-float                                            IONOSPHERIC CORR",
    );

    let store = BroadcastStore::from_nav(&text).expect("the records survive a bad header row");
    assert_eq!(store.records().len(), 1);
    assert_eq!(store.iono_corrections().gps, None);
    assert_eq!(
        store.departures(),
        &[NavDiagnostic {
            line: 2,
            satellite: String::new(),
            error: NavParseError::BadHeaderField {
                field: "ionospheric correction",
            },
        }]
    );
}

#[test]
fn public_helper_rejects_malformed_header_ionosphere_coefficients() {
    let text = nav_text_with_header_line(
        "GPSA not-a-float                                            IONOSPHERIC CORR",
    );

    let err = parse_iono_corrections(&text)
        .expect_err("malformed IONOSPHERIC CORR field must be an error");
    assert_eq!(
        err,
        NavParseError::BadHeaderField {
            field: "ionospheric correction",
        }
    );
}

/// A malformed `LEAP SECONDS` record is reported and the records are kept (see the
/// ionosphere case above). This test once required `from_nav` to refuse the file.
#[test]
fn from_nav_reports_malformed_leap_seconds_and_keeps_the_records() {
    let text = nav_text_with_header_line(
        "bad                                                         LEAP SECONDS",
    );

    let store = BroadcastStore::from_nav(&text).expect("the records survive a bad header row");
    assert_eq!(store.records().len(), 1);
    assert_eq!(store.header().and_then(|h| h.leap_seconds.clone()), None);
    assert_eq!(
        store.departures(),
        &[NavDiagnostic {
            line: 2,
            satellite: String::new(),
            error: NavParseError::BadHeaderField {
                field: "leap seconds",
            },
        }]
    );
}

#[test]
fn public_helper_rejects_malformed_leap_seconds() {
    let text = nav_text_with_header_line(
        "bad                                                         LEAP SECONDS",
    );

    let err = parse_leap_seconds(&text).expect_err("malformed LEAP SECONDS field must be an error");
    assert_eq!(
        err,
        NavParseError::BadHeaderField {
            field: "leap seconds",
        }
    );
}

#[test]
fn parses_rinex_v4_eph_frames_and_skips_the_rest() {
    // One GPS LNAV EPH frame, plus an unsupported BeiDou CNV2 frame and an STO
    // frame that must be skipped. GPS/QZSS CNV2 is handled in separate tests
    // because that token is system-overloaded.
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G01 LNAV\n");
    text.push_str(&join(G01_LINES));
    text.push_str("> EPH C19 CNV2\n");
    push_owned_lines(&mut text, &cnav_lines("C19"));
    text.push_str("> STO G01 LNAV\n");
    text.push_str("    2020 06 25 00 00 00 GPUT 0.0 0.0 0 0\n");

    let recs = parse_nav(&text).expect("parse v4 NAV");
    assert_eq!(recs.len(), 1, "only the LNAV EPH frame is parsed");
    assert_eq!(
        recs[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite id")
    );
    assert_eq!(recs[0].message, NavMessage::GpsLnav);

    // The v4 record must equal the same block parsed as v3, field for field.
    let v3_text = format!("{V3_NAV_HEADER}{}", join(G01_LINES));
    let v3 = parse_nav(&v3_text).expect("parse v3 NAV");
    assert_eq!(v3.len(), 1);
    assert_eq!(recs[0].elements, v3[0].elements, "elements differ v4 vs v3");
    assert_eq!(recs[0].clock, v3[0].clock, "clock differs v4 vs v3");
    assert_eq!(recs[0].week, v3[0].week);
    assert_eq!(recs[0].fit_interval_s, v3[0].fit_interval_s);
}

#[test]
fn parses_rinex_v4_gps_qzss_cnav_and_cnv2_records() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &cnav_lines("G03"));
    text.push_str("> EPH G04 CNV2\n");
    push_owned_lines(&mut text, &cnv2_lines("G04"));
    text.push_str("> EPH J03 CNAV\n");
    push_owned_lines(&mut text, &cnav_lines("J03"));

    let recs = parse_nav(&text).expect("parse CNAV-family RINEX 4 records");
    assert_eq!(recs.len(), 3);

    let g03 = recs
        .iter()
        .find(|r| r.satellite_id == GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap())
        .expect("G03 CNAV record");
    assert_eq!(g03.message, NavMessage::GpsCnav);
    assert_eq!(g03.week, 2111);
    assert_eq!(g03.toe, g03.toc);
    assert_eq!(g03.elements.toe_sow, 360_000.0);
    assert_eq!(g03.clock.toc_sow, 360_000.0);
    // The RINEX 4 CNAV record states no issue of data and no fit interval. These
    // assertions once required `toe / 300` (1200) and three hours, values the reader
    // made up.
    assert_eq!(g03.issue_of_data, None);
    assert_eq!(g03.fit_interval_s, None);
    assert_eq!(g03.sv_accuracy_m, cnav_ura_nominal_m(1));
    assert_eq!(
        g03.broadcast_clock_group_delay_s().to_bits(),
        (5.122274160385e-9_f64 - 1.0e-9_f64).to_bits()
    );
    let cnav = g03.cnav.expect("CNAV extension");
    assert_eq!(cnav.adot_m_s.to_bits(), 0.125_f64.to_bits());
    assert_eq!(cnav.delta_n0_dot_rad_s2.to_bits(), 1.0e-18_f64.to_bits());
    assert_eq!(cnav.top.week, 2111);
    assert_eq!(cnav.top.tow_s, 360_000.0);
    assert_eq!(cnav.ura_ed_index, 1);
    assert_eq!(cnav.ura_ned0_index, 0);
    assert_eq!(cnav.ura_ned1_index, 2);
    assert_eq!(cnav.ura_ned2_index, 4);
    assert_eq!(cnav.transmission_time_sow, 356_106.0);
    assert_eq!(cnav.flags, Some(5));
    assert_eq!(g03.group_delays.cnav_isc_l5q5_s, Some(4.0e-9));

    let g04 = recs
        .iter()
        .find(|r| r.satellite_id == GnssSatelliteId::new(GnssSystem::Gps, 4).unwrap())
        .expect("G04 CNV2 record");
    assert_eq!(g04.message, NavMessage::GpsCnav2);
    assert_eq!(g04.group_delays.cnav_isc_l1cd_s, Some(6.0e-9));
    assert_eq!(g04.group_delays.cnav_isc_l1cp_s, Some(7.0e-9));
    assert_eq!(g04.cnav.expect("CNV2 extension").flags, Some(1));

    let j03 = recs
        .iter()
        .find(|r| r.satellite_id == GnssSatelliteId::new(GnssSystem::Qzss, 3).unwrap())
        .expect("J03 CNAV record");
    assert_eq!(j03.message, NavMessage::QzssCnav);
    assert_eq!(j03.time_scale(), TimeScale::Gpst);
}

#[test]
fn rinex_v4_legacy_reader_leaves_beidou_cnv_to_the_modern_view() {
    let mut text = String::from(V4_NAV_HEADER);
    for token in ["CNV1", "CNV2", "CNV3"] {
        text.push_str(&format!("> EPH C19 {token}\n"));
        push_owned_lines(&mut text, &cnav_lines("C19"));
    }

    let recs = parse_nav(&text).expect("legacy record view");
    assert!(recs.is_empty());
}

#[test]
fn rinex_v4_rejects_cnav_marker_body_satellite_mismatch() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &cnav_lines("G04"));

    let err = parse_nav(&text).expect_err("marker SV must match CNAV body SV");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G03".to_string(),
            field: "frame marker",
        }
    );
}

#[test]
fn rinex_v4_rejects_cnav_marker_message_for_body_system_mismatch() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH E01 CNAV\n");
    push_owned_lines(&mut text, &cnav_lines("E01"));

    let err = parse_nav(&text).expect_err("CNAV token is invalid for Galileo");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "E01".to_string(),
            field: "message",
        }
    );
}

#[test]
fn rinex_v4_cnav_malformed_records_error_not_skip() {
    let mut truncated = String::from(V4_NAV_HEADER);
    truncated.push_str("> EPH G03 CNAV\n");
    for line in cnav_lines("G03").into_iter().take(8) {
        truncated.push_str(&line);
        truncated.push('\n');
    }
    assert!(matches!(
        parse_nav(&truncated),
        Err(NavParseError::TruncatedRecord(s)) if s == "G03"
    ));

    let mut bad_ura = cnav_lines("G03");
    bad_ura[6] = replace_orbit_field(&bad_ura[6], 0, "1.600000000000e+01");
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &bad_ura);
    assert_eq!(
        parse_nav(&text).expect_err("out-of-range URA_ED must error"),
        NavParseError::BadField {
            satellite: "G03".to_string(),
            field: "ura_ed",
        }
    );

    let mut bad_health = cnav_lines("G03");
    bad_health[6] = replace_orbit_field(&bad_health[6], 1, "5.000000000000e-01");
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &bad_health);
    assert_eq!(
        parse_nav(&text).expect_err("non-integral health must error"),
        NavParseError::BadField {
            satellite: "G03".to_string(),
            field: "health",
        }
    );

    let mut bad_wn = cnav_lines("G03");
    bad_wn[8] = replace_orbit_field(&bad_wn[8], 1, "2.111500000000e+03");
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &bad_wn);
    assert_eq!(
        parse_nav(&text).expect_err("non-integral WNop must error"),
        NavParseError::BadField {
            satellite: "G03".to_string(),
            field: "wn_op",
        }
    );
}

#[test]
fn cnav_delay_sentinel_and_blank_fields_parse_as_none() {
    let mut lines = cnav_lines("G03");
    #[allow(clippy::disallowed_methods)] // literal exponent
    let sentinel = d19_12(-4096.0 * 2.0_f64.powi(-35));
    lines[7] = replace_orbit_field(&lines[7], 2, sentinel.trim());
    lines[7] = blank_orbit_field(&lines[7], 3);

    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &lines);

    let recs = parse_nav(&text).expect("parse CNAV with unavailable ISC fields");
    let rec = &recs[0];
    assert_eq!(rec.group_delays.cnav_isc_l5i5_s, None);
    assert_eq!(rec.group_delays.cnav_isc_l5q5_s, None);
    assert_eq!(
        rec.group_delays
            .cnav_single_frequency_correction_s(CnavSignal::L5I5),
        None
    );
}

#[test]
fn cnav_default_group_delay_falls_back_per_term() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &cnav_lines("G03"));
    let mut rec = parse_nav(&text)
        .expect("parse CNAV")
        .into_iter()
        .next()
        .expect("record");

    rec.group_delays.gps_tgd_s = Some(5.0e-9);
    rec.group_delays.cnav_isc_l1ca_s = None;
    assert_eq!(
        rec.broadcast_clock_group_delay_s().to_bits(),
        5.0e-9_f64.to_bits()
    );

    rec.group_delays.gps_tgd_s = None;
    rec.group_delays.cnav_isc_l1ca_s = Some(2.0e-9);
    assert_eq!(
        rec.broadcast_clock_group_delay_s().to_bits(),
        (-2.0e-9_f64).to_bits()
    );

    rec.group_delays.gps_tgd_s = None;
    rec.group_delays.cnav_isc_l1ca_s = None;
    assert_eq!(
        rec.broadcast_clock_group_delay_s().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        rec.group_delays
            .for_message(rec.satellite_id.system, rec.message),
        Some(0.0)
    );
}

#[test]
fn cnav_ura_nominal_full_index_sweep_matches_spec_table() {
    for index in -16i8..=15 {
        let expected = match index {
            -16 | 15 => None,
            1 => Some(2.8),
            3 => Some(5.7),
            5 => Some(11.3),
            -15..=6 => Some(libm::pow(2.0_f64, 1.0 + f64::from(index) / 2.0)),
            7..=14 => Some(crate::astro::math::powi(2.0, i32::from(index) - 2)),
            _ => None,
        };
        assert_eq!(
            cnav_ura_nominal_m(index).map(f64::to_bits),
            expected.map(f64::to_bits),
            "CNAV URA index {index}"
        );
    }

    assert_eq!(cnav_ura_nominal_m(1), Some(2.8));
    assert_eq!(cnav_ura_nominal_m(3), Some(5.7));
    assert_eq!(cnav_ura_nominal_m(5), Some(11.3));
    assert_eq!(cnav_ura_nominal_m(-16), None);
    assert_eq!(cnav_ura_nominal_m(15), None);
    assert_eq!(cnav_ura_nominal_m(-17), None);
    assert_eq!(
        cnav_ura_nominal_m(6).map(f64::to_bits),
        Some(16.0_f64.to_bits())
    );
    assert_eq!(
        cnav_ura_nominal_m(7).map(f64::to_bits),
        Some(32.0_f64.to_bits())
    );
}

#[test]
fn cnav_ura_ned_has_93600_second_knee_and_week_rollover() {
    let mut params = CnavParameters {
        adot_m_s: 0.0,
        delta_n0_dot_rad_s2: 0.0,
        top: broadcast_time(GnssSystem::Gps, 2425, 100_000.0),
        ura_ed_index: 0,
        ura_ned0_index: 0,
        ura_ned1_index: 0,
        ura_ned2_index: 0,
        transmission_time_sow: 0.0,
        flags: None,
    };
    let ned0 = cnav_ura_nominal_m(0).expect("URA NED0");
    #[allow(clippy::disallowed_methods)] // literal exponent
    let ned1 = 2.0_f64.powi(-14);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let ned2 = 2.0_f64.powi(-28);

    let knee = cnav_ura_ned_m(&params, broadcast_time(GnssSystem::Gps, 2425, 193_600.0))
        .expect("URA at knee");
    assert_eq!(
        knee.to_bits(),
        (ned0 + ned1 * 93_600.0).to_bits(),
        "the quadratic term starts after the 93600 s knee"
    );

    let after = cnav_ura_ned_m(&params, broadcast_time(GnssSystem::Gps, 2425, 193_601.0))
        .expect("URA after knee");
    assert_eq!(
        after.to_bits(),
        (ned0 + ned1 * 93_601.0 + ned2).to_bits(),
        "one second past the knee includes one squared second of NED2"
    );

    params.top = broadcast_time(GnssSystem::Gps, 2425, 604_700.0);
    let rollover = cnav_ura_ned_m(&params, broadcast_time(GnssSystem::Gps, 2426, 100.0))
        .expect("URA across week rollover");
    assert_eq!(
        rollover.to_bits(),
        (ned0 + ned1 * 200.0).to_bits(),
        "WNop/TOP rollover must use continuous GPS time"
    );
}

#[test]
fn cnav_isc_all_six_signals_and_dual_frequency_numeric() {
    let delays = BroadcastGroupDelays::cnav(
        Some(10.0e-9),
        Some(1.0e-9),
        Some(2.0e-9),
        Some(3.0e-9),
        Some(4.0e-9),
        Some(5.0e-9),
        Some(6.0e-9),
    );

    for (signal, expected) in [
        (CnavSignal::L1Ca, 9.0e-9_f64),
        (CnavSignal::L2C, 8.0e-9_f64),
        (CnavSignal::L5I5, 7.0e-9_f64),
        (CnavSignal::L5Q5, 6.0e-9_f64),
        (CnavSignal::L1Cd, 5.0e-9_f64),
        (CnavSignal::L1Cp, 4.0e-9_f64),
    ] {
        assert_eq!(
            delays
                .cnav_single_frequency_correction_s(signal)
                .map(f64::to_bits),
            Some(expected.to_bits()),
            "{signal:?}"
        );
    }

    let l1 = delays
        .cnav_single_frequency_correction_s(CnavSignal::L1Ca)
        .expect("L1 correction");
    let l2 = delays
        .cnav_single_frequency_correction_s(CnavSignal::L2C)
        .expect("L2 correction");
    let dual = crate::combinations::ionosphere_free(l1, l2, F_L1_HZ, F_L2_HZ)
        .expect("dual-frequency ISC correction");
    let f1sq = F_L1_HZ * F_L1_HZ;
    let f2sq = F_L2_HZ * F_L2_HZ;
    let gamma = f1sq / (f1sq - f2sq);
    let expected = gamma * l1 - (gamma - 1.0) * l2;
    assert_eq!(dual.to_bits(), expected.to_bits());
}

#[test]
fn cnav_no_prediction_ura_records_yield_no_state_from_default_store_but_manual_store_serves_them() {
    use crate::spp::EphemerisSource;

    let mut text = String::from(V4_NAV_HEADER);
    for (sat, ura) in [
        ("G03", "1.500000000000e+01"),
        ("G04", "-1.600000000000e+01"),
    ] {
        let mut lines = cnav_lines(sat);
        lines[6] = replace_orbit_field(&lines[6], 0, ura);
        text.push_str(&format!("> EPH {sat} CNAV\n"));
        push_owned_lines(&mut text, &lines);
    }

    let recs = parse_nav(&text).expect("parse no-prediction CNAV records");
    assert_eq!(recs.len(), 2);
    assert!(
        recs.iter().all(|record| record
            .cnav
            .map(|cnav| cnav_ura_nominal_m(cnav.ura_ed_index).is_none())
            .unwrap_or(false)),
        "both CNAV records carry no-prediction URA indices"
    );

    let mut manual = BroadcastStore::new(recs).expect("manual store keeps policy-explicit records");
    assert_eq!(manual.records().len(), 2);

    let default = BroadcastStore::from_nav(&text).expect("default store parses no-prediction CNAV");
    assert_eq!(default.records().len(), 2, "the records are held");
    for record in default.records() {
        let t = toe_as_j2000_s(record);
        assert_eq!(
            default.position_clock_at_j2000_s(record.satellite_id, t),
            None,
            "a selected CNAV record with URA index 15 or -16 yields no state"
        );
        manual.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
        assert_eq!(
            manual.position_clock_at_j2000_s(record.satellite_id, t),
            None,
            "no record is usable"
        );
        manual.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
        assert!(manual
            .position_clock_at_j2000_s(record.satellite_id, t)
            .is_some());
    }
}

#[test]
fn select_by_iode_ignores_cnav_issue_collisions() {
    let lnav = parse_nav(&format!("{V3_NAV_HEADER}{}", join(G01_LINES)))
        .expect("parse LNAV")
        .remove(0);
    let mut cnav = cnav_record_from_legacy(lnav, GnssSystem::Gps, 1, NavMessage::GpsCnav);
    let lnav_issue = lnav.issue_of_data.expect("LNAV issue").issue;
    cnav.issue_of_data = Some(BroadcastIssue {
        issue: lnav_issue,
        message: NavMessage::GpsCnav,
    });
    cnav.clock.af0 = lnav.clock.af0 + 1.0e-3;

    let store = BroadcastStore::new(vec![cnav, lnav]).expect("manual IODE collision store");
    let query = toe_as_j2000_s(&lnav);
    let iode = u8::try_from(lnav_issue).expect("LNAV IODE fits u8");
    let selected = store
        .select_by_iode_at(lnav.satellite_id, iode, query)
        .expect("select LNAV by IODE");
    assert_eq!(selected.message, NavMessage::GpsLnav);

    let (position, clock) = store
        .state_by_iode_at(lnav.satellite_id, iode, query)
        .expect("state by IODE");
    let expected = satellite_state(
        &lnav.elements,
        &lnav.clock,
        &lnav.constants(),
        lnav.elements.toe_sow,
        lnav.broadcast_clock_group_delay_s(),
        false,
    )
    .expect("LNAV state");
    let expected_position = expected.orbit.position().expect("LNAV position").as_array();
    assert_eq!(
        position.map(f64::to_bits),
        expected_position.map(f64::to_bits)
    );
    // `state_by_iode_at` returns the RTKLIB `satposs` clock, without the TGD.
    assert_eq!(
        clock.to_bits(),
        (expected.clock.dt_clock_poly_s + expected.clock.dt_rel_s).to_bits()
    );
}

#[test]
fn cnav_store_rejects_invalid_elements_at_the_selected_epoch() {
    use crate::astro::time::RtklibEpoch;
    use crate::ephemeris::{EphemerisSource, ObservableEphemerisSource};

    for (message, lines) in [("CNAV", cnav_lines("G01")), ("CNV2", cnv2_lines("G01"))] {
        // Orbit line 2 gives eccentricity in field 1 and sqrt(A0) in field 3.
        for (field, value, valid) in [(1, 0.0, true), (1, -0.001, false), (3, -5153.0, false)] {
            let mut lines = lines.clone();
            lines[2] = replace_orbit_field(&lines[2], field, &d19_12(value));
            let mut text = format!("{V4_NAV_HEADER}> EPH G01 {message}\n");
            push_owned_lines(&mut text, &lines);
            let store = BroadcastStore::from_nav(&text).expect("parse CNAV");
            let record = &store.records()[0];
            let sat = record.satellite_id;
            let toe = toe_as_j2000_s(record);
            let exact = ExactEpoch::from_binary_j2000_seconds(toe).unwrap();
            let epoch = RtklibEpoch::from_epoch_query(&exact).unwrap();
            assert_eq!(store.select_record_at(sat, toe), Some(record));

            let checked =
                store.try_position_clock_group_delay_selected_at_epoch_query(sat, &exact, &exact);
            if valid {
                assert!(matches!(checked, Ok(Some(_))));
            } else {
                assert!(
                    matches!(checked, Err(crate::error::Error::InvalidInput(_))),
                    "{message} field {field}: {checked:?}"
                );
            }
            let state = store.position_clock_group_delay_at_j2000_s(sat, toe);
            let velocity = store.velocity_at_j2000_s(sat, toe);
            let spp = store.rtklib_spp_satellite(sat, epoch, 24_000_000.0);
            assert_eq!(state.is_some(), valid);
            assert_eq!(velocity.is_some(), valid);
            assert_eq!(spp.is_some(), valid);
        }
    }
}

#[test]
fn cnav_store_refuses_a_nonpositive_propagated_semi_major_axis() {
    use crate::spp::EphemerisSource;

    let recs = cnav_fixture_records();
    let mut record = *find_record(&recs, GnssSystem::Gps, 1, NavMessage::GpsCnav);
    let a0 = record.elements.sqrt_a * record.elements.sqrt_a;
    // `A0 + ADOT·tk` is exactly zero 2048 s after toe and exactly -A0 at 4096 s.
    record.cnav.as_mut().expect("CNAV extension").adot_m_s = -a0 / 2048.0;
    let sat = record.satellite_id;
    let mut store = BroadcastStore::new(vec![record]).expect("CNAV-only store");
    // The record states a nonzero health.
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let toe = toe_as_j2000_s(&record);
    assert!(store
        .position_clock_group_delay_at_j2000_s(sat, toe + 2047.0)
        .is_some());
    for tk in [2048.0, 4096.0] {
        let t = toe + tk;
        assert_eq!(store.position_clock_group_delay_at_j2000_s(sat, t), None);
        assert_eq!(store.selected_record_velocity(sat, t), None);
        let exact = ExactEpoch::from_binary_j2000_seconds(t).expect("exact epoch");
        let checked =
            store.try_position_clock_group_delay_selected_at_epoch_query(sat, &exact, &exact);
        assert!(
            matches!(checked, Err(crate::error::Error::InvalidInput(_))),
            "tk = {tk}: {checked:?}"
        );
    }
}

#[test]
fn equal_toe_cnav_tie_break_prefers_cnav_over_cnv2() {
    let recs = cnav_fixture_records();
    let cnav = *find_record(&recs, GnssSystem::Qzss, 2, NavMessage::QzssCnav);
    let cnv2 = *find_record(&recs, GnssSystem::Qzss, 2, NavMessage::QzssCnav2);
    assert_eq!(cnav.toe, cnv2.toe, "fixture records must tie on toe");

    let mut store = BroadcastStore::new(recs).expect("manual CNAV/CNV2 store");
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    store.set_message_preference(NavMessagePreference::PreferModern);
    let query = toe_as_j2000_s(&cnav);
    let clock = single_frequency_clock_s(&store, cnav.satellite_id, query);

    let cnav_expected = satellite_state_cnav(
        &cnav.elements,
        &cnav_rates_from_record(&cnav),
        &cnav.clock,
        &cnav.constants(),
        cnav.elements.toe_sow,
        cnav.broadcast_clock_group_delay_s(),
    )
    .expect("QZSS CNAV state");
    let cnv2_expected = satellite_state_cnav(
        &cnv2.elements,
        &cnav_rates_from_record(&cnv2),
        &cnv2.clock,
        &cnv2.constants(),
        cnv2.elements.toe_sow,
        cnv2.broadcast_clock_group_delay_s(),
    )
    .expect("QZSS CNV2 state");
    assert_eq!(
        clock.to_bits(),
        cnav_expected.clock.dt_clock_total_s.to_bits()
    );
    assert_ne!(
        clock.to_bits(),
        cnv2_expected.clock.dt_clock_total_s.to_bits()
    );
}

#[test]
fn mixed_store_with_cnav_retained_solves_bit_identically_to_default_legacy_store() {
    use crate::spp::solve;

    let lnav_records: Vec<_> = records()
        .into_iter()
        .filter(|record| {
            record.satellite_id.system == GnssSystem::Gps && record.message == NavMessage::GpsLnav
        })
        .collect();
    let legacy_store = BroadcastStore::new(lnav_records.clone()).expect("legacy GPS store");
    let mut mixed_records = lnav_records.clone();
    mixed_records.extend(lnav_records.iter().map(|record| {
        cnav_record_from_legacy(
            *record,
            record.satellite_id.system,
            record.satellite_id.prn,
            NavMessage::GpsCnav,
        )
    }));
    let mixed_store = BroadcastStore::new(mixed_records).expect("mixed GPS store");
    assert_eq!(
        mixed_store.message_preference(),
        NavMessagePreference::PreferLegacy
    );

    let inputs = synthetic_spp_inputs(&legacy_store);
    let legacy = solve(&legacy_store, &inputs, true).expect("legacy SPP solve");
    let mixed = solve(&mixed_store, &inputs, true).expect("mixed SPP solve");
    assert_spp_solution_bits_eq(&legacy, &mixed);
}

#[test]
fn qzss_cnav_observable_source_feeds_end_to_end_spp() {
    use crate::observables::{predict, ObservableEphemerisSource, PredictOptions};
    use crate::spp::{solve, Corrections, KlobucharCoeffs, Observation, SolveInputs, SurfaceMet};

    let gps_records: Vec<_> = records()
        .into_iter()
        .filter(|record| record.satellite_id.system == GnssSystem::Gps)
        .collect();
    let gps_store = BroadcastStore::new(gps_records.clone()).expect("GPS source store");
    let source_sats: Vec<_> = synthetic_spp_inputs(&gps_store)
        .observations
        .iter()
        .take(6)
        .map(|observation| observation.satellite_id)
        .collect();
    assert!(
        source_sats.len() >= 4,
        "need >=4 visible GPS source orbits to remap"
    );

    let mut qzss_records = Vec::new();
    for (index, source_sat) in source_sats.iter().enumerate() {
        let qzss_prn = u8::try_from(index + 1).expect("QZSS PRN index");
        for record in gps_records
            .iter()
            .copied()
            .filter(|record| record.satellite_id == *source_sat)
        {
            qzss_records.push(cnav_record_from_legacy(
                record,
                GnssSystem::Qzss,
                qzss_prn,
                NavMessage::QzssCnav,
            ));
        }
    }
    let store = BroadcastStore::new(qzss_records).expect("manual QZSS CNAV store");
    let observable_source: &dyn ObservableEphemerisSource = &store;

    let t_rx = 646_358_400.0_f64;
    let sod = 12.0 * SECONDS_PER_HOUR;
    let doy = 177.0;
    let x_true = [3_512_900.0, 780_500.0, 5_248_700.0];
    let mut sats: Vec<_> = store
        .records()
        .iter()
        .map(|record| record.satellite_id)
        .collect();
    sats.sort_unstable();
    sats.dedup();

    assert!(
        sats.iter().any(|&sat| observable_source
            .observable_state_at_j2000_s(sat, t_rx)
            .is_ok()),
        "BroadcastEphemeris must serve at least one QZSS state through ObservableEphemerisSource"
    );

    let mut observations = Vec::new();
    for sat in sats {
        let prediction = match predict(
            observable_source,
            sat,
            x_true,
            t_rx,
            PredictOptions::default(),
        ) {
            Ok(prediction) => prediction,
            Err(_) => continue,
        };
        if prediction.elevation_deg >= 15.0 {
            // A single-frequency L1C/A pseudorange: the predicted clock is RTKLIB's
            // `satposs` clock, without the group delay, and the L1C/A user's clock is that
            // clock less TGD - ISC_L1CA (IS-GPS-200 30.3.3.3.1.1.1), the delay the SPP
            // model subtracts. The observation was once formed from the predicted clock
            // alone, when that clock carried the delay; the two forms are equal bit for bit.
            let group_delay_s = observable_source
                .single_frequency_group_delay_s(sat, prediction.transmit_time_j2000_s)
                .expect("QZSS CNAV group delay");
            observations.push(Observation {
                satellite_id: sat,
                pseudorange_m: prediction.geometric_range_m
                    - C_M_S * (prediction.sat_clock_s.expect("broadcast clock") - group_delay_s),
            });
        }
    }
    assert!(
        observations.len() >= 4,
        "need >=4 visible QZSS CNAV observations, got {}",
        observations.len()
    );

    let inputs = SolveInputs {
        observations,
        t_rx_j2000_s: t_rx,
        t_rx_second_of_day_s: sod,
        day_of_year: doy,
        initial_guess: [
            x_true[0] + 1000.0,
            x_true[1] - 1000.0,
            x_true[2] + 1000.0,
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
        glonass_channels: std::collections::BTreeMap::new(),
        met: SurfaceMet {
            pressure_hpa: 1013.25,
            temperature_k: 288.15,
            relative_humidity: 0.5,
        },
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    };

    let solution = solve(&store, &inputs, true).expect("QZSS CNAV SPP solve");
    let err = distance_m(solution.position.as_array(), x_true);
    assert!(err < 2.0, "QZSS observable-source SPP error {err} m");
}

#[test]
fn broadcast_store_prefers_legacy_by_default_and_can_select_cnav() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G01 LNAV\n");
    text.push_str(&join(G01_LINES));
    text.push_str("> EPH G01 CNAV\n");
    push_owned_lines(&mut text, &cnav_lines("G01"));

    let mut store = BroadcastStore::from_nav(&text).expect("parse mixed LNAV/CNAV store");
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    assert_eq!(
        store.message_preference(),
        NavMessagePreference::PreferLegacy
    );
    let lnav = *store
        .records()
        .iter()
        .find(|r| r.message == NavMessage::GpsLnav)
        .expect("LNAV record");
    let cnav = *store
        .records()
        .iter()
        .find(|r| r.message == NavMessage::GpsCnav)
        .expect("CNAV record");
    let query = toe_as_j2000_s(&lnav);
    let legacy_clock = single_frequency_clock_s(&store, sat, query);
    let legacy_expected = satellite_state(
        &lnav.elements,
        &lnav.clock,
        &lnav.constants(),
        lnav.elements.toe_sow,
        lnav.broadcast_clock_group_delay_s(),
        false,
    )
    .expect("LNAV state");
    assert_eq!(
        legacy_clock.to_bits(),
        legacy_expected.clock.dt_clock_total_s.to_bits()
    );

    store.set_message_preference(NavMessagePreference::PreferModern);
    let modern_clock = single_frequency_clock_s(&store, sat, query);
    let cnav_params = cnav.cnav.expect("CNAV extension");
    let cnav_expected = satellite_state_cnav(
        &cnav.elements,
        &CnavRates {
            adot_m_s: cnav_params.adot_m_s,
            delta_n0_dot_rad_s2: cnav_params.delta_n0_dot_rad_s2,
        },
        &cnav.clock,
        &cnav.constants(),
        cnav.elements.toe_sow,
        cnav.broadcast_clock_group_delay_s(),
    )
    .expect("CNAV state");
    assert_eq!(
        modern_clock.to_bits(),
        cnav_expected.clock.dt_clock_total_s.to_bits()
    );
}

/// A CNAV `top` a hair before the start of its week must reach a stable
/// encoding.
///
/// `top` is stored as a week plus seconds of week, and a tiny negative TOW
/// borrows a week: `tow - (-1 * 604800)`. That subtraction is not exact.
/// Binary64 spacing near 604800 is about 1.16e-10, so a TOW smaller than half
/// of that vanishes and the result rounds to exactly one full week, which is
/// outside the `[0, 604800)` range the pair is supposed to hold. Encoding then
/// writes week `w` with TOW 604800, the parser reads that back as week `w + 1`
/// with TOW 0, and a second encoding differs from the first.
///
/// Found by the `rinex_nav_round_trip` fuzz target; the input is kept as
/// `fuzz/corpus/rinex_nav_round_trip/cnav-top-week-borrow-rounds-to-week-length`.
#[test]
fn cnav_top_borrowing_a_week_reaches_a_stable_encoding() {
    let mut lines = cnav_lines("G03");
    // Orbit line 3 column 1 is `top`, seconds of the WNop week.
    lines[3] = cnav_orbit_line([
        Some(-5.714_523_747_137e-11),
        Some(-1.508_742_570_877e-7),
        Some(2.572_838_528_869),
        Some(1.359_730_958_939e-7),
    ]);

    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &lines);

    let records = parse_nav(&text).expect("parse CNAV record with a borrowed week");
    let cnav = records[0].cnav.expect("CNAV record carries cnav data");
    assert!(
        (0.0..SECONDS_PER_WEEK).contains(&cnav.top.tow_s),
        "parsed top must hold a seconds-of-week value, got week {} tow {:?}",
        cnav.top.week,
        cnav.top.tow_s
    );

    let encoded = encode_nav(&records).expect("encode NAV");
    let reparsed = parse_nav(&encoded).expect("reparse encoded CNAV record");
    assert_eq!(
        encode_nav(&reparsed).expect("encode NAV"),
        encoded,
        "encoding must be a fixed point across the week boundary"
    );
}

/// The writer must reach a fixed point for `top` pairs a caller sets directly,
/// outside the normalized range, because `GnssWeekTow` has public fields and a
/// constructor that does not normalize. This protects the writer's own
/// normalization independently of `GnssWeekTow::normalized`: with the model
/// fixed and the writer reverted, this still fails.
#[test]
fn cnav_top_set_outside_the_week_still_reaches_a_stable_encoding() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &cnav_lines("G03"));
    let mut records = parse_nav(&text).expect("parse CNAV record");

    // (a) a tiny negative TOW that normalizes to a value the column rounds
    //     back up to a full week; (b) a TOW of exactly one week.
    for (week, tow_s) in [(9_u32, -1.0e-8_f64), (8, 604_800.0)] {
        let cnav = records[0]
            .cnav
            .as_mut()
            .expect("CNAV record carries cnav data");
        cnav.top = GnssWeekTow::new(TimeScale::Gpst, week, tow_s).expect("finite TOW");
        let encoded = encode_nav(&records).expect("encode NAV");
        let reparsed = parse_nav(&encoded).expect("reparse encoded CNAV record");
        assert_eq!(
            encode_nav(&reparsed).expect("encode NAV"),
            encoded,
            "top ({week}, {tow_s:?}) must encode to a fixed point"
        );
        let top = reparsed[0].cnav.expect("cnav").top;
        assert!(
            (0.0..SECONDS_PER_WEEK).contains(&top.tow_s),
            "reparsed top must hold a seconds-of-week value, got ({}, {:?})",
            top.week,
            top.tow_s
        );
    }
}

#[test]
fn cnav_records_round_trip_through_rinex4_writer() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &cnav_lines("G03"));
    text.push_str("> EPH G04 CNV2\n");
    push_owned_lines(&mut text, &cnv2_lines("G04"));

    let recs = parse_nav(&text).expect("parse CNAV records");
    let encoded = encode_nav(&recs).expect("encode NAV");
    assert!(
        encoded
            .lines()
            .next()
            .expect("version line")
            .trim_start()
            .starts_with("4.02"),
        "CNAV output must use RINEX 4.02"
    );
    assert!(encoded.contains("> EPH G03 CNAV"));
    assert!(encoded.contains("> EPH G04 CNV2"));
    let reparsed = parse_nav(&encoded).expect("reparse encoded CNAV records");
    assert_eq!(reparsed, recs);
}

#[test]
fn real_brdc4_cnav_fixture_counts_and_skips_unsupported_frames() {
    let recs = cnav_fixture_records();
    assert_eq!(recs.len(), 7);
    assert_eq!(
        recs.iter()
            .filter(|record| record.message == NavMessage::GpsLnav)
            .count(),
        2
    );
    assert_eq!(
        recs.iter()
            .filter(|record| record.message == NavMessage::QzssLnav)
            .count(),
        1
    );
    assert_eq!(
        recs.iter()
            .filter(|record| record.message == NavMessage::GpsCnav)
            .count(),
        2
    );
    assert_eq!(
        recs.iter()
            .filter(|record| record.message == NavMessage::QzssCnav)
            .count(),
        1
    );
    assert_eq!(
        recs.iter()
            .filter(|record| record.message == NavMessage::QzssCnav2)
            .count(),
        1
    );
    assert!(
        recs.iter()
            .all(|record| record.satellite_id.system != GnssSystem::BeiDou),
        "BeiDou CNV2 frame in the fixture must remain skipped"
    );
}

#[test]
fn real_brdc4_lenient_matches_strict_and_keeps_cnav_records() {
    let text = cnav_fixture_text();
    let strict = parse_nav(&text).expect("strictly parse real CNAV fixture");
    let lenient = parse_nav_lenient(&text).expect("leniently parse real CNAV fixture");

    assert_eq!(lenient.records, strict);
    assert!(lenient.skipped.is_empty(), "fixture blocks were skipped");
    assert_eq!(
        lenient
            .records
            .iter()
            .filter(|record| record.message.is_cnav_family())
            .count(),
        4
    );
}

#[test]
fn real_brdc4_truncated_cnav_reports_strict_and_lenient_diagnostic() {
    let fixture = cnav_fixture_text();
    let header = fixture
        .split_once("END OF HEADER")
        .map(|(before, _)| format!("{before}END OF HEADER\n"))
        .expect("CNAV fixture header");
    let marker = "> EPH G01 CNAV\n";
    let body = fixture
        .split_once(marker)
        .map(|(_, after)| after.lines().take(8).collect::<Vec<_>>().join("\n"))
        .expect("G01 CNAV frame in fixture");
    // The real G01 body line keeps marker validation valid; its missing ninth
    // line must therefore take the CNAV-specific parser path.
    let malformed = format!("{header}{marker}{body}\n");
    let expected = NavParseError::TruncatedRecord("G01".to_string());

    assert_eq!(parse_nav(&malformed), Err(expected.clone()));

    let lenient = parse_nav_lenient(&malformed).expect("leniently parse truncated CNAV");
    assert!(
        lenient.records.is_empty(),
        "truncated CNAV must not be accepted"
    );
    assert_eq!(
        lenient.skipped,
        vec![SkippedNavBlock {
            satellite: "G01".to_string(),
            message: expected.to_string(),
            line: 10,
        }]
    );
}

#[test]
fn real_brdc4_cnav_field_decode_assertions() {
    let recs = cnav_fixture_records();

    let g01 = find_record(&recs, GnssSystem::Gps, 1, NavMessage::GpsCnav);
    assert_eq!(g01.week, 2425);
    assert_eq!(g01.toe, broadcast_time(GnssSystem::Gps, 2425, 91_800.0));
    assert_eq!(g01.toc, g01.toe);
    // The CNAV record states no issue of data; this once required `toe / 300`.
    assert_eq!(g01.issue_of_data, None);
    assert_eq!(
        g01.elements,
        KeplerianElements {
            crs: 9.717187500000e+01,
            delta_n: 4.521259757188e-09,
            m0: 3.002905234279e+00,
            cuc: 4.973262548447e-06,
            e: 1.797238946892e-03,
            cus: 1.971609890461e-06,
            sqrt_a: 5.153605301108e+03,
            toe_sow: 91_800.0,
            cic: -1.490116119385e-08,
            omega0: 1.006204385411e+00,
            cis: 1.676380634308e-08,
            i0: 9.570909719607e-01,
            crc: 3.388320312500e+02,
            omega: 2.052880215158e-01,
            omega_dot: -8.278859796934e-09,
            idot: 2.317953694933e-10,
        }
    );
    assert_eq!(
        g01.clock,
        ClockPolynomial {
            af0: 2.357618359383e-04,
            af1: -9.851675031314e-12,
            af2: 0.0,
            toc_sow: 91_800.0,
        }
    );
    assert_eq!(
        g01.group_delays,
        BroadcastGroupDelays::cnav(
            Some(-8.847564458847e-09),
            Some(-2.910383045673e-10),
            Some(5.646143108606e-09),
            Some(-5.529727786779e-10),
            Some(-6.693881005049e-10),
            None,
            None,
        )
    );
    assert_eq!(
        g01.broadcast_clock_group_delay_s().to_bits(),
        (-8.847564458847e-09_f64 - -2.910383045673e-10_f64).to_bits()
    );
    assert_eq!(g01.sv_health, 1.0);
    assert_eq!(g01.sv_accuracy_m, cnav_ura_nominal_m(0));
    // The CNAV record states no fit interval; this once required three hours.
    assert_eq!(g01.fit_interval_s, None);
    assert_eq!(
        g01.cnav.expect("CNAV extension"),
        CnavParameters {
            adot_m_s: 2.273559570312e-03,
            delta_n0_dot_rad_s2: -2.846972661500e-14,
            top: broadcast_time(GnssSystem::Gps, 2424, 603_900.0),
            ura_ed_index: 0,
            ura_ned0_index: -2,
            ura_ned1_index: 3,
            ura_ned2_index: 2,
            transmission_time_sow: 86_418.0,
            flags: Some(0),
        }
    );

    let j02_elements = KeplerianElements {
        crs: 2.412851562500e+02,
        delta_n: 2.005262098644e-09,
        m0: -1.627679154799e+00,
        cuc: 5.682930350304e-06,
        e: 7.564717344940e-02,
        cus: 1.508463174105e-05,
        sqrt_a: 6.493247072229e+03,
        toe_sow: 86_400.0,
        cic: 3.566965460777e-07,
        omega0: -5.759149624270e-01,
        cis: 6.007030606270e-07,
        i0: 6.879287396561e-01,
        crc: -2.813398437500e+02,
        omega: -1.583659658673e+00,
        omega_dot: -1.984311889462e-09,
        idot: -1.055579683417e-09,
    };
    let j02_clock = ClockPolynomial {
        af0: -6.807676982135e-07,
        af1: -1.776356839400e-13,
        af2: 0.0,
        toc_sow: 86_400.0,
    };

    let j02_cnav = find_record(&recs, GnssSystem::Qzss, 2, NavMessage::QzssCnav);
    assert_eq!(j02_cnav.week, 2425);
    assert_eq!(
        j02_cnav.toe,
        broadcast_time(GnssSystem::Qzss, 2425, 86_400.0)
    );
    assert_eq!(j02_cnav.toc, j02_cnav.toe);
    assert_eq!(j02_cnav.issue_of_data, None);
    assert_eq!(j02_cnav.elements, j02_elements);
    assert_eq!(j02_cnav.clock, j02_clock);
    assert_eq!(
        j02_cnav.group_delays,
        BroadcastGroupDelays::cnav(
            Some(3.201421350241e-10),
            Some(0.0),
            Some(-8.731149137020e-10),
            Some(-1.455191522837e-10),
            Some(-4.365574568510e-10),
            None,
            None,
        )
    );
    assert_eq!(j02_cnav.sv_health, 0.0);
    assert_eq!(j02_cnav.sv_accuracy_m, cnav_ura_nominal_m(-8));
    assert_eq!(j02_cnav.fit_interval_s, None);
    assert_eq!(
        j02_cnav.cnav.expect("CNAV extension"),
        CnavParameters {
            adot_m_s: 7.648849487305e-02,
            delta_n0_dot_rad_s2: -2.609579611854e-13,
            top: broadcast_time(GnssSystem::Qzss, 2425, 86_400.0),
            ura_ed_index: -8,
            ura_ned0_index: -3,
            ura_ned1_index: 0,
            ura_ned2_index: 0,
            transmission_time_sow: 82_806.0,
            flags: None,
        }
    );

    let j02_cnv2 = find_record(&recs, GnssSystem::Qzss, 2, NavMessage::QzssCnav2);
    assert_eq!(j02_cnv2.elements, j02_elements);
    assert_eq!(j02_cnv2.clock, j02_clock);
    assert_eq!(
        j02_cnv2.group_delays,
        BroadcastGroupDelays::cnav(
            Some(2.619344741106e-10),
            Some(0.0),
            Some(-8.440110832453e-10),
            Some(-1.164153218269e-10),
            Some(-4.074536263943e-10),
            Some(-2.910383045673e-10),
            Some(-1.164153218269e-10),
        )
    );
    assert_eq!(
        j02_cnv2.cnav.expect("CNV2 extension"),
        CnavParameters {
            adot_m_s: 7.648849487305e-02,
            delta_n0_dot_rad_s2: -2.609579611854e-13,
            top: broadcast_time(GnssSystem::Qzss, 2425, 86_400.0),
            ura_ed_index: -8,
            ura_ned0_index: -3,
            ura_ned1_index: 0,
            ura_ned2_index: 0,
            transmission_time_sow: 82_872.0,
            flags: None,
        }
    );
}

#[test]
fn real_brdc4_lnav_cnav_cross_check_within_model_bounds() {
    let recs = cnav_fixture_records();
    let mut saw_clock_difference = false;
    for prn in [1, 3] {
        let lnav = find_record(&recs, GnssSystem::Gps, prn, NavMessage::GpsLnav);
        let cnav = find_record(&recs, GnssSystem::Gps, prn, NavMessage::GpsCnav);
        assert_ne!(
            lnav.clock.af0.to_bits(),
            cnav.clock.af0.to_bits(),
            "fixture must compare independently decoded LNAV and CNAV clocks"
        );

        let lnav_tgd = lnav.group_delays.gps_tgd_s.expect("LNAV TGD");
        let cnav_tgd = cnav.group_delays.gps_tgd_s.expect("CNAV TGD");
        assert!(
            (cnav_tgd - lnav_tgd).abs() <= 4.0e-9,
            "G{prn:02} TGD difference too large"
        );
        assert!(
            (cnav.broadcast_clock_group_delay_s() - lnav_tgd).abs() <= 6.0e-9,
            "G{prn:02} L1 C/A correction differs too much from LNAV TGD"
        );

        for t_sow in [
            cnav.elements.toe_sow - 1.5 * SECONDS_PER_HOUR,
            cnav.elements.toe_sow,
            lnav.elements.toe_sow,
            cnav.elements.toe_sow + 1.5 * SECONDS_PER_HOUR,
        ] {
            let lnav_state = satellite_state(
                &lnav.elements,
                &lnav.clock,
                &lnav.constants(),
                t_sow,
                lnav.broadcast_clock_group_delay_s(),
                false,
            )
            .expect("LNAV state");
            let cnav_state = satellite_state_cnav(
                &cnav.elements,
                &cnav_rates_from_record(cnav),
                &cnav.clock,
                &cnav.constants(),
                t_sow,
                cnav.broadcast_clock_group_delay_s(),
            )
            .expect("CNAV state");
            let position_difference = distance_m(
                lnav_state
                    .orbit
                    .position()
                    .expect("LNAV position")
                    .as_array(),
                cnav_state
                    .orbit
                    .position()
                    .expect("CNAV position")
                    .as_array(),
            );
            assert!(
                position_difference <= 8.0,
                "G{prn:02} position differs by {position_difference} m at {t_sow}"
            );
            let lnav_clock_model = lnav_state.clock.dt_clock_poly_s + lnav_state.clock.dt_rel_s;
            let cnav_clock_model = cnav_state.clock.dt_clock_poly_s + cnav_state.clock.dt_rel_s;
            let clock_difference = (lnav_clock_model - cnav_clock_model).abs();
            saw_clock_difference |= clock_difference > 0.0;
            assert!(
                clock_difference <= 20.0e-9,
                "G{prn:02} clock model differs by {clock_difference} s at {t_sow}"
            );
        }
    }
    assert!(
        saw_clock_difference,
        "LNAV/CNAV clock comparison must not collapse to identical records"
    );
}

#[test]
fn real_brdc4_store_selects_qzss_cnav_and_keeps_legacy_preference() {
    use crate::spp::EphemerisSource;

    let text = cnav_fixture_text();
    let recs = parse_nav(&text).expect("parse real CNAV fixture");
    let store = BroadcastStore::from_nav(&text).expect("build default store");
    // The trim's GPS CNAV records state nonzero health. The store holds them and never
    // selects them for a state: RTKLIB `satexclude` excludes the selected record, so a
    // query at their epochs yields the legacy record under the legacy preference and no
    // record under the modern one, whose selection is the excluded CNAV record.
    let gps_cnav: Vec<&BroadcastRecord> = store
        .records()
        .iter()
        .filter(|record| record.message == NavMessage::GpsCnav)
        .collect();
    assert_eq!(gps_cnav.len(), 2, "the GPS CNAV records are held");
    assert!(gps_cnav.iter().all(|record| record.sv_health != 0.0));
    let mut modern = BroadcastStore::from_nav(&text).expect("build modern store");
    modern.set_message_preference(NavMessagePreference::PreferModern);
    let mut latest = modern.clone();
    latest.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
    modern.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    for record in &gps_cnav {
        let t = toe_as_j2000_s(record);
        assert_eq!(
            store
                .select_record_at(record.satellite_id, t)
                .expect("legacy record")
                .message,
            NavMessage::GpsLnav
        );
        assert_eq!(modern.select_record_at(record.satellite_id, t), None);
        // The latest usable record is the healthy legacy one.
        assert_eq!(
            latest
                .select_record_at(record.satellite_id, t)
                .expect("legacy record")
                .message,
            NavMessage::GpsLnav
        );
        assert_eq!(
            modern.position_clock_at_j2000_s(record.satellite_id, t),
            None
        );
    }
    assert_eq!(
        store
            .records()
            .iter()
            .filter(|record| record.message == NavMessage::QzssCnav)
            .count(),
        1
    );
    assert_eq!(
        store
            .records()
            .iter()
            .filter(|record| record.message == NavMessage::QzssCnav2)
            .count(),
        1
    );

    // J02 LNAV states health 1, bit 0, which RTKLIB `satexclude` masks for QZSS
    // (`svh &= 0xFE`), so the legacy preference selects and evaluates the LNAV record.
    let qzss_lnav = find_record(&recs, GnssSystem::Qzss, 2, NavMessage::QzssLnav);
    assert_eq!(qzss_lnav.sv_health, 1.0);
    let lnav_query = toe_as_j2000_s(qzss_lnav);
    assert_eq!(
        store
            .select_record_at(qzss_lnav.satellite_id, lnav_query)
            .map(|record| record.message),
        Some(NavMessage::QzssLnav)
    );
    let (lnav_position, _) = store
        .position_clock_at_j2000_s(qzss_lnav.satellite_id, lnav_query)
        .expect("default store evaluates QZSS LNAV");
    let lnav_expected = satellite_state(
        &qzss_lnav.elements,
        &qzss_lnav.clock,
        &qzss_lnav.constants(),
        qzss_lnav.elements.toe_sow,
        qzss_lnav.broadcast_clock_group_delay_s(),
        false,
    )
    .expect("QZSS LNAV state");
    assert_eq!(
        lnav_position.map(f64::to_bits),
        lnav_expected
            .orbit
            .position()
            .expect("QZSS LNAV position")
            .as_array()
            .map(f64::to_bits)
    );

    // A store from the same file with the modern preference evaluates the QZSS CNAV record.
    let mut store = BroadcastStore::from_nav(&text).expect("build modern store");
    store.set_message_preference(NavMessagePreference::PreferModern);
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let qzss = find_record(&recs, GnssSystem::Qzss, 2, NavMessage::QzssCnav);
    let query = toe_as_j2000_s(qzss);
    let (position, _) = store
        .position_clock_at_j2000_s(qzss.satellite_id, query)
        .expect("modern store evaluates QZSS CNAV");
    let clock = single_frequency_clock_s(&store, qzss.satellite_id, query);
    let expected = satellite_state_cnav(
        &qzss.elements,
        &cnav_rates_from_record(qzss),
        &qzss.clock,
        &qzss.constants(),
        qzss.elements.toe_sow,
        qzss.broadcast_clock_group_delay_s(),
    )
    .expect("QZSS CNAV state");
    let expected_position = expected.orbit.position().expect("QZSS position").as_array();
    assert_eq!(
        position.map(f64::to_bits),
        expected_position.map(f64::to_bits)
    );
    assert_eq!(clock.to_bits(), expected.clock.dt_clock_total_s.to_bits());

    // The CNAV record states nonzero health, which only the nearest-reference selection
    // of a store from `new` keeps.
    let mut all_store = BroadcastStore::new(recs.clone()).expect("manual mixed-message store");
    all_store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let gps = find_record(&recs, GnssSystem::Gps, 1, NavMessage::GpsCnav);
    let gps_query = toe_as_j2000_s(gps);
    let legacy_clock = single_frequency_clock_s(&all_store, gps.satellite_id, gps_query);
    let lnav = find_record(&recs, GnssSystem::Gps, 1, NavMessage::GpsLnav);
    let lnav_expected = satellite_state(
        &lnav.elements,
        &lnav.clock,
        &lnav.constants(),
        gps.elements.toe_sow,
        lnav.broadcast_clock_group_delay_s(),
        false,
    )
    .expect("LNAV state at CNAV toe");
    assert_eq!(
        legacy_clock.to_bits(),
        lnav_expected.clock.dt_clock_total_s.to_bits()
    );

    all_store.set_message_preference(NavMessagePreference::PreferModern);
    let modern_clock = single_frequency_clock_s(&all_store, gps.satellite_id, gps_query);
    let cnav_expected = satellite_state_cnav(
        &gps.elements,
        &cnav_rates_from_record(gps),
        &gps.clock,
        &gps.constants(),
        gps.elements.toe_sow,
        gps.broadcast_clock_group_delay_s(),
    )
    .expect("GPS CNAV state");
    assert_eq!(
        modern_clock.to_bits(),
        cnav_expected.clock.dt_clock_total_s.to_bits()
    );
}

#[test]
fn rinex_v4_empty_eph_frame_is_truncated_record() {
    let text = format!("{V4_NAV_HEADER}> EPH G01 LNAV\n");

    assert!(matches!(
        parse_nav(&text),
        Err(NavParseError::TruncatedRecord(_))
    ));
}

#[test]
fn rinex_v4_rejects_marker_body_satellite_mismatch() {
    let text = format!("{V4_NAV_HEADER}> EPH E01 INAV\n{}", join(G01_LINES));

    let err = parse_nav(&text).expect_err("marker SV must match body SV");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "E01".to_string(),
            field: "frame marker",
        }
    );
}

#[test]
fn rinex_v4_rejects_marker_message_for_body_system_mismatch() {
    let text = format!("{V4_NAV_HEADER}> EPH E01 D1\n{}", join(E01_LINES));

    let err = parse_nav(&text).expect_err("marker message must match body constellation");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "E01".to_string(),
            field: "message",
        }
    );
}

#[test]
fn rejects_out_of_range_toc_epoch_month() {
    for month in ["00", "13"] {
        let err = parse_nav(&gps_nav_text_with_month(month))
            .expect_err("out-of-range TOC epoch month must be a parse error");
        assert_eq!(
            err,
            NavParseError::BadField {
                satellite: "G01".to_string(),
                field: "toc epoch",
            }
        );
    }
}

#[test]
fn rejects_out_of_range_toc_epoch_date_time() {
    for (start, end, value) in [(12, 14, "31"), (15, 17, "24"), (21, 23, "60")] {
        let err = parse_nav(&gps_nav_text_with_epoch_field(start, end, value))
            .expect_err("out-of-range TOC epoch field must be a parse error");
        assert_eq!(
            err,
            NavParseError::BadField {
                satellite: "G01".to_string(),
                field: "toc epoch",
            }
        );
    }
}

#[test]
fn rejects_out_of_range_glonass_utc_epoch() {
    let mut lines = r01_glonass_lines();
    lines[0].replace_range(12..14, "31");

    let err = parse_glonass(&glonass_text(&lines))
        .expect_err("out-of-range GLONASS UTC epoch must be a parse error");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "R01".to_string(),
            field: "epoch",
        }
    );
}

#[test]
fn glonass_utc_epoch_accepts_leap_second_label() {
    let mut lines = r01_glonass_lines();
    lines[0].replace_range(4..8, "2016");
    lines[0].replace_range(9..11, "12");
    lines[0].replace_range(12..14, "31");
    lines[0].replace_range(15..17, "23");
    lines[0].replace_range(18..20, "59");
    lines[0].replace_range(21..23, "60");

    let recs = parse_glonass(&glonass_text(&lines)).expect("GLONASS leap-second epoch");
    assert_eq!(recs.len(), 1);
    let stated = crate::astro::time::civil::j2000_seconds(2016, 12, 31, 23, 59, 60.0);
    assert_eq!(recs[0].epoch_utc_j2000_s, stated);
    // 23:59:60 is 2017-01-01 00:00:00 on the seconds count, already on the 15-minute
    // grid, so the reference epoch is the stated one.
    assert_eq!(recs[0].toe_utc_j2000_s, stated);
}

#[test]
fn glonass_utc_epoch_rejects_invalid_leap_second_range() {
    for second in ["61", "-1"] {
        let mut lines = r01_glonass_lines();
        lines[0].replace_range(21..23, second);
        let err = parse_glonass(&glonass_text(&lines))
            .expect_err("invalid GLONASS UTC seconds must be a parse error");
        assert_eq!(
            err,
            NavParseError::BadField {
                satellite: "R01".to_string(),
                field: "epoch",
            }
        );
    }
}

#[test]
fn rinex_v4_message_type_comes_from_the_marker() {
    // The v3 data-source-word rule infers F/NAV for this Galileo block...
    let v3_text = format!("{V3_NAV_HEADER}{}", join(E01_LINES));
    let v3 = parse_nav(&v3_text).expect("parse v3 NAV");
    assert_eq!(
        v3[0].message,
        NavMessage::GalileoFnav,
        "v3 infers F/NAV here"
    );
    assert_eq!(
        v3[0].broadcast_clock_group_delay_s(),
        -1.862645149231e-09,
        "F/NAV uses Galileo BGD E5a/E1"
    );

    // ...but a v4 marker that says INAV is authoritative.
    let v4_text = format!("{V4_NAV_HEADER}> EPH E01 INAV\n{}", join(E01_LINES));
    let v4 = parse_nav(&v4_text).expect("parse v4 NAV");
    assert_eq!(v4.len(), 1);
    assert_eq!(
        v4[0].message,
        NavMessage::GalileoInav,
        "v4 message must come from the marker token, not the data-source word"
    );
    assert_eq!(
        v4[0].broadcast_clock_group_delay_s(),
        0.0,
        "v4 INAV marker uses Galileo BGD E5b/E1"
    );
}

#[test]
fn broadcast_reference_times_are_scale_tagged_by_constellation() {
    let recs = records();

    for (system, expected_scale) in [
        (GnssSystem::Gps, TimeScale::Gpst),
        (GnssSystem::Galileo, TimeScale::Gst),
        (GnssSystem::BeiDou, TimeScale::Bdt),
    ] {
        let rec = recs
            .iter()
            .find(|rec| rec.satellite_id.system == system)
            .unwrap_or_else(|| panic!("fixture should contain {system:?} records"));

        assert_eq!(rec.time_scale(), expected_scale, "{system:?} record scale");
        assert_eq!(rec.toe.system, expected_scale, "{system:?} toe scale");
        assert_eq!(rec.toc.system, expected_scale, "{system:?} toc scale");
        assert_eq!(rec.toe.week, rec.week, "{system:?} toe week");
        assert_eq!(rec.toc.week, rec.week, "{system:?} toc week");
        assert_eq!(rec.toe.tow_s.to_bits(), rec.elements.toe_sow.to_bits());
        assert_eq!(rec.toc.tow_s.to_bits(), rec.clock.toc_sow.to_bits());
    }
}

#[test]
fn toc_week_comes_from_clock_epoch_across_rollover() {
    let mut lines = g01_lines();
    lines[0].replace_range(4..23, "2020 06 28 00 00 00");
    lines[3].replace_range(4..23, " 6.045000000000e+05");

    let recs = parse_nav(&nav_text(&lines)).expect("parse week-rollover NAV record");
    let rec = &recs[0];

    assert_eq!(rec.week, 2111, "broadcast toe week remains from ORBIT-5");
    assert_eq!(rec.toe.week, 2111, "toe uses broadcast week");
    assert_eq!(rec.toe.tow_s.to_bits(), 604_500.0_f64.to_bits());
    assert_eq!(
        rec.toc.week, 2112,
        "toc week must be derived from the clock epoch line"
    );
    assert_eq!(rec.toc.tow_s.to_bits(), 0.0_f64.to_bits());
    assert_eq!(rec.clock.toc_sow.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn accepts_v4_nav_header_rejects_v4_non_nav() {
    // A 4.00 NAV header with one frame parses.
    let ok = format!("{V4_NAV_HEADER}> EPH G01 LNAV\n{}", join(G01_LINES));
    assert_eq!(parse_nav(&ok).expect("v4 NAV header accepted").len(), 1);

    // A 4.00 header that is not a navigation file (column 20 != 'N') is rejected.
    let bogus = &format!(
        "{}{}",
        header_record(
            "     4.00           OBSERVATION DATA    M",
            "RINEX VERSION / TYPE"
        ),
        header_record("", "END OF HEADER")
    );
    assert!(matches!(
        parse_nav(bogus),
        Err(NavParseError::UnsupportedHeader(_))
    ));
}

#[test]
fn from_nav_keeps_supported_messages_and_excludes_unhealthy_selections() {
    use crate::spp::EphemerisSource;

    let store = BroadcastStore::from_nav(&fixture_text()).expect("parse NAV");
    let recs = store.records();
    assert!(!recs.is_empty());
    // Every kept record is a supported single-frequency message: GPS/QZSS LNAV,
    // Galileo I/NAV, or BeiDou D1/D2. Galileo F/NAV is left out.
    assert!(
        recs.iter().all(|r| matches!(
            r.message,
            NavMessage::GpsLnav
                | NavMessage::QzssLnav
                | NavMessage::GalileoInav
                | NavMessage::BeidouD1
                | NavMessage::BeidouD2
        )),
        "an unsupported message type was kept"
    );
    for sys in [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou] {
        assert!(
            recs.iter().any(|r| r.satellite_id.system == sys),
            "no {sys:?} records kept"
        );
    }
    assert!(
        recs.iter().all(|r| r.message != NavMessage::GalileoFnav),
        "Galileo F/NAV must be excluded"
    );
    // The fixture's BeiDou set includes the geostationary C05 (a D2 message).
    assert!(
        recs.iter().any(|r| r.satellite_id
            == GnssSatelliteId::new(GnssSystem::BeiDou, 5).expect("valid satellite id")
            && r.message == NavMessage::BeidouD2),
        "expected the geostationary C05 (D2) record"
    );
    // Unhealthy records (the fixture's E14 and E18 state health 48 and 390) are held;
    // a query that selects one has no state, as RTKLIB `satexclude` excludes it.
    let unhealthy: Vec<&BroadcastRecord> = recs.iter().filter(|r| r.sv_health != 0.0).collect();
    assert!(!unhealthy.is_empty(), "the fixture holds unhealthy records");
    for record in unhealthy {
        let t = toe_as_j2000_s(record) + 1.0;
        assert_eq!(store.select_record_at(record.satellite_id, t), None);
        assert_eq!(
            store.position_clock_at_j2000_s(record.satellite_id, t),
            None
        );
    }
}

#[test]
fn a_wrong_week_epoch_has_no_ephemeris() {
    use crate::spp::EphemerisSource;
    let store = BroadcastStore::from_nav(&fixture_text()).expect("parse NAV");
    let sat = store.records()[0].satellite_id;

    // 2020-06-25 12:00 GPST as a J2000 second: a usable epoch for this product.
    let t_ok = 646_358_400.0_f64;
    assert!(
        store.position_clock_at_j2000_s(sat, t_ok).is_some(),
        "expected ephemeris at a valid epoch"
    );

    // The same wall-clock one week earlier: the nearest record is a week stale,
    // so the store must report no ephemeris rather than extrapolating a wrong
    // week's elements.
    let t_wrong_week = t_ok - SECONDS_PER_WEEK;
    assert!(
        store.position_clock_at_j2000_s(sat, t_wrong_week).is_none(),
        "a wrong-week epoch must not silently produce an ephemeris"
    );
}

/// The J2000 second at which a record's reference epoch (`toe`) occurs, given the
/// satellite's timescale. BeiDou runs on BDT (= GPST - 14 s) with its week epoch
/// 1356 weeks after the GPS epoch; GPS/Galileo are GPST-aligned.
fn toe_as_j2000_s(rec: &BroadcastRecord) -> f64 {
    let toe_continuous = f64::from(rec.week) * SECONDS_PER_WEEK + rec.elements.toe_sow;
    let gps_epoch_to_j2000 = 630_763_200.0;
    if rec.satellite_id.system == GnssSystem::BeiDou {
        toe_continuous + 14.0 + 1356.0 * SECONDS_PER_WEEK - gps_epoch_to_j2000
    } else {
        toe_continuous - gps_epoch_to_j2000
    }
}

#[test]
fn broadcast_store_evaluates_beidou_including_geo() {
    use crate::spp::EphemerisSource;

    let store = BroadcastStore::from_nav(&fixture_text()).expect("parse NAV");
    // The geostationary C05 and a MEO (C19+) BeiDou satellite, evaluated at each
    // one's own reference epoch through the store's BDT timescale mapping.
    let geo = GnssSatelliteId::new(GnssSystem::BeiDou, 5).expect("valid satellite id");
    let meo = store
        .records()
        .iter()
        .map(|r| r.satellite_id)
        .find(|s| s.system == GnssSystem::BeiDou && s.prn >= 19)
        .expect("a BeiDou MEO satellite");

    for (sat, lo_km, hi_km) in [(geo, 41_000.0, 43_000.0), (meo, 27_000.0, 29_000.0)] {
        let rec = store
            .records()
            .iter()
            .find(|r| r.satellite_id == sat)
            .unwrap();
        let t = toe_as_j2000_s(rec);
        let (pos, _clk) = store
            .position_clock_at_j2000_s(sat, t)
            .unwrap_or_else(|| panic!("{sat:?} should evaluate at its toe"));
        let radius_km = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt() / 1000.0;
        assert!(
            (lo_km..hi_km).contains(&radius_km),
            "{sat:?} radius {radius_km} km out of band"
        );
    }
    // The geostationary satellite sits near the equatorial plane.
    let c05 = store
        .records()
        .iter()
        .find(|r| r.satellite_id == geo)
        .unwrap();
    let (geo_pos, _) = store
        .position_clock_at_j2000_s(geo, toe_as_j2000_s(c05))
        .unwrap();
    #[allow(clippy::disallowed_methods)] // literal exponents
    let radius = (geo_pos[0].powi(2) + geo_pos[1].powi(2) + geo_pos[2].powi(2)).sqrt();
    assert!(
        geo_pos[2].abs() / radius < 0.2,
        "GEO should be near-equatorial"
    );
}

#[test]
fn broadcast_store_rejects_invalid_manual_ephemerides() {
    let mut rec = records()[0];

    rec.elements.sqrt_a = f64::NAN;
    let err = match BroadcastStore::new(vec![rec]) {
        Ok(_) => panic!("non-finite manual ephemeris must be rejected"),
        Err(err) => err,
    };
    assert!(
        matches!(err, crate::Error::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );

    let mut rec = records()[0];
    rec.fit_interval_s = Some(f64::INFINITY);
    let err = match BroadcastStore::new(vec![rec]) {
        Ok(_) => panic!("non-finite fit interval must be rejected"),
        Err(err) => err,
    };
    assert!(
        matches!(err, crate::Error::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );

    let mut rec = records()[0];
    rec.group_delays = BroadcastGroupDelays::gps_lnav(f64::NAN);
    let err = match BroadcastStore::new(vec![rec]) {
        Ok(_) => panic!("non-finite group delay must be rejected"),
        Err(err) => err,
    };
    assert!(
        matches!(err, crate::Error::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );
}

/// A minimal evaluable record of `system` with its `toe` and `toc` at `toe_sow` of week
/// 2111; only the system, reference times and issue matter to selection.
fn selection_record(system: GnssSystem, toe_sow: f64, issue: u32) -> BroadcastRecord {
    use crate::broadcast::{ClockPolynomial, KeplerianElements};
    let message = match system {
        GnssSystem::Galileo => NavMessage::GalileoInav,
        GnssSystem::BeiDou => NavMessage::BeidouD1,
        GnssSystem::Qzss => NavMessage::QzssLnav,
        GnssSystem::Navic => NavMessage::NavicLnav,
        _ => NavMessage::GpsLnav,
    };
    BroadcastRecord {
        satellite_id: GnssSatelliteId::new(system, 30).expect("valid satellite id"),
        message,
        issue_of_data: Some(BroadcastIssue { issue, message }),
        week: 2111,
        toe: broadcast_time(system, 2111, toe_sow),
        toc: broadcast_time(system, 2111, toe_sow),
        elements: KeplerianElements {
            sqrt_a: 5153.0,
            e: 0.001,
            m0: 0.0,
            delta_n: 0.0,
            omega0: 0.0,
            i0: 0.9,
            omega: 0.0,
            omega_dot: 0.0,
            idot: 0.0,
            cuc: 0.0,
            cus: 0.0,
            crc: 0.0,
            crs: 0.0,
            cic: 0.0,
            cis: 0.0,
            toe_sow,
        },
        clock: ClockPolynomial {
            af0: 0.0,
            af1: 0.0,
            af2: 0.0,
            toc_sow: toe_sow,
        },
        group_delays: BroadcastGroupDelays::default(),
        cnav: None,
        sv_health: 0.0,
        sv_accuracy_m: Some(2.0),
        fit_interval_s: None,
        stated: StatedNavFields::default(),
    }
}

/// RTKLIB `seleph` bounds the distance from a query to `toe` per system (`rtklib.h`):
/// GPS, QZSS and NavIC `MAXDTOE + 1` = 7201 s, Galileo `MAXDTOE_GAL` = 14400 s, BeiDou
/// `MAXDTOE_CMP + 1` = 21601 s, the limit itself included. The fit interval does not
/// enter: a GPS record stating a 4-hour fit is served 7201 s from its `toe`, not 7200 s.
#[test]
fn keplerian_selection_limits_are_rtklib_seleph_per_system() {
    use crate::spp::EphemerisSource;

    for (system, limit) in [
        (GnssSystem::Gps, 7_201.0),
        (GnssSystem::Qzss, 7_201.0),
        (GnssSystem::Navic, 7_201.0),
        (GnssSystem::Galileo, 14_400.0),
        (GnssSystem::BeiDou, 21_601.0),
    ] {
        let mut record = selection_record(system, 0.0, 7);
        record.fit_interval_s = Some(4.0 * SECONDS_PER_HOUR);
        let sat = record.satellite_id;
        let toe = toe_as_j2000_s(&record);
        let store = BroadcastStore::new(vec![record]).expect("valid manual store");
        assert!(
            store.position_clock_at_j2000_s(sat, toe + limit).is_some(),
            "{system:?}: {limit} s after toe is inside the limit"
        );
        assert!(
            store
                .position_clock_at_j2000_s(sat, toe + limit + 1.0e-3)
                .is_none(),
            "{system:?}: past {limit} s after toe is outside the limit"
        );
        if system == GnssSystem::Galileo {
            // RTKLIB `seleph` skips a Galileo record whose toe is not before the query
            // ("AOD<=0").
            assert!(store.position_clock_at_j2000_s(sat, toe).is_none());
            assert!(store.position_clock_at_j2000_s(sat, toe - 60.0).is_none());
        } else {
            assert!(store.position_clock_at_j2000_s(sat, toe - limit).is_some());
            assert!(store
                .position_clock_at_j2000_s(sat, toe - limit - 1.0e-3)
                .is_none());
        }
    }
}

/// A Galileo query five minutes before a new IODnav's `toe` is served by the earlier
/// record, as RTKLIB `seleph` serves it; the nearer, later record is not used before its
/// `toe`.
#[test]
fn galileo_selection_waits_for_the_new_toe() {
    let old = selection_record(GnssSystem::Galileo, 3_600.0, 10);
    let new = selection_record(GnssSystem::Galileo, 7_200.0, 11);
    let sat = old.satellite_id;
    let query = toe_as_j2000_s(&new) - 300.0;
    let store = BroadcastStore::new(vec![old, new]).expect("valid manual store");
    let selected = store
        .select_record_at(sat, query)
        .expect("a Galileo record");
    assert_eq!(selected.issue_of_data.expect("issue").issue, 10);
}

/// Two records the same distance from a query: RTKLIB `seleph` keeps the later
/// candidate (`t<=tmin`). The candidates are in transmission-time order, then `toe`
/// order, so here the one with the later `toe` is selected.
#[test]
fn equidistant_records_select_the_later_candidate() {
    let early = selection_record(GnssSystem::Gps, 0.0, 1);
    let late = selection_record(GnssSystem::Gps, 7_200.0, 2);
    let sat = early.satellite_id;
    let query = toe_as_j2000_s(&early) + 3_600.0;
    for records in [vec![early, late], vec![late, early]] {
        let store = BroadcastStore::new(records).expect("valid manual store");
        let selected = store.select_record_at(sat, query).expect("a record");
        assert_eq!(selected.issue_of_data.expect("issue").issue, 2);
    }
}

/// RTKLIB `uniqeph` sorts the records by transmission time and drops one that repeats
/// the satellite, `toe` and issue of the record kept before it. Of two copies of a data
/// set, the one transmitted first is the one selected, whichever comes first in the file.
#[test]
fn repeated_data_sets_keep_the_first_transmitted() {
    let mut first = selection_record(GnssSystem::Gps, 0.0, 5);
    first.stated.transmission_time_sow = Some(-600.0 + SECONDS_PER_WEEK);
    first.clock.af0 = 1.0e-6;
    let mut second = selection_record(GnssSystem::Gps, 0.0, 5);
    second.stated.transmission_time_sow = Some(0.0);
    second.clock.af0 = 2.0e-6;
    let sat = first.satellite_id;
    let query = toe_as_j2000_s(&first) + 60.0;
    for records in [vec![first, second], vec![second, first]] {
        let store = BroadcastStore::new(records).expect("valid manual store");
        let selected = store.select_record_at(sat, query).expect("a record");
        assert_eq!(selected.clock.af0, 1.0e-6);
    }
}

#[test]
fn broadcast_store_rejects_unsupported_systems() {
    use crate::spp::EphemerisSource;

    // `BroadcastStore::new` accepts arbitrary records; a GLONASS satellite (a
    // non-Keplerian state-vector model) must report no ephemeris rather than be
    // evaluated with the wrong model.
    let mut rec = selection_record(GnssSystem::Gps, 0.0, 0);
    let sat = GnssSatelliteId::new(GnssSystem::Glonass, 1).expect("valid satellite id");
    rec.satellite_id = sat;
    let store = BroadcastStore::new(vec![rec]).expect("valid unsupported-system manual store");
    assert!(
        store
            .position_clock_at_j2000_s(sat, 646_358_400.0)
            .is_none(),
        "an unsupported system must report no ephemeris"
    );
}

#[test]
fn rinex_302_gps_fit_interval_flag_one_reads_as_six_hours() {
    use crate::spp::EphemerisSource;

    let mut lines = g01_lines();
    lines[7] = replace_orbit_field(&lines[7], 1, "1.000000000000e+00");
    let text = nav_text_with_version("3.02", &lines);

    let recs = parse_nav(&text).expect("parse RINEX 3.02 GPS record");
    assert_eq!(recs.len(), 1);
    let rec = recs[0];
    let fit = rec.fit_interval_s.expect("GPS fit interval");
    assert_eq!(
        fit,
        6.0 * SECONDS_PER_HOUR,
        "legacy flag 1 must decode as literal six hours (21600 s) per RINEX 3.02 Table A6"
    );
    assert_eq!(fit, GPS_LEGACY_EXTENDED_FIT_INTERVAL_S);
    assert_eq!(rec.stated.orbit7_field2, Some(1.0), "the flag as stated");

    // The fit interval is metadata: selection keeps RTKLIB's 7201 s limit. This test
    // once required the record to serve queries up to 3 h from toe (half the fit).
    let sat = rec.satellite_id;
    let toe = toe_as_j2000_s(&rec);
    let store = BroadcastStore::new(recs).expect("valid manual fit-boundary records");
    assert!(store
        .position_clock_at_j2000_s(sat, toe + 7_201.0)
        .is_some());
    assert!(store
        .position_clock_at_j2000_s(sat, toe + 2.5 * SECONDS_PER_HOUR)
        .is_none());
}

#[test]
fn modern_gps_fit_interval_field_remains_hours_valued() {
    let mut lines = g01_lines();
    lines[7] = replace_orbit_field(&lines[7], 1, "6.000000000000e+00");
    let text = nav_text_with_version("3.05", &lines);

    let recs = parse_nav(&text).expect("parse modern GPS record");
    assert_eq!(recs.len(), 1);
    assert_eq!(
        recs[0].fit_interval_s,
        Some(6.0 * SECONDS_PER_HOUR),
        "modern fit interval is hours"
    );
}

#[test]
fn gps_fit_interval_field_distinguishes_blank_zero_value_and_malformed() {
    // Place a value in ORBIT-7 field 2 (columns 23..42): 23 leading blanks then
    // the field, so `field(line, 23, 42)` reads exactly the value.
    let with_field2 = |val: &str| format!("{:23}{:<19}", "", val);
    let legacy = NavVersion::new(3, 2);
    let modern = NavVersion::new(3, 5);
    let v2 = NavVersion::new(2, 11);
    let read = |line: &str, version| gps_fit_interval_s(line, Layout::V3, version);

    // Blank/absent -> None across both modern and legacy headers per RINEX Section 6.6.
    assert_eq!(read(&with_field2(""), modern), Ok(None));
    assert_eq!(read(&with_field2(""), legacy), Ok(None));

    // Modern numeric zero represents missing/unpopulated field -> None, as RINEX 2.11
    // states for its hours field ("zero if not known").
    assert_eq!(read(&with_field2("0.000000000000e+00"), modern), Ok(None));
    assert_eq!(read(&with_field2("0.000000000000e+00"), v2), Ok(None));

    // Legacy RINEX 3.02 Table A6 explicitly defines flag 0 = 4 hours.
    assert_eq!(
        read(&with_field2("0.000000000000e+00"), legacy),
        Ok(Some(GPS_NOMINAL_FIT_INTERVAL_S))
    );

    // Legacy RINEX 3.02 Table A6 explicitly defines flag 1 = 6 hours (extended fit).
    assert_eq!(
        read(&with_field2("1.000000000000e+00"), legacy),
        Ok(Some(GPS_LEGACY_EXTENDED_FIT_INTERVAL_S))
    );

    // Modern RINEX and RINEX 2 keep the numeric field hours-valued: 1.0 h = 3600 s.
    assert_eq!(
        read(&with_field2("1.000000000000e+00"), modern),
        Ok(Some(SECONDS_PER_HOUR))
    );
    assert_eq!(
        read(&with_field2("4.000000000000e+00"), v2),
        Ok(Some(4.0 * SECONDS_PER_HOUR))
    );

    // A nonzero interval is taken verbatim (hours -> seconds): 6.0 h = 21600 s.
    assert_eq!(
        read(&with_field2("6.000000000000e+00"), modern),
        Ok(Some(6.0 * SECONDS_PER_HOUR))
    );

    // Present but non-numeric -> an error, not a silent substitution.
    assert!(read(&with_field2("garbage"), modern).is_err());

    // Negative interval -> an error.
    assert!(read(&with_field2("-1.000000000000e+00"), modern).is_err());
}

#[test]
fn gps_fit_interval_modern_zero_and_blank_read_as_unknown() {
    // 1. Modern header with blank field 2
    let mut lines = g01_lines();
    lines[7] = blank_orbit_field(&lines[7], 1);
    let text = nav_text_with_version("3.05", &lines);
    let recs = parse_nav(&text).expect("parse modern GPS record with blank fit interval");
    assert_eq!(recs.len(), 1);
    assert_eq!(
        recs[0].fit_interval_s, None,
        "blank fit interval decodes to None"
    );
    assert_eq!(recs[0].stated.orbit7_field2, None);

    // 2. Modern header with 0.0 field 2
    let mut lines = g01_lines();
    lines[7] = replace_orbit_field(&lines[7], 1, "0.000000000000e+00");
    let text = nav_text_with_version("3.05", &lines);
    let recs = parse_nav(&text).expect("parse modern GPS record with zero fit interval");
    assert_eq!(recs.len(), 1);
    assert_eq!(
        recs[0].fit_interval_s, None,
        "modern zero fit interval decodes to None under missing-value rule"
    );
    assert_eq!(
        recs[0].stated.orbit7_field2,
        Some(0.0),
        "the zero as stated"
    );

    // 3. Legacy header with flag 0
    let text = nav_text_with_version("3.02", &lines);
    let recs = parse_nav(&text).expect("parse legacy GPS record with flag 0");
    assert_eq!(recs.len(), 1);
    assert_eq!(
        recs[0].fit_interval_s,
        Some(GPS_NOMINAL_FIT_INTERVAL_S),
        "legacy flag 0 decodes to nominal 4 hours per RINEX 3.02 Table A6"
    );
}

#[test]
fn mixed_constellation_solve_recovers_the_receiver() {
    use crate::spp::{
        solve, test_support, Corrections, KlobucharCoeffs, Observation, SatModelEnv, SolveInputs,
        SppModelRecipe, SurfaceMet, ELEVATION_MASK_RAD,
    };

    // The default store carries both GPS LNAV and Galileo I/NAV (healthy).
    let store = BroadcastStore::from_nav(&fixture_text()).expect("parse NAV");
    let t_rx = 646_358_400.0_f64;
    let sod = 12.0 * SECONDS_PER_HOUR;
    let doy = 177.5;
    let x_true = [3_512_900.0, 780_500.0, 5_248_700.0];
    let corr = Corrections::NONE;
    let kl = KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };
    let met = SurfaceMet {
        pressure_hpa: 1013.25,
        temperature_k: 288.15,
        relative_humidity: 0.5,
    };

    let mut sats: Vec<_> = store.records().iter().map(|r| r.satellite_id).collect();
    sats.sort_unstable();
    sats.dedup();

    let mut observations = Vec::new();
    let (mut have_gps, mut have_gal) = (false, false);
    for sat in sats {
        let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
        let env = SatModelEnv {
            eph: &store,
            t_rx_j2000_s: t_rx,
            receive_epoch: None,
            t_rx_second_of_day_s: sod,
            day_of_year: doy,
            corrections: corr,
            met: crate::spp::ModelMet::Stated(met),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        if let Some(m) = test_support::self_consistent_model_for_test(&env, sat, x_true, 0.0, &kl) {
            if m.el_rad >= ELEVATION_MASK_RAD {
                observations.push(Observation {
                    satellite_id: sat,
                    pseudorange_m: m.p_hat_m,
                });
                have_gps |= sat.system == GnssSystem::Gps;
                have_gal |= sat.system == GnssSystem::Galileo;
            }
        }
    }
    assert!(
        have_gps && have_gal,
        "fixture must yield both GPS and Galileo observations"
    );

    let mut inputs = SolveInputs {
        observations,
        t_rx_j2000_s: t_rx,
        t_rx_second_of_day_s: sod,
        day_of_year: doy,
        initial_guess: [
            x_true[0] + 1000.0,
            x_true[1] - 1000.0,
            x_true[2] + 1000.0,
            0.0,
        ],
        corrections: corr,
        klobuchar: kl,
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: std::collections::BTreeMap::new(),
        met,
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    };
    // The pseudoranges the default solve predicts at the truth: RTKLIB `satposs`
    // places the satellites and `prange` takes the group delay of each satellite's
    // first record, where the store's own selection can read another record.
    inputs.observations =
        test_support::estpos_consistent_observations_for_test(&store, &inputs, x_true, &|_| 0.0);

    // The combined GPS+Galileo solve carries a per-system clock (a reference
    // clock plus the GPS/Galileo inter-system bias), so it recovers the receiver
    // from the mixed set. The geometry also yields a multi-system DOP.
    let sol = solve(&store, &inputs, true).expect("mixed-constellation solve");
    let p = sol.position;
    #[allow(clippy::disallowed_methods)] // literal exponents
    let err =
        ((p.x_m - x_true[0]).powi(2) + (p.y_m - x_true[1]).powi(2) + (p.z_m - x_true[2]).powi(2))
            .sqrt();
    assert!(
        err < 1.0e-3,
        "mixed solve recovered position off by {err} m"
    );

    let used_gps = sol.used_sats.iter().any(|s| s.system == GnssSystem::Gps);
    let used_gal = sol
        .used_sats
        .iter()
        .any(|s| s.system == GnssSystem::Galileo);
    assert!(
        used_gps && used_gal,
        "the solve must use both constellations"
    );
    let dop = sol
        .dop
        .expect("multi-system DOP present for the mixed solve");
    for (v, name) in [
        (dop.gdop, "GDOP"),
        (dop.pdop, "PDOP"),
        (dop.hdop, "HDOP"),
        (dop.vdop, "VDOP"),
        (dop.tdop, "TDOP"),
    ] {
        assert!(
            v.is_finite() && v > 0.0,
            "multi-system {name} not finite/positive: {v}"
        );
    }

    // Per-constellation TDOP: one entry per GNSS, in the same order as the
    // per-system clocks, with the reference (first) entry equal to the scalar
    // TDOP. This pins the system<->clock-column mapping at the solution level.
    assert_eq!(
        sol.system_tdops.len(),
        sol.system_clocks_s.len(),
        "one per-system TDOP per receiver clock"
    );
    assert!(
        sol.system_tdops.len() >= 2,
        "GPS+Galileo solve must carry at least two per-system TDOPs"
    );
    for ((sys_t, _), (sys_c, _)) in sol.system_tdops.iter().zip(sol.system_clocks_s.iter()) {
        assert_eq!(
            sys_t, sys_c,
            "per-system TDOP order must match the per-system clock order"
        );
    }
    assert_eq!(
        sol.system_tdops[0].1.to_bits(),
        dop.tdop.to_bits(),
        "reference-system TDOP must equal the scalar TDOP"
    );
    for (sys, v) in &sol.system_tdops {
        assert!(
            v.is_finite() && *v > 0.0,
            "per-system TDOP for {sys:?} not finite/positive: {v}"
        );
    }
}

#[test]
fn mixed_constellation_solve_recovers_a_nonzero_inter_system_bias() {
    use crate::spp::{
        solve, test_support, Corrections, KlobucharCoeffs, Observation, SatModelEnv, SolveInputs,
        SppModelRecipe, SurfaceMet, C_M_S, ELEVATION_MASK_RAD,
    };

    let store = BroadcastStore::from_nav(&fixture_text()).expect("parse NAV");
    let t_rx = 646_358_400.0_f64;
    let sod = 12.0 * SECONDS_PER_HOUR;
    let doy = 177.5;
    let x_true = [3_512_900.0, 780_500.0, 5_248_700.0];
    // The Galileo receiver clock leads the GPS one by a real inter-system bias.
    let gal_bias_m = 50.0_f64;
    let corr = Corrections::NONE;
    let kl = KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };
    let met = SurfaceMet {
        pressure_hpa: 1013.25,
        temperature_k: 288.15,
        relative_humidity: 0.5,
    };

    let mut sats: Vec<_> = store.records().iter().map(|r| r.satellite_id).collect();
    sats.sort_unstable();
    sats.dedup();

    // Synthesize each pseudorange at the true position with the receiver clock
    // its own system sees: 0 for GPS (the reference), gal_bias_m for Galileo.
    let mut observations = Vec::new();
    let (mut have_gps, mut have_gal) = (false, false);
    for sat in sats {
        let b = if sat.system == GnssSystem::Galileo {
            gal_bias_m
        } else {
            0.0
        };
        let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
        let env = SatModelEnv {
            eph: &store,
            t_rx_j2000_s: t_rx,
            receive_epoch: None,
            t_rx_second_of_day_s: sod,
            day_of_year: doy,
            corrections: corr,
            met: crate::spp::ModelMet::Stated(met),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        if let Some(m) = test_support::self_consistent_model_for_test(&env, sat, x_true, b, &kl) {
            if m.el_rad >= ELEVATION_MASK_RAD {
                observations.push(Observation {
                    satellite_id: sat,
                    pseudorange_m: m.p_hat_m,
                });
                have_gps |= sat.system == GnssSystem::Gps;
                have_gal |= sat.system == GnssSystem::Galileo;
            }
        }
    }
    assert!(
        have_gps && have_gal,
        "need both GPS and Galileo observations"
    );

    let mut inputs = SolveInputs {
        observations,
        t_rx_j2000_s: t_rx,
        t_rx_second_of_day_s: sod,
        day_of_year: doy,
        initial_guess: [
            x_true[0] + 1000.0,
            x_true[1] - 1000.0,
            x_true[2] + 1000.0,
            0.0,
        ],
        corrections: corr,
        klobuchar: kl,
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: std::collections::BTreeMap::new(),
        met,
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    };
    // The pseudoranges the default solve predicts at the truth: RTKLIB `satposs`
    // places the satellites and `prange` takes the group delay of each satellite's
    // first record, where the store's own selection can read another record.
    inputs.observations =
        test_support::estpos_consistent_observations_for_test(&store, &inputs, x_true, &|system| {
            if system == GnssSystem::Galileo {
                gal_bias_m
            } else {
                0.0
            }
        });

    let sol = solve(&store, &inputs, false).expect("mixed solve with inter-system bias");

    // Position is still recovered despite the inter-system bias.
    let p = sol.position;
    #[allow(clippy::disallowed_methods)] // literal exponents
    let err =
        ((p.x_m - x_true[0]).powi(2) + (p.y_m - x_true[1]).powi(2) + (p.z_m - x_true[2]).powi(2))
            .sqrt();
    assert!(err < 1.0e-3, "recovered position off by {err} m");

    // The per-system clocks are recovered: GPS ~ 0, Galileo ~ the injected bias.
    let clk = |sys| {
        sol.system_clocks_s
            .iter()
            .find(|(s, _)| *s == sys)
            .map(|(_, c)| *c * C_M_S)
            .unwrap_or_else(|| panic!("no {sys:?} clock"))
    };
    assert!(
        clk(GnssSystem::Gps).abs() < 1.0e-3,
        "GPS clock {} m",
        clk(GnssSystem::Gps)
    );
    assert!(
        (clk(GnssSystem::Galileo) - gal_bias_m).abs() < 1.0e-3,
        "Galileo clock {} m, expected ~{gal_bias_m}",
        clk(GnssSystem::Galileo)
    );
}

#[test]
fn mixed_solve_recovers_with_gps_galileo_and_beidou() {
    use crate::spp::{
        solve, test_support, Corrections, KlobucharCoeffs, Observation, SatModelEnv, SolveInputs,
        SppModelRecipe, SurfaceMet, C_M_S, ELEVATION_MASK_RAD,
    };

    let store = BroadcastStore::from_nav(&fixture_text()).expect("parse NAV");
    let t_rx = 646_358_400.0_f64;
    let sod = 12.0 * SECONDS_PER_HOUR;
    let doy = 177.5;
    let x_true = [3_512_900.0, 780_500.0, 5_248_700.0];
    let corr = Corrections::NONE;
    let kl = KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };
    let met = SurfaceMet {
        pressure_hpa: 1013.25,
        temperature_k: 288.15,
        relative_humidity: 0.5,
    };

    // A distinct receiver-clock bias per system (GPS is the reference).
    let bias_m = |sys| match sys {
        GnssSystem::Galileo => 50.0,
        GnssSystem::BeiDou => 120.0,
        _ => 0.0,
    };

    let mut sats: Vec<_> = store.records().iter().map(|r| r.satellite_id).collect();
    sats.sort_unstable();
    sats.dedup();

    let mut observations = Vec::new();
    let (mut g, mut e, mut c) = (false, false, false);
    for sat in sats {
        let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
        let env = SatModelEnv {
            eph: &store,
            t_rx_j2000_s: t_rx,
            receive_epoch: None,
            t_rx_second_of_day_s: sod,
            day_of_year: doy,
            corrections: corr,
            met: crate::spp::ModelMet::Stated(met),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        if let Some(m) =
            test_support::self_consistent_model_for_test(&env, sat, x_true, bias_m(sat.system), &kl)
        {
            if m.el_rad >= ELEVATION_MASK_RAD {
                observations.push(Observation {
                    satellite_id: sat,
                    pseudorange_m: m.p_hat_m,
                });
                g |= sat.system == GnssSystem::Gps;
                e |= sat.system == GnssSystem::Galileo;
                c |= sat.system == GnssSystem::BeiDou;
            }
        }
    }
    assert!(
        g && e && c,
        "need GPS, Galileo, and BeiDou observations (got {g} {e} {c})"
    );

    let mut inputs = SolveInputs {
        observations,
        t_rx_j2000_s: t_rx,
        t_rx_second_of_day_s: sod,
        day_of_year: doy,
        initial_guess: [
            x_true[0] + 1000.0,
            x_true[1] - 1000.0,
            x_true[2] + 1000.0,
            0.0,
        ],
        corrections: corr,
        klobuchar: kl,
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: std::collections::BTreeMap::new(),
        met,
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    };
    // The pseudoranges the default solve predicts at the truth: RTKLIB `satposs`
    // places the satellites and `prange` takes the group delay of each satellite's
    // first record, where the store's own selection can read another record.
    inputs.observations =
        test_support::estpos_consistent_observations_for_test(&store, &inputs, x_true, &bias_m);

    let sol = solve(&store, &inputs, false).expect("three-constellation solve");
    let p = sol.position;
    #[allow(clippy::disallowed_methods)] // literal exponents
    let err =
        ((p.x_m - x_true[0]).powi(2) + (p.y_m - x_true[1]).powi(2) + (p.z_m - x_true[2]).powi(2))
            .sqrt();
    assert!(err < 1.0e-3, "recovered position off by {err} m");

    let clk = |sys| {
        sol.system_clocks_s
            .iter()
            .find(|(s, _)| *s == sys)
            .map(|(_, v)| *v * C_M_S)
            .unwrap_or_else(|| panic!("no {sys:?} clock"))
    };
    assert!(
        clk(GnssSystem::Gps).abs() < 1.0e-3,
        "GPS clock {}",
        clk(GnssSystem::Gps)
    );
    assert!(
        (clk(GnssSystem::Galileo) - 50.0).abs() < 1.0e-3,
        "GAL clock {}",
        clk(GnssSystem::Galileo)
    );
    assert!(
        (clk(GnssSystem::BeiDou) - 120.0).abs() < 1.0e-3,
        "BDS clock {}",
        clk(GnssSystem::BeiDou)
    );
}

#[test]
fn ionosphere_correction_is_applied_to_beidou_b1i() {
    use crate::spp::{
        solve, test_support, Corrections, KlobucharCoeffs, Observation, SatModelEnv, SolveInputs,
        SppModelRecipe, SurfaceMet, ELEVATION_MASK_RAD,
    };

    let store = BroadcastStore::from_nav(&fixture_text()).expect("parse NAV");
    let t_rx = 646_358_400.0_f64;
    let sod = 12.0 * SECONDS_PER_HOUR;
    let doy = 177.5;
    let x_true = [3_512_900.0, 780_500.0, 5_248_700.0];
    // Ionosphere on. The broadcast Klobuchar L1 delay is scaled to each carrier
    // by (f_L1/f)^2 - exactly 1 for GPS L1 / Galileo E1, and scaled for BeiDou
    // B1I - so a BeiDou-bearing iono-corrected solve is now supported (not
    // rejected) and recovers the truth from observations synthesized with the
    // same frequency-aware model.
    let corr = Corrections::IONO;
    let kl = KlobucharCoeffs {
        alpha: [1.0e-8, 0.0, 0.0, 0.0],
        beta: [9.0e4, 0.0, 0.0, 0.0],
    };
    let met = SurfaceMet {
        pressure_hpa: 1013.25,
        temperature_k: 288.15,
        relative_humidity: 0.5,
    };

    let mut sats: Vec<_> = store.records().iter().map(|r| r.satellite_id).collect();
    sats.sort_unstable();
    sats.dedup();

    let mut observations = Vec::new();
    let mut saw_beidou = false;
    for sat in sats {
        let glonass_channels = std::collections::BTreeMap::<u8, i8>::new();
        let env = SatModelEnv {
            eph: &store,
            t_rx_j2000_s: t_rx,
            receive_epoch: None,
            t_rx_second_of_day_s: sod,
            day_of_year: doy,
            corrections: corr,
            met: crate::spp::ModelMet::Stated(met),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &glonass_channels,
            model: SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        if let Some(m) = test_support::self_consistent_model_for_test(&env, sat, x_true, 0.0, &kl) {
            if m.el_rad >= ELEVATION_MASK_RAD {
                saw_beidou |= sat.system == GnssSystem::BeiDou;
                observations.push(Observation {
                    satellite_id: sat,
                    pseudorange_m: m.p_hat_m,
                });
            }
        }
    }
    assert!(
        saw_beidou,
        "the iono-corrected set must include a BeiDou satellite"
    );

    let mut inputs = SolveInputs {
        observations,
        t_rx_j2000_s: t_rx,
        t_rx_second_of_day_s: sod,
        day_of_year: doy,
        initial_guess: [
            x_true[0] + 1000.0,
            x_true[1] - 1000.0,
            x_true[2] + 1000.0,
            0.0,
        ],
        corrections: corr,
        klobuchar: kl,
        beidou_klobuchar: None,
        galileo_nequick: None,
        sbas_iono: None,
        glonass_channels: std::collections::BTreeMap::new(),
        met,
        robust: None,
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        qzss_clock: crate::spp::QzssClock::Gps,
        troposphere_model: crate::spp::TroposphereModel::Rtklib,
    };
    // The pseudoranges the default solve predicts at the truth: RTKLIB `satposs`
    // places the satellites and `prange` takes the group delay of each satellite's
    // first record, where the store's own selection can read another record.
    inputs.observations =
        test_support::estpos_consistent_observations_for_test(&store, &inputs, x_true, &|_| 0.0);

    let sol = solve(&store, &inputs, false).expect("BeiDou-bearing iono-corrected solve");
    let p = sol.position;
    #[allow(clippy::disallowed_methods)] // literal exponents
    let err =
        ((p.x_m - x_true[0]).powi(2) + (p.y_m - x_true[1]).powi(2) + (p.z_m - x_true[2]).powi(2))
            .sqrt();
    assert!(err < 1.0e-3, "recovered position off by {err} m");
}

#[test]
fn galileo_broadcast_clock_group_delay_selects_e5b_for_inav_e5a_for_fnav() {
    // The broadcast-clock group delay must follow the message's reference
    // signal: I/NAV (E1/E5b) uses BGD E5b/E1, F/NAV (E5a) uses BGD E5a/E1. The
    // golden-recipe test reads a baked tgd, so this is the coverage that pins
    // the for_message accessor on real records.
    let records = records();
    let e01_id = GnssSatelliteId::new(GnssSystem::Galileo, 1).unwrap();
    let e01 = |message: NavMessage| {
        records
            .iter()
            .find(|r| r.satellite_id == e01_id && r.message == message)
            .unwrap_or_else(|| panic!("ESBC fixture carries an E01 {message:?} record"))
    };

    let inav = e01(NavMessage::GalileoInav);
    let fnav = e01(NavMessage::GalileoFnav);

    let inav_delay = inav.broadcast_clock_group_delay_s();
    let fnav_delay = fnav.broadcast_clock_group_delay_s();

    assert_eq!(
        inav_delay.to_bits(),
        inav.group_delays
            .galileo_bgd_e5b_e1_s
            .expect("I/NAV carries BGD E5b/E1")
            .to_bits(),
        "I/NAV broadcast clock must apply BGD E5b/E1"
    );
    assert_eq!(
        fnav_delay.to_bits(),
        fnav.group_delays
            .galileo_bgd_e5a_e1_s
            .expect("F/NAV carries BGD E5a/E1")
            .to_bits(),
        "F/NAV broadcast clock must apply BGD E5a/E1"
    );
    // The two messages reference different signals, so the delays must differ.
    assert_ne!(inav_delay.to_bits(), fnav_delay.to_bits());
}

// ---------------------------------------------------------------------------
// Decoded-LNAV -> BroadcastRecord glue (the `lnav::decode -> source` half of the
// real-time pipeline). Deterministic: it checks the unit conversions and a
// physical position-eval sanity, not a parser round-trip.
// ---------------------------------------------------------------------------

fn sample_lnav_decoded() -> crate::navigation::lnav::LnavDecoded {
    // Realistic healthy GPS ephemeris in transmitted units: the angular elements
    // (m0, delta_n, omega0, i0, omega, omega_dot, idot) are semicircles or
    // semicircles/second; the harmonic terms are radians and crc/crs meters.
    crate::navigation::lnav::LnavDecoded {
        // Must reduce to full_week % 1024; the tests unroll with full_week 2110
        // (2110 % 1024 = 62), so from_lnav's week-residue check passes.
        week_number: 62,
        l2_code: 1,
        ura_index: 0,
        sv_health: 0,
        iodc: 12,
        tgd: -5.0e-9,
        toc: 345_600,
        af0: 1.0e-4,
        af1: 1.0e-12,
        af2: 0.0,
        iode: 12,
        crs: 20.0,
        delta_n: 1.5e-9,
        m0: 0.3,
        cuc: 1.0e-6,
        eccentricity: 0.005,
        cus: 2.0e-6,
        sqrt_a: 5153.6,
        toe: 345_600,
        fit_interval_flag: 0,
        aodo: 0,
        cic: 1.0e-7,
        omega0: -0.8,
        cis: -1.0e-7,
        i0: 0.31,
        crc: 200.0,
        omega: 0.5,
        omega_dot: -2.5e-9,
        idot: 1.0e-10,
    }
}

#[test]
fn from_lnav_scales_semicircles_to_radians_and_passes_radian_terms_through() {
    let decoded = sample_lnav_decoded();
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 7).expect("valid GPS id");
    let record = BroadcastRecord::from_lnav(&decoded, sat, 2110).expect("GPS LNAV record");

    let pi = core::f64::consts::PI;
    // Angular elements: semicircles -> radians (bit-exact multiply by PI).
    assert_eq!(record.elements.m0.to_bits(), (decoded.m0 * pi).to_bits());
    assert_eq!(
        record.elements.delta_n.to_bits(),
        (decoded.delta_n * pi).to_bits()
    );
    assert_eq!(
        record.elements.omega0.to_bits(),
        (decoded.omega0 * pi).to_bits()
    );
    assert_eq!(record.elements.i0.to_bits(), (decoded.i0 * pi).to_bits());
    assert_eq!(
        record.elements.omega.to_bits(),
        (decoded.omega * pi).to_bits()
    );
    assert_eq!(
        record.elements.omega_dot.to_bits(),
        (decoded.omega_dot * pi).to_bits()
    );
    assert_eq!(
        record.elements.idot.to_bits(),
        (decoded.idot * pi).to_bits()
    );

    // Radian/meter terms pass through unchanged.
    assert_eq!(record.elements.cuc.to_bits(), decoded.cuc.to_bits());
    assert_eq!(record.elements.cus.to_bits(), decoded.cus.to_bits());
    assert_eq!(record.elements.cic.to_bits(), decoded.cic.to_bits());
    assert_eq!(record.elements.cis.to_bits(), decoded.cis.to_bits());
    assert_eq!(record.elements.crc.to_bits(), decoded.crc.to_bits());
    assert_eq!(record.elements.crs.to_bits(), decoded.crs.to_bits());
    assert_eq!(record.elements.e.to_bits(), decoded.eccentricity.to_bits());
    assert_eq!(record.elements.sqrt_a.to_bits(), decoded.sqrt_a.to_bits());

    // Epoch, clock, and metadata.
    assert_eq!(record.elements.toe_sow, decoded.toe as f64);
    assert_eq!(record.clock.toc_sow, decoded.toc as f64);
    assert_eq!(record.clock.af0.to_bits(), decoded.af0.to_bits());
    assert_eq!(record.week, 2110);
    assert_eq!(record.toe.week, 2110);
    assert_eq!(record.message, NavMessage::GpsLnav);
    assert_eq!(record.sv_health, 0.0);
    assert_eq!(record.sv_accuracy_m, Some(2.4)); // URA index 0 (IS-GPS-200N 20.3.3.3.1.3)
    assert_eq!(record.iodc(), Some(decoded.iodc as f64));
    assert_eq!(record.fit_interval_s, Some(4.0 * SECONDS_PER_HOUR));
    assert_eq!(
        record.group_delays.gps_tgd_s.map(f64::to_bits),
        Some(decoded.tgd.to_bits())
    );
}

#[test]
fn from_lnav_rejects_non_gps_satellite() {
    let decoded = sample_lnav_decoded();
    let sat = GnssSatelliteId::new(GnssSystem::Galileo, 7).expect("valid Galileo id");
    assert_eq!(
        BroadcastRecord::from_lnav(&decoded, sat, 2110),
        Err(LnavRecordError::NotGps(sat))
    );
}

#[test]
fn from_lnav_record_evaluates_to_a_physical_gps_position() {
    use crate::spp::EphemerisSource;

    let decoded = sample_lnav_decoded();
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 7).expect("valid GPS id");
    let record = BroadcastRecord::from_lnav(&decoded, sat, 2110).expect("GPS LNAV record");
    let store = BroadcastStore::new(vec![record]).expect("store from decoded record");

    // Query at the record's reference epoch (tk = 0): GPS continuous time is
    // J2000 seconds plus the GPS-epoch offset, so invert that for the query.
    let t_j2000_s = 2110.0 * crate::constants::SECONDS_PER_WEEK + decoded.toe as f64
        - crate::constants::GPS_EPOCH_TO_J2000_S;
    let (pos, clock) = store
        .position_clock_at_j2000_s(sat, t_j2000_s)
        .expect("decoded record yields a position at its toe");

    let radius = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
    assert!(
        (2.0e7..2.7e7).contains(&radius),
        "GPS orbital radius out of range: {radius} m"
    );
    assert!(clock.is_finite());
}

#[test]
fn from_lnav_rejects_week_residue_mismatch() {
    // Sample decodes 10-bit week 62; unrolling with a full_week whose low 10 bits
    // are not 62 means the wrong rollover epoch, which must be rejected.
    let decoded = sample_lnav_decoded();
    assert_eq!(decoded.week_number, 62);
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 7).expect("valid GPS id");

    // 2109 % 1024 = 61 != 62.
    assert_eq!(
        BroadcastRecord::from_lnav(&decoded, sat, 2109),
        Err(LnavRecordError::WeekMismatch {
            full_week: 2109,
            decoded_week: 62,
        })
    );

    // A different rollover epoch with the SAME residue is accepted (62, 1086,
    // 2110 all reduce to 62).
    for full_week in [62u32, 1086, 2110, 3134] {
        let record = BroadcastRecord::from_lnav(&decoded, sat, full_week)
            .expect("matching week residue is accepted");
        assert_eq!(record.week, full_week);
    }
}

#[test]
fn gps_ura_index_table_matches_is_gps_200n() {
    // IS-GPS-200N 20.3.3.3.1.3 URA index -> meters (band upper bound).
    let expected = [
        (0, 2.4),
        (1, 3.4),
        (2, 4.85),
        (3, 6.85),
        (4, 9.65),
        (5, 13.65),
        (6, 24.0),
        (7, 48.0),
        (8, 96.0),
        (9, 192.0),
        (10, 384.0),
        (11, 768.0),
        (12, 1536.0),
        (13, 3072.0),
        (14, 6144.0),
    ];
    for (index, meters) in expected {
        assert_eq!(
            gps_ura_index_to_meters(index),
            Some(meters),
            "URA index {index}"
        );
    }
    // Index 15 = no accuracy prediction / not to be used: distinct, not a bogus
    // finite value. Out-of-range indices are also None.
    assert_eq!(gps_ura_index_to_meters(15), None);
    assert_eq!(gps_ura_index_to_meters(16), None);
    assert_eq!(gps_ura_index_to_meters(-1), None);
}

#[test]
fn from_lnav_rejects_ura_index_15() {
    let mut decoded = sample_lnav_decoded();
    decoded.ura_index = 15;
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 7).expect("valid GPS id");
    assert_eq!(
        BroadcastRecord::from_lnav(&decoded, sat, 2110),
        Err(LnavRecordError::NoUraPrediction(15))
    );
}

#[test]
fn gps_fit_interval_mapping_matches_is_gps_200n_table_20_xii() {
    // flag 0 -> 4 hours regardless of IODE/IODC (IODE values are in the 0-239
    // normal-operations range, IS-GPS-200N 20.3.3.4.3.1 / Table 20-XII).
    assert_eq!(
        gps_fit_interval_from_flag(0, 12, 12),
        Ok(4.0 * SECONDS_PER_HOUR)
    );

    // flag 1, short-term extended (IODE < 240) -> 6 hours.
    assert_eq!(
        gps_fit_interval_from_flag(1, 12, 12),
        Ok(6.0 * SECONDS_PER_HOUR)
    );
    assert_eq!(
        gps_fit_interval_from_flag(1, 239, 239),
        Ok(6.0 * SECONDS_PER_HOUR)
    );

    // flag 1, long-term extended (IODE 240-255) -> IODC selects the fit length.
    assert_eq!(
        gps_fit_interval_from_flag(1, 240, 240),
        Ok(8.0 * SECONDS_PER_HOUR)
    );
    assert_eq!(
        gps_fit_interval_from_flag(1, 247, 247),
        Ok(8.0 * SECONDS_PER_HOUR)
    );
    assert_eq!(
        gps_fit_interval_from_flag(1, 248, 248),
        Ok(14.0 * SECONDS_PER_HOUR)
    );
    assert_eq!(
        gps_fit_interval_from_flag(1, 255, 496),
        Ok(14.0 * SECONDS_PER_HOUR)
    );
    assert_eq!(
        gps_fit_interval_from_flag(1, 250, 497),
        Ok(26.0 * SECONDS_PER_HOUR)
    );
    assert_eq!(
        gps_fit_interval_from_flag(1, 250, 1023),
        Ok(26.0 * SECONDS_PER_HOUR)
    );

    // Reserved IODC for long-term extended (504-511, 752-767, 1008-1020).
    assert_eq!(
        gps_fit_interval_from_flag(1, 250, 504),
        Err(LnavRecordError::FitIntervalUnsupported {
            fit_interval_flag: 1,
            iode: 250,
            iodc: 504,
        })
    );

    // IODE above the defined extended range is not a valid flag-1 combination.
    assert_eq!(
        gps_fit_interval_from_flag(1, 256, 256),
        Err(LnavRecordError::FitIntervalUnsupported {
            fit_interval_flag: 1,
            iode: 256,
            iodc: 256,
        })
    );

    // A flag outside {0, 1} cannot be a defined interval.
    assert_eq!(
        gps_fit_interval_from_flag(2, 12, 12),
        Err(LnavRecordError::FitIntervalUnsupported {
            fit_interval_flag: 2,
            iode: 12,
            iodc: 12,
        })
    );

    // A negative IODE is not a real 8-bit decode and must not be read as a
    // short-term extended (6-hour) fit.
    assert_eq!(
        gps_fit_interval_from_flag(1, -1, 12),
        Err(LnavRecordError::FitIntervalUnsupported {
            fit_interval_flag: 1,
            iode: -1,
            iodc: 12,
        })
    );
}

#[test]
fn from_lnav_uses_extended_fit_interval_for_flag_1() {
    let mut decoded = sample_lnav_decoded();
    decoded.fit_interval_flag = 1; // short-term extended, IODE 12 < 240
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 7).expect("valid GPS id");
    let record = BroadcastRecord::from_lnav(&decoded, sat, 2110).expect("GPS LNAV record");
    assert_eq!(record.fit_interval_s, Some(6.0 * SECONDS_PER_HOUR));
}

#[test]
fn parse_glonass_keeps_extended_slot_alongside_others() {
    // R28 is an extended GLONASS slot as seen in real BKG/IGS broadcast-nav
    // files. The slot token range is R01..R99, so it is parsed and kept
    // alongside R01 rather than dropped.
    let mut lines = r01_glonass_lines();
    lines.extend(satellite_lines(R01_GLONASS_LINES, "R28"));

    let recs = parse_glonass(&glonass_text(&lines)).expect("an extended GLONASS slot must parse");
    assert_eq!(recs.len(), 2, "both records are kept");
    assert_eq!(recs[0].satellite_id.prn, 1);
    assert_eq!(recs[1].satellite_id.prn, 28);
    assert_eq!(
        recs[1].satellite_id.system,
        GnssSystem::Glonass,
        "R28 is a GLONASS slot"
    );
    assert_eq!(recs[1].freq_channel, 1, "R28 keeps its own FDMA channel");
    assert_eq!(
        recs[1].pos_m, recs[0].pos_m,
        "the fixture gives both records the same orbit, read independently"
    );
}

#[test]
fn parse_glonass_lenient_surfaces_only_unrepresentable_slots() {
    // The lenient parser keeps every representable record and reports only the
    // tokens it could not represent. R28 is representable; R00 is not.
    let mut lines = r01_glonass_lines();
    lines.extend(satellite_lines(R01_GLONASS_LINES, "R28"));
    lines.extend(satellite_lines(R01_GLONASS_LINES, "R00"));

    let parsed = parse_glonass_lenient(&glonass_text(&lines))
        .expect("an extended GLONASS slot must not reject the file");
    assert_eq!(
        parsed.records.len(),
        2,
        "R01 and R28 are both representable"
    );
    assert_eq!(parsed.records[0].satellite_id.prn, 1);
    assert_eq!(parsed.records[1].satellite_id.prn, 28);
    assert_eq!(
        parsed.skipped,
        vec![SkippedGlonass {
            token: "R00".to_string(),
            line: 11,
        }],
        "only the unrepresentable token is surfaced"
    );
    assert!(parsed.invalid.is_empty());
    assert!(parsed.departures.is_empty());
}

#[test]
fn extended_glonass_slot_loads_beside_other_systems() {
    // A mixed file: a GPS Keplerian record, a healthy GLONASS R01, and an
    // extended R28. All three survive.
    let mut lines = g01_lines();
    lines.extend(r01_glonass_lines());
    lines.extend(satellite_lines(R01_GLONASS_LINES, "R28"));

    let store = BroadcastStore::from_nav(&glonass_text(&lines))
        .expect("an extended GLONASS slot must not reject the whole file");
    let gps = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite id");
    assert!(
        store.records().iter().any(|r| r.satellite_id == gps),
        "GPS record still loads alongside R28"
    );
    assert_eq!(
        store.glonass_records().len(),
        2,
        "R01 and the extended R28 are both kept"
    );
    let slots: Vec<u8> = store
        .glonass_records()
        .iter()
        .map(|r| r.satellite_id.prn)
        .collect();
    assert_eq!(slots, vec![1, 28]);
}

#[test]
fn galileo_iono_corr_with_three_coefficients_parses() {
    // Some headers carry a `GAL IONOSPHERIC CORR` line with only the
    // three NeQuick-G coefficients (a0,a1,a2); the fourth column (the
    // disturbance flag) is blank. A short iono line must not reject the header.
    let four = "GAL    2.8250e+01  7.8125e-03  1.0071e-02  0.0000E+00       IONOSPHERIC CORR";
    // Blank the fourth coefficient column (41..53) to model the 3-coefficient
    // line, leaving the three coefficients in columns 5..41 intact.
    let mut three = format!("{four:<53}");
    three.replace_range(41..53, &" ".repeat(12));

    let iono = parse_iono_corrections(&nav_text_with_header_line(&three))
        .expect("a 3-coefficient GAL iono line must not reject the header");
    let gal = iono
        .galileo
        .expect("Galileo NeQuick coefficients still parsed");
    assert!((gal.ai0 - 2.8250e01).abs() < 1e-10, "ai0 {}", gal.ai0);
    assert!((gal.ai1 - 7.8125e-03).abs() < 1e-12, "ai1 {}", gal.ai1);
    assert!((gal.ai2 - 1.0071e-02).abs() < 1e-12, "ai2 {}", gal.ai2);
}

#[test]
fn gps_iono_corr_with_three_coefficients_is_rejected() {
    // GPS Klobuchar requires all four coefficients (alpha0..alpha3). A truncated
    // 3-column GPSA row is malformed and must error, not be silently accepted
    // with alpha3 defaulted to 0 (which would corrupt the ionospheric model).
    let four = "GPSA   4.6566e-09  1.4901e-08 -5.9605e-08 -1.1921E-07       IONOSPHERIC CORR";
    let mut three = format!("{four:<53}");
    three.replace_range(41..53, &" ".repeat(12));

    let err = parse_iono_corrections(&nav_text_with_header_line(&three))
        .expect_err("a truncated 3-coefficient GPS Klobuchar line must be rejected");
    assert!(
        matches!(err, NavParseError::BadHeaderField { .. }),
        "expected a malformed-header error, got {err:?}"
    );
}

#[test]
fn broadcast_store_sources_glonass_channels_from_nav() {
    // When an OBS file lacks `GLONASS SLOT / FRQ #` records, the per-satellite
    // FDMA channel numbers are obtainable from the broadcast nav GLONASS
    // records via the convenience accessor.
    let store =
        BroadcastStore::from_nav(&glonass_text(&r01_glonass_lines())).expect("GLONASS NAV parses");
    let channels = store.glonass_frequency_channels();
    assert_eq!(
        channels.get(&1).copied(),
        Some(1),
        "R01 FDMA channel sourced from nav"
    );
    assert_eq!(
        store.glonass_records()[0].freq_channel,
        1,
        "accessor matches the per-record channel"
    );
}

#[test]
fn encode_nav_round_trips_through_parse() {
    // The canonical IR is the parsed record set. Encoding it and re-parsing must
    // reproduce every BroadcastRecord: satellite, message, week, scale-tagged
    // toe/toc, Keplerian elements, clock polynomial, group delays, health,
    // accuracy, and the GPS fit interval. The fixture carries GPS, Galileo, and
    // BeiDou (GEO/IGSO/MEO) records, so all three column layouts are exercised.
    let original = records();
    assert!(
        original.len() > 2000,
        "fixture should carry the full multi-GNSS record set"
    );
    let encoded = encode_nav(&original).expect("encode NAV");
    let reparsed = parse_nav(&encoded).expect("re-parse encoded NAV");
    assert_eq!(
        reparsed, original,
        "encode_nav must round-trip through parse"
    );

    // Deterministic: the same records always serialize byte-identically.
    assert_eq!(encode_nav(&original).expect("encode NAV"), encoded);
}

#[test]
fn parse_nav_v3_refuses_unrecognized_system_letter() {
    let mut bad_lines = G01_LINES.to_vec();
    let l0 = bad_lines[0].replacen("G01", "Z01", 1);
    bad_lines[0] = &l0;
    let text = format!("{V3_NAV_HEADER}{}", join(&bad_lines));

    let err = parse_nav(&text).expect_err("unrecognized system Z must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "Z01".to_string(),
            field: "system",
        }
    );

    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "Z01");
}

#[test]
fn parse_nav_v4_refuses_unknown_ephemeris_message_token() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G01 UNKNOWN\n");
    text.push_str(&join(G01_LINES));

    let err = parse_nav(&text).expect_err("unknown v4 message token must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G01".to_string(),
            field: "message",
        }
    );

    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "G01");
}

/// The writer restates every field the record states, the transmission time of
/// message included, in the column it was read from, and leaves a field the record
/// does not state blank rather than inventing 0.0. This test once required ORBIT-7
/// field 1 to be blank for every record, when the reader dropped the transmission
/// time.
#[test]
fn encode_nav_restates_stated_fields_and_blanks_absent_ones() {
    let original = records();
    let encoded = encode_nav(&original).expect("encode NAV");
    let lines: Vec<&str> = encoded.lines().collect();
    let starts: Vec<usize> = (0..lines.len())
        .filter(|&i| is_record_start(lines[i]))
        .collect();
    assert_eq!(starts.len(), original.len());
    for (record, start) in original.iter().zip(starts) {
        let orbit7 = lines[start + 7];
        let t_tm = record
            .stated
            .transmission_time_sow
            .expect("the fixture states every transmission time");
        assert_eq!(orbit7[4..23].trim().parse::<f64>(), Ok(t_tm), "{orbit7:?}");
    }

    let mut blank = original[0];
    blank.stated.transmission_time_sow = None;
    let encoded = encode_nav(&[blank]).expect("encode NAV");
    let orbit7 = encoded.lines().nth(10).expect("ORBIT-7 line");
    assert!(
        orbit7.starts_with("                       "),
        "an absent transmission time is written blank: {orbit7:?}"
    );
    let reparsed = parse_nav(&encoded).expect("reparse");
    assert_eq!(reparsed, vec![blank]);
}

#[test]
fn keplerian_group_delay_round_trip_invariance() {
    let mut base_gps = records()
        .into_iter()
        .find(|r| r.satellite_id.system == GnssSystem::Gps)
        .expect("GPS record");

    // 1. GPS
    for delay in [None, Some(0.0), Some(5.122274160385e-09)] {
        base_gps.group_delays = BroadcastGroupDelays::gps_lnav_opt(delay);
        let encoded = encode_nav(&[base_gps]).expect("encode NAV");
        let reparsed = parse_nav(&encoded).expect("parse encoded GPS record");
        assert_eq!(reparsed.len(), 1);
        assert_eq!(reparsed[0].group_delays.gps_tgd_s, delay);
    }

    // 2. QZSS
    let mut base_qzss = base_gps;
    base_qzss.satellite_id = GnssSatelliteId::new(GnssSystem::Qzss, 1).unwrap();
    base_qzss.message = NavMessage::QzssLnav;
    base_qzss.fit_interval_s = None;
    for delay in [None, Some(0.0), Some(3.25e-09)] {
        base_qzss.group_delays = BroadcastGroupDelays::gps_lnav_opt(delay);
        let encoded = encode_nav(&[base_qzss]).expect("encode NAV");
        let reparsed = parse_nav(&encoded).expect("parse encoded QZSS record");
        assert_eq!(reparsed.len(), 1);
        assert_eq!(reparsed[0].group_delays.gps_tgd_s, delay);
    }

    // 3. Galileo
    let mut base_gal = records()
        .into_iter()
        .find(|r| r.satellite_id.system == GnssSystem::Galileo)
        .expect("Galileo record");
    let gal_cases = [
        (None, None),
        (Some(0.0), Some(0.0)),
        (Some(-1.862645149231e-09), Some(2.15e-09)),
        (Some(1.23e-09), None),
        (None, Some(4.56e-09)),
    ];
    for (bgd_a, bgd_b) in gal_cases {
        base_gal.group_delays = BroadcastGroupDelays::galileo_opt(bgd_a, bgd_b);
        let encoded = encode_nav(&[base_gal]).expect("encode NAV");
        let reparsed = parse_nav(&encoded).expect("parse encoded Galileo record");
        assert_eq!(reparsed.len(), 1);
        assert_eq!(reparsed[0].group_delays.galileo_bgd_e5a_e1_s, bgd_a);
        assert_eq!(reparsed[0].group_delays.galileo_bgd_e5b_e1_s, bgd_b);
    }

    // 4. BeiDou
    let mut base_bds = records()
        .into_iter()
        .find(|r| r.satellite_id.system == GnssSystem::BeiDou)
        .expect("BeiDou record");
    let bds_cases = [
        (None, None),
        (Some(0.0), Some(0.0)),
        (Some(1.2e-09), Some(3.4e-09)),
        (Some(1.2e-09), None),
        (None, Some(3.4e-09)),
    ];
    for (tgd1, tgd2) in bds_cases {
        base_bds.group_delays = BroadcastGroupDelays::beidou_opt(tgd1, tgd2);
        let encoded = encode_nav(&[base_bds]).expect("encode NAV");
        let reparsed = parse_nav(&encoded).expect("parse encoded BeiDou record");
        assert_eq!(reparsed.len(), 1);
        assert_eq!(reparsed[0].group_delays.beidou_tgd1_s, tgd1);
        assert_eq!(reparsed[0].group_delays.beidou_tgd2_s, tgd2);
    }
}

#[test]
fn keplerian_parser_refuses_malformed_nonblank_group_delay() {
    let mut lines = g01_lines();
    lines[6] = replace_orbit_field(&lines[6], 2, "not-a-delay-float");
    let text = nav_text(&lines);
    let err = parse_nav(&text).expect_err("malformed GPS group delay must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G01".to_string(),
            field: "gps tgd",
        }
    );

    let mut qzss_lines = satellite_lines(G01_LINES, "J01");
    qzss_lines[6] = replace_orbit_field(&qzss_lines[6], 2, "not-a-delay-float");
    let qzss_text = nav_text(&qzss_lines);
    let err = parse_nav(&qzss_text).expect_err("malformed QZSS group delay must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "J01".to_string(),
            field: "qzss tgd",
        }
    );

    let mut gal_lines = e01_lines();
    gal_lines[6] = replace_orbit_field(&gal_lines[6], 2, "not-a-delay-float");
    let gal_text = nav_text(&gal_lines);
    let err = parse_nav(&gal_text).expect_err("malformed Galileo group delay must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "E01".to_string(),
            field: "bgd e5a/e1",
        }
    );

    let mut bds_lines = satellite_lines(G01_LINES, "C19");
    bds_lines[6] = replace_orbit_field(&bds_lines[6], 3, "not-a-delay-float");
    let bds_text = nav_text(&bds_lines);
    let err = parse_nav(&bds_text).expect_err("malformed BeiDou group delay must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "C19".to_string(),
            field: "beidou tgd2",
        }
    );
}

#[test]
fn parse_nav_v4_eph_marker_validation_strict_and_lenient() {
    let make_v4 = |marker: &str, body_sat: &str| {
        let mut text = String::from(V4_NAV_HEADER);
        text.push_str(marker);
        text.push('\n');
        let mut body = g01_lines();
        body[0].replace_range(0..3, body_sat);
        for line in &body {
            text.push_str(line);
            text.push('\n');
        }
        text
    };

    // 1. Standard valid marker with standard body line
    let text = make_v4("> EPH G01 LNAV", "G01");
    let recs = parse_nav(&text).expect("valid standard G01 marker");
    assert_eq!(recs.len(), 1);
    assert_eq!(
        recs[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert_eq!(lenient.records.len(), 1);
    assert!(lenient.skipped.is_empty());

    // 2. Space-padded marker with standard body line
    let text = make_v4("> EPH G 1 LNAV", "G01");
    let recs = parse_nav(&text).expect("valid space-padded G 1 marker");
    assert_eq!(recs.len(), 1);
    assert_eq!(
        recs[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert_eq!(lenient.records.len(), 1);
    assert!(lenient.skipped.is_empty());

    // 3. Space-padded body line: proves existing body parser natively supports G 1
    let text = make_v4("> EPH G 1 LNAV", "G 1");
    let recs = parse_nav(&text).expect("valid space-padded marker and body");
    assert_eq!(recs.len(), 1);
    assert_eq!(
        recs[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()
    );
    let text_std_marker = make_v4("> EPH G01 LNAV", "G 1");
    let recs = parse_nav(&text_std_marker).expect("standard marker with space-padded body");
    assert_eq!(recs.len(), 1);
    assert_eq!(
        recs[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()
    );

    // 4. Lone constellation letter without PRN: > EPH G LNAV
    let text = make_v4("> EPH G LNAV", "G01");
    let err = parse_nav(&text).expect_err("lone constellation letter G must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G".to_string(),
            field: "prn",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "G");
    assert!(lenient.skipped[0].message.contains("prn"));

    // 5. Missing PRN on bare marker: > EPH G
    let text = make_v4("> EPH G", "G01");
    let err = parse_nav(&text).expect_err("bare lone constellation letter G must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G".to_string(),
            field: "prn",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "G");

    // 6. Invalid PRN (shifting prevented): > EPH G 101 LNAV and > EPH G101 LNAV
    let text = make_v4("> EPH G 101 LNAV", "G01");
    let err = parse_nav(&text).expect_err("invalid 3-digit PRN token must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G 101".to_string(),
            field: "prn",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "G 101");
    assert!(lenient.skipped[0].message.contains("prn"));

    let text = make_v4("> EPH G101 LNAV", "G01");
    let err = parse_nav(&text).expect_err("invalid G101 PRN must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G101".to_string(),
            field: "prn",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "G101");

    // 7. Unknown constellation Z: > EPH Z01 LNAV and > EPH Z 1 LNAV
    let text = make_v4("> EPH Z01 LNAV", "Z01");
    let err = parse_nav(&text).expect_err("unknown system Z01 must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "Z01".to_string(),
            field: "system",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "Z01");

    let text = make_v4("> EPH Z 1 LNAV", "Z 1");
    let err = parse_nav(&text).expect_err("unknown system Z 1 must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "Z 1".to_string(),
            field: "system",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "Z 1");

    // 8. Missing message token: > EPH G01 and > EPH G 1
    let text = make_v4("> EPH G01", "G01");
    let err = parse_nav(&text).expect_err("missing message token must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G01".to_string(),
            field: "message",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "G01");

    let text = make_v4("> EPH G 1", "G01");
    let err = parse_nav(&text).expect_err("missing message token must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G 1".to_string(),
            field: "message",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "G 1");

    // 9. Extra data tokens: > EPH G01 LNAV EXTRA and > EPH G 1 LNAV EXTRA
    let text = make_v4("> EPH G01 LNAV EXTRA", "G01");
    let err = parse_nav(&text).expect_err("extra marker token must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G01".to_string(),
            field: "frame marker",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "G01");

    let text = make_v4("> EPH G 1 LNAV EXTRA", "G01");
    let err = parse_nav(&text).expect_err("extra marker token must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G 1".to_string(),
            field: "frame marker",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "G 1");

    // 10. Marker/body satellite mismatch: > EPH G01 LNAV with body G02
    let text = make_v4("> EPH G01 LNAV", "G02");
    let err = parse_nav(&text).expect_err("mismatched marker and body satellite must be refused");
    assert_eq!(
        err,
        NavParseError::BadField {
            satellite: "G01".to_string(),
            field: "frame marker",
        }
    );
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.records.is_empty());
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].satellite, "G01");
    assert!(lenient.skipped[0].message.contains("frame marker"));

    // 11. Recognized non-EPH grammars (ION, STO, EOP) must not be treated as malformed EPH.
    // The frames follow the RINEX 4 layouts; the test once used lines that do not (no
    // epoch), which passed only while these frames went unread.
    let mut mixed = String::from(V4_NAV_HEADER);
    mixed.push_str(&v4_data_frames());
    mixed.push_str("> EPH G01 LNAV\n");
    for line in &g01_lines() {
        mixed.push_str(line);
        mixed.push('\n');
    }
    let strict_recs = parse_nav(&mixed).expect("strict parse skips recognized non-EPH frames");
    assert_eq!(strict_recs.len(), 1);
    assert_eq!(
        strict_recs[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()
    );
    let lenient = parse_nav_lenient(&mixed).expect("lenient parse");
    assert_eq!(lenient.records.len(), 1);
    assert!(
        lenient.skipped.is_empty(),
        "recognized non-EPH frames produce no skips"
    );
    assert_eq!(
        lenient.other.iter().map(|b| b.kind).collect::<Vec<_>>(),
        vec![
            OtherNavBlockKind::Ionosphere,
            OtherNavBlockKind::SystemTimeOffset,
            OtherNavBlockKind::EarthOrientation,
        ]
    );
}

/// An ION, an STO and an EOP frame in the RINEX 4.00 layouts.
fn v4_data_frames() -> String {
    let mut text = String::new();
    text.push_str("> ION G29 LNAV\n");
    text.push_str(
        "    2020 06 25 00 00 00 1.024454832077e-08 0.000000000000e+00 0.000000000000e+00\n",
    );
    text.push_str(
        "    -1.192092895508e-07 9.625600000000e+04 0.000000000000e+00 0.000000000000e+00\n",
    );
    text.push_str("    -5.898240000000e+05\n");
    text.push_str("> STO G01 LNAV\n");
    text.push_str(&format!(
        "    2020 06 25 00 00 00 {:<18} {:<18} {:<18}\n",
        "GPUT", "", "UTC(USNO)"
    ));
    text.push_str(
        "     3.456000000000e+05 9.313225746155e-10 2.664535259100e-15 0.000000000000e+00\n",
    );
    text.push_str("> EOP G01 CNVX\n");
    text.push_str(
        "    2020 06 25 00 00 00 1.000000000000e-01 2.000000000000e-03 0.000000000000e+00\n",
    );
    text.push_str(
        "                        3.000000000000e-01-4.000000000000e-03 0.000000000000e+00\n",
    );
    text.push_str(
        "     3.456000000000e+05-2.000000000000e-01 5.000000000000e-04 0.000000000000e+00\n",
    );
    text
}

/// RINEX 4 STO, EOP and ION frames are read; a malformed one is reported by the
/// lenient reader and leaves the strict Keplerian reader alone, since it reads no such
/// frame.
#[test]
fn rinex_v4_data_frames_are_read_and_a_malformed_one_is_reported() {
    let text = format!("{V4_NAV_HEADER}{}", v4_data_frames());
    let file = parse_nav_file(&text).expect("parse v4 data frames");
    let items: Vec<&NavItem> = file.entries.iter().map(|entry| &entry.item).collect();
    assert_eq!(items.len(), 3);
    let NavItem::Ionosphere(ion) = items[0] else {
        panic!("an ION frame, got {:?}", items[0]);
    };
    assert_eq!(ion.message_token, "LNAV");
    assert_eq!(
        ion.model,
        IonosphereModel::Klobuchar {
            coefficients: KlobucharAlphaBeta {
                alpha: [1.024454832077e-08, 0.0, 0.0, -1.192092895508e-07],
                beta: [9.6256e04, 0.0, 0.0, -5.89824e05],
            },
            region_code: None,
        }
    );
    let NavItem::SystemTimeOffset(sto) = items[1] else {
        panic!("an STO frame, got {:?}", items[1]);
    };
    assert_eq!(sto.offset_code, "GPUT");
    assert_eq!(sto.sbas_id, None);
    assert_eq!(sto.utc_id.as_deref(), Some("UTC(USNO)"));
    assert_eq!(sto.transmission_time_sow, 345_600.0);
    assert_eq!(sto.a0_s, 9.313225746155e-10);
    assert_eq!(sto.a1_s_s, Some(2.664535259100e-15));
    let NavItem::EarthOrientation(eop) = items[2] else {
        panic!("an EOP frame, got {:?}", items[2]);
    };
    assert_eq!(eop.xp, [Some(0.1), Some(2.0e-3), Some(0.0)]);
    assert_eq!(eop.yp, [Some(0.3), Some(-4.0e-3), Some(0.0)]);
    assert_eq!(eop.transmission_time_sow, 345_600.0);
    assert_eq!(eop.dut1, [Some(-0.2), Some(5.0e-4), Some(0.0)]);
    assert_eq!(encode_nav_file(&file).expect("encode"), text);

    // A frame without its epoch cannot be read.
    let bad = format!(
        "{V4_NAV_HEADER}> ION G29 LNAV\n   1.024454832077e-08 0.000000000000e+00\n> EPH G01 LNAV\n{}",
        join(G01_LINES)
    );
    assert_eq!(parse_nav(&bad).expect("strict Keplerian parse").len(), 1);
    let lenient = parse_nav_lenient(&bad).expect("lenient parse");
    assert_eq!(lenient.skipped.len(), 1);
    assert_eq!(lenient.skipped[0].line, 3);
    assert_eq!(lenient.skipped[0].satellite, "G29");
    assert!(parse_iono_corrections(&bad).is_err());
}

/// `parse_nav` reads the Keplerian navigation messages only, so a version-4
/// `FDMA` frame is skipped whatever slot it names - GLONASS ephemeris is not
/// Keplerian and comes out of `parse_glonass` instead. The slot here is `R28`
/// because that is what real files carry; it is a representable satellite
/// token, and nothing in this test turns on that. A GLONASS record appearing
/// in this output would mean the wrong entry point had produced it.
#[test]
fn parse_nav_v4_skips_unsupported_r28_fdma_beside_supported_gps() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH R28 FDMA\n");
    for line in &satellite_lines(R01_GLONASS_LINES, "R28") {
        text.push_str(line);
        text.push('\n');
    }
    text.push_str("> EPH G01 LNAV\n");
    for line in &g01_lines() {
        text.push_str(line);
        text.push('\n');
    }

    let records =
        parse_nav(&text).expect("syntactically valid R28 FDMA frame must not abort reader");
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()
    );

    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert_eq!(lenient.records.len(), 1);
    assert_eq!(
        lenient.records[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()
    );
    assert!(
        lenient.skipped.is_empty(),
        "unsupported R28 FDMA frame must not introduce a skipped diagnostic"
    );

    // Also verify when the supported GPS frame precedes the unsupported R28 FDMA frame.
    let mut reverse = String::from(V4_NAV_HEADER);
    reverse.push_str("> EPH G01 LNAV\n");
    for line in &g01_lines() {
        reverse.push_str(line);
        reverse.push('\n');
    }
    reverse.push_str("> EPH R28 FDMA\n");
    for line in &satellite_lines(R01_GLONASS_LINES, "R28") {
        reverse.push_str(line);
        reverse.push('\n');
    }

    let records =
        parse_nav(&reverse).expect("syntactically valid R28 FDMA frame must not abort reader");
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()
    );

    let lenient = parse_nav_lenient(&reverse).expect("lenient parse");
    assert_eq!(lenient.records.len(), 1);
    assert_eq!(
        lenient.records[0].satellite_id,
        GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()
    );
    assert!(
        lenient.skipped.is_empty(),
        "unsupported R28 FDMA frame must not introduce a skipped diagnostic"
    );
}

#[test]
fn fit_interval_round_trip_preserves_none_and_explicit_hours() {
    let mut base_gps = records()
        .into_iter()
        .find(|r| r.satellite_id.system == GnssSystem::Gps)
        .expect("GPS record");

    // Per RINEX 3.03 Table A6 and Section 6.6, an absent fit interval is
    // written as blank spaces. On re-parse, blank fields decode to None,
    // preserving exact absence across round trips without fabricating an interval.
    base_gps.fit_interval_s = None;
    let encoded = encode_nav(&[base_gps]).expect("encode NAV");
    let reparsed = parse_nav(&encoded).expect("parse encoded GPS record without fit interval");
    assert_eq!(reparsed.len(), 1);
    assert_eq!(
        reparsed[0].fit_interval_s, None,
        "absent fit interval field round-trips as None per RINEX 3.03 Section 6.6 and Table A6"
    );

    // When serialized with an explicit value (e.g. 6 hours), it round-trips exactly.
    base_gps.fit_interval_s = Some(6.0 * SECONDS_PER_HOUR);
    let encoded = encode_nav(&[base_gps]).expect("encode NAV");
    let reparsed = parse_nav(&encoded).expect("parse encoded GPS record with 6h fit interval");
    assert_eq!(reparsed.len(), 1);
    assert_eq!(
        reparsed[0].fit_interval_s,
        Some(6.0 * SECONDS_PER_HOUR),
        "explicit 6 h fit interval round-trips exactly"
    );

    // QZSS states a fit flag in ORBIT-7; with the record's fit interval absent the flag
    // is written blank and reads back absent. Galileo and BeiDou state no fit interval.
    let mut base_qzss = base_gps;
    base_qzss.satellite_id = GnssSatelliteId::new(GnssSystem::Qzss, 1).unwrap();
    base_qzss.message = NavMessage::QzssLnav;
    base_qzss.fit_interval_s = None;
    let encoded_qzss = encode_nav(&[base_qzss]).expect("encode NAV");
    let reparsed_qzss = parse_nav(&encoded_qzss).expect("parse encoded QZSS record");
    assert_eq!(reparsed_qzss.len(), 1);
    assert_eq!(reparsed_qzss[0].satellite_id.system, GnssSystem::Qzss);
    assert_eq!(reparsed_qzss[0].message, NavMessage::QzssLnav);
    assert_eq!(reparsed_qzss[0].fit_interval_s, None);

    let mut base_gal = records()
        .into_iter()
        .find(|r| r.satellite_id.system == GnssSystem::Galileo)
        .expect("Galileo record");
    base_gal.fit_interval_s = None;
    let encoded_gal = encode_nav(&[base_gal]).expect("encode NAV");
    let reparsed_gal = parse_nav(&encoded_gal).expect("parse encoded Galileo record");
    assert_eq!(reparsed_gal[0].fit_interval_s, None);

    let mut base_bds = records()
        .into_iter()
        .find(|r| r.satellite_id.system == GnssSystem::BeiDou)
        .expect("BeiDou record");
    base_bds.fit_interval_s = None;
    let encoded_bds = encode_nav(&[base_bds]).expect("encode NAV");
    let reparsed_bds = parse_nav(&encoded_bds).expect("parse encoded BeiDou record");
    assert_eq!(reparsed_bds[0].fit_interval_s, None);
}

/// The single-frequency clock of the record the store selects for `sat` at `t_j2000_s`:
/// the store's clock, which is RTKLIB's `satposs` clock without the group delay, less
/// that record's group delay. It equals the record's `dt_clock_total_s` bit for bit, so
/// comparing it identifies the selected record by its group delay as well.
fn single_frequency_clock_s(store: &BroadcastStore, sat: GnssSatelliteId, t_j2000_s: f64) -> f64 {
    use crate::spp::EphemerisSource;
    let (_, clock_s) = store
        .position_clock_at_j2000_s(sat, t_j2000_s)
        .expect("broadcast state");
    clock_s
        - store
            .single_frequency_group_delay_s(sat, t_j2000_s)
            .expect("broadcast group delay")
}

/// The store evaluates a Keplerian record at every bit of the query epoch. One ulp
/// (2^-23 s) past a whole second near 6.5e8 s J2000 is lost when `GPS_EPOCH_TO_J2000_S`
/// is added first: the sum, near 1.28e9 s, has 2^-22 s spacing and rounds the half-way
/// case to the whole second. The state is the record evaluated at the exact seconds of
/// week, and the clock is the RTKLIB `satposs` clock (polynomial plus relativity).
#[test]
fn keplerian_store_state_keeps_every_bit_of_the_epoch() {
    use crate::spp::EphemerisSource;

    let store = BroadcastStore::from_nav(&fixture_text()).expect("parse NAV fixture");
    let first = *store
        .records()
        .iter()
        .find(|r| r.satellite_id.system == GnssSystem::Gps)
        .expect("GPS record");
    let whole = toe_as_j2000_s(&first) + 60.0;
    let t = f64::from_bits(whole.to_bits() + 1);
    let ulp = t - whole;
    #[allow(clippy::disallowed_methods)] // literal exponent
    let expected_ulp = 2.0_f64.powi(-23);
    assert_eq!(ulp.to_bits(), expected_ulp.to_bits());
    let rounded_sow = (t + crate::constants::GPS_EPOCH_TO_J2000_S).rem_euclid(SECONDS_PER_WEEK);
    assert_eq!(
        rounded_sow.to_bits(),
        (first.elements.toe_sow + 60.0).to_bits(),
        "the rounded epoch drops the last bit"
    );

    let rec = *store
        .select_record_at(first.satellite_id, t)
        .expect("record at the epoch");
    // `t - toe` is exact (both near 6.5e8 s on the 2^-23 s grid), and so is its sum with
    // the whole-second `toe_sow`.
    let sow = rec.elements.toe_sow + (t - toe_as_j2000_s(&rec));
    assert_ne!(sow.to_bits(), rounded_sow.to_bits());
    let expected = satellite_state(
        &rec.elements,
        &rec.clock,
        &rec.constants(),
        sow,
        rec.broadcast_clock_group_delay_s(),
        false,
    )
    .expect("state at the exact seconds of week");
    let (position, clock) = store
        .position_clock_at_j2000_s(rec.satellite_id, t)
        .expect("state");
    assert_eq!(
        position.map(f64::to_bits),
        expected
            .orbit
            .position()
            .expect("position")
            .as_array()
            .map(f64::to_bits)
    );
    assert_eq!(
        clock.to_bits(),
        (expected.clock.dt_clock_poly_s + expected.clock.dt_rel_s).to_bits()
    );
}

/// The GLONASS time from the reference epoch keeps every bit of the query epoch: the
/// reference epoch is a whole second, so `t - toe` is exact, and the state and clock
/// are the record propagated over exactly that `tk`. The velocity's 1 ms step is added
/// to the fraction of `tk`'s second, as RTKLIB `timeadd` adds it.
#[test]
fn glonass_store_state_keeps_every_bit_of_the_epoch() {
    use crate::spp::EphemerisSource;

    let store = BroadcastStore::from_nav(&glonass_fixture_text()).expect("parse GLONASS NAV");
    let r0 = store.glonass_records()[0];
    let toe_gpst = r0.toe_utc_j2000_s + 18.0; // leap seconds for 2020
    let whole = toe_gpst + 60.0;
    let t = f64::from_bits(whole.to_bits() + 1);
    let tk = t - toe_gpst;
    assert_eq!(
        (tk - 60.0).to_bits(),
        (t - whole).to_bits(),
        "tk keeps the last bit"
    );
    assert!(tk > 60.0);

    let state0 = [
        r0.pos_m[0],
        r0.pos_m[1],
        r0.pos_m[2],
        r0.vel_m_s[0],
        r0.vel_m_s[1],
        r0.vel_m_s[2],
    ];
    let expected = crate::glonass::propagate(state0, r0.acc_m_s2, tk).expect("propagate");
    let (position, clock) = store
        .position_clock_at_j2000_s(r0.satellite_id, t)
        .expect("GLONASS state");
    assert_eq!(
        position.map(f64::to_bits),
        [expected[0], expected[1], expected[2]].map(f64::to_bits)
    );
    // The clock is RTKLIB `geph2pos`'s, `-TauN + GammaN·tk` with `tk` not iterated, as
    // `satposs` returns it. This test once required the refined `geph2clk` form.
    assert_eq!(
        clock.to_bits(),
        crate::glonass::position_clock_offset_s(r0.clk_bias, r0.gamma_n, tk).to_bits()
    );
    assert_eq!(clock.to_bits(), (r0.clk_bias + r0.gamma_n * tk).to_bits());

    let end = crate::glonass::propagate(state0, r0.acc_m_s2, ephpos_stepped_tk(tk))
        .expect("propagate 1 ms later");
    let velocity = store
        .selected_record_velocity(r0.satellite_id, t)
        .expect("GLONASS velocity");
    assert_eq!(
        velocity.map(f64::to_bits),
        [
            (end[0] - expected[0]) / EPHPOS_STEP_S,
            (end[1] - expected[1]) / EPHPOS_STEP_S,
            (end[2] - expected[2]) / EPHPOS_STEP_S,
        ]
        .map(f64::to_bits)
    );
}

/// RTKLIB `satposs` returns each broadcast satellite's velocity from `ephpos`: the
/// record's positions at the transmission epoch and at `timeadd(epoch, 1E-3)`,
/// differenced over 1 ms. `tests/fixtures/rtk/rtklib_spp_selection_oracle.json`
/// (`fixtures-generators/rtklib_spp_oracle/generate.sh`, RTKLIB demo5 75a2e562 built
/// with `-ffp-contract=off` and the portable libm) records 20,156 of them with the
/// transmission `gtime_t` as its whole J2000 second and the bits of its fraction. Each
/// equals, bit for bit, the velocity of the record selected at the observation epoch,
/// evaluated at that exact transmission epoch.
#[test]
fn selected_record_velocity_matches_rtklib_satposs_at_split_transmit_epochs() {
    use crate::astro::time::RtklibEpoch;

    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/rtk/rtklib_spp_selection_oracle.json"
    );
    let oracle: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}")),
    )
    .expect("parse RTKLIB selection oracle");
    assert_eq!(
        oracle["rtklib"].as_str(),
        Some("rtklibexplorer/RTKLIB demo5 75a2e56275485b21a67bd35bc94bbeb8936e1a74")
    );
    assert_eq!(
        oracle["arithmetic"].as_str(),
        Some("-ffp-contract=off -fno-fast-math; portable libm 0.2.16")
    );
    assert_eq!(
        oracle["nav"].as_str(),
        Some("nav/ESBC00DNK_R_20201770000_01D_MN.rnx")
    );
    let mut store = BroadcastStore::from_nav(&fixture_text()).expect("parse NAV fixture");
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let number = |value: &serde_json::Value| value.as_f64().expect("number");
    let mut checked = 0usize;
    for run in oracle["runs"].as_array().expect("runs") {
        for case in run["cases"].as_array().expect("cases") {
            let fields = case["epoch"].as_array().expect("epoch");
            let field = |index: usize| fields[index].as_i64().expect("epoch field") as i32;
            let (whole, fraction) = RtklibEpoch::from_civil(
                field(0),
                field(1),
                field(2),
                field(3),
                field(4),
                number(&fields[5]),
            )
            .expect("observation epoch")
            .parts();
            let selection_j2000_s = whole as f64 + fraction;
            for state in case["satellite_states"].as_array().expect("states") {
                let sat: GnssSatelliteId = state["sat"]
                    .as_str()
                    .expect("sat")
                    .parse()
                    .expect("satellite id");
                let fraction_bits = state["transmit_fraction_bits"]
                    .as_str()
                    .expect("fraction bits");
                let transmit = RtklibEpoch::new(
                    state["transmit_j2000_whole_s"]
                        .as_i64()
                        .expect("whole seconds"),
                    f64::from_bits(u64::from_str_radix(fraction_bits, 16).expect("bits")),
                )
                .and_then(RtklibEpoch::into_epoch_query)
                .expect("transmission epoch");
                let expected: Vec<u64> = state["velocity_m_s"]
                    .as_array()
                    .expect("velocity")
                    .iter()
                    .map(|component| number(component).to_bits())
                    .collect();
                let velocity = store
                    .selected_record_velocity_at_epoch_query(sat, &transmit, selection_j2000_s)
                    .unwrap_or_else(|| panic!("{sat} velocity at {fraction_bits}"));
                assert_eq!(
                    velocity.map(f64::to_bits).to_vec(),
                    expected,
                    "{sat} at {whole} + {fraction_bits}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 20_156);
}

/// The RTKLIB `ephpos` oracle for GLONASS and SBAS records at split transmission
/// epochs, the satellite each case names, and the case's fields.
fn rtklib_ephpos_glonass_sbas_cases() -> (String, Vec<serde_json::Value>) {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let oracle: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixtures.join("rtk/rtklib_ephpos_glonass_sbas_oracle.json"))
            .expect("read RTKLIB ephpos oracle"),
    )
    .expect("parse RTKLIB ephpos oracle");
    assert_eq!(
        oracle["provenance"]["commit"].as_str(),
        Some("75a2e56275485b21a67bd35bc94bbeb8936e1a74")
    );
    let nav_name = oracle["nav"].as_str().expect("nav").to_string();
    let nav = std::fs::read(fixtures.join(&nav_name)).expect("read NAV fixture");
    use sha2::{Digest, Sha256};
    assert_eq!(
        Some(format!("{:x}", Sha256::digest(&nav)).as_str()),
        oracle["nav_sha256"].as_str(),
        "{nav_name} input hash"
    );
    let cases = oracle["cases"].as_array().expect("cases").clone();
    (String::from_utf8(nav).expect("NAV text"), cases)
}

/// The satellite an RTKLIB `satno2id` label names: `Rnn` for GLONASS, the SBAS PRN
/// `1nn` for SBAS satellite `Snn`.
fn rtklib_satellite(label: &str) -> GnssSatelliteId {
    let id = match label.parse::<u32>() {
        Ok(prn) => format!("S{:02}", prn - 100),
        Err(_) => label.to_string(),
    };
    id.parse().unwrap_or_else(|_| panic!("satellite {label}"))
}

/// A binary64 an RTKLIB oracle states as its 16 hexadecimal digits.
fn hex_f64(value: &serde_json::Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().expect("hex bits"), 16).expect("bits"))
}

/// RTKLIB `ephpos` evaluates a GLONASS (`geph2pos`) or SBAS (`seph2pos`) record at a
/// transmission epoch and at `timeadd(epoch, 1E-3)`, and differences the positions over
/// 1 ms. `tests/fixtures/rtk/rtklib_ephpos_glonass_sbas_oracle.json`
/// (`fixtures-generators/rtklib_ephpos_oracle/generate.sh`, RTKLIB demo5 75a2e562 built
/// with `-ffp-contract=off` and the portable libm) records those velocities over
/// `BRDM00DLR_S_20201760000_01D_MN.rnx` at transmission epochs 67.5 to 80 ms before a
/// whole selection second, each a whole J2000 second and the bits of its fraction. The
/// velocity of the record selected at that second, evaluated at the exact transmission
/// epoch, equals RTKLIB's bit for bit for every record RTKLIB `satexclude` keeps (2,228
/// GLONASS and 172 SBAS cases); a record it drops for health or URA has none.
#[test]
fn glonass_and_sbas_record_velocities_match_rtklib_ephpos_at_split_epochs() {
    use crate::astro::time::RtklibEpoch;

    let (nav, cases) = rtklib_ephpos_glonass_sbas_cases();
    let mut store = BroadcastStore::from_nav(&nav).expect("parse NAV fixture");
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let (mut compared, mut excluded) = ([0usize; 2], 0usize);
    for case in &cases {
        let fields = case.as_array().expect("case");
        let sat = rtklib_satellite(fields[0].as_str().expect("satellite"));
        let whole = |index: usize| fields[index].as_i64().expect("whole seconds");
        let epoch = RtklibEpoch::new(whole(2), hex_f64(&fields[3]))
            .and_then(RtklibEpoch::into_epoch_query)
            .expect("transmission epoch");
        let expected: Vec<u64> = fields[12..15]
            .iter()
            .map(|v| hex_f64(v).to_bits())
            .collect();
        let rtklib_excluded = fields[8].as_i64() == Some(1);
        match store.selected_record_velocity_at_epoch_query(sat, &epoch, whole(1) as f64) {
            Some(velocity) => {
                assert_eq!(
                    velocity.map(f64::to_bits).to_vec(),
                    expected,
                    "{sat} at {} + {}",
                    whole(2),
                    fields[3]
                );
                compared[usize::from(sat.system == GnssSystem::Sbas)] += 1;
            }
            None => {
                assert!(rtklib_excluded, "{sat} at {}", whole(2));
                excluded += 1;
            }
        }
    }
    assert_eq!((compared, excluded), ([2_228, 172], 1_155));
}

// ---------------------------------------------------------------------------
// RINEX navigation field and record format tests.
// ---------------------------------------------------------------------------

pub(super) fn all_nav_fixture_paths() -> Vec<&'static str> {
    vec![
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
        ),
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_RN.rnx"
        ),
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/nav/KMS300DNK_R_20221591000_01H_MN.rnx"
        ),
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/nav/BRD400DLR_S_20261800000_01H_MN_trim.rnx"
        ),
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/nav/BRDC00GOP_R_20210010000_01D_MN.rnx"
        ),
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ssr/BRDC00WRD_S_20261820000_G30_G31.rnx"
        ),
    ]
}

/// A file read and written unchanged comes back byte for byte, header and
/// every block, for every committed navigation fixture (RINEX 3.04, 3.05, 4.00, 4.02).
#[test]
fn committed_nav_fixtures_round_trip_byte_for_byte() {
    for path in all_nav_fixture_paths() {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let file = parse_nav_file(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"));
        assert!(
            file.departures().is_empty(),
            "{path}: {:?}",
            file.departures()
        );
        let written = encode_nav_file(&file).unwrap_or_else(|e| panic!("encode {path}: {e}"));
        assert!(written == text, "{path} does not round-trip byte for byte");
    }
}

/// An entry is restated from its text only when that text reads, in the file's
/// version, with no departure the entry did not already have. A RINEX 3.04 GLONASS
/// record carried into a file relabelled 3.05 lacks the fourth orbit line 3.05 requires,
/// so it is formatted with that line, and the output reads strictly.
#[test]
fn an_entry_is_restated_only_when_it_reads_without_new_departures() {
    let text = glonass_text(&r01_glonass_lines());
    let mut file = parse_nav_file(&text).expect("read 3.04");
    assert_eq!(encode_nav_file(&file).expect("restate"), text);
    let record = parse_glonass(&text).expect("parse 3.04")[0];

    file.header.version = NavVersion::new(3, 5);
    let written = encode_nav_file(&file).expect("write 3.05");
    let reread = parse_glonass(&written).expect("the 3.05 output reads strictly");
    assert_eq!(reread.len(), 1);
    assert_eq!(reread[0].pos_m, record.pos_m);
    assert_eq!(reread[0].status_flags, None);
    let block_lines = written
        .lines()
        .skip_while(|line| !line.contains("END OF HEADER"))
        .skip(1)
        .count();
    assert_eq!(block_lines, 5, "{written}");
}

/// A CNAV-family record built without its CNAV parameters cannot be written; the writer
/// reports it rather than panicking.
#[test]
fn encode_nav_refuses_a_cnav_record_without_cnav_parameters() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &cnav_lines("G03"));
    let mut record = parse_nav(&text).expect("parse CNAV")[0];
    record.cnav = None;
    assert!(matches!(
        encode_nav(&[record]),
        Err(NavWriteError::NotRepresentable { .. })
    ));
}

/// A GPS record whose fit field is negative or unreadable, or whose accuracy is blank,
/// keeps its orbit and clock: the field reads as not known and the departure is
/// reported with the record's line. The strict reader refuses it. The file restates the
/// fields as written.
#[test]
fn a_bad_fit_field_or_blank_accuracy_costs_only_that_field() {
    for (line, field, value) in [
        (7, 1, "-1.000000000000e+00"),
        (7, 1, "not-a-number"),
        (6, 0, ""),
    ] {
        let mut lines = g01_lines();
        lines[line] = replace_orbit_field(&lines[line], field, value);
        let text = nav_text(&lines);
        assert!(parse_nav(&text).is_err(), "{value:?}");
        let lenient = parse_nav_lenient(&text).expect("lenient");
        assert_eq!(lenient.records.len(), 1, "{value:?}");
        assert_eq!(lenient.departures.len(), 1, "{value:?}");
        assert_eq!(lenient.departures[0].line, 3, "{value:?}");
        let record = lenient.records[0];
        if line == 7 {
            assert_eq!(record.fit_interval_s, None);
        } else {
            assert_eq!(record.sv_accuracy_m, None);
        }
        let store = BroadcastStore::from_nav(&text).expect("store");
        assert_eq!(store.records().len(), 1);
        let file = parse_nav_file(&text).expect("file");
        assert_eq!(encode_nav_file(&file).expect("restate"), text);
    }
}

/// The committed goldens against RTKLIB's own functions: `tests/fixtures/
/// rtklib_ephemeris_oracle.json` holds the outputs of RTKLIB demo5 `eph2pos`, `eph2clk`,
/// `geph2pos`, `geph2clk` and `seph2pos` (built against the Rust `libm` crate, no fused
/// multiply-add; `fixtures-generators/rtklib_oracle/`) on the goldens' inputs. Every
/// golden position and clock, and this crate's `eph2clk` and SBAS evaluations, equal
/// RTKLIB's bits.
#[test]
fn goldens_equal_the_rtklib_ephemeris_oracle() {
    let read = |name: &str| -> serde_json::Value {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {name}: {e}"))
    };
    let bits = |text: &str| -> u64 {
        u64::from_str_radix(text.trim_start_matches("0x"), 16).expect("bit pattern")
    };
    let oracle_doc = read("rtklib_ephemeris_oracle.json");
    let oracle: std::collections::BTreeMap<String, serde_json::Value> = oracle_doc["cases"]
        .as_array()
        .expect("oracle cases")
        .iter()
        .map(|case| {
            (
                case["name"].as_str().expect("name").to_string(),
                case["outputs"].clone(),
            )
        })
        .collect();
    let rtklib = |case: &str, key: &str| -> u64 {
        bits(
            oracle[case][key]["rtklib"]
                .as_str()
                .unwrap_or_else(|| panic!("oracle {case}.{key}")),
        )
    };
    let mut checked = 0;

    // Keplerian: position and `eph2pos` clock from the golden, `eph2clk` from this crate.
    let broadcast = read("broadcast_golden.json");
    for case in broadcast["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let exp = &case["expect_hex"];
        let golden = |key: &str| bits(exp[key].as_str().expect("golden value"));
        for key in ["x_m", "y_m", "z_m"] {
            assert_eq!(golden(key), rtklib(name, key), "{name}.{key}");
        }
        let clock = f64::from_bits(golden("dt_clock_poly_s")) + f64::from_bits(golden("dt_rel_s"));
        assert_eq!(
            clock.to_bits(),
            rtklib(name, "eph2pos_dts"),
            "{name} eph2pos clock"
        );
        let ck = &case["clock_hex"];
        let hexf = |key: &str| f64::from_bits(bits(ck[key].as_str().expect("clock term")));
        let polynomial = ClockPolynomial {
            af0: hexf("af0"),
            af1: hexf("af1"),
            af2: hexf("af2"),
            toc_sow: hexf("toc_sow"),
        };
        let t_sow = f64::from_bits(bits(case["t_sow_hex"].as_str().expect("t")));
        let bias = crate::broadcast::satellite_clock_bias_s(&polynomial, t_sow).expect("eph2clk");
        assert_eq!(
            bias.to_bits(),
            rtklib(name, "eph2clk_dts"),
            "{name} eph2clk"
        );
        checked += 5;
    }

    // GLONASS: the golden's final state and both clocks.
    let glonass = read("glonass_golden.json");
    for case in glonass["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let exp = &case["expect"];
        let hex_float = |value: &serde_json::Value| -> u64 {
            let text = value.as_str().expect("hex float");
            let (sign, rest) = match text.strip_prefix('-') {
                Some(rest) => (-1.0, rest),
                None => (1.0, text),
            };
            let rest = rest.strip_prefix("0x").expect("0x");
            let (mantissa, exponent) = rest.split_once('p').expect("p");
            let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
            let digits = format!("{whole}{fraction}");
            let value = u64::from_str_radix(&digits, 16).expect("hex digits") as f64;
            let exponent: i32 = exponent.parse().expect("exponent");
            let scale = exponent - 4 * i32::try_from(fraction.len()).expect("length");
            (sign * value * crate::astro::math::powi(2.0, scale)).to_bits()
        };
        let state = exp["final_state"].as_array().expect("final state");
        for (index, key) in ["x_m", "y_m", "z_m"].iter().enumerate() {
            assert_eq!(hex_float(&state[index]), rtklib(name, key), "{name}.{key}");
        }
        assert_eq!(
            hex_float(&exp["position_clock_offset_s"]),
            rtklib(name, "geph2pos_dts"),
            "{name} geph2pos clock"
        );
        assert_eq!(
            hex_float(&exp["clock_offset_s"]),
            rtklib(name, "geph2clk_dts"),
            "{name} geph2clk"
        );
        checked += 5;
    }

    // SBAS: the first record of the RINEX 4 fixture, evaluated by this crate.
    let sbas = parse_nav_file(&v4_fixture_text())
        .expect("read KMS300")
        .sbas_records()
        .next()
        .expect("an SBAS record");
    for offset in [0.0, 60.0, 360.0] {
        let name = format!(
            "{}_t0_plus_{offset:.0}s",
            sbas.satellite_id.to_string().to_lowercase()
        );
        let (position, clock) = sbas.position_clock_at_j2000_s(sbas.t0_j2000_s() + offset);
        for (index, key) in ["x_m", "y_m", "z_m"].iter().enumerate() {
            assert_eq!(
                position[index].to_bits(),
                rtklib(&name, key),
                "{name}.{key}"
            );
        }
        assert_eq!(
            clock.to_bits(),
            rtklib(&name, "seph2pos_dts"),
            "{name} clock"
        );
        checked += 4;
    }

    assert_eq!(
        checked,
        oracle_doc["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .map(|case| {
                case["outputs"]
                    .as_object()
                    .expect("outputs")
                    .keys()
                    .filter(|key| key.as_str() != "seph2clk_dts")
                    .count()
            })
            .sum::<usize>(),
        "every RTKLIB output but seph2clk, which this crate has no counterpart of, is compared"
    );
}

/// A changed record is formatted from its fields, and every field the record
/// states survives: GPS IODC, codes on L2, L2 P flag and transmission time; the Galileo
/// data-source words 258 (F/NAV, E5a clock) and 513, 516, 517 (I/NAV, E5b clock) with
/// their clock bits; the BeiDou AODC.
#[test]
fn stated_fields_survive_a_formatted_record() {
    let original = records();
    let g01 = original
        .iter()
        .find(|r| r.satellite_id == GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap())
        .expect("G01");
    // G01's first record: codes on L2 1, L2 P flag 0, IODC 58, t_tm 356106, fit 4 h.
    assert_eq!(g01.l2_codes(), Some(1.0));
    assert_eq!(g01.l2p_data_flag(), Some(0.0));
    assert_eq!(g01.iodc(), Some(58.0));
    assert_eq!(g01.transmission_time_sow(), Some(356_106.0));
    assert_eq!(g01.stated.orbit7_field2, Some(4.0));

    let words: std::collections::BTreeSet<u32> = original
        .iter()
        .filter_map(BroadcastRecord::galileo_data_sources)
        .collect();
    assert_eq!(words, [258, 517].into_iter().collect());
    assert!(original
        .iter()
        .filter(|r| r.satellite_id.system == GnssSystem::BeiDou)
        .all(|r| r.beidou_aodc().is_some()));

    // Every record, formatted from its fields, reads back identical.
    let encoded = encode_nav(&original).expect("encode NAV");
    let reparsed = parse_nav(&encoded).expect("reparse");
    assert_eq!(reparsed, original);
    let reparsed_words: std::collections::BTreeSet<u32> = reparsed
        .iter()
        .filter_map(BroadcastRecord::galileo_data_sources)
        .collect();
    assert_eq!(reparsed_words, words);

    // I/NAV words 513 (E1-B, E5b clock) and 516 (E5b-I, E5b clock) keep their bits.
    for word in [513_u32, 516] {
        let mut lines = e01_lines();
        lines[5] = replace_orbit_field(&lines[5], 1, &d19_12(f64::from(word)));
        let recs = parse_nav(&nav_text(&lines)).expect("parse Galileo word");
        assert_eq!(recs[0].message, NavMessage::GalileoInav);
        let encoded = encode_nav(&recs).expect("encode");
        let reparsed = parse_nav(&encoded).expect("reparse");
        assert_eq!(reparsed[0].galileo_data_sources(), Some(word));
    }

    // A record that states no word is written with its message's source bits and the
    // clock bit they imply, as RTKLIB's RTCM decoder states them: 517 and 258.
    let e01 = parse_nav(&nav_text(&e01_lines())).expect("parse E01")[0];
    for (message, word) in [
        (NavMessage::GalileoInav, 517_u32),
        (NavMessage::GalileoFnav, 258),
    ] {
        let mut record = e01;
        record.message = message;
        record.issue_of_data = record
            .issue_of_data
            .map(|issue| BroadcastIssue { message, ..issue });
        record.stated.orbit5_field2 = None;
        let encoded = encode_nav(&[record]).expect("encode");
        let reparsed = parse_nav(&encoded).expect("reparse")[0];
        assert_eq!(reparsed.galileo_data_sources(), Some(word));
        assert_eq!(reparsed.message, message);
    }
}

/// One header record: `content` in columns 1-60 and `label` from column 61.
fn header_record(content: &str, label: &str) -> String {
    format!("{content:<60}{label}\n")
}

/// Every written header carries `PGM / RUN BY / DATE` with its label in columns
/// 61-80; a header built in code writes its ionosphere, time system correction and leap
/// second records, which read back; a RINEX 4 file of legacy records is written as RINEX
/// 4 frames.
#[test]
fn written_headers_carry_program_iono_time_and_leap_records() {
    let encoded = encode_nav(&records()[..1]).expect("encode NAV");
    let pgm = encoded
        .lines()
        .find(|line| line.get(60..).map(str::trim) == Some("PGM / RUN BY / DATE"))
        .expect("a PGM / RUN BY / DATE record");
    assert!(pgm.starts_with("sidereon"));

    let esbc = parse_nav_file(&fixture_text()).expect("parse ESBC");
    let mut header = esbc.header.clone();
    header.text.clear();
    let mut file = NavFile::new(header);
    file.entries = esbc
        .entries
        .iter()
        .take(3)
        .map(|entry| NavEntry::new(entry.item.clone()))
        .collect();
    let written = encode_nav_file(&file).expect("encode built header");
    let reread = parse_nav_file(&written).expect("reparse built header");
    assert_eq!(reread.header.without_text(), esbc.header.without_text());
    assert_eq!(reread.header.iono, esbc.header.iono);
    assert_eq!(
        reread.header.time_system_corrections.len(),
        3,
        "GAGP, GAUT and GPUT"
    );
    assert_eq!(
        reread.header.leap_seconds.as_ref().map(|l| l.current),
        Some(18)
    );

    // A RINEX 4 header over legacy records writes RINEX 4 frames.
    let mut v4 = NavFile::new(NavHeader::new(NavVersion::new(4, 0)));
    v4.entries = file.entries.clone();
    let written = encode_nav_file(&v4).expect("encode v4 legacy records");
    assert!(written.contains("> EPH "));
    let reread = parse_nav(&written).expect("reparse v4");
    assert_eq!(reread, file.keplerian_records().collect::<Vec<_>>());
}

/// The header's QZSS and NavIC Klobuchar sets and its time system
/// corrections are read; so are the RINEX 4 STO frames.
#[test]
fn header_qzss_navic_sets_and_time_system_corrections_are_read() {
    let gop = parse_nav_file(&brdc_gop_text()).expect("parse GOP");
    let iono = gop.header.iono;
    let qzss = iono.qzss.expect("QZSA/QZSB");
    assert_eq!(qzss.alpha[0], 8.3819e-09);
    assert_eq!(qzss.beta[3], 4.1288e06);
    let navic = iono.navic.expect("IRNA/IRNB");
    assert_eq!(navic.alpha[2], -7.5102e-06);
    assert_eq!(navic.beta[0], 1.2698e05);
    assert_eq!(iono.galileo_disturbance_flags, Some(0.0));
    let codes: Vec<&str> = gop
        .header
        .time_system_corrections
        .iter()
        .map(|c| c.code.as_str())
        .collect();
    assert_eq!(
        codes,
        vec!["XXXX", "GAUT", "GPUT", "GLUT", "GAGP", "GLGP", "QZUT", "BDUT", "IRUT", "IRGP"]
    );
    let gpst = &gop.header.time_system_corrections[2];
    assert_eq!(gpst.a0_s, -3.7252902985e-09);
    assert_eq!(gpst.a1_s_s, Some(-1.065814104e-14));
    assert_eq!(gpst.reference_time_s, Some(61_440.0));
    assert_eq!(gpst.reference_week, Some(2139.0));

    let kms = parse_nav_file(&v4_fixture_text()).expect("parse KMS");
    let sto: Vec<&SystemTimeOffset> = kms
        .entries
        .iter()
        .filter_map(|e| match &e.item {
            NavItem::SystemTimeOffset(sto) => Some(sto),
            _ => None,
        })
        .collect();
    assert_eq!(sto.len(), 3);
    assert_eq!(sto[0].offset_code, "GPUT");
    assert_eq!(sto[0].utc_id.as_deref(), Some("UTC(USNO)"));
    assert_eq!(sto[0].transmission_time_sow, 295_284.0);
    assert_eq!(sto[2].offset_code, "GAGP");
    assert_eq!(sto[2].utc_id, None);
}

/// The lenient reader reports every block it does not return: on the RINEX 4.00
/// fixture 24 GLONASS and 158 SBAS records, three STO and three ION frames; on the 4.02
/// trim, a BeiDou CNV2 frame that is not decoded.
#[test]
fn lenient_parse_reports_the_blocks_it_does_not_return() {
    let kms = parse_nav_lenient(&v4_fixture_text()).expect("parse KMS");
    assert!(kms.skipped.is_empty());
    let count = |kind| kms.other.iter().filter(|b| b.kind == kind).count();
    assert_eq!(count(OtherNavBlockKind::Glonass), 24);
    assert_eq!(count(OtherNavBlockKind::Sbas), 158);
    assert_eq!(count(OtherNavBlockKind::SystemTimeOffset), 3);
    assert_eq!(count(OtherNavBlockKind::Ionosphere), 3);
    assert_eq!(count(OtherNavBlockKind::NotDecoded), 0);

    let brd = parse_nav_lenient(&cnav_fixture_text()).expect("parse BRD400");
    let not_decoded: Vec<_> = brd
        .other
        .iter()
        .filter(|b| b.kind == OtherNavBlockKind::NotDecoded)
        .collect();
    assert_eq!(not_decoded.len(), 1);
    assert_eq!(not_decoded[0].satellite, "C19");
    assert_eq!(not_decoded[0].message_token.as_deref(), Some("CNV2"));
}

/// `parse_glonass` reads RINEX 4 FDMA frames.
#[test]
fn parse_glonass_reads_rinex_4_fdma_frames() {
    let recs = parse_glonass(&v4_fixture_text()).expect("parse v4 GLONASS");
    assert_eq!(recs.len(), 24);
    let r03 = recs
        .iter()
        .find(|r| r.satellite_id == GnssSatelliteId::new(GnssSystem::Glonass, 3).unwrap())
        .expect("R03");
    // R03's fourth orbit line: status flags 183, dTauN -2.793967723846e-09 s, URAI 3,
    // health flags 0.
    assert_eq!(r03.status_flags_word(), Some(183));
    assert_eq!(r03.l1_l2_group_delay_s(), Some(-2.793967723846e-09));
    assert_eq!(r03.urai, Some(3.0));
    assert_eq!(r03.health_flags_word(), Some(0));
    assert_eq!(r03.freq_channel, 5);
}

/// A RINEX 3 record whose satellite field is written `G 1` starts a record, as
/// RTKLIB's `satid2no` reads it, instead of joining the record before it; a record
/// followed by non-blank lines beyond its layout is a departure.
#[test]
fn space_padded_record_start_is_a_record() {
    let mut lines = satellite_lines(G01_LINES, "G02");
    lines.extend(satellite_lines(G01_LINES, "G 1"));
    let recs = parse_nav(&nav_text(&lines)).expect("parse G02 then G 1");
    assert_eq!(
        recs.iter().map(|r| r.satellite_id.prn).collect::<Vec<_>>(),
        vec![2, 1]
    );

    let mut lines = g01_lines();
    lines.push("     1.000000000000e+00".to_string());
    let text = nav_text(&lines);
    assert_eq!(
        parse_nav(&text),
        Err(NavParseError::ExtraRecordLines {
            satellite: "G01".to_string()
        })
    );
    let lenient = parse_nav_lenient(&text).expect("lenient");
    assert_eq!(lenient.records.len(), 1);
    assert_eq!(lenient.departures.len(), 1);
    assert_eq!(lenient.departures[0].line, 3);

    // A blank line after a record is not a departure.
    let mut lines = g01_lines();
    lines.push(String::new());
    assert_eq!(parse_nav(&nav_text(&lines)).expect("blank line").len(), 1);

    // A non-blank line before the first record belongs to no record.
    let text = format!("{V3_NAV_HEADER}stray text\n{}", join(G01_LINES));
    assert_eq!(
        parse_nav(&text),
        Err(NavParseError::UnexpectedLine { line: 3 })
    );
    assert_eq!(parse_nav_lenient(&text).expect("lenient").records.len(), 1);
}

/// Header labels are matched in columns 61-80 exactly. A comment that mentions `LEAP
/// SECONDS` or `END OF HEADER` is a comment; a label that starts in column 62 is not the
/// label, and text past column 80 is not part of it.
#[test]
fn header_labels_are_matched_in_their_columns() {
    let text = format!(
        "{}{}{}{}{}{}",
        header_record(
            "     3.05           NAVIGATION DATA     M",
            "RINEX VERSION / TYPE"
        ),
        header_record("LEAP SECONDS WILL CHANGE 2016-12-31", "COMMENT"),
        header_record("END OF HEADER is the last header line", "COMMENT"),
        header_record("    18", "LEAP SECONDS"),
        header_record("", "END OF HEADER"),
        join(G01_LINES)
    );
    assert_eq!(parse_leap_seconds(&text), Ok(Some(18.0)));
    let store = BroadcastStore::from_nav(&text).expect("comments do not end the header");
    assert_eq!(store.records().len(), 1);
    let header = store.header().expect("header");
    assert_eq!(header.comments.len(), 2);
    assert!(store.departures().is_empty());

    let shifted = format!(
        "{}{}{}",
        header_record(
            "     3.05           NAVIGATION DATA     M",
            "RINEX VERSION / TYPE"
        ),
        header_record("    17", " LEAP SECONDS"),
        header_record("", "END OF HEADER")
    );
    assert_eq!(parse_leap_seconds(&shifted), Ok(None));
    let trailing = format!(
        "{}{}{}",
        header_record(
            "     3.05           NAVIGATION DATA     M",
            "RINEX VERSION / TYPE"
        ),
        header_record("    18", "LEAP SECONDS        extra"),
        header_record("", "END OF HEADER")
    );
    assert_eq!(parse_leap_seconds(&trailing), Ok(Some(18.0)));
}

/// One record that cannot be read costs only itself. A file with a corrupt record of
/// each system keeps every other record, and each corrupt one is reported with its line
/// and reason.
#[test]
fn from_nav_keeps_every_readable_record_and_reports_the_rest() {
    let mut lines = g01_lines();
    let mut bad_gps = satellite_lines(G01_LINES, "G02");
    bad_gps[2] = replace_orbit_field(&bad_gps[2], 1, "not-a-number");
    lines.extend(bad_gps);
    let mut galileo = e01_lines();
    galileo[5] = replace_orbit_field(&galileo[5], 1, "5.170000000000e+02");
    lines.extend(galileo.clone());
    let mut bad_galileo = satellite_lines(
        &galileo.iter().map(String::as_str).collect::<Vec<_>>(),
        "E02",
    );
    bad_galileo[1] = replace_orbit_field(&bad_galileo[1], 1, "");
    lines.extend(bad_galileo);
    lines.extend(r01_glonass_lines());
    let mut bad_glonass = satellite_lines(R01_GLONASS_LINES, "R02");
    bad_glonass[1] = replace_fourth_orbit_field(&bad_glonass[1], "");
    lines.extend(bad_glonass);
    let text = nav_text_with_version("3.04", &lines);

    assert!(parse_nav(&text).is_err());
    let store = BroadcastStore::from_nav(&text).expect("one bad record per system");
    assert_eq!(store.records().len(), 2, "G01 and E01");
    assert_eq!(store.glonass_records().len(), 1, "R01");
    let skipped: Vec<(usize, &str)> = store
        .skipped()
        .iter()
        .map(|s| (s.line, s.satellite.as_str()))
        .collect();
    assert_eq!(skipped, vec![(11, "G02"), (27, "E02"), (39, "R02")]);
    assert!(store.skipped()[0].message.contains("e field"));
}

/// A record written with the week of transmission rather than the week of `toe`,
/// e.g. `toc` Sunday 2022-06-12 00:00 (week 2214) with `toe` 0 and week 2213, has its
/// `toe` moved to week 2214, as RTKLIB `adjweek` places it within half a week of `toc`;
/// the stated week is kept and written back.
#[test]
fn toe_week_is_adjusted_to_toc_and_the_stated_week_kept() {
    use crate::spp::EphemerisSource;

    let mut lines = g01_lines();
    lines[0].replace_range(4..23, "2022 06 12 00 00 00");
    lines[3] = replace_orbit_field(&lines[3], 0, "0.000000000000e+00");
    lines[5] = replace_orbit_field(&lines[5], 2, "2.213000000000e+03");
    let recs = parse_nav(&nav_text(&lines)).expect("parse");
    let rec = recs[0];
    assert_eq!(rec.week, 2213);
    assert_eq!((rec.toe.week, rec.toe.tow_s), (2214, 0.0));
    assert_eq!((rec.toc.week, rec.toc.tow_s), (2214, 0.0));

    let store = BroadcastStore::new(recs.clone()).expect("store");
    let t = 2214.0 * SECONDS_PER_WEEK + 1_800.0 - 630_763_200.0;
    assert!(store
        .position_clock_at_j2000_s(rec.satellite_id, t)
        .is_some());

    let encoded = encode_nav(&recs).expect("encode");
    assert!(encoded.contains(" 2.213000000000e+03"));
    assert_eq!(parse_nav(&encoded).expect("reparse"), recs);
}

/// The QZSS fit flag is read as RTKLIB `decode_eph` reads it (0 two hours, 1 four)
/// and written back.
#[test]
fn qzss_fit_flag_is_read_and_restated() {
    for (flag, fit) in [
        ("0.000000000000e+00", 7_200.0),
        ("1.000000000000e+00", 14_400.0),
    ] {
        let mut lines = satellite_lines(G01_LINES, "J01");
        lines[7] = replace_orbit_field(&lines[7], 1, flag);
        let recs = parse_nav(&nav_text(&lines)).expect("parse QZSS");
        assert_eq!(recs[0].message, NavMessage::QzssLnav);
        assert_eq!(recs[0].fit_interval_s, Some(fit));
        let encoded = encode_nav(&recs).expect("encode");
        assert!(encoded.contains(&format!(" {flag}")));
        assert_eq!(parse_nav(&encoded).expect("reparse"), recs);
    }
}

/// The Galileo message is read from the data-source word by RINEX 3.05 Table A8: the
/// source bits where they name one message, else the clock bits 8/9, else no message,
/// which is used with the BGD E5b/E1 as RTKLIB's default selection uses it and kept by
/// the default store. Only the patterns the table forbids (bits 0-2 all set, bits 8 and
/// 9 both set) are departures, which the strict reader refuses.
#[test]
fn galileo_data_source_word_classification() {
    use crate::spp::EphemerisSource;

    let cases: &[(&str, NavMessage, bool)] = &[
        ("5.170000000000e+02", NavMessage::GalileoInav, false),
        ("2.580000000000e+02", NavMessage::GalileoFnav, false),
        ("5.000000000000e+00", NavMessage::GalileoInav, false),
        ("5.120000000000e+02", NavMessage::GalileoInav, false),
        ("2.560000000000e+02", NavMessage::GalileoFnav, false),
        ("5.150000000000e+02", NavMessage::GalileoInav, false),
        ("2.590000000000e+02", NavMessage::GalileoFnav, false),
        ("0.000000000000e+00", NavMessage::GalileoUnclassified, false),
        ("3.000000000000e+00", NavMessage::GalileoUnclassified, false),
        ("7.000000000000e+00", NavMessage::GalileoUnclassified, true),
        ("5.190000000000e+02", NavMessage::GalileoInav, true),
        ("7.680000000000e+02", NavMessage::GalileoUnclassified, true),
        ("7.690000000000e+02", NavMessage::GalileoInav, true),
    ];
    for &(word, message, forbidden) in cases {
        let mut lines = e01_lines();
        lines[5] = replace_orbit_field(&lines[5], 1, word);
        let text = nav_text(&lines);
        let lenient = parse_nav_lenient(&text).expect("lenient");
        assert_eq!(lenient.records.len(), 1, "{word}");
        let record = lenient.records[0];
        assert_eq!(record.message, message, "{word}");
        assert_eq!(lenient.departures.len(), usize::from(forbidden), "{word}");
        if forbidden {
            assert_eq!(
                parse_nav(&text),
                Err(NavParseError::BadField {
                    satellite: "E01".to_string(),
                    field: "data sources",
                }),
                "{word}"
            );
        } else {
            assert_eq!(parse_nav(&text).expect("strict").len(), 1, "{word}");
        }
    }

    // An unclassified record takes the BGD E5b/E1 and the default store serves it.
    let mut lines = e01_lines();
    lines[5] = replace_orbit_field(&lines[5], 1, "0.000000000000e+00");
    let text = nav_text(&lines);
    let record = parse_nav(&text).expect("parse")[0];
    assert_eq!(
        Some(record.broadcast_clock_group_delay_s()),
        record.group_delays.galileo_bgd_e5b_e1_s
    );
    let store = BroadcastStore::from_nav(&text).expect("store");
    assert_eq!(store.records().len(), 1);
    assert!(store
        .position_clock_at_j2000_s(record.satellite_id, toe_as_j2000_s(&record) + 60.0)
        .is_some());
}

/// A CNAV record whose URA_ED index predicts no accuracy (15) has no accuracy, not
/// 8192 m.
#[test]
fn cnav_no_prediction_ura_has_no_accuracy() {
    let mut lines = cnav_lines("G03");
    lines[6] = replace_orbit_field(&lines[6], 0, "1.500000000000e+01");
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &lines);
    let recs = parse_nav(&text).expect("parse");
    assert_eq!(recs[0].sv_accuracy_m, None);
    assert_eq!(recs[0].issue_of_data, None);
}

/// RINEX 4 ionosphere frames are read by system and message, and selected by
/// transmission time. A BeiDou BDGIM (`CNVX`) frame fills the BDGIM set and leaves the
/// Klobuchar set alone; of two GPS frames, a query takes the latest transmitted at or
/// before it, and `parse_iono_corrections` the latest transmitted.
#[test]
fn ionosphere_frames_are_read_by_message_and_selected_by_time() {
    let frame = |sv: &str, token: &str, epoch: &str, values: &[f64]| {
        let mut text = format!("> ION {sv} {token}\n    {epoch}");
        for value in values.iter().take(3) {
            text.push_str(&d19_12(*value));
        }
        text.push('\n');
        for chunk in values[3.min(values.len())..].chunks(4) {
            text.push_str("    ");
            for value in chunk {
                text.push_str(&d19_12(*value));
            }
            text.push('\n');
        }
        text
    };
    let klobuchar = |a0: f64| [a0, 0.0, 0.0, 0.0, 9.0e4, 0.0, 0.0, 0.0, 0.0];
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str(&frame(
        "C08",
        "D1D2",
        "2022 06 08 08 00 00",
        &klobuchar(2.0e-8),
    ));
    text.push_str(&frame(
        "C19",
        "CNVX",
        "2022 06 08 08 00 00",
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
    ));
    text.push_str(&frame(
        "G29",
        "LNAV",
        "2022 06 08 08 00 00",
        &klobuchar(1.0e-8),
    ));
    text.push_str(&frame(
        "G30",
        "LNAV",
        "2022 06 08 10 00 00",
        &klobuchar(3.0e-8),
    ));
    text.push_str(&frame(
        "C08",
        "D1D2",
        "2022 06 08 09 00 00",
        &klobuchar(4.0e-8),
    ));

    let iono = parse_iono_corrections(&text).expect("parse ION frames");
    assert_eq!(iono.beidou.expect("D1D2 Klobuchar").alpha[0], 4.0e-8);
    assert_eq!(
        iono.beidou_bdgim,
        Some([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    );

    let store = BroadcastStore::from_nav(&text).expect("store");
    let at = |h: i32, m: i32| crate::astro::time::civil::j2000_seconds(2022, 6, 8, h, m, 0.0);
    let gps_a0 = |t: f64| store.iono_corrections_at(t).gps.expect("GPS set").alpha[0];
    assert_eq!(gps_a0(at(9, 0)), 1.0e-8);
    assert_eq!(gps_a0(at(10, 0)), 3.0e-8);
    assert_eq!(gps_a0(at(11, 0)), 3.0e-8);
    // Before any GPS frame is transmitted, and with no GPS set in the header, there is
    // no GPS set.
    assert_eq!(store.iono_corrections_at(at(7, 0)).gps, None);
    // A solve takes the BeiDou set in effect at reception, in GPS time.
    let solve_set = |store: &BroadcastStore, t: f64| {
        use crate::spp::EphemerisSource;
        let set = store.beidou_klobuchar_at_gpst_j2000_s(t);
        let listed = store.iono_corrections_at(t).beidou;
        assert_eq!(
            set.map(|set| (set.alpha, set.beta)),
            listed.map(|set| (set.alpha, set.beta))
        );
        set.map(|set| set.alpha[0])
    };
    assert_eq!(solve_set(&store, at(8, 0) + 13.0), None);
    assert_eq!(solve_set(&store, at(8, 0) + 14.0), Some(2.0e-8));
    assert_eq!(solve_set(&store, at(9, 0) + 13.0), Some(2.0e-8));
    assert_eq!(solve_set(&store, at(9, 0) + 14.0), Some(4.0e-8));
    assert_eq!(solve_set(&store, at(23, 0)), Some(4.0e-8));
    // The whole-file reading is the latest transmitted, whichever reader takes it.
    assert_eq!(iono.gps.expect("GPS").alpha[0], 3.0e-8);
    // BDT is GPS time less 14 s: the BeiDou frame at 08:00:00 BDT is 08:00:14 GPST.
    let file = parse_nav_file(&text).expect("file");
    let bds = file
        .ionosphere_frames()
        .find(|f| f.satellite_id.system == GnssSystem::BeiDou)
        .expect("BeiDou frame");
    assert_eq!(bds.transmission_gpst_j2000_s(), at(8, 0) + 14.0);
    assert_eq!(store.iono_corrections().gps.expect("GPS").alpha[0], 3.0e-8);
}

/// QZSS sets go by their area: the region code of RINEX 4.01, where a blank is the wide
/// area, and the subtype of the frame marker of RINEX 4.02, which the writer keeps. A
/// frame of 4.02 without a subtype states no area and replaces no set.
#[test]
fn qzss_ionosphere_sets_go_by_their_area() {
    use crate::spp::EphemerisSource;

    let frame = |marker: &str, hour: u32, a0: f64, region: Option<f64>| {
        let row = |values: &[f64]| {
            let fields: String = values.iter().map(|&value| d19_12(value)).collect();
            format!("    {fields}\n")
        };
        let last: Vec<f64> = std::iter::once(0.0).chain(region).collect();
        format!(
            "> ION {marker}\n    2022 06 08 {hour:02} 00 00{}{}{}\n{}{}",
            d19_12(a0),
            d19_12(0.0),
            d19_12(0.0),
            row(&[0.0, 9.0e4, 0.0, 0.0]),
            row(&last),
        )
    };
    let by_code = [
        frame("J02 CNVX", 8, 1.0e-8, Some(0.0)),
        frame("J02 CNVX", 8, 2.0e-8, Some(1.0)),
        frame("J03 LNAV", 9, 3.0e-8, None),
        frame("J03 LNAV", 10, 4.0e-8, Some(7.0)),
    ];
    let by_subtype = [
        frame("J02 CNVX WIDE", 8, 1.0e-8, None),
        frame("J02 CNVX JAPN", 8, 2.0e-8, None),
        frame("J 3 LNAV", 9, 3.0e-8, None),
        frame("J03 CNVX", 10, 4.0e-8, None),
        frame("I02 LNAV", 9, 5.0e-8, None),
    ];
    let header_4_02 = V4_NAV_HEADER.replace("4.00", "4.02");
    let at = |h: i32| crate::astro::time::civil::j2000_seconds(2022, 6, 8, h, 30, 0.0);
    let a0 = |set: Option<crate::spp::KlobucharCoeffs>| set.map(|set| set.alpha[0]);
    for (header, frames, wide_at_last) in [
        (V4_NAV_HEADER, by_code.concat(), 3.0e-8),
        (&header_4_02, by_subtype.concat(), 1.0e-8),
    ] {
        let text = format!("{header}{frames}");
        let mut file = parse_nav_file(&text).expect("read");
        assert_eq!(encode_nav_file(&file).expect("encode"), text);
        // Written from the values, without the text of the entries.
        for entry in &mut file.entries {
            assert!(matches!(entry.item, NavItem::Ionosphere(_)));
            *entry = NavEntry::new(entry.item.clone());
        }
        let rewritten = encode_nav_file(&file).expect("encode");
        for text in [&text, &rewritten] {
            let store = BroadcastStore::from_nav(text).expect("store");
            let sets = |h: i32| store.broadcast_ionosphere_at_gpst_j2000_s(at(h));
            assert_eq!(a0(sets(7).qzss_wide_area), None);
            assert_eq!(a0(sets(8).qzss_wide_area), Some(1.0e-8));
            assert_eq!(a0(sets(8).qzss_japan_area), Some(2.0e-8));
            assert_eq!(a0(sets(23).qzss_wide_area), Some(wide_at_last));
            assert_eq!(a0(sets(23).qzss_japan_area), Some(2.0e-8));
            assert_eq!(a0(sets(23).gps), None);
        }
    }
    let navic = format!("{V4_NAV_HEADER}{}", frame("I02 LNAV", 9, 5.0e-8, None));
    let store = BroadcastStore::from_nav(&navic).expect("store");
    let sets = store.broadcast_ionosphere_at_gpst_j2000_s(at(9));
    assert_eq!(a0(sets.navic), Some(5.0e-8));
}

/// The ionosphere frames of NavIC L1 (RINEX 4.02, tables A38 and A39) and markers that
/// state the system alone are read, and written from their values as they were.
#[test]
fn navic_l1_ionosphere_frames_and_markers_without_a_number_are_read_and_written() {
    use crate::frame::Wgs84Geodetic;
    use crate::spp::EphemerisSource;

    let row = |values: &[f64]| {
        let fields: String = values.iter().map(|&value| d19_12(value)).collect();
        format!("    {fields}\n")
    };
    let klobuchar = |marker: &str, hour: u32, a0: f64| {
        format!(
            "> ION {marker}\n    2025 09 01 {hour:02} 00 00{}\n{}{}{}",
            d19_12(2.0),
            row(&[a0, 1.0e-8, -6.0e-8, -1.0e-7]),
            row(&[9.0e4, 1.0e5, -7.0e4, -5.0e5]),
            row(&[60.0, 100.0, 0.0, 40.0]),
        )
    };
    let regions = [
        [12.0, 0.5, 0.01, 1.0],
        [13.0, 0.6, 0.02, 0.0],
        [14.0, 0.7, 0.03, 1.0],
    ];
    let areas = [
        [30.0, 90.0, -80.0, 0.0],
        [30.0, 90.0, 0.0, 40.0],
        [90.0, 130.0, -80.0, 40.0],
    ];
    let nequick = |marker: &str| {
        let mut text = format!("> ION {marker}\n    2025 09 01 08 00 00{}\n", d19_12(3.0));
        for (region, area) in regions.iter().zip(&areas) {
            text.push_str(&row(region));
            text.push_str(&row(area));
        }
        text
    };
    let gps = format!(
        "> ION G   LNAV\n    2025 09 01 08 00 00{}{}{}\n{}{}",
        d19_12(1.0e-8),
        d19_12(0.0),
        d19_12(0.0),
        row(&[0.0, 9.0e4, 0.0, 0.0]),
        row(&[0.0]),
    );
    let text = format!(
        "{V4_NAV_HEADER}{}{}{}{}{gps}",
        klobuchar("I   L1NV KLOB", 8, 2.0e-8),
        klobuchar("I10 L1NV KLOB", 9, 3.0e-8),
        nequick("I   L1NV NEQN"),
        nequick("I10 L1NV NEQN"),
    )
    .replacen("4.00", "4.02", 1);
    let mut file = parse_nav_file(&text).expect("read");
    assert_eq!(encode_nav_file(&file).expect("encode"), text);
    assert!(file.departures().is_empty());

    let frames: Vec<_> = file.ionosphere_frames().cloned().collect();
    let i10 = GnssSatelliteId::new(GnssSystem::Navic, 10).unwrap();
    let satellites: Vec<_> = frames.iter().map(IonosphereFrame::satellite).collect();
    assert_eq!(satellites, [None, Some(i10), None]);
    assert_eq!(frames[0].satellite_id.system, GnssSystem::Navic);
    assert_eq!(frames[2].satellite_id.system, GnssSystem::Gps);
    assert_eq!(
        frames[0].model,
        IonosphereModel::Klobuchar {
            coefficients: KlobucharAlphaBeta {
                alpha: [2.0e-8, 1.0e-8, -6.0e-8, -1.0e-7],
                beta: [9.0e4, 1.0e5, -7.0e4, -5.0e5],
            },
            region_code: None,
        }
    );
    assert_eq!(frames[0].issue_of_data(), Some(2.0));
    let area = frames[0].area().expect("an area");
    assert_eq!(area.longitude_deg, [60.0, 100.0]);
    assert_eq!(area.latitude_deg, [0.0, 40.0]);
    assert_eq!((frames[2].issue_of_data(), frames[2].area()), (None, None));

    let read: Vec<_> = file
        .entries
        .iter()
        .filter_map(|entry| entry.navic_nequick().expect("readable"))
        .collect();
    assert_eq!(read.len(), 2);
    assert_eq!((read[0].satellite, read[1].satellite), (None, Some(i10)));
    assert_eq!(read[0].issue_of_data, Some(3.0));
    for (region, (values, area)) in read[0].regions.iter().zip(regions.iter().zip(&areas)) {
        assert_eq!(region.coefficients, values[..3]);
        assert_eq!(region.disturbance_flag, Some(values[3]));
        assert_eq!(region.longitude_deg, area[..2]);
        assert_eq!(region.modip_deg, area[2..]);
    }

    // Written from the values, without the text of the entries.
    for entry in &mut file.entries {
        *entry = match entry.navic_nequick().unwrap() {
            Some(frame) => NavEntry::from_navic_nequick(&frame).unwrap(),
            None => NavEntry::new(entry.item.clone()),
        };
    }
    assert_eq!(encode_nav_file(&file).expect("encode"), text);
    file.header.version = NavVersion::new(3, 5);
    assert!(encode_nav_file(&file).is_err());
    let foreign = NavicNequick {
        satellite: Some(GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()),
        ..read[0].clone()
    };
    assert!(NavEntry::from_navic_nequick(&foreign).is_err());

    // A solve gets the Klobuchar set with its area; the sets without an area leave it out.
    let store = BroadcastStore::from_nav(&text).expect("store");
    let at = |h: i32| crate::astro::time::civil::j2000_seconds(2025, 9, 1, h, 30, 0.0);
    let set = |h: i32| store.broadcast_ionosphere_at_gpst_j2000_s(at(h)).navic_l1;
    assert_eq!(set(7), None);
    assert_eq!(set(8).unwrap().coefficients.alpha[0], 2.0e-8);
    assert_eq!(set(9).unwrap().coefficients.alpha[0], 3.0e-8);
    let place =
        |lat: f64, lon: f64| Wgs84Geodetic::new(lat.to_radians(), lon.to_radians(), 0.0).unwrap();
    let area = set(9).unwrap().area;
    assert!(area.contains(place(13.0, 77.6)) && !area.contains(place(50.0, 77.6)));
    assert_eq!(store.iono_corrections_at(at(9)).navic, None);
    let listed = parse_iono_corrections(&text).expect("coefficients");
    assert_eq!((listed.navic, listed.gps.unwrap().alpha[0]), (None, 1.0e-8));
}

/// STO and EOP markers that state the system alone (RINEX 4.02, 5.4.1 and table A41) are
/// read, and written from their values as they were.
#[test]
fn time_offset_and_earth_orientation_markers_without_a_number_are_read_and_written() {
    let sto = |marker: &str, code: &str, utc: &str, a0: f64| {
        format!(
            "> STO {marker}\n    2020 09 15 00 00 00 {code:<18} {:<18} {utc:<18}\n    {}{}{}{}\n",
            "",
            d19_12(173_500.0),
            d19_12(a0),
            d19_12(0.0),
            d19_12(0.0)
        )
    };
    let eop = |marker: &str| {
        let row = |values: [f64; 3]| values.map(d19_12).concat();
        format!(
            "> EOP {marker}\n    2020 09 15 01 00 00{}\n{:23}{}\n    {}{}\n",
            row([0.2, -6.0e-4, 0.0]),
            "",
            row([0.3, -9.0e-4, 0.0]),
            d19_12(172_986.0),
            row([-0.17, 5.0e-4, 0.0])
        )
    };
    let text = format!(
        "{V4_NAV_HEADER}{}{}{}{}{}",
        sto("R   FDMA", "GLUT", "UTC(SU)", -8.0e-8),
        sto("E   IFNV", "GAUT", "UTCGAL", -1.862645149231e-9),
        sto("G24 CNVX", "GPUT", "UTC(USNO)", 9.0e-10),
        eop("J   CNVX"),
        eop("J01 CNVX"),
    );
    let mut file = parse_nav_file(&text).expect("read");
    assert_eq!(encode_nav_file(&file).expect("encode"), text);
    assert!(file.departures().is_empty());
    let lenient = parse_nav_lenient(&text).expect("lenient parse");
    assert!(lenient.skipped.is_empty());
    let listed: Vec<_> = lenient.other.iter().map(|b| b.satellite.as_str()).collect();
    assert_eq!(listed, ["R", "E", "G24", "J", "J01"]);

    let stated: Vec<_> = file
        .entries
        .iter()
        .map(|entry| match &entry.item {
            NavItem::SystemTimeOffset(frame) => (frame.satellite_id.system, frame.satellite()),
            NavItem::EarthOrientation(frame) => (frame.satellite_id.system, frame.satellite()),
            other => panic!("{other:?}"),
        })
        .collect();
    let id = |system, prn| Some(GnssSatelliteId::new(system, prn).unwrap());
    assert_eq!(
        stated,
        [
            (GnssSystem::Glonass, None),
            (GnssSystem::Galileo, None),
            (GnssSystem::Gps, id(GnssSystem::Gps, 24)),
            (GnssSystem::Qzss, None),
            (GnssSystem::Qzss, id(GnssSystem::Qzss, 1)),
        ]
    );
    let NavItem::SystemTimeOffset(frame) = &file.entries[0].item else {
        panic!("a time offset");
    };
    assert_eq!((frame.offset_code.as_str(), frame.a0_s), ("GLUT", -8.0e-8));
    assert_eq!(frame.message_token, "FDMA");

    // Written from the values, without the text of the entries.
    for entry in &mut file.entries {
        *entry = NavEntry::new(entry.item.clone());
    }
    assert_eq!(encode_nav_file(&file).expect("encode"), text);

    // A letter of no system, and an ephemeris without a number, are malformed as before.
    for marker in ["STO X   FDMA", "EOP X   CNVX", "EPH R   FDMA"] {
        let bad = format!("{V4_NAV_HEADER}> {marker}\n    2020 09 15 00 00 00 GLUT\n");
        let entry = parse_nav_file(&bad).expect("read").entries.remove(0);
        assert!(
            matches!(
                &entry.item,
                NavItem::Undecoded(block) if matches!(block.reason, UndecodedReason::Malformed(_))
            ),
            "{marker}: {entry:?}"
        );
    }
}

/// The setter of the coefficient rows gives the header that a file with these rows reads
/// as, and the writer writes every row.
#[test]
fn ionosphere_rows_of_a_header_are_set_with_the_sets_they_form() {
    let row = |label: &str, values: [Option<f64>; 4]| HeaderIonoRow {
        label: label.to_string(),
        values,
        time_mark: None,
        satellite: None,
    };
    let four = |a: f64| [Some(a), Some(1.0e-8), Some(-6.0e-8), Some(0.0)];
    let marked = HeaderIonoRow {
        time_mark: Some('B'),
        satellite: Some("G07".to_string()),
        ..row("GPSA", four(2.0e-8))
    };
    let rows = vec![
        row("GPSA", four(1.0e-8)),
        row("GPSB", four(9.0e4)),
        marked.clone(),
        row("GAL", [Some(50.0), Some(0.5), Some(0.01), None]),
        row("QZSA", four(3.0e-8)),
        row("XXXX", [None; 4]),
    ];
    for version in [NavVersion::new(3, 4), NavVersion::new(4, 2)] {
        let mut header = NavHeader::new(version);
        header.set_iono_rows(rows.clone()).expect("rows");
        assert_eq!(header.iono_rows, rows);
        let gps = header.iono.gps.expect("a GPS set");
        assert_eq!((gps.alpha[0], gps.beta[0]), (2.0e-8, 9.0e4));
        assert_eq!(header.iono.galileo.expect("a Galileo set").ai0, 50.0);
        assert_eq!(header.iono.galileo_disturbance_flags, None);
        assert_eq!(header.iono.qzss, None);

        let mut file = parse_nav_file(&encode_nav(&[]).expect("encode")).expect("read");
        file.header = header.clone();
        let read = parse_nav_file(&encode_nav_file(&file).expect("encode")).expect("read");
        assert_eq!(read.header.iono_rows, rows);
        assert_eq!(read.header.iono, header.iono);

        // A header that was read is written with the new rows, not with its text.
        let mut edited = read;
        edited.header.set_iono_rows(rows[..2].to_vec()).unwrap();
        let read = parse_nav_file(&encode_nav_file(&edited).expect("encode")).expect("read");
        assert_eq!(read.header.iono_rows, rows[..2]);
        assert_eq!(read.header.iono.gps.unwrap().alpha[0], 1.0e-8);
        edited.header.set_iono_rows(Vec::new()).unwrap();
        assert_eq!(edited.header.iono, IonoCorrections::default());
    }

    let mut header = NavHeader::new(NavVersion::new(3, 4));
    header.set_iono_rows(rows.clone()).expect("rows");
    let before = header.clone();
    let with = |edit: &dyn Fn(&mut HeaderIonoRow)| {
        let mut row = marked.clone();
        edit(&mut row);
        row
    };
    for (bad, reason) in [
        (with(&|row| row.values[3] = None), "lacks"),
        (row("GAL", [Some(50.0), Some(0.5), None, None]), "lacks"),
        (with(&|row| row.values[0] = Some(f64::NAN)), "does not fit"),
        (with(&|row| row.label = "GPSAB".to_string()), "does not fit"),
        (with(&|row| row.label = String::new()), "does not fit"),
        (with(&|row| row.time_mark = Some(' ')), "does not fit"),
        (
            with(&|row| row.satellite = Some("G007".to_string())),
            "does not fit",
        ),
    ] {
        let error = header
            .set_iono_rows(vec![rows[1].clone(), bad])
            .expect_err("a bad row")
            .to_string();
        assert!(error.contains("row 2") && error.contains(reason), "{error}");
        assert_eq!(header, before);
    }
}

/// A NavIC L1 frame without its subtype is kept as text, and one that lacks a value is
/// reported.
#[test]
fn navic_l1_ionosphere_frames_that_cannot_be_read_are_told_apart() {
    let row = |count: usize| format!("    {}\n", d19_12(1.0).repeat(count));
    let first = format!("    2025 09 01 08 00 00{}\n", d19_12(2.0));
    let entry = |marker: &str, rows: &[usize]| {
        let body: String = rows.iter().map(|&count| row(count)).collect();
        let text = format!("{V4_NAV_HEADER}> ION {marker}\n{first}{body}");
        parse_nav_file(&text).expect("read").entries.remove(0)
    };
    let undecoded = |entry: &NavEntry| match &entry.item {
        NavItem::Undecoded(block) => block.reason.clone(),
        other => panic!("{other:?}"),
    };
    let unknown = entry("I   L1NV", &[4, 4, 4]);
    assert_eq!(undecoded(&unknown), UndecodedReason::NotDecoded);
    assert_eq!(unknown.navic_nequick(), Ok(None));
    let short = entry("I   L1NV KLOB", &[4, 3, 4]);
    assert!(matches!(undecoded(&short), UndecodedReason::Malformed(_)));
    // A blank limit leaves the set without an area, which no solve then takes.
    let NavItem::Ionosphere(frame) = entry("I   L1NV KLOB", &[4, 4, 3]).item else {
        panic!("an ionosphere frame");
    };
    assert_eq!(frame.area(), None);
    for rows in [&[4, 4, 4, 4, 4][..], &[4, 4, 4, 4, 4, 3][..]] {
        assert!(entry("I   L1NV NEQN", rows).navic_nequick().is_err());
    }
    // The other frames state a satellite.
    let text = format!("{V4_NAV_HEADER}> ION X   L1NV KLOB\n{first}");
    let other = parse_nav_file(&text).expect("read").entries.remove(0);
    assert!(matches!(undecoded(&other), UndecodedReason::Malformed(_)));
}

/// Eight zeros in a header or a frame are a Klobuchar set the file does not have: the
/// next older set counts, in the readers, the assembly and the lookup of a solve.
#[test]
fn a_klobuchar_set_of_zeros_counts_as_not_transmitted() {
    use crate::positioning::RinexSppAssemblySource;
    use crate::spp::EphemerisSource;

    let frame = |sv: &str, token: &str, hour: u32, a0: f64, b0: f64| {
        let row = |values: &[f64]| {
            let fields: String = values.iter().map(|&value| d19_12(value)).collect();
            format!("    {fields}\n")
        };
        format!(
            "> ION {sv} {token}\n    2022 06 08 {hour:02} 00 00{}{}{}\n{}{}",
            d19_12(a0),
            d19_12(0.0),
            d19_12(0.0),
            row(&[0.0, b0, 0.0, 0.0]),
            row(&[0.0; 2]),
        )
    };
    let row = |label: &str, first: f64| {
        let values = format!("{label}   {first:.4e}  0.0000e+00  0.0000e+00  0.0000e+00");
        format!("{values:<60}IONOSPHERIC CORR\n")
    };
    let end = V4_NAV_HEADER.find("END OF HEADER").expect("header");
    let end = V4_NAV_HEADER[..end].rfind('\n').expect("header line") + 1;
    let store = |header: Option<(f64, f64)>, frames: bool| {
        let mut text = V4_NAV_HEADER[..end].to_owned();
        if let Some((a0, b0)) = header {
            for (alpha, beta) in [("GPSA", "GPSB"), ("BDSA", "BDSB")] {
                text.push_str(&row(alpha, a0));
                text.push_str(&row(beta, b0));
            }
        }
        text.push_str(&V4_NAV_HEADER[end..]);
        if frames {
            for (sv, token) in [("C08", "D1D2"), ("G29", "LNAV")] {
                text.push_str(&frame(sv, token, 8, 0.0, 0.0));
                text.push_str(&frame(sv, token, 9, 2.0e-8, 9.0e4));
                text.push_str(&frame(sv, token, 10, 0.0, 0.0));
            }
        }
        (
            BroadcastStore::from_nav(&text).expect("store"),
            parse_iono_corrections(&text).expect("coefficients"),
        )
    };
    let at = |h: i32| crate::astro::time::civil::j2000_seconds(2022, 6, 8, h, 30, 0.0);
    let a0 = |set: Option<KlobucharAlphaBeta>| set.map(|set| set.alpha[0]);
    let check = |store: &BroadcastStore, t: f64, expected: Option<f64>| {
        let listed = store.iono_corrections_at(t);
        assert_eq!(a0(listed.gps), expected);
        assert_eq!(a0(listed.beidou), expected);
        let solve = store.beidou_klobuchar_at_gpst_j2000_s(t);
        assert_eq!(solve.map(|set| set.alpha[0]), expected);
        let mut assembled = store.rinex_spp_broadcast_corrections();
        store.rinex_spp_ionosphere_at(t, &mut assembled);
        let beidou = assembled.beidou_klobuchar;
        assert_eq!(beidou.map(|set| set.alpha[0]), expected);
        assert_eq!(assembled.klobuchar.alpha[0], expected.unwrap_or(0.0));
    };
    for (header, header_a0) in [
        (None, None),
        (Some((0.0, 0.0)), None),
        (Some((1.0e-8, 8.0e4)), Some(1.0e-8)),
    ] {
        let (plain, read) = store(header, false);
        check(&plain, at(8), header_a0);
        assert_eq!(a0(read.beidou), header_a0);
        assert_eq!(a0(read.gps), header_a0);
        let (framed, read) = store(header, true);
        check(&framed, at(7), header_a0);
        check(&framed, at(8), header_a0);
        check(&framed, at(9), Some(2.0e-8));
        check(&framed, at(11), Some(2.0e-8));
        assert_eq!(a0(read.beidou), Some(2.0e-8));
        assert_eq!(framed.iono_corrections(), read);
    }
}

/// A RINEX 3 NavIC LNAV record: the GPS layout, IODEC, the IRN week (the GPS week),
/// TGD; evaluated with the GPS constants as RTKLIB `eph2pos` evaluates it.
#[test]
fn navic_lnav_records_are_read_and_evaluated() {
    use crate::spp::EphemerisSource;

    let lines = satellite_lines(G01_LINES, "I05");
    let recs = parse_nav(&nav_text(&lines)).expect("parse NavIC");
    let rec = recs[0];
    assert_eq!(rec.message, NavMessage::NavicLnav);
    assert_eq!(rec.time_scale(), TimeScale::Gpst);
    assert_eq!(
        rec.constants(),
        crate::broadcast::ConstellationConstants::GPS
    );
    // The L5 user's TGD term, (f_S / f_L5)² TGD (IRNSS SPS ICD 1.1 section 6.2.1.5,
    // RTKLIB `prange`).
    let ratio: f64 = 2.492028e9 / 1.17645e9;
    assert_eq!(
        rec.broadcast_clock_group_delay_s().to_bits(),
        (ratio * ratio * 5.122274160385e-09).to_bits()
    );
    assert_eq!(rec.fit_interval_s, None);

    let store = BroadcastStore::from_nav(&nav_text(&lines)).expect("store");
    let t = toe_as_j2000_s(&rec) + 60.0;
    let (position, clock) = store
        .position_clock_at_j2000_s(rec.satellite_id, t)
        .expect("NavIC state");
    let expected = satellite_state(
        &rec.elements,
        &rec.clock,
        &rec.constants(),
        rec.elements.toe_sow + 60.0,
        0.0,
        false,
    )
    .expect("state");
    assert_eq!(
        position.map(f64::to_bits),
        expected
            .orbit
            .position()
            .expect("position")
            .as_array()
            .map(f64::to_bits)
    );
    assert_eq!(clock.to_bits(), expected.clock.dt_clock_total_s.to_bits());
    let encoded = encode_nav(&recs).expect("encode");
    assert_eq!(parse_nav(&encoded).expect("reparse"), recs);
}

const S20_LINES: &[&str] = &[
    "S20 2020 06 25 00 01 36 1.117587089539e-08 0.000000000000e+00 3.456960000000e+05",
    "     4.063093080000e+04 1.200000000000e-03 1.000000000000e-07 0.000000000000e+00",
    "    -1.126480640000e+04-2.400000000000e-03 0.000000000000e+00 4.000000000000e+00",
    "     2.000000000000e+01 1.000000000000e-04 0.000000000000e+00 2.200000000000e+01",
];

/// An SBAS record is read (`aGf0`, `aGf1`, transmission time, position, velocity
/// and acceleration in km, health, accuracy code, IODN) and evaluated as RTKLIB
/// `seph2pos` evaluates it, within `MAXDTOE_SBS` = 360 s.
#[test]
fn sbas_records_are_read_and_evaluated_as_seph2pos() {
    use crate::spp::EphemerisSource;

    let lines: Vec<String> = S20_LINES.iter().map(ToString::to_string).collect();
    let text = nav_text(&lines);
    let recs = parse_sbas(&text).expect("parse SBAS");
    assert_eq!(recs.len(), 1);
    let rec = recs[0];
    assert_eq!(rec.satellite_id.to_string(), "S20");
    assert_eq!(rec.af0_s, 1.117587089539e-08);
    assert_eq!(rec.message_frame_time_s, Some(345_696.0));
    assert_eq!(
        rec.pos_m,
        [
            4.063093080000e+04 * 1000.0,
            -1.126480640000e+04 * 1000.0,
            2.0e+01 * 1000.0
        ]
    );
    assert_eq!(
        rec.vel_m_s,
        [1.2e-03 * 1000.0, -2.4e-03 * 1000.0, 1.0e-04 * 1000.0]
    );
    assert_eq!(rec.acc_m_s2, [1.0e-07 * 1000.0, 0.0, 0.0]);
    assert_eq!(rec.ura_m, Some(4.0));
    assert_eq!(rec.iodn, Some(22.0));

    let store = BroadcastStore::from_nav(&text).expect("store");
    let t0 = rec.t0_j2000_s();
    let t = t0 + 120.0;
    let (position, clock) = store
        .position_clock_at_j2000_s(rec.satellite_id, t)
        .expect("SBAS state");
    let dt = 120.0;
    for axis in 0..3 {
        let expected =
            rec.pos_m[axis] + rec.vel_m_s[axis] * dt + rec.acc_m_s2[axis] * dt * dt / 2.0;
        assert_eq!(position[axis].to_bits(), expected.to_bits());
    }
    assert_eq!(clock.to_bits(), (rec.af0_s + rec.af1_s_s * dt).to_bits());
    assert!(store
        .position_clock_at_j2000_s(rec.satellite_id, t0 + 360.0)
        .is_some());
    assert!(store
        .position_clock_at_j2000_s(rec.satellite_id, t0 + 360.001)
        .is_none());
    assert_eq!(parse_nav(&text).expect("no Keplerian records").len(), 0);
}

/// A GLONASS epoch is placed on the GPS timeline with the leap-second table at that
/// UTC instant, as RTKLIB `utc2gpst` places it: a file without `LEAP SECONDS` still
/// serves positions, and a record at 2017-01-01 00:15 UTC maps with 18 s whatever the
/// header states.
#[test]
fn glonass_epochs_use_the_leap_second_table() {
    use crate::spp::EphemerisSource;

    let mut lines = r01_glonass_lines();
    lines[0].replace_range(4..23, "2017 01 01 00 15 00");
    let no_leap = glonass_text(&lines);
    let with_17 = format!(
        "{}{}{}{}",
        header_record(
            "     3.04           NAVIGATION DATA     M",
            "RINEX VERSION / TYPE"
        ),
        header_record("    17", "LEAP SECONDS"),
        header_record("", "END OF HEADER"),
        lines.iter().map(|l| format!("{l}\n")).collect::<String>()
    );
    for text in [no_leap, with_17] {
        let store = BroadcastStore::from_nav(&text).expect("store");
        let rec = store.glonass_records()[0];
        let utc = crate::astro::time::civil::j2000_seconds(2017, 1, 1, 0, 15, 0.0);
        assert_eq!(rec.toe_utc_j2000_s, utc);
        assert_eq!(rec.toe_gpst_j2000_s(), utc + 18.0);
        let (position, _) = store
            .position_clock_at_j2000_s(rec.satellite_id, utc + 18.0)
            .expect("GLONASS state at its reference epoch");
        assert_eq!(position, rec.pos_m);
    }
}

/// GLONASS records serve queries within RTKLIB `MAXDTOE_GLO` = 1800 s of their
/// reference epoch, and of two records equidistant from a query the later candidate is
/// selected (`selgeph`: `t<=tmin`).
#[test]
fn glonass_selection_is_rtklib_selgeph() {
    use crate::spp::EphemerisSource;

    let text = glonass_fixture_text();
    let store = BroadcastStore::from_nav(&text).expect("store");
    let first = store.glonass_records()[0];
    let second = store.glonass_records()[1];
    assert_eq!(first.satellite_id, second.satellite_id);
    assert_eq!(second.toe_utc_j2000_s - first.toe_utc_j2000_s, 1_800.0);

    let sat = first.satellite_id;
    let toe = first.toe_gpst_j2000_s();
    assert!(store
        .position_clock_at_j2000_s(sat, toe - 1_799.0)
        .is_some());
    assert!(store
        .position_clock_at_j2000_s(sat, toe - 1_800.0)
        .is_some());
    assert!(store
        .position_clock_at_j2000_s(sat, toe - 1_801.0)
        .is_none());

    // Midway between the two: the later record is selected.
    let (position, clock) = store
        .position_clock_at_j2000_s(sat, toe + 900.0)
        .expect("midway state");
    let state0 = [
        second.pos_m[0],
        second.pos_m[1],
        second.pos_m[2],
        second.vel_m_s[0],
        second.vel_m_s[1],
        second.vel_m_s[2],
    ];
    let expected = crate::glonass::propagate(state0, second.acc_m_s2, -900.0).expect("propagate");
    assert_eq!(position, [expected[0], expected[1], expected[2]]);
    assert_eq!(clock, second.clk_bias + second.gamma_n * -900.0);
}

/// `GlonassRecord::clock_bias_s` is RTKLIB `geph2clk` at the time from the record's
/// reference epoch in GPS time: `t = ts - (-taun + gamn*t)` twice from `ts`, then
/// `-taun + gamn*t`, bit for bit.
#[test]
fn glonass_clock_bias_is_rtklib_geph2clk() {
    let recs = parse_glonass(&glonass_text(&r01_glonass_lines())).expect("parse GLONASS");
    let rec = GlonassRecord {
        clk_bias: -1.0e-3,
        gamma_n: -2.7e-12,
        ..recs[0]
    };
    for tk in [-1800.0_f64, -0.5, 0.0, 900.0] {
        let t_sv = rec.toe_gpst_j2000_s() + tk;
        let ts = t_sv - rec.toe_gpst_j2000_s();
        let mut t = ts;
        for _ in 0..2 {
            t = ts - (rec.clk_bias + rec.gamma_n * t);
        }
        let expected = rec.clk_bias + rec.gamma_n * t;
        assert_eq!(
            rec.clock_bias_s(t_sv).to_bits(),
            expected.to_bits(),
            "tk {tk}"
        );
    }
}

/// The RINEX 3.05 fourth orbit line is read; its health flags count toward health as
/// RINEX 3.05 Table A10 defines them, and a stated `ΔτN`
/// becomes the single-frequency group delay `-ΔτN / (γ - 1)` the SPP model applies, as
/// RTKLIB `prange` applies it to a G1 pseudorange. The frame time and age are kept.
#[test]
fn glonass_fourth_orbit_line_health_and_group_delay() {
    use crate::spp::EphemerisSource;
    let fourth = |status: &str, dtaun: &str, urai: &str, flags: &str| {
        format!("    {status:>19}{dtaun:>19}{urai:>19}{flags:>19}")
    };
    let mut lines = r01_glonass_lines();
    lines.push(fourth(
        "1.830000000000e+02",
        "-2.793967723846e-09",
        "3.000000000000e+00",
        "0.000000000000e+00",
    ));
    let healthy = nav_text(&lines);
    let recs = parse_glonass(&healthy).expect("parse 3.05 GLONASS");
    let rec = recs[0];
    assert_eq!(rec.message_frame_time_s, Some(342_000.0));
    assert_eq!(rec.age_days, Some(0.0));
    assert_eq!(rec.status_flags_word(), Some(183));
    assert_eq!(rec.urai, Some(3.0));
    assert!(rec.is_healthy());
    let ratio: f64 = 1.602e9 / 1.246e9;
    let gamma = ratio * ratio;
    let expected_delay = -(-2.793967723846e-09) / (gamma - 1.0);
    assert_eq!(
        rec.single_frequency_group_delay_s().map(f64::to_bits),
        Some(expected_delay.to_bits())
    );
    let store = BroadcastStore::from_nav(&healthy).expect("store");
    let t = rec.toe_gpst_j2000_s();
    assert_eq!(
        store.single_frequency_group_delay_s(rec.satellite_id, t),
        Some(expected_delay)
    );
    assert_eq!(
        store
            .position_clock_group_delay_at_j2000_s(rec.satellite_id, t)
            .and_then(|(_, _, delay)| delay),
        Some(expected_delay)
    );
    // The unknown-delay value reads as no delay.
    let mut lines = r01_glonass_lines();
    lines.push(fourth("", ".999999999999e+09", "1.500000000000e+01", ""));
    let unknown = parse_glonass(&nav_text(&lines)).expect("parse")[0];
    assert_eq!(unknown.l1_l2_group_delay_s(), None);
    assert_eq!(unknown.single_frequency_group_delay_s(), None);

    // Health by RINEX 3.05 Table A10: `Bn` MSB; almanac health `C` (bit 0) only where
    // `AC` (bit 1) is set; `l(3)` (bit 2) only for a GLONASS-M/K record (status bits 7-8
    // `01`, as 183 states) or where the status flags are not stated.
    let health = |status: &str, flags: &str| {
        let mut lines = r01_glonass_lines();
        lines.push(fourth(
            status,
            "0.000000000000e+00",
            "3.000000000000e+00",
            flags,
        ));
        parse_glonass(&nav_text(&lines)).expect("parse")[0].is_healthy()
    };
    let glo_m = "1.830000000000e+02";
    let glo = "3.000000000000e+00";
    assert!(health(glo_m, "0.000000000000e+00"));
    assert!(
        health(glo_m, "1.000000000000e+00"),
        "C is ignored when AC is 0"
    );
    assert!(!health(glo_m, "2.000000000000e+00"), "AC set, C unhealthy");
    assert!(health(glo_m, "3.000000000000e+00"), "AC set, C healthy");
    assert!(
        !health(glo_m, "4.000000000000e+00"),
        "l(3) of a GLONASS-M/K record"
    );
    assert!(
        health(glo, "4.000000000000e+00"),
        "l(3) of a GLONASS record"
    );
    assert!(
        !health("", "4.000000000000e+00"),
        "l(3) with no status flags"
    );
    assert!(health(glo_m, ""), "no health flags");

    // An unhealthy record is held and selected, and the selection yields no state, as
    // RTKLIB `satexclude` excludes the record `seleph` selects.
    let mut lines = r01_glonass_lines();
    lines.push(fourth(
        glo_m,
        "0.000000000000e+00",
        "3.000000000000e+00",
        "2.000000000000e+00",
    ));
    let flagged = nav_text(&lines);
    let rec = parse_glonass(&flagged).expect("parse")[0];
    assert_eq!(rec.sv_health, 0.0);
    assert_eq!(rec.health_flags_word(), Some(2));
    assert!(!rec.is_healthy());
    let store = BroadcastStore::from_nav(&flagged).expect("store");
    assert_eq!(store.glonass_records().len(), 1);
    assert_eq!(
        store.position_clock_at_j2000_s(rec.satellite_id, rec.toe_gpst_j2000_s()),
        None
    );

    // A 3.05 record without its fourth line departs from the layout: the strict reader
    // refuses it, the lenient one keeps it with the fields absent.
    let short = nav_text(&r01_glonass_lines());
    assert_eq!(
        parse_glonass(&short),
        Err(NavParseError::TruncatedRecord("R01".to_string()))
    );
    let lenient = parse_glonass_lenient(&short).expect("lenient");
    assert_eq!(lenient.records.len(), 1);
    assert_eq!(lenient.departures.len(), 1);
    assert_eq!(lenient.records[0].status_flags, None);
}

/// The GLONASS reference epoch is the stated epoch rounded to the 15-minute grid,
/// as RTKLIB `decode_geph` rounds it; the stated epoch is kept and written back.
#[test]
fn glonass_reference_epoch_is_on_the_15_minute_grid() {
    use crate::spp::EphemerisSource;

    let on_grid = r01_glonass_lines();
    let mut off_grid = r01_glonass_lines();
    off_grid[0].replace_range(4..23, "2020 06 24 23 14 58");
    let a = BroadcastStore::from_nav(&glonass_text(&on_grid)).expect("on grid");
    let b = BroadcastStore::from_nav(&glonass_text(&off_grid)).expect("off grid");
    let (ra, rb) = (a.glonass_records()[0], b.glonass_records()[0]);
    assert_eq!(ra.toe_utc_j2000_s, rb.toe_utc_j2000_s);
    assert_eq!(rb.epoch_utc_j2000_s, rb.toe_utc_j2000_s - 2.0);
    let t = ra.toe_gpst_j2000_s() + 300.0;
    assert_eq!(
        a.position_clock_at_j2000_s(ra.satellite_id, t),
        b.position_clock_at_j2000_s(rb.satellite_id, t)
    );
    let file = parse_nav_file(&glonass_text(&off_grid)).expect("parse");
    let mut entry = file.entries[0].clone();
    entry.text.clear();
    let mut rebuilt = NavFile::new(file.header.clone());
    rebuilt.entries.push(entry);
    let written = encode_nav_file(&rebuilt).expect("encode");
    assert!(written.contains("R01 2020 06 24 23 14 58"));
}

/// A frequency channel above 128 is a receiver's unsigned spelling of a negative
/// channel and reads as that value less 256, as RTKLIB `decode_geph` reads it.
#[test]
fn glonass_channel_above_128_reads_as_negative() {
    let mut lines = r01_glonass_lines();
    lines[2] = replace_fourth_orbit_field(&lines[2], "2.500000000000e+02");
    let text = glonass_text(&lines);
    let record = parse_glonass(&text).expect("parse")[0];
    assert_eq!(record.freq_channel, -6);
    assert_eq!(record.stated_freq_channel, 250);
    let store = BroadcastStore::from_nav(&text).expect("store");
    assert_eq!(
        store.glonass_frequency_channels().get(&1).copied(),
        Some(-6)
    );

    // The stated value is written back, byte for byte from the file and from fields.
    let file = parse_nav_file(&text).expect("read");
    assert_eq!(encode_nav_file(&file).expect("restate"), text);
    let mut edited = file.clone();
    for entry in &mut edited.entries {
        entry.text.clear();
    }
    let written = encode_nav_file(&edited).expect("write");
    assert!(written.contains("2.500000000000e+02"), "{written}");
    assert_eq!(parse_glonass(&written).expect("reread")[0], record);
}

/// RINEX 2.11 GPS (`N`) and GLONASS (`G`) files, laid out as the 2.11 tables give
/// them: `I2` PRN, two-digit year, `F5.1` seconds, three columns of indentation, `D`
/// exponents. The records match the same data read from RINEX 3, and the files
/// round-trip byte for byte.
#[test]
fn rinex_2_gps_and_glonass_files_are_read() {
    let v2_line = |line: &str, first: bool| -> String {
        if first {
            // `I2,1X,I2.2,1X,I2,1X,I2,1X,I2,1X,I2,F5.1,3D19.12` from the v3 epoch.
            let prn: u8 = line[1..3].parse().expect("prn");
            let year: u16 = line[4..8].parse().expect("year");
            let field = |a: usize, b: usize| line[a..b].parse::<u8>().expect("epoch field");
            format!(
                "{prn:>2} {:02} {:>2} {:>2} {:>2} {:>2}{:>5.1}{}",
                year % 100,
                field(9, 11),
                field(12, 14),
                field(15, 17),
                field(18, 20),
                f64::from(field(21, 23)),
                line[23..].replace('e', "D")
            )
        } else {
            format!("   {}", line[4..].replace('e', "D"))
        }
    };
    let header = |file_type: &str| {
        format!(
            "{}{}{}",
            header_record(
                &format!("     2.11           {file_type}"),
                "RINEX VERSION / TYPE"
            ),
            header_record("    18", "LEAP SECONDS"),
            header_record("", "END OF HEADER")
        )
    };
    let gps_text = format!(
        "{}{}",
        header("N: GPS NAV DATA"),
        G01_LINES
            .iter()
            .enumerate()
            .map(|(i, l)| format!("{}\n", v2_line(l, i == 0)))
            .collect::<String>()
    );
    assert!(gps_text.contains(" 1 20  6 25  4  0  0.0 1.604342833161D-05"));
    let v2 = parse_nav(&gps_text).expect("parse RINEX 2 GPS");
    let v3 = parse_nav(&nav_text_with_version("3.04", &g01_lines())).expect("parse RINEX 3");
    assert_eq!(v2.len(), 1);
    assert_eq!(v2[0].satellite_id, v3[0].satellite_id);
    assert_eq!(v2[0].elements, v3[0].elements);
    assert_eq!(v2[0].clock, v3[0].clock);
    assert_eq!(v2[0].toe, v3[0].toe);
    assert_eq!(v2[0].stated, v3[0].stated);
    assert_eq!(v2[0].fit_interval_s, Some(4.0 * SECONDS_PER_HOUR));
    let file = parse_nav_file(&gps_text).expect("file");
    assert_eq!(encode_nav_file(&file).expect("encode"), gps_text);

    let glonass_text_v2 = format!(
        "{}{}",
        header("G: GLONASS NAV DATA"),
        R01_GLONASS_LINES
            .iter()
            .enumerate()
            .map(|(i, l)| format!("{}\n", v2_line(l, i == 0)))
            .collect::<String>()
    );
    let v2 = parse_glonass(&glonass_text_v2).expect("parse RINEX 2 GLONASS");
    let v3 = parse_glonass(&glonass_text(&r01_glonass_lines())).expect("parse RINEX 3");
    assert_eq!(v2.len(), 1);
    assert_eq!(v2[0].satellite_id, v3[0].satellite_id);
    assert_eq!(v2[0].toe_utc_j2000_s, v3[0].toe_utc_j2000_s);
    assert_eq!(v2[0].pos_m, v3[0].pos_m);
    assert_eq!(v2[0].freq_channel, v3[0].freq_channel);
    let file = parse_nav_file(&glonass_text_v2).expect("file");
    assert_eq!(encode_nav_file(&file).expect("encode"), glonass_text_v2);

    // A record built in code is written in the RINEX 2 layout and reads back.
    let mut rebuilt = NavFile::new(file.header.clone());
    rebuilt.entries.push(NavEntry::new(NavItem::Glonass(v2[0])));
    let written = encode_nav_file(&rebuilt).expect("encode built");
    assert!(written.contains("\n 1 20  6 24 23 15  0.0"));
    // The lines state a second of the week, which is one of the day in RINEX 2.
    let mut expected = v2[0];
    assert_eq!(expected.message_frame_time_s, Some(342_000.0));
    expected.message_frame_time_s = Some(82_800.0);
    assert_eq!(parse_glonass(&written).expect("reparse"), vec![expected]);
}

/// A RINEX 2 `N` file's PRN 93-97 are QZSS 193-197 (`J01`..`J05`), as RTKLIB reads
/// them; an `H` file's PRN is the SBAS PRN less 100.
#[test]
fn rinex_2_prn_extensions() {
    let header = |file_type: &str| {
        format!(
            "{}{}",
            header_record(
                &format!("     2.11           {file_type}"),
                "RINEX VERSION / TYPE"
            ),
            header_record("", "END OF HEADER")
        )
    };
    let mut lines: Vec<String> = G01_LINES
        .iter()
        .map(|l| format!("   {}", &l[4..]))
        .collect();
    lines[0] = format!("93 20  6 25  4  0  0.0{}", &G01_LINES[0][23..]);
    let text = format!(
        "{}{}",
        header("N: GPS NAV DATA"),
        lines.iter().map(|l| format!("{l}\n")).collect::<String>()
    );
    let recs = parse_nav(&text).expect("parse");
    assert_eq!(recs[0].satellite_id.to_string(), "J01");
    assert_eq!(recs[0].message, NavMessage::QzssLnav);

    let mut lines: Vec<String> = S20_LINES
        .iter()
        .map(|l| format!("   {}", &l[4..]))
        .collect();
    lines[0] = format!("20 20  6 25  0  1 36.0{}", &S20_LINES[0][23..]);
    let text = format!(
        "{}{}",
        header("H: GEO NAV MSG DATA"),
        lines.iter().map(|l| format!("{l}\n")).collect::<String>()
    );
    let recs = parse_sbas(&text).expect("parse H file");
    assert_eq!(recs[0].satellite_id.to_string(), "S20");
    assert_eq!(recs[0].pos_m[0], 4.063093080000e+04 * 1000.0);
}

/// RTKLIB `satposs` selects the broadcast record by the observation (reception) epoch
/// (`seleph(teph, ...)`) and evaluates it at the transmission epoch. Across the midpoint
/// between two records' `toe`, a signal received just after the midpoint was sent just
/// before it: the record of the reception epoch places and evaluates it, not the record
/// the transmission epoch alone would select.
#[test]
fn placement_reads_the_record_selected_at_the_reception_epoch() {
    use crate::spp::EphemerisSource;

    let mut store = BroadcastStore::from_nav(&fixture_text()).expect("parse ESBC NAV");
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let mut gps = records()
        .into_iter()
        .filter(|r| r.satellite_id.system == GnssSystem::Gps && r.message == NavMessage::GpsLnav)
        .collect::<Vec<_>>();
    gps.sort_by(|a, b| {
        (a.satellite_id, toe_native_j2000_s(a))
            .partial_cmp(&(b.satellite_id, toe_native_j2000_s(b)))
            .expect("finite toe")
    });
    let (sat, earlier, later, t_rx, t_tx) = gps
        .windows(2)
        .filter(|pair| {
            pair[0].satellite_id == pair[1].satellite_id
                && toe_native_j2000_s(&pair[0]) < toe_native_j2000_s(&pair[1])
        })
        .find_map(|pair| {
            let sat = pair[0].satellite_id;
            let midpoint = 0.5 * (toe_native_j2000_s(&pair[0]) + toe_native_j2000_s(&pair[1]));
            // About 70 ms of flight time straddling the midpoint.
            let t_rx = midpoint + 0.03;
            let t_tx = t_rx - 0.07;
            let at_rx = *store.select_record_at(sat, t_rx)?;
            let at_tx = *store.select_record_at(sat, t_tx)?;
            (at_rx == pair[1] && at_tx == pair[0]).then_some((sat, pair[0], pair[1], t_rx, t_tx))
        })
        .expect("a GPS satellite with two records either side of a midpoint");
    assert_ne!(earlier, later);

    let only = |record: BroadcastRecord| BroadcastStore::new(vec![record]).expect("one record");
    let later_alone = only(later);
    let earlier_alone = only(earlier);

    // ephclk: the clock at the transmission epoch from the record of the reception epoch.
    let placed_clock = store
        .transmit_epoch_clock_s(sat, t_tx, t_rx)
        .expect("clock of the reception-epoch record");
    let later_clock = later_alone
        .transmit_epoch_clock_s(sat, t_tx, t_tx)
        .expect("later record's clock at the transmission epoch");
    let earlier_clock = earlier_alone
        .transmit_epoch_clock_s(sat, t_tx, t_tx)
        .expect("earlier record's clock at the transmission epoch");
    assert_eq!(placed_clock.to_bits(), later_clock.to_bits());
    assert_ne!(later_clock.to_bits(), earlier_clock.to_bits());
    assert_eq!(
        store
            .transmit_epoch_clock_s(sat, t_tx, t_tx)
            .map(f64::to_bits),
        Some(earlier_clock.to_bits()),
        "selected at the transmission epoch the store reads the earlier record"
    );

    // satpos: the state at the transmission epoch from the same record.
    let placed = EphemerisSource::try_position_clock_group_delay_selected_at_j2000_s(
        &store, sat, t_tx, t_rx,
    )
    .expect("broadcast state")
    .expect("state of the reception-epoch record")
    .value;
    let later_state = later_alone
        .position_clock_group_delay_at_j2000_s(sat, t_tx)
        .expect("later record's state at the transmission epoch");
    let earlier_state = earlier_alone
        .position_clock_group_delay_at_j2000_s(sat, t_tx)
        .expect("earlier record's state at the transmission epoch");
    assert_eq!(placed.0.map(f64::to_bits), later_state.0.map(f64::to_bits));
    assert_eq!(placed.1.to_bits(), later_state.1.to_bits());
    assert_ne!(
        later_state.0.map(f64::to_bits),
        earlier_state.0.map(f64::to_bits)
    );

    // The placed transmission epoch uses that clock.
    let pseudorange_m = 0.07 * C_M_S;
    let clock_epoch = crate::observables::pseudorange_clock_epoch_j2000_s(t_rx, pseudorange_m);
    let placed_epoch =
        crate::observables::pseudorange_transmit_epoch_j2000_s(&store, sat, t_rx, pseudorange_m)
            .expect("placed transmission epoch");
    let expected_clock = store
        .transmit_epoch_clock_s(sat, clock_epoch, t_rx)
        .expect("clock of the reception-epoch record");
    assert_eq!(
        placed_epoch.to_bits(),
        (clock_epoch - expected_clock).to_bits()
    );
}
#[test]
fn exact_native_seconds_of_week_preserves_boundary_remainders_and_bdt_offset() {
    let gps = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let beidou = GnssSatelliteId::new(GnssSystem::BeiDou, 1).unwrap();
    let at_bdt_boundary = ExactEpoch::from_civil(2000, 1, 2, 0, 0, 0.0)
        .unwrap()
        .checked_add_seconds(14.0)
        .unwrap();
    let just_before = at_bdt_boundary.checked_sub_seconds(1.0e-30).unwrap();

    let (_, gps_sow, _) = query_native_exact_time(gps, just_before).unwrap();
    let (_, bdt_sow, _) = query_native_exact_time(beidou, just_before).unwrap();
    assert_eq!(gps_sow, 14.0);
    assert_eq!(bdt_sow, 604_800.0);

    let (_, bdt_sow, _) = query_native_exact_time(beidou, at_bdt_boundary).unwrap();
    assert_eq!(bdt_sow, 0.0);
}

#[test]
fn exact_beidou_state_and_clock_use_the_bdt_native_epoch() {
    let store = BroadcastStore::from_nav(&brdc_gop_text()).expect("parse BRDC00GOP");
    let sat = GnssSatelliteId::new(GnssSystem::BeiDou, 1).unwrap();
    let epoch = ExactEpoch::from_civil(2021, 1, 1, 0, 0, 0.0)
        .unwrap()
        .checked_add_seconds(14.0)
        .unwrap();
    let selection = epoch.j2000_seconds();
    let selected_record = store
        .select_record_at(sat, selection)
        .expect("C01 record at 2021-01-01 00:00 BDT");
    assert_eq!(
        selected_record.toe.system,
        crate::astro::time::TimeScale::Bdt
    );
    assert_eq!(selected_record.toe.week, 782);
    assert_eq!(selected_record.toe.tow_s, 432_000.0);
    let expected = crate::spp::EphemerisSource::try_position_clock_group_delay_selected_at_j2000_s(
        &store, sat, selection, selection,
    )
    .expect("legacy BDT-native state")
    .expect("legacy state")
    .value;
    let exact =
        crate::spp::EphemerisSource::try_position_clock_group_delay_selected_at_exact_epoch(
            &store, sat, epoch, selection,
        )
        .expect("exact query")
        .expect("exact state")
        .value;
    assert_eq!(exact.0.map(f64::to_bits), expected.0.map(f64::to_bits));
    let expected_clock =
        crate::spp::EphemerisSource::try_transmit_epoch_clock_s(&store, sat, selection, selection)
            .expect("legacy BDT-native clock")
            .expect("legacy clock")
            .value;
    let exact_clock = crate::spp::EphemerisSource::try_transmit_epoch_clock_at_exact_epoch(
        &store, sat, epoch, selection,
    )
    .expect("exact clock query")
    .expect("exact clock")
    .value;
    assert_eq!(exact_clock.to_bits(), expected_clock.to_bits());
}

fn gps_lnav_week2320_block(
    sat_token: &str,
    epoch_str: &str,
    af0: &str,
    iode: &str,
    toe_sow: &str,
    sv_health: &str,
    ttr_sow: &str,
) -> Vec<String> {
    let mut lines = satellite_lines(G01_LINES, sat_token);
    lines[0].replace_range(4..23, epoch_str);
    lines[0].replace_range(23..42, &format!("{af0:>19}"));
    lines[1] = replace_orbit_field(&lines[1], 0, iode);
    lines[3] = replace_orbit_field(&lines[3], 0, toe_sow);
    lines[5] = replace_orbit_field(&lines[5], 2, "2.320000000000e+03");
    lines[6] = replace_orbit_field(&lines[6], 1, sv_health);
    lines[6] = replace_orbit_field(&lines[6], 3, iode);
    lines[7] = replace_orbit_field(&lines[7], 0, ttr_sow);
    lines
}

/// RINEX 3/4 states an unknown transmission time as `.9999E+09`. Consumers must treat
/// it as unknown rather than adding 9.999e8 s (~31.7 years) to the week start, while
/// preserving the stated field for writer reproduction.
#[test]
fn unknown_transmission_time_sentinel_is_treated_as_unknown_and_preserved() {
    let g01 = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("G01");

    // First half of week 2320 (2024-06-24 08:00:00 GPST, sow = 115200): record A
    // carries `.9999E+09` ("unknown") and record B carries a valid transmission time.
    let rec_a_lines = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 08 00 00",
        "1.000000000000e-05",
        "4.000000000000e+00",
        "1.152000000000e+05",
        "0.000000000000e+00",
        ".999900000000E+09",
    );
    let rec_b_lines = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 08 00 00",
        "2.000000000000e-05",
        "5.000000000000e+00",
        "1.152000000000e+05",
        "0.000000000000e+00",
        "1.146660000000e+05",
    );
    let mut combined = Vec::new();
    combined.extend_from_slice(&rec_a_lines);
    combined.extend_from_slice(&rec_b_lines);
    let text = nav_text(&combined);

    let parsed = parse_nav(&text).expect("parse GPS records");
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].transmission_time_sow(), None);
    assert_eq!(parsed[0].stated.transmission_time_sow, Some(0.9999e9));
    assert_eq!(parsed[1].transmission_time_sow(), Some(114_666.0));

    // Writer reproduces the stated `.9999E+09` field so reparsing keeps it verbatim.
    let encoded = encode_nav(&parsed[..1]).expect("encode");
    let reparsed = parse_nav(&encoded).expect("reparse");
    assert_eq!(reparsed[0].stated.transmission_time_sow, Some(0.9999e9));
    assert_eq!(reparsed[0].transmission_time_sow(), None);

    // On an equal-toe tie, BroadcastStore selects record B (known ttr) over record A.
    let store = BroadcastStore::from_nav(&text).expect("store");
    let t_query = week_tow_native_j2000_s(GnssWeekTow {
        system: crate::astro::time::TimeScale::Gpst,
        week: 2320,
        tow_s: 115_200.0,
    });
    let selected = store.select_record_at(g01, t_query).expect("selected");
    assert_eq!(selected.issue_of_data.expect("iode").issue, 5);
    assert_eq!(selected.transmission_time_sow(), Some(114_666.0));
    let exact_query = ExactEpoch::from_j2000_seconds(t_query)
        .expect("exact")
        .query();
    assert_eq!(
        store
            .select_record_at_epoch_query(g01, &exact_query)
            .expect("exact selected")
            .issue_of_data
            .expect("iode")
            .issue,
        5
    );

    // Same ordering holds in the second half of the week (sow = 400000 > HALF_WEEK_S),
    // where replacing `.9999E+09` with 0 and wrapping via adjweek would falsely wrap
    // into the following week.
    let second_half_a = gps_lnav_week2320_block(
        "G01",
        "2024 06 27 15 06 40",
        "1.000000000000e-05",
        "1.000000000000e+01",
        "4.000000000000e+05",
        "0.000000000000e+00",
        ".999900000000E+09",
    );
    let second_half_b = gps_lnav_week2320_block(
        "G01",
        "2024 06 27 15 06 40",
        "2.000000000000e-05",
        "1.100000000000e+01",
        "4.000000000000e+05",
        "0.000000000000e+00",
        "3.960000000000e+05",
    );
    let mut second_half = Vec::new();
    second_half.extend_from_slice(&second_half_b);
    second_half.extend_from_slice(&second_half_a);
    let second_store = BroadcastStore::from_nav(&nav_text(&second_half)).expect("second store");
    let t_second = week_tow_native_j2000_s(GnssWeekTow {
        system: crate::astro::time::TimeScale::Gpst,
        week: 2320,
        tow_s: 400_000.0,
    });
    assert_eq!(
        second_store
            .select_record_at(g01, t_second)
            .expect("second-half selected")
            .issue_of_data
            .expect("iode")
            .issue,
        11
    );

    // Equal (sat, toe, iode) records collapse in favor of the known-transmission copy,
    // and when separated by another satellite record the known-transmission copy still wins.
    let dup_b = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 08 00 00",
        "2.000000000000e-05",
        "4.000000000000e+00",
        "1.152000000000e+05",
        "0.000000000000e+00",
        "1.146660000000e+05",
    );
    let other_g02 = gps_lnav_week2320_block(
        "G02",
        "2024 06 24 08 00 00",
        "3.000000000000e-05",
        "7.000000000000e+00",
        "1.152000000000e+05",
        "0.000000000000e+00",
        "1.100000000000e+05",
    );
    let mut dup_lines = Vec::new();
    dup_lines.extend_from_slice(&rec_a_lines);
    dup_lines.extend_from_slice(&dup_b);
    let dup_store = BroadcastStore::from_nav(&nav_text(&dup_lines)).expect("dup store");
    assert_eq!(
        dup_store
            .select_record_at(g01, t_query)
            .expect("deduped selected")
            .transmission_time_sow(),
        Some(114_666.0)
    );
    let mut sep_lines = Vec::new();
    sep_lines.extend_from_slice(&rec_a_lines);
    sep_lines.extend_from_slice(&other_g02);
    sep_lines.extend_from_slice(&dup_b);
    let sep_store = BroadcastStore::from_nav(&nav_text(&sep_lines)).expect("sep store");
    assert_eq!(
        sep_store
            .select_record_at(g01, t_query)
            .expect("separated selected")
            .transmission_time_sow(),
        Some(114_666.0)
    );

    // A lone record with `.9999E+09` remains usable.
    let lone_store = BroadcastStore::from_nav(&nav_text(&rec_a_lines)).expect("lone store");
    assert_eq!(
        lone_store
            .select_record_at(g01, t_query)
            .expect("lone selected")
            .transmission_time_sow(),
        None
    );

    // GLONASS and SBAS expose known_message_frame_time_s() as None for `.9999E+09`
    // while keeping the stated value verbatim, and prefer known frame time on ties.
    let mut glo_unknown = r01_glonass_lines();
    glo_unknown[0].replace_range(61..80, "  .999900000000E+09");
    glo_unknown[0].replace_range(23..42, " 1.000000000000e-05");
    let mut glo_known = r01_glonass_lines();
    glo_known[0].replace_range(23..42, " 2.000000000000e-05");
    let mut glo_lines = Vec::new();
    glo_lines.extend_from_slice(&glo_unknown);
    glo_lines.extend_from_slice(&glo_known);
    let glo_text = glonass_text(&glo_lines);
    let glo_recs = parse_glonass(&glo_text).expect("parse GLONASS");
    assert_eq!(glo_recs[0].message_frame_time_s, Some(0.9999e9));
    assert_eq!(glo_recs[0].known_message_frame_time_s(), None);
    assert_eq!(glo_recs[1].known_message_frame_time_s(), Some(342_000.0));

    let mut sbas_unknown: Vec<String> = S20_LINES.iter().map(ToString::to_string).collect();
    sbas_unknown[0].replace_range(61..80, "  .999900000000E+09");
    let sbas_recs = parse_sbas(&nav_text(&sbas_unknown)).expect("parse SBAS");
    assert_eq!(sbas_recs[0].message_frame_time_s, Some(0.9999e9));
    assert_eq!(sbas_recs[0].known_message_frame_time_s(), None);

    // CNAV transmission_time_sow() also filters `.9999E+09`.
    let mut cnav_rec = cnav_record_from_legacy(parsed[1], GnssSystem::Gps, 1, NavMessage::GpsCnav);
    cnav_rec.cnav.as_mut().expect("cnav").transmission_time_sow = 0.9999e9;
    assert_eq!(cnav_rec.transmission_time_sow(), None);
}

/// Under the `RtklibNearestReference` policy, a stale unhealthy record with a
/// slightly nearer `toe` shadows a newer healthy upload (RTKLIB#765). `LatestUsable`
/// skips unusable records first and prefers the latest transmission time at or before
/// the query epoch. It is the default.
#[test]
fn latest_usable_policy_skips_unhealthy_and_prefers_latest_transmitted() {
    use crate::spp::EphemerisSource;

    let g15 = GnssSatelliteId::new(GnssSystem::Gps, 15).expect("G15");
    // GPS week 2320: eph1 (iode 4, toe 115184, ttr 114666, healthy) vs
    // eph2 (iode 112, toe 115200, ttr 108018, unhealthy), queried at sow 116400.
    let eph1 = gps_lnav_week2320_block(
        "G15",
        "2024 06 24 07 59 44",
        "1.500000000000e-05",
        "4.000000000000e+00",
        "1.151840000000e+05",
        "0.000000000000e+00",
        "1.146660000000e+05",
    );
    let eph2_unhealthy = gps_lnav_week2320_block(
        "G15",
        "2024 06 24 08 00 00",
        "2.500000000000e-05",
        "1.120000000000e+02",
        "1.152000000000e+05",
        "1.000000000000e+00",
        "1.080180000000e+05",
    );
    let mut lines = Vec::new();
    lines.extend_from_slice(&eph1);
    lines.extend_from_slice(&eph2_unhealthy);
    let mut store = BroadcastStore::from_nav(&nav_text(&lines)).expect("store");
    assert_eq!(
        store.selection_policy(),
        BroadcastSelectionPolicy::LatestUsable
    );
    store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let t_query = week_tow_native_j2000_s(GnssWeekTow {
        system: crate::astro::time::TimeScale::Gpst,
        week: 2320,
        tow_s: 116_400.0,
    });
    let exact_query = ExactEpoch::from_j2000_seconds(t_query)
        .expect("exact")
        .query();

    // RTKLIB's nearest toe followed by satexclude -> None.
    assert!(store.select_record_at(g15, t_query).is_none());
    assert!(store
        .select_record_at_epoch_query(g15, &exact_query)
        .is_none());
    assert!(store.position_clock_at_j2000_s(g15, t_query).is_none());
    let rtklib_epoch = crate::astro::time::RtklibEpoch::from_epoch_query(&exact_query).unwrap();
    let nearest_sat = store.spp_satellite(g15, rtklib_epoch, 22_000_000.0, true);
    assert!(nearest_sat.expect("rtklib selects eph2").unhealthy);

    // LatestUsable skips the unhealthy record and selects eph1 (iode 4).
    store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
    assert_eq!(
        store.selection_policy(),
        BroadcastSelectionPolicy::LatestUsable
    );
    let chosen = store.select_record_at(g15, t_query).expect("selected eph1");
    assert_eq!(chosen.issue_of_data.expect("iode").issue, 4);
    assert_eq!(
        store
            .select_record_at_epoch_query(g15, &exact_query)
            .expect("exact eph1")
            .issue_of_data
            .expect("iode")
            .issue,
        4
    );
    assert!(store.position_clock_at_j2000_s(g15, t_query).is_some());
    let latest_sat = store
        .spp_satellite(g15, rtklib_epoch, 22_000_000.0, true)
        .expect("usable SPP sat");
    assert!(!latest_sat.unhealthy);

    // When both records are healthy, RTKLIB's policy still prefers nearer toe (eph2, iode 112),
    // while LatestUsable prefers the later transmission time (eph1, iode 4).
    let eph2_healthy = gps_lnav_week2320_block(
        "G15",
        "2024 06 24 08 00 00",
        "2.500000000000e-05",
        "1.120000000000e+02",
        "1.152000000000e+05",
        "0.000000000000e+00",
        "1.080180000000e+05",
    );
    let mut both_healthy = Vec::new();
    both_healthy.extend_from_slice(&eph1);
    both_healthy.extend_from_slice(&eph2_healthy);
    let mut healthy_store = BroadcastStore::from_nav(&nav_text(&both_healthy)).expect("store");
    healthy_store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    assert_eq!(
        healthy_store
            .select_record_at(g15, t_query)
            .expect("nearest healthy")
            .issue_of_data
            .expect("iode")
            .issue,
        112
    );
    healthy_store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
    assert_eq!(
        healthy_store
            .select_record_at(g15, t_query)
            .expect("latest healthy")
            .issue_of_data
            .expect("iode")
            .issue,
        4
    );

    // A future-transmitted ephemeris (ttr > t_query) does not displace one already
    // transmitted at or before t_query.
    let eph_future = gps_lnav_week2320_block(
        "G15",
        "2024 06 24 09 00 00",
        "3.500000000000e-05",
        "9.900000000000e+01",
        "1.188000000000e+05",
        "0.000000000000e+00",
        "1.170000000000e+05",
    );
    let mut with_future = Vec::new();
    with_future.extend_from_slice(&eph1);
    with_future.extend_from_slice(&eph_future);
    let mut future_store = BroadcastStore::from_nav(&nav_text(&with_future)).expect("store");
    future_store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
    assert_eq!(
        future_store
            .select_record_at(g15, t_query)
            .expect("past-ttr preferred")
            .issue_of_data
            .expect("iode")
            .issue,
        4
    );

    // GLONASS and SBAS also skip unhealthy records under LatestUsable.
    let glo_healthy = r01_glonass_lines();
    let mut glo_unhealthy = r01_glonass_lines();
    glo_unhealthy[0].replace_range(4..23, "2020 06 24 23 30 00");
    glo_unhealthy[0].replace_range(61..80, " 3.429000000000e+05");
    glo_unhealthy[1] = replace_fourth_orbit_field(&glo_unhealthy[1], "1.000000000000e+00");
    let mut glo_both = Vec::new();
    glo_both.extend_from_slice(&glo_healthy);
    glo_both.extend_from_slice(&glo_unhealthy);
    let mut glo_store = BroadcastStore::from_nav(&glonass_text(&glo_both)).expect("glo store");
    let r01 = GnssSatelliteId::new(GnssSystem::Glonass, 1).expect("R01");
    let t_glo = glo_store.glonass_records()[1].toe_gpst_j2000_s();
    glo_store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    assert!(glo_store.position_clock_at_j2000_s(r01, t_glo).is_none());
    glo_store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
    assert!(glo_store.position_clock_at_j2000_s(r01, t_glo).is_some());

    let sbas_healthy: Vec<String> = S20_LINES.iter().map(ToString::to_string).collect();
    let mut sbas_unhealthy = sbas_healthy.clone();
    sbas_unhealthy[0].replace_range(4..23, "2020 06 25 00 03 36");
    sbas_unhealthy[0].replace_range(61..80, " 3.458160000000e+05");
    sbas_unhealthy[1] = replace_fourth_orbit_field(&sbas_unhealthy[1], "1.000000000000e+00");
    let mut sbas_both = Vec::new();
    sbas_both.extend_from_slice(&sbas_healthy);
    sbas_both.extend_from_slice(&sbas_unhealthy);
    let mut sbas_store = BroadcastStore::from_nav(&nav_text(&sbas_both)).expect("sbas store");
    let s20 = GnssSatelliteId::new(GnssSystem::Sbas, 20).expect("S20");
    let t_sbas = sbas_store.sbas_records()[1].t0_j2000_s();
    sbas_store.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    assert!(sbas_store.position_clock_at_j2000_s(s20, t_sbas).is_none());
    sbas_store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
    assert!(sbas_store.position_clock_at_j2000_s(s20, t_sbas).is_some());

    // RTKLIB's SPP bits on the ESBC fixture are unchanged when toggling policy back.
    let mut esbc = BroadcastStore::from_nav(&fixture_text()).expect("ESBC");
    esbc.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let inputs = synthetic_spp_inputs(&esbc);
    let baseline = crate::spp::solve(&esbc, &inputs, false).expect("baseline SPP");
    esbc.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
    let _ = crate::spp::solve(&esbc, &inputs, false).expect("latest SPP");
    esbc.set_selection_policy(BroadcastSelectionPolicy::RtklibNearestReference);
    let restored = crate::spp::solve(&esbc, &inputs, false).expect("restored SPP");
    assert_spp_solution_bits_eq(&baseline, &restored);
}

#[test]
fn non_adjacent_unknown_transmission_duplicates_are_dropped_for_issue_and_group_delay_lookups() {
    use crate::constants::C_M_S;

    let g01 = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("G01");

    // G01 unknown-transmission copy separated from its known-transmission copy by G02.
    let mut rec_unknown = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 08 00 00",
        "1.000000000000e-05",
        "4.000000000000e+00",
        "1.152000000000e+05",
        "0.000000000000e+00",
        ".999900000000E+09",
    );
    rec_unknown[6] = replace_orbit_field(&rec_unknown[6], 2, "1.000000000000e-09");

    let other_g02 = gps_lnav_week2320_block(
        "G02",
        "2024 06 24 08 00 00",
        "3.000000000000e-05",
        "7.000000000000e+00",
        "1.152000000000e+05",
        "0.000000000000e+00",
        "1.100000000000e+05",
    );

    let mut rec_known = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 08 00 00",
        "2.000000000000e-05",
        "4.000000000000e+00",
        "1.152000000000e+05",
        "0.000000000000e+00",
        "1.146660000000e+05",
    );
    rec_known[6] = replace_orbit_field(&rec_known[6], 2, "5.000000000000e-09");

    let mut sep_lines = Vec::new();
    sep_lines.extend_from_slice(&rec_unknown);
    sep_lines.extend_from_slice(&other_g02);
    sep_lines.extend_from_slice(&rec_known);
    let sep_text = nav_text(&sep_lines);

    let t_query = week_tow_native_j2000_s(GnssWeekTow {
        system: crate::astro::time::TimeScale::Gpst,
        week: 2320,
        tow_s: 115_200.0,
    });
    let exact_query = ExactEpoch::from_j2000_seconds(t_query)
        .expect("exact")
        .query();
    let rtklib_epoch = crate::astro::time::RtklibEpoch::from_epoch_query(&exact_query).unwrap();

    for store in [
        BroadcastStore::from_nav(&sep_text).expect("from_nav store"),
        BroadcastStore::new(parse_nav(&sep_text).expect("parsed")).expect("manual store"),
    ] {
        let by_iode = store
            .select_by_iode_at(g01, 4, t_query)
            .expect("select_by_iode_at");
        assert_eq!(by_iode.transmission_time_sow(), Some(114_666.0));
        assert_eq!(by_iode.broadcast_clock_group_delay_s(), 5.0e-9);

        let by_issue = store
            .select_by_issue_at(
                g01,
                BroadcastIssue {
                    issue: 4,
                    message: NavMessage::GpsLnav,
                },
                NavMessage::GpsLnav,
                t_query,
            )
            .expect("select_by_issue_at");
        assert_eq!(by_issue.transmission_time_sow(), Some(114_666.0));
        assert_eq!(by_issue.broadcast_clock_group_delay_s(), 5.0e-9);

        let by_exact = store
            .select_by_iode_at_epoch_query(g01, 4, &exact_query)
            .expect("select_by_iode_at_epoch_query");
        assert_eq!(by_exact.transmission_time_sow(), Some(114_666.0));

        let spp_sat = store
            .spp_satellite(g01, rtklib_epoch, 22_000_000.0, false)
            .expect("spp_satellite");
        assert_eq!(spp_sat.code_delay_m.to_bits(), (5.0e-9 * C_M_S).to_bits());
    }

    // GLONASS unknown-frame-time copy separated from its known-frame-time copy by R02
    // in a RINEX 3.05 5-line record with distinct clk_bias and delta_tau_n.
    let glo_orbit4 = |delta_tau_n: &str| {
        format!("     0.000000000000e+00{delta_tau_n:>19} 0.000000000000e+00 0.000000000000e+00")
    };
    let mut r01_unknown = r01_glonass_lines();
    r01_unknown[0].replace_range(23..42, " 1.000000000000e-05");
    r01_unknown[0].replace_range(61..80, "  .999900000000E+09");
    r01_unknown.push(glo_orbit4("1.000000000000e-09"));

    let mut r02_other = r01_glonass_lines();
    r02_other[0].replace_range(0..3, "R02");
    r02_other[0].replace_range(61..80, " 3.400000000000e+05");
    r02_other.push(glo_orbit4("0.000000000000e+00"));

    let mut r01_known = r01_glonass_lines();
    r01_known[0].replace_range(23..42, " 2.000000000000e-05");
    r01_known[0].replace_range(61..80, " 3.420000000000e+05");
    r01_known.push(glo_orbit4("5.000000000000e-09"));

    let mut glo_sep_lines = Vec::new();
    glo_sep_lines.extend_from_slice(&r01_unknown);
    glo_sep_lines.extend_from_slice(&r02_other);
    glo_sep_lines.extend_from_slice(&r01_known);
    let glo_store = BroadcastStore::from_nav(&nav_text(&glo_sep_lines)).expect("GLONASS sep store");
    let r01 = GnssSatelliteId::new(GnssSystem::Glonass, 1).expect("R01");
    let t_glo = glo_store.glonass_records()[2].toe_gpst_j2000_s();
    let exact_glo = ExactEpoch::from_j2000_seconds(t_glo)
        .expect("exact glo")
        .query();
    let rtklib_glo = crate::astro::time::RtklibEpoch::from_epoch_query(&exact_glo).unwrap();

    // 23:15 UTC + 3h = 02:15 MSK => tb = (2*3600 + 15*60) / 900 = 9.
    let (_, _, ssr_clk) = glo_store
        .glonass_ssr_state(r01, 9, t_glo, t_glo)
        .expect("glonass_ssr_state");
    assert_eq!(ssr_clk.to_bits(), 2.0e-5_f64.to_bits());
    let (_, _, ssr_exact_clk) = glo_store
        .glonass_ssr_state_at_query(r01, 9, &exact_glo, &exact_glo)
        .expect("glonass_ssr_state_at_query");
    assert_eq!(ssr_exact_clk.to_bits(), 2.0e-5_f64.to_bits());

    let ratio = 1.602e9_f64 / 1.246e9_f64;
    let expected_glo_delay_m = (-5.0e-9 * C_M_S) / (ratio * ratio - 1.0);
    let glo_spp = glo_store
        .spp_satellite(r01, rtklib_glo, 22_000_000.0, false)
        .expect("GLONASS spp_satellite");
    assert_eq!(
        glo_spp.code_delay_m.to_bits(),
        expected_glo_delay_m.to_bits()
    );
}

#[test]
fn glonass_and_sbas_selectors_reject_non_finite_query_epochs() {
    use crate::spp::EphemerisSource;

    let mut glo_lines = r01_glonass_lines();
    glo_lines.push(
        "     0.000000000000e+00 2.000000000000e-09 0.000000000000e+00 0.000000000000e+00"
            .to_string(),
    );
    let mut sbas_lines: Vec<String> = S20_LINES.iter().map(ToString::to_string).collect();
    let mut combined = Vec::new();
    combined.append(&mut glo_lines);
    combined.append(&mut sbas_lines);

    let mut store = BroadcastStore::from_nav(&nav_text(&combined)).expect("store");
    let r01 = GnssSatelliteId::new(GnssSystem::Glonass, 1).expect("R01");
    let s20 = GnssSatelliteId::new(GnssSystem::Sbas, 20).expect("S20");
    let t_glo = store.glonass_records()[0].toe_gpst_j2000_s();
    let t_sbas = store.sbas_records()[0].t0_j2000_s();

    for policy in [
        BroadcastSelectionPolicy::RtklibNearestReference,
        BroadcastSelectionPolicy::LatestUsable,
    ] {
        store.set_selection_policy(policy);
        assert!(store.single_frequency_group_delay_s(r01, t_glo).is_some());
        assert!(store.ephemeris_variance_m2(r01, t_glo).is_some());
        assert!(store.ephemeris_variance_m2(s20, t_sbas).is_some());
        assert!(store.transmit_epoch_clock_s(r01, t_glo, t_glo).is_some());
        assert!(store.transmit_epoch_clock_s(s20, t_sbas, t_sbas).is_some());

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(store.single_frequency_group_delay_s(r01, bad), None);
            assert_eq!(store.ephemeris_variance_m2(r01, bad), None);
            assert_eq!(store.ephemeris_variance_m2(s20, bad), None);
            assert_eq!(store.transmit_epoch_clock_s(r01, bad, bad), None);
            assert_eq!(store.transmit_epoch_clock_s(r01, bad, t_glo), None);
            assert_eq!(store.transmit_epoch_clock_s(r01, t_glo, bad), None);
            assert_eq!(store.transmit_epoch_clock_s(s20, bad, bad), None);
            assert_eq!(store.transmit_epoch_clock_s(s20, bad, t_sbas), None);
            assert_eq!(store.transmit_epoch_clock_s(s20, t_sbas, bad), None);
            assert_eq!(store.position_clock_at_j2000_s(r01, bad), None);
            assert_eq!(store.position_clock_at_j2000_s(s20, bad), None);
        }
    }
}

#[test]
fn latest_usable_fallback_ranks_nearest_reference_ahead_of_future_transmission() {
    use crate::spp::EphemerisSource;

    let g01 = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("G01");
    let t_query = week_tow_native_j2000_s(GnssWeekTow {
        system: crate::astro::time::TimeScale::Gpst,
        week: 2320,
        tow_s: 115_200.0,
    });
    let exact_query = ExactEpoch::from_j2000_seconds(t_query)
        .expect("exact")
        .query();
    let rtklib_epoch = crate::astro::time::RtklibEpoch::from_epoch_query(&exact_query).unwrap();

    // Healthy on-epoch GPS record (toe = 115200, |toe - t_query| = 0 s) with unknown
    // transmission time (both `.9999E+09` and blank) vs next 2-hour record (toe = 122400,
    // |toe - t_query| = 7200 s) transmitted 18 s after t_query (ttr = 115218).
    let mut on_epoch_sentinel = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 08 00 00",
        "1.000000000000e-05",
        "4.000000000000e+00",
        "1.152000000000e+05",
        "0.000000000000e+00",
        ".999900000000E+09",
    );
    on_epoch_sentinel[0].replace_range(42..61, " 0.000000000000e+00");
    let mut on_epoch_blank = on_epoch_sentinel.clone();
    on_epoch_blank[7] = blank_orbit_field(&on_epoch_blank[7], 0);

    let mut next_future = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 10 00 00",
        "2.000000000000e-05",
        "5.000000000000e+00",
        "1.224000000000e+05",
        "0.000000000000e+00",
        "1.152180000000e+05",
    );
    next_future[0].replace_range(42..61, " 0.000000000000e+00");

    for unknown_block in [&on_epoch_sentinel, &on_epoch_blank] {
        for (first, second) in [(unknown_block, &next_future), (&next_future, unknown_block)] {
            let mut lines = Vec::new();
            lines.extend_from_slice(first);
            lines.extend_from_slice(second);
            let mut store = BroadcastStore::from_nav(&nav_text(&lines)).expect("gps store");
            store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);

            assert_eq!(
                store
                    .select_record_at(g01, t_query)
                    .expect("select_record_at")
                    .issue_of_data
                    .expect("iode")
                    .issue,
                4
            );
            assert_eq!(
                store
                    .select_record_at_epoch_query(g01, &exact_query)
                    .expect("select_record_at_epoch_query")
                    .issue_of_data
                    .expect("iode")
                    .issue,
                4
            );
            let spp_clk = store
                .precise_spp_clock(g01, rtklib_epoch, 22_000_000.0)
                .expect("precise_spp_clock");
            assert_eq!(spp_clk.broadcast_bias_s.to_bits(), 1.0e-5_f64.to_bits());
        }
    }

    // Equal-toe tie in the fallback tier still prefers known over unknown transmission time.
    let same_toe_future = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 08 00 00",
        "3.000000000000e-05",
        "6.000000000000e+00",
        "1.152000000000e+05",
        "0.000000000000e+00",
        "1.152180000000e+05",
    );
    for (first, second) in [
        (&on_epoch_sentinel, &same_toe_future),
        (&same_toe_future, &on_epoch_sentinel),
    ] {
        let mut lines = Vec::new();
        lines.extend_from_slice(first);
        lines.extend_from_slice(second);
        let mut store = BroadcastStore::from_nav(&nav_text(&lines)).expect("tie store");
        store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
        assert_eq!(
            store
                .select_record_at(g01, t_query)
                .expect("equal-toe tie")
                .issue_of_data
                .expect("iode")
                .issue,
            6
        );
        assert_eq!(
            store
                .select_record_at_epoch_query(g01, &exact_query)
                .expect("exact equal-toe tie")
                .issue_of_data
                .expect("iode")
                .issue,
            6
        );
    }

    // A record already transmitted at or before t_query still beats a nearer unknown record.
    let next_past = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 10 00 00",
        "4.000000000000e-05",
        "7.000000000000e+00",
        "1.224000000000e+05",
        "0.000000000000e+00",
        "1.151000000000e+05",
    );
    for (first, second) in [
        (&on_epoch_sentinel, &next_past),
        (&next_past, &on_epoch_sentinel),
    ] {
        let mut lines = Vec::new();
        lines.extend_from_slice(first);
        lines.extend_from_slice(second);
        let mut store = BroadcastStore::from_nav(&nav_text(&lines)).expect("past store");
        store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
        assert_eq!(
            store
                .select_record_at(g01, t_query)
                .expect("past beats unknown")
                .issue_of_data
                .expect("iode")
                .issue,
            7
        );
        assert_eq!(
            store
                .select_record_at_epoch_query(g01, &exact_query)
                .expect("exact past beats unknown")
                .issue_of_data
                .expect("iode")
                .issue,
            7
        );
    }

    // Conversely, a nearer future-transmitted record beats a farther unknown-transmission record.
    let on_epoch_future = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 08 00 00",
        "5.000000000000e-05",
        "8.000000000000e+00",
        "1.152000000000e+05",
        "0.000000000000e+00",
        "1.152180000000e+05",
    );
    let next_unknown = gps_lnav_week2320_block(
        "G01",
        "2024 06 24 10 00 00",
        "6.000000000000e-05",
        "9.000000000000e+00",
        "1.224000000000e+05",
        "0.000000000000e+00",
        ".999900000000E+09",
    );
    for (first, second) in [
        (&on_epoch_future, &next_unknown),
        (&next_unknown, &on_epoch_future),
    ] {
        let mut lines = Vec::new();
        lines.extend_from_slice(first);
        lines.extend_from_slice(second);
        let mut store = BroadcastStore::from_nav(&nav_text(&lines)).expect("nearer future store");
        store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
        assert_eq!(
            store
                .select_record_at(g01, t_query)
                .expect("nearer future beats farther unknown")
                .issue_of_data
                .expect("iode")
                .issue,
            8
        );
        assert_eq!(
            store
                .select_record_at_epoch_query(g01, &exact_query)
                .expect("exact nearer future beats farther unknown")
                .issue_of_data
                .expect("iode")
                .issue,
            8
        );
    }

    // GLONASS: on-epoch unknown frame time (23:15 UTC, dist 0 s) beats farther
    // future-transmitted record (23:30 UTC, dist 900 s, frame time 23:15:30 UTC)
    // across float, exact, and SPP paths in both input orders.
    let mut glo_unknown = r01_glonass_lines();
    glo_unknown[0].replace_range(23..42, " 1.000000000000e-05");
    glo_unknown[0].replace_range(61..80, "  .999900000000E+09");

    let mut glo_future = r01_glonass_lines();
    glo_future[0].replace_range(4..23, "2020 06 24 23 30 00");
    glo_future[0].replace_range(23..42, " 2.000000000000e-05");
    glo_future[0].replace_range(61..80, " 3.429300000000e+05");

    let r01 = GnssSatelliteId::new(GnssSystem::Glonass, 1).expect("R01");
    for (first, second) in [(&glo_unknown, &glo_future), (&glo_future, &glo_unknown)] {
        let mut lines = Vec::new();
        lines.extend_from_slice(first);
        lines.extend_from_slice(second);
        let mut store = BroadcastStore::from_nav(&glonass_text(&lines)).expect("glo store");
        store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
        let t_glo = store
            .glonass_records()
            .iter()
            .find(|r| r.known_message_frame_time_s().is_none())
            .expect("unknown glo record")
            .toe_gpst_j2000_s();
        let exact_glo = ExactEpoch::from_j2000_seconds(t_glo)
            .expect("exact glo")
            .query();
        let rtklib_glo = crate::astro::time::RtklibEpoch::from_epoch_query(&exact_glo).unwrap();

        assert_eq!(
            store
                .transmit_epoch_clock_s(r01, t_glo, t_glo)
                .expect("glo float clock")
                .to_bits(),
            1.0e-5_f64.to_bits()
        );
        assert_eq!(
            store
                .try_transmit_epoch_clock_at_epoch_query(r01, &exact_glo, &exact_glo)
                .expect("glo exact ok")
                .expect("glo exact clock")
                .value
                .to_bits(),
            1.0e-5_f64.to_bits()
        );
        assert_eq!(
            store
                .precise_spp_clock(r01, rtklib_glo, 22_000_000.0)
                .expect("glo spp clock")
                .broadcast_bias_s
                .to_bits(),
            1.0e-5_f64.to_bits()
        );
    }

    // SBAS: on-epoch unknown frame time (00:01:36, dist 0 s) beats farther
    // future-transmitted record (00:03:36, dist 120 s, frame time 345720) across
    // float, exact, and SPP paths in both input orders.
    let mut sbas_unknown: Vec<String> = S20_LINES.iter().map(ToString::to_string).collect();
    sbas_unknown[0].replace_range(23..42, " 1.000000000000e-08");
    sbas_unknown[0].replace_range(61..80, "  .999900000000E+09");

    let mut sbas_future: Vec<String> = S20_LINES.iter().map(ToString::to_string).collect();
    sbas_future[0].replace_range(4..23, "2020 06 25 00 03 36");
    sbas_future[0].replace_range(23..42, " 2.000000000000e-08");
    sbas_future[0].replace_range(61..80, " 3.457200000000e+05");

    let s20 = GnssSatelliteId::new(GnssSystem::Sbas, 20).expect("S20");
    for (first, second) in [(&sbas_unknown, &sbas_future), (&sbas_future, &sbas_unknown)] {
        let mut lines = Vec::new();
        lines.extend_from_slice(first);
        lines.extend_from_slice(second);
        let mut store = BroadcastStore::from_nav(&nav_text(&lines)).expect("sbas store");
        store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
        let t_sbas = store
            .sbas_records()
            .iter()
            .find(|r| r.known_message_frame_time_s().is_none())
            .expect("unknown sbas record")
            .t0_j2000_s();
        let exact_sbas = ExactEpoch::from_j2000_seconds(t_sbas)
            .expect("exact sbas")
            .query();
        let rtklib_sbas = crate::astro::time::RtklibEpoch::from_epoch_query(&exact_sbas).unwrap();

        assert_eq!(
            store
                .transmit_epoch_clock_s(s20, t_sbas, t_sbas)
                .expect("sbas float clock")
                .to_bits(),
            1.0e-8_f64.to_bits()
        );
        assert_eq!(
            store
                .try_transmit_epoch_clock_at_epoch_query(s20, &exact_sbas, &exact_sbas)
                .expect("sbas exact ok")
                .expect("sbas exact clock")
                .value
                .to_bits(),
            1.0e-8_f64.to_bits()
        );
        assert_eq!(
            store
                .precise_spp_clock(s20, rtklib_sbas, 38_000_000.0)
                .expect("sbas spp clock")
                .broadcast_bias_s
                .to_bits(),
            1.0e-8_f64.to_bits()
        );
    }
}

#[test]
fn gps_minus_utc_steps_at_midnight() {
    let midnight_s = crate::astro::time::civil::j2000_seconds(2017, 1, 1, 0, 0, 0.0);
    for before_s in [1.0e-6, 1.0e-5, 1.0] {
        assert_eq!(gps_minus_utc_at_utc_j2000_s(midnight_s - before_s), 17.0);
    }
    assert_eq!(gps_minus_utc_at_utc_j2000_s(midnight_s), 18.0);
}

const WRITTEN_VERSIONS: [NavVersion; 6] = [
    NavVersion::new(3, 2),
    NavVersion::new(3, 3),
    NavVersion::new(3, 4),
    NavVersion::new(3, 5),
    NavVersion::new(4, 0),
    NavVersion::new(4, 2),
];

fn write_and_read(entry: &NavEntry, header: &NavHeader) -> Result<NavEntry, NavWriteError> {
    let mut file = NavFile::new(header.clone());
    file.entries.push(entry.clone());
    let checked = file.check_entry(entry);
    let written = encode_nav_file(&file);
    assert_eq!(checked, written.clone().map(|_| ()));
    let read = parse_nav_file(&written?).expect("read the written file");
    assert_eq!(read.entries.len(), 1);
    Ok(read.entries[0].clone())
}

/// Asserts that a file of `version` refuses `item` and names `field`.
#[track_caller]
fn assert_refused(version: NavVersion, item: NavItem, field: &str) {
    match write_and_read(&NavEntry::new(item), &NavHeader::new(version)) {
        Err(NavWriteError::NotRepresentable { line: 0, reason }) => {
            assert!(reason.contains(field), "{version} {field}: {reason}");
        }
        other => panic!("{version} {field}: {other:?}"),
    }
}

/// One record of each system and message of the fixtures, with the version of its file.
fn records_of_every_message() -> Vec<(NavVersion, BroadcastRecord)> {
    let mut out: Vec<(NavVersion, BroadcastRecord)> = Vec::new();
    for path in all_nav_fixture_paths() {
        let file = parse_nav_file(&std::fs::read_to_string(path).unwrap()).unwrap();
        for record in file.keplerian_records() {
            if !out.iter().any(|(_, held)| {
                (held.satellite_id.system, held.message)
                    == (record.satellite_id.system, record.message)
            }) {
                out.push((file.header.version, record));
            }
        }
    }
    out
}

fn one_glonass_record() -> GlonassRecord {
    parse_glonass(&glonass_text(&r01_glonass_lines())).expect("R01")[0]
}

fn one_sbas_record() -> SbasRecord {
    all_nav_fixture_paths()
        .iter()
        .find_map(|path| {
            let text = std::fs::read_to_string(path).unwrap();
            let found = parse_nav_file(&text).unwrap().sbas_records().next();
            found
        })
        .expect("a fixture with an SBAS record")
}

/// A GLONASS record of a version without the fourth orbit line has no place for the
/// fields of that line; from 3.05 on they read back.
#[test]
fn glonass_fields_without_a_place_are_refused() {
    type Set = fn(&mut GlonassRecord);
    let cases: [(&str, Set); 4] = [
        ("status_flags", |r| r.status_flags = Some(179.0)),
        ("l1_l2_group_delay_field_s", |r| {
            r.l1_l2_group_delay_field_s = Some(3.725290298462e-9)
        }),
        ("urai", |r| r.urai = Some(2.0)),
        ("health_flags", |r| r.health_flags = Some(6.0)),
    ];
    for (field, set) in cases {
        let mut record = one_glonass_record();
        set(&mut record);
        for version in WRITTEN_VERSIONS {
            if version < NavVersion::new(3, 5) {
                assert_refused(version, NavItem::Glonass(record), field);
            } else {
                let read = write_and_read(
                    &NavEntry::new(NavItem::Glonass(record)),
                    &NavHeader::new(version),
                );
                assert_eq!(read.expect("write").item, NavItem::Glonass(record));
            }
        }
    }
    // Without them every version holds the record.
    for version in WRITTEN_VERSIONS {
        let item = NavItem::Glonass(one_glonass_record());
        let read = write_and_read(&NavEntry::new(item.clone()), &NavHeader::new(version));
        assert_eq!(read.expect("write").item, item);
    }
}

#[test]
fn glonass_and_sbas_values_that_change_are_refused() {
    type Set = fn(&mut GlonassRecord);
    let cases: [(&str, Set); 9] = [
        ("epoch_utc_j2000_s", |r| r.epoch_utc_j2000_s += 0.5),
        ("toe_utc_j2000_s", |r| r.toe_utc_j2000_s += 900.0),
        ("freq_channel", |r| {
            r.freq_channel = 200;
            r.stated_freq_channel = 200;
        }),
        ("satellite_id", |r| r.satellite_id.prn = 0),
        ("satellite_id", |r| r.satellite_id.prn = 120),
        ("pos_m", |r| r.pos_m[1] = f64::NAN),
        ("clk_bias", |r| r.clk_bias = f64::INFINITY),
        ("gamma_n", |r| r.gamma_n = 1.0e-120),
        ("age_days", |r| r.age_days = Some(f64::NAN)),
    ];
    for (field, set) in cases {
        let mut record = one_glonass_record();
        set(&mut record);
        for version in WRITTEN_VERSIONS {
            assert_refused(version, NavItem::Glonass(record), field);
        }
    }
    type SetSbas = fn(&mut SbasRecord);
    let cases: [(&str, SetSbas); 5] = [
        ("epoch", |r| r.epoch.second = 30.25),
        ("epoch", |r| r.epoch.month = 13),
        ("iodn", |r| r.iodn = Some(1.0 / 3.0)),
        ("vel_m_s", |r| r.vel_m_s[0] = f64::NEG_INFINITY),
        ("health", |r| r.health = f64::NAN),
    ];
    for (field, set) in cases {
        let mut record = one_sbas_record();
        set(&mut record);
        for version in WRITTEN_VERSIONS {
            assert_refused(version, NavItem::Sbas(record), field);
        }
    }
}

/// Every optional field of a Keplerian record is written by the messages that have a
/// column for it, and refused by the others.
#[test]
fn broadcast_fields_without_a_place_are_refused() {
    type Set = fn(&mut BroadcastRecord);
    type Has = fn(GnssSystem, NavMessage) -> bool;
    let legacy_gps: Has = |system, message| {
        matches!(system, GnssSystem::Gps | GnssSystem::Qzss) && !message.is_cnav_family()
    };
    let cnav: Has = |_, message| message.is_cnav_family();
    let cnav2: Has = |_, message| matches!(message, NavMessage::GpsCnav2 | NavMessage::QzssCnav2);
    let legacy: Has = |_, message| !message.is_cnav_family();
    let galileo: Has = |system, _| system == GnssSystem::Galileo;
    let beidou: Has = |system, _| system == GnssSystem::BeiDou;
    let cases: [(&str, Set, Has); 17] = [
        (
            "gps_tgd_s",
            |r| r.group_delays.gps_tgd_s = Some(1.5e-9),
            |system, _| !matches!(system, GnssSystem::Galileo | GnssSystem::BeiDou),
        ),
        (
            "galileo_bgd_e5a_e1_s",
            |r| r.group_delays.galileo_bgd_e5a_e1_s = Some(1.5e-9),
            galileo,
        ),
        (
            "galileo_bgd_e5b_e1_s",
            |r| r.group_delays.galileo_bgd_e5b_e1_s = Some(1.5e-9),
            galileo,
        ),
        (
            "beidou_tgd1_s",
            |r| r.group_delays.beidou_tgd1_s = Some(1.5e-9),
            beidou,
        ),
        (
            "beidou_tgd2_s",
            |r| r.group_delays.beidou_tgd2_s = Some(1.5e-9),
            beidou,
        ),
        (
            "cnav_isc_l1ca_s",
            |r| r.group_delays.cnav_isc_l1ca_s = Some(1.5e-9),
            cnav,
        ),
        (
            "cnav_isc_l2c_s",
            |r| r.group_delays.cnav_isc_l2c_s = Some(1.5e-9),
            cnav,
        ),
        (
            "cnav_isc_l5i5_s",
            |r| r.group_delays.cnav_isc_l5i5_s = Some(1.5e-9),
            cnav,
        ),
        (
            "cnav_isc_l5q5_s",
            |r| r.group_delays.cnav_isc_l5q5_s = Some(1.5e-9),
            cnav,
        ),
        (
            "cnav_isc_l1cd_s",
            |r| r.group_delays.cnav_isc_l1cd_s = Some(1.5e-9),
            cnav2,
        ),
        (
            "cnav_isc_l1cp_s",
            |r| r.group_delays.cnav_isc_l1cp_s = Some(1.5e-9),
            cnav2,
        ),
        (
            "fit_interval_s",
            |r| r.fit_interval_s = Some(4.0 * SECONDS_PER_HOUR),
            legacy_gps,
        ),
        (
            "stated.orbit5_field4",
            |r| r.stated.orbit5_field4 = Some(1.0),
            legacy,
        ),
        (
            "stated.orbit6_field4",
            |r| r.stated.orbit6_field4 = Some(17.0),
            |system, message| {
                !message.is_cnav_family()
                    && !matches!(system, GnssSystem::Galileo | GnssSystem::BeiDou)
            },
        ),
        (
            "stated.transmission_time_sow",
            |r| r.stated.transmission_time_sow = Some(1.0),
            legacy,
        ),
        (
            "stated.orbit7_field3",
            |r| r.stated.orbit7_field3 = Some(1.0),
            legacy,
        ),
        (
            "stated.orbit7_field4",
            |r| r.stated.orbit7_field4 = Some(1.0),
            legacy,
        ),
    ];
    let records = records_of_every_message();
    assert!(records.len() >= 9, "{}", records.len());
    for (_, base) in &records {
        for (field, set, has) in cases {
            let mut record = *base;
            set(&mut record);
            for version in WRITTEN_VERSIONS {
                let mut record = record;
                if let Some(cnav) = record.cnav.as_mut() {
                    if version < NavVersion::new(4, 2) {
                        // The flag word is new in RINEX 4.02.
                        cnav.flags = None;
                    }
                }
                if record.message.is_cnav_family() && version.major < 4 {
                    assert_refused(version, NavItem::Ephemeris(record), "RINEX 4");
                } else if has(record.satellite_id.system, record.message) {
                    let entry = NavEntry::new(NavItem::Ephemeris(record));
                    let read = write_and_read(&entry, &NavHeader::new(version))
                        .unwrap_or_else(|e| panic!("{version} {field} {:?}: {e}", record.message));
                    let NavItem::Ephemeris(read) = read.item else {
                        panic!("{version} {field}");
                    };
                    assert_eq!(read.group_delays, record.group_delays);
                    assert_eq!(read.fit_interval_s, record.fit_interval_s);
                } else {
                    assert_refused(version, NavItem::Ephemeris(record), field);
                }
            }
        }
    }
}

#[test]
fn broadcast_values_that_change_are_refused() {
    type Set = fn(&mut BroadcastRecord);
    let cases: [(&str, Set); 16] = [
        ("toc", |r| r.toc.tow_s += 0.5),
        ("toc", |r| r.toc.week = u32::MAX),
        ("toc", |r| r.toc.tow_s = f64::NAN),
        ("toc", |r| r.toc.system = TimeScale::Utc),
        ("clock.toc_sow", |r| r.clock.toc_sow += 1.0),
        ("toe", |r| r.toe.week += 1),
        ("toe", |r| r.toe.tow_s += 0.5),
        ("satellite_id", |r| r.satellite_id.prn = 0),
        ("message", |r| {
            r.message = NavMessage::GalileoInav;
            r.stated.orbit5_field2 = None;
        }),
        ("elements.m0", |r| r.elements.m0 = f64::NAN),
        ("elements.toe_sow", |r| {
            r.elements.toe_sow = r.toe.tow_s + 1.0 / 3.0;
            r.toe.tow_s = r.elements.toe_sow;
        }),
        ("clock.af0", |r| r.clock.af0 = f64::INFINITY),
        ("sv_health", |r| r.sv_health = f64::NAN),
        ("sv_accuracy_m", |r| r.sv_accuracy_m = Some(f64::NAN)),
        ("fit_interval_s", |r| r.fit_interval_s = Some(10_000.0)),
        ("cnav", |r| r.cnav = Some(sample_cnav(r.toe))),
    ];
    let g01 = parse_nav(&nav_text(&g01_lines())).expect("G01")[0];
    for (field, set) in cases {
        let mut record = g01;
        set(&mut record);
        for version in WRITTEN_VERSIONS {
            // The week may be found wrong by way of the time it gives.
            let field = if field == "elements.toe_sow" {
                "toe"
            } else {
                field
            };
            assert_refused(version, NavItem::Ephemeris(record), field);
        }
    }
    let mut record = g01;
    record.issue_of_data = None;
    assert_refused(
        NavVersion::new(3, 4),
        NavItem::Ephemeris(record),
        "issue_of_data",
    );

    // The fit interval of a version that has a flag for one hour, and of QZSS.
    let mut record = g01;
    record.stated.orbit7_field2 = None;
    record.fit_interval_s = Some(3_600.0);
    assert_refused(
        NavVersion::new(3, 2),
        NavItem::Ephemeris(record),
        "fit_interval_s",
    );
    let read = write_and_read(
        &NavEntry::new(NavItem::Ephemeris(record)),
        &NavHeader::new(NavVersion::new(3, 4)),
    );
    let Ok(NavItem::Ephemeris(read)) = read.map(|entry| entry.item) else {
        panic!("one hour in 3.04");
    };
    assert_eq!(read.fit_interval_s, Some(3_600.0));
    let mut record = g01;
    record.satellite_id.system = GnssSystem::Qzss;
    record.message = NavMessage::QzssLnav;
    for (seconds, held) in [(7_200.0, true), (14_400.0, true), (21_600.0, false)] {
        record.fit_interval_s = Some(seconds);
        for version in WRITTEN_VERSIONS {
            let item = NavItem::Ephemeris(record);
            if held {
                let read = write_and_read(&NavEntry::new(item), &NavHeader::new(version));
                let Ok(NavItem::Ephemeris(read)) = read.map(|entry| entry.item) else {
                    panic!("{seconds} s in {version}");
                };
                assert_eq!(read.fit_interval_s, Some(seconds));
            } else {
                assert_refused(version, item, "fit_interval_s");
            }
        }
    }
}

fn sample_cnav(top: GnssWeekTow) -> CnavParameters {
    CnavParameters {
        adot_m_s: 0.0,
        delta_n0_dot_rad_s2: 0.0,
        top,
        ura_ed_index: 0,
        ura_ned0_index: 0,
        ura_ned1_index: 0,
        ura_ned2_index: 0,
        transmission_time_sow: 0.0,
        flags: None,
    }
}

#[test]
fn cnav_values_that_change_are_refused() {
    let mut text = String::from(V4_NAV_HEADER);
    text.push_str("> EPH G03 CNAV\n");
    push_owned_lines(&mut text, &cnav_lines("G03"));
    let base = parse_nav(&text).expect("CNAV")[0];
    type Set = fn(&mut BroadcastRecord, &mut CnavParameters);
    let cases: [(&str, Set); 11] = [
        ("issue_of_data", |r, _| {
            r.issue_of_data = Some(BroadcastIssue {
                issue: 5,
                message: NavMessage::GpsCnav,
            })
        }),
        ("week", |r, _| r.week += 1),
        ("fit_interval_s", |r, _| r.fit_interval_s = Some(10_800.0)),
        ("sv_accuracy_m", |r, _| r.sv_accuracy_m = Some(123.0)),
        ("sv_health", |r, _| r.sv_health = 63.0),
        ("cnav.ura_ed_index", |_, c| c.ura_ed_index = 16),
        ("cnav.ura_ned0_index", |_, c| c.ura_ned0_index = -17),
        ("cnav.ura_ned1_index", |_, c| c.ura_ned1_index = 8),
        ("cnav.ura_ned2_index", |_, c| c.ura_ned2_index = 8),
        ("cnav.top", |_, c| {
            c.top.tow_s = 1.0 / 3.0 * 1.0e6 + 1.0e-6 / 3.0
        }),
        ("cnav.top", |_, c| c.top.system = TimeScale::Gst),
    ];
    for (field, set) in cases {
        let mut record = base;
        let mut cnav = record.cnav.expect("cnav");
        set(&mut record, &mut cnav);
        record.cnav = Some(cnav);
        if field == "cnav.top" && cnav.top.system == TimeScale::Gpst {
            // A time of week rounds to the digits of its column.
            let version = NavHeader::new(NavVersion::new(4, 2));
            assert!(write_and_read(&NavEntry::new(NavItem::Ephemeris(record)), &version).is_ok());
            continue;
        }
        assert_refused(NavVersion::new(4, 2), NavItem::Ephemeris(record), field);
    }
}

/// In RINEX 3 the data-source word names the message of a Galileo record.
#[test]
fn a_galileo_word_that_names_another_message_is_refused_in_version_3() {
    let mut record = parse_nav(&nav_text(&e01_lines())).expect("E01")[0];
    record.message = NavMessage::GalileoInav;
    assert_refused(NavVersion::new(3, 4), NavItem::Ephemeris(record), "message");
    let entry = NavEntry::new(NavItem::Ephemeris(record));
    assert!(write_and_read(&entry, &NavHeader::new(NavVersion::new(4, 0))).is_ok());
    record.stated.orbit5_field2 = None;
    let entry = NavEntry::new(NavItem::Ephemeris(record));
    assert!(write_and_read(&entry, &NavHeader::new(NavVersion::new(3, 4))).is_ok());
}

/// Every record and frame of the fixtures, changed in one number, is written in its
/// file's version and reads back as the changed value.
#[test]
fn a_read_entry_with_one_change_is_written_and_reads_back() {
    for path in all_nav_fixture_paths() {
        let source = parse_nav_file(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut changed = source.clone();
        for entry in &mut changed.entries {
            match &mut entry.item {
                NavItem::Ephemeris(record) => record.clock.af0 = 1.25e-4,
                NavItem::Glonass(record) => record.clk_bias = 1.25e-4,
                NavItem::Sbas(record) => record.af0_s = 1.25e-7,
                NavItem::SystemTimeOffset(frame) => frame.a0_s = 1.25e-9,
                NavItem::EarthOrientation(frame) => frame.xp[0] = Some(0.125),
                NavItem::Ionosphere(frame) => {
                    // The values hold the coefficients: both have to change.
                    let place = usize::from(frame.message_token == "L1NV") * 3;
                    frame.values[place] = Some(1.25e-8);
                    match &mut frame.model {
                        IonosphereModel::Klobuchar { coefficients, .. } => {
                            coefficients.alpha[0] = 1.25e-8;
                        }
                        IonosphereModel::NequickG { coefficients, .. } => {
                            coefficients.ai0 = 1.25e-8;
                        }
                        IonosphereModel::Bdgim(alpha) => alpha[0] = 1.25e-8,
                    }
                }
                NavItem::Undecoded(_) => {}
            }
        }
        let written = encode_nav_file(&changed).unwrap_or_else(|e| panic!("{path}: {e}"));
        let read = parse_nav_file(&written).unwrap();
        assert_eq!(read.entries.len(), changed.entries.len(), "{path}");
        for (read, held) in read.entries.iter().zip(&changed.entries) {
            assert_eq!(read.item, held.item, "{path} line {}", held.line);
        }

        // The header likewise.
        let mut changed = source.clone();
        changed.header.comments.push("one more comment".to_string());
        let written = encode_nav_file(&changed).unwrap_or_else(|e| panic!("{path}: {e}"));
        let read = parse_nav_file(&written).unwrap();
        assert_eq!(read.header.comments, changed.header.comments, "{path}");
        assert_eq!(read.header.iono, changed.header.iono, "{path}");
        assert_eq!(read.header.leap_seconds, changed.header.leap_seconds);
        assert_eq!(read.header.other_records, changed.header.other_records);
        assert_eq!(
            read.header.time_system_corrections,
            changed.header.time_system_corrections
        );
    }
}

/// A file whose version is changed is written with every stated value, or refused.
#[test]
fn an_entry_moved_to_another_version_keeps_what_it_states_or_is_refused() {
    let mut kept = 0;
    let mut refused = 0;
    for path in all_nav_fixture_paths() {
        let source = parse_nav_file(&std::fs::read_to_string(path).unwrap()).unwrap();
        for version in WRITTEN_VERSIONS {
            let header = NavHeader::new(version);
            // A day of a mixed file has thousands of like records.
            for entry in source.entries.iter().step_by(7) {
                let read = match write_and_read(entry, &header) {
                    Ok(read) => read,
                    Err(_) => {
                        refused += 1;
                        continue;
                    }
                };
                kept += 1;
                match (&entry.item, &read.item) {
                    (NavItem::Ephemeris(held), NavItem::Ephemeris(read)) => {
                        let mut read = *read;
                        if matches!(held.satellite_id.system, GnssSystem::Gps | GnssSystem::Qzss) {
                            // The versions spell the fit interval differently.
                            read.stated.orbit7_field2 = held.stated.orbit7_field2;
                        }
                        assert_eq!(read, *held, "{path} line {} in {version}", entry.line);
                    }
                    (held, read) => {
                        assert_eq!(held, read, "{path} line {} in {version}", entry.line)
                    }
                }
            }
        }
    }
    assert!(kept > 1000 && refused > 100, "{kept} {refused}");
}

/// RINEX 2 states tenths of a second, and a record read from it is not restated in
/// version 3, whose reader would take its lines for no record.
#[test]
fn rinex_2_records_keep_tenths_of_a_second_and_are_formatted_for_version_3() {
    let mut record = parse_nav(&nav_text(&g01_lines())).expect("G01")[0];
    record.toc.tow_s += 0.5;
    record.clock.toc_sow += 0.5;
    let entry = NavEntry::new(NavItem::Ephemeris(record));
    let mut header = NavHeader::new(NavVersion::new(2, 11));
    header.satellite_system = None;
    let read = write_and_read(&entry, &header).expect("tenths in version 2");
    assert_eq!(read.item, entry.item);
    assert_refused(NavVersion::new(3, 4), entry.item, "toc");
    record.toc.tow_s += 0.03;
    record.clock.toc_sow += 0.03;
    assert_refused(NavVersion::new(2, 11), NavItem::Ephemeris(record), "toc");

    record = parse_nav(&nav_text(&g01_lines())).expect("G01")[0];
    let read = write_and_read(&NavEntry::new(NavItem::Ephemeris(record)), &header).expect("2.11");
    assert!(read.text[0].starts_with(" 1 20 "), "{}", read.text[0]);
    let moved = write_and_read(&read, &NavHeader::new(NavVersion::new(3, 4))).expect("3.04");
    assert!(moved.text[0].starts_with("G01 2020 "), "{}", moved.text[0]);
    assert_eq!(moved.item, NavItem::Ephemeris(record));

    // A two-digit year stands for one of a hundred.
    record.toc.week += 5_218;
    record.toe.week += 5_218;
    record.week += 5_218;
    assert_refused(NavVersion::new(2, 11), NavItem::Ephemeris(record), "toc");
}

#[test]
fn frames_that_change_are_refused() {
    let epoch = NavEpoch {
        year: 2026,
        month: 1,
        day: 4,
        hour: 0,
        minute: 0,
        second: 0.0,
    };
    let v4 = NavVersion::new(4, 0);
    let offset = SystemTimeOffset {
        satellite_id: GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap(),
        message_token: "LNAV".to_string(),
        reference_epoch: epoch,
        offset_code: "GPUT".to_string(),
        sbas_id: None,
        utc_id: Some("UTC(USNO)".to_string()),
        transmission_time_sow: 0.0,
        a0_s: 1.0e-9,
        a1_s_s: None,
        a2_s_s2: None,
    };
    let kept = write_and_read(
        &NavEntry::new(NavItem::SystemTimeOffset(offset.clone())),
        &NavHeader::new(v4),
    );
    assert_eq!(
        kept.expect("write").item,
        NavItem::SystemTimeOffset(offset.clone())
    );
    type Set = fn(&mut SystemTimeOffset);
    let cases: [(&str, Set); 7] = [
        ("reference_epoch", |f| f.reference_epoch.second = 0.5),
        ("offset_code", |f| f.offset_code = "G".repeat(19)),
        ("offset_code", |f| f.offset_code = String::new()),
        ("utc_id", |f| f.utc_id = Some("U".repeat(19))),
        ("message_token", |f| f.message_token = "LNAV X".to_string()),
        ("a0_s", |f| f.a0_s = f64::NAN),
        ("line break", |f| f.utc_id = Some("UTC\nX".to_string())),
    ];
    for (field, set) in cases {
        let mut frame = offset.clone();
        set(&mut frame);
        assert_refused(v4, NavItem::SystemTimeOffset(frame), field);
    }
    assert_refused(
        NavVersion::new(3, 5),
        NavItem::SystemTimeOffset(offset),
        "RINEX 4",
    );

    let orientation = EarthOrientation {
        satellite_id: GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap(),
        message_token: "CNVX".to_string(),
        reference_epoch: epoch,
        xp: [Some(0.1), None, None],
        yp: [Some(0.2), None, None],
        transmission_time_sow: 0.0,
        dut1: [Some(0.3), None, None],
    };
    let mut frame = orientation.clone();
    frame.yp[0] = None;
    assert_refused(v4, NavItem::EarthOrientation(frame), "yp");
    let mut frame = orientation;
    frame.dut1[1] = Some(f64::NAN);
    assert_refused(v4, NavItem::EarthOrientation(frame), "dut1");

    let values: Vec<Option<f64>> = (1..=8).map(|k| Some(f64::from(k) / 128.0)).collect();
    let four = |first: usize| core::array::from_fn(|k| values[first + k].unwrap());
    let ionosphere = IonosphereFrame {
        satellite_id: GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap(),
        message_token: "LNAV".to_string(),
        transmission_epoch: epoch,
        model: IonosphereModel::Klobuchar {
            coefficients: KlobucharAlphaBeta {
                alpha: four(0),
                beta: four(4),
            },
            region_code: None,
        },
        values,
    };
    let kept = write_and_read(
        &NavEntry::new(NavItem::Ionosphere(ionosphere.clone())),
        &NavHeader::new(v4),
    );
    assert_eq!(
        kept.expect("write").item,
        NavItem::Ionosphere(ionosphere.clone())
    );
    type SetIon = fn(&mut IonosphereFrame);
    let cases: [(&str, SetIon); 6] = [
        ("transmission_epoch", |f| f.transmission_epoch.second = 0.5),
        ("message_token", |f| f.message_token = "IFNV".to_string()),
        ("values", |f| f.values.truncate(7)),
        ("values", |f| f.values.extend([None, Some(1.0)])),
        ("model", |f| f.values[0] = Some(5.0e-8)),
        ("model", |f| {
            if let IonosphereModel::Klobuchar { region_code, .. } = &mut f.model {
                *region_code = Some(3.0);
            }
        }),
    ];
    for (field, set) in cases {
        let mut frame = ionosphere.clone();
        set(&mut frame);
        assert_refused(v4, NavItem::Ionosphere(frame), field);
    }
}

/// A block that is kept as text is written only where the version reads it as one block.
#[test]
fn undecoded_text_is_refused_where_it_is_no_block() {
    let block = |lines: &[&str]| {
        let mut entry = NavEntry::new(NavItem::Undecoded(UndecodedBlock {
            satellite: "G01".to_string(),
            message_token: None,
            reason: UndecodedReason::NotDecoded,
        }));
        entry.kind = NavEntryKind::Ephemeris;
        entry.text = lines.iter().map(|line| (*line).to_string()).collect();
        entry
    };
    let file = |version| NavFile::new(NavHeader::new(version));
    let (v3, v4) = (file(NavVersion::new(3, 4)), file(NavVersion::new(4, 0)));
    let frame = block(&["> EPH C01 CNV9", "C01 2026 01 04 00 00 00"]);
    assert!(v4.check_entry(&frame).is_ok());
    assert!(v3.check_entry(&frame).is_err());
    let record = block(&["G01 2026 01 04 00 00 00", "    broken"]);
    assert!(v3.check_entry(&record).is_ok());
    assert!(v4.check_entry(&record).is_err());
    assert!(v4.check_entry(&block(&[])).is_err());
}

#[test]
fn header_fields_that_change_are_refused() {
    type Set = fn(&mut NavHeader);
    let correction = || TimeSystemCorrection {
        code: "GPUT".to_string(),
        a0_s: 1.0e-9,
        a1_s_s: Some(2.0e-15),
        reference_time_s: Some(61_440.0),
        reference_week: Some(2_111.0),
        source: None,
        utc_id: None,
    };
    let cases: [(&str, Set); 16] = [
        ("file_type", |h| h.file_type = 'G'),
        ("version", |h| h.version = NavVersion::new(5, 0)),
        ("program", |h| {
            h.program = Some(crate::rinex_obs::PgmRunByDate {
                program: "a program with a long name".to_string(),
                run_by: String::new(),
                date: String::new(),
            })
        }),
        ("comments", |h| h.comments.push("c".repeat(61))),
        ("line break", |h| h.comments.push("a\nb".to_string())),
        ("iono_rows", |h| {
            h.iono_rows.push(HeaderIonoRow {
                label: "GPSA".to_string(),
                values: [Some(1.0e-8); 4],
                time_mark: None,
                satellite: None,
            });
            h.iono_rows.push(HeaderIonoRow {
                label: "GPSB".to_string(),
                values: [Some(1.0e5); 4],
                time_mark: None,
                satellite: None,
            });
        }),
        ("iono.beidou_bdgim", |h| {
            h.iono.beidou_bdgim = Some([1.0; 9])
        }),
        ("iono.galileo_disturbance_flags", |h| {
            h.iono.galileo_disturbance_flags = Some(1.0)
        }),
        ("iono.gps", |h| {
            h.iono.gps = Some(KlobucharAlphaBeta {
                alpha: [f64::NAN; 4],
                beta: [0.0; 4],
            })
        }),
        ("a0_s", |h| h.time_system_corrections[0].a0_s = f64::NAN),
        ("reference_time_s", |h| {
            h.time_system_corrections[0].reference_time_s = Some(0.123_456_789)
        }),
        ("reference_week", |h| {
            h.time_system_corrections[0].reference_week = Some(1_234_567.0)
        }),
        ("utc_id", |h| {
            h.time_system_corrections[0].utc_id = Some("123".to_string())
        }),
        ("leap_seconds", |h| {
            h.leap_seconds = Some(crate::rinex_obs::ObsLeapSeconds {
                current: 1_234_567,
                delta_future: None,
                week: None,
                day: None,
                time_system: None,
            })
        }),
        ("other_records", |h| {
            h.other_records
                .push(format!("{:<60}END OF HEADER", "early"))
        }),
        ("satellite_system", |h| h.satellite_system = Some('é')),
    ];
    let build = |set: Option<Set>| {
        let mut header = NavHeader::new(NavVersion::new(3, 4));
        header.comments.push("a comment, größer".to_string());
        header.time_system_corrections.push(correction());
        if let Some(set) = set {
            set(&mut header);
        }
        encode_nav_file(&NavFile::new(header.clone())).map(|text| (header, text))
    };
    let (header, text) = build(None).expect("a header that fits");
    let read = parse_nav_file(&text).expect("read").header;
    assert_eq!(read.comments, header.comments);
    assert_eq!(read.time_system_corrections, header.time_system_corrections);
    for (field, set) in cases {
        match build(Some(set)) {
            Err(NavWriteError::NotRepresentable { line: 0, reason }) => {
                assert!(reason.contains(field), "{field}: {reason}");
            }
            other => panic!("{field}: {other:?}"),
        }
    }
    // RINEX 2 has no column for the source of the UTC parameters.
    let mut header = NavHeader::new(NavVersion::new(2, 11));
    header.time_system_corrections.push(TimeSystemCorrection {
        source: Some("G05".to_string()),
        ..correction()
    });
    let refused = encode_nav_file(&NavFile::new(header)).expect_err("no column");
    assert!(refused.to_string().contains("source"), "{refused}");
}

/// Any number a caller sets, one that is not finite or an extreme one, is refused with the
/// name of its field or written so that it reads back, and never ends in a panic.
#[test]
fn every_number_is_refused_by_name_or_read_back() {
    const NOT_FINITE: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    const EXTREME: [f64; 9] = [
        f64::MAX,
        f64::MIN,
        f64::MIN_POSITIVE,
        -5.0e-324,
        1.0e100,
        9.999_999_999_999_999e99,
        -1.0e19,
        9.3e18,
        -0.5,
    ];
    let mut faults = Vec::new();
    let mut check = |name: &str, field: &str, value: f64, written: Result<(), NavWriteError>| {
        // Two fields that state the same are told apart by neither.
        let named = |reason: &str| field.split('|').any(|field| reason.contains(field));
        match written {
            Err(NavWriteError::NotRepresentable { reason, .. }) => {
                if !named(reason) {
                    faults.push(format!("{name} {field} = {value:e}: {reason}"));
                }
            }
            Ok(()) if value.is_finite() => {}
            Ok(()) => faults.push(format!("{name} {field} = {value:e} is written")),
        }
    };
    let entry = |item: NavItem, version| {
        let file = NavFile::new(NavHeader::new(version));
        let entry = NavEntry::new(item);
        let checked = file.check_entry(&entry);
        let written = write_and_read(&entry, &file.header).map(|_| ());
        assert_eq!(checked, written);
        written
    };
    let values = || NOT_FINITE.into_iter().chain(EXTREME);

    macro_rules! fields {
        ($kind:ty: $($field:literal => $($path:tt).+),* $(,)?) => {{
            let fields: Vec<(&str, fn(&mut $kind, f64))> =
                vec![$(($field, |t, v| t.$($path).+ = v)),*];
            fields
        }};
        ($kind:ty, some: $($field:literal => $($path:tt).+),* $(,)?) => {{
            let fields: Vec<(&str, fn(&mut $kind, f64))> =
                vec![$(($field, |t, v| t.$($path).+ = Some(v))),*];
            fields
        }};
    }

    // Keplerian records of every message.
    let mut records = vec![parse_nav(&nav_text(&g01_lines())).expect("G01")[0]];
    for path in all_nav_fixture_paths() {
        let text = std::fs::read_to_string(path).unwrap();
        for record in parse_nav(&text).unwrap_or_default() {
            if !records.iter().any(|held| held.message == record.message) {
                records.push(record);
            }
        }
    }
    assert!(records.len() >= 8, "{}", records.len());
    let mut broadcast = fields![BroadcastRecord:
        "sqrt_a" => elements.sqrt_a, "elements.e" => elements.e, "m0" => elements.m0,
        "delta_n" => elements.delta_n, "omega0" => elements.omega0, "i0" => elements.i0,
        "omega" => elements.omega, "omega_dot" => elements.omega_dot, "idot" => elements.idot,
        "cuc" => elements.cuc, "cus" => elements.cus, "crc" => elements.crc,
        "crs" => elements.crs, "cic" => elements.cic, "cis" => elements.cis,
        "toe" => elements.toe_sow, "af0" => clock.af0, "af1" => clock.af1, "af2" => clock.af2,
        "toc" => clock.toc_sow, "toc" => toc.tow_s, "toe" => toe.tow_s, "sv_health" => sv_health,
    ];
    broadcast.extend(fields![BroadcastRecord, some:
        "sv_accuracy_m" => sv_accuracy_m, "fit_interval_s" => fit_interval_s,
        "gps_tgd_s" => group_delays.gps_tgd_s,
        "galileo_bgd_e5a_e1_s" => group_delays.galileo_bgd_e5a_e1_s,
        "galileo_bgd_e5b_e1_s" => group_delays.galileo_bgd_e5b_e1_s,
        "beidou_tgd1_s" => group_delays.beidou_tgd1_s,
        "beidou_tgd2_s" => group_delays.beidou_tgd2_s,
        "cnav_isc_l1ca_s" => group_delays.cnav_isc_l1ca_s,
        "cnav_isc_l2c_s" => group_delays.cnav_isc_l2c_s,
        "cnav_isc_l5i5_s" => group_delays.cnav_isc_l5i5_s,
        "cnav_isc_l5q5_s" => group_delays.cnav_isc_l5q5_s,
        "cnav_isc_l1cd_s" => group_delays.cnav_isc_l1cd_s,
        "cnav_isc_l1cp_s" => group_delays.cnav_isc_l1cp_s,
        "orbit5_field2" => stated.orbit5_field2, "orbit5_field4" => stated.orbit5_field4,
        "orbit6_field4" => stated.orbit6_field4,
        "transmission_time_sow" => stated.transmission_time_sow,
        "orbit7_field2" => stated.orbit7_field2, "orbit7_field3" => stated.orbit7_field3,
        "orbit7_field4" => stated.orbit7_field4,
    ]);
    for record in &records {
        let versions: &[NavVersion] = if record.message.is_cnav_family() {
            &[NavVersion::new(4, 2)]
        } else {
            &[NavVersion::new(3, 4), NavVersion::new(4, 0)]
        };
        let name = format!("{:?}", record.message);
        for &version in versions {
            for &(field, set) in &broadcast {
                for value in values() {
                    let mut record = *record;
                    set(&mut record, value);
                    check(
                        &name,
                        field,
                        value,
                        entry(NavItem::Ephemeris(record), version),
                    );
                }
            }
            type SetCnav = fn(&mut CnavParameters, f64);
            let cnav: [(&str, SetCnav); 4] = [
                ("cnav.adot_m_s", |c, v| c.adot_m_s = v),
                ("cnav.delta_n0_dot_rad_s2", |c, v| c.delta_n0_dot_rad_s2 = v),
                ("cnav.transmission_time_sow", |c, v| {
                    c.transmission_time_sow = v
                }),
                ("cnav.top", |c, v| c.top.tow_s = v),
            ];
            if let Some(held) = record.cnav {
                for (field, set) in cnav {
                    for value in values() {
                        let mut held = held;
                        set(&mut held, value);
                        let record = BroadcastRecord {
                            cnav: Some(held),
                            ..*record
                        };
                        check(
                            &name,
                            field,
                            value,
                            entry(NavItem::Ephemeris(record), version),
                        );
                    }
                }
            }
        }
    }

    // GLONASS and SBAS records.
    let mut glonass = fields![GlonassRecord:
        "epoch_utc_j2000_s" => epoch_utc_j2000_s, "toe_utc_j2000_s" => toe_utc_j2000_s,
        "clk_bias" => clk_bias, "gamma_n" => gamma_n, "sv_health" => sv_health,
    ];
    glonass.extend(fields![GlonassRecord, some:
        "message_frame_time_s" => message_frame_time_s, "age_days" => age_days,
        "status_flags" => status_flags, "l1_l2_group_delay_field_s" => l1_l2_group_delay_field_s,
        "urai" => urai, "health_flags" => health_flags,
    ]);
    glonass.push(("pos_m", |r, v| r.pos_m[0] = v));
    glonass.push(("vel_m_s", |r, v| r.vel_m_s[1] = v));
    glonass.push(("acc_m_s2", |r, v| r.acc_m_s2[2] = v));
    let mut sbas = fields![SbasRecord:
        "af0_s" => af0_s, "af1_s_s" => af1_s_s, "health" => health, "epoch" => epoch.second,
    ];
    sbas.extend(fields![SbasRecord, some:
        "message_frame_time_s" => message_frame_time_s, "ura_m" => ura_m, "iodn" => iodn,
    ]);
    sbas.push(("pos_m", |r, v| r.pos_m[2] = v));
    sbas.push(("vel_m_s", |r, v| r.vel_m_s[0] = v));
    sbas.push(("acc_m_s2", |r, v| r.acc_m_s2[1] = v));
    for version in [
        NavVersion::new(3, 4),
        NavVersion::new(3, 5),
        NavVersion::new(4, 0),
    ] {
        for value in values() {
            for &(field, set) in &glonass {
                let mut record = one_glonass_record();
                set(&mut record, value);
                check(
                    "GLONASS",
                    field,
                    value,
                    entry(NavItem::Glonass(record), version),
                );
            }
            for &(field, set) in &sbas {
                let mut record = one_sbas_record();
                set(&mut record, value);
                check("SBAS", field, value, entry(NavItem::Sbas(record), version));
            }
        }
    }

    // The frames of RINEX 4.
    let v4 = NavVersion::new(4, 0);
    let gps = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    let epoch = NavEpoch {
        year: 2026,
        month: 1,
        day: 4,
        hour: 0,
        minute: 0,
        second: 0.0,
    };
    let offset = SystemTimeOffset {
        satellite_id: gps,
        message_token: "LNAV".to_string(),
        reference_epoch: epoch,
        offset_code: "GPUT".to_string(),
        sbas_id: None,
        utc_id: Some("UTC(USNO)".to_string()),
        transmission_time_sow: 0.0,
        a0_s: 1.0e-9,
        a1_s_s: None,
        a2_s_s2: None,
    };
    let mut offsets = fields![SystemTimeOffset:
        "reference_epoch" => reference_epoch.second,
        "transmission_time_sow" => transmission_time_sow, "a0_s" => a0_s,
    ];
    offsets.extend(fields![SystemTimeOffset, some: "a1_s_s" => a1_s_s, "a2_s_s2" => a2_s_s2]);
    let orientation = EarthOrientation {
        satellite_id: gps,
        message_token: "CNVX".to_string(),
        reference_epoch: epoch,
        xp: [Some(0.1), None, None],
        yp: [Some(0.2), None, None],
        transmission_time_sow: 0.0,
        dut1: [Some(0.3), None, None],
    };
    type SetOrientation = fn(&mut EarthOrientation, f64);
    let orientations: [(&str, SetOrientation); 8] = [
        ("reference_epoch", |f, v| f.reference_epoch.second = v),
        ("transmission_time_sow", |f, v| f.transmission_time_sow = v),
        ("xp", |f, v| f.xp[0] = Some(v)),
        ("xp", |f, v| f.xp[2] = Some(v)),
        ("yp", |f, v| f.yp[0] = Some(v)),
        ("yp", |f, v| f.yp[1] = Some(v)),
        ("dut1", |f, v| f.dut1[0] = Some(v)),
        ("dut1", |f, v| f.dut1[2] = Some(v)),
    ];
    let coefficients = KlobucharAlphaBeta {
        alpha: [1.0 / 128.0; 4],
        beta: [2.0; 4],
    };
    let ionosphere = IonosphereFrame {
        satellite_id: gps,
        message_token: "LNAV".to_string(),
        transmission_epoch: epoch,
        model: IonosphereModel::Klobuchar {
            coefficients,
            region_code: None,
        },
        values: coefficients
            .alpha
            .into_iter()
            .chain(coefficients.beta)
            .map(Some)
            .collect(),
    };
    type SetIonosphere = fn(&mut IonosphereFrame, f64);
    let ionospheres: [(&str, SetIonosphere); 4] = [
        ("transmission_epoch", |f, v| f.transmission_epoch.second = v),
        // Written from `values`, which `model` has to agree with.
        ("values|model", |f, v| f.values[0] = Some(v)),
        ("values|model", |f, v| f.values[7] = Some(v)),
        ("model", |f, v| {
            if let IonosphereModel::Klobuchar { coefficients, .. } = &mut f.model {
                coefficients.beta[1] = v;
            }
        }),
    ];
    for value in values() {
        for &(field, set) in &offsets {
            let mut frame = offset.clone();
            set(&mut frame, value);
            check(
                "STO",
                field,
                value,
                entry(NavItem::SystemTimeOffset(frame), v4),
            );
        }
        for (field, set) in orientations {
            let mut frame = orientation.clone();
            set(&mut frame, value);
            check(
                "EOP",
                field,
                value,
                entry(NavItem::EarthOrientation(frame), v4),
            );
        }
        for (field, set) in ionospheres {
            let mut frame = ionosphere.clone();
            set(&mut frame, value);
            check("ION", field, value, entry(NavItem::Ionosphere(frame), v4));
        }
    }

    // The header.
    const ZEROS: KlobucharAlphaBeta = KlobucharAlphaBeta {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };
    type SetHeader = fn(&mut NavHeader, f64);
    let headers: [(&str, SetHeader); 9] = [
        ("a0_s", |h, v| h.time_system_corrections[0].a0_s = v),
        ("a1_s_s", |h, v| {
            h.time_system_corrections[0].a1_s_s = Some(v)
        }),
        ("reference_time_s", |h, v| {
            h.time_system_corrections[0].reference_time_s = Some(v)
        }),
        ("reference_week", |h, v| {
            h.time_system_corrections[0].reference_week = Some(v)
        }),
        ("iono.gps", |h, v| {
            h.iono.gps.get_or_insert(ZEROS).alpha[0] = v
        }),
        ("iono.beidou", |h, v| {
            h.iono.beidou.get_or_insert(ZEROS).beta[3] = v
        }),
        ("iono.qzss", |h, v| {
            h.iono.qzss.get_or_insert(ZEROS).beta[0] = v
        }),
        ("iono.navic", |h, v| {
            h.iono.navic.get_or_insert(ZEROS).alpha[3] = v
        }),
        ("iono_rows", |h, v| {
            h.iono_rows = vec![HeaderIonoRow {
                label: "GAL".to_string(),
                values: [Some(v), None, None, None],
                time_mark: None,
                satellite: None,
            }]
        }),
    ];
    for version in [NavVersion::new(2, 11), NavVersion::new(3, 4)] {
        for (field, set) in headers {
            for value in values() {
                let mut header = NavHeader::new(version);
                header.time_system_corrections.push(TimeSystemCorrection {
                    code: "GPUT".to_string(),
                    a0_s: 0.0,
                    a1_s_s: Some(0.0),
                    reference_time_s: Some(0.0),
                    reference_week: Some(2_111.0),
                    source: None,
                    utc_id: None,
                });
                set(&mut header, value);
                let written = encode_nav_file(&NavFile::new(header)).map(|_| ());
                check("header", field, value, written);
            }
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

/// Files with random damage are still written back byte for byte, and an entry read from
/// one, formatted from its fields, reads back as itself or is refused.
#[test]
fn damaged_files_are_written_back_and_never_change_in_silence() {
    let small = |path: &&str| std::fs::metadata(path).unwrap().len() < 200_000;
    let texts: Vec<String> = all_nav_fixture_paths()
        .iter()
        .filter(|path| small(path))
        .map(|path| {
            let text = std::fs::read_to_string(path).unwrap();
            let lines: Vec<&str> = text.lines().take(160).collect();
            lines.join("\n")
        })
        .collect();
    assert!(texts.len() >= 3, "{}", texts.len());
    let mut state = 20_261_228_u64;
    let mut next = |below: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as usize % below
    };
    for round in 0..1_500 {
        let mut bytes = texts[round % texts.len()].clone().into_bytes();
        for _ in 0..=next(6) {
            let at = next(bytes.len());
            bytes[at] = b"0123456789 .-+eDGRECJIS>*\n\r"[next(27)];
        }
        let text = String::from_utf8(bytes).unwrap();
        let Ok(file) = parse_nav_file(&text) else {
            continue;
        };
        assert_eq!(encode_nav_file(&file).expect("a file as read"), text);
        for entry in &file.entries {
            if matches!(entry.item, NavItem::Undecoded(_)) {
                continue;
            }
            let built = NavEntry::new(entry.item.clone());
            let Ok(read) = write_and_read(&built, &file.header) else {
                continue;
            };
            let same = held::item_reads_back(&entry.item, &read.item);
            assert_eq!(same, Ok(()), "{text}");
        }
    }
}
