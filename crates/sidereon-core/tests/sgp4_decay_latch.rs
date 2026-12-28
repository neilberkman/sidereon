#[cfg(sidereon_repo_tests)]
use serde_json::Value;
use sidereon_core::astro::math::vec3::norm3;
#[cfg(sidereon_repo_tests)]
use sidereon_core::astro::omm;
#[cfg(sidereon_repo_tests)]
use sidereon_core::astro::sgp4::{parse_tle_file, OpsMode};
#[cfg(sidereon_repo_tests)]
use sidereon_core::astro::tle::TlePolicy;

use sidereon_core::astro::coverage::{
    look_angles_batch, station_coverage, try_access_counts, try_visible_mask,
};
use sidereon_core::astro::passes::{
    find_exact_passes, find_exact_passes_batch_parallel,
    find_exact_passes_batch_parallel_with_opsmode, find_exact_passes_batch_parallel_with_validity,
    find_exact_passes_batch_serial, find_exact_passes_batch_serial_with_opsmode,
    find_exact_passes_batch_serial_with_validity, find_exact_passes_for_satellite,
    find_exact_passes_for_satellite_with_validity, find_exact_passes_with_opsmode,
    find_exact_passes_with_validity, find_passes, find_passes_batch_parallel,
    find_passes_batch_serial, find_passes_for_satellite, ground_track, look_angle, look_angle_arc,
    look_angle_arc_at_instants, look_angle_arc_at_instants_with_validity, look_angle_at_instant,
    look_angle_at_instant_with_validity, look_angle_batch_at_instants_parallel,
    look_angle_batch_at_instants_parallel_with_validity, look_angle_batch_at_instants_serial,
    look_angle_batch_at_instants_serial_with_validity, look_angle_batch_parallel,
    look_angle_batch_serial, predict_passes, visible_from_constellation,
    visible_from_constellation_outcomes, visible_from_satellites, visible_from_satellites_outcomes,
    ConstellationMember, GroundStation, LookAngleError, PassFinderOptions, PassPredictionOptions,
    UtcInstant,
};
use sidereon_core::astro::sgp4::{
    DecayLatch, DecayLatchedError, ElementSet, Error as Sgp4Error, JulianDate, MinutesSinceEpoch,
    OpsMode as Sgp4OpsMode, Satellite,
};
use sidereon_core::astro::tca::{
    find_tca_candidates, find_tca_candidates_between_tles,
    screen_tca_candidates_from_tle_catalog_parallel, screen_tca_candidates_from_tle_catalog_serial,
    TcaError, TcaFinderOptions, TcaObject, TcaTle, TcaWindow,
};
use sidereon_core::astro::time::{Instant, JulianDateSplit, TimeScale, ValidityMode};
use sidereon_core::astro::tle;

// Space-Track SATCAT 55897 (perigee ~284 km, isimp = 0, high positive drag).
const SAT55897_L1: &str = "1 55897U 22151AAV 25058.12407234  .09435527  24934+0  44853-1 0  9999";
const SAT55897_L2: &str = "2 55897  98.5849 110.9278 0014449 269.2407  90.7207 15.92146194 26688";

const ISS_L1: &str = "1 25544U 98067A   25058.12407234  .00001614  00000-0  31745-4 0  9999";
const ISS_L2: &str = "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106";

#[test]
fn fresh_latch_reports_decay_past_rebound_while_plain_propagate_keeps_vallado_bits() {
    let sat = Satellite::from_tle(SAT55897_L1, SAT55897_L2).unwrap();

    // Direct far-post-decay queries: raw propagate rebounds to Ok (tens of thousands of km
    // at +4.78d and ~147 AU at +21.78d); a fresh latch must report Decayed.
    let jd_rebound_near = JulianDate(2_460_738.0, 0.402_272_233_7);
    let jd_rebound_far = JulianDate(2_460_755.0, 0.402_272_233_7);

    let raw_near = sat
        .propagate_jd(jd_rebound_near)
        .expect("raw SGP4 rebounds");
    let raw_far = sat
        .propagate_jd(jd_rebound_far)
        .expect("raw SGP4 rebounds far");
    assert!(norm3(raw_near.position) > 90_000.0);
    assert!(norm3(raw_far.position) > 2.0e10);

    // Fresh latch on +4.78d and +21.78d.
    let mut latch_near = DecayLatch::new();
    let err_near = sat
        .propagate_jd_with_decay_latch(jd_rebound_near, &mut latch_near)
        .expect_err("fresh latch reports decay at +4.78d");
    assert!(matches!(err_near, DecayLatchedError::Decayed { .. }));
    assert!(latch_near.first_failing_epoch().is_some());

    let mut latch_far = DecayLatch::new();
    let err_far = sat
        .propagate_jd_with_decay_latch(jd_rebound_far, &mut latch_far)
        .expect_err("fresh latch reports decay at +21.78d");
    assert!(matches!(err_far, DecayLatchedError::Decayed { .. }));

    // Epoch (t = 0) remains valid on the same latch after forward decay.
    let at_epoch = sat
        .propagate_with_decay_latch(MinutesSinceEpoch(0.0), &mut latch_near)
        .expect("epoch stays valid after forward decay");
    assert_eq!(at_epoch, sat.propagate(MinutesSinceEpoch(0.0)).unwrap());

    // Backward far-past-decay query on a fresh latch also rebounds in raw SGP4
    // (quartic tempa -> -inf for large negative t) and must report Decayed.
    let raw_bwd = sat
        .propagate(MinutesSinceEpoch(-7200.0))
        .expect("raw SGP4 rebounds backward");
    assert!(norm3(raw_bwd.position) > 60_000.0);

    let mut latch_bwd = DecayLatch::new();
    let err_bwd = sat
        .propagate_with_decay_latch(MinutesSinceEpoch(-7200.0), &mut latch_bwd)
        .expect_err("fresh latch reports backward decay at -5d");
    assert_eq!(
        err_bwd,
        DecayLatchedError::Decayed {
            first_failing_epoch: MinutesSinceEpoch(-7200.0),
            requested_epoch: MinutesSinceEpoch(-7200.0),
        }
    );
    assert_eq!(
        latch_bwd.first_failing_epoch(),
        Some(MinutesSinceEpoch(-7200.0))
    );

    // Further back (-10d) is latched against -5d; epoch (0.0) stays valid.
    assert_eq!(
        sat.propagate_with_decay_latch(MinutesSinceEpoch(-14400.0), &mut latch_bwd),
        Err(DecayLatchedError::Decayed {
            first_failing_epoch: MinutesSinceEpoch(-7200.0),
            requested_epoch: MinutesSinceEpoch(-14400.0),
        })
    );
    assert_eq!(
        sat.propagate_with_decay_latch(MinutesSinceEpoch(0.0), &mut latch_bwd)
            .expect("epoch stays valid after backward decay"),
        sat.propagate(MinutesSinceEpoch(0.0)).unwrap()
    );

    // Extreme finite times where t^4 overflows must also report Decayed cleanly.
    for huge in [1.0e100, -1.0e100] {
        let mut latch = DecayLatch::new();
        assert!(matches!(
            sat.propagate_with_decay_latch(MinutesSinceEpoch(huge), &mut latch),
            Err(DecayLatchedError::Decayed { .. })
        ));
    }

    // Plain propagate bits are unchanged after latch use.
    assert_eq!(
        sat.propagate_jd(jd_rebound_near)
            .unwrap()
            .position
            .map(f64::to_bits),
        raw_near.position.map(f64::to_bits)
    );
    assert_eq!(
        sat.propagate_jd(jd_rebound_far)
            .unwrap()
            .position
            .map(f64::to_bits),
        raw_far.position.map(f64::to_bits)
    );
}

#[test]
fn decay_latch_handles_both_drag_branches_and_both_bstar_signs() {
    // 1. Full drag branch (isimp = 0) with negative B*: quartic tempa still crosses
    // zero in both directions of time.
    let mut neg_full = tle::parse(SAT55897_L1, SAT55897_L2)
        .unwrap()
        .elements
        .to_element_set()
        .unwrap();
    neg_full.bstar = -neg_full.bstar;
    let sat_neg_full = Satellite::from_elements(&neg_full).unwrap();
    for t in [7200.0, -6880.61] {
        // Raw SGP4 rebounds to Ok at these times.
        assert!(sat_neg_full.propagate(MinutesSinceEpoch(t)).is_ok());
        let mut latch = DecayLatch::new();
        assert!(
            matches!(
                sat_neg_full.propagate_with_decay_latch(MinutesSinceEpoch(t), &mut latch),
                Err(DecayLatchedError::Decayed { .. })
            ),
            "full drag negative B* at t={t}"
        );
    }

    // 2. Simplified drag branch (isimp = 1, near-Earth perigee < 220 km):
    // tempa(t) = 1 - cc1 * t is linear. With positive B*, forward t past 1/cc1
    // crosses zero and rebounds, while backward t grows monotonically (not decayed).
    let simp_pos = ElementSet {
        epoch: JulianDate(2_460_733.5, 0.0),
        bstar: 0.05,
        mean_motion_dot: Some(0.0),
        mean_motion_double_dot: Some(0.0),
        eccentricity: 0.001,
        argument_of_perigee_deg: 90.0,
        inclination_deg: 51.6,
        mean_anomaly_deg: 0.0,
        mean_motion_rev_per_day: 16.3, // perigee ~187 km -> isimp = 1
        right_ascension_deg: 0.0,
        catalog_number: Some(99901),
        omm_epoch_days: None,
    };
    let sat_simp_pos = Satellite::from_elements(&simp_pos).unwrap();
    // Forward far past linear zero: raw propagate rebounds (or errors), latch reports Decayed.
    let t_fwd_rebound = MinutesSinceEpoch(10_000.0);
    let mut latch = DecayLatch::new();
    assert!(matches!(
        sat_simp_pos.propagate_with_decay_latch(t_fwd_rebound, &mut latch),
        Err(DecayLatchedError::Decayed { .. })
    ));
    // Backward: tempa = 1 + |cc1 * t| > 1, orbit is higher in the past, not decayed.
    let mut latch_b = DecayLatch::new();
    let bwd_pred = sat_simp_pos
        .propagate_with_decay_latch(MinutesSinceEpoch(-60.0), &mut latch_b)
        .expect("isimp=1 positive B* backward is not decayed");
    assert_eq!(
        bwd_pred,
        sat_simp_pos.propagate(MinutesSinceEpoch(-60.0)).unwrap()
    );

    // 3. Simplified drag branch (isimp = 1) with negative B*:
    // backward t past 1/cc1 < 0 crosses zero and must report Decayed, while forward t grows.
    let mut simp_neg = simp_pos;
    simp_neg.bstar = -0.05;
    let sat_simp_neg = Satellite::from_elements(&simp_neg).unwrap();
    let mut latch = DecayLatch::new();
    assert!(matches!(
        sat_simp_neg.propagate_with_decay_latch(MinutesSinceEpoch(-10_000.0), &mut latch),
        Err(DecayLatchedError::Decayed { .. })
    ));
    let mut latch_f = DecayLatch::new();
    let fwd_pred = sat_simp_neg
        .propagate_with_decay_latch(MinutesSinceEpoch(60.0), &mut latch_f)
        .expect("isimp=1 negative B* forward is not decayed");
    assert_eq!(
        fwd_pred,
        sat_simp_neg.propagate(MinutesSinceEpoch(60.0)).unwrap()
    );

    // 4. Deep-space simplified drag branch (method = 'd', isimp = 1):
    // period > 225 min -> isimp = 1; large positive B* still crosses tempa = 0 forward.
    let deep_space = ElementSet {
        epoch: JulianDate(2_460_733.5, 0.0),
        bstar: 100.0,
        mean_motion_dot: Some(0.0),
        mean_motion_double_dot: Some(0.0),
        eccentricity: 0.01,
        argument_of_perigee_deg: 0.0,
        inclination_deg: 55.0,
        mean_anomaly_deg: 0.0,
        mean_motion_rev_per_day: 2.0,
        right_ascension_deg: 0.0,
        catalog_number: Some(99902),
        omm_epoch_days: None,
    };
    let sat_ds = Satellite::from_elements(&deep_space).unwrap();
    let mut latch = DecayLatch::new();
    assert!(matches!(
        sat_ds.propagate_with_decay_latch(MinutesSinceEpoch(1.0e12), &mut latch),
        Err(DecayLatchedError::Decayed { .. })
    ));
}

#[test]
fn pass_finders_visibility_and_tca_reject_far_post_decay_rebound() {
    let sat = Satellite::from_tle(SAT55897_L1, SAT55897_L2).unwrap();
    let elements = tle::parse(SAT55897_L1, SAT55897_L2)
        .unwrap()
        .elements
        .to_element_set()
        .unwrap();
    let station = GroundStation {
        latitude_deg: 37.7749,
        longitude_deg: -122.4194,
        altitude_m: 10.0,
    };

    // SATCAT 55897 epoch is 2025-02-27T02:58:39.85Z; +5d..+6d is 2025-03-04..2025-03-05
    // and -6d..-5d is 2025-02-21..2025-02-22. Both are far past decay where raw SGP4 rebounds.
    let fwd_start = UtcInstant::from_utc(2025, 3, 4, 3, 0, 0, 0).unwrap();
    let fwd_end = UtcInstant::from_utc(2025, 3, 5, 3, 0, 0, 0).unwrap();
    let bwd_start = UtcInstant::from_utc(2025, 2, 21, 3, 0, 0, 0).unwrap();
    let bwd_end = UtcInstant::from_utc(2025, 2, 22, 3, 0, 0, 0).unwrap();

    for (start, end) in [(fwd_start, fwd_end), (bwd_start, bwd_end)] {
        let jd_start = JulianDate::from_unix_microseconds(start.unix_microseconds());
        let jd_end = JulianDate::from_unix_microseconds(end.unix_microseconds());
        // Confirm raw SGP4 rebounds to Ok at the window start.
        assert!(sat.propagate_jd(jd_start).is_ok());

        // Pass finders (default orbital-period scan and fixed-step/adaptive scans).
        assert_eq!(
            predict_passes(
                &elements,
                station,
                start,
                end,
                PassPredictionOptions::default()
            )
            .unwrap_err()
            .sgp4_code(),
            Some(6)
        );
        let mut fixed_opts = PassPredictionOptions::default();
        fixed_opts.step_seconds = 60;
        assert_eq!(
            predict_passes(&elements, station, start, end, fixed_opts)
                .unwrap_err()
                .sgp4_code(),
            Some(6)
        );
        assert_eq!(
            find_passes(&elements, station, start, end, PassFinderOptions::default())
                .unwrap_err()
                .sgp4_code(),
            Some(6)
        );
        assert_eq!(
            find_passes_for_satellite(&sat, station, start, end, PassFinderOptions::default())
                .unwrap_err()
                .sgp4_code(),
            Some(6)
        );
        let mut tol_opts = PassFinderOptions::default();
        tol_opts.time_tolerance_seconds = 1.0;
        assert_eq!(
            find_passes_for_satellite(&sat, station, start, end, tol_opts)
                .unwrap_err()
                .sgp4_code(),
            Some(6)
        );

        // Visibility helpers.
        let members = [ConstellationMember {
            catalog_number: "55897".to_string(),
            elements: elements.clone(),
        }];
        let ids = ["55897".to_string(), "25544".to_string()];
        let sats = [sat.clone(), Satellite::from_tle(ISS_L1, ISS_L2).unwrap()];
        for error in [
            visible_from_constellation(&members, station, start, -90.0).unwrap_err(),
            visible_from_satellites(&sats, &ids, station, start, -90.0).unwrap_err(),
        ] {
            assert_eq!(error.sgp4_code(), Some(6));
        }
        let outcomes = visible_from_satellites_outcomes(
            &sats,
            &ids,
            station,
            start,
            -90.0,
            ValidityMode::Strict,
        )
        .unwrap()
        .value;
        assert_eq!(outcomes[0].as_ref().unwrap_err().sgp4_code(), Some(6));
        assert_eq!(
            outcomes[1].as_ref().unwrap().as_ref(),
            visible_from_satellites(&sats[1..], &ids[1..], station, start, -90.0)
                .unwrap()
                .first()
        );
        let outcomes = visible_from_constellation_outcomes(
            &members,
            station,
            start,
            -90.0,
            ValidityMode::Strict,
        )
        .unwrap()
        .value;
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].as_ref().unwrap_err().sgp4_code(), Some(6));

        // Look angles, ground track, and coverage grid.
        assert_eq!(
            look_angle(&elements, station, start).unwrap_err(),
            LookAngleError::Propagate(Sgp4Error::Sgp4 { code: 6 })
        );
        assert_eq!(
            look_angle_arc(&sat, station, &[start]).unwrap_err(),
            LookAngleError::Propagate(Sgp4Error::Sgp4 { code: 6 })
        );
        assert_eq!(
            ground_track(&sat, &[start]).unwrap_err(),
            LookAngleError::Propagate(Sgp4Error::Sgp4 { code: 6 })
        );
        let grid = look_angles_batch(std::slice::from_ref(&sat), &[station], start);
        assert_eq!(
            grid[0][0].as_ref().unwrap_err(),
            &LookAngleError::Propagate(Sgp4Error::Sgp4 { code: 6 })
        );
        let decayed = LookAngleError::Propagate(Sgp4Error::Sgp4 { code: 6 });
        assert_eq!(try_visible_mask(&grid, -90.0), Err(decayed.clone()));
        assert_eq!(try_access_counts(&grid, -90.0), Err(decayed.clone()));
        assert_eq!(
            station_coverage(&grid, -90.0).unwrap()[0].failed,
            [(0, decayed)]
        );

        // Close-approach (TCA) search and catalog screening.
        let iss_sat = Satellite::from_tle(ISS_L1, ISS_L2).unwrap();
        let tca_opts = TcaFinderOptions::default();
        assert_eq!(
            find_tca_candidates(&sat, &iss_sat, jd_start, jd_end, tca_opts).unwrap_err(),
            TcaError::Propagate {
                object: TcaObject::Primary,
                source: Sgp4Error::Sgp4 { code: 6 },
            }
        );
        let decayed_tle = TcaTle::new(SAT55897_L1, SAT55897_L2);
        let iss_tle = TcaTle::new(ISS_L1, ISS_L2);
        let window = TcaWindow::new(jd_start, jd_end);
        assert_eq!(
            find_tca_candidates_between_tles(iss_tle, decayed_tle, window, tca_opts).unwrap_err(),
            TcaError::Propagate {
                object: TcaObject::Secondary,
                source: Sgp4Error::Sgp4 { code: 6 },
            }
        );
        assert_eq!(
            screen_tca_candidates_from_tle_catalog_serial(
                iss_tle,
                &[decayed_tle],
                window,
                50_000.0,
                tca_opts,
            )
            .unwrap_err(),
            TcaError::Propagate {
                object: TcaObject::Secondary,
                source: Sgp4Error::Sgp4 { code: 6 },
            }
        );
        assert_eq!(
            screen_tca_candidates_from_tle_catalog_parallel(
                iss_tle,
                &[decayed_tle],
                window,
                50_000.0,
                tca_opts,
            )
            .unwrap_err(),
            TcaError::Propagate {
                object: TcaObject::Secondary,
                source: Sgp4Error::Sgp4 { code: 6 },
            }
        );
    }
}

#[test]
fn exact_passes_and_look_angles_reject_far_post_decay_rebound() {
    let sat = Satellite::from_tle(SAT55897_L1, SAT55897_L2).unwrap();
    let elements = tle::parse(SAT55897_L1, SAT55897_L2)
        .unwrap()
        .elements
        .to_element_set()
        .unwrap();
    let iss_sat = Satellite::from_tle(ISS_L1, ISS_L2).unwrap();
    let iss_elements = tle::parse(ISS_L1, ISS_L2)
        .unwrap()
        .elements
        .to_element_set()
        .unwrap();
    let station = GroundStation {
        latitude_deg: 37.7749,
        longitude_deg: -122.4194,
        altitude_m: 10.0,
    };

    const UNIX_J2000_US: i128 = 946_728_000_000_000;
    let fwd_start = UtcInstant::from_utc(2025, 3, 4, 3, 0, 0, 0).unwrap();
    let fwd_end = UtcInstant::from_utc(2025, 3, 5, 3, 0, 0, 0).unwrap();
    let bwd_start = UtcInstant::from_utc(2025, 2, 21, 3, 0, 0, 0).unwrap();
    let bwd_end = UtcInstant::from_utc(2025, 2, 22, 3, 0, 0, 0).unwrap();

    let expected_look_err = LookAngleError::Propagate(Sgp4Error::Sgp4 { code: 6 });

    for (start, end) in [(fwd_start, fwd_end), (bwd_start, bwd_end)] {
        let jd_start = JulianDate::from_unix_microseconds(start.unix_microseconds());
        // Confirm raw SGP4 rebounds to a normal-looking finite state at window start.
        assert!(sat.propagate_jd(jd_start).is_ok());

        let inst_utc = Instant::from_nanos(
            TimeScale::Utc,
            (i128::from(start.unix_microseconds()) - UNIX_J2000_US) * 1_000,
        );
        let inst_tt = Instant::from_julian_date(
            TimeScale::Tt,
            JulianDateSplit {
                jd_whole: jd_start.0,
                fraction: jd_start.1 + 69.184 / 86_400.0,
            },
        );

        // Single exact look angles match the microsecond look_angle error.
        assert_eq!(
            look_angle(&elements, station, start).unwrap_err(),
            expected_look_err
        );
        for inst in [inst_utc, inst_tt] {
            assert_eq!(
                look_angle_at_instant(&elements, station, inst).unwrap_err(),
                expected_look_err
            );
            assert_eq!(
                look_angle_at_instant_with_validity(&elements, station, inst, ValidityMode::Strict)
                    .unwrap_err(),
                expected_look_err
            );
            assert_eq!(
                look_angle_arc_at_instants(&sat, station, &[inst]).unwrap_err(),
                expected_look_err
            );
            assert_eq!(
                look_angle_arc_at_instants_with_validity(
                    &sat,
                    station,
                    &[inst],
                    ValidityMode::Strict,
                )
                .unwrap_err(),
                expected_look_err
            );
        }

        // Batch exact look angles (serial and parallel) reject the decayed
        // satellite with the same error as the microsecond batch entry points
        // while keeping the non-decayed satellite intact.
        let sats = [sat.clone(), iss_sat.clone()];
        let legacy_serial = look_angle_batch_serial(&sats, station, &[start]);
        let legacy_parallel = look_angle_batch_parallel(&sats, station, &[start]);
        assert_eq!(legacy_serial[0].as_ref().unwrap_err(), &expected_look_err);
        assert_eq!(legacy_parallel[0].as_ref().unwrap_err(), &expected_look_err);

        for inst in [inst_utc, inst_tt] {
            let serial = look_angle_batch_at_instants_serial(&sats, station, &[inst]);
            let serial_v = look_angle_batch_at_instants_serial_with_validity(
                &sats,
                station,
                &[inst],
                ValidityMode::Strict,
            );
            let parallel = look_angle_batch_at_instants_parallel(&sats, station, &[inst]);
            let parallel_v = look_angle_batch_at_instants_parallel_with_validity(
                &sats,
                station,
                &[inst],
                ValidityMode::Strict,
            );
            assert_eq!(serial[0].as_ref().unwrap_err(), &expected_look_err);
            assert_eq!(serial_v[0].as_ref().unwrap_err(), &expected_look_err);
            assert_eq!(parallel[0].as_ref().unwrap_err(), &expected_look_err);
            assert_eq!(parallel_v[0].as_ref().unwrap_err(), &expected_look_err);
            assert!(serial[1].is_ok());
            assert_eq!(serial[1], parallel[1]);
        }

        // Exact pass finders (single, satellite, serial batch, parallel batch)
        // refuse the decayed satellite, matching microsecond find_passes.
        // Test default mask (0 deg), -89 deg (where any unrejected rebound is
        // above the mask), and positive time_tolerance_seconds.
        let mut low_mask_opts = PassFinderOptions::default();
        low_mask_opts.elevation_mask_deg = -89.0;
        let mut tol_opts = PassFinderOptions::default();
        tol_opts.time_tolerance_seconds = 1.0;

        for opts in [PassFinderOptions::default(), low_mask_opts, tol_opts] {
            assert_eq!(
                find_passes(&elements, station, start, end, opts)
                    .unwrap_err()
                    .sgp4_code(),
                Some(6)
            );
            assert_eq!(
                find_exact_passes(&elements, station, start, end, opts)
                    .unwrap_err()
                    .sgp4_code(),
                Some(6)
            );
            assert_eq!(
                find_exact_passes_with_opsmode(
                    &elements,
                    station,
                    start,
                    end,
                    opts,
                    Sgp4OpsMode::Improved,
                )
                .unwrap_err()
                .sgp4_code(),
                Some(6)
            );
            assert_eq!(
                find_exact_passes_with_validity(
                    &elements,
                    station,
                    start,
                    end,
                    opts,
                    Sgp4OpsMode::Improved,
                    ValidityMode::Strict,
                )
                .unwrap_err()
                .sgp4_code(),
                Some(6)
            );
            assert_eq!(
                find_exact_passes_for_satellite(&sat, station, start, end, opts)
                    .unwrap_err()
                    .sgp4_code(),
                Some(6)
            );
            assert_eq!(
                find_exact_passes_for_satellite_with_validity(
                    &sat,
                    station,
                    start,
                    end,
                    opts,
                    ValidityMode::Strict,
                )
                .unwrap_err()
                .sgp4_code(),
                Some(6)
            );

            let with_iss = opts.time_tolerance_seconds == 0.0 && opts.elevation_mask_deg >= 0.0;
            let batch_elems: Vec<ElementSet> = if with_iss {
                vec![elements.clone(), iss_elements.clone()]
            } else {
                vec![elements.clone()]
            };
            let legacy_batch_s = find_passes_batch_serial(&batch_elems, station, start, end, opts);
            let legacy_batch_p =
                find_passes_batch_parallel(&batch_elems, station, start, end, opts);
            assert_eq!(legacy_batch_s[0].as_ref().unwrap_err().sgp4_code(), Some(6));
            assert_eq!(legacy_batch_p[0].as_ref().unwrap_err().sgp4_code(), Some(6));

            let exact_batch_s =
                find_exact_passes_batch_serial(&batch_elems, station, start, end, opts);
            let exact_batch_s_op = find_exact_passes_batch_serial_with_opsmode(
                &batch_elems,
                station,
                start,
                end,
                opts,
                Sgp4OpsMode::Improved,
            );
            let exact_batch_s_v = find_exact_passes_batch_serial_with_validity(
                &batch_elems,
                station,
                start,
                end,
                opts,
                Sgp4OpsMode::Improved,
                ValidityMode::Strict,
            );
            let exact_batch_p =
                find_exact_passes_batch_parallel(&batch_elems, station, start, end, opts);
            let exact_batch_p_op = find_exact_passes_batch_parallel_with_opsmode(
                &batch_elems,
                station,
                start,
                end,
                opts,
                Sgp4OpsMode::Improved,
            );
            let exact_batch_p_v = find_exact_passes_batch_parallel_with_validity(
                &batch_elems,
                station,
                start,
                end,
                opts,
                Sgp4OpsMode::Improved,
                ValidityMode::Strict,
            );

            assert_eq!(exact_batch_s[0].as_ref().unwrap_err().sgp4_code(), Some(6));
            assert_eq!(
                exact_batch_s_op[0].as_ref().unwrap_err().sgp4_code(),
                Some(6)
            );
            assert_eq!(
                exact_batch_s_v[0].as_ref().unwrap_err().sgp4_code(),
                Some(6)
            );
            assert_eq!(exact_batch_p[0].as_ref().unwrap_err().sgp4_code(), Some(6));
            assert_eq!(
                exact_batch_p_op[0].as_ref().unwrap_err().sgp4_code(),
                Some(6)
            );
            assert_eq!(
                exact_batch_p_v[0].as_ref().unwrap_err().sgp4_code(),
                Some(6)
            );

            // Non-decayed ISS in the same batch still produces its passes.
            if with_iss {
                assert!(!exact_batch_s[1].as_ref().unwrap().is_empty());
                assert_eq!(exact_batch_s[1], exact_batch_p[1]);
            }
        }
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn non_decayed_catalog_satellites_are_never_refused_over_30_days_each_way() {
    let mut catalog: Vec<(String, Satellite)> = Vec::new();

    // 1. CelesTrak stations catalog (34 stations).
    let stations = parse_tle_file(include_str!("fixtures/celestrak/stations.tle"));
    assert!(stations.rejected.is_empty());
    for entry in stations.satellites {
        catalog.push((format!("stations:{}", entry.name), entry.satellite));
    }

    // 2. Constellation OMM JSON catalogs (GPS, Galileo, GLONASS, BeiDou, QZSS).
    for (label, text) in [
        (
            "gps",
            include_str!("fixtures/constellation/gps_ops_sample.json"),
        ),
        (
            "galileo",
            include_str!("fixtures/constellation/galileo_sample.json"),
        ),
        (
            "glonass",
            include_str!("fixtures/constellation/glonass_ops_sample.json"),
        ),
        (
            "beidou",
            include_str!("fixtures/constellation/beidou_sample.json"),
        ),
        (
            "qzss",
            include_str!("fixtures/constellation/qzss_sample.json"),
        ),
    ] {
        let arr = omm::parse_json_array(text).unwrap();
        for omm in arr.omms {
            let name = omm.object_name.clone().unwrap_or_default();
            catalog.push((
                format!("{label}:{name}"),
                Satellite::from_omm(&omm).unwrap(),
            ));
        }
    }

    // 3. Single-satellite OMM fixtures.
    for (label, text) in [
        ("25544", include_str!("fixtures/omm/25544.kvn")),
        ("24876", include_str!("fixtures/omm/24876.kvn")),
        ("28884", include_str!("fixtures/omm/28884.kvn")),
    ] {
        let omm = omm::parse_kvn(text).unwrap();
        catalog.push((format!("omm:{label}"), Satellite::from_omm(&omm).unwrap()));
    }

    // 4. Vallado verification catalog (33 satellites + small_drag).
    let verif: Value = serde_json::from_str(include_str!("sgp4_verification.json")).unwrap();
    for key in ["satellites", "small_drag"] {
        for rec in verif[key].as_array().unwrap() {
            let l1 = rec["line1"].as_str().unwrap();
            let l2 = rec["line2"].as_str().unwrap();
            let (sat, _) =
                Satellite::from_tle_with_policy(l1, l2, OpsMode::Improved, TlePolicy::Lenient)
                    .unwrap();
            catalog.push((format!("verif:{key}:{}", &l1[2..7]), sat));
        }
    }

    assert!(
        catalog.len() >= 110,
        "expected full fixture catalog, got {}",
        catalog.len()
    );

    // Step every 6 hours from -30 days to +30 days (241 epochs per satellite).
    let mut non_decayed_count = 0usize;
    let mut checked_epochs = 0usize;
    for (name, sat) in &catalog {
        // Check each direction independently from epoch 0: a satellite that never
        // produces a raw SGP4 error in [0, +30d] (or [-30d, 0]) must never be
        // refused by a fresh or walked DecayLatch in that direction, and every
        // state must match plain propagate bit for bit.
        for dir in [1.0_f64, -1.0_f64] {
            let mut raw_all_ok = true;
            for step in 0..=120 {
                let t = MinutesSinceEpoch(dir * step as f64 * 360.0);
                if sat.propagate(t).is_err() {
                    raw_all_ok = false;
                    break;
                }
            }
            if !raw_all_ok {
                continue;
            }
            non_decayed_count += 1;
            let mut walked_latch = DecayLatch::new();
            for step in 0..=120 {
                let t = MinutesSinceEpoch(dir * step as f64 * 360.0);
                let expected = sat.propagate(t).unwrap();
                let mut fresh_latch = DecayLatch::new();
                let got_fresh = sat
                    .propagate_with_decay_latch(t, &mut fresh_latch)
                    .unwrap_or_else(|e| panic!("{name} dir={dir} t={} fresh: {e}", t.0));
                let got_walked = sat
                    .propagate_with_decay_latch(t, &mut walked_latch)
                    .unwrap_or_else(|e| panic!("{name} dir={dir} t={} walked: {e}", t.0));
                assert_eq!(
                    got_fresh.position.map(f64::to_bits),
                    expected.position.map(f64::to_bits)
                );
                assert_eq!(
                    got_fresh.velocity.map(f64::to_bits),
                    expected.velocity.map(f64::to_bits)
                );
                assert_eq!(
                    got_walked.position.map(f64::to_bits),
                    expected.position.map(f64::to_bits)
                );
                assert_eq!(
                    got_walked.velocity.map(f64::to_bits),
                    expected.velocity.map(f64::to_bits)
                );
                checked_epochs += 1;
            }
        }
    }

    assert!(
        non_decayed_count >= 200,
        "non_decayed_count={non_decayed_count}"
    );
    assert!(checked_epochs >= 24_000, "checked_epochs={checked_epochs}");

    // Also confirm Vallado verification satellite 29141 (which rebounds in raw SGP4
    // in both directions) is caught as Decayed on a fresh latch at +2d and -3d.
    let sat29141 = catalog
        .iter()
        .find(|(name, _)| name == "verif:satellites:29141")
        .map(|(_, s)| s)
        .expect("verif 29141 present");
    for t in [2880.0, -4320.0] {
        assert!(sat29141.propagate(MinutesSinceEpoch(t)).is_ok());
        let mut latch = DecayLatch::new();
        assert!(matches!(
            sat29141.propagate_with_decay_latch(MinutesSinceEpoch(t), &mut latch),
            Err(DecayLatchedError::Decayed { .. })
        ));
    }
}

#[test]
fn a_serialized_latch_is_read_back_and_checked() {
    let sat = Satellite::from_tle(SAT55897_L1, SAT55897_L2).unwrap();
    let mut latch = DecayLatch::new();
    let read = |json: &str| serde_json::from_str::<DecayLatch>(json);
    assert_eq!(
        serde_json::to_string(&latch).unwrap(),
        r#"{"first_failing_epoch":null}"#
    );
    for minutes in [7200.0, -7200.0] {
        sat.propagate_with_decay_latch(MinutesSinceEpoch(minutes), &mut latch)
            .expect_err("decayed");
        let json = serde_json::to_string(&latch).unwrap();
        assert_eq!(read(&json).unwrap(), latch);
    }
    assert_eq!(
        serde_json::to_string(&latch).unwrap(),
        r#"{"first_failing_epoch":7200.0,"first_backward_failing_epoch":-7200.0}"#
    );

    // The element epoch itself belongs to the forward direction.
    assert_eq!(read("{}").unwrap(), DecayLatch::new());
    assert!(read(r#"{"first_failing_epoch":0.0}"#).is_ok());
    for (json, field) in [
        (r#"{"first_failing_epoch":-1.0}"#, "first_failing_epoch"),
        (
            r#"{"first_failing_epoch":null,"first_backward_failing_epoch":0.0}"#,
            "first_backward_failing_epoch",
        ),
        (
            r#"{"first_failing_epoch":5.0,"first_backward_failing_epoch":3.0}"#,
            "first_backward_failing_epoch",
        ),
    ] {
        let message = read(json).expect_err(json).to_string();
        assert!(
            message.starts_with(&format!("{field} must be finite")),
            "{message}"
        );
    }
}
