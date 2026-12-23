//! Continuity attestation over precise-ephemeris sample series.
//!
//! The arcs here are generated from a circular earth-fixed orbit model rather
//! than sampled from a product, so every expectation is a property of the input
//! this test constructed, not of a fixture that could drift.

use sidereon_core::astro::time::civil::split_julian_date_from_j2000_seconds;
use sidereon_core::astro::time::model::{Instant, InstantRepr, JulianDateSplit, TimeScale};
use sidereon_core::ephemeris::{
    assess_continuity, check_continuity, merge, untested_continuity_samples, ContinuityCheck,
    ContinuityDefect, ContinuityOptionRejection, ContinuityOptions, ContinuityOptionsError,
    EpochWindow, MergeOptions, OrbitClass, OrbitLimits, OrbitResidualTolerance,
    PreciseEphemerisSample, Sp3, SpeedBound, StencilExtent, UntestedContinuitySample,
    UntestedSampleReason, UnusableSampleReason,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

const GPS_A_M: f64 = 26_560_000.0;
const SAMPLE_INTERVAL_S: f64 = 300.0;

fn satellite(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid PRN")
}

fn epoch(j2000_seconds: f64) -> Instant {
    // Whole-second epochs: the sample axis snaps to whole seconds, so building
    // the split from an integer keeps the constructed arc exactly on the axis.
    let whole = j2000_seconds as i64;
    let (jd_whole, fraction) = split_julian_date_from_j2000_seconds(whole);
    Instant {
        scale: TimeScale::Gpst,
        repr: InstantRepr::JulianDate(
            JulianDateSplit::new(jd_whole, fraction).expect("valid split epoch"),
        ),
    }
}

/// A circular arc in the earth-fixed frame, inclined so the motion is not
/// degenerate in any one axis. Smooth and infinitely differentiable, so a clean
/// arc's hold-out residual is the interpolator's own error and nothing else.
fn arc_position_m(j2000_seconds: f64) -> [f64; 3] {
    // ~3 km/s earth-fixed, in the measured band for GNSS MEO.
    let rate_rad_s = 3_000.0 / GPS_A_M;
    let theta = rate_rad_s * j2000_seconds;
    let inclination = 55.0_f64.to_radians();
    [
        GPS_A_M * libm::cos(theta),
        GPS_A_M * libm::sin(theta) * libm::cos(inclination),
        GPS_A_M * libm::sin(theta) * libm::sin(inclination),
    ]
}

fn arc(prn: u8, start_j2000_s: f64, count: usize) -> Vec<PreciseEphemerisSample> {
    (0..count)
        .map(|index| {
            let t = start_j2000_s + index as f64 * SAMPLE_INTERVAL_S;
            PreciseEphemerisSample::new(satellite(prn), epoch(t), arc_position_m(t), None)
        })
        .collect()
}

fn options() -> ContinuityOptions {
    ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss)
}

#[test]
fn continuous_multi_day_arc_across_boundaries_attests() {
    // Start just before a year boundary so the arc crosses day, month, and year
    // rollovers in whatever civil calendar the epochs map to: 2025-12-30T00:00Z
    // in J2000 seconds, running four days at 5-minute sampling.
    let start = 819_244_800.0;
    let samples = arc(1, start, 4 * 288);

    let report = check_continuity(&samples, &options()).unwrap();

    assert!(
        report.attested(),
        "a smooth arc across day/month/year boundaries must attest, got {:?}",
        report.defects
    );
    assert_eq!(report.pairs_checked, 4 * 288 - 1);
    assert_eq!(report.residuals_checked, 4 * 288 - 2);
    assert_eq!(report.residuals_skipped, 0);
}

#[test]
fn synthetic_splice_is_reported_with_its_displacement_and_epoch_pair() {
    let start = 800_000_000.0;
    let count = 60;
    let splice_index = 30;
    let splice_m = 500.0;

    let mut samples = arc(1, start, count);
    // Offset the whole tail, exactly as a precedence switch to a contributor
    // whose arc sits 500 m away would.
    for sample in samples.iter_mut().skip(splice_index) {
        sample.position_ecef_m[0] += splice_m;
    }

    let report = check_continuity(&samples, &options()).unwrap();

    assert!(!report.attested(), "a 500 m splice must be reported");

    // The speed gate cannot see this - that is the whole reason the residual
    // check exists, and this pins it rather than leaving it as a claim.
    assert_eq!(
        report.defects_from(ContinuityCheck::SpeedBound).count(),
        0,
        "500 m over 300 s is ~1.7 m/s against a ~6 km/s bound; the gate must not fire"
    );

    let residuals: Vec<_> = report
        .defects_from(ContinuityCheck::HoldOutResidual)
        .collect();
    assert!(
        !residuals.is_empty(),
        "the hold-out residual check must catch the splice"
    );

    let splice_epoch = start + splice_index as f64 * SAMPLE_INTERVAL_S;
    let at_splice = residuals
        .iter()
        .find(|defect| match defect {
            ContinuityDefect::HoldOutResidual { epoch_j2000_s, .. } => {
                (*epoch_j2000_s - splice_epoch).abs() < 1.0
            }
            _ => false,
        })
        .expect("a violation at the spliced epoch");

    let ContinuityDefect::HoldOutResidual {
        residual_m,
        preceding_j2000_s,
        ..
    } = at_splice
    else {
        unreachable!("filtered to hold-out residuals")
    };

    // The residual at the boundary is a *fraction* of the splice, not the whole
    // of it, and that is the correct physics: the hold-out window straddles the
    // splice, so the predicted value is pulled by nodes from both arcs and the
    // residual is the blend. What matters is that it is the order of the splice
    // and far above tolerance - not that it equals the offset.
    assert!(
        *residual_m > splice_m / 5.0 && *residual_m < splice_m * 2.0,
        "residual {residual_m} m should be the order of the {splice_m} m splice"
    );
    assert!(
        (*preceding_j2000_s - (splice_epoch - SAMPLE_INTERVAL_S)).abs() < 1.0,
        "the report must bracket the offending pair"
    );

    // Localization: every violation sits within one interpolation window of the
    // splice. Deep inside either arc the samples agree with their neighbours
    // again, so a violation far from the boundary would mean the check smears.
    let window_span_s = 11.0 * SAMPLE_INTERVAL_S;
    for defect in &residuals {
        let ContinuityDefect::HoldOutResidual { epoch_j2000_s, .. } = defect else {
            unreachable!("filtered to hold-out residuals")
        };
        assert!(
            (*epoch_j2000_s - splice_epoch).abs() <= window_span_s,
            "violation at {epoch_j2000_s} is more than one window from the splice"
        );
    }
}

#[test]
fn a_metre_scale_splice_is_caught_while_the_speed_gate_stays_silent() {
    // The sensitivity claim, pinned at the scale that motivated the feature: a
    // 5 m offset is four orders of magnitude below anything a physical speed
    // bound can resolve, and the residual check must still find it.
    let start = 800_000_000.0;
    let splice_index = 25;
    let splice_m = 5.0;

    let mut samples = arc(1, start, 50);
    for sample in samples.iter_mut().skip(splice_index) {
        sample.position_ecef_m[2] += splice_m;
    }

    let options =
        ContinuityOptions::new(Some(SpeedBound::OrbitClass(OrbitClass::MeoGnss)), Some(1.0))
            .unwrap();
    let report = check_continuity(&samples, &options).unwrap();

    assert_eq!(
        report.defects_from(ContinuityCheck::SpeedBound).count(),
        0,
        "a 5 m splice is invisible to any physical speed bound, by design"
    );
    assert!(
        report
            .defects_from(ContinuityCheck::HoldOutResidual)
            .next()
            .is_some(),
        "the residual check must resolve a 5 m splice against a 1 m tolerance"
    );
}

#[test]
fn shuffled_input_produces_the_identical_verdict() {
    // The regression that matters most: ordering is the library's job. A caller
    // that hands over a shuffled sequence must get the same answer as one that
    // sorts first, or every other guarantee here is decorative.
    let start = 800_000_000.0;
    let mut samples = arc(1, start, 40);
    for sample in samples.iter_mut().skip(20) {
        sample.position_ecef_m[1] += 750.0;
    }

    let sorted_report = check_continuity(&samples, &options()).unwrap();

    // A deterministic shuffle: reverse, then interleave halves. No RNG, so a
    // failure here reproduces exactly.
    let mut shuffled: Vec<_> = samples.iter().rev().copied().collect();
    let half = shuffled.len() / 2;
    let (front, back) = shuffled.split_at(half);
    let interleaved: Vec<_> = front
        .iter()
        .zip(back.iter())
        .flat_map(|(a, b)| [*a, *b])
        .collect();
    shuffled = interleaved;

    let shuffled_report = check_continuity(&shuffled, &options()).unwrap();

    assert_eq!(
        sorted_report, shuffled_report,
        "shuffled input must produce a byte-identical report"
    );
    assert!(!sorted_report.attested(), "the splice must still be found");
}

#[test]
fn duplicate_epochs_are_their_own_defect_class_and_are_not_deduplicated() {
    let start = 800_000_000.0;
    let mut samples = arc(1, start, 20);
    let mut duplicate = samples[5];
    duplicate.position_ecef_m[2] += 3.0;
    samples.push(duplicate);

    let report = check_continuity(&samples, &options()).unwrap();

    let duplicates: Vec<_> = report
        .defects
        .iter()
        .filter(|defect| matches!(defect, ContinuityDefect::DuplicateEpoch { .. }))
        .collect();
    assert_eq!(duplicates.len(), 1, "one repeated epoch, one defect");

    let ContinuityDefect::DuplicateEpoch {
        occurrences,
        epoch_j2000_s,
        ..
    } = duplicates[0]
    else {
        unreachable!("filtered to duplicates")
    };
    assert_eq!(*occurrences, 2);
    assert!((*epoch_j2000_s - (start + 5.0 * SAMPLE_INTERVAL_S)).abs() < 1.0);
}

#[test]
fn single_sample_series_is_reported_rather_than_passing() {
    let samples = arc(1, 800_000_000.0, 1);

    let report = check_continuity(&samples, &options()).unwrap();

    assert!(
        !report.attested(),
        "a one-sample series is not an attestation of continuity"
    );
    assert!(report
        .defects
        .iter()
        .any(|defect| matches!(defect, ContinuityDefect::SingleSampleSeries { .. })));
}

#[test]
fn an_implausible_arc_still_fails_the_physical_gate() {
    // Proves the gate did not become permissive: a jump no orbit can perform.
    let start = 800_000_000.0;
    let mut samples = arc(1, start, 10);
    for sample in samples.iter_mut().skip(5) {
        sample.position_ecef_m[0] += 40_000_000.0;
    }

    let report = check_continuity(&samples, &options()).unwrap();

    let bound_defects: Vec<_> = report.defects_from(ContinuityCheck::SpeedBound).collect();
    assert!(
        !bound_defects.is_empty(),
        "a 40 000 km displacement in 300 s must break the physical bound"
    );

    let ContinuityDefect::SpeedBound {
        implied_speed_m_s,
        bound_m_s,
        interval_s,
        ..
    } = bound_defects[0]
    else {
        unreachable!("filtered to speed-bound defects")
    };
    assert!(implied_speed_m_s > bound_m_s);
    assert!(
        *interval_s > 0.0,
        "the comparison path cannot yield a non-positive interval"
    );
}

#[test]
fn the_class_bound_is_physical_and_clears_real_earth_fixed_motion() {
    // The measured band for GNSS MEO earth-fixed chord speed is 2757-3187 m/s
    // (GFZ ultra, G01, 300 s sampling). The bound must sit above it with room,
    // and must not be the inertial speed.
    let bound = OrbitClass::MeoGnss.max_earth_fixed_speed_m_s();
    assert!(
        bound > 3_187.0,
        "bound {bound} must clear measured earth-fixed motion"
    );
    assert!(
        bound > 3_874.0,
        "bound {bound} must also clear the inertial speed it is derived from"
    );
    assert!(bound < 10_000.0, "bound {bound} should stay meaningful");

    assert!(
        OrbitClass::Leo.max_earth_fixed_speed_m_s()
            > OrbitClass::MeoGnss.max_earth_fixed_speed_m_s(),
        "a LEO satellite moves faster than a MEO one"
    );
}

#[test]
fn each_satellite_is_checked_independently() {
    let start = 800_000_000.0;
    let mut samples = arc(1, start, 30);
    let mut second = arc(2, start, 30);
    for sample in second.iter_mut().skip(15) {
        sample.position_ecef_m[0] += 900.0;
    }
    samples.extend(second);

    let report = check_continuity(&samples, &options()).unwrap();

    assert!(!report.attested());
    assert!(
        report
            .defects
            .iter()
            .all(|defect| defect.satellite() == satellite(2)),
        "only the spliced satellite may be reported, got {:?}",
        report.defects
    );
}

#[test]
fn an_explicit_bound_overrides_the_class_bound() {
    let samples = arc(1, 800_000_000.0, 10);

    let strict = ContinuityOptions::new(Some(SpeedBound::ExplicitMaxSpeed(100.0)), None).unwrap();
    let report = check_continuity(&samples, &strict).unwrap();

    assert_eq!(
        report.defects_from(ContinuityCheck::SpeedBound).count(),
        samples.len() - 1,
        "an absurdly tight explicit bound must fire on every pair"
    );
    assert_eq!(report.residuals_checked, 0, "the residual check was off");
}

/// A published IGS final product must attest.
///
/// This is the check that keeps the tolerances honest: the synthetic arcs above
/// are smooth by construction, so only real published data proves the residual
/// tolerance is not tighter than the interpolator's own error on a real orbit
/// with real solar-radiation-pressure and eclipse dynamics in it.
#[test]
fn a_published_igs_final_product_attests() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let text = std::fs::read(&path).expect("read committed IGS fixture");
    let product = Sp3::parse(&text).expect("parse committed IGS fixture");

    let samples = product.precise_ephemeris_samples();
    assert!(!samples.is_empty(), "fixture must yield samples");

    let report = check_continuity(&samples, &options()).unwrap();

    assert!(
        report.attested(),
        "a published IGS final product must attest continuous, got {:?}",
        report.defects.iter().take(5).collect::<Vec<_>>()
    );
    assert!(
        report.residuals_checked > 1_000,
        "expected a substantial residual sample, got {}",
        report.residuals_checked
    );
}

/// The same published product, with one contributor's arc spliced in, must fail.
#[test]
fn a_published_product_with_a_splice_is_caught() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let text = std::fs::read(&path).expect("read committed IGS fixture");
    let product = Sp3::parse(&text).expect("parse committed IGS fixture");

    let mut samples = product.precise_ephemeris_samples();
    let target = samples[0].sat;
    let mut seen = 0usize;
    for sample in samples.iter_mut().filter(|s| s.sat == target) {
        seen += 1;
        if seen > 100 {
            sample.position_ecef_m[0] += 3.0;
        }
    }

    let report = check_continuity(&samples, &options()).unwrap();

    assert!(
        !report.attested(),
        "a 3 m splice in real data must be caught"
    );
    assert!(
        report
            .defects
            .iter()
            .all(|defect| defect.satellite() == target),
        "only the spliced satellite may be reported"
    );
}

/// No sample exceeds a NaN or infinite bound. With such a speed bound or
/// residual tolerance the check reported a spliced arc attested, a false pass,
/// so such options are refused by name wherever they arrive.
#[test]
fn a_bound_that_no_sample_can_exceed_is_refused_not_attested() {
    let mut samples = arc(1, 800_000_000.0, 50);
    for sample in samples.iter_mut().skip(25) {
        sample.position_ecef_m[2] += 5.0;
    }
    // The splice is found under a real tolerance.
    let control = check_continuity(
        &samples,
        &ContinuityOptions::new(None, Some(1.0)).expect("finite tolerance"),
    )
    .expect("valid options");
    assert!(!control.attested());

    let refused = |field: &'static str, value: f64, reason: ContinuityOptionRejection| {
        ContinuityOptionsError {
            field,
            value,
            reason,
        }
    };
    for (value, reason) in [
        (f64::NAN, ContinuityOptionRejection::NotFinite),
        (f64::INFINITY, ContinuityOptionRejection::NotFinite),
        (f64::NEG_INFINITY, ContinuityOptionRejection::NotFinite),
        (-1.0, ContinuityOptionRejection::Negative),
        (-1.0e-300, ContinuityOptionRejection::Negative),
    ] {
        // At construction.
        assert_eq!(
            ContinuityOptions::new(None, Some(value)),
            Err(refused("residual_tolerance_m", value, reason)),
            "{value}"
        );
        assert_eq!(
            ContinuityOptions::new(Some(SpeedBound::ExplicitMaxSpeed(value)), None),
            Err(refused("speed_bound", value, reason)),
            "{value}"
        );

        // And at entry, for a value set on the public fields afterwards.
        let mut tolerance = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
        tolerance.residual_tolerance_m = Some(value);
        assert_eq!(
            check_continuity(&samples, &tolerance),
            Err(refused("residual_tolerance_m", value, reason)),
            "{value}"
        );
        let mut speed = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
        speed.speed_bound = Some(SpeedBound::ExplicitMaxSpeed(value));
        assert_eq!(
            speed.validate(),
            Err(refused("speed_bound", value, reason)),
            "{value}"
        );
        assert_eq!(
            check_continuity(&samples, &speed),
            Err(refused("speed_bound", value, reason)),
            "{value}"
        );
    }

    // Zero is a bound: every movement exceeds a zero speed bound, and the
    // splice exceeds a zero residual tolerance.
    let zero = ContinuityOptions::new(Some(SpeedBound::ExplicitMaxSpeed(0.0)), Some(0.0))
        .expect("zero bounds");
    let report = check_continuity(&samples, &zero).expect("valid options");
    assert_eq!(
        report.defects_from(ContinuityCheck::SpeedBound).count(),
        report.pairs_checked
    );
    assert!(
        report
            .defects_from(ContinuityCheck::HoldOutResidual)
            .count()
            > 0
    );
    // Disabling a check is `None`, and remains allowed.
    assert!(ContinuityOptions::new(None, None).is_ok());
}

/// A sample no check can use was dropped without a trace, so a satellite
/// whose samples were all unusable was attested with nothing checked. Each
/// is reported with its index in the input and the reason.
#[test]
fn a_sample_no_check_can_use_is_reported_not_dropped() {
    let mut samples = arc(1, 800_000_000.0, 20);
    samples[7].position_ecef_m[1] = f64::NAN;
    samples[12].epoch = Instant {
        scale: TimeScale::Gpst,
        repr: InstantRepr::JulianDate(JulianDateSplit {
            jd_whole: f64::NAN,
            fraction: 0.0,
        }),
    };
    let report = check_continuity(&samples, &options()).expect("valid options");
    assert!(!report.attested());
    let unusable: Vec<(usize, Option<f64>, UnusableSampleReason)> = report
        .defects
        .iter()
        .filter_map(|defect| match defect {
            ContinuityDefect::UnusableSample {
                sat,
                sample_index,
                epoch_j2000_s,
                reason,
            } => {
                assert_eq!(*sat, satellite(1));
                Some((*sample_index, *epoch_j2000_s, *reason))
            }
            _ => None,
        })
        .collect();
    assert_eq!(unusable.len(), 2, "{unusable:?}");
    assert!(unusable.iter().any(|&(index, epoch, reason)| index == 7
        && epoch.is_some()
        && reason == UnusableSampleReason::NonFinitePosition));
    assert!(unusable.contains(&(12, None, UnusableSampleReason::EpochNotPlaced)));

    // A satellite whose every sample is unusable is reported, not attested.
    let mut all_unusable = arc(2, 800_000_000.0, 5);
    for sample in &mut all_unusable {
        sample.position_ecef_m[0] = f64::INFINITY;
    }
    let report = check_continuity(&all_unusable, &options()).expect("valid options");
    assert!(!report.attested());
    assert_eq!(report.pairs_checked, 0);
    assert_eq!(report.defects.len(), 5);
    assert!(report.defects.iter().all(|defect| matches!(
        defect,
        ContinuityDefect::UnusableSample {
            reason: UnusableSampleReason::NonFinitePosition,
            ..
        }
    )));
}

/// Earth-fixed samples of a Kepler orbit, in axes that turn at the rate the
/// interpolator uses, so that the only residual is the polynomial's error.
/// Perigee is passed `perigee_s` after the first sample.
fn kepler_arc(
    sat: GnssSatelliteId,
    (a_m, e, perigee_s): (f64, f64, f64),
    step_s: f64,
    count: usize,
) -> Vec<PreciseEphemerisSample> {
    let start = 800_000_000.0;
    let mean_motion = (3.986_004_418e14 / (a_m * a_m * a_m)).sqrt();
    (0..count)
        .map(|index| {
            let t = index as f64 * step_s;
            let mean = mean_motion * (t - perigee_s);
            let mut anomaly = mean;
            for _ in 0..60 {
                anomaly -=
                    (anomaly - e * libm::sin(anomaly) - mean) / (1.0 - e * libm::cos(anomaly));
            }
            let x = a_m * (libm::cos(anomaly) - e);
            let y = a_m * (1.0 - e * e).sqrt() * libm::sin(anomaly);
            let inclination = 55.0_f64.to_radians();
            let (yi, zi) = (y * libm::cos(inclination), y * libm::sin(inclination));
            let turn = 7.292_115_146_7e-5 * t;
            let (sin, cos) = (libm::sin(turn), libm::cos(turn));
            PreciseEphemerisSample::new(
                sat,
                epoch(start + t),
                [cos * x + sin * yi, cos * yi - sin * x, zi],
                None,
            )
        })
        .collect()
}

fn hold_out(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
) -> Vec<(f64, f64, f64)> {
    check_continuity(samples, options)
        .expect("valid options")
        .defects
        .iter()
        .filter_map(|defect| match defect {
            ContinuityDefect::HoldOutResidual {
                epoch_j2000_s,
                residual_m,
                tolerance_m,
                ..
            } => Some((*epoch_j2000_s, *residual_m, *tolerance_m)),
            _ => None,
        })
        .collect()
}

fn orbit_options(a_m: f64, e: f64) -> ContinuityOptions {
    let limits = OrbitLimits::new(a_m, e).expect("limits in range");
    ContinuityOptions::new(None, None)
        .expect("no bounds")
        .with_orbit_residual_tolerance(
            OrbitResidualTolerance::new().with_system(GnssSystem::Gps, limits),
        )
}

/// The bound itself, read back as the tolerance with a base of zero and a
/// factor of one, against its closed form at 50 digits. The code adds a relative
/// `1e-13` for its own rounding, so it is never below the exact value.
#[test]
fn the_interpolation_error_bound_matches_high_precision_values_from_above() {
    // semi-major axis, eccentricity, sample spacing, place of the held-out
    // sample among the nodes in node spacings, bound in meters.
    for (a_m, e, step_s, place, exact_m) in [
        (26_500_000.0, 0.0, 900.0, 4.5, 0.001_350_252_246_302_660_4),
        (26_500_000.0, 0.02, 900.0, 0.5, 5.598_541_683_165_204),
        (29_550_000.0, 0.005, 600.0, 5.5, 2.297_782_462_891_195e-5),
        (42_100_000.0, 0.09, 1800.0, 0.5, 567.798_714_093_855_3),
        (27_900_000.0, 0.17, 300.0, 1.5, 0.003_285_118_935_621_98),
        (26_500_000.0, 0.5, 300.0, 4.5, 62.945_978_254_986_14),
    ] {
        let mut samples = kepler_arc(satellite(1), (a_m, 0.0, 0.0), step_s, 40);
        for (index, sample) in samples.iter_mut().enumerate() {
            // Far from any orbit, so that every sample exceeds its tolerance.
            sample.position_ecef_m[2] += [0.0, 1.0e6, 3.0e6][index % 3];
        }
        let mut options = orbit_options(a_m, e);
        if let Some(tolerance) = options.orbit_residual_tolerance.as_mut() {
            tolerance.base_m = 0.0;
            tolerance.maximum_m = f64::MAX;
        }
        let report = check_continuity(&samples, &options).expect("valid options");
        let mut compared = 0;
        for defect in &report.defects {
            let ContinuityDefect::HoldOutResidual {
                epoch_j2000_s,
                tolerance_m,
                node_epochs_j2000_s,
                ..
            } = defect
            else {
                panic!("only residuals are checked: {defect:?}");
            };
            if (epoch_j2000_s - node_epochs_j2000_s[0]) / (2.0 * step_s) == place {
                compared += 1;
                assert!(
                    *tolerance_m >= exact_m * (1.0 - 1.0e-15)
                        && *tolerance_m <= exact_m * (1.0 + 2.0e-13),
                    "a {a_m} e {e}: {tolerance_m} against {exact_m}"
                );
            }
        }
        assert!(compared > 0, "a {a_m} e {e}: no sample at place {place}");
    }
}

/// On Kepler orbits every residual is below the bound of its own prediction,
/// at every place in the stencil, and the bound is not far above the largest.
#[test]
fn a_kepler_orbit_stays_within_the_interpolation_error_bound() {
    for (a_m, e, step_s) in [
        (26_560_000.0, 0.02, 1800.0),
        (26_560_000.0, 0.03, 900.0),
        (42_164_000.0, 0.09, 1800.0),
        (27_977_000.0, 0.17, 900.0),
        (29_600_000.0, 0.001, 1800.0),
    ] {
        let mut largest_ratio = 0.0_f64;
        for part in 0..12 {
            let arc = (a_m, e, f64::from(part) * 3_600.0);
            let samples = kepler_arc(satellite(1), arc, step_s, 60);
            let flat = ContinuityOptions::new(None, Some(0.0)).expect("zero tolerance");
            let mut options = orbit_options(a_m, e);
            if let Some(tolerance) = options.orbit_residual_tolerance.as_mut() {
                // Positions of 3e7 m carry a few 1e-9 m each, times the sum of
                // the eleven weights at the end of a stencil.
                tolerance.base_m = 1.0e-5;
                tolerance.maximum_m = f64::MAX;
            }
            assert_eq!(
                hold_out(&samples, &options),
                [],
                "a {a_m} e {e} step {step_s}"
            );
            // The same bound, read from a check that every sample fails.
            let mut shifted = samples.clone();
            for (index, sample) in shifted.iter_mut().enumerate() {
                sample.position_ecef_m[2] += [0.0, 1.0e9, 3.0e9][index % 3];
            }
            let bounds = hold_out(&shifted, &options);
            let residuals = hold_out(&samples, &flat);
            for (epoch_s, residual_m, _) in residuals {
                let bound = bounds.iter().find(|bound| bound.0 == epoch_s);
                let (_, _, tolerance_m) = bound.expect("every shifted sample is found");
                largest_ratio = largest_ratio.max(residual_m / (tolerance_m - 1.0e-5));
            }
        }
        assert!(
            (0.2..=1.0).contains(&largest_ratio),
            "a {a_m} e {e} step {step_s}: largest residual over bound {largest_ratio}"
        );
    }
}

/// A GPS-like orbit at 900 s. The flat meter flags unperturbed samples at the
/// ends of the run; the tolerance that follows the orbit does not judge them,
/// says so, and still finds a step of a meter in the middle.
#[test]
fn the_orbit_tolerance_separates_run_ends_from_steps_at_900_s() {
    let samples = kepler_arc(satellite(1), (26_560_000.0, 0.02, 2_000.0), 900.0, 96);
    let flat = ContinuityOptions::new(None, Some(1.0)).expect("flat tolerance");
    assert!(!hold_out(&samples, &flat).is_empty());

    let options = orbit_options(26_500_000.0, 0.03);
    let clean = check_continuity(&samples, &options).expect("valid options");
    assert!(!clean.attested(), "the run ends are not judged");
    assert_eq!(hold_out(&samples, &options), []);
    assert_eq!(clean.defects, []);
    assert_eq!(clean.residuals_checked + clean.residuals_skipped, 94);
    let untested = untested_continuity_samples(&samples, &options).expect("valid options");
    assert_eq!(untested.len(), clean.residuals_skipped);
    assert!(untested.len() >= 4 && untested.len() <= 12, "{untested:?}");
    assert!(untested
        .windows(2)
        .all(|p| p[0].epoch_j2000_s < p[1].epoch_j2000_s));
    for sample in &untested {
        assert_eq!(sample.sat, satellite(1));
        let from_start = sample.epoch_j2000_s - 800_000_000.0;
        assert!(from_start <= 6.0 * 900.0 || from_start >= 89.0 * 900.0);
        assert!(matches!(
            sample.reason,
            UntestedSampleReason::ToleranceAboveMaximum { tolerance_m } if tolerance_m > 1.0
        ));
    }

    let mut spliced = samples;
    for sample in spliced.iter_mut().skip(48) {
        sample.position_ecef_m[1] += 1.0;
    }
    assert_eq!(
        hold_out(&spliced, &flat)
            .iter()
            .filter(|d| (d.0 - 800_043_200.0).abs() < 9_000.0)
            .count(),
        0
    );
    let found = hold_out(&spliced, &options);
    assert!(
        found
            .iter()
            .any(|d| d.0 == 800_042_300.0 || d.0 == 800_043_200.0),
        "{found:?}"
    );
    assert!(found.iter().all(|d| d.1 > d.2 && d.2 < 1.0));
}

/// The positions as SP3 text of one satellite, from 2020-06-24 00:00 on.
fn sp3_of(samples: &[PreciseEphemerisSample], step_s: usize) -> Sp3 {
    let mut text = format!(
        "#dP2020  6 24  0  0  0.00000000 {:7} ORBIT IGS14 FIT  TST\n\
         ## 2111 259200.00000000 {step_s:5}.00000000 59024 0.0000000000000\n\
         +    1   G01\n\
         ++         0\n\
         %c M  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n\
         %f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         %i    0    0    0    0      0      0      0      0         0\n",
        samples.len()
    );
    for (index, sample) in samples.iter().enumerate() {
        let minutes = index * step_s / 60;
        let (hour, minute) = (minutes / 60, minutes % 60);
        let [x, y, z] = sample.position_ecef_m.map(|metres| metres / 1.0e3);
        text.push_str(&format!(
            "*  2020  6 24 {hour:2} {minute:2}  0.00000000\n\
             PG01{x:14.6}{y:14.6}{z:14.6}{:14.6}\n",
            10.0
        ));
    }
    text.push_str("EOF\n");
    Sp3::parse(text.as_bytes()).expect("constructed product parses")
}

/// A sample whose tolerance is above the largest one, with a residual below its
/// tolerance, is neither a defect nor a pass: the series is not attested and a
/// window that rests on the sample is refused, alone and in a merge.
#[test]
fn a_series_too_coarse_for_the_orbit_tolerance_is_not_attested() {
    let too_coarse = |sample: &UntestedContinuitySample| {
        matches!(
            sample.reason,
            UntestedSampleReason::ToleranceAboveMaximum { .. }
        )
    };
    let options = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
    let mut merge_options = MergeOptions::default();
    merge_options.verify_continuity = Some(options.clone());

    // At 1800 s not one sample passes, with a step of 50 m or without.
    for step_m in [0.0, 50.0] {
        let mut samples = kepler_arc(satellite(1), (26_560_000.0, 0.02, 0.0), 1800.0, 48);
        for sample in samples.iter_mut().skip(24) {
            sample.position_ecef_m[0] += step_m;
        }
        let product = sp3_of(&samples, 1800);
        let samples = product.precise_ephemeris_samples();
        let assessment = assess_continuity(&samples, &options).expect("valid options");
        let report = &assessment.report;
        assert_eq!(check_continuity(&samples, &options).as_ref(), Ok(report));
        assert_eq!(report.defects, []);
        assert!(!report.attested());
        assert!(!assessment.attested());
        assert_eq!(
            (report.residuals_checked, report.residuals_skipped),
            (0, 46)
        );
        assert_eq!(
            assessment
                .untested
                .iter()
                .map(|sample| sample.epoch_j2000_s)
                .collect::<Vec<_>>(),
            product.epochs_j2000_seconds()[1..47]
        );
        assert!(assessment.untested.iter().all(too_coarse));

        let (combined, merged_report) =
            merge(&[product.clone(), product.clone()], &merge_options).expect("inputs combine");
        let continuity = merged_report.continuity.expect("continuity requested");
        assert!(!continuity.attested());
        assert_eq!(&continuity.report, report);
        assert_eq!(continuity.violations, []);
        assert_eq!(continuity.untested(), assessment.untested);
        let middle = combined.epochs_j2000_seconds()[20] + 60.0;
        let window = EpochWindow::new(middle, middle).expect("window");
        let verdict = continuity.verdict_for_window(window);
        assert!(!verdict.accepted());
        assert!(verdict.influencing_defects.is_empty());
        assert_eq!(continuity.untested_influencing(window).len(), 11);
        let stencil = StencilExtent::for_sp3(&combined).expect("stencil");
        assert!(!assessment.verdict_for_window(window, stencil).accepted());
        assert!(!report.verdict_for_window(window, stencil).accepted());
    }

    // At 900 s the samples near the ends cannot be judged. A window away from
    // them is accepted, one that uses them is refused.
    let product = sp3_of(
        &kepler_arc(satellite(1), (26_560_000.0, 0.02, 2_000.0), 900.0, 96),
        900,
    );
    let assessment =
        assess_continuity(&product.precise_ephemeris_samples(), &options).expect("valid options");
    let (combined, merged_report) =
        merge(&[product.clone(), product], &merge_options).expect("inputs combine");
    let continuity = merged_report.continuity.expect("continuity requested");
    assert!(!continuity.attested());
    assert_eq!(continuity.violations, []);
    let stencil = StencilExtent::for_sp3(&combined).expect("stencil");
    let epochs = combined.epochs_j2000_seconds();
    for (index, accepted) in [(48, true), (0, false), (94, false)] {
        let window = EpochWindow::new(epochs[index] + 60.0, epochs[index] + 60.0).expect("window");
        assert_eq!(
            continuity.verdict_for_window(window).accepted(),
            accepted,
            "merge, epoch {index}"
        );
        assert_eq!(
            assessment.verdict_for_window(window, stencil).accepted(),
            accepted,
            "series, epoch {index}"
        );
        // The report alone does not say where the samples are.
        assert!(!continuity
            .report
            .verdict_for_window(window, stencil)
            .accepted());
    }
}

/// A residual above its tolerance is a finding also where the tolerance is above
/// the largest one, because no orbit within the limits leaves it.
#[test]
fn a_residual_above_a_tolerance_too_wide_for_a_pass_is_reported() {
    let options = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
    // 100 km at 1800 s, 1 km at the second sample of a run at 900 s.
    for (step_s, count, index, error_m) in [(1800.0, 48, 24, 1.0e5), (900.0, 96, 1, 1.0e3)] {
        let mut samples = kepler_arc(satellite(1), (26_560_000.0, 0.02, 0.0), step_s, count);
        samples[index].position_ecef_m[0] += error_m;
        let assessment = assess_continuity(&samples, &options).expect("valid options");
        let epoch_s = 800_000_000.0 + index as f64 * step_s;
        assert!(
            assessment.report.defects.iter().any(|defect| matches!(
                defect,
                ContinuityDefect::HoldOutResidual { epoch_j2000_s, residual_m, tolerance_m, .. }
                    if *epoch_j2000_s == epoch_s && *tolerance_m > 1.0 && residual_m > tolerance_m
            )),
            "{step_s}: {:?}",
            assessment.report.defects
        );
        assert!(assessment
            .untested
            .iter()
            .all(|sample| sample.epoch_j2000_s != epoch_s));
    }
}

/// Limits of a satellite come before those of its system, those before the
/// built-in ones, and a satellite without any is counted as untested.
#[test]
fn satellites_without_orbit_limits_are_not_passed() {
    let sat = satellite(7);
    let samples = kepler_arc(sat, (26_560_000.0, 0.01, 0.0), 300.0, 40);
    let circular = OrbitLimits::new(26_500_000.0, 0.01).expect("limits in range");
    let judged = |tolerance: OrbitResidualTolerance| {
        let options = ContinuityOptions::new(None, None)
            .expect("no bounds")
            .with_orbit_residual_tolerance(tolerance);
        let assessment = assess_continuity(&samples, &options).expect("valid options");
        let report = &assessment.report;
        assert_eq!(report.defects, []);
        assert_eq!(report.attested(), report.residuals_skipped == 0);
        (
            report.residuals_checked,
            report.residuals_skipped,
            assessment.untested.first().map(|sample| sample.reason),
        )
    };
    assert_eq!(judged(OrbitResidualTolerance::new()), (38, 0, None));
    let none = OrbitResidualTolerance::new()
        .without_built_in_limits()
        .with_system(GnssSystem::Galileo, circular);
    assert_eq!(
        judged(none.clone()),
        (0, 38, Some(UntestedSampleReason::NoOrbitLimits))
    );

    // An axis of 7000 km leaves a bound no GNSS sample can be judged with.
    let low = OrbitLimits::new(7_000_000.0, 0.5).expect("limits in range");
    let system = OrbitResidualTolerance::new().with_system(GnssSystem::Gps, low);
    assert!(matches!(
        judged(system.clone()),
        (
            0,
            38,
            Some(UntestedSampleReason::ToleranceAboveMaximum { .. })
        )
    ));
    assert_eq!(judged(system.with_satellite(sat, circular)), (38, 0, None));

    // The default options do not judge an SBAS satellite either.
    let sbas = GnssSatelliteId::new(GnssSystem::Sbas, 33).expect("valid satellite id");
    let samples = kepler_arc(sbas, (42_164_000.0, 0.0, 0.0), 300.0, 40);
    let options = ContinuityOptions::for_orbit_class(OrbitClass::Geosynchronous);
    let report = check_continuity(&samples, &options).expect("valid options");
    assert_eq!(report.defects, []);
    assert_eq!(report.residuals_skipped, 38);
    assert!(!report.attested());
}

/// The limits of the default tolerance.
#[test]
fn the_built_in_limits_are_those_of_the_constellations() {
    let limits = |token: &str| {
        let sat: GnssSatelliteId = token.parse().expect("satellite token");
        OrbitLimits::built_in(sat)
            .map(|limits| (limits.min_semi_major_axis_m, limits.max_eccentricity))
    };
    for (token, expected) in [
        ("G01", Some((26_500_000.0, 0.03))),
        ("R24", Some((25_450_000.0, 0.01))),
        ("E13", Some((29_550_000.0, 0.005))),
        ("E14", Some((27_900_000.0, 0.17))),
        ("E18", Some((27_900_000.0, 0.17))),
        ("C05", Some((42_100_000.0, 0.015))),
        ("C06", Some((27_850_000.0, 0.01))),
        ("C13", Some((27_850_000.0, 0.01))),
        ("C58", Some((27_850_000.0, 0.01))),
        ("C59", Some((42_100_000.0, 0.015))),
        ("J02", Some((42_100_000.0, 0.09))),
        ("S33", None),
        ("I02", None),
    ] {
        assert_eq!(limits(token), expected, "{token}");
    }
    let options = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
    assert_eq!(options.residual_tolerance_m, None);
    assert_eq!(
        options.orbit_residual_tolerance,
        Some(OrbitResidualTolerance::new())
    );
}

/// An inclined geosynchronous orbit stays within the bound of the MEO limits its
/// BeiDou number has.
#[test]
fn a_geosynchronous_beidou_orbit_passes_with_the_meo_limits() {
    let sat = GnssSatelliteId::new(GnssSystem::BeiDou, 13).expect("valid satellite id");
    for step_s in [300.0, 900.0, 1800.0] {
        let samples = kepler_arc(sat, (42_164_000.0, 0.015, 9_000.0), step_s, 90);
        let options = ContinuityOptions::for_orbit_class(OrbitClass::Geosynchronous);
        let report = check_continuity(&samples, &options).expect("valid options");
        assert_eq!(report.defects, [], "{step_s}");
    }
}

/// A flat tolerance the caller states judges every sample as stated, also when
/// it is set on the default options.
#[test]
fn a_stated_flat_tolerance_is_used_as_stated() {
    let mut samples = kepler_arc(satellite(1), (26_560_000.0, 0.0, 0.0), 300.0, 60);
    for sample in samples.iter_mut().skip(30) {
        sample.position_ecef_m[1] += 4.0;
    }
    let default = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss);
    assert!(!hold_out(&samples, &default).is_empty());
    for flat_m in [1.0, 10.0] {
        let mut stated = default.clone();
        stated.residual_tolerance_m = Some(flat_m);
        let found = hold_out(&samples, &stated);
        assert_eq!(found.is_empty(), flat_m == 10.0);
        assert!(found.iter().all(|defect| defect.2 == flat_m));
        assert_eq!(
            check_continuity(&samples, &stated)
                .expect("valid options")
                .residuals_checked,
            58
        );
    }
    // A tolerance that follows the orbit, stated later, replaces it.
    let mut flat = default.clone();
    flat.residual_tolerance_m = Some(10.0);
    assert_eq!(
        flat.with_orbit_residual_tolerance(OrbitResidualTolerance::new()),
        default
    );
}

/// The first or last sample of a run beside a gap can lie outside the nodes of
/// its own prediction. That extrapolation says nothing about the sample, so it is
/// counted as skipped, whatever the tolerance.
#[test]
fn a_sample_outside_the_nodes_of_its_prediction_is_not_judged() {
    // One sample, a gap of nine hours, then a run: the first sample of the run
    // is held out while the lone one is kept. The same mirrored in time.
    for (removed, outside) in [(1..37, 37.0), (43..79, 42.0)] {
        // Perigee, where the polynomial misses most, is at the sample outside.
        let orbit = (26_560_000.0, 0.01, outside * 900.0);
        let mut samples = kepler_arc(satellite(1), orbit, 900.0, 80);
        samples.drain(removed);
        let epoch_s = 800_000_000.0 + outside * 900.0;

        let flat = ContinuityOptions::new(None, Some(2.0)).expect("flat tolerance");
        let mut wide = orbit_options(26_500_000.0, 0.01);
        if let Some(tolerance) = wide.orbit_residual_tolerance.as_mut() {
            tolerance.maximum_m = f64::MAX;
        }
        for options in [flat, wide] {
            let assessment = assess_continuity(&samples, &options).expect("valid options");
            assert_eq!(assessment.report.defects, []);
            assert!(!assessment.attested());
            assert_eq!(assessment.report.residuals_checked, samples.len() - 3);
            assert_eq!(assessment.report.residuals_skipped, 1);
            let untested = untested_continuity_samples(&samples, &options).expect("valid options");
            assert_eq!(untested, assessment.untested);
            assert_eq!(untested.len(), 1);
            assert_eq!(untested[0].epoch_j2000_s, epoch_s);
            assert_eq!(untested[0].reason, UntestedSampleReason::OutsideNodes);
        }
    }
}

#[test]
fn an_orbit_tolerance_out_of_range_is_refused() {
    use ContinuityOptionRejection::{Negative, NotFinite, OutOfRange};
    let refused = |field: &'static str, value: f64, reason| ContinuityOptionsError {
        field,
        value,
        reason,
    };
    for (a_m, e, error) in [
        (0.0, 0.0, refused("min_semi_major_axis_m", 0.0, OutOfRange)),
        (-1.0, 0.0, refused("min_semi_major_axis_m", -1.0, Negative)),
        (
            f64::NAN,
            0.0,
            refused("min_semi_major_axis_m", f64::NAN, NotFinite),
        ),
        (2.6e7, 1.0, refused("max_eccentricity", 1.0, OutOfRange)),
        (2.6e7, -0.1, refused("max_eccentricity", -0.1, Negative)),
        (
            2.6e7,
            f64::INFINITY,
            refused("max_eccentricity", f64::INFINITY, NotFinite),
        ),
    ] {
        assert_eq!(OrbitLimits::new(a_m, e), Err(error));
        // Also when the fields are set afterwards.
        let mut limits = OrbitLimits::new(2.6e7, 0.0).expect("limits in range");
        limits.min_semi_major_axis_m = a_m;
        limits.max_eccentricity = e;
        let options = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss)
            .with_orbit_residual_tolerance(
                OrbitResidualTolerance::new().with_satellite(satellite(1), limits),
            );
        assert_eq!(check_continuity(&[], &options), Err(error));
        assert_eq!(untested_continuity_samples(&[], &options), Err(error));
    }
    for (base_m, bound_factor, maximum_m, error) in [
        (-0.1, 1.0, 1.0, refused("base_m", -0.1, Negative)),
        (
            0.2,
            f64::NAN,
            1.0,
            refused("bound_factor", f64::NAN, NotFinite),
        ),
        (
            0.2,
            1.0,
            f64::INFINITY,
            refused("maximum_m", f64::INFINITY, NotFinite),
        ),
        (0.2, 1.0, 0.1, refused("maximum_m", 0.1, OutOfRange)),
    ] {
        let mut tolerance = OrbitResidualTolerance::new();
        tolerance.base_m = base_m;
        tolerance.bound_factor = bound_factor;
        tolerance.maximum_m = maximum_m;
        let options = ContinuityOptions::for_orbit_class(OrbitClass::MeoGnss)
            .with_orbit_residual_tolerance(tolerance);
        assert_eq!(options.validate(), Err(error));
    }
}
