//! Reduced orbits at instants after the UT1 table, through `orbit`: the plain
//! functions refuse them, and the forms with a `ValidityMode` accept them and
//! report it.

use sidereon_core::astro::sgp4::Satellite;
use sidereon_core::astro::time::eop::{DegradeReason, ValidityMode};
use sidereon_core::astro::time::TimeScale;
use sidereon_core::orbit::{
    drift, drift_piecewise_reduced_orbit_source,
    drift_piecewise_reduced_orbit_source_with_validity, drift_reduced_orbit_source,
    drift_reduced_orbit_source_with_validity, drift_with_validity, fit_piecewise,
    fit_piecewise_reduced_orbit_source, fit_piecewise_reduced_orbit_source_with_validity,
    fit_piecewise_with_validity, fit_reduced_orbit_source, fit_reduced_orbit_source_with_validity,
    fit_with_model, fit_with_validity, piecewise_drift, piecewise_drift_with_validity,
    piecewise_position, piecewise_position_velocity, piecewise_position_velocity_with_validity,
    piecewise_position_with_validity, position, position_velocity, position_velocity_with_validity,
    position_with_validity, sample_reduced_orbit_source_steps, CalendarEpoch, EcefSample, Frame,
    Model, PiecewiseOrbitError, PiecewiseOrbitSourceFitOptions, ReducedOrbitError,
    ReducedOrbitSource, ReducedOrbitSourceDriftOptions, ReducedOrbitSourceError,
    ReducedOrbitSourceFitOptions, ReducedOrbitSourceSampling, DEFAULT_MAX_SOURCE_STEPS,
};

const MODEL: Model = Model::CircularSecular;
const SEGMENT_S: i64 = 10_800;
const THRESHOLD_M: f64 = 1.0e6;

/// A satellite in a 12-hour orbit with its epoch at the start of April 10.
fn satellite(two_digit_year: u32) -> Satellite {
    let checked = |line: String| {
        let sum: u32 = line
            .chars()
            .map(|c| c.to_digit(10).unwrap_or(u32::from(c == '-')))
            .sum();
        format!("{line}{}", sum % 10)
    };
    let line1 = checked(format!(
        "1 99999U {two_digit_year:02}001A   {two_digit_year:02}100.00000000  .00000000  00000-0  00000-0 0  999"
    ));
    let line2 =
        checked("2 99999  55.0000 120.0000 0001000  30.0000  40.0000  2.00560000    1".to_string());
    Satellite::from_tle(&line1, &line2).expect("made-up element set")
}

macro_rules! refused {
    ($result:expr, $wrap:path) => {
        assert!(matches!(
            $result,
            Err($wrap(ReducedOrbitError::Ut1OutsideCoverage(
                DegradeReason::AfterCoverage
            )))
        ))
    };
    ($result:expr) => {
        assert!(matches!(
            $result,
            Err(ReducedOrbitError::Ut1OutsideCoverage(
                DegradeReason::AfterCoverage
            ))
        ))
    };
}

#[test]
fn every_form_with_a_validity_mode_accepts_epochs_after_the_ut1_table() {
    let satellite = satellite(35);
    let source = ReducedOrbitSource::Sgp4 {
        satellite: &satellite,
    };
    let utc = TimeScale::Utc;
    let accept = ValidityMode::Permissive;
    let after = Some(DegradeReason::AfterCoverage);
    let t0 = CalendarEpoch::new(2035, 4, 10, 0, 0, 0.0);
    let t1 = CalendarEpoch::new(2035, 4, 10, 6, 0, 0.0);
    let sampling = ReducedOrbitSourceSampling::new(t0, t1, 900.0);

    let steps =
        sample_reduced_orbit_source_steps(source, sampling, DEFAULT_MAX_SOURCE_STEPS, accept)
            .expect("steps");
    assert_eq!(steps.degraded, after);
    let samples: Vec<EcefSample> = steps
        .value
        .into_iter()
        .map(|step| step.outcome.expect("position"))
        .collect();

    // One orbit.
    let fitted = fit_with_validity(&samples, utc, MODEL, accept).expect("fit");
    assert_eq!(fitted.degraded, after);
    refused!(fit_with_model(&samples, utc, MODEL));
    let options = ReducedOrbitSourceFitOptions::new(sampling, MODEL);
    let of_source =
        fit_reduced_orbit_source_with_validity(source, options, accept).expect("source fit");
    assert_eq!(of_source.degraded, after);
    assert_eq!(of_source.value.orbit.elements, fitted.value.elements);
    refused!(
        fit_reduced_orbit_source(source, options),
        ReducedOrbitSourceError::Reduced
    );

    let elements = &fitted.value.elements;
    let place = position_with_validity(elements, t1, utc, Frame::Ecef, accept).expect("position");
    assert_eq!(place.degraded, after);
    refused!(position(elements, t1, utc, Frame::Ecef));
    let state =
        position_velocity_with_validity(elements, t1, utc, Frame::Ecef, accept).expect("state");
    assert_eq!(state.degraded, after);
    assert_eq!(state.value.0, place.value);
    refused!(position_velocity(elements, t1, utc, Frame::Ecef));

    let compared =
        drift_with_validity(elements, &samples, utc, THRESHOLD_M, accept).expect("drift");
    assert_eq!(compared.degraded, after);
    assert_eq!(compared.value.per_epoch.len(), samples.len());
    assert!(compared.value.max_m < 50_000.0, "{}", compared.value.max_m);
    refused!(drift(elements, &samples, utc, THRESHOLD_M));
    let options = ReducedOrbitSourceDriftOptions::new(sampling, THRESHOLD_M);
    let of_source = drift_reduced_orbit_source_with_validity(elements, source, options, accept)
        .expect("source drift");
    assert_eq!(of_source.degraded, after);
    assert_eq!(of_source.value.report.max_m, compared.value.max_m);
    refused!(
        drift_reduced_orbit_source(elements, source, options),
        ReducedOrbitSourceError::Reduced
    );

    // A sequence of orbits.
    let fitted = fit_piecewise_with_validity(&samples, utc, MODEL, t0, t1, SEGMENT_S, accept)
        .expect("piecewise fit");
    assert_eq!(fitted.degraded, after);
    assert_eq!(fitted.value.segments.len(), 2);
    refused!(
        fit_piecewise(&samples, utc, MODEL, t0, t1, SEGMENT_S),
        PiecewiseOrbitError::Reduced
    );
    let options = PiecewiseOrbitSourceFitOptions::new(sampling, MODEL, SEGMENT_S as f64);
    let of_source = fit_piecewise_reduced_orbit_source_with_validity(source, options, accept)
        .expect("piecewise source fit");
    assert_eq!(of_source.degraded, after);
    assert_eq!(of_source.value.orbit.segments.len(), 2);
    let strict = fit_piecewise_reduced_orbit_source(source, options).expect_err("refused");
    assert!(strict.to_string().contains("UT1"), "{strict}");

    let sequence = &fitted.value;
    let place =
        piecewise_position_with_validity(sequence, t1, utc, Frame::Ecef, accept).expect("position");
    assert_eq!(place.degraded, after);
    refused!(
        piecewise_position(sequence, t1, utc, Frame::Ecef),
        PiecewiseOrbitError::Reduced
    );
    let state = piecewise_position_velocity_with_validity(sequence, t1, utc, Frame::Ecef, accept)
        .expect("state");
    assert_eq!(state.degraded, after);
    assert_eq!(state.value.0, place.value);
    refused!(
        piecewise_position_velocity(sequence, t1, utc, Frame::Ecef),
        PiecewiseOrbitError::Reduced
    );

    let compared = piecewise_drift_with_validity(sequence, &samples, utc, THRESHOLD_M, accept)
        .expect("piecewise drift");
    assert_eq!(compared.degraded, after);
    refused!(
        piecewise_drift(sequence, &samples, utc, THRESHOLD_M),
        PiecewiseOrbitError::Reduced
    );
    let options = ReducedOrbitSourceDriftOptions::new(sampling, THRESHOLD_M);
    let of_source =
        drift_piecewise_reduced_orbit_source_with_validity(sequence, source, options, accept)
            .expect("piecewise source drift");
    assert_eq!(of_source.degraded, after);
    assert_eq!(of_source.value.report.max_m, compared.value.max_m);
    let strict =
        drift_piecewise_reduced_orbit_source(sequence, source, options).expect_err("refused");
    assert!(strict.to_string().contains("UT1"), "{strict}");
}

#[test]
fn inside_the_ut1_table_both_modes_give_one_result() {
    let satellite = satellite(20);
    let source = ReducedOrbitSource::Sgp4 {
        satellite: &satellite,
    };
    let sampling = ReducedOrbitSourceSampling::new(
        CalendarEpoch::new(2020, 4, 9, 0, 0, 0.0),
        CalendarEpoch::new(2020, 4, 9, 6, 0, 0.0),
        900.0,
    );
    let options = ReducedOrbitSourceFitOptions::new(sampling, MODEL);
    let strict = fit_reduced_orbit_source(source, options).expect("strict fit");
    for mode in [ValidityMode::Strict, ValidityMode::Permissive] {
        let fitted = fit_reduced_orbit_source_with_validity(source, options, mode).expect("fit");
        assert_eq!(fitted.degraded, None);
        assert_eq!(fitted.value.orbit.elements, strict.orbit.elements);
    }
}
