//! The setters and labels of the solve options.
//!
//! Each struct pattern below lists every field, so that a field without a setter
//! here does not compile.

use std::collections::BTreeMap;

use crate::astro::math::least_squares::TrustRegionSubproblem;
use crate::quality::FdeSppOptions;
use crate::quality::SolutionValidationOptions;
use crate::spp::{
    FallbackOptions, QzssClock, RobustConfig, SolveInputs, SolvePolicy, SppPlacementOptions,
    TroposphereModel,
};
use crate::staleness::StalenessPolicy;
use crate::static_positioning::StaticSolveOptions;
use crate::velocity::{DopplerEarthRotation, VelocityObservable, VelocitySolveOptions};

#[test]
fn each_setter_sets_its_own_field() {
    let robust = RobustConfig::default()
        .with_huber_k(1.0)
        .with_scale_floor_m(2.0)
        .with_max_outer(3)
        .with_outer_tol_m(4.0);
    let RobustConfig {
        huber_k,
        scale_floor_m,
        max_outer,
        outer_tol_m,
    } = robust;
    assert_eq!(
        (huber_k, scale_floor_m, max_outer, outer_tol_m),
        (1.0, 2.0, 3, 4.0)
    );

    let validation = SolutionValidationOptions::default()
        .with_max_gdop(Some(1.0))
        .with_max_pdop(Some(2.0))
        .with_min_plausible_radius_m(3.0)
        .with_max_plausible_radius_m(4.0)
        .with_max_converged_residual_rms_m(5.0);
    let SolutionValidationOptions {
        max_gdop,
        max_pdop,
        min_plausible_radius_m,
        max_plausible_radius_m,
        max_converged_residual_rms_m,
    } = validation;
    assert_eq!((max_gdop, max_pdop), (Some(1.0), Some(2.0)));
    assert_eq!(
        (
            min_plausible_radius_m,
            max_plausible_radius_m,
            max_converged_residual_rms_m
        ),
        (3.0, 4.0, 5.0)
    );

    let policy = SolvePolicy::default()
        .with_validation(validation)
        .with_coarse_search_seeds(Some(6));
    let SolvePolicy {
        validation: set_validation,
        coarse_search_seeds,
    } = policy;
    assert_eq!((set_validation, coarse_search_seeds), (validation, Some(6)));

    let inputs = SolveInputs::default();
    let FallbackOptions {
        staleness,
        with_geodetic,
        policy: set_policy,
        broadcast_inputs,
    } = FallbackOptions::default()
        .with_staleness(StalenessPolicy::seconds(7.0))
        .with_geodetic(false)
        .with_policy(Some(policy))
        .with_broadcast_inputs(Some(&inputs));
    assert_eq!(staleness, StalenessPolicy::seconds(7.0));
    assert_eq!((with_geodetic, set_policy), (false, Some(policy)));
    assert!(broadcast_inputs.is_some_and(|set| std::ptr::eq(set, &inputs)));

    let options = StaticSolveOptions::default()
        .with_initial_position_m([1.0, 2.0, 3.0])
        .with_geodetic(false)
        .with_robust(Some(robust))
        .with_qzss_clock(QzssClock::Separate)
        .with_troposphere_model(TroposphereModel::Rtklib)
        .with_validation(validation)
        .with_coarse_search_seeds(Some(6))
        .with_subproblem(TrustRegionSubproblem::SciPy);
    let StaticSolveOptions {
        initial_position_m,
        with_geodetic,
        robust: set_robust,
        qzss_clock,
        troposphere_model,
        subproblem,
        validation: set_validation,
        coarse_search_seeds,
    } = options;
    assert_eq!(coarse_search_seeds, Some(6));
    assert_eq!(set_validation, validation);
    assert_eq!(initial_position_m, [1.0, 2.0, 3.0]);
    assert_eq!(subproblem, TrustRegionSubproblem::SciPy);
    assert_eq!((with_geodetic, set_robust), (false, Some(robust)));
    assert_eq!(
        (qzss_clock, troposphere_model),
        (QzssClock::Separate, TroposphereModel::Rtklib)
    );

    for (light, rotation) in [(true, false), (false, true)] {
        let VelocitySolveOptions {
            observable,
            light_time,
            sagnac,
        } = VelocitySolveOptions::default()
            .with_observable(VelocityObservable::Doppler)
            .with_light_time(light)
            .with_sagnac(rotation);
        assert_eq!(
            (observable, light_time, sagnac),
            (VelocityObservable::Doppler, light, rotation)
        );
    }

    let codes = BTreeMap::new();
    let SppPlacementOptions {
        pseudoranges_m,
        beidou_if_bias_corrected,
    } = SppPlacementOptions::new(&codes).with_beidou_if_bias_corrected(true);
    assert!(std::ptr::eq(pseudoranges_m, &codes) && beidou_if_bias_corrected);

    let options = FdeSppOptions::default().with_coarse_search_seeds(Some(6));
    assert_eq!(options.coarse_search_seeds, Some(6));
}

#[test]
fn earth_rotation_labels_round_trip() {
    // A new variant has to be given a place in this match, and with it in the walk.
    let next = |model| match model {
        DopplerEarthRotation::RtklibResdop => Some(DopplerEarthRotation::RangeDerivative),
        DopplerEarthRotation::RangeDerivative => None,
    };
    let all: Vec<_> = std::iter::successors(Some(DopplerEarthRotation::RtklibResdop), |&model| {
        next(model)
    })
    .collect();
    let labels: Vec<_> = all.iter().map(|model| model.label()).collect();
    assert_eq!(labels, ["rtklib_resdop", "range_derivative"]);
    for model in all {
        assert_eq!(DopplerEarthRotation::from_label(model.label()), Some(model));
    }
    for label in ["", "rtklibResdop", "RTKLIB_RESDOP", " range_derivative"] {
        assert_eq!(DopplerEarthRotation::from_label(label), None);
    }
}
