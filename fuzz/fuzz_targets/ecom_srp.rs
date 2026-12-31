#![no_main]

mod compute_common;

use arbitrary::Arbitrary;
use compute_common::assert_rotation;
use core::f64::consts::PI;
use libfuzzer_sys::fuzz_target;
use nalgebra::Vector3;
use sidereon_core::astro::events::eclipse::{
    orekit_earth_lighting_ratio_m, orekit_earth_moon_lighting_ratio_m,
    orekit_earth_moon_shadow_fraction_m, orekit_moon_lighting_ratio_m, EarthShadowModel,
    ShadowFunction,
};
use sidereon_core::astro::forces::{
    ecom_geometry_with_shadow, Ecom1Coefficients, Ecom1SolarRadiationPressure,
    Ecom2D2b1Coefficients, Ecom2D4b1Coefficients, Ecom2SolarRadiationPressure,
    SolarRadiationPressure,
};

#[derive(Debug, Arbitrary)]
struct Input {
    n_d: u8,
    n_b: u8,
    wgs84: bool,
    include_moon: bool,
    conical: bool,
    coefficients: [f64; 9],
    position: [f64; 3],
    velocity: [f64; 3],
    sun: [f64; 3],
    moon: [f64; 3],
}

/// `a x b` with the rounding of the products compensated.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        let product = a[k] * b[j];
        a[j].mul_add(b[k], -product) - a[k].mul_add(b[j], -product)
    })
}

// ECOM1 and ECOM2 geometry, accelerations, state partials, and parameter
// partials over arbitrary coefficients, truncations, shadow options, states,
// and body positions: finite results or typed errors, never a panic.
fuzz_target!(|input: Input| {
    let r = Vector3::from(input.position);
    let v = Vector3::from(input.velocity);
    let s = Vector3::from(input.sun);
    let m = Vector3::from(input.moon);
    let earth_model = if input.wgs84 {
        EarthShadowModel::Wgs84Oblate
    } else {
        EarthShadowModel::Spherical
    };
    let moon_opt = input.include_moon.then_some(m);

    let [cr, area, mass, pressure, distance, ..] = input.coefficients;
    for (sat, sun, moon) in [
        (input.position, input.sun, input.moon),
        (
            [-7.0e6, input.position[1] % 7.0e6, input.position[2] % 7.0e6],
            [1.5e11, 0.0, 0.0],
            [3.8e8, input.moon[1] % 1.0e7, input.moon[2] % 1.0e7],
        ),
    ] {
        for lighting in [
            orekit_earth_lighting_ratio_m(sat, sun, earth_model),
            orekit_moon_lighting_ratio_m(sat, sun, moon),
        ]
        .into_iter()
        .flatten()
        {
            assert!((0.0..=1.0).contains(&lighting));
        }
        if let Ok(lighting) = orekit_earth_moon_lighting_ratio_m(sat, sun, moon, earth_model) {
            assert!((0.0..=1.0).contains(&lighting), "{lighting}");
        }
        if let Ok(fraction) = orekit_earth_moon_shadow_fraction_m(sat, sun, moon, earth_model) {
            assert!((0.0..=1.0).contains(&fraction), "{fraction}");
        }
        for model in [
            SolarRadiationPressure::with_pressure_and_spacecraft(
                cr, area, mass, pressure, distance,
            ),
            SolarRadiationPressure::with_pressure_and_spacecraft(
                1.3, 12.0, 1000.0, 4.56e-6, 1.5e11,
            ),
        ]
        .into_iter()
        .flatten()
        {
            let model = model
                .with_earth_shadow_model(earth_model)
                .with_moon_eclipse(input.include_moon);
            if let Ok(a) =
                model.acceleration_with_orekit_eclipse_m(sat.into(), sun.into(), moon.into())
            {
                assert!(a.iter().all(|x| x.is_finite()), "{a:?}");
            }
        }
    }

    if let Ok(g) = ecom_geometry_with_shadow(r, v, s, moon_opt, earth_model) {
        assert!((0.0..=1.0).contains(&g.lighting_ratio), "{g:?}");
        // The axes have Orekit's bits, also from a squared norm that lost
        // digits below the normal range. Only the lengths are off there.
        let position_m = input.position.map(|x| x * 1000.0);
        let relative_m = std::array::from_fn(|k| input.sun[k] * 1000.0 - position_m[k]);
        if [relative_m, cross(g.dyb.d, position_m)]
            .iter()
            .all(|v| v.iter().map(|x| x * x).sum::<f64>() >= 2.0 * f64::MIN_POSITIVE)
        {
            assert_rotation("ECOM axes", [g.dyb.d, g.dyb.y, g.dyb.b], 1.0e-12);
        } else {
            let directions = [g.dyb.d, g.dyb.y, g.dyb.b].map(|axis| {
                let length = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
                axis.map(|x| x / length)
            });
            assert_rotation("ECOM axis directions", directions, 1.0e-12);
        }
        for angle in [g.delta_u_rad, g.argument_of_latitude_rad]
            .into_iter()
            .flatten()
        {
            assert!((-PI..=PI).contains(&angle), "{g:?}");
        }
    }

    let n_d = usize::from(input.n_d % 4);
    let n_b = usize::from(input.n_b % 3);
    let count = 2 * (n_d + n_b) + 3;
    let coeffs: Vec<f64> = (0..count).map(|k| input.coefficients[k % 9]).collect();

    if let Ok(model) = Ecom2SolarRadiationPressure::new(n_d, n_b, coeffs) {
        let model = model.with_earth_shadow_model(earth_model);
        let model = if input.conical {
            model.with_shadow_function(ShadowFunction::Conical)
        } else {
            model.with_moon_eclipse(input.include_moon)
        };
        if let Ok(a) = model.acceleration_with_sun_moon(r, v, s, m) {
            assert!(a.iter().all(|x| x.is_finite()), "{a:?}");
        }
        if let Ok(p) = model.acceleration_partials_with_sun_moon(r, v, s, m) {
            assert!(p.wrt_position.iter().all(|x| x.is_finite()));
            assert!(p.wrt_velocity.iter().all(|x| x.is_finite()));
        }
        if let Ok(pp) = model.parameter_partials_with_sun_moon(r, v, s, m) {
            assert!(pp.iter().all(|vec| vec.iter().all(|x| x.is_finite())));
        }
    }

    if let Ok(model) = Ecom2SolarRadiationPressure::d2b1(Ecom2D2b1Coefficients::from_array([
        input.coefficients[0],
        input.coefficients[1],
        input.coefficients[2],
        input.coefficients[3],
        input.coefficients[4],
        input.coefficients[5],
        input.coefficients[6],
    ])) {
        let _ = model.acceleration_with_sun_moon(r, v, s, m);
        let _ = model
            .clone()
            .with_moon_eclipse(false)
            .acceleration_with_sun(r, v, s);
        let _ = model
            .with_shadow_function(ShadowFunction::Conical)
            .acceleration_with_sun(r, v, s);
    }

    if let Ok(model) =
        Ecom2SolarRadiationPressure::d4b1(Ecom2D4b1Coefficients::from_array(input.coefficients))
    {
        let _ = model.acceleration_with_sun_moon(r, v, s, m);
        let _ = model
            .with_moon_eclipse(false)
            .acceleration_with_sun(r, v, s);
    }

    if let Ok(model) =
        Ecom1SolarRadiationPressure::new(Ecom1Coefficients::from_array(input.coefficients))
    {
        let model = model.with_earth_shadow_model(earth_model);
        let model = if input.conical {
            model.with_shadow_function(ShadowFunction::Conical)
        } else {
            model.with_moon_eclipse(input.include_moon)
        };
        if let Ok(a) = model.acceleration_with_sun_moon(r, v, s, m) {
            assert!(a.iter().all(|x| x.is_finite()), "{a:?}");
        }
        if let Ok(p) = model.acceleration_partials_with_sun_moon(r, v, s, m) {
            assert!(p.wrt_position.iter().all(|x| x.is_finite()));
            assert!(p.wrt_velocity.iter().all(|x| x.is_finite()));
        }
        if let Ok(pp) = model.parameter_partials_with_sun_moon(r, v, s, m) {
            assert!(pp.iter().all(|vec| vec.iter().all(|x| x.is_finite())));
        }
    }
});
