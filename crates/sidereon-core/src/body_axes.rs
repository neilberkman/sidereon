//! Satellite body axes from the Sun direction.
use crate::astro::math::vec3::{add3, cross3, neg3, norm3, scale3, sub3};
use crate::tolerances::VECTOR_NORM_ZERO_EPS;

/// Convert a satellite body-frame PCO to ECEF using satellite-Sun-fixed axes.
pub(crate) fn satellite_body_pco_to_ecef(
    pco_body_m: [f64; 3],
    sat_position_ecef_m: [f64; 3],
    sun_ecef_m: [f64; 3],
) -> Option<[f64; 3]> {
    let (ex, ey, ez) = satellite_sun_fixed_axes(sat_position_ecef_m, sun_ecef_m)?;
    Some(body_to_ecef(pco_body_m, ex, ey, ez))
}

pub(crate) fn satellite_sun_fixed_axes(
    sat_position_ecef_m: [f64; 3],
    sun_ecef_m: [f64; 3],
) -> Option<([f64; 3], [f64; 3], [f64; 3])> {
    let sat_norm_m = norm3(sat_position_ecef_m);
    if !sat_norm_m.is_finite() || sat_norm_m <= VECTOR_NORM_ZERO_EPS {
        return None;
    }
    let ez = scale3(neg3(sat_position_ecef_m), 1.0 / sat_norm_m);

    let sun_delta_m = sub3(sun_ecef_m, sat_position_ecef_m);
    let sun_delta_norm_m = norm3(sun_delta_m);
    if !sun_delta_norm_m.is_finite() || sun_delta_norm_m <= VECTOR_NORM_ZERO_EPS {
        return None;
    }
    let es = scale3(sun_delta_m, 1.0 / sun_delta_norm_m);

    let normal = cross3(ez, es);
    let normal_norm = norm3(normal);
    if !normal_norm.is_finite() || normal_norm <= VECTOR_NORM_ZERO_EPS {
        return None;
    }
    let ey = scale3(normal, 1.0 / normal_norm);
    let ex = cross3(ey, ez);
    Some((ex, ey, ez))
}

pub(crate) fn body_to_ecef(
    pco_body_m: [f64; 3],
    ex: [f64; 3],
    ey: [f64; 3],
    ez: [f64; 3],
) -> [f64; 3] {
    add3(
        add3(scale3(ex, pco_body_m[0]), scale3(ey, pco_body_m[1])),
        scale3(ez, pco_body_m[2]),
    )
}
