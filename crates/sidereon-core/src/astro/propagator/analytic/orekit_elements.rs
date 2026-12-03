//! Orbital variables and anomaly conversions in the analytic models.

use super::elements::{Equinoctial, Pv};
use super::{AnalyticPropagationError, ZonalHarmonics};
use crate::astro::math::{
    ad::{exact_exponent, ScaledF64, ScaledVec3, Vec3},
    fast_math as fm,
};
use core::f64::consts::{PI, TAU};

pub(super) fn wrap(a: f64, center: f64) -> f64 {
    a - TAU * ((a + PI - center) / TAU).floor()
}

pub(super) fn latitude_eccentric_to_true(ex: f64, ey: f64, eccentric: f64) -> f64 {
    let epsilon = fm::sqrt(1.0 - ex * ex - ey * ey);
    let (sin, cos) = fm::sin_cos(eccentric);
    let num = ex * sin - ey * cos;
    let den = epsilon + 1.0 - ex * cos - ey * sin;
    eccentric + 2.0 * fm::atan(num / den)
}

pub(super) fn latitude_true_to_eccentric(ex: f64, ey: f64, true_latitude: f64) -> f64 {
    let epsilon = fm::sqrt(1.0 - ex * ex - ey * ey);
    let (sin, cos) = fm::sin_cos(true_latitude);
    let num = ey * cos - ex * sin;
    let den = epsilon + 1.0 + ex * cos + ey * sin;
    true_latitude + 2.0 * fm::atan(num / den)
}

pub(super) fn latitude_true_to_mean(ex: f64, ey: f64, true_latitude: f64) -> f64 {
    let eccentric = latitude_true_to_eccentric(ex, ey, true_latitude);
    let (sin, cos) = fm::sin_cos(eccentric);
    eccentric + (ey * cos - ex * sin)
}

pub(super) fn latitude_mean_to_true(
    ex: f64,
    ey: f64,
    mean: f64,
) -> Result<f64, AnalyticPropagationError> {
    let mut eccentric = mean;
    let mut delta = 0.0;
    for _ in 0..50 {
        let (sin, cos) = fm::sin_cos(eccentric);
        let f2 = ex * sin - ey * cos;
        let f1 = 1.0 - ex * cos - ey * sin;
        let f0 = delta - f2;
        let twice_f1 = 2.0 * f1;
        let shift = f0 * twice_f1 / (f1 * twice_f1 - f0 * f2);
        delta -= shift;
        eccentric = mean + delta;
        if shift.abs() <= 1.0e-11 {
            return Ok(latitude_eccentric_to_true(ex, ey, eccentric));
        }
    }
    Err(AnalyticPropagationError::KeplerNotConverged {
        field: "eccentric argument of latitude",
    })
}

fn positive_finite(value: f64) -> bool {
    value > 0.0 && value.is_finite()
}

pub(super) fn metres(km: f64) -> ScaledF64 {
    ScaledF64::from_f64(km).mul(ScaledF64::from_f64(1.0e3))
}

pub(super) fn scale_gravity(g: &ZonalHarmonics, exponent: i32) -> ZonalHarmonics {
    ZonalHarmonics {
        mu_km3_s2: libm::ldexp(g.mu_km3_s2, exponent),
        re_km: libm::ldexp(g.re_km, exponent),
        ..*g
    }
}

pub(super) fn scaled_speed(mu_km: f64, a_m: ScaledF64) -> ScaledF64 {
    ScaledF64::from_f64(mu_km)
        .mul(ScaledF64::from_f64(1.0e9))
        .div(a_m)
        .sqrt()
}

pub(super) fn keplerian_speed(mu_km: f64, a_m: f64) -> f64 {
    let ratio = (mu_km * 1.0e9) / a_m;
    if positive_finite(ratio) {
        fm::sqrt(ratio)
    } else {
        scaled_speed(mu_km, ScaledF64::from_f64(a_m)).to_f64()
    }
}

pub(super) fn keplerian_rate(mu_km: f64, a: ScaledF64) -> ScaledF64 {
    let a_m = a.to_f64();
    let ratio = (mu_km * 1.0e9) / a_m;
    let rate = fm::sqrt(ratio) / a_m;
    if ratio.is_normal() && rate.is_normal() {
        ScaledF64::from_f64(rate)
    } else {
        scaled_speed(mu_km, a).div(a)
    }
}

/// Multiply by a rate, keeping its exponent when it lies outside the normal range.
pub(super) fn times_rate(value: f64, rate: ScaledF64) -> f64 {
    let rounded = rate.to_f64();
    if rounded.is_normal() || rate.is_zero() {
        value * rounded
    } else {
        ScaledF64::from_f64(value).mul(rate).to_f64()
    }
}

pub(super) fn equinoctial_to_pv(eq: &Equinoctial, mu_km: f64) -> Pv {
    let Equinoctial {
        a,
        ex,
        ey,
        hx,
        hy,
        lv,
    } = *eq;
    let le = latitude_true_to_eccentric(ex, ey, lv);
    let hx2 = hx * hx;
    let hy2 = hy * hy;
    let fact_h = 1.0 / (1.0 + hx2 + hy2);
    let ux = (1.0 + hx2 - hy2) * fact_h;
    let uy = 2.0 * hx * hy * fact_h;
    let uz = -2.0 * hy * fact_h;
    let vx = uy;
    let vy = (1.0 - hx2 + hy2) * fact_h;
    let vz = 2.0 * hx * fact_h;
    let ex2 = ex * ex;
    let ey2 = ey * ey;
    let exey = ex * ey;
    let e2 = ex2 + ey2;
    let beta = 1.0 / (1.0 + fm::sqrt(1.0 - e2));
    let (sin, cos) = fm::sin_cos(le);
    let ex_cey_s = ex * cos + ey * sin;
    let x = a * ((1.0 - beta * ey2) * cos + beta * exey * sin - ex);
    let y = a * ((1.0 - beta * ex2) * sin + beta * exey * cos - ey);
    let factor = keplerian_speed(mu_km, a) / (1.0 - ex_cey_s);
    let x_dot = factor * (-sin + beta * ey * ex_cey_s);
    let y_dot = factor * (cos - beta * ex * ex_cey_s);
    (
        [x * ux + y * vx, x * uy + y * vy, x * uz + y * vz],
        [
            x_dot * ux + y_dot * vx,
            x_dot * uy + y_dot * vy,
            x_dot * uz + y_dot * vz,
        ],
    )
}

pub(super) const POLE: Vec3 = Vec3::new(0.0, 0.0, 1.0);

pub(super) struct Cartesian {
    pub p: Vec3,
    pub h: Vec3,
    pub a: f64,
    pub e_sin_e: f64,
    pub e_cos_e: f64,
    pub length_exponent: i32,
    // With extended exponents, p and h store directions and this stores a / |p|.
    pub scaled_axis_ratio: Option<f64>,
}

impl Cartesian {
    pub(super) fn new(
        (p, v): Pv,
        mu_km: f64,
        metres_per_unit: f64,
    ) -> Result<Self, AnalyticPropagationError> {
        let error = AnalyticPropagationError::NotElliptic { field: "state" };
        if p == [0.0; 3] {
            return Err(AnalyticPropagationError::InvalidParameter {
                field: "position_km",
                reason: "must be nonzero",
            });
        }
        let original_p = Vec3::new(p[0], p[1], p[2]);
        let original_v = Vec3::new(v[0], v[1], v[2]);
        if let Some(cartesian) = Self::direct(original_p, original_v, mu_km, metres_per_unit) {
            return Ok(cartesian);
        }

        // Scaling length and mu by the same power of two leaves velocity and
        // the angular elements invariant, including across fixed-point steps.
        let largest = p.into_iter().map(f64::abs).fold(0.0, f64::max);
        let length_exponent = exact_exponent(largest) - 20;
        if length_exponent > 0 {
            let reduced = p.map(|x| libm::ldexp(x, -length_exponent));
            if p.into_iter()
                .zip(reduced)
                .all(|(x, y)| libm::ldexp(y, length_exponent) == x)
            {
                let position = Vec3::new(reduced[0], reduced[1], reduced[2]);
                let mu = libm::ldexp(mu_km, -length_exponent);
                if let Some(mut cartesian) = Self::direct(position, original_v, mu, metres_per_unit)
                {
                    cartesian.length_exponent = length_exponent;
                    return Ok(cartesian);
                }
            }
        }

        // Compute the dimensionless invariants in the original units.
        let p = ScaledVec3::from_vec3(original_p);
        let v = ScaledVec3::from_vec3(original_v);
        let (position_unit, r) = p.normalize().ok_or(error)?;
        let (normal_unit, _) = p.cross(v).normalize().ok_or(error)?;
        let unit = ScaledF64::from_f64(metres_per_unit);
        let km_to_unit = ScaledF64::from_f64(1.0e3).div(unit);
        let mu = ScaledF64::from_f64(mu_km)
            .mul(km_to_unit)
            .mul(km_to_unit)
            .mul(km_to_unit);
        let ratio = r.mul(v.dot(v)).div(mu);
        let inverse_axis_ratio = ScaledF64::from_f64(2.0).sub(ratio);
        let axis = r.div(inverse_axis_ratio);
        let a = axis.mul(unit).to_f64();
        let e_sin_e = p.dot(v).div(mu.mul(axis).sqrt()).to_f64();
        let e_cos_e = ratio.sub(ScaledF64::from_f64(1.0)).to_f64();
        if !a.is_finite() || a <= 0.0 || !e_sin_e.is_finite() {
            return Err(error);
        }
        Ok(Self {
            p: position_unit,
            h: normal_unit,
            a,
            e_sin_e,
            e_cos_e,
            length_exponent: 0,
            scaled_axis_ratio: Some(ScaledF64::from_f64(1.0).div(inverse_axis_ratio).to_f64()),
        })
    }

    fn direct(p: Vec3, v: Vec3, mu_km: f64, metres_per_unit: f64) -> Option<Self> {
        let p = p.scalar_mul(metres_per_unit);
        let v = v.scalar_mul(metres_per_unit);
        let mu = mu_km * 1.0e9;
        let r = p.norm();
        let v2 = v.norm_sq();
        let r_v2 = r * v2;
        let r_v2_mu = r_v2 / mu;
        let a = r / (2.0 - r_v2_mu);
        let h = p.cross(v);
        let h2 = h.norm_sq();
        let mu_a = mu * a;
        let pv = p.dot(v);
        (positive_finite(r)
            && positive_finite(v2)
            && positive_finite(r_v2)
            && positive_finite(mu)
            && positive_finite(h2)
            && positive_finite(mu_a)
            && pv.is_finite())
        .then(|| Self {
            p,
            h,
            a,
            e_sin_e: pv / fm::sqrt(mu_a),
            e_cos_e: r_v2_mu - 1.0,
            length_exponent: 0,
            scaled_axis_ratio: None,
        })
    }

    pub(super) fn to_equinoctial(&self) -> Result<Equinoctial, AnalyticPropagationError> {
        let w = self
            .h
            .normalize()
            .ok_or(AnalyticPropagationError::NotElliptic { field: "state" })?;
        let i = Vec3::angle(POLE, self.h)
            .ok_or(AnalyticPropagationError::NotElliptic { field: "state" })?;
        check_equinoctial_inclination(i)?;
        let r = self
            .scaled_axis_ratio
            .map_or_else(|| self.p.norm(), |_| 1.0);
        let d = 1.0 / (1.0 + w.z);
        let cos_lv = (self.p.x - d * self.p.z * w.x) / r;
        let sin_lv = (self.p.y - d * self.p.z * w.y) / r;
        let e2 = self.e_cos_e * self.e_cos_e + self.e_sin_e * self.e_sin_e;
        let f = self.e_cos_e - e2;
        let g = fm::sqrt(1.0 - e2) * self.e_sin_e;
        let eccentricity_component = |component| match self.scaled_axis_ratio {
            Some(ratio) => ratio * component,
            None => self.a * component / r,
        };
        Ok(Equinoctial {
            a: self.a,
            ex: eccentricity_component(f * cos_lv + g * sin_lv),
            ey: eccentricity_component(f * sin_lv - g * cos_lv),
            hx: -w.y / (1.0 + w.z),
            hy: w.x / (1.0 + w.z),
            lv: fm::atan2(sin_lv, cos_lv),
        })
    }
}

pub(super) fn equinoctial_inclination(hx: f64, hy: f64) -> f64 {
    2.0 * fm::atan(fm::sqrt(hx * hx + hy * hy))
}

pub(super) fn check_equinoctial_inclination(i: f64) -> Result<(), AnalyticPropagationError> {
    if (i - PI).abs() < 1.0e-10 {
        return Err(AnalyticPropagationError::RetrogradeEquatorial { inclination_rad: i });
    }
    Ok(())
}

pub(super) fn anomaly_eccentric_to_mean(e: f64, eccentric: f64) -> f64 {
    eccentric - e * fm::sin(eccentric)
}

pub(super) fn anomaly_eccentric_to_true(e: f64, eccentric: f64) -> f64 {
    let beta = e / (1.0 + fm::sqrt((1.0 - e) * (1.0 + e)));
    let (sin, cos) = fm::sin_cos(eccentric);
    eccentric + 2.0 * fm::atan(beta * sin / (1.0 - beta * cos))
}

/// Odell and Gooding's S12 starter followed by two Halley/Newton steps.
/// The derivative-value calculations use reciprocal multiplication in division.
pub(super) fn anomaly_mean_to_eccentric(e: f64, mean: f64, derivative_value: bool) -> f64 {
    const K1: f64 = 3.0 * PI + 2.0;
    const K2: f64 = PI - 1.0;
    const K3: f64 = 6.0 * PI - 1.0;
    const A: f64 = 3.0 * K2 * K2 / K1;
    const B: f64 = K3 * K3 / (6.0 * K1);

    let div = |a, b| {
        if derivative_value {
            a * (1.0 / b)
        } else {
            a / b
        }
    };
    let reduced = if derivative_value {
        mean - ((mean + PI) * (1.0 / TAU)).floor() * TAU
    } else {
        wrap(mean, 0.0)
    };
    let mut eccentric = if reduced.abs() < 1.0 / 6.0 {
        if derivative_value && reduced.abs() < fm::SAFE_MIN {
            reduced
        } else {
            reduced + e * (fm::cbrt(6.0 * reduced) - reduced)
        }
    } else if reduced < 0.0 {
        let w = PI + reduced;
        reduced + e * (div(A * w, B - w) - PI - reduced)
    } else {
        let w = PI - reduced;
        let starter = div(A * w, B - w);
        if derivative_value {
            reduced + e * (-starter - reduced + PI)
        } else {
            reduced + e * (PI - starter - reduced)
        }
    };

    let e1 = 1.0 - e;
    let no_cancellation = (e1 + eccentric * eccentric / 6.0) >= 0.1;
    for _ in 0..2 {
        let (sin, cos) = fm::sin_cos(eccentric);
        let fdd = e * sin;
        let fddd = e * cos;
        let (f, mut fd) = if no_cancellation {
            ((eccentric - fdd) - reduced, 1.0 - fddd)
        } else {
            let s = fm::sin(0.5 * eccentric);
            let slope = if derivative_value {
                e * (s * s) * 2.0
            } else {
                2.0 * e * s * s
            };
            (
                eccentric_minus_e_sin_e(e1, eccentric, derivative_value) - reduced,
                e1 + slope,
            )
        };
        let curvature = if derivative_value {
            f * fdd * 0.5
        } else {
            0.5 * f * fdd
        };
        let dee = div(f * fd, curvature - fd * fd);
        let w = if derivative_value {
            fd + (dee * (fdd + dee * (fddd * (1.0 / 3.0)))) * 0.5
        } else {
            fd + 0.5 * dee * (fdd + dee * fddd / 3.0)
        };
        let slope = if derivative_value {
            dee * fddd * 0.5
        } else {
            0.5 * dee * fddd
        };
        fd += dee * (fdd + slope);
        eccentric -= div(f - dee * (fd - w), fd);
    }
    if derivative_value {
        (eccentric + mean) - reduced
    } else {
        eccentric + (mean - reduced)
    }
}

fn eccentric_minus_e_sin_e(e1: f64, eccentric: f64, derivative_value: bool) -> f64 {
    let mut x = e1 * fm::sin(eccentric);
    let negative_square = -eccentric * eccentric;
    let mut term = eccentric;
    let mut d = 0.0;
    loop {
        d += 2.0;
        let denominator = d * (d + 1.0);
        term *= if derivative_value {
            negative_square * (1.0 / denominator)
        } else {
            negative_square / denominator
        };
        let next = x - term;
        if next.to_bits() == x.to_bits() || next.is_nan() {
            return next;
        }
        x = next;
    }
}

pub(super) fn anomaly_mean_to_true_derivative_value(e: f64, mean: f64) -> f64 {
    let eccentric = anomaly_mean_to_eccentric(e, mean, true);
    let beta = e * (1.0 / (1.0 + fm::sqrt(1.0 - e * e)));
    let (sin, cos) = fm::sin_cos(eccentric);
    let true_anomaly = eccentric + 2.0 * fm::atan((beta * sin) * (1.0 / (1.0 - beta * cos)));
    true_anomaly + (mean - wrap(mean, 0.0))
}
