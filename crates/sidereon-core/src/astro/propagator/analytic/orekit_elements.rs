//! Orbital variables and anomaly conversions in the analytic models.

use super::elements::{Equinoctial, Pv};
use super::AnalyticPropagationError;
use crate::astro::events::eclipse::{ad::Vec3, fast_math as fm};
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

pub(super) fn equinoctial_to_pv(eq: &Equinoctial, mu: f64) -> Pv {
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
    let factor = fm::sqrt(mu / a) / (1.0 - ex_cey_s);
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
}

impl Cartesian {
    pub(super) fn new((p, v): Pv, mu: f64) -> Result<Self, AnalyticPropagationError> {
        let p = Vec3::new(p[0], p[1], p[2]);
        let v = Vec3::new(v[0], v[1], v[2]);
        let r = p.norm();
        if r == 0.0 {
            return Err(AnalyticPropagationError::InvalidParameter {
                field: "position_km",
                reason: "must be nonzero",
            });
        }
        let r_v2_mu = r * v.norm_sq() / mu;
        let a = r / (2.0 - r_v2_mu);
        let h = p.cross(v);
        let e_sin_e = p.dot(v) / fm::sqrt(mu * a);
        let e_cos_e = r_v2_mu - 1.0;
        if !a.is_finite() || a <= 0.0 || !e_sin_e.is_finite() || h.norm_sq() == 0.0 {
            return Err(AnalyticPropagationError::NotElliptic { field: "state" });
        }
        Ok(Self {
            p,
            h,
            a,
            e_sin_e,
            e_cos_e,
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
        let r = self.p.norm();
        let d = 1.0 / (1.0 + w.z);
        let cos_lv = (self.p.x - d * self.p.z * w.x) / r;
        let sin_lv = (self.p.y - d * self.p.z * w.y) / r;
        let e2 = self.e_cos_e * self.e_cos_e + self.e_sin_e * self.e_sin_e;
        let f = self.e_cos_e - e2;
        let g = fm::sqrt(1.0 - e2) * self.e_sin_e;
        Ok(Equinoctial {
            a: self.a,
            ex: self.a * (f * cos_lv + g * sin_lv) / r,
            ey: self.a * (f * sin_lv - g * cos_lv) / r,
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
