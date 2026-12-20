//! Inertial GNSS attitude from Orekit 13.1.10's GNSS providers.

use super::brent;
use super::geometry::sample_at;
use super::{AttitudeMode, AttitudeSample, AttitudeTrajectory, GnssAttitudeError, GnssAttitudeLaw};
use crate::astro::frames::iers2010::rotation::Rotation;
use crate::astro::math::ad::{exact_exponent, Vec3};
use crate::astro::math::fast_math::{
    acos, asin, atan, atan2, copy_sign, cos, linear_combination_2, linear_combination_4,
    linear_combination_arr, max, min, sin, sin_cos, tan, to_radians, PI,
};
use std::cmp::Ordering;
use std::f64::consts::{FRAC_PI_2, TAU};

const MINUS_Z: Vec3 = Vec3::new(0.0, 0.0, -1.0);
const PLUS_Y: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const MINUS_Y: Vec3 = Vec3::new(0.0, -1.0, 0.0);

fn vector([x, y, z]: [f64; 3]) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Orekit `TimeOffset` rounds each shift to whole attoseconds before adding
/// it to the date. A duration is converted relative to its nearest second.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Date {
    PastInfinity,
    Finite(i128),
    FutureInfinity,
    NaN,
}

impl Date {
    const ATTOS: i128 = 1_000_000_000_000_000_000;
    // AbsoluteDate stores offsets from noon TAI, 32.184 s after J2000 TT.
    const J2000_TT: Self = Self::Finite(-32_184_000_000_000_000_000);

    pub(super) fn from_seconds(t: f64) -> Option<Self> {
        if !t.is_finite() || t.abs() >= -(i64::MIN as f64) {
            return None;
        }
        Some(Self::J2000_TT.shifted(t))
    }

    fn from_offset(t: f64) -> Self {
        const LIMIT: f64 = -(i64::MIN as f64);
        if t.is_nan() {
            return Self::NaN;
        }
        if t < -LIMIT {
            return Self::PastInfinity;
        }
        if t > LIMIT {
            return Self::FutureInfinity;
        }
        let whole = t.round_ties_even();
        let sub = (t - whole) * Self::ATTOS as f64;
        let rounded = sub.round();
        let attos = if sub - rounded == 0.5 {
            rounded + 1.0
        } else {
            rounded
        };
        // TimeOffset's comparison with Long.MAX_VALUE rounds the bound to
        // 2^63. The narrowing conversion at that exact offset saturates.
        Self::Finite(i128::from(whole as i64) * Self::ATTOS + attos as i128)
    }

    fn shifted(self, offset: f64) -> Self {
        use Date::{Finite, FutureInfinity, NaN, PastInfinity};
        match (self, Self::from_offset(offset)) {
            (NaN, _)
            | (_, NaN)
            | (PastInfinity, FutureInfinity)
            | (FutureInfinity, PastInfinity) => NaN,
            (PastInfinity, _) | (_, PastInfinity) => PastInfinity,
            (FutureInfinity, _) | (_, FutureInfinity) => FutureInfinity,
            (Finite(a), Finite(b)) => Self::wrapped(a + b),
        }
    }

    fn wrapped(attos: i128) -> Self {
        let seconds = attos.div_euclid(Self::ATTOS) as i64;
        Self::Finite(i128::from(seconds) * Self::ATTOS + attos.rem_euclid(Self::ATTOS))
    }

    fn duration_from(self, other: Self) -> f64 {
        use Date::{Finite, FutureInfinity, NaN, PastInfinity};
        match (self, other) {
            (NaN, _)
            | (_, NaN)
            | (PastInfinity, PastInfinity)
            | (FutureInfinity, FutureInfinity) => f64::NAN,
            (PastInfinity, _) | (_, FutureInfinity) => f64::NEG_INFINITY,
            (FutureInfinity, _) | (_, PastInfinity) => f64::INFINITY,
            (Finite(a), Finite(b)) => Self::wrapped(a - b).offset_seconds(),
        }
    }

    pub(super) fn seconds(self) -> f64 {
        self.duration_from(Self::J2000_TT)
    }

    fn chronological_cmp(self, other: Self) -> Ordering {
        use Date::{Finite, FutureInfinity, NaN, PastInfinity};
        match (self, other) {
            (Finite(a), Finite(b)) => a.cmp(&b),
            (NaN, NaN) => Ordering::Equal,
            (NaN, _) => Ordering::Greater,
            (_, NaN) => Ordering::Less,
            (PastInfinity, PastInfinity) | (FutureInfinity, FutureInfinity) => Ordering::Equal,
            (PastInfinity, Finite(b)) => i128::from(i64::MIN).cmp(&b.div_euclid(Self::ATTOS)),
            (FutureInfinity, Finite(b)) => i128::from(i64::MAX).cmp(&b.div_euclid(Self::ATTOS)),
            (PastInfinity, _) | (_, FutureInfinity) => Ordering::Less,
            (FutureInfinity, _) | (_, PastInfinity) => Ordering::Greater,
        }
    }

    fn offset_seconds(self) -> f64 {
        let value = match self {
            Self::Finite(value) => value,
            Self::PastInfinity => return f64::NEG_INFINITY,
            Self::FutureInfinity => return f64::INFINITY,
            Self::NaN => return f64::NAN,
        };
        let mut whole = value.div_euclid(Self::ATTOS) as i64;
        let mut attos = value.rem_euclid(Self::ATTOS);
        if attos > Self::ATTOS / 2 {
            whole = whole.wrapping_add(1);
            attos -= Self::ATTOS;
        }
        whole as f64 + attos as f64 / Self::ATTOS as f64
    }
}

pub(super) struct Orientation {
    pub(super) yaw: f64,
    pub(super) axes: [[f64; 3]; 3],
}

impl Orientation {
    fn new(rotation: Rotation, normal: Vec3) -> Self {
        let inverse = rotation.inverse();
        let axes = [
            inverse.apply([1.0, 0.0, 0.0]),
            inverse.apply([0.0, 1.0, 0.0]),
            inverse.apply([0.0, 0.0, 1.0]),
        ];
        let yaw = atan2(-vector(axes[0]).dot(normal), -vector(axes[1]).dot(normal));
        Self { yaw, axes }
    }
}

pub(super) fn nominal(
    sample: &AttitudeSample,
    t_s: Option<f64>,
    geometric: bool,
) -> Result<Orientation, GnssAttitudeError> {
    let p = vector(sample.position_m);
    let h = orbit_normal(sample);
    let sun = vector(sample.sun_position_m);
    let error = || GnssAttitudeError::DegenerateGeometry { t_s };
    let normal = super::geometry::unit_orbit_normal(sample, h).ok_or_else(error)?;
    let sun_normal = match super::geometry::unit_cross(sun, p) {
        Some(unit) => unit,
        None if geometric => {
            let nominal = super::geometry::rtklib_nominal_yaw(
                sample.position_m,
                sample.velocity_m_s,
                sample.sun_position_m,
            )
            .ok_or_else(error)?;
            return Ok(Orientation {
                yaw: super::wrap_pi(nominal.yaw_rad - PI),
                axes: [nominal.x, nominal.y, nominal.e_r].map(|axis| axis.map(|x| -x)),
            });
        }
        None => return Err(error()),
    };
    let q = Rotation::from_vector_pairs(
        super::geometry::unit_vector(p).ok_or_else(error)?,
        sun_normal,
        MINUS_Z,
        PLUS_Y,
    )
    .ok_or_else(error)?;
    Ok(Orientation::new(q, normal))
}

pub(super) fn beta(sample: &AttitudeSample) -> f64 {
    let sun = vector(sample.sun_position_m);
    let h = orbit_normal(sample);
    if !sun.norm_sq().is_normal() || !h.norm_sq().is_normal() {
        return super::geometry::Context::with_normal(0.0, sample, [h.x, h.y, h.z])
            .map_or(f64::NAN, |context| context.beta);
    }
    let norms = sun.norm() * h.norm();
    let dot = sun.dot(h);
    let threshold = norms * 0.9999;
    let angle = if dot < -threshold {
        PI - asin(sun.cross(h).norm() / norms)
    } else if dot > threshold {
        asin(sun.cross(h).norm() / norms)
    } else {
        acos(dot / norms)
    };
    FRAC_PI_2 - angle
}

pub(super) fn orbit_normal(sample: &AttitudeSample) -> Vec3 {
    vector(sample.position_m).cross(vector(sample.velocity_m_s))
}

/// Value and first derivative of the quantities that select the side of a turn.
#[derive(Clone, Copy)]
struct Derivative {
    value: f64,
    rate: f64,
}

impl Derivative {
    fn new(value: f64, rate: f64) -> Self {
        Self { value, rate }
    }

    fn neg(self) -> Self {
        Self::new(-self.value, -self.rate)
    }

    fn mul(self, other: Self) -> Self {
        Self::new(
            self.value * other.value,
            linear_combination_2(self.rate, other.value, self.value, other.rate),
        )
    }

    fn div(self, other: Self) -> Self {
        let inv = 1.0 / other.value;
        Self::new(
            self.value * inv,
            linear_combination_2(self.rate, other.value, -self.value, other.rate) * (inv * inv),
        )
    }

    fn acos(self) -> Self {
        Self::new(
            acos(self.value),
            -(1.0 / (1.0 - self.value * self.value)).sqrt() * self.rate,
        )
    }

    fn asin(self) -> Self {
        Self::new(
            asin(self.value),
            (1.0 / (1.0 - self.value * self.value)).sqrt() * self.rate,
        )
    }

    fn cos(self) -> Self {
        let (sin, cos) = sin_cos(self.value);
        Self::new(cos, -sin * self.rate)
    }

    fn copy_sign(self, sign: f64) -> Self {
        if copy_sign(1.0, self.value) == copy_sign(1.0, sign) {
            self
        } else {
            self.neg()
        }
    }
}

type FieldVector = [Derivative; 3];

fn field_vector(pos: [f64; 3], vel: [f64; 3]) -> FieldVector {
    std::array::from_fn(|i| Derivative::new(pos[i], vel[i]))
}

fn scaled_field_vector(pos: [f64; 3], vel: [f64; 3]) -> FieldVector {
    let largest = pos.into_iter().map(f64::abs).fold(0.0, f64::max);
    let shift = -exact_exponent(largest);
    field_vector(
        pos.map(|x| libm::ldexp(x, shift)),
        vel.map(|x| libm::ldexp(x, shift)),
    )
}

fn field_norm(a: FieldVector) -> Derivative {
    let [x, y, z] = a;
    let value = (x.value * x.value + y.value * y.value + z.value * z.value).sqrt();
    let rate =
        (2.0 * x.value * x.rate + 2.0 * y.value * y.rate + 2.0 * z.value * z.rate) / (2.0 * value);
    Derivative::new(value, rate)
}

fn field_dot(a: FieldVector, b: FieldVector) -> Derivative {
    let av = a.map(|x| x.value);
    let bv = b.map(|x| x.value);
    let mut left = [0.0; 6];
    let mut right = [0.0; 6];
    for i in 0..3 {
        [left[2 * i], left[2 * i + 1]] = [av[i], a[i].rate];
        [right[2 * i], right[2 * i + 1]] = [b[i].rate, bv[i]];
    }
    Derivative::new(
        vector(av).dot(vector(bv)),
        linear_combination_arr(&left, &right),
    )
}

fn field_cross(a: FieldVector, b: FieldVector) -> FieldVector {
    std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let (u, v, w, x) = (a[j], b[k], a[k].neg(), b[j]);
        Derivative::new(
            linear_combination_2(u.value, v.value, w.value, x.value),
            linear_combination_4(
                u.value, v.rate, u.rate, v.value, w.value, x.rate, w.rate, x.value,
            ),
        )
    })
}

struct Context<'a, T: ?Sized> {
    t_s: f64,
    date: Date,
    trajectory: &'a T,
    sample: &'a AttitudeSample,
    p: Vec3,
    v: Vec3,
    h: Vec3,
    sun: Vec3,
    mu_rate: f64,
    svb_cos: f64,
    field_beta: Derivative,
    delta: Derivative,
    span: Option<TurnSpan>,
}

impl<'a, T: AttitudeTrajectory + ?Sized> Context<'a, T> {
    fn new(
        t_s: f64,
        date: Date,
        trajectory: &'a T,
        sample: &'a AttitudeSample,
        span: Option<TurnSpan>,
    ) -> Result<Self, GnssAttitudeError> {
        let p = vector(sample.position_m);
        let v = vector(sample.velocity_m_s);
        let h = orbit_normal(sample);
        let sun = vector(sample.sun_position_m);
        let p2 = p.norm_sq();
        let rate_vector = h.scalar_mul(1.0 / p2);
        let mu_rate = if p2.is_normal() && rate_vector.norm_sq().is_normal() {
            rate_vector.norm()
        } else {
            super::geometry::scaled_orbit_rate(sample).unwrap_or_else(|| rate_vector.norm())
        };
        let (acceleration, sun_velocity) =
            trajectory.derivatives(t_s).unwrap_or(([0.0; 3], [0.0; 3]));
        for (field, components) in [
            ("satellite_acceleration_m_s2", acceleration),
            ("sun_velocity_m_s", sun_velocity),
        ] {
            if !components.into_iter().all(f64::is_finite) {
                return Err(GnssAttitudeError::NonFinite { field });
            }
        }
        let field = if p2.is_normal() && h.norm_sq().is_normal() && sun.norm_sq().is_normal() {
            field_vector
        } else {
            scaled_field_vector
        };
        let pf = field(sample.position_m, sample.velocity_m_s);
        let vf = field(sample.velocity_m_s, acceleration);
        let sf = field(sample.sun_position_m, sun_velocity);
        let hf = field_cross(pf, vf);
        let svb = field_dot(sf, pf).div(field_norm(sf).mul(field_norm(pf)));
        let dot = field_dot(sf, hf);
        let norms = field_norm(sf).mul(field_norm(hf));
        let threshold = norms.value * 0.9999;
        let angle = if dot.value < -threshold || dot.value > threshold {
            let angle = field_norm(field_cross(sf, hf)).div(norms).asin();
            if dot.value < 0.0 {
                Derivative::new(PI - angle.value, -angle.rate)
            } else {
                angle
            }
        } else {
            dot.div(norms).acos()
        };
        let field_beta = Derivative::new(-angle.value + FRAC_PI_2, -angle.rate);
        let abs_delta = if svb.value <= 0.0 { svb.neg() } else { svb }
            .div(field_beta.cos())
            .acos();
        let delta = abs_delta.copy_sign(-abs_delta.rate);
        Ok(Self {
            t_s,
            date,
            trajectory,
            sample,
            p,
            v,
            h,
            sun,
            mu_rate,
            svb_cos: svb.value,
            field_beta,
            delta,
            span,
        })
    }

    fn no_end(&self) -> GnssAttitudeError {
        GnssAttitudeError::TurnEndNotFound { t_s: self.t_s }
    }

    fn sample_at(&self, date: Date) -> Result<AttitudeSample, GnssAttitudeError> {
        sample_at(self.trajectory, date.seconds())
    }

    fn noon(&self) -> bool {
        self.svb_cos > 0.0
    }

    fn region(&self, cos_night: f64, cos_noon: f64) -> bool {
        self.svb_cos < cos_night || self.svb_cos > cos_noon || self.active_span().is_some()
    }

    fn project(&self, angle: f64) -> f64 {
        acos(cos(angle) / cos(beta(self.sample)))
    }

    fn active_span(&self) -> Option<TurnSpan> {
        self.span.filter(|span| span.contains(self.date))
    }

    fn set_half_span(&mut self, half_span: f64, margin: f64) {
        let start = self
            .date
            .shifted((self.delta.value - half_span) / self.mu_rate);
        let end = self
            .date
            .shifted((self.delta.value + half_span) / self.mu_rate);
        if let Some(span) = &mut self.span {
            span.update_start(start, self.date);
            span.update_end(end, self.date);
        } else {
            self.span = Some(TurnSpan::new(start, end, self.date, margin));
        }
    }

    fn secured_beta(&self, span: TurnSpan) -> Result<f64, GnssAttitudeError> {
        if self.field_beta.value.abs() < to_radians(0.07) {
            Ok(beta(&self.sample_at(span.start)?))
        } else {
            Ok(self.field_beta.value)
        }
    }

    fn linear_model_active(
        &mut self,
        linear_phi: f64,
        phi_dot: f64,
        span: TurnSpan,
    ) -> Result<bool, GnssAttitudeError> {
        let mut yaw_reached = |dt: f64| {
            let sample = self.sample_at(self.date.shifted(dt))?;
            let p = vector(sample.position_m);
            let h = p.cross(vector(sample.velocity_m_s));
            let sun = vector(sample.sun_position_m);
            let error = || GnssAttitudeError::DegenerateGeometry {
                t_s: Some(self.t_s),
            };
            let p_unit = super::geometry::unit_vector(p).ok_or_else(error)?;
            let h_unit = super::geometry::unit_orbit_normal(&sample, h).ok_or_else(error)?;
            let raw_target_x = p.cross(sun.cross(p));
            let target_x = if raw_target_x.norm_sq().is_normal() {
                raw_target_x.normalize()
            } else {
                let sun_unit = super::geometry::unit_vector(sun).ok_or_else(error)?;
                super::geometry::unit_vector(p_unit.cross(sun_unit.cross(p_unit)))
            }
            .ok_or_else(error)?;
            let (s, c) = sin_cos(linear_phi + dt * phi_dot);
            let omega = Vec3::from_scaled(-phi_dot, p_unit);
            let current_x = Vec3::lincomb2(-s, h_unit, -c, p_unit.cross(h_unit));
            Ok(target_x.dot(omega.cross(current_x)))
        };

        let dt0 = span.end.duration_from(self.date);
        let full_turn = TAU / phi_dot.abs();
        let dt_min = min(span.start.duration_from(self.date), dt0 - 60.0);
        let dt_max = max(dt_min + full_turn, dt0 + 60.0);
        let [lo, hi] = brent::bracket(
            &mut yaw_reached,
            dt0,
            dt_min,
            dt_max,
            full_turn / 100.0,
            100,
        )?
        .ok_or_else(|| self.no_end())?;
        let bounds = if yaw_reached(lo)? <= 0.0 {
            brent::bracket(
                &mut yaw_reached,
                0.5 * (lo + hi + full_turn),
                hi,
                hi + full_turn,
                full_turn / 100.0,
                100,
            )?
            .ok_or_else(|| self.no_end())?
        } else {
            [lo, hi]
        };
        let dt =
            brent::solve(&mut yaw_reached, bounds, 1.0e-3, 100)?.ok_or_else(|| self.no_end())?;
        self.span
            .as_mut()
            .unwrap()
            .update_end(self.date.shifted(dt), self.date);
        Ok(dt > 0.0)
    }

    fn gps(
        &mut self,
        rate: f64,
        bias: f64,
        limit: Option<f64>,
        iif: bool,
    ) -> Result<Correction, GnssAttitudeError> {
        let a_noon = atan(self.mu_rate / rate);
        let c_noon = cos(a_noon);
        let c_night = limit.map_or(-c_noon, cos);
        if !self.region(c_night, c_noon) {
            return Ok(Correction::Nominal);
        }
        let half_span = match limit {
            Some(limit) if !self.noon() => self.project(limit - PI),
            _ => {
                let abs_beta = beta(self.sample).abs();
                abs_beta * (a_noon / abs_beta - 1.0).sqrt()
            }
        };
        self.set_half_span(half_span, 1800.0);
        let Some(span) = self.active_span() else {
            return Ok(Correction::Nominal);
        };

        let beta = self.secured_beta(span)?;
        let half_span = 0.5 * span.duration() * self.mu_rate;
        let phi_start = phi(beta, copy_sign(half_span, self.svb_cos));
        let (mode, phi_dot) = if self.noon() {
            let reversed = if iif {
                beta > bias && beta < 0.0
            } else {
                beta > 0.0 && beta < bias
            };
            let rate = copy_sign(rate, beta);
            (AttitudeMode::NoonTurn, if reversed { rate } else { -rate })
        } else if limit.is_none() {
            (AttitudeMode::MidnightTurn, copy_sign(rate, beta))
        } else if iif {
            let phi_end = phi(beta, copy_sign(half_span, -self.svb_cos));
            (
                AttitudeMode::Shadow,
                (phi_end - phi_start) / span.duration(),
            )
        } else {
            (AttitudeMode::Shadow, rate)
        };
        let linear_phi = phi_start + phi_dot * self.date.duration_from(span.start);
        Ok(if self.linear_model_active(linear_phi, phi_dot, span)? {
            Correction::Turn(mode, linear_phi)
        } else {
            Correction::Nominal
        })
    }

    fn glonass(&mut self, rate: f64, limit: f64) -> Result<Correction, GnssAttitudeError> {
        let real_beta = beta(self.sample);
        let mut a_noon = atan(self.mu_rate / rate);
        if real_beta.abs() < a_noon {
            let mut f = |yaw_end: f64| {
                let delta = self.mu_rate * yaw_end / rate;
                Ok(yaw_end - 0.5 * (phi(real_beta, delta) - phi(real_beta, -delta)).abs())
            };
            let bounds = brent::bracket(&mut f, to_radians(75.0), 0.0, PI, 1.0, i32::MAX as usize)?
                .ok_or_else(|| self.no_end())?;
            let yaw_end = brent::solve(&mut f, bounds, 1.0e-8, 50)?.ok_or_else(|| self.no_end())?;
            a_noon = self.mu_rate * yaw_end / rate;
        }
        if !self.region(cos(limit), cos(a_noon)) {
            return Ok(Correction::Nominal);
        }
        let half_span = if self.noon() {
            a_noon
        } else {
            self.project(limit - PI)
        };
        self.set_half_span(half_span, 0.0);
        let Some(span) = self.active_span() else {
            return Ok(Correction::Nominal);
        };

        let beta = self.secured_beta(span)?;
        let half_span = 0.5 * span.duration() * self.mu_rate;
        let phi_start = phi(beta, copy_sign(half_span, self.svb_cos));
        let phi_end = phi(beta, copy_sign(half_span, -self.svb_cos));
        let dt = self.date.duration_from(span.start);
        let rate = copy_sign(rate, beta);
        if self.noon() {
            Ok(Correction::Turn(
                AttitudeMode::NoonTurn,
                phi_start + (-rate) * dt,
            ))
        } else {
            let linear_phi = phi_start + rate * dt;
            let ratio = phi_end / linear_phi;
            let yaw = if (0.0..=1.0).contains(&ratio) || ratio.is_nan() {
                linear_phi
            } else {
                phi_end
            };
            Ok(Correction::Turn(AttitudeMode::Shadow, yaw))
        }
    }

    fn galileo(&mut self, beta_x: f64, beta_y: f64) -> Result<Correction, GnssAttitudeError> {
        let c_noon = cos(beta_x);
        if !(self.field_beta.value.abs() < beta_y && self.region(-c_noon, c_noon)) {
            return Ok(Correction::Nominal);
        }
        let half_span = if self.noon() {
            beta_x
        } else {
            self.project(beta_x)
        };
        self.set_half_span(half_span, 0.0);
        let Some(span) = self.active_span() else {
            return Ok(Correction::Nominal);
        };
        let (sin_beta, cos_beta) = sin_cos(self.field_beta.value);
        let sin_y = copy_sign(sin(beta_y), self.secured_beta(span)?);
        let sd = sin_cos(self.delta.value).0 * copy_sign(1.0, -self.svb_cos * self.delta.rate);
        let c = sd * cos_beta;
        let shy = (-sin_beta - sin_y
            + (sin_beta - sin_y) * sin_cos(c.abs() * (PI * (1.0 / sin(beta_x)))).1)
            * 0.5;
        let mode = if self.noon() {
            AttitudeMode::NoonTurn
        } else {
            AttitudeMode::MidnightTurn
        };
        Ok(Correction::Turn(mode, atan2(shy, c)))
    }

    fn beidou(&self, ys_to_on: f64, on_to_ys: f64) -> Result<Correction, GnssAttitudeError> {
        let beta_now = beta(self.sample);
        let approx_period = TAU / self.mu_rate;
        let earlier = self.date.shifted(-approx_period);
        let variation = beta_now - beta(&self.sample_at(earlier)?);
        let delta = self.project(PI - acos(self.svb_cos));
        let delta = if self.v.dot(self.sun) >= 0.0 {
            delta
        } else {
            -delta
        };
        let abs_beta = beta_now.abs();
        if abs_beta <= ys_to_on - variation.abs() {
            return Ok(Correction::OrbitNormal);
        }
        if abs_beta > on_to_ys + variation.abs() {
            return Ok(Correction::Nominal);
        }

        let decreasing = beta_now * variation <= 0.0;
        if decreasing && abs_beta >= ys_to_on {
            return Ok(Correction::Nominal);
        }
        if !decreasing && abs_beta <= on_to_ys {
            return Ok(Correction::OrbitNormal);
        }

        let a = delta - 0.5 * PI;
        let angle_since_quadrature = a - TAU * ((a + PI - PI) / TAU).floor();
        let quadrature = self.date.shifted(-(angle_since_quadrature / self.mu_rate));
        let beta_quadrature = beta(&self.sample_at(quadrature)?);
        let limit = if decreasing { ys_to_on } else { on_to_ys };
        Ok(if beta_quadrature.abs() <= limit {
            Correction::OrbitNormal
        } else {
            Correction::Nominal
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct TurnSpan {
    start: Date,
    end: Date,
    end_with_margin: Date,
    margin: f64,
    start_projection: f64,
    end_projection: f64,
}

impl TurnSpan {
    fn new(start: Date, end: Date, date: Date, margin: f64) -> Self {
        let end_with_margin = end.shifted(margin);
        Self {
            start,
            end,
            end_with_margin,
            margin,
            start_projection: start.duration_from(date).abs(),
            end_projection: end_with_margin.duration_from(date).abs(),
        }
    }

    fn update_start(&mut self, start: Date, date: Date) {
        let projection = start.duration_from(date).abs();
        if projection <= self.start_projection {
            self.start = start;
            self.start_projection = projection;
        }
    }

    fn update_end(&mut self, end: Date, date: Date) {
        let projection = end.duration_from(date).abs();
        if projection <= self.end_projection {
            self.end = end;
            self.end_with_margin = end.shifted(self.margin);
            self.end_projection = projection;
        }
    }

    fn contains(self, date: Date) -> bool {
        date.duration_from(self.start) >= 0.0 && date.duration_from(self.end_with_margin) <= 0.0
    }

    fn duration(self) -> f64 {
        self.end.duration_from(self.start)
    }
}

/// The insertion and ceiling-search order of Orekit's turn set. An end-date
/// update mutates the key in place, so a span must stay at its tree node.
#[derive(Debug, Default)]
pub(super) struct TurnCache {
    root: Option<usize>,
    nodes: Vec<TurnNode>,
}

#[derive(Debug)]
struct TurnNode {
    span: TurnSpan,
    parent: Option<usize>,
    children: [Option<usize>; 2],
    red: bool,
}

impl TurnCache {
    fn covering(&self, date: Date) -> Option<usize> {
        let mut current = self.root;
        let mut ceiling = None;
        while let Some(index) = current {
            let node = &self.nodes[index];
            match date.chronological_cmp(node.span.end_with_margin) {
                Ordering::Equal => {
                    ceiling = current;
                    break;
                }
                Ordering::Less => {
                    ceiling = current;
                    current = node.children[0];
                }
                Ordering::Greater => current = node.children[1],
            }
        }
        ceiling.filter(|&index| self.nodes[index].span.contains(date))
    }

    fn insert(&mut self, span: TurnSpan) {
        let mut link = &self.root;
        let mut parent = None;
        let mut side = 0;
        while let Some(index) = *link {
            side = match span
                .end_with_margin
                .chronological_cmp(self.nodes[index].span.end_with_margin)
            {
                Ordering::Less => 0,
                Ordering::Greater => 1,
                Ordering::Equal => return,
            };
            parent = Some(index);
            link = &self.nodes[index].children[side];
        }

        let index = self.nodes.len();
        self.nodes.push(TurnNode {
            span,
            parent,
            children: [None; 2],
            red: parent.is_some(),
        });
        if let Some(parent) = parent {
            self.nodes[parent].children[side] = Some(index);
            self.balance_after_insert(index);
        } else {
            self.root = Some(index);
        }
    }

    fn side(&self, parent: usize, child: usize) -> usize {
        usize::from(self.nodes[parent].children[1] == Some(child))
    }

    fn rotate(&mut self, parent: usize, side: usize) {
        let pivot = self.nodes[parent].children[side].unwrap();
        let inner = self.nodes[pivot].children[1 - side];
        let grandparent = self.nodes[parent].parent;
        self.nodes[parent].children[side] = inner;
        if let Some(inner) = inner {
            self.nodes[inner].parent = Some(parent);
        }
        self.nodes[pivot].parent = grandparent;
        if let Some(grandparent) = grandparent {
            let side = self.side(grandparent, parent);
            self.nodes[grandparent].children[side] = Some(pivot);
        } else {
            self.root = Some(pivot);
        }
        self.nodes[pivot].children[1 - side] = Some(parent);
        self.nodes[parent].parent = Some(pivot);
    }

    fn balance_after_insert(&mut self, mut node: usize) {
        while let Some(mut parent) = self.nodes[node].parent.filter(|&i| self.nodes[i].red) {
            let grandparent = self.nodes[parent].parent.unwrap();
            let side = self.side(grandparent, parent);
            if let Some(uncle) =
                self.nodes[grandparent].children[1 - side].filter(|&i| self.nodes[i].red)
            {
                self.nodes[parent].red = false;
                self.nodes[uncle].red = false;
                self.nodes[grandparent].red = true;
                node = grandparent;
            } else {
                if self.side(parent, node) != side {
                    self.rotate(parent, 1 - side);
                    parent = node;
                }
                self.nodes[parent].red = false;
                self.nodes[grandparent].red = true;
                self.rotate(grandparent, side);
                break;
            }
        }
        self.nodes[self.root.unwrap()].red = false;
    }
}

fn phi(beta: f64, angle: f64) -> f64 {
    atan2(-tan(beta), sin(angle))
}

enum Correction {
    Nominal,
    Turn(AttitudeMode, f64),
    OrbitNormal,
}

pub(super) fn evaluate<T: AttitudeTrajectory + ?Sized>(
    law: &GnssAttitudeLaw,
    t_s: f64,
    date: Date,
    trajectory: &T,
    sample: &AttitudeSample,
    cache: Option<&mut TurnCache>,
) -> Result<Option<(AttitudeMode, Orientation)>, GnssAttitudeError> {
    let cached = cache.as_ref().and_then(|cache| {
        cache
            .covering(date)
            .map(|index| (index, cache.nodes[index].span))
    });
    let mut ctx = Context::new(t_s, date, trajectory, sample, cached.map(|(_, span)| span))?;
    let correction = ctx.corrected(law);
    if let (Some(cache), Some(span)) = (cache, ctx.span) {
        if let Some((index, _)) = cached {
            cache.nodes[index].span = span;
        } else if correction.is_ok() {
            cache.insert(span);
        }
    }
    ctx.orientation(correction?)
}

impl<T: AttitudeTrajectory + ?Sized> Context<'_, T> {
    fn corrected(&mut self, law: &GnssAttitudeLaw) -> Result<Correction, GnssAttitudeError> {
        match *law {
            GnssAttitudeLaw::GpsIIA {
                yaw_rate_rad_s,
                yaw_bias_rad,
                shadow_limit_rad,
            } => self.gps(yaw_rate_rad_s, yaw_bias_rad, Some(shadow_limit_rad), false),
            GnssAttitudeLaw::GpsIIR { yaw_rate_rad_s } => {
                self.gps(yaw_rate_rad_s, 0.0, None, false)
            }
            GnssAttitudeLaw::GpsIIF {
                yaw_rate_rad_s,
                yaw_bias_rad,
                shadow_limit_rad,
            } => self.gps(yaw_rate_rad_s, yaw_bias_rad, Some(shadow_limit_rad), true),
            GnssAttitudeLaw::GlonassM {
                yaw_rate_rad_s,
                shadow_limit_rad,
            } => self.glonass(yaw_rate_rad_s, shadow_limit_rad),
            GnssAttitudeLaw::GalileoIov {
                beta_x_rad,
                beta_y_rad,
            } => self.galileo(beta_x_rad, beta_y_rad),
            GnssAttitudeLaw::GalileoIovYawRate { yaw_rate_rad_s } => self.galileo(
                super::GALILEO_IOV_BETA_X_RAD,
                atan(self.mu_rate / yaw_rate_rad_s),
            ),
            GnssAttitudeLaw::BeidouOrbitNormalSwitch {
                ys_to_on_beta_rad,
                on_to_ys_beta_rad,
            } => self.beidou(ys_to_on_beta_rad, on_to_ys_beta_rad),
            GnssAttitudeLaw::OrbitNormal => Ok(Correction::OrbitNormal),
            _ => unreachable!("law is evaluated with its published geometry"),
        }
    }

    fn orientation(
        &self,
        correction: Correction,
    ) -> Result<Option<(AttitudeMode, Orientation)>, GnssAttitudeError> {
        let error = || GnssAttitudeError::DegenerateGeometry {
            t_s: Some(self.t_s),
        };
        let normal = super::geometry::unit_orbit_normal(self.sample, self.h).ok_or_else(error)?;
        let (mode, q) = match correction {
            Correction::Nominal => return Ok(None),
            Correction::OrbitNormal => (
                AttitudeMode::OrbitNormal,
                if self.p.norm_sq().is_normal() && self.h.norm_sq().is_normal() {
                    Rotation::from_vector_pairs(self.p, self.h, MINUS_Z, MINUS_Y)
                } else {
                    Rotation::from_vector_pairs(
                        super::geometry::unit_vector(self.p).ok_or_else(error)?,
                        normal,
                        MINUS_Z,
                        MINUS_Y,
                    )
                },
            ),
            Correction::Turn(mode, yaw) => {
                let (s, c) = sin_cos(yaw);
                let p = super::geometry::unit_vector(self.p).ok_or_else(error)?;
                (
                    mode,
                    Rotation::from_vector_pairs(p, normal, MINUS_Z, Vec3::new(-s, -c, 0.0)),
                )
            }
        };
        Ok(Some((mode, Orientation::new(q.ok_or_else(error)?, normal))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_span_contains_dates_between_infinite_offsets() {
        let date = Date::Finite(0);
        let limit = -(i64::MIN as f64);
        let outside = f64::from_bits(limit.to_bits() + 1);
        let past = date.shifted(-outside);
        let future = date.shifted(outside);
        assert_eq!(past, Date::PastInfinity);
        assert_eq!(future, Date::FutureInfinity);
        assert_eq!(
            date.shifted(limit),
            Date::Finite(i128::from(i64::MAX) * Date::ATTOS)
        );
        assert_eq!(
            date.shifted(-limit),
            Date::Finite(i128::from(i64::MIN) * Date::ATTOS)
        );
        assert!(TurnSpan::new(past, future, date, 1800.0).contains(date));
        assert!(!TurnSpan::new(past, past, date, 1800.0).contains(date));
        assert!(!TurnSpan::new(future, future, date, 1800.0).contains(date));
        assert!(!TurnSpan::new(Date::NaN, future, date, 1800.0).contains(date));
    }
}
