//! Satellite, Sun and orbit-plane geometry shared by the GNSS attitude laws.

use super::{AttitudeSample, AttitudeTrajectory, GnssAttitudeError};
use crate::astro::angles::{beta_angle_from_cos_rad, scaled_angle, scaled_vector_angle};
use crate::astro::math::ad::{exact_collinear3, exact_dot3_is_zero, ScaledVec3, Vec3};
use crate::astro::math::vec3::{add3, cross3, dot3, neg3, norm3, scale3, sub3, unit3};
use crate::tolerances::YAW_SINGULARITY_EPS_RAD;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// The square of the sine `2^-10` of the angle between two vectors below which
/// their unit normal comes from the compensated product. The plain product of
/// unit vectors is off by a few units in the last place of 1, so above this
/// angle its direction is within `1e-12`.
pub(super) const NEAR_PARALLEL_SINE_SQUARED: f64 = 1.0 / (1_u64 << 20) as f64;

/// Nominal yaw steering formed with RTKLIB's `sat_yaw` and `yaw_angle`
/// arithmetic, in the same operation order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RtklibNominalYaw {
    /// Yaw as RTKLIB forms it, `atan2(-tan(beta), sin(mu)) + pi`, in `[0, 2 pi]`.
    pub(crate) yaw_rad: f64,
    /// Sun elevation above the orbit plane.
    pub(crate) beta_rad: f64,
    /// Unit body X axis.
    pub(crate) x: [f64; 3],
    /// Unit body Y axis.
    pub(crate) y: [f64; 3],
    /// Unit position vector; body Z is its negative.
    pub(crate) e_r: [f64; 3],
}

/// RTKLIB nominal yaw for a satellite at `position` moving with `velocity`
/// (both in one frame in which `velocity` is the inertial velocity direction)
/// and the Sun at `sun`, all in that frame.
///
/// Returns `None` where RTKLIB's unit vectors are undefined: a zero position,
/// Sun vector, orbit normal (`position x velocity`) or `sun x normal`.
///
/// The arithmetic and its order are RTKLIB's: the PPP wind-up correction calls
/// this and must keep its bits. Unrepresentable norms use scaled unit vectors.
pub(crate) fn rtklib_nominal_yaw(
    position: [f64; 3],
    velocity: [f64; 3],
    sun: [f64; 3],
) -> Option<RtklibNominalYaw> {
    let n = cross3(position, velocity);
    let p = cross3(sun, n);

    let unit = |v: [f64; 3]| {
        if norm3(v).is_finite() {
            unit3(v)
        } else {
            None
        }
    };
    let (es, esun, en, ep) = match (unit(position), unit(sun), unit(n), unit(p)) {
        (Some(es), Some(esun), Some(en), Some(ep)) => (es, esun, en, ep),
        _ => return compensated_nominal_yaw(position, velocity, sun),
    };
    Some(nominal_yaw_from_units(es, esun, en, ep))
}

/// [`rtklib_nominal_yaw`] with unit vectors from compensated products with a
/// separate exponent.
fn compensated_nominal_yaw(
    position: [f64; 3],
    velocity: [f64; 3],
    sun: [f64; 3],
) -> Option<RtklibNominalYaw> {
    let position = scaled(position);
    let sun = scaled(sun);
    let n = position.cross(scaled(velocity));
    let p = sun.cross(n);
    let components = |v: Vec3| [v.x, v.y, v.z];
    Some(nominal_yaw_from_units(
        components(position.normalize()?.0),
        components(sun.normalize()?.0),
        components(n.normalize()?.0),
        components(p.normalize()?.0),
    ))
}

/// Nominal yaw steering with the Sun parallel or antiparallel to the position:
/// [`rtklib_nominal_yaw`], or [`compensated_nominal_yaw`] where the plain
/// products leave its axes out of the right angle or its vectors out of unit
/// length.
pub(super) fn radial_sun_nominal_yaw(sample: &AttitudeSample) -> Option<RtklibNominalYaw> {
    let (r, v, s) = (
        sample.position_m,
        sample.velocity_m_s,
        sample.sun_position_m,
    );
    let n = cross3(r, v);
    let p = cross3(s, n);
    if nearly_parallel(r, v, n) || [r, s, n, p].iter().any(|&a| !dot3(a, a).is_normal()) {
        compensated_nominal_yaw(r, v, s)
    } else {
        rtklib_nominal_yaw(r, v, s)
    }
}

/// The yaw and axes RTKLIB forms from the unit position `es`, Sun `esun`, orbit
/// normal `en` and `sun x normal` `ep`.
fn nominal_yaw_from_units(
    es: [f64; 3],
    esun: [f64; 3],
    en: [f64; 3],
    ep: [f64; 3],
) -> RtklibNominalYaw {
    let beta = beta_angle_from_cos_rad(dot3(esun, en));
    let ee = libm::acos(dot3(es, ep).clamp(-1.0, 1.0));
    let mut mu = PI / 2.0 + if dot3(es, esun) <= 0.0 { -ee } else { ee };

    if mu < -PI / 2.0 {
        mu += TAU;
    } else if mu >= PI / 2.0 {
        mu -= TAU;
    }

    let yaw = rtklib_yaw_angle(beta, mu);
    let ex = cross3(en, es);
    let cosy = libm::cos(yaw);
    let siny = libm::sin(yaw);
    let x = add3(scale3(en, -siny), scale3(ex, cosy));
    let y = add3(scale3(en, -cosy), scale3(ex, -siny));
    RtklibNominalYaw {
        yaw_rad: yaw,
        beta_rad: beta,
        x,
        y,
        e_r: es,
    }
}

/// Sun elevation above the orbit plane using RTKLIB's formula
/// (`pi / 2 - acos(unit(sun) . unit(position x velocity))`), with a compensated
/// normal where position and velocity are nearly parallel.
pub(super) fn rtklib_beta(position: [f64; 3], velocity: [f64; 3], sun: [f64; 3]) -> Option<f64> {
    let n = cross3(position, velocity);
    if dot3(sun, sun).is_normal()
        && dot3(n, n).is_normal()
        && !nearly_parallel(position, velocity, n)
    {
        return Some(beta_angle_from_cos_rad(dot3(unit3(sun)?, unit3(n)?)));
    }
    let (sun, _) = scaled(sun).normalize()?;
    let (normal, _) = scaled(position).cross(scaled(velocity)).normalize()?;
    Some(beta_angle_from_cos_rad(sun.dot(normal)))
}

/// The Sun lies along the orbit normal exactly when it is perpendicular
/// to both spanning vectors of the orbit plane.
pub(super) fn has_in_plane_sun(sample: &AttitudeSample) -> bool {
    !exact_dot3_is_zero(sample.sun_position_m, sample.position_m)
        || !exact_dot3_is_zero(sample.sun_position_m, sample.velocity_m_s)
}

fn scaled([x, y, z]: [f64; 3]) -> ScaledVec3 {
    ScaledVec3::from_vec3(Vec3::new(x, y, z))
}

fn scaled_normal(sample: &AttitudeSample) -> ScaledVec3 {
    scaled(sample.position_m).cross(scaled(sample.velocity_m_s))
}

pub(super) fn scaled_beta(sample: &AttitudeSample) -> Option<f64> {
    scaled_angle(scaled(sample.sun_position_m), scaled_normal(sample))
        .map(|angle| FRAC_PI_2 - angle)
}

/// Whether the rounding of the plain product `h = r x v` turns the unit normal
/// out of the right angle to the position by more than `1e-12`, or the squares
/// are outside the normal range and cannot tell.
fn nearly_parallel(r: [f64; 3], v: [f64; 3], h: [f64; 3]) -> bool {
    let (r2, v2) = (dot3(r, r), dot3(v, v));
    !r2.is_normal() || !v2.is_normal() || dot3(h, h) <= NEAR_PARALLEL_SINE_SQUARED * r2 * v2
}

fn cross_loses_precision(r: [f64; 3], v: [f64; 3], h: [f64; 3]) -> bool {
    // Subtraction can lose half the significand when the difference is
    // smaller than sqrt(epsilon) times either product.
    const LIMIT: f64 = 1.0 / (1_u64 << 26) as f64;
    (0..3).any(|i| {
        let product = r[(i + 1) % 3] * v[(i + 2) % 3];
        product != 0.0 && h[i].abs() <= LIMIT * product.abs()
    })
}

pub(super) fn unit_vector(v: Vec3) -> Option<Vec3> {
    if v.norm_sq().is_normal() {
        v.normalize()
    } else {
        ScaledVec3::from_vec3(v).normalize().map(|(unit, _)| unit)
    }
}

pub(super) fn unit_cross(a: Vec3, b: Vec3) -> Option<Vec3> {
    let cross = a.cross(b);
    if cross.norm_sq().is_normal() {
        cross.normalize()
    } else {
        ScaledVec3::from_vec3(a)
            .cross(ScaledVec3::from_vec3(b))
            .normalize()
            .map(|(unit, _)| unit)
    }
}

pub(super) fn unit_orbit_normal(sample: &AttitudeSample, h: Vec3) -> Option<Vec3> {
    if h.norm_sq().is_normal() {
        h.normalize()
    } else {
        scaled_normal(sample).normalize().map(|(unit, _)| unit)
    }
}

/// RTKLIB `yaw_angle` for the nominal law, including its singular branch.
fn rtklib_yaw_angle(beta: f64, mu: f64) -> f64 {
    if beta.abs() < YAW_SINGULARITY_EPS_RAD && mu.abs() < YAW_SINGULARITY_EPS_RAD {
        PI
    } else {
        libm::atan2(-libm::tan(beta), libm::sin(mu)) + PI
    }
}

/// Wrap an angle into `(-pi, pi]`.
pub(super) fn wrap_pi(angle: f64) -> f64 {
    let wrapped = angle - TAU * libm::floor((angle + PI) / TAU);
    // `wrapped` is in [-pi, pi); move -pi onto +pi.
    if wrapped <= -PI {
        wrapped + TAU
    } else {
        wrapped
    }
}

/// `acos` of a cosine formed from rounded values, which rounding can push
/// just outside [-1, 1].
pub(super) fn acos_clamped(cosine: f64) -> f64 {
    libm::acos(cosine.clamp(-1.0, 1.0))
}

/// `asin` of a sine formed from rounded values.
fn asin_clamped(sine: f64) -> f64 {
    libm::asin(sine.clamp(-1.0, 1.0))
}

/// Check the upper bound on a squared product norm.
fn check_product(field: &'static str, bound: f64) -> Result<(), GnssAttitudeError> {
    let square = bound * bound;
    if !square.is_finite() {
        Err(GnssAttitudeError::NonFinite { field })
    } else {
        Ok(())
    }
}

/// Hipparchus `Vector3D.angle`: `acos` of the normalised dot product, switching
/// to `asin` of the cross product norm within 1e-4 of parallel.
pub(super) fn vector_angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    let norm_product = norm3(a) * norm3(b);
    let dot = dot3(a, b);
    if norm_product.is_normal() && dot.is_finite() {
        let threshold = norm_product * 0.9999;
        if dot < -threshold || dot > threshold {
            let sine = norm3(cross3(a, b)) / norm_product;
            if sine.is_finite() {
                return if dot >= 0.0 {
                    asin_clamped(sine)
                } else {
                    PI - asin_clamped(sine)
                };
            }
        } else {
            return acos_clamped(dot / norm_product);
        }
    }
    scaled_vector_angle(a, b).unwrap_or(f64::NAN)
}

/// Validate a caller-supplied attitude sample for nominal yaw steering:
/// finite components and norms of the input vectors, nonzero position and
/// Sun position, and a defined orbit plane. The angle and unit normal
/// computations handle products outside the representable norm range.
pub(super) fn validate_sample(sample: &AttitudeSample) -> Result<(), GnssAttitudeError> {
    for (field, vector) in [
        ("position_m", sample.position_m),
        ("velocity_m_s", sample.velocity_m_s),
        ("sun_position_m", sample.sun_position_m),
    ] {
        if !vector.iter().all(|c| c.is_finite()) || !norm3(vector).is_finite() {
            return Err(GnssAttitudeError::NonFinite { field });
        }
    }
    for (field, vector) in [
        ("position_m", sample.position_m),
        ("sun_position_m", sample.sun_position_m),
    ] {
        if vector == [0.0; 3] {
            return Err(GnssAttitudeError::ZeroLength { field });
        }
    }
    if exact_collinear3(sample.position_m, sample.velocity_m_s) {
        return Err(GnssAttitudeError::ZeroLength {
            field: "position_m x velocity_m_s",
        });
    }
    Ok(())
}

/// Validate a trajectory sample for the attitude laws: [`validate_sample`]
/// and the further products [`Context`] forms (`sun x position` and the
/// orbital rate `|r x v| / |r|^2`).
fn validate_law_sample(sample: &AttitudeSample) -> Result<(), GnssAttitudeError> {
    validate_sample(sample)?;
    let r = norm3(sample.position_m);
    let s = norm3(sample.sun_position_m);
    // The orbital rate divides by |r|^2.
    check_product("position_m", r)?;
    check_product("sun_position_m x position_m", s * r)?;
    let relative: [f64; 3] =
        std::array::from_fn(|k| sample.sun_position_m[k] - sample.position_m[k]);
    if !norm3(relative).is_finite() {
        return Err(GnssAttitudeError::NonFinite {
            field: "sun_position_m - position_m",
        });
    }
    Ok(())
}

pub(super) fn scaled_orbit_rate(sample: &AttitudeSample) -> Option<f64> {
    let r = scaled(sample.position_m);
    Some(scaled_normal(sample).norm()?.div(r.dot(r)).to_f64())
}

fn checked_orbit_rate(mu_rate: f64) -> Result<f64, GnssAttitudeError> {
    if !mu_rate.is_finite() || mu_rate == 0.0 {
        return Err(GnssAttitudeError::NonFinite {
            field: "|position_m x velocity_m_s| / |position_m|^2",
        });
    }
    Ok(mu_rate)
}

/// Read and validate the trajectory at `t_s`.
pub(super) fn sample_at<T: AttitudeTrajectory + ?Sized>(
    trajectory: &T,
    t_s: f64,
) -> Result<AttitudeSample, GnssAttitudeError> {
    if !t_s.is_finite() {
        return Err(GnssAttitudeError::NonFinite { field: "t_s" });
    }
    let sample = trajectory
        .sample(t_s)
        .ok_or(GnssAttitudeError::TrajectoryUnavailable { t_s })?;
    validate_law_sample(&sample)?;
    Ok(sample)
}

/// Orbit and Sun geometry at one instant, in the quantities Orekit's
/// `GNSSAttitudeContext` forms.
#[derive(Debug, Clone, Copy)]
pub(super) struct Context {
    pub(super) t_s: f64,
    pub(super) position: [f64; 3],
    pub(super) sun: [f64; 3],
    /// Unit position.
    pub(super) e_r: [f64; 3],
    /// Unit orbit normal, `position x velocity`.
    pub(super) e_n: [f64; 3],
    pub(super) along: [f64; 3],
    /// Orbital angular rate `|r x v| / |r|^2`.
    pub(super) mu_rate: f64,
    /// Cosine of the Sun-Earth-satellite angle.
    pub(super) svb_cos: f64,
    /// Sun elevation above the orbit plane.
    pub(super) beta: f64,
}

impl Context {
    pub(super) fn at<T: AttitudeTrajectory + ?Sized>(
        trajectory: &T,
        t_s: f64,
    ) -> Result<Self, GnssAttitudeError> {
        let sample = sample_at(trajectory, t_s)?;
        Self::from_sample(t_s, &sample)
    }

    /// The geometry of a sample that passed [`sample_at`]'s validation.
    /// Errors when the orbital rate lies outside the representable range.
    pub(super) fn from_sample(
        t_s: f64,
        sample: &AttitudeSample,
    ) -> Result<Self, GnssAttitudeError> {
        let r = sample.position_m;
        let v = sample.velocity_m_s;
        let h = cross3(r, v);
        if nearly_parallel(r, v, h) || cross_loses_precision(r, v, h) {
            let compensated = super::orekit::orbit_normal(sample);
            if h != [compensated.x, compensated.y, compensated.z] {
                return Self::with_scaled_normal(t_s, sample);
            }
        }
        Self::with_normal(t_s, sample, h)
    }

    pub(super) fn with_normal(
        t_s: f64,
        sample: &AttitudeSample,
        h: [f64; 3],
    ) -> Result<Self, GnssAttitudeError> {
        let r = sample.position_m;
        let s = sample.sun_position_m;
        let r2 = dot3(r, r);
        if !r2.is_normal() || !dot3(h, h).is_normal() || !dot3(s, s).is_normal() {
            return Self::with_scaled_normal(t_s, sample);
        }
        let r_norm = norm3(r);
        let h_norm = norm3(h);
        let mu_rate = checked_orbit_rate(h_norm / r2)?;
        let s_norm = norm3(s);
        let e_r = scale3(r, 1.0 / r_norm);
        let e_n = scale3(h, 1.0 / h_norm);
        Ok(Self {
            t_s,
            position: r,
            sun: s,
            e_r,
            e_n,
            along: cross3(e_n, e_r),
            mu_rate,
            svb_cos: dot3(s, r) / (s_norm * r_norm),
            beta: FRAC_PI_2 - vector_angle(s, h),
        })
    }

    fn with_scaled_normal(t_s: f64, sample: &AttitudeSample) -> Result<Self, GnssAttitudeError> {
        let r = scaled(sample.position_m);
        let s = scaled(sample.sun_position_m);
        let h = scaled_normal(sample);
        let error = || GnssAttitudeError::DegenerateGeometry { t_s: Some(t_s) };
        let (e_r, _) = r.normalize().ok_or_else(error)?;
        let (e_n, h_norm) = h.normalize().ok_or_else(error)?;
        let (sun, _) = s.normalize().ok_or_else(error)?;
        let (along, _) = h.cross(r).normalize().ok_or_else(error)?;
        let components = |v: Vec3| [v.x, v.y, v.z];
        Ok(Self {
            t_s,
            position: sample.position_m,
            sun: sample.sun_position_m,
            e_r: components(e_r),
            e_n: components(e_n),
            along: components(along),
            mu_rate: checked_orbit_rate(h_norm.div(r.dot(r)).to_f64())?,
            svb_cos: sun.dot(e_r),
            beta: FRAC_PI_2 - scaled_angle(s, h).ok_or_else(error)?,
        })
    }

    pub(super) fn sun_side(&self) -> bool {
        self.svb_cos > 0.0
    }

    /// Orekit `inOrbitPlaneAbsoluteAngle`: the in-plane angle whose
    /// Sun-satellite angle is `angle` at this instant's beta.
    pub(super) fn in_orbit_plane_absolute_angle(&self, angle: f64) -> f64 {
        acos_clamped(libm::cos(angle) / libm::cos(self.beta))
    }

    /// Along-track unit vector `e_n x e_r`.
    pub(super) fn e_along(&self) -> [f64; 3] {
        self.along
    }

    /// Body axes for a yaw angle about the radial axis: Z toward the Earth,
    /// `X . e_n = -sin(yaw)` and `Y . e_n = -cos(yaw)`.
    pub(super) fn axes_for_yaw(&self, yaw: f64) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let along = self.e_along();
        let (sin_y, cos_y) = (libm::sin(yaw), libm::cos(yaw));
        let x = add3(scale3(self.e_n, -sin_y), scale3(along, cos_y));
        let y = add3(scale3(self.e_n, -cos_y), scale3(along, -sin_y));
        (x, y, neg3(self.e_r))
    }

    /// Nominal yaw from the yaw-steering axes: body Y along `sun x r`.
    pub(super) fn geometric_nominal_yaw(&self) -> f64 {
        let cross = cross3(self.sun, self.position);
        let y = if dot3(cross, cross).is_normal() {
            unit3(cross)
        } else {
            scaled(self.sun)
                .cross(scaled(self.position))
                .normalize()
                .map(|(unit, _)| [unit.x, unit.y, unit.z])
        }
        .unwrap_or([0.0; 3]);
        let x = cross3(self.e_r, y);
        libm::atan2(-dot3(x, self.e_n), -dot3(y, self.e_n))
    }

    /// In-plane argument of the satellite measured from noon (the Sun's
    /// projection on the orbit plane) in the direction of motion.
    pub(super) fn argument_from_noon(&self) -> f64 {
        let sun = if dot3(self.sun, self.sun).is_normal() {
            self.sun
        } else {
            scaled(self.sun)
                .normalize()
                .map_or(self.sun, |(u, _)| [u.x, u.y, u.z])
        };
        let sun_in_plane = sub3(sun, scale3(self.e_n, dot3(sun, self.e_n)));
        libm::atan2(
            dot3(cross3(sun_in_plane, self.e_r), self.e_n),
            dot3(sun_in_plane, self.e_r),
        )
    }
}

/// Orekit `computePhi`: yaw `atan2(-tan(beta), sin(angle))`.
pub(super) fn compute_phi(beta: f64, in_orbit_plane_angle: f64) -> f64 {
    libm::atan2(-libm::tan(beta), libm::sin(in_orbit_plane_angle))
}

/// Sun elevation above the orbit plane at `t_s`, as Orekit's
/// `GNSSAttitudeContext.beta` forms it.
pub(super) fn beta_at<T: AttitudeTrajectory + ?Sized>(
    trajectory: &T,
    t_s: f64,
) -> Result<f64, GnssAttitudeError> {
    let sample = sample_at(trajectory, t_s)?;
    Ok(Context::from_sample(t_s, &sample)?.beta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_pi_lands_in_the_half_open_interval() {
        assert_eq!(wrap_pi(PI), PI);
        assert_eq!(wrap_pi(-PI), PI);
        assert!((wrap_pi(3.0 * PI) - PI).abs() < 1e-15);
        assert!((wrap_pi(-0.5) + 0.5).abs() == 0.0);
        assert!((wrap_pi(TAU + 0.25) - 0.25).abs() < 1e-15);
    }
}
