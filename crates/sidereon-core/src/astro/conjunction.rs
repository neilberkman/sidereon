//! Conjunction geometry and collision-probability (`Pc`) computation.
//!
//! Builds the orthonormal encounter frame from two objects' relative state,
//! projects the combined position covariance into the 2D encounter plane, and
//! integrates the collision probability over the hard-body disk with several
//! independent methods (Foster 2D equal-area, Foster 2D numerical, and Alfano
//! 2005). This is the authoritative implementation; the Elixir binding is a
//! thin marshaling and input-validation layer over it.
//!
//! All positions are in km, velocities in km/s, and covariances in km^2.

mod alfano;
#[cfg(all(test, sidereon_repo_tests))]
mod oracle_tests;
mod plane;

use crate::astro::covariance::{positive_semidefinite, positive_semidefinite_sum_exact};
use crate::astro::frames::iers2010::rotation::Rotation;
use crate::astro::math::ad::Vec3;
use crate::astro::math::dyadic::squared_norm;
use crate::astro::math::fast_math;
use crate::astro::math::mat3::{inline_rxr, inline_tr, Mat3};
use crate::astro::math::special::erf;
use crate::astro::math::vec3::{norm3, sub3};
use crate::validate;
use std::f64::consts::PI;

/// Relative velocities below this (km/s) leave the encounter frame undefined.
const ZERO_REL_SPEED_EPS_KM_S: f64 = 1.0e-12;
const SIGMA_FLOOR_KM: f64 = 1.0e-12;
/// Radial samples for the Foster 2D polar-grid numerical integration.
const FOSTER_NUMERICAL_RADIAL_STEPS: usize = 20;
/// Angular samples for the Foster 2D polar-grid numerical integration.
const FOSTER_NUMERICAL_ANGULAR_STEPS: usize = 40;

/// Orthonormal encounter frame and the relative state it was built from.
///
/// The plane is spanned by `x_hat` and `z_hat`. Its normal `y_hat` points
/// along the relative velocity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EncounterFrame {
    /// Unit ECI vector for the in-plane cross-track axis. It is derived from
    /// the relative-position component orthogonal to relative velocity, or
    /// from a selected world-axis trial vector when the objects are on a
    /// collision course.
    pub x_hat: [f64; 3],
    /// Unit ECI vector in the direction of the relative velocity `v2 - v1`.
    pub y_hat: [f64; 3],
    /// ECI unit vector along the second encounter-plane axis, in the
    /// direction of `y_hat` crossed with `x_hat`.
    pub z_hat: [f64; 3],
    /// Relative ECI position `r2 - r1`, in kilometers.
    pub relative_position_km: [f64; 3],
    /// Relative ECI velocity `v2 - v1`, in kilometers per second.
    pub relative_velocity_km_s: [f64; 3],
    /// Norm in kilometers of the relative-position component orthogonal to
    /// `y_hat`; this is the miss distance used by [`CollisionPc`].
    pub miss_km: f64,
    /// Norm in kilometers per second of the reported relative velocity.
    /// Frame eligibility uses the norm of `v2 - v1` computed directly in
    /// kilometers per second and requires at least `ZERO_REL_SPEED_EPS_KM_S`.
    pub relative_speed_km_s: f64,
}

/// Collision-probability integration method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PcMethod {
    /// Foster 2D with the equal-area square approximation.
    FosterEqualArea,
    /// Foster 2D with polar-grid or conditional Gaussian integration.
    FosterNumerical,
    /// Alfano (2005) 1D Simpson's rule with analytical cross-axis integration.
    ///
    /// The default. For probabilities of 1e-7 or more its largest relative
    /// error is 7.1e-4 over 440 chosen disks, large and small against the
    /// covariance and far into its tail, and 6.2e-3 in 6000 random cases. The
    /// same figures are 9.7e-3 and 4.7e-2 for [`PcMethod::FosterNumerical`];
    /// [`PcMethod::FosterEqualArea`] can be wrong by its full value. These are
    /// measured errors, not bounds. Below about 1e-12 the error of this method
    /// can exceed the probability itself, and below 1e-20 it can return zero.
    /// [`PcMethod::FosterNumerical`] is closer there, but can be off by 20 %.
    #[default]
    Alfano2005,
}

/// One object's state for a conjunction: ECI position (km), velocity (km/s),
/// and 3x3 position covariance (km^2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConjunctionState {
    /// Object position in kilometers in the common inertial frame supplied to
    /// the solver. The TCA wrapper supplies the converted primary relative
    /// position and `[0.0; 3]` for the secondary.
    pub position_km: [f64; 3],
    /// Object velocity in kilometers per second in the common inertial frame
    /// supplied to the solver. The TCA wrapper supplies the converted primary
    /// relative velocity and `[0.0; 3]` for the secondary.
    pub velocity_km_s: [f64; 3],
    /// Object position covariance in square kilometers in the same frame as
    /// `position_km`. The solver combines the two covariances in the
    /// primary's TNW frame when its orbital axes are defined.
    pub covariance_km2: [[f64; 3]; 3],
}

/// Collision-probability result and the encounter-plane summary it came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionPc {
    /// Collision probability from the selected integration method. A negative
    /// computed value is returned as zero after finite-value validation.
    pub pc: f64,
    /// Encounter-frame miss distance in kilometers, copied from
    /// [`EncounterFrame::miss_km`].
    pub miss_km: f64,
    /// Relative-state speed in kilometers per second, copied from
    /// [`EncounterFrame::relative_speed_km_s`].
    pub relative_speed_km_s: f64,
    /// Standard deviation in kilometers along the first principal axis of the
    /// projected encounter-plane Gaussian; it is the square root of the larger
    /// covariance eigenvalue.
    pub sigma_x_km: f64,
    /// Standard deviation in kilometers along the second principal axis of the
    /// projected encounter-plane Gaussian; it is the square root of the smaller
    /// covariance eigenvalue.
    pub sigma_z_km: f64,
}

/// Why a conjunction geometry or collision-probability solve could not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConjunctionError {
    /// A numeric input or derived probability was non-finite.
    NonFinite {
        /// Static label of the input or derived output that failed finite
        /// validation.
        field: &'static str,
    },
    /// A strictly positive input was zero or negative.
    NotPositive {
        /// Static label of the value that failed a positivity or covariance
        /// validity check.
        field: &'static str,
    },
    /// The relative velocity is too small to define an encounter frame.
    UndefinedFrame,
}

impl core::fmt::Display for ConjunctionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFinite { field } => write!(f, "{field} must be finite"),
            Self::NotPositive { field } => write!(f, "{field} must be positive"),
            Self::UndefinedFrame => write!(f, "encounter frame is undefined"),
        }
    }
}

impl std::error::Error for ConjunctionError {}

/// Build the orthonormal encounter frame from two objects' states.
///
/// Returns an error when any state component is non-finite or the norm of
/// `v2 - v1` computed directly in km/s is below `ZERO_REL_SPEED_EPS_KM_S`.
pub fn encounter_frame(
    r1: [f64; 3],
    v1: [f64; 3],
    r2: [f64; 3],
    v2: [f64; 3],
) -> Result<EncounterFrame, ConjunctionError> {
    validate::finite_vec3(r1, "object1.position_km").map_err(map_conjunction_field_error)?;
    validate::finite_vec3(v1, "object1.velocity_km_s").map_err(map_conjunction_field_error)?;
    validate::finite_vec3(r2, "object2.position_km").map_err(map_conjunction_field_error)?;
    validate::finite_vec3(v2, "object2.velocity_km_s").map_err(map_conjunction_field_error)?;
    Ok(Geometry::new(r1, v1, r2, v2)?.frame)
}

const I: Vec3 = Vec3::new(1.0, 0.0, 0.0);
const J: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const K: Vec3 = Vec3::new(0.0, 0.0, 1.0);

fn vector([x, y, z]: [f64; 3]) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Hipparchus' norm of metre components, divided by 1000. Where the sum of
/// squares overflows, the components are first scaled by a power of two.
/// That leaves every rounding unchanged, so the result is the reference
/// formula's value with an unbounded exponent range.
fn norm_km<const N: usize>(components: [f64; N]) -> f64 {
    let norm = |v: [f64; N]| fast_math::sqrt(v.iter().fold(0.0, |sum, x| sum + x * x)) / 1000.0;
    let unscaled = norm(components);
    let largest = components.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if unscaled.is_finite() || !largest.is_finite() {
        return unscaled;
    }
    let shift = 508 - fast_math::get_exponent(largest);
    fast_math::scalb(norm(components.map(|x| fast_math::scalb(x, shift))), -shift)
}

/// Exponent of the power of two used for large relative states.
const RELATIVE_SHIFT: i32 = 16;

/// Orekit's metre components of `b - a`, `b * 1000 - a * 1000`, divided by
/// 2^shift, and the shift. Even with finite components a quaternion
/// rotation can overflow when it doubles a term before subtracting the
/// original component. Reserve five exponent bits for the rotations.
/// Dividing both inputs by 2^16 before conversion suffices even at the
/// largest finite value since 2 * 1000 < 2^11. This preserves the
/// significands of normal results.
fn difference_m(a: [f64; 3], b: [f64; 3]) -> ([f64; 3], i32) {
    let unscaled: [f64; 3] = std::array::from_fn(|i| b[i] * 1000.0 - a[i] * 1000.0);
    if unscaled.iter().all(|x| x.abs() <= f64::MAX / 32.0) {
        return (unscaled, 0);
    }
    let scaled = |x| fast_math::scalb(x, -RELATIVE_SHIFT) * 1000.0;
    (
        std::array::from_fn(|i| scaled(b[i]) - scaled(a[i])),
        RELATIVE_SHIFT,
    )
}

/// Metre components of a position or velocity of which only the direction is
/// used. Where a component overflows, the vector is first scaled by the power
/// of two that brings its largest component into [1, 2), which leaves the
/// direction of the rounded products unchanged.
fn direction_m(v: [f64; 3]) -> Vec3 {
    let metres = vector(v).scalar_mul(1000.0);
    if metres.x.is_finite() && metres.y.is_finite() && metres.z.is_finite() {
        return metres;
    }
    let largest = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let shift = -fast_math::get_exponent(largest);
    vector(v.map(|x| fast_math::scalb(x, shift))).scalar_mul(1000.0)
}

struct Geometry {
    frame: EncounterFrame,
    rotation: Rotation,
    velocity_for_axes: [f64; 3],
    /// Relative position and transverse components in metres divided by 2^position_shift.
    position_m: [f64; 3],
    miss_m: [f64; 2],
    position_shift: i32,
}

impl Geometry {
    fn new(
        r1: [f64; 3],
        v1: [f64; 3],
        r2: [f64; 3],
        v2: [f64; 3],
    ) -> Result<Self, ConjunctionError> {
        // Both relative vectors may carry a power-of-two scale. The axes come
        // from their directions, and the lengths are scaled back.
        let (position_m, position_shift) = difference_m(r1, r2);
        let (velocity_m_s, velocity_shift) = difference_m(v1, v2);
        let velocity_km_s = sub3(v2, v1);
        let speed_km_s = norm3(velocity_km_s);
        let km = |v: [f64; 3], shift| v.map(|x| fast_math::scalb(x / 1000.0, shift));
        let relative_position_km = km(position_m, position_shift);
        // The metre conversion can erase a nonzero difference.
        let (relative_velocity_km_s, velocity_for_axes, speed) = if velocity_m_s == [0.0; 3] {
            let speed = if speed_km_s.is_finite() {
                speed_km_s
            } else {
                let [x, y, z] = velocity_km_s;
                libm::hypot(libm::hypot(x, y), z)
            };
            (velocity_km_s, velocity_km_s, speed)
        } else {
            (
                km(velocity_m_s, velocity_shift),
                velocity_m_s,
                fast_math::scalb(norm_km(velocity_m_s), velocity_shift),
            )
        };
        validate::finite_vec3(relative_position_km, "frame.relative_position_km")
            .map_err(map_conjunction_field_error)?;
        validate::finite_vec3(relative_velocity_km_s, "frame.relative_velocity_km_s")
            .map_err(map_conjunction_field_error)?;
        validate::finite(speed, "frame.relative_speed_km_s")
            .map_err(map_conjunction_field_error)?;
        if speed_km_s < ZERO_REL_SPEED_EPS_KM_S {
            return Err(ConjunctionError::UndefinedFrame);
        }
        let along = vector(velocity_for_axes)
            .normalize()
            .ok_or(ConjunctionError::UndefinedFrame)?;
        let cross = along.cross(vector(position_m));
        let axes = |cross| Rotation::from_vector_pairs(cross, along, J, K);
        let rotation = axes(cross)
            .or_else(|| {
                // At zero projected separation any transverse axis defines the same disk.
                let seed = if along.x.abs() < 0.9 { I } else { J };
                axes(along.cross(seed))
            })
            .ok_or(ConjunctionError::UndefinedFrame)?;
        let [x_hat, z_hat, y_hat] = rotation.matrix();
        let [x, z, _] = rotation.apply(position_m);
        let frame = EncounterFrame {
            x_hat,
            y_hat,
            z_hat,
            relative_position_km,
            relative_velocity_km_s,
            miss_km: fast_math::scalb(norm_km([x, z]), position_shift),
            relative_speed_km_s: speed,
        };
        validate_encounter_frame(&frame)?;
        Ok(Self {
            frame,
            rotation,
            velocity_for_axes,
            position_m,
            miss_m: [x, z],
            position_shift,
        })
    }

    fn contains_point(&self, radius_km: f64) -> bool {
        let [x, z] = self.miss_m;
        if x * x + z * z < f64::MIN_POSITIVE {
            // Compare in the frame's metre units before the squared norm
            // underflows or the conversion to kilometres loses a boundary step.
            let radius_m = fast_math::scalb(radius_km, -self.position_shift) * 1000.0;
            squared_norm(&[radius_m])
                .is_none_or(|radius_sq| squared_norm(&[x, z]).unwrap() <= radius_sq)
        } else {
            self.frame.miss_km <= radius_km
        }
    }

    fn orbital_rotations(&self, primary: &ConjunctionState) -> Option<(Rotation, Rotation)> {
        let position = direction_m(primary.position_km);
        let velocity = direction_m(primary.velocity_km_s);
        // A relative state or a stationary primary can have no orbital TNW axes.
        Rotation::from_vector_pairs(velocity, position.cross(velocity), I, K)
            .map(|tnw| (tnw, tnw.inverse().then(self.rotation)))
    }

    fn plane_miss(&self, position: [f64; 3], tnw: Option<(Rotation, Rotation)>) -> [f64; 2] {
        let [x, z, _] = match tnw {
            Some((tnw, encounter)) => encounter.apply(tnw.apply(position)),
            None => self.rotation.apply(position),
        };
        [x + 0.0, z + 0.0]
    }

    /// The combined plane covariance in m^2 divided by 2^variance_shift, the
    /// plane miss in metres divided by 2^position_shift, and variance_shift.
    ///
    /// The shift is zero where every plane entry is finite. Otherwise both
    /// covariances are divided by 2^32 before the conversion to m^2: finite
    /// entries are below 2^1024 km^2, so the converted entries are below
    /// 2^1012 m^2, each rotation's sums are within 9 times its largest input
    /// entry and the sum of two is within 2 times, which keeps every
    /// intermediate below 2^1020 m^2. A power of two leaves the roundings of
    /// normal values unchanged, so the entries are the formula's values,
    /// divided by 2^32, with an unbounded exponent range.
    fn orbital_plane(
        &self,
        a: &ConjunctionState,
        b: &ConjunctionState,
    ) -> ([[f64; 2]; 2], [f64; 2], i32) {
        let tnw = self.orbital_rotations(a);
        let miss = self.plane_miss(self.position_m, tnw);
        let plane = |shift: i32| {
            let si = |cov: Mat3| cov.map(|row| row.map(|x| fast_math::scalb(x, -shift) * 1e6));
            let c1 = si(a.covariance_km2);
            let c2 = si(b.covariance_km2);
            let cov = match tnw {
                Some((tnw, encounter)) => {
                    let t = tnw.matrix();
                    let both = add_cov(&rotate_cov(&t, &c1), &rotate_cov(&t, &c2));
                    rotate_cov(&encounter.matrix(), &both)
                }
                None => rotate_cov(&self.rotation.matrix(), &add_cov(&c1, &c2)),
            };
            [[cov[0][0], cov[0][1]], [cov[1][0], cov[1][1]]]
        };
        let cov = plane(0);
        if cov.as_flattened().iter().all(|x| x.is_finite()) {
            return (cov, miss, 0);
        }
        (plane(VARIANCE_SHIFT), miss, VARIANCE_SHIFT)
    }
}

/// Exponent of the power of two by which covariances whose plane entries
/// overflow in m^2 are divided. It is even, so the deviations are divided by
/// 2^16 without rounding.
const VARIANCE_SHIFT: i32 = 32;

fn rotate_cov(r: &Mat3, c: &Mat3) -> Mat3 {
    inline_rxr(r, &inline_rxr(c, &inline_tr(r)))
}

/// Project a 3x3 ECI position covariance into the 2D encounter plane `(x, z)`.
///
/// Computes `R * C * R^T` where the rows of `R` are `x_hat` and `z_hat`. The
/// accumulation order matches the reference so the result is bit-exact.
pub fn encounter_plane_covariance(
    frame: &EncounterFrame,
    cov: &[[f64; 3]; 3],
) -> Result<[[f64; 2]; 2], ConjunctionError> {
    validate_encounter_frame(frame)?;
    validate_covariance(cov, "covariance_km2")?;
    let r = [frame.x_hat, frame.z_hat, frame.y_hat];
    let full = rotate_cov(&r, cov);
    let projected = [[full[0][0], full[0][1]], [full[1][0], full[1][1]]];
    validate_plane_covariance(&projected, "encounter_plane_covariance")?;
    Ok(projected)
}

/// Compute the collision probability for two objects' states and covariances.
///
/// Returns [`ConjunctionError::UndefinedFrame`] when the relative speed is
/// below the encounter-frame threshold. Both position covariances and their
/// sum must be positive semidefinite within the covariance tolerances. The
/// projected Gaussian is expressed in principal axes before evaluating the
/// selected disk integral. A point distribution has probability one when the
/// encounter-frame miss distance is at most the hard-body radius, and zero
/// otherwise. If squaring the transverse separation underflows, containment
/// is decided directly in the frame's metre units.
pub fn collision_probability(
    object1: &ConjunctionState,
    object2: &ConjunctionState,
    hard_body_radius_km: f64,
    method: PcMethod,
) -> Result<CollisionPc, ConjunctionError> {
    validate_conjunction_state(
        object1,
        "object1.position_km",
        "object1.velocity_km_s",
        "object1.covariance_km2",
    )?;
    validate_conjunction_state(
        object2,
        "object2.position_km",
        "object2.velocity_km_s",
        "object2.covariance_km2",
    )?;
    validate::finite_positive(hard_body_radius_km, "hard_body_radius_km")
        .map_err(map_conjunction_field_error)?;

    let geometry = Geometry::new(
        object1.position_km,
        object1.velocity_km_s,
        object2.position_km,
        object2.velocity_km_s,
    )?;
    let frame = geometry.frame;
    validate_combined_covariance(&object1.covariance_km2, &object2.covariance_km2)?;
    let (cov, miss, variance_shift) = geometry.orbital_plane(object1, object2);
    validate_plane_covariance(&cov, "encounter_plane_covariance")?;
    // Orekit's absolute zero threshold applies to the unscaled entry.
    let zero_threshold = fast_math::scalb(plane::ZERO_THRESHOLD_M2, -variance_shift);
    let a = &object1.covariance_km2;
    let b = &object2.covariance_km2;
    let (mut sigmas, mut rotated_miss, plane_defective) =
        plane::principal_components_checked(cov, miss, zero_threshold);
    let mut sigma_shift = variance_shift / 2;
    let mut recovered_axes = false;
    // A projected point can retain a positive deviation. A positive spread
    // can likewise disappear when the plane covariance loses precision.
    if sigmas[1].is_finite()
        && plane::covariance_is_along_velocity(a, b, geometry.velocity_for_axes)
    {
        sigmas = [0.0; 2];
    } else if plane_defective {
        let covariance_scale = a
            .as_flattened()
            .iter()
            .chain(b.as_flattened())
            .fold(0.0_f64, |scale, entry| scale.max(entry.abs()));
        let major_km = fast_math::scalb(sigmas[1], sigma_shift) / 1000.0;
        // Residuals from both rotations and their matrix products scale
        // with the input entries. When the projected plane covariance fails
        // Orekit's symmetry or positive-eigenvalue check and its major
        // variance lies within 64 epsilons of the largest input entry,
        // recover the exact transverse components.
        let projection_limit_km = (64.0 * f64::EPSILON).sqrt() * covariance_scale.sqrt();
        if major_km <= projection_limit_km {
            let (recovered, miss, shift) = plane::recover_transverse_components(
                a,
                b,
                geometry.velocity_for_axes,
                frame.z_hat,
                geometry.position_m,
            );
            (sigmas, rotated_miss, sigma_shift) = (recovered, miss, shift);
            recovered_axes = true;
        }
    }
    if sigmas == [0.0; 2] {
        return Ok(CollisionPc {
            pc: f64::from(geometry.contains_point(hard_body_radius_km)),
            miss_km: frame.miss_km,
            relative_speed_km_s: frame.relative_speed_km_s,
            sigma_x_km: 0.0,
            sigma_z_km: 0.0,
        });
    }
    let miss_shift = geometry.position_shift;
    let [sigma_z, sigma_x] = sigmas.map(|v| fast_math::scalb(v, sigma_shift) / 1000.0);
    let [zm, xm] = rotated_miss.map(|v| fast_math::scalb(v / 1000.0, miss_shift));
    validate_principal_components(sigma_x, sigma_z, xm, zm)?;
    let scaled_metres = |rotated_miss: [f64; 2]| {
        // Alfano's quotients keep their bits when the miss, the deviations
        // and the radius in metres are divided by one power of two.
        let shift = if sigma_shift < 0 {
            // Keep the recovered deviations scaled, with room to square
            // the miss and the radius in the same units.
            let miss_exponent =
                fast_math::get_exponent(rotated_miss[0].abs().max(rotated_miss[1].abs()))
                    + miss_shift;
            let radius_exponent = fast_math::get_exponent(hard_body_radius_km) + 10;
            sigma_shift.max(miss_exponent.max(radius_exponent) - 500)
        } else {
            sigma_shift.max(miss_shift)
        };
        (
            rotated_miss.map(|v| fast_math::scalb(v, miss_shift - shift)),
            sigmas.map(|v| fast_math::scalb(v, sigma_shift - shift)),
            fast_math::scalb(hard_body_radius_km, -shift) * 1000.0,
        )
    };
    let pc = match method {
        PcMethod::FosterEqualArea => {
            foster_equal_area(sigma_x, sigma_z, xm, zm, hard_body_radius_km)
        }
        PcMethod::FosterNumerical => {
            foster_numerical(sigma_x, sigma_z, xm, zm, hard_body_radius_km, || {
                // Subtract positions in kilometres so converting each
                // endpoint cannot move the mean across the disk edge.
                let scale = |position: [f64; 3]| position.map(|v| fast_math::scalb(v, -miss_shift));
                let position = sub3(scale(object2.position_km), scale(object1.position_km));
                let miss = if recovered_axes {
                    plane::recover_transverse_components(
                        a,
                        b,
                        geometry.velocity_for_axes,
                        frame.z_hat,
                        position,
                    )
                    .1
                } else {
                    let miss = geometry.plane_miss(position, geometry.orbital_rotations(object1));
                    plane::principal_miss(cov, miss, zero_threshold)
                };
                let (miss, sigmas, radius) = scaled_metres(miss.map(|v| v * 1000.0));
                alfano::conditional_gaussian_disk(miss, sigmas, radius)
            })
        }
        PcMethod::Alfano2005 => {
            let (miss, sigmas, radius) = scaled_metres(rotated_miss);
            alfano::alfano_2005(miss, sigmas, radius)
        }
    };
    let pc = validate::finite(pc, "collision probability").map_err(map_conjunction_field_error)?;

    Ok(CollisionPc {
        pc: if pc < 0.0 { 0.0 } else { pc },
        miss_km: frame.miss_km,
        relative_speed_km_s: frame.relative_speed_km_s,
        sigma_x_km: sigma_x,
        sigma_z_km: sigma_z,
    })
}

fn validate_conjunction_state(
    state: &ConjunctionState,
    position_field: &'static str,
    velocity_field: &'static str,
    covariance_field: &'static str,
) -> Result<(), ConjunctionError> {
    validate::finite_vec3(state.position_km, position_field)
        .map_err(map_conjunction_field_error)?;
    validate::finite_vec3(state.velocity_km_s, velocity_field)
        .map_err(map_conjunction_field_error)?;
    validate_covariance(&state.covariance_km2, covariance_field)?;
    Ok(())
}

fn validate_encounter_frame(frame: &EncounterFrame) -> Result<(), ConjunctionError> {
    validate::finite_vec3(frame.x_hat, "frame.x_hat").map_err(map_conjunction_field_error)?;
    validate::finite_vec3(frame.y_hat, "frame.y_hat").map_err(map_conjunction_field_error)?;
    validate::finite_vec3(frame.z_hat, "frame.z_hat").map_err(map_conjunction_field_error)?;
    validate::finite_vec3(frame.relative_position_km, "frame.relative_position_km")
        .map_err(map_conjunction_field_error)?;
    validate::finite_vec3(frame.relative_velocity_km_s, "frame.relative_velocity_km_s")
        .map_err(map_conjunction_field_error)?;
    validate::finite(frame.miss_km, "frame.miss_km").map_err(map_conjunction_field_error)?;
    validate::finite(frame.relative_speed_km_s, "frame.relative_speed_km_s")
        .map_err(map_conjunction_field_error)?;
    Ok(())
}

fn validate_plane_covariance(
    cov: &[[f64; 2]; 2],
    field: &'static str,
) -> Result<(), ConjunctionError> {
    for row in cov {
        validate::finite_slice(row, field).map_err(map_conjunction_field_error)?;
    }
    Ok(())
}

fn validate_principal_components(
    sigma_x: f64,
    sigma_z: f64,
    xm: f64,
    zm: f64,
) -> Result<(), ConjunctionError> {
    validate::finite(sigma_x, "sigma_x_km").map_err(map_conjunction_field_error)?;
    validate::finite(sigma_z, "sigma_z_km").map_err(map_conjunction_field_error)?;
    validate::finite(xm, "miss_x_km").map_err(map_conjunction_field_error)?;
    validate::finite(zm, "miss_z_km").map_err(map_conjunction_field_error)?;
    Ok(())
}

/// Mirrored entries may differ by rounding that grows with the entries, as in
/// the output of a frame rotation, so symmetry is checked with the scaled
/// covariance tolerance and positivity on the symmetric part.
fn validate_covariance(cov: &[[f64; 3]; 3], field: &'static str) -> Result<(), ConjunctionError> {
    for row in cov {
        validate::finite_slice(row, field).map_err(map_conjunction_field_error)?;
    }
    let symmetric_part: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if i == j {
                cov[i][i]
            } else {
                0.5 * (cov[i][j] + cov[j][i])
            }
        })
    });
    if !validate::covariance_symmetric(cov) || !positive_semidefinite(&symmetric_part) {
        return Err(ConjunctionError::NotPositive { field });
    }
    Ok(())
}

fn validate_combined_covariance(a: &Mat3, b: &Mat3) -> Result<(), ConjunctionError> {
    const FIELD: &str = "combined_covariance_km2";
    let combined = add_cov(a, b);
    // Check symmetry at half scale if the sum overflows. At this magnitude
    // the symmetry tolerance scales with the largest entry.
    let combined = if combined.iter().flatten().all(|x| x.is_finite()) {
        combined
    } else {
        let half = |cov: &Mat3| cov.map(|row| row.map(|x| x * 0.5));
        add_cov(&half(a), &half(b))
    };
    if validate::covariance_symmetric(&combined) && positive_semidefinite_sum_exact(a, b) {
        Ok(())
    } else {
        Err(ConjunctionError::NotPositive { field: FIELD })
    }
}

fn map_conjunction_field_error(error: validate::FieldError) -> ConjunctionError {
    match error {
        validate::FieldError::NonFinite { field } => ConjunctionError::NonFinite { field },
        validate::FieldError::NotPositive { field }
        | validate::FieldError::Negative { field }
        | validate::FieldError::OutOfRange { field, .. } => ConjunctionError::NotPositive { field },
        validate::FieldError::Missing { field }
        | validate::FieldError::FloatParse { field, .. }
        | validate::FieldError::IntParse { field, .. }
        | validate::FieldError::InvalidCivilDate { field, .. }
        | validate::FieldError::InvalidCivilTime { field, .. } => {
            ConjunctionError::NonFinite { field }
        }
    }
}

fn add_cov(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][j] + b[i][j];
        }
    }
    out
}

/// Foster 2D collision probability via the equal-area square approximation.
fn foster_equal_area(sigma_x: f64, sigma_z: f64, xm: f64, zm: f64, hbr: f64) -> f64 {
    let hsq = (PI / 4.0).sqrt() * hbr;
    let sqrt2 = 2.0_f64.sqrt();
    if sigma_x > SIGMA_FLOOR_KM && sigma_z > SIGMA_FLOOR_KM {
        0.25 * (erf((xm + hsq) / (sqrt2 * sigma_x)) - erf((xm - hsq) / (sqrt2 * sigma_x)))
            * (erf((zm + hsq) / (sqrt2 * sigma_z)) - erf((zm - hsq) / (sqrt2 * sigma_z)))
    } else {
        let axis_mass = |m: f64, sigma: f64| -> f64 {
            if sigma == 0.0 {
                f64::from(m.abs() <= hsq)
            } else {
                let denom = sqrt2 * sigma;
                let hi = (m + hsq) / denom;
                let lo = (m - hsq) / denom;
                if lo > 0.0 {
                    0.5 * (libm::erfc(lo) - libm::erfc(hi))
                } else if hi < 0.0 {
                    0.5 * (libm::erfc(-hi) - libm::erfc(-lo))
                } else {
                    0.5 * (erf(hi) - erf(lo))
                }
            }
        };
        axis_mass(xm, sigma_x) * axis_mass(zm, sigma_z)
    }
}

/// Foster 2D collision probability via polar-grid or conditional Gaussian integration.
fn foster_numerical(
    sigma_x: f64,
    sigma_z: f64,
    xm: f64,
    zm: f64,
    hbr: f64,
    conditional: impl FnOnce() -> f64,
) -> f64 {
    let steps_r = FOSTER_NUMERICAL_RADIAL_STEPS;
    let steps_theta = FOSTER_NUMERICAL_ANGULAR_STEPS;
    let radial_fraction = 1.0 / steps_r as f64;
    let dtheta = 2.0 * PI / steps_theta as f64;
    let minor = sigma_x.min(sigma_z);
    let minor_fraction = minor / hbr;
    // Two points in a polar cell are separated by at most
    // sqrt(dr² + (R dtheta)²): their squared distance is
    // (r1 - r2)² + 2 r1 r2 (1 - cos(theta1 - theta2)), with r1, r2 <= R.
    // Use the midpoint grid only when a cell spans at most one deviation
    // along the narrow axis, regardless of its orientation.
    if minor <= SIGMA_FLOOR_KM
        || minor_fraction * minor_fraction < radial_fraction * radial_fraction + dtheta * dtheta
    {
        return conditional();
    }

    let max_scale = sigma_x.max(sigma_z).max(hbr).max(xm.abs()).max(zm.abs());
    let scaled = max_scale > 1.0e140;
    let dr = hbr / steps_r as f64;
    let mut acc = 0.0_f64;
    for i in 0..steps_r {
        for j in 0..steps_theta {
            let r = (i as f64 + 0.5) * dr;
            let theta = (j as f64 + 0.5) * dtheta;
            let x = r * libm::cos(theta);
            let z = r * libm::sin(theta);

            if scaled {
                let ux = x / sigma_x - xm / sigma_x;
                let uz = z / sigma_z - zm / sigma_z;
                let arg = 0.5 * (ux * ux + uz * uz);
                acc += libm::exp(-arg) * (r / sigma_x) * (dr / sigma_z) * (dtheta / (2.0 * PI));
            } else {
                let arg = libm::pow(x - xm, 2.0) / (2.0 * sigma_x * sigma_x)
                    + libm::pow(z - zm, 2.0) / (2.0 * sigma_z * sigma_z);
                let f = libm::exp(-arg) / (2.0 * PI * sigma_x * sigma_z);
                acc += f * r * dr * dtheta;
            }
        }
    }
    // Even a resolved grid can overestimate the mass of a nearly full disk.
    if acc > 1.0 {
        conditional()
    } else {
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // NASA CARA Omitron test case: states in ECI km / km/s, covariances in km^2.
    const OMITRON_OBJ1: ConjunctionState = ConjunctionState {
        position_km: [378.39559, 4305.721887, 5752.767554],
        velocity_km_s: [2.360800244, 5.580331936, -4.322349039],
        covariance_km2: [
            [44.5757544811362, 81.6751751052616, -67.8687662707124],
            [81.6751751052616, 158.453402956163, -128.616921644857],
            [-67.8687662707124, -128.616921644858, 105.490542562701],
        ],
    };
    const OMITRON_OBJ2: ConjunctionState = ConjunctionState {
        position_km: [374.5180598, 4307.560983, 5751.130418],
        velocity_km_s: [-5.388125081, -3.946827739, 3.322820358],
        covariance_km2: [
            [2.31067077720423, 1.69905293875632, -1.4170164577661],
            [1.69905293875632, 1.24957388457206, -1.04174164279599],
            [-1.4170164577661, -1.04174164279599, 0.869260558223714],
        ],
    };
    const OMITRON_HBR_KM: f64 = 0.020;

    fn omitron_pc(method: PcMethod, hbr: f64) -> CollisionPc {
        collision_probability(&OMITRON_OBJ1, &OMITRON_OBJ2, hbr, method)
            .expect("omitron frame is well defined")
    }

    #[test]
    fn explicit_foster_regression_bits() {
        // Regression locks for the two explicit Foster approximations.
        for (method, bits) in [
            (PcMethod::FosterEqualArea, 0x3efc_5fe7_e374_d8cf),
            (PcMethod::FosterNumerical, 0x3efc_5fed_5966_1f6d),
        ] {
            assert_eq!(omitron_pc(method, OMITRON_HBR_KM).pc.to_bits(), bits);
        }
    }

    #[test]
    fn larger_hard_body_radius_increases_pc() {
        for method in [
            PcMethod::FosterEqualArea,
            PcMethod::FosterNumerical,
            PcMethod::Alfano2005,
        ] {
            let small = omitron_pc(method, 0.010).pc;
            let large = omitron_pc(method, 0.040).pc;
            assert!(large > small);
        }
    }

    #[test]
    fn swapping_objects_preserves_pc() {
        let forward = omitron_pc(PcMethod::FosterEqualArea, OMITRON_HBR_KM).pc;
        let swapped = collision_probability(
            &OMITRON_OBJ2,
            &OMITRON_OBJ1,
            OMITRON_HBR_KM,
            PcMethod::FosterEqualArea,
        )
        .unwrap()
        .pc;
        assert!((forward - swapped).abs() < 1.0e-15);
    }

    #[test]
    fn zero_relative_velocity_has_no_frame() {
        let cov = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(encounter_frame(
            [7000.0, 0.0, 0.0],
            [0.0, 7.5, 0.0],
            [7000.01, 0.0, 0.0],
            [0.0, 7.5, 0.0],
        )
        .is_err_and(|err| err == ConjunctionError::UndefinedFrame));
        let obj1 = ConjunctionState {
            position_km: [7000.0, 0.0, 0.0],
            velocity_km_s: [0.0, 7.5, 0.0],
            covariance_km2: cov,
        };
        let obj2 = ConjunctionState {
            position_km: [7000.01, 0.0, 0.0],
            velocity_km_s: [0.0, 7.5, 0.0],
            covariance_km2: cov,
        };
        assert_eq!(
            collision_probability(&obj1, &obj2, 0.015, PcMethod::FosterEqualArea),
            Err(ConjunctionError::UndefinedFrame)
        );
    }

    #[test]
    fn relative_speed_eligibility_uses_the_kilometre_difference() {
        let r1 = [7000.0, 0.0, 0.0];
        let r2 = [7000.01, 0.0, 0.0];
        let cov = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        // Regression locks for the metre norm in the first row and for the
        // kilometre difference in the last row, where the metre difference is zero.
        for (a, b, speed_bits) in [
            (
                7.500000000000004,
                7.5000000000010045,
                Some(0x3d71_9581_0624_dd2f),
            ),
            (20.000000000000078, 20.000000000001076, None),
            (
                10000.000000000038,
                10000.00000000004,
                Some(0x3d80_0000_0000_0000),
            ),
        ] {
            let v1 = [0.0, a, 0.0];
            let v2 = [0.0, b, 0.0];
            let [object1, object2] =
                [(r1, v1), (r2, v2)].map(|(position_km, velocity_km_s)| ConjunctionState {
                    position_km,
                    velocity_km_s,
                    covariance_km2: cov,
                });
            let frame = encounter_frame(r1, v1, r2, v2);
            let pc = collision_probability(&object1, &object2, 0.02, PcMethod::Alfano2005);
            if let Some(expected) = speed_bits {
                let frame = frame.unwrap();
                assert_eq!(frame.relative_speed_km_s.to_bits(), expected);
                assert_eq!(frame.relative_velocity_km_s[1].to_bits(), expected);
                assert_eq!(pc.unwrap().relative_speed_km_s.to_bits(), expected);
                assert!((frame.y_hat[1] - 1.0).abs() <= f64::EPSILON);
            } else {
                assert_eq!(frame, Err(ConjunctionError::UndefinedFrame));
                assert_eq!(pc, Err(ConjunctionError::UndefinedFrame));
            }
        }
    }

    #[test]
    fn indefinite_combined_covariance_is_rejected_for_every_method() {
        // The xy principal minor is -8e-13 km^4 for each input and
        // -3.2e-12 km^4 for the sum, beyond the -1e-12 km^4 allowance.
        // The diagonal allowance is -1e-15 km^2. The rank-one and singular
        // plane fixtures exercise projection errors of about 1e-17 km^2.
        let a = ConjunctionState {
            position_km: [0.0, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 0.0],
            covariance_km2: [[1e-7, 9e-7, 0.0], [9e-7, 1e-7, 0.0], [0.0, 0.0, 1e-7]],
        };
        let b = ConjunctionState {
            velocity_km_s: [7.5, 0.0, 1.0],
            ..a
        };
        for method in [
            PcMethod::Alfano2005,
            PcMethod::FosterEqualArea,
            PcMethod::FosterNumerical,
        ] {
            assert_eq!(
                collision_probability(&a, &b, 0.001, method),
                Err(ConjunctionError::NotPositive {
                    field: "combined_covariance_km2",
                }),
                "{method:?}"
            );
        }
    }

    #[test]
    fn non_finite_state_inputs_are_rejected() {
        let mut object = OMITRON_OBJ1;
        object.position_km[0] = f64::NAN;
        assert_eq!(
            collision_probability(
                &object,
                &OMITRON_OBJ2,
                OMITRON_HBR_KM,
                PcMethod::FosterEqualArea,
            ),
            Err(ConjunctionError::NonFinite {
                field: "object1.position_km"
            })
        );

        assert_eq!(
            encounter_frame(
                [f64::INFINITY, 0.0, 0.0],
                [0.0, 7.5, 0.0],
                [7000.01, 0.0, 0.0],
                [0.0, -7.5, 0.0],
            ),
            Err(ConjunctionError::NonFinite {
                field: "object1.position_km"
            })
        );
    }

    #[test]
    fn non_finite_encounter_frame_outputs_are_rejected() {
        // r2 - r1 and v2 - v1 are 2 f64::MAX in kilometres.
        assert_eq!(
            encounter_frame(
                [-f64::MAX, 0.0, 0.0],
                [0.0, -f64::MAX, 0.0],
                [f64::MAX, 0.0, 0.0],
                [0.0, f64::MAX, 0.0],
            ),
            Err(ConjunctionError::NonFinite {
                field: "frame.relative_position_km"
            })
        );
        // At f64::MAX km and km/s the relative state is finite in kilometres.
        let frame = encounter_frame(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [f64::MAX, 0.0, 0.0],
            [0.0, f64::MAX, 0.0],
        );
        let Ok(frame) = frame else {
            panic!("{frame:?}")
        };
        assert!(
            [frame.relative_position_km, frame.relative_velocity_km_s]
                .as_flattened()
                .iter()
                .chain(&[frame.miss_km, frame.relative_speed_km_s])
                .all(|x| x.is_finite()),
            "{frame:?}"
        );
    }

    /// RTN covariances with along-track variances of 1e4 and 1e6 km^2, rotated
    /// to inertial axes at chief states spread over the sphere. One rounding of
    /// an entry of 8192 km^2 or more is at least `2^-39 = 1.8e-12` km^2, so mirrored
    /// entries of the rotated matrices differ by more than an absolute `1e-12`
    /// while staying within rounding of the entries.
    #[test]
    fn rotated_rtn_covariances_are_accepted() {
        use crate::astro::covariance::{rtn_to_eci, rtn_to_eci_covariance6, Covariance6};
        use crate::astro::state::CartesianState;

        let frame = encounter_frame(
            OMITRON_OBJ1.position_km,
            OMITRON_OBJ1.velocity_km_s,
            OMITRON_OBJ2.position_km,
            OMITRON_OBJ2.velocity_km_s,
        )
        .expect("omitron frame");
        let mut largest_difference = 0.0_f64;
        for along_track in [1.0e4, 1.0e6] {
            let rtn = [[1.0, 0.0, 0.0], [0.0, along_track, 0.0], [0.0, 0.0, 9.0]];
            let rtn6 = Covariance6::from_diagonal([1.0, along_track, 9.0, 1.0e-6, 1.0e-4, 1.0e-6])
                .expect("RTN covariance");
            for k in 0..100 {
                let longitude = 0.37 * f64::from(k);
                let latitude = 1.2 * libm::sin(0.71 * f64::from(k));
                let (sl, cl) = (libm::sin(longitude), libm::cos(longitude));
                let (sb, cb) = (libm::sin(latitude), libm::cos(latitude));
                let r = [7000.0 * cb * cl, 7000.0 * cb * sl, 7000.0 * sb];
                let v = [
                    -7.5 * sl + 0.3 * sb * cl,
                    7.5 * cl + 0.3 * sb * sl,
                    -0.3 * cb,
                ];
                let state = CartesianState::new(0.0, r, v);
                let eci6 = rtn_to_eci_covariance6(&rtn6, &state)
                    .expect("RTN to ECI covariance")
                    .position_covariance_km2();
                let eci3 = rtn_to_eci(&rtn, r, v).expect("RTN to ECI position covariance");
                for covariance_km2 in [eci6, eci3] {
                    for i in 0..3 {
                        for j in (i + 1)..3 {
                            let difference = (covariance_km2[i][j] - covariance_km2[j][i]).abs();
                            largest_difference = largest_difference.max(difference);
                        }
                    }
                    encounter_plane_covariance(&frame, &covariance_km2)
                        .unwrap_or_else(|e| panic!("state {k}: {e:?}"));
                    let object = ConjunctionState {
                        covariance_km2,
                        ..OMITRON_OBJ1
                    };
                    collision_probability(
                        &object,
                        &OMITRON_OBJ2,
                        OMITRON_HBR_KM,
                        PcMethod::FosterEqualArea,
                    )
                    .unwrap_or_else(|e| panic!("state {k}: {e:?}"));
                }
            }
        }
        assert!(largest_difference > 1.0e-12, "{largest_difference}");
    }

    #[test]
    fn invalid_covariance_shape_is_rejected_before_pc() {
        for covariance_km2 in [
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.25, 0.0], [0.20, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ] {
            let object = ConjunctionState {
                covariance_km2,
                ..OMITRON_OBJ1
            };

            assert_eq!(
                collision_probability(
                    &object,
                    &OMITRON_OBJ2,
                    OMITRON_HBR_KM,
                    PcMethod::FosterEqualArea,
                ),
                Err(ConjunctionError::NotPositive {
                    field: "object1.covariance_km2"
                })
            );
        }
    }

    #[test]
    fn covariance_and_hbr_inputs_are_rejected() {
        let mut object = OMITRON_OBJ2;
        object.covariance_km2[1][2] = f64::INFINITY;
        assert_eq!(
            collision_probability(
                &OMITRON_OBJ1,
                &object,
                OMITRON_HBR_KM,
                PcMethod::FosterEqualArea,
            ),
            Err(ConjunctionError::NonFinite {
                field: "object2.covariance_km2"
            })
        );

        assert_eq!(
            collision_probability(&OMITRON_OBJ1, &OMITRON_OBJ2, 0.0, PcMethod::FosterEqualArea),
            Err(ConjunctionError::NotPositive {
                field: "hard_body_radius_km"
            })
        );

        let frame = encounter_frame(
            [7000.0, 0.0, 0.0],
            [0.0, 7.5, 0.0],
            [7000.1, 0.0, 0.0],
            [0.0, -7.5, 0.0],
        )
        .unwrap();
        let cov = [[1.0, 0.0, 0.0], [0.0, f64::NAN, 0.0], [0.0, 0.0, 3.0]];
        assert_eq!(
            encounter_plane_covariance(&frame, &cov),
            Err(ConjunctionError::NonFinite {
                field: "covariance_km2"
            })
        );
    }

    #[test]
    fn encounter_plane_covariance_projects_onto_xz() {
        let frame = encounter_frame(
            [7000.0, 0.0, 0.0],
            [0.0, 7.5, 0.0],
            [7000.1, 0.0, 0.0],
            [0.0, -7.5, 0.0],
        )
        .unwrap();
        let cov = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        let c_enc = encounter_plane_covariance(&frame, &cov).unwrap();
        assert_eq!(c_enc, [[1.0, 0.0], [0.0, 3.0]]);
    }

    #[test]
    fn foster_numerical_survives_covariance_near_f64_max() {
        // Isotropic sigma = 1e154 km (variance = 1e308 km^2), hbr = 1e154 km:
        // 2 * sigma^2 and 2 * pi * sigma_x * sigma_z overflow binary64, while
        // the normalized disk integral is identical to unit sigma and unit hbr.
        let unit_a = ConjunctionState {
            position_km: [0.0, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 0.0],
            covariance_km2: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        };
        let huge_a = ConjunctionState {
            covariance_km2: [
                [1.0e308, 0.0, 0.0],
                [0.0, 1.0e308, 0.0],
                [0.0, 0.0, 1.0e308],
            ],
            ..unit_a
        };
        // Centered: exact disk integral is 1 - exp(-1/2) = 0.3934693402873666.
        let centered_b = ConjunctionState {
            position_km: [0.0, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 1.0],
            covariance_km2: [[0.0; 3]; 3],
        };
        let unit_center =
            collision_probability(&unit_a, &centered_b, 1.0, PcMethod::FosterNumerical).unwrap();
        let huge_center =
            collision_probability(&huge_a, &centered_b, 1.0e154, PcMethod::FosterNumerical)
                .unwrap();
        let exact_center = 1.0 - libm::exp(-0.5);
        assert!(
            (huge_center.pc - exact_center).abs() < 2.0e-4,
            "centered huge Pc {} vs exact {exact_center}",
            huge_center.pc
        );
        assert!(
            (huge_center.pc - unit_center.pc).abs() < 1.0e-12,
            "centered huge Pc {} vs unit {}",
            huge_center.pc,
            unit_center.pc
        );

        // Offset by one standard deviation along X: finite defined Pc (~0.2671).
        let unit_off_b = ConjunctionState {
            position_km: [1.0, -7000.0, 0.0],
            ..centered_b
        };
        let huge_off_b = ConjunctionState {
            position_km: [1.0e154, -7000.0, 0.0],
            ..centered_b
        };
        let unit_off =
            collision_probability(&unit_a, &unit_off_b, 1.0, PcMethod::FosterNumerical).unwrap();
        let huge_off =
            collision_probability(&huge_a, &huge_off_b, 1.0e154, PcMethod::FosterNumerical)
                .unwrap();
        assert!(
            (huge_off.pc - unit_off.pc).abs() < 1.0e-12,
            "offset huge Pc {} vs unit {}",
            huge_off.pc,
            unit_off.pc
        );
    }

    #[test]
    fn foster_equal_area_preserves_sub_floor_and_rank_one_covariances() {
        let base_a = ConjunctionState {
            position_km: [0.0, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 0.0],
            covariance_km2: [[0.0; 3]; 3],
        };
        let base_b = ConjunctionState {
            position_km: [0.0, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 1.0],
            covariance_km2: [[0.0; 3]; 3],
        };

        // Dead-center hit with sigma = 1e-13 km (below SIGMA_FLOOR_KM) and 20 m HBR -> Pc = 1.
        let sub_floor_hit = ConjunctionState {
            covariance_km2: [
                [1.0e-26, 0.0, 0.0],
                [0.0, 1.0e-26, 0.0],
                [0.0, 0.0, 1.0e-26],
            ],
            ..base_a
        };
        let pc_hit =
            collision_probability(&sub_floor_hit, &base_b, 0.020, PcMethod::FosterEqualArea)
                .unwrap();
        assert_eq!(pc_hit.pc, 1.0, "dead-center sub-floor hit: {pc_hit:?}");

        // Scale-invariant tiny isotropic sigma = 1e-154 km, hbr = 1e-154 km:
        // exact equal-area square integral is erf(sqrt(pi / 8))^2.
        let tiny_a = ConjunctionState {
            covariance_km2: [
                [1.0e-308, 0.0, 0.0],
                [0.0, 1.0e-308, 0.0],
                [0.0, 0.0, 1.0e-308],
            ],
            ..base_a
        };
        let pc_tiny =
            collision_probability(&tiny_a, &base_b, 1.0e-154, PcMethod::FosterEqualArea).unwrap();
        let expected_line = erf((PI / 8.0).sqrt());
        let expected_sq = expected_line * expected_line;
        assert!(
            (pc_tiny.pc - expected_sq).abs() < 1.0e-14,
            "tiny isotropic {} vs {expected_sq}",
            pc_tiny.pc
        );

        // Rank-one covariance in encounter plane (sigma_x = 1 km, sigma_z = 0):
        // exact equal-area square integral is erf(sqrt(pi / 8)).
        let line_a = ConjunctionState {
            covariance_km2: [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ..base_a
        };
        let pc_line =
            collision_probability(&line_a, &base_b, 1.0, PcMethod::FosterEqualArea).unwrap();
        assert!(
            (pc_line.pc - expected_line).abs() < 1.0e-14,
            "rank-one {} vs {expected_line}",
            pc_line.pc
        );
    }

    #[test]
    fn along_velocity_covariance_recovers_isotropic_and_rank_one_transverse_spread() {
        let w = [0.25, 0.5, 0.5];
        #[allow(clippy::disallowed_methods)]
        let unit = 2.0_f64.powi(-33);
        #[allow(clippy::disallowed_methods)]
        let sigma = 2.0_f64.powi(-30);

        // At y = 2.0 km the rotated rounding residual of w w^T has two positive
        // eigenvalues; recovery must still restore the true transverse spread.
        let a_iso = ConjunctionState {
            position_km: [7000.0, 2.0, 301.0],
            velocity_km_s: [1.25, 7.5, -0.5],
            covariance_km2: w.map(|wi| w.map(|wj| wi * wj)),
        };
        let b_iso = ConjunctionState {
            position_km: [7000.0 + 5.0 * unit, 2.0 + 4.0 * unit, 301.0 - 2.0 * unit],
            velocity_km_s: [3.75, 12.5, 4.5],
            covariance_km2: [
                [sigma * sigma, 0.0, 0.0],
                [0.0, sigma * sigma, 0.0],
                [0.0, 0.0, sigma * sigma],
            ],
        };
        for method in [
            PcMethod::Alfano2005,
            PcMethod::FosterNumerical,
            PcMethod::FosterEqualArea,
        ] {
            let pc = collision_probability(&a_iso, &b_iso, 2.0 * sigma, method).unwrap();
            assert_eq!(pc.sigma_x_km.to_bits(), sigma.to_bits(), "{method:?}");
            assert_eq!(pc.sigma_z_km.to_bits(), sigma.to_bits(), "{method:?}");
            if method == PcMethod::Alfano2005 {
                assert!((0.54..0.895).contains(&pc.pc), "isotropic Pc {}", pc.pc);
            }
        }

        // Rank-one transverse covariance along u = [4, 2, -4] / 6 * sigma (u . w = 0).
        // The transverse miss is 0.75 * u, so the exact 1D chord integral over
        // [-2*sigma, +2*sigma] is 0.5 * (erf(1.25 / sqrt(2)) + erf(2.75 / sqrt(2))).
        let u = [4.0 / 6.0 * sigma, 2.0 / 6.0 * sigma, -4.0 / 6.0 * sigma];
        let a_r1 = ConjunctionState {
            position_km: [7000.0, 1.0, 301.0],
            velocity_km_s: [1.25, 7.5, -0.5],
            covariance_km2: w.map(|wi| w.map(|wj| wi * wj)),
        };
        let b_r1 = ConjunctionState {
            position_km: [7000.0 + 5.0 * unit, 1.0 + 4.0 * unit, 301.0 - 2.0 * unit],
            velocity_km_s: [3.75, 12.5, 4.5],
            covariance_km2: u.map(|ui| u.map(|uj| ui * uj)),
        };
        let expected_line_pc = 0.5 * (erf(1.25 / 2.0_f64.sqrt()) + erf(2.75 / 2.0_f64.sqrt()));
        for method in [PcMethod::Alfano2005, PcMethod::FosterNumerical] {
            let pc = collision_probability(&a_r1, &b_r1, 2.0 * sigma, method).unwrap();
            assert!(
                (pc.sigma_x_km / sigma - 1.0).abs() < 1.0e-12,
                "{method:?}: sigma_x {}",
                pc.sigma_x_km
            );
            assert_eq!(pc.sigma_z_km, 0.0, "{method:?}");
            assert!(
                (pc.pc - expected_line_pc).abs() < 1.0e-12,
                "{method:?}: Pc {} vs {expected_line_pc}",
                pc.pc
            );
        }
    }

    #[test]
    fn high_aspect_valid_covariances_match_orekit_bits() {
        // High-aspect covariances whose projected 2D plane covariance is
        // symmetric and strictly positive definite in Orekit 13.1.10 (-Xbatch)
        // must reproduce Orekit's Alfano2005 bits without invoking recovery.
        let zero = [[0.0; 3]; 3];

        // Axis-aligned correlated: 100 km along-velocity vs 10 m transverse.
        let a1 = ConjunctionState {
            position_km: [0.0, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 0.0],
            covariance_km2: [
                [1.0e-10, 3.0e-11, 0.0],
                [3.0e-11, 5.0e-11, 0.0],
                [0.0, 0.0, 1.0e4],
            ],
        };
        let b1 = ConjunctionState {
            position_km: [1.0e-5, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 1.0],
            covariance_km2: zero,
        };
        assert_eq!(
            collision_probability(&a1, &b1, 1.0e-5, PcMethod::Alfano2005)
                .unwrap()
                .pc
                .to_bits(),
            0x3fd6_0ef9_12df_cd5f
        );

        // Axis-aligned 10 km along-velocity vs 1 mm transverse.
        let a2 = ConjunctionState {
            position_km: [0.0, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 0.0],
            covariance_km2: [
                [1.0e-12, 4.0e-13, 0.0],
                [4.0e-13, 6.0e-13, 0.0],
                [0.0, 0.0, 100.0],
            ],
        };
        let b2 = ConjunctionState {
            position_km: [5.0e-7, -7000.0 + 3.0e-7, 0.0],
            velocity_km_s: [7.5, 0.0, 1.0],
            covariance_km2: zero,
        };
        assert_eq!(
            collision_probability(&a2, &b2, 1.0e-6, PcMethod::Alfano2005)
                .unwrap()
                .pc
                .to_bits(),
            0x3fdc_e359_834e_66ac
        );

        // Sub-threshold coupling (1e-16 m^2 < 1e-15 m^2): Orekit leaves the miss
        // unrotated rather than rotating by -pi/4.
        let a3 = ConjunctionState {
            position_km: [0.0, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 0.0],
            covariance_km2: [
                [1.0e-12, 1.0e-22, 0.0],
                [1.0e-22, 1.0e-12, 0.0],
                [0.0, 0.0, 1.0e4],
            ],
        };
        let b3 = ConjunctionState {
            position_km: [1.0e-6, -7000.0, 0.0],
            velocity_km_s: [7.5, 0.0, 1.0],
            covariance_km2: zero,
        };
        assert_eq!(
            collision_probability(&a3, &b3, 1.0e-6, PcMethod::Alfano2005)
                .unwrap()
                .pc
                .to_bits(),
            0x3fd1_1884_395a_0a24
        );
        let foster_unrotated = collision_probability(&a3, &b3, 1.0e-6, PcMethod::FosterEqualArea)
            .unwrap()
            .pc;
        let hsq = (PI / 4.0).sqrt();
        let sqrt2 = 2.0_f64.sqrt();
        let expected_foster = 0.25
            * (erf((1.0 + hsq) / sqrt2) - erf((1.0 - hsq) / sqrt2))
            * (erf(hsq / sqrt2) - erf(-hsq / sqrt2));
        assert!(
            (foster_unrotated - expected_foster).abs() < 1.0e-10,
            "sub-threshold FosterEqualArea {foster_unrotated} vs {expected_foster}"
        );

        // Rotated (non-axis-aligned) 14 km along-velocity vs 1 mm transverse.
        let uv = [0.0, 0.6, 0.8];
        let u1 = [1.0, 0.0, 0.0];
        let u2 = [0.0, -0.8, 0.6];
        let c4: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                200.0 * uv[i] * uv[j]
                    + 1.0e-12 * u1[i] * u1[j]
                    + 5.0e-13 * u2[i] * u2[j]
                    + 2.0e-13 * (u1[i] * u2[j] + u2[i] * u1[j])
            })
        });
        let a4 = ConjunctionState {
            position_km: [7000.0, 0.0, 0.0],
            velocity_km_s: [0.0, 3.0, 4.0],
            covariance_km2: c4,
        };
        let b4 = ConjunctionState {
            position_km: [7000.0 + 5.0e-7, -4.0e-7, 3.0e-7],
            velocity_km_s: [0.0, -3.0, -4.0],
            covariance_km2: zero,
        };
        assert_eq!(
            collision_probability(&a4, &b4, 1.0e-6, PcMethod::Alfano2005)
                .unwrap()
                .pc
                .to_bits(),
            0x3fda_688d_8cab_8aee
        );
    }
}
