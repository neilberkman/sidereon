//! Orekit 13.1.10 `LOFType.QSW` frame transforms, in Orekit's operation order.
//!
//! - The rotation from inertial axes is Hipparchus 4.0.3
//!   `Rotation(position, momentum, PLUS_I, PLUS_K)`, built by
//!   [`crate::orbit_scoring::qsw_rotation`].
//! - Covariance transforms are `StateCovariance.changeCovarianceFrame` to and
//!   from `LOFType.QSW_INERTIAL`: the same axes with a zero frame rate, so the
//!   velocity rows rotate as the position rows do. The product is
//!   `J (C J^T)` with `J` from `KinematicTransform.getPVJacobian`, summed in
//!   Hipparchus `Array2DRowRealMatrix` order and not symmetrized.
//! - Relative states are `LOFType.QSW.transformFromInertial(date, chief)` for a
//!   chief with zero acceleration, applied with `Transform.transformPVCoordinates`,
//!   and its `Transform.getInverse` for the way back. The frame rate is
//!   `R (r x v) / |r|^2`, with `R` the rotation from inertial axes.
//!
//! Where Orekit's binary64 arithmetic overflows or underflows to a non-finite
//! intermediate, the relative-state transforms repeat it on states scaled by
//! powers of two and scale the result back. Scaling by a power of two is exact,
//! so the result is Orekit's wherever Orekit's own intermediates stay finite.

use crate::astro::covariance::{Mat6, RtnFrameError};
use crate::astro::frames::iers2010::rotation::Rotation;
use crate::astro::math::ad::Vec3;
use crate::astro::math::fast_math::linear_combination_2;
use crate::astro::math::mat3::Mat3;
use crate::orbit_scoring::{exponent_split, qsw_reference_rotation, qsw_rotation};

/// The `LOFType.QSW` rotation from inertial axes of a finite state.
pub(crate) fn rotation(r: [f64; 3], v: [f64; 3]) -> Result<Rotation, RtnFrameError> {
    if r.iter().all(|c| *c == 0.0) {
        return Err(RtnFrameError::ZeroPosition);
    }
    qsw_rotation(r, v).ok_or(RtnFrameError::ParallelPositionVelocity)
}

/// The QSW-to-inertial matrix: the transpose of Hipparchus `getMatrix`, whose
/// rows are the Q, S and W axes in inertial components.
pub(crate) fn to_inertial_matrix(rotation: Rotation) -> Mat3 {
    let m = rotation.matrix();
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

/// `StateCovariance.changeCovarianceFrame` from inertial axes to
/// `LOFType.QSW_INERTIAL` (`to_inertial == false`) or back.
pub(crate) fn kinematic_covariance(
    covariance: &Mat6,
    rotation: Rotation,
    to_inertial: bool,
) -> Mat6 {
    let (rotation, rate) = if to_inertial {
        // `Transform.getInverse` reverts the angular coordinates:
        // `rotation.applyInverseTo(rate).negate()` of the zero rate.
        let inverse = rotation.inverse();
        (inverse, inverse.apply([0.0; 3]).map(|c| -c))
    } else {
        (rotation, [0.0; 3])
    };
    let jacobian = pv_jacobian(rotation.matrix(), rate);
    // `jacobian.multiply(covariance.multiplyTransposed(jacobian))`.
    let mut product = [[0.0_f64; 6]; 6];
    for (i, row) in product.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += covariance[i][k] * jacobian[j][k];
            }
            *entry = sum;
        }
    }
    let mut out = [[0.0_f64; 6]; 6];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += jacobian[i][k] * product[k][j];
            }
            *entry = sum;
        }
    }
    out
}

/// `KinematicTransform.getPVJacobian` of a rotation matrix `m` and rate `o`.
fn pv_jacobian(m: Mat3, o: [f64; 3]) -> Mat6 {
    let mut jacobian = [[0.0_f64; 6]; 6];
    let [ox, oy, oz] = o;
    for i in 0..3 {
        jacobian[i][..3].copy_from_slice(&m[i]);
        jacobian[i + 3][3..].copy_from_slice(&m[i]);
        jacobian[3][i] = -(oy * m[2][i] - oz * m[1][i]);
        jacobian[4][i] = -(oz * m[0][i] - ox * m[2][i]);
        jacobian[5][i] = -(ox * m[1][i] - oy * m[0][i]);
    }
    jacobian
}

/// A position and velocity.
pub(crate) type PvPair = ([f64; 3], [f64; 3]);

/// The chief-relative state of `other` in the rotating QSW frame of `chief`
/// (`inverse == false`), or the inertial state of the chief-relative `other`
/// (`inverse == true`). Both states are finite, and the chief frame is
/// defined. A non-finite component means the result is out of range.
pub(crate) fn relative(chief: PvPair, other: PvPair, inverse: bool) -> PvPair {
    let (pc, vc) = chief;
    if let Some(transform) = Transform::reference(pc, vc) {
        let result = transform.apply(other, inverse);
        if finite(result.0) && finite(result.1) {
            return result;
        }
    }

    // Positions are scaled by 2^-a and velocities by 2^-b, so the frame rate
    // scales by 2^(a - b). Both directions form velocities from the input
    // velocities and the transport term `rate x position`, whose magnitude
    // can reach |rate| |position| however small the input velocities are, so
    // `b` is the exponent of the larger of the two. Every scaled position and
    // velocity component is then below 2 and every rate component below 2, so
    // the scaled arithmetic stays finite.
    let rotation = qsw_rotation(pc, vc).expect("defined chief frame");
    let (rate, rate_exponent) = scaled_rate(rotation, pc, vc);
    let a = largest_exponent(&[pc, other.0]).expect("nonzero chief position");
    let velocity = largest_exponent(&[vc, other.1]).expect("nonzero chief velocity");
    let b = largest_exponent(&[rate]).map_or(velocity, |e| velocity.max(e + rate_exponent + a));
    let scale = |v: [f64; 3], e: i32| v.map(|c| libm::scalbn(c, e));
    let transform = Transform {
        rotation,
        rate: scale(rate, rate_exponent + a - b),
        position: scale(pc, -a).map(|c| -c),
        velocity: scale(vc, -b).map(|c| -c),
    };
    let (p, v) = transform.apply((scale(other.0, -a), scale(other.1, -b)), inverse);
    (scale(p, a), scale(v, b))
}

/// `ilogb` of the largest component magnitude of `vectors`, or `None` where
/// every component is zero.
fn largest_exponent(vectors: &[[f64; 3]]) -> Option<i32> {
    let largest = vectors
        .iter()
        .flatten()
        .fold(0.0_f64, |m, c| m.max(c.abs()));
    (largest > 0.0).then(|| libm::ilogb(largest))
}

/// The frame rate of `transformFromInertial` for the chief scaled by powers of
/// two, `(rate, e)` with the chief's rate `rate 2^e`.
fn scaled_rate(rotation: Rotation, pc: [f64; 3], vc: [f64; 3]) -> ([f64; 3], i32) {
    let (p, a) = exponent_split(pc).expect("nonzero chief position");
    let (v, b) = exponent_split(vc).expect("nonzero chief velocity");
    // With the largest components in [1, 2), |p|^2 is in [1, 12) and every
    // component of the momentum is below 8, so the rate is finite.
    let rate = Transform::rate(rotation, p, v).expect("finite scaled frame rate");
    (rate, b - a)
}

/// An Orekit `Transform` with zero accelerations: translate by `position` and
/// `velocity`, then rotate with the frame rate `rate`.
#[derive(Clone, Copy)]
struct Transform {
    rotation: Rotation,
    rate: [f64; 3],
    position: [f64; 3],
    velocity: [f64; 3],
}

impl Transform {
    /// `LOFType.QSW.transformFromInertial` in binary64; `None` where Orekit
    /// carries a non-finite intermediate.
    fn reference(pc: [f64; 3], vc: [f64; 3]) -> Option<Self> {
        let rotation = qsw_reference_rotation(pc, vc)?;
        let rate = Self::rate(rotation, pc, vc)?;
        Some(Self {
            rotation,
            rate,
            position: pc.map(|c| -c),
            velocity: vc.map(|c| -c),
        })
    }

    /// `new Vector3D(1.0 / p.getNormSq(), r.applyTo(pv.getMomentum()))`;
    /// `None` where an intermediate is not finite.
    fn rate(rotation: Rotation, p: [f64; 3], v: [f64; 3]) -> Option<[f64; 3]> {
        let p = vec3(p);
        let norm_sq = p.norm_sq();
        let momentum = p.cross(vec3(v));
        let rotated = rotation.apply([momentum.x, momentum.y, momentum.z]);
        let rate = rotated.map(|c| (1.0 / norm_sq) * c);
        (norm_sq.is_finite() && finite(rate)).then_some(rate)
    }

    /// `Transform.transformPVCoordinates`, or that of `Transform.getInverse`.
    fn apply(self, (p, v): PvPair, inverse: bool) -> PvPair {
        let transform = if inverse { self.inverse() } else { self };
        let combine = |a: [f64; 3], b: [f64; 3]| {
            std::array::from_fn(|i| linear_combination_2(1.0, a[i], 1.0, b[i]))
        };
        let position = transform.rotation.apply(combine(p, transform.position));
        let transport = cross(transform.rate, position);
        let velocity = sub(
            transform.rotation.apply(combine(v, transform.velocity)),
            transport,
        );
        (position, velocity)
    }

    /// `Transform.getInverse` without the acceleration terms.
    fn inverse(self) -> Self {
        let rp = self.rotation.apply(self.position);
        let rv = self.rotation.apply(self.velocity);
        let rotation = self.rotation.inverse();
        Self {
            rotation,
            rate: rotation.apply(self.rate).map(|c| -c),
            position: rp.map(|c| -c),
            velocity: sub(cross(self.rate, rp), rv),
        }
    }
}

fn vec3([x, y, z]: [f64; 3]) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Hipparchus `Vector3D.crossProduct`.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let c = vec3(a).cross(vec3(b));
    [c.x, c.y, c.z]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn finite(v: [f64; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}
