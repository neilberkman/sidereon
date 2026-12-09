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
//! Where Orekit's binary64 construction of the rotation meets a zero or
//! non-finite axis, and where its relative-state transforms carry a non-finite
//! intermediate, the same operations are repeated, in the same order, on
//! binary64 significands with an unbounded exponent ([`Wide`]), with
//! binary64's 53-bit rounding at each operation and one final rounding to
//! binary64. Where Orekit's intermediates are zero or normal binary64 numbers,
//! every operation then has the same rounding as Orekit's, so the two
//! evaluations agree bit for bit, and scaling a state by powers of two scales
//! every unbounded intermediate exactly.

use crate::astro::covariance::{Mat6, RtnFrameError};
use crate::astro::frames::iers2010::rotation::Rotation;
use crate::astro::math::mat3::Mat3;
use crate::astro::math::wide::{cross, norm_sq, Real, Wide};
use crate::orbit_scoring::{qsw_reference_rotation, qsw_rotation, qsw_unbounded_rotation};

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
    relative_unbounded(chief, other, inverse)
}

/// [`relative`] evaluated in [`Wide`] arithmetic, rotation included. Where
/// even the unbounded construction meets a zero axis, the rotation is that of
/// [`qsw_rotation`].
fn relative_unbounded(chief: PvPair, other: PvPair, inverse: bool) -> PvPair {
    let (pc, vc) = chief;
    let rotation = qsw_unbounded_rotation(pc, vc)
        .or_else(|| qsw_rotation(pc, vc))
        .expect("defined chief frame");
    let wide = |v: [f64; 3]| v.map(Wide::from);
    let transform = Transform::new(rotation, wide(pc), wide(vc));
    let (p, v) = transform.apply((wide(other.0), wide(other.1)), inverse);
    (p.map(Wide::to_f64), v.map(Wide::to_f64))
}

/// An Orekit `Transform` with zero accelerations: translate by `position` and
/// `velocity`, then rotate with the frame rate `rate`.
#[derive(Clone, Copy)]
struct Transform<T> {
    rotation: Rotation,
    rate: [T; 3],
    position: [T; 3],
    velocity: [T; 3],
}

impl Transform<f64> {
    /// `LOFType.QSW.transformFromInertial` in binary64; `None` where Orekit
    /// carries a non-finite intermediate.
    fn reference(pc: [f64; 3], vc: [f64; 3]) -> Option<Self> {
        let transform = Self::new(qsw_reference_rotation(pc, vc)?, pc, vc);
        (norm_sq(pc).is_finite() && finite(transform.rate)).then_some(transform)
    }
}

impl<T: Real> Transform<T> {
    /// `LOFType.QSW.transformFromInertial` of the chief `(pc, vc)` with the
    /// rotation `rotation`.
    fn new(rotation: Rotation, pc: [T; 3], vc: [T; 3]) -> Self {
        Self {
            rotation,
            rate: Self::rate(rotation, pc, vc),
            position: pc.map(|c| -c),
            velocity: vc.map(|c| -c),
        }
    }

    /// `new Vector3D(1.0 / p.getNormSq(), r.applyTo(pv.getMomentum()))`.
    fn rate(rotation: Rotation, p: [T; 3], v: [T; 3]) -> [T; 3] {
        let rotated = rotate(rotation, cross(p, v));
        let scale = T::from(1.0) / norm_sq(p);
        rotated.map(|c| scale * c)
    }

    /// `Transform.transformPVCoordinates`, or that of `Transform.getInverse`.
    fn apply(self, (p, v): ([T; 3], [T; 3]), inverse: bool) -> ([T; 3], [T; 3]) {
        let transform = if inverse { self.inverse() } else { self };
        let one = T::from(1.0);
        let combine = |a: [T; 3], b: [T; 3]| {
            std::array::from_fn(|i| T::linear_combination(one, a[i], one, b[i]))
        };
        let position = rotate(transform.rotation, combine(p, transform.position));
        let transport = cross(transform.rate, position);
        let velocity = sub(
            rotate(transform.rotation, combine(v, transform.velocity)),
            transport,
        );
        (position, velocity)
    }

    /// `Transform.getInverse` without the acceleration terms.
    fn inverse(self) -> Self {
        let rp = rotate(self.rotation, self.position);
        let rv = rotate(self.rotation, self.velocity);
        let rotation = self.rotation.inverse();
        Self {
            rotation,
            rate: rotate(rotation, self.rate).map(|c| -c),
            position: rp.map(|c| -c),
            velocity: sub(cross(self.rate, rp), rv),
        }
    }
}

/// Hipparchus `Rotation.applyTo(Vector3D)`.
fn rotate<T: Real>(rotation: Rotation, [x, y, z]: [T; 3]) -> [T; 3] {
    let [a, b, c, d] = rotation.components().map(T::from);
    let two = T::from(2.0);
    let s = b * x + c * y + d * z;
    [
        two * (a * (x * a - (c * z - d * y)) + s * b) - x,
        two * (a * (y * a - (d * x - b * z)) + s * c) - y,
        two * (a * (z * a - (b * y - c * x)) + s * d) - z,
    ]
}

fn sub<T: Real>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn finite(v: [f64; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SplitMix64.
    struct Sequence(u64);

    impl Sequence {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// A signed zero, a small integer, or a random significand times
        /// `2^k` with `|k| <= spread`.
        fn component(&mut self, spread: i32) -> f64 {
            let draw = self.next();
            let sign = if draw & 1 == 0 { 1.0 } else { -1.0 };
            match (draw >> 1) % 8 {
                0 => sign * 0.0,
                1 => sign * ((draw >> 8) % 8) as f64,
                _ => {
                    let significand = 1.0 + (self.next() >> 12) as f64 * f64::EPSILON;
                    let span = (2 * spread + 1) as u64;
                    let k = (self.next() % span) as i32 - spread;
                    sign * libm::scalbn(significand, k)
                }
            }
        }

        fn vector(&mut self, spread: i32) -> [f64; 3] {
            std::array::from_fn(|_| self.component(spread))
        }

        /// `of` with each component kept or replaced, so that differences
        /// with `of` cancel exactly in some components.
        fn near(&mut self, of: [f64; 3], spread: i32) -> [f64; 3] {
            of.map(|c| {
                if self.next().is_multiple_of(3) {
                    c
                } else {
                    self.component(spread)
                }
            })
        }
    }

    fn bits(v: [f64; 3]) -> [u64; 3] {
        v.map(f64::to_bits)
    }

    impl Sequence {
        /// A signed random significand times `2^k`.
        fn scaled_significand(&mut self, k: i32) -> f64 {
            let sign = if self.next() & 1 == 0 { 1.0 } else { -1.0 };
            let significand = 1.0 + (self.next() >> 12) as f64 * f64::EPSILON;
            sign * libm::scalbn(significand, k)
        }

        /// `r` and `v` with a shared dominant axis about `2^h` long and other
        /// components about `2^-h`, so the angle between them is about
        /// `2^-2h` and every product of components is about `2^-2h` or larger.
        fn nearly_parallel(&mut self, h: i32) -> PvPair {
            let axis = (self.next() % 3) as usize;
            let mut vector = || -> [f64; 3] {
                std::array::from_fn(|k| {
                    let jitter = (self.next() % 9) as i32 - 4;
                    if k == axis {
                        self.scaled_significand(h + jitter)
                    } else {
                        self.scaled_significand(jitter - h)
                    }
                })
            };
            (vector(), vector())
        }
    }

    /// The unbounded rotation is the binary64 one wherever every binary64
    /// intermediate is zero or normal (`rtn_length_check_applies`), and it is
    /// unchanged by scaling `r` and `v` by powers of two. The scalings take
    /// `|r|^2`, the momentum or the first axis `r x (r x v)` out of the binary64
    /// range, so that Orekit's construction fails and [`qsw_rotation`] takes the
    /// unbounded one. The nearly parallel states reach angles from `2^-20` to
    /// `2^-548`; scaled to `|r|` or `|v|` near one, their squared norms are
    /// subnormal.
    #[test]
    fn unbounded_rotation_matches_binary64_bits_at_every_scale() {
        use crate::orbit_scoring::rtn_length_check_applies;

        let shifts = [
            (-700, -100),
            (700, 300),
            (-700, -700),
            (700, 700),
            (-300, 600),
            (300, -600),
            (0, 700),
            (0, -700),
        ];
        let mut sequence = Sequence(0x5157_0002);
        let (mut states, mut recovered) = (0, 0);
        for draw in 0..12_000 {
            let (r, v) = match draw % 3 {
                0 => (sequence.vector(20), sequence.vector(20)),
                1 => (sequence.vector(100), sequence.vector(100)),
                _ => {
                    let h = 10 + (sequence.next() % 265) as i32;
                    sequence.nearly_parallel(h)
                }
            };
            let Some(reference) = qsw_reference_rotation(r, v) else {
                continue;
            };
            if !rtn_length_check_applies(r, v) {
                continue;
            }
            let want = reference.components().map(f64::to_bits);
            states += 1;
            for (a, b) in shifts {
                let scale = |u: [f64; 3], e: i32| u.map(|c| libm::scalbn(c, e));
                let (rs, vs) = (scale(r, a), scale(v, b));
                assert!(rs.into_iter().chain(vs).all(|c| c == 0.0 || c.is_normal()));
                let unbounded = qsw_unbounded_rotation(rs, vs).expect("defined frame");
                assert_eq!(
                    unbounded.components().map(f64::to_bits),
                    want,
                    "r {r:?}, v {v:?}, shifts ({a}, {b})"
                );
                if qsw_reference_rotation(rs, vs).is_none() {
                    let rotation = qsw_rotation(rs, vs).expect("defined frame");
                    assert_eq!(rotation.components().map(f64::to_bits), want);
                    recovered += 1;
                }
            }
        }
        assert!(
            states > 9_000 && recovered > 2 * states,
            "{states}, {recovered}"
        );
    }

    /// Components are signed zeros, small integers, or between `2^-100` and
    /// `2^101` in magnitude, so the binary64 intermediates stay far from
    /// overflow and from the subnormal range. Each binary64 operation then has
    /// the same rounding as in the unbounded evaluation, and the two give the
    /// same bits, signed zeros included. The wider spread puts products more than
    /// `2^200` apart, past [`Wide::PRODUCT_EXPONENT_GAP`].
    #[test]
    fn unbounded_transforms_match_binary64_bits() {
        let mut sequence = Sequence(0x5157_0001);
        let mut compared = 0;
        for spread in [20, 100] {
            for _ in 0..4000 {
                let chief = (sequence.vector(spread), sequence.vector(spread));
                let Some(reference) = Transform::reference(chief.0, chief.1) else {
                    continue;
                };
                let rotation = qsw_rotation(chief.0, chief.1).expect("defined frame");
                assert_eq!(
                    rotation.components().map(f64::to_bits),
                    reference.rotation.components().map(f64::to_bits)
                );
                let other = (
                    sequence.near(chief.0, spread),
                    sequence.near(chief.1, spread),
                );
                for inverse in [false, true] {
                    let (p, v) = reference.apply(other, inverse);
                    if !(finite(p) && finite(v)) {
                        continue;
                    }
                    let (wide_p, wide_v) = relative_unbounded(chief, other, inverse);
                    assert_eq!(
                        [bits(wide_p), bits(wide_v)],
                        [bits(p), bits(v)],
                        "chief {chief:?}, other {other:?}, inverse {inverse}"
                    );
                    compared += 1;
                }
            }
        }
        assert!(compared > 10_000, "{compared} comparisons");
    }

    /// The unbounded evaluation of every chief Orekit transforms in binary64
    /// (`orekit_qsw.json`) gives Orekit's relative and absolute states.
    #[cfg(sidereon_repo_tests)]
    #[test]
    fn unbounded_transforms_match_orekit_bits() {
        use serde_json::Value;

        let doc: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/relative_frames/orekit_qsw.json"
        ))
        .expect("Orekit QSW fixture");
        let vector = |value: &Value| -> [f64; 3] {
            let array = value.as_array().expect("three components");
            std::array::from_fn(|i| {
                let text = array[i].as_str().expect("hexadecimal binary64");
                f64::from_bits(u64::from_str_radix(text, 16).expect("binary64 bits"))
            })
        };
        let mut compared = 0;
        for case in doc["cases"].as_array().expect("cases") {
            if case["orekit_finite"] != Value::Bool(true) {
                continue;
            }
            let chief = (vector(&case["r"]), vector(&case["v"]));
            for (input, output, inverse) in [
                (
                    ("deputy_r", "deputy_v"),
                    ("relative_r", "relative_v"),
                    false,
                ),
                (
                    ("relative_in_r", "relative_in_v"),
                    ("absolute_r", "absolute_v"),
                    true,
                ),
            ] {
                let other = (vector(&case[input.0]), vector(&case[input.1]));
                let (p, v) = relative_unbounded(chief, other, inverse);
                assert_eq!(
                    [bits(p), bits(v)],
                    [bits(vector(&case[output.0])), bits(vector(&case[output.1]))],
                    "{}: inverse {inverse}",
                    case["name"]
                );
                compared += 1;
            }
        }
        assert!(compared >= 42, "{compared} comparisons");
    }
}
