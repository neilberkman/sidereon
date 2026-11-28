//! Quaternion rotations in the Hipparchus convention.

use crate::astro::math::fast_math;
use crate::astro::math::mat3::Mat3;

#[derive(Clone, Copy)]
pub(crate) struct Rotation([f64; 4]);

impl Rotation {
    pub(crate) const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0]);

    /// Rotation of the coordinate frame about a positive basis axis.
    pub(crate) fn axis(axis: usize, angle: f64) -> Self {
        let (sin, cos) = fast_math::sin_cos(0.5 * angle);
        let mut q = [sin * 0.0; 4];
        q[0] = cos;
        q[axis + 1] = sin;
        Self(q)
    }

    /// Apply `other` followed by `self`.
    pub(crate) fn compose(self, other: Self) -> Self {
        let [a0, a1, a2, a3] = self.0;
        let [b0, b1, b2, b3] = other.0;
        Self([
            b0 * a0 - (b1 * a1 + b2 * a2 + b3 * a3),
            b1 * a0 + b0 * a1 + (b2 * a3 - b3 * a2),
            b2 * a0 + b0 * a2 + (b3 * a1 - b1 * a3),
            b3 * a0 + b0 * a3 + (b1 * a2 - b2 * a1),
        ])
    }

    pub(crate) fn revert(self) -> Self {
        let [q0, q1, q2, q3] = self.0;
        Self([-q0, q1, q2, q3])
    }

    pub(crate) fn apply(self, [x, y, z]: [f64; 3]) -> [f64; 3] {
        let [q0, q1, q2, q3] = self.0;
        let s = q1 * x + q2 * y + q3 * z;
        [
            2.0 * (q0 * (x * q0 - (q2 * z - q3 * y)) + s * q1) - x,
            2.0 * (q0 * (y * q0 - (q3 * x - q1 * z)) + s * q2) - y,
            2.0 * (q0 * (z * q0 - (q1 * y - q2 * x)) + s * q3) - z,
        ]
    }

    pub(crate) fn matrix(self) -> Mat3 {
        let [q0, q1, q2, q3] = self.0;
        let q0q0 = q0 * q0;
        let q0q1 = q0 * q1;
        let q0q2 = q0 * q2;
        let q0q3 = q0 * q3;
        let q1q2 = q1 * q2;
        let q1q3 = q1 * q3;
        let q2q3 = q2 * q3;
        [
            [
                2.0 * (q0q0 + q1 * q1) - 1.0,
                2.0 * (q1q2 + q0q3),
                2.0 * (q1q3 - q0q2),
            ],
            [
                2.0 * (q1q2 - q0q3),
                2.0 * (q0q0 + q2 * q2) - 1.0,
                2.0 * (q2q3 + q0q1),
            ],
            [
                2.0 * (q1q3 + q0q2),
                2.0 * (q2q3 - q0q1),
                2.0 * (q0q0 + q3 * q3) - 1.0,
            ],
        ]
    }
}
