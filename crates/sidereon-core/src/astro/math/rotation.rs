//! Quaternion rotations in the Hipparchus convention.

use num_bigint::BigInt;

use crate::astro::math::ad::{FieldVec3, Grad};
use crate::astro::math::dyadic::{round_binary64, scale_exact, BINARY64_SHIFT};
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
        let result = [
            2.0 * (q0 * (x * q0 - (q2 * z - q3 * y)) + s * q1) - x,
            2.0 * (q0 * (y * q0 - (q3 * x - q1 * z)) + s * q2) - y,
            2.0 * (q0 * (z * q0 - (q1 * y - q2 * x)) + s * q3) - z,
        ];
        if result.iter().all(|value| value.is_finite())
            || !self
                .0
                .iter()
                .chain(&[x, y, z])
                .all(|value| value.is_finite())
        {
            return result;
        }
        let integer = |value| scale_exact(BigInt::from(1), value).expect("finite component");
        let [q0, q1, q2, q3] = self.0.map(integer);
        let [x, y, z] = [x, y, z].map(integer);
        let s = &q1 * &x + &q2 * &y + &q3 * &z;
        [
            (&x, &q1, &q2 * &z - &q3 * &y),
            (&y, &q2, &q3 * &x - &q1 * &z),
            (&z, &q3, &q1 * &y - &q2 * &x),
        ]
        .map(|(value, q, cross)| {
            let doubled = (&q0 * (value * &q0 - cross) + &s * q) << 1;
            let component = doubled - (value << (2 * BINARY64_SHIFT));
            round_binary64(&component, 3 * BINARY64_SHIFT)
        })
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

/// Forward-mode automatic differentiation counterpart of [`Rotation`].
#[derive(Clone, Copy)]
pub(crate) struct FieldRotation<const N: usize>([Grad<N>; 4]);

impl<const N: usize> FieldRotation<N> {
    pub(crate) const IDENTITY: Self = Self([
        Grad::<N>::ONE,
        Grad::<N>::ZERO,
        Grad::<N>::ZERO,
        Grad::<N>::ZERO,
    ]);

    pub(crate) fn from_rotation(r: Rotation) -> Self {
        Self(r.0.map(Grad::<N>::constant))
    }

    /// Rotation of the coordinate frame about a positive basis axis.
    pub(crate) fn axis(axis: usize, angle: Grad<N>) -> Self {
        let (sin, cos) = angle.mul_f64(0.5).sin_cos();
        let mut q = [sin.mul_f64(0.0); 4];
        q[0] = cos;
        q[axis + 1] = sin;
        Self(q)
    }

    /// Apply `other` followed by `self`.
    pub(crate) fn compose(self, other: Self) -> Self {
        let [a0, a1, a2, a3] = self.0;
        let [b0, b1, b2, b3] = other.0;
        Self([
            b0.mul(a0).sub(b1.mul(a1).add(b2.mul(a2)).add(b3.mul(a3))),
            b1.mul(a0).add(b0.mul(a1)).add(b2.mul(a3).sub(b3.mul(a2))),
            b2.mul(a0).add(b0.mul(a2)).add(b3.mul(a1).sub(b1.mul(a3))),
            b3.mul(a0).add(b0.mul(a3)).add(b1.mul(a2).sub(b2.mul(a1))),
        ])
    }

    pub(crate) fn revert(self) -> Self {
        let [q0, q1, q2, q3] = self.0;
        Self([q0.negate(), q1, q2, q3])
    }

    pub(crate) fn apply(self, [x, y, z]: [Grad<N>; 3]) -> FieldVec3<N> {
        let [q0, q1, q2, q3] = self.0;
        let s = q1.mul(x).add(q2.mul(y)).add(q3.mul(z));
        FieldVec3::new(
            q0.mul(x.mul(q0).sub(q2.mul(z).sub(q3.mul(y))))
                .add(s.mul(q1))
                .mul_f64(2.0)
                .sub(x),
            q0.mul(y.mul(q0).sub(q3.mul(x).sub(q1.mul(z))))
                .add(s.mul(q2))
                .mul_f64(2.0)
                .sub(y),
            q0.mul(z.mul(q0).sub(q1.mul(y).sub(q2.mul(x))))
                .add(s.mul(q3))
                .mul_f64(2.0)
                .sub(z),
        )
    }
}
