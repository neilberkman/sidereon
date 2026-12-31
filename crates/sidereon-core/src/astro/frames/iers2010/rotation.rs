use crate::astro::math::ad::{ScaledF64, ScaledVec3, Vec3};
use crate::astro::math::fast_math::{atan2, linear_combination_3, sin_cos, sqrt};
use crate::astro::math::mat3::Mat3;
use crate::astro::math::wide::Real;

use super::super::orientation::invalid_input;
use super::super::transforms::FrameTransformError;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Rotation(pub(super) [f64; 4]);

impl Rotation {
    const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0]);

    /// Hipparchus' rotation from two vector pairs. The inputs are orthogonalized
    /// before the rotation matrix is converted to a quaternion.
    pub(crate) fn from_vector_pairs(u1: Vec3, u2: Vec3, v1: Vec3, v2: Vec3) -> Option<Self> {
        // `Vec3::normalize` where the squared norm keeps its digits: a zero or
        // subnormal one has lost some or all of them.
        fn plain_unit(v: Vec3) -> Option<Vec3> {
            if v.norm_sq() < f64::MIN_POSITIVE {
                return None;
            }
            v.normalize()
        }

        fn unit(v: Vec3) -> Option<Vec3> {
            plain_unit(v).or_else(|| ScaledVec3::from_vec3(v).normalize().map(|(unit, _)| unit))
        }

        fn cross_unit(a: Vec3, b: Vec3) -> Option<Vec3> {
            plain_unit(a.cross(b)).or_else(|| {
                ScaledVec3::from_vec3(a)
                    .cross(ScaledVec3::from_vec3(b))
                    .normalize()
                    .map(|(unit, _)| unit)
            })
        }

        fn basis(first: Vec3, second: Vec3) -> Option<[[f64; 3]; 3]> {
            let third = cross_unit(first, second)?;
            let second = cross_unit(third, first)?;
            let components = |v: Vec3| [v.x, v.y, v.z];
            Some([
                components(unit(first)?),
                components(second),
                components(third),
            ])
        }

        let u = basis(u1, u2)?;
        let v = basis(v1, v2)?;
        let m: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                linear_combination_3(u[0][j], v[0][i], u[1][j], v[1][i], u[2][j], v[2][i])
            })
        });
        let [a, b, c] = [m[0][0], m[1][1], m[2][2]];
        let s = a + b + c;
        if s > -0.19 {
            let q0 = 0.5 * (s + 1.0).sqrt();
            let inv = 0.25 / q0;
            return Some(Self([
                q0,
                inv * (m[1][2] - m[2][1]),
                inv * (m[2][0] - m[0][2]),
                inv * (m[0][1] - m[1][0]),
            ]));
        }

        let (i, j, k, s) = if a - b - c > -0.19 {
            (0, 1, 2, a - b - c)
        } else if b - a - c > -0.19 {
            (1, 2, 0, b - a - c)
        } else {
            (2, 0, 1, c - a - b)
        };
        let mut q = [0.0; 4];
        q[i + 1] = 0.5 * (s + 1.0).sqrt();
        let inv = 0.25 / q[i + 1];
        q[0] = inv * (m[j][k] - m[k][j]);
        // Each off-diagonal sum uses the elements in row order.
        q[j + 1] = inv * (m[i.min(j)][i.max(j)] + m[i.max(j)][i.min(j)]);
        q[k + 1] = inv * (m[i.min(k)][i.max(k)] + m[i.max(k)][i.min(k)]);
        Some(Self(q))
    }

    pub(super) fn celestial([x, y, s]: [f64; 3]) -> Self {
        let radius_squared = x * x + y * y;
        let z_plus_one = 1.0 + sqrt(1.0 - radius_squared);
        let radius = sqrt(radius_squared);
        let (sin, cos) = sin_cos(0.5 * (s + atan2(y, x)));
        let x_plus_radius = x + radius;
        let xc = x_plus_radius * cos;
        let xs = x_plus_radius * sin;
        let yc = y * cos;
        let ys = y * sin;
        let q = [
            z_plus_one * (xc + ys),
            -radius * (yc + xs),
            radius * (xc - ys),
            z_plus_one * (yc - xs),
        ];
        let [a, b, c, d] = q;
        let norm = sqrt(a * a + b * b + c * c + d * d);
        if norm > 0.0 {
            let inverse_norm = 1.0 / norm;
            Self(q.map(|q| inverse_norm * q))
        } else {
            // The CIRF formula loses its common factor on the negative X
            // axis and at the origin. This equivalent quaternion is regular.
            let radius = libm::hypot(x, y);
            let z = sqrt((1.0 - radius) * (1.0 + radius));
            let factor = sqrt(2.0 * (1.0 + z));
            Self([0.5 * factor, -y / factor, x / factor, 0.0]).then(Self::axis(2, -s))
        }
    }

    fn axis(axis: usize, angle: f64) -> Self {
        let (sin, cos) = sin_cos(0.5 * angle);
        let mut vector = [0.0; 3];
        vector[axis] = 1.0;
        Self([cos, sin * vector[0], sin * vector[1], sin * vector[2]])
    }

    // Rotation.compose with FRAME_TRANSFORM convention.
    pub(crate) fn then(self, after: Self) -> Self {
        let [a, b, c, d] = after.0;
        let [w, x, y, z] = self.0;
        Self([
            w * a - (x * b + y * c + z * d),
            x * a + w * b + (y * d - z * c),
            y * a + w * c + (z * b - x * d),
            z * a + w * d + (x * c - y * b),
        ])
    }

    pub(crate) fn components(self) -> [f64; 4] {
        self.0
    }

    pub(crate) fn inverse(self) -> Self {
        let [a, b, c, d] = self.0;
        Self([-a, b, c, d])
    }

    pub(crate) fn from_components(components: [f64; 4]) -> Self {
        Self(components)
    }
    pub(crate) fn apply(self, [x, y, z]: [f64; 3]) -> [f64; 3] {
        let [a, b, c, d] = self.0;
        let s = b * x + c * y + d * z;
        [
            2.0 * (a * (x * a - (c * z - d * y)) + s * b) - x,
            2.0 * (a * (y * a - (d * x - b * z)) + s * c) - y,
            2.0 * (a * (z * a - (b * y - c * x)) + s * d) - z,
        ]
    }

    pub(crate) fn position(self, position: [f64; 3]) -> Result<[f64; 3], FrameTransformError> {
        let result = self.apply(position.map(|v| v + 0.0));
        if result.iter().all(|v| v.is_finite()) {
            Ok(result)
        } else {
            finite_vector(self.apply_scaled(position))
        }
    }

    pub(crate) fn state(
        self,
        position: [f64; 3],
        velocity: [f64; 3],
        rate: [f64; 3],
        inverse: bool,
    ) -> Result<([f64; 3], [f64; 3]), FrameTransformError> {
        let (rotation, rate) = if inverse {
            let inverse = self.inverse();
            (inverse, inverse.apply(rate).map(|v| -v))
        } else {
            (self, rate)
        };
        let p = rotation.apply(position.map(|v| v + 0.0));
        let v = rotation.apply(velocity.map(|v| v + 0.0));
        let [rx, ry, rz] = rate;
        let [x, y, z] = p;
        let transport = Vec3::new(rx, ry, rz).cross(Vec3::new(x, y, z));
        let v = [v[0] - transport.x, v[1] - transport.y, v[2] - transport.z];
        if p.iter().chain(&v).all(|v| v.is_finite()) {
            return Ok((p, v));
        }
        let p = rotation.apply_scaled(position);
        let v = rotation.apply_scaled(velocity);
        let transport = ScaledVec3::from_vec3(Vec3::new(rx, ry, rz)).cross(p);
        Ok((finite_vector(p)?, finite_vector(v.sub(transport))?))
    }

    fn apply_scaled(self, input: [f64; 3]) -> ScaledVec3 {
        let input = input.map(ScaledF64::from_f64);
        let [x, y, z] = self.matrix().map(|row| {
            ScaledF64::lincomb_slice(std::array::from_fn::<_, 3, _>(|i| {
                (ScaledF64::from_f64(row[i]), input[i])
            }))
        });
        ScaledVec3 { x, y, z }
    }

    /// Hipparchus `Rotation.getMatrix`: `apply(u)` is this matrix times `u`.
    pub(crate) fn matrix(self) -> Mat3 {
        let [a, b, c, d] = self.0;
        [
            [
                2.0 * (a * a + b * b) - 1.0,
                2.0 * (b * c + a * d),
                2.0 * (b * d - a * c),
            ],
            [
                2.0 * (b * c - a * d),
                2.0 * (a * a + c * c) - 1.0,
                2.0 * (c * d + a * b),
            ],
            [
                2.0 * (b * d + a * c),
                2.0 * (c * d - a * b),
                2.0 * (a * a + d * d) - 1.0,
            ],
        ]
    }
}

#[derive(Clone, Copy)]
pub(super) struct Transform {
    pub(super) rotation: Rotation,
    pub(super) rate: [f64; 3],
}

impl Transform {
    const IDENTITY: Self = Self {
        rotation: Rotation::IDENTITY,
        rate: [0.0; 3],
    };

    pub(super) fn new(celestial: Rotation, era: f64, sp: f64, eop: [f64; 6]) -> Self {
        let [xp, yp, _, lod, _, _] = eop;
        let terrestrial = Self {
            rotation: Rotation::axis(0, yp)
                .then(Rotation::axis(1, xp).then(Rotation::axis(2, -sp)))
                .inverse(),
            rate: [0.0; 3],
        };
        let earth = Self {
            rotation: Rotation::axis(2, era),
            rate: [0.0, 0.0, 7.292115146706979e-5 * (1.0 - lod / super::DAY)],
        };
        let celestial = Self {
            rotation: celestial,
            rate: [0.0; 3],
        };
        // Frame.getTransformTo accumulates from each child toward its parent.
        Self::IDENTITY.then(celestial.then(earth.then(terrestrial.then(Self::IDENTITY))))
    }

    fn then(self, after: Self) -> Self {
        let rotated = after.rotation.apply(self.rate);
        Self {
            rotation: self.rotation.then(after.rotation),
            rate: std::array::from_fn(|i| after.rate[i] + rotated[i]),
        }
    }
}

fn finite_vector(vector: ScaledVec3) -> Result<[f64; 3], FrameTransformError> {
    vector
        .to_vec3()
        .map(|v| [v.x, v.y, v.z])
        .ok_or_else(|| invalid_input("state", "transformed components exceed the finite range"))
}

/// Hipparchus `Rotation.mat2quat`: the quaternion of an orthogonal matrix,
/// from the first of `q0`, `q1`, `q2`, `q3` whose `4 q^2 - 1` exceeds `-0.19`.
pub(crate) fn orthogonal_matrix_quaternion<T: Real>(m: [[T; 3]; 3]) -> [T; 4] {
    let [x, y, z] = [m[0][0], m[1][1], m[2][2]];
    let (half, quarter, one) = (T::from(0.5), T::from(0.25), T::from(1.0));
    let scale = |trace: T| half * (trace + one).sqrt();
    // A trace's binary64 rounding is the trace itself unless its magnitude is
    // below `2^-1022`, where the rounding keeps it above -0.19.
    let selected = |trace: T| trace.to_f64() > -0.19;
    let trace = x + y + z;
    if selected(trace) {
        let a = scale(trace);
        let s = quarter / a;
        return [
            a,
            s * (m[1][2] - m[2][1]),
            s * (m[2][0] - m[0][2]),
            s * (m[0][1] - m[1][0]),
        ];
    }
    let trace = x - y - z;
    if selected(trace) {
        let b = scale(trace);
        let s = quarter / b;
        return [
            s * (m[1][2] - m[2][1]),
            b,
            s * (m[0][1] + m[1][0]),
            s * (m[0][2] + m[2][0]),
        ];
    }
    let trace = y - x - z;
    if selected(trace) {
        let c = scale(trace);
        let s = quarter / c;
        return [
            s * (m[2][0] - m[0][2]),
            s * (m[0][1] + m[1][0]),
            c,
            s * (m[2][1] + m[1][2]),
        ];
    }
    let d = scale(z - x - y);
    let s = quarter / d;
    [
        s * (m[0][1] - m[1][0]),
        s * (m[0][2] + m[2][0]),
        s * (m[2][1] + m[1][2]),
        d,
    ]
}
