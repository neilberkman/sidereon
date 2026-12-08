//! Empirical acceleration in the QSW frame and its Cartesian Jacobians.

use super::{EmpiricalHarmonic, RtnAxis};
use crate::astro::error::PropagationError;
use crate::astro::frames::iers2010::rotation::Rotation;
use crate::astro::math::ad::{FieldVec3, Grad, Vec3};
use crate::astro::math::fast_math::linear_combination_3;

/// One constant or once-per-revolution RTN acceleration in SI units.
pub(crate) fn orekit_rtn_acceleration_si(
    position_m: [f64; 3],
    velocity_m_s: [f64; 3],
    axis: RtnAxis,
    harmonic: EmpiricalHarmonic,
    coefficient_m_s2: f64,
) -> Option<[f64; 3]> {
    let [x, y, z] = position_m;
    let [vx, vy, vz] = velocity_m_s;
    let p = Vec3::new(x, y, z);
    let v = Vec3::new(vx, vy, vz);
    let direction = qsw(p, v)?.inverse().apply(axis.unit());
    let amplitude = coefficient_m_s2 * harmonic_value(p, v, harmonic)?;
    let acceleration = direction.map(|value| amplitude * value);
    acceleration
        .iter()
        .all(|x| x.is_finite())
        .then_some(acceleration)
}

/// One constant or once-per-revolution RTN acceleration and its partials
/// with respect to the Cartesian state and coefficient, in SI units.
///
/// The direction follows Orekit's QSW rotation. The harmonics use the
/// argument of latitude measured from the ascending node in the inertial
/// plane.
#[allow(clippy::type_complexity)]
pub(crate) fn orekit_rtn_acceleration_and_partials_si(
    position_m: [f64; 3],
    velocity_m_s: [f64; 3],
    axis: RtnAxis,
    harmonic: EmpiricalHarmonic,
    coefficient_m_s2: f64,
) -> Result<([f64; 3], [[f64; 6]; 3], [f64; 3]), PropagationError> {
    let [x, y, z] = position_m;
    let [vx, vy, vz] = velocity_m_s;
    let p = Vec3::new(x, y, z);
    let v = Vec3::new(vx, vy, vz);
    let pf = FieldVec3::<7>::new(
        Grad::variable(0, x),
        Grad::variable(1, y),
        Grad::variable(2, z),
    );
    let vf = FieldVec3::<7>::new(
        Grad::variable(3, vx),
        Grad::variable(4, vy),
        Grad::variable(5, vz),
    );
    let failed = || PropagationError::NumericalFailure("SI empirical acceleration".into());
    let unit = axis.unit();
    let direction = qsw(p, v).ok_or_else(failed)?.inverse().apply(unit);
    let direction_field = inverse_axis(qsw_field(pf, vf).ok_or_else(failed)?, unit);
    let amplitude = coefficient_m_s2 * harmonic_value(p, v, harmonic).ok_or_else(failed)?;
    let amplitude_field = Grad::variable(6, coefficient_m_s2)
        .mul(harmonic_field(pf, vf, harmonic).ok_or_else(failed)?);
    let field = FieldVec3::from_scaled(amplitude_field, direction_field);
    let acceleration = direction.map(|value| amplitude * value);
    let derivative = [field.x.grad, field.y.grad, field.z.grad];
    if acceleration
        .iter()
        .chain(derivative.iter().flatten())
        .all(|x| x.is_finite())
    {
        Ok((
            acceleration,
            derivative.map(|[a, b, c, d, e, f, _]| [a, b, c, d, e, f]),
            derivative.map(|partial| partial[6]),
        ))
    } else {
        Err(failed())
    }
}

impl RtnAxis {
    fn unit(self) -> [f64; 3] {
        match self {
            Self::Radial => [1.0, 0.0, 0.0],
            Self::AlongTrack => [0.0, 1.0, 0.0],
            Self::CrossTrack => [0.0, 0.0, 1.0],
        }
    }
}

fn qsw(p: Vec3, v: Vec3) -> Option<Rotation> {
    let y = p.cross(p.cross(v)).normalize()?;
    let z = y.cross(p).normalize()?;
    let x = p.normalize()?;
    let basis = [[x.x, x.y, x.z], [z.x, z.y, z.z], [y.x, y.y, y.z]];
    let target = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
    let matrix = target.map(|[a, b, c]| {
        std::array::from_fn(|i| {
            linear_combination_3(basis[0][i], a, basis[1][i], b, basis[2][i], c)
        })
    });
    let q = quaternion(matrix, |x| x, |x| 0.5 * (x + 1.0).sqrt(), |x| 0.25 / x);
    Some(Rotation::from_components(q))
}

fn qsw_field(p: FieldVec3<7>, v: FieldVec3<7>) -> Option<[Grad<7>; 4]> {
    let y = p.cross(p.cross(v)).normalize()?;
    let z = y.cross(p).normalize()?;
    let x = p.normalize()?;
    let basis = [[x.x, x.y, x.z], [z.x, z.y, z.z], [y.x, y.y, y.z]];
    let target = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
    let matrix = target.map(|[a, b, c]| {
        std::array::from_fn(|i| {
            basis[0][i]
                .mul(Grad::constant(a))
                .add(basis[1][i].mul(Grad::constant(b)))
                .add(basis[2][i].mul(Grad::constant(c)))
        })
    });
    Some(
        quaternion(
            matrix.map(|row| row.map(RotationGradient)),
            |x| x.0.value,
            |x| RotationGradient(x.0.add_f64(1.0).sqrt().mul_f64(0.5)),
            |x| RotationGradient(x.0.reciprocal().mul_f64(0.25)),
        )
        .map(|x| x.0),
    )
}

#[derive(Clone, Copy)]
struct RotationGradient(Grad<7>);

impl std::ops::Add for RotationGradient {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0.add(rhs.0))
    }
}

impl std::ops::Sub for RotationGradient {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0.sub(rhs.0))
    }
}

impl std::ops::Mul for RotationGradient {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self(self.0.mul(rhs.0))
    }
}

fn quaternion<T>(
    [[a, b, c], [d, e, f], [g, h, i]]: [[T; 3]; 3],
    real: impl Fn(T) -> f64,
    root: impl Fn(T) -> T,
    inverse: impl Fn(T) -> T,
) -> [T; 4]
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Mul<Output = T>,
{
    let sum = a + e + i;
    if real(sum) > -0.19 {
        let q = root(sum);
        let k = inverse(q);
        [q, k * (f - h), k * (g - c), k * (b - d)]
    } else {
        let sum = a - e - i;
        if real(sum) > -0.19 {
            let q = root(sum);
            let k = inverse(q);
            [k * (f - h), q, k * (b + d), k * (c + g)]
        } else {
            let sum = e - a - i;
            if real(sum) > -0.19 {
                let q = root(sum);
                let k = inverse(q);
                [k * (g - c), k * (b + d), q, k * (h + f)]
            } else {
                let q = root(i - a - e);
                let k = inverse(q);
                [k * (b - d), k * (c + g), k * (h + f), q]
            }
        }
    }
}

fn inverse_axis([q0, q1, q2, q3]: [Grad<7>; 4], [x, y, z]: [f64; 3]) -> FieldVec3<7> {
    let s = q1.mul_f64(x).add(q2.mul_f64(y)).add(q3.mul_f64(z));
    let m0 = q0.negate();
    let component = |x: f64, q: Grad<7>, cross: Grad<7>| {
        m0.mul(m0.mul_f64(x).sub(cross))
            .add(s.mul(q))
            .mul_f64(2.0)
            .sub_f64(x)
    };
    FieldVec3::new(
        component(x, q1, q2.mul_f64(z).sub(q3.mul_f64(y))),
        component(y, q2, q3.mul_f64(x).sub(q1.mul_f64(z))),
        component(z, q3, q1.mul_f64(y).sub(q2.mul_f64(x))),
    )
}

fn harmonic_value(p: Vec3, v: Vec3, harmonic: EmpiricalHarmonic) -> Option<f64> {
    if harmonic == EmpiricalHarmonic::Constant {
        return Some(1.0);
    }
    let cross = p.cross(v).normalize()?;
    let node = Vec3::new(0.0, 0.0, 1.0).cross(cross).normalize()?;
    let direction = match harmonic {
        EmpiricalHarmonic::Cosine => node,
        EmpiricalHarmonic::Sine => cross.cross(node),
        EmpiricalHarmonic::Constant => unreachable!(),
    };
    Some(p.normalize()?.dot(direction))
}

fn harmonic_field(
    p: FieldVec3<7>,
    v: FieldVec3<7>,
    harmonic: EmpiricalHarmonic,
) -> Option<Grad<7>> {
    if harmonic == EmpiricalHarmonic::Constant {
        return Some(Grad::ONE);
    }
    let cross = p.cross(v).normalize()?;
    let node = FieldVec3::constant(Vec3::new(0.0, 0.0, 1.0))
        .cross(cross)
        .normalize()?;
    let direction = match harmonic {
        EmpiricalHarmonic::Cosine => node,
        EmpiricalHarmonic::Sine => cross.cross(node),
        EmpiricalHarmonic::Constant => unreachable!(),
    };
    Some(p.normalize()?.dot(direction))
}
