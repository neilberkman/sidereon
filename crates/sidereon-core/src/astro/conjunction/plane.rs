//! The two-dimensional case of Hipparchus EigenDecompositionSymmetric.

use crate::astro::math::dyadic::{binary64_integer, sqrt_ratio, BINARY64_SHIFT};
use crate::astro::math::fast_math;
use crate::astro::math::mat3::Mat3;
use num_bigint::{BigInt, BigUint};

fn integer(x: f64) -> BigInt {
    let (significand, shift) = binary64_integer(x).expect("finite encounter component");
    BigInt::from(significand) << shift
}

// The symmetric covariance sum in units of 2^-1075.
fn symmetric_sum_entry(a: &Mat3, b: &Mat3, i: usize, j: usize) -> BigInt {
    integer(a[i][j]) + integer(b[i][j]) + integer(a[j][i]) + integer(b[j][i])
}

/// A positive semidefinite covariance vanishes in the plane perpendicular
/// to the relative velocity when each row is parallel to that velocity.
pub(super) fn covariance_is_along_velocity(a: &Mat3, b: &Mat3, velocity: [f64; 3]) -> bool {
    let pivot = velocity.iter().position(|&v| v != 0.0).unwrap();
    let velocity = velocity.map(integer);
    let symmetric = |i, j| symmetric_sum_entry(a, b, i, j);
    (0..3).all(|i| {
        let along = symmetric(i, pivot);
        (0..3)
            .filter(|&j| j != pivot)
            .all(|j| &along * &velocity[j] == symmetric(i, j) * &velocity[pivot])
    })
}

/// Principal deviations in metres divided by 2^shift, and the miss in
/// the recovered principal axes with the same units as `position`.
pub(super) fn recover_transverse_components(
    a: &Mat3,
    b: &Mat3,
    velocity: [f64; 3],
    z_hat: [f64; 3],
    position: [f64; 3],
) -> ([f64; 2], [f64; 2], i32) {
    // Products of integers, exact where `vec3` rounds.
    let cross = |[ax, ay, az]: &[BigInt; 3], [bx, by, bz]: &[BigInt; 3]| {
        [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx]
    };
    let dot =
        |a: &[BigInt; 3], b: &[BigInt; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<BigInt>();
    let velocity = velocity.map(integer);
    // Keep the encounter axes perpendicular to the velocity exactly so that
    // an along-velocity covariance contributes zero to each product.
    let x = cross(&z_hat.map(integer), &velocity);
    let z = cross(&velocity, &x);
    let x2 = dot(&x, &x);
    let z2 = dot(&z, &z);
    let cov: [[BigInt; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| symmetric_sum_entry(a, b, i, j)));
    let cx = cov.each_ref().map(|row| dot(row, &x));
    let cz = cov.each_ref().map(|row| dot(row, &z));
    let xx = dot(&x, &cx) * 1_000_000_u32;
    let xz = dot(&x, &cz) * 1_000_000_u32;
    let zz = dot(&z, &cz) * 1_000_000_u32;
    let exponent = |product: &BigInt, norm_bits| {
        (product != &BigInt::ZERO).then_some(product.bits() as i32 - norm_bits)
    };
    let Some(exponent) = [
        exponent(&xx, x2.bits() as i32),
        exponent(&xz, ((x2.bits() + z2.bits()) / 2) as i32),
        exponent(&zz, z2.bits() as i32),
    ]
    .into_iter()
    .flatten()
    .max() else {
        return ([0.0; 2], [0.0; 2], 0);
    };
    // The bit lengths locate the largest entry within a factor of four.
    // Scale it before conversion so even entries below the binary64 range
    // in m² can yield representable deviations. The scale is even in m².
    let cov_units = BINARY64_SHIFT as i32 + 1;
    let shift = (exponent - cov_units).div_euclid(2);
    let cov_units = cov_units + 2 * shift;
    let project = |product: &BigInt, norms_squared: BigInt| {
        let magnitude = root_at_scale(
            product.magnitude().pow(2),
            norms_squared.magnitude(),
            -2 * cov_units,
        );
        magnitude.copysign(if product < &BigInt::ZERO { -1.0 } else { 1.0 })
    };
    let a = project(&xx, &x2 * &x2);
    let b = project(&xz, &x2 * &z2);
    let d = project(&zz, &z2 * &z2);
    let high = (a + d) * 0.5 + libm::hypot((a - d) * 0.5, b);
    if high <= 0.0 {
        return ([0.0; 2], [0.0; 2], 0);
    }
    let major = high.sqrt();
    let determinant = xx * zz - xz.pow(2);
    let minor = if determinant > BigInt::ZERO {
        // The determinant divided by the major variance gives the minor
        // variance. Take its root before converting to binary64.
        let (significand, exponent) = binary64_integer(high).unwrap();
        root_at_scale(
            determinant.into_parts().1,
            &(x2.magnitude() * z2.magnitude() * significand as u64),
            BINARY64_SHIFT as i32 - exponent as i32 - 2 * cov_units,
        )
        .min(major)
    } else {
        0.0
    };
    let position = position.map(integer);
    let miss_component = |axis, norm_squared: &BigInt| {
        let product = dot(axis, &position);
        let magnitude = sqrt_ratio(&product.magnitude().pow(2), norm_squared.magnitude());
        magnitude.copysign(if product < BigInt::ZERO { -1.0 } else { 1.0 })
    };
    let (x, z) = (miss_component(&x, &x2), miss_component(&z, &z2));
    // The recovered matrix has its own scale. Use its principal axes for
    // every nonzero coupling, irrespective of the coupling in m².
    let miss = if b == 0.0 {
        if a > d {
            [z, -x]
        } else {
            [x, z]
        }
    } else {
        let angle = 0.5 * libm::atan2(-2.0 * b, d - a);
        let (s, c) = libm::sincos(angle);
        [c * x + s * z, -s * x + c * z]
    };
    ([minor, major], miss, shift)
}

fn root_at_scale(numerator: BigUint, denominator: &BigUint, exponent: i32) -> f64 {
    let shift = exponent + 2 * BINARY64_SHIFT as i32;
    if shift >= 0 {
        sqrt_ratio(&(numerator << shift as usize), denominator)
    } else {
        sqrt_ratio(&numerator, &(denominator << (-shift) as usize))
    }
}

pub(super) fn variances(a: f64, b: f64, mut d: f64) -> [f64; 2] {
    // Householder reduction of the upper triangle.
    let mut e = if b > 0.0 {
        -(b * b).sqrt()
    } else {
        (b * b).sqrt()
    };
    if e != 0.0 {
        let h = b - e;
        let beta = -1.0 / (e * h);
        let z = beta * (d * h);
        let gamma = (z * h) * (beta / 2.0);
        let z = z - gamma * h;
        d -= h * z + z * h;
    }
    let epsilon = f64::EPSILON * 0.5;
    let threshold = epsilon * a.abs().max(d.abs()).max(e.abs());
    let insignificant = |v: f64| if v.abs() <= threshold { 0.0 } else { v };
    let mut a = insignificant(a);
    d = insignificant(d);
    e = insignificant(e);
    // Implicit QL iteration on the two diagonal entries and their coupling.
    for _ in 0..30 {
        let delta = a.abs() + d.abs();
        if e.abs() + delta == delta {
            break;
        }
        let shift = (d - a) / (2.0 * e);
        let t = (1.0 + shift * shift).sqrt();
        let q = d - a + e / if shift < 0.0 { shift - t } else { shift + t };
        let (s, c) = if e.abs() >= q.abs() {
            let c = q / e;
            let s = 1.0 / (c * c + 1.0).sqrt();
            (s, c * s)
        } else {
            let s = e / q;
            let c = 1.0 / (s * s + 1.0).sqrt();
            (s * c, c)
        };
        let t = (a - d) * s + 2.0 * c * e;
        let u = s * t;
        d += u;
        a -= u;
        e = c * t - e;
    }
    let threshold = epsilon * a.abs().max(d.abs());
    let suppress = |v: f64| if v.abs() < threshold { 0.0 } else { v };
    if a < d {
        [suppress(a), suppress(d)]
    } else {
        [suppress(d), suppress(a)]
    }
}

/// Orekit's `DEFAULT_ZERO_THRESHOLD`, below which the off-diagonal entry of
/// the plane covariance in m^2 leaves the axes unrotated.
pub(super) const ZERO_THRESHOLD_M2: f64 = 1e-15;

/// Orekit's `DEFAULT_SYMMETRY_EPSILON`, passed to Hipparchus
/// `EigenDecompositionSymmetric` in `ShortTermEncounter2DDefinition`.
const SYMMETRY_EPSILON: f64 = 1e-8;

/// Principal deviations, rotated miss, and whether Orekit's 2D plane
/// eigendecomposition fails on `cov` (because Hipparchus rejects the
/// off-diagonal asymmetry or returns a non-positive or non-finite eigenvalue).
/// `zero_threshold` is `ZERO_THRESHOLD_M2` divided by the power of two that
/// divides `cov`.
pub(super) fn principal_components_checked(
    cov: [[f64; 2]; 2],
    miss: [f64; 2],
    zero_threshold: f64,
) -> ([f64; 2], [f64; 2], bool) {
    let [[a, b], [c, d]] = cov;
    let asymmetric = (b - c).abs() > b.abs().max(c.abs()) * SYMMETRY_EPSILON;
    let mut eigen = variances(a, b, d);
    let defective_eigen = eigen.iter().any(|v| !v.is_finite() || *v <= 0.0);
    if defective_eigen {
        // A zero dispersion makes Alfano divide by zero. Retain an available
        // small variance from the determinant, including a diagonal entry
        // below the eigensolver's relative threshold. The split products
        // keep the determinant of the stored entries through the
        // cancellation of a nearly rank-one matrix.
        let mid = a * 0.5 + d * 0.5;
        let high = mid + libm::hypot((a - d) * 0.5, b);
        let low = if b == 0.0 {
            a.min(d)
        } else if high > 0.0 {
            let determinant = fast_math::linear_combination_2(a, d, -b, b);
            if determinant.is_finite() {
                determinant / high
            } else {
                fast_math::linear_combination_2(a, d / high, -b, b / high)
            }
        } else {
            0.0
        };
        eigen = if low <= 0.0 && high <= 0.0 {
            [0.0; 2]
        } else {
            [low.max(0.0), high]
        };
    }
    (
        eigen.map(f64::sqrt),
        principal_miss(cov, miss, zero_threshold),
        asymmetric || defective_eigen,
    )
}

#[cfg(all(test, sidereon_repo_tests))]
pub(super) fn principal_components(
    cov: [[f64; 2]; 2],
    miss: [f64; 2],
    zero_threshold: f64,
) -> ([f64; 2], [f64; 2]) {
    let (sigmas, rotated_miss, _) = principal_components_checked(cov, miss, zero_threshold);
    (sigmas, rotated_miss)
}

pub(super) fn principal_miss(
    [[a, b], [_, d]]: [[f64; 2]; 2],
    [x, y]: [f64; 2],
    zero_threshold: f64,
) -> [f64; 2] {
    let angle = if b.abs() > zero_threshold {
        let t = (d - a) / (2.0 * b);
        // Orekit takes this sign from b / sqrt(a d), which has the sign of b
        // wherever a d is positive and finite. Where rounding leaves a
        // diagonal entry below zero, that square root is NaN, and the sign of
        // b still selects the rotation that diagonalizes the matrix.
        fast_math::atan(t - b.signum() * (1.0 + t * t).sqrt())
    } else if a > d {
        std::f64::consts::FRAC_PI_2
    } else {
        0.0
    };
    let (s, c) = (fast_math::sin(angle), fast_math::cos(angle));
    [0.0 + c * x + s * y, 0.0 + (-s) * x + c * y]
}
