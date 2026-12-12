//! The two-dimensional case of Hipparchus EigenDecompositionSymmetric.

use crate::astro::math::fast_math;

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

/// Principal deviations and the rotated miss. `zero_threshold` is
/// `ZERO_THRESHOLD_M2` divided by the power of two that divides `cov`.
pub(super) fn principal_components(
    cov: [[f64; 2]; 2],
    [x, y]: [f64; 2],
    zero_threshold: f64,
) -> ([f64; 2], [f64; 2]) {
    let [[a, b], [_, d]] = cov;
    let mut eigen = variances(a, b, d);
    if eigen[0] == 0.0 || eigen.iter().any(|v| !v.is_finite() || *v < 0.0) {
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
        eigen = [low.max(0.0), high];
    }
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
    (
        eigen.map(f64::sqrt),
        [0.0 + c * x + s * y, 0.0 + (-s) * x + c * y],
    )
}
