//! Lambert two-point boundary-value orbit solver (Battin's method).
//!
//! Given two position vectors and a time of flight, solve for the transfer
//! orbit velocities at each endpoint.
//!
//! Algorithm 61, Vallado, *Fundamentals of Astrodynamics and Applications*
//! (2022), pp. 505-510. The velocity transfer uses the Thompson (2013/2018)
//! hodograph formulation.
//!
//! ## Reference constants
//!
//! `VALLADO_MU` below is a reference-suite value, NOT the WGS84/EGM datum. It
//! matches the Vallado worked examples and the `valladopy` reference suite that
//! the unit tests validate against (`VALLADO_MU = 398600.4415`, not the
//! WGS84/GM value in [`crate::astro::constants`]). It is kept local so the
//! solver stays bit-exact with that published reference rather than drifting to
//! a different datum. Callers needing the WGS84/GM datum must use the constants
//! module, not this value.

use std::f64::consts::{LN_2, PI};

/// Earth gravitational parameter (km^3/s^2), Vallado reference suite value (not
/// the WGS84/GM datum in [`crate::astro::constants`]).
const VALLADO_MU: f64 = 398600.4415;
const TWOPI: f64 = 2.0 * PI;
const SMALL: f64 = 1e-10;

use crate::astro::math::{netlib::dot3 as dot, vec3};

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    vec3::cross3_ref(a, b)
}

/// `a * b - c * d` by Kahan's fused multiply-add algorithm: the rounding error
/// of `c * d` is recovered exactly and added back, so the result stays within
/// 2 ULP of the exact difference even when the two products nearly cancel.
fn difference_of_products(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let cd = c * d;
    let err = libm::fma(-c, d, cd);
    libm::fma(a, b, -cd) + err
}

/// `a x b` with each component a compensated difference of products. For
/// near-collinear vectors the plain products cancel to a few significant bits
/// or none; this keeps the direction and length of the cross product. It is
/// exactly zero only for exactly collinear vectors.
///
/// Callers use it only where the plain cross product is finite, so no product
/// overflows, and `|a|, |b| >= SMALL` keeps the recovered rounding errors of
/// the products that dominate the result far above the subnormal range.
fn compensated_cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        difference_of_products(a[1], b[2], a[2], b[1]),
        difference_of_products(a[2], b[0], a[0], b[2]),
        difference_of_products(a[0], b[1], a[1], b[0]),
    ]
}

fn mag(a: &[f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn cross_norm(a: &[f64; 3]) -> f64 {
    let sq = dot(a, a);
    if !sq.is_normal() {
        let [x, y, z] = *a;
        libm::hypot(libm::hypot(x, y), z)
    } else {
        sq.sqrt()
    }
}

// `s * a[i]` and `a[i] * s` are bitwise identical (IEEE multiplication is
// commutative), so the shared `scale3` preserves the prior operation order.
fn smul(s: f64, a: &[f64; 3]) -> [f64; 3] {
    vec3::scale3(*a, s)
}

// Kept local: the shared `vec3::add3` debug-asserts finiteness, but the Battin
// solver's overflow guards intentionally let a non-finite intermediate sum form
// and then reject it, so a finiteness assertion here would change that behavior.
fn vadd(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Continued fraction for Battin's method (Vallado Eq. 7-69).
fn seebatt(v: f64) -> f64 {
    let c = [
        9.0 / 7.0,
        16.0 / 63.0,
        25.0 / 99.0,
        36.0 / 143.0,
        49.0 / 195.0,
        64.0 / 255.0,
        81.0 / 323.0,
        100.0 / 399.0,
        121.0 / 483.0,
        144.0 / 575.0,
        169.0 / 675.0,
        196.0 / 783.0,
        225.0 / 899.0,
        256.0 / 1023.0,
        289.0 / 1155.0,
        324.0 / 1295.0,
        361.0 / 1443.0,
        400.0 / 1599.0,
        441.0 / 1763.0,
        484.0 / 1935.0,
    ];

    let sqrtopv = (1.0 + v).sqrt();
    #[allow(clippy::disallowed_methods)] // constant exponent
    let eta = v / (1.0 + sqrtopv).powi(2);

    let mut term2 = 1.0 + c[19] * eta;
    for j in (0..19).rev() {
        term2 = 1.0 + c[j] * eta / term2;
    }

    8.0 * (1.0 + sqrtopv) / (3.0 + 1.0 / (5.0 + eta + (9.0 / 7.0) * eta / term2))
}

/// Continued fraction for Battin's method (Vallado Eq. 7-70).
fn kbatt(v: f64) -> f64 {
    let d = [
        1.0 / 3.0,
        4.0 / 27.0,
        8.0 / 27.0,
        2.0 / 9.0,
        22.0 / 81.0,
        208.0 / 891.0,
        340.0 / 1287.0,
        418.0 / 1755.0,
        598.0 / 2295.0,
        700.0 / 2907.0,
        928.0 / 3591.0,
        1054.0 / 4347.0,
        1330.0 / 5175.0,
        1480.0 / 6075.0,
        1804.0 / 7047.0,
        1978.0 / 8091.0,
        2350.0 / 9207.0,
        2548.0 / 10395.0,
        2968.0 / 11655.0,
        3190.0 / 12987.0,
        3658.0 / 14391.0,
    ];

    // Forward pass
    let mut sum1: f64 = d[0];
    let mut delold: f64 = 1.0;
    let mut termold: f64 = d[0];
    let ktr = 21;

    for di in d.iter().take(ktr).skip(1) {
        if termold.abs() <= 1e-8 {
            break;
        }
        let del = 1.0 / (1.0 + di * v * delold);
        let term = termold * (del - 1.0);
        sum1 += term;
        delold = del;
        termold = term;
    }
    let _ = sum1; // forward pass result not used in final; backward pass is

    // Backward pass
    let mut term2 = 1.0 + d[ktr - 1] * v;
    for i in 0..(ktr - 2) {
        let sum2 = d[ktr - i - 2] * v / term2;
        term2 = 1.0 + sum2;
    }

    d[0] / term2
}

#[derive(Clone, Copy)]
struct TransferPlane {
    normal: [f64; 3],
    near_antipodal: bool,
    sine: f64,
    cosine: f64,
}

struct TransferContext<'a> {
    r1: &'a [f64; 3],
    r2: &'a [f64; 3],
    magr1: f64,
    magr2: f64,
    /// Length of the compensated `r1 x r2`, read by the recovery solver.
    magrcrossr: f64,
    cosdeltanu: f64,
    dnu: f64,
    plane: TransferPlane,
    /// Oriented unit normal of the compensated `r1 x r2`, or of `r1 x v1` for
    /// an exact 180-degree transfer, read by the recovery solver.
    recovery_normal: [f64; 3],
    dm: DirectionOfMotion,
    de: DirectionOfEnergy,
    nrev: i32,
    dtsec: f64,
}

/// Hodograph velocity transfer (Thompson 2013/2018).
fn hodograph(
    r1: &[f64; 3],
    r2: &[f64; 3],
    plane: &TransferPlane,
    p: f64,
    ecc: f64,
    dtsec: f64,
) -> ([f64; 3], [f64; 3]) {
    let magr1 = mag(r1);
    let magr2 = mag(r2);

    let sqrtmup = (VALLADO_MU * p).sqrt();
    let a = VALLADO_MU * (1.0 / magr1 - 1.0 / p);
    #[allow(clippy::disallowed_methods)] // constant exponent
    let b = (VALLADO_MU * ecc / p).powi(2) - a * a;
    let mut x1 = if b <= 0.0 { 0.0 } else { -b.sqrt() };

    if plane.near_antipodal {
        if ecc < 1.0 {
            let ptx =
                TWOPI * (libm::pow(p, 3.0) / (VALLADO_MU * libm::pow(1.0 - ecc * ecc, 3.0))).sqrt();
            if dtsec % ptx > ptx * 0.5 {
                x1 = -x1;
            }
        }
    } else {
        // Common path
        let y2a = VALLADO_MU / p - x1 * plane.sine + a * plane.cosine;
        let y2b = VALLADO_MU / p + x1 * plane.sine + a * plane.cosine;
        if (VALLADO_MU / magr2 - y2b).abs() < (VALLADO_MU / magr2 - y2a).abs() {
            x1 = -x1;
        }
    }

    let nr1 = cross(&plane.normal, r1);
    let v1t = smul(
        sqrtmup / magr1,
        &vadd(&smul(x1 / VALLADO_MU, r1), &nr1.map(|x| x / magr1)),
    );

    let x2 = x1 * plane.cosine + a * plane.sine;
    let nr2 = cross(&plane.normal, r2);
    let v2t = smul(
        sqrtmup / magr2,
        &vadd(&smul(x2 / VALLADO_MU, r2), &nr2.map(|x| x / magr2)),
    );

    (v1t, v2t)
}

/// Direction of motion for the Lambert transfer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirectionOfMotion {
    /// Short-way transfer (transfer angle < 180 degrees).
    Short,
    /// Long-way transfer (transfer angle > 180 degrees).
    Long,
}

/// Direction of energy for the Lambert transfer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DirectionOfEnergy {
    /// Low-energy branch.
    Low,
    /// High-energy branch.
    High,
}

/// Error returned when the Lambert solver cannot produce a valid transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LambertError {
    /// The Battin iteration did not reach the convergence tolerance.
    #[error("Lambert solver did not converge")]
    NoConvergence,
    /// A supplied position vector has (near) zero magnitude.
    #[error("position vector has near-zero magnitude")]
    ZeroVector,
    /// The time of flight is not strictly positive (or not finite).
    #[error("time of flight must be strictly positive")]
    NonPositiveTimeOfFlight,
    /// The revolution count is negative or the collinear endpoints do not
    /// define a transfer plane, including with `v1` for a 180-degree transfer.
    #[error("transfer-plane geometry is degenerate or the revolution count is negative")]
    DegenerateGeometry,
    /// An intermediate or output value was not finite (NaN or infinity).
    #[error("non-finite value encountered")]
    NonFiniteValue,
}

/// True when every component of a 3-vector is finite.
fn all_finite(a: &[f64; 3]) -> bool {
    a.iter().all(|x| x.is_finite())
}

/// Solve Lambert's problem using Battin's method.
///
/// Given two position vectors (km) and a time of flight (seconds), return the
/// transfer velocity vectors at `r1` and `r2` (km/s). `v1` is only consulted for
/// the degenerate 180-degree transfer where the transfer-plane normal is
/// otherwise undefined. The revolution count must be nonnegative.
///
/// Algorithm 61, Vallado 2022, pp. 505-510.
pub fn battin(
    r1: &[f64; 3],
    r2: &[f64; 3],
    v1: &[f64; 3],
    dm: DirectionOfMotion,
    de: DirectionOfEnergy,
    nrev: i32,
    dtsec: f64,
) -> Result<([f64; 3], [f64; 3]), LambertError> {
    // Validate inputs before any division or normalization so degenerate input
    // surfaces as a typed error instead of an Ok(NaN/Inf) transfer.
    if !all_finite(r1) || !all_finite(r2) || !all_finite(v1) {
        return Err(LambertError::NonFiniteValue);
    }

    let magr1 = mag(r1);
    let magr2 = mag(r2);
    // Reject magnitudes that overflowed to infinity (finite but huge inputs);
    // otherwise the plane normalization below collapses to zero and fabricates a
    // finite transfer.
    if !magr1.is_finite() || !magr2.is_finite() {
        return Err(LambertError::NonFiniteValue);
    }
    if magr1 < SMALL || magr2 < SMALL {
        return Err(LambertError::ZeroVector);
    }

    if !dtsec.is_finite() || dtsec <= 0.0 {
        return Err(LambertError::NonPositiveTimeOfFlight);
    }
    if nrev < 0 {
        return Err(LambertError::DegenerateGeometry);
    }

    // Angle between position vectors
    let cosdeltanu = (dot(r1, r2) / (magr1 * magr2)).clamp(-1.0, 1.0);
    let reference_normal = cross(r1, r2);
    let reference_magrcrossr = cross_norm(&reference_normal);
    // The endpoint normal `r1 x r2` is normalized in the hodograph; if its
    // magnitude overflowed, that normalization would collapse to zero.
    if !reference_magrcrossr.is_finite() {
        return Err(LambertError::NonFiniteValue);
    }
    // Below the sine cutoff the reference takes its 180-degree branch and does
    // not use `r1 x r2`, whose plain products cancel there. The compensated
    // cross product then fixes the angle and the plane, and it always feeds
    // the recovery solver.
    let near_collinear = reference_magrcrossr / (magr1 * magr2) < SMALL;
    let endpoint_normal = compensated_cross(r1, r2);
    let magrcrossr = cross_norm(&endpoint_normal);
    let (plane_normal, plane_magrcrossr) = if near_collinear {
        (endpoint_normal, magrcrossr)
    } else {
        (reference_normal, reference_magrcrossr)
    };
    let sign = if dm == DirectionOfMotion::Short {
        1.0
    } else {
        -1.0
    };
    let sindeltanu = sign * plane_magrcrossr / (magr1 * magr2);
    let mut dnu = libm::atan2(sindeltanu, cosdeltanu);
    if dnu < 0.0 {
        dnu += TWOPI;
    }

    let antipodal = plane_magrcrossr == 0.0;
    let orient = |normal: [f64; 3]| match dm {
        DirectionOfMotion::Short => normal,
        DirectionOfMotion::Long => normal.map(|x| -x),
    };
    let (normal, recovery_normal) = if antipodal {
        let velocity_normal = cross(r1, v1);
        let length = cross_norm(&velocity_normal);
        if cosdeltanu >= 0.0 || !length.is_finite() || length == 0.0 {
            return Err(LambertError::DegenerateGeometry);
        }
        let normal = velocity_normal.map(|x| x / length);
        (normal, normal)
    } else {
        (
            orient(plane_normal.map(|x| x / plane_magrcrossr)),
            orient(endpoint_normal.map(|x| x / magrcrossr)),
        )
    };
    // Near collinearity, forming the angle can lose the small sine entirely.
    let near_collinear = near_collinear && !antipodal;
    let near_parallel = near_collinear && cosdeltanu > 0.0;
    let near_antipodal = antipodal || (near_collinear && cosdeltanu < 0.0);
    let (sine, cosine) = if near_collinear {
        (sindeltanu, cosdeltanu)
    } else {
        (libm::sin(dnu), libm::cos(dnu))
    };
    let plane = TransferPlane {
        normal,
        near_antipodal,
        sine,
        cosine,
    };

    let ctx = TransferContext {
        r1,
        r2,
        magr1,
        magr2,
        magrcrossr,
        cosdeltanu,
        dnu,
        plane,
        recovery_normal,
        dm,
        de,
        nrev,
        dtsec,
    };

    if !near_parallel {
        if let Some(vels) = solve_reference(&ctx) {
            return Ok(vels);
        }
    }

    solve_recovered(&ctx)
}

/// Evaluate Vallado's Algorithm 61 in its reference operation order. Returns
/// `None` whenever the reference path hits a non-finite intermediate, enters
/// the negative-`b` branch or collapses `xn` to a non-positive root in the
/// high-energy loop, or fails to settle under the unscaled step test.
fn solve_reference(ctx: &TransferContext<'_>) -> Option<([f64; 3], [f64; 3])> {
    let chord = (ctx.magr1 * ctx.magr1 + ctx.magr2 * ctx.magr2
        - 2.0 * ctx.magr1 * ctx.magr2 * ctx.cosdeltanu)
        .sqrt();
    let s = (ctx.magr1 + ctx.magr2 + chord) * 0.5;
    let eps = ctx.magr2 / ctx.magr1 - 1.0;

    let lam = 1.0 / s * (ctx.magr1 * ctx.magr2).sqrt() * libm::cos(ctx.dnu * 0.5);
    let (one_plus_lam, one_minus_lam) = (1.0 + lam, 1.0 - lam);
    let sin_half = libm::sin(ctx.dnu * 0.5);
    #[allow(clippy::disallowed_methods)] // constant exponent
    let l_ = (one_minus_lam / one_plus_lam).powi(2);
    #[allow(clippy::disallowed_methods)] // constant exponent
    let m =
        8.0 * VALLADO_MU * ctx.dtsec.powi(2) / (libm::pow(s, 3.0) * libm::pow(one_plus_lam, 6.0));
    if !chord.is_finite() || !l_.is_finite() || !m.is_finite() {
        return None;
    }

    if ctx.de == DirectionOfEnergy::High && ctx.nrev > 0 {
        if l_ == 0.0 {
            return None;
        }
        let mut xn = 1e-20;
        let mut x = 10.0;
        for _ in 0..20 {
            x = xn;
            let temp = 1.0 / (2.0 * (l_ - x * x));
            let temp1 = x.sqrt();
            let temp2 = (ctx.nrev as f64 * PI * 0.5 + libm::atan(temp1)) / temp1;
            let h1 = temp * (l_ + x) * (1.0 + 2.0 * x + l_);
            let h2 = temp * m * temp1 * ((l_ - x * x) * temp2 - (l_ + x));

            let b = 0.25 * 27.0 * h2 / libm::pow(temp1 * (1.0 + h1), 3.0);
            if b < 0.0 {
                return None;
            }
            let a_ = libm::pow(b.sqrt() + (b + 1.0).sqrt(), 1.0 / 3.0);
            let f = a_ + 1.0 / a_;

            let y = 2.0 / 3.0 * temp1 * (1.0 + h1) * ((b + 1.0).sqrt() / f + 1.0);
            #[allow(clippy::disallowed_methods)] // constant exponent
            {
                xn = 0.5
                    * ((m / (y * y) - (1.0 + l_))
                        - ((m / (y * y) - (1.0 + l_)).powi(2) - 4.0 * l_).sqrt());
            }
            if !xn.is_finite() || xn <= 0.0 {
                return None;
            }
            if (xn - x).abs() < SMALL {
                break;
            }
        }

        let converged = (xn - x).abs() < SMALL;
        if !converged {
            return None;
        }

        #[allow(clippy::disallowed_methods)] // constant exponent
        let a_orbit = s * one_plus_lam.powi(2) * (1.0 + xn) * (l_ + xn) / (8.0 * xn);
        #[allow(clippy::disallowed_methods)] // constant exponents
        let p = 2.0 * ctx.magr1 * ctx.magr2 * (1.0 + xn) * sin_half.powi(2)
            / (s * one_plus_lam.powi(2) * (l_ + xn));
        let ecc = (1.0 - p / a_orbit).sqrt();
        if !a_orbit.is_finite() || a_orbit <= 0.0 || !p.is_finite() || p <= 0.0 || !ecc.is_finite()
        {
            return None;
        }
        let vels = hodograph(ctx.r1, ctx.r2, &ctx.plane, p, ecc, ctx.dtsec);
        (all_finite(&vels.0) && all_finite(&vels.1)).then_some(vels)
    } else {
        let mut xn = if ctx.nrev > 0 { 1.0 + 4.0 * l_ } else { l_ };
        let mut x = 10.0;
        let max_loops = 30;
        let mut loops = 0;
        let mut y = 0.0;

        // Always perform at least one iteration so an initial guess near the
        // sentinel x = 10.0 cannot exit before y is evaluated.
        while (loops == 0 || (xn - x).abs() >= SMALL) && loops < max_loops {
            x = xn;
            loops += 1;

            let (h1, h2) = if ctx.nrev > 0 {
                #[allow(clippy::disallowed_methods)] // constant exponent
                let temp = 1.0 / ((1.0 + 2.0 * x + l_) * (4.0 * x.powi(2)));
                let temp1 = (ctx.nrev as f64 * PI * 0.5 + libm::atan(x.sqrt())) / x.sqrt();
                #[allow(clippy::disallowed_methods)] // constant exponents
                let h1 =
                    temp * (l_ + x).powi(2) * (3.0 * (1.0 + x).powi(2) * temp1 - (3.0 + 5.0 * x));
                let h2 = temp * m * ((x * x - x * (1.0 + l_) - 3.0 * l_) * temp1 + (3.0 * l_ + x));
                (h1, h2)
            } else {
                let tempx = seebatt(x);
                let denom = 1.0 / ((1.0 + 2.0 * x + l_) * (4.0 * x + tempx * (3.0 + x)));
                #[allow(clippy::disallowed_methods)] // constant exponent
                let h1 = (l_ + x).powi(2) * (1.0 + 3.0 * x + tempx) * denom;
                let h2 = m * (x - l_ + tempx) * denom;
                (h1, h2)
            };

            let b = 0.25 * 27.0 * h2 / libm::pow(1.0 + h1, 3.0);
            let u = 0.5 * b / (1.0 + (1.0 + b).sqrt());
            let k2 = kbatt(u);
            y = (1.0 + h1) / 3.0 * (2.0 + (1.0 + b).sqrt() / (1.0 + 2.0 * u * k2 * k2));
            #[allow(clippy::disallowed_methods)] // constant exponent
            {
                xn = (((1.0 - l_) * 0.5).powi(2) + m / (y * y)).sqrt() - (1.0 + l_) * 0.5;
            }
        }

        let converged = (xn - x).abs() < SMALL;
        if !converged {
            return None;
        }

        #[allow(clippy::disallowed_methods)] // constant exponents
        let p = 2.0 * ctx.magr1 * ctx.magr2 * y.powi(2) * (1.0 + x).powi(2) * sin_half.powi(2)
            / (m * s * one_plus_lam.powi(2));
        #[allow(clippy::disallowed_methods)] // constant exponent
        let angular_term = 4.0 * ctx.magr2 / ctx.magr1 * sin_half.powi(2);
        #[allow(clippy::disallowed_methods)] // constant exponent
        let ecc =
            (eps * eps + angular_term * ((l_ - x) / (l_ + x)).powi(2)) / (eps * eps + angular_term);
        let ecc = ecc.sqrt();
        if !p.is_finite() || p <= 0.0 || !ecc.is_finite() {
            return None;
        }
        let vels = hodograph(ctx.r1, ctx.r2, &ctx.plane, p, ecc, ctx.dtsec);
        (all_finite(&vels.0) && all_finite(&vels.1)).then_some(vels)
    }
}

/// Dimensionless geometry for the exact universal time-of-flight recovery solver.
struct UniversalGeometry {
    lam: f64,
    one_minus_lam: f64,
    one_minus_lam_sq: f64,
    sqrt_one_minus_lam_sq: f64,
    nrev: i32,
}

impl UniversalGeometry {
    fn y_of(&self, w: f64) -> f64 {
        let lw = self.lam * w;
        if lw.abs() < 1e150 {
            (self.one_minus_lam_sq + lw * lw).sqrt()
        } else {
            libm::hypot(self.sqrt_one_minus_lam_sq, lw)
        }
    }

    fn y_minus_lam_w(&self, w: f64, y: f64) -> f64 {
        let lw = self.lam * w;
        if lw > 0.0 {
            let denom = y + lw;
            if denom == 0.0 {
                0.0
            } else {
                self.one_minus_lam_sq / denom
            }
        } else {
            y - lw
        }
    }

    fn y_plus_lam_w(&self, w: f64, y: f64) -> f64 {
        let lw = self.lam * w;
        if lw < 0.0 {
            let denom = y - lw;
            if denom == 0.0 {
                0.0
            } else {
                self.one_minus_lam_sq / denom
            }
        } else {
            y + lw
        }
    }

    fn w_minus_lam_y_ell(&self, w: f64, y: f64, z: f64) -> f64 {
        if self.lam * w > 0.0 {
            let denom = w + self.lam * y;
            if denom == 0.0 {
                0.0
            } else {
                (self.one_minus_lam_sq * (w * w - self.lam * self.lam * z)) / denom
            }
        } else {
            w - self.lam * y
        }
    }

    fn lam_y_plus_w_ell(&self, w: f64, y: f64, z: f64) -> f64 {
        if self.lam * w < 0.0 {
            let denom = self.lam * y - w;
            if denom == 0.0 {
                0.0
            } else {
                -(self.one_minus_lam_sq * (w * w - self.lam * self.lam * z)) / denom
            }
        } else {
            self.lam * y + w
        }
    }

    fn one_minus_lam3_w_over_y(&self, w: f64, y: f64) -> f64 {
        if w == 0.0 || y == 0.0 {
            return 1.0;
        }
        let lw = self.lam * w;
        if lw > 0.0 {
            let l2 = self.lam * self.lam;
            (self.one_minus_lam_sq * (1.0 + l2 * (1.0 + l2) * w * w)) / (y * (y + l2 * lw))
        } else {
            1.0 - (self.lam * self.lam * lw) / y
        }
    }

    /// Exact power series for single-revolution normalized time of flight and
    /// `dT/dz` in `z = 1 - w^2` near the parabolic limit (`|z| <= 0.25`, `w > 0`).
    fn tof_series(&self, z: f64) -> (f64, f64) {
        let mut c_k = 1.0;
        let l2 = self.lam * self.lam;
        let mut p_k = 1.0 + self.lam + l2;
        let mut lam_pow = self.lam * l2;
        let mut z_pow = 1.0;
        let mut t_sum = 0.0;
        let mut dt_dz = 0.0;
        for k in 0..64_u32 {
            if k > 0 {
                c_k *= (2 * k - 1) as f64 / (2 * k) as f64;
                if self.lam > 0.0 {
                    p_k = 1.0 + self.lam + l2 * p_k;
                } else {
                    lam_pow *= l2;
                }
            }
            let factor = if self.lam > 0.0 {
                self.one_minus_lam * p_k
            } else {
                1.0 - lam_pow
            };
            let a_k = (2.0 * c_k / (2 * k + 3) as f64) * factor;
            let deriv_term = if k > 0 {
                let dterm = k as f64 * a_k * z_pow;
                dt_dz += dterm;
                z_pow *= z;
                dterm
            } else {
                0.0
            };
            let term = a_k * z_pow;
            t_sum += term;
            if k >= 2
                && term.abs() <= 0.25 * f64::EPSILON * t_sum.abs()
                && deriv_term.abs() <= f64::EPSILON * dt_dz.abs().max(f64::MIN_POSITIVE)
            {
                break;
            }
        }
        (t_sum, dt_dz)
    }

    /// Elliptic normalized time of flight `T(w)` and `dT/dw` for `z = 1 - w^2 > 0`.
    fn tof_and_dt_dw_ell(&self, w: f64, z: f64) -> (f64, f64) {
        if self.nrev == 0 && w > 0.0 && z <= 0.25 {
            let (t, dt_dz) = self.tof_series(z);
            return (t, -2.0 * w * dt_dz);
        }
        let y = self.y_of(w);
        let sz = z.sqrt();
        let psi = libm::atan2(sz * self.y_minus_lam_w(w, y), w * y + self.lam * z);
        let t = ((psi + self.nrev as f64 * PI) / sz - self.w_minus_lam_y_ell(w, y, z)) / z;
        let dt_dw = (3.0 * w * t - 2.0 * self.one_minus_lam3_w_over_y(w, y)) / z;
        (t, dt_dw)
    }

    /// Elliptic `T(w)`, `T'(w)`, and `T''(w)` for locating the multi-revolution minimum.
    fn tof_dt_d2t_ell(&self, w: f64, z: f64) -> (f64, f64, f64) {
        let (t, dt) = self.tof_and_dt_dw_ell(w, z);
        let y = self.y_of(w);
        #[allow(clippy::disallowed_methods)] // constant exponents
        let lam_term = if self.one_minus_lam_sq == 0.0 || y == 0.0 {
            0.0
        } else {
            2.0 * self.one_minus_lam_sq * self.lam.powi(3) / y.powi(3)
        };
        let d2t = (3.0 * t + 5.0 * w * dt + lam_term) / z;
        (t, dt, d2t)
    }

    /// Overflow-free hyperbolic normalized time of flight `T(u)` and `dT/du`
    /// parameterized by `u = sqrt(w^2 - 1) > 0` (`nrev == 0`).
    fn tof_and_dt_du_hyp(&self, u: f64) -> (f64, f64) {
        if u <= 0.5 {
            let (t, dt_dz) = self.tof_series(-(u * u));
            return (t, -2.0 * u * dt_dz);
        }
        let w = libm::hypot(1.0, u);
        let wu = w / u;
        let yu = libm::hypot(self.sqrt_one_minus_lam_sq / u, self.lam * wu);
        let (w_minus_ly_over_u, psi_h) = if self.lam > 0.0 {
            let diff =
                (self.one_minus_lam_sq * (wu * wu + self.lam * self.lam)) / (wu + self.lam * yu);
            let sinh_psi = self.one_minus_lam_sq / (yu + self.lam * wu);
            (diff, libm::asinh(sinh_psi))
        } else {
            let diff = wu - self.lam * yu;
            let arg_base = yu - self.lam * wu;
            let psi = if u > 1e140 {
                LN_2 + 2.0 * libm::log(u) + libm::log(arg_base)
            } else {
                libm::asinh((u * u) * arg_base)
            };
            (diff, psi)
        };
        let t = (w_minus_ly_over_u - (psi_h / u) / u) / u;
        let oml3 = if self.lam > 0.0 {
            let l2 = self.lam * self.lam;
            let inv_u = 1.0 / u;
            (self.one_minus_lam_sq * (inv_u * inv_u + l2 * (1.0 + l2) * wu * wu))
                / (yu * (yu + l2 * self.lam * wu))
        } else {
            1.0 - (self.lam * self.lam * self.lam * wu) / yu
        };
        let dt_du = (-3.0 * t + 2.0 * oml3 / w) / u;
        (t, dt_du)
    }
}

/// Safeguarded Newton-bisection root finder on a monotone bracket `(lo, hi)`.
fn solve_monotone(
    mut lo: f64,
    mut hi: f64,
    eval: impl Fn(f64) -> (f64, f64),
    init: f64,
    decreasing: bool,
) -> Option<f64> {
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return None;
    }
    if lo == hi {
        return Some(lo);
    }
    let mut x = if init > lo && init < hi {
        init
    } else {
        0.5 * (lo + hi)
    };
    for _ in 0..128 {
        let (f, df) = eval(x);
        if f.is_nan() {
            return None;
        }
        if f == 0.0 {
            return Some(x);
        }
        if (f > 0.0) == decreasing {
            lo = x;
        } else {
            hi = x;
        }
        let scale = lo.abs().max(hi.abs()).max(f64::MIN_POSITIVE);
        if hi - lo <= 4.0 * f64::EPSILON * scale {
            return Some(0.5 * (lo + hi));
        }
        if df.is_finite() && df != 0.0 {
            let cand = x - f / df;
            if cand > lo && cand < hi {
                if (cand - x).abs() <= f64::EPSILON * cand.abs().max(f64::MIN_POSITIVE) {
                    return Some(cand);
                }
                x = cand;
                continue;
            }
        }
        let next = if lo > 0.0 && hi > 16.0 * lo {
            lo.sqrt() * hi.sqrt()
        } else if hi < 0.0 && lo < 16.0 * hi {
            -((-lo).sqrt() * (-hi).sqrt())
        } else {
            0.5 * (lo + hi)
        };
        if next <= lo || next >= hi {
            return Some(0.5 * (lo + hi));
        }
        x = next;
    }
    Some(0.5 * (lo + hi))
}

/// Exact universal time-of-flight recovery path taken when endpoints are near
/// parallel or when Vallado's reference iteration hits a numerical defect or
/// fails to converge.
fn solve_recovered(ctx: &TransferContext<'_>) -> Result<([f64; 3], [f64; 3]), LambertError> {
    if !ctx.magrcrossr.is_finite() {
        return Err(LambertError::NonFiniteValue);
    }
    let [dx, dy, dz] = std::array::from_fn(|i| ctx.r2[i] - ctx.r1[i]);
    let chord = libm::hypot(libm::hypot(dx, dy), dz);
    let s = 0.5 * (ctx.magr1 + ctx.magr2 + chord);
    if !chord.is_finite() || chord <= 0.0 || !s.is_finite() || s <= 0.0 {
        return Err(LambertError::NonFiniteValue);
    }

    let acute = ctx.cosdeltanu > 0.0 && !ctx.plane.near_antipodal;
    let sqrt_r1r2 = ctx.magr1.sqrt() * ctx.magr2.sqrt();
    let (lam, one_minus_lam, one_minus_lam_sq, sigma) = if acute {
        let omls = (chord / s).clamp(0.0, 1.0);
        let abs_lam = (1.0 - omls).max(0.0).sqrt();
        let (lam, oml) = match ctx.dm {
            DirectionOfMotion::Short => (abs_lam, omls / (1.0 + abs_lam)),
            DirectionOfMotion::Long => (-abs_lam, 1.0 + abs_lam),
        };
        let sigma = (ctx.magrcrossr / chord) / (sqrt_r1r2 * (0.5 * (1.0 + ctx.cosdeltanu)).sqrt());
        (lam, oml, omls, sigma)
    } else {
        let sin_half = (0.5 * (1.0 - ctx.cosdeltanu)).sqrt();
        let abs_lam = (ctx.magrcrossr / s) / (sqrt_r1r2 * (2.0 * (1.0 - ctx.cosdeltanu)).sqrt());
        let lam = match ctx.dm {
            DirectionOfMotion::Short => abs_lam,
            DirectionOfMotion::Long => -abs_lam,
        };
        let sigma = 2.0 * sqrt_r1r2 * sin_half / chord;
        (lam, 1.0 - lam, (1.0 - lam * lam).max(0.0), sigma)
    };

    let t_target = (ctx.dtsec / s) * (2.0 * VALLADO_MU / s).sqrt();
    if !t_target.is_finite() || t_target <= 0.0 || !sigma.is_finite() {
        return Err(LambertError::NonFiniteValue);
    }

    let geom = UniversalGeometry {
        lam,
        one_minus_lam,
        one_minus_lam_sq,
        sqrt_one_minus_lam_sq: one_minus_lam_sq.sqrt(),
        nrev: ctx.nrev,
    };

    let solve_left_tail = || -> Result<(f64, f64), LambertError> {
        let d_hi = 0.5;
        let d_asymp = 0.5 * libm::pow((geom.nrev as f64 + 1.0) * PI / t_target, 2.0 / 3.0);
        let mut d_lo = d_asymp.min(0.25);
        if !d_lo.is_finite() || d_lo <= 0.0 {
            d_lo = f64::MIN_POSITIVE;
        }
        for _ in 0..1024 {
            let t = geom.tof_and_dt_dw_ell(d_lo - 1.0, d_lo * (2.0 - d_lo)).0;
            if t.is_nan() {
                return Err(LambertError::NonFiniteValue);
            }
            if !t.is_finite() || t >= t_target || d_lo <= f64::MIN_POSITIVE {
                break;
            }
            d_lo *= 0.25;
        }
        let d_init = d_asymp.min(0.5 * (d_lo + d_hi));
        let d = solve_monotone(
            d_lo,
            d_hi,
            |d| {
                let (t, dt_dw) = geom.tof_and_dt_dw_ell(d - 1.0, d * (2.0 - d));
                (t - t_target, dt_dw)
            },
            d_init,
            true,
        )
        .ok_or(LambertError::NoConvergence)?;
        Ok((d - 1.0, d * (2.0 - d)))
    };

    let solve_mid =
        |lo: f64, hi: f64, init: f64, decreasing: bool| -> Result<(f64, f64), LambertError> {
            let w = solve_monotone(
                lo,
                hi,
                |w| {
                    let (t, dt_dw) = geom.tof_and_dt_dw_ell(w, 1.0 - w * w);
                    (t - t_target, dt_dw)
                },
                init,
                decreasing,
            )
            .ok_or(LambertError::NoConvergence)?;
            Ok((w, 1.0 - w * w))
        };

    let t_mhalf = geom.tof_and_dt_dw_ell(-0.5, 0.75).0;
    let t_zero = geom.tof_and_dt_dw_ell(0.0, 1.0).0;
    let t_phalf = geom.tof_and_dt_dw_ell(0.5, 0.75).0;

    let mut hyperbolic_u: Option<f64> = None;
    let (w, z) = if ctx.nrev == 0 {
        #[allow(clippy::disallowed_methods)] // constant exponent
        let t_par = (2.0 / 3.0)
            * if lam > 0.0 {
                one_minus_lam * (1.0 + lam + lam * lam)
            } else {
                1.0 - lam.powi(3)
            };
        if t_target > t_mhalf {
            solve_left_tail()?
        } else if t_target == t_mhalf {
            (-0.5, 0.75)
        } else if t_target > t_zero {
            let init = (-0.5 * (t_target - t_zero)).clamp(-0.49, -f64::MIN_POSITIVE);
            solve_mid(-0.5, 0.0, init, true)?
        } else if t_target == t_zero {
            (0.0, 1.0)
        } else if t_target > t_phalf {
            let init = if lam > 0.0 {
                (0.5 * one_minus_lam_sq / t_target).clamp(f64::MIN_POSITIVE, 0.49)
            } else {
                (0.5 * (t_zero - t_target) / (t_zero - t_phalf)).clamp(f64::MIN_POSITIVE, 0.49)
            };
            solve_mid(0.0, 0.5, init, true)?
        } else if t_target == t_phalf {
            (0.5, 0.75)
        } else if t_target > t_par {
            // Parameterize w in (0.5, 1) by d = 1 - w in (0, 0.5); T(d) increases with d.
            let init = (0.5 * (t_target - t_par) / (t_phalf - t_par).max(f64::MIN_POSITIVE))
                .clamp(f64::MIN_POSITIVE, 0.49);
            let d = solve_monotone(
                0.0,
                0.5,
                |d| {
                    let (t, dt_dw) = geom.tof_and_dt_dw_ell(1.0 - d, d * (2.0 - d));
                    (t - t_target, -dt_dw)
                },
                init,
                false,
            )
            .ok_or(LambertError::NoConvergence)?;
            (1.0 - d, d * (2.0 - d))
        } else if t_target == t_par {
            (1.0, 0.0)
        } else {
            let scale = if lam > 0.0 {
                one_minus_lam_sq
            } else {
                1.0 + lam * lam
            };
            let u_est = (scale / t_target).max(1e-12);
            if !u_est.is_finite() {
                return Err(LambertError::NonFiniteValue);
            }
            let mut u_lo = 0.0;
            let mut u_hi = u_est;
            for _ in 0..1024 {
                let t = geom.tof_and_dt_du_hyp(u_hi).0;
                if !t.is_finite() {
                    return Err(LambertError::NonFiniteValue);
                }
                if t <= t_target {
                    break;
                }
                u_lo = u_hi;
                u_hi *= 2.0;
                if !u_hi.is_finite() {
                    return Err(LambertError::NonFiniteValue);
                }
            }
            let u = solve_monotone(
                u_lo,
                u_hi,
                |u| {
                    let (t, dt_du) = geom.tof_and_dt_du_hyp(u);
                    (t - t_target, dt_du)
                },
                u_est,
                true,
            )
            .ok_or(LambertError::NoConvergence)?;
            hyperbolic_u = Some(u);
            (libm::hypot(1.0, u), -(u * u))
        }
    } else {
        // Multi-revolution T(w) is strictly convex on (-1, 1) with T'(0) = -2 < 0
        // and T'(0.5) > 0, so the unique minimum always lies in (0, 0.5).
        let w0 = if lam > 0.9 {
            libm::cbrt(one_minus_lam_sq / (3.0 * t_zero)).min(0.49)
        } else {
            (2.0 / (3.0 * t_zero)).min(0.49)
        };
        let w_min = solve_monotone(
            0.0,
            0.5,
            |w| {
                let (_, dt, d2t) = geom.tof_dt_d2t_ell(w, 1.0 - w * w);
                (dt, d2t)
            },
            w0,
            false,
        )
        .ok_or(LambertError::NoConvergence)?;
        let t_min = geom.tof_and_dt_dw_ell(w_min, 1.0 - w_min * w_min).0;
        if !t_min.is_finite() {
            return Err(LambertError::NonFiniteValue);
        }
        if t_target < t_min {
            return Err(LambertError::NoConvergence);
        }
        if t_target == t_min {
            (w_min, 1.0 - w_min * w_min)
        } else if ctx.de == DirectionOfEnergy::Low {
            if t_target > t_mhalf {
                solve_left_tail()?
            } else if t_target == t_mhalf {
                (-0.5, 0.75)
            } else if t_target > t_zero {
                let init = (-0.25 * (t_target - t_zero)).clamp(-0.49, -f64::MIN_POSITIVE);
                solve_mid(-0.5, 0.0, init, true)?
            } else if t_target == t_zero {
                (0.0, 1.0)
            } else {
                solve_mid(0.0, w_min, 0.5 * w_min, true)?
            }
        } else if t_target < t_phalf {
            let init = if lam > 0.9 {
                let ratio = (ctx.nrev as f64 * PI / t_target).clamp(0.0, 1.0);
                (1.0 - libm::pow(ratio, 2.0 / 3.0))
                    .max(0.0)
                    .sqrt()
                    .clamp(w_min, 0.5)
            } else {
                0.5 * (w_min + 0.5)
            };
            solve_mid(w_min, 0.5, init, false)?
        } else if t_target == t_phalf {
            (0.5, 0.75)
        } else {
            // High-energy right tail: w in (0.5, 1), parameterized by d = 1 - w in (0, 0.5).
            let d_hi = 0.5;
            let d_asymp = 0.5 * libm::pow(ctx.nrev as f64 * PI / t_target, 2.0 / 3.0);
            let mut d_lo = d_asymp.min(0.25);
            if !d_lo.is_finite() || d_lo <= 0.0 {
                d_lo = f64::MIN_POSITIVE;
            }
            for _ in 0..1024 {
                let t = geom.tof_and_dt_dw_ell(1.0 - d_lo, d_lo * (2.0 - d_lo)).0;
                if t.is_nan() {
                    return Err(LambertError::NonFiniteValue);
                }
                if !t.is_finite() || t >= t_target || d_lo <= f64::MIN_POSITIVE {
                    break;
                }
                d_lo *= 0.25;
            }
            let d_init = d_asymp.min(0.5 * (d_lo + d_hi));
            let d = solve_monotone(
                d_lo,
                d_hi,
                |d| {
                    let (t, dt_dw) = geom.tof_and_dt_dw_ell(1.0 - d, d * (2.0 - d));
                    (t - t_target, -dt_dw)
                },
                d_init,
                true,
            )
            .ok_or(LambertError::NoConvergence)?;
            (1.0 - d, d * (2.0 - d))
        }
    };

    // Reconstruct radial and tangential velocities directly from (w, y) without
    // subtracting near-equal squared speeds.
    let y = geom.y_of(w);
    let gamma = (0.5 * VALLADO_MU).sqrt() * s.sqrt();
    let scaled_diff = std::array::from_fn(|i| (ctx.r1[i] - ctx.r2[i]) / s);
    let scaled_sum = std::array::from_fn(|i| (ctx.r1[i] + ctx.r2[i]) / s);
    let r1_minus_r2 = dot(&scaled_diff, &scaled_sum) / ((ctx.magr1 + ctx.magr2) / s) * s;
    let rho = (r1_minus_r2 / chord).clamp(-1.0, 1.0);

    let (u1, u2) = if rho.abs() > 0.5 {
        let (one_plus_rho, one_minus_rho) = if rho >= 0.0 {
            let opr = 1.0 + rho;
            (opr, (sigma * sigma) / opr)
        } else {
            let omr = 1.0 - rho;
            ((sigma * sigma) / omr, omr)
        };
        let ly = lam * y;
        (
            one_minus_rho * ly - one_plus_rho * w,
            one_minus_rho * w - one_plus_rho * ly,
        )
    } else {
        let (lam_y_minus_w, ly_plus_w) = match hyperbolic_u {
            Some(u) if u > 0.5 => {
                let wu = w / u;
                let yu = libm::hypot(geom.sqrt_one_minus_lam_sq / u, lam * wu);
                if lam > 0.0 {
                    let w_minus_ly =
                        u * (one_minus_lam_sq * (wu * wu + lam * lam)) / (wu + lam * yu);
                    (-w_minus_ly, lam * y + w)
                } else {
                    let ly_plus_w =
                        u * (one_minus_lam_sq * (wu * wu + lam * lam)) / (wu - lam * yu);
                    (lam * y - w, ly_plus_w)
                }
            }
            _ => (
                -geom.w_minus_lam_y_ell(w, y, z),
                geom.lam_y_plus_w_ell(w, y, z),
            ),
        };
        (
            lam_y_minus_w - rho * ly_plus_w,
            -lam_y_minus_w - rho * ly_plus_w,
        )
    };

    let y_plus_lw = geom.y_plus_lam_w(w, y);
    let vr1 = (gamma / ctx.magr1) * u1;
    let vr2 = (gamma / ctx.magr2) * u2;
    let vt1 = (gamma / ctx.magr1) * (sigma * y_plus_lw);
    let vt2 = (gamma / ctx.magr2) * (sigma * y_plus_lw);

    let ir1 = ctx.r1.map(|c| c / ctx.magr1);
    let ir2 = ctx.r2.map(|c| c / ctx.magr2);
    let it1 = cross(&ctx.recovery_normal, &ir1);
    let it2 = cross(&ctx.recovery_normal, &ir2);
    let v1t = std::array::from_fn(|i| vr1 * ir1[i] + vt1 * it1[i]);
    let v2t = std::array::from_fn(|i| vr2 * ir2[i] + vt2 * it2[i]);

    finite_or_err((v1t, v2t))
}

/// Pass the transfer velocities through only if every component is finite,
/// otherwise report a non-finite result as a typed error.
fn finite_or_err(vels: ([f64; 3], [f64; 3])) -> Result<([f64; 3], [f64; 3]), LambertError> {
    let (v1t, v2t) = vels;
    if all_finite(&v1t) && all_finite(&v2t) {
        Ok((v1t, v2t))
    } else {
        Err(LambertError::NonFiniteValue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Vallado reference: RE = 6378.1363 km, values via the valladopy suite.
    const RE: f64 = 6378.1363;
    const DTSEC: f64 = 92854.234;
    const NREV: i32 = 1;

    fn inputs() -> ([f64; 3], [f64; 3], [f64; 3]) {
        let r1 = [2.5 * RE, 0.0, 0.0];
        let r2 = [1.9151111 * RE, 1.6069690 * RE, 0.0];
        let v1 = [0.0, 4.999792554221911, 0.0];
        (r1, r2, v1)
    }

    #[test]
    fn battin_rejects_zero_position() {
        let (_, r2, v1) = inputs();
        let r1 = [0.0, 0.0, 0.0];
        let err = battin(
            &r1,
            &r2,
            &v1,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            NREV,
            DTSEC,
        )
        .unwrap_err();
        assert_eq!(err, LambertError::ZeroVector);
    }

    #[test]
    fn battin_rejects_nonpositive_dtsec() {
        let (r1, r2, v1) = inputs();
        for bad in [0.0, -1.0] {
            let err = battin(
                &r1,
                &r2,
                &v1,
                DirectionOfMotion::Short,
                DirectionOfEnergy::Low,
                NREV,
                bad,
            )
            .unwrap_err();
            assert_eq!(err, LambertError::NonPositiveTimeOfFlight);
        }
    }

    #[test]
    fn battin_rejects_overflowing_magnitude() {
        // Finite but astronomically large inputs whose magnitudes/cross products
        // overflow to infinity must not collapse into a fabricated finite Ok.
        let r1 = [1e160, 0.0, 0.0];
        let r2 = [0.0, 1e160, 0.0];
        let v1 = [0.0, 5.0, 0.0];
        let err = battin(
            &r1,
            &r2,
            &v1,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            NREV,
            DTSEC,
        )
        .unwrap_err();
        assert_eq!(err, LambertError::NonFiniteValue);
    }

    #[test]
    fn battin_rejects_collinear_endpoints() {
        // r2 parallel to r1 (zero-degree transfer): transfer plane undefined.
        let r1 = [2.5 * RE, 0.0, 0.0];
        let r2 = [5.0 * RE, 0.0, 0.0];
        let v1 = [0.0, 4.999792554221911, 0.0];
        let err = battin(
            &r1,
            &r2,
            &v1,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            NREV,
            DTSEC,
        )
        .unwrap_err();
        assert_eq!(err, LambertError::DegenerateGeometry);
    }

    #[test]
    fn battin_rejects_negative_revolution_count() {
        assert_eq!(
            battin(
                &[7000.0, 0.0, 0.0],
                &[0.0, 8000.0, 0.0],
                &[0.0, 7.5, 0.0],
                DirectionOfMotion::Short,
                DirectionOfEnergy::Low,
                -1,
                3000.0,
            ),
            Err(LambertError::DegenerateGeometry)
        );
    }

    #[test]
    fn battin_uses_endpoint_plane_below_the_sine_cutoff() {
        let r1 = [7000.0, 0.0, 0.0];
        let v1 = [0.0, 7.5, 0.0];
        // Near-parallel acute cases (x > 0) take the universal recovery path;
        // checked against 60-digit Kepler-verified mpmath Lagrange velocities
        // with a 1e-11 km/s bound over binary64 evaluation of T and w.
        let near_parallel_cases = [
            (
                7000.0,
                DirectionOfMotion::Short,
                [6.5062042254660835, 0.0, 2.1880238554226485e-10],
                [-6.5062042254660835, 0.0, -1.065078257310393e-10],
            ),
            (
                7000.0,
                DirectionOfMotion::Long,
                [-2.834409166516494e-10, 0.0, -5.0224682525519855],
                [2.834409166516494e-10, 0.0, -5.0224682525519855],
            ),
            (
                8000.0,
                DirectionOfMotion::Short,
                [6.638372650175988, 0.0, 2.0588415912775936e-10],
                [-5.461891740874505, 0.0, -5.880912442647018e-11],
            ),
            (
                8000.0,
                DirectionOfMotion::Long,
                [-5.409096485135649, 0.0, -1.624874247683974e-9],
                [-3.8758992159156316, 0.0, -1.5913355574197861e-9],
            ),
        ];
        for (x, motion, expected_v1, expected_v2) in near_parallel_cases {
            let r2 = [x, 0.0, 3.5e-7];
            let (first, last) =
                battin(&r1, &r2, &v1, motion, DirectionOfEnergy::Low, 0, 3000.0).unwrap();
            assert_eq!(first[1], 0.0);
            assert_eq!(last[1], 0.0);
            let sign = if motion == DirectionOfMotion::Short {
                1.0
            } else {
                -1.0
            };
            assert!(first[2] * sign > 0.0);
            for i in 0..3 {
                assert!(
                    (first[i] - expected_v1[i]).abs() < 1e-11,
                    "{motion:?} x={x} v1[{i}]: {} vs {}",
                    first[i],
                    expected_v1[i]
                );
                assert!(
                    (last[i] - expected_v2[i]).abs() < 1e-11,
                    "{motion:?} x={x} v2[{i}]: {} vs {}",
                    last[i],
                    expected_v2[i]
                );
            }
        }

        // Near-antipodal endpoint plane preservation (x = -7000 km).
        let r2 = [-7000.0, 0.0, 3.5e-7];
        for (motion, sign) in [
            (DirectionOfMotion::Short, 1.0),
            (DirectionOfMotion::Long, -1.0),
        ] {
            let (first, last) =
                battin(&r1, &r2, &v1, motion, DirectionOfEnergy::Low, 0, 3000.0).unwrap();
            assert_eq!(first[1], 0.0);
            assert_eq!(last[1], 0.0);
            assert!(first[2] * sign > 0.0);
        }
    }

    #[test]
    fn battin_selects_radial_direction_for_near_antipodal_transfers() {
        let r1 = [7000.0, 0.0, 0.0];
        let v1 = [0.0, 7.5, 0.0];
        // At z = 1e-11, sin(dnu) ~ 1.4e-15 is below the common hodograph
        // cancellation floor, so radial direction must follow the half-period
        // branch while preserving the endpoint transfer plane.
        for x in [-7000.0, -8000.0] {
            for (dtsec, expected_radial_sign) in [(2000.0, -1.0), (5000.0, 1.0)] {
                for (motion, z_sign) in [
                    (DirectionOfMotion::Short, 1.0),
                    (DirectionOfMotion::Long, -1.0),
                ] {
                    let (v1_near, v2_near) = battin(
                        &r1,
                        &[x, 0.0, 1e-11],
                        &v1,
                        motion,
                        DirectionOfEnergy::Low,
                        0,
                        dtsec,
                    )
                    .unwrap();
                    let (v1_ref, _) = battin(
                        &r1,
                        &[x, 0.0, 1e-6],
                        &v1,
                        motion,
                        DirectionOfEnergy::Low,
                        0,
                        dtsec,
                    )
                    .unwrap();
                    assert_eq!(v1_near[1], 0.0);
                    assert_eq!(v2_near[1], 0.0);
                    assert!(v1_near[2] * z_sign > 0.0);
                    assert!(
                        v1_near[0] * expected_radial_sign > 0.0,
                        "{motion:?} x={x} dt={dtsec}: v1={v1_near:?}"
                    );
                    // Matches the neighboring above-cutoff transfer to the
                    // angular perturbation scale.
                    assert!(
                        (v1_near[0] - v1_ref[0]).abs() < 1e-6,
                        "{motion:?} x={x} dt={dtsec}: {} vs {}",
                        v1_near[0],
                        v1_ref[0]
                    );
                }
            }
        }
    }

    #[test]
    fn battin_rejects_bad_180_transfer() {
        // 180-degree transfer (r2 anti-parallel to r1) with v1 collinear to r1,
        // so the plane cannot be fixed from v1 either.
        let r1 = [2.5 * RE, 0.0, 0.0];
        let r2 = [-5.0 * RE, 0.0, 0.0];
        let v1 = [3.0, 0.0, 0.0];
        let err = battin(
            &r1,
            &r2,
            &v1,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            NREV,
            DTSEC,
        )
        .unwrap_err();
        assert_eq!(err, LambertError::DegenerateGeometry);
    }

    #[test]
    fn battin_rejects_nonfinite_input() {
        let (_, r2, v1) = inputs();
        let r1 = [f64::NAN, 0.0, 0.0];
        let err = battin(
            &r1,
            &r2,
            &v1,
            DirectionOfMotion::Short,
            DirectionOfEnergy::Low,
            NREV,
            DTSEC,
        )
        .unwrap_err();
        assert_eq!(err, LambertError::NonFiniteValue);
    }

    #[test]
    fn battin_high_energy_reports_nonconvergence() {
        // A very short time of flight on the high-energy multi-rev branch does
        // not converge within the iteration cap; surface it instead of
        // returning the last iterate.
        let (r1, r2, v1) = inputs();
        let err = battin(
            &r1,
            &r2,
            &v1,
            DirectionOfMotion::Short,
            DirectionOfEnergy::High,
            5,
            1.0,
        )
        .unwrap_err();
        assert_eq!(err, LambertError::NoConvergence);
    }

    #[test]
    fn battin_solves_when_initial_guess_matches_sentinel() {
        let r1 = [7000.0, 0.0, 0.0];
        let v1 = [0.0, 7.5, 0.0];
        // nrev = 0: l_ == 10.0; nrev = 1: 1 + 4 * l_ == 10.0. Both collide with
        // Vallado's initial sentinel x = 10.0 and return NaN there.
        let theta_zero =
            TWOPI - (PI + 4.0 * libm::atan((10.0_f64.sqrt() - 1.0) / (10.0_f64.sqrt() + 1.0)));
        let r2_zero = [
            7000.0 * libm::cos(theta_zero),
            7000.0 * libm::sin(theta_zero),
            0.0,
        ];
        let r2_zero_pert = [
            7000.0 * libm::cos(theta_zero + 1e-6),
            7000.0 * libm::sin(theta_zero + 1e-6),
            0.0,
        ];
        let (v1_zero, v2_zero) = battin(
            &r1,
            &r2_zero,
            &v1,
            DirectionOfMotion::Long,
            DirectionOfEnergy::Low,
            0,
            4000.0,
        )
        .unwrap();
        let (v1_pert, v2_pert) = battin(
            &r1,
            &r2_zero_pert,
            &v1,
            DirectionOfMotion::Long,
            DirectionOfEnergy::Low,
            0,
            4000.0,
        )
        .unwrap();
        // Smoothness bound across a 1e-6 rad endpoint perturbation at ~7.2 km/s:
        // |dv| = O(|v| * dtheta) < 1e-4 km/s.
        for i in 0..3 {
            assert!((v1_zero[i] - v1_pert[i]).abs() < 1e-4);
            assert!((v2_zero[i] - v2_pert[i]).abs() < 1e-4);
        }

        // Exact 50-digit mpmath Lagrange solution for nrev = 1 (which uses the
        // closed-form atan branch without seebatt truncation).
        let theta_one = TWOPI - (PI + 4.0 * libm::atan(0.2));
        let r2_one = [
            7000.0 * libm::cos(theta_one),
            7000.0 * libm::sin(theta_one),
            0.0,
        ];
        let (v1_one, v2_one) = battin(
            &r1,
            &r2_one,
            &v1,
            DirectionOfMotion::Long,
            DirectionOfEnergy::Low,
            1,
            20000.0,
        )
        .unwrap();
        let expected_v1 = [2.98507278724067, -8.193525891536323, 0.0];
        let expected_v2 = [7.919803364887566, 3.649827494816224, 0.0];
        // Bound: SMALL iteration tolerance scaled by transfer speed (~10 km/s).
        for i in 0..3 {
            assert!(
                (v1_one[i] - expected_v1[i]).abs() < 1e-9,
                "v1[{i}]: {} vs {}",
                v1_one[i],
                expected_v1[i]
            );
            assert!(
                (v2_one[i] - expected_v2[i]).abs() < 1e-9,
                "v2[{i}]: {} vs {}",
                v2_one[i],
                expected_v2[i]
            );
        }
    }

    #[test]
    fn battin_high_energy_near_parallel_matches_elliptic_limit() {
        let r1 = [7000.0, 0.0, 0.0];
        let v1 = [0.0, 7.5, 0.0];
        // Exact 60-digit mpmath Lagrange velocities for nrev = 1, dtsec = 15000 s.
        // Direct radial/tangential reconstruction from (w, y) avoids subtracting
        // near-equal squared speeds, keeping all components within 1e-11 km/s
        // (conservative bound over O(eps * |v| * |dw/dT|)).
        let cases = [
            (
                3.5e-7,
                DirectionOfMotion::Short,
                [1.5572892762485412e-10, 0.0, 9.141352393991202],
                [-1.5572892762485412e-10, 0.0, 9.141352393991202],
            ),
            (
                3.5e-7,
                DirectionOfMotion::Long,
                [-9.066202475237748, 0.0, -1.5701976756478865e-10],
                [9.066202475237748, 0.0, 2.962903561970987e-10],
            ),
            (
                1e-11,
                DirectionOfMotion::Short,
                [4.449397932137316e-15, 0.0, 9.141352393994024],
                [-4.449397932137316e-15, 0.0, 9.141352393994024],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                [-9.066202475237748, 0.0, -4.486279073279676e-15],
                [9.066202475237748, 0.0, 8.465438748488535e-15],
            ),
            (
                1e-5,
                DirectionOfMotion::Short,
                [4.449397932176563e-9, 0.0, 9.14135239391339],
                [-4.449397932176563e-9, 0.0, 9.14135239391339],
            ),
            (
                1e-5,
                DirectionOfMotion::Long,
                [-9.066202475237748, 0.0, -4.486279073279677e-9],
                [9.066202475237748, 0.0, 8.465438748488536e-9],
            ),
            (
                1e-4,
                DirectionOfMotion::Short,
                [4.449397932529787e-8, 0.0, 9.141352393187685],
                [-4.449397932529787e-8, 0.0, 9.141352393187685],
            ),
            (
                1e-4,
                DirectionOfMotion::Long,
                [-9.066202475237747, 0.0, -4.486279073279677e-8],
                [9.066202475237747, 0.0, 8.465438748488533e-8],
            ),
        ];
        for (z, motion, expected_v1, expected_v2) in cases {
            let r2 = [7000.0, 0.0, z];
            let (first, last) =
                battin(&r1, &r2, &v1, motion, DirectionOfEnergy::High, 1, 15000.0).unwrap();
            assert_eq!(first[1], 0.0);
            assert_eq!(last[1], 0.0);
            for i in 0..3 {
                assert!(
                    (first[i] - expected_v1[i]).abs() < 1e-11,
                    "{motion:?} z={z} v1[{i}]: {} vs {}",
                    first[i],
                    expected_v1[i]
                );
                assert!(
                    (last[i] - expected_v2[i]).abs() < 1e-11,
                    "{motion:?} z={z} v2[{i}]: {} vs {}",
                    last[i],
                    expected_v2[i]
                );
            }
        }
    }

    #[test]
    fn battin_near_parallel_long_way_converges_across_ulp_limit_cycles() {
        let r1 = [7000.0, 0.0, 0.0];
        let v1 = [0.0, 7.5, 0.0];
        #[allow(clippy::disallowed_methods)] // literal exponent
        let period = TWOPI * (7000.0_f64.powi(3) / VALLADO_MU).sqrt();

        // Near-parallel Long cases whose Battin iterate scale reaches 1e20..1e31
        // where 1 ULP exceeds SMALL. Checked against 60-digit Kepler-verified
        // mpmath Lagrange velocities; bound 1e-11 km/s covers binary64
        // truncation of T and w scaled by |dv/dT| at ~7.5 km/s.
        let nrev0_cases = [
            (
                6e-7,
                3000.0,
                [-4.85898714250525e-10, 0.0, -5.0224682526496185],
                [4.85898714250525e-10, 0.0, -5.0224682526496185],
            ),
            (
                3.5e-7,
                period + 1e-9,
                [-1.886513321811847e-10, 0.0, -7.546053287288284],
                [1.886513321811847e-10, 0.0, -7.546053287288284],
            ),
            (
                3.5e-7,
                period + 1e-7,
                [-1.8865133218011657e-10, 0.0, -7.546053287331008],
                [1.8865133218011657e-10, 0.0, -7.546053287331008],
            ),
            (
                1e-11,
                3000.0,
                [-8.098311904553229e-15, 0.0, -5.022468252415305],
                [8.098311904553229e-15, 0.0, -5.022468252415305],
            ),
        ];
        for (z, dtsec, expected_v1, expected_v2) in nrev0_cases {
            let r2 = [7000.0, 0.0, z];
            let (first, last) = battin(
                &r1,
                &r2,
                &v1,
                DirectionOfMotion::Long,
                DirectionOfEnergy::Low,
                0,
                dtsec,
            )
            .unwrap();
            assert_eq!(first[1], 0.0);
            assert_eq!(last[1], 0.0);
            for i in 0..3 {
                assert!(
                    (first[i] - expected_v1[i]).abs() < 1e-11,
                    "z={z} dt={dtsec} v1[{i}]: {} vs {}",
                    first[i],
                    expected_v1[i]
                );
                assert!(
                    (last[i] - expected_v2[i]).abs() < 1e-11,
                    "z={z} dt={dtsec} v2[{i}]: {} vs {}",
                    last[i],
                    expected_v2[i]
                );
            }
        }

        // Exact 60-digit mpmath check for nrev = 1 Long Low at z = 6e-7 and 1e-11.
        for (z, expected_vz) in [(6e-7, -8.108849036933881), (1e-11, -8.10884903692412)] {
            let r2 = [7000.0, 0.0, z];
            let (first, last) = battin(
                &r1,
                &r2,
                &v1,
                DirectionOfMotion::Long,
                DirectionOfEnergy::Low,
                1,
                15000.0,
            )
            .unwrap();
            assert_eq!(first[1], 0.0);
            assert_eq!(last[1], 0.0);
            assert!((first[2] - expected_vz).abs() < 1e-11);
            assert!((last[2] - expected_vz).abs() < 1e-11);
        }
    }

    #[test]
    fn battin_small_angle_long_way_recovers_above_sine_cutoff() {
        let r1 = [7000.0, 0.0, 0.0];
        let v1 = [0.0, 7.5, 0.0];

        // Span from just above SMALL (sin ~ 1.4e-10) past the 1 + lam == 0 band
        // (z <= 6e-5) and the adjacent unscaled-convergence band (z = 1e-4, 1.0).
        // Checked against 60-digit Kepler-verified mpmath Lagrange velocities
        // with a 1e-11 km/s bound over binary64 evaluation of T and w.
        let nrev0_cases = [
            (
                1e-6,
                [-8.098311903923538e-10, 0.0, -5.02246825280583],
                [8.098311903923538e-10, 0.0, -5.02246825280583],
            ),
            (
                5e-6,
                [-4.049155950702376e-9, 0.0, -5.022468254367949],
                [4.049155950702376e-9, 0.0, -5.022468254367949],
            ),
            (
                1e-5,
                [-8.09831189825627e-9, 0.0, -5.022468256320597],
                [8.09831189825627e-9, 0.0, -5.022468256320597],
            ),
            (
                5e-5,
                [-4.0491559365342044e-8, 0.0, -5.022468271941783],
                [4.0491559365342044e-8, 0.0, -5.022468271941783],
            ),
            (
                1e-4,
                [-8.098311841583583e-8, 0.0, -5.022468291468265],
                [8.098311841583581e-8, 0.0, -5.022468291468264],
            ),
            (
                1.0,
                [-0.0008097682429091243, 0.0, -5.022858649671958],
                [0.0008097682346461832, 0.0, -5.022858533990782],
            ),
        ];
        for (z, expected_v1, expected_v2) in nrev0_cases {
            let r2 = [7000.0, 0.0, z];
            let (first, last) = battin(
                &r1,
                &r2,
                &v1,
                DirectionOfMotion::Long,
                DirectionOfEnergy::Low,
                0,
                3000.0,
            )
            .unwrap();
            assert_eq!(first[1], 0.0);
            assert_eq!(last[1], 0.0);
            for i in 0..3 {
                assert!(
                    (first[i] - expected_v1[i]).abs() < 1e-11,
                    "z={z} v1[{i}]: {} vs {}",
                    first[i],
                    expected_v1[i]
                );
                assert!(
                    (last[i] - expected_v2[i]).abs() < 1e-11,
                    "z={z} v2[{i}]: {} vs {}",
                    last[i],
                    expected_v2[i]
                );
            }
        }

        // Exact 60-digit mpmath check for nrev = 1 Long Low across the
        // 1 + lam == 0 band (z <= 5e-5) and the adjacent non-converging point
        // (z = 1.5e-4) where Vallado's reference path returns NaN.
        for (z, expected_vz) in [
            (1e-6, -8.108849036940387),
            (5e-6, -8.108849037005455),
            (1e-5, -8.10884903708679),
            (5e-5, -8.10884903773747),
            (1.5e-4, -8.108849039364165),
        ] {
            let r2 = [7000.0, 0.0, z];
            let (first, last) = battin(
                &r1,
                &r2,
                &v1,
                DirectionOfMotion::Long,
                DirectionOfEnergy::Low,
                1,
                15000.0,
            )
            .unwrap();
            assert!(
                (first[2] - expected_vz).abs() < 1e-11,
                "z={z} v1[2]: {} vs {expected_vz}",
                first[2]
            );
            assert!(
                (last[2] - expected_vz).abs() < 1e-11,
                "z={z} v2[2]: {} vs {expected_vz}",
                last[2]
            );
        }
    }

    #[test]
    fn battin_near_parallel_long_way_recovers_hyperbolic_transfer() {
        let r1 = [7000.0, 0.0, 0.0];
        let r2 = [7000.0, 0.0, 3.5e-7];
        let v1 = [0.0, 7.5, 0.0];
        // For dtsec = 10 s (well below the ~874.6 s parabolic time of flight),
        // exact 60-digit Kepler-verified mpmath gives |v| = 1399.628 km/s
        // radially inward/outward. Using the exact universal equation removes
        // seebatt's ~1.3e-4 continued-fraction truncation near eta = -0.985,
        // bringing all components within 1e-11 relative of the exact velocity.
        let (first, last) = battin(
            &r1,
            &r2,
            &v1,
            DirectionOfMotion::Long,
            DirectionOfEnergy::Low,
            0,
            10.0,
        )
        .unwrap();
        let expected_v1: [f64; 3] = [-1399.6280526712155, 0.0, -1.0171080828511745e-12];
        let expected_v2: [f64; 3] = [1399.6280526712155, 0.0, 6.998038552547792e-8];
        let bound = 1e-11 * expected_v1[0].abs();
        assert_eq!(first[1], 0.0);
        assert_eq!(last[1], 0.0);
        for i in 0..3 {
            assert!(
                (first[i] - expected_v1[i]).abs() < bound,
                "v1[{i}]: {} vs {}",
                first[i],
                expected_v1[i]
            );
            assert!(
                (last[i] - expected_v2[i]).abs() < bound,
                "v2[{i}]: {} vs {}",
                last[i],
                expected_v2[i]
            );
        }
    }

    #[test]
    fn battin_single_rev_recovery_matches_exact_lagrange() {
        let r1 = [7000.0, 0.0, 0.0];
        let r2 = [7000.0, 0.0, 3.5e-7];
        let v1 = [0.0, 7.5, 0.0];
        // Above T_me (~2060.69 s), seebatt's duplicated 9/7 term and 20-term
        // truncation shifted T_me by ~10 s (causing NoConvergence at 2065 and
        // 2070 s) and introduced 0.35%..17.5% velocity errors from 2080 to
        // 20000 s. Checked against 60-digit Kepler-verified mpmath; bound
        // 1e-10 km/s covers binary64 conditioning near T_me where |dv/dT|
        // rises to O(10 / sqrt(T - T_me)).
        let cases = [
            (
                2065.0,
                [-3.5762512082637696e-9, 0.0, -0.39806292188525305],
                [3.5762512082637696e-9, 0.0, -0.39806292188525305],
            ),
            (
                2070.0,
                [-2.4354559447710954e-9, 0.0, -0.5845201217511418],
                [2.4354559447710954e-9, 0.0, -0.5845201217511418],
            ),
            (
                2080.0,
                [-1.6943940451266245e-9, 0.0, -0.8401664355771252],
                [1.6943940451266245e-9, 0.0, -0.8401664355771252],
            ),
            (
                2100.0,
                [-1.1922755209476475e-9, 0.0, -1.1939966730388416],
                [1.1922755209476475e-9, 0.0, -1.1939966730388416],
            ),
            (
                3000.0,
                [-2.834409166516494e-10, 0.0, -5.0224682525519855],
                [2.834409166516494e-10, 0.0, -5.0224682525519855],
            ),
            (
                20000.0,
                [-1.5102067744709932e-10, 0.0, -9.426344984154921],
                [1.5102067744709932e-10, 0.0, -9.426344984154921],
            ),
        ];
        for (dtsec, expected_v1, expected_v2) in cases {
            let (first, last) = battin(
                &r1,
                &r2,
                &v1,
                DirectionOfMotion::Long,
                DirectionOfEnergy::Low,
                0,
                dtsec,
            )
            .unwrap();
            assert_eq!(first[1], 0.0);
            assert_eq!(last[1], 0.0);
            for i in 0..3 {
                assert!(
                    (first[i] - expected_v1[i]).abs() < 1e-10,
                    "dt={dtsec} v1[{i}]: {} vs {}",
                    first[i],
                    expected_v1[i]
                );
                assert!(
                    (last[i] - expected_v2[i]).abs() < 1e-10,
                    "dt={dtsec} v2[{i}]: {} vs {}",
                    last[i],
                    expected_v2[i]
                );
            }
        }
    }

    #[test]
    fn battin_recovers_sub_minimum_energy_and_near_minimum_time_transfers() {
        let r1 = [7000.0, 0.0, 0.0];
        let v1 = [0.0, 7.5, 0.0];

        // Sub-T_me single-revolution Long Low transfers (hyperbolic, parabolic,
        // and elliptic) plus near-dt_min multi-revolution Long Low and Short Low
        // transfers where Battin fixed-point iteration from l_ or 1 + 4*l_
        // stalls. Checked against 60-digit Kepler-verified mpmath Lagrange
        // velocities with a 1e-10 km/s bound over binary64 evaluation of T and w.
        let cases = [
            // Long Low, nrev = 0, z = 1e-11 across hyperbolic -> parabolic -> elliptic
            (
                1e-11,
                DirectionOfMotion::Long,
                0,
                800.0,
                [-12.322968642223303, 0.0, -3.300626303585011e-15],
                [12.322968642223303, 0.0, 1.430361461387685e-14],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                0,
                850.0,
                [-11.185469396871852, 0.0, -3.6362814107873145e-15],
                [11.185469396871852, 0.0, 1.2342960584743901e-14],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                0,
                875.47,
                [-10.653745564012196, 0.0, -3.817766643138968e-15],
                [10.653745564012196, 0.0, 1.1401869876878454e-14],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                0,
                900.0,
                [-10.168776733822579, 0.0, -3.999843393501844e-15],
                [10.168776733822579, 0.0, 1.0526980511958981e-14],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                0,
                1000.0,
                [-8.426696454906761, 0.0, -4.826744935744283e-15],
                [8.426696454906761, 0.0, 7.21139285697966e-15],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                0,
                1200.0,
                [-5.774315272850606, 0.0, -7.043867976868574e-15],
                [5.774315272850606, 0.0, 1.2051538414894338e-15],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                0,
                1500.0,
                [-3.0594716354118208, 0.0, -1.3294293683915995e-14],
                [3.0594716354118208, 0.0, -8.923619919041966e-15],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                0,
                1800.0,
                [-1.2016714406077074, 0.0, -3.3847450363142665e-14],
                [1.2016714406077074, 0.0, -3.213077687656022e-14],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                0,
                2000.0,
                [-0.2537782732693501, 0.0, -1.602718543033283e-13],
                [0.2537782732693501, 0.0, -1.5990931391294351e-13],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                0,
                2060.0,
                [-0.002814750093463823, 0.0, -1.4450133435726367e-11],
                [0.002814750093463823, 0.0, -1.4450129414654805e-11],
            ),
            // Long Low, nrev = 0, z = 3.5e-7 and 1e-5
            (
                3.5e-7,
                DirectionOfMotion::Long,
                0,
                1200.0,
                [-5.774315272850606, 0.0, -2.465353791904001e-10],
                [5.774315272850606, 0.0, 4.218038445213018e-11],
            ),
            (
                3.5e-7,
                DirectionOfMotion::Long,
                0,
                2000.0,
                [-0.2537782732693501, 0.0, -5.60951490061649e-9],
                [0.2537782732693501, 0.0, -5.596825986953023e-9],
            ),
            (
                3.5e-7,
                DirectionOfMotion::Long,
                0,
                2060.0,
                [-0.002814750093492078, 0.0, -5.05754670245346e-7],
                [0.002814750093492078, 0.0, -5.057545295078414e-7],
            ),
            (
                1e-5,
                DirectionOfMotion::Long,
                0,
                1500.0,
                [-3.0594716354118208, 0.0, -1.3294293683915997e-8],
                [3.0594716354118208, 0.0, -8.923619919041966e-9],
            ),
            (
                1e-5,
                DirectionOfMotion::Long,
                0,
                2065.0,
                [-1.0217831896965319e-7, 0.0, -0.39806403989534694],
                [1.0217831896965319e-7, 0.0, -0.3980640398953468],
            ),
            (
                1e-5,
                DirectionOfMotion::Long,
                0,
                2070.0,
                [-6.958439408777973e-8, 0.0, -0.5845206381687602],
                [6.958439408777973e-8, 0.0, -0.5845206381687601],
            ),
            // Macroscopic separations z = 1.0 km and 10.0 km, nrev = 0
            (
                1.0,
                DirectionOfMotion::Long,
                0,
                2000.0,
                [-0.2538082782525342, 0.0, -0.016025290629326217],
                [0.2538082756626539, 0.0, -0.015989032304231553],
            ),
            (
                10.0,
                DirectionOfMotion::Long,
                0,
                2000.0,
                [-0.2567130593989426, 0.0, -0.158439519135625],
                [0.2567127974472421, 0.0, -0.15807278656784324],
            ),
            // Long Low, nrev = 1 (dt_min ~ 3822.55 s, T_me ~ 4121.2 s)
            (
                1e-11,
                DirectionOfMotion::Long,
                1,
                3830.0,
                [-2.0637028373775688, 0.0, -1.9708997682273383e-14],
                [2.0637028373775688, 0.0, -1.6760850771734e-14],
            ),
            (
                3.5e-7,
                DirectionOfMotion::Long,
                1,
                3830.0,
                [-2.0637028373775688, 0.0, -6.898149188795685e-10],
                [2.0637028373775688, 0.0, -5.866297770106901e-10],
            ),
            (
                1e-5,
                DirectionOfMotion::Long,
                1,
                3830.0,
                [-2.063702837377569, 0.0, -1.9708997682273383e-8],
                [2.063702837377569, 0.0, -1.6760850771733997e-8],
            ),
            (
                1e-11,
                DirectionOfMotion::Long,
                1,
                4000.0,
                [-0.5614773323625345, 0.0, -7.244017183673844e-14],
                [0.5614773323625345, 0.0, -7.163806136193482e-14],
            ),
            (
                3.5e-7,
                DirectionOfMotion::Long,
                1,
                4000.0,
                [-0.5614773323625345, 0.0, -2.5354060142858455e-9],
                [0.5614773323625345, 0.0, -2.507332147667719e-9],
            ),
            (
                1e-5,
                DirectionOfMotion::Long,
                1,
                4000.0,
                [-0.561477332362536, 0.0, -7.244017183673826e-8],
                [0.561477332362536, 0.0, -7.163806136193464e-8],
            ),
            (
                1.0,
                DirectionOfMotion::Long,
                1,
                4000.0,
                [-0.5614926489058244, 0.0, -0.0072438195425207595],
                [0.5614926431763076, 0.0, -0.007163606307781287],
            ),
            (
                10.0,
                DirectionOfMotion::Long,
                1,
                4000.0,
                [-0.5630015472765924, 0.0, -0.07224401759418515],
                [0.563000972786097, 0.0, -0.07143973049020501],
            ),
            // Short Low, nrev = 1 (dt_min ~ 2060.69..2066.38 s)
            (
                1e-11,
                DirectionOfMotion::Short,
                1,
                2065.0,
                [0.017489052815943436, 0.0, 2.325655646811048e-12],
                [-0.017489052815943436, 0.0, 2.325630662449882e-12],
            ),
            (
                3.5e-7,
                DirectionOfMotion::Short,
                1,
                2065.0,
                [0.017489052815942707, 0.0, 8.139794763839006e-8],
                [-0.017489052815942707, 0.0, 8.139707318574927e-8],
            ),
            (
                1e-5,
                DirectionOfMotion::Short,
                1,
                2065.0,
                [0.017489052815348648, 0.0, 2.3256556468901417e-6],
                [-0.017489052815348648, 0.0, 2.325630662528977e-6],
            ),
            (
                1e-11,
                DirectionOfMotion::Short,
                1,
                2080.0,
                [0.07785838093991865, 0.0, 5.224038048024944e-13],
                [-0.07785838093991865, 0.0, 5.222925785440087e-13],
            ),
            (
                3.5e-7,
                DirectionOfMotion::Short,
                1,
                2080.0,
                [0.07785838093991862, 0.0, 1.828413316808731e-8],
                [-0.07785838093991862, 0.0, 1.8280240249040315e-8],
            ),
            (
                1e-5,
                DirectionOfMotion::Short,
                1,
                2080.0,
                [0.07785838093988903, 0.0, 5.224038048026931e-7],
                [-0.07785838093988903, 0.0, 5.222925785442076e-7],
            ),
            (
                1.0,
                DirectionOfMotion::Short,
                1,
                2080.0,
                [0.07755992079794113, 0.0, 0.05244140764044885],
                [-0.07755992000651339, 0.0, 0.05243032765187649],
            ),
        ];

        for (z, motion, nrev, dtsec, expected_v1, expected_v2) in cases {
            let r2 = [7000.0, 0.0, z];
            let (first, last) =
                battin(&r1, &r2, &v1, motion, DirectionOfEnergy::Low, nrev, dtsec).unwrap();
            assert_eq!(first[1], 0.0);
            assert_eq!(last[1], 0.0);
            for i in 0..3 {
                assert!(
                    (first[i] - expected_v1[i]).abs() < 1e-10,
                    "{motion:?} nrev={nrev} z={z} dt={dtsec} v1[{i}]: {} vs {}",
                    first[i],
                    expected_v1[i]
                );
                assert!(
                    (last[i] - expected_v2[i]).abs() < 1e-10,
                    "{motion:?} nrev={nrev} z={z} dt={dtsec} v2[{i}]: {} vs {}",
                    last[i],
                    expected_v2[i]
                );
            }
        }

        // At z = 1.0 km, Short nrev = 1 has dt_min ~ 2066.38 s, so dt = 2065.0 s
        // has no real multi-revolution transfer and must return NoConvergence.
        assert_eq!(
            battin(
                &r1,
                &[7000.0, 0.0, 1.0],
                &v1,
                DirectionOfMotion::Short,
                DirectionOfEnergy::Low,
                1,
                2065.0,
            ),
            Err(LambertError::NoConvergence)
        );

        // Larger lunar-distance orbital scale: r = 384400 km, dtheta = 1e-11 rad,
        // dt = 500000 s (sub-T_me Long Low where l_ ~ 1.6e23).
        let r1_lunar = [384400.0, 0.0, 0.0];
        let r2_lunar = [
            384400.0 * libm::cos(1e-11),
            384400.0 * libm::sin(1e-11),
            0.0,
        ];
        let (first, last) = battin(
            &r1_lunar,
            &r2_lunar,
            &v1,
            DirectionOfMotion::Long,
            DirectionOfEnergy::Low,
            0,
            500_000.0,
        )
        .unwrap();
        let expected_v1 = [-0.7369347113076495, -7.0355068055336145e-12, 0.0];
        let expected_v2 = [0.7369347113076495, 3.33840307542881e-13, 0.0];
        assert_eq!(first[2], 0.0);
        assert_eq!(last[2], 0.0);
        for i in 0..3 {
            assert!(
                (first[i] - expected_v1[i]).abs() < 1e-10,
                "lunar v1[{i}]: {} vs {}",
                first[i],
                expected_v1[i]
            );
            assert!(
                (last[i] - expected_v2[i]).abs() < 1e-10,
                "lunar v2[{i}]: {} vs {}",
                last[i],
                expected_v2[i]
            );
        }
    }

    #[test]
    fn battin_high_energy_negative_b_recovers_unequal_radius_transfers() {
        let v1 = [0.0, 7.5, 0.0];

        // Unequal-radius small-angle Long High multi-rev transfers above the
        // SMALL sine cutoff enter b < 0 in Vallado's high-energy loop, where
        // valladopy raises TypeError. Returning None from solve_reference
        // routes them to the exact universal recovery solver instead of hitting
        // hodograph cancellation. Checked against 65-digit Kepler-verified
        // mpmath Lagrange velocities; bound 1e-11 km/s covers binary64
        // evaluation of T and w scaled by |dv/dT| at ~9 km/s.
        let cases = [
            (
                7000.0,
                20000.0,
                1e-8_f64,
                [-8.686161072184412, -1.0059829241295409e-9, 0.0],
                [1.1931462162536517, -1.4385072413195423e-10, 0.0],
            ),
            (
                7000.0,
                20000.0,
                1e-7_f64,
                [-8.686161072184412, -1.0059829241295408e-8, 0.0],
                [1.1931462162536517, -1.4385072413195426e-9, 0.0],
            ),
            (
                7000.0,
                20000.0,
                1e-6_f64,
                [-8.68616107218441, -1.0059829241295408e-7, 0.0],
                [1.1931462162536532, -1.43850724131954e-8, 0.0],
            ),
            (
                7000.0,
                20000.0,
                1e-5_f64,
                [-8.686161072184326, -1.0059829241295646e-6, 0.0],
                [1.1931462162534543, -1.4385072413200025e-7, 0.0],
            ),
            (
                7000.0,
                20000.0,
                1e-4_f64,
                [-8.686161072175924, -1.005982924131955e-5, 0.0],
                [1.1931462162334125, -1.4385072413665643e-6, 0.0],
            ),
            (
                20000.0,
                7000.0,
                1e-7_f64,
                [-1.1931462162536517, -3.520940234453393e-9, 0.0],
                [8.686161072184412, 5.100381765522473e-9, 0.0],
            ),
            (
                20000.0,
                7000.0,
                1e-5_f64,
                [-1.193146216253406, -3.520940234453478e-7, 0.0],
                [8.686161072184369, 5.100381765522159e-7, 0.0],
            ),
        ];

        for (r1_mag, r2_mag, deg, expected_v1, expected_v2) in cases {
            let theta = deg * PI / 180.0;
            let r1 = [r1_mag, 0.0, 0.0];
            let r2 = [r2_mag * libm::cos(theta), r2_mag * libm::sin(theta), 0.0];
            let (first, last) = battin(
                &r1,
                &r2,
                &v1,
                DirectionOfMotion::Long,
                DirectionOfEnergy::High,
                1,
                15000.0,
            )
            .unwrap();
            assert_eq!(first[2], 0.0);
            assert_eq!(last[2], 0.0);
            for i in 0..3 {
                assert!(
                    (first[i] - expected_v1[i]).abs() < 1e-11,
                    "{r1_mag}->{r2_mag} deg={deg} v1[{i}]: {} vs {}",
                    first[i],
                    expected_v1[i]
                );
                assert!(
                    (last[i] - expected_v2[i]).abs() < 1e-11,
                    "{r1_mag}->{r2_mag} deg={deg} v2[{i}]: {} vs {}",
                    last[i],
                    expected_v2[i]
                );
            }
            let e1 = 0.5 * dot(&first, &first) - VALLADO_MU / r1_mag;
            let e2 = 0.5 * dot(&last, &last) - VALLADO_MU / r2_mag;
            assert!(
                (e1 - e2).abs() < 1e-10,
                "{r1_mag}->{r2_mag} deg={deg} energy mismatch: {e1} vs {e2}"
            );
        }
    }

    #[test]
    fn battin_recovers_overflowing_endpoint_cross_product_norm() {
        let v1_default = [0.0, 7.5, 0.0];

        // Finite normal radii in (1.16e77, 1.34e154] whose |r1 x r2|^2 overflows
        // to +Inf while r1 x r2 and magr1 * magr2 remain finite and normal.
        // Checked against 65-digit Kepler-verified mpmath Lagrange velocities:
        // - nrev = 0 at r <= 1e100 takes solve_reference's seebatt continued
        //   fraction (eta ~ -0.023, ~4.7e-9 relative truncation -> 1e-8 bound);
        // - nrev = 1 at r = 1e80 takes solve_reference's exact atan branch
        //   (SMALL = 1e-10 iteration bound -> 1e-9 relative bound);
        // - r = 1e150 overflows dt^2 in solve_reference and takes solve_recovered
        //   (exact universal equation -> 1e-12 relative bound).
        let large_radius_cases = [
            (
                1e78_f64,
                0,
                1e114_f64,
                [-7.791053024076584e-37, 1.1314095845541431e-36, 0.0],
                [-1.1314095845541431e-36, 7.791053024076584e-37, 0.0],
                1e-8_f64,
            ),
            (
                1e80_f64,
                0,
                1e117_f64,
                [-7.791053024076584e-38, 1.1314095845541432e-37, 0.0],
                [-1.1314095845541432e-37, 7.791053024076584e-38, 0.0],
                1e-8_f64,
            ),
            (
                1e100_f64,
                0,
                1e147_f64,
                [-7.791053024076585e-48, 1.1314095845541433e-47, 0.0],
                [-1.1314095845541433e-47, 7.791053024076585e-48, 0.0],
                1e-8_f64,
            ),
            (
                1e150_f64,
                0,
                1e222_f64,
                [-7.791053024076583e-73, 1.1314095845541432e-72, 0.0],
                [-1.1314095845541432e-72, 7.791053024076583e-73, 0.0],
                1e-12_f64,
            ),
            (
                1e80_f64,
                1,
                2e118_f64,
                [4.95073642307216e-38, 4.3060396019406565e-38, 0.0],
                [-4.3060396019406565e-38, -4.95073642307216e-38, 0.0],
                1e-9_f64,
            ),
            (
                1e150_f64,
                1,
                2e223_f64,
                [4.9507364230721603e-73, 4.306039601940656e-73, 0.0],
                [-4.306039601940656e-73, -4.9507364230721603e-73, 0.0],
                1e-12_f64,
            ),
        ];

        for (r, nrev, dtsec, expected_v1, expected_v2, rel_bound) in large_radius_cases {
            let r1 = [r, 0.0, 0.0];
            let r2 = [0.0, r, 0.0];
            let (first, last) = battin(
                &r1,
                &r2,
                &v1_default,
                DirectionOfMotion::Short,
                DirectionOfEnergy::Low,
                nrev,
                dtsec,
            )
            .unwrap();
            let speed = libm::hypot(expected_v1[0], expected_v1[1]);
            let bound = rel_bound * speed;
            assert_eq!(first[2], 0.0);
            assert_eq!(last[2], 0.0);
            for i in 0..3 {
                assert!(
                    (first[i] - expected_v1[i]).abs() < bound,
                    "r={r:e} nrev={nrev} v1[{i}]: {} vs {}",
                    first[i],
                    expected_v1[i]
                );
                assert!(
                    (last[i] - expected_v2[i]).abs() < bound,
                    "r={r:e} nrev={nrev} v2[{i}]: {} vs {}",
                    last[i],
                    expected_v2[i]
                );
            }
        }
    }

    #[test]
    fn battin_recovers_extreme_antipodal_plane_norm() {
        let v1_default = [0.0, 7.5, 0.0];

        // Exact 180-degree transfers with extreme v1 orientation vectors whose
        // |r1 x v1|^2 underflows to 0.0 (v1_y = 1e-200) or overflows to +Inf
        // (v1_y = 1e200) while r1 x v1 itself is finite and normal.
        let r1 = [7000.0, 0.0, 0.0];
        let r2 = [-7000.0, 0.0, 0.0];
        let antipodal_cases = [
            // nrev = 0 takes solve_reference's seebatt branch (duplicated 9/7
            // term at x ~ 0.44 gives ~8e-5 km/s offset from exact Lagrange).
            (
                0,
                3000.0_f64,
                [0.16975444320554253, 7.546053287267836, 0.0],
                [0.16975444320554253, -7.546053287267836, 0.0],
                1e-4_f64,
            ),
            // nrev = 1 takes solve_reference's exact atan branch (SMALL = 1e-10
            // scaled by ~8.3 km/s -> 1e-9 km/s bound against 65-digit mpmath).
            (
                1,
                15000.0_f64,
                [3.510456281216123, 7.546053287267836, 0.0],
                [3.510456281216123, -7.546053287267836, 0.0],
                1e-9_f64,
            ),
        ];

        for (nrev, dtsec, expected_v1, expected_v2, bound) in antipodal_cases {
            let (ref_v1, ref_v2) = battin(
                &r1,
                &r2,
                &v1_default,
                DirectionOfMotion::Short,
                DirectionOfEnergy::Low,
                nrev,
                dtsec,
            )
            .unwrap();
            for extreme_v1 in [[0.0, 1e-200, 0.0], [0.0, 1e200, 0.0]] {
                let (first, last) = battin(
                    &r1,
                    &r2,
                    &extreme_v1,
                    DirectionOfMotion::Short,
                    DirectionOfEnergy::Low,
                    nrev,
                    dtsec,
                )
                .unwrap();
                for i in 0..3 {
                    assert_eq!(first[i].to_bits(), ref_v1[i].to_bits());
                    assert_eq!(last[i].to_bits(), ref_v2[i].to_bits());
                    assert!(
                        (first[i] - expected_v1[i]).abs() < bound,
                        "180deg nrev={nrev} v1_in={extreme_v1:?} v1[{i}]: {} vs {}",
                        first[i],
                        expected_v1[i]
                    );
                    assert!(
                        (last[i] - expected_v2[i]).abs() < bound,
                        "180deg nrev={nrev} v1_in={extreme_v1:?} v2[{i}]: {} vs {}",
                        last[i],
                        expected_v2[i]
                    );
                }
            }
        }

        // Genuinely overflowing r1 x v1 and collinear extreme v1 remain rejected.
        for bad_v1 in [[0.0, 1e306, 0.0], [1e200, 0.0, 0.0]] {
            assert_eq!(
                battin(
                    &r1,
                    &r2,
                    &bad_v1,
                    DirectionOfMotion::Short,
                    DirectionOfEnergy::Low,
                    0,
                    3000.0,
                ),
                Err(LambertError::DegenerateGeometry)
            );
        }
    }

    #[test]
    fn battin_resolves_oblique_near_collinear_endpoints() {
        // Off-axis endpoints within 1e-10 km or one ULP of collinear, where the
        // plain products of r1 x r2 cancel to zero or to a wrong plane and
        // length. All transfers are nrev = 0, Low, 3000 s.
        //
        // Expected velocities: universal-variable Lagrange solution of the
        // binary64 inputs in mpmath at 200 digits (bisection on z), checked by
        // universal Kepler propagation of (r1, v1) over 3000 s, which returns
        // to r2 within 1e-130 km; the binary64-rounded velocities are the
        // same at 90 digits.
        //
        // Bounds, relative to the largest velocity component:
        // - near-parallel endpoints take the recovery solver, whose universal
        //   time-of-flight equation is exact: 1e-12 covers binary64 evaluation
        //   of T(w) and the velocity reconstruction;
        // - near-antipodal endpoints take the reference path, whose truncated
        //   `seebatt` continued fraction offsets the transfer itself. The
        //   reference, run with v1 in the endpoint plane so that its 180-degree
        //   branch takes the same plane, differs from these velocities by
        //   6.06e-6 (r_a) and 8.08e-6 (r_c) relative, so 1e-5 bounds it.
        let up = |x: f64| x.next_up();
        let r_a = [5000.0, 6000.0, 0.0];
        let r_b = [2048.0, 4097.0, 0.0];
        let r_c = [4000.0, -5000.0, 3000.0];
        let in_plane = [0.0, 7.5, 0.0];
        let oblique_v1 = [1.0, 2.0, -3.0];
        let short = DirectionOfMotion::Short;
        let long = DirectionOfMotion::Long;
        type Case = (
            [f64; 3],
            [f64; 3],
            [f64; 3],
            DirectionOfMotion,
            [f64; 3],
            [f64; 3],
            f64,
        );
        let cases: [Case; 17] = [
            // r1 x r2 = [0, 0, -9.09e-10] km^2 cancels to zero.
            (
                r_a,
                [up(5000.0), up(6000.0), 0.0],
                in_plane,
                short,
                [3.6887890112905923, 4.426546813548711, 0.0],
                [-3.6887890112905914, -4.426546813548709, 0.0],
                1e-12,
            ),
            (
                r_a,
                [up(5000.0), up(6000.0), 0.0],
                in_plane,
                long,
                [-2.5894459501037894, -2.5894459501037894, 0.0],
                [-2.589445950103788, -2.5894459501037876, 0.0],
                1e-12,
            ),
            // r1 x r2 = [0, 0, +9.09e-10] km^2 cancels to zero in plain products.
            // Neither v1 below lies in the endpoint plane, so a plane taken from
            // r1 x v1 would be wrong.
            (
                r_a,
                [-up(5000.0), -up(6000.0), 0.0],
                [5.0, 6.0, 0.0],
                short,
                [-6.003245623169607, 3.9552610787661946, 0.0],
                [4.972973222636677, -5.191587959405709, 0.0],
                1e-5,
            ),
            (
                r_a,
                [-up(5000.0), -up(6000.0), 0.0],
                [0.0, 0.0, 7.5],
                short,
                [-6.003245623169607, 3.9552610787661946, 0.0],
                [4.972973222636677, -5.191587959405709, 0.0],
                1e-5,
            ),
            (
                r_a,
                [-up(5000.0), -up(6000.0), 0.0],
                [0.0, 0.0, 7.5],
                long,
                [4.972973222636678, -5.19158795940571, 0.0],
                [-6.003245623169606, 3.9552610787661937, 0.0],
                1e-5,
            ),
            // r1 x r2 = [0, 0, 9.32e-10] km^2 comes out at twice its length
            // from plain products, which put sigma = 1.79 > 1.
            (
                r_b,
                [2048.0_f64.next_down(), 4097.0, 0.0],
                in_plane,
                short,
                [4.3529030698963345, 8.707931580744766, 0.0],
                [-4.3529030698963345, -8.707931580744766, 0.0],
                1e-12,
            ),
            (
                r_b,
                [2048.0_f64.next_down(), 4097.0, 0.0],
                in_plane,
                long,
                [9.24050491808518, -2.0908308964259278e-16, 0.0],
                [9.24050491808518, 2.0908308964259278e-16, 0.0],
                1e-12,
            ),
            // Three-dimensional endpoints, every component of r1 x r2 cancels.
            (
                r_c,
                [4000.0 + 1e-12, -5000.0 - 2e-12, 3000.0 + 3e-12],
                oblique_v1,
                short,
                [3.640711020602026, -4.550888775752533, 2.730533265451521],
                [-3.640711020602024, 4.55088877575253, -2.730533265451519],
                1e-12,
            ),
            (
                r_c,
                [4000.0 + 1e-12, -5000.0 - 2e-12, 3000.0 + 3e-12],
                oblique_v1,
                long,
                [-1.1815140614541373, 2.3630281229082737, -4.135299215089476],
                [-1.181514061454134, 2.3630281229082692, -4.135299215089473],
                1e-12,
            ),
            (
                r_c,
                [4000.0 + 1e-10, -5000.0 - 2e-10, 3000.0 + 3e-10],
                oblique_v1,
                short,
                [3.640711020601998, -4.550888775752544, 2.730533265451638],
                [-3.6407110206017976, 4.550888775752269, -2.7305332654514136],
                1e-12,
            ),
            (
                r_c,
                [4000.0 + 1e-10, -5000.0 - 2e-10, 3000.0 + 3e-10],
                oblique_v1,
                long,
                [-1.3115034171676547, 2.6230068343351807, -3.9345102515025774],
                [-1.3115034171673108, 2.6230068343347503, -3.9345102515023194],
                1e-12,
            ),
            (
                r_c,
                [up(4000.0), -5000.0, 3000.0],
                oblique_v1,
                short,
                [3.640711020602027, -4.550888775752533, 2.7305332654515198],
                [-3.6407110206020263, 4.550888775752533, -2.7305332654515198],
                1e-12,
            ),
            (
                r_c,
                [up(4000.0), -5000.0, 3000.0],
                oblique_v1,
                long,
                [
                    -4.907196448624089,
                    2.611917835652631e-16,
                    -1.5671507013915786e-16,
                ],
                [
                    -4.907196448624089,
                    -2.611917835652631e-16,
                    1.5671507013915786e-16,
                ],
                1e-12,
            ),
            (
                r_c,
                [-4000.0 + 1e-12, 5000.0 - 2e-12, -3000.0 + 3e-12],
                oblique_v1,
                short,
                [-3.1012917007882104, 1.4178616207803998, 6.689458910160006],
                [3.193115992536239, -1.5326419854654347, -6.620590691348989],
                1e-5,
            ),
            (
                r_c,
                [-4000.0 + 1e-12, 5000.0 - 2e-12, -3000.0 + 3e-12],
                oblique_v1,
                long,
                [3.1931159925362382, -1.532641985465435, -6.620590691348985],
                [-3.101291700788211, 1.4178616207803998, 6.68945891016001],
                1e-5,
            ),
            (
                r_c,
                [-4000.0 + 1e-12, 5000.0 - 2e-12, -3000.0 + 3e-12],
                [0.0, 0.0, 7.5],
                short,
                [-3.1012917007882104, 1.4178616207803998, 6.689458910160006],
                [3.193115992536239, -1.5326419854654347, -6.620590691348989],
                1e-5,
            ),
            (
                r_c,
                [-4000.0 + 1e-12, 5000.0 - 2e-12, -3000.0 + 3e-12],
                [0.0, 0.0, 7.5],
                long,
                [3.1931159925362382, -1.532641985465435, -6.620590691348985],
                [-3.101291700788211, 1.4178616207803998, 6.68945891016001],
                1e-5,
            ),
        ];

        for (r1, r2, v1, motion, expected_v1, expected_v2, rel_bound) in cases {
            let (first, last) = battin(&r1, &r2, &v1, motion, DirectionOfEnergy::Low, 0, 3000.0)
                .unwrap_or_else(|e| panic!("{motion:?} r2={r2:?} v1={v1:?}: {e:?}"));
            let scale = expected_v1
                .iter()
                .chain(&expected_v2)
                .fold(0.0_f64, |m, x| m.max(x.abs()));
            let error = (0..3).fold(0.0_f64, |m, i| {
                m.max((first[i] - expected_v1[i]).abs())
                    .max((last[i] - expected_v2[i]).abs())
            }) / scale;
            assert!(
                error < rel_bound,
                "{motion:?} r2={r2:?} v1={v1:?}: {first:?} {last:?} vs {expected_v1:?} {expected_v2:?}"
            );
        }
    }
}
