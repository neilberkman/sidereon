//! Anomaly conversions and analytic two-body propagation for classical elements.
//!
//! The scalar conversion functions use the same names across all conic regimes.
//! The middle anomaly is eccentric anomaly `E` for elliptic orbits, hyperbolic
//! anomaly `H` for hyperbolic orbits, and Barker's parabolic anomaly `D` for the
//! parabolic boundary selected by eccentricity.
//!
//! The conversions follow Vallado's Python reference code (`valladopy`
//! 8605af6): mean to eccentric and true anomaly is `newtonm`, eccentric to
//! mean and true anomaly is `newtone`, and true to eccentric and mean anomaly
//! is `newtonnu`, with their seeds, Newton steps, `1e-10` stopping rule and
//! arithmetic order. An eccentricity within `1e-10` of one is parabolic and
//! one at or below `1e-10` is circular.

use crate::astro::elements::{is_equatorial, ClassicalElements, OrbitType, VALLADO_SMALL as SMALL};
use crate::astro::math::{normalize_angle, wrap_to_pi, TWO_PI};

const PI: f64 = std::f64::consts::PI;
/// Vallado's `n_iter`: Newton steps after the first.
const MAX_ITER: usize = 50;

/// Errors returned by the anomaly conversions, [`solve_kepler`], and
/// [`propagate_kepler`].
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum AnomalyError {
    /// A checked floating-point input was not finite.
    #[error("non-finite input {field}")]
    NonFinite {
        /// Names the input that was NaN or infinite.
        field: &'static str,
    },
    /// The supplied eccentricity was negative.
    #[error("eccentricity must be non-negative")]
    NegativeEccentricity,
    /// Propagation received a non-positive gravitational parameter.
    #[error("mu must be positive")]
    NonPositiveMu,
    /// Propagation received a non-positive semi-latus rectum.
    #[error("semi-latus rectum must be positive")]
    NonPositiveSemiLatus,
    /// A true anomaly was at or beyond the admissible open-orbit limit.
    #[error("true anomaly {nu} is beyond the open-orbit asymptote {limit}")]
    BeyondAsymptote {
        /// The original, unwrapped true anomaly that failed the domain check.
        nu: f64,
        /// The parabolic or hyperbolic open-orbit limit used by the check.
        limit: f64,
    },
    /// The supplied classical elements are inconsistent with their conic or orbit type.
    #[error("inconsistent element {field}")]
    InconsistentElements {
        /// Names the invalid semi-major-axis, eccentricity, or inclination field.
        field: &'static str,
    },
    /// The iterative elliptic or hyperbolic solve exhausted its iteration limit.
    #[error("Kepler solve did not converge in {iterations} iters (residual {residual})")]
    NonConvergent {
        /// The number of iterations attempted, which is `MAX_ITER` on this error.
        iterations: usize,
        /// The residual from the final iteration.
        residual: f64,
    },
}

/// Middle-anomaly result and iteration count returned by [`solve_kepler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeplerSolution {
    /// Eccentric anomaly `E`, hyperbolic anomaly `H`, or Barker anomaly `D`.
    /// Elliptic results are normalized to `[0, 2*pi)`.
    pub anomaly: f64,
    /// The converged 1-based iteration count, or zero for the direct parabolic
    /// inversion and for a circular orbit, whose eccentric anomaly is its mean
    /// anomaly.
    pub iterations: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Regime {
    Elliptic,
    Parabolic,
    Hyperbolic,
}

/// Solve Kepler's equation for the conic regime selected by `ecc`.
///
/// Mean, eccentric, hyperbolic, and Barker anomalies are in radians; `ecc` is
/// dimensionless. Elliptic mean anomaly is reduced to `[0, 2*pi)` before the
/// iterative solve, while the parabolic branch uses Barker's direct inversion.
///
/// This uses Vallado's `newtonm` seeds. For `e < 1.6`, the iterative branches
/// take `M - e` for `-pi < M < 0` or `M > pi`, and `M + e` otherwise. For
/// `1.6 <= e < 3.6`, they take `M - sign(M) e` if `|M| > pi` and
/// `M / (e - 1)` otherwise. From `e = 3.6`, the seed is `M / (e - 1)`.
/// Newton returns the iterate before the final step when the finite iterates
/// differ by at most `1e-10`. If Newton exits without convergence, after at
/// most 51 steps or sooner on a NaN difference, Halley recovery starts from
/// `asinh(M / e)` (elliptic: `M + e sin M`, or pi from `e = 0.8`) and seeks a
/// residual of `1e-12 + 1e-14 |M|`. Its count starts at the first residual
/// check. The parabolic anomaly is `newtonm`'s trigonometric solution of Barker's
/// equation; where that divides by zero, for a mean anomaly above about
/// `3.87e15`, it is `D = 2 sinh(asinh(1.5 M) / 3)`.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] for a non-finite input,
/// [`AnomalyError::NegativeEccentricity`] for negative `ecc`, or
/// [`AnomalyError::NonConvergent`] when neither iteration reaches its
/// tolerance.
pub fn solve_kepler(mean_anom: f64, ecc: f64) -> Result<KeplerSolution, AnomalyError> {
    check_finite(mean_anom, "mean_anom")?;
    validate_ecc(ecc)?;

    let elliptic = regime(ecc) == Regime::Elliptic;
    let mean = if elliptic {
        normalize_angle(mean_anom)
    } else {
        mean_anom
    };
    let solution = newtonm(ecc, mean)?;
    Ok(KeplerSolution {
        anomaly: if elliptic {
            normalize_angle(solution.anomaly)
        } else {
            solution.anomaly
        },
        iterations: solution.iterations,
    })
}

/// Convert mean anomaly to the middle anomaly for the selected conic regime.
///
/// The returned value is the `anomaly` field from [`solve_kepler`]: `E` for an
/// elliptic orbit, `H` for a hyperbolic orbit, or Barker's `D` at the
/// parabolic boundary. Angles are in radians and eccentricity is dimensionless.
///
/// # Errors
///
/// Propagates validation and convergence errors from [`solve_kepler`].
pub fn mean_to_eccentric(mean_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    Ok(solve_kepler(mean_anom, ecc)?.anomaly)
}

/// Convert eccentric, hyperbolic, or Barker anomaly to mean anomaly.
///
/// The elliptic branch computes `E - ecc*sin(E)` and normalizes the result to
/// `[0, 2*pi)`. The parabolic branch computes `D + D^3/3`, and the hyperbolic
/// branch computes `ecc*sinh(H) - H`.
///
/// This is the mean anomaly of Vallado's `newtone`, whose circular branch
/// returns `E` itself. `newtone` takes eccentricities from 0.999 through
/// 1.0001 as parabolic; the regime here is the one [`mean_to_eccentric`]
/// returns its anomaly in, parabolic only within `1e-10` of one. Where
/// `pow(D, 3)` overflows, from `|D|` near `5.6438e102`, `newtone`'s mean
/// anomaly is infinite, but `D + D^3/3` stays below `f64::MAX` up to `|D|`
/// near `8.1398e102`, `cbrt(3 f64::MAX)`; this returns that mean anomaly
/// `M` within `(u + 6u^2) |M|` of it, with `u = 2^-53`, and an error from
/// `|D|` of `8.139772587397599e102`, where `M` reaches the binary64
/// overflow threshold `2^1024 - 2^970`.
///
/// Where the binary64 `ecc * sinh(H)` overflows, from `|H|` near
/// `710.48 - ln(ecc)`, `newtone`'s mean anomaly is infinite too. The
/// rounding of `sinh(H)` can put that product and `M = ecc sinh(H) - H` on
/// opposite sides of the threshold, by up to the error of `sinh`. Where the
/// product is finite, this keeps `newtone`'s bits, which can be `f64::MAX`
/// where `M` is just above the threshold. Where it overflows, this returns
/// `M` rounded to nearest, from fixed-point bounds at doubling precision: the
/// binary64 value nearest `M` where `M` is just below the threshold, and an
/// error at or above it, as [`true_to_mean`] returns for the same mean
/// anomaly.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] if `ecc_anom` or `ecc` is not finite,
/// [`AnomalyError::NegativeEccentricity`] if `ecc` is negative, or
/// [`AnomalyError::NonFinite`] with field `mean_anom` where `newtone`'s mean
/// anomaly is infinite and the mean anomaly is at or above the binary64
/// overflow threshold `2^1024 - 2^970`.
pub fn eccentric_to_mean(ecc_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    check_finite(ecc_anom, "ecc_anom")?;
    validate_ecc(ecc)?;

    if ecc.abs() < SMALL {
        return Ok(normalize_angle(ecc_anom));
    }
    let mean = match regime(ecc) {
        Regime::Elliptic => normalize_angle(ecc_anom - ecc * libm::sin(ecc_anom)),
        Regime::Parabolic => barker_mean(ecc_anom),
        Regime::Hyperbolic => hyperbolic_mean(ecc, ecc_anom),
    };
    check_finite(mean, "mean_anom")?;
    Ok(mean)
}

/// Convert eccentric, Barker, or hyperbolic anomaly to true anomaly.
///
/// The elliptic and hyperbolic branches use the corresponding sine and cosine
/// relations, while the parabolic branch uses `nu = 2*atan(D)`. The returned
/// true anomaly is normalized to `[0, 2*pi)`.
///
/// This is the true anomaly of Vallado's `newtone`, with its regimes as in
/// [`eccentric_to_mean`]. In the hyperbolic branch `newtone` drops the sign
/// `newtonm` gives the sine, which returns `-nu`; the sine here carries
/// `newtonm`'s sign. Where `ecc * cosh(H)` or `sqrt(ecc^2 - 1) sinh(H)`
/// overflows, `newtone` returns pi, pi/2 or NaN; the true anomaly there is
/// `2 atan(sqrt((ecc + 1) / (ecc - 1)) tanh(H / 2))`, which approaches the
/// asymptote `acos(-1 / ecc)` as `|H|` grows.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] if `ecc_anom` or `ecc` is not finite,
/// or [`AnomalyError::NegativeEccentricity`] if `ecc` is negative.
pub fn eccentric_to_true(ecc_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    check_finite(ecc_anom, "ecc_anom")?;
    validate_ecc(ecc)?;

    if ecc.abs() < SMALL {
        return Ok(normalize_angle(ecc_anom));
    }
    let nu = match regime(ecc) {
        Regime::Elliptic => elliptic_true_anomaly(ecc, ecc_anom),
        Regime::Parabolic => 2.0 * libm::atan(ecc_anom),
        Regime::Hyperbolic => hyperbolic_true_anomaly(ecc, ecc_anom),
    };
    Ok(normalize_angle(nu))
}

/// Convert true anomaly to eccentric, Barker, or hyperbolic anomaly.
///
/// Elliptic input is converted with Vallado's sine and cosine relations and
/// the result normalized to `[0, 2*pi)`. The parabolic result is
/// `D = tan(nu/2)`, and the hyperbolic result is obtained with `asinh` after
/// wrapping `nu` to `(-pi, pi]`.
///
/// This is the eccentric anomaly of Vallado's `newtonnu`. `newtonnu` returns
/// infinity for a parabolic true anomaly beyond 168 degrees; that anomaly is
/// defined, and only `nu = pi` is rejected here. `newtonnu`'s hyperbolic
/// quotient `sqrt(e^2 - 1) sin(nu) / (1 + e cos(nu))` is infinite or NaN
/// where `e^2` overflows, above `1.34e154`, and where `1 + e cos(nu)`
/// evaluates to zero a few ulps from the asymptote. In the first case the
/// hyperbolic anomaly is `asinh(sqrt(1 - 1/e^2) sin(nu) / (1/e + cos(nu)))`,
/// the quotient with `e` divided out, within `2e-14` of `H` up to Vallado's
/// limit there of binary64 `pi/2`. In the second it is `newtonnu`'s quotient
/// with its denominator `1 + e cos(nu)` evaluated in double-word arithmetic
/// as `e (1 - cos z) - (e - 1)`, `z = pi - |nu|`; `H` is then within
/// `3e-7` of its exact value, and within `2e-14` up to `|H|` of 36. Where
/// that double-word value is not above `2^-80` times `e (1 - cos z)`, from
/// `|H|` near 56, the denominator is bounded in fixed-point interval
/// arithmetic at doubling precision until its sign is resolved and its
/// bounds are within `2^-106` of it, and `H` is within
/// `1.7e-14 + 3.1e-16 |H|`.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] if `true_anom` or `ecc` is not finite,
/// [`AnomalyError::NegativeEccentricity`] if `ecc` is negative, or
/// [`AnomalyError::BeyondAsymptote`] when an open-orbit input is at or beyond
/// its parabolic or hyperbolic limit. Returns [`AnomalyError::NonFinite`]
/// with field `ecc_anom` where `1 + e cos(nu)` evaluates to zero and is
/// negative: there `nu` is beyond the asymptote `acos(-1 / e)`, though below
/// Vallado's binary64 limit `pi - acos(1 / e)`, and `H` is undefined.
pub fn true_to_eccentric(true_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    check_finite(true_anom, "true_anom")?;
    validate_ecc(ecc)?;
    let (anomaly, _) = newtonnu(ecc, true_anom)?;
    check_finite(anomaly, "ecc_anom")?;
    Ok(if ecc < 1.0 - SMALL {
        normalize_angle(anomaly)
    } else {
        anomaly
    })
}

/// Convert mean anomaly directly to normalized true anomaly.
///
/// This selects `E`, `H`, or `D` from `ecc` as [`mean_to_eccentric`] does and
/// returns the true anomaly in `[0, 2*pi)`. As in Vallado's `newtonm`, the true
/// anomaly is taken from the last Newton iterate, one step past the anomaly
/// [`mean_to_eccentric`] returns.
///
/// # Errors
///
/// Returns the first validation, convergence, or open-orbit-domain error from
/// the two conversions.
pub fn mean_to_true(mean_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    check_finite(mean_anom, "mean_anom")?;
    validate_ecc(ecc)?;
    let mean = if regime(ecc) == Regime::Elliptic {
        normalize_angle(mean_anom)
    } else {
        mean_anom
    };
    Ok(normalize_angle(newtonm(ecc, mean)?.true_anomaly))
}

/// Convert true anomaly directly to mean anomaly.
///
/// This is the mean anomaly of Vallado's `newtonnu`, formed from the anomaly
/// [`true_to_eccentric`] returns before its normalization. Open-orbit domain
/// checks therefore occur before the mean anomaly is evaluated. Where
/// `newtonnu`'s hyperbolic mean anomaly `e sinh(H) - H` is infinite or NaN,
/// it is the mean anomaly [`eccentric_to_mean`] returns for the hyperbolic
/// anomaly [`true_to_eccentric`] takes in place of `newtonnu`'s: the binary64
/// `e * sinh(H) - H` where the product is finite, and otherwise
/// `e sinh(H) - H` rounded to nearest.
///
/// # Errors
///
/// Returns the first validation or open-orbit-domain error from the two
/// conversions: [`AnomalyError::NonFinite`] with field `ecc_anom` where
/// [`true_to_eccentric`] returns that error, for a true anomaly below
/// Vallado's limit but beyond the asymptote, and with field `mean_anom` where
/// the binary64 `e * sinh(H)` overflows and `e sinh(H) - H` is at or above
/// the binary64 overflow threshold `2^1024 - 2^970`.
pub fn true_to_mean(true_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    check_finite(true_anom, "true_anom")?;
    validate_ecc(ecc)?;
    let (anomaly, mean) = newtonnu(ecc, true_anom)?;
    check_finite(anomaly, "ecc_anom")?;
    check_finite(mean, "mean_anom")?;
    Ok(mean)
}

/// Propagate classical elements for a two-body Keplerian orbit by `dt`.
///
/// The input is copied before propagation. Circular inclined and circular
/// equatorial elements advance `arglat` and `truelon`, respectively; eccentric
/// orbit types advance `nu` through mean anomaly using `mu` and the relevant
/// `a` or `p`. All other fields are preserved.
///
/// Elliptic and circular elements advance as Vallado's `pkepler` updates them
/// with zero J2 and mean-motion-rate terms: mean motion `sqrt(mu / a^3)`, the
/// advanced angle reduced to `[0, 2*pi)` and true anomaly from `newtonm`. A
/// hyperbolic mean anomaly advances at `sqrt(mu / (-a)^3)` and Barker's
/// parabolic one at `2 sqrt(mu / p^3)`, both unreduced.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`], [`AnomalyError::NonPositiveMu`],
/// [`AnomalyError::NonPositiveSemiLatus`], or
/// [`AnomalyError::InconsistentElements`] when the inputs fail validation,
/// [`AnomalyError::NonFinite`] with field `mean_anom` when the advanced mean
/// anomaly is infinite or NaN, or an anomaly-conversion error when the
/// propagated anomaly cannot be computed.
pub fn propagate_kepler(
    elements: &ClassicalElements,
    mu: f64,
    dt: f64,
) -> Result<ClassicalElements, AnomalyError> {
    validate_propagation_inputs(elements, mu, dt)?;

    let mut out = *elements;
    let conic = regime(elements.ecc);

    match elements.orbit_type {
        OrbitType::CircularInclined => {
            let mean_motion = (mu / libm::pow(elements.a, 3.0)).sqrt();
            out.arglat = reduce_angle(elements.arglat + mean_motion * dt);
        }
        OrbitType::CircularEquatorial => {
            let mean_motion = (mu / libm::pow(elements.a, 3.0)).sqrt();
            out.truelon = reduce_angle(elements.truelon + mean_motion * dt);
        }
        OrbitType::EllipticalInclined | OrbitType::EllipticalEquatorial => {
            let mean0 = true_to_mean(elements.nu, elements.ecc)?;
            let mean1 = match conic {
                Regime::Elliptic => {
                    let mean_motion = (mu / libm::pow(elements.a, 3.0)).sqrt();
                    // pkepler adds its zero ndot and nddot terms to the step,
                    // which only turns a negative zero step positive.
                    reduce_angle(mean0 + (mean_motion * dt + 0.0))
                }
                Regime::Parabolic => {
                    let mean_motion = 2.0 * (mu / libm::pow(elements.p, 3.0)).sqrt();
                    mean0 + mean_motion * dt
                }
                Regime::Hyperbolic => {
                    let mean_motion = (mu / libm::pow(-elements.a, 3.0)).sqrt();
                    mean0 + mean_motion * dt
                }
            };
            check_finite(mean1, "mean_anom")?;
            out.nu = normalize_angle(newtonm(elements.ecc, mean1)?.true_anomaly);
        }
    }

    Ok(out)
}

/// The true anomaly in `(-pi, pi]` of Vallado's `newtonm` for a mean anomaly
/// as given, without reduction.
pub(crate) fn newtonm_true_anomaly(ecc: f64, mean_anom: f64) -> Result<f64, AnomalyError> {
    Ok(newtonm(ecc, mean_anom)?.true_anomaly)
}

/// The anomalies of Vallado's `newtonm`.
#[derive(Debug, Clone, Copy)]
struct NewtonM {
    /// The iterate before the last Newton step.
    anomaly: f64,
    /// True anomaly in `(-pi, pi]` from the last iterate.
    true_anomaly: f64,
    /// Vallado's step count `ktr`, zero without iteration.
    iterations: usize,
}

/// Vallado's `newtonm` for a mean anomaly as given.
fn newtonm(ecc: f64, m: f64) -> Result<NewtonM, AnomalyError> {
    if ecc - 1.0 > SMALL {
        let mut e0 = if ecc < 1.6 {
            if (0.0 > m && m > -PI) || m > PI {
                m - ecc
            } else {
                m + ecc
            }
        } else if ecc < 3.6 && m.abs() > PI {
            m - m.signum() * ecc
        } else {
            m / (ecc - 1.0)
        };
        let step = |e: f64| e + (m - ecc * libm::sinh(e) + e) / (ecc * libm::cosh(e) - 1.0);
        Ok(match iterate(&mut e0, step) {
            Some((e0, e1, iterations)) => NewtonM {
                anomaly: e0,
                true_anomaly: hyperbolic_true_anomaly(ecc, e1),
                iterations,
            },
            None => {
                let (anomaly, iterations) =
                    recover(m, ecc, Regime::Hyperbolic, libm::asinh(m / ecc))?;
                NewtonM {
                    anomaly,
                    true_anomaly: hyperbolic_true_anomaly(ecc, anomaly),
                    iterations,
                }
            }
        })
    } else if (ecc - 1.0).abs() < SMALL {
        let s = 0.5 * (PI * 0.5 - libm::atan(1.5 * m));
        let w = libm::atan(libm::pow(libm::tan(s), 1.0 / 3.0));
        let mut e0 = 2.0 / libm::tan(2.0 * w);
        if !e0.is_finite() {
            // Once atan(1.5 M) is binary64 pi/2, from M near 3.87e15, s and w
            // are zero and Vallado's quotient is 2 / 0.
            e0 = barker_anomaly(m);
        }
        Ok(NewtonM {
            anomaly: e0,
            true_anomaly: 2.0 * libm::atan(e0),
            iterations: 0,
        })
    } else if ecc > SMALL {
        let mut e0 = if (0.0 > m && m > -PI) || m > PI {
            m - ecc
        } else {
            m + ecc
        };
        let step = |e: f64| e + (m - e + ecc * libm::sin(e)) / (1.0 - ecc * libm::cos(e));
        Ok(match iterate(&mut e0, step) {
            Some((e0, e1, iterations)) => NewtonM {
                anomaly: e0,
                true_anomaly: elliptic_true_anomaly(ecc, e1),
                iterations,
            },
            None => {
                let (anomaly, iterations) =
                    recover(m, ecc, Regime::Elliptic, elliptic_seed(m, ecc))?;
                NewtonM {
                    anomaly,
                    true_anomaly: elliptic_true_anomaly(ecc, anomaly),
                    iterations,
                }
            }
        })
    } else {
        Ok(NewtonM {
            anomaly: m,
            true_anomaly: m,
            iterations: 0,
        })
    }
}

/// The root of Barker's equation `D + D^3 / 3 = M`, `2 sinh(asinh(1.5 M) / 3)`,
/// since `2 sinh t + (2 sinh t)^3 / 3 = (2 / 3) sinh 3t`. Where `1.5 M`
/// overflows, `asinh(1.5 M)` is `ln 3 + ln M` to binary64 precision.
fn barker_anomaly(m: f64) -> f64 {
    let x = 1.5 * m;
    let t = if x.is_finite() {
        libm::asinh(x)
    } else {
        (libm::log(3.0) + libm::log(m.abs())).copysign(m)
    };
    2.0 * libm::sinh(t / 3.0)
}

/// Barker's mean anomaly `M = D + D^3 / 3`: `newtone`'s
/// `D + (1/3) pow(D, 3)` where `pow` is finite, and otherwise `D^3 / 3`
/// formed without the overflowing cube, infinite where `M` exceeds the
/// binary64 range.
///
/// `pow(D, 3)` overflows only from `|D|` near `cbrt(f64::MAX) = 5.6438e102`,
/// where `D` is below `1e-205` of `D^3 / 3`. With `a = |D| 2^-64`, exact,
/// `a^2` is an exact double word, and `DWTimesFP3` and `DWDivFP3` (the
/// double-word operations of [`near_asymptote_hyperbolic_anomaly`], within
/// `2u^2` and `3.5u^2` with `u = 2^-53`) give `a^3 / 3` within `5.6u^2` of it
/// relative to it. Their leading word is that double word rounded to nearest,
/// and scaling it by `2^192` is exact or overflows to infinity, exactly where
/// a value rounded to nearest with an unbounded exponent reaches `2^1024`.
/// The result is therefore within `(u + 6u^2) |M|` of `M`, and infinite only
/// where `M` is above `(2^1024 - 2^970) / (1 + 6u^2)`; `M` itself, rounded
/// to nearest, is infinite from `2^1024 - 2^970`. From `|D| = 2^342`, `D^3 / 3` exceeds
/// `2^1024`, and the result is infinite without the double-word steps,
/// whose `a^3` overflows from `|D|` near `2^405`.
fn barker_mean(d: f64) -> f64 {
    let cube = libm::pow(d, 3.0);
    if cube.is_finite() {
        return d + (1.0 / 3.0) * cube;
    }
    let a = libm::scalbn(d.abs(), -64);
    if a >= libm::scalbn(1.0, 278) {
        return f64::INFINITY.copysign(d);
    }
    let third = dw_div_fp(dw_times_fp(two_prod(a, a), a), 3.0);
    libm::scalbn(third.hi, 192).copysign(d)
}

/// The hyperbolic mean anomaly `M = e sinh(H) - H`: `newtone`'s
/// `ecc * sinh(H) - H` where the binary64 product is finite, and otherwise
/// `M` rounded to nearest, infinite where `M` is at or above the binary64
/// overflow threshold `2^1024 - 2^970`.
///
/// `sinh(H)` rounded, then multiplied by `e`, can overflow where `M` is
/// below the threshold, and stay finite where `M` is above it, by up to the
/// error of `sinh`. Where the product overflows, `sinh|H|` is above
/// `f64::MAX / e`, at least one, so `|H|` is above 0.88. From `|H|` of
/// 710.5, `e^|H| / 2` exceeds `2^1024.03`, so `sinh|H| - |H|`, and with it
/// `M`, exceeds the threshold. Below that, [`hyperbolic_mean_bounds`] bounds
/// `M` at doubling precision until both bounds, rounded to nearest, agree.
/// `M` is neither the threshold nor a binary64 midpoint: either would make
/// `sinh|H|` rational and `e^|H|` a root of a rational quadratic, while
/// `e^|H|` of a nonzero rational `|H|` is transcendental (Lindemann). As the
/// bounds close on `M` with the precision, the loop ends, and its result is
/// `M` rounded to nearest. `M` is odd in `H`.
///
/// The first evaluation, with 64 fraction bits, puts the bounds within about
/// `2^-60` of `M` relative to it, so a second one is taken only where `M`
/// lies about that close to the threshold or to a midpoint, as at
/// `H = 3.02953` and `e = 1.7420208635337014e307`, where `M` is `4.0e-20`
/// below the threshold relative to it.
fn hyperbolic_mean(ecc: f64, h: f64) -> f64 {
    let product = ecc * libm::sinh(h);
    if !product.is_infinite() {
        return product - h;
    }
    let x = h.abs();
    if x >= 710.5 {
        return f64::INFINITY.copysign(h);
    }
    let mut limbs = MEAN_START_LIMBS;
    loop {
        if let Some(mean) = hyperbolic_mean_bounds(ecc, x, limbs) {
            return mean.copysign(h);
        }
        limbs *= 2;
    }
}

/// `e sinh(x) - x` for `e > 1` and `x` in `(0.88, 710.5)`, rounded to
/// nearest, from bounds with `P = 64 n` fraction bits, or `None` where the
/// two bounds, rounded to nearest, differ.
///
/// `e` and `x` are exact in fixed point, as both are at least one half. Each
/// operation rounds the lower bound down and the upper bound up. `sinh x` is
/// the series `sum t_k`, `t_0 = x`, `t_k = t_(k-1) x^2 / (2k (2k + 1))`,
/// summed to the first `t_k` at `k >= x` whose upper bound is one unit of
/// `2^-P`. Every term is positive, so the partial sum of lower bounds is a
/// lower bound. From `k >= x`, each term is below a quarter of the one
/// before, so the omitted terms sum to under a third of a unit, and one unit
/// added to the partial sum of upper bounds makes an upper bound. As `e > 1`
/// and the lower sum exceeds `x` by about `t_1 > 0.11`, its product with `e`
/// does too, and both products less `x`, exactly, are positive bounds on
/// `M`. Rounding to nearest is monotone, so where the bounds rounded to
/// nearest agree, that binary64 is `M` rounded to nearest.
fn hyperbolic_mean_bounds(ecc: f64, x: f64, n: usize) -> Option<f64> {
    let e = fixed(ecc, n);
    let h = fixed(x, n);
    let square = big_mul(&h, &h);
    let square_lo = big_unscale(&square, n, false);
    let square_hi = big_unscale(&square, n, true);
    // t_(k-1) x^2 / m, rounded down, or up where `up` is set.
    let next = |term: &[u64], square: &[u64], m: u64, up: bool| {
        big_div_small(&big_unscale(&big_mul(term, square), n, up), m, up)
    };
    let (mut term_lo, mut term_hi) = (h.clone(), h.clone());
    let (mut sum_lo, mut sum_hi) = (h.clone(), h.clone());
    for k in 1_u64.. {
        let m = (2 * k) * (2 * k + 1);
        term_lo = next(&term_lo, &square_lo, m, false);
        term_hi = next(&term_hi, &square_hi, m, true);
        sum_lo = big_add(&sum_lo, &term_lo);
        sum_hi = big_add(&sum_hi, &term_hi);
        if k as f64 >= x && big_cmp(&term_hi, &[1]).is_le() {
            break;
        }
    }
    let sum_hi = big_add(&sum_hi, &[1]);
    let lower = big_sub(&big_unscale(&big_mul(&e, &sum_lo), n, false), &h);
    let upper = big_sub(&big_unscale(&big_mul(&e, &sum_hi), n, true), &h);
    let nearest = |x: &[u64]| {
        let (d, s) = big_to_scaled(x, n);
        libm::scalbn(d, s)
    };
    let mean = nearest(&lower);
    (mean == nearest(&upper)).then_some(mean)
}

/// Vallado's Newton loop: one step, then up to `MAX_ITER` more while
/// successive iterates differ by more than `1e-10`. Returns the last two
/// iterates and the step count, or `None` when the loop ends without meeting
/// its tolerance or on a non-finite iterate, which also ends Vallado's loop.
fn iterate(e0: &mut f64, step: impl Fn(f64) -> f64) -> Option<(f64, f64, usize)> {
    let mut e1 = step(*e0);
    let mut ktr = 1;
    while (e1 - *e0).abs() > SMALL && ktr <= MAX_ITER {
        *e0 = e1;
        e1 = step(*e0);
        ktr += 1;
    }
    ((e1 - *e0).abs() <= SMALL && e1.is_finite()).then_some((*e0, e1, ktr))
}

/// Residual tolerance of the recovery solve.
const RECOVERY_TOL_ABS: f64 = 1.0e-12;
const RECOVERY_TOL_REL: f64 = 1.0e-14;

/// Seed of the recovery solve for an elliptic mean anomaly in `[0, 2*pi)`.
fn elliptic_seed(mean: f64, ecc: f64) -> f64 {
    if ecc < 0.8 {
        mean + ecc * libm::sin(mean)
    } else {
        PI
    }
}

/// Halley iteration on Kepler's equation, taken only where Vallado's Newton
/// loop does not converge (a hyperbolic mean anomaly far from its seed
/// `M -/+ e`). Stops when the residual is within `1e-12 + 1e-14 |M|`.
fn recover(
    mean_anom: f64,
    ecc: f64,
    conic: Regime,
    seed: f64,
) -> Result<(f64, usize), AnomalyError> {
    let mut anomaly = seed;
    let tolerance = RECOVERY_TOL_ABS + RECOVERY_TOL_REL * mean_anom.abs();
    let mut residual = f64::NAN;

    for iterations in 1..=MAX_ITER {
        let (f, fp, fpp) = match conic {
            Regime::Hyperbolic => (
                ecc * libm::sinh(anomaly) - anomaly - mean_anom,
                ecc * libm::cosh(anomaly) - 1.0,
                ecc * libm::sinh(anomaly),
            ),
            _ => (
                anomaly - ecc * libm::sin(anomaly) - mean_anom,
                1.0 - ecc * libm::cos(anomaly),
                ecc * libm::sin(anomaly),
            ),
        };
        residual = f;
        if f.abs() <= tolerance {
            return Ok((anomaly, iterations));
        }

        let denom = 2.0 * fp * fp - f * fpp;
        let step = if denom.is_finite() && denom.abs() > f64::EPSILON {
            2.0 * f * fp / denom
        } else {
            f / fp
        };
        anomaly -= step;
    }

    Err(AnomalyError::NonConvergent {
        iterations: MAX_ITER,
        residual,
    })
}

/// True anomaly from an elliptic eccentric anomaly, as `newtonm` and
/// `newtone` form it.
fn elliptic_true_anomaly(ecc: f64, e: f64) -> f64 {
    let sinv = ((1.0 - ecc * ecc).sqrt() * libm::sin(e)) / (1.0 - ecc * libm::cos(e));
    let cosv = (libm::cos(e) - ecc) / (1.0 - ecc * libm::cos(e));
    libm::atan2(sinv, cosv)
}

/// True anomaly from a hyperbolic anomaly, as `newtonm` forms it.
///
/// Where `ecc * cosh(h)` or `sqrt(ecc^2 - 1) sinh(h)` overflows (from
/// `|h| = 710.48 - ln(ecc)`, or for any `h` once `ecc^2` overflows above
/// `1.34e154`), Vallado's sine and cosine are signed zeros, infinite or NaN,
/// and its `atan2` gives pi, pi/2 or NaN. The true anomaly there is the
/// half-angle form `2 atan(sqrt((e + 1) / (e - 1)) tanh(h / 2))`.
fn hyperbolic_true_anomaly(ecc: f64, h: f64) -> f64 {
    let sine = (ecc * ecc - 1.0).sqrt() * libm::sinh(h);
    let denominator = 1.0 - ecc * libm::cosh(h);
    if !(sine.is_finite() && denominator.is_finite()) {
        return 2.0 * libm::atan(((ecc + 1.0) / (ecc - 1.0)).sqrt() * libm::tanh(h / 2.0));
    }
    let sinv = -sine / denominator;
    let cosv = (libm::cosh(h) - ecc) / denominator;
    libm::atan2(sinv, cosv)
}

/// Vallado's `newtonnu`: eccentric and mean anomaly for a true anomaly, both
/// reduced by `fmod` for an elliptic or circular orbit and the mean anomaly
/// made non-negative. An open-orbit true anomaly is first wrapped to
/// `(-pi, pi]`. `newtonnu` also reduces the parabolic branch's Barker
/// anomalies when the eccentricity is below one, from `1 - 1e-10`; those are
/// not periodic and stay unreduced here.
///
/// Where the hyperbolic anomaly or mean anomaly is infinite or NaN, it is
/// replaced by the one formed from [`scaled_hyperbolic_anomaly`] where
/// `ecc^2` overflows and from [`near_asymptote_hyperbolic_anomaly`]
/// elsewhere, where `1 + e cos(nu)` evaluates to zero, and the mean anomaly
/// is [`hyperbolic_mean`] of it. The second is NaN beyond the asymptote, and
/// [`hyperbolic_mean`] is infinite where its binary64 product overflows and
/// its mean anomaly is at or above the binary64 overflow threshold; the
/// callers report both as errors.
fn newtonnu(ecc: f64, nu: f64) -> Result<(f64, f64), AnomalyError> {
    let (mut e0, mut m) = if ecc.abs() < SMALL {
        (nu, nu)
    } else if ecc < 1.0 - SMALL {
        let sine = ((1.0 - ecc * ecc).sqrt() * libm::sin(nu)) / (1.0 + ecc * libm::cos(nu));
        let cose = (ecc + libm::cos(nu)) / (1.0 + ecc * libm::cos(nu));
        let e0 = libm::atan2(sine, cose);
        (e0, e0 - ecc * libm::sin(e0))
    } else if ecc > 1.0 + SMALL {
        let limit = PI - libm::acos(1.0 / ecc);
        let nu = open_true_anomaly(nu, limit)?;
        let sine = ((ecc * ecc - 1.0).sqrt() * libm::sin(nu)) / (1.0 + ecc * libm::cos(nu));
        let e0 = libm::asinh(sine);
        let m = ecc * libm::sinh(e0) - e0;
        if e0.is_finite() && m.is_finite() {
            (e0, m)
        } else {
            // e^2 overflows above 1.34e154, or 1 + e cos(nu) evaluates to
            // zero a few ulps from the asymptote: the quotient is infinite or
            // NaN, and so is e sinh(H) - H.
            let h = if (ecc * ecc).is_finite() {
                near_asymptote_hyperbolic_anomaly(ecc, nu)
            } else {
                scaled_hyperbolic_anomaly(ecc, nu)
            };
            let e0 = if e0.is_finite() { e0 } else { h };
            let m = if m.is_finite() {
                m
            } else {
                hyperbolic_mean(ecc, h)
            };
            (e0, m)
        }
    } else {
        let nu = open_true_anomaly(nu, PI)?;
        let e0 = libm::tan(nu / 2.0);
        return Ok((e0, e0 + libm::pow(e0, 3.0) / 3.0));
    };
    if ecc < 1.0 {
        m %= TWO_PI;
        if m < 0.0 {
            m += TWO_PI;
        }
        e0 %= TWO_PI;
    }
    Ok((e0, m))
}

/// `pi` in three binary64 parts, the first binary64 `pi`; their sum is within
/// `1.2e-49` of `pi`.
const PI_PARTS: [f64; 3] = [
    PI,
    1.224_646_799_147_353_2e-16,
    -2.994_769_809_718_339_7e-33,
];

/// `2^-80`: [`near_asymptote_hyperbolic_anomaly`] takes its double-word
/// `1 + e cos(nu)` only where it exceeds this fraction of `e (1 - cos z)`,
/// and [`interval_denominator`] elsewhere.
const ASYMPTOTE_MARGIN: f64 = 8.271_806_125_530_277e-25;

/// Fraction limbs of the first fixed-point evaluation in
/// [`interval_denominator`]: 192 bits.
const INTERVAL_START_LIMBS: usize = 3;

/// Fraction limbs of the first fixed-point evaluation in
/// [`hyperbolic_mean`]: 64 bits.
const MEAN_START_LIMBS: usize = 1;

/// Nesting levels of the series in [`one_minus_cos`]: its first omitted term,
/// `z^36 / 36!`, is below `3.2e-35` of `1 - cos z` for `z` up to `pi/2`.
const ONE_MINUS_COS_LEVELS: usize = 17;

/// The hyperbolic anomaly of a hyperbolic true anomaly in `(-pi, pi]` where
/// the binary64 `1 + e cos(nu)` is zero: `asinh(sqrt(e^2 - 1) sin(nu) / D)`,
/// `newtonnu`'s quotient, with `D = 1 + e cos(nu)` evaluated in double-word
/// arithmetic, or, where that `D` is not above `2^-80 e (1 - cos z)`, bounded
/// by [`interval_denominator`]; NaN where `D` is negative, at or beyond the
/// asymptote.
///
/// [`newtonnu`] takes this form only at an `ecc` whose square is finite,
/// where its quotient and mean anomaly are infinite or NaN only where
/// `1 + e cos(nu)` evaluates to zero. The binary64 `e cos(nu)` is then exactly -1, so
/// `|nu| > pi/2`, and `z = pi - |nu|` lies in `(0, pi/2)`: binary64 `pi` less
/// `|nu|` is exact (Sterbenz), and adding the other two parts of `pi` leaves
/// `z` within `1.0001 u^2` of its value relative to it, with `u = 2^-53`, as
/// `z > 1.4e-5` from `ecc - 1 > 1e-10`. `D = 1 - e cos z` is
/// `e (1 - cos z) - (e - 1)`, `e - 1` exact as a double word, and both terms
/// are near `e - 1`; their binary64 difference is a few ulps or less, and
/// the double words below carry 106 bits.
///
/// The double-word operations are those of Joldes, Muller and Popescu, "Tight
/// and rigorous error bounds for basic building blocks of double-word
/// arithmetic" (2017), with a correctly rounded `fma`: `DWPlusFP` within
/// `2u^2`, `AccurateDWPlusDW` within `3u^2` (plus `13u^3`), `DWTimesFP3`
/// within `2u^2`, and `DWTimesDW3` and `DWDivFP3` within `5u^2` and
/// `3.5u^2`. [`one_minus_cos`] is within `17.1u^2` of `1 - cos z` relative to
/// it; `e` times it adds `2u^2`, and the difference `3u^2` of `D`, so the
/// double-word `D` is within `20u^2 (e (1 - cos z) / D) + 3u^2` of `D`
/// relative to it. Above the margin that is below `3e-7`, and `nu` is inside
/// the asymptote. The square root of `(e - 1)(e + 1)` is within `2.5u`,
/// `sin` of the leading part of `z` within `3.02u`, and the product, the
/// leading part of `D` and the quotient add `3u`: with the error of `D`, the
/// quotient is within `rho = 20u^2 (e (1 - cos z) / D) + 3u^2 + 9u`
/// relative to it, which moves `asinh` by at most `rho / (1 - rho)` before
/// its own two ulps.
///
/// Below the margin, `D = d 2^s` from [`interval_denominator`] is within
/// `1.0000001u` of `D` relative to it, so `w = 2 n / d`, with `n` the
/// numerator above, is within `8.6u` of `2 q 2^s` relative to it, and `H` is
/// taken as `ln w - s ln 2`. With `q` above `2^80`, `asinh(q)` exceeds
/// `ln(2q)` by less than `1 / (4 q^2)`. `ln w` is within `8.7u` of
/// `ln(2q) + s ln 2`, `log` adds one ulp, at most `2u |ln w|`, `s ln 2` is
/// within `1.2u |s|` from the rounding of `ln 2` and the product, and the
/// difference adds `u |H|`. As `|s| ln 2` is at most `|H| + |ln w|` and
/// `8.7u`, and `D` is positive at `|nu| > pi/2` only for `e` below `6.2e15`,
/// `n` lies between `2e-10` and `6.2e15` and `|ln w|` is at most 37.1: `H`
/// is within `1.7e-14 + 3.1e-16 |H|`.
fn near_asymptote_hyperbolic_anomaly(ecc: f64, nu: f64) -> f64 {
    let z = {
        let head = two_sum(PI_PARTS[0] - nu.abs(), PI_PARTS[1]);
        fast_two_sum(head.hi, head.lo + PI_PARTS[2])
    };
    let numerator = ((ecc - 1.0) * (ecc + 1.0)).sqrt() * libm::sin(z.hi);
    let scaled = dw_times_fp(one_minus_cos(z), ecc);
    let denominator = dw_plus_dw(scaled, two_sum(ecc, -1.0).neg());
    let h = if denominator.hi > ASYMPTOTE_MARGIN * scaled.hi {
        libm::asinh(numerator / denominator.hi)
    } else if let Some((d, s)) = interval_denominator(ecc, nu) {
        libm::log(2.0 * numerator / d) - f64::from(s) * std::f64::consts::LN_2
    } else {
        return f64::NAN;
    };
    h.copysign(nu)
}

/// `D = 1 + e cos(nu)` for `e > 1` and `|nu|` in `(pi/2, pi)`, as `(d, s)`
/// with `d` in `[1, 2]` and `d 2^s` within `1.0000001u` of `D` relative to
/// it, `u = 2^-53`, where `D` is positive; `None` where it is negative.
///
/// `D` is bounded in fixed point with `P = 64 n` fraction bits, each
/// operation rounding the lower bound down and the upper bound up. `e` and
/// `|nu|` are exact there, as both are at least one. `cos|nu|` is the series
/// `sum (-1)^k t_k`, `t_0 = 1`, `t_k = t_(k-1) nu^2 / ((2k - 1) 2k)`, summed
/// to the first `t_k` past `k = 1` whose upper bound is one unit of `2^-P`.
/// The terms decrease past `k = 1`, as `nu^2 < 12`, so the rest of the
/// alternating series is within one unit. Where the bounds on `D` do not
/// share a sign, or their width exceeds `2^-106` of the lower bound (by bit
/// length), `n` doubles. The width falls about as `2^-P` times the number of
/// terms, and `D` is not zero: `cos(nu)` of a nonzero rational `nu` is
/// transcendental (Lindemann), so it is not `-1/e`. The loop therefore ends,
/// and the lower bound, rounded to binary64, is `d 2^s`.
fn interval_denominator(ecc: f64, nu: f64) -> Option<(f64, i32)> {
    let mut limbs = INTERVAL_START_LIMBS;
    loop {
        if let Some(denominator) = denominator_bounds(ecc, nu.abs(), limbs) {
            return denominator;
        }
        limbs *= 2;
    }
}

/// One evaluation of [`interval_denominator`] with `64 n` fraction bits:
/// `None` where the bounds do not resolve `D`.
fn denominator_bounds(ecc: f64, nu: f64, n: usize) -> Option<Option<(f64, i32)>> {
    let one = fixed(1.0, n);
    let e = fixed(ecc, n);
    let x = fixed(nu, n);
    let square = big_mul(&x, &x);
    let square_lo = big_unscale(&square, n, false);
    let square_hi = big_unscale(&square, n, true);
    // t_(k-1) nu^2 / m, rounded down, or up where `up` is set.
    let next = |term: &[u64], square: &[u64], m: u64, up: bool| {
        big_div_small(&big_unscale(&big_mul(term, square), n, up), m, up)
    };
    let (mut term_lo, mut term_hi) = (one.clone(), one.clone());
    let (mut even_lo, mut even_hi) = (one.clone(), one.clone());
    let (mut odd_lo, mut odd_hi) = (Vec::new(), Vec::new());
    for k in 1_u64.. {
        let m = (2 * k - 1) * (2 * k);
        term_lo = next(&term_lo, &square_lo, m, false);
        term_hi = next(&term_hi, &square_hi, m, true);
        let (lo, hi) = if k % 2 == 1 {
            (&mut odd_lo, &mut odd_hi)
        } else {
            (&mut even_lo, &mut even_hi)
        };
        *lo = big_add(lo, &term_lo);
        *hi = big_add(hi, &term_hi);
        if k >= 2 && big_cmp(&term_hi, &[1]).is_le() {
            break;
        }
    }
    // cos|nu| lies in [even_lo - odd_hi - 1, even_hi + 1 - odd_lo] units, and
    // D = (1 + e even) - e odd.
    let product = |x: &[u64], up: bool| big_unscale(&big_mul(&e, x), n, up);
    let positive_lo = big_add(&one, &product(&even_lo, false));
    let positive_hi = big_add(&one, &product(&big_add(&even_hi, &[1]), true));
    let negative_lo = product(&odd_lo, false);
    let negative_hi = product(&big_add(&odd_hi, &[1]), true);
    if big_cmp(&positive_hi, &negative_lo).is_lt() {
        return Some(None);
    }
    if big_cmp(&positive_lo, &negative_hi).is_le() {
        return None;
    }
    let lower = big_sub(&positive_lo, &negative_hi);
    let width = big_sub(
        &big_add(&positive_hi, &negative_hi),
        &big_add(&positive_lo, &negative_lo),
    );
    if big_bits(&width) + 107 > big_bits(&lower) {
        return None;
    }
    Some(Some(big_to_scaled(&lower, n)))
}

/// `x 2^(64 n)` for a binary64 `x` at least one half, as little-endian limbs.
fn fixed(x: f64, n: usize) -> Vec<u64> {
    let bits = x.to_bits();
    let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
    // x = mantissa 2^(biased exponent - 1075), and the exponent is at least 1022.
    let shift = ((bits >> 52) & 0x7ff) as usize + 64 * n - 1075;
    let (index, offset) = (shift / 64, shift % 64);
    let mut limbs = vec![0; index + 2];
    limbs[index] = mantissa << offset;
    if offset > 0 {
        limbs[index + 1] = mantissa >> (64 - offset);
    }
    big_trim(limbs)
}

/// Drop the most significant zero limbs.
fn big_trim(mut x: Vec<u64>) -> Vec<u64> {
    while x.last() == Some(&0) {
        x.pop();
    }
    x
}

fn big_cmp(a: &[u64], b: &[u64]) -> core::cmp::Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

fn big_bits(x: &[u64]) -> usize {
    x.last()
        .map_or(0, |&top| 64 * x.len() - top.leading_zeros() as usize)
}

fn big_add(a: &[u64], b: &[u64]) -> Vec<u64> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut sum = Vec::with_capacity(long.len() + 1);
    let mut carry = false;
    for (i, &x) in long.iter().enumerate() {
        let (s, c1) = x.overflowing_add(short.get(i).copied().unwrap_or(0));
        let (s, c2) = s.overflowing_add(u64::from(carry));
        sum.push(s);
        carry = c1 || c2;
    }
    if carry {
        sum.push(1);
    }
    sum
}

/// `a - b` for `a >= b`.
fn big_sub(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut difference = Vec::with_capacity(a.len());
    let mut borrow = false;
    for (i, &x) in a.iter().enumerate() {
        let (d, b1) = x.overflowing_sub(b.get(i).copied().unwrap_or(0));
        let (d, b2) = d.overflowing_sub(u64::from(borrow));
        difference.push(d);
        borrow = b1 || b2;
    }
    big_trim(difference)
}

fn big_mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut product = vec![0; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0_u128;
        for (j, &y) in b.iter().enumerate() {
            let t = u128::from(x) * u128::from(y) + u128::from(product[i + j]) + carry;
            product[i + j] = t as u64;
            carry = t >> 64;
        }
        product[i + b.len()] = carry as u64;
    }
    big_trim(product)
}

/// `x / 2^(64 n)`, rounded down, or up where `up` is set.
fn big_unscale(x: &[u64], n: usize, up: bool) -> Vec<u64> {
    let kept = x.get(n..).unwrap_or(&[]);
    if up && x.iter().take(n).any(|&limb| limb != 0) {
        big_add(kept, &[1])
    } else {
        kept.to_vec()
    }
}

/// `x / m`, rounded down, or up where `up` is set.
fn big_div_small(x: &[u64], m: u64, up: bool) -> Vec<u64> {
    let mut quotient = vec![0; x.len()];
    let mut remainder = 0_u128;
    for (q, &limb) in quotient.iter_mut().zip(x).rev() {
        let current = (remainder << 64) | u128::from(limb);
        *q = (current / u128::from(m)) as u64;
        remainder = current % u128::from(m);
    }
    let quotient = big_trim(quotient);
    if up && remainder != 0 {
        big_add(&quotient, &[1])
    } else {
        quotient
    }
}

/// A positive `x 2^-(64 n)` as `(d, s)`: `d` in `[1, 2]` is its leading 64
/// bits, with a sticky bit for the rest, rounded to binary64, and `s` its
/// exponent.
fn big_to_scaled(x: &[u64], n: usize) -> (f64, i32) {
    let length = big_bits(x);
    let top = if length <= 64 {
        x[0] << (64 - length)
    } else {
        let shift = length - 64;
        let (index, offset) = (shift / 64, shift % 64);
        let mut top = x[index] >> offset;
        let mut rest = x[..index].iter().any(|&limb| limb != 0);
        if offset > 0 {
            top |= x[index + 1] << (64 - offset);
            rest |= x[index] << (64 - offset) != 0;
        }
        top | u64::from(rest)
    };
    let exponent = length as i64 - 1 - 64 * n as i64;
    (libm::scalbn(top as f64, -63), exponent as i32)
}

/// `1 - cos z` for a double word `z` in `(0, pi/2]`: the series
/// `z^2/2! - z^4/4! + ...` to `z^34/34!`, nested as
/// `(z^2/2)(1 - z^2/(3*4) (1 - z^2/(5*6) (1 - ...)))`.
///
/// Each nested factor `S_j = 1 - (z^2 / m_j) S_(j+1)`, with
/// `m_j = (2j + 1)(2j + 2)`, lies in `[0.79, 1]`, and the product and quotient
/// that form `(z^2 / m_j) S_(j+1)` add `8.5u^2` to the error of `S_(j+1)`
/// before the sum adds `2u^2`. As `(z^2 / m_j) / (1 - z^2 / m_j)` is at most
/// 0.259, 0.090 and 0.047 for `j` = 1, 2 and 3 and 0.029 beyond, `S_j` is
/// within `2.32u^2` for `j >= 4` and `4.98u^2` for `j = 1`. The last product adds
/// `5u^2`, the omitted terms `0.003u^2`, and the square `z^2` is within
/// `7.01u^2`, which moves `1 - cos z` no more, relative to it, since
/// `(z / 2) cot(z / 2) <= 1`: `17.1u^2` with the second-order terms.
fn one_minus_cos(z: DoubleWord) -> DoubleWord {
    let z2 = dw_times_dw(z, z);
    let mut nested = DoubleWord { hi: 1.0, lo: 0.0 };
    for j in (1..ONE_MINUS_COS_LEVELS).rev() {
        let m = ((2 * j + 1) * (2 * j + 2)) as f64;
        nested = dw_plus_fp(dw_div_fp(dw_times_dw(z2, nested), m).neg(), 1.0);
    }
    let c = dw_times_dw(z2, nested);
    DoubleWord {
        hi: 0.5 * c.hi,
        lo: 0.5 * c.lo,
    }
}

/// An unevaluated sum `hi + lo` with `|lo|` at most half an ulp of `hi`.
#[derive(Debug, Clone, Copy)]
struct DoubleWord {
    hi: f64,
    lo: f64,
}

impl DoubleWord {
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

/// `2Sum`: `a + b` exactly.
fn two_sum(a: f64, b: f64) -> DoubleWord {
    let hi = a + b;
    let b_virtual = hi - a;
    let a_virtual = hi - b_virtual;
    DoubleWord {
        hi,
        lo: (a - a_virtual) + (b - b_virtual),
    }
}

/// `Fast2Sum`: `a + b` exactly where `|a| >= |b|`.
fn fast_two_sum(a: f64, b: f64) -> DoubleWord {
    let hi = a + b;
    DoubleWord {
        hi,
        lo: b - (hi - a),
    }
}

/// `Fast2Mult`: `a * b` exactly, with a correctly rounded `fma`.
fn two_prod(a: f64, b: f64) -> DoubleWord {
    let hi = a * b;
    DoubleWord {
        hi,
        lo: libm::fma(a, b, -hi),
    }
}

/// `DWPlusFP` (Algorithm 4).
fn dw_plus_fp(x: DoubleWord, y: f64) -> DoubleWord {
    let s = two_sum(x.hi, y);
    fast_two_sum(s.hi, x.lo + s.lo)
}

/// `AccurateDWPlusDW` (Algorithm 6).
fn dw_plus_dw(x: DoubleWord, y: DoubleWord) -> DoubleWord {
    let s = two_sum(x.hi, y.hi);
    let t = two_sum(x.lo, y.lo);
    let v = fast_two_sum(s.hi, s.lo + t.hi);
    fast_two_sum(v.hi, t.lo + v.lo)
}

/// `DWTimesFP3` (Algorithm 9).
fn dw_times_fp(x: DoubleWord, y: f64) -> DoubleWord {
    let c = two_prod(x.hi, y);
    fast_two_sum(c.hi, libm::fma(x.lo, y, c.lo))
}

/// `DWTimesDW3` (Algorithm 12).
fn dw_times_dw(x: DoubleWord, y: DoubleWord) -> DoubleWord {
    let c = two_prod(x.hi, y.hi);
    let low = libm::fma(x.lo, y.hi, libm::fma(x.hi, y.lo, x.lo * y.lo));
    fast_two_sum(c.hi, c.lo + low)
}

/// `DWDivFP3` (Algorithm 15).
fn dw_div_fp(x: DoubleWord, y: f64) -> DoubleWord {
    let hi = x.hi / y;
    let p = two_prod(hi, y);
    let remainder = ((x.hi - p.hi) - p.lo) + x.lo;
    fast_two_sum(hi, remainder / y)
}

/// The hyperbolic anomaly of a hyperbolic true anomaly inside Vallado's limit
/// where `ecc^2` overflows, above `1.34e154`:
/// `asinh(sqrt(1 - 1/e^2) sin(nu) / (1/e + cos(nu)))`, `newtonnu`'s quotient
/// with `e` divided out of its numerator and denominator.
///
/// Vallado's limit `pi - acos(1 / e)` is binary64 `pi/2` there, below `pi/2`,
/// so every accepted `nu` has `cos(nu)` above `2.8e-16`; `1/e` is below
/// `7.5e-155`, so the denominator's two terms are positive and the square
/// root is one. With `u = 2^-53` and `sin` and `cos` within one ulp, the
/// quotient is within `6.5u` of its exact value relative to it, and `H`
/// within `7u` plus `asinh`'s own error.
fn scaled_hyperbolic_anomaly(ecc: f64, nu: f64) -> f64 {
    let r = 1.0 / ecc;
    libm::asinh(((1.0 - r * r).sqrt() * libm::sin(nu)) / (r + libm::cos(nu)))
}

/// Wrap an open-orbit true anomaly to `(-pi, pi]`, leaving one already there
/// unchanged and shifting one within a further turn by `2*pi` exactly, and
/// reject it at or beyond `limit`.
fn open_true_anomaly(true_anom: f64, limit: f64) -> Result<f64, AnomalyError> {
    let nu = if true_anom > -PI && true_anom <= PI {
        true_anom
    } else if true_anom > PI && true_anom <= 3.0 * PI {
        true_anom - TWO_PI
    } else if (-3.0 * PI..=-PI).contains(&true_anom) {
        true_anom + TWO_PI
    } else {
        wrap_to_pi(true_anom)
    };
    if nu.abs() < limit {
        Ok(nu)
    } else {
        Err(AnomalyError::BeyondAsymptote {
            nu: true_anom,
            limit,
        })
    }
}

/// NumPy's `mod(x, 2*pi)`: `fmod`, shifted by `2*pi` when negative, with a
/// zero remainder returned as `+0`.
pub(crate) fn reduce_angle(x: f64) -> f64 {
    let r = x % TWO_PI;
    if r == 0.0 {
        0.0
    } else if r < 0.0 {
        r + TWO_PI
    } else {
        r
    }
}

fn validate_propagation_inputs(
    elements: &ClassicalElements,
    mu: f64,
    dt: f64,
) -> Result<(), AnomalyError> {
    check_finite(mu, "mu")?;
    if mu <= 0.0 {
        return Err(AnomalyError::NonPositiveMu);
    }
    check_finite(dt, "dt")?;
    validate_ecc(elements.ecc)?;
    check_finite(elements.p, "p")?;
    if elements.p <= 0.0 {
        return Err(AnomalyError::NonPositiveSemiLatus);
    }
    check_finite(elements.incl, "incl")?;

    match regime(elements.ecc) {
        Regime::Elliptic => {
            if !elements.a.is_finite() || elements.a <= 0.0 {
                return Err(AnomalyError::InconsistentElements { field: "a" });
            }
        }
        Regime::Parabolic => {}
        Regime::Hyperbolic => {
            if !elements.a.is_finite() || elements.a >= 0.0 {
                return Err(AnomalyError::InconsistentElements { field: "a" });
            }
        }
    }

    validate_orbit_type_fields(elements)
}

fn validate_orbit_type_fields(elements: &ClassicalElements) -> Result<(), AnomalyError> {
    let equatorial = is_equatorial(elements.incl);

    match elements.orbit_type {
        OrbitType::EllipticalInclined => {
            check_finite(elements.raan, "raan")?;
            check_finite(elements.argp, "argp")?;
            check_finite(elements.nu, "nu")?;
            require_eccentric(elements.ecc)?;
            require_inclined(equatorial)?;
        }
        OrbitType::EllipticalEquatorial => {
            check_finite(elements.lonper, "lonper")?;
            check_finite(elements.nu, "nu")?;
            require_eccentric(elements.ecc)?;
            require_equatorial(equatorial)?;
        }
        OrbitType::CircularInclined => {
            check_finite(elements.raan, "raan")?;
            check_finite(elements.arglat, "arglat")?;
            require_circular(elements.ecc)?;
            require_inclined(equatorial)?;
        }
        OrbitType::CircularEquatorial => {
            check_finite(elements.truelon, "truelon")?;
            require_circular(elements.ecc)?;
            require_equatorial(equatorial)?;
        }
    }

    Ok(())
}

fn require_eccentric(ecc: f64) -> Result<(), AnomalyError> {
    if ecc >= SMALL {
        Ok(())
    } else {
        Err(AnomalyError::InconsistentElements { field: "ecc" })
    }
}

fn require_circular(ecc: f64) -> Result<(), AnomalyError> {
    if ecc < SMALL {
        Ok(())
    } else {
        Err(AnomalyError::InconsistentElements { field: "ecc" })
    }
}

fn require_equatorial(equatorial: bool) -> Result<(), AnomalyError> {
    if equatorial {
        Ok(())
    } else {
        Err(AnomalyError::InconsistentElements { field: "incl" })
    }
}

fn require_inclined(equatorial: bool) -> Result<(), AnomalyError> {
    if !equatorial {
        Ok(())
    } else {
        Err(AnomalyError::InconsistentElements { field: "incl" })
    }
}

fn validate_ecc(ecc: f64) -> Result<(), AnomalyError> {
    check_finite(ecc, "ecc")?;
    if ecc < 0.0 {
        Err(AnomalyError::NegativeEccentricity)
    } else {
        Ok(())
    }
}

fn check_finite(value: f64, field: &'static str) -> Result<(), AnomalyError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(AnomalyError::NonFinite { field })
    }
}

/// The conic regime `newtonm` selects.
fn regime(ecc: f64) -> Regime {
    if ecc - 1.0 > SMALL {
        Regime::Hyperbolic
    } else if (ecc - 1.0).abs() < SMALL {
        Regime::Parabolic
    } else {
        Regime::Elliptic
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEG: f64 = std::f64::consts::PI / 180.0;

    fn assert_close(got: f64, want: f64, tol: f64, label: &str) {
        assert!(
            (got - want).abs() <= tol,
            "{label}: got {got}, want {want}, diff {}",
            (got - want).abs()
        );
    }

    fn assert_angle_close(got: f64, want: f64, tol: f64, label: &str) {
        let diff = wrap_to_pi(got - want).abs();
        assert!(diff <= tol, "{label}: got {got}, want {want}, diff {diff}");
    }

    #[test]
    fn vallado_example_2_1_elliptic_kepler() {
        // Vallado 2022 Example 2-1, KepEqtnE: M = 235.4 deg, e = 0.4,
        // E = 220.512074 deg.
        let eccentric = mean_to_eccentric(235.4 * DEG, 0.4).unwrap();
        assert_close(eccentric, 220.512074 * DEG, 1.0e-6, "E");
    }

    #[test]
    fn elliptic_round_trips_across_grid() {
        let eccs = [
            0.0,
            1.0e-9,
            0.01,
            0.1,
            0.3,
            0.5,
            0.7,
            0.9,
            0.99,
            1.0 - 1.0e-6,
        ];

        // newtonm returns the iterate before a last step of at most 1e-10, so
        // E is within about 1e-10 and M = E - e sin E within (1 + e) 1e-10.
        let mean_tol = 2.0e-10;
        for ecc in eccs {
            for step in 0..24 {
                let mean = step as f64 * crate::astro::math::TWO_PI / 24.0;
                let eccentric = mean_to_eccentric(mean, ecc).unwrap();
                let true_anom = eccentric_to_true(eccentric, ecc).unwrap();

                assert_angle_close(
                    eccentric_to_mean(eccentric, ecc).unwrap(),
                    mean,
                    mean_tol,
                    "M",
                );
                // Vallado's sqrt(1 - e*e) carries a relative error of about
                // eps / (1 - e^2), once each way.
                assert_angle_close(
                    true_to_eccentric(true_anom, ecc).unwrap(),
                    eccentric,
                    1.0e-11 + 4.0 * f64::EPSILON / (1.0 - ecc * ecc),
                    "E",
                );
                assert_angle_close(
                    true_to_mean(true_anom, ecc).unwrap(),
                    mean,
                    mean_tol,
                    "M true",
                );

                let solution = solve_kepler(mean, ecc).unwrap();
                let residual = wrap_to_pi(eccentric_to_mean(solution.anomaly, ecc).unwrap() - mean);
                assert!(solution.iterations <= MAX_ITER + 1);
                assert!(residual.abs() <= mean_tol);
            }
        }
    }

    #[test]
    fn hyperbolic_round_trips_across_grid() {
        let eccs = [1.0 + 1.0e-4, 1.1, 1.5, 2.4, 5.0];
        let means = [-10.0, -3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, 10.0];

        for ecc in eccs {
            for mean in means {
                let hyper = mean_to_eccentric(mean, ecc).unwrap();
                let true_anom = eccentric_to_true(hyper, ecc).unwrap();
                let mean_back = eccentric_to_mean(hyper, ecc).unwrap();
                let hyper_back = true_to_eccentric(true_anom, ecc).unwrap();
                let mean_from_true = true_to_mean(true_anom, ecc).unwrap();

                let scale = 1.0_f64.max(mean.abs());
                assert!((mean_back - mean).abs() <= 1.0e-9 * scale);
                assert!((hyper_back - hyper).abs() <= 1.0e-9 * 1.0_f64.max(hyper.abs()));
                assert!((mean_from_true - mean).abs() <= 1.0e-9 * scale);

                // The last newtonm step is at most 1e-10, so the residual is
                // within that times the slope e cosh H - 1, doubled for arithmetic error.
                let solution = solve_kepler(mean, ecc).unwrap();
                let residual = ecc * libm::sinh(solution.anomaly) - solution.anomaly - mean;
                let slope = ecc * libm::cosh(solution.anomaly) - 1.0;
                assert!(solution.iterations <= MAX_ITER + 1);
                assert!(residual.abs() <= 2.0e-10 * slope.max(1.0));
            }
        }
    }

    #[test]
    fn parabolic_barker_round_trips_wide_signed_range() {
        for step in 0..24 {
            if step == 12 {
                continue;
            }
            let true_anom = step as f64 * crate::astro::math::TWO_PI / 24.0;
            let d = true_to_eccentric(true_anom, 1.0).unwrap();
            let mean = eccentric_to_mean(d, 1.0).unwrap();
            let d_back = mean_to_eccentric(mean, 1.0).unwrap();
            let true_back = mean_to_true(mean, 1.0).unwrap();

            assert!((d_back - d).abs() <= 1.0e-11 * 1.0_f64.max(d.abs()));
            assert_angle_close(true_back, true_anom, 1.0e-11, "parabolic true");
        }

        let means = [-1.0e6, -10.0, -0.1, 0.0, 0.1, 10.0, 1.0e6];

        for mean in means {
            let d = mean_to_eccentric(mean, 1.0).unwrap();
            let true_anom = eccentric_to_true(d, 1.0).unwrap();
            let d_back = true_to_eccentric(true_anom, 1.0).unwrap();
            let mean_back = true_to_mean(true_anom, 1.0).unwrap();

            assert!((d_back - d).abs() <= 1.0e-11 * 1.0_f64.max(d.abs()));
            assert!((mean_back - mean).abs() <= 1.0e-9 * 1.0_f64.max(mean.abs()));
            assert_eq!(solve_kepler(mean, 1.0).unwrap().iterations, 0);
        }
    }

    #[test]
    fn large_elliptic_mean_anomaly_is_reduced() {
        let baseline = mean_to_eccentric(1.3, 0.7).unwrap();
        let many_revs = mean_to_eccentric(100.0 * crate::astro::math::TWO_PI + 1.3, 0.7).unwrap();
        assert_angle_close(many_revs, baseline, 1.0e-12, "large M");
    }

    #[test]
    fn degenerate_circular_anomalies_match() {
        let mean = 5.8;
        assert_angle_close(mean_to_eccentric(mean, 0.0).unwrap(), mean, 1.0e-14, "E");
        assert_angle_close(mean_to_true(mean, 0.0).unwrap(), mean, 1.0e-14, "nu");
        assert_angle_close(true_to_mean(mean, 0.0).unwrap(), mean, 1.0e-14, "M");
    }

    #[test]
    fn true_anomaly_at_or_beyond_open_asymptote_is_rejected() {
        assert!(matches!(
            true_to_eccentric(PI, 1.0),
            Err(AnomalyError::BeyondAsymptote { .. })
        ));

        let ecc = 1.5;
        let limit = libm::acos(-1.0_f64 / ecc);
        assert!(matches!(
            true_to_eccentric(limit, ecc),
            Err(AnomalyError::BeyondAsymptote { .. })
        ));
        assert!(matches!(
            true_to_mean(limit + 1.0e-3, ecc),
            Err(AnomalyError::BeyondAsymptote { .. })
        ));
    }

    #[test]
    fn scalar_error_paths_are_distinct() {
        assert_eq!(
            mean_to_eccentric(f64::NAN, 0.1),
            Err(AnomalyError::NonFinite { field: "mean_anom" })
        );
        assert_eq!(
            mean_to_eccentric(0.0, f64::INFINITY),
            Err(AnomalyError::NonFinite { field: "ecc" })
        );
        assert_eq!(
            mean_to_eccentric(0.0, -0.1),
            Err(AnomalyError::NegativeEccentricity)
        );
    }

    #[test]
    fn propagated_mean_anomaly_beyond_binary64_range_is_non_finite() {
        // A semi-latus rectum near 1e-3 km gives a mean motion near 2e7 rad/s
        // (4e7 for Barker's parabolic rate), so steps of 1e302 s and 1e305 s
        // carry the mean anomaly past f64::MAX.
        let mu = 398600.4418;
        for (p, ecc, dt) in [
            (9.9e-4, 0.1, 1.0e302),
            (3.0e-3, 2.0, 1.0e305),
            (1.0e-3, 1.0, 1.0e305),
            (1.0e-3, 1.0, -1.0e305),
        ] {
            let elements = ClassicalElements::new(p, ecc, 0.5, 0.25, 0.75, 1.0);
            assert_eq!(
                propagate_kepler(&elements, mu, dt).err(),
                Some(AnomalyError::NonFinite { field: "mean_anom" }),
                "ecc {ecc}, dt {dt:e}"
            );
        }

        // 2.4e-15 rad inside the asymptote, newtonnu's mean anomaly is NaN;
        // the recovered mean anomaly near 5.9e12 advances.
        let near = ClassicalElements::new(7000.0, 1.0001, 0.5, 0.25, 0.75, 3.1274511071837074);
        let out = propagate_kepler(&near, mu, 10.0).unwrap();
        assert!(out.nu.is_finite(), "nu {}", out.nu);
    }

    #[test]
    fn mean_anomaly_beyond_binary64_range_is_non_finite() {
        // e sinh(H) overflows from |H| near 710.48 - ln(e), and D + D^3 / 3
        // from |D| near cbrt(3 f64::MAX) = 8.1398e102. For the last binary64
        // D below that, 8.139772587397598e102, D + D^3 / 3 is 2.9e-16 below
        // 2^1024 - 2^970, from which a value rounded to nearest is infinite,
        // relative to it; for the next, it is 7.3e-17 above (mpmath). From 2^342 the
        // result is infinite without the double-word steps.
        let overflow = Err(AnomalyError::NonFinite { field: "mean_anom" });
        for (anomaly, ecc) in [
            (709.8, 2.0),
            (-711.0, 2.0),
            (1.0e5, 1.5),
            (688.0, 1.0e10),
            (8.139772587397599e102, 1.0),
            (-8.139772587397599e102, 1.0),
            (8.958978968711217e102, 1.0),
            (1.0e103, 1.0),
            (-1.0e103, 1.0),
            (-1.0e300, 1.0),
        ] {
            assert_eq!(
                eccentric_to_mean(anomaly, ecc),
                overflow,
                "ecc {ecc:e}, anomaly {anomaly:e}"
            );
        }
        assert!(eccentric_to_mean(709.0, 2.0).unwrap().is_finite());
        assert!(eccentric_to_mean(5.0e102, 1.0).unwrap().is_finite());
        // pow(D, 3) overflows from |D| near 5.6438e102; between there and
        // that limit the mean anomaly is finite and odd in D.
        for d in [5.7e102, 7.0e102, 8.1e102, 8.139772587397598e102] {
            let mean = eccentric_to_mean(d, 1.0).unwrap();
            assert!(mean.is_finite() && mean > 0.0, "D {d:e}: {mean:e}");
            assert_eq!(eccentric_to_mean(-d, 1.0), Ok(-mean), "D {d:e}");
        }
        // That mean anomaly lies 0.15 ulp from 1.7976931348623153e308 (mpmath),
        // and the result is a value within 5.6u^2 of it, rounded to nearest.
        assert_eq!(
            eccentric_to_mean(8.139772587397598e102, 1.0),
            Ok(1.7976931348623153e308)
        );

        // At e = 1e300 and the largest true anomaly inside Vallado's limit,
        // H is 36.49 and e sinh(H) - H near 3.5e315: true_to_mean and
        // eccentric_to_mean refuse the same mean anomaly.
        let (ecc, nu) = (1.0e300, 1.5707963267948963);
        let hyperbolic = true_to_eccentric(nu, ecc).unwrap();
        assert_eq!(true_to_mean(nu, ecc), overflow);
        assert_eq!(eccentric_to_mean(hyperbolic, ecc), overflow);
    }

    #[test]
    fn hyperbolic_mean_anomaly_below_the_binary64_threshold_is_finite() {
        // The binary64 ecc * sinh(H) overflows at each of these, but e sinh(H) - H
        // lies 4.8e-17, 1.6e-17 and 4.0e-20 below 2^1024 - 2^970, relative to it,
        // and is f64::MAX rounded to nearest (mpmath).
        for (anomaly, ecc) in [
            (709.901, 1.776881877445065),
            (709.9005, 1.7777705405310242),
            (3.02953, 1.7420208635337014e307),
        ] {
            assert!((ecc * libm::sinh(anomaly)).is_infinite(), "ecc {ecc:e}");
            assert_eq!(eccentric_to_mean(anomaly, ecc), Ok(f64::MAX), "ecc {ecc:e}");
            assert_eq!(
                eccentric_to_mean(-anomaly, ecc),
                Ok(-f64::MAX),
                "ecc {ecc:e}"
            );
        }
        // 1.3e-19 above the threshold, the mean anomaly is out of range. This and
        // the last row above are undecided at 64 fraction bits, and decided at
        // 128.
        let (anomaly, ecc) = (1.176134, 1.2256936930362905e308);
        assert_eq!(
            eccentric_to_mean(anomaly, ecc),
            Err(AnomalyError::NonFinite { field: "mean_anom" })
        );
        assert_eq!(hyperbolic_mean_bounds(ecc, anomaly, 1), None);
        assert_eq!(hyperbolic_mean_bounds(ecc, anomaly, 2), Some(f64::INFINITY));
        let (anomaly, ecc) = (3.02953, 1.7420208635337014e307);
        assert_eq!(hyperbolic_mean_bounds(ecc, anomaly, 1), None);
        assert_eq!(hyperbolic_mean_bounds(ecc, anomaly, 2), Some(f64::MAX));

        // Above 1.34e154, true_to_eccentric's H is within an ulp of the exact
        // 34.0782371592932116 (mpmath), and e sinh(H) - H of it lies 3.25e-17
        // below the threshold, where the binary64 product overflows:
        // true_to_mean returns the mean anomaly eccentric_to_mean gives for it.
        let (ecc, nu) = (5.698429823870102e293, 1.5707963267948934);
        let hyperbolic = true_to_eccentric(nu, ecc).unwrap();
        assert!((ecc * libm::sinh(hyperbolic)).is_infinite());
        assert_eq!(eccentric_to_mean(hyperbolic, ecc), Ok(f64::MAX));
        assert_eq!(true_to_mean(nu, ecc), Ok(f64::MAX));
        assert_eq!(true_to_mean(-nu, ecc), Ok(-f64::MAX));
    }
}
