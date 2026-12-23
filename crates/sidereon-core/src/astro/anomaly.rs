//! Anomaly conversions and analytic two-body propagation for classical elements.
//!
//! The scalar conversion functions share one interface across all conic regimes.
//! The middle anomaly is eccentric anomaly `E` for elliptic orbits (`0 <= e < 1`),
//! Barker's parabolic anomaly `D = tan(nu/2)` on the parabolic boundary
//! (`|e - 1| < PARABOLIC_ECC_TOL`), and hyperbolic anomaly `H` for hyperbolic
//! orbits (`e > 1`).
//!
//! Every returned angle, anomaly, and element is the exact value of its formula
//! for the given doubles, rounded once to the nearest double. The formulas run
//! in double-word arithmetic with an error bound, and with more digits when the
//! bound leaves the rounding open. An angle that rounds to the double `2*pi` is
//! returned as zero. The formulas and the start values are published ones:
//!
//! - Elliptic Kepler equation and anomaly conversions: Odell & Gooding,
//!   "Procedures for Solving Kepler's Equation" (1986) for the rational starter
//!   and Halley iteration; Battin, "An Introduction to the Mathematics and
//!   Methods of Astrodynamics" (1999) and Montenbruck & Gill, "Satellite
//!   Orbits" (2000) for Kepler's equation and the half-angle true/eccentric
//!   anomaly identity.
//! - Parabolic Barker equation: Battin (1999) and Montenbruck & Gill (2000) for
//!   Barker's cubic relation between parabolic mean anomaly and `D = tan(nu/2)`
//!   and its hyperbolic Cardano inversion.
//! - Hyperbolic Kepler equation and anomaly conversions: Gooding & Odell,
//!   "The Hyperbolic Kepler Equation (and the Trigonometric Equation Combined)"
//!   (1988) for the `sinh(H)`-form starter; Battin (1999) and Danby,
//!   "Fundamentals of Celestial Mechanics" (1988) for the hyperbolic Kepler
//!   equation and the half-angle identity.
//!
//! # Supported input range
//!
//! The anomaly, classical-element, and equinoctial conversions share one input
//! range, named by the constants below and checked at the entry of every
//! function. Inside it no intermediate of the formulas leaves the range of a
//! double; outside it a function refuses with its existing typed error.
//!
//! - Lengths `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km), speeds
//!   `MIN_SPEED..=MAX_SPEED` (`1e-9..=1e9` km/s), time differences zero or
//!   `MIN_TIME..=MAX_TIME` (`1e-9..=1e15` s), and gravitational parameters
//!   `MIN_MU..=MAX_MU` (`1e-9..=1e15` km^3/s^2).
//! - Semi-major axes with a magnitude in
//!   `MIN_SEMI_MAJOR_AXIS..=MAX_SEMI_MAJOR_AXIS` (`1e-21..=1e25` km), which holds
//!   `p / (1 - e^2)` for every accepted `p` and `e` outside the parabolic band.
//! - Eccentricities up to `MAX_ECCENTRICITY` (`1e6`) and angles up to
//!   `MAX_ANGLE` (`1e9` rad).
//! - Parabolic and hyperbolic mean anomalies up to `MAX_OPEN_MEAN_ANOMALY`
//!   (`1e60`), Barker anomalies up to `MAX_BARKER_ANOMALY` (`1e20`), and
//!   hyperbolic anomalies up to `MAX_HYPERBOLIC_ANOMALY` (`140`). These hold the
//!   anomalies of every accepted true anomaly.
//! - Open-orbit true anomalies short of the asymptote. Conversions that compute
//!   an anomaly from a true anomaly take every double up to it, where the double
//!   nearest to `pi` counts as the asymptote of a parabola. Conversions between
//!   classical and modified equinoctial elements need `1 + e cos(nu) > 0`, and
//!   those from elements to a state `1 + e cos(nu) >= 5e-31` for `e >= 1`.
//! - A quantity that may be zero (a vector component, an eccentricity, an
//!   inclination, or an angle or anomaly) is zero or at least `ZERO_FRACTION`
//!   (`1e-20`) of its scale (the length of its vector, or 1 for a number
//!   without unit); each function documents whether a smaller one is treated as
//!   zero.
//! - Two directions closer than `SAME_DIRECTION_ANGLE` (`1e-15` rad) count as
//!   the same direction.

use core::f64::consts::PI;

use crate::astro::elements::{
    is_equatorial, ClassicalElements, OrbitType, CIRCULAR_ECC_TOL, EQUATORIAL_INCL_TOL,
    PARABOLIC_ECC_TOL,
};
use crate::astro::rounded::{newton, rounded, rounded_from_dd, Expansion, Halt, Real};

/// Maximum iterations allowed by the elliptic Kepler solver.
const MAX_KEPLER_ITER: usize = 16;

/// Shortest accepted length (km).
pub(crate) const MIN_LENGTH: f64 = 1.0e-9;
/// Longest accepted length (km).
pub(crate) const MAX_LENGTH: f64 = 1.0e15;
/// Smallest accepted semi-major axis magnitude (km): `p / (e^2 - 1)` at the
/// shortest length and the largest eccentricity.
pub(crate) const MIN_SEMI_MAJOR_AXIS: f64 = 1.0e-21;
/// Largest accepted semi-major axis magnitude (km): `p / |1 - e^2|` at the longest
/// length and an eccentricity just outside the parabolic band.
pub(crate) const MAX_SEMI_MAJOR_AXIS: f64 = 1.0e25;
/// Slowest accepted speed (km/s).
pub(crate) const MIN_SPEED: f64 = 1.0e-9;
/// Fastest accepted speed (km/s).
pub(crate) const MAX_SPEED: f64 = 1.0e9;
/// Shortest accepted nonzero time difference (s).
pub(crate) const MIN_TIME: f64 = 1.0e-9;
/// Longest accepted time difference (s).
pub(crate) const MAX_TIME: f64 = 1.0e15;
/// Smallest accepted gravitational parameter (km^3/s^2).
pub(crate) const MIN_MU: f64 = 1.0e-9;
/// Largest accepted gravitational parameter (km^3/s^2).
pub(crate) const MAX_MU: f64 = 1.0e15;
/// Largest accepted eccentricity.
pub(crate) const MAX_ECCENTRICITY: f64 = 1.0e6;
/// Largest accepted angle magnitude (rad).
pub(crate) const MAX_ANGLE: f64 = 1.0e9;
/// Largest accepted magnitude of a parabolic or hyperbolic mean anomaly. Its
/// fifth power, which the start value for a hyperbola takes, is a double. The
/// mean anomaly of a true anomaly up to `MAX_ANGLE` stays below it: such a
/// double is more than `1e-19` rad from an odd multiple of pi, which bounds
/// Barker's `D^3 / 3`.
pub(crate) const MAX_OPEN_MEAN_ANOMALY: f64 = 1.0e60;
/// Largest accepted magnitude of a hyperbolic anomaly: `sinh(140) ~ 3.2e60`
/// exceeds `MAX_OPEN_MEAN_ANOMALY`.
pub(crate) const MAX_HYPERBOLIC_ANOMALY: f64 = 140.0;
/// Largest accepted magnitude of Barker's parabolic anomaly `D`, whose mean
/// anomaly `D + D^3 / 3` stays below `MAX_OPEN_MEAN_ANOMALY`.
pub(crate) const MAX_BARKER_ANOMALY: f64 = 1.0e20;
/// Fraction of its scale below which a quantity that may be zero counts as zero.
pub(crate) const ZERO_FRACTION: f64 = 1.0e-20;
/// Angle (rad) below which two directions count as the same direction.
pub(crate) const SAME_DIRECTION_ANGLE: f64 = 1.0e-15;

/// Smallest `1 + e cos(nu)` of a parabola or hyperbola in the conversions from
/// elements to a state: `delta^2 / 2` at [`SAME_DIRECTION_ANGLE`] from the direction
/// of the asymptote of a parabola.
pub(crate) const MIN_ASYMPTOTE_DENOM: f64 = 0.5 * SAME_DIRECTION_ANGLE * SAME_DIRECTION_ANGLE;

/// Kinds of input checked against the supported range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputRange {
    /// Length magnitude: `MIN_LENGTH..=MAX_LENGTH`.
    Length,
    /// Semi-major axis magnitude: `MIN_SEMI_MAJOR_AXIS..=MAX_SEMI_MAJOR_AXIS`.
    SemiMajorAxis,
    /// Speed: `MIN_SPEED..=MAX_SPEED`.
    Speed,
    /// Time difference: zero or magnitude `MIN_TIME..=MAX_TIME`.
    Time,
    /// Gravitational parameter: `MIN_MU..=MAX_MU`.
    Mu,
    /// Eccentricity: `0..=MAX_ECCENTRICITY`.
    Eccentricity,
    /// Angle magnitude: at most `MAX_ANGLE`.
    Angle,
}

/// Shared range check called at the entry of the two-body conversions.
#[inline(always)]
pub(crate) fn in_input_range(value: f64, kind: InputRange) -> bool {
    let x = value.abs();
    match kind {
        InputRange::Length => (MIN_LENGTH..=MAX_LENGTH).contains(&x),
        InputRange::SemiMajorAxis => (MIN_SEMI_MAJOR_AXIS..=MAX_SEMI_MAJOR_AXIS).contains(&x),
        InputRange::Speed => (MIN_SPEED..=MAX_SPEED).contains(&x),
        InputRange::Time => value == 0.0 || (MIN_TIME..=MAX_TIME).contains(&x),
        InputRange::Mu => (MIN_MU..=MAX_MU).contains(&value),
        InputRange::Eccentricity => (0.0..=MAX_ECCENTRICITY).contains(&value),
        InputRange::Angle => x <= MAX_ANGLE,
    }
}

/// `value`, or zero when `scale` is finite and `|value| < ZERO_FRACTION * scale`.
#[inline(always)]
pub(crate) fn zero_if_negligible(value: f64, scale: f64) -> f64 {
    if scale.is_finite() && value.abs() < ZERO_FRACTION * scale {
        0.0
    } else {
        value
    }
}

/// Rational-starter constants for the elliptic Kepler equation
/// (Odell & Gooding, "Procedures for Solving Kepler's Equation", 1986).
const ODELL_GOODING_K1: f64 = 3.0 * PI + 2.0;
const ODELL_GOODING_K2: f64 = PI - 1.0;
const ODELL_GOODING_K3: f64 = 6.0 * PI - 1.0;
const ODELL_GOODING_A: f64 = 3.0 * ODELL_GOODING_K2 * ODELL_GOODING_K2 / ODELL_GOODING_K1;
const ODELL_GOODING_B: f64 = ODELL_GOODING_K3 * ODELL_GOODING_K3 / (6.0 * ODELL_GOODING_K1);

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
        /// The number of iterations attempted.
        iterations: usize,
        /// The residual from the final iteration.
        residual: f64,
    },
}

impl From<AnomalyError> for Halt<AnomalyError> {
    fn from(error: AnomalyError) -> Self {
        Self::Refused(error)
    }
}

/// Middle-anomaly result and iteration count returned by [`solve_kepler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeplerSolution {
    /// Eccentric anomaly `E`, hyperbolic anomaly `H`, or Barker anomaly `D`.
    /// Elliptic results are normalized to `[0, 2*pi)`.
    pub anomaly: f64,
    /// The converged 1-based iteration count, or zero for the direct parabolic
    /// inversion and for an exact circular orbit (`ecc == 0`).
    pub iterations: usize,
}

/// `true` on the parabolic boundary `|ecc - 1| < PARABOLIC_ECC_TOL`.
#[inline(always)]
pub(crate) fn is_parabolic(ecc: f64) -> bool {
    (ecc - 1.0).abs() < PARABOLIC_ECC_TOL
}

/// `true` for a parabolic or hyperbolic orbit.
#[inline(always)]
pub(crate) fn is_open_orbit(ecc: f64) -> bool {
    ecc > 1.0 || is_parabolic(ecc)
}

/// Check an eccentricity against the supported range, returning it with a
/// value below `ZERO_FRACTION` replaced by zero.
#[inline(always)]
fn checked_ecc(ecc: f64) -> Result<f64, AnomalyError> {
    if !ecc.is_finite() {
        return Err(AnomalyError::NonFinite { field: "ecc" });
    }
    if ecc < 0.0 {
        return Err(AnomalyError::NegativeEccentricity);
    }
    if !in_input_range(ecc, InputRange::Eccentricity) {
        return Err(AnomalyError::InconsistentElements { field: "ecc" });
    }
    Ok(zero_if_negligible(ecc, 1.0))
}

/// Kind of anomaly passed to a scalar conversion.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AnomalyKind {
    Mean,
    Middle,
    True,
}

/// Shared entry check of the scalar anomaly conversions. Returns the
/// eccentricity and the anomaly, each replaced by zero below `ZERO_FRACTION`.
///
/// Elliptic anomalies and all true anomalies are angles up to `MAX_ANGLE`.
/// Parabolic and hyperbolic mean anomalies are accepted up to
/// `MAX_OPEN_MEAN_ANOMALY`, Barker anomalies up to `MAX_BARKER_ANOMALY`, and
/// hyperbolic anomalies up to `MAX_HYPERBOLIC_ANOMALY`.
#[inline(always)]
fn scalar_inputs(
    value: f64,
    field: &'static str,
    kind: AnomalyKind,
    ecc: f64,
) -> Result<(f64, f64), AnomalyError> {
    if !value.is_finite() {
        return Err(AnomalyError::NonFinite { field });
    }
    let ecc = checked_ecc(ecc)?;
    let value = zero_if_negligible(value, 1.0);
    let limit = match kind {
        _ if kind == AnomalyKind::True || !is_open_orbit(ecc) => MAX_ANGLE,
        AnomalyKind::Mean => MAX_OPEN_MEAN_ANOMALY,
        _ if is_parabolic(ecc) => MAX_BARKER_ANOMALY,
        _ => MAX_HYPERBOLIC_ANOMALY,
    };
    if value.abs() > limit {
        return Err(AnomalyError::InconsistentElements { field });
    }
    Ok((ecc, value))
}

/// Kind of conic section, which selects the middle anomaly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Regime {
    Elliptic,
    Parabolic,
    Hyperbolic,
}

/// A conic section: its regime, selected by the rounded eccentricity, and its
/// eccentricity.
#[derive(Clone, Copy)]
pub(crate) struct Conic<R> {
    regime: Regime,
    e: R,
}

/// A middle anomaly.
#[derive(Clone, Copy)]
pub(crate) struct Middle<R> {
    x: R,
    /// A number close to an eccentric anomaly `x` whose sine and cosine are known.
    near: Option<(R, (R, R))>,
    /// Iterations that led to it: those of the start value in double precision and
    /// the Newton steps from it. A mean anomaly of zero is its own solution, found
    /// in one.
    iterations: usize,
}

impl<R: Real> Conic<R> {
    /// Conic of the eccentricity `e`, whose nearest double is `ecc`.
    #[inline(always)]
    pub(crate) fn new(ecc: f64, e: R) -> Self {
        let regime = if is_parabolic(ecc) {
            Regime::Parabolic
        } else if ecc < 1.0 {
            Regime::Elliptic
        } else {
            Regime::Hyperbolic
        };
        Self { regime, e }
    }

    #[inline(always)]
    pub(crate) fn from_f64(ecc: f64) -> Self {
        Self::new(ecc, R::from_f64(ecc))
    }

    #[inline(always)]
    fn is_parabolic(self) -> bool {
        self.regime == Regime::Parabolic
    }

    #[inline(always)]
    pub(crate) fn is_elliptic(self) -> bool {
        self.regime == Regime::Elliptic
    }

    #[inline(always)]
    fn is_circle(self) -> bool {
        self.is_elliptic() && self.e.is_zero()
    }

    /// `|1 - e|` and `b = sqrt(|1 - e^2|)` of an ellipse or hyperbola.
    #[inline(always)]
    fn gap_and_minor_axis(self) -> (R, R) {
        let (one, e) = (R::one(), self.e);
        let gap = if self.is_elliptic() { one - e } else { e - one };
        (gap, (gap * (one + e)).sqrt())
    }

    /// Kepler's equation at the middle anomaly `x`: the mean anomaly
    /// `E - e sin(E)`, `D + D^3 / 3`, or `e sinh(H) - H` and its derivatives as
    /// [`newton`] expects them, and the sine and cosine of `E` if they were
    /// computed.
    ///
    /// Where `e` is close to 1 and `x` is small, the mean anomaly is
    /// `(1 - e) E + e (E - sin(E))` or `(e - 1) sinh(H) + (sinh(H) - H)`, sums of
    /// terms of one sign.
    #[inline(always)]
    fn kepler(self, x: R) -> (Expansion<R>, Option<(R, R)>) {
        let (one, e) = (R::one(), self.e);
        let equation = match self.regime {
            Regime::Elliptic if self.is_near_parabolic_periapsis(x) => {
                let (s, u, d) = x.series(false);
                let slope = (one - e) + e * u;
                ((one - e) * x + e * d, slope, e.approx() * s.approx(), 1.0)
            }
            Regime::Elliptic => {
                let (s, c) = x.sin_cos();
                let e_sin = e * s;
                let equation = (x - e_sin, one - e * c, e_sin.approx(), e.approx());
                return (equation, Some((s, c)));
            }
            Regime::Parabolic => {
                let x2 = x * x;
                (x + (x2 * x).div_int(3), one + x2, 2.0 * x.approx(), 2.0)
            }
            Regime::Hyperbolic => {
                let (s, u, d) = x.series(true);
                let slope = (e - one) + e * u;
                let third = 1.2 * e.approx() * (1.0 + u.approx());
                ((e - one) * s + d, slope, e.approx() * s.approx(), third)
            }
        };
        (equation, None)
    }

    /// [`Self::kepler`] with the mean anomaly `m` subtracted, one copy for all
    /// solutions of the equation.
    #[inline(never)]
    fn kepler_minus(self, x: R, m: R) -> (Expansion<R>, Option<(R, R)>) {
        let ((mean, slope, second, third), sin_cos) = self.kepler(x);
        ((mean - m, slope, second, third), sin_cos)
    }

    /// Whether `1 - e cos(E)` and `E - e sin(E)` lose digits.
    #[inline(always)]
    fn is_near_parabolic_periapsis(self, x: R) -> bool {
        self.e.approx() > 0.75 && x.approx().abs() < 0.25
    }

    /// Middle anomaly from the mean anomaly.
    #[inline(always)]
    pub(crate) fn middle_from_mean(self, m: R) -> Middle<R> {
        let exact = |x, iterations| Middle {
            x,
            near: None,
            iterations,
        };
        if self.is_circle() {
            return exact(m, 0);
        }
        let m = if self.is_elliptic() { m.centered() } else { m };
        if m.is_zero() {
            return exact(m, usize::from(!self.is_parabolic()));
        }
        let (e, m0) = (self.e.approx(), m.approx());
        let (start, iterations) = match self.regime {
            Regime::Elliptic => odell_gooding_elliptic::<R>(e, m0),
            // Barker's cubic: D = 2 sinh(asinh(3 M / 2) / 3).
            Regime::Parabolic => (2.0 * libm::sinh(libm::asinh(1.5 * m0) / 3.0), 0),
            Regime::Hyperbolic => gooding_odell_hyperbolic(e, m0),
        };
        let (x, steps, (last, sin_cos)) = newton(start, |x| {
            let (equation, sin_cos) = self.kepler_minus(x, m);
            (equation, (x, sin_cos))
        });
        let direct = self.is_parabolic();
        Middle {
            x,
            near: sin_cos.map(|sin_cos| (last, sin_cos)),
            iterations: if direct { 0 } else { iterations + steps },
        }
    }

    /// Mean anomaly from the middle anomaly.
    #[inline(always)]
    fn mean_from_middle(self, x: R) -> R {
        if self.is_circle() {
            return x;
        }
        let x = if self.is_elliptic() { x.centered() } else { x };
        self.kepler(x).0 .0
    }

    /// True anomaly from the middle anomaly: the angle of the perifocal position,
    /// or `2 atan(D)`.
    #[inline(always)]
    pub(crate) fn true_from_middle(self, middle: Middle<R>) -> R {
        if self.is_circle() {
            return middle.x;
        }
        if self.is_parabolic() {
            return R::atan2(middle.x, R::one()).double();
        }
        let (x, y) = self.perifocal(middle).0;
        R::atan2(y, x)
    }

    /// True anomaly from the mean anomaly.
    #[inline(always)]
    pub(crate) fn true_from_mean(self, m: R) -> R {
        self.true_from_middle(self.middle_from_mean(m))
    }

    /// Whether the middle and the mean anomaly of an ellipse follow from
    /// `sin(nu)` and `cos(nu)` without a loss of digits at the apsides.
    #[inline(always)]
    fn is_far_from_parabola(self) -> bool {
        self.is_elliptic() && self.e.approx() <= 0.75
    }

    /// `(sin(E), cos(E))` times `w = 1 + e cos(nu)`, and `w`:
    /// `b sin(nu)` and `e + cos(nu)`.
    #[inline(always)]
    fn eccentric_direction(self, nu: R) -> ((R, R), R) {
        let (s, c) = nu.sin_cos();
        let b = self.gap_and_minor_axis().1;
        ((b * s, self.e + c), R::one() + self.e * c)
    }

    /// Middle anomaly, and for a hyperbola `sinh(H)`, from the true anomaly `nu`,
    /// which is `true_anom` up to full turns.
    ///
    /// Far from a parabola `E` is the angle of [`Self::eccentric_direction`].
    /// Otherwise, with `s = sin(nu/2)` and `c = cos(nu/2)`, `tan(E/2) =
    /// sqrt((1 - e) / (1 + e)) s / c`, `D = s / c`, and `sinh(H) =
    /// sqrt(e^2 - 1) 2 s c / w` with `w = 1 + e cos(nu) = (1 + e) c^2 +
    /// (1 - e) s^2 = p / r`.
    ///
    /// Refuses a true anomaly at or beyond the asymptote of a hyperbola with
    /// [`AnomalyError::BeyondAsymptote`]. No double but zero is a rational
    /// multiple of pi, so `c` of a parabola is never zero.
    #[inline(always)]
    fn middle_from_true(self, nu: R, true_anom: f64) -> Result<(R, R), Halt<AnomalyError>> {
        let (one, e) = (R::one(), self.e);
        if self.is_circle() {
            return Ok((nu, nu));
        }
        if self.is_far_from_parabola() {
            let ((y, x), _) = self.eccentric_direction(nu);
            let x = R::atan2(y, x);
            return Ok((x, x));
        }
        let (s, c) = nu.centered().half().sin_cos();
        if self.is_elliptic() {
            let x = R::atan2((one - e).sqrt() * s, (one + e).sqrt() * c).double();
            return Ok((x, x));
        }
        if self.is_parabolic() {
            c.sign()?;
            let d = s / c;
            return Ok((d, d));
        }
        let w = (one + e) * (c * c) + (one - e) * (s * s);
        if w.sign()?.is_le() {
            return Err(beyond_asymptote(true_anom, e.approx()).into());
        }
        let sinh_h = ((e - one) * (e + one)).sqrt() * (s * c).double() / w;
        Ok((sinh_h.asinh(), sinh_h))
    }

    /// Mean anomaly from the true anomaly `nu`, as [`Self::middle_from_true`].
    #[inline(always)]
    pub(crate) fn mean_from_true(self, nu: R, true_anom: f64) -> Result<R, Halt<AnomalyError>> {
        if self.is_circle() {
            return Ok(nu);
        }
        if self.is_far_from_parabola() {
            let ((y, x), w) = self.eccentric_direction(nu);
            return Ok(R::atan2(y, x) - self.e * y / w);
        }
        let (x, sinh_h) = self.middle_from_true(nu, true_anom)?;
        Ok(match self.regime {
            Regime::Hyperbolic => self.mean_from_sinh(x, sinh_h),
            _ => self.kepler(x).0 .0,
        })
    }

    /// Mean anomaly of a hyperbola from `H` and `sinh(H)`.
    #[inline(always)]
    pub(crate) fn mean_from_sinh(self, h: R, sinh_h: R) -> R {
        if self.e.approx() < 1.5 && sinh_h.approx().abs() < 0.5 {
            self.kepler(h).0 .0
        } else {
            self.e * sinh_h - h
        }
    }

    /// Perifocal position over `|a|` and velocity over `sqrt(mu / |a|)` at a middle
    /// anomaly of an ellipse or hyperbola. With `b = sqrt(|1 - e^2|)`,
    /// they are `(cos(E) - e, b sin(E))` and `(-sin(E), b cos(E)) / (1 - e cos(E))`,
    /// or `(e - cosh(H), b sinh(H))` and `(-sinh(H), b cosh(H)) / (e cosh(H) - 1)`.
    #[inline(always)]
    pub(crate) fn perifocal(self, middle: Middle<R>) -> ((R, R), (R, R)) {
        let (one, e, x) = (R::one(), self.e, middle.x);
        let (gap, b) = self.gap_and_minor_axis();
        if self.is_elliptic() && !self.is_near_parabolic_periapsis(x) {
            let (s, c) = match middle.near {
                Some((x0, sin_cos)) => x.sin_cos_near(x0, sin_cos),
                None => x.sin_cos(),
            };
            let w = one - e * c;
            return ((c - e, b * s), (-(s / w), b * c / w));
        }
        // u = 1 - cos(E) or cosh(H) - 1.
        let (s, u, _) = x.series(!self.is_elliptic());
        let cosine = if self.is_elliptic() { one - u } else { one + u };
        let w = gap + e * u;
        ((gap - u, b * s), (-(s / w), b * cosine / w))
    }

    /// The nearest double to a middle or mean anomaly, in `[0, 2*pi)` for an
    /// ellipse.
    #[inline(always)]
    fn round_anomaly(self, x: R) -> Result<f64, Halt<AnomalyError>> {
        Ok(if self.is_elliptic() {
            x.round_turn()?
        } else {
            x.round()?
        })
    }
}

/// Error for an open-orbit true anomaly at or beyond the asymptote.
#[cold]
#[inline(never)]
pub(crate) fn beyond_asymptote(nu: f64, ecc: f64) -> AnomalyError {
    let limit = if is_parabolic(ecc) {
        PI
    } else {
        libm::acos(-1.0 / ecc)
    };
    AnomalyError::BeyondAsymptote { nu, limit }
}

/// True anomaly given as a double, not reduced. Refuses the double nearest to
/// `pi` for an open orbit, which stands for the direction of the asymptote of a
/// parabola and lies beyond that of a hyperbola.
#[inline(always)]
pub(crate) fn true_anomaly<R: Real>(ecc: f64, true_anom: f64) -> Result<R, AnomalyError> {
    if is_open_orbit(ecc) && true_anom.abs() == PI {
        return Err(beyond_asymptote(true_anom, ecc));
    }
    Ok(R::from_f64(true_anom))
}

/// Eccentric anomaly in double precision for `0 < e < 1` and `m` in
/// `[-pi, pi]`, and the number of iterations: the rational starter of Odell &
/// Gooding (1986) for moderate mean anomalies, `min(|M| / (1 - e),
/// cbrt(6 |M| / e))` from the linear and cubic terms of Kepler's equation near
/// periapsis, and third-order Halley steps.
#[inline(never)]
fn odell_gooding_elliptic<R: Real>(e: f64, m: f64) -> (f64, usize) {
    let am = m.abs();
    let mut x = if am < 1.0 / 6.0 {
        (am / (1.0 - e)).min(libm::cbrt(6.0 * am / e))
    } else {
        let w = PI - am;
        am + e * (PI - ODELL_GOODING_A * w / (ODELL_GOODING_B - w) - am)
    };
    let mut iterations = 0;
    while iterations < MAX_KEPLER_ITER {
        iterations += 1;
        let (s, c) = R::sin_cos_f64(x);
        let f = x - e * s - am;
        let slope = 1.0 - e * c;
        let denom = slope * slope - 0.5 * f * e * s;
        let step = if denom > 0.0 {
            f * slope / denom
        } else {
            f / slope
        };
        x -= step;
        // The error left by a third-order step is small enough for one more.
        if step.abs() <= R::START_TOLERANCE * x.abs() {
            break;
        }
    }
    (x.copysign(m), iterations)
}

/// Hyperbolic Kepler starter and iteration in the `sinh(H)` variable (Gooding
/// & Odell, "The Hyperbolic Kepler Equation (and the Trigonometric Equation
/// Combined)", 1988), using exact `(e - 1) / e` to avoid `1 - 1/e`
/// cancellation near `e = 1`. Returns `(H, iterations)` for `M != 0`.
#[inline(never)]
fn gooding_odell_hyperbolic(e: f64, mean_anom: f64) -> (f64, usize) {
    let l = mean_anom / e;
    let g1 = 1.0 / e;
    let g1_m1 = (e - 1.0) / e;

    let l2 = l * l;
    let sq = libm::sqrt(1.0 + l2);
    let asinh_l = libm::asinh(l);
    let c = g1 * g1 * asinh_l / (sq * sq * sq);
    let s0 = g1_m1 + g1 * (l2 / (sq * (sq + 1.0)));
    let mut s = l + g1 * asinh_l / libm::cbrt(s0 * s0 * s0 + c * l * (1.5 - (4.0 / 3.0) * g1));

    let mut iters = 0usize;
    for iter in 1..=8 {
        iters = iter;
        let s2 = s * s;
        let s2p1 = s2 + 1.0;
        let sq = libm::sqrt(s2p1);
        let sq3 = s2p1 * sq;
        let fdd = g1 * s / sq3;
        let fddd = g1 * (1.0 - 2.0 * s2) / (s2p1 * sq3);

        let (mut f, mut fd) = if s2 / 6.0 + g1_m1 >= 0.5 {
            (s - g1 * libm::asinh(s) - l, 1.0 - g1 / sq)
        } else {
            // Cancellation-free series for s - g1 * asinh(s) near e -> 1, s -> 0:
            // asinh(s) = 2 * atanh(w) where w = s / (1 + sqrt(1 + s^2)).
            let w = s / (1.0 + sq);
            let w2 = w * w;
            let mut sum = s * (g1_m1 + g1 * w2);
            let mut term = 2.0 * g1 * w;
            let mut denom = 1.0;
            loop {
                denom += 2.0;
                term *= w2;
                let prev = sum;
                sum -= term / denom;
                if sum == prev {
                    break;
                }
            }
            (sum - l, (s2 / (sq + 1.0) + g1_m1) / sq)
        };

        let ds = f * fd / (0.5 * f * fdd - fd * fd);
        let next = s + ds;
        if (next - s).abs() <= 2.0 * f64::EPSILON * next.abs() {
            s = next;
            break;
        }
        f += ds * (fd + 0.5 * ds * (fdd + (ds / 3.0) * fddd));
        fd += ds * (fdd + 0.5 * ds * fddd);
        let corrected = next - f / fd;
        let step = (corrected - s).abs();
        s = corrected;
        if step <= 2.0 * f64::EPSILON * s.abs() {
            break;
        }
    }
    (libm::asinh(s), iters)
}

/// [`solve_kepler`] for inputs checked by [`scalar_inputs`].
#[inline]
fn solve<R: Real>(m: f64, ecc: f64) -> Result<KeplerSolution, Halt<AnomalyError>> {
    let conic = Conic::<R>::from_f64(ecc);
    let middle = conic.middle_from_mean(R::from_f64(m));
    Ok(KeplerSolution {
        anomaly: conic.round_anomaly(middle.x)?,
        iterations: middle.iterations,
    })
}

/// Solve Kepler's equation for the conic regime selected by `ecc`.
///
/// Mean, eccentric, hyperbolic, and Barker anomalies are in radians; `ecc` is
/// dimensionless. Elliptic mean anomaly is reduced modulo exact `2*pi`. The
/// start value in double precision comes from Odell & Gooding's (1986) rational
/// starter (or the periapsis starter) and Halley steps for an ellipse, from
/// Barker's cubic inversion `D = 2 sinh(asinh(3 M / 2) / 3)` on the parabolic
/// boundary (`|ecc - 1| < PARABOLIC_ECC_TOL`), and from Gooding & Odell's (1988)
/// solver for a hyperbola. Newton steps with an error bound then give the
/// nearest double to the solution.
///
/// # Input range
///
/// Accepts `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`), elliptic `|mean_anom| <=
/// MAX_ANGLE` (`1e9` rad), and parabolic or hyperbolic `|mean_anom| <=
/// MAX_OPEN_MEAN_ANOMALY` (`1e60`). An `ecc` or `mean_anom` below
/// `ZERO_FRACTION` (`1e-20`) is treated as zero.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] for a non-finite input,
/// [`AnomalyError::NegativeEccentricity`] for negative `ecc`, or
/// [`AnomalyError::InconsistentElements`] for an input outside the supported
/// range.
pub fn solve_kepler(mean_anom: f64, ecc: f64) -> Result<KeplerSolution, AnomalyError> {
    let (ecc, mean_anom) = scalar_inputs(mean_anom, "mean_anom", AnomalyKind::Mean, ecc)?;
    rounded_from_dd!(solve(mean_anom, ecc))
}

/// Convert mean anomaly to the middle anomaly for the selected conic regime.
///
/// Returns `E` in `[0, 2*pi)` for an elliptic orbit, Barker's `D` on the
/// parabolic boundary, or hyperbolic anomaly `H` for a hyperbolic orbit.
///
/// # Input range
///
/// As [`solve_kepler`].
///
/// # Errors
///
/// Propagates validation errors from [`solve_kepler`].
pub fn mean_to_eccentric(mean_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    let (ecc, m) = scalar_inputs(mean_anom, "mean_anom", AnomalyKind::Mean, ecc)?;
    rounded!(solve(m, ecc)).map(|sol| sol.anomaly)
}

/// Convert eccentric, hyperbolic, or Barker anomaly to mean anomaly.
///
/// - Elliptic (`0 <= ecc < 1`): `M = E - e sin(E)` normalized to `[0, 2*pi)`
///   (Battin 1999).
/// - Parabolic (`|ecc - 1| < PARABOLIC_ECC_TOL`): Barker's equation
///   `M = D + D^3 / 3` (Battin 1999).
/// - Hyperbolic (`ecc > 1`): `M = e sinh(H) - H = (e - 1) sinh(H) + (sinh(H) - H)`
///   (Battin 1999), free of cancellation near `(e, H) = (1, 0)`.
///
/// # Input range
///
/// Accepts `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`), elliptic `|ecc_anom| <=
/// MAX_ANGLE` (`1e9` rad), Barker `|ecc_anom| <= MAX_BARKER_ANOMALY` (`1e20`),
/// and hyperbolic `|ecc_anom| <= MAX_HYPERBOLIC_ANOMALY` (`140`). An `ecc` or
/// `ecc_anom` below `ZERO_FRACTION` (`1e-20`) is treated as zero.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] if `ecc_anom` or `ecc` is not finite,
/// [`AnomalyError::NegativeEccentricity`] if `ecc` is negative, or
/// [`AnomalyError::InconsistentElements`] if an input lies outside the
/// supported range.
pub fn eccentric_to_mean(ecc_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    #[inline]
    fn convert<R: Real>(x: f64, ecc: f64) -> Result<f64, Halt<AnomalyError>> {
        let conic = Conic::<R>::from_f64(ecc);
        conic.round_anomaly(conic.mean_from_middle(R::from_f64(x)))
    }
    let (ecc, x) = scalar_inputs(ecc_anom, "ecc_anom", AnomalyKind::Middle, ecc)?;
    rounded!(convert(x, ecc))
}

/// Convert eccentric, Barker, or hyperbolic anomaly to true anomaly in `[0, 2*pi)`.
///
/// - Elliptic (`0 <= ecc < 1`): half-angle formula
///   `nu = 2 atan2(sqrt(1 + e) sin(E/2), sqrt(1 - e) cos(E/2))` (Battin 1999;
///   Montenbruck & Gill 2000).
/// - Parabolic (`|ecc - 1| < PARABOLIC_ECC_TOL`): `nu = 2 atan(D)` (Battin 1999).
/// - Hyperbolic (`ecc > 1`): `nu = 2 atan(sqrt((e + 1) / (e - 1)) tanh(H / 2))`
///   (Battin 1999; Montenbruck & Gill 2000).
///
/// # Input range
///
/// As [`eccentric_to_mean`].
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] if `ecc_anom` or `ecc` is not finite,
/// [`AnomalyError::NegativeEccentricity`] if `ecc` is negative, or
/// [`AnomalyError::InconsistentElements`] if an input lies outside the
/// supported range.
pub fn eccentric_to_true(ecc_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    #[inline]
    fn convert<R: Real>(x: f64, ecc: f64) -> Result<f64, Halt<AnomalyError>> {
        let conic = Conic::<R>::from_f64(ecc);
        let x = R::from_f64(x);
        let middle = Middle {
            x: if conic.is_elliptic() { x.centered() } else { x },
            near: None,
            iterations: 0,
        };
        Ok(conic.true_from_middle(middle).round_turn()?)
    }
    let (ecc, x) = scalar_inputs(ecc_anom, "ecc_anom", AnomalyKind::Middle, ecc)?;
    rounded!(convert(x, ecc))
}

/// Convert true anomaly to eccentric, Barker, or hyperbolic anomaly.
///
/// - Elliptic (`0 <= ecc < 1`): half-angle formula
///   `E = 2 atan2(sqrt(1 - e) sin(nu/2), sqrt(1 + e) cos(nu/2))` returned in
///   `[0, 2*pi)` (Battin 1999; Montenbruck & Gill 2000).
/// - Parabolic (`|ecc - 1| < PARABOLIC_ECC_TOL`): `D = tan(nu / 2)` after
///   reducing `nu` to `(-pi, pi)` (Battin 1999).
/// - Hyperbolic (`ecc > 1`): `H = asinh(sqrt(e^2 - 1) sin(nu) / (1 + e cos(nu)))`
///   (Battin 1999).
///
/// # Input range
///
/// Accepts `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`) and `|true_anom| <=
/// MAX_ANGLE` (`1e9` rad); an open-orbit true anomaly must lie short of the
/// asymptote, up to the last double before it. The double nearest to `pi` counts
/// as the asymptote of a parabola. An `ecc` or `true_anom` below `ZERO_FRACTION`
/// (`1e-20`) is treated as zero.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] if `true_anom` or `ecc` is not finite,
/// [`AnomalyError::NegativeEccentricity`] if `ecc` is negative,
/// [`AnomalyError::BeyondAsymptote`] when an open-orbit true anomaly is at or
/// beyond its parabolic (`pi`) or hyperbolic (`acos(-1 / e)`) asymptote, or
/// [`AnomalyError::InconsistentElements`] if an input lies outside the
/// supported range.
pub fn true_to_eccentric(true_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    #[inline]
    fn convert<R: Real>(nu: f64, ecc: f64) -> Result<f64, Halt<AnomalyError>> {
        let conic = Conic::<R>::from_f64(ecc);
        let (x, _) = conic.middle_from_true(true_anomaly(ecc, nu)?, nu)?;
        conic.round_anomaly(x)
    }
    let (ecc, nu) = scalar_inputs(true_anom, "true_anom", AnomalyKind::True, ecc)?;
    rounded!(convert(nu, ecc))
}

/// Convert mean anomaly directly to normalized true anomaly in `[0, 2*pi)`.
///
/// Composes the Kepler solution of [`mean_to_eccentric`] and the conversion of
/// [`eccentric_to_true`], rounded once.
///
/// # Input range
///
/// As [`solve_kepler`].
///
/// # Errors
///
/// Propagates validation errors from [`solve_kepler`].
pub fn mean_to_true(mean_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    #[inline]
    fn convert<R: Real>(m: f64, ecc: f64) -> Result<f64, Halt<AnomalyError>> {
        let nu = Conic::<R>::from_f64(ecc).true_from_mean(R::from_f64(m));
        Ok(nu.round_turn()?)
    }
    let (ecc, m) = scalar_inputs(mean_anom, "mean_anom", AnomalyKind::Mean, ecc)?;
    rounded!(convert(m, ecc))
}

/// Convert true anomaly directly to mean anomaly, in `[0, 2*pi)` for an
/// elliptic orbit.
///
/// Composes the conversions of [`true_to_eccentric`] and
/// [`eccentric_to_mean`], rounded once.
///
/// # Input range
///
/// As [`true_to_eccentric`].
///
/// # Errors
///
/// Returns the validation and open-orbit asymptote errors of
/// [`true_to_eccentric`].
pub fn true_to_mean(true_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    #[inline]
    fn convert<R: Real>(nu: f64, ecc: f64) -> Result<f64, Halt<AnomalyError>> {
        let conic = Conic::<R>::from_f64(ecc);
        conic.round_anomaly(conic.mean_from_true(true_anomaly(ecc, nu)?, nu)?)
    }
    let (ecc, nu) = scalar_inputs(true_anom, "true_anom", AnomalyKind::True, ecc)?;
    rounded!(convert(nu, ecc))
}

/// Propagate classical elements for a two-body Keplerian orbit by `dt` seconds.
///
/// The input is copied before propagation. Circular inclined and circular
/// equatorial elements advance `arglat` and `truelon`, respectively, at mean
/// motion `n = sqrt(mu / a^3)` (Battin 1999). Eccentric orbit types advance
/// `nu` through mean anomaly:
///
/// - Elliptic: `n = sqrt(mu / a^3)` (Battin 1999).
/// - Parabolic: `n_p = 2 sqrt(mu / p^3)` for Barker's equation
///   `D + D^3 / 3 = M_0 + n_p dt` (Battin 1999; Montenbruck & Gill 2000).
/// - Hyperbolic: `n = sqrt(mu / (-a)^3)` (Battin 1999).
///
/// All other fields are returned as given. The `a` of a parabolic orbit
/// (`|ecc - 1| < PARABOLIC_ECC_TOL`) is not read, so any value, `NaN` included,
/// is accepted and returned. So are the angles that the orbit type leaves
/// undefined.
///
/// # Input range
///
/// Accepts `p` in `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km), the circular,
/// elliptic, or hyperbolic `|a|` in `MIN_SEMI_MAJOR_AXIS..=MAX_SEMI_MAJOR_AXIS`
/// (`1e-21..=1e25` km), `mu` in `MIN_MU..=MAX_MU`
/// (`1e-9..=1e15` km^3/s^2), `dt` zero or with `|dt|` in `MIN_TIME..=MAX_TIME`
/// (`1e-9..=1e15` s), `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`), `incl` in
/// `[0, pi]` or outside it by less than `EQUATORIAL_INCL_TOL` (`1e-10` rad),
/// angles up to `MAX_ANGLE` (`1e9` rad), and an open-orbit `nu` as
/// [`true_to_eccentric`]. The inclination is only checked against the orbit type
/// and returned as given. The swept elliptic or circular mean anomaly
/// `|n * dt|` must not exceed `MAX_ANGLE`. An `ecc` or required angle below
/// `ZERO_FRACTION` (`1e-20`) is treated as zero (and an `incl` below
/// `EQUATORIAL_INCL_TOL` is equatorial).
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`], [`AnomalyError::NonPositiveMu`],
/// [`AnomalyError::NonPositiveSemiLatus`], [`AnomalyError::NegativeEccentricity`],
/// [`AnomalyError::InconsistentElements`], or [`AnomalyError::BeyondAsymptote`]
/// when inputs fail validation or fall outside the supported range.
pub fn propagate_kepler(
    elements: &ClassicalElements,
    mu: f64,
    dt: f64,
) -> Result<ClassicalElements, AnomalyError> {
    if !mu.is_finite() {
        return Err(AnomalyError::NonFinite { field: "mu" });
    }
    if mu <= 0.0 {
        return Err(AnomalyError::NonPositiveMu);
    }
    if !dt.is_finite() {
        return Err(AnomalyError::NonFinite { field: "dt" });
    }
    if !elements.p.is_finite() {
        return Err(AnomalyError::NonFinite { field: "p" });
    }
    if elements.p <= 0.0 {
        return Err(AnomalyError::NonPositiveSemiLatus);
    }
    for (value, kind, field) in [
        (mu, InputRange::Mu, "mu"),
        (dt, InputRange::Time, "dt"),
        (elements.p, InputRange::Length, "p"),
    ] {
        if !in_input_range(value, kind) {
            return Err(AnomalyError::InconsistentElements { field });
        }
    }
    let ecc = checked_ecc(elements.ecc)?;
    if !elements.incl.is_finite() {
        return Err(AnomalyError::NonFinite { field: "incl" });
    }
    if elements.incl <= -EQUATORIAL_INCL_TOL || elements.incl - PI >= EQUATORIAL_INCL_TOL {
        return Err(AnomalyError::InconsistentElements { field: "incl" });
    }
    let angle = |value: f64, field: &'static str| {
        if !value.is_finite() {
            Err(AnomalyError::NonFinite { field })
        } else if !in_input_range(value, InputRange::Angle) {
            Err(AnomalyError::InconsistentElements { field })
        } else {
            Ok(zero_if_negligible(value, 1.0))
        }
    };
    let equatorial = is_equatorial(elements.incl);
    let circular = matches!(
        elements.orbit_type,
        OrbitType::CircularInclined | OrbitType::CircularEquatorial
    );
    if circular && ecc >= CIRCULAR_ECC_TOL {
        return Err(AnomalyError::InconsistentElements { field: "ecc" });
    }
    let start = match elements.orbit_type {
        OrbitType::CircularInclined => {
            if equatorial {
                return Err(AnomalyError::InconsistentElements { field: "incl" });
            }
            angle(elements.raan, "raan")?;
            angle(elements.arglat, "arglat")?
        }
        OrbitType::CircularEquatorial => {
            if !equatorial {
                return Err(AnomalyError::InconsistentElements { field: "incl" });
            }
            angle(elements.truelon, "truelon")?
        }
        OrbitType::EllipticalInclined => {
            angle(elements.raan, "raan")?;
            angle(elements.argp, "argp")?;
            angle(elements.nu, "nu")?
        }
        OrbitType::EllipticalEquatorial => {
            if !equatorial {
                return Err(AnomalyError::InconsistentElements { field: "incl" });
            }
            angle(elements.lonper, "lonper")?;
            angle(elements.nu, "nu")?
        }
    };

    let parabolic = !circular && is_parabolic(ecc);
    let elliptic = circular || !is_open_orbit(ecc);
    let a = elements.a;
    let a_ok = in_input_range(a, InputRange::SemiMajorAxis) && (a > 0.0) == elliptic;
    if !parabolic && !a_ok {
        return Err(AnomalyError::InconsistentElements { field: "a" });
    }

    // Mean anomaly (or the angle of a circular orbit) at the start, advanced by
    // the mean motion, and the angle at the end.
    #[inline]
    fn advance<R: Real>(
        start: f64,
        ecc: f64,
        circular: bool,
        length: f64,
        mu: f64,
        dt: f64,
    ) -> Result<f64, Halt<AnomalyError>> {
        let conic = if circular {
            Conic::from_f64(0.0)
        } else {
            Conic::from_f64(ecc)
        };
        let nu: R = if circular {
            R::from_f64(start)
        } else {
            true_anomaly(ecc, start)?
        };
        let m0 = conic.mean_from_true(nu, start)?;
        if dt == 0.0 {
            return Ok(nu.round_turn()?);
        }
        let l = R::from_f64(length);
        let n = (R::from_f64(mu) / (l * l * l)).sqrt();
        let n = if conic.is_parabolic() { n.double() } else { n };
        let swept = n * R::from_f64(dt);
        let m1 = m0 + swept;
        // An open orbit sweeps at most 1e54, so m1 stays below
        // MAX_OPEN_MEAN_ANOMALY.
        let limit = R::from_f64(MAX_ANGLE);
        if conic.is_elliptic()
            && ((swept - limit).sign()?.is_gt() || (swept + limit).sign()?.is_lt())
        {
            return Err(AnomalyError::InconsistentElements { field: "dt" }.into());
        }
        Ok(conic.true_from_mean(m1).round_turn()?)
    }
    let length = if parabolic { elements.p } else { a.abs() };
    let finish = rounded!(advance(start, ecc, circular, length, mu, dt))?;

    let mut out = *elements;
    match elements.orbit_type {
        OrbitType::CircularInclined => out.arglat = finish,
        OrbitType::CircularEquatorial => out.truelon = finish,
        _ => out.nu = finish,
    }
    Ok(out)
}
