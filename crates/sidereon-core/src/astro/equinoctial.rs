//! Equinoctial and modified equinoctial orbital elements.
//!
//! Nonsingular orbital-element representations avoiding the circular (`e = 0`)
//! and equatorial (`i = 0` or `i = pi`) singularities of classical Keplerian
//! elements:
//!
//! - [`EquinoctialElements`] `(a, h, k, p, q, lambda)` in mean-longitude form
//!   (Broucke & Cefola, "On the Equinoctial Orbit Elements", 1972; Battin, "An
//!   Introduction to the Mathematics and Methods of Astrodynamics", 1999).
//! - [`ModifiedEquinoctialElements`] `(p, f, g, h, k, L)` in true-longitude
//!   form (Walker, Ireland & Owens, "A Set of Modified Equinoctial Orbit
//!   Elements", 1985), remaining well defined across elliptic, circular,
//!   parabolic, and hyperbolic orbits.
//!
//! Every element and every vector component is the exact value of its formula
//! for the given doubles, rounded once to the nearest double, in both the
//! [`RetrogradeFactor::Prograde`] (`I = +1`) and the
//! [`RetrogradeFactor::Retrograde`] (`I = -1`) frame. Inputs are checked against
//! the shared range documented in [`crate::astro::anomaly`].

use core::convert::Infallible;
use core::f64::consts::PI;

use crate::astro::anomaly::{
    beyond_asymptote, in_input_range, is_open_orbit, is_parabolic, true_anomaly,
    zero_if_negligible, AnomalyError, Conic, InputRange, MAX_OPEN_MEAN_ANOMALY,
    MIN_ASYMPTOTE_DENOM, ZERO_FRACTION,
};
use crate::astro::elements::{
    checked_state, classify, is_equatorial, round3, ClassicalElements, ElementsError, OrbitType,
    State, CIRCULAR_ECC_TOL, EQUATORIAL_INCL_TOL,
};
use crate::astro::rounded::{more_digits, rounded, rounded_from_dd, Halt, Real, Undecided};

/// Retrograde-factor selector for equinoctial-family element sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetrogradeFactor {
    /// `I = +1`. Default. Singular only at `i = pi`.
    Prograde,
    /// `I = -1`. Singular only at `i = 0`. Use for orbits at or near `i = pi`.
    Retrograde,
}

impl RetrogradeFactor {
    #[inline]
    fn sign(self) -> f64 {
        match self {
            Self::Prograde => 1.0,
            Self::Retrograde => -1.0,
        }
    }

    #[inline]
    fn is_singular_inclination(self, incl: f64) -> bool {
        match self {
            Self::Prograde => (PI - incl).abs() < EQUATORIAL_INCL_TOL,
            Self::Retrograde => incl < EQUATORIAL_INCL_TOL,
        }
    }
}

/// Equinoctial elements `(a, h, k, p, q, lambda)`, mean-longitude form.
///
/// The `p` and `q` fields are inclination components, not the semi-latus
/// rectum.
///
/// ```
/// use sidereon_core::astro::equinoctial::{EquinoctialElements, RetrogradeFactor};
///
/// let eq = EquinoctialElements {
///     a: 7000.0,
///     h: 0.0,
///     k: 0.001,
///     p: 0.0,
///     q: 0.0,
///     lambda: 0.2,
///     retrograde: RetrogradeFactor::Prograde,
/// };
/// assert_eq!(eq.p, 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquinoctialElements {
    /// Semi-major axis (km), finite for all supported equinoctial conics.
    pub a: f64,
    /// Eccentricity component `e sin(varpi)`.
    pub h: f64,
    /// Eccentricity component `e cos(varpi)`.
    pub k: f64,
    /// Inclination component `tan(i/2)^I sin(raan)`.
    pub p: f64,
    /// Inclination component `tan(i/2)^I cos(raan)`.
    pub q: f64,
    /// Mean longitude (rad), in `[0, 2*pi)` for elliptic orbits and unreduced
    /// `atan2(h, k) + M_h` for hyperbolic orbits.
    pub lambda: f64,
    /// Retrograde factor used to build the components.
    pub retrograde: RetrogradeFactor,
}

/// Modified equinoctial elements `(p, f, g, h, k, L)`, true-longitude form.
///
/// The `p` field is the semi-latus rectum. The `h` and `k` fields are
/// inclination components.
///
/// ```
/// use sidereon_core::astro::equinoctial::{
///     ModifiedEquinoctialElements, RetrogradeFactor,
/// };
///
/// let mee = ModifiedEquinoctialElements {
///     p: 6999.0,
///     f: 0.001,
///     g: 0.0,
///     h: 0.0,
///     k: 0.0,
///     l: 0.2,
///     retrograde: RetrogradeFactor::Prograde,
/// };
/// assert!(mee.p > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModifiedEquinoctialElements {
    /// Semi-latus rectum (km), the same size element carried by
    /// [`ClassicalElements::p`].
    pub p: f64,
    /// Eccentricity component `e cos(varpi)`.
    pub f: f64,
    /// Eccentricity component `e sin(varpi)`.
    pub g: f64,
    /// Inclination component `tan(i/2)^I cos(raan)`.
    pub h: f64,
    /// Inclination component `tan(i/2)^I sin(raan)`.
    pub k: f64,
    /// True longitude `L` (rad), normalized to `[0, 2*pi)`.
    pub l: f64,
    /// Retrograde factor used to build the components.
    pub retrograde: RetrogradeFactor,
}

/// Error returned by equinoctial-family conversions.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum EquinoctialError {
    /// A classical-element or state conversion failed.
    #[error(transparent)]
    Elements(#[from] ElementsError),
    /// The mean-longitude anomaly step failed.
    #[error(transparent)]
    Anomaly(#[from] AnomalyError),
    /// The selected retrograde factor is singular at this inclination.
    #[error("inclination at the singular pole for the selected retrograde factor")]
    RetrogradePole,
    /// The mean-longitude equinoctial set cannot represent a parabolic orbit.
    #[error("parabolic orbit is not representable in the equinoctial set; use MEE")]
    ParabolicEquinoctial,
}

impl From<EquinoctialError> for Halt<EquinoctialError> {
    fn from(error: EquinoctialError) -> Self {
        Self::Refused(error)
    }
}

impl From<AnomalyError> for Halt<EquinoctialError> {
    fn from(error: AnomalyError) -> Self {
        Self::Refused(error.into())
    }
}

impl From<Halt<AnomalyError>> for Halt<EquinoctialError> {
    fn from(halt: Halt<AnomalyError>) -> Self {
        match halt {
            Halt::Undecided => Self::Undecided,
            Halt::Refused(error) => error.into(),
        }
    }
}

impl From<Halt<ElementsError>> for Halt<EquinoctialError> {
    fn from(halt: Halt<ElementsError>) -> Self {
        match halt {
            Halt::Undecided => Self::Undecided,
            Halt::Refused(error) => Self::Refused(error.into()),
        }
    }
}

/// `x^2 + y^2`.
#[inline(always)]
fn sq_sum<R: Real>(x: f64, y: f64) -> R {
    R::product(x, x) + R::product(y, y)
}

/// The nearest double to `sqrt(x^2 + y^2)`.
fn rounded_norm(x: f64, y: f64) -> f64 {
    fn root<R: Real>(x: f64, y: f64) -> Result<f64, Halt<Infallible>> {
        Ok(sq_sum::<R>(x, y).sqrt().round()?)
    }
    let Ok(norm) = rounded!(root(x, y));
    norm
}

/// The nearest double to the inclination in `[0, pi]` whose half has the tangent
/// (`I = +1`) or cotangent (`I = -1`) `sqrt(x^2 + y^2)`.
fn rounded_incl(x: f64, y: f64, factor: RetrogradeFactor) -> f64 {
    fn incl<R: Real>(x: f64, y: f64, factor: RetrogradeFactor) -> Result<f64, Halt<Infallible>> {
        let t = sq_sum::<R>(x, y).sqrt();
        let half = match factor {
            RetrogradeFactor::Prograde => R::atan2(t, R::one()),
            RetrogradeFactor::Retrograde => R::atan2(R::one(), t),
        };
        Ok(half.double().round()?)
    }
    let Ok(incl) = rounded!(incl(x, y, factor));
    incl
}

/// Inertial components of the vector `x f + y g` of the equinoctial frame with
/// the inclination components `h = tan(i/2)^I cos(raan)` and
/// `k = tan(i/2)^I sin(raan)`: `f = (1 + h^2 - k^2, 2 h k, -2 I k)` and
/// `g = (2 I h k, I (1 - h^2 + k^2), 2 h)`, both over `1 + h^2 + k^2`.
#[inline(always)]
fn inertial<R: Real>(
    x: R,
    y: R,
    (h, k): (f64, f64),
    factor: RetrogradeFactor,
) -> Result<[f64; 3], Undecided> {
    let sign = factor.sign();
    let (h2, k2) = (R::product(h, h), R::product(k, k));
    let hk = R::product(2.0 * h, k);
    let scale = R::one() / (R::one() + (h2 + k2));
    let z = (y.times(h) - x.times(sign * k)).double();
    let y = y.times(sign);
    round3([
        (x * (R::one() + (h2 - k2)) + y * hk) * scale,
        (x * hk + y * (R::one() - (h2 - k2))) * scale,
        z * scale,
    ])
}

/// `sqrt(x^2 + y^2)` in double precision. Kept local: `vec3` has no form for two
/// components.
fn norm(x: f64, y: f64) -> f64 {
    let largest = x.abs().max(y.abs());
    if (1.0e-140..=1.0e140).contains(&largest) {
        (x * x + y * y).sqrt()
    } else {
        libm::hypot(x, y)
    }
}

/// Treat a pair below `ZERO_FRACTION`, and a component below `ZERO_FRACTION`
/// times the length of its pair, as zero. Pairs whose norm overflows are
/// returned unchanged so the range checks refuse them.
fn negligible_to_zero(x: f64, y: f64) -> (f64, f64) {
    let norm = norm(x, y);
    if !norm.is_finite() {
        (x, y)
    } else if norm < ZERO_FRACTION {
        (0.0, 0.0)
    } else {
        (zero_if_negligible(x, norm), zero_if_negligible(y, norm))
    }
}

/// Validate the common fields and input ranges of `ClassicalElements` before
/// element conversion, returning `(ecc, incl)` with values below
/// `ZERO_FRACTION` replaced by zero.
fn validate_coe_basic(coe: &ClassicalElements) -> Result<(f64, f64), EquinoctialError> {
    if !coe.p.is_finite() {
        return Err(ElementsError::NonFinite { field: "p" }.into());
    }
    if coe.p <= 0.0 {
        return Err(ElementsError::NonPositiveSemiLatus.into());
    }
    if !in_input_range(coe.p, InputRange::Length) {
        return Err(AnomalyError::InconsistentElements { field: "p" }.into());
    }
    if !coe.ecc.is_finite() {
        return Err(ElementsError::NonFinite { field: "ecc" }.into());
    }
    if coe.ecc < 0.0 {
        return Err(AnomalyError::NegativeEccentricity.into());
    }
    if !in_input_range(coe.ecc, InputRange::Eccentricity) {
        return Err(AnomalyError::InconsistentElements { field: "ecc" }.into());
    }
    if !coe.incl.is_finite() {
        return Err(ElementsError::NonFinite { field: "incl" }.into());
    }
    if !(0.0..=PI).contains(&coe.incl) {
        return Err(AnomalyError::InconsistentElements { field: "incl" }.into());
    }
    Ok((
        zero_if_negligible(coe.ecc, 1.0),
        zero_if_negligible(coe.incl, 1.0),
    ))
}

/// Validate an angular field for finiteness and `|angle| <= MAX_ANGLE`,
/// replacing a value below `ZERO_FRACTION` by zero.
#[inline]
fn validate_angle_field(angle: f64, field: &'static str) -> Result<f64, EquinoctialError> {
    if !angle.is_finite() {
        return Err(ElementsError::NonFinite { field }.into());
    }
    if !in_input_range(angle, InputRange::Angle) {
        return Err(AnomalyError::InconsistentElements { field }.into());
    }
    Ok(zero_if_negligible(angle, 1.0))
}

/// Validate `mu` for equinoctial/MEE state reconstruction.
#[inline]
fn validate_mu_eq(mu: f64) -> Result<(), EquinoctialError> {
    if !mu.is_finite() {
        return Err(ElementsError::NonFinite { field: "mu" }.into());
    }
    if mu <= 0.0 {
        return Err(ElementsError::NonPositiveMu.into());
    }
    if !in_input_range(mu, InputRange::Mu) {
        return Err(AnomalyError::InconsistentElements { field: "mu" }.into());
    }
    Ok(())
}

/// Eccentricity and inclination components shared by both element sets, with
/// negligible components set to zero.
#[derive(Clone, Copy)]
struct Components {
    /// `(e sin(varpi), e cos(varpi))`.
    e_vec: (f64, f64),
    /// The nearest double to the eccentricity.
    ecc: f64,
    /// `tan(i/2)^I (cos(raan), sin(raan))`.
    node: (f64, f64),
    factor: RetrogradeFactor,
}

impl Components {
    /// Check the eccentricity against its range.
    fn new(
        e_vec: (f64, f64),
        node: (f64, f64),
        factor: RetrogradeFactor,
    ) -> Result<Self, EquinoctialError> {
        let e_vec = negligible_to_zero(e_vec.0, e_vec.1);
        let node = negligible_to_zero(node.0, node.1);
        if !in_input_range(norm(e_vec.0, e_vec.1), InputRange::Eccentricity) {
            return Err(AnomalyError::InconsistentElements { field: "ecc" }.into());
        }
        Ok(Self {
            e_vec,
            ecc: rounded_norm(e_vec.0, e_vec.1),
            node,
            factor,
        })
    }

    fn incl(&self) -> f64 {
        rounded_incl(self.node.0, self.node.1, self.factor)
    }

    /// Refuse the inclination at which `I` is singular. The distance to it,
    /// `2 atan(1 / t)` for the length `t` of the pair, is above
    /// `EQUATORIAL_INCL_TOL` where `t` is below its reciprocal, and below half of
    /// it from four times the reciprocal on. Only between the two does the rounded
    /// inclination decide.
    fn check_pole(&self) -> Result<(), EquinoctialError> {
        let t = norm(self.node.0, self.node.1);
        if t < 1.0 / EQUATORIAL_INCL_TOL {
            return Ok(());
        }
        if t >= 4.0 / EQUATORIAL_INCL_TOL || self.factor.is_singular_inclination(self.incl()) {
            return Err(EquinoctialError::RetrogradePole);
        }
        Ok(())
    }

    /// The conic and its longitude of periapsis `varpi`, zero for a circle.
    #[inline(always)]
    fn conic<R: Real>(&self) -> (Conic<R>, R) {
        let (y, x) = self.e_vec;
        (
            Conic::new(self.ecc, sq_sum::<R>(x, y).sqrt()),
            R::atan2(R::from_f64(y), R::from_f64(x)),
        )
    }

    /// Whether the longitude is zero and the apsides of an ellipse lie on the same
    /// axis, where the mean and the true longitude are both zero.
    fn is_apsis_on_axis(&self, longitude: f64) -> bool {
        longitude == 0.0 && self.e_vec.0 == 0.0 && self.ecc < 1.0
    }

    /// `1 - e^2`.
    #[inline(always)]
    fn one_minus_e2<R: Real>(&self) -> R {
        R::one() - sq_sum(self.e_vec.0, self.e_vec.1)
    }

    /// Classical elements from the true longitude `l = varpi + nu`.
    #[inline(always)]
    fn classical<R: Real>(
        &self,
        (p, a, incl): (f64, f64, f64),
        (varpi, nu, l): (R, R, R),
    ) -> Result<ClassicalElements, Halt<EquinoctialError>> {
        let (cos_node, sin_node) = self.node;
        let raan = R::atan2(R::from_f64(sin_node), R::from_f64(cos_node));
        let node = raan.times(self.factor.sign());
        let orbit_type = classify(self.ecc, incl);
        let mut out = ClassicalElements {
            p,
            a,
            ecc: self.ecc,
            incl,
            raan: f64::NAN,
            argp: f64::NAN,
            nu: f64::NAN,
            arglat: f64::NAN,
            truelon: f64::NAN,
            lonper: f64::NAN,
            orbit_type,
        };
        match orbit_type {
            OrbitType::EllipticalInclined => {
                out.raan = raan.round_turn()?;
                out.argp = (varpi - node).round_turn()?;
                out.nu = nu.round_turn()?;
            }
            OrbitType::EllipticalEquatorial => {
                out.nu = nu.round_turn()?;
                out.lonper = varpi.round_turn()?;
            }
            OrbitType::CircularInclined => {
                out.raan = raan.round_turn()?;
                out.arglat = (l - node).round_turn()?;
            }
            OrbitType::CircularEquatorial => out.truelon = l.round_turn()?,
        }
        Ok(out)
    }
}

/// Validate `EquinoctialElements` fields, input ranges, conic sign, and
/// non-singular inclination pole, returning the components and `lambda`.
fn validate_eq(eq: &EquinoctialElements) -> Result<(Components, f64), EquinoctialError> {
    for (value, field) in [
        (eq.a, "a"),
        (eq.h, "h"),
        (eq.k, "k"),
        (eq.p, "p"),
        (eq.q, "q"),
        (eq.lambda, "lambda"),
    ] {
        if !value.is_finite() {
            return Err(ElementsError::NonFinite { field }.into());
        }
    }
    let components = Components::new((eq.h, eq.k), (eq.q, eq.p), eq.retrograde)?;
    let ecc = components.ecc;
    if is_parabolic(ecc) {
        return Err(EquinoctialError::ParabolicEquinoctial);
    }
    if (ecc < 1.0 && eq.a <= 0.0) || (ecc > 1.0 && eq.a >= 0.0) {
        return Err(ElementsError::NonPositiveSemiLatus.into());
    }
    if !in_input_range(eq.a, InputRange::SemiMajorAxis) {
        return Err(AnomalyError::InconsistentElements { field: "a" }.into());
    }
    components.check_pole()?;
    let lambda_in_range = if ecc < 1.0 {
        in_input_range(eq.lambda, InputRange::Angle)
    } else {
        eq.lambda.abs() <= MAX_OPEN_MEAN_ANOMALY
    };
    if !lambda_in_range {
        return Err(AnomalyError::InconsistentElements { field: "lambda" }.into());
    }
    Ok((components, zero_if_negligible(eq.lambda, 1.0)))
}

/// The nearest doubles to `tan(i/2)^I (cos(raan), sin(raan))` for `i` in
/// `[0, pi]` outside the singular pole.
#[inline(always)]
fn inclination_components<R: Real>(
    incl: f64,
    raan: f64,
    factor: RetrogradeFactor,
) -> Result<(f64, f64), Undecided> {
    let (s, c) = R::from_f64(0.5 * incl).sin_cos();
    let t = match factor {
        RetrogradeFactor::Prograde => s / c,
        RetrogradeFactor::Retrograde => c / s,
    };
    let (sin_node, cos_node) = R::from_f64(raan).sin_cos();
    Ok(((t * cos_node).round()?, (t * sin_node).round()?))
}

/// Validated classical elements: `raan` (zero when equatorial) and the terms of
/// the longitude of periapsis `varpi = I raan + argp` with the true anomaly. A
/// circular type has the eccentricity and `argp` zero and the argument of
/// latitude or the true longitude in place of `nu`.
#[derive(Clone, Copy)]
struct CoeInput {
    ecc: f64,
    incl: f64,
    raan: f64,
    argp: f64,
    nu: f64,
    factor: RetrogradeFactor,
}

impl CoeInput {
    /// Check the elements that the orbit type of `coe` requires.
    fn new(
        coe: &ClassicalElements,
        ecc: f64,
        incl: f64,
        factor: RetrogradeFactor,
    ) -> Result<Self, EquinoctialError> {
        let equatorial = is_equatorial(incl);
        let circular = matches!(
            coe.orbit_type,
            OrbitType::CircularInclined | OrbitType::CircularEquatorial
        );
        if circular && ecc >= CIRCULAR_ECC_TOL {
            return Err(AnomalyError::InconsistentElements { field: "ecc" }.into());
        }
        let equatorial_type = matches!(
            coe.orbit_type,
            OrbitType::EllipticalEquatorial | OrbitType::CircularEquatorial
        );
        if (equatorial_type || circular) && equatorial != equatorial_type {
            return Err(AnomalyError::InconsistentElements { field: "incl" }.into());
        }
        let raan = if equatorial_type {
            0.0
        } else {
            validate_angle_field(coe.raan, "raan")?
        };
        let argp = match coe.orbit_type {
            OrbitType::EllipticalInclined => validate_angle_field(coe.argp, "argp")?,
            OrbitType::EllipticalEquatorial => validate_angle_field(coe.lonper, "lonper")?,
            OrbitType::CircularInclined | OrbitType::CircularEquatorial => 0.0,
        };
        let nu = match coe.orbit_type {
            OrbitType::CircularInclined => validate_angle_field(coe.arglat, "arglat")?,
            OrbitType::CircularEquatorial => validate_angle_field(coe.truelon, "truelon")?,
            _ => validate_angle_field(coe.nu, "nu")?,
        };
        Ok(Self {
            ecc: if circular { 0.0 } else { ecc },
            incl,
            raan,
            argp,
            nu,
            factor,
        })
    }

    #[inline(always)]
    fn varpi<R: Real>(&self) -> R {
        R::from_f64(self.factor.sign() * self.raan) + R::from_f64(self.argp)
    }

    /// `varpi + nu`.
    #[inline(always)]
    fn true_longitude<R: Real>(&self) -> R {
        R::sum3(self.factor.sign() * self.raan, self.argp, self.nu)
    }

    /// The nearest doubles to `e (sin(varpi), cos(varpi))`.
    #[inline(always)]
    fn eccentricity_components<R: Real>(&self) -> Result<(f64, f64), Undecided> {
        if self.ecc == 0.0 {
            return Ok((0.0, 0.0));
        }
        let (s, c) = self.varpi::<R>().sin_cos();
        Ok((s.times(self.ecc).round()?, c.times(self.ecc).round()?))
    }

    /// Mean anomaly. Refuses an open-orbit true anomaly at or beyond the
    /// asymptote.
    #[inline(always)]
    fn mean_anomaly<R: Real>(&self) -> Result<R, Halt<EquinoctialError>> {
        let nu: R = true_anomaly(self.ecc, self.nu)?;
        Ok(Conic::from_f64(self.ecc).mean_from_true(nu, self.nu)?)
    }
}

/// Convert classical elements to mean-longitude equinoctial elements
/// (Broucke & Cefola 1972; Battin 1999).
///
/// # Input range
///
/// Accepts `p` in `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km), `|a|` in
/// `MIN_SEMI_MAJOR_AXIS..=MAX_SEMI_MAJOR_AXIS` (`1e-21..=1e25` km) with the sign
/// of `a` matching the conic, `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`)
/// outside the parabolic band, `incl` in `[0, pi]` away from the singular pole
/// of `factor`, required angles up to `MAX_ANGLE` (`1e9` rad), and a hyperbolic
/// `nu` as [`crate::astro::true_to_eccentric`]. An `ecc`, `incl`, or required
/// angle below `ZERO_FRACTION` (`1e-20`) is treated as zero.
///
/// # Errors
///
/// Returns [`EquinoctialError::ParabolicEquinoctial`] for parabolic orbits,
/// [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `factor`, or propagates element/anomaly validation errors.
pub fn coe2eq(
    coe: &ClassicalElements,
    factor: RetrogradeFactor,
) -> Result<EquinoctialElements, EquinoctialError> {
    let (ecc, incl) = validate_coe_basic(coe)?;
    if is_parabolic(ecc) || coe.a.is_infinite() {
        return Err(EquinoctialError::ParabolicEquinoctial);
    }
    if !coe.a.is_finite() {
        return Err(ElementsError::NonFinite { field: "a" }.into());
    }
    if (ecc < 1.0 && coe.a <= 0.0)
        || (ecc > 1.0 && coe.a >= 0.0)
        || !in_input_range(coe.a, InputRange::SemiMajorAxis)
    {
        return Err(AnomalyError::InconsistentElements { field: "a" }.into());
    }
    if factor.is_singular_inclination(incl) {
        return Err(EquinoctialError::RetrogradePole);
    }
    fn convert<R: Real>(
        input: CoeInput,
        a: f64,
    ) -> Result<EquinoctialElements, Halt<EquinoctialError>> {
        let (mut h, mut k) = input.eccentricity_components::<R>()?;
        let mean = input.mean_anomaly::<R>()?;
        let varpi = input.varpi::<R>();
        let lambda = if input.ecc == 0.0 {
            input.true_longitude::<R>().round_turn()?
        } else if input.ecc < 1.0 {
            (varpi + mean).round_turn()?
        } else {
            // The unreduced lambda = varpi + M starts from the angle in
            // [-pi, pi] that atan2 gives for the returned (h, k).
            (h, k) = negligible_to_zero(h, k);
            let varpi = if h != 0.0 {
                varpi.principal()?
            } else if k < 0.0 {
                R::pi()
            } else {
                R::zero()
            };
            (varpi + mean).round()?
        };
        let (q, p) = inclination_components::<R>(input.incl, input.raan, input.factor)?;
        Ok(EquinoctialElements {
            a,
            h,
            k,
            p,
            q,
            lambda,
            retrograde: input.factor,
        })
    }
    let input = CoeInput::new(coe, ecc, incl, factor)?;
    rounded!(convert(input, coe.a))
}

/// Convert mean-longitude equinoctial elements to classical elements
/// (Broucke & Cefola 1972; Battin 1999).
///
/// # Input range
///
/// Accepts `|a|` in `MIN_SEMI_MAJOR_AXIS..=MAX_SEMI_MAJOR_AXIS`
/// (`1e-21..=1e25` km),
/// `hypot(h, k) <= MAX_ECCENTRICITY` (`1e6`) outside the parabolic band,
/// `(p, q)` away from the singular inclination pole of `eq.retrograde`,
/// elliptic `|lambda| <= MAX_ANGLE` (`1e9` rad), and hyperbolic
/// `|lambda| <= MAX_OPEN_MEAN_ANOMALY` (`1e60`). A `lambda`, or a pair `(h, k)`
/// or `(p, q)`, below `ZERO_FRACTION` (`1e-20`) is treated as zero, as is a
/// component of either pair below `ZERO_FRACTION` times that pair's length.
///
/// # Errors
///
/// Returns [`EquinoctialError::ParabolicEquinoctial`] if `hypot(h, k)` lies on
/// the parabolic boundary, [`EquinoctialError::RetrogradePole`] at the singular
/// inclination for `eq.retrograde`, [`ElementsError::NonFinite`] for non-finite
/// fields, [`ElementsError::NonPositiveSemiLatus`] if `a * (1 - e^2) <= 0`, or
/// range validation errors.
pub fn eq2coe(eq: &EquinoctialElements) -> Result<ClassicalElements, EquinoctialError> {
    fn convert<R: Real>(
        components: Components,
        a: f64,
        incl: f64,
        lambda: f64,
    ) -> Result<ClassicalElements, Halt<EquinoctialError>> {
        let (conic, varpi) = components.conic::<R>();
        let p = (R::from_f64(a) * components.one_minus_e2()).round()?;
        let nu = conic.true_from_mean(R::from_f64(lambda) - varpi);
        components.classical((p, a, incl), (varpi, nu, varpi + nu))
    }
    let (components, lambda) = validate_eq(eq)?;
    rounded!(convert(components, eq.a, components.incl(), lambda))
}

/// Convert classical elements to modified equinoctial elements
/// (Walker, Ireland & Owens 1985).
///
/// Supports elliptic, circular, parabolic, and hyperbolic orbits.
///
/// # Input range
///
/// Accepts `p` in `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km),
/// `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`), `incl` in `[0, pi]` away from the
/// singular pole of `factor`, required angles up to `MAX_ANGLE` (`1e9` rad),
/// and for `ecc >= 1` a `nu` short of the asymptote, `1 + e cos(nu) > 0`. An
/// `ecc`, `incl`, or required angle below `ZERO_FRACTION` (`1e-20`) is treated as
/// zero.
///
/// # Errors
///
/// Returns [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `factor`, or propagates element/open-orbit asymptote errors.
pub fn coe2mee(
    coe: &ClassicalElements,
    factor: RetrogradeFactor,
) -> Result<ModifiedEquinoctialElements, EquinoctialError> {
    let (ecc, incl) = validate_coe_basic(coe)?;
    if factor.is_singular_inclination(incl) {
        return Err(EquinoctialError::RetrogradePole);
    }
    fn convert<R: Real>(
        input: CoeInput,
        p: f64,
    ) -> Result<ModifiedEquinoctialElements, Halt<EquinoctialError>> {
        if input.ecc >= 1.0 {
            // Refuse a true anomaly at or beyond the asymptote.
            let w = R::one() + R::from_f64(input.nu).sin_cos().1.times(input.ecc);
            if w.sign()?.is_le() {
                return Err(EquinoctialError::from(beyond_asymptote(input.nu, input.ecc)).into());
            }
        }
        let (g, f) = input.eccentricity_components::<R>()?;
        let (h, k) = inclination_components::<R>(input.incl, input.raan, input.factor)?;
        Ok(ModifiedEquinoctialElements {
            p,
            f,
            g,
            h,
            k,
            l: input.true_longitude::<R>().round_turn()?,
            retrograde: input.factor,
        })
    }
    let input = CoeInput::new(coe, ecc, incl, factor)?;
    rounded!(convert(input, coe.p))
}

/// Validate `ModifiedEquinoctialElements` fields, input ranges, and non-singular
/// inclination pole, returning the components and `L`.
fn validate_mee(mee: &ModifiedEquinoctialElements) -> Result<(Components, f64), EquinoctialError> {
    if !mee.p.is_finite() {
        return Err(ElementsError::NonFinite { field: "p" }.into());
    }
    if mee.p <= 0.0 {
        return Err(ElementsError::NonPositiveSemiLatus.into());
    }
    if !in_input_range(mee.p, InputRange::Length) {
        return Err(AnomalyError::InconsistentElements { field: "p" }.into());
    }
    for (value, field) in [(mee.f, "f"), (mee.g, "g"), (mee.h, "h"), (mee.k, "k")] {
        if !value.is_finite() {
            return Err(ElementsError::NonFinite { field }.into());
        }
    }
    let l = validate_angle_field(mee.l, "l")?;
    let components = Components::new((mee.g, mee.f), (mee.h, mee.k), mee.retrograde)?;
    components.check_pole()?;
    Ok((components, l))
}

/// `(sin(L), cos(L), w)` with `w = 1 + f cos(L) + g sin(L) = p / r`, at least
/// `1 - e > 0` on an ellipse. Refuses a parabola or hyperbola with `w` below
/// `MIN_ASYMPTOTE_DENOM`.
#[inline(always)]
fn longitude_terms<R: Real>(
    components: &Components,
    l: f64,
) -> Result<(R, R, R), Halt<EquinoctialError>> {
    let (g, f) = components.e_vec;
    let (s, c) = R::from_f64(l).sin_cos();
    let w = R::one() + (c.times(f) + s.times(g));
    if components.ecc >= 1.0 && w.less_than(MIN_ASYMPTOTE_DENOM)? {
        return Err(Halt::Refused(ElementsError::DegenerateOrbit.into()));
    }
    Ok((s, c, w))
}

/// Refuses a true longitude `l` at or beyond the asymptote of a parabola or
/// hyperbola, `1 + f cos(L) + g sin(L) <= 0`.
#[inline(always)]
fn check_asymptote<R: Real>(components: &Components, l: f64) -> Result<(), Halt<EquinoctialError>> {
    if !is_open_orbit(components.ecc) {
        return Ok(());
    }
    let (g, f) = components.e_vec;
    // Only at L = 0 can the sum be exactly zero.
    let beyond = if l == 0.0 {
        f <= -1.0
    } else {
        let (s, c) = R::from_f64(l).sin_cos();
        (R::one() + (c.times(f) + s.times(g))).sign()?.is_le()
    };
    if beyond {
        return Err(Halt::Refused(ElementsError::DegenerateOrbit.into()));
    }
    Ok(())
}

/// Convert modified equinoctial elements to classical elements
/// (Walker, Ireland & Owens 1985).
///
/// # Input range
///
/// Accepts `p` in `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km),
/// `hypot(f, g) <= MAX_ECCENTRICITY` (`1e6`), `(h, k)` away from the singular
/// inclination pole of `mee.retrograde`, `|l| <= MAX_ANGLE` (`1e9` rad), and
/// for `f^2 + g^2 >= 1` `1 + f cos(L) + g sin(L) > 0`, short of the
/// asymptote. An `l`, or a pair `(f, g)` or `(h, k)`, below `ZERO_FRACTION`
/// (`1e-20`) is treated as zero, as is a component of either pair below
/// `ZERO_FRACTION` times that pair's length.
///
/// # Errors
///
/// Returns [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `mee.retrograde`, [`ElementsError::NonFinite`],
/// [`ElementsError::NonPositiveSemiLatus`], [`ElementsError::DegenerateOrbit`]
/// at or beyond the asymptote, or range
/// validation errors.
pub fn mee2coe(mee: &ModifiedEquinoctialElements) -> Result<ClassicalElements, EquinoctialError> {
    fn convert<R: Real>(
        components: Components,
        p: f64,
        incl: f64,
        l: f64,
    ) -> Result<ClassicalElements, Halt<EquinoctialError>> {
        check_asymptote::<R>(&components, l)?;
        let a = if is_parabolic(components.ecc) {
            f64::INFINITY
        } else {
            (R::from_f64(p) / components.one_minus_e2()).round()?
        };
        let (_, varpi) = components.conic::<R>();
        let l = R::from_f64(l);
        components.classical((p, a, incl), (varpi, l - varpi, l))
    }
    let (components, l) = validate_mee(mee)?;
    rounded!(convert(components, mee.p, components.incl(), l))
}

/// Inertial state in the equinoctial frame, shared by `rv2eq` and `rv2mee`.
struct FrameState<R> {
    state: State<R>,
    factor: RetrogradeFactor,
    /// `tan(i/2)^I (cos(raan), sin(raan))`.
    node: (R, R),
}

impl<R: Real> FrameState<R> {
    /// With the angular momentum `h`, `tan(i/2)^I (cos(raan), sin(raan)) =
    /// (-h_y, h_x) / (|h| + I h_z)`.
    #[inline(always)]
    fn new(
        r: [f64; 3],
        v: [f64; 3],
        mu: f64,
        factor: RetrogradeFactor,
    ) -> Result<Self, Halt<EquinoctialError>> {
        let state = State::<R>::new(r, v, mu)?;
        // The sine of the angle to a pole is |h_xy| / |h|. The inclination is only
        // needed where that is not certainly above three times the tolerance.
        let limit = 9.0 * EQUATORIAL_INCL_TOL * EQUATORIAL_INCL_TOL * state.h_sq.magnitude();
        let far_from_poles = state.h_xy_sq.approx() - 1.01 * state.h_xy_sq.error() > limit;
        if !far_from_poles && factor.is_singular_inclination(state.inclination()?) {
            return Err(EquinoctialError::RetrogradePole.into());
        }
        let [hx, hy, hz] = state.h;
        let hz = hz.times(factor.sign());
        let node = if hz.approx() < 0.0 {
            // |h| + h_z = (h_x^2 + h_y^2) / (|h| - h_z) without cancellation.
            let d = (state.h_mag - hz) / state.h_xy_sq;
            (-(hy * d), hx * d)
        } else {
            let d = state.h_mag + hz;
            (-(hy / d), hx / d)
        };
        Ok(Self {
            state,
            factor,
            node,
        })
    }

    /// Frame components `(u_x - I u_z k, I u_y + u_z h)` of a vector `u` of the
    /// orbital plane, for `(h, k)` the inclination components.
    #[inline(always)]
    fn components(&self, u: [R; 3]) -> (R, R) {
        let sign = self.factor.sign();
        (
            u[0] - (u[2] * self.node.1).times(sign),
            u[1].times(sign) + u[2] * self.node.0,
        )
    }

    /// `e (cos(varpi), sin(varpi))`.
    #[inline(always)]
    fn e_vec(&self) -> (R, R) {
        let (f, g) = self.components(self.state.mu_e);
        let mu = R::from_f64(self.state.mu);
        (f / mu, g / mu)
    }

    /// The nearest doubles to [`Self::e_vec`]. Those of a nearly circular orbit need
    /// more digits than anything else and get them alone.
    #[inline(always)]
    fn round_e_vec(&self, e_vec: (R, R)) -> Result<(f64, f64), EquinoctialError> {
        fn round<R: Real>(
            r: [f64; 3],
            v: [f64; 3],
            mu: f64,
            factor: RetrogradeFactor,
        ) -> Result<(f64, f64), Halt<EquinoctialError>> {
            let (f, g) = FrameState::<R>::new(r, v, mu, factor)?.e_vec();
            Ok((f.round()?, g.round()?))
        }
        if let (Ok(f), Ok(g)) = (e_vec.0.round(), e_vec.1.round()) {
            return Ok((f, g));
        }
        let State { r, v, mu, .. } = self.state;
        more_digits(|| rounded_from_dd!(round(r, v, mu, self.factor)))
    }

    /// True longitude in `[-pi, pi]`.
    #[inline(always)]
    fn true_longitude(&self) -> R {
        let (x, y) = self.components(self.state.position());
        R::atan2(y, x)
    }
}

/// Convert an inertial Cartesian state to mean-longitude equinoctial elements
/// (Broucke & Cefola 1972; Battin 1999).
///
/// Works uniformly across elliptic, circular, and hyperbolic orbits for both
/// [`RetrogradeFactor::Prograde`] (`I = +1`) and [`RetrogradeFactor::Retrograde`]
/// (`I = -1`).
///
/// # Input range
///
/// As [`crate::astro::rv2coe`].
///
/// # Errors
///
/// Returns [`EquinoctialError::ParabolicEquinoctial`] for parabolic orbits,
/// [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `factor`, or propagates state/element validation errors.
pub fn rv2eq(
    r: [f64; 3],
    v: [f64; 3],
    mu: f64,
    factor: RetrogradeFactor,
) -> Result<EquinoctialElements, EquinoctialError> {
    fn convert<R: Real>(
        r: [f64; 3],
        v: [f64; 3],
        mu: f64,
        factor: RetrogradeFactor,
    ) -> Result<EquinoctialElements, Halt<EquinoctialError>> {
        let frame = FrameState::<R>::new(r, v, mu, factor)?;
        let state = &frame.state;
        let e = state.eccentricity();
        let ecc = state
            .round_eccentricity(e)
            .map_err(EquinoctialError::from)?;
        if is_parabolic(ecc) {
            return Err(EquinoctialError::ParabolicEquinoctial.into());
        }
        let (f, g) = frame.e_vec();
        let (mut k, mut h) = frame.round_e_vec((f, g))?;
        let lambda = if ecc < 1.0 {
            // lambda = L - (nu - E) - e sin(E), without a loss of digits near a circle:
            // tan((nu - E) / 2) = e sin(nu) / (1 + b + e cos(nu)) with
            // b = sqrt(1 - e^2) = |h| sqrt(mu / a) / mu, and
            // mu e sin(E) = (r . v) sqrt(mu / a).
            let n = state.mu_over_a.sqrt();
            let (e_sin, e_cos) = state.apsis_direction();
            let one_plus_b = state.r_mag * (R::from_f64(state.mu) + state.h_mag * n);
            let half = R::atan2(e_sin, one_plus_b + e_cos);
            let kepler = state.r_dot_v * n / R::from_f64(state.mu);
            (frame.true_longitude() - (half.double() + kepler)).round_turn()?
        } else {
            // e sinh(H) = (r . v) sqrt(-mu / a) / mu. The unreduced
            // lambda = varpi + M starts from the angle in [-pi, pi] that atan2
            // gives for the returned (h, k).
            (h, k) = negligible_to_zero(h, k);
            let varpi = R::atan2(
                if h == 0.0 { R::zero() } else { g },
                if k == 0.0 { R::zero() } else { f },
            );
            let sinh_h = state.r_dot_v * (-state.mu_over_a).sqrt() / e.times(state.mu);
            let mean = Conic::new(ecc, e).mean_from_sinh(sinh_h.asinh(), sinh_h);
            (varpi + mean).round()?
        };
        Ok(EquinoctialElements {
            a: state.semi_major_axis()?,
            h,
            k,
            p: frame.node.1.round()?,
            q: frame.node.0.round()?,
            lambda,
            retrograde: factor,
        })
    }
    let (r, v) = checked_state(r, v, mu)?;
    rounded!(convert(r, v, mu, factor))
}

/// Convert mean-longitude equinoctial elements to an inertial Cartesian state
/// (Broucke & Cefola 1972; Battin 1999).
///
/// Works uniformly across elliptic, circular, and hyperbolic orbits for both
/// [`RetrogradeFactor::Prograde`] and [`RetrogradeFactor::Retrograde`]. A
/// hyperbolic state is evaluated from `(sinh(H), cosh(H) - 1)` in the perifocal
/// basis rotated by `varpi = atan2(h, k)`.
///
/// # Input range
///
/// As [`eq2coe`], with `mu` in `MIN_MU..=MAX_MU` (`1e-9..=1e15` km^3/s^2).
///
/// # Errors
///
/// Returns [`EquinoctialError::ParabolicEquinoctial`] for parabolic orbits,
/// [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `eq.retrograde`, [`ElementsError::NonFinite`] for non-finite inputs,
/// [`ElementsError::NonPositiveMu`] if `mu <= 0`,
/// [`ElementsError::NonPositiveSemiLatus`] if `a * (1 - e^2) <= 0`, or range
/// validation errors.
pub fn eq2rv(eq: &EquinoctialElements, mu: f64) -> Result<([f64; 3], [f64; 3]), EquinoctialError> {
    fn convert<R: Real>(
        components: Components,
        a: f64,
        lambda: f64,
        mu: f64,
    ) -> Result<([f64; 3], [f64; 3]), Halt<EquinoctialError>> {
        let (conic, varpi) = components.conic::<R>();
        let middle = conic.middle_from_mean(R::from_f64(lambda) - varpi);
        let a = R::from_f64(a.abs());
        let (position, velocity) = conic.perifocal(middle);
        let speed = (R::from_f64(mu) / a).sqrt();
        // Turn the perifocal vectors by varpi.
        let (y, x) = components.e_vec;
        let (s, c) = if components.ecc == 0.0 {
            (R::zero(), R::one())
        } else {
            let e = sq_sum::<R>(x, y).sqrt();
            (R::from_f64(y) / e, R::from_f64(x) / e)
        };
        let turned = |(x, y): (R, R), scale: R| {
            let (x, y) = (scale * x, scale * y);
            inertial(
                x * c - y * s,
                x * s + y * c,
                components.node,
                components.factor,
            )
        };
        Ok((turned(position, a)?, turned(velocity, speed)?))
    }
    validate_mu_eq(mu)?;
    let (components, lambda) = validate_eq(eq)?;
    rounded!(convert(components, eq.a, lambda, mu))
}

/// Convert an inertial Cartesian state to modified equinoctial elements
/// (Walker, Ireland & Owens 1985).
///
/// Works uniformly without singularities across circular, elliptic, parabolic,
/// and hyperbolic orbits (except at the inclination pole of `factor`).
///
/// # Input range
///
/// As [`crate::astro::rv2coe`].
///
/// # Errors
///
/// Returns [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `factor`, or propagates state validation errors.
pub fn rv2mee(
    r: [f64; 3],
    v: [f64; 3],
    mu: f64,
    factor: RetrogradeFactor,
) -> Result<ModifiedEquinoctialElements, EquinoctialError> {
    fn convert<R: Real>(
        r: [f64; 3],
        v: [f64; 3],
        mu: f64,
        factor: RetrogradeFactor,
    ) -> Result<ModifiedEquinoctialElements, Halt<EquinoctialError>> {
        let frame = FrameState::<R>::new(r, v, mu, factor)?;
        let (f, g) = frame.round_e_vec(frame.e_vec())?;
        Ok(ModifiedEquinoctialElements {
            p: frame.state.semi_latus_rectum()?,
            f,
            g,
            h: frame.node.0.round()?,
            k: frame.node.1.round()?,
            l: frame.true_longitude().round_turn()?,
            retrograde: factor,
        })
    }
    let (r, v) = checked_state(r, v, mu)?;
    rounded!(convert(r, v, mu, factor))
}

/// Convert modified equinoctial elements to an inertial Cartesian state
/// (Walker, Ireland & Owens 1985): `r = p / w (cos(L) f + sin(L) g)` and
/// `v = sqrt(mu / p) (-(sin(L) + g) f + (cos(L) + f) g)` with
/// `w = 1 + f cos(L) + g sin(L)`.
///
/// Works uniformly across circular, elliptic, parabolic, and hyperbolic orbits
/// for both [`RetrogradeFactor::Prograde`] and [`RetrogradeFactor::Retrograde`].
///
/// # Input range
///
/// As [`mee2coe`], with `mu` in `MIN_MU..=MAX_MU` (`1e-9..=1e15` km^3/s^2) and
/// for `f^2 + g^2 >= 1` `1 + f cos(L) + g sin(L) >= 5e-31`.
///
/// # Errors
///
/// Returns [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `mee.retrograde`, [`ElementsError::NonFinite`],
/// [`ElementsError::NonPositiveMu`], [`ElementsError::NonPositiveSemiLatus`],
/// [`ElementsError::DegenerateOrbit`] when `1 + f cos(L) + g sin(L)` is outside
/// the range above, or range validation errors.
pub fn mee2rv(
    mee: &ModifiedEquinoctialElements,
    mu: f64,
) -> Result<([f64; 3], [f64; 3]), EquinoctialError> {
    fn convert<R: Real>(
        components: Components,
        p: f64,
        l: f64,
        mu: f64,
    ) -> Result<([f64; 3], [f64; 3]), Halt<EquinoctialError>> {
        let (s, c, w) = longitude_terms::<R>(&components, l)?;
        let (g, f) = components.e_vec;
        let p = R::from_f64(p);
        let r = p / w;
        let speed = (R::from_f64(mu) / p).sqrt();
        let (node, factor) = (components.node, components.factor);
        Ok((
            inertial(r * c, r * s, node, factor)?,
            inertial(
                -(speed * (s + R::from_f64(g))),
                speed * (c + R::from_f64(f)),
                node,
                factor,
            )?,
        ))
    }
    validate_mu_eq(mu)?;
    let (components, l) = validate_mee(mee)?;
    rounded!(convert(components, mee.p, l, mu))
}

/// Convert mean-longitude equinoctial elements to modified equinoctial elements
/// (Broucke & Cefola 1972; Walker, Ireland & Owens 1985).
///
/// # Input range
///
/// As [`eq2coe`].
///
/// # Errors
///
/// Returns [`EquinoctialError::ParabolicEquinoctial`] for parabolic orbits,
/// [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `eq.retrograde`, [`ElementsError::NonFinite`] for non-finite fields,
/// [`ElementsError::NonPositiveSemiLatus`] if `a * (1 - e^2) <= 0`, or
/// propagates anomaly/range validation errors.
pub fn eq2mee(eq: &EquinoctialElements) -> Result<ModifiedEquinoctialElements, EquinoctialError> {
    fn convert<R: Real>(
        components: Components,
        a: f64,
        lambda: f64,
    ) -> Result<(f64, f64), Halt<EquinoctialError>> {
        let (conic, varpi) = components.conic::<R>();
        let p = (R::from_f64(a) * components.one_minus_e2()).round()?;
        if components.is_apsis_on_axis(lambda) {
            return Ok((p, 0.0));
        }
        let nu = conic.true_from_mean(R::from_f64(lambda) - varpi);
        Ok((p, (varpi + nu).round_turn()?))
    }
    let (components, lambda) = validate_eq(eq)?;
    let (p, l) = rounded!(convert(components, eq.a, lambda))?;
    Ok(ModifiedEquinoctialElements {
        p,
        f: components.e_vec.1,
        g: components.e_vec.0,
        h: components.node.0,
        k: components.node.1,
        l,
        retrograde: eq.retrograde,
    })
}

/// Convert modified equinoctial elements to mean-longitude equinoctial elements
/// (Broucke & Cefola 1972; Walker, Ireland & Owens 1985).
///
/// # Input range
///
/// As [`mee2coe`].
///
/// # Errors
///
/// Returns [`EquinoctialError::ParabolicEquinoctial`] for parabolic orbits,
/// [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `mee.retrograde`, or propagates element/open-orbit anomaly errors.
pub fn mee2eq(mee: &ModifiedEquinoctialElements) -> Result<EquinoctialElements, EquinoctialError> {
    fn convert<R: Real>(
        components: Components,
        p: f64,
        l: f64,
    ) -> Result<(f64, f64), Halt<EquinoctialError>> {
        check_asymptote::<R>(&components, l)?;
        if is_parabolic(components.ecc) {
            return Err(EquinoctialError::ParabolicEquinoctial.into());
        }
        let (conic, varpi) = components.conic::<R>();
        let a = (R::from_f64(p) / components.one_minus_e2()).round()?;
        if components.is_apsis_on_axis(l) {
            return Ok((a, 0.0));
        }
        let nu = R::from_f64(l) - varpi;
        let lambda = varpi + conic.mean_from_true(nu, nu.approx())?;
        let lambda = if conic.is_elliptic() {
            lambda.round_turn()?
        } else {
            lambda.round()?
        };
        Ok((a, lambda))
    }
    let (components, l) = validate_mee(mee)?;
    let (a, lambda) = rounded!(convert(components, mee.p, l))?;
    Ok(EquinoctialElements {
        a,
        h: components.e_vec.0,
        k: components.e_vec.1,
        p: components.node.1,
        q: components.node.0,
        lambda,
        retrograde: mee.retrograde,
    })
}
