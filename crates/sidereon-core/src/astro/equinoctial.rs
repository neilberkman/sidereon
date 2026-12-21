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
//! State-vector and element conversions use double-word arithmetic (Dekker, "A
//! Floating-Point Technique for Extending the Available Precision", 1971;
//! Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust
//! Geometric Predicates", 1997) across both [`RetrogradeFactor::Prograde`]
//! (`I = +1`) and [`RetrogradeFactor::Retrograde`] (`I = -1`) frames so
//! high-eccentricity, near-parabolic, near-circular, and large-angle inputs
//! avoid cancellation. Inputs are checked against the shared range documented
//! in [`crate::astro::anomaly`].

use core::f64::consts::PI;

use crate::astro::anomaly::{
    dd_atan2, dd_sin_cos, dd_sinh_cosh_m1, hyperbolic_eccentric_to_true_dd,
    hyperbolic_mean_from_sinh_dd, in_input_range, is_open_orbit, is_parabolic, reduce_centered_dd,
    solve_elliptic_kepler_dd, solve_hyperbolic_kepler_dd, true_to_mean_dd, wrap_dd_2pi,
    zero_if_negligible, AnomalyError, Dd, InputRange, MAX_OPEN_MEAN_ANOMALY, MIN_OPEN_ORBIT_DENOM,
    ZERO_FRACTION,
};
use crate::astro::elements::{
    classify, combine_axes, is_equatorial, ClassicalElements, DdVec3, ElementsError, OrbitType,
    StateCore, CIRCULAR_ECC_TOL, EQUATORIAL_INCL_TOL,
};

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

/// Wrap a double-word angle near `[-3*pi, 3*pi]` into `[-pi, pi]`.
#[inline]
fn wrap_dd_centered(mut a: Dd) -> Dd {
    while a.sub(Dd::PI).neg().is_negative() {
        a = a.sub(Dd::TAU);
    }
    while a.add(Dd::PI).is_negative() {
        a = a.add(Dd::TAU);
    }
    a
}

/// `x^2 + y^2` in double-word arithmetic.
#[inline]
fn sq_sum(x: f64, y: f64) -> Dd {
    Dd::two_prod(x, x).add(Dd::two_prod(y, y))
}

/// `(x, y)`, both set to zero when `hypot(x, y)` is below `ZERO_FRACTION`, and
/// each component below `ZERO_FRACTION` times `hypot(x, y)` set to zero. Pairs
/// whose norm overflows are returned unchanged so range checks refuse them.
fn negligible_to_zero(x: f64, y: f64) -> (f64, f64) {
    let norm = libm::hypot(x, y);
    if !norm.is_finite() {
        (x, y)
    } else if norm < ZERO_FRACTION {
        (0.0, 0.0)
    } else {
        (zero_if_negligible(x, norm), zero_if_negligible(y, norm))
    }
}

/// Equinoctial frame basis vectors `(f_axis, g_axis)` from the inclination
/// components `hx = tan(i/2)^I cos(raan)` and `hy = tan(i/2)^I sin(raan)`
/// (Broucke & Cefola 1972; Walker, Ireland & Owens 1985).
fn equinoctial_axes_dd(hx: Dd, hy: Dd, factor: RetrogradeFactor) -> (DdVec3, DdVec3) {
    let hx2 = hx.mul(hx);
    let hy2 = hy.mul(hy);
    let diff = hx.sub(hy).mul(hx.add(hy));
    let fact = Dd::ONE.div(Dd::ONE.add(hx2).add(hy2));
    let ux = Dd::ONE.add(diff).mul(fact);
    let uy = hx.mul(hy).mul(fact).mul_f64(2.0);
    let uz = hy.mul(fact).mul_f64(2.0);
    let vy = Dd::ONE.sub(diff).mul(fact);
    let vz = hx.mul(fact).mul_f64(2.0);
    match factor {
        RetrogradeFactor::Prograde => (DdVec3::new(ux, uy, uz.neg()), DdVec3::new(uy, vy, vz)),
        RetrogradeFactor::Retrograde => {
            (DdVec3::new(ux, uy, uz), DdVec3::new(uy.neg(), vy.neg(), vz))
        }
    }
}

/// Equinoctial eccentric longitude `LE` to true longitude `Lv` in double-word
/// arithmetic (Broucke & Cefola 1972).
fn eq_eccentric_to_true_dd(ex: Dd, ey: Dd, le_dd: Dd) -> Dd {
    let eps = Dd::ONE.sub(ex.mul(ex)).sub(ey.mul(ey)).sqrt();
    let (s, c) = dd_sin_cos(wrap_dd_centered(le_dd));
    let num = ex.mul(s).sub(ey.mul(c));
    let den = eps.add(Dd::ONE).sub(ex.mul(c)).sub(ey.mul(s));
    le_dd.add(dd_atan2(num, den).mul_f64(2.0))
}

/// Equinoctial true longitude `Lv` to eccentric longitude `LE` in double-word
/// arithmetic (Broucke & Cefola 1972).
fn eq_true_to_eccentric_dd(ex: Dd, ey: Dd, lv_dd: Dd) -> Dd {
    let eps = Dd::ONE.sub(ex.mul(ex)).sub(ey.mul(ey)).sqrt();
    let (s, c) = dd_sin_cos(wrap_dd_centered(lv_dd));
    let num = ey.mul(c).sub(ex.mul(s));
    let den = eps.add(Dd::ONE).add(ex.mul(c)).add(ey.mul(s));
    lv_dd.add(dd_atan2(num, den).mul_f64(2.0))
}

/// Equinoctial eccentric longitude `LE` to mean longitude
/// `LM = LE - ex sin(LE) + ey cos(LE)` (Broucke & Cefola 1972).
#[inline]
fn eq_eccentric_to_mean_dd(ex: Dd, ey: Dd, le_dd: Dd) -> Dd {
    let (s, c) = dd_sin_cos(wrap_dd_centered(le_dd));
    le_dd.sub(ex.mul(s)).add(ey.mul(c))
}

/// Solve the equinoctial Kepler equation `LE - ex sin(LE) + ey cos(LE) = LM`
/// for `LE` in double-word arithmetic (Broucke & Cefola 1972).
///
/// Seeds `delta = LE - LM = E - M` from the classical elliptic Kepler solver,
/// then polishes `delta - (ex sin(LM + delta) - ey cos(LM + delta)) = 0` with
/// third-order Halley iterations for `0 <= e < 1`.
fn solve_equinoctial_kepler_dd(ex: Dd, ey: Dd, lm_dd: Dd) -> Dd {
    if ex.is_zero() && ey.is_zero() {
        return lm_dd;
    }
    let e = ex.mul(ex).add(ey.mul(ey)).sqrt().to_f64();
    let m_dd = wrap_dd_centered(lm_dd.sub(dd_atan2(ey, ex)));
    let (e_anom_dd, _) = solve_elliptic_kepler_dd(e, m_dd);
    let mut delta = e_anom_dd.sub(m_dd);
    for _ in 0..8 {
        let (s, c) = dd_sin_cos(wrap_dd_centered(lm_dd.add(delta)));
        let f2 = ex.mul(s).sub(ey.mul(c));
        let f1 = Dd::ONE.sub(ex.mul(c)).sub(ey.mul(s));
        let f0 = delta.sub(f2);
        let denom = f1.mul(f1).sub(f0.mul(f2).mul_f64(0.5));
        let shift = if denom.0 > 0.0 {
            f0.mul(f1).div(denom)
        } else {
            f0.div(f1)
        };
        delta = delta.sub(shift);
        if shift.0.abs() <= 1.0e-26 * delta.0.abs() {
            break;
        }
    }
    wrap_dd_centered(lm_dd.add(delta))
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

/// Validated `EquinoctialElements` components shared by `eq2coe`, `eq2rv`, and
/// `eq2mee`, with negligible components set to zero.
struct ValidatedEq {
    ecc: f64,
    h: f64,
    k: f64,
    p: f64,
    q: f64,
    incl: f64,
    lambda: f64,
}

/// Validate `EquinoctialElements` fields, input ranges, conic sign, and
/// non-singular inclination pole.
fn validate_eq(eq: &EquinoctialElements) -> Result<ValidatedEq, EquinoctialError> {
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
    let (h, k) = negligible_to_zero(eq.h, eq.k);
    let (p, q) = negligible_to_zero(eq.p, eq.q);
    let ecc = libm::hypot(h, k);
    if !in_input_range(ecc, InputRange::Eccentricity) {
        return Err(AnomalyError::InconsistentElements { field: "ecc" }.into());
    }
    if is_parabolic(ecc) {
        return Err(EquinoctialError::ParabolicEquinoctial);
    }
    if (ecc < 1.0 && eq.a <= 0.0) || (ecc > 1.0 && eq.a >= 0.0) {
        return Err(ElementsError::NonPositiveSemiLatus.into());
    }
    if !in_input_range(eq.a, InputRange::Length) {
        return Err(AnomalyError::InconsistentElements { field: "a" }.into());
    }
    let incl = incl_from_tan_mag(libm::hypot(p, q), eq.retrograde);
    if eq.retrograde.is_singular_inclination(incl) {
        return Err(EquinoctialError::RetrogradePole);
    }
    let lambda_in_range = if ecc < 1.0 {
        in_input_range(eq.lambda, InputRange::Angle)
    } else {
        eq.lambda.abs() <= MAX_OPEN_MEAN_ANOMALY
    };
    if !lambda_in_range {
        return Err(AnomalyError::InconsistentElements { field: "lambda" }.into());
    }
    Ok(ValidatedEq {
        ecc,
        h,
        k,
        p,
        q,
        incl,
        lambda: zero_if_negligible(eq.lambda, 1.0),
    })
}

/// True longitude `L` from the mean longitude: the equinoctial Kepler equation
/// on an ellipse (Broucke & Cefola 1972), and `L = varpi + nu(H)` with
/// `e sinh(H) - H = lambda - varpi` on a hyperbola.
fn true_longitude_dd(ve: &ValidatedEq) -> Dd {
    let (ex, ey) = (Dd::from_f64(ve.k), Dd::from_f64(ve.h));
    if ve.ecc < 1.0 {
        let le_dd = solve_equinoctial_kepler_dd(ex, ey, reduce_centered_dd(ve.lambda));
        return eq_eccentric_to_true_dd(ex, ey, le_dd);
    }
    let varpi = dd_atan2(ey, ex);
    let e = sq_sum(ve.h, ve.k).sqrt();
    let (h_anom, _) = solve_hyperbolic_kepler_dd(e, Dd::from_f64(ve.lambda).sub(varpi));
    varpi.add(hyperbolic_eccentric_to_true_dd(e, h_anom))
}

/// Compute `tan(i/2)^I` for `i in [0, pi]` outside the singular pole.
#[inline]
fn tan_half_incl(incl: f64, factor: RetrogradeFactor) -> Result<f64, EquinoctialError> {
    if factor.is_singular_inclination(incl) {
        return Err(EquinoctialError::RetrogradePole);
    }
    Ok(match factor {
        RetrogradeFactor::Prograde => libm::tan(0.5 * incl),
        RetrogradeFactor::Retrograde => 1.0 / libm::tan(0.5 * incl),
    })
}

/// Recover inclination in `[0, pi]` from `tan_mag = hypot(p, q)` without
/// dividing by zero at `i = pi` when `factor == Retrograde`.
#[inline]
fn incl_from_tan_mag(tan_mag: f64, factor: RetrogradeFactor) -> f64 {
    match factor {
        RetrogradeFactor::Prograde => 2.0 * libm::atan(tan_mag),
        RetrogradeFactor::Retrograde => 2.0 * libm::atan2(1.0, tan_mag),
    }
}

/// Reduced double-word element components assembled into [`ClassicalElements`]
/// by [`build_coe`].
struct CoeParts {
    p: f64,
    a: f64,
    ecc: f64,
    incl: f64,
    raan_dd: Dd,
    varpi_dd: Dd,
    nu_dd: Dd,
    l_true_dd: Dd,
    factor: RetrogradeFactor,
}

/// Build `ClassicalElements` from assembled reduced double-word components.
fn build_coe(parts: CoeParts) -> ClassicalElements {
    let CoeParts {
        p,
        a,
        ecc,
        incl,
        raan_dd,
        varpi_dd,
        nu_dd,
        l_true_dd,
        factor,
    } = parts;
    debug_assert!(!factor.is_singular_inclination(incl));
    let node = raan_dd.mul_f64(factor.sign());
    let orbit_type = classify(ecc, incl);
    let mut out = ClassicalElements {
        p,
        a,
        ecc,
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
            out.raan = wrap_dd_2pi(raan_dd);
            out.argp = wrap_dd_2pi(varpi_dd.sub(node));
            out.nu = wrap_dd_2pi(nu_dd);
        }
        OrbitType::EllipticalEquatorial => {
            out.nu = wrap_dd_2pi(nu_dd);
            out.lonper = wrap_dd_2pi(varpi_dd);
        }
        OrbitType::CircularInclined => {
            out.raan = wrap_dd_2pi(raan_dd);
            out.arglat = wrap_dd_2pi(l_true_dd.sub(node));
        }
        OrbitType::CircularEquatorial => out.truelon = wrap_dd_2pi(l_true_dd),
    }
    out
}

/// Validated angles of classical elements for the equinoctial conversions.
enum CoeAngles {
    /// Eccentric types: `raan` (zero when equatorial), the longitude of
    /// periapsis `varpi = I raan + argp` in `[-pi, pi]`, and the true anomaly.
    Eccentric { raan: f64, varpi: Dd, nu: f64 },
    /// Circular types: `raan` (zero when equatorial) and the true longitude
    /// `I raan + u`.
    Circular { raan: f64, true_longitude: Dd },
}

/// Validate the angles that the orbit type of `coe` requires.
fn coe_angles(
    coe: &ClassicalElements,
    ecc: f64,
    incl: f64,
    factor: RetrogradeFactor,
) -> Result<CoeAngles, EquinoctialError> {
    let i_sign = factor.sign();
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
    Ok(match coe.orbit_type {
        OrbitType::EllipticalInclined => {
            let raan = validate_angle_field(coe.raan, "raan")?;
            let argp = validate_angle_field(coe.argp, "argp")?;
            let nu = validate_angle_field(coe.nu, "nu")?;
            let varpi = reduce_centered_dd(i_sign * raan).add(reduce_centered_dd(argp));
            CoeAngles::Eccentric {
                raan,
                varpi: wrap_dd_centered(varpi),
                nu,
            }
        }
        OrbitType::EllipticalEquatorial => {
            let lonper = validate_angle_field(coe.lonper, "lonper")?;
            let nu = validate_angle_field(coe.nu, "nu")?;
            CoeAngles::Eccentric {
                raan: 0.0,
                varpi: reduce_centered_dd(lonper),
                nu,
            }
        }
        OrbitType::CircularInclined => {
            let raan = validate_angle_field(coe.raan, "raan")?;
            let arglat = validate_angle_field(coe.arglat, "arglat")?;
            CoeAngles::Circular {
                raan,
                true_longitude: reduce_centered_dd(i_sign * raan).add(reduce_centered_dd(arglat)),
            }
        }
        OrbitType::CircularEquatorial => {
            let truelon = validate_angle_field(coe.truelon, "truelon")?;
            CoeAngles::Circular {
                raan: 0.0,
                true_longitude: reduce_centered_dd(truelon),
            }
        }
    })
}

/// Convert classical elements to mean-longitude equinoctial elements
/// (Broucke & Cefola 1972; Battin 1999).
///
/// # Input range
///
/// Accepts `p` and `|a|` in `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km) with
/// the sign of `a` matching the conic, `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`)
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
        || !in_input_range(coe.a, InputRange::Length)
    {
        return Err(AnomalyError::InconsistentElements { field: "a" }.into());
    }
    let tan_half = tan_half_incl(incl, factor)?;

    let (raan, h, k, lambda) = match coe_angles(coe, ecc, incl, factor)? {
        CoeAngles::Eccentric { raan, varpi, nu } => {
            let (sv, cv) = dd_sin_cos(varpi);
            let h_raw = sv.mul_f64(ecc).to_f64();
            let k_raw = cv.mul_f64(ecc).to_f64();
            let mean = true_to_mean_dd(ecc, nu)?;
            if ecc < 1.0 {
                (raan, h_raw, k_raw, wrap_dd_2pi(varpi.add(mean)))
            } else {
                // Canonicalize negligible (h, k) before forming unreduced
                // lambda = varpi + M_h so h and lambda stay on the same side
                // of the atan2 branch cut when passed back to validate_eq.
                let (h, k) = negligible_to_zero(h_raw, k_raw);
                let varpi_eq = if h == 0.0 && k < 0.0 {
                    Dd::PI
                } else if h == 0.0 && k > 0.0 {
                    Dd::ZERO
                } else {
                    varpi
                };
                (raan, h, k, varpi_eq.add(mean).to_f64())
            }
        }
        CoeAngles::Circular {
            raan,
            true_longitude,
        } => (raan, 0.0, 0.0, wrap_dd_2pi(true_longitude)),
    };
    let (sr, cr) = libm::sincos(raan);
    Ok(EquinoctialElements {
        a: coe.a,
        h,
        k,
        p: tan_half * sr,
        q: tan_half * cr,
        lambda,
        retrograde: factor,
    })
}

/// Convert mean-longitude equinoctial elements to classical elements
/// (Broucke & Cefola 1972; Battin 1999).
///
/// # Input range
///
/// Accepts `|a|` in `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km),
/// `hypot(h, k) <= MAX_ECCENTRICITY` (`1e6`) outside the parabolic band,
/// `(p, q)` away from the singular inclination pole of `eq.retrograde`,
/// elliptic `|lambda| <= MAX_ANGLE` (`1e9` rad), and hyperbolic
/// `|lambda| <= MAX_OPEN_MEAN_ANOMALY` (`1e24`). A `lambda`, or a pair `(h, k)`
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
    let ve = validate_eq(eq)?;
    let varpi_dd = dd_atan2(Dd::from_f64(ve.h), Dd::from_f64(ve.k));
    let l_true_dd = wrap_dd_centered(true_longitude_dd(&ve));
    Ok(build_coe(CoeParts {
        p: Dd::from_f64(eq.a)
            .mul(Dd::ONE.sub(sq_sum(ve.h, ve.k)))
            .to_f64(),
        a: eq.a,
        ecc: ve.ecc,
        incl: ve.incl,
        raan_dd: dd_atan2(Dd::from_f64(ve.p), Dd::from_f64(ve.q)),
        varpi_dd,
        nu_dd: wrap_dd_centered(l_true_dd.sub(varpi_dd)),
        l_true_dd,
        factor: eq.retrograde,
    }))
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
/// and an open-orbit `nu` as [`crate::astro::true_to_eccentric`]. An `ecc`,
/// `incl`, or required angle below `ZERO_FRACTION` (`1e-20`) is treated as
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
    let tan_half = tan_half_incl(incl, factor)?;
    let (raan, f, g, l) = match coe_angles(coe, ecc, incl, factor)? {
        CoeAngles::Eccentric { raan, varpi, nu } => {
            if is_open_orbit(ecc) {
                // Refuse an open-orbit true anomaly at or beyond the asymptote.
                true_to_mean_dd(ecc, nu)?;
            }
            let (sv, cv) = dd_sin_cos(varpi);
            (
                raan,
                cv.mul_f64(ecc).to_f64(),
                sv.mul_f64(ecc).to_f64(),
                wrap_dd_2pi(varpi.add(reduce_centered_dd(nu))),
            )
        }
        CoeAngles::Circular {
            raan,
            true_longitude,
        } => (raan, 0.0, 0.0, wrap_dd_2pi(true_longitude)),
    };
    let (sr, cr) = libm::sincos(raan);
    Ok(ModifiedEquinoctialElements {
        p: coe.p,
        f,
        g,
        h: tan_half * cr,
        k: tan_half * sr,
        l,
        retrograde: factor,
    })
}

/// Validated MEE components shared by `mee2coe`, `mee2rv`, and `mee2eq`, with
/// negligible components set to zero and `w = 1 + f cos(L) + g sin(L) > 0`.
struct ValidatedMee {
    ecc: f64,
    f: f64,
    g: f64,
    h: f64,
    k: f64,
    incl: f64,
    l_dd: Dd,
    varpi_dd: Dd,
    sin_l: Dd,
    cos_l: Dd,
    w: Dd,
}

/// Validate fields, input ranges, non-singular inclination pole, and
/// `w = 1 + f cos(L) + g sin(L) = p / r` for `ModifiedEquinoctialElements`.
fn validate_mee(mee: &ModifiedEquinoctialElements) -> Result<ValidatedMee, EquinoctialError> {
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
    let (f, g) = negligible_to_zero(mee.f, mee.g);
    let (h, k) = negligible_to_zero(mee.h, mee.k);
    let ecc = libm::hypot(f, g);
    if !in_input_range(ecc, InputRange::Eccentricity) {
        return Err(AnomalyError::InconsistentElements { field: "ecc" }.into());
    }
    let incl = incl_from_tan_mag(libm::hypot(h, k), mee.retrograde);
    if mee.retrograde.is_singular_inclination(incl) {
        return Err(EquinoctialError::RetrogradePole);
    }

    let l_dd = reduce_centered_dd(l);
    let (sin_l, cos_l) = dd_sin_cos(l_dd);
    // 1 + e cos(nu) = p / r: at least 1 - e > 0 on an ellipse, and refused at or
    // beyond an open-orbit asymptote or above MAX_LENGTH_RATIO times p.
    let w = Dd::ONE.add(cos_l.mul_f64(f)).add(sin_l.mul_f64(g));
    if w.0 <= 0.0 || (is_open_orbit(ecc) && w.0 < MIN_OPEN_ORBIT_DENOM) {
        return Err(ElementsError::DegenerateOrbit.into());
    }
    Ok(ValidatedMee {
        ecc,
        f,
        g,
        h,
        k,
        incl,
        l_dd,
        varpi_dd: dd_atan2(Dd::from_f64(g), Dd::from_f64(f)),
        sin_l,
        cos_l,
        w,
    })
}

/// Convert modified equinoctial elements to classical elements
/// (Walker, Ireland & Owens 1985).
///
/// # Input range
///
/// Accepts `p` in `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km),
/// `hypot(f, g) <= MAX_ECCENTRICITY` (`1e6`), `(h, k)` away from the singular
/// inclination pole of `mee.retrograde`, `|l| <= MAX_ANGLE` (`1e9` rad), and
/// for an open orbit `1 + f cos(L) + g sin(L) >= 1 / MAX_LENGTH_RATIO`
/// (`1e-9`). An `l`, or a pair `(f, g)` or `(h, k)`, below `ZERO_FRACTION`
/// (`1e-20`) is treated as zero, as is a component of either pair below
/// `ZERO_FRACTION` times that pair's length.
///
/// # Errors
///
/// Returns [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `mee.retrograde`, [`ElementsError::NonFinite`],
/// [`ElementsError::NonPositiveSemiLatus`], [`ElementsError::DegenerateOrbit`]
/// when `1 + f cos(L) + g sin(L)` is outside the range above, or range
/// validation errors.
pub fn mee2coe(mee: &ModifiedEquinoctialElements) -> Result<ClassicalElements, EquinoctialError> {
    let vm = validate_mee(mee)?;
    let a = if is_parabolic(vm.ecc) {
        f64::INFINITY
    } else {
        Dd::from_f64(mee.p)
            .div(Dd::ONE.sub(sq_sum(vm.f, vm.g)))
            .to_f64()
    };
    Ok(build_coe(CoeParts {
        p: mee.p,
        a,
        ecc: vm.ecc,
        incl: vm.incl,
        raan_dd: dd_atan2(Dd::from_f64(vm.k), Dd::from_f64(vm.h)),
        varpi_dd: vm.varpi_dd,
        nu_dd: wrap_dd_centered(vm.l_dd.sub(vm.varpi_dd)),
        l_true_dd: vm.l_dd,
        factor: mee.retrograde,
    }))
}

/// Equinoctial frame invariants of an inertial state shared by `rv2eq` and
/// `rv2mee`.
struct EquinoctialState {
    core: StateCore,
    f: Dd,
    g: Dd,
    h_inc: f64,
    k_inc: f64,
    l_dd: Dd,
}

/// Inclination components `(h_inc, k_inc)`, eccentricity projections `(f, g)`,
/// and true longitude of a state in the frame of `factor` (Walker, Ireland &
/// Owens 1985).
fn state_to_equinoctial(
    r: [f64; 3],
    v: [f64; 3],
    mu: f64,
    factor: RetrogradeFactor,
) -> Result<EquinoctialState, EquinoctialError> {
    let core = StateCore::compute(r, v, mu)?;
    if factor.is_singular_inclination(core.incl) {
        return Err(EquinoctialError::RetrogradePole);
    }
    let w = core.h_hat;
    let wz = match factor {
        RetrogradeFactor::Prograde => w.z,
        RetrogradeFactor::Retrograde => w.z.neg(),
    };
    // Since w is a unit vector, 1 + wz = (w.x^2 + w.y^2) / (1 - wz); using the
    // rationalized form when wz < 0 avoids cancellation near the singular pole.
    let d = if wz.0 < 0.0 {
        Dd::ONE.sub(wz).div(w.x.mul(w.x).add(w.y.mul(w.y)))
    } else {
        Dd::ONE.div(Dd::ONE.add(wz))
    };
    let h_inc = d.mul(w.y).neg();
    let k_inc = d.mul(w.x);
    let (f_axis, g_axis) = equinoctial_axes_dd(h_inc, k_inc, factor);
    Ok(EquinoctialState {
        f: core.e_vec.dot(f_axis),
        g: core.e_vec.dot(g_axis),
        h_inc: h_inc.to_f64(),
        k_inc: k_inc.to_f64(),
        l_dd: dd_atan2(core.r_hat.dot(g_axis), core.r_hat.dot(f_axis)),
        core,
    })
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
    let st = state_to_equinoctial(r, v, mu, factor)?;
    if is_parabolic(st.core.ecc) {
        return Err(EquinoctialError::ParabolicEquinoctial);
    }
    let (h, k, lambda) = if st.core.ecc < 1.0 {
        let le_dd = eq_true_to_eccentric_dd(st.f, st.g, st.l_dd);
        (
            st.g.to_f64(),
            st.f.to_f64(),
            wrap_dd_2pi(eq_eccentric_to_mean_dd(st.f, st.g, le_dd)),
        )
    } else {
        // Canonicalize negligible (h, k) before taking atan2(h, k) so h and
        // unreduced lambda = atan2(h, k) + M_h stay on the same side of the
        // branch cut when passed back to validate_eq.
        let (h, k) = negligible_to_zero(st.g.to_f64(), st.f.to_f64());
        let g_eq = if h == 0.0 { Dd::ZERO } else { st.g };
        let f_eq = if k == 0.0 { Dd::ZERO } else { st.f };
        // sinh(H) = sqrt(e^2 - 1) / e * (r . v) / |h| from the state invariants,
        // and lambda = atan2(g, f) + e sinh(H) - H.
        let e = st.core.ecc_dd;
        let sinh_h = e.mul(e).sub(Dd::ONE).sqrt().div(e).mul(st.core.rv_over_h);
        let lambda = dd_atan2(g_eq, f_eq)
            .add(hyperbolic_mean_from_sinh_dd(e, sinh_h))
            .to_f64();
        (h, k, lambda)
    };
    Ok(EquinoctialElements {
        a: st.core.a,
        h,
        k,
        p: st.k_inc,
        q: st.h_inc,
        lambda,
        retrograde: factor,
    })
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
    validate_mu_eq(mu)?;
    let ve = validate_eq(eq)?;
    let (f_axis, g_axis) =
        equinoctial_axes_dd(Dd::from_f64(ve.q), Dd::from_f64(ve.p), eq.retrograde);
    let (ex, ey) = (Dd::from_f64(ve.k), Dd::from_f64(ve.h));
    let one_m_e2 = Dd::ONE.sub(sq_sum(ve.h, ve.k));

    if ve.ecc < 1.0 {
        // Elliptic equinoctial position and velocity (Broucke & Cefola 1972).
        let le_dd = solve_equinoctial_kepler_dd(ex, ey, reduce_centered_dd(ve.lambda));
        let beta = Dd::ONE.div(Dd::ONE.add(one_m_e2.sqrt()));
        let (sin_le, cos_le) = dd_sin_cos(le_dd);
        let ex_c_ey_s = ex.mul(cos_le).add(ey.mul(sin_le));
        let exey = beta.mul(ex).mul(ey);
        let x_u = Dd::ONE
            .sub(beta.mul(ey).mul(ey))
            .mul(cos_le)
            .add(exey.mul(sin_le))
            .sub(ex);
        let y_u = Dd::ONE
            .sub(beta.mul(ex).mul(ex))
            .mul(sin_le)
            .add(exey.mul(cos_le))
            .sub(ey);
        let a = Dd::from_f64(eq.a);
        let speed = Dd::from_f64(mu)
            .div_f64(eq.a)
            .sqrt()
            .div(Dd::ONE.sub(ex_c_ey_s));
        let vx_u = beta.mul(ey).mul(ex_c_ey_s).sub(sin_le);
        let vy_u = cos_le.sub(beta.mul(ex).mul(ex_c_ey_s));
        return Ok((
            combine_axes(a.mul(x_u), f_axis, a.mul(y_u), g_axis),
            combine_axes(speed.mul(vx_u), f_axis, speed.mul(vy_u), g_axis),
        ));
    }

    // Hyperbolic perifocal state x = |a| (e - cosh(H)), y = |a| sqrt(e^2 - 1)
    // sinh(H) and v = sqrt(mu / |a|) (-sinh(H), sqrt(e^2 - 1) cosh(H)) /
    // (e cosh(H) - 1), with periapsis along varpi = atan2(h, k).
    let e = sq_sum(ve.h, ve.k).sqrt();
    let varpi = dd_atan2(ey, ex);
    let (h_anom, _) = solve_hyperbolic_kepler_dd(e, Dd::from_f64(ve.lambda).sub(varpi));
    let (sinh_h, cosh_m1, _) = dd_sinh_cosh_m1(h_anom);
    let (cos_w, sin_w) = (ex.div(e), ey.div(e));
    let p_hat = f_axis.scale(cos_w).add(g_axis.scale(sin_w));
    let q_hat = g_axis.scale(cos_w).add(f_axis.scale(sin_w.neg()));
    let e_m1 = e.sub(Dd::ONE);
    let sqrt_e2m1 = one_m_e2.neg().sqrt();
    let a_abs = Dd::from_f64(-eq.a);
    let speed = Dd::from_f64(mu)
        .div(a_abs)
        .sqrt()
        .div(e_m1.add(e.mul(cosh_m1)));
    Ok((
        combine_axes(
            a_abs.mul(e_m1.sub(cosh_m1)),
            p_hat,
            a_abs.mul(sqrt_e2m1).mul(sinh_h),
            q_hat,
        ),
        combine_axes(
            speed.mul(sinh_h).neg(),
            p_hat,
            speed.mul(sqrt_e2m1).mul(Dd::ONE.add(cosh_m1)),
            q_hat,
        ),
    ))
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
    let st = state_to_equinoctial(r, v, mu, factor)?;
    Ok(ModifiedEquinoctialElements {
        p: st.core.p,
        f: st.f.to_f64(),
        g: st.g.to_f64(),
        h: st.h_inc,
        k: st.k_inc,
        l: wrap_dd_2pi(st.l_dd),
        retrograde: factor,
    })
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
/// As [`mee2coe`], with `mu` in `MIN_MU..=MAX_MU` (`1e-9..=1e15` km^3/s^2).
///
/// # Errors
///
/// Returns [`EquinoctialError::RetrogradePole`] at the singular inclination for
/// `mee.retrograde`, [`ElementsError::NonFinite`],
/// [`ElementsError::NonPositiveMu`], [`ElementsError::NonPositiveSemiLatus`],
/// [`ElementsError::DegenerateOrbit`] when `1 + f cos(L) + g sin(L)` is outside
/// the range of [`mee2coe`], or range validation errors.
pub fn mee2rv(
    mee: &ModifiedEquinoctialElements,
    mu: f64,
) -> Result<([f64; 3], [f64; 3]), EquinoctialError> {
    validate_mu_eq(mu)?;
    let vm = validate_mee(mee)?;
    let (f_axis, g_axis) =
        equinoctial_axes_dd(Dd::from_f64(vm.h), Dd::from_f64(vm.k), mee.retrograde);
    let r = Dd::from_f64(mee.p).div(vm.w);
    let speed = Dd::from_f64(mu).div_f64(mee.p).sqrt();
    Ok((
        combine_axes(r.mul(vm.cos_l), f_axis, r.mul(vm.sin_l), g_axis),
        combine_axes(
            speed.mul(vm.sin_l.add(Dd::from_f64(vm.g))).neg(),
            f_axis,
            speed.mul(vm.cos_l.add(Dd::from_f64(vm.f))),
            g_axis,
        ),
    ))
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
    let ve = validate_eq(eq)?;
    Ok(ModifiedEquinoctialElements {
        p: Dd::from_f64(eq.a)
            .mul(Dd::ONE.sub(sq_sum(ve.h, ve.k)))
            .to_f64(),
        f: ve.k,
        g: ve.h,
        h: ve.q,
        k: ve.p,
        l: wrap_dd_2pi(true_longitude_dd(&ve)),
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
    let vm = validate_mee(mee)?;
    if is_parabolic(vm.ecc) {
        return Err(EquinoctialError::ParabolicEquinoctial);
    }
    let one_m_e2 = Dd::ONE.sub(sq_sum(vm.f, vm.g));
    let lambda = if vm.ecc < 1.0 {
        let (ex, ey) = (Dd::from_f64(vm.f), Dd::from_f64(vm.g));
        let le_dd = eq_true_to_eccentric_dd(ex, ey, vm.l_dd);
        wrap_dd_2pi(eq_eccentric_to_mean_dd(ex, ey, le_dd))
    } else {
        // sinh(H) = sqrt(e^2 - 1) sin(nu) / (1 + e cos(nu)) with
        // e sin(nu) = f sin(L) - g cos(L).
        let e = sq_sum(vm.f, vm.g).sqrt();
        let e_sin_nu = vm.sin_l.mul_f64(vm.f).sub(vm.cos_l.mul_f64(vm.g));
        let sinh_h = one_m_e2.neg().sqrt().mul(e_sin_nu).div(e.mul(vm.w));
        vm.varpi_dd
            .add(hyperbolic_mean_from_sinh_dd(e, sinh_h))
            .to_f64()
    };
    Ok(EquinoctialElements {
        a: Dd::from_f64(mee.p).div(one_m_e2).to_f64(),
        h: vm.g,
        k: vm.f,
        p: vm.k,
        q: vm.h,
        lambda,
        retrograde: mee.retrograde,
    })
}
