//! State-vector to classical orbital element conversions.
//!
//! Two-body conversions between an inertial Cartesian state (position in km,
//! velocity in km/s) and classical Keplerian orbital elements:
//!
//! - [`rv2coe`]: inertial position and velocity to classical elements from the
//!   specific angular momentum and Laplace–Runge–Lenz eccentricity vector
//!   (Battin, "An Introduction to the Mathematics and Methods of
//!   Astrodynamics", 1999; Montenbruck & Gill, "Satellite Orbits", 2000).
//! - [`coe2rv`]: classical elements to inertial position and velocity via the
//!   perifocal basis and conic position/velocity relations (Battin 1999;
//!   Montenbruck & Gill 2000).
//!
//! ## Angle conventions
//!
//! All angles in [`ClassicalElements`] are radians normalized to `[0, 2*pi)`,
//! except inclination which lies in `[0, pi]`. Degenerate circular and
//! equatorial elements are set to `f64::NAN` and resolved by auxiliary angles:
//!
//! - argument of latitude (`arglat`, `u = argp + nu`) for circular inclined orbits;
//! - longitude of periapsis (`lonper`) for eccentric equatorial orbits;
//! - true longitude (`truelon`) for circular equatorial orbits.
//!
//! For retrograde equatorial orbits (`incl` within `1e-10` rad of
//! `pi`), `lonper` and `truelon` are measured in the direction of orbital
//! motion (the continuous limit `argp - raan` and `argp - raan + nu` as
//! `incl -> pi`), so [`coe2rv`] and [`crate::astro::propagate_kepler`] apply
//! uniformly across prograde and retrograde equatorial orbits.
//!
//! Every element and every vector component is the exact value of its formula
//! for the given doubles, rounded once to the nearest double. Inputs are checked
//! against the shared range documented in [`crate::astro::anomaly`].

use core::convert::Infallible;
use core::f64::consts::PI;

use crate::astro::anomaly::{
    in_input_range, is_parabolic, zero_if_negligible, InputRange, MIN_ASYMPTOTE_DENOM, MIN_LENGTH,
    SAME_DIRECTION_ANGLE,
};
use crate::astro::rounded::{more_digits, rounded, rounded_from_dd, Halt, Real, Undecided};

/// Eccentricity threshold separating circular orbits from eccentric orbits.
pub(crate) const CIRCULAR_ECC_TOL: f64 = 1.0e-10;

/// Inclination tolerance (rad) within which an orbit is classified as
/// equatorial (`incl < tol` or `|pi - incl| < tol`).
pub(crate) const EQUATORIAL_INCL_TOL: f64 = 1.0e-10;

/// Eccentricity band `|ecc - 1| < tol` treated as the parabolic conic boundary.
pub(crate) const PARABOLIC_ECC_TOL: f64 = 1.0e-10;

/// Geometric classification of a two-body orbit, which determines which of the
/// classical elements are defined and which auxiliary angle resolves the
/// degenerate ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitType {
    /// Eccentric and inclined: all six classical elements are defined.
    EllipticalInclined,
    /// Eccentric but equatorial: the ascending node is undefined; the longitude
    /// of perigee ([`ClassicalElements::lonper`]) replaces it.
    EllipticalEquatorial,
    /// Circular but inclined: the argument of perigee is undefined; the argument
    /// of latitude ([`ClassicalElements::arglat`]) replaces it.
    CircularInclined,
    /// Circular and equatorial: both the node and the argument of perigee are
    /// undefined; the true longitude ([`ClassicalElements::truelon`]) replaces
    /// them.
    CircularEquatorial,
}

/// Classical (Keplerian) orbital elements.
///
/// Angles are in radians. [`p`](Self::p) (semi-latus rectum, km) is the primary
/// size element so the representation remains well defined for parabolic orbits
/// where the semi-major axis [`a`](Self::a) is infinite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassicalElements {
    /// Semi-latus rectum `p = h^2 / mu` (km).
    pub p: f64,
    /// Semi-major axis `a` (km), negative for a hyperbolic orbit.
    ///
    /// [`rv2coe`] takes it from the orbital energy, so it is finite for every
    /// energy except zero, where it is `f64::INFINITY`, and tells a nearly
    /// rectilinear ellipse or hyperbola with an `ecc` next to 1 from a parabola.
    /// Constructions from `p` and `ecc`, which do not hold the energy to that
    /// accuracy, set `f64::INFINITY` on the parabolic boundary
    /// (`|ecc - 1| < 1e-10`).
    pub a: f64,
    /// Eccentricity (dimensionless).
    pub ecc: f64,
    /// Inclination in `[0, pi]` (rad).
    pub incl: f64,
    /// Right ascension of the ascending node in `[0, 2*pi)` (rad). Undefined
    /// (`f64::NAN`) for equatorial orbits.
    pub raan: f64,
    /// Argument of perigee in `[0, 2*pi)` (rad). Undefined (`f64::NAN`) for
    /// circular orbits.
    pub argp: f64,
    /// True anomaly in `[0, 2*pi)` (rad). Undefined (`f64::NAN`) for circular
    /// orbits.
    pub nu: f64,
    /// Argument of latitude `u = argp + nu` in `[0, 2*pi)` (rad). Defined for
    /// circular inclined orbits, `f64::NAN` otherwise.
    pub arglat: f64,
    /// True longitude in `[0, 2*pi)` (rad). Defined for circular equatorial
    /// orbits, `f64::NAN` otherwise.
    pub truelon: f64,
    /// Longitude of perigee in `[0, 2*pi)` (rad). Defined for eccentric
    /// equatorial orbits, `f64::NAN` otherwise.
    pub lonper: f64,
    /// Geometric classification of the orbit.
    pub orbit_type: OrbitType,
}

impl ClassicalElements {
    /// Build a non-degenerate (elliptical inclined) element set from the six
    /// primary elements, leaving the auxiliary special-case angles undefined.
    ///
    /// `p` is the semi-latus rectum (km); the semi-major axis is derived as
    /// `p / ((1 - ecc) * (1 + ecc))`, or `f64::INFINITY` on the parabolic
    /// boundary (`|ecc - 1| < 1e-10`). It is `f64::NAN` when `p` lies outside
    /// `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km) or `ecc` outside
    /// `0..=MAX_ECCENTRICITY` (`0..=1e6`).
    pub fn new(p: f64, ecc: f64, incl: f64, raan: f64, argp: f64, nu: f64) -> Self {
        let a = if p > 0.0
            && in_input_range(p, InputRange::Length)
            && in_input_range(ecc, InputRange::Eccentricity)
        {
            if is_parabolic(ecc) {
                f64::INFINITY
            } else {
                fn semi_major_axis<R: Real>(p: f64, ecc: f64) -> Result<f64, Halt<Infallible>> {
                    let (one, e) = (R::one(), R::from_f64(ecc));
                    Ok((R::from_f64(p) / ((one - e) * (one + e))).round()?)
                }
                let Ok(a) = rounded!(semi_major_axis(p, ecc));
                a
            }
        } else {
            f64::NAN
        };
        Self {
            p,
            a,
            ecc,
            incl,
            raan,
            argp,
            nu,
            arglat: f64::NAN,
            truelon: f64::NAN,
            lonper: f64::NAN,
            orbit_type: OrbitType::EllipticalInclined,
        }
    }
}

/// Error returned by the classical-element conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ElementsError {
    /// An input position, velocity, element, or `mu` was not finite.
    #[error("non-finite input {field}")]
    NonFinite {
        /// The offending input.
        field: &'static str,
    },
    /// The gravitational parameter was not strictly positive.
    #[error("mu must be positive")]
    NonPositiveMu,
    /// The position vector has zero magnitude, so it cannot be normalized.
    #[error("position vector has near-zero magnitude")]
    ZeroPosition,
    /// The specific angular momentum is zero (rectilinear trajectory) or the
    /// orbital state is geometrically degenerate.
    #[error("angular momentum is near zero (degenerate orbit)")]
    DegenerateOrbit,
    /// The semi-latus rectum is non-positive, so the orbit is not defined.
    #[error("semi-latus rectum must be positive")]
    NonPositiveSemiLatus,
}

/// True when `incl` lies within [`EQUATORIAL_INCL_TOL`] of `0` or `pi`.
#[inline]
pub(crate) fn is_equatorial(incl: f64) -> bool {
    incl < EQUATORIAL_INCL_TOL || (PI - incl).abs() < EQUATORIAL_INCL_TOL
}

/// Classify a two-body orbit from eccentricity and inclination.
#[inline]
pub(crate) fn classify(ecc: f64, incl: f64) -> OrbitType {
    match (ecc < CIRCULAR_ECC_TOL, is_equatorial(incl)) {
        (false, false) => OrbitType::EllipticalInclined,
        (false, true) => OrbitType::EllipticalEquatorial,
        (true, false) => OrbitType::CircularInclined,
        (true, true) => OrbitType::CircularEquatorial,
    }
}

/// `acos` with the argument clamped to `[-1, 1]` to absorb floating-point
/// overshoot at `±1`.
#[inline]
pub(crate) fn clamp_acos(x: f64) -> f64 {
    libm::acos(x.clamp(-1.0, 1.0))
}

impl From<ElementsError> for Halt<ElementsError> {
    fn from(error: ElementsError) -> Self {
        Self::Refused(error)
    }
}

/// Check `(r, v, mu)` against the supported range and set negligible components
/// of `r` and `v` to zero.
pub(crate) fn checked_state(
    r: [f64; 3],
    v: [f64; 3],
    mu: f64,
) -> Result<([f64; 3], [f64; 3]), ElementsError> {
    if !r.iter().all(|c| c.is_finite()) {
        return Err(ElementsError::NonFinite { field: "r" });
    }
    if !v.iter().all(|c| c.is_finite()) {
        return Err(ElementsError::NonFinite { field: "v" });
    }
    if !mu.is_finite() {
        return Err(ElementsError::NonFinite { field: "mu" });
    }
    if mu <= 0.0 {
        return Err(ElementsError::NonPositiveMu);
    }
    let r_norm = norm(r);
    let v_norm = norm(v);
    if r_norm < MIN_LENGTH {
        return Err(ElementsError::ZeroPosition);
    }
    if !in_input_range(mu, InputRange::Mu)
        || !in_input_range(r_norm, InputRange::Length)
        || !in_input_range(v_norm, InputRange::Speed)
    {
        return Err(ElementsError::DegenerateOrbit);
    }
    Ok((
        r.map(|c| zero_if_negligible(c, r_norm)),
        v.map(|c| zero_if_negligible(c, v_norm)),
    ))
}

/// Length of a vector in double precision. Kept local: `vec3::norm3` overflows
/// or underflows for the lengths that go to `hypot` here.
fn norm(v: [f64; 3]) -> f64 {
    let largest = v.iter().fold(0.0, |m: f64, c| m.max(c.abs()));
    if (1.0e-100..=1.0e100).contains(&largest) {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    } else {
        libm::hypot(libm::hypot(v[0], v[1]), v[2])
    }
}

/// `a . b`. Kept local: `vec3::dot3` rounds each product, `R` does not.
#[inline(always)]
fn dot<R: Real>(a: [f64; 3], b: [f64; 3]) -> R {
    R::product(a[0], b[0]) + R::product(a[1], b[1]) + R::product(a[2], b[2])
}

/// The components of `v`, exactly.
#[inline(always)]
fn from_f64s<R: Real>(v: [f64; 3]) -> [R; 3] {
    [R::from_f64(v[0]), R::from_f64(v[1]), R::from_f64(v[2])]
}

/// Orbital invariants of an inertial state.
pub(crate) struct State<R> {
    pub(crate) mu: f64,
    pub(crate) r: [f64; 3],
    pub(crate) v: [f64; 3],
    r_sq: R,
    pub(crate) r_mag: R,
    pub(crate) r_dot_v: R,
    /// Angular momentum `h = r x v`.
    pub(crate) h: [R; 3],
    /// `h_x^2 + h_y^2`.
    pub(crate) h_xy_sq: R,
    pub(crate) h_sq: R,
    pub(crate) h_mag: R,
    /// `|v|^2 - mu / |r|`, zero at the speed of the circular orbit.
    excess: R,
    /// `mu` times the Laplace-Runge-Lenz vector,
    /// `mu e = (|v|^2 - mu / |r|) r - (r . v) v`.
    pub(crate) mu_e: [R; 3],
    /// `mu / a = 2 mu / |r| - |v|^2`.
    pub(crate) mu_over_a: R,
}

impl<R: Real> State<R> {
    /// Invariants of a state returned by [`checked_state`].
    #[inline(always)]
    pub(crate) fn new(r: [f64; 3], v: [f64; 3], mu: f64) -> Result<Self, Halt<ElementsError>> {
        // Position and velocity along one line: a rectilinear trajectory.
        let shortest = SAME_DIRECTION_ANGLE * norm(r) * norm(v);
        let minor = |i: usize, j: usize| R::product(r[i], v[j]) - R::product(r[j], v[i]);
        let h = [minor(1, 2), minor(2, 0), minor(0, 1)];
        let h_xy_sq = h[0] * h[0] + h[1] * h[1];
        let h_sq = h_xy_sq + h[2] * h[2];
        let h_mag = h_sq.sqrt();
        if h_mag.less_than(shortest)? {
            return Err(ElementsError::DegenerateOrbit.into());
        }
        let r_sq: R = dot(r, r);
        let r_mag = r_sq.sqrt();
        let r_dot_v: R = dot(r, v);
        let mu_over_r = R::from_f64(mu) / r_mag;
        let excess = dot::<R>(v, v) - mu_over_r;
        let mu_e = |i: usize| excess.times(r[i]) - r_dot_v.times(v[i]);
        Ok(Self {
            mu,
            r,
            v,
            r_sq,
            r_mag,
            r_dot_v,
            h,
            h_xy_sq,
            h_sq,
            h_mag,
            excess,
            mu_e: [mu_e(0), mu_e(1), mu_e(2)],
            mu_over_a: mu_over_r - excess,
        })
    }

    /// Eccentricity.
    #[inline(always)]
    pub(crate) fn eccentricity(&self) -> R {
        let [x, y, z] = self.mu_e;
        (x * x + y * y + z * z).sqrt() / R::from_f64(self.mu)
    }

    /// The nearest double to the eccentricity `e`. That of a nearly circular orbit
    /// needs more digits than anything else and gets them alone.
    #[inline(always)]
    pub(crate) fn round_eccentricity(&self, e: R) -> Result<f64, ElementsError> {
        fn ecc<R: Real>(r: [f64; 3], v: [f64; 3], mu: f64) -> Result<f64, Halt<ElementsError>> {
            Ok(State::<R>::new(r, v, mu)?.eccentricity().round()?)
        }
        match e.round() {
            Ok(ecc) => Ok(ecc),
            Err(Undecided) => more_digits(|| rounded_from_dd!(ecc(self.r, self.v, self.mu))),
        }
    }

    /// The nearest double to the inclination.
    #[inline(always)]
    pub(crate) fn inclination(&self) -> Result<f64, Undecided> {
        R::atan2(self.h_xy_sq.sqrt(), self.h[2]).round()
    }

    /// `mu |r| (e sin(nu), e cos(nu)) = ((r . v) |h|, mu e . r)`.
    #[inline(always)]
    pub(crate) fn apsis_direction(&self) -> (R, R) {
        let rv = self.r_dot_v;
        (rv * self.h_mag, self.excess * self.r_sq - rv * rv)
    }

    /// The position, exactly.
    #[inline(always)]
    pub(crate) fn position(&self) -> [R; 3] {
        from_f64s(self.r)
    }

    /// Semi-latus rectum `p = |h|^2 / mu`.
    #[inline(always)]
    pub(crate) fn semi_latus_rectum(&self) -> Result<f64, Undecided> {
        (self.h_sq / R::from_f64(self.mu)).round()
    }

    /// Semi-major axis from the energy, `f64::INFINITY` where that is zero.
    #[inline(always)]
    pub(crate) fn semi_major_axis(&self) -> Result<f64, Undecided> {
        if self.mu_over_a.sign()?.is_eq() {
            Ok(f64::INFINITY)
        } else {
            (R::from_f64(self.mu) / self.mu_over_a).round()
        }
    }

    /// Angle of a vector `u` of the orbital plane from the ascending node
    /// `n = (-h_y, h_x, 0)`: `atan2(u . (h x n) / |h|, u . n)`, where
    /// `u . (h x n) = u_z |h|^2` because `u . h = 0`.
    #[inline(always)]
    fn angle_from_node(&self, u: [R; 3]) -> Result<f64, Undecided> {
        R::atan2(u[2] * self.h_mag, self.h[0] * u[1] - self.h[1] * u[0]).round_turn()
    }

    /// Longitude of a vector `u` of an equatorial orbital plane of the rounded
    /// inclination `incl`, measured in the direction of motion.
    fn longitude(&self, u: [R; 3], incl: f64) -> Result<f64, Undecided> {
        let y = if incl > 0.5 * PI { -u[1] } else { u[1] };
        R::atan2(y, u[0]).round_turn()
    }

    /// The nearest double to the true anomaly.
    #[inline(always)]
    fn true_anomaly(&self) -> Result<f64, Undecided> {
        let (e_sin, e_cos) = self.apsis_direction();
        R::atan2(e_sin, e_cos).round_turn()
    }
}

/// Convert an inertial Cartesian state to classical orbital elements.
///
/// `r` is the inertial position (km), `v` the inertial velocity (km/s), and
/// `mu` the gravitational parameter (km^3/s^2).
///
/// Equations follow the classical angular-momentum and Laplace–Runge–Lenz
/// formulation (Battin 1999; Montenbruck & Gill 2000).
///
/// # Input range
///
/// Accepts `|r|` in `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km), `|v|` in
/// `MIN_SPEED..=MAX_SPEED` (`1e-9..=1e9` km/s), and `mu` in `MIN_MU..=MAX_MU`
/// (`1e-9..=1e15` km^3/s^2). A component of `r` or `v` below `ZERO_FRACTION`
/// (`1e-20`) times the length of its vector is treated as zero, and `r` and `v`
/// within `SAME_DIRECTION_ANGLE` (`1e-15` rad) of one line are a rectilinear
/// trajectory.
///
/// # Semi-major axis
///
/// `a = mu / (2 mu / |r| - |v|^2)` for every eccentricity, positive for an
/// ellipse and negative for a hyperbola, and `f64::INFINITY` only where the
/// energy is exactly zero.
///
/// # Errors
///
/// Returns [`ElementsError::NonFinite`] if any input is non-finite,
/// [`ElementsError::NonPositiveMu`] if `mu <= 0`, [`ElementsError::ZeroPosition`]
/// if `|r| < MIN_LENGTH`, or [`ElementsError::DegenerateOrbit`] for a
/// rectilinear trajectory or an input outside the supported range.
pub fn rv2coe(r: [f64; 3], v: [f64; 3], mu: f64) -> Result<ClassicalElements, ElementsError> {
    fn convert<R: Real>(
        r: [f64; 3],
        v: [f64; 3],
        mu: f64,
    ) -> Result<ClassicalElements, Halt<ElementsError>> {
        let state = State::<R>::new(r, v, mu)?;
        let h = state.h;
        let ecc = state.round_eccentricity(state.eccentricity())?;
        let incl = state.inclination()?;
        let orbit_type = classify(ecc, incl);
        let mut out = ClassicalElements {
            p: state.semi_latus_rectum()?,
            a: state.semi_major_axis()?,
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
                out.raan = R::atan2(h[0], -h[1]).round_turn()?;
                out.argp = state.angle_from_node(state.mu_e)?;
                out.nu = state.true_anomaly()?;
            }
            OrbitType::CircularInclined => {
                out.raan = R::atan2(h[0], -h[1]).round_turn()?;
                out.arglat = state.angle_from_node(state.position())?;
            }
            OrbitType::EllipticalEquatorial => {
                out.lonper = state.longitude(state.mu_e, incl)?;
                out.nu = state.true_anomaly()?;
            }
            OrbitType::CircularEquatorial => {
                out.truelon = state.longitude(state.position(), incl)?
            }
        }
        Ok(out)
    }
    let (r, v) = checked_state(r, v, mu)?;
    rounded!(convert(r, v, mu))
}

/// Convert classical orbital elements to an inertial Cartesian state.
///
/// Returns `(position_km, velocity_km_s)` for gravitational parameter `mu`
/// (`km^3/s^2`). Reads whichever auxiliary angle ([`ClassicalElements::arglat`],
/// [`truelon`](ClassicalElements::truelon), or [`lonper`](ClassicalElements::lonper))
/// the orbit type requires.
///
/// Uses the perifocal basis `(P, Q)`, `r = p / (1 + e cos(nu))`, and
/// `v = sqrt(mu / p) (-sin(nu), e + cos(nu))` uniformly across circular,
/// elliptic, parabolic, and hyperbolic orbits (Battin 1999; Montenbruck & Gill
/// 2000).
///
/// # Input range
///
/// Accepts `p` in `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km), `mu` in
/// `MIN_MU..=MAX_MU` (`1e-9..=1e15` km^3/s^2), `0 <= ecc <= MAX_ECCENTRICITY`
/// (`1e6`), and required angles (including `incl`) up to `MAX_ANGLE` (`1e9`
/// rad). With `ecc >= 1` the true anomaly must lie short of the asymptote,
/// `1 + e cos(nu) >= 5e-31`. An `ecc`, `incl`, or required angle below
/// `ZERO_FRACTION` (`1e-20`) is treated as zero. `a` is not read.
///
/// # Errors
///
/// Returns [`ElementsError::NonFinite`] if a required input is non-finite,
/// [`ElementsError::NonPositiveMu`] if `mu <= 0`,
/// [`ElementsError::NonPositiveSemiLatus`] if `p <= 0`, or
/// [`ElementsError::DegenerateOrbit`] if `ecc < 0`, an input lies outside the
/// supported range, a circular orbit type has an `ecc` of `CIRCULAR_ECC_TOL`
/// (`1e-10`) or more, or a true anomaly with `ecc >= 1` lies at or beyond the
/// asymptote.
pub fn coe2rv(coe: &ClassicalElements, mu: f64) -> Result<([f64; 3], [f64; 3]), ElementsError> {
    if !mu.is_finite() {
        return Err(ElementsError::NonFinite { field: "mu" });
    }
    if mu <= 0.0 {
        return Err(ElementsError::NonPositiveMu);
    }
    if !coe.p.is_finite() {
        return Err(ElementsError::NonFinite { field: "p" });
    }
    if coe.p <= 0.0 {
        return Err(ElementsError::NonPositiveSemiLatus);
    }
    if !coe.ecc.is_finite() {
        return Err(ElementsError::NonFinite { field: "ecc" });
    }
    if !coe.incl.is_finite() {
        return Err(ElementsError::NonFinite { field: "incl" });
    }
    if !in_input_range(mu, InputRange::Mu)
        || !in_input_range(coe.p, InputRange::Length)
        || !in_input_range(coe.ecc, InputRange::Eccentricity)
        || !in_input_range(coe.incl, InputRange::Angle)
    {
        return Err(ElementsError::DegenerateOrbit);
    }
    let angle = |value: f64, field: &'static str| {
        if !value.is_finite() {
            Err(ElementsError::NonFinite { field })
        } else if !in_input_range(value, InputRange::Angle) {
            Err(ElementsError::DegenerateOrbit)
        } else {
            Ok(zero_if_negligible(value, 1.0))
        }
    };
    let circular = matches!(
        coe.orbit_type,
        OrbitType::CircularInclined | OrbitType::CircularEquatorial
    );
    if circular && coe.ecc >= CIRCULAR_ECC_TOL {
        return Err(ElementsError::DegenerateOrbit);
    }
    let incl = zero_if_negligible(coe.incl, 1.0);
    // Circular types leave argp undefined, so their perifocal geometry is
    // circular (e = 0, r = p) at the argument of latitude or true longitude.
    let (raan, argp, nu, ecc) = match coe.orbit_type {
        OrbitType::EllipticalInclined => (
            angle(coe.raan, "raan")?,
            angle(coe.argp, "argp")?,
            angle(coe.nu, "nu")?,
            zero_if_negligible(coe.ecc, 1.0),
        ),
        OrbitType::EllipticalEquatorial => (
            0.0,
            angle(coe.lonper, "lonper")?,
            angle(coe.nu, "nu")?,
            zero_if_negligible(coe.ecc, 1.0),
        ),
        OrbitType::CircularInclined => (
            angle(coe.raan, "raan")?,
            0.0,
            angle(coe.arglat, "arglat")?,
            0.0,
        ),
        OrbitType::CircularEquatorial => (0.0, 0.0, angle(coe.truelon, "truelon")?, 0.0),
    };

    fn convert<R: Real>(
        [p, ecc, incl, raan, argp, nu, mu]: [f64; 7],
    ) -> Result<([f64; 3], [f64; 3]), Halt<ElementsError>> {
        let (p, e, mu) = (R::from_f64(p), R::from_f64(ecc), R::from_f64(mu));
        let (sin_v, cos_v) = R::from_f64(nu).sin_cos();
        // 1 + e cos(nu) = p / r, at least 1 - e > 0 on an ellipse.
        let w = R::one() + cos_v.times(ecc);
        if ecc >= 1.0 && w.less_than(MIN_ASYMPTOTE_DENOM)? {
            return Err(ElementsError::DegenerateOrbit.into());
        }
        let turn = Turn {
            raan: R::from_f64(raan).sin_cos(),
            incl: R::from_f64(incl).sin_cos(),
            argp: R::from_f64(argp).sin_cos(),
        };
        let r = p / w;
        let speed = (mu / p).sqrt();
        Ok((
            turn.inertial(r * cos_v, r * sin_v)?,
            turn.inertial(-(speed * sin_v), speed * (e + cos_v))?,
        ))
    }
    rounded!(convert([coe.p, ecc, incl, raan, argp, nu, mu]))
}

/// `(sin, cos)` of the angles from the perifocal to the inertial frame.
struct Turn<R> {
    raan: (R, R),
    incl: (R, R),
    argp: (R, R),
}

impl<R: Real> Turn<R> {
    /// Turn a perifocal vector by the argument of periapsis, the inclination, and
    /// the node.
    #[inline(always)]
    fn inertial(&self, x: R, y: R) -> Result<[f64; 3], Undecided> {
        let ((sin_o, cos_o), (sin_i, cos_i), (sin_w, cos_w)) = (self.raan, self.incl, self.argp);
        let node = x * cos_w - y * sin_w;
        let up = x * sin_w + y * cos_w;
        let north = up * cos_i;
        round3([
            node * cos_o - north * sin_o,
            node * sin_o + north * cos_o,
            up * sin_i,
        ])
    }
}

/// The nearest doubles to the components of a vector.
#[inline(always)]
pub(crate) fn round3<R: Real>(v: [R; 3]) -> Result<[f64; 3], Undecided> {
    Ok([v[0].round()?, v[1].round()?, v[2].round()?])
}
