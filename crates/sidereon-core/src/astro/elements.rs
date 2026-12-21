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
//! For retrograde equatorial orbits (`incl` within [`EQUATORIAL_INCL_TOL`] of
//! `pi`), `lonper` and `truelon` are measured in the direction of orbital
//! motion (the continuous limit `argp - raan` and `argp - raan + nu` as
//! `incl -> pi`), so [`coe2rv`] and [`crate::astro::propagate_kepler`] apply
//! uniformly across prograde and retrograde equatorial orbits.
//!
//! Vector quantities are evaluated in double-word arithmetic (Dekker, "A
//! Floating-Point Technique for Extending the Available Precision", 1971;
//! Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust
//! Geometric Predicates", 1997) so near-circular, near-parabolic,
//! near-equatorial, and near-asymptote inputs avoid cancellation. Inputs are
//! checked against the shared range documented in [`crate::astro::anomaly`].

use core::f64::consts::{PI, TAU};

use crate::astro::anomaly::{
    dd_atan2, dd_sin_cos, dd_sin_cos_f64, in_input_range, is_open_orbit, is_parabolic,
    reduce_centered_dd, wrap_dd_2pi, zero_if_negligible, Dd, InputRange, MIN_LENGTH,
    MIN_OPEN_ORBIT_DENOM, SAME_DIRECTION_ANGLE,
};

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
    /// Semi-major axis `a` (km). `f64::INFINITY` for a parabolic orbit
    /// (`|ecc - 1| < PARABOLIC_ECC_TOL`).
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
                let one_minus_e2 = Dd::two_sum(1.0, -ecc).mul(Dd::two_sum(1.0, ecc));
                Dd::from_f64(p).div(one_minus_e2).to_f64()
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

/// Normalize an angle (`|angle| <= MAX_ANGLE`) in radians modulo exact `2*pi`
/// to `[0, 2*pi)`, mapping `-0.0` and the upper boundary `2*pi` to `+0.0`.
#[inline]
pub(crate) fn normalize_angle_2pi(angle: f64) -> f64 {
    if (0.0..TAU).contains(&angle) {
        return if angle == 0.0 { 0.0 } else { angle };
    }
    wrap_dd_2pi(reduce_centered_dd(angle))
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

/// 3D vector of double-word components shared by the state conversions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DdVec3 {
    pub(crate) x: Dd,
    pub(crate) y: Dd,
    pub(crate) z: Dd,
}

impl DdVec3 {
    #[inline]
    pub(crate) const fn new(x: Dd, y: Dd, z: Dd) -> Self {
        Self { x, y, z }
    }

    #[inline]
    fn from_f64(v: [f64; 3]) -> Self {
        Self::new(Dd::from_f64(v[0]), Dd::from_f64(v[1]), Dd::from_f64(v[2]))
    }

    #[inline]
    pub(crate) fn add(self, rhs: Self) -> Self {
        Self::new(self.x.add(rhs.x), self.y.add(rhs.y), self.z.add(rhs.z))
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x.sub(rhs.x), self.y.sub(rhs.y), self.z.sub(rhs.z))
    }

    #[inline]
    pub(crate) fn scale(self, s: Dd) -> Self {
        Self::new(self.x.mul(s), self.y.mul(s), self.z.mul(s))
    }

    #[inline]
    fn div(self, s: Dd) -> Self {
        Self::new(self.x.div(s), self.y.div(s), self.z.div(s))
    }

    #[inline]
    pub(crate) fn dot(self, rhs: Self) -> Dd {
        self.x
            .mul(rhs.x)
            .add(self.y.mul(rhs.y))
            .add(self.z.mul(rhs.z))
    }

    #[inline]
    fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y.mul(rhs.z).sub(self.z.mul(rhs.y)),
            self.z.mul(rhs.x).sub(self.x.mul(rhs.z)),
            self.x.mul(rhs.y).sub(self.y.mul(rhs.x)),
        )
    }

    #[inline]
    fn norm(self) -> Dd {
        self.dot(self).sqrt()
    }

    #[inline]
    pub(crate) fn to_f64(self) -> [f64; 3] {
        [self.x.to_f64(), self.y.to_f64(), self.z.to_f64()]
    }
}

/// Double-word orbital invariants of an inertial state shared by `rv2coe`,
/// `rv2eq`, and `rv2mee`.
pub(crate) struct StateCore {
    pub(crate) p: f64,
    /// Semi-major axis, `f64::INFINITY` on the parabolic boundary.
    pub(crate) a: f64,
    pub(crate) ecc: f64,
    pub(crate) ecc_dd: Dd,
    pub(crate) incl: f64,
    pub(crate) r_hat: DdVec3,
    pub(crate) h_hat: DdVec3,
    pub(crate) e_vec: DdVec3,
    /// Radial-velocity ratio `(r . v) / |h|`.
    pub(crate) rv_over_h: Dd,
}

impl StateCore {
    /// Check `(r, v, mu)` against the supported range and decompose it into
    /// `h = r x v`, `p = |h|^2 / mu`, the Laplace–Runge–Lenz vector
    /// `e = (v x h) / mu - r_hat`, and `a = r / (2 - r v^2 / mu)` (Battin 1999;
    /// Montenbruck & Gill 2000).
    pub(crate) fn compute(r: [f64; 3], v: [f64; 3], mu: f64) -> Result<Self, ElementsError> {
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
        let r_norm = libm::hypot(libm::hypot(r[0], r[1]), r[2]);
        let v_norm = libm::hypot(libm::hypot(v[0], v[1]), v[2]);
        if r_norm < MIN_LENGTH {
            return Err(ElementsError::ZeroPosition);
        }
        if !in_input_range(mu, InputRange::Mu)
            || !in_input_range(r_norm, InputRange::Length)
            || !in_input_range(v_norm, InputRange::Speed)
        {
            return Err(ElementsError::DegenerateOrbit);
        }

        let r = DdVec3::from_f64(r.map(|c| zero_if_negligible(c, r_norm)));
        let v = DdVec3::from_f64(v.map(|c| zero_if_negligible(c, v_norm)));
        let h = r.cross(v);
        let h_mag = h.norm();
        // Position and velocity along one line: a rectilinear trajectory.
        if h_mag.0 < SAME_DIRECTION_ANGLE * r_norm * v_norm {
            return Err(ElementsError::DegenerateOrbit);
        }
        let mu_dd = Dd::from_f64(mu);
        let r_mag = r.norm();
        let r_hat = r.div(r_mag);
        let h_hat = h.div(h_mag);
        let p = h_mag.mul(h_mag).div(mu_dd).to_f64();

        // Because v and h are orthogonal, v x h keeps full accuracy even when r
        // and v are nearly collinear.
        let e_vec = v.cross(h).div(mu_dd).sub(r_hat);
        let ecc_dd = e_vec.norm();
        let ecc = ecc_dd.to_f64();
        let a = if is_parabolic(ecc) {
            f64::INFINITY
        } else {
            let k = r_mag.mul(v.dot(v)).div(mu_dd);
            r_mag.div(Dd::TWO.sub(k)).to_f64()
        };
        let h_xy = h_hat.x.mul(h_hat.x).add(h_hat.y.mul(h_hat.y)).sqrt();
        let incl = dd_atan2(h_xy, h_hat.z).to_f64().clamp(0.0, PI);

        Ok(Self {
            p,
            a,
            ecc,
            ecc_dd,
            incl,
            r_hat,
            h_hat,
            e_vec,
            rv_over_h: r.dot(v).div(h_mag),
        })
    }
}

/// Perifocal unit vectors `(P, Q)` in the inertial frame from `(raan, argp, incl)`
/// evaluated in double-word arithmetic (Battin 1999; Montenbruck & Gill 2000).
fn reference_axes_dd(raan: f64, argp: f64, incl: f64) -> (DdVec3, DdVec3) {
    let (s_o, c_o) = dd_sin_cos_f64(raan);
    let (s_w, c_w) = dd_sin_cos_f64(argp);
    let (s_i, c_i) = dd_sin_cos_f64(incl);
    let p_axis = DdVec3::new(
        c_o.mul(c_w).sub(c_i.mul(s_o).mul(s_w)),
        s_o.mul(c_w).add(c_i.mul(c_o).mul(s_w)),
        s_i.mul(s_w),
    );
    let q_axis = DdVec3::new(
        c_o.mul(s_w).neg().sub(c_i.mul(s_o).mul(c_w)),
        c_i.mul(c_o).mul(c_w).sub(s_o.mul(s_w)),
        s_i.mul(c_w),
    );
    (p_axis, q_axis)
}

/// `a * p + b * q` rounded to `[f64; 3]`.
#[inline]
pub(crate) fn combine_axes(a: Dd, p: DdVec3, b: Dd, q: DdVec3) -> [f64; 3] {
    p.scale(a).add(q.scale(b)).to_f64()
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
/// # Errors
///
/// Returns [`ElementsError::NonFinite`] if any input is non-finite,
/// [`ElementsError::NonPositiveMu`] if `mu <= 0`, [`ElementsError::ZeroPosition`]
/// if `|r| < MIN_LENGTH`, or [`ElementsError::DegenerateOrbit`] for a
/// rectilinear trajectory or an input outside the supported range.
pub fn rv2coe(r: [f64; 3], v: [f64; 3], mu: f64) -> Result<ClassicalElements, ElementsError> {
    let core = StateCore::compute(r, v, mu)?;
    let orbit_type = classify(core.ecc, core.incl);
    let h = core.h_hat;
    // True anomaly atan2(h . (e x r), e . r) (Battin 1999).
    let nu_dd = dd_atan2(
        h.dot(core.e_vec.cross(core.r_hat)),
        core.e_vec.dot(core.r_hat),
    );
    // Ascending-node direction n = z x h and the in-plane angle of r from it.
    let node = DdVec3::new(h.y.neg(), h.x, Dd::ZERO);
    let raan = || wrap_dd_2pi(dd_atan2(node.y, node.x));
    let arglat = || dd_atan2(core.r_hat.dot(h.cross(node)), core.r_hat.dot(node));
    // Equatorial longitudes are measured in the direction of motion.
    let longitude = |x: DdVec3| {
        let y = if h.z.is_negative() { x.y.neg() } else { x.y };
        wrap_dd_2pi(dd_atan2(y, x.x))
    };

    let mut out = ClassicalElements {
        p: core.p,
        a: core.a,
        ecc: core.ecc,
        incl: core.incl,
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
            out.raan = raan();
            out.argp = wrap_dd_2pi(arglat().sub(nu_dd));
            out.nu = wrap_dd_2pi(nu_dd);
        }
        OrbitType::CircularInclined => {
            out.raan = raan();
            out.arglat = wrap_dd_2pi(arglat());
        }
        OrbitType::EllipticalEquatorial => {
            out.lonper = longitude(core.e_vec);
            out.nu = wrap_dd_2pi(nu_dd);
        }
        OrbitType::CircularEquatorial => out.truelon = longitude(core.r_hat),
    }
    Ok(out)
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
/// rad). An open orbit must have `1 + e cos(nu) >= 1 / MAX_LENGTH_RATIO`
/// (`1e-9`): its radius stays within `1e9` times `p`. An `ecc`, `incl`, or
/// required angle below `ZERO_FRACTION` (`1e-20`) is treated as zero.
///
/// # Errors
///
/// Returns [`ElementsError::NonFinite`] if a required input is non-finite,
/// [`ElementsError::NonPositiveMu`] if `mu <= 0`,
/// [`ElementsError::NonPositiveSemiLatus`] if `p <= 0`, or
/// [`ElementsError::DegenerateOrbit`] if `ecc < 0`, an input lies outside the
/// supported range, or an open-orbit true anomaly lies at or beyond its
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

    let (sin_v, cos_v) = dd_sin_cos(reduce_centered_dd(nu));
    // 1 + e cos(nu) = p / r, at least 1 - e > 0 on an ellipse.
    let w = Dd::ONE.add(cos_v.mul_f64(ecc));
    if is_open_orbit(ecc) && w.0 < MIN_OPEN_ORBIT_DENOM {
        return Err(ElementsError::DegenerateOrbit);
    }
    let (p_axis, q_axis) = reference_axes_dd(raan, argp, incl);
    let r = Dd::from_f64(coe.p).div(w);
    let speed = Dd::from_f64(mu).div_f64(coe.p).sqrt();
    Ok((
        combine_axes(r.mul(cos_v), p_axis, r.mul(sin_v), q_axis),
        combine_axes(
            speed.mul(sin_v).neg(),
            p_axis,
            speed.mul(cos_v.add(Dd::from_f64(ecc))),
            q_axis,
        ),
    ))
}
