//! Broadcast-ephemeris orbit and clock evaluation (GPS LNAV/CNAV/CNAV-2,
//! QZSS CNAV/CNAV-2, Galileo I/NAV, BeiDou D1/D2).
//!
//! Evaluates a broadcast navigation message into an ECEF satellite position and
//! a satellite clock offset, by the standard Keplerian construction of
//! IS-GPS-200 (Section 20.3.3.4.3.1, Table 20-IV) and the equivalent Galileo OS
//! and BeiDou SIS ICD sections. The constellations share the algorithm and
//! differ in the gravitational constant, the Earth-rotation rate, and the
//! relativistic clock constant ([`ConstellationConstants`]). BeiDou
//! geostationary satellites additionally take a custom-frame-to-ECEF rotation
//! (the `is_geo` path of [`satellite_position_ecef`]); GPS, Galileo, and BeiDou
//! MEO/IGSO satellites use the direct rotation.
//!
//! The legacy evaluator is RTKLIB `eph2pos` statement for statement: Newton's
//! method for Kepler's equation to `1e-13` in at most 30 steps, the inclination
//! formed as `(i0 + IDOT·tk) + δi`, the BeiDou geostationary rotation with
//! RTKLIB's `SIN_5`/`COS_5` literals and association, the polynomial clock
//! evaluated at `t - toc` without iteration, and the relativistic term
//! `2·√(μA)·e·sin E / c²`. With the same `sin`/`cos` results it gives RTKLIB's
//! bits. The committed goldens pin that recipe with the portable Rust `libm`
//! crate as the transcendental library, with separate `sin` and `cos` calls.
//! GPS and QZSS CNAV/CNAV-2 orbit evaluation follows Orekit's Earth-fixed
//! `GNSSPropagator`, including its differentiated velocity. Its clock uses
//! the polynomial and relativistic terms of Orekit's `ClockCorrectionsProvider`
//! evaluated on that Earth-fixed state.

mod cnav;

use crate::astro::constants::models::broadcast::{
    BEIDOU_OMEGA_E_RAD_S, GALILEO_BEIDOU_DTR_F, GALILEO_GM_M3_S2, GPS_DTR_F,
    GPS_GALILEO_OMEGA_E_RAD_S, GPS_GM_M3_S2,
};
use crate::astro::constants::physics::SPEED_OF_LIGHT_M_S;
use crate::error::{Error, Result};
use crate::frame::{FrameValueError, ItrfPositionM};
use crate::validate;

/// Half a week, the fold threshold for a time difference against `toe`/`toc`.
pub use crate::constants::HALF_WEEK_S;
/// Seconds in one GPS/Galileo week.
pub use crate::constants::SECONDS_PER_WEEK;

/// Eccentric-anomaly Newton convergence threshold (radians): RTKLIB `RTOL_KEPLER`.
pub const KEPLER_TOL: f64 = 1.0e-13;
/// Maximum eccentric-anomaly Newton iterations: RTKLIB `MAX_ITER_KEPLER`.
pub const KEPLER_MAX_ITER: usize = 30;
/// Satellite-clock time-argument refinement count of [`satellite_clock_bias_s`]
/// (RTKLIB `eph2clk`).
pub const CLOCK_MAX_ITER: usize = 2;

/// `sin(-5°)` as RTKLIB `eph2pos` writes it (`SIN_5`), for the BeiDou
/// geostationary rotation.
pub const BEIDOU_GEO_SIN_5: f64 = -0.0871557427476582;
/// `cos(-5°)` as RTKLIB `eph2pos` writes it (`COS_5`), for the BeiDou
/// geostationary rotation. RTKLIB spells it `0.9961946980917456`; that literal and
/// this one, its shortest spelling, read as the same `f64`.
pub const BEIDOU_GEO_COS_5: f64 = 0.996_194_698_091_745_5;

/// Per-constellation physical constants used by the broadcast evaluation.
///
/// The literals match the values the broadcast reference recipe and the `rinex`
/// crate use, so the Python and Rust sides share identical `f64` bit patterns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstellationConstants {
    /// Gravitational constant GM (m^3 / s^2).
    pub gm_m3_s2: f64,
    /// Earth rotation rate used by the longitude-of-node (Sagnac) term (rad/s).
    pub omega_e_rad_s: f64,
    /// Relativistic clock constant `F = -2 * sqrt(GM) / c^2` (s / sqrt(m)), for
    /// [`relativistic_clock_correction_s`]. The record evaluator forms the same
    /// term from `gm_m3_s2` as RTKLIB does and does not read this value.
    pub dtr_f: f64,
}

impl ConstellationConstants {
    /// GPS constants (IS-GPS-200).
    pub const GPS: Self = Self {
        gm_m3_s2: GPS_GM_M3_S2,
        omega_e_rad_s: GPS_GALILEO_OMEGA_E_RAD_S,
        dtr_f: GPS_DTR_F,
    };
    /// Galileo constants (OS SIS ICD); shares the GPS rotation rate.
    pub const GALILEO: Self = Self {
        gm_m3_s2: GALILEO_GM_M3_S2,
        omega_e_rad_s: GPS_GALILEO_OMEGA_E_RAD_S,
        dtr_f: GALILEO_BEIDOU_DTR_F,
    };
    /// BeiDou constants (BDS-SIS-ICD); its own Earth-rotation rate.
    pub const BEIDOU: Self = Self {
        gm_m3_s2: GALILEO_GM_M3_S2,
        omega_e_rad_s: BEIDOU_OMEGA_E_RAD_S,
        dtr_f: GALILEO_BEIDOU_DTR_F,
    };
}

/// Broadcast Keplerian orbital elements (SI units; angles in radians; `toe_sow`
/// in seconds of the constellation's week).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeplerianElements {
    /// Square root of the semi-major axis (sqrt(m)).
    pub sqrt_a: f64,
    /// Eccentricity (dimensionless).
    pub e: f64,
    /// Mean anomaly at reference time (rad).
    pub m0: f64,
    /// Mean motion difference from computed value (rad/s).
    pub delta_n: f64,
    /// Longitude of ascending node at weekly epoch (rad).
    pub omega0: f64,
    /// Inclination at reference time (rad).
    pub i0: f64,
    /// Argument of perigee (rad).
    pub omega: f64,
    /// Rate of right ascension (rad/s).
    pub omega_dot: f64,
    /// Rate of inclination (rad/s).
    pub idot: f64,
    /// Latitude argument cosine correction (rad).
    pub cuc: f64,
    /// Latitude argument sine correction (rad).
    pub cus: f64,
    /// Orbit radius cosine correction (m).
    pub crc: f64,
    /// Orbit radius sine correction (m).
    pub crs: f64,
    /// Inclination cosine correction (rad).
    pub cic: f64,
    /// Inclination sine correction (rad).
    pub cis: f64,
    /// Ephemeris reference time, seconds of week.
    pub toe_sow: f64,
}

/// Broadcast satellite-clock polynomial about `toc_sow`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockPolynomial {
    /// Clock bias (s).
    pub af0: f64,
    /// Clock drift (s/s).
    pub af1: f64,
    /// Clock drift rate (s/s^2).
    pub af2: f64,
    /// Clock reference time, seconds of week.
    pub toc_sow: f64,
}

/// CNAV ephemeris rate terms absent from the legacy parameterization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CnavRates {
    /// Semi-major axis rate ADOT (m/s).
    pub adot_m_s: f64,
    /// Rate of the mean-motion difference (rad/s^2).
    pub delta_n0_dot_rad_s2: f64,
}

/// A solved eccentric anomaly and the iteration count that produced it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EccentricAnomaly {
    /// Eccentric anomaly (rad).
    pub value: f64,
    /// Newton iterations performed.
    pub iterations: usize,
}

/// The full intermediate substrate of a broadcast orbit evaluation.
///
/// Every field is exposed so a 0-ULP parity test can localize a mismatch to a
/// single operation. [`OrbitState::position`] returns the ECEF position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitState {
    /// Semi-major axis (m).
    pub a: f64,
    /// Computed mean motion (rad/s).
    pub n0: f64,
    /// Corrected mean motion (rad/s).
    pub n: f64,
    /// Time from ephemeris reference epoch, half-week folded (s).
    pub tk: f64,
    /// Mean anomaly (rad).
    pub mk: f64,
    /// Eccentric anomaly (rad).
    pub eccentric_anomaly: f64,
    /// Number of Kepler iterations.
    pub kepler_iterations: usize,
    /// sin(E).
    pub sin_e: f64,
    /// cos(E).
    pub cos_e: f64,
    /// True anomaly (rad).
    pub nu: f64,
    /// Argument of latitude before correction (rad).
    pub phi: f64,
    /// sin(2*phi).
    pub s2: f64,
    /// cos(2*phi).
    pub c2: f64,
    /// Argument-of-latitude correction (rad).
    pub du: f64,
    /// Radius correction (m).
    pub dr: f64,
    /// Inclination correction (rad).
    pub di: f64,
    /// Corrected argument of latitude (rad).
    pub u: f64,
    /// Corrected radius (m).
    pub r: f64,
    /// Corrected inclination (rad), `(i0 + IDOT·tk) + di`.
    pub i: f64,
    /// Orbital-plane x (m).
    pub xp: f64,
    /// Orbital-plane y (m).
    pub yp: f64,
    /// Corrected longitude of ascending node (rad).
    pub omega_k: f64,
    /// ECEF x (m).
    pub x_m: f64,
    /// ECEF y (m).
    pub y_m: f64,
    /// ECEF z (m).
    pub z_m: f64,
}

impl OrbitState {
    /// The Earth-fixed (ITRF/ECEF) satellite position in meters.
    pub const fn position(&self) -> core::result::Result<ItrfPositionM, FrameValueError> {
        ItrfPositionM::new(self.x_m, self.y_m, self.z_m)
    }
}

/// The satellite clock offset, split into its components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockOffset {
    /// Polynomial term `af0 + af1·dt + af2·dt²` at `dt = t - toc`, not iterated (s).
    pub dt_clock_poly_s: f64,
    /// Relativistic term (s). The legacy model uses `-2·√(μA)·e·sin E / c²`.
    /// CNAV uses `-2·(r·v) / c²` with the propagated Earth-fixed state.
    pub dt_rel_s: f64,
    /// Group delay subtracted for the single-frequency user (s).
    pub tgd_s: f64,
    /// Total satellite clock offset (s).
    pub dt_clock_total_s: f64,
}

/// Broadcast relativistic satellite-clock correction, seconds.
///
/// Evaluates the periodic eccentric-orbit term
/// `F * e * sqrt(A) * sin(E)` from IS-GPS-200 and the equivalent Galileo/BeiDou
/// broadcast-clock models, with [`ConstellationConstants::dtr_f`] for `F`. The
/// record evaluator ([`satellite_clock_offset_s`]) forms the same term as RTKLIB
/// `eph2pos` does, `-2·√(μA)·e·sin E / c²`, which can differ from this one in
/// the last bit.
pub fn relativistic_clock_correction_s(
    dtr_f_s_sqrt_m: f64,
    eccentricity: f64,
    sqrt_a_m_sqrt: f64,
    eccentric_anomaly_sin: f64,
) -> Result<f64> {
    validate::finite(dtr_f_s_sqrt_m, "dtr_f_s_sqrt_m").map_err(non_finite)?;
    validate_eccentricity(eccentricity)?;
    validate_positive(sqrt_a_m_sqrt, "sqrt_a_m_sqrt")?;
    validate::finite(eccentric_anomaly_sin, "eccentric_anomaly_sin").map_err(non_finite)?;
    let correction = relativistic_clock_correction_s_unchecked(
        dtr_f_s_sqrt_m,
        eccentricity,
        sqrt_a_m_sqrt,
        eccentric_anomaly_sin,
    );
    validate::finite(correction, "relativistic_clock_correction_s").map_err(non_finite)?;
    Ok(correction)
}

#[inline]
pub(crate) fn relativistic_clock_correction_s_unchecked(
    dtr_f_s_sqrt_m: f64,
    eccentricity: f64,
    sqrt_a_m_sqrt: f64,
    eccentric_anomaly_sin: f64,
) -> f64 {
    dtr_f_s_sqrt_m * eccentricity * sqrt_a_m_sqrt * eccentric_anomaly_sin
}

/// Time difference `t - t_ref` (seconds), folded into the +/- half-week range.
///
/// Used for both `tk = t - toe` (orbit) and `t - toc` (clock); the fold handles
/// a query that straddles the week rollover relative to the reference.
pub fn time_from_reference_s(t_sow_s: f64, t_ref_sow_s: f64) -> f64 {
    let mut dt = t_sow_s - t_ref_sow_s;
    if dt > HALF_WEEK_S {
        dt -= SECONDS_PER_WEEK;
    }
    if dt < -HALF_WEEK_S {
        dt += SECONDS_PER_WEEK;
    }
    dt
}

/// Solve Kepler's equation `M = E - e·sin E` by Newton's method as RTKLIB
/// `eph2pos` does: seeded at `E = M` with a previous value of `0`, each step is
/// `E -= (E - e·sin E - M) / (1 - e·cos E)`, repeated while `|E - E_prev|`
/// exceeds `1e-13` rad and fewer than 30 steps have run.
pub fn eccentric_anomaly(mean_anomaly_rad: f64, eccentricity: f64) -> Result<EccentricAnomaly> {
    validate::finite(mean_anomaly_rad, "mean_anomaly_rad").map_err(non_finite)?;
    validate_eccentricity(eccentricity)?;

    Ok(eccentric_anomaly_unchecked(mean_anomaly_rad, eccentricity))
}

pub(crate) fn eccentric_anomaly_unchecked(
    mean_anomaly_rad: f64,
    eccentricity: f64,
) -> EccentricAnomaly {
    // RTKLIB `eph2pos`:
    // for (n=0,E=M,Ek=0.0;fabs(E-Ek)>RTOL_KEPLER&&n<MAX_ITER_KEPLER;n++) {
    //     Ek=E; E-=(E-eph->e*sin(E)-M)/(1.0-eph->e*cos(E));
    // }
    let mut e_k = mean_anomaly_rad;
    let mut e_prev = 0.0_f64;
    let mut iterations = 0usize;
    while (e_k - e_prev).abs() > KEPLER_TOL && iterations < KEPLER_MAX_ITER {
        e_prev = e_k;
        e_k -= (e_k - eccentricity * libm::sin(e_k) - mean_anomaly_rad)
            / (1.0 - eccentricity * libm::cos(e_k));
        iterations += 1;
    }
    EccentricAnomaly {
        value: e_k,
        iterations,
    }
}

/// Evaluate the broadcast Keplerian orbit at `t_sow_s` (seconds of week).
///
/// `is_geo` selects the BeiDou geostationary path (the node omits the
/// Earth-rotation-during-`tk` term and the position is rotated to ECEF by
/// `Rz(omega_e*tk) . Rx(-5deg)`); GPS, Galileo, and BeiDou MEO/IGSO use `false`.
/// The statement order is RTKLIB `eph2pos`'s.
pub fn satellite_position_ecef(
    elements: &KeplerianElements,
    consts: &ConstellationConstants,
    t_sow_s: f64,
    is_geo: bool,
) -> Result<OrbitState> {
    validate_elements(elements)?;
    validate_constants(consts)?;
    validate::finite(t_sow_s, "t_sow_s").map_err(non_finite)?;

    let state = satellite_position_ecef_unchecked(elements, consts, t_sow_s, is_geo);
    validate_orbit_state(&state)?;
    Ok(state)
}

pub(crate) fn satellite_position_ecef_unchecked(
    elements: &KeplerianElements,
    consts: &ConstellationConstants,
    t_sow_s: f64,
    is_geo: bool,
) -> OrbitState {
    let tk = time_from_reference_s(t_sow_s, elements.toe_sow);
    satellite_position_ecef_at_tk_unchecked(elements, consts, tk, is_geo)
}

/// Legacy orbit position at `tk` seconds from the record's reference epoch, the time
/// argument the model uses. RTKLIB `ephpos` differences a record's positions at an epoch
/// and 1 ms later with the step added to its exact time, so the step belongs on this
/// reduced time, not on an absolute epoch.
pub(crate) fn satellite_position_ecef_at_tk_unchecked(
    elements: &KeplerianElements,
    consts: &ConstellationConstants,
    tk: f64,
    is_geo: bool,
) -> OrbitState {
    let sqrt_a = elements.sqrt_a;
    let e = elements.e;
    let gm = consts.gm_m3_s2;
    let omega_e = consts.omega_e_rad_s;

    // 1. Semi-major axis and mean motion. a^3 as an explicit multiply chain.
    let a = sqrt_a * sqrt_a;
    let n0 = (gm / (a * a * a)).sqrt();
    let n = n0 + elements.delta_n;

    // 2. The time from the ephemeris reference epoch (half-week folded) is `tk`.
    // 3. Mean anomaly and eccentric anomaly.
    let mk = elements.m0 + n * tk;
    let kepler = eccentric_anomaly_unchecked(mk, e);
    let ecc_anom = kepler.value;
    let sin_e = libm::sin(ecc_anom);
    let cos_e = libm::cos(ecc_anom);

    // 4. True anomaly (atan2 form) and argument of latitude.
    let e2 = e * e;
    let nu = libm::atan2((1.0 - e2).sqrt() * sin_e, cos_e - e);
    let phi = nu + elements.omega;

    // 5. Second-harmonic corrections (sine term first).
    let two_phi = 2.0 * phi;
    let s2 = libm::sin(two_phi);
    let c2 = libm::cos(two_phi);
    let du = elements.cus * s2 + elements.cuc * c2;
    let dr = elements.crs * s2 + elements.crc * c2;
    let di = elements.cis * s2 + elements.cic * c2;

    // 6. Corrected argument of latitude, radius, inclination. RTKLIB `eph2pos` forms
    // `i = i0 + idot*tk` and then adds the harmonic correction.
    let u = phi + du;
    let r = a * (1.0 - e * cos_e) + dr;
    let i = elements.i0 + elements.idot * tk + di;

    // 7. Position in the orbital plane.
    let xp = r * libm::cos(u);
    let yp = r * libm::sin(u);

    // 8. Corrected longitude of ascending node. The BeiDou GEO node omits the
    // Earth-rotation-during-tk term (applied by the final rotation instead).
    let omega_k = if is_geo {
        elements.omega0 + elements.omega_dot * tk - omega_e * elements.toe_sow
    } else {
        elements.omega0 + (elements.omega_dot - omega_e) * tk - omega_e * elements.toe_sow
    };

    // 9. Coordinates in the (custom) frame from the node rotation.
    let sin_o = libm::sin(omega_k);
    let cos_o = libm::cos(omega_k);
    let sin_i = libm::sin(i);
    let cos_i = libm::cos(i);
    let xg = xp * cos_o - yp * cos_i * sin_o;
    let yg = xp * sin_o + yp * cos_i * cos_o;
    let zg = yp * sin_i;

    // 10. Earth-fixed coordinates. The standard path is the identity; the BeiDou
    // GEO path applies Rz(omega_e*tk) . Rx(-5deg) (BDS-SIS-ICD), written as RTKLIB
    // `eph2pos` writes it, with its `SIN_5`/`COS_5` literals:
    // rs[0]= xg*coso+yg*sino*COS_5+zg*sino*SIN_5;
    // rs[1]=-xg*sino+yg*coso*COS_5+zg*coso*SIN_5;
    // rs[2]=-yg*SIN_5+zg*COS_5;
    let (x, y, z) = if is_geo {
        let sino = libm::sin(omega_e * tk);
        let coso = libm::cos(omega_e * tk);
        (
            xg * coso + yg * sino * BEIDOU_GEO_COS_5 + zg * sino * BEIDOU_GEO_SIN_5,
            -xg * sino + yg * coso * BEIDOU_GEO_COS_5 + zg * coso * BEIDOU_GEO_SIN_5,
            -yg * BEIDOU_GEO_SIN_5 + zg * BEIDOU_GEO_COS_5,
        )
    } else {
        (xg, yg, zg)
    };

    OrbitState {
        a,
        n0,
        n,
        tk,
        mk,
        eccentric_anomaly: ecc_anom,
        kepler_iterations: kepler.iterations,
        sin_e,
        cos_e,
        nu,
        phi,
        s2,
        c2,
        du,
        dr,
        di,
        u,
        r,
        i,
        xp,
        yp,
        omega_k,
        x_m: x,
        y_m: y,
        z_m: z,
    }
}

/// Evaluate a GPS/QZSS CNAV-family broadcast orbit at `t_sow_s`.
///
/// CNAV uses a time-varying semi-major axis and mean-motion correction:
/// `Ak = A0 + ADOT * tk` and
/// `delta_nA = delta_n0 + 0.5 * delta_n0_dot * tk`. Orekit's `GNSSPropagator`
/// evaluates the mean motion from `A0` and solves Kepler's equation with
/// Odell and Gooding's starter and two Halley/Newton iterations. A nonpositive
/// `Ak` has no elliptic orbit and returns [`Error::InvalidInput`].
pub fn satellite_position_ecef_cnav(
    elements: &KeplerianElements,
    rates: &CnavRates,
    consts: &ConstellationConstants,
    t_sow_s: f64,
) -> Result<OrbitState> {
    validate::finite(t_sow_s, "t_sow_s").map_err(non_finite)?;
    let tk = time_from_reference_s(t_sow_s, elements.toe_sow);
    Ok(cnav::propagate(elements, rates, consts, tk)?.orbit)
}

pub(crate) fn satellite_velocity_cnav_at_tk(
    elements: &KeplerianElements,
    rates: &CnavRates,
    consts: &ConstellationConstants,
    tk_s: f64,
) -> Option<[f64; 3]> {
    let velocity = cnav::propagate(elements, rates, consts, tk_s)
        .ok()?
        .velocity();
    velocity.into_iter().all(f64::is_finite).then_some(velocity)
}

/// Evaluate the broadcast satellite clock offset (seconds) at GPS-scale time
/// `t_sow_s`, as RTKLIB `eph2pos` does.
///
/// The polynomial is evaluated at `dt = t - toc` without iteration, and the
/// relativistic term is `-2·√(μA)·e·sin E / c²`; `t_sow_s` is system time, not
/// satellite clock time. [`satellite_clock_bias_s`] is RTKLIB `eph2clk`, which
/// takes satellite clock time and iterates `dt` to remove the clock from it, for
/// forming a transmission time. `sin_e` is the eccentric-anomaly sine from the
/// position evaluation at the same instant; `tgd_s` is the single-frequency
/// group delay, subtracted in `dt_clock_total_s`.
pub fn satellite_clock_offset_s(
    clock: &ClockPolynomial,
    consts: &ConstellationConstants,
    elements: &KeplerianElements,
    sin_e: f64,
    t_sow_s: f64,
    tgd_s: f64,
) -> Result<ClockOffset> {
    validate_clock(clock)?;
    validate_constants(consts)?;
    validate_elements(elements)?;
    validate::finite(sin_e, "sin_e").map_err(non_finite)?;
    validate::finite(t_sow_s, "t_sow_s").map_err(non_finite)?;
    validate::finite(tgd_s, "tgd_s").map_err(non_finite)?;

    let offset = satellite_clock_offset_s_unchecked(clock, consts, elements, sin_e, t_sow_s, tgd_s);
    validate_clock_offset(&offset)?;
    Ok(offset)
}

pub(crate) fn satellite_clock_offset_s_unchecked(
    clock: &ClockPolynomial,
    consts: &ConstellationConstants,
    elements: &KeplerianElements,
    sin_e: f64,
    t_sow_s: f64,
    tgd_s: f64,
) -> ClockOffset {
    let dt = time_from_reference_s(t_sow_s, clock.toc_sow);
    satellite_clock_offset_at_deltas_unchecked(clock, consts, elements, sin_e, dt, tgd_s)
}

pub(crate) fn satellite_clock_offset_at_deltas_unchecked(
    clock: &ClockPolynomial,
    consts: &ConstellationConstants,
    elements: &KeplerianElements,
    sin_e: f64,
    dt: f64,
    tgd_s: f64,
) -> ClockOffset {
    let af0 = clock.af0;
    let af1 = clock.af1;
    let af2 = clock.af2;

    let dt_poly = af0 + af1 * dt + af2 * dt * dt;

    // *dts-=2.0*sqrt(mu*eph->A)*eph->e*sinE/SQR(CLIGHT); with A = SQR(sqrtA). Adding the
    // negated term to the polynomial is the same IEEE operation as subtracting it.
    let a = elements.sqrt_a * elements.sqrt_a;
    let dt_rel = -(2.0 * (consts.gm_m3_s2 * a).sqrt() * elements.e * sin_e
        / (SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S));

    let dt_total = dt_poly + dt_rel - tgd_s;

    ClockOffset {
        dt_clock_poly_s: dt_poly,
        dt_rel_s: dt_rel,
        tgd_s,
        dt_clock_total_s: dt_total,
    }
}

/// Broadcast satellite clock bias (seconds) at satellite clock time `t_sv_sow_s`,
/// without the relativistic term or a group delay: RTKLIB `eph2clk`.
///
/// `dt = t - toc` is refined twice as
/// `dt = ts - (af0 + af1·dt + af2·dt²)` with `ts` the first difference, which
/// removes the satellite clock from a time read on that clock, and the polynomial
/// is evaluated at the result. Subtracting the returned bias from the satellite
/// clock time gives system time, the epoch [`satellite_clock_offset_s`] and the
/// orbit are evaluated at.
pub fn satellite_clock_bias_s(clock: &ClockPolynomial, t_sv_sow_s: f64) -> Result<f64> {
    validate_clock(clock)?;
    validate::finite(t_sv_sow_s, "t_sv_sow_s").map_err(non_finite)?;
    let bias = satellite_clock_bias_s_unchecked(clock, t_sv_sow_s);
    validate::finite(bias, "satellite_clock_bias_s").map_err(non_finite)?;
    Ok(bias)
}

pub(crate) fn satellite_clock_bias_s_unchecked(clock: &ClockPolynomial, t_sv_sow_s: f64) -> f64 {
    // RTKLIB `eph2clk`:
    // t=ts=timediff(time,eph->toc);
    // for (i=0;i<2;i++) t=ts-(eph->f0+eph->f1*t+eph->f2*t*t);
    // return eph->f0+eph->f1*t+eph->f2*t*t;
    let ts = time_from_reference_s(t_sv_sow_s, clock.toc_sow);
    satellite_clock_bias_at_delta_unchecked(clock, ts)
}

pub(crate) fn satellite_clock_bias_at_delta_unchecked(clock: &ClockPolynomial, ts: f64) -> f64 {
    let mut t = ts;
    let mut refine = 0usize;
    while refine < CLOCK_MAX_ITER {
        t = ts - (clock.af0 + clock.af1 * t + clock.af2 * t * t);
        refine += 1;
    }
    clock.af0 + clock.af1 * t + clock.af2 * t * t
}

pub(crate) fn time_from_reference_delta_s(mut dt: f64) -> f64 {
    if dt > HALF_WEEK_S {
        dt -= SECONDS_PER_WEEK;
    }
    if dt < -HALF_WEEK_S {
        dt += SECONDS_PER_WEEK;
    }
    dt
}

/// A satellite's broadcast orbit and clock evaluated together at one instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SatelliteState {
    /// The orbit evaluation (ECEF position and all intermediates).
    pub orbit: OrbitState,
    /// The clock offset evaluation.
    pub clock: ClockOffset,
}

/// Evaluate the broadcast orbit and clock at the same instant.
///
/// This is the intended public entry point: it solves the orbit and feeds that
/// solution's eccentric-anomaly sine into the clock's relativistic term, so a
/// caller cannot accidentally pair a clock evaluation with `sin(E)` from a
/// different epoch. [`satellite_position_ecef`] and [`satellite_clock_offset_s`]
/// remain available for component-level parity testing.
pub fn satellite_state(
    elements: &KeplerianElements,
    clock: &ClockPolynomial,
    consts: &ConstellationConstants,
    t_sow_s: f64,
    tgd_s: f64,
    is_geo: bool,
) -> Result<SatelliteState> {
    validate_elements(elements)?;
    validate_clock(clock)?;
    validate_constants(consts)?;
    validate::finite(t_sow_s, "t_sow_s").map_err(non_finite)?;
    validate::finite(tgd_s, "tgd_s").map_err(non_finite)?;

    let state = satellite_state_unchecked(elements, clock, consts, t_sow_s, tgd_s, is_geo);
    validate_orbit_state(&state.orbit)?;
    validate_clock_offset(&state.clock)?;
    Ok(state)
}

pub(crate) fn satellite_state_unchecked(
    elements: &KeplerianElements,
    clock: &ClockPolynomial,
    consts: &ConstellationConstants,
    t_sow_s: f64,
    tgd_s: f64,
    is_geo: bool,
) -> SatelliteState {
    let tk = time_from_reference_s(t_sow_s, elements.toe_sow);
    let toc = time_from_reference_s(t_sow_s, clock.toc_sow);
    satellite_state_at_deltas_unchecked(elements, clock, consts, tk, toc, tgd_s, is_geo)
}

/// [`satellite_state`] at `tk_s` from the ephemeris reference time and
/// `toc_delta_s` from the clock reference time, with the validation
/// [`satellite_state`] runs on the elements, the clock, the constants and the
/// state.
pub(crate) fn satellite_state_at_deltas(
    elements: &KeplerianElements,
    clock: &ClockPolynomial,
    consts: &ConstellationConstants,
    tk_s: f64,
    toc_delta_s: f64,
    tgd_s: f64,
    is_geo: bool,
) -> Result<SatelliteState> {
    validate_elements(elements)?;
    validate_clock(clock)?;
    validate_constants(consts)?;
    validate::finite(tk_s, "tk_s").map_err(non_finite)?;
    validate::finite(toc_delta_s, "toc_delta_s").map_err(non_finite)?;
    validate::finite(tgd_s, "tgd_s").map_err(non_finite)?;

    let state = satellite_state_at_deltas_unchecked(
        elements,
        clock,
        consts,
        tk_s,
        toc_delta_s,
        tgd_s,
        is_geo,
    );
    validate_orbit_state(&state.orbit)?;
    validate_clock_offset(&state.clock)?;
    Ok(state)
}

pub(crate) fn satellite_state_at_deltas_unchecked(
    elements: &KeplerianElements,
    clock: &ClockPolynomial,
    consts: &ConstellationConstants,
    tk_s: f64,
    toc_delta_s: f64,
    tgd_s: f64,
    is_geo: bool,
) -> SatelliteState {
    let orbit = satellite_position_ecef_at_tk_unchecked(elements, consts, tk_s, is_geo);
    let clock = satellite_clock_offset_at_deltas_unchecked(
        clock,
        consts,
        elements,
        orbit.sin_e,
        toc_delta_s,
        tgd_s,
    );
    SatelliteState { orbit, clock }
}

/// Evaluate a GPS/QZSS CNAV-family broadcast orbit and clock at one instant.
///
/// The clock combines the broadcast polynomial at `t - toc` with Orekit's
/// `-2·(r·v)/c²` on the Earth-fixed position and velocity, then subtracts `tgd_s`.
pub fn satellite_state_cnav(
    elements: &KeplerianElements,
    rates: &CnavRates,
    clock: &ClockPolynomial,
    consts: &ConstellationConstants,
    t_sow_s: f64,
    tgd_s: f64,
) -> Result<SatelliteState> {
    validate::finite(t_sow_s, "t_sow_s").map_err(non_finite)?;
    let tk = time_from_reference_s(t_sow_s, elements.toe_sow);
    let dt = time_from_reference_s(t_sow_s, clock.toc_sow);
    satellite_state_cnav_at_deltas(elements, rates, clock, consts, tk, dt, tgd_s)
}

pub(crate) fn satellite_state_cnav_at_deltas(
    elements: &KeplerianElements,
    rates: &CnavRates,
    clock: &ClockPolynomial,
    consts: &ConstellationConstants,
    tk: f64,
    dt: f64,
    tgd_s: f64,
) -> Result<SatelliteState> {
    validate_clock(clock)?;
    validate::finite(dt, "dt").map_err(non_finite)?;
    validate::finite(tgd_s, "tgd_s").map_err(non_finite)?;
    let state = cnav::propagate(elements, rates, consts, tk)?.with_clock(clock, dt, tgd_s);
    validate_clock_offset(&state.clock)?;
    Ok(state)
}

pub(crate) fn satellite_state_modern_at_deltas(
    elements: &KeplerianElements,
    rates: &CnavRates,
    clock: &ClockPolynomial,
    consts: &ConstellationConstants,
    tk: f64,
    dt: f64,
    navic: bool,
) -> Result<(SatelliteState, [f64; 3])> {
    validate_clock(clock)?;
    validate::finite(dt, "dt").map_err(non_finite)?;
    let propagated = cnav::propagate_with_mean_motion(elements, rates, consts, tk, navic)?;
    let velocity = propagated.velocity();
    for component in velocity {
        validate::finite(component, "velocity").map_err(non_finite)?;
    }
    // ISRO NavIC L1 Appendix B uses sqrt(A0). BDS B1C/B2a §7.5.2 and
    // B2b §7.4.2 use the propagated semi-major axis (equation 7-3).
    let sqrt_a = if navic {
        elements.sqrt_a
    } else {
        propagated.orbit.a.sqrt()
    };
    let correction = relativistic_clock_correction_s_unchecked(
        consts.dtr_f,
        elements.e,
        sqrt_a,
        propagated.orbit.sin_e,
    );
    let state = propagated.with_relativistic_correction(clock, dt, 0.0, correction);
    validate_clock_offset(&state.clock)?;
    Ok((state, velocity))
}

pub(crate) fn validate_elements(elements: &KeplerianElements) -> Result<()> {
    validate_positive(elements.sqrt_a, "elements.sqrt_a")?;
    validate_eccentricity(elements.e)?;
    validate::finite(elements.m0, "elements.m0").map_err(non_finite)?;
    validate::finite(elements.delta_n, "elements.delta_n").map_err(non_finite)?;
    validate::finite(elements.omega0, "elements.omega0").map_err(non_finite)?;
    validate::finite(elements.i0, "elements.i0").map_err(non_finite)?;
    validate::finite(elements.omega, "elements.omega").map_err(non_finite)?;
    validate::finite(elements.omega_dot, "elements.omega_dot").map_err(non_finite)?;
    validate::finite(elements.idot, "elements.idot").map_err(non_finite)?;
    validate::finite(elements.cuc, "elements.cuc").map_err(non_finite)?;
    validate::finite(elements.cus, "elements.cus").map_err(non_finite)?;
    validate::finite(elements.crc, "elements.crc").map_err(non_finite)?;
    validate::finite(elements.crs, "elements.crs").map_err(non_finite)?;
    validate::finite(elements.cic, "elements.cic").map_err(non_finite)?;
    validate::finite(elements.cis, "elements.cis").map_err(non_finite)?;
    validate_sow(elements.toe_sow, "elements.toe_sow")
}

pub(crate) fn validate_cnav_rates(rates: &CnavRates) -> Result<()> {
    validate::finite(rates.adot_m_s, "rates.adot_m_s").map_err(non_finite)?;
    validate::finite(rates.delta_n0_dot_rad_s2, "rates.delta_n0_dot_rad_s2")
        .map(|_| ())
        .map_err(non_finite)
}

pub(crate) fn validate_clock(clock: &ClockPolynomial) -> Result<()> {
    validate::finite(clock.af0, "clock.af0").map_err(non_finite)?;
    validate::finite(clock.af1, "clock.af1").map_err(non_finite)?;
    validate::finite(clock.af2, "clock.af2").map_err(non_finite)?;
    validate_sow(clock.toc_sow, "clock.toc_sow")
}

fn validate_constants(consts: &ConstellationConstants) -> Result<()> {
    validate_positive(consts.gm_m3_s2, "consts.gm_m3_s2")?;
    validate::finite(consts.omega_e_rad_s, "consts.omega_e_rad_s").map_err(non_finite)?;
    validate::finite(consts.dtr_f, "consts.dtr_f")
        .map(|_| ())
        .map_err(non_finite)
}

fn validate_orbit_state(state: &OrbitState) -> Result<()> {
    validate::finite(state.a, "orbit.a").map_err(non_finite)?;
    validate::finite(state.n0, "orbit.n0").map_err(non_finite)?;
    validate::finite(state.n, "orbit.n").map_err(non_finite)?;
    validate::finite(state.tk, "orbit.tk").map_err(non_finite)?;
    validate::finite(state.mk, "orbit.mk").map_err(non_finite)?;
    validate::finite(state.eccentric_anomaly, "orbit.eccentric_anomaly").map_err(non_finite)?;
    validate::finite(state.sin_e, "orbit.sin_e").map_err(non_finite)?;
    validate::finite(state.cos_e, "orbit.cos_e").map_err(non_finite)?;
    validate::finite(state.nu, "orbit.nu").map_err(non_finite)?;
    validate::finite(state.phi, "orbit.phi").map_err(non_finite)?;
    validate::finite(state.s2, "orbit.s2").map_err(non_finite)?;
    validate::finite(state.c2, "orbit.c2").map_err(non_finite)?;
    validate::finite(state.du, "orbit.du").map_err(non_finite)?;
    validate::finite(state.dr, "orbit.dr").map_err(non_finite)?;
    validate::finite(state.di, "orbit.di").map_err(non_finite)?;
    validate::finite(state.u, "orbit.u").map_err(non_finite)?;
    validate::finite(state.r, "orbit.r").map_err(non_finite)?;
    validate::finite(state.i, "orbit.i").map_err(non_finite)?;
    validate::finite(state.xp, "orbit.xp").map_err(non_finite)?;
    validate::finite(state.yp, "orbit.yp").map_err(non_finite)?;
    validate::finite(state.omega_k, "orbit.omega_k").map_err(non_finite)?;
    validate::finite(state.x_m, "orbit.x_m").map_err(non_finite)?;
    validate::finite(state.y_m, "orbit.y_m").map_err(non_finite)?;
    validate::finite(state.z_m, "orbit.z_m")
        .map(|_| ())
        .map_err(non_finite)
}

fn validate_clock_offset(clock: &ClockOffset) -> Result<()> {
    validate::finite(clock.dt_clock_poly_s, "clock.dt_clock_poly_s").map_err(non_finite)?;
    validate::finite(clock.dt_rel_s, "clock.dt_rel_s").map_err(non_finite)?;
    validate::finite(clock.tgd_s, "clock.tgd_s").map_err(non_finite)?;
    validate::finite(clock.dt_clock_total_s, "clock.dt_clock_total_s")
        .map(|_| ())
        .map_err(non_finite)
}

fn validate_eccentricity(eccentricity: f64) -> Result<()> {
    validate::finite(eccentricity, "eccentricity").map_err(non_finite)?;
    if (0.0..1.0).contains(&eccentricity) {
        Ok(())
    } else {
        Err(invalid_input("eccentricity", "out of range"))
    }
}

fn validate_sow(value: f64, field: &'static str) -> Result<()> {
    validate::finite(value, field).map_err(non_finite)?;
    if (0.0..SECONDS_PER_WEEK).contains(&value) {
        Ok(())
    } else {
        Err(invalid_input(field, "out of range"))
    }
}

fn validate_positive(value: f64, field: &'static str) -> Result<()> {
    validate::finite(value, field).map_err(non_finite)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(invalid_input(field, "not positive"))
    }
}

fn non_finite(error: validate::FieldError) -> Error {
    invalid_input(error.field(), error.reason())
}

fn invalid_input(field: &'static str, reason: &'static str) -> Error {
    Error::InvalidInput(format!("{field} {reason}"))
}

#[cfg(test)]
mod public_api_tests {
    use super::*;

    #[test]
    fn relativistic_clock_correction_exposes_broadcast_formula() {
        let dtr_f = ConstellationConstants::GPS.dtr_f;
        let eccentricity = 0.013_456_789;
        let sqrt_a = 5_153.795_477_5;
        let sin_e = -0.625;
        let got = relativistic_clock_correction_s(dtr_f, eccentricity, sqrt_a, sin_e)
            .expect("valid relativistic correction");
        let want = dtr_f * eccentricity * sqrt_a * sin_e;
        assert_eq!(got.to_bits(), want.to_bits());
    }

    fn g30_clock_and_elements() -> (ClockPolynomial, KeplerianElements) {
        let clock = ClockPolynomial {
            af0: 2.801_017_835_736e-4,
            af1: 1.364_242_052_659e-11,
            af2: 0.0,
            toc_sow: 345_600.0,
        };
        let elements = KeplerianElements {
            sqrt_a: 5.153_694_433_212e3,
            e: 8.238_640_730_269e-3,
            m0: 4.526_381_196_574e-1,
            delta_n: 5.172_358_306_628e-9,
            omega0: -2.222_277_607_240,
            i0: 9.363_375_859_903e-1,
            omega: -2.261_498_122_029,
            omega_dot: -8.306_060_266_464e-9,
            idot: 4.532_331_646_948e-10,
            cuc: -9.313_225_746_155e-9,
            cus: 9.464_100_003_242e-6,
            crc: 1.836_562_5e2,
            crs: -3.062_5,
            cic: -7.636_845_111_847e-8,
            cis: 7.450_580_596_924e-8,
            toe_sow: 345_600.0,
        };
        (clock, elements)
    }

    /// RTKLIB `eph2clk`: `t = ts = timediff(time, toc)`, then twice
    /// `t = ts - (f0 + f1*t + f2*t*t)`, and `f0 + f1*t + f2*t*t`. Record: G30 LNAV of
    /// 2026-07-02 00:00:00 GPST (toc 345600 s, af0 2.801017835736e-04 s, af1
    /// 1.364242052659e-11 s/s, af2 0) at 344970 s, so `ts = -630 s`; the two
    /// refinements give `t = -630.0002800931888 s` and the bias
    /// 2.8009318884484707e-04 s.
    #[test]
    fn satellite_clock_bias_matches_rtklib_eph2clk() {
        let (clock, _) = g30_clock_and_elements();
        let t_sow = 344_970.0;
        let bias = satellite_clock_bias_s(&clock, t_sow).expect("valid clock");

        let ts = t_sow - clock.toc_sow;
        let mut t = ts;
        for _ in 0..2 {
            t = ts - (clock.af0 + clock.af1 * t + clock.af2 * t * t);
        }
        let eph2clk = clock.af0 + clock.af1 * t + clock.af2 * t * t;
        assert_eq!(bias.to_bits(), eph2clk.to_bits());
        assert_eq!(bias.to_bits(), 4_553_802_431_015_611_053);
    }

    /// RTKLIB `eph2pos` evaluates the clock polynomial at `tk = t - toc` with no
    /// iteration: for the same G30 record at 344970 s, `tk = -630 s` and
    /// `f0 + f1*tk + f2*tk*tk = 2.8009318884866823e-04 s`, which is not the
    /// `eph2clk` value above. The relativistic term is
    /// `-2*sqrt(mu*A)*e*sinE/(c*c)` with `A = sqrtA*sqrtA`.
    #[test]
    fn broadcast_clock_offset_matches_rtklib_eph2pos() {
        let (clock, elements) = g30_clock_and_elements();
        let t_sow = 344_970.0;
        let sin_e = 0.5;
        let offset = satellite_clock_offset_s(
            &clock,
            &ConstellationConstants::GPS,
            &elements,
            sin_e,
            t_sow,
            0.0,
        )
        .expect("valid clock");

        let tk = t_sow - clock.toc_sow;
        let poly = clock.af0 + clock.af1 * tk + clock.af2 * tk * tk;
        assert_eq!(offset.dt_clock_poly_s.to_bits(), poly.to_bits());
        assert_eq!(offset.dt_clock_poly_s.to_bits(), 4_553_802_431_015_681_541);

        let a = elements.sqrt_a * elements.sqrt_a;
        let c = crate::astro::constants::physics::SPEED_OF_LIGHT_M_S;
        let mut dts = poly;
        dts -=
            2.0 * (ConstellationConstants::GPS.gm_m3_s2 * a).sqrt() * elements.e * sin_e / (c * c);
        assert_eq!(
            (offset.dt_clock_poly_s + offset.dt_rel_s).to_bits(),
            dts.to_bits()
        );
        assert_eq!(offset.dt_clock_total_s.to_bits(), dts.to_bits());
    }

    /// Newton's method as RTKLIB `eph2pos` writes it, over a grid of mean
    /// anomalies and eccentricities.
    #[test]
    fn eccentric_anomaly_is_rtklib_newton() {
        fn rtklib_kepler(m: f64, e: f64) -> (f64, usize) {
            let mut big_e = m;
            let mut ek = 0.0_f64;
            let mut n = 0usize;
            while (big_e - ek).abs() > 1e-13 && n < 30 {
                ek = big_e;
                big_e -= (big_e - e * libm::sin(big_e) - m) / (1.0 - e * libm::cos(big_e));
                n += 1;
            }
            (big_e, n)
        }
        for step in -12..=12 {
            let m = f64::from(step) * core::f64::consts::PI / 12.0;
            for e in [0.0, 1.0e-3, 0.02, 0.2, 0.7] {
                let got = eccentric_anomaly(m, e).expect("valid Kepler input");
                let (want, n) = rtklib_kepler(m, e);
                assert_eq!(got.value.to_bits(), want.to_bits(), "M={m} e={e}");
                assert_eq!(got.iterations, n, "M={m} e={e}");
            }
        }
        // A zero mean anomaly takes no step: `|E - Ek|` starts at 0.
        assert_eq!(eccentric_anomaly(0.0, 0.1).expect("valid").iterations, 0);
    }

    #[test]
    fn relativistic_clock_correction_rejects_invalid_inputs() {
        assert!(relativistic_clock_correction_s(f64::NAN, 0.01, 5_153.0, 0.5).is_err());
        assert!(relativistic_clock_correction_s(
            ConstellationConstants::GPS.dtr_f,
            1.0,
            5_153.0,
            0.5
        )
        .is_err());
        assert!(
            relativistic_clock_correction_s(ConstellationConstants::GPS.dtr_f, 0.01, 0.0, 0.5)
                .is_err()
        );
    }
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests;
