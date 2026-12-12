//! Analytic low-precision Sun and Moon positions: mean of date, GCRS and ECEF.
//!
//! The Earth-centered-inertial series below are the standard low-precision
//! analytic solar/lunar formulae (Montenbruck & Gill, "Satellite Orbits",
//! sec. 3.3.2 / 3.3.3) as carried by common open GNSS code. They take the time
//! argument `t` in Julian centuries of Terrestrial Time since the J2000.0 epoch
//! (2000-01-01T12:00:00 TT). The five fundamental (Delaunay) arguments
//! `{l, l', F, D, Omega}` are evaluated by `ast_args` from the IAU 1980
//! nutation series coefficients.
//!
//! The series are referred to the mean equator and equinox of date (their mean
//! longitude and obliquity are of-date), so the resulting vectors are rotated
//! into the Earth-fixed (ITRS) frame with
//! [`crate::astro::frames::transforms::mean_of_date_to_itrs_matrix`] (IAU 2000A
//! nutation + GAST). Precession is already implicit in the of-date series and is
//! deliberately NOT re-applied; the full GCRS->ITRS transform would double-count
//! it (about 0.37 deg of Sun-direction error at epoch 2026).
//!
//! [`sun_moon_eci`] and [`sun_moon_eci_at`] return the series in that mean of
//! date frame. They are not GCRS vectors: GCRS (the frame of the GCRF states of
//! [`crate::astro::state::CartesianState`]) differs from the mean equator and
//! equinox of date by the precession accumulated since J2000.0 plus the frame
//! bias, about 0.37 deg at 2026, growing by about 0.014 deg per year. For use
//! with GCRF states, [`sun_moon_gcrs`], [`sun_moon_gcrs_at`] and
//! [`sun_moon_gcrs_at_tdb_seconds`] rotate the series to GCRS with
//! [`crate::astro::frames::transforms::mean_of_date_to_gcrs_vector`], using
//! the EME2000 frame bias and IAU 2006 precession at TT. The solar radiation pressure,
//! Earth radiation pressure and third-body force models use these GCRS vectors.
//!
//! Against the JPL DE440 Sun and Moon in GCRF, the GCRS vectors stay within the
//! accuracy the low-precision series are published with, from 1990 to 2050;
//! read as GCRS without the rotation, the mean of date Sun is about 0.37 deg off
//! at 2026.

use crate::astro::constants::astro::MONTENBRUCK_AU_M;
use crate::astro::constants::earth::WGS84_A_M;
use crate::astro::constants::time::{DAYS_PER_JULIAN_CENTURY, J2000_JD, SECONDS_PER_DAY};
use crate::astro::constants::units::{ARCSEC_TO_RAD, DEG_TO_RAD};
use crate::astro::frames::transforms::{
    mat3_vec3_mul_unchecked, mean_of_date_to_gcrs_rotation, mean_of_date_to_gcrs_rotation_field,
    mean_of_date_to_itrs_matrix, mean_of_date_to_itrs_matrix_with_polar_motion,
    mean_of_date_tt_centuries, seconds_to_centuries, FrameTransformError, PolarMotion,
};
use crate::astro::math::ad::{FieldVec3, Grad};
use crate::astro::math::angles::reduce_polynomial;
use crate::astro::time::scales::{tt_from_tdb_j2000_seconds, TimeScales};
use crate::validate;

/// Sun and Moon positions (metres) in a single frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunMoon {
    /// Sun position vector (m).
    pub sun: [f64; 3],
    /// Moon position vector (m).
    pub moon: [f64; 3],
}

/// Error returned by Sun/Moon ephemeris helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SunMoonError {
    /// A public ephemeris input was non-finite or outside its valid domain.
    #[error("invalid Sun/Moon input {field}: {reason}")]
    InvalidInput {
        /// Label from validation: `"t"`, `"jd_tt"` or
        /// `"epoch_tdb_seconds"` for a non-finite time input, or `"sun[0]"`
        /// through `"sun[2]"` / `"moon[0]"` through `"moon[2]"` for a
        /// non-finite computed vector component.
        field: &'static str,
        /// Static reason copied from validation; this module's finite checks
        /// report `"not finite"` for a non-finite input or computed component.
        reason: &'static str,
    },
    /// A frame transform rejected the supplied time scales.
    #[error("Sun/Moon frame transform failed: {0}")]
    FrameTransform(#[from] FrameTransformError),
}

// IAU 1980 nutation coefficients for l, l', F, D, Omega.
const DELAUNAY_COEFFICIENTS: [[f64; 5]; 5] = [
    [
        134.96340251,
        1717915923.2178,
        31.8792,
        0.051635,
        -0.00024470,
    ],
    [357.52910918, 129596581.0481, -0.5532, 0.000136, -0.00001149],
    [
        93.27209062,
        1739527262.8478,
        -12.7512,
        -0.001037,
        0.00000417,
    ],
    [
        297.85019547,
        1602961601.2090,
        -6.3706,
        0.006593,
        -0.00003169,
    ],
    [125.04455501, -6962890.2665, 7.4722, 0.007702, -0.00005939],
];

/// Fundamental (Delaunay) arguments `f = {l, l', F, D, Omega}` in radians for
/// the given time `t` (Julian centuries TT since J2000). IAU 1980 series.
fn ast_args(t: f64, reduce: bool) -> [f64; 5] {
    if reduce {
        return DELAUNAY_COEFFICIENTS.map(|mut coefficients| {
            coefficients[0] *= 3600.0;
            reduce_polynomial(t, &coefficients, 1_296_000) * ARCSEC_TO_RAD
        });
    }

    let mut tt = [0.0_f64; 4];
    tt[0] = t;
    for i in 1..4 {
        tt[i] = tt[i - 1] * t;
    }

    let mut f = [0.0_f64; 5];
    for i in 0..5 {
        let coefficients = &DELAUNAY_COEFFICIENTS[i];
        let mut v = coefficients[0] * 3600.0;
        for j in 0..4 {
            v += coefficients[j + 1] * tt[j];
        }
        f[i] = libm::fmod(v * ARCSEC_TO_RAD, std::f64::consts::TAU);
    }
    f
}

/// Analytic Sun and Moon geocentric positions (metres) referred to the **mean
/// equator and equinox of date**, for time `t` in Julian centuries of TT since
/// J2000.0.
///
/// The analytic series follow the low-precision branches of RTKLIB demo5
/// `sunpos_eci` and `moonpos_eci` at the same century argument.
///
/// The vectors are in the frame the series are written in (Montenbruck & Gill,
/// "Satellite Orbits", 3.3.2 and 3.3.3), not GCRS: read as GCRS they are off by
/// the precession since J2000.0 plus the frame bias (about 0.37 deg at 2026).
/// Use [`sun_moon_gcrs`] for vectors to combine with GCRF states, and
/// [`sun_moon_ecef`] for Earth-fixed vectors.
pub fn sun_moon_eci(t: f64) -> Result<SunMoon, SunMoonError> {
    validate::finite(t, "t").map_err(map_sun_moon_input)?;
    validate_sun_moon(sun_moon_eci_unchecked(t))
}

fn sun_moon_eci_unchecked(t: f64) -> SunMoon {
    let mean = sun_moon_series_in_range(t, false);
    if t.is_finite()
        && mean
            .sun
            .iter()
            .chain(&mean.moon)
            .any(|value| !value.is_finite())
    {
        sun_moon_series_in_range(t, true)
    } else {
        mean
    }
}

fn sun_moon_series_in_range(t: f64, reduce: bool) -> SunMoon {
    use libm::{cos, sin};
    let f = ast_args(t, reduce);
    let linear_angle = |constant, rate| {
        if reduce {
            reduce_polynomial(t, &[constant, rate], 360)
        } else {
            constant + rate * t
        }
    };

    // Obliquity of the ecliptic (deg -> rad).
    let eps = linear_angle(23.439291, -0.0130042);
    let sine = sin(eps * DEG_TO_RAD);
    let cose = cos(eps * DEG_TO_RAD);

    // Sun position in ECI.
    let ms = linear_angle(357.5277233, 35999.05034);
    let ls = linear_angle(280.460, 36000.770)
        + 1.914666471 * sin(ms * DEG_TO_RAD)
        + 0.019994643 * sin(2.0 * ms * DEG_TO_RAD);
    let rs = MONTENBRUCK_AU_M
        * (1.000140612
            - 0.016708617 * cos(ms * DEG_TO_RAD)
            - 0.000139589 * cos(2.0 * ms * DEG_TO_RAD));
    let sinl = sin(ls * DEG_TO_RAD);
    let cosl = cos(ls * DEG_TO_RAD);
    let sun = [rs * cosl, rs * cose * sinl, rs * sine * sinl];

    // Moon position in ECI.
    let lm = linear_angle(218.32, 481267.883) + 6.29 * sin(f[0]) - 1.27 * sin(f[0] - 2.0 * f[3])
        + 0.66 * sin(2.0 * f[3])
        + 0.21 * sin(2.0 * f[0])
        - 0.19 * sin(f[1])
        - 0.11 * sin(2.0 * f[2]);
    let pm = 5.13 * sin(f[2]) + 0.28 * sin(f[0] + f[2])
        - 0.28 * sin(f[2] - f[0])
        - 0.17 * sin(f[2] - 2.0 * f[3]);
    // Geocentric distance is the equatorial radius over the sine of the
    // horizontal parallax. The parallax is under a degree, so sin(x) is
    // within 4e-5 of x and dropping the sine would move the Moon ~17 km
    // while still passing any coarse range check.
    let rm = WGS84_A_M
        / sin((0.9508
            + 0.0518 * cos(f[0])
            + 0.0095 * cos(f[0] - 2.0 * f[3])
            + 0.0078 * cos(2.0 * f[3])
            + 0.0028 * cos(2.0 * f[0]))
            * DEG_TO_RAD);
    let sinlm = sin(lm * DEG_TO_RAD);
    let coslm = cos(lm * DEG_TO_RAD);
    let sinp = sin(pm * DEG_TO_RAD);
    let cosp = cos(pm * DEG_TO_RAD);
    let moon = [
        rm * cosp * coslm,
        rm * (cose * cosp * sinlm - sine * sinp),
        rm * (sine * cosp * sinlm + cose * sinp),
    ];

    SunMoon { sun, moon }
}

/// Analytic Sun and Moon positions (metres) referred to the **mean equator and
/// equinox of date** for a resolved time, forming the Julian-century TT
/// argument [`sun_moon_eci`] expects from the precise [`TimeScales`].
///
/// This is the time-tagged entry point [`sun_moon_ecef`] rotates into ITRS. It is
/// public so a caller holding a [`TimeScales`] (e.g. one per epoch of a grid) can
/// obtain the mean of date vectors without re-deriving the century argument; the
/// `jd_tt -> t -> sun_moon_eci` chain is identical to the one `sun_moon_ecef`
/// consumes, so the two stay consistent.
///
/// Like [`sun_moon_eci`], the vectors are mean of date, not GCRS; use
/// [`sun_moon_gcrs_at`] for vectors to combine with GCRF states.
pub fn sun_moon_eci_at(ts: &TimeScales) -> Result<SunMoon, SunMoonError> {
    validate::finite(ts.jd_tt, "jd_tt").map_err(map_sun_moon_input)?;
    let t = (ts.jd_tt - J2000_JD) / DAYS_PER_JULIAN_CENTURY;
    validate_sun_moon(sun_moon_eci_unchecked(t))
}

/// Analytic Sun and Moon geocentric positions (metres) in GCRS, for time
/// `t_tt_centuries` in Julian centuries of TT since J2000.0.
///
/// These are the vectors to use with GCRF states
/// ([`crate::astro::state::CartesianState`]): the [`sun_moon_eci`] series
/// rotated from the mean equator and equinox of date to GCRS by
/// [`crate::astro::frames::transforms::mean_of_date_to_gcrs_vector`], using
/// the EME2000 frame bias and IAU 2006 precession.
///
/// The series and the rotation both use TT. The positions retain the
/// accuracy of the low-precision series (Montenbruck & Gill, "Satellite
/// Orbits", 3.3.2 and 3.3.3).
pub fn sun_moon_gcrs(t_tt_centuries: f64) -> Result<SunMoon, SunMoonError> {
    validate::finite(t_tt_centuries, "t").map_err(map_sun_moon_input)?;
    validate_sun_moon(rotate_to_gcrs(
        sun_moon_eci_unchecked(t_tt_centuries),
        t_tt_centuries,
    ))
}

/// Analytic Sun and Moon geocentric positions (metres) in GCRS for a resolved
/// time. Evaluates the series and rotation using the split TT Julian date.
/// A non-finite `jd_whole` or `tt_fraction` is reported by the frame transform.
pub fn sun_moon_gcrs_at(ts: &TimeScales) -> Result<SunMoon, SunMoonError> {
    sun_moon_gcrs(mean_of_date_tt_centuries(ts)?)
}

/// Analytic Sun and Moon geocentric positions (metres) in GCRS at an epoch in
/// TDB seconds since J2000.0, the time tag of propagation states
/// ([`crate::astro::state::CartesianState::epoch_tdb_seconds`]).
///
/// The epoch is converted to TT with the inverse of the TDB - TT series
/// [`TimeScales`] uses. See [`sun_moon_gcrs`].
pub fn sun_moon_gcrs_at_tdb_seconds(epoch_tdb_seconds: f64) -> Result<SunMoon, SunMoonError> {
    validate::finite(epoch_tdb_seconds, "epoch_tdb_seconds").map_err(map_sun_moon_input)?;
    let tt_seconds = tt_from_tdb_j2000_seconds(epoch_tdb_seconds);
    let t = seconds_to_centuries(tt_seconds);
    validate_sun_moon(rotate_to_gcrs(sun_moon_eci_unchecked(t), t))
}

fn tdb_minus_tt_seconds_fdlibm(tt_seconds: f64) -> f64 {
    use crate::astro::math::fdlibm::sin;
    let t = tt_seconds / (DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY);
    0.001657 * sin(628.3076 * t + 6.2401)
        + 0.000022 * sin(575.3385 * t + 4.2970)
        + 0.000014 * sin(1256.6152 * t + 6.1969)
        + 0.000005 * sin(606.9777 * t + 4.0212)
        + 0.000005 * sin(52.9691 * t + 0.4444)
        + 0.000002 * sin(21.3299 * t + 5.5431)
        + 0.000010 * t * sin(628.3076 * t + 4.2490)
}

/// Analytic GCRS positions for SI propagation at TT seconds past J2000.
///
/// As in [`sun_moon_gcrs_field`], the TT → TDB → TT conversions use
/// fdlibm sine. The mean-of-date series use RTKLIB's portable libm.
pub(crate) fn sun_moon_gcrs_at_tt_seconds(tt_seconds: f64) -> Result<SunMoon, SunMoonError> {
    let tdb_seconds = tt_seconds + tdb_minus_tt_seconds_fdlibm(tt_seconds);
    validate::finite(tdb_seconds, "epoch_tdb_seconds").map_err(map_sun_moon_input)?;
    let first = tdb_seconds - tdb_minus_tt_seconds_fdlibm(tdb_seconds);
    let tt = tdb_seconds - tdb_minus_tt_seconds_fdlibm(first);
    sun_moon_gcrs(seconds_to_centuries(tt))
}

/// Analytic GCRS Sun and Moon positions in forward-mode `Grad` arithmetic
/// at a TT epoch (seconds past J2000), the analytic bodies of orbit-parameter
/// fitting.
///
/// The values follow [`sun_moon_gcrs_at_tt_seconds`], including the choice
/// of sine and cosine for the time conversions and the analytic series.
pub(crate) fn sun_moon_gcrs_field<const N: usize>(
    tt_seconds: Grad<N>,
) -> Result<(FieldVec3<N>, FieldVec3<N>), SunMoonError> {
    if !tt_seconds.is_all_finite() {
        return Err(SunMoonError::InvalidInput {
            field: "t",
            reason: "not finite",
        });
    }
    let century_seconds = DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY;
    let tdb_minus_tt_series = |t: Grad<N>| {
        fdlibm_sin_field(t.mul_f64(628.3076).add_f64(6.2401))
            .mul_f64(0.001657)
            .add(fdlibm_sin_field(t.mul_f64(575.3385).add_f64(4.2970)).mul_f64(0.000022))
            .add(fdlibm_sin_field(t.mul_f64(1256.6152).add_f64(6.1969)).mul_f64(0.000014))
            .add(fdlibm_sin_field(t.mul_f64(606.9777).add_f64(4.0212)).mul_f64(0.000005))
            .add(fdlibm_sin_field(t.mul_f64(52.9691).add_f64(0.4444)).mul_f64(0.000005))
            .add(fdlibm_sin_field(t.mul_f64(21.3299).add_f64(5.5431)).mul_f64(0.000002))
            .add(
                t.mul_f64(0.000010)
                    .mul(fdlibm_sin_field(t.mul_f64(628.3076).add_f64(4.2490))),
            )
    };
    let tdb_minus_tt_seconds = |s: Grad<N>| tdb_minus_tt_series(s.div_f64(century_seconds));
    let tdb_seconds = tt_seconds.add(tdb_minus_tt_seconds(tt_seconds));
    let first = tdb_seconds.sub(tdb_minus_tt_seconds(tdb_seconds));
    let tt_from_tdb = tdb_seconds.sub(tdb_minus_tt_seconds(first));
    let t = tt_from_tdb.mul_f64(1.0 / century_seconds);

    let (mean_sun, mean_moon) = sun_moon_series_field(t);
    let r = mean_of_date_to_gcrs_rotation_field(t);
    let sun = r.apply(mean_sun);
    let moon = r.apply(mean_moon);
    for (name, vec) in [("sun", sun), ("moon", moon)] {
        for (idx, component) in [vec.x, vec.y, vec.z].into_iter().enumerate() {
            if !component.is_all_finite() {
                return Err(SunMoonError::InvalidInput {
                    field: vector_field(name, idx),
                    reason: "not finite",
                });
            }
        }
    }
    Ok((sun, moon))
}

#[inline]
fn fdlibm_sin_field<const N: usize>(x: Grad<N>) -> Grad<N> {
    use crate::astro::math::fdlibm::{cos, sin};
    x.compose(sin(x.value), cos(x.value))
}

#[inline]
fn sin_field<const N: usize>(x: Grad<N>) -> Grad<N> {
    x.compose(libm::sin(x.value), libm::cos(x.value))
}

#[inline]
fn cos_field<const N: usize>(x: Grad<N>) -> Grad<N> {
    x.compose(libm::cos(x.value), -libm::sin(x.value))
}

fn ast_args_field<const N: usize>(t: Grad<N>) -> [Grad<N>; 5] {
    let mut tt = [Grad::<N>::ZERO; 4];
    tt[0] = t;
    for i in 1..4 {
        tt[i] = tt[i - 1].mul(t);
    }
    let mut f = [Grad::<N>::ZERO; 5];
    for i in 0..5 {
        let coefficients = &DELAUNAY_COEFFICIENTS[i];
        let mut v = Grad::<N>::constant(coefficients[0] * 3600.0);
        for j in 0..4 {
            v = v.add(tt[j].mul_f64(coefficients[j + 1]));
        }
        let rad = v.mul_f64(ARCSEC_TO_RAD);
        let reduced = libm::fmod(rad.value, std::f64::consts::TAU);
        f[i] = rad.compose(reduced, 1.0);
    }
    f
}

fn sun_moon_series_field<const N: usize>(t: Grad<N>) -> ([Grad<N>; 3], [Grad<N>; 3]) {
    let f = ast_args_field(t);
    let eps = Grad::<N>::constant(23.439291).sub(t.mul_f64(0.0130042));
    let eps_rad = eps.mul_f64(DEG_TO_RAD);
    let sine = sin_field(eps_rad);
    let cose = cos_field(eps_rad);

    let ms = Grad::<N>::constant(357.5277233).add(t.mul_f64(35999.05034));
    let ms_rad = ms.mul_f64(DEG_TO_RAD);
    let two_ms_rad = ms.mul_f64(2.0).mul_f64(DEG_TO_RAD);
    let ls = Grad::<N>::constant(280.460)
        .add(t.mul_f64(36000.770))
        .add(sin_field(ms_rad).mul_f64(1.914666471))
        .add(sin_field(two_ms_rad).mul_f64(0.019994643));
    let rs = Grad::<N>::constant(1.000140612)
        .sub(cos_field(ms_rad).mul_f64(0.016708617))
        .sub(cos_field(two_ms_rad).mul_f64(0.000139589))
        .mul_f64(MONTENBRUCK_AU_M);
    let ls_rad = ls.mul_f64(DEG_TO_RAD);
    let sinl = sin_field(ls_rad);
    let cosl = cos_field(ls_rad);
    let sun = [rs.mul(cosl), rs.mul(cose).mul(sinl), rs.mul(sine).mul(sinl)];

    let two_f0 = f[0].mul_f64(2.0);
    let two_f2 = f[2].mul_f64(2.0);
    let two_f3 = f[3].mul_f64(2.0);
    let lm = Grad::<N>::constant(218.32)
        .add(t.mul_f64(481267.883))
        .add(sin_field(f[0]).mul_f64(6.29))
        .sub(sin_field(f[0].sub(two_f3)).mul_f64(1.27))
        .add(sin_field(two_f3).mul_f64(0.66))
        .add(sin_field(two_f0).mul_f64(0.21))
        .sub(sin_field(f[1]).mul_f64(0.19))
        .sub(sin_field(two_f2).mul_f64(0.11));
    let pm = sin_field(f[2])
        .mul_f64(5.13)
        .add(sin_field(f[0].add(f[2])).mul_f64(0.28))
        .sub(sin_field(f[2].sub(f[0])).mul_f64(0.28))
        .sub(sin_field(f[2].sub(two_f3)).mul_f64(0.17));
    let parallax = Grad::<N>::constant(0.9508)
        .add(cos_field(f[0]).mul_f64(0.0518))
        .add(cos_field(f[0].sub(two_f3)).mul_f64(0.0095))
        .add(cos_field(two_f3).mul_f64(0.0078))
        .add(cos_field(two_f0).mul_f64(0.0028));
    let sin_parallax = sin_field(parallax.mul_f64(DEG_TO_RAD));
    let inv_sin_parallax = 1.0 / sin_parallax.value;
    let rm = sin_parallax.compose(
        WGS84_A_M / sin_parallax.value,
        -WGS84_A_M * (inv_sin_parallax * inv_sin_parallax),
    );
    let lm_rad = lm.mul_f64(DEG_TO_RAD);
    let pm_rad = pm.mul_f64(DEG_TO_RAD);
    let sinlm = sin_field(lm_rad);
    let coslm = cos_field(lm_rad);
    let sinp = sin_field(pm_rad);
    let cosp = cos_field(pm_rad);
    let moon = [
        rm.mul(cosp).mul(coslm),
        rm.mul(cose.mul(cosp).mul(sinlm).sub(sine.mul(sinp))),
        rm.mul(sine.mul(cosp).mul(sinlm).add(cose.mul(sinp))),
    ];
    (sun, moon)
}

fn rotate_to_gcrs(mean_of_date: SunMoon, tt_centuries: f64) -> SunMoon {
    let r = mean_of_date_to_gcrs_rotation(tt_centuries);
    SunMoon {
        sun: r.apply(mean_of_date.sun),
        moon: r.apply(mean_of_date.moon),
    }
}

/// Analytic Sun and Moon geocentric positions in the Earth-fixed (ITRS) frame
/// (metres) for the given UTC instant.
///
/// The analytic series ([`sun_moon_eci`]) are referred to the **mean equator and
/// equinox of date** (of-date mean longitude and obliquity), so they are rotated
/// to ITRS with [`mean_of_date_to_itrs_matrix`] (nutation + GAST). Precession is
/// already implicit in the of-date series and must NOT be applied a second time;
/// using the full GCRS->ITRS transform here would double-count precession (about
/// 0.37 deg of Sun-direction error at epoch 2026).
///
/// No single reference computes this composition. The series follow RTKLIB
/// demo5 `sunpos_eci` and `moonpos_eci`, evaluated here at TT, and the
/// mean-of-date to ITRS rotation follows Skyfield 1.54's nutation and
/// sidereal time. RTKLIB `sunmoonpos` evaluates the same series at UT1 and
/// rotates them with `eci2ecef`, which applies IAU 1976 precession, IAU 1980
/// nutation and GAST, so its Earth-fixed vectors differ from these.
pub fn sun_moon_ecef(ts: &TimeScales) -> Result<SunMoon, SunMoonError> {
    sun_moon_ecef_with_polar_motion(ts, PolarMotion::ZERO)
}

/// Analytic Sun and Moon geocentric positions in the Earth-fixed (ITRS) frame
/// (metres), applying caller-supplied IERS polar motion in the same
/// mean-of-date-to-ITRS rotation used by the solid-tide force lane.
pub fn sun_moon_ecef_with_polar_motion(
    ts: &TimeScales,
    polar_motion: PolarMotion,
) -> Result<SunMoon, SunMoonError> {
    let eci = sun_moon_eci_at(ts)?;
    sun_moon_mean_to_ecef_with_polar_motion(eci, ts, polar_motion)
}

/// Rotate mean-of-date Sun/Moon positions to ITRS with zero polar motion.
pub(crate) fn sun_moon_mean_to_ecef(
    mean_of_date: SunMoon,
    ts: &TimeScales,
) -> Result<SunMoon, SunMoonError> {
    sun_moon_mean_to_ecef_with_polar_motion(mean_of_date, ts, PolarMotion::ZERO)
}

fn sun_moon_mean_to_ecef_with_polar_motion(
    mean_of_date: SunMoon,
    ts: &TimeScales,
    polar_motion: PolarMotion,
) -> Result<SunMoon, SunMoonError> {
    let r = if polar_motion == PolarMotion::ZERO {
        mean_of_date_to_itrs_matrix(ts)?
    } else {
        mean_of_date_to_itrs_matrix_with_polar_motion(ts, polar_motion)?
    };
    let sun = mat3_vec3_mul_unchecked(&r, &mean_of_date.sun);
    let moon = mat3_vec3_mul_unchecked(&r, &mean_of_date.moon);
    validate_sun_moon(SunMoon { sun, moon })
}

fn validate_sun_moon(value: SunMoon) -> Result<SunMoon, SunMoonError> {
    for (name, vector) in [("sun", &value.sun), ("moon", &value.moon)] {
        for (idx, component) in vector.iter().enumerate() {
            validate::finite(*component, vector_field(name, idx)).map_err(map_sun_moon_input)?;
        }
    }
    Ok(value)
}

fn vector_field(name: &str, idx: usize) -> &'static str {
    match (name, idx) {
        ("sun", 0) => "sun[0]",
        ("sun", 1) => "sun[1]",
        ("sun", 2) => "sun[2]",
        ("moon", 0) => "moon[0]",
        ("moon", 1) => "moon[1]",
        ("moon", 2) => "moon[2]",
        _ => "component",
    }
}

fn map_sun_moon_input(error: validate::FieldError) -> SunMoonError {
    SunMoonError::InvalidInput {
        field: error.field(),
        reason: error.reason(),
    }
}

#[cfg(all(test, sidereon_repo_tests))]
mod rtklib_tests {
    use super::*;

    /// RTKLIB demo5 `sunpos_eci` and `moonpos_eci` at common century arguments.
    fn rtklib_samples() -> Vec<(f64, SunMoon)> {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/bodies/sun_moon_eci_rtklib.json"
        ))
        .unwrap();
        let bits = |value: &serde_json::Value| {
            f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap())
        };
        let vector = |value: &serde_json::Value| std::array::from_fn(|axis| bits(&value[axis]));
        assert_eq!(ARCSEC_TO_RAD.to_bits(), bits(&fixture["as2r"]).to_bits());
        let samples = fixture["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 104);
        samples
            .iter()
            .map(|sample| {
                let sun = vector(&sample["sun_m"]);
                let moon = vector(&sample["moon_m"]);
                (bits(&sample["t"]), SunMoon { sun, moon })
            })
            .collect()
    }

    fn assert_bits(actual: SunMoon, expected: SunMoon, label: std::fmt::Arguments<'_>) {
        for (name, actual, expected) in [
            ("sun", actual.sun, expected.sun),
            ("moon", actual.moon, expected.moon),
        ] {
            for axis in 0..3 {
                assert_eq!(
                    actual[axis].to_bits(),
                    expected[axis].to_bits(),
                    "{label}: {name}[{axis}]"
                );
            }
        }
    }

    #[test]
    fn sun_moon_eci_matches_rtklib_analytic_series_bit_for_bit() {
        for (t, expected) in rtklib_samples() {
            assert_bits(sun_moon_eci(t).unwrap(), expected, format_args!("t={t}"));
        }
    }

    #[test]
    fn fit_series_matches_rtklib_bit_for_bit() {
        // Negative arguments distinguish signed fmod from Euclidean reduction.
        for (t, expected) in rtklib_samples() {
            let (sun, moon) = sun_moon_series_field(Grad::<1>::variable(0, t));
            let actual = SunMoon {
                sun: sun.map(|component| component.value),
                moon: moon.map(|component| component.value),
            };
            assert_bits(actual, expected, format_args!("t={t}"));
        }
    }

    #[test]
    fn propagation_and_fit_bodies_match_rtklib_series_bit_for_bit() {
        // All sample epochs are dyadic centuries and retain their exact t
        // through TT → TDB → TT. Apply the same GCRS rotation to RTKLIB's
        // vectors to isolate the series used by propagation and fitting.
        let century = DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY;
        for (t, mean) in rtklib_samples() {
            let expected = rotate_to_gcrs(mean, t);
            let tt = t * century;
            let propagation = sun_moon_gcrs_at_tt_seconds(tt).unwrap();
            assert_bits(propagation, expected, format_args!("propagation, t={t}"));
            let (sun, moon) = sun_moon_gcrs_field(Grad::<1>::variable(0, tt)).unwrap();
            let fit = SunMoon {
                sun: [sun.x.value, sun.y.value, sun.z.value],
                moon: [moon.x.value, moon.y.value, moon.z.value],
            };
            assert_bits(fit, expected, format_args!("fit, t={t}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_moon_eci_rejects_non_finite_time() {
        for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                sun_moon_eci(t),
                Err(SunMoonError::InvalidInput {
                    field: "t",
                    reason: "not finite"
                })
            );
        }
    }

    #[test]
    fn sun_moon_eci_at_rejects_non_finite_jd_tt() {
        let mut ts = TimeScales::from_utc(2026, 4, 30, 9, 45, 0.0).expect("valid UTC instant");
        ts.jd_tt = f64::NAN;

        assert_eq!(
            sun_moon_eci_at(&ts),
            Err(SunMoonError::InvalidInput {
                field: "jd_tt",
                reason: "not finite"
            })
        );
    }

    fn angle_deg(a: [f64; 3], b: [f64; 3]) -> f64 {
        let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let cross = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        libm::atan2(
            libm::sqrt(cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]),
            dot,
        )
        .to_degrees()
    }

    #[test]
    fn sun_moon_gcrs_at_rotates_the_tt_series() {
        use crate::astro::frames::transforms::mean_of_date_to_gcrs_vector;
        for (year, month, day) in [(1990, 3, 1), (2026, 11, 23), (2049, 7, 15)] {
            let ts = TimeScales::from_utc(year, month, day, 18, 0, 0.0).expect("valid UTC");
            let t = mean_of_date_tt_centuries(&ts).unwrap();
            let mean = sun_moon_eci(t).expect("mean of date");
            let gcrs = sun_moon_gcrs_at(&ts).expect("GCRS");
            assert_eq!(
                gcrs.sun,
                mean_of_date_to_gcrs_vector(mean.sun, &ts).unwrap()
            );
            assert_eq!(
                gcrs.moon,
                mean_of_date_to_gcrs_vector(mean.moon, &ts).unwrap()
            );
        }
    }

    #[test]
    fn gcrs_entry_points_agree_on_one_instant() {
        for epoch_tdb_seconds in [-3.0e8, 0.0, 10_001.0, 8.17e8, 1.57e9] {
            let t_tt = seconds_to_centuries(tt_from_tdb_j2000_seconds(epoch_tdb_seconds));
            let from_tdb = sun_moon_gcrs_at_tdb_seconds(epoch_tdb_seconds).expect("TDB seconds");
            let from_tt = sun_moon_gcrs(t_tt).expect("TT centuries");
            assert_eq!(from_tdb, from_tt);
        }
    }

    #[test]
    fn gcrs_and_mean_of_date_differ_by_the_accumulated_precession() {
        // The Sun lies in the ecliptic, about 90 deg from the precession axis,
        // so its direction turns by nearly the full rotation angle: 0.3757 deg
        // at 2026-11-23 (Orekit 13.1.10 MOD to GCRF, IERS 2010 conventions).
        let ts = TimeScales::from_utc(2026, 11, 23, 0, 0, 0.0).expect("valid UTC");
        let mean = sun_moon_eci_at(&ts).expect("mean of date");
        let gcrs = sun_moon_gcrs_at(&ts).expect("GCRS");
        let sun_deg = angle_deg(mean.sun, gcrs.sun);
        assert!(
            (0.374..0.377).contains(&sun_deg),
            "Sun turned {sun_deg} deg"
        );
        let moon_deg = angle_deg(mean.moon, gcrs.moon);
        assert!(
            (0.33..0.377).contains(&moon_deg),
            "Moon turned {moon_deg} deg"
        );

        // At J2000.0 only the frame bias (23 mas) separates the frames.
        let at_j2000 = sun_moon_gcrs(0.0).expect("GCRS");
        let mean_j2000 = sun_moon_eci(0.0).expect("mean of date");
        assert!(angle_deg(mean_j2000.sun, at_j2000.sun) < 25.0 / 3.6e6);
    }

    #[test]
    fn sun_moon_gcrs_accepts_time_scales_outside_the_ut1_table() {
        let ts = TimeScales::from_utc(2100, 1, 1, 0, 0, 0.0).expect("valid UTC");
        assert!(ts.ut1_degraded.is_some());
        assert!(sun_moon_gcrs_at(&ts).is_ok());
    }

    #[test]
    fn sun_moon_gcrs_rejects_non_finite_inputs_and_outputs() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                sun_moon_gcrs(value),
                Err(SunMoonError::InvalidInput {
                    field: "t",
                    reason: "not finite"
                })
            );
            assert_eq!(
                sun_moon_gcrs_at_tdb_seconds(value),
                Err(SunMoonError::InvalidInput {
                    field: "epoch_tdb_seconds",
                    reason: "not finite"
                })
            );
        }
        let mut ts = TimeScales::from_utc(2026, 4, 30, 9, 45, 0.0).expect("valid UTC instant");
        let expected = sun_moon_gcrs_at(&ts).expect("valid TT");
        ts.jd_tdb = f64::NAN;
        assert_eq!(sun_moon_gcrs_at(&ts), Ok(expected));
        ts.jd_tt = f64::NAN;
        assert_eq!(sun_moon_gcrs_at(&ts), Ok(expected));
        for (ts, field) in [
            (
                TimeScales {
                    jd_whole: f64::NAN,
                    ..ts
                },
                "jd_whole",
            ),
            (
                TimeScales {
                    tt_fraction: f64::NAN,
                    ..ts
                },
                "tt_fraction",
            ),
        ] {
            assert_eq!(
                sun_moon_gcrs_at(&ts),
                Err(SunMoonError::FrameTransform(
                    FrameTransformError::InvalidInput {
                        field,
                        reason: "must be finite",
                    }
                ))
            );
        }
        assert!(matches!(
            sun_moon_gcrs_at_tdb_seconds(f64::MAX),
            Err(SunMoonError::InvalidInput {
                field: "sun[0]" | "sun[1]" | "sun[2]" | "moon[0]" | "moon[1]" | "moon[2]",
                reason: "not finite"
            })
        ));
    }
}
