//! Solid-Earth pole tide station displacement (IERS Conventions 2010, §7.1.4).
//!
//! [`solid_earth_pole_tide`] computes the displacement of an Earth-fixed (ITRF)
//! station caused by the centrifugal-potential change of polar motion (the
//! "rotational deformation due to polar motion"). It is the sibling of
//! [`super::solid_earth_tide`] and is wired into the PPP correction stack in the
//! identical way: a per-epoch station displacement vector projected onto the
//! line of sight.
//!
//! Physics (IERS Conventions 2010, Chapter 7, §7.1.4):
//!
//! * The wobble variables are formed from the polar motion `(xp, yp)` and the
//!   IERS conventional mean pole `(x_bar, y_bar)`:
//!
//! ```text
//! m1 =  xp - x_bar   (arcsec)
//! m2 = -(yp - y_bar) (arcsec)
//! ```
//!
//! * The displacement, in the local radial / colatitude / longitude triad, is
//!   IERS Conventions (2010) Eq. (7.24):
//!
//! ```text
//! S_r      = -33 sin(2 theta) (m1 cos lambda + m2 sin lambda)  mm
//! S_theta  =  -9 cos(2 theta) (m1 cos lambda + m2 sin lambda)  mm
//! S_lambda =   9 cos(theta)   (m1 sin lambda - m2 cos lambda)  mm
//! ```
//!
//!   where `theta` is the geocentric colatitude and `lambda` the longitude. The
//!   integer mm coefficients embed the nominal degree-2 Love/Shida numbers
//!   h2 = 0.6078 and l2 = 0.0847 (radial scales with h2; the horizontal terms
//!   with l2). `S_theta` points to increasing colatitude (south), so the local
//!   north component is `-S_theta`; `S_lambda` is east; `S_r` is up.
//!
//! Mean pole model. The IERS 2010 conventional mean pole (a cubic until 2010.0,
//! linear thereafter; IERS Conventions 2010 Table 7.7) was revised in 2018 to a
//! single **linear secular pole**, because the original post-2010 linear
//! extrapolation diverges from the observed secular drift at the multi-cm level
//! within a decade. This module uses the **revised IERS (2018) linear secular
//! pole** (updated Chapter 7), which is the conventional model for the modern
//! (post-2010) epochs Sidereon targets and the one adopted for ITRF2014/2020:
//!
//! ```text
//! x_bar(t) =  55.0 + 1.677 (t - 2000.0)  mas
//! y_bar(t) = 320.5 + 3.460 (t - 2000.0)  mas
//! ```
//!
//! with `t` in Julian years from 2000-01-01 12:00 UTC. RTKLIB demo5
//! `iers_secular_pole` uses the same coefficients but measures elapsed time
//! in GPS seconds from J2000.0 TT.
//!
//! Polar motion `(xp, yp)` is **not** available from the engine's embedded EOP
//! table (it carries UT1-UTC only; see
//! `crate::astro::frames::transforms::PolarMotion`). The caller therefore
//! supplies `xp`/`yp` in arcseconds, sourced from IERS EOP exactly like the
//! other Earth-orientation inputs. They must not be fabricated.

#[cfg(test)]
mod tests;

use crate::astro::constants::time::{DAYS_PER_JULIAN_YEAR, J2000_JD};
use crate::astro::constants::units::ARCSEC_TO_RAD;
use crate::dop::ecef_to_enu_rotation;
use crate::validate;

use super::{gregorian_to_two_part_julian_date, invalid_tide_input, TideError, TideInputErrorKind};

/// IERS (2018) linear secular pole coefficients, in milliarcseconds and
/// milliarcseconds per year (revised IERS Conventions 2010, updated Chapter 7).
const MEAN_POLE_X0_MAS: f64 = 55.0;
const MEAN_POLE_X_RATE_MAS_PER_YR: f64 = 1.677;
const MEAN_POLE_Y0_MAS: f64 = 320.5;
const MEAN_POLE_Y_RATE_MAS_PER_YR: f64 = 3.460;

/// Solid-Earth pole tide displacement of an ITRF station, in metres (ECEF).
///
/// Uses RTKLIB demo5 `tide_pole` with the IERS 2018 mean pole at the supplied
/// UTC date and hour. The latitude and local frame are geocentric as in
/// Eq. (7.24). RTKLIB's full `tidedisp` uses a geodetic latitude instead.
///
/// Arguments:
/// * `xsta` - geocentric station position (m, ITRF).
/// * `year`, `month`, `day` - UTC calendar date (selects the mean pole epoch).
/// * `fhr` - UTC fractional hour of the day (`hour + min/60 + sec/3600`).
/// * `xp_arcsec`, `yp_arcsec` - IERS polar motion of the date (arcsec). These
///   are a data dependency the caller supplies from IERS EOP; the engine does
///   not embed them.
///
/// Returns the displacement vector (m, geocentric ITRF), to be projected onto
/// the line of sight identically to [`super::solid_earth_tide`].
///
/// Returns [`TideError`] when inputs are non-finite, the date/hour is invalid,
/// or the station vector is degenerate (zero radius or on the polar axis).
pub fn solid_earth_pole_tide(
    xsta: &[f64; 3],
    year: i32,
    month: i32,
    day: i32,
    fhr: f64,
    xp_arcsec: f64,
    yp_arcsec: f64,
) -> Result<[f64; 3], TideError> {
    validate_pole_tide_domain(xsta, year, month, day, fhr, xp_arcsec, yp_arcsec)?;
    Ok(solid_earth_pole_tide_unchecked(
        xsta, year, month, day, fhr, xp_arcsec, yp_arcsec,
    ))
}

fn validate_pole_tide_domain(
    xsta: &[f64; 3],
    year: i32,
    month: i32,
    day: i32,
    fhr: f64,
    xp_arcsec: f64,
    yp_arcsec: f64,
) -> Result<(), TideError> {
    validate::finite_vec3(*xsta, "station position").map_err(invalid_tide_input)?;
    validate::civil_datetime_with_second_policy(
        i64::from(year),
        i64::from(month),
        i64::from(day),
        0,
        0,
        0.0,
        validate::CivilSecondPolicy::Continuous,
    )
    .map_err(invalid_tide_input)?;
    validate::finite_in_range_exclusive_upper(fhr, 0.0, 24.0, "fractional hour")
        .map_err(invalid_tide_input)?;
    validate::finite(xp_arcsec, "polar motion xp").map_err(invalid_tide_input)?;
    validate::finite(yp_arcsec, "polar motion yp").map_err(invalid_tide_input)?;

    if xsta[0] == 0.0 && xsta[1] == 0.0 {
        return Err(TideError::InvalidInput {
            field: if xsta[2] == 0.0 {
                "station radius"
            } else {
                "station horizontal radius"
            },
            kind: TideInputErrorKind::NotPositive,
        });
    }

    Ok(())
}

fn solid_earth_pole_tide_unchecked(
    xsta: &[f64; 3],
    year: i32,
    month: i32,
    day: i32,
    fhr: f64,
    xp_arcsec: f64,
    yp_arcsec: f64,
) -> [f64; 3] {
    let [x_bar, y_bar] = mean_pole_mas(year, month, day, fhr);
    // RTKLIB tide_pole receives the observed pole in radians and the mean
    // pole in milliarcseconds. Both enter the wobble in arcseconds.
    let m1 = xp_arcsec * ARCSEC_TO_RAD / ARCSEC_TO_RAD - x_bar * 1e-3;
    let m2 = -(yp_arcsec * ARCSEC_TO_RAD) / ARCSEC_TO_RAD + y_bar * 1e-3;

    let [x, y, z] = *xsta;
    let horizontal_squared = x * x + y * y;
    let lat = if horizontal_squared.is_normal() {
        libm::atan2(z, horizontal_squared.sqrt())
    } else {
        // A zero or subnormal sum can lose the horizontal direction just
        // as an overflowing sum can. Keep the largest coordinate at unity.
        let scale = x.abs().max(y.abs()).max(z.abs());
        let (sx, sy) = (x / scale, y / scale);
        libm::atan2(z / scale, (sx * sx + sy * sy).sqrt())
    };
    let lon = libm::atan2(y, x);
    let rotation = ecef_to_enu_rotation(lat, lon);
    let sin_lon = -rotation[0][0];
    let cos_lon = rotation[0][1];
    let mut radial = m1 * cos_lon + m2 * sin_lon;
    let mut east = m1 * sin_lon - m2 * cos_lon;
    // A projection can overflow even though the displacement in metres
    // fits. Only there, halve the wobble and restore the factor in metres.
    let scale = if radial.is_finite() && east.is_finite() {
        1.0
    } else {
        radial = (0.5 * m1) * cos_lon + (0.5 * m2) * sin_lon;
        east = (0.5 * m1) * sin_lon - (0.5 * m2) * cos_lon;
        2.0
    };
    let enu = [
        9e-3 * libm::sin(lat) * east,
        -9e-3 * libm::cos(2.0 * lat) * radial,
        -33e-3 * libm::sin(2.0 * lat) * radial,
    ];

    // enu2ecef multiplies the transposed xyz2enu matrix by the ENU vector.
    core::array::from_fn(|i| {
        let mut sum = 0.0;
        for (row, value) in rotation.iter().zip(enu) {
            sum += row[i] * value;
        }
        sum * scale
    })
}

/// IERS (2018) linear secular mean pole at the given UTC epoch, in milliarcseconds.
fn mean_pole_mas(year: i32, month: i32, day: i32, fhr: f64) -> [f64; 2] {
    let (jd0, jd1) = gregorian_to_two_part_julian_date(year, month, day);
    let years = ((jd0 - J2000_JD) + jd1 + fhr / 24.0) / DAYS_PER_JULIAN_YEAR;
    [
        MEAN_POLE_X0_MAS + MEAN_POLE_X_RATE_MAS_PER_YR * years,
        MEAN_POLE_Y0_MAS + MEAN_POLE_Y_RATE_MAS_PER_YR * years,
    ]
}
