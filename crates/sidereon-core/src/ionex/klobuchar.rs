//! GPS broadcast Klobuchar single-frequency ionospheric delay.
//!
//! Implements the eight-coefficient half-cosine ionospheric group-delay model
//! defined in IS-GPS-200 (the L1 broadcast correction) in the operation order of
//! RTKLIB `ionmodel`. The model takes the receiver geodetic latitude, longitude
//! and height, the satellite azimuth and elevation, the GPS seconds of week, and
//! the eight broadcast alpha/beta coefficients, and returns the L1 ionospheric
//! group delay in meters.
//!
//! The delay returned is a group delay and is positive: it increases the
//! measured pseudorange (the carrier-phase advance is the negation of this
//! value). The model is dispersive, so the delay on a carrier other than L1 is
//! the L1 delay scaled by `(f_l1 / f)^2`, as RTKLIB `rescode` scales it.
//!
//! The published algorithm works in semicircles. The radian latitude,
//! longitude and elevation are divided by `PI`; the azimuth enters `sin`/`cos`
//! in radians. The local time is wrapped into the day with `floor`, the slant
//! factor is `1 + 16 (0.53 - E)^3` with the cube taken by `pow`, and the
//! diurnal term is the truncated Taylor expansion `1 + x^2 (-1/2 + x^2/24)`
//! while the phase magnitude is below 1.57, otherwise the night-time floor. The
//! delay is `(c * F) * (...)`. There is no fused multiply-add.

use core::f64::consts::PI;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

use super::carrier::carrier_delay_m;
use super::KlobucharParams;
use crate::constants::{C_M_S as C, F_L1_HZ, SECONDS_PER_DAY};
use crate::frame::Wgs84Geodetic;

/// RTKLIB `ionmodel` gives no delay for a receiver more than this far below
/// the ellipsoid, metres.
pub(crate) const KLOBUCHAR_MIN_HEIGHT_M: f64 = -1.0e3;

/// The GPS coefficients of 2004-01-01, RTKLIB `ion_default`.
pub(crate) const GPS_KLOBUCHAR_2004_01_01: KlobucharParams = KlobucharParams {
    alpha: [0.1118e-7, -0.7451e-8, -0.5961e-7, 0.1192e-6],
    beta: [0.1167e6, -0.2294e6, -0.1311e6, 0.1049e7],
};

/// Whether RTKLIB `norm(ion, 8)` of the coefficients is zero. The sum of nonnegative
/// squares is zero exactly when each binary64 product is zero, including products that
/// underflow.
pub(crate) fn is_zero_klobuchar(alpha: &[f64; 4], beta: &[f64; 4]) -> bool {
    alpha.iter().chain(beta).all(|&v| v * v == 0.0)
}

/// RTKLIB `ionmodel` uses `ion_default` (2004-01-01) for a set of zeros
/// ([`is_zero_klobuchar`]).
pub(crate) fn klobuchar_coefficients(alpha: [f64; 4], beta: [f64; 4]) -> ([f64; 4], [f64; 4]) {
    if is_zero_klobuchar(&alpha, &beta) {
        (
            GPS_KLOBUCHAR_2004_01_01.alpha,
            GPS_KLOBUCHAR_2004_01_01.beta,
        )
    } else {
        (alpha, beta)
    }
}

/// All intermediate quantities of one Klobuchar evaluation.
///
/// Carrying every intermediate (not just the final delay) lets a test
/// localise any divergence to a single algorithm step rather than only seeing
/// the end result move.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct KlobucharComponents {
    /// Earth-central angle between receiver and ionospheric pierce point (semicircles).
    pub psi: f64,
    /// Subionospheric (pierce-point) geodetic latitude, clamped (semicircles).
    pub phi_i: f64,
    /// Subionospheric (pierce-point) geodetic longitude (semicircles).
    pub lambda_i: f64,
    /// Geomagnetic latitude of the pierce point (semicircles).
    pub phi_m: f64,
    /// Local time at the pierce point, wrapped into the day with `floor` (seconds).
    pub t: f64,
    /// Obliquity (slant) factor mapping vertical to slant delay (dimensionless).
    pub f: f64,
    /// Cosine-term amplitude, floored at zero when finite (seconds).
    pub amp: f64,
    /// Cosine-term period, floored at 72000 (seconds).
    pub per: f64,
    /// Diurnal phase (radians).
    pub x: f64,
    /// Vertical group delay on L1 (seconds).
    pub vertical_s: f64,
    /// Slant ionospheric group delay on L1 (meters).
    pub delay_l1_m: f64,
}

/// Compute the Klobuchar L1 ionospheric group delay and every intermediate, as
/// RTKLIB `ionmodel` evaluates it above its cut-offs.
///
/// The receiver latitude and longitude and the satellite azimuth and elevation
/// are radians; `gps_tow_s` is the GPS seconds of week (any whole number of days
/// added to a second of day gives the same day wrap). `alpha` are the amplitude
/// polynomial coefficients and `beta` the period polynomial coefficients. The
/// returned `delay_l1_m` is the L1 group delay in positive meters.
#[allow(clippy::manual_clamp)]
pub(crate) fn klobuchar_l1_components(
    lat_rad: f64,
    lon_rad: f64,
    az_rad: f64,
    el_rad: f64,
    gps_tow_s: f64,
    alpha: [f64; 4],
    beta: [f64; 4],
) -> KlobucharComponents {
    let (alpha, beta) = klobuchar_coefficients(alpha, beta);

    // Earth-central angle (semicircles).
    let psi = 0.0137 / (el_rad / PI + 0.11) - 0.022;

    // Subionospheric latitude (semicircles), clamped to +-0.416.
    let mut phi_i = lat_rad / PI + psi * libm::cos(az_rad);
    if phi_i > 0.416 {
        phi_i = 0.416;
    } else if phi_i < -0.416 {
        phi_i = -0.416;
    }

    // Subionospheric longitude (semicircles).
    let lambda_i = lon_rad / PI + psi * libm::sin(az_rad) / libm::cos(phi_i * PI);

    // Geomagnetic latitude (semicircles).
    let phi_m = phi_i + 0.064 * libm::cos((lambda_i - 1.617) * PI);

    // Local time (seconds), wrapped into the day.
    let mut t = SECONDS_PER_DAY / 2.0 * lambda_i + gps_tow_s;
    t -= libm::floor(t / SECONDS_PER_DAY) * SECONDS_PER_DAY;

    // Slant factor.
    let f = 1.0 + 16.0 * libm::pow(0.53 - el_rad / PI, 3.0);

    // A non-finite daylight amplitude reaches carrier recovery for the exact floor.
    let mut amp = klobuchar_polynomial(alpha, phi_m);
    if amp.is_finite() && amp < 0.0 {
        amp = 0.0;
    }

    // The period must be recovered before it selects the diurnal phase.
    let mut per = klobuchar_polynomial(beta, phi_m);
    if !per.is_finite() {
        per = exact_klobuchar_polynomial(beta, phi_m)
            .and_then(|exact| exact.to_f64())
            .unwrap_or(per);
    }
    if per < 72000.0 {
        per = 72000.0;
    }

    // Phase (radians) and the L1 group delay (meters).
    let x = 2.0 * PI * (t - 50400.0) / per;
    let vertical_s = if libm::fabs(x) < 1.57 {
        5.0e-9 + amp * diurnal_factor(x)
    } else {
        5.0e-9
    };
    let delay_l1_m = C * f * vertical_s;

    KlobucharComponents {
        psi,
        phi_i,
        lambda_i,
        phi_m,
        t,
        f,
        amp,
        per,
        x,
        vertical_s,
        delay_l1_m,
    }
}

fn klobuchar_polynomial(coefficients: [f64; 4], phi_m: f64) -> f64 {
    let [c0, c1, c2, c3] = coefficients;
    c0 + phi_m * (c1 + phi_m * (c2 + phi_m * c3))
}

#[cold]
fn exact_klobuchar_polynomial(coefficients: [f64; 4], phi_m: f64) -> Option<BigRational> {
    let exact = BigRational::from_float;
    let phi = exact(phi_m)?;
    let [c0, c1, c2, c3] = coefficients;
    Some(exact(c0)? + &phi * (exact(c1)? + &phi * (exact(c2)? + &phi * exact(c3)?)))
}

fn diurnal_factor(x: f64) -> f64 {
    1.0 + x * x * (-0.5 + x * x / 24.0)
}

/// RTKLIB `ionmodel` scaled to the carrier as in `pntpos`.
pub(crate) fn klobuchar_unchecked(
    params: &KlobucharParams,
    receiver: Wgs84Geodetic,
    az_rad: f64,
    el_rad: f64,
    gps_tow_s: f64,
    frequency_hz: f64,
) -> f64 {
    // `ionmodel` gives a zero L1 delay at both cutoffs.
    if receiver.height_m < KLOBUCHAR_MIN_HEIGHT_M || el_rad <= 0.0 {
        return carrier_delay_m(0.0, frequency_hz);
    }
    let l1 = klobuchar_l1_components(
        receiver.lat_rad,
        receiver.lon_rad,
        az_rad,
        el_rad,
        gps_tow_s,
        params.alpha,
        params.beta,
    );
    if l1.delay_l1_m.is_finite() {
        return carrier_delay_m(l1.delay_l1_m, frequency_hz);
    }
    recover_carrier_delay(&l1, params.alpha, frequency_hz).unwrap_or(l1.delay_l1_m)
}

/// Earth radius and ionosphere height of the BeiDou model, kilometres.
const BEIDOU_EARTH_RADIUS_KM: f64 = 6378.0;
const BEIDOU_IONOSPHERE_HEIGHT_KM: f64 = 375.0;

/// BeiDou time is this far behind GPS time, seconds.
const GPST_MINUS_BDT_S: f64 = 14.0;

/// The delay of a BeiDou set on B1I in metres, by BDS-SIS-ICD-B1I-3.0, 5.2.4.7.
///
/// The model has the terms of the GPS one, but takes them at the geographic latitude
/// of the point where the ray meets a sphere 375 km above an Earth of 6378 km, with
/// its absolute value, at the local time there from BeiDou time. The period ends at
/// 172800 s, the daytime term is the cosine itself, and the slant factor is that of
/// the sphere. The angles are in radians and `gps_tow_s` is in GPS time. The delay is
/// zero where [`klobuchar_unchecked`] gives none.
#[allow(clippy::manual_clamp)]
pub(crate) fn beidou_klobuchar_b1i_m(
    params: &KlobucharParams,
    receiver: Wgs84Geodetic,
    az_rad: f64,
    el_rad: f64,
    gps_tow_s: f64,
) -> f64 {
    if receiver.height_m < KLOBUCHAR_MIN_HEIGHT_M || el_rad <= 0.0 {
        return 0.0;
    }
    // Cosine of the elevation at the sphere, and the angle at the Earth's centre.
    let ratio = BEIDOU_EARTH_RADIUS_KM / (BEIDOU_EARTH_RADIUS_KM + BEIDOU_IONOSPHERE_HEIGHT_KM)
        * libm::cos(el_rad);
    let psi = PI / 2.0 - el_rad - libm::asin(ratio);
    let (sin_psi, cos_psi) = libm::sincos(psi);
    let (sin_lat, cos_lat) = libm::sincos(receiver.lat_rad);
    let (sin_az, cos_az) = libm::sincos(az_rad);

    // Rounding can take the arguments of the arcsines out of their range at a pole.
    let phi_m = libm::asin((sin_lat * cos_psi + cos_lat * sin_psi * cos_az).clamp(-1.0, 1.0));
    let lambda_m =
        receiver.lon_rad + libm::asin((sin_psi * sin_az / libm::cos(phi_m)).clamp(-1.0, 1.0));

    let mut t = gps_tow_s - GPST_MINUS_BDT_S + lambda_m * (SECONDS_PER_DAY / 2.0) / PI;
    t -= libm::floor(t / SECONDS_PER_DAY) * SECONDS_PER_DAY;

    let latitude = libm::fabs(phi_m / PI);
    let mut amplitude = klobuchar_polynomial(params.alpha, latitude);
    if amplitude < 0.0 {
        amplitude = 0.0;
    }
    let mut period = klobuchar_polynomial(params.beta, latitude);
    if period >= 172_800.0 {
        period = 172_800.0;
    } else if period < 72_000.0 {
        period = 72_000.0;
    }

    let from_peak = t - 50_400.0;
    let vertical_s = if libm::fabs(from_peak) < period / 4.0 {
        5.0e-9 + amplitude * libm::cos(2.0 * PI * from_peak / period)
    } else {
        5.0e-9
    };
    C * vertical_s / libm::sqrt(1.0 - ratio * ratio)
}

/// The carrier delay where RTKLIB's L1 delay overflows. The vertical delay,
/// recovering an overflowing daytime amplitude, and the remaining products
/// and division are exact, and the delay on the carrier is rounded once.
#[cold]
fn recover_carrier_delay(
    l1: &KlobucharComponents,
    alpha: [f64; 4],
    frequency_hz: f64,
) -> Option<f64> {
    let exact = BigRational::from_float;
    let seconds = if let Some(delay) = exact(l1.vertical_s) {
        delay
    } else {
        // Only the daytime amplitude can overflow the vertical delay.
        let amp = exact_klobuchar_polynomial(alpha, l1.phi_m)?;
        exact(5e-9)? + amp.max(BigRational::zero()) * exact(diurnal_factor(l1.x))?
    };
    let metres = exact(C * l1.f)? * seconds;
    let ratio = exact(F_L1_HZ)? / exact(frequency_hz)?;
    (metres * &ratio * ratio).to_f64()
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;
