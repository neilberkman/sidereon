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
//! the L1 delay scaled by `(f_l1 / f)^2`.
//!
//! The published algorithm works in semicircles. The radian latitude,
//! longitude and elevation are divided by `PI`; the azimuth enters `sin`/`cos`
//! in radians. The local time is wrapped into the day with `floor`, the slant
//! factor is `1 + 16 (0.53 - E)^3` with the cube taken by `pow`, and the
//! diurnal term is the truncated Taylor expansion `1 + x^2 (-1/2 + x^2/24)`
//! while the phase magnitude is below 1.57, otherwise the night-time floor. The
//! delay is `(c * F) * (...)`. There is no fused multiply-add.

use core::f64::consts::PI;

/// Speed of light in vacuum (m/s), the IS-GPS-200 defined value.
use crate::constants::{C_M_S as C, SECONDS_PER_DAY};

/// RTKLIB `ionmodel` gives no delay for a receiver more than this far below
/// the ellipsoid, metres.
pub(crate) const KLOBUCHAR_MIN_HEIGHT_M: f64 = -1.0e3;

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
    /// Cosine-term amplitude, floored at zero (seconds).
    pub amp: f64,
    /// Cosine-term period, floored at 72000 (seconds).
    pub per: f64,
    /// Diurnal phase (radians).
    pub x: f64,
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
    let [a0, a1, a2, a3] = alpha;
    let [b0, b1, b2, b3] = beta;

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
    let mut t = 43200.0 * lambda_i + gps_tow_s;
    t -= libm::floor(t / SECONDS_PER_DAY) * SECONDS_PER_DAY;

    // Slant factor.
    let f = 1.0 + 16.0 * libm::pow(0.53 - el_rad / PI, 3.0);

    // Amplitude and period (seconds), Horner, floored.
    let mut amp = a0 + phi_m * (a1 + phi_m * (a2 + phi_m * a3));
    let mut per = b0 + phi_m * (b1 + phi_m * (b2 + phi_m * b3));
    if amp < 0.0 {
        amp = 0.0;
    }
    if per < 72000.0 {
        per = 72000.0;
    }

    // Phase (radians) and the L1 group delay (meters).
    let x = 2.0 * PI * (t - 50400.0) / per;
    let delay_l1_m = C
        * f
        * if libm::fabs(x) < 1.57 {
            5.0e-9 + amp * (1.0 + x * x * (-0.5 + x * x / 24.0))
        } else {
            5.0e-9
        };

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
        delay_l1_m,
    }
}

/// RTKLIB `ionmodel`: the L1 Klobuchar delay in meters, zero for a receiver more
/// than 1 km below the ellipsoid or a satellite at or below the horizon.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rtklib_ionmodel_m(
    lat_rad: f64,
    lon_rad: f64,
    height_m: f64,
    az_rad: f64,
    el_rad: f64,
    gps_tow_s: f64,
    alpha: [f64; 4],
    beta: [f64; 4],
) -> f64 {
    if height_m < KLOBUCHAR_MIN_HEIGHT_M || el_rad <= 0.0 {
        return 0.0;
    }
    klobuchar_l1_components(lat_rad, lon_rad, az_rad, el_rad, gps_tow_s, alpha, beta).delay_l1_m
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;
