//! Galileo NeQuick-G single-frequency ionospheric electron-density and slant
//! TEC model.
//!
//! Implemented directly from:
//! European Commission, *European GNSS (Galileo) Open Service: Ionospheric
//! Correction Algorithm for Galileo Single Frequency Users*, Issue 1.2,
//! September 2016 (Sections 1.2, 2.1–2.5, 3.1–3.3, Annex C, Annex E, Annex F).
//!
//! The model evaluates the three-dimensional NeQuick-G electron density profile
//! driven by the three Galileo broadcast effective ionisation coefficients
//! (`ai0`, `ai1`, `ai2`), integrates the profile along the straight ray between
//! receiver and satellite using the adaptive Gauss–Kronrod G7–K15 quadrature
//! specified in Annex F.2.6.1, and converts slant TEC to dispersive group delay
//! on a carrier frequency via Section 1.2, Equation 1.
//!
//! The results are the exact values of these equations rounded once (module
//! `exact`). This file holds the double arithmetic of
//! [`NequickGArithmetic::Fast`].

mod exact;
mod series;
#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;

use core::f64::consts::PI;

use crate::error::{Error, Result};
use crate::ionex::nequick_g_data::{CCIR_F2, CCIR_FM3, MODIP_GRID};
use crate::ionex::GalileoNequickCoeffs;

/// Degree-to-radian conversion factor `DR = pi / 180` (Galileo Issue 1.2,
/// Section 2.5.2, Table 2, p. 8).
const DEG_TO_RAD: f64 = PI / 180.0;

/// Radian-to-degree conversion factor `RD = 180 / pi` (Galileo Issue 1.2,
/// Section 2.5.2, Table 2, p. 8).
const RAD_TO_DEG: f64 = 180.0 / PI;

/// Solar zenith angle at the day–night transition `chi0` in degrees
/// (Galileo Issue 1.2, Section 2.5.2, Table 2, p. 8; Section 2.5.4.8, Eq. 28, p. 11).
const CHI0_DEG: f64 = 86.232_927_962_116_15;

/// Reference spherical Earth mean radius `RE` in kilometres
/// (Galileo Issue 1.2, Section 2.5.2, Table 2, p. 8).
const RE_KM: f64 = 6371.2;

/// Fixed E-layer peak height `hmE` in kilometres
/// (Galileo Issue 1.2, Section 2.5.5.4, Eq. 78, p. 15).
const HME_KM: f64 = 120.0;

/// Fixed E-layer bottom thickness `BEbot` in kilometres
/// (Galileo Issue 1.2, Section 2.5.5.7, Eq. 89, p. 16).
const BEBOT_KM: f64 = 5.0;

/// Default effective ionisation level `Az` in solar flux units when all three
/// broadcast coefficients are zero (Galileo Issue 1.2, Section 2.5.4.4, Eq. 17,
/// p. 10; Section 3.1, p. 31).
const AZ_DEFAULT_SFU: f64 = 63.7;

/// Minimum and maximum operational bounds for `Az` in solar flux units
/// (Galileo Issue 1.2, Section 3.3, pp. 31–32).
const AZ_MIN_SFU: f64 = 0.0;
const AZ_MAX_SFU: f64 = 400.0;

/// Topside model constants `g` and `r`
/// (Galileo Issue 1.2, Section 2.5.6.2, Eqs. 122–123, p. 20; Annex F.2.10.1, p. 77).
const TOPSIDE_G: f64 = 0.125;
const TOPSIDE_R: f64 = 100.0;

/// Vertical-ray perigee threshold in kilometres
/// (Galileo Issue 1.2, Section 2.5.8, p. 21; Annex F.2.3.1, p. 55).
const VERTICAL_PERIGEE_THRESHOLD_KM: f64 = 0.1;

/// Integration altitude breakpoints in kilometres
/// (Galileo Issue 1.2, Section 2.5.8.2.7, Eqs. 188–189, p. 26; Annex F.2.3.3, pp. 57–58).
const BREAKPOINT_1_KM: f64 = 1000.0;
const BREAKPOINT_2_KM: f64 = 2000.0;

/// Relative quadrature tolerances below and above 1000 km
/// (Galileo Issue 1.2, Section 2.5.8.1.1, p. 21; Section 2.5.8.2.7, p. 27;
/// Annex F.2.3.3, p. 57).
const TOL_BELOW_1000_KM: f64 = 0.001;
const TOL_ABOVE_1000_KM: f64 = 0.01;

/// Recursion-depth safeguard for adaptive Gauss–Kronrod quadrature
/// (configurable `simaxrecurse` in Galileo Issue 1.2, Annex F.2.6.1, p. 66;
/// Annex F.3, Table 44, p. 80).
const MAX_INTEGRATION_DEPTH: u32 = 50;

/// Odd part of `40.3e16 = 403_000_000_000_000_000 = 12_298_583_984_375 * 2^15`
/// for exact single-rounded evaluation of Section 1.2, Equation 1 (p. 2).
const DELAY_COEFF_ODD: u128 = 12_298_583_984_375;
const DELAY_COEFF_POW2: i32 = 15;

/// Gauss–Kronrod K15 weights (Galileo Issue 1.2, Annex F.2.6.1, p. 65).
#[allow(clippy::excessive_precision)]
const GK_WI: [f64; 15] = [
    0.022_935_322_010_529_224_963_732_008_058_970,
    0.063_092_092_629_978_553_290_700_663_189_204,
    0.104_790_010_322_250_183_839_876_322_541_518,
    0.140_653_259_715_525_918_745_189_590_510_238,
    0.169_004_726_639_267_902_826_583_426_598_550,
    0.190_350_578_064_785_409_913_256_402_421_014,
    0.204_432_940_075_298_892_414_161_999_234_649,
    0.209_482_141_084_727_828_012_999_174_891_714,
    0.204_432_940_075_298_892_414_161_999_234_649,
    0.190_350_578_064_785_409_913_256_402_421_014,
    0.169_004_726_639_267_902_826_583_426_598_550,
    0.140_653_259_715_525_918_745_189_590_510_238,
    0.104_790_010_322_250_183_839_876_322_541_518,
    0.063_092_092_629_978_553_290_700_663_189_204,
    0.022_935_322_010_529_224_963_732_008_058_970,
];

/// Gauss–Kronrod G7 embedded weights (Galileo Issue 1.2, Annex F.2.6.1, p. 65).
#[allow(clippy::excessive_precision)]
const GK_WIG: [f64; 7] = [
    0.129_484_966_168_869_693_270_611_432_679_082,
    0.279_705_391_489_276_667_901_467_771_423_780,
    0.381_830_050_505_118_944_950_369_775_488_975,
    0.417_959_183_673_469_387_755_102_040_816_327,
    0.381_830_050_505_118_944_950_369_775_488_975,
    0.279_705_391_489_276_667_901_467_771_423_780,
    0.129_484_966_168_869_693_270_611_432_679_082,
];

/// Gauss–Kronrod K15 abscissae on `[-1, 1]` (Galileo Issue 1.2, Annex F.2.6.1, p. 65).
#[allow(clippy::excessive_precision)]
const GK_XI: [f64; 15] = [
    -0.991_455_371_120_812_639_206_854_697_526_329,
    -0.949_107_912_342_758_524_526_189_684_047_851,
    -0.864_864_423_359_769_072_789_712_788_640_926,
    -0.741_531_185_599_394_439_863_864_773_280_788,
    -0.586_087_235_467_691_130_294_144_838_258_730,
    -0.405_845_151_377_397_166_906_606_412_076_961,
    -0.207_784_955_007_898_467_600_689_403_773_245,
    0.0,
    0.207_784_955_007_898_467_600_689_403_773_245,
    0.405_845_151_377_397_166_906_606_412_076_961,
    0.586_087_235_467_691_130_294_144_838_258_730,
    0.741_531_185_599_394_439_863_864_773_280_788,
    0.864_864_423_359_769_072_789_712_788_640_926,
    0.949_107_912_342_758_524_526_189_684_047_851,
    0.991_455_371_120_812_639_206_854_697_526_329,
];

/// Receiver/satellite ray geometry and epoch for a NeQuick-G evaluation.
///
/// Geodetic longitudes and latitudes are in degrees; heights are in metres above
/// the reference sphere. `month` is `1..=12` and `utc_hours` is the UTC time of
/// day in `[0, 24]`. These match the input parameters of Galileo Issue 1.2,
/// Section 2.3, Table 1 (p. 6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NequickGRayEval {
    /// Month of the year, `1..=12`.
    pub month: u8,
    /// UTC time of day in hours, `[0, 24]`.
    pub utc_hours: f64,
    /// Receiver geodetic longitude, degrees.
    pub station_lon_deg: f64,
    /// Receiver geodetic latitude, degrees.
    pub station_lat_deg: f64,
    /// Receiver height above the reference sphere, metres.
    pub station_height_m: f64,
    /// Satellite geodetic longitude, degrees.
    pub satellite_lon_deg: f64,
    /// Satellite geodetic latitude, degrees.
    pub satellite_lat_deg: f64,
    /// Satellite height above the reference sphere, metres.
    pub satellite_height_m: f64,
}

/// The arithmetic that evaluates NeQuick-G.
///
/// Both choices follow the same equations and the same integration rule.
/// [`nequick_g_stec_tecu_with_arithmetic`] and [`nequick_g_delay_m_with_arithmetic`]
/// take the choice; the functions without it are exact. The positioning solves take it
/// from their ephemeris source ([`EphemerisSource::nequick_g_arithmetic`]), which
/// [`NequickGArithmeticSource`] sets, and the RINEX solves also from their options
/// ([`GalileoIonosphereModel::NequickGFast`]).
///
/// [`EphemerisSource::nequick_g_arithmetic`]: crate::spp::EphemerisSource::nequick_g_arithmetic
/// [`NequickGArithmeticSource`]: crate::spp::NequickGArithmeticSource
/// [`GalileoIonosphereModel::NequickGFast`]: crate::spp::GalileoIonosphereModel::NequickGFast
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum NequickGArithmetic {
    /// The exact value of the published equations for the given doubles, rounded
    /// once to the nearest double. For most rays it takes 1 to 2 times as long as
    /// [`Self::Fast`], in the median about 1.2 to 1.4 times. That was measured for random
    /// rays from the ground, from inside the ionosphere and from low orbits, to
    /// navigation satellites and to low orbits. It is not a bound, and other processors
    /// give other ratios. On `wasm32`, in a module that is optimized for size, the medians
    /// were 1.8 for slant rays from the ground, 2.4 from low orbits and 4.5 for vertical
    /// rays.
    ///
    /// With both, the time is that of the points at which the integration rule evaluates
    /// the density: 45 for many rays that stay above the F2 peak, about 200 for rays
    /// through the layers, and up to 1,700 where it splits panels often.
    ///
    /// Where the first, shorter arithmetic does not decide the rounding or a branch, the
    /// ray is evaluated again in double-double arithmetic. That happened for 2 of 1,000
    /// random results, which mostly took 5 to 10 times as long as with [`Self::Fast`]. For
    /// fewer than one in 10,000 more digits are necessary, which can take several hundred
    /// times as long. It always happens for a delay near or beyond the limits of the
    /// doubles, as for a frequency of `1e-160` or `1e200` Hz, and for a ray of up to about
    /// a meter, whose ends cancel to few digits. Of the rays up to some ten meters long it
    /// happens for many. A short ray then takes some milliseconds, and mostly 5 to 25 on
    /// `wasm32`. A ray with an exact tie, as with a point of the integration at a pole,
    /// can take thousands of times as long, up to about a second.
    #[default]
    Exact,
    /// Double arithmetic throughout. The times are compared at [`Self::Exact`].
    ///
    /// The errors below are the largest ones found for each kind of ray. They show the
    /// order of magnitude and are not bounds.
    ///
    /// | Ray | Relative | TECU |
    /// |---|---|---|
    /// | random, from the ground to navigation satellites, ordinary activity | `2e-12` | `3e-11` |
    /// | with a point just above a row of the MODIP grid | `4e-7` | `4e-6` |
    /// | with an `Az` that cancels to nearly 0 | `1e-7` to `1e-4` | `3e-7` to `5e-5` |
    /// | touching a height of 1000 km or 2000 km | `3e-10` | `5e-7` |
    /// | next to the acceptance limit of a panel | `7e-3` | 0.52 |
    ///
    /// The first row is for a million rays, of which none met one of the other cases:
    ///
    /// - `5e-6` degrees above a row of the MODIP grid, up to rounding, the cell of the
    ///   interpolation changes, and rounding can choose the other one.
    /// - Where the terms of the polynomial for `Az` cancel, the rounding error of `Az` is
    ///   large in proportion. The larger errors are for a quadratic coefficient of `1e4`.
    /// - Where the two sums of a panel differ by almost exactly the tolerance, with a
    ///   margin of about `1e-13` or less, rounding can accept a panel that the exact
    ///   values split, or the reverse. The error is then that of the integration.
    ///
    /// A ray that touches the reference sphere can be refused, or accepted where the exact
    /// ray is obstructed.
    Fast,
}

/// Slant total electron content along the ray, in TECU (`1e16` electrons/m^2).
///
/// Evaluates the Galileo NeQuick-G model defined in European Commission,
/// *European GNSS (Galileo) Open Service: Ionospheric Correction Algorithm for
/// Galileo Single Frequency Users*, Issue 1.2 (September 2016):
///
/// - Computes modified dip latitude `MODIP` at the receiver from the Annex C
///   grid (`modipNeQG_wrapped.txt`) via third-order interpolation (Section
///   2.5.4.2, Eq. 5, p. 9; Section 2.5.4.3, Eqs. 6–16, p. 9; Section 2.5.7.1,
///   Eqs. 129–138, p. 20).
/// - Forms the effective ionisation level `Az` (Section 2.5.4.4, Eqs. 17–18,
///   p. 10; Sections 3.1 and 3.3, pp. 31–32) and sunspot index `AzR`
///   (Section 2.5.4.5, Eq. 19, p. 10), held fixed along the ray.
/// - Interpolates the Annex C monthly CCIR coefficients (`ccir11.txt`–`ccir22.txt`)
///   and evaluates the Fourier time series (Section 2.5.5.3, Eqs. 40–51, pp. 12–13).
/// - Integrates the bottomside and topside electron density profile along the
///   straight ray between receiver and satellite using adaptive Gauss–Kronrod
///   G7–K15 quadrature split at 1000 km and 2000 km altitude (Section 2.5.8,
///   pp. 21–28; Annex F.2.3.3, pp. 56–58; Annex F.2.6.1, pp. 64–66).
///
/// # Exactness
///
/// The result is the exact value of these equations for the given doubles, rounded
/// once to the nearest double, ties to even. Decimals printed in the specification,
/// those of its tables included, are exact decimals, and pi is pi. The integral is the
/// sum over the panels that the rule of Annex F.2.6.1 accepts, not the limit of finer
/// panels, and each branch and each accepted panel is decided on exact values.
/// [`nequick_g_stec_tecu_with_arithmetic`] offers a faster evaluation.
///
/// # Definitions
///
/// The equations leave some points open. Here
///
/// - longitudes are reduced modulo 360 degrees, and at a pole the longitude has no
///   effect;
/// - a ray is vertical, and is integrated along the vertical through the receiver, if
///   the line through both ends passes the center within 0.1 km (Section 2.5.8);
/// - other rays are integrated along the whole chord in positive path length, split at
///   the point closest to the center and at the heights 1000 km and 2000 km, so a
///   descending ray and a ray with two legs have the TEC of their path;
/// - a panel has the tolerance 0.001 below 1000 km and 0.01 above. It is accepted if the
///   K15 and G7 sums differ by at most the tolerance times the K15 sum, or by at most the
///   tolerance in `km m^-3`, and in any case after 50 splits;
/// - a receiver below the reference sphere starts on the sphere;
/// - the profile below the F2 peak includes the peak (Section 2.5.6), and its forms on
///   both sides of 100 km, 120 km and the F1 peak agree at these heights;
/// - the row of the MODIP grid is limited to the rows that have the four neighbors of
///   the interpolation, 1 to 36. Within `5e-6` degrees of the south pole the index of
///   Annex F.2.4.1 is 0, whose lower neighbor is outside of the table;
/// - three zero coefficients give `Az = 63.7` (Section 3.1), and other values of `Az` are
///   limited to 0 to 400 (Section 3.3);
/// - a path of length zero has the TEC +0.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for non-finite inputs, an out-of-range
/// month, UTC hour, or latitude, a non-positive endpoint radius, a satellite
/// below the reference sphere, or an Earth-obstructed ray. The equations for the F2 peak
/// (Section 2.5.5.6) have no real solution where `M(3000)F2` is below 0.88, which occurs
/// near the highest activity, and a ray through such a point returns this error too.
///
/// The error "beyond the range of the exact arithmetic" would state that no precision
/// gives a result. No accepted input is known to cause it.
pub fn nequick_g_stec_tecu(coeffs: &GalileoNequickCoeffs, ray: &NequickGRayEval) -> Result<f64> {
    nequick_g_stec_tecu_with_arithmetic(coeffs, ray, NequickGArithmetic::Exact)
}

/// [`nequick_g_stec_tecu`] with a choice of the arithmetic.
pub fn nequick_g_stec_tecu_with_arithmetic(
    coeffs: &GalileoNequickCoeffs,
    ray: &NequickGRayEval,
    arithmetic: NequickGArithmetic,
) -> Result<f64> {
    match arithmetic {
        NequickGArithmetic::Exact => exact_value(coeffs, ray, exact::Quantity::SlantTec),
        NequickGArithmetic::Fast => fast_stec_tecu(coeffs, ray),
    }
}

/// The exact value rounded once.
fn exact_value(
    coeffs: &GalileoNequickCoeffs,
    ray: &NequickGRayEval,
    quantity: exact::Quantity,
) -> Result<f64> {
    validate_inputs(coeffs, ray)?;
    // RE is 6371200 m, so these compare the exact radii with zero.
    if ray.station_height_m <= -6_371_200.0 {
        return Err(invalid("station_height_m", "gives non-positive radius"));
    }
    if ray.satellite_height_m <= -6_371_200.0 {
        return Err(invalid("satellite_height_m", "gives non-positive radius"));
    }
    if ray.satellite_height_m < 0.0 {
        return Err(invalid(
            "satellite_height_m",
            "lies below the reference sphere",
        ));
    }
    exact::evaluate(coeffs, ray, quantity).map_err(|refusal| match refusal {
        exact::Refusal::Obstructed => invalid("ray", "obstructed by reference sphere"),
        exact::Refusal::Descending => invalid("ray", "descending from below reference sphere"),
        exact::Refusal::Profile => invalid("profile", "non-finite ionospheric parameters"),
        exact::Refusal::Undecided => invalid("ray", "beyond the range of the exact arithmetic"),
    })
}

/// [`nequick_g_stec_tecu`] in double arithmetic.
fn fast_stec_tecu(coeffs: &GalileoNequickCoeffs, ray: &NequickGRayEval) -> Result<f64> {
    validate_inputs(coeffs, ray)?;

    let h1_km = ray.station_height_m * 1.0e-3;
    let h2_km = ray.satellite_height_m * 1.0e-3;
    let r1_km = RE_KM + h1_km;
    let r2_km = RE_KM + h2_km;

    if !r1_km.is_finite() || r1_km <= 0.0 {
        return Err(invalid("station_height_m", "gives non-positive radius"));
    }
    if !r2_km.is_finite() || r2_km <= 0.0 {
        return Err(invalid("satellite_height_m", "gives non-positive radius"));
    }
    if h2_km < 0.0 {
        return Err(invalid(
            "satellite_height_m",
            "lies below the reference sphere",
        ));
    }

    // Normalize longitudes once modulo 360 into [-180, 180) so 360-degree-equivalent
    // endpoints agree bit for bit and large exact multiples of 360 lose no precision.
    let station_lon_deg = normalize_lon_deg(ray.station_lon_deg);
    let satellite_lon_deg = normalize_lon_deg(ray.satellite_lon_deg);

    // Effective ionisation level Az and sunspot index AzR at receiver MODIP
    // (Section 2.5.4.4, Eqs. 17–18, p. 10; Section 2.5.4.5, Eq. 19, p. 10).
    let modip_rx = compute_modip(ray.station_lat_deg, station_lon_deg);
    let az = effective_ionisation_level(coeffs, modip_rx);
    let azr = effective_sunspot_number(az);

    // Precompute month/UT/AzR Fourier series and solar declination once per ray
    // (Section 2.5.4.6, Eqs. 20–25, p. 10; Section 2.5.5.3, Eqs. 43–51, p. 13).
    let (cf2, cm3) = compute_fourier_series(ray.month, ray.utc_hours, azr);
    let (sin_delta, cos_delta) = solar_declination(ray.month, ray.utc_hours);

    let ctx = RayContext {
        month: ray.month,
        utc_hours: ray.utc_hours,
        az,
        azr,
        cf2,
        cm3,
        sin_delta,
        cos_delta,
    };

    let geom = build_ray_geometry(
        ray.station_lat_deg,
        station_lon_deg,
        h1_km,
        r1_km,
        ray.satellite_lat_deg,
        satellite_lon_deg,
        h2_km,
        r2_km,
    )?;

    let integral_km_m3 = match geom {
        RayGeometry::ZeroLength => 0.0,
        RayGeometry::Vertical { h_start, h_end } => {
            integrate_vertical(&ctx, ray.station_lat_deg, station_lon_deg, h_start, h_end)?
        }
        RayGeometry::Slant(slant) => integrate_slant(&ctx, &slant)?,
    };

    // Convert electrons * km / m^3 to TECU (1e16 electrons / m^2):
    // 1 km = 1e3 m (Annex F.2.3.1, p. 56), so multiply by 1e3 / 1e16 = 1e-13
    // (Section 2.5.8.1.1, Eq. 151, p. 22; Section 2.5.8.2.8, Eq. 202, p. 28).
    let stec_tecu = integral_km_m3 * 1.0e-13;
    if !stec_tecu.is_finite() {
        return Err(invalid("nequick_g_stec_tecu", "not finite"));
    }
    Ok(stec_tecu)
}

/// NeQuick-G slant ionospheric group delay in metres on `frequency_hz`.
///
/// Converts the slant TEC from [`nequick_g_stec_tecu`] to metres using the
/// dispersive relation `d_Igr = 40.3e16 * STEC / f^2` (Galileo Issue 1.2,
/// Section 1.2, Equation 1, p. 2). The delay is formed from the exact slant TEC, not
/// from the rounded one, and rounded once to the nearest double. A small delay may
/// underflow to zero, and a delay beyond the doubles returns [`Error::InvalidInput`].
pub fn nequick_g_delay_m(
    coeffs: &GalileoNequickCoeffs,
    ray: &NequickGRayEval,
    frequency_hz: f64,
) -> Result<f64> {
    nequick_g_delay_m_with_arithmetic(coeffs, ray, frequency_hz, NequickGArithmetic::Exact)
}

/// [`nequick_g_delay_m`] with a choice of the arithmetic.
pub fn nequick_g_delay_m_with_arithmetic(
    coeffs: &GalileoNequickCoeffs,
    ray: &NequickGRayEval,
    frequency_hz: f64,
    arithmetic: NequickGArithmetic,
) -> Result<f64> {
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
        return Err(invalid("frequency_hz", "must be finite and positive"));
    }
    match arithmetic {
        NequickGArithmetic::Exact => {
            let delay_m = exact_value(coeffs, ray, exact::Quantity::Delay { frequency_hz })?;
            if delay_m.is_infinite() {
                return Err(invalid("nequick_g_delay_m", "overflows binary64"));
            }
            Ok(delay_m)
        }
        NequickGArithmetic::Fast => dispersive_delay_m(fast_stec_tecu(coeffs, ray)?, frequency_hz),
    }
}

fn invalid(field: &'static str, reason: &'static str) -> Error {
    Error::InvalidInput(format!("{field} {reason}"))
}

/// Validate input ranges per Galileo Issue 1.2, Section 2.3 Table 1 (p. 6) and
/// Annex F.2.3.2 (p. 56).
fn validate_inputs(coeffs: &GalileoNequickCoeffs, ray: &NequickGRayEval) -> Result<()> {
    if !coeffs.ai0.is_finite() {
        return Err(invalid("ai0", "not finite"));
    }
    if !coeffs.ai1.is_finite() {
        return Err(invalid("ai1", "not finite"));
    }
    if !coeffs.ai2.is_finite() {
        return Err(invalid("ai2", "not finite"));
    }
    if !(1..=12).contains(&ray.month) {
        return Err(invalid("month", "out of range 1..=12"));
    }
    if !ray.utc_hours.is_finite() || !(0.0..=24.0).contains(&ray.utc_hours) {
        return Err(invalid("utc_hours", "out of range 0..=24"));
    }
    if !ray.station_lat_deg.is_finite() || !(-90.0..=90.0).contains(&ray.station_lat_deg) {
        return Err(invalid("station_lat_deg", "out of range -90..=90"));
    }
    if !ray.satellite_lat_deg.is_finite() || !(-90.0..=90.0).contains(&ray.satellite_lat_deg) {
        return Err(invalid("satellite_lat_deg", "out of range -90..=90"));
    }
    if !ray.station_lon_deg.is_finite() {
        return Err(invalid("station_lon_deg", "not finite"));
    }
    if !ray.satellite_lon_deg.is_finite() {
        return Err(invalid("satellite_lon_deg", "not finite"));
    }
    if !ray.station_height_m.is_finite() {
        return Err(invalid("station_height_m", "not finite"));
    }
    if !ray.satellite_height_m.is_finite() {
        return Err(invalid("satellite_height_m", "not finite"));
    }
    Ok(())
}

/// Ray-invariant precomputed ionosphere state for a single epoch and receiver `Az`.
struct RayContext {
    month: u8,
    utc_hours: f64,
    az: f64,
    azr: f64,
    cf2: [f64; 76],
    cm3: [f64; 49],
    sin_delta: f64,
    cos_delta: f64,
}

/// Precomputed vertical profile parameters at a single `(lat, lon)` location
/// (Galileo Issue 1.2, Section 2.5.5, pp. 11–18; Annex F.2.9.1, pp. 69–72).
struct ProfileParams {
    a1: f64,
    a2: f64,
    a3: f64,
    hm_f2: f64,
    hm_f1: f64,
    b2_bot: f64,
    b1_top: f64,
    b1_bot: f64,
    be_top: f64,
    nm_f2: f64,
    h0: f64,
}

/// Reduce any finite longitude in degrees modulo 360 into `[-180.0, 180.0)`.
///
/// Reduces via `libm::fmod` before shifting so large exact multiples of `360.0`
/// map to `0.0` without rounding loss, and `±180.0` both map to `-180.0`.
#[inline]
fn normalize_lon_deg(lon_deg: f64) -> f64 {
    let mut w = libm::fmod(lon_deg, 360.0);
    if w >= 180.0 {
        w -= 360.0;
    } else if w < -180.0 {
        w += 360.0;
        if w >= 180.0 {
            w = -180.0;
        }
    }
    if w == 0.0 {
        0.0
    } else {
        w
    }
}

/// Sine and cosine of an angle in degrees, reducing to `[-45, 45]` in degrees
/// so multiples of 90 degrees are exact and near-antipodal angles lose no
/// precision to `90 * pi / 180` rounding.
#[inline]
fn sin_cos_deg(deg: f64) -> (f64, f64) {
    let w = normalize_lon_deg(deg);
    if (-45.0..=45.0).contains(&w) {
        let rad = w * DEG_TO_RAD;
        (libm::sin(rad), libm::cos(rad))
    } else if (45.0..=135.0).contains(&w) {
        let rad = (90.0 - w) * DEG_TO_RAD;
        (libm::cos(rad), libm::sin(rad))
    } else if (-135.0..=-45.0).contains(&w) {
        let rad = (90.0 + w) * DEG_TO_RAD;
        (-libm::cos(rad), libm::sin(rad))
    } else if w > 135.0 {
        let rad = (180.0 - w) * DEG_TO_RAD;
        (libm::sin(rad), -libm::cos(rad))
    } else {
        let rad = (-180.0 - w) * DEG_TO_RAD;
        (libm::sin(rad), -libm::cos(rad))
    }
}

/// Clipped exponential `NeqClipExp` (Galileo Issue 1.2, Annex F.2.12.2,
/// Table 42, pp. 79–80).
#[inline]
fn clip_exp(power: f64) -> f64 {
    if power > 80.0 {
        5.5406e34
    } else if power < -80.0 {
        1.8049e-35
    } else {
        libm::exp(power)
    }
}

/// Smooth transition join `NeqJoin` (Galileo Issue 1.2, Annex F.2.12.1, p. 79).
#[inline]
fn join(f1: f64, f2: f64, alpha: f64, x: f64) -> f64 {
    let ee = clip_exp(alpha * x);
    (f1 * ee + f2) / (ee + 1.0)
}

/// Epstein basis function `Epst(X, Y, Z, W)` (Galileo Issue 1.2, Section 2.5.1,
/// Eq. 3, p. 7; Annex F.2.9.6, p. 76).
#[inline]
fn epstein(amplitude: f64, peak_height: f64, thickness: f64, height: f64) -> f64 {
    let ee = clip_exp((height - peak_height) / thickness);
    let denom = 1.0 + ee;
    amplitude * ee / (denom * denom)
}

/// Third-order Lagrange interpolation `zx(z1, z2, z3, z4, x)` on nodes
/// `(-1, 0, 1, 2)` for `x in [0, 1]` (Galileo Issue 1.2, Section 2.5.7.1,
/// Eqs. 129–138, p. 20; Annex F.2.4.2, pp. 59–60).
#[inline]
fn interpolate_cubic(z1: f64, z2: f64, z3: f64, z4: f64, x: f64) -> f64 {
    if (2.0 * x).abs() < 1.0e-10 {
        return z2;
    }
    let delta = 2.0 * x - 1.0;
    let g1 = z3 + z2;
    let g2 = z3 - z2;
    let g3 = z4 + z1;
    let g4 = (z4 - z1) / 3.0;
    let a0 = 9.0 * g1 - g3;
    let a1 = 9.0 * g2 - g4;
    let a2 = g3 - g1;
    let a3 = g4 - g2;
    (((a3 * delta + a2) * delta + a1) * delta + a0) / 16.0
}

/// Modified dip latitude `MODIP` in degrees at `(lat_deg, lon_deg)` using the
/// pre-wrapped Annex C grid `MODIP_GRID` (Galileo Issue 1.2, Section 2.5.4.2,
/// Eq. 5, p. 9; Section 2.5.4.3, Eqs. 6–16, p. 9; Annex F.2.4.1, pp. 58–59).
pub(crate) fn compute_modip(lat_deg: f64, lon_deg: f64) -> f64 {
    if lat_deg <= -90.0 {
        return -90.0;
    }
    if lat_deg >= 90.0 {
        return 90.0;
    }

    // Reduce longitude modulo 360 first so adding 180 deg never loses precision
    // for large finite longitudes.
    let lon_shifted = normalize_lon_deg(lon_deg) + 180.0;
    let mut lng1 = lon_shifted / 10.0;
    if lng1 >= 36.0 {
        lng1 = 0.0;
    }
    let j0 = libm::floor(lng1) as usize;
    let dj = lng1 - (j0 as f64);

    // Latitude grid index per Annex F.2.4.1 (p. 59), clamped to [1, 36] so
    // rows i0-1..=i0+2 remain in 0..=38 even within 1e-6 of -90 deg.
    let lat1 = (lat_deg + 90.0) / 5.0 + 1.0;
    let i0 = (libm::floor(lat1 - 1.0e-6) as isize).clamp(1, 36) as usize;
    let di = lat1 - (i0 as f64);

    let mut z = [0.0; 4];
    for k in 0..4 {
        let col = j0 + k;
        z[k] = interpolate_cubic(
            MODIP_GRID[i0 - 1][col],
            MODIP_GRID[i0][col],
            MODIP_GRID[i0 + 1][col],
            MODIP_GRID[i0 + 2][col],
            di,
        );
    }
    interpolate_cubic(z[0], z[1], z[2], z[3], dj)
}

/// Effective ionisation level `Az` in `[0, 400]` sfu
/// (Galileo Issue 1.2, Section 2.5.4.4, Eqs. 17–18, p. 10; Sections 3.1 and
/// 3.3, pp. 31–32).
///
/// Evaluates `ai0 + ai1 * modip + ai2 * modip^2` in exact dyadic arithmetic
/// with a single final rounding to binary64 before clamping to `[0, 400]`,
/// preventing both intermediate overflow and subnormal underflow across the
/// full binary64 range.
pub(crate) fn effective_ionisation_level(coeffs: &GalileoNequickCoeffs, modip_deg: f64) -> f64 {
    if coeffs.ai0 == 0.0 && coeffs.ai1 == 0.0 && coeffs.ai2 == 0.0 {
        return AZ_DEFAULT_SFU;
    }
    let az = crate::astro::math::dyadic::evaluate_quadratic(
        modip_deg, coeffs.ai0, coeffs.ai1, coeffs.ai2,
    )
    .unwrap_or(0.0);
    let clamped = az.clamp(AZ_MIN_SFU, AZ_MAX_SFU);
    if clamped == 0.0 {
        0.0
    } else {
        clamped
    }
}

/// Effective sunspot number `AzR` from `Az`
/// (Galileo Issue 1.2, Section 2.5.4.5, Eq. 19, p. 10).
#[inline]
fn effective_sunspot_number(az: f64) -> f64 {
    libm::sqrt(167_273.0 + (az - 63.7) * 1_123.6) - 408.99
}

/// Sine and cosine of solar declination for `(month, utc_hours)`
/// (Galileo Issue 1.2, Section 2.5.4.6, Eqs. 20–25, p. 10).
fn solar_declination(month: u8, utc_hours: f64) -> (f64, f64) {
    let dy = 30.5 * f64::from(month) - 15.0; // Eq. 20
    let t = dy + (18.0 - utc_hours) / 24.0; // Eq. 21
    let am = (0.9856 * t - 3.289) * DEG_TO_RAD; // Eq. 22
    let al = am + (1.916 * libm::sin(am) + 0.020 * libm::sin(2.0 * am) + 282.634) * DEG_TO_RAD; // Eq. 23
    let sin_delta = 0.39782 * libm::sin(al); // Eq. 24
    let cos_delta = libm::sqrt((1.0 - sin_delta * sin_delta).max(0.0)); // Eq. 25
    (sin_delta, cos_delta)
}

/// Interpolate the monthly CCIR tables in `AzR` and compute the Fourier time
/// series vectors `CF2` (76 elements) and `Cm3` (49 elements)
/// (Galileo Issue 1.2, Section 2.5.5.3.2–2.5.5.3.3, Eqs. 43–51, p. 13).
fn compute_fourier_series(month: u8, utc_hours: f64, azr: f64) -> ([f64; 76], [f64; 49]) {
    let m_idx = usize::from(month - 1);
    let f2 = &CCIR_F2[m_idx];
    let fm3 = &CCIR_FM3[m_idx];

    let rr2 = azr / 100.0;
    let rr1 = 1.0 - rr2;

    // Eq. 49: T = (15 * UT - 180) * DR
    let t = (15.0 * utc_hours - 180.0) * DEG_TO_RAD;
    let mut sin_h = [0.0; 6];
    let mut cos_h = [0.0; 6];
    for k in 0..6 {
        let angle = ((k + 1) as f64) * t;
        sin_h[k] = libm::sin(angle);
        cos_h[k] = libm::cos(angle);
    }

    // Eqs. 44 and 50: foF2 Fourier coefficients
    let mut cf2 = [0.0; 76];
    for i in 0..76 {
        let mut acc = f2[0][i][0] * rr1 + f2[1][i][0] * rr2;
        for k in 0..6 {
            let a_sin = f2[0][i][2 * k + 1] * rr1 + f2[1][i][2 * k + 1] * rr2;
            let a_cos = f2[0][i][2 * k + 2] * rr1 + f2[1][i][2 * k + 2] * rr2;
            acc += a_sin * sin_h[k] + a_cos * cos_h[k];
        }
        cf2[i] = acc;
    }

    // Eqs. 46 and 51: M(3000)F2 Fourier coefficients
    let mut cm3 = [0.0; 49];
    for i in 0..49 {
        let mut acc = fm3[0][i][0] * rr1 + fm3[1][i][0] * rr2;
        for k in 0..4 {
            let a_sin = fm3[0][i][2 * k + 1] * rr1 + fm3[1][i][2 * k + 1] * rr2;
            let a_cos = fm3[0][i][2 * k + 2] * rr1 + fm3[1][i][2 * k + 2] * rr2;
            acc += a_sin * sin_h[k] + a_cos * cos_h[k];
        }
        cm3[i] = acc;
    }

    (cf2, cm3)
}

/// Evaluate `foF2` [MHz] and `M(3000)F2` via spherical Legendre expansion
/// (Galileo Issue 1.2, Section 2.5.5.3.4, Eqs. 52–76, pp. 14–15; Annex F.2.9.3,
/// pp. 73–74).
fn legendre_f2(
    modip_deg: f64,
    lat_deg: f64,
    lon_deg: f64,
    cf2: &[f64; 76],
    cm3: &[f64; 49],
) -> (f64, f64) {
    // Eqs. 56–57 and Annex F.2.9.3 Note 1: m_k = sin^(k-1)(mu * DR), zeroed below 1e-30.
    let sin_m = libm::sin(modip_deg * DEG_TO_RAD);
    let mut m = [0.0; 12];
    m[0] = 1.0;
    for k in 1..12 {
        let v = m[k - 1] * sin_m;
        m[k] = if v.abs() <= 1.0e-30 { 0.0 } else { v };
    }

    // Eqs. 58–60: cos^(n-1)(phi * DR), sin((n-1) * lambda * DR), cos((n-1) * lambda * DR).
    let cos_lat = libm::cos(lat_deg * DEG_TO_RAD);
    let lon_rad = lon_deg * DEG_TO_RAD;
    let mut p = [0.0; 8];
    let mut s_lon = [0.0; 8];
    let mut c_lon = [0.0; 8];
    let mut cos_pow = 1.0;
    for n in 0..8 {
        cos_pow *= cos_lat;
        p[n] = cos_pow;
        let angle = ((n + 1) as f64) * lon_rad;
        s_lon[n] = libm::sin(angle);
        c_lon[n] = libm::cos(angle);
    }

    // Eqs. 61–68: foF2 expansion with Q = (12, 12, 9, 5, 2, 1, 1, 1, 1).
    const Q: [usize; 9] = [12, 12, 9, 5, 2, 1, 1, 1, 1];
    let mut fo_f2 = 0.0;
    for k in 0..Q[0] {
        fo_f2 += cf2[k] * m[k];
    }
    let mut idx = Q[0];
    for n in 1..9 {
        let mut term = 0.0;
        for k in 0..Q[n] {
            term += (cf2[idx] * c_lon[n - 1] + cf2[idx + 1] * s_lon[n - 1]) * m[k];
            idx += 2;
        }
        fo_f2 += term * p[n - 1];
    }

    // Eqs. 69–76: M(3000)F2 expansion with R = (7, 8, 6, 3, 2, 1, 1).
    const R: [usize; 7] = [7, 8, 6, 3, 2, 1, 1];
    let mut m3000 = 0.0;
    for k in 0..R[0] {
        m3000 += cm3[k] * m[k];
    }
    let mut idx = R[0];
    for n in 1..7 {
        let mut term = 0.0;
        for k in 0..R[n] {
            term += (cm3[idx] * c_lon[n - 1] + cm3[idx + 1] * s_lon[n - 1]) * m[k];
            idx += 2;
        }
        m3000 += term * p[n - 1];
    }

    (fo_f2, m3000)
}

/// Compute all ionospheric layer profile parameters at `(lat_deg, lon_deg)`
/// (Galileo Issue 1.2, Sections 2.5.4–2.5.5, pp. 8–18; Annex F.2.9.1, pp. 69–72).
fn compute_profile_params(ctx: &RayContext, lat_deg: f64, lon_deg: f64) -> Result<ProfileParams> {
    let lon_deg = normalize_lon_deg(lon_deg);
    let modip = compute_modip(lat_deg, lon_deg);
    let (fo_f2, m3000) = legendre_f2(modip, lat_deg, lon_deg, &ctx.cf2, &ctx.cm3);

    // Local time wrapped into [0, 24) (Section 2.5.4.1, Eq. 4, p. 9;
    // Annex F.2.9.1, p. 70).
    let mut lt = ctx.utc_hours + lon_deg / 15.0;
    if lt < 0.0 {
        lt += 24.0;
    } else if lt >= 24.0 {
        lt -= 24.0;
    }

    // Solar zenith angle chi and effective chi_eff
    // (Section 2.5.4.7, Eqs. 26–27, p. 11; Section 2.5.4.8, Eqs. 28–29, p. 11).
    let lat_rad = lat_deg * DEG_TO_RAD;
    let cos_chi = libm::sin(lat_rad) * ctx.sin_delta
        + libm::cos(lat_rad) * ctx.cos_delta * libm::cos((PI / 12.0) * (12.0 - lt));
    let sin_chi = libm::sqrt((1.0 - cos_chi * cos_chi).max(0.0));
    let chi = RAD_TO_DEG * libm::atan2(sin_chi, cos_chi);
    let chi_eff = join(
        90.0 - 0.24 * clip_exp(20.0 - 0.2 * chi),
        chi,
        12.0,
        chi - CHI0_DEG,
    );

    // E-layer critical frequency foE and peak density NmE
    // (Section 2.5.5.1, Eqs. 30–36, pp. 11–12; Annex F.2.9.1, p. 71).
    let seas = match ctx.month {
        1 | 2 | 11 | 12 => -1.0,
        3 | 4 | 9 | 10 => 0.0,
        _ => 1.0,
    };
    let ee = clip_exp(0.3 * lat_deg);
    let seasp = seas * (ee - 1.0) / (ee + 1.0);
    let sfac = (1.112 - 0.019 * seasp) * libm::sqrt(libm::sqrt(ctx.az));
    let fa = sfac * clip_exp(libm::log(libm::cos(chi_eff * DEG_TO_RAD)) * 0.3);
    let fo_e = libm::sqrt(fa * fa + 0.49);

    // F1-layer critical frequency foF1 with smooth transitions
    // (Section 2.5.5.2, Eq. 37, p. 12; Annex F.2.9.1, p. 71).
    let mut fo_f1 = join(1.4 * fo_e, 0.0, 1000.0, fo_e - 2.0);
    fo_f1 = join(0.0, fo_f1, 1000.0, fo_e - fo_f1);
    fo_f1 = join(fo_f1, 0.85 * fo_f1, 60.0, 0.85 * fo_f2 - fo_f1);
    if fo_f1 < 1.0e-6 {
        fo_f1 = 0.0;
    }

    // Peak densities in 10^11 m^-3 (Eqs. 36, 39, p. 12; Eq. 77, p. 15;
    // Annex F.2.9.4, p. 74).
    let nm_e = 0.124 * fo_e * fo_e;
    let nm_f1 = 0.124 * fo_f1 * fo_f1;
    let nm_f2 = 0.124 * fo_f2 * fo_f2;

    // F2 peak height hmF2 (Section 2.5.5.6, Eqs. 80–84, p. 16; Annex F.2.9.5, p. 75).
    let dm = if fo_e < 1.0e-30 {
        -0.012
    } else {
        let ratio = fo_f2 / fo_e;
        let rho = join(ratio, 1.75, 20.0, ratio - 1.75);
        0.253 / (rho - 1.215) - 0.012
    };
    let m2 = m3000 * m3000;
    let mf = m3000 * libm::sqrt((0.0196 * m2 + 1.0) / (1.2967 * m2 - 1.0));
    let hm_f2 = 1490.0 * mf / (m3000 + dm) - 176.0;

    // F1 peak height hmF1 (Section 2.5.5.5, Eq. 79, p. 15).
    let hm_f1 = 0.5 * (hm_f2 + HME_KM);

    // Bottomside thickness parameters (Section 2.5.5.7, Eqs. 85–89, p. 16).
    let ndhmx =
        0.01 * libm::exp(-3.467 + 0.857 * libm::log(fo_f2 * fo_f2) + 2.02 * libm::log(m3000));
    let b2_bot = 0.385 * nm_f2 / ndhmx;
    let b1_top = 0.3 * (hm_f2 - hm_f1);
    let b1_bot = 0.5 * (hm_f1 - HME_KM);
    let be_top = b1_bot.max(7.0);

    // Epstein layer amplitudes A1, A2, A3
    // (Sections 2.5.5.8–2.5.5.9, Eqs. 90–98, pp. 16–17; Annex F.2.9.1, p. 72).
    let a1 = 4.0 * nm_f2;
    let (a2, mut a3_a) = if fo_f1 < 0.5 {
        (0.0, 4.0 * (nm_e - epstein(a1, hm_f2, b2_bot, HME_KM)))
    } else {
        let mut a2_a = 0.0;
        let mut a3_cur = 4.0 * nm_e;
        for _ in 0..5 {
            let raw_a2 = 4.0
                * (nm_f1
                    - epstein(a1, hm_f2, b2_bot, hm_f1)
                    - epstein(a3_cur, HME_KM, be_top, hm_f1));
            a2_a = join(raw_a2, 0.8 * nm_f1, 1.0, raw_a2 - 0.8 * nm_f1);
            a3_cur = 4.0
                * (nm_e
                    - epstein(a2_a, hm_f1, b1_bot, HME_KM)
                    - epstein(a1, hm_f2, b2_bot, HME_KM));
        }
        (a2_a, a3_cur)
    };
    a3_a = join(a3_a, 0.05, 60.0, a3_a - 0.005);

    // Topside shape parameter k (Section 2.5.5.10, Eqs. 99–102, p. 17).
    let ka = if (4..=9).contains(&ctx.month) {
        6.705 - 0.014 * ctx.azr - 0.008 * hm_f2
    } else {
        let ratio = hm_f2 / b2_bot;
        -7.77 + 0.097 * ratio * ratio + 0.153 * nm_f2
    };
    let kb = join(ka, 2.0, 1.0, ka - 2.0);
    let k = join(8.0, kb, 1.0, kb - 8.0);

    // Topside thickness parameter H0 (Section 2.5.5.11, Eqs. 103–106, p. 18).
    let ha = k * b2_bot;
    let x = (ha - 150.0) / 100.0;
    let v = (0.041_163 * x - 0.183_981) * x + 1.424_472;
    let h0 = ha / v;

    let params = ProfileParams {
        a1,
        a2,
        a3: a3_a,
        hm_f2,
        hm_f1,
        b2_bot,
        b1_top,
        b1_bot,
        be_top,
        nm_f2,
        h0,
    };
    if !params.hm_f2.is_finite()
        || !params.b2_bot.is_finite()
        || !params.h0.is_finite()
        || !params.a1.is_finite()
        || !params.a2.is_finite()
        || !params.a3.is_finite()
    {
        return Err(invalid("profile", "non-finite ionospheric parameters"));
    }
    Ok(params)
}

/// Bottomside electron density `N(h)` in `m^-3` for `h <= hmF2`
/// (Galileo Issue 1.2, Section 2.5.6.1, Eqs. 109–121, pp. 18–19; Annex F.2.11.1,
/// pp. 77–79).
fn bottomside_ne(h_km: f64, p: &ProfileParams) -> f64 {
    let be = if h_km > HME_KM { p.be_top } else { BEBOT_KM };
    let bf1 = if h_km > p.hm_f1 { p.b1_top } else { p.b1_bot };

    // Note on p. 19: below 100 km evaluate Epstein terms at h = 100 km and apply
    // the Chapman transition factor (Eqs. 116–121).
    let hh = h_km.max(100.0);
    let f = clip_exp(10.0 / (1.0 + (hh - p.hm_f2).abs()));

    let alphas = [
        (hh - p.hm_f2) / p.b2_bot,
        (hh - p.hm_f1) / bf1 * f,
        (hh - HME_KM) / be * f,
    ];
    let amps = [p.a1, p.a2, p.a3];
    let bs = [p.b2_bot, bf1, be];

    let mut s = [0.0; 3];
    let mut ds = [0.0; 3];
    for i in 0..3 {
        if alphas[i].abs() <= 25.0 {
            let e = libm::exp(alphas[i]);
            let one_p_e = 1.0 + e;
            s[i] = amps[i] * e / (one_p_e * one_p_e);
            ds[i] = (1.0 - e) / (bs[i] * one_p_e);
        }
    }

    let s_sum = s[0] + s[1] + s[2];
    if h_km >= 100.0 {
        return s_sum * 1.0e11;
    }
    if s_sum == 0.0 {
        return 0.0;
    }
    let bc = 1.0 - 10.0 * (s[0] * ds[0] + s[1] * ds[1] + s[2] * ds[2]) / s_sum;
    let z = (h_km - 100.0) / 10.0;
    s_sum * 1.0e11 * clip_exp(1.0 - bc * z - clip_exp(-z))
}

/// Topside electron density `N(h)` in `m^-3` for `h > hmF2`
/// (Galileo Issue 1.2, Section 2.5.6.2, Eqs. 122–128, p. 20; Annex F.2.10.1,
/// pp. 76–77).
fn topside_ne(h_km: f64, p: &ProfileParams) -> f64 {
    let dh = h_km - p.hm_f2;
    let g_dh = TOPSIDE_G * dh;
    let ratio = if g_dh > 1.0e100 {
        // Overflow-safe algebraically identical form as dh -> +inf:
        // r * g * dh / (r * H0 + g * dh) = r / (r * H0 / (g * dh) + 1)
        TOPSIDE_R / (TOPSIDE_R * p.h0 / g_dh + 1.0)
    } else {
        (TOPSIDE_R * g_dh) / (TOPSIDE_R * p.h0 + g_dh)
    };
    let z = dh / (p.h0 * (1.0 + ratio));
    let ea = clip_exp(z);
    let ep = if ea > 1.0e11 {
        4.0 / ea
    } else {
        let denom = 1.0 + ea;
        4.0 * ea / (denom * denom)
    };
    p.nm_f2 * 1.0e11 * ep
}

/// Electron density `N(h)` in `m^-3` at height `h_km` for precomputed profile
/// parameters (Galileo Issue 1.2, Section 2.5.6, Eqs. 107–108, p. 18).
#[inline]
fn electron_density_from_params(h_km: f64, p: &ProfileParams) -> f64 {
    if h_km <= p.hm_f2 {
        bottomside_ne(h_km, p)
    } else {
        topside_ne(h_km, p)
    }
}

/// Evaluate electron density at a single `(h_km, lat_deg, lon_deg)` point.
#[cfg(all(test, sidereon_repo_tests))]
pub(crate) fn electron_density_at_point(
    coeffs: &GalileoNequickCoeffs,
    month: u8,
    utc_hours: f64,
    lat_deg: f64,
    lon_deg: f64,
    h_km: f64,
) -> Result<f64> {
    let lon_deg = normalize_lon_deg(lon_deg);
    let modip = compute_modip(lat_deg, lon_deg);
    let az = effective_ionisation_level(coeffs, modip);
    let azr = effective_sunspot_number(az);
    let (cf2, cm3) = compute_fourier_series(month, utc_hours, azr);
    let (sin_delta, cos_delta) = solar_declination(month, utc_hours);
    let ctx = RayContext {
        month,
        utc_hours,
        az,
        azr,
        cf2,
        cm3,
        sin_delta,
        cos_delta,
    };
    let params = compute_profile_params(&ctx, lat_deg, lon_deg)?;
    Ok(electron_density_from_params(h_km, &params))
}

/// Classified straight-line ray geometry on the reference sphere `RE = 6371.2 km`.
enum RayGeometry {
    ZeroLength,
    Vertical { h_start: f64, h_end: f64 },
    Slant(SlantRay),
}

/// Orthonormal ray frame in 3D spherical coordinates `(rp * u_p + s * d_hat)`
/// representing Galileo Issue 1.2 Section 2.5.8.2 (pp. 22–26) without pole
/// singularities or squared-radius overflows.
struct SlantRay {
    rp_km: f64,
    u_perigee: [f64; 3],
    d_hat: [f64; 3],
    s_start_km: f64,
    s_end_km: f64,
}

/// Length from components scaled by the largest one. Kept local: `vec3::norm3`
/// does not scale, so it rounds differently and can overflow.
#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    let m = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if m == 0.0 {
        return 0.0;
    }
    let x = v[0] / m;
    let y = v[1] / m;
    let z = v[2] / m;
    m * libm::sqrt(x * x + y * y + z * z)
}

/// Build and validate the straight-line ray geometry from station `P1` to
/// satellite `P2` (Galileo Issue 1.2, Section 2.5.8, pp. 21–26; Annex F.2.3.1,
/// p. 55; Annex F.2.5, pp. 61–64).
///
/// Expects `lon1_deg` and `lon2_deg` already normalized into `[-180, 180)`.
#[allow(clippy::too_many_arguments)]
fn build_ray_geometry(
    lat1_deg: f64,
    lon1_deg: f64,
    h1_km: f64,
    r1_km: f64,
    lat2_deg: f64,
    lon2_deg: f64,
    h2_km: f64,
    r2_km: f64,
) -> Result<RayGeometry> {
    // Longitude is degenerate at exact poles; align it with the other endpoint
    // so polar chords have zero longitude-difference residual.
    let (lon1_eff, lon2_eff) = if lat1_deg.abs() == 90.0 && lat2_deg.abs() == 90.0 {
        (0.0, 0.0)
    } else if lat1_deg.abs() == 90.0 {
        (lon2_deg, lon2_deg)
    } else if lat2_deg.abs() == 90.0 {
        (lon1_deg, lon1_deg)
    } else {
        (lon1_deg, lon2_deg)
    };

    // Half-angle representation of u_sum = u2 + u1 and u_diff = u2 - u1 avoids
    // 1 - cos(theta) cancellation for arbitrarily small angular separations
    // and preserves exact orthogonality across the full [0, pi] range.
    let half_dlat = 0.5 * (lat2_deg - lat1_deg);
    let half_sum_lat = 0.5 * (lat1_deg + lat2_deg);
    let dlon = normalize_lon_deg(lon2_eff - lon1_eff);
    let half_dlon = 0.5 * dlon;
    let half_sum_lon = lon1_eff + half_dlon;

    let (sin_a, cos_a) = sin_cos_deg(half_sum_lat);
    let (sin_da, cos_da) = sin_cos_deg(half_dlat);
    let (sin_b, cos_b) = sin_cos_deg(half_sum_lon);
    let (sin_db, cos_db) = sin_cos_deg(half_dlon);

    let u_sum = [
        2.0 * (cos_a * cos_da * cos_b * cos_db + sin_a * sin_da * sin_b * sin_db),
        2.0 * (cos_a * cos_da * sin_b * cos_db - sin_a * sin_da * cos_b * sin_db),
        2.0 * (sin_a * cos_da),
    ];
    let u_diff = [
        -2.0 * (cos_a * cos_da * sin_b * sin_db + sin_a * sin_da * cos_b * cos_db),
        2.0 * (cos_a * cos_da * cos_b * sin_db - sin_a * sin_da * sin_b * cos_db),
        2.0 * (cos_a * sin_da),
    ];

    let sum_norm = norm3(u_sum);
    let diff_norm = norm3(u_diff);
    let cos_half_theta = 0.5 * sum_norm;
    let sin_half_theta = 0.5 * diff_norm;

    // Coincident angular directions (purely vertical or zero-length ray):
    // handle directly so subnormal height differences never underflow when
    // divided by scale.
    if sin_half_theta == 0.0 {
        let h_a = h1_km.max(0.0);
        let h_b = h2_km;
        if h_a == h_b {
            return Ok(RayGeometry::ZeroLength);
        }
        let (h_start, h_end) = if h_a <= h_b { (h_a, h_b) } else { (h_b, h_a) };
        return Ok(RayGeometry::Vertical { h_start, h_end });
    }

    // Scale endpoint radii by max(r1, r2) so chord length and slant distances
    // never overflow binary64 even for arbitrarily large heights.
    let scale = r1_km.max(r2_km);
    let a1 = r1_km / scale;
    let a2 = r2_km / scale;
    let dh_km = h2_km - h1_km;
    let adr = dh_km / scale;

    // If dh_km != 0 but adr underflows to 0, both heights are subnormal near
    // the reference sphere. Compare |dh| against 2 * r * sin^2(theta/2) via
    // square roots so subnormal angles cannot misclassify steep near-vertical
    // segments as obstructed.
    if adr == 0.0
        && dh_km != 0.0
        && libm::sqrt(2.0 * scale) * sin_half_theta <= libm::sqrt(dh_km.abs())
    {
        let h_a = h1_km.max(0.0);
        let h_b = h2_km;
        if h_a == h_b {
            return Ok(RayGeometry::ZeroLength);
        }
        let (h_start, h_end) = if h_a <= h_b { (h_a, h_b) } else { (h_b, h_a) };
        return Ok(RayGeometry::Vertical { h_start, h_end });
    }

    let chord_sum_comp = adr * cos_half_theta;
    let chord_diff_comp = (a1 + a2) * sin_half_theta;
    let chord_scaled = libm::hypot(chord_sum_comp, chord_diff_comp);
    if chord_scaled == 0.0 {
        return Ok(RayGeometry::ZeroLength);
    }

    // Signed slant distances from ray perigee along d_hat (P1 -> P2):
    //   s1 = r1 * (r2 - r1 - 2 * r2 * sin^2(theta/2)) / L
    //   s2 = r2 * (r2 - r1 + 2 * r1 * sin^2(theta/2)) / L
    // When adr == 0 (equal heights), s1 = -r1 * sin(theta/2) and s2 = +r2 * sin(theta/2)
    // exactly without squaring sin(theta/2).
    let (s1_dir, s2_dir) = if adr == 0.0 {
        (-sin_half_theta, sin_half_theta)
    } else {
        let sin2_half = sin_half_theta * sin_half_theta;
        (
            ((adr - 2.0 * a2 * sin2_half) / chord_scaled).clamp(-1.0, 1.0),
            ((adr + 2.0 * a1 * sin2_half) / chord_scaled).clamp(-1.0, 1.0),
        )
    };
    let s1_km = r1_km * s1_dir;
    let s2_km = r2_km * s2_dir;

    // Ray perigee radius:
    //   rp = r1 * r2 * sin(theta) / L
    //      = min(r1, r2) * (2 * sin(theta/2) * cos(theta/2) / chord_scaled)
    let rp_ratio = ((2.0 * sin_half_theta / chord_scaled) * cos_half_theta).min(1.0);
    let rp_km = r1_km.min(r2_km) * rp_ratio;

    // Check obstruction:
    // 1. If perigee lies strictly between P1 and P2 (s1 < 0 < s2) and rp < RE,
    //    the chord passes through the solid Earth (including antipodal rays and
    //    short surface chords whose rp = RE * cos(theta/2) rounds to RE).
    //    Algebraically, rp^2 - RE^2 = h_min * (RE + r_min) - s_min^2; apply
    //    this quadratic check only in the near-surface short-chord regime
    //    (|s_min| < RE and rp within 1e-12 relative of RE) so O(r_min^2)
    //    cancellation cannot falsely reject unobstructed high-altitude rays.
    // 2. If station is below the surface (h1 < 0) and the ray heads further
    //    inward (s1 < 0, i.e., zenith angle > 90 deg), the ray is obstructed
    //    (Annex F.2.5.1, p. 61).
    let perigee_interior = s1_dir < 0.0 && s2_dir > 0.0;
    let (h_min, r_min, s_min_km) = if h1_km <= h2_km {
        (h1_km, r1_km, s1_km)
    } else {
        (h2_km, r2_km, s2_km)
    };
    let near_surface_short_chord = rp_km <= RE_KM * (1.0 + 1.0e-12) && s_min_km.abs() < RE_KM;
    let perigee_below_sphere = rp_km < RE_KM
        || h_min <= 0.0
        || (near_surface_short_chord && h_min * (RE_KM + r_min) < s_min_km * s_min_km);
    if perigee_interior && perigee_below_sphere {
        return Err(invalid("ray", "obstructed by reference sphere"));
    }
    if h1_km < 0.0 && s1_dir < 0.0 {
        return Err(invalid("ray", "descending from below reference sphere"));
    }

    // Vertical / near-vertical ray check (Section 2.5.8, p. 21; Annex F.2.3.1, p. 55):
    // If rp < 0.1 km (and not obstructed, already rejected above), integrate the
    // vertical profile at the receiver location.
    if rp_km < VERTICAL_PERIGEE_THRESHOLD_KM {
        let h_a = h1_km.max(0.0);
        let h_b = h2_km;
        let (h_start, h_end) = if h_a <= h_b { (h_a, h_b) } else { (h_b, h_a) };
        return Ok(RayGeometry::Vertical { h_start, h_end });
    }

    // An ascending chord from strictly inside the sphere (h1 < 0) to a point on
    // the surface (h2 == 0) lies entirely inside the sphere with zero path above
    // h = 0.
    if h1_km < 0.0 && h2_km == 0.0 {
        return Ok(RayGeometry::ZeroLength);
    }

    // Orthonormal 2D basis in the ray plane spanned by e_sum = u_sum / |u_sum|
    // and e_diff = u_diff / |u_diff|. Both norms are strictly positive since
    // rp_km >= 0.1 km > 0.
    let e_sum = [
        u_sum[0] / sum_norm,
        u_sum[1] / sum_norm,
        u_sum[2] / sum_norm,
    ];
    let e_diff = [
        u_diff[0] / diff_norm,
        u_diff[1] / diff_norm,
        u_diff[2] / diff_norm,
    ];
    let alpha = chord_sum_comp / chord_scaled;
    let beta = chord_diff_comp / chord_scaled;
    let d_hat = [
        alpha * e_sum[0] + beta * e_diff[0],
        alpha * e_sum[1] + beta * e_diff[1],
        alpha * e_sum[2] + beta * e_diff[2],
    ];
    let u_perigee = [
        beta * e_sum[0] - alpha * e_diff[0],
        beta * e_sum[1] - alpha * e_diff[1],
        beta * e_sum[2] - alpha * e_diff[2],
    ];

    // If receiver is slightly below the reference sphere (h1 < 0, ascending
    // outward), clamp integration start to the surface h = 0 (Annex F.2.3.1, p. 55).
    let s_start_km = if h1_km < 0.0 {
        libm::sqrt(((RE_KM - rp_km) * (RE_KM + rp_km)).max(0.0))
    } else {
        s1_km
    };
    let s_end_km = s2_km;

    if !s_start_km.is_finite() || !s_end_km.is_finite() {
        return Err(invalid("ray", "non-finite integration endpoints"));
    }
    if s_start_km >= s_end_km {
        return Ok(RayGeometry::ZeroLength);
    }

    Ok(RayGeometry::Slant(SlantRay {
        rp_km,
        u_perigee,
        d_hat,
        s_start_km,
        s_end_km,
    }))
}

/// Adaptive Gauss–Kronrod G7–K15 integrator on `[a, b]`
/// (Galileo Issue 1.2, Annex F.2.6.1, pp. 64–66).
fn gk_integrate<F>(f: &F, a: f64, b: f64, tol: f64, level: u32) -> Result<f64>
where
    F: Fn(f64) -> Result<f64>,
{
    if a == b {
        return Ok(0.0);
    }
    let half = 0.5 * (b - a);
    let mid = a + half;
    let mut intk = 0.0;
    let mut intg = 0.0;
    let mut gind = 0usize;

    for i in 0..15 {
        let x = half * GK_XI[i] + mid;
        let y = f(x)?;
        if !y.is_finite() {
            return Err(invalid("electron_density", "not finite along ray"));
        }
        intk += y * GK_WI[i];
        if i % 2 == 1 {
            intg += y * GK_WIG[gind];
            gind += 1;
        }
    }

    intk *= half;
    intg *= half;
    if !intk.is_finite() || !intg.is_finite() {
        return Err(invalid("quadrature", "non-finite integral"));
    }

    let diff = (intk - intg).abs();
    let within_tol = (intk != 0.0 && (diff / intk.abs()) <= tol) || diff <= tol;
    if within_tol || level >= MAX_INTEGRATION_DEPTH {
        Ok(intk)
    } else {
        let left = gk_integrate(f, a, mid, tol, level + 1)?;
        let right = gk_integrate(f, mid, b, tol, level + 1)?;
        Ok(left + right)
    }
}

/// Integrate electron density along a vertical ray at `(lat_deg, lon_deg)` from
/// `h_start` to `h_end` (km), split at 1000 km and 2000 km
/// (Galileo Issue 1.2, Section 2.5.8.1, p. 21; Annex F.2.3.3, pp. 56–58;
/// Annex F.2.7.1, pp. 66–67).
fn integrate_vertical(
    ctx: &RayContext,
    lat_deg: f64,
    lon_deg: f64,
    h_start: f64,
    h_end: f64,
) -> Result<f64> {
    if h_start == h_end {
        return Ok(0.0);
    }
    let params = compute_profile_params(ctx, lat_deg, lon_deg)?;
    let mut pts = [0.0; 4];
    let mut n = 0;
    pts[n] = h_start;
    n += 1;
    for bp in [BREAKPOINT_1_KM, BREAKPOINT_2_KM] {
        if h_start < bp && bp < h_end {
            pts[n] = bp;
            n += 1;
        }
    }
    pts[n] = h_end;
    n += 1;

    let mut total = 0.0;
    for seg in 0..(n - 1) {
        let a = pts[seg];
        let b = pts[seg + 1];
        let mid = a + 0.5 * (b - a);
        let tol = if mid < BREAKPOINT_1_KM {
            TOL_BELOW_1000_KM
        } else {
            TOL_ABOVE_1000_KM
        };
        total += gk_integrate(
            &|h| Ok(electron_density_from_params(h, &params)),
            a,
            b,
            tol,
            0,
        )?;
    }
    Ok(total)
}

/// Integrate electron density along a slant ray from `s_start_km` to `s_end_km`,
/// split at perigee (`s = 0`) and the 1000 km / 2000 km altitude crossings
/// (Galileo Issue 1.2, Section 2.5.8.2.7, Eqs. 188–190, pp. 26–27; Annex F.2.3.3,
/// pp. 56–58; Annex F.2.8, pp. 67–69).
fn integrate_slant(ctx: &RayContext, ray: &SlantRay) -> Result<f64> {
    if ray.s_start_km >= ray.s_end_km {
        return Ok(0.0);
    }

    // Collect strictly interior breakpoints from {-sb, -sa, 0, +sa, +sb}.
    let mut candidates = [0.0_f64; 5];
    let mut c_len = 0usize;
    candidates[c_len] = 0.0;
    c_len += 1;
    for h_bp in [BREAKPOINT_1_KM, BREAKPOINT_2_KM] {
        let r_bp = RE_KM + h_bp;
        if ray.rp_km < r_bp {
            let s_bp = libm::sqrt((r_bp - ray.rp_km) * (r_bp + ray.rp_km));
            candidates[c_len] = -s_bp;
            c_len += 1;
            candidates[c_len] = s_bp;
            c_len += 1;
        }
    }

    let mut pts = [0.0_f64; 7];
    let mut n = 0usize;
    pts[n] = ray.s_start_km;
    n += 1;
    for &bp in &candidates[..c_len] {
        if ray.s_start_km < bp && bp < ray.s_end_km {
            pts[n] = bp;
            n += 1;
        }
    }
    pts[n] = ray.s_end_km;
    n += 1;

    // Sort interior breakpoints in ascending order (at most 7 elements).
    for i in 1..n {
        let key = pts[i];
        let mut j = i;
        while j > 0 && pts[j - 1] > key {
            pts[j] = pts[j - 1];
            j -= 1;
        }
        pts[j] = key;
    }

    let eval_at_s = |s_km: f64| -> Result<f64> {
        let rs_km = libm::hypot(ray.rp_km, s_km);
        let hs_km = rs_km - RE_KM;
        let cos_ds = ray.rp_km / rs_km;
        let sin_ds = s_km / rs_km;
        let ux = cos_ds * ray.u_perigee[0] + sin_ds * ray.d_hat[0];
        let uy = cos_ds * ray.u_perigee[1] + sin_ds * ray.d_hat[1];
        let uz = cos_ds * ray.u_perigee[2] + sin_ds * ray.d_hat[2];
        let lat_deg = libm::atan2(uz, libm::hypot(ux, uy)) * RAD_TO_DEG;
        let lon_deg = libm::atan2(uy, ux) * RAD_TO_DEG;
        let params = compute_profile_params(ctx, lat_deg, lon_deg)?;
        Ok(electron_density_from_params(hs_km, &params))
    };

    let mut total = 0.0;
    for seg in 0..(n - 1) {
        let a = pts[seg];
        let b = pts[seg + 1];
        if a == b {
            continue;
        }
        let mid_s = a + 0.5 * (b - a);
        let mid_h = libm::hypot(ray.rp_km, mid_s) - RE_KM;
        let tol = if mid_h < BREAKPOINT_1_KM {
            TOL_BELOW_1000_KM
        } else {
            TOL_ABOVE_1000_KM
        };
        total += gk_integrate(&eval_at_s, a, b, tol, 0)?;
    }
    Ok(total)
}

/// Decompose a strictly positive finite `f64` into `(mantissa, exponent)` with
/// `2^52 <= mantissa < 2^53` and `x = mantissa * 2^exponent` exactly.
fn decompose_positive_f64(x: f64) -> (u128, i32) {
    let bits = x.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if exp_bits == 0 {
        let shift = frac.leading_zeros() - 11;
        (u128::from(frac << shift), -1074 - (shift as i32))
    } else {
        (u128::from((1u64 << 52) | frac), exp_bits - 1075)
    }
}

/// Exact single-rounded binary64 evaluation of `40.3e16 * stec_tecu / frequency_hz^2`
/// (Galileo Issue 1.2, Section 1.2, Equation 1, p. 2).
///
/// Works across the full binary64 range including frequencies whose square
/// overflows or underflows binary64. Preserves signed zero, underflows smoothly
/// to signed zero, and returns `Err(Error::InvalidInput)` if the rounded result
/// exceeds `f64::MAX`.
pub(crate) fn dispersive_delay_m(stec_tecu: f64, frequency_hz: f64) -> Result<f64> {
    if !stec_tecu.is_finite() {
        return Err(invalid("stec_tecu", "not finite"));
    }
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
        return Err(invalid("frequency_hz", "must be finite and positive"));
    }
    if stec_tecu == 0.0 {
        return Ok(stec_tecu);
    }

    let sign_bit = stec_tecu.to_bits() & (1u64 << 63);
    let (m_s, e_s) = decompose_positive_f64(stec_tecu.abs());
    let (m_f, e_f) = decompose_positive_f64(frequency_hz);

    // Exact rational magnitude: (num / den) * 2^exp
    // num <= 12_298_583_984_375 * (2^53 - 1) < 2^97
    // den <= (2^53 - 1)^2 < 2^106
    let mut num = DELAY_COEFF_ODD * m_s;
    let den = m_f * m_f;
    let mut exp = DELAY_COEFF_POW2 + e_s - 2 * e_f;

    // Normalize so den <= num < 2 * den (num < 2^97 <= 2^104 <= den initially,
    // so at most 11 left shifts; num stays strictly below 2^107).
    debug_assert!(num < den);
    while num < den {
        num <<= 1;
        exp -= 1;
    }

    if exp > 1023 {
        return Err(invalid("nequick_g_delay_m", "overflows binary64"));
    }
    if exp < -1075 {
        return Ok(f64::from_bits(sign_bit));
    }

    let (precision_bits, mut biased_exp) = if exp >= -1022 {
        (53u32, (exp + 1023) as u64)
    } else {
        ((exp + 1075) as u32, 0u64)
    };

    // Binary long division producing `precision_bits` quotient bits plus exact
    // remainder `rem` scaled so the halfway threshold is `rem == den`.
    let mut q: u64 = 0;
    let mut rem = num;
    for _ in 0..precision_bits {
        q <<= 1;
        if rem >= den {
            rem -= den;
            q |= 1;
        }
        rem <<= 1;
    }

    let round_up = if rem > den {
        true
    } else if rem < den {
        false
    } else {
        (q & 1) == 1
    };
    if round_up {
        q += 1;
    }

    let bits = if biased_exp == 0 {
        // Subnormal (or promoted to smallest normal if q == 2^52, where bit 52
        // automatically becomes biased exponent 1 with zero mantissa).
        sign_bit | q
    } else {
        if q == (1u64 << 53) {
            q >>= 1;
            biased_exp += 1;
            if biased_exp >= 2047 {
                return Err(invalid("nequick_g_delay_m", "overflows binary64"));
            }
        }
        sign_bit | (biased_exp << 52) | (q & ((1u64 << 52) - 1))
    };

    Ok(f64::from_bits(bits))
}
