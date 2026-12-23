//! Saastamoinen zenith delays and Niell (NMF) mapping in RTKLIB's operation order.
//!
//! The kernels take angles already reduced to radians and a fractional
//! day-of-year, and return every intermediate quantity (water-vapour partial
//! pressure, the two zenith delays, the two mapping factors, the height
//! correction, the seasonal phase) alongside the final slant delay, so a test
//! can localise any divergence to a single algorithm step.
//!
//! The zenith delays are the Saastamoinen (1972) hydrostatic and wet terms of
//! RTKLIB `tropmodel` at the zenith, driven by supplied surface meteorology
//! (pressure, temperature, relative humidity); with the standard atmosphere of
//! [`standard_atmosphere`] they are `tropmodel` itself. The slant mapping is the
//! Niell (1996) continued-fraction NMF of RTKLIB `tropmapf` built without
//! `IERS_MODEL`, with the seasonal hydrostatic coefficients interpolated across
//! the node latitudes 15/30/45/60/75 degrees and a height correction applied to
//! the hydrostatic mapping only.
//!
//! Determinism: the transcendentals used are `cos`, `sin`, `exp`, and `pow`
//! (the last only in the standard atmosphere). There is no fused multiply-add
//! anywhere; every product and sum is a plain operator in RTKLIB's order.

use core::f64::consts::PI;

use crate::astro::constants::{time::DAYS_PER_JULIAN_YEAR, units::RAD_TO_DEG};

use crate::frame::Wgs84Geodetic;

/// Niell continued-fraction height-correction coefficients `a, b, c`.
const AHT: [f64; 3] = [2.53e-5, 5.49e-3, 1.14e-3];

/// Niell (1996) table 3 coefficients at node latitudes 15/30/45/60/75 degrees.
///
/// Rows, in order: hydrostatic-average `a, b, c`; hydrostatic-amplitude
/// `a, b, c`; wet `a, b, c`. The hydrostatic mapping uses the average minus the
/// amplitude scaled by the seasonal cosine; the wet mapping uses the wet row
/// directly with no seasonal term.
const COEF: [[f64; 5]; 9] = [
    [
        1.2769934e-3,
        1.2683230e-3,
        1.2465397e-3,
        1.2196049e-3,
        1.2045996e-3,
    ], // hyd ave a
    [
        2.9153695e-3,
        2.9152299e-3,
        2.9288445e-3,
        2.9022565e-3,
        2.9024912e-3,
    ], // hyd ave b
    [
        62.610505e-3,
        62.837393e-3,
        63.721774e-3,
        63.824265e-3,
        64.258455e-3,
    ], // hyd ave c
    [
        0.0000000e-0,
        1.2709626e-5,
        2.6523662e-5,
        3.4000452e-5,
        4.1202191e-5,
    ], // hyd amp a
    [
        0.0000000e-0,
        2.1414979e-5,
        3.0160779e-5,
        7.2562722e-5,
        11.723375e-5,
    ], // hyd amp b
    [
        0.0000000e-0,
        9.0128400e-5,
        4.3497037e-5,
        84.795348e-5,
        170.37206e-5,
    ], // hyd amp c
    [
        5.8021897e-4,
        5.6794847e-4,
        5.8118019e-4,
        5.9727542e-4,
        6.1641693e-4,
    ], // wet a
    [
        1.4275268e-3,
        1.5138625e-3,
        1.4572752e-3,
        1.5007428e-3,
        1.7599082e-3,
    ], // wet b
    [
        4.3472961e-2,
        4.6729510e-2,
        4.3908931e-2,
        4.4626982e-2,
        5.4736038e-2,
    ], // wet c
];

/// Met-path height validity gate, inclusive lower bound in meters.
pub(crate) const MET_GATE_LOW_M: f64 = -100.0;

/// Met-path height validity gate, inclusive upper bound in meters.
pub(crate) const MET_GATE_HI_M: f64 = 1.0e4;

/// RTKLIB `tropmapf` height gate, inclusive lower bound in meters.
pub(crate) const NIELL_GATE_LOW_M: f64 = -1.0e3;

/// RTKLIB `tropmapf` height gate, inclusive upper bound in meters.
pub(crate) const NIELL_GATE_HI_M: f64 = 2.0e4;

/// Zenith hydrostatic and wet delays plus the water-vapour partial pressure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ZenithComponents {
    /// Water-vapour partial pressure (hPa).
    pub e: f64,
    /// Zenith hydrostatic (dry) delay (meters).
    pub zhd_m: f64,
    /// Zenith wet delay (meters).
    pub zwd_m: f64,
}

/// Niell mapping factors plus the seasonal-phase intermediates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MappingComponents {
    /// Hydrostatic mapping factor (dimensionless), including height correction.
    pub mh: f64,
    /// Wet mapping factor (dimensionless).
    pub mw: f64,
    /// Hydrostatic height correction term (dimensionless).
    pub dm: f64,
    /// Cosine of the seasonal phase.
    pub cosy: f64,
    /// Seasonal phase fraction (years from the day-28 reference).
    pub y: f64,
}

/// Every intermediate of one slant-delay evaluation, plus the final meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SlantComponents {
    /// Water-vapour partial pressure (hPa).
    pub e: f64,
    /// Zenith hydrostatic (dry) delay (meters).
    pub zhd_m: f64,
    /// Zenith wet delay (meters).
    pub zwd_m: f64,
    /// Hydrostatic mapping factor (dimensionless).
    pub mh: f64,
    /// Wet mapping factor (dimensionless).
    pub mw: f64,
    /// Hydrostatic height correction term (dimensionless).
    pub dm: f64,
    /// Cosine of the seasonal phase.
    pub cosy: f64,
    /// Seasonal phase fraction.
    pub y: f64,
    /// Slant tropospheric delay (meters), positive.
    pub slant_m: f64,
}

/// Synthesised standard-atmosphere pressure/temperature for a height.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StandardAtmosphere {
    /// Total pressure (hPa).
    pub pressure_hpa: f64,
    /// Temperature (kelvin).
    pub temperature_k: f64,
    /// Relative humidity carried through from the caller (fraction in `[0, 1]`).
    pub relative_humidity: f64,
}

/// Latitude interpolation over the node latitudes 15/30/45/60/75 degrees.
///
/// Below 15 degrees clamps to the 15-degree column and above 75 degrees clamps
/// to the 75-degree column (flat, no extrapolation); between nodes it is a
/// linear blend of the two bracketing columns.
fn interpc(coef: &[f64; 5], lat_deg: f64) -> f64 {
    // The Niell table is indexed by absolute latitude: its five columns are
    // the positive 15/30/45/60/75-degree nodes. `niell_mapping` takes the
    // absolute value before calling this helper, so truncation toward zero is
    // intentional here and cannot put a southern latitude in a different bin.
    let i = (lat_deg / 15.0) as i32;
    if i < 1 {
        return coef[0];
    }
    if i > 4 {
        return coef[4];
    }
    let iu = i as usize;
    let fi = i as f64;
    coef[iu - 1] * (1.0 - lat_deg / 15.0 + fi) + coef[iu] * (lat_deg / 15.0 - fi)
}

/// Three-term continued-fraction mapping function for coefficients `a, b, c`.
///
/// This is the Marini/Herring continued fraction shared by the Niell (NMF) and
/// Vienna (VMF) mapping functions: the families differ only in where `a, b, c`
/// come from, not in this evaluation, so the VMF module reuses it verbatim.
pub(crate) fn mapf(el_rad: f64, a: f64, b: f64, c: f64) -> f64 {
    mapf_from_sine(libm::sin(el_rad), a, b, c)
}

pub(crate) fn mapf_from_sine(sinel: f64, a: f64, b: f64, c: f64) -> f64 {
    (1.0 + a / (1.0 + b / (1.0 + c))) / (sinel + (a / (sinel + b / (sinel + c))))
}

/// Saastamoinen zenith hydrostatic and wet delays from supplied meteorology.
///
/// `pressure_hpa` is total pressure in hectopascals, `temperature_k` is absolute
/// temperature in kelvin, `relative_humidity` is a fraction in `[0, 1]`,
/// `lat_rad` is the geodetic latitude in radians, and `height_m` is the WGS84
/// ellipsoidal height in meters. These are the terms of RTKLIB `tropmodel` at the
/// zenith, in its operation order: the hydrostatic gravity term takes the height
/// clamped at zero, as `tropmodel` does, as `0.00028 * h / 1e3`.
pub(crate) fn zenith_delays(
    pressure_hpa: f64,
    temperature_k: f64,
    relative_humidity: f64,
    lat_rad: f64,
    height_m: f64,
) -> ZenithComponents {
    let t = temperature_k;
    // Water-vapour partial pressure (hPa): saturation pressure times humidity.
    let e = 6.108 * relative_humidity * libm::exp((17.15 * t - 4684.0) / (t - 38.45));

    let hgt = if height_m < 0.0 { 0.0 } else { height_m };
    let denom = 1.0 - 0.00266 * libm::cos(2.0 * lat_rad) - 0.00028 * hgt / 1e3;
    let zhd_m = 0.0022768 * pressure_hpa / denom;

    let zwd_m = 0.002277 * (1255.0 / t + 0.05) * e;

    ZenithComponents { e, zhd_m, zwd_m }
}

/// Standard-atmosphere pressure/temperature synthesis for a height.
///
/// A convenience for callers without live meteorology. The height is clamped to
/// be non-negative before the pressure lapse and temperature lapse are applied;
/// the supplied relative humidity is carried through unchanged. The pressure
/// lapse uses `pow`, the one transcendental specific to this helper.
pub(crate) fn standard_atmosphere(height_m: f64, relative_humidity: f64) -> StandardAtmosphere {
    let hgt = if height_m > 0.0 { height_m } else { 0.0 };
    let pressure_hpa = 1013.25 * libm::pow(1.0 - 2.2557e-5 * hgt, 5.2568);
    let temperature_k = 15.0 - 6.5e-3 * hgt + 273.16;
    StandardAtmosphere {
        pressure_hpa,
        temperature_k,
        relative_humidity,
    }
}

/// Lowest height of [`extended_atmosphere`], meters. The ICAO standard atmosphere is
/// tabulated from 5000 m below sea level.
pub(crate) const ATMOSPHERE_LOW_M: f64 = -5.0e3;

/// Greatest height of [`extended_atmosphere`], meters: the top of the 1976 U.S. standard
/// atmosphere below 86 km, in geopotential height.
pub(crate) const ATMOSPHERE_HIGH_M: f64 = 84_852.0;

/// [`standard_atmosphere`], bit for bit in `[-100, 1e4]` meters, continued over
/// `[ATMOSPHERE_LOW_M, ATMOSPHERE_HIGH_M]` without a step.
///
/// Its lapse runs to the tropopause at 11 km, and above it are the layers of the 1976
/// U.S. standard atmosphere. The air there keeps the water vapour share of the
/// tropopause: at a constant relative humidity the warm stratopause would hold more
/// vapour than air. Between sea level and -100 m the values are those of sea level, as
/// in `tropmodel`. From there the lapse is taken twice as fast to -200 m, where it meets
/// the standard atmosphere of that height, which holds below.
pub(crate) fn extended_atmosphere(height_m: f64, relative_humidity: f64) -> StandardAtmosphere {
    const TROPOPAUSE_M: f64 = 11_000.0;
    /// Gravity times molar mass over the gas constant, kelvin per meter.
    const HYDROSTATIC_K_M: f64 = 34.163_195e-3;
    /// Foot of each layer above the tropopause (meters) and its lapse (kelvin per meter).
    const LAYERS: [(f64, f64); 6] = [
        (TROPOPAUSE_M, 0.0),
        (20_000.0, 1.0e-3),
        (32_000.0, 2.8e-3),
        (47_000.0, 0.0),
        (51_000.0, -2.8e-3),
        (71_000.0, -2.0e-3),
    ];
    if height_m < MET_GATE_LOW_M {
        let height_m = if height_m > 2.0 * MET_GATE_LOW_M {
            2.0 * (height_m - MET_GATE_LOW_M)
        } else {
            height_m
        };
        return StandardAtmosphere {
            pressure_hpa: 1013.25 * libm::pow(1.0 - 2.2557e-5 * height_m, 5.2568),
            temperature_k: 15.0 - 6.5e-3 * height_m + 273.16,
            relative_humidity,
        };
    }
    if height_m <= TROPOPAUSE_M {
        return standard_atmosphere(height_m, relative_humidity);
    }
    let tropopause = standard_atmosphere(TROPOPAUSE_M, relative_humidity);
    let mut pressure_hpa = tropopause.pressure_hpa;
    let mut temperature_k = tropopause.temperature_k;
    for (index, &(foot_m, lapse_k_m)) in LAYERS.iter().enumerate() {
        let top_m = LAYERS.get(index + 1).map_or(height_m, |next| next.0);
        let rise_m = height_m.min(top_m) - foot_m;
        if rise_m <= 0.0 {
            break;
        }
        let above_k = temperature_k + lapse_k_m * rise_m;
        pressure_hpa *= if lapse_k_m == 0.0 {
            libm::exp(-HYDROSTATIC_K_M * rise_m / temperature_k)
        } else {
            libm::pow(temperature_k / above_k, HYDROSTATIC_K_M / lapse_k_m)
        };
        temperature_k = above_k;
    }
    let saturation_hpa = |t: f64| 6.108 * libm::exp((17.15 * t - 4684.0) / (t - 38.45));
    let share = pressure_hpa / tropopause.pressure_hpa;
    StandardAtmosphere {
        pressure_hpa,
        temperature_k,
        relative_humidity: relative_humidity
            * share
            * (saturation_hpa(tropopause.temperature_k) / saturation_hpa(temperature_k)),
    }
}

/// Whether [`extended_atmosphere`] covers `height_m`.
pub(crate) fn in_atmosphere(height_m: f64) -> bool {
    (ATMOSPHERE_LOW_M..=ATMOSPHERE_HIGH_M).contains(&height_m)
}

/// The slant delay of [`slant_components`], meters, over the heights of
/// [`extended_atmosphere`]: bit for bit the same in `[-100, 1e4]` meters. The Niell
/// height correction is linear in the height and goes on with it. Zero outside those
/// heights and at or below the horizon.
pub(crate) fn extended_slant_m(
    el_rad: f64,
    receiver: Wgs84Geodetic,
    met: StandardAtmosphere,
    doy: f64,
) -> f64 {
    let Wgs84Geodetic {
        lat_rad, height_m, ..
    } = receiver;
    if el_rad <= 0.0 || !in_atmosphere(height_m) {
        return 0.0;
    }
    let zenith = zenith_delays(
        met.pressure_hpa,
        met.temperature_k,
        met.relative_humidity,
        lat_rad,
        height_m,
    );
    let mapping = extended_niell_mapping(el_rad, lat_rad, height_m, doy);
    zenith.zhd_m * mapping.mh + zenith.zwd_m * mapping.mw
}

/// RTKLIB `tropmodel` with relative humidity `humidity`, meters: the Saastamoinen
/// hydrostatic and wet zenith delays from the standard atmosphere at the receiver
/// height (clamped to be non-negative), each mapped by `1 / cos(z)`, `z` the zenith
/// angle, in RTKLIB's operation order. Zero for a height outside `[-100, 1e4]` m or an
/// elevation at or below the horizon, as RTKLIB gives. RTKLIB `tropcorr` passes it
/// `REL_HUMI`, 0.7, for `TROPOPT_SAAS`.
pub(crate) fn rtklib_tropmodel_m(el_rad: f64, receiver: Wgs84Geodetic, humidity: f64) -> f64 {
    const TEMP0_C: f64 = 15.0;
    if receiver.height_m < MET_GATE_LOW_M || MET_GATE_HI_M < receiver.height_m || el_rad <= 0.0 {
        return 0.0;
    }
    let hgt = if receiver.height_m < 0.0 {
        0.0
    } else {
        receiver.height_m
    };
    let pres = 1013.25 * libm::pow(1.0 - 2.2557e-5 * hgt, 5.2568);
    let temp = TEMP0_C - 6.5e-3 * hgt + 273.16;
    let e = 6.108 * humidity * libm::exp((17.15 * temp - 4684.0) / (temp - 38.45));
    let z = PI / 2.0 - el_rad;
    let trph = 0.0022768 * pres
        / (1.0 - 0.00266 * libm::cos(2.0 * receiver.lat_rad) - 0.00028 * hgt / 1e3)
        / libm::cos(z);
    let trpw = 0.002277 * (1255.0 / temp + 0.05) * e / libm::cos(z);
    trph + trpw
}

/// The mapping where the model does not apply.
const NO_MAPPING: MappingComponents = MappingComponents {
    mh: 0.0,
    mw: 0.0,
    dm: 0.0,
    cosy: 0.0,
    y: 0.0,
};

/// Niell (1996) hydrostatic and wet mapping factors and seasonal intermediates,
/// as RTKLIB `tropmapf` evaluates them without `IERS_MODEL` (`nmf`).
///
/// `el_rad` is the elevation angle in radians, `lat_rad` is the geodetic
/// latitude in radians, `height_m` is the WGS84 ellipsoidal height in meters,
/// and `doy` is the fractional day-of-year (Jan 1 00:00:00 = 1.0). The seasonal
/// phase references day 28 and adds half a year for southern latitudes. The
/// hydrostatic mapping carries the height correction `(1/sin(el) - m) * h / 1e3`;
/// the wet mapping does not. Both factors are zero, as `tropmapf` gives them, for
/// a height outside `[-1000, 20000]` m or an elevation at or below the horizon.
pub(crate) fn niell_mapping(
    el_rad: f64,
    lat_rad: f64,
    height_m: f64,
    doy: f64,
) -> MappingComponents {
    if height_m < NIELL_GATE_LOW_M || height_m > NIELL_GATE_HI_M || el_rad <= 0.0 {
        return NO_MAPPING;
    }
    niell_mapping_ungated(el_rad, lat_rad, height_m, doy)
}

/// [`niell_mapping`] over the heights of [`extended_atmosphere`]. Both factors are zero
/// outside those heights and at or below the horizon.
pub(crate) fn extended_niell_mapping(
    el_rad: f64,
    lat_rad: f64,
    height_m: f64,
    doy: f64,
) -> MappingComponents {
    if el_rad <= 0.0 || !in_atmosphere(height_m) {
        return NO_MAPPING;
    }
    niell_mapping_ungated(el_rad, lat_rad, height_m, doy)
}

/// [`niell_mapping`] at an elevation above the horizon and any height.
fn niell_mapping_ungated(el_rad: f64, lat_rad: f64, height_m: f64, doy: f64) -> MappingComponents {
    let lat_deg = lat_rad * RAD_TO_DEG;
    // Seasonal phase: day-28 reference, plus half a year for southern latitudes.
    let y = (doy - 28.0) / DAYS_PER_JULIAN_YEAR + if lat_deg < 0.0 { 0.5 } else { 0.0 };
    let cosy = libm::cos(2.0 * PI * y);
    let alat = lat_deg.abs();

    let mut ah = [0.0f64; 3];
    let mut aw = [0.0f64; 3];
    for k in 0..3 {
        ah[k] = interpc(&COEF[k], alat) - interpc(&COEF[k + 3], alat) * cosy;
        aw[k] = interpc(&COEF[k + 6], alat);
    }

    // Height correction (km), ellipsoidal height, applied to hydrostatic only.
    let dm = (1.0 / libm::sin(el_rad) - mapf(el_rad, AHT[0], AHT[1], AHT[2])) * height_m / 1e3;
    let mh = mapf(el_rad, ah[0], ah[1], ah[2]) + dm;
    let mw = mapf(el_rad, aw[0], aw[1], aw[2]);

    MappingComponents {
        mh,
        mw,
        dm,
        cosy,
        y,
    }
}

/// Full slant tropospheric delay (meters) with every intermediate.
///
/// `el_rad`, `lat_rad`, and `lon_rad` are radians; `height_m` is the WGS84
/// ellipsoidal height in meters; `pressure_hpa`/`temperature_k`/
/// `relative_humidity` are the surface meteorology; `doy` is the fractional
/// day-of-year. Longitude is accepted for signature symmetry with the geometry
/// boundary but does not enter the delay.
///
/// Validity gates (permissive: out-of-range returns all-zero with `slant_m = 0`):
/// elevation `el_rad <= 0` yields zero, and a Met-path height outside
/// `[-100, 1e4]` meters yields zero. Inside the gates the possibly-negative
/// ellipsoidal height flows through with its sign. The slant combination is the
/// hydrostatic term first: `zhd_m * mh + zwd_m * mw`.
#[allow(clippy::manual_range_contains)]
pub(crate) fn slant_components(
    el_rad: f64,
    receiver: Wgs84Geodetic,
    pressure_hpa: f64,
    temperature_k: f64,
    relative_humidity: f64,
    doy: f64,
) -> SlantComponents {
    // Longitude does not enter the delay; the geodetic carries it for the
    // shared receiver-position type but only latitude and height are read here.
    let Wgs84Geodetic {
        lat_rad,
        lon_rad: _,
        height_m,
    } = receiver;
    if el_rad <= 0.0 || height_m < MET_GATE_LOW_M || height_m > MET_GATE_HI_M {
        return SlantComponents {
            e: 0.0,
            zhd_m: 0.0,
            zwd_m: 0.0,
            mh: 0.0,
            mw: 0.0,
            dm: 0.0,
            cosy: 0.0,
            y: 0.0,
            slant_m: 0.0,
        };
    }

    let z = zenith_delays(
        pressure_hpa,
        temperature_k,
        relative_humidity,
        lat_rad,
        height_m,
    );
    let m = niell_mapping(el_rad, lat_rad, height_m, doy);
    let slant_m = z.zhd_m * m.mh + z.zwd_m * m.mw;

    SlantComponents {
        e: z.e,
        zhd_m: z.zhd_m,
        zwd_m: z.zwd_m,
        mh: m.mh,
        mw: m.mw,
        dm: m.dm,
        cosy: m.cosy,
        y: m.y,
        slant_m,
    }
}
