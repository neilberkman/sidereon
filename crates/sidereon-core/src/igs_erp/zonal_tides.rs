//! Long-period zonal Earth tide corrections to UT1, excess LOD, and Earth
//! rotation rate (IERS Conventions (2010), Chapter 8, Table 8.1).
//!
//! This module is a derived work of the IERS Conventions (2010) reference
//! routines `RG_ZONT2.F` (revision 2011-12-20, including the 365.26-day `DLOD`
//! sine correction) and `FUNDARG.F` (revision 2010-02-25), reproduced in Rust.
//!
//! How this derived work is based upon and differs from the original Software:
//!
//! * [`lunisolar_fundamental_arguments`] translates `FUNDARG.F` (Simon et al.
//!   1994 lunisolar arguments `l, l', F, D, Omega` in radians) statement for
//!   statement, preserving polynomial nesting and arcsecond modulus arithmetic.
//! * [`zonal_tide_ut1s_correction`] translates the full 62-term `RG_ZONT2.F`
//!   series (periods from 5.64 days to 18.6 years, defining `UT1 - UT1S`,
//!   `LOD - LODS`, and `Omega - OmegaS`).
//! * [`zonal_tide_ut1r_correction`] evaluates the first 41 terms of Table 8.1
//!   (periods shorter than 35 days, 5.64 to 34.85 days, defining `UT1 - UT1R`,
//!   `LOD - LODR`, and `Omega - OmegaR` as used in regularized IGS ERP
//!   `UT1R`/`LODR` products).
//! * Non-finite inputs return [`ErpError::InvalidInput`] rather than propagating
//!   NaN or infinity, and portable `libm` sine/cosine routines are used.
//! * All routine names have been changed from the IERS originals per clause
//!   3(c) of the IERS Conventions Software License.
//!
//! This Sidereon derived work is neither distributed by nor endorsed by the
//! IERS Conventions Center.
//!
//! IERS Conventions Software License: permission is granted to use this
//! software for any purpose, including commercial applications, free of charge,
//! and to distribute derived works subject to its conditions. The intact
//! notice ships as `IERS-CONVENTIONS-SOFTWARE-LICENSE.txt`. Results obtained
//! with this software acknowledge use of the IERS Conventions software.

use super::ErpError;

/// Arcseconds to radians (`DAS2R` in IERS `FUNDARG.F`).
const DAS2R: f64 = 4.848_136_811_095_36e-6;
/// Arcseconds in a full circle (`TURNAS` in IERS `FUNDARG.F`).
const TURNAS: f64 = 1_296_000.0;
/// `2 * pi` (`D2PI` in IERS `RG_ZONT2.F`).
const D2PI: f64 = core::f64::consts::TAU;

/// Number of short-period terms (periods < 35 days: 5.64 to 34.85 days)
/// defining `UT1 - UT1R`, `LOD - LODR`, and `Omega - OmegaR`.
pub const UT1R_TERM_COUNT: usize = 41;

/// Total number of terms in IERS Conventions (2010) Table 8.1 (5.64 days to
/// 18.6 years), defining `UT1 - UT1S`, `LOD - LODS`, and `Omega - OmegaS`.
pub const UT1S_TERM_COUNT: usize = 62;

/// Effect of zonal Earth tides on Earth rotation at one epoch.
///
/// To restore full (non-regularized) Earth rotation parameters from a
/// tide-removed series:
/// - `UT1 = UT1R + dut1_s` (using [`zonal_tide_ut1r_correction`]) or
///   `UT1 = UT1S + dut1_s` (using [`zonal_tide_ut1s_correction`]).
/// - `LOD = LODR + dlod_s_d` or `LOD = LODS + dlod_s_d`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ZonalTideCorrection {
    /// Tidal effect on UT1 (`UT1 - UT1R` or `UT1 - UT1S`), seconds.
    pub dut1_s: f64,
    /// Tidal effect on excess length of day (`LOD - LODR` or `LOD - LODS`),
    /// seconds per day.
    pub dlod_s_d: f64,
    /// Tidal effect on Earth's rotational speed (`Omega - OmegaR` or
    /// `Omega - OmegaS`), radians per second.
    pub domega_rad_s: f64,
}

#[derive(Clone, Copy)]
struct ZonalTideTerm {
    mult: [i8; 5],
    ut_sin: f64,
    ut_cos: f64,
    lod_cos: f64,
    lod_sin: f64,
    omega_cos: f64,
    omega_sin: f64,
}

/// IERS Conventions (2010) Table 8.1 (`RG_ZONT2.F`, revision 2011-12-20).
/// Rows `0..41` have periods < 35 days (`UT1R`/`LODR`); rows `0..62` cover the
/// complete table through the 18.6-year lunar nodal tide (`UT1S`/`LODS`).
#[rustfmt::skip]
const ZONAL_TIDE_TABLE: [ZonalTideTerm; UT1S_TERM_COUNT] = [
    // 1..=20
    ZonalTideTerm { mult: [ 1,  0,  2,  2,  2], ut_sin:   -0.0235, ut_cos: 0.0000, lod_cos:  0.2617, lod_sin: 0.0000, omega_cos:  -0.2209, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 2,  0,  2,  0,  1], ut_sin:   -0.0404, ut_cos: 0.0000, lod_cos:  0.3706, lod_sin: 0.0000, omega_cos:  -0.3128, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 2,  0,  2,  0,  2], ut_sin:   -0.0987, ut_cos: 0.0000, lod_cos:  0.9041, lod_sin: 0.0000, omega_cos:  -0.7630, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  2,  2,  1], ut_sin:   -0.0508, ut_cos: 0.0000, lod_cos:  0.4499, lod_sin: 0.0000, omega_cos:  -0.3797, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  2,  2,  2], ut_sin:   -0.1231, ut_cos: 0.0000, lod_cos:  1.0904, lod_sin: 0.0000, omega_cos:  -0.9203, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  0,  2,  0,  0], ut_sin:   -0.0385, ut_cos: 0.0000, lod_cos:  0.2659, lod_sin: 0.0000, omega_cos:  -0.2244, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  0,  2,  0,  1], ut_sin:   -0.4108, ut_cos: 0.0000, lod_cos:  2.8298, lod_sin: 0.0000, omega_cos:  -2.3884, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  0,  2,  0,  2], ut_sin:   -0.9926, ut_cos: 0.0000, lod_cos:  6.8291, lod_sin: 0.0000, omega_cos:  -5.7637, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 3,  0,  0,  0,  0], ut_sin:   -0.0179, ut_cos: 0.0000, lod_cos:  0.1222, lod_sin: 0.0000, omega_cos:  -0.1031, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [-1,  0,  2,  2,  1], ut_sin:   -0.0818, ut_cos: 0.0000, lod_cos:  0.5384, lod_sin: 0.0000, omega_cos:  -0.4544, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [-1,  0,  2,  2,  2], ut_sin:   -0.1974, ut_cos: 0.0000, lod_cos:  1.2978, lod_sin: 0.0000, omega_cos:  -1.0953, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  0,  0,  2,  0], ut_sin:   -0.0761, ut_cos: 0.0000, lod_cos:  0.4976, lod_sin: 0.0000, omega_cos:  -0.4200, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 2,  0,  2, -2,  2], ut_sin:    0.0216, ut_cos: 0.0000, lod_cos: -0.1060, lod_sin: 0.0000, omega_cos:   0.0895, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  1,  2,  0,  2], ut_sin:    0.0254, ut_cos: 0.0000, lod_cos: -0.1211, lod_sin: 0.0000, omega_cos:   0.1022, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  2,  0,  0], ut_sin:   -0.2989, ut_cos: 0.0000, lod_cos:  1.3804, lod_sin: 0.0000, omega_cos:  -1.1650, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  2,  0,  1], ut_sin:   -3.1873, ut_cos: 0.2010, lod_cos: 14.6890, lod_sin: 0.9266, omega_cos: -12.3974, omega_sin: -0.7820 },
    ZonalTideTerm { mult: [ 0,  0,  2,  0,  2], ut_sin:   -7.8468, ut_cos: 0.5320, lod_cos: 36.0910, lod_sin: 2.4469, omega_cos: -30.4606, omega_sin: -2.0652 },
    ZonalTideTerm { mult: [ 2,  0,  0,  0, -1], ut_sin:    0.0216, ut_cos: 0.0000, lod_cos: -0.0988, lod_sin: 0.0000, omega_cos:   0.0834, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 2,  0,  0,  0,  0], ut_sin:   -0.3384, ut_cos: 0.0000, lod_cos:  1.5433, lod_sin: 0.0000, omega_cos:  -1.3025, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 2,  0,  0,  0,  1], ut_sin:    0.0179, ut_cos: 0.0000, lod_cos: -0.0813, lod_sin: 0.0000, omega_cos:   0.0686, omega_sin:  0.0000 },
    // 21..=40
    ZonalTideTerm { mult: [ 0, -1,  2,  0,  2], ut_sin:   -0.0244, ut_cos: 0.0000, lod_cos:  0.1082, lod_sin: 0.0000, omega_cos:  -0.0913, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  0,  2, -1], ut_sin:    0.0470, ut_cos: 0.0000, lod_cos: -0.2004, lod_sin: 0.0000, omega_cos:   0.1692, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  0,  2,  0], ut_sin:   -0.7341, ut_cos: 0.0000, lod_cos:  3.1240, lod_sin: 0.0000, omega_cos:  -2.6367, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  0,  2,  1], ut_sin:   -0.0526, ut_cos: 0.0000, lod_cos:  0.2235, lod_sin: 0.0000, omega_cos:  -0.1886, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0, -1,  0,  2,  0], ut_sin:   -0.0508, ut_cos: 0.0000, lod_cos:  0.2073, lod_sin: 0.0000, omega_cos:  -0.1749, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  0,  2, -2,  1], ut_sin:    0.0498, ut_cos: 0.0000, lod_cos: -0.1312, lod_sin: 0.0000, omega_cos:   0.1107, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  0,  2, -2,  2], ut_sin:    0.1006, ut_cos: 0.0000, lod_cos: -0.2640, lod_sin: 0.0000, omega_cos:   0.2228, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  1,  0,  0,  0], ut_sin:    0.0395, ut_cos: 0.0000, lod_cos: -0.0968, lod_sin: 0.0000, omega_cos:   0.0817, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [-1,  0,  2,  0,  0], ut_sin:    0.0470, ut_cos: 0.0000, lod_cos: -0.1099, lod_sin: 0.0000, omega_cos:   0.0927, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [-1,  0,  2,  0,  1], ut_sin:    0.1767, ut_cos: 0.0000, lod_cos: -0.4115, lod_sin: 0.0000, omega_cos:   0.3473, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [-1,  0,  2,  0,  2], ut_sin:    0.4352, ut_cos: 0.0000, lod_cos: -1.0093, lod_sin: 0.0000, omega_cos:   0.8519, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  0,  0,  0, -1], ut_sin:    0.5339, ut_cos: 0.0000, lod_cos: -1.2224, lod_sin: 0.0000, omega_cos:   1.0317, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  0,  0,  0,  0], ut_sin:   -8.4046, ut_cos: 0.2500, lod_cos: 19.1647, lod_sin: 0.5701, omega_cos: -16.1749, omega_sin: -0.4811 },
    ZonalTideTerm { mult: [ 1,  0,  0,  0,  1], ut_sin:    0.5443, ut_cos: 0.0000, lod_cos: -1.2360, lod_sin: 0.0000, omega_cos:   1.0432, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  0,  1,  0], ut_sin:    0.0470, ut_cos: 0.0000, lod_cos: -0.1000, lod_sin: 0.0000, omega_cos:   0.0844, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1, -1,  0,  0,  0], ut_sin:   -0.0555, ut_cos: 0.0000, lod_cos:  0.1169, lod_sin: 0.0000, omega_cos:  -0.0987, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [-1,  0,  0,  2, -1], ut_sin:    0.1175, ut_cos: 0.0000, lod_cos: -0.2332, lod_sin: 0.0000, omega_cos:   0.1968, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [-1,  0,  0,  2,  0], ut_sin:   -1.8236, ut_cos: 0.0000, lod_cos:  3.6018, lod_sin: 0.0000, omega_cos:  -3.0399, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [-1,  0,  0,  2,  1], ut_sin:    0.1316, ut_cos: 0.0000, lod_cos: -0.2587, lod_sin: 0.0000, omega_cos:   0.2183, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  0, -2,  2, -1], ut_sin:    0.0179, ut_cos: 0.0000, lod_cos: -0.0344, lod_sin: 0.0000, omega_cos:   0.0290, omega_sin:  0.0000 },
    // 41 (last UT1R term, period 34.85 days)
    ZonalTideTerm { mult: [-1, -1,  0,  2,  0], ut_sin:   -0.0855, ut_cos: 0.0000, lod_cos:  0.1542, lod_sin: 0.0000, omega_cos:  -0.1302, omega_sin:  0.0000 },
    // 42..=62 (long-period terms > 35 days, included in UT1S/LODS only)
    ZonalTideTerm { mult: [ 0,  2,  2, -2,  2], ut_sin:   -0.0573, ut_cos: 0.0000, lod_cos:  0.0395, lod_sin: 0.0000, omega_cos:  -0.0333, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  1,  2, -2,  1], ut_sin:    0.0329, ut_cos: 0.0000, lod_cos: -0.0173, lod_sin: 0.0000, omega_cos:   0.0146, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  1,  2, -2,  2], ut_sin:   -1.8847, ut_cos: 0.0000, lod_cos:  0.9726, lod_sin: 0.0000, omega_cos:  -0.8209, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  2, -2,  0], ut_sin:    0.2510, ut_cos: 0.0000, lod_cos: -0.0910, lod_sin: 0.0000, omega_cos:   0.0768, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  2, -2,  1], ut_sin:    1.1703, ut_cos: 0.0000, lod_cos: -0.4135, lod_sin: 0.0000, omega_cos:   0.3490, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  2, -2,  2], ut_sin:  -49.7174, ut_cos: 0.4330, lod_cos: 17.1056, lod_sin: 0.1490, omega_cos: -14.4370, omega_sin: -0.1257 },
    ZonalTideTerm { mult: [ 0,  2,  0,  0,  0], ut_sin:   -0.1936, ut_cos: 0.0000, lod_cos:  0.0666, lod_sin: 0.0000, omega_cos:  -0.0562, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 2,  0,  0, -2, -1], ut_sin:    0.0489, ut_cos: 0.0000, lod_cos: -0.0154, lod_sin: 0.0000, omega_cos:   0.0130, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 2,  0,  0, -2,  0], ut_sin:   -0.5471, ut_cos: 0.0000, lod_cos:  0.1670, lod_sin: 0.0000, omega_cos:  -0.1409, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 2,  0,  0, -2,  1], ut_sin:    0.0367, ut_cos: 0.0000, lod_cos: -0.0108, lod_sin: 0.0000, omega_cos:   0.0092, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0, -1,  2, -2,  1], ut_sin:   -0.0451, ut_cos: 0.0000, lod_cos:  0.0082, lod_sin: 0.0000, omega_cos:  -0.0069, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  1,  0,  0, -1], ut_sin:    0.0921, ut_cos: 0.0000, lod_cos: -0.0167, lod_sin: 0.0000, omega_cos:   0.0141, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0, -1,  2, -2,  2], ut_sin:    0.8281, ut_cos: 0.0000, lod_cos: -0.1425, lod_sin: 0.0000, omega_cos:   0.1202, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  1,  0,  0,  0], ut_sin:  -15.8887, ut_cos: 0.1530, lod_cos:  2.7332, lod_sin: 0.0263, omega_cos:  -2.3068, omega_sin: -0.0222 },
    ZonalTideTerm { mult: [ 0,  1,  0,  0,  1], ut_sin:   -0.1382, ut_cos: 0.0000, lod_cos:  0.0225, lod_sin: 0.0000, omega_cos:  -0.0190, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 1,  0,  0, -1,  0], ut_sin:    0.0348, ut_cos: 0.0000, lod_cos: -0.0053, lod_sin: 0.0000, omega_cos:   0.0045, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 2,  0, -2,  0,  0], ut_sin:   -0.1372, ut_cos: 0.0000, lod_cos: -0.0079, lod_sin: 0.0000, omega_cos:   0.0066, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [-2,  0,  2,  0,  1], ut_sin:    0.4211, ut_cos: 0.0000, lod_cos: -0.0203, lod_sin: 0.0000, omega_cos:   0.0171, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [-1,  1,  0,  1,  0], ut_sin:   -0.0404, ut_cos: 0.0000, lod_cos:  0.0008, lod_sin: 0.0000, omega_cos:  -0.0007, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  0,  0,  2], ut_sin:    7.8998, ut_cos: 0.0000, lod_cos:  0.1460, lod_sin: 0.0000, omega_cos:  -0.1232, omega_sin:  0.0000 },
    ZonalTideTerm { mult: [ 0,  0,  0,  0,  1], ut_sin: -1617.2681, ut_cos: 0.0000, lod_cos: -14.9471, lod_sin: 0.0000, omega_cos:  12.6153, omega_sin:  0.0000 },
];

/// Computes the IERS Conventions (2010) Simon et al. (1994) lunisolar
/// fundamental arguments `[l, l', F, D, Omega]` in radians at `t_jc`
/// (TT Julian centuries since J2000).
///
/// Matches IERS `FUNDARG.F` (revision 2010-02-25) bit for bit.
///
/// ```
/// use sidereon_core::igs_erp::lunisolar_fundamental_arguments;
///
/// // IERS FUNDARG.F test epoch (MJD 54465 TT):
/// let args = lunisolar_fundamental_arguments(0.07995893223819302).unwrap();
/// assert!((args[0] - 2.2911875126121455).abs() < 1e-14);
/// assert!((args[4] - (-0.5167379217231802)).abs() < 1e-14);
/// ```
pub fn lunisolar_fundamental_arguments(t_jc: f64) -> Result<[f64; 5], ErpError> {
    if !t_jc.is_finite() {
        return Err(ErpError::InvalidInput {
            field: "t_jc",
            reason: "TT Julian centuries since J2000 must be finite",
        });
    }
    let l_as = 485_868.249_036
        + t_jc
            * (1_717_915_923.217_8
                + t_jc * (31.879_2 + t_jc * (0.051_635 + t_jc * (-0.000_244_70))));
    let lp_as = 1_287_104.793_05
        + t_jc
            * (129_596_581.048_1 + t_jc * (-0.553_2 + t_jc * (0.000_136 + t_jc * (-0.000_011_49))));
    let f_as = 335_779.526_232
        + t_jc
            * (1_739_527_262.847_8
                + t_jc * (-12.751_2 + t_jc * (-0.001_037 + t_jc * 0.000_004_17)));
    let d_as = 1_072_260.703_69
        + t_jc
            * (1_602_961_601.209_0
                + t_jc * (-6.370_6 + t_jc * (0.006_593 + t_jc * (-0.000_031_69))));
    let om_as = 450_160.398_036
        + t_jc
            * (-6_962_890.543_1 + t_jc * (7.472_2 + t_jc * (0.007_702 + t_jc * (-0.000_059_39))));
    if !l_as.is_finite()
        || !lp_as.is_finite()
        || !f_as.is_finite()
        || !d_as.is_finite()
        || !om_as.is_finite()
    {
        return Err(ErpError::InvalidInput {
            field: "t_jc",
            reason: "TT Julian centuries overflows fundamental argument polynomial",
        });
    }
    let l = (l_as % TURNAS) * DAS2R;
    let lp = (lp_as % TURNAS) * DAS2R;
    let f = (f_as % TURNAS) * DAS2R;
    let d = (d_as % TURNAS) * DAS2R;
    let om = (om_as % TURNAS) * DAS2R;
    if !l.is_finite() || !lp.is_finite() || !f.is_finite() || !d.is_finite() || !om.is_finite() {
        return Err(ErpError::InvalidInput {
            field: "t_jc",
            reason: "fundamental arguments are not finite",
        });
    }
    Ok([l, lp, f, d, om])
}

/// Evaluates the short-period zonal Earth tide correction (`UT1 - UT1R`,
/// `LOD - LODR`, `Omega - OmegaR`) using the first 41 terms (periods < 35 days)
/// of IERS Conventions (2010) Table 8.1 (`RG_ZONT2.F`) at `t_jc`
/// (TT Julian centuries since J2000).
///
/// Add `dut1_s` to `UT1R` to restore `UT1`, and add `dlod_s_d` to `LODR` to
/// restore `LOD`.
pub fn zonal_tide_ut1r_correction(t_jc: f64) -> Result<ZonalTideCorrection, ErpError> {
    eval_zonal_terms(t_jc, UT1R_TERM_COUNT)
}

/// Evaluates the full 62-term zonal Earth tide correction (`UT1 - UT1S`,
/// `LOD - LODS`, `Omega - OmegaS`, periods 5.64 days to 18.6 years) of IERS
/// Conventions (2010) Table 8.1 (`RG_ZONT2.F`, revision 2011-12-20) at `t_jc`
/// (TT Julian centuries since J2000).
///
/// Add `dut1_s` to `UT1S` to restore `UT1`, and add `dlod_s_d` to `LODS` to
/// restore `LOD`.
///
/// ```
/// use sidereon_core::igs_erp::zonal_tide_ut1s_correction;
///
/// // IERS RG_ZONT2.F published test case (MJD 54465 TT):
/// let corr = zonal_tide_ut1s_correction(0.07995893223819302).unwrap();
/// assert!((corr.dut1_s - 7.983287678576557e-2).abs() < 1e-15);
/// assert!((corr.dlod_s_d - 5.035331113978199e-5).abs() < 1e-17);
/// ```
pub fn zonal_tide_ut1s_correction(t_jc: f64) -> Result<ZonalTideCorrection, ErpError> {
    eval_zonal_terms(t_jc, UT1S_TERM_COUNT)
}

fn eval_zonal_terms(t_jc: f64, term_count: usize) -> Result<ZonalTideCorrection, ErpError> {
    let [l, lp, f, d, om] = lunisolar_fundamental_arguments(t_jc)?;
    let mut dut = 0.0_f64;
    let mut dlod = 0.0_f64;
    let mut domega = 0.0_f64;

    for term in &ZONAL_TIDE_TABLE[..term_count] {
        let mut arg = (f64::from(term.mult[0]) * l
            + f64::from(term.mult[1]) * lp
            + f64::from(term.mult[2]) * f
            + f64::from(term.mult[3]) * d
            + f64::from(term.mult[4]) * om)
            % D2PI;
        if !arg.is_finite() {
            return Err(ErpError::InvalidInput {
                field: "t_jc",
                reason: "zonal tide phase argument is not finite",
            });
        }
        if arg < 0.0 {
            arg += D2PI;
        }
        let s = libm::sin(arg);
        let c = libm::cos(arg);
        dut = (dut + term.ut_sin * s) + term.ut_cos * c;
        dlod = (dlod + term.lod_cos * c) + term.lod_sin * s;
        domega = (domega + term.omega_cos * c) + term.omega_sin * s;
    }

    let dut1_s = dut * 1.0e-4;
    let dlod_s_d = dlod * 1.0e-5;
    let domega_rad_s = domega * 1.0e-14;
    if !dut1_s.is_finite() || !dlod_s_d.is_finite() || !domega_rad_s.is_finite() {
        return Err(ErpError::InvalidInput {
            field: "t_jc",
            reason: "zonal tide correction is not finite",
        });
    }

    Ok(ZonalTideCorrection {
        dut1_s,
        dlod_s_d,
        domega_rad_s,
    })
}
