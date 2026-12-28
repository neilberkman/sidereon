//! NRLMSISE-00 empirical neutral-atmosphere model (Picone et al., 2002).
//!
//! Computes neutral number densities for He, O, N2, O2, Ar, H, N, and anomalous
//! oxygen, total mass density, exospheric temperature, and local temperature
//! from the surface to the lower exosphere (`0..=1000` km) as a function of
//! day of year, UT seconds, geodetic coordinates, local solar time, solar
//! radio flux (`F10.7` and 81-day centered `F10.7a`), and geomagnetic activity
//! (daily `Ap` or 3-hour `Ap` history).
//!
//! [`gtd7`] returns the total mass density excluding anomalous oxygen in
//! `d[5]`; [`gtd7d`] returns the effective total mass density for drag, adding
//! anomalous oxygen (`d[8]`) into `d[5]` (significant above ~500 km).
//!
//! # References
//!
//! - Picone, J. M., Hedin, A. E., Drob, D. P., and Aikin, A. C.,
//!   "NRLMSISE-00 empirical model of the atmosphere: Statistical comparisons
//!   and scientific issues," *J. Geophys. Res.*, 2002 (anomalous oxygen
//!   component and revised lower-thermosphere formulation).
//! - Hedin, A. E., "MSIS-86 thermospheric model," *J. Geophys. Res.*,
//!   1987 (spherical harmonic expansion and 3-hour magnetic-activity history
//!   weighting).
//! - US Naval Research Laboratory Fortran reference `nrlmsise00_sub.for`
//!   (`MSISE-00 01-FEB-02`), distributed by NASA GSFC SPDF/NSSDC.
//!
//! # Cubic Spline Interpolation
//!
//! Below the upper-thermosphere Bates boundary and across the mesosphere and
//! stratosphere, inverse temperature `y(x) = 1 / T(z)` is interpolated across
//! strictly increasing normalized geopotential knots `x_0 < x_1 < ... < x_n`
//! by a `C^2` piecewise cubic polynomial `S(x)` with second derivatives
//! `m_i = S''(x_i)`. Continuity of `S'` at the interior knots gives, with
//! `h_i = x_{i+1} - x_i` and `d_i = (y_{i+1} - y_i) / h_i`,
//!
//! ```text
//! h_{i-1} m_{i-1} + 2 (h_{i-1} + h_i) m_i + h_i m_{i+1} = 6 (d_i - d_{i-1}),
//! ```
//!
//! closed at each end by a zero second derivative or by a given slope `s`
//! (`2 m_0 + m_1 = 6 (d_0 - s) / h_0` on the left and
//! `m_{n-1} + 2 m_n = 6 (s - d_{n-1}) / h_{n-1}` on the right). On the interval
//! that contains `x`, with `p = (x_{k+1} - x) / h_k` and `r = (x - x_k) / h_k`,
//!
//! ```text
//! S(x) = p y_k + r y_{k+1} + ((p^3 - p) m_k + (r^3 - r) m_{k+1}) h_k^2 / 6.
//! ```
//!
//! Hydrostatic integration sums the antiderivative of this expression from
//! `x_0` to `x`, interval by interval.
//!
//! # Rounding
//!
//! Every sum and product runs in the order of the Fortran source, so the nine
//! densities and two temperatures equal that source compiled in double
//! precision, without fused operations and with the elementary functions of
//! `libm`, bit for bit. [`gtd7`] lists the inputs that are refused, and the
//! inputs whose Fortran result depends on an earlier call.

mod tables;

use crate::astro::constants::time::{SECONDS_PER_DAY, SECONDS_PER_HOUR};
use crate::astro::math::{fast_math, powi};
use tables::{PAVGM, PD, PDL, PDM, PMA, PS, PT, PTL, PTM};

/// Magnetic-activity history (the `ap_a` array), used when switch 9 is -1.
///
/// Elements: daily AP; 3 hr AP for current time; 3 hr AP at -3/-6/-9 hr;
/// average of eight 3 hr indices from 12 to 33 hr prior; average of eight from
/// 36 to 57 hr prior.
pub type ApArray = [f64; 7];

/// Documented upper bound of the NRLMSISE-00 altitude domain (km).
///
/// The model spans the surface to the lower exosphere; above this the profile
/// is an extrapolation rather than a fit, so the API rejects it.
pub const MAX_ALTITUDE_KM: f64 = 1000.0;

/// Error returned when an evaluation cannot be performed for the requested
/// inputs or switch configuration.
///
/// The model itself is total: it will emit a number for any input. These
/// variants guard the API boundary so a misconfigured call surfaces a typed
/// failure instead of a plausible-but-wrong or non-finite result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AtmosphereError {
    /// Switch 9 is set to -1 (Ap-history mode) but [`NrlmsiseInput::ap_array`]
    /// was not supplied. There is no defensible default Ap history, so the call
    /// is rejected rather than silently substituting zeros.
    #[error("ap_array is required when switch 9 is -1 (Ap-history mode)")]
    MissingApArray,
    /// A model input was not finite (NaN or infinity). The offending field name
    /// is carried for diagnostics.
    #[error("non-finite input: {0}")]
    NonFiniteInput(&'static str),
    /// A model input was outside the documented valid domain, or the model
    /// could not produce finite densities and temperatures for it.
    #[error("input out of domain: {0}")]
    OutOfDomain(&'static str),
}

/// Inputs to the neutral-atmosphere evaluation.
#[derive(Debug, Clone, Copy)]
pub struct NrlmsiseInput {
    /// Year (ignored by the model; kept for API stability).
    pub year: i32,
    /// Day of year (1-366).
    pub doy: i32,
    /// Seconds in day (UT).
    pub sec: f64,
    /// Geodetic altitude (km).
    pub alt: f64,
    /// Geodetic latitude (deg).
    pub g_lat: f64,
    /// Geodetic longitude (deg).
    pub g_long: f64,
    /// Local apparent solar time (hours); for consistency use
    /// `sec/3600 + g_long/15`.
    pub lst: f64,
    /// 81-day average of F10.7 flux (centered on `doy`).
    pub f107a: f64,
    /// Daily F10.7 flux for the previous day.
    pub f107: f64,
    /// Daily magnetic Ap index.
    pub ap: f64,
    /// Optional Ap history; required when switch 9 is set to -1.
    pub ap_array: Option<ApArray>,
}

/// Outputs of the neutral-atmosphere evaluation.
///
/// `d` holds number densities (He, O, N2, O2, Ar, _total_, H, N, anomalous O);
/// index 5 is the total mass density. `t[0]` is exospheric temperature, `t[1]`
/// is temperature at altitude. Units follow the switch-0 flag: with metric
/// output, densities are m^-3, total mass density is kg/m^3; otherwise cm^-3
/// and g/cm^3.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NrlmsiseOutput {
    /// Densities: He, O, N2, O2, Ar, total mass density, H, N, anomalous O.
    pub d: [f64; 9],
    /// Temperatures: exospheric, at altitude.
    pub t: [f64; 2],
}

impl NrlmsiseOutput {
    /// Total mass density (`d[5]`).
    pub fn density(&self) -> f64 {
        self.d[5]
    }

    /// Exospheric temperature (`t[0]`).
    pub fn temperature_exo(&self) -> f64 {
        self.t[0]
    }

    /// Temperature at the requested altitude (`t[1]`).
    pub fn temperature_alt(&self) -> f64 {
        self.t[1]
    }
}

/// Variation switches (`TSELEC` / `METERS`).
///
/// `switches[0]` selects metric output (m/kg) when nonzero; entries `1..=23`
/// enable individual variations (`0` off, `1` on, `2` main effects off but
/// cross terms on). Entry 9 set to `-1` selects Ap-history mode and requires
/// [`NrlmsiseInput::ap_array`].
#[derive(Debug, Clone, Copy)]
pub struct Flags {
    /// Caller-set variation switches.
    pub switches: [i32; 24],
    #[allow(dead_code)]
    sw: [f64; 24],
    #[allow(dead_code)]
    swc: [f64; 24],
}

impl Flags {
    /// Build flags from a raw switch vector, deriving the internal `sw`/`swc`.
    pub fn new(switches: [i32; 24]) -> Self {
        let (sw, swc) = derive_switches(&switches);
        Self { switches, sw, swc }
    }

    /// Reference standard flags: CGS output, all variations on (the
    /// configuration of the published NRL test driver `nrlmsise00_driver.for`).
    pub fn standard() -> Self {
        let mut switches = [1; 24];
        switches[0] = 0;
        Self::new(switches)
    }

    /// All variations on with metric (m/kg) output.
    pub fn metric() -> Self {
        Self::new([1; 24])
    }
}

/// Local apparent solar time (hours) in `[0, 24)` from UT seconds and
/// longitude (deg), matching `STL = SEC/3600 + GLONG/15` wrapped modulo 24 h.
pub fn local_solar_time(sec: f64, g_long: f64) -> f64 {
    if !sec.is_finite() || !g_long.is_finite() {
        return f64::NAN;
    }
    const SECONDS_PER_DEGREE: f64 = 240.0;

    let sec_r = libm::fmod(sec, SECONDS_PER_DAY);
    let lon_r = libm::fmod(g_long, 360.0);
    let lon_s = lon_r * SECONDS_PER_DEGREE;
    let lon_e = libm::fma(lon_r, SECONDS_PER_DEGREE, -lon_s);

    let (sum_hi, sum_e) = fast_math::two_sum(sec_r, lon_s);
    let (mut hi, mut lo) = fast_math::two_sum(sum_hi, sum_e + lon_e);

    for _ in 0..2 {
        if hi < 0.0 || (hi == 0.0 && lo < 0.0) {
            let (s, e) = fast_math::two_sum(hi, SECONDS_PER_DAY);
            (hi, lo) = fast_math::two_sum(s, lo + e);
        } else if hi > SECONDS_PER_DAY || (hi == SECONDS_PER_DAY && lo >= 0.0) {
            let (s, e) = fast_math::two_sum(hi, -SECONDS_PER_DAY);
            (hi, lo) = fast_math::two_sum(s, lo + e);
        } else {
            break;
        }
    }

    let q = hi / SECONDS_PER_HOUR;
    let rem = libm::fma(-q, SECONDS_PER_HOUR, hi) + lo;
    let hours = q + rem / SECONDS_PER_HOUR;
    if hours >= 24.0 || hours == 0.0 {
        0.0
    } else {
        hours
    }
}

/// Default daily F10.7 solar-radio flux (previous day), solar flux units.
///
/// Matches the published NRLMSISE-00 test driver (`nrlmsise00_driver.for`)
/// standard input. It is not the flux of any day: the density at 400 km changes by
/// factors between a quiet and an active Sun, so a caller states it to use it.
pub const DEFAULT_F107: f64 = 150.0;

/// Default 81-day centred average F10.7 solar-radio flux, solar flux units.
///
/// This is also the model's own reference baseline: the `globe7` flux term is
/// centred on `f107a - 150.0`, so 150 is the neutral value. Matches the
/// published NRLMSISE-00 test driver standard input.
pub const DEFAULT_F107A: f64 = 150.0;

/// Default daily magnetic Ap index (dimensionless).
///
/// Published NRLMSISE-00 test driver standard input representing quiet
/// geomagnetic conditions.
pub const DEFAULT_AP: f64 = 4.0;

// Model constants from `nrlmsise00_sub.for` (Picone et al., 2002; Hedin, 1987).
const DGTR: f64 = 1.74533e-2;
const DR: f64 = 1.72142e-2;
const HR: f64 = 0.2618;
const SR: f64 = 7.2722e-5;
const RGAS: f64 = 831.4;
const AMU_G: f64 = 1.66e-24;
const ZMIX: f64 = 62.5;
const ZN2: [f64; 4] = [72.5, 55.0, 45.0, 32.5];
const ZN3: [f64; 5] = [32.5, 20.0, 15.0, 10.0, 0.0];
const ALTL: [f64; 8] = [200.0, 300.0, 160.0, 250.0, 240.0, 450.0, 320.0, 450.0];
const ALPHA: [f64; 9] = [-0.38, 0.0, 0.0, 0.0, 0.17, 0.0, -0.38, 0.0, 0.0];

/// Derive main (`sw`) and cross-term (`swc`) switch arrays from caller
/// switches, following `TSELEC` in `nrlmsise00_sub.for`.
fn derive_switches(switches: &[i32; 24]) -> ([f64; 24], [f64; 24]) {
    let mut sw = [0.0; 24];
    let mut swc = [0.0; 24];
    for i in 1..24 {
        let s = switches[i];
        sw[i] = f64::from(s % 2);
        swc[i] = if s == 1 || s == -1 || s == 2 || s == -2 {
            1.0
        } else {
            0.0
        };
    }
    (sw, swc)
}

/// Latitude-dependent surface gravity (`cm/s^2`) and effective Earth radius
/// (`km`), matching `GLATF` in `nrlmsise00_sub.for`.
#[inline]
fn glatf(lat_deg: f64) -> (f64, f64) {
    let c2 = libm::cos(2.0 * DGTR * lat_deg);
    let gv = 980.616 * (1.0 - 0.0026373 * c2);
    let reff = 2.0 * gv / (3.085462e-6 + 2.27e-9 * c2) * 1.0e-5;
    (gv, reff)
}

/// Geopotential altitude difference from reference height `zl` (km).
#[inline]
fn zeta(zz: f64, zl: f64, re: f64) -> f64 {
    (zz - zl) * (re + zl) / (re + zz)
}

/// Scale height (km) at altitude `alt` (km), molecular mass `xm` (g/mol), and
/// temperature `temp` (K), matching `SCALH` in `nrlmsise00_sub.for`.
#[inline]
fn scalh(alt: f64, xm: f64, temp: f64, gsurf: f64, re: f64) -> f64 {
    let f = 1.0 + alt / re;
    let g = gsurf / (f * f);
    RGAS * temp / (g * xm)
}

/// Chemistry/dissociation correction factor (`CCOR` in `nrlmsise00_sub.for`).
#[inline]
fn ccor(alt: f64, r: f64, h1: f64, zh: f64) -> f64 {
    let e = (alt - zh) / h1;
    let c = if e > 70.0 {
        0.0
    } else if e < -70.0 {
        r
    } else {
        let ex = libm::exp(e);
        r / (1.0 + ex)
    };
    libm::exp(c)
}

/// Two-scale-height chemistry/dissociation correction (`CCOR2` in
/// `nrlmsise00_sub.for`).
#[inline]
fn ccor2(alt: f64, r: f64, h1: f64, zh: f64, h2: f64) -> f64 {
    let e1 = (alt - zh) / h1;
    let e2 = (alt - zh) / h2;
    let c = if e1 > 70.0 || e2 > 70.0 {
        0.0
    } else if e1 < -70.0 && e2 < -70.0 {
        r
    } else {
        let ex1 = libm::exp(e1);
        let ex2 = libm::exp(e2);
        r / (1.0 + 0.5 * (ex1 + ex2))
    };
    libm::exp(c)
}

/// Turbopause root-mean density transition (`DNET` in `nrlmsise00_sub.for`).
#[inline]
fn dnet(mut dd: f64, dm: f64, zhm: f64, xmm: f64, xm: f64) -> f64 {
    let a = zhm / (xmm - xm);
    if !(dm > 0.0 && dd > 0.0) {
        if dd == 0.0 && dm == 0.0 {
            dd = 1.0;
        }
        if dm == 0.0 {
            return dd;
        }
        if dd == 0.0 {
            return dm;
        }
    }
    let ylog = a * libm::log(dm / dd);
    if ylog < -10.0 {
        dd
    } else if ylog > 10.0 {
        dm
    } else {
        dd * libm::pow(1.0 + libm::exp(ylog), 1.0 / a)
    }
}

/// Endpoint derivative boundary condition for [`CubicSpline`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum SplineEndCondition {
    /// Natural end: zero second derivative (`S'' = 0`).
    #[cfg_attr(not(test), allow(dead_code))]
    Natural,
    /// Clamped end: prescribed first derivative (`S' = slope`).
    Clamped(f64),
}

/// `C^2` piecewise cubic spline over `N` strictly increasing knots.
///
/// Stores the knots, the values at the knots, and the second derivatives at
/// the knots (`moments`). The order of operations in every method fixes the
/// rounding of its result, so an algebraically equal rewrite can change bits.
#[derive(Debug, Clone, Copy)]
struct CubicSpline<const N: usize> {
    knots: [f64; N],
    values: [f64; N],
    moments: [f64; N],
}

impl<const N: usize> CubicSpline<N> {
    /// Build a cubic spline through `(knots[i], values[i])` with the given
    /// left and right endpoint boundary conditions.
    ///
    /// Solves the tridiagonal system for the second derivatives by forward
    /// elimination and back substitution. The order of operations fixes the
    /// rounding.
    fn new(
        knots: [f64; N],
        values: [f64; N],
        left: SplineEndCondition,
        right: SplineEndCondition,
    ) -> Self {
        assert!(N >= 2, "cubic spline requires at least two knots");
        let last = N - 1;

        let mut slope = [0.0; N];
        for i in 0..last {
            slope[i] = (values[i + 1] - values[i]) / (knots[i + 1] - knots[i]);
        }

        // Elimination leaves `moments[i] = factor[i] * moments[i + 1] + offset[i]`.
        let mut factor = [0.0; N];
        let mut offset = [0.0; N];
        if let SplineEndCondition::Clamped(end_slope) = left {
            factor[0] = -0.5;
            offset[0] = (3.0 / (knots[1] - knots[0])) * (slope[0] - end_slope);
        }
        for i in 1..last {
            let span = knots[i + 1] - knots[i - 1];
            let t = (knots[i] - knots[i - 1]) / span;
            let pivot = t * factor[i - 1] + 2.0;
            factor[i] = (t - 1.0) / pivot;
            offset[i] = ((6.0 * (slope[i] - slope[i - 1])) / span - t * offset[i - 1]) / pivot;
        }

        let (weight, rhs) = match right {
            SplineEndCondition::Natural => (0.0, 0.0),
            SplineEndCondition::Clamped(end_slope) => (
                0.5,
                (3.0 / (knots[last] - knots[last - 1])) * (end_slope - slope[last - 1]),
            ),
        };

        let mut moments = [0.0; N];
        moments[last] = (rhs - weight * offset[last - 1]) / (weight * factor[last - 1] + 1.0);
        for i in (0..last).rev() {
            moments[i] = factor[i] * moments[i + 1] + offset[i];
        }

        Self {
            knots,
            values,
            moments,
        }
    }

    /// Interval index `k` in `0..N - 1` containing `x` (clamped to the outer
    /// intervals outside `[knots[0], knots[N - 1]]`).
    fn interval_for(&self, x: f64) -> usize {
        let mut k = 0;
        while k + 1 < N - 1 && x >= self.knots[k + 1] {
            k += 1;
        }
        k
    }

    /// Evaluate the spline `S(x)`.
    ///
    /// Adds the cubic correction to the linear interpolant of the interval.
    /// The order of operations fixes the rounding.
    fn evaluate(&self, x: f64) -> f64 {
        let k = self.interval_for(x);
        let h = self.knots[k + 1] - self.knots[k];
        let p = (self.knots[k + 1] - x) / h;
        let r = (x - self.knots[k]) / h;

        let linear = p * self.values[k] + r * self.values[k + 1];
        let cubic = (p * p * p - p) * self.moments[k] + (r * r * r - r) * self.moments[k + 1];
        linear + ((cubic * h) * h) / 6.0
    }

    /// Evaluate the definite integral of `S` from `knots[0]` to `x`.
    ///
    /// Sums the intervals from the first knot upwards. The last interval
    /// extends past `knots[N - 1]`; the result is zero for `x <= knots[0]`.
    /// The order of operations fixes the rounding.
    fn integrate_from_start(&self, x: f64) -> f64 {
        let mut sum = 0.0;
        for k in 0..N - 1 {
            if x <= self.knots[k] {
                break;
            }
            let end = if k == N - 2 {
                x
            } else {
                x.min(self.knots[k + 1])
            };
            let h = self.knots[k + 1] - self.knots[k];
            let p = (self.knots[k + 1] - end) / h;
            let r = (end - self.knots[k]) / h;
            let p2 = p * p;
            let r2 = r * r;

            let linear = ((1.0 - p2) * self.values[k]) / 2.0 + (r2 * self.values[k + 1]) / 2.0;
            let cubic = (-(1.0 + p2 * p2) / 4.0 + p2 / 2.0) * self.moments[k]
                + (r2 * r2 / 4.0 - r2 / 2.0) * self.moments[k + 1];
            sum += (linear + ((cubic * h) * h) / 6.0) * h;
        }
        sum
    }
}

/// Treatment of the temperature between 72.5 and 123.4 km.
///
/// The Bates profile above 123.4 km rises towards the exospheric temperature
/// and never exceeds it. Below, the spline of the inverse temperature can come
/// close to zero or cross it between its nodes at 110 and 123.4 km, at high
/// latitudes and high `Ap`. The temperature then exceeds the exospheric
/// temperature, without limit, and becomes negative.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TemperatureLimit {
    /// The model as published.
    None,
    /// The exospheric temperature at the place and time replaces a temperature
    /// above it or not positive. The density is then `p m / (R T)` with the
    /// pressure `p` of the model. It has no jump, since the replacement starts
    /// where both temperatures are equal.
    Exosphere,
}

/// Upper-atmosphere Bates/spline temperature and diffusive density profile
/// (`DENSU` in `nrlmsise00_sub.for`).
#[allow(clippy::too_many_arguments)]
fn densu(
    alt: f64,
    dlb: f64,
    tinf: f64,
    tlb: f64,
    xm: f64,
    alpha: f64,
    tz: &mut f64,
    zlb: f64,
    s2: f64,
    zn1: &[f64; 5],
    tn1: &mut [f64; 5],
    tgn1: &mut [f64; 2],
    gsurf: f64,
    re: f64,
    t_max: Option<f64>,
) -> f64 {
    let za = zn1[0];
    let z = alt.max(za);
    let zg2 = zeta(z, zlb, re);
    let tt = tinf - (tinf - tlb) * libm::exp(-s2 * zg2);
    let ta = tt;
    *tz = tt;
    let mut dens = *tz;

    let lower_profile = if alt < za {
        let ratio = (re + zlb) / (re + za);
        let dta = (tinf - ta) * s2 * (ratio * ratio);
        tgn1[0] = dta;
        tn1[0] = ta;
        let z_low = alt.max(zn1[4]);
        let z1 = zn1[0];
        let z2 = zn1[4];
        let t1 = tn1[0];
        let t2 = tn1[4];
        let zg = zeta(z_low, z1, re);
        let zgdif = zeta(z2, z1, re);
        let knots: [f64; 5] = core::array::from_fn(|k| zeta(zn1[k], z1, re) / zgdif);
        let values: [f64; 5] = core::array::from_fn(|k| 1.0 / tn1[k]);
        let left_slope = -tgn1[0] / (t1 * t1) * zgdif;
        let r21 = (re + z2) / (re + z1);
        let right_slope = -tgn1[1] / (t2 * t2) * zgdif * (r21 * r21);
        let profile = CubicSpline::new(
            knots,
            values,
            SplineEndCondition::Clamped(left_slope),
            SplineEndCondition::Clamped(right_slope),
        );
        let x = zg / zgdif;
        *tz = 1.0 / profile.evaluate(x);
        // The integral of the inverse temperature, and with it the pressure,
        // stays regular where the temperature does not.
        if let Some(t_max) = t_max {
            if !(*tz > 0.0 && *tz <= t_max) {
                *tz = t_max;
            }
        }
        dens = *tz;
        Some((profile, z1, t1, zgdif, x))
    } else {
        None
    };

    if xm == 0.0 {
        return dens;
    }

    let f_lb = 1.0 + zlb / re;
    let glb = gsurf / (f_lb * f_lb);
    let gamma = xm * glb / (s2 * RGAS * tinf);
    let mut expl = libm::exp(-s2 * gamma * zg2);
    if expl > 50.0 || tt <= 0.0 {
        expl = 50.0;
    }
    let densa = dlb * libm::pow(tlb / tt, 1.0 + alpha + gamma) * expl;
    dens = densa;

    let Some((profile, z1, t1, zgdif, x)) = lower_profile else {
        return dens;
    };

    let f_z1 = 1.0 + z1 / re;
    let glb1 = gsurf / (f_z1 * f_z1);
    let gamm = xm * glb1 * zgdif / RGAS;
    let integral = profile.integrate_from_start(x);
    let mut expl_low = gamm * integral;
    if expl_low > 50.0 || *tz <= 0.0 {
        expl_low = 50.0;
    }
    dens * libm::pow(t1 / *tz, 1.0 + alpha) * libm::exp(-expl_low)
}

/// Lower-atmosphere mesosphere/stratosphere/troposphere spline temperature and
/// hydrostatic density profile (`DENSM` in `nrlmsise00_sub.for`).
#[allow(clippy::too_many_arguments)]
fn densm(
    alt: f64,
    d0: f64,
    xm: f64,
    tz: &mut f64,
    tn3: &[f64; 5],
    tgn3: &[f64; 2],
    tn2: &[f64; 4],
    tgn2: &[f64; 2],
    gsurf: f64,
    re: f64,
) -> f64 {
    let mut dens = d0;
    if alt > ZN2[0] {
        return if xm == 0.0 { *tz } else { dens };
    }

    // Stratosphere / lower mesosphere: [ZN2[3] = 32.5, ZN2[0] = 72.5] km.
    {
        let z = alt.max(ZN2[3]);
        let z1 = ZN2[0];
        let z2 = ZN2[3];
        let t1 = tn2[0];
        let t2 = tn2[3];
        let zg = zeta(z, z1, re);
        let zgdif = zeta(z2, z1, re);
        let knots: [f64; 4] = core::array::from_fn(|k| zeta(ZN2[k], z1, re) / zgdif);
        let values: [f64; 4] = core::array::from_fn(|k| 1.0 / tn2[k]);
        let left_slope = -tgn2[0] / (t1 * t1) * zgdif;
        let r21 = (re + z2) / (re + z1);
        let right_slope = -tgn2[1] / (t2 * t2) * zgdif * (r21 * r21);
        let profile = CubicSpline::new(
            knots,
            values,
            SplineEndCondition::Clamped(left_slope),
            SplineEndCondition::Clamped(right_slope),
        );
        let x = zg / zgdif;
        let y = profile.evaluate(x);
        *tz = 1.0 / y;
        if xm != 0.0 {
            let f_z1 = 1.0 + z1 / re;
            let glb = gsurf / (f_z1 * f_z1);
            let gamm = xm * glb * zgdif / RGAS;
            let integral = profile.integrate_from_start(x);
            let mut expl = gamm * integral;
            if expl > 50.0 {
                expl = 50.0;
            }
            dens = dens * (t1 / *tz) * libm::exp(-expl);
        }
    }

    if alt > ZN3[0] {
        return if xm == 0.0 { *tz } else { dens };
    }

    // Troposphere / lower stratosphere: [ZN3[4] = 0.0, ZN3[0] = 32.5] km.
    {
        let z = alt;
        let z1 = ZN3[0];
        let z2 = ZN3[4];
        let t1 = tn3[0];
        let t2 = tn3[4];
        let zg = zeta(z, z1, re);
        let zgdif = zeta(z2, z1, re);
        let knots: [f64; 5] = core::array::from_fn(|k| zeta(ZN3[k], z1, re) / zgdif);
        let values: [f64; 5] = core::array::from_fn(|k| 1.0 / tn3[k]);
        let left_slope = -tgn3[0] / (t1 * t1) * zgdif;
        let r21 = (re + z2) / (re + z1);
        let right_slope = -tgn3[1] / (t2 * t2) * zgdif * (r21 * r21);
        let profile = CubicSpline::new(
            knots,
            values,
            SplineEndCondition::Clamped(left_slope),
            SplineEndCondition::Clamped(right_slope),
        );
        let x = zg / zgdif;
        let y = profile.evaluate(x);
        *tz = 1.0 / y;
        if xm != 0.0 {
            let f_z1 = 1.0 + z1 / re;
            let glb = gsurf / (f_z1 * f_z1);
            let gamm = xm * glb * zgdif / RGAS;
            let integral = profile.integrate_from_start(x);
            let mut expl = gamm * integral;
            if expl > 50.0 {
                expl = 50.0;
            }
            dens = dens * (t1 / *tz) * libm::exp(-expl);
        }
    }

    if xm == 0.0 {
        *tz
    } else {
        dens
    }
}

/// Shared harmonic expansion workspace mirroring `COMMON/LPOLY/` in
/// `nrlmsise00_sub.for` for a single stateless model evaluation.
struct HarmonicState {
    sw: [f64; 24],
    swc: [f64; 24],
    /// Associated Legendre polynomials `PLG(1..=9, 1..=4)` in 0-based layout
    /// `plg[i - 1][j - 1]`.
    plg: [[f64; 4]; 9],
    ctloc: f64,
    stloc: f64,
    c2tloc: f64,
    s2tloc: f64,
    c3tloc: f64,
    s3tloc: f64,
    day: f64,
    df: f64,
    dfa: f64,
    apdf: f64,
    apt0: f64,
    xlong: f64,
    lat_ready: bool,
    lst_ready: bool,
}

impl HarmonicState {
    fn new(sw: [f64; 24], swc: [f64; 24]) -> Self {
        Self {
            sw,
            swc,
            plg: [[0.0; 4]; 9],
            ctloc: 0.0,
            stloc: 0.0,
            c2tloc: 0.0,
            s2tloc: 0.0,
            c3tloc: 0.0,
            s3tloc: 0.0,
            day: 0.0,
            df: 0.0,
            dfa: 0.0,
            apdf: 0.0,
            apt0: 0.0,
            xlong: 0.0,
            lat_ready: false,
            lst_ready: false,
        }
    }

    /// Upper-thermosphere spherical harmonic and geophysical expansion
    /// (`GLOBE7` in `nrlmsise00_sub.for`; Hedin, 1987).
    #[allow(clippy::too_many_arguments)]
    fn globe7(
        &mut self,
        day: f64,
        sec: f64,
        lat: f64,
        long: f64,
        tloc: f64,
        f107a: f64,
        f107: f64,
        ap: &[f64; 7],
        p: &[f64; 150],
    ) -> f64 {
        let sw = &self.sw;
        let swc = &self.swc;
        let mut t = [0.0; 14];
        let sw9 = if sw[9] < 0.0 { -1.0 } else { 1.0 };

        self.day = day;
        self.xlong = long;

        if !self.lat_ready {
            let c = libm::sin(lat * DGTR);
            let s = libm::cos(lat * DGTR);
            let c2 = c * c;
            let c4 = c2 * c2;
            let s2 = s * s;

            self.plg[1][0] = c;
            self.plg[2][0] = 0.5 * (3.0 * c2 - 1.0);
            self.plg[3][0] = 0.5 * (5.0 * c * c2 - 3.0 * c);
            self.plg[4][0] = (35.0 * c4 - 30.0 * c2 + 3.0) / 8.0;
            self.plg[5][0] = (63.0 * c2 * c2 * c - 70.0 * c2 * c + 15.0 * c) / 8.0;
            self.plg[6][0] = (11.0 * c * self.plg[5][0] - 5.0 * self.plg[4][0]) / 6.0;

            self.plg[1][1] = s;
            self.plg[2][1] = 3.0 * c * s;
            self.plg[3][1] = 1.5 * (5.0 * c2 - 1.0) * s;
            self.plg[4][1] = 2.5 * (7.0 * c2 * c - 3.0 * c) * s;
            self.plg[5][1] = 1.875 * (21.0 * c4 - 14.0 * c2 + 1.0) * s;
            self.plg[6][1] = (11.0 * c * self.plg[5][1] - 6.0 * self.plg[4][1]) / 5.0;

            self.plg[2][2] = 3.0 * s2;
            self.plg[3][2] = 15.0 * s2 * c;
            self.plg[4][2] = 7.5 * (7.0 * c2 - 1.0) * s2;
            self.plg[5][2] = 3.0 * c * self.plg[4][2] - 2.0 * self.plg[3][2];
            self.plg[6][2] = (11.0 * c * self.plg[5][2] - 7.0 * self.plg[4][2]) / 4.0;
            self.plg[7][2] = (13.0 * c * self.plg[6][2] - 8.0 * self.plg[5][2]) / 5.0;

            self.plg[3][3] = 15.0 * s2 * s;
            self.plg[4][3] = 105.0 * s2 * s * c;
            self.plg[5][3] = (9.0 * c * self.plg[4][3] - 7.0 * self.plg[3][3]) / 2.0;
            self.plg[6][3] = (11.0 * c * self.plg[5][3] - 8.0 * self.plg[4][3]) / 3.0;

            self.lat_ready = true;
        }

        if !self.lst_ready && !(sw[7] == 0.0 && sw[8] == 0.0 && sw[14] == 0.0) {
            self.stloc = libm::sin(HR * tloc);
            self.ctloc = libm::cos(HR * tloc);
            self.s2tloc = libm::sin(2.0 * HR * tloc);
            self.c2tloc = libm::cos(2.0 * HR * tloc);
            self.s3tloc = libm::sin(3.0 * HR * tloc);
            self.c3tloc = libm::cos(3.0 * HR * tloc);
            self.lst_ready = true;
        }

        let plg = &self.plg;
        let cd14 = libm::cos(DR * (day - p[13]));
        let cd18 = libm::cos(2.0 * DR * (day - p[17]));
        let cd32 = libm::cos(DR * (day - p[31]));
        let cd39 = libm::cos(2.0 * DR * (day - p[38]));

        // F10.7 effect
        let df = f107 - f107a;
        let dfa = f107a - 150.0;
        self.df = df;
        self.dfa = dfa;
        t[0] =
            p[19] * df * (1.0 + p[59] * dfa) + p[20] * df * df + p[21] * dfa + p[29] * (dfa * dfa);
        let f1 = 1.0 + (p[47] * dfa + p[19] * df + p[20] * df * df) * swc[1];
        let f2 = 1.0 + (p[49] * dfa + p[19] * df + p[20] * df * df) * swc[1];

        // Time independent
        t[1] = (p[1] * plg[2][0] + p[2] * plg[4][0] + p[22] * plg[6][0])
            + (p[14] * plg[2][0]) * dfa * swc[1]
            + p[26] * plg[1][0];

        // Symmetrical annual
        t[2] = p[18] * cd32;

        // Symmetrical semiannual
        t[3] = (p[15] + p[16] * plg[2][0]) * cd18;

        // Asymmetrical annual
        t[4] = f1 * (p[9] * plg[1][0] + p[10] * plg[3][0]) * cd14;

        // Asymmetrical semiannual
        t[5] = p[37] * plg[1][0] * cd39;

        // Diurnal
        if sw[7] != 0.0 {
            let t71 = (p[11] * plg[2][1]) * cd14 * swc[5];
            let t72 = (p[12] * plg[2][1]) * cd14 * swc[5];
            t[6] = f2
                * ((p[3] * plg[1][1] + p[4] * plg[3][1] + p[27] * plg[5][1] + t71) * self.ctloc
                    + (p[6] * plg[1][1] + p[7] * plg[3][1] + p[28] * plg[5][1] + t72) * self.stloc);
        }

        // Semidiurnal
        if sw[8] != 0.0 {
            let t81 = (p[23] * plg[3][2] + p[35] * plg[5][2]) * cd14 * swc[5];
            let t82 = (p[33] * plg[3][2] + p[36] * plg[5][2]) * cd14 * swc[5];
            t[7] = f2
                * ((p[5] * plg[2][2] + p[41] * plg[4][2] + t81) * self.c2tloc
                    + (p[8] * plg[2][2] + p[42] * plg[4][2] + t82) * self.s2tloc);
        }

        // Terdiurnal
        if sw[14] != 0.0 {
            t[13] = f2
                * ((p[39] * plg[3][3] + (p[93] * plg[4][3] + p[46] * plg[6][3]) * cd14 * swc[5])
                    * self.s3tloc
                    + (p[40] * plg[3][3]
                        + (p[94] * plg[4][3] + p[48] * plg[6][3]) * cd14 * swc[5])
                        * self.c3tloc);
        }

        // Magnetic activity: daily Ap or 3-hour Ap history weighting (Hedin, 1987)
        if sw9 != -1.0 {
            let apd = ap[0] - 4.0;
            let p44 = if p[43] < 0.0 { 1.0e-5 } else { p[43] };
            let p45 = p[44];
            let apdf = apd + (p45 - 1.0) * (apd + (libm::exp(-p44 * apd) - 1.0) / p44);
            self.apdf = apdf;
            if sw[9] != 0.0 {
                t[8] = apdf
                    * (p[32]
                        + p[45] * plg[2][0]
                        + p[34] * plg[4][0]
                        + (p[100] * plg[1][0] + p[101] * plg[3][0] + p[102] * plg[5][0])
                            * cd14
                            * swc[5]
                        + (p[121] * plg[1][1] + p[122] * plg[3][1] + p[123] * plg[5][1])
                            * swc[7]
                            * libm::cos(HR * (tloc - p[124])));
            }
        } else if p[51] != 0.0 {
            let mut exp1 = libm::exp(-10800.0 * p[51].abs() / (1.0 + p[138] * (45.0 - lat.abs())));
            if exp1 > 0.99999 {
                exp1 = 0.99999;
            }
            let p25 = if p[24] < 1.0e-4 { 1.0e-4 } else { p[24] };
            let p25_abs = p25.abs();
            let g0 = |a: f64| -> f64 {
                a - 4.0
                    + (p[25] - 1.0) * (a - 4.0 + (libm::exp(-p25_abs * (a - 4.0)) - 1.0) / p25_abs)
            };
            let sumex = 1.0 + (1.0 - powi(exp1, 19)) / (1.0 - exp1) * libm::pow(exp1, 0.5);
            let sg0 = (g0(ap[1])
                + (g0(ap[2]) * exp1
                    + g0(ap[3]) * exp1 * exp1
                    + g0(ap[4]) * powi(exp1, 3)
                    + (g0(ap[5]) * powi(exp1, 4) + g0(ap[6]) * powi(exp1, 12))
                        * (1.0 - powi(exp1, 8))
                        / (1.0 - exp1)))
                / sumex;
            self.apt0 = sg0;
            if sw[9] != 0.0 {
                t[8] = self.apt0
                    * (p[50]
                        + p[96] * plg[2][0]
                        + p[54] * plg[4][0]
                        + (p[125] * plg[1][0] + p[126] * plg[3][0] + p[127] * plg[5][0])
                            * cd14
                            * swc[5]
                        + (p[128] * plg[1][1] + p[129] * plg[3][1] + p[130] * plg[5][1])
                            * swc[7]
                            * libm::cos(HR * (tloc - p[131])));
            }
        }

        // Longitudinal, UT, and mixed UT/longitude/Ap effects
        if sw[10] != 0.0 && long > -1000.0 {
            if sw[11] != 0.0 {
                t[10] = (1.0 + p[80] * dfa * swc[1])
                    * ((p[64] * plg[2][1]
                        + p[65] * plg[4][1]
                        + p[66] * plg[6][1]
                        + p[103] * plg[1][1]
                        + p[104] * plg[3][1]
                        + p[105] * plg[5][1]
                        + swc[5]
                            * (p[109] * plg[1][1] + p[110] * plg[3][1] + p[111] * plg[5][1])
                            * cd14)
                        * libm::cos(DGTR * long)
                        + (p[90] * plg[2][1]
                            + p[91] * plg[4][1]
                            + p[92] * plg[6][1]
                            + p[106] * plg[1][1]
                            + p[107] * plg[3][1]
                            + p[108] * plg[5][1]
                            + swc[5]
                                * (p[112] * plg[1][1] + p[113] * plg[3][1] + p[114] * plg[5][1])
                                * cd14)
                            * libm::sin(DGTR * long));
            }
            if sw[12] != 0.0 {
                t[11] = (1.0 + p[95] * plg[1][0])
                    * (1.0 + p[81] * dfa * swc[1])
                    * (1.0 + p[119] * plg[1][0] * swc[5] * cd14)
                    * ((p[68] * plg[1][0] + p[69] * plg[3][0] + p[70] * plg[5][0])
                        * libm::cos(SR * (sec - p[71])));
                t[11] += swc[11]
                    * (p[76] * plg[3][2] + p[77] * plg[5][2] + p[78] * plg[7][2])
                    * libm::cos(SR * (sec - p[79]) + 2.0 * DGTR * long)
                    * (1.0 + p[137] * dfa * swc[1]);
            }
            if sw[13] != 0.0 {
                if sw9 != -1.0 {
                    t[12] = self.apdf
                        * swc[11]
                        * (1.0 + p[120] * plg[1][0])
                        * ((p[60] * plg[2][1] + p[61] * plg[4][1] + p[62] * plg[6][1])
                            * libm::cos(DGTR * (long - p[63])))
                        + self.apdf
                            * swc[11]
                            * swc[5]
                            * (p[115] * plg[1][1] + p[116] * plg[3][1] + p[117] * plg[5][1])
                            * cd14
                            * libm::cos(DGTR * (long - p[118]))
                        + self.apdf
                            * swc[12]
                            * (p[83] * plg[1][0] + p[84] * plg[3][0] + p[85] * plg[5][0])
                            * libm::cos(SR * (sec - p[75]));
                } else if p[51] != 0.0 {
                    t[12] = self.apt0
                        * swc[11]
                        * (1.0 + p[132] * plg[1][0])
                        * ((p[52] * plg[2][1] + p[98] * plg[4][1] + p[67] * plg[6][1])
                            * libm::cos(DGTR * (long - p[97])))
                        + self.apt0
                            * swc[11]
                            * swc[5]
                            * (p[133] * plg[1][1] + p[134] * plg[3][1] + p[135] * plg[5][1])
                            * cd14
                            * libm::cos(DGTR * (long - p[136]))
                        + self.apt0
                            * swc[12]
                            * (p[55] * plg[1][0] + p[56] * plg[3][0] + p[57] * plg[5][0])
                            * libm::cos(SR * (sec - p[58]));
                }
            }
        }

        let mut tinf = p[30];
        for (i, &ti) in t.iter().enumerate() {
            tinf += sw[i + 1].abs() * ti;
        }
        tinf
    }

    /// Lower-atmosphere spherical harmonic expansion (`GLOB7S` in
    /// `nrlmsise00_sub.for`).
    fn glob7s(&self, p: &[f64; 100]) -> f64 {
        let sw = &self.sw;
        let swc = &self.swc;
        let plg = &self.plg;
        let day = self.day;
        let long = self.xlong;

        let mut t = [0.0; 14];
        let cd32 = libm::cos(DR * (day - p[31]));
        let cd18 = libm::cos(2.0 * DR * (day - p[17]));
        let cd14 = libm::cos(DR * (day - p[13]));
        let cd39 = libm::cos(2.0 * DR * (day - p[38]));

        // F10.7
        t[0] = p[21] * self.dfa;

        // Time independent
        t[1] = p[1] * plg[2][0]
            + p[2] * plg[4][0]
            + p[22] * plg[6][0]
            + p[26] * plg[1][0]
            + p[14] * plg[3][0]
            + p[59] * plg[5][0];

        // Symmetrical annual
        t[2] = (p[18] + p[47] * plg[2][0] + p[29] * plg[4][0]) * cd32;

        // Symmetrical semiannual
        t[3] = (p[15] + p[16] * plg[2][0] + p[30] * plg[4][0]) * cd18;

        // Asymmetrical annual
        t[4] = (p[9] * plg[1][0] + p[10] * plg[3][0] + p[20] * plg[5][0]) * cd14;

        // Asymmetrical semiannual
        t[5] = (p[37] * plg[1][0]) * cd39;

        // Diurnal
        if sw[7] != 0.0 {
            let t71 = p[11] * plg[2][1] * cd14 * swc[5];
            let t72 = p[12] * plg[2][1] * cd14 * swc[5];
            t[6] = (p[3] * plg[1][1] + p[4] * plg[3][1] + t71) * self.ctloc
                + (p[6] * plg[1][1] + p[7] * plg[3][1] + t72) * self.stloc;
        }

        // Semidiurnal
        if sw[8] != 0.0 {
            let t81 = (p[23] * plg[3][2] + p[35] * plg[5][2]) * cd14 * swc[5];
            let t82 = (p[33] * plg[3][2] + p[36] * plg[5][2]) * cd14 * swc[5];
            t[7] = (p[5] * plg[2][2] + p[41] * plg[4][2] + t81) * self.c2tloc
                + (p[8] * plg[2][2] + p[42] * plg[4][2] + t82) * self.s2tloc;
        }

        // Terdiurnal
        if sw[14] != 0.0 {
            t[13] = p[39] * plg[3][3] * self.s3tloc + p[40] * plg[3][3] * self.c3tloc;
        }

        // Magnetic activity
        if sw[9] != 0.0 {
            if sw[9] > 0.0 {
                t[8] = self.apdf * (p[32] + p[45] * plg[2][0] * swc[2]);
            }
            if sw[9] < 0.0 {
                t[8] = p[50] * self.apt0 + p[96] * plg[2][0] * self.apt0 * swc[2];
            }
        }

        // Longitudinal
        if sw[10] != 0.0 && sw[11] != 0.0 && long > -1000.0 {
            t[10] = (1.0
                + plg[1][0]
                    * (p[80] * swc[5] * libm::cos(DR * (day - p[81]))
                        + p[85] * swc[6] * libm::cos(2.0 * DR * (day - p[86])))
                + p[83] * swc[3] * libm::cos(DR * (day - p[84]))
                + p[87] * swc[4] * libm::cos(2.0 * DR * (day - p[88])))
                * ((p[64] * plg[2][1]
                    + p[65] * plg[4][1]
                    + p[66] * plg[6][1]
                    + p[74] * plg[1][1]
                    + p[75] * plg[3][1]
                    + p[76] * plg[5][1])
                    * libm::cos(DGTR * long)
                    + (p[90] * plg[2][1]
                        + p[91] * plg[4][1]
                        + p[92] * plg[6][1]
                        + p[77] * plg[1][1]
                        + p[78] * plg[3][1]
                        + p[79] * plg[5][1])
                        * libm::sin(DGTR * long));
        }

        let mut tt = 0.0;
        for (i, &ti) in t.iter().enumerate() {
            tt += sw[i + 1].abs() * ti;
        }
        tt
    }
}

struct Gts7Result {
    d: [f64; 9],
    t: [f64; 2],
    dm28: f64,
    tn1: [f64; 5],
    tgn1: [f64; 2],
}

/// Thermospheric portion of NRLMSISE-00 (`GTS7` in `nrlmsise00_sub.for`).
#[allow(clippy::too_many_arguments)]
fn gts7(
    state: &mut HarmonicState,
    day: f64,
    sec: f64,
    alt: f64,
    g_lat: f64,
    g_long: f64,
    stl: f64,
    f107a: f64,
    f107: f64,
    ap: &[f64; 7],
    mass_n2_only: bool,
    metric: bool,
    gsurf: f64,
    re: f64,
    limit: TemperatureLimit,
) -> Gts7Result {
    let za = PDL[1][15];
    let zn1 = [za, 110.0, 100.0, 90.0, 72.5];
    let mut tn1 = [0.0; 5];
    let mut tgn1 = [0.0; 2];
    let mut d = [0.0; 9];
    let mut t = [0.0; 2];

    // Exospheric temperature with its variations as the limit below ZA. Its
    // expansion comes first: `glob7s` uses the `Ap` term of the last one.
    let t_max = (limit == TemperatureLimit::Exosphere && alt < zn1[0]).then(|| {
        let g = state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PT);
        PTM[0] * PT[0] * (1.0 + state.sw[16] * g)
    });

    // Exospheric temperature TINF (variations omitted below ZA)
    let tinf = if alt > zn1[0] {
        let g = state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PT);
        PTM[0] * PT[0] * (1.0 + state.sw[16] * g)
    } else {
        PTM[0] * PT[0]
    };
    t[0] = tinf;

    // Lower-thermosphere gradient parameter G0 (variations omitted below 72.5 km)
    let g0 = if alt > zn1[4] {
        let g = state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PS);
        PTM[3] * PS[0] * (1.0 + state.sw[19] * g)
    } else {
        PTM[3] * PS[0]
    };

    // Lower-boundary temperature TLB (at ZLB = 120 km)
    let g_tlb = state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PD[3]);
    let tlb = PTM[1] * (1.0 + state.sw[17] * g_tlb) * PD[3][0];
    let s = g0 / (tinf - tlb);

    // Lower-thermosphere spline temperature nodes (variations omitted at >= 300 km)
    if alt < 300.0 {
        tn1[1] = PTM[6] * PTL[0][0] / (1.0 - state.sw[18] * state.glob7s(&PTL[0]));
        tn1[2] = PTM[2] * PTL[1][0] / (1.0 - state.sw[18] * state.glob7s(&PTL[1]));
        tn1[3] = PTM[7] * PTL[2][0] / (1.0 - state.sw[18] * state.glob7s(&PTL[2]));
        tn1[4] = PTM[4] * PTL[3][0] / (1.0 - state.sw[18] * state.sw[20] * state.glob7s(&PTL[3]));
        let denom = PTM[4] * PTL[3][0];
        tgn1[1] = PTM[8]
            * PMA[8][0]
            * (1.0 + state.sw[18] * state.sw[20] * state.glob7s(&PMA[8]))
            * tn1[4]
            * tn1[4]
            / (denom * denom);
    } else {
        tn1[1] = PTM[6] * PTL[0][0];
        tn1[2] = PTM[2] * PTL[1][0];
        tn1[3] = PTM[7] * PTL[2][0];
        tn1[4] = PTM[4] * PTL[3][0];
        let denom = PTM[4] * PTL[3][0];
        tgn1[1] = PTM[8] * PMA[8][0] * tn1[4] * tn1[4] / (denom * denom);
    }

    // N2 variation factor at ZLB and turbopause height variation
    let g28 = state.sw[21] * state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PD[2]);
    let zhf = PDL[1][24]
        * (1.0
            + state.sw[5] * PDL[0][24] * libm::sin(DGTR * g_lat) * libm::cos(DR * (day - PT[13])));
    let xmm = PDM[2][4];
    let z = alt;
    let sw15 = state.sw[15];

    // ---- N2 density ----
    let db28 = PDM[2][0] * libm::exp(g28) * PD[2][0];
    d[2] = densu(
        z, db28, tinf, tlb, 28.0, ALPHA[2], &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1, gsurf,
        re, t_max,
    );
    let zh28 = PDM[2][2] * zhf;
    let zhm28 = PDM[2][3] * PDL[1][5];
    let xmd = 28.0 - xmm;
    let mut tz = 0.0;
    let b28 = densu(
        zh28,
        db28,
        tinf,
        tlb,
        xmd,
        ALPHA[2] - 1.0,
        &mut tz,
        PTM[5],
        s,
        &zn1,
        &mut tn1,
        &mut tgn1,
        gsurf,
        re,
        t_max,
    );
    let mut dm28 = 0.0;
    if z <= ALTL[2] {
        // Always compute the mixed N2 reference density below ALTL(3) so
        // lower-atmosphere calls with switch 15 disabled remain well-defined
        // without depending on prior calls, while still skipping the
        // turbopause blend (`dnet`) when switch 15 is 0.
        dm28 = densu(
            z, b28, tinf, tlb, xmm, ALPHA[2], &mut tz, PTM[5], s, &zn1, &mut tn1, &mut tgn1, gsurf,
            re, t_max,
        );
        if sw15 != 0.0 {
            d[2] = dnet(d[2], dm28, zhm28, xmm, 28.0);
        }
    }

    if !mass_n2_only {
        // ---- He density ----
        let g4 = state.sw[21] * state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PD[0]);
        let db04 = PDM[0][0] * libm::exp(g4) * PD[0][0];
        d[0] = densu(
            z, db04, tinf, tlb, 4.0, ALPHA[0], &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
            gsurf, re, t_max,
        );
        if z <= ALTL[0] && sw15 != 0.0 {
            let zh04 = PDM[0][2];
            let b04 = densu(
                zh04,
                db04,
                tinf,
                tlb,
                4.0 - xmm,
                ALPHA[0] - 1.0,
                &mut t[1],
                PTM[5],
                s,
                &zn1,
                &mut tn1,
                &mut tgn1,
                gsurf,
                re,
                t_max,
            );
            let dm04 = densu(
                z, b04, tinf, tlb, xmm, 0.0, &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
                gsurf, re, t_max,
            );
            d[0] = dnet(d[0], dm04, zhm28, xmm, 4.0);
            let rl = libm::log(b28 * PDM[0][1] / b04);
            let zc04 = PDM[0][4] * PDL[1][0];
            let hc04 = PDM[0][5] * PDL[1][1];
            d[0] *= ccor(z, rl, hc04, zc04);
        }

        // ---- O density ----
        let g16 =
            state.sw[21] * state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PD[1]);
        let db16 = PDM[1][0] * libm::exp(g16) * PD[1][0];
        d[1] = densu(
            z, db16, tinf, tlb, 16.0, ALPHA[1], &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
            gsurf, re, t_max,
        );
        if z <= ALTL[1] && sw15 != 0.0 {
            let zh16 = PDM[1][2];
            let b16 = densu(
                zh16,
                db16,
                tinf,
                tlb,
                16.0 - xmm,
                ALPHA[1] - 1.0,
                &mut t[1],
                PTM[5],
                s,
                &zn1,
                &mut tn1,
                &mut tgn1,
                gsurf,
                re,
                t_max,
            );
            let dm16 = densu(
                z, b16, tinf, tlb, xmm, 0.0, &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
                gsurf, re, t_max,
            );
            d[1] = dnet(d[1], dm16, zhm28, xmm, 16.0);
            let rl = PDM[1][1] * PDL[1][16] * (1.0 + state.sw[1] * PDL[0][23] * (f107a - 150.0));
            let hc16 = PDM[1][5] * PDL[1][3];
            let zc16 = PDM[1][4] * PDL[1][2];
            let hc216 = PDM[1][5] * PDL[1][4];
            d[1] *= ccor2(z, rl, hc16, zc16, hc216);
            let hcc16 = PDM[1][7] * PDL[1][13];
            let zcc16 = PDM[1][6] * PDL[1][12];
            let rc16 = PDM[1][3] * PDL[1][14];
            d[1] *= ccor(z, rc16, hcc16, zcc16);
        }

        // ---- O2 density ----
        let g32 =
            state.sw[21] * state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PD[4]);
        let db32 = PDM[3][0] * libm::exp(g32) * PD[4][0];
        d[3] = densu(
            z, db32, tinf, tlb, 32.0, ALPHA[3], &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
            gsurf, re, t_max,
        );
        if sw15 != 0.0 {
            if z <= ALTL[3] {
                let zh32 = PDM[3][2];
                let b32 = densu(
                    zh32,
                    db32,
                    tinf,
                    tlb,
                    32.0 - xmm,
                    ALPHA[3] - 1.0,
                    &mut t[1],
                    PTM[5],
                    s,
                    &zn1,
                    &mut tn1,
                    &mut tgn1,
                    gsurf,
                    re,
                    t_max,
                );
                let dm32 = densu(
                    z, b32, tinf, tlb, xmm, 0.0, &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
                    gsurf, re, t_max,
                );
                d[3] = dnet(d[3], dm32, zhm28, xmm, 32.0);
                let rl = libm::log(b28 * PDM[3][1] / b32);
                let hc32 = PDM[3][5] * PDL[1][7];
                let zc32 = PDM[3][4] * PDL[1][6];
                d[3] *= ccor(z, rl, hc32, zc32);
            }
            // General departure from diffusive equilibrium above Zlb
            let hcc32 = PDM[3][7] * PDL[1][22];
            let hcc232 = PDM[3][7] * PDL[0][22];
            let zcc32 = PDM[3][6] * PDL[1][21];
            let rc32 = PDM[3][3] * PDL[1][23] * (1.0 + state.sw[1] * PDL[0][23] * (f107a - 150.0));
            d[3] *= ccor2(z, rc32, hcc32, zcc32, hcc232);
        }

        // ---- Ar density ----
        let g40 =
            state.sw[21] * state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PD[5]);
        let db40 = PDM[4][0] * libm::exp(g40) * PD[5][0];
        d[4] = densu(
            z, db40, tinf, tlb, 40.0, ALPHA[4], &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
            gsurf, re, t_max,
        );
        if z <= ALTL[4] && sw15 != 0.0 {
            let zh40 = PDM[4][2];
            let b40 = densu(
                zh40,
                db40,
                tinf,
                tlb,
                40.0 - xmm,
                ALPHA[4] - 1.0,
                &mut t[1],
                PTM[5],
                s,
                &zn1,
                &mut tn1,
                &mut tgn1,
                gsurf,
                re,
                t_max,
            );
            let dm40 = densu(
                z, b40, tinf, tlb, xmm, 0.0, &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
                gsurf, re, t_max,
            );
            d[4] = dnet(d[4], dm40, zhm28, xmm, 40.0);
            let rl = libm::log(b28 * PDM[4][1] / b40);
            let hc40 = PDM[4][5] * PDL[1][9];
            let zc40 = PDM[4][4] * PDL[1][8];
            d[4] *= ccor(z, rl, hc40, zc40);
        }

        // ---- H density ----
        let g1 = state.sw[21] * state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PD[6]);
        let db01 = PDM[5][0] * libm::exp(g1) * PD[6][0];
        d[6] = densu(
            z, db01, tinf, tlb, 1.0, ALPHA[6], &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
            gsurf, re, t_max,
        );
        if z <= ALTL[6] && sw15 != 0.0 {
            let zh01 = PDM[5][2];
            let b01 = densu(
                zh01,
                db01,
                tinf,
                tlb,
                1.0 - xmm,
                ALPHA[6] - 1.0,
                &mut t[1],
                PTM[5],
                s,
                &zn1,
                &mut tn1,
                &mut tgn1,
                gsurf,
                re,
                t_max,
            );
            let dm01 = densu(
                z, b01, tinf, tlb, xmm, 0.0, &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
                gsurf, re, t_max,
            );
            d[6] = dnet(d[6], dm01, zhm28, xmm, 1.0);
            let rl = libm::log(b28 * PDM[5][1] * PDL[1][17].abs() / b01);
            let hc01 = PDM[5][5] * PDL[1][11];
            let zc01 = PDM[5][4] * PDL[1][10];
            d[6] *= ccor(z, rl, hc01, zc01);
            let hcc01 = PDM[5][7] * PDL[1][19];
            let zcc01 = PDM[5][6] * PDL[1][18];
            let rc01 = PDM[5][3] * PDL[1][20];
            d[6] *= ccor(z, rc01, hcc01, zcc01);
        }

        // ---- Atomic N density ----
        let g14 =
            state.sw[21] * state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PD[7]);
        let db14 = PDM[6][0] * libm::exp(g14) * PD[7][0];
        d[7] = densu(
            z, db14, tinf, tlb, 14.0, ALPHA[7], &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
            gsurf, re, t_max,
        );
        if z <= ALTL[7] && sw15 != 0.0 {
            let zh14 = PDM[6][2];
            let b14 = densu(
                zh14,
                db14,
                tinf,
                tlb,
                14.0 - xmm,
                ALPHA[7] - 1.0,
                &mut t[1],
                PTM[5],
                s,
                &zn1,
                &mut tn1,
                &mut tgn1,
                gsurf,
                re,
                t_max,
            );
            let dm14 = densu(
                z, b14, tinf, tlb, xmm, 0.0, &mut t[1], PTM[5], s, &zn1, &mut tn1, &mut tgn1,
                gsurf, re, t_max,
            );
            d[7] = dnet(d[7], dm14, zhm28, xmm, 14.0);
            let rl = libm::log(b28 * PDM[6][1] * PDL[0][2].abs() / b14);
            let hc14 = PDM[6][5] * PDL[0][1];
            let zc14 = PDM[6][4] * PDL[0][0];
            d[7] *= ccor(z, rl, hc14, zc14);
            let hcc14 = PDM[6][7] * PDL[0][4];
            let zcc14 = PDM[6][6] * PDL[0][3];
            let rc14 = PDM[6][3] * PDL[0][5];
            d[7] *= ccor(z, rc14, hcc14, zcc14);
        }

        // ---- Anomalous oxygen density (Picone et al., 2002) ----
        let g16h =
            state.sw[21] * state.globe7(day, sec, g_lat, g_long, stl, f107a, f107, ap, &PD[8]);
        let db16h = PDM[7][0] * libm::exp(g16h) * PD[8][0];
        let tho = PDM[7][9] * PDL[0][6];
        let mut t2 = 0.0;
        let dd = densu(
            z, db16h, tho, tho, 16.0, ALPHA[8], &mut t2, PTM[5], s, &zn1, &mut tn1, &mut tgn1,
            gsurf, re, None,
        );
        let zsht = PDM[7][5];
        let zmho = PDM[7][4];
        let zsho = scalh(zmho, 16.0, tho, gsurf, re);
        d[8] = dd * libm::exp(-zsht / zsho * (libm::exp(-(z - zmho) / zsht) - 1.0));

        // Total mass density (excluding anomalous oxygen)
        d[5] = AMU_G
            * (4.0 * d[0]
                + 16.0 * d[1]
                + 28.0 * d[2]
                + 32.0 * d[3]
                + 40.0 * d[4]
                + d[6]
                + 14.0 * d[7]);
    }

    if metric {
        for di in &mut d {
            *di *= 1.0e6;
        }
        d[5] /= 1000.0;
    }

    Gts7Result {
        d,
        t,
        dm28,
        tn1,
        tgn1,
    }
}

fn validate_inputs(input: &NrlmsiseInput, ap_history: bool) -> Result<[f64; 7], AtmosphereError> {
    if !input.sec.is_finite() {
        return Err(AtmosphereError::NonFiniteInput("sec"));
    }
    if !input.alt.is_finite() {
        return Err(AtmosphereError::NonFiniteInput("alt"));
    }
    if !input.g_lat.is_finite() {
        return Err(AtmosphereError::NonFiniteInput("g_lat"));
    }
    if !input.g_long.is_finite() {
        return Err(AtmosphereError::NonFiniteInput("g_long"));
    }
    if !input.lst.is_finite() {
        return Err(AtmosphereError::NonFiniteInput("lst"));
    }
    if !input.f107a.is_finite() {
        return Err(AtmosphereError::NonFiniteInput("f107a"));
    }
    if !input.f107.is_finite() {
        return Err(AtmosphereError::NonFiniteInput("f107"));
    }
    if !input.ap.is_finite() {
        return Err(AtmosphereError::NonFiniteInput("ap"));
    }

    if let Some(arr) = input.ap_array {
        if arr.iter().any(|v| !v.is_finite()) {
            return Err(AtmosphereError::NonFiniteInput("ap_array"));
        }
        if arr.iter().any(|&v| v < 0.0) {
            return Err(AtmosphereError::OutOfDomain("ap_array"));
        }
    }

    let ap_vec = if ap_history {
        input.ap_array.ok_or(AtmosphereError::MissingApArray)?
    } else {
        let mut arr = [0.0; 7];
        arr[0] = input.ap;
        arr
    };

    if !(1..=366).contains(&input.doy) {
        return Err(AtmosphereError::OutOfDomain("doy"));
    }
    if !(0.0..=MAX_ALTITUDE_KM).contains(&input.alt) {
        return Err(AtmosphereError::OutOfDomain("alt"));
    }
    if !(-90.0..=90.0).contains(&input.g_lat) {
        return Err(AtmosphereError::OutOfDomain("g_lat"));
    }
    if input.f107a < 0.0 {
        return Err(AtmosphereError::OutOfDomain("f107a"));
    }
    if input.f107 < 0.0 {
        return Err(AtmosphereError::OutOfDomain("f107"));
    }
    if input.ap < 0.0 {
        return Err(AtmosphereError::OutOfDomain("ap"));
    }

    Ok(ap_vec)
}

/// Refuse a result that is not finite. Every finite value is returned as the
/// model gives it, a negative density included.
fn validate_output(out: NrlmsiseOutput) -> Result<NrlmsiseOutput, AtmosphereError> {
    if out.d.iter().chain(&out.t).all(|value| value.is_finite()) {
        Ok(out)
    } else if out.t[1] <= 0.0 {
        Err(AtmosphereError::OutOfDomain(TEMPERATURE_NOT_POSITIVE))
    } else {
        Err(AtmosphereError::OutOfDomain("model output"))
    }
}

/// Reason of the error where the temperature spline crosses zero.
const TEMPERATURE_NOT_POSITIVE: &str =
    "model temperature not positive (109 to 117 km at high latitude with ap above about 260)";

/// Evaluate the full NRLMSISE-00 model (`gtd7`), excluding anomalous oxygen
/// from the total mass density (`d[5]`).
///
/// For satellite-drag total density (anomalous oxygen folded in) use [`gtd7d`].
///
/// The result depends on the arguments alone. The Fortran saves values between
/// calls, and for four inputs its result depends on them. There this function
/// gives the result of the Fortran in these cases:
///
/// - switch 15 off below 72.5 km: after the same input with switch 15 on;
/// - an altitude of 32.5 km: after the same input at a lower altitude;
/// - a local solar time of 1000 h: after a call at another local time;
/// - switch 9 off: without an earlier call in 3-hour `Ap`-history mode.
///
/// # Errors
///
/// Returns [`AtmosphereError`] if an input is not finite, if `doy` is outside
/// `1..=366`, `alt` outside `0..=1000` km or `g_lat` outside `-90..=90`
/// degrees, if a flux or an `Ap` value is negative, if switch 9 selects
/// 3-hour `Ap`-history mode without [`NrlmsiseInput::ap_array`], and if the
/// model gives a density or temperature that is not finite.
///
/// # Negative densities
///
/// Every finite result is returned. The total mass density can be negative if
/// switch 17 has a negative odd value such as `-1` and `Ap` is above about 800,
/// which is beyond the end of the `Ap` scale at 400.
///
/// At high latitudes between 108 and 121 km, with `Ap` between about 180 and
/// 400, the inverse temperature spline of anomalous oxygen can cross zero. Its
/// density is then slightly negative (no more than `1e-46` per cubic meter) and
/// is returned as it is.
///
/// # Temperatures out of range
///
/// The temperature of the other species comes from a spline of the same kind.
/// At high latitudes between about 108 and 119 km and `Ap` above about 200 it
/// can exceed the exospheric temperature, up to tens of thousands of kelvin, with
/// a density that falls in proportion. Between 109 and 117 km it can become
/// negative for `Ap` above about 260. The powers of the temperature are then
/// not defined, the Fortran gives densities that are not a number, and the call
/// returns [`AtmosphereError::OutOfDomain`]. Daily `Ap` was 271 or more on two
/// days from 1932 to 2026, and at most 280.
///
/// The model also takes this temperature at its turbopause to mix the gases.
/// Where it is not positive there, for `Ap` above about 360 near the poles
/// around the solstices, the density is too low at all altitudes below 123.4 km,
/// by up to 22 orders of magnitude below 72.5 km. The local temperature is in
/// its range, and the call returns the values as the Fortran does, without an
/// error.
///
/// [`crate::astro::forces::DragForce`] takes the exospheric temperature in all
/// these cases.
pub fn gtd7(input: &NrlmsiseInput, flags: &Flags) -> Result<NrlmsiseOutput, AtmosphereError> {
    evaluate(input, flags, TemperatureLimit::None)
}

fn evaluate(
    input: &NrlmsiseInput,
    flags: &Flags,
    limit: TemperatureLimit,
) -> Result<NrlmsiseOutput, AtmosphereError> {
    let metric = flags.switches[0] != 0;
    let (sw, swc) = derive_switches(&flags.switches);
    let ap_vec = validate_inputs(input, sw[9] < 0.0)?;
    let mut state = HarmonicState::new(sw, swc);

    let xlat = if sw[2] == 0.0 { 45.0 } else { input.g_lat };
    let (gsurf, re) = glatf(xlat);
    let xmm = PDM[2][4];
    let day = f64::from(input.doy);

    let altt = input.alt.max(ZN2[0]);
    let mass_n2_only = input.alt < ZMIX;
    let therm = gts7(
        &mut state,
        day,
        input.sec,
        altt,
        input.g_lat,
        input.g_long,
        input.lst,
        input.f107a,
        input.f107,
        &ap_vec,
        mass_n2_only,
        metric,
        gsurf,
        re,
        limit,
    );
    let dm28m = if metric {
        therm.dm28 * 1.0e6
    } else {
        therm.dm28
    };

    let mut t = therm.t;
    if input.alt >= ZN2[0] {
        return validate_output(NrlmsiseOutput { d: therm.d, t });
    }

    // Lower mesosphere / upper stratosphere: [ZN3[0] = 32.5, ZN2[0] = 72.5] km.
    let mut tn2 = [0.0; 4];
    let mut tgn2 = [0.0; 2];
    tgn2[0] = therm.tgn1[1];
    tn2[0] = therm.tn1[4];
    tn2[1] = PMA[0][0] * PAVGM[0] / (1.0 - sw[20] * state.glob7s(&PMA[0]));
    tn2[2] = PMA[1][0] * PAVGM[1] / (1.0 - sw[20] * state.glob7s(&PMA[1]));
    tn2[3] = PMA[2][0] * PAVGM[2] / (1.0 - sw[20] * sw[22] * state.glob7s(&PMA[2]));
    let denom2 = PMA[2][0] * PAVGM[2];
    tgn2[1] =
        PAVGM[8] * PMA[9][0] * (1.0 + sw[20] * sw[22] * state.glob7s(&PMA[9])) * tn2[3] * tn2[3]
            / (denom2 * denom2);

    // Lower stratosphere and troposphere: [0.0, ZN3[0] = 32.5] km.
    // Populate nodes at the exact 32.5 km boundary (`alt <= ZN3[0]`) as well
    // as below it so `densm`'s `alt <= ZN3[0]` spline always sees initialized
    // temperatures without depending on prior calls.
    let mut tn3 = [0.0; 5];
    let mut tgn3 = [0.0; 2];
    tn3[0] = tn2[3];
    if input.alt <= ZN3[0] {
        tgn3[0] = tgn2[1];
        tn3[1] = PMA[3][0] * PAVGM[3] / (1.0 - sw[22] * state.glob7s(&PMA[3]));
        tn3[2] = PMA[4][0] * PAVGM[4] / (1.0 - sw[22] * state.glob7s(&PMA[4]));
        tn3[3] = PMA[5][0] * PAVGM[5] / (1.0 - sw[22] * state.glob7s(&PMA[5]));
        tn3[4] = PMA[6][0] * PAVGM[6] / (1.0 - sw[22] * state.glob7s(&PMA[6]));
        let denom3 = PMA[6][0] * PAVGM[6];
        tgn3[1] = PMA[7][0] * PAVGM[7] * (1.0 + sw[22] * state.glob7s(&PMA[7])) * tn3[4] * tn3[4]
            / (denom3 * denom3);
    }

    // Linear transition to full mixing below ZN2[0] = 72.5 km
    let dmc = if input.alt > ZMIX {
        1.0 - (ZN2[0] - input.alt) / (ZN2[0] - ZMIX)
    } else {
        0.0
    };
    let dz28 = therm.d[2];
    let mut d = [0.0; 9];

    // N2
    let dmr_n2 = therm.d[2] / dm28m - 1.0;
    let mut tz = 0.0;
    let d2_base = densm(
        input.alt, dm28m, xmm, &mut tz, &tn3, &tgn3, &tn2, &tgn2, gsurf, re,
    );
    d[2] = d2_base * (1.0 + dmr_n2 * dmc);

    // He
    let dmr_he = therm.d[0] / (dz28 * PDM[0][1]) - 1.0;
    d[0] = d[2] * PDM[0][1] * (1.0 + dmr_he * dmc);

    // O and anomalous O are zero below 72.5 km
    d[1] = 0.0;
    d[8] = 0.0;

    // O2
    let dmr_o2 = therm.d[3] / (dz28 * PDM[3][1]) - 1.0;
    d[3] = d[2] * PDM[3][1] * (1.0 + dmr_o2 * dmc);

    // Ar
    let dmr_ar = therm.d[4] / (dz28 * PDM[4][1]) - 1.0;
    d[4] = d[2] * PDM[4][1] * (1.0 + dmr_ar * dmc);

    // H and N are zero below 72.5 km
    d[6] = 0.0;
    d[7] = 0.0;

    // Total mass density
    d[5] = AMU_G
        * (4.0 * d[0] + 16.0 * d[1] + 28.0 * d[2] + 32.0 * d[3] + 40.0 * d[4] + d[6] + 14.0 * d[7]);
    if metric {
        d[5] /= 1000.0;
    }
    t[1] = tz;

    validate_output(NrlmsiseOutput { d, t })
}

/// Evaluate the full NRLMSISE-00 model with effective total mass density for
/// drag (`gtd7d`): anomalous oxygen is folded into the total mass density
/// (`d[5]`), which matters above ~500 km.
///
/// Inputs and results are checked as in [`gtd7`], which also says when a
/// density can be negative.
pub fn gtd7d(input: &NrlmsiseInput, flags: &Flags) -> Result<NrlmsiseOutput, AtmosphereError> {
    evaluate_for_drag(input, flags, TemperatureLimit::None)
}

/// Total mass density for drag, kg/m³, at the local solar time that
/// [`nrlmsise00_with_lst`] uses. It is the density of [`nrlmsise00`] with the
/// same bits, except where the temperature of the lower thermosphere, at the
/// altitude or at the turbopause, exceeds the exospheric temperature or is not
/// positive.
pub(crate) fn drag_density(
    input: &NrlmsiseInput,
    lst: Option<f64>,
) -> Result<f64, AtmosphereError> {
    let input = with_solar_time(input, lst);
    evaluate_for_drag(&input, &Flags::metric(), TemperatureLimit::Exosphere)
        .map(|output| output.density())
}

fn evaluate_for_drag(
    input: &NrlmsiseInput,
    flags: &Flags,
    limit: TemperatureLimit,
) -> Result<NrlmsiseOutput, AtmosphereError> {
    let mut out = evaluate(input, flags, limit)?;
    out.d[5] = AMU_G
        * (4.0 * out.d[0]
            + 16.0 * out.d[1]
            + 28.0 * out.d[2]
            + 32.0 * out.d[3]
            + 40.0 * out.d[4]
            + out.d[6]
            + 14.0 * out.d[7]
            + 16.0 * out.d[8]);
    if flags.switches[0] != 0 {
        out.d[5] /= 1000.0;
    }
    validate_output(out)
}

/// Convenience evaluation with all variations on and metric (m/kg) output.
///
/// Returns the full species set, total mass density (kg/m^3), and temperatures
/// (K). Uses [`gtd7d`], so `d[5]` is the drag-effective total mass density
/// including anomalous oxygen, which is the correct quantity for drag users.
/// Use [`gtd7`] explicitly if you need the total mass density without anomalous
/// oxygen.
pub fn nrlmsise00(input: &NrlmsiseInput) -> Result<NrlmsiseOutput, AtmosphereError> {
    gtd7d(input, &Flags::metric())
}

/// [`nrlmsise00`] with the local apparent solar time supplied or derived.
///
/// When `lst` is `Some`, that value is used as [`NrlmsiseInput::lst`]; when it
/// is `None`, the consistent value `local_solar_time(input.sec, input.g_long)`
/// is derived internally. With an explicit `lst` equal to `input.lst`, the
/// result is bit-identical to [`nrlmsise00`].
pub fn nrlmsise00_with_lst(
    input: &NrlmsiseInput,
    lst: Option<f64>,
) -> Result<NrlmsiseOutput, AtmosphereError> {
    nrlmsise00(&with_solar_time(input, lst))
}

fn with_solar_time(input: &NrlmsiseInput, lst: Option<f64>) -> NrlmsiseInput {
    let mut adjusted = *input;
    adjusted.lst = lst.unwrap_or_else(|| local_solar_time(input.sec, input.g_long));
    adjusted
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_input(alt: f64) -> NrlmsiseInput {
        NrlmsiseInput {
            year: 0,
            doy: 172,
            sec: 29000.0,
            alt,
            g_lat: 60.0,
            g_long: -70.0,
            lst: 16.0,
            f107a: DEFAULT_F107A,
            f107: DEFAULT_F107,
            ap: DEFAULT_AP,
            ap_array: None,
        }
    }

    #[test]
    fn published_fortran_driver_cases_match_printed_precision() {
        // The 15 daily-Ap cases and 2 Ap-history cases from the official NRL
        // `nrlmsise00_driver.for` and `nrlmsise00_output.txt` (MSISE-00 01-FEB-02).
        type DriverCase = (
            i32,
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            [f64; 9],
        );
        #[rustfmt::skip]
        let cases: &[DriverCase] = &[
            // (doy, sec, alt, lat, lon, lst, f107a, f107, ap, tinf, tg, [He, O, N2, O2, Ar, rho, H, N, AnmO])
            (172, 29000.0, 400.0, 60.0, -70.0, 16.0, 150.0, 150.0, 4.0, 1250.54, 1241.42,
             [6.665e5, 1.139e8, 1.998e7, 4.023e5, 3.557e3, 4.075e-15, 3.475e4, 4.096e6, 2.667e4]),
            (81,  29000.0, 400.0, 60.0, -70.0, 16.0, 150.0, 150.0, 4.0, 1166.75, 1161.71,
             [3.407e6, 1.586e8, 1.391e7, 3.263e5, 1.560e3, 5.002e-15, 4.854e4, 4.381e6, 6.957e3]),
            (172, 75000.0, 1000.0, 60.0, -70.0, 16.0, 150.0, 150.0, 4.0, 1239.89, 1239.89,
             [1.124e5, 6.934e4, 4.247e1, 1.323e-1, 2.619e-5, 2.757e-18, 2.017e4, 5.741e3, 2.374e4]),
            (172, 29000.0, 100.0, 60.0, -70.0, 16.0, 150.0, 150.0, 4.0, 1027.32, 206.89,
             [5.412e7, 1.919e11, 6.116e12, 1.225e12, 6.023e10, 3.584e-10, 1.060e7, 2.616e5, 0.0]),
            (172, 29000.0, 400.0, 0.0, -70.0, 16.0, 150.0, 150.0, 4.0, 1212.40, 1208.14,
             [1.851e6, 1.477e8, 1.579e7, 2.634e5, 1.589e3, 4.810e-15, 5.816e4, 5.479e6, 1.264e3]),
            (172, 29000.0, 400.0, 60.0, 0.0, 16.0, 150.0, 150.0, 4.0, 1220.15, 1212.71,
             [8.673e5, 1.279e8, 1.823e7, 2.922e5, 2.403e3, 4.356e-15, 3.686e4, 3.897e6, 2.667e4]),
            (172, 29000.0, 400.0, 60.0, -70.0, 4.0, 150.0, 150.0, 4.0, 1116.39, 1113.00,
             [5.776e5, 6.979e7, 1.237e7, 2.493e5, 1.406e3, 2.471e-15, 5.292e4, 1.070e6, 2.667e4]),
            (172, 29000.0, 400.0, 60.0, -70.0, 16.0, 70.0, 150.0, 4.0, 1031.25, 1024.85,
             [3.740e5, 4.783e7, 5.240e6, 1.760e5, 5.502e2, 1.572e-15, 8.897e4, 1.980e6, 9.122e3]),
            (172, 29000.0, 400.0, 60.0, -70.0, 16.0, 150.0, 180.0, 4.0, 1306.05, 1293.37,
             [6.748e5, 1.245e8, 2.369e7, 4.912e5, 4.579e3, 4.564e-15, 3.245e4, 5.371e6, 2.667e4]),
            (172, 29000.0, 400.0, 60.0, -70.0, 16.0, 150.0, 150.0, 40.0, 1361.87, 1347.39,
             [5.529e5, 1.198e8, 3.496e7, 9.340e5, 1.096e4, 4.975e-15, 2.686e4, 4.890e6, 2.805e4]),
            (172, 29000.0, 0.0, 60.0, -70.0, 16.0, 150.0, 150.0, 4.0, 1027.32, 281.46,
             [1.375e14, 0.0, 2.050e19, 5.499e18, 2.452e17, 1.261e-3, 0.0, 0.0, 0.0]),
            (172, 29000.0, 10.0, 60.0, -70.0, 16.0, 150.0, 150.0, 4.0, 1027.32, 227.42,
             [4.427e13, 0.0, 6.598e18, 1.770e18, 7.892e16, 4.059e-4, 0.0, 0.0, 0.0]),
            (172, 29000.0, 30.0, 60.0, -70.0, 16.0, 150.0, 150.0, 4.0, 1027.32, 237.44,
             [2.128e12, 0.0, 3.171e17, 8.506e16, 3.793e15, 1.951e-5, 0.0, 0.0, 0.0]),
            (172, 29000.0, 50.0, 60.0, -70.0, 16.0, 150.0, 150.0, 4.0, 1027.32, 279.56,
             [1.412e11, 0.0, 2.104e16, 5.645e15, 2.517e14, 1.295e-6, 0.0, 0.0, 0.0]),
            (172, 29000.0, 70.0, 60.0, -70.0, 16.0, 150.0, 150.0, 4.0, 1027.32, 219.07,
             [1.255e10, 0.0, 1.875e15, 4.923e14, 2.240e13, 1.148e-7, 0.0, 0.0, 0.0]),
        ];

        let flags = Flags::standard();
        for (idx, &(doy, sec, alt, g_lat, g_long, lst, f107a, f107, ap, tinf, tg, exp_d)) in
            cases.iter().enumerate()
        {
            let input = NrlmsiseInput {
                year: 0,
                doy,
                sec,
                alt,
                g_lat,
                g_long,
                lst,
                f107a,
                f107,
                ap,
                ap_array: None,
            };
            let out = gtd7(&input, &flags).expect("published case");
            assert!(
                (out.t[0] - tinf).abs() <= 0.01,
                "case {idx} tinf: got {}, expected {tinf}",
                out.t[0]
            );
            assert!(
                (out.t[1] - tg).abs() <= 0.01,
                "case {idx} tg: got {}, expected {tg}",
                out.t[1]
            );
            for (k, &expected) in exp_d.iter().enumerate() {
                if expected == 0.0 {
                    // At 100 km, double precision preserves ~2.82e-42 for
                    // anomalous oxygen where single precision underflows to 0.
                    assert!(
                        out.d[k] <= 1e-40,
                        "case {idx} d[{k}]: got {}, expected ~0",
                        out.d[k]
                    );
                } else {
                    let rel = (out.d[k] - expected).abs() / expected;
                    assert!(
                        rel <= 1e-3,
                        "case {idx} d[{k}]: got {:e}, expected {:e} (rel={rel:e})",
                        out.d[k],
                        expected
                    );
                }
            }
        }

        // Cases 16 and 17: Ap history = [100.0; 7] at 400 km and 100 km
        let mut ap_switches = [1; 24];
        ap_switches[0] = 0;
        ap_switches[9] = -1;
        let ap_flags = Flags::new(ap_switches);

        let mut in16 = standard_input(400.0);
        in16.ap_array = Some([100.0; 7]);
        let out16 = gtd7(&in16, &ap_flags).expect("case 16");
        assert!((out16.t[0] - 1426.0).abs() <= 1.0);
        assert!((out16.t[1] - 1409.0).abs() <= 1.0);
        assert!((out16.d[5] - 5.88e-15).abs() / 5.88e-15 <= 1e-2);
        assert!((out16.d[8] - 2.67e4).abs() / 2.67e4 <= 1e-2);

        let mut in17 = standard_input(100.0);
        in17.ap_array = Some([100.0; 7]);
        let out17 = gtd7(&in17, &ap_flags).expect("case 17");
        assert!((out17.t[0] - 1027.0).abs() <= 1.0);
        assert!((out17.t[1] - 193.4).abs() <= 0.1);
        assert!((out17.d[5] - 2.91e-10).abs() / 2.91e-10 <= 1e-2);
    }

    fn storm_input(ap: f64, alt: f64) -> NrlmsiseInput {
        NrlmsiseInput {
            year: 2024,
            doy: 151,
            sec: 69_584.7,
            alt,
            g_lat: 86.09,
            g_long: -38.25,
            lst: local_solar_time(69_584.7, -38.25),
            f107a: 215.0,
            f107: 230.0,
            ap,
            ap_array: None,
        }
    }

    /// The exospheric temperature at the place and time of `input`, which the
    /// model itself returns only above 123.4 km.
    fn exospheric_temperature(input: &NrlmsiseInput) -> f64 {
        let above = NrlmsiseInput {
            alt: 200.0,
            ..*input
        };
        nrlmsise00(&above).expect("model above the spline").t[0]
    }

    #[test]
    fn drag_density_replaces_only_temperatures_out_of_range() {
        let (mut high, mut limited, mut refused) = (0, 0, 0);
        for ap in [4.0, 100.0, 160.0, 204.0, 236.0, 271.0, 300.0, 400.0] {
            for step in 0..=300 {
                let input = storm_input(ap, 100.0 + 0.1 * f64::from(step));
                let density = drag_density(&input, Some(input.lst)).expect("drag density");
                let t_max = exospheric_temperature(&input);
                match nrlmsise00(&input) {
                    Ok(model) if model.t[1] <= t_max => {
                        assert_eq!(density.to_bits(), model.density().to_bits());
                        high += usize::from(model.t[1] > 1_000.0);
                    }
                    Ok(model) => {
                        // The pressure is that of the model: nitrogen, without
                        // thermal diffusion, scales with the temperature.
                        let output = evaluate_for_drag(
                            &input,
                            &Flags::metric(),
                            TemperatureLimit::Exosphere,
                        )
                        .expect("limited model");
                        assert_eq!(output.t[1].to_bits(), t_max.to_bits());
                        let nitrogen = model.d[2] * (model.t[1] / t_max);
                        assert!((output.d[2] / nitrogen - 1.0).abs() < 1.0e-12);
                        assert!(density > model.density());
                        limited += 1;
                    }
                    Err(error) => {
                        assert_eq!(
                            error,
                            AtmosphereError::OutOfDomain(TEMPERATURE_NOT_POSITIVE)
                        );
                        refused += 1;
                    }
                }
            }
        }
        assert!(
            high > 0 && limited > 50 && refused > 50,
            "{high} {limited} {refused}"
        );
    }

    #[test]
    fn drag_density_keeps_the_mixing_where_the_turbopause_is_out_of_range() {
        let input = |ap: f64, alt: f64| NrlmsiseInput {
            doy: 172,
            sec: 0.0,
            g_lat: -88.0,
            g_long: 140.0,
            f107a: 250.0,
            f107: 250.0,
            ..storm_input(ap, alt)
        };
        for (alt, ratio) in [(80.0, 1.5), (100.0, 1.3), (2.0, 1.0e21)] {
            // The local temperature is in its range, and the model gives a
            // density without the mixed part.
            let at = input(400.0, alt);
            let model = nrlmsise00_with_lst(&at, None).expect("model");
            assert!(model.t[1] > 100.0 && model.t[1] < exospheric_temperature(&at));
            let density = drag_density(&at, None).expect("drag density");
            assert!(density > ratio * model.density(), "{alt} km: {density:e}");

            // Over `Ap` the model jumps where the turbopause temperature
            // crosses zero, and the drag density does not.
            let largest = [false, true].map(|drag| {
                let logs: Vec<f64> = (0..=600)
                    .map(|step| {
                        let at = input(340.0 + 0.1 * f64::from(step), alt);
                        libm::log(if drag {
                            drag_density(&at, None).expect("drag density")
                        } else {
                            nrlmsise00_with_lst(&at, None).expect("model").density()
                        })
                    })
                    .collect();
                logs.windows(2)
                    .map(|pair| (pair[1] - pair[0]).abs())
                    .fold(0.0, f64::max)
            });
            assert!(
                largest[0] > 0.2 && largest[1] < 1.0e-3,
                "{alt} km: {largest:?}"
            );
        }
        // Below this `Ap` the bits are those of the model.
        for alt in [2.0, 80.0, 100.0] {
            let at = input(300.0, alt);
            let model = nrlmsise00_with_lst(&at, None).expect("model");
            let density = drag_density(&at, None).expect("drag density");
            assert_eq!(density.to_bits(), model.density().to_bits());
        }
    }

    #[test]
    fn drag_density_has_no_jump_in_altitude_latitude_time_or_ap() {
        // Each line crosses the region with temperatures out of range. Without
        // a jump, the largest change over a step halves with the step.
        let lines: [fn(f64) -> NrlmsiseInput; 4] = [
            |x| storm_input(400.0, 105.0 + 18.0 * x),
            |x| NrlmsiseInput {
                g_lat: 30.0 + 60.0 * x,
                ..storm_input(400.0, 113.0)
            },
            |x| NrlmsiseInput {
                sec: 86_400.0 * x,
                g_lat: 68.0,
                ..storm_input(300.0, 113.0)
            },
            |x| storm_input(150.0 + 250.0 * x, 113.0),
        ];
        for (index, line) in lines.iter().enumerate() {
            let mut out_of_range = [0; 2];
            let largest = [4_000_i32, 8_000].map(|steps| {
                let logs: Vec<f64> = (0..=steps)
                    .map(|step| {
                        let input = line(f64::from(step) / f64::from(steps));
                        let limited = nrlmsise00_with_lst(&input, None)
                            .map_or(true, |model| model.t[1] > exospheric_temperature(&input));
                        out_of_range[usize::from(limited)] += 1;
                        libm::log(drag_density(&input, None).expect("drag density"))
                    })
                    .collect();
                logs.windows(2)
                    .map(|pair| (pair[1] - pair[0]).abs())
                    .fold(0.0, f64::max)
            });
            assert!(
                out_of_range.iter().all(|&count| count > 100),
                "line {index}: {out_of_range:?}"
            );
            assert!(largest[1] < 0.55 * largest[0], "line {index}: {largest:?}");
        }
    }

    #[test]
    fn drag_density_out_of_range_stays_near_the_neighboring_altitudes() {
        for ap in [271.0, 300.0, 350.0, 400.0] {
            let density = |step: i32| {
                let input = storm_input(ap, 105.0 + 0.1 * f64::from(step));
                let limited = nrlmsise00(&input)
                    .map_or(true, |model| model.t[1] > exospheric_temperature(&input));
                (
                    limited,
                    drag_density(&input, Some(input.lst)).expect("drag density"),
                )
            };
            let profile: Vec<_> = (0..=180).map(density).collect();
            let first = profile.iter().position(|p| p.0).expect("region");
            let last = profile.iter().rposition(|p| p.0).expect("region");
            let edges = [profile[first - 1].1, profile[last + 1].1];
            let lowest = 0.5 * edges[0].min(edges[1]);
            let highest = edges[0].max(edges[1]);
            for (limited, density) in &profile[first..=last] {
                assert!(*limited);
                assert!(
                    (lowest..=highest).contains(density),
                    "Ap {ap}: {density:e}, edges {edges:?}"
                );
            }
        }
    }

    #[test]
    fn drag_density_is_positive_over_the_whole_ap_scale() {
        // Golden-ratio steps spread the points over latitude, time and altitude.
        let part = |i: i32, step: f64| libm::fmod(0.5 + f64::from(i) * step, 1.0);
        for i in 0..20_000 {
            let alt = 90.0 + 40.0 * part(i, 0.618_033_988_749_894_9);
            let mut input = storm_input(400.0 * part(i, 0.754_877_666_246_692_7), alt);
            input.g_lat = 180.0 * part(i, 0.569_840_290_998_053_3) - 90.0;
            input.g_long = 360.0 * part(i, 0.819_172_513_396_164_4) - 180.0;
            input.doy = 1 + (i * 97) % 366;
            input.sec = 86_400.0 * part(i, 0.671_043_606_703_789_2);
            input.f107a = 70.0 + 180.0 * part(i, 0.549_700_477_901_970_2);
            input.f107 = input.f107a;
            let density = drag_density(&input, None).expect("drag density");
            assert!(density > 0.0, "{input:?}: {density:e}");
        }
    }

    #[test]
    fn edge_cases_return_typed_errors() {
        let flags = Flags::metric();

        let mut ap_sw = [1; 24];
        ap_sw[9] = -1;
        let ap_flags = Flags::new(ap_sw);
        assert_eq!(
            gtd7(&standard_input(400.0), &ap_flags),
            Err(AtmosphereError::MissingApArray)
        );

        type InputMutator = fn(&mut NrlmsiseInput);
        let bad_nonfinite: [(&'static str, InputMutator); 8] = [
            ("sec", |i| i.sec = f64::NAN),
            ("alt", |i| i.alt = f64::INFINITY),
            ("g_lat", |i| i.g_lat = f64::NEG_INFINITY),
            ("g_long", |i| i.g_long = f64::NAN),
            ("lst", |i| i.lst = f64::NAN),
            ("f107a", |i| i.f107a = f64::INFINITY),
            ("f107", |i| i.f107 = f64::NAN),
            ("ap", |i| i.ap = f64::NAN),
        ];
        for (name, mutate) in bad_nonfinite {
            let mut input = standard_input(400.0);
            mutate(&mut input);
            assert_eq!(
                gtd7(&input, &flags),
                Err(AtmosphereError::NonFiniteInput(name))
            );
        }

        let mut bad_ap_arr = standard_input(400.0);
        bad_ap_arr.ap_array = Some([4.0, 4.0, f64::NAN, 4.0, 4.0, 4.0, 4.0]);
        assert_eq!(
            gtd7(&bad_ap_arr, &ap_flags),
            Err(AtmosphereError::NonFiniteInput("ap_array"))
        );

        let mut neg_ap_arr = standard_input(400.0);
        neg_ap_arr.ap_array = Some([4.0, 4.0, -1.0, 4.0, 4.0, 4.0, 4.0]);
        assert_eq!(
            gtd7(&neg_ap_arr, &ap_flags),
            Err(AtmosphereError::OutOfDomain("ap_array"))
        );

        for (name, mutate) in [
            (
                "doy",
                (|i: &mut NrlmsiseInput| i.doy = 0) as fn(&mut NrlmsiseInput),
            ),
            ("doy", |i| i.doy = 367),
            ("alt", |i| i.alt = -0.001),
            ("alt", |i| i.alt = 1000.001),
            ("g_lat", |i| i.g_lat = -90.001),
            ("g_lat", |i| i.g_lat = 90.001),
            ("f107a", |i| i.f107a = -1.0),
            ("f107", |i| i.f107 = -1.0),
            ("ap", |i| i.ap = -1.0),
        ] {
            let mut input = standard_input(400.0);
            mutate(&mut input);
            assert_eq!(
                gtd7(&input, &flags),
                Err(AtmosphereError::OutOfDomain(name))
            );
        }

        // Extreme solar flux driving non-finite intermediates must not return NaN/Inf in Ok.
        let mut extreme = standard_input(400.0);
        extreme.f107 = 1.0e9;
        assert!(matches!(
            gtd7(&extreme, &flags),
            Err(AtmosphereError::OutOfDomain(_))
        ));
    }

    #[test]
    fn boundaries_switches_and_helpers() {
        let input_325 = standard_input(32.5);
        let out_325 = nrlmsise00(&input_325).expect("32.5 km boundary");
        assert!(out_325.density().is_finite() && out_325.density() > 0.0);
        assert!(out_325.temperature_alt().is_finite() && out_325.temperature_alt() > 0.0);

        // Switch 15 off below 72.5 km remains finite and distinct from switch 15 on in (62.5, 72.5).
        let input_675 = standard_input(67.5);
        let mut sw15_off = [1; 24];
        sw15_off[15] = 0;
        let out_on = nrlmsise00(&input_675).expect("67.5 km sw15=1");
        let out_off = gtd7d(&input_675, &Flags::new(sw15_off)).expect("67.5 km sw15=0");
        assert!(out_off.density().is_finite() && out_off.density() > 0.0);
        assert_ne!(out_on.d[2].to_bits(), out_off.d[2].to_bits());

        // gtd7d includes anomalous oxygen in total mass density while gtd7 excludes it.
        let input_800 = standard_input(800.0);
        let mflags = Flags::metric();
        let o_gtd7 = gtd7(&input_800, &mflags).expect("gtd7 800 km");
        let o_gtd7d = gtd7d(&input_800, &mflags).expect("gtd7d 800 km");
        assert!(o_gtd7d.density() > o_gtd7.density());
        assert_eq!(o_gtd7.d[8].to_bits(), o_gtd7d.d[8].to_bits());

        // nrlmsise00_with_lst with explicit input.lst matches nrlmsise00 bit for bit.
        let explicit = nrlmsise00_with_lst(&input_800, Some(input_800.lst)).unwrap();
        let direct = nrlmsise00(&input_800).unwrap();
        assert_eq!(explicit, direct);

        // Mutating public `Flags::switches` directly takes effect on evaluation,
        // and any nonzero `switches[0]` selects metric units.
        let mut mut_flags = Flags::standard();
        mut_flags.switches[0] = 1;
        assert_eq!(gtd7d(&input_800, &mut_flags).unwrap(), direct);
        for sw0 in [2, -1] {
            mut_flags.switches[0] = sw0;
            assert_eq!(gtd7d(&input_800, &mut_flags).unwrap(), direct);
        }

        // local_solar_time wraps accurately into [0, 24) without cancellation loss.
        assert_eq!(local_solar_time(0.0, 0.0), 0.0);
        assert_eq!(local_solar_time(86400.0, 0.0), 0.0);
        assert_eq!(local_solar_time(0.0, -75.0), 19.0);
        assert_eq!(local_solar_time(86400.0 - 1800.0, 15.0), 0.5);
        assert_eq!(local_solar_time(0.0, -1.0e-17), 0.0);
        assert!(local_solar_time(f64::NAN, 0.0).is_nan());
        assert!(local_solar_time(0.0, f64::INFINITY).is_nan());

        // Near-cancelling sec/3600 + g_long/15 and large UT seconds stay within 1 ULP.
        let delta = libm::scalbn(1.0, -30);
        let near_zero = local_solar_time(3600.0 + delta, -15.0);
        let near_zero_exact = delta / 3600.0;
        assert!(
            near_zero.to_bits().abs_diff(near_zero_exact.to_bits()) <= 1,
            "near_zero={near_zero:e}, exact={near_zero_exact:e}"
        );
        let cancel = local_solar_time(44707.68057458031, -175.6516269827132);
        let cancel_exact = 0.7086916940914276_f64;
        assert!(
            cancel.to_bits().abs_diff(cancel_exact.to_bits()) <= 1,
            "cancel={cancel:.17e}, exact={cancel_exact:.17e}"
        );
        let large_sec = local_solar_time(86_400.0 * 100.0 + 1.0, 0.0);
        let one_sec = 1.0_f64 / 3600.0;
        assert!(
            large_sec.to_bits().abs_diff(one_sec.to_bits()) <= 1,
            "large_sec={large_sec:.17e}, exact={one_sec:.17e}"
        );
    }

    #[test]
    fn negative_odd_switch9_uses_validated_ap_history() {
        let input_none = standard_input(400.0);
        let mut input_hist = standard_input(400.0);
        input_hist.ap_array = Some([100.0; 7]);

        let mut sw_m1 = [1; 24];
        sw_m1[9] = -1;
        let expected = gtd7(&input_hist, &Flags::new(sw_m1)).expect("sw9=-1 with ap_array");

        for sw9 in [-3, -5, i32::MIN + 1] {
            let mut sw = [1; 24];
            sw[9] = sw9;
            let flags = Flags::new(sw);
            assert_eq!(
                gtd7(&input_none, &flags),
                Err(AtmosphereError::MissingApArray),
                "switches[9]={sw9} with None must return MissingApArray"
            );
            assert_eq!(
                gtd7(&input_hist, &flags).expect("negative odd sw9 with ap_array"),
                expected,
                "switches[9]={sw9} must evaluate with supplied ap_array identically to -1"
            );

            let mut bad_nan = input_hist;
            bad_nan.ap_array = Some([4.0, f64::NAN, 4.0, 4.0, 4.0, 4.0, 4.0]);
            assert_eq!(
                gtd7(&bad_nan, &flags),
                Err(AtmosphereError::NonFiniteInput("ap_array"))
            );

            let mut bad_neg = input_hist;
            bad_neg.ap_array = Some([4.0, -1.0, 4.0, 4.0, 4.0, 4.0, 4.0]);
            assert_eq!(
                gtd7(&bad_neg, &flags),
                Err(AtmosphereError::OutOfDomain("ap_array"))
            );
        }

        // Negative even switches[9] sets sw[9] = 0 (daily-Ap main term off), matching 0/2.
        let mut sw_2 = [1; 24];
        sw_2[9] = 2;
        let expected_even = gtd7(&input_none, &Flags::new(sw_2)).expect("sw9=2");
        for sw9 in [-2, i32::MIN] {
            let mut sw = [1; 24];
            sw[9] = sw9;
            assert_eq!(
                gtd7(&input_none, &Flags::new(sw)).expect("negative even sw9"),
                expected_even
            );
        }

        // Supplied ap_array and scalar ap are validated regardless of switch 9 mode.
        let mut neg_ap_hist = input_hist;
        neg_ap_hist.ap = -1.0;
        assert_eq!(
            gtd7(&neg_ap_hist, &Flags::new(sw_m1)),
            Err(AtmosphereError::OutOfDomain("ap"))
        );
        let mut bad_unused_arr = input_none;
        bad_unused_arr.ap_array = Some([4.0, f64::NAN, 4.0, 4.0, 4.0, 4.0, 4.0]);
        assert_eq!(
            gtd7(&bad_unused_arr, &Flags::metric()),
            Err(AtmosphereError::NonFiniteInput("ap_array"))
        );
        bad_unused_arr.ap_array = Some([4.0, -1.0, 4.0, 4.0, 4.0, 4.0, 4.0]);
        assert_eq!(
            gtd7(&bad_unused_arr, &Flags::metric()),
            Err(AtmosphereError::OutOfDomain("ap_array"))
        );
    }

    /// Exact 2-point Gauss-Legendre quadrature of a cubic polynomial over `[a, b]`.
    fn exact_cubic_quadrature<const N: usize>(spline: &CubicSpline<N>, a: f64, b: f64) -> f64 {
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        let offset = half / libm::sqrt(3.0);
        half * (spline.evaluate(mid - offset) + spline.evaluate(mid + offset))
    }

    /// First derivatives of the spline at both ends of interval `k`, from the
    /// secant slope and the second derivatives at the ends.
    fn end_slopes<const N: usize>(spline: &CubicSpline<N>, k: usize) -> (f64, f64) {
        let h = spline.knots[k + 1] - spline.knots[k];
        let secant = (spline.values[k + 1] - spline.values[k]) / h;
        let (m0, m1) = (spline.moments[k], spline.moments[k + 1]);
        (
            secant - h * (2.0 * m0 + m1) / 6.0,
            secant + h * (m0 + 2.0 * m1) / 6.0,
        )
    }

    fn verify_spline_properties<const N: usize>(
        spline: &CubicSpline<N>,
        left: SplineEndCondition,
        right: SplineEndCondition,
    ) {
        // Exact interpolation at every knot, which also joins the values.
        for (knot, value) in spline.knots.iter().zip(&spline.values) {
            assert_eq!(spline.evaluate(*knot).to_bits(), value.to_bits());
        }

        // Endpoint boundary conditions (clamped first derivative or natural zero second derivative).
        for (condition, slope, moment) in [
            (left, end_slopes(spline, 0).0, spline.moments[0]),
            (right, end_slopes(spline, N - 2).1, spline.moments[N - 1]),
        ] {
            match condition {
                SplineEndCondition::Natural => assert_eq!(moment, 0.0),
                SplineEndCondition::Clamped(expected) => assert!(
                    (slope - expected).abs() <= 16.0 * f64::EPSILON * expected.abs().max(1.0),
                    "end slope: got {slope}, expected {expected}"
                ),
            }
        }

        // The first derivative is continuous at every interior knot; the second
        // derivatives are shared by construction.
        for k in 1..N - 1 {
            let before = end_slopes(spline, k - 1).1;
            let after = end_slopes(spline, k).0;
            assert!((before - after).abs() <= 32.0 * f64::EPSILON * after.abs().max(1.0));
        }

        // Exact definite integral from knots[0] to points across every span.
        assert_eq!(spline.integrate_from_start(spline.knots[0]), 0.0);
        let mut cumulative = 0.0;
        for k in 0..N - 1 {
            let x0 = spline.knots[k];
            let x1 = spline.knots[k + 1];
            for frac in [0.25, 0.5, 0.75, 1.0] {
                let x = x0 + frac * (x1 - x0);
                let expected = cumulative + exact_cubic_quadrature(spline, x0, x);
                let actual = spline.integrate_from_start(x);
                let scale = expected.abs().max(1.0e-12);
                assert!(
                    (actual - expected).abs() <= 16.0 * f64::EPSILON * scale,
                    "integral at x={x}: got {actual:.17e}, expected {expected:.17e}"
                );
            }
            cumulative += exact_cubic_quadrature(spline, x0, x1);
        }
    }

    #[test]
    fn cubic_spline_clamped_reproduces_cubics_for_three_to_five_nodes() {
        let poly = |x: f64| 0.004 - 0.003 * x + 0.012 * x * x - 0.007 * x * x * x;
        let poly_deriv = |x: f64| -0.003 + 0.024 * x - 0.021 * x * x;
        let poly_second = |x: f64| 0.024 - 0.042 * x;
        let poly_int = |x0: f64, x: f64| {
            let f =
                |u: f64| 0.004 * u - 0.0015 * u * u + 0.004 * u * u * u - 0.00175 * u * u * u * u;
            f(x) - f(x0)
        };

        fn check_exact_cubic<const N: usize>(
            knots: [f64; N],
            poly: impl Fn(f64) -> f64,
            poly_deriv: impl Fn(f64) -> f64,
            poly_second: impl Fn(f64) -> f64,
            poly_int: impl Fn(f64, f64) -> f64,
        ) {
            let values: [f64; N] = core::array::from_fn(|i| poly(knots[i]));
            let left = SplineEndCondition::Clamped(poly_deriv(knots[0]));
            let right = SplineEndCondition::Clamped(poly_deriv(knots[N - 1]));
            let spline = CubicSpline::new(knots, values, left, right);
            verify_spline_properties(&spline, left, right);

            for i in 0..N {
                let m_ref = poly_second(knots[i]);
                assert!(
                    (spline.moments[i] - m_ref).abs() <= 32.0 * f64::EPSILON,
                    "N={N} moment[{i}]: got {}, expected {m_ref}",
                    spline.moments[i]
                );
            }
            for step in 0..=40 {
                let x = knots[0] + (knots[N - 1] - knots[0]) * (step as f64 / 40.0);
                let y = spline.evaluate(x);
                let y_ref = poly(x);
                assert!(
                    (y - y_ref).abs() <= 16.0 * f64::EPSILON * y_ref.abs().max(1.0),
                    "N={N} eval({x}): got {y:.17e}, expected {y_ref:.17e}"
                );
                let area = spline.integrate_from_start(x);
                let area_ref = poly_int(knots[0], x);
                assert!(
                    (area - area_ref).abs() <= 16.0 * f64::EPSILON * area_ref.abs().max(1.0e-12),
                    "N={N} int({x}): got {area:.17e}, expected {area_ref:.17e}"
                );
            }
        }

        check_exact_cubic([0.0, 0.37, 1.0], poly, poly_deriv, poly_second, poly_int);
        check_exact_cubic(
            [0.0, 0.28, 0.69, 1.0],
            poly,
            poly_deriv,
            poly_second,
            poly_int,
        );
        check_exact_cubic(
            [0.0, 0.26, 0.46, 0.65, 1.0],
            poly,
            poly_deriv,
            poly_second,
            poly_int,
        );
    }

    #[test]
    fn cubic_spline_natural_and_mixed_ends_for_three_to_five_nodes() {
        // 3-node non-uniform natural spline has closed-form interior moment
        // M_1 = 3 * (d_1 - d_0) / (h_0 + h_1).
        let k3 = [0.0, 0.35, 1.0];
        let v3 = [0.0022, 0.0051, 0.0044];
        let h0 = k3[1] - k3[0];
        let h1 = k3[2] - k3[1];
        let m1_exact = 3.0 * ((v3[2] - v3[1]) / h1 - (v3[1] - v3[0]) / h0) / (h0 + h1);
        let sp3_nat = CubicSpline::new(
            k3,
            v3,
            SplineEndCondition::Natural,
            SplineEndCondition::Natural,
        );
        assert_eq!(sp3_nat.moments[0], 0.0);
        assert_eq!(sp3_nat.moments[2], 0.0);
        assert!((sp3_nat.moments[1] - m1_exact).abs() <= 4.0 * f64::EPSILON * m1_exact.abs());
        verify_spline_properties(
            &sp3_nat,
            SplineEndCondition::Natural,
            SplineEndCondition::Natural,
        );

        // 4-node and 5-node profiles across natural, clamped, and mixed end conditions.
        let k4 = [0.0, 0.39, 0.67, 1.0];
        let v4 = [0.0048, 0.0038, 0.0036, 0.0043];
        let k5 = [0.0, 0.26, 0.46, 0.65, 1.0];
        let v5 = [0.0022, 0.0036, 0.0048, 0.0068, 0.0047];

        for (left, right) in [
            (SplineEndCondition::Natural, SplineEndCondition::Natural),
            (
                SplineEndCondition::Clamped(0.0035),
                SplineEndCondition::Natural,
            ),
            (
                SplineEndCondition::Natural,
                SplineEndCondition::Clamped(-0.0042),
            ),
            (
                SplineEndCondition::Clamped(0.0035),
                SplineEndCondition::Clamped(-0.0042),
            ),
        ] {
            let sp3 = CubicSpline::new(k3, v3, left, right);
            verify_spline_properties(&sp3, left, right);

            let sp4 = CubicSpline::new(k4, v4, left, right);
            verify_spline_properties(&sp4, left, right);

            let sp5 = CubicSpline::new(k5, v5, left, right);
            verify_spline_properties(&sp5, left, right);
        }
    }
}
