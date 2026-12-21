//! Coordinate transformations and Earth orientation.

use crate::astro::frames::nutation::{
    build_skyfield_nutation_matrix_unchecked, iau2000a_at_tt_centuries,
    mean_obliquity_at_centuries, orbit_fit_equinox_complementary_terms,
    skyfield_equation_of_the_equinoxes_complimentary_terms_unchecked,
    skyfield_iau2000a_radians_unchecked, skyfield_mean_obliquity_radians_unchecked,
};
use crate::astro::frames::precession::{
    build_icrs_to_j2000, compute_skyfield_precession_matrix_unchecked, mean_of_date_rotation,
    mean_of_date_rotation_field,
};
use crate::astro::math::ad::Grad;
use crate::astro::math::dyadic::{round_binary64, sum_products, BINARY64_SHIFT};
use crate::astro::math::mat3::{inline_mxmxm, inline_rxr, inline_tr, Mat3};
use crate::astro::math::rotation::{FieldRotation, Rotation};
use crate::astro::math::sincos_exact;
use crate::astro::time::eop::{DegradeReason, Validated, ValidityMode};
use crate::astro::time::{civil, scales::TimeScales};
use crate::astro::{
    constants::astro::{AU_KM, AU_M},
    constants::earth::{WGS84_A_M, WGS84_E2},
    constants::geometry::AZIMUTH_ZENITH_EPS,
    constants::models::proj::{
        HALF_PI as PROJ_HALF_PI, RAD_TO_DEG as PROJ_RAD_TO_DEG, WGS84_A_M as PROJ_WGS84_A_M,
        WGS84_B_M as PROJ_WGS84_B_M, WGS84_E2S as PROJ_WGS84_E2S, WGS84_ES as PROJ_WGS84_ES,
    },
    constants::time::{DAYS_PER_JULIAN_CENTURY, J2000_JD, SECONDS_PER_DAY},
};
use crate::validate;

const TAU: f64 = std::f64::consts::TAU;
const ARCSECONDS_TO_RADIANS: f64 = 4.848_136_811_095_36e-6;

/// Error returned when public frame-transform inputs are outside the valid domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FrameTransformError {
    /// A transform input was non-finite or otherwise invalid.
    #[error("invalid frame transform {field}: {reason}")]
    InvalidInput {
        /// Static input label selected by the validation or time-conversion failure.
        field: &'static str,
        /// Static explanation paired with `field` for the failure.
        reason: &'static str,
    },
    /// The transform reads UT1 (Earth rotation), and the instant lies outside
    /// the UT1 table, so [`TimeScales::ut1_degraded`] is set and UT1 comes from
    /// the long-term delta-T curve rather than the table. Use
    /// [`with_ut1_validity`] with [`ValidityMode::Permissive`] to accept it.
    #[error("frame transform reads UT1, but the {reason}")]
    Ut1OutsideCoverage {
        /// Which side of the UT1 table the instant lies on.
        reason: DegradeReason,
    },
}

/// Refuse time scales whose UT1 lies outside the UT1 table.
fn require_table_ut1(ts: &TimeScales) -> Result<(), FrameTransformError> {
    match ts.ut1_degraded {
        Some(reason) => Err(FrameTransformError::Ut1OutsideCoverage { reason }),
        None => Ok(()),
    }
}

/// Validate time scales for a transform that reads UT1 (Earth rotation).
fn validate_ut1_time_scales(ts: &TimeScales) -> Result<(), FrameTransformError> {
    validate_time_scales(ts)?;
    require_table_ut1(ts)
}

/// Run a computation that reads UT1 under an explicit [`ValidityMode`].
///
/// The transforms that read UT1 (the sidereal times, GCRS/ITRS in either
/// direction, the mean-of-date to ITRS rotation, and GCRS topocentric) refuse
/// time scales whose [`TimeScales::ut1_degraded`] is set, with
/// [`FrameTransformError::Ut1OutsideCoverage`], and so does every entry point
/// built on them. This is the permissive route for any of them that takes
/// caller-supplied time scales (for example
/// [`crate::astro::bodies::observe::observe_with_time_scales`],
/// [`crate::astro::bodies::sun_moon::sun_moon_ecef`] or
/// [`crate::astro::frames::EarthOrientation::from_time_scales`]); entry points
/// that build their own time scales have a `_with_validity` variant instead.
///
/// - [`ValidityMode::Strict`] refuses such time scales before running
///   `compute`, as the transform itself would.
/// - [`ValidityMode::Permissive`] runs `compute` with the long-term UT1
///   accepted and returns the result with the departure in
///   [`Validated::degraded`].
///
/// Inside the table both modes return the result with `degraded == None`.
///
/// ```
/// use sidereon_core::astro::frames::transforms::{
///     gcrs_to_itrs_matrix, with_ut1_validity, FrameTransformError,
/// };
/// use sidereon_core::astro::time::{DegradeReason, TimeScales, ValidityMode};
///
/// let ts = TimeScales::from_utc(2100, 1, 1, 0, 0, 0.0).unwrap();
/// assert_eq!(
///     gcrs_to_itrs_matrix(&ts),
///     Err(FrameTransformError::Ut1OutsideCoverage {
///         reason: DegradeReason::AfterCoverage
///     })
/// );
/// let accepted = with_ut1_validity(&ts, ValidityMode::Permissive, gcrs_to_itrs_matrix).unwrap();
/// assert_eq!(accepted.degraded, Some(DegradeReason::AfterCoverage));
/// ```
pub fn with_ut1_validity<T, E>(
    ts: &TimeScales,
    mode: ValidityMode,
    compute: impl FnOnce(&TimeScales) -> Result<T, E>,
) -> Result<Validated<T>, E>
where
    E: From<FrameTransformError>,
{
    let gate = Ut1Gate::new(mode);
    let accepted = gate.admit(*ts)?;
    let value = compute(&accepted)?;
    Ok(gate.finish(value)?)
}

/// The UT1 policy of one call to an entry point that reads UT1, possibly at
/// many instants.
///
/// Every time scales the call evaluates pass through [`Ut1Gate::admit`]. Under
/// [`ValidityMode::Strict`] an instant outside the UT1 table is refused and the
/// refusal is also remembered, so a search that scores an instant it cannot
/// evaluate (as below the horizon, say) still fails in [`Ut1Gate::finish`]
/// instead of returning a partial result. Under [`ValidityMode::Permissive`]
/// the instant is accepted and the departure is remembered for the result.
/// When a call departs on both sides of the table, the first departure is the
/// one reported.
#[derive(Debug)]
pub(crate) struct Ut1Gate {
    mode: ValidityMode,
    departure: core::cell::Cell<Option<DegradeReason>>,
    refused: core::cell::Cell<Option<DegradeReason>>,
}

impl Ut1Gate {
    pub(crate) fn new(mode: ValidityMode) -> Self {
        Self {
            mode,
            departure: core::cell::Cell::new(None),
            refused: core::cell::Cell::new(None),
        }
    }

    /// The mode this gate applies.
    pub(crate) fn mode(&self) -> ValidityMode {
        self.mode
    }

    /// Admit `ts` under the gate's mode: unchanged inside the table; outside
    /// it refused (Strict) or returned with `ut1_degraded` cleared so the
    /// transforms accept it (Permissive).
    pub(crate) fn admit(&self, ts: TimeScales) -> Result<TimeScales, FrameTransformError> {
        self.note(ts.ut1_degraded)?;
        Ok(TimeScales {
            ut1_degraded: None,
            ..ts
        })
    }

    /// Pass a departure through the gate's policy: refused under Strict,
    /// remembered under Permissive. [`Ut1Gate::admit`] uses it for time
    /// scales; it also takes a departure that arrives inside a value the
    /// caller built under [`ValidityMode::Permissive`] (an
    /// [`crate::astro::frames::EarthOrientation`], say).
    pub(crate) fn note(&self, departure: Option<DegradeReason>) -> Result<(), FrameTransformError> {
        let Some(reason) = departure else {
            return Ok(());
        };
        match self.mode {
            ValidityMode::Strict => {
                if self.refused.get().is_none() {
                    self.refused.set(Some(reason));
                }
                Err(FrameTransformError::Ut1OutsideCoverage { reason })
            }
            ValidityMode::Permissive => {
                if self.departure.get().is_none() {
                    self.departure.set(Some(reason));
                }
                Ok(())
            }
        }
    }

    /// The call's result: refused if any admitted instant was refused,
    /// otherwise `value` with the first accepted departure.
    pub(crate) fn finish<T>(&self, value: T) -> Result<Validated<T>, FrameTransformError> {
        if let Some(reason) = self.refused.get() {
            return Err(FrameTransformError::Ut1OutsideCoverage { reason });
        }
        Ok(Validated {
            value,
            degraded: self.departure.get(),
        })
    }
}

fn invalid_input(field: &'static str, reason: &'static str) -> FrameTransformError {
    FrameTransformError::InvalidInput { field, reason }
}

pub(crate) fn non_finite(error: validate::FieldError) -> FrameTransformError {
    invalid_input(error.field(), "must be finite")
}

pub(crate) fn validate_vec3(
    field: &'static str,
    values: &[f64; 3],
) -> Result<(), FrameTransformError> {
    for value in values {
        if !value.is_finite() {
            return Err(invalid_input(field, "components must be finite"));
        }
    }
    Ok(())
}

fn validate_tuple3(field: &'static str, values: Vec3) -> Result<Vec3, FrameTransformError> {
    if values.0.is_finite() && values.1.is_finite() && values.2.is_finite() {
        Ok(values)
    } else {
        Err(invalid_input(field, "components must be finite"))
    }
}

fn validate_array3(field: &'static str, values: [f64; 3]) -> Result<[f64; 3], FrameTransformError> {
    validate_vec3(field, &values)?;
    Ok(values)
}

fn validate_mat3(field: &'static str, values: Mat3) -> Result<Mat3, FrameTransformError> {
    for row in &values {
        validate_vec3(field, row)?;
    }
    Ok(values)
}

fn validate_time_scales(ts: &TimeScales) -> Result<(), FrameTransformError> {
    validate::finite(ts.jd_whole, "jd_whole").map_err(non_finite)?;
    validate::finite(ts.ut1_fraction, "ut1_fraction").map_err(non_finite)?;
    validate::finite(ts.tt_fraction, "tt_fraction").map_err(non_finite)?;
    validate::finite(ts.tdb_fraction, "tdb_fraction").map_err(non_finite)?;
    validate::finite(ts.jd_ut1, "jd_ut1").map_err(non_finite)?;
    validate::finite(ts.jd_tt, "jd_tt").map_err(non_finite)?;
    validate::finite(ts.jd_tdb, "jd_tdb")
        .map(|_| ())
        .map_err(non_finite)
}

fn validate_polar_motion(pole: PolarMotion) -> Result<(), FrameTransformError> {
    validate::finite(pole.xp_rad, "xp_rad").map_err(non_finite)?;
    validate::finite(pole.yp_rad, "yp_rad")
        .map(|_| ())
        .map_err(non_finite)
}

pub(crate) fn validate_geodetic_degrees_km(
    latitude_deg: f64,
    longitude_deg: f64,
    altitude_km: f64,
) -> Result<(), FrameTransformError> {
    validate::finite(latitude_deg, "latitude_deg").map_err(non_finite)?;
    if !(-90.0..=90.0).contains(&latitude_deg) {
        return Err(invalid_input("latitude_deg", "must be in [-90, 90]"));
    }
    validate::finite(longitude_deg, "longitude_deg").map_err(non_finite)?;
    if !(-180.0..=180.0).contains(&longitude_deg) {
        return Err(invalid_input("longitude_deg", "must be in [-180, 180]"));
    }
    validate::finite(altitude_km, "altitude_km")
        .map(|_| ())
        .map_err(non_finite)
}

/// A bare Cartesian triple (km or km/s depending on context).
///
/// This is the internal compute-layer return shape. Typed input structs
/// ([`TemeStateKm`], [`GeodeticStationKm`]) bundle the public entry points'
/// arguments, but the numerics below operate on raw triples to preserve the
/// original operation order exactly.
pub type Vec3 = (f64, f64, f64);

/// TEME-frame position and velocity (km, km/s): the input to
/// [`teme_to_gcrs_compute`].
pub struct TemeStateKm {
    /// TEME position `(x, y, z)` in kilometers, rotated by the shared
    /// TEME/GCRS matrix; the Skyfield-compatible path converts through AU.
    pub position_km: [f64; 3],
    /// TEME velocity `(vx, vy, vz)` in kilometers per second, rotated by the
    /// shared TEME/GCRS matrix; the Skyfield-compatible path uses AU/day.
    pub velocity_km_s: [f64; 3],
}

/// Geodetic ground-station position (WGS84) for topocentric look angles.
pub struct GeodeticStationKm {
    /// WGS84 geodetic latitude in degrees, constrained to `[-90, 90]` and
    /// used for the ellipsoidal station position and ENU north/up axes.
    pub latitude_deg: f64,
    /// WGS84 geodetic longitude in degrees, constrained to `[-180, 180]` and
    /// used for the station ECEF longitude and ENU east/north axes.
    pub longitude_deg: f64,
    /// Signed WGS84 ellipsoidal height in kilometers; it must be finite but
    /// is otherwise added directly to the ellipsoid radii.
    pub altitude_km: f64,
}

/// Polar-motion coordinates of the Celestial Intermediate Pole.
///
/// `xp_rad` and `yp_rad` are radians. The embedded EOP table currently carries
/// UT1-UTC only, so the historical transforms use [`PolarMotion::ZERO`] by
/// default. Precision callers with pole coordinates should use the explicit
/// `*_with_polar_motion` entry points below.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolarMotion {
    /// IERS x-pole coordinate in radians, used as the `R_y(xp)` angle in the
    /// polar-motion matrix.
    pub xp_rad: f64,
    /// IERS y-pole coordinate in radians, used as the `R_x(yp)` angle in the
    /// polar-motion matrix.
    pub yp_rad: f64,
}

impl PolarMotion {
    /// No polar-motion rotation; preserves the historical transform exactly.
    pub const ZERO: Self = Self {
        xp_rad: 0.0,
        yp_rad: 0.0,
    };

    /// Construct polar-motion coordinates from radians.
    pub fn from_radians(xp_rad: f64, yp_rad: f64) -> Result<Self, FrameTransformError> {
        validate::finite(xp_rad, "xp_rad").map_err(non_finite)?;
        validate::finite(yp_rad, "yp_rad").map_err(non_finite)?;
        Ok(Self { xp_rad, yp_rad })
    }

    /// Construct polar-motion coordinates from arcseconds.
    pub fn from_arcseconds(xp_arcsec: f64, yp_arcsec: f64) -> Result<Self, FrameTransformError> {
        validate::finite(xp_arcsec, "xp_arcsec").map_err(non_finite)?;
        validate::finite(yp_arcsec, "yp_arcsec").map_err(non_finite)?;
        Self::from_radians(
            xp_arcsec * ARCSECONDS_TO_RADIANS,
            yp_arcsec * ARCSECONDS_TO_RADIANS,
        )
    }

    fn is_zero(self) -> bool {
        self.xp_rad == 0.0 && self.yp_rad == 0.0
    }
}

impl Default for PolarMotion {
    fn default() -> Self {
        Self::ZERO
    }
}

/// Final matrix-vector multiply using explicit FMA.
/// This matches numpy's vectorized behavior.
fn mat3_vec3_mul_fma(r: &Mat3, p: &[f64; 3]) -> [f64; 3] {
    let mut result = [0.0_f64; 3];
    for i in 0..3 {
        let sum = r[i][0] * p[0];
        let sum = libm::fma(r[i][1], p[1], sum);
        let sum = libm::fma(r[i][2], p[2], sum);
        result[i] = sum;
    }
    result
}

fn build_rot_z(angle: f64) -> Mat3 {
    let c = libm::cos(angle);
    let s = libm::sin(angle);
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

/// IERS polar-motion matrix, omitting the tiny TIO locator term `s'`.
///
/// The matrix maps TIRS pseudo-Earth-fixed coordinates to ITRS:
/// `W = R_y(xp) * R_x(yp)`, whose small-angle form is
/// `[[1, 0, xp], [0, 1, -yp], [-xp, yp, 1]]`.
pub fn polar_motion_matrix(pole: PolarMotion) -> Result<Mat3, FrameTransformError> {
    validate_polar_motion(pole)?;
    validate_mat3("polar_motion_matrix", polar_motion_matrix_unchecked(pole))
}

fn polar_motion_matrix_unchecked(pole: PolarMotion) -> Mat3 {
    if pole.is_zero() {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }

    let cx = libm::cos(pole.xp_rad);
    let sx = libm::sin(pole.xp_rad);
    let cy = libm::cos(pole.yp_rad);
    let sy = libm::sin(pole.yp_rad);

    [
        [cx, sx * sy, sx * cy],
        [0.0, cy, -sy],
        [-sx, cx * sy, cx * cy],
    ]
}

fn apply_polar_motion_to_itrs_matrix(mat: Mat3, pole: PolarMotion) -> Mat3 {
    if pole.is_zero() {
        mat
    } else {
        inline_rxr(&polar_motion_matrix_unchecked(pole), &mat)
    }
}

fn earth_rotation_angle(jd_whole: f64, ut1_fraction: f64) -> f64 {
    let days_since_j2000 = jd_whole - J2000_JD + ut1_fraction;
    let th = 0.7790572732640 + 0.00273781191135448 * days_since_j2000;
    (th.rem_euclid(1.0) + jd_whole.rem_euclid(1.0) + ut1_fraction).rem_euclid(1.0) + 0.0
}

pub(crate) fn compute_theta_gmst1982(jd_whole: f64, ut1_fraction: f64) -> f64 {
    let t = (jd_whole - J2000_JD + ut1_fraction) / DAYS_PER_JULIAN_CENTURY;
    let g = 67310.54841 + (8640184.812866 + (0.093104 + (-6.2e-6) * t) * t) * t;
    let turns = jd_whole.rem_euclid(1.0) + ut1_fraction + (g / SECONDS_PER_DAY).rem_euclid(1.0);
    (turns.rem_euclid(1.0) + 0.0) * TAU
}

fn sidereal_time_hours(jd_whole: f64, ut1_fraction: f64, tdb_fraction: f64) -> f64 {
    let theta = earth_rotation_angle(jd_whole, ut1_fraction);
    sidereal_hours_from_rotation(jd_whole, tdb_fraction, theta)
}

fn sidereal_hours_from_rotation(jd_whole: f64, tdb_fraction: f64, theta: f64) -> f64 {
    let t = (jd_whole - J2000_JD + tdb_fraction) / DAYS_PER_JULIAN_CENTURY;
    let st = 0.014506
        + ((((-0.0000000368 * t - 0.000029956) * t - 0.00000044) * t + 1.3915817) * t
            + 4612.156534)
            * t;
    let mut result = (st / 54000.0 + theta * 24.0) % 24.0;
    if result < 0.0 {
        result += 24.0;
    }
    result
}

fn gast_hours(ts: &TimeScales, dpsi: f64) -> f64 {
    let gmst_hours = sidereal_time_hours(ts.jd_whole, ts.ut1_fraction, ts.tdb_fraction);
    let c_terms = skyfield_equation_of_the_equinoxes_complimentary_terms_unchecked(ts.jd_tt);
    apparent_sidereal_hours(ts, dpsi, gmst_hours, c_terms)
}

fn apparent_sidereal_hours(ts: &TimeScales, dpsi: f64, gmst_hours: f64, c_terms: f64) -> f64 {
    let mean_ob = skyfield_mean_obliquity_radians_unchecked(ts.jd_tdb);
    let eq_eq = dpsi * libm::cos(mean_ob) + c_terms;
    let mut gast_hours = (gmst_hours + eq_eq / TAU * 24.0) % 24.0;
    if gast_hours < 0.0 {
        gast_hours += 24.0;
    }
    gast_hours
}

/// GCRS to ITRS rotation used by the 4.3.0 state fit.
pub(crate) fn trust_region_itrs_rotation(ts: &TimeScales) -> Result<Mat3, FrameTransformError> {
    validate_ut1_time_scales(ts)?;
    let t = (ts.jd_tt - J2000_JD) / DAYS_PER_JULIAN_CENTURY;
    let (dpsi, deps) = iau2000a_at_tt_centuries(t);
    let mean_ob = skyfield_mean_obliquity_radians_unchecked(ts.jd_tdb);
    let n = build_skyfield_nutation_matrix_unchecked(mean_ob, mean_ob + deps, dpsi);
    let p = compute_skyfield_precession_matrix_unchecked(ts.jd_tdb);
    let b = build_icrs_to_j2000();
    let m = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut sum = 0.0;
            let mut correction = 0.0;
            for (nij, row) in n[i].iter().zip(p) {
                for (pjk, row) in row.iter().zip(b) {
                    let term = nij * pjk * row[j] - correction;
                    let next = sum + term;
                    correction = (next - sum) - term;
                    sum = next;
                }
            }
            sum
        })
    });
    let days = ts.jd_whole - J2000_JD + ts.ut1_fraction;
    let turns = 0.7790572732640 + 0.00273781191135448 * days;
    let theta = (turns % 1.0 + ts.jd_whole % 1.0 + ts.ut1_fraction).rem_euclid(1.0);
    let gmst = sidereal_hours_from_rotation(ts.jd_whole, ts.tdb_fraction, theta);
    let gast = apparent_sidereal_hours(
        ts,
        dpsi,
        gmst,
        orbit_fit_equinox_complementary_terms(ts.jd_tt),
    );
    Ok(inline_rxr(&build_rot_z(-(gast / 24.0 * TAU)), &m))
}

/// Greenwich Mean Sidereal Time for an instant, radians in `[0, 2pi)`.
///
/// The IAU 2006 GMST of IERS Conventions (2010) Equation (5.32) (Capitaine et
/// al., 2003): the Earth rotation angle at UT1 plus
/// `0.014506" + 4612.156534" t + 1.3915817" t^2 - 0.00000044" t^3 -
/// 0.000029956" t^4 - 0.0000000368" t^5`, with `t` in Julian centuries from
/// J2000.0. As in Skyfield, `t` is formed from the TDB day fraction; the
/// Conventions use TT, and the two differ by under 2 ms of time, which moves
/// the polynomial by under 1e-13 rad. It is the GMST the GCRS/ITRS transforms
/// build their apparent sidereal time on, operation for operation. The TEME
/// rotation and [`greenwich_mean_sidereal_time_radians_from_j2000_seconds`]
/// use the IAU 1982 GMST instead.
pub fn greenwich_mean_sidereal_time_radians(ts: &TimeScales) -> Result<f64, FrameTransformError> {
    validate_ut1_time_scales(ts)?;
    let radians = greenwich_mean_sidereal_time_radians_unchecked(ts);
    validate::finite(radians, "gmst_radians").map_err(non_finite)?;
    Ok(radians)
}

fn greenwich_mean_sidereal_time_radians_unchecked(ts: &TimeScales) -> f64 {
    let hours = sidereal_time_hours(ts.jd_whole, ts.ut1_fraction, ts.tdb_fraction);
    hours / 24.0 * TAU
}

/// IAU 1982 GMST in radians from continuous seconds past J2000.
///
/// The input epoch is treated as UT1 for this thin drag helper. It evaluates
/// the IAU 1982 GMST polynomial the TEME rotation uses, not the ERA-based
/// IAU 2006 GMST of [`greenwich_mean_sidereal_time_radians`].
pub fn greenwich_mean_sidereal_time_radians_from_j2000_seconds(
    sec: f64,
) -> Result<f64, FrameTransformError> {
    validate::finite(sec, "sec").map_err(non_finite)?;
    let (jd_whole, ut1_fraction) = civil::split_julian_date_add_seconds(J2000_JD, 0.0, sec);
    let mut radians = compute_theta_gmst1982(jd_whole, ut1_fraction) % TAU;
    if radians < 0.0 {
        radians += TAU;
    }
    validate::finite(radians, "gmst_radians").map_err(non_finite)?;
    Ok(radians)
}

/// Greenwich Apparent Sidereal Time for an instant, radians in `[0, 2pi)`.
///
/// GMST plus the equation of the equinoxes (nutation in longitude projected on
/// the true equator, with the IAU 2000 complementary terms). A thin wrapper over
/// the existing private GAST computation; bit-identical to the value the
/// GCRS<->ITRS transforms apply.
pub fn greenwich_apparent_sidereal_time_radians(
    ts: &TimeScales,
) -> Result<f64, FrameTransformError> {
    validate_ut1_time_scales(ts)?;
    let radians = greenwich_apparent_sidereal_time_radians_unchecked(ts);
    validate::finite(radians, "gast_radians").map_err(non_finite)?;
    Ok(radians)
}

fn greenwich_apparent_sidereal_time_radians_unchecked(ts: &TimeScales) -> f64 {
    let (dpsi, _deps) = skyfield_iau2000a_radians_unchecked(ts.jd_tt);
    gast_hours(ts, dpsi) * TAU / 24.0
}

fn true_of_date_matrix(ts: &TimeScales, dpsi: f64, deps: f64) -> Mat3 {
    let mean_ob = skyfield_mean_obliquity_radians_unchecked(ts.jd_tdb);
    let n = build_skyfield_nutation_matrix_unchecked(mean_ob, mean_ob + deps, dpsi);
    let p = compute_skyfield_precession_matrix_unchecked(ts.jd_tdb);
    inline_mxmxm(&n, &p, &build_icrs_to_j2000())
}

/// Build the TEME->GCRS rotation matrix T from time scales.
fn teme_to_gcrs_rotation(ts: &TimeScales, m: &Mat3, gast_hours: f64) -> Mat3 {
    let gast = gast_hours / 24.0 * TAU;
    let theta = compute_theta_gmst1982(ts.jd_whole, ts.ut1_fraction);
    inline_tr(&inline_rxr(&build_rot_z(theta - gast), m))
}

/// Build the 3x3 TEME->GCRS rotation matrix `R` for a given epoch.
///
/// Maps a position vector `r_teme` in True Equator Mean Equinox (TEME) to
/// Geocentric Celestial Reference System (GCRS) via `r_gcrs = R * r_teme`,
/// and rotates a 3x3 TEME position covariance `P_teme` into GCRS via
/// `P_gcrs = R * P_teme * R^T`.
///
/// Uses the same precession, nutation, and equation-of-equinoxes rotation as
/// [`teme_to_gcrs_compute`] (`skyfield_compat = false`) and
/// [`crate::astro::tca::tca_collision_probability`].
///
/// ```
/// use sidereon_core::astro::frames::transforms::teme_to_gcrs_matrix;
/// use sidereon_core::astro::math::mat3::{inline_rxr, inline_tr};
/// use sidereon_core::astro::time::TimeScales;
///
/// let ts = TimeScales::from_utc(2020, 7, 2, 17, 28, 42.0).unwrap();
/// let r = teme_to_gcrs_matrix(&ts).unwrap();
/// let p_teme = [[1.0, 0.2, 0.0], [0.2, 4.0, 0.0], [0.0, 0.0, 0.5]];
/// let p_gcrs = inline_rxr(&r, &inline_rxr(&p_teme, &inline_tr(&r)));
/// assert!((p_gcrs[0][1] - p_gcrs[1][0]).abs() < 1.0e-15);
/// ```
pub fn teme_to_gcrs_matrix(ts: &TimeScales) -> Result<Mat3, FrameTransformError> {
    validate_time_scales(ts)?;
    validate_mat3("teme_to_gcrs_matrix", teme_to_gcrs_matrix_unchecked(ts))
}

/// Build the TEME->GCRS rotation matrix T from time scales without validation.
pub(crate) fn teme_to_gcrs_matrix_unchecked(ts: &TimeScales) -> Mat3 {
    let (dpsi, deps) = skyfield_iau2000a_radians_unchecked(ts.jd_tt);
    let m = true_of_date_matrix(ts, dpsi, deps);
    teme_to_gcrs_rotation(ts, &m, gast_hours(ts, dpsi))
}

fn teme_to_gcrs_matrix_for_state(ts: &TimeScales, skyfield_compat: bool) -> Mat3 {
    if !skyfield_compat {
        return teme_to_gcrs_matrix_unchecked(ts);
    }
    let (dpsi, deps) = iau2000a_at_tt_centuries((ts.jd_tt - J2000_JD) / DAYS_PER_JULIAN_CENTURY);
    let m = true_of_date_matrix(ts, dpsi, deps);
    teme_to_gcrs_rotation(ts, &m, gast_hours(ts, dpsi))
}

/// Standard (non-FMA) matrix-vector multiply.
pub fn mat3_vec3_mul(r: &Mat3, p: &[f64; 3]) -> Result<[f64; 3], FrameTransformError> {
    validate_mat3("matrix", *r)?;
    validate_vec3("vector", p)?;
    let ordinary = mat3_vec3_mul_unchecked(r, p);
    let result = core::array::from_fn(|i| {
        if ordinary[i].is_finite() {
            ordinary[i]
        } else {
            exact_dot(r[i], *p)
        }
    });
    validate_array3("matrix_vector_product", result)
}

fn exact_dot(row: [f64; 3], vector: [f64; 3]) -> f64 {
    sum_products(row, vector).map_or(f64::NAN, |sum| round_binary64(&sum, 2 * BINARY64_SHIFT))
}

/// Each component starts from positive zero and adds the three products in
/// order, as NumPy's `einsum` evaluates Skyfield's matrix-vector product.
pub(crate) fn mat3_vec3_mul_unchecked(r: &Mat3, p: &[f64; 3]) -> [f64; 3] {
    core::array::from_fn(|i| {
        let mut sum = 0.0;
        for j in 0..3 {
            sum += r[i][j] * p[j];
        }
        sum
    })
}

/// Core TEME->GCRS transform. Returns ((px,py,pz), (vx,vy,vz)).
pub fn teme_to_gcrs_compute(
    state: &TemeStateKm,
    ts: &TimeScales,
    skyfield_compat: bool,
) -> Result<(Vec3, Vec3), FrameTransformError> {
    validate_time_scales(ts)?;
    apply_teme_to_gcrs(
        state,
        &teme_to_gcrs_matrix_for_state(ts, skyfield_compat),
        skyfield_compat,
    )
}

fn apply_teme_to_gcrs(
    state: &TemeStateKm,
    matrix: &Mat3,
    skyfield_compat: bool,
) -> Result<(Vec3, Vec3), FrameTransformError> {
    validate_vec3("position_km", &state.position_km)?;
    validate_vec3("velocity_km_s", &state.velocity_km_s)?;
    let (position, velocity) = apply_teme_to_gcrs_unchecked(state, matrix, skyfield_compat);
    Ok((
        validate_tuple3("gcrs_position_km", position)?,
        validate_tuple3("gcrs_velocity_km_s", velocity)?,
    ))
}

fn apply_teme_to_gcrs_unchecked(
    state: &TemeStateKm,
    t: &Mat3,
    skyfield_compat: bool,
) -> (Vec3, Vec3) {
    let r_au = state.position_km.map(|x| x / AU_KM);
    let v_au_d = state.velocity_km_s.map(|v| v / AU_KM * SECONDS_PER_DAY);
    let multiply = if skyfield_compat {
        mat3_vec3_mul_fma
    } else {
        mat3_vec3_mul_unchecked
    };
    let r_au = multiply(t, &r_au);
    let v_au_d = multiply(t, &v_au_d);
    let r: [f64; 3] = core::array::from_fn(|i| {
        let value = r_au[i] * AU_KM;
        if value.is_finite() {
            value
        } else {
            exact_dot(t[i], state.position_km)
        }
    });
    let v: [f64; 3] = core::array::from_fn(|i| {
        let scale = AU_KM / SECONDS_PER_DAY;
        if skyfield_compat {
            let value = v_au_d[i] * AU_KM / SECONDS_PER_DAY;
            if value.is_finite() {
                return value;
            }
        }
        let value = v_au_d[i] * scale;
        if value.is_finite() {
            value
        } else {
            exact_dot(t[i], state.velocity_km_s)
        }
    });
    ((r[0], r[1], r[2]), (v[0], v[1], v[2]))
}

/// Core GCRS->TEME transform. Returns ((px,py,pz), (vx,vy,vz)).
///
/// This is the rotational inverse of [`teme_to_gcrs_compute`]: it uses the
/// transpose of the same orthogonal matrix and adds no new precession or
/// nutation math.
pub fn gcrs_to_teme_compute(
    state: &TemeStateKm,
    ts: &TimeScales,
    skyfield_compat: bool,
) -> Result<(Vec3, Vec3), FrameTransformError> {
    validate_time_scales(ts)?;
    validate_vec3("position_km", &state.position_km)?;
    validate_vec3("velocity_km_s", &state.velocity_km_s)?;
    let (position, velocity) = gcrs_to_teme_compute_unchecked(state, ts, skyfield_compat);
    Ok((
        validate_tuple3("teme_position_km", position)?,
        validate_tuple3("teme_velocity_km_s", velocity)?,
    ))
}

fn gcrs_to_teme_compute_unchecked(
    state: &TemeStateKm,
    ts: &TimeScales,
    skyfield_compat: bool,
) -> (Vec3, Vec3) {
    apply_teme_to_gcrs_unchecked(
        state,
        &inline_tr(&teme_to_gcrs_matrix_for_state(ts, skyfield_compat)),
        skyfield_compat,
    )
}

// ---------------------------------------------------------------------------
// GCRS -> ITRS (Earth-fixed / ECEF)
// ---------------------------------------------------------------------------

/// GCRS to true equator and equinox of date rotation.
///
/// Composes the IAU 2000A nutation matrix with
/// [`gcrs_to_mean_of_date_matrix`]. Both rotations use split TT.
pub fn gcrs_to_true_of_date_matrix(ts: &TimeScales) -> Result<Mat3, FrameTransformError> {
    let t = mean_of_date_tt_centuries(ts)?;
    validate_mat3(
        "gcrs_to_true_of_date_matrix",
        true_of_date_at_tt_centuries(t),
    )
}

/// Skyfield 1.54's GCRS to true equator and equinox of date rotation: the
/// IAU 2000A nutation at `jd_tt` times Skyfield's precession at `jd_tdb` and
/// its ICRS frame bias, in Skyfield's triple-product order.
pub(crate) fn skyfield_gcrs_to_true_of_date_matrix(
    ts: &TimeScales,
) -> Result<Mat3, FrameTransformError> {
    validate::finite(ts.jd_tt, "jd_tt").map_err(non_finite)?;
    validate::finite(ts.jd_tdb, "jd_tdb").map_err(non_finite)?;
    let (dpsi, deps) = skyfield_iau2000a_radians_unchecked(ts.jd_tt);
    validate_mat3(
        "skyfield_gcrs_to_true_of_date_matrix",
        true_of_date_matrix(ts, dpsi, deps),
    )
}

fn true_of_date_at_tt_centuries(t: f64) -> Mat3 {
    let (dpsi, deps) = iau2000a_at_tt_centuries(t);
    let mean_ob = mean_obliquity_at_centuries(t);
    let n = build_skyfield_nutation_matrix_unchecked(mean_ob, mean_ob + deps, dpsi);
    inline_rxr(&n, &gcrs_to_mean_of_date_at_tt_centuries(t).matrix())
}

/// Third row of [`gcrs_to_true_of_date_matrix`] at TT seconds since J2000:
/// the celestial pole unit vector expressed in GCRS.
pub(crate) fn celestial_pole_gcrs_unchecked(tt_seconds: f64) -> [f64; 3] {
    true_of_date_at_tt_centuries(seconds_to_centuries(tt_seconds))[2]
}

/// Build the GCRS->ITRS rotation matrix for a given time.
///
/// This combines precession, nutation, and Earth rotation with zero polar
/// motion. Use
/// [`gcrs_to_itrs_matrix_with_polar_motion`] when `xp`/`yp` pole coordinates are
/// available.
pub fn gcrs_to_itrs_matrix(ts: &TimeScales) -> Result<Mat3, FrameTransformError> {
    validate_ut1_time_scales(ts)?;
    validate_mat3("gcrs_to_itrs_matrix", gcrs_to_itrs_matrix_unchecked(ts))
}

fn gcrs_to_itrs_matrix_unchecked(ts: &TimeScales) -> Mat3 {
    let (dpsi, deps) = skyfield_iau2000a_radians_unchecked(ts.jd_tt);
    let m = true_of_date_matrix(ts, dpsi, deps);
    let gast = gast_hours(ts, dpsi) * TAU / 24.0;
    inline_rxr(&build_rot_z(-gast), &m)
}

/// Skyfield 1.54's `itrs.rotation_at(t)` without polar motion,
/// `mxm(rot_z(-t.gast * tau / 24.0), t.M)`, for the nutation in longitude
/// `dpsi` and the matrix `m` the caller built from the same nutation.
pub(crate) fn skyfield_itrs_rotation(ts: &TimeScales, dpsi: f64, m: &Mat3) -> Mat3 {
    let gast = gast_hours(ts, dpsi) * TAU / 24.0;
    inline_rxr(&build_rot_z(-gast), m)
}

/// Build the GCRS->ITRS rotation matrix with explicit polar motion.
///
/// The embedded Earth-orientation table supplies UT1-UTC but not `xp`/`yp`, so
/// callers that do not have pole coordinates should pass [`PolarMotion::ZERO`]
/// or use [`gcrs_to_itrs_matrix`].
pub fn gcrs_to_itrs_matrix_with_polar_motion(
    ts: &TimeScales,
    pole: PolarMotion,
) -> Result<Mat3, FrameTransformError> {
    validate_ut1_time_scales(ts)?;
    validate_polar_motion(pole)?;
    validate_mat3(
        "gcrs_to_itrs_matrix",
        gcrs_to_itrs_matrix_with_polar_motion_unchecked(ts, pole),
    )
}

fn gcrs_to_itrs_matrix_with_polar_motion_unchecked(ts: &TimeScales, pole: PolarMotion) -> Mat3 {
    apply_polar_motion_to_itrs_matrix(gcrs_to_itrs_matrix_unchecked(ts), pole)
}

/// Rotation from the **mean equator and equinox of date** to ITRS, i.e.
/// `R_z(-GAST) * N` (nutation + Earth rotation, *without* precession or frame
/// bias).
///
/// This uses the nutation and sidereal rotation of [`gcrs_to_itrs_matrix`].
/// Use it for vectors referred to the mean equator and equinox of date
/// (for example the low-precision analytic Sun/Moon
/// series in [`crate::astro::bodies::sun_moon`], whose mean longitude and obliquity are
/// of-date), so precession is not applied a second time. RTKLIB `sunmoonpos`
/// instead rotates those series with `eci2ecef`, which also applies IAU 1976
/// precession and uses IAU 1980 nutation.
pub fn mean_of_date_to_itrs_matrix(ts: &TimeScales) -> Result<Mat3, FrameTransformError> {
    validate_ut1_time_scales(ts)?;
    validate_mat3(
        "mean_of_date_to_itrs_matrix",
        mean_of_date_to_itrs_matrix_unchecked(ts),
    )
}

fn mean_of_date_to_itrs_matrix_unchecked(ts: &TimeScales) -> Mat3 {
    let (dpsi, deps) = skyfield_iau2000a_radians_unchecked(ts.jd_tt);
    let mean_ob = skyfield_mean_obliquity_radians_unchecked(ts.jd_tdb);
    let true_ob = mean_ob + deps;

    let n = build_skyfield_nutation_matrix_unchecked(mean_ob, true_ob, dpsi);
    let gast = gast_hours(ts, dpsi) * TAU / 24.0;
    let r_gast = build_rot_z(-gast);

    // mean-of-date -> ITRS = R_z(-GAST) * N
    inline_rxr(&r_gast, &n)
}

/// Mean-of-date to ITRS rotation with explicit polar motion.
pub fn mean_of_date_to_itrs_matrix_with_polar_motion(
    ts: &TimeScales,
    pole: PolarMotion,
) -> Result<Mat3, FrameTransformError> {
    validate_ut1_time_scales(ts)?;
    validate_polar_motion(pole)?;
    validate_mat3(
        "mean_of_date_to_itrs_matrix",
        mean_of_date_to_itrs_matrix_with_polar_motion_unchecked(ts, pole),
    )
}

fn mean_of_date_to_itrs_matrix_with_polar_motion_unchecked(
    ts: &TimeScales,
    pole: PolarMotion,
) -> Mat3 {
    apply_polar_motion_to_itrs_matrix(mean_of_date_to_itrs_matrix_unchecked(ts), pole)
}

/// Rotation from GCRS to the mean equator and equinox of date.
///
/// Uses the EME2000 frame bias and IAU 2006 precession at TT (IERS Conventions
/// 2010, equations 5.39 and 5.40), as in Orekit's IERS 2010 MOD frame.
/// Returns an error for a non-finite rotation or TT input.
///
/// ```
/// use sidereon_core::astro::frames::transforms::{
///     gcrs_to_mean_of_date_matrix, mean_of_date_to_gcrs_matrix,
/// };
/// use sidereon_core::astro::time::TimeScales;
///
/// let ts = TimeScales::from_utc(2026, 1, 1, 0, 0, 0.0).unwrap();
/// let to_mod = gcrs_to_mean_of_date_matrix(&ts).unwrap();
/// let to_gcrs = mean_of_date_to_gcrs_matrix(&ts).unwrap();
/// for (i, row) in to_gcrs.iter().enumerate() {
///     for (j, value) in row.iter().enumerate() {
///         assert_eq!(value.to_bits(), to_mod[j][i].to_bits());
///     }
/// }
/// // Accumulated precession plus frame bias is about 0.36 deg at 2026.0.
/// let trace = to_mod[0][0] + to_mod[1][1] + to_mod[2][2];
/// let angle_deg = libm::acos((trace - 1.0) / 2.0).to_degrees();
/// assert!((0.35..0.37).contains(&angle_deg));
/// ```
pub fn gcrs_to_mean_of_date_matrix(ts: &TimeScales) -> Result<Mat3, FrameTransformError> {
    let t = mean_of_date_tt_centuries(ts)?;
    validate_mat3(
        "gcrs_to_mean_of_date_matrix",
        gcrs_to_mean_of_date_at_tt_centuries(t).matrix(),
    )
}

/// Rotation from the mean equator and equinox of date to GCRS at TT.
///
/// See [`gcrs_to_mean_of_date_matrix`] for the precession and bias conventions.
pub fn mean_of_date_to_gcrs_matrix(ts: &TimeScales) -> Result<Mat3, FrameTransformError> {
    let t = mean_of_date_tt_centuries(ts)?;
    validate_mat3(
        "mean_of_date_to_gcrs_matrix",
        mean_of_date_to_gcrs_rotation(t).matrix(),
    )
}

/// Rotate a vector on GCRS axes to the mean equator and equinox of date at TT.
/// Preserves the vector's units. Non-finite vector components, split TT inputs,
/// or rotated components return [`FrameTransformError::InvalidInput`].
pub fn gcrs_to_mean_of_date_vector(
    vector: [f64; 3],
    ts: &TimeScales,
) -> Result<[f64; 3], FrameTransformError> {
    validate_vec3("vector", &vector)?;
    let t = mean_of_date_tt_centuries(ts)?;
    let rotation = gcrs_to_mean_of_date_at_tt_centuries(t);
    validate_array3("gcrs_to_mean_of_date_vector", rotation.apply(vector))
}

/// Rotate a vector on the mean equator and equinox of date to GCRS at TT.
/// Preserves the vector's units. Non-finite vector components, split TT inputs,
/// or rotated components return [`FrameTransformError::InvalidInput`].
pub fn mean_of_date_to_gcrs_vector(
    vector: [f64; 3],
    ts: &TimeScales,
) -> Result<[f64; 3], FrameTransformError> {
    validate_vec3("vector", &vector)?;
    let rotation = mean_of_date_to_gcrs_rotation(mean_of_date_tt_centuries(ts)?);
    validate_array3("mean_of_date_to_gcrs_vector", rotation.apply(vector))
}

pub(crate) fn mean_of_date_tt_centuries(ts: &TimeScales) -> Result<f64, FrameTransformError> {
    validate::finite(ts.jd_whole, "jd_whole").map_err(non_finite)?;
    validate::finite(ts.tt_fraction, "tt_fraction").map_err(non_finite)?;
    Ok(seconds_to_centuries(civil::j2000_seconds_from_split(
        ts.jd_whole,
        ts.tt_fraction,
    )))
}

pub(crate) fn seconds_to_centuries(seconds: f64) -> f64 {
    seconds * (1.0 / (DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY))
}

fn gcrs_to_mean_of_date_at_tt_centuries(t: f64) -> Rotation {
    mean_of_date_rotation(t).compose(Rotation::IDENTITY.revert())
}

pub(crate) fn mean_of_date_to_gcrs_rotation(tt_centuries: f64) -> Rotation {
    Rotation::IDENTITY.compose(mean_of_date_rotation(tt_centuries).revert())
}

pub(crate) fn mean_of_date_to_gcrs_rotation_field<const N: usize>(
    tt_centuries: Grad<N>,
) -> FieldRotation<N> {
    FieldRotation::IDENTITY.compose(mean_of_date_rotation_field(tt_centuries).revert())
}

/// Core GCRS->ITRS transform. Returns (x, y, z) in km.
pub fn gcrs_to_itrs_compute(
    x: f64,
    y: f64,
    z: f64,
    ts: &TimeScales,
    skyfield_compat: bool,
) -> Result<(f64, f64, f64), FrameTransformError> {
    validate_vec3("gcrs_position_km", &[x, y, z])?;
    validate_ut1_time_scales(ts)?;
    validate_tuple3(
        "itrs_position_km",
        gcrs_to_itrs_compute_unchecked(x, y, z, ts, skyfield_compat),
    )
}

fn gcrs_to_itrs_compute_unchecked(
    x: f64,
    y: f64,
    z: f64,
    ts: &TimeScales,
    skyfield_compat: bool,
) -> (f64, f64, f64) {
    let matrix = gcrs_to_itrs_matrix_for_state(ts, skyfield_compat);
    apply_gcrs_to_itrs(x, y, z, &matrix, skyfield_compat)
}

fn gcrs_to_itrs_matrix_for_state(ts: &TimeScales, skyfield_compat: bool) -> Mat3 {
    if !skyfield_compat {
        return gcrs_to_itrs_matrix_unchecked(ts);
    }
    let (dpsi, deps) = iau2000a_at_tt_centuries((ts.jd_tt - J2000_JD) / DAYS_PER_JULIAN_CENTURY);
    let gast = gast_hours(ts, dpsi) / 24.0 * TAU;
    inline_rxr(&build_rot_z(-gast), &true_of_date_matrix(ts, dpsi, deps))
}

fn apply_gcrs_to_itrs(x: f64, y: f64, z: f64, mat: &Mat3, skyfield_compat: bool) -> Vec3 {
    if skyfield_compat {
        // Skyfield: mxv(R, pos_au) in AU, then convert to km.
        // For ITRS, scalar (non-FMA) multiply matches einsum's rounding.
        // (Unlike TEME->GCRS where FMA is needed -- the difference is due to
        // the specific matrix/vector values and how rounding interacts.)
        let pos_au = [x / AU_KM, y / AU_KM, z / AU_KM];
        let r = mat3_vec3_mul_unchecked(mat, &pos_au);
        (r[0] * AU_KM, r[1] * AU_KM, r[2] * AU_KM)
    } else {
        let pos = [x, y, z];
        let r = mat3_vec3_mul_unchecked(mat, &pos);
        (r[0], r[1], r[2])
    }
}

/// Core GCRS->ITRS transform with explicit polar motion.
pub fn gcrs_to_itrs_compute_with_polar_motion(
    x: f64,
    y: f64,
    z: f64,
    ts: &TimeScales,
    skyfield_compat: bool,
    pole: PolarMotion,
) -> Result<(f64, f64, f64), FrameTransformError> {
    validate_vec3("gcrs_position_km", &[x, y, z])?;
    validate_ut1_time_scales(ts)?;
    validate_polar_motion(pole)?;
    validate_tuple3(
        "itrs_position_km",
        gcrs_to_itrs_compute_with_polar_motion_unchecked(x, y, z, ts, skyfield_compat, pole),
    )
}

fn gcrs_to_itrs_compute_with_polar_motion_unchecked(
    x: f64,
    y: f64,
    z: f64,
    ts: &TimeScales,
    skyfield_compat: bool,
    pole: PolarMotion,
) -> (f64, f64, f64) {
    apply_gcrs_to_itrs(
        x,
        y,
        z,
        &apply_polar_motion_to_itrs_matrix(
            gcrs_to_itrs_matrix_for_state(ts, skyfield_compat),
            pole,
        ),
        skyfield_compat,
    )
}

// ---------------------------------------------------------------------------
// ITRS -> GCRS (Earth-fixed / ECEF back to inertial)
// ---------------------------------------------------------------------------

/// Build the ITRS->GCRS rotation matrix for a given time.
///
/// This is the transpose of [`gcrs_to_itrs_matrix`]: the same precession,
/// nutation, frame-bias, and Earth-rotation pipeline, taken the other way.
pub fn itrs_to_gcrs_matrix(ts: &TimeScales) -> Result<Mat3, FrameTransformError> {
    validate_ut1_time_scales(ts)?;
    validate_mat3("itrs_to_gcrs_matrix", itrs_to_gcrs_matrix_unchecked(ts))
}

fn itrs_to_gcrs_matrix_unchecked(ts: &TimeScales) -> Mat3 {
    inline_tr(&gcrs_to_itrs_matrix_unchecked(ts))
}

/// Build the ITRS->GCRS rotation matrix with explicit polar motion.
pub fn itrs_to_gcrs_matrix_with_polar_motion(
    ts: &TimeScales,
    pole: PolarMotion,
) -> Result<Mat3, FrameTransformError> {
    validate_ut1_time_scales(ts)?;
    validate_polar_motion(pole)?;
    validate_mat3(
        "itrs_to_gcrs_matrix",
        itrs_to_gcrs_matrix_with_polar_motion_unchecked(ts, pole),
    )
}

fn itrs_to_gcrs_matrix_with_polar_motion_unchecked(ts: &TimeScales, pole: PolarMotion) -> Mat3 {
    inline_tr(&gcrs_to_itrs_matrix_with_polar_motion_unchecked(ts, pole))
}

/// Core ITRS->GCRS transform. Returns (x, y, z) in km.
///
/// Multiplies the kilometre coordinates by the inverse rotation.
pub fn itrs_to_gcrs_compute(
    x: f64,
    y: f64,
    z: f64,
    ts: &TimeScales,
) -> Result<(f64, f64, f64), FrameTransformError> {
    validate_vec3("itrs_position_km", &[x, y, z])?;
    validate_ut1_time_scales(ts)?;
    validate_tuple3(
        "gcrs_position_km",
        itrs_to_gcrs_compute_unchecked(x, y, z, ts),
    )
}

fn itrs_to_gcrs_compute_unchecked(x: f64, y: f64, z: f64, ts: &TimeScales) -> (f64, f64, f64) {
    let mat = itrs_to_gcrs_matrix_unchecked(ts);
    let r = mat3_vec3_mul_unchecked(&mat, &[x, y, z]);
    (r[0], r[1], r[2])
}

/// Core ITRS->GCRS transform with explicit polar motion.
pub fn itrs_to_gcrs_compute_with_polar_motion(
    x: f64,
    y: f64,
    z: f64,
    ts: &TimeScales,
    pole: PolarMotion,
) -> Result<(f64, f64, f64), FrameTransformError> {
    validate_vec3("itrs_position_km", &[x, y, z])?;
    validate_ut1_time_scales(ts)?;
    validate_polar_motion(pole)?;
    validate_tuple3(
        "gcrs_position_km",
        itrs_to_gcrs_compute_with_polar_motion_unchecked(x, y, z, ts, pole),
    )
}

fn itrs_to_gcrs_compute_with_polar_motion_unchecked(
    x: f64,
    y: f64,
    z: f64,
    ts: &TimeScales,
    pole: PolarMotion,
) -> (f64, f64, f64) {
    let mat = itrs_to_gcrs_matrix_with_polar_motion_unchecked(ts, pole);
    let r = mat3_vec3_mul_unchecked(&mat, &[x, y, z]);
    (r[0], r[1], r[2])
}

// ---------------------------------------------------------------------------
// ITRS -> Geodetic (WGS84 lat/lon/alt)
// ---------------------------------------------------------------------------

/// Convert ECEF/ITRS (km) to geodetic coordinates.
/// Returns (latitude_deg, longitude_deg, altitude_km).
///
/// Replicates Skyfield's exact algorithm (wgs84.subpoint / _compute_latitude)
/// which works in AU with exactly 3 iterations.
/// If both horizontal coordinates underflow to zero in AU, longitude uses
/// the horizontal direction of the kilometre input when present.
pub fn itrs_to_geodetic_compute(
    x: f64,
    y: f64,
    z: f64,
) -> Result<(f64, f64, f64), FrameTransformError> {
    validate_vec3("itrs_position_km", &[x, y, z])?;
    let (lat, lon, height) = itrs_to_geodetic_au([x, y, z], AU_KM);
    validate_tuple3(
        "geodetic",
        (lat * 360.0 / TAU, lon * 360.0 / TAU, height * AU_KM),
    )
}

/// [`itrs_to_geodetic_compute`] with latitude and longitude left in radians,
/// as Skyfield's `latitude.radians` and `longitude.radians`.
/// Returns (latitude_rad, longitude_rad, altitude_km).
pub(crate) fn itrs_to_geodetic_rad_compute(
    x: f64,
    y: f64,
    z: f64,
) -> Result<(f64, f64, f64), FrameTransformError> {
    validate_vec3("itrs_position_km", &[x, y, z])?;
    let (lat, lon, height) = itrs_to_geodetic_au([x, y, z], AU_KM);
    validate_tuple3("geodetic", (lat, lon, height * AU_KM))
}

fn itrs_to_geodetic_au(position: [f64; 3], units_per_au: f64) -> Vec3 {
    let [x, y, _] = position;
    let [x_au, y_au, z_au] = position.map(|coordinate| coordinate / units_per_au);
    let a_au = WGS84_A_M / AU_M; // Earth equatorial radius in AU
    let r_xy = (x_au * x_au + y_au * y_au).sqrt();
    let r_xy = if r_xy.is_finite() {
        r_xy
    } else {
        libm::hypot(x_au, y_au)
    };

    let lon = if x_au == 0.0 && y_au == 0.0 {
        itrs_longitude_rad(x, y)
    } else {
        itrs_longitude_rad(x_au, y_au)
    };

    // Latitude: 3 iterations matching Skyfield exactly
    let mut lat = libm::atan2(z_au, r_xy);
    let mut a_c = 0.0_f64;
    let mut hyp = 0.0_f64;

    for _ in 0..3 {
        let sin_lat = libm::sin(lat);
        let e2_sin_lat = WGS84_E2 * sin_lat;
        a_c = a_au / (1.0 - e2_sin_lat * sin_lat).sqrt();
        hyp = z_au + a_c * e2_sin_lat;
        lat = libm::atan2(hyp, r_xy);
    }

    let radius = (hyp * hyp + r_xy * r_xy).sqrt();
    let radius = if radius.is_finite() {
        radius
    } else {
        libm::hypot(hyp, r_xy)
    };

    (lat, lon, radius - a_c)
}

pub(crate) fn itrs_longitude_rad(x: f64, y: f64) -> f64 {
    // Skyfield normalizes longitude with a nonnegative remainder.
    let pi = std::f64::consts::PI;
    let raw = libm::atan2(y, x) - pi;
    let mut lon_shifted = if raw > -TAU && raw < TAU {
        raw
    } else {
        raw % TAU
    };
    if lon_shifted < 0.0 {
        lon_shifted += TAU;
    }
    lon_shifted - pi
}

fn proj_normal_radius_of_curvature(sinphi: f64) -> f64 {
    if PROJ_WGS84_ES == 0.0 {
        return PROJ_WGS84_A_M;
    }
    PROJ_WGS84_A_M / (1.0 - (PROJ_WGS84_ES * sinphi) * sinphi).sqrt()
}

fn proj_geocentric_radius(cosphi: f64, sinphi: f64) -> f64 {
    libm::hypot(
        (PROJ_WGS84_A_M * PROJ_WGS84_A_M) * cosphi,
        (PROJ_WGS84_B_M * PROJ_WGS84_B_M) * sinphi,
    ) / libm::hypot(PROJ_WGS84_A_M * cosphi, PROJ_WGS84_B_M * sinphi)
}

/// Convert ECEF meters to `(longitude_degrees, latitude_degrees, altitude_m)`.
///
/// Matches PROJ 9.3.0 for `EPSG:4978 -> EPSG:4979` with longitude first.
pub fn geodetic_from_ecef_proj(x: f64, y: f64, z: f64) -> Result<[f64; 3], FrameTransformError> {
    validate_vec3("ecef_m", &[x, y, z])?;
    validate_array3("geodetic_proj", geodetic_from_ecef_proj_unchecked(x, y, z))
}

fn geodetic_from_ecef_proj_unchecked(x: f64, y: f64, z: f64) -> [f64; 3] {
    let p = libm::hypot(x, y);

    let mut y_theta = z * PROJ_WGS84_A_M;
    let mut x_theta = p * PROJ_WGS84_B_M;
    let mut norm = libm::hypot(y_theta, x_theta);
    let rescale = !norm.is_finite();
    if rescale {
        // Both axes are below 2^23 metres, so the common shift leaves
        // room for both products and their norm.
        y_theta = libm::scalbn(z, -24) * PROJ_WGS84_A_M;
        x_theta = libm::scalbn(p, -24) * PROJ_WGS84_B_M;
        norm = libm::hypot(y_theta, x_theta);
    }
    let c = if norm == 0.0 { 1.0 } else { x_theta / norm };
    let s = if norm == 0.0 { 0.0 } else { y_theta / norm };

    let y_phi = z + ((((PROJ_WGS84_E2S * PROJ_WGS84_B_M) * s) * s) * s);
    let x_phi = p - ((((PROJ_WGS84_ES * PROJ_WGS84_A_M) * c) * c) * c);
    let norm_phi = libm::hypot(y_phi, x_phi);
    let mut cosphi = if norm_phi == 0.0 {
        1.0
    } else {
        x_phi / norm_phi
    };
    let mut sinphi = if norm_phi == 0.0 {
        0.0
    } else {
        y_phi / norm_phi
    };

    let phi = if x_phi <= 0.0 {
        cosphi = 0.0;
        if z >= 0.0 {
            sinphi = 1.0;
            PROJ_HALF_PI
        } else {
            sinphi = -1.0;
            -PROJ_HALF_PI
        }
    } else {
        libm::atan(y_phi / x_phi)
    };

    // PROJ's inverse step adds the prime meridian and central meridian, both
    // 0.0 here, so an atan2 of -0.0 leaves PROJ as +0.0.
    let lam = libm::atan2(y, x) + 0.0;
    let alt = if rescale {
        extreme_proj_height([x, y, z])
    } else if cosphi < 1e-6 {
        z.abs() - proj_geocentric_radius(cosphi, sinphi)
    } else {
        p / cosphi - proj_normal_radius_of_curvature(sinphi)
    };

    [lam * PROJ_RAD_TO_DEG, phi * PROJ_RAD_TO_DEG, alt]
}

fn extreme_proj_height(xyz: [f64; 3]) -> f64 {
    use crate::astro::math::dyadic::{round_binary64, scale_exact, squared_norm, BINARY64_SHIFT};
    use num_bigint::BigInt;

    // Retain all three squares and subtract the ellipsoid support before
    // conversion. Even a metre changes which side of a midpoint the height
    // lies on when the radius is exactly halfway, including at MAX.
    let radius = BigInt::from(squared_norm(&xyz).expect("finite ECEF").sqrt());
    let scale = xyz.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let [x, y, z] = xyz.map(|x| x / scale);
    let sin = z / libm::hypot(libm::hypot(x, y), z);
    // The difference between geocentric and geodetic directions contributes
    // O(a²/r) metres here, below 1e-287 m.
    let support = PROJ_WGS84_A_M * (1.0 - PROJ_WGS84_ES * sin * sin).sqrt();
    let height = radius - scale_exact(BigInt::from(1), support).expect("finite WGS84 support");
    round_binary64(&height, BINARY64_SHIFT)
}

// ---------------------------------------------------------------------------
// Topocentric (az/el/range) from ground station to satellite
// ---------------------------------------------------------------------------

/// Convert geodetic (lat_deg, lon_deg, alt_km) to ECEF/ITRS (km).
pub fn geodetic_to_itrs(
    lat_deg: f64,
    lon_deg: f64,
    alt_km: f64,
) -> Result<(f64, f64, f64), FrameTransformError> {
    validate_geodetic_degrees_km(lat_deg, lon_deg, alt_km)?;
    validate_tuple3(
        "itrs_position_km",
        geodetic_to_itrs_unchecked(lat_deg, lon_deg, alt_km),
    )
}

fn geodetic_to_itrs_unchecked(lat_deg: f64, lon_deg: f64, alt_km: f64) -> (f64, f64, f64) {
    let [x, y, z] = geodetic_to_itrs_au_from_km(lat_deg, lon_deg, alt_km);
    (x * AU_KM, y * AU_KM, z * AU_KM)
}

/// Station position in astronomical units from an altitude in kilometres.
/// Altitudes whose metre value overflows use the kilometre scale directly.
pub(crate) fn geodetic_to_itrs_au_from_km(lat_deg: f64, lon_deg: f64, alt_km: f64) -> [f64; 3] {
    let altitude_m = alt_km * 1000.0;
    if altitude_m.is_finite() {
        geodetic_to_itrs_au(lat_deg, lon_deg, altitude_m)
    } else {
        station_itrs_with_elevation_au(lat_deg / 360.0 * TAU, lon_deg / 360.0 * TAU, alt_km / AU_KM)
    }
}

pub(crate) fn geodetic_to_itrs_au(lat_deg: f64, lon_deg: f64, altitude_m: f64) -> [f64; 3] {
    let lat = lat_deg / 360.0 * TAU;
    let lon = lon_deg / 360.0 * TAU;
    station_itrs_with_elevation_au(lat, lon, altitude_m / AU_M)
}

pub(crate) fn station_itrs_with_elevation_au(lat: f64, lon: f64, elevation_au: f64) -> [f64; 3] {
    let (sinphi, cosphi) = sincos_exact(lat);
    let radius_au = WGS84_A_M / AU_M;
    const INVERSE_FLATTENING: f64 = 298.257_223_563;
    let omf = (INVERSE_FLATTENING - 1.0) / INVERSE_FLATTENING;
    let omf2 = omf * omf;
    let c = 1.0 / (cosphi * cosphi + sinphi * sinphi * omf2).sqrt();
    let s = omf2 * c;

    let radius_xy = radius_au * c;
    let xy = (radius_xy + elevation_au) * cosphi;
    let (sinlon, coslon) = sincos_exact(lon);
    let x = xy * coslon;
    let y = xy * sinlon;

    let radius_z = radius_au * s;
    let z = (radius_z + elevation_au) * sinphi;

    [x, y, z]
}

pub(crate) fn north_east_up(latitude: f64, longitude: f64) -> Mat3 {
    let (sin_lat, cos_lat) = sincos_exact(latitude);
    let r_lat = [
        [-sin_lat, 0.0, cos_lat],
        [0.0, 1.0, 0.0],
        [cos_lat, 0.0, sin_lat],
    ];
    inline_rxr(&r_lat, &build_rot_z(-longitude))
}

/// Skyfield 1.54's WGS84 station in AU and AU per day, with its
/// ITRS-to-north-east-up rotation.
pub(crate) struct Topos {
    itrs: [f64; 3],
    velocity: [f64; 3],
    horizon: Mat3,
}

impl Topos {
    /// Skyfield's `ANGVEL * DAY_S`, in radians per day.
    const SPIN: f64 = 7.292_115e-5 * SECONDS_PER_DAY;

    pub(crate) fn new(station: &GeodeticStationKm) -> Self {
        let itrs = geodetic_to_itrs_au_from_km(
            station.latitude_deg,
            station.longitude_deg,
            station.altitude_km,
        );
        let [x, y, z] = itrs;
        Self {
            itrs,
            velocity: [-y, x, 0.0 * z].map(|v| v * Self::SPIN),
            horizon: north_east_up(
                station.latitude_deg / 360.0 * TAU,
                station.longitude_deg / 360.0 * TAU,
            ),
        }
    }

    pub(crate) fn gcrs_state(&self, itrs: &Mat3) -> ([f64; 3], [f64; 3]) {
        let to_gcrs = inline_tr(itrs);
        (
            mat3_vec3_mul_unchecked(&to_gcrs, &self.itrs),
            mat3_vec3_mul_unchecked(&to_gcrs, &self.velocity),
        )
    }

    pub(crate) fn rotation_at(&self, itrs: &Mat3) -> Mat3 {
        inline_rxr(&self.horizon, itrs)
    }

    /// `GeographicPosition._dRdt_times_RT_at`. The longitude rotation
    /// leaves the spin axis fixed, so only the latitude enters this term.
    pub(crate) fn rate_matrix(&self) -> Mat3 {
        let [north, east, up] = mat3_vec3_mul_unchecked(&self.horizon, &[0.0, 0.0, Self::SPIN]);
        [[0.0, -up, east], [up, 0.0, -north], [-east, north, 0.0]]
    }
}

/// Build the ECEF->ENU rotation matrix for a given geodetic position.
fn ecef_to_enu_matrix(lat_deg: f64, lon_deg: f64) -> Mat3 {
    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();

    let sin_lat = libm::sin(lat);
    let cos_lat = libm::cos(lat);
    let sin_lon = libm::sin(lon);
    let cos_lon = libm::cos(lon);

    // ENU rotation matrix:
    // E = [-sin(lon),           cos(lon),          0       ]
    // N = [-sin(lat)*cos(lon), -sin(lat)*sin(lon), cos(lat)]
    // U = [ cos(lat)*cos(lon),  cos(lat)*sin(lon), sin(lat)]
    [
        [-sin_lon, cos_lon, 0.0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
    ]
}

/// Compute topocentric az/el/range from a ground station to a satellite.
///
/// Returns (azimuth_deg, elevation_deg, range_km). Coincident targets return
/// [`FrameTransformError::InvalidInput`].
pub fn gcrs_to_topocentric_compute(
    sat_gcrs_km: [f64; 3],
    station: &GeodeticStationKm,
    ts: &TimeScales,
    skyfield_compat: bool,
) -> Result<(f64, f64, f64), FrameTransformError> {
    validate_vec3("sat_gcrs_km", &sat_gcrs_km)?;
    validate_geodetic_degrees_km(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    )?;
    validate_ut1_time_scales(ts)?;
    validate_tuple3(
        "topocentric",
        gcrs_to_topocentric_compute_unchecked(sat_gcrs_km, station, ts, skyfield_compat)?,
    )
}

fn gcrs_to_topocentric_compute_unchecked(
    sat_gcrs_km: [f64; 3],
    station: &GeodeticStationKm,
    ts: &TimeScales,
    skyfield_compat: bool,
) -> Result<(f64, f64, f64), FrameTransformError> {
    let [sat_x, sat_y, sat_z] = sat_gcrs_km;
    let station_lat_deg = station.latitude_deg;
    let station_lon_deg = station.longitude_deg;
    let station_alt_km = station.altitude_km;
    if skyfield_compat {
        return gcrs_to_topocentric_skyfield(
            sat_x,
            sat_y,
            sat_z,
            station_lat_deg,
            station_lon_deg,
            station_alt_km,
            ts,
        );
    }

    apply_gcrs_to_topocentric(sat_gcrs_km, station, &gcrs_to_itrs_matrix_unchecked(ts))
}

fn apply_gcrs_to_topocentric(
    sat: [f64; 3],
    station: &GeodeticStationKm,
    matrix: &Mat3,
) -> Result<Vec3, FrameTransformError> {
    let (x, y, z) = apply_gcrs_to_itrs(sat[0], sat[1], sat[2], matrix, false);
    if [x, y, z] == [0.0; 3] && sat != [0.0; 3] {
        let (stn_x, stn_y, stn_z) = geodetic_to_itrs_unchecked(
            station.latitude_deg,
            station.longitude_deg,
            station.altitude_km,
        );
        if [stn_x, stn_y, stn_z] == [0.0; 3] {
            let scale = sat[0].abs().max(sat[1].abs()).max(sat[2].abs());
            let scaled_itrs = mat3_vec3_mul_unchecked(matrix, &sat.map(|value| value / scale));
            let enu_mat = ecef_to_enu_matrix(station.latitude_deg, station.longitude_deg);
            let scaled_enu = mat3_vec3_mul_unchecked(&enu_mat, &scaled_itrs);
            let range = dyadic_norm3(sat);
            return Ok(topocentric_from_scaled_enu(scaled_enu, range));
        }
    }
    itrs_to_topocentric_unchecked([x, y, z], station)
}

pub(crate) struct TemeEpochFrames {
    teme_to_gcrs: Mat3,
    gcrs_to_itrs: Mat3,
}

impl TemeEpochFrames {
    pub(crate) fn new(ts: &TimeScales) -> Result<Self, FrameTransformError> {
        validate_ut1_time_scales(ts)?;
        let (dpsi, deps) = skyfield_iau2000a_radians_unchecked(ts.jd_tt);
        let m = true_of_date_matrix(ts, dpsi, deps);
        let gast = gast_hours(ts, dpsi);
        Ok(Self {
            teme_to_gcrs: teme_to_gcrs_rotation(ts, &m, gast),
            gcrs_to_itrs: inline_rxr(&build_rot_z(-gast * TAU / 24.0), &m),
        })
    }

    fn position_gcrs_au(&self, position_km: [f64; 3]) -> Result<[f64; 3], FrameTransformError> {
        validate_vec3("position_km", &position_km)?;
        validate_array3(
            "gcrs_position_au",
            mat3_vec3_mul_unchecked(&self.teme_to_gcrs, &position_km.map(|x| x / AU_KM)),
        )
    }

    /// North, east and up components in astronomical units of the target
    /// relative to the station.
    fn north_east_up_au(
        &self,
        position_km: [f64; 3],
        latitude_deg: f64,
        longitude_deg: f64,
        altitude_m: f64,
    ) -> Result<[f64; 3], FrameTransformError> {
        let target = self.position_gcrs_au(position_km)?;
        let site_itrs = geodetic_to_itrs_au(latitude_deg, longitude_deg, altitude_m);
        let site = mat3_vec3_mul_unchecked(&inline_tr(&self.gcrs_to_itrs), &site_itrs);
        let offset = core::array::from_fn(|i| target[i] - site[i]);
        let neu = gcrs_to_neu(latitude_deg, longitude_deg, &self.gcrs_to_itrs);
        Ok(mat3_vec3_mul_unchecked(&neu, &offset))
    }

    #[cfg(test)]
    pub(crate) fn identity() -> Self {
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        Self {
            teme_to_gcrs: id,
            gcrs_to_itrs: id,
        }
    }

    /// Topocentric azimuth and elevation in degrees and range in kilometres.
    /// At and near the station zenith or nadir (within [`AZIMUTH_ZENITH_EPS`])
    /// azimuth is `0.0`. A target coincident with the station returns
    /// [`FrameTransformError::InvalidInput`].
    pub(crate) fn topocentric(
        &self,
        position_km: [f64; 3],
        latitude_deg: f64,
        longitude_deg: f64,
        altitude_m: f64,
    ) -> Result<Vec3, FrameTransformError> {
        topocentric_from_north_east_up(self.north_east_up_au(
            position_km,
            latitude_deg,
            longitude_deg,
            altitude_m,
        )?)
    }

    /// Topocentric elevation in degrees, with the same bits as
    /// [`Self::topocentric`]. It is defined directly above and below the
    /// station, and a target at the station returns
    /// [`FrameTransformError::InvalidInput`].
    pub(crate) fn elevation(
        &self,
        position_km: [f64; 3],
        latitude_deg: f64,
        longitude_deg: f64,
        altitude_m: f64,
    ) -> Result<f64, FrameTransformError> {
        elevation_from_north_east_up(self.north_east_up_au(
            position_km,
            latitude_deg,
            longitude_deg,
            altitude_m,
        )?)
    }

    pub(crate) fn geodetic(&self, position_km: [f64; 3]) -> Result<Vec3, FrameTransformError> {
        let target = self.position_gcrs_au(position_km)?;
        let itrs = mat3_vec3_mul_unchecked(&self.gcrs_to_itrs, &target);
        let (lat, lon, height) = itrs_to_geodetic_au(itrs, 1.0);
        validate_tuple3("geodetic", (lat, lon, height * AU_M))
    }
}

fn topocentric_from_north_east_up(local: [f64; 3]) -> Result<Vec3, FrameTransformError> {
    if local == [0.0; 3] {
        return Err(invalid_input(
            "topocentric",
            "coincident station and target",
        ));
    }
    let (azimuth, elevation, distance) = spherical(local);
    let horiz_sq = local[0] * local[0] + local[1] * local[1];
    let dist_sq = distance * distance;
    let zenith_threshold = AZIMUTH_ZENITH_EPS * dist_sq;
    let near_zenith = if zenith_threshold > 0.0 && zenith_threshold.is_finite() {
        horiz_sq < zenith_threshold
    } else {
        libm::hypot(local[0], local[1]) < libm::sqrt(AZIMUTH_ZENITH_EPS) * distance
    };
    let azimuth = if near_zenith { 0.0 } else { azimuth };
    validate_tuple3(
        "topocentric",
        (
            azimuth * 360.0 / TAU,
            elevation * 360.0 / TAU,
            distance * AU_KM,
        ),
    )
}

fn elevation_from_north_east_up(local: [f64; 3]) -> Result<f64, FrameTransformError> {
    if local == [0.0; 3] {
        return Err(invalid_input(
            "topocentric",
            "coincident station and target",
        ));
    }
    let (_, elevation, _) = spherical(local);
    let elevation_deg = elevation * 360.0 / TAU;
    validate::finite(elevation_deg, "elevation_deg").map_err(non_finite)?;
    Ok(elevation_deg)
}

pub(crate) fn gcrs_to_neu(latitude_deg: f64, longitude_deg: f64, itrs: &Mat3) -> Mat3 {
    let latitude = latitude_deg / 360.0 * TAU;
    let longitude = longitude_deg / 360.0 * TAU;
    inline_rxr(&north_east_up(latitude, longitude), itrs)
}

pub(crate) fn spherical([x, y, z]: [f64; 3]) -> Vec3 {
    let horizontal = libm::hypot(x, y);
    let distance = (x * x + y * y + z * z).sqrt();
    let distance = if distance > 0.0 && distance.is_finite() {
        distance
    } else {
        libm::hypot(horizontal, z)
    };
    let mut azimuth = if x == 0.0 && y == 0.0 {
        0.0
    } else {
        libm::atan2(y, x).rem_euclid(TAU)
    };
    if azimuth == 0.0 {
        azimuth = 0.0;
    }
    let elevation = libm::atan2(z, horizontal);
    (azimuth, elevation, distance)
}

/// Return azimuth clockwise from north and elevation in degrees, and range
/// in kilometres. The Earth-fixed target is in kilometres.
///
/// Requires a finite target and altitude, latitude in `[-90, 90]` degrees,
/// and longitude in `[-180, 180]` degrees. A target equal to the station's
/// [`geodetic_to_itrs`] position returns [`FrameTransformError::InvalidInput`].
/// Azimuth is zero at and near the zenith and nadir.
pub fn itrs_to_topocentric(
    target_itrs_km: [f64; 3],
    station: &GeodeticStationKm,
) -> Result<(f64, f64, f64), FrameTransformError> {
    itrs_to_topocentric_impl(target_itrs_km, station, true)
}

/// Topocentric azimuth and elevation in degrees and range in kilometres, using
/// Skyfield's astronomical-unit station position and north–east–up rotation.
/// Azimuth is measured clockwise from north. Angles are geometric. Target
/// and station coordinates have the same input requirements as in
/// [`itrs_to_topocentric`].
pub fn itrs_to_topocentric_skyfield(
    target_itrs_km: [f64; 3],
    station: &GeodeticStationKm,
) -> Result<(f64, f64, f64), FrameTransformError> {
    itrs_to_topocentric_impl(target_itrs_km, station, false)
}

fn itrs_to_topocentric_impl(
    target_itrs_km: [f64; 3],
    station: &GeodeticStationKm,
    zero_zenith_azimuth: bool,
) -> Result<(f64, f64, f64), FrameTransformError> {
    validate_vec3("target_itrs_km", &target_itrs_km)?;
    validate_geodetic_degrees_km(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    )?;

    let latitude = (station.latitude_deg / 360.0) * TAU;
    let longitude = (station.longitude_deg / 360.0) * TAU;
    let origin = geodetic_to_itrs_au_from_km(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    );
    let (station_x, station_y, station_z) = geodetic_to_itrs_unchecked(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    );
    let station_km = [station_x, station_y, station_z];
    let displacement: [f64; 3] = core::array::from_fn(|i| target_itrs_km[i] - station_km[i]);
    if displacement == [0.0; 3] {
        return Err(FrameTransformError::InvalidInput {
            field: "topocentric",
            reason: "coincident station and target",
        });
    }
    let offset = core::array::from_fn(|i| target_itrs_km[i] / AU_KM - origin[i]);
    let rotation = north_east_up(latitude, longitude);
    let [north, east, up] = mat3_vec3_mul_unchecked(&rotation, &offset);
    let radius = (north * north + east * east + up * up).sqrt();
    let (north, east, up, radius, range_km) = if radius.is_finite() && radius != 0.0 {
        (north, east, up, radius, radius * AU_KM)
    } else {
        let scale = displacement.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
        let [n, e, u] =
            mat3_vec3_mul_unchecked(&rotation, &displacement.map(|value| value / scale));
        let norm = (n * n + e * e + u * u).sqrt();
        let range = crate::astro::math::dyadic::squared_norm(&displacement)
            .map_or(f64::NAN, |sq| {
                crate::astro::math::dyadic::root_mean_square(&sq, 1)
            });
        (n, e, u, norm, range)
    };
    let elevation = libm::atan2(up, libm::hypot(north, east));
    let near_zenith = if zero_zenith_azimuth {
        let zenith_threshold = AZIMUTH_ZENITH_EPS * radius * radius;
        if zenith_threshold > 0.0 && zenith_threshold.is_finite() {
            north * north + east * east < zenith_threshold
        } else {
            libm::hypot(north, east) < libm::sqrt(AZIMUTH_ZENITH_EPS) * radius
        }
    } else {
        false
    };
    let azimuth = if near_zenith {
        0.0
    } else {
        libm::atan2(east, north).rem_euclid(TAU) + 0.0
    };
    validate_tuple3(
        "topocentric",
        (azimuth * 360.0 / TAU, elevation * 360.0 / TAU, range_km),
    )
}

fn dyadic_norm3(values: [f64; 3]) -> f64 {
    crate::astro::math::dyadic::squared_norm(&values).map_or(f64::NAN, |sq| {
        crate::astro::math::dyadic::root_mean_square(&sq, 1)
    })
}

fn topocentric_from_scaled_enu([east, north, up]: [f64; 3], range: f64) -> Vec3 {
    let horiz = libm::hypot(east, north);
    let scaled_range = libm::hypot(horiz, up);
    let elevation = libm::atan2(up, horiz).to_degrees();
    let mut azimuth = if horiz < libm::sqrt(AZIMUTH_ZENITH_EPS) * scaled_range {
        0.0
    } else {
        libm::atan2(east, north).to_degrees()
    };
    if azimuth < 0.0 {
        azimuth += 360.0;
    }
    (azimuth, elevation, range)
}

fn itrs_to_topocentric_unchecked(
    target_itrs_km: [f64; 3],
    station: &GeodeticStationKm,
) -> Result<Vec3, FrameTransformError> {
    let [target_x, target_y, target_z] = target_itrs_km;
    let (stn_x, stn_y, stn_z) = geodetic_to_itrs_unchecked(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    );

    let dx = target_x - stn_x;
    let dy = target_y - stn_y;
    let dz = target_z - stn_z;
    if [dx, dy, dz] == [0.0; 3] {
        return Err(invalid_input(
            "topocentric",
            "coincident station and target",
        ));
    }

    let enu_mat = ecef_to_enu_matrix(station.latitude_deg, station.longitude_deg);
    let enu = mat3_vec3_mul_unchecked(&enu_mat, &[dx, dy, dz]);
    let east = enu[0];
    let north = enu[1];
    let up = enu[2];

    // Range
    let range = (east * east + north * north + up * up).sqrt();
    let sin_el = up / range;
    let horiz_sq = east * east + north * north;
    let zenith_threshold = AZIMUTH_ZENITH_EPS * range * range;
    if range.is_finite()
        && range > 0.0
        && sin_el.abs() <= 1.0
        && zenith_threshold > 0.0
        && zenith_threshold.is_finite()
    {
        // Elevation
        let elevation = libm::asin(sin_el).to_degrees();

        // Azimuth (measured clockwise from north). At (and arbitrarily near) the
        // station zenith the east and north components are pure rounding residuals,
        // so azimuth is degenerate and defined to be 0.0 (RTKLIB satazel semantics).
        let mut azimuth = if horiz_sq < zenith_threshold {
            0.0
        } else {
            libm::atan2(east, north).to_degrees()
        };
        if azimuth < 0.0 {
            azimuth += 360.0;
        }

        return Ok((azimuth, elevation, range));
    }

    validate_vec3("topocentric", &[dx, dy, dz])?;
    let scale = dx.abs().max(dy.abs()).max(dz.abs());
    let scaled_enu = mat3_vec3_mul_unchecked(&enu_mat, &[dx / scale, dy / scale, dz / scale]);
    Ok(topocentric_from_scaled_enu(
        scaled_enu,
        dyadic_norm3([dx, dy, dz]),
    ))
}

/// Skyfield-compatible topocentric: stays in GCRS AU the entire time.
///
/// Replicates Skyfield's altaz computation:
/// 1. R_lat = rot_y(lat)[::-1]  (row-reversed Y rotation)
/// 2. R_latlon = mxm(R_lat, rot_z(-lon))
/// 3. R_full = mxm(R_latlon, itrs_rotation)
/// 4. station_gcrs_au = transpose(itrs_rotation) * station_itrs_au
/// 5. diff_au = sat_gcrs_au - station_gcrs_au
/// 6. enu_au = mxv(R_full, diff_au)
/// 7. to_spherical(enu_au) -> (range_au, elevation_rad, azimuth_rad)
fn gcrs_to_topocentric_skyfield(
    sat_x: f64,
    sat_y: f64,
    sat_z: f64,
    station_lat_deg: f64,
    station_lon_deg: f64,
    station_alt_km: f64,
    ts: &TimeScales,
) -> Result<(f64, f64, f64), FrameTransformError> {
    let lat_rad = station_lat_deg / 360.0 * TAU;
    let lon_rad = station_lon_deg / 360.0 * TAU;

    let r_latlon = north_east_up(lat_rad, lon_rad);

    // R_full = mxm(R_latlon, itrs_rotation)
    let r_itrs = gcrs_to_itrs_matrix_unchecked(ts);
    let r_full = inline_rxr(&r_latlon, &r_itrs);

    // Station ITRS position directly in AU, matching Skyfield's Geoid.latlon
    // which computes in AU from the start (not km then / AU_KM).
    let stn_itrs_au = geodetic_to_itrs_au_from_km(station_lat_deg, station_lon_deg, station_alt_km);

    // Station GCRS AU = transpose(R_itrs) * station_itrs_au
    let r_itrs_t = inline_tr(&r_itrs);
    let stn_gcrs_au = mat3_vec3_mul_unchecked(&r_itrs_t, &stn_itrs_au);

    let sat_km = [sat_x, sat_y, sat_z];
    let stn_gcrs_km = stn_gcrs_au.map(|v| v * AU_KM);
    let displacement_km = core::array::from_fn(|i| sat_km[i] - stn_gcrs_km[i]);
    if displacement_km == [0.0; 3] {
        return Err(invalid_input(
            "topocentric",
            "coincident station and target",
        ));
    }

    // Satellite GCRS in AU
    let sat_au = [sat_x / AU_KM, sat_y / AU_KM, sat_z / AU_KM];

    // Difference vector in GCRS AU
    let diff_au = [
        sat_au[0] - stn_gcrs_au[0],
        sat_au[1] - stn_gcrs_au[1],
        sat_au[2] - stn_gcrs_au[2],
    ];

    // Rotate to ENU-ish frame: mxv(R_full, diff_au)
    let enu_au = mat3_vec3_mul_unchecked(&r_full, &diff_au);

    if diff_au == [0.0; 3] || enu_au == [0.0; 3] {
        let sat_au_underflowed = (0..3).any(|i| sat_km[i] != 0.0 && sat_au[i] == 0.0);
        if (diff_au != [0.0; 3] || sat_au_underflowed)
            && displacement_km.iter().all(|v| v.is_finite())
        {
            let scale = displacement_km
                .iter()
                .fold(0.0_f64, |acc, v| acc.max(v.abs()));
            let scaled_enu = mat3_vec3_mul_unchecked(&r_full, &displacement_km.map(|v| v / scale));
            let (ex, ey, ez) = (scaled_enu[0], scaled_enu[1], scaled_enu[2]);
            let horiz = libm::hypot(ex, ey);
            let elevation_rad = libm::atan2(ez, horiz);
            let mut azimuth_rad = libm::atan2(ey, ex) % TAU;
            if azimuth_rad < 0.0 {
                azimuth_rad += TAU;
            }
            return Ok((
                azimuth_rad * 360.0 / TAU,
                elevation_rad * 360.0 / TAU,
                dyadic_norm3(displacement_km),
            ));
        }
        return Err(invalid_input(
            "topocentric",
            "coincident station and target",
        ));
    }

    // to_spherical: r, theta (elevation), phi (azimuth)
    let ex = enu_au[0];
    let ey = enu_au[1];
    let ez = enu_au[2];

    let horiz = (ex * ex + ey * ey).sqrt();
    let horiz = if horiz > 0.0 && horiz.is_finite() {
        horiz
    } else {
        libm::hypot(ex, ey)
    };
    let r_au = (ex * ex + ey * ey + ez * ez).sqrt();
    let r_au = if r_au > 0.0 && r_au.is_finite() {
        r_au
    } else {
        libm::hypot(horiz, ez)
    };
    let elevation_rad = libm::atan2(ez, horiz);
    let mut azimuth_rad = libm::atan2(ey, ex) % TAU;
    if azimuth_rad < 0.0 {
        azimuth_rad += TAU;
    }

    let range_km = r_au * AU_KM;
    let range_km = if range_km.is_finite() || !displacement_km.iter().all(|v| v.is_finite()) {
        range_km
    } else {
        dyadic_norm3(displacement_km)
    };
    let elevation_deg = elevation_rad * 360.0 / TAU;
    let azimuth_deg = azimuth_rad * 360.0 / TAU;

    Ok((azimuth_deg, elevation_deg, range_km))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::constants::earth::WGS84_A_KM;
    use crate::astro::time::scales::TimeScales;

    fn outside_ut1_table() -> TimeScales {
        let ts = TimeScales::from_utc(2100, 1, 1, 0, 0, 0.0).expect("valid UTC");
        assert_eq!(ts.ut1_degraded, Some(DegradeReason::AfterCoverage));
        ts
    }

    #[test]
    fn transforms_that_read_ut1_refuse_it_outside_the_table() {
        let ts = outside_ut1_table();
        let refused = Err::<(), _>(FrameTransformError::Ut1OutsideCoverage {
            reason: DegradeReason::AfterCoverage,
        });
        let pole = PolarMotion::ZERO;
        let station = GeodeticStationKm {
            latitude_deg: 10.0,
            longitude_deg: 20.0,
            altitude_km: 0.1,
        };
        assert_eq!(
            greenwich_mean_sidereal_time_radians(&ts).map(|_| ()),
            refused
        );
        assert_eq!(
            greenwich_apparent_sidereal_time_radians(&ts).map(|_| ()),
            refused
        );
        assert_eq!(gcrs_to_itrs_matrix(&ts).map(|_| ()), refused);
        assert_eq!(
            gcrs_to_itrs_matrix_with_polar_motion(&ts, pole).map(|_| ()),
            refused
        );
        assert_eq!(mean_of_date_to_itrs_matrix(&ts).map(|_| ()), refused);
        assert_eq!(
            mean_of_date_to_itrs_matrix_with_polar_motion(&ts, pole).map(|_| ()),
            refused
        );
        assert_eq!(
            gcrs_to_itrs_compute(7000.0, 0.0, 0.0, &ts, false).map(|_| ()),
            refused
        );
        assert_eq!(
            gcrs_to_itrs_compute_with_polar_motion(7000.0, 0.0, 0.0, &ts, false, pole).map(|_| ()),
            refused
        );
        assert_eq!(itrs_to_gcrs_matrix(&ts).map(|_| ()), refused);
        assert_eq!(
            itrs_to_gcrs_matrix_with_polar_motion(&ts, pole).map(|_| ()),
            refused
        );
        assert_eq!(
            itrs_to_gcrs_compute(7000.0, 0.0, 0.0, &ts).map(|_| ()),
            refused
        );
        assert_eq!(
            itrs_to_gcrs_compute_with_polar_motion(7000.0, 0.0, 0.0, &ts, pole).map(|_| ()),
            refused
        );
        assert_eq!(
            gcrs_to_topocentric_compute([7000.0, 0.0, 0.0], &station, &ts, false).map(|_| ()),
            refused
        );
    }

    #[test]
    fn transforms_that_do_not_read_ut1_accept_it_outside_the_table() {
        // The equator-of-date transforms read TT only. TEME<->GCRS reads UT1
        // only through GMST1982 - GAST, whose change is below 1e-11 rad per
        // second of UT1 error, so a long-term UT1 does not change it.
        let ts = outside_ut1_table();
        assert!(gcrs_to_true_of_date_matrix(&ts).is_ok());
        assert!(gcrs_to_mean_of_date_matrix(&ts).is_ok());
        assert!(mean_of_date_to_gcrs_matrix(&ts).is_ok());
        let teme = TemeStateKm {
            position_km: [7000.0, 0.0, 0.0],
            velocity_km_s: [0.0, 7.5, 0.0],
        };
        assert!(teme_to_gcrs_compute(&teme, &ts, false).is_ok());
    }

    #[test]
    fn with_ut1_validity_accepts_and_reports_or_refuses() {
        let ts = outside_ut1_table();
        let accepted = with_ut1_validity(&ts, ValidityMode::Permissive, gcrs_to_itrs_matrix)
            .expect("permissive accepts the long-term UT1");
        assert_eq!(accepted.degraded, Some(DegradeReason::AfterCoverage));
        assert_mat3_bits_eq(&accepted.value, &gcrs_to_itrs_matrix_unchecked(&ts));
        assert_eq!(
            with_ut1_validity(&ts, ValidityMode::Strict, gcrs_to_itrs_matrix).map(|_| ()),
            Err(FrameTransformError::Ut1OutsideCoverage {
                reason: DegradeReason::AfterCoverage
            })
        );

        let inside = TimeScales::from_utc(2020, 1, 1, 0, 0, 0.0).expect("valid UTC");
        for mode in [ValidityMode::Strict, ValidityMode::Permissive] {
            let result = with_ut1_validity(&inside, mode, gcrs_to_itrs_matrix).expect("in table");
            assert_eq!(result.degraded, None);
            assert_mat3_bits_eq(
                &result.value,
                &gcrs_to_itrs_matrix(&inside).expect("in table"),
            );
        }
    }

    fn assert_mat3_bits_eq(actual: &Mat3, expected: &Mat3) {
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(
                    actual[i][j].to_bits(),
                    expected[i][j].to_bits(),
                    "matrix[{i}][{j}]: {} vs {}",
                    actual[i][j],
                    expected[i][j]
                );
            }
        }
    }

    fn assert_vec3_bits_eq(actual: [f64; 3], expected: [f64; 3]) {
        for i in 0..3 {
            assert_eq!(
                actual[i].to_bits(),
                expected[i].to_bits(),
                "vector[{i}]: {} vs {}",
                actual[i],
                expected[i]
            );
        }
    }

    #[test]
    fn ut1_refusal_reports_its_side() {
        let before = FrameTransformError::Ut1OutsideCoverage {
            reason: DegradeReason::BeforeCoverage,
        };
        assert_eq!(
            before.to_string(),
            "frame transform reads UT1, but the instant precedes the UT1 table coverage"
        );
    }

    #[test]
    fn itrs_to_gcrs_inverts_gcrs_to_itrs() {
        // On a real epoch and a real-magnitude ECI vector, ITRS->GCRS recovers
        // the GCRS->ITRS input bit-for-bit on the plain (non-Skyfield) km path:
        // the two directions must be exact transposes, not just approximately so.
        let ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        let (x, y, z) = (4321.0_f64, -5678.0, 3210.0);

        let (ix, iy, iz) =
            gcrs_to_itrs_compute(x, y, z, &ts, false).expect("valid frame transform");
        // The rotation actually moved the vector (it is not a no-op).
        assert!(((ix - x).abs() + (iy - y).abs() + (iz - z).abs()) > 100.0);

        let (bx, by, bz) = itrs_to_gcrs_compute(ix, iy, iz, &ts).expect("valid frame transform");
        assert!((bx - x).abs() < 1e-9, "x {bx} vs {x}");
        assert!((by - y).abs() < 1e-9, "y {by} vs {y}");
        assert!((bz - z).abs() < 1e-9, "z {bz} vs {z}");

        // Magnitude is preserved by the rotation.
        let n0 = (x * x + y * y + z * z).sqrt();
        let n1 = (ix * ix + iy * iy + iz * iz).sqrt();
        assert!((n0 - n1).abs() < 1e-9);
    }

    #[test]
    fn polar_motion_matrix_matches_documented_convention() {
        let pole = PolarMotion::from_arcseconds(0.25, -0.35).expect("valid polar motion");
        let cx = libm::cos(pole.xp_rad);
        let sx = libm::sin(pole.xp_rad);
        let cy = libm::cos(pole.yp_rad);
        let sy = libm::sin(pole.yp_rad);

        let expected = [
            [cx, sx * sy, sx * cy],
            [0.0, cy, -sy],
            [-sx, cx * sy, cx * cy],
        ];
        let got = polar_motion_matrix(pole).expect("valid polar motion matrix");
        assert_mat3_bits_eq(&got, &expected);

        let small_angle = [
            [1.0, 0.0, pole.xp_rad],
            [0.0, 1.0, -pole.yp_rad],
            [-pole.xp_rad, pole.yp_rad, 1.0],
        ];
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (got[i][j] - small_angle[i][j]).abs() < 1.0e-11,
                    "matrix[{i}][{j}] {} vs small-angle {}",
                    got[i][j],
                    small_angle[i][j]
                );
            }
        }
    }

    #[test]
    fn gcrs_to_itrs_with_polar_motion_premultiplies_legacy_rotation() {
        let ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        let pole = PolarMotion::from_arcseconds(0.18, -0.24).expect("valid polar motion");
        let legacy = gcrs_to_itrs_matrix(&ts).expect("valid frame transform");
        let expected = inline_rxr(
            &polar_motion_matrix(pole).expect("valid polar motion matrix"),
            &legacy,
        );
        let got = gcrs_to_itrs_matrix_with_polar_motion(&ts, pole).expect("valid frame transform");

        assert_mat3_bits_eq(&got, &expected);

        let pos = [4321.0_f64, -5678.0, 3210.0];
        let actual_vec =
            gcrs_to_itrs_compute_with_polar_motion(pos[0], pos[1], pos[2], &ts, false, pole)
                .expect("valid frame transform");
        let expected_vec = mat3_vec3_mul(&expected, &pos).expect("finite matrix-vector product");
        assert_vec3_bits_eq([actual_vec.0, actual_vec.1, actual_vec.2], expected_vec);

        let legacy_vec =
            gcrs_to_itrs_compute(pos[0], pos[1], pos[2], &ts, false).expect("valid transform");
        let delta = (actual_vec.0 - legacy_vec.0).abs()
            + (actual_vec.1 - legacy_vec.1).abs()
            + (actual_vec.2 - legacy_vec.2).abs();
        assert!(
            delta > 1.0e-4,
            "nonzero polar motion should move the vector"
        );

        let inverse =
            itrs_to_gcrs_matrix_with_polar_motion(&ts, pole).expect("valid frame transform");
        assert_mat3_bits_eq(&inverse, &inline_tr(&got));
    }

    #[test]
    fn zero_polar_motion_matches_legacy_transform_bits() {
        let ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        let legacy = gcrs_to_itrs_matrix(&ts).expect("valid frame transform");
        let zero = gcrs_to_itrs_matrix_with_polar_motion(&ts, PolarMotion::ZERO)
            .expect("valid frame transform");
        assert_mat3_bits_eq(&zero, &legacy);

        let mean_legacy = mean_of_date_to_itrs_matrix(&ts).expect("valid frame transform");
        let mean_zero = mean_of_date_to_itrs_matrix_with_polar_motion(&ts, PolarMotion::ZERO)
            .expect("valid frame transform");
        assert_mat3_bits_eq(&mean_zero, &mean_legacy);

        let pos = [4321.0_f64, -5678.0, 3210.0];
        for skyfield_compat in [false, true] {
            let legacy_vec = gcrs_to_itrs_compute(pos[0], pos[1], pos[2], &ts, skyfield_compat)
                .expect("valid frame transform");
            let zero_vec = gcrs_to_itrs_compute_with_polar_motion(
                pos[0],
                pos[1],
                pos[2],
                &ts,
                skyfield_compat,
                PolarMotion::ZERO,
            )
            .expect("valid frame transform");
            assert_vec3_bits_eq(
                [zero_vec.0, zero_vec.1, zero_vec.2],
                [legacy_vec.0, legacy_vec.1, legacy_vec.2],
            );
        }

        let legacy_back =
            itrs_to_gcrs_compute(pos[0], pos[1], pos[2], &ts).expect("valid frame transform");
        let zero_back =
            itrs_to_gcrs_compute_with_polar_motion(pos[0], pos[1], pos[2], &ts, PolarMotion::ZERO)
                .expect("valid frame transform");
        assert_vec3_bits_eq(
            [zero_back.0, zero_back.1, zero_back.2],
            [legacy_back.0, legacy_back.1, legacy_back.2],
        );
    }

    #[test]
    fn gcrs_to_teme_inverts_teme_to_gcrs() {
        let ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        let teme = TemeStateKm {
            position_km: [6524.834, 6862.875, 6448.296],
            velocity_km_s: [4.901327, 5.533756, -1.976341],
        };

        for skyfield_compat in [false, true] {
            let (gcrs_position, gcrs_velocity) =
                teme_to_gcrs_compute(&teme, &ts, skyfield_compat).expect("valid transform");
            let gcrs = TemeStateKm {
                position_km: [gcrs_position.0, gcrs_position.1, gcrs_position.2],
                velocity_km_s: [gcrs_velocity.0, gcrs_velocity.1, gcrs_velocity.2],
            };
            let (round_position, round_velocity) =
                gcrs_to_teme_compute(&gcrs, &ts, skyfield_compat).expect("valid inverse");

            let pos = [round_position.0, round_position.1, round_position.2];
            let vel = [round_velocity.0, round_velocity.1, round_velocity.2];
            for axis in 0..3 {
                assert!(
                    (pos[axis] - teme.position_km[axis]).abs() <= 1.0e-9,
                    "position axis {axis} mode {skyfield_compat}"
                );
                assert!(
                    (vel[axis] - teme.velocity_km_s[axis]).abs() <= 1.0e-12,
                    "velocity axis {axis} mode {skyfield_compat}"
                );
            }
        }
    }

    #[test]
    fn frame_transforms_reject_nonfinite_time() {
        let mut ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        ts.jd_tt = f64::NAN;

        assert!(greenwich_mean_sidereal_time_radians(&ts).is_err());
        assert!(gcrs_to_itrs_matrix(&ts).is_err());
        assert!(itrs_to_gcrs_compute(1.0, 2.0, 3.0, &ts).is_err());
    }

    #[test]
    fn mean_of_date_matrices_are_inverse_rotations() {
        for (year, month, day) in [(1990, 1, 1), (2000, 1, 1), (2026, 11, 23), (2050, 12, 31)] {
            let ts = TimeScales::from_utc(year, month, day, 6, 30, 0.0).expect("valid UTC");
            let to_mod = gcrs_to_mean_of_date_matrix(&ts).expect("GCRS to mean of date");
            let to_gcrs = mean_of_date_to_gcrs_matrix(&ts).expect("mean of date to GCRS");
            let identity = inline_rxr(&to_gcrs, &to_mod);
            for (i, row) in identity.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((value - expected).abs() <= 8.0 * f64::EPSILON);
                }
            }
        }
    }

    #[test]
    fn true_of_date_is_nutation_times_mean_of_date() {
        for (year, month, day) in [(1990, 1, 1), (2000, 1, 1), (2026, 11, 23), (2050, 12, 31)] {
            let ts = TimeScales::from_utc(year, month, day, 6, 30, 0.0).expect("valid UTC");
            let t = mean_of_date_tt_centuries(&ts).unwrap();
            let (dpsi, deps) = iau2000a_at_tt_centuries(t);
            let mean_ob = mean_obliquity_at_centuries(t);
            let nutation = build_skyfield_nutation_matrix_unchecked(mean_ob, mean_ob + deps, dpsi);
            let to_mod = gcrs_to_mean_of_date_matrix(&ts).unwrap();
            let to_tod = gcrs_to_true_of_date_matrix(&ts).unwrap();
            assert_mat3_bits_eq(&to_tod, &inline_rxr(&nutation, &to_mod));
            let tt_seconds = civil::j2000_seconds_from_split(ts.jd_whole, ts.tt_fraction);
            assert_eq!(
                celestial_pole_gcrs_unchecked(tt_seconds).map(f64::to_bits),
                to_tod[2].map(f64::to_bits)
            );
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn skyfield_true_of_date_matrix_matches_skyfield_bits() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/bodies/observe_skyfield.json");
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert_eq!(fixture["skyfield"], "1.54");
        let bits =
            |value: &serde_json::Value| u64::from_str_radix(value.as_str().unwrap(), 16).unwrap();
        let cases = fixture["frames"].as_array().unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let part = |i| i32::try_from(case["utc"][i].as_i64().unwrap()).unwrap();
            let ts = crate::astro::passes::UtcInstant::from_utc(
                part(0),
                part(1),
                part(2),
                part(3),
                part(4),
                part(5),
                0,
            )
            .unwrap()
            .try_time_scales()
            .unwrap();
            let tod = skyfield_gcrs_to_true_of_date_matrix(&ts).unwrap();
            let itrs = gcrs_to_itrs_matrix(&ts).unwrap();
            let gast = greenwich_apparent_sidereal_time_radians(&ts).unwrap();
            assert_mat3_bits_eq(&itrs, &inline_rxr(&build_rot_z(-gast), &tod));
            for (row, expected) in tod.iter().zip(case["true_of_date"].as_array().unwrap()) {
                for (value, expected) in row.iter().zip(expected.as_array().unwrap()) {
                    assert_eq!(value.to_bits(), bits(expected));
                }
            }
        }
        let mut ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        ts.jd_tt = f64::NAN;
        assert_eq!(
            skyfield_gcrs_to_true_of_date_matrix(&ts),
            Err(FrameTransformError::InvalidInput {
                field: "jd_tt",
                reason: "must be finite",
            })
        );
        let mut ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        ts.jd_tdb = f64::NAN;
        assert_eq!(
            skyfield_gcrs_to_true_of_date_matrix(&ts),
            Err(FrameTransformError::InvalidInput {
                field: "jd_tdb",
                reason: "must be finite",
            })
        );
    }

    #[test]
    fn mean_and_true_of_date_matrices_use_split_tt() {
        let mut ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        let to_mod = gcrs_to_mean_of_date_matrix(&ts).unwrap();
        let to_tod = gcrs_to_true_of_date_matrix(&ts).unwrap();
        ts.jd_tdb = f64::NAN;
        ts.jd_tt = f64::NAN;
        ts.jd_ut1 = f64::NAN;
        ts.ut1_fraction = f64::NAN;
        assert_mat3_bits_eq(&gcrs_to_mean_of_date_matrix(&ts).unwrap(), &to_mod);
        assert_mat3_bits_eq(&gcrs_to_true_of_date_matrix(&ts).unwrap(), &to_tod);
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
            let refused = Err(FrameTransformError::InvalidInput {
                field,
                reason: "must be finite",
            });
            assert_eq!(gcrs_to_mean_of_date_matrix(&ts), refused);
            assert_eq!(mean_of_date_to_gcrs_matrix(&ts), refused);
            assert_eq!(gcrs_to_true_of_date_matrix(&ts), refused);
        }
    }

    #[test]
    fn frame_transforms_reject_nonfinite_pole_coordinates() {
        let ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        assert!(PolarMotion::from_radians(f64::NAN, 0.0).is_err());
        assert!(PolarMotion::from_arcseconds(0.0, f64::INFINITY).is_err());

        let pole = PolarMotion {
            xp_rad: f64::NAN,
            yp_rad: 0.0,
        };
        assert!(polar_motion_matrix(pole).is_err());
        assert!(gcrs_to_itrs_matrix_with_polar_motion(&ts, pole).is_err());
    }

    #[test]
    fn frame_transforms_reject_nonfinite_vectors() {
        let ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        let bad_state = TemeStateKm {
            position_km: [1.0, f64::NAN, 3.0],
            velocity_km_s: [0.1, 0.2, 0.3],
        };
        assert!(teme_to_gcrs_compute(&bad_state, &ts, false).is_err());
        assert!(gcrs_to_itrs_compute(1.0, f64::INFINITY, 3.0, &ts, false).is_err());
        assert!(itrs_to_gcrs_compute(1.0, 2.0, f64::NEG_INFINITY, &ts).is_err());
    }

    #[test]
    fn validated_frame_transform_preserves_valid_bits() {
        let ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        let pos = [4321.0_f64, -5678.0, 3210.0];
        let expected = gcrs_to_itrs_compute_unchecked(pos[0], pos[1], pos[2], &ts, true);
        let got =
            gcrs_to_itrs_compute(pos[0], pos[1], pos[2], &ts, true).expect("valid frame transform");
        assert_vec3_bits_eq([got.0, got.1, got.2], [expected.0, expected.1, expected.2]);
    }

    #[test]
    fn geodetic_transforms_reject_invalid_coordinates() {
        assert!(itrs_to_geodetic_compute(f64::NAN, 0.0, 0.0).is_err());
        assert!(geodetic_from_ecef_proj(0.0, f64::INFINITY, 0.0).is_err());
        assert!(geodetic_to_itrs(90.000_001, 0.0, 0.0).is_err());
        assert!(geodetic_to_itrs(0.0, -180.000_001, 0.0).is_err());
        assert!(geodetic_to_itrs(0.0, 0.0, f64::NAN).is_err());
    }

    #[test]
    fn earth_fixed_topocentric_requires_nonzero_displacement() {
        for transform in [
            itrs_to_topocentric as fn([f64; 3], &GeodeticStationKm) -> _,
            itrs_to_topocentric_skyfield,
        ] {
            for (altitude_km, x) in [(0.0, 6378.137_f64), (1814.0, 8192.137_f64)] {
                assert_eq!(
                    geodetic_to_itrs(0.0, 0.0, altitude_km).unwrap().0.to_bits(),
                    x.to_bits()
                );
                let station = GeodeticStationKm {
                    latitude_deg: 0.0,
                    longitude_deg: 0.0,
                    altitude_km,
                };
                assert!(matches!(
                    transform([x, 0.0, 0.0], &station),
                    Err(FrameTransformError::InvalidInput {
                        reason: "coincident station and target",
                        ..
                    })
                ));
            }
        }
    }

    #[test]
    fn earth_fixed_topocentric_decides_coincidence_in_kilometres() {
        // One step above -a puts the equatorial station near the geocentre.
        // Because `geodetic_to_itrs` evaluates the WGS84 station in
        // astronomical units before converting to kilometres, the kilometre
        // position and scaled astronomical-unit origin coincide.
        let altitude_km = f64::from_bits((-WGS84_A_KM).to_bits() - 1);
        for longitude_deg in [0.0, 90.0, -135.5] {
            let station = GeodeticStationKm {
                latitude_deg: 0.0,
                longitude_deg,
                altitude_km,
            };
            let (x, y, z) = geodetic_to_itrs(0.0, longitude_deg, altitude_km).unwrap();
            let origin =
                geodetic_to_itrs_au_from_km(0.0, longitude_deg, altitude_km).map(|v| v * AU_KM);
            assert_eq!(origin, [x, y, z]);
            for transform in [
                itrs_to_topocentric as fn([f64; 3], &GeodeticStationKm) -> _,
                itrs_to_topocentric_skyfield,
            ] {
                assert_eq!(
                    transform([x, y, z], &station),
                    Err(FrameTransformError::InvalidInput {
                        field: "topocentric",
                        reason: "coincident station and target",
                    })
                );
            }
        }

        // The nearest distinct target stays valid.
        let station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_km,
        };
        let (x, y, z) = geodetic_to_itrs(0.0, 0.0, altitude_km).unwrap();
        for transform in [
            itrs_to_topocentric as fn([f64; 3], &GeodeticStationKm) -> _,
            itrs_to_topocentric_skyfield,
        ] {
            assert!(transform([x, y + f64::from_bits(1), z], &station).is_ok());
        }
    }

    #[test]
    fn earth_fixed_topocentric_accepts_altitudes_beyond_the_metre_range() {
        // 1e306 km overflows in metres but not in astronomical units. The
        // geocentre lies directly below the station.
        let station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_km: 1.0e306,
        };
        assert!(!(station.altitude_km * 1000.0).is_finite());
        for transform in [
            itrs_to_topocentric as fn([f64; 3], &GeodeticStationKm) -> _,
            itrs_to_topocentric_skyfield,
        ] {
            let (_, elevation, range) = transform([0.0; 3], &station).unwrap();
            assert_eq!(elevation.to_bits(), (-90.0_f64).to_bits());
            assert!(range.is_finite() && range >= 1.0e306, "{range}");
        }
        let (x, y, z) = geodetic_to_itrs(0.0, 0.0, 1.0e306).unwrap();
        assert!(x >= 1.0e306 && y == 0.0 && z == 0.0, "{x} {y} {z}");
        let ts = TimeScales::from_utc(2024, 1, 1, 0, 0, 0.0).expect("valid UTC");
        let (_, elevation, range) =
            gcrs_to_topocentric_compute([0.0; 3], &station, &ts, true).unwrap();
        assert!(
            (elevation + 90.0).abs() < 1.0e-12,
            "skyfield elevation {elevation}"
        );
        assert!(
            range.is_finite() && (range - 1.0e306).abs() / 1.0e306 < 1.0e-12,
            "{range}"
        );
    }

    #[test]
    fn geodetic_inverse_returns_skyfield_values_on_the_rotation_axis() {
        let polar_radius_km = PROJ_WGS84_B_M / 1000.0;
        for (z, expected_lat, expected_alt) in [
            (polar_radius_km, 90.0_f64, 0.0_f64),
            (-polar_radius_km, -90.0_f64, 0.0_f64),
            (polar_radius_km + 500.0, 90.0_f64, 500.0_f64),
            (-polar_radius_km - 500.0, -90.0_f64, 500.0_f64),
        ] {
            let (lat, lon, alt) = itrs_to_geodetic_compute(0.0, 0.0, z).unwrap();
            assert_eq!(lat.to_bits(), expected_lat.to_bits());
            assert_eq!(lon.to_bits(), 0.0_f64.to_bits());
            assert!(
                (alt - expected_alt).abs() < 1.0e-11,
                "alt {alt} vs {expected_alt}"
            );

            let (lat_neg_zero, lon_neg_zero, alt_neg_zero) =
                itrs_to_geodetic_compute(0.0, -0.0, z).unwrap();
            assert_eq!(lat_neg_zero.to_bits(), lat.to_bits());
            assert_eq!(lon_neg_zero.to_bits(), 0.0_f64.to_bits());
            assert_eq!(alt_neg_zero.to_bits(), alt.to_bits());

            let (track_lat, track_lon, track_height_m) =
                TemeEpochFrames::identity().geodetic([0.0, 0.0, z]).unwrap();
            assert_eq!(track_lat.to_bits(), (expected_lat.to_radians()).to_bits());
            assert_eq!(track_lon.to_bits(), 0.0_f64.to_bits());
            assert!(
                (track_height_m - expected_alt * 1000.0).abs() < 1.0e-8,
                "height {track_height_m}"
            );
        }
        let (lat, lon, alt) = itrs_to_geodetic_compute(0.0, 0.0, 0.0).unwrap();
        assert_eq!(lat.to_bits(), 0.0_f64.to_bits());
        assert_eq!(lon.to_bits(), 0.0_f64.to_bits());
        assert_eq!(alt.to_bits(), (-(WGS84_A_M / AU_M) * AU_KM).to_bits());
    }

    #[test]
    fn earth_fixed_topocentric_range_spans_binary64_exponents() {
        let station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_km: 0.0,
        };
        for transform in [
            itrs_to_topocentric as fn([f64; 3], &GeodeticStationKm) -> _,
            itrs_to_topocentric_skyfield,
        ] {
            for (target, azimuth, range) in [
                ([6378.137, 1e200, 0.0], 90.0_f64, 1e200_f64),
                ([6378.137, 0.0, 1e-160], 0.0, 1e-160),
                ([6378.137, 0.0, f64::from_bits(1)], 0.0, f64::from_bits(1)),
            ] {
                let (a, e, r) = transform(target, &station).unwrap();
                assert_eq!(
                    [a, e, r].map(f64::to_bits),
                    [azimuth, 0.0, range].map(f64::to_bits)
                );
            }
        }
    }

    #[test]
    fn overhead_topocentric_uses_zero_azimuth_and_preserves_elevation() {
        for (local, elevation, range) in [
            ([0.0, -0.0, 1e-5], 90.0_f64, 1e-5 * AU_KM),
            ([-0.0, 0.0, -2.0], -90.0_f64, 2.0 * AU_KM),
        ] {
            let (az, el, dist) = topocentric_from_north_east_up(local).unwrap();
            assert_eq!(az.to_bits(), 0.0_f64.to_bits());
            assert_eq!(el.to_bits(), elevation.to_bits());
            assert_eq!(dist.to_bits(), range.to_bits());
            assert_eq!(
                elevation_from_north_east_up(local).unwrap().to_bits(),
                elevation.to_bits()
            );
        }
        let near_zenith = [1.0e-12, -1.0e-12, 1.0e-5];
        let (az, el, _) = topocentric_from_north_east_up(near_zenith).unwrap();
        assert_eq!(az.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            elevation_from_north_east_up(near_zenith).unwrap().to_bits(),
            el.to_bits()
        );
        let coincident = invalid_input("topocentric", "coincident station and target");
        assert_eq!(
            topocentric_from_north_east_up([0.0, -0.0, 0.0]),
            Err(coincident)
        );
        assert_eq!(
            elevation_from_north_east_up([0.0, -0.0, 0.0]),
            Err(coincident)
        );
        let local = [3.0e-6, -4.0e-6, 1.0e-6];
        let (_, elevation, _) = topocentric_from_north_east_up(local).unwrap();
        assert_eq!(
            elevation_from_north_east_up(local).unwrap().to_bits(),
            elevation.to_bits()
        );
    }

    #[test]
    fn geodetic_inverse_preserves_longitude_when_au_conversion_underflows() {
        let polar_radius_km = PROJ_WGS84_B_M / 1000.0;
        let (_, lon, _) =
            itrs_to_geodetic_compute(0.0, f64::from_bits(1), polar_radius_km).unwrap();
        assert_eq!(lon.to_bits(), 90.0_f64.to_bits());
    }

    #[test]
    fn itrf_to_geodetic_returns_zero_longitude_when_metres_underflow_in_kilometres() {
        use crate::frame::{itrf_to_geodetic, ItrfPositionM};

        let position = ItrfPositionM::new(0.0, f64::from_bits(1), 6_356_752.0).unwrap();
        let geodetic = itrf_to_geodetic(position).unwrap();
        // Regression lock: the metre-to-kilometre conversion maps y to +0.
        assert_eq!(geodetic.lon_rad.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn geodetic_inverse_recovers_finite_coordinates_beyond_squared_norm_overflow() {
        let sqrt2 = core::f64::consts::SQRT_2;
        for (pos, expected_lat_deg, expected_lon_deg, expected_alt_km) in [
            ([1.0e200, 0.0, 0.0], 0.0_f64, 0.0_f64, 1.0e200_f64),
            ([0.0, 0.0, 1.0e200], 90.0, 0.0, 1.0e200),
            ([0.0, 0.0, -1.0e200], -90.0, 0.0, 1.0e200),
            ([1.0e163, 0.0, 1.0e163], 45.0, 0.0, sqrt2 * 1.0e163),
            ([-1.0e200, 1.0e200, 0.0], 0.0, 135.0, sqrt2 * 1.0e200),
        ] {
            let (lat, lon, alt) = itrs_to_geodetic_compute(pos[0], pos[1], pos[2]).unwrap();
            // At |r| >= 1e163 km, a / |r| < 1e-159 << f64::EPSILON; only
            // scaling to AU, hypot, and scaling back contribute (<= 4 ULP).
            assert!(
                (lat - expected_lat_deg).abs() <= 1.0e-13,
                "lat {lat} vs {expected_lat_deg}"
            );
            assert!(
                (lon - expected_lon_deg).abs() <= 1.0e-13,
                "lon {lon} vs {expected_lon_deg}"
            );
            assert!(
                (alt - expected_alt_km).abs() <= 4.0 * f64::EPSILON * expected_alt_km,
                "alt {alt} vs {expected_alt_km}"
            );

            let (track_lat, track_lon, track_height_m) =
                TemeEpochFrames::identity().geodetic(pos).unwrap();
            let expected_height_m = expected_alt_km * 1000.0;
            assert!(
                (track_lat - expected_lat_deg.to_radians()).abs() <= 1.0e-15,
                "track lat {track_lat}"
            );
            assert!(
                (track_lon - expected_lon_deg.to_radians()).abs() <= 1.0e-15,
                "track lon {track_lon}"
            );
            assert!(
                (track_height_m - expected_height_m).abs()
                    <= 4.0 * f64::EPSILON * expected_height_m,
                "track height {track_height_m} vs {expected_height_m}"
            );
        }

        let (x, y, z) = geodetic_to_itrs(0.0, 0.0, 1.0e306).unwrap();
        let (lat, lon, alt) = itrs_to_geodetic_compute(x, y, z).unwrap();
        assert_eq!(lat.to_bits(), 0.0_f64.to_bits());
        assert_eq!(lon.to_bits(), 0.0_f64.to_bits());
        assert!(
            (alt - 1.0e306).abs() <= 4.0 * f64::EPSILON * 1.0e306,
            "alt {alt}"
        );

        let (lat_max, lon_max, alt_max) = itrs_to_geodetic_compute(f64::MAX, 0.0, 0.0).unwrap();
        assert_eq!(lat_max.to_bits(), 0.0_f64.to_bits());
        assert_eq!(lon_max.to_bits(), 0.0_f64.to_bits());
        assert_eq!(alt_max.to_bits(), f64::MAX.to_bits());

        assert_eq!(
            itrs_to_geodetic_compute(1.5e308, 1.5e308, 0.0),
            Err(invalid_input("geodetic", "components must be finite"))
        );
    }

    #[test]
    fn gcrs_to_topocentric_rejects_coincident_targets_and_spans_binary64_exponents() {
        let ts = TimeScales::from_utc(2024, 1, 1, 0, 0, 0.0).expect("valid UTC");
        let coincident = invalid_input("topocentric", "coincident station and target");

        let origin_station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_km: -(WGS84_A_M / 1000.0),
        };
        assert_eq!(
            geodetic_to_itrs(
                origin_station.latitude_deg,
                origin_station.longitude_deg,
                origin_station.altitude_km,
            )
            .unwrap(),
            (0.0, 0.0, 0.0)
        );
        for skyfield_compat in [false, true] {
            assert_eq!(
                gcrs_to_topocentric_compute([0.0; 3], &origin_station, &ts, skyfield_compat),
                Err(coincident),
                "origin coincidence mode {skyfield_compat}"
            );
        }

        let greenwich = GeodeticStationKm {
            latitude_deg: 51.4779,
            longitude_deg: -0.0015,
            altitude_km: 0.046,
        };
        let r_itrs = gcrs_to_itrs_matrix_unchecked(&ts);
        let r_itrs_t = inline_tr(&r_itrs);
        let stn_itrs_au = geodetic_to_itrs_au_from_km(
            greenwich.latitude_deg,
            greenwich.longitude_deg,
            greenwich.altitude_km,
        );
        let stn_gcrs_km = mat3_vec3_mul_unchecked(&r_itrs_t, &stn_itrs_au).map(|v| v * AU_KM);
        assert_eq!(
            gcrs_to_topocentric_compute(stn_gcrs_km, &greenwich, &ts, true),
            Err(coincident)
        );
        let (sx, sy, sz) = geodetic_to_itrs(
            greenwich.latitude_deg,
            greenwich.longitude_deg,
            greenwich.altitude_km,
        )
        .unwrap();
        assert_eq!(
            itrs_to_topocentric_unchecked([sx, sy, sz], &greenwich),
            Err(coincident)
        );

        let high_station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_km: 1.0e306,
        };
        let (az_std, el_std, range_std) =
            gcrs_to_topocentric_compute([0.0; 3], &high_station, &ts, false).unwrap();
        assert_eq!(az_std.to_bits(), 0.0_f64.to_bits());
        assert_eq!(el_std.to_bits(), (-90.0_f64).to_bits());
        assert!(
            (range_std - 1.0e306).abs() <= 4.0 * f64::EPSILON * 1.0e306,
            "high altitude range {range_std}"
        );

        let surface_station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_km: 0.0,
        };
        for skyfield_compat in [false, true] {
            let (ref_az, ref_el, _) =
                gcrs_to_topocentric_compute([1.0, 0.0, 0.0], &origin_station, &ts, skyfield_compat)
                    .unwrap();
            let (far_az, far_el, far_range) = gcrs_to_topocentric_compute(
                [1.0e200, 0.0, 0.0],
                &surface_station,
                &ts,
                skyfield_compat,
            )
            .unwrap();
            assert!(
                (far_az - ref_az).abs() <= 1.0e-12,
                "far az {far_az} vs {ref_az} mode {skyfield_compat}"
            );
            assert!(
                (far_el - ref_el).abs() <= 1.0e-12,
                "far el {far_el} vs {ref_el} mode {skyfield_compat}"
            );
            assert!(
                (far_range - 1.0e200).abs() <= 8.0 * f64::EPSILON * 1.0e200,
                "far range {far_range} mode {skyfield_compat}"
            );

            for (target, expected_range) in [
                ([1.0e-200, 0.0, 0.0], 1.0e-200_f64),
                ([0.0, 0.0, 1.0e-158], 1.0e-158_f64),
                ([0.0, 0.0, f64::from_bits(1)], f64::from_bits(1)),
            ] {
                let (az, el, range) =
                    gcrs_to_topocentric_compute(target, &origin_station, &ts, skyfield_compat)
                        .unwrap();
                assert!(
                    az.is_finite() && (0.0..=360.0).contains(&az),
                    "az {az} mode {skyfield_compat}"
                );
                assert!(
                    el.is_finite() && (-90.0..=90.0).contains(&el),
                    "el {el} mode {skyfield_compat}"
                );
                assert!(
                    (range - expected_range).abs() <= 8.0 * f64::EPSILON * expected_range
                        || range.to_bits() == expected_range.to_bits(),
                    "range {range:e} vs {expected_range:e} mode {skyfield_compat}"
                );
            }

            assert_eq!(
                gcrs_to_topocentric_compute(
                    [1.5e308, 1.5e308, 0.0],
                    &surface_station,
                    &ts,
                    skyfield_compat,
                ),
                Err(invalid_input("topocentric", "components must be finite"))
            );
        }

        // Tiny zenith displacement in the standard path must keep azimuth = 0.
        let tiny_zenith_gcrs = mat3_vec3_mul_unchecked(&r_itrs_t, &[1.0e-200, 0.0, 0.0]);
        let (az, el, range) =
            gcrs_to_topocentric_compute(tiny_zenith_gcrs, &origin_station, &ts, false).unwrap();
        assert_eq!(az.to_bits(), 0.0_f64.to_bits());
        assert!((el - 90.0).abs() <= 1.0e-12, "tiny zenith el {el}");
        assert!(
            (range - 1.0e-200).abs() <= 8.0 * f64::EPSILON * 1.0e-200,
            "tiny zenith range {range:e}"
        );
    }

    #[test]
    fn itrs_to_topocentric_preserves_zero_zenith_azimuth_when_radius_sq_is_subnormal() {
        let origin_station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_km: -(WGS84_A_M / 1000.0),
        };
        // At ~1e-148 km, radius in AU is ~6.68e-157: radius^2 is subnormal and
        // finite, while AZIMUTH_ZENITH_EPS * radius * radius underflows to 0.0.
        // An offset of 1e-7 rad from zenith or nadir is well inside
        // sqrt(AZIMUTH_ZENITH_EPS) = 1e-6 rad and must report azimuth = 0.0.
        for (target, expected_el_sign) in [
            ([1.0e-148, 1.0e-155, 0.0], 1.0_f64),
            ([-1.0e-148, 1.0e-155, 0.0], -1.0_f64),
        ] {
            let (az, el, range) = itrs_to_topocentric(target, &origin_station).unwrap();
            assert_eq!(az.to_bits(), 0.0_f64.to_bits());
            assert!(
                (el - expected_el_sign * 90.0).abs() <= 1.0e-4,
                "near-pole elevation {el}"
            );
            assert!(
                (range - 1.0e-148).abs() <= 1.0e-10 * 1.0e-148,
                "near-pole range {range:e}"
            );
        }

        // Outside the zenith cone (1e-5 rad > 1e-6 rad) at the same scale keeps
        // the 90-degree east azimuth, and the Skyfield variant does not clamp.
        let (outside_az, _, _) =
            itrs_to_topocentric([1.0e-148, 1.0e-153, 0.0], &origin_station).unwrap();
        assert_eq!(outside_az.to_bits(), 90.0_f64.to_bits());

        let (skyfield_az, _, _) =
            itrs_to_topocentric_skyfield([1.0e-148, 1.0e-155, 0.0], &origin_station).unwrap();
        assert_eq!(skyfield_az.to_bits(), 90.0_f64.to_bits());
    }

    #[test]
    fn topocentric_transform_rejects_invalid_coordinates() {
        let ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        let station = GeodeticStationKm {
            latitude_deg: f64::NAN,
            longitude_deg: 0.0,
            altitude_km: 0.0,
        };
        assert!(gcrs_to_topocentric_compute([7000.0, 0.0, 0.0], &station, &ts, false).is_err());

        let station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 181.0,
            altitude_km: 0.0,
        };
        assert!(gcrs_to_topocentric_compute([7000.0, 0.0, 0.0], &station, &ts, false).is_err());

        let station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_km: 0.0,
        };
        assert!(
            gcrs_to_topocentric_compute([7000.0, f64::NAN, 0.0], &station, &ts, false).is_err()
        );
    }

    #[test]
    fn topocentric_azimuth_is_zero_at_station_zenith() {
        let ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        // Equatorial station: geodetic up coincides with the geocentric radial,
        // so a satellite displaced radially outward is exactly overhead.
        let station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_km: 0.0,
        };
        let (sx, sy, sz) = geodetic_to_itrs_unchecked(0.0, 0.0, 0.0);
        // Satellite ITRS position 20,000 km straight up (+X at lat0/lon0).
        let sat_itrs = [sx + 20_000.0, sy, sz];
        // Express it in GCRS so the standard path rotates it back to `sat_itrs`.
        let r_itrs = gcrs_to_itrs_matrix_unchecked(&ts);
        let r_itrs_t = inline_tr(&r_itrs);
        let sat_gcrs = mat3_vec3_mul_unchecked(&r_itrs_t, &sat_itrs);

        let (azimuth_deg, elevation_deg, _range_km) =
            gcrs_to_topocentric_compute_unchecked(sat_gcrs, &station, &ts, false)
                .expect("non-coincident overhead target");
        assert_eq!(azimuth_deg, 0.0);
        assert!(azimuth_deg.is_finite());
        assert!((elevation_deg - 90.0).abs() < 1e-6);
    }

    #[test]
    fn validated_geodetic_transform_preserves_valid_bits() {
        let (lat, lon, alt) = (51.4779, -0.0015, 0.046);
        let expected = geodetic_to_itrs_unchecked(lat, lon, alt);
        let got = geodetic_to_itrs(lat, lon, alt).expect("valid geodetic coordinates");
        assert_eq!(got.0.to_bits(), expected.0.to_bits());
        assert_eq!(got.1.to_bits(), expected.1.to_bits());
        assert_eq!(got.2.to_bits(), expected.2.to_bits());

        let (lat, lon, height) = itrs_to_geodetic_au([got.0, got.1, got.2], AU_KM);
        let expected = (lat * 360.0 / TAU, lon * 360.0 / TAU, height * AU_KM);
        let roundtrip =
            itrs_to_geodetic_compute(got.0, got.1, got.2).expect("valid ITRS coordinates");
        assert_eq!(roundtrip.0.to_bits(), expected.0.to_bits());
        assert_eq!(roundtrip.1.to_bits(), expected.1.to_bits());
        assert_eq!(roundtrip.2.to_bits(), expected.2.to_bits());
    }

    #[test]
    fn sidereal_time_wrappers_are_in_range_and_consistent() {
        let ts = TimeScales::from_utc(2020, 6, 24, 12, 34, 56.0).expect("valid UTC instant");
        let gmst = greenwich_mean_sidereal_time_radians(&ts).expect("valid sidereal time");
        let gast = greenwich_apparent_sidereal_time_radians(&ts).expect("valid sidereal time");

        // Both land in [0, 2pi).
        assert!((0.0..TAU).contains(&gmst), "gmst {gmst}");
        assert!((0.0..TAU).contains(&gast), "gast {gast}");

        // The equation of the equinoxes is a small (sub-arcminute) offset, so the
        // apparent and mean sidereal times stay close (handle the seam at 2pi).
        let diff = (gast - gmst).rem_euclid(TAU);
        let eq_eq = diff.min(TAU - diff);
        assert!(eq_eq < 1.0e-3, "equation of equinoxes too large: {eq_eq}");

        // The mean wrapper uses Skyfield's ERA-based IAU 2006 sidereal time.
        let gmst_hours = sidereal_time_hours(ts.jd_whole, ts.ut1_fraction, ts.tdb_fraction);
        assert_eq!(gmst, gmst_hours / 24.0 * TAU);
    }

    #[test]
    fn matrix_vector_product_preserves_cancellation_across_binary64_range() {
        let m = f64::MAX;
        let a = [[1.0, 1.0, -1.0], [2.0, -2.0, 1.0], [2.0, -2.0, 0.0]];
        // Exact binary sums are M + M − M, 2M − 2M + M, and 2M − 2M.
        assert_eq!(
            mat3_vec3_mul(&a, &[m; 3]).unwrap().map(f64::to_bits),
            [m.to_bits(), m.to_bits(), 0]
        );
        assert!(matches!(
            mat3_vec3_mul(&[[1.0; 3]; 3], &[m; 3]),
            Err(FrameTransformError::InvalidInput {
                field: "matrix_vector_product",
                ..
            }),
        ));
    }

    #[test]
    fn ordinary_teme_gcrs_states_match_skyfield_bits() {
        let ts = TimeScales::from_utc(2000, 1, 1, 12, 0, 0.0).unwrap();
        let ordinary = TemeStateKm {
            position_km: [7000.0, 0.0, 0.0],
            velocity_km_s: [7.0, 0.0, 0.0],
        };
        // Skyfield 1.54 TEME.rotation_at at UTC noon. The first row and
        // column give the two images of the x axis. The legacy term order
        // agrees on xx, the only component whose unit conversion overflows.
        let xx = 0x3fef_ffff_ffce_1a65;
        let rotation = teme_to_gcrs_matrix_for_state(&ts, false);
        assert_eq!(
            inline_tr(&rotation)[0].map(f64::to_bits),
            [xx, 0x3e44_f2cf_52b0_c000, 0x3efc_414d_f251_0a30]
        );
        assert_eq!(
            rotation[0].map(f64::to_bits),
            [xx, 0xbe46_91aa_821b_0000, 0xbefc_414d_ed48_9a73]
        );
        // Skyfield 1.54 state vectors in both directions.
        for (transform, position, velocity) in [
            (
                teme_to_gcrs_compute as fn(&TemeStateKm, &TimeScales, bool) -> _,
                [
                    0x40bb_57ff_ffd5_5d0e,
                    0x3f11_e67a_a7e8_8810,
                    0x3fc8_24cd_5ace_bf75,
                ],
                [
                    0x401b_ffff_ffd4_5717,
                    0x3e72_5475_685a_a800,
                    0x3f28_b924_3406_e8ea,
                ],
            ),
            (
                gcrs_to_teme_compute,
                [
                    0x40bb_57ff_ffd5_5d0e,
                    0xbf13_48f8_72ac_9240,
                    0xbfc8_24cd_5681_c9fa,
                ],
                [
                    0x401b_ffff_ffd4_5717,
                    0xbe73_bf75_31d7_a000,
                    0xbf28_b924_2f9f_8724,
                ],
            ),
        ] {
            let bits = |(x, y, z): Vec3| [x, y, z].map(f64::to_bits);
            let (p, v) = transform(&ordinary, &ts, false).unwrap();
            assert_eq!(bits(p), position);
            assert_eq!(bits(v), velocity);
        }
    }

    #[test]
    fn skyfield_velocity_transforms_keep_finite_units_in_both_directions() {
        use num_rational::BigRational;
        use num_traits::ToPrimitive;

        let ts = TimeScales::from_utc(2000, 1, 1, 12, 0, 0.0).unwrap();
        let extreme = TemeStateKm {
            position_km: [0.0; 3],
            velocity_km_s: [1e305, 0.0, 0.0],
        };
        // Skyfield 1.54 TEME.rotation_at at UTC noon. The legacy term order
        // agrees on xx, the only component whose unit conversion overflows.
        let xx = 0x3fef_ffff_ffce_1a65;
        assert_eq!(teme_to_gcrs_matrix_for_state(&ts, true)[0][0].to_bits(), xx);
        // The finite legacy y and z velocities retain their bits.
        for (transform, legacy_yz) in [
            (
                teme_to_gcrs_compute as fn(&TemeStateKm, &TimeScales, bool) -> _,
                [0x7d97_dd84_0a7c_f309, 0x7e50_183a_1c76_1b79],
            ),
            (
                gcrs_to_teme_compute,
                [0xfd99_b622_b9c7_5fe5, 0xfe50_183a_1998_3085],
            ),
        ] {
            let (_, (x, y, z)) = transform(&extreme, &ts, true).unwrap();
            let speed = BigRational::from_float(extreme.velocity_km_s[0]).unwrap();
            // The exact product needs no AU conversion. Two input operations,
            // the rotation, two output operations and the comparison cost
            // at most six relative units of error.
            let expected = (BigRational::from_float(f64::from_bits(xx)).unwrap() * speed)
                .to_f64()
                .unwrap();
            assert!((x / expected - 1.0).abs() <= 6.0 * f64::EPSILON);
            assert_eq!([y.to_bits(), z.to_bits()], legacy_yz);
        }
    }

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn pre_j2000_gmst_normalizes_turns_before_scaling() {
        // Skyfield 1.54's theta_GMST1982(2450000.0, 0.0793). Its floor
        // remainders keep both turn counts non-negative before the sum is
        // scaled by tau.
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/skyfield_events.json"))
                .unwrap();
        let bits =
            u64::from_str_radix(fixture["gmst1982_pre_j2000"].as_str().unwrap(), 16).unwrap();
        assert_eq!(compute_theta_gmst1982(2_450_000.0, 0.0793).to_bits(), bits);
    }

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn teme_axes_match_pinned_skyfield_bits() {
        // Skyfield 1.54's TEME.rotation_at(t)[axis] is column `axis` of the
        // TEME-to-GCRS rotation matrix (teme_to_gcrs_compute rotates kilometre
        // states through astronomical units, matching Skyfield's state path).
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/skyfield_events.json"))
                .unwrap();
        for row in fixture["teme_axes"].as_array().unwrap() {
            let ts =
                crate::astro::passes::UtcInstant::from_unix_microseconds(row[0].as_i64().unwrap())
                    .try_time_scales()
                    .unwrap();
            let axis = row[1].as_u64().unwrap() as usize;
            let matrix = teme_to_gcrs_matrix(&ts).unwrap();
            for (i, expected) in row[2].as_array().unwrap().iter().enumerate() {
                let bits = u64::from_str_radix(expected.as_str().unwrap(), 16).unwrap();
                assert_eq!(matrix[i][axis].to_bits(), bits, "axis {axis} row {i}");
            }
        }
    }

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn gmst_from_j2000_seconds_matches_skyfield() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/skyfield_events.json"))
                .unwrap();
        let rows = fixture["gmst1982_from_j2000_seconds"].as_array().unwrap();
        assert!(!rows.is_empty());
        for row in rows {
            let seconds =
                f64::from_bits(u64::from_str_radix(row[0].as_str().unwrap(), 16).unwrap());
            let expected = u64::from_str_radix(row[1].as_str().unwrap(), 16).unwrap();
            let gmst = greenwich_mean_sidereal_time_radians_from_j2000_seconds(seconds).unwrap();
            assert_eq!(gmst.to_bits(), expected, "{seconds} s");
        }
    }
}
