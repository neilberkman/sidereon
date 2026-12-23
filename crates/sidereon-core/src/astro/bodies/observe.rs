//! Ground-site observation convenience helpers for the Sun, Moon, and SPK bodies.
//!
//! Reduced Sun and Moon observations use Skyfield-style Earth-fixed angles from
//! [`crate::astro::frames::transforms::itrs_to_topocentric`]. Full SPK and
//! supplied-state observations follow Skyfield 1.54's apparent-place and
//! north–east–up reduction. Outside a deflecting body's apparent limb,
//! gravitational light deflection matches Skyfield 1.54 bit-for-bit; inside the
//! solar limb where the point-mass formula would diverge or jump discontinuously
//! to zero (`q · (q + e) < dlim` or `|e · p| > 0.99999999999`), solar deflection
//! follows ERFA 2.0.1 `eraLdsun`/`eraLd` (`dlim = 1e-6 / max(1, e²)`), smoothly
//! tapering to zero at the Sun's centre. The illuminated lunar fraction comes
//! from the Sun–Moon–observer phase angle. Positions from the
//! [analytic series](crate::astro::bodies::sun_moon) have sub-degree precision.

use crate::astro::angles::{phase_angle, AngleError};
use crate::astro::bodies::sun_moon::{
    sun_moon_ecef, sun_moon_eci_at, sun_moon_gcrs_at, sun_moon_mean_to_ecef, SunMoonError,
};
use crate::astro::constants::astro::{AU_KM, AU_M, SOLAR_RADIUS_KM};
use crate::astro::constants::physics::SPEED_OF_LIGHT_M_S;
use crate::astro::constants::time::{DAYS_PER_JULIAN_CENTURY, J2000_JD, SECONDS_PER_DAY};
use crate::astro::constants::units::M_PER_KM;
use crate::astro::frames::nutation::{
    build_skyfield_nutation_matrix, skyfield_iau2000a_radians, skyfield_mean_obliquity_radians,
};
use crate::astro::frames::transforms::{
    gcrs_to_itrs_matrix, gcrs_to_itrs_matrix_with_polar_motion, gcrs_to_neu, geodetic_to_itrs,
    geodetic_to_itrs_au_from_km, greenwich_apparent_sidereal_time_radians, itrs_to_topocentric,
    mat3_vec3_mul_unchecked, skyfield_gcrs_to_true_of_date_matrix, spherical,
    validate_geodetic_degrees_km, with_ut1_validity, FrameTransformError, GeodeticStationKm,
    PolarMotion,
};
use crate::astro::math::mat3::{inline_rxr, inline_tr};
use crate::astro::math::vec3::{add3, cross3, dot3, norm3, scale3, sub3, unit3};
use crate::astro::passes::UtcInstant;
use crate::astro::spk::{Spk, SpkError};
use crate::astro::time::scales::{tdb_minus_tt_series, TimeScales};
use crate::astro::time::{Validated, ValidityMode};

const TAU: f64 = core::f64::consts::TAU;
const PI: f64 = core::f64::consts::PI;
const C_AU_DAY: f64 = SPEED_OF_LIGHT_M_S * SECONDS_PER_DAY / AU_M;
const LIGHT_TIME_TOLERANCE_DAYS: f64 = 1.0e-12;
const LIGHT_TIME_ITERATIONS: usize = 10;
const EARTH_SPIN_RAD_S: f64 = 7.292_115_0e-5;
const EARTH_LIMB_RADIUS_AU: f64 = 6_378_136.6 / AU_M;
const EARTH_RECIPROCAL_MASS: f64 = 332_946.050_895;
const SOLAR_GM_M3_S2: f64 = 1.327_124_400_179_87e20;
pub(crate) const SOLAR_LIMB_RADIUS_AU: f64 = SOLAR_RADIUS_KM / AU_KM;
/// Jupiter equatorial radius (71,492 km, IAU WGCCRE) in AU.
pub(crate) const JUPITER_LIMB_RADIUS_AU: f64 = 71_492.0 / AU_KM;
/// Saturn equatorial radius (60,268 km, IAU WGCCRE) in AU.
pub(crate) const SATURN_LIMB_RADIUS_AU: f64 = 60_268.0 / AU_KM;
/// ERFA 2.0.1 `ERFA_SRS`: Schwarzschild radius of the Sun in AU (`2 G M_sun / c²`).
pub(crate) const ERFA_SRS: f64 = 1.974_125_743_36e-8;
/// ERFA 2.0.1 `eraLdn` Note 4 deflection limiter for Jupiter (`phi² / 2`).
pub(crate) const ERFA_JUPITER_DLIM: f64 = 3.0e-9;
/// ERFA 2.0.1 `eraLdn` Note 4 deflection limiter for Saturn (`phi² / 2`).
pub(crate) const ERFA_SATURN_DLIM: f64 = 3.0e-10;
const SELF_DEFLECTION_REL_EPS: f64 = 1.0e-11;
const NAIF_SUN: i32 = 10;
const NAIF_MOON: i32 = 301;
const NAIF_EARTH: i32 = 399;

/// Error returned by ground-site Sun/Moon observation helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BodyObservationError {
    /// The analytic Sun/Moon ephemeris rejected the instant or produced a
    /// non-finite vector.
    #[error("Sun/Moon ephemeris failed: {0}")]
    Ephemeris(#[from] SunMoonError),
    /// The station-to-body topocentric reduction rejected an input.
    #[error("topocentric reduction failed: {0}")]
    FrameTransform(#[from] FrameTransformError),
    /// The phase-angle geometry rejected an input (e.g. a degenerate vector).
    #[error("phase-angle geometry failed: {0}")]
    Angle(#[from] AngleError),
}

/// Topocentric look angle of a body from a ground site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyAzEl {
    /// Azimuth, degrees clockwise from north on `[0, 360)`.
    pub azimuth_deg: f64,
    /// Elevation above the local horizon, degrees on `[-90, 90]`.
    pub elevation_deg: f64,
    /// Slant range from the site to the body, kilometres.
    pub range_km: f64,
}

/// The Moon's illuminated state as seen from a ground site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoonIllumination {
    /// Sunlit fraction of the lunar disk on `[0, 1]` (0 = new, 1 = full).
    pub illuminated_fraction: f64,
    /// Sun-Moon-observer phase angle, degrees on `[0, 180]` (0 = full).
    pub phase_angle_deg: f64,
}

/// Equatorial spherical coordinates with distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Equatorial {
    /// Right ascension in degrees on `[0, 360)`.
    pub right_ascension_deg: f64,
    /// Right ascension in hours on `[0, 24)`.
    pub right_ascension_hours: f64,
    /// Declination in degrees on `[-90, 90]`.
    pub declination_deg: f64,
    /// Distance in kilometers.
    pub distance_km: f64,
}

/// Horizontal topocentric look angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Horizontal {
    /// Azimuth in degrees clockwise from north on `[0, 360)`.
    pub azimuth_deg: f64,
    /// Elevation in degrees. Refraction-corrected only when requested.
    pub elevation_deg: f64,
    /// Topocentric range in kilometers.
    pub range_km: f64,
}

/// Ecliptic spherical coordinates, true ecliptic and equinox of date.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ecliptic {
    /// Ecliptic longitude in degrees on `[0, 360)`.
    pub longitude_deg: f64,
    /// Ecliptic latitude in degrees on `[-90, 90]`.
    pub latitude_deg: f64,
    /// Distance in kilometers.
    pub distance_km: f64,
}

/// Full topocentric observation of a target from a ground site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observation {
    /// Astrometric place, light-time only, on ICRS axes for full-chain targets.
    ///
    /// Reduced Sun/Moon analytic variants carry the geometric analytic series
    /// rotated to GCRS here ([`crate::astro::bodies::sun_moon::sun_moon_gcrs_at`]),
    /// with no light time. See [`Observation::reduced`].
    pub astrometric: Equatorial,
    /// Apparent place on ICRF axes before the true-of-date rotation.
    ///
    /// Reduced Sun/Moon analytic variants apply no aberration or deflection, so
    /// this equals [`Observation::astrometric`] for them.
    pub apparent_icrs: Equatorial,
    /// Apparent place, true equator and equinox of date.
    pub apparent: Equatorial,
    /// Apparent horizontal coordinates.
    pub horizontal: Horizontal,
    /// Local apparent hour angle in degrees on `[-180, 180]` (`(-180, 180]` for
    /// reduced Sun/Moon observations).
    pub hour_angle_deg: f64,
    /// Local apparent hour angle in hours on `[-12, 12]` (`(-12, 12]` for
    /// reduced Sun/Moon observations).
    pub hour_angle_hours: f64,
    /// Apparent ecliptic coordinates of date.
    pub ecliptic: Ecliptic,
    /// True for the reduced analytic Sun/Moon variants.
    pub reduced: bool,
}

/// Optional Bennett atmospheric-refraction inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Refraction {
    /// Pressure in millibars.
    pub pressure_mbar: f64,
    /// Temperature in degrees Celsius.
    pub temperature_c: f64,
}

/// Options for general ground-site observation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ObserveOptions {
    /// Optional polar-motion coordinates. `None` uses zero pole coordinates.
    pub polar_motion: Option<PolarMotion>,
    /// Optional output-side Bennett refraction for elevation only.
    pub refraction: Option<Refraction>,
    /// Apply solar and terrestrial gravitational light deflection on the full-chain path.
    ///
    /// Outside the solar limb, solar deflection matches Skyfield 1.54
    /// bit-for-bit. Inside the solar limb, once `q · (q + e)` drops below ERFA
    /// 2.0.1 `eraLdsun`'s limiter `1e-6 / max(1, e²)` (or within Skyfield's
    /// `0.9224"` cutoff), deflection switches to ERFA 2.0.1 `eraLd`/`eraLdsun`
    /// so it stays bounded and falls smoothly to zero at centre. Terrestrial
    /// deflection retains Skyfield's `0.8 * limb` nadir guard.
    pub deflection: bool,
    /// Apply annual plus diurnal aberration on the full-chain path.
    pub aberration: bool,
}

impl Default for ObserveOptions {
    fn default() -> Self {
        Self {
            polar_motion: None,
            refraction: None,
            deflection: true,
            aberration: true,
        }
    }
}

impl ObserveOptions {
    /// Set [`Self::polar_motion`].
    #[must_use]
    pub const fn with_polar_motion(mut self, polar_motion: Option<PolarMotion>) -> Self {
        self.polar_motion = polar_motion;
        self
    }

    /// Set [`Self::refraction`].
    #[must_use]
    pub const fn with_refraction(mut self, refraction: Option<Refraction>) -> Self {
        self.refraction = refraction;
        self
    }

    /// Set [`Self::deflection`].
    #[must_use]
    pub const fn with_deflection(mut self, deflection: bool) -> Self {
        self.deflection = deflection;
        self
    }

    /// Set [`Self::aberration`].
    #[must_use]
    pub const fn with_aberration(mut self, aberration: bool) -> Self {
        self.aberration = aberration;
        self
    }
}

/// What to observe.
#[derive(Debug, Clone, Copy)]
pub enum Target<'a> {
    /// SPK-covered body by NAIF id.
    Spk {
        /// Kernel used for the target, Earth, and Sun state queries.
        kernel: &'a Spk,
        /// NAIF identifier of the target body queried relative to the SSB.
        naif_id: i32,
    },
    /// Analytic low-precision Sun, no kernel required.
    Sun,
    /// Analytic low-precision Moon, no kernel required.
    Moon,
    /// Caller-supplied SSB-centered ICRS/J2000 state plus a kernel for Earth/Sun.
    BarycentricState {
        /// Kernel used for the Earth barycentric state and solar-deflection Sun state.
        kernel: &'a Spk,
        /// Target position at the observation epoch, in SSB-centered ICRS/J2000 kilometers.
        ///
        /// The light-time reducer extrapolates this position with `velocity_km_s`.
        position_km: [f64; 3],
        /// Target velocity in SSB-centered ICRS/J2000 kilometers per second.
        ///
        /// The light-time reducer treats this velocity as constant.
        velocity_km_s: [f64; 3],
    },
}

/// Error returned by general ground-site observation.
#[derive(Debug, Clone, thiserror::Error)]
pub enum ObserveError {
    /// SPK state evaluation failed.
    #[error("SPK state failed: {0}")]
    Spk(#[from] SpkError),
    /// Frame transformation failed.
    #[error("frame transform failed: {0}")]
    FrameTransform(#[from] FrameTransformError),
    /// Analytic Sun/Moon ephemeris failed.
    #[error("Sun/Moon ephemeris failed: {0}")]
    SunMoon(#[from] SunMoonError),
    /// Angle geometry failed.
    #[error("angle geometry failed: {0}")]
    Angle(#[from] AngleError),
    /// A public input or computed intermediate was not finite.
    #[error("non-finite observation input or intermediate")]
    NonFinite,
    /// The requested geometry collapsed to a zero-length direction.
    #[error("degenerate observation geometry")]
    DegenerateGeometry,
}

/// General topocentric observation.
///
/// Refuses an instant outside the UT1 table; see [`observe_with_validity`].
pub fn observe(
    station: &GeodeticStationKm,
    time: UtcInstant,
    target: Target<'_>,
    options: ObserveOptions,
) -> Result<Observation, ObserveError> {
    observe_with_validity(station, time, target, options, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`observe`] under an explicit UT1 [`ValidityMode`].
///
/// [`ValidityMode::Strict`] refuses an instant outside the UT1 table with
/// [`FrameTransformError::Ut1OutsideCoverage`];
/// [`ValidityMode::Permissive`] observes it with the long-term UT1 and reports
/// the departure in [`Validated::degraded`]. With caller-supplied time scales,
/// use [`with_ut1_validity`] around [`observe_with_time_scales`].
pub fn observe_with_validity(
    station: &GeodeticStationKm,
    time: UtcInstant,
    target: Target<'_>,
    options: ObserveOptions,
    mode: ValidityMode,
) -> Result<Validated<Observation>, ObserveError> {
    with_ut1_validity(&time.time_scales_or_error()?, mode, |ts| {
        observe_with_time_scales(station, ts, target, options)
    })
}

/// Convenience wrapper for observing an SPK body with default options.
pub fn observe_spk_body(
    station: &GeodeticStationKm,
    time: UtcInstant,
    kernel: &Spk,
    naif_id: i32,
) -> Result<Observation, ObserveError> {
    observe_spk_body_with_validity(station, time, kernel, naif_id, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`observe_spk_body`] under an explicit UT1 [`ValidityMode`], as
/// [`observe_with_validity`].
pub fn observe_spk_body_with_validity(
    station: &GeodeticStationKm,
    time: UtcInstant,
    kernel: &Spk,
    naif_id: i32,
    mode: ValidityMode,
) -> Result<Validated<Observation>, ObserveError> {
    observe_with_validity(
        station,
        time,
        Target::Spk { kernel, naif_id },
        ObserveOptions::default(),
        mode,
    )
}

/// Geocentric apparent position of an SPK target in the true equator and equinox
/// of date, in metres.
pub(crate) fn apparent_geocentric_spk_true_of_date_m(
    target_naif: i32,
    ts: &TimeScales,
    kernel: &Spk,
) -> Result<[f64; 3], ObserveError> {
    let target = FullTarget::Spk {
        kernel,
        naif_id: target_naif,
    };
    let (position, velocity) = kernel.barycentric_au(NAIF_EARTH, ts.jd_whole, ts.tdb_fraction)?;
    let (offset, days) = solve_light_time(target, ts, position)?;
    let deflected = apply_solar_deflection(target, ts, position, offset, days)?;
    let apparent = apply_aberration(deflected, velocity, days)?;
    let tod = skyfield_gcrs_to_true_of_date_matrix(ts)?;
    let true_m = mat3_vec3_mul_unchecked(&tod, &apparent).map(|x| x * AU_M);
    validate_vec3(true_m)?;
    Ok(true_m)
}

/// Geocentric apparent analytic Sun/Moon position in the true equator and
/// equinox of date, in metres.
pub(crate) fn apparent_geocentric_analytic_true_of_date_m(
    target_naif: i32,
    ts: &TimeScales,
) -> Result<[f64; 3], ObserveError> {
    let eci = sun_moon_eci_at(ts)?;
    let mean_m = match target_naif {
        NAIF_SUN => eci.sun,
        NAIF_MOON => eci.moon,
        _ => return Err(ObserveError::DegenerateGeometry),
    };
    let nutation = nutation_matrix(ts)?;
    let true_m = mat3_vec3_mul_unchecked(&nutation, &mean_m);
    validate_vec3(true_m)?;
    Ok(true_m)
}

/// General topocentric observation with caller-supplied time scales.
pub fn observe_with_time_scales(
    station: &GeodeticStationKm,
    ts: &TimeScales,
    target: Target<'_>,
    options: ObserveOptions,
) -> Result<Observation, ObserveError> {
    match target {
        Target::Sun => observe_reduced_sun_moon(station, ts, ReducedBody::Sun, options),
        Target::Moon => observe_reduced_sun_moon(station, ts, ReducedBody::Moon, options),
        Target::Spk { kernel, naif_id } => {
            observe_full_chain(station, ts, FullTarget::Spk { kernel, naif_id }, options)
        }
        Target::BarycentricState {
            kernel,
            position_km,
            velocity_km_s,
        } => observe_full_chain(
            station,
            ts,
            FullTarget::BarycentricState {
                kernel,
                position_km,
                velocity_km_s,
            },
            options,
        ),
    }
}

/// Topocentric azimuth/elevation/range of the Sun from a ground site at an
/// instant.
///
/// Reuses [`sun_moon_ecef`] for the Earth-fixed Sun vector and
/// [`itrs_to_topocentric`] for the station-to-target ENU reduction, so the
/// azimuth/elevation convention matches the satellite look-angle path.
pub fn sun_az_el(
    station: &GeodeticStationKm,
    time: UtcInstant,
) -> Result<BodyAzEl, BodyObservationError> {
    sun_az_el_with_validity(station, time, ValidityMode::Strict).map(|validated| validated.value)
}

/// [`sun_az_el`] under an explicit UT1 [`ValidityMode`]: Strict refuses an
/// instant outside the UT1 table; Permissive evaluates it and reports the
/// departure in [`Validated::degraded`].
pub fn sun_az_el_with_validity(
    station: &GeodeticStationKm,
    time: UtcInstant,
    mode: ValidityMode,
) -> Result<Validated<BodyAzEl>, BodyObservationError> {
    with_ut1_validity(&time.time_scales_or_error()?, mode, |ts| {
        body_az_el(station, sun_moon_ecef(ts)?.sun)
    })
}

/// Topocentric azimuth/elevation/range of the Moon from a ground site at an
/// instant.
///
/// The Earth-fixed Moon vector from [`sun_moon_ecef`] is geocentric, so the
/// station-to-target subtraction in [`itrs_to_topocentric`] applies the
/// topocentric (diurnal) parallax that matters for the nearby Moon.
pub fn moon_az_el(
    station: &GeodeticStationKm,
    time: UtcInstant,
) -> Result<BodyAzEl, BodyObservationError> {
    moon_az_el_with_validity(station, time, ValidityMode::Strict).map(|validated| validated.value)
}

/// [`moon_az_el`] under an explicit UT1 [`ValidityMode`], as
/// [`sun_az_el_with_validity`].
pub fn moon_az_el_with_validity(
    station: &GeodeticStationKm,
    time: UtcInstant,
    mode: ValidityMode,
) -> Result<Validated<BodyAzEl>, BodyObservationError> {
    with_ut1_validity(&time.time_scales_or_error()?, mode, |ts| {
        body_az_el(station, sun_moon_ecef(ts)?.moon)
    })
}

pub(crate) fn body_az_el(
    station: &GeodeticStationKm,
    body_ecef_m: [f64; 3],
) -> Result<BodyAzEl, BodyObservationError> {
    let body_ecef_km = [
        body_ecef_m[0] / M_PER_KM,
        body_ecef_m[1] / M_PER_KM,
        body_ecef_m[2] / M_PER_KM,
    ];
    let (azimuth_deg, elevation_deg, range_km) = itrs_to_topocentric(body_ecef_km, station)?;
    Ok(BodyAzEl {
        azimuth_deg,
        elevation_deg,
        range_km,
    })
}

/// Illuminated fraction of the Moon as seen from a ground site at an instant.
///
/// The Sun-Moon-observer phase angle is the existing
/// [`phase_angle`] (the satellite Sun-target-observer geometry) evaluated with
/// the Moon as the target and the site as the observer, both from the Earth-fixed
/// Sun/Moon vectors of [`sun_moon_ecef`]. The illuminated fraction follows from
/// the half-angle relation `k = (1 + cos(phase)) / 2`. Topocentric and geocentric
/// fractions differ only negligibly; the site-relative phase angle is used for
/// consistency with the other site helpers in this module.
pub fn moon_illumination(
    station: &GeodeticStationKm,
    time: UtcInstant,
) -> Result<MoonIllumination, BodyObservationError> {
    moon_illumination_with_validity(station, time, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`moon_illumination`] under an explicit UT1 [`ValidityMode`], as
/// [`sun_az_el_with_validity`].
pub fn moon_illumination_with_validity(
    station: &GeodeticStationKm,
    time: UtcInstant,
    mode: ValidityMode,
) -> Result<Validated<MoonIllumination>, BodyObservationError> {
    with_ut1_validity(&time.time_scales_or_error()?, mode, |ts| {
        moon_illumination_at(station, ts)
    })
}

fn moon_illumination_at(
    station: &GeodeticStationKm,
    ts: &TimeScales,
) -> Result<MoonIllumination, BodyObservationError> {
    let sun_moon = sun_moon_ecef(ts)?;
    let sun_km = scale_m_to_km(sun_moon.sun);
    let moon_km = scale_m_to_km(sun_moon.moon);
    let (stn_x, stn_y, stn_z) = geodetic_to_itrs(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    )?;
    let observer_km = [stn_x, stn_y, stn_z];

    let phase_angle_deg = phase_angle(moon_km, sun_km, observer_km)?;
    let illuminated_fraction = (1.0 + libm::cos(phase_angle_deg.to_radians())) / 2.0;
    Ok(MoonIllumination {
        illuminated_fraction,
        phase_angle_deg,
    })
}

fn scale_m_to_km(v: [f64; 3]) -> [f64; 3] {
    [v[0] / M_PER_KM, v[1] / M_PER_KM, v[2] / M_PER_KM]
}

#[derive(Debug, Clone, Copy)]
enum FullTarget<'a> {
    Spk {
        kernel: &'a Spk,
        naif_id: i32,
    },
    BarycentricState {
        kernel: &'a Spk,
        position_km: [f64; 3],
        velocity_km_s: [f64; 3],
    },
}

impl<'a> FullTarget<'a> {
    fn kernel(self) -> &'a Spk {
        match self {
            FullTarget::Spk { kernel, .. } | FullTarget::BarycentricState { kernel, .. } => kernel,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum ReducedBody {
    Sun,
    Moon,
}

fn observe_full_chain(
    station: &GeodeticStationKm,
    ts: &TimeScales,
    target: FullTarget<'_>,
    options: ObserveOptions,
) -> Result<Observation, ObserveError> {
    validate_refraction(options.refraction)?;
    validate_geodetic_degrees_km(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    )?;
    let itrs = match options.polar_motion {
        Some(pole) => gcrs_to_itrs_matrix_with_polar_motion(ts, pole)?,
        None => gcrs_to_itrs_matrix(ts)?,
    };
    let site_itrs = geodetic_to_itrs_au_from_km(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    );
    let [x, y, z] = site_itrs;
    let site_velocity = scale3([-y, x, 0.0 * z], EARTH_SPIN_RAD_S * SECONDS_PER_DAY);
    let inverse = inline_tr(&itrs);
    let site_gcrs = mat3_vec3_mul_unchecked(&inverse, &site_itrs);
    let (earth, earth_velocity) =
        target
            .kernel()
            .barycentric_au(NAIF_EARTH, ts.jd_whole, ts.tdb_fraction)?;
    let observer = add3(earth, site_gcrs);
    let velocity = add3(
        earth_velocity,
        mat3_vec3_mul_unchecked(&inverse, &site_velocity),
    );
    let (offset, days) = solve_light_time(target, ts, observer)?;
    let astrometric = equatorial_au(offset)?;

    let mut apparent_au = offset;
    if options.deflection {
        apparent_au = apply_solar_deflection(target, ts, observer, apparent_au, days)?;
        let site_norm = norm3(site_gcrs);
        let site_len = norm3_or_hypot(site_gcrs);
        if site_len > 0.0 && site_len.is_finite() {
            let apparent_norm = norm3(apparent_au);
            let raw_denom = apparent_norm * site_norm;
            let raw_dot = dot3(apparent_au, site_gcrs);
            let cos_zenith = if raw_denom > 0.0 && raw_denom.is_finite() && raw_dot.is_finite() {
                raw_dot / raw_denom
            } else {
                let apparent_len = norm3_or_hypot(apparent_au);
                if apparent_len > 0.0 && apparent_len.is_finite() {
                    dot3(
                        apparent_au.map(|x| x / apparent_len),
                        site_gcrs.map(|x| x / site_len),
                    )
                } else {
                    0.0
                }
            };
            let limb = libm::asin((EARTH_LIMB_RADIUS_AU / site_len).min(1.0));
            let nadir = (PI - libm::acos(clamp_unit(cos_zenith))) / limb;
            if nadir >= 0.8 {
                apparent_au = add3(
                    apparent_au,
                    deflection(apparent_au, site_gcrs, EARTH_RECIPROCAL_MASS),
                );
                validate_vec3(apparent_au)?;
            }
        }
    }
    if options.aberration {
        apparent_au = apply_aberration(apparent_au, velocity, days)?;
    }
    let apparent_icrs = equatorial_au(apparent_au)?;
    let tod = skyfield_gcrs_to_true_of_date_matrix(ts)?;
    let apparent = equatorial_au(mat3_vec3_mul_unchecked(&tod, &apparent_au))?;

    let neu = gcrs_to_neu(station.latitude_deg, station.longitude_deg, &itrs);
    let (az, el, range) = spherical_observation(mat3_vec3_mul_unchecked(&neu, &apparent_au))?;
    let horizontal = Horizontal {
        azimuth_deg: az * 360.0 / TAU,
        elevation_deg: match options.refraction {
            Some(refraction) => apply_refraction(el.to_degrees(), Some(refraction))?,
            None => el * 360.0 / TAU,
        },
        range_km: range * AU_KM,
    };
    ensure_finite(horizontal.range_km)?;

    let obliquity = true_obliquity_radians(ts)?;
    let (s, c) = (libm::sin(obliquity), libm::cos(obliquity));
    let ecliptic_matrix = inline_rxr(&[[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], &tod);
    let (lon, lat, distance) =
        spherical_observation(mat3_vec3_mul_unchecked(&ecliptic_matrix, &apparent_au))?;
    let ecliptic = Ecliptic {
        longitude_deg: lon * 360.0 / TAU,
        latitude_deg: lat * 360.0 / TAU,
        distance_km: distance * AU_KM,
    };
    ensure_finite(ecliptic.distance_km)?;

    let (longitude, _, _) = spherical_observation(mat3_vec3_mul_unchecked(&itrs, &apparent_au))?;
    let hour_angle = (station.longitude_deg / 360.0 * TAU - longitude + PI).rem_euclid(TAU) - PI;
    Ok(Observation {
        astrometric,
        apparent_icrs,
        apparent,
        horizontal,
        hour_angle_deg: hour_angle * 360.0 / TAU,
        hour_angle_hours: hour_angle * 24.0 / TAU,
        ecliptic,
        reduced: false,
    })
}

fn observe_reduced_sun_moon(
    station: &GeodeticStationKm,
    ts: &TimeScales,
    body: ReducedBody,
    options: ObserveOptions,
) -> Result<Observation, ObserveError> {
    validate_refraction(options.refraction)?;

    let eci = sun_moon_eci_at(ts)?;
    let gcrs = sun_moon_gcrs_at(ts)?;
    let (mean_m, gcrs_m) = match body {
        ReducedBody::Sun => (eci.sun, gcrs.sun),
        ReducedBody::Moon => (eci.moon, gcrs.moon),
    };
    let astrometric = equatorial_from_vector(scale_m_to_km(gcrs_m))?;
    let apparent_icrs = astrometric;

    let nutation = nutation_matrix(ts)?;
    let true_m = mat3_vec3_mul_unchecked(&nutation, &mean_m);
    let true_km = scale_m_to_km(true_m);
    let u_tod = unit_checked(true_km)?;
    let apparent = equatorial_from_unit(u_tod, norm_checked(true_km)?);

    let ecef = sun_moon_mean_to_ecef(eci, ts)?;
    let body_ecef_km = match body {
        ReducedBody::Sun => scale_m_to_km(ecef.sun),
        ReducedBody::Moon => scale_m_to_km(ecef.moon),
    };
    let (azimuth_deg, elevation_deg, range_km) = itrs_to_topocentric(body_ecef_km, station)?;
    let horizontal = Horizontal {
        azimuth_deg,
        elevation_deg: apply_refraction(elevation_deg, options.refraction)?,
        range_km,
    };
    let (hour_angle_deg, hour_angle_hours) = hour_angle(station, ts, apparent)?;
    let ecliptic = ecliptic_from_true_equatorial(ts, u_tod, apparent.distance_km)?;

    Ok(Observation {
        astrometric,
        apparent_icrs,
        apparent,
        horizontal,
        hour_angle_deg,
        hour_angle_hours,
        ecliptic,
        reduced: true,
    })
}

fn solve_light_time(
    target: FullTarget<'_>,
    ts: &TimeScales,
    observer: [f64; 3],
) -> Result<([f64; 3], f64), ObserveError> {
    let mut days = 0.0;
    for _ in 0..LIGHT_TIME_ITERATIONS {
        let position = match target {
            FullTarget::Spk { kernel, naif_id } => {
                let fraction = ts.tdb_fraction - days;
                kernel.barycentric_au(naif_id, ts.jd_whole, fraction)?.0
            }
            FullTarget::BarycentricState {
                position_km,
                velocity_km_s,
                ..
            } => {
                validate_vec3(velocity_km_s)?;
                let propagated = sub3(position_km, scale3(velocity_km_s, days * SECONDS_PER_DAY));
                propagated.map(|x| x / AU_KM)
            }
        };
        let offset = sub3(position, observer);
        let next = match norm_checked(offset) {
            Ok(distance) => distance / C_AU_DAY,
            Err(_) if days != 0.0 && matches!(target, FullTarget::BarycentricState { .. }) => {
                break;
            }
            Err(error) => return Err(error),
        };
        if (next - days).abs() < LIGHT_TIME_TOLERANCE_DAYS {
            return Ok((offset, next));
        }
        days = next;
    }
    match target {
        FullTarget::BarycentricState {
            position_km,
            velocity_km_s,
            ..
        } => constant_velocity_light_time(
            sub3(position_km.map(|x| x / AU_KM), observer),
            velocity_km_s,
        ),
        FullTarget::Spk { .. } => Err(ObserveError::DegenerateGeometry),
    }
}

fn constant_velocity_light_time(
    position: [f64; 3],
    velocity_km_s: [f64; 3],
) -> Result<([f64; 3], f64), ObserveError> {
    let distance = norm_checked(position)?;
    let direction = position.map(|x| x / distance);
    let beta = velocity_km_s.map(|v| v / (SPEED_OF_LIGHT_M_S / M_PER_KM));
    let speed = norm3(beta);
    // With u = c * light_time / distance, the light cone gives
    // (1 - |beta|²) * u² + 2 * (direction · beta) * u - 1 = 0.
    let a = (1.0 - speed) * (1.0 + speed);
    let b = dot3(direction, beta);
    let u = if a > 0.0 {
        let root = (b * b + a).sqrt();
        if b < 0.0 {
            (root - b) / a
        } else {
            1.0 / (root + b)
        }
    } else if a == 0.0 && b > 0.0 {
        0.5 / b
    } else if b > 0.0 && b * b + a == 0.0 {
        1.0 / b
    } else {
        return Err(ObserveError::DegenerateGeometry);
    };
    let range = distance * u;
    let days = range / C_AU_DAY;
    if days <= 0.0 || !days.is_finite() {
        return Err(ObserveError::DegenerateGeometry);
    }
    let offset = core::array::from_fn(|i| (direction[i] / u - beta[i]) * range);
    norm_checked(offset)?;
    Ok((offset, days))
}

fn apply_solar_deflection(
    target: FullTarget<'_>,
    ts: &TimeScales,
    observer: [f64; 3],
    offset: [f64; 3],
    days: f64,
) -> Result<[f64; 3], ObserveError> {
    if matches!(
        target,
        FullTarget::Spk {
            naif_id: NAIF_SUN,
            ..
        }
    ) {
        return Ok(offset);
    }
    let kernel = target.kernel();
    let (sun, _) = kernel.barycentric_au(NAIF_SUN, ts.jd_whole, ts.tdb_fraction)?;
    let distance = norm_checked(offset)?;
    let unit = offset.map(|x| x / distance);
    let delay = (dot3(unit, sub3(sun, observer)) / C_AU_DAY).clamp(0.0, days);
    let whole_delay = delay.floor();
    let fraction = ts.tt_fraction - (delay - whole_delay);
    let whole = ts.jd_whole - whole_delay;
    let centuries = (whole - J2000_JD + fraction) / DAYS_PER_JULIAN_CENTURY;
    let tdb_fraction = fraction + tdb_minus_tt_series(centuries) / SECONDS_PER_DAY;
    let (sun, _) = kernel.barycentric_au(NAIF_SUN, whole, tdb_fraction)?;
    let obs_from_sun = sub3(observer, sun);
    let em = norm3_or_hypot(obs_from_sun);
    let dlim = erfa_ldsun_dlim(em);
    let shifted = apply_deflection_with_limb(offset, obs_from_sun, 1.0, SOLAR_LIMB_RADIUS_AU, dlim);
    validate_vec3(shifted)?;
    Ok(shifted)
}

/// ERFA 2.0.1 `eraLdsun` deflection limiter (`1e-6 / max(1, em²)`).
pub(crate) fn erfa_ldsun_dlim(em: f64) -> f64 {
    let mut em2 = em * em;
    if em2 < 1.0 {
        em2 = 1.0;
    }
    1.0e-6 / if em2 > 1.0 { em2 } else { 1.0 }
}

/// ERFA 2.0.1 `eraLd` gravitational light deflection for unit direction vectors.
///
/// Follows ERFA 2.0.1 `src/ld.c` operation order verbatim:
/// `qpe = q + e`, `qdqpe = eraPdp(q, qpe)`,
/// `w = bm * ERFA_SRS / em / max(qdqpe, dlim)`,
/// `eq = eraPxp(e, q)`, `peq = eraPxp(p, eq)`, `p1 = p + w * peq`.
pub(crate) fn erfa_ld(
    bm: f64,
    p: [f64; 3],
    q: [f64; 3],
    e: [f64; 3],
    em: f64,
    dlim: f64,
) -> [f64; 3] {
    let qpe = [q[0] + e[0], q[1] + e[1], q[2] + e[2]];
    let qdqpe = dot3(q, qpe);
    let denom = if qdqpe > dlim { qdqpe } else { dlim };
    let w = bm * ERFA_SRS / em / denom;
    let eq = cross3(e, q);
    let peq = cross3(p, eq);
    [p[0] + w * peq[0], p[1] + w * peq[1], p[2] + w * peq[2]]
}

fn apply_deflection_with_limb(
    position: [f64; 3],
    observer: [f64; 3],
    reciprocal_mass: f64,
    limb_radius_au: f64,
    dlim: f64,
) -> [f64; 3] {
    let p = norm3_or_hypot(position);
    let e = norm3_or_hypot(observer);
    if p == 0.0 || e == 0.0 {
        return position;
    }
    let target = [
        position[0] + observer[0],
        position[1] + observer[1],
        position[2] + observer[2],
    ];
    let (q_hat, is_self) = if target.iter().all(|x| x.is_finite()) {
        let q = norm3_or_hypot(target);
        if q <= SELF_DEFLECTION_REL_EPS * e {
            ([0.0; 3], true)
        } else if q.is_finite() {
            (target.map(|x| x / q), false)
        } else {
            let half = target.map(|x| x * 0.5);
            let q_half = norm3_or_hypot(half);
            (half.map(|x| x / q_half), false)
        }
    } else {
        let half = [
            position[0] * 0.5 + observer[0] * 0.5,
            position[1] * 0.5 + observer[1] * 0.5,
            position[2] * 0.5 + observer[2] * 0.5,
        ];
        let q_half = norm3_or_hypot(half);
        if q_half <= 0.5 * SELF_DEFLECTION_REL_EPS * e {
            ([0.0; 3], true)
        } else {
            (half.map(|x| x / q_half), false)
        }
    };
    if is_self {
        return position;
    }
    let p_hat = position.map(|x| x / p);
    let e_hat = observer.map(|x| x / e);
    let ep = dot3(e_hat, p_hat);
    let qe = dot3(q_hat, e_hat);
    let sin_sep = norm3(cross3(e_hat, p_hat));
    let inside_limb = ep < 0.0 && qe < 0.0 && sin_sep < limb_radius_au / e;
    let qdqpe = dot3(
        q_hat,
        [
            q_hat[0] + e_hat[0],
            q_hat[1] + e_hat[1],
            q_hat[2] + e_hat[2],
        ],
    );
    if inside_limb && dlim > 0.0 && (qdqpe < dlim || ep.abs() > 0.999_999_999_99) {
        let p1 = erfa_ld(1.0 / reciprocal_mass, p_hat, q_hat, e_hat, e, dlim);
        let shifted = p1.map(|x| x * p);
        if shifted.iter().all(|x| x.is_finite()) {
            return shifted;
        }
        return position;
    }
    add3(position, deflection(position, observer, reciprocal_mass))
}

fn deflection(position: [f64; 3], observer: [f64; 3], reciprocal_mass: f64) -> [f64; 3] {
    let target = add3(position, observer);
    let p = norm3_or_hypot(position);
    let e = norm3_or_hypot(observer);
    if p == 0.0 || e == 0.0 {
        return [0.0; 3];
    }
    let p_hat = position.map(|x| x / p);
    let q_hat = if target.iter().all(|x| x.is_finite()) {
        let q = norm3_or_hypot(target);
        if q == 0.0 {
            target
        } else if q.is_finite() {
            target.map(|x| x / q)
        } else {
            let half = target.map(|x| x * 0.5);
            let q_half = norm3_or_hypot(half);
            half.map(|x| x / q_half)
        }
    } else {
        let half = add3(position.map(|x| x * 0.5), observer.map(|x| x * 0.5));
        let q_half = norm3_or_hypot(half);
        if q_half == 0.0 {
            half
        } else {
            half.map(|x| x / q_half)
        }
    };
    let e_hat = observer.map(|x| x / e);
    let ep = dot3(e_hat, p_hat);
    let denom = 1.0 + dot3(q_hat, e_hat);
    if ep.abs() > 0.999_999_999_99 || denom <= 0.0 {
        return [0.0; 3];
    }
    let pq = dot3(p_hat, q_hat);
    let factor = 2.0 * SOLAR_GM_M3_S2
        / (SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S * e * AU_M * reciprocal_mass);
    let delta = core::array::from_fn(|i| factor * (pq * e_hat[i] - ep * q_hat[i]) / denom * p);
    if factor > 0.0 && factor.is_finite() && delta.iter().all(|x| x.is_finite()) {
        return delta;
    }
    let (p_m, p_exp) = libm::frexp(p);
    let (e_m, e_exp) = libm::frexp(e);
    let scale_m = (2.0 * SOLAR_GM_M3_S2
        / (SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S * AU_M * reciprocal_mass))
        * (p_m / e_m);
    let scale_exp = p_exp - e_exp;
    core::array::from_fn(|i| {
        libm::ldexp(
            scale_m * ((pq * e_hat[i] - ep * q_hat[i]) / denom),
            scale_exp,
        )
    })
}

fn apply_aberration(
    position: [f64; 3],
    velocity: [f64; 3],
    days: f64,
) -> Result<[f64; 3], ObserveError> {
    validate_vec3(velocity)?;
    let speed = norm3(velocity);
    let beta = speed / C_AU_DAY;
    if !(0.0..1.0).contains(&beta) {
        return Err(ObserveError::NonFinite);
    }
    let cos_angle = dot3(position, velocity) / (days * C_AU_DAY * speed + f64::MIN_POSITIVE);
    let gamma_inverse = (1.0 - beta * beta).sqrt();
    let p = beta * cos_angle;
    let q = (1.0 + p / (1.0 + gamma_inverse)) * days;
    let shifted =
        core::array::from_fn(|i| (position[i] * gamma_inverse + q * velocity[i]) / (1.0 + p));
    validate_vec3(shifted)?;
    Ok(shifted)
}

fn spherical_observation(vector: [f64; 3]) -> Result<(f64, f64, f64), ObserveError> {
    validate_vec3(vector)?;
    if vector == [0.0; 3] {
        return Err(ObserveError::DegenerateGeometry);
    }
    Ok(spherical(vector))
}

fn equatorial_au(vector: [f64; 3]) -> Result<Equatorial, ObserveError> {
    let (ra, dec, distance) = spherical_observation(vector)?;
    let distance_km = distance * AU_KM;
    ensure_finite(distance_km)?;
    Ok(Equatorial {
        right_ascension_deg: ra * 360.0 / TAU,
        right_ascension_hours: ra * 24.0 / TAU,
        declination_deg: dec * 360.0 / TAU,
        distance_km,
    })
}

fn hour_angle(
    station: &GeodeticStationKm,
    ts: &TimeScales,
    apparent: Equatorial,
) -> Result<(f64, f64), ObserveError> {
    let gast_deg = greenwich_apparent_sidereal_time_radians(ts)?.to_degrees();
    let hour_angle_deg =
        wrap_pm180(gast_deg + station.longitude_deg - apparent.right_ascension_deg);
    Ok((hour_angle_deg, hour_angle_deg / 15.0))
}

fn ecliptic_from_true_equatorial(
    ts: &TimeScales,
    u_tod: [f64; 3],
    distance_km: f64,
) -> Result<Ecliptic, ObserveError> {
    let eps_true = true_obliquity_radians(ts)?;
    let cos_eps = libm::cos(eps_true);
    let sin_eps = libm::sin(eps_true);
    let x = u_tod[0];
    let y = cos_eps * u_tod[1] + sin_eps * u_tod[2];
    let z = -sin_eps * u_tod[1] + cos_eps * u_tod[2];
    Ok(Ecliptic {
        longitude_deg: wrap_360(libm::atan2(y, x).to_degrees()),
        latitude_deg: libm::asin(clamp_unit(z)).to_degrees(),
        distance_km,
    })
}

fn true_obliquity_radians(ts: &TimeScales) -> Result<f64, ObserveError> {
    let mean = skyfield_mean_obliquity_radians(ts.jd_tdb).map_err(|_| ObserveError::NonFinite)?;
    let (_dpsi, deps) = skyfield_iau2000a_radians(ts.jd_tt).map_err(|_| ObserveError::NonFinite)?;
    let eps = mean + deps;
    ensure_finite(eps)?;
    Ok(eps)
}

fn nutation_matrix(ts: &TimeScales) -> Result<[[f64; 3]; 3], ObserveError> {
    let mean = skyfield_mean_obliquity_radians(ts.jd_tdb).map_err(|_| ObserveError::NonFinite)?;
    let (dpsi, deps) = skyfield_iau2000a_radians(ts.jd_tt).map_err(|_| ObserveError::NonFinite)?;
    build_skyfield_nutation_matrix(mean, mean + deps, dpsi).map_err(|_| ObserveError::NonFinite)
}

fn equatorial_from_vector(vector_km: [f64; 3]) -> Result<Equatorial, ObserveError> {
    let distance_km = norm_checked(vector_km)?;
    Ok(equatorial_from_unit(
        scale3(vector_km, 1.0 / distance_km),
        distance_km,
    ))
}

fn equatorial_from_unit(unit: [f64; 3], distance_km: f64) -> Equatorial {
    let right_ascension_deg = wrap_360(libm::atan2(unit[1], unit[0]).to_degrees());
    Equatorial {
        right_ascension_deg,
        right_ascension_hours: right_ascension_deg / 15.0,
        declination_deg: libm::asin(clamp_unit(unit[2])).to_degrees(),
        distance_km,
    }
}

fn apply_refraction(
    elevation_deg: f64,
    refraction: Option<Refraction>,
) -> Result<f64, ObserveError> {
    ensure_finite(elevation_deg)?;
    let Some(refraction) = refraction else {
        return Ok(elevation_deg);
    };
    const MINIMUM_ALTITUDE: f64 = -1.0;
    const MAXIMUM_ALTITUDE: f64 = 89.9;
    let domain = MINIMUM_ALTITUDE..=MAXIMUM_ALTITUDE;
    if !domain.contains(&elevation_deg) {
        return Ok(elevation_deg + 0.0);
    }

    let scale = 0.28 * refraction.pressure_mbar / (refraction.temperature_c + 273.0);
    ensure_finite(scale)?;
    let corrected = |altitude: f64| {
        let change = if domain.contains(&altitude) {
            let argument = (altitude + 7.31 / (altitude + 4.4)).to_radians();
            (0.016667 / libm::tan(argument)) * scale
        } else {
            0.0
        };
        elevation_deg + change
    };

    let mut altitude = elevation_deg;
    let mut checkpoint = altitude;
    let mut interval = 1_usize;
    let mut remaining = interval;
    loop {
        let next = corrected(altitude);
        if (next - altitude).abs() <= 3.0e-5 {
            return Ok(next);
        }
        if next.to_bits() == checkpoint.to_bits() {
            break;
        }
        altitude = next;
        remaining -= 1;
        if remaining == 0 {
            checkpoint = altitude;
            interval = interval.saturating_mul(2);
            remaining = interval;
        }
    }

    // The fixed-point iteration can oscillate at high pressure. A bracket
    // inside the correction interval still supplies a finite solution.
    let mut low = MINIMUM_ALTITUDE;
    let mut high = MAXIMUM_ALTITUDE;
    let residual = |altitude| corrected(altitude) - altitude;
    let low_value = residual(low);
    let high_value = residual(high);
    if low_value == 0.0 {
        return Ok(low);
    }
    if high_value == 0.0 {
        return Ok(high);
    }
    if low_value.is_sign_positive() == high_value.is_sign_positive() {
        return Err(ObserveError::DegenerateGeometry);
    }
    for _ in 0..64 {
        let mid = low + (high - low) * 0.5;
        if mid == low || mid == high {
            return Ok(mid);
        }
        if residual(mid).is_sign_positive() == low_value.is_sign_positive() {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(low + (high - low) * 0.5)
}

fn validate_refraction(refraction: Option<Refraction>) -> Result<(), ObserveError> {
    if let Some(refraction) = refraction {
        ensure_finite(refraction.pressure_mbar)?;
        ensure_finite(refraction.temperature_c)?;
    }
    Ok(())
}

fn norm3_or_hypot(vector: [f64; 3]) -> f64 {
    let norm = norm3(vector);
    if norm > 0.0 && norm.is_finite() {
        norm
    } else {
        libm::hypot(libm::hypot(vector[0], vector[1]), vector[2])
    }
}

fn norm_checked(vector: [f64; 3]) -> Result<f64, ObserveError> {
    validate_vec3(vector)?;
    let norm = norm3_or_hypot(vector);
    if !norm.is_finite() {
        return Err(ObserveError::NonFinite);
    }
    if norm == 0.0 {
        return Err(ObserveError::DegenerateGeometry);
    }
    Ok(norm)
}

fn unit_checked(vector: [f64; 3]) -> Result<[f64; 3], ObserveError> {
    unit3(vector).ok_or(ObserveError::DegenerateGeometry)
}

fn validate_vec3(vector: [f64; 3]) -> Result<(), ObserveError> {
    if vector.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(ObserveError::NonFinite)
    }
}

fn ensure_finite(value: f64) -> Result<(), ObserveError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(ObserveError::NonFinite)
    }
}

fn wrap_360(deg: f64) -> f64 {
    deg.rem_euclid(360.0)
}

fn wrap_pm180(deg: f64) -> f64 {
    let wrapped = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped <= -180.0 {
        wrapped + 360.0
    } else {
        wrapped
    }
}

fn clamp_unit(value: f64) -> f64 {
    value.clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference site: Royal Observatory, Greenwich (WGS84), altitude ~46 m.
    fn greenwich() -> GeodeticStationKm {
        GeodeticStationKm {
            latitude_deg: 51.4769,
            longitude_deg: 0.0,
            altitude_km: 0.046,
        }
    }

    fn observe_fixture_spk() -> Spk {
        Spk::from_bytes(include_bytes!(
            "../../../tests/fixtures/bodies/observe_de.bsp"
        ))
        .expect("fixture SPK")
    }

    #[test]
    fn constant_velocity_targets_have_finite_retarded_positions() {
        let kernel = observe_fixture_spk();
        let ts = TimeScales::from_utc(2024, 1, 1, 0, 0, 0.0).unwrap();
        let c = SPEED_OF_LIGHT_M_S / M_PER_KM;
        // The radial distances are 1 / (1 + beta) AU. The transverse case
        // gives a 3-4-5 triangle with the initial 1 AU separation.
        for (velocity, expected, distance) in [
            ([0.5 * c, 0.0, 0.0], [2.0 / 3.0, 0.0, 0.0], 2.0 / 3.0),
            ([-0.5 * c, 0.0, 0.0], [2.0, 0.0, 0.0], 2.0),
            ([0.0, 0.6 * c, 0.0], [1.0, -0.75, 0.0], 1.25),
            ([c, 0.0, 0.0], [0.5, 0.0, 0.0], 0.5),
        ] {
            let target = FullTarget::BarycentricState {
                kernel: &kernel,
                position_km: [AU_KM, 0.0, 0.0],
                velocity_km_s: velocity,
            };
            let (offset, days) = solve_light_time(target, &ts, [0.0; 3]).unwrap();
            assert_eq!(offset.map(f64::to_bits), expected.map(f64::to_bits));
            assert_eq!(days.to_bits(), (distance / C_AU_DAY).to_bits());
        }
    }

    #[test]
    fn body_observation_rejects_invalid_datetimes() {
        let station = greenwich();
        let kernel = observe_fixture_spk();
        let options = ObserveOptions::default();
        let error = FrameTransformError::InvalidInput {
            field: "datetime",
            reason: "invalid UTC instant",
        };
        for micros in [i64::MIN, i64::MAX] {
            let time = UtcInstant::from_unix_microseconds(micros);
            for result in [
                observe(&station, time, Target::Sun, options).unwrap_err(),
                observe_spk_body(&station, time, &kernel, 10).unwrap_err(),
            ] {
                assert!(matches!(result, ObserveError::FrameTransform(found) if found == error));
            }
            for result in [
                sun_az_el(&station, time).unwrap_err(),
                moon_az_el(&station, time).unwrap_err(),
                moon_illumination(&station, time).unwrap_err(),
            ] {
                assert!(
                    matches!(result, BodyObservationError::FrameTransform(found) if found == error)
                );
            }
            for mode in [ValidityMode::Strict, ValidityMode::Permissive] {
                for result in [
                    observe_with_validity(&station, time, Target::Sun, options, mode).unwrap_err(),
                    observe_spk_body_with_validity(&station, time, &kernel, 10, mode).unwrap_err(),
                ] {
                    assert!(
                        matches!(result, ObserveError::FrameTransform(found) if found == error)
                    );
                }
                for result in [
                    sun_az_el_with_validity(&station, time, mode).unwrap_err(),
                    moon_az_el_with_validity(&station, time, mode).unwrap_err(),
                    moon_illumination_with_validity(&station, time, mode).unwrap_err(),
                ] {
                    assert!(
                        matches!(result, BodyObservationError::FrameTransform(found) if found == error)
                    );
                }
            }
        }
    }

    #[test]
    fn observation_after_the_ut1_table_is_refused_or_reported() {
        // 2027-09-01 is past the embedded UT1 table, which ends in 2027-07.
        let time = UtcInstant::from_utc(2027, 9, 1, 12, 0, 0, 0).expect("valid UTC");
        let after = Some(crate::astro::time::DegradeReason::AfterCoverage);
        let refused = FrameTransformError::Ut1OutsideCoverage {
            reason: crate::astro::time::DegradeReason::AfterCoverage,
        };

        assert!(matches!(
            observe(&greenwich(), time, Target::Sun, ObserveOptions::default()),
            Err(ObserveError::FrameTransform(error)) if error == refused
        ));
        let observed = observe_with_validity(
            &greenwich(),
            time,
            Target::Sun,
            ObserveOptions::default(),
            ValidityMode::Permissive,
        )
        .expect("permissive observation");
        assert_eq!(observed.degraded, after);
        assert!(observed.value.horizontal.elevation_deg.is_finite());

        assert_eq!(
            sun_az_el(&greenwich(), time),
            Err(BodyObservationError::FrameTransform(refused))
        );
        let sun = sun_az_el_with_validity(&greenwich(), time, ValidityMode::Permissive)
            .expect("permissive Sun");
        assert_eq!(sun.degraded, after);
        // Near noon at Greenwich in September the Sun is well up.
        assert!(sun.value.elevation_deg > 30.0);
        let moon = moon_illumination_with_validity(&greenwich(), time, ValidityMode::Permissive)
            .expect("permissive Moon illumination");
        assert_eq!(moon.degraded, after);

        // Inside the table both modes agree bit for bit.
        let inside = UtcInstant::from_utc(2024, 6, 20, 12, 1, 42, 0).expect("valid UTC");
        let strict = sun_az_el(&greenwich(), inside).expect("in table");
        let permissive = sun_az_el_with_validity(&greenwich(), inside, ValidityMode::Permissive)
            .expect("in table");
        assert_eq!(permissive.degraded, None);
        assert_eq!(permissive.value, strict);
    }

    #[test]
    fn sun_az_el_at_solar_transit_is_due_south_and_high() {
        // Apparent solar upper transit at Greenwich on 2024-06-20 is 12:01:42 UTC
        // (Skyfield de421 meridian_transits). At that instant the Sun is on the
        // meridian: Skyfield gives az 180.000 deg, alt 61.960 deg, range
        // 1.52011e8 km (near aphelion). The low-precision analytic series is held
        // to 0.5 deg in az/el and 5.0e5 km in range.
        let time = UtcInstant::from_utc(2024, 6, 20, 12, 1, 42, 0).expect("valid UTC");
        let look = sun_az_el(&greenwich(), time).expect("valid sun geometry");
        assert!(
            (look.azimuth_deg - 180.0).abs() < 0.5,
            "sun azimuth {}",
            look.azimuth_deg
        );
        assert!(
            (look.elevation_deg - 61.960).abs() < 0.5,
            "sun elevation {}",
            look.elevation_deg
        );
        assert!(
            (look.range_km - 1.52011e8).abs() < 5.0e5,
            "sun range {}",
            look.range_km
        );
    }

    #[test]
    fn moon_illumination_tracks_full_moon() {
        // Full moon of 2024-04-23 23:49 UTC. Skyfield's (de421) geocentric
        // illuminated fraction at this instant is 0.9998 (phase angle 1.68 deg).
        // The low-precision analytic series is held to a coarse tolerance:
        // fraction within 0.02, phase angle below 11 deg.
        let time = UtcInstant::from_utc(2024, 4, 23, 23, 49, 0, 0).expect("valid UTC");
        let illum = moon_illumination(&greenwich(), time).expect("valid moon illumination");
        assert!(
            (illum.illuminated_fraction - 0.998).abs() < 0.02,
            "full-moon fraction {}",
            illum.illuminated_fraction
        );
        assert!(
            illum.phase_angle_deg < 11.0,
            "full-moon phase angle {}",
            illum.phase_angle_deg
        );
    }

    #[test]
    fn moon_illumination_tracks_new_moon() {
        // New moon of 2024-04-08 18:21 UTC (the total-eclipse new moon). Skyfield's
        // (de421) geocentric fraction is 0.0000 (phase angle 179.65 deg). Held to
        // fraction within 0.02 and phase angle above 168 deg.
        let time = UtcInstant::from_utc(2024, 4, 8, 18, 21, 0, 0).expect("valid UTC");
        let illum = moon_illumination(&greenwich(), time).expect("valid moon illumination");
        assert!(
            illum.illuminated_fraction < 0.02,
            "new-moon fraction {}",
            illum.illuminated_fraction
        );
        assert!(
            illum.phase_angle_deg > 168.0,
            "new-moon phase angle {}",
            illum.phase_angle_deg
        );
    }

    #[test]
    fn moon_illumination_near_first_quarter() {
        // First quarter of 2024-04-15 19:13 UTC: about half the disk lit. Skyfield's
        // (de421) geocentric fraction is 0.5013 (phase angle 89.85 deg). Held to
        // fraction within 0.05.
        let time = UtcInstant::from_utc(2024, 4, 15, 19, 13, 0, 0).expect("valid UTC");
        let illum = moon_illumination(&greenwich(), time).expect("valid moon illumination");
        assert!(
            (illum.illuminated_fraction - 0.50).abs() < 0.05,
            "first-quarter fraction {}",
            illum.illuminated_fraction
        );
    }

    #[test]
    fn moon_az_el_matches_reference_at_transit() {
        // Moon upper transit at Greenwich on 2024-04-23 is 23:55:59 UTC. At that
        // instant Skyfield (de421, apparent topocentric altaz) gives az 180.000
        // deg, alt 23.120 deg, range 397206 km. The low-precision analytic series
        // is held to 0.3 deg in az/el and 1000 km in range; the band check also
        // confirms the parallax-corrected station subtraction ran.
        let time = UtcInstant::from_utc(2024, 4, 23, 23, 55, 59, 0).expect("valid UTC");
        let look = moon_az_el(&greenwich(), time).expect("valid moon geometry");
        assert!(
            (look.azimuth_deg - 180.0).abs() < 0.3,
            "moon azimuth {}",
            look.azimuth_deg
        );
        assert!(
            (look.elevation_deg - 23.120).abs() < 0.3,
            "moon elevation {}",
            look.elevation_deg
        );
        assert!(
            (look.range_km - 397_206.0).abs() < 1000.0,
            "moon range {}",
            look.range_km
        );
    }

    #[test]
    fn spk_light_time_converges_for_outer_planet() {
        let kernel = observe_fixture_spk();
        let ts = UtcInstant::from_utc(2024, 1, 1, 0, 0, 0, 0)
            .expect("valid UTC")
            .try_time_scales()
            .unwrap();
        let (earth, _) = kernel
            .barycentric_au(NAIF_EARTH, ts.jd_whole, ts.tdb_fraction)
            .unwrap();
        let target = FullTarget::Spk {
            kernel: &kernel,
            naif_id: 5,
        };
        let (offset, delay) = solve_light_time(target, &ts, earth).expect("light time");
        assert_eq!(delay.to_bits(), (norm3(offset) / C_AU_DAY).to_bits());
    }

    #[test]
    fn degenerate_zero_range_returns_typed_error() {
        let kernel = observe_fixture_spk();
        let ts = UtcInstant::from_utc(2024, 1, 1, 0, 0, 0, 0)
            .expect("valid UTC")
            .try_time_scales()
            .unwrap();
        let (earth, _) = kernel
            .barycentric_au(NAIF_EARTH, ts.jd_whole, ts.tdb_fraction)
            .unwrap();
        let target = FullTarget::Spk {
            kernel: &kernel,
            naif_id: NAIF_EARTH,
        };
        assert!(matches!(
            solve_light_time(target, &ts, earth),
            Err(ObserveError::DegenerateGeometry)
        ));
        assert!(matches!(
            spherical_observation([0.0, -0.0, 0.0]),
            Err(ObserveError::DegenerateGeometry)
        ));
    }

    #[test]
    fn spherical_observation_accepts_poles_and_zenith() {
        for (vector, expected_lat) in [([0.0, -0.0, 1.0], PI / 2.0), ([-0.0, 0.0, -2.0], -PI / 2.0)]
        {
            let (lon, lat, dist) = spherical_observation(vector).unwrap();
            assert_eq!(lon.to_bits(), 0.0_f64.to_bits());
            assert_eq!(lat.to_bits(), expected_lat.to_bits());
            assert_eq!(dist.to_bits(), vector[2].abs().to_bits());
        }
    }

    #[test]
    fn reduced_sun_moon_observations_match_ephemeris_entry_points_bit_for_bit() {
        fn assert_equatorial_bits(lhs: Equatorial, rhs: Equatorial) {
            assert_eq!(
                lhs.right_ascension_deg.to_bits(),
                rhs.right_ascension_deg.to_bits()
            );
            assert_eq!(
                lhs.right_ascension_hours.to_bits(),
                rhs.right_ascension_hours.to_bits()
            );
            assert_eq!(lhs.declination_deg.to_bits(), rhs.declination_deg.to_bits());
            assert_eq!(lhs.distance_km.to_bits(), rhs.distance_km.to_bits());
        }

        let station = greenwich();
        let epochs = [
            (1990, 2, 1, 6, 30, 0),
            (2000, 1, 1, 12, 0, 0),
            (2024, 4, 8, 18, 17, 0),
            (2026, 11, 23, 0, 0, 0),
            (2050, 6, 30, 12, 0, 0),
        ];
        let option_sets = [
            ObserveOptions::default(),
            ObserveOptions {
                refraction: Some(Refraction {
                    pressure_mbar: 1013.25,
                    temperature_c: 15.0,
                }),
                ..ObserveOptions::default()
            },
        ];

        for (year, month, day, hour, minute, second) in epochs {
            let mut ts =
                TimeScales::from_utc(year, month, day, hour, minute, second as f64).expect("UTC");
            ts.ut1_degraded = None;
            for options in option_sets {
                for (target, body) in [
                    (Target::Sun, ReducedBody::Sun),
                    (Target::Moon, ReducedBody::Moon),
                ] {
                    let obs = observe_with_time_scales(&station, &ts, target, options)
                        .expect("reduced observation");

                    // Direct reference calling the three public ephemeris entry points.
                    let eci = sun_moon_eci_at(&ts).expect("eci");
                    let gcrs = sun_moon_gcrs_at(&ts).expect("gcrs");
                    let ecef = sun_moon_ecef(&ts).expect("ecef");
                    let (mean_m, gcrs_m, ecef_m) = match body {
                        ReducedBody::Sun => (eci.sun, gcrs.sun, ecef.sun),
                        ReducedBody::Moon => (eci.moon, gcrs.moon, ecef.moon),
                    };
                    let ref_astrometric =
                        equatorial_from_vector(scale_m_to_km(gcrs_m)).expect("astrometric");
                    let nutation = nutation_matrix(&ts).expect("nutation");
                    let true_km = scale_m_to_km(mat3_vec3_mul_unchecked(&nutation, &mean_m));
                    let u_tod = unit_checked(true_km).expect("u_tod");
                    let ref_apparent =
                        equatorial_from_unit(u_tod, norm_checked(true_km).expect("norm"));
                    let (az, el, range) =
                        itrs_to_topocentric(scale_m_to_km(ecef_m), &station).expect("topo");
                    let ref_horizontal = Horizontal {
                        azimuth_deg: az,
                        elevation_deg: apply_refraction(el, options.refraction).expect("refract"),
                        range_km: range,
                    };
                    let (ref_ha_deg, ref_ha_hours) =
                        hour_angle(&station, &ts, ref_apparent).expect("hour angle");
                    let ref_ecliptic =
                        ecliptic_from_true_equatorial(&ts, u_tod, ref_apparent.distance_km)
                            .expect("ecliptic");

                    assert_equatorial_bits(obs.astrometric, ref_astrometric);
                    assert_equatorial_bits(obs.apparent_icrs, ref_astrometric);
                    assert_equatorial_bits(obs.apparent, ref_apparent);
                    assert_eq!(
                        obs.horizontal.azimuth_deg.to_bits(),
                        ref_horizontal.azimuth_deg.to_bits()
                    );
                    assert_eq!(
                        obs.horizontal.elevation_deg.to_bits(),
                        ref_horizontal.elevation_deg.to_bits()
                    );
                    assert_eq!(
                        obs.horizontal.range_km.to_bits(),
                        ref_horizontal.range_km.to_bits()
                    );
                    assert_eq!(obs.hour_angle_deg.to_bits(), ref_ha_deg.to_bits());
                    assert_eq!(obs.hour_angle_hours.to_bits(), ref_ha_hours.to_bits());
                    assert_eq!(
                        obs.ecliptic.longitude_deg.to_bits(),
                        ref_ecliptic.longitude_deg.to_bits()
                    );
                    assert_eq!(
                        obs.ecliptic.latitude_deg.to_bits(),
                        ref_ecliptic.latitude_deg.to_bits()
                    );
                    assert_eq!(
                        obs.ecliptic.distance_km.to_bits(),
                        ref_ecliptic.distance_km.to_bits()
                    );
                    assert!(obs.reduced);
                }
            }
        }
    }

    #[test]
    fn hour_angle_boundary_conventions_match_documented_ranges() {
        let kernel = observe_fixture_spk();
        let ts = TimeScales::from_utc(2024, 1, 1, 0, 0, 0.0).expect("valid UTC");
        let station = GeodeticStationKm {
            latitude_deg: 51.4769,
            longitude_deg: 0.0,
            altitude_km: 0.046,
        };
        let itrs = gcrs_to_itrs_matrix(&ts).expect("ITRS matrix");
        let site_itrs = geodetic_to_itrs_au_from_km(
            station.latitude_deg,
            station.longitude_deg,
            station.altitude_km,
        );
        let site_gcrs = mat3_vec3_mul_unchecked(&inline_tr(&itrs), &site_itrs);
        let (earth, _) = kernel
            .barycentric_au(NAIF_EARTH, ts.jd_whole, ts.tdb_fraction)
            .expect("Earth state");
        let observer = add3(earth, site_gcrs);
        let no_corr = ObserveOptions {
            deflection: false,
            aberration: false,
            ..ObserveOptions::default()
        };

        // Construct a distant barycentric target on the anti-meridian in ITRS
        // (sub-longitude = pi) and one ULP past pi (sub-longitude = pi + 2^-51).
        // Skyfield 1.54's `hadec` returns -180 deg / -12 h at exact pi and
        // +180 deg / +12 h at pi + 2^-51 because (-2^-51) % tau rounds to tau.
        let scale_au = 1.0e20;
        let base_gcrs = scale3(itrs[0], -scale_au);
        let base_itrs = mat3_vec3_mul_unchecked(&itrs, &base_gcrs);
        let aligned_gcrs = sub3(base_gcrs, scale3(itrs[1], base_itrs[1]));

        let at_pi_km = add3(aligned_gcrs, scale3(itrs[1], 1.0e-20 * scale_au)).map(|x| x * AU_KM);
        let at_pi_itrs =
            mat3_vec3_mul_unchecked(&itrs, &sub3(at_pi_km.map(|x| x / AU_KM), observer));
        assert_eq!(
            spherical_observation(at_pi_itrs).unwrap().0.to_bits(),
            PI.to_bits()
        );
        let obs_at_pi = observe_with_time_scales(
            &station,
            &ts,
            Target::BarycentricState {
                kernel: &kernel,
                position_km: at_pi_km,
                velocity_km_s: [0.0; 3],
            },
            no_corr,
        )
        .expect("full-chain observation at lower culmination");
        assert_eq!(obs_at_pi.hour_angle_deg.to_bits(), (-180.0_f64).to_bits());
        assert_eq!(obs_at_pi.hour_angle_hours.to_bits(), (-12.0_f64).to_bits());

        let ulp_past_pi = f64::from_bits(PI.to_bits() + 1) - PI;
        let past_pi_km =
            sub3(aligned_gcrs, scale3(itrs[1], ulp_past_pi * scale_au)).map(|x| x * AU_KM);
        let past_pi_itrs =
            mat3_vec3_mul_unchecked(&itrs, &sub3(past_pi_km.map(|x| x / AU_KM), observer));
        assert_eq!(
            spherical_observation(past_pi_itrs).unwrap().0.to_bits(),
            PI.to_bits() + 1
        );
        let obs_past_pi = observe_with_time_scales(
            &station,
            &ts,
            Target::BarycentricState {
                kernel: &kernel,
                position_km: past_pi_km,
                velocity_km_s: [0.0; 3],
            },
            no_corr,
        )
        .expect("full-chain observation one ULP past lower culmination");
        assert_eq!(obs_past_pi.hour_angle_deg.to_bits(), 180.0_f64.to_bits());
        assert_eq!(obs_past_pi.hour_angle_hours.to_bits(), 12.0_f64.to_bits());

        // Reduced Sun/Moon observations keep (-180, 180] / (-12, 12], mapping
        // -180 deg to +180 deg (+12 h) at lower culmination.
        assert_eq!(wrap_pm180(-180.0).to_bits(), 180.0_f64.to_bits());
        assert_eq!(wrap_pm180(180.0).to_bits(), 180.0_f64.to_bits());
        let sample =
            observe_with_time_scales(&station, &ts, Target::Sun, ObserveOptions::default())
                .expect("sample reduced Sun");
        let gast_deg = greenwich_apparent_sidereal_time_radians(&ts)
            .expect("GAST")
            .to_degrees();
        let mut lower_lon = wrap_pm180(180.0 - (gast_deg - sample.apparent.right_ascension_deg));
        // Nudge by at most one ULP if needed so the unreduced sum hits +-180 exactly.
        let residual =
            wrap_pm180(gast_deg + lower_lon - sample.apparent.right_ascension_deg) - 180.0;
        if residual != 0.0 {
            for delta in [-1_i64, 1, -2, 2] {
                let candidate = f64::from_bits(lower_lon.to_bits().wrapping_add_signed(delta));
                if (-180.0..=180.0).contains(&candidate)
                    && wrap_pm180(gast_deg + candidate - sample.apparent.right_ascension_deg)
                        == 180.0
                {
                    lower_lon = candidate;
                    break;
                }
            }
        }
        let lower_station = GeodeticStationKm {
            longitude_deg: lower_lon,
            ..station
        };
        let reduced =
            observe_with_time_scales(&lower_station, &ts, Target::Sun, ObserveOptions::default())
                .expect("reduced Sun at lower culmination");
        assert!(reduced.reduced);
        assert_eq!(reduced.hour_angle_deg.to_bits(), 180.0_f64.to_bits());
        assert_eq!(reduced.hour_angle_hours.to_bits(), 12.0_f64.to_bits());

        let apparent_sun = crate::astro::apparent::topocentric_apparent(
            NAIF_SUN,
            &lower_station,
            &ts,
            crate::astro::almanac::EphemerisSource::Analytic,
        )
        .expect("analytic topocentric apparent at lower culmination");
        assert_eq!(apparent_sun.hour_angle_deg.to_bits(), 180.0_f64.to_bits());
    }

    #[test]
    fn full_chain_observation_recovers_finite_deflection_nadir_and_high_altitude() {
        let kernel = observe_fixture_spk();
        let ts = TimeScales::from_utc(2024, 1, 1, 0, 0, 0.0).expect("valid UTC");
        let station = greenwich();
        let itrs = gcrs_to_itrs_matrix(&ts).expect("ITRS matrix");
        let site_itrs = geodetic_to_itrs_au_from_km(
            station.latitude_deg,
            station.longitude_deg,
            station.altitude_km,
        );
        let site_gcrs = mat3_vec3_mul_unchecked(&inline_tr(&itrs), &site_itrs);
        let up = scale3(site_gcrs, 1.0 / norm3(site_gcrs));
        // Construct a unit vector orthogonal to `up` for oblique elevations.
        let north_like = [0.0, 0.0, 1.0];
        let ortho_raw = sub3(north_like, scale3(up, dot3(north_like, up)));
        let ortho = scale3(ortho_raw, 1.0 / norm3(ortho_raw));

        // 1. Distant targets whose squared norms overflow binary64:
        //    - Above horizon (~45 deg): both solar and terrestrial deflection apply.
        //    - Inside Earth's limb (~30 deg from nadir, cos_zenith = -sqrt(3)/2):
        //      nadir < 0.8 so terrestrial deflection must not apply.
        // Comparing 1e200 km against 1e120 km (where unscaled norm3 stays finite
        // and the ~1 AU observer offset is already below machine epsilon) pins
        // both the solar deflection and the nadir-threshold decision.
        let above_dir = add3(
            scale3(up, core::f64::consts::FRAC_1_SQRT_2),
            scale3(ortho, core::f64::consts::FRAC_1_SQRT_2),
        );
        let below_nadir_dir = add3(scale3(up, -0.866_025_403_784_438_6), scale3(ortho, 0.5));
        for dir in [[1.0, 0.0, 0.0], above_dir, below_nadir_dir] {
            let reference = observe_with_time_scales(
                &station,
                &ts,
                Target::BarycentricState {
                    kernel: &kernel,
                    position_km: scale3(dir, 1.0e120),
                    velocity_km_s: [0.0; 3],
                },
                ObserveOptions::default(),
            )
            .expect("1e120 km reference observation");
            let distant = observe_with_time_scales(
                &station,
                &ts,
                Target::BarycentricState {
                    kernel: &kernel,
                    position_km: scale3(dir, 1.0e200),
                    velocity_km_s: [0.0; 3],
                },
                ObserveOptions::default(),
            )
            .expect("1e200 km observation with default deflection");
            let no_deflection = observe_with_time_scales(
                &station,
                &ts,
                Target::BarycentricState {
                    kernel: &kernel,
                    position_km: scale3(dir, 1.0e200),
                    velocity_km_s: [0.0; 3],
                },
                ObserveOptions {
                    deflection: false,
                    ..ObserveOptions::default()
                },
            )
            .expect("1e200 km observation without deflection");

            assert!((distant.astrometric.distance_km - 1.0e200).abs() / 1.0e200 < 1.0e-12);
            assert!(
                (distant.apparent_icrs.right_ascension_deg
                    - reference.apparent_icrs.right_ascension_deg)
                    .abs()
                    < 1.0e-12
            );
            assert!(
                (distant.apparent_icrs.declination_deg - reference.apparent_icrs.declination_deg)
                    .abs()
                    < 1.0e-12
            );
            assert!(
                (distant.horizontal.azimuth_deg - reference.horizontal.azimuth_deg).abs() < 1.0e-12
            );
            assert!(
                (distant.horizontal.elevation_deg - reference.horizontal.elevation_deg).abs()
                    < 1.0e-12
            );
            assert!((distant.hour_angle_deg - reference.hour_angle_deg).abs() < 1.0e-12);
            // Confirm deflection actually shifted the direction relative to deflection=false.
            let delta_ra = (distant.apparent_icrs.right_ascension_deg
                - no_deflection.apparent_icrs.right_ascension_deg)
                .abs();
            let delta_dec = (distant.apparent_icrs.declination_deg
                - no_deflection.apparent_icrs.declination_deg)
                .abs();
            assert!(libm::hypot(delta_ra, delta_dec) > 1.0e-8);
        }

        // Verify that Earth deflection at `below_nadir_dir` would be easily
        // detectable (> 1e-7 deg) if a collapsed `cos_zenith = 0` wrongly
        // triggered it; agreement with `1e120` km to `< 1e-12` deg proves the
        // nadir threshold was evaluated from the true cosine.
        let spurious_earth_shift = deflection(
            scale3(below_nadir_dir, 1.0e200 / AU_KM),
            site_gcrs,
            EARTH_RECIPROCAL_MASS,
        );
        let spurious_angle_deg =
            (norm3_or_hypot(spurious_earth_shift) / (1.0e200 / AU_KM)).to_degrees();
        assert!(spurious_angle_deg > 1.0e-7, "shift {spurious_angle_deg}");

        // 2. Deflection scale invariance when both position and observer norms
        //    and the c^2 * e * AU_M denominator overflow binary64.
        let scale = libm::ldexp(1.0, 980);
        let unit_def = deflection([2.0, 0.0, 0.0], [0.0, 2.0, 0.0], 1.0);
        let huge_def = deflection([2.0 * scale, 0.0, 0.0], [0.0, 2.0 * scale, 0.0], 1.0);
        for i in 0..3 {
            assert!(huge_def[i].is_finite());
            if unit_def[i] == 0.0 {
                assert_eq!(huge_def[i], 0.0);
            } else {
                assert!(
                    (huge_def[i] - unit_def[i]).abs() <= 4.0 * f64::EPSILON * unit_def[i].abs(),
                    "axis {i}: {} vs {}",
                    huge_def[i],
                    unit_def[i]
                );
            }
        }

        // 3. High-altitude station whose altitude_km * 1000 overflows binary64.
        let high_station = GeodeticStationKm {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_km: 1.0e306,
        };
        let high_no_corr = observe_with_time_scales(
            &high_station,
            &ts,
            Target::BarycentricState {
                kernel: &kernel,
                position_km: [0.0; 3],
                velocity_km_s: [0.0; 3],
            },
            ObserveOptions {
                deflection: false,
                aberration: false,
                ..ObserveOptions::default()
            },
        )
        .expect("high-altitude station observation without deflection/aberration");
        assert!((high_no_corr.horizontal.range_km - 1.0e306).abs() / 1.0e306 < 1.0e-12);
        assert!((high_no_corr.horizontal.elevation_deg + 90.0).abs() < 1.0e-12);

        // High-altitude station with deflection enabled and an oblique target
        // placed away from the Sun so the deflector light-time delay clamps to
        // zero while both solar and terrestrial deflection stay non-collinear.
        let high_site_gcrs = mat3_vec3_mul_unchecked(
            &inline_tr(&itrs),
            &geodetic_to_itrs_au_from_km(
                high_station.latitude_deg,
                high_station.longitude_deg,
                high_station.altitude_km,
            ),
        );
        let high_up = scale3(high_site_gcrs, 1.0 / norm3_or_hypot(high_site_gcrs));
        let high_ortho_raw = sub3(north_like, scale3(high_up, dot3(north_like, high_up)));
        let high_ortho = scale3(high_ortho_raw, 1.0 / norm3(high_ortho_raw));
        let high_target_km = add3(scale3(high_up, 1.5e306), scale3(high_ortho, 0.5e306));
        let high_with_def = observe_with_time_scales(
            &high_station,
            &ts,
            Target::BarycentricState {
                kernel: &kernel,
                position_km: high_target_km,
                velocity_km_s: [0.0; 3],
            },
            ObserveOptions {
                deflection: true,
                aberration: false,
                ..ObserveOptions::default()
            },
        )
        .expect("high-altitude station observation with deflection");
        let expected_range_km = libm::hypot(0.5e306, 0.5e306);
        assert!(high_with_def.horizontal.range_km.is_finite());
        assert!(
            (high_with_def.horizontal.range_km - expected_range_km).abs() / expected_range_km
                < 1.0e-12
        );
        assert!((high_with_def.horizontal.elevation_deg - 45.0).abs() < 1.0e-12);
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn erfa_ld_and_ldsun_match_erfa_2_0_1_bits() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/bodies/erfa_ld_deflection.json"
        ))
        .expect("valid ERFA ld fixture JSON");

        let parse_bits = |v: &serde_json::Value| -> f64 {
            f64::from_bits(
                u64::from_str_radix(v.as_str().expect("hex string"), 16).expect("valid hex"),
            )
        };
        let parse_vec3 = |arr: &serde_json::Value| -> [f64; 3] {
            let items = arr.as_array().expect("vec3 array");
            [
                parse_bits(&items[0]),
                parse_bits(&items[1]),
                parse_bits(&items[2]),
            ]
        };

        let ldsun_cases = fixture["ldsun"].as_array().expect("ldsun cases");
        assert!(!ldsun_cases.is_empty());
        for case in ldsun_cases {
            let label = case["label"].as_str().unwrap_or("");
            let p = parse_vec3(&case["p"]);
            let e = parse_vec3(&case["e"]);
            let em = parse_bits(&case["em"]);
            let expected = parse_vec3(&case["p1"]);
            let dlim = erfa_ldsun_dlim(em);
            let got = erfa_ld(1.0, p, p, e, em, dlim);
            for i in 0..3 {
                assert_eq!(
                    got[i].to_bits(),
                    expected[i].to_bits(),
                    "eraLdsun mismatch on {label} axis {i}: got {:016x} expected {:016x}",
                    got[i].to_bits(),
                    expected[i].to_bits()
                );
            }
        }

        let ld_cases = fixture["ld"].as_array().expect("ld cases");
        assert!(!ld_cases.is_empty());
        for case in ld_cases {
            let label = case["label"].as_str().unwrap_or("");
            let bm = parse_bits(&case["bm"]);
            let p = parse_vec3(&case["p"]);
            let q = parse_vec3(&case["q"]);
            let e = parse_vec3(&case["e"]);
            let em = parse_bits(&case["em"]);
            let dlim = parse_bits(&case["dlim"]);
            let expected = parse_vec3(&case["p1"]);
            let got = erfa_ld(bm, p, q, e, em, dlim);
            for i in 0..3 {
                assert_eq!(
                    got[i].to_bits(),
                    expected[i].to_bits(),
                    "eraLd mismatch on {label} axis {i}: got {:016x} expected {:016x}",
                    got[i].to_bits(),
                    expected[i].to_bits()
                );
            }
        }
    }

    #[test]
    fn solar_deflection_inside_limb_is_bounded_continuous_and_matches_erfa_bits() {
        let observer = [1.0, 0.0, 0.0];
        let dlim = erfa_ldsun_dlim(1.0);
        let arcsec_to_rad = PI / (180.0 * 3600.0);

        let angle_shift_arcsec = |orig: [f64; 3], shifted: [f64; 3]| -> f64 {
            let n1 = norm3(orig);
            let n2 = norm3(shifted);
            let u1 = orig.map(|x| x / n1);
            let u2 = shifted.map(|x| x / n2);
            libm::atan2(norm3(cross3(u1, u2)), dot3(u1, u2)).to_degrees() * 3600.0
        };

        // Inside the ERFA limiter cone (target 1 AU behind Sun): exact erfa_ld bits.
        for arcsec in [0.0, 0.5, 0.9224, 0.9225, 1.0, 2.0, 10.0, 100.0] {
            let theta = arcsec * arcsec_to_rad;
            let pos = [-2.0 * libm::cos(theta), 2.0 * libm::sin(theta), 0.0];
            let got = apply_deflection_with_limb(pos, observer, 1.0, SOLAR_LIMB_RADIUS_AU, dlim);
            let p_len = norm3(pos);
            let q_vec = add3(pos, observer);
            let q_len = norm3(q_vec);
            let p_hat = pos.map(|x| x / p_len);
            let q_hat = q_vec.map(|x| x / q_len);
            let expected = erfa_ld(1.0, p_hat, q_hat, observer, 1.0, dlim).map(|x| x * p_len);
            for i in 0..3 {
                assert_eq!(
                    got[i].to_bits(),
                    expected[i].to_bits(),
                    "inside-cone mismatch at {arcsec}\" axis {i}"
                );
            }
            let shift = angle_shift_arcsec(pos, got);
            assert!(
                shift < 6.0,
                "deflection at {arcsec}\" exceeded 6\": {shift}\""
            );
        }

        // Continuity across Skyfield's old 0.9224" cliff: no jump to zero.
        let at_9224 = {
            let t = 0.9224 * arcsec_to_rad;
            let pos = [-2.0 * libm::cos(t), 2.0 * libm::sin(t), 0.0];
            angle_shift_arcsec(
                pos,
                apply_deflection_with_limb(pos, observer, 1.0, SOLAR_LIMB_RADIUS_AU, dlim),
            )
        };
        let at_9225 = {
            let t = 0.9225 * arcsec_to_rad;
            let pos = [-2.0 * libm::cos(t), 2.0 * libm::sin(t), 0.0];
            angle_shift_arcsec(
                pos,
                apply_deflection_with_limb(pos, observer, 1.0, SOLAR_LIMB_RADIUS_AU, dlim),
            )
        };
        assert!(at_9224 > 0.03 && at_9225 > 0.03);
        assert!(
            (at_9225 - at_9224).abs() < 1.0e-4,
            "discontinuity across 0.9224\": {at_9224} vs {at_9225}"
        );

        // Zero deflection at exact centre.
        let center_pos = [-2.0, 0.0, 0.0];
        let center_got =
            apply_deflection_with_limb(center_pos, observer, 1.0, SOLAR_LIMB_RADIUS_AU, dlim);
        assert_eq!(angle_shift_arcsec(center_pos, center_got), 0.0);

        // Outside the solar limb: exact Skyfield bits untouched.
        for arcsec in [965.0, 1200.0, 3600.0, 180_000.0] {
            let theta = arcsec * arcsec_to_rad;
            let pos = [-2.0 * libm::cos(theta), 2.0 * libm::sin(theta), 0.0];
            let got = apply_deflection_with_limb(pos, observer, 1.0, SOLAR_LIMB_RADIUS_AU, dlim);
            let skyfield = add3(pos, deflection(pos, observer, 1.0));
            for i in 0..3 {
                assert_eq!(
                    got[i].to_bits(),
                    skyfield[i].to_bits(),
                    "outside-limb Skyfield bit drift at {arcsec}\" axis {i}"
                );
            }
        }

        // Self-deflection (target at deflecting body's centre): zero deflection.
        let self_pos = [-1.0 + 1.0e-14, 1.0e-14, 0.0];
        let self_got =
            apply_deflection_with_limb(self_pos, observer, 1.0, SOLAR_LIMB_RADIUS_AU, dlim);
        for i in 0..3 {
            assert_eq!(self_got[i].to_bits(), self_pos[i].to_bits());
        }
    }
}
