use std::cell::RefCell;

use super::discrete::{add_aberration, length, tdb_fraction, EclipticObserver, LIGHT_SPEED_AU_DAY};
use crate::astro::almanac::{
    angular_separation_rad, apparent_km, body_ecliptic, event_finder, instant_at_offset_seconds,
    latch_scalar, latched_or_finder, norm_checked, offset_instant, validate_scan_controls,
    AlmanacError, EclipseEvent, EclipseKind, EphemerisSource, MoonPhaseKind, NAIF_MOON, NAIF_SUN,
    PHASE_STEP_MAX_SECONDS,
};
use crate::astro::constants::{
    astro::{AU_KM, MOON_RADIUS_KM, SOLAR_RADIUS_KM},
    earth::MEAN_EARTH_RADIUS_KM,
    time::{SECONDS_PER_DAY, SECONDS_PER_HOUR},
};
use crate::astro::events::discrete::find_maxima;
use crate::astro::events::{EventFinderError, ExtremumKind};
use crate::astro::math::vec3::{dot3, norm3, scale3, sub3, unit3};
use crate::astro::passes::{EventTime, UtcInstant};
use crate::astro::spk::{Spk, SpkError};

const ECLIPSE_PAD_SECONDS: f64 = 6.0 * SECONDS_PER_HOUR;
const ECLIPSE_EXTREMUM_STEP_SECONDS: f64 = 120.0;
const SOLAR_NODE_LIMIT_DEG: f64 = 1.58;
const LUNAR_NODE_LIMIT_DEG: f64 = 1.05;
const LUNAR_SHADOW_ENLARGEMENT: f64 = 1.02;
const GRAZING_MAGNITUDE_BAND: f64 = 0.01;
const GRAZING_GAMMA_BAND: f64 = 0.01;
// The radii `eclipselib.lunar_eclipses` uses, and Skyfield 1.54's `ERAD`.
const SKYFIELD_SOLAR_RADIUS_KM: f64 = 696_340.0;
const SKYFIELD_MOON_RADIUS_KM: f64 = 1737.1;
const SKYFIELD_EARTH_RADIUS_M: f64 = 6_378_136.6;

/// Find lunar and solar eclipses whose maximum lies in the UTC window.
///
/// With an SPK source the lunar eclipses are those of Skyfield 1.54's
/// `eclipselib.lunar_eclipses`, with `step_seconds` and
/// `time_tolerance_seconds` as its search step and tolerance: the maxima of
/// the angle between the Moon and the aberrated Sun seen from the
/// geocentre, sampled from one step before the window to one step after it,
/// classified against an umbra and penumbra whose Earth parallax is
/// enlarged by 1.01. Where the kernel does not cover the sample one step
/// beyond an end, which Skyfield refuses, that sample is left out and a
/// maximum between that end and the second sample in from it is found by
/// golden-section search. Where the segment Skyfield reads for a body
/// pair, the last the kernel holds, cannot give a date, because it is of
/// another type or frame or jplephem refuses the date, the segment
/// [`Spk::spk_state`] selects is read instead, or the state is composed as
/// [`Spk::spk_state_in_frame`] composes it. Skyfield has no solar eclipse
/// search; solar eclipses, and every eclipse from the analytic source, come
/// from this crate's search around new and full moons.
pub fn lunar_solar_eclipses(
    source: EphemerisSource<'_>,
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<EclipseEvent>, AlmanacError> {
    validate_scan_controls(step_seconds, time_tolerance_seconds, PHASE_STEP_MAX_SECONDS)?;

    super::validate_window_datetimes(start, end)?;
    let mut events = Vec::new();
    if let EphemerisSource::Spk(spk) = source {
        for eclipse in
            reference_lunar_eclipses(spk, start, end, step_seconds, time_tolerance_seconds)?
        {
            events.push(eclipse.event(spk, start, end)?);
        }
    }
    let padded_start = offset_instant(start, -ECLIPSE_PAD_SECONDS);
    let padded_end = offset_instant(end, ECLIPSE_PAD_SECONDS);
    let phases = super::phases::angular_phase_crossings(
        source,
        padded_start,
        padded_end,
        step_seconds,
        time_tolerance_seconds,
    )?;

    for phase in phases {
        match phase.kind {
            MoonPhaseKind::New => {
                let beta = body_ecliptic(source, NAIF_MOON, phase.time)?.latitude_deg;
                if beta.abs() >= SOLAR_NODE_LIMIT_DEG {
                    continue;
                }
                if let Some(time_maximum) = find_minimum_time(
                    phase.time,
                    (padded_start, padded_end),
                    time_tolerance_seconds,
                    |time| Ok(solar_geometry(source, time)?.gamma),
                )? {
                    if time_maximum < start || time_maximum > end {
                        continue;
                    }
                    if let Some(event) = classify_solar(source, time_maximum)? {
                        events.push(event);
                    }
                }
            }
            MoonPhaseKind::Full if matches!(source, EphemerisSource::Analytic) => {
                let beta = body_ecliptic(source, NAIF_MOON, phase.time)?.latitude_deg;
                if beta.abs() >= LUNAR_NODE_LIMIT_DEG {
                    continue;
                }
                if let Some(time_maximum) = find_minimum_time(
                    phase.time,
                    (padded_start, padded_end),
                    time_tolerance_seconds,
                    |time| lunar_sigma(source, time),
                )? {
                    if time_maximum < start || time_maximum > end {
                        continue;
                    }
                    if let Some(event) = classify_lunar(source, time_maximum)? {
                        events.push(event);
                    }
                }
            }
            MoonPhaseKind::Full | MoonPhaseKind::FirstQuarter | MoonPhaseKind::LastQuarter => {}
        }
    }
    events.sort_by_key(|event| event.time_maximum);
    Ok(events)
}

/// One lunar eclipse of Skyfield 1.54's `eclipselib.lunar_eclipses`, with
/// the angles in radians.
#[derive(Debug, Clone, Copy)]
pub(super) struct LunarEclipse {
    /// TT Julian date of the maximum.
    pub(super) tt: f64,
    /// `0` penumbral, `1` partial, `2` total.
    pub(super) code: u8,
    pub(super) umbral_magnitude: f64,
    pub(super) penumbral_magnitude: f64,
    closest_approach: f64,
    moon_radius: f64,
    umbra_radius: f64,
    penumbra_radius: f64,
}

impl LunarEclipse {
    fn event(
        self,
        spk: &Spk,
        start: UtcInstant,
        end: UtcInstant,
    ) -> Result<EclipseEvent, AlmanacError> {
        let (kind, magnitude) = match self.code {
            2 => (EclipseKind::LunarTotal, self.umbral_magnitude),
            1 => (EclipseKind::LunarPartial, self.umbral_magnitude),
            _ => (EclipseKind::LunarPenumbral, self.penumbral_magnitude),
        };
        let boundary = [
            (self.closest_approach + self.moon_radius - self.umbra_radius).abs(),
            (self.closest_approach - self.moon_radius - self.umbra_radius).abs(),
            (self.closest_approach - self.moon_radius - self.penumbra_radius).abs(),
        ]
        .into_iter()
        .fold(f64::INFINITY, f64::min)
            / (2.0 * self.moon_radius);
        Ok(EclipseEvent {
            time_maximum: EventTime::new(self.tt).utc().clamp(start, end),
            kind,
            magnitude,
            moon_latitude_deg: EclipticObserver::new(spk, self.tt, false)?
                .latitude_deg(NAIF_MOON)?,
            gamma: 0.0,
            uncertain: boundary < GRAZING_MAGNITUDE_BAND,
        })
    }
}

/// The maxima `find_maxima` returns to Skyfield 1.54's
/// `eclipselib.lunar_eclipses` in the window, with `step_seconds` as the
/// function's `step_days` and `time_tolerance_seconds` as the tolerance, as
/// `(tt, angle)` pairs.
///
/// A sample one step beyond the window that the kernel does not cover,
/// where Skyfield raises, is left out as [`find_maxima`] describes.
pub(super) fn lunar_eclipse_maxima(
    spk: &Spk,
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<(f64, f64)>, AlmanacError> {
    let (start_tt, end_tt) = (start.event_tt(), end.event_tt());
    if (end_tt - start_tt) / (step_seconds / SECONDS_PER_DAY) >= 1_000_000.0 {
        return Err(AlmanacError::Finder(EventFinderError::InvalidInput {
            field: "step_seconds",
            reason: "too many samples",
        }));
    }
    find_maxima(
        start_tt,
        end_tt,
        step_seconds / SECONDS_PER_DAY,
        time_tolerance_seconds / SECONDS_PER_DAY,
        4,
        |tt| match SegmentPositions::at(spk, tt) {
            Ok(_) => Ok(true),
            Err(AlmanacError::Spk(
                SpkError::OutOfCoverage { .. } | SpkError::CoverageGap { .. },
            )) => Ok(false),
            Err(error) => Err(error),
        },
        |tt| {
            let angle = sun_moon_angle(spk, tt)?;
            if angle.is_finite() {
                Ok(angle)
            } else {
                Err(AlmanacError::InvalidInput {
                    field: "predicate",
                    reason: "not finite",
                })
            }
        },
    )
}

/// Skyfield 1.54's `eclipselib.lunar_eclipses` in the window.
pub(super) fn reference_lunar_eclipses(
    spk: &Spk,
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<LunarEclipse>, AlmanacError> {
    let earth_radius_km = SKYFIELD_EARTH_RADIUS_M / 1e3;
    let mut eclipses = Vec::new();
    for (tt, _) in lunar_eclipse_maxima(spk, start, end, step_seconds, time_tolerance_seconds)? {
        let state = SegmentPositions::at(spk, tt)?;
        let earth_to_sun: [f64; 3] =
            std::array::from_fn(|i| state.sun[i] - state.earth_barycenter[i] - state.earth[i]);
        let moon_to_earth: [f64; 3] = std::array::from_fn(|i| state.earth[i] - state.moon[i]);
        let pi_m = earth_radius_km / length(moon_to_earth);
        let pi_s = earth_radius_km / length(earth_to_sun);
        let s_s = SKYFIELD_SOLAR_RADIUS_KM / length(earth_to_sun);
        let closest_approach = angle_between(earth_to_sun, moon_to_earth);
        let moon_radius = libm::asin(SKYFIELD_MOON_RADIUS_KM / length(moon_to_earth));
        let pi_1 = 1.01 * pi_m;
        let penumbra_radius = pi_1 + pi_s + s_s;
        let umbra_radius = pi_1 + pi_s - s_s;
        let penumbral = closest_approach < penumbra_radius + moon_radius;
        if !penumbral {
            continue;
        }
        let twice_radius = 2.0 * moon_radius;
        let partial = closest_approach < umbra_radius + moon_radius;
        let total = closest_approach < umbra_radius - moon_radius;
        eclipses.push(LunarEclipse {
            tt,
            code: u8::from(partial) + u8::from(total),
            umbral_magnitude: (umbra_radius + moon_radius - closest_approach) / twice_radius,
            penumbral_magnitude: (penumbra_radius + moon_radius - closest_approach) / twice_radius,
            closest_approach,
            moon_radius,
            umbra_radius,
            penumbra_radius,
        });
    }
    Ok(eclipses)
}

/// The four DE segment positions `lunar_eclipses` reads, in kilometres, and
/// the Earth-Moon barycentre's velocity in kilometres per day.
struct SegmentPositions {
    sun: [f64; 3],
    earth_barycenter: [f64; 3],
    earth_barycenter_velocity: [f64; 3],
    earth: [f64; 3],
    moon: [f64; 3],
}

impl SegmentPositions {
    fn at(spk: &Spk, tt: f64) -> Result<Self, AlmanacError> {
        let time = EventTime::new(tt);
        let fraction = tdb_fraction(time);
        let segment = |center, target| {
            spk.segment_state_km(center, target, time.whole, fraction)
                .map_err(AlmanacError::Spk)
        };
        let (earth_barycenter, earth_barycenter_velocity) = segment(0, 3)?;
        Ok(Self {
            earth_barycenter,
            earth_barycenter_velocity,
            earth: segment(3, 399)?.0,
            moon: segment(3, 301)?.0,
            sun: segment(0, 10)?.0,
        })
    }
}

/// The function `lunar_eclipses` maximizes: the angle between the Moon and
/// the Sun seen from the geocentre, the Sun aberrated by the Earth-Moon
/// barycentre's velocity and both without light time.
fn sun_moon_angle(spk: &Spk, tt: f64) -> Result<f64, AlmanacError> {
    let state = SegmentPositions::at(spk, tt)?;
    let mut earth_to_sun: [f64; 3] = std::array::from_fn(|i| {
        (state.sun[i] - state.earth_barycenter[i] - state.earth[i]) / AU_KM
    });
    let earth_to_moon: [f64; 3] = std::array::from_fn(|i| state.moon[i] - state.earth[i]);
    let velocity = state.earth_barycenter_velocity.map(|v| v / AU_KM);
    let light_time = length(earth_to_sun) / LIGHT_SPEED_AU_DAY;
    add_aberration(&mut earth_to_sun, velocity, light_time);
    Ok(angle_between(earth_to_sun, earth_to_moon))
}

/// Skyfield 1.54's `angle_between`, Kahan's
/// `2 atan2(|u |v| - v |u||, |u |v| + v |u||)`.
fn angle_between(u: [f64; 3], v: [f64; 3]) -> f64 {
    let (u_length, v_length) = (length(u), length(v));
    let a = u.map(|x| x * v_length);
    let b = v.map(|x| x * u_length);
    2.0 * libm::atan2(
        length(std::array::from_fn(|i| a[i] - b[i])),
        length(std::array::from_fn(|i| a[i] + b[i])),
    )
}

fn find_minimum_time<F>(
    center: UtcInstant,
    bounds: (UtcInstant, UtcInstant),
    time_tolerance_seconds: f64,
    scalar_fn: F,
) -> Result<Option<UtcInstant>, AlmanacError>
where
    F: Fn(UtcInstant) -> Result<f64, AlmanacError>,
{
    // Clamp the extremum sub-window to the range the moon-phase scan already
    // proved in-coverage. A phase within ECLIPSE_PAD_SECONDS of an SPK segment
    // edge would otherwise push a sample past the kernel coverage and raise a
    // spurious error for an eclipse whose maximum is itself in coverage.
    let window_start = offset_instant(center, -ECLIPSE_PAD_SECONDS);
    let window_end = offset_instant(center, ECLIPSE_PAD_SECONDS);
    let start = if window_start > bounds.0 {
        window_start
    } else {
        bounds.0
    };
    let end = if window_end < bounds.1 {
        window_end
    } else {
        bounds.1
    };
    let finder = event_finder(
        start,
        end,
        ECLIPSE_EXTREMUM_STEP_SECONDS,
        time_tolerance_seconds,
    )?;
    let latch = RefCell::new(None);
    let extrema = finder
        .find_extrema(|offset_seconds| {
            latch_scalar(&latch, || {
                let time = instant_at_offset_seconds(start, offset_seconds);
                scalar_fn(time)
            })
        })
        .map_err(|error| latched_or_finder(error, &latch))?;

    let minimum = extrema
        .into_iter()
        .filter(|event| event.kind == ExtremumKind::Minimum)
        .min_by(|a, b| a.value.total_cmp(&b.value));
    Ok(minimum.map(|event| instant_at_offset_seconds(start, event.time_seconds)))
}

fn lunar_sigma(source: EphemerisSource<'_>, time: UtcInstant) -> Result<f64, AlmanacError> {
    let moon = apparent_km(source, NAIF_MOON, time)?;
    let sun = apparent_km(source, NAIF_SUN, time)?;
    angular_separation_rad(moon, scale3(sun, -1.0))
}

fn classify_lunar(
    source: EphemerisSource<'_>,
    time_maximum: UtcInstant,
) -> Result<Option<EclipseEvent>, AlmanacError> {
    let moon = apparent_km(source, NAIF_MOON, time_maximum)?;
    let sun = apparent_km(source, NAIF_SUN, time_maximum)?;
    let moon_distance = norm_checked(moon, "moon")?;
    let sun_distance = norm_checked(sun, "sun")?;
    let sigma = angular_separation_rad(moon, scale3(sun, -1.0))?;

    let pi_m = libm::asin(MEAN_EARTH_RADIUS_KM / moon_distance);
    let pi_s = libm::asin(MEAN_EARTH_RADIUS_KM / sun_distance);
    let s_sun = libm::asin(SOLAR_RADIUS_KM / sun_distance);
    let s_moon = libm::asin(MOON_RADIUS_KM / moon_distance);
    let rho_u = LUNAR_SHADOW_ENLARGEMENT * (pi_m + pi_s - s_sun);
    let rho_p = LUNAR_SHADOW_ENLARGEMENT * (pi_m + pi_s + s_sun);

    let (kind, magnitude) = if sigma + s_moon <= rho_u {
        (
            EclipseKind::LunarTotal,
            (rho_u + s_moon - sigma) / (2.0 * s_moon),
        )
    } else if sigma - s_moon < rho_u {
        (
            EclipseKind::LunarPartial,
            (rho_u + s_moon - sigma) / (2.0 * s_moon),
        )
    } else if sigma - s_moon < rho_p {
        (
            EclipseKind::LunarPenumbral,
            (rho_p + s_moon - sigma) / (2.0 * s_moon),
        )
    } else {
        return Ok(None);
    };

    let moon_latitude_deg = body_ecliptic(source, NAIF_MOON, time_maximum)?.latitude_deg;
    let boundary = [
        (sigma + s_moon - rho_u).abs(),
        (sigma - s_moon - rho_u).abs(),
        (sigma - s_moon - rho_p).abs(),
    ]
    .into_iter()
    .fold(f64::INFINITY, f64::min)
        / (2.0 * s_moon);
    Ok(Some(EclipseEvent {
        time_maximum,
        kind,
        magnitude,
        moon_latitude_deg,
        gamma: 0.0,
        uncertain: boundary < GRAZING_MAGNITUDE_BAND,
    }))
}

#[derive(Debug, Clone, Copy)]
struct SolarGeometry {
    moon: [f64; 3],
    sun: [f64; 3],
    axis: [f64; 3],
    p: [f64; 3],
    gamma: f64,
    l1: f64,
    disk_reaches_earth: bool,
}

fn solar_geometry(
    source: EphemerisSource<'_>,
    time: UtcInstant,
) -> Result<SolarGeometry, AlmanacError> {
    let moon = apparent_km(source, NAIF_MOON, time)?;
    let sun = apparent_km(source, NAIF_SUN, time)?;
    let axis = unit3(sub3(moon, sun)).ok_or(AlmanacError::InvalidInput {
        field: "shadow_axis",
        reason: "degenerate",
    })?;
    let d = -dot3(moon, axis);
    let p = sub3(moon, scale3(axis, dot3(moon, axis)));
    let b = norm3(p);
    if !d.is_finite() || !b.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field: "shadow_axis",
            reason: "must be finite",
        });
    }
    let gamma = b / MEAN_EARTH_RADIUS_KM;
    let moon_sun_distance = norm_checked(sub3(moon, sun), "moon_sun")?;
    let tan_f1 = (SOLAR_RADIUS_KM + MOON_RADIUS_KM) / moon_sun_distance;
    let l1 = (MOON_RADIUS_KM + d * tan_f1) / MEAN_EARTH_RADIUS_KM;
    Ok(SolarGeometry {
        moon,
        sun,
        axis,
        p,
        gamma,
        l1,
        disk_reaches_earth: gamma < 1.0 + l1,
    })
}

fn classify_solar(
    source: EphemerisSource<'_>,
    time_maximum: UtcInstant,
) -> Result<Option<EclipseEvent>, AlmanacError> {
    let geometry = solar_geometry(source, time_maximum)?;
    if !geometry.disk_reaches_earth {
        return Ok(None);
    }

    let Some(surface) = greatest_eclipse_surface_point(geometry)? else {
        return Ok(None);
    };
    let disk = solar_disk_geometry(geometry.moon, geometry.sun, surface.point)?;
    let magnitude = ((disk.s_sun + disk.s_moon - disk.sep) / (2.0 * disk.s_sun)).max(0.0);
    let mut kind = if disk.sep >= disk.s_sun + disk.s_moon {
        EclipseKind::SolarPartial
    } else if disk.s_moon >= disk.s_sun && disk.sep <= disk.s_moon - disk.s_sun {
        EclipseKind::SolarTotal
    } else if disk.s_moon < disk.s_sun && disk.sep <= disk.s_sun - disk.s_moon {
        EclipseKind::SolarAnnular
    } else {
        EclipseKind::SolarPartial
    };

    let mut uncertain = (geometry.gamma - (1.0 + geometry.l1)).abs() < GRAZING_GAMMA_BAND;
    let limb_boundary = (disk.sep - (disk.s_sun + disk.s_moon))
        .abs()
        .min((disk.sep - (disk.s_sun - disk.s_moon).abs()).abs());
    if limb_boundary / (2.0 * disk.s_sun) < GRAZING_MAGNITUDE_BAND {
        uncertain = true;
    }
    if let (Some(near), Some(far)) = (surface.near, surface.far) {
        let near_disk = solar_disk_geometry(geometry.moon, geometry.sun, near)?;
        let far_disk = solar_disk_geometry(geometry.moon, geometry.sun, far)?;
        if (near_disk.s_moon - near_disk.s_sun).signum()
            != (far_disk.s_moon - far_disk.s_sun).signum()
        {
            kind = EclipseKind::SolarHybrid;
            uncertain = true;
        }
    }

    let moon_latitude_deg = body_ecliptic(source, NAIF_MOON, time_maximum)?.latitude_deg;
    Ok(Some(EclipseEvent {
        time_maximum,
        kind,
        magnitude,
        moon_latitude_deg,
        gamma: geometry.gamma,
        uncertain,
    }))
}

#[derive(Debug, Clone, Copy)]
struct SurfacePoint {
    point: [f64; 3],
    near: Option<[f64; 3]>,
    far: Option<[f64; 3]>,
}

fn greatest_eclipse_surface_point(
    geometry: SolarGeometry,
) -> Result<Option<SurfacePoint>, AlmanacError> {
    let mk = dot3(geometry.moon, geometry.axis);
    #[allow(clippy::disallowed_methods)] // constant exponent
    let discriminant =
        mk * mk - (dot3(geometry.moon, geometry.moon) - MEAN_EARTH_RADIUS_KM.powi(2));
    if geometry.gamma < 1.0 && discriminant >= 0.0 {
        let root = discriminant.sqrt();
        let t_near = -mk - root;
        let t_far = -mk + root;
        let near = [
            geometry.moon[0] + t_near * geometry.axis[0],
            geometry.moon[1] + t_near * geometry.axis[1],
            geometry.moon[2] + t_near * geometry.axis[2],
        ];
        let far = [
            geometry.moon[0] + t_far * geometry.axis[0],
            geometry.moon[1] + t_far * geometry.axis[1],
            geometry.moon[2] + t_far * geometry.axis[2],
        ];
        Ok(Some(SurfacePoint {
            point: near,
            near: Some(near),
            far: Some(far),
        }))
    } else {
        let p_norm = norm_checked(geometry.p, "shadow_axis_offset")?;
        Ok(Some(SurfacePoint {
            point: scale3(geometry.p, MEAN_EARTH_RADIUS_KM / p_norm),
            near: None,
            far: None,
        }))
    }
}

#[derive(Debug, Clone, Copy)]
struct SolarDiskGeometry {
    s_sun: f64,
    s_moon: f64,
    sep: f64,
}

fn solar_disk_geometry(
    moon: [f64; 3],
    sun: [f64; 3],
    surface: [f64; 3],
) -> Result<SolarDiskGeometry, AlmanacError> {
    let sun_topo = sub3(sun, surface);
    let moon_topo = sub3(moon, surface);
    let sun_distance = norm_checked(sun_topo, "sun_topocentric")?;
    let moon_distance = norm_checked(moon_topo, "moon_topocentric")?;
    let s_sun = libm::asin(SOLAR_RADIUS_KM / sun_distance);
    let s_moon = libm::asin(MOON_RADIUS_KM / moon_distance);
    let sep = angular_separation_rad(sun_topo, moon_topo)?;
    Ok(SolarDiskGeometry { s_sun, s_moon, sep })
}
