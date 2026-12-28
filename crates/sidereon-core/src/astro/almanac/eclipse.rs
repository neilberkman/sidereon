use std::cell::RefCell;
use std::cmp::Ordering;

use super::discrete::{add_aberration, length, tdb_fraction, EclipticObserver, LIGHT_SPEED_AU_DAY};
use crate::astro::almanac::{
    angular_separation_rad, apparent_km, apparent_km_tt, body_ecliptic, body_ecliptic_tt,
    checked_normalize_jd_split, clamp_jd_split, cmp_jd_split, event_finder, event_finder_tt,
    from_tt_split, instant_at_offset_seconds, latch_scalar, latched_or_finder, norm_checked,
    offset_instant, offset_jd_split_seconds, validate_jd_window, validate_scan_controls,
    AlmanacError, AlmanacTimeScale, EclipseEvent, EclipseEventJd, EclipseKind, EphemerisSource,
    MoonPhaseKind, NAIF_MOON, NAIF_SUN, PHASE_STEP_MAX_SECONDS,
};
use crate::astro::angles::scaled_vector_angle;
use crate::astro::constants::{
    astro::{AU_KM, MOON_RADIUS_KM, SOLAR_RADIUS_KM},
    earth::MEAN_EARTH_RADIUS_KM,
    time::{SECONDS_PER_DAY, SECONDS_PER_HOUR},
};
use crate::astro::events::discrete::find_maxima;
use crate::astro::events::{check_window_order, EventFinderError, ExtremumKind};
use crate::astro::math::ad::{ScaledF64, ScaledVec3, Vec3};
use crate::astro::math::vec3::{dot3, norm3, scale3, sub3, unit3};
use crate::astro::passes::{EventTime, UtcInstant};
use crate::astro::spk::{Spk, SpkError};
use crate::astro::time::JulianDateSplit;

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
    check_window_order(start, end).map_err(AlmanacError::Finder)?;
    if start == end {
        return Ok(Vec::new());
    }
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

/// Find lunar and solar eclipses over a split-Julian-date window in TT or TDB.
///
/// Unlike [`lunar_solar_eclipses`], this entry point does not convert endpoints
/// through civil UTC and accepts Julian dates within `[-1.0e9, 1.0e9]` days
/// (over 100 times DE441's span, including dates before year 0 and negative
/// Julian dates), where integer-day split arithmetic is exact and the
/// `TDB - TT` series is strictly monotonic. Inputs outside that domain return
/// [`AlmanacError::InvalidInput`]. Returned event maxima are expressed as
/// normalized split Julian dates in `scale`.
///
/// [`EphemerisSource::Analytic`] takes only windows within two Julian centuries of
/// J2000.0, TT Julian dates `2378495.0..=2524595.0` (the years 1800 to 2199),
/// for which the U.S. Naval Observatory publishes its solar series. A window that
/// reaches beyond returns [`AlmanacError::InvalidInput`]. Farther dates need a
/// kernel.
pub fn lunar_solar_eclipses_jd(
    source: EphemerisSource<'_>,
    scale: AlmanacTimeScale,
    start: JulianDateSplit,
    end: JulianDateSplit,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<EclipseEventJd>, AlmanacError> {
    validate_scan_controls(step_seconds, time_tolerance_seconds, PHASE_STEP_MAX_SECONDS)?;
    let (start_norm, end_norm, start_tt, end_tt) = validate_jd_window(source, scale, start, end)?;
    if cmp_jd_split(start_norm, end_norm) == Ordering::Equal {
        return Ok(Vec::new());
    }

    let mut events = Vec::new();
    if let EphemerisSource::Spk(spk) = source {
        for eclipse in reference_lunar_eclipses_tt(
            spk,
            start_tt.to_jd(),
            end_tt.to_jd(),
            step_seconds,
            time_tolerance_seconds,
        )? {
            events.push(eclipse.event_jd(spk, scale, start_norm, end_norm)?);
        }
    }

    let padded_start_tt = offset_jd_split_seconds(start_tt, -ECLIPSE_PAD_SECONDS)?;
    let padded_end_tt = offset_jd_split_seconds(end_tt, ECLIPSE_PAD_SECONDS)?;
    let phases = super::phases::angular_phase_crossings_tt(
        source,
        padded_start_tt,
        padded_end_tt,
        step_seconds,
        time_tolerance_seconds,
    )?;

    for (phase_tt, phase_kind) in phases {
        match phase_kind {
            MoonPhaseKind::New => {
                let beta = body_ecliptic_tt(source, NAIF_MOON, phase_tt)?.latitude_deg;
                if beta.abs() >= SOLAR_NODE_LIMIT_DEG {
                    continue;
                }
                if let Some(time_max_tt) = find_minimum_time_tt(
                    phase_tt,
                    (padded_start_tt, padded_end_tt),
                    time_tolerance_seconds,
                    |tt| Ok(solar_geometry_tt(source, tt)?.gamma),
                )? {
                    if cmp_jd_split(time_max_tt, start_tt) == Ordering::Less
                        || cmp_jd_split(time_max_tt, end_tt) == Ordering::Greater
                    {
                        continue;
                    }
                    if let Some(classified) = classify_solar_tt(source, time_max_tt)? {
                        let time_max = from_tt_split(time_max_tt, scale, "time_maximum")?;
                        events.push(
                            classified.into_event_jd(
                                clamp_jd_split(time_max, start_norm, end_norm),
                                scale,
                            ),
                        );
                    }
                }
            }
            MoonPhaseKind::Full if matches!(source, EphemerisSource::Analytic) => {
                let beta = body_ecliptic_tt(source, NAIF_MOON, phase_tt)?.latitude_deg;
                if beta.abs() >= LUNAR_NODE_LIMIT_DEG {
                    continue;
                }
                if let Some(time_max_tt) = find_minimum_time_tt(
                    phase_tt,
                    (padded_start_tt, padded_end_tt),
                    time_tolerance_seconds,
                    |tt| lunar_sigma_tt(source, tt),
                )? {
                    if cmp_jd_split(time_max_tt, start_tt) == Ordering::Less
                        || cmp_jd_split(time_max_tt, end_tt) == Ordering::Greater
                    {
                        continue;
                    }
                    if let Some(classified) = classify_lunar_tt(source, time_max_tt)? {
                        let time_max = from_tt_split(time_max_tt, scale, "time_maximum")?;
                        events.push(
                            classified.into_event_jd(
                                clamp_jd_split(time_max, start_norm, end_norm),
                                scale,
                            ),
                        );
                    }
                }
            }
            MoonPhaseKind::Full | MoonPhaseKind::FirstQuarter | MoonPhaseKind::LastQuarter => {}
        }
    }
    events.sort_by(|a, b| cmp_jd_split(a.time_maximum, b.time_maximum));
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

    fn event_jd(
        self,
        spk: &Spk,
        scale: AlmanacTimeScale,
        start: JulianDateSplit,
        end: JulianDateSplit,
    ) -> Result<EclipseEventJd, AlmanacError> {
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
        let tt_split = checked_normalize_jd_split(self.tt, 0.0, "time_maximum")?;
        let time_maximum = from_tt_split(tt_split, scale, "time_maximum")?;
        Ok(EclipseEventJd {
            time_maximum: clamp_jd_split(time_maximum, start, end),
            scale,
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
#[cfg(test)]
pub(super) fn lunar_eclipse_maxima(
    spk: &Spk,
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<(f64, f64)>, AlmanacError> {
    let (start_tt, end_tt) = (start.event_tt(), end.event_tt());
    lunar_eclipse_maxima_tt(spk, start_tt, end_tt, step_seconds, time_tolerance_seconds)
}

fn lunar_eclipse_maxima_tt(
    spk: &Spk,
    start_tt: f64,
    end_tt: f64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<(f64, f64)>, AlmanacError> {
    if !start_tt.is_finite() || !end_tt.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field: "time_window",
            reason: "must be finite",
        });
    }
    if end_tt < start_tt {
        return Err(AlmanacError::Finder(EventFinderError::InvalidInput {
            field: "time_window",
            reason: "end must be >= start",
        }));
    }
    let count = (end_tt - start_tt) / (step_seconds / SECONDS_PER_DAY);
    if !count.is_finite() || count >= 1_000_000.0 {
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
    reference_lunar_eclipses_tt(
        spk,
        start.event_tt(),
        end.event_tt(),
        step_seconds,
        time_tolerance_seconds,
    )
}

fn reference_lunar_eclipses_tt(
    spk: &Spk,
    start_tt: f64,
    end_tt: f64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<LunarEclipse>, AlmanacError> {
    let earth_radius_km = SKYFIELD_EARTH_RADIUS_M / 1e3;
    let mut eclipses = Vec::new();
    for (tt, _) in
        lunar_eclipse_maxima_tt(spk, start_tt, end_tt, step_seconds, time_tolerance_seconds)?
    {
        let state = SegmentPositions::at(spk, tt)?;
        let earth_to_sun: [f64; 3] =
            std::array::from_fn(|i| state.sun[i] - state.earth_barycenter[i] - state.earth[i]);
        let moon_to_earth: [f64; 3] = std::array::from_fn(|i| state.earth[i] - state.moon[i]);
        let pi_m = radius_ratio(earth_radius_km, moon_to_earth)?;
        let pi_s = radius_ratio(earth_radius_km, earth_to_sun)?;
        let s_s = radius_ratio(SKYFIELD_SOLAR_RADIUS_KM, earth_to_sun)?;
        let closest_approach = angle_between(earth_to_sun, moon_to_earth)?;
        let moon_radius = angular_radius(SKYFIELD_MOON_RADIUS_KM, moon_to_earth)?;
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
    angle_between(earth_to_sun, earth_to_moon)
}

/// Skyfield 1.54's `angle_between`, Kahan's
/// `2 atan2(|u |v| - v |u||, |u |v| + v |u||)`.
fn angle_between(u: [f64; 3], v: [f64; 3]) -> Result<f64, AlmanacError> {
    let (u_length, v_length) = (length(u), length(v));
    let a = u.map(|x| x * v_length);
    let b = v.map(|x| x * u_length);
    let difference = length(std::array::from_fn(|i| a[i] - b[i]));
    let sum = length(std::array::from_fn(|i| a[i] + b[i]));
    if u_length.is_finite()
        && u_length > 0.0
        && v_length.is_finite()
        && v_length > 0.0
        && difference.is_finite()
        && sum.is_finite()
        && (difference != 0.0 || sum != 0.0)
    {
        return Ok(2.0 * libm::atan2(difference, sum));
    }
    scaled_vector_angle(u, v).ok_or(AlmanacError::InvalidInput {
        field: "eclipse directions",
        reason: "directions must be finite and nonzero",
    })
}

/// Radius divided by distance, including when the squared distance exceeds
/// the binary64 range.
fn radius_ratio(radius: f64, direction: [f64; 3]) -> Result<f64, AlmanacError> {
    let error = || AlmanacError::InvalidInput {
        field: "eclipse distance",
        reason: "distance must be finite and nonzero",
    };
    let distance = length(direction);
    let ratio = if distance.is_finite() && distance != 0.0 {
        radius / distance
    } else {
        let [x, y, z] = direction;
        let distance = ScaledVec3::from_vec3(Vec3::new(x, y, z))
            .norm()
            .ok_or_else(error)?;
        ScaledF64::from_f64(radius).div(distance).to_f64()
    };
    if ratio.is_finite() && ratio > 0.0 {
        Ok(ratio)
    } else {
        Err(error())
    }
}

fn angular_radius(radius: f64, direction: [f64; 3]) -> Result<f64, AlmanacError> {
    let ratio = radius_ratio(radius, direction)?;
    if ratio <= 1.0 {
        Ok(libm::asin(ratio))
    } else {
        Err(AlmanacError::InvalidInput {
            field: "eclipse distance",
            reason: "distance must be at least the body radius",
        })
    }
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

fn find_minimum_time_tt<F>(
    center: JulianDateSplit,
    bounds: (JulianDateSplit, JulianDateSplit),
    time_tolerance_seconds: f64,
    scalar_fn: F,
) -> Result<Option<JulianDateSplit>, AlmanacError>
where
    F: Fn(JulianDateSplit) -> Result<f64, AlmanacError>,
{
    let window_start = offset_jd_split_seconds(center, -ECLIPSE_PAD_SECONDS)?;
    let window_end = offset_jd_split_seconds(center, ECLIPSE_PAD_SECONDS)?;
    let start = if cmp_jd_split(window_start, bounds.0) == Ordering::Greater {
        window_start
    } else {
        bounds.0
    };
    let end = if cmp_jd_split(window_end, bounds.1) == Ordering::Less {
        window_end
    } else {
        bounds.1
    };
    let finder = event_finder_tt(
        start,
        end,
        ECLIPSE_EXTREMUM_STEP_SECONDS,
        time_tolerance_seconds,
    )?;
    let latch = RefCell::new(None);
    let extrema = finder
        .find_extrema(|offset_seconds| {
            latch_scalar(&latch, || {
                let time = offset_jd_split_seconds(start, offset_seconds)?;
                scalar_fn(time)
            })
        })
        .map_err(|error| latched_or_finder(error, &latch))?;

    let minimum = extrema
        .into_iter()
        .filter(|event| event.kind == ExtremumKind::Minimum)
        .min_by(|a, b| a.value.total_cmp(&b.value));
    minimum
        .map(|event| offset_jd_split_seconds(start, event.time_seconds))
        .transpose()
}

#[derive(Debug, Clone, Copy)]
struct ClassifiedEclipse {
    kind: EclipseKind,
    magnitude: f64,
    moon_latitude_deg: f64,
    gamma: f64,
    uncertain: bool,
}

impl ClassifiedEclipse {
    fn into_event(self, time_maximum: UtcInstant) -> EclipseEvent {
        EclipseEvent {
            time_maximum,
            kind: self.kind,
            magnitude: self.magnitude,
            moon_latitude_deg: self.moon_latitude_deg,
            gamma: self.gamma,
            uncertain: self.uncertain,
        }
    }

    fn into_event_jd(
        self,
        time_maximum: JulianDateSplit,
        scale: AlmanacTimeScale,
    ) -> EclipseEventJd {
        EclipseEventJd {
            time_maximum,
            scale,
            kind: self.kind,
            magnitude: self.magnitude,
            moon_latitude_deg: self.moon_latitude_deg,
            gamma: self.gamma,
            uncertain: self.uncertain,
        }
    }
}

fn lunar_sigma(source: EphemerisSource<'_>, time: UtcInstant) -> Result<f64, AlmanacError> {
    let moon = apparent_km(source, NAIF_MOON, time)?;
    let sun = apparent_km(source, NAIF_SUN, time)?;
    angular_separation_rad(moon, scale3(sun, -1.0))
}

fn lunar_sigma_tt(source: EphemerisSource<'_>, tt: JulianDateSplit) -> Result<f64, AlmanacError> {
    let moon = apparent_km_tt(source, NAIF_MOON, tt)?;
    let sun = apparent_km_tt(source, NAIF_SUN, tt)?;
    angular_separation_rad(moon, scale3(sun, -1.0))
}

fn classify_lunar(
    source: EphemerisSource<'_>,
    time_maximum: UtcInstant,
) -> Result<Option<EclipseEvent>, AlmanacError> {
    let moon = apparent_km(source, NAIF_MOON, time_maximum)?;
    let sun = apparent_km(source, NAIF_SUN, time_maximum)?;
    let moon_latitude_deg = body_ecliptic(source, NAIF_MOON, time_maximum)?.latitude_deg;
    Ok(classify_lunar_from_positions(moon, sun, moon_latitude_deg)?
        .map(|c| c.into_event(time_maximum)))
}

fn classify_lunar_tt(
    source: EphemerisSource<'_>,
    time_maximum: JulianDateSplit,
) -> Result<Option<ClassifiedEclipse>, AlmanacError> {
    let moon = apparent_km_tt(source, NAIF_MOON, time_maximum)?;
    let sun = apparent_km_tt(source, NAIF_SUN, time_maximum)?;
    let moon_latitude_deg = body_ecliptic_tt(source, NAIF_MOON, time_maximum)?.latitude_deg;
    classify_lunar_from_positions(moon, sun, moon_latitude_deg)
}

fn classify_lunar_from_positions(
    moon: [f64; 3],
    sun: [f64; 3],
    moon_latitude_deg: f64,
) -> Result<Option<ClassifiedEclipse>, AlmanacError> {
    let sigma = angular_separation_rad(moon, scale3(sun, -1.0))?;

    let pi_m = angular_radius(MEAN_EARTH_RADIUS_KM, moon)?;
    let pi_s = angular_radius(MEAN_EARTH_RADIUS_KM, sun)?;
    let s_sun = angular_radius(SOLAR_RADIUS_KM, sun)?;
    let s_moon = angular_radius(MOON_RADIUS_KM, moon)?;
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

    let boundary = [
        (sigma + s_moon - rho_u).abs(),
        (sigma - s_moon - rho_u).abs(),
        (sigma - s_moon - rho_p).abs(),
    ]
    .into_iter()
    .fold(f64::INFINITY, f64::min)
        / (2.0 * s_moon);
    Ok(Some(ClassifiedEclipse {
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
    solar_geometry_from_positions(moon, sun)
}

fn solar_geometry_tt(
    source: EphemerisSource<'_>,
    tt: JulianDateSplit,
) -> Result<SolarGeometry, AlmanacError> {
    let moon = apparent_km_tt(source, NAIF_MOON, tt)?;
    let sun = apparent_km_tt(source, NAIF_SUN, tt)?;
    solar_geometry_from_positions(moon, sun)
}

fn solar_geometry_from_positions(
    moon: [f64; 3],
    sun: [f64; 3],
) -> Result<SolarGeometry, AlmanacError> {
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
    let moon_latitude_deg = body_ecliptic(source, NAIF_MOON, time_maximum)?.latitude_deg;
    Ok(classify_solar_from_geometry(geometry, moon_latitude_deg)?
        .map(|c| c.into_event(time_maximum)))
}

fn classify_solar_tt(
    source: EphemerisSource<'_>,
    time_maximum: JulianDateSplit,
) -> Result<Option<ClassifiedEclipse>, AlmanacError> {
    let geometry = solar_geometry_tt(source, time_maximum)?;
    if !geometry.disk_reaches_earth {
        return Ok(None);
    }
    let moon_latitude_deg = body_ecliptic_tt(source, NAIF_MOON, time_maximum)?.latitude_deg;
    classify_solar_from_geometry(geometry, moon_latitude_deg)
}

fn classify_solar_from_geometry(
    geometry: SolarGeometry,
    moon_latitude_deg: f64,
) -> Result<Option<ClassifiedEclipse>, AlmanacError> {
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

    Ok(Some(ClassifiedEclipse {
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
    let discriminant = mk * mk
        - (dot3(geometry.moon, geometry.moon) - crate::astro::math::powi(MEAN_EARTH_RADIUS_KM, 2));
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
    let s_sun = angular_radius(SOLAR_RADIUS_KM, sun_topo)?;
    let s_moon = angular_radius(MOON_RADIUS_KM, moon_topo)?;
    let sep = angular_separation_rad(sun_topo, moon_topo)?;
    Ok(SolarDiskGeometry { s_sun, s_moon, sep })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eclipse_angle_survives_overflowing_norms() {
        for size in [1e120, 1e-120, 1e200, 1e-200] {
            // The exact directions enclose pi/4 regardless of their lengths.
            let angle = angle_between([size, 0.0, 0.0], [size, size, 0.0]).unwrap();
            assert_eq!(angle.to_bits(), std::f64::consts::FRAC_PI_4.to_bits());
            let angle = angular_separation_rad([size, 0.0, 0.0], [size, size, 0.0]).unwrap();
            assert!((angle - std::f64::consts::FRAC_PI_4).abs() <= f64::EPSILON);
        }
        assert!(angle_between([0.0; 3], [1.0, 0.0, 0.0]).is_err());
        assert!(angular_separation_rad([0.0; 3], [1.0, 0.0, 0.0]).is_err());
    }

    #[test]
    fn eclipse_angle_handles_mixed_scale_underflow() {
        for (a, b, expected) in [
            ([1e100, 0.0, 0.0], [1e-200, 0.0, 0.0], 0.0_f64),
            ([1e100, 0.0, 0.0], [-1e-200, 0.0, 0.0], std::f64::consts::PI),
            ([1e-200, 0.0, 0.0], [1e100, 0.0, 0.0], 0.0_f64),
            ([-1e-200, 0.0, 0.0], [1e100, 0.0, 0.0], std::f64::consts::PI),
            (
                [1e100, 0.0, 0.0],
                [1e-200, 1e-200, 0.0],
                std::f64::consts::FRAC_PI_4,
            ),
        ] {
            let kahan = angle_between(a, b).unwrap();
            assert_eq!(kahan.to_bits(), expected.to_bits());
            let cosine = angular_separation_rad(a, b).unwrap();
            assert!((cosine - expected).abs() <= f64::EPSILON);
        }
    }

    #[test]
    fn eclipse_radius_ratio_survives_overflowing_distance_square() {
        let radius = SKYFIELD_MOON_RADIUS_KM;
        assert_eq!(
            radius_ratio(radius, [1e200, 0.0, 0.0]).unwrap().to_bits(),
            (radius / 1e200).to_bits(),
        );
        assert!(radius_ratio(radius, [0.0; 3]).is_err());
        assert!(angular_radius(radius, [1.0, 0.0, 0.0]).is_err());
        assert_eq!(
            angular_radius(radius, [1e200, 0.0, 0.0]).unwrap().to_bits(),
            libm::asin(radius / 1e200).to_bits()
        );
        assert!(solar_disk_geometry([1.0, 0.0, 0.0], [1e10, 0.0, 0.0], [0.0; 3]).is_err());
        let disk = solar_disk_geometry([1e200, 0.0, 0.0], [1e200, 1e200, 0.0], [0.0; 3]).unwrap();
        assert_eq!(
            disk.s_moon.to_bits(),
            libm::asin(MOON_RADIUS_KM / 1e200).to_bits()
        );
        assert!((disk.sep - std::f64::consts::FRAC_PI_4).abs() <= f64::EPSILON);
    }
}
