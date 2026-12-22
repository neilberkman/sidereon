use super::discrete::{find, find_tt, EclipticObserver};
use crate::astro::almanac::{
    body_ecliptic, body_ecliptic_tt, checked_normalize_jd_split, clamp_jd_split, cmp_jd_split,
    find_angle_crossing_times, find_angle_crossing_times_tt, from_tt_split, to_tt_split,
    validate_jd_split, validate_jd_window, validate_scan_controls, validate_source_span, wrap360,
    AlmanacError, AlmanacTimeScale, EphemerisSource, MoonPhaseEvent, MoonPhaseEventJd,
    MoonPhaseKind, NAIF_MOON, NAIF_SUN, PHASE_STEP_MAX_SECONDS,
};
use crate::astro::passes::{EventTime, UtcInstant};
use crate::astro::time::JulianDateSplit;

const KINDS: [MoonPhaseKind; 4] = [
    MoonPhaseKind::New,
    MoonPhaseKind::FirstQuarter,
    MoonPhaseKind::Full,
    MoonPhaseKind::LastQuarter,
];

/// Find principal lunar phases in ascending time order.
pub fn moon_phases(
    source: EphemerisSource<'_>,
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<MoonPhaseEvent>, AlmanacError> {
    validate_scan_controls(step_seconds, time_tolerance_seconds, PHASE_STEP_MAX_SECONDS)?;

    if let EphemerisSource::Spk(spk) = source {
        return Ok(
            find(start, end, step_seconds, time_tolerance_seconds, |tt| {
                let earth = EclipticObserver::new(spk, tt, true)?;
                let longitude = earth.longitude(NAIF_MOON)? - earth.longitude(NAIF_SUN)?;
                Ok(
                    ((longitude / core::f64::consts::FRAC_PI_2).floor() as i32).rem_euclid(4)
                        as usize,
                )
            })?
            .into_iter()
            .map(|(tt, _, state)| MoonPhaseEvent {
                time: EventTime::new(tt).utc().clamp(start, end),
                kind: KINDS[state],
            })
            .collect(),
        );
    }
    angular_phase_crossings(source, start, end, step_seconds, time_tolerance_seconds)
}

/// Find principal lunar phases over a split-Julian-date window in TT or TDB.
///
/// Unlike [`moon_phases`], this entry point does not convert endpoints through
/// civil UTC and accepts Julian dates within `[-1.0e9, 1.0e9]` days (including
/// dates before year 0 and negative Julian dates), where integer-day split
/// arithmetic is exact and the `TDB - TT` series is strictly monotonic. Inputs
/// outside that domain return [`AlmanacError::InvalidInput`]. Returned event
/// times are expressed as normalized split Julian dates in `scale`.
///
/// [`EphemerisSource::Analytic`] takes only windows within two Julian centuries of
/// J2000.0, TT Julian dates `2378495.0..=2524595.0` (the years 1800 to 2199),
/// for which the U.S. Naval Observatory publishes its solar series. A window that
/// reaches beyond returns [`AlmanacError::InvalidInput`]. Farther dates need a
/// kernel.
pub fn moon_phases_jd(
    source: EphemerisSource<'_>,
    scale: AlmanacTimeScale,
    start: JulianDateSplit,
    end: JulianDateSplit,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<MoonPhaseEventJd>, AlmanacError> {
    validate_scan_controls(step_seconds, time_tolerance_seconds, PHASE_STEP_MAX_SECONDS)?;
    let (start_norm, end_norm, start_tt, end_tt) = validate_jd_window(source, scale, start, end)?;
    if cmp_jd_split(start_norm, end_norm) == std::cmp::Ordering::Equal {
        return Ok(Vec::new());
    }

    if let EphemerisSource::Spk(spk) = source {
        let transitions = find_tt(
            start_tt.to_jd(),
            end_tt.to_jd(),
            step_seconds,
            time_tolerance_seconds,
            |tt| {
                let earth = EclipticObserver::new(spk, tt, true)?;
                let longitude = earth.longitude(NAIF_MOON)? - earth.longitude(NAIF_SUN)?;
                Ok(
                    ((longitude / core::f64::consts::FRAC_PI_2).floor() as i32).rem_euclid(4)
                        as usize,
                )
            },
        )?;
        let mut events = Vec::with_capacity(transitions.len());
        for (tt, _, state) in transitions {
            let tt_split = checked_normalize_jd_split(tt, 0.0, "time")?;
            let time = from_tt_split(tt_split, scale, "time")?;
            events.push(MoonPhaseEventJd {
                time: clamp_jd_split(time, start_norm, end_norm),
                scale,
                kind: KINDS[state],
            });
        }
        return Ok(events);
    }

    let crossings = angular_phase_crossings_tt(
        source,
        start_tt,
        end_tt,
        step_seconds,
        time_tolerance_seconds,
    )?;
    let mut events = Vec::with_capacity(crossings.len());
    for (time_tt, kind) in crossings {
        let time = from_tt_split(time_tt, scale, "time")?;
        events.push(MoonPhaseEventJd {
            time: clamp_jd_split(time, start_norm, end_norm),
            scale,
            kind,
        });
    }
    events.sort_by(|a, b| cmp_jd_split(a.time, b.time));
    Ok(events)
}

pub(super) fn angular_phase_crossings(
    source: EphemerisSource<'_>,
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<MoonPhaseEvent>, AlmanacError> {
    let mut events = Vec::new();
    for (index, kind) in KINDS.into_iter().enumerate() {
        let target_deg = 90.0 * index as f64;
        let times = find_angle_crossing_times(
            start,
            end,
            step_seconds,
            time_tolerance_seconds,
            target_deg,
            |time| moon_phase_deg(source, time),
        )?;
        events.extend(times.into_iter().map(|time| MoonPhaseEvent { time, kind }));
    }
    events.sort_by_key(|event| event.time);
    Ok(events)
}

pub(super) fn angular_phase_crossings_tt(
    source: EphemerisSource<'_>,
    start_tt: JulianDateSplit,
    end_tt: JulianDateSplit,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<(JulianDateSplit, MoonPhaseKind)>, AlmanacError> {
    let mut events = Vec::new();
    for (index, kind) in KINDS.into_iter().enumerate() {
        let target_deg = 90.0 * index as f64;
        let times = find_angle_crossing_times_tt(
            start_tt,
            end_tt,
            step_seconds,
            time_tolerance_seconds,
            target_deg,
            |tt| moon_phase_deg_tt(source, tt),
        )?;
        events.extend(times.into_iter().map(|time| (time, kind)));
    }
    events.sort_by(|a, b| cmp_jd_split(a.0, b.0));
    Ok(events)
}

/// Continuous Moon phase angle, `wrap360(L_moon - L_sun)`, degrees.
pub fn moon_phase_deg(source: EphemerisSource<'_>, at: UtcInstant) -> Result<f64, AlmanacError> {
    let moon = body_ecliptic(source, NAIF_MOON, at)?;
    let sun = body_ecliptic(source, NAIF_SUN, at)?;
    Ok(wrap360(moon.longitude_deg - sun.longitude_deg))
}

/// Continuous Moon phase angle, `wrap360(L_moon - L_sun)`, degrees, at a split
/// Julian date in TT or TDB within `[-1.0e9, 1.0e9]` days. The analytic source
/// takes only dates within two centuries of J2000.0, as in [`moon_phases_jd`].
pub fn moon_phase_deg_jd(
    source: EphemerisSource<'_>,
    scale: AlmanacTimeScale,
    at: JulianDateSplit,
) -> Result<f64, AlmanacError> {
    let at_norm = validate_jd_split(at, "at")?;
    let at_tt = to_tt_split(at_norm, scale, "at")?;
    validate_source_span(source, at_tt, "at")?;
    moon_phase_deg_tt(source, at_tt)
}

fn moon_phase_deg_tt(
    source: EphemerisSource<'_>,
    at_tt: JulianDateSplit,
) -> Result<f64, AlmanacError> {
    let moon = body_ecliptic_tt(source, NAIF_MOON, at_tt)?;
    let sun = body_ecliptic_tt(source, NAIF_SUN, at_tt)?;
    Ok(wrap360(moon.longitude_deg - sun.longitude_deg))
}
