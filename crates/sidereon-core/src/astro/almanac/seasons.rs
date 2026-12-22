use super::discrete::{find, find_tt, EclipticObserver};
use crate::astro::almanac::{
    body_ecliptic, body_ecliptic_tt, checked_normalize_jd_split, clamp_jd_split, cmp_jd_split,
    find_angle_crossing_times, find_angle_crossing_times_tt, from_tt_split, validate_jd_window,
    validate_scan_controls, AlmanacError, AlmanacTimeScale, EphemerisSource, SeasonEvent,
    SeasonEventJd, SeasonKind, NAIF_SUN, SEASON_PLANET_STEP_MAX_SECONDS,
};
use crate::astro::passes::{EventTime, UtcInstant};
use crate::astro::time::JulianDateSplit;

const KINDS: [SeasonKind; 4] = [
    SeasonKind::MarchEquinox,
    SeasonKind::JuneSolstice,
    SeasonKind::SeptemberEquinox,
    SeasonKind::DecemberSolstice,
];

/// Find equinoxes and solstices in ascending time order.
pub fn seasons(
    source: EphemerisSource<'_>,
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<SeasonEvent>, AlmanacError> {
    validate_scan_controls(
        step_seconds,
        time_tolerance_seconds,
        SEASON_PLANET_STEP_MAX_SECONDS,
    )?;

    if let EphemerisSource::Spk(spk) = source {
        return Ok(
            find(start, end, step_seconds, time_tolerance_seconds, |tt| {
                let longitude = EclipticObserver::new(spk, tt, true)?.longitude(NAIF_SUN)?;
                Ok((longitude / core::f64::consts::FRAC_PI_2).floor() as usize % 4)
            })?
            .into_iter()
            .map(|(tt, _, state)| SeasonEvent {
                time: EventTime::new(tt).utc().clamp(start, end),
                kind: KINDS[state],
            })
            .collect(),
        );
    }
    let mut events = Vec::new();
    for (index, kind) in KINDS.into_iter().enumerate() {
        let target_deg = 90.0 * index as f64;
        let times = find_angle_crossing_times(
            start,
            end,
            step_seconds,
            time_tolerance_seconds,
            target_deg,
            |time| Ok(body_ecliptic(source, NAIF_SUN, time)?.longitude_deg),
        )?;
        events.extend(times.into_iter().map(|time| SeasonEvent { time, kind }));
    }
    events.sort_by_key(|event| event.time);
    Ok(events)
}

/// Find equinoxes and solstices over a split-Julian-date window in TT or TDB.
///
/// Unlike [`seasons`], this entry point does not convert endpoints through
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
pub fn seasons_jd(
    source: EphemerisSource<'_>,
    scale: AlmanacTimeScale,
    start: JulianDateSplit,
    end: JulianDateSplit,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<SeasonEventJd>, AlmanacError> {
    validate_scan_controls(
        step_seconds,
        time_tolerance_seconds,
        SEASON_PLANET_STEP_MAX_SECONDS,
    )?;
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
                let longitude = EclipticObserver::new(spk, tt, true)?.longitude(NAIF_SUN)?;
                Ok((longitude / core::f64::consts::FRAC_PI_2).floor() as usize % 4)
            },
        )?;
        let mut events = Vec::with_capacity(transitions.len());
        for (tt, _, state) in transitions {
            let tt_split = checked_normalize_jd_split(tt, 0.0, "time")?;
            let time = from_tt_split(tt_split, scale, "time")?;
            events.push(SeasonEventJd {
                time: clamp_jd_split(time, start_norm, end_norm),
                scale,
                kind: KINDS[state],
            });
        }
        return Ok(events);
    }

    let mut events = Vec::new();
    for (index, kind) in KINDS.into_iter().enumerate() {
        let target_deg = 90.0 * index as f64;
        let times = find_angle_crossing_times_tt(
            start_tt,
            end_tt,
            step_seconds,
            time_tolerance_seconds,
            target_deg,
            |tt| Ok(body_ecliptic_tt(source, NAIF_SUN, tt)?.longitude_deg),
        )?;
        for time_tt in times {
            let time = from_tt_split(time_tt, scale, "time")?;
            events.push(SeasonEventJd {
                time: clamp_jd_split(time, start_norm, end_norm),
                scale,
                kind,
            });
        }
    }
    events.sort_by(|a, b| cmp_jd_split(a.time, b.time));
    Ok(events)
}
