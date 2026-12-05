use super::discrete::{find, EclipticObserver};
use crate::astro::almanac::{
    body_ecliptic, find_angle_crossing_times, validate_scan_controls, AlmanacError,
    EphemerisSource, SeasonEvent, SeasonKind, NAIF_SUN, SEASON_PLANET_STEP_MAX_SECONDS,
};
use crate::astro::passes::EventTime;
use crate::astro::passes::UtcInstant;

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
