use super::discrete::{find, wrap_radians, EclipticObserver};
use super::{
    is_inferior, planet_naif, validate_scan_controls, AlmanacError, EphemerisSource, Planet,
    PlanetaryEvent, PlanetaryEventKind, NAIF_SUN, SEASON_PLANET_STEP_MAX_SECONDS,
};
use crate::astro::passes::{EventTime, UtcInstant};
use core::f64::consts::{PI, TAU};

/// Find ecliptic-longitude conjunctions or oppositions for a planet.
pub fn planetary_events(
    source: EphemerisSource<'_>,
    planet: Planet,
    kind: PlanetaryEventKind,
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<PlanetaryEvent>, AlmanacError> {
    validate_scan_controls(
        step_seconds,
        time_tolerance_seconds,
        SEASON_PLANET_STEP_MAX_SECONDS,
    )?;
    let EphemerisSource::Spk(spk) = source else {
        return Err(AlmanacError::EphemerisRequired);
    };
    if kind == PlanetaryEventKind::Opposition && is_inferior(planet) {
        return Err(AlmanacError::InferiorPlanetOpposition);
    }

    let delta = |tt| {
        let earth = EclipticObserver::new(spk, tt, false)?;
        let sun = earth.longitude(NAIF_SUN)?;
        Ok::<_, AlmanacError>(earth.longitude(planet_naif(planet))? - sun)
    };
    let mut events = Vec::new();
    for (tt, _, _) in find(start, end, step_seconds, time_tolerance_seconds, |tt| {
        Ok((-delta(tt)? / PI).rem_euclid(2.0) as u8)
    })? {
        let longitude = delta(tt)?;
        let event = if libm::cos(longitude) >= 0.0 {
            PlanetaryEventKind::Conjunction
        } else {
            PlanetaryEventKind::Opposition
        };
        if kind == event {
            events.push(PlanetaryEvent {
                time: EventTime::new(tt).utc().clamp(start, end),
                planet,
                kind,
                elongation_deg: wrap_radians(longitude) * 360.0 / TAU,
            });
        }
    }
    Ok(events)
}
