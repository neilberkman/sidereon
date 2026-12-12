use std::cell::RefCell;

use super::discrete::{find, TopocentricObserver};
use crate::astro::almanac::{
    crossing_time, event_finder, latch_scalar, latched_or_finder, transit_body_naif,
    validate_scan_controls, validate_station, AlmanacError, CulminationEvent, CulminationKind,
    EphemerisSource, TransitBody, TRANSIT_STEP_MAX_SECONDS,
};
use crate::astro::apparent::topocentric_apparent;
use crate::astro::frames::transforms::{GeodeticStationKm, Topos, Ut1Gate};
use crate::astro::passes::{EventTime, UtcInstant};
use crate::astro::spk::Spk;
use crate::astro::time::eop::ut1_coverage_departure;
use crate::astro::time::scales::ut1_coverage;
use crate::astro::time::{Validated, ValidityMode};

/// Meridian transits of a body from a station.
///
/// With an SPK source the transits are those of Skyfield 1.54's
/// `almanac.meridian_transits` searched with `find_discrete`, with
/// `step_seconds` and `time_tolerance_seconds` as its `step_days` and
/// `epsilon`: the instants where the station's right ascension of date, less
/// the target's apparent topocentric right ascension, crosses zero (an upper
/// transit) or pi (a lower one). The search uses IAU 2000B nutation and UT1
/// from the embedded table at each TT; each altitude is Skyfield's `altaz()`
/// at the transit's TT, with IAU 2000A nutation. The analytic Sun and Moon
/// use this crate's hour-angle search.
///
/// Refuses a window with an instant outside the UT1 table; see
/// [`meridian_transits_with_validity`].
pub fn meridian_transits(
    source: EphemerisSource<'_>,
    body: TransitBody,
    station: &GeodeticStationKm,
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<CulminationEvent>, AlmanacError> {
    meridian_transits_with_validity(
        source,
        body,
        station,
        start,
        end,
        step_seconds,
        time_tolerance_seconds,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`meridian_transits`] under an explicit UT1 [`ValidityMode`].
///
/// Every instant the search evaluates passes the UT1 policy.
/// [`ValidityMode::Strict`] refuses the search if any of them lies outside the
/// UT1 table, so a window reaching past the table is refused rather than
/// returning the transits before it. [`ValidityMode::Permissive`] evaluates
/// them all with the long-term UT1 and reports the first departure in
/// [`Validated::degraded`]. The SPK search samples only within the window,
/// so under [`ValidityMode::Strict`] it passes the window's ends through the
/// policy.
#[allow(clippy::too_many_arguments)]
pub fn meridian_transits_with_validity(
    source: EphemerisSource<'_>,
    body: TransitBody,
    station: &GeodeticStationKm,
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
    mode: ValidityMode,
) -> Result<Validated<Vec<CulminationEvent>>, AlmanacError> {
    let gate = Ut1Gate::new(mode);
    validate_scan_controls(
        step_seconds,
        time_tolerance_seconds,
        TRANSIT_STEP_MAX_SECONDS,
    )?;
    validate_station(station)?;
    if matches!(
        (source, body),
        (EphemerisSource::Analytic, TransitBody::Planet(_))
    ) {
        return Err(AlmanacError::EphemerisRequired);
    }

    let target_naif = transit_body_naif(body);
    if let EphemerisSource::Spk(spk) = source {
        let events = reference_transits(
            spk,
            target_naif,
            station,
            start,
            end,
            (step_seconds, time_tolerance_seconds),
            &gate,
        )?;
        return Ok(gate.finish(events.into_iter().map(|(_, event)| event).collect())?);
    }
    let finder = event_finder(start, end, step_seconds, time_tolerance_seconds)?;
    let latch = RefCell::new(None);
    let crossings = finder
        .find_crossings(
            |offset_seconds| {
                latch_scalar(&latch, || {
                    let time =
                        crate::astro::almanac::instant_at_offset_seconds(start, offset_seconds);
                    let ts = gate.admit(time.time_scales_or_error()?)?;
                    let apparent = topocentric_apparent(target_naif, station, &ts, source)?;
                    Ok(libm::sin(apparent.hour_angle_deg.to_radians()))
                })
            },
            0.0,
        )
        .map_err(|error| latched_or_finder(error, &latch))?;

    let mut events = Vec::new();
    for crossing in crossings {
        let time = crossing_time(start, crossing);
        let ts = gate.admit(time.time_scales_or_error()?)?;
        let apparent = topocentric_apparent(target_naif, station, &ts, source)?;
        let cos_h = libm::cos(apparent.hour_angle_deg.to_radians());
        let kind = if cos_h > 0.0 {
            CulminationKind::Upper
        } else if cos_h < 0.0 {
            CulminationKind::Lower
        } else {
            continue;
        };
        events.push(CulminationEvent {
            time,
            kind,
            altitude_deg: apparent.altitude_deg,
        });
    }
    Ok(gate.finish(events)?)
}

/// Skyfield 1.54's `almanac.meridian_transits` searched with
/// `find_discrete`, with the step and tolerance as its `step_days` and
/// `epsilon`, and the `altaz()` altitude at each transit, with the TT Julian
/// date of each.
///
/// The window's ends pass the UT1 policy; under
/// [`ValidityMode::Permissive`] so does every instant the search reads.
pub(super) fn reference_transits(
    spk: &Spk,
    target: i32,
    station: &GeodeticStationKm,
    start: UtcInstant,
    end: UtcInstant,
    (step_seconds, time_tolerance_seconds): (f64, f64),
    gate: &Ut1Gate,
) -> Result<Vec<(f64, CulminationEvent)>, AlmanacError> {
    gate.admit(start.time_scales_or_error()?)?;
    gate.admit(end.time_scales_or_error()?)?;
    let topos = Topos::new(station);
    let coverage = ut1_coverage();
    let note = |tt| -> Result<(), AlmanacError> {
        if gate.mode() == ValidityMode::Permissive {
            gate.note(ut1_coverage_departure(&coverage, tt))?;
        }
        Ok(())
    };
    let transits = find(start, end, step_seconds, time_tolerance_seconds, |tt| {
        note(tt)?;
        TopocentricObserver::new(spk, &topos, tt, true)?.west_of_meridian(target)
    })?;
    transits
        .into_iter()
        .map(|(tt, _, west)| {
            note(tt)?;
            let altitude_deg =
                TopocentricObserver::new(spk, &topos, tt, false)?.altitude_deg(&topos, target)?;
            let event = CulminationEvent {
                time: EventTime::new(tt).utc().clamp(start, end),
                kind: if west {
                    CulminationKind::Upper
                } else {
                    CulminationKind::Lower
                },
                altitude_deg,
            };
            Ok((tt, event))
        })
        .collect()
}
