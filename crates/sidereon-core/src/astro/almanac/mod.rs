//! Astronomical almanac event finders built on the shared event finder.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::fmt;

use crate::astro::angles::scaled_vector_angle;
use crate::astro::apparent::apparent_geocentric;
use crate::astro::events::{EventFinder, EventFinderError};
use crate::astro::frames::transforms::{geodetic_to_itrs, FrameTransformError, GeodeticStationKm};
use crate::astro::math::vec3::{dot3, norm3};
use crate::astro::passes::UtcInstant;
use crate::astro::spk::{Spk, SpkError};
use crate::astro::time::scales::{tdb_minus_tt_series, TimeScales};
use crate::astro::time::JulianDateSplit;
use crate::astro::{
    constants::{
        time::{DAYS_PER_JULIAN_CENTURY, J2000_JD, SECONDS_PER_DAY, SECONDS_PER_HOUR},
        units::MICROSECONDS_PER_SECOND,
    },
    events::CrossingEvent,
};
use crate::validate;

mod discrete;
mod eclipse;
mod ecliptic;
mod phases;
mod planets;
mod seasons;
#[cfg(test)]
mod tests;
mod transits;

pub use eclipse::{lunar_solar_eclipses, lunar_solar_eclipses_jd};
pub use ecliptic::{geocentric_ecliptic, EclipticLonLat};
pub use phases::{moon_phase_deg, moon_phase_deg_jd, moon_phases, moon_phases_jd};
pub use planets::planetary_events;
pub use seasons::{seasons, seasons_jd};
pub use transits::{meridian_transits, meridian_transits_with_validity};

/// Default time tolerance of [`seasons`], [`moon_phases`], [`lunar_solar_eclipses`],
/// [`planetary_events`] and [`meridian_transits`], in seconds. Over the events of 2026 a
/// search with it stays within 0.4 s of one with a tolerance of 1 ms.
pub const DEFAULT_TIME_TOLERANCE_SECONDS: f64 = 1.0;

/// Default search step of [`seasons`], [`moon_phases`], [`lunar_solar_eclipses`] and
/// [`planetary_events`], in seconds: one day.
pub const DEFAULT_STEP_SECONDS: f64 = SECONDS_PER_DAY;

/// Default search step of [`meridian_transits`], in seconds: half an hour.
pub const DEFAULT_TRANSIT_STEP_SECONDS: f64 = 1_800.0;

pub(crate) const NAIF_SUN: i32 = 10;
pub(crate) const NAIF_MOON: i32 = 301;

pub(crate) const SEASON_PLANET_STEP_MAX_SECONDS: f64 = SECONDS_PER_DAY;
pub(crate) const PHASE_STEP_MAX_SECONDS: f64 = 3.0 * SECONDS_PER_DAY;
pub(crate) const TRANSIT_STEP_MAX_SECONDS: f64 = SECONDS_PER_HOUR;

/// Maximum absolute Julian date accepted by the split-Julian-date almanac entry
/// points (`+-1.0e9` days, roughly +-2.74 million years from JD 0).
///
/// Within `[-MAX_ALMANAC_JD_ABS, MAX_ALMANAC_JD_ABS]`, integer-day split
/// arithmetic (including +-1-day carries, +-6 h eclipse padding, and window
/// spans) is exact in binary64, `tdb_minus_tt_series` is strictly monotonic
/// (`|d(TDB - TT)/d(TT)| < 6e-8`, `|TDB - TT| < 0.28 s`), and single-`f64` TT
/// recombination keeps ~10 ms resolution.
pub(crate) const MAX_ALMANAC_JD_ABS: f64 = 1.0e9;

/// Half width in days of the span around J2000.0 in which the split-Julian-date
/// entry points take events from the analytic Sun and Moon series: two centuries.
///
/// The U.S. Naval Observatory gives the solar series (linear mean longitude and
/// anomaly with a two-term equation of the center) for two centuries around the
/// year 2000, to about one arcminute. The lunar series is linear in the mean
/// longitude too. The secular terms that both leave out grow with the square of
/// the time and reach hours in the event times within a few millennia.
pub(crate) const ANALYTIC_SPAN_DAYS: f64 = 2.0 * DAYS_PER_JULIAN_CENTURY;

/// Refuse an instant outside the span of the analytic series, which ends at the
/// TT Julian dates `2378495.0` and `2524595.0`, both included.
pub(crate) fn validate_source_span(
    source: EphemerisSource<'_>,
    tt: JulianDateSplit,
    field: &'static str,
) -> Result<(), AlmanacError> {
    let from_j2000 = (tt.jd_whole - J2000_JD) + tt.fraction;
    if matches!(source, EphemerisSource::Analytic) && from_j2000.abs() > ANALYTIC_SPAN_DAYS {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "outside the span of the analytic series",
        });
    }
    Ok(())
}

/// Dynamical time scale for split-Julian-date almanac windows and results.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AlmanacTimeScale {
    /// Terrestrial Time (TT).
    Tt,
    /// Barycentric Dynamical Time (TDB).
    Tdb,
}

/// Which ephemeris backs an almanac computation.
#[derive(Clone, Copy)]
pub enum EphemerisSource<'a> {
    /// DE-series kernel already loaded by the caller.
    Spk(&'a Spk),
    /// Analytic Sun/Moon series of low precision, published for two centuries
    /// around the year 2000. The split-Julian-date functions refuse dates outside
    /// that span. The UTC functions evaluate the series at every date they
    /// accept; far from it the events drift from the true ones, by hours within a
    /// few millennia.
    Analytic,
}

/// Seasonal marker.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeasonKind {
    /// The Sun's ecliptic longitude crossing at `0` degrees.
    MarchEquinox,
    /// The Sun's ecliptic longitude crossing at `90` degrees.
    JuneSolstice,
    /// The Sun's ecliptic longitude crossing at `180` degrees.
    SeptemberEquinox,
    /// The Sun's ecliptic longitude crossing at `270` degrees.
    DecemberSolstice,
}

/// Principal lunar phase.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoonPhaseKind {
    /// The wrapped Moon-minus-Sun ecliptic longitude is `0` degrees.
    New,
    /// The wrapped Moon-minus-Sun ecliptic longitude is `90` degrees.
    FirstQuarter,
    /// The wrapped Moon-minus-Sun ecliptic longitude is `180` degrees.
    Full,
    /// The wrapped Moon-minus-Sun ecliptic longitude is `270` degrees.
    LastQuarter,
}

/// Planetary ecliptic-longitude event.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanetaryEventKind {
    /// The planet-minus-Sun ecliptic longitude is `0` degrees.
    Conjunction,
    /// The planet-minus-Sun ecliptic longitude is `180` degrees; `planetary_events` rejects this request for Mercury and Venus.
    Opposition,
}

/// Meridian transit kind.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CulminationKind {
    /// The cosine of the topocentric apparent hour angle is positive.
    Upper,
    /// The cosine of the topocentric apparent hour angle is negative; a zero-cosine crossing is skipped.
    Lower,
}

/// Lunar or solar eclipse kind.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EclipseKind {
    /// The Moon's apparent disk overlaps the penumbral shadow after the umbral tests fail.
    LunarPenumbral,
    /// The Moon's apparent disk overlaps the umbra without fitting fully inside it.
    LunarPartial,
    /// The Moon's apparent disk fits fully within the umbral shadow.
    LunarTotal,
    /// The apparent disks do not meet the total or annular containment tests, including the non-overlap case.
    SolarPartial,
    /// The Moon's apparent disk is smaller than the Sun's and is fully inside it.
    SolarAnnular,
    /// The Moon's apparent disk is at least as large as the Sun's and fully covers it.
    SolarTotal,
    /// The solar eclipse switches between total and annular across Earth's near and far intersections.
    SolarHybrid,
}

/// Planet selector for almanac event finders.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Planet {
    /// NAIF body ID `1`.
    Mercury,
    /// NAIF body ID `2`.
    Venus,
    /// NAIF body ID `4`.
    Mars,
    /// NAIF body ID `5`.
    Jupiter,
    /// NAIF body ID `6`.
    Saturn,
    /// NAIF body ID `7`.
    Uranus,
    /// NAIF body ID `8`.
    Neptune,
}

/// Body selector for meridian transits.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitBody {
    /// The Sun, with NAIF body ID `10`.
    Sun,
    /// The Moon, with NAIF body ID `301`.
    Moon,
    /// A planet resolved through `planet_naif`.
    Planet(Planet),
}

/// One seasonal marker event.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeasonEvent {
    /// UTC instant of the crossing; returned events are sorted by this field.
    pub time: UtcInstant,
    /// The seasonal marker whose Sun-longitude target produced the crossing.
    pub kind: SeasonKind,
}

/// One lunar phase event.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoonPhaseEvent {
    /// UTC instant of the phase crossing; returned events are sorted by this field.
    pub time: UtcInstant,
    /// The phase whose Moon-minus-Sun angle target produced the crossing.
    pub kind: MoonPhaseKind,
}

/// One planetary opposition or conjunction.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanetaryEvent {
    /// UTC instant of the planet-minus-Sun longitude crossing.
    pub time: UtcInstant,
    /// The planet supplied to [`planetary_events`].
    pub planet: Planet,
    /// The conjunction or opposition supplied to [`planetary_events`].
    pub kind: PlanetaryEventKind,
    /// Wrapped planet-minus-Sun ecliptic longitude at `time`, in degrees on `[0, 360)`.
    pub elongation_deg: f64,
}

/// One upper or lower culmination.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CulminationEvent {
    /// UTC instant of the hour-angle crossing.
    pub time: UtcInstant,
    /// Whether the crossing is upper or lower, based on the sign of the hour-angle cosine.
    pub kind: CulminationKind,
    /// Topocentric apparent geometric altitude at `time`, in degrees without refraction.
    pub altitude_deg: f64,
}

/// One lunar or solar eclipse event.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EclipseEvent {
    /// UTC instant of the selected eclipse maximum within the requested window.
    pub time_maximum: UtcInstant,
    /// The lunar shadow or solar disk-overlap classification.
    pub kind: EclipseKind,
    /// For lunar events, `(rho_u + s_moon - sigma) / (2.0 * s_moon)` is used for total or partial events and `(rho_p + s_moon - sigma) / (2.0 * s_moon)` for penumbral events; solar events use `max(0.0, (s_sun + s_moon - sep) / (2.0 * s_sun))`.
    pub magnitude: f64,
    /// Apparent geocentric ecliptic latitude of the Moon at `time_maximum`, in degrees.
    pub moon_latitude_deg: f64,
    /// `0.0` for lunar events; for solar events, the norm of the shadow axis's perpendicular offset from Earth's center divided by the mean Earth radius.
    pub gamma: f64,
    /// True when a lunar shadow boundary, solar shadow-reach boundary, or solar limb boundary is within `0.01`, or when near/far intersections switch the solar class.
    pub uncertain: bool,
}

/// One seasonal marker event with a split Julian date in TT or TDB.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeasonEventJd {
    /// Split Julian date of the crossing in `scale`; returned events are sorted in ascending time.
    pub time: JulianDateSplit,
    /// Time scale of `time`, matching the scale requested by the caller.
    pub scale: AlmanacTimeScale,
    /// The seasonal marker whose Sun-longitude target produced the crossing.
    pub kind: SeasonKind,
}

/// One lunar phase event with a split Julian date in TT or TDB.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoonPhaseEventJd {
    /// Split Julian date of the phase crossing in `scale`; returned events are sorted in ascending time.
    pub time: JulianDateSplit,
    /// Time scale of `time`, matching the scale requested by the caller.
    pub scale: AlmanacTimeScale,
    /// The phase whose Moon-minus-Sun angle target produced the crossing.
    pub kind: MoonPhaseKind,
}

/// One lunar or solar eclipse event with a split Julian date in TT or TDB.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EclipseEventJd {
    /// Split Julian date of the selected eclipse maximum in `scale` within the requested window.
    pub time_maximum: JulianDateSplit,
    /// Time scale of `time_maximum`, matching the scale requested by the caller.
    pub scale: AlmanacTimeScale,
    /// The lunar shadow or solar disk-overlap classification.
    pub kind: EclipseKind,
    /// Eclipse magnitude, using the same definition as [`EclipseEvent::magnitude`].
    pub magnitude: f64,
    /// Apparent geocentric ecliptic latitude of the Moon at `time_maximum`, in degrees.
    pub moon_latitude_deg: f64,
    /// `0.0` for lunar events; for solar events, the norm of the shadow axis's perpendicular offset from Earth's center divided by the mean Earth radius.
    pub gamma: f64,
    /// True when a lunar shadow boundary, solar shadow-reach boundary, or solar limb boundary is within `0.01`, or when near/far intersections switch the solar class.
    pub uncertain: bool,
}

/// Error returned by almanac computations.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum AlmanacError {
    /// An event-finder window or search returned an error.
    Finder(EventFinderError),
    /// An SPK-backed apparent-place reduction returned an error.
    Spk(SpkError),
    /// A frame reduction failed; the payload identifies the reduction stage.
    Frame(&'static str),
    /// An analytic source was asked for a body other than the Sun or Moon, or for a planetary event or transit that requires SPK data.
    EphemerisRequired,
    /// Opposition was requested for Mercury or Venus.
    InferiorPlanetOpposition,
    /// A scan control, station coordinate, predicate, vector, geometry, or other intermediate quantity failed a finiteness, positivity, range, or degeneracy check.
    InvalidInput {
        /// Static label identifying the rejected input or intermediate quantity, such as `step_seconds`, `predicate`, `geometry`, or a vector label.
        field: &'static str,
        /// Static explanation supplied by validation, such as `not finite`, `exceeds maximum`, `degenerate`, or `components must be finite`.
        reason: &'static str,
    },
    /// The search reads UT1 at an instant outside the UT1 table under
    /// [`crate::astro::time::ValidityMode::Strict`].
    Ut1OutsideCoverage(crate::astro::time::DegradeReason),
}

impl fmt::Display for AlmanacError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Finder(error) => write!(f, "event finder failed: {error}"),
            Self::Spk(error) => write!(f, "SPK failed: {error}"),
            Self::Frame(label) => write!(f, "frame reduction failed: {label}"),
            Self::EphemerisRequired => write!(f, "SPK ephemeris is required"),
            Self::InferiorPlanetOpposition => {
                write!(f, "opposition is not defined for an inferior planet")
            }
            Self::InvalidInput { field, reason } => {
                write!(f, "invalid almanac input {field}: {reason}")
            }
            Self::Ut1OutsideCoverage(reason) => {
                write!(f, "almanac search reads UT1 outside the table: {reason}")
            }
        }
    }
}

impl std::error::Error for AlmanacError {}

/// A frame-transform failure as an almanac error: a UT1 refusal keeps its type,
/// any other failure is an invalid input.
impl From<FrameTransformError> for AlmanacError {
    fn from(error: FrameTransformError) -> Self {
        match error {
            FrameTransformError::Ut1OutsideCoverage { reason } => Self::Ut1OutsideCoverage(reason),
            FrameTransformError::InvalidInput { field, reason } => {
                Self::InvalidInput { field, reason }
            }
        }
    }
}

pub(crate) fn validate_scan_controls(
    step_seconds: f64,
    time_tolerance_seconds: f64,
    step_max_seconds: f64,
) -> Result<(), AlmanacError> {
    validate::positive_step(step_seconds, "step_seconds").map_err(map_field_error)?;
    validate::positive_step(time_tolerance_seconds, "time_tolerance_seconds")
        .map_err(map_field_error)?;
    if step_seconds > step_max_seconds {
        return Err(AlmanacError::InvalidInput {
            field: "step_seconds",
            reason: "exceeds maximum",
        });
    }
    Ok(())
}

pub(crate) fn validate_station(station: &GeodeticStationKm) -> Result<(), AlmanacError> {
    geodetic_to_itrs(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    )
    .map(|_| ())
    .map_err(map_frame_input)
}

pub(crate) fn validate_window_datetimes(
    start: UtcInstant,
    end: UtcInstant,
) -> Result<(), FrameTransformError> {
    start.time_scales_or_error()?;
    end.time_scales_or_error()?;
    Ok(())
}

pub(crate) fn event_finder(
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<EventFinder, AlmanacError> {
    validate_window_datetimes(start, end)?;
    EventFinder::new(
        0.0,
        seconds_between(start, end)?,
        step_seconds,
        time_tolerance_seconds,
    )
    .map_err(AlmanacError::Finder)
}

pub(crate) fn seconds_between(start: UtcInstant, end: UtcInstant) -> Result<f64, AlmanacError> {
    let span = end
        .unix_microseconds()
        .checked_sub(start.unix_microseconds())
        .ok_or(AlmanacError::Finder(EventFinderError::InvalidInput {
            field: "time_window",
            reason: "start/end span overflows i64 microseconds",
        }))?;
    Ok(span as f64 / MICROSECONDS_PER_SECOND)
}

pub(crate) fn instant_at_offset_seconds(start: UtcInstant, offset_seconds: f64) -> UtcInstant {
    start.add_microseconds((offset_seconds * MICROSECONDS_PER_SECOND).floor() as i64)
}

pub(crate) fn offset_instant(start: UtcInstant, offset_seconds: f64) -> UtcInstant {
    instant_at_offset_seconds(start, offset_seconds)
}

pub(crate) fn body_ecliptic(
    source: EphemerisSource<'_>,
    target_naif: i32,
    time: UtcInstant,
) -> Result<EclipticLonLat, AlmanacError> {
    let ts = time.time_scales_or_error()?;
    let pos = apparent_geocentric(target_naif, &ts, source)?;
    geocentric_ecliptic(pos, &ts)
}

pub(crate) fn apparent_km(
    source: EphemerisSource<'_>,
    target_naif: i32,
    time: UtcInstant,
) -> Result<[f64; 3], AlmanacError> {
    let pos_m = apparent_geocentric(target_naif, &time.time_scales_or_error()?, source)?;
    Ok([pos_m[0] * 1.0e-3, pos_m[1] * 1.0e-3, pos_m[2] * 1.0e-3])
}

pub(crate) fn checked_normalize_jd_split(
    whole: f64,
    fraction: f64,
    field: &'static str,
) -> Result<JulianDateSplit, AlmanacError> {
    if !whole.is_finite() || !fraction.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "must be finite",
        });
    }
    let whole_int = whole.floor();
    let whole_frac = whole - whole_int;
    if !whole_int.is_finite() || !whole_frac.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "must be finite",
        });
    }
    let rem = whole_frac + fraction;
    let carry = rem.floor();
    if !rem.is_finite() || !carry.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "must be finite",
        });
    }
    let mut jd_whole = whole_int + carry;
    if !jd_whole.is_finite() || (jd_whole - whole_int) != carry || (jd_whole - carry) != whole_int {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "out of range",
        });
    }
    let mut frac = rem - carry;
    if frac >= 1.0 {
        let next = jd_whole + 1.0;
        if !next.is_finite() || (next - jd_whole) != 1.0 {
            return Err(AlmanacError::InvalidInput {
                field,
                reason: "out of range",
            });
        }
        jd_whole = next;
        frac -= 1.0;
    } else if frac < 0.0 {
        let prev = jd_whole - 1.0;
        if !prev.is_finite() || (jd_whole - prev) != 1.0 {
            return Err(AlmanacError::InvalidInput {
                field,
                reason: "out of range",
            });
        }
        jd_whole = prev;
        frac += 1.0;
    }
    if (jd_whole + 1.0) - jd_whole != 1.0 || jd_whole - (jd_whole - 1.0) != 1.0 {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "out of range",
        });
    }
    let normalized = JulianDateSplit {
        jd_whole: jd_whole + 0.0,
        fraction: frac + 0.0,
    };
    if !normalized.jd_whole.is_finite()
        || !normalized.fraction.is_finite()
        || !normalized.to_jd().is_finite()
    {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "must be finite",
        });
    }
    Ok(normalized)
}

pub(crate) fn validate_jd_split(
    jd: JulianDateSplit,
    field: &'static str,
) -> Result<JulianDateSplit, AlmanacError> {
    if !jd.jd_whole.is_finite() || !jd.fraction.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "must be finite",
        });
    }
    if !(-1.0..=1.0).contains(&jd.fraction) {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "fraction must be within [-1, 1]",
        });
    }
    if jd.jd_whole.abs() > MAX_ALMANAC_JD_ABS + 2.0 {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "out of range",
        });
    }
    let normalized = checked_normalize_jd_split(jd.jd_whole, jd.fraction, field)?;
    let in_domain = normalized.jd_whole >= -MAX_ALMANAC_JD_ABS
        && (normalized.jd_whole < MAX_ALMANAC_JD_ABS
            || (normalized.jd_whole == MAX_ALMANAC_JD_ABS && normalized.fraction == 0.0));
    if !in_domain {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "out of range",
        });
    }
    Ok(normalized)
}

pub(crate) fn tt_split_to_tdb_split(
    tt: JulianDateSplit,
    field: &'static str,
) -> Result<JulianDateSplit, AlmanacError> {
    let centuries = (tt.jd_whole - J2000_JD + tt.fraction) / DAYS_PER_JULIAN_CENTURY;
    if !centuries.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "must be finite",
        });
    }
    let delta_days = tdb_minus_tt_series(centuries) / SECONDS_PER_DAY;
    if !delta_days.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "must be finite",
        });
    }
    checked_normalize_jd_split(tt.jd_whole, tt.fraction + delta_days, field)
}

pub(crate) fn tdb_split_to_tt_split(
    tdb: JulianDateSplit,
    field: &'static str,
) -> Result<JulianDateSplit, AlmanacError> {
    let mut tt = tdb;
    for _ in 0..3 {
        let centuries = (tt.jd_whole - J2000_JD + tt.fraction) / DAYS_PER_JULIAN_CENTURY;
        if !centuries.is_finite() {
            return Err(AlmanacError::InvalidInput {
                field,
                reason: "must be finite",
            });
        }
        let delta_days = tdb_minus_tt_series(centuries) / SECONDS_PER_DAY;
        if !delta_days.is_finite() {
            return Err(AlmanacError::InvalidInput {
                field,
                reason: "must be finite",
            });
        }
        tt = checked_normalize_jd_split(tdb.jd_whole, tdb.fraction - delta_days, field)?;
    }
    Ok(tt)
}

pub(crate) fn to_tt_split(
    jd: JulianDateSplit,
    scale: AlmanacTimeScale,
    field: &'static str,
) -> Result<JulianDateSplit, AlmanacError> {
    match scale {
        AlmanacTimeScale::Tt => Ok(jd),
        AlmanacTimeScale::Tdb => tdb_split_to_tt_split(jd, field),
    }
}

pub(crate) fn from_tt_split(
    tt: JulianDateSplit,
    scale: AlmanacTimeScale,
    field: &'static str,
) -> Result<JulianDateSplit, AlmanacError> {
    match scale {
        AlmanacTimeScale::Tt => Ok(tt),
        AlmanacTimeScale::Tdb => tt_split_to_tdb_split(tt, field),
    }
}

pub(crate) fn cmp_jd_split(a: JulianDateSplit, b: JulianDateSplit) -> Ordering {
    let delta = (a.jd_whole - b.jd_whole) + (a.fraction - b.fraction);
    delta.total_cmp(&0.0)
}

pub(crate) fn clamp_jd_split(
    value: JulianDateSplit,
    start: JulianDateSplit,
    end: JulianDateSplit,
) -> JulianDateSplit {
    if cmp_jd_split(value, start) == Ordering::Less {
        start
    } else if cmp_jd_split(value, end) == Ordering::Greater {
        end
    } else {
        value
    }
}

pub(crate) fn offset_jd_split_seconds(
    base: JulianDateSplit,
    offset_seconds: f64,
) -> Result<JulianDateSplit, AlmanacError> {
    if !offset_seconds.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field: "time_window",
            reason: "must be finite",
        });
    }
    let days = offset_seconds / SECONDS_PER_DAY;
    let whole_days = days.floor();
    let frac_days = days - whole_days;
    let shifted_whole = base.jd_whole + whole_days;
    if !shifted_whole.is_finite()
        || (shifted_whole - base.jd_whole) != whole_days
        || (shifted_whole - whole_days) != base.jd_whole
    {
        return Err(AlmanacError::InvalidInput {
            field: "time_window",
            reason: "out of range",
        });
    }
    checked_normalize_jd_split(shifted_whole, base.fraction + frac_days, "time_window")
}

pub(crate) fn jd_split_seconds_between(
    start: JulianDateSplit,
    end: JulianDateSplit,
) -> Result<f64, AlmanacError> {
    let span =
        ((end.jd_whole - start.jd_whole) + (end.fraction - start.fraction)) * SECONDS_PER_DAY;
    if !span.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field: "time_window",
            reason: "must be finite",
        });
    }
    Ok(span)
}

pub(crate) fn validate_jd_window(
    source: EphemerisSource<'_>,
    scale: AlmanacTimeScale,
    start: JulianDateSplit,
    end: JulianDateSplit,
) -> Result<
    (
        JulianDateSplit,
        JulianDateSplit,
        JulianDateSplit,
        JulianDateSplit,
    ),
    AlmanacError,
> {
    let start_norm = validate_jd_split(start, "start")?;
    let end_norm = validate_jd_split(end, "end")?;
    let span_seconds = jd_split_seconds_between(start_norm, end_norm)?;
    if span_seconds < 0.0 {
        return Err(AlmanacError::Finder(EventFinderError::InvalidInput {
            field: "time_window",
            reason: "end must be >= start",
        }));
    }
    let start_tt = to_tt_split(start_norm, scale, "start")?;
    let end_tt = to_tt_split(end_norm, scale, "end")?;
    validate_source_span(source, start_tt, "start")?;
    validate_source_span(source, end_tt, "end")?;
    // Ensure the TT endpoints remain finite and ordered.
    let tt_span_seconds = jd_split_seconds_between(start_tt, end_tt)?;
    if tt_span_seconds < 0.0 {
        return Err(AlmanacError::InvalidInput {
            field: "time_window",
            reason: "TT endpoints are not ordered",
        });
    }
    Ok((start_norm, end_norm, start_tt, end_tt))
}

pub(crate) fn time_scales_from_tt_split(tt: JulianDateSplit) -> Result<TimeScales, AlmanacError> {
    let centuries = (tt.jd_whole - J2000_JD + tt.fraction) / DAYS_PER_JULIAN_CENTURY;
    if !centuries.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field: "julian_date",
            reason: "must be finite",
        });
    }
    let tdb_fraction = tt.fraction + tdb_minus_tt_series(centuries) / SECONDS_PER_DAY;
    let jd_tt = tt.jd_whole + tt.fraction;
    let jd_tdb = tt.jd_whole + tdb_fraction;
    if !tdb_fraction.is_finite() || !jd_tt.is_finite() || !jd_tdb.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field: "julian_date",
            reason: "must be finite",
        });
    }
    Ok(TimeScales {
        jd_whole: tt.jd_whole,
        ut1_fraction: tt.fraction,
        tt_fraction: tt.fraction,
        tdb_fraction,
        jd_ut1: jd_tt,
        jd_tt,
        jd_tdb,
        ut1_degraded: None,
    })
}

pub(crate) fn body_ecliptic_tt(
    source: EphemerisSource<'_>,
    target_naif: i32,
    tt: JulianDateSplit,
) -> Result<EclipticLonLat, AlmanacError> {
    let ts = time_scales_from_tt_split(tt)?;
    let pos = apparent_geocentric(target_naif, &ts, source)?;
    geocentric_ecliptic(pos, &ts)
}

pub(crate) fn apparent_km_tt(
    source: EphemerisSource<'_>,
    target_naif: i32,
    tt: JulianDateSplit,
) -> Result<[f64; 3], AlmanacError> {
    let ts = time_scales_from_tt_split(tt)?;
    let pos_m = apparent_geocentric(target_naif, &ts, source)?;
    Ok([pos_m[0] * 1.0e-3, pos_m[1] * 1.0e-3, pos_m[2] * 1.0e-3])
}

pub(crate) fn event_finder_tt(
    start_tt: JulianDateSplit,
    end_tt: JulianDateSplit,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<EventFinder, AlmanacError> {
    EventFinder::new(
        0.0,
        jd_split_seconds_between(start_tt, end_tt)?,
        step_seconds,
        time_tolerance_seconds,
    )
    .map_err(AlmanacError::Finder)
}

pub(crate) fn find_angle_crossing_times_tt<F>(
    start_tt: JulianDateSplit,
    end_tt: JulianDateSplit,
    step_seconds: f64,
    time_tolerance_seconds: f64,
    target_deg: f64,
    angle_fn: F,
) -> Result<Vec<JulianDateSplit>, AlmanacError>
where
    F: Fn(JulianDateSplit) -> Result<f64, AlmanacError>,
{
    let finder = event_finder_tt(start_tt, end_tt, step_seconds, time_tolerance_seconds)?;
    let latch = RefCell::new(None);
    let crossings = finder
        .find_crossings(
            |offset_seconds| {
                latch_scalar(&latch, || {
                    let time = offset_jd_split_seconds(start_tt, offset_seconds)?;
                    let angle = angle_fn(time)?;
                    Ok(libm::sin((angle - target_deg).to_radians()))
                })
            },
            0.0,
        )
        .map_err(|error| latched_or_finder(error, &latch))?;

    let mut times = Vec::new();
    for crossing in crossings {
        let time = offset_jd_split_seconds(start_tt, crossing.time_seconds)?;
        let angle = angle_fn(time)?;
        if libm::cos((angle - target_deg).to_radians()) > 0.0 {
            times.push(time);
        }
    }
    Ok(times)
}

pub(crate) fn find_angle_crossing_times<F>(
    start: UtcInstant,
    end: UtcInstant,
    step_seconds: f64,
    time_tolerance_seconds: f64,
    target_deg: f64,
    angle_fn: F,
) -> Result<Vec<UtcInstant>, AlmanacError>
where
    F: Fn(UtcInstant) -> Result<f64, AlmanacError>,
{
    let finder = event_finder(start, end, step_seconds, time_tolerance_seconds)?;
    let latch = RefCell::new(None);
    let crossings = finder
        .find_crossings(
            |offset_seconds| {
                latch_scalar(&latch, || {
                    let time = instant_at_offset_seconds(start, offset_seconds);
                    let angle = angle_fn(time)?;
                    Ok(libm::sin((angle - target_deg).to_radians()))
                })
            },
            0.0,
        )
        .map_err(|error| latched_or_finder(error, &latch))?;

    let mut times = Vec::new();
    for crossing in crossings {
        let time = instant_at_offset_seconds(start, crossing.time_seconds);
        let angle = angle_fn(time)?;
        if libm::cos((angle - target_deg).to_radians()) > 0.0 {
            times.push(time);
        }
    }
    Ok(times)
}

pub(crate) fn latch_scalar<F>(latch: &RefCell<Option<AlmanacError>>, f: F) -> f64
where
    F: FnOnce() -> Result<f64, AlmanacError>,
{
    match f() {
        Ok(value) if value.is_finite() => value,
        Ok(_) => {
            latch_error(
                latch,
                AlmanacError::InvalidInput {
                    field: "predicate",
                    reason: "not finite",
                },
            );
            f64::NAN
        }
        Err(error) => {
            latch_error(latch, error);
            f64::NAN
        }
    }
}

pub(crate) fn latched_or_finder(
    error: EventFinderError,
    latch: &RefCell<Option<AlmanacError>>,
) -> AlmanacError {
    latch
        .borrow()
        .clone()
        .unwrap_or(AlmanacError::Finder(error))
}

pub(crate) fn latch_error(latch: &RefCell<Option<AlmanacError>>, error: AlmanacError) {
    if latch.borrow().is_none() {
        *latch.borrow_mut() = Some(error);
    }
}

pub(crate) fn crossing_time(start: UtcInstant, crossing: CrossingEvent) -> UtcInstant {
    instant_at_offset_seconds(start, crossing.time_seconds)
}

pub(crate) fn planet_naif(planet: Planet) -> i32 {
    match planet {
        Planet::Mercury => 1,
        Planet::Venus => 2,
        Planet::Mars => 4,
        Planet::Jupiter => 5,
        Planet::Saturn => 6,
        Planet::Uranus => 7,
        Planet::Neptune => 8,
    }
}

pub(crate) fn transit_body_naif(body: TransitBody) -> i32 {
    match body {
        TransitBody::Sun => NAIF_SUN,
        TransitBody::Moon => NAIF_MOON,
        TransitBody::Planet(planet) => planet_naif(planet),
    }
}

pub(crate) fn is_inferior(planet: Planet) -> bool {
    matches!(planet, Planet::Mercury | Planet::Venus)
}

pub(crate) fn wrap360(degrees: f64) -> f64 {
    degrees.rem_euclid(360.0)
}

pub(crate) fn angular_separation_rad(a: [f64; 3], b: [f64; 3]) -> Result<f64, AlmanacError> {
    let norms = norm3(a) * norm3(b);
    let cosine = dot3(a, b) / norms;
    if norms.is_finite() && norms > 0.0 && cosine.is_finite() {
        return Ok(libm::acos(cosine.clamp(-1.0, 1.0)));
    }
    scaled_vector_angle(a, b).ok_or(AlmanacError::InvalidInput {
        field: "eclipse directions",
        reason: "directions must be finite and nonzero",
    })
}

pub(crate) fn norm_checked(vector: [f64; 3], field: &'static str) -> Result<f64, AlmanacError> {
    if vector.iter().any(|value| !value.is_finite()) {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "components must be finite",
        });
    }
    let norm = norm3(vector);
    if !norm.is_finite() {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "norm must be finite",
        });
    }
    if norm == 0.0 {
        return Err(AlmanacError::InvalidInput {
            field,
            reason: "degenerate",
        });
    }
    Ok(norm)
}

pub(crate) fn map_field_error(error: validate::FieldError) -> AlmanacError {
    AlmanacError::InvalidInput {
        field: error.field(),
        reason: error.reason(),
    }
}

fn map_frame_input(error: FrameTransformError) -> AlmanacError {
    AlmanacError::from(error)
}
