//! Time, frames, geodesics, geometry of satellites and the troposphere.

use serde_json::{json, Value};
use sidereon_core::astro::almanac::{
    seasons, EphemerisSource, SeasonKind, DEFAULT_STEP_SECONDS, DEFAULT_TIME_TOLERANCE_SECONDS,
};
use sidereon_core::astro::conjunction::{
    collision_probability, ConjunctionError, ConjunctionState, PcMethod,
};
use sidereon_core::astro::constants::MU_EARTH;
use sidereon_core::astro::covariance::RtnFrameError;
use sidereon_core::astro::doppler::{doppler_shift, DopplerError};
use sidereon_core::astro::elements::{coe2rv, rv2coe, ClassicalElements, ElementsError};
use sidereon_core::astro::events::eclipse;
use sidereon_core::astro::frames::transforms::{
    gcrs_to_itrs_compute, greenwich_apparent_sidereal_time_radians,
    greenwich_mean_sidereal_time_radians, itrs_to_gcrs_compute, teme_to_gcrs_compute,
    FrameTransformError, TemeStateKm,
};
use sidereon_core::astro::passes::UtcInstant;
use sidereon_core::astro::relative::relative_state;
use sidereon_core::astro::time::{
    instant_from_gnss_week_tow, instant_to_gnss_week_tow, timescale_offset_at_s,
    timescale_offset_s, CoverageError, GnssWeekTow, Instant, Iso8601Error, Iso8601Options,
    TimeConversionError, TimeOffsetError, TimeScales,
};
use sidereon_core::astro::CartesianState;
use sidereon_core::atmosphere::{tropo_slant, tropo_zenith, Met, TropoModel};
use sidereon_core::combinations::ionosphere_free;
use sidereon_core::constants::DEG_TO_RAD;
use sidereon_core::dop::{dop, DopError, LineOfSight};
use sidereon_core::frame::{geodetic_to_itrf, itrf_to_geodetic};
use sidereon_core::geodesic::{geodesic_direct, geodesic_inverse, GeodesicError};
use sidereon_core::geoid::egm96_undulation;
use sidereon_core::{ItrfPositionM, Wgs84Geodetic};

use crate::products::engine_refusal;
use crate::support::{
    all_bits, bits, number, time_scale, Civil, Members, Outcome, Refusal, Values,
};

pub fn run(call: &str, input: &Members<'_>, options: &Members<'_>) -> Option<Outcome> {
    Some(match call {
        "almanac.seasons" => find_seasons(input, options),
        "time.scale_offset" => scale_offset(input),
        "time.scales" => scales(input),
        "time.to_gnss_week" => to_gnss_week(input),
        "time.from_gnss_week" => from_gnss_week(input),
        "time.parse_iso8601" => parse_iso8601(input, options),
        "time.format_iso8601" => format_iso8601(input),
        "time.j2000_seconds" => j2000_seconds(input),
        "frames.teme_to_gcrs" => teme_to_gcrs(input),
        "frames.gcrs_to_itrs" => gcrs_to_itrs(input),
        "frames.itrs_to_gcrs" => itrs_to_gcrs(input),
        "frames.sidereal_time" => sidereal_time(input),
        "geodetic.to_itrf" => to_itrf(input),
        "geodetic.from_itrf" => from_itrf(input),
        "geodesic.inverse" => inverse(input),
        "geodesic.direct" => direct(input),
        "geoid.undulation" => undulation(input),
        "dop.from_line_of_sight" => dop_from_lines(input),
        "troposphere.zenith_delay" => zenith_delay(input),
        "troposphere.slant_delay" => slant_delay(input),
        "combinations.ionosphere_free" => combine(input),
        "elements.from_state" => from_state(input, options),
        "elements.to_state" => to_state(input, options),
        "conjunction.collision_probability" => probability(input, options),
        "events.eclipse_status" => eclipse_status(input),
        "relative.state" => relative(input),
        "doppler.range_rate" => range_rate(input),
        _ => return None,
    })
}

fn values<const N: usize>(rows: [(&str, Value); N]) -> Values {
    rows.into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

/// A position on the ellipsoid, stated in degrees; the height is 0 unless the call takes one.
pub fn geodetic(input: &Members<'_>, height_m: f64) -> Result<Wgs84Geodetic, Refusal> {
    let degrees = [input.f64("latitude_deg")?, input.f64("longitude_deg")?];
    Wgs84Geodetic::new(degrees[0] * DEG_TO_RAD, degrees[1] * DEG_TO_RAD, height_m)
        .map_err(|error| Refusal::new("invalid_input", format!("{error:?}")))
}

fn conversion_refusal(field: &str, error: TimeConversionError) -> Refusal {
    Refusal::input(field, error)
}

fn civil_values(time: Instant) -> Outcome {
    let civil = time
        .to_calendar()
        .map_err(|error| conversion_refusal("time", error))?;
    Ok(values([
        (
            "civil",
            json!([civil.year, civil.month, civil.day, civil.hour, civil.minute]),
        ),
        ("second", bits(civil.second)),
    ]))
}

fn find_seasons(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let instant = |name| input.unix_us(name).map(UtcInstant::from_unix_microseconds);
    let events = seasons(
        EphemerisSource::Analytic,
        instant("start")?,
        instant("end")?,
        options.try_f64("step_s").unwrap_or(DEFAULT_STEP_SECONDS),
        options
            .try_f64("time_tolerance_s")
            .unwrap_or(DEFAULT_TIME_TOLERANCE_SECONDS),
    )
    .map_err(|error| Refusal::new("invalid_input", error))?;
    let kind = |kind| match kind {
        SeasonKind::MarchEquinox => "march_equinox",
        SeasonKind::JuneSolstice => "june_solstice",
        SeasonKind::SeptemberEquinox => "september_equinox",
        SeasonKind::DecemberSolstice => "december_solstice",
        _ => panic!("no name for {kind:?}"),
    };
    let kinds: Vec<_> = events.iter().map(|event| kind(event.kind)).collect();
    let times: Vec<_> = events
        .iter()
        .map(|event| event.time.unix_microseconds())
        .collect();
    Ok(Values::from_iter([
        ("kinds".to_string(), json!(kinds)),
        ("times_unix_us".to_string(), json!(times)),
    ]))
}

fn scale_offset(input: &Members<'_>) -> Outcome {
    let from = time_scale(input.str("from")?);
    let to = time_scale(input.str("to")?);
    match input.try_f64("utc_julian_date") {
        Some(date) => timescale_offset_at_s(from, to, date),
        None => timescale_offset_s(from, to),
    }
    .map(|offset| values([("offset_s", bits(offset))]))
    .map_err(|error| match error {
        TimeOffsetError::EpochRequired(_) | TimeOffsetError::NonFiniteEpoch(_) => {
            Refusal::input("utc_julian_date", error)
        }
        TimeOffsetError::Unsupported(_) => Refusal::new("unsupported", error),
    })
}

/// The scales of the UTC calendar time `time`.
fn time_scales(input: &Members<'_>) -> Result<TimeScales, Refusal> {
    let map = input.need("time")?.as_object();
    let time = Members::new("time", map);
    assert_eq!(time.str("scale")?, "UTC", "the time is in UTC");
    let civil = Civil::read(&time)?;
    time.finish();
    TimeScales::from_utc(
        civil.year,
        i32::from(civil.month),
        i32::from(civil.day),
        i32::from(civil.hour),
        i32::from(civil.minute),
        civil.second,
    )
    .map_err(|error| match error {
        CoverageError::InvalidInput { .. } => Refusal::input("time", error),
        CoverageError::OutsideCoverage(_) => Refusal::new("unsupported", error),
    })
}

fn scales(input: &Members<'_>) -> Outcome {
    let scales = time_scales(input)?;
    Ok(values([
        ("jd_whole", bits(scales.jd_whole)),
        ("ut1_fraction", bits(scales.ut1_fraction)),
        ("tt_fraction", bits(scales.tt_fraction)),
        ("tdb_fraction", bits(scales.tdb_fraction)),
        ("ut1_in_table", json!(scales.ut1_degraded.is_none())),
    ]))
}

fn to_gnss_week(input: &Members<'_>) -> Outcome {
    let week = instant_to_gnss_week_tow(input.instant("time")?)
        .map_err(|error| conversion_refusal("time", error))?;
    Ok(values([
        ("week", json!(week.week)),
        ("time_of_week_s", bits(week.tow_s)),
    ]))
}

fn from_gnss_week(input: &Members<'_>) -> Outcome {
    let week = u32::try_from(input.i64("week")?).map_err(|error| Refusal::input("week", error))?;
    let scale = time_scale(input.str("scale")?);
    let stated = GnssWeekTow::new(scale, week, input.f64("time_of_week_s")?)
        .map_err(|error| Refusal::input("time_of_week_s", error))?;
    civil_values(
        instant_from_gnss_week_tow(stated).map_err(|error| match error {
            TimeConversionError::NotFinite { field: "tow_s" }
            | TimeConversionError::OutOfRange { field: "tow_s", .. } => {
                Refusal::input("time_of_week_s", error)
            }
            _ => Refusal::input("scale", error),
        })?,
    )
}

fn parse_iso8601(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let mut read = Iso8601Options::default();
    if let Some(required) = options.try_bool("require_utc_designator") {
        read.require_utc_designator = required;
    }
    let time = Instant::parse_iso8601(input.str("text")?, time_scale(input.str("scale")?), read)
        .map_err(|error| Refusal::new("parse", error))?;
    civil_values(time)
}

fn format_iso8601(input: &Members<'_>) -> Outcome {
    let digits = u8::try_from(input.i64("fractional_digits")?)
        .map_err(|error| Refusal::input("fractional_digits", error))?;
    input
        .instant("time")?
        .to_iso8601(digits)
        .map(|text| values([("text", json!(text))]))
        .map_err(|error| match error {
            Iso8601Error::InvalidPrecision { .. } => Refusal::input("fractional_digits", error),
            _ => Refusal::input("time", error),
        })
}

fn j2000_seconds(input: &Members<'_>) -> Outcome {
    input
        .instant("time")?
        .to_j2000_seconds()
        .map(|seconds| values([("j2000_s", bits(seconds))]))
        .map_err(|error| conversion_refusal("time", error))
}

fn frame_refusal(error: FrameTransformError) -> Refusal {
    match &error {
        FrameTransformError::InvalidInput { field, .. } => {
            let field = match *field {
                "gcrs_position_km" | "itrs_position_km" => "position_km",
                other => other,
            };
            Refusal::input(field, error)
        }
        FrameTransformError::Ut1OutsideCoverage { .. } => Refusal::new("unsupported", error),
    }
}

/// Every case states which of the two arithmetics it means.
fn skyfield_arithmetic(input: &Members<'_>) -> Result<bool, Refusal> {
    input.need("skyfield_arithmetic")?;
    Ok(input
        .try_bool("skyfield_arithmetic")
        .expect("a stated member"))
}

fn teme_to_gcrs(input: &Members<'_>) -> Outcome {
    let state = TemeStateKm {
        position_km: input.array("position_km")?,
        velocity_km_s: input.array("velocity_km_s")?,
    };
    let (position, velocity) =
        teme_to_gcrs_compute(&state, &time_scales(input)?, skyfield_arithmetic(input)?)
            .map_err(frame_refusal)?;
    Ok(values([
        ("position_km", all_bits(&<[f64; 3]>::from(position))),
        ("velocity_km_s", all_bits(&<[f64; 3]>::from(velocity))),
    ]))
}

fn position(result: Result<(f64, f64, f64), FrameTransformError>) -> Outcome {
    let (x, y, z) = result.map_err(frame_refusal)?;
    Ok(values([("position_km", all_bits(&[x, y, z]))]))
}

fn gcrs_to_itrs(input: &Members<'_>) -> Outcome {
    let [x, y, z] = input.array("position_km")?;
    let skyfield = skyfield_arithmetic(input)?;
    position(gcrs_to_itrs_compute(
        x,
        y,
        z,
        &time_scales(input)?,
        skyfield,
    ))
}

fn itrs_to_gcrs(input: &Members<'_>) -> Outcome {
    let [x, y, z] = input.array("position_km")?;
    position(itrs_to_gcrs_compute(x, y, z, &time_scales(input)?))
}

fn sidereal_time(input: &Members<'_>) -> Outcome {
    let scales = time_scales(input)?;
    Ok(values([
        (
            "mean_rad",
            bits(greenwich_mean_sidereal_time_radians(&scales).map_err(frame_refusal)?),
        ),
        (
            "apparent_rad",
            bits(greenwich_apparent_sidereal_time_radians(&scales).map_err(frame_refusal)?),
        ),
    ]))
}

fn to_itrf(input: &Members<'_>) -> Outcome {
    let point = Wgs84Geodetic::new(
        input.f64("latitude_rad")?,
        input.f64("longitude_rad")?,
        input.f64("height_m")?,
    )
    .map_err(|error| Refusal::new("invalid_input", format!("{error:?}")))?;
    let position = geodetic_to_itrf(point).map_err(frame_refusal)?;
    Ok(values([("position_m", all_bits(&position.as_array()))]))
}

fn from_itrf(input: &Members<'_>) -> Outcome {
    let [x, y, z] = input.array("position_m")?;
    let position = ItrfPositionM::new(x, y, z)
        .map_err(|error| Refusal::input("position_m", format!("{error:?}")))?;
    let point = itrf_to_geodetic(position).map_err(frame_refusal)?;
    Ok(values([
        ("latitude_rad", bits(point.lat_rad)),
        ("longitude_rad", bits(point.lon_rad)),
        ("height_m", bits(point.height_m)),
    ]))
}

fn geodesic_refusal(error: GeodesicError) -> Refusal {
    let GeodesicError::InvalidInput { field, .. } = &error;
    let field = match *field {
        "lat1_deg" => "latitude_1_deg",
        "lon1_deg" => "longitude_1_deg",
        "lat2_deg" => "latitude_2_deg",
        "lon2_deg" => "longitude_2_deg",
        "azi1_deg" => "azimuth_1_deg",
        "s12_m" => "distance_m",
        other => other,
    };
    Refusal::input(field, error)
}

fn inverse(input: &Members<'_>) -> Outcome {
    let (distance, first, second) = geodesic_inverse(
        input.f64("latitude_1_deg")?,
        input.f64("longitude_1_deg")?,
        input.f64("latitude_2_deg")?,
        input.f64("longitude_2_deg")?,
    )
    .map_err(geodesic_refusal)?;
    Ok(values([
        ("distance_m", bits(distance)),
        ("azimuth_1_deg", bits(first)),
        ("azimuth_2_deg", bits(second)),
    ]))
}

fn direct(input: &Members<'_>) -> Outcome {
    let (latitude, longitude, azimuth) = geodesic_direct(
        input.f64("latitude_1_deg")?,
        input.f64("longitude_1_deg")?,
        input.f64("azimuth_1_deg")?,
        input.f64("distance_m")?,
    )
    .map_err(geodesic_refusal)?;
    Ok(values([
        ("latitude_2_deg", bits(latitude)),
        ("longitude_2_deg", bits(longitude)),
        ("azimuth_2_deg", bits(azimuth)),
    ]))
}

fn undulation(input: &Members<'_>) -> Outcome {
    let height = egm96_undulation(input.f64("latitude_rad")?, input.f64("longitude_rad")?);
    Ok(values([("undulation_m", bits(height))]))
}

fn dop_from_lines(input: &Members<'_>) -> Outcome {
    let lines: Vec<LineOfSight> = input
        .list("lines_of_sight")?
        .iter()
        .map(|row| {
            let row = row.as_array().expect("a row");
            let cell = |i: usize| number(&row[i]).expect("a number");
            LineOfSight::new(cell(0), cell(1), cell(2))
        })
        .collect();
    let weights = input.numbers("weights")?;
    let dop = dop(&lines, &weights, geodetic(input, 0.0)?).map_err(|error| match &error {
        DopError::InvalidInput { field, .. } => {
            let field = if *field == "los" {
                "lines_of_sight"
            } else {
                field
            };
            Refusal::input(field, error)
        }
        DopError::TooFewSatellites | DopError::Singular => Refusal::new("no_solution", error),
    })?;
    Ok(values([
        ("gdop", bits(dop.gdop)),
        ("pdop", bits(dop.pdop)),
        ("hdop", bits(dop.hdop)),
        ("vdop", bits(dop.vdop)),
        ("tdop", bits(dop.tdop)),
    ]))
}

fn weather(input: &Members<'_>) -> Result<Met, Refusal> {
    Ok(Met {
        pressure_hpa: input.f64("pressure_hpa")?,
        temperature_k: input.f64("temperature_k")?,
        relative_humidity: input.f64("relative_humidity")?,
    })
}

fn zenith_delay(input: &Members<'_>) -> Outcome {
    let receiver = geodetic(input, input.f64("height_m")?)?;
    let delay = tropo_zenith(TropoModel::Saastamoinen, receiver, weather(input)?)
        .map_err(engine_refusal)?;
    Ok(values([
        ("dry_m", bits(delay.dry_m)),
        ("wet_m", bits(delay.wet_m)),
    ]))
}

fn slant_delay(input: &Members<'_>) -> Outcome {
    let receiver = geodetic(input, input.f64("height_m")?)?;
    tropo_slant(
        input.f64("elevation_deg")? * DEG_TO_RAD,
        receiver,
        weather(input)?,
        input.instant("time")?,
    )
    .map(|delay| values([("delay_m", bits(delay))]))
    .map_err(engine_refusal)
}

fn combine(input: &Members<'_>) -> Outcome {
    ionosphere_free(
        input.f64("observation_1_m")?,
        input.f64("observation_2_m")?,
        input.f64("frequency_1_hz")?,
        input.f64("frequency_2_hz")?,
    )
    .map(|range| values([("combined_m", bits(range))]))
    .map_err(|error| Refusal::new("invalid_input", error))
}

fn elements_refusal(error: ElementsError) -> Refusal {
    Refusal::new("invalid_input", error)
}

fn from_state(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let elements = rv2coe(
        input.array("position_km")?,
        input.array("velocity_km_s")?,
        options.try_f64("mu_km3_s2").unwrap_or(MU_EARTH),
    )
    .map_err(elements_refusal)?;
    Ok(values([
        ("semi_latus_rectum_km", bits(elements.p)),
        ("semi_major_axis_km", bits(elements.a)),
        ("eccentricity", bits(elements.ecc)),
        ("inclination_rad", bits(elements.incl)),
        ("right_ascension_rad", bits(elements.raan)),
        ("argument_of_perigee_rad", bits(elements.argp)),
        ("true_anomaly_rad", bits(elements.nu)),
    ]))
}

fn to_state(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let elements = ClassicalElements::new(
        input.f64("semi_latus_rectum_km")?,
        input.f64("eccentricity")?,
        input.f64("inclination_rad")?,
        input.f64("right_ascension_rad")?,
        input.f64("argument_of_perigee_rad")?,
        input.f64("true_anomaly_rad")?,
    );
    let (position, velocity) = coe2rv(&elements, options.try_f64("mu_km3_s2").unwrap_or(MU_EARTH))
        .map_err(elements_refusal)?;
    Ok(values([
        ("position_km", all_bits(&position)),
        ("velocity_km_s", all_bits(&velocity)),
    ]))
}

fn object(input: &Members<'_>, name: &str) -> Result<ConjunctionState, Refusal> {
    let stated = input
        .try_object(name)
        .ok_or_else(|| Refusal::input(name, "not stated"))?;
    let mut covariance = [[0.0; 3]; 3];
    for (row, cells) in covariance.iter_mut().zip(stated.list("covariance_km2")?) {
        for (cell, value) in row.iter_mut().zip(cells.as_array().expect("a row")) {
            *cell = number(value).expect("a number");
        }
    }
    let object = ConjunctionState {
        position_km: stated.array("position_km")?,
        velocity_km_s: stated.array("velocity_km_s")?,
        covariance_km2: covariance,
    };
    stated.finish();
    Ok(object)
}

fn probability(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let method = match options.try_str("method") {
        None => PcMethod::default(),
        Some("alfano_2005") => PcMethod::Alfano2005,
        Some("foster_numerical") => PcMethod::FosterNumerical,
        Some("foster_equal_area") => PcMethod::FosterEqualArea,
        Some(method) => panic!("unknown method {method}"),
    };
    let found = collision_probability(
        &object(input, "object_1")?,
        &object(input, "object_2")?,
        input.f64("hard_body_radius_km")?,
        method,
    )
    .map_err(|error| match &error {
        ConjunctionError::NonFinite { field } | ConjunctionError::NotPositive { field } => {
            Refusal::input(*field, error)
        }
        ConjunctionError::UndefinedFrame => Refusal::new("no_solution", error),
    })?;
    Ok(values([
        ("probability", bits(found.pc)),
        ("miss_distance_km", bits(found.miss_km)),
        ("relative_speed_km_s", bits(found.relative_speed_km_s)),
    ]))
}

fn eclipse_status(input: &Members<'_>) -> Outcome {
    let satellite = input.array("satellite_position_km")?;
    let sun = input.array("sun_position_km")?;
    let refusal = |error| {
        let eclipse::EclipseError::InvalidInput { .. } = error;
        Refusal::new("invalid_input", error)
    };
    let status = match eclipse::status(satellite, sun).map_err(refusal)? {
        eclipse::EclipseStatus::Sunlit => "sunlit",
        eclipse::EclipseStatus::Penumbra => "penumbra",
        eclipse::EclipseStatus::Umbra => "umbra",
    };
    let fraction = eclipse::shadow_fraction(satellite, sun).map_err(refusal)?;
    Ok(values([
        ("status", json!(status)),
        ("shadow_fraction", bits(fraction)),
    ]))
}

fn relative(input: &Members<'_>) -> Outcome {
    let state = |name: &str| -> Result<CartesianState, Refusal> {
        let stated = input
            .try_object(name)
            .ok_or_else(|| Refusal::input(name, "not stated"))?;
        let state = CartesianState::new(
            0.0,
            stated.array("position_km")?,
            stated.array("velocity_km_s")?,
        );
        stated.finish();
        Ok(state)
    };
    let found = relative_state(&state("chief")?, &state("deputy")?).map_err(|error| {
        let field = match error {
            RtnFrameError::ZeroPosition | RtnFrameError::ParallelPositionVelocity => "chief",
            RtnFrameError::InvalidInput { field, .. } => field,
        };
        Refusal::input(field, error.message())
    })?;
    Ok(values([
        ("position_km", all_bits(&found.position_array())),
        ("velocity_km_s", all_bits(&found.velocity_array())),
    ]))
}

fn range_rate(input: &Members<'_>) -> Outcome {
    let station = input
        .try_object("station")
        .ok_or_else(|| Refusal::input("station", "not stated"))?;
    let shift = doppler_shift(
        input.array("position_km")?,
        input.array("velocity_km_s")?,
        station.f64("latitude_deg")?,
        station.f64("longitude_deg")?,
        station.f64("altitude_m")? / 1000.0,
        &time_scales(input)?,
        input.f64("frequency_hz")?,
    )
    .map_err(|DopplerError::FrameTransform(error)| frame_refusal(error))?;
    station.finish();
    Ok(values([
        ("range_rate_km_s", bits(shift.range_rate_km_s)),
        ("doppler_hz", bits(shift.doppler_hz)),
    ]))
}
