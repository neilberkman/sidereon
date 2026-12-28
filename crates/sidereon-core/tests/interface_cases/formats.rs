//! Messages and files: NMEA, RTCM, CCSDS orbit messages, element sets, RINEX and IONEX.

use serde_json::{json, Value};
use sidereon_core::astro::{cdm, oem, omm, opm, tle};
use sidereon_core::atmosphere::{
    ionex_slant_delay_with_policy, Ionex, IonexCoveragePolicy, IonexSlantPolicy,
};
use sidereon_core::constants::DEG_TO_RAD;
use sidereon_core::nmea::{
    parse_nmea, write_gga, Gga, GgaQuality, NmeaBody, NmeaCoordinate, NmeaError, NmeaTalker,
    NmeaTime,
};
use sidereon_core::rinex::observations::{pseudoranges, ObservationFile, SignalPolicy};
use sidereon_core::rinex::RinexClock;
use sidereon_core::rtcm::{decode_frame, Message};
use sidereon_core::{Error, GnssSystem};

use crate::geometry::geodetic;
use crate::products::engine_refusal;
use crate::support::{all_bits, bits, maybe_bits, Members, Outcome, Refusal, Values};

pub fn run(call: &str, input: &Members<'_>, options: &Members<'_>) -> Option<Outcome> {
    Some(match call {
        "nmea.read" => nmea_read(input),
        "nmea.write_gga" => nmea_write(input),
        "rtcm.decode_station" => rtcm_station(input),
        "oem.read" => oem_read(input),
        "opm.read" => opm_read(input),
        "cdm.read" => cdm_read(input),
        "omm.read" => omm_read(input),
        "tle.read" => tle_read(input),
        "rinex_obs.pseudoranges" => rinex_pseudoranges(input, options),
        "rinex_clock.value" => rinex_clock(input),
        "ionex.slant_delay" => ionex_slant(input, options),
        _ => return None,
    })
}

fn values<const N: usize>(rows: [(&str, Value); N]) -> Values {
    rows.into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

fn nmea_read(input: &Members<'_>) -> Outcome {
    let read = parse_nmea(&input.file("log")?);
    let fixes: Vec<&Gga> = read
        .value
        .sentences
        .iter()
        .filter_map(|sentence| match &sentence.body {
            NmeaBody::Gga(gga) => Some(gga),
            _ => None,
        })
        .collect();
    let degrees = |coordinate: fn(&Gga) -> Option<NmeaCoordinate>| -> Value {
        fixes
            .iter()
            .map(|gga| maybe_bits(coordinate(gga).map(|c| c.degrees_f64())))
            .collect()
    };
    Ok(values([
        ("sentence_count", json!(read.value.sentences.len())),
        ("skipped_count", json!(read.diagnostics.skips.len())),
        ("gga_latitude_deg", degrees(|gga| gga.latitude)),
        ("gga_longitude_deg", degrees(|gga| gga.longitude)),
        (
            "gga_altitude_m",
            fixes.iter().map(|g| maybe_bits(g.altitude_msl_m)).collect(),
        ),
        (
            "gga_quality",
            fixes
                .iter()
                .map(|gga| json!(gga.quality.map(GgaQuality::value)))
                .collect(),
        ),
        (
            "gga_satellites_used",
            fixes.iter().map(|gga| json!(gga.satellites_used)).collect(),
        ),
    ]))
}

fn nmea_refusal(field: &str, error: NmeaError) -> Refusal {
    Refusal::input(field, error)
}

fn nmea_write(input: &Members<'_>) -> Outcome {
    let coordinate = |name: &str, is_latitude: bool| {
        NmeaCoordinate::from_degrees(input.f64(name)?, is_latitude, 4)
            .map_err(|error| nmea_refusal(name, error))
    };
    let gga = Gga {
        time: Some(
            NmeaTime::from_seconds_of_day_floor_centis(input.f64("second_of_day")?)
                .map_err(|error| nmea_refusal("second_of_day", error))?,
        ),
        latitude: Some(coordinate("latitude_deg", true)?),
        longitude: Some(coordinate("longitude_deg", false)?),
        quality: Some(GgaQuality::GpsSps),
        satellites_used: Some(input.i64("satellites_used")? as u8),
        hdop: Some(input.f64("hdop")?),
        altitude_msl_m: Some(input.f64("altitude_m")?),
        geoid_separation_m: Some(input.f64("geoid_separation_m")?),
        differential_age_s: None,
        differential_station_id: None,
    };
    write_gga(NmeaTalker::parse(input.str("talker")?), &gga)
        .map(|text| values([("sentence", json!(text.trim_end()))]))
        .map_err(|error| Refusal::new("invalid_input", error))
}

fn hex_bytes(text: &str) -> Vec<u8> {
    text.as_bytes()
        .chunks(2)
        .map(|pair| {
            let pair = std::str::from_utf8(pair).expect("hex digits");
            u8::from_str_radix(pair, 16).expect("hex digits")
        })
        .collect()
}

fn rtcm_station(input: &Members<'_>) -> Outcome {
    let bytes = hex_bytes(input.str("frame_hex")?);
    let frame = decode_frame(&bytes).map_err(engine_refusal)?;
    let Message::StationCoordinates(station) =
        Message::decode(frame.body).map_err(engine_refusal)?
    else {
        return Err(Refusal::new("parse", "not a message 1005 or 1006"));
    };
    Ok(values([
        ("message_number", json!(station.message_number)),
        ("station_id", json!(station.reference_station_id)),
        (
            "position_m",
            all_bits(&[station.x_m(), station.y_m(), station.z_m()]),
        ),
        ("antenna_height_m", maybe_bits(station.antenna_height_m())),
    ]))
}

fn parse_error(error: impl std::fmt::Display) -> Refusal {
    Refusal::new("parse", error)
}

fn oem_read(input: &Members<'_>) -> Outcome {
    let read = oem::parse_kvn(&input.text("message")?).map_err(parse_error)?;
    let segment = read.segments.first().expect("one segment at least");
    let rows = |vector: fn(&oem::OemState) -> &[f64; 3]| -> Value {
        segment
            .states
            .iter()
            .map(|state| all_bits(vector(state)))
            .collect()
    };
    Ok(values([
        ("segment_count", json!(read.segments.len())),
        ("object_id", json!(segment.metadata.object_id)),
        ("ref_frame", json!(segment.metadata.ref_frame)),
        ("time_system", json!(segment.metadata.time_system)),
        (
            "epochs",
            segment.states.iter().map(|s| json!(s.epoch)).collect(),
        ),
        ("positions_km", rows(|state| &state.position_km)),
        ("velocities_km_s", rows(|state| &state.velocity_km_s)),
        ("covariance_count", json!(segment.covariances.len())),
    ]))
}

fn opm_read(input: &Members<'_>) -> Outcome {
    let read = opm::parse_kvn(&input.text("message")?).map_err(parse_error)?;
    let mass = read.spacecraft.as_ref().and_then(|craft| craft.mass_kg);
    Ok(values([
        ("object_id", json!(read.metadata.object_id)),
        ("ref_frame", json!(read.metadata.ref_frame)),
        ("time_system", json!(read.metadata.time_system)),
        ("epoch", json!(read.state.epoch)),
        ("position_km", all_bits(&read.state.position_km)),
        ("velocity_km_s", all_bits(&read.state.velocity_km_s)),
        ("mass_kg", maybe_bits(mass)),
        ("maneuver_count", json!(read.maneuvers.len())),
    ]))
}

fn cdm_read(input: &Members<'_>) -> Outcome {
    let read = cdm::parse_kvn(&input.text("message")?).map_err(parse_error)?;
    let ((x, y, z), (vx, vy, vz)) = read.object1.state;
    Ok(values([
        ("message_id", json!(read.message_id)),
        ("tca", json!(read.tca)),
        ("miss_distance_m", maybe_bits(read.miss_distance_m)),
        ("relative_speed_m_s", maybe_bits(read.relative_speed_m_s)),
        (
            "collision_probability",
            maybe_bits(read.collision_probability),
        ),
        ("object_1_name", json!(read.object1.object_name)),
        ("object_2_name", json!(read.object2.object_name)),
        ("object_1_position_km", all_bits(&[x, y, z])),
        ("object_1_velocity_km_s", all_bits(&[vx, vy, vz])),
        (
            "object_1_covariance_rtn_m2",
            all_bits(&read.object1.covariance_rtn),
        ),
    ]))
}

fn omm_read(input: &Members<'_>) -> Outcome {
    let read = omm::parse(&input.text("message")?).map_err(parse_error)?;
    let epoch = &read.epoch;
    Ok(values([
        ("object_name", json!(read.object_name)),
        ("object_id", json!(read.object_id)),
        ("norad_cat_id", json!(read.norad_cat_id)),
        (
            "epoch",
            json!([
                epoch.year,
                epoch.month,
                epoch.day,
                epoch.hour,
                epoch.minute,
                epoch.second,
                epoch.microsecond
            ]),
        ),
        ("mean_motion_rev_per_day", maybe_bits(read.mean_motion)),
        ("eccentricity", bits(read.eccentricity)),
        ("inclination_deg", bits(read.inclination_deg)),
        ("right_ascension_deg", bits(read.ra_of_asc_node_deg)),
        ("argument_of_perigee_deg", bits(read.arg_of_pericenter_deg)),
        ("mean_anomaly_deg", bits(read.mean_anomaly_deg)),
        ("bstar", maybe_bits(read.bstar)),
    ]))
}

fn tle_read(input: &Members<'_>) -> Outcome {
    let read = tle::parse(input.str("line_1")?, input.str("line_2")?).map_err(parse_error)?;
    let elements = read.elements;
    Ok(values([
        ("catalog_number", json!(elements.catalog_number.trim())),
        ("epoch_year", json!(elements.epoch_year)),
        ("epoch_day_of_year", bits(elements.epoch_day_of_year)),
        ("mean_motion_rev_per_day", bits(elements.mean_motion)),
        ("eccentricity", bits(elements.eccentricity)),
        ("inclination_deg", bits(elements.inclination_deg)),
        ("right_ascension_deg", bits(elements.raan_deg)),
        ("argument_of_perigee_deg", bits(elements.arg_perigee_deg)),
        ("mean_anomaly_deg", bits(elements.mean_anomaly_deg)),
        ("bstar", bits(elements.bstar)),
        (
            "checksum_warning_count",
            json!(read.checksum_warnings.len()),
        ),
    ]))
}

fn rinex_pseudoranges(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let file = ObservationFile::parse(&input.text("observations")?).map_err(engine_refusal)?;
    let index = input.i64("epoch_index")? as usize;
    let epoch = file
        .epochs
        .get(index)
        .ok_or_else(|| Refusal::new("not_found", "no such epoch"))?;
    let mut policy = SignalPolicy::default_for(file.header.version).map_err(engine_refusal)?;
    if let Some(stated) = options.get("signals").and_then(Value::as_object) {
        let codes = stated.iter().map(|(letter, codes)| {
            let letter = letter.chars().next().expect("a letter");
            let system = GnssSystem::from_letter(letter).expect("a letter of a system");
            let codes = codes.as_array().expect("a list of codes").iter();
            let codes = codes.map(|code| code.as_str().expect("a code").to_string());
            (system, codes.collect())
        });
        policy = policy
            .with_codes(codes)
            .map_err(|error| Refusal::input("signals", error))?;
    }
    let rows = pseudoranges(&file, epoch, &policy).map_err(engine_refusal)?;
    let ranges: Vec<f64> = rows.iter().map(|row| row.1).collect();
    Ok(values([
        (
            "satellites",
            rows.iter().map(|row| json!(row.0.to_string())).collect(),
        ),
        ("pseudoranges_m", all_bits(&ranges)),
    ]))
}

fn rinex_clock(input: &Members<'_>) -> Outcome {
    let product = RinexClock::parse(&input.text("product")?).map_err(parse_error)?;
    product
        .clock_s_at_instant(input.str("satellite")?, input.instant("time")?)
        .map_err(|error| Refusal::input("time", error))?
        .map(|clock| values([("clock_s", bits(clock))]))
        .ok_or_else(|| Refusal::new("not_found", "no clock at this time"))
}

fn ionex_slant(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let product = Ionex::parse(&input.file("product")?).map_err(engine_refusal)?;
    let coverage = match options.try_str("coverage") {
        None => IonexCoveragePolicy::default(),
        Some("strict") => IonexCoveragePolicy::Strict,
        Some("hold") => IonexCoveragePolicy::Hold,
        Some(policy) => panic!("unknown coverage policy {policy}"),
    };
    let mut policy = IonexSlantPolicy::default();
    policy.coverage = coverage;
    ionex_slant_delay_with_policy(
        &product,
        geodetic(input, 0.0)?,
        input.f64("elevation_deg")? * DEG_TO_RAD,
        input.f64("azimuth_deg")? * DEG_TO_RAD,
        input.instant("time")?,
        input.f64("frequency_hz")?,
        policy,
    )
    .map(|found| values([("delay_m", bits(found.delay_m))]))
    .map_err(|error| match error {
        Error::IonexOutOfCoverage(_) => Refusal::new("not_found", error),
        other => engine_refusal(other),
    })
}
