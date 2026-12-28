use std::fmt::Write as _;

use crate::format::fmtnum::fixed_decimals;

use super::fields::{is_valid_nmea_field_byte, validate_proprietary_parts};
use super::sentence::checksum_body;
use super::{
    Gga, Gns, Gst, Hdt, NmeaChecksumState, NmeaCoordinate, NmeaError, NmeaTalker, NmeaTime,
    ProprietarySentence, RmcStatus, Rot, Ths, Vtg,
};

/// Serializes the GGA fields in `gga` into a checksummed `$<talker>GGA,...*HH\r\n` sentence.
/// An optional [`NmeaTime`] must be a time of day with `decimals == 2` and nanoseconds on the centisecond grid, a coordinate must lie on the Earth with at most 9 decimals, numbers must be finite, the sentence must fit in 1024 bytes, latitude and longitude must be supplied together, and [`NmeaTalker::code`] must accept `talker`; violations return [`NmeaError::InvalidInput`].
/// The output uses the parser's GGA field order, preserves stored coordinate minute precision and derives hemisphere letters from `negative`, formats HDOP with two decimals and altitude, geoid separation, and differential age with one, pads satellite and station identifiers to widths 2 and 4, emits `M` for present height fields, XORs the address and fields for the checksum, and ends with `\r\n`.
pub fn write_gga(talker: NmeaTalker, gga: &Gga) -> Result<String, NmeaError> {
    if let Some(time) = gga.time {
        if time.decimals != 2 {
            return Err(NmeaError::InvalidInput {
                field: "time",
                reason: "GGA writer requires NmeaTime.decimals == 2",
            });
        }
        if time.nanos % 10_000_000 != 0 {
            return Err(NmeaError::InvalidInput {
                field: "time",
                reason: "GGA writer emits exactly two fractional decimals",
            });
        }
    }
    if gga.latitude.is_some() != gga.longitude.is_some() {
        return Err(NmeaError::InvalidInput {
            field: "position",
            reason: "latitude and longitude must both be present or both absent",
        });
    }

    let talker = talker.code()?;
    let mut body = String::new();
    body.push(char::from(talker[0]));
    body.push(char::from(talker[1]));
    body.push_str("GGA,");
    push_opt(&mut body, gga.time.map(format_variable_time).transpose()?);
    body.push(',');
    push_opt(
        &mut body,
        gga.latitude
            .map(|coord| validate_and_format_coordinate(coord, true))
            .transpose()?,
    );
    body.push(',');
    if let Some(latitude) = gga.latitude {
        body.push(if latitude.negative { 'S' } else { 'N' });
    }
    body.push(',');
    push_opt(
        &mut body,
        gga.longitude
            .map(|coord| validate_and_format_coordinate(coord, false))
            .transpose()?,
    );
    body.push(',');
    if let Some(longitude) = gga.longitude {
        body.push(if longitude.negative { 'W' } else { 'E' });
    }
    body.push(',');
    push_opt(
        &mut body,
        gga.quality.map(|quality| quality.value().to_string()),
    );
    body.push(',');
    push_opt(
        &mut body,
        gga.satellites_used
            .map(|satellites| format!("{satellites:02}")),
    );
    body.push(',');
    push_opt(&mut body, fixed_field(gga.hdop, 2, "hdop")?);
    body.push(',');
    push_opt(
        &mut body,
        fixed_field(gga.altitude_msl_m, 1, "altitude_msl_m")?,
    );
    body.push(',');
    if gga.altitude_msl_m.is_some() {
        body.push('M');
    }
    body.push(',');
    push_opt(
        &mut body,
        fixed_field(gga.geoid_separation_m, 1, "geoid_separation_m")?,
    );
    body.push(',');
    if gga.geoid_separation_m.is_some() {
        body.push('M');
    }
    body.push(',');
    push_opt(
        &mut body,
        fixed_field(gga.differential_age_s, 1, "differential_age_s")?,
    );
    body.push(',');
    push_opt(
        &mut body,
        gga.differential_station_id
            .map(|station| format!("{station:04}")),
    );

    finalize_checksummed_sentence(&body)
}

/// A number with `decimals` decimals, refused when it is not finite.
fn fixed_field(
    value: Option<f64>,
    decimals: usize,
    field: &'static str,
) -> Result<Option<String>, NmeaError> {
    match value {
        Some(value) if !value.is_finite() => Err(NmeaError::InvalidInput {
            field,
            reason: "must be finite",
        }),
        value => Ok(value.map(|value| fixed_decimals(value, decimals))),
    }
}

fn push_opt(body: &mut String, value: Option<String>) {
    if let Some(value) = value {
        body.push_str(&value);
    }
}

fn format_coordinate(coordinate: NmeaCoordinate, is_latitude: bool) -> String {
    let degree_width = if is_latitude { 2 } else { 3 };
    let scale = 10_u64.pow(u32::from(coordinate.decimals));
    let whole_minutes = coordinate.minutes_scaled / scale;
    let fractional_minutes = coordinate.minutes_scaled % scale;
    if coordinate.decimals == 0 {
        format!("{:0degree_width$}{whole_minutes:02}", coordinate.degrees)
    } else {
        let frac_width = usize::from(coordinate.decimals);
        format!(
            "{:0degree_width$}{whole_minutes:02}.{fractional_minutes:0frac_width$}",
            coordinate.degrees
        )
    }
}

/// Serializes a multi-constellation [`Gns`] fix into a checksummed
/// `$<talker>GNS,...*HH\r\n` sentence.
///
/// Validates talker, time precision, paired coordinates, uppercase ASCII mode
/// characters, numeric finiteness and ranges (`satellites_used <= 99`,
/// `differential_station_id <= 9999`), optional navigation status, and the
/// 1024-byte NMEA sentence cap.
///
/// ```
/// use sidereon_core::nmea::{
///     parse_message, write_gns, Gns, GnsMode, NmeaMessageBody, NmeaTalker,
/// };
///
/// let mut gns = Gns::new();
/// gns.mode_indicator = vec![GnsMode::NoFix; 6];
/// gns.satellites_used = Some(0);
/// let line = write_gns(NmeaTalker::Combined, &gns).unwrap();
/// assert_eq!(line, "$GNGNS,,,,,,NNNNNN,00,,,,,*53\r\n");
/// let parsed = parse_message(&line).unwrap();
/// assert!(matches!(parsed.value.body, NmeaMessageBody::Gns(ref g) if g == &gns));
/// ```
pub fn write_gns(talker: NmeaTalker, gns: &Gns) -> Result<String, NmeaError> {
    let talker = validate_talker_code(talker)?;
    if gns.latitude.is_some() != gns.longitude.is_some() {
        return Err(NmeaError::InvalidInput {
            field: "position",
            reason: "latitude and longitude must both be present or both absent",
        });
    }
    let time_str = gns.time.map(format_variable_time).transpose()?;
    let lat_str = gns
        .latitude
        .map(|coord| validate_and_format_coordinate(coord, true))
        .transpose()?;
    let lon_str = gns
        .longitude
        .map(|coord| validate_and_format_coordinate(coord, false))
        .transpose()?;
    let mut mode_str = String::with_capacity(gns.mode_indicator.len());
    for mode in &gns.mode_indicator {
        let ch = mode.as_char();
        if !ch.is_ascii_uppercase() {
            return Err(NmeaError::InvalidInput {
                field: "mode_indicator",
                reason: "GNS mode characters must be uppercase ASCII letters",
            });
        }
        mode_str.push(ch);
    }
    if let Some(sats) = gns.satellites_used {
        if sats > 99 {
            return Err(NmeaError::InvalidInput {
                field: "satellites_used",
                reason: "must be in 0..=99",
            });
        }
    }
    let hdop_str = format_opt_f64(gns.hdop, "hdop")?;
    let alt_str = format_opt_f64(gns.altitude_msl_m, "altitude_msl_m")?;
    let sep_str = format_opt_f64(gns.geoid_separation_m, "geoid_separation_m")?;
    let age_str = format_opt_f64(gns.differential_age_s, "differential_age_s")?;
    if let Some(station) = gns.differential_station_id {
        if station > 9999 {
            return Err(NmeaError::InvalidInput {
                field: "differential_station_id",
                reason: "must be in 0..=9999",
            });
        }
    }
    let nav_status = gns
        .navigational_status
        .map(|ch| validate_single_field_char(ch, "navigational_status"))
        .transpose()?;

    let mut body = String::new();
    push_talker_and_type(&mut body, talker, "GNS");
    push_opt(&mut body, time_str);
    body.push(',');
    push_opt(&mut body, lat_str);
    body.push(',');
    if let Some(lat) = gns.latitude {
        body.push(if lat.negative { 'S' } else { 'N' });
    }
    body.push(',');
    push_opt(&mut body, lon_str);
    body.push(',');
    if let Some(lon) = gns.longitude {
        body.push(if lon.negative { 'W' } else { 'E' });
    }
    body.push(',');
    body.push_str(&mode_str);
    body.push(',');
    push_opt(
        &mut body,
        gns.satellites_used.map(|sats| format!("{sats:02}")),
    );
    body.push(',');
    push_opt(&mut body, hdop_str);
    body.push(',');
    push_opt(&mut body, alt_str);
    body.push(',');
    push_opt(&mut body, sep_str);
    body.push(',');
    push_opt(&mut body, age_str);
    body.push(',');
    push_opt(
        &mut body,
        gns.differential_station_id
            .map(|station| format!("{station:04}")),
    );
    if let Some(status) = nav_status {
        body.push(',');
        body.push(status);
    }
    finalize_checksummed_sentence(&body)
}

/// Serializes a true-heading [`Hdt`] record into `$<talker>HDT,<heading>,T*HH\r\n`.
///
/// Rejects headings that are non-finite or outside `[0, 360]`.
///
/// ```
/// use sidereon_core::nmea::{write_hdt, Hdt, NmeaTalker};
/// use sidereon_core::GnssSystem;
///
/// let hdt = Hdt::new(Some(274.07)).unwrap();
/// let line = write_hdt(NmeaTalker::System(GnssSystem::Gps), &hdt).unwrap();
/// assert_eq!(line, "$GPHDT,274.07,T*03\r\n");
/// ```
pub fn write_hdt(talker: NmeaTalker, hdt: &Hdt) -> Result<String, NmeaError> {
    let talker = validate_talker_code(talker)?;
    let heading_str = format_opt_heading(hdt.heading_true_deg)?;
    let mut body = String::new();
    push_talker_and_type(&mut body, talker, "HDT");
    push_opt(&mut body, heading_str);
    body.push_str(",T");
    finalize_checksummed_sentence(&body)
}

/// Serializes a true-heading-and-status [`Ths`] record into
/// `$<talker>THS,<heading>,<mode>*HH\r\n`.
///
/// Rejects headings that are non-finite or outside `[0, 360]` and invalid mode characters.
///
/// ```
/// use sidereon_core::nmea::{write_ths, NmeaTalker, Ths, ThsMode};
///
/// let ths = Ths::new(Some(244.28), Some(ThsMode::Autonomous)).unwrap();
/// let line = write_ths(NmeaTalker::Combined, &ths).unwrap();
/// assert_eq!(line, "$GNTHS,244.28,A*11\r\n");
/// ```
pub fn write_ths(talker: NmeaTalker, ths: &Ths) -> Result<String, NmeaError> {
    let talker = validate_talker_code(talker)?;
    let heading_str = format_opt_heading(ths.heading_true_deg)?;
    let mode_char = ths
        .mode
        .map(|mode| validate_single_field_char(mode.as_char(), "mode"))
        .transpose()?;
    let mut body = String::new();
    push_talker_and_type(&mut body, talker, "THS");
    push_opt(&mut body, heading_str);
    body.push(',');
    if let Some(ch) = mode_char {
        body.push(ch);
    }
    finalize_checksummed_sentence(&body)
}

/// Serializes a rate-of-turn [`Rot`] record into `$<talker>ROT,<rate>,<status>*HH\r\n`.
///
/// Rejects non-finite rates and invalid status characters.
///
/// ```
/// use sidereon_core::nmea::{write_rot, NmeaTalker, RmcStatus, Rot};
///
/// let rot = Rot::new(Some(0.013), Some(RmcStatus::Valid)).unwrap();
/// let line = write_rot(NmeaTalker::Other(*b"AP"), &rot).unwrap();
/// assert_eq!(line, "$APROT,0.013,A*35\r\n");
/// ```
pub fn write_rot(talker: NmeaTalker, rot: &Rot) -> Result<String, NmeaError> {
    let talker = validate_talker_code(talker)?;
    let rate_str = format_opt_f64(rot.rate_of_turn_deg_min, "rate_of_turn_deg_min")?;
    let status_char = rot
        .status
        .map(|status| validate_single_field_char(rmc_status_char(status), "status"))
        .transpose()?;
    let mut body = String::new();
    push_talker_and_type(&mut body, talker, "ROT");
    push_opt(&mut body, rate_str);
    body.push(',');
    if let Some(ch) = status_char {
        body.push(ch);
    }
    finalize_checksummed_sentence(&body)
}

/// Serializes a course-and-speed [`Vtg`] record into
/// `$<talker>VTG,<true>,T,<mag>,M,<kn>,N,<kmh>,K[,<faa>]*HH\r\n`.
///
/// Rejects non-finite course or speed values and invalid FAA mode characters.
///
/// ```
/// use sidereon_core::nmea::{parse_message, write_vtg, NmeaMessageBody, NmeaTalker, Vtg};
/// use sidereon_core::GnssSystem;
///
/// let vtg = Vtg {
///     course_true_deg: Some(140.88),
///     course_magnetic_deg: None,
///     speed_kn: Some(8.04),
///     speed_kmh: Some(14.89),
///     faa_mode: Some('D'),
/// };
/// let line = write_vtg(NmeaTalker::System(GnssSystem::Gps), &vtg).unwrap();
/// let parsed = parse_message(&line).unwrap();
/// assert!(matches!(parsed.value.body, NmeaMessageBody::Vtg(ref v) if v == &vtg));
/// ```
pub fn write_vtg(talker: NmeaTalker, vtg: &Vtg) -> Result<String, NmeaError> {
    let talker = validate_talker_code(talker)?;
    let ct = format_opt_f64(vtg.course_true_deg, "course_true_deg")?;
    let cm = format_opt_f64(vtg.course_magnetic_deg, "course_magnetic_deg")?;
    let kn = format_opt_f64(vtg.speed_kn, "speed_kn")?;
    let kmh = format_opt_f64(vtg.speed_kmh, "speed_kmh")?;
    let faa = vtg
        .faa_mode
        .map(|ch| validate_single_field_char(ch, "faa_mode"))
        .transpose()?;

    let mut body = String::new();
    push_talker_and_type(&mut body, talker, "VTG");
    push_opt(&mut body, ct);
    body.push_str(",T,");
    push_opt(&mut body, cm);
    body.push_str(",M,");
    push_opt(&mut body, kn);
    body.push_str(",N,");
    push_opt(&mut body, kmh);
    body.push_str(",K");
    if let Some(ch) = faa {
        body.push(',');
        body.push(ch);
    }
    finalize_checksummed_sentence(&body)
}

/// Serializes a pseudorange-error-statistics [`Gst`] record into
/// `$<talker>GST,<time>,<rms>,<smaj>,<smin>,<orient>,<lat>,<lon>,<alt>*HH\r\n`.
///
/// Validates time precision and rejects non-finite statistics.
///
/// ```
/// use sidereon_core::nmea::{parse_message, write_gst, Gst, NmeaMessageBody, NmeaTalker, NmeaTime};
///
/// let gst = Gst {
///     time: Some(NmeaTime::parse("181141.00").unwrap()),
///     rms_range_residual_m: Some(46.0),
///     semi_major_error_m: None,
///     semi_minor_error_m: None,
///     orientation_deg: None,
///     latitude_sigma_m: Some(4.7),
///     longitude_sigma_m: Some(1.9),
///     altitude_sigma_m: Some(5.3),
/// };
/// let line = write_gst(NmeaTalker::Combined, &gst).unwrap();
/// assert_eq!(line, "$GNGST,181141.00,46,,,,4.7,1.9,5.3*4A\r\n");
/// let parsed = parse_message(&line).unwrap();
/// assert!(matches!(parsed.value.body, NmeaMessageBody::Gst(ref g) if g == &gst));
/// ```
pub fn write_gst(talker: NmeaTalker, gst: &Gst) -> Result<String, NmeaError> {
    let talker = validate_talker_code(talker)?;
    let time_str = gst.time.map(format_variable_time).transpose()?;
    let rms = format_opt_f64(gst.rms_range_residual_m, "rms_range_residual_m")?;
    let smaj = format_opt_f64(gst.semi_major_error_m, "semi_major_error_m")?;
    let smin = format_opt_f64(gst.semi_minor_error_m, "semi_minor_error_m")?;
    let orient = format_opt_f64(gst.orientation_deg, "orientation_deg")?;
    let lat = format_opt_f64(gst.latitude_sigma_m, "latitude_sigma_m")?;
    let lon = format_opt_f64(gst.longitude_sigma_m, "longitude_sigma_m")?;
    let alt = format_opt_f64(gst.altitude_sigma_m, "altitude_sigma_m")?;

    let mut body = String::new();
    push_talker_and_type(&mut body, talker, "GST");
    push_opt(&mut body, time_str);
    body.push(',');
    push_opt(&mut body, rms);
    body.push(',');
    push_opt(&mut body, smaj);
    body.push(',');
    push_opt(&mut body, smin);
    body.push(',');
    push_opt(&mut body, orient);
    body.push(',');
    push_opt(&mut body, lat);
    body.push(',');
    push_opt(&mut body, lon);
    body.push(',');
    push_opt(&mut body, alt);
    finalize_checksummed_sentence(&body)
}

/// Serializes a [`ProprietarySentence`] into `$<talker>[,<fields>...][*HH]\r\n`.
///
/// Validates the proprietary talker, field bytes, and 1024-byte length cap.
/// When [`ProprietarySentence::checksum`] is [`NmeaChecksumState::Valid`], the
/// stated byte must match the body's XOR checksum (otherwise
/// [`NmeaError::ChecksumMismatch`] is returned) and `*HH` is emitted. When it
/// is [`NmeaChecksumState::Missing`], the checksum delimiter is omitted so a
/// checksumless sentence round-trips without altering its wire state.
///
/// ```
/// use sidereon_core::nmea::{
///     parse_message, write_proprietary, NmeaMessageBody, ProprietarySentence,
/// };
///
/// let sentence = ProprietarySentence::new("PUBX", vec!["00".to_string()]).unwrap();
/// let line = write_proprietary(&sentence).unwrap();
/// assert_eq!(line, "$PUBX,00*33\r\n");
/// let parsed = parse_message(&line).unwrap();
/// assert!(matches!(parsed.value.body, NmeaMessageBody::Proprietary(ref p) if p == &sentence));
/// ```
pub fn write_proprietary(sentence: &ProprietarySentence) -> Result<String, NmeaError> {
    let include_checksum = sentence.checksum.is_present();
    let computed =
        validate_proprietary_parts(&sentence.talker, &sentence.fields, include_checksum)?;
    if let NmeaChecksumState::Valid(stated) = sentence.checksum {
        if stated != computed {
            return Err(NmeaError::ChecksumMismatch { computed, stated });
        }
    }
    let mut out = String::new();
    out.push('$');
    out.push_str(&sentence.talker);
    for field in &sentence.fields {
        out.push(',');
        out.push_str(field);
    }
    if include_checksum {
        let _ = write!(&mut out, "*{computed:02X}\r\n");
    } else {
        out.push_str("\r\n");
    }
    Ok(out)
}

fn validate_talker_code(talker: NmeaTalker) -> Result<[u8; 2], NmeaError> {
    let code = talker.code()?;
    if !code
        .iter()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
    {
        return Err(NmeaError::InvalidInput {
            field: "talker",
            reason: "talker code must be uppercase ASCII alphanumeric",
        });
    }
    if code[0] == b'P' {
        return Err(NmeaError::InvalidInput {
            field: "talker",
            reason: "standard NMEA talker code cannot start with 'P'",
        });
    }
    Ok(code)
}

fn push_talker_and_type(body: &mut String, talker: [u8; 2], sentence_type: &str) {
    body.push(char::from(talker[0]));
    body.push(char::from(talker[1]));
    body.push_str(sentence_type);
    body.push(',');
}

fn finalize_checksummed_sentence(body: &str) -> Result<String, NmeaError> {
    // `$` + body + `*HH` must fit within the 1024-byte NMEA framing cap.
    if body.len() + 4 > 1024 {
        return Err(NmeaError::InvalidInput {
            field: "sentence",
            reason: "sentence exceeds 1024-byte length cap",
        });
    }
    let checksum = checksum_body(body);
    let mut sentence = String::with_capacity(body.len() + 6);
    let _ = write!(&mut sentence, "${body}*{checksum:02X}\r\n");
    Ok(sentence)
}

#[allow(clippy::manual_is_multiple_of)]
fn format_variable_time(time: NmeaTime) -> Result<String, NmeaError> {
    if time.hour > 23
        || time.minute > 59
        || time.second > 60
        || time.decimals > 9
        || time.nanos >= 1_000_000_000
    {
        return Err(NmeaError::InvalidInput {
            field: "time",
            reason: "time components out of range",
        });
    }
    let step = 10_u32.pow(9 - u32::from(time.decimals));
    if time.nanos % step != 0 {
        return Err(NmeaError::InvalidInput {
            field: "time",
            reason: "nanoseconds do not match NmeaTime.decimals precision",
        });
    }
    if time.decimals == 0 {
        Ok(format!(
            "{:02}{:02}{:02}",
            time.hour, time.minute, time.second
        ))
    } else {
        let width = usize::from(time.decimals);
        let frac = time.nanos / step;
        Ok(format!(
            "{:02}{:02}{:02}.{frac:0width$}",
            time.hour, time.minute, time.second
        ))
    }
}

fn validate_and_format_coordinate(
    coordinate: NmeaCoordinate,
    is_latitude: bool,
) -> Result<String, NmeaError> {
    if coordinate.decimals > 9 {
        return Err(NmeaError::InvalidInput {
            field: "coordinate",
            reason: "decimals must be at most 9",
        });
    }
    let degree_max = if is_latitude { 90 } else { 180 };
    let scale = 10_u64.pow(u32::from(coordinate.decimals));
    let whole_minutes = coordinate.minutes_scaled / scale;
    if coordinate.degrees > degree_max
        || whole_minutes > 59
        || (coordinate.degrees == degree_max && coordinate.minutes_scaled != 0)
    {
        return Err(NmeaError::InvalidInput {
            field: "coordinate",
            reason: "out of range",
        });
    }
    Ok(format_coordinate(coordinate, is_latitude))
}

fn format_opt_f64(value: Option<f64>, field: &'static str) -> Result<Option<String>, NmeaError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if !value.is_finite() {
        return Err(NmeaError::InvalidInput {
            field,
            reason: "must be finite",
        });
    }
    let normalized = if value == 0.0 { 0.0 } else { value };
    Ok(Some(format!("{normalized}")))
}

fn format_opt_heading(value: Option<f64>) -> Result<Option<String>, NmeaError> {
    let Some(heading) = value else {
        return Ok(None);
    };
    if !heading.is_finite() || !(0.0..=360.0).contains(&heading) {
        return Err(NmeaError::InvalidInput {
            field: "heading_true_deg",
            reason: "must be finite and in [0, 360]",
        });
    }
    let normalized = if heading == 0.0 { 0.0 } else { heading };
    Ok(Some(format!("{normalized}")))
}

fn validate_single_field_char(ch: char, field: &'static str) -> Result<char, NmeaError> {
    if !ch.is_ascii() || ch.is_ascii_whitespace() || !is_valid_nmea_field_byte(ch as u8) {
        return Err(NmeaError::InvalidInput {
            field,
            reason: "must be a printable non-delimiter ASCII character",
        });
    }
    Ok(ch)
}

const fn rmc_status_char(status: RmcStatus) -> char {
    match status {
        RmcStatus::Valid => 'A',
        RmcStatus::Warning => 'V',
        RmcStatus::Other(ch) => ch,
    }
}
