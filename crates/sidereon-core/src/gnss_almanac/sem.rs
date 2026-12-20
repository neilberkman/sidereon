use std::fmt::Write as _;

use crate::constants::SECONDS_PER_WEEK;
use crate::validate;

use super::{
    resolve_satellite_id, resolve_week_rollover, validate_record_parameters, AlmanacError,
    AlmanacFormat, AlmanacParseOptions, AlmanacRecord, AlmanacWriteOptions, GnssAlmanac,
    SEMICIRCLE_TO_RAD, SEM_NOMINAL_INCLINATION_SEMICIRCLES,
};

pub(super) fn parse_sem(
    text: &str,
    reference_week: u32,
    options: AlmanacParseOptions,
) -> Result<GnssAlmanac, AlmanacError> {
    let lines: Vec<(usize, &str)> = text
        .lines()
        .enumerate()
        .map(|(idx, line)| (idx + 1, line.trim_end_matches('\r')))
        .collect();

    let mut cursor = 0usize;
    while cursor < lines.len() && lines[cursor].1.trim().is_empty() {
        cursor += 1;
    }
    if cursor >= lines.len() {
        return Err(AlmanacError::EmptyInput);
    }

    // Line 1: `<record_count> [title]`
    let (line1_no, line1) = lines[cursor];
    cursor += 1;
    let mut header1_parts = line1.split_whitespace();
    let count_tok = header1_parts.next().ok_or(AlmanacError::MalformedLine {
        line: line1_no,
        reason: "missing SEM record count",
    })?;
    let declared_count =
        validate::strict_int::<usize>(count_tok, "sem record count").map_err(|error| {
            AlmanacError::MalformedField {
                line: line1_no,
                error,
            }
        })?;
    let title = line1
        .trim_start()
        .strip_prefix(count_tok)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    // Line 2: `<week> <toa>`
    while cursor < lines.len() && lines[cursor].1.trim().is_empty() {
        cursor += 1;
    }
    if cursor >= lines.len() {
        return Err(AlmanacError::MalformedLine {
            line: line1_no,
            reason: "missing SEM week and toa header line",
        });
    }
    let (line2_no, line2) = lines[cursor];
    cursor += 1;
    let header2_tokens: Vec<&str> = line2.split_whitespace().collect();
    if header2_tokens.len() != 2 {
        return Err(AlmanacError::MalformedLine {
            line: line2_no,
            reason: "expected '<week> <toa>' on SEM header line 2",
        });
    }
    let raw_week = validate::strict_int::<u32>(header2_tokens[0], "sem week").map_err(|error| {
        AlmanacError::MalformedField {
            line: line2_no,
            error,
        }
    })?;
    let toa_s = parse_sem_f64(header2_tokens[1], "sem toa", line2_no)?;
    if !(0.0..=SECONDS_PER_WEEK).contains(&toa_s) {
        return Err(AlmanacError::InvalidOrbit {
            field: "toa_s",
            reason: "must be in [0, 604800]",
        });
    }
    let week = resolve_week_rollover(raw_week, reference_week, options.rollover_modulus);

    let max_possible_records = lines.len().saturating_sub(cursor) / 8;
    let mut records = Vec::with_capacity(declared_count.min(max_possible_records));
    while cursor < lines.len() {
        while cursor < lines.len() && lines[cursor].1.trim().is_empty() {
            cursor += 1;
        }
        if cursor >= lines.len() {
            break;
        }
        let mut block = [(0usize, ""); 8];
        for slot in &mut block {
            if cursor >= lines.len() || lines[cursor].1.trim().is_empty() {
                let err_line = if cursor < lines.len() {
                    lines[cursor].0
                } else {
                    lines.last().map_or(line2_no, |l| l.0)
                };
                return Err(AlmanacError::MalformedLine {
                    line: err_line,
                    reason: "truncated SEM satellite record (expected 8 data lines)",
                });
            }
            *slot = lines[cursor];
            cursor += 1;
        }

        let prn = parse_single_int::<u16>(block[0], "sem prn")?;
        let svn = parse_single_int::<u16>(block[1], "sem svn")?;
        let ura = parse_single_int::<u8>(block[2], "sem ura")?;
        let [eccentricity, delta_i_sc, omega_dot_sc_s] =
            parse_three_f64(block[3], ["eccentricity", "delta_i", "omega_dot"])?;
        let [sqrt_a_m_sqrt, omega0_sc, omega_sc] =
            parse_three_f64(block[4], ["sqrt_a", "omega0", "argument_of_perigee"])?;
        let [m0_sc, af0_s, af1_s_s] = parse_three_f64(block[5], ["m0", "af0", "af1"])?;
        let health = parse_single_int::<u8>(block[6], "sem health")?;
        let satellite_config = parse_single_int::<u8>(block[7], "sem satellite_config")?;

        let satellite = resolve_satellite_id(prn, options)?;
        let record = AlmanacRecord {
            satellite,
            prn,
            svn: Some(svn),
            ura: Some(ura),
            health,
            satellite_config: Some(satellite_config),
            week,
            raw_week,
            toa_s,
            eccentricity,
            inclination_rad: (SEM_NOMINAL_INCLINATION_SEMICIRCLES + delta_i_sc) * SEMICIRCLE_TO_RAD,
            omega_dot_rad_s: omega_dot_sc_s * SEMICIRCLE_TO_RAD,
            sqrt_a_m_sqrt,
            omega0_rad: omega0_sc * SEMICIRCLE_TO_RAD,
            argument_of_perigee_rad: omega_sc * SEMICIRCLE_TO_RAD,
            mean_anomaly_rad: m0_sc * SEMICIRCLE_TO_RAD,
            af0_s,
            af1_s_s,
        };
        validate_record_parameters(&record)?;
        records.push(record);
    }

    if records.len() != declared_count {
        return Err(AlmanacError::RecordCountMismatch {
            declared: declared_count,
            actual: records.len(),
        });
    }

    Ok(GnssAlmanac {
        format: AlmanacFormat::Sem,
        title,
        records,
    })
}

pub(super) fn write_sem(
    almanac: &GnssAlmanac,
    title: &str,
    options: AlmanacWriteOptions,
) -> Result<String, AlmanacError> {
    if almanac.records.is_empty() {
        return Err(AlmanacError::InvalidSemWrite {
            reason: "SEM almanac requires at least one satellite record",
        });
    }
    if !title.is_ascii() || title.contains('\r') || title.contains('\n') {
        return Err(AlmanacError::InvalidSemWrite {
            reason: "SEM title must be single-line ASCII",
        });
    }
    let first = &almanac.records[0];
    validate_record_parameters(first)?;
    let header_week = first.week;
    let header_toa = first.toa_s;
    for record in &almanac.records {
        validate_record_parameters(record)?;
        if record.week != header_week || record.toa_s.to_bits() != header_toa.to_bits() {
            return Err(AlmanacError::InvalidSemWrite {
                reason: "all SEM records must share the same week and time of applicability",
            });
        }
    }

    let out_week = if options.week_modulo_1024 {
        header_week % 1024
    } else {
        header_week
    };

    let mut out = String::new();
    let trimmed_title = title.trim();
    if trimmed_title.is_empty() {
        let _ = writeln!(&mut out, "{}", almanac.records.len());
    } else {
        let _ = writeln!(&mut out, "{}  {trimmed_title}", almanac.records.len());
    }
    if header_toa.fract() == 0.0 {
        let _ = writeln!(&mut out, " {out_week} {:.0}", header_toa);
    } else {
        let _ = writeln!(&mut out, " {out_week} {header_toa}");
    }

    for record in &almanac.records {
        out.push('\n');
        let _ = writeln!(&mut out, "{}", record.prn);
        let _ = writeln!(&mut out, "{}", record.svn.unwrap_or(0));
        let _ = writeln!(&mut out, "{}", record.ura.unwrap_or(0));
        let delta_i_sc =
            record.inclination_rad / SEMICIRCLE_TO_RAD - SEM_NOMINAL_INCLINATION_SEMICIRCLES;
        let omega_dot_sc = record.omega_dot_rad_s / SEMICIRCLE_TO_RAD;
        let omega0_sc = record.omega0_rad / SEMICIRCLE_TO_RAD;
        let omega_sc = record.argument_of_perigee_rad / SEMICIRCLE_TO_RAD;
        let m0_sc = record.mean_anomaly_rad / SEMICIRCLE_TO_RAD;
        let _ = writeln!(
            &mut out,
            "{:23.16E} {:23.16E} {:23.16E}",
            record.eccentricity, delta_i_sc, omega_dot_sc
        );
        let _ = writeln!(
            &mut out,
            "{:23.16E} {:23.16E} {:23.16E}",
            record.sqrt_a_m_sqrt, omega0_sc, omega_sc
        );
        let _ = writeln!(
            &mut out,
            "{:23.16E} {:23.16E} {:23.16E}",
            m0_sc, record.af0_s, record.af1_s_s
        );
        let _ = writeln!(&mut out, "{}", record.health);
        let _ = writeln!(&mut out, "{}", record.satellite_config.unwrap_or(0));
    }

    Ok(out)
}

fn parse_single_int<T>(line: (usize, &str), field: &'static str) -> Result<T, AlmanacError>
where
    T: core::str::FromStr,
{
    let (line_no, text) = line;
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.len() != 1 {
        return Err(AlmanacError::MalformedLine {
            line: line_no,
            reason: "expected a single integer token",
        });
    }
    validate::strict_int::<T>(tokens[0], field).map_err(|error| AlmanacError::MalformedField {
        line: line_no,
        error,
    })
}

fn parse_three_f64(
    line: (usize, &str),
    fields: [&'static str; 3],
) -> Result<[f64; 3], AlmanacError> {
    let (line_no, text) = line;
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.len() != 3 {
        return Err(AlmanacError::MalformedLine {
            line: line_no,
            reason: "expected three floating-point values",
        });
    }
    Ok([
        parse_sem_f64(tokens[0], fields[0], line_no)?,
        parse_sem_f64(tokens[1], fields[1], line_no)?,
        parse_sem_f64(tokens[2], fields[2], line_no)?,
    ])
}

fn parse_sem_f64(token: &str, field: &'static str, line: usize) -> Result<f64, AlmanacError> {
    let normalized;
    let slice = if token.contains(['D', 'd']) {
        normalized = token.replace(['D', 'd'], "E");
        normalized.as_str()
    } else {
        token
    };
    validate::strict_f64(slice, field).map_err(|error| AlmanacError::MalformedField { line, error })
}
