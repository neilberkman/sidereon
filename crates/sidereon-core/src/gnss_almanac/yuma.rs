use std::fmt::Write as _;

use crate::constants::SECONDS_PER_WEEK;
use crate::validate;

use super::{
    resolve_satellite_id, resolve_week_rollover, validate_record_parameters, AlmanacError,
    AlmanacFormat, AlmanacParseOptions, AlmanacRecord, AlmanacWriteOptions, GnssAlmanac,
};

#[derive(Default)]
struct YumaBuilder {
    prn: Option<u16>,
    health: Option<u8>,
    eccentricity: Option<f64>,
    toa_s: Option<f64>,
    inclination_rad: Option<f64>,
    omega_dot_rad_s: Option<f64>,
    sqrt_a_m_sqrt: Option<f64>,
    omega0_rad: Option<f64>,
    argument_of_perigee_rad: Option<f64>,
    mean_anomaly_rad: Option<f64>,
    af0_s: Option<f64>,
    af1_s_s: Option<f64>,
    raw_week: Option<u32>,
    has_any_field: bool,
}

impl YumaBuilder {
    fn finish(
        self,
        record_index: usize,
        reference_week: u32,
        options: AlmanacParseOptions,
    ) -> Result<AlmanacRecord, AlmanacError> {
        let missing = |field: &'static str| AlmanacError::MissingField {
            record: record_index,
            field,
        };
        let prn = self.prn.ok_or_else(|| missing("ID"))?;
        let health = self.health.ok_or_else(|| missing("Health"))?;
        let eccentricity = self.eccentricity.ok_or_else(|| missing("Eccentricity"))?;
        let toa_s = self
            .toa_s
            .ok_or_else(|| missing("Time of Applicability(s)"))?;
        if !(0.0..=SECONDS_PER_WEEK).contains(&toa_s) {
            return Err(AlmanacError::InvalidOrbit {
                field: "toa_s",
                reason: "must be in [0, 604800]",
            });
        }
        let inclination_rad = self
            .inclination_rad
            .ok_or_else(|| missing("Orbital Inclination(rad)"))?;
        let omega_dot_rad_s = self
            .omega_dot_rad_s
            .ok_or_else(|| missing("Rate of Right Ascen(r/s)"))?;
        let sqrt_a_m_sqrt = self
            .sqrt_a_m_sqrt
            .ok_or_else(|| missing("SQRT(A) (m 1/2)"))?;
        let omega0_rad = self
            .omega0_rad
            .ok_or_else(|| missing("Right Ascen at Week(rad)"))?;
        let argument_of_perigee_rad = self
            .argument_of_perigee_rad
            .ok_or_else(|| missing("Argument of Perigee(rad)"))?;
        let mean_anomaly_rad = self
            .mean_anomaly_rad
            .ok_or_else(|| missing("Mean Anom(rad)"))?;
        let af0_s = self.af0_s.ok_or_else(|| missing("Af0(s)"))?;
        let af1_s_s = self.af1_s_s.ok_or_else(|| missing("Af1(s/s)"))?;
        let raw_week = self.raw_week.ok_or_else(|| missing("week"))?;
        let week = resolve_week_rollover(raw_week, reference_week, options.rollover_modulus);
        let satellite = resolve_satellite_id(prn, options)?;

        let record = AlmanacRecord {
            satellite,
            prn,
            svn: None,
            ura: None,
            health,
            satellite_config: None,
            week,
            raw_week,
            toa_s,
            eccentricity,
            inclination_rad,
            omega_dot_rad_s,
            sqrt_a_m_sqrt,
            omega0_rad,
            argument_of_perigee_rad,
            mean_anomaly_rad,
            af0_s,
            af1_s_s,
        };
        validate_record_parameters(&record)?;
        Ok(record)
    }
}

pub(super) fn parse_yuma(
    text: &str,
    reference_week: u32,
    options: AlmanacParseOptions,
) -> Result<GnssAlmanac, AlmanacError> {
    let mut records = Vec::new();
    let mut current: Option<YumaBuilder> = None;

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim_end_matches('\r').trim();
        if line.is_empty() {
            if let Some(builder) = current.take() {
                if builder.has_any_field {
                    let record = builder.finish(records.len() + 1, reference_week, options)?;
                    records.push(record);
                }
            }
            continue;
        }
        if line.starts_with('*') {
            if let Some(builder) = current.take() {
                if builder.has_any_field {
                    let record = builder.finish(records.len() + 1, reference_week, options)?;
                    records.push(record);
                }
            }
            current = Some(YumaBuilder::default());
            continue;
        }
        let Some((raw_label, raw_value)) = line.split_once(':') else {
            return Err(AlmanacError::MalformedLine {
                line: line_no,
                reason: "expected '<label>: <value>' in YUMA record",
            });
        };
        let label = raw_label.trim();
        let value = raw_value.trim();
        let builder = current.get_or_insert_with(YumaBuilder::default);
        builder.has_any_field = true;

        if label.eq_ignore_ascii_case("id") {
            set_unique(
                &mut builder.prn,
                parse_yuma_int::<u16>(value, "ID", line_no)?,
                line_no,
            )?;
        } else if label.eq_ignore_ascii_case("health") {
            set_unique(
                &mut builder.health,
                parse_yuma_int::<u8>(value, "Health", line_no)?,
                line_no,
            )?;
        } else if label.eq_ignore_ascii_case("eccentricity") {
            set_unique(
                &mut builder.eccentricity,
                parse_yuma_f64(value, "Eccentricity", line_no)?,
                line_no,
            )?;
        } else if starts_with_ignore_ascii_case(label, "time of applicability") {
            set_unique(
                &mut builder.toa_s,
                parse_yuma_f64(value, "Time of Applicability", line_no)?,
                line_no,
            )?;
        } else if starts_with_ignore_ascii_case(label, "orbital inclination") {
            set_unique(
                &mut builder.inclination_rad,
                parse_yuma_f64(value, "Orbital Inclination", line_no)?,
                line_no,
            )?;
        } else if starts_with_ignore_ascii_case(label, "rate of right ascen") {
            set_unique(
                &mut builder.omega_dot_rad_s,
                parse_yuma_f64(value, "Rate of Right Ascen", line_no)?,
                line_no,
            )?;
        } else if starts_with_ignore_ascii_case(label, "sqrt(a)") {
            set_unique(
                &mut builder.sqrt_a_m_sqrt,
                parse_yuma_f64(value, "SQRT(A)", line_no)?,
                line_no,
            )?;
        } else if starts_with_ignore_ascii_case(label, "right ascen at") {
            set_unique(
                &mut builder.omega0_rad,
                parse_yuma_f64(value, "Right Ascen at Week", line_no)?,
                line_no,
            )?;
        } else if starts_with_ignore_ascii_case(label, "argument of perigee") {
            set_unique(
                &mut builder.argument_of_perigee_rad,
                parse_yuma_f64(value, "Argument of Perigee", line_no)?,
                line_no,
            )?;
        } else if starts_with_ignore_ascii_case(label, "mean anom") {
            set_unique(
                &mut builder.mean_anomaly_rad,
                parse_yuma_f64(value, "Mean Anom", line_no)?,
                line_no,
            )?;
        } else if starts_with_ignore_ascii_case(label, "af0")
            || starts_with_ignore_ascii_case(label, "clock parameter a0")
            || starts_with_ignore_ascii_case(label, "clock parameter af0")
        {
            set_unique(
                &mut builder.af0_s,
                parse_yuma_f64(value, "Af0", line_no)?,
                line_no,
            )?;
        } else if starts_with_ignore_ascii_case(label, "af1")
            || starts_with_ignore_ascii_case(label, "clock parameter a1")
            || starts_with_ignore_ascii_case(label, "clock parameter af1")
        {
            set_unique(
                &mut builder.af1_s_s,
                parse_yuma_f64(value, "Af1", line_no)?,
                line_no,
            )?;
        } else if label.eq_ignore_ascii_case("week")
            || label.eq_ignore_ascii_case("operational gps week")
        {
            set_unique(
                &mut builder.raw_week,
                parse_yuma_int::<u32>(value, "week", line_no)?,
                line_no,
            )?;
        } else {
            return Err(AlmanacError::MalformedLine {
                line: line_no,
                reason: "unrecognized YUMA field label",
            });
        }
    }

    if let Some(builder) = current.take() {
        if builder.has_any_field {
            let record = builder.finish(records.len() + 1, reference_week, options)?;
            records.push(record);
        }
    }

    if records.is_empty() {
        return Err(AlmanacError::EmptyInput);
    }

    Ok(GnssAlmanac {
        format: AlmanacFormat::Yuma,
        title: None,
        records,
    })
}

pub(super) fn write_yuma(
    almanac: &GnssAlmanac,
    options: AlmanacWriteOptions,
) -> Result<String, AlmanacError> {
    if almanac.records.is_empty() {
        return Err(AlmanacError::EmptyInput);
    }
    let mut out = String::new();
    for (index, record) in almanac.records.iter().enumerate() {
        validate_record_parameters(record)?;
        if index > 0 {
            out.push('\n');
        }
        let out_week = if options.week_modulo_1024 {
            record.week % 1024
        } else {
            record.week
        };
        let _ = writeln!(
            &mut out,
            "******** Week {out_week} almanac for PRN-{:02} ********",
            record.prn
        );
        let _ = writeln!(&mut out, "ID:                         {:02}", record.prn);
        let _ = writeln!(&mut out, "Health:                     {:03}", record.health);
        let _ = writeln!(
            &mut out,
            "Eccentricity:               {:23.16E}",
            record.eccentricity
        );
        let _ = writeln!(&mut out, "Time of Applicability(s):   {:.4}", record.toa_s);
        let _ = writeln!(
            &mut out,
            "Orbital Inclination(rad):   {:23.16E}",
            record.inclination_rad
        );
        let _ = writeln!(
            &mut out,
            "Rate of Right Ascen(r/s):   {:23.16E}",
            record.omega_dot_rad_s
        );
        let _ = writeln!(
            &mut out,
            "SQRT(A)  (m 1/2):           {:23.16E}",
            record.sqrt_a_m_sqrt
        );
        let _ = writeln!(
            &mut out,
            "Right Ascen at Week(rad):   {:23.16E}",
            record.omega0_rad
        );
        let _ = writeln!(
            &mut out,
            "Argument of Perigee(rad):   {:23.16E}",
            record.argument_of_perigee_rad
        );
        let _ = writeln!(
            &mut out,
            "Mean Anom(rad):             {:23.16E}",
            record.mean_anomaly_rad
        );
        let _ = writeln!(
            &mut out,
            "Af0(s):                     {:23.16E}",
            record.af0_s
        );
        let _ = writeln!(
            &mut out,
            "Af1(s/s):                   {:23.16E}",
            record.af1_s_s
        );
        let _ = writeln!(&mut out, "week:                       {out_week}");
    }
    Ok(out)
}

fn set_unique<T>(slot: &mut Option<T>, value: T, line: usize) -> Result<(), AlmanacError> {
    if slot.is_some() {
        return Err(AlmanacError::MalformedLine {
            line,
            reason: "duplicate field in YUMA record",
        });
    }
    *slot = Some(value);
    Ok(())
}

fn starts_with_ignore_ascii_case(haystack: &str, prefix: &str) -> bool {
    haystack
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn parse_yuma_int<T>(token: &str, field: &'static str, line: usize) -> Result<T, AlmanacError>
where
    T: core::str::FromStr,
{
    validate::strict_int::<T>(token, field)
        .map_err(|error| AlmanacError::MalformedField { line, error })
}

fn parse_yuma_f64(token: &str, field: &'static str, line: usize) -> Result<f64, AlmanacError> {
    let normalized;
    let slice = if token.contains(['D', 'd']) {
        normalized = token.replace(['D', 'd'], "E");
        normalized.as_str()
    } else {
        token
    };
    validate::strict_f64(slice, field).map_err(|error| AlmanacError::MalformedField { line, error })
}
