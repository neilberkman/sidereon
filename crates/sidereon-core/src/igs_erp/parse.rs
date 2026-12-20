use crate::validate;

use super::{
    ErpCorrelations, ErpError, ErpLodConvention, ErpNutationOffset, ErpUt1Convention, IgsErpFile,
    IgsErpHeader, IgsErpRecord, IGS_ERP_ARCSEC_TO_RAD,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NutationColumns {
    None,
    DpsiDeps { has_sigmas: bool },
    DxDy { has_sigmas: bool },
}

#[derive(Debug, Clone, Copy)]
struct SectionSchema {
    ut1_convention: ErpUt1Convention,
    lod_convention: ErpLodConvention,
    has_correlations: bool,
    correlation_scale: f64,
    nutation: NutationColumns,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseState {
    ExpectVersion,
    ExpectColumnHeader,
    ExpectUnitsOrData,
    Data,
}

pub(super) fn parse_igs_erp(text: &str) -> Result<IgsErpFile, ErpError> {
    let mut state = ParseState::ExpectVersion;
    let mut comments = Vec::new();
    let mut file_conventions: Option<(ErpUt1Convention, ErpLodConvention)> = None;
    let mut current_schema: Option<SectionSchema> = None;
    let mut records: Vec<IgsErpRecord> = Vec::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim_end_matches('\r').trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(version) = parse_version_line(trimmed) {
            if version != 2 {
                return Err(ErpError::UnsupportedVersion {
                    line: line_no,
                    reason: "only IGS ERP version 2 is supported",
                });
            }
            state = ParseState::ExpectColumnHeader;
            current_schema = None;
            continue;
        }

        match state {
            ParseState::ExpectVersion => {
                return Err(ErpError::UnsupportedVersion {
                    line: line_no,
                    reason: "expected 'version 2' header at start of IGS ERP file",
                });
            }
            ParseState::ExpectColumnHeader => {
                if is_column_header_line(trimmed) {
                    let schema = parse_column_header(trimmed, line_no)?;
                    if let Some((expected_ut1, expected_lod)) = file_conventions {
                        if expected_ut1 != schema.ut1_convention
                            || expected_lod != schema.lod_convention
                        {
                            return Err(ErpError::MixedConventions { line: line_no });
                        }
                    } else {
                        file_conventions = Some((schema.ut1_convention, schema.lod_convention));
                    }
                    current_schema = Some(schema);
                    state = ParseState::ExpectUnitsOrData;
                } else {
                    comments.push(trimmed.to_string());
                }
            }
            ParseState::ExpectUnitsOrData => {
                if looks_like_numeric_row(trimmed) {
                    let schema = current_schema.ok_or(ErpError::InvalidHeader {
                        line: line_no,
                        reason: "missing column header before data",
                    })?;
                    let record = parse_data_row(trimmed, line_no, schema)?;
                    push_checked_record(&mut records, record, line_no)?;
                    state = ParseState::Data;
                } else {
                    // Units line (e.g. `E-6"  E-6"  E-7S ... E-2  E-2  E-2`).
                    if let Some(schema) = current_schema.as_mut() {
                        refine_schema_from_units_line(schema, trimmed);
                    }
                    state = ParseState::Data;
                }
            }
            ParseState::Data => {
                let schema = current_schema.ok_or(ErpError::InvalidHeader {
                    line: line_no,
                    reason: "missing column header before data",
                })?;
                if !looks_like_numeric_row(trimmed) {
                    return Err(ErpError::MalformedLine {
                        line: line_no,
                        reason: "unexpected non-numeric line in IGS ERP data section",
                    });
                }
                let record = parse_data_row(trimmed, line_no, schema)?;
                push_checked_record(&mut records, record, line_no)?;
            }
        }
    }

    let Some((ut1_convention, lod_convention)) = file_conventions else {
        return Err(if state == ParseState::ExpectVersion {
            ErpError::EmptyInput
        } else {
            ErpError::InvalidHeader {
                line: 1,
                reason: "missing IGS ERP column header line",
            }
        });
    };

    if records.is_empty() {
        return Err(ErpError::EmptyInput);
    }

    Ok(IgsErpFile {
        header: IgsErpHeader {
            version: 2,
            ut1_convention,
            lod_convention,
            comments,
        },
        records,
    })
}

fn push_checked_record(
    records: &mut Vec<IgsErpRecord>,
    record: IgsErpRecord,
    line: usize,
) -> Result<(), ErpError> {
    if let Some(prev) = records.last() {
        if record.mjd_utc < prev.mjd_utc {
            return Err(ErpError::MalformedLine {
                line,
                reason: "ERP record MJDs must be non-decreasing",
            });
        }
    }
    records.push(record);
    Ok(())
}

fn parse_version_line(trimmed: &str) -> Option<u32> {
    let mut parts = trimmed.split_whitespace();
    let first = parts.next()?;
    if !first.eq_ignore_ascii_case("version") {
        return None;
    }
    let second = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let ver = second.parse::<u32>().ok()?;
    Some(ver)
}

fn is_column_header_line(trimmed: &str) -> bool {
    let Some(first) = trimmed.split_whitespace().next() else {
        return false;
    };
    first.eq_ignore_ascii_case("mjd")
}

fn normalize_header_tokens(header_line: &str) -> Vec<String> {
    let upper = header_line.to_ascii_uppercase();
    let raw_tokens: Vec<&str> = upper.split_whitespace().collect();
    let mut normalized = Vec::with_capacity(raw_tokens.len());
    let mut i = 0usize;
    while i < raw_tokens.len() {
        let tok = raw_tokens[i];
        // Handle spaced UT1 headers like GFZ's `UT1 -TAI` or `UT1R -UTC`.
        if matches!(tok, "UT1" | "UT1R" | "UT1S") && i + 1 < raw_tokens.len() {
            let next = raw_tokens[i + 1];
            if matches!(next, "-TAI" | "-UTC" | "TAI" | "UTC") {
                normalized.push(format!("{tok}{next}"));
                i += 2;
                continue;
            }
        }
        normalized.push(tok.to_string());
        i += 1;
    }
    normalized
}

fn parse_column_header(line: &str, line_no: usize) -> Result<SectionSchema, ErpError> {
    let tokens = normalize_header_tokens(line);
    if tokens.len() < 5 || tokens[0] != "MJD" {
        return Err(ErpError::InvalidHeader {
            line: line_no,
            reason: "column header must declare at least MJD, Xpole, Ypole, UT1, and LOD",
        });
    }

    let ut1_convention = match tokens[3].as_str() {
        "UT1-UTC" | "UT1UTC" => ErpUt1Convention::Ut1MinusUtc,
        "UT1-TAI" | "UT1TAI" => ErpUt1Convention::Ut1MinusTai,
        "UT1R-UTC" | "UT1RUTC" => ErpUt1Convention::Ut1rMinusUtc,
        "UT1R-TAI" | "UT1RTAI" => ErpUt1Convention::Ut1rMinusTai,
        "UT1S-UTC" | "UT1SUTC" => ErpUt1Convention::Ut1sMinusUtc,
        "UT1S-TAI" | "UT1STAI" => ErpUt1Convention::Ut1sMinusTai,
        _ => {
            return Err(ErpError::InvalidHeader {
                line: line_no,
                reason: "unrecognized or ambiguous UT1 convention column (expected UT1-UTC, UT1-TAI, UT1R-UTC, UT1R-TAI, UT1S-UTC, or UT1S-TAI)",
            });
        }
    };

    let lod_convention = match tokens[4].as_str() {
        "LOD" => ErpLodConvention::Lod,
        "LODR" => ErpLodConvention::LodR,
        "LODS" => ErpLodConvention::LodS,
        _ => {
            return Err(ErpError::InvalidHeader {
                line: line_no,
                reason: "unrecognized LOD column (expected LOD, LODR, or LODS)",
            });
        }
    };

    let has_c_corr = tokens.iter().any(|t| t == "C-XY");
    let has_xycor = tokens.iter().any(|t| t == "XYCOR");
    let has_correlations = has_c_corr || has_xycor;
    // CODE `C-XY C-XT C-YT` uses E-2 units by default (also confirmed on units line);
    // JPL `XYCor XUTCor` uses unscaled floats.
    let correlation_scale = if has_c_corr { 1.0e-2 } else { 1.0 };

    let has_dpsi = tokens.iter().any(|t| t == "DPSI");
    let has_deps = tokens.iter().any(|t| t == "DEPS");
    let has_dx = tokens.iter().any(|t| t == "DX" || t == "D-X");
    let has_dy = tokens.iter().any(|t| t == "DY" || t == "D-Y");

    let nutation = if has_dpsi && has_deps {
        let has_sigmas = tokens
            .iter()
            .any(|t| matches!(t.as_str(), "S-DP" | "DPSISIG" | "SDPSI" | "DP-SIG"));
        NutationColumns::DpsiDeps { has_sigmas }
    } else if has_dx && has_dy {
        let has_sigmas = tokens
            .iter()
            .any(|t| matches!(t.as_str(), "S-DX" | "DXSIG" | "SDX" | "DX-SIG"));
        NutationColumns::DxDy { has_sigmas }
    } else {
        NutationColumns::None
    };

    Ok(SectionSchema {
        ut1_convention,
        lod_convention,
        has_correlations,
        correlation_scale,
        nutation,
    })
}

fn refine_schema_from_units_line(schema: &mut SectionSchema, units_line: &str) {
    if !schema.has_correlations {
        return;
    }
    let upper = units_line.to_ascii_uppercase();
    if upper.contains("E-2") || upper.contains("10**-2") {
        schema.correlation_scale = 1.0e-2;
    }
}

fn looks_like_numeric_row(line: &str) -> bool {
    let mut has_digit = false;
    for byte in line.bytes() {
        match byte {
            b'0'..=b'9' => has_digit = true,
            b'.' | b'-' | b'+' | b' ' | b'\t' | b'e' | b'E' => {}
            _ => return false,
        }
    }
    has_digit
}

fn parse_data_row(
    line: &str,
    line_no: usize,
    schema: SectionSchema,
) -> Result<IgsErpRecord, ErpError> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < 5 {
        return Err(ErpError::MalformedLine {
            line: line_no,
            reason: "ERP data row requires at least 5 columns (MJD, Xpole, Ypole, UT1, LOD)",
        });
    }

    let mjd_utc = parse_f64(tokens[0], "mjd_utc", line_no)?;
    let xp_uas = parse_f64(tokens[1], "xp", line_no)?;
    let yp_uas = parse_f64(tokens[2], "yp", line_no)?;
    let ut1_tenth_us = parse_f64(tokens[3], "ut1", line_no)?;
    let lod_tenth_us_d = parse_f64(tokens[4], "lod", line_no)?;

    // Exact left-to-right scaling matching RTKLIB `readerp`: `v[i] * 1E-6 * AS2R`.
    let xp_rad = (xp_uas * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD;
    let yp_rad = (yp_uas * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD;
    let ut1_s = ut1_tenth_us * 1.0e-7;
    let lod_s_d = lod_tenth_us_d * 1.0e-7;

    let mut xp_sigma_rad = None;
    let mut yp_sigma_rad = None;
    let mut ut1_sigma_s = None;
    let mut lod_sigma_s_d = None;
    if tokens.len() >= 9 {
        xp_sigma_rad =
            Some((parse_f64(tokens[5], "xp_sigma", line_no)? * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD);
        yp_sigma_rad =
            Some((parse_f64(tokens[6], "yp_sigma", line_no)? * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD);
        ut1_sigma_s = Some(parse_f64(tokens[7], "ut1_sigma", line_no)? * 1.0e-7);
        lod_sigma_s_d = Some(parse_f64(tokens[8], "lod_sigma", line_no)? * 1.0e-7);
    } else if tokens.len() > 5 {
        return Err(ErpError::MalformedLine {
            line: line_no,
            reason: "partial sigma columns in ERP data row",
        });
    }

    let mut nr = None;
    let mut nf = None;
    let mut nt = None;
    if tokens.len() >= 12 {
        nr = Some(parse_u32(tokens[9], "nr", line_no)?);
        nf = Some(parse_u32(tokens[10], "nf", line_no)?);
        nt = Some(parse_u32(tokens[11], "nt", line_no)?);
    } else if tokens.len() > 9 {
        return Err(ErpError::MalformedLine {
            line: line_no,
            reason: "partial station/satellite count columns (Nr Nf Nt) in ERP data row",
        });
    }

    let mut xpr_rad_d = None;
    let mut ypr_rad_d = None;
    if tokens.len() >= 14 {
        xpr_rad_d = Some((parse_f64(tokens[12], "xpr", line_no)? * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD);
        ypr_rad_d = Some((parse_f64(tokens[13], "ypr", line_no)? * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD);
    } else if tokens.len() > 12 {
        return Err(ErpError::MalformedLine {
            line: line_no,
            reason: "partial pole rate columns (Xrt Yrt) in ERP data row",
        });
    }

    let mut xpr_sigma_rad_d = None;
    let mut ypr_sigma_rad_d = None;
    if tokens.len() >= 16 {
        xpr_sigma_rad_d =
            Some((parse_f64(tokens[14], "xpr_sigma", line_no)? * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD);
        ypr_sigma_rad_d =
            Some((parse_f64(tokens[15], "ypr_sigma", line_no)? * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD);
    } else if tokens.len() > 14 {
        return Err(ErpError::MalformedLine {
            line: line_no,
            reason: "partial pole rate sigma columns (Xrtsig Yrtsig) in ERP data row",
        });
    }

    let mut cursor = 16usize;
    let mut correlations = None;
    if schema.has_correlations && cursor < tokens.len() {
        let remaining = tokens.len() - cursor;
        let nutation_cols = match schema.nutation {
            NutationColumns::None => 0,
            NutationColumns::DpsiDeps { has_sigmas } | NutationColumns::DxDy { has_sigmas } => {
                if has_sigmas {
                    4
                } else {
                    2
                }
            }
        };
        if remaining < nutation_cols + 2 {
            return Err(ErpError::MalformedLine {
                line: line_no,
                reason: "truncated correlation columns in ERP data row",
            });
        }
        let corr_cols = remaining - nutation_cols;
        if corr_cols != 2 && corr_cols != 3 {
            return Err(ErpError::MalformedLine {
                line: line_no,
                reason: "expected 2 or 3 correlation columns in ERP data row",
            });
        }
        let xy = parse_f64(tokens[cursor], "corr_xy", line_no)? * schema.correlation_scale;
        let x_ut1 =
            parse_f64(tokens[cursor + 1], "corr_x_ut1", line_no)? * schema.correlation_scale;
        let y_ut1 = if corr_cols == 3 {
            Some(parse_f64(tokens[cursor + 2], "corr_y_ut1", line_no)? * schema.correlation_scale)
        } else {
            None
        };
        cursor += corr_cols;
        correlations = Some(ErpCorrelations { xy, x_ut1, y_ut1 });
    }

    let mut nutation = None;
    if cursor < tokens.len() {
        match schema.nutation {
            NutationColumns::DpsiDeps { has_sigmas } => {
                let needed = if has_sigmas { 4 } else { 2 };
                if tokens.len() - cursor < needed {
                    return Err(ErpError::MalformedLine {
                        line: line_no,
                        reason: "truncated dpsi/deps columns in ERP data row",
                    });
                }
                if tokens.len() - cursor > needed {
                    return Err(ErpError::MalformedLine {
                        line: line_no,
                        reason: "unexpected trailing columns after dpsi/deps in ERP data row",
                    });
                }
                let dpsi_rad =
                    (parse_f64(tokens[cursor], "dpsi", line_no)? * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD;
                let deps_rad = (parse_f64(tokens[cursor + 1], "deps", line_no)? * 1.0e-6)
                    * IGS_ERP_ARCSEC_TO_RAD;
                let (dpsi_sigma_rad, deps_sigma_rad) = if has_sigmas {
                    (
                        Some(
                            (parse_f64(tokens[cursor + 2], "dpsi_sigma", line_no)? * 1.0e-6)
                                * IGS_ERP_ARCSEC_TO_RAD,
                        ),
                        Some(
                            (parse_f64(tokens[cursor + 3], "deps_sigma", line_no)? * 1.0e-6)
                                * IGS_ERP_ARCSEC_TO_RAD,
                        ),
                    )
                } else {
                    (None, None)
                };
                nutation = Some(ErpNutationOffset::DpsiDeps {
                    dpsi_rad,
                    deps_rad,
                    dpsi_sigma_rad,
                    deps_sigma_rad,
                });
            }
            NutationColumns::DxDy { has_sigmas } => {
                let needed = if has_sigmas { 4 } else { 2 };
                if tokens.len() - cursor < needed {
                    return Err(ErpError::MalformedLine {
                        line: line_no,
                        reason: "truncated dX/dY columns in ERP data row",
                    });
                }
                if tokens.len() - cursor > needed {
                    return Err(ErpError::MalformedLine {
                        line: line_no,
                        reason: "unexpected trailing columns after dX/dY in ERP data row",
                    });
                }
                let dx_rad =
                    (parse_f64(tokens[cursor], "dx", line_no)? * 1.0e-6) * IGS_ERP_ARCSEC_TO_RAD;
                let dy_rad = (parse_f64(tokens[cursor + 1], "dy", line_no)? * 1.0e-6)
                    * IGS_ERP_ARCSEC_TO_RAD;
                let (dx_sigma_rad, dy_sigma_rad) = if has_sigmas {
                    (
                        Some(
                            (parse_f64(tokens[cursor + 2], "dx_sigma", line_no)? * 1.0e-6)
                                * IGS_ERP_ARCSEC_TO_RAD,
                        ),
                        Some(
                            (parse_f64(tokens[cursor + 3], "dy_sigma", line_no)? * 1.0e-6)
                                * IGS_ERP_ARCSEC_TO_RAD,
                        ),
                    )
                } else {
                    (None, None)
                };
                nutation = Some(ErpNutationOffset::DxDy {
                    dx_rad,
                    dy_rad,
                    dx_sigma_rad,
                    dy_sigma_rad,
                });
            }
            NutationColumns::None => {
                // Validate any undeclared trailing columns are at least finite floats.
                for tok in &tokens[cursor..] {
                    let _ = parse_f64(tok, "trailing_column", line_no)?;
                }
            }
        }
    }

    Ok(IgsErpRecord {
        mjd_utc,
        xp_rad,
        yp_rad,
        ut1_s,
        lod_s_d,
        xp_sigma_rad,
        yp_sigma_rad,
        ut1_sigma_s,
        lod_sigma_s_d,
        nr,
        nf,
        nt,
        xpr_rad_d,
        ypr_rad_d,
        xpr_sigma_rad_d,
        ypr_sigma_rad_d,
        correlations,
        nutation,
    })
}

fn parse_f64(token: &str, field: &'static str, line: usize) -> Result<f64, ErpError> {
    validate::strict_f64(token, field).map_err(|error| ErpError::MalformedField { line, error })
}

fn parse_u32(token: &str, field: &'static str, line: usize) -> Result<u32, ErpError> {
    validate::strict_int::<u32>(token, field)
        .map_err(|error| ErpError::MalformedField { line, error })
}
