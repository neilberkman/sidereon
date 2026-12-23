use crate::astro::constants::time::{SECONDS_PER_DAY, SECONDS_PER_DAY_I64};
use crate::astro::frames::{Iers2010EopSample, PolarMotionSample};
use crate::astro::time::civil::{J2000_MIDNIGHT_JD, J2000_NOON_OFFSET_S};
use crate::astro::time::eop::MissingFieldPolicy;
use crate::astro::time::model::{Instant, TimeScale};
use crate::astro::time::scales::{
    lookup_jd_on_day, tai_utc_offset_s, tdb_minus_tt_seconds, utc_lookup_jd_from_mjd,
    TDB_TCB_OFFSET_TDB0_S, TDB_TCB_RATE_L_B, TT_TCG_RATE_L_G,
};
use crate::astro::time::RtklibEpoch;

use super::zonal_tides::{zonal_tide_ut1r_correction, zonal_tide_ut1s_correction};
use super::{
    tt_julian_centuries_from_utc_mjd, ErpError, ErpLodConvention, ErpNutationOffset,
    ErpUt1Convention, IgsErpFile, IgsErpRecord, IGS_ERP_ARCSEC_TO_RAD, J2000_MJD, MJD_TO_JD_OFFSET,
    TT_MINUS_TAI_S,
};

/// Largest interval between adjacent records that
/// [`IgsErpFile::to_iers2010_eop_samples`] fills with daily samples, in days.
/// The coarsest spacing of a published IERS series (EOP C01 before 1890) is
/// 0.1 Julian year, 36.525 days, before the rounding of the printed dates. IGS
/// products have a record for every day or half day. The number of samples is
/// therefore at most 37 for each record.
const MAX_DAILY_EXPORT_GAP_DAYS: f64 = 37.0;

/// TAI - GPS time, seconds.
const TAI_MINUS_GPS_S: f64 = 19.0;

/// Policy governing how regularized `UT1R`/`LODR` or `UT1S`/`LODS` columns
/// (zonal Earth tides removed) are handled during evaluation and provider
/// conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ErpZonalTidePolicy {
    /// Refuse files with zonal tides removed (`UT1R`, `UT1S`, `LODR`, `LODS`)
    /// with [`ErpError::ZonalTidesRemoved`] so regularized quantities are never
    /// silently treated as full `UT1`/`LOD`. This is the default.
    #[default]
    RefuseRegularized,
    /// Restore zonal Earth tides per IERS Conventions (2010) Chapter 8 Table
    /// 8.1 (`RG_ZONT2` / `FUNDARG`): 41 terms (< 35 days) for `UT1R`/`LODR` and
    /// all 62 terms for `UT1S`/`LODS`.
    RestoreIers2010,
}

/// Policy governing queries outside the closed MJD span of an [`IgsErpFile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ErpOutOfRangePolicy {
    /// Refuse queries outside `[first_mjd, last_mjd]` with
    /// [`ErpError::OutOfCoverage`]. This is the default.
    #[default]
    Strict,
    /// Extrapolate linearly from the nearest boundary record using `xpr`,
    /// `ypr`, and `-lod`, matching RTKLIB `geterp` bit for bit.
    ExtrapolateRtklib,
}

/// Evaluation options for [`IgsErpFile::evaluate_with_options`] and
/// [`IgsErpFile::evaluate_at_utc_mjd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ErpEvalOptions {
    /// Handling of regularized `UT1R`/`LODR` and `UT1S`/`LODS` series.
    pub zonal_tide_policy: ErpZonalTidePolicy,
    /// Handling of query epochs outside the file's closed MJD coverage.
    pub out_of_range_policy: ErpOutOfRangePolicy,
}

impl ErpEvalOptions {
    /// Creates default strict options (`RefuseRegularized`, `Strict`).
    pub const fn new() -> Self {
        Self {
            zonal_tide_policy: ErpZonalTidePolicy::RefuseRegularized,
            out_of_range_policy: ErpOutOfRangePolicy::Strict,
        }
    }

    /// Creates options matching RTKLIB `geterp` boundary extrapolation while
    /// still refusing regularized `UT1R`/`LODR` unless restored.
    pub const fn rtklib_compatible() -> Self {
        Self {
            zonal_tide_policy: ErpZonalTidePolicy::RefuseRegularized,
            out_of_range_policy: ErpOutOfRangePolicy::ExtrapolateRtklib,
        }
    }

    /// Sets the zonal-tide handling policy.
    pub const fn with_zonal_tide_policy(mut self, policy: ErpZonalTidePolicy) -> Self {
        self.zonal_tide_policy = policy;
        self
    }

    /// Sets the out-of-range handling policy.
    pub const fn with_out_of_range_policy(mut self, policy: ErpOutOfRangePolicy) -> Self {
        self.out_of_range_policy = policy;
        self
    }
}

/// Evaluated Earth rotation parameters at one epoch (always full, non-regularized
/// `UT1` and `LOD`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ErpValue {
    /// Query epoch expressed as UTC Modified Julian Date. An epoch inside an
    /// inserted second has the date of the same fraction of the second after it.
    pub mjd_utc: f64,
    /// Terrestrial pole X coordinate, radians.
    pub xp_rad: f64,
    /// Terrestrial pole Y coordinate, radians.
    pub yp_rad: f64,
    /// Full `UT1 - UTC`, seconds. It steps by one second at `00:00:00` UTC: an
    /// epoch inside an inserted second has the value before the step.
    pub ut1_minus_utc_s: f64,
    /// Full `UT1 - TAI`, seconds.
    pub ut1_minus_tai_s: f64,
    /// Full excess length of day `LOD`, seconds per day.
    pub lod_s_d: f64,
    /// Pole X rate, radians per day (interpolated or boundary rate when present).
    pub xpr_rad_d: Option<f64>,
    /// Pole Y rate, radians per day (interpolated or boundary rate when present).
    pub ypr_rad_d: Option<f64>,
    /// `true` when the epoch lay outside `[first_mjd, last_mjd]` and was
    /// extrapolated under [`ErpOutOfRangePolicy::ExtrapolateRtklib`].
    pub extrapolated: bool,
    /// `true` when IERS 2010 zonal Earth tides were restored onto a
    /// regularized `UT1R`/`LODR` or `UT1S`/`LODS` source series.
    pub zonal_tides_restored: bool,
}

impl ErpValue {
    /// Pole X coordinate in arcseconds.
    pub fn xp_arcsec(&self) -> f64 {
        self.xp_rad / IGS_ERP_ARCSEC_TO_RAD
    }

    /// Pole Y coordinate in arcseconds.
    pub fn yp_arcsec(&self) -> f64 {
        self.yp_rad / IGS_ERP_ARCSEC_TO_RAD
    }
}

pub(super) fn restore_zonal_tides(file: &IgsErpFile) -> Result<IgsErpFile, ErpError> {
    if !file.has_zonal_tides_removed() {
        return Ok(file.clone());
    }

    let mut out = file.clone();
    for record in &mut out.records {
        if !record.mjd_utc.is_finite() || !record.ut1_s.is_finite() || !record.lod_s_d.is_finite() {
            return Err(ErpError::InvalidInput {
                field: "records",
                reason: "ERP record MJD, UT1, and LOD must be finite",
            });
        }
        let t_jc = record.tt_julian_centuries();
        match file.header.ut1_convention {
            ErpUt1Convention::Ut1rMinusUtc | ErpUt1Convention::Ut1rMinusTai => {
                let corr = zonal_tide_ut1r_correction(t_jc)?;
                record.ut1_s += corr.dut1_s;
            }
            ErpUt1Convention::Ut1sMinusUtc | ErpUt1Convention::Ut1sMinusTai => {
                let corr = zonal_tide_ut1s_correction(t_jc)?;
                record.ut1_s += corr.dut1_s;
            }
            ErpUt1Convention::Ut1MinusUtc | ErpUt1Convention::Ut1MinusTai => {}
        }
        match file.header.lod_convention {
            ErpLodConvention::LodR => {
                let corr = zonal_tide_ut1r_correction(t_jc)?;
                record.lod_s_d += corr.dlod_s_d;
            }
            ErpLodConvention::LodS => {
                let corr = zonal_tide_ut1s_correction(t_jc)?;
                record.lod_s_d += corr.dlod_s_d;
            }
            ErpLodConvention::Lod => {}
        }
        if !record.ut1_s.is_finite() || !record.lod_s_d.is_finite() {
            return Err(ErpError::InvalidInput {
                field: "records",
                reason: "restored UT1 or LOD is not finite",
            });
        }
    }

    out.header.ut1_convention = file.header.ut1_convention.full_convention();
    out.header.lod_convention = ErpLodConvention::Lod;
    Ok(out)
}

pub(super) fn evaluate_instant(
    file: &IgsErpFile,
    epoch: Instant,
    options: ErpEvalOptions,
) -> Result<ErpValue, ErpError> {
    let (mjd_utc, tai_minus_utc_s) = instant_to_utc_mjd(epoch)?;
    evaluate_at(file, mjd_utc, tai_minus_utc_s, options)
}

pub(super) fn evaluate_utc_mjd(
    file: &IgsErpFile,
    mjd_utc: f64,
    options: ErpEvalOptions,
) -> Result<ErpValue, ErpError> {
    let tai_minus_utc_s = tai_utc_offset_s(utc_lookup_jd_from_mjd(mjd_utc));
    evaluate_at(file, mjd_utc, tai_minus_utc_s, options)
}

/// `tai_utc_q` is the `TAI - UTC` of the query. It is not looked up from
/// `mjd_utc`, which an epoch inside an inserted second shares with the second
/// after it.
fn evaluate_at(
    file: &IgsErpFile,
    mjd_utc: f64,
    tai_utc_q: f64,
    options: ErpEvalOptions,
) -> Result<ErpValue, ErpError> {
    if !mjd_utc.is_finite() {
        return Err(ErpError::InvalidInput {
            field: "mjd_utc",
            reason: "must be finite",
        });
    }
    if file.records.is_empty() {
        return Err(ErpError::EmptyInput);
    }

    let regularized = file.has_zonal_tides_removed();
    if regularized && options.zonal_tide_policy == ErpZonalTidePolicy::RefuseRegularized {
        return Err(ErpError::ZonalTidesRemoved {
            ut1: file.header.ut1_convention,
            lod: file.header.lod_convention,
        });
    }

    let first = &file.records[0];
    let last = &file.records[file.records.len() - 1];
    if !first.mjd_utc.is_finite() || !last.mjd_utc.is_finite() {
        return Err(ErpError::InvalidInput {
            field: "mjd_utc",
            reason: "ERP record MJDs must be finite",
        });
    }

    if mjd_utc < first.mjd_utc || mjd_utc > last.mjd_utc {
        match options.out_of_range_policy {
            ErpOutOfRangePolicy::Strict => {
                return Err(ErpError::OutOfCoverage {
                    requested_mjd: mjd_utc,
                    first_mjd: first.mjd_utc,
                    last_mjd: last.mjd_utc,
                });
            }
            ErpOutOfRangePolicy::ExtrapolateRtklib => {
                let boundary = if mjd_utc <= first.mjd_utc {
                    first
                } else {
                    last
                };
                return extrapolate_from_record(file, boundary, mjd_utc, tai_utc_q, regularized);
            }
        }
    }

    if file.records.len() == 1 || mjd_utc == first.mjd_utc {
        return eval_exact_record(file, first, mjd_utc, tai_utc_q, regularized);
    }
    if mjd_utc == last.mjd_utc {
        return eval_exact_record(file, last, mjd_utc, tai_utc_q, regularized);
    }

    // Binary search matching RTKLIB `geterp`.
    let mut j = 0usize;
    let mut k = file.records.len() - 1;
    while j < k - 1 {
        let mid = (j + k) / 2;
        if mjd_utc < file.records[mid].mjd_utc {
            k = mid;
        } else {
            j = mid;
        }
    }

    let r0 = &file.records[j];
    let r1 = &file.records[j + 1];
    let a = interpolation_fraction(mjd_utc, r0.mjd_utc, r1.mjd_utc)?;
    let one_minus_a = 1.0 - a;

    let xp_rad = one_minus_a * r0.xp_rad + a * r1.xp_rad;
    let yp_rad = one_minus_a * r0.yp_rad + a * r1.yp_rad;
    let xpr_rad_d = r0
        .xpr_rad_d
        .zip(r1.xpr_rad_d)
        .map(|(v0, v1)| one_minus_a * v0 + a * v1);
    let ypr_rad_d = r0
        .ypr_rad_d
        .zip(r1.ypr_rad_d)
        .map(|(v0, v1)| one_minus_a * v0 + a * v1);

    let (u0_utc, l0) = record_ut1_utc_and_lod(file, r0, regularized)?;
    let (u1_utc, l1) = record_ut1_utc_and_lod(file, r1, regularized)?;

    // Unwrap any leap-second step between r0 and r1 so interpolation across a
    // UTC leap second stays continuous in UT1-TAI while preserving exact
    // RTKLIB `(1-a)*u0 + a*u1` arithmetic on every non-leap interval.
    let tai_utc_0 = tai_utc_offset_s(utc_lookup_jd_from_mjd(r0.mjd_utc));
    let tai_utc_1 = tai_utc_offset_s(utc_lookup_jd_from_mjd(r1.mjd_utc));
    let ut1_minus_utc_s = if tai_utc_0 == tai_utc_1 && tai_utc_0 == tai_utc_q {
        one_minus_a * u0_utc + a * u1_utc
    } else {
        let u0_adj = u0_utc + (tai_utc_q - tai_utc_0);
        let u1_adj = u1_utc + (tai_utc_q - tai_utc_1);
        one_minus_a * u0_adj + a * u1_adj
    };
    let ut1_minus_tai_s = ut1_minus_utc_s - tai_utc_q;
    let lod_s_d = one_minus_a * l0 + a * l1;

    validate_erp_value(ErpValue {
        mjd_utc,
        xp_rad,
        yp_rad,
        ut1_minus_utc_s,
        ut1_minus_tai_s,
        lod_s_d,
        xpr_rad_d,
        ypr_rad_d,
        extrapolated: false,
        zonal_tides_restored: regularized,
    })
}

fn interpolation_fraction(mjd_utc: f64, mjd0: f64, mjd1: f64) -> Result<f64, ErpError> {
    if !mjd0.is_finite() || !mjd1.is_finite() {
        return Err(ErpError::InvalidInput {
            field: "mjd_utc",
            reason: "ERP record MJDs must be finite",
        });
    }
    if mjd0 == mjd1 {
        return Ok(0.5);
    }
    let num = mjd_utc - mjd0;
    let den = mjd1 - mjd0;
    let a = if num.is_finite() && den.is_finite() {
        num / den
    } else {
        // Scale both endpoints by 0.5 when `mjd1 - mjd0` overflows `f64::MAX`.
        let scaled_num = mjd_utc * 0.5 - mjd0 * 0.5;
        let scaled_den = mjd1 * 0.5 - mjd0 * 0.5;
        scaled_num / scaled_den
    };
    if !a.is_finite() {
        return Err(ErpError::InvalidInput {
            field: "mjd_utc",
            reason: "interpolation fraction is not finite",
        });
    }
    Ok(a)
}

fn validate_erp_value(value: ErpValue) -> Result<ErpValue, ErpError> {
    if !value.mjd_utc.is_finite()
        || !value.xp_rad.is_finite()
        || !value.yp_rad.is_finite()
        || !value.ut1_minus_utc_s.is_finite()
        || !value.ut1_minus_tai_s.is_finite()
        || !value.lod_s_d.is_finite()
        || !value.xpr_rad_d.is_none_or(f64::is_finite)
        || !value.ypr_rad_d.is_none_or(f64::is_finite)
    {
        return Err(ErpError::InvalidInput {
            field: "mjd_utc",
            reason: "evaluated ERP value is not finite",
        });
    }
    Ok(value)
}

fn extrapolate_add(base: f64, rate: f64, mjd_utc: f64, rec_mjd: f64) -> Option<f64> {
    let day = mjd_utc - rec_mjd;
    let value = if day.is_finite() {
        let delta = rate * day;
        if delta.is_finite() {
            base + delta
        } else {
            let half = rate * (day * 0.5);
            (base + half) + half
        }
    } else {
        let half_day = mjd_utc * 0.5 - rec_mjd * 0.5;
        let half_delta = rate * half_day;
        (base + half_delta) + half_delta
    };
    value.is_finite().then_some(value)
}

fn extrapolate_sub(base: f64, rate: f64, mjd_utc: f64, rec_mjd: f64) -> Option<f64> {
    let day = mjd_utc - rec_mjd;
    let value = if day.is_finite() {
        let delta = rate * day;
        if delta.is_finite() {
            base - delta
        } else {
            let half = rate * (day * 0.5);
            (base - half) - half
        }
    } else {
        let half_day = mjd_utc * 0.5 - rec_mjd * 0.5;
        let half_delta = rate * half_day;
        (base - half_delta) - half_delta
    };
    value.is_finite().then_some(value)
}

fn eval_exact_record(
    file: &IgsErpFile,
    rec: &IgsErpRecord,
    mjd_utc: f64,
    tai_utc_q: f64,
    restore_tides: bool,
) -> Result<ErpValue, ErpError> {
    let (record_ut1_utc_s, lod_s_d) = record_ut1_utc_and_lod(file, rec, restore_tides)?;
    let tai_utc_rec = tai_utc_offset_s(utc_lookup_jd_from_mjd(rec.mjd_utc));
    let ut1_minus_utc_s = if tai_utc_rec == tai_utc_q {
        record_ut1_utc_s
    } else {
        record_ut1_utc_s + (tai_utc_q - tai_utc_rec)
    };
    validate_erp_value(ErpValue {
        mjd_utc,
        xp_rad: rec.xp_rad,
        yp_rad: rec.yp_rad,
        ut1_minus_utc_s,
        ut1_minus_tai_s: ut1_minus_utc_s - tai_utc_q,
        lod_s_d,
        xpr_rad_d: rec.xpr_rad_d,
        ypr_rad_d: rec.ypr_rad_d,
        extrapolated: false,
        zonal_tides_restored: restore_tides,
    })
}

fn extrapolate_from_record(
    file: &IgsErpFile,
    rec: &IgsErpRecord,
    mjd_utc: f64,
    tai_utc_q: f64,
    restore_tides: bool,
) -> Result<ErpValue, ErpError> {
    let (base_ut1_utc, base_lod) = record_ut1_utc_and_lod(file, rec, restore_tides)?;
    let overflow_err = |field: &'static str| ErpError::InvalidInput {
        field,
        reason: "extrapolated ERP value is not finite",
    };
    let xpr = rec.xpr_rad_d.unwrap_or(0.0);
    let ypr = rec.ypr_rad_d.unwrap_or(0.0);
    let xp_rad =
        extrapolate_add(rec.xp_rad, xpr, mjd_utc, rec.mjd_utc).ok_or_else(|| overflow_err("xp"))?;
    let yp_rad =
        extrapolate_add(rec.yp_rad, ypr, mjd_utc, rec.mjd_utc).ok_or_else(|| overflow_err("yp"))?;
    let tai_utc_rec = tai_utc_offset_s(utc_lookup_jd_from_mjd(rec.mjd_utc));
    let ut1_base = if tai_utc_rec == tai_utc_q {
        base_ut1_utc
    } else {
        base_ut1_utc + (tai_utc_q - tai_utc_rec)
    };
    let ut1_minus_utc_s = extrapolate_sub(ut1_base, base_lod, mjd_utc, rec.mjd_utc)
        .ok_or_else(|| overflow_err("ut1_minus_utc_s"))?;
    let ut1_minus_tai_s = ut1_minus_utc_s - tai_utc_q;

    validate_erp_value(ErpValue {
        mjd_utc,
        xp_rad,
        yp_rad,
        ut1_minus_utc_s,
        ut1_minus_tai_s,
        lod_s_d: base_lod,
        xpr_rad_d: rec.xpr_rad_d,
        ypr_rad_d: rec.ypr_rad_d,
        extrapolated: true,
        zonal_tides_restored: restore_tides,
    })
}

fn record_ut1_utc_and_lod(
    file: &IgsErpFile,
    rec: &IgsErpRecord,
    restore_tides: bool,
) -> Result<(f64, f64), ErpError> {
    if !rec.mjd_utc.is_finite() || !rec.ut1_s.is_finite() || !rec.lod_s_d.is_finite() {
        return Err(ErpError::InvalidInput {
            field: "records",
            reason: "ERP record MJD, UT1, and LOD must be finite",
        });
    }
    let mut ut1_s = rec.ut1_s;
    let mut lod_s_d = rec.lod_s_d;

    if restore_tides {
        let t_jc = tt_julian_centuries_from_utc_mjd(rec.mjd_utc);
        match file.header.ut1_convention {
            ErpUt1Convention::Ut1rMinusUtc | ErpUt1Convention::Ut1rMinusTai => {
                ut1_s += zonal_tide_ut1r_correction(t_jc)?.dut1_s;
            }
            ErpUt1Convention::Ut1sMinusUtc | ErpUt1Convention::Ut1sMinusTai => {
                ut1_s += zonal_tide_ut1s_correction(t_jc)?.dut1_s;
            }
            ErpUt1Convention::Ut1MinusUtc | ErpUt1Convention::Ut1MinusTai => {}
        }
        match file.header.lod_convention {
            ErpLodConvention::LodR => {
                lod_s_d += zonal_tide_ut1r_correction(t_jc)?.dlod_s_d;
            }
            ErpLodConvention::LodS => {
                lod_s_d += zonal_tide_ut1s_correction(t_jc)?.dlod_s_d;
            }
            ErpLodConvention::Lod => {}
        }
    }

    if file.header.ut1_convention.is_tai_referenced() {
        // Exact RTKLIB `readerp` conversion: `ut1_utc = ut1_tai + (TAI - UTC)`.
        ut1_s += tai_utc_offset_s(utc_lookup_jd_from_mjd(rec.mjd_utc));
    }

    if !ut1_s.is_finite() || !lod_s_d.is_finite() {
        return Err(ErpError::InvalidInput {
            field: "records",
            reason: "evaluated record UT1 or LOD is not finite",
        });
    }

    Ok((ut1_s, lod_s_d))
}

pub(super) fn to_iers2010_eop_samples(
    file: &IgsErpFile,
    tide_policy: ErpZonalTidePolicy,
    missing_celestial_pole: MissingFieldPolicy,
) -> Result<Vec<Iers2010EopSample>, ErpError> {
    if file.records.is_empty() {
        return Err(ErpError::EmptyInput);
    }
    if file.has_zonal_tides_removed() && tide_policy == ErpZonalTidePolicy::RefuseRegularized {
        return Err(ErpError::ZonalTidesRemoved {
            ut1: file.header.ut1_convention,
            lod: file.header.lod_convention,
        });
    }

    let first_mjd = file.records[0].mjd_utc;
    let last_mjd = file.records[file.records.len() - 1].mjd_utc;
    if !first_mjd.is_finite() || !last_mjd.is_finite() {
        return Err(ErpError::InvalidInput {
            field: "mjd_utc",
            reason: "ERP record MJDs must be finite",
        });
    }
    let start_f = first_mjd.ceil();
    let end_f = last_mjd.floor();
    if start_f < f64::from(i32::MIN)
        || start_f > f64::from(i32::MAX)
        || end_f < f64::from(i32::MIN)
        || end_f > f64::from(i32::MAX)
    {
        return Err(ErpError::InvalidInput {
            field: "mjd_utc",
            reason: "MJD exceeds i32 range",
        });
    }
    let start_day = start_f as i64;
    let end_day = end_f as i64;
    if start_day > end_day {
        return Err(ErpError::InvalidInput {
            field: "records",
            reason: "ERP file does not span any midnight-UTC integer MJD",
        });
    }
    // `records` is public, so the order the parser enforces is checked here too.
    if !file.records.windows(2).all(|pair| {
        let gap = pair[1].mjd_utc - pair[0].mjd_utc;
        (0.0..=MAX_DAILY_EXPORT_GAP_DAYS).contains(&gap)
    }) {
        return Err(ErpError::InvalidInput {
            field: "records",
            reason: "adjacent ERP records are out of order or more than 37 days apart",
        });
    }
    let span = (end_day - start_day) as usize + 1;

    let options = ErpEvalOptions::new()
        .with_zonal_tide_policy(tide_policy)
        .with_out_of_range_policy(ErpOutOfRangePolicy::Strict);

    let mut samples = Vec::with_capacity(span);
    for day in start_day..=end_day {
        let mjd_utc = i32::try_from(day).map_err(|_| ErpError::InvalidInput {
            field: "mjd_utc",
            reason: "MJD exceeds i32 range",
        })?;
        let val = evaluate_utc_mjd(file, day as f64, options)?;
        let (dx_arcsec, dy_arcsec) = match interpolated_dx_dy_arcsec(file, day as f64)? {
            Some(offsets) => offsets,
            None => match missing_celestial_pole {
                MissingFieldPolicy::Keep => {
                    (Iers2010EopSample::MISSING, Iers2010EopSample::MISSING)
                }
                MissingFieldPolicy::Zero => (0.0, 0.0),
                MissingFieldPolicy::SkipRow => continue,
            },
        };
        let xp_arcsec = val.xp_arcsec();
        let yp_arcsec = val.yp_arcsec();
        let pole_rates_rad_s = val
            .xpr_rad_d
            .zip(val.ypr_rad_d)
            .map(|(xpr, ypr)| [xpr / SECONDS_PER_DAY, ypr / SECONDS_PER_DAY]);
        if !xp_arcsec.is_finite()
            || !yp_arcsec.is_finite()
            || !pole_rates_rad_s.is_none_or(|[rx, ry]| rx.is_finite() && ry.is_finite())
        {
            return Err(ErpError::InvalidInput {
                field: "records",
                reason: "converted EOP sample contains non-finite value",
            });
        }
        samples.push(Iers2010EopSample {
            mjd_utc,
            xp_arcsec,
            yp_arcsec,
            ut1_minus_utc_s: val.ut1_minus_utc_s,
            lod_s: val.lod_s_d,
            dx_arcsec,
            dy_arcsec,
            pole_rates_rad_s,
        });
    }
    Ok(samples)
}

/// `dX`/`dY` at `mjd_utc` in arcseconds, or `None` if a record that the value
/// depends on does not have them.
fn interpolated_dx_dy_arcsec(
    file: &IgsErpFile,
    mjd_utc: f64,
) -> Result<Option<(f64, f64)>, ErpError> {
    let extract = |rec: &IgsErpRecord| match rec.nutation {
        Some(ErpNutationOffset::DxDy { dx_rad, dy_rad, .. }) => Some((
            dx_rad / IGS_ERP_ARCSEC_TO_RAD,
            dy_rad / IGS_ERP_ARCSEC_TO_RAD,
        )),
        _ => None,
    };
    let check_pair = |pair: Option<(f64, f64)>| match pair {
        Some((dx, dy)) if !dx.is_finite() || !dy.is_finite() => Err(ErpError::InvalidInput {
            field: "nutation",
            reason: "interpolated dX/dY offset is not finite",
        }),
        pair => Ok(pair),
    };
    if file.records.len() == 1 || mjd_utc <= file.records[0].mjd_utc {
        return check_pair(extract(&file.records[0]));
    }
    let last = &file.records[file.records.len() - 1];
    if mjd_utc >= last.mjd_utc {
        return check_pair(extract(last));
    }
    let mut j = 0usize;
    let mut k = file.records.len() - 1;
    while j < k - 1 {
        let mid = (j + k) / 2;
        if mjd_utc < file.records[mid].mjd_utc {
            k = mid;
        } else {
            j = mid;
        }
    }
    let r0 = &file.records[j];
    let r1 = &file.records[j + 1];
    if mjd_utc == r0.mjd_utc {
        return check_pair(extract(r0));
    }
    let (Some((dx0, dy0)), Some((dx1, dy1))) = (extract(r0), extract(r1)) else {
        return Ok(None);
    };
    let a = interpolation_fraction(mjd_utc, r0.mjd_utc, r1.mjd_utc)?;
    check_pair(Some(((1.0 - a) * dx0 + a * dx1, (1.0 - a) * dy0 + a * dy1)))
}

pub(super) fn to_polar_motion_samples(
    file: &IgsErpFile,
) -> Result<Vec<PolarMotionSample>, ErpError> {
    if file.records.is_empty() {
        return Err(ErpError::EmptyInput);
    }
    let mut samples = Vec::with_capacity(file.records.len());
    for rec in &file.records {
        let tt_minus_utc_s = tai_utc_offset_s(utc_lookup_jd_from_mjd(rec.mjd_utc)) + TT_MINUS_TAI_S;
        let tt_j2000_s = (rec.mjd_utc - J2000_MJD) * SECONDS_PER_DAY + tt_minus_utc_s;
        let tdb_j2000_s = tt_j2000_s + tdb_minus_tt_seconds(tt_j2000_s);
        let sample =
            PolarMotionSample::from_arcseconds(tdb_j2000_s, rec.xp_arcsec(), rec.yp_arcsec())?;
        samples.push(sample);
    }
    Ok(samples)
}

/// The UTC Modified Julian Date of an instant and `TAI - UTC` at the instant. An
/// instant in an inserted second has the date of the second after it and the
/// offset of the day before.
fn instant_to_utc_mjd(epoch: Instant) -> Result<(f64, f64), ErpError> {
    let invalid = |reason: &'static str| ErpError::InvalidInput {
        field: "epoch",
        reason,
    };
    let range = || invalid("outside representable range");
    // Inside an inserted second the offset a continuous scale was moved by is one
    // less than that of the day it came to.
    let moved = |continuous: RtklibEpoch, tai_minus_s: f64, utc: RtklibEpoch| {
        let offset_s = continuous.seconds_since(utc) + tai_minus_s;
        (
            utc,
            (tai_minus_utc_on_day(utc) - offset_s - 1.0).abs() < 0.5,
        )
    };
    let from_gps = |gps: RtklibEpoch| gps.gps_to_utc().map(|utc| moved(gps, TAI_MINUS_GPS_S, utc));
    let from_tai = |tai: RtklibEpoch| tai_epoch_to_utc(tai).map(|utc| moved(tai, 0.0, utc));
    let own = RtklibEpoch::from_instant(epoch).ok_or_else(range)?;
    let (utc, inserted_second) = match epoch.scale {
        TimeScale::Utc => (own, epoch.leap_second().is_some()),
        TimeScale::Glonasst => (
            own.checked_shift_seconds(-10_800).ok_or_else(range)?,
            epoch.leap_second().is_some(),
        ),
        TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => from_gps(own).ok_or_else(range)?,
        TimeScale::Bdt => own
            .checked_add_seconds(14.0)
            .and_then(from_gps)
            .ok_or_else(range)?,
        TimeScale::Tai => from_tai(own).ok_or_else(range)?,
        TimeScale::Tt => own
            .checked_add_seconds(-TT_MINUS_TAI_S)
            .and_then(from_tai)
            .ok_or_else(range)?,
        TimeScale::Tdb | TimeScale::Tcg | TimeScale::Tcb => {
            coordinate_epoch_to_tt(own, epoch.scale)
                .and_then(|tt| tt.checked_add_seconds(-TT_MINUS_TAI_S))
                .and_then(from_tai)
                .ok_or_else(range)?
        }
    };
    let (whole, frac) = utc.parts();
    let mjd_utc = J2000_MJD + (whole as f64 + frac) / SECONDS_PER_DAY;
    // The day comes from the whole seconds: the last microseconds of a day round
    // onto the next one in either date.
    let midnight_jd =
        J2000_MIDNIGHT_JD + utc_day(utc) as f64 - f64::from(u8::from(inserted_second));
    let lookup_jd = lookup_jd_on_day(mjd_utc + MJD_TO_JD_OFFSET, midnight_jd);
    Ok((mjd_utc, tai_utc_offset_s(lookup_jd)))
}

fn coordinate_epoch_to_tt(raw: RtklibEpoch, scale: TimeScale) -> Option<RtklibEpoch> {
    let reference = RtklibEpoch::from_valid_civil(1977, 1, 1, 0, 0, TT_MINUS_TAI_S)?;
    let tt_of_tdb = |tdb: RtklibEpoch| {
        let (w, f) = tdb.parts();
        let tdb_s = w as f64 + f;
        let mut tdb_minus_tt = 0.0;
        for _ in 0..3 {
            tdb_minus_tt = tdb_minus_tt_seconds(tdb_s - tdb_minus_tt);
        }
        tdb.checked_add_seconds(-tdb_minus_tt)
    };
    match scale {
        TimeScale::Tcg => {
            let offset = -raw.seconds_since(reference) * TT_TCG_RATE_L_G;
            raw.checked_add_seconds(offset)
        }
        TimeScale::Tdb => tt_of_tdb(raw),
        TimeScale::Tcb => {
            let offset = -raw.seconds_since(reference) * TDB_TCB_RATE_L_B;
            let tdb = raw
                .checked_add_seconds(offset)?
                .checked_add_seconds(TDB_TCB_OFFSET_TDB0_S)?;
            tt_of_tdb(tdb)
        }
        _ => None,
    }
}

/// `TAI - UTC` on the UTC day of an epoch.
fn tai_minus_utc_on_day(utc: RtklibEpoch) -> f64 {
    tai_utc_offset_s(J2000_MIDNIGHT_JD + utc_day(utc) as f64)
}

/// The calendar day of an epoch, counted from that of J2000.
fn utc_day(utc: RtklibEpoch) -> i128 {
    let (whole, frac) = utc.parts();
    let whole_adj = i128::from(whole) + i128::from(frac >= 1.0);
    (whole_adj + i128::from(J2000_NOON_OFFSET_S)).div_euclid(i128::from(SECONDS_PER_DAY_I64))
}

fn tai_epoch_to_utc(tai: RtklibEpoch) -> Option<RtklibEpoch> {
    let first_guess = tai.checked_add_seconds(-tai_minus_utc_on_day(tai))?;
    tai.checked_add_seconds(-tai_minus_utc_on_day(first_guess))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn interpolated_dx_dy_handles_overflowing_mjd_span() {
        let text = "\
version 2
  MJD Xpole Ypole UT1-UTC LOD Xsig Ysig UTsig LODsig Nr Nf Nt Xrt Yrt Xrtsig Yrtsig dX dY
-1e308 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1e308 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 200 -100
";
        let erp = IgsErpFile::parse(text).unwrap();
        let (dx_mid, dy_mid) = interpolated_dx_dy_arcsec(&erp, 0.0).unwrap().unwrap();
        assert!((dx_mid - 100.0e-6).abs() < 1.0e-15);
        assert!((dy_mid - (-50.0e-6)).abs() < 1.0e-15);

        let (dx_hi, dy_hi) = interpolated_dx_dy_arcsec(&erp, 0.9e308).unwrap().unwrap();
        assert!((dx_hi - 190.0e-6).abs() < 1.0e-15);
        assert!((dy_hi - (-95.0e-6)).abs() < 1.0e-15);
    }
}
