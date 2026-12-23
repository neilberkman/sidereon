//! Sans-I/O IGS Earth Rotation Parameter (ERP, version 2) parsing, IERS
//! Conventions (2010) zonal-tide restoration, RTKLIB-compatible evaluation,
//! and Earth-orientation provider conversion.
//!
//! Supported IGS ERP version 2 products include:
//! - Standard IGS Final / Rapid / Ultra-Rapid (`UT1-UTC`, `LOD`, pole
//!   coordinates and rates, sigmas, `Nr`/`Nf`/`Nt`, optional `dpsi`/`deps` or
//!   `dX`/`dY`),
//! - GFZ-style `UT1-TAI` (including spaced headers like `UT1 -TAI`),
//! - CODE-style sub-daily cadence (`0.5` day spacing) with `C-XY`/`C-XT`/`C-YT`
//!   correlations and nutation sigmas,
//! - Legacy regularized series carrying `UT1R-UTC`/`LODR` (short-period zonal
//!   tides < 35 days removed) or `UT1S-UTC`/`LODS` (all 62 zonal tide terms
//!   removed).
//!
//! ## Regularized `UT1R` / `LODR` safety
//!
//! Regularized columns (`UT1R`, `LODR`, `UT1S`, `LODS`) are **never** silently
//! mixed with or treated as full `UT1`/`LOD`. By default,
//! [`IgsErpFile::evaluate`] and [`IgsErpFile::to_iers2010_provider`] refuse a
//! tide-removed file with [`ErpError::ZonalTidesRemoved`]. Callers either
//! convert the file explicitly with [`IgsErpFile::restore_zonal_tides`] or pass
//! [`ErpZonalTidePolicy::RestoreIers2010`], which restores zonal Earth tides
//! using IERS Conventions (2010) Chapter 8 Table 8.1 (`RG_ZONT2` / `FUNDARG`)
//! — 41 terms (< 35 days) for `UT1R`/`LODR`, and all 62 terms for `UT1S`/`LODS`.
//!
//! ## Provider integration
//!
//! This module stays self-contained and exposes small conversion helpers
//! ([`IgsErpFile::to_iers2010_eop_samples`],
//! [`IgsErpFile::to_iers2010_provider`], and
//! [`IgsErpFile::to_polar_motion_samples`]) into [`crate::astro::frames`].

#![warn(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

mod eval;
mod parse;
mod zonal_tides;

use crate::astro::constants::time::{DAYS_PER_JULIAN_CENTURY, J2000_JD, SECONDS_PER_DAY};
use crate::astro::frames::transforms::FrameTransformError;
use crate::astro::frames::{
    Iers2010EarthOrientationProvider, Iers2010EopSample, PolarMotionSample,
};
use crate::astro::time::eop::MissingFieldPolicy;
use crate::astro::time::model::Instant;
use crate::astro::time::scales::{tai_utc_offset_s, utc_lookup_jd_from_mjd};
use crate::validate::FieldError;

pub use eval::{ErpEvalOptions, ErpOutOfRangePolicy, ErpValue, ErpZonalTidePolicy};
pub use zonal_tides::{
    lunisolar_fundamental_arguments, zonal_tide_ut1r_correction, zonal_tide_ut1s_correction,
    ZonalTideCorrection, UT1R_TERM_COUNT, UT1S_TERM_COUNT,
};

/// Arcseconds to radians matching RTKLIB `AS2R = (PI / 180.0) / 3600.0`.
pub const IGS_ERP_ARCSEC_TO_RAD: f64 = (core::f64::consts::PI / 180.0) / 3600.0;

/// MJD of J2000 (2000-01-01 12:00:00).
pub(crate) const J2000_MJD: f64 = J2000_JD - MJD_TO_JD_OFFSET;

/// Offset `JD - MJD` (days).
pub(crate) use crate::astro::time::civil::MJD_JD_OFFSET as MJD_TO_JD_OFFSET;

/// Fixed offset `TT - TAI`, seconds.
pub(crate) use crate::astro::constants::time::TT_MINUS_TAI_S;

/// Errors returned while parsing, restoring, evaluating, or converting an IGS
/// ERP version 2 file.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ErpError {
    /// Input was empty or contained no ERP data records.
    #[error("empty IGS ERP input")]
    EmptyInput,
    /// Input bytes were not valid UTF-8.
    #[error("IGS ERP input is not valid UTF-8")]
    InvalidUtf8,
    /// The file did not declare an IGS ERP `version 2` header.
    #[error("unsupported or missing IGS ERP version header on line {line}: {reason}")]
    UnsupportedVersion {
        /// One-based line number.
        line: usize,
        /// Description of the version error.
        reason: &'static str,
    },
    /// The column header was missing or had an ambiguous UT1/LOD convention.
    #[error("invalid IGS ERP header on line {line}: {reason}")]
    InvalidHeader {
        /// One-based line number.
        line: usize,
        /// Description of the header problem.
        reason: &'static str,
    },
    /// Concatenated sections in one ERP file used incompatible UT1 or LOD conventions.
    #[error(
        "mixed ERP conventions on line {line}: cannot silently mix different UT1/LOD definitions"
    )]
    MixedConventions {
        /// One-based line number of the conflicting section header.
        line: usize,
    },
    /// A data row was malformed or violated ordering rules.
    #[error("malformed IGS ERP line {line}: {reason}")]
    MalformedLine {
        /// One-based line number.
        line: usize,
        /// Description of the syntax violation.
        reason: &'static str,
    },
    /// A numeric field failed strict parsing or finiteness checks.
    #[error("malformed IGS ERP field on line {line}: {error}")]
    MalformedField {
        /// One-based line number.
        line: usize,
        /// Underlying validation error.
        error: FieldError,
    },
    /// The file carries regularized `UT1R`/`LODR` or `UT1S`/`LODS` columns
    /// (zonal Earth tides removed) and the caller requested full `UT1`/`LOD`
    /// without opting into IERS 2010 zonal-tide restoration.
    #[error("ERP series has zonal tides removed ({ut1:?}, {lod:?}); restore via IERS 2010 zonal tides or call restore_zonal_tides()")]
    ZonalTidesRemoved {
        /// Declared UT1 column convention.
        ut1: ErpUt1Convention,
        /// Declared LOD column convention.
        lod: ErpLodConvention,
    },
    /// The requested epoch lay outside the closed MJD span of the ERP file
    /// under [`ErpOutOfRangePolicy::Strict`].
    #[error("epoch MJD {requested_mjd} outside ERP coverage [{first_mjd}, {last_mjd}]")]
    OutOfCoverage {
        /// Requested UTC MJD.
        requested_mjd: f64,
        /// Earliest UTC MJD in the file.
        first_mjd: f64,
        /// Latest UTC MJD in the file.
        last_mjd: f64,
    },
    /// A caller-supplied argument was non-finite or out of domain.
    #[error("invalid ERP input {field}: {reason}")]
    InvalidInput {
        /// Parameter name.
        field: &'static str,
        /// Reason the argument was rejected.
        reason: &'static str,
    },
    /// Converting the ERP file into a frame-transform provider failed.
    #[error("failed to construct Earth orientation provider: {0}")]
    ProviderError(#[from] FrameTransformError),
}

/// UT1 column convention declared in an IGS ERP version 2 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErpUt1Convention {
    /// Full `UT1 - UTC` (zonal tides included).
    Ut1MinusUtc,
    /// Full `UT1 - TAI` (zonal tides included).
    Ut1MinusTai,
    /// Regularized `UT1R - UTC` (41 zonal tide terms with periods < 35 days removed).
    Ut1rMinusUtc,
    /// Regularized `UT1R - TAI` (41 zonal tide terms with periods < 35 days removed).
    Ut1rMinusTai,
    /// Regularized `UT1S - UTC` (all 62 zonal tide terms removed).
    Ut1sMinusUtc,
    /// Regularized `UT1S - TAI` (all 62 zonal tide terms removed).
    Ut1sMinusTai,
}

impl ErpUt1Convention {
    /// Returns `true` when this convention references `TAI` rather than `UTC`.
    pub const fn is_tai_referenced(self) -> bool {
        matches!(
            self,
            Self::Ut1MinusTai | Self::Ut1rMinusTai | Self::Ut1sMinusTai
        )
    }

    /// Returns `true` when zonal Earth tides have been removed (`UT1R` or `UT1S`).
    pub const fn has_zonal_tides_removed(self) -> bool {
        matches!(
            self,
            Self::Ut1rMinusUtc | Self::Ut1rMinusTai | Self::Ut1sMinusUtc | Self::Ut1sMinusTai
        )
    }

    /// Returns the full (non-regularized) counterpart of this convention.
    pub const fn full_convention(self) -> Self {
        if self.is_tai_referenced() {
            Self::Ut1MinusTai
        } else {
            Self::Ut1MinusUtc
        }
    }
}

/// Length-of-day column convention declared in an IGS ERP version 2 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErpLodConvention {
    /// Full excess length of day `LOD` (zonal tides included), seconds per day.
    Lod,
    /// Regularized `LODR` (41 zonal tide terms with periods < 35 days removed), seconds per day.
    LodR,
    /// Regularized `LODS` (all 62 zonal tide terms removed), seconds per day.
    LodS,
}

impl ErpLodConvention {
    /// Returns `true` when zonal Earth tides have been removed (`LODR` or `LODS`).
    pub const fn has_zonal_tides_removed(self) -> bool {
        matches!(self, Self::LodR | Self::LodS)
    }
}

/// Optional ERP parameter correlation coefficients (`C-XY`, `C-XT`, `C-YT` or
/// `XYCor`, `XUTCor`, `YUTCor`), dimensionless in `[-1, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ErpCorrelations {
    /// Correlation between `Xpole` and `Ypole`.
    pub xy: f64,
    /// Correlation between `Xpole` and `UT1`.
    pub x_ut1: f64,
    /// Optional correlation between `Ypole` and `UT1`.
    pub y_ut1: Option<f64>,
}

/// Optional celestial pole / nutation offsets carried by some IGS ERP v2 files.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ErpNutationOffset {
    /// IAU 1980 nutation offsets in longitude and obliquity (`dpsi`, `deps`), radians.
    DpsiDeps {
        /// Nutation offset in longitude `dpsi`, radians.
        dpsi_rad: f64,
        /// Nutation offset in obliquity `deps`, radians.
        deps_rad: f64,
        /// Formal uncertainty of `dpsi`, radians, if present.
        dpsi_sigma_rad: Option<f64>,
        /// Formal uncertainty of `deps`, radians, if present.
        deps_sigma_rad: Option<f64>,
    },
    /// IAU 2006/2000A celestial intermediate pole offsets (`dX`, `dY`), radians.
    DxDy {
        /// Celestial pole offset `dX`, radians.
        dx_rad: f64,
        /// Celestial pole offset `dY`, radians.
        dy_rad: f64,
        /// Formal uncertainty of `dX`, radians, if present.
        dx_sigma_rad: Option<f64>,
        /// Formal uncertainty of `dY`, radians, if present.
        dy_sigma_rad: Option<f64>,
    },
}

/// Parsed metadata from an IGS ERP version 2 header.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct IgsErpHeader {
    /// Format version number (`2`).
    pub version: u8,
    /// UT1 column convention (`UT1-UTC`, `UT1-TAI`, `UT1R-UTC`, etc.).
    pub ut1_convention: ErpUt1Convention,
    /// Excess length-of-day column convention (`LOD`, `LODR`, or `LODS`).
    pub lod_convention: ErpLodConvention,
    /// Header comment and descriptive lines preserved in order.
    pub comments: Vec<String>,
}

/// One epoch record from an IGS ERP version 2 file.
///
/// Pole angles and rates are stored in SI radians (`rad`, `rad/d`); timing
/// quantities are stored in seconds (`s`, `s/d`). Note that `ut1_s` and
/// `lod_s_d` preserve the file's declared [`ErpUt1Convention`] and
/// [`ErpLodConvention`] verbatim — inspect [`IgsErpFile::header`] or use
/// [`IgsErpFile::evaluate`] / [`IgsErpFile::restore_zonal_tides`] to obtain
/// full `UT1 - UTC` and `LOD`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct IgsErpRecord {
    /// Epoch as UTC Modified Julian Date (commonly `MJD.50` noon UTC or `MJD.00` midnight UTC).
    pub mjd_utc: f64,
    /// Terrestrial pole X coordinate, radians.
    pub xp_rad: f64,
    /// Terrestrial pole Y coordinate, radians.
    pub yp_rad: f64,
    /// UT1 offset in the file's declared [`ErpUt1Convention`], seconds.
    pub ut1_s: f64,
    /// Excess length of day in the file's declared [`ErpLodConvention`], seconds per day.
    pub lod_s_d: f64,
    /// Formal uncertainty of `xp_rad`, radians.
    pub xp_sigma_rad: Option<f64>,
    /// Formal uncertainty of `yp_rad`, radians.
    pub yp_sigma_rad: Option<f64>,
    /// Formal uncertainty of `ut1_s`, seconds.
    pub ut1_sigma_s: Option<f64>,
    /// Formal uncertainty of `lod_s_d`, seconds per day.
    pub lod_sigma_s_d: Option<f64>,
    /// Number of receivers (`Nr`) contributing to the solution.
    pub nr: Option<u32>,
    /// Number of receivers with fixed coordinates (`Nf`).
    pub nf: Option<u32>,
    /// Number of satellites (`Nt`) contributing to the solution.
    pub nt: Option<u32>,
    /// Pole X rate, radians per day.
    pub xpr_rad_d: Option<f64>,
    /// Pole Y rate, radians per day.
    pub ypr_rad_d: Option<f64>,
    /// Formal uncertainty of `xpr_rad_d`, radians per day.
    pub xpr_sigma_rad_d: Option<f64>,
    /// Formal uncertainty of `ypr_rad_d`, radians per day.
    pub ypr_sigma_rad_d: Option<f64>,
    /// Optional parameter correlation coefficients.
    pub correlations: Option<ErpCorrelations>,
    /// Optional celestial pole / nutation offsets.
    pub nutation: Option<ErpNutationOffset>,
}

impl IgsErpRecord {
    /// Pole X coordinate in arcseconds.
    pub fn xp_arcsec(&self) -> f64 {
        self.xp_rad / IGS_ERP_ARCSEC_TO_RAD
    }

    /// Pole Y coordinate in arcseconds.
    pub fn yp_arcsec(&self) -> f64 {
        self.yp_rad / IGS_ERP_ARCSEC_TO_RAD
    }

    /// Pole X rate in arcseconds per day, when present.
    pub fn xpr_arcsec_d(&self) -> Option<f64> {
        self.xpr_rad_d.map(|rate| rate / IGS_ERP_ARCSEC_TO_RAD)
    }

    /// Pole Y rate in arcseconds per day, when present.
    pub fn ypr_arcsec_d(&self) -> Option<f64> {
        self.ypr_rad_d.map(|rate| rate / IGS_ERP_ARCSEC_TO_RAD)
    }

    /// Computes TT Julian centuries since J2000 for this record's UTC MJD
    /// using the built-in TAI-UTC leap-second table (`TT = UTC + (TAI-UTC) + 32.184 s`).
    pub fn tt_julian_centuries(&self) -> f64 {
        tt_julian_centuries_from_utc_mjd(self.mjd_utc)
    }
}

/// A parsed IGS ERP version 2 file.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct IgsErpFile {
    /// Parsed header metadata and declared UT1/LOD conventions.
    pub header: IgsErpHeader,
    /// Time-ordered ERP records.
    pub records: Vec<IgsErpRecord>,
}

impl IgsErpFile {
    /// Parses an IGS ERP version 2 file from UTF-8 text.
    ///
    /// ```
    /// use sidereon_core::igs_erp::{ErpLodConvention, ErpUt1Convention, IgsErpFile};
    ///
    /// let text = "\
    /// version 2
    ///   MJD       Xpole    Ypole   UT1-UTC    LOD   Xsig   Ysig   UTsig LODsig  Nr Nf Nt     Xrt    Yrt  Xrtsig Yrtsig
    ///                10**-6\"        .1us    .1us/d    10**-6\"     .1us  .1us/d                10**-6\"/d    10**-6\"/d
    /// 60344.50    56729   225125     31770    -29      4      4       0      8   0  0  0   -1952   1911      15     15
    /// 60345.50    54781   226968     32637  -1523      4      4       0      8   0  0  0   -1960   1727      14     15
    /// ";
    /// let erp = IgsErpFile::parse(text).unwrap();
    /// assert_eq!(erp.header.ut1_convention, ErpUt1Convention::Ut1MinusUtc);
    /// assert_eq!(erp.header.lod_convention, ErpLodConvention::Lod);
    /// assert_eq!(erp.records.len(), 2);
    /// ```
    pub fn parse(text: &str) -> Result<Self, ErpError> {
        parse::parse_igs_erp(text)
    }

    /// Parses an IGS ERP version 2 file from raw UTF-8 bytes.
    pub fn parse_bytes(bytes: &[u8]) -> Result<Self, ErpError> {
        let text = std::str::from_utf8(bytes).map_err(|_| ErpError::InvalidUtf8)?;
        Self::parse(text)
    }

    /// Returns `true` when either the UT1 or LOD column has zonal Earth tides
    /// removed (`UT1R`, `UT1S`, `LODR`, or `LODS`).
    pub const fn has_zonal_tides_removed(&self) -> bool {
        self.header.ut1_convention.has_zonal_tides_removed()
            || self.header.lod_convention.has_zonal_tides_removed()
    }

    /// Returns a copy of this file with IERS Conventions (2010) Chapter 8 zonal
    /// Earth tides restored onto any `UT1R`/`LODR` (41-term) or `UT1S`/`LODS`
    /// (62-term) columns, updating the header conventions to full `UT1`/`LOD`.
    ///
    /// If the file already carries full `UT1` and `LOD`, an unchanged clone is
    /// returned.
    pub fn restore_zonal_tides(&self) -> Result<Self, ErpError> {
        eval::restore_zonal_tides(self)
    }

    /// Evaluates pole coordinates, `UT1 - UTC`, `UT1 - TAI`, and `LOD` at
    /// `epoch` using strict defaults ([`ErpZonalTidePolicy::RefuseRegularized`]
    /// and [`ErpOutOfRangePolicy::Strict`]).
    ///
    /// Regularized `UT1R`/`LODR` or `UT1S`/`LODS` files are refused with
    /// [`ErpError::ZonalTidesRemoved`] unless restored first or queried via
    /// [`Self::evaluate_with_options`] with [`ErpZonalTidePolicy::RestoreIers2010`].
    pub fn evaluate(&self, epoch: Instant) -> Result<ErpValue, ErpError> {
        self.evaluate_with_options(epoch, ErpEvalOptions::default())
    }

    /// Evaluates ERP values at `epoch` under explicit [`ErpEvalOptions`].
    pub fn evaluate_with_options(
        &self,
        epoch: Instant,
        options: ErpEvalOptions,
    ) -> Result<ErpValue, ErpError> {
        eval::evaluate_instant(self, epoch, options)
    }

    /// Evaluates ERP values at a UTC Modified Julian Date under explicit
    /// [`ErpEvalOptions`].
    pub fn evaluate_at_utc_mjd(
        &self,
        mjd_utc: f64,
        options: ErpEvalOptions,
    ) -> Result<ErpValue, ErpError> {
        eval::evaluate_utc_mjd(self, mjd_utc, options)
    }

    /// Converts this ERP file into daily midnight-UTC [`Iers2010EopSample`]
    /// entries spanning the integer UTC MJDs covered by the file.
    ///
    /// Days between two records are interpolated only when the records are at
    /// most 37 days apart, which admits the coarsest spacing of a published
    /// IERS series, 0.1 Julian year. A file with a wider gap returns
    /// [`ErpError::InvalidInput`]; [`Self::evaluate`] still interpolates
    /// across it.
    ///
    /// Regularized `UT1R`/`LODR` or `UT1S`/`LODS` files are refused when
    /// `tide_policy` is [`ErpZonalTidePolicy::RefuseRegularized`], and restored
    /// via IERS Conventions (2010) Chapter 8 when `tide_policy` is
    /// [`ErpZonalTidePolicy::RestoreIers2010`].
    ///
    /// IAU 1980 `dpsi`/`deps` offsets are not silently substituted for IAU
    /// 2006/2000A `dX`/`dY`; `dx_arcsec` and `dy_arcsec` are populated only
    /// when the file provides [`ErpNutationOffset::DxDy`], and are
    /// [`Iers2010EopSample::MISSING`] otherwise.
    /// [`Self::to_iers2010_eop_samples_with_policy`] can put zeros there.
    pub fn to_iers2010_eop_samples(
        &self,
        tide_policy: ErpZonalTidePolicy,
    ) -> Result<Vec<Iers2010EopSample>, ErpError> {
        self.to_iers2010_eop_samples_with_policy(tide_policy, MissingFieldPolicy::default())
    }

    /// [`Self::to_iers2010_eop_samples`] with a stated policy for the days
    /// without `dX`/`dY`, that is those next to a record without them:
    /// [`MissingFieldPolicy::Keep`] marks them as missing,
    /// [`MissingFieldPolicy::Zero`] reads them as 0, and
    /// [`MissingFieldPolicy::SkipRow`] leaves the day out.
    pub fn to_iers2010_eop_samples_with_policy(
        &self,
        tide_policy: ErpZonalTidePolicy,
        missing_celestial_pole: MissingFieldPolicy,
    ) -> Result<Vec<Iers2010EopSample>, ErpError> {
        eval::to_iers2010_eop_samples(self, tide_policy, missing_celestial_pole)
    }

    /// Converts this ERP file directly into a strict
    /// [`Iers2010EarthOrientationProvider`] over the covered midnight-UTC days.
    ///
    /// The provider refuses every epoch next to a day without `dX`/`dY`, and so
    /// all epochs of a file without these columns, as most IGS files are. Use
    /// [`Self::to_iers2010_provider_with_policy`] and
    /// [`MissingFieldPolicy::Zero`] to transform with `dX = dY = 0`, which
    /// leaves out up to about 0.45 milliarcseconds: 14 mm on the ground and
    /// 60 mm at a GPS orbit.
    pub fn to_iers2010_provider(
        &self,
        tide_policy: ErpZonalTidePolicy,
    ) -> Result<Iers2010EarthOrientationProvider, ErpError> {
        self.to_iers2010_provider_with_policy(tide_policy, MissingFieldPolicy::default())
    }

    /// [`Self::to_iers2010_provider`] with a stated policy for the days without
    /// `dX`/`dY`, see [`Self::to_iers2010_eop_samples_with_policy`].
    pub fn to_iers2010_provider_with_policy(
        &self,
        tide_policy: ErpZonalTidePolicy,
        missing_celestial_pole: MissingFieldPolicy,
    ) -> Result<Iers2010EarthOrientationProvider, ErpError> {
        let samples =
            self.to_iers2010_eop_samples_with_policy(tide_policy, missing_celestial_pole)?;
        Ok(Iers2010EarthOrientationProvider::new(samples)?)
    }

    /// Converts every ERP record's terrestrial pole coordinates into
    /// [`PolarMotionSample`] values for use with
    /// [`crate::astro::frames::PolarMotionSeriesEarthOrientationProvider`].
    pub fn to_polar_motion_samples(&self) -> Result<Vec<PolarMotionSample>, ErpError> {
        eval::to_polar_motion_samples(self)
    }
}

pub(crate) fn tt_julian_centuries_from_utc_mjd(mjd_utc: f64) -> f64 {
    let jd_utc = mjd_utc + MJD_TO_JD_OFFSET;
    let tt_minus_utc_s = tai_utc_offset_s(utc_lookup_jd_from_mjd(mjd_utc)) + TT_MINUS_TAI_S;
    let jd_tt = jd_utc + tt_minus_utc_s / SECONDS_PER_DAY;
    (jd_tt - J2000_JD) / DAYS_PER_JULIAN_CENTURY
}
