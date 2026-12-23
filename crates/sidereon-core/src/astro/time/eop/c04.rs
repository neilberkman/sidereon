//! Sans-IO parsers for IERS EOP 20 C04 and EOP 14 C04 time-series files.
//!
//! Format specifications:
//! - EOP 20 C04 (`eopc04.1962-now`, `eopc04.dPsi_dEps.IAU1980.1962-now`,
//!   `eopc04.12h.1984-now`): `#`-prefixed header lines followed by 218-column
//!   records (`format(4(i4),f10.2,2(f12.6),f12.7,2(f12.6),2(f12.6),f12.7,2(f12.6),f12.7,2(f12.6),2(f12.6),f12.7)`).
//! - EOP 14 C04 (`eopc04_14_IAU2000.62-now`, `eopc04_14_IAU1980.62-now`, and
//!   the legacy 16-column `eopc04_IAU2000.62-now` format): 14-line header
//!   followed by 155-column records (`FORMAT(3(I4),I7,2(F11.6),2(F12.7),2(F11.6),2(F11.6),2(F11.7),2(F12.6))`).

use super::finals::bracket_samples;
use super::parse_common::{
    decode_lines, fixed_slice, malformed, parse_finite_f64, parse_optional_fixed_f64,
    parse_required_fixed_i32, parse_required_fixed_u8, require_spaces, trim_trailing_blank_lines,
    utc_mjd_to_tdb_j2000_seconds, validate_and_lookup_leap_seconds, validate_civil_matches_mjd,
    CelestialPoleConvention, EopFileError, MissingFieldPolicy, ARCSEC_TO_RAD,
};
use crate::astro::constants::time::SECONDS_PER_DAY;
use crate::astro::data::iers::Ut1Entry;
use crate::astro::frames::{
    Iers2010EarthOrientationProvider, Iers2010EopSample, PolarMotionSample,
    PolarMotionSeriesEarthOrientationProvider,
};
use crate::astro::time::scales::LeapSecondEntry;

/// C04 series layout identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum C04Series {
    /// IERS EOP 20 C04 (21 columns, 218 bytes, includes pole rates `xrt`/`yrt` and sigmas).
    Eop20C04,
    /// IERS EOP 14 C04 / legacy 16-column C04 layout (155 bytes, no pole rates).
    Eop14C04,
}

impl C04Series {
    /// The label of this value: `eop_20_c04` or `eop_14_c04`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Eop20C04 => "eop_20_c04",
            Self::Eop14C04 => "eop_14_c04",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "eop_20_c04" => Some(Self::Eop20C04),
            "eop_14_c04" => Some(Self::Eop14C04),
            _ => None,
        }
    }
}

/// One daily final combined record from an IERS EOP 20 C04 or EOP 14 C04 file.
///
/// Every C04 record is an IERS final combined value (there are no predicted
/// rows in C04 files). Any column left blank by the file is `None`, never zero.
/// Fields use the published C04 units (`arcsec`, `s`, `arcsec/day`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct C04Row {
    /// UTC calendar year.
    pub year: i32,
    /// UTC calendar month (`1..=12`).
    pub month: u8,
    /// UTC calendar day of month (`1..=31`).
    pub day: u8,
    /// UTC hour (`0` for midnight UTC files, `12` for noon UTC EOP 20 C04 files).
    pub hour: u8,
    /// Fractional UTC Modified Julian Date (`MJD`, e.g. `57754.0` or `57754.5`).
    pub mjd: f64,
    /// Integer UTC Modified Julian Date (`floor(mjd)`).
    pub mjd_utc: i32,

    /// Polar motion `x`, arcseconds.
    pub pm_x_arcsec: Option<f64>,
    /// Formal uncertainty in `pm_x`, arcseconds.
    pub pm_x_sigma_arcsec: Option<f64>,
    /// Polar motion `y`, arcseconds.
    pub pm_y_arcsec: Option<f64>,
    /// Formal uncertainty in `pm_y`, arcseconds.
    pub pm_y_sigma_arcsec: Option<f64>,

    /// `UT1 - UTC`, seconds.
    pub ut1_utc_s: Option<f64>,
    /// Formal uncertainty in `UT1 - UTC`, seconds.
    pub ut1_utc_sigma_s: Option<f64>,
    /// Excess length of day `LOD`, seconds.
    pub lod_s: Option<f64>,
    /// Formal uncertainty in `LOD`, seconds.
    pub lod_sigma_s: Option<f64>,

    /// Celestial pole offset `dX` (IAU 2000A/2006), arcseconds (`None` for IAU 1980 files).
    pub dx_arcsec: Option<f64>,
    /// Formal uncertainty in `dX`, arcseconds.
    pub dx_sigma_arcsec: Option<f64>,
    /// Celestial pole offset `dY` (IAU 2000A/2006), arcseconds (`None` for IAU 1980 files).
    pub dy_arcsec: Option<f64>,
    /// Formal uncertainty in `dY`, arcseconds.
    pub dy_sigma_arcsec: Option<f64>,

    /// Nutation offset `dPsi` (IAU 1980), arcseconds (`None` for IAU 2000A files).
    pub dpsi_arcsec: Option<f64>,
    /// Formal uncertainty in `dPsi`, arcseconds.
    pub dpsi_sigma_arcsec: Option<f64>,
    /// Nutation offset `dEps` (IAU 1980), arcseconds (`None` for IAU 2000A files).
    pub deps_arcsec: Option<f64>,
    /// Formal uncertainty in `dEps`, arcseconds.
    pub deps_sigma_arcsec: Option<f64>,

    /// Polar motion `x` rate `xrt`, arcseconds per day (`Some` in EOP 20 C04, `None` in 14 C04).
    pub pm_x_rate_arcsec_per_day: Option<f64>,
    /// Formal uncertainty in `pm_x_rate`, arcseconds per day (EOP 20 C04 only).
    pub pm_x_rate_sigma_arcsec_per_day: Option<f64>,
    /// Polar motion `y` rate `yrt`, arcseconds per day (`Some` in EOP 20 C04, `None` in 14 C04).
    pub pm_y_rate_arcsec_per_day: Option<f64>,
    /// Formal uncertainty in `pm_y_rate`, arcseconds per day (EOP 20 C04 only).
    pub pm_y_rate_sigma_arcsec_per_day: Option<f64>,
}

/// Options controlling projection of a [`C04Table`] into [`Iers2010EopSample`] values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct C04ConversionOptions {
    /// Carry EOP 20 C04 pole rates `xrt`/`yrt` into `pole_rates_rad_s` when
    /// both are populated (default `true`). When `false` (or in EOP 14 C04),
    /// `pole_rates_rad_s` is `None` and [`Iers2010EarthOrientationProvider`]
    /// differentiates rates from neighboring daily samples.
    pub use_pole_rates: bool,
    /// Policy for rows where `LOD` is blank (default [`MissingFieldPolicy::Keep`]).
    pub missing_lod: MissingFieldPolicy,
    /// Policy for rows where `dX`/`dY` is blank (default [`MissingFieldPolicy::Keep`]).
    pub missing_celestial_pole: MissingFieldPolicy,
}

impl Default for C04ConversionOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl C04ConversionOptions {
    /// Construct default C04 conversion options.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            use_pole_rates: true,
            missing_lod: MissingFieldPolicy::Keep,
            missing_celestial_pole: MissingFieldPolicy::Keep,
        }
    }

    /// Select whether EOP 20 C04 pole rates (`xrt`/`yrt`) are forwarded into
    /// [`Iers2010EopSample::pole_rates_rad_s`].
    #[must_use]
    pub const fn with_use_pole_rates(mut self, use_rates: bool) -> Self {
        self.use_pole_rates = use_rates;
        self
    }

    /// Select how blank `LOD` fields are handled when projecting to [`Iers2010EopSample`].
    #[must_use]
    pub const fn with_missing_lod(mut self, policy: MissingFieldPolicy) -> Self {
        self.missing_lod = policy;
        self
    }

    /// Select how blank `dX`/`dY` fields are handled when projecting to [`Iers2010EopSample`].
    #[must_use]
    pub const fn with_missing_celestial_pole(mut self, policy: MissingFieldPolicy) -> Self {
        self.missing_celestial_pole = policy;
        self
    }
}

/// Parsed IERS EOP 20 C04 or EOP 14 C04 table.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct C04Table {
    /// Which C04 format layout was parsed.
    pub series: C04Series,
    /// Precession-nutation convention detected from the header (`Iau2000A` or `Iau1980`).
    pub convention: CelestialPoleConvention,
    /// All parsed records in strictly increasing epoch order.
    pub rows: Vec<C04Row>,
}

impl C04Table {
    /// Extract midnight-UTC [`Ut1Entry`] rows for [`crate::astro::time::TimeTables::new`].
    ///
    /// Refuses non-midnight C04 tables (such as 12h UTC EOP 20 C04 files)
    /// because [`Ut1Entry`] keys samples at 00:00:00 UTC. Rows with blank
    /// `UT1 - UTC` are skipped.
    pub fn to_ut1_entries(&self) -> Result<Vec<Ut1Entry>, EopFileError> {
        let mut entries = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            if row.hour != 0 || row.mjd.fract() != 0.0 {
                return Err(EopFileError::Conversion {
                    reason: format!(
                        "Ut1Entry requires 0h UTC samples, found {:04}-{:02}-{:02} {:02}h (MJD {})",
                        row.year, row.month, row.day, row.hour, row.mjd
                    ),
                });
            }
            if let Some(ut1_utc) = row.ut1_utc_s {
                entries.push(Ut1Entry {
                    mjd: row.mjd_utc,
                    ut1_utc,
                });
            }
        }
        Ok(entries)
    }

    /// Project midnight-UTC IAU 2000A C04 rows into [`Iers2010EopSample`] values
    /// for [`Iers2010EarthOrientationProvider`] and
    /// [`crate::astro::frames::iau2006::Iau2006Rotation`].
    ///
    /// Refuses IAU 1980 tables and non-midnight (12h UTC) tables. Rows missing
    /// `pm_x`, `pm_y`, or `ut1_utc` are skipped.
    pub fn to_iers2010_samples(
        &self,
        options: &C04ConversionOptions,
    ) -> Result<Vec<Iers2010EopSample>, EopFileError> {
        if self.convention != CelestialPoleConvention::Iau2000A {
            return Err(EopFileError::Conversion {
                reason: "IAU 1980 C04 table carries dPsi/dEps rather than IAU 2000A dX/dY"
                    .to_string(),
            });
        }
        let mut samples = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            if row.hour != 0 || row.mjd.fract() != 0.0 {
                return Err(EopFileError::Conversion {
                    reason: format!(
                        "Iers2010EopSample requires 0h UTC samples, found {:04}-{:02}-{:02} {:02}h (MJD {})",
                        row.year, row.month, row.day, row.hour, row.mjd
                    ),
                });
            }
            let (Some(xp_arcsec), Some(yp_arcsec), Some(ut1_minus_utc_s)) =
                (row.pm_x_arcsec, row.pm_y_arcsec, row.ut1_utc_s)
            else {
                continue;
            };
            let lod_s = match row.lod_s {
                Some(v) => v,
                None => match options.missing_lod {
                    MissingFieldPolicy::Keep => Iers2010EopSample::MISSING,
                    MissingFieldPolicy::Zero => 0.0,
                    MissingFieldPolicy::SkipRow => continue,
                },
            };
            let (dx_arcsec, dy_arcsec) = match (row.dx_arcsec, row.dy_arcsec) {
                (Some(dx), Some(dy)) => (dx, dy),
                _ => match options.missing_celestial_pole {
                    MissingFieldPolicy::Keep => {
                        (Iers2010EopSample::MISSING, Iers2010EopSample::MISSING)
                    }
                    MissingFieldPolicy::Zero => (0.0, 0.0),
                    MissingFieldPolicy::SkipRow => continue,
                },
            };
            let pole_rates_rad_s = if options.use_pole_rates {
                match (row.pm_x_rate_arcsec_per_day, row.pm_y_rate_arcsec_per_day) {
                    (Some(xrt), Some(yrt)) => Some([
                        xrt * ARCSEC_TO_RAD / SECONDS_PER_DAY,
                        yrt * ARCSEC_TO_RAD / SECONDS_PER_DAY,
                    ]),
                    _ => None,
                }
            } else {
                None
            };
            samples.push(Iers2010EopSample {
                mjd_utc: row.mjd_utc,
                xp_arcsec,
                yp_arcsec,
                ut1_minus_utc_s,
                lod_s,
                dx_arcsec,
                dy_arcsec,
                pole_rates_rad_s,
            });
        }
        Ok(samples)
    }

    /// Build an [`Iers2010EarthOrientationProvider`] using the crate's built-in
    /// leap-second table and this C04 table's rows.
    pub fn to_iers2010_provider(
        &self,
        options: &C04ConversionOptions,
    ) -> Result<Iers2010EarthOrientationProvider, EopFileError> {
        let samples = self.to_iers2010_samples(options)?;
        Iers2010EarthOrientationProvider::new(samples).map_err(|err| EopFileError::Conversion {
            reason: err.to_string(),
        })
    }

    /// Build an [`Iers2010EarthOrientationProvider`] backed by both this C04
    /// table and a caller-supplied leap-second table.
    pub fn to_iers2010_provider_with_leap_seconds(
        &self,
        leap_seconds: Vec<LeapSecondEntry>,
        options: &C04ConversionOptions,
    ) -> Result<Iers2010EarthOrientationProvider, EopFileError> {
        let samples = self.to_iers2010_samples(options)?;
        Iers2010EarthOrientationProvider::new_with_leap_seconds(samples, leap_seconds).map_err(
            |err| EopFileError::Conversion {
                reason: err.to_string(),
            },
        )
    }

    /// Extract [`PolarMotionSample`] values keyed by TDB seconds since J2000
    /// for [`PolarMotionSeriesEarthOrientationProvider`].
    ///
    /// Supports both 0h UTC and 12h UTC C04 files. When `leap_seconds` begins
    /// at the 1972-01-01 boundary (MJD 41317, `TAI - UTC = 10 s`), 1960–1971
    /// rows are converted using the historical ERFA rubber-second offsets so
    /// 1962–1971 C04 records are retained. Rows preceding leap-second coverage
    /// or missing polar motion are skipped.
    pub fn to_polar_motion_samples(
        &self,
        leap_seconds: &[LeapSecondEntry],
    ) -> Result<Vec<PolarMotionSample>, EopFileError> {
        validate_and_lookup_leap_seconds(leap_seconds)?;
        let mut samples = Vec::new();
        for row in &self.rows {
            let (Some(xp), Some(yp)) = (row.pm_x_arcsec, row.pm_y_arcsec) else {
                continue;
            };
            let seconds_of_day = f64::from(row.hour) * 3_600.0;
            let Some(epoch_tdb_s) =
                utc_mjd_to_tdb_j2000_seconds(row.mjd_utc, seconds_of_day, leap_seconds)
            else {
                continue;
            };
            let sample =
                PolarMotionSample::from_arcseconds(epoch_tdb_s, xp, yp).map_err(|err| {
                    EopFileError::Conversion {
                        reason: err.to_string(),
                    }
                })?;
            samples.push(sample);
        }
        Ok(samples)
    }

    /// Build a [`PolarMotionSeriesEarthOrientationProvider`] backed by this
    /// 0h-UTC C04 table's polar-motion and UT1-UTC series together with
    /// `leap_seconds`.
    pub fn to_polar_motion_provider(
        &self,
        leap_seconds: Vec<LeapSecondEntry>,
    ) -> Result<PolarMotionSeriesEarthOrientationProvider, EopFileError> {
        let pm_samples = self.to_polar_motion_samples(&leap_seconds)?;
        let ut1_entries = self.to_ut1_entries()?;
        PolarMotionSeriesEarthOrientationProvider::new(pm_samples)
            .and_then(|provider| provider.with_time_tables(leap_seconds, ut1_entries))
            .map_err(|err| EopFileError::Conversion {
                reason: err.to_string(),
            })
    }

    /// Find the pair of consecutive [`Iers2010EopSample`] rows bracketing
    /// `mjd_utc` (`before.mjd_utc <= mjd_utc <= after.mjd_utc`), ready to pass
    /// to [`crate::astro::frames::iau2006::Iau2006Rotation::from_utc`].
    pub fn bracket_iers2010_samples(
        &self,
        mjd_utc: i32,
        options: &C04ConversionOptions,
    ) -> Result<(Iers2010EopSample, Iers2010EopSample), EopFileError> {
        let samples = self.to_iers2010_samples(options)?;
        bracket_samples(&samples, mjd_utc)
    }
}

/// Parse an IERS EOP 20 C04 file (`eopc04.1962-now`, `eopc04.12h.1984-now`, or
/// `eopc04.dPsi_dEps.IAU1980.1962-now`) from raw bytes.
pub fn parse_eop_20_c04(bytes: &[u8]) -> Result<C04Table, EopFileError> {
    let lines = trim_trailing_blank_lines(decode_lines(bytes)?);
    if lines.is_empty() {
        return Err(EopFileError::Empty);
    }

    let mut convention = CelestialPoleConvention::Iau2000A;
    let mut rows = Vec::new();
    let mut seen_data = false;

    for (line_num, line) in lines {
        if !seen_data {
            if line.bytes().all(|b| b == b' ' || b == b'\t') {
                continue;
            }
            if line.starts_with('#') {
                if line.contains("dPsi") || line.contains("IAU 1980") {
                    convention = CelestialPoleConvention::Iau1980;
                }
                continue;
            }
        }

        if !line.is_ascii() {
            return Err(malformed(line_num, "EOP 20 C04 record must be ASCII"));
        }
        if line.len() < 26 {
            return Err(malformed(
                line_num,
                format!(
                    "EOP 20 C04 record too short ({} bytes, need at least 26)",
                    line.len()
                ),
            ));
        }
        if line.len() > 218 {
            require_spaces(line, 218, line.len(), line_num)?;
        }

        let year = parse_required_fixed_i32(line, 0, 4, line_num, "year")?;
        let month = parse_required_fixed_u8(line, 4, 8, line_num, "month")?;
        let day = parse_required_fixed_u8(line, 8, 12, line_num, "day")?;
        let hour = parse_required_fixed_u8(line, 12, 16, line_num, "hour")?;
        if hour > 23 {
            return Err(malformed(line_num, format!("invalid UTC hour {hour}")));
        }
        let mjd_text =
            fixed_slice(line, 16, 26).ok_or_else(|| malformed(line_num, "missing MJD field"))?;
        let mjd = parse_finite_f64(mjd_text, line_num, "mjd")?;
        let mjd_floor = mjd.floor();
        if mjd_floor < f64::from(i32::MIN) || mjd_floor > f64::from(i32::MAX) {
            return Err(malformed(line_num, format!("MJD out of i32 range: {mjd}")));
        }
        let mjd_utc = mjd_floor as i32;
        validate_civil_matches_mjd(year, month, day, mjd_utc, line_num)?;
        let expected_frac = f64::from(hour) / 24.0;
        if ((mjd - mjd_floor) - expected_frac).abs() > 1.0e-4 {
            return Err(malformed(
                line_num,
                format!("fractional MJD {mjd} does not match hour {hour}"),
            ));
        }

        if let Some(prev) = rows.last() {
            let prev: &C04Row = prev;
            if mjd <= prev.mjd {
                return Err(EopFileError::NonMonotonicEpoch {
                    line: line_num,
                    reason: format!("MJD {mjd} does not follow {}", prev.mjd),
                });
            }
        }

        let pm_x_arcsec = parse_optional_fixed_f64(line, 26, 38, line_num, "pm_x_arcsec")?;
        let pm_y_arcsec = parse_optional_fixed_f64(line, 38, 50, line_num, "pm_y_arcsec")?;
        let ut1_utc_s = parse_optional_fixed_f64(line, 50, 62, line_num, "ut1_utc_s")?;
        let cel1 = parse_optional_fixed_f64(line, 62, 74, line_num, "celestial_1_arcsec")?;
        let cel2 = parse_optional_fixed_f64(line, 74, 86, line_num, "celestial_2_arcsec")?;
        let pm_x_rate_arcsec_per_day =
            parse_optional_fixed_f64(line, 86, 98, line_num, "pm_x_rate_arcsec_per_day")?;
        let pm_y_rate_arcsec_per_day =
            parse_optional_fixed_f64(line, 98, 110, line_num, "pm_y_rate_arcsec_per_day")?;
        let lod_s = parse_optional_fixed_f64(line, 110, 122, line_num, "lod_s")?;
        let pm_x_sigma_arcsec =
            parse_optional_fixed_f64(line, 122, 134, line_num, "pm_x_sigma_arcsec")?;
        let pm_y_sigma_arcsec =
            parse_optional_fixed_f64(line, 134, 146, line_num, "pm_y_sigma_arcsec")?;
        let ut1_utc_sigma_s =
            parse_optional_fixed_f64(line, 146, 158, line_num, "ut1_utc_sigma_s")?;
        let cel1_sigma =
            parse_optional_fixed_f64(line, 158, 170, line_num, "celestial_1_sigma_arcsec")?;
        let cel2_sigma =
            parse_optional_fixed_f64(line, 170, 182, line_num, "celestial_2_sigma_arcsec")?;
        let pm_x_rate_sigma_arcsec_per_day =
            parse_optional_fixed_f64(line, 182, 194, line_num, "pm_x_rate_sigma_arcsec_per_day")?;
        let pm_y_rate_sigma_arcsec_per_day =
            parse_optional_fixed_f64(line, 194, 206, line_num, "pm_y_rate_sigma_arcsec_per_day")?;
        let lod_sigma_s = parse_optional_fixed_f64(line, 206, 218, line_num, "lod_sigma_s")?;

        let (
            dx_arcsec,
            dx_sigma_arcsec,
            dy_arcsec,
            dy_sigma_arcsec,
            dpsi_arcsec,
            dpsi_sigma_arcsec,
            deps_arcsec,
            deps_sigma_arcsec,
        ) = match convention {
            CelestialPoleConvention::Iau2000A => {
                (cel1, cel1_sigma, cel2, cel2_sigma, None, None, None, None)
            }
            CelestialPoleConvention::Iau1980 => {
                (None, None, None, None, cel1, cel1_sigma, cel2, cel2_sigma)
            }
        };

        seen_data = true;
        rows.push(C04Row {
            year,
            month,
            day,
            hour,
            mjd,
            mjd_utc,
            pm_x_arcsec,
            pm_x_sigma_arcsec,
            pm_y_arcsec,
            pm_y_sigma_arcsec,
            ut1_utc_s,
            ut1_utc_sigma_s,
            lod_s,
            lod_sigma_s,
            dx_arcsec,
            dx_sigma_arcsec,
            dy_arcsec,
            dy_sigma_arcsec,
            dpsi_arcsec,
            dpsi_sigma_arcsec,
            deps_arcsec,
            deps_sigma_arcsec,
            pm_x_rate_arcsec_per_day,
            pm_x_rate_sigma_arcsec_per_day,
            pm_y_rate_arcsec_per_day,
            pm_y_rate_sigma_arcsec_per_day,
        });
    }

    if rows.is_empty() {
        return Err(EopFileError::Empty);
    }

    Ok(C04Table {
        series: C04Series::Eop20C04,
        convention,
        rows,
    })
}

/// Parse an IERS EOP 14 C04 (or legacy 16-column `eopc04_IAU2000.62-now`) file
/// from raw bytes.
pub fn parse_eop_14_c04(bytes: &[u8]) -> Result<C04Table, EopFileError> {
    let lines = trim_trailing_blank_lines(decode_lines(bytes)?);
    if lines.is_empty() {
        return Err(EopFileError::Empty);
    }

    let mut convention = CelestialPoleConvention::Iau2000A;
    let mut rows = Vec::new();
    let mut seen_data = false;

    for (line_num, line) in lines {
        if !seen_data {
            if line.bytes().all(|b| b == b' ' || b == b'\t') {
                continue;
            }
            if is_c04_14_header_line(line) {
                if line.contains("dPsi") || line.contains("IAU1980") || line.contains("IAU 1980") {
                    convention = CelestialPoleConvention::Iau1980;
                }
                continue;
            }
        }

        if !line.is_ascii() {
            return Err(malformed(line_num, "EOP 14 C04 record must be ASCII"));
        }
        if line.len() < 19 {
            return Err(malformed(
                line_num,
                format!(
                    "EOP 14 C04 record too short ({} bytes, need at least 19)",
                    line.len()
                ),
            ));
        }
        if line.len() > 155 {
            require_spaces(line, 155, line.len(), line_num)?;
        }

        let year = parse_required_fixed_i32(line, 0, 4, line_num, "year")?;
        let month = parse_required_fixed_u8(line, 4, 8, line_num, "month")?;
        let day = parse_required_fixed_u8(line, 8, 12, line_num, "day")?;
        let mjd_utc = parse_required_fixed_i32(line, 12, 19, line_num, "mjd")?;
        validate_civil_matches_mjd(year, month, day, mjd_utc, line_num)?;

        if let Some(prev) = rows.last() {
            let prev: &C04Row = prev;
            if mjd_utc <= prev.mjd_utc {
                return Err(EopFileError::NonMonotonicEpoch {
                    line: line_num,
                    reason: format!("MJD {mjd_utc} does not follow {}", prev.mjd_utc),
                });
            }
        }

        let pm_x_arcsec = parse_optional_fixed_f64(line, 19, 30, line_num, "pm_x_arcsec")?;
        let pm_y_arcsec = parse_optional_fixed_f64(line, 30, 41, line_num, "pm_y_arcsec")?;
        let ut1_utc_s = parse_optional_fixed_f64(line, 41, 53, line_num, "ut1_utc_s")?;
        let lod_s = parse_optional_fixed_f64(line, 53, 65, line_num, "lod_s")?;
        let cel1 = parse_optional_fixed_f64(line, 65, 76, line_num, "celestial_1_arcsec")?;
        let cel2 = parse_optional_fixed_f64(line, 76, 87, line_num, "celestial_2_arcsec")?;
        let pm_x_sigma_arcsec =
            parse_optional_fixed_f64(line, 87, 98, line_num, "pm_x_sigma_arcsec")?;
        let pm_y_sigma_arcsec =
            parse_optional_fixed_f64(line, 98, 109, line_num, "pm_y_sigma_arcsec")?;
        let ut1_utc_sigma_s =
            parse_optional_fixed_f64(line, 109, 120, line_num, "ut1_utc_sigma_s")?;
        let lod_sigma_s = parse_optional_fixed_f64(line, 120, 131, line_num, "lod_sigma_s")?;
        let cel1_sigma =
            parse_optional_fixed_f64(line, 131, 143, line_num, "celestial_1_sigma_arcsec")?;
        let cel2_sigma =
            parse_optional_fixed_f64(line, 143, 155, line_num, "celestial_2_sigma_arcsec")?;

        let (
            dx_arcsec,
            dx_sigma_arcsec,
            dy_arcsec,
            dy_sigma_arcsec,
            dpsi_arcsec,
            dpsi_sigma_arcsec,
            deps_arcsec,
            deps_sigma_arcsec,
        ) = match convention {
            CelestialPoleConvention::Iau2000A => {
                (cel1, cel1_sigma, cel2, cel2_sigma, None, None, None, None)
            }
            CelestialPoleConvention::Iau1980 => {
                (None, None, None, None, cel1, cel1_sigma, cel2, cel2_sigma)
            }
        };

        seen_data = true;
        rows.push(C04Row {
            year,
            month,
            day,
            hour: 0,
            mjd: f64::from(mjd_utc),
            mjd_utc,
            pm_x_arcsec,
            pm_x_sigma_arcsec,
            pm_y_arcsec,
            pm_y_sigma_arcsec,
            ut1_utc_s,
            ut1_utc_sigma_s,
            lod_s,
            lod_sigma_s,
            dx_arcsec,
            dx_sigma_arcsec,
            dy_arcsec,
            dy_sigma_arcsec,
            dpsi_arcsec,
            dpsi_sigma_arcsec,
            deps_arcsec,
            deps_sigma_arcsec,
            pm_x_rate_arcsec_per_day: None,
            pm_x_rate_sigma_arcsec_per_day: None,
            pm_y_rate_arcsec_per_day: None,
            pm_y_rate_sigma_arcsec_per_day: None,
        });
    }

    if rows.is_empty() {
        return Err(EopFileError::Empty);
    }

    Ok(C04Table {
        series: C04Series::Eop14C04,
        convention,
        rows,
    })
}

fn is_c04_14_header_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return true;
    }
    // Data lines always begin with a 4-digit calendar year in columns 1-4.
    if line
        .get(..4)
        .is_some_and(|prefix| prefix.trim().parse::<i32>().is_ok())
    {
        return false;
    }
    trimmed.contains("EARTH ORIENTATION")
        || trimmed.contains("INTERNATIONAL EARTH ROTATION")
        || trimmed.contains("EOP (IERS)")
        || trimmed.starts_with("Description:")
        || trimmed.starts_with("contact:")
        || trimmed.starts_with("Contact:")
        || trimmed.starts_with("FORMAT(")
        || trimmed.starts_with("format(")
        || (trimmed.starts_with("Date") && trimmed.contains("MJD"))
        || trimmed == "(0h UTC)"
        || trimmed
            .split_whitespace()
            .all(|tok| matches!(tok, "\"" | "s" | "ms"))
}
