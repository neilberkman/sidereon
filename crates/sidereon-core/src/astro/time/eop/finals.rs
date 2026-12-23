//! Sans-IO parsers for IERS `finals2000A.all`, `finals2000A.daily`, and `finals.all` (IAU 1980).
//!
//! Format specification: USNO / IERS Rapid Service and Prediction Center
//! `readme.finals2000A` and `readme.finals` (185 active columns, commonly
//! space-padded to 187 bytes).

use super::parse_common::{
    civil_from_mjd, decode_lines, fixed_slice, malformed, parse_finite_f64,
    parse_optional_fixed_f64, parse_required_fixed_i32, parse_required_fixed_u8, require_spaces,
    trim_trailing_blank_lines, utc_mjd_to_tdb_j2000_seconds, validate_and_lookup_leap_seconds,
    validate_civil_matches_mjd, CelestialPoleConvention, EopFileError, EopFlag, FinalsValueSource,
    MissingFieldPolicy,
};
use crate::astro::data::iers::Ut1Entry;
use crate::astro::frames::{
    Iers2010EarthOrientationProvider, Iers2010EopSample, PolarMotionSample,
    PolarMotionSeriesEarthOrientationProvider,
};
use crate::astro::time::scales::LeapSecondEntry;

/// Reserved blank-column byte ranges (0-based, half-open) in `finals*` lines.
const RESERVED_GAPS: [(usize, usize); 9] = [
    (6, 7),
    (15, 16),
    (17, 18),
    (36, 37),
    (55, 57),
    (78, 79),
    (93, 95),
    (96, 97),
    (115, 116),
];

/// One daily record from an IERS `finals2000A.all`, `finals2000A.daily`, or
/// `finals.all` file.
///
/// Every optional column left blank by the file is `None`, never `0.0`.
/// Floating-point fields are stored in the file's published units (`arcsec`,
/// `s`, `ms`, `mas`) so every decoded value matches the decimal text bit for
/// bit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct FinalsRow {
    /// Full UTC calendar year resolved from the 2-digit year field and MJD.
    pub year: i32,
    /// UTC calendar month (`1..=12`).
    pub month: u8,
    /// UTC calendar day of month (`1..=31`).
    pub day: u8,
    /// Fractional UTC Modified Julian Date (columns 8–15).
    pub mjd: f64,
    /// Integer UTC Modified Julian Date (`floor(mjd)`).
    pub mjd_utc: i32,

    /// Bulletin A polar-motion flag (column 17: `'I'` final, `'P'` predicted, blank -> `None`).
    pub pm_flag_a: Option<EopFlag>,
    /// Bulletin A polar motion `x`, arcseconds (columns 19–27).
    pub pm_x_a_arcsec: Option<f64>,
    /// Formal error in Bulletin A `pm_x`, arcseconds (columns 28–36).
    pub pm_x_a_sigma_arcsec: Option<f64>,
    /// Bulletin A polar motion `y`, arcseconds (columns 38–46).
    pub pm_y_a_arcsec: Option<f64>,
    /// Formal error in Bulletin A `pm_y`, arcseconds (columns 47–55).
    pub pm_y_a_sigma_arcsec: Option<f64>,

    /// Bulletin A UT1-UTC flag (column 58: `'I'` final, `'P'` predicted, blank -> `None`).
    pub ut1_flag_a: Option<EopFlag>,
    /// Bulletin A `UT1 - UTC`, seconds (columns 59–68).
    pub ut1_utc_a_s: Option<f64>,
    /// Formal error in Bulletin A `UT1 - UTC`, seconds (columns 69–78).
    pub ut1_utc_a_sigma_s: Option<f64>,
    /// Bulletin A excess length of day `LOD`, milliseconds (columns 80–86).
    pub lod_a_ms: Option<f64>,
    /// Formal error in Bulletin A `LOD`, milliseconds (columns 87–93).
    pub lod_a_sigma_ms: Option<f64>,

    /// Bulletin A celestial-pole / nutation flag (column 96: `'I'`, `'P'`, or blank -> `None`).
    pub celestial_flag_a: Option<EopFlag>,
    /// Bulletin A IAU 2000A celestial pole offset `dX`, milliarcseconds (columns 98–106).
    /// Always `None` for IAU 1980 `finals.*` files.
    pub dx_a_mas: Option<f64>,
    /// Formal error in Bulletin A `dX`, milliarcseconds (columns 107–115).
    pub dx_a_sigma_mas: Option<f64>,
    /// Bulletin A IAU 2000A celestial pole offset `dY`, milliarcseconds (columns 117–125).
    /// Always `None` for IAU 1980 `finals.*` files.
    pub dy_a_mas: Option<f64>,
    /// Formal error in Bulletin A `dY`, milliarcseconds (columns 126–134).
    pub dy_a_sigma_mas: Option<f64>,
    /// Bulletin A IAU 1980 nutation offset `dPsi`, milliarcseconds (columns 98–106).
    /// Always `None` for IAU 2000A `finals2000A.*` files.
    pub dpsi_a_mas: Option<f64>,
    /// Formal error in Bulletin A `dPsi`, milliarcseconds (columns 107–115).
    pub dpsi_a_sigma_mas: Option<f64>,
    /// Bulletin A IAU 1980 nutation offset `dEps`, milliarcseconds (columns 117–125).
    /// Always `None` for IAU 2000A `finals2000A.*` files.
    pub deps_a_mas: Option<f64>,
    /// Formal error in Bulletin A `dEps`, milliarcseconds (columns 126–134).
    pub deps_a_sigma_mas: Option<f64>,

    /// Bulletin B polar motion `x`, arcseconds (columns 135–144).
    pub pm_x_b_arcsec: Option<f64>,
    /// Bulletin B polar motion `y`, arcseconds (columns 145–154).
    pub pm_y_b_arcsec: Option<f64>,
    /// Bulletin B `UT1 - UTC`, seconds (columns 155–165).
    pub ut1_utc_b_s: Option<f64>,
    /// Bulletin B IAU 2000A celestial pole offset `dX`, milliarcseconds (columns 166–175).
    pub dx_b_mas: Option<f64>,
    /// Bulletin B IAU 2000A celestial pole offset `dY`, milliarcseconds (columns 176–185).
    pub dy_b_mas: Option<f64>,
    /// Bulletin B IAU 1980 nutation offset `dPsi`, milliarcseconds (columns 166–175).
    pub dpsi_b_mas: Option<f64>,
    /// Bulletin B IAU 1980 nutation offset `dEps`, milliarcseconds (columns 176–185).
    pub deps_b_mas: Option<f64>,
}

impl FinalsRow {
    /// Resolve `UT1 - UTC` in seconds together with its source class,
    /// preferring Bulletin B when `prefer_bulletin_b` is `true` and present.
    #[must_use]
    pub fn resolved_ut1_utc_s(&self, prefer_bulletin_b: bool) -> Option<(f64, FinalsValueSource)> {
        if prefer_bulletin_b {
            if let Some(val) = self.ut1_utc_b_s {
                return Some((val, FinalsValueSource::BulletinB));
            }
        }
        let val = self.ut1_utc_a_s?;
        let src = match self.ut1_flag_a? {
            EopFlag::Final => FinalsValueSource::BulletinAFinal,
            EopFlag::Predicted => FinalsValueSource::BulletinAPredicted,
        };
        Some((val, src))
    }

    /// Resolve polar motion `[pm_x_arcsec, pm_y_arcsec]` together with its
    /// source class, preferring Bulletin B only when both Bulletin B coordinates
    /// are present and `prefer_bulletin_b` is `true`.
    #[must_use]
    pub fn resolved_polar_motion_arcsec(
        &self,
        prefer_bulletin_b: bool,
    ) -> Option<([f64; 2], FinalsValueSource)> {
        if prefer_bulletin_b {
            if let (Some(x), Some(y)) = (self.pm_x_b_arcsec, self.pm_y_b_arcsec) {
                return Some(([x, y], FinalsValueSource::BulletinB));
            }
        }
        let (x, y) = (self.pm_x_a_arcsec?, self.pm_y_a_arcsec?);
        let src = match self.pm_flag_a? {
            EopFlag::Final => FinalsValueSource::BulletinAFinal,
            EopFlag::Predicted => FinalsValueSource::BulletinAPredicted,
        };
        Some(([x, y], src))
    }

    /// Resolve IAU 2000A celestial pole offsets `[dX_mas, dY_mas]` together with
    /// their source class, preferring Bulletin B only when both Bulletin B
    /// offsets are present and `prefer_bulletin_b` is `true`.
    #[must_use]
    pub fn resolved_celestial_pole_iau2000a_mas(
        &self,
        prefer_bulletin_b: bool,
    ) -> Option<([f64; 2], FinalsValueSource)> {
        if prefer_bulletin_b {
            if let (Some(dx), Some(dy)) = (self.dx_b_mas, self.dy_b_mas) {
                return Some(([dx, dy], FinalsValueSource::BulletinB));
            }
        }
        let (dx, dy) = (self.dx_a_mas?, self.dy_a_mas?);
        let src = match self.celestial_flag_a? {
            EopFlag::Final => FinalsValueSource::BulletinAFinal,
            EopFlag::Predicted => FinalsValueSource::BulletinAPredicted,
        };
        Some(([dx, dy], src))
    }

    /// Resolve IAU 1980 nutation offsets `[dPsi_mas, dEps_mas]` together with
    /// their source class, preferring Bulletin B only when both Bulletin B
    /// offsets are present and `prefer_bulletin_b` is `true`.
    #[must_use]
    pub fn resolved_celestial_pole_iau1980_mas(
        &self,
        prefer_bulletin_b: bool,
    ) -> Option<([f64; 2], FinalsValueSource)> {
        if prefer_bulletin_b {
            if let (Some(dpsi), Some(deps)) = (self.dpsi_b_mas, self.deps_b_mas) {
                return Some(([dpsi, deps], FinalsValueSource::BulletinB));
            }
        }
        let (dpsi, deps) = (self.dpsi_a_mas?, self.deps_a_mas?);
        let src = match self.celestial_flag_a? {
            EopFlag::Final => FinalsValueSource::BulletinAFinal,
            EopFlag::Predicted => FinalsValueSource::BulletinAPredicted,
        };
        Some(([dpsi, deps], src))
    }
}

/// Options controlling projection of a [`FinalsTable`] into provider sample types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct FinalsConversionOptions {
    /// Prefer Bulletin B final values over Bulletin A when present (default `true`,
    /// matching Astropy's `IERS_A` column combination).
    pub prefer_bulletin_b: bool,
    /// Include rows whose Bulletin A flag is [`EopFlag::Predicted`] (default `true`).
    /// When `false`, table coverage stops at the last final (`'I'` / Bulletin B) row.
    pub include_predictions: bool,
    /// Policy for rows where Bulletin A `LOD` is blank when constructing
    /// [`Iers2010EopSample`] values (default [`MissingFieldPolicy::Keep`]).
    pub missing_lod: MissingFieldPolicy,
    /// Policy for rows where IAU 2000A `dX`/`dY` is blank when constructing
    /// [`Iers2010EopSample`] values (default [`MissingFieldPolicy::Keep`]).
    pub missing_celestial_pole: MissingFieldPolicy,
}

impl Default for FinalsConversionOptions {
    fn default() -> Self {
        Self {
            prefer_bulletin_b: true,
            include_predictions: true,
            missing_lod: MissingFieldPolicy::Keep,
            missing_celestial_pole: MissingFieldPolicy::Keep,
        }
    }
}

impl FinalsConversionOptions {
    /// Construct default options (Bulletin B preferred, predictions included,
    /// blank optional `LOD`/`dX`/`dY` kept as missing when projecting to
    /// [`Iers2010EopSample`]).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            prefer_bulletin_b: true,
            include_predictions: true,
            missing_lod: MissingFieldPolicy::Keep,
            missing_celestial_pole: MissingFieldPolicy::Keep,
        }
    }

    /// Select whether Bulletin B columns take precedence over Bulletin A when populated.
    #[must_use]
    pub const fn with_prefer_bulletin_b(mut self, prefer: bool) -> Self {
        self.prefer_bulletin_b = prefer;
        self
    }

    /// Select whether predicted (`'P'`) rows are retained or excluded.
    #[must_use]
    pub const fn with_include_predictions(mut self, include: bool) -> Self {
        self.include_predictions = include;
        self
    }

    /// Select how blank `LOD` columns are handled when building [`Iers2010EopSample`]s.
    #[must_use]
    pub const fn with_missing_lod(mut self, policy: MissingFieldPolicy) -> Self {
        self.missing_lod = policy;
        self
    }

    /// Select how blank `dX`/`dY` columns are handled when building [`Iers2010EopSample`]s.
    #[must_use]
    pub const fn with_missing_celestial_pole(mut self, policy: MissingFieldPolicy) -> Self {
        self.missing_celestial_pole = policy;
        self
    }
}

/// Parsed IERS `finals2000A.all`, `finals2000A.daily`, or `finals.all` table.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FinalsTable {
    /// Celestial pole offset convention carried by the file.
    pub convention: CelestialPoleConvention,
    /// All parsed records in strictly increasing MJD order, including trailing
    /// rows whose EOP columns are blank.
    pub rows: Vec<FinalsRow>,
}

impl FinalsTable {
    /// First UTC MJD where Bulletin A polar motion or UT1-UTC carries a
    /// [`EopFlag::Predicted`] flag, matching Astropy `IERS_A.meta["predictive_mjd"]`.
    #[must_use]
    pub fn first_predicted_mjd(&self) -> Option<i32> {
        self.rows
            .iter()
            .find(|row| {
                row.pm_flag_a == Some(EopFlag::Predicted)
                    || row.ut1_flag_a == Some(EopFlag::Predicted)
            })
            .map(|row| row.mjd_utc)
    }

    /// Last UTC MJD carrying at least one populated Bulletin B column.
    #[must_use]
    pub fn last_bulletin_b_mjd(&self) -> Option<i32> {
        self.rows
            .iter()
            .rev()
            .find(|row| {
                row.pm_x_b_arcsec.is_some()
                    || row.pm_y_b_arcsec.is_some()
                    || row.ut1_utc_b_s.is_some()
                    || row.dx_b_mas.is_some()
                    || row.dy_b_mas.is_some()
                    || row.dpsi_b_mas.is_some()
                    || row.deps_b_mas.is_some()
            })
            .map(|row| row.mjd_utc)
    }

    /// Extract [`Ut1Entry`] rows for [`crate::astro::time::TimeTables::new`].
    ///
    /// Rows with a blank `UT1 - UTC` column are skipped (never substituted with
    /// zero). When `options.include_predictions` is `false`, rows whose resolved
    /// `UT1 - UTC` comes from a predicted (`'P'`) Bulletin A entry are omitted.
    #[must_use]
    pub fn to_ut1_entries(&self, options: &FinalsConversionOptions) -> Vec<Ut1Entry> {
        self.rows
            .iter()
            .filter_map(|row| {
                let (ut1_utc, source) = row.resolved_ut1_utc_s(options.prefer_bulletin_b)?;
                if !options.include_predictions && source == FinalsValueSource::BulletinAPredicted {
                    return None;
                }
                Some(Ut1Entry {
                    mjd: row.mjd_utc,
                    ut1_utc,
                })
            })
            .collect()
    }

    /// Project into [`Iers2010EopSample`] rows for
    /// [`Iers2010EarthOrientationProvider`] and
    /// [`crate::astro::frames::iau2006::Iau2006Rotation`].
    ///
    /// Refuses IAU 1980 `finals.*` tables because their celestial-pole columns
    /// carry `dPsi`/`dEps` rather than IAU 2000A `dX`/`dY`. Rows missing
    /// polar motion or `UT1 - UTC` are always skipped. Optional `LOD` and
    /// `dX`/`dY` columns follow `options.missing_lod` and
    /// `options.missing_celestial_pole`.
    pub fn to_iers2010_samples(
        &self,
        options: &FinalsConversionOptions,
    ) -> Result<Vec<Iers2010EopSample>, EopFileError> {
        if self.convention != CelestialPoleConvention::Iau2000A {
            return Err(EopFileError::Conversion {
                reason: "IAU 1980 finals table carries dPsi/dEps rather than IAU 2000A dX/dY"
                    .to_string(),
            });
        }
        let mut samples = Vec::new();
        for row in &self.rows {
            let Some(([xp_arcsec, yp_arcsec], pm_src)) =
                row.resolved_polar_motion_arcsec(options.prefer_bulletin_b)
            else {
                continue;
            };
            let Some((ut1_minus_utc_s, ut1_src)) =
                row.resolved_ut1_utc_s(options.prefer_bulletin_b)
            else {
                continue;
            };
            if !options.include_predictions
                && (pm_src == FinalsValueSource::BulletinAPredicted
                    || ut1_src == FinalsValueSource::BulletinAPredicted)
            {
                continue;
            }

            let lod_s = match row.lod_a_ms {
                Some(ms) => ms * 1.0e-3,
                None => match options.missing_lod {
                    MissingFieldPolicy::Keep => Iers2010EopSample::MISSING,
                    MissingFieldPolicy::Zero => 0.0,
                    MissingFieldPolicy::SkipRow => continue,
                },
            };

            let cel = row
                .resolved_celestial_pole_iau2000a_mas(options.prefer_bulletin_b)
                .filter(|(_, src)| {
                    options.include_predictions || *src != FinalsValueSource::BulletinAPredicted
                });
            let (dx_arcsec, dy_arcsec) = match cel {
                Some(([dx_mas, dy_mas], _)) => (dx_mas * 1.0e-3, dy_mas * 1.0e-3),
                None => match options.missing_celestial_pole {
                    MissingFieldPolicy::Keep => {
                        (Iers2010EopSample::MISSING, Iers2010EopSample::MISSING)
                    }
                    MissingFieldPolicy::Zero => (0.0, 0.0),
                    MissingFieldPolicy::SkipRow => continue,
                },
            };

            samples.push(Iers2010EopSample {
                mjd_utc: row.mjd_utc,
                xp_arcsec,
                yp_arcsec,
                ut1_minus_utc_s,
                lod_s,
                dx_arcsec,
                dy_arcsec,
                pole_rates_rad_s: None,
            });
        }
        Ok(samples)
    }

    /// Build an [`Iers2010EarthOrientationProvider`] using the crate's built-in
    /// leap-second table and the daily EOP rows selected by `options`.
    pub fn to_iers2010_provider(
        &self,
        options: &FinalsConversionOptions,
    ) -> Result<Iers2010EarthOrientationProvider, EopFileError> {
        let samples = self.to_iers2010_samples(options)?;
        Iers2010EarthOrientationProvider::new(samples).map_err(|err| EopFileError::Conversion {
            reason: err.to_string(),
        })
    }

    /// Build an [`Iers2010EarthOrientationProvider`] backed by both this file's
    /// daily EOP rows and a caller-supplied leap-second table.
    pub fn to_iers2010_provider_with_leap_seconds(
        &self,
        leap_seconds: Vec<LeapSecondEntry>,
        options: &FinalsConversionOptions,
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
    /// Rows preceding leap-second coverage (MJD 36934 when `leap_seconds`
    /// starts at the 1972-01-01 boundary, otherwise `leap_seconds[0].mjd`) or
    /// missing polar motion are skipped.
    pub fn to_polar_motion_samples(
        &self,
        leap_seconds: &[LeapSecondEntry],
        options: &FinalsConversionOptions,
    ) -> Result<Vec<PolarMotionSample>, EopFileError> {
        validate_and_lookup_leap_seconds(leap_seconds)?;
        let mut samples = Vec::new();
        for row in &self.rows {
            let Some(([xp, yp], src)) = row.resolved_polar_motion_arcsec(options.prefer_bulletin_b)
            else {
                continue;
            };
            if !options.include_predictions && src == FinalsValueSource::BulletinAPredicted {
                continue;
            }
            let Some(epoch_tdb_s) = utc_mjd_to_tdb_j2000_seconds(row.mjd_utc, 0.0, leap_seconds)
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

    /// Build a [`PolarMotionSeriesEarthOrientationProvider`] backed by both
    /// this file's polar-motion series and its UT1-UTC series together with
    /// `leap_seconds`.
    pub fn to_polar_motion_provider(
        &self,
        leap_seconds: Vec<LeapSecondEntry>,
        options: &FinalsConversionOptions,
    ) -> Result<PolarMotionSeriesEarthOrientationProvider, EopFileError> {
        let pm_samples = self.to_polar_motion_samples(&leap_seconds, options)?;
        let ut1_entries = self.to_ut1_entries(options);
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
        options: &FinalsConversionOptions,
    ) -> Result<(Iers2010EopSample, Iers2010EopSample), EopFileError> {
        let samples = self.to_iers2010_samples(options)?;
        bracket_samples(&samples, mjd_utc)
    }
}

pub(crate) fn bracket_samples(
    samples: &[Iers2010EopSample],
    mjd_utc: i32,
) -> Result<(Iers2010EopSample, Iers2010EopSample), EopFileError> {
    if samples.len() < 2 {
        return Err(EopFileError::Conversion {
            reason: "at least two daily EOP samples are required to bracket an epoch".to_string(),
        });
    }
    let first = samples[0].mjd_utc;
    let last = samples[samples.len() - 1].mjd_utc;
    if mjd_utc < first || mjd_utc > last {
        return Err(EopFileError::Conversion {
            reason: format!("MJD {mjd_utc} lies outside table range {first}..={last}"),
        });
    }
    let idx = samples.partition_point(|s| s.mjd_utc <= mjd_utc);
    let upper = idx.clamp(1, samples.len() - 1);
    Ok((samples[upper - 1], samples[upper]))
}

/// Parse an IERS `finals2000A.all`, `finals2000A.daily`, or `finals2000A.data`
/// byte slice (IAU 2000A `dX`/`dY` layout).
pub fn parse_finals2000a(bytes: &[u8]) -> Result<FinalsTable, EopFileError> {
    parse_finals_with_convention(bytes, CelestialPoleConvention::Iau2000A)
}

/// Parse an IERS `finals.all`, `finals.daily`, or `finals.data` byte slice
/// (IAU 1980 `dPsi`/`dEps` layout).
pub fn parse_finals_iau1980(bytes: &[u8]) -> Result<FinalsTable, EopFileError> {
    parse_finals_with_convention(bytes, CelestialPoleConvention::Iau1980)
}

fn parse_flag(
    line: &str,
    col_idx: usize,
    line_num: usize,
    field: &'static str,
) -> Result<Option<EopFlag>, EopFileError> {
    if col_idx >= line.len() {
        return Ok(None);
    }
    match line.as_bytes()[col_idx] {
        b' ' => Ok(None),
        b'I' => Ok(Some(EopFlag::Final)),
        b'P' => Ok(Some(EopFlag::Predicted)),
        other => Err(malformed(
            line_num,
            format!(
                "invalid flag byte {:?} in {field} (expected 'I', 'P', or space)",
                other as char
            ),
        )),
    }
}

fn parse_finals_with_convention(
    bytes: &[u8],
    convention: CelestialPoleConvention,
) -> Result<FinalsTable, EopFileError> {
    let lines = trim_trailing_blank_lines(decode_lines(bytes)?);
    if lines.is_empty() {
        return Err(EopFileError::Empty);
    }

    let mut rows = Vec::with_capacity(lines.len());
    for (line_num, line) in lines {
        if !line.is_ascii() {
            return Err(malformed(line_num, "finals record must be ASCII"));
        }
        if line.len() < 15 {
            return Err(malformed(
                line_num,
                format!(
                    "finals record too short ({} bytes, need at least 15)",
                    line.len()
                ),
            ));
        }

        for (start, end) in RESERVED_GAPS {
            require_spaces(line, start, end, line_num)?;
        }
        if line.len() > 185 {
            require_spaces(line, 185, line.len(), line_num)?;
        }

        let year_2digit = parse_required_fixed_i32(line, 0, 2, line_num, "year")?;
        if !(0..=99).contains(&year_2digit) {
            return Err(malformed(
                line_num,
                format!("2-digit year out of range: {year_2digit}"),
            ));
        }
        let month = parse_required_fixed_u8(line, 2, 4, line_num, "month")?;
        let day = parse_required_fixed_u8(line, 4, 6, line_num, "day")?;

        let mjd_text =
            fixed_slice(line, 7, 15).ok_or_else(|| malformed(line_num, "missing MJD field"))?;
        let mjd = parse_finite_f64(mjd_text, line_num, "mjd")?;
        if mjd.fract() != 0.0 || mjd < f64::from(i32::MIN) || mjd > f64::from(i32::MAX) {
            return Err(malformed(
                line_num,
                format!("finals MJD must be an integer day, got {mjd}"),
            ));
        }
        let mjd_utc = mjd as i32;
        let Some((full_year, expected_month, expected_day)) = civil_from_mjd(mjd_utc) else {
            return Err(malformed(
                line_num,
                format!("finals MJD {mjd_utc} precedes Julian Day Number 0"),
            ));
        };
        if full_year < 0 {
            return Err(malformed(
                line_num,
                format!("finals MJD {mjd_utc} resolves to negative year {full_year}"),
            ));
        }
        if full_year % 100 != year_2digit || expected_month != month || expected_day != day {
            return Err(malformed(
                line_num,
                format!(
                    "date {year_2digit:02}-{month:02}-{day:02} does not match MJD {mjd_utc} ({full_year:04}-{expected_month:02}-{expected_day:02})"
                ),
            ));
        }
        validate_civil_matches_mjd(full_year, month, day, mjd_utc, line_num)?;

        if let Some(prev) = rows.last() {
            let prev: &FinalsRow = prev;
            if mjd_utc <= prev.mjd_utc {
                return Err(EopFileError::NonMonotonicEpoch {
                    line: line_num,
                    reason: format!("MJD {mjd_utc} does not follow {}", prev.mjd_utc),
                });
            }
        }

        let pm_flag_a = parse_flag(line, 16, line_num, "pm_flag_a")?;
        let pm_x_a_arcsec = parse_optional_fixed_f64(line, 18, 27, line_num, "pm_x_a_arcsec")?;
        let pm_x_a_sigma_arcsec =
            parse_optional_fixed_f64(line, 27, 36, line_num, "pm_x_a_sigma_arcsec")?;
        let pm_y_a_arcsec = parse_optional_fixed_f64(line, 37, 46, line_num, "pm_y_a_arcsec")?;
        let pm_y_a_sigma_arcsec =
            parse_optional_fixed_f64(line, 46, 55, line_num, "pm_y_a_sigma_arcsec")?;

        let has_pm_a = pm_x_a_arcsec.is_some()
            || pm_x_a_sigma_arcsec.is_some()
            || pm_y_a_arcsec.is_some()
            || pm_y_a_sigma_arcsec.is_some();
        if pm_flag_a.is_some() != has_pm_a {
            return Err(malformed(
                line_num,
                "Bulletin A polar-motion flag does not match presence of polar-motion columns",
            ));
        }

        let ut1_flag_a = parse_flag(line, 57, line_num, "ut1_flag_a")?;
        let ut1_utc_a_s = parse_optional_fixed_f64(line, 58, 68, line_num, "ut1_utc_a_s")?;
        let ut1_utc_a_sigma_s =
            parse_optional_fixed_f64(line, 68, 78, line_num, "ut1_utc_a_sigma_s")?;
        let lod_a_ms = parse_optional_fixed_f64(line, 79, 86, line_num, "lod_a_ms")?;
        let lod_a_sigma_ms = parse_optional_fixed_f64(line, 86, 93, line_num, "lod_a_sigma_ms")?;

        let has_ut1_a = ut1_utc_a_s.is_some()
            || ut1_utc_a_sigma_s.is_some()
            || lod_a_ms.is_some()
            || lod_a_sigma_ms.is_some();
        if ut1_flag_a.is_some() != has_ut1_a {
            return Err(malformed(
                line_num,
                "Bulletin A UT1 flag does not match presence of UT1/LOD columns",
            ));
        }

        let celestial_flag_a = parse_flag(line, 95, line_num, "celestial_flag_a")?;
        let cel1_a = parse_optional_fixed_f64(line, 97, 106, line_num, "celestial_a_1_mas")?;
        let cel1_a_sigma =
            parse_optional_fixed_f64(line, 106, 115, line_num, "celestial_a_1_sigma_mas")?;
        let cel2_a = parse_optional_fixed_f64(line, 116, 125, line_num, "celestial_a_2_mas")?;
        let cel2_a_sigma =
            parse_optional_fixed_f64(line, 125, 134, line_num, "celestial_a_2_sigma_mas")?;

        let has_cel_a = cel1_a.is_some()
            || cel1_a_sigma.is_some()
            || cel2_a.is_some()
            || cel2_a_sigma.is_some();
        if celestial_flag_a.is_some() != has_cel_a {
            return Err(malformed(
                line_num,
                "Bulletin A celestial-pole flag does not match presence of nutation columns",
            ));
        }

        let pm_x_b_arcsec = parse_optional_fixed_f64(line, 134, 144, line_num, "pm_x_b_arcsec")?;
        let pm_y_b_arcsec = parse_optional_fixed_f64(line, 144, 154, line_num, "pm_y_b_arcsec")?;
        let ut1_utc_b_s = parse_optional_fixed_f64(line, 154, 165, line_num, "ut1_utc_b_s")?;
        let cel1_b = parse_optional_fixed_f64(line, 165, 175, line_num, "celestial_b_1_mas")?;
        let cel2_b = parse_optional_fixed_f64(line, 175, 185, line_num, "celestial_b_2_mas")?;

        let (
            dx_a_mas,
            dx_a_sigma_mas,
            dy_a_mas,
            dy_a_sigma_mas,
            dpsi_a_mas,
            dpsi_a_sigma_mas,
            deps_a_mas,
            deps_a_sigma_mas,
            dx_b_mas,
            dy_b_mas,
            dpsi_b_mas,
            deps_b_mas,
        ) = match convention {
            CelestialPoleConvention::Iau2000A => (
                cel1_a,
                cel1_a_sigma,
                cel2_a,
                cel2_a_sigma,
                None,
                None,
                None,
                None,
                cel1_b,
                cel2_b,
                None,
                None,
            ),
            CelestialPoleConvention::Iau1980 => (
                None,
                None,
                None,
                None,
                cel1_a,
                cel1_a_sigma,
                cel2_a,
                cel2_a_sigma,
                None,
                None,
                cel1_b,
                cel2_b,
            ),
        };

        rows.push(FinalsRow {
            year: full_year,
            month,
            day,
            mjd,
            mjd_utc,
            pm_flag_a,
            pm_x_a_arcsec,
            pm_x_a_sigma_arcsec,
            pm_y_a_arcsec,
            pm_y_a_sigma_arcsec,
            ut1_flag_a,
            ut1_utc_a_s,
            ut1_utc_a_sigma_s,
            lod_a_ms,
            lod_a_sigma_ms,
            celestial_flag_a,
            dx_a_mas,
            dx_a_sigma_mas,
            dy_a_mas,
            dy_a_sigma_mas,
            dpsi_a_mas,
            dpsi_a_sigma_mas,
            deps_a_mas,
            deps_a_sigma_mas,
            pm_x_b_arcsec,
            pm_y_b_arcsec,
            ut1_utc_b_s,
            dx_b_mas,
            dy_b_mas,
            dpsi_b_mas,
            deps_b_mas,
        });
    }

    Ok(FinalsTable { convention, rows })
}
