//! Repeating-geometry residual filtering.
//!
//! This module is a pure post-processing kernel for residual arrays. It models
//! local-environment repeat signatures as a phase-stacked template at a supplied
//! repeat period, then subtracts only corrections backed by the requested prior
//! coverage.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::astro::math::dyadic;
use crate::astro::math::robust::median_wide;
use crate::astro::math::wide::{Real, Wide};
use crate::astro::time::Duration;
use crate::constants::SECONDS_PER_DAY;
use crate::ephemeris::BroadcastEphemeris;
use crate::estimation::{
    ewma_update, normal_spread, normal_spread_wide, spread_in_binary64, PrimitiveError,
};
use crate::validate;
use crate::{GnssSatelliteId, GnssSystem};

/// Length of the mean sidereal day used for constellation-default GPS phasing.
///
/// The value is 23 h 56 min 4.0905 s, stored as an integer nanosecond duration
/// so [`repeat_period`] does not depend on floating-point rounding.
pub const SIDEREAL_DAY_NANOS: i128 = 86_164_090_500_000;

/// Length of the mean sidereal day in SI seconds.
pub const SIDEREAL_DAY_SECONDS: f64 = 86_164.090_5;

/// Largest number of phase bins a [`SiderealFilterOutput`] holds.
const MAX_OUTPUT_PHASE_BINS: u64 = 1 << 32;

/// Errors returned by sidereal filtering and repeat-period helpers.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SiderealFilterError {
    /// A public input was not usable.
    #[error("invalid sidereal filter {field}: {reason}")]
    InvalidInput {
        /// Field name for the failing input.
        field: &'static str,
        /// Human-readable reason for the failure.
        reason: &'static str,
    },
    /// No broadcast record covered the requested satellite and epoch.
    #[error("no broadcast record for {sat} at requested epoch")]
    NoBroadcastRecord {
        /// Satellite without a selected broadcast record.
        sat: GnssSatelliteId,
    },
    /// The requested constellation has no Keplerian broadcast-repeat path.
    #[error("unsupported orbit repeat constellation {system}")]
    UnsupportedConstellation {
        /// Unsupported constellation.
        system: GnssSystem,
    },
}

/// Template estimator used by [`sidereal_filter`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SiderealTemplateMethod {
    /// Arithmetic mean of the prior values in the same phase bin.
    #[default]
    Mean,
    /// MAD-gated mean of the prior values in the same phase bin.
    RobustMad,
    /// Exponentially weighted mean of prior values in the same phase bin.
    Ewma {
        /// EWMA gain in `[0, 1]`.
        alpha: f64,
    },
}

/// Options controlling residual template stacking.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SiderealFilterOptions {
    /// Sampling interval of the residual array.
    pub sample_interval: Duration,
    /// Maximum number of prior repeats retained per phase bin.
    pub prior_periods: usize,
    /// Minimum prior samples required before a correction is applied.
    pub min_coverage: usize,
    /// Template estimator applied to prior samples.
    pub template_method: SiderealTemplateMethod,
}

impl Default for SiderealFilterOptions {
    fn default() -> Self {
        Self {
            sample_interval: Duration::from_nanos(1_000_000_000),
            prior_periods: 1,
            min_coverage: 1,
            template_method: SiderealTemplateMethod::Mean,
        }
    }
}

/// Output of [`sidereal_filter`].
#[derive(Debug, Clone, PartialEq)]
pub struct SiderealFilterOutput {
    /// Residuals after subtracting covered repeat-template corrections.
    pub filtered: Vec<f64>,
    /// Last correction template applied for each phase bin.
    ///
    /// Bins that never reached [`SiderealFilterOptions::min_coverage`] are
    /// stored as `NaN` and marked in [`Self::under_covered`].
    pub template: Vec<f64>,
    /// Prior-sample count backing the last template decision for each phase bin.
    pub coverage: Vec<usize>,
    /// `true` for phase bins whose last decision had insufficient coverage.
    pub under_covered: Vec<bool>,
}

/// Return the default ground-track repeat period for a GNSS constellation.
///
/// GPS, QZSS, NavIC, and SBAS default to one mean sidereal day. GLONASS,
/// Galileo, and BeiDou use the design repeat cycles of 8, 10, and 7 sidereal
/// days respectively. Use [`orbit_repeat_lag`] when a GPS-like per-satellite
/// broadcast-orbit refinement is available.
pub fn repeat_period(system: GnssSystem) -> Duration {
    let sidereal_days = match system {
        GnssSystem::Gps | GnssSystem::Qzss | GnssSystem::Navic | GnssSystem::Sbas => 1,
        GnssSystem::Glonass => 8,
        GnssSystem::Galileo => 10,
        GnssSystem::BeiDou => 7,
    };
    Duration::from_nanos(SIDEREAL_DAY_NANOS * sidereal_days)
}

/// Compute a per-satellite orbital repeat lag from a broadcast ephemeris.
///
/// The selected broadcast record supplies the square root of semi-major axis
/// and the mean-motion correction. The returned lag is `4*pi/n`, where
/// `n = sqrt(GM / a^3) + delta_n`, matching the orbit-repeat construction used
/// for modified sidereal filtering.
pub fn orbit_repeat_lag(
    ephemeris: &BroadcastEphemeris,
    sat: GnssSatelliteId,
    near_epoch_j2000_s: f64,
) -> Result<Duration, SiderealFilterError> {
    validate::finite(near_epoch_j2000_s, "near_epoch_j2000_s").map_err(non_finite)?;
    if !matches!(
        sat.system,
        GnssSystem::Gps | GnssSystem::Galileo | GnssSystem::BeiDou | GnssSystem::Qzss
    ) {
        return Err(SiderealFilterError::UnsupportedConstellation { system: sat.system });
    }
    let record = ephemeris
        .select_record_at(sat, near_epoch_j2000_s)
        .ok_or(SiderealFilterError::NoBroadcastRecord { sat })?;
    let repeat_s = orbit_repeat_seconds(
        record.elements.sqrt_a,
        record.elements.delta_n,
        record.constants().gm_m3_s2,
    )?;
    Duration::from_seconds(repeat_s).map_err(|_| invalid_input("orbit_repeat_lag", "out of range"))
}

/// Remove a repeating residual component by phase-stacking prior repeats.
///
/// Samples are assigned to phase bins by `(index * sample_interval) mod period`.
/// A correction is subtracted only after a phase bin has at least
/// [`SiderealFilterOptions::min_coverage`] prior samples. Under-covered samples
/// are returned unchanged and the corresponding phase bins are flagged.
///
/// The template of a [`SiderealTemplateMethod::Mean`] or
/// [`SiderealTemplateMethod::RobustMad`] is the binary64 sum over the count, or
/// the exact mean rounded once where that sum overflows. A series with a filtered
/// sample beyond the range of binary64 is refused with
/// [`SiderealFilterError::InvalidInput`].
///
/// The output holds one template, count and flag per phase bin, 17 bytes on a
/// 64-bit target. A period of more than `2^32` sample intervals is refused with
/// [`SiderealFilterError::InvalidInput`], as is one for whose bins the allocator
/// refuses the memory. An operating system can grant more memory than it can
/// provide; a long period below the limit can then still end the process.
pub fn sidereal_filter(
    series: &[f64],
    period: Duration,
    options: SiderealFilterOptions,
) -> Result<SiderealFilterOutput, SiderealFilterError> {
    validate_series(series)?;
    validate_options(options)?;
    let period_s = validate_positive_duration(period, "period")?;
    let sample_interval_s =
        validate_positive_duration(options.sample_interval, "options.sample_interval")?;
    let bins = phase_bin_count(period_s, sample_interval_s)?;

    let mut histories = BTreeMap::<usize, Vec<f64>>::new();
    let mut filtered = Vec::with_capacity(series.len());
    // Reserved together, so that a refusal comes before any bin is written.
    let mut template = reserved_bins(bins)?;
    let mut coverage = reserved_bins(bins)?;
    let mut under_covered = reserved_bins(bins)?;
    template.resize(bins, f64::NAN);
    coverage.resize(bins, 0usize);
    under_covered.resize(bins, true);

    for (sample_index, &sample) in series.iter().enumerate() {
        let bin = phase_bin(sample_index, period_s, sample_interval_s, bins);
        let history = histories.entry(bin).or_default();
        let prior_count = history.len();
        coverage[bin] = prior_count;
        under_covered[bin] = prior_count < options.min_coverage;

        if prior_count >= options.min_coverage {
            let correction = estimate_template(history, options.template_method)?;
            template[bin] = correction;
            let residual = sample - correction;
            if !residual.is_finite() {
                return Err(invalid_input("series", "filtered samples must be finite"));
            }
            filtered.push(residual);
        } else {
            filtered.push(sample);
        }

        history.push(sample);
        while history.len() > options.prior_periods {
            history.remove(0);
        }
    }

    Ok(SiderealFilterOutput {
        filtered,
        template,
        coverage,
        under_covered,
    })
}

/// Score repeating components at candidate periods for 1 Hz samples.
///
/// The returned strength is a robust variance-reduction score in `[0, 1]`,
/// where `1` means the period template removes all robust spread and `0` means
/// no robust spread reduction was measured. Use
/// [`periodicity_strength_with_sample_interval`] for other sample cadences.
pub fn periodicity_strength(
    series: &[f64],
    candidate_periods: &[Duration],
) -> Result<Vec<(Duration, f64)>, SiderealFilterError> {
    periodicity_strength_with_sample_interval(
        series,
        candidate_periods,
        Duration::from_nanos(1_000_000_000),
    )
}

/// Score repeating components at candidate periods for an explicit cadence.
///
/// Each candidate period is converted to phase bins at `sample_interval`.
/// Bins with fewer than two samples do not contribute a confident template.
/// The score uses the estimate of [`mad_spread`](crate::estimation::mad_spread)
/// for both the input and period-template residual spread. Every finite series
/// has a score: where a sum, spread or residual is beyond the range of binary64,
/// the whole score is computed with an unbounded exponent range.
pub fn periodicity_strength_with_sample_interval(
    series: &[f64],
    candidate_periods: &[Duration],
    sample_interval: Duration,
) -> Result<Vec<(Duration, f64)>, SiderealFilterError> {
    validate_series(series)?;
    if series.len() < 2 {
        return Err(invalid_input("series", "must contain at least two samples"));
    }
    let sample_interval_s = validate_positive_duration(sample_interval, "sample_interval")?;
    let baseline = spread_in_binary64(series);
    let mut scores = Vec::with_capacity(candidate_periods.len());

    for &period in candidate_periods {
        let period_s = validate_positive_duration(period, "candidate_periods")?;
        let bins = phase_bin_count(period_s, sample_interval_s)?;
        let strength = if baseline == Some(0.0) {
            0.0
        } else {
            periodicity_strength_one(series, period_s, sample_interval_s, bins, baseline)?
        };
        scores.push((period, strength));
    }

    Ok(scores)
}

fn periodicity_strength_one(
    series: &[f64],
    period_s: f64,
    sample_interval_s: f64,
    bins: usize,
    baseline: Option<f64>,
) -> Result<f64, SiderealFilterError> {
    // Only the bins that hold samples take memory, however many sample
    // intervals the period has.
    let mut phases = BTreeMap::<usize, Vec<usize>>::new();
    for sample_index in 0..series.len() {
        let bin = phase_bin(sample_index, period_s, sample_interval_s, bins);
        phases.entry(bin).or_default().push(sample_index);
    }

    let covered: Vec<_> = phases
        .into_values()
        .filter(|indices| indices.len() >= 2)
        .collect();
    if covered.is_empty() {
        return Ok(0.0);
    }

    let ratio = match binary64_spread_ratio(series, &covered, baseline)? {
        Some(ratio) => ratio,
        None => unbounded_spread_ratio(series, &covered)?,
    };
    let raw = 1.0 - crate::astro::math::powi(ratio, 2);
    Ok(raw.clamp(0.0, 1.0))
}

/// The spread of the residuals over `baseline`, that of the series. `None` where a
/// sum, spread or residual is beyond the range of binary64.
fn binary64_spread_ratio(
    series: &[f64],
    covered: &[Vec<usize>],
    baseline: Option<f64>,
) -> Result<Option<f64>, SiderealFilterError> {
    let Some(baseline) = baseline else {
        return Ok(None);
    };
    let mut residuals = series.to_vec();
    for indices in covered {
        let values: Vec<_> = indices.iter().map(|&index| series[index]).collect();
        let Some(spread) = spread_in_binary64(&values) else {
            return Ok(None);
        };
        // An infinite template gives infinite residuals.
        let correction = robust_mad_template(&values, Wide::from(spread), |_| f64::INFINITY)?;
        for &index in indices {
            residuals[index] -= correction;
        }
    }
    if !residuals.iter().all(|residual| residual.is_finite()) {
        return Ok(None);
    }
    Ok(spread_in_binary64(&residuals).map(|spread| spread / baseline))
}

/// The spread of the residuals over that of the series, every step of it with
/// binary64's 53 bits and an unbounded exponent range. A step taken from the
/// binary64 evaluation instead could carry the coarser rounding of subnormal
/// values into one of the two spreads only. Infinite for a series without a spread,
/// which scores 0.
fn unbounded_spread_ratio(
    series: &[f64],
    covered: &[Vec<usize>],
) -> Result<f64, SiderealFilterError> {
    let spread = |values: &[Wide]| normal_spread_wide(values).map_err(map_primitive_error);
    let series: Vec<_> = series.iter().copied().map(Wide::from).collect();
    let baseline = spread(&series)?;
    if baseline.is_zero() {
        return Ok(f64::INFINITY);
    }
    let mut residuals = series.clone();
    for indices in covered {
        let values: Vec<_> = indices.iter().map(|&index| series[index]).collect();
        let median = median_wide(values.clone())
            .ok_or_else(|| invalid_input("values", "must not be empty"))?;
        let gate = Wide::from(3.0) * spread(&values)?;
        let mut sum = Wide::from(0.0);
        let mut count = 0usize;
        for &value in &values {
            if (value - median).abs().total_cmp(&gate).is_le() {
                sum = sum + value;
                count += 1;
            }
        }
        let correction = if gate.is_zero() || count == 0 {
            median
        } else {
            sum / Wide::from(count as f64)
        };
        for &index in indices {
            residuals[index] = series[index] - correction;
        }
    }
    Ok((spread(&residuals)? / baseline).to_f64())
}

fn orbit_repeat_seconds(
    sqrt_a: f64,
    delta_n: f64,
    gm_m3_s2: f64,
) -> Result<f64, SiderealFilterError> {
    validate_positive(sqrt_a, "record.elements.sqrt_a")?;
    validate::finite(delta_n, "record.elements.delta_n").map_err(non_finite)?;
    validate_positive(gm_m3_s2, "record.constants.gm_m3_s2")?;
    let a = sqrt_a * sqrt_a;
    let n0 = (gm_m3_s2 / (a * a * a)).sqrt();
    let n = n0 + delta_n;
    validate_positive(n, "record.mean_motion")?;
    let repeat_s = 4.0 * PI / n;
    validate_positive(repeat_s, "orbit_repeat_lag")
}

fn validate_options(options: SiderealFilterOptions) -> Result<(), SiderealFilterError> {
    if options.prior_periods == 0 {
        return Err(invalid_input("options.prior_periods", "must be positive"));
    }
    if options.min_coverage == 0 {
        return Err(invalid_input("options.min_coverage", "must be positive"));
    }
    match options.template_method {
        SiderealTemplateMethod::Mean | SiderealTemplateMethod::RobustMad => {}
        SiderealTemplateMethod::Ewma { alpha } => {
            validate::finite(alpha, "options.template_method.alpha").map_err(non_finite)?;
            if !(0.0..=1.0).contains(&alpha) {
                return Err(invalid_input(
                    "options.template_method.alpha",
                    "must be in [0, 1]",
                ));
            }
        }
    }
    Ok(())
}

fn validate_series(series: &[f64]) -> Result<(), SiderealFilterError> {
    for &sample in series {
        validate::finite(sample, "series").map_err(non_finite)?;
    }
    Ok(())
}

fn validate_positive_duration(
    duration: Duration,
    field: &'static str,
) -> Result<f64, SiderealFilterError> {
    if duration.nanos <= 0 {
        return Err(invalid_input(field, "must be positive"));
    }
    let seconds = duration.as_seconds();
    validate_positive(seconds, field)
}

fn non_finite(error: validate::FieldError) -> SiderealFilterError {
    invalid_input(error.field(), "must be finite")
}

fn validate_positive(value: f64, field: &'static str) -> Result<f64, SiderealFilterError> {
    validate::finite(value, field).map_err(non_finite)?;
    if value > 0.0 {
        Ok(value)
    } else {
        Err(invalid_input(field, "must be positive"))
    }
}

fn phase_bin_count(period_s: f64, sample_interval_s: f64) -> Result<usize, SiderealFilterError> {
    let bins = (period_s / sample_interval_s).ceil();
    if !bins.is_finite() || bins < 1.0 || bins > usize::MAX as f64 {
        return Err(invalid_input("period", "phase-bin count is out of range"));
    }
    Ok(bins as usize)
}

/// Room for one value per phase bin of a [`SiderealFilterOutput`].
fn reserved_bins<T>(bins: usize) -> Result<Vec<T>, SiderealFilterError> {
    let too_many = || invalid_input("period", "too many phase bins");
    if bins as u64 > MAX_OUTPUT_PHASE_BINS {
        return Err(too_many());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(bins).map_err(|_| too_many())?;
    Ok(out)
}

fn phase_bin(sample_index: usize, period_s: f64, sample_interval_s: f64, bins: usize) -> usize {
    let phase_s = (sample_index as f64 * sample_interval_s).rem_euclid(period_s);
    let bin = (phase_s / sample_interval_s).floor() as usize;
    bin.min(bins - 1)
}

fn estimate_template(
    values: &[f64],
    method: SiderealTemplateMethod,
) -> Result<f64, SiderealFilterError> {
    match method {
        SiderealTemplateMethod::Mean => mean(values),
        SiderealTemplateMethod::RobustMad => {
            let spread = normal_spread(values).map_err(map_primitive_error)?;
            robust_mad_template(values, spread, exact_mean)
        }
        SiderealTemplateMethod::Ewma { alpha } => ewma_template(values, alpha),
    }
}

fn mean(values: &[f64]) -> Result<f64, SiderealFilterError> {
    if values.is_empty() {
        return Err(invalid_input("values", "must not be empty"));
    }
    let sum: f64 = values.iter().sum();
    Ok(if sum.is_finite() {
        sum / values.len() as f64
    } else {
        exact_mean(values)
    })
}

fn ewma_template(values: &[f64], alpha: f64) -> Result<f64, SiderealFilterError> {
    let Some((&first, rest)) = values.split_first() else {
        return Err(invalid_input("values", "must not be empty"));
    };
    let mut template = first;
    for &sample in rest {
        template = ewma_update(template, sample, alpha).map_err(map_primitive_error)?;
    }
    Ok(template)
}

/// The mean of the values within three times `spread` of their median, by `overflowed_mean`
/// where a partial sum is beyond the range of binary64.
fn robust_mad_template(
    values: &[f64],
    spread: Wide,
    overflowed_mean: fn(&[f64]) -> f64,
) -> Result<f64, SiderealFilterError> {
    let median = median(values)?;
    if spread.is_zero() {
        return Ok(median);
    }
    let wide_gate = Wide::from(3.0) * spread;
    let gate = wide_gate.to_f64();
    let is_near = |value: f64| {
        let deviation = (value - median).abs();
        if deviation.is_finite() || gate.is_finite() {
            deviation <= gate
        } else {
            let deviation = (Wide::from(value) - Wide::from(median)).abs();
            deviation.total_cmp(&wide_gate).is_le()
        }
    };
    let mut sum = 0.0;
    let mut count = 0usize;
    for &value in values {
        if is_near(value) {
            sum += value;
            count += 1;
        }
    }
    if count == 0 {
        Ok(median)
    } else if sum.is_finite() {
        Ok(sum / count as f64)
    } else {
        let near: Vec<_> = values.iter().copied().filter(|&x| is_near(x)).collect();
        Ok(overflowed_mean(&near))
    }
}

/// The exact mean, rounded once.
fn exact_mean(values: &[f64]) -> f64 {
    dyadic::mean(values.iter().copied()).unwrap_or(f64::NAN)
}

fn median(values: &[f64]) -> Result<f64, SiderealFilterError> {
    let mut sorted = values.to_vec();
    crate::astro::math::robust::median_sorting_in_place(&mut sorted)
        .ok_or_else(|| invalid_input("values", "must not be empty"))
}

fn map_primitive_error(error: PrimitiveError) -> SiderealFilterError {
    match error {
        PrimitiveError::InvalidInput { field, reason } => {
            SiderealFilterError::InvalidInput { field, reason }
        }
    }
}

const fn invalid_input(field: &'static str, reason: &'static str) -> SiderealFilterError {
    SiderealFilterError::InvalidInput { field, reason }
}

/// Return the 24-hour solar day as a duration for diagnostic callers.
pub fn solar_day_period() -> Duration {
    Duration::from_nanos((SECONDS_PER_DAY as i128) * 1_000_000_000)
}

#[cfg(test)]
mod tests {
    //! Validation provenance:
    //!
    //! - Sidereal day: the mean sidereal day constant is checked at the exact
    //!   integer nanosecond value for 23 h 56 min 4.0905 s.
    //! - Agnew and Larson, "Finding the Repeat Times of the GPS Constellation":
    //!   the orbit-repeat formula `n = sqrt(GM / a^3) + delta_n`,
    //!   `To = 4*pi/n` is checked against the Table 1 SV 1 orbit repeat time
    //!   of 86152.95 s.
    //! - Synthetic filtering tests use exact binary residual templates so the
    //!   recovered template and current-cycle noise floor are bit-exact.

    use super::*;
    use crate::astro::time::GnssWeekTow;
    use crate::broadcast::{ClockPolynomial, ConstellationConstants, KeplerianElements};
    use crate::constants::{GPS_EPOCH_TO_J2000_S, SECONDS_PER_HOUR, SECONDS_PER_WEEK};
    use crate::rinex_nav::{BroadcastGroupDelays, BroadcastIssue, BroadcastRecord, NavMessage};

    #[test]
    fn periods_of_many_sample_intervals_need_no_bin_of_their_own() {
        // The nanosecond interval makes 1e18 phase bins, all but five of them
        // empty; no bin holds two samples.
        let series = [0.5, -1.0, 2.0, 0.25, 1.0];
        let period = Duration::from_nanos(1_000_000_000_000_000_000);
        let nanosecond = Duration::from_nanos(1);
        let scores =
            periodicity_strength_with_sample_interval(&series, &[period], nanosecond).unwrap();
        assert_eq!(scores, [(period, 0.0)]);

        // The output of the filter has one entry per bin.
        let options = SiderealFilterOptions {
            sample_interval: nanosecond,
            ..SiderealFilterOptions::default()
        };
        assert_eq!(
            sidereal_filter(&series, period, options),
            Err(invalid_input("period", "too many phase bins"))
        );
    }

    #[test]
    fn samples_near_the_largest_double_are_filtered_or_refused() {
        let period = Duration::from_nanos(1_000_000_000);
        for template_method in [
            SiderealTemplateMethod::Mean,
            SiderealTemplateMethod::RobustMad,
        ] {
            let options = SiderealFilterOptions {
                sample_interval: period,
                min_coverage: 1,
                prior_periods: 2,
                template_method,
            };
            // The sum of two samples is beyond binary64, their mean is not.
            let out = sidereal_filter(&[1.5e308; 3], period, options).unwrap();
            assert_eq!(out.filtered, [1.5e308, 0.0, 0.0]);
            assert_eq!(out.template, [1.5e308]);
            assert_eq!(
                sidereal_filter(&[1.5e308, -1.5e308], period, options),
                Err(invalid_input("series", "filtered samples must be finite"))
            );
        }
    }

    fn one_bin(
        min_coverage: usize,
        prior_periods: usize,
        template_method: SiderealTemplateMethod,
    ) -> (Duration, SiderealFilterOptions) {
        let period = Duration::from_nanos(1_000_000_000);
        let options = SiderealFilterOptions {
            sample_interval: period,
            prior_periods,
            min_coverage,
            template_method,
        };
        (period, options)
    }

    /// The score does not depend on the scale of the series, and `2^-8` of each
    /// of these is exact and far from overflow.
    #[test]
    fn scores_near_the_largest_double_are_those_of_the_scaled_series() {
        let max = f64::MAX;
        let cases: [(&[f64], i128, f64); 7] = [
            (&[1.7e308, 0.0, 1e308, -1.7e308], 1, 0.0),
            (&[0.0, 1.7e308, 1.5e308, 1e308], 3, 0.0),
            (&[1e308, 1e308, 0.0, 1e308], 1, 0.0),
            // No spread, with a median whose sum overflows.
            (&[1e308; 4], 2, 0.0),
            // Every bin repeats exactly, with a spread beyond binary64.
            (&[max, -max, max, -max], 2, 1.0),
            (&[max, -max, 0.5 * max, max, -max, 0.5 * max], 3, 1.0),
            // Residuals of 2.4e308 around the mean of a bin.
            (&[max, max, max, -max, -max, max, 0.0, max], 2, 0.0),
        ];
        for (series, seconds, expected) in cases {
            let period = [Duration::from_nanos(seconds * 1_000_000_000)];
            let score = |series: &[f64]| periodicity_strength(series, &period).unwrap()[0].1;
            let scaled: Vec<_> = series.iter().map(|x| x / 256.0).collect();
            assert_eq!(score(&scaled), expected, "{series:?} scaled");
            assert_eq!(score(series), expected, "{series:?}");
        }
    }

    /// The median deviations are a few units of `2^-1074`, and residuals
    /// of the bins are beyond binary64. The exact scores follow from the medians.
    #[test]
    fn scores_of_subnormal_spreads_beside_the_largest_double_are_exact() {
        let max = f64::MAX;
        let units = |k: i64| k as f64 * f64::from_bits(1);
        let cases: [([f64; 7], i128, f64); 2] = [
            // The median deviation is six units before and after.
            ([0.0, -1e308, 0.0, -max, units(6), max, 0.0], 2, 0.0),
            // The median deviation falls from six units to two.
            (
                [
                    max,
                    units(5),
                    units(-1),
                    -1.7e308,
                    units(2),
                    units(-2),
                    -max,
                ],
                3,
                8.0 / 9.0,
            ),
        ];
        for (series, seconds, expected) in cases {
            let period = [Duration::from_nanos(seconds * 1_000_000_000)];
            let score = periodicity_strength(&series, &period).unwrap()[0].1;
            assert!((score - expected).abs() < 1e-15, "{series:?}: {score}");
        }
    }

    #[test]
    fn robust_template_near_the_largest_double_rejects_outliers() {
        let (period, options) = one_bin(4, 4, SiderealTemplateMethod::RobustMad);
        // The median of the history is 1e308 and its deviation 0.
        let series = [5e307, 1e308, 1e308, 1e308, 0.0];
        let out = sidereal_filter(&series, period, options).unwrap();
        assert_eq!(out.template, [1e308]);
        assert_eq!(out.filtered[4], -1e308);
    }

    #[test]
    fn means_near_the_largest_double_are_rounded_once() {
        let (period, options) = one_bin(3, 3, SiderealTemplateMethod::Mean);
        let max = f64::MAX;
        for (history, mean) in [
            ([max; 3], max),
            ([-max; 3], -max),
            ([max, max, -max], max / 3.0),
            ([max, -max, 3.0], 1.0),
        ] {
            let mut series = history.to_vec();
            series.push(0.0);
            let out = sidereal_filter(&series, period, options).unwrap();
            assert_eq!(out.template, [mean]);
            assert_eq!(out.filtered[3], -mean);
        }
    }

    #[test]
    fn ewma_template_of_samples_far_apart_is_finite() {
        let (period, options) = one_bin(2, 2, SiderealTemplateMethod::Ewma { alpha: 0.5 });
        let max = f64::MAX;
        let out = sidereal_filter(&[max, -max, 1.0], period, options).unwrap();
        assert_eq!(out.template, [0.0]);
        assert_eq!(out.filtered, [max, -max, 1.0]);
    }

    #[test]
    fn repeat_periods_use_documented_sidereal_day_multiples() {
        assert_eq!(
            repeat_period(GnssSystem::Gps),
            Duration::from_nanos(SIDEREAL_DAY_NANOS)
        );
        assert_eq!(
            repeat_period(GnssSystem::Glonass),
            Duration::from_nanos(SIDEREAL_DAY_NANOS * 8)
        );
        assert_eq!(
            repeat_period(GnssSystem::Galileo),
            Duration::from_nanos(SIDEREAL_DAY_NANOS * 10)
        );
        assert_eq!(
            repeat_period(GnssSystem::BeiDou),
            Duration::from_nanos(SIDEREAL_DAY_NANOS * 7)
        );
    }

    #[test]
    fn orbit_repeat_lag_matches_agnew_larson_sv1_table_value() {
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite");
        let target_repeat_s = 86_152.95;
        let record = agnew_larson_table_record(sat, target_repeat_s);
        let week = record.toe.week;
        let toe = record.toe.tow_s;
        let store = BroadcastEphemeris::new(vec![record]).expect("valid broadcast store");
        let near_epoch_j2000_s = f64::from(week) * SECONDS_PER_WEEK + toe - GPS_EPOCH_TO_J2000_S;

        let lag = orbit_repeat_lag(&store, sat, near_epoch_j2000_s)
            .expect("orbit repeat lag from selected record");
        let repeat_s = lag.as_seconds();

        assert!(
            (repeat_s - target_repeat_s).abs() <= 1.0e-9,
            "repeat_s={repeat_s:.12}"
        );
    }

    #[test]
    fn sidereal_filter_recovers_exact_template_and_noise_floor() {
        let injected = [1.0, 0.5, -0.25, -1.25, 2.0, -0.75, 0.125, 0.875];
        let noise = [0.125, -0.25, 0.0625, 0.0, -0.125, 0.25, -0.0625, 0.1875];
        let mut series = injected.to_vec();
        series.extend(
            injected
                .iter()
                .zip(noise)
                .map(|(&signal, noise)| signal + noise),
        );

        let output = sidereal_filter(
            &series,
            Duration::from_nanos(8_000_000_000),
            SiderealFilterOptions::default(),
        )
        .expect("sidereal filter");

        assert_eq!(&output.template, &injected);
        assert_eq!(&output.filtered[8..], &noise);
        assert_eq!(variance(&output.filtered[8..]), variance(&noise));
        assert_eq!(output.coverage, vec![1; injected.len()]);
        assert_eq!(output.under_covered, vec![false; injected.len()]);
    }

    #[test]
    fn short_or_undercovered_series_is_flagged_and_left_unchanged() {
        let series = [0.25, -0.5, 0.75, -1.0, 1.25];
        let output = sidereal_filter(
            &series,
            Duration::from_nanos(4_000_000_000),
            SiderealFilterOptions {
                min_coverage: 2,
                ..SiderealFilterOptions::default()
            },
        )
        .expect("sidereal filter");

        assert_eq!(output.filtered, series);
        assert_eq!(output.coverage, vec![1, 0, 0, 0]);
        assert_eq!(output.under_covered, vec![true, true, true, true]);
        assert!(output.template.iter().all(|value| value.is_nan()));
    }

    #[test]
    fn periodicity_strength_separates_solar_and_sidereal_components() {
        let solar = solar_day_period();
        let sidereal = repeat_period(GnssSystem::Gps);
        let cadence = Duration::from_nanos(60_000_000_000);
        let samples = (5.0 * SECONDS_PER_DAY / cadence.as_seconds()) as usize;

        let solar_only = patterned_period_series(samples, solar, cadence, 1.0);
        let sidereal_only = patterned_period_series(samples, sidereal, cadence, 1.0);
        let mixed = solar_only
            .iter()
            .zip(&sidereal_only)
            .map(|(&solar, &sidereal)| solar + 0.5 * sidereal)
            .collect::<Vec<_>>();
        let candidates = [solar, sidereal];

        let solar_scores =
            periodicity_strength_with_sample_interval(&solar_only, &candidates, cadence)
                .expect("solar scores");
        let sidereal_scores =
            periodicity_strength_with_sample_interval(&sidereal_only, &candidates, cadence)
                .expect("sidereal scores");
        let mixed_scores = periodicity_strength_with_sample_interval(&mixed, &candidates, cadence)
            .expect("mixed scores");

        // Regression lock for the scores. The MAD scale is independently
        // pinned to SciPy's median_abs_deviation in mad_spread_scipy.
        assert_eq!(solar_scores[0].1.to_bits(), 1.0f64.to_bits());
        assert_eq!(solar_scores[1].1.to_bits(), 0x3fd7_0a3d_70a3_d70c);
        assert_eq!(sidereal_scores[0].1.to_bits(), 0x3fcf_db97_530e_ca84);
        assert_eq!(sidereal_scores[1].1.to_bits(), 1.0f64.to_bits());
        assert_eq!(mixed_scores[0].1.to_bits(), 0x3fe9_fdb9_7530_eca9);
        assert_eq!(mixed_scores[1].1.to_bits(), 0x3fd7_0a3d_70a3_d70c);
    }

    fn agnew_larson_table_record(sat: GnssSatelliteId, repeat_s: f64) -> BroadcastRecord {
        let sqrt_a = 5_153.795_477_5;
        let a = sqrt_a * sqrt_a;
        let n0 = (ConstellationConstants::GPS.gm_m3_s2 / (a * a * a)).sqrt();
        let delta_n = 4.0 * PI / repeat_s - n0;
        let toe_sow = 100_000.0;
        let toe = GnssWeekTow::new(crate::astro::time::TimeScale::Gpst, 2_295, toe_sow)
            .expect("valid toe");
        BroadcastRecord {
            satellite_id: sat,
            message: NavMessage::GpsLnav,
            issue_of_data: Some(BroadcastIssue {
                issue: 0,
                message: NavMessage::GpsLnav,
            }),
            week: toe.week,
            toe,
            toc: toe,
            elements: KeplerianElements {
                sqrt_a,
                e: 0.01,
                m0: 0.0,
                delta_n,
                omega0: 1.0,
                i0: 0.94,
                omega: 0.25,
                omega_dot: -8.0e-9,
                idot: 0.0,
                cuc: 0.0,
                cus: 0.0,
                crc: 100.0,
                crs: -50.0,
                cic: 0.0,
                cis: 0.0,
                toe_sow,
            },
            clock: ClockPolynomial {
                af0: 0.0,
                af1: 0.0,
                af2: 0.0,
                toc_sow: toe_sow,
            },
            group_delays: BroadcastGroupDelays::default(),
            cnav: None,
            sv_health: 0.0,
            sv_accuracy_m: Some(0.0),
            fit_interval_s: Some(4.0 * SECONDS_PER_HOUR),
            stated: crate::rinex_nav::StatedNavFields::default(),
        }
    }

    fn variance(values: &[f64]) -> f64 {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        values
            .iter()
            .map(|value| {
                let residual = value - mean;
                residual * residual
            })
            .sum::<f64>()
            / values.len() as f64
    }

    fn patterned_period_series(
        samples: usize,
        period: Duration,
        cadence: Duration,
        amplitude: f64,
    ) -> Vec<f64> {
        let pattern = [1.0, -0.5, 0.25, -1.0, 0.75];
        let period_s = period.as_seconds();
        let cadence_s = cadence.as_seconds();
        let bins = phase_bin_count(period_s, cadence_s).expect("phase bins");
        (0..samples)
            .map(|sample_index| {
                let bin = phase_bin(sample_index, period_s, cadence_s, bins);
                amplitude * pattern[bin % pattern.len()]
            })
            .collect()
    }
}
