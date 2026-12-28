//! Clock jumps from SP3 clock-event flags and from a clock series.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::astro::math::robust::median;
use crate::estimation::mad_spread;
use crate::id::GnssSatelliteId;
use crate::sp3::{Sp3, DEFAULT_GAP_THRESHOLD_FACTOR};

/// Gaussian consistency factor matching [`mad_spread`] and SciPy's
/// `median_abs_deviation(scale='normal')`, `Phi^{-1}(3/4)`.
const MAD_NORMAL_QUARTILE: f64 = 0.674_489_750_196_081_7;

use super::orbit::positive;
use super::series;
use super::{
    EventEvidence, SatelliteEvent, SatelliteEventError, SatelliteEventKind, SatelliteEventReport,
    SatelliteSelection, SatelliteTimeline, UntestedInterval, UntestedReason,
};

/// Multiple of the robust standard deviation a rate must depart from the
/// median by. NIST SP 1065 section 10.11 recognizes outliers in frequency
/// data by their departure from the median in units of the median absolute
/// deviation, and five is the customary multiple.
const DEFAULT_THRESHOLD_SIGMAS: f64 = 5.0;

/// Smallest phase step reported, seconds: one unit of the last digit of an SP3
/// clock field, which is written in microseconds with six decimals.
const DEFAULT_MIN_STEP_S: f64 = 1.0e-12;

/// Fewest first differences for a noise estimate. A median absolute deviation
/// of fewer than ten values moves by a large fraction of itself when one of
/// them changes.
const DEFAULT_MIN_DIFFERENCES: usize = 10;

/// One sample of a satellite clock series.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ClockSample {
    /// Epoch, seconds since J2000.
    pub epoch_j2000_s: f64,
    /// Clock offset, seconds.
    pub clock_s: f64,
}

impl ClockSample {
    /// A sample from its epoch, seconds since J2000, and its clock offset,
    /// seconds.
    ///
    /// Any two numbers are accepted here; [`clock_series_jumps`] refuses a
    /// series that holds a sample with a value that is not finite.
    pub fn new(epoch_j2000_s: f64, clock_s: f64) -> Self {
        Self {
            epoch_j2000_s,
            clock_s,
        }
    }
}

/// Options of [`clock_series_jumps`] and [`sp3_clock_events`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ClockJumpOptions {
    /// Satellites examined by [`sp3_clock_events`]. Default all.
    pub satellites: SatelliteSelection,
    /// Multiple of the series' robust standard deviation a rate must depart
    /// from the median rate by. Default 5, the customary multiple for the
    /// outlier criterion of NIST SP 1065 section 10.11.
    ///
    /// Clock differences have heavier tails than a normal distribution, so
    /// the criterion also reports the largest ordinary differences of a quiet
    /// clock. In the 15-minute IGS final clocks of 2024-01-04 to 2024-01-06,
    /// G03 and G04 each have one difference at 5.1 standard deviations (0.39 ns
    /// and 0.17 ns) and G05 has none, which the module tests pin. Raise this,
    /// or [`Self::min_step_s`], for a fit that such a step does not disturb.
    pub threshold_sigmas: f64,
    /// Smallest phase step reported, seconds. Default 1e-12 s, one unit of the
    /// last digit of an SP3 clock field: a departure below it is the product's
    /// own resolution, whatever the noise estimate says. It also keeps a
    /// series with no noise at all from reporting its arithmetic residue.
    pub min_step_s: f64,
    /// Fewest first differences for the test to run. Default 10. A shorter
    /// series is listed in [`SatelliteTimeline::untested`].
    pub min_differences: usize,
    /// A pair of samples farther apart than this multiple of the series'
    /// smallest spacing is not tested. Default 1.5, the factor the SP3
    /// interpolator splits an arc at. The noise estimate describes one
    /// sampling interval; clock noise over a longer one is not that noise
    /// scaled.
    pub gap_factor: f64,
}

impl Default for ClockJumpOptions {
    fn default() -> Self {
        Self {
            satellites: SatelliteSelection::All,
            threshold_sigmas: DEFAULT_THRESHOLD_SIGMAS,
            min_step_s: DEFAULT_MIN_STEP_S,
            min_differences: DEFAULT_MIN_DIFFERENCES,
            gap_factor: DEFAULT_GAP_THRESHOLD_FACTOR,
        }
    }
}

impl ClockJumpOptions {
    fn validate(&self) -> Result<(), SatelliteEventError> {
        positive("threshold_sigmas", self.threshold_sigmas)?;
        positive("gap_factor", self.gap_factor)?;
        if !(self.min_step_s.is_finite() && self.min_step_s >= 0.0) {
            return Err(SatelliteEventError::InvalidOption {
                field: "min_step_s",
                reason: "not a finite number at least zero",
            });
        }
        if self.min_differences < 2 {
            return Err(SatelliteEventError::InvalidOption {
                field: "min_differences",
                reason: "fewer than two",
            });
        }
        Ok(())
    }
}

/// Phase jumps in one satellite's clock series.
///
/// The test works on first differences. Each pair of consecutive samples gives
/// a rate, the clock difference over the interval. The median of the rates is
/// the clock's drift and their median absolute deviation, scaled to a normal
/// standard deviation, is the series' own noise (SciPy
/// `median_abs_deviation(scale='normal')`). A pair whose rate departs from the
/// median by more than [`ClockJumpOptions::threshold_sigmas`] standard
/// deviations is a jump between its two samples, of size the departure times
/// the interval. This is the outlier criterion of NIST SP 1065 section 10.11
/// applied to the rates: a phase jump is one outlying rate.
///
/// `samples` may be in any order. An empty series, two samples at one epoch,
/// or a value that is not finite, are refused. Pairs across a gap are not tested and are listed
/// in [`SatelliteTimeline::untested`], as is the whole span when too few pairs
/// remain. A clock frequency step leaves the phase continuous and is not
/// reported.
///
/// The series is that of `satellite`, so [`ClockJumpOptions::satellites`] other
/// than [`SatelliteSelection::All`] is refused with
/// [`SatelliteEventError::InvalidOption`].
pub fn clock_series_jumps(
    satellite: GnssSatelliteId,
    samples: &[ClockSample],
    options: &ClockJumpOptions,
) -> Result<SatelliteTimeline, SatelliteEventError> {
    options
        .satellites
        .refuse_beside("not read for the series of one satellite")?;
    options.validate()?;
    for (index, sample) in samples.iter().enumerate() {
        if !sample.epoch_j2000_s.is_finite() || !sample.clock_s.is_finite() {
            return Err(SatelliteEventError::InvalidSample {
                index,
                reason: "epoch or clock is not finite",
            });
        }
    }
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by(|&a, &b| {
        samples[a]
            .epoch_j2000_s
            .total_cmp(&samples[b].epoch_j2000_s)
            .then(a.cmp(&b))
    });
    for pair in order.windows(2) {
        if samples[pair[0]].epoch_j2000_s == samples[pair[1]].epoch_j2000_s {
            return Err(SatelliteEventError::InvalidSample {
                index: pair[1],
                reason: "repeats the epoch of another sample",
            });
        }
    }
    let sorted: Vec<ClockSample> = order.iter().map(|&index| samples[index]).collect();
    let (Some(first), Some(last)) = (sorted.first(), sorted.last()) else {
        return Err(SatelliteEventError::EmptySeries);
    };
    let (events, untested) = series_jumps(satellite, &sorted, options)?;
    Ok(SatelliteTimeline::new(
        satellite,
        first.epoch_j2000_s,
        last.epoch_j2000_s,
        events,
        untested,
    ))
}

/// Finite binary floating-point value with an extended exponent (`mantissa * 2^exp`),
/// used when unscaled first-difference arithmetic overflows `f64`.
#[derive(Debug, Clone, Copy)]
struct ScaledF64 {
    /// `0.0` for zero; otherwise normalized to `(-1.0, -0.5] U [0.5, 1.0)`.
    mantissa: f64,
    /// Power-of-two exponent (`0` when `mantissa == 0.0`).
    exp: i32,
}

impl ScaledF64 {
    const ZERO: Self = Self {
        mantissa: 0.0,
        exp: 0,
    };

    fn from_f64(value: f64) -> Self {
        if value == 0.0 {
            Self::ZERO
        } else {
            let (mantissa, exp) = libm::frexp(value);
            Self { mantissa, exp }
        }
    }

    /// Exact difference `b - a` of two finite `f64` values, without overflow.
    fn from_diff(b: f64, a: f64) -> Self {
        let diff = b - a;
        if diff.is_finite() {
            Self::from_f64(diff)
        } else {
            let (mantissa, exp) = libm::frexp(b * 0.5 - a * 0.5);
            Self {
                mantissa,
                exp: exp + 1,
            }
        }
    }

    fn abs(self) -> Self {
        Self {
            mantissa: self.mantissa.abs(),
            exp: self.exp,
        }
    }

    fn neg(self) -> Self {
        if self.mantissa == 0.0 {
            self
        } else {
            Self {
                mantissa: -self.mantissa,
                exp: self.exp,
            }
        }
    }

    fn sign_class(self) -> i8 {
        if self.mantissa < 0.0 {
            -1
        } else if self.mantissa > 0.0 {
            1
        } else {
            0
        }
    }

    fn cmp_val(&self, other: &Self) -> Ordering {
        let s = self.sign_class();
        let o = other.sign_class();
        if s != o {
            return s.cmp(&o);
        }
        match s {
            0 => Ordering::Equal,
            1 => self
                .exp
                .cmp(&other.exp)
                .then_with(|| self.mantissa.total_cmp(&other.mantissa)),
            _ => other
                .exp
                .cmp(&self.exp)
                .then_with(|| self.mantissa.total_cmp(&other.mantissa)),
        }
    }

    fn mul(self, rhs: Self) -> Self {
        if self.mantissa == 0.0 || rhs.mantissa == 0.0 {
            return Self::ZERO;
        }
        let (mantissa, adj) = libm::frexp(self.mantissa * rhs.mantissa);
        Self {
            mantissa,
            exp: self.exp + rhs.exp + adj,
        }
    }

    fn div(self, rhs: Self) -> Self {
        if self.mantissa == 0.0 {
            return Self::ZERO;
        }
        let (mantissa, adj) = libm::frexp(self.mantissa / rhs.mantissa);
        Self {
            mantissa,
            exp: self.exp - rhs.exp + adj,
        }
    }

    fn add(self, rhs: Self) -> Self {
        if self.mantissa == 0.0 {
            return rhs;
        }
        if rhs.mantissa == 0.0 {
            return self;
        }
        let shift = self.exp.max(rhs.exp);
        let d_self = self.exp - shift;
        let d_rhs = rhs.exp - shift;
        let a = if d_self < -1075 {
            0.0
        } else {
            libm::ldexp(self.mantissa, d_self)
        };
        let b = if d_rhs < -1075 {
            0.0
        } else {
            libm::ldexp(rhs.mantissa, d_rhs)
        };
        let sum = a + b;
        if sum == 0.0 {
            Self::ZERO
        } else {
            let (mantissa, adj) = libm::frexp(sum);
            Self {
                mantissa,
                exp: shift + adj,
            }
        }
    }

    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    fn avg(a: Self, b: Self) -> Self {
        let sum = a.add(b);
        if sum.mantissa == 0.0 {
            Self::ZERO
        } else {
            Self {
                mantissa: sum.mantissa,
                exp: sum.exp - 1,
            }
        }
    }

    fn to_f64(self) -> Option<f64> {
        if self.mantissa == 0.0 || self.exp <= -1075 {
            return Some(0.0);
        }
        if self.exp > 1024 {
            return None;
        }
        let value = libm::ldexp(self.mantissa, self.exp);
        value.is_finite().then_some(value)
    }
}

fn scaled_median(mut values: Vec<ScaledF64>) -> ScaledF64 {
    values.sort_by(ScaledF64::cmp_val);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        ScaledF64::avg(values[n / 2 - 1], values[n / 2])
    }
}

/// One non-gap consecutive sample pair.
struct ClockPair {
    later: usize,
    earlier_clock_s: f64,
    later_clock_s: f64,
    interval_s: f64,
    interval_scaled: ScaledF64,
}

/// The jump test over an ascending series with distinct finite epochs.
fn series_jumps(
    satellite: GnssSatelliteId,
    sorted: &[ClockSample],
    options: &ClockJumpOptions,
) -> Result<(Vec<SatelliteEvent>, Vec<UntestedInterval>), SatelliteEventError> {
    let mut events = Vec::new();
    let mut untested = Vec::new();
    if sorted.len() < 2 {
        return Ok((events, untested));
    }
    let first = sorted[0];
    let last = sorted[sorted.len() - 1];

    // Smallest positive spacing across consecutive samples (overflow-safe).
    let mut nominal_scaled: Option<ScaledF64> = None;
    for pair in sorted.windows(2) {
        let dt_scaled = ScaledF64::from_diff(pair[1].epoch_j2000_s, pair[0].epoch_j2000_s);
        if dt_scaled.sign_class() > 0 {
            nominal_scaled = Some(match nominal_scaled {
                Some(held) if dt_scaled.cmp_val(&held) == Ordering::Less => dt_scaled,
                Some(held) => held,
                None => dt_scaled,
            });
        }
    }
    let Some(nominal_scaled) = nominal_scaled else {
        return Ok((events, untested));
    };
    let nominal_s = nominal_scaled.to_f64();
    let gap_threshold_f64 = nominal_s
        .map(|nominal| options.gap_factor * nominal)
        .filter(|threshold| threshold.is_finite());
    let gap_threshold_scaled = ScaledF64::from_f64(options.gap_factor).mul(nominal_scaled);

    let mut pairs: Vec<ClockPair> = Vec::new();
    for (index, pair) in sorted.windows(2).enumerate() {
        let interval_s = pair[1].epoch_j2000_s - pair[0].epoch_j2000_s;
        let interval_scaled = ScaledF64::from_diff(pair[1].epoch_j2000_s, pair[0].epoch_j2000_s);
        let is_gap = match (interval_s.is_finite(), gap_threshold_f64) {
            (true, Some(threshold)) => interval_s > threshold,
            _ => interval_scaled.cmp_val(&gap_threshold_scaled) == Ordering::Greater,
        };
        if is_gap {
            untested.push(UntestedInterval {
                start_j2000_s: pair[0].epoch_j2000_s,
                end_j2000_s: pair[1].epoch_j2000_s,
                reason: UntestedReason::ClockGap,
            });
        } else {
            pairs.push(ClockPair {
                later: index + 1,
                earlier_clock_s: pair[0].clock_s,
                later_clock_s: pair[1].clock_s,
                interval_s,
                interval_scaled,
            });
        }
    }
    if pairs.len() < options.min_differences {
        untested.push(UntestedInterval {
            start_j2000_s: first.epoch_j2000_s,
            end_j2000_s: last.epoch_j2000_s,
            reason: UntestedReason::TooFewSamples,
        });
        return Ok((events, untested));
    }

    // Fast path: exact SciPy `mad_spread` and unscaled arithmetic when all
    // intermediate rates, statistics and departures stay finite.
    let unscaled_rates: Option<Vec<f64>> = pairs
        .iter()
        .map(|pair| {
            if !pair.interval_s.is_finite() {
                return None;
            }
            let rate = (pair.later_clock_s - pair.earlier_clock_s) / pair.interval_s;
            rate.is_finite().then_some(rate)
        })
        .collect();
    if let Some(values) = unscaled_rates {
        if let (Ok(median_rate), Ok(sigma_rate)) = (median(&values), mad_spread(&values, 0.0)) {
            if median_rate.is_finite()
                && sigma_rate.is_finite()
                && values.iter().all(|&rate| (rate - median_rate).is_finite())
            {
                let threshold_rate = options.threshold_sigmas * sigma_rate;
                for (pair, rate) in pairs.iter().zip(values) {
                    let departure = rate - median_rate;
                    if departure.abs() > threshold_rate {
                        let step_s = departure * pair.interval_s;
                        if !step_s.is_finite() {
                            return Err(SatelliteEventError::NumericOverflow {
                                satellite,
                                quantity: "clock_step_s",
                            });
                        }
                        if step_s.abs() >= options.min_step_s {
                            let noise_s = sigma_rate * pair.interval_s;
                            if !noise_s.is_finite() {
                                return Err(SatelliteEventError::NumericOverflow {
                                    satellite,
                                    quantity: "clock_noise_s",
                                });
                            }
                            events.push(SatelliteEvent::new(
                                satellite,
                                SatelliteEventKind::ClockJump,
                                sorted[pair.later - 1].epoch_j2000_s,
                                Some(sorted[pair.later].epoch_j2000_s),
                                vec![EventEvidence::ClockSeriesStep {
                                    step_s,
                                    noise_s,
                                    threshold_sigmas: options.threshold_sigmas,
                                }],
                            ));
                        }
                    }
                }
                return Ok((events, untested));
            }
        }
    }

    // Overflow-safe scaled fallback when an intermediate rate, spread or
    // departure exceeded `f64::MAX`.
    let scaled_rates: Vec<ScaledF64> = pairs
        .iter()
        .map(|pair| {
            ScaledF64::from_diff(pair.later_clock_s, pair.earlier_clock_s).div(pair.interval_scaled)
        })
        .collect();
    let median_rate = scaled_median(scaled_rates.clone());
    let deviations: Vec<ScaledF64> = scaled_rates
        .iter()
        .map(|rate| rate.sub(median_rate).abs())
        .collect();
    let mad = scaled_median(deviations);
    let sigma_rate = mad.div(ScaledF64::from_f64(MAD_NORMAL_QUARTILE));
    let threshold_rate = ScaledF64::from_f64(options.threshold_sigmas).mul(sigma_rate);
    let min_step = ScaledF64::from_f64(options.min_step_s);

    for (pair, rate) in pairs.iter().zip(scaled_rates) {
        let departure = rate.sub(median_rate);
        if departure.abs().cmp_val(&threshold_rate) == Ordering::Greater {
            let step = departure.mul(pair.interval_scaled);
            if step.abs().cmp_val(&min_step) != Ordering::Less {
                let step_s = step.to_f64().ok_or(SatelliteEventError::NumericOverflow {
                    satellite,
                    quantity: "clock_step_s",
                })?;
                let noise_s = sigma_rate.mul(pair.interval_scaled).to_f64().ok_or(
                    SatelliteEventError::NumericOverflow {
                        satellite,
                        quantity: "clock_noise_s",
                    },
                )?;
                events.push(SatelliteEvent::new(
                    satellite,
                    SatelliteEventKind::ClockJump,
                    sorted[pair.later - 1].epoch_j2000_s,
                    Some(sorted[pair.later].epoch_j2000_s),
                    vec![EventEvidence::ClockSeriesStep {
                        step_s,
                        noise_s,
                        threshold_sigmas: options.threshold_sigmas,
                    }],
                ));
            }
        }
    }
    Ok((events, untested))
}

/// Clock jumps of the selected satellites over a series of SP3 products.
///
/// `products` is the series in any order; it is ranked by first epoch. Two
/// tests run for each satellite:
///
/// 1. **Flags.** A run of records with the clock-event flag `E` is one event,
///    after the epoch before the run and at or before its last flagged epoch:
///    the SP3 format places the discontinuity between the previous epoch and
///    the flagged one, or at the flagged one.
/// 2. **Series.** The satellite's clock series, one record per epoch (an
///    observed clock before a predicted one, then the later product), is
///    tested by [`clock_series_jumps`]. Records with the bad-clock value carry
///    no clock and leave a gap.
///
/// Product clocks are relative to the product's reference time scale, which
/// analysis centers realign from one product to the next. A step every
/// satellite shows at one product boundary is that realignment, and it is
/// reported for each of them: a clock fit across it is affected all the same.
pub fn sp3_clock_events(
    products: &[&Sp3],
    options: &ClockJumpOptions,
) -> Result<SatelliteEventReport, SatelliteEventError> {
    options.validate()?;
    let series = series::collect(products, &options.satellites)?;
    let mut satellites = BTreeMap::new();
    for (&satellite, records) in &series.satellites {
        let Some((first_s, last_s)) = series::epoch_bounds(records, |record| {
            record.clock_s.is_some() || record.flags.clock_event
        }) else {
            continue;
        };
        let mut events = Vec::new();
        for (before_s, last_flagged_s, count) in
            series::flag_runs(&series, records, |flags| flags.clock_event)
        {
            events.push(SatelliteEvent::new(
                satellite,
                SatelliteEventKind::ClockJump,
                before_s,
                Some(last_flagged_s),
                vec![EventEvidence::Sp3ClockEventFlag { records: count }],
            ));
        }
        let clocks: Vec<ClockSample> = series::preferred_clocks(records)
            .iter()
            .filter_map(|record| {
                record
                    .clock_s
                    .map(|clock_s| ClockSample::new(record.epoch_s, clock_s))
            })
            .collect();
        let (jumps, mut untested) = series_jumps(satellite, &clocks, options)?;
        match (clocks.first(), clocks.last()) {
            (Some(c_first), Some(c_last)) => {
                if first_s < c_first.epoch_j2000_s {
                    untested.push(UntestedInterval {
                        start_j2000_s: first_s,
                        end_j2000_s: c_first.epoch_j2000_s,
                        reason: UntestedReason::ClockGap,
                    });
                }
                if c_last.epoch_j2000_s < last_s {
                    untested.push(UntestedInterval {
                        start_j2000_s: c_last.epoch_j2000_s,
                        end_j2000_s: last_s,
                        reason: UntestedReason::ClockGap,
                    });
                }
            }
            _ if first_s < last_s => {
                untested.push(UntestedInterval {
                    start_j2000_s: first_s,
                    end_j2000_s: last_s,
                    reason: UntestedReason::TooFewSamples,
                });
            }
            _ => {}
        }
        events.extend(jumps);
        satellites.insert(
            satellite,
            SatelliteTimeline::new(satellite, first_s, last_s, events, untested),
        );
    }
    Ok(SatelliteEventReport::new(series.time_scale, satellites))
}
