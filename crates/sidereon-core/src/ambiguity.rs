//! Shared ambiguity-resolution preparation primitives.
//!
//! RTK (`crate::rtk`) and PPP (`crate::precise_positioning`) both prepare
//! dual-frequency carrier-phase arcs for integer ambiguity resolution: they
//! apply the same cycle-slip policy, round the same Melbourne-Wubbena wide-lane
//! sample mean to an integer, derive the same narrow-lane wavelength/offset
//! algebra, and compare carrier frequencies with the same tolerance. Those
//! shared pieces live here so the two solvers cannot drift apart.
//!
//! The pieces that legitimately differ between the two stay in their own
//! modules: RTK is receiver-aware (base/rover), tags reacquired arcs with a
//! `~raN` suffix, and builds single-/double-difference ambiguity ids, whereas
//! PPP is satellite-only with `sat#N` segment ids. Those id schemes encode
//! different semantics and are not unified here.

use core::fmt;

use crate::combinations::{self, IonosphereFreeError};
use crate::constants::C_M_S;
use crate::tolerances::FREQUENCY_MATCH_EPS_HZ;

/// A carrier-phase ambiguity identifier.
///
/// Ambiguity ids label a continuous integer-ambiguity arc. Unlike a
/// [`GnssSatelliteId`](crate::id::GnssSatelliteId) they are not a fixed grammar:
/// RTK composes single-/double-difference ids that fold the base/rover arc ids
/// and reference satellite (`G01:base=...,rover=...`, `...|ref=...`), while PPP
/// uses `sat#N` segment ids. The type is therefore an opaque ordered string
/// wrapper; it exists so the solvers cannot confuse an ambiguity id with a raw
/// satellite token, and so the per-arc maps are keyed by an intent-revealing
/// type. The wrapped string is preserved byte-for-byte, so ordering, equality,
/// and the [`Display`](fmt::Display) rendering match the underlying token
/// exactly (the value the NIF boundary marshals).
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct AmbiguityId(String);

impl AmbiguityId {
    /// Wrap an already-formatted ambiguity-id token.
    pub(crate) fn new(token: impl Into<String>) -> Self {
        Self(token.into())
    }

    /// Borrow the underlying token, e.g. for comparison against a satellite id.
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    /// Consume the wrapper, yielding the token for the NIF I/O boundary.
    pub(crate) fn into_string(self) -> String {
        self.0
    }

    /// Replace the token in place, reusing the existing heap buffer. The hot
    /// double-difference row builders reuse a pooled [`AmbiguityId`] per scratch
    /// row, so the per-solve allocation budget depends on this not reallocating.
    pub(crate) fn assign(&mut self, token: &str) {
        self.0.clear();
        self.0.push_str(token);
    }

    /// Empty the token in place, reusing the heap buffer, before composing a
    /// multi-part id with [`push_str`](Self::push_str).
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }

    /// Append a fragment to the token in place (after [`clear`](Self::clear)),
    /// so a composed double-difference id is built without a fresh allocation.
    pub(crate) fn push_str(&mut self, fragment: &str) {
        self.0.push_str(fragment);
    }
}

impl fmt::Display for AmbiguityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Policy applied when a cycle slip is detected while preparing an ambiguity arc.
///
/// The default is [`Self::SplitArc`]: a slip changes the ambiguity, and the observations
/// on both sides of it stay good.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CycleSlipPolicy {
    /// Fail the whole solve when any slip is detected.
    Error,
    /// Drop the affected satellite from the solve.
    DropSatellite,
    /// Split the arc into a fresh ambiguity at the slip. The default.
    #[default]
    SplitArc,
}

/// Narrow-lane wavelength/offset parameters for a fixed wide-lane integer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct NarrowLaneParams {
    pub(crate) wavelength_m: f64,
    pub(crate) offset_m: f64,
    pub(crate) f1_hz: f64,
    pub(crate) f2_hz: f64,
}

/// Narrow-lane wavelength and offset for a fixed wide-lane integer.
pub(crate) fn narrow_lane_params(
    f1_hz: f64,
    f2_hz: f64,
    wide_lane_cycles: f64,
) -> Result<NarrowLaneParams, IonosphereFreeError> {
    let scalar_offset = combinations::validate_distinct_frequencies(f1_hz, f2_hz)
        .ok()
        .and_then(|(f1, f2)| {
            // The scalar offset uses unscaled frequency squares.
            let square1 = f1 * f1;
            let difference = square1 - f2 * f2;
            if !difference.is_finite() || difference == 0.0 {
                return None;
            }
            let beta = square1 / difference - 1.0;
            let lambda2 = C_M_S / f2;
            let offset = beta * lambda2 * wide_lane_cycles;
            (offset.is_finite() && (beta != 0.0 || wide_lane_cycles == 0.0)).then_some(offset)
        });
    let offset_m = if let Some(offset) = scalar_offset {
        offset
    } else {
        use num_rational::BigRational;
        use num_traits::ToPrimitive;

        // Keep the second frequency through cancellation when gamma loses beta,
        // or when either squared frequency or the second wavelength overflows.
        let (f1_hz, f2_hz) = combinations::validate_distinct_frequencies(f1_hz, f2_hz)?;
        let exact = |x| BigRational::from_float(x).ok_or(IonosphereFreeError::InvalidObservation);
        let f1 = exact(f1_hz)?;
        let f2 = exact(f2_hz)?;
        (exact(C_M_S)? * &f2 * exact(wide_lane_cycles)? / (&f1 * &f1 - &f2 * &f2))
            .to_f64()
            .filter(|x| x.is_finite())
            .ok_or(IonosphereFreeError::InvalidObservation)?
    };
    Ok(NarrowLaneParams {
        wavelength_m: C_M_S / (f1_hz + f2_hz),
        offset_m,
        f1_hz,
        f2_hz,
    })
}

/// Why a wide-lane cycle-sample mean could not be fixed to an integer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum WideLaneEstimateError {
    /// Fewer usable cycle samples than the configured minimum.
    TooFewEpochs { count: usize, minimum: usize },
    /// The sample mean did not round within tolerance of an integer.
    NotInteger { mean_cycles: f64, fixed_cycles: i64 },
}

/// Mean-to-integer wide-lane ambiguity estimation shared by RTK and PPP. The
/// running sum is a left fold from `0.0` to match both callers' captured bits.
pub(crate) fn estimate_wide_lane_integer(
    cycles: &[f64],
    min_epochs: usize,
    tolerance_cycles: f64,
) -> Result<i64, WideLaneEstimateError> {
    if cycles.len() < min_epochs {
        return Err(WideLaneEstimateError::TooFewEpochs {
            count: cycles.len(),
            minimum: min_epochs,
        });
    }

    let mut sum = 0.0;
    for &cycle in cycles {
        sum += cycle;
    }
    let mean = sum / cycles.len() as f64;
    // Binary64 cannot distinguish i64::MAX from 2^63, or i64::MIN from
    // values immediately below it.
    let limit = -(i64::MIN as f64);
    if !mean.is_finite() || mean.abs() >= limit {
        return estimate_exact_wide_lane_integer(cycles, mean, tolerance_cycles);
    }
    let fixed = mean.round() as i64;

    if (mean - fixed as f64).abs() <= tolerance_cycles {
        Ok(fixed)
    } else {
        Err(WideLaneEstimateError::NotInteger {
            mean_cycles: mean,
            fixed_cycles: fixed,
        })
    }
}

fn estimate_exact_wide_lane_integer(
    cycles: &[f64],
    approximate_mean: f64,
    tolerance_cycles: f64,
) -> Result<i64, WideLaneEstimateError> {
    use num_rational::BigRational;
    use num_traits::{Signed, ToPrimitive};

    let rejected = |mean_cycles: f64| WideLaneEstimateError::NotInteger {
        mean_cycles,
        fixed_cycles: if mean_cycles.is_sign_negative() {
            i64::MIN
        } else {
            i64::MAX
        },
    };
    let total: Option<BigRational> = cycles.iter().copied().map(BigRational::from_float).sum();
    let mean = total.ok_or_else(|| rejected(approximate_mean))?
        / BigRational::from_integer(cycles.len().into());
    let diagnostic_mean = || mean.to_f64().unwrap_or(approximate_mean);
    let fixed = mean
        .round()
        .to_integer()
        .to_i64()
        .ok_or_else(|| rejected(diagnostic_mean()))?;
    let distance = (&mean - BigRational::from_integer(fixed.into())).abs();
    if BigRational::from_float(tolerance_cycles).is_some_and(|gate| distance <= gate) {
        Ok(fixed)
    } else {
        Err(WideLaneEstimateError::NotInteger {
            mean_cycles: diagnostic_mean(),
            fixed_cycles: fixed,
        })
    }
}

/// Whether two carrier frequencies agree within the GNSS frequency-match tolerance.
pub(crate) fn frequencies_match(a: f64, b: f64) -> bool {
    (a - b).abs() <= FREQUENCY_MATCH_EPS_HZ
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_lane_offset_regression_bits() {
        let f1 = f64::from_bits(0x41d779c018000000);
        let f2 = f64::from_bits(0x41d24aec20000000);
        let params = narrow_lane_params(f1, f2, 3.0).unwrap();
        assert_eq!(params.wavelength_m.to_bits(), 0x3fbb614bed5136b9);
        assert_eq!(params.offset_m.to_bits(), 0x3ff21e814dfd4618);
    }

    #[test]
    fn wide_lane_mean_retains_small_terms_after_overflow() {
        #[allow(clippy::disallowed_methods)] // literal exponent
        let k = 2.0_f64.powi(1023);
        for sign in [-1.0, 1.0] {
            let mut samples = [k, k, sign * 6.25, -k, -k];
            // The exact mean is ±1.25, on the inclusive gate.
            assert_eq!(
                estimate_wide_lane_integer(&samples, 5, 0.25),
                Ok(sign as i64)
            );
            samples[2] = sign * 6.5;
            assert!(matches!(
                estimate_wide_lane_integer(&samples, 5, 0.25),
                Err(WideLaneEstimateError::NotInteger { mean_cycles, .. })
                    if mean_cycles.to_bits() == (sign * 1.3).to_bits()
            ));
        }
    }

    #[test]
    fn wide_lane_integer_limits_are_checked_before_conversion() {
        let limit = -(i64::MIN as f64);
        for mean in [limit, limit.next_up(), (-limit).next_down()] {
            assert!(estimate_wide_lane_integer(&[mean, mean], 2, 0.25).is_err());
        }
        assert_eq!(estimate_wide_lane_integer(&[-limit], 1, 0.25), Ok(i64::MIN));
        assert_eq!(
            estimate_wide_lane_integer(&[limit.next_down()], 1, 0.25),
            Ok(i64::MAX - 1023)
        );
    }

    #[test]
    fn wide_lane_estimate_uses_the_configured_gate() {
        assert_eq!(
            estimate_wide_lane_integer(&[2.95, 3.02, 3.0], 2, 0.25),
            Ok(3)
        );
        assert_eq!(
            estimate_wide_lane_integer(&[3.0], 2, 0.25),
            Err(WideLaneEstimateError::TooFewEpochs {
                count: 1,
                minimum: 2,
            })
        );
        assert!(matches!(
            estimate_wide_lane_integer(&[3.4, 3.5, 3.6], 2, 0.05),
            Err(WideLaneEstimateError::NotInteger { .. })
        ));
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn narrow_lane_offsets_agree_with_high_precision() {
        use crate::measurement_oracle::{assert_offset, fixture, numbers};
        let fixture = fixture();
        for row in fixture["mpmath"]["offsets"].as_array().unwrap() {
            let [f1, f2] = numbers(&row["frequencies"]);
            let integer = row["integer"].as_i64().unwrap();
            let actual = narrow_lane_params(f1, f2, integer as f64).unwrap().offset_m;
            assert_offset(&fixture, &row["frequencies"], integer, actual);
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn wide_lane_gate_includes_the_boundary_and_preserves_signed_ties() {
        use crate::measurement_oracle::{fixture, number, numbers};
        let fixture = fixture();
        for (row, (tolerance, expected)) in fixture["mpmath"]["mean_cases"]
            .as_array()
            .unwrap()
            .iter()
            .zip([(0.25_f64, 3), (0.25, -3), (0.5, 4), (0.5, -4)])
        {
            let samples: [f64; 2] = numbers(&row[0]);
            let mean = number(&row[1]);
            assert_eq!(
                estimate_wide_lane_integer(&samples, 2, tolerance),
                Ok(expected)
            );
            assert_eq!(
                estimate_wide_lane_integer(&samples, 2, f64::from_bits(tolerance.to_bits() + 1)),
                Ok(expected)
            );
            let error =
                estimate_wide_lane_integer(&samples, 2, f64::from_bits(tolerance.to_bits() - 1))
                    .unwrap_err();
            let WideLaneEstimateError::NotInteger {
                mean_cycles,
                fixed_cycles,
            } = error
            else {
                panic!("expected gate refusal");
            };
            assert_eq!(mean_cycles.to_bits(), mean.to_bits());
            assert_eq!(fixed_cycles, expected);
            assert_eq!(
                estimate_wide_lane_integer(&samples, 3, tolerance),
                Err(WideLaneEstimateError::TooFewEpochs {
                    count: 2,
                    minimum: 3
                })
            );
        }
    }

    #[test]
    fn ambiguity_id_preserves_token_bytes() {
        let id = AmbiguityId::new("G01:base=G01~ra1,rover=G01");
        // Display and as_str render the wrapped token verbatim.
        assert_eq!(id.as_str(), "G01:base=G01~ra1,rover=G01");
        assert_eq!(id.to_string(), "G01:base=G01~ra1,rover=G01");
        // into_string yields the exact bytes the NIF boundary marshals.
        assert_eq!(id.clone().into_string(), "G01:base=G01~ra1,rover=G01");
        // Ordering and equality follow the underlying string byte order.
        assert!(AmbiguityId::new("G01") < AmbiguityId::new("G02"));
        assert_eq!(AmbiguityId::new("E12"), AmbiguityId::new("E12"));
    }

    #[test]
    fn ambiguity_id_in_place_assign_matches_owned_construction() {
        // The hot row builders reuse one id per scratch row: assign and the
        // clear/push_str compose must produce the exact same token bytes as a
        // freshly-allocated id.
        let mut reused = AmbiguityId::default();
        reused.assign("G07");
        assert_eq!(reused, AmbiguityId::new("G07"));

        // Reassigning a longer token then a shorter one tracks the content
        // exactly (the retained buffer capacity does not leak into the value).
        reused.assign("G07:base=G07~ra1,rover=G07");
        assert_eq!(reused.as_str(), "G07:base=G07~ra1,rover=G07");
        reused.assign("E05");
        assert_eq!(reused.as_str(), "E05");

        let mut composed = AmbiguityId::default();
        composed.clear();
        composed.push_str("G07");
        composed.push_str("|ref=");
        composed.push_str("G04");
        assert_eq!(composed, AmbiguityId::new("G07|ref=G04"));
    }

    #[test]
    fn frequency_match_uses_named_tolerance() {
        assert!(frequencies_match(1.0e9, 1.0e9 + 5.0e-7));
        assert!(!frequencies_match(1.0e9, 1.0e9 + 1.0e-3));
    }
}
