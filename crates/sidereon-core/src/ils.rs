//! Integer least squares - ambiguity-resolution kernels for precise / RTK
//! positioning.
//!
//! The bounded kernel preserves the historical public score/order contract:
//! Gaussian elimination with partial pivoting (max-abs pivot, first-index tie
//! break, `<= PIVOT_EPSILON` singular guard), `Δᵀ Q⁻¹ Δ` summation order (i-outer,
//! j-inner, left-associated products), lattice enumeration, and `{score, cycles}`
//! candidate ordering. The LAMBDA kernel uses RTKLIB's decorrelated residuals
//! for candidate ordering and the ambiguity ratio test.

use num_bigint::{BigInt, BigUint, Sign};
use num_traits::ToPrimitive;

use crate::astro::math::linear::{invert_matrix_first_tie, invert_matrix_first_tie_with_min_pivot};

use crate::sample_grid::{check_stated_size, reserved, GridError};
use crate::tolerances::LAMBDA_REDUCTION_EPS;
use crate::validate::{self, FieldError};

const ILS_RATIO_THRESHOLD_FIELD: &str = "ils ratio_threshold";

/// Why an integer least-squares search could not produce a result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IlsError {
    /// The covariance matrix is singular (degenerate geometry).
    Singular,
    /// The lattice yielded no candidate (an empty search box).
    NoCandidates(usize),
    /// The lattice exceeded `candidate_limit`.
    TooManyCandidates {
        /// Number of lattice leaves evaluated when enumeration crossed the
        /// cap, or the computed count that was rejected during preflight.
        evaluated: usize,
        /// Candidate cap supplied to [`bounded_ils_search`].
        limit: usize,
    },
    /// `float_cycles` was empty, or `covariance` was not exactly `n x n` for
    /// `n = float_cycles.len()` (`rows` is the offending row count, or the length
    /// of the first row that was not `n` wide).
    InvalidDimensions {
        /// Number of values in the supplied `float_cycles` slice, which is the
        /// required covariance row and column count.
        n: usize,
        /// Supplied covariance row count, or the width of the first row that
        /// differs from `n`; this is zero for empty input.
        rows: usize,
    },
    /// A `float_cycles` or `covariance` entry was NaN or infinite.
    NonFinite,
    /// A public ILS option was malformed.
    InvalidInput {
        /// Identifies `"ils ratio_threshold"` or `"ils covariance"` for a
        /// validator or decorrelation-range failure, `"ils float_cycles"`
        /// for an integer-domain failure, or `"ils lambda iteration_limit"`.
        field: &'static str,
        /// Identifies `"negative"`, `"not finite"`, or `"not positive"` for a
        /// validator failure, `"outside integer decorrelation range"` for a
        /// decorrelation-range failure, `"outside integer search range"` for
        /// an integer-domain failure, or `"outside supported iteration range"`
        /// for an invalid iteration cap.
        reason: &'static str,
    },
    /// The MLAMBDA search did not converge within its iteration limit or
    /// could not produce two finite, representable candidates.
    SearchLimitExceeded,
}

impl core::fmt::Display for IlsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Singular => write!(f, "integer least-squares covariance is singular"),
            Self::NoCandidates(evaluated) => write!(
                f,
                "integer least-squares search found no candidates after {evaluated} evaluations"
            ),
            Self::TooManyCandidates { evaluated, limit } => write!(
                f,
                "integer least-squares search evaluated {evaluated} candidates, exceeding limit {limit}"
            ),
            Self::InvalidDimensions { n, rows } => write!(
                f,
                "integer least-squares input dimensions are invalid: {n} ambiguities, {rows} covariance rows"
            ),
            Self::NonFinite => write!(f, "integer least-squares inputs contain NaN or infinity"),
            Self::InvalidInput { field, reason } => {
                write!(f, "invalid integer least-squares input {field}: {reason}")
            }
            Self::SearchLimitExceeded => {
                write!(f, "integer least-squares search did not converge")
            }
        }
    }
}

impl std::error::Error for IlsError {}

/// Validate inputs before any indexing or arithmetic: `covariance` must be a
/// square `n x n` matrix matching the number of float ambiguities (`n >= 1`),
/// and every value must be finite. Without the shape check an undersized
/// covariance indexes out of bounds (panic) and an oversized one is silently
/// truncated to a wrong-dimension submatrix; without the finite check NaN/Inf
/// propagate into a garbage "fix".
fn validate_inputs(
    float_cycles: &[f64],
    covariance: &[Vec<f64>],
) -> core::result::Result<(), IlsError> {
    let n = float_cycles.len();
    if n == 0 {
        return Err(IlsError::InvalidDimensions { n, rows: 0 });
    }
    if covariance.len() != n {
        return Err(IlsError::InvalidDimensions {
            n,
            rows: covariance.len(),
        });
    }
    for row in covariance {
        if row.len() != n {
            return Err(IlsError::InvalidDimensions { n, rows: row.len() });
        }
    }
    if float_cycles.iter().any(|v| !v.is_finite())
        || covariance.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(IlsError::NonFinite);
    }
    Ok(())
}

fn validate_ratio_threshold(ratio_threshold: f64) -> core::result::Result<(), IlsError> {
    validate::ratio_threshold(ratio_threshold, ILS_RATIO_THRESHOLD_FIELD)
        .map(|_| ())
        .map_err(invalid_input)
}

fn validate_covariance_geometry(covariance: &[Vec<f64>]) -> core::result::Result<(), IlsError> {
    let rows: Vec<&[f64]> = covariance.iter().map(Vec::as_slice).collect();
    validate::validate_covariance_psd_rows(&rows, "ils covariance").map_err(invalid_input)
}

fn invalid_input(error: FieldError) -> IlsError {
    IlsError::InvalidInput {
        field: error.field(),
        reason: error.reason(),
    }
}

/// Outcome of an integer least-squares search.
#[derive(Debug, Clone, PartialEq)]
pub struct IlsResult {
    /// Best integer vector, parallel to the input `float_cycles`.
    pub fixed: Vec<i64>,
    /// Whether the ratio test passes at the requested threshold.
    pub fixed_status: bool,
    /// Runner-up / best score ratio. Saturates to `f64::MAX` when the best score
    /// is exactly zero with a positive runner-up, and to `±f64::MAX` when the
    /// quotient exceeds the binary64 range; `0.0` when there is no runner-up.
    pub ratio: f64,
    /// Best squared residual in the coordinates of the selected search.
    pub best_score: f64,
    /// Runner-up score, if a second lattice point exists.
    pub second_best_score: Option<f64>,
    /// Count of candidates considered. Its meaning depends on the search:
    /// [`bounded_ils_search`] reports the number of lattice points actually
    /// evaluated inside the box; the LAMBDA search ([`lambda_ils_search`]) does
    /// not enumerate a box, so it reports the number of candidate vectors produced
    /// (the requested `ncands`, typically 2), not a lattice-point count.
    pub candidates_evaluated: usize,
    /// Symmetrized covariance actually used.
    pub covariance: Vec<Vec<f64>>,
    /// Symmetrized inverse covariance.
    pub covariance_inverse: Vec<Vec<f64>>,
}

/// Default for the `candidate_limit` of [`bounded_ils_search`]. It bounds the
/// work and does not change a result: with a radius of 1 it admits 11
/// ambiguities, 3^11 = 177,147 lattice points.
pub const DEFAULT_CANDIDATE_LIMIT: usize = 200_000;

/// Bounded integer least squares over the lattice within `radius` integers of
/// each rounded float ambiguity.
///
/// Returns the best integer vector and its ratio-test verdict, or an error when
/// the covariance is singular or the lattice exceeds `candidate_limit`
/// ([`DEFAULT_CANDIDATE_LIMIT`] for a caller without one). A radius whose
/// candidates for the single ambiguities take more than 64 GiB (4 GiB on targets
/// with 32-bit addresses), or more than the memory has room for, is refused under
/// every `candidate_limit`.
///
/// `ratio_threshold` is at least 1, or 0 to accept the best vector without a ratio
/// test. A value between them is refused.
pub fn bounded_ils_search(
    float_cycles: &[f64],
    covariance: &[Vec<f64>],
    radius: i64,
    candidate_limit: usize,
    ratio_threshold: f64,
) -> core::result::Result<IlsResult, IlsError> {
    validate_inputs(float_cycles, covariance)?;
    validate_covariance_geometry(covariance)?;
    validate_ratio_threshold(ratio_threshold)?;
    let q = symmetrize(covariance);
    let q_inv = symmetrize(&invert_matrix_first_tie(&q).ok_or(IlsError::Singular)?);
    ensure_candidate_limit(float_cycles.len(), radius, candidate_limit)?;

    // Per-ambiguity candidate integers, ordered by |value - float| then value
    // candidate order does not affect the score and cycle ordering of the top two.
    let ranges: Vec<Vec<i64>> = float_cycles
        .iter()
        .map(|&f| bounded_integer_candidates(f, radius))
        .collect::<core::result::Result<_, _>>()?;

    let mut top: Vec<(f64, Vec<i64>)> = Vec::with_capacity(2);
    let mut evaluated: usize = 0;
    let mut current: Vec<i64> = Vec::with_capacity(float_cycles.len());

    let ctx = LatticeEnum {
        ranges: &ranges,
        float_cycles,
        q_inv: &q_inv,
        limit: candidate_limit,
    };
    enumerate(&ctx, 0, &mut current, &mut evaluated, &mut top)?;

    let (best_score, fixed) = match top.first() {
        Some((s, c)) => (*s, c.clone()),
        None => return Err(IlsError::NoCandidates(evaluated)),
    };
    let second_best_score = top.get(1).map(|(s, _)| *s);
    let ratio = integer_ratio(best_score, second_best_score);

    Ok(IlsResult {
        fixed,
        fixed_status: ratio_pass(ratio, ratio_threshold),
        ratio,
        best_score,
        second_best_score,
        candidates_evaluated: evaluated,
        covariance: q,
        covariance_inverse: q_inv,
    })
}

// --- lattice enumeration -------------------------------------------------

/// Immutable inputs shared across the recursive lattice walk: the per-ambiguity
/// candidate ranges, the float cycles and inverse covariance scoring the leaves,
/// and the candidate-count cap. Bundled so the recursion threads one context
/// instead of repeating four positional arguments at every call.
struct LatticeEnum<'a> {
    ranges: &'a [Vec<i64>],
    float_cycles: &'a [f64],
    q_inv: &'a [Vec<f64>],
    limit: usize,
}

fn enumerate(
    ctx: &LatticeEnum,
    depth: usize,
    current: &mut Vec<i64>,
    evaluated: &mut usize,
    top: &mut Vec<(f64, Vec<i64>)>,
) -> core::result::Result<(), IlsError> {
    if depth == ctx.ranges.len() {
        *evaluated += 1;
        if *evaluated > ctx.limit {
            return Err(IlsError::TooManyCandidates {
                evaluated: *evaluated,
                limit: ctx.limit,
            });
        }
        let score = quadratic_score(ctx.float_cycles, current, ctx.q_inv);
        insert_top_two(top, score, current);
        return Ok(());
    }

    for &value in &ctx.ranges[depth] {
        current.push(value);
        enumerate(ctx, depth + 1, current, evaluated, top)?;
        current.pop();
    }
    Ok(())
}

/// Keep the two lowest `(score, cycles)` candidates - same ordering as the
/// reference `integer_top_two/1` (score ascending, then cycles lexicographic).
fn insert_top_two(top: &mut Vec<(f64, Vec<i64>)>, score: f64, cycles: &[i64]) {
    let score = if score.is_nan() { f64::NAN } else { score };
    top.push((score, cycles.to_vec()));
    top.sort_by(|(sa, ca), (sb, cb)| {
        crate::astro::math::f64_cmp_nan_last(*sa, *sb).then_with(|| ca.cmp(cb))
    });
    top.truncate(2);
}

fn quadratic_score(float_cycles: &[f64], fixed: &[i64], q_inv: &[Vec<f64>]) -> f64 {
    let n = float_cycles.len();
    // delta = float - fixed, matching `a - z`.
    let deltas: Vec<f64> = (0..n).map(|i| float_cycles[i] - fixed[i] as f64).collect();

    // i-outer, j-inner, acc + delta[i] * q_inv[i][j] * delta[j] (left-assoc).
    let mut acc = 0.0;
    for i in 0..n {
        for j in 0..n {
            acc += deltas[i] * q_inv[i][j] * deltas[j];
        }
    }
    acc
}

fn integers_near(center: f64, low: i64, high: i64) -> core::result::Result<Vec<i64>, GridError> {
    let count = usize::try_from(i128::from(high) - i128::from(low) + 1).unwrap_or(0);
    let mut values: Vec<i64> = reserved(count)?;
    values.extend(low..=high);
    // No two are equal, so the order is that of a stable sort, which would take
    // memory of its own.
    values.sort_unstable_by(|&a, &b| {
        let da = (a as f64 - center).abs();
        let db = (b as f64 - center).abs();
        crate::astro::math::f64_cmp_nan_last(da, db).then_with(|| a.cmp(&b))
    });
    Ok(values)
}

fn refused_radius(error: GridError) -> IlsError {
    IlsError::InvalidInput {
        field: "ils radius",
        reason: error.reason(),
    }
}

fn checked_integer_search_value(rounded: f64) -> core::result::Result<i64, IlsError> {
    const I64_MAX_EXCLUSIVE: f64 = 9_223_372_036_854_775_808.0;
    if !rounded.is_finite() || rounded < i64::MIN as f64 || rounded >= I64_MAX_EXCLUSIVE {
        return Err(IlsError::InvalidInput {
            field: "ils float_cycles",
            reason: "outside integer search range",
        });
    }
    Ok(rounded as i64)
}

fn bounded_integer_candidates(
    float_cycle: f64,
    radius: i64,
) -> core::result::Result<Vec<i64>, IlsError> {
    if radius < 0 {
        return Ok(Vec::new());
    }

    let rounded = float_cycle.round();
    let center_i64 = checked_integer_search_value(rounded)?;
    let low = center_i64
        .checked_sub(radius)
        .ok_or(IlsError::InvalidInput {
            field: "ils float_cycles",
            reason: "outside integer search range",
        })?;
    let high = center_i64
        .checked_add(radius)
        .ok_or(IlsError::InvalidInput {
            field: "ils float_cycles",
            reason: "outside integer search range",
        })?;
    integers_near(float_cycle, low, high).map_err(refused_radius)
}

fn ensure_candidate_limit(
    dimensions: usize,
    radius: i64,
    limit: usize,
) -> core::result::Result<(), IlsError> {
    let per_dimension = if radius < 0 {
        0usize
    } else {
        let width = radius
            .checked_mul(2)
            .and_then(|width| width.checked_add(1))
            .ok_or(IlsError::TooManyCandidates {
                evaluated: usize::MAX,
                limit,
            })?;
        usize::try_from(width).map_err(|_| IlsError::TooManyCandidates {
            evaluated: usize::MAX,
            limit,
        })?
    };

    let mut candidates = 1usize;
    for _ in 0..dimensions {
        candidates = candidates
            .checked_mul(per_dimension)
            .ok_or(IlsError::TooManyCandidates {
                evaluated: usize::MAX,
                limit,
            })?;
        if candidates > limit {
            return Err(IlsError::TooManyCandidates {
                evaluated: candidates,
                limit,
            });
        }
    }
    // The candidates of every ambiguity are listed, whatever limit is stated.
    let listed = per_dimension as u128 * dimensions as u128;
    check_stated_size(listed, core::mem::size_of::<i64>()).map_err(refused_radius)
}

fn integer_ratio(best_score: f64, second_best_score: Option<f64>) -> f64 {
    match second_best_score {
        None => 0.0,
        Some(second) => {
            if best_score == 0.0 && second > 0.0 {
                f64::MAX
            } else if best_score == 0.0 {
                0.0
            } else {
                // A runner-up beyond the binary64 range of the best score keeps
                // the ratio test's verdict at the largest finite ratio.
                let ratio = second / best_score;
                if ratio.is_infinite() && second.is_finite() {
                    f64::MAX.copysign(ratio)
                } else {
                    ratio
                }
            }
        }
    }
}

fn ratio_pass(ratio: f64, threshold: f64) -> bool {
    ratio >= threshold
}

fn symmetrize(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = m.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    let a = m[i][j];
                    let b = m[j][i];
                    let sum = a + b;
                    if sum.is_finite() {
                        sum / 2.0
                    } else {
                        a / 2.0 + b / 2.0
                    }
                })
                .collect()
        })
        .collect()
}

// =========================================================================
// LAMBDA / MLAMBDA integer least squares (Teunissen 1995; Chang-Yang-Zhou 2005)
// -------------------------------------------------------------------------
// RTKLIB's LAMBDA method (BSD-2) combines LtDL factorization, reduction and
// a modified-LAMBDA depth-first search. Matrices are column-major.

/// Largest permitted LAMBDA search iteration limit.
pub const MAX_LAMBDA_SEARCH_ITERATIONS: usize = 10_000_000;

/// Failure of a LAMBDA search with an explicit iteration budget.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LambdaSearchError {
    /// The search exhausted its iteration budget before certifying both candidates.
    IterationLimitExceeded {
        /// Maximum iterations requested by the caller.
        limit: usize,
    },
    /// Another integer least-squares failure.
    Ils(IlsError),
}

impl From<IlsError> for LambdaSearchError {
    fn from(error: IlsError) -> Self {
        Self::Ils(error)
    }
}

impl core::fmt::Display for LambdaSearchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::IterationLimitExceeded { limit } => {
                write!(f, "LAMBDA search exceeded {limit} iterations")
            }
            Self::Ils(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for LambdaSearchError {}

/// Options for the two-candidate LAMBDA search.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LambdaSearchOptions {
    /// Maximum search iterations across both the initial search and its
    /// unbounded-distance recovery. Must be in `1..=MAX_LAMBDA_SEARCH_ITERATIONS`.
    pub iteration_limit: usize,
}

impl Default for LambdaSearchOptions {
    fn default() -> Self {
        Self {
            iteration_limit: 1_000_000,
        }
    }
}

impl LambdaSearchOptions {
    /// Set [`Self::iteration_limit`].
    #[must_use]
    pub const fn with_iteration_limit(mut self, iteration_limit: usize) -> Self {
        self.iteration_limit = iteration_limit;
        self
    }
}

struct SearchBudget {
    limit: usize,
    evaluated: usize,
}

impl SearchBudget {
    fn new(options: LambdaSearchOptions) -> Self {
        Self {
            limit: options.iteration_limit,
            evaluated: 0,
        }
    }

    fn take_step(&mut self) -> bool {
        if self.evaluated <= self.limit {
            self.evaluated += 1;
        }
        self.evaluated <= self.limit
    }

    fn exhausted(&self) -> bool {
        self.evaluated > self.limit
    }

    fn error(&self) -> LambdaSearchError {
        if self.exhausted() {
            LambdaSearchError::IterationLimitExceeded { limit: self.limit }
        } else {
            IlsError::SearchLimitExceeded.into()
        }
    }
}

const LAMBDA_INITIAL_DISTANCE: f64 = 1.0e99;
const LAMBDA_INTEGRAL_MAGNITUDE: f64 = 4_503_599_627_370_496.0;
const LAMBDA_UNIT_STEP_LIMIT: f64 = 2.0 * LAMBDA_INTEGRAL_MAGNITUDE;
const LAMBDA_F64_EXACT_INT_LIMIT: u128 = 1u128 << 53;
const I128_MAX_EXCLUSIVE_F64: f64 = f64::from_bits((1023 + 127) << 52);

fn decorrelation_range_error() -> IlsError {
    IlsError::InvalidInput {
        field: "ils covariance",
        reason: "outside integer decorrelation range",
    }
}

#[inline]
fn lam_round(x: f64) -> f64 {
    (x + 0.5).floor() // RTKLIB ROUND(x)
}

#[inline]
fn lam_sgn(x: f64) -> i128 {
    if x <= 0.0 {
        -1
    } else {
        1
    }
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_virtual = s - a;
    let a_virtual = s - b_virtual;
    let b_err = b - b_virtual;
    let a_err = a - a_virtual;
    (s, a_err + b_err)
}

fn try_grow_expansion(expansion: &mut Vec<f64>, value: f64) -> bool {
    if value == 0.0 {
        return true;
    }
    if !value.is_finite() {
        return false;
    }
    let mut q = value;
    let mut write = 0usize;
    for read in 0..expansion.len() {
        let (sum, err) = two_sum(q, expansion[read]);
        if !sum.is_finite() {
            return false;
        }
        q = sum;
        if err != 0.0 {
            expansion[write] = err;
            write += 1;
        }
    }
    expansion.truncate(write);
    if q != 0.0 {
        expansion.push(q);
    }
    true
}

fn grow_expansion(expansion: &mut Vec<f64>, value: f64) {
    let finite = try_grow_expansion(expansion, value);
    debug_assert!(finite);
}

fn try_compress_expansion(expansion: &mut Vec<f64>) -> bool {
    let len = expansion.len();
    if len <= 1 {
        if len == 1 && expansion[0] == 0.0 {
            expansion.clear();
        }
        return true;
    }
    let mut q = expansion[len - 1];
    let mut bottom = len - 1;
    for i in (0..len - 1).rev() {
        let (sum, err) = two_sum(q, expansion[i]);
        if !sum.is_finite() {
            return false;
        }
        if err != 0.0 {
            expansion[bottom] = sum;
            bottom -= 1;
            q = err;
        } else {
            q = sum;
        }
    }
    expansion[bottom] = q;
    let mut top = 0usize;
    for i in (bottom + 1)..len {
        let (sum, err) = two_sum(expansion[i], q);
        if !sum.is_finite() {
            return false;
        }
        if err != 0.0 {
            expansion[top] = err;
            top += 1;
        }
        q = sum;
    }
    if q == 0.0 {
        expansion.truncate(top);
    } else {
        expansion[top] = q;
        expansion.truncate(top + 1);
    }
    true
}

/// Convert a compressed non-overlapping expansion into the nearest binary64
/// value, breaking half-ULP ties to even.
#[cfg(test)]
fn expansion_to_f64(expansion: &[f64]) -> f64 {
    let len = expansion.len();
    if len == 0 {
        return 0.0;
    }
    let hi = expansion[len - 1];
    if len < 3 {
        return hi;
    }
    let lo = expansion[len - 2];
    let tail = expansion[len - 3];
    if lo.is_sign_positive() == tail.is_sign_positive() {
        let (hi2, lo2) = two_sum(hi, 2.0 * lo);
        if hi2.is_finite() && hi2 != hi && lo2 == 0.0 {
            return hi2;
        }
    }
    hi
}

fn try_add_expansion(dst: &mut Vec<f64>, rhs: &[f64]) -> bool {
    for &limb in rhs {
        if !try_grow_expansion(dst, limb) {
            return false;
        }
    }
    try_compress_expansion(dst)
}

/// Decompose a finite nonzero binary64 into `(neg, sig, exp)` such that
/// `value == (-1)^neg * sig * 2^exp`, `sig` in `1..(1 << 53)`, and `exp` in `-1074..=971`.
#[inline]
fn decode_f64(value: f64) -> (bool, u64, i32) {
    let bits = value.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac_bits = bits & ((1u64 << 52) - 1);
    if exp_bits == 0 {
        (neg, frac_bits, -1074)
    } else {
        (neg, (1u64 << 52) | frac_bits, exp_bits - 1075)
    }
}

/// Exact comparison of two compressed non-overlapping expansions.
fn cmp_compressed_expansions(a: &[f64], b: &[f64]) -> core::cmp::Ordering {
    let mut a_len = a.len();
    let mut b_len = b.len();
    while a_len > 0 && b_len > 0 && a[a_len - 1] == b[b_len - 1] {
        a_len -= 1;
        b_len -= 1;
    }
    match (a_len, b_len) {
        (0, 0) => core::cmp::Ordering::Equal,
        (0, _) => {
            if b[b_len - 1] > 0.0 {
                core::cmp::Ordering::Less
            } else {
                core::cmp::Ordering::Greater
            }
        }
        (_, 0) => {
            if a[a_len - 1] > 0.0 {
                core::cmp::Ordering::Greater
            } else {
                core::cmp::Ordering::Less
            }
        }
        _ => {
            let a_hi = a[a_len - 1];
            let b_hi = b[b_len - 1];
            if a_hi.is_sign_positive() != b_hi.is_sign_positive() {
                return if a_hi > 0.0 {
                    core::cmp::Ordering::Greater
                } else {
                    core::cmp::Ordering::Less
                };
            }
            if a_hi.abs() * 0.5 > b_hi.abs() {
                return if a_hi > 0.0 {
                    core::cmp::Ordering::Greater
                } else {
                    core::cmp::Ordering::Less
                };
            }
            if b_hi.abs() * 0.5 > a_hi.abs() {
                return if b_hi > 0.0 {
                    core::cmp::Ordering::Less
                } else {
                    core::cmp::Ordering::Greater
                };
            }
            // Same sign and within a factor of two: `a_hi - b_hi` is exact by
            // Sterbenz's lemma and bounded by `0.5 * f64::MAX`, so combining
            // the remaining compressed tails cannot overflow.
            let d_hi = a_hi - b_hi;
            if a_len == 1 && b_len == 1 {
                return if d_hi > 0.0 {
                    core::cmp::Ordering::Greater
                } else {
                    core::cmp::Ordering::Less
                };
            }
            let mut diff = Vec::with_capacity(a_len + b_len);
            diff.push(d_hi);
            for &limb in &a[..a_len - 1] {
                grow_expansion(&mut diff, limb);
            }
            for &limb in &b[..b_len - 1] {
                grow_expansion(&mut diff, -limb);
            }
            match diff.last().copied().unwrap_or(0.0) {
                v if v > 0.0 => core::cmp::Ordering::Greater,
                v if v < 0.0 => core::cmp::Ordering::Less,
                _ => core::cmp::Ordering::Equal,
            }
        }
    }
}

#[inline]
fn scale_exact_pow2(value: f64, exp: i32) -> f64 {
    if exp >= -1022 {
        value * f64::from_bits(((1023 + exp) as u64) << 52)
    } else {
        const SCALE_DOWN: f64 = f64::from_bits((1023 - 512) << 52);
        (value * SCALE_DOWN) * f64::from_bits(((1023 + exp + 512) as u64) << 52)
    }
}

fn try_add_scaled_u128_exact(expansion: &mut Vec<f64>, mut mag: u128, exp: i32, neg: bool) -> bool {
    if mag == 0 {
        return true;
    }
    let lowest_bit = exp + mag.trailing_zeros() as i32;
    if lowest_bit < -1074 {
        return false;
    }
    while mag != 0 {
        let msb = (127 - mag.leading_zeros()) as i32;
        let top_bit = exp + msb;
        if top_bit > 1023 {
            return false;
        }
        let min_bit = (top_bit - 52).max(-1074);
        let low_bit = (min_bit - exp).max(0) as u32;
        let width = (msb as u32) - low_bit + 1;
        let mask = (1u128 << width) - 1;
        let chunk = ((mag >> low_bit) & mask) as u64;
        mag &= !(mask << low_bit);
        let piece_exp = exp + low_bit as i32;
        let mut piece = scale_exact_pow2(chunk as f64, piece_exp);
        if !piece.is_finite() {
            return false;
        }
        if neg {
            piece = -piece;
        }
        if !try_grow_expansion(expansion, piece) {
            return false;
        }
    }
    true
}

fn try_add_f64_product_exact(expansion: &mut Vec<f64>, a: f64, b: f64, exp_shift: i32) -> bool {
    if a == 0.0 || b == 0.0 {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let (neg_a, sig_a, exp_a) = decode_f64(a);
    let (neg_b, sig_b, exp_b) = decode_f64(b);
    let prod = u128::from(sig_a) * u128::from(sig_b);
    try_add_scaled_u128_exact(expansion, prod, exp_a + exp_b + exp_shift, neg_a ^ neg_b)
}

/// Certified upper bound on `a + b` for finite non-negative binary64 values.
#[inline]
fn add_upper(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::INFINITY;
    }
    let (sum, err) = two_sum(a, b);
    if !sum.is_finite() {
        return f64::INFINITY;
    }
    if err > 0.0 {
        // `sum > 0.0` is finite, so incrementing its bit pattern steps to the
        // next representable binary64 (or +infinity from f64::MAX).
        f64::from_bits(sum.to_bits() + 1)
    } else {
        sum
    }
}

/// Certified upper bound on `|sum(expansion)|` for a finite expansion.
fn expansion_abs_upper(expansion: &[f64]) -> f64 {
    let mut bound = 0.0_f64;
    for &limb in expansion {
        bound = add_upper(bound, limb.abs());
    }
    bound
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Split a compressed non-overlapping expansion into an integer carry added to
/// `int_sum` and a compressed fractional remainder in `[-0.5, 0.5]`. Returns
/// `None` if the integer part leaves the representable `i128` range.
fn split_expansion_nearest_int(mut int_sum: i128, rem: &mut Vec<f64>) -> Option<i128> {
    loop {
        if !try_compress_expansion(rem) {
            return None;
        }
        let len = rem.len();
        if len == 0 {
            return Some(int_sum);
        }
        let frac = rem[len - 1];
        let tail = if len >= 2 { rem[len - 2] } else { 0.0 };
        let carry = if frac > 0.5 {
            if frac.abs() >= LAMBDA_INTEGRAL_MAGNITUDE {
                frac
            } else if frac.fract() == 0.5 && tail <= 0.0 {
                frac.floor()
            } else {
                frac.round()
            }
        } else if frac == 0.5 && tail > 0.0 {
            1.0
        } else if frac < -0.5 {
            if frac.abs() >= LAMBDA_INTEGRAL_MAGNITUDE {
                frac
            } else if frac.fract() == -0.5 && tail >= 0.0 {
                frac.ceil()
            } else {
                frac.round()
            }
        } else if frac == -0.5 && tail < 0.0 {
            -1.0
        } else {
            return Some(int_sum);
        };
        if !carry.is_finite() || carry.abs() >= I128_MAX_EXCLUSIVE_F64 {
            return None;
        }
        int_sum = int_sum.checked_add(carry as i128)?;
        if !try_grow_expansion(rem, -carry) {
            return None;
        }
    }
}

fn add_scaled_u192_remainder(
    expansion: &mut Vec<f64>,
    mut r_hi: u128,
    mut r_lo: u128,
    shift: u32,
    neg: bool,
) {
    while r_hi != 0 || r_lo != 0 {
        let msb: u32 = if r_hi != 0 {
            128 + (127 - r_hi.leading_zeros())
        } else {
            127 - r_lo.leading_zeros()
        };
        let low_bit = msb.saturating_sub(52);
        let width = msb - low_bit + 1;
        let mask = (1u128 << width) - 1;
        let chunk: u64 = if low_bit >= 128 {
            let s = low_bit - 128;
            let bits = (r_hi >> s) & mask;
            r_hi &= !(mask << s);
            bits as u64
        } else if msb < 128 {
            let bits = (r_lo >> low_bit) & mask;
            r_lo &= !(mask << low_bit);
            bits as u64
        } else {
            let lo_bits = 128 - low_bit;
            let hi_bits = width - lo_bits;
            let lo_part = r_lo >> low_bit;
            let hi_mask = (1u128 << hi_bits) - 1;
            let hi_part = r_hi & hi_mask;
            r_lo &= (1u128 << low_bit) - 1;
            r_hi &= !hi_mask;
            ((hi_part << lo_bits) | lo_part) as u64
        };
        let exp = low_bit as i32 - shift as i32;
        let mut piece = scale_exact_pow2(chunk as f64, exp);
        if neg {
            piece = -piece;
        }
        grow_expansion(expansion, piece);
    }
}

/// Compute `column · offsets` split into an exact `i128` integer part and a
/// compressed non-overlapping expansion in `[-0.5, 0.5]`. Every `offset` must
/// satisfy `|offset| <= 0.5`.
fn split_dot_i128_offsets_expansion(
    column: &[i128],
    offsets: &[f64],
) -> core::result::Result<(i128, Vec<f64>), IlsError> {
    let mut int_sum: i128 = 0;
    let mut frac_expansion: Vec<f64> = Vec::new();
    for (&weight, &offset) in column.iter().zip(offsets) {
        if weight == 0 || offset == 0.0 {
            continue;
        }
        let (off_neg, sig, exp) = decode_f64(offset);
        debug_assert!(exp <= -53);
        let shift = (-exp) as u32;
        let neg = (weight < 0) ^ off_neg;
        let w_abs = weight.unsigned_abs();
        let w_lo = w_abs as u64 as u128;
        let w_hi = w_abs >> 64;
        let s = sig as u128;
        let p0 = w_lo * s;
        let p1 = w_hi * s + (p0 >> 64);
        let lo = (p0 & u64::MAX as u128) | ((p1 & u64::MAX as u128) << 64);
        let hi = p1 >> 64;

        let (q, r_hi, r_lo): (u128, u128, u128) = if shift < 128 {
            debug_assert_eq!(hi >> shift, 0);
            let q = (hi << (128 - shift)) | (lo >> shift);
            let r_lo = lo & ((1u128 << shift) - 1);
            (q, 0, r_lo)
        } else if shift < 192 {
            let hi_shift = shift - 128;
            let q = hi >> hi_shift;
            let r_hi = if hi_shift == 0 {
                0
            } else {
                hi & ((1u128 << hi_shift) - 1)
            };
            (q, r_hi, lo)
        } else {
            (0, hi, lo)
        };

        // Because |offset| <= 0.5 and w_abs <= 2^127, q <= 2^126 < i128::MAX.
        let q_signed = if neg { -(q as i128) } else { q as i128 };
        int_sum = int_sum
            .checked_add(q_signed)
            .ok_or_else(decorrelation_range_error)?;
        add_scaled_u192_remainder(&mut frac_expansion, r_hi, r_lo, shift, neg);
    }

    let int_sum = split_expansion_nearest_int(int_sum, &mut frac_expansion)
        .ok_or_else(decorrelation_range_error)?;
    Ok((int_sum, frac_expansion))
}

#[cfg(test)]
fn split_dot_i128_offsets(
    column: &[i128],
    offsets: &[f64],
) -> core::result::Result<(i128, f64), IlsError> {
    let (int_sum, frac_expansion) = split_dot_i128_offsets_expansion(column, offsets)?;
    Ok((int_sum, expansion_to_f64(&frac_expansion)))
}

/// LtDL factorization `Q = Lᵀ·diag(D)·L` (column-major). Returns `None` if Q is
/// not positive-definite (a pivot `D[i] <= 0`).
fn lam_ld(n: usize, q: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut a = q.to_vec();
    let mut l = vec![0.0f64; n * n];
    let mut d = vec![0.0f64; n];
    for i in (0..n).rev() {
        d[i] = a[i + i * n];
        if !d[i].is_finite() || d[i] <= 0.0 {
            return None;
        }
        let ai = d[i].sqrt();
        for j in 0..=i {
            l[i + j * n] = a[i + j * n] / ai;
        }
        for j in 0..i {
            for k in 0..=j {
                a[j + k * n] -= l[i + k * n] * l[i + j * n];
            }
        }
        for j in 0..=i {
            l[i + j * n] /= l[i + i * n];
        }
    }
    Some((l, d))
}

fn lam_gauss_mu(value: f64) -> core::result::Result<i128, IlsError> {
    if !value.is_finite() {
        return Err(decorrelation_range_error());
    }
    let rounded = if value.abs() >= LAMBDA_INTEGRAL_MAGNITUDE {
        value
    } else {
        lam_round(value)
    };
    if rounded < i128::MIN as f64 || rounded >= I128_MAX_EXCLUSIVE_F64 {
        return Err(decorrelation_range_error());
    }
    let mu = rounded as i128;
    debug_assert_eq!(mu as f64, rounded);
    Ok(mu)
}

/// Integer Gauss transformation on column `j` using column `i`.
fn lam_gauss(
    n: usize,
    l: &mut [f64],
    z: &mut [i128],
    in_rtklib_range: &mut bool,
    i: usize,
    j: usize,
) -> core::result::Result<i128, IlsError> {
    let mu = lam_gauss_mu(l[i + j * n])?;
    if mu != 0 {
        if i32::try_from(mu).is_err() {
            *in_rtklib_range = false;
        }
        let muf = mu as f64;
        for k in i..n {
            l[k + j * n] -= muf * l[k + i * n];
            if !l[k + j * n].is_finite() {
                return Err(decorrelation_range_error());
            }
        }
        for k in 0..n {
            let product = mu
                .checked_mul(z[k + i * n])
                .ok_or_else(decorrelation_range_error)?;
            let updated = z[k + j * n]
                .checked_sub(product)
                .ok_or_else(decorrelation_range_error)?;
            if product.unsigned_abs() > LAMBDA_F64_EXACT_INT_LIMIT
                || updated.unsigned_abs() > LAMBDA_F64_EXACT_INT_LIMIT
            {
                *in_rtklib_range = false;
            }
            z[k + j * n] = updated;
        }
    }
    Ok(mu)
}

/// Permutation of adjacent ambiguities `j` and `j+1`.
fn lam_perm(
    n: usize,
    l: &mut [f64],
    d: &mut [f64],
    j: usize,
    del: f64,
    z: &mut [i128],
) -> core::result::Result<(), IlsError> {
    let eta = d[j] / del;
    let lam = d[j + 1] * l[j + 1 + j * n] / del;
    d[j] = eta * d[j + 1];
    d[j + 1] = del;
    if !d[j].is_finite() || d[j] <= 0.0 || !d[j + 1].is_finite() || d[j + 1] <= 0.0 {
        return Err(IlsError::Singular);
    }
    if !eta.is_finite() || !lam.is_finite() {
        return Err(decorrelation_range_error());
    }
    for k in 0..j {
        let a0 = l[j + k * n];
        let a1 = l[j + 1 + k * n];
        let new0 = -l[j + 1 + j * n] * a0 + a1;
        let new1 = eta * a0 + lam * a1;
        if !new0.is_finite() || !new1.is_finite() {
            return Err(decorrelation_range_error());
        }
        l[j + k * n] = new0;
        l[j + 1 + k * n] = new1;
    }
    l[j + 1 + j * n] = lam;
    for k in (j + 2)..n {
        l.swap(k + j * n, k + (j + 1) * n);
    }
    for k in 0..n {
        z.swap(k + j * n, k + (j + 1) * n);
    }
    Ok(())
}

enum LamReduction {
    Gauss { i: usize, j: usize, mu: i128 },
    Swap(usize),
}

struct LamReductionOutput {
    operations: Vec<LamReduction>,
    in_rtklib_range: bool,
}

/// Decorrelate the covariance, accumulating exact integer `Z` and its
/// reversible operations.
fn lam_reduction(
    n: usize,
    l: &mut [f64],
    d: &mut [f64],
    z: &mut [i128],
) -> core::result::Result<LamReductionOutput, IlsError> {
    let mut operations = Vec::new();
    let mut in_rtklib_range = true;
    let mut j: isize = n as isize - 2;
    let mut k: isize = n as isize - 2;
    while j >= 0 {
        let ju = j as usize;
        if j <= k {
            for i in (ju + 1)..n {
                let mu = lam_gauss(n, l, z, &mut in_rtklib_range, i, ju)?;
                if mu != 0 {
                    operations.push(LamReduction::Gauss { i, j: ju, mu });
                }
            }
        }
        let del = d[ju] + l[ju + 1 + ju * n] * l[ju + 1 + ju * n] * d[ju + 1];
        if del + LAMBDA_REDUCTION_EPS < d[ju + 1] {
            lam_perm(n, l, d, ju, del, z)?;
            operations.push(LamReduction::Swap(ju));
            k = j;
            j = n as isize - 2;
        } else {
            j -= 1;
        }
    }
    Ok(LamReductionOutput {
        operations,
        in_rtklib_range,
    })
}

fn lam_residual(center: f64, candidate: i128) -> f64 {
    if center.abs() >= LAMBDA_INTEGRAL_MAGNITUDE {
        // The center is integral. Subtract before converting the offset to f64.
        (center as i128 - candidate) as f64
    } else {
        center - candidate as f64
    }
}

fn lam_search_center(center: f64) -> Option<i128> {
    if !center.is_finite() {
        return None;
    }
    let rounded = if center.abs() >= LAMBDA_INTEGRAL_MAGNITUDE {
        center
    } else {
        lam_round(center)
    };
    // Leave room for the search steps on either side of the center.
    (rounded.abs() < I128_MAX_EXCLUSIVE_F64).then_some(rounded as i128)
}

/// Exact dyadic rational for conditional centers and residuals on the exact
/// recovery path. Keeps a compressed binary64 expansion whenever every term is
/// representable without overflow or subnormal truncation, and promotes to an
/// exact arbitrary-exponent integer otherwise.
#[derive(Clone)]
enum Dyadic {
    Expansion(Vec<f64>),
    Big { mantissa: BigInt, exp: i64 },
}

impl Dyadic {
    fn zero() -> Self {
        Self::Expansion(Vec::new())
    }

    fn from_expansion(limbs: Vec<f64>) -> Self {
        Self::Expansion(limbs)
    }

    fn from_big(mantissa: BigInt, exp: i64) -> Self {
        if mantissa.sign() == Sign::NoSign {
            return Self::zero();
        }
        let tz = mantissa.trailing_zeros().unwrap_or(0);
        Self::Big {
            mantissa: mantissa >> tz,
            exp: exp + tz as i64,
        }
    }

    fn is_zero(&self) -> bool {
        match self {
            Self::Expansion(limbs) => limbs.is_empty(),
            Self::Big { mantissa, .. } => mantissa.sign() == Sign::NoSign,
        }
    }

    fn sign_step(&self) -> i128 {
        match self {
            Self::Expansion(limbs) => lam_sgn(limbs.last().copied().unwrap_or(0.0)),
            Self::Big { mantissa, .. } => {
                if mantissa.sign() == Sign::Plus {
                    1
                } else {
                    -1
                }
            }
        }
    }

    /// Convert to `(mantissa, exp)` with `value == mantissa * 2^exp` and
    /// `mantissa` either zero or odd.
    fn to_big_parts(&self) -> (BigInt, i64) {
        match self {
            Self::Big { mantissa, exp } => (mantissa.clone(), *exp),
            Self::Expansion(limbs) => {
                if limbs.is_empty() {
                    return (BigInt::ZERO, 0);
                }
                let mut decoded = Vec::with_capacity(limbs.len());
                let mut min_exp = i64::MAX;
                for &limb in limbs {
                    if limb == 0.0 {
                        continue;
                    }
                    let (neg, sig, exp) = decode_f64(limb);
                    let tz = sig.trailing_zeros();
                    let odd_sig = sig >> tz;
                    let e = i64::from(exp) + i64::from(tz);
                    if e < min_exp {
                        min_exp = e;
                    }
                    decoded.push((neg, odd_sig, e));
                }
                if decoded.is_empty() {
                    return (BigInt::ZERO, 0);
                }
                let mut sum = BigInt::ZERO;
                for (neg, odd_sig, e) in decoded {
                    let term = BigInt::from(odd_sig) << ((e - min_exp) as usize);
                    if neg {
                        sum -= term;
                    } else {
                        sum += term;
                    }
                }
                if sum.sign() == Sign::NoSign {
                    return (BigInt::ZERO, 0);
                }
                let tz = sum.trailing_zeros().unwrap_or(0);
                (sum >> tz, min_exp + tz as i64)
            }
        }
    }

    fn add_assign_dyadic(&mut self, rhs: &Self) {
        if rhs.is_zero() {
            return;
        }
        if self.is_zero() {
            *self = rhs.clone();
            return;
        }
        if let (Self::Expansion(lhs_limbs), Self::Expansion(rhs_limbs)) = (&*self, rhs) {
            let mut sum = lhs_limbs.clone();
            if try_add_expansion(&mut sum, rhs_limbs) {
                *self = Self::Expansion(sum);
                return;
            }
        }
        let (m1, e1) = self.to_big_parts();
        let (m2, e2) = rhs.to_big_parts();
        let (sum, exp) = if e1 <= e2 {
            (m1 + (m2 << ((e2 - e1) as usize)), e1)
        } else {
            ((m1 << ((e1 - e2) as usize)) + m2, e2)
        };
        *self = Self::from_big(sum, exp);
    }

    /// Accumulate `self += (-y) * factor` exactly for finite `factor`.
    fn add_assign_neg_mul_f64(&mut self, y: &Self, factor: f64) {
        if factor == 0.0 || y.is_zero() {
            return;
        }
        if let (Self::Expansion(acc_limbs), Self::Expansion(y_limbs)) = (&*self, y) {
            let mut next = acc_limbs.clone();
            let mut ok = true;
            for &limb in y_limbs {
                if !try_add_f64_product_exact(&mut next, -limb, factor, 0) {
                    ok = false;
                    break;
                }
            }
            if ok && try_compress_expansion(&mut next) {
                *self = Self::Expansion(next);
                return;
            }
        }
        let (my, ey) = y.to_big_parts();
        let (neg_f, sig_f, exp_f) = decode_f64(factor);
        let tz_f = sig_f.trailing_zeros();
        let odd_f = sig_f >> tz_f;
        let ef = i64::from(exp_f) + i64::from(tz_f);
        let prod_m = if neg_f { my * odd_f } else { -(my * odd_f) };
        let prod = Self::from_big(prod_m, ey + ef);
        self.add_assign_dyadic(&prod);
    }

    fn sub_assign_i128(&mut self, value: i128) {
        if value == 0 {
            return;
        }
        if let Self::Expansion(limbs) = &*self {
            let mut next = limbs.clone();
            if try_add_scaled_u128_exact(&mut next, value.unsigned_abs(), 0, value > 0)
                && try_compress_expansion(&mut next)
            {
                *self = Self::Expansion(next);
                return;
            }
        }
        let delta = Self::from_big(-BigInt::from(value), 0);
        self.add_assign_dyadic(&delta);
    }

    /// Split into the nearest `i128` integer (ties keep `|rem| == 0.5` with the
    /// sign of the original value) and replace `self` with the exact remainder
    /// in `[-0.5, 0.5]`. Returns `None` if the integer part overflows `i128`.
    fn split_nearest_int(&mut self) -> Option<i128> {
        match self {
            Self::Expansion(limbs) => split_expansion_nearest_int(0, limbs),
            Self::Big { mantissa, exp } => {
                if *exp >= 0 {
                    if *exp >= 128 {
                        return None;
                    }
                    let int_val = (mantissa.clone() << (*exp as usize)).to_i128()?;
                    *self = Self::zero();
                    return Some(int_val);
                }
                let shift = (-*exp) as usize;
                let (sign, mag) = mantissa.clone().into_parts();
                if (mag.bits() as usize) < shift {
                    return Some(0);
                }
                let mut q_mag = &mag >> shift;
                let rem_mag = mag - (&q_mag << shift);
                let half = BigUint::from(1u8) << (shift - 1);
                let (rem_sign, final_rem_mag) = if rem_mag > half {
                    q_mag += 1u8;
                    let flipped = (BigUint::from(1u8) << shift) - rem_mag;
                    let flipped_sign = if sign == Sign::Minus {
                        Sign::Plus
                    } else {
                        Sign::Minus
                    };
                    (flipped_sign, flipped)
                } else {
                    (sign, rem_mag)
                };
                let q = BigInt::from_biguint(sign, q_mag).to_i128()?;
                let old_exp = *exp;
                *self = Self::from_big(BigInt::from_biguint(rem_sign, final_rem_mag), old_exp);
                Some(q)
            }
        }
    }
}

const INITIAL_DIV_STEPS: usize = 2;
const MAX_REFINE_STEPS: usize = 16;

#[derive(Clone)]
enum DistTermSource {
    /// Exact positive binary64 constant (e.g. initial `maxdist_limit`).
    Constant(f64),
    /// Exact squared dyadic residual divided by a positive binary64 pivot: `y^2 / d`.
    SquareDiv { y: Dyadic, d: f64 },
}

/// Certified binary64-expansion long-division state for a single term:
///   `exact_value == sum(quot) + sum(rem) / d_norm`,
/// with `1.0 <= d_norm < 2.0` and `err_bound >= |sum(rem) / d_norm|`.
#[derive(Clone)]
struct TermApprox {
    quot: Vec<f64>,
    rem: Vec<f64>,
    d_norm: f64,
    err_bound: f64,
    refinable: bool,
}

impl TermApprox {
    fn from_constant(value: f64) -> Self {
        Self {
            quot: vec![value],
            rem: Vec::new(),
            d_norm: 1.0,
            err_bound: 0.0,
            refinable: false,
        }
    }

    fn from_square_div(y: &Dyadic, d: f64) -> Option<Self> {
        let Dyadic::Expansion(y_limbs) = y else {
            return None;
        };
        if y_limbs.is_empty() || !d.is_finite() || d <= 0.0 {
            return None;
        }
        let y_hi = y_limbs[y_limbs.len() - 1];
        if !y_hi.is_finite() {
            return None;
        }
        let (_, sig_y, exp_y) = decode_f64(y_hi);
        let (_, sig_d, exp_d) = decode_f64(d);
        let ey = exp_y + (63 - sig_y.leading_zeros()) as i32;
        let d_msb = (63 - sig_d.leading_zeros()) as i32;
        let ed = exp_d + d_msb;
        if 2 * ey - ed > 1020 {
            return None;
        }
        let d_norm = scale_exact_pow2(sig_d as f64, -d_msb);

        let mut rem = Vec::with_capacity(y_limbs.len() * 2);
        for i in 0..y_limbs.len() {
            if !try_add_f64_product_exact(&mut rem, y_limbs[i], y_limbs[i], -ed) {
                return None;
            }
            for j in (i + 1)..y_limbs.len() {
                if !try_add_f64_product_exact(&mut rem, y_limbs[i], y_limbs[j], -ed + 1) {
                    return None;
                }
            }
        }
        if !try_compress_expansion(&mut rem) {
            return None;
        }
        if rem.is_empty() {
            return Some(Self {
                quot: Vec::new(),
                rem: Vec::new(),
                d_norm: 1.0,
                err_bound: 0.0,
                refinable: false,
            });
        }
        if d_norm == 1.0 {
            return Some(Self {
                quot: rem,
                rem: Vec::new(),
                d_norm: 1.0,
                err_bound: 0.0,
                refinable: false,
            });
        }
        let err_bound = expansion_abs_upper(&rem);
        if !err_bound.is_finite() {
            return None;
        }
        let mut approx = Self {
            quot: Vec::with_capacity(rem.len() + INITIAL_DIV_STEPS),
            rem,
            d_norm,
            err_bound,
            refinable: true,
        };
        for _ in 0..INITIAL_DIV_STEPS {
            if approx.refine_one_step().is_none() {
                break;
            }
        }
        Some(approx)
    }

    /// Advance long division by one binary64 quotient limb while keeping
    /// `sum(quot) + sum(rem) / d_norm` exact. Returns the emitted limb if
    /// progress was made.
    fn refine_one_step(&mut self) -> Option<f64> {
        if !self.refinable {
            return None;
        }
        let Some(&r_hi) = self.rem.last() else {
            self.err_bound = 0.0;
            self.refinable = false;
            return None;
        };
        let q = r_hi / self.d_norm;
        if !q.is_finite() || q == 0.0 {
            self.refinable = false;
            return None;
        }
        let mut next_rem = self.rem.clone();
        if !try_add_f64_product_exact(&mut next_rem, -q, self.d_norm, 0)
            || !try_compress_expansion(&mut next_rem)
        {
            self.refinable = false;
            return None;
        }
        let mut next_quot = self.quot.clone();
        if !try_grow_expansion(&mut next_quot, q) || !try_compress_expansion(&mut next_quot) {
            self.refinable = false;
            return None;
        }
        let next_err = expansion_abs_upper(&next_rem);
        if !next_err.is_finite() || (!next_rem.is_empty() && next_err >= self.err_bound) {
            self.refinable = false;
            return None;
        }
        self.quot = next_quot;
        self.rem = next_rem;
        self.err_bound = next_err;
        if self.rem.is_empty() {
            self.refinable = false;
        }
        Some(q)
    }
}

#[derive(Clone)]
struct DistTerm {
    source: DistTermSource,
    approx: Option<TermApprox>,
}

impl DistTerm {
    fn from_constant(value: f64) -> Option<Self> {
        if value <= 0.0 || !value.is_finite() {
            return None;
        }
        Some(Self {
            source: DistTermSource::Constant(value),
            approx: Some(TermApprox::from_constant(value)),
        })
    }

    fn from_square_div(y: &Dyadic, d: f64) -> Option<Self> {
        if y.is_zero() {
            return None;
        }
        let approx = TermApprox::from_square_div(y, d);
        Some(Self {
            source: DistTermSource::SquareDiv { y: y.clone(), d },
            approx,
        })
    }
}

/// Canonical positive rational `num * 2^exp / den` with `num` and `den` odd
/// and coprime (`1 <= den < 2^53`).
#[derive(Clone, PartialEq, Eq)]
struct ExactRationalTerm {
    num: BigUint,
    exp: i64,
    den: u64,
}

impl ExactRationalTerm {
    fn from_source(source: &DistTermSource) -> Option<Self> {
        match source {
            DistTermSource::Constant(value) => {
                if *value <= 0.0 || !value.is_finite() {
                    return None;
                }
                let (_, sig, exp) = decode_f64(*value);
                let tz = sig.trailing_zeros();
                Some(Self {
                    num: BigUint::from(sig >> tz),
                    exp: i64::from(exp) + i64::from(tz),
                    den: 1,
                })
            }
            DistTermSource::SquareDiv { y, d } => {
                let (y_mantissa, y_exp) = y.to_big_parts();
                if y_mantissa.sign() == Sign::NoSign {
                    return None;
                }
                let (_, y_mag) = y_mantissa.into_parts();
                let num_sq = &y_mag * &y_mag;
                let (neg_d, sig_d, exp_d) = decode_f64(*d);
                debug_assert!(!neg_d && sig_d != 0);
                let tz_d = sig_d.trailing_zeros();
                let mut den = sig_d >> tz_d;
                let exp = 2 * y_exp - (i64::from(exp_d) + i64::from(tz_d));
                let num = if den > 1 {
                    let rem = (&num_sq % den).to_u64().unwrap();
                    let g = gcd_u64(rem, den);
                    if g > 1 {
                        den /= g;
                        num_sq / g
                    } else {
                        num_sq
                    }
                } else {
                    num_sq
                };
                Some(Self { num, exp, den })
            }
        }
    }
}

fn sum_exact_rational_terms(terms: &[ExactRationalTerm]) -> (BigUint, BigUint, i64) {
    if terms.is_empty() {
        return (BigUint::ZERO, BigUint::from(1u8), 0);
    }
    let mut common_den = BigUint::from(1u8);
    let mut min_exp = terms[0].exp;
    for term in terms {
        if term.exp < min_exp {
            min_exp = term.exp;
        }
        if term.den > 1 {
            let rem = (&common_den % term.den).to_u64().unwrap();
            let g = gcd_u64(rem, term.den);
            if g < term.den {
                common_den *= term.den / g;
            }
        }
    }
    let mut num_sum = BigUint::ZERO;
    for term in terms {
        let scaled = if term.den == 1 {
            &term.num * &common_den
        } else {
            let factor = &common_den / term.den;
            &term.num * factor
        };
        let shift = (term.exp - min_exp) as usize;
        num_sum += scaled << shift;
    }
    (num_sum, common_den, min_exp)
}

/// Convert the exact non-negative rational `num * 2^exp / den` (`den > 0`) to
/// the nearest IEEE 754 binary64 value, breaking ties to even.
fn nearest_f64_from_rational(num: &BigUint, den: &BigUint, exp: i64) -> f64 {
    if num.bits() == 0 {
        return 0.0;
    }
    debug_assert!(den.bits() > 0);
    let num_bits = num.bits() as i64;
    let den_bits = den.bits() as i64;
    let mut k = num_bits - den_bits;
    let cmp_pow2 = if k >= 0 {
        num.cmp(&(den << (k as usize)))
    } else {
        (num << ((-k) as usize)).cmp(den)
    };
    if cmp_pow2 == core::cmp::Ordering::Less {
        k -= 1;
    }
    // Now 2^k <= num / den < 2^(k + 1), so 2^e <= value < 2^(e + 1).
    let e = exp + k;
    if e < -1075 {
        return 0.0;
    }
    if e > 1023 {
        return f64::INFINITY;
    }
    let ulp_exp = (e - 52).max(-1074);
    let shift = exp - ulp_exp;
    let (scaled_num, scaled_den) = if shift >= 0 {
        (num << (shift as usize), den.clone())
    } else {
        (num.clone(), den << ((-shift) as usize))
    };
    let mut q = (&scaled_num / &scaled_den).to_u64().unwrap();
    let rem = scaled_num - &scaled_den * q;
    let twice_rem = rem << 1usize;
    match twice_rem.cmp(&scaled_den) {
        core::cmp::Ordering::Greater => q += 1,
        core::cmp::Ordering::Equal if (q & 1) != 0 => q += 1,
        _ => {}
    }
    if ulp_exp == -1074 && e < -1022 {
        // Subnormal result (or carry into smallest normal 2^-1022 when q == 2^52).
        f64::from_bits(q)
    } else if q == (1u64 << 53) {
        let next_exp = e + 1;
        if next_exp > 1023 {
            f64::INFINITY
        } else {
            f64::from_bits(((next_exp + 1023) as u64) << 52)
        }
    } else {
        let frac = q & ((1u64 << 52) - 1);
        f64::from_bits((((e + 1023) as u64) << 52) | frac)
    }
}

#[derive(Clone)]
struct FiniteDist {
    terms: Vec<DistTerm>,
    /// Exact compressed sum of `term.approx.quot` across all terms when every
    /// term has a valid binary64 approximation and their sum stays finite.
    approx: Option<Vec<f64>>,
    /// Certified upper bound on `|exact_value - sum(approx)|`.
    err_bound: f64,
}

impl FiniteDist {
    fn zero() -> Self {
        Self {
            terms: Vec::new(),
            approx: Some(Vec::new()),
            err_bound: 0.0,
        }
    }

    fn from_term(term: Option<DistTerm>) -> Self {
        match term {
            None => Self::zero(),
            Some(term) => {
                let (approx, err_bound) = match &term.approx {
                    Some(ta) => (Some(ta.quot.clone()), ta.err_bound),
                    None => (None, f64::INFINITY),
                };
                Self {
                    terms: vec![term],
                    approx,
                    err_bound,
                }
            }
        }
    }

    fn add_term(&self, term: Option<DistTerm>) -> Self {
        let Some(term) = term else {
            return self.clone();
        };
        let mut terms = Vec::with_capacity(self.terms.len() + 1);
        terms.extend_from_slice(&self.terms);
        let (approx, err_bound) = match (&self.approx, &term.approx) {
            (Some(lhs), Some(rhs)) => {
                let new_err = add_upper(self.err_bound, rhs.err_bound);
                if new_err.is_finite() {
                    let mut sum = Vec::with_capacity(lhs.len() + rhs.quot.len());
                    sum.extend_from_slice(lhs);
                    if try_add_expansion(&mut sum, &rhs.quot) {
                        (Some(sum), new_err)
                    } else {
                        (None, f64::INFINITY)
                    }
                } else {
                    (None, f64::INFINITY)
                }
            }
            _ => (None, f64::INFINITY),
        };
        terms.push(term);
        Self {
            terms,
            approx,
            err_bound,
        }
    }

    fn largest_error_term(&self) -> (f64, bool) {
        let mut best_err = 0.0_f64;
        let mut best_ref = false;
        for term in &self.terms {
            if let Some(approx) = &term.approx {
                if approx.err_bound > best_err
                    || (approx.err_bound == best_err && approx.refinable && !best_ref)
                {
                    best_err = approx.err_bound;
                    best_ref = approx.refinable;
                }
            }
        }
        (best_err, best_ref)
    }

    fn refine_largest_term(&mut self) -> bool {
        let mut best_idx = None;
        let mut best_err = 0.0_f64;
        for (idx, term) in self.terms.iter().enumerate() {
            if let Some(approx) = &term.approx {
                if approx.refinable && approx.err_bound > best_err {
                    best_err = approx.err_bound;
                    best_idx = Some(idx);
                }
            }
        }
        let Some(idx) = best_idx else {
            return false;
        };
        let Some(q_new) = self.terms[idx]
            .approx
            .as_mut()
            .and_then(TermApprox::refine_one_step)
        else {
            return false;
        };
        let Some(total) = &mut self.approx else {
            return false;
        };
        if !try_grow_expansion(total, q_new) || !try_compress_expansion(total) {
            self.approx = None;
            self.err_bound = f64::INFINITY;
            return false;
        }
        let mut err = 0.0_f64;
        for term in &self.terms {
            match &term.approx {
                Some(ta) => err = add_upper(err, ta.err_bound),
                None => {
                    self.approx = None;
                    self.err_bound = f64::INFINITY;
                    return false;
                }
            }
        }
        if !err.is_finite() {
            self.approx = None;
            self.err_bound = f64::INFINITY;
            return false;
        }
        self.err_bound = err;
        true
    }

    fn certified_cmp(a: &Self, b: &Self) -> Option<core::cmp::Ordering> {
        let (Some(approx_a), Some(approx_b)) = (a.approx.as_deref(), b.approx.as_deref()) else {
            return None;
        };
        let err_total = add_upper(a.err_bound, b.err_bound);
        if !err_total.is_finite() {
            return None;
        }
        if err_total == 0.0 {
            return Some(cmp_compressed_expansions(approx_a, approx_b));
        }
        let a_hi = approx_a.last().copied().unwrap_or(0.0);
        let b_hi = approx_b.last().copied().unwrap_or(0.0);
        const FAST_SCALE_FLOOR: f64 = f64::MIN_POSITIVE * 4.0;
        if a_hi >= FAST_SCALE_FLOOR && b_hi >= 0.0 {
            let quarter = a_hi * 0.25;
            if b_hi < quarter && err_total < quarter {
                return Some(core::cmp::Ordering::Greater);
            }
        }
        if b_hi >= FAST_SCALE_FLOOR && a_hi >= 0.0 {
            let quarter = b_hi * 0.25;
            if a_hi < quarter && err_total < quarter {
                return Some(core::cmp::Ordering::Less);
            }
        }
        match cmp_compressed_expansions(approx_a, approx_b) {
            core::cmp::Ordering::Equal => None,
            core::cmp::Ordering::Greater => {
                let mut b_upper = Vec::with_capacity(approx_b.len() + 1);
                b_upper.extend_from_slice(approx_b);
                if try_grow_expansion(&mut b_upper, err_total)
                    && try_compress_expansion(&mut b_upper)
                    && cmp_compressed_expansions(approx_a, &b_upper) == core::cmp::Ordering::Greater
                {
                    Some(core::cmp::Ordering::Greater)
                } else {
                    None
                }
            }
            core::cmp::Ordering::Less => {
                let mut a_upper = Vec::with_capacity(approx_a.len() + 1);
                a_upper.extend_from_slice(approx_a);
                if try_grow_expansion(&mut a_upper, err_total)
                    && try_compress_expansion(&mut a_upper)
                    && cmp_compressed_expansions(&a_upper, approx_b) == core::cmp::Ordering::Less
                {
                    Some(core::cmp::Ordering::Less)
                } else {
                    None
                }
            }
        }
    }

    fn cmp_exact_rational(a: &Self, b: &Self) -> core::cmp::Ordering {
        let terms_a: Vec<ExactRationalTerm> = a
            .terms
            .iter()
            .filter_map(|t| ExactRationalTerm::from_source(&t.source))
            .collect();
        let terms_b: Vec<ExactRationalTerm> = b
            .terms
            .iter()
            .filter_map(|t| ExactRationalTerm::from_source(&t.source))
            .collect();
        let mut matched_b = vec![false; terms_b.len()];
        let mut rem_a = Vec::with_capacity(terms_a.len());
        for ta in terms_a {
            if let Some(pos) = terms_b
                .iter()
                .enumerate()
                .position(|(idx, tb)| !matched_b[idx] && *tb == ta)
            {
                matched_b[pos] = true;
            } else {
                rem_a.push(ta);
            }
        }
        let rem_b: Vec<ExactRationalTerm> = terms_b
            .into_iter()
            .enumerate()
            .filter_map(|(idx, tb)| (!matched_b[idx]).then_some(tb))
            .collect();
        match (rem_a.is_empty(), rem_b.is_empty()) {
            (true, true) => return core::cmp::Ordering::Equal,
            (true, false) => return core::cmp::Ordering::Less,
            (false, true) => return core::cmp::Ordering::Greater,
            (false, false) => {}
        }
        let mut common_den = BigUint::from(1u8);
        let mut min_exp = rem_a[0].exp;
        for term in rem_a.iter().chain(&rem_b) {
            if term.exp < min_exp {
                min_exp = term.exp;
            }
            if term.den > 1 {
                let rem = (&common_den % term.den).to_u64().unwrap();
                let g = gcd_u64(rem, term.den);
                if g < term.den {
                    common_den *= term.den / g;
                }
            }
        }
        let sum_side = |terms: &[ExactRationalTerm]| -> BigUint {
            let mut total = BigUint::ZERO;
            for term in terms {
                let scaled = if term.den == 1 {
                    &term.num * &common_den
                } else {
                    let factor = &common_den / term.den;
                    &term.num * factor
                };
                let shift = (term.exp - min_exp) as usize;
                total += scaled << shift;
            }
            total
        };
        sum_side(&rem_a).cmp(&sum_side(&rem_b))
    }

    fn cmp_exact(a: &mut Self, b: &mut Self) -> core::cmp::Ordering {
        if let Some(ord) = Self::certified_cmp(a, b) {
            return ord;
        }
        if a.approx.is_some() && b.approx.is_some() {
            for _ in 0..MAX_REFINE_STEPS {
                let (a_err, a_ref) = a.largest_error_term();
                let (b_err, b_ref) = b.largest_error_term();
                let refined = if a_err >= b_err {
                    if !a_ref {
                        break;
                    }
                    a.refine_largest_term()
                } else {
                    if !b_ref {
                        break;
                    }
                    b.refine_largest_term()
                };
                if !refined {
                    break;
                }
                if let Some(ord) = Self::certified_cmp(a, b) {
                    return ord;
                }
            }
        }
        Self::cmp_exact_rational(a, b)
    }

    fn to_f64(&self) -> f64 {
        let rational_terms: Vec<ExactRationalTerm> = self
            .terms
            .iter()
            .filter_map(|t| ExactRationalTerm::from_source(&t.source))
            .collect();
        if rational_terms.is_empty() {
            return 0.0;
        }
        let (num, den, min_exp) = sum_exact_rational_terms(&rational_terms);
        nearest_f64_from_rational(&num, &den, min_exp)
    }
}

/// Distance accumulated along a branch of `lam_search_exact`. Each finite
/// distance carries certified floating-point expansion bounds that refine on
/// overlap and fall back to exact rational comparison, guaranteeing exact
/// ordering across all pivot scales and nearest binary64 (ties to even)
/// conversion.
#[derive(Clone)]
enum ExactDist {
    Finite(FiniteDist),
    Infinite,
}

impl ExactDist {
    fn zero() -> Self {
        Self::Finite(FiniteDist::zero())
    }

    fn from_limit(limit: f64) -> Self {
        if !limit.is_finite() {
            Self::Infinite
        } else {
            Self::Finite(FiniteDist::from_term(DistTerm::from_constant(limit)))
        }
    }

    #[cfg(test)]
    fn add_constant(&self, value: f64) -> Self {
        match self {
            Self::Infinite => Self::Infinite,
            Self::Finite(finite) => {
                if !value.is_finite() {
                    Self::Infinite
                } else {
                    Self::Finite(finite.add_term(DistTerm::from_constant(value)))
                }
            }
        }
    }

    fn add_square_div(&self, y: &Dyadic, d: f64) -> Self {
        match self {
            Self::Infinite => Self::Infinite,
            Self::Finite(finite) => {
                if !d.is_finite() || d <= 0.0 {
                    Self::Infinite
                } else {
                    Self::Finite(finite.add_term(DistTerm::from_square_div(y, d)))
                }
            }
        }
    }

    fn cmp_exact(&mut self, other: &mut Self) -> core::cmp::Ordering {
        match (self, other) {
            (Self::Infinite, Self::Infinite) => core::cmp::Ordering::Equal,
            (Self::Infinite, Self::Finite(_)) => core::cmp::Ordering::Greater,
            (Self::Finite(_), Self::Infinite) => core::cmp::Ordering::Less,
            (Self::Finite(a), Self::Finite(b)) => FiniteDist::cmp_exact(a, b),
        }
    }

    fn lt(&mut self, other: &mut Self) -> bool {
        self.cmp_exact(other) == core::cmp::Ordering::Less
    }

    fn gt(&mut self, other: &mut Self) -> bool {
        self.cmp_exact(other) == core::cmp::Ordering::Greater
    }

    fn to_f64(&self) -> f64 {
        match self {
            Self::Infinite => f64::INFINITY,
            Self::Finite(finite) => finite.to_f64(),
        }
    }
}

fn cmp_dist_slice_elems(slice: &mut [ExactDist], i: usize, j: usize) -> core::cmp::Ordering {
    match i.cmp(&j) {
        core::cmp::Ordering::Equal => core::cmp::Ordering::Equal,
        core::cmp::Ordering::Less => {
            let (left, right) = slice.split_at_mut(j);
            left[i].cmp_exact(&mut right[0])
        }
        core::cmp::Ordering::Greater => {
            let (left, right) = slice.split_at_mut(i);
            right[0].cmp_exact(&mut left[j])
        }
    }
}

/// Modified-LAMBDA (mlambda) search using RTKLIB's binary64 distance and
/// candidate ordering. Returns `(zn, s)` where `zn` is `n*m` column-major
/// candidates and `s[k]` is the squared residual of candidate `k` (sorted
/// ascending). `None` on search-loop overflow.
fn lam_search_rtklib(
    n: usize,
    m: usize,
    l: &[f64],
    d: &[f64],
    zs: &[f64],
    maxdist_limit: f64,
    budget: &mut SearchBudget,
) -> Option<(Vec<i128>, Vec<f64>)> {
    let mut maxdist = maxdist_limit;
    let mut s = vec![0.0_f64; m];
    let mut zn = vec![0_i128; n * m];
    let mut smat = vec![0.0f64; n * n];
    let mut dist = vec![0.0_f64; n];
    let mut zb = vec![0.0f64; n];
    let mut z = vec![0_i128; n];
    let mut step = vec![0_i128; n];

    let mut nn: usize = 0;
    let mut imax: usize = 0;

    let mut k: isize = n as isize - 1;
    let ku = k as usize;
    dist[ku] = 0.0;
    zb[ku] = zs[ku];
    z[ku] = lam_search_center(zb[ku])?;
    let mut y = lam_residual(zb[ku], z[ku]);
    step[ku] = lam_sgn(y);

    while budget.take_step() {
        let kk = k as usize;
        let newdist = dist[kk] + y * y / d[kk];
        if newdist < maxdist {
            if k != 0 {
                k -= 1;
                let kk = k as usize;
                dist[kk] = newdist;
                let parent_residual = if zb[kk + 1].abs() >= LAMBDA_INTEGRAL_MAGNITUDE {
                    (z[kk + 1] - zb[kk + 1] as i128) as f64
                } else {
                    z[kk + 1] as f64 - zb[kk + 1]
                };
                for i in 0..=kk {
                    smat[kk + i * n] = smat[kk + 1 + i * n] + parent_residual * l[kk + 1 + i * n];
                }
                zb[kk] = zs[kk] + smat[kk + kk * n];
                z[kk] = lam_search_center(zb[kk])?;
                y = lam_residual(zb[kk], z[kk]);
                step[kk] = lam_sgn(y);
            } else {
                if nn < m {
                    if nn == 0 || newdist > s[imax] {
                        imax = nn;
                    }
                    for i in 0..n {
                        zn[i + nn * n] = z[i];
                    }
                    s[nn] = newdist;
                    nn += 1;
                } else {
                    if newdist < s[imax] {
                        for i in 0..n {
                            zn[i + imax * n] = z[i];
                        }
                        s[imax] = newdist;
                        imax = 0;
                        for i in 0..m {
                            if s[imax] < s[i] {
                                imax = i;
                            }
                        }
                    }
                    maxdist = s[imax];
                }
                z[0] = z[0].checked_add(step[0])?;
                y = lam_residual(zb[0], z[0]);
                step[0] = -step[0] - step[0].signum();
            }
        } else if k == n as isize - 1 {
            break;
        } else {
            k += 1;
            let kk = k as usize;
            z[kk] = z[kk].checked_add(step[kk])?;
            y = lam_residual(zb[kk], z[kk]);
            step[kk] = -step[kk] - step[kk].signum();
        }
    }

    if budget.exhausted() || nn < m {
        return None;
    }

    // Sort the m candidates by ascending residual (RTKLIB's selection sort).
    for i in 0..m.saturating_sub(1) {
        for j in (i + 1)..m {
            if s[i] < s[j] {
                continue;
            }
            s.swap(i, j);
            for k in 0..n {
                zn.swap(k + i * n, k + j * n);
            }
        }
    }
    Some((zn, s))
}

/// Modified-LAMBDA (mlambda) search using exact dyadic conditional centers and
/// residuals with certified, adaptively refined exact-rational distance
/// comparisons.
fn lam_search_exact(
    n: usize,
    m: usize,
    l: &[f64],
    d: &[f64],
    zs: &[Vec<f64>],
    maxdist_limit: f64,
    budget: &mut SearchBudget,
) -> Option<(Vec<i128>, Vec<f64>)> {
    let zs_dyadic: Vec<Dyadic> = zs.iter().cloned().map(Dyadic::from_expansion).collect();
    let mut maxdist = ExactDist::from_limit(maxdist_limit);
    let mut s = vec![ExactDist::zero(); m];
    let mut zn = vec![0_i128; n * m];
    let mut smat = vec![Dyadic::zero(); n * n];
    let mut dist = vec![ExactDist::zero(); n];
    let mut zb = vec![Dyadic::zero(); n];
    let mut z = vec![0_i128; n];
    let mut step = vec![0_i128; n];

    let mut nn: usize = 0;
    let mut imax: usize = 0;

    let mut k: isize = n as isize - 1;
    let ku = k as usize;
    dist[ku] = ExactDist::zero();
    zb[ku] = zs_dyadic[ku].clone();
    let mut y = zb[ku].clone();
    z[ku] = y.split_nearest_int()?;
    step[ku] = y.sign_step();

    while budget.take_step() {
        let kk = k as usize;
        let mut newdist = dist[kk].add_square_div(&y, d[kk]);
        if newdist.lt(&mut maxdist) {
            if k != 0 {
                k -= 1;
                let kk = k as usize;
                dist[kk] = newdist;
                // parent_residual = z[kk + 1] - zb[kk + 1] = -y.
                for i in 0..=kk {
                    let mut acc = smat[kk + 1 + i * n].clone();
                    acc.add_assign_neg_mul_f64(&y, l[kk + 1 + i * n]);
                    smat[kk + i * n] = acc;
                }
                zb[kk] = zs_dyadic[kk].clone();
                zb[kk].add_assign_dyadic(&smat[kk + kk * n]);
                y = zb[kk].clone();
                z[kk] = y.split_nearest_int()?;
                step[kk] = y.sign_step();
            } else {
                if nn < m {
                    if nn == 0 || newdist.gt(&mut s[imax]) {
                        imax = nn;
                    }
                    for i in 0..n {
                        zn[i + nn * n] = z[i];
                    }
                    s[nn] = newdist;
                    nn += 1;
                } else {
                    if newdist.lt(&mut s[imax]) {
                        for i in 0..n {
                            zn[i + imax * n] = z[i];
                        }
                        s[imax] = newdist;
                        imax = 0;
                        for i in 0..m {
                            if cmp_dist_slice_elems(&mut s, imax, i) == core::cmp::Ordering::Less {
                                imax = i;
                            }
                        }
                    }
                    maxdist = s[imax].clone();
                }
                z[0] = z[0].checked_add(step[0])?;
                y = zb[0].clone();
                y.sub_assign_i128(z[0]);
                step[0] = -step[0] - step[0].signum();
            }
        } else if k == n as isize - 1 {
            break;
        } else {
            k += 1;
            let kk = k as usize;
            z[kk] = z[kk].checked_add(step[kk])?;
            y = zb[kk].clone();
            y.sub_assign_i128(z[kk]);
            step[kk] = -step[kk] - step[kk].signum();
        }
    }

    if budget.exhausted() || nn < m {
        return None;
    }

    // Sort the m candidates by ascending residual, preserving visit order on ties.
    for i in 0..m.saturating_sub(1) {
        for j in (i + 1)..m {
            if cmp_dist_slice_elems(&mut s, i, j) != core::cmp::Ordering::Greater {
                continue;
            }
            s.swap(i, j);
            for k in 0..n {
                zn.swap(k + i * n, k + j * n);
            }
        }
    }
    let scores: Vec<f64> = s.into_iter().map(|dist| dist.to_f64()).collect();
    if scores.iter().any(|score| !score.is_finite()) {
        return None;
    }
    Some((zn, scores))
}

/// Integer least squares via RTKLIB's LAMBDA method.
///
/// The optimum and runner-up scores are the residuals accumulated in the
/// decorrelated search space. Tied candidates follow LAMBDA search order.
///
/// `ratio_threshold` is at least 1, or 0 to accept the best vector without a ratio
/// test. A value between them is refused.
pub fn lambda_ils_search(
    float_cycles: &[f64],
    covariance: &[Vec<f64>],
    ratio_threshold: f64,
) -> core::result::Result<IlsResult, IlsError> {
    lambda_ils_search_with_options(
        float_cycles,
        covariance,
        ratio_threshold,
        LambdaSearchOptions::default(),
    )
    .map_err(|error| match error {
        LambdaSearchError::IterationLimitExceeded { .. } => IlsError::SearchLimitExceeded,
        LambdaSearchError::Ils(error) => error,
    })
}

/// Integer least squares with a configurable, bounded LAMBDA search limit.
/// Returns [`LambdaSearchError::IterationLimitExceeded`] with the iteration limit when the
/// search is exhausted before both candidates are certified.
pub fn lambda_ils_search_with_options(
    float_cycles: &[f64],
    covariance: &[Vec<f64>],
    ratio_threshold: f64,
    options: LambdaSearchOptions,
) -> core::result::Result<IlsResult, LambdaSearchError> {
    validate_inputs(float_cycles, covariance)?;
    validate_covariance_geometry(covariance)?;
    validate_ratio_threshold(ratio_threshold)?;
    if !(1..=MAX_LAMBDA_SEARCH_ITERATIONS).contains(&options.iteration_limit) {
        return Err(IlsError::InvalidInput {
            field: "ils lambda iteration_limit",
            reason: "outside supported iteration range",
        }
        .into());
    }
    let mut budget = SearchBudget::new(options);
    let anchors = float_cycles
        .iter()
        .map(|&value| checked_integer_search_value(value.round()))
        .collect::<core::result::Result<Vec<_>, _>>()?;
    let n = float_cycles.len();
    let q = symmetrize(covariance);
    // LAMBDA uses LtDL; the inverse supplies the covariance diagnostic.
    let q_inv =
        symmetrize(&invert_matrix_first_tie_with_min_pivot(&q, 0.0).ok_or(IlsError::Singular)?);

    // Column-major copy of the symmetrized covariance for the RTKLIB port.
    let mut q_cm = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            q_cm[i + j * n] = q[i][j];
        }
    }

    let (mut l, mut d) = lam_ld(n, &q_cm).ok_or(IlsError::Singular)?;
    let mut z = {
        // Z = identity (column-major, exact integers).
        let mut e = vec![0_i128; n * n];
        for i in 0..n {
            e[i + i * n] = 1;
        }
        e
    };
    let LamReductionOutput {
        operations,
        in_rtklib_range,
    } = lam_reduction(n, &mut l, &mut d, &mut z)?;

    // Use RTKLIB's binary64 forward transform Zᵀ·a when Z, a and every partial
    // sum stay within the exact binary64 integer / unit-step range. Otherwise
    // shift to exact integer anchors and split Zᵀ·offsets into an exact i128
    // integer part and a fractional remainder in [-0.5, 0.5].
    let mut direct_zs = Vec::new();
    let mut use_exact_recovery = !in_rtklib_range
        || float_cycles
            .iter()
            .any(|value| !value.is_finite() || value.abs() >= LAMBDA_UNIT_STEP_LIMIT);
    if !use_exact_recovery {
        direct_zs.reserve(n);
        for column in z.chunks_exact(n) {
            let mut acc = 0.0_f64;
            for (&weight, &value) in column.iter().zip(float_cycles) {
                let term = (weight as f64) * value;
                acc += term;
                if !term.is_finite()
                    || term.abs() >= LAMBDA_UNIT_STEP_LIMIT
                    || !acc.is_finite()
                    || acc.abs() >= LAMBDA_UNIT_STEP_LIMIT
                {
                    use_exact_recovery = true;
                    break;
                }
            }
            if use_exact_recovery {
                break;
            }
            direct_zs.push(acc);
        }
    }

    // Best + runner-up, for the ratio test.
    let m = 2usize;
    let (mut candidates, scores, zs_int) = if use_exact_recovery {
        let offsets: Vec<f64> = float_cycles
            .iter()
            .zip(&anchors)
            .map(|(&value, &anchor)| value - anchor as f64)
            .collect();
        let mut zs_int = Vec::with_capacity(n);
        let mut zs_exp = Vec::with_capacity(n);
        for column in z.chunks_exact(n) {
            let (int_part, frac_exp) = split_dot_i128_offsets_expansion(column, &offsets)?;
            zs_int.push(int_part);
            zs_exp.push(frac_exp);
        }
        let (candidates, scores) =
            lam_search_exact(n, m, &l, &d, &zs_exp, LAMBDA_INITIAL_DISTANCE, &mut budget)
                .or_else(|| lam_search_exact(n, m, &l, &d, &zs_exp, f64::INFINITY, &mut budget))
                .ok_or_else(|| budget.error())?;
        (candidates, scores, Some(zs_int))
    } else {
        let (candidates, scores) = lam_search_rtklib(
            n,
            m,
            &l,
            &d,
            &direct_zs,
            LAMBDA_INITIAL_DISTANCE,
            &mut budget,
        )
        .or_else(|| lam_search_rtklib(n, m, &l, &d, &direct_zs, f64::INFINITY, &mut budget))
        .ok_or_else(|| budget.error())?;
        (candidates, scores, None)
    };

    let fixed = &mut candidates[..n];
    if let Some(zs_int) = zs_int {
        for (slot, offset) in fixed.iter_mut().zip(zs_int) {
            *slot = slot
                .checked_add(offset)
                .ok_or_else(decorrelation_range_error)?;
        }
    }
    for operation in operations.into_iter().rev() {
        match operation {
            LamReduction::Gauss { i, j, mu } => {
                fixed[j] = mu
                    .checked_mul(fixed[i])
                    .and_then(|offset| fixed[j].checked_add(offset))
                    .ok_or_else(decorrelation_range_error)?;
            }
            LamReduction::Swap(j) => fixed.swap(j, j + 1),
        }
    }
    let fixed = fixed
        .iter()
        .zip(anchors)
        .map(|(&value, anchor)| {
            let anchor = if use_exact_recovery {
                i128::from(anchor)
            } else {
                0
            };
            value
                .checked_add(anchor)
                .and_then(|value| i64::try_from(value).ok())
                .ok_or(IlsError::InvalidInput {
                    field: "ils float_cycles",
                    reason: "outside integer search range",
                })
        })
        .collect::<core::result::Result<Vec<_>, _>>()?;

    let best_score = scores[0];
    let second_best_score = Some(scores[1]);
    let ratio = integer_ratio(best_score, second_best_score);

    Ok(IlsResult {
        fixed,
        fixed_status: ratio_pass(ratio, ratio_threshold),
        ratio,
        best_score,
        second_best_score,
        // LAMBDA does not enumerate a box; report the number of candidate vectors.
        candidates_evaluated: m,
        covariance: q,
        covariance_inverse: q_inv,
    })
}

/// RTKLIB `lambda`'s `LD` factorization, `reduction` and two-candidate `search` on
/// a column-major covariance, of which `LD` reads the lower triangle: the integer
/// transformation `Z` and the two candidates `E` in its space, both column-major,
/// and the two residuals. RTKLIB then forms its candidates as `Z' \ E` with
/// `solve`. `None` where `LD` or the search fails, or where `Z`, the transformed
/// float ambiguities or their partial sums leave the range in which RTKLIB's
/// binary64 arithmetic is exact.
pub(crate) fn rtklib_lambda_decorrelated(
    float_cycles: &[f64],
    q_cm: &[f64],
) -> Option<(Vec<i128>, Vec<i128>, [f64; 2])> {
    let n = float_cycles.len();
    if n == 0 || q_cm.len() != n * n {
        return None;
    }
    let (mut l, mut d) = lam_ld(n, q_cm)?;
    let mut z = vec![0_i128; n * n];
    for i in 0..n {
        z[i + i * n] = 1;
    }
    let output = lam_reduction(n, &mut l, &mut d, &mut z).ok()?;
    if !output.in_rtklib_range {
        return None;
    }
    let mut zs = Vec::with_capacity(n);
    for column in z.chunks_exact(n) {
        let mut acc = 0.0_f64;
        for (&weight, &value) in column.iter().zip(float_cycles) {
            let term = (weight as f64) * value;
            acc += term;
            if !term.is_finite()
                || term.abs() >= LAMBDA_UNIT_STEP_LIMIT
                || !acc.is_finite()
                || acc.abs() >= LAMBDA_UNIT_STEP_LIMIT
            {
                return None;
            }
        }
        zs.push(acc);
    }
    let mut budget = SearchBudget::new(LambdaSearchOptions::default());
    let (candidates, scores) =
        lam_search_rtklib(n, 2, &l, &d, &zs, LAMBDA_INITIAL_DISTANCE, &mut budget)
            .or_else(|| lam_search_rtklib(n, 2, &l, &d, &zs, f64::INFINITY, &mut budget))?;
    Some((z, candidates, [scores[0], scores[1]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lambda_recovers_large_ambiguity_search() {
        const N: usize = 16;
        let float = vec![31.0 / 64.0; N];
        let mut covariance = vec![vec![0.0; N]; N];
        for (i, row) in covariance.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        // For identity covariance the exact score is a sum of independent
        // squares. Each coordinate is uniquely minimized at zero. Changing
        // exactly one to one increases the score by (33² - 31²)/64².
        // Changing any other integer or two coordinates increases it further.
        let best = N as f64 * 961.0 / 4096.0;
        let second = best + 128.0 / 4096.0;
        let previous_limit = LambdaSearchOptions {
            iteration_limit: 10_000,
        };
        assert_eq!(
            lambda_ils_search_with_options(&float, &covariance, 3.0, previous_limit),
            Err(LambdaSearchError::IterationLimitExceeded { limit: 10_000 })
        );
        let result = lambda_ils_search(&float, &covariance, 3.0).unwrap();
        assert_eq!(result.fixed, vec![0; N]);
        assert_eq!(result.best_score.to_bits(), best.to_bits());
        assert_eq!(
            result.second_best_score.unwrap().to_bits(),
            second.to_bits()
        );

        // This anchor forces the exact-integer recovery path. It must honor
        // the same configured cap as the binary64 search.
        let exact = [9_007_199_254_740_992.0, 31.0 / 64.0];
        let unit = [vec![1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(
            lambda_ils_search_with_options(
                &exact,
                &unit,
                3.0,
                LambdaSearchOptions { iteration_limit: 1 }
            ),
            Err(LambdaSearchError::IterationLimitExceeded { limit: 1 })
        );
        for invalid in [0, MAX_LAMBDA_SEARCH_ITERATIONS + 1] {
            assert!(matches!(
                lambda_ils_search_with_options(
                    &float,
                    &covariance,
                    3.0,
                    LambdaSearchOptions {
                        iteration_limit: invalid
                    }
                ),
                Err(LambdaSearchError::Ils(IlsError::InvalidInput {
                    field: "ils lambda iteration_limit",
                    ..
                }))
            ));
        }
    }

    #[test]
    fn lambda_default_limit_preserves_search_error() {
        let n = 24;
        let float = vec![31.0 / 64.0; n];
        let mut covariance = vec![vec![0.0; n]; n];
        for (i, row) in covariance.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        assert_eq!(
            lambda_ils_search(&float, &covariance, 3.0),
            Err(IlsError::SearchLimitExceeded)
        );
    }

    #[test]
    fn bounded_search_reports_first_tie_inverse_bits() {
        let float = vec![0.1, -0.2];
        let cov = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
        let result = bounded_ils_search(&float, &cov, 1, 9, 3.0).unwrap();

        assert_eq!(
            result.covariance_inverse[0][0].to_bits(),
            0x3fd1745d1745d174
        );
        assert_eq!(
            result.covariance_inverse[0][1].to_bits(),
            0xbfb745d1745d1746
        );
        assert_eq!(
            result.covariance_inverse[1][0].to_bits(),
            0xbfb745d1745d1746
        );
        assert_eq!(
            result.covariance_inverse[1][1].to_bits(),
            0x3fd745d1745d1746
        );
    }

    #[test]
    fn fixes_a_well_separated_lattice_point() {
        // Float ambiguities very close to integers, tight diagonal covariance:
        // the nearest lattice point dominates and the ratio test passes.
        let float = vec![3.02, -1.98, 5.01];
        let cov = vec![
            vec![0.01, 0.0, 0.0],
            vec![0.0, 0.01, 0.0],
            vec![0.0, 0.0, 0.01],
        ];
        let r = bounded_ils_search(&float, &cov, 1, 200_000, 3.0).unwrap();
        assert_eq!(r.fixed, vec![3, -2, 5]);
        assert!(r.fixed_status);
        assert!(r.ratio > 3.0);
        assert_eq!(r.candidates_evaluated, 27); // 3^3
    }

    #[test]
    fn refuses_an_ambiguous_lattice() {
        // Half-integer floats: nearest points are equidistant -> low ratio.
        let float = vec![0.5, 0.5];
        let cov = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let r = bounded_ils_search(&float, &cov, 1, 200_000, 3.0).unwrap();
        assert!(!r.fixed_status);
        assert!(r.ratio < 3.0);
    }

    #[test]
    fn a_radius_no_memory_holds_is_refused_under_every_limit() {
        for radius in [1_i64 << 34, i64::MAX / 4] {
            assert_eq!(
                bounded_ils_search(&[0.3], &[vec![0.01]], radius, usize::MAX, 3.0),
                Err(IlsError::InvalidInput {
                    field: "ils radius",
                    reason: "too many samples",
                }),
                "{radius}"
            );
        }
    }

    #[test]
    fn default_candidate_limit_admits_eleven_ambiguities_at_radius_one() {
        assert_eq!(
            ensure_candidate_limit(11, 1, DEFAULT_CANDIDATE_LIMIT),
            Ok(())
        );
        assert!(matches!(
            ensure_candidate_limit(12, 1, DEFAULT_CANDIDATE_LIMIT),
            Err(IlsError::TooManyCandidates { limit: 200_000, .. })
        ));
    }

    #[test]
    fn errors_when_the_lattice_exceeds_the_candidate_limit() {
        let float = vec![0.0, 0.0, 0.0];
        let cov = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        // 3^3 = 27 lattice points, limit 10 -> error.
        assert_eq!(
            bounded_ils_search(&float, &cov, 1, 10, 3.0),
            Err(IlsError::TooManyCandidates {
                evaluated: 27,
                limit: 10
            })
        );
    }

    #[test]
    fn rejects_pathological_lattice_before_allocating_ranges() {
        let float = vec![0.0, 0.0];
        let cov = vec![vec![1.0, 0.0], vec![0.0, 1.0]];

        let err = bounded_ils_search(&float, &cov, 1_000_000_000, 100, 3.0)
            .expect_err("over-limit lattice must be rejected before range allocation");
        assert!(matches!(
            err,
            IlsError::TooManyCandidates {
                evaluated,
                limit: 100
            } if evaluated > 100
        ));

        let normal = bounded_ils_search(&float, &cov, 1, 9, 3.0)
            .expect("within-limit lattice should still enumerate normally");
        assert_eq!(normal.fixed, vec![0, 0]);
        assert_eq!(normal.candidates_evaluated, 9);
    }

    #[test]
    fn rejects_search_values_outside_i64_domain() {
        let cov = vec![vec![1.0]];
        let expected = Err(IlsError::InvalidInput {
            field: "ils float_cycles",
            reason: "outside integer search range",
        });

        assert_eq!(bounded_ils_search(&[f64::MAX], &cov, 1, 3, 3.0), expected);
        assert_eq!(
            bounded_ils_search(&[i64::MAX as f64], &cov, 1, 3, 3.0),
            expected
        );
        assert_eq!(
            bounded_ils_search(&[i64::MIN as f64], &cov, 1, 3, 3.0),
            expected
        );

        assert_eq!(lambda_ils_search(&[f64::MAX], &cov, 3.0), expected);
        assert_eq!(lambda_ils_search(&[-f64::MAX], &cov, 3.0), expected);
        assert_eq!(lambda_ils_search(&[i64::MAX as f64], &cov, 3.0), expected);
    }

    #[test]
    fn rejects_ci_lambda_crash_outside_integer_domain() {
        let float_cycles = [1.382_418_547_873_630_5e306, 1.382_417_208_487_871_5e306];
        let covariance = vec![
            vec![1.382_418_547_873_630_5e306, 1.382_417_208_487_871_5e306],
            vec![1.382_417_208_487_871_5e306, 1.382_417_208_487_871_5e306],
        ];

        assert_eq!(
            lambda_ils_search(&float_cycles, &covariance, 1.382_417_208_487_871_5e306),
            Err(IlsError::InvalidInput {
                field: "ils float_cycles",
                reason: "outside integer search range",
            })
        );
    }

    #[test]
    fn lambda_agrees_with_box_search_in_regime() {
        // Weakly-correlated, ILS optimum near rounding: both kernels must agree.
        let a = vec![0.30, -0.40, 1.20];
        let q = vec![
            vec![0.50, 0.10, 0.05],
            vec![0.10, 0.50, 0.10],
            vec![0.05, 0.10, 0.50],
        ];
        let lam = lambda_ils_search(&a, &q, 3.0).unwrap();
        let box_ = bounded_ils_search(&a, &q, 1, 200_000, 3.0).unwrap();
        assert_eq!(lam.fixed, box_.fixed);
    }

    // --- input validation (both kernels reject malformed inputs cleanly) -----

    #[test]
    fn rejects_undersized_covariance() {
        // 2 ambiguities, 1x1 covariance - would index out of bounds without the guard.
        let a = vec![0.1, 0.2];
        let q = vec![vec![1.0]];
        assert_eq!(
            bounded_ils_search(&a, &q, 1, 200_000, 3.0),
            Err(IlsError::InvalidDimensions { n: 2, rows: 1 })
        );
        assert_eq!(
            lambda_ils_search(&a, &q, 3.0),
            Err(IlsError::InvalidDimensions { n: 2, rows: 1 })
        );
    }

    #[test]
    fn rejects_oversized_covariance() {
        // 1 ambiguity, 2x2 covariance - would silently use a submatrix.
        let a = vec![0.1];
        let q = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(
            bounded_ils_search(&a, &q, 1, 200_000, 3.0),
            Err(IlsError::InvalidDimensions { n: 1, rows: 2 })
        );
        assert_eq!(
            lambda_ils_search(&a, &q, 3.0),
            Err(IlsError::InvalidDimensions { n: 1, rows: 2 })
        );
    }

    #[test]
    fn rejects_ragged_covariance() {
        // Square row count but a row of the wrong width.
        let a = vec![0.1, 0.2];
        let q = vec![vec![1.0, 0.0], vec![0.0]];
        assert_eq!(
            bounded_ils_search(&a, &q, 1, 200_000, 3.0),
            Err(IlsError::InvalidDimensions { n: 2, rows: 1 })
        );
        assert_eq!(
            lambda_ils_search(&a, &q, 3.0),
            Err(IlsError::InvalidDimensions { n: 2, rows: 1 })
        );
    }

    #[test]
    fn bounded_search_rejects_invalid_covariance_geometry() {
        let a = vec![0.1, 0.2];
        let expected = Err(IlsError::InvalidInput {
            field: "ils covariance",
            reason: "not positive",
        });

        let negative_variance = vec![vec![-1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(
            bounded_ils_search(&a, &negative_variance, 1, 200_000, 3.0),
            expected
        );

        let asymmetric = vec![vec![1.0, 0.5], vec![0.4, 1.0]];
        assert_eq!(
            bounded_ils_search(&a, &asymmetric, 1, 200_000, 3.0),
            expected
        );

        let indefinite = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        assert_eq!(
            bounded_ils_search(&a, &indefinite, 1, 200_000, 3.0),
            expected
        );
    }

    #[test]
    fn lambda_search_rejects_invalid_covariance_geometry() {
        let a = vec![0.1, 0.2];
        let expected = Err(IlsError::InvalidInput {
            field: "ils covariance",
            reason: "not positive",
        });

        let negative_variance = vec![vec![-1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(lambda_ils_search(&a, &negative_variance, 3.0), expected);

        let asymmetric = vec![vec![1.0, 0.5], vec![0.4, 1.0]];
        assert_eq!(lambda_ils_search(&a, &asymmetric, 3.0), expected);

        let indefinite = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
        assert_eq!(lambda_ils_search(&a, &indefinite, 3.0), expected);
    }

    #[test]
    fn rejects_empty_input() {
        let a: Vec<f64> = vec![];
        let q: Vec<Vec<f64>> = vec![];
        assert_eq!(
            bounded_ils_search(&a, &q, 1, 200_000, 3.0),
            Err(IlsError::InvalidDimensions { n: 0, rows: 0 })
        );
        assert_eq!(
            lambda_ils_search(&a, &q, 3.0),
            Err(IlsError::InvalidDimensions { n: 0, rows: 0 })
        );
    }

    #[test]
    fn rejects_non_finite_input() {
        let q = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert_eq!(
            bounded_ils_search(&[f64::NAN, 0.2], &q, 1, 200_000, 3.0),
            Err(IlsError::NonFinite)
        );
        let q_inf = vec![vec![f64::INFINITY, 0.0], vec![0.0, 1.0]];
        assert_eq!(
            lambda_ils_search(&[0.1, 0.2], &q_inf, 3.0),
            Err(IlsError::NonFinite)
        );
    }

    #[test]
    fn rejects_invalid_ratio_thresholds() {
        let a = vec![0.1, 0.2];
        let q = vec![vec![1.0, 0.0], vec![0.0, 1.0]];

        for (threshold, reason) in [
            (-1.0, "negative"),
            (f64::NAN, "not finite"),
            (f64::INFINITY, "not finite"),
        ] {
            let expected = Err(IlsError::InvalidInput {
                field: ILS_RATIO_THRESHOLD_FIELD,
                reason,
            });
            assert_eq!(bounded_ils_search(&a, &q, 1, 200_000, threshold), expected);
            assert_eq!(lambda_ils_search(&a, &q, threshold), expected);
        }
        // Between 0, which turns the test off, and 1 a threshold tests nothing.
        for threshold in [f64::MIN_POSITIVE, 0.5, 1.0_f64.next_down()] {
            let refused = |result: Result<IlsResult, IlsError>| {
                matches!(
                    result,
                    Err(IlsError::InvalidInput {
                        field: ILS_RATIO_THRESHOLD_FIELD,
                        ..
                    })
                )
            };
            assert!(refused(bounded_ils_search(&a, &q, 1, 200_000, threshold)));
            assert!(refused(lambda_ils_search(&a, &q, threshold)));
        }
        for threshold in [0.0, 1.0] {
            assert!(bounded_ils_search(&a, &q, 1, 200_000, threshold).is_ok());
            let found = lambda_ils_search(&a, &q, threshold).expect("a threshold");
            assert!(found.fixed_status, "{threshold}");
        }
    }

    #[test]
    fn exact_integer_fix_reports_finite_saturated_ratio() {
        let a = vec![1.0];
        let q = vec![vec![1.0]];

        let bounded = bounded_ils_search(&a, &q, 1, 3, 3.0).unwrap();
        assert_eq!(bounded.best_score, 0.0);
        assert_eq!(bounded.second_best_score, Some(1.0));
        assert_eq!(bounded.ratio, f64::MAX);
        assert!(bounded.ratio.is_finite());
        assert!(bounded.fixed_status);

        let lambda = lambda_ils_search(&a, &q, 3.0).unwrap();
        assert_eq!(lambda.best_score, 0.0);
        assert_eq!(lambda.second_best_score, Some(1.0));
        assert_eq!(lambda.ratio, f64::MAX);
        assert!(lambda.ratio.is_finite());
        assert!(lambda.fixed_status);
    }

    #[test]
    fn overflowing_ratio_saturates_to_largest_finite() {
        // A best score near the bottom of the binary64 range against a runner-up
        // near one: the quotient exceeds f64::MAX.
        let a = vec![1.0e-155];
        let q = vec![vec![1.0]];
        let tiny = (1.0e-155_f64 * 1.0) * 1.0e-155;
        assert!(tiny > 0.0 && (1.0 / tiny).is_infinite());

        let bounded = bounded_ils_search(&a, &q, 1, 3, 3.0).unwrap();
        assert_eq!(bounded.fixed, [0]);
        assert_eq!(bounded.best_score.to_bits(), tiny.to_bits());
        assert_eq!(bounded.second_best_score, Some(1.0));
        assert_eq!(bounded.ratio.to_bits(), f64::MAX.to_bits());
        assert!(bounded.fixed_status);

        let lambda = lambda_ils_search(&a, &q, 3.0).unwrap();
        assert_eq!(lambda.fixed, [0]);
        assert!(lambda.best_score > 0.0);
        assert_eq!(lambda.second_best_score, Some(1.0));
        assert_eq!(lambda.ratio.to_bits(), f64::MAX.to_bits());
        assert!(lambda.fixed_status);

        // Scheduled fuzzing input: ambiguity and variance both 0x1f1f1f1f1f1f1f1f,
        // below the bounded solver's pivot threshold but positive for LAMBDA.
        let value = f64::from_bits(0x1f1f_1f1f_1f1f_1f1f);
        assert_eq!(
            bounded_ils_search(&[value], &[vec![value]], 1, 3, 0.0),
            Err(IlsError::Singular)
        );
        let fuzzed = lambda_ils_search(&[value], &[vec![value]], 0.0).unwrap();
        assert_eq!(fuzzed.fixed, [0]);
        let best = fuzzed.best_score;
        let second = fuzzed.second_best_score.unwrap();
        assert!(best > 0.0 && second.is_finite() && (second / best).is_infinite());
        assert_eq!(fuzzed.ratio.to_bits(), f64::MAX.to_bits());
        assert!(fuzzed.fixed_status);
    }

    #[test]
    fn negative_overflowing_ratio_keeps_its_sign() {
        assert_eq!(
            integer_ratio(-1.0e-300, Some(1.0e300)).to_bits(),
            (-f64::MAX).to_bits()
        );
        assert!(!ratio_pass(integer_ratio(-1.0e-300, Some(1.0e300)), 0.0));
        assert_eq!(
            integer_ratio(1.0e-300, Some(1.0e300)).to_bits(),
            f64::MAX.to_bits()
        );
        assert_eq!(integer_ratio(2.0, Some(6.0)).to_bits(), 3.0_f64.to_bits());
    }

    #[test]
    fn lambda_score_identifies_large_integer_candidates() {
        for ambiguity in [
            4_503_599_627_370_497.0,
            9_007_199_254_740_996.0,
            -9_007_199_254_740_996.0,
            i64::MIN as f64,
        ] {
            let result = lambda_ils_search(&[ambiguity], &[vec![1.0]], 3.0).unwrap();
            assert_eq!(result.fixed, [ambiguity as i64]);
            assert_eq!(result.best_score.to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                result.second_best_score.map(f64::to_bits),
                Some(1.0_f64.to_bits())
            );
        }

        // Odd integer at 2^52 + 1 alongside an ambiguous half-integer: starting
        // at the exact integer keeps both tied optima instead of pruning one.
        let odd_large = 4_503_599_627_370_497.0;
        let tied =
            lambda_ils_search(&[odd_large, 0.5], &[vec![1.0, 0.0], vec![0.0, 1.0]], 3.0).unwrap();
        assert_eq!(tied.fixed[0], odd_large as i64);
        assert_eq!(tied.best_score.to_bits(), 0.25_f64.to_bits());
        assert_eq!(
            tied.second_best_score.map(f64::to_bits),
            Some(0.25_f64.to_bits())
        );
        assert_eq!(tied.ratio.to_bits(), 1.0_f64.to_bits());
        assert!(!tied.fixed_status);

        // High-dimensional exact odd integers above 2^52 must center at zero
        // residual immediately rather than exhausting the search loop.
        let dim = 20;
        let a_many = vec![odd_large; dim];
        let mut q_eye = vec![vec![0.0; dim]; dim];
        for (i, row) in q_eye.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        let many = lambda_ils_search(&a_many, &q_eye, 3.0).unwrap();
        assert_eq!(many.fixed, vec![odd_large as i64; dim]);
        assert_eq!(many.best_score.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            many.second_best_score.map(f64::to_bits),
            Some(1.0_f64.to_bits())
        );
    }

    #[test]
    fn lambda_back_transform_preserves_nonrepresentable_integer() {
        let anchor = 9_007_199_254_740_996_i64;
        let result = lambda_ils_search(
            &[anchor as f64, 0.375],
            &[vec![5.0, 2.0], vec![2.0, 1.0]],
            3.0,
        )
        .unwrap();
        // The decorrelated residual is (x - 2y, y). The candidates are
        // (anchor - 1, 0) and (anchor + 1, 1), in ascending score order.
        assert_eq!(result.fixed, [anchor - 1, 0]);
        assert_eq!(result.best_score.to_bits(), 0.203_125_f64.to_bits());
        assert_eq!(
            result.second_best_score.map(f64::to_bits),
            Some(0.453_125_f64.to_bits())
        );
    }

    #[test]
    fn lambda_search_completes_beyond_initial_distance() {
        let variance = 1.0e-100;
        let result = lambda_ils_search(&[0.25], &[vec![variance]], 3.0).unwrap();

        assert_eq!(result.fixed, [0]);
        assert_eq!(result.best_score.to_bits(), (0.0625 / variance).to_bits());
        assert_eq!(
            result.second_best_score.unwrap().to_bits(),
            (0.5625 / variance).to_bits()
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn symmetrized_covariance_recovers_when_entry_sum_overflows() {
        // Q = 2^1023 I, so Q + Qᵀ overflows before halving. Every product in
        // both scores is a power of two times a small integer, far above the
        // smallest subnormal, so each score is exact:
        // best (0, 0): (0.25² + 0.25²) 2^-1023 = 2^-1026,
        // runner-up (1, 0) or (0, -1): (0.75² + 0.25²) 2^-1023 = 5 · 2^-1026.
        let scale = 2.0_f64.powi(1023);
        let a = [0.25, -0.25];
        let q = vec![vec![scale, 0.0], vec![0.0, scale]];
        let best = 2.0_f64.powi(-513) * 2.0_f64.powi(-513);
        let second = 5.0 * best;

        let bounded = bounded_ils_search(&a, &q, 1, 9, 3.0).unwrap();
        let lambda = lambda_ils_search(&a, &q, 3.0).unwrap();
        for result in [bounded, lambda] {
            assert_eq!(result.fixed, [0, 0]);
            assert_eq!(result.best_score.to_bits(), best.to_bits());
            assert_eq!(
                result.second_best_score.map(f64::to_bits),
                Some(second.to_bits())
            );
            assert_eq!(result.ratio.to_bits(), 5.0_f64.to_bits());
            assert!(result.fixed_status);
        }
    }

    #[test]
    fn valid_ratio_threshold_still_controls_fix_status() {
        let a = vec![3.02, -1.98, 5.01];
        let q = vec![
            vec![0.01, 0.0, 0.0],
            vec![0.0, 0.01, 0.0],
            vec![0.0, 0.0, 0.01],
        ];

        let bounded_fixed = bounded_ils_search(&a, &q, 1, 200_000, 3.0).unwrap();
        let bounded_held = bounded_ils_search(&a, &q, 1, 200_000, 1.0e12).unwrap();
        assert!(bounded_fixed.fixed_status);
        assert!(!bounded_held.fixed_status);
        assert_eq!(bounded_fixed.fixed, bounded_held.fixed);

        let lambda_fixed = lambda_ils_search(&a, &q, 3.0).unwrap();
        let lambda_held = lambda_ils_search(&a, &q, 1.0e12).unwrap();
        assert!(lambda_fixed.fixed_status);
        assert!(!lambda_held.fixed_status);
        assert_eq!(lambda_fixed.fixed, lambda_held.fixed);
    }

    fn ltdl_covariance(l: &[&[f64]], d: &[f64]) -> Vec<Vec<f64>> {
        let n = d.len();
        let mut q = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0;
                for k in 0..n {
                    sum += l[k][i] * d[k] * l[k][j];
                }
                q[i][j] = sum;
            }
        }
        q
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn lambda_decorrelation_preserves_large_gauss_multiplier() {
        let q63 = vec![
            vec![2.0, 2.0_f64.powi(-63)],
            vec![2.0_f64.powi(-63), 2.0_f64.powi(-126)],
        ];
        let large = 4_503_599_627_370_497.0;

        for value in [large, -large] {
            let result = lambda_ils_search(&[0.0, value], &q63, 3.0).unwrap();
            assert_eq!(result.fixed, [0, value as i64]);
            assert_eq!(result.best_score.to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                result.second_best_score.map(f64::to_bits),
                Some(1.0_f64.to_bits())
            );
            assert_eq!(result.ratio.to_bits(), f64::MAX.to_bits());
            assert!(result.fixed_status);
        }

        let frac = lambda_ils_search(&[0.0, 0.75], &q63, 3.0).unwrap();
        assert_eq!(frac.fixed, [1_i64 << 61, 1]);
        assert_eq!(frac.best_score.to_bits(), 2.0_f64.powi(122).to_bits());

        let q70 = vec![
            vec![2.0, 2.0_f64.powi(-70)],
            vec![2.0_f64.powi(-70), 2.0_f64.powi(-140)],
        ];
        let result70 = lambda_ils_search(&[0.0, large], &q70, 3.0).unwrap();
        assert_eq!(result70.fixed, [0, large as i64]);
        assert_eq!(result70.best_score.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            result70.second_best_score.map(f64::to_bits),
            Some(1.0_f64.to_bits())
        );

        assert_eq!(
            lambda_ils_search(&[0.0, 0.25], &q70, 3.0),
            Err(IlsError::InvalidInput {
                field: "ils float_cycles",
                reason: "outside integer search range",
            })
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn lambda_decorrelation_preserves_z_entries_beyond_f64_integer_precision() {
        let large = 4_503_599_627_370_497.0;
        let l30: [&[f64]; 3] = [
            &[1.0, 0.0, 0.0],
            &[2.0_f64.powi(30), 1.0, 0.0],
            &[64.0, 2.0_f64.powi(30), 1.0],
        ];
        let q30 = ltdl_covariance(&l30, &[1.0, 2.0_f64.powi(-60), 2.0_f64.powi(-116)]);

        let exact = lambda_ils_search(&[0.0, 0.0, large], &q30, 3.0).unwrap();
        assert_eq!(exact.fixed, [0, 0, large as i64]);
        assert_eq!(exact.best_score.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            exact.second_best_score.map(f64::to_bits),
            Some(1.0_f64.to_bits())
        );
        assert_eq!(exact.ratio.to_bits(), f64::MAX.to_bits());
        assert!(exact.fixed_status);

        let frac = lambda_ils_search(&[0.0, 0.0, 0.75], &q30, 3.0).unwrap();
        assert_eq!(frac.fixed, [16, 268_435_456, 1]);
        assert_eq!(frac.best_score.to_bits(), 2.0_f64.powi(112).to_bits());

        let q30_sep = ltdl_covariance(
            &l30,
            &[2.0_f64.powi(-40), 2.0_f64.powi(-60), 2.0_f64.powi(-76)],
        );
        let sep = lambda_ils_search(&[0.0, 0.0, 0.75], &q30_sep, 3.0).unwrap();
        assert_eq!(sep.fixed, [16, 268_435_456, 1]);
        assert_eq!(sep.best_score.to_bits(), 2.0_f64.powi(72).to_bits());
        assert_eq!(
            sep.second_best_score.map(f64::to_bits),
            Some((2.0_f64.powi(72) + 2.0_f64.powi(40)).to_bits())
        );

        let l27: [&[f64]; 3] = [
            &[1.0, 0.0, 0.0],
            &[2.0_f64.powi(27), 1.0, 0.0],
            &[1.0, 2.0_f64.powi(27), 1.0],
        ];
        let q27 = ltdl_covariance(&l27, &[1.0, 2.0_f64.powi(-54), 2.0_f64.powi(-104)]);
        let exact27 = lambda_ils_search(&[0.0, 0.0, large], &q27, 3.0).unwrap();
        assert_eq!(exact27.fixed, [0, 0, large as i64]);
        assert_eq!(exact27.best_score.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            exact27.second_best_score.map(f64::to_bits),
            Some(1.0_f64.to_bits())
        );

        // Exercises column permutation (D[0] < D[1]) alongside |Z| > 2^53
        // (Z[2, 1] = 2^54 - 1 after swap) and nonzero fractional offset.
        let l_swap: [&[f64]; 3] = [
            &[1.0, 0.0, 0.0],
            &[2.0_f64.powi(25), 1.0, 0.0],
            &[1.0, 2.0_f64.powi(29), 1.0],
        ];
        let q_swap = ltdl_covariance(&l_swap, &[0.5, 1.0, 2.0_f64.powi(-50)]);
        let swapped = lambda_ils_search(&[0.0, 0.0, 0.75], &q_swap, 3.0).unwrap();
        assert_eq!(swapped.fixed, [0, 1_i64 << 27, 1]);
        assert_eq!(
            swapped.best_score.to_bits(),
            (2.0_f64.powi(46) + 0.125).to_bits()
        );
        assert_eq!(
            swapped.second_best_score.map(f64::to_bits),
            Some((2.0_f64.powi(46) + 1.125).to_bits())
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn lambda_decorrelation_rejects_unrepresentable_integer_transforms() {
        let expected = Err(IlsError::InvalidInput {
            field: "ils covariance",
            reason: "outside integer decorrelation range",
        });

        let q130 = vec![
            vec![2.0, 2.0_f64.powi(-130)],
            vec![2.0_f64.powi(-130), 2.0_f64.powi(-260)],
        ];
        assert_eq!(lambda_ils_search(&[0.0, 0.0], &q130, 3.0), expected);

        let step = 2.0_f64.powi(45);
        let l45: [&[f64]; 4] = [
            &[1.0, 0.0, 0.0, 0.0],
            &[step, 1.0, 0.0, 0.0],
            &[0.0, step, 1.0, 0.0],
            &[0.0, 0.0, step, 1.0],
        ];
        let q45 = ltdl_covariance(
            &l45,
            &[
                1.0,
                2.0_f64.powi(-90),
                2.0_f64.powi(-180),
                2.0_f64.powi(-270),
            ],
        );
        assert_eq!(
            lambda_ils_search(&[0.0, 0.0, 0.0, 0.0], &q45, 3.0),
            expected
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn split_dot_preserves_exact_cancellation_and_subnormals() {
        let (q_half, r_half) = split_dot_i128_offsets(&[1], &[0.5]).unwrap();
        assert_eq!(q_half, 0);
        assert_eq!(r_half.to_bits(), 0.5_f64.to_bits());

        let (q_neg_half, r_neg_half) = split_dot_i128_offsets(&[1], &[-0.5]).unwrap();
        assert_eq!(q_neg_half, 0);
        assert_eq!(r_neg_half.to_bits(), (-0.5_f64).to_bits());

        let (q_cancel, r_cancel) =
            split_dot_i128_offsets(&[(1_i128 << 60) + 1, -(1_i128 << 60)], &[0.25, 0.25]).unwrap();
        assert_eq!(q_cancel, 0);
        assert_eq!(r_cancel.to_bits(), 0.25_f64.to_bits());

        let (q_dyadic, r_dyadic) = split_dot_i128_offsets(
            &[1_i128 << 60, 1_i128 << 60, 1_i128 << 60],
            &[0.1, 0.2, -0.3],
        )
        .unwrap();
        assert_eq!(q_dyadic, 32);
        assert_eq!(r_dyadic.to_bits(), 0.0_f64.to_bits());

        let tiny = f64::from_bits(1);
        let (q_sub, r_sub) = split_dot_i128_offsets(&[3], &[tiny]).unwrap();
        assert_eq!(q_sub, 0);
        assert_eq!(r_sub.to_bits(), f64::from_bits(3).to_bits());

        let (q_sub_cancel, r_sub_cancel) = split_dot_i128_offsets(
            &[(1_i128 << 60) + (1_i128 << 5) + 1, -1, -1],
            &[2.0_f64.powi(-6) + 2.0_f64.powi(-58), 0.5, 2.0_f64.powi(-6)],
        )
        .unwrap();
        assert_eq!(q_sub_cancel, (1_i128 << 54) + 4);
        assert_eq!(
            r_sub_cancel.to_bits(),
            (2.0_f64.powi(-53) + 2.0_f64.powi(-58)).to_bits()
        );

        let (q_near_one, r_near_one) =
            split_dot_i128_offsets(&[1, 1], &[0.5 - 2.0_f64.powi(-54), 0.5]).unwrap();
        assert_eq!(q_near_one, 1);
        assert_eq!(r_near_one.to_bits(), (-2.0_f64.powi(-54)).to_bits());
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn split_dot_carries_half_unit_tails_and_preserves_nearest_f64() {
        let (q_pos, r_pos) = split_dot_i128_offsets(&[1, 1], &[0.5, 2.0_f64.powi(-54)]).unwrap();
        assert_eq!(q_pos, 1);
        assert_eq!(r_pos.to_bits(), (-0.5 + 2.0_f64.powi(-54)).to_bits());

        let (q_neg, r_neg) = split_dot_i128_offsets(&[1, 1], &[-0.5, -2.0_f64.powi(-54)]).unwrap();
        assert_eq!(q_neg, -1);
        assert_eq!(r_neg.to_bits(), (0.5 - 2.0_f64.powi(-54)).to_bits());

        // Past the half-ULP midpoint below 0.5, nearest binary64 steps inward.
        let (q_pos_mid, r_pos_mid) =
            split_dot_i128_offsets(&[1, 1, 1], &[0.5, 2.0_f64.powi(-55), 2.0_f64.powi(-109)])
                .unwrap();
        assert_eq!(q_pos_mid, 1);
        assert_eq!(r_pos_mid.to_bits(), (-0.5 + 2.0_f64.powi(-54)).to_bits());

        let (q_neg_mid, r_neg_mid) =
            split_dot_i128_offsets(&[1, 1, 1], &[-0.5, -2.0_f64.powi(-55), -2.0_f64.powi(-109)])
                .unwrap();
        assert_eq!(q_neg_mid, -1);
        assert_eq!(r_neg_mid.to_bits(), (0.5 - 2.0_f64.powi(-54)).to_bits());

        let (q_below_mid, r_below_mid) =
            split_dot_i128_offsets(&[1, 1, 1], &[0.5, -2.0_f64.powi(-55), -2.0_f64.powi(-109)])
                .unwrap();
        assert_eq!(q_below_mid, 0);
        assert_eq!(r_below_mid.to_bits(), (0.5 - 2.0_f64.powi(-54)).to_bits());

        let (q_above_mid, r_above_mid) =
            split_dot_i128_offsets(&[1, 1, 1], &[0.5, -2.0_f64.powi(-55), 2.0_f64.powi(-109)])
                .unwrap();
        assert_eq!(q_above_mid, 0);
        assert_eq!(r_above_mid.to_bits(), 0.5_f64.to_bits());

        let (q_no_overshoot, r_no_overshoot) =
            split_dot_i128_offsets(&[3, -1], &[0.5, 2.0_f64.powi(-54)]).unwrap();
        assert_eq!(q_no_overshoot, 1);
        assert_eq!(
            r_no_overshoot.to_bits(),
            (0.5 - 2.0_f64.powi(-54)).to_bits()
        );

        let q63 = vec![
            vec![2.0, 2.0_f64.powi(-63)],
            vec![2.0_f64.powi(-63), 2.0_f64.powi(-126)],
        ];
        for (a, expected_fixed) in [
            ([-0.5, -2.0_f64.powi(-117)], [0, 0]),
            ([0.5, 2.0_f64.powi(-117)], [0, 0]),
        ] {
            let result = lambda_ils_search(&a, &q63, 3.0).unwrap();
            assert_eq!(result.fixed, expected_fixed);
            assert_eq!(result.best_score.to_bits(), 0x3fcffffffffffffe);
            assert_eq!(
                result.second_best_score.map(f64::to_bits),
                Some(0x3fd0000000000001)
            );
            assert!(result.ratio > 1.0);
        }

        // Sub-ULP biases beyond ±0.5 where nearest f64 rounds back to ±0.5 must
        // stay separated through the exact-recovery search and score rounding.
        for a in [[-0.5, -2.0_f64.powi(-118)], [0.5, 2.0_f64.powi(-118)]] {
            let result = lambda_ils_search(&a, &q63, 3.0).unwrap();
            assert_eq!(result.fixed, [0, 0]);
            assert_eq!(result.best_score.to_bits(), 0x3fcfffffffffffff);
            assert_eq!(
                result.second_best_score.map(f64::to_bits),
                Some(0x3fd0000000000001)
            );
            assert!(result.ratio > 1.0);
        }
        let deep = lambda_ils_search(&[-0.5, -2.0_f64.powi(-200)], &q63, 3.0).unwrap();
        assert_eq!(deep.fixed, [0, 0]);
        assert_eq!(deep.best_score.to_bits(), 0.25_f64.to_bits());
        assert_eq!(
            deep.second_best_score.map(f64::to_bits),
            Some(0.25_f64.to_bits())
        );

        // Non-diagonal reduced L where the conditional shift adds +2^-55 onto
        // -0.5: keeping zb as an expansion preserves the unique optimum [0,0,0].
        let q_cond = vec![
            vec![1.25, 0.5, 0.0],
            vec![0.5, 2.0, 2.0_f64.powi(-63)],
            vec![0.0, 2.0_f64.powi(-63), 2.0_f64.powi(-126)],
        ];
        let cond = lambda_ils_search(
            &[-0.5 + 2.0_f64.powi(-54), 2.0_f64.powi(-54), 0.0],
            &q_cond,
            3.0,
        )
        .unwrap();
        assert_eq!(cond.fixed, [0, 0, 0]);
        assert_eq!(cond.best_score.to_bits(), 0x3fcfffffffffffff);
        assert_eq!(
            cond.second_best_score.map(f64::to_bits),
            Some(0x3fd0000000000001)
        );
        assert!(cond.ratio > 1.0);
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn lambda_exact_recovery_orders_three_and_more_separated_residual_tiers() {
        let l30: [&[f64]; 3] = [
            &[1.0, 0.0, 0.0],
            &[2.0_f64.powi(30), 1.0, 0.0],
            &[64.0, 2.0_f64.powi(30), 1.0],
        ];
        let q30 = ltdl_covariance(&l30, &[1.0, 2.0_f64.powi(-60), 2.0_f64.powi(-116)]);

        for a in [[0.0, 0.25, 0.75], [0.25, 0.25, 0.75], [0.125, 0.25, 0.75]] {
            let result = lambda_ils_search(&a, &q30, 3.0).unwrap();
            assert_eq!(result.fixed, [-268_435_440, 268_435_456, 1]);
            assert_eq!(result.best_score.to_bits(), 2.0_f64.powi(112).to_bits());
            assert_eq!(
                result.second_best_score.map(f64::to_bits),
                Some(2.0_f64.powi(112).to_bits())
            );
        }

        // Non-diagonal reduced L with three separated tiers: pruning at k = 1
        // must keep the second branch whose tier-0 residual is strictly lower.
        let q_nondiag = vec![
            vec![1.0, 2.0_f64.powi(-62), 0.0],
            vec![2.0_f64.powi(-62), 2.0_f64.powi(-59), 2.0_f64.powi(-92)],
            vec![0.0, 2.0_f64.powi(-92), 2.0_f64.powi(-124)],
        ];
        let nondiag = lambda_ils_search(&[0.125, 0.5, 0.75], &q_nondiag, 3.0).unwrap();
        assert_eq!(nondiag.fixed, [0, 1_i64 << 30, 1]);
        assert_eq!(nondiag.best_score.to_bits(), 2.0_f64.powi(120).to_bits());

        // Four separated tiers in ExactDist, plus exact midpoint conversion,
        // distinct-leading-limb comparison, and overflow rounding to infinity.
        let base = ExactDist::zero()
            .add_constant(2.0_f64.powi(180))
            .add_constant(2.0_f64.powi(120))
            .add_constant(2.0_f64.powi(60));
        let mut smaller = base.add_constant(0.0625);
        let mut larger = base.add_constant(0.5625);
        assert!(smaller.lt(&mut larger));
        assert!(larger.gt(&mut smaller));
        assert!(!larger.lt(&mut smaller));

        let above_half_ulp = ExactDist::zero()
            .add_constant(1.0)
            .add_constant(2.0_f64.powi(-53))
            .add_constant(2.0_f64.powi(-106));
        assert_eq!(
            above_half_ulp.to_f64().to_bits(),
            (1.0 + 2.0_f64.powi(-52)).to_bits()
        );

        let a_rep = [
            -2.0_f64.powi(-107),
            -2.0_f64.powi(-53),
            1.0 + 2.0_f64.powi(-51),
        ];
        let b_rep = [
            2.0_f64.powi(-53) - 2.0_f64.powi(-106),
            1.0 + 2.0_f64.powi(-52),
        ];
        assert_eq!(
            cmp_compressed_expansions(&a_rep, &b_rep),
            core::cmp::Ordering::Greater
        );
        let eq_a = [
            2.0_f64.powi(-106),
            -2.0_f64.powi(-53),
            1.0 + 2.0_f64.powi(-52),
        ];
        let eq_b = [2.0_f64.powi(-106), 2.0_f64.powi(-53), 1.0];
        assert_eq!(
            cmp_compressed_expansions(&eq_a, &eq_b),
            core::cmp::Ordering::Equal
        );
        let max_minus = [-2.0_f64.powi(969), f64::MAX];
        let half_plus = [2.0_f64.powi(969), 2.0_f64.powi(1023)];
        assert_eq!(
            cmp_compressed_expansions(&max_minus, &half_plus),
            core::cmp::Ordering::Greater
        );

        let mut huge = ExactDist::from_limit(f64::MAX).add_constant(f64::MAX);
        assert_eq!(huge.to_f64(), f64::INFINITY);
        assert!(larger.lt(&mut huge));
        let mut inf = ExactDist::from_limit(f64::INFINITY);
        assert!(huge.lt(&mut inf));
        let mut inf_copy = ExactDist::from_limit(f64::INFINITY);
        assert!(!inf.lt(&mut inf_copy));

        // Non-power-of-two pivot division preserves deep residual biases and
        // avoids premature underflow or overflow in y^2 / d.
        let mut low_div3 = ExactDist::zero().add_square_div(
            &Dyadic::from_expansion(vec![2.0_f64.powi(-1000), -0.5]),
            3.0,
        );
        let mut high_div3 = ExactDist::zero()
            .add_square_div(&Dyadic::from_expansion(vec![2.0_f64.powi(-1000), 0.5]), 3.0);
        assert!(low_div3.lt(&mut high_div3));

        let no_underflow = ExactDist::zero().add_square_div(
            &Dyadic::from_expansion(vec![2.0_f64.powi(-600)]),
            2.0_f64.powi(-1000),
        );
        assert_eq!(
            no_underflow.to_f64().to_bits(),
            2.0_f64.powi(-200).to_bits()
        );

        let near_max =
            ExactDist::zero().add_square_div(&Dyadic::from_expansion(vec![2.0_f64.powi(512)]), 1.5);
        assert_eq!(
            near_max.to_f64().to_bits(),
            (2.0_f64.powi(1023) * (4.0 / 3.0)).to_bits()
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn lambda_non_power_of_two_pivots_compare_exactly_across_tiers() {
        // 3D sub-unit float vector with non-power-of-two pivots separated by
        // ~120 bits from tier 0: branch z2 = 1 is strictly better by 0.25.
        let l3: [&[f64]; 3] = [
            &[1.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0],
            &[2.0_f64.powi(32) - 0.5, -0.375, 1.0],
        ];
        let q3 = ltdl_covariance(
            &l3,
            &[1.0, 50.0 * 2.0_f64.powi(-120), 25.0 * 2.0_f64.powi(-120)],
        );
        let res3 =
            lambda_ils_search(&[35.0 / 128.0, 137.0 / 512.0, 29.0 / 64.0], &q3, 3.0).unwrap();
        assert_eq!(res3.fixed, [2_348_810_240, 0, 1]);
        assert_eq!(res3.best_score.to_bits(), 0x4708_a8f5_c28f_5c29);

        // 4D large-residual-gap case at shift = -160: suboptimal z3 = 0 is
        // 262,144.0 worse than the unique optimum.
        let l4: [&[f64]; 4] = [
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
            &[0.0, -0.5, -0.375, 1.0],
        ];
        let q4 = ltdl_covariance(
            &l4,
            &[
                2.0,
                2.0_f64.powi(-20),
                50.0 * 2.0_f64.powi(-160),
                25.0 * 2.0_f64.powi(-160),
            ],
        );
        let res4 = lambda_ils_search(
            &[2.0_f64.powi(53), 35.0 / 128.0, 137.0 / 512.0, 29.0 / 64.0],
            &q4,
            3.0,
        )
        .unwrap();
        assert_eq!(res4.fixed, [9_007_199_254_740_992, 0, 0, 1]);
        assert_eq!(res4.best_score.to_bits(), 0x4988_a8f5_c28f_5c29);

        // Certified bounds overlap before refinement, then adaptive refinement
        // separates them without losing lower-tier terms.
        let mut branch_opt = FiniteDist::zero()
            .add_term(DistTerm::from_square_div(
                &Dyadic::from_expansion(vec![-35.0 / 64.0]),
                25.0 * 2.0_f64.powi(-120),
            ))
            .add_term(DistTerm::from_square_div(
                &Dyadic::from_expansion(vec![1.0 / 16.0]),
                50.0 * 2.0_f64.powi(-120),
            ));
        let mut branch_sub = FiniteDist::zero()
            .add_term(DistTerm::from_square_div(
                &Dyadic::from_expansion(vec![29.0 / 64.0]),
                25.0 * 2.0_f64.powi(-120),
            ))
            .add_term(DistTerm::from_square_div(
                &Dyadic::from_expansion(vec![7.0 / 16.0]),
                50.0 * 2.0_f64.powi(-120),
            ))
            .add_term(DistTerm::from_square_div(
                &Dyadic::from_expansion(vec![0.5]),
                1.0,
            ));
        assert_eq!(FiniteDist::certified_cmp(&branch_opt, &branch_sub), None);
        assert_eq!(
            FiniteDist::cmp_exact(&mut branch_opt, &mut branch_sub),
            core::cmp::Ordering::Less
        );
        assert_eq!(
            FiniteDist::certified_cmp(&branch_opt, &branch_sub),
            Some(core::cmp::Ordering::Less)
        );

        // Exact rational tie across distinct repeating denominators: refinement
        // cannot separate equal sums, so exact rational comparison returns Equal.
        let mut tie_a = FiniteDist::zero()
            .add_term(DistTerm::from_square_div(
                &Dyadic::from_expansion(vec![-35.0 / 64.0]),
                25.0 * 2.0_f64.powi(-120),
            ))
            .add_term(DistTerm::from_square_div(
                &Dyadic::from_expansion(vec![1.0 / 16.0]),
                50.0 * 2.0_f64.powi(-120),
            ));
        let mut tie_b = FiniteDist::zero()
            .add_term(DistTerm::from_square_div(
                &Dyadic::from_expansion(vec![29.0 / 64.0]),
                25.0 * 2.0_f64.powi(-120),
            ))
            .add_term(DistTerm::from_square_div(
                &Dyadic::from_expansion(vec![7.0 / 16.0]),
                50.0 * 2.0_f64.powi(-120),
            ));
        assert_eq!(
            FiniteDist::cmp_exact(&mut tie_a, &mut tie_b),
            core::cmp::Ordering::Equal
        );

        // Distances exceeding f64::MAX still order strictly by exact rational value,
        // and lambda_ils_search refuses non-finite winning scores instead of
        // returning infinity or NaN inside Ok.
        let mut over_lo =
            ExactDist::zero().add_square_div(&Dyadic::from_expansion(vec![2.0_f64.powi(600)]), 3.0);
        let mut over_hi = ExactDist::zero().add_square_div(
            &Dyadic::from_expansion(vec![2.0_f64.powi(600), 2.0_f64.powi(550)]),
            3.0,
        );
        assert_eq!(over_lo.cmp_exact(&mut over_hi), core::cmp::Ordering::Less);
        assert_eq!(over_lo.to_f64(), f64::INFINITY);

        let mut a_over = vec![2.0_f64.powi(53)];
        a_over.extend(core::iter::repeat_n(0.5, 8));
        let mut q_over = vec![vec![0.0; 9]; 9];
        q_over[0][0] = 2.0;
        for (i, row) in q_over.iter_mut().enumerate().skip(1) {
            row[i] = 2.0_f64.powi(-1023);
        }
        assert_eq!(
            lambda_ils_search(&a_over, &q_over, 3.0),
            Err(IlsError::SearchLimitExceeded)
        );

        // Sub-2^-1074 conditional shift in smat promotes to exact Dyadic::Big
        // instead of dropping the bias at ±0.5.
        let l_sub: [&[f64]; 3] = [
            &[1.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0],
            &[0.0, 2.0_f64.powi(-600), 1.0],
        ];
        let q_sub = ltdl_covariance(&l_sub, &[2.0, 1.0, 2.0_f64.powi(-400)]);
        let sub_neg =
            lambda_ils_search(&[2.0_f64.powi(53), 0.5, -2.0_f64.powi(-600)], &q_sub, 3.0).unwrap();
        assert_eq!(sub_neg.fixed, [9_007_199_254_740_992, 1, 0]);
        let sub_pos =
            lambda_ils_search(&[2.0_f64.powi(53), 0.5, 2.0_f64.powi(-600)], &q_sub, 3.0).unwrap();
        assert_eq!(sub_pos.fixed, [9_007_199_254_740_992, 0, 0]);

        // Exact rational-to-binary64 boundaries: zero, subnormal ties,
        // normal/subnormal carry, normal ties to even, and overflow threshold.
        let one = BigUint::from(1u8);
        assert_eq!(
            nearest_f64_from_rational(&BigUint::ZERO, &one, 0).to_bits(),
            0
        );
        assert_eq!(nearest_f64_from_rational(&one, &one, -1076).to_bits(), 0);
        assert_eq!(nearest_f64_from_rational(&one, &one, -1075).to_bits(), 0);
        assert_eq!(
            nearest_f64_from_rational(&BigUint::from(3u8), &BigUint::from(2u8), -1075).to_bits(),
            1
        );
        let sub_norm_mid = (BigUint::from(1u64 << 53) - 1u8) << 0usize;
        assert_eq!(
            nearest_f64_from_rational(&sub_norm_mid, &one, -1075).to_bits(),
            f64::MIN_POSITIVE.to_bits()
        );
        let one_plus_half_ulp = BigUint::from((1u64 << 53) + 1);
        assert_eq!(
            nearest_f64_from_rational(&one_plus_half_ulp, &one, -53).to_bits(),
            1.0_f64.to_bits()
        );
        let one_plus_three_half_ulp = BigUint::from((1u64 << 53) + 3);
        assert_eq!(
            nearest_f64_from_rational(&one_plus_three_half_ulp, &one, -53).to_bits(),
            (1.0 + 2.0_f64.powi(-51)).to_bits()
        );
        let max_overflow_mid = BigUint::from((1u64 << 54) - 1);
        assert_eq!(
            nearest_f64_from_rational(&max_overflow_mid, &one, 970),
            f64::INFINITY
        );
        let just_below_overflow = (BigUint::from((1u64 << 54) - 1) << 1usize) - 1u8;
        assert_eq!(
            nearest_f64_from_rational(&just_below_overflow, &one, 969).to_bits(),
            f64::MAX.to_bits()
        );
    }

    #[test]
    fn insert_top_two_orders_nan_scores_deterministically() {
        for nan in [
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7ff8_0000_0000_0001),
            f64::from_bits(0xfff8_0000_0000_0002),
        ] {
            let mut a = Vec::new();
            insert_top_two(&mut a, 1.0, &[1]);
            insert_top_two(&mut a, nan, &[2]);
            insert_top_two(&mut a, 0.5, &[3]);

            let mut b = Vec::new();
            insert_top_two(&mut b, nan, &[2]);
            insert_top_two(&mut b, 0.5, &[3]);
            insert_top_two(&mut b, 1.0, &[1]);

            assert_eq!(a.len(), 2);
            assert_eq!(b.len(), 2);
            assert_eq!(a[0].0.to_bits(), 0.5_f64.to_bits());
            assert_eq!(a[1].0.to_bits(), 1.0_f64.to_bits());
            assert_eq!(b[0].0.to_bits(), 0.5_f64.to_bits());
            assert_eq!(b[1].0.to_bits(), 1.0_f64.to_bits());
        }

        // When NaN candidates compete for the second slot, NaN sign/payload must
        // not override lexicographic cycle ordering or leak non-canonical NaN bits.
        let mut tie_a = Vec::new();
        insert_top_two(&mut tie_a, 0.25, &[0]);
        insert_top_two(&mut tie_a, -f64::NAN, &[9]);
        insert_top_two(&mut tie_a, f64::NAN, &[2]);

        let mut tie_b = Vec::new();
        insert_top_two(&mut tie_b, 0.25, &[0]);
        insert_top_two(&mut tie_b, f64::NAN, &[9]);
        insert_top_two(&mut tie_b, -f64::NAN, &[2]);

        assert_eq!(tie_a[0].1, vec![0]);
        assert_eq!(tie_a[1].1, vec![2]);
        assert_eq!(tie_b[1].1, vec![2]);
        assert_eq!(tie_a[1].0.to_bits(), f64::NAN.to_bits());
        assert_eq!(tie_b[1].0.to_bits(), f64::NAN.to_bits());

        assert_eq!(integers_near(f64::NAN, -2, 2), Ok(vec![-2, -1, 0, 1, 2]));
        assert_eq!(integers_near(-f64::NAN, -2, 2), Ok(vec![-2, -1, 0, 1, 2]));
    }
}
