//! Shared validation helpers for parser and solver boundaries.
//!
//! These functions keep malformed text, non-finite numbers, and invalid civil
//! timestamps out of typed product records and public solver entry points. The
//! computational kernels stay focused on their numerical recipes; callers map
//! [`FieldError`] into their local error enums at the boundary.

#![allow(dead_code)]

use core::fmt::Write as _;
use core::str::FromStr;

use crate::astro::time::civil::seconds_from_femtoseconds;
use crate::id::GnssSatelliteId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{field} length is {actual}, expected {expected}")]
pub(crate) struct LengthError {
    pub(crate) field: &'static str,
    pub(crate) expected: usize,
    pub(crate) actual: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{field} integer arithmetic overflow")]
pub(crate) struct ArithmeticError {
    pub(crate) field: &'static str,
}

/// Describes why a named parser or solver input was rejected.
///
/// The variants preserve the offending field name and, where useful, the
/// bounds or source text that caused the failure. Public parsers expose their
/// own error enums and use this type internally to keep validation behavior
/// consistent across formats.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FieldError {
    #[error("{field} is missing")]
    /// A required field was absent or contained only whitespace.
    ///
    /// `field` is the stable field label used by the caller-facing error.
    Missing {
        /// Stable name of the required field that was absent.
        field: &'static str,
    },
    #[error("{field} is not a finite number")]
    /// A floating-point field was NaN or infinite.
    ///
    /// `field` identifies the value that failed the finite-number check.
    NonFinite {
        /// Stable name of the field containing NaN or infinity.
        field: &'static str,
    },
    #[error("{field} must be positive")]
    /// A value that must be strictly greater than zero was not positive.
    ///
    /// `field` identifies the physical parameter whose domain was violated.
    NotPositive {
        /// Stable name of the parameter that was not strictly positive.
        field: &'static str,
    },
    #[error("{field} must be non-negative")]
    /// A value that must be at least zero was negative.
    ///
    /// `field` identifies the parameter whose sign check failed.
    Negative {
        /// Stable name of the parameter that was negative.
        field: &'static str,
    },
    #[error("{field} is out of range")]
    /// A finite value fell outside the supplied inclusive or half-open bounds.
    OutOfRange {
        /// Stable name of the rejected input field.
        field: &'static str,
        /// Lower bound that the input had to meet.
        min: f64,
        /// Upper bound that the input had to meet.
        max: f64,
        /// Whether `max` itself is accepted; `min` is always inclusive.
        upper_inclusive: bool,
    },
    #[error("{field} is not a valid float: {value:?}")]
    /// Text could not be parsed as a finite floating-point value.
    ///
    /// The original trimmed token is retained in `value` for diagnostics.
    FloatParse {
        /// Stable name of the field whose text could not be parsed.
        field: &'static str,
        /// Original trimmed token supplied by the caller.
        value: String,
    },
    #[error("{field} is not a valid integer: {value:?}")]
    /// Text could not be parsed as the requested integer type.
    ///
    /// The original trimmed token is retained in `value` for diagnostics.
    IntParse {
        /// Stable name of the field whose text could not be parsed.
        field: &'static str,
        /// Original trimmed token supplied by the caller.
        value: String,
    },
    #[error("{field} is not a valid civil date: {year:04}-{month:02}-{day:02}")]
    /// Calendar fields do not identify a date in the supported civil range.
    InvalidCivilDate {
        /// Stable name of the rejected civil-date field or group.
        field: &'static str,
        /// Calendar year supplied by the caller.
        year: i64,
        /// Calendar month supplied by the caller.
        month: i64,
        /// Calendar day supplied by the caller.
        day: i64,
    },
    #[error("{field} is not a valid civil time: {hour:02}:{minute:02}:{second}")]
    /// Clock fields do not identify a valid time of day.
    InvalidCivilTime {
        /// Stable name of the rejected civil-time field or group.
        field: &'static str,
        /// Hour in the supplied civil time.
        hour: i64,
        /// Minute in the supplied civil time.
        minute: i64,
        /// Seconds, including any fractional part, in the supplied civil time.
        second: f64,
    },
}

impl FieldError {
    /// Returns the stable field label associated with this validation failure.
    pub const fn field(&self) -> &'static str {
        match self {
            Self::Missing { field }
            | Self::NonFinite { field }
            | Self::NotPositive { field }
            | Self::Negative { field }
            | Self::OutOfRange { field, .. }
            | Self::FloatParse { field, .. }
            | Self::IntParse { field, .. }
            | Self::InvalidCivilDate { field, .. }
            | Self::InvalidCivilTime { field, .. } => field,
        }
    }

    /// Returns a short machine-readable reason for this validation failure.
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::Missing { .. } => "missing",
            Self::NonFinite { .. } => "not finite",
            Self::NotPositive { .. } => "not positive",
            Self::Negative { .. } => "negative",
            Self::OutOfRange { .. } => "out of range",
            Self::FloatParse { .. } => "invalid float",
            Self::IntParse { .. } => "invalid integer",
            Self::InvalidCivilDate { .. } => "invalid civil date",
            Self::InvalidCivilTime { .. } => "invalid civil time",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ValidCivil {
    pub(crate) year: i64,
    pub(crate) month: u32,
    pub(crate) day: u32,
    pub(crate) hour: u32,
    pub(crate) minute: u32,
    pub(crate) second: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValidCivilMicrosecond {
    pub(crate) year: i64,
    pub(crate) month: u32,
    pub(crate) day: u32,
    pub(crate) hour: u32,
    pub(crate) minute: u32,
    pub(crate) second: u32,
    pub(crate) microsecond: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValidCivilFemtosecond {
    pub(crate) year: i64,
    pub(crate) month: u32,
    pub(crate) day: u32,
    pub(crate) hour: u32,
    pub(crate) minute: u32,
    pub(crate) second: u32,
    /// Fractional second expressed in whole microseconds.
    pub(crate) microsecond: u32,
    /// Sub-microsecond remainder of the fractional second, in whole
    /// femtoseconds (0..1_000_000_000).
    pub(crate) femtosecond: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CivilSecondPolicy {
    /// UTC-like labels, including GLONASS UTC, permit a `:60` leap-second label.
    /// This is also the check for a label whose scale is not known to be UTC:
    /// every minute runs to 60 s, and the 23:59 minute takes a `:60` label up
    /// to 61 s on the days
    /// [`crate::astro::time::scales::is_utc_like_leap_second_label`] names.
    UtcLike,
    /// Labels known to be UTC: each minute ends where
    /// [`crate::astro::time::scales::utc_minute_end_s`] ends it, so the last
    /// minute of a day ends where ERFA 2.0.1 `eraDtf2d` ends it.
    Utc,
    /// GLONASS time uses the UTC minute lengths three hours later.
    Glonass,
    /// Continuous system times such as GPS, Galileo, BeiDou, QZSS, IRNSS, TAI,
    /// TT, and TDB do not carry civil leap-second labels.
    Continuous,
}

#[derive(Debug, Clone, Copy)]
struct CivilMinute {
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
}

const CIVIL_YEAR_MIN: i64 = 0;
const CIVIL_YEAR_MAX: i64 = 9999;

const MICROSECOND_FRACTION_DIGITS: usize = 6;
const FEMTOSECOND_FRACTION_DIGITS: usize = 15;
const FEMTOSECONDS_PER_SECOND: i128 = 1_000_000_000_000_000;
const FEMTOSECONDS_PER_MICROSECOND: i128 = 1_000_000_000;

impl CivilSecondPolicy {
    const fn allows_leap_second_label(self) -> bool {
        match self {
            Self::UtcLike | Self::Utc | Self::Glonass => true,
            Self::Continuous => false,
        }
    }
}

pub(crate) fn finite(x: f64, field: &'static str) -> Result<f64, FieldError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(FieldError::NonFinite { field })
    }
}

pub(crate) fn finite_positive(x: f64, field: &'static str) -> Result<f64, FieldError> {
    finite(x, field).and_then(|x| {
        if x > 0.0 {
            Ok(x)
        } else {
            Err(FieldError::NotPositive { field })
        }
    })
}

pub(crate) fn finite_nonneg(x: f64, field: &'static str) -> Result<f64, FieldError> {
    finite(x, field).and_then(|x| {
        if x >= 0.0 {
            Ok(x)
        } else {
            Err(FieldError::Negative { field })
        }
    })
}

/// The threshold of an integer ratio test: 0, which turns the test off, or at least 1.
/// The score of the second candidate is never under that of the best, so a threshold
/// between them tests nothing.
pub(crate) fn ratio_threshold(x: f64, field: &'static str) -> Result<f64, FieldError> {
    let x = finite_nonneg(x, field)?;
    if x > 0.0 && x < 1.0 {
        return Err(FieldError::OutOfRange {
            field,
            min: 1.0,
            max: f64::INFINITY,
            upper_inclusive: false,
        });
    }
    Ok(x)
}

pub(crate) fn finite_in_range(
    x: f64,
    min: f64,
    max: f64,
    field: &'static str,
) -> Result<f64, FieldError> {
    finite_in_range_impl(x, min, max, true, field)
}

pub(crate) fn finite_in_range_exclusive_upper(
    x: f64,
    min: f64,
    max: f64,
    field: &'static str,
) -> Result<f64, FieldError> {
    finite_in_range_impl(x, min, max, false, field)
}

pub(crate) fn fraction(x: f64, field: &'static str) -> Result<f64, FieldError> {
    finite_in_range(x, 0.0, 1.0, field)
}

pub(crate) fn second_of_day(x: f64, field: &'static str) -> Result<f64, FieldError> {
    finite_in_range_exclusive_upper(x, 0.0, crate::constants::SECONDS_PER_DAY, field)
}

pub(crate) fn positive_step(x: f64, field: &'static str) -> Result<f64, FieldError> {
    finite_positive(x, field)
}

pub(crate) fn range_order(lo: f64, hi: f64, field: &'static str) -> Result<(), FieldError> {
    if lo <= hi {
        Ok(())
    } else {
        Err(FieldError::OutOfRange {
            field,
            min: lo,
            max: hi,
            upper_inclusive: true,
        })
    }
}

pub(crate) fn clamp_magnitude(x: f64, max_magnitude: f64) -> f64 {
    debug_assert!(max_magnitude.is_finite());
    debug_assert!(max_magnitude > 0.0);

    x.clamp(-max_magnitude, max_magnitude)
}

fn finite_in_range_impl(
    x: f64,
    min: f64,
    max: f64,
    upper_inclusive: bool,
    field: &'static str,
) -> Result<f64, FieldError> {
    debug_assert!(min.is_finite());
    debug_assert!(max.is_finite());
    debug_assert!(min <= max);

    let x = finite(x, field)?;
    let upper_ok = if upper_inclusive { x <= max } else { x < max };
    if x >= min && upper_ok {
        Ok(x)
    } else {
        Err(FieldError::OutOfRange {
            field,
            min,
            max,
            upper_inclusive,
        })
    }
}

pub(crate) fn finite_vec3(v: [f64; 3], field: &'static str) -> Result<[f64; 3], FieldError> {
    finite_slice(&v, field).map(|()| v)
}

pub(crate) fn finite_slice(xs: &[f64], field: &'static str) -> Result<(), FieldError> {
    if xs.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(FieldError::NonFinite { field })
    }
}

pub(crate) fn require_strictly_increasing<I>(
    values: I,
    field: &'static str,
) -> Result<(), FieldError>
where
    I: IntoIterator<Item = f64>,
{
    let mut previous = None;
    for value in values {
        finite(value, field)?;
        if let Some(previous) = previous {
            if value <= previous {
                return Err(FieldError::OutOfRange {
                    field,
                    min: previous,
                    max: value,
                    upper_inclusive: false,
                });
            }
        }
        previous = Some(value);
    }
    Ok(())
}

pub(crate) fn validate_covariance_psd<const N: usize>(
    m: &[[f64; N]; N],
    field: &'static str,
) -> Result<(), FieldError> {
    for row in m {
        finite_slice(row, field)?;
    }

    if !covariance_symmetric(m) {
        return Err(FieldError::NotPositive { field });
    }
    let tol = covariance_matrix_tolerance(N, matrix_scale(m));

    let mut symmetric_part = [[0.0_f64; N]; N];
    for i in 0..N {
        symmetric_part[i][i] = m[i][i];
        for j in (i + 1)..N {
            let value = 0.5 * (m[i][j] + m[j][i]);
            symmetric_part[i][j] = value;
            symmetric_part[j][i] = value;
        }
    }

    if symmetric_min_eigenvalue(&mut symmetric_part, tol) < -tol {
        return Err(FieldError::NotPositive { field });
    }

    Ok(())
}

/// Whether every mirrored pair of the finite matrix `m` agrees within the
/// covariance tolerance of [`validate_covariance_psd`]: `128 eps N s` or
/// `1e-9 s`, whichever is larger, with `s` the largest absolute entry and at
/// least one.
pub(crate) fn covariance_symmetric<const N: usize>(m: &[[f64; N]; N]) -> bool {
    let tol = covariance_matrix_tolerance(N, matrix_scale(m));
    (0..N).all(|i| ((i + 1)..N).all(|j| (m[i][j] - m[j][i]).abs() <= tol))
}

pub(crate) fn validate_covariance_psd_rows(
    rows: &[&[f64]],
    field: &'static str,
) -> Result<(), FieldError> {
    let n = rows.len();
    for row in rows {
        finite_slice(row, field)?;
        debug_assert_eq!(row.len(), n);
    }

    let scale = matrix_rows_scale(rows);
    let tol = covariance_matrix_tolerance(n, scale);
    for i in 0..n {
        for j in (i + 1)..n {
            if (rows[i][j] - rows[j][i]).abs() > tol {
                return Err(FieldError::NotPositive { field });
            }
        }
    }

    let mut symmetric_part = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        symmetric_part[i][i] = rows[i][i];
        for j in (i + 1)..n {
            let value = 0.5 * (rows[i][j] + rows[j][i]);
            symmetric_part[i][j] = value;
            symmetric_part[j][i] = value;
        }
    }

    if symmetric_rows_min_eigenvalue(&mut symmetric_part, tol) < -tol {
        return Err(FieldError::NotPositive { field });
    }

    Ok(())
}

fn matrix_scale<const N: usize>(m: &[[f64; N]; N]) -> f64 {
    let mut scale = 1.0_f64;
    for row in m {
        for value in row {
            scale = scale.max(value.abs());
        }
    }
    scale
}

fn matrix_rows_scale(rows: &[&[f64]]) -> f64 {
    let mut scale = 1.0_f64;
    for row in rows {
        for value in *row {
            scale = scale.max(value.abs());
        }
    }
    scale
}

fn covariance_matrix_tolerance(n: usize, scale: f64) -> f64 {
    let scale = scale.max(1.0);
    (128.0 * f64::EPSILON * (n.max(1) as f64) * scale).max(1.0e-9 * scale)
}

fn symmetric_min_eigenvalue<const N: usize>(a: &mut [[f64; N]; N], tol: f64) -> f64 {
    let max_sweeps = (16 * N * N).max(32);
    for _ in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 0usize;
        let mut max_offdiag = 0.0_f64;
        for i in 0..N {
            for j in (i + 1)..N {
                let offdiag = a[i][j].abs();
                if offdiag > max_offdiag {
                    max_offdiag = offdiag;
                    p = i;
                    q = j;
                }
            }
        }

        if max_offdiag <= tol {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        if apq == 0.0 {
            break;
        }

        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        for k in 0..N {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                let new_kp = c * akp - s * akq;
                let new_kq = s * akp + c * akq;
                a[k][p] = new_kp;
                a[p][k] = new_kp;
                a[k][q] = new_kq;
                a[q][k] = new_kq;
            }
        }

        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
    }

    let mut min = f64::INFINITY;
    for (i, row) in a.iter().enumerate() {
        min = min.min(row[i]);
    }
    min
}

fn symmetric_rows_min_eigenvalue(a: &mut [Vec<f64>], tol: f64) -> f64 {
    let n = a.len();
    let max_sweeps = (16 * n * n).max(32);
    for _ in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 0usize;
        let mut max_offdiag = 0.0_f64;
        for (i, row) in a.iter().enumerate() {
            for (j, value) in row.iter().enumerate().skip(i + 1) {
                let offdiag = value.abs();
                if offdiag > max_offdiag {
                    max_offdiag = offdiag;
                    p = i;
                    q = j;
                }
            }
        }

        if max_offdiag <= tol {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        if apq == 0.0 {
            break;
        }

        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        for k in 0..n {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                let new_kp = c * akp - s * akq;
                let new_kq = s * akp + c * akq;
                a[k][p] = new_kp;
                a[p][k] = new_kp;
                a[k][q] = new_kq;
                a[q][k] = new_kq;
            }
        }

        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
    }

    let mut min = f64::INFINITY;
    for (i, row) in a.iter().enumerate() {
        min = min.min(row[i]);
    }
    min
}

pub(crate) fn present<T>(value: Option<T>, field: &'static str) -> Result<T, FieldError> {
    value.ok_or(FieldError::Missing { field })
}

pub(crate) fn exact_len<T>(
    xs: &[T],
    expected: usize,
    field: &'static str,
) -> Result<(), LengthError> {
    if xs.len() == expected {
        Ok(())
    } else {
        Err(LengthError {
            field,
            expected,
            actual: xs.len(),
        })
    }
}

pub(crate) fn checked_i64_add(
    lhs: i64,
    rhs: i64,
    field: &'static str,
) -> Result<i64, ArithmeticError> {
    lhs.checked_add(rhs).ok_or(ArithmeticError { field })
}

pub(crate) fn checked_i64_sub(
    lhs: i64,
    rhs: i64,
    field: &'static str,
) -> Result<i64, ArithmeticError> {
    lhs.checked_sub(rhs).ok_or(ArithmeticError { field })
}

pub(crate) fn checked_i64_mul(
    lhs: i64,
    rhs: i64,
    field: &'static str,
) -> Result<i64, ArithmeticError> {
    lhs.checked_mul(rhs).ok_or(ArithmeticError { field })
}

#[inline(always)]
fn is_ascii_unicode_whitespace(b: u8) -> bool {
    b == b' ' || (0x09..=0x0d).contains(&b)
}

/// Fast path for [`str::trim`] that strips ASCII whitespace matching
/// [`char::is_whitespace`] (including `\x0b` vertical tab) before delegating
/// non-ASCII boundary bytes to [`str::trim`] / [`str::trim_end`].
#[inline(always)]
pub(crate) fn trim_fast(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    while start < bytes.len() && is_ascii_unicode_whitespace(bytes[start]) {
        start += 1;
    }
    if start < bytes.len() && !bytes[start].is_ascii() {
        return s[start..].trim();
    }
    let mut end = bytes.len();
    while end > start && is_ascii_unicode_whitespace(bytes[end - 1]) {
        end -= 1;
    }
    if end > start && !bytes[end - 1].is_ascii() {
        return s[start..end].trim_end();
    }
    &s[start..end]
}

/// Fast path for [`str::trim_end`] matching [`char::is_whitespace`] on all
/// ASCII bytes (including `\x0b` vertical tab) and delegating non-ASCII
/// trailing bytes to [`str::trim_end`].
#[inline(always)]
pub(crate) fn trim_end_fast(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut end = bytes.len();
    while end > 0 && is_ascii_unicode_whitespace(bytes[end - 1]) {
        end -= 1;
    }
    if end > 0 && !bytes[end - 1].is_ascii() {
        return s[..end].trim_end();
    }
    &s[..end]
}

struct StackFmtBuf {
    buf: [u8; 96],
    len: usize,
}

impl StackFmtBuf {
    fn new() -> Self {
        Self {
            buf: [0u8; 96],
            len: 0,
        }
    }

    fn as_str(&self) -> Option<&str> {
        core::str::from_utf8(&self.buf[..self.len]).ok()
    }
}

impl core::fmt::Write for StackFmtBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        if self.len + bytes.len() > self.buf.len() {
            return Err(core::fmt::Error);
        }
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }
}

/// Whether a fixed-column `F<width>.<decimals>` field can carry `value` exactly.
///
/// Parsed values are written back through the same fixed-column format, so a
/// value carrying more precision than the field expresses - or one too wide for
/// its columns - re-parses as a different number and the parse -> write -> parse
/// identity breaks. Callers reject such a value rather than emit a record they
/// cannot reproduce. `width` is `None` for a field the format does not
/// column-bound. Non-finite values are not this predicate's concern; each
/// caller already models them.
pub(crate) fn representable_in_fixed_field(
    value: f64,
    width: Option<usize>,
    decimals: usize,
) -> bool {
    if !value.is_finite() {
        return true;
    }
    let mut stack = StackFmtBuf::new();
    if write!(&mut stack, "{value:.decimals$}").is_ok() {
        if let Some(text) = stack.as_str() {
            if width.is_some_and(|width| text.len() > width) {
                return false;
            }
            return text.parse::<f64>() == Ok(value);
        }
    }
    let text = format!("{value:.decimals$}");
    if width.is_some_and(|width| text.len() > width) {
        return false;
    }
    text.parse::<f64>() == Ok(value)
}

/// Fast path for [`representable_in_fixed_field`] when the caller still holds
/// the trimmed raw ASCII token `raw` from which `value` was parsed.
///
/// Any canonical fixed-point decimal token `[-]digits[.frac]` with no leading
/// zero on multi-digit integers, `frac_digits <= decimals`, and total decimal
/// precision `int_digits + decimals <= 15` satisfies `|N| < 10^15 < 2^50`, so
/// `ULP(value) <= 0.5 * 10^(-decimals)`. Formatting `value` to `decimals`
/// places is therefore guaranteed to recover the exact decimal value with known
/// formatted length and round-trip back to `value`. Any other token falls back
/// to [`representable_in_fixed_field`].
pub(crate) fn representable_in_fixed_field_from_raw(
    raw: &str,
    value: f64,
    width: Option<usize>,
    decimals: usize,
) -> bool {
    if !value.is_finite() {
        return true;
    }
    if decimals <= 12 {
        let bytes = raw.as_bytes();
        let mut idx = 0usize;
        let neg = if bytes.first() == Some(&b'-') {
            idx = 1;
            true
        } else {
            false
        };
        let int_start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        let int_digits = idx - int_start;
        if int_digits >= 1
            && (int_digits == 1 || bytes[int_start] != b'0')
            && int_digits + decimals <= 15
        {
            let valid_tail = if idx == bytes.len() {
                true
            } else if bytes[idx] == b'.' {
                let frac_start = idx + 1;
                let frac_bytes = &bytes[frac_start..];
                frac_bytes.len() <= decimals && frac_bytes.iter().all(u8::is_ascii_digit)
            } else {
                false
            };
            if valid_tail {
                let formatted_len =
                    usize::from(neg) + int_digits + if decimals > 0 { 1 + decimals } else { 0 };
                return width.is_none_or(|w| formatted_len <= w);
            }
        }
    }
    representable_in_fixed_field(value, width, decimals)
}

pub(crate) fn strict_f64(s: &str, field: &'static str) -> Result<f64, FieldError> {
    let value = trim_fast(s);
    if value.is_empty() {
        return Err(FieldError::Missing { field });
    }
    let parsed = if value.as_bytes().iter().any(|&b| b == b'D' || b == b'd') {
        let normalized = value.replace(['D', 'd'], "e");
        normalized.parse::<f64>()
    } else {
        value.parse::<f64>()
    }
    .map_err(|_| FieldError::FloatParse {
        field,
        value: value.to_string(),
    })?;
    finite(parsed, field)
}

pub(crate) fn strict_int<T>(s: &str, field: &'static str) -> Result<T, FieldError>
where
    T: FromStr,
{
    let value = trim_fast(s);
    if value.is_empty() {
        return Err(FieldError::Missing { field });
    }
    value.parse::<T>().map_err(|_| FieldError::IntParse {
        field,
        value: value.to_string(),
    })
}

pub(crate) fn strict_gnss_satellite_id(
    s: &str,
    field: &'static str,
) -> Result<GnssSatelliteId, FieldError> {
    let value = s.trim();
    if value.is_empty() {
        return Err(FieldError::Missing { field });
    }
    value
        .parse::<GnssSatelliteId>()
        .map_err(|_| FieldError::IntParse {
            field,
            value: value.to_string(),
        })
}

pub(crate) fn civil_datetime_with_second_policy(
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    second: f64,
    second_policy: CivilSecondPolicy,
) -> Result<ValidCivil, FieldError> {
    let civil = civil_datetime_fields(year, month, day, hour, minute, second)?;
    let end = match second_policy {
        CivilSecondPolicy::Utc | CivilSecondPolicy::Glonass => {
            civil_minute_end_s(second_policy, year, month, day, hour, minute)
        }
        CivilSecondPolicy::UtcLike
            if second >= 60.0 && is_utc_like_leap_second_label(year, month, day, hour, minute) =>
        {
            61.0
        }
        _ => 60.0,
    };
    if second >= end {
        return Err(FieldError::InvalidCivilTime {
            field: "civil datetime",
            hour,
            minute,
            second,
        });
    }
    Ok(civil)
}

pub(crate) fn civil_datetime_fields(
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    second: f64,
) -> Result<ValidCivil, FieldError> {
    const FIELD: &str = "civil datetime";
    finite(second, FIELD)?;

    validate_civil_year(year, month, day)?;
    if !(1..=12).contains(&month) {
        return Err(FieldError::InvalidCivilDate {
            field: FIELD,
            year,
            month,
            day,
        });
    }
    let last_day = crate::astro::time::civil::days_in_month(year, month);
    if !(1..=last_day).contains(&day) {
        return Err(FieldError::InvalidCivilDate {
            field: FIELD,
            year,
            month,
            day,
        });
    }
    if !(0..=23).contains(&hour) || !(0..=59).contains(&minute) || second < 0.0 {
        return Err(FieldError::InvalidCivilTime {
            field: FIELD,
            hour,
            minute,
            second,
        });
    }

    Ok(ValidCivil {
        year,
        month: month as u32,
        day: day as u32,
        hour: hour as u32,
        minute: minute as u32,
        second,
    })
}

fn validate_civil_year(year: i64, month: i64, day: i64) -> Result<(), FieldError> {
    if (CIVIL_YEAR_MIN..=CIVIL_YEAR_MAX).contains(&year) {
        Ok(())
    } else {
        Err(FieldError::InvalidCivilDate {
            field: "civil datetime",
            year,
            month,
            day,
        })
    }
}

pub(crate) fn civil_datetime_with_decimal_second_policy(
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    second: &str,
    second_policy: CivilSecondPolicy,
) -> Result<ValidCivilMicrosecond, FieldError> {
    const FIELD: &str = "civil datetime";
    let second = second.trim();
    if second.is_empty() {
        return Err(FieldError::Missing { field: FIELD });
    }

    let (whole_second, microsecond) =
        decimal_second_to_subseconds(second, FIELD, MICROSECOND_FRACTION_DIGITS)?;
    civil_datetime_with_whole_microsecond_policy(
        CivilMinute {
            year,
            month,
            day,
            hour,
            minute,
        },
        whole_second,
        microsecond as i64,
        second_policy,
    )
}

/// Femtosecond-precision variant of
/// [`civil_datetime_with_decimal_second_policy`]: the decimal second keeps up
/// to 15 fractional digits (rounding on the 16th) split into whole
/// microseconds plus a femtosecond remainder, so sub-microsecond digits are
/// preserved instead of rounded into the microsecond count.
pub(crate) fn civil_datetime_with_femtosecond_policy(
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    second: &str,
    second_policy: CivilSecondPolicy,
) -> Result<ValidCivilFemtosecond, FieldError> {
    const FIELD: &str = "civil datetime";
    let second = second.trim();
    if second.is_empty() {
        return Err(FieldError::Missing { field: FIELD });
    }

    let (whole_second, femtosecond) =
        decimal_second_to_subseconds(second, FIELD, FEMTOSECOND_FRACTION_DIGITS)?;
    civil_datetime_with_whole_femtosecond_policy(
        CivilMinute {
            year,
            month,
            day,
            hour,
            minute,
        },
        whole_second,
        femtosecond,
        second_policy,
    )
}

fn civil_datetime_with_whole_microsecond_policy(
    minute_parts: CivilMinute,
    whole_second: i64,
    microsecond: i64,
    second_policy: CivilSecondPolicy,
) -> Result<ValidCivilMicrosecond, FieldError> {
    let civil = civil_datetime_with_whole_femtosecond_policy(
        minute_parts,
        whole_second,
        i128::from(microsecond) * FEMTOSECONDS_PER_MICROSECOND,
        second_policy,
    )?;
    Ok(ValidCivilMicrosecond {
        year: civil.year,
        month: civil.month,
        day: civil.day,
        hour: civil.hour,
        minute: civil.minute,
        second: civil.second,
        microsecond: civil.microsecond,
    })
}

fn civil_datetime_with_whole_femtosecond_policy(
    minute_parts: CivilMinute,
    whole_second: i64,
    mut femtosecond: i128,
    second_policy: CivilSecondPolicy,
) -> Result<ValidCivilFemtosecond, FieldError> {
    const FIELD: &str = "civil datetime";
    if !(0..=FEMTOSECONDS_PER_SECOND).contains(&femtosecond) {
        return Err(FieldError::InvalidCivilTime {
            field: FIELD,
            hour: minute_parts.hour,
            minute: minute_parts.minute,
            second: seconds_from_femtoseconds(
                i128::from(whole_second) * FEMTOSECONDS_PER_SECOND + femtosecond,
            ),
        });
    }

    let civil = civil_datetime_with_second_policy(
        minute_parts.year,
        minute_parts.month,
        minute_parts.day,
        minute_parts.hour,
        minute_parts.minute,
        whole_second as f64,
        second_policy,
    )?;

    let rounded_from_subsecond = femtosecond == FEMTOSECONDS_PER_SECOND;
    let leap_second_label_allowed = if matches!(
        second_policy,
        CivilSecondPolicy::Utc | CivilSecondPolicy::Glonass
    ) {
        let minute_end = civil_minute_end_s(
            second_policy,
            minute_parts.year,
            minute_parts.month,
            minute_parts.day,
            minute_parts.hour,
            minute_parts.minute,
        );
        // A UTC label at or past the end of its minute names no instant. A
        // minute that ends on a whole second keeps a label that reaches the
        // end only through rounding on the 16th fractional digit; it carries
        // below.
        let label = seconds_from_femtoseconds(
            i128::from(whole_second) * FEMTOSECONDS_PER_SECOND + femtosecond,
        );
        if label > minute_end || (label == minute_end && !rounded_from_subsecond) {
            return Err(FieldError::InvalidCivilTime {
                field: FIELD,
                hour: minute_parts.hour,
                minute: minute_parts.minute,
                second: label,
            });
        }
        minute_end > 60.0
    } else {
        second_policy.allows_leap_second_label()
            && is_utc_like_leap_second_label(
                minute_parts.year,
                minute_parts.month,
                minute_parts.day,
                minute_parts.hour,
                minute_parts.minute,
            )
    };

    let mut rounded_second = whole_second;
    if rounded_from_subsecond {
        rounded_second += 1;
        femtosecond = 0;
    }
    let microsecond = (femtosecond / FEMTOSECONDS_PER_MICROSECOND) as u32;
    let femtosecond = (femtosecond % FEMTOSECONDS_PER_MICROSECOND) as u32;

    if rounded_second <= 59 || (rounded_second == 60 && leap_second_label_allowed) {
        return Ok(ValidCivilFemtosecond {
            year: civil.year,
            month: civil.month,
            day: civil.day,
            hour: civil.hour,
            minute: civil.minute,
            second: rounded_second as u32,
            microsecond,
            femtosecond,
        });
    }

    if rounded_second == 60
        || (rounded_second == 61 && rounded_from_subsecond && leap_second_label_allowed)
    {
        let (year, month, day, hour, minute) =
            carry_to_next_minute(civil.year, civil.month, civil.day, civil.hour, civil.minute)?;
        return Ok(ValidCivilFemtosecond {
            year,
            month,
            day,
            hour,
            minute,
            second: 0,
            microsecond,
            femtosecond,
        });
    }

    Err(FieldError::InvalidCivilTime {
        field: FIELD,
        hour: minute_parts.hour,
        minute: minute_parts.minute,
        second: seconds_from_femtoseconds(
            i128::from(rounded_second) * FEMTOSECONDS_PER_SECOND
                + i128::from(microsecond) * FEMTOSECONDS_PER_MICROSECOND
                + i128::from(femtosecond),
        ),
    })
}

fn is_utc_like_leap_second_label(year: i64, month: i64, day: i64, hour: i64, minute: i64) -> bool {
    let (Ok(year), Ok(month), Ok(day), Ok(hour), Ok(minute)) = (
        i32::try_from(year),
        i32::try_from(month),
        i32::try_from(day),
        i32::try_from(hour),
        i32::try_from(minute),
    ) else {
        return false;
    };
    crate::astro::time::scales::is_utc_like_leap_second_label(year, month, day, hour, minute)
}

fn civil_minute_end_s(
    policy: CivilSecondPolicy,
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
) -> f64 {
    let (Ok(year), Ok(month), Ok(day), Ok(hour), Ok(minute)) = (
        i32::try_from(year),
        i32::try_from(month),
        i32::try_from(day),
        i32::try_from(hour),
        i32::try_from(minute),
    ) else {
        return 60.0;
    };
    use crate::astro::time::civil::civil_from_julian_day_number;
    use crate::astro::time::scales::{julian_day_number, utc_minute_end_s};
    if policy == CivilSecondPolicy::Glonass {
        if hour != 2 || minute != 59 {
            return 60.0;
        }
        let (year, month, day) =
            civil_from_julian_day_number(julian_day_number(year, month, day) - 1);
        return utc_minute_end_s(year as i32, month as i32, day as i32, 23, 59);
    }
    utc_minute_end_s(year, month, day, hour, minute)
}

/// Split a decimal-second string into its whole second and its fractional
/// part scaled to `fraction_digits` digits, rounding half-up on the digit
/// after the kept width. A `-0` whole second yields a negative fraction so
/// downstream range checks reject the value.
fn decimal_second_to_subseconds(
    second: &str,
    field: &'static str,
    fraction_digits: usize,
) -> Result<(i64, i128), FieldError> {
    let (whole, fraction) = second
        .split_once('.')
        .map_or((second, None), |(whole, fraction)| (whole, Some(fraction)));
    if whole.is_empty() {
        return Err(FieldError::FloatParse {
            field,
            value: second.to_string(),
        });
    }
    let negative_zero_whole = whole.starts_with('-');
    let whole = whole.parse::<i64>().map_err(|_| FieldError::FloatParse {
        field,
        value: second.to_string(),
    })?;
    let negative_zero_whole = negative_zero_whole && whole == 0;

    let Some(fraction) = fraction else {
        return Ok((whole, 0));
    };
    if fraction.is_empty() || !fraction.bytes().all(|b| b.is_ascii_digit()) {
        return Err(FieldError::FloatParse {
            field,
            value: second.to_string(),
        });
    }

    let mut subsecond = 0i128;
    for i in 0..fraction_digits {
        subsecond *= 10;
        subsecond += fraction
            .as_bytes()
            .get(i)
            .map_or(0, |b| i128::from(b - b'0'));
    }
    if fraction
        .as_bytes()
        .get(fraction_digits)
        .is_some_and(|b| b - b'0' >= 5)
    {
        subsecond += 1;
    }
    if negative_zero_whole {
        subsecond = -subsecond.max(1);
    }
    Ok((whole, subsecond))
}

fn carry_to_next_minute(
    mut year: i64,
    mut month: u32,
    mut day: u32,
    mut hour: u32,
    mut minute: u32,
) -> Result<(i64, u32, u32, u32, u32), FieldError> {
    minute += 1;
    if minute < 60 {
        return Ok((year, month, day, hour, minute));
    }
    minute = 0;
    hour += 1;
    if hour < 24 {
        return Ok((year, month, day, hour, minute));
    }
    hour = 0;
    day += 1;
    if i64::from(day) <= crate::astro::time::civil::days_in_month(year, i64::from(month)) {
        return Ok((year, month, day, hour, minute));
    }
    day = 1;
    month += 1;
    if month <= 12 {
        return Ok((year, month, day, hour, minute));
    }
    month = 1;
    year = year
        .checked_add(1)
        .ok_or_else(|| FieldError::InvalidCivilDate {
            field: "civil datetime",
            year,
            month: i64::from(month),
            day: i64::from(day),
        })?;
    validate_civil_year(year, i64::from(month), i64::from(day))?;
    Ok((year, month, day, hour, minute))
}

/// Labels in the 23:59 minute of the 13 days from 1960 to 1972 whose minute
/// ERFA 2.0.1 `eraDtf2d` ends somewhere other than 60 s, as
/// `(year, month, day)`, the second as decimal text, and whether 4.3.0 reads
/// the label as a civil time when it is not known to be UTC: every second
/// below 60, and a `:60` label below 61 s on the days whose next midnight has
/// a larger TAI-UTC in the 4.3.0 table. That table held TAI-UTC at 1.4228180 s
/// before 1961, so 1960-12-31 is not one of them, and TAI-UTC steps down at
/// 1961-08-01 and 1968-02-01.
#[cfg(test)]
pub(crate) fn pre_1972_day_end_labels() -> Vec<((i32, u8, u8), &'static str, bool)> {
    const DAYS: [((i32, u8, u8), bool); 13] = [
        ((1960, 12, 31), false),
        ((1961, 7, 31), false),
        ((1963, 10, 31), true),
        ((1964, 3, 31), true),
        ((1964, 8, 31), true),
        ((1964, 12, 31), true),
        ((1965, 2, 28), true),
        ((1965, 6, 30), true),
        ((1965, 8, 31), true),
        ((1968, 1, 31), false),
        ((1971, 12, 31), true),
        ((1972, 6, 30), true),
        ((1972, 12, 31), true),
    ];
    const SECONDS: [&str; 15] = [
        "59.89", "59.9", "59.94", "59.95", "59.97", "59.999", "60", "60.003", "60.004", "60.005",
        "60.1", "60.107", "60.108", "60.5", "60.999",
    ];
    DAYS.iter()
        .flat_map(|&(day, steps_up)| {
            SECONDS.iter().map(move |&text| {
                let second: f64 = text.parse().expect("decimal second");
                (day, text, second < 60.0 || (steps_up && second < 61.0))
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_quantity_helpers_accept_valid_inputs() {
        assert_eq!(finite_in_range(1.0, -1.0, 1.0, "bounded"), Ok(1.0));
        assert_eq!(fraction(0.0, "fraction"), Ok(0.0));
        assert_eq!(fraction(1.0, "fraction"), Ok(1.0));
        assert_eq!(second_of_day(86_399.999, "second_of_day"), Ok(86_399.999));
        assert_eq!(positive_step(0.25, "step"), Ok(0.25));
        assert_eq!(range_order(-1.0, 1.0, "range"), Ok(()));
        assert_eq!(range_order(1.0, 1.0, "range"), Ok(()));
        assert_eq!(clamp_magnitude(3.0, 2.0), 2.0);
        assert_eq!(clamp_magnitude(-3.0, 2.0), -2.0);
        assert_eq!(clamp_magnitude(1.5, 2.0), 1.5);
    }

    #[test]
    fn bounded_quantity_helpers_reject_bad_inputs() {
        assert!(matches!(
            fraction(50.0, "fraction"),
            Err(FieldError::OutOfRange {
                field: "fraction",
                min: 0.0,
                max: 1.0,
                upper_inclusive: true
            })
        ));
        assert!(matches!(
            second_of_day(crate::constants::SECONDS_PER_DAY, "second_of_day"),
            Err(FieldError::OutOfRange {
                field: "second_of_day",
                min: 0.0,
                max: crate::constants::SECONDS_PER_DAY,
                upper_inclusive: false
            })
        ));
        assert!(matches!(
            positive_step(0.0, "step"),
            Err(FieldError::NotPositive { field: "step" })
        ));
        assert!(matches!(
            range_order(2.0, 1.0, "range"),
            Err(FieldError::OutOfRange {
                field: "range",
                min: 2.0,
                max: 1.0,
                upper_inclusive: true
            })
        ));
        assert!(matches!(
            finite_in_range(f64::NAN, -1.0, 1.0, "bounded"),
            Err(FieldError::NonFinite { field: "bounded" })
        ));
    }

    #[test]
    fn covariance_psd_helper_accepts_positive_semidefinite_matrices() {
        let semidefinite = [[1.0, 1.0], [1.0, 1.0]];
        assert_eq!(validate_covariance_psd(&semidefinite, "covariance"), Ok(()));

        let scaled = [
            [4.0e12, 2.0e12, 0.0],
            [2.0e12, 1.0e12, 0.0],
            [0.0, 0.0, 3.0],
        ];
        assert_eq!(validate_covariance_psd(&scaled, "covariance"), Ok(()));
    }

    #[test]
    fn covariance_psd_helper_rejects_malformed_matrices() {
        let non_finite = [[1.0, f64::NAN], [f64::NAN, 1.0]];
        assert!(matches!(
            validate_covariance_psd(&non_finite, "covariance"),
            Err(FieldError::NonFinite {
                field: "covariance"
            })
        ));

        let asymmetric = [[1.0, 1.0e-5], [0.0, 1.0]];
        assert!(matches!(
            validate_covariance_psd(&asymmetric, "covariance"),
            Err(FieldError::NotPositive {
                field: "covariance"
            })
        ));

        let indefinite = [[1.0, 2.0], [2.0, 1.0]];
        assert!(matches!(
            validate_covariance_psd(&indefinite, "covariance"),
            Err(FieldError::NotPositive {
                field: "covariance"
            })
        ));
    }

    #[test]
    fn covariance_psd_rows_helper_matches_array_helper() {
        let valid = [vec![2.0, 0.25], vec![0.25, 1.0]];
        let valid_rows: Vec<&[f64]> = valid.iter().map(Vec::as_slice).collect();
        assert_eq!(
            validate_covariance_psd_rows(&valid_rows, "covariance"),
            Ok(())
        );

        let indefinite = [vec![1.0, 2.0], vec![2.0, 1.0]];
        let indefinite_rows: Vec<&[f64]> = indefinite.iter().map(Vec::as_slice).collect();
        assert!(matches!(
            validate_covariance_psd_rows(&indefinite_rows, "covariance"),
            Err(FieldError::NotPositive {
                field: "covariance"
            })
        ));
    }

    #[test]
    fn strictly_increasing_helper_rejects_nonfinite_and_nonmonotonic_values() {
        assert_eq!(require_strictly_increasing([1.0, 2.0, 3.0], "time"), Ok(()));
        assert!(matches!(
            require_strictly_increasing([1.0, 1.0], "time"),
            Err(FieldError::OutOfRange {
                field: "time",
                min: 1.0,
                max: 1.0,
                upper_inclusive: false
            })
        ));
        assert!(matches!(
            require_strictly_increasing([1.0, f64::NAN], "time"),
            Err(FieldError::NonFinite { field: "time" })
        ));
    }

    #[test]
    fn civil_datetime_uses_time_system_leap_second_policy() {
        let utc = civil_datetime_with_second_policy(
            2016,
            12,
            31,
            23,
            59,
            60.0,
            CivilSecondPolicy::UtcLike,
        )
        .expect("UTC-like civil time accepts a leap second label");
        assert_eq!(utc.second, 60.0);

        let utc_ordinary = civil_datetime_with_second_policy(
            2016,
            12,
            30,
            23,
            59,
            59.0,
            CivilSecondPolicy::UtcLike,
        )
        .expect("UTC-like civil time accepts an ordinary final minute second");
        assert_eq!(utc_ordinary.second, 59.0);

        assert!(matches!(
            civil_datetime_with_second_policy(
                2016,
                12,
                30,
                23,
                59,
                60.0,
                CivilSecondPolicy::UtcLike
            ),
            Err(FieldError::InvalidCivilTime {
                field: "civil datetime",
                hour: 23,
                minute: 59,
                second: 60.0
            })
        ));

        let gps = civil_datetime_with_second_policy(
            2016,
            12,
            31,
            23,
            59,
            59.0,
            CivilSecondPolicy::Continuous,
        )
        .expect("GPS-like civil time accepts an ordinary final minute second");
        assert_eq!(gps.second, 59.0);

        assert!(matches!(
            civil_datetime_with_second_policy(
                2016,
                12,
                31,
                23,
                59,
                60.0,
                CivilSecondPolicy::Continuous
            ),
            Err(FieldError::InvalidCivilTime {
                field: "civil datetime",
                hour: 23,
                minute: 59,
                second: 60.0
            })
        ));
        assert!(matches!(
            civil_datetime_with_second_policy(
                2016,
                12,
                31,
                23,
                59,
                61.0,
                CivilSecondPolicy::UtcLike
            ),
            Err(FieldError::InvalidCivilTime {
                field: "civil datetime",
                hour: 23,
                minute: 59,
                second: 61.0
            })
        ));
    }

    #[test]
    fn decimal_second_parser_carries_rounded_microseconds() {
        let ordinary = civil_datetime_with_decimal_second_policy(
            2026,
            6,
            17,
            4,
            32,
            "52.9999995",
            CivilSecondPolicy::Continuous,
        )
        .expect("rounded fractional second carries into second");
        assert_eq!(
            ordinary,
            ValidCivilMicrosecond {
                year: 2026,
                month: 6,
                day: 17,
                hour: 4,
                minute: 32,
                second: 53,
                microsecond: 0,
            }
        );

        let day_boundary = civil_datetime_with_decimal_second_policy(
            2026,
            6,
            17,
            23,
            59,
            "59.9999995",
            CivilSecondPolicy::Continuous,
        )
        .expect("rounded fractional second carries across day boundary");
        assert_eq!(
            day_boundary,
            ValidCivilMicrosecond {
                year: 2026,
                month: 6,
                day: 18,
                hour: 0,
                minute: 0,
                second: 0,
                microsecond: 0,
            }
        );

        let utc_ordinary_boundary = civil_datetime_with_decimal_second_policy(
            2026,
            6,
            17,
            23,
            59,
            "59.9999995",
            CivilSecondPolicy::UtcLike,
        )
        .expect("rounded UTC ordinary second carries across day boundary");
        assert_eq!(
            utc_ordinary_boundary,
            ValidCivilMicrosecond {
                year: 2026,
                month: 6,
                day: 18,
                hour: 0,
                minute: 0,
                second: 0,
                microsecond: 0,
            }
        );

        let utc_leap_boundary = civil_datetime_with_decimal_second_policy(
            2016,
            12,
            31,
            23,
            59,
            "59.9999995",
            CivilSecondPolicy::UtcLike,
        )
        .expect("rounded UTC leap-second label stays in the leap minute");
        assert_eq!(
            utc_leap_boundary,
            ValidCivilMicrosecond {
                year: 2016,
                month: 12,
                day: 31,
                hour: 23,
                minute: 59,
                second: 60,
                microsecond: 0,
            }
        );
    }

    #[test]
    fn decimal_second_parser_rejects_bad_fraction() {
        assert!(matches!(
            civil_datetime_with_decimal_second_policy(
                2026,
                6,
                17,
                4,
                32,
                "52.x",
                CivilSecondPolicy::Continuous
            ),
            Err(FieldError::FloatParse {
                field: "civil datetime",
                ..
            })
        ));
    }

    #[test]
    fn decimal_second_parser_rejects_negative_fractional_zero_second() {
        assert!(matches!(
            civil_datetime_with_decimal_second_policy(
                2026,
                6,
                17,
                4,
                32,
                "-0.1",
                CivilSecondPolicy::Continuous
            ),
            Err(FieldError::InvalidCivilTime {
                field: "civil datetime",
                hour: 4,
                minute: 32,
                second
            }) if (second + 0.1).abs() < f64::EPSILON
        ));

        let fractional_zero_second = civil_datetime_with_decimal_second_policy(
            2026,
            6,
            17,
            4,
            32,
            "0.1",
            CivilSecondPolicy::Continuous,
        )
        .expect("positive fractional zero second parses");
        assert_eq!(
            fractional_zero_second,
            ValidCivilMicrosecond {
                year: 2026,
                month: 6,
                day: 17,
                hour: 4,
                minute: 32,
                second: 0,
                microsecond: 100_000,
            }
        );

        let positive_second = civil_datetime_with_decimal_second_policy(
            2026,
            6,
            17,
            4,
            32,
            "52.1",
            CivilSecondPolicy::Continuous,
        )
        .expect("positive decimal second parses");
        assert_eq!(
            positive_second,
            ValidCivilMicrosecond {
                year: 2026,
                month: 6,
                day: 17,
                hour: 4,
                minute: 32,
                second: 52,
                microsecond: 100_000,
            }
        );
    }

    #[test]
    fn fixed_field_from_raw_matches_format_roundtrip() {
        let reference = |value: f64, width: Option<usize>, decimals: usize| {
            if !value.is_finite() {
                return true;
            }
            let text = format!("{value:.decimals$}");
            if width.is_some_and(|w| text.len() > w) {
                return false;
            }
            text.parse::<f64>() == Ok(value)
        };
        let tokens = [
            "0.000000",
            "-0.000000",
            "-0",
            "0",
            "+1.250000",
            "00.500000",
            ".500000",
            "12345.678901",
            "-12345.678901",
            "999999.999999",
            "-999999.999999",
            "1234567.890123",
            "-1234567.890123",
            "123456789.123456",
            "1.0000001",
            "1.0e-6",
            "1.0D-6",
            "1.0d+2",
            "999999999.000000",
            "-9999999.999999",
        ];
        for raw in tokens {
            let value = strict_f64(raw, "test").expect("valid test float");
            for width in [None, Some(8), Some(14), Some(16)] {
                for decimals in [0, 3, 6, 8] {
                    let want = reference(value, width, decimals);
                    assert_eq!(
                        representable_in_fixed_field(value, width, decimals),
                        want,
                        "plain raw={raw} width={width:?} decimals={decimals}"
                    );
                    assert_eq!(
                        representable_in_fixed_field_from_raw(raw, value, width, decimals),
                        want,
                        "from_raw raw={raw} width={width:?} decimals={decimals}"
                    );
                }
            }
        }
    }

    #[test]
    fn trim_fast_and_strict_parsers_match_str_trim_on_vertical_tab_and_unicode() {
        for byte in 0u8..=0x7f {
            let ch = byte as char;
            let samples = [
                format!("{ch}"),
                format!("{ch}123"),
                format!("123{ch}"),
                format!("{ch}123{ch}"),
                format!(" {ch}123{ch}\t"),
                format!("{ch}\u{00a0}123\u{2003}{ch}"),
            ];
            for sample in &samples {
                assert_eq!(
                    trim_fast(sample),
                    sample.trim(),
                    "trim_fast mismatch for byte 0x{byte:02x} in {sample:?}"
                );
                assert_eq!(
                    trim_end_fast(sample),
                    sample.trim_end(),
                    "trim_end_fast mismatch for byte 0x{byte:02x} in {sample:?}"
                );
            }
        }
        for sample in [
            "\u{0085}1.5\u{0085}",
            "\u{00a0}42\u{2003}",
            "\x0b1.5\x0b",
            " \x0b\t\r\n\x0c ",
        ] {
            assert_eq!(trim_fast(sample), sample.trim());
            assert_eq!(trim_end_fast(sample), sample.trim_end());
        }
        assert_eq!(strict_f64("\x0b1.5\x0b", "x"), Ok(1.5));
        assert_eq!(strict_int::<i64>("\x0b-42\x0b", "x"), Ok(-42));
        assert!(matches!(
            strict_f64("\x0b", "x"),
            Err(FieldError::Missing { field: "x" })
        ));
        assert!(matches!(
            strict_int::<i64>("\x0b", "x"),
            Err(FieldError::Missing { field: "x" })
        ));
    }
}
