//! Portable scalar and linear-algebra boundary helpers.
//!
//! `nalgebra` selects architecture-specific matrixmultiply kernels for plain
//! `f64` dynamic matrices.  `Portable` keeps the same binary64 arithmetic while
//! making that dispatch ineligible, and routes every transcendental operation
//! through the Rust `libm` implementation.

use std::fmt;
use std::num::ParseFloatError;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Sub, SubAssign,
};
use std::str::FromStr;

use approx::{AbsDiffEq, RelativeEq, UlpsEq};
use nalgebra::{DMatrix, DVector, Dyn, SMatrix, SVector, SVD};
use num_traits::{FromPrimitive, Num, One, Signed, ToPrimitive, Zero};
use simba::scalar::{ComplexField, Field, RealField, SubsetOf};
use simba::simd::{PrimitiveSimdValue, SimdValue};
use trust_region_least_squares::trf::{BackendError, HostNumerics};

/// A transparent binary64 value used for portable nalgebra operations.
#[repr(transparent)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Portable(pub f64);

/// IEEE 754-2019 `minimumNumber` with deterministic signed-zero ordering
/// (`-0.0 < +0.0`) and canonical NaN when both operands are NaN.
#[inline]
pub(crate) fn f64_min(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        if b.is_nan() {
            f64::NAN
        } else {
            b
        }
    } else if b.is_nan() || a < b || (a == 0.0 && b == 0.0 && a.is_sign_negative()) {
        a
    } else {
        b
    }
}

/// IEEE 754-2019 `maximumNumber` with deterministic signed-zero ordering
/// (`+0.0 > -0.0`) and canonical NaN when both operands are NaN.
#[inline]
pub(crate) fn f64_max(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        if b.is_nan() {
            f64::NAN
        } else {
            b
        }
    } else if b.is_nan() || a > b || (a == 0.0 && b == 0.0 && a.is_sign_positive()) {
        a
    } else {
        b
    }
}

/// Total ordering for `f64` that treats every NaN (regardless of sign or
/// payload) as equal and strictly greater than `+infinity`.
///
/// Bare [`f64::total_cmp`] orders `-NaN < -infinity` and `+infinity < +NaN`,
/// which diverges across architectures because `0.0 / 0.0` and `inf - inf`
/// yield opposite-signed quiet NaNs on x86-64 (`-NaN`) and AArch64 (`+NaN`).
#[inline]
pub(crate) fn f64_cmp_nan_last(a: f64, b: f64) -> core::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => core::cmp::Ordering::Equal,
        (true, false) => core::cmp::Ordering::Greater,
        (false, true) => core::cmp::Ordering::Less,
        (false, false) => a.total_cmp(&b),
    }
}

/// Raise `base` to an integer power by repeated squaring, reproducing
/// `compiler-builtins`' `__powidf2` loop, multiplication order, and reciprocal
/// handling for negative exponents on every target.
#[inline]
pub(crate) fn powi(mut base: f64, exponent: i32) -> f64 {
    let reciprocal = exponent < 0;
    let mut power = exponent.unsigned_abs();
    let mut result = 1.0;
    loop {
        if power & 1 != 0 {
            result *= base;
        }
        power >>= 1;
        if power == 0 {
            break;
        }
        base *= base;
    }
    if reciprocal {
        1.0 / result
    } else {
        result
    }
}

/// Compute `(libm::sin(x), libm::cos(x))` with a single argument reduction,
/// reproducing separate `libm::sin(x)` and `libm::cos(x)` calls bit for bit
/// under the pinned `libm = "=0.2.16"`.
#[inline(always)]
pub(crate) fn sincos_exact(x: f64) -> (f64, f64) {
    let ix = (x.to_bits() >> 32) as u32 & 0x7fff_ffff;
    if ix <= 0x3fe9_21fb {
        if ix < 0x3e46_a09e {
            return (x, 1.0);
        }
        if ix < 0x3e50_0000 {
            return (x, libm::cos(x));
        }
    }
    libm::sincos(x)
}

/// Portable single-rounded fused multiply-add, inlining the hardware `fmadd`
/// instruction that `libm::fma` executes on `aarch64` NEON targets.
#[inline(always)]
pub(crate) fn fma_exact(x: f64, y: f64, z: f64) -> f64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        #[allow(clippy::disallowed_methods)]
        // `libm::fma` dispatches to a single `fmadd` instruction on aarch64 NEON;
        // inlining `f64::mul_add` emits the same IEEE-754 single-rounded instruction.
        x.mul_add(y, z)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        libm::fma(x, y, z)
    }
}

/// Core-owned numerical backend for the public trust-region solver.
///
/// The backend overrides only the operations that depend on the platform C
/// library: the thin SVD (routed through the same portable scalar as the
/// core covariance paths), `power`, `log1p`, and `atan`. The dot-product and
/// matrix-vector hooks are left declined on purpose: the solver's own
/// fallbacks are fixed-order scalar arithmetic that mirror the reference
/// implementation's summation shapes, so they are already portable, and
/// overriding them with a different order changed the reported terminal
/// gradient norm of converged fits without changing the solution. It is
/// zero-sized, so sharing one value across independent solves is free.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PortableNumerics;

impl HostNumerics for PortableNumerics {
    fn svd(
        &self,
        values: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), BackendError> {
        thin_svd(values, rows, cols).map_err(BackendError::Failed)
    }

    fn power(&self, values: &[f64], exponent: f64) -> Result<Option<Vec<f64>>, BackendError> {
        Ok(Some(
            values
                .iter()
                .copied()
                .map(|value| libm::pow(value, exponent))
                .collect(),
        ))
    }

    fn power_scalar(&self, base: f64, exponent: f64) -> Result<Option<f64>, BackendError> {
        Ok(Some(libm::pow(base, exponent)))
    }

    fn log1p(&self, value: f64) -> Result<Option<f64>, BackendError> {
        Ok(Some(libm::log1p(value)))
    }

    fn atan(&self, value: f64) -> Result<Option<f64>, BackendError> {
        Ok(Some(libm::atan(value)))
    }
}
/// Convert a row-major binary64 slice to a dynamic portable matrix.
///
/// # Panics
///
/// Panics if `values` does not hold `rows * cols` numbers, a product beyond
/// `usize::MAX` included.
#[inline]
pub fn matrix_from_row_slice(rows: usize, cols: usize, values: &[f64]) -> DMatrix<Portable> {
    assert_eq!(
        rows.checked_mul(cols),
        Some(values.len()),
        "the values do not fill the {rows} x {cols} matrix"
    );
    DMatrix::from_row_slice(
        rows,
        cols,
        &values.iter().copied().map(Portable).collect::<Vec<_>>(),
    )
}

/// Convert a binary64 dynamic matrix to the portable scalar representation.
#[inline]
pub fn matrix_from_f64(matrix: &DMatrix<f64>) -> DMatrix<Portable> {
    DMatrix::from_iterator(
        matrix.nrows(),
        matrix.ncols(),
        matrix.iter().copied().map(Portable),
    )
}

/// Convert a portable dynamic matrix back to binary64 without changing bits.
#[inline]
pub fn matrix_to_f64(matrix: &DMatrix<Portable>) -> DMatrix<f64> {
    DMatrix::from_iterator(
        matrix.nrows(),
        matrix.ncols(),
        matrix.iter().map(|value| value.0),
    )
}

/// Convert a binary64 dynamic vector to the portable scalar representation.
#[inline]
pub fn vector_from_f64(vector: &DVector<f64>) -> DVector<Portable> {
    DVector::from_iterator(vector.len(), vector.iter().copied().map(Portable))
}

/// Convert a portable dynamic vector back to binary64 without changing bits.
#[inline]
pub fn vector_to_f64(vector: &DVector<Portable>) -> DVector<f64> {
    DVector::from_iterator(vector.len(), vector.iter().map(|value| value.0))
}

/// Thin SVD of a row-major binary64 matrix using the portable scalar.
///
/// Values that do not fill `rows` by `cols` and a matrix without rows or
/// columns are refused.
#[allow(clippy::type_complexity)]
pub fn thin_svd(
    values: &[f64],
    rows: usize,
    cols: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    if values.len() != rows.saturating_mul(cols) {
        return Err(format!(
            "SVD input has length {}, expected {}x{}",
            values.len(),
            rows,
            cols
        ));
    }
    if values.is_empty() {
        return Err(format!("SVD input is empty: {rows}x{cols}"));
    }
    let matrix = matrix_from_row_slice(rows, cols, values);
    let svd = matrix.svd(true, true);
    let u = svd
        .u
        .ok_or_else(|| "portable SVD did not produce U".to_string())?;
    let vt = svd
        .v_t
        .ok_or_else(|| "portable SVD did not produce V^T".to_string())?;
    let k = rows.min(cols);
    let mut u_out = vec![0.0; rows * k];
    for row in 0..rows {
        for col in 0..k {
            u_out[row * k + col] = u[(row, col)].0;
        }
    }
    let s_out = svd.singular_values.iter().map(|value| value.0).collect();
    let mut vt_out = vec![0.0; k * cols];
    for row in 0..k {
        for col in 0..cols {
            vt_out[row * cols + col] = vt[(row, col)].0;
        }
    }
    Ok((u_out, s_out, vt_out))
}

/// A dynamic matrix product evaluated by the fixed-order portable scalar.
#[inline]
pub fn product(lhs: &DMatrix<f64>, rhs: &DMatrix<f64>) -> DMatrix<f64> {
    let lhs = matrix_from_f64(lhs);
    let rhs = matrix_from_f64(rhs);
    matrix_to_f64(&product_portable(&lhs, &rhs))
}

/// A dynamic matrix/vector product evaluated by the fixed-order portable scalar.
#[inline]
pub fn product_vector(lhs: &DMatrix<f64>, rhs: &DVector<f64>) -> DVector<f64> {
    let lhs = matrix_from_f64(lhs);
    let rhs = vector_from_f64(rhs);
    vector_to_f64(&product_vector_portable(&lhs, &rhs))
}

/// Dynamic product on the portable scalar. nalgebra's generic (non-`f64`)
/// path is a fixed-order scalar loop that accumulates each output cell over
/// ascending `k`; measured against a cache-blocked variant on the CI runner it
/// was as fast or faster at every size the solvers reach, so the plain path is
/// the kernel. Do not reorder the reduction: that changes binary64 rounding
/// and therefore the cross-platform contract.
fn product_portable(lhs: &DMatrix<Portable>, rhs: &DMatrix<Portable>) -> DMatrix<Portable> {
    lhs * rhs
}

fn product_vector_portable(lhs: &DMatrix<Portable>, rhs: &DVector<Portable>) -> DVector<Portable> {
    lhs * rhs
}

/// Fixed-size matrix product evaluated through the portable scalar.
#[inline]
pub fn product_fixed<const N: usize>(
    lhs: &SMatrix<f64, N, N>,
    rhs: &SMatrix<f64, N, N>,
) -> SMatrix<f64, N, N> {
    let lhs_portable = SMatrix::<Portable, N, N>::from_fn(|row, col| Portable(lhs[(row, col)]));
    let rhs_portable = SMatrix::<Portable, N, N>::from_fn(|row, col| Portable(rhs[(row, col)]));
    let product = lhs_portable * rhs_portable;
    SMatrix::from_fn(|row, col| product[(row, col)].0)
}

/// Whether the matrix has the shape a square factorization takes. nalgebra
/// panics for the others.
fn is_square_with_rows(matrix: &DMatrix<f64>) -> bool {
    matrix.is_square() && !matrix.is_empty()
}

/// Solve a dynamic square system through nalgebra's LU decomposition on the
/// portable scalar.
///
/// `None` for a singular matrix, for one that is not square or has no rows, and
/// for a right-hand side of another length.
#[inline]
pub fn solve_lu(lhs: &DMatrix<f64>, rhs: &DVector<f64>) -> Option<DVector<f64>> {
    if !is_square_with_rows(lhs) || rhs.len() != lhs.nrows() {
        return None;
    }
    matrix_from_f64(lhs)
        .lu()
        .solve(&vector_from_f64(rhs))
        .map(|solution| vector_to_f64(&solution))
}

/// Solve a fixed 6x6 system with six right-hand sides through `Portable`.
pub(crate) fn solve_lu6(
    lhs: &SMatrix<f64, 6, 6>,
    rhs: &SMatrix<f64, 6, 6>,
) -> Option<SMatrix<f64, 6, 6>> {
    lhs.map(Portable)
        .lu()
        .solve(&rhs.map(Portable))
        .map(|solution| solution.map(f64::from))
}

/// Cholesky solve for a dynamic positive-definite system through `Portable`.
///
/// `None` for a matrix that is not positive definite, not square or has no rows,
/// and for a right-hand side of another length.
#[inline]
pub fn solve_cholesky(lhs: &DMatrix<f64>, rhs: &DVector<f64>) -> Option<DVector<f64>> {
    if !is_square_with_rows(lhs) || rhs.len() != lhs.nrows() {
        return None;
    }
    matrix_from_f64(lhs)
        .cholesky()
        .map(|factor| vector_to_f64(&factor.solve(&vector_from_f64(rhs))))
}

/// Cholesky lower factor for a dynamic positive-definite matrix through
/// `Portable`.
///
/// `None` for a matrix that is not positive definite, not square or has no rows.
#[inline]
pub fn cholesky_lower_dynamic(lhs: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    if !is_square_with_rows(lhs) {
        return None;
    }
    matrix_from_f64(lhs)
        .cholesky()
        .map(|factor| matrix_to_f64(&factor.l()))
}

/// Symmetric eigendecomposition for a dynamic real matrix through `Portable`.
///
/// # Panics
///
/// Panics for a matrix without rows and for one that is not square.
#[inline]
pub fn symmetric_eigen_dynamic(matrix: &DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>) {
    let eigen = matrix_from_f64(matrix).symmetric_eigen();
    (
        matrix_to_f64(&eigen.eigenvectors),
        vector_to_f64(&eigen.eigenvalues),
    )
}

/// Symmetric eigendecomposition for a fixed-size 6x6 real matrix through
/// `Portable`.
#[inline]
pub fn symmetric_eigen6(matrix: &SMatrix<f64, 6, 6>) -> (SMatrix<f64, 6, 6>, SVector<f64, 6>) {
    let portable = SMatrix::<Portable, 6, 6>::from_fn(|row, col| Portable(matrix[(row, col)]));
    let eigen = portable.symmetric_eigen();
    (
        SMatrix::from_fn(|row, col| eigen.eigenvectors[(row, col)].0),
        SVector::from_fn(|row, _| eigen.eigenvalues[row].0),
    )
}

/// Cholesky lower factor for a fixed-size real matrix through `Portable`.
#[inline]
pub fn cholesky_lower<const N: usize>(matrix: &SMatrix<f64, N, N>) -> Option<SMatrix<f64, N, N>> {
    let portable = SMatrix::<Portable, N, N>::from_fn(|row, col| Portable(matrix[(row, col)]));
    portable
        .cholesky()
        .map(|factor| SMatrix::from_fn(|row, col| factor.l()[(row, col)].0))
}

/// SVD of a dynamic binary64 matrix through the portable scalar.
///
/// # Panics
///
/// Panics for a matrix without rows or columns.
#[inline]
pub fn svd(matrix: &DMatrix<f64>, compute_u: bool, compute_v: bool) -> SVD<Portable, Dyn, Dyn> {
    matrix_from_f64(matrix).svd(compute_u, compute_v)
}

impl Portable {
    /// Wraps a binary64 value without changing its bit pattern.
    #[inline]
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// Returns the wrapped binary64 value without changing its bit pattern.
    #[inline]
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl PartialOrd for Portable {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.0.partial_cmp(&other.0)
    }
}

impl fmt::Display for Portable {
    #[inline]
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl From<f64> for Portable {
    #[inline]
    fn from(value: f64) -> Self {
        Self(value)
    }
}

impl From<Portable> for f64 {
    #[inline]
    fn from(value: Portable) -> Self {
        value.0
    }
}

impl Add for Portable {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl AddAssign for Portable {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl Sub for Portable {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}

impl SubAssign for Portable {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}

impl Mul for Portable {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}

impl MulAssign for Portable {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        self.0 *= rhs.0;
    }
}

impl Div for Portable {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }
}

impl DivAssign for Portable {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        self.0 /= rhs.0;
    }
}

impl Rem for Portable {
    type Output = Self;

    #[inline]
    fn rem(self, rhs: Self) -> Self {
        Self(self.0 % rhs.0)
    }
}

impl RemAssign for Portable {
    #[inline]
    fn rem_assign(&mut self, rhs: Self) {
        self.0 %= rhs.0;
    }
}

impl Neg for Portable {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl Zero for Portable {
    #[inline]
    fn zero() -> Self {
        Self(0.0)
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.0 == 0.0
    }
}

impl One for Portable {
    #[inline]
    fn one() -> Self {
        Self(1.0)
    }
}

impl Num for Portable {
    type FromStrRadixErr = ParseFloatError;

    #[inline]
    fn from_str_radix(src: &str, radix: u32) -> Result<Self, Self::FromStrRadixErr> {
        if radix == 10 {
            src.parse().map(Self)
        } else {
            // The scalar is used for binary64 matrices; retain the standard
            // parser's error type while supporting the radix-independent path.
            src.parse().map(Self)
        }
    }
}

impl Signed for Portable {
    #[inline]
    fn abs(&self) -> Self {
        Self(libm::fabs(self.0))
    }

    #[inline]
    fn abs_sub(&self, other: &Self) -> Self {
        if self.0 <= other.0 {
            Self::zero()
        } else {
            Self(self.0 - other.0)
        }
    }

    #[inline]
    fn signum(&self) -> Self {
        Self(self.0.signum())
    }

    #[inline]
    fn is_positive(&self) -> bool {
        self.0 > 0.0
    }

    #[inline]
    fn is_negative(&self) -> bool {
        self.0 < 0.0
    }
}

impl ToPrimitive for Portable {
    #[inline]
    fn to_i64(&self) -> Option<i64> {
        self.0.to_i64()
    }

    #[inline]
    fn to_u64(&self) -> Option<u64> {
        self.0.to_u64()
    }

    #[inline]
    fn to_f64(&self) -> Option<f64> {
        Some(self.0)
    }

    #[inline]
    fn to_f32(&self) -> Option<f32> {
        Some(self.0 as f32)
    }
}

impl FromPrimitive for Portable {
    #[inline]
    fn from_i64(value: i64) -> Option<Self> {
        Some(Self(value as f64))
    }

    #[inline]
    fn from_u64(value: u64) -> Option<Self> {
        Some(Self(value as f64))
    }

    #[inline]
    fn from_f64(value: f64) -> Option<Self> {
        Some(Self(value))
    }

    #[inline]
    fn from_f32(value: f32) -> Option<Self> {
        Some(Self(value as f64))
    }
}

impl SubsetOf<Portable> for f64 {
    #[inline]
    fn to_superset(&self) -> Portable {
        Portable(*self)
    }

    #[inline]
    fn from_superset_unchecked(element: &Portable) -> Self {
        element.0
    }

    #[inline]
    fn is_in_subset(_: &Portable) -> bool {
        true
    }
}

impl SubsetOf<Portable> for f32 {
    #[inline]
    fn to_superset(&self) -> Portable {
        Portable(f64::from(*self))
    }

    #[inline]
    fn from_superset_unchecked(element: &Portable) -> Self {
        element.0 as f32
    }

    #[inline]
    fn is_in_subset(_: &Portable) -> bool {
        true
    }
}

impl SubsetOf<f64> for Portable {
    #[inline]
    fn to_superset(&self) -> f64 {
        self.0
    }

    #[inline]
    fn from_superset_unchecked(element: &f64) -> Self {
        Self(*element)
    }

    #[inline]
    fn is_in_subset(_: &f64) -> bool {
        true
    }
}

impl SubsetOf<f32> for Portable {
    #[inline]
    fn to_superset(&self) -> f32 {
        self.0 as f32
    }

    #[inline]
    fn from_superset_unchecked(element: &f32) -> Self {
        Self(f64::from(*element))
    }

    #[inline]
    fn is_in_subset(_: &f32) -> bool {
        true
    }
}

impl SubsetOf<Portable> for Portable {
    #[inline]
    fn to_superset(&self) -> Self {
        *self
    }

    #[inline]
    fn from_superset_unchecked(element: &Self) -> Self {
        *element
    }

    #[inline]
    fn is_in_subset(_: &Self) -> bool {
        true
    }
}

impl Field for Portable {}

impl SimdValue for Portable {
    const LANES: usize = 1;
    type Element = Self;
    type SimdBool = bool;

    #[inline]
    fn splat(value: Self::Element) -> Self {
        value
    }

    #[inline]
    fn extract(&self, _: usize) -> Self::Element {
        *self
    }

    #[inline]
    unsafe fn extract_unchecked(&self, _: usize) -> Self::Element {
        *self
    }

    #[inline]
    fn replace(&mut self, _: usize, value: Self::Element) {
        *self = value;
    }

    #[inline]
    unsafe fn replace_unchecked(&mut self, _: usize, value: Self::Element) {
        *self = value;
    }

    #[inline]
    fn select(self, condition: bool, other: Self) -> Self {
        if condition {
            self
        } else {
            other
        }
    }
}

impl PrimitiveSimdValue for Portable {}

impl AbsDiffEq for Portable {
    type Epsilon = Self;

    #[inline]
    fn default_epsilon() -> Self::Epsilon {
        Self(f64::EPSILON)
    }

    #[inline]
    fn abs_diff_eq(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        libm::fabs(self.0 - other.0) <= epsilon.0
    }

    #[inline]
    fn abs_diff_ne(&self, other: &Self, epsilon: Self::Epsilon) -> bool {
        !self.abs_diff_eq(other, epsilon)
    }
}

impl RelativeEq for Portable {
    #[inline]
    fn default_max_relative() -> Self::Epsilon {
        Self(f64::EPSILON)
    }

    #[inline]
    fn relative_eq(
        &self,
        other: &Self,
        epsilon: Self::Epsilon,
        max_relative: Self::Epsilon,
    ) -> bool {
        if self.abs_diff_eq(other, epsilon) {
            true
        } else {
            libm::fabs(self.0 - other.0) <= max_relative.0 * self.0.abs().max(other.0.abs())
        }
    }

    #[inline]
    fn relative_ne(
        &self,
        other: &Self,
        epsilon: Self::Epsilon,
        max_relative: Self::Epsilon,
    ) -> bool {
        !self.relative_eq(other, epsilon, max_relative)
    }
}

impl UlpsEq for Portable {
    #[inline]
    fn default_max_ulps() -> u32 {
        4
    }

    #[inline]
    fn ulps_eq(&self, other: &Self, epsilon: Self::Epsilon, max_ulps: u32) -> bool {
        if self.0.is_nan() || other.0.is_nan() {
            return false;
        }
        self.0.to_bits().abs_diff(other.0.to_bits()) <= u64::from(max_ulps)
            || self.abs_diff_eq(other, epsilon)
    }

    #[inline]
    fn ulps_ne(&self, other: &Self, epsilon: Self::Epsilon, max_ulps: u32) -> bool {
        !self.ulps_eq(other, epsilon, max_ulps)
    }
}

impl ComplexField for Portable {
    type RealField = Self;

    #[inline]
    fn from_real(re: Self) -> Self {
        re
    }

    #[inline]
    fn real(self) -> Self {
        self
    }

    #[inline]
    fn imaginary(self) -> Self {
        Self::zero()
    }

    #[inline]
    fn norm1(self) -> Self {
        self.abs()
    }

    #[inline]
    fn modulus(self) -> Self {
        self.abs()
    }

    #[inline]
    fn modulus_squared(self) -> Self {
        self * self
    }

    #[inline]
    fn argument(self) -> Self {
        if self >= Self::zero() {
            Self::zero()
        } else {
            Self::pi()
        }
    }

    #[inline]
    fn to_exp(self) -> (Self, Self) {
        if self >= Self::zero() {
            (self, Self::one())
        } else {
            (-self, -Self::one())
        }
    }

    #[inline]
    fn recip(self) -> Self {
        Self(self.0.recip())
    }

    #[inline]
    fn conjugate(self) -> Self {
        self
    }

    #[inline]
    fn scale(self, factor: Self) -> Self {
        self * factor
    }

    #[inline]
    fn unscale(self, factor: Self) -> Self {
        self / factor
    }

    #[inline]
    fn floor(self) -> Self {
        Self(libm::floor(self.0))
    }

    #[inline]
    fn ceil(self) -> Self {
        Self(libm::ceil(self.0))
    }

    #[inline]
    fn round(self) -> Self {
        Self(libm::round(self.0))
    }

    #[inline]
    fn trunc(self) -> Self {
        Self(libm::trunc(self.0))
    }

    #[inline]
    fn fract(self) -> Self {
        Self(self.0 - libm::trunc(self.0))
    }

    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self(libm::fma(self.0, a.0, b.0))
    }

    #[inline]
    fn abs(self) -> Self {
        Self(libm::fabs(self.0))
    }

    #[inline]
    fn hypot(self, other: Self) -> Self {
        Self(libm::hypot(self.0, other.0))
    }

    #[inline]
    fn powi(self, exponent: i32) -> Self {
        Self(powi(self.0, exponent))
    }

    #[inline]
    fn powf(self, exponent: Self) -> Self {
        Self(libm::pow(self.0, exponent.0))
    }

    #[inline]
    fn powc(self, exponent: Self) -> Self {
        self.powf(exponent)
    }

    #[inline]
    fn sqrt(self) -> Self {
        Self(libm::sqrt(self.0))
    }

    #[inline]
    fn try_sqrt(self) -> Option<Self> {
        if self >= Self::zero() {
            Some(self.sqrt())
        } else {
            None
        }
    }

    #[inline]
    fn exp(self) -> Self {
        Self(libm::exp(self.0))
    }

    #[inline]
    fn exp2(self) -> Self {
        Self(libm::exp2(self.0))
    }

    #[inline]
    fn exp_m1(self) -> Self {
        Self(libm::expm1(self.0))
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Self(libm::log1p(self.0))
    }

    #[inline]
    fn ln(self) -> Self {
        Self(libm::log(self.0))
    }

    #[inline]
    fn log(self, base: Self) -> Self {
        Self(libm::log(self.0) / libm::log(base.0))
    }

    #[inline]
    fn log2(self) -> Self {
        Self(libm::log2(self.0))
    }

    #[inline]
    fn log10(self) -> Self {
        Self(libm::log10(self.0))
    }

    #[inline]
    fn cbrt(self) -> Self {
        Self(libm::cbrt(self.0))
    }

    #[inline]
    fn sin(self) -> Self {
        Self(libm::sin(self.0))
    }

    #[inline]
    fn cos(self) -> Self {
        Self(libm::cos(self.0))
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        let (sin, cos) = libm::sincos(self.0);
        (Self(sin), Self(cos))
    }

    #[inline]
    fn tan(self) -> Self {
        Self(libm::tan(self.0))
    }

    #[inline]
    fn asin(self) -> Self {
        Self(libm::asin(self.0))
    }

    #[inline]
    fn acos(self) -> Self {
        Self(libm::acos(self.0))
    }

    #[inline]
    fn atan(self) -> Self {
        Self(libm::atan(self.0))
    }

    #[inline]
    fn sinh(self) -> Self {
        Self(libm::sinh(self.0))
    }

    #[inline]
    fn cosh(self) -> Self {
        Self(libm::cosh(self.0))
    }

    #[inline]
    fn tanh(self) -> Self {
        Self(libm::tanh(self.0))
    }

    #[inline]
    fn asinh(self) -> Self {
        Self(libm::asinh(self.0))
    }

    #[inline]
    fn acosh(self) -> Self {
        Self(libm::acosh(self.0))
    }

    #[inline]
    fn atanh(self) -> Self {
        Self(libm::atanh(self.0))
    }

    #[inline]
    fn is_finite(&self) -> bool {
        self.0.is_finite()
    }
}

impl RealField for Portable {
    #[inline]
    fn is_sign_positive(&self) -> bool {
        self.0.is_sign_positive()
    }

    #[inline]
    fn is_sign_negative(&self) -> bool {
        self.0.is_sign_negative()
    }

    #[inline]
    fn copysign(self, sign: Self) -> Self {
        Self(libm::copysign(self.0, sign.0))
    }

    #[inline]
    fn max(self, other: Self) -> Self {
        Self(f64_max(self.0, other.0))
    }

    #[inline]
    fn min(self, other: Self) -> Self {
        Self(f64_min(self.0, other.0))
    }

    #[inline]
    fn clamp(self, min: Self, max: Self) -> Self {
        Self(self.0.clamp(min.0, max.0))
    }

    #[inline]
    fn atan2(self, other: Self) -> Self {
        Self(libm::atan2(self.0, other.0))
    }

    #[inline]
    fn min_value() -> Option<Self> {
        Some(Self(f64::MIN))
    }

    #[inline]
    fn max_value() -> Option<Self> {
        Some(Self(f64::MAX))
    }

    #[inline]
    fn pi() -> Self {
        Self(std::f64::consts::PI)
    }

    #[inline]
    fn two_pi() -> Self {
        Self(std::f64::consts::PI + std::f64::consts::PI)
    }

    #[inline]
    fn frac_pi_2() -> Self {
        Self(std::f64::consts::FRAC_PI_2)
    }

    #[inline]
    fn frac_pi_3() -> Self {
        Self(std::f64::consts::FRAC_PI_3)
    }

    #[inline]
    fn frac_pi_4() -> Self {
        Self(std::f64::consts::FRAC_PI_4)
    }

    #[inline]
    fn frac_pi_6() -> Self {
        Self(std::f64::consts::FRAC_PI_6)
    }

    #[inline]
    fn frac_pi_8() -> Self {
        Self(std::f64::consts::FRAC_PI_8)
    }

    #[inline]
    fn frac_1_pi() -> Self {
        Self(std::f64::consts::FRAC_1_PI)
    }

    #[inline]
    fn frac_2_pi() -> Self {
        Self(std::f64::consts::FRAC_2_PI)
    }

    #[inline]
    fn frac_2_sqrt_pi() -> Self {
        Self(std::f64::consts::FRAC_2_SQRT_PI)
    }

    #[inline]
    fn e() -> Self {
        Self(std::f64::consts::E)
    }

    #[inline]
    fn log2_e() -> Self {
        Self(std::f64::consts::LOG2_E)
    }

    #[inline]
    fn log10_e() -> Self {
        Self(std::f64::consts::LOG10_E)
    }

    #[inline]
    fn ln_2() -> Self {
        Self(std::f64::consts::LN_2)
    }

    #[inline]
    fn ln_10() -> Self {
        Self(std::f64::consts::LN_10)
    }
}

impl FromStr for Portable {
    type Err = ParseFloatError;

    #[inline]
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        value.parse().map(Self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    #[should_panic(expected = "the values do not fill")]
    fn matrix_dimensions_whose_product_overflows_are_refused() {
        let half = 1 << (usize::BITS / 2);
        let _ = matrix_from_row_slice(half, half, &[]);
    }

    #[test]
    fn svd_dimensions_whose_product_overflows_are_refused() {
        for n in [1 << (usize::BITS / 2), usize::MAX] {
            assert!(thin_svd(&[], n, n).is_err());
            assert!(thin_svd(&[1.0], n, n).is_err());
        }
    }

    #[test]
    fn svd_of_a_matrix_without_rows_or_columns_is_refused() {
        for (rows, cols) in [(0, 0), (0, 3), (3, 0)] {
            assert_eq!(
                thin_svd(&[], rows, cols),
                Err(format!("SVD input is empty: {rows}x{cols}"))
            );
        }
    }

    #[test]
    fn portable_ulps_comparison_rejects_nan_payloads() {
        let epsilon = Portable::default_epsilon();
        let max_ulps = Portable::default_max_ulps();
        let quiet = Portable(f64::from_bits(0x7ff8_0000_0000_0000));
        let adjacent_quiet = Portable(f64::from_bits(0x7ff8_0000_0000_0001));
        let signaling = Portable(f64::from_bits(0x7ff0_0000_0000_0001));
        let infinity = Portable(f64::INFINITY);

        for (left, right) in [
            (quiet, quiet),
            (quiet, adjacent_quiet),
            (signaling, infinity),
            (infinity, signaling),
        ] {
            assert!(!left.ulps_eq(&right, epsilon, max_ulps));
            assert!(left.ulps_ne(&right, epsilon, max_ulps));
        }
    }

    #[derive(Default)]
    struct LossHookProbe {
        log1p_inputs: RefCell<Vec<f64>>,
        atan_inputs: RefCell<Vec<f64>>,
    }

    impl HostNumerics for LossHookProbe {
        fn svd(
            &self,
            values: &[f64],
            rows: usize,
            cols: usize,
        ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), BackendError> {
            PortableNumerics.svd(values, rows, cols)
        }

        fn log1p(&self, value: f64) -> Result<Option<f64>, BackendError> {
            self.log1p_inputs.borrow_mut().push(value);
            Ok(Some(17.0 + value))
        }

        fn atan(&self, value: f64) -> Result<Option<f64>, BackendError> {
            self.atan_inputs.borrow_mut().push(value);
            Ok(Some(23.0 + value))
        }
    }

    fn samples(count: usize) -> Vec<f64> {
        let mut state = 0x9e3779b97f4a7c15_u64;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(0xd1342543de82ef95)
                    .wrapping_add(0xa4093822299f31d0);
                let fraction = f64::from_bits(0x3ff0000000000000 | (state >> 12)) - 1.0;
                let signed = if state & 1 == 0 { fraction } else { -fraction };
                signed * 64.0
            })
            .collect()
    }

    fn repeated_square(value: f64, exponent: i32) -> f64 {
        let negative = exponent < 0;
        let mut power = exponent.unsigned_abs();
        let mut base = value;
        let mut result = 1.0;
        while power != 0 {
            if power & 1 != 0 {
                result *= base;
            }
            base *= base;
            power >>= 1;
        }
        if negative {
            1.0 / result
        } else {
            result
        }
    }

    #[test]
    fn arithmetic_is_a_bit_copy_of_binary64() {
        let mut values = samples(128);
        values.extend([0.0, -0.0, 1.25, -3.5, f64::MIN_POSITIVE, f64::MAX]);
        for &left in &values {
            for &right in &values {
                assert_eq!(
                    (Portable(left) + Portable(right)).0.to_bits(),
                    (left + right).to_bits()
                );
                assert_eq!(
                    (Portable(left) - Portable(right)).0.to_bits(),
                    (left - right).to_bits()
                );
                assert_eq!(
                    (Portable(left) * Portable(right)).0.to_bits(),
                    (left * right).to_bits()
                );
                assert_eq!(
                    (Portable(left) / Portable(right)).0.to_bits(),
                    (left / right).to_bits()
                );
                assert_eq!(
                    Portable(left).partial_cmp(&Portable(right)),
                    left.partial_cmp(&right)
                );
                assert_eq!(Portable(left) < Portable(right), left < right);
                assert_eq!(Portable(left) <= Portable(right), left <= right);
                assert_eq!(Portable(left) > Portable(right), left > right);
                assert_eq!(Portable(left) >= Portable(right), left >= right);
            }
        }
    }

    #[test]
    fn transcendental_delegates_match_libm() {
        for value in samples(128) {
            let portable = Portable(value);
            assert_eq!(portable.sin().0.to_bits(), libm::sin(value).to_bits());
            assert_eq!(portable.cos().0.to_bits(), libm::cos(value).to_bits());
            let (sin, cos) = portable.sin_cos();
            let (expected_sin, expected_cos) = libm::sincos(value);
            assert_eq!(sin.0.to_bits(), expected_sin.to_bits());
            assert_eq!(cos.0.to_bits(), expected_cos.to_bits());
            assert_eq!(portable.tan().0.to_bits(), libm::tan(value).to_bits());
            assert_eq!(portable.sinh().0.to_bits(), libm::sinh(value).to_bits());
            assert_eq!(portable.cosh().0.to_bits(), libm::cosh(value).to_bits());
            assert_eq!(portable.tanh().0.to_bits(), libm::tanh(value).to_bits());
            assert_eq!(portable.asinh().0.to_bits(), libm::asinh(value).to_bits());
            assert_eq!(portable.cbrt().0.to_bits(), libm::cbrt(value).to_bits());
            assert_eq!(
                portable.hypot(portable).0.to_bits(),
                libm::hypot(value, value).to_bits()
            );
            assert_eq!(portable.sqrt().0.to_bits(), libm::sqrt(value).to_bits());
            assert_eq!(portable.exp().0.to_bits(), libm::exp(value).to_bits());
            assert_eq!(portable.exp2().0.to_bits(), libm::exp2(value).to_bits());
            assert_eq!(portable.exp_m1().0.to_bits(), libm::expm1(value).to_bits());
            assert_eq!(portable.atan().0.to_bits(), libm::atan(value).to_bits());
            assert_eq!(
                portable.atan2(portable).0.to_bits(),
                libm::atan2(value, value).to_bits()
            );
            let positive = value.abs() + 0.25;
            assert_eq!(
                Portable(positive).ln().0.to_bits(),
                libm::log(positive).to_bits()
            );
            assert_eq!(
                Portable(positive).log2().0.to_bits(),
                libm::log2(positive).to_bits()
            );
            assert_eq!(
                Portable(positive).log10().0.to_bits(),
                libm::log10(positive).to_bits()
            );
            assert_eq!(
                Portable(value / 64.0).asin().0.to_bits(),
                libm::asin(value / 64.0).to_bits()
            );
            assert_eq!(
                Portable(value / 64.0).acos().0.to_bits(),
                libm::acos(value / 64.0).to_bits()
            );
            assert_eq!(
                Portable(value / 64.0).atanh().0.to_bits(),
                libm::atanh(value / 64.0).to_bits()
            );
            assert_eq!(
                Portable(value / 64.0 + 0.5).ln_1p().0.to_bits(),
                libm::log1p(value / 64.0 + 0.5).to_bits()
            );
            assert_eq!(
                Portable(value / 64.0 + 1.0).acosh().0.to_bits(),
                libm::acosh(value / 64.0 + 1.0).to_bits()
            );
            let exponent = (value as i32) % 8;
            assert_eq!(
                Portable(value).powi(exponent).0.to_bits(),
                repeated_square(value, exponent).to_bits()
            );
            assert_eq!(
                Portable(positive).powf(Portable(value / 8.0)).0.to_bits(),
                libm::pow(positive, value / 8.0).to_bits()
            );
            assert_eq!(
                Portable(positive).log(Portable(positive + 0.5)).0.to_bits(),
                (libm::log(positive) / libm::log(positive + 0.5)).to_bits()
            );
        }
    }

    #[test]
    fn portable_loss_backend_hooks_are_consulted() {
        use trust_region_least_squares::loss::{Loss, LossFunction};

        let probe = LossHookProbe::default();
        let cauchy = LossFunction::new(Loss::Cauchy, 1.0)
            .evaluate_with(&[0.5], &probe)
            .expect("Cauchy hook");
        assert_eq!(probe.log1p_inputs.borrow().as_slice(), &[0.25]);
        assert_eq!(cauchy.rho0, vec![17.25]);

        let arctan = LossFunction::new(Loss::Arctan, 1.0)
            .evaluate_with(&[0.5], &probe)
            .expect("Arctan hook");
        assert_eq!(probe.atan_inputs.borrow().as_slice(), &[0.25]);
        assert_eq!(arctan.rho0, vec![23.25]);

        assert_eq!(
            PortableNumerics
                .log1p(0.25)
                .expect("portable log1p")
                .expect("supplied log1p")
                .to_bits(),
            libm::log1p(0.25).to_bits()
        );
        assert_eq!(
            PortableNumerics
                .atan(0.25)
                .expect("portable atan")
                .expect("supplied atan")
                .to_bits(),
            libm::atan(0.25).to_bits()
        );
    }

    #[test]
    fn portable_fma_matches_libm() {
        let values = samples(128);
        for (index, &left) in values.iter().enumerate() {
            let right = values[(index * 37) % values.len()];
            let addend = values[(index * 71 + 11) % values.len()];
            assert_eq!(
                Portable(left)
                    .mul_add(Portable(right), Portable(addend))
                    .0
                    .to_bits(),
                libm::fma(left, right, addend).to_bits()
            );
        }
    }

    fn naive_product(lhs: &DMatrix<Portable>, rhs: &DMatrix<Portable>) -> DMatrix<Portable> {
        let mut result = DMatrix::zeros(lhs.nrows(), rhs.ncols());
        for row in 0..lhs.nrows() {
            for col in 0..rhs.ncols() {
                let mut sum = Portable::zero();
                for k in 0..lhs.ncols() {
                    sum += lhs[(row, k)] * rhs[(k, col)];
                }
                result[(row, col)] = sum;
            }
        }
        result
    }

    #[test]
    fn products_are_bit_identical_to_naive_reduction() {
        let mut state = 0x243f6a8885a308d3_u64;
        for _ in 0..1_000 {
            state = state
                .wrapping_mul(0x9e3779b97f4a7c15)
                .wrapping_add(0xbf58476d1ce4e5b9);
            let rows = (state as usize % 71) + 1;
            state = state
                .wrapping_mul(0x9e3779b97f4a7c15)
                .wrapping_add(0xbf58476d1ce4e5b9);
            let inner = (state as usize % 71) + 1;
            state = state
                .wrapping_mul(0x9e3779b97f4a7c15)
                .wrapping_add(0xbf58476d1ce4e5b9);
            let cols = (state as usize % 71) + 1;

            let mut next_value = || {
                state = state
                    .wrapping_mul(0xd1342543de82ef95)
                    .wrapping_add(0xa4093822299f31d0);
                let fraction = f64::from_bits(0x3ff0000000000000 | (state >> 12)) - 1.0;
                if state & 1 == 0 {
                    fraction
                } else {
                    -fraction
                }
            };
            let lhs = DMatrix::from_fn(rows, inner, |_, _| Portable(next_value()));
            let rhs = DMatrix::from_fn(inner, cols, |_, _| Portable(next_value()));
            let expected = naive_product(&lhs, &rhs);
            let got = product_portable(&lhs, &rhs);
            assert_eq!(got.nrows(), expected.nrows());
            assert_eq!(got.ncols(), expected.ncols());
            for (actual, wanted) in got.iter().zip(expected.iter()) {
                assert_eq!(
                    actual.0.to_bits(),
                    wanted.0.to_bits(),
                    "blocked product changed a reduction at {rows}x{inner} by {inner}x{cols}"
                );
            }

            let rhs_vector =
                DVector::from_iterator(inner, (0..inner).map(|_| Portable(next_value())));
            let expected_vector = DVector::from_iterator(
                rows,
                (0..rows).map(|row| {
                    let mut sum = Portable::zero();
                    for k in 0..inner {
                        sum += lhs[(row, k)] * rhs_vector[k];
                    }
                    sum
                }),
            );
            let got_vector = product_vector_portable(&lhs, &rhs_vector);
            for (actual, wanted) in got_vector.iter().zip(expected_vector.iter()) {
                assert_eq!(actual.0.to_bits(), wanted.0.to_bits());
            }
        }
    }

    #[test]
    fn powi_handles_edge_cases_and_reciprocal_order() {
        assert_eq!(powi(0.0, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(powi(-0.0, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(powi(f64::INFINITY, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(powi(f64::NEG_INFINITY, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(powi(f64::NAN, 0).to_bits(), 1.0_f64.to_bits());

        assert_eq!(powi(-0.0, 1).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(powi(-0.0, 2).to_bits(), 0.0_f64.to_bits());
        assert_eq!(powi(-0.0, 3).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(powi(-0.0, -1).to_bits(), f64::NEG_INFINITY.to_bits());
        assert_eq!(powi(-0.0, -2).to_bits(), f64::INFINITY.to_bits());
        assert_eq!(powi(-0.0, -3).to_bits(), f64::NEG_INFINITY.to_bits());

        assert_eq!(powi(f64::NEG_INFINITY, -1).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(powi(f64::NEG_INFINITY, -2).to_bits(), 0.0_f64.to_bits());
        assert_eq!(powi(-1.0, i32::MIN).to_bits(), 1.0_f64.to_bits());
        assert_eq!(powi(-1.0, i32::MAX).to_bits(), (-1.0_f64).to_bits());
        assert_eq!(powi(2.0, -1024).to_bits(), 0.0_f64.to_bits());
        assert_eq!(powi(0.5, 1074).to_bits(), 1_u64);
        assert_eq!(powi(0.5, -1023).to_bits(), powi(2.0, 1023).to_bits());
        assert!(powi(f64::NAN, 3).is_nan());
        assert!(powi(f64::NAN, -3).is_nan());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn powi_matches_compiler_builtins_bit_for_bit_on_linux() {
        #[allow(clippy::disallowed_methods)]
        fn std_powi_runtime(base: f64, exponent: i32) -> f64 {
            std::hint::black_box(base).powi(std::hint::black_box(exponent))
        }

        let assert_same = |base: f64, exponent: i32| {
            let actual = powi(base, exponent);
            let expected = std_powi_runtime(base, exponent);
            if expected.is_nan() {
                assert!(
                    actual.is_nan(),
                    "expected NaN for base={base:?} exp={exponent}, got {actual:?}"
                );
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "mismatch for base={base:?} ({:#018x}) exp={exponent}: actual={:#018x} expected={:#018x}",
                    base.to_bits(),
                    actual.to_bits(),
                    expected.to_bits(),
                );
            }
        };

        let special_bases = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            2.0,
            -2.0,
            3.0,
            -3.0,
            10.0,
            -10.0,
            6_378.137,
            26_560.0,
            1.0e-200,
            -1.0e-200,
            1.0e-50,
            1.0e-10,
            0.999_999_999_999_999_9,
            1.000_000_000_000_000_2,
            1.0e10,
            1.0e50,
            1.0e200,
            -1.0e200,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::MAX,
            -f64::MAX,
            f64::from_bits(1),
            f64::from_bits(0x8000_0000_0000_0001),
            f64::from_bits(0x0008_0000_0000_0000),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let extreme_exponents = [
            i32::MIN,
            i32::MIN + 1,
            -1_000_000,
            -65_537,
            -65_536,
            -65_535,
            -1_075,
            -1_074,
            -1_025,
            -1_024,
            -1_023,
            -1_022,
            -512,
            -256,
            -128,
            -100,
            100,
            128,
            256,
            512,
            1_022,
            1_023,
            1_024,
            1_025,
            1_074,
            1_075,
            65_535,
            65_536,
            65_537,
            1_000_000,
            i32::MAX - 1,
            i32::MAX,
        ];

        for &base in &special_bases {
            for exponent in -64..=64 {
                assert_same(base, exponent);
            }
            for &exponent in &extreme_exponents {
                assert_same(base, exponent);
            }
        }

        // Sweep deterministic pseudo-random bases spanning subnormals, small
        // fractions, unit neighborhood, orbital radii, and large magnitudes.
        let mut state = 0x517c_c1b7_2722_0a95_u64;
        let mut next_u64 = || {
            state = state
                .wrapping_mul(0xd134_2543_de82_ef95)
                .wrapping_add(0xa409_3822_299f_31d0);
            state
        };
        let mut random_bases = Vec::with_capacity(512);
        for idx in 0..512 {
            let bits = next_u64();
            let sign = (bits & 1) << 63;
            let mantissa = bits >> 12;
            let biased_exp: u64 = match idx % 8 {
                0 => 0,                   // subnormal
                1 => 1 + (bits % 128),    // tiny normal
                2 => 900 + (bits % 100),  // small normal
                3 => 1022 + (bits % 3),   // near 1.0
                4 => 1034 + (bits % 6),   // ~2^11..2^16 (Earth / GPS radii)
                5 => 1050 + (bits % 100), // medium-large normal
                6 => 1800 + (bits % 246), // huge normal
                _ => (bits >> 1) % 2047,  // full finite range
            };
            random_bases.push(f64::from_bits(sign | (biased_exp << 52) | mantissa));
        }
        for &base in &random_bases {
            for exponent in -64..=64 {
                assert_same(base, exponent);
            }
            for &exponent in &[
                i32::MIN,
                -1024,
                -1023,
                -300,
                -100,
                100,
                300,
                1023,
                1024,
                i32::MAX,
            ] {
                assert_same(base, exponent);
            }
        }
    }

    #[test]
    fn portable_min_max_orders_signed_zero_and_canonicalizes_nan() {
        assert_eq!(
            Portable(0.0).max(Portable(-0.0)).0.to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            Portable(-0.0).max(Portable(0.0)).0.to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            Portable(0.0).min(Portable(-0.0)).0.to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            Portable(-0.0).min(Portable(0.0)).0.to_bits(),
            (-0.0_f64).to_bits()
        );
        let payload_nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let neg_nan = f64::from_bits(0xfff8_0000_0000_0001);
        assert_eq!(
            Portable(payload_nan).min(Portable(neg_nan)).0.to_bits(),
            f64::NAN.to_bits()
        );
        assert_eq!(
            Portable(payload_nan).max(Portable(neg_nan)).0.to_bits(),
            f64::NAN.to_bits()
        );
    }

    #[test]
    fn f64_cmp_nan_last_orders_all_nans_last_and_equal() {
        use core::cmp::Ordering;

        let nans = [
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7ff8_0000_0000_0001),
            f64::from_bits(0xfff8_0000_0000_0042),
        ];
        let ordered = [f64::NEG_INFINITY, -1.0, -0.0, 0.0, 1.0, f64::INFINITY];

        for i in 0..ordered.len() {
            for j in 0..ordered.len() {
                assert_eq!(f64_cmp_nan_last(ordered[i], ordered[j]), i.cmp(&j));
            }
            for &nan in &nans {
                assert_eq!(f64_cmp_nan_last(ordered[i], nan), Ordering::Less);
                assert_eq!(f64_cmp_nan_last(nan, ordered[i]), Ordering::Greater);
            }
        }
        for &a in &nans {
            for &b in &nans {
                assert_eq!(f64_cmp_nan_last(a, b), Ordering::Equal);
            }
        }
    }

    #[test]
    fn sincos_exact_matches_separate_sin_cos_bits() {
        let assert_same = |x: f64| {
            let (s, c) = sincos_exact(x);
            let want_s = libm::sin(x);
            let want_c = libm::cos(x);
            if want_s.is_nan() {
                assert!(s.is_nan(), "x={x:?} expected NaN sin");
            } else {
                assert_eq!(
                    s.to_bits(),
                    want_s.to_bits(),
                    "sin mismatch for x={x:?} ({:#018x}): got {:#018x}, want {:#018x}",
                    x.to_bits(),
                    s.to_bits(),
                    want_s.to_bits()
                );
            }
            if want_c.is_nan() {
                assert!(c.is_nan(), "x={x:?} expected NaN cos");
            } else {
                assert_eq!(
                    c.to_bits(),
                    want_c.to_bits(),
                    "cos mismatch for x={x:?} ({:#018x}): got {:#018x}, want {:#018x}",
                    x.to_bits(),
                    c.to_bits(),
                    want_c.to_bits()
                );
            }
        };

        let specials = [
            0.0,
            -0.0,
            f64::from_bits(1),
            f64::from_bits(0x8000_0000_0000_0001),
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(0x3e46_a09d_ffff_ffff),
            f64::from_bits(0x3e46_a09e_0000_0000),
            f64::from_bits(0x3e46_a09e_0000_0001),
            f64::from_bits(0x3e46_a09e_ffff_ffff),
            f64::from_bits(0x3e4f_ffff_ffff_ffff),
            f64::from_bits(0x3e50_0000_0000_0000),
            f64::from_bits(0x3e50_0000_0000_0001),
            f64::from_bits(0xbe46_a09e_0000_0000),
            f64::from_bits(0xbe4f_ffff_ffff_ffff),
            f64::from_bits(0xbe50_0000_0000_0000),
            f64::from_bits(0x3fe9_21fb_5444_2d18),
            f64::from_bits(0x3fe9_21fb_ffff_ffff),
            f64::from_bits(0x3fe9_21fc_0000_0000),
            core::f64::consts::FRAC_PI_4,
            core::f64::consts::FRAC_PI_2,
            core::f64::consts::PI,
            core::f64::consts::TAU,
            -core::f64::consts::FRAC_PI_4,
            -core::f64::consts::PI,
            1.0e-12,
            1.0e-8,
            1.0e-6,
            0.123456789,
            100.0,
            1.0e6,
            1.0e12,
            -1.0e12,
            1.0e100,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &x in &specials {
            assert_same(x);
        }

        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for idx in 0..2048 {
            state = state
                .wrapping_mul(0xd134_2543_de82_ef95)
                .wrapping_add(0xa409_3822_299f_31d0);
            let sign = (state & 1) << 63;
            let mantissa = state >> 12;
            let exp: u64 = match idx % 6 {
                0 => 994 + (state % 6),  // spans 0x3e4..0x3e5 boundary
                1 => 1018 + (state % 6), // near pi/4..2pi
                2 => 1024 + (state % 12),
                3 => 1040 + (state % 40),
                4 => 0,
                _ => (state >> 2) % 2047,
            };
            assert_same(f64::from_bits(sign | (exp << 52) | mantissa));
        }
    }

    #[test]
    fn fma_exact_matches_libm_fma_bits() {
        let assert_same = |x: f64, y: f64, z: f64| {
            let got = fma_exact(x, y, z);
            let want = libm::fma(x, y, z);
            if want.is_nan() {
                assert!(got.is_nan(), "({x:?}, {y:?}, {z:?}) expected NaN");
            } else {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "fma mismatch for ({x:?}, {y:?}, {z:?})"
                );
            }
        };
        let vals = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            1.0 + f64::EPSILON,
            1.0e-16,
            1.0e16,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for &x in &vals {
            for &y in &vals {
                for &z in &vals {
                    assert_same(x, y, z);
                }
            }
        }

        // Exact single-rounding identities where non-fused `x * y + z` diverges:
        // cancellation below 1 ULP, intermediate product overflow, and signed-zero underflow.
        assert_eq!(
            fma_exact(1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0).to_bits(),
            (-libm::scalbn(1.0, -104)).to_bits()
        );
        assert_eq!(
            fma_exact(
                libm::scalbn(1.0, 512),
                libm::scalbn(1.0, 512),
                -libm::scalbn(1.0, 1023)
            )
            .to_bits(),
            libm::scalbn(1.0, 1023).to_bits()
        );
        assert_eq!(
            fma_exact(f64::from_bits(1), -f64::from_bits(1), 0.0).to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            fma_exact(f64::from_bits(1), f64::from_bits(1), -0.0).to_bits(),
            0.0_f64.to_bits()
        );
    }
}
