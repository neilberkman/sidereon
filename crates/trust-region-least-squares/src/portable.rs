//! Portable binary64 scalar wrapper for `nalgebra` decompositions.
//!
//! `nalgebra` routes dynamic `f64` matrix products (`dim > 5`) through
//! `matrixmultiply::dgemm` (which selects CPU-specific microkernels at runtime)
//! and calls host `f64::hypot` / `f64::atan2` through `simba`. Wrapping `f64`
//! in `Portable` keeps the same binary64 arithmetic while selecting `nalgebra`'s
//! fixed-order scalar product loop and delegating every transcendental
//! operation to `libm`.

use std::fmt;
use std::num::ParseFloatError;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Sub, SubAssign,
};
use std::str::FromStr;

use approx::{AbsDiffEq, RelativeEq, UlpsEq};
use nalgebra::DMatrix;
use num_traits::{FromPrimitive, Num, One, Signed, ToPrimitive, Zero};
use simba::scalar::{ComplexField, Field, RealField, SubsetOf};
use simba::simd::{PrimitiveSimdValue, SimdValue};

use crate::trf::BackendError;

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

/// Transparent binary64 scalar that keeps `nalgebra` on fixed-order scalar
/// products and `libm` transcendentals on every target.
#[repr(transparent)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Portable(pub(crate) f64);

/// Thin SVD of a row-major `m x n` matrix through `Portable`.
#[allow(clippy::type_complexity)]
pub(crate) fn thin_svd(
    a: &[f64],
    m: usize,
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), BackendError> {
    if a.len() != m.saturating_mul(n) {
        return Err(BackendError::BadDimensions {
            expected_m: m,
            expected_n: n,
            got: a.len(),
        });
    }
    let k = m.min(n);
    let values: Vec<Portable> = a.iter().copied().map(Portable).collect();
    let matrix = DMatrix::from_row_slice(m, n, &values);
    let svd = matrix.svd(true, true);
    let u = svd
        .u
        .ok_or_else(|| BackendError::Failed("nalgebra SVD did not produce U".to_string()))?;
    let vt = svd
        .v_t
        .ok_or_else(|| BackendError::Failed("nalgebra SVD did not produce V^T".to_string()))?;

    let mut u_out = vec![0.0; m * k];
    for i in 0..m {
        for j in 0..k {
            u_out[i * k + j] = u[(i, j)].0;
        }
    }
    let s_out = svd.singular_values.iter().map(|v| v.0).collect();
    let mut vt_out = vec![0.0; k * n];
    for i in 0..k {
        for j in 0..n {
            vt_out[i * n + j] = vt[(i, j)].0;
        }
    }
    Ok((u_out, s_out, vt_out))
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
    fn from_str_radix(src: &str, _radix: u32) -> Result<Self, Self::FromStrRadixErr> {
        src.parse().map(Self)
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
        Some(Self(f64::from(value)))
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
            libm::fabs(self.0 - other.0) <= max_relative.0 * f64_max(self.0.abs(), other.0.abs())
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
        Self(crate::powi(self.0, exponent))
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
    use super::{f64_max, f64_min};

    #[test]
    fn f64_min_max_orders_signed_zero_and_canonicalizes_nan() {
        assert_eq!(f64_min(0.0, -0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(f64_min(-0.0, 0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(f64_max(0.0, -0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(f64_max(-0.0, 0.0).to_bits(), 0.0_f64.to_bits());

        assert_eq!(f64_min(f64::NAN, 1.5).to_bits(), 1.5_f64.to_bits());
        assert_eq!(f64_min(1.5, f64::NAN).to_bits(), 1.5_f64.to_bits());
        assert_eq!(f64_max(f64::NAN, 1.5).to_bits(), 1.5_f64.to_bits());
        assert_eq!(f64_max(1.5, f64::NAN).to_bits(), 1.5_f64.to_bits());

        let custom_nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let neg_nan = f64::from_bits(0xfff8_0000_0000_0001);
        assert_eq!(f64_min(custom_nan, neg_nan).to_bits(), f64::NAN.to_bits());
        assert_eq!(f64_max(custom_nan, neg_nan).to_bits(), f64::NAN.to_bits());
    }
}
