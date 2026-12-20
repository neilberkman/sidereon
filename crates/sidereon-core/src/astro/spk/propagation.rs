//! SPICELIB two-body propagation and scaled conic helpers for SPK types 5, 15 and 17.

use super::interpolation::round_bigint_pow2;
use super::{all_finite, SpkError};
use crate::astro::body_frames::spice_math::{
    brcktd, cspice_pi, scaled_cross, scaled_dot, scaled_norm_3, scaled_sum3, scaled_vhat_s, Mat3,
    ScaledF64,
};
use crate::astro::math::dyadic::binary64_integer;
use core::cmp::Ordering;
use libm::{asin, cbrt, cos, cosh, exp, floor, frexp, ldexp, log, sin, sinh, sqrt};
use num_bigint::{BigInt, BigUint, Sign};
use num_traits::{ToPrimitive, Zero};
use std::sync::OnceLock;

/// SPICELIB `VDOT` returning both the binary64 result and whether every
/// intermediate stayed finite.
#[inline]
pub(super) fn vdot_checked(a: [f64; 3], b: [f64; 3]) -> (f64, bool) {
    let p0 = a[0] * b[0];
    let p1 = a[1] * b[1];
    let p2 = a[2] * b[2];
    let s01 = p0 + p1;
    let sum = s01 + p2;
    let ok = all_finite(&[p0, p1, p2, s01, sum]);
    (sum, ok)
}

/// SPICELIB `VCRSS` returning both the binary64 result and whether every
/// intermediate stayed finite.
#[inline]
pub(super) fn vcross_checked(a: [f64; 3], b: [f64; 3]) -> ([f64; 3], bool) {
    let p0a = a[1] * b[2];
    let p0b = a[2] * b[1];
    let p1a = a[2] * b[0];
    let p1b = a[0] * b[2];
    let p2a = a[0] * b[1];
    let p2b = a[1] * b[0];
    let out = [p0a - p0b, p1a - p1b, p2a - p2b];
    let ok = all_finite(&[p0a, p0b, p1a, p1b, p2a, p2b, out[0], out[1], out[2]]);
    (out, ok)
}

/// SPICELIB `VNORM` returning both the binary64 norm and whether every
/// intermediate stayed finite.
#[inline]
pub(super) fn vnorm_checked(v: [f64; 3]) -> (f64, bool) {
    if !all_finite(&v) {
        return (f64::NAN, false);
    }
    let vmax = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if vmax == 0.0 {
        return (0.0, true);
    }
    let d0 = v[0] / vmax;
    let d1 = v[1] / vmax;
    let d2 = v[2] / vmax;
    let s0 = d0 * d0;
    let s1 = d1 * d1;
    let s2 = d2 * d2;
    let mag = vmax * (s0 + s1 + s2).sqrt();
    (mag, mag.is_finite())
}

/// SPICELIB `VHAT`/`VHATIP` returning both the binary64 unit vector and whether
/// every intermediate stayed finite.
#[inline]
pub(super) fn vhat_checked(v: [f64; 3]) -> ([f64; 3], bool) {
    let (mag, mag_ok) = vnorm_checked(v);
    if !mag_ok {
        return ([0.0; 3], false);
    }
    if mag == 0.0 {
        return ([0.0; 3], true);
    }
    let u = [v[0] / mag, v[1] / mag, v[2] / mag];
    (u, all_finite(&u))
}

/// SPICELIB `VPROJ` returning both the binary64 projection and whether every
/// intermediate stayed finite.
#[inline]
pub(super) fn vproj_checked(a: [f64; 3], b: [f64; 3]) -> ([f64; 3], bool) {
    if !all_finite(&a) || !all_finite(&b) {
        return ([0.0; 3], false);
    }
    let biga = a[0].abs().max(a[1].abs()).max(a[2].abs());
    let bigb = b[0].abs().max(b[1].abs()).max(b[2].abs());
    if biga == 0.0 || bigb == 0.0 {
        return ([0.0; 3], true);
    }
    let r = [b[0] / bigb, b[1] / bigb, b[2] / bigb];
    let t = [a[0] / biga, a[1] / biga, a[2] / biga];
    let tr0 = t[0] * r[0];
    let tr1 = t[1] * r[1];
    let tr2 = t[2] * r[2];
    let tr01 = tr0 + tr1;
    let tr = tr01 + tr2;
    let rr0 = r[0] * r[0];
    let rr1 = r[1] * r[1];
    let rr2 = r[2] * r[2];
    let rr01 = rr0 + rr1;
    let rr = rr01 + rr2;
    let num = tr * biga;
    let scale = num / rr;
    let out = [scale * r[0], scale * r[1], scale * r[2]];
    let ok = all_finite(&[num, scale, out[0], out[1], out[2]]);
    (out, ok)
}

/// SPICELIB `VSEP` returning both the binary64 angular separation and whether
/// every intermediate stayed finite.
#[inline]
pub(super) fn vsep_checked(v1: [f64; 3], v2: [f64; 3]) -> (f64, bool) {
    let (u1, u1_ok) = vhat_checked(v1);
    if !u1_ok {
        return (0.0, false);
    }
    if u1 == [0.0; 3] {
        return (0.0, true);
    }
    let (u2, u2_ok) = vhat_checked(v2);
    if !u2_ok {
        return (0.0, false);
    }
    if u2 == [0.0; 3] {
        return (0.0, true);
    }
    let (dp, dp_ok) = vdot_checked(u1, u2);
    if !dp_ok {
        return (0.0, false);
    }
    if dp > 0.0 {
        let diff = [u1[0] - u2[0], u1[1] - u2[1], u1[2] - u2[2]];
        let (d, d_ok) = vnorm_checked(diff);
        let half_d = d * 0.5;
        let angle = asin(half_d) * 2.0;
        let ok =
            d_ok && half_d <= 1.0 && all_finite(&[diff[0], diff[1], diff[2], d, half_d, angle]);
        (angle, ok)
    } else if dp < 0.0 {
        let sum = [u1[0] + u2[0], u1[1] + u2[1], u1[2] + u2[2]];
        let (d, d_ok) = vnorm_checked(sum);
        let half_d = d * 0.5;
        let rem = asin(half_d) * 2.0;
        let angle = cspice_pi() - rem;
        let ok =
            d_ok && half_d <= 1.0 && all_finite(&[sum[0], sum[1], sum[2], d, half_d, rem, angle]);
        (angle, ok)
    } else {
        (cspice_pi() / 2.0, true)
    }
}

/// SPICELIB `MXV` returning both the binary64 result and whether every
/// intermediate stayed finite.
#[inline]
pub(super) fn mxv_checked(m: &Mat3, v: [f64; 3]) -> ([f64; 3], bool) {
    let mut out = [0.0; 3];
    let mut ok = all_finite(&v);
    for i in 0..3 {
        let p0 = m[i][0] * v[0];
        let p1 = m[i][1] * v[1];
        let p2 = m[i][2] * v[2];
        let s01 = p0 + p1;
        let sum = s01 + p2;
        out[i] = sum;
        if ok && !all_finite(&[p0, p1, p2, s01, sum]) {
            ok = false;
        }
    }
    (out, ok)
}

/// f2c `d_mod(x, y)` returning both the binary64 result and whether every
/// intermediate stayed finite.
#[inline]
pub(super) fn d_mod_checked(x: f64, y: f64) -> (f64, bool) {
    let q = x / y;
    let quotient = if q >= 0.0 { floor(q) } else { -floor(-q) };
    let prod = y * quotient;
    let rem = x - prod;
    let ok = y != 0.0 && all_finite(&[q, quotient, prod, rem]);
    (rem, ok)
}

#[inline]
pub(super) fn scaled_abs(x: ScaledF64) -> ScaledF64 {
    if x.m < 0.0 {
        x.neg()
    } else {
        x
    }
}

/// Total order on finite `ScaledF64` values.
#[inline]
pub(super) fn scaled_cmp(a: ScaledF64, b: ScaledF64) -> Ordering {
    let sa = if a.m > 0.0 {
        1i8
    } else if a.m < 0.0 {
        -1i8
    } else {
        0i8
    };
    let sb = if b.m > 0.0 {
        1i8
    } else if b.m < 0.0 {
        -1i8
    } else {
        0i8
    };
    match sa.cmp(&sb) {
        Ordering::Equal => match sa {
            0 => Ordering::Equal,
            1 => a.e.cmp(&b.e).then_with(|| a.m.total_cmp(&b.m)),
            _ => b.e.cmp(&a.e).then_with(|| a.m.total_cmp(&b.m)),
        },
        ord => ord,
    }
}

/// Exact dyadic rational `(-1)^neg * mag * 2^exp2` for lossless angle formation
/// and Payne-Hanek range reduction above `f64::MAX`.
#[derive(Clone)]
pub(super) struct ExactDyadic {
    neg: bool,
    mag: BigUint,
    exp2: i64,
}

impl ExactDyadic {
    pub(super) fn zero() -> Self {
        Self {
            neg: false,
            mag: BigUint::ZERO,
            exp2: 0,
        }
    }

    fn normalize(&mut self) {
        if self.mag.is_zero() {
            self.neg = false;
            self.exp2 = 0;
            return;
        }
        if let Some(tz) = self.mag.trailing_zeros() {
            if tz > 0 {
                self.mag >>= tz;
                self.exp2 += tz as i64;
            }
        }
    }

    pub(super) fn from_f64(value: f64) -> Self {
        if value == 0.0 {
            return Self::zero();
        }
        let (sig, shift) = binary64_integer(value).expect("finite binary64");
        let mut out = Self {
            neg: sig < 0,
            mag: BigUint::from(sig.unsigned_abs()),
            exp2: shift as i64 - 1074,
        };
        out.normalize();
        out
    }

    pub(super) fn from_scaled_f64(value: ScaledF64) -> Self {
        if value.m == 0.0 {
            return Self::zero();
        }
        let sig = ldexp(value.m.abs(), 53) as u64;
        let mut out = Self {
            neg: value.m < 0.0,
            mag: BigUint::from(sig),
            exp2: i64::from(value.e) - 53,
        };
        out.normalize();
        out
    }

    pub(super) fn is_zero(&self) -> bool {
        self.mag.is_zero()
    }

    pub(super) fn msb_exp(&self) -> i64 {
        debug_assert!(!self.mag.is_zero());
        self.exp2 + self.mag.bits() as i64 - 1
    }

    pub(super) fn diff(a: f64, b: f64) -> Self {
        Self::from_f64(a).sub(&Self::from_f64(b))
    }

    pub(super) fn add(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let min_e = self.exp2.min(other.exp2);
        let to_int = |d: &Self| {
            let sign = if d.neg { Sign::Minus } else { Sign::Plus };
            BigInt::from_biguint(sign, d.mag.clone()) << ((d.exp2 - min_e) as usize)
        };
        let sum = to_int(self) + to_int(other);
        let (sign, mag) = sum.into_parts();
        let mut out = Self {
            neg: sign == Sign::Minus,
            mag,
            exp2: min_e,
        };
        out.normalize();
        out
    }

    pub(super) fn sub(&self, other: &Self) -> Self {
        if other.is_zero() {
            return self.clone();
        }
        self.add(&Self {
            neg: !other.neg,
            mag: other.mag.clone(),
            exp2: other.exp2,
        })
    }

    pub(super) fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = Self {
            neg: self.neg ^ other.neg,
            mag: &self.mag * &other.mag,
            exp2: self.exp2 + other.exp2,
        };
        out.normalize();
        out
    }

    pub(super) fn to_scaled_f64(&self) -> ScaledF64 {
        if self.is_zero() {
            return ScaledF64::ZERO;
        }
        let bits = self.mag.bits() as usize;
        let msb = self.msb_exp();
        let mut sig = if bits <= 53 {
            self.mag.to_u64().unwrap() << (53 - bits)
        } else {
            let drop = bits - 53;
            let mut s = (&self.mag >> drop).to_u64().unwrap();
            let half_bit = (drop - 1) as u64;
            if self.mag.bit(half_bit) {
                let sticky = self.mag.trailing_zeros().is_some_and(|tz| tz < half_bit);
                if sticky || (s & 1) != 0 {
                    s += 1;
                }
            }
            s
        };
        let mut e = msb + 1;
        if sig == (1u64 << 53) {
            sig >>= 1;
            e += 1;
        }
        let m = ldexp(sig as f64, -53);
        ScaledF64 {
            m: if self.neg { -m } else { m },
            e: e as i32,
        }
    }
}

/// Floor of `atan(1 / k) * 2^bits` via alternating integer series.
fn atan_inv_fixed(k: u64, bits: usize) -> BigUint {
    let extra = 32usize;
    let total = bits + extra;
    let k2 = k * k;
    let mut term = (BigUint::from(1u8) << total) / k;
    let mut pos = term.clone();
    let mut neg = BigUint::ZERO;
    let mut denom = 1u64;
    let mut subtract = true;
    while !term.is_zero() {
        term /= k2;
        denom += 2;
        let piece = &term / denom;
        if piece.is_zero() {
            break;
        }
        if subtract {
            neg += piece;
        } else {
            pos += piece;
        }
        subtract = !subtract;
    }
    (pos - neg) >> extra
}

/// Floor of `pi * 2^bits` via Machin's formula `16 * atan(1/5) - 4 * atan(1/239)`.
fn pi_fixed(bits: usize) -> BigUint {
    let a5 = atan_inv_fixed(5, bits + 16);
    let a239 = atan_inv_fixed(239, bits + 16);
    ((a5 << 4) - (a239 << 2)) >> 16
}

/// Cached `floor((2 / pi) * 2^bits)` for Payne-Hanek range reduction.
fn two_over_pi_fixed(bits: usize) -> BigUint {
    const CACHED_BITS: usize = 3072;
    static CACHED: OnceLock<BigUint> = OnceLock::new();
    let compute = |b: usize| {
        let pi_b = pi_fixed(b + 32);
        (BigUint::from(2u8) << (2 * b + 32)) / pi_b
    };
    if bits <= CACHED_BITS {
        let full = CACHED.get_or_init(|| compute(CACHED_BITS));
        full >> (CACHED_BITS - bits)
    } else {
        compute(bits)
    }
}

fn half_pi_160() -> &'static BigUint {
    static HALF_PI: OnceLock<BigUint> = OnceLock::new();
    HALF_PI.get_or_init(|| pi_fixed(160) >> 1)
}

/// Split `value * 2^exp2` into a 106-bit double-double `(hi, lo)`.
fn split_bigint_pow2_dd(value: &BigInt, exp2: i64) -> (f64, f64) {
    let hi = round_bigint_pow2(value, exp2);
    if hi == 0.0 || !hi.is_finite() {
        return (hi, 0.0);
    }
    let (mh, sh) = binary64_integer(hi).expect("finite rounded double");
    let hi_exp = sh as i64 - 1074;
    if hi_exp < exp2 {
        return (hi, 0.0);
    }
    let rem = value - (BigInt::from(mh) << ((hi_exp - exp2) as usize));
    let lo = round_bigint_pow2(&rem, exp2);
    (hi, lo)
}

/// Exact Payne-Hanek reduction of `x` modulo `pi / 2`.
///
/// Returns `(quadrant & 3, r_signed, exp_r, guard)` where
/// `x == (4*k + quadrant) * (pi / 2) + r_signed * 2^exp_r` with
/// `|r_signed * 2^exp_r| <= pi / 4` and `exp_r = -(guard + 160)`.
fn reduce_exact_mod_half_pi(x: &ExactDyadic) -> (u8, BigInt, i64, usize) {
    debug_assert!(!x.is_zero());
    let mut guard = 160usize;
    loop {
        let int_bits = (x.msb_exp() + 2).max(0) as usize;
        let inv_bits = int_bits + guard;
        let inv = two_over_pi_fixed(inv_bits);
        let shift = (inv_bits as i64 - x.exp2) as usize;
        let prod = &x.mag * &inv;
        let q = &prod >> shift;
        let drop_low = shift - guard;
        let mask = (BigUint::from(1u8) << guard) - 1u8;
        let frac_top = (&prod >> drop_low) & mask;
        let half = BigUint::from(1u8) << (guard - 1);
        let one = BigUint::from(1u8) << guard;
        let (q_round, f_neg, f_mag) = if frac_top >= half {
            (q + 1u8, true, one - frac_top)
        } else {
            (q, false, frac_top)
        };
        if f_mag.bits() < 112 && guard < 16384 {
            guard *= 2;
            continue;
        }
        let r_big = &f_mag * half_pi_160();
        let exp_r = -(guard as i64) - 160;
        let mut q_mod4 = (q_round.to_u64_digits().first().copied().unwrap_or(0) & 3) as u8;
        let mut r_signed =
            BigInt::from_biguint(if f_neg { Sign::Minus } else { Sign::Plus }, r_big);
        if x.neg {
            q_mod4 = (4 - q_mod4) & 3;
            r_signed = -r_signed;
        }
        return (q_mod4, r_signed, exp_r, guard);
    }
}

/// Evaluate `(sin(x), cos(x))` for an exact dyadic rational `x` of arbitrary
/// magnitude against true `pi`.
pub(super) fn exact_dyadic_sin_cos(x: &ExactDyadic) -> (ScaledF64, ScaledF64) {
    if x.is_zero() {
        return (ScaledF64::ZERO, ScaledF64::ONE);
    }
    if x.msb_exp() < -1021 {
        return (x.to_scaled_f64(), ScaledF64::ONE);
    }
    if x.msb_exp() < -1 {
        let sign = if x.neg { Sign::Minus } else { Sign::Plus };
        let signed = BigInt::from_biguint(sign, x.mag.clone());
        let (r_hi, r_lo) = split_bigint_pow2_dd(&signed, x.exp2);
        let s_val = sin(r_hi) + cos(r_hi) * r_lo;
        let c_val = cos(r_hi) - sin(r_hi) * r_lo;
        return (ScaledF64::from_f64(s_val), ScaledF64::from_f64(c_val));
    }
    let (q_mod4, r_signed, exp_r, _) = reduce_exact_mod_half_pi(x);
    let (r_hi, r_lo) = split_bigint_pow2_dd(&r_signed, exp_r);
    let (sr, cr) = if !r_hi.is_normal() && !r_signed.is_zero() {
        let (sign, mag) = r_signed.into_parts();
        let mut d = ExactDyadic {
            neg: sign == Sign::Minus,
            mag,
            exp2: exp_r,
        };
        d.normalize();
        (d.to_scaled_f64(), ScaledF64::ONE)
    } else {
        let s_val = sin(r_hi) + cos(r_hi) * r_lo;
        let c_val = cos(r_hi) - sin(r_hi) * r_lo;
        (ScaledF64::from_f64(s_val), ScaledF64::from_f64(c_val))
    };
    match q_mod4 {
        0 => (sr, cr),
        1 => (cr, sr.neg()),
        2 => (sr.neg(), cr.neg()),
        _ => (cr.neg(), sr),
    }
}

/// Exact 106-bit remainder of `x` modulo `2 * pi` in `(-pi, pi]`.
pub(super) fn exact_dyadic_rem_twopi(x: &ExactDyadic) -> (f64, f64) {
    if x.is_zero() {
        return (0.0, 0.0);
    }
    if x.msb_exp() < 1 {
        let sign = if x.neg { Sign::Minus } else { Sign::Plus };
        let signed = BigInt::from_biguint(sign, x.mag.clone());
        return split_bigint_pow2_dd(&signed, x.exp2);
    }
    let (q_mod4, r_signed, exp_r, guard) = reduce_exact_mod_half_pi(x);
    let half_pi_at_r = BigInt::from(half_pi_160().clone()) << guard;
    let rem = match q_mod4 {
        0 => r_signed,
        1 => half_pi_at_r + r_signed,
        2 => {
            let pi_at_r = half_pi_at_r << 1;
            if r_signed.sign() != Sign::Plus {
                pi_at_r + r_signed
            } else {
                r_signed - pi_at_r
            }
        }
        _ => r_signed - half_pi_at_r,
    };
    split_bigint_pow2_dd(&rem, exp_r)
}

/// Evaluate `(sin((et - epoch) * rate), cos((et - epoch) * rate))`.
///
/// Whenever the binary64 difference and product are finite and normal (or
/// exact zero), calls `libm::sin`/`libm::cos` directly without pre-reduction,
/// matching CSPICE. Otherwise forms the exact dyadic product and reduces
/// against true `pi`.
pub(super) fn exact_f64_sin_cos_product(et: f64, epoch: f64, rate: f64) -> (ScaledF64, ScaledF64) {
    let dt = et - epoch;
    let prod = dt * rate;
    if dt.is_finite()
        && prod.is_finite()
        && (prod.is_normal() || (prod == 0.0 && (dt == 0.0 || rate == 0.0)))
    {
        return (
            ScaledF64::from_f64(sin(prod)),
            ScaledF64::from_f64(cos(prod)),
        );
    }
    let angle = ExactDyadic::diff(et, epoch).mul(&ExactDyadic::from_f64(rate));
    exact_dyadic_sin_cos(&angle)
}

/// Evaluate `(sin(x), cos(x))` for any `ScaledF64` angle.
///
/// Whenever `x` represents a finite normal binary64 value, evaluates
/// `libm::sin` and `libm::cos` directly without pre-reduction, matching C
/// routines. Below normal range (`|x| < 2^-1021`), preserves `sin(x) = x` and
/// `cos(x) = 1` in `ScaledF64`. Above `f64::MAX`, reduces exactly against
/// enough binary digits of `pi`.
pub(super) fn scaled_sin_cos(x: ScaledF64) -> (ScaledF64, ScaledF64) {
    if x.m == 0.0 {
        return (ScaledF64::ZERO, ScaledF64::ONE);
    }
    if x.e < -1021 {
        return (x, ScaledF64::ONE);
    }
    let xf = x.to_f64();
    if xf.is_finite() {
        return (ScaledF64::from_f64(sin(xf)), ScaledF64::from_f64(cos(xf)));
    }
    exact_dyadic_sin_cos(&ExactDyadic::from_scaled_f64(x))
}

/// Angular separation between two `ScaledF64` vectors, keeping tiny
/// separations in `ScaledF64` without underflowing to binary64 zero.
pub(super) fn scaled_vsep_s(v1: [ScaledF64; 3], v2: [ScaledF64; 3]) -> ScaledF64 {
    let Some(u1) = scaled_vhat_s(v1) else {
        return ScaledF64::ZERO;
    };
    let Some(u2) = scaled_vhat_s(v2) else {
        return ScaledF64::ZERO;
    };
    let dp = scaled_dot(u1, u2);
    if dp.m > 0.0 {
        let diff = [u1[0].sub(u2[0]), u1[1].sub(u2[1]), u1[2].sub(u2[2])];
        let d = scaled_norm_3(diff);
        if d.m == 0.0 || d.e < -26 {
            d
        } else {
            ScaledF64::from_f64(asin(d.half().to_f64().min(1.0)) * 2.0)
        }
    } else if dp.m < 0.0 {
        let sum = [u1[0].add(u2[0]), u1[1].add(u2[1]), u1[2].add(u2[2])];
        let d = scaled_norm_3(sum);
        let rem = if d.m == 0.0 {
            0.0
        } else if d.e < -26 {
            d.to_f64()
        } else {
            asin(d.half().to_f64().min(1.0)) * 2.0
        };
        ScaledF64::from_f64(cspice_pi() - rem)
    } else {
        ScaledF64::from_f64(cspice_pi() * 0.5)
    }
}

/// Overflow- and underflow-free Rodrigues rotation (`VROTV`) in `ScaledF64`.
pub(super) fn scaled_vrotv(
    v: [ScaledF64; 3],
    axis: [ScaledF64; 3],
    theta: ScaledF64,
) -> [ScaledF64; 3] {
    let Some(axis_u) = scaled_vhat_s(axis) else {
        return v;
    };
    let proj_scale = scaled_dot(v, axis_u);
    let p = [
        proj_scale.mul(axis_u[0]),
        proj_scale.mul(axis_u[1]),
        proj_scale.mul(axis_u[2]),
    ];
    let normal = [v[0].sub(p[0]), v[1].sub(p[1]), v[2].sub(p[2])];
    let cross = scaled_cross(axis_u, normal);
    let (s, c) = scaled_sin_cos(theta);
    [
        scaled_sum3(c.mul(normal[0]), s.mul(cross[0]), p[0]),
        scaled_sum3(c.mul(normal[1]), s.mul(cross[1]), p[1]),
        scaled_sum3(c.mul(normal[2]), s.mul(cross[2]), p[2]),
    ]
}

/// Evaluate `PROP2B` on the SPICELIB binary64 path when every intermediate is
/// finite and no SPICELIB error condition triggers; otherwise return `None` so
/// callers run [`prop2b_scaled_state`].
pub(super) fn prop2b_native_checked(gm: f64, initial: [f64; 6], dt: f64) -> Option<[f64; 6]> {
    let [x0, y0, z0, vx0, vy0, vz0] = initial;
    let position = [x0, y0, z0];
    let velocity = [vx0, vy0, vz0];
    if !all_finite(&[x0, y0, z0, vx0, vy0, vz0, gm, dt])
        || gm <= 0.0
        || position == [0.0; 3]
        || velocity == [0.0; 3]
    {
        return None;
    }
    let (r0, r0_ok) = vnorm_checked(position);
    let (rv, rv_ok) = vdot_checked(position, velocity);
    let (momentum, h_ok) = vcross_checked(position, velocity);
    let (h2, h2_ok) = vdot_checked(momentum, momentum);
    if !(r0_ok && rv_ok && h_ok && h2_ok && r0 > 0.0 && h2 > 0.0) {
        return None;
    }
    if dt == 0.0 {
        return Some(initial);
    }
    let (tmp, tmp_ok) = vcross_checked(velocity, momentum);
    let gmi = 1.0 / gm;
    let ri = -1.0 / r0;
    let mut eqvec = [0.0; 3];
    let mut eq_ok = tmp_ok && all_finite(&[gmi, ri]);
    for i in 0..3 {
        let t1 = gmi * tmp[i];
        let t2 = ri * position[i];
        let s = t1 + t2;
        if eq_ok && !all_finite(&[t1, t2, s]) {
            eq_ok = false;
        }
        eqvec[i] = s;
    }
    let (eccentricity, ecc_ok) = vnorm_checked(eqvec);
    let ep1 = eccentricity + 1.0;
    let q_den = gm * ep1;
    let q = h2 / q_den;
    let f = 1.0 - eccentricity;
    let q_over_gm = q / gm;
    let b = sqrt(q_over_gm);
    let br0 = b * r0;
    let b2 = b * b;
    let b2rv = b2 * rv;
    let bq = b * q;
    let qovr0 = q / r0;
    let qovr0_over_bq = qovr0 / bq;
    if !(eq_ok
        && ecc_ok
        && bq > 0.0
        && all_finite(&[
            eccentricity,
            ep1,
            q_den,
            q,
            f,
            q_over_gm,
            b,
            br0,
            b2,
            b2rv,
            bq,
            qovr0,
            qovr0_over_bq,
        ]))
    {
        return None;
    }
    let maxc = 1.0_f64
        .max(br0.abs())
        .max(b2rv.abs())
        .max(bq.abs())
        .max(qovr0_over_bq.abs());
    let bound = if f < 0.0 {
        let logmxc = log(maxc);
        let logdpm = log(f64::MAX / 2.0);
        let fixed = logdpm - logmxc;
        let rootf = sqrt(-f);
        let logf = log(-f);
        let b1 = fixed / rootf;
        let b2_bnd = (fixed + logf * 1.5) / rootf;
        if !all_finite(&[logmxc, logdpm, fixed, rootf, logf, b1, b2_bnd]) {
            return None;
        }
        b1.min(b2_bnd)
    } else {
        let logbnd = (log(1.5) + log(f64::MAX) - log(maxc)) / 3.0;
        if !logbnd.is_finite() {
            return None;
        }
        exp(logbnd)
    };
    if !(bound > 0.0 && bound.is_finite()) {
        return None;
    }

    let mut x = brcktd(dt / bq, -bound, bound);
    if !x.is_finite() {
        return None;
    }
    let eval_stmp = |x: f64| -> Option<[f64; 4]> {
        let fx = f * x;
        let fx2 = fx * x;
        if !all_finite(&[fx, fx2]) {
            return None;
        }
        let (c, c_ok) = stmp03_checked(fx2);
        c_ok.then_some(c)
    };
    let eval_kfun = |x: f64, c: [f64; 4], neg_order: bool| -> Option<f64> {
        let t1 = br0 * c[1];
        let t2 = b2rv * c[2];
        let (cubic, cubic_ok) = if neg_order {
            let bqc3 = bq * c[3];
            let xc = x * bqc3;
            (xc, all_finite(&[bqc3, xc]))
        } else {
            let xbq = x * bq;
            let xc = xbq * c[3];
            (xc, all_finite(&[xbq, xc]))
        };
        let inner1 = t2 + cubic;
        let inner2 = x * inner1;
        let outer = t1 + inner2;
        let kfun = x * outer;
        if !(cubic_ok && all_finite(&[t1, t2, inner1, inner2, outer, kfun])) {
            return None;
        }
        Some(kfun)
    };

    let c_init = eval_stmp(x)?;
    let mut kfun = eval_kfun(x, c_init, true)?;
    let mut near = 0.0;
    let mut far = x;
    let mut bracketed = false;
    for _ in 0..2098 {
        if (dt < 0.0 && kfun <= dt) || (dt > 0.0 && kfun >= dt) {
            bracketed = true;
            break;
        }
        near = far;
        far *= 2.0;
        if !far.is_finite() {
            return None;
        }
        let previous = x;
        x = brcktd(far, -bound, bound);
        if previous == x {
            return None;
        }
        let c_next = eval_stmp(x)?;
        kfun = eval_kfun(x, c_next, dt < 0.0)?;
    }
    if !bracketed {
        return None;
    }
    let (mut lower, mut upper) = if dt < 0.0 { (far, near) } else { (near, far) };
    let mid_sum = lower + upper;
    if !mid_sum.is_finite() {
        return None;
    }
    x = (mid_sum / 2.0).max(lower).min(upper);
    let mut c = eval_stmp(x)?;
    let mut limit = 1000;
    let mut steps = 0;
    while x > lower && x < upper && steps < limit {
        kfun = eval_kfun(x, c, false)?;
        if kfun > dt {
            upper = x;
        } else if kfun < dt {
            lower = x;
        } else if kfun == dt {
            upper = x;
            lower = x;
        } else {
            return None;
        }
        if limit > 64 && upper != 0.0 && lower != 0.0 {
            limit = 64;
            steps = 0;
        }
        let mid_sum = lower + upper;
        if !mid_sum.is_finite() {
            return None;
        }
        x = (mid_sum / 2.0).max(lower).min(upper);
        c = eval_stmp(x)?;
        steps += 1;
    }

    let [c0, c1, c2, c3] = c;
    let x2 = x * x;
    let x3 = x2 * x;
    let br_t0 = br0 * c0;
    let br_t1 = b2rv * c1;
    let br_t2a = bq * c2;
    let br_t2 = x * br_t2a;
    let br_mid = br_t1 + br_t2;
    let br_xmid = x * br_mid;
    let br = br_t0 + br_xmid;
    let pc_p1 = qovr0 * x2;
    let pc_p2 = pc_p1 * c2;
    let pc = 1.0 - pc_p2;
    let vc_p1 = bq * x3;
    let vc_p2 = vc_p1 * c3;
    let vc = dt - vc_p2;
    let q_br = qovr0 / br;
    let pcdot_1 = -q_br * x;
    let pcdot = pcdot_1 * c1;
    let bq_br = bq / br;
    let vcdot_1 = bq_br * x2;
    let vcdot_2 = vcdot_1 * c2;
    let vcdot = 1.0 - vcdot_2;
    if !all_finite(&[
        x2, x3, br_t0, br_t1, br_t2a, br_t2, br_mid, br_xmid, br, pc_p1, pc_p2, pc, vc_p1, vc_p2,
        vc, q_br, pcdot_1, pcdot, bq_br, vcdot_1, vcdot_2, vcdot,
    ]) {
        return None;
    }

    let mut out = [0.0; 6];
    for i in 0..3 {
        let p_a = pc * position[i];
        let p_b = vc * velocity[i];
        let p_s = p_a + p_b;
        let v_a = pcdot * position[i];
        let v_b = vcdot * velocity[i];
        let v_s = v_a + v_b;
        if !all_finite(&[p_a, p_b, p_s, v_a, v_b, v_s]) {
            return None;
        }
        out[i] = p_s;
        out[i + 3] = v_s;
    }
    Some(out)
}

/// Evaluate `PROP2B` with SPICELIB bits whenever [`prop2b_native_checked`]
/// computes all finite values, falling back to [`prop2b_scaled_state`] when
/// native arithmetic overflows or hits a SPICELIB range failure.
pub(super) fn prop2b_with_scaled_dt(
    gm: f64,
    initial: [f64; 6],
    dt_f64: f64,
    dt_scaled: ScaledF64,
    field: &'static str,
) -> Result<[f64; 6], SpkError> {
    if dt_f64.is_finite() {
        if let Some(native) = prop2b_native_checked(gm, initial, dt_f64) {
            return Ok(native);
        }
    }
    let initial_s = initial.map(ScaledF64::from_f64);
    let state_s = prop2b_scaled_state(ScaledF64::from_f64(gm), initial_s, dt_scaled, field)?;
    let out = state_s.map(ScaledF64::to_f64);
    if let Some(&value) = out.iter().find(|v| !v.is_finite()) {
        return Err(SpkError::InvalidDoubleField { field, value });
    }
    Ok(out)
}

/// Overflow- and underflow-free universal-variable two-body propagation in `ScaledF64`.
pub(super) fn prop2b_scaled_state(
    gm: ScaledF64,
    initial: [ScaledF64; 6],
    dt: ScaledF64,
    field: &'static str,
) -> Result<[ScaledF64; 6], SpkError> {
    let failed = || SpkError::InvalidSegmentLayout { context: field };
    let position = [initial[0], initial[1], initial[2]];
    let velocity = [initial[3], initial[4], initial[5]];
    let r0 = scaled_norm_3(position);
    let v0 = scaled_norm_3(velocity);
    if gm.m <= 0.0 || r0.m == 0.0 || v0.m == 0.0 {
        return Err(failed());
    }
    let rv = scaled_dot(position, velocity);
    let momentum = scaled_cross(position, velocity);
    let h2 = scaled_dot(momentum, momentum);
    if h2.m == 0.0 {
        return Err(failed());
    }
    if dt.m == 0.0 {
        return Ok(initial);
    }

    let tmp = scaled_cross(velocity, momentum);
    let eqvec = [
        tmp[0].div(gm).sub(position[0].div(r0)),
        tmp[1].div(gm).sub(position[1].div(r0)),
        tmp[2].div(gm).sub(position[2].div(r0)),
    ];
    let ecc = scaled_norm_3(eqvec);
    let q = h2.div(gm.mul(ecc.add(ScaledF64::ONE)));
    // Exact vis-viva form `f = 1 - e = q * (2 / r0 - v^2 / gm)` avoids
    // cancellation in `1 - e` on near-radial elliptic orbits.
    let v2 = scaled_dot(velocity, velocity);
    let u_pot = ScaledF64::from_f64(2.0).div(r0);
    let u_kin = v2.div(gm);
    let u_diff = u_pot.sub(u_kin);
    let cancel_f = if u_diff.m == 0.0 {
        0
    } else {
        (u_pot.e.max(u_kin.e) - u_diff.e).max(0)
    };
    let f = q.mul(u_diff);
    let b = q.div(gm).sqrt();
    let br0 = b.mul(r0);
    let b2rv = b.mul(b).mul(rv);
    let bq = b.mul(q);
    let qovr0 = q.div(r0);
    if bq.m <= 0.0 || br0.m <= 0.0 {
        return Err(failed());
    }

    let eval_kfun = |x: ScaledF64| -> Option<(ScaledF64, [ScaledF64; 4])> {
        let fx2 = f.mul(x).mul(x);
        let c = stmp03_scaled(fx2)?;
        let t1 = br0.mul(c[1]);
        let t2 = x.mul(b2rv.mul(c[2]));
        let t3 = x.mul(x).mul(bq.mul(c[3]));
        let kfun = x.mul(scaled_sum3(t1, t2, t3));
        Some((kfun, c))
    };

    let neg_dt = dt.m < 0.0;
    let dt_abs = scaled_abs(dt);
    let x_lin = dt_abs.div(br0);
    let ratio = dt_abs.mul_f64(6.0).div(bq);
    let q_exp = ratio.e.div_euclid(3);
    let rem_exp = ratio.e - 3 * q_exp;
    let (cm, ce) = frexp(cbrt(ldexp(ratio.m, rem_exp)));
    let x_cub = ScaledF64 {
        m: cm,
        e: q_exp + ce,
    };
    let mut x_mag = if scaled_cmp(x_lin, x_cub) == Ordering::Less {
        x_lin
    } else {
        x_cub
    };
    let hyp_cap = if f.m < 0.0 {
        Some(ScaledF64::from_f64(500_000.0).div(f.neg().sqrt()))
    } else {
        None
    };
    if let Some(cap) = hyp_cap {
        if scaled_cmp(x_mag, cap) == Ordering::Greater {
            x_mag = cap;
        }
    }
    let mut x = if neg_dt { x_mag.neg() } else { x_mag };
    let (k0, _) = eval_kfun(x).ok_or_else(failed)?;
    let (mut lower, mut upper) = if neg_dt {
        if scaled_cmp(k0, dt) == Ordering::Greater {
            let mut hi = x;
            let mut lo = x;
            let mut found = false;
            for _ in 0..4096 {
                let mut next = ScaledF64 {
                    m: lo.m,
                    e: lo.e.saturating_add(1),
                };
                if let Some(cap) = hyp_cap {
                    let neg_cap = cap.neg();
                    if scaled_cmp(next, neg_cap) == Ordering::Less {
                        next = neg_cap;
                    }
                }
                let (kn, _) = eval_kfun(next).ok_or_else(failed)?;
                if scaled_cmp(kn, dt) != Ordering::Greater {
                    lo = next;
                    found = true;
                    break;
                }
                if next == lo {
                    return Err(failed());
                }
                hi = next;
                lo = next;
            }
            if !found {
                return Err(failed());
            }
            (lo, hi)
        } else {
            let mut lo = x;
            let mut hi = ScaledF64::ZERO;
            for _ in 0..4096 {
                let next = lo.half();
                let (kn, _) = eval_kfun(next).ok_or_else(failed)?;
                if scaled_cmp(kn, dt) == Ordering::Greater {
                    hi = next;
                    break;
                }
                lo = next;
            }
            (lo, hi)
        }
    } else if scaled_cmp(k0, dt) == Ordering::Less {
        let mut lo = x;
        let mut hi = x;
        let mut found = false;
        for _ in 0..4096 {
            let mut next = ScaledF64 {
                m: hi.m,
                e: hi.e.saturating_add(1),
            };
            if let Some(cap) = hyp_cap {
                if scaled_cmp(next, cap) == Ordering::Greater {
                    next = cap;
                }
            }
            let (kn, _) = eval_kfun(next).ok_or_else(failed)?;
            if scaled_cmp(kn, dt) != Ordering::Less {
                hi = next;
                found = true;
                break;
            }
            if next == hi {
                return Err(failed());
            }
            lo = next;
            hi = next;
        }
        if !found {
            return Err(failed());
        }
        (lo, hi)
    } else {
        let mut hi = x;
        let mut lo = ScaledF64::ZERO;
        for _ in 0..4096 {
            let next = hi.half();
            let (kn, _) = eval_kfun(next).ok_or_else(failed)?;
            if scaled_cmp(kn, dt) == Ordering::Less {
                lo = next;
                break;
            }
            hi = next;
        }
        (lo, hi)
    };

    for _ in 0..128 {
        let mid = lower.add(upper).half();
        if mid == lower || mid == upper {
            break;
        }
        let (kmid, _) = eval_kfun(mid).ok_or_else(failed)?;
        match scaled_cmp(kmid, dt) {
            Ordering::Less => lower = mid,
            Ordering::Greater => upper = mid,
            Ordering::Equal => {
                lower = mid;
                upper = mid;
                break;
            }
        }
    }
    x = lower.add(upper).half();
    let x2 = x.mul(x);
    let fx2 = f.mul(x2);
    // Reject extreme-scale scaled propagations whose phase, hyperbolic
    // argument, or near-parabolic cancellation exceeds what 53-bit
    // `ScaledF64` arithmetic can certify.
    let uncertifiable = if fx2.m != 0.0 {
        if fx2.e > 0 {
            let w = scaled_abs(fx2).sqrt();
            cancel_f + w.e > 12
        } else {
            cancel_f + fx2.e > 12
        }
    } else {
        x2.m != 0.0 && x2.e > 14
    };
    if uncertifiable {
        return Err(SpkError::InvalidDoubleField {
            field,
            value: dt.to_f64(),
        });
    }
    let (_, [c0, c1, c2, _]) = eval_kfun(x).ok_or_else(failed)?;
    let br = scaled_sum3(br0.mul(c0), x.mul(b2rv.mul(c1)), x2.mul(bq.mul(c2)));
    if br.m <= 0.0 {
        return Err(failed());
    }
    let pc = ScaledF64::ONE.sub(qovr0.mul(x2).mul(c2));
    // Exact cancellation-free Lagrange g coefficient `dt - bq * x^3 * c3`.
    let vc = x.mul(br0.mul(c1).add(x.mul(b2rv.mul(c2))));
    let pcdot = qovr0.div(br).mul(x).mul(c1).neg();
    let vcdot = ScaledF64::ONE.sub(bq.div(br).mul(x2).mul(c2));
    Ok([
        pc.mul(position[0]).add(vc.mul(velocity[0])),
        pc.mul(position[1]).add(vc.mul(velocity[1])),
        pc.mul(position[2]).add(vc.mul(velocity[2])),
        pcdot.mul(position[0]).add(vcdot.mul(velocity[0])),
        pcdot.mul(position[1]).add(vcdot.mul(velocity[1])),
        pcdot.mul(position[2]).add(vcdot.mul(velocity[2])),
    ])
}

/// STMP03 in binary64, tracking whether every intermediate stays finite.
fn stmp03_checked(x: f64) -> ([f64; 4], bool) {
    let y = log(2.0) + log(f64::MAX);
    let lbound = -y * y;
    if !x.is_finite() || x <= lbound {
        return ([0.0; 4], false);
    }
    if x < -1.0 {
        let z = sqrt(-x);
        let c0 = cosh(z);
        let sh = sinh(z);
        let c1 = sh / z;
        let omc0 = 1.0 - c0;
        let omc1 = 1.0 - c1;
        let c2 = omc0 / x;
        let c3 = omc1 / x;
        let ok = all_finite(&[z, c0, sh, c1, omc0, omc1, c2, c3]);
        ([c0, c1, c2, c3], ok)
    } else if x > 1.0 {
        let z = sqrt(x);
        let c0 = cos(z);
        let sn = sin(z);
        let c1 = sn / z;
        let omc0 = 1.0 - c0;
        let omc1 = 1.0 - c1;
        let c2 = omc0 / x;
        let c3 = omc1 / x;
        let ok = all_finite(&[z, c0, sn, c1, omc0, omc1, c2, c3]);
        ([c0, c1, c2, c3], ok)
    } else {
        let c = stmp03_small(x);
        (c, all_finite(&c))
    }
}

fn stmp03_small(x: f64) -> [f64; 4] {
    let factor = |i: i32| 1.0 / (f64::from(i) * f64::from(i + 1));
    let mut c3 = 1.0;
    for i in (4..=20).rev().step_by(2) {
        c3 = 1.0 - x * factor(i) * c3;
    }
    c3 *= factor(2);
    let mut c2 = 1.0;
    for i in (3..=19).rev().step_by(2) {
        c2 = 1.0 - x * factor(i) * c2;
    }
    c2 *= factor(1);
    [1.0 - x * c2, 1.0 - x * c3, c2, c3]
}

fn stmp03_scaled(z: ScaledF64) -> Option<[ScaledF64; 4]> {
    if z.m == 0.0 || z.e < -60 {
        return Some([
            ScaledF64::ONE,
            ScaledF64::ONE,
            ScaledF64::from_f64(0.5),
            ScaledF64::from_f64(1.0 / 6.0),
        ]);
    }
    if z.e <= 0 {
        let c = stmp03_small(z.to_f64());
        return Some(c.map(ScaledF64::from_f64));
    }
    if z.m > 0.0 {
        let w = z.sqrt();
        let (sw, cw) = scaled_sin_cos(w);
        let c0 = cw;
        let c1 = sw.div(w);
        let (sw2, _) = scaled_sin_cos(w.half());
        let one_minus_c0 = sw2.mul(sw2).mul_f64(2.0);
        let c2 = one_minus_c0.div(z);
        let c3 = ScaledF64::ONE.sub(c1).div(z);
        return Some([c0, c1, c2, c3]);
    }
    let neg_z = z.neg();
    let w = neg_z.sqrt();
    if w.e > 20 {
        return None;
    }
    let wf = w.to_f64();
    let (c0, c1) = if wf <= 40.0 {
        (
            ScaledF64::from_f64(cosh(wf)),
            ScaledF64::from_f64(sinh(wf)).div(w),
        )
    } else {
        // Cody-Waite split of ln(2) keeps `wf - k * ln(2)` accurate to 53 bits.
        const LN2_HI: f64 = 0.693_147_180_369_123_8;
        const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
        let k_f = floor(wf / core::f64::consts::LN_2);
        let k = k_f as i32;
        let rem = (wf - k_f * LN2_HI) - k_f * LN2_LO;
        let (em, ee) = frexp(exp(rem));
        let half_exp_w = ScaledF64 {
            m: em,
            e: k + ee - 1,
        };
        (half_exp_w, half_exp_w.div(w))
    };
    let c2 = c0.sub(ScaledF64::ONE).div(neg_z);
    let c3 = c1.sub(ScaledF64::ONE).div(neg_z);
    Some([c0, c1, c2, c3])
}
