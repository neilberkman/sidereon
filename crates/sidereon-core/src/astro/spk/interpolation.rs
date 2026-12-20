//! SPICELIB polynomial interpolation recurrences for SPK state packets.

use super::{all_finite, SpkError};
use crate::astro::math::dyadic::binary64_integer;
use num_bigint::{BigInt, BigUint, Sign};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

/// The largest interpolation window used by SPK types 8, 9, 12, 13, 18 and 19.
pub(super) const MAX_WINDOW: usize = 28;

#[derive(Clone, Copy)]
pub(super) enum Epochs<'a> {
    Equal {
        start: f64,
        first_index: usize,
        first_epoch: f64,
        first_epoch_ok: bool,
        step: f64,
    },
    Unequal(&'a [f64]),
}

/// LGRESP and LGRINT use different signs and denominators in their recurrences.
///
/// Whenever every value computed by the SPICELIB recurrence is finite, the
/// native binary64 result and its exact CSPICE bits are returned. Only when an
/// intermediate overflows or is undefined does the exact rational interpolant
/// take over.
pub(super) fn lagrange(
    epochs: Epochs<'_>,
    values: &[f64],
    et: f64,
    field: &'static str,
) -> Result<f64, SpkError> {
    let n = values.len();
    let mut work = [0.0; MAX_WINDOW];
    work[..n].copy_from_slice(values);
    let mut ok = et.is_finite() && all_finite(&work[..n]);

    match epochs {
        Epochs::Equal {
            first_epoch,
            first_epoch_ok,
            step,
            ..
        } => {
            if !first_epoch_ok {
                ok = false;
            }
            let diff = et - first_epoch;
            let q = diff / step;
            let x = q + 1.0;
            if ok && !all_finite(&[first_epoch, diff, q, x]) {
                ok = false;
            }
            for j in 1..n {
                let denom = j as f64;
                for i in 0..n - j {
                    let c1 = (i + j + 1) as f64 - x;
                    let c2 = x - (i + 1) as f64;
                    let w0 = work[i];
                    let w1 = work[i + 1];
                    let p1 = c1 * w0;
                    let p2 = c2 * w1;
                    let num = p1 + p2;
                    let next = num / denom;
                    if ok && !all_finite(&[c1, c2, p1, p2, num, next]) {
                        ok = false;
                    }
                    work[i] = next;
                }
            }
        }
        Epochs::Unequal(times) => {
            if ok && !all_finite(times) {
                ok = false;
            }
            for j in 1..n {
                for i in 0..n - j {
                    let denom = times[i] - times[i + j];
                    let c1 = et - times[i + j];
                    let c2 = times[i] - et;
                    let w0 = work[i];
                    let w1 = work[i + 1];
                    let p1 = c1 * w0;
                    let p2 = c2 * w1;
                    let num = p1 + p2;
                    let next = num / denom;
                    if ok && (denom == 0.0 || !all_finite(&[denom, c1, c2, p1, p2, num, next])) {
                        ok = false;
                    }
                    work[i] = next;
                }
            }
        }
    }

    if ok {
        return Ok(work[0]);
    }
    let recovered = match epochs {
        Epochs::Equal {
            start,
            first_index,
            step,
            ..
        } => lagrange_equal_exact(start, first_index, step, values, et),
        Epochs::Unequal(times) => lagrange_unequal_exact(times, values, et),
    };
    if recovered.is_finite() {
        Ok(recovered)
    } else {
        Err(SpkError::InvalidDoubleField {
            field,
            value: recovered,
        })
    }
}

/// HRMESP and HRMINT operate on pairs of position and derivative samples.
/// In HRMESP the independent variable is a one-based sample index, so
/// derivatives are scaled by the spacing before interpolation.
pub(super) fn hermite(
    epochs: Epochs<'_>,
    values: &[[f64; 2]],
    et: f64,
    field: &'static str,
) -> Result<(f64, f64), SpkError> {
    hermite_inner(epochs, values, et, field, true)
}

/// Evaluate only the Hermite interpolant value, without rejecting an
/// overflowing discarded derivative (used by ESOC subtype 0).
pub(super) fn hermite_value(
    epochs: Epochs<'_>,
    values: &[[f64; 2]],
    et: f64,
    field: &'static str,
) -> Result<f64, SpkError> {
    hermite_inner(epochs, values, et, field, false).map(|(val, _)| val)
}

fn hermite_inner(
    epochs: Epochs<'_>,
    values: &[[f64; 2]],
    et: f64,
    field: &'static str,
    need_derivative: bool,
) -> Result<(f64, f64), SpkError> {
    let n = values.len();
    let mut val_ok = et.is_finite();
    let mut der_ok = val_ok;
    let mut scaled_values = [[0.0; 2]; MAX_WINDOW];
    let mut indices = [0.0; MAX_WINDOW];
    let (times, x, equal_step) = match epochs {
        Epochs::Equal {
            first_epoch,
            first_epoch_ok,
            step,
            ..
        } => {
            if !first_epoch_ok {
                val_ok = false;
                der_ok = false;
            }
            for (i, &[y, dy]) in values.iter().enumerate() {
                indices[i] = (i + 1) as f64;
                let sdy = dy * step;
                if val_ok && !all_finite(&[y, dy, sdy]) {
                    val_ok = false;
                    der_ok = false;
                }
                scaled_values[i] = [y, sdy];
            }
            let diff = et - first_epoch;
            let q = diff / step;
            let x = q + 1.0;
            if val_ok && !all_finite(&[first_epoch, diff, q, x]) {
                val_ok = false;
                der_ok = false;
            }
            (&indices[..n], x, Some(step))
        }
        Epochs::Unequal(times) => {
            if val_ok && !all_finite(times) {
                val_ok = false;
                der_ok = false;
            }
            for (i, &[y, dy]) in values.iter().enumerate() {
                if val_ok && !all_finite(&[y, dy]) {
                    val_ok = false;
                    der_ok = false;
                }
                scaled_values[i] = [y, dy];
            }
            (times, et, None)
        }
    };

    let mut value = [0.0; 2 * MAX_WINDOW];
    let mut derivative = [0.0; 2 * MAX_WINDOW];
    for (i, &[y, dy]) in scaled_values[..n].iter().enumerate() {
        value[2 * i] = y;
        value[2 * i + 1] = dy;
    }
    for i in 0..n - 1 {
        let left = 2 * i;
        let c1 = times[i + 1] - x;
        let c2 = x - times[i];
        let v_left = value[left];
        let v_next = value[left + 2];
        let p1 = c1 * v_left;
        let p2 = c2 * v_next;
        let blend = p1 + p2;
        derivative[left] = value[left + 1];
        if equal_step.is_some() {
            value[left + 1] = blend;
            if val_ok && !all_finite(&[c1, c2, p1, p2, blend]) {
                val_ok = false;
            }
            if need_derivative {
                let difference = v_next - v_left;
                derivative[left + 1] = difference;
                if der_ok && !difference.is_finite() {
                    der_ok = false;
                }
            }
        } else {
            let denom = times[i + 1] - times[i];
            let v1 = blend / denom;
            value[left + 1] = v1;
            if val_ok && (denom == 0.0 || !all_finite(&[denom, c1, c2, p1, p2, blend, v1])) {
                val_ok = false;
            }
            if need_derivative {
                let difference = v_next - v_left;
                let d1 = difference / denom;
                derivative[left + 1] = d1;
                if der_ok && (denom == 0.0 || !all_finite(&[denom, difference, d1])) {
                    der_ok = false;
                }
            }
        }
        let dv = derivative[left] * c2;
        let v0 = v_left + dv;
        if val_ok && !all_finite(&[dv, v0]) {
            val_ok = false;
        }
        value[left] = v0;
    }
    let last = 2 * n - 2;
    derivative[last] = value[last + 1];
    let dx_last = x - times[n - 1];
    let dv_last = derivative[last] * dx_last;
    let v_last = value[last] + dv_last;
    if val_ok && !all_finite(&[dx_last, dv_last, v_last]) {
        val_ok = false;
    }
    value[last] = v_last;

    for j in 2..2 * n {
        for i in 0..2 * n - j {
            let left = times[i / 2];
            let right = times[(i + j) / 2];
            let c1 = right - x;
            let c2 = x - left;
            let denom = right - left;
            let v0 = value[i];
            let v1 = value[i + 1];
            if need_derivative {
                let d0 = derivative[i];
                let d1 = derivative[i + 1];
                let pd1 = c1 * d0;
                let pd2 = c2 * d1;
                let pd_sum = pd1 + pd2;
                let vdiff = v1 - v0;
                let d_num = pd_sum + vdiff;
                let d_next = d_num / denom;
                if der_ok
                    && (denom == 0.0
                        || !all_finite(&[denom, c1, c2, pd1, pd2, pd_sum, vdiff, d_num, d_next]))
                {
                    der_ok = false;
                }
                derivative[i] = d_next;
            }
            let pv1 = c1 * v0;
            let pv2 = c2 * v1;
            let v_num = pv1 + pv2;
            let v_next = v_num / denom;
            if val_ok && (denom == 0.0 || !all_finite(&[denom, c1, c2, pv1, pv2, v_num, v_next])) {
                val_ok = false;
            }
            value[i] = v_next;
        }
    }
    let slope = if need_derivative {
        match equal_step {
            Some(step) => {
                let s = derivative[0] / step;
                if der_ok && !s.is_finite() {
                    der_ok = false;
                }
                s
            }
            None => derivative[0],
        }
    } else {
        0.0
    };
    if val_ok && (!need_derivative || der_ok) {
        return Ok((value[0], slope));
    }

    let (val, der) = match epochs {
        Epochs::Equal {
            start,
            first_index,
            step,
            ..
        } => hermite_equal_exact(start, first_index, step, values, et, need_derivative),
        Epochs::Unequal(times) => hermite_unequal_exact(times, values, et, need_derivative),
    };
    if !val.is_finite() {
        return Err(SpkError::InvalidDoubleField { field, value: val });
    }
    if need_derivative && !der.is_finite() {
        return Err(SpkError::InvalidDoubleField { field, value: der });
    }
    Ok((val, der))
}

fn rat(value: f64) -> BigRational {
    BigRational::from_float(value).expect("finite SPK interpolation input")
}

fn lagrange_equal_exact(start: f64, first_index: usize, step: f64, values: &[f64], et: f64) -> f64 {
    let n = values.len();
    let x = (rat(et) - rat(start)) / rat(step) - BigRational::from_integer(first_index.into())
        + BigRational::from_integer(1.into());
    let mut dd: Vec<BigRational> = values.iter().copied().map(rat).collect();
    for j in 1..n {
        let denom = BigRational::from_integer(j.into());
        for i in (j..n).rev() {
            dd[i] = (&dd[i] - &dd[i - 1]) / &denom;
        }
    }
    let mut acc = dd[n - 1].clone();
    for k in (0..n - 1).rev() {
        let node = BigRational::from_integer((k + 1).into());
        acc = &dd[k] + acc * (&x - node);
    }
    acc.to_f64().unwrap_or(f64::NAN)
}

fn hermite_equal_exact(
    start: f64,
    first_index: usize,
    step: f64,
    values: &[[f64; 2]],
    et: f64,
    need_derivative: bool,
) -> (f64, f64) {
    let n = values.len();
    let m = 2 * n;
    let step_r = rat(step);
    let x = (rat(et) - rat(start)) / &step_r - BigRational::from_integer(first_index.into())
        + BigRational::from_integer(1.into());
    let mut z = Vec::with_capacity(m);
    let mut q = Vec::with_capacity(m);
    for (i, &[y, _]) in values.iter().enumerate() {
        let node = BigRational::from_integer((i + 1).into());
        let yr = rat(y);
        z.push(node.clone());
        z.push(node);
        q.push(yr.clone());
        q.push(yr);
    }
    for i in (1..m).rev() {
        if i % 2 == 1 {
            q[i] = rat(values[i / 2][1]) * &step_r;
        } else {
            q[i] = &q[i] - &q[i - 1];
        }
    }
    for j in 2..m {
        for i in (j..m).rev() {
            let denom = &z[i] - &z[i - j];
            q[i] = (&q[i] - &q[i - 1]) / denom;
        }
    }
    let mut val = q[m - 1].clone();
    let mut der = BigRational::zero();
    for k in (0..m - 1).rev() {
        let dx = &x - &z[k];
        if need_derivative {
            der = &val + der * &dx;
        }
        val = &q[k] + val * &dx;
    }
    let der_f64 = if need_derivative {
        (der / step_r).to_f64().unwrap_or(f64::NAN)
    } else {
        0.0
    };
    (val.to_f64().unwrap_or(f64::NAN), der_f64)
}

fn lagrange_unequal_exact(times: &[f64], values: &[f64], et: f64) -> f64 {
    if let Some(idx) = times.iter().position(|&t| t == et) {
        return values[idx];
    }
    if values.iter().all(|&y| y == 0.0) {
        return 0.0;
    }
    if times.len() <= 6 {
        return lagrange_unequal_exact_rational(times, values, et);
    }
    let mut prec = 192usize;
    while prec <= 6144 {
        if let Some(value) = lagrange_unequal_interval(times, values, et, prec) {
            return value;
        }
        prec *= 2;
    }
    lagrange_unequal_exact_rational(times, values, et)
}

fn hermite_unequal_exact(
    times: &[f64],
    values: &[[f64; 2]],
    et: f64,
    need_derivative: bool,
) -> (f64, f64) {
    if let Some(idx) = times.iter().position(|&t| t == et) {
        return (values[idx][0], values[idx][1]);
    }
    if values.iter().all(|&[y, dy]| y == 0.0 && dy == 0.0) {
        return (0.0, 0.0);
    }
    if times.len() <= 6 {
        return hermite_unequal_exact_rational(times, values, et, need_derivative);
    }
    let mut prec = 192usize;
    while prec <= 6144 {
        if let Some(pair) = hermite_unequal_interval(times, values, et, prec, need_derivative) {
            return pair;
        }
        prec *= 2;
    }
    hermite_unequal_exact_rational(times, values, et, need_derivative)
}

fn lagrange_unequal_exact_rational(times: &[f64], values: &[f64], et: f64) -> f64 {
    let n = times.len();
    let x = rat(et);
    let z: Vec<BigRational> = times.iter().copied().map(rat).collect();
    let mut q: Vec<BigRational> = values.iter().copied().map(rat).collect();
    for j in 1..n {
        for i in (j..n).rev() {
            q[i] = (&q[i] - &q[i - 1]) / (&z[i] - &z[i - j]);
        }
    }
    let mut val = q[n - 1].clone();
    for k in (0..n - 1).rev() {
        val = &q[k] + val * (&x - &z[k]);
    }
    val.to_f64().unwrap_or(f64::NAN)
}

fn hermite_unequal_exact_rational(
    times: &[f64],
    values: &[[f64; 2]],
    et: f64,
    need_derivative: bool,
) -> (f64, f64) {
    let n = times.len();
    let m = 2 * n;
    let x = rat(et);
    let mut z = Vec::with_capacity(m);
    let mut q = Vec::with_capacity(m);
    for (&t, &[y, _]) in times.iter().zip(values) {
        let tr = rat(t);
        let yr = rat(y);
        z.push(tr.clone());
        z.push(tr);
        q.push(yr.clone());
        q.push(yr);
    }
    for i in (1..m).rev() {
        if i % 2 == 1 {
            q[i] = rat(values[i / 2][1]);
        } else {
            q[i] = (&q[i] - &q[i - 1]) / (&z[i] - &z[i - 1]);
        }
    }
    for j in 2..m {
        for i in (j..m).rev() {
            q[i] = (&q[i] - &q[i - 1]) / (&z[i] - &z[i - j]);
        }
    }
    let mut val = q[m - 1].clone();
    let mut der = BigRational::zero();
    for k in (0..m - 1).rev() {
        let dx = &x - &z[k];
        if need_derivative {
            der = &val + der * &dx;
        }
        val = &q[k] + val * &dx;
    }
    let der_f64 = if need_derivative {
        der.to_f64().unwrap_or(f64::NAN)
    } else {
        0.0
    };
    (val.to_f64().unwrap_or(f64::NAN), der_f64)
}

/// Strictly positive exact dyadic rational `mag * 2^exp2` representing a
/// difference `hi - lo` between two distinct finite binary64 epochs.
struct ExactPosDyadic {
    mag: BigUint,
    signed: BigInt,
    exp2: i64,
}

impl ExactPosDyadic {
    fn diff(hi: f64, lo: f64) -> Self {
        let (mh, sh) = binary64_integer(hi).expect("finite epoch");
        let (ml, sl) = binary64_integer(lo).expect("finite epoch");
        let min_s = sh.min(sl);
        let diff = (BigInt::from(mh) << (sh - min_s)) - (BigInt::from(ml) << (sl - min_s));
        let (sign, mut mag) = diff.into_parts();
        debug_assert_eq!(sign, Sign::Plus);
        let mut exp2 = min_s as i64 - 1074;
        if let Some(tz) = mag.trailing_zeros() {
            if tz > 0 {
                mag >>= tz;
                exp2 += tz as i64;
            }
        }
        let signed = BigInt::from(mag.clone());
        Self { mag, signed, exp2 }
    }
}

/// Certified binary interval `[center - rad, center + rad] * 2^exp2`.
#[derive(Clone)]
struct BigInterval {
    center: BigInt,
    rad: BigUint,
    exp2: i64,
}

impl BigInterval {
    fn zero() -> Self {
        Self {
            center: BigInt::ZERO,
            rad: BigUint::ZERO,
            exp2: 0,
        }
    }

    fn from_f64(value: f64) -> Self {
        if value == 0.0 {
            return Self::zero();
        }
        let (sig, shift) = binary64_integer(value).expect("finite binary64");
        Self {
            center: BigInt::from(sig),
            rad: BigUint::ZERO,
            exp2: shift as i64 - 1074,
        }
    }

    fn is_exact_zero(&self) -> bool {
        self.center.is_zero() && self.rad.is_zero()
    }

    fn neg(&self) -> Self {
        Self {
            center: -self.center.clone(),
            rad: self.rad.clone(),
            exp2: self.exp2,
        }
    }

    fn top_bits(&self) -> usize {
        self.center.bits().max(self.rad.bits()) as usize
    }

    fn normalize(&mut self, prec: usize) {
        if self.is_exact_zero() {
            self.exp2 = 0;
            return;
        }
        let top = self.top_bits();
        if top > prec {
            let drop = top - prec;
            let c_lost = self
                .center
                .magnitude()
                .trailing_zeros()
                .is_some_and(|tz| tz < drop as u64);
            let r_lost = self.rad.trailing_zeros().is_some_and(|tz| tz < drop as u64);
            self.center >>= drop;
            self.rad = (&self.rad >> drop) + u64::from(r_lost) + u64::from(c_lost);
            self.exp2 += drop as i64;
        }
    }

    fn align_to(&self, target: i64) -> (BigInt, BigUint) {
        if self.exp2 >= target {
            let sh = (self.exp2 - target) as usize;
            (&self.center << sh, &self.rad << sh)
        } else {
            let drop = (target - self.exp2) as usize;
            if self.top_bits() <= drop {
                (BigInt::ZERO, BigUint::from(2u8))
            } else {
                let c_lost = self
                    .center
                    .magnitude()
                    .trailing_zeros()
                    .is_some_and(|tz| tz < drop as u64);
                let r_lost = self.rad.trailing_zeros().is_some_and(|tz| tz < drop as u64);
                (
                    &self.center >> drop,
                    (&self.rad >> drop) + u64::from(r_lost) + u64::from(c_lost),
                )
            }
        }
    }

    fn add(&self, other: &Self, prec: usize) -> Self {
        if self.is_exact_zero() {
            return other.clone();
        }
        if other.is_exact_zero() {
            return self.clone();
        }
        let a_top = self.exp2 + self.top_bits() as i64;
        let b_top = other.exp2 + other.top_bits() as i64;
        let target = (a_top.max(b_top) - prec as i64 - 2).max(self.exp2.min(other.exp2));
        let (ac, ar) = self.align_to(target);
        let (bc, br) = other.align_to(target);
        let mut out = Self {
            center: ac + bc,
            rad: ar + br,
            exp2: target,
        };
        out.normalize(prec);
        out
    }

    fn sub(&self, other: &Self, prec: usize) -> Self {
        self.add(&other.neg(), prec)
    }

    fn mul(&self, other: &Self, prec: usize) -> Self {
        if self.is_exact_zero() || other.is_exact_zero() {
            return Self::zero();
        }
        let center = &self.center * &other.center;
        let rad = self.center.magnitude() * &other.rad
            + other.center.magnitude() * &self.rad
            + &self.rad * &other.rad;
        let mut out = Self {
            center,
            rad,
            exp2: self.exp2 + other.exp2,
        };
        out.normalize(prec);
        out
    }

    fn div_pos(&self, denom: &ExactPosDyadic, prec: usize) -> Self {
        if self.is_exact_zero() {
            return Self::zero();
        }
        let want_bits = denom.mag.bits() as usize + prec;
        let s = want_bits.saturating_sub(self.top_bits());
        let c_num = &self.center << s;
        let q_center = &c_num / &denom.signed;
        let rem_c = !(&c_num % &denom.signed).is_zero();
        let r_num = &self.rad << s;
        let q_rad_floor = &r_num / &denom.mag;
        let rem_r = !(&r_num % &denom.mag).is_zero();
        let q_rad = q_rad_floor + u64::from(rem_r) + u64::from(rem_c);
        let mut out = Self {
            center: q_center,
            rad: q_rad,
            exp2: self.exp2 - denom.exp2 - s as i64,
        };
        out.normalize(prec);
        out
    }

    fn to_certified_f64(&self) -> Option<f64> {
        let rad_signed = BigInt::from(self.rad.clone());
        let lo = &self.center - &rad_signed;
        let hi = &self.center + &rad_signed;
        let f_lo = round_bigint_pow2(&lo, self.exp2);
        let f_hi = round_bigint_pow2(&hi, self.exp2);
        if f_lo == 0.0 && f_hi == 0.0 {
            return Some(0.0);
        }
        if f_lo.to_bits() == f_hi.to_bits() {
            return Some(f_lo);
        }
        None
    }
}

/// Correctly rounded IEEE 754 binary64 (ties to even) of `value * 2^exp2`.
pub(super) fn round_bigint_pow2(value: &BigInt, exp2: i64) -> f64 {
    if value.is_zero() {
        return 0.0;
    }
    let neg = value.sign() == Sign::Minus;
    let mag = value.magnitude();
    let bits = mag.bits() as i64;
    let msb_exp = exp2 + bits - 1;
    if msb_exp < -1075 {
        return if neg { -0.0 } else { 0.0 };
    }
    if msb_exp > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let target_exp = (msb_exp - 52).max(-1074);
    let shift = target_exp - exp2;
    let mut sig = if shift <= 0 {
        (mag << (-shift) as usize).to_u64().unwrap()
    } else {
        let d = shift as usize;
        let mut s = (mag >> d).to_u64().unwrap();
        let half_bit = (d - 1) as u64;
        if mag.bit(half_bit) {
            let sticky = mag.trailing_zeros().is_some_and(|tz| tz < half_bit);
            if sticky || (s & 1) != 0 {
                s += 1;
            }
        }
        s
    };
    let mut out_exp = target_exp;
    if sig == (1u64 << 53) {
        sig >>= 1;
        out_exp += 1;
    }
    let rounded = libm::ldexp(sig as f64, out_exp as i32);
    if neg {
        -rounded
    } else {
        rounded
    }
}

fn lagrange_unequal_interval(times: &[f64], values: &[f64], et: f64, prec: usize) -> Option<f64> {
    let n = times.len();
    let mut q: Vec<BigInterval> = values.iter().copied().map(BigInterval::from_f64).collect();
    for j in 1..n {
        for i in (j..n).rev() {
            let denom = ExactPosDyadic::diff(times[i], times[i - j]);
            let num = q[i].sub(&q[i - 1], prec);
            q[i] = num.div_pos(&denom, prec);
        }
    }
    let x = BigInterval::from_f64(et);
    let mut val = q[n - 1].clone();
    for k in (0..n - 1).rev() {
        let dx = x.sub(&BigInterval::from_f64(times[k]), prec);
        val = q[k].add(&val.mul(&dx, prec), prec);
    }
    val.to_certified_f64()
}

fn hermite_unequal_interval(
    times: &[f64],
    values: &[[f64; 2]],
    et: f64,
    prec: usize,
    need_derivative: bool,
) -> Option<(f64, f64)> {
    let n = times.len();
    let m = 2 * n;
    let mut z = Vec::with_capacity(m);
    let mut q = Vec::with_capacity(m);
    for (&t, &[y, _]) in times.iter().zip(values) {
        z.push(t);
        z.push(t);
        let yi = BigInterval::from_f64(y);
        q.push(yi.clone());
        q.push(yi);
    }
    for i in (1..m).rev() {
        if i % 2 == 1 {
            q[i] = BigInterval::from_f64(values[i / 2][1]);
        } else {
            let denom = ExactPosDyadic::diff(z[i], z[i - 1]);
            let num = q[i].sub(&q[i - 1], prec);
            q[i] = num.div_pos(&denom, prec);
        }
    }
    for j in 2..m {
        for i in (j..m).rev() {
            let denom = ExactPosDyadic::diff(z[i], z[i - j]);
            let num = q[i].sub(&q[i - 1], prec);
            q[i] = num.div_pos(&denom, prec);
        }
    }
    let x = BigInterval::from_f64(et);
    let mut val = q[m - 1].clone();
    let mut der = BigInterval::zero();
    for k in (0..m - 1).rev() {
        let dx = x.sub(&BigInterval::from_f64(z[k]), prec);
        if need_derivative {
            der = val.add(&der.mul(&dx, prec), prec);
        }
        val = q[k].add(&val.mul(&dx, prec), prec);
    }
    let val_f64 = val.to_certified_f64()?;
    let der_f64 = if need_derivative {
        der.to_certified_f64()?
    } else {
        0.0
    };
    Some((val_f64, der_f64))
}
