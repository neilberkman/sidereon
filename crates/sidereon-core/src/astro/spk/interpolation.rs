//! SPICELIB polynomial interpolation recurrences for SPK state packets.

use super::exact::{hermite_exact, lagrange_exact};
use super::{all_finite, SpkError};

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
/// intermediate overflows or is undefined does the correctly rounded
/// interpolant take over.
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
    let recovered = lagrange_exact(epochs, values, et);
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

    let (val, der) = hermite_exact(epochs, values, et, need_derivative);
    if !val.is_finite() {
        return Err(SpkError::InvalidDoubleField { field, value: val });
    }
    if need_derivative && !der.is_finite() {
        return Err(SpkError::InvalidDoubleField { field, value: der });
    }
    Ok((val, der))
}
