//! Measurement update for an epoch of RTKLIB demo5 PPP.
//! The matrix arithmetic follows `filter`, `ludcmp` and `lubksb` in
//! `rtkcmn.c` at 75a2e562 (see RTKLIB-LICENSE.txt).

use nalgebra::{DMatrix, Scalar};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

/// Failure to update a PPP state from linearized measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PppFilterError {
    /// Matrix dimensions disagree with the state or innovation vector.
    #[error("inconsistent PPP measurement update dimensions")]
    Dimensions,
    /// A noise entry, a participating state's value, covariance or design
    /// entry, or, when any state participates, an innovation, is non-finite.
    #[error("non-finite PPP measurement update input")]
    NonFiniteInput,
    /// The innovation covariance has no inverse.
    #[error("singular PPP innovation covariance")]
    SingularInnovation,
    /// A posterior entry exceeds the finite binary64 range.
    #[error("non-finite PPP measurement update result")]
    NonFiniteResult,
    /// An active state's posterior variance is negative.
    #[error("negative PPP posterior variance at state index {state_index}")]
    NegativePosteriorVariance {
        /// Index of the state in the caller's buffer.
        state_index: usize,
    },
}

/// Apply one RTKLIB PPP measurement update to `state` and `covariance`.
///
/// With `n` states and `m` innovations, all matrices are column major.
/// `covariance` is n × n. Each column of `design` holds the n partial
/// derivatives of one measurement, and `noise` is the m × m measurement
/// covariance. Innovations are observed minus modeled measurements.
///
/// A state participates when its value is nonzero and its prior diagonal
/// variance is positive. Entries outside the active block are not read and
/// retain their bits. When no state participates, the innovations are not
/// read either, and the update succeeds exactly when the measurement
/// covariance is finite and invertible. Without measurements, the active
/// covariance block is still formed as the product of the identity and the
/// prior block, so each negative zero there becomes positive zero. An error
/// leaves both caller buffers intact. Unlike RTKLIB, this update rejects a
/// negative posterior variance because it cannot represent uncertainty.
pub fn ppp_filter_update(
    state: &mut [f64],
    covariance: &mut [f64],
    design: &[f64],
    innovation: &[f64],
    noise: &[f64],
) -> Result<(), PppFilterError> {
    let n = state.len();
    let m = innovation.len();
    if n.checked_mul(n) != Some(covariance.len())
        || n.checked_mul(m) != Some(design.len())
        || m.checked_mul(m) != Some(noise.len())
    {
        return Err(PppFilterError::Dimensions);
    }
    let active: Vec<_> = (0..n)
        .filter(|&i| state[i] != 0.0 && covariance[i + i * n] > 0.0)
        .collect();
    let k = active.len();
    let x = DMatrix::from_fn(k, 1, |i, _| state[active[i]]);
    let p = DMatrix::from_fn(k, k, |i, j| covariance[active[i] + active[j] * n]);
    let h = DMatrix::from_fn(k, m, |i, j| design[active[i] + j * n]);
    // The innovations enter only through the gain, which has one row per
    // participating state.
    let v = if k > 0 {
        DMatrix::from_column_slice(m, 1, innovation)
    } else {
        DMatrix::zeros(m, 1)
    };
    let r = DMatrix::from_column_slice(m, m, noise);

    // The update reads no entry of a state outside the active block. The
    // measurement covariance is always read, because the inverse of the
    // innovation covariance decides whether the update succeeds.
    let finite = |x: &DMatrix<f64>, p: &DMatrix<f64>| x.iter().chain(p).all(|v| v.is_finite());
    if !(finite(&x, &p) && finite(&h, &v) && r.iter().all(|v| v.is_finite())) {
        return Err(PppFilterError::NonFiniteInput);
    }
    let mut certified = false;
    let approximate = posterior(&x, &p, &h, &v, &r, |q| {
        let inverse = inverse(q.clone())?;
        certified = certifies_innovation_inverse(&p, &h, &r, &q, &inverse);
        Some(inverse)
    });
    let (xp, pp) = match approximate {
        Some((xp, pp)) if certified && finite(&xp, &pp) => (xp, pp),
        _ => {
            // The innovation covariance or its factors can exceed binary64
            // even when the gain and both posterior arrays are representable.
            let exact = |v| BigRational::from_float(v).unwrap();
            let (xp, pp) = posterior(
                &x.map(exact),
                &p.map(exact),
                &h.map(exact),
                &v.map(exact),
                &r.map(exact),
                inverse,
            )
            .ok_or(PppFilterError::SingularInnovation)?;
            if let Some((xp, pp)) = approximate.filter(|(xp, pp)| finite(xp, pp)) {
                (xp, pp)
            } else {
                let xp = xp.map(|v| v.to_f64().unwrap());
                let pp = pp.map(|v| v.to_f64().unwrap());
                if !finite(&xp, &pp) {
                    return Err(PppFilterError::NonFiniteResult);
                }
                (xp, pp)
            }
        }
    };
    if let Some(state_index) = active
        .iter()
        .enumerate()
        .find_map(|(i, &state_index)| (pp[(i, i)] < 0.0).then_some(state_index))
    {
        return Err(PppFilterError::NegativePosteriorVariance { state_index });
    }
    for (i, &row) in active.iter().enumerate() {
        state[row] = xp[i];
        for (j, &col) in active.iter().enumerate() {
            covariance[row + col * n] = pp[(i, j)];
        }
    }
    Ok(())
}

fn posterior<T: Scalar + Signed + PartialOrd>(
    x: &DMatrix<T>,
    p: &DMatrix<T>,
    h: &DMatrix<T>,
    v: &DMatrix<T>,
    r: &DMatrix<T>,
    invert: impl FnOnce(DMatrix<T>) -> Option<DMatrix<T>>,
) -> Option<(DMatrix<T>, DMatrix<T>)> {
    let ht = h.transpose();
    let f = product(p, h);
    let q = r.zip_map(&product(&ht, &f), |a, b| a + b);
    let gain = product(&f, &invert(q)?);
    let xp = x.zip_map(&product(&gain, v), |a, b| a + b);
    let identity = DMatrix::<T>::identity(p.nrows(), p.nrows());
    let correction = identity.zip_map(&product(&gain, &ht), |a, b| a - b);
    Some((xp, product(&correction, p)))
}

fn certifies_innovation_inverse(
    p: &DMatrix<f64>,
    h: &DMatrix<f64>,
    r: &DMatrix<f64>,
    q: &DMatrix<f64>,
    inverse: &DMatrix<f64>,
) -> bool {
    if q.nrows() == 0 {
        return true;
    }
    let (m, k) = (q.nrows() as f64, p.nrows() as f64);
    let mut residual = product(q, inverse);
    for i in 0..q.nrows() {
        residual[(i, i)] -= 1.0;
    }

    // An infinity norm below one for I − (Hᵀ P H + R) * inverse proves
    // invertibility. Bound each entry's error by the sum of the absolute
    // contributions to it. Large priors or gain entries which only enter
    // the product through small or zero coefficients do not dominate it.
    let abs_h = h.map(f64::abs);
    let abs_inverse = inverse.map(f64::abs);
    let abs_f = product(&p.map(f64::abs), &abs_h);
    let abs_q = product(&abs_h.transpose(), &abs_f).zip_map(r, |a, b| a + b.abs());
    let magnitude = product(&abs_q, &abs_inverse);
    let column_sums: Vec<f64> = abs_inverse
        .column_iter()
        .map(|column| column.iter().sum())
        .collect();

    // Two k-term products, one addition and an m-term product contribute
    // relative error. An absolute allowance covers underflow in all stages.
    let gamma = 8.0 * (2.0 * k + m + 2.0) * f64::EPSILON;
    let h_max = abs_h.iter().copied().fold(0.0, f64::max);
    let underflow = 4.0 * (k + 1.0) * (k * h_max + 1.0) * f64::MIN_POSITIVE;
    residual
        .row_iter()
        .zip(magnitude.row_iter())
        .all(|(residual, magnitude)| {
            residual
                .iter()
                .zip(magnitude.iter())
                .zip(&column_sums)
                .map(|((&error, &bound), &sum)| error.abs() + gamma * bound + underflow * (sum + m))
                .sum::<f64>()
                < 0.5
        })
}

// RTKLIB accumulates each dot product from positive zero, in ascending order.
fn product<T: Scalar + Signed>(a: &DMatrix<T>, b: &DMatrix<T>) -> DMatrix<T> {
    DMatrix::from_fn(a.nrows(), b.ncols(), |i, j| {
        (0..a.ncols()).fold(T::zero(), |sum, k| {
            sum + a[(i, k)].clone() * b[(k, j)].clone()
        })
    })
}

fn inverse<T: Scalar + Signed + PartialOrd>(mut lu: DMatrix<T>) -> Option<DMatrix<T>> {
    let n = lu.nrows();
    let mut scales = Vec::with_capacity(n);
    for row in lu.row_iter() {
        let mut largest = T::zero();
        for a in row.iter() {
            if a.abs() > largest {
                largest = a.abs();
            }
        }
        if largest.is_zero() {
            return None;
        }
        scales.push(T::one() / largest);
    }

    let mut pivots = Vec::with_capacity(n);
    for j in 0..n {
        let mut best = T::zero();
        let mut pivot = None;
        for i in 0..n {
            let mut entry = lu[(i, j)].clone();
            for k in 0..i.min(j) {
                entry = entry - lu[(i, k)].clone() * lu[(k, j)].clone();
            }
            if i >= j {
                let score = scales[i].clone() * entry.abs();
                if score >= best {
                    best = score;
                    pivot = Some(i);
                }
            }
            lu[(i, j)] = entry;
        }
        let pivot = pivot?;
        lu.swap_rows(j, pivot);
        scales[pivot] = scales[j].clone();
        pivots.push(pivot);
        if lu[(j, j)].is_zero() {
            return None;
        }
        if j + 1 < n {
            let reciprocal = T::one() / lu[(j, j)].clone();
            for i in j + 1..n {
                lu[(i, j)] = lu[(i, j)].clone() * reciprocal.clone();
            }
        }
    }

    let mut result = DMatrix::<T>::identity(n, n);
    for mut column in result.column_iter_mut() {
        let mut first_nonzero = None;
        for (i, &pivot) in pivots.iter().enumerate() {
            let mut s = column[pivot].clone();
            column[pivot] = column[i].clone();
            if let Some(start) = first_nonzero {
                for j in start..i {
                    s = s - lu[(i, j)].clone() * column[j].clone();
                }
            } else if !s.is_zero() {
                first_nonzero = Some(i);
            }
            column[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = column[i].clone();
            for j in i + 1..n {
                s = s - lu[(i, j)].clone() * column[j].clone();
            }
            column[i] = s / lu[(i, i)].clone();
        }
    }
    Some(result)
}
