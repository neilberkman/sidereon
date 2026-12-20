//! Exact rational linear algebra for active-set solves and numerical recovery.

use num_traits::Zero;

pub(crate) use num_rational::BigRational as Rational;

pub(crate) fn rational(value: f64) -> Rational {
    Rational::from_float(value).expect("validated finite operand")
}

pub(crate) fn dot(a: &[Rational], b: &[Rational]) -> Rational {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Solve an augmented system exactly, with zero for any nonpivot variables.
pub(crate) fn solve(mut rows: Vec<Vec<Rational>>, n: usize) -> Option<Vec<Rational>> {
    let mut pivots = Vec::with_capacity(n);
    for col in 0..n {
        let next = pivots.len();
        let Some(pivot) = (next..rows.len()).find(|&i| !rows[i][col].is_zero()) else {
            continue;
        };
        rows.swap(next, pivot);
        let (before, current) = rows.split_at_mut(next);
        let (pivot, after) = current.split_first_mut().unwrap();
        let divisor = pivot[col].clone();
        for value in &mut pivot[col..] {
            *value /= &divisor;
        }
        for row in before.iter_mut().chain(after) {
            let factor = row[col].clone();
            if !factor.is_zero() {
                for (value, p) in row[col..].iter_mut().zip(&pivot[col..]) {
                    *value -= &factor * p;
                }
            }
        }
        pivots.push(col);
    }
    if rows[pivots.len()..].iter().any(|row| !row[n].is_zero()) {
        return None;
    }
    let mut x = vec![Rational::zero(); n];
    for (i, col) in pivots.into_iter().enumerate() {
        x[col] = rows[i][n].clone();
    }
    Some(x)
}
