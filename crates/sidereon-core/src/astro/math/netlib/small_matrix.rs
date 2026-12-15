use super::{DLAMCH_E, DLAMCH_P, DLAMCH_S};

/// DGESV with an identity right-hand side. Small systems use the recursive
/// DGETRF2 factorization and the two DTRSM triangular solves of DGETRS.
pub(crate) fn inverse(matrix: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = matrix.len();
    let identity = (0..n)
        .map(|i| {
            let mut row = vec![0.0; n];
            row[i] = 1.0;
            row
        })
        .collect();
    solve(matrix, identity)
}

/// DGESV for the columns of `rhs`, which has one row per row of `matrix`.
/// Small systems use the recursive DGETRF2 factorization, the DLASWP row
/// interchanges and the two DTRSM triangular solves of DGETRS. Returns `None`
/// for a non-finite matrix, a zero pivot or a non-finite solution.
pub(crate) fn solve(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = matrix.len();
    if n == 0 {
        return Some(rhs);
    }
    if rhs.len() != n || matrix.iter().flatten().any(|value| !value.is_finite()) {
        return None;
    }
    let mut pivots = vec![0; n];
    factor(&mut matrix, &mut pivots, 0, n)?;
    for (i, &pivot) in pivots.iter().enumerate() {
        rhs.swap(i, pivot);
    }
    for j in 0..rhs[0].len() {
        for k in 0..n {
            let value = rhs[k][j];
            if value != 0.0 {
                for i in k + 1..n {
                    rhs[i][j] -= value * matrix[i][k];
                }
            }
        }
        for k in (0..n).rev() {
            if rhs[k][j] != 0.0 {
                let value = rhs[k][j] / matrix[k][k];
                rhs[k][j] = value;
                for i in 0..k {
                    rhs[i][j] -= value * matrix[i][k];
                }
            }
        }
    }
    rhs.iter()
        .flatten()
        .all(|value| value.is_finite())
        .then_some(rhs)
}

fn factor(matrix: &mut [Vec<f64>], pivots: &mut [usize], first: usize, end: usize) -> Option<()> {
    if end - first == 1 {
        let mut pivot = first;
        for i in first + 1..matrix.len() {
            if matrix[i][first].abs() > matrix[pivot][first].abs() {
                pivot = i;
            }
        }
        pivots[first] = pivot;
        let diagonal = matrix[pivot][first];
        if diagonal == 0.0 || !diagonal.is_finite() {
            return None;
        }
        matrix[pivot][first] = matrix[first][first];
        matrix[first][first] = diagonal;
        if diagonal.abs() >= DLAMCH_S {
            let reciprocal = 1.0 / diagonal;
            for row in &mut matrix[first + 1..] {
                row[first] *= reciprocal;
            }
        } else {
            for row in &mut matrix[first + 1..] {
                row[first] /= diagonal;
            }
        }
        return Some(());
    }

    let middle = first + (end - first) / 2;
    factor(matrix, pivots, first, middle)?;
    swap_row_ranges(matrix, pivots, first..middle, middle..end);

    for j in middle..end {
        for k in first..middle {
            let value = matrix[k][j];
            if value != 0.0 {
                for i in k + 1..middle {
                    matrix[i][j] -= value * matrix[i][k];
                }
            }
        }
        for k in first..middle {
            let value = -matrix[k][j];
            for i in middle..matrix.len() {
                matrix[i][j] += value * matrix[i][k];
            }
        }
    }

    factor(matrix, pivots, middle, end)?;
    swap_row_ranges(matrix, pivots, middle..end, first..middle);
    Some(())
}

fn swap_row_ranges(
    matrix: &mut [Vec<f64>],
    pivots: &[usize],
    rows: std::ops::Range<usize>,
    columns: std::ops::Range<usize>,
) {
    for i in rows {
        let pivot = pivots[i];
        if i != pivot {
            for j in columns.clone() {
                let value = matrix[i][j];
                matrix[i][j] = matrix[pivot][j];
                matrix[pivot][j] = value;
            }
        }
    }
}

/// Eigenvalues in ascending order, their common rescaling factor, and the
/// major eigenvector from the two-element DSYEVD tridiagonal eigensolve.
///
/// DSYEVD multiplies the scaled eigenvalues by the returned factor. Diagonal
/// matrices are scaled too, so an entry far below the norm can become zero.
pub(crate) fn symmetric_eigen_2x2(a: f64, b: f64, c: f64) -> ([f64; 2], f64, [f64; 2]) {
    let diagonal = |a, c| {
        if c < a {
            ([c, a], [1.0, 0.0])
        } else {
            ([a, c], [0.0, 1.0])
        }
    };

    let norm = a.abs().max(b.abs()).max(c.abs());
    let bound = (DLAMCH_S / DLAMCH_P).sqrt();
    let scale = if norm > 0.0 && norm < bound {
        bound / norm
    } else if norm > 1.0 / bound {
        (1.0 / bound) / norm
    } else {
        1.0
    };
    let (a, b, c) = (a * scale, b * scale, c * scale);
    let split = a.abs().sqrt() * c.abs().sqrt() * DLAMCH_E;
    let (values, vector) = if b.abs() <= split {
        diagonal(a, c)
    } else {
        let norm = a.abs().max(b.abs()).max(c.abs());
        let eps_squared = DLAMCH_E * DLAMCH_E;
        let minimum = DLAMCH_S.sqrt() / eps_squared;
        let tridiagonal_scale = if norm < minimum { minimum / norm } else { 1.0 };
        let (a, b, c) = (
            a * tridiagonal_scale,
            b * tridiagonal_scale,
            c * tridiagonal_scale,
        );
        let unscale = if tridiagonal_scale == 1.0 {
            1.0
        } else {
            norm / minimum
        };
        if b * b <= (eps_squared * a.abs()) * c.abs() + DLAMCH_S {
            let (values, vector) = diagonal(a * unscale, c * unscale);
            return (values, 1.0 / scale, vector);
        }
        let (first, second, cosine, sine) = dlaev2(a, b, c);
        let (first, second) = (first * unscale, second * unscale);
        let mut first_vector = [cosine + sine * 0.0, cosine * 0.0 + sine];
        let mut second_vector = [cosine * 0.0 - sine, cosine - sine * 0.0];
        if cosine == 1.0 && sine == 0.0 {
            first_vector = [1.0, 0.0];
            second_vector = [0.0, 1.0];
        }
        if second < first {
            ([second, first], first_vector)
        } else {
            ([first, second], second_vector)
        }
    };
    (values, 1.0 / scale, vector)
}

fn dlaev2(a: f64, b: f64, c: f64) -> (f64, f64, f64, f64) {
    let sum = a + c;
    let delta = a - c;
    let two_b = b + b;
    let (d, e) = (delta.abs(), two_b.abs());
    let root = if d == e {
        e * std::f64::consts::SQRT_2
    } else {
        let largest = d.max(e);
        let ratio = d.min(e) / largest;
        largest * (1.0 + ratio * ratio).sqrt()
    };
    let (large, small) = if sum == 0.0 {
        (0.5 * root, -0.5 * root)
    } else {
        let large = if sum < 0.0 {
            0.5 * (sum - root)
        } else {
            0.5 * (sum + root)
        };
        let (hi, lo) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
        (large, (hi / large) * lo - (b / large) * b)
    };

    let offset = if delta < 0.0 {
        delta - root
    } else {
        delta + root
    };
    let (cosine, sine) = if offset.abs() > e {
        let cotangent = -two_b / offset;
        let sine = 1.0 / (1.0 + cotangent * cotangent).sqrt();
        (cotangent * sine, sine)
    } else if e == 0.0 {
        (1.0, 0.0)
    } else {
        let tangent = -offset / two_b;
        let cosine = 1.0 / (1.0 + tangent * tangent).sqrt();
        (cosine, tangent * cosine)
    };
    let (cosine, sine) = if (sum < 0.0) == (delta < 0.0) {
        (-sine, cosine)
    } else {
        (cosine, sine)
    };
    (large, small, cosine, sine)
}
