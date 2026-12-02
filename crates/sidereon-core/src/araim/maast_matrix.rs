//! Real matrix operations used by the MAAST baseline.

/// Dense columns in index order.
pub(super) type Matrix = Vec<Vec<f64>>;

pub(super) fn zeros(rows: usize, columns: usize) -> Matrix {
    vec![vec![0.0; rows]; columns]
}

pub(super) fn transpose(matrix: &Matrix) -> Matrix {
    (0..matrix[0].len())
        .map(|row| matrix.iter().map(|column| column[row]).collect())
        .collect()
}

pub(super) fn product(left: &Matrix, right: &Matrix) -> Matrix {
    right.iter().map(|column| matvec(left, column)).collect()
}

// The DGEMM and DGEMV inner updates fuse the product and addition.
fn matvec(matrix: &Matrix, vector: &[f64]) -> Vec<f64> {
    let mut product = vec![0.0; matrix[0].len()];
    for (column, &scale) in matrix.iter().zip(vector) {
        for (value, &coefficient) in product.iter_mut().zip(column) {
            *value = libm::fma(coefficient, scale, *value);
        }
    }
    product
}

pub(super) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .fold(0.0, |sum, (&a, &b)| libm::fma(a, b, sum))
}

pub(super) fn inverse(matrix: Matrix) -> Option<Matrix> {
    let n = matrix.len();
    let upper = (0..n).all(|j| matrix[j][j] != 0.0 && (j + 1..n).all(|i| matrix[j][i] == 0.0));
    let lower = (0..n).all(|j| matrix[j][j] != 0.0 && (0..j).all(|i| matrix[j][i] == 0.0));
    if upper || lower {
        let mut result = matrix;
        invert_triangle(&mut result, upper);
        return Some(result);
    }

    let symmetric = (0..n).all(|j| {
        matrix[j][j] > 0.0
            && (0..j).all(|i| {
                let value = matrix[j][i];
                value == matrix[i][j] && value * value < matrix[i][i] * matrix[j][j]
            })
    });
    if symmetric {
        let mut factor = matrix.clone();
        if cholesky(&mut factor, 0, n).is_some() {
            invert_triangle(&mut factor, true);
            return Some(upper_times_transpose(factor));
        }
    }
    invert_lu(matrix)
}

// DGETRF2 factors a panel, solves the upper-right block, and updates the
// trailing block before recurring. Pivot ties take the first row.
fn factor_lu(a: &mut Matrix, start: usize, end: usize, pivots: &mut [usize]) -> Option<()> {
    let n = a.len();
    if end - start == 1 {
        let mut pivot = start;
        for row in start + 1..n {
            if a[start][row].abs() > a[start][pivot].abs() {
                pivot = row;
            }
        }
        pivots[start] = pivot;
        a[start].swap(start, pivot);
        let diagonal = a[start][start];
        if diagonal == 0.0 || !diagonal.is_finite() {
            return None;
        }
        if diagonal.abs() >= f64::MIN_POSITIVE {
            let scale = 1.0 / diagonal;
            for value in &mut a[start][start + 1..] {
                *value *= scale;
            }
        } else {
            for value in &mut a[start][start + 1..] {
                *value /= diagonal;
            }
        }
        return Some(());
    }

    let mid = start + (end - start) / 2;
    factor_lu(a, start, mid, pivots)?;
    for col in mid..end {
        for (row, &pivot) in pivots.iter().enumerate().take(mid).skip(start) {
            a[col].swap(row, pivot);
        }
        for k in start..mid {
            let value = a[col][k];
            if value != 0.0 {
                for row in k + 1..mid {
                    a[col][row] = libm::fma(-value, a[k][row], a[col][row]);
                }
            }
        }
        for k in start..mid {
            let scale = -a[col][k];
            for row in mid..n {
                a[col][row] = libm::fma(a[k][row], scale, a[col][row]);
            }
        }
    }
    factor_lu(a, mid, end, pivots)?;
    for col in &mut a[start..mid] {
        for (row, &pivot) in pivots.iter().enumerate().take(end).skip(mid) {
            col.swap(row, pivot);
        }
    }
    Some(())
}

// DTRTI2 uses a triangular matrix-vector product followed by DSCAL.
fn invert_triangle(a: &mut Matrix, upper: bool) {
    let n = a.len();
    for step in 0..n {
        let col = if upper { step } else { n - 1 - step };
        a[col][col] = 1.0 / a[col][col];
        let scale = -a[col][col];
        for k in 0..step {
            let j = if upper { k } else { n - 1 - k };
            let x = a[col][j];
            if x != 0.0 {
                let rows = if upper { 0..j } else { j + 1..n };
                for row in rows {
                    a[col][row] = libm::fma(x, a[j][row], a[col][row]);
                }
                a[col][j] *= a[j][j];
            }
        }
        let rows = if upper { 0..col } else { col + 1..n };
        for value in &mut a[col][rows] {
            *value *= scale;
        }
    }
}

// DGETRI solves inv(A) L = inv(U) in reverse column order.
fn invert_lu(mut a: Matrix) -> Option<Matrix> {
    let n = a.len();
    let mut pivots = vec![0; n];
    factor_lu(&mut a, 0, n, &mut pivots)?;
    invert_triangle(&mut a, true);
    for col in (0..n).rev() {
        let (leading, trailing) = a.split_at_mut(col + 1);
        let inverse_column = &mut leading[col];
        let work = inverse_column[col + 1..].to_vec();
        inverse_column[col + 1..].fill(0.0);
        for (column, multiplier) in trailing.iter().zip(work) {
            for (value, &coefficient) in inverse_column.iter_mut().zip(column) {
                *value = libm::fma(coefficient, -multiplier, *value);
            }
        }
    }
    for (col, pivot) in pivots.into_iter().enumerate().rev().skip(1) {
        a.swap(col, pivot);
    }
    Some(a)
}

// DPOTRF2 uses a transposed triangular solve and a transposed DSYRK update.
fn cholesky(a: &mut Matrix, start: usize, end: usize) -> Option<()> {
    if end - start == 1 {
        let diagonal = &mut a[start][start];
        if *diagonal <= 0.0 || !diagonal.is_finite() {
            return None;
        }
        *diagonal = diagonal.sqrt();
        return Some(());
    }
    let mid = start + (end - start) / 2;
    cholesky(a, start, mid)?;
    for col in mid..end {
        for row in start..mid {
            let mut value = a[col][row];
            for k in start..row {
                value = libm::fma(-a[row][k], a[col][k], value);
            }
            a[col][row] = value / a[row][row];
        }
    }
    for col in mid..end {
        for row in mid..=col {
            let sum = dot(&a[row][start..mid], &a[col][start..mid]);
            a[col][row] -= sum;
        }
    }
    cholesky(a, mid, end)
}

// DLAUU2 forms U Uᵀ in place from the inverse triangular factor.
fn upper_times_transpose(mut a: Matrix) -> Matrix {
    let n = a.len();
    for col in 0..n {
        let diagonal = a[col][col];
        for row in 0..col {
            a[col][row] *= diagonal;
        }
        if col + 1 == n {
            a[col][col] *= diagonal;
        } else {
            let mut sum = 0.0;
            for k in col..n {
                sum = libm::fma(a[k][col], a[k][col], sum);
            }
            a[col][col] = sum;
            for k in col + 1..n {
                let scale = a[k][col];
                for row in 0..col {
                    a[col][row] = libm::fma(a[k][row], scale, a[col][row]);
                }
            }
        }
    }
    for col in 0..n {
        for row in col + 1..n {
            a[col][row] = a[row][col];
        }
    }
    a
}
