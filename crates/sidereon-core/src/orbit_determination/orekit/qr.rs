//! Householder QR and normal matrix products in Hipparchus 4.0.3 arithmetic.
//! Copyright Hipparchus contributors. Licensed under Apache-2.0.

use nalgebra::DMatrix;

/// The reflectors are stored in the columns below the upper triangular part.
pub(super) struct Qr {
    reflectors: DMatrix<f64>,
    diagonal: Vec<f64>,
}

impl Qr {
    pub(super) fn decompose(mut matrix: DMatrix<f64>, threshold: f64) -> Option<Self> {
        let (rows, columns) = matrix.shape();
        if rows < columns {
            return None;
        }
        let mut diagonal = Vec::with_capacity(columns);
        for minor in 0..columns {
            let column = matrix.column(minor);
            let mut squared_norm = 0.0;
            for &entry in &column.as_slice()[minor..] {
                squared_norm += entry * entry;
            }
            let norm = squared_norm.sqrt();
            let a = if column[minor] > 0.0 { -norm } else { norm };
            if !a.is_finite() || a.abs() <= threshold {
                return None;
            }
            diagonal.push(a);
            matrix[(minor, minor)] -= a;
            for col in minor + 1..columns {
                let mut alpha = 0.0;
                for row in minor..rows {
                    alpha -= matrix[(row, col)] * matrix[(row, minor)];
                }
                alpha /= a * matrix[(minor, minor)];
                for row in minor..rows {
                    let correction = alpha * matrix[(row, minor)];
                    matrix[(row, col)] -= correction;
                }
            }
        }
        Some(Self {
            reflectors: matrix,
            diagonal,
        })
    }

    pub(super) fn solve(&self, mut values: Vec<f64>) -> Vec<f64> {
        self.solve_column(&mut values, false);
        values.truncate(self.diagonal.len());
        values
    }

    pub(super) fn inverse(&self) -> DMatrix<f64> {
        let n = self.diagonal.len();
        let mut inverse = DMatrix::identity(n, n);
        for mut column in inverse.column_iter_mut() {
            self.solve_column(column.as_mut_slice(), true);
        }
        inverse
    }

    /// The vector solver divides each scalar. The matrix solver computes
    /// each reciprocal once and multiplies all columns of the right side.
    fn solve_column(&self, values: &mut [f64], matrix_rhs: bool) {
        let n = self.diagonal.len();
        for minor in 0..n {
            let column = self.reflectors.column(minor);
            let mut dot = 0.0;
            for (&y, &entry) in values[minor..].iter().zip(&column.as_slice()[minor..]) {
                dot += y * entry;
            }
            let denominator = self.diagonal[minor] * column[minor];
            if matrix_rhs {
                dot *= 1.0 / denominator;
            } else {
                dot /= denominator;
            }
            for (y, &entry) in values[minor..].iter_mut().zip(&column.as_slice()[minor..]) {
                *y += dot * entry;
            }
        }
        for row in (0..n).rev() {
            if matrix_rhs {
                values[row] *= 1.0 / self.diagonal[row];
            } else {
                values[row] /= self.diagonal[row];
            }
            let y = values[row];
            let column = self.reflectors.column(row);
            for (entry, &r) in values[..row].iter_mut().zip(column.as_slice()) {
                *entry -= y * r;
            }
        }
    }
}

pub(super) fn normal_matrix(jacobian: &DMatrix<f64>) -> DMatrix<f64> {
    let (rows, columns) = jacobian.shape();
    DMatrix::from_fn(columns, columns, |i, j| {
        let left = jacobian.column(i);
        let right = jacobian.column(j);
        let mut dot = 0.0;
        if rows * columns <= 4096 {
            for (&a, &b) in left.iter().zip(right.iter()) {
                dot += a * b;
            }
        } else {
            // BlockRealMatrix adds dot products of consecutive 52-row
            // blocks, reducing groups of four products within each block.
            for (a, b) in left.as_slice().chunks(52).zip(right.as_slice().chunks(52)) {
                let mut block = 0.0;
                let (a, tail_a) = a.as_chunks::<4>();
                let (b, tail_b) = b.as_chunks::<4>();
                for (a, b) in a.iter().zip(b) {
                    block += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
                }
                for (&a, &b) in tail_a.iter().zip(tail_b) {
                    block += a * b;
                }
                dot += block;
            }
        }
        dot
    })
}
