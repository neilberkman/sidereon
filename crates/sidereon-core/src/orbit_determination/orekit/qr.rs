//! Householder QR and normal matrix products in Hipparchus 4.0.3 arithmetic.
//! Copyright Hipparchus contributors. Licensed under Apache-2.0.

use nalgebra::{DMatrix, Scalar};

use crate::astro::math::ad::ScaledF64;

pub(super) trait Entry: Scalar + Copy {
    const ZERO: Self;
    const ONE: Self;

    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn sqrt(self) -> Self;
    fn negate(self) -> Self;
    fn mantissa(self) -> f64;
    fn above_threshold(self, threshold: f64) -> bool;
}

impl Entry for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    fn negate(self) -> Self {
        -self
    }
    fn mantissa(self) -> f64 {
        self
    }
    fn above_threshold(self, threshold: f64) -> bool {
        self.is_finite() && self.abs() > threshold
    }
}

impl Entry for ScaledF64 {
    const ZERO: Self = Self::ZERO;
    const ONE: Self = Self { m: 1.0, e: 0 };

    fn add(self, rhs: Self) -> Self {
        self.add(rhs)
    }
    fn sub(self, rhs: Self) -> Self {
        self.sub(rhs)
    }
    fn mul(self, rhs: Self) -> Self {
        self.mul(rhs)
    }
    fn div(self, rhs: Self) -> Self {
        self.div(rhs)
    }
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    fn negate(self) -> Self {
        self.negate()
    }
    fn mantissa(self) -> f64 {
        self.m
    }
    fn above_threshold(self, threshold: f64) -> bool {
        if !self.is_finite() || self.is_zero() {
            return false;
        }
        let threshold = Self::from_f64(threshold);
        threshold.is_zero() || (self.e, self.m.abs()) > (threshold.e, threshold.m)
    }
}

/// The reflectors are stored in the columns below the upper triangular part.
pub(super) struct Qr<T> {
    reflectors: DMatrix<T>,
    diagonal: Vec<T>,
}

impl<T: Entry> Qr<T> {
    pub(super) fn decompose(mut matrix: DMatrix<T>, threshold: f64) -> Option<Self> {
        let (rows, columns) = matrix.shape();
        if rows < columns {
            return None;
        }
        let mut diagonal = Vec::with_capacity(columns);
        for minor in 0..columns {
            let column = matrix.column(minor);
            let mut squared_norm = T::ZERO;
            for &entry in &column.as_slice()[minor..] {
                squared_norm = squared_norm.add(entry.mul(entry));
            }
            let norm = squared_norm.sqrt();
            let a = if column[minor].mantissa() > 0.0 {
                norm.negate()
            } else {
                norm
            };
            if !a.above_threshold(threshold) {
                return None;
            }
            diagonal.push(a);
            matrix[(minor, minor)] = matrix[(minor, minor)].sub(a);
            let denominator = a.mul(matrix[(minor, minor)]);
            if !denominator.above_threshold(0.0) {
                return None;
            }
            for col in minor + 1..columns {
                let mut alpha = T::ZERO;
                for row in minor..rows {
                    alpha = alpha.sub(matrix[(row, col)].mul(matrix[(row, minor)]));
                }
                alpha = alpha.div(denominator);
                for row in minor..rows {
                    let correction = alpha.mul(matrix[(row, minor)]);
                    matrix[(row, col)] = matrix[(row, col)].sub(correction);
                }
            }
        }
        Some(Self {
            reflectors: matrix,
            diagonal,
        })
    }

    pub(super) fn solve(&self, mut values: Vec<T>) -> Vec<T> {
        self.solve_column(&mut values, false);
        values.truncate(self.diagonal.len());
        values
    }

    pub(super) fn inverse(&self) -> DMatrix<T> {
        let n = self.diagonal.len();
        let mut inverse = DMatrix::from_fn(n, n, |i, j| if i == j { T::ONE } else { T::ZERO });
        for mut column in inverse.column_iter_mut() {
            self.solve_column(column.as_mut_slice(), true);
        }
        inverse
    }

    /// The vector solver divides each scalar. The matrix solver computes
    /// each reciprocal once and multiplies all columns of the right side.
    fn solve_column(&self, values: &mut [T], matrix_rhs: bool) {
        let n = self.diagonal.len();
        for minor in 0..n {
            let column = self.reflectors.column(minor);
            let mut dot = T::ZERO;
            for (&y, &entry) in values[minor..].iter().zip(&column.as_slice()[minor..]) {
                dot = dot.add(y.mul(entry));
            }
            let denominator = self.diagonal[minor].mul(column[minor]);
            dot = if matrix_rhs {
                dot.mul(T::ONE.div(denominator))
            } else {
                dot.div(denominator)
            };
            for (y, &entry) in values[minor..].iter_mut().zip(&column.as_slice()[minor..]) {
                *y = y.add(dot.mul(entry));
            }
        }
        for row in (0..n).rev() {
            values[row] = if matrix_rhs {
                values[row].mul(T::ONE.div(self.diagonal[row]))
            } else {
                values[row].div(self.diagonal[row])
            };
            let y = values[row];
            let column = self.reflectors.column(row);
            for (entry, &r) in values[..row].iter_mut().zip(column.as_slice()) {
                *entry = entry.sub(y.mul(r));
            }
        }
    }
}

pub(super) fn normal_matrix<T: Entry>(jacobian: &DMatrix<T>) -> DMatrix<T> {
    let (rows, columns) = jacobian.shape();
    DMatrix::from_fn(columns, columns, |i, j| {
        let left = jacobian.column(i);
        let right = jacobian.column(j);
        let mut dot = T::ZERO;
        if rows * columns <= 4096 {
            for (&a, &b) in left.iter().zip(right.iter()) {
                dot = dot.add(a.mul(b));
            }
        } else {
            // BlockRealMatrix adds dot products of consecutive 52-row
            // blocks, reducing groups of four products within each block.
            for (a, b) in left.as_slice().chunks(52).zip(right.as_slice().chunks(52)) {
                let mut block = T::ZERO;
                let (a, tail_a) = a.as_chunks::<4>();
                let (b, tail_b) = b.as_chunks::<4>();
                for (a, b) in a.iter().zip(b) {
                    block = block.add(
                        a[0].mul(b[0])
                            .add(a[1].mul(b[1]))
                            .add(a[2].mul(b[2]))
                            .add(a[3].mul(b[3])),
                    );
                }
                for (&a, &b) in tail_a.iter().zip(tail_b) {
                    block = block.add(a.mul(b));
                }
                dot = dot.add(block);
            }
        }
        dot
    })
}
