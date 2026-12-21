//! Netlib Reference BLAS and LAPACK 3.12.1 small-matrix routines, `DDOT` of
//! 3-vectors, unblocked QR factorization (`DGEQR2`, with optional complete
//! pivoting), and NumPy-order pairwise summation.

#![allow(clippy::needless_range_loop)]

mod lstsq;
mod small_matrix;

pub(crate) use lstsq::lstsq;

pub(crate) use small_matrix::{inverse, solve, symmetric_eigen_2x2};

use super::wide::Wide;

/// Machine epsilon `DLAMCH('E') = 2^-53`.
const DLAMCH_E: f64 = f64::from_bits(0x3ca0_0000_0000_0000);
/// Machine precision `DLAMCH('P') = 2^-52`.
const DLAMCH_P: f64 = f64::from_bits(0x3cb0_0000_0000_0000);
/// Safe minimum `DLAMCH('S') = 2^-1022`.
const DLAMCH_S: f64 = f64::from_bits(0x0010_0000_0000_0000);

/// Factor a column-major tall design matrix by Householder QR (`DGEQR2`) and
/// solve `R X = I` for its triangular factor `R` by back-substitution, so
/// `X = R^-1`.
///
/// Without `pivot`, the columns are reduced in order, as `DGEQR2` does. With
/// `pivot`, each step first exchanges rows and columns of the remaining
/// submatrix to put its largest magnitude on the diagonal: the first column,
/// in the current order, that holds that magnitude, and the first row of that
/// column that does. Every reflector then has the largest magnitude of the
/// remaining submatrix at its pivot, so it changes each other row, and adds
/// rounding error to it, by at most a small multiple of that row's own entry
/// in the pivot column. A row much smaller than the others therefore keeps
/// its precision whatever its place in the input.
///
/// The solve runs in [`Wide`] arithmetic, which rounds every operation to 53
/// bits as binary64 does but never overflows or underflows, so an `R^-1`
/// past the binary64 range is still formed. Wherever every intermediate of
/// the binary64 solve is zero or normal, its entries are those of the binary64
/// solve, bit for bit. The first vector gives the order of the columns: row
/// `i` of `X` belongs to design column `order[i]`. Entries below the diagonal
/// are zero, and an entry is not finite where `R` has a zero on its diagonal.
pub(crate) fn qr_inverse_factor(
    m: usize,
    n: usize,
    design: &mut [f64],
    pivot: bool,
) -> (Vec<usize>, Vec<Vec<Wide>>) {
    let mut order: Vec<usize> = (0..n).collect();
    let (mut tau, mut work) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..m.min(n) {
        if pivot {
            let _ = complete_pivot(i, m, n, design, m, None, &mut order);
        }
        dgeqr2_step::<true>(i, m, n, design, m, &mut tau, &mut work);
    }
    let mut inverse = vec![vec![Wide::from(0.0); n]; n];
    for j in 0..n {
        for i in (0..=j).rev() {
            let mut rhs = Wide::from(if i == j { 1.0 } else { 0.0 });
            for k in i + 1..=j {
                rhs = rhs - Wide::from(design[k * m + i]) * inverse[k][j];
            }
            inverse[i][j] = rhs / Wide::from(design[i * m + i]);
        }
    }
    (order, inverse)
}

/// Factor a full-column-rank column-major `m x n` matrix (`m >= n`) by
/// Householder QR (`DGEQR2`) with complete pivoting and return its
/// Moore-Penrose pseudoinverse `(A^T A)^{-1} A^T` in row-major `n x m` layout
/// (`pinv[col * m + row]` holds entry `(col, row)`).
///
/// At each step `i`, complete pivoting moves the entry of largest magnitude
/// in the trailing submatrix to `(i, i)`, swapping rows across all columns
/// (including the previously stored Householder vectors) and tracking both the
/// row and column permutations. This keeps every reflector's update of
/// smaller-weight rows proportional to those rows' own entries, preserving
/// precision across widely graded row weights without squaring the condition
/// number in normal equations.
pub(crate) fn qr_pivoted_pseudoinverse(m: usize, n: usize, design: &mut [f64]) -> Option<Vec<f64>> {
    if n == 0 || m < n || design.len() != m.checked_mul(n)? || !design.iter().all(|v| v.is_finite())
    {
        return None;
    }

    let mut row_order: Vec<usize> = (0..m).collect();
    let mut col_order: Vec<usize> = (0..n).collect();
    let mut tau = vec![0.0_f64; n];
    let mut work = vec![0.0_f64; n];

    for i in 0..n {
        let largest = complete_pivot(i, m, n, design, m, Some(&mut row_order), &mut col_order);
        if !largest.is_finite() || largest == 0.0 {
            return None;
        }
        dgeqr2_step::<false>(i, m, n, design, m, &mut tau, &mut work);
        let diag = design[i * m + i];
        if !diag.is_finite() || diag == 0.0 {
            return None;
        }
    }

    // Accumulate the thin orthogonal factor Q_1 = H_0 ... H_{n-1} [I_n; 0].
    let mut q = vec![0.0_f64; m * n];
    for j in 0..n {
        q[j * m + j] = 1.0;
    }
    for i in (0..n).rev() {
        let v = &design[i * m + i..(i + 1) * m];
        dlarf1f_left::<false>(m - i, n - i, v, tau[i], &mut q[i * m + i..], m, &mut work);
    }

    // Solve R * Y = Q_1^T by back-substitution and unpermute rows and columns.
    let mut pinv = vec![0.0_f64; n * m];
    let mut y = vec![0.0_f64; n];
    for r in 0..m {
        for p in (0..n).rev() {
            let mut rhs = q[p * m + r];
            for k in p + 1..n {
                rhs -= design[k * m + p] * y[k];
            }
            let val = rhs / design[p * m + p];
            if !val.is_finite() {
                return None;
            }
            y[p] = val;
        }
        let orig_r = row_order[r];
        for p in 0..n {
            pinv[col_order[p] * m + orig_r] = y[p];
        }
    }
    Some(pinv)
}

/// Exchange rows and columns of the column-major `m x n` matrix `a` so that
/// the largest magnitude of its submatrix from row and column `i` is at
/// `(i, i)`: the first column of the submatrix, in its current order, that
/// holds that magnitude, and the first row of that column that does. Rows are
/// exchanged across every column and columns across every row, and `row_order`
/// (when provided) and `col_order` follow those exchanges. Returns the pivot
/// magnitude.
fn complete_pivot(
    i: usize,
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    row_order: Option<&mut [usize]>,
    col_order: &mut [usize],
) -> f64 {
    let (mut pivot_row, mut pivot_column, mut largest) = (i, i, 0.0);
    for column in i..n {
        for row in i..m {
            let magnitude = a[column * lda + row].abs();
            if magnitude > largest {
                (pivot_row, pivot_column, largest) = (row, column, magnitude);
            }
        }
    }
    if pivot_row != i {
        for column in 0..n {
            a.swap(column * lda + i, column * lda + pivot_row);
        }
        if let Some(rows) = row_order {
            rows.swap(i, pivot_row);
        }
    }
    if pivot_column != i {
        for row in 0..m {
            a.swap(i * lda + row, pivot_column * lda + row);
        }
        col_order.swap(i, pivot_column);
    }
    largest
}

/// Contiguous binary64 reduction with eight accumulators per block.
pub(crate) fn pairwise_sum(n: usize, value: &impl Fn(usize) -> f64) -> f64 {
    fn block(n: usize, from: usize, value: &impl Fn(usize) -> f64) -> f64 {
        const LANES: usize = 8;
        const BLOCK: usize = 128;
        if n < LANES {
            (from..from + n).fold(-0.0, |sum, i| sum + value(i))
        } else if n <= BLOCK {
            let mut lane: [f64; LANES] = std::array::from_fn(|i| value(from + i));
            let boundary = n - n % LANES;
            for offset in (LANES..boundary).step_by(LANES) {
                for (i, total) in lane.iter_mut().enumerate() {
                    *total += value(from + offset + i);
                }
            }
            let [a, b, c, d, e, f, g, h] = lane;
            let sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
            (boundary..n).fold(sum, |sum, i| sum + value(from + i))
        } else {
            let half = n / 2;
            let split = half - half % LANES;
            block(split, from, value) + block(n - split, from + split, value)
        }
    }
    0.0 + block(n, 0, value)
}

/// Reference BLAS 3.12.1 `DDOT` of two 3-vectors with unit stride.
pub(crate) fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ddot(3, a, b)
}

/// Reference BLAS 3.12.1 `DDOT` with unit stride.
fn ddot(n: usize, dx: &[f64], dy: &[f64]) -> f64 {
    let mut dtemp = 0.0;
    for i in 0..n {
        dtemp = libm::fma(dx[i], dy[i], dtemp);
    }
    dtemp
}

// ===========================================================================
// Reference BLAS and LAPACK 3.12.1 unblocked QR (`DGEQR2`)
// ===========================================================================

/// `a * b + c`, fused when the reference build contracts.
#[inline]
fn multiply_add<const CONTRACT: bool>(a: f64, b: f64, c: f64) -> f64 {
    if CONTRACT {
        libm::fma(a, b, c)
    } else {
        a * b + c
    }
}

/// Reference BLAS 3.12.1 `DNRM2` (Blue's scaling algorithm) with unit stride.
fn dnrm2<const CONTRACT: bool>(n: usize, x: &[f64]) -> f64 {
    if n == 0 {
        return 0.0;
    }
    // Blue's constants for IEEE-754 binary64 (LAPACK 3.12.1 `la_constants`).
    const TSML: f64 = f64::from_bits(0x2000_0000_0000_0000); // 2^-511
    const TBIG: f64 = f64::from_bits(0x5e50_0000_0000_0000); // 2^486
    const SSML: f64 = f64::from_bits(0x6180_0000_0000_0000); // 2^537
    const SBIG: f64 = f64::from_bits(0x1e50_0000_0000_0000); // 2^-538
    const SCL_BIG: f64 = f64::from_bits(0x6190_0000_0000_0000); // 2^538 (1 / sbig)
    const SCL_SML: f64 = f64::from_bits(0x1e60_0000_0000_0000); // 2^-537 (1 / ssml)

    let mut notbig = true;
    let mut asml = 0.0_f64;
    let mut amed = 0.0_f64;
    let mut abig = 0.0_f64;
    for &value in &x[..n] {
        let ax = value.abs();
        if ax > TBIG {
            let scaled = ax * SBIG;
            abig = multiply_add::<CONTRACT>(scaled, scaled, abig);
            notbig = false;
        } else if ax < TSML {
            if notbig {
                let scaled = ax * SSML;
                asml = multiply_add::<CONTRACT>(scaled, scaled, asml);
            }
        } else {
            amed = multiply_add::<CONTRACT>(ax, ax, amed);
        }
    }

    let (scl, sumsq) = if abig > 0.0 {
        if amed > 0.0 || amed > f64::MAX || amed.is_nan() {
            let scaled = amed * SBIG;
            abig = multiply_add::<CONTRACT>(scaled, SBIG, abig);
        }
        (SCL_BIG, abig)
    } else if asml > 0.0 {
        if amed > 0.0 || amed > f64::MAX || amed.is_nan() {
            let amed_sqrt = amed.sqrt();
            let asml_sqrt = asml.sqrt() * SCL_SML;
            let (ymin, ymax) = if asml_sqrt > amed_sqrt {
                (amed_sqrt, asml_sqrt)
            } else {
                (asml_sqrt, amed_sqrt)
            };
            let ratio = ymin / ymax;
            (
                1.0,
                (ymax * ymax) * multiply_add::<CONTRACT>(ratio, ratio, 1.0),
            )
        } else {
            (SCL_SML, asml)
        }
    } else {
        (1.0, amed)
    };
    scl * sumsq.sqrt()
}

fn dscal(n: usize, da: f64, dx: &mut [f64], incx: usize) {
    if n == 0 || da == 1.0 {
        return;
    }
    let mut ix = 0usize;
    for _ in 0..n {
        dx[ix] *= da;
        ix += incx;
    }
}

fn daxpy<const CONTRACT: bool>(
    n: usize,
    da: f64,
    dx: &[f64],
    incx: usize,
    dy: &mut [f64],
    incy: usize,
) {
    if n == 0 || da == 0.0 {
        return;
    }
    let mut ix = 0usize;
    let mut iy = 0usize;
    for _ in 0..n {
        dy[iy] = multiply_add::<CONTRACT>(da, dx[ix], dy[iy]);
        ix += incx;
        iy += incy;
    }
}

fn dger<const CONTRACT: bool>(
    m: usize,
    n: usize,
    alpha: f64,
    x: &[f64],
    y: &[f64],
    a: &mut [f64],
    lda: usize,
) {
    if m == 0 || n == 0 || alpha == 0.0 {
        return;
    }
    for j in 0..n {
        if y[j] != 0.0 {
            let temp = alpha * y[j];
            let col = j * lda;
            for i in 0..m {
                a[col + i] = multiply_add::<CONTRACT>(x[i], temp, a[col + i]);
            }
        }
    }
}

fn dlapy2<const CONTRACT: bool>(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if y.is_nan() {
        return y;
    }
    let xabs = x.abs();
    let yabs = y.abs();
    let (w, z) = if xabs > yabs {
        (xabs, yabs)
    } else {
        (yabs, xabs)
    };
    if z == 0.0 || w > f64::MAX {
        w
    } else {
        let ratio = z / w;
        w * multiply_add::<CONTRACT>(ratio, ratio, 1.0).sqrt()
    }
}

fn iladlc(m: usize, n: usize, a: &[f64], lda: usize) -> usize {
    if n == 0 {
        return 0;
    }
    if a[(n - 1) * lda] != 0.0 || a[(n - 1) * lda + (m - 1)] != 0.0 {
        return n;
    }
    let mut j = n;
    while j > 0 {
        let col = (j - 1) * lda;
        for i in 0..m {
            if a[col + i] != 0.0 {
                return j;
            }
        }
        j -= 1;
    }
    0
}

/// LAPACK 3.12.1 `DLARFG`: generates an elementary reflector `H` (unit stride).
fn dlarfg<const CONTRACT: bool>(n: usize, alpha: &mut f64, x: &mut [f64]) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    let mut xnorm = dnrm2::<CONTRACT>(n - 1, x);
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -dlapy2::<CONTRACT>(*alpha, xnorm).copysign(*alpha);
    let safmin = DLAMCH_S / DLAMCH_E;
    let mut knt = 0usize;
    if beta.abs() < safmin {
        let rsafmn = 1.0 / safmin;
        loop {
            knt += 1;
            dscal(n - 1, rsafmn, x, 1);
            beta *= rsafmn;
            *alpha *= rsafmn;
            if beta.abs() >= safmin || knt >= 20 {
                break;
            }
        }
        xnorm = dnrm2::<CONTRACT>(n - 1, x);
        beta = -dlapy2::<CONTRACT>(*alpha, xnorm).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    dscal(n - 1, 1.0 / (*alpha - beta), x, 1);
    for _ in 0..knt {
        beta *= safmin;
    }
    *alpha = beta;
    tau
}

/// LAPACK 3.12.1 `DLARF1F` (`SIDE = 'L'`, `INCV = 1`): applies an elementary
/// reflector with implicit `v(1) = 1` from the left.
fn dlarf1f_left<const CONTRACT: bool>(
    m: usize,
    n: usize,
    v: &[f64],
    tau: f64,
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
) {
    if tau == 0.0 {
        return;
    }
    let mut lastv = m;
    while lastv > 1 && v[lastv - 1] == 0.0 {
        lastv -= 1;
    }
    let lastc = iladlc(lastv, n, c, ldc);
    if lastc == 0 {
        return;
    }
    if lastv == 1 {
        dscal(lastc, 1.0 - tau, c, ldc);
    } else {
        // work(1:lastc) := C(2:lastv, 1:lastc)^T * v(2:lastv)
        for (j, slot) in work.iter_mut().take(lastc).enumerate() {
            let col = j * ldc;
            let mut temp = 0.0;
            for i in 0..lastv - 1 {
                temp = multiply_add::<CONTRACT>(c[col + 1 + i], v[1 + i], temp);
            }
            *slot = multiply_add::<CONTRACT>(1.0, temp, 0.0);
        }
        // work(1:lastc) += C(1, 1:lastc)^T
        daxpy::<CONTRACT>(lastc, 1.0, c, ldc, work, 1);
        // C(1, 1:lastc) -= tau * work(1:lastc)^T
        daxpy::<CONTRACT>(lastc, -tau, work, 1, c, ldc);
        // C(2:lastv, 1:lastc) -= tau * v(2:lastv) * work(1:lastc)^T
        dger::<CONTRACT>(lastv - 1, lastc, -tau, &v[1..], work, &mut c[1..], ldc);
    }
}

/// Step `i` of LAPACK 3.12.1 `DGEQR2`, the unblocked QR factorization:
/// generate the reflector of column `i` from row `i` down and apply it to the
/// columns after it.
fn dgeqr2_step<const CONTRACT: bool>(
    i: usize,
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    tau: &mut [f64],
    work: &mut [f64],
) {
    let col = i * lda;
    let mut alpha = a[col + i];
    let x_start = col + (i + 1).min(m - 1);
    tau[i] = dlarfg::<CONTRACT>(m - i, &mut alpha, &mut a[x_start..]);
    a[col + i] = alpha;
    if i + 1 < n {
        let (left, right) = a.split_at_mut((i + 1) * lda);
        let v = &left[col + i..];
        dlarf1f_left::<CONTRACT>(m - i, n - i - 1, v, tau[i], &mut right[i..], lda, work);
    }
}
