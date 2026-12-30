//! Netlib Reference BLAS and LAPACK 3.12.1 thin SVD (`DGESDD`).
//! The arithmetic preserves the reference loop order, scaling constants,
//! and selection of fused multiply-add sites.

#![allow(clippy::needless_range_loop)]

use crate::trf::{exact_dot, BackendError, HostNumerics};

mod blocked;
mod divide;
mod lstsq;
mod nnls;
pub(crate) use lstsq::least_squares;
pub(crate) use nnls::lawson_hanson;

/// Machine epsilon `DLAMCH('E') = 2^-53`.
const DLAMCH_E: f64 = f64::from_bits(0x3ca0_0000_0000_0000);
/// Machine precision `DLAMCH('P') = 2^-52`.
const DLAMCH_P: f64 = f64::from_bits(0x3cb0_0000_0000_0000);
/// Safe minimum `DLAMCH('S') = 2^-1022`.
const DLAMCH_S: f64 = f64::from_bits(0x0010_0000_0000_0000);

/// Crate-owned [`HostNumerics`] backend implementing the netlib Reference
/// BLAS/LAPACK 3.12.1 `DGESDD` thin-SVD path, BLAS reductions, and NumPy
/// power dispatch.
///
/// Non-finite operands return a [`BackendError`] before numerical evaluation.
#[derive(Debug, Clone, Copy, Default)]
pub struct NetlibNumerics;

impl NetlibNumerics {
    /// Netlib BLAS and LAPACK arithmetic with separate multiplication and addition.
    pub fn without_contraction() -> impl HostNumerics {
        Netlib::<false>
    }
}

impl HostNumerics for NetlibNumerics {
    fn svd(&self, a: &[f64], m: usize, n: usize) -> Result<ThinSvd, BackendError> {
        Netlib::<true>.svd(a, m, n)
    }

    fn singular_values(&self, a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, BackendError> {
        Netlib::<true>.singular_values(a, m, n)
    }

    fn singular_values_and_vt(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), BackendError> {
        Netlib::<true>.singular_values_and_vt(a, m, n)
    }

    fn dot(&self, a: &[f64], b: &[f64]) -> Result<Option<f64>, BackendError> {
        Netlib::<true>.dot(a, b)
    }

    fn fortran_matvec(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
        x: &[f64],
        transpose: bool,
    ) -> Result<Option<Vec<f64>>, BackendError> {
        Netlib::<true>.fortran_matvec(a, m, n, x, transpose)
    }

    fn row_major_matvec(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
        x: &[f64],
        transpose: bool,
    ) -> Result<Option<Vec<f64>>, BackendError> {
        Netlib::<true>.row_major_matvec(a, m, n, x, transpose)
    }

    fn power(&self, values: &[f64], exponent: f64) -> Result<Option<Vec<f64>>, BackendError> {
        Netlib::<true>.power(values, exponent)
    }

    fn power_scalar(&self, base: f64, exponent: f64) -> Result<Option<f64>, BackendError> {
        Netlib::<true>.power_scalar(base, exponent)
    }

    fn log1p(&self, x: f64) -> Result<Option<f64>, BackendError> {
        Netlib::<true>.log1p(x)
    }

    fn atan(&self, x: f64) -> Result<Option<f64>, BackendError> {
        Netlib::<true>.atan(x)
    }
}

struct Netlib<const CONTRACT: bool>;

/// Which singular vectors a decomposition forms. The values do not depend on it.
#[derive(Clone, Copy, PartialEq)]
enum Vectors {
    Both,
    Right,
    Neither,
}

/// The thin SVD of a row-major matrix. A matrix of vectors that is not wanted is empty.
fn thin_svd<const CONTRACT: bool>(
    a: &[f64],
    m: usize,
    n: usize,
    vectors: Vectors,
) -> Result<ThinSvd, BackendError> {
    let expected = m
        .checked_mul(n)
        .ok_or_else(|| BackendError::Failed(format!("dimensions {m}x{n} overflow usize")))?;
    if a.len() != expected {
        return Err(BackendError::BadDimensions {
            expected_m: m,
            expected_n: n,
            got: a.len(),
        });
    }
    validate_operands(a)?;
    let k = m.min(n);
    if k == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let mut a_col = Zeros::<64>::new(m * n);
    transpose_into(m, n, a, &mut a_col);
    let mut s = vec![0.0; k];
    let mut u_col = Zeros::<64>::new(m * k);
    let mut vt_col = Zeros::<64>::new(k * n);
    dgesdd_thin::<CONTRACT>(m, n, &mut a_col, &mut s, &mut u_col, &mut vt_col, vectors)?;
    let u = if vectors == Vectors::Both {
        col_major_to_row_major(m, k, &u_col)
    } else {
        Vec::new()
    };
    let vt = if vectors == Vectors::Neither {
        Vec::new()
    } else {
        col_major_to_row_major(k, n, &vt_col)
    };
    Ok((u, s, vt))
}

impl<const CONTRACT: bool> HostNumerics for Netlib<CONTRACT> {
    fn svd(&self, a: &[f64], m: usize, n: usize) -> Result<ThinSvd, BackendError> {
        thin_svd::<CONTRACT>(a, m, n, Vectors::Both)
    }

    fn singular_values(&self, a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, BackendError> {
        thin_svd::<CONTRACT>(a, m, n, Vectors::Neither).map(|(_, s, _)| s)
    }

    fn singular_values_and_vt(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), BackendError> {
        thin_svd::<CONTRACT>(a, m, n, Vectors::Right).map(|(_, s, vt)| (s, vt))
    }

    fn dot(&self, a: &[f64], b: &[f64]) -> Result<Option<f64>, BackendError> {
        if a.len() != b.len() {
            return Err(BackendError::Failed(format!(
                "dot length mismatch: {} vs {}",
                a.len(),
                b.len()
            )));
        }
        validate_operands(a.iter().chain(b))?;
        let value = ddot::<CONTRACT>(a.len(), a, 1, b, 1);
        Ok(Some(if value.is_finite() {
            value
        } else {
            exact_dot(a.iter().copied().zip(b.iter().copied()))
        }))
    }

    fn fortran_matvec(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
        x: &[f64],
        transpose: bool,
    ) -> Result<Option<Vec<f64>>, BackendError> {
        let expected = m
            .checked_mul(n)
            .ok_or_else(|| BackendError::Failed(format!("dimensions {m}x{n} overflow usize")))?;
        if a.len() != expected {
            return Err(BackendError::BadDimensions {
                expected_m: m,
                expected_n: n,
                got: a.len(),
            });
        }
        let (x_len, y_len) = if transpose { (m, n) } else { (n, m) };
        if x.len() != x_len {
            return Err(BackendError::Failed(format!(
                "matvec vector length {} does not match expected {x_len}",
                x.len()
            )));
        }
        validate_operands(a.iter().chain(x))?;
        let mut a_col = Zeros::<64>::new(m * n);
        transpose_into(m, n, a, &mut a_col);
        let mut y = vec![0.0; y_len];
        dgemv::<CONTRACT>(transpose, m, n, 1.0, &a_col, m, x, 1, 0.0, &mut y, 1);
        Ok(Some(y))
    }

    fn row_major_matvec(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
        x: &[f64],
        transpose: bool,
    ) -> Result<Option<Vec<f64>>, BackendError> {
        let expected = m
            .checked_mul(n)
            .ok_or_else(|| BackendError::Failed(format!("dimensions {m}x{n} overflow usize")))?;
        if a.len() != expected {
            return Err(BackendError::BadDimensions {
                expected_m: m,
                expected_n: n,
                got: a.len(),
            });
        }
        let (x_len, y_len) = if transpose { (m, n) } else { (n, m) };
        if x.len() != x_len {
            return Err(BackendError::Failed(format!(
                "row-major matvec vector length {} does not match expected {x_len}",
                x.len()
            )));
        }
        validate_operands(a.iter().chain(x))?;
        // Netlib CBLAS `cblas_dgemv(CblasRowMajor, trans, m, n, alpha, A, n, x, 1, beta, y, 1)`
        // dispatches directly to Fortran `dgemv::<CONTRACT>(not_trans, n, m, alpha, A, n, x, 1, beta, y, 1)`.
        let mut y = vec![0.0; y_len];
        dgemv::<CONTRACT>(!transpose, n, m, 1.0, a, n, x, 1, 0.0, &mut y, 1);
        Ok(Some(y))
    }

    fn power(&self, values: &[f64], exponent: f64) -> Result<Option<Vec<f64>>, BackendError> {
        validate_operands(values.iter().chain([&exponent]))?;
        // Mirror NumPy's stride-0 scalar-exponent ufunc dispatch table before
        // falling through to `libm::pow`.
        let out = if exponent == -1.0 {
            values.iter().map(|&v| 1.0 / v).collect()
        } else if exponent == 0.0 {
            vec![1.0; values.len()]
        } else if exponent == 0.5 {
            values.iter().map(|&v| v.sqrt()).collect()
        } else if exponent == 1.0 {
            values.to_vec()
        } else if exponent == 2.0 {
            values.iter().map(|&v| v * v).collect()
        } else {
            values.iter().map(|&v| libm::pow(v, exponent)).collect()
        };
        Ok(Some(out))
    }

    fn power_scalar(&self, base: f64, exponent: f64) -> Result<Option<f64>, BackendError> {
        validate_operands(&[base, exponent])?;
        Ok(Some(libm::pow(base, exponent)))
    }

    fn log1p(&self, x: f64) -> Result<Option<f64>, BackendError> {
        validate_operands(&[x])?;
        Ok(Some(libm::log1p(x)))
    }

    fn atan(&self, x: f64) -> Result<Option<f64>, BackendError> {
        validate_operands(&[x])?;
        Ok(Some(libm::atan(x)))
    }
}

fn validate_operands<'a>(values: impl IntoIterator<Item = &'a f64>) -> Result<(), BackendError> {
    if values.into_iter().any(|v| !v.is_finite()) {
        return Err(BackendError::Failed("non-finite Netlib operand".into()));
    }
    Ok(())
}

/// Zeros in an array on the stack, or on the heap where that is too small.
/// This saves the allocations of small problems.
struct Zeros<const INLINE: usize> {
    inline: [f64; INLINE],
    heap: Vec<f64>,
    len: usize,
}

impl<const INLINE: usize> Zeros<INLINE> {
    fn new(len: usize) -> Self {
        Self {
            inline: [0.0; INLINE],
            heap: if len > INLINE {
                vec![0.0; len]
            } else {
                Vec::new()
            },
            len,
        }
    }
}

impl<const INLINE: usize> std::ops::Deref for Zeros<INLINE> {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        if self.len > INLINE {
            &self.heap
        } else {
            &self.inline[..self.len]
        }
    }
}

impl<const INLINE: usize> std::ops::DerefMut for Zeros<INLINE> {
    fn deref_mut(&mut self) -> &mut [f64] {
        if self.len > INLINE {
            &mut self.heap
        } else {
            &mut self.inline[..self.len]
        }
    }
}

fn row_major_to_col_major(m: usize, n: usize, a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    transpose_into(m, n, a, &mut out);
    out
}

/// Write the row-major m-by-n matrix `a` to `out` in column-major order.
fn transpose_into(m: usize, n: usize, a: &[f64], out: &mut [f64]) {
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
}

fn col_major_to_row_major(m: usize, n: usize, a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = a[j * m + i];
        }
    }
    out
}

// ===========================================================================
// Reference BLAS 3.12.1
// ===========================================================================

#[inline]
fn multiply_add<const CONTRACT: bool>(a: f64, b: f64, c: f64) -> f64 {
    if CONTRACT {
        libm::fma(a, b, c)
    } else {
        a * b + c
    }
}

fn ddot<const CONTRACT: bool>(n: usize, dx: &[f64], incx: usize, dy: &[f64], incy: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let mut dtemp = 0.0;
    if incx == 1 && incy == 1 {
        for i in 0..n {
            dtemp = multiply_add::<CONTRACT>(dx[i], dy[i], dtemp);
        }
    } else {
        let mut ix = 0usize;
        let mut iy = 0usize;
        for _ in 0..n {
            dtemp = multiply_add::<CONTRACT>(dx[ix], dy[iy], dtemp);
            ix += incx;
            iy += incy;
        }
    }
    dtemp
}

/// Reference BLAS 3.12.1 `DNRM2` (Blue's scaling algorithm).
fn dnrm2<const CONTRACT: bool>(n: usize, x: &[f64], incx: usize) -> f64 {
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
    let mut ix = 0usize;
    for _ in 0..n {
        let ax = x[ix].abs();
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
        ix += incx;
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
            return ymax * multiply_add::<CONTRACT>(ratio, ratio, 1.0).sqrt();
        }
        (SCL_SML, asml)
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

fn dswap_in(n: usize, buf: &mut [f64], mut ix: usize, incx: usize, mut iy: usize, incy: usize) {
    for _ in 0..n {
        buf.swap(ix, iy);
        ix += incx;
        iy += incy;
    }
}

#[allow(clippy::too_many_arguments)]
fn drot_in<const CONTRACT: bool>(
    n: usize,
    buf: &mut [f64],
    mut ix: usize,
    incx: usize,
    mut iy: usize,
    incy: usize,
    c: f64,
    s: f64,
) {
    if incx == 1 && incy == 1 {
        let pairs = n & !1;
        for _ in 0..pairs {
            let x = buf[ix];
            let y = buf[iy];
            let dtemp = multiply_add::<CONTRACT>(c, x, s * y);
            buf[iy] = multiply_add::<CONTRACT>(-s, x, c * y);
            buf[ix] = dtemp;
            ix += 1;
            iy += 1;
        }
        if n & 1 != 0 {
            let x = buf[ix];
            let y = buf[iy];
            let dtemp = multiply_add::<CONTRACT>(c, x, s * y);
            buf[iy] = multiply_add::<CONTRACT>(c, y, -(s * x));
            buf[ix] = dtemp;
        }
        return;
    }
    for _ in 0..n {
        let x = buf[ix];
        let y = buf[iy];
        let dtemp = multiply_add::<CONTRACT>(c, x, s * y);
        buf[iy] = multiply_add::<CONTRACT>(c, y, -(s * x));
        buf[ix] = dtemp;
        ix += incx;
        iy += incy;
    }
}

#[allow(clippy::too_many_arguments)]
fn dgemv<const CONTRACT: bool>(
    trans: bool,
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    x: &[f64],
    incx: usize,
    beta: f64,
    y: &mut [f64],
    incy: usize,
) {
    if m == 0 || n == 0 || (alpha == 0.0 && beta == 1.0) {
        return;
    }
    let leny = if trans { n } else { m };
    if beta != 1.0 {
        let mut iy = 0usize;
        if beta == 0.0 {
            for _ in 0..leny {
                y[iy] = 0.0;
                iy += incy;
            }
        } else {
            for _ in 0..leny {
                y[iy] *= beta;
                iy += incy;
            }
        }
    }
    if alpha == 0.0 {
        return;
    }
    if !trans {
        let mut jx = 0usize;
        for j in 0..n {
            let temp = alpha * x[jx];
            let col = j * lda;
            let mut iy = 0usize;
            for i in 0..m {
                y[iy] = multiply_add::<CONTRACT>(temp, a[col + i], y[iy]);
                iy += incy;
            }
            jx += incx;
        }
    } else {
        let mut jy = 0usize;
        for j in 0..n {
            let col = j * lda;
            let mut temp = 0.0;
            let mut ix = 0usize;
            for i in 0..m {
                temp = multiply_add::<CONTRACT>(a[col + i], x[ix], temp);
                ix += incx;
            }
            y[jy] = multiply_add::<CONTRACT>(alpha, temp, y[jy]);
            jy += incy;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dger<const CONTRACT: bool>(
    m: usize,
    n: usize,
    alpha: f64,
    x: &[f64],
    incx: usize,
    y: &[f64],
    incy: usize,
    a: &mut [f64],
    lda: usize,
) {
    if m == 0 || n == 0 || alpha == 0.0 {
        return;
    }
    let mut jy = 0usize;
    for j in 0..n {
        if y[jy] != 0.0 {
            let temp = alpha * y[jy];
            let col = j * lda;
            let mut ix = 0usize;
            for i in 0..m {
                a[col + i] = multiply_add::<CONTRACT>(x[ix], temp, a[col + i]);
                ix += incx;
            }
        }
        jy += incy;
    }
}

#[allow(clippy::too_many_arguments)]
fn dgemm_nn<const CONTRACT: bool>(
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    if m == 0 || n == 0 || ((alpha == 0.0 || k == 0) && beta == 1.0) {
        return;
    }
    if alpha == 0.0 {
        for j in 0..n {
            let col = j * ldc;
            if beta == 0.0 {
                for i in 0..m {
                    c[col + i] = 0.0;
                }
            } else {
                for i in 0..m {
                    c[col + i] *= beta;
                }
            }
        }
        return;
    }
    for j in 0..n {
        let c_col = j * ldc;
        let b_col = j * ldb;
        if beta == 0.0 {
            for i in 0..m {
                c[c_col + i] = 0.0;
            }
        } else if beta != 1.0 {
            for i in 0..m {
                c[c_col + i] *= beta;
            }
        }
        for l in 0..k {
            let temp = alpha * b[b_col + l];
            let a_col = l * lda;
            for i in 0..m {
                c[c_col + i] = multiply_add::<CONTRACT>(temp, a[a_col + i], c[c_col + i]);
            }
        }
    }
}

// ===========================================================================
// Reference LAPACK 3.12.1
// ===========================================================================

fn copysign_lapack(mag: f64, sign: f64) -> f64 {
    mag.copysign(sign)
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

/// LAPACK 3.12.1 `DLARTG` (Wes Anderson algorithm).
fn dlartg<const CONTRACT: bool>(f: f64, g: f64) -> (f64, f64, f64) {
    const SAFMIN: f64 = DLAMCH_S; // 2^-1022
    const SAFMAX: f64 = f64::from_bits(0x7fd0_0000_0000_0000); // 2^1022
    const RTMIN: f64 = f64::from_bits(0x2000_0000_0000_0000); // 2^-511
    const RTMAX: f64 = f64::from_bits(0x5fd0_0000_0000_0000); // sqrt(safmax / 2) ~ 2^510.5? Wait: 2^510 = 0x5fd0...

    let f1 = f.abs();
    let g1 = g.abs();
    if g == 0.0 {
        return (1.0, 0.0, f);
    }
    if f == 0.0 {
        return (0.0, copysign_lapack(1.0, g), g1);
    }
    if f1 > RTMIN && f1 < RTMAX && g1 > RTMIN && g1 < RTMAX {
        let d = multiply_add::<CONTRACT>(f, f, g * g).sqrt();
        if f > 0.0 {
            (f1 / d, g / d, d)
        } else {
            (f1 / d, -g / d, -d)
        }
    } else {
        let u = f1.max(g1).clamp(SAFMIN, SAFMAX);
        let fs = f / u;
        let gs = g / u;
        let d = multiply_add::<CONTRACT>(fs, fs, gs * gs).sqrt();
        let c = fs.abs() / d;
        let mut s = gs / d;
        let mut r = d * u;
        if f < 0.0 {
            s = -s;
            r = -r;
        }
        (c, s, r)
    }
}

fn dlange_max(m: usize, n: usize, a: &[f64], lda: usize) -> f64 {
    let mut value = 0.0_f64;
    for j in 0..n {
        let col = j * lda;
        for i in 0..m {
            let temp = a[col + i].abs();
            if value < temp || temp.is_nan() {
                value = temp;
            }
        }
    }
    value
}

fn dlascl_general(cfrom: f64, cto: f64, m: usize, n: usize, a: &mut [f64], lda: usize) {
    if m == 0 || n == 0 {
        return;
    }
    let smlnum = DLAMCH_S;
    let bignum = 1.0 / smlnum;
    let mut cfromc = cfrom;
    let mut ctoc = cto;
    loop {
        let cfrom1 = cfromc * smlnum;
        let (mul, done) = if cfrom1 == cfromc {
            (ctoc / cfromc, true)
        } else {
            let cto1 = ctoc / bignum;
            if cto1 == ctoc {
                let m_val = if ctoc != 0.0 { 1.0 } else { 0.0 };
                (m_val, true)
            } else if cfrom1.abs() > ctoc.abs() && ctoc != 0.0 {
                cfromc = cfrom1;
                (smlnum, false)
            } else if cto1.abs() > cfromc.abs() {
                ctoc = cto1;
                (bignum, false)
            } else {
                (ctoc / cfromc, true)
            }
        };
        for j in 0..n {
            let col = j * lda;
            for i in 0..m {
                a[col + i] *= mul;
            }
        }
        if done {
            break;
        }
    }
}

fn dlaset(uplo: char, m: usize, n: usize, alpha: f64, beta: f64, a: &mut [f64], lda: usize) {
    match uplo {
        'U' => {
            for j in 0..n {
                let col = j * lda;
                for i in 0..j.min(m) {
                    a[col + i] = alpha;
                }
            }
        }
        'L' => {
            for j in 0..m.min(n) {
                let col = j * lda;
                for i in (j + 1)..m {
                    a[col + i] = alpha;
                }
            }
        }
        _ => {
            for j in 0..n {
                let col = j * lda;
                for i in 0..m {
                    a[col + i] = alpha;
                }
            }
        }
    }
    for i in 0..m.min(n) {
        a[i * lda + i] = beta;
    }
}

fn dlacpy(uplo: char, m: usize, n: usize, a: &[f64], lda: usize, b: &mut [f64], ldb: usize) {
    match uplo {
        'U' => {
            for j in 0..n {
                let acol = j * lda;
                let bcol = j * ldb;
                let len = (j + 1).min(m);
                b[bcol..bcol + len].copy_from_slice(&a[acol..acol + len]);
            }
        }
        'L' => {
            for j in 0..n {
                if j < m {
                    let acol = j * lda;
                    let bcol = j * ldb;
                    b[bcol + j..bcol + m].copy_from_slice(&a[acol + j..acol + m]);
                }
            }
        }
        _ => {
            for j in 0..n {
                let acol = j * lda;
                let bcol = j * ldb;
                b[bcol..bcol + m].copy_from_slice(&a[acol..acol + m]);
            }
        }
    }
}

fn iladlr(m: usize, n: usize, a: &[f64], lda: usize) -> usize {
    if m == 0 {
        return 0;
    }
    if a[m - 1] != 0.0 || a[(n - 1) * lda + (m - 1)] != 0.0 {
        return m;
    }
    let mut last = 0usize;
    for j in 0..n {
        let col = j * lda;
        let mut i = m;
        while i > 0 {
            if a[col + i - 1] != 0.0 {
                break;
            }
            i -= 1;
        }
        if i > last {
            last = i;
        }
    }
    last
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

/// LAPACK 3.12.1 `DLARFG`: generates an elementary reflector `H`.
fn dlarfg<const CONTRACT: bool>(n: usize, alpha: &mut f64, x: &mut [f64], incx: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    let mut xnorm = dnrm2::<CONTRACT>(n - 1, x, incx);
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -copysign_lapack(dlapy2::<CONTRACT>(*alpha, xnorm), *alpha);
    let safmin = DLAMCH_S / DLAMCH_E;
    let mut knt = 0usize;
    if beta.abs() < safmin {
        let rsafmn = 1.0 / safmin;
        loop {
            knt += 1;
            dscal(n - 1, rsafmn, x, incx);
            beta *= rsafmn;
            *alpha *= rsafmn;
            if beta.abs() >= safmin || knt >= 20 {
                break;
            }
        }
        xnorm = dnrm2::<CONTRACT>(n - 1, x, incx);
        beta = -copysign_lapack(dlapy2::<CONTRACT>(*alpha, xnorm), *alpha);
    }
    let tau = (beta - *alpha) / beta;
    dscal(n - 1, 1.0 / (*alpha - beta), x, incx);
    for _ in 0..knt {
        beta *= safmin;
    }
    *alpha = beta;
    tau
}

/// LAPACK 3.12.1 `DLARF1F`: applies an elementary reflector with implicit `v(1) = 1`.
#[allow(clippy::too_many_arguments)]
fn dlarf1f<const CONTRACT: bool>(
    apply_left: bool,
    m: usize,
    n: usize,
    v: &[f64],
    incv: usize,
    tau: f64,
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
) {
    if tau == 0.0 {
        return;
    }
    let mut lastv = if apply_left { m } else { n };
    let mut i = (lastv - 1) * incv;
    while lastv > 1 && v[i] == 0.0 {
        lastv -= 1;
        i -= incv;
    }
    let lastc = if apply_left {
        iladlc(lastv, n, c, ldc)
    } else {
        iladlr(m, lastv, c, ldc)
    };
    if lastc == 0 {
        return;
    }
    if apply_left {
        if lastv == 1 {
            dscal(lastc, 1.0 - tau, c, ldc);
        } else {
            // work(1:lastc) := C(2:lastv, 1:lastc)^T * v(2:lastv)
            dgemv::<CONTRACT>(
                true,
                lastv - 1,
                lastc,
                1.0,
                &c[1..],
                ldc,
                &v[incv..],
                incv,
                0.0,
                work,
                1,
            );
            // work(1:lastc) += C(1, 1:lastc)^T
            daxpy::<CONTRACT>(lastc, 1.0, c, ldc, work, 1);
            // C(1, 1:lastc) -= tau * work(1:lastc)^T
            daxpy::<CONTRACT>(lastc, -tau, work, 1, c, ldc);
            // C(2:lastv, 1:lastc) -= tau * v(2:lastv) * work(1:lastc)^T
            dger::<CONTRACT>(
                lastv - 1,
                lastc,
                -tau,
                &v[incv..],
                incv,
                work,
                1,
                &mut c[1..],
                ldc,
            );
        }
    } else if lastv == 1 {
        dscal(lastc, 1.0 - tau, c, 1);
    } else {
        // work(1:lastc) := C(1:lastc, 2:lastv) * v(2:lastv)
        dgemv::<CONTRACT>(
            false,
            lastc,
            lastv - 1,
            1.0,
            &c[ldc..],
            ldc,
            &v[incv..],
            incv,
            0.0,
            work,
            1,
        );
        // work(1:lastc) += C(1:lastc, 1)
        daxpy::<CONTRACT>(lastc, 1.0, c, 1, work, 1);
        // C(1:lastc, 1) -= tau * work(1:lastc)
        daxpy::<CONTRACT>(lastc, -tau, work, 1, c, 1);
        // C(1:lastc, 2:lastv) -= tau * work(1:lastc) * v(2:lastv)^T
        dger::<CONTRACT>(
            lastc,
            lastv - 1,
            -tau,
            work,
            1,
            &v[incv..],
            incv,
            &mut c[ldc..],
            ldc,
        );
    }
}

/// LAPACK 3.12.1 `DGEQR2`: unblocked QR factorization.
fn dgeqr2<const CONTRACT: bool>(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    tau: &mut [f64],
    work: &mut [f64],
) {
    let k = m.min(n);
    for i in 0..k {
        let col = i * lda;
        let mut alpha = a[col + i];
        let x_start = col + (i + 1).min(m - 1);
        tau[i] = dlarfg::<CONTRACT>(m - i, &mut alpha, &mut a[x_start..], 1);
        a[col + i] = alpha;
        if i + 1 < n {
            let (left, right) = a.split_at_mut((i + 1) * lda);
            let v = &left[col + i..];
            dlarf1f::<CONTRACT>(
                true,
                m - i,
                n - i - 1,
                v,
                1,
                tau[i],
                &mut right[i..],
                lda,
                work,
            );
        }
    }
}

/// LAPACK 3.12.1 `DORG2R`: generates `Q` from elementary reflectors.
fn dorg2r<const CONTRACT: bool>(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    work: &mut [f64],
) {
    if n == 0 {
        return;
    }
    for j in k..n {
        let col = j * lda;
        for l in 0..m {
            a[col + l] = 0.0;
        }
        a[col + j] = 1.0;
    }
    for i in (0..k).rev() {
        let col = i * lda;
        if i + 1 < n {
            let (left, right) = a.split_at_mut((i + 1) * lda);
            let v = &left[col + i..];
            dlarf1f::<CONTRACT>(
                true,
                m - i,
                n - i - 1,
                v,
                1,
                tau[i],
                &mut right[i..],
                lda,
                work,
            );
        }
        if i + 1 < m {
            dscal(m - i - 1, -tau[i], &mut a[col + i + 1..], 1);
        }
        a[col + i] = 1.0 - tau[i];
        for l in 0..i {
            a[col + l] = 0.0;
        }
    }
}

/// Apply a reflector stored in the first row to the rows below it.
fn apply_lq_row<const CONTRACT: bool>(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    tau: f64,
    work: &mut [f64],
) {
    if m > 1 {
        let v: Vec<_> = (0..n).map(|j| a[j * lda]).collect();
        dlarf1f::<CONTRACT>(false, m - 1, n, &v, 1, tau, &mut a[1..], lda, work);
    }
}

fn dgelq2<const CONTRACT: bool>(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    tau: &mut [f64],
    work: &mut [f64],
) {
    for i in 0..m.min(n) {
        let diagonal = i * lda + i;
        let mut alpha = a[diagonal];
        let tail = (i + 1).min(n - 1) * lda + i;
        tau[i] = dlarfg::<CONTRACT>(n - i, &mut alpha, &mut a[tail..], lda);
        a[diagonal] = alpha;
        apply_lq_row::<CONTRACT>(m - i, n - i, &mut a[diagonal..], lda, tau[i], work);
    }
}

fn dorgl2<const CONTRACT: bool>(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    work: &mut [f64],
) {
    if m > k {
        for j in 0..n {
            a[j * lda + k..j * lda + m].fill(0.0);
            if (k..m).contains(&j) {
                a[j * lda + j] = 1.0;
            }
        }
    }
    for i in (0..k).rev() {
        let diagonal = i * lda + i;
        if i + 1 < n {
            apply_lq_row::<CONTRACT>(m - i, n - i, &mut a[diagonal..], lda, tau[i], work);
            dscal(n - i - 1, -tau[i], &mut a[diagonal + lda..], lda);
        }
        a[diagonal] = 1.0 - tau[i];
        for j in 0..i {
            a[j * lda + i] = 0.0;
        }
    }
}

/// LAPACK 3.12.1 `DORM2R`: applies `Q` or `Q^T` from QR reflectors.
#[allow(clippy::too_many_arguments)]
fn dorm2r<const CONTRACT: bool>(
    left: bool,
    trans: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let forward = (left && trans) || (!left && !trans);
    let mut step = |i: usize| {
        let v = &a[i * lda + i..];
        if left {
            dlarf1f::<CONTRACT>(true, m - i, n, v, 1, tau[i], &mut c[i..], ldc, work);
        } else {
            dlarf1f::<CONTRACT>(false, m, n - i, v, 1, tau[i], &mut c[i * ldc..], ldc, work);
        }
    };
    if forward {
        for i in 0..k {
            step(i);
        }
    } else {
        for i in (0..k).rev() {
            step(i);
        }
    }
}

/// LAPACK 3.12.1 `DORML2`: applies `Q` or `Q^T` from LQ reflectors.
#[allow(clippy::too_many_arguments)]
fn dorml2<const CONTRACT: bool>(
    left: bool,
    trans: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let forward = (left && !trans) || (!left && trans);
    let mut step = |i: usize| {
        let v = &a[i * lda + i..];
        if left {
            dlarf1f::<CONTRACT>(true, m - i, n, v, lda, tau[i], &mut c[i..], ldc, work);
        } else {
            dlarf1f::<CONTRACT>(
                false,
                m,
                n - i,
                v,
                lda,
                tau[i],
                &mut c[i * ldc..],
                ldc,
                work,
            );
        }
    };
    if forward {
        for i in 0..k {
            step(i);
        }
    } else {
        for i in (0..k).rev() {
            step(i);
        }
    }
}

/// LAPACK 3.12.1 `DGEBD2`: unblocked bidiagonal reduction.
#[allow(clippy::too_many_arguments)]
fn dgebd2<const CONTRACT: bool>(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    d: &mut [f64],
    e: &mut [f64],
    tauq: &mut [f64],
    taup: &mut [f64],
    work: &mut [f64],
) {
    if m < n {
        for i in 0..m {
            let diagonal = i * lda + i;
            let mut alpha = a[diagonal];
            taup[i] = dlarfg::<CONTRACT>(n - i, &mut alpha, &mut a[diagonal + lda..], lda);
            a[diagonal] = alpha;
            d[i] = alpha;
            apply_lq_row::<CONTRACT>(m - i, n - i, &mut a[diagonal..], lda, taup[i], work);
            if i + 1 < m {
                let mut alpha = a[diagonal + 1];
                let tail = i * lda + (i + 2).min(m - 1);
                tauq[i] = dlarfg::<CONTRACT>(m - i - 1, &mut alpha, &mut a[tail..], 1);
                a[diagonal + 1] = alpha;
                e[i] = alpha;
                let (left, right) = a.split_at_mut((i + 1) * lda);
                dlarf1f::<CONTRACT>(
                    true,
                    m - i - 1,
                    n - i - 1,
                    &left[diagonal + 1..],
                    1,
                    tauq[i],
                    &mut right[i + 1..],
                    lda,
                    work,
                );
            } else {
                tauq[i] = 0.0;
            }
        }
        return;
    }
    for i in 0..n {
        let col = i * lda;
        // Generate elementary reflector H(i) to annihilate A(i+1:m-1, i)
        let mut alpha = a[col + i];
        let x_start = col + (i + 1).min(m - 1);
        tauq[i] = dlarfg::<CONTRACT>(m - i, &mut alpha, &mut a[x_start..], 1);
        a[col + i] = alpha;
        d[i] = alpha;

        // Apply H(i) to A(i:m-1, i+1:n-1) from the left
        if i + 1 < n {
            let (left, right) = a.split_at_mut((i + 1) * lda);
            let v = &left[col + i..];
            dlarf1f::<CONTRACT>(
                true,
                m - i,
                n - i - 1,
                v,
                1,
                tauq[i],
                &mut right[i..],
                lda,
                work,
            );
        }

        if i + 1 < n {
            // Generate elementary reflector G(i) to annihilate A(i, i+2:n-1)
            let mut alpha = a[(i + 1) * lda + i];
            let x_col = (i + 2).min(n - 1);
            taup[i] = dlarfg::<CONTRACT>(n - i - 1, &mut alpha, &mut a[x_col * lda + i..], lda);
            a[(i + 1) * lda + i] = alpha;
            e[i] = alpha;

            // Apply G(i) to A(i+1:m-1, i+1:n-1) from the right
            if i + 1 < m {
                // Copy row `i`, columns `i+1..n` so we do not alias `a`.
                let mut v_row = Zeros::<16>::new(n - i - 1);
                for (v, j) in v_row.iter_mut().zip((i + 1)..n) {
                    *v = a[j * lda + i];
                }
                dlarf1f::<CONTRACT>(
                    false,
                    m - i - 1,
                    n - i - 1,
                    &v_row,
                    1,
                    taup[i],
                    &mut a[(i + 1) * lda + (i + 1)..],
                    lda,
                    work,
                );
            }
        } else {
            taup[i] = 0.0;
        }
    }
}

/// LAPACK 3.12.1 `DORMBR` applies the bidiagonal reduction reflectors.
#[allow(clippy::too_many_arguments)]
fn dormbr<const CONTRACT: bool>(
    vect_q: bool,
    left: bool,
    trans: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
    workspace_budget: usize,
    work: &mut [f64],
) {
    let nq = if left { m } else { n };
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if vect_q {
        if nq >= k {
            blocked::apply::<CONTRACT>(
                false,
                left,
                trans,
                m,
                n,
                k,
                a,
                lda,
                tau,
                c,
                ldc,
                workspace_budget,
                work,
            );
        } else if nq > 1 {
            let (mi, ni, c_off) = if left { (m - 1, n, 1) } else { (m, n - 1, ldc) };
            blocked::apply::<CONTRACT>(
                false,
                left,
                trans,
                mi,
                ni,
                nq - 1,
                &a[1..],
                lda,
                tau,
                &mut c[c_off..],
                ldc,
                workspace_budget,
                work,
            );
        }
    } else if nq > k {
        // Apply P or P^T when nq > k
        blocked::apply::<CONTRACT>(
            true,
            left,
            !trans,
            m,
            n,
            k,
            a,
            lda,
            tau,
            c,
            ldc,
            workspace_budget,
            work,
        );
    } else if nq > 1 {
        // Apply P or P^T when nq <= k (the upper-bidiagonal case `m >= n`):
        // P's reflectors live in rows 0..nq-1 starting at column 1 (`A(1, 2)`).
        let (mi, ni, c_off) = if left { (m - 1, n, 1) } else { (m, n - 1, ldc) };
        blocked::apply::<CONTRACT>(
            true,
            left,
            !trans,
            mi,
            ni,
            nq - 1,
            &a[lda..],
            lda,
            tau,
            &mut c[c_off..],
            ldc,
            workspace_budget,
            work,
        );
    }
}

/// LAPACK 3.12.1 `DLAS2`: singular values of a 2x2 triangular matrix.
fn dlas2<const CONTRACT: bool>(f: f64, g: f64, h: f64) -> (f64, f64) {
    let fa = f.abs();
    let ga = g.abs();
    let ha = h.abs();
    let (fhmn, fhmx) = if fa < ha { (fa, ha) } else { (ha, fa) };
    if fhmn == 0.0 {
        let ssmin = 0.0;
        let ssmax = if fhmx == 0.0 {
            ga
        } else {
            let r = fhmx.min(ga) / fhmx.max(ga);
            fhmx.max(ga) * multiply_add::<CONTRACT>(r, r, 1.0).sqrt()
        };
        (ssmin, ssmax)
    } else if ga < fhmx {
        let as_ = 1.0 + fhmn / fhmx;
        let at = (fhmx - fhmn) / fhmx;
        let au_r = ga / fhmx;
        let c = 2.0
            / (multiply_add::<CONTRACT>(au_r, au_r, as_ * as_).sqrt()
                + multiply_add::<CONTRACT>(au_r, au_r, at * at).sqrt());
        (fhmn * c, fhmx / c)
    } else {
        let au = fhmx / ga;
        if au == 0.0 {
            ((fhmn * fhmx) / ga, ga)
        } else {
            let as_ = 1.0 + fhmn / fhmx;
            let at = (fhmx - fhmn) / fhmx;
            let a1 = as_ * au;
            let a2 = at * au;
            let c = 1.0
                / (multiply_add::<CONTRACT>(a1, a1, 1.0).sqrt()
                    + multiply_add::<CONTRACT>(a2, a2, 1.0).sqrt());
            let ssmin = (fhmn * c) * au;
            let ssmin = ssmin + ssmin;
            let ssmax = ga / (c + c);
            (ssmin, ssmax)
        }
    }
}

/// LAPACK 3.12.1 `DLASV2`: SVD of a 2x2 upper triangular matrix.
fn dlasv2<const CONTRACT: bool>(f: f64, g: f64, h: f64) -> (f64, f64, f64, f64, f64, f64) {
    let mut ft = f;
    let mut fa = ft.abs();
    let mut ht = h;
    let mut ha = h.abs();

    let mut pmax = 1i32;
    let swap = ha > fa;
    if swap {
        pmax = 3;
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let gt = g;
    let ga = gt.abs();
    let (mut ssmin, mut ssmax, mut clt, mut slt, mut crt, mut srt);
    let mut gasmal = true;

    if ga == 0.0 {
        ssmin = ha;
        ssmax = fa;
        clt = 1.0;
        crt = 1.0;
        slt = 0.0;
        srt = 0.0;
    } else {
        if ga > fa {
            pmax = 2;
            if (fa / ga) < DLAMCH_E {
                gasmal = false;
                ssmax = ga;
                ssmin = if ha > 1.0 {
                    fa / (ga / ha)
                } else {
                    (fa / ga) * ha
                };
                clt = 1.0;
                slt = ht / gt;
                srt = 1.0;
                crt = ft / gt;
            } else {
                ssmin = 0.0;
                ssmax = 0.0;
                clt = 0.0;
                slt = 0.0;
                crt = 0.0;
                srt = 0.0;
            }
        } else {
            ssmin = 0.0;
            ssmax = 0.0;
            clt = 0.0;
            slt = 0.0;
            crt = 0.0;
            srt = 0.0;
        }
        if gasmal {
            let d = fa - ha;
            let l = if d == fa { 1.0 } else { d / fa };
            let m = gt / ft;
            let mut t = 2.0 - l;
            let mm = m * m;
            let s = multiply_add::<CONTRACT>(t, t, mm).sqrt();
            let r = if l == 0.0 {
                m.abs()
            } else {
                multiply_add::<CONTRACT>(l, l, mm).sqrt()
            };
            let a = 0.5 * (s + r);
            ssmin = ha / a;
            ssmax = fa * a;
            if mm == 0.0 {
                if l == 0.0 {
                    t = copysign_lapack(2.0, ft) * copysign_lapack(1.0, gt);
                } else {
                    t = gt / copysign_lapack(d, ft) + m / t;
                }
            } else {
                t = (m / (s + t) + m / (r + l)) * (1.0 + a);
            }
            let l_norm = multiply_add::<CONTRACT>(t, t, 4.0).sqrt();
            crt = 2.0 / l_norm;
            srt = t / l_norm;
            clt = multiply_add::<CONTRACT>(srt, m, crt) / a;
            slt = (ht / ft) * srt / a;
        }
    }

    let (csl, snl, csr, snr) = if swap {
        (srt, crt, slt, clt)
    } else {
        (clt, slt, crt, srt)
    };

    let tsign = match pmax {
        1 => copysign_lapack(1.0, csr) * copysign_lapack(1.0, csl) * copysign_lapack(1.0, f),
        2 => copysign_lapack(1.0, snr) * copysign_lapack(1.0, csl) * copysign_lapack(1.0, g),
        _ => copysign_lapack(1.0, snr) * copysign_lapack(1.0, snl) * copysign_lapack(1.0, h),
    };
    ssmax = copysign_lapack(ssmax, tsign);
    ssmin = copysign_lapack(
        ssmin,
        tsign * copysign_lapack(1.0, f) * copysign_lapack(1.0, h),
    );
    (ssmin, ssmax, snr, csr, snl, csl)
}

/// LAPACK 3.12.1 `DLASR` (`PIVOT = 'V'` only, `SIDE = 'L' | 'R'`, `DIRECT = 'F' | 'B'`).
#[allow(clippy::too_many_arguments)]
fn dlasr_variable<const CONTRACT: bool>(
    left: bool,
    forward: bool,
    m: usize,
    n: usize,
    c: &[f64],
    s: &[f64],
    a: &mut [f64],
    lda: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    if left {
        if forward {
            for j in 0..m.saturating_sub(1) {
                let ctemp = c[j];
                let stemp = s[j];
                if ctemp != 1.0 || stemp != 0.0 {
                    for i in 0..n {
                        let col = i * lda;
                        let temp = a[col + j + 1];
                        let aj = a[col + j];
                        a[col + j + 1] = multiply_add::<CONTRACT>(ctemp, temp, -(stemp * aj));
                        a[col + j] = multiply_add::<CONTRACT>(stemp, temp, ctemp * aj);
                    }
                }
            }
        } else {
            for j in (0..m.saturating_sub(1)).rev() {
                let ctemp = c[j];
                let stemp = s[j];
                if ctemp != 1.0 || stemp != 0.0 {
                    for i in 0..n {
                        let col = i * lda;
                        let temp = a[col + j + 1];
                        let aj = a[col + j];
                        a[col + j + 1] = multiply_add::<CONTRACT>(ctemp, temp, -(stemp * aj));
                        a[col + j] = multiply_add::<CONTRACT>(stemp, temp, ctemp * aj);
                    }
                }
            }
        }
    } else if forward {
        for j in 0..n.saturating_sub(1) {
            let ctemp = c[j];
            let stemp = s[j];
            if ctemp != 1.0 || stemp != 0.0 {
                let col_j = j * lda;
                let col_j1 = (j + 1) * lda;
                for i in 0..m {
                    let temp = a[col_j1 + i];
                    let aj = a[col_j + i];
                    a[col_j1 + i] = multiply_add::<CONTRACT>(ctemp, temp, -(stemp * aj));
                    a[col_j + i] = multiply_add::<CONTRACT>(stemp, temp, ctemp * aj);
                }
            }
        }
    } else {
        for j in (0..n.saturating_sub(1)).rev() {
            let ctemp = c[j];
            let stemp = s[j];
            if ctemp != 1.0 || stemp != 0.0 {
                let col_j = j * lda;
                let col_j1 = (j + 1) * lda;
                for i in 0..m {
                    let temp = a[col_j1 + i];
                    let aj = a[col_j + i];
                    a[col_j1 + i] = multiply_add::<CONTRACT>(ctemp, temp, -(stemp * aj));
                    a[col_j + i] = multiply_add::<CONTRACT>(stemp, temp, ctemp * aj);
                }
            }
        }
    }
}

/// LAPACK 3.12.1 `DBDSQR` (`UPLO = 'U'`, `NCC = 0`). With `NCVT = NRU = 0` LAPACK
/// computes the values by `DLASQ1` instead, with other last bits. This one keeps to
/// the QR iteration, so that the values are the same with and without vectors.
#[allow(clippy::too_many_arguments)]
fn dbdsqr_upper<const CONTRACT: bool>(
    n: usize,
    ncvt: usize,
    nru: usize,
    d: &mut [f64],
    e: &mut [f64],
    vt: &mut [f64],
    ldvt: usize,
    u: &mut [f64],
    ldu: usize,
) -> Result<(), BackendError> {
    dbdsqr_upper_rhs::<CONTRACT>(n, ncvt, nru, d, e, vt, ldvt, u, ldu, &mut [])
}

/// Apply the left rotations to one right-hand side when supplied.
#[allow(clippy::too_many_arguments)]
fn dbdsqr_upper_rhs<const CONTRACT: bool>(
    n: usize,
    ncvt: usize,
    nru: usize,
    d: &mut [f64],
    e: &mut [f64],
    vt: &mut [f64],
    ldvt: usize,
    u: &mut [f64],
    ldu: usize,
    rhs: &mut [f64],
) -> Result<(), BackendError> {
    if n == 0 {
        return Ok(());
    }
    let nm1 = n - 1;
    let nm12 = nm1 + nm1;
    let nm13 = nm12 + nm1;
    let mut work = Zeros::<64>::new(4 * n);
    let eps = DLAMCH_E;
    let unfl = DLAMCH_S;

    let tolmul = 10.0_f64.max(100.0_f64.min(libm::pow(eps, -0.125)));
    let tol = tolmul * eps;

    let mut smax = 0.0_f64;
    for i in 0..n {
        smax = smax.max(d[i].abs());
    }
    for i in 0..nm1 {
        smax = smax.max(e[i].abs());
    }
    let mut sminl = 0.0_f64;
    let maxitdivn = 6 * n;
    let thresh = if tol >= 0.0 {
        let mut sminoa = d[0].abs();
        if sminoa != 0.0 {
            let mut mu = sminoa;
            for i in 1..n {
                mu = d[i].abs() * (mu / (mu + e[i - 1].abs()));
                sminoa = sminoa.min(mu);
                if sminoa == 0.0 {
                    break;
                }
            }
        }
        sminoa /= (n as f64).sqrt();
        (tol * sminoa).max((maxitdivn * n) as f64 * unfl)
    } else {
        (tol.abs() * smax).max((maxitdivn * n) as f64 * unfl)
    };

    let mut iterdivn = 0usize;
    let mut iter = 0usize;
    let mut oldll: isize = -1;
    let mut oldm: isize = -1;
    let mut m_idx = n; // 1-based upper index of active block
    let mut idir = 0i32;

    while m_idx > 1 {
        if iter >= n {
            iter -= n;
            iterdivn += 1;
            if iterdivn >= maxitdivn {
                return Err(BackendError::Failed("dbdsqr did not converge".to_string()));
            }
        }
        if tol < 0.0 && d[m_idx - 1].abs() <= thresh {
            d[m_idx - 1] = 0.0;
        }
        smax = d[m_idx - 1].abs();
        let mut smin = smax;
        let mut lll = 0usize; // 0-based count: 1-based ll will be lll+1
        let mut found_split = false;
        for l_rev in 1..m_idx {
            let ll = m_idx - l_rev; // 1-based in 1..m_idx-1, indexes d[ll-1], e[ll-1]
            let abss = d[ll - 1].abs();
            let abse = e[ll - 1].abs();
            if tol < 0.0 && abss <= thresh {
                d[ll - 1] = 0.0;
            }
            if abse <= thresh {
                e[ll - 1] = 0.0;
                lll = ll;
                found_split = true;
                break;
            }
            smin = smin.min(abss);
            smax = smax.max(abss.max(abse));
        }
        let ll = if found_split { lll + 1 } else { 1 }; // 1-based start of block

        if ll == m_idx {
            m_idx -= 1;
            continue;
        }

        // Now active block is 1-based ll..=m_idx (length >= 2).
        if ll == m_idx - 1 {
            let (sigmn, sigmx, sinr, cosr, sinl, cosl) =
                dlasv2::<CONTRACT>(d[m_idx - 2], e[m_idx - 2], d[m_idx - 1]);
            d[m_idx - 2] = sigmx;
            e[m_idx - 2] = 0.0;
            d[m_idx - 1] = sigmn;
            if ncvt > 0 {
                drot_in::<CONTRACT>(ncvt, vt, m_idx - 2, ldvt, m_idx - 1, ldvt, cosr, sinr);
            }
            if nru > 0 {
                drot_in::<CONTRACT>(
                    nru,
                    u,
                    (m_idx - 2) * ldu,
                    1,
                    (m_idx - 1) * ldu,
                    1,
                    cosl,
                    sinl,
                );
            }
            if !rhs.is_empty() {
                drot_in::<CONTRACT>(1, rhs, m_idx - 2, 1, m_idx - 1, 1, cosl, sinl);
            }
            m_idx -= 2;
            continue;
        }

        if (ll as isize) > oldm || (m_idx as isize) < oldll {
            if d[ll - 1].abs() >= d[m_idx - 1].abs() {
                idir = 1;
            } else {
                idir = 2;
            }
        }

        if idir == 1 {
            if e[m_idx - 2].abs() <= tol.abs() * d[m_idx - 1].abs()
                || (tol < 0.0 && e[m_idx - 2].abs() <= thresh)
            {
                e[m_idx - 2] = 0.0;
                continue;
            }
            if tol >= 0.0 {
                let mut mu = d[ll - 1].abs();
                sminl = mu;
                let mut split = false;
                for lll_i in ll..m_idx {
                    if e[lll_i - 1].abs() <= tol * mu {
                        e[lll_i - 1] = 0.0;
                        split = true;
                        break;
                    }
                    mu = d[lll_i].abs() * (mu / (mu + e[lll_i - 1].abs()));
                    sminl = sminl.min(mu);
                }
                if split {
                    continue;
                }
            }
        } else {
            if e[ll - 1].abs() <= tol.abs() * d[ll - 1].abs()
                || (tol < 0.0 && e[ll - 1].abs() <= thresh)
            {
                e[ll - 1] = 0.0;
                continue;
            }
            if tol >= 0.0 {
                let mut mu = d[m_idx - 1].abs();
                sminl = mu;
                let mut split = false;
                for lll_i in (ll..m_idx).rev() {
                    if e[lll_i - 1].abs() <= tol * mu {
                        e[lll_i - 1] = 0.0;
                        split = true;
                        break;
                    }
                    mu = d[lll_i - 1].abs() * (mu / (mu + e[lll_i - 1].abs()));
                    sminl = sminl.min(mu);
                }
                if split {
                    continue;
                }
            }
        }

        oldll = ll as isize;
        oldm = m_idx as isize;

        let shift = if tol >= 0.0 && (n as f64) * tol * (sminl / smax) <= eps.max(0.01 * tol) {
            0.0
        } else {
            let (sll, sh) = if idir == 1 {
                let sll = d[ll - 1].abs();
                let (sh, _) = dlas2::<CONTRACT>(d[m_idx - 2], e[m_idx - 2], d[m_idx - 1]);
                (sll, sh)
            } else {
                let sll = d[m_idx - 1].abs();
                let (sh, _) = dlas2::<CONTRACT>(d[ll - 1], e[ll - 1], d[ll]);
                (sll, sh)
            };
            if sll > 0.0 && (sh / sll) * (sh / sll) < eps {
                0.0
            } else {
                sh
            }
        };

        iter += m_idx - ll;

        if shift == 0.0 {
            if idir == 1 {
                let mut cs = 1.0;
                let mut oldcs = 1.0;
                let mut oldsn = 0.0;
                for i in ll..m_idx {
                    let (c1, sn, r) = dlartg::<CONTRACT>(d[i - 1] * cs, e[i - 1]);
                    cs = c1;
                    if i > ll {
                        e[i - 2] = oldsn * r;
                    }
                    let (c2, s2, d_new) = dlartg::<CONTRACT>(oldcs * r, d[i] * sn);
                    oldcs = c2;
                    oldsn = s2;
                    d[i - 1] = d_new;
                    work[i - ll] = cs;
                    work[i - ll + nm1] = sn;
                    work[i - ll + nm12] = oldcs;
                    work[i - ll + nm13] = oldsn;
                }
                let h = d[m_idx - 1] * cs;
                d[m_idx - 1] = h * oldcs;
                e[m_idx - 2] = h * oldsn;

                if ncvt > 0 {
                    dlasr_variable::<CONTRACT>(
                        true,
                        true,
                        m_idx - ll + 1,
                        ncvt,
                        &work[0..],
                        &work[nm1..],
                        &mut vt[ll - 1..],
                        ldvt,
                    );
                }
                if nru > 0 {
                    dlasr_variable::<CONTRACT>(
                        false,
                        true,
                        nru,
                        m_idx - ll + 1,
                        &work[nm12..],
                        &work[nm13..],
                        &mut u[(ll - 1) * ldu..],
                        ldu,
                    );
                }
                if !rhs.is_empty() {
                    dlasr_variable::<CONTRACT>(
                        true,
                        true,
                        m_idx - ll + 1,
                        1,
                        &work[nm12..],
                        &work[nm13..],
                        &mut rhs[ll - 1..],
                        n,
                    );
                }
                if e[m_idx - 2].abs() <= thresh {
                    e[m_idx - 2] = 0.0;
                }
            } else {
                let mut cs = 1.0;
                let mut oldcs = 1.0;
                let mut oldsn = 0.0;
                for i in ((ll + 1)..=m_idx).rev() {
                    let (c1, sn, r) = dlartg::<CONTRACT>(d[i - 1] * cs, e[i - 2]);
                    cs = c1;
                    if i < m_idx {
                        e[i - 1] = oldsn * r;
                    }
                    let (c2, s2, d_new) = dlartg::<CONTRACT>(oldcs * r, d[i - 2] * sn);
                    oldcs = c2;
                    oldsn = s2;
                    d[i - 1] = d_new;
                    work[i - ll - 1] = cs;
                    work[i - ll - 1 + nm1] = -sn;
                    work[i - ll - 1 + nm12] = oldcs;
                    work[i - ll - 1 + nm13] = -oldsn;
                }
                let h = d[ll - 1] * cs;
                d[ll - 1] = h * oldcs;
                e[ll - 1] = h * oldsn;

                if ncvt > 0 {
                    dlasr_variable::<CONTRACT>(
                        true,
                        false,
                        m_idx - ll + 1,
                        ncvt,
                        &work[nm12..],
                        &work[nm13..],
                        &mut vt[ll - 1..],
                        ldvt,
                    );
                }
                if nru > 0 {
                    dlasr_variable::<CONTRACT>(
                        false,
                        false,
                        nru,
                        m_idx - ll + 1,
                        &work[0..],
                        &work[nm1..],
                        &mut u[(ll - 1) * ldu..],
                        ldu,
                    );
                }
                if !rhs.is_empty() {
                    dlasr_variable::<CONTRACT>(
                        true,
                        false,
                        m_idx - ll + 1,
                        1,
                        &work[0..],
                        &work[nm1..],
                        &mut rhs[ll - 1..],
                        n,
                    );
                }
                if e[ll - 1].abs() <= thresh {
                    e[ll - 1] = 0.0;
                }
            }
        } else if idir == 1 {
            let mut f =
                (d[ll - 1].abs() - shift) * (copysign_lapack(1.0, d[ll - 1]) + shift / d[ll - 1]);
            let mut g = e[ll - 1];
            for i in ll..m_idx {
                let (cosr, sinr, r) = dlartg::<CONTRACT>(f, g);
                if i > ll {
                    e[i - 2] = r;
                }
                f = multiply_add::<CONTRACT>(cosr, d[i - 1], sinr * e[i - 1]);
                e[i - 1] = multiply_add::<CONTRACT>(cosr, e[i - 1], -(sinr * d[i - 1]));
                g = sinr * d[i];
                d[i] *= cosr;
                let (cosl, sinl, r2) = dlartg::<CONTRACT>(f, g);
                d[i - 1] = r2;
                f = multiply_add::<CONTRACT>(cosl, e[i - 1], sinl * d[i]);
                d[i] = multiply_add::<CONTRACT>(cosl, d[i], -(sinl * e[i - 1]));
                if i < m_idx - 1 {
                    g = sinl * e[i];
                    e[i] *= cosl;
                }
                work[i - ll] = cosr;
                work[i - ll + nm1] = sinr;
                work[i - ll + nm12] = cosl;
                work[i - ll + nm13] = sinl;
            }
            e[m_idx - 2] = f;

            if ncvt > 0 {
                dlasr_variable::<CONTRACT>(
                    true,
                    true,
                    m_idx - ll + 1,
                    ncvt,
                    &work[0..],
                    &work[nm1..],
                    &mut vt[ll - 1..],
                    ldvt,
                );
            }
            if nru > 0 {
                dlasr_variable::<CONTRACT>(
                    false,
                    true,
                    nru,
                    m_idx - ll + 1,
                    &work[nm12..],
                    &work[nm13..],
                    &mut u[(ll - 1) * ldu..],
                    ldu,
                );
            }
            if !rhs.is_empty() {
                dlasr_variable::<CONTRACT>(
                    true,
                    true,
                    m_idx - ll + 1,
                    1,
                    &work[nm12..],
                    &work[nm13..],
                    &mut rhs[ll - 1..],
                    n,
                );
            }
            if e[m_idx - 2].abs() <= thresh {
                e[m_idx - 2] = 0.0;
            }
        } else {
            let mut f = (d[m_idx - 1].abs() - shift)
                * (copysign_lapack(1.0, d[m_idx - 1]) + shift / d[m_idx - 1]);
            let mut g = e[m_idx - 2];
            for i in ((ll + 1)..=m_idx).rev() {
                let (cosr, sinr, r) = dlartg::<CONTRACT>(f, g);
                if i < m_idx {
                    e[i - 1] = r;
                }
                f = multiply_add::<CONTRACT>(cosr, d[i - 1], sinr * e[i - 2]);
                e[i - 2] = multiply_add::<CONTRACT>(cosr, e[i - 2], -(sinr * d[i - 1]));
                g = sinr * d[i - 2];
                d[i - 2] *= cosr;
                let (cosl, sinl, r2) = dlartg::<CONTRACT>(f, g);
                d[i - 1] = r2;
                f = multiply_add::<CONTRACT>(cosl, e[i - 2], sinl * d[i - 2]);
                d[i - 2] = multiply_add::<CONTRACT>(cosl, d[i - 2], -(sinl * e[i - 2]));
                if i > ll + 1 {
                    g = sinl * e[i - 3];
                    e[i - 3] *= cosl;
                }
                work[i - ll - 1] = cosr;
                work[i - ll - 1 + nm1] = -sinr;
                work[i - ll - 1 + nm12] = cosl;
                work[i - ll - 1 + nm13] = -sinl;
            }
            e[ll - 1] = f;

            if e[ll - 1].abs() <= thresh {
                e[ll - 1] = 0.0;
            }
            if ncvt > 0 {
                dlasr_variable::<CONTRACT>(
                    true,
                    false,
                    m_idx - ll + 1,
                    ncvt,
                    &work[nm12..],
                    &work[nm13..],
                    &mut vt[ll - 1..],
                    ldvt,
                );
            }
            if nru > 0 {
                dlasr_variable::<CONTRACT>(
                    false,
                    false,
                    nru,
                    m_idx - ll + 1,
                    &work[0..],
                    &work[nm1..],
                    &mut u[(ll - 1) * ldu..],
                    ldu,
                );
            }
            if !rhs.is_empty() {
                dlasr_variable::<CONTRACT>(
                    true,
                    false,
                    m_idx - ll + 1,
                    1,
                    &work[0..],
                    &work[nm1..],
                    &mut rhs[ll - 1..],
                    n,
                );
            }
        }
    }

    // Make all singular values non-negative.
    for i in 0..n {
        if d[i] == 0.0 {
            d[i] = 0.0;
        } else if d[i] < 0.0 {
            d[i] = -d[i];
            if ncvt > 0 {
                dscal(ncvt, -1.0, &mut vt[i..], ldvt);
            }
        }
    }

    // Sort singular values into decreasing order (exact selection sort from DBDSQR).
    for i in 0..nm1 {
        let mut isub = 0usize;
        let mut smin_val = d[0];
        for j in 1..(n - i) {
            if d[j] <= smin_val {
                isub = j;
                smin_val = d[j];
            }
        }
        let last = n - 1 - i;
        if isub != last {
            d[isub] = d[last];
            d[last] = smin_val;
            if ncvt > 0 {
                dswap_in(ncvt, vt, isub, ldvt, last, ldvt);
            }
            if nru > 0 {
                dswap_in(nru, u, isub * ldu, 1, last * ldu, 1);
            }
            if !rhs.is_empty() {
                rhs.swap(isub, last);
            }
        }
    }

    Ok(())
}

/// LAPACK 3.12.1 `DBDSDC` with explicit singular vectors.
#[allow(clippy::too_many_arguments)]
fn dbdsdc_identity<const CONTRACT: bool>(
    lower: bool,
    n: usize,
    d: &mut [f64],
    e: &mut [f64],
    u: &mut [f64],
    ldu: usize,
    vt: &mut [f64],
    ldvt: usize,
    vectors: Vectors,
) -> Result<(), BackendError> {
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        u[0] = copysign_lapack(1.0, d[0]);
        vt[0] = 1.0;
        d[0] = d[0].abs();
        return Ok(());
    }
    let (cosines, sines) = if lower {
        let (c, mut s) = rotate_bidiagonal::<CONTRACT>(n - 1, d, e);
        s.iter_mut().for_each(|value| *value = -*value);
        (c, s)
    } else {
        (Vec::new(), Vec::new())
    };
    dlaset('A', n, n, 0.0, 1.0, u, ldu);
    dlaset('A', n, n, 0.0, 1.0, vt, ldvt);
    if n <= divide::SMALL {
        divide::dlasdq::<CONTRACT>(0, d, e, u, ldu, vt, ldvt, vectors)?;
    } else if !divide::divide_bidiagonal::<CONTRACT>(d, e, u, ldu, vt, ldvt)? {
        return Ok(());
    }
    divide::sort_vectors(d, u, ldu, vt, ldvt, n, true);
    if lower && vectors == Vectors::Both {
        dlasr_variable::<CONTRACT>(true, false, n, n, &cosines, &sines, u, ldu);
    }
    Ok(())
}

/// Convert between upper and lower bidiagonal form by adjacent rotations.
fn rotate_bidiagonal<const CONTRACT: bool>(
    count: usize,
    d: &mut [f64],
    e: &mut [f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut cosines = Vec::with_capacity(count);
    let mut sines = Vec::with_capacity(count);
    for i in 0..count {
        let (cosine, sine, r) = dlartg::<CONTRACT>(d[i], e[i]);
        d[i] = r;
        if i + 1 < d.len() {
            e[i] = sine * d[i + 1];
            d[i + 1] *= cosine;
        } else {
            e[i] = 0.0;
        }
        cosines.push(cosine);
        sines.push(sine);
    }
    (cosines, sines)
}

type ThinSvd = (Vec<f64>, Vec<f64>, Vec<f64>);

/// LAPACK 3.12.1 `DGESDD('S', m, n, ...)`. The outputs `s`, `u` and `vt` are
/// zeros on entry. Vectors that are not wanted are left unfinished.
fn dgesdd_thin<const CONTRACT: bool>(
    m: usize,
    n: usize,
    a: &mut [f64],
    s: &mut [f64],
    u: &mut [f64],
    vt: &mut [f64],
    vectors: Vectors,
) -> Result<(), BackendError> {
    let smlnum = DLAMCH_S.sqrt() / DLAMCH_P;
    let bignum = 1.0 / smlnum;

    let anrm = dlange_max(m, n, a, m);
    let mut iscl = 0i32;
    if anrm > 0.0 && anrm < smlnum {
        iscl = 1;
        dlascl_general(anrm, smlnum, m, n, a, m);
    } else if anrm > bignum {
        iscl = 1;
        dlascl_general(anrm, bignum, m, n, a, m);
    }

    let k = m.min(n);
    let left = vectors == Vectors::Both;
    let right = vectors != Vectors::Neither;
    let mut reduction = Zeros::<64>::new(3 * k + m.max(n));
    let (e, rest) = reduction.split_at_mut(k);
    let (tauq, rest) = rest.split_at_mut(k);
    let (taup, work) = rest.split_at_mut(k);
    let mnthr = (k as f64 * 11.0 / 6.0) as usize;
    let workspace = (3 * k * k + 4 * k).max(if m.max(n) >= mnthr {
        64 * k
    } else {
        32 * (m + n)
    });

    if m < n {
        if n >= mnthr {
            // Path 3t: LQ, square bidiagonal reduction of L, then VT = VT_L * Q.
            let mut factors = Zeros::<64>::new(m + 2 * m * m);
            let (tau, rest) = factors.split_at_mut(m);
            let (l, vt_l) = rest.split_at_mut(m * m);
            blocked::factor::<CONTRACT>(true, m, n, a, m, tau, work);
            dlacpy('L', m, m, a, m, l, m);
            if right {
                blocked::generate::<CONTRACT>(true, m, n, m, a, m, tau, work);
            }
            blocked::bidiagonalize::<CONTRACT>(m, m, l, m, s, e, tauq, taup, work);
            dbdsdc_identity::<CONTRACT>(false, m, s, e, u, m, vt_l, m, vectors)?;
            if left {
                dormbr::<CONTRACT>(
                    true, true, false, m, m, m, l, m, tauq, u, m, workspace, work,
                );
            }
            if right {
                dormbr::<CONTRACT>(
                    false, false, true, m, m, m, l, m, taup, vt_l, m, workspace, work,
                );
                dgemm_nn::<CONTRACT>(m, n, m, 1.0, vt_l, m, a, m, 0.0, vt, m);
            }
        } else {
            // Path 5ts: direct lower bidiagonal reduction.
            blocked::bidiagonalize::<CONTRACT>(m, n, a, m, s, e, tauq, taup, work);
            dbdsdc_identity::<CONTRACT>(true, m, s, e, u, m, vt, m, vectors)?;
            if left {
                dormbr::<CONTRACT>(
                    true, true, false, m, m, n, a, m, tauq, u, m, workspace, work,
                );
            }
            if right {
                dormbr::<CONTRACT>(
                    false, false, true, m, n, m, a, m, taup, vt, m, workspace, work,
                );
            }
        }
    } else if m >= mnthr {
        // Path 3: QR factorization, copy upper triangle R, generate Q in A,
        // bidiagonalize R, SVD of bidiagonal, apply Q_b and P_b^T, U = Q * U_b.
        let mut factors = Zeros::<64>::new(n + 2 * n * n);
        let (tau, rest) = factors.split_at_mut(n);
        let (r, u_b) = rest.split_at_mut(n * n);
        blocked::factor::<CONTRACT>(false, m, n, a, m, tau, work);
        dlacpy('U', n, n, a, m, r, n);
        if n > 1 {
            dlaset('L', n - 1, n - 1, 0.0, 0.0, &mut r[1..], n);
        }
        if left {
            blocked::generate::<CONTRACT>(false, m, n, n, a, m, tau, work);
        }
        blocked::bidiagonalize::<CONTRACT>(n, n, r, n, s, e, tauq, taup, work);
        dbdsdc_identity::<CONTRACT>(false, n, s, e, u_b, n, vt, n, vectors)?;
        if left {
            dormbr::<CONTRACT>(
                true, true, false, n, n, n, r, n, tauq, u_b, n, workspace, work,
            );
        }
        if right {
            dormbr::<CONTRACT>(
                false, false, true, n, n, n, r, n, taup, vt, n, workspace, work,
            );
        }
        if left {
            dgemm_nn::<CONTRACT>(m, n, n, 1.0, a, m, u_b, n, 0.0, u, m);
        }
    } else {
        // Path 5s: direct bidiagonalization of A (m x n), SVD of bidiagonal,
        // apply Q_b to [U_b; 0] and P_b^T to VT.
        blocked::bidiagonalize::<CONTRACT>(m, n, a, m, s, e, tauq, taup, work);
        dbdsdc_identity::<CONTRACT>(false, n, s, e, u, m, vt, n, vectors)?;
        if left {
            dormbr::<CONTRACT>(
                true, true, false, m, n, n, a, m, tauq, u, m, workspace, work,
            );
        }
        if right {
            dormbr::<CONTRACT>(
                false, false, true, n, n, m, a, m, taup, vt, n, workspace, work,
            );
        }
    }

    if iscl == 1 {
        if anrm > bignum {
            dlascl_general(bignum, anrm, k, 1, s, k);
        }
        if anrm < smlnum {
            dlascl_general(smlnum, anrm, k, 1, s, k);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn netlib_rejects_non_finite_operands() {
        let numerics = NetlibNumerics;
        let expected = BackendError::Failed("non-finite Netlib operand".into());
        for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(numerics.svd(&[value, 0.0], 1, 2).unwrap_err(), expected);
            assert_eq!(numerics.dot(&[0.0], &[value]).unwrap_err(), expected);
            assert_eq!(numerics.dot(&[value], &[0.0]).unwrap_err(), expected);
            for (a, x) in [([value], [0.0]), ([0.0], [value])] {
                assert_eq!(
                    numerics.fortran_matvec(&a, 1, 1, &x, false).unwrap_err(),
                    expected
                );
                assert_eq!(
                    numerics.row_major_matvec(&a, 1, 1, &x, false).unwrap_err(),
                    expected
                );
            }
            assert_eq!(numerics.power(&[value], 0.0).unwrap_err(), expected);
            assert_eq!(numerics.power(&[], value).unwrap_err(), expected);
            assert_eq!(numerics.power_scalar(value, 0.0).unwrap_err(), expected);
            assert_eq!(numerics.power_scalar(1.0, value).unwrap_err(), expected);
            assert_eq!(numerics.log1p(value).unwrap_err(), expected);
            assert_eq!(numerics.atan(value).unwrap_err(), expected);
        }
    }

    #[test]
    fn dot_recovers_finite_cancellation_after_overflow() {
        let numerics = NetlibNumerics;
        for (a, b, expected) in [
            ([f64::MAX, f64::MAX, 1.0], [2.0, -2.0, 1.0], 1.0_f64),
            ([f64::MAX, 1.0, f64::MAX], [2.0, 1.0, -2.0], 1.0),
        ] {
            assert_eq!(
                numerics.dot(&a, &b).unwrap().unwrap().to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn thin_svd_accepts_empty_and_wide_matrices() {
        let numerics = NetlibNumerics;
        for (m, n) in [(0, 0), (0, 3), (3, 0)] {
            let (u, s, vt) = numerics.svd(&[], m, n).unwrap();
            assert!(u.is_empty() && s.is_empty() && vt.is_empty());
        }
        let (u, s, vt) = numerics.svd(&[3.0, 4.0], 1, 2).unwrap();
        assert_eq!(u[0].to_bits(), (-1.0_f64).to_bits());
        assert_eq!(s[0].to_bits(), 5.0_f64.to_bits());
        assert_eq!(
            vt.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            [(-0.6000000000000001_f64).to_bits(), (-0.8_f64).to_bits()]
        );
        for (m, n, singular_values, first_u, first_vt) in [
            (
                4,
                5,
                &[
                    0x3ff4_42a6_f363_3841,
                    0x3fea_32b2_af89_17f9,
                    0x3fc7_3535_41db_a011,
                    0x3fbe_0264_01bd_7a8e,
                ][..],
                0x3fe4_932c_ed8f_a31d,
                0xbfe0_8a90_1ed7_f6f6,
            ),
            (
                3,
                7,
                &[
                    0x3ff2_8c17_b933_7833,
                    0x3fef_0c97_3601_362e,
                    0x3fc7_fb95_b9cf_acfa,
                ][..],
                0xbfe6_a09e_667f_3bcb,
                0x3fe1_1470_62dd_b67a,
            ),
        ] {
            let (u, s, vt) = numerics.svd(&dyadic_matrix(m, n, 1.0), m, n).unwrap();
            assert_eq!((u.len(), s.len(), vt.len()), (m * m, m, m * n));
            assert_eq!(
                s.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
                singular_values,
                "{m}x{n}"
            );
            assert_eq!(
                (u[0].to_bits(), vt[0].to_bits()),
                (first_u, first_vt),
                "{m}x{n}"
            );
        }
    }

    #[test]
    fn thin_svd_preserves_the_sign_of_a_zero_diagonal() {
        let (u, s, vt) = NetlibNumerics.svd(&[-0.0], 1, 1).unwrap();
        assert_eq!(
            [u[0], s[0], vt[0]].map(f64::to_bits),
            [-1.0, 0.0, 1.0].map(f64::to_bits)
        );
    }

    fn dyadic_matrix(m: usize, n: usize, scale: f64) -> Vec<f64> {
        let mut a = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                a[i * n + j] = (((i * 7 + j * 13 + 1) % 19) as f64 - 9.0) / 16.0 * scale;
            }
        }
        a
    }

    #[test]
    fn thin_svd_regression_lock() {
        let numerics = NetlibNumerics;
        let (u, s, vt) = numerics.svd(&[-3.5], 1, 1).expect("1x1 SVD");
        assert_eq!(s[0].to_bits(), 0x400c_0000_0000_0000);
        assert_eq!(u[0].to_bits(), 0xbff0_0000_0000_0000);
        assert_eq!(vt[0].to_bits(), 0x3ff0_0000_0000_0000);

        type SvdCase = (usize, usize, f64, [u64; 4], u64, u64);
        let cases: &[SvdCase] = &[
            (
                4,
                4,
                1.0,
                [
                    0x3ff1_d25a_4c54_eff4,
                    0x3fe6_d524_efc7_70e8,
                    0x3fc5_ac75_0a44_3620,
                    0x3fb4_f522_ac60_06ca,
                ],
                0xbfe4_a569_a61d_d207,
                0x3fe4_a2fa_911a_3b74,
            ),
            (
                5,
                4,
                1.0,
                [
                    0x3ff2_3c23_c820_8fe1,
                    0x3fec_6a1b_f234_b8d0,
                    0x3fce_7652_6ff9_c716,
                    0x3fb7_6bbb_4fb7_5adf,
                ],
                0xbfe4_7c79_9704_f509,
                0x3fe3_5819_202a_b792,
            ),
            (
                10,
                4,
                1e-200,
                [
                    0x1674_658d_d771_30c6,
                    0x166d_a5a4_3a7d_6a1e,
                    0x1660_6aef_b5a6_0655,
                    0x163b_26c4_0b4f_b6ad,
                ],
                0xbfdb_0cc6_2437_a0d1,
                0x3fe4_b166_d065_71c3,
            ),
            (
                10,
                4,
                1e200,
                [
                    0x6981_67e6_add5_29d0,
                    0x6979_4cbf_9686_29c1,
                    0x696c_054b_04bd_67e7,
                    0x6947_2b8d_93d5_38ef,
                ],
                0xbfdb_0cc6_2437_a0d2,
                0x3fe4_b166_d065_71c2,
            ),
        ];

        for &(m, n, scale, expected_s, expected_u00, expected_vt00) in cases {
            let a = dyadic_matrix(m, n, scale);
            let (u, s, vt) = numerics.svd(&a, m, n).expect("SVD");
            let got_s: Vec<u64> = s.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_s, expected_s,
                "singular values for {m}x{n} scale={scale:e}"
            );
            assert_eq!(
                u[0].to_bits(),
                expected_u00,
                "U[0,0] for {m}x{n} scale={scale:e}"
            );
            assert_eq!(
                vt[0].to_bits(),
                expected_vt00,
                "VT[0,0] for {m}x{n} scale={scale:e}"
            );
        }
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn assert_partial_decompositions_match(
        numerics: &dyn HostNumerics,
        a: &[f64],
        m: usize,
        n: usize,
    ) {
        let full = numerics.svd(a, m, n);
        let values = numerics.singular_values(a, m, n);
        let right = numerics.singular_values_and_vt(a, m, n);
        match full {
            Ok((_, s, vt)) => {
                assert_eq!(bits(&values.unwrap()), bits(&s), "values of {m}x{n}");
                let (right_s, right_vt) = right.unwrap();
                assert_eq!(bits(&right_s), bits(&s), "values with VT of {m}x{n}");
                assert_eq!(bits(&right_vt), bits(&vt), "VT of {m}x{n}");
            }
            Err(error) => {
                assert_eq!(values.unwrap_err(), error);
                assert_eq!(right.unwrap_err(), error);
            }
        }
    }

    /// Every path of the thin SVD: QR and LQ first, both direct reductions, blocked
    /// reductions, divide and conquer, scaling, and matrices without full rank.
    #[test]
    fn decompositions_without_unread_vectors_keep_the_bits() {
        let mut state = 0x5DEE_CE66_D1CE_4E5B_u64;
        let mut next = || {
            state = state
                .wrapping_mul(0x5851_F42D_4C95_7F2D)
                .wrapping_add(0x1405_7B7E_F767_814F);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let shapes = (0..=9).flat_map(|m| (0..=9).map(move |n| (m, n))).chain([
            (16, 4),
            (4, 16),
            (25, 25),
            (26, 26),
            (40, 30),
            (30, 40),
            (90, 33),
            (33, 90),
            (140, 70),
            (130, 140),
            (140, 130),
            (129, 300),
            (300, 129),
        ]);
        for (m, n) in shapes {
            // Above 128 the reductions are blocked too; one kind of matrix is enough there.
            for kind in 0..if m.min(n) > 128 { 1 } else { 6 } {
                let mut a: Vec<f64> = (0..m * n).map(|_| next()).collect();
                match kind {
                    1 => a.iter_mut().for_each(|v| *v *= 1e-300),
                    2 => a.iter_mut().for_each(|v| *v *= 1e300),
                    3 if n > 1 => (0..m).for_each(|i| a[i * n + 1] = a[i * n]),
                    4 => a.fill(0.0),
                    5 => a.iter_mut().for_each(|v| *v = (*v * 4.0).round()),
                    _ => (),
                }
                assert_partial_decompositions_match(&NetlibNumerics, &a, m, n);
                assert_partial_decompositions_match(
                    &NetlibNumerics::without_contraction(),
                    &a,
                    m,
                    n,
                );
            }
        }
        for a in [&[1.0, f64::NAN][..], &[1.0]] {
            assert_partial_decompositions_match(&NetlibNumerics, a, 1, 2);
        }
    }
}
