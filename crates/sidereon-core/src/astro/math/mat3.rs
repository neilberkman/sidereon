//! 3x3 matrix operations with binary64 products and sums.

/// A row-major 3x3 matrix.
pub type Mat3 = [[f64; 3]; 3];

/// Matrix-vector product: `result = m * v`.
pub fn mul_vec3(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Standard matrix multiply: `result = a * b`.
pub fn inline_rxr(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut w = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0_f64;
            for k in 0..3 {
                s += a[i][k] * b[k][j];
            }
            w[i][j] = s;
        }
    }
    w
}

/// Matrix transpose: `result = r^T`.
pub fn inline_tr(r: &Mat3) -> Mat3 {
    let mut rt = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rt[i][j] = r[j][i];
        }
    }
    rt
}

/// Triple matrix product with ordered binary64 summation.
///
/// Computes `result = A * B * C` without materialising the intermediate
/// A*B matrix. Each output element accumulates all nine terms in
/// Skyfield's contraction order, with the second shared index varying fastest.
pub fn inline_mxmxm(a: &Mat3, b: &Mat3, c: &Mat3) -> Mat3 {
    let mut w = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for l in 0..3 {
            let mut s = 0.0_f64;
            for j in 0..3 {
                for k in 0..3 {
                    s += (a[i][j] * b[j][k]) * c[k][l];
                }
            }
            w[i][l] = s;
        }
    }
    w
}

/// Triple matrix product `A * B * C` summed as NumPy's unoptimized
/// `einsum('ij...,jk...,kl...->il...')` sums it: each output element
/// starts from zero and adds `(a[i][j] * b[j][k]) * c[k][l]` with `j` as
/// the outer and `k` as the inner index, without compensation.
pub(crate) fn einsum_mxmxm(a: &Mat3, b: &Mat3, c: &Mat3) -> Mat3 {
    inline_mxmxm(a, b, c)
}
