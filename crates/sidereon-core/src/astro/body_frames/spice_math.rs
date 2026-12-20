//! Shared CSPICE-compatible rotation, matrix, and vector primitives.
//!
//! Each routine transcribes the SPICELIB arithmetic order (`eul2m`, `eul2xf`,
//! `xf2rav`, `rotate`, `rotmat`, `d_mod`, `pow_di`, `vnorm`, `vsep`, `convrt`)
//! using portable `libm` calls so every platform produces the same IEEE 754
//! binary64 bits as CSPICE N0067 compiled with `-ffp-contract=off` and linked
//! against `libm 0.2.16`.

/// 3x3 matrix in row-major order: `m[row][col]` matches Fortran `M(row+1, col+1)`.
pub(crate) type Mat3 = [[f64; 3]; 3];

/// 6x6 state-transformation matrix in row-major order.
pub(crate) type Mat6 = [[f64; 6]; 6];

/// SPICELIB `PI()` = `acos(-1.0)`.
#[inline]
pub(crate) fn cspice_pi() -> f64 {
    libm::acos(-1.0)
}

/// SPICELIB `HALFPI()` = `acos(-1.0) * 0.5`.
#[inline]
pub(crate) fn cspice_halfpi() -> f64 {
    libm::acos(-1.0) * 0.5
}

/// SPICELIB `TWOPI()` = `acos(-1.0) * 2.0`.
#[inline]
pub(crate) fn cspice_twopi() -> f64 {
    libm::acos(-1.0) * 2.0
}

/// SPICELIB `RPD()` = `acos(-1.0) / 180.0`.
#[inline]
pub(crate) fn cspice_rpd() -> f64 {
    libm::acos(-1.0) / 180.0
}

/// SPICELIB `DPR()` = `180.0 / acos(-1.0)`.
#[allow(dead_code)]
#[inline]
pub(crate) fn cspice_dpr() -> f64 {
    180.0 / libm::acos(-1.0)
}

/// SPICELIB `CONVRT(arcseconds, 'ARCSECONDS', 'RADIANS')`.
#[allow(dead_code)]
#[inline]
pub(crate) fn arcseconds_to_radians(arcseconds: f64) -> f64 {
    // Matches `convrt.c` `cnvrtn[3]` (`2.7777777777777778e-4`) divided by `dpr_()`.
    #[allow(clippy::excessive_precision)]
    const ARCSEC_TO_DEG: f64 = 2.7777777777777778e-4;
    (arcseconds * ARCSEC_TO_DEG) / cspice_dpr()
}

/// f2c `d_mod(x, y)`: `x - y * trunc(x / y)`.
///
/// CSPICE evaluates Fortran `MOD(X, Y)` via f2c's `d_mod` using
/// `floor`/`trunc` on the quotient and a separate multiply-subtract, NOT C's
/// exact `fmod`. Matching this sequence preserves bit identity when reducing
/// large accumulated prime-meridian angles `W`.
#[inline]
pub(crate) fn d_mod(x: f64, y: f64) -> f64 {
    let q = x / y;
    let quotient = if q >= 0.0 {
        libm::floor(q)
    } else {
        -libm::floor(-q)
    };
    x - y * quotient
}

/// f2c `pow_di(x, n)`: integer power by binary exponentiation.
#[inline]
pub(crate) fn pow_di(mut x: f64, n: i32) -> f64 {
    let mut pow = 1.0;
    if n != 0 {
        let mut u: u32 = if n < 0 {
            x = 1.0 / x;
            n.unsigned_abs()
        } else {
            n as u32
        };
        loop {
            if (u & 1) != 0 {
                pow *= x;
            }
            u >>= 1;
            if u != 0 {
                x *= x;
            } else {
                break;
            }
        }
    }
    pow
}

/// `ROTATE`/`ROTMAT` zero-based index triple from 1-based axis in `1..=3`.
#[inline]
fn rotation_indices(axis: i32) -> (usize, usize, usize) {
    const INDEXS: [usize; 5] = [2, 0, 1, 2, 0];
    let temp = axis.rem_euclid(3) as usize;
    (INDEXS[temp], INDEXS[temp + 1], INDEXS[temp + 2])
}

/// SPICELIB `ROTATE(angle, axis)`: coordinate-frame rotation `[angle]_axis`.
pub(crate) fn rotate(angle: f64, axis: i32) -> Mat3 {
    let s = libm::sin(angle);
    let c = libm::cos(angle);
    let (i1, i2, i3) = rotation_indices(axis);
    let mut m = [[0.0; 3]; 3];
    m[i1][i1] = 1.0;
    m[i2][i1] = 0.0;
    m[i3][i1] = 0.0;
    m[i1][i2] = 0.0;
    m[i2][i2] = c;
    m[i3][i2] = -s;
    m[i1][i3] = 0.0;
    m[i2][i3] = s;
    m[i3][i3] = c;
    m
}

/// SPICELIB `ROTMAT(m1, angle, axis)`: `[angle]_axis * m1`.
pub(crate) fn rotmat(m1: &Mat3, angle: f64, axis: i32) -> Mat3 {
    let s = libm::sin(angle);
    let c = libm::cos(angle);
    let (i1, i2, i3) = rotation_indices(axis);
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        out[i1][i] = m1[i1][i];
        out[i2][i] = c * m1[i2][i] + s * m1[i3][i];
        out[i3][i] = -(s * m1[i2][i]) + c * m1[i3][i];
    }
    out
}

/// SPICELIB `EUL2M(angle3, angle2, angle1, axis3, axis2, axis1)`:
/// `[angle3]_axis3 * [angle2]_axis2 * [angle1]_axis1`.
pub(crate) fn eul2m(
    angle3: f64,
    angle2: f64,
    angle1: f64,
    axis3: i32,
    axis2: i32,
    axis1: i32,
) -> Mat3 {
    let r = rotate(angle1, axis1);
    let r1 = rotmat(&r, angle2, axis2);
    rotmat(&r1, angle3, axis3)
}

/// SPICELIB `MXM(m1, m2)`: `m1 * m2`.
pub(crate) fn mxm(m1: &Mat3, m2: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = m1[i][0] * m2[0][j] + m1[i][1] * m2[1][j] + m1[i][2] * m2[2][j];
        }
    }
    out
}

/// SPICELIB `MTXM(m1, m2)`: `transpose(m1) * m2`.
pub(crate) fn mtxm(m1: &Mat3, m2: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = m1[0][i] * m2[0][j] + m1[1][i] * m2[1][j] + m1[2][i] * m2[2][j];
        }
    }
    out
}

/// Transpose of a 3x3 matrix.
#[allow(dead_code)]
#[inline]
pub(crate) fn transpose3(m: &Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

/// SPICELIB `MXV(m, v)`: `m * v`.
#[inline]
pub(crate) fn mxv(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// SPICELIB `MTXV(m, v)`: `transpose(m) * v`.
#[inline]
pub(crate) fn mtxv(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// SPICELIB `EUL2XF(eulang, axisa, axisb, axisc)` returning `(R, dR/dt)`.
///
/// `eulang = [alpha, beta, gamma, dalpha, dbeta, dgamma]` corresponds to
/// `R = [alpha]_axisa * [beta]_axisb * [gamma]_axisc`.
pub(crate) fn eul2xf(eulang: [f64; 6], axisa: i32, axisb: i32, axisc: i32) -> (Mat3, Mat3) {
    // Column-major Fortran `DELTA(a, b)` stored in row-major as `DELTA[a-1][b-1]`.
    // In `xf2eul.c`: delta = { 0,-1,1, 1,0,-1, -1,1,0 } column-major, so:
    //   delta(1,2)=1, delta(2,1)=-1, delta(2,3)=1, delta(3,2)=-1, delta(3,1)=1, delta(1,3)=-1.
    const DELTA: [[f64; 3]; 3] = [[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]];
    const NEXT: [i32; 3] = [2, 3, 1];

    let mut locang = eulang;
    let locaxa = axisa;
    let mut locaxb = axisb;
    let locaxc = axisc;

    if axisb == axisa || axisb == axisc {
        let i = if axisb == axisa { 0 } else { 2 };
        locang[i] += locang[1];
        locang[1] = 0.0;
        locang[i + 3] += locang[4];
        locang[4] = 0.0;
        if axisc == NEXT[(axisa - 1) as usize] {
            locaxb = NEXT[(axisc - 1) as usize];
        } else {
            locaxb = NEXT[(axisa - 1) as usize];
        }
    }

    let r = eul2m(locang[0], locang[1], locang[2], locaxa, locaxb, locaxc);
    let a = (locaxa - 1) as usize;
    let b = (locaxb - 1) as usize;
    let l = 3 - a - b;
    let d = DELTA[a][b];
    let ca = libm::cos(locang[0]);
    let sa = libm::sin(locang[0]);
    let (u, v) = if locaxa == locaxc {
        (libm::cos(locang[1]), d * libm::sin(locang[1]))
    } else {
        (-d * libm::sin(locang[1]), libm::cos(locang[1]))
    };

    // Fortran column-major `SOLUTN`:
    //   col 0: (-d, 0, 0)
    //   col 1: (0, -d*ca, sa)
    //   col 2: (-d*u, -sa*v, -d*ca*v)
    let solutn: Mat3 = [
        [-d, 0.0, -d * u],
        [0.0, -d * ca, -sa * v],
        [0.0, sa, -d * ca * v],
    ];
    let domega = mxv(&solutn, [locang[3], locang[4], locang[5]]);

    // `drdtrt(row, col)` using 0-based indices matching `xf2eul.c`:
    let mut drdtrt = [[0.0; 3]; 3];
    drdtrt[l][b] = domega[0];
    drdtrt[b][l] = -domega[0];
    drdtrt[a][l] = domega[1];
    drdtrt[l][a] = -domega[1];
    drdtrt[b][a] = domega[2];
    drdtrt[a][b] = -domega[2];
    drdtrt[0][0] = 0.0;
    drdtrt[1][1] = 0.0;
    drdtrt[2][2] = 0.0;

    let drdt = mxm(&drdtrt, &r);
    (r, drdt)
}

/// SPICELIB `XF2RAV`: angular velocity vector `av` (rad/s) of the target frame
/// with respect to the source frame, expressed in the source frame.
pub(crate) fn xf2rav(rot: &Mat3, drdt: &Mat3) -> [f64; 3] {
    let omega = mtxm(drdt, rot);
    [omega[2][1], omega[0][2], omega[1][0]]
}

/// Build the 6x6 SPICE state-transformation matrix `[[R, 0], [dR/dt, R]]`.
pub(crate) fn state_transform_6x6(rot: &Mat3, drdt: &Mat3) -> Mat6 {
    let mut out = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = rot[i][j];
            out[i + 3][j] = drdt[i][j];
            out[i + 3][j + 3] = rot[i][j];
        }
    }
    out
}

/// SPICELIB `VNORM`: overflow-safe Euclidean norm of a 3-vector.
#[allow(dead_code)]
pub(crate) fn vnorm(v: [f64; 3]) -> f64 {
    let vmax = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if vmax == 0.0 {
        0.0
    } else {
        let d0 = v[0] / vmax;
        let d1 = v[1] / vmax;
        let d2 = v[2] / vmax;
        vmax * (d0 * d0 + d1 * d1 + d2 * d2).sqrt()
    }
}

/// SPICELIB `VDOT`.
#[allow(dead_code)]
#[inline]
pub(crate) fn vdot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// SPICELIB `VCRSS`.
#[allow(dead_code)]
#[inline]
pub(crate) fn vcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// SPICELIB `UNORM`: unit vector and norm, returning `([0; 3], 0.0)` for zero.
#[allow(dead_code)]
pub(crate) fn unorm(v: [f64; 3]) -> ([f64; 3], f64) {
    let mag = vnorm(v);
    if mag > 0.0 {
        ([v[0] / mag, v[1] / mag, v[2] / mag], mag)
    } else {
        ([0.0; 3], 0.0)
    }
}

/// SPICELIB `VSEP`: angular separation between two 3-vectors in radians `[0, pi]`.
#[allow(dead_code)]
pub(crate) fn vsep(v1: [f64; 3], v2: [f64; 3]) -> f64 {
    let (u1, mag1) = unorm(v1);
    if mag1 == 0.0 {
        return 0.0;
    }
    let (u2, mag2) = unorm(v2);
    if mag2 == 0.0 {
        return 0.0;
    }
    let dp = vdot(u1, u2);
    if dp > 0.0 {
        let diff = [u1[0] - u2[0], u1[1] - u2[1], u1[2] - u2[2]];
        libm::asin(vnorm(diff) * 0.5) * 2.0
    } else if dp < 0.0 {
        let sum = [u1[0] + u2[0], u1[1] + u2[1], u1[2] + u2[2]];
        cspice_pi() - libm::asin(vnorm(sum) * 0.5) * 2.0
    } else {
        cspice_pi() / 2.0
    }
}
