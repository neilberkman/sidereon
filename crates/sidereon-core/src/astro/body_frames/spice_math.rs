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
#[inline]
pub(crate) fn cspice_dpr() -> f64 {
    180.0 / libm::acos(-1.0)
}

/// SPICELIB `CONVRT(arcseconds, 'ARCSECONDS', 'RADIANS')`.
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
#[inline]
pub(crate) fn transpose3(m: &Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

/// Returns `true` when SPICELIB binary64 arithmetic stays within the normal
/// floating-point range:
/// - for any supplied ellipsoid `[a, b, c]`, each semi-axis is strictly positive
///   and normal, and the square of every axis ratio `(r_i / r_j)^2` is normal;
/// - every value in `zero_or_normal` is zero or normal (`x == 0.0 || x.is_normal()`);
/// - every `(nonzero, value)` pair in `guarded_products` has `value.is_normal()`
///   when `nonzero` is `true` and `value == 0.0` when `nonzero` is `false`.
///
/// Whenever this returns `false`, callers take the [`ScaledF64`] path instead.
#[inline]
pub(crate) fn spicelib_range_ok(
    axes: Option<[f64; 3]>,
    zero_or_normal: &[f64],
    guarded_products: &[(bool, f64)],
) -> bool {
    if let Some([a, b, c]) = axes {
        if !(a > 0.0 && b > 0.0 && c > 0.0 && a.is_normal() && b.is_normal() && c.is_normal()) {
            return false;
        }
        let min_axis = a.min(b).min(c);
        let max_axis = a.max(b).max(c);
        let lo = min_axis / max_axis;
        let hi = max_axis / min_axis;
        if !(lo * lo).is_normal() || !(hi * hi).is_normal() {
            return false;
        }
    }
    zero_or_normal.iter().all(|&x| x == 0.0 || x.is_normal())
        && guarded_products
            .iter()
            .all(|&(nonzero, x)| if nonzero { x.is_normal() } else { x == 0.0 })
}

/// Binary floating-point value `m * 2^e` with `m == 0.0` or `|m| in [0.5, 1.0)`,
/// avoiding intermediate overflow, underflow, and subnormal precision loss in
/// extreme vector and ellipsoid geometry.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct ScaledF64 {
    pub(crate) m: f64,
    pub(crate) e: i32,
}

impl ScaledF64 {
    pub(crate) const ZERO: Self = Self { m: 0.0, e: 0 };
    pub(crate) const ONE: Self = Self { m: 0.5, e: 1 };

    #[inline]
    pub(crate) fn from_f64(v: f64) -> Self {
        if v == 0.0 {
            Self::ZERO
        } else {
            let (m, e) = libm::frexp(v);
            Self { m, e }
        }
    }

    #[inline]
    pub(crate) fn from_vec3(v: [f64; 3]) -> [Self; 3] {
        [
            Self::from_f64(v[0]),
            Self::from_f64(v[1]),
            Self::from_f64(v[2]),
        ]
    }

    #[inline]
    pub(crate) fn from_ratio(num: f64, den: f64) -> Self {
        if num == 0.0 {
            Self::ZERO
        } else {
            let (nm, ne) = libm::frexp(num);
            let (dm, de) = libm::frexp(den);
            let (qm, qe) = libm::frexp(nm / dm);
            Self {
                m: qm,
                e: ne - de + qe,
            }
        }
    }

    #[inline]
    pub(crate) fn mul(self, rhs: Self) -> Self {
        if self.m == 0.0 || rhs.m == 0.0 {
            Self::ZERO
        } else {
            let (pm, pe) = libm::frexp(self.m * rhs.m);
            Self {
                m: pm,
                e: self.e + rhs.e + pe,
            }
        }
    }

    #[inline]
    pub(crate) fn mul_f64(self, rhs: f64) -> Self {
        self.mul(Self::from_f64(rhs))
    }

    #[inline]
    pub(crate) fn div(self, rhs: Self) -> Self {
        if self.m == 0.0 {
            Self::ZERO
        } else {
            let (qm, qe) = libm::frexp(self.m / rhs.m);
            Self {
                m: qm,
                e: self.e - rhs.e + qe,
            }
        }
    }

    #[inline]
    pub(crate) fn neg(self) -> Self {
        if self.m == 0.0 {
            Self::ZERO
        } else {
            Self {
                m: -self.m,
                e: self.e,
            }
        }
    }

    #[inline]
    pub(crate) fn half(self) -> Self {
        if self.m == 0.0 {
            Self::ZERO
        } else {
            Self {
                m: self.m,
                e: self.e - 1,
            }
        }
    }

    #[inline]
    pub(crate) fn sqrt(self) -> Self {
        if self.m <= 0.0 {
            Self::ZERO
        } else if self.e & 1 == 0 {
            let (sm, se) = libm::frexp(self.m.sqrt());
            Self {
                m: sm,
                e: (self.e >> 1) + se,
            }
        } else {
            let (sm, se) = libm::frexp((2.0 * self.m).sqrt());
            Self {
                m: sm,
                e: ((self.e - 1) >> 1) + se,
            }
        }
    }

    #[inline]
    pub(crate) fn gt_pos(self, rhs: Self) -> bool {
        if self.m <= 0.0 {
            return false;
        }
        if rhs.m <= 0.0 {
            return true;
        }
        self.e > rhs.e || (self.e == rhs.e && self.m > rhs.m)
    }

    #[inline]
    pub(crate) fn add(self, rhs: Self) -> Self {
        if self.m == 0.0 {
            return rhs;
        }
        if rhs.m == 0.0 {
            return self;
        }
        let (hi, lo) = if self.e >= rhs.e {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let diff = hi.e - lo.e;
        if diff > 60 {
            return hi;
        }
        let sum = hi.m + libm::ldexp(lo.m, -diff);
        if sum == 0.0 {
            Self::ZERO
        } else {
            let (sm, se) = libm::frexp(sum);
            Self {
                m: sm,
                e: hi.e + se,
            }
        }
    }

    #[inline]
    pub(crate) fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    #[inline]
    pub(crate) fn clamp_unit(self) -> Self {
        if self.m != 0.0 && (self.e > 1 || (self.e == 1 && self.m.abs() > 0.5)) {
            Self {
                m: if self.m > 0.0 { 0.5 } else { -0.5 },
                e: 1,
            }
        } else {
            self
        }
    }

    #[inline]
    pub(crate) fn to_f64(self) -> f64 {
        if self.m == 0.0 {
            0.0
        } else {
            libm::ldexp(self.m, self.e)
        }
    }
}

pub(crate) fn scaled_sum3(a: ScaledF64, b: ScaledF64, c: ScaledF64) -> ScaledF64 {
    let mut terms = [a, b, c];
    let key = |t: ScaledF64| if t.m == 0.0 { i32::MIN } else { t.e };
    if key(terms[0]) < key(terms[1]) {
        terms.swap(0, 1);
    }
    if key(terms[1]) < key(terms[2]) {
        terms.swap(1, 2);
    }
    if key(terms[0]) < key(terms[1]) {
        terms.swap(0, 1);
    }
    terms[0].add(terms[1]).add(terms[2])
}

pub(crate) fn scaled_dot(a: [ScaledF64; 3], b: [ScaledF64; 3]) -> ScaledF64 {
    scaled_sum3(a[0].mul(b[0]), a[1].mul(b[1]), a[2].mul(b[2]))
}

pub(crate) fn scaled_cross(a: [ScaledF64; 3], b: [ScaledF64; 3]) -> [ScaledF64; 3] {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

pub(crate) fn scaled_norm_2(a: ScaledF64, b: ScaledF64) -> ScaledF64 {
    let max_e = match (a.m != 0.0, b.m != 0.0) {
        (true, true) => a.e.max(b.e),
        (true, false) => a.e,
        (false, true) => b.e,
        (false, false) => return ScaledF64::ZERO,
    };
    let x = if a.m != 0.0 {
        libm::ldexp(a.m, a.e - max_e)
    } else {
        0.0
    };
    let y = if b.m != 0.0 {
        libm::ldexp(b.m, b.e - max_e)
    } else {
        0.0
    };
    let norm = (x * x + y * y).sqrt();
    let (nm, ne) = libm::frexp(norm);
    ScaledF64 {
        m: nm,
        e: max_e + ne,
    }
}

pub(crate) fn scaled_norm_3(v: [ScaledF64; 3]) -> ScaledF64 {
    let mut max_e = i32::MIN;
    for c in v {
        if c.m != 0.0 && c.e > max_e {
            max_e = c.e;
        }
    }
    if max_e == i32::MIN {
        return ScaledF64::ZERO;
    }
    let scale = |c: ScaledF64| {
        if c.m != 0.0 {
            libm::ldexp(c.m, c.e - max_e)
        } else {
            0.0
        }
    };
    let s = [scale(v[0]), scale(v[1]), scale(v[2])];
    let norm = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
    let (nm, ne) = libm::frexp(norm);
    ScaledF64 {
        m: nm,
        e: max_e + ne,
    }
}

pub(crate) fn scaled_vhat_s(v: [ScaledF64; 3]) -> Option<[ScaledF64; 3]> {
    let norm = scaled_norm_3(v);
    if norm.m == 0.0 {
        return None;
    }
    Some([v[0].div(norm), v[1].div(norm), v[2].div(norm)])
}

pub(crate) fn scaled_vhat_f64(v: [ScaledF64; 3]) -> Option<[f64; 3]> {
    let unit = scaled_vhat_s(v)?.map(ScaledF64::to_f64);
    if unit == [0.0; 3] || !unit.iter().all(|x| x.is_finite()) {
        None
    } else {
        Some(unit)
    }
}

pub(crate) fn scaled_mxv(m: &Mat3, v: [ScaledF64; 3]) -> [ScaledF64; 3] {
    [
        scaled_dot(ScaledF64::from_vec3(m[0]), v),
        scaled_dot(ScaledF64::from_vec3(m[1]), v),
        scaled_dot(ScaledF64::from_vec3(m[2]), v),
    ]
}

pub(crate) fn scaled_mtxv(m: &Mat3, v: [ScaledF64; 3]) -> [ScaledF64; 3] {
    [
        scaled_dot(ScaledF64::from_vec3([m[0][0], m[1][0], m[2][0]]), v),
        scaled_dot(ScaledF64::from_vec3([m[0][1], m[1][1], m[2][1]]), v),
        scaled_dot(ScaledF64::from_vec3([m[0][2], m[1][2], m[2][2]]), v),
    ]
}

pub(crate) fn scaled_atan2(y: ScaledF64, x: ScaledF64) -> f64 {
    if y.m == 0.0 && x.m == 0.0 {
        return 0.0;
    }
    if y.m == 0.0 {
        return if x.m >= 0.0 { 0.0 } else { cspice_pi() };
    }
    if x.m == 0.0 {
        return if y.m > 0.0 {
            cspice_halfpi()
        } else {
            -cspice_halfpi()
        };
    }
    let diff = y.e - x.e;
    if diff < -60 {
        if x.m > 0.0 {
            return y.div(x).to_f64();
        }
        return if y.m > 0.0 { cspice_pi() } else { -cspice_pi() };
    }
    if diff > 60 {
        return if y.m > 0.0 {
            cspice_halfpi()
        } else {
            -cspice_halfpi()
        };
    }
    let max_e = y.e.max(x.e);
    libm::atan2(libm::ldexp(y.m, y.e - max_e), libm::ldexp(x.m, x.e - max_e))
}

pub(crate) fn scaled_reclat(v: [ScaledF64; 3]) -> (ScaledF64, f64, f64) {
    let radius = scaled_norm_3(v);
    if radius.m == 0.0 {
        return (ScaledF64::ZERO, 0.0, 0.0);
    }
    let xy = scaled_norm_2(v[0], v[1]);
    let lat = scaled_atan2(v[2], xy);
    let lon = scaled_atan2(v[1], v[0]);
    (radius, lon, lat)
}

pub(crate) fn scaled_recazl_cw_up(nwu: [ScaledF64; 3]) -> (ScaledF64, f64, f64) {
    let (range, mut ra, el) = scaled_reclat(nwu);
    let twopi = cspice_twopi();
    if ra < 0.0 {
        ra += twopi;
    }
    let az = if ra > 0.0 { (twopi - ra).max(0.0) } else { ra };
    (range, az, el)
}

pub(crate) fn scaled_vsep(v1: [ScaledF64; 3], v2: [ScaledF64; 3]) -> f64 {
    let Some(u1) = scaled_vhat_s(v1) else {
        return 0.0;
    };
    let Some(u2) = scaled_vhat_s(v2) else {
        return 0.0;
    };
    let dp = scaled_dot(u1, u2);
    if dp.m > 0.0 {
        let diff = [u1[0].sub(u2[0]), u1[1].sub(u2[1]), u1[2].sub(u2[2])];
        let d = scaled_norm_3(diff);
        if d.m == 0.0 {
            0.0
        } else if d.e < -26 {
            d.to_f64()
        } else {
            libm::asin(d.half().to_f64().min(1.0)) * 2.0
        }
    } else if dp.m < 0.0 {
        let sum = [u1[0].add(u2[0]), u1[1].add(u2[1]), u1[2].add(u2[2])];
        let d = scaled_norm_3(sum);
        let rem = if d.m == 0.0 {
            0.0
        } else if d.e < -26 {
            d.to_f64()
        } else {
            libm::asin(d.half().to_f64().min(1.0)) * 2.0
        };
        cspice_pi() - rem
    } else {
        cspice_pi() / 2.0
    }
}

pub(crate) fn scaled_twovec_up_north(normal: [ScaledF64; 3]) -> Option<Mat3> {
    let up_s = scaled_vhat_s(normal)?;
    let z_s = [ScaledF64::ZERO, ScaledF64::ZERO, ScaledF64::ONE];
    let west_s = scaled_vhat_s(scaled_cross(up_s, z_s))?;
    let north_s = scaled_vhat_s(scaled_cross(west_s, up_s))?;
    let up = up_s.map(ScaledF64::to_f64);
    let west = west_s.map(ScaledF64::to_f64);
    let north = north_s.map(ScaledF64::to_f64);
    if north == [0.0; 3] || west == [0.0; 3] || up == [0.0; 3] {
        return None;
    }
    Some([north, west, up])
}

/// SPICELIB `MXV(m, v)`: `m * v`.
#[inline]
pub(crate) fn mxv(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    let mut ok = spicelib_range_ok(None, &v, &[]);
    for i in 0..3 {
        let p0 = m[i][0] * v[0];
        let p1 = m[i][1] * v[1];
        let p2 = m[i][2] * v[2];
        let s01 = p0 + p1;
        let sum = s01 + p2;
        out[i] = sum;
        if ok
            && !spicelib_range_ok(
                None,
                &[m[i][0], m[i][1], m[i][2], s01, sum],
                &[
                    (m[i][0] != 0.0 && v[0] != 0.0, p0),
                    (m[i][1] != 0.0 && v[1] != 0.0, p1),
                    (m[i][2] != 0.0 && v[2] != 0.0, p2),
                ],
            )
        {
            ok = false;
        }
    }
    if ok || !v.iter().all(|x| x.is_finite()) || !m.iter().flatten().all(|x| x.is_finite()) {
        return out;
    }
    scaled_mxv(m, ScaledF64::from_vec3(v)).map(ScaledF64::to_f64)
}

/// SPICELIB `MTXV(m, v)`: `transpose(m) * v`.
#[inline]
pub(crate) fn mtxv(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    let mut ok = spicelib_range_ok(None, &v, &[]);
    for i in 0..3 {
        let p0 = m[0][i] * v[0];
        let p1 = m[1][i] * v[1];
        let p2 = m[2][i] * v[2];
        let s01 = p0 + p1;
        let sum = s01 + p2;
        out[i] = sum;
        if ok
            && !spicelib_range_ok(
                None,
                &[m[0][i], m[1][i], m[2][i], s01, sum],
                &[
                    (m[0][i] != 0.0 && v[0] != 0.0, p0),
                    (m[1][i] != 0.0 && v[1] != 0.0, p1),
                    (m[2][i] != 0.0 && v[2] != 0.0, p2),
                ],
            )
        {
            ok = false;
        }
    }
    if ok || !v.iter().all(|x| x.is_finite()) || !m.iter().flatten().all(|x| x.is_finite()) {
        return out;
    }
    scaled_mtxv(m, ScaledF64::from_vec3(v)).map(ScaledF64::to_f64)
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
pub(crate) fn vnorm(v: [f64; 3]) -> f64 {
    let vmax = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if vmax == 0.0 {
        return 0.0;
    }
    let d0 = v[0] / vmax;
    let d1 = v[1] / vmax;
    let d2 = v[2] / vmax;
    let s0 = d0 * d0;
    let s1 = d1 * d1;
    let s2 = d2 * d2;
    let mag = vmax * (s0 + s1 + s2).sqrt();
    if spicelib_range_ok(
        None,
        &v,
        &[
            (true, vmax),
            (v[0] != 0.0, d0),
            (v[1] != 0.0, d1),
            (v[2] != 0.0, d2),
            (v[0] != 0.0, s0),
            (v[1] != 0.0, s1),
            (v[2] != 0.0, s2),
            (true, mag),
        ],
    ) || !v.iter().all(|x| x.is_finite())
    {
        return mag;
    }
    scaled_norm_3(ScaledF64::from_vec3(v)).to_f64()
}

/// SPICELIB `VDIST`: Euclidean distance between two 3-vectors.
#[inline]
pub(crate) fn vdist(v1: [f64; 3], v2: [f64; 3]) -> f64 {
    let diff = [v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]];
    if spicelib_range_ok(
        None,
        &[
            v1[0], v1[1], v1[2], v2[0], v2[1], v2[2], diff[0], diff[1], diff[2],
        ],
        &[],
    ) || !v1.iter().all(|x| x.is_finite())
        || !v2.iter().all(|x| x.is_finite())
    {
        return vnorm(diff);
    }
    let a = ScaledF64::from_vec3(v1);
    let b = ScaledF64::from_vec3(v2);
    scaled_norm_3([a[0].sub(b[0]), a[1].sub(b[1]), a[2].sub(b[2])]).to_f64()
}

/// SPICELIB `VDOT`.
#[inline]
pub(crate) fn vdot(a: [f64; 3], b: [f64; 3]) -> f64 {
    let p0 = a[0] * b[0];
    let p1 = a[1] * b[1];
    let p2 = a[2] * b[2];
    let s01 = p0 + p1;
    let sum = s01 + p2;
    if spicelib_range_ok(
        None,
        &[a[0], a[1], a[2], b[0], b[1], b[2], s01, sum],
        &[
            (a[0] != 0.0 && b[0] != 0.0, p0),
            (a[1] != 0.0 && b[1] != 0.0, p1),
            (a[2] != 0.0 && b[2] != 0.0, p2),
        ],
    ) || !a.iter().all(|x| x.is_finite())
        || !b.iter().all(|x| x.is_finite())
    {
        return sum;
    }
    scaled_dot(ScaledF64::from_vec3(a), ScaledF64::from_vec3(b)).to_f64()
}

/// SPICELIB `VCRSS`.
#[inline]
pub(crate) fn vcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let p0a = a[1] * b[2];
    let p0b = a[2] * b[1];
    let p1a = a[2] * b[0];
    let p1b = a[0] * b[2];
    let p2a = a[0] * b[1];
    let p2b = a[1] * b[0];
    let out = [p0a - p0b, p1a - p1b, p2a - p2b];
    if spicelib_range_ok(
        None,
        &[a[0], a[1], a[2], b[0], b[1], b[2], out[0], out[1], out[2]],
        &[
            (a[1] != 0.0 && b[2] != 0.0, p0a),
            (a[2] != 0.0 && b[1] != 0.0, p0b),
            (a[2] != 0.0 && b[0] != 0.0, p1a),
            (a[0] != 0.0 && b[2] != 0.0, p1b),
            (a[0] != 0.0 && b[1] != 0.0, p2a),
            (a[1] != 0.0 && b[0] != 0.0, p2b),
        ],
    ) || !a.iter().all(|x| x.is_finite())
        || !b.iter().all(|x| x.is_finite())
    {
        return out;
    }
    scaled_cross(ScaledF64::from_vec3(a), ScaledF64::from_vec3(b)).map(ScaledF64::to_f64)
}

/// SPICELIB `UNORM`: unit vector and norm, returning `([0; 3], 0.0)` for zero.
pub(crate) fn unorm(v: [f64; 3]) -> ([f64; 3], f64) {
    if !v.iter().all(|x| x.is_finite()) {
        return ([0.0; 3], 0.0);
    }
    let vmax = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if vmax == 0.0 {
        return ([0.0; 3], 0.0);
    }
    let d0 = v[0] / vmax;
    let d1 = v[1] / vmax;
    let d2 = v[2] / vmax;
    let s0 = d0 * d0;
    let s1 = d1 * d1;
    let s2 = d2 * d2;
    let mag = vmax * (s0 + s1 + s2).sqrt();
    let u = [v[0] / mag, v[1] / mag, v[2] / mag];
    if spicelib_range_ok(
        None,
        &v,
        &[
            (true, vmax),
            (v[0] != 0.0, d0),
            (v[1] != 0.0, d1),
            (v[2] != 0.0, d2),
            (v[0] != 0.0, s0),
            (v[1] != 0.0, s1),
            (v[2] != 0.0, s2),
            (true, mag),
            (v[0] != 0.0, u[0]),
            (v[1] != 0.0, u[1]),
            (v[2] != 0.0, u[2]),
        ],
    ) {
        return (u, mag);
    }
    let v_s = ScaledF64::from_vec3(v);
    let mag_s = scaled_norm_3(v_s);
    if mag_s.m == 0.0 {
        return ([0.0; 3], 0.0);
    }
    let u_scaled = [
        v_s[0].div(mag_s).to_f64(),
        v_s[1].div(mag_s).to_f64(),
        v_s[2].div(mag_s).to_f64(),
    ];
    (u_scaled, mag_s.to_f64())
}

/// SPICELIB `VHAT`: unit vector in direction of `v`, or `[0; 3]` if zero.
#[inline]
pub(crate) fn vhat(v: [f64; 3]) -> [f64; 3] {
    unorm(v).0
}

/// SPICELIB `UCRSS`: overflow-safe unit cross product `v1 x v2`.
pub(crate) fn ucrss(v1: [f64; 3], v2: [f64; 3]) -> [f64; 3] {
    if !v1.iter().all(|x| x.is_finite()) || !v2.iter().all(|x| x.is_finite()) {
        return [0.0; 3];
    }
    let maxv1 = v1[0].abs().max(v1[1].abs()).max(v1[2].abs());
    let maxv2 = v2[0].abs().max(v2[1].abs()).max(v2[2].abs());
    if maxv1 == 0.0 || maxv2 == 0.0 {
        return [0.0; 3];
    }
    let tv1 = [v1[0] / maxv1, v1[1] / maxv1, v1[2] / maxv1];
    let tv2 = [v2[0] / maxv2, v2[1] / maxv2, v2[2] / maxv2];
    let p0a = tv1[1] * tv2[2];
    let p0b = tv1[2] * tv2[1];
    let p1a = tv1[2] * tv2[0];
    let p1b = tv1[0] * tv2[2];
    let p2a = tv1[0] * tv2[1];
    let p2b = tv1[1] * tv2[0];
    let cross = [p0a - p0b, p1a - p1b, p2a - p2b];
    let cmag = vnorm(cross);
    let unit = if cmag > 0.0 {
        [cross[0] / cmag, cross[1] / cmag, cross[2] / cmag]
    } else {
        [0.0; 3]
    };
    if spicelib_range_ok(
        None,
        &[
            v1[0], v1[1], v1[2], v2[0], v2[1], v2[2], cross[0], cross[1], cross[2], cmag,
        ],
        &[
            (true, maxv1),
            (true, maxv2),
            (v1[0] != 0.0, tv1[0]),
            (v1[1] != 0.0, tv1[1]),
            (v1[2] != 0.0, tv1[2]),
            (v2[0] != 0.0, tv2[0]),
            (v2[1] != 0.0, tv2[1]),
            (v2[2] != 0.0, tv2[2]),
            (tv1[1] != 0.0 && tv2[2] != 0.0, p0a),
            (tv1[2] != 0.0 && tv2[1] != 0.0, p0b),
            (tv1[2] != 0.0 && tv2[0] != 0.0, p1a),
            (tv1[0] != 0.0 && tv2[2] != 0.0, p1b),
            (tv1[0] != 0.0 && tv2[1] != 0.0, p2a),
            (tv1[1] != 0.0 && tv2[0] != 0.0, p2b),
            (cross[0] != 0.0, unit[0]),
            (cross[1] != 0.0, unit[1]),
            (cross[2] != 0.0, unit[2]),
        ],
    ) {
        return unit;
    }
    scaled_vhat_f64(scaled_cross(
        ScaledF64::from_vec3(v1),
        ScaledF64::from_vec3(v2),
    ))
    .unwrap_or([0.0; 3])
}

/// SPICELIB `VPROJ`: projection of `a` onto `b`.
pub(crate) fn vproj(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    if !a.iter().all(|x| x.is_finite()) || !b.iter().all(|x| x.is_finite()) {
        return [0.0; 3];
    }
    let biga = a[0].abs().max(a[1].abs()).max(a[2].abs());
    let bigb = b[0].abs().max(b[1].abs()).max(b[2].abs());
    if biga == 0.0 || bigb == 0.0 {
        return [0.0; 3];
    }
    let r = [b[0] / bigb, b[1] / bigb, b[2] / bigb];
    let t = [a[0] / biga, a[1] / biga, a[2] / biga];
    let tr0 = t[0] * r[0];
    let tr1 = t[1] * r[1];
    let tr2 = t[2] * r[2];
    let tr01 = tr0 + tr1;
    let tr = tr01 + tr2;
    let rr0 = r[0] * r[0];
    let rr1 = r[1] * r[1];
    let rr2 = r[2] * r[2];
    let rr = rr0 + rr1 + rr2;
    let num = tr * biga;
    let scale = num / rr;
    let out = [scale * r[0], scale * r[1], scale * r[2]];
    if spicelib_range_ok(
        None,
        &[a[0], a[1], a[2], b[0], b[1], b[2], tr01, tr],
        &[
            (true, biga),
            (true, bigb),
            (b[0] != 0.0, r[0]),
            (b[1] != 0.0, r[1]),
            (b[2] != 0.0, r[2]),
            (a[0] != 0.0, t[0]),
            (a[1] != 0.0, t[1]),
            (a[2] != 0.0, t[2]),
            (t[0] != 0.0 && r[0] != 0.0, tr0),
            (t[1] != 0.0 && r[1] != 0.0, tr1),
            (t[2] != 0.0 && r[2] != 0.0, tr2),
            (b[0] != 0.0, rr0),
            (b[1] != 0.0, rr1),
            (b[2] != 0.0, rr2),
            (true, rr),
            (tr != 0.0, num),
            (tr != 0.0, scale),
            (scale != 0.0 && r[0] != 0.0, out[0]),
            (scale != 0.0 && r[1] != 0.0, out[1]),
            (scale != 0.0 && r[2] != 0.0, out[2]),
        ],
    ) {
        return out;
    }
    let a_s = ScaledF64::from_vec3(a);
    let b_s = ScaledF64::from_vec3(b);
    let s = scaled_dot(a_s, b_s).div(scaled_dot(b_s, b_s));
    [
        s.mul(b_s[0]).to_f64(),
        s.mul(b_s[1]).to_f64(),
        s.mul(b_s[2]).to_f64(),
    ]
}

/// SPICELIB `VPERP`: component of `a` perpendicular to `b`.
pub(crate) fn vperp(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    if !a.iter().all(|x| x.is_finite()) || !b.iter().all(|x| x.is_finite()) {
        return [0.0; 3];
    }
    let biga = a[0].abs().max(a[1].abs()).max(a[2].abs());
    let bigb = b[0].abs().max(b[1].abs()).max(b[2].abs());
    if biga == 0.0 {
        return [0.0; 3];
    }
    if bigb == 0.0 {
        return a;
    }
    let t = [a[0] / biga, a[1] / biga, a[2] / biga];
    let r = [b[0] / bigb, b[1] / bigb, b[2] / bigb];
    let v = vproj(t, r);
    let d = [t[0] - v[0], t[1] - v[1], t[2] - v[2]];
    let out = [biga * d[0], biga * d[1], biga * d[2]];
    if spicelib_range_ok(
        None,
        &[
            a[0], a[1], a[2], b[0], b[1], b[2], v[0], v[1], v[2], d[0], d[1], d[2],
        ],
        &[
            (true, biga),
            (true, bigb),
            (a[0] != 0.0, t[0]),
            (a[1] != 0.0, t[1]),
            (a[2] != 0.0, t[2]),
            (b[0] != 0.0, r[0]),
            (b[1] != 0.0, r[1]),
            (b[2] != 0.0, r[2]),
            (d[0] != 0.0, out[0]),
            (d[1] != 0.0, out[1]),
            (d[2] != 0.0, out[2]),
        ],
    ) {
        return out;
    }
    let a_s = ScaledF64::from_vec3(a);
    let b_s = ScaledF64::from_vec3(b);
    let s = scaled_dot(a_s, b_s).div(scaled_dot(b_s, b_s));
    [
        a_s[0].sub(s.mul(b_s[0])).to_f64(),
        a_s[1].sub(s.mul(b_s[1])).to_f64(),
        a_s[2].sub(s.mul(b_s[2])).to_f64(),
    ]
}

/// SPICELIB `VSEP`: angular separation between two 3-vectors in radians `[0, pi]`.
pub(crate) fn vsep(v1: [f64; 3], v2: [f64; 3]) -> f64 {
    if !v1.iter().all(|x| x.is_finite()) || !v2.iter().all(|x| x.is_finite()) {
        return 0.0;
    }
    if v1 == [0.0; 3] || v2 == [0.0; 3] {
        return 0.0;
    }
    let (u1, m1) = unorm(v1);
    let (u2, m2) = unorm(v2);
    let p0 = u1[0] * u2[0];
    let p1 = u1[1] * u2[1];
    let p2 = u1[2] * u2[2];
    let s01 = p0 + p1;
    let dp = s01 + p2;
    let base_ok = spicelib_range_ok(
        None,
        &[v1[0], v1[1], v1[2], v2[0], v2[1], v2[2], s01, dp],
        &[
            (true, m1),
            (true, m2),
            (v1[0] != 0.0, u1[0]),
            (v1[1] != 0.0, u1[1]),
            (v1[2] != 0.0, u1[2]),
            (v2[0] != 0.0, u2[0]),
            (v2[1] != 0.0, u2[1]),
            (v2[2] != 0.0, u2[2]),
            (u1[0] != 0.0 && u2[0] != 0.0, p0),
            (u1[1] != 0.0 && u2[1] != 0.0, p1),
            (u1[2] != 0.0 && u2[2] != 0.0, p2),
        ],
    );
    if base_ok {
        if dp > 0.0 {
            let diff = [u1[0] - u2[0], u1[1] - u2[1], u1[2] - u2[2]];
            let d = vnorm(diff);
            let half_d = d * 0.5;
            if spicelib_range_ok(None, &[diff[0], diff[1], diff[2], d], &[(d != 0.0, half_d)])
                && half_d <= 1.0
            {
                return libm::asin(half_d) * 2.0;
            }
        } else if dp < 0.0 {
            let sum = [u1[0] + u2[0], u1[1] + u2[1], u1[2] + u2[2]];
            let d = vnorm(sum);
            let half_d = d * 0.5;
            if spicelib_range_ok(None, &[sum[0], sum[1], sum[2], d], &[(d != 0.0, half_d)])
                && half_d <= 1.0
            {
                return cspice_pi() - libm::asin(half_d) * 2.0;
            }
        } else {
            return cspice_pi() / 2.0;
        }
    }
    scaled_vsep(ScaledF64::from_vec3(v1), ScaledF64::from_vec3(v2))
}

/// SPICELIB `BRCKTD`: bracket `number` within `[min(end1, end2), max(end1, end2)]`.
#[inline]
pub(crate) fn brcktd(number: f64, end1: f64, end2: f64) -> f64 {
    if end1 < end2 {
        if number < end1 {
            end1
        } else if number > end2 {
            end2
        } else {
            number
        }
    } else if number < end2 {
        end2
    } else if number > end1 {
        end1
    } else {
        number
    }
}

/// SPICELIB `RECLAT`: convert rectangular `[x, y, z]` to `(radius, lon_rad, lat_rad)`.
pub(crate) fn reclat(rect: [f64; 3]) -> (f64, f64, f64) {
    let big = rect[0].abs().max(rect[1].abs()).max(rect[2].abs());
    if big == 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let x = rect[0] / big;
    let y = rect[1] / big;
    let z = rect[2] / big;
    let x2 = x * x;
    let y2 = y * y;
    let z2 = z * z;
    let xy2 = x2 + y2;
    let radius = big * (xy2 + z2).sqrt();
    if spicelib_range_ok(
        None,
        &[rect[0], rect[1], rect[2], xy2],
        &[
            (true, big),
            (rect[0] != 0.0, x),
            (rect[1] != 0.0, y),
            (rect[2] != 0.0, z),
            (rect[0] != 0.0, x2),
            (rect[1] != 0.0, y2),
            (rect[2] != 0.0, z2),
            (true, radius),
        ],
    ) || !rect.iter().all(|v| v.is_finite())
    {
        let lat = libm::atan2(z, xy2.sqrt());
        let lon = if rect[0] == 0.0 && rect[1] == 0.0 {
            0.0
        } else {
            libm::atan2(rect[1], rect[0])
        };
        return (radius, lon, lat);
    }
    let (r_s, lon, lat) = scaled_reclat(ScaledF64::from_vec3(rect));
    (r_s.to_f64(), lon, lat)
}

/// SPICELIB `LATREC`: convert `(radius, lon_rad, lat_rad)` to rectangular `[x, y, z]`.
#[inline]
pub(crate) fn latrec(radius: f64, lon_rad: f64, lat_rad: f64) -> [f64; 3] {
    let clon = libm::cos(lon_rad);
    let slon = libm::sin(lon_rad);
    let clat = libm::cos(lat_rad);
    let slat = libm::sin(lat_rad);
    let rc = radius * clon;
    let rs = radius * slon;
    let x = rc * clat;
    let y = rs * clat;
    let z = radius * slat;
    if spicelib_range_ok(
        None,
        &[radius, clon, slon, clat, slat],
        &[
            (radius != 0.0 && clon != 0.0, rc),
            (radius != 0.0 && slon != 0.0, rs),
            (radius != 0.0 && clon != 0.0 && clat != 0.0, x),
            (radius != 0.0 && slon != 0.0 && clat != 0.0, y),
            (radius != 0.0 && slat != 0.0, z),
        ],
    ) || !radius.is_finite()
        || !lon_rad.is_finite()
        || !lat_rad.is_finite()
    {
        return [x, y, z];
    }
    let r_s = ScaledF64::from_f64(radius);
    let clat_s = ScaledF64::from_f64(clat);
    [
        r_s.mul_f64(clon).mul(clat_s).to_f64(),
        r_s.mul_f64(slon).mul(clat_s).to_f64(),
        r_s.mul_f64(slat).to_f64(),
    ]
}

/// SPICELIB `TWOVEC(normal, 3, [0, 0, 1], 1)`: rotation matrix from body-fixed
/// to local North-West-Up topocentric frame (`+X = North`, `+Y = West`, `+Z = Up`),
/// matching CSPICE `AZLCPO`.
pub(crate) fn twovec_up_north(normal: [f64; 3]) -> Option<Mat3> {
    if !normal.iter().all(|x| x.is_finite()) {
        return None;
    }
    if !spicelib_range_ok(None, &normal, &[]) {
        return scaled_twovec_up_north(ScaledF64::from_vec3(normal));
    }
    let z = [0.0, 0.0, 1.0];
    let up = vhat(normal);
    let west = ucrss(normal, z);
    let north = ucrss(west, normal);
    if north == [0.0; 3] || west == [0.0; 3] || up == [0.0; 3] {
        return None;
    }
    Some([north, west, up])
}

/// SPICELIB `RECAZL(lhsta, azccw = false, elplsz = true)`:
/// convert local North-West-Up vector to `(range, az_rad, el_rad)` where
/// azimuth is clockwise from North on `[0, 2*pi)` and elevation is positive up
/// on `[-pi/2, pi/2]`.
pub(crate) fn recazl_cw_up(nwu: [f64; 3]) -> (f64, f64, f64) {
    let (range, mut ra, el) = reclat(nwu);
    let twopi = cspice_twopi();
    if ra < 0.0 {
        ra += twopi;
    }
    let az = if ra > 0.0 { (twopi - ra).max(0.0) } else { ra };
    (range, az, el)
}
