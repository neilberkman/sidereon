//! Reference arithmetic for the Lawson–Hanson non-negative least-squares solver.

use super::{
    copysign_lapack, ddot, dger, dlapy2, dnrm2, dscal, row_major_to_col_major, DLAMCH_E, DLAMCH_P,
    DLAMCH_S,
};
use crate::lsq_linear::{numerical, LinearLeastSquaresError as Error};
use crate::portable::f64_max;
use crate::trf::exact_dot;

// Reference BLAS and LAPACK use contraction. The arithmetic between their
// calls follows the expression order in SciPy's Lawson–Hanson implementation.
pub(crate) fn lawson_hanson(
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    limit: usize,
) -> Result<(Vec<f64>, f64, usize), Error> {
    if m == 0 {
        return Ok((vec![0.0; n], 0.0, 0));
    }
    if n == 0 {
        let norm = ddot::<true>(m, b, 1, b, 1).sqrt();
        let norm = if norm.is_finite() {
            norm
        } else {
            dnrm2::<true>(m, b, 1)
        };
        return if norm.is_finite() {
            Ok((Vec::new(), norm, 0))
        } else {
            Err(numerical("residual norm"))
        };
    }
    let mut fit = Factor {
        a: row_major_to_col_major(m, n, a),
        b: b.to_vec(),
        m,
        n,
        order: (0..n).collect(),
        rank: 0,
        z: vec![0.0; m],
        x: vec![0.0; n],
    };
    let factorizations = fit.solve(limit)?;
    let rnorm = dnrm2::<true>(m - fit.rank, &fit.b[fit.rank..], 1);
    if rnorm.is_finite() && fit.x.iter().all(|x| x.is_finite()) {
        Ok((fit.x, rnorm, factorizations))
    } else {
        Err(numerical("non-negative solution"))
    }
}

struct Factor {
    a: Vec<f64>,
    b: Vec<f64>,
    m: usize,
    n: usize,
    order: Vec<usize>,
    rank: usize,
    z: Vec<f64>,
    x: Vec<f64>,
}

impl Factor {
    fn solve(&mut self, limit: usize) -> Result<usize, Error> {
        let mut dual = vec![0.0; self.n];
        let mut iterations = 0;
        let mut factorizations = 0;
        while self.rank < self.m.min(self.n) {
            let row = self.rank;
            for &j in &self.order[row..] {
                let col = &self.a[j * self.m + row..(j + 1) * self.m];
                let rhs = &self.b[row..];
                let value = ddot::<true>(rhs.len(), col, 1, rhs, 1);
                // A positive dual can overflow and still be a usable pivot.
                // Recompute the sign in the presence of large cancelling terms.
                dual[j] = if value.is_finite() {
                    value
                } else if col.iter().chain(rhs).all(|x| x.is_finite()) {
                    exact_dot(col.iter().copied().zip(rhs.iter().copied()))
                } else {
                    return Err(numerical("dual vector"));
                };
            }
            if !self.enter(&mut dual)? {
                break;
            }
            factorizations += 1;
            self.triangular_solve();
            loop {
                iterations += 1;
                if iterations >= limit {
                    return Err(Error::IterationLimit { limit });
                }
                if !self.z[..self.rank].iter().all(|x| x.is_finite()) {
                    return Err(numerical("triangular solve"));
                }
                let mut alpha = 2.0;
                let mut leave = 0;
                for (i, &j) in self.order[..self.rank].iter().enumerate() {
                    if self.z[i] <= 0.0 {
                        let t = -self.x[j] / (self.z[i] - self.x[j]);
                        if alpha > t {
                            (alpha, leave) = (t, i);
                        }
                    }
                }
                if alpha == 2.0 {
                    break;
                }
                for (i, &j) in self.order[..self.rank].iter().enumerate() {
                    self.x[j] += alpha * (self.z[i] - self.x[j]);
                }
                loop {
                    self.remove(leave);
                    factorizations += 1;
                    let Some(i) = self.order[..self.rank]
                        .iter()
                        .position(|&j| self.x[j] <= 0.0)
                    else {
                        break;
                    };
                    leave = i;
                }
                self.z.copy_from_slice(&self.b);
                self.triangular_solve();
            }
            for (i, &j) in self.order[..self.rank].iter().enumerate() {
                self.x[j] = self.z[i];
            }
        }
        Ok(factorizations)
    }

    fn enter(&mut self, dual: &mut [f64]) -> Result<bool, Error> {
        let r = self.rank;
        loop {
            let mut top = 0.0;
            let mut position = r;
            for (i, &j) in self.order.iter().enumerate().skip(r) {
                if dual[j] > top {
                    (top, position) = (dual[j], i);
                }
            }
            if top <= 0.0 {
                return Ok(false);
            }
            let j = self.order[position];
            let col = j * self.m;
            let mut pivot = self.a[col + r];
            let tau = reflector(&mut pivot, &mut self.a[col + r + 1..col + self.m]);
            if !pivot.is_finite() || !tau.is_finite() {
                return Err(numerical("Householder reflector"));
            }
            let norm = dnrm2::<true>(r, &self.a[col..], 1);
            let spacing = if norm > 0.0 {
                libm::nextafter(norm, 2.0 * norm) - norm
            } else {
                0.0
            };
            if pivot.abs() > 100.0 * spacing {
                self.z.copy_from_slice(&self.b);
                let mut v = self.a[col + r..col + self.m].to_vec();
                v[0] = 1.0;
                apply_reflector(&v, tau, &mut self.z[r..]);
                if !self.z[r..].iter().all(|x| x.is_finite()) {
                    return Err(numerical("Householder update"));
                }
                if self.z[r] / pivot > 0.0 {
                    self.b.copy_from_slice(&self.z);
                    self.order.swap(r, position);
                    self.rank += 1;
                    for &k in &self.order[self.rank..] {
                        let start = k * self.m + r;
                        let column = &mut self.a[start..(k + 1) * self.m];
                        apply_reflector(&v, tau, column);
                        if !column.iter().all(|x| x.is_finite()) {
                            return Err(numerical("Householder update"));
                        }
                    }
                    self.a[col + r] = pivot;
                    self.a[col + r + 1..col + self.m].fill(0.0);
                    return Ok(true);
                }
            }
            dual[j] = 0.0;
        }
    }

    fn triangular_solve(&mut self) {
        for i in (0..self.rank).rev() {
            let col = self.order[i] * self.m;
            self.z[i] /= self.a[col + i];
            for k in 0..i {
                self.z[k] -= self.a[col + k] * self.z[i];
            }
        }
    }

    fn remove(&mut self, at: usize) {
        let leaving = self.order[at];
        self.x[leaving] = 0.0;
        for row in at + 1..self.rank {
            let j = self.order[row];
            self.order[row - 1] = j;
            let i = j * self.m + row;
            let (c, s, r) = nonnegative_rotation(self.a[i - 1], self.a[i]);
            self.a[i - 1] = r;
            self.a[i] = 0.0;
            for k in (0..self.n).filter(|&k| k != j) {
                rotate(&mut self.a, k * self.m + row, c, s);
            }
            rotate(&mut self.b, row, c, s);
        }
        self.rank -= 1;
        self.order[self.rank] = leaving;
    }
}

fn rotate(v: &mut [f64], i: usize, c: f64, s: f64) {
    let a = v[i - 1];
    v[i - 1] = c * a + s * v[i];
    v[i] = -s * a + c * v[i];
}

/// DLARFGP, with a nonnegative leading element.
fn reflector(alpha: &mut f64, x: &mut [f64]) -> f64 {
    let n = x.len();
    let mut norm = dnrm2::<true>(n, x, 1);
    if norm <= DLAMCH_P * alpha.abs() {
        if *alpha >= 0.0 {
            return 0.0;
        }
        x.fill(0.0);
        *alpha = -*alpha;
        return 2.0;
    }
    let mut beta = copysign_lapack(dlapy2::<true>(*alpha, norm), *alpha);
    let small = DLAMCH_S / DLAMCH_E;
    let mut count = 0;
    while beta.abs() < small && count < 20 {
        dscal(n, small.recip(), x, 1);
        beta *= small.recip();
        *alpha *= small.recip();
        count += 1;
    }
    if count > 0 {
        norm = dnrm2::<true>(n, x, 1);
        beta = copysign_lapack(dlapy2::<true>(*alpha, norm), *alpha);
    }
    let saved = *alpha;
    *alpha += beta;
    let half_sum = if alpha.is_finite() {
        None
    } else {
        Some(0.5 * saved + 0.5 * beta)
    };
    let negative = beta < 0.0;
    let mut tau = if negative {
        beta = -beta;
        half_sum.map_or_else(|| -*alpha / beta, |sum| -2.0 * (sum / beta))
    } else {
        let ratio = half_sum.map_or_else(|| norm / *alpha, |sum| (0.5 * norm) / sum);
        let value = norm * ratio;
        *alpha = -value;
        value / beta
    };
    if tau.abs() <= small {
        tau = if saved >= 0.0 {
            0.0
        } else {
            x.fill(0.0);
            beta = -saved;
            2.0
        };
    } else {
        let reciprocal = if negative {
            half_sum.map_or_else(|| alpha.recip(), |sum| 0.5 / sum)
        } else {
            alpha.recip()
        };
        dscal(n, reciprocal, x, 1);
    }
    for _ in 0..count {
        beta *= small;
    }
    *alpha = beta;
    tau
}

/// DLARF on one column with a unit-stride reflector.
fn apply_reflector(v: &[f64], tau: f64, c: &mut [f64]) {
    if tau != 0.0 {
        let n = v.iter().rposition(|&x| x != 0.0).map_or(0, |i| i + 1);
        let product = ddot::<true>(n, v, 1, c, 1);
        dger::<true>(n, 1, -tau, v, 1, &[product], 1, c, n);
    }
}

/// DLARTGP, with a nonnegative radius.
fn nonnegative_rotation(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        return (copysign_lapack(1.0, f), 0.0, f.abs());
    }
    if f == 0.0 {
        return (0.0, copysign_lapack(1.0, g), g.abs());
    }
    let largest = f64_max(f.abs(), g.abs());
    let exponent = if largest >= libm::scalbn(1.0, 484) {
        -484
    } else if largest <= libm::scalbn(1.0, -484) {
        484
    } else {
        0
    };
    let (mut a, mut b) = (f, g);
    let mut scale = 0;
    if exponent != 0 {
        for _ in 0..20 {
            a = libm::scalbn(a, exponent);
            b = libm::scalbn(b, exponent);
            scale -= exponent;
            let size = f64_max(a.abs(), b.abs());
            if size > libm::scalbn(1.0, -484) && size < libm::scalbn(1.0, 484) {
                break;
            }
        }
    }
    let r = libm::fma(a, a, b * b).sqrt();
    (a / r, b / r, libm::scalbn(r, scale))
}
