//! Netlib 3.12.1 least squares for one right-hand side and m >= n.
//! In DGELSD the left reflectors and bidiagonal rotations act on the
//! residual itself. Forming U first changes the projection of a residual
//! nearly orthogonal to the design.

use super::{dgeqr2_step, dlarf1f_left, dlarfg, DLAMCH_E, DLAMCH_S};
use libm::fma;
use trust_region_least_squares::trf::HostNumerics;
use trust_region_least_squares::NetlibNumerics;

/// Column-major design, overwritten by the factorization.
pub(crate) fn lstsq(a: &mut [f64], mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    let lda = b.len();
    if n == 0
        || lda < n
        || a.len() != n.checked_mul(lda)?
        || !a.iter().chain(&b).all(|v| v.is_finite())
    {
        return None;
    }
    // DLALSD uses direct rotations through SMLSIZ. For larger systems
    // use the explicit thin SVD used by the dense TRF solver.
    if n > 25 {
        let rows: Vec<_> = (0..lda)
            .flat_map(|i| a[i..].iter().step_by(lda).copied())
            .collect();
        let (u, s, vt) = HostNumerics::svd(&NetlibNumerics, &rows, lda, n).ok()?;
        let mut projected = NetlibNumerics.fortran_matvec(&u, lda, n, &b, true).ok()??;
        let cutoff = s[0] * f64::EPSILON;
        for (v, sigma) in projected.iter_mut().zip(s) {
            *v = if sigma > cutoff { *v / sigma } else { 0.0 };
        }
        let x = NetlibNumerics
            .fortran_matvec(&vt, n, n, &projected, true)
            .ok()??;
        return x.iter().all(|v| v.is_finite()).then_some(x);
    }
    let mut tau = vec![0.0; n];
    let mut work = vec![0.0; lda];
    let mut m = lda;
    // ILAENV(6): a tall matrix first reduces to its triangular factor.
    if m >= (1.6 * n as f64) as usize {
        for i in 0..n {
            dgeqr2_step(i, m, n, a, lda, &mut tau, &mut work);
            let col = i * lda;
            dlarf1f_left(m - i, 1, &a[col + i..], tau[i], &mut b[i..], lda, &mut work);
            a[col + i + 1..col + n].fill(0.0);
        }
        m = n;
    }

    // DGEBD2 and Q^T b. Retain the right reflectors for P x.
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n - 1];
    let mut right = Vec::with_capacity(n - 1);
    for i in 0..n {
        dgeqr2_step(i, m, n, a, lda, &mut tau, &mut work);
        d[i] = a[i * lda + i];
        dlarf1f_left(
            m - i,
            1,
            &a[i * lda + i..],
            tau[i],
            &mut b[i..],
            lda,
            &mut work,
        );
        if i + 1 < n {
            let mut v: Vec<_> = (i + 1..n).map(|j| a[j * lda + i]).collect();
            e[i] = v[0];
            let t = dlarfg(v.len(), &mut e[i], &mut v[1..]);
            if t != 0.0 {
                // DLARF1F from the right, with an implicit leading one.
                for row in i + 1..m {
                    let mut w = 0.0;
                    for j in 1..v.len() {
                        w = fma(a[(i + 1 + j) * lda + row], v[j], w);
                    }
                    let first = (i + 1) * lda + row;
                    w += a[first];
                    a[first] = fma(-t, w, a[first]);
                    for j in 1..v.len() {
                        let cell = &mut a[first + j * lda];
                        *cell = fma(w, -t * v[j], *cell);
                    }
                }
            }
            right.push((t, v));
        }
    }
    b.truncate(n);
    let mut x = bidiagonal_solve(&mut d, &mut e, &mut b)?;
    for (i, (t, v)) in right.iter().enumerate().rev() {
        dlarf1f_left(v.len(), 1, v, *t, &mut x[i + 1..], n, &mut work);
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

// DLALSD scales the bidiagonal, applies the left rotations to b and
// multiplies by V in ascending singular-value order.
fn bidiagonal_solve(d: &mut [f64], e: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
    let n = d.len();
    let norm = d
        .iter()
        .chain(e.iter())
        .fold(0.0_f64, |a, v| a.max(v.abs()));
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    for value in d.iter_mut().chain(e.iter_mut()) {
        *value *= norm.recip();
    }
    let mut vt = vec![0.0; n * n];
    for i in 0..n {
        vt[i * n + i] = 1.0;
    }
    bidiagonal_qr(d, e, b, &mut vt)?;
    // DBDSQR makes the singular values positive, then sorts downwards.
    // DLASDQ sorts upwards. Keep both permutations for equal values.
    for i in 0..n {
        if d[i] < 0.0 {
            d[i] = -d[i];
            for column in vt.chunks_exact_mut(n) {
                column[i] = -column[i];
            }
        }
    }
    let mut order: Vec<_> = (0..n).collect();
    for end in (1..n).rev() {
        let mut k = 0;
        for j in 1..=end {
            if d[order[j]] <= d[order[k]] {
                k = j;
            }
        }
        order.swap(end, k);
    }
    for i in 0..n {
        let mut k = i;
        for j in i + 1..n {
            if d[order[j]] < d[order[k]] {
                k = j;
            }
        }
        order.swap(i, k);
    }
    let cutoff = f64::EPSILON * d[order[n - 1]];
    for i in 0..n {
        b[i] = if d[i] > cutoff {
            b[i] * d[i].recip()
        } else {
            0.0
        };
    }
    Some(
        vt.chunks_exact(n)
            .map(|col| {
                let mut sum = 0.0;
                for &i in &order {
                    sum = fma(col[i], b[i], sum);
                }
                sum * norm.recip()
            })
            .collect(),
    )
}

// Upper bidiagonal QR with one right-hand side. The indices of a
// backward sweep run from hi to lo with the left and right roles exchanged.
fn bidiagonal_qr(d: &mut [f64], e: &mut [f64], b: &mut [f64], vt: &mut [f64]) -> Option<()> {
    let n = d.len();
    let tol = DLAMCH_E * libm::pow(DLAMCH_E, -0.125).clamp(10.0, 100.0);
    let mut mu = d[0].abs();
    let mut smallest = mu;
    for i in 1..n {
        if mu == 0.0 {
            break;
        }
        mu = d[i].abs() * (mu / (mu + e[i - 1].abs()));
        smallest = smallest.min(mu);
    }
    let mut budget = 6 * n * n;
    let threshold = (tol * (smallest / (n as f64).sqrt())).max(budget as f64 * DLAMCH_S);
    let mut end = n;
    let mut previous = n..n;
    let mut forward = true;
    'blocks: while end > 1 {
        let hi = end - 1;
        let lo = (0..hi)
            .rev()
            .find(|&i| e[i].abs() <= threshold)
            .map_or(0, |i| i + 1);
        if lo == hi {
            end -= 1;
            continue;
        }
        if lo + 1 == hi {
            let (large, small, left, right) = svd2(d[lo], e[lo], d[hi]);
            d[lo] = large;
            d[hi] = small;
            left.apply_pair(b, lo, true);
            for col in vt.chunks_exact_mut(n) {
                right.apply_pair(col, lo, true);
            }
            end -= 2;
            continue;
        }
        if lo >= previous.end || hi < previous.start {
            forward = d[lo].abs() >= d[hi].abs();
        }
        let index = |j| if forward { lo + j } else { hi - j };
        let edge = |j| if forward { lo + j } else { hi - j - 1 };
        let count = hi - lo;
        let last = edge(count - 1);
        if e[last].abs() <= tol * d[index(count)].abs() {
            e[last] = 0.0;
            continue;
        }
        let start = d[index(0)];
        mu = start.abs();
        smallest = mu;
        let mut largest = mu;
        for j in 0..count {
            let k = edge(j);
            if e[k].abs() <= tol * mu {
                e[k] = 0.0;
                continue 'blocks;
            }
            let next = d[index(j + 1)].abs();
            mu = next * (mu / (mu + e[k].abs()));
            smallest = smallest.min(mu);
            largest = largest.max(next).max(e[k].abs());
        }
        previous = lo..end;
        budget = budget.checked_sub(count)?;
        let mut shift = 0.0;
        if n as f64 * tol * (smallest / largest) > DLAMCH_E.max(0.01 * tol) {
            let s = small_value(d[last], e[last], d[last + 1]);
            let ratio = s / start.abs();
            if ratio * ratio >= DLAMCH_E {
                shift = s;
            }
        }
        let mut f = if shift == 0.0 {
            start
        } else {
            (start.abs() - shift) * (start.signum() + shift / start)
        };
        let mut g = e[edge(0)];
        let mut prev = Rotation { c: 1.0, s: 0.0 };
        for j in 0..count {
            let i = index(j);
            let next = index(j + 1);
            let k = edge(j);
            let (r, radius) = givens(f, g);
            if j > 0 {
                e[edge(j - 1)] = if shift == 0.0 {
                    prev.s * radius
                } else {
                    radius
                };
            }
            if shift == 0.0 {
                f = prev.c * radius;
            } else {
                f = fma(r.c, d[i], r.s * e[k]);
                e[k] = fma(r.c, e[k], -r.s * d[i]);
            }
            let (l, diagonal) = givens(f, r.s * d[next]);
            d[i] = diagonal;
            d[next] *= r.c;
            if shift == 0.0 {
                f = d[next];
                prev = l;
                if j + 1 < count {
                    g = e[edge(j + 1)];
                } else {
                    d[next] = f * l.c;
                    f *= l.s;
                }
            } else {
                f = fma(l.c, e[k], l.s * d[next]);
                d[next] = fma(l.c, d[next], -l.s * e[k]);
                if j + 1 < count {
                    let off = &mut e[edge(j + 1)];
                    g = l.s * *off;
                    *off *= l.c;
                }
            }
            let (left, right) = if forward {
                (l, r)
            } else {
                (r.reverse(), l.reverse())
            };
            left.apply_pair(b, k, false);
            for col in vt.chunks_exact_mut(n) {
                right.apply_pair(col, k, false);
            }
        }
        e[last] = f;
    }
    Some(())
}

#[derive(Clone, Copy)]
struct Rotation {
    c: f64,
    s: f64,
}

impl Rotation {
    fn reverse(self) -> Self {
        Self {
            c: self.c,
            s: -self.s,
        }
    }

    // DROT and DLASR fuse different terms of the first component.
    fn apply_pair(self, x: &mut [f64], i: usize, drot: bool) {
        let (a, b) = (x[i], x[i + 1]);
        x[i] = if drot {
            fma(self.c, a, self.s * b)
        } else {
            fma(self.s, b, self.c * a)
        };
        x[i + 1] = fma(self.c, b, -self.s * a);
    }
}

// DLARTG
fn givens(f: f64, g: f64) -> (Rotation, f64) {
    if g == 0.0 {
        return (Rotation { c: 1.0, s: 0.0 }, f);
    }
    if f == 0.0 {
        return (
            Rotation {
                c: 0.0,
                s: g.signum(),
            },
            g.abs(),
        );
    }
    let scale = if f.abs().min(g.abs()) <= DLAMCH_S.sqrt()
        || f.abs().max(g.abs()) >= (0.5 / DLAMCH_S).sqrt()
    {
        f.abs().max(g.abs()).clamp(DLAMCH_S, DLAMCH_S.recip())
    } else {
        1.0
    };
    let (a, b) = (f / scale, g / scale);
    let r = fma(a, a, b * b).sqrt().copysign(f);
    (Rotation { c: a / r, s: b / r }, r * scale)
}

// DLAS2, smaller singular value only.
fn small_value(f: f64, g: f64, h: f64) -> f64 {
    let min = f.abs().min(h.abs());
    let max = f.abs().max(h.abs());
    if min == 0.0 {
        return 0.0;
    }
    let a = 1.0 + min / max;
    let t = (max - min) / max;
    if g.abs() < max {
        let u = g / max;
        min * (2.0 / (fma(u, u, a * a).sqrt() + fma(u, u, t * t).sqrt()))
    } else {
        let u = max / g.abs();
        if u == 0.0 {
            return min * max / g.abs();
        }
        let c = 1.0 / (fma(a * u, a * u, 1.0).sqrt() + fma(t * u, t * u, 1.0).sqrt());
        2.0 * (min * c * u)
    }
}

// DLASV2 on the final unreduced pair (g != 0).
fn svd2(f: f64, g: f64, h: f64) -> (f64, f64, Rotation, Rotation) {
    let swap = h.abs() > f.abs();
    let (a, b) = if swap { (h, f) } else { (f, h) };
    let (large, small, left, right) = if a.abs() / g.abs() < DLAMCH_E {
        let small = if b.abs() > 1.0 {
            a.abs() / (g.abs() / b.abs())
        } else {
            (a.abs() / g.abs()) * b.abs()
        };
        (
            g.abs(),
            small,
            Rotation { c: 1.0, s: b / g },
            Rotation { c: a / g, s: 1.0 },
        )
    } else {
        let delta = a.abs() - b.abs();
        let l = delta / a.abs();
        let m = g / a;
        let t = 2.0 - l;
        let s = fma(t, t, m * m).sqrt();
        let r = if l == 0.0 {
            m.abs()
        } else {
            fma(l, l, m * m).sqrt()
        };
        let k = 0.5 * (s + r);
        let t = if m * m != 0.0 {
            (m / (s + t) + m / (r + l)) * (1.0 + k)
        } else if l == 0.0 {
            2.0 * a.signum() * g.signum()
        } else {
            g / delta.copysign(a) + m / t
        };
        let length = fma(t, t, 4.0).sqrt();
        let right = Rotation {
            c: 2.0 / length,
            s: t / length,
        };
        let left = Rotation {
            c: fma(right.s, m, right.c) / k,
            s: (b / a) * right.s / k,
        };
        (a.abs() * k, b.abs() / k, left, right)
    };
    let (left, right) = if swap {
        (
            Rotation {
                c: right.s,
                s: right.c,
            },
            Rotation {
                c: left.s,
                s: left.c,
            },
        )
    } else {
        (left, right)
    };
    let sign = if g.abs() > a.abs() {
        right.s.signum() * left.c.signum() * g.signum()
    } else if swap {
        right.s.signum() * left.s.signum() * h.signum()
    } else {
        right.c.signum() * left.c.signum() * f.signum()
    };
    (
        large * sign,
        small * sign * f.signum() * h.signum(),
        left,
        right,
    )
}
