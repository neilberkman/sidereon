//! Brent's bracketed root solver with inverse quadratic interpolation.

/// Brent's method as specified by SciPy's `brentq`, including its strict
/// stopping tests and sequential rotation of the bracket endpoints.
///
/// Known defect inherited from SciPy: the inverse quadratic interpolation step
/// forms `d_bracket * d_previous * (f_bracket - f_previous)` in the denominator
/// (proportional to `f^3`), which underflows to `0.0 / 0.0 = NaN` when
/// `|f| < ~1e-108` (and overflows when `|f| > ~1e108`), silently forcing
/// bisection. On `f(x) = 1e-120 * (exp(x) - 1)` on `[-0.5, 1/3]`, it takes 17
/// iterations (8 underflows) instead of 7. Kept solely for callers whose
/// committed reference fixtures pin SciPy `brentq` bits
/// (`araim::protection::solve_protection_level`); use [`brent_pq`] elsewhere.
pub(crate) fn brentq(
    mut f: impl FnMut(f64) -> f64,
    lower: f64,
    upper: f64,
    xtol: f64,
    rtol: f64,
    iterations: usize,
) -> Option<f64> {
    let mut previous = lower;
    let mut current = upper;
    let mut f_previous = f(previous);
    let mut f_current = f(current);
    if f_previous == 0.0 {
        return Some(previous);
    }
    if f_current == 0.0 {
        return Some(current);
    }
    if f_previous.is_nan()
        || f_current.is_nan()
        || f_previous.is_sign_negative() == f_current.is_sign_negative()
    {
        return None;
    }
    let (mut bracket, mut f_bracket) = (0.0, 0.0_f64);
    let (mut previous_step, mut current_step) = (0.0_f64, 0.0_f64);
    for _ in 0..iterations {
        if f_previous != 0.0
            && f_current != 0.0
            && f_previous.is_sign_negative() != f_current.is_sign_negative()
        {
            bracket = previous;
            f_bracket = f_previous;
            current_step = current - previous;
            previous_step = current_step;
        }
        if f_bracket.abs() < f_current.abs() {
            (previous, current, bracket) = (current, bracket, current);
            (f_previous, f_current, f_bracket) = (f_current, f_bracket, f_current);
        }

        let delta = (xtol + rtol * current.abs()) / 2.0;
        let bisect = (bracket - current) / 2.0;
        if f_current == 0.0 || bisect.abs() < delta {
            return Some(current);
        }
        if previous_step.abs() > delta && f_current.abs() < f_previous.abs() {
            let candidate = if previous == bracket {
                -f_current * (current - previous) / (f_current - f_previous)
            } else {
                let d_previous = (f_previous - f_current) / (previous - current);
                let d_bracket = (f_bracket - f_current) / (bracket - current);
                -f_current * (f_bracket * d_bracket - f_previous * d_previous)
                    / (d_bracket * d_previous * (f_bracket - f_previous))
            };
            if 2.0 * candidate.abs() < previous_step.abs().min(3.0 * bisect.abs() - delta) {
                previous_step = current_step;
                current_step = candidate;
            } else {
                previous_step = bisect;
                current_step = bisect;
            }
        } else {
            previous_step = bisect;
            current_step = bisect;
        }
        previous = current;
        f_previous = f_current;
        current += if current_step.abs() > delta {
            current_step
        } else if bisect > 0.0 {
            delta
        } else {
            -delta
        };
        f_current = f(current);
        if f_current.is_nan() {
            return None;
        }
    }
    None
}

/// Brent's bracketed root solver using Brent's (1973, Ch. 4) dimensionless
/// `p / q` ratio formulation for inverse quadratic interpolation and secant
/// steps.
///
/// Using dimensionless ratios `s = f_current / f_previous`,
/// `r = f_current / f_bracket`, and `t = f_previous / f_bracket` eliminates the
/// `O(f^3)` denominator underflow and overflow in SciPy's [`brentq`] on flat or
/// steeply scaled functions, and tests `2 * p < min(3 * bisect * q - |delta * q|,
/// |previous_step * q|)` before dividing by `q`.
pub(crate) fn brent_pq(
    mut f: impl FnMut(f64) -> f64,
    lower: f64,
    upper: f64,
    xtol: f64,
    rtol: f64,
    iterations: usize,
) -> Option<f64> {
    let mut previous = lower;
    let mut current = upper;
    let mut f_previous = f(previous);
    let mut f_current = f(current);
    if f_previous == 0.0 {
        return Some(previous);
    }
    if f_current == 0.0 {
        return Some(current);
    }
    if f_previous.is_nan()
        || f_current.is_nan()
        || f_previous.is_sign_negative() == f_current.is_sign_negative()
    {
        return None;
    }
    let (mut bracket, mut f_bracket) = (0.0, 0.0_f64);
    let (mut previous_step, mut current_step) = (0.0_f64, 0.0_f64);
    for _ in 0..iterations {
        if f_previous != 0.0
            && f_current != 0.0
            && f_previous.is_sign_negative() != f_current.is_sign_negative()
        {
            bracket = previous;
            f_bracket = f_previous;
            current_step = current - previous;
            previous_step = current_step;
        }
        if f_bracket.abs() < f_current.abs() {
            (previous, current, bracket) = (current, bracket, current);
            (f_previous, f_current, f_bracket) = (f_current, f_bracket, f_current);
        }

        let delta = (xtol + rtol * current.abs()) / 2.0;
        let bisect = (bracket - current) / 2.0;
        if f_current == 0.0 || bisect.abs() < delta {
            return Some(current);
        }
        if previous_step.abs() > delta && f_current.abs() < f_previous.abs() {
            let s = f_current / f_previous;
            let (mut p, mut q) = if previous == bracket {
                (2.0 * bisect * s, 1.0 - s)
            } else {
                let t = f_previous / f_bracket;
                let r = f_current / f_bracket;
                (
                    s * (2.0 * bisect * t * (t - r) - (current - previous) * (r - 1.0)),
                    (t - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            if p.is_finite()
                && q.is_finite()
                && q != 0.0
                && 2.0 * p < (3.0 * bisect * q - (delta * q).abs()).min((previous_step * q).abs())
            {
                previous_step = current_step;
                current_step = p / q;
            } else {
                previous_step = bisect;
                current_step = bisect;
            }
        } else {
            previous_step = bisect;
            current_step = bisect;
        }
        previous = current;
        f_previous = f_current;
        current += if current_step.abs() > delta {
            current_step
        } else if bisect > 0.0 {
            delta
        } else {
            -delta
        };
        f_current = f(current);
        if f_current.is_nan() {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brent_pq_avoids_underflow_and_overflow_on_flat_and_steep_roots() {
        let xtol = f64::MIN_POSITIVE;
        let rtol = 4.0 * f64::EPSILON;

        // Tiny scaled smooth root with exact near-zero behavior (`expm1`):
        // SciPy's O(f^3) denominator underflows to 0.0 / 0.0 on every IQI step,
        // degrading to bisection so `brentq` fails to converge in 100 iterations.
        // Brent's p/q form retains superlinear convergence and finishes rapidly.
        assert_eq!(
            brentq(
                |x| 1e-120 * libm::expm1(x),
                -0.5,
                1.0 / 3.0,
                xtol,
                rtol,
                100
            ),
            None
        );
        let mut evals_expm1_pq = 0usize;
        let root_expm1_pq = brent_pq(
            |x| {
                evals_expm1_pq += 1;
                1e-120 * libm::expm1(x)
            },
            -0.5,
            1.0 / 3.0,
            xtol,
            rtol,
            100,
        )
        .expect("pq flat expm1 root");
        assert!(root_expm1_pq.abs() <= 1e-200, "root={root_expm1_pq:.3e}");
        assert!(evals_expm1_pq <= 20, "evals_expm1_pq={evals_expm1_pq}");

        // Tiny scaled smooth root using `exp(x) - 1`: SciPy's denominator
        // underflows 8 times (17+ evals) while Brent's p/q form takes <= 10.
        let mut evals_scipy = 0usize;
        let root_scipy = brentq(
            |x| {
                evals_scipy += 1;
                1e-120 * (libm::exp(x) - 1.0)
            },
            -0.5,
            1.0 / 3.0,
            xtol,
            rtol,
            100,
        )
        .expect("scipy flat root");

        let mut evals_pq = 0usize;
        let root_pq = brent_pq(
            |x| {
                evals_pq += 1;
                1e-120 * (libm::exp(x) - 1.0)
            },
            -0.5,
            1.0 / 3.0,
            xtol,
            rtol,
            100,
        )
        .expect("pq flat root");

        assert!(root_scipy.abs() <= 1e-15);
        assert!(root_pq.abs() <= 1e-15);
        assert!(
            evals_scipy >= 17 && evals_pq <= 10,
            "expected p/q to avoid underflow bisections: scipy={evals_scipy}, pq={evals_pq}"
        );

        // Near subnormal range (1e-300) and near overflow range (1e200):
        // exact roots ln(2) and sqrt(2).
        let ln2 = core::f64::consts::LN_2;
        let mut evals_tiny = 0usize;
        let r_tiny = brent_pq(
            |x| {
                evals_tiny += 1;
                1e-300 * (libm::exp(x) - 2.0)
            },
            0.0,
            2.0,
            xtol,
            rtol,
            50,
        )
        .expect("tiny scaled exp");
        assert!((r_tiny - ln2).abs() <= xtol + rtol * ln2);
        assert!(evals_tiny <= 12, "evals_tiny={evals_tiny}");

        let sqrt2 = core::f64::consts::SQRT_2;
        let mut evals_huge = 0usize;
        let r_huge = brent_pq(
            |x| {
                evals_huge += 1;
                1e200 * (x * x - 2.0)
            },
            1.0,
            2.0,
            xtol,
            rtol,
            50,
        )
        .expect("huge scaled quadratic");
        assert!((r_huge - sqrt2).abs() <= xtol + rtol * sqrt2);
        assert!(evals_huge <= 12, "evals_huge={evals_huge}");
    }

    #[test]
    fn brentq_and_brent_pq_behavior_on_cubic_triple_root() {
        let xtol = f64::MIN_POSITIVE;
        let rtol = 4.0 * f64::EPSILON;

        // On f(x) = x^3, SciPy's form underflows its denominator 171 times and
        // takes 786 iterations (so it returns None at 700).
        assert_eq!(
            brentq(|x| x * x * x, -0.5, 1.0 / 3.0, xtol, rtol, 700),
            None
        );
        let r_scipy = brentq(|x| x * x * x, -0.5, 1.0 / 3.0, xtol, rtol, 800).expect("scipy cubic");
        assert!(r_scipy.abs() < 1e-107);

        // Brent's exact Algol p/q form has zero denominator underflows and
        // follows its exact infinite-precision trajectory to convergence at 925
        // iterations on this triple root (where linear IQI steps converge more
        // slowly than bisection).
        let r_pq = brent_pq(|x| x * x * x, -0.5, 1.0 / 3.0, xtol, rtol, 950).expect("pq cubic");
        assert!(r_pq.abs() < 1e-107);
    }
}
