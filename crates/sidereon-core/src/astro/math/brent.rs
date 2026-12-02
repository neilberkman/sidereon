//! Brent's bracketed root solver with inverse quadratic interpolation.

/// Brent's method as specified by SciPy's brentq, including its strict
/// stopping tests and sequential rotation of the bracket endpoints.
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
