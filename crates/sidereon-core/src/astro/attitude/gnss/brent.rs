//! Hipparchus 4.0.3 bracketing and fifth-order Brent solver, using
//! `AllowedSolution.ANY_SIDE` as in the GNSS providers.

use crate::astro::math::fast_math::{max, min, precision_equals_1ulp};

pub(super) fn bracket<E>(
    f: &mut impl FnMut(f64) -> Result<f64, E>,
    initial: f64,
    lower: f64,
    upper: f64,
    step: f64,
    max_iterations: usize,
) -> Result<Option<[f64; 2]>, E> {
    if !(lower < initial && initial < upper) {
        return Ok(None);
    }
    let (mut a, mut b) = (initial, initial);
    let (mut fa, mut fb) = (f64::NAN, f64::NAN);
    let mut delta = 0.0;
    for iteration in 0..max_iterations {
        if a <= lower && b >= upper {
            break;
        }
        let (previous_a, previous_b, previous_fa, previous_fb) = (a, b, fa, fb);
        delta += step;
        a = max(initial - delta, lower);
        b = min(initial + delta, upper);
        fa = f(a)?;
        fb = f(b)?;
        if iteration == 0 {
            if fa * fb <= 0.0 {
                return Ok(Some([a, b]));
            }
        } else if fa * previous_fa <= 0.0 {
            return Ok(Some([a, previous_a]));
        } else if fb * previous_fb <= 0.0 {
            return Ok(Some([previous_b, b]));
        }
    }
    Ok(None)
}

pub(super) fn solve<E>(
    f: &mut impl FnMut(f64) -> Result<f64, E>,
    [min_x, max_x]: [f64; 2],
    absolute_accuracy: f64,
    max_evaluations: usize,
) -> Result<Option<f64>, E> {
    const RELATIVE_ACCURACY: f64 = 1.0e-14;
    const FUNCTION_ACCURACY: f64 = 1.0e-15;
    const MAXIMAL_AGING: i32 = 2;
    const REDUCTION_FACTOR: f64 = 1.0 / 16.0;
    let mut x = [0.0; 6];
    let mut y = [0.0; 6];
    x[0] = min_x;
    x[1] = min_x + 0.5 * (max_x - min_x);
    x[2] = max_x;
    if min_x >= max_x {
        return Ok(None);
    }

    let mut evaluations = 1;
    y[1] = f(x[1])?;
    if y[1] == 0.0 {
        return Ok(Some(x[1]));
    }
    evaluations += 1;
    y[0] = f(x[0])?;
    if y[0] == 0.0 {
        return Ok(Some(x[0]));
    }

    let (mut points, mut sign_change) = if y[0] * y[1] < 0.0 {
        (2, 1)
    } else {
        evaluations += 1;
        y[2] = f(x[2])?;
        if y[2] == 0.0 {
            return Ok(Some(x[2]));
        }
        if y[1] * y[2] >= 0.0 || y[2].is_nan() || y[1].is_nan() {
            return Ok(None);
        }
        (3, 2)
    };

    let (mut xa, mut ya) = (x[sign_change - 1], y[sign_change - 1]);
    let (mut xb, mut yb) = (x[sign_change], y[sign_change]);
    let (mut aging_a, mut aging_b) = (0_i32, 0_i32);

    loop {
        let x_tol = absolute_accuracy + RELATIVE_ACCURACY * max(xa.abs(), xb.abs());
        if xb - xa <= x_tol
            || max(ya.abs(), yb.abs()) < FUNCTION_ACCURACY
            || precision_equals_1ulp(xa, xb)
        {
            return Ok(Some(if ya.abs() < yb.abs() { xa } else { xb }));
        }

        let target_y = if aging_a >= MAXIMAL_AGING {
            let p = aging_a - MAXIMAL_AGING;
            let weight_a = f64::from(1_i32.wrapping_shl(p as u32).wrapping_sub(1));
            let weight_b = f64::from(p + 1);
            (weight_a * ya - weight_b * REDUCTION_FACTOR * yb) / (weight_a + weight_b)
        } else if aging_b >= MAXIMAL_AGING {
            let p = aging_b - MAXIMAL_AGING;
            let weight_a = f64::from(p + 1);
            let weight_b = f64::from(1_i32.wrapping_shl(p as u32).wrapping_sub(1));
            (weight_b * yb - weight_a * REDUCTION_FACTOR * ya) / (weight_a + weight_b)
        } else {
            0.0
        };

        let (mut start, mut end) = (0, points);
        let next_x = loop {
            let guess = guess_x(target_y, x, &y, start, end);
            if guess > xa && guess < xb {
                break guess;
            }
            if sign_change - start >= end - sign_change {
                start += 1;
            } else {
                end -= 1;
            }
            if end - start <= 1 {
                start = sign_change - 1;
                end = sign_change;
                break xa + 0.5 * (xb - xa);
            }
        };

        if evaluations >= max_evaluations {
            return Ok(None);
        }
        let next_y = f(next_x)?;
        evaluations += 1;
        if next_y.abs() < FUNCTION_ACCURACY {
            return Ok(Some(next_x));
        }

        if points > 2 && end - start != points {
            points = end - start;
            x.copy_within(start..end, 0);
            y.copy_within(start..end, 0);
            sign_change -= start;
        } else if points == x.len() {
            points -= 1;
            if sign_change >= 3 {
                x.copy_within(1..=points, 0);
                y.copy_within(1..=points, 0);
                sign_change -= 1;
            }
        }

        x.copy_within(sign_change..points, sign_change + 1);
        y.copy_within(sign_change..points, sign_change + 1);
        x[sign_change] = next_x;
        y[sign_change] = next_y;
        points += 1;

        if next_y * ya <= 0.0 {
            xb = next_x;
            yb = next_y;
            aging_a += 1;
            aging_b = 0;
        } else {
            xa = next_x;
            ya = next_y;
            aging_a = 0;
            aging_b += 1;
            sign_change += 1;
        }
    }
}

fn guess_x(target_y: f64, mut x: [f64; 6], y: &[f64; 6], start: usize, end: usize) -> f64 {
    for i in start..end - 1 {
        let delta = i + 1 - start;
        for j in (i + 1..end).rev() {
            x[j] = (x[j] - x[j - 1]) / (y[j] - y[j - delta]);
        }
    }

    let mut x0 = 0.0;
    for j in (start..end).rev() {
        x0 = x[j] + x0 * (target_y - y[j]);
    }
    x0
}
