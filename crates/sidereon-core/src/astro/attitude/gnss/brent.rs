//! Hipparchus 4.0.3 bracketing and fifth-order Brent solver, using
//! `AllowedSolution.ANY_SIDE` as in the GNSS providers.

use crate::astro::math::ad::exact_exponent;
use crate::astro::math::fast_math::{max, min, precision_equals_1ulp};

fn opposite_signs(a: f64, b: f64) -> bool {
    (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0)
}

fn brackets_root(a: f64, b: f64) -> bool {
    a == 0.0 || b == 0.0 || opposite_signs(a, b)
}

pub(super) fn bracket<E>(
    f: &mut impl FnMut(f64) -> Result<f64, E>,
    initial: f64,
    lower: f64,
    upper: f64,
    step: f64,
    max_iterations: usize,
) -> Result<Option<[f64; 2]>, E> {
    if !(lower <= initial && initial <= upper) {
        return Ok(None);
    }
    if initial == lower || initial == upper {
        let residual = f(initial)?;
        if residual == 0.0 {
            return Ok(Some([initial; 2]));
        }
        if !residual.is_finite() {
            return Ok(None);
        }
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
        if !fa.is_finite() || !fb.is_finite() {
            return Ok(None);
        }
        if iteration == 0 {
            if brackets_root(fa, fb) {
                return Ok(Some([a, b]));
            }
        } else if brackets_root(fa, previous_fa) {
            return Ok(Some([a, previous_a]));
        } else if brackets_root(fb, previous_fb) {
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
        return Ok((min_x == max_x && f(min_x)? == 0.0).then_some(min_x));
    }

    y[0] = f(x[0])?;
    y[2] = f(x[2])?;
    if !y[0].is_finite() || !y[2].is_finite() {
        return Ok(None);
    }
    if y[0] == 0.0 {
        return Ok(Some(x[0]));
    }

    if y[2] == 0.0 {
        return Ok(Some(x[2]));
    }
    let mut evaluations = 3;
    y[1] = f(x[1])?;
    if !y[1].is_finite() {
        return Ok(None);
    }
    if y[1] == 0.0 {
        return Ok(Some(x[1]));
    }

    let (mut points, mut sign_change) = if opposite_signs(y[0], y[1]) {
        (2, 1)
    } else {
        if !opposite_signs(y[1], y[2]) {
            return Ok(None);
        }
        (3, 2)
    };

    // A uniformly small function still locates a root. Scale its residuals by
    // a common power of two before interpolating or applying the tolerance.
    let largest = max(y[sign_change - 1].abs(), y[sign_change].abs());
    let shift = if largest < FUNCTION_ACCURACY {
        -exact_exponent(largest)
    } else {
        0
    };
    let scale = |value| {
        if shift == 0 {
            value
        } else {
            libm::ldexp(value, shift)
        }
    };
    for value in &mut y[..points] {
        *value = scale(*value);
        if !value.is_finite() {
            return Ok(None);
        }
    }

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
        let next_y = scale(f(next_x)?);
        evaluations += 1;
        if !next_y.is_finite() {
            return Ok(None);
        }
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

        if opposite_signs(next_y, ya) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonfinite_residuals_cannot_bracket_or_locate_a_root() {
        for magnitude in [f64::INFINITY, f64::NAN] {
            let mut f = |x: f64| Ok::<_, ()>(magnitude.copysign(x - 0.25));
            assert_eq!(bracket(&mut f, 0.5, 0.0, 1.0, 0.5, 5), Ok(None));
            assert_eq!(solve(&mut f, [0.0, 1.0], 1e-12, 50), Ok(None));
        }
        let mut f = |x| Ok::<_, ()>(if x == 0.25 { f64::INFINITY } else { x - 0.25 });
        assert_eq!(solve(&mut f, [0.0, 1.0], 1e-12, 50), Ok(None));
        let mut f = |x: f64| {
            Ok::<_, ()>(if x == 0.5 {
                0.0
            } else {
                f64::INFINITY.copysign(x - 0.5)
            })
        };
        assert_eq!(solve(&mut f, [0.0, 1.0], 1e-12, 50), Ok(None));
    }

    #[test]
    fn interval_endpoints_can_be_roots() {
        for endpoint in [0.0, 1.0] {
            let mut f = |x| Ok::<_, ()>(x - endpoint);
            let bounds = bracket(&mut f, endpoint, 0.0, 1.0, 0.25, 5)
                .unwrap()
                .unwrap();
            assert_eq!(bounds, [endpoint; 2]);
            let root = solve(&mut f, bounds, 1e-12, 50).unwrap().unwrap();
            assert_eq!(root.to_bits(), endpoint.to_bits());
        }
        let mut f = |x| Ok::<_, ()>((x - 0.25) * (1.0 - x));
        assert_eq!(solve(&mut f, [0.0, 1.0], 1e-12, 50), Ok(Some(1.0)));
    }

    #[test]
    fn tiny_residuals_locate_the_sign_change() {
        let mut f = |x: f64| Ok::<_, ()>(1e-200 * (x - 0.25));
        let root = solve(&mut f, [0.0, 1.0], 1e-12, 50).unwrap();
        assert_eq!(root.map(f64::to_bits), Some(0.25_f64.to_bits()));
        assert_eq!(
            bracket(&mut f, 0.75, 0.0, 1.0, 0.125, 20),
            Ok(Some([0.25, 0.375]))
        );
        let mut positive = |x: f64| Ok::<_, ()>(1e-200 * (1.0 + x));
        assert_eq!(bracket(&mut positive, 0.5, 0.0, 1.0, 0.25, 4), Ok(None));
    }
}
