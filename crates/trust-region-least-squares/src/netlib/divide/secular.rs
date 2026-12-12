//! Secular equations for a rank-one update of the squared singular values.

use super::super::multiply_add;
use super::{BackendError, DLAMCH_E};

const MAX_ITERATIONS: usize = 400;

fn square(x: f64) -> f64 {
    x * x
}

fn quadratic_root<const CONTRACT: bool>(a: f64, b: f64, c: f64) -> f64 {
    if c == 0.0 {
        return b / a;
    }
    let root = multiply_add::<CONTRACT>(a, a, -(4.0 * b * c)).abs().sqrt();
    if a <= 0.0 {
        (a - root) / (2.0 * c)
    } else {
        2.0 * b / (a + root)
    }
}

fn update_differences(delta: &mut [f64], work: &mut [f64], step: f64) {
    for (minus, plus) in delta.iter_mut().zip(work) {
        *minus -= step;
        *plus += step;
    }
}

fn initialize_differences(d: &[f64], delta: &mut [f64], work: &mut [f64], origin: f64, step: f64) {
    for ((minus, plus), &pole) in delta.iter_mut().zip(work).zip(d) {
        *minus = (pole - origin) - step;
        *plus = pole + origin + step;
    }
}

fn secular_sum<const CONTRACT: bool>(
    indices: impl Iterator<Item = usize>,
    z: &[f64],
    delta: &[f64],
    work: &[f64],
    mut error: f64,
) -> (f64, f64, f64) {
    let (mut value, mut slope) = (0.0, 0.0);
    for j in indices {
        let term = z[j] / (work[j] * delta[j]);
        value = multiply_add::<CONTRACT>(z[j], term, value);
        slope = multiply_add::<CONTRACT>(term, term, slope);
        error += value;
    }
    (value, slope, error)
}

/// DLASD4 computes the requested singular value and the pole differences and sums.
pub(super) fn dlasd4<const CONTRACT: bool>(
    d: &[f64],
    z: &[f64],
    i: usize,
    rho: f64,
    delta: &mut [f64],
    work: &mut [f64],
) -> Result<f64, BackendError> {
    if d.len() == 2 {
        return Ok(dlasd5::<CONTRACT>(i, d, z, rho, delta, work));
    }
    if i == d.len() - 1 {
        return largest_root::<CONTRACT>(d, z, rho, delta, work);
    }
    interior_root::<CONTRACT>(d, z, i, rho, delta, work)
}

fn no_convergence() -> BackendError {
    BackendError::Failed("bidiagonal secular equation did not converge".to_string())
}

fn largest_root<const CONTRACT: bool>(
    d: &[f64],
    z: &[f64],
    rho: f64,
    delta: &mut [f64],
    work: &mut [f64],
) -> Result<f64, BackendError> {
    let n = d.len();
    let last = n - 1;
    let previous = last - 1;
    let origin = d[last];
    let rhinv = 1.0 / rho;
    let half = rho / 2.0;
    let origin_squared = square(origin);
    let mid = half / (origin + (origin_squared + half).sqrt());
    initialize_differences(d, delta, work, origin, mid);
    let mut psi = 0.0;
    for j in 0..previous {
        psi += square(z[j]) / (delta[j] * work[j]);
    }
    let c = rhinv + psi;
    let w = (c + square(z[previous]) / (delta[previous] * work[previous]))
        + square(z[last]) / (delta[last] * work[last]);
    let mut step = rho;
    let upper = (origin_squared + rho).sqrt();
    let limit = square(z[previous])
        / ((d[previous] + upper) * (origin - d[previous] + rho / (origin + upper)))
        + square(z[last]) / rho;
    if w > 0.0 || c > limit {
        let delsq = (origin - d[previous]) * (origin + d[previous]);
        let a = multiply_add::<CONTRACT>(-c, delsq, square(z[previous])) + square(z[last]);
        let b = square(z[last]) * delsq;
        let root = multiply_add::<CONTRACT>(a, a, 4.0 * b * c).sqrt();
        let step_sq = if a < 0.0 {
            2.0 * b / (root - a)
        } else {
            (a + root) / (2.0 * c)
        };
        step = step_sq / (origin + (origin_squared + step_sq).sqrt());
    }
    let mut sigma = origin + step;
    initialize_differences(d, delta, work, origin, step);
    for iteration in 1..=MAX_ITERATIONS {
        let (psi, dpsi, error) = secular_sum::<CONTRACT>(0..last, z, delta, work, 0.0);
        let last_product = work[last] * delta[last];
        let temp = z[last] / last_product;
        let dphi = square(temp);
        let error = multiply_add::<CONTRACT>(
            -z[last],
            temp,
            multiply_add::<CONTRACT>(
                8.0,
                -multiply_add::<CONTRACT>(z[last], temp, psi),
                error.abs(),
            ),
        ) + rhinv;
        let w = multiply_add::<CONTRACT>(z[last], temp, rhinv) + psi;
        if w.abs() <= DLAMCH_E * error {
            return Ok(sigma);
        }
        let previous_product = work[previous] * delta[previous];
        let c = multiply_add::<CONTRACT>(
            -last_product,
            dphi,
            multiply_add::<CONTRACT>(-previous_product, dpsi, w),
        );
        let c = if iteration == 1 { c.abs() } else { c };
        let a = multiply_add::<CONTRACT>(
            last_product + previous_product,
            w,
            -(last_product * previous_product * (dpsi + dphi)),
        );
        let b = previous_product * last_product * w;
        let root = multiply_add::<CONTRACT>(a, a, -(4.0 * b * c)).abs().sqrt();
        let mut eta = if c == 0.0 && iteration == 1 {
            rho - sigma * sigma
        } else if a >= 0.0 {
            (a + root) / (2.0 * c)
        } else {
            2.0 * b / (a - root)
        };
        if w * eta > 0.0 {
            eta = -w / (dpsi + dphi);
        }
        if iteration == 1 {
            if eta - last_product > rho {
                eta = rho + last_product;
            }
        } else if eta - last_product <= 0.0 {
            eta /= 2.0;
        }
        let radicand = if iteration == 1 {
            eta + sigma * sigma
        } else {
            multiply_add::<CONTRACT>(sigma, sigma, eta)
        };
        eta /= sigma + radicand.sqrt();
        sigma += eta;
        update_differences(delta, work, eta);
    }
    Err(no_convergence())
}

fn interior_root<const CONTRACT: bool>(
    d: &[f64],
    z: &[f64],
    i: usize,
    rho: f64,
    delta: &mut [f64],
    work: &mut [f64],
) -> Result<f64, BackendError> {
    let n = d.len();
    let next = i + 1;
    let rhinv = 1.0 / rho;
    let delsq = (d[next] - d[i]) * (d[next] + d[i]);
    let middle = ((square(d[i]) + square(d[next])) / 2.0).sqrt();
    let midpoint = (delsq / 2.0) / (d[i] + middle);
    initialize_differences(d, delta, work, d[i], midpoint);
    let (mut psi, mut phi) = (0.0, 0.0);
    for j in 0..i {
        psi += square(z[j]) / (work[j] * delta[j]);
    }
    for j in (next + 1..n).rev() {
        phi += square(z[j]) / (work[j] * delta[j]);
    }
    let c = rhinv + psi + phi;
    let w =
        (c + square(z[i]) / (work[i] * delta[i])) + square(z[next]) / (work[next] * delta[next]);
    let from_left = w > 0.0;
    let origin = if from_left { i } else { next };
    let pole = d[origin];
    let (mut lower, mut upper, mut tau, geometric) = if from_left {
        let a = c * delsq + square(z[i]) + square(z[next]);
        let b = square(z[i]) * delsq;
        let root = multiply_add::<CONTRACT>(a, a, -(4.0 * b * c)).abs().sqrt();
        let tau_squared = if a > 0.0 {
            2.0 * b / (a + root)
        } else {
            (a - root) / (2.0 * c)
        };
        let small = DLAMCH_E.sqrt();
        let geometric = d[i] <= small * d[next] && z[i].abs() <= small && d[i] > 0.0;
        let tau = if geometric {
            (10.0 * pole).min(midpoint)
        } else {
            tau_squared / (pole + (pole * pole + tau_squared).sqrt())
        };
        (0.0, midpoint, tau, geometric)
    } else {
        let a = c * delsq - square(z[i]) - square(z[next]);
        let b = square(z[next]) * delsq;
        let root = multiply_add::<CONTRACT>(a, a, 4.0 * b * c).abs().sqrt();
        let tau_squared = if a < 0.0 {
            2.0 * b / (a - root)
        } else {
            -(a + root) / (2.0 * c)
        };
        (
            -(delsq / 2.0) / (pole + middle),
            0.0,
            tau_squared / (pole + (pole * pole + tau_squared).abs().sqrt()),
            false,
        )
    };
    let mut sigma = pole + tau;
    initialize_differences(d, delta, work, pole, tau);

    let mut use_three_poles = false;
    let mut switched = false;
    let mut previous_w: f64 = 0.0;
    for iteration in 1..=MAX_ITERATIONS {
        let (psi, dpsi, error) = secular_sum::<CONTRACT>(0..origin, z, delta, work, 0.0);
        let (phi, dphi, error) =
            secular_sum::<CONTRACT>((origin + 1..n).rev(), z, delta, work, error.abs());
        let w_without_origin = rhinv + phi + psi;
        if iteration == 1 {
            use_three_poles = origin > 0
                && origin < n - 1
                && if from_left {
                    w_without_origin < 0.0
                } else {
                    w_without_origin > 0.0
                };
        }
        let term = z[origin] / (work[origin] * delta[origin]);
        let dw = multiply_add::<CONTRACT>(term, term, dpsi + dphi);
        let origin_value = z[origin] * term;
        let w = w_without_origin + origin_value;
        let error = multiply_add::<CONTRACT>(
            3.0,
            origin_value.abs(),
            multiply_add::<CONTRACT>(8.0, phi - psi, error) + 2.0 * rhinv,
        );
        if w.abs() <= DLAMCH_E * error {
            return Ok(sigma);
        }
        if w <= 0.0 {
            lower = lower.max(tau);
        } else {
            upper = upper.min(tau);
        }

        if iteration == 2 {
            switched = if from_left {
                -w > previous_w.abs() / 10.0
            } else {
                w > previous_w.abs() / 10.0
            };
        } else if iteration > 2 && w * previous_w > 0.0 && w.abs() > previous_w.abs() / 10.0 {
            switched = !switched;
        }

        let mut eta = if use_three_poles {
            let left = origin - 1;
            let right = origin + 1;
            let dl = work[left] * delta[left];
            let dr = work[right] * delta[right];
            let temp = rhinv + psi + phi;
            let (c, zl, zr) = if switched {
                (
                    multiply_add::<CONTRACT>(-dr, dphi, multiply_add::<CONTRACT>(-dl, dpsi, temp)),
                    dl * dl * dpsi,
                    dr * dr * dphi,
                )
            } else if from_left {
                let edge = square(z[left] / dl);
                let spread = (d[left] - d[right]) * (d[left] + d[right]);
                let temp = multiply_add::<CONTRACT>(-dr, dpsi + dphi, temp);
                let c = multiply_add::<CONTRACT>(-spread, edge, temp);
                let other = if dpsi < edge {
                    dphi
                } else {
                    (dpsi - edge) + dphi
                };
                (c, square(z[left]), dr * dr * other)
            } else {
                let edge = square(z[right] / dr);
                let spread = (d[right] - d[left]) * (d[left] + d[right]);
                let temp = multiply_add::<CONTRACT>(-dl, dpsi + dphi, temp);
                let c = multiply_add::<CONTRACT>(-spread, edge, temp);
                let other = if dphi < edge {
                    dpsi
                } else {
                    dpsi + (dphi - edge)
                };
                (c, dl * dl * other, square(z[right]))
            };
            let poles = [dl, delta[origin] * work[origin], dr];
            let update = [zl, square(z[origin]), zr];
            if let Some(root) = dlaed6::<CONTRACT>(iteration + 1, from_left, c, poles, update, w) {
                root
            } else {
                use_three_poles = false;
                0.0
            }
        } else {
            0.0
        };

        if !use_three_poles {
            let di = work[i] * delta[i];
            let dj = work[next] * delta[next];
            let (mut dpsi, mut dphi) = (dpsi, dphi);
            let c = if switched {
                if from_left {
                    dpsi += square(term);
                } else {
                    dphi += square(term);
                }
                multiply_add::<CONTRACT>(-dj, dphi, multiply_add::<CONTRACT>(-di, dpsi, w))
            } else if from_left {
                multiply_add::<CONTRACT>(
                    delsq,
                    square(z[i] / di),
                    multiply_add::<CONTRACT>(-dj, dw, w),
                )
            } else {
                multiply_add::<CONTRACT>(
                    -delsq,
                    square(z[next] / dj),
                    multiply_add::<CONTRACT>(-di, dw, w),
                )
            };
            let mut a = multiply_add::<CONTRACT>(di + dj, w, -(dj * di * dw));
            let b = dj * di * w;
            if c == 0.0 && a == 0.0 {
                a = if switched {
                    multiply_add::<CONTRACT>(di * di, dpsi, dj * dj * dphi)
                } else if from_left {
                    if iteration == 1 {
                        multiply_add::<CONTRACT>(dj * dj, dpsi + dphi, square(z[i]))
                    } else {
                        multiply_add::<CONTRACT>(z[i], z[i], dj * dj * (dpsi + dphi))
                    }
                } else {
                    if iteration == 1 {
                        multiply_add::<CONTRACT>(di * di, dpsi + dphi, square(z[next]))
                    } else {
                        multiply_add::<CONTRACT>(z[next], z[next], di * di * (dpsi + dphi))
                    }
                };
            }
            eta = quadratic_root::<CONTRACT>(a, b, c);
        }
        if w * eta >= 0.0 {
            eta = -w / dw;
        }
        eta /= sigma + multiply_add::<CONTRACT>(sigma, sigma, eta).sqrt();
        let proposed = tau + eta;
        if proposed > upper || proposed < lower {
            let bound = if w < 0.0 { upper } else { lower };
            eta = if geometric && if w < 0.0 { tau > 0.0 } else { lower > 0.0 } {
                (bound * tau).sqrt() - tau
            } else {
                (bound - tau) / 2.0
            };
        }
        previous_w = w;
        tau += eta;
        sigma += eta;
        update_differences(delta, work, eta);
    }
    Err(no_convergence())
}

fn dlasd5<const CONTRACT: bool>(
    i: usize,
    d: &[f64],
    z: &[f64],
    rho: f64,
    delta: &mut [f64],
    work: &mut [f64],
) -> f64 {
    let gap = d[1] - d[0];
    let gap_squared = gap * (d[1] + d[0]);
    let mut tau;
    if i == 0 {
        let w = 1.0
            + 4.0
                * rho
                * (square(z[1]) / multiply_add::<CONTRACT>(3.0, d[1], d[0])
                    - square(z[0]) / multiply_add::<CONTRACT>(3.0, d[0], d[1]))
                / gap;
        if w > 0.0 {
            let b = gap_squared + rho * (square(z[0]) + square(z[1]));
            let c = rho * z[0] * z[0] * gap_squared;
            tau = 2.0 * c / (b + multiply_add::<CONTRACT>(b, b, -4.0 * c).abs().sqrt());
            tau /= d[0] + multiply_add::<CONTRACT>(d[0], d[0], tau).sqrt();
            delta[0] = -tau;
            delta[1] = gap - tau;
            work[0] = multiply_add::<CONTRACT>(2.0, d[0], tau);
            work[1] = (d[0] + tau) + d[1];
            return d[0] + tau;
        }
    }
    let b = -gap_squared + rho * (square(z[0]) + square(z[1]));
    let c = rho * z[1] * z[1] * gap_squared;
    let root = multiply_add::<CONTRACT>(b, b, 4.0 * c).sqrt();
    tau = if i == 0 {
        if b > 0.0 {
            -2.0 * c / (b + root)
        } else {
            (b - root) / 2.0
        }
    } else if b > 0.0 {
        (b + root) / 2.0
    } else {
        2.0 * c / (-b + root)
    };
    let radicand = multiply_add::<CONTRACT>(d[1], d[1], tau);
    tau /= d[1]
        + if i == 0 {
            radicand.abs().sqrt()
        } else {
            radicand.sqrt()
        };
    delta[0] = -(gap + tau);
    delta[1] = -tau;
    work[0] = d[0] + tau + d[1];
    work[1] = multiply_add::<CONTRACT>(2.0, d[1], tau);
    d[1] + tau
}

/// DLAED6 finds the step in the three-pole interpolation of the secular equation.
fn dlaed6<const CONTRACT: bool>(
    iteration: usize,
    from_left: bool,
    rho: f64,
    mut d: [f64; 3],
    mut z: [f64; 3],
    initial: f64,
) -> Option<f64> {
    let edge = usize::from(from_left);
    let (mut lower, mut upper) = (d[edge], d[edge + 1]);
    if initial < 0.0 {
        lower = 0.0;
    } else {
        upper = 0.0;
    }
    let mut tau = 0.0;
    if iteration == 2 {
        let gap = if from_left { d[2] - d[1] } else { d[0] - d[1] };
        let other = if from_left { 0 } else { 2 };
        let c = rho + z[other] / multiply_add::<CONTRACT>(-0.5, gap, d[other] - d[1]);
        let j = edge;
        let a = multiply_add::<CONTRACT>(c, d[j] + d[j + 1], z[j]) + z[j + 1];
        let b = multiply_add::<CONTRACT>(
            z[j + 1],
            d[j],
            multiply_add::<CONTRACT>(c * d[j], d[j + 1], z[j] * d[j + 1]),
        );
        let norm = a.abs().max(b.abs()).max(c.abs());
        tau = quadratic_root::<CONTRACT>(a / norm, b / norm, c / norm);
        if tau < lower || tau > upper {
            tau = (lower + upper) / 2.0;
        }
        if d.contains(&tau) {
            tau = 0.0;
        } else {
            let mut value = initial;
            for j in 0..3 {
                value += tau * z[j] / (d[j] * (d[j] - tau));
            }
            if value <= 0.0 {
                lower = tau;
            } else {
                upper = tau;
            }
            if initial.abs() <= value.abs() {
                tau = 0.0;
            }
        }
    }
    let small = f64::from_bits((1023 - 340) << 52);
    let small_squared = small * small;
    let distance = (d[edge] - tau).abs().min((d[edge + 1] - tau).abs());
    let unscale = if distance <= small_squared {
        small_squared
    } else if distance <= small {
        small
    } else {
        1.0
    };
    if unscale != 1.0 {
        let scale = 1.0 / unscale;
        for (pole, weight) in d.iter_mut().zip(&mut z) {
            *pole *= scale;
            *weight *= scale;
        }
        tau *= scale;
        lower *= scale;
        upper *= scale;
    }

    let evaluate = |tau: f64| {
        let (mut fc, mut slope, mut second, mut error): (f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.0);
        for j in 0..3 {
            let reciprocal = 1.0 / (d[j] - tau);
            let term = z[j] * reciprocal;
            let derivative = term * reciprocal;
            let term_over_pole = term / d[j];
            fc += term_over_pole;
            error += term_over_pole.abs();
            slope += derivative;
            second = multiply_add::<CONTRACT>(derivative, reciprocal, second);
        }
        (
            multiply_add::<CONTRACT>(tau, fc, initial),
            slope,
            second,
            error,
        )
    };
    let (mut value, mut slope, mut second, _) = evaluate(tau);
    if value == 0.0 {
        return Some(tau * unscale);
    }
    if value <= 0.0 {
        lower = tau;
    } else {
        upper = tau;
    }

    for _ in 2..=40 {
        let dl = d[edge] - tau;
        let dr = d[edge + 1] - tau;
        let a = multiply_add::<CONTRACT>(dl + dr, value, -(dl * dr * slope));
        let b = dl * dr * value;
        let c = multiply_add::<CONTRACT>(
            dl * dr,
            second,
            multiply_add::<CONTRACT>(-(dl + dr), slope, value),
        );
        let norm = a.abs().max(b.abs()).max(c.abs());
        let mut eta = quadratic_root::<CONTRACT>(a / norm, b / norm, c / norm);
        if value * eta >= 0.0 {
            eta = -value / slope;
        }
        tau += eta;
        if tau < lower || tau > upper {
            tau = (lower + upper) / 2.0;
        }
        if d.contains(&tau) {
            return Some(tau * unscale);
        }
        let error;
        (value, slope, second, error) = evaluate(tau);
        let bound = multiply_add::<CONTRACT>(
            8.0,
            multiply_add::<CONTRACT>(tau.abs(), error, initial.abs()),
            tau.abs() * slope,
        );
        if value.abs() <= (4.0 * DLAMCH_E) * bound || upper - lower <= (4.0 * DLAMCH_E) * tau.abs()
        {
            return Some(tau * unscale);
        }
        if value <= 0.0 {
            lower = tau;
        } else {
            upper = tau;
        }
    }
    None
}
