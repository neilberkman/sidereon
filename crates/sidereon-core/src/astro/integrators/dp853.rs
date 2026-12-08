//! Dormand–Prince 8(5,3) integration with seventh-order dense output.

use super::dp853_events::EclipseEvents;
use super::dp853_tableau::{A, B, C, D, E1, E2};
use crate::astro::error::PropagationError;
use crate::astro::math::ad::ScaledF64;
use crate::astro::math::fast_math::{max, min, pow_eighth};

pub(crate) struct Integration {
    pub(crate) samples: Vec<Vec<f64>>,
    pub(crate) state: Vec<f64>,
    pub(crate) time: f64,
}

const STAGES: usize = 16;
const ERROR_STAGES: [usize; 8] = [0, 5, 6, 7, 8, 9, 10, 11];
const MINIMUM_STEP_ERROR: &str = "Dormand–Prince 8(5,3): step is smaller than its minimum";

/// Where the Euler probe of the initial step selection may evaluate the
/// derivative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Probe {
    /// Hipparchus 4.0.3: the probe is limited by the maximum step only and
    /// may evaluate the derivative past the final time.
    Unbounded,
    /// The probe is also limited to this time, such as the end of an
    /// ephemeris's coverage.
    Within(f64),
    /// Hipparchus 4.0.3 first. If the derivative fails at a probe past the
    /// final time, for example outside the coverage of an Earth-orientation
    /// provider or an ephemeris, the probe is taken at the final time.
    FinalOnFailure,
}

/// Adaptive Dormand–Prince 8(5,3) with Hipparchus 4.0.3 step control.
///
/// Absolute and relative tolerances are specified per primary state
/// component. Additional components advance on the same stages and do not
/// participate in step selection.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct DormandPrince853 {
    /// Minimum magnitude of a step, in the units of the time argument.
    pub min_step: f64,
    /// Maximum magnitude of a step, in the units of the time argument.
    pub max_step: f64,
    /// Maximum number of attempted steps.
    pub max_steps: usize,
}

impl DormandPrince853 {
    pub(crate) fn is_minimum_step_error(error: &PropagationError) -> bool {
        matches!(error, PropagationError::NumericalFailure(detail) if detail == MINIMUM_STEP_ERROR)
    }

    /// Set step bounds and a budget for the integration.
    pub const fn new(min_step: f64, max_step: f64, max_steps: usize) -> Self {
        Self {
            min_step,
            max_step,
            max_steps,
        }
    }

    /// Integrate from `start` to the last of `times`, returning the state at
    /// each requested time in order. An empty list returns an empty result.
    /// If an accepted step lands less than one ULP from the final time,
    /// the integration returns that step's endpoint as the final sample.
    ///
    /// `derivative` receives time, the complete state, and a writable buffer
    /// for the complete derivative. The tolerance arrays select how many
    /// leading components of `initial` control the steps.
    ///
    /// # Errors
    ///
    /// A nonempty request requires finite state and times ordered from `start`
    /// in the direction of integration, and finite step bounds with
    /// `0 <= min_step <= max_step` and `max_step > 0`. Tolerance arrays must have
    /// equal nonzero length at most `initial.len()`, with finite nonnegative
    /// entries and a positive sum in each pair. Violations return
    /// [`PropagationError::InvalidInput`]. Exhausting the step budget returns
    /// [`PropagationError::MaxStepsExceeded`].
    pub fn integrate(
        &self,
        start: f64,
        initial: &[f64],
        times: &[f64],
        absolute: &[f64],
        relative: &[f64],
        derivative: impl FnMut(f64, &[f64], &mut [f64]) -> Result<(), PropagationError>,
    ) -> Result<Vec<Vec<f64>>, PropagationError> {
        if absolute.iter().any(|a| a.is_infinite()) {
            return Err(PropagationError::InvalidInput(
                "Dormand–Prince 8(5,3) time, state, bounds or tolerances".into(),
            ));
        }
        self.integrate_with_end(start, initial, times, absolute, relative, derivative)
            .map(|(samples, _)| samples)
    }

    pub(crate) fn integrate_with_end(
        &self,
        start: f64,
        initial: &[f64],
        times: &[f64],
        absolute: &[f64],
        relative: &[f64],
        derivative: impl FnMut(f64, &[f64], &mut [f64]) -> Result<(), PropagationError>,
    ) -> Result<(Vec<Vec<f64>>, Vec<f64>), PropagationError> {
        self.integrate_steps(
            start,
            initial,
            times,
            absolute,
            relative,
            derivative,
            |_, _| {},
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn integrate_steps(
        &self,
        start: f64,
        initial: &[f64],
        times: &[f64],
        absolute: &[f64],
        relative: &[f64],
        derivative: impl FnMut(f64, &[f64], &mut [f64]) -> Result<(), PropagationError>,
        step_outcome: impl FnMut(f64, Option<&[f64]>),
    ) -> Result<(Vec<Vec<f64>>, Vec<f64>), PropagationError> {
        self.integrate_impl(
            start,
            initial,
            times,
            absolute,
            relative,
            derivative,
            step_outcome,
            None,
            Probe::Unbounded,
        )
        .map(|integration| (integration.samples, integration.state))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn integrate_with_eclipses(
        &self,
        initial: &[f64],
        times: &[f64],
        absolute: &[f64],
        relative: &[f64],
        trial_bound: Option<f64>,
        derivative: impl FnMut(f64, &[f64], &mut [f64]) -> Result<(), PropagationError>,
        detector_count: usize,
        mut eclipse: impl FnMut(usize, f64, &[f64]) -> Result<f64, PropagationError>,
        mut reset: impl FnMut(usize, f64, &mut [f64], [f64; 3], bool) -> Result<f64, PropagationError>,
    ) -> Result<Integration, PropagationError> {
        let events = (detector_count != 0)
            .then(|| EclipseEvents::new(detector_count, &mut eclipse, &mut reset));
        self.integrate_impl(
            0.0,
            initial,
            times,
            absolute,
            relative,
            derivative,
            |_, _| {},
            events,
            trial_bound.map_or(Probe::Unbounded, Probe::Within),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn integrate_impl(
        &self,
        start: f64,
        initial: &[f64],
        times: &[f64],
        absolute: &[f64],
        relative: &[f64],
        mut derivative: impl FnMut(f64, &[f64], &mut [f64]) -> Result<(), PropagationError>,
        mut step_outcome: impl FnMut(f64, Option<&[f64]>),
        mut events: Option<EclipseEvents<'_>>,
        probe: Probe,
    ) -> Result<Integration, PropagationError> {
        let Some(&end) = times.last() else {
            return Ok(Integration {
                samples: Vec::new(),
                state: initial.to_vec(),
                time: start,
            });
        };
        let forward = end >= start;
        let reached = |t: f64, target: f64| if forward { t >= target } else { t <= target };
        if !start.is_finite()
            || times.iter().any(|t| !t.is_finite())
            || !reached(times[0], start)
            || times.windows(2).any(|pair| !reached(pair[1], pair[0]))
            || initial.iter().any(|v| !v.is_finite())
            || !(0.0 <= self.min_step && self.min_step <= self.max_step && self.max_step > 0.0)
            || !self.max_step.is_finite()
            || absolute.is_empty()
            || absolute.len() != relative.len()
            || absolute.len() > initial.len()
            // An infinite absolute tolerance removes a component from the
            // error estimate, as Hipparchus does for a zero-velocity orbit.
            || absolute.iter().zip(relative).any(|(&a, &r)| {
                a.is_nan() || !r.is_finite() || a < 0.0 || r < 0.0 || a + r == 0.0
            })
        {
            return Err(PropagationError::InvalidInput(
                "Dormand–Prince 8(5,3) time, state, bounds or tolerances".into(),
            ));
        }

        let mut samples = Vec::with_capacity(times.len());
        let mut time = start;
        let mut state = initial.to_vec();
        while times.get(samples.len()) == Some(&start) {
            samples.push(state.clone());
        }
        if start == end {
            return Ok(Integration {
                samples,
                state,
                time,
            });
        }

        let tolerance = |i: usize, scale: f64| absolute[i] + relative[i] * scale;
        let mut rates: [Vec<f64>; STAGES] = std::array::from_fn(|_| vec![0.0; initial.len()]);
        let mut candidate = vec![0.0; initial.len()];
        derivative(time, &state, &mut rates[0])?;
        let mut step = self.initial_step(
            &state,
            time,
            end,
            forward,
            probe,
            &tolerance,
            absolute.len(),
            &mut rates,
            &mut candidate,
            &mut derivative,
        )?;
        for _ in 0..self.max_steps {
            if reached(time + step, end) {
                step = end - time;
            }
            let next = time + step;
            if next == time || !next.is_finite() {
                return Err(numerical_failure("step does not advance time"));
            }
            for (stage, (&c, a)) in C.iter().zip(A).enumerate() {
                combine(&mut candidate, &state, step, a, &rates);
                derivative(time + step * c, &candidate, &mut rates[stage + 1])?;
            }
            combine(&mut candidate, &state, step, &B, &rates);
            let error = error_norm(&state, &candidate, &rates, step, absolute.len(), &tolerance);
            if error.is_nan() || candidate.iter().any(|v| !v.is_finite()) {
                return Err(numerical_failure("non-finite state or error estimate"));
            }
            let factor = min(10.0, max(0.2, 0.9 * pow_eighth(error, true)));
            let scaled_step = step * factor;
            if error < 1.0 {
                let dense = |target| interpolate(&state, &candidate, &rates, time, next, target);
                let crossing = match &mut events {
                    Some(events) => events.first_crossing(time, &state, next, &candidate, dense)?,
                    None => None,
                };
                let accepted = crossing.map_or(next, |(_, time)| time);
                let last = crossing.is_none() && (next - end).abs() < ulp(end);
                while let Some(&target) = times
                    .get(samples.len())
                    .filter(|&&t| reached(accepted, t) || last)
                {
                    samples.push(if reached(accepted, target) {
                        dense(target)
                    } else {
                        candidate.clone()
                    });
                }
                if let Some((detector, crossing)) = crossing {
                    state = dense(crossing);
                    let acceleration = interpolate_acceleration(&rates, time, next, crossing);
                    time = (events.as_mut().unwrap().reset)(
                        detector,
                        crossing,
                        &mut state,
                        acceleration,
                        forward,
                    )?;
                    derivative(time, &state, &mut rates[0])?;
                    step_outcome(time, Some(&state));
                    if time == end {
                        return Ok(Integration {
                            samples,
                            state,
                            time,
                        });
                    }
                } else {
                    step_outcome(next, Some(&candidate));
                    if last {
                        return Ok(Integration {
                            samples,
                            state: candidate,
                            time: next,
                        });
                    }
                    std::mem::swap(&mut state, &mut candidate);
                    rates.swap(0, 12);
                    time = next;
                }
            } else {
                step_outcome(next, None);
            }
            let final_step = error < 1.0 && reached(time + scaled_step, end);
            step = self.filter_step(scaled_step, forward, final_step)?;
        }
        Err(PropagationError::MaxStepsExceeded)
    }

    #[allow(clippy::too_many_arguments)]
    fn initial_step(
        &self,
        state: &[f64],
        time: f64,
        end: f64,
        forward: bool,
        probe: Probe,
        tolerance: &impl Fn(usize, f64) -> f64,
        primary: usize,
        rates: &mut [Vec<f64>; STAGES],
        candidate: &mut [f64],
        derivative: &mut impl FnMut(f64, &[f64], &mut [f64]) -> Result<(), PropagationError>,
    ) -> Result<f64, PropagationError> {
        let scale = |i: usize| tolerance(i, state[i].abs());
        let mut state_sq = 0.0;
        let mut rate_sq = 0.0;
        for (i, &value) in state[..primary].iter().enumerate() {
            let y = value / scale(i);
            let y_dot = rates[0][i] / scale(i);
            state_sq += y * y;
            rate_sq += y_dot * y_dot;
        }
        let needs_scaling = !state_sq.is_finite()
            || !rate_sq.is_finite()
            || (state_sq >= 1.0e-10 && rate_sq >= 1.0e-10 && (state_sq / rate_sq).is_infinite());
        let scaled = needs_scaling.then(|| {
            (
                scaled_squares((0..primary).map(|i| scaled_ratio(state[i], scale(i)))),
                scaled_squares((0..primary).map(|i| scaled_ratio(rates[0][i], scale(i)))),
            )
        });
        let first_guess = if let Some((state_sq, rate_sq)) = scaled {
            if state_sq.to_f64() < 1.0e-10 || rate_sq.to_f64() < 1.0e-10 {
                1.0e-6
            } else {
                state_sq
                    .div(rate_sq)
                    .sqrt()
                    .mul(ScaledF64::from_f64(0.01))
                    .to_f64()
            }
        } else if state_sq < 1.0e-10 || rate_sq < 1.0e-10 {
            1.0e-6
        } else {
            0.01 * (state_sq / rate_sq).sqrt()
        };
        let limit = match probe {
            Probe::Within(bound) => min(self.max_step, (bound - time).abs()),
            Probe::Unbounded | Probe::FinalOnFailure => self.max_step,
        };
        let mut h = min(first_guess, limit);
        if !forward {
            h = -h;
        }
        combine(candidate, state, h, &[1.0], rates);
        if let Err(error) = derivative(time + h, candidate, &mut rates[1]) {
            let span = (end - time).abs();
            if probe != Probe::FinalOnFailure || h.abs() <= span {
                return Err(error);
            }
            h = end - time;
            combine(candidate, state, h, &[1.0], rates);
            derivative(time + h, candidate, &mut rates[1])?;
        }

        let mut second_sq = 0.0;
        for i in 0..primary {
            let ratio = (rates[1][i] - rates[0][i]) / scale(i);
            second_sq += ratio * ratio;
        }
        let max_inverse = max(rate_sq.sqrt(), second_sq.sqrt() / h);
        let h1 = if !max_inverse.is_finite() || !second_sq.is_finite() {
            let rate = scaled.map_or_else(
                || ScaledF64::from_f64(rate_sq.sqrt()),
                |(_, rate_sq)| rate_sq.sqrt(),
            );
            let second = scaled_squares((0..primary).map(|i| {
                ScaledF64::from_f64(rates[1][i])
                    .sub(ScaledF64::from_f64(rates[0][i]))
                    .div(ScaledF64::from_f64(scale(i)))
            }))
            .sqrt()
            .div(ScaledF64::from_f64(h));
            let inverse =
                if second.m > 0.0 && (rate.is_zero() || (second.e, second.m) > (rate.e, rate.m)) {
                    second
                } else {
                    rate
                };
            let ratio = ScaledF64::from_f64(0.01).div(inverse);
            let exponent = ratio.e.div_euclid(8);
            let mantissa = libm::ldexp(ratio.m, ratio.e.rem_euclid(8));
            libm::ldexp(pow_eighth(mantissa, false), exponent)
        } else if max_inverse < 1.0e-15 {
            max(1.0e-6, 0.001 * h.abs())
        } else {
            pow_eighth(0.01 / max_inverse, false)
        };
        let mut step = max(min(100.0 * h.abs(), h1), 1.0e-12 * time.abs());
        if step == 0.0 && first_guess == 0.0 {
            // A first guess below the binary64 range leaves the bound
            // `100 |h|` at zero, and at time zero nothing else lifts the
            // step. The smallest positive step stands in for it, so a zero
            // minimum step still advances time; a positive minimum step
            // bounds the step as before.
            step = f64::from_bits(1);
        }
        let bounded = min(max(step, self.min_step), self.max_step);
        Ok(if forward { bounded } else { -bounded })
    }

    fn filter_step(
        &self,
        step: f64,
        forward: bool,
        final_step: bool,
    ) -> Result<f64, PropagationError> {
        let mut magnitude = step.abs();
        if magnitude < self.min_step {
            if !final_step {
                return Err(PropagationError::NumericalFailure(
                    MINIMUM_STEP_ERROR.into(),
                ));
            }
            magnitude = self.min_step;
        }
        let bounded = min(magnitude, self.max_step);
        Ok(if forward { bounded } else { -bounded })
    }
}

fn scaled_ratio(value: f64, scale: f64) -> ScaledF64 {
    ScaledF64::from_f64(value).div(ScaledF64::from_f64(scale))
}

fn scaled_squares(values: impl Iterator<Item = ScaledF64>) -> ScaledF64 {
    values.fold(ScaledF64::ZERO, |sum, value| sum.add(value.mul(value)))
}

fn combine(out: &mut [f64], state: &[f64], h: f64, weights: &[f64], rates: &[Vec<f64>; STAGES]) {
    for (i, value) in out.iter_mut().enumerate() {
        let mut sum = rates[0][i] * weights[0];
        for (stage, &weight) in weights.iter().enumerate().skip(1) {
            sum += rates[stage][i] * weight;
        }
        *value = state[i] + h * sum;
    }
}

fn error_norm(
    state: &[f64],
    candidate: &[f64],
    rates: &[Vec<f64>; STAGES],
    step: f64,
    primary: usize,
    tolerance: &impl Fn(usize, f64) -> f64,
) -> f64 {
    let mut error1 = 0.0;
    let mut error2 = 0.0;
    let mut constant_rate_error = false;
    for i in 0..primary {
        let mut sum1 = E1[0] * rates[0][i];
        let mut sum2 = E2[0] * rates[0][i];
        for (index, &stage) in ERROR_STAGES.iter().enumerate().skip(1) {
            sum1 += E1[index] * rates[stage][i];
            sum2 += E2[index] * rates[stage][i];
        }
        let tol = tolerance(i, max(state[i].abs(), candidate[i].abs()));
        let ratio1 = sum1 / tol;
        let ratio2 = sum2 / tol;
        constant_rate_error |= step.abs() * ratio1.abs() >= 1.0
            && ERROR_STAGES
                .iter()
                .all(|&stage| rates[stage][i] == rates[0][i]);
        error1 += ratio1 * ratio1;
        error2 += ratio2 * ratio2;
    }
    let mut denominator = error1 + 0.01 * error2;
    if denominator <= 0.0 {
        denominator = 1.0;
    }
    let error = step.abs() * error1 / (primary as f64 * denominator).sqrt();
    if error.is_finite() && denominator.is_finite() && !constant_rate_error {
        return error;
    }
    let sum = |weights: [f64; 8]| {
        scaled_squares((0..primary).map(|i| {
            // The embedded error weights sum to zero in exact arithmetic.
            let reference = ScaledF64::from_f64(rates[0][i]);
            let defect =
                ERROR_STAGES
                    .iter()
                    .zip(weights)
                    .fold(ScaledF64::ZERO, |sum, (&stage, weight)| {
                        let difference = ScaledF64::from_f64(rates[stage][i]).sub(reference);
                        sum.add(difference.mul(ScaledF64::from_f64(weight)))
                    });
            defect.div(ScaledF64::from_f64(tolerance(
                i,
                max(state[i].abs(), candidate[i].abs()),
            )))
        }))
    };
    let error1 = sum(E1);
    let error2 = sum(E2);
    if error1.is_zero() && error2.is_zero() {
        return 0.0;
    }
    let denominator = error1.add(ScaledF64::from_f64(0.01).mul(error2));
    ScaledF64::from_f64(step.abs())
        .mul(error1)
        .div(ScaledF64::from_f64(primary as f64).mul(denominator).sqrt())
        .to_f64()
}

fn interpolate(
    previous: &[f64],
    current: &[f64],
    rates: &[Vec<f64>; STAGES],
    start: f64,
    end: f64,
    time: f64,
) -> Vec<f64> {
    let h = end - start;
    if h.abs() <= ulp(end) {
        return current.to_vec();
    }
    let theta_h = time - start;
    let theta = theta_h / h;
    let eta = 1.0 - theta;
    let (base, f0, f1, f2) = if theta <= 0.5 {
        let f1 = theta_h * eta;
        (previous, theta_h, f1, f1 * theta)
    } else {
        let f0 = -(end - time);
        let f1 = -f0 * theta;
        (current, f0, f1, f1 * theta)
    };
    let f3 = f2 * eta;
    let f4 = f3 * theta;
    let f5 = f4 * eta;
    let f6 = f5 * theta;
    let weights: [f64; STAGES] = std::array::from_fn(|i| {
        f0 * D[0][i]
            + f1 * D[1][i]
            + f2 * D[2][i]
            + f3 * D[3][i]
            + f4 * D[4][i]
            + f5 * D[5][i]
            + f6 * D[6][i]
    });
    let mut out = base.to_vec();
    for (stage, &weight) in weights.iter().enumerate() {
        for (value, &rate) in out.iter_mut().zip(&rates[stage]) {
            *value += weight * rate;
        }
    }
    out
}

fn interpolate_acceleration(
    rates: &[Vec<f64>; STAGES],
    start: f64,
    end: f64,
    time: f64,
) -> [f64; 3] {
    if rates[0].len() < 6 {
        return [0.0; 3];
    }
    let h = end - start;
    if h.abs() <= ulp(end) {
        return [rates[12][3], rates[12][4], rates[12][5]];
    }
    let theta = (time - start) / h;
    let two_theta = 2.0 * theta;
    let theta2 = theta * theta;
    let dot1 = 1.0 - two_theta;
    let dot2 = theta * (2.0 - 3.0 * theta);
    let dot3 = two_theta * (theta * (two_theta - 3.0) + 1.0);
    let dot4 = theta2 * (theta * (5.0 * theta - 8.0) + 3.0);
    let dot5 = theta2 * (theta * (theta * (15.0 - 6.0 * theta) - 12.0) + 3.0);
    let dot6 = theta2 * (theta * (theta * (theta * (18.0 - 7.0 * theta) - 15.0) + 4.0));
    let mut out = [0.0; 3];
    for (stage, rate) in rates.iter().enumerate() {
        let q = D[0][stage]
            + dot1 * D[1][stage]
            + dot2 * D[2][stage]
            + dot3 * D[3][stage]
            + dot4 * D[4][stage]
            + dot5 * D[5][stage]
            + dot6 * D[6][stage];
        for axis in 0..3 {
            out[axis] += q * rate[axis + 3];
        }
    }
    out
}

fn ulp(time: f64) -> f64 {
    let magnitude = time.abs();
    if magnitude == f64::MAX {
        magnitude - magnitude.next_down()
    } else {
        magnitude.next_up() - magnitude
    }
}

fn numerical_failure(detail: &str) -> PropagationError {
    PropagationError::NumericalFailure(format!("Dormand–Prince 8(5,3): {detail}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_rate_integrates_with_extreme_absolute_tolerance() {
        let solution = DormandPrince853::new(0.0, 1.0, 100)
            .integrate(0.0, &[1.0], &[1.0], &[1e-160], &[0.0], |_, _, rate| {
                rate[0] = 1.0;
                Ok(())
            })
            .unwrap();
        // The exact trajectory is 1 + t. The accepted steps accumulate
        // rounded state increments, so allow one ULP at the endpoint.
        assert!(solution[0][0].to_bits().abs_diff(2.0_f64.to_bits()) <= 1);
    }

    #[test]
    fn an_underflowing_first_guess_advances_time_with_a_zero_minimum_step() {
        // Scaled by the tolerance, |y| / |y'| is 1e-323, so the first guess
        // 0.01 |y| / |y'| is below the binary64 range and becomes zero.
        let rate = |_: f64, _: &[f64], dy: &mut [f64]| {
            dy[0] = 1.0e303;
            Ok(())
        };
        let run = |min_step: f64| {
            let mut steps = Vec::new();
            let (samples, _) = DormandPrince853::new(min_step, 1.0e-300, 100)
                .integrate_steps(
                    0.0,
                    &[1.0e-20],
                    &[1.0e-300],
                    &[1.0e-20],
                    &[0.0],
                    rate,
                    |time, state| {
                        assert!(state.is_some());
                        steps.push(time);
                    },
                )
                .unwrap_or_else(|error| panic!("min_step {min_step:e}: {error:?}"));
            (samples[0][0], steps)
        };

        // With a zero minimum step the first step is the smallest positive
        // one. The rate is constant, so the error estimate vanishes and each
        // accepted step grows the next tenfold; the subnormal times are
        // exact sums of 10^k units of 2^-1074.
        let (state, steps) = run(0.0);
        assert_eq!(
            steps[..4].iter().map(|t| t.to_bits()).collect::<Vec<_>>(),
            [1, 11, 111, 1_111]
        );
        assert_eq!(
            steps.last().map(|t| t.to_bits()),
            Some(1.0e-300_f64.to_bits())
        );
        // Regression lock: no reference evaluates a first guess below the
        // binary64 range. The exact trajectory is 1e-20 + 1e303 t, 1000 at
        // 1e-300 to within 1e-20.
        assert_eq!(state.to_bits(), 0x408f_3fff_ffff_fffe);

        // A positive minimum step bounds the first step as before.
        let (state, steps) = run(1.0e-305);
        assert_eq!(steps[0].to_bits(), 1.0e-305_f64.to_bits());
        assert_eq!(state.to_bits(), 0x408f_3fff_ffff_fffd);
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn dense_interpolation_at_one_ulp_returns_the_current_state() {
        // Generated by fixtures-generators/orekit_orbit_parameter_oracle/generate.sh --hipparchus-dp853
        // directly from Hipparchus 4.0.3 DormandPrince853StateInterpolator.
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/orbit_determination/hipparchus_dp853.json"
        ))
        .unwrap();
        let bits =
            |hex: &serde_json::Value| u64::from_str_radix(hex.as_str().unwrap(), 16).unwrap();
        let start = 1.0_f64;
        let rates = std::array::from_fn(|_| vec![0.0]);
        for entry in fixture["one_ulp_returns"].as_array().unwrap() {
            let end = f64::from_bits(bits(&entry["end"]));
            let expected = bits(&entry["state"]);
            let state = interpolate(&[1.0], &[2.0], &rates, start, end, start);
            assert_eq!(state[0].to_bits(), expected);
        }
    }

    #[test]
    fn final_step_uses_hipparchus_strict_ulp_test() {
        for (target, expected_steps) in [(1.0_f64, 1), (1.5, 2)] {
            let before_target = target.next_down();
            let integrator = DormandPrince853::new(before_target, before_target, 4);
            let mut steps = Vec::new();
            let (samples, end) = integrator
                .integrate_steps(
                    0.0,
                    &[0.0],
                    &[target],
                    &[1.0],
                    &[0.0],
                    |_, _, rate| {
                        rate[0] = -0.25;
                        Ok(())
                    },
                    |t, state| {
                        assert!(state.is_some());
                        steps.push(t.to_bits());
                    },
                )
                .unwrap();
            assert_eq!(steps.len(), expected_steps);
            assert_eq!(steps[0], before_target.to_bits());
            assert_eq!(samples[0][0].to_bits(), end[0].to_bits());
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn hipparchus_dense_states_and_secondary_equations() {
        // Primary oscillator and the integral of its squared displacement.
        // Expected bits are generated by
        // fixtures-generators/orekit_orbit_parameter_oracle/generate.sh --hipparchus-dp853
        // from Hipparchus 4.0.3 DormandPrince853Integrator.
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/orbit_determination/hipparchus_dp853.json"
        ))
        .unwrap();
        let bits =
            |hex: &serde_json::Value| u64::from_str_radix(hex.as_str().unwrap(), 16).unwrap();
        for case in fixture["dense_cases"].as_array().unwrap() {
            let start = f64::from_bits(bits(&case["start"]));
            let times: Vec<f64> = case["times"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| f64::from_bits(bits(t)))
                .collect();
            let expected_evals = case["evaluations"].as_u64().unwrap() as usize;
            let expected: Vec<Vec<u64>> = case["states"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row.as_array().unwrap().iter().map(bits).collect())
                .collect();
            let mut evaluations = 0;
            let states = DormandPrince853::new(1.0e-6, 2.0, 1000)
                .integrate(
                    start,
                    &[1.25, -0.125, 0.0],
                    &times,
                    &[1.0e-10, 2.0e-11],
                    &[2.0e-12, 1.0e-11],
                    |t, y, dy| {
                        evaluations += 1;
                        dy.copy_from_slice(&[y[1], -7.0 * y[0] + 0.25 * t, y[0] * y[0]]);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(evaluations, expected_evals);
            for (state, expected_bits) in states.iter().zip(expected) {
                assert_eq!(
                    state.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected_bits
                );
            }
        }
    }
}
