//! Detector states for Hipparchus derivative-reset events.
//!
//! The event state and Brent solver follow Hipparchus 4.0.3.
//! Copyright Apache Software Foundation and Hipparchus contributors.
//! Licensed under Apache-2.0.

use crate::astro::error::PropagationError;
use crate::astro::math::fast_math::precision_equals_1ulp;

const MAX_CHECK: f64 = 60.0;
pub(crate) const ECLIPSE_THRESHOLD: f64 = 1.0e-7;
const MAX_EVALUATIONS: usize = 100;

pub(super) type Reset<'a> =
    dyn FnMut(usize, f64, &mut [f64], [f64; 3], bool) -> Result<f64, PropagationError> + 'a;

type Evaluator<'a> = dyn FnMut(usize, f64, &[f64]) -> Result<f64, PropagationError> + 'a;

pub(crate) struct EclipseEvents<'a> {
    detectors: Vec<Detector>,
    evaluate: &'a mut Evaluator<'a>,
    pub(super) reset: &'a mut Reset<'a>,
}

#[derive(Clone, Copy)]
struct Point {
    time: f64,
    g: f64,
}

struct Detector {
    start: Point,
    positive: bool,
    sign_known: bool,
    pending: Option<(f64, Point)>,
    earliest: f64,
    cached: Point,
}

impl Detector {
    fn value(
        &mut self,
        time: f64,
        state: &[f64],
        g: &mut impl FnMut(f64, &[f64]) -> Result<f64, PropagationError>,
    ) -> Result<Point, PropagationError> {
        if time != self.cached.time {
            let value = g(time, state)?;
            if !value.is_finite() {
                return Err(failure("non-finite switching function"));
            }
            self.cached = Point { time, g: value };
        }
        Ok(self.cached)
    }

    fn plateau_end(
        &mut self,
        mut zero: Point,
        mut nonzero: Point,
        g: &mut impl FnMut(&mut Self, f64) -> Result<Point, PropagationError>,
    ) -> Result<(Point, Point), PropagationError> {
        while (nonzero.time - zero.time).abs() > ECLIPSE_THRESHOLD {
            let middle = zero.time + 0.5 * (nonzero.time - zero.time);
            if middle == zero.time || middle == nonzero.time {
                break;
            }
            let point = g(self, middle)?;
            if point.g == 0.0 {
                zero = point;
            } else {
                nonzero = point;
            }
        }
        Ok((zero, nonzero))
    }

    fn find_crossing(
        &mut self,
        a: Point,
        b: Point,
        forward: bool,
        end: f64,
        g: &mut impl FnMut(&mut Self, f64) -> Result<Point, PropagationError>,
    ) -> Result<bool, PropagationError> {
        if !(a.g == 0.0 || b.g == 0.0 || (a.g > 0.0 && b.g < 0.0) || (a.g < 0.0 && b.g > 0.0)) {
            return Err(failure("root bracket is invalid"));
        }
        let before = |a, b| if forward { a < b } else { a > b };
        let next = |t: f64| if forward { t.next_up() } else { t.next_down() };
        let shift = |t: f64| {
            if forward {
                let shifted = t + ECLIPSE_THRESHOLD;
                if shifted - t > ECLIPSE_THRESHOLD {
                    shifted.next_down()
                } else {
                    shifted
                }
            } else {
                let shifted = t - ECLIPSE_THRESHOLD;
                if t - shifted > ECLIPSE_THRESHOLD {
                    shifted.next_up()
                } else {
                    shifted
                }
            }
        };
        let limit_shift = |t| {
            let shifted = shift(t);
            if before(shifted, b.time) {
                shifted
            } else {
                b.time
            }
        };
        let end_bounded = |t| if before(end, t) { end } else { t };

        let mut probe = a;
        let mut left = Point {
            time: f64::NAN,
            g: f64::NAN,
        };
        let mut right = Point {
            time: a.time,
            g: 0.0,
        };
        if a.time == b.time {
            left = a;
            right = g(self, end_bounded(shift(left.time)))?;
        } else if a.g != 0.0 && b.g == 0.0 {
            left = b;
            right = g(self, end_bounded(shift(left.time)))?;
        } else if a.g != 0.0 {
            let revised = g(self, a.time)?;
            if (a.g > 0.0) != (revised.g > 0.0) {
                let shifted = g(self, limit_shift(a.time))?;
                if (shifted.g > 0.0) == self.positive {
                    probe = shifted;
                } else {
                    left = Point {
                        time: a.time,
                        g: revised.g,
                    };
                    right = shifted;
                }
            }
        }
        while (right.g == 0.0 || (right.g > 0.0) == self.positive) && before(right.time, b.time) {
            if probe.g == 0.0 {
                left = probe;
                right = g(self, limit_shift(left.time))?;
                if right.g == 0.0 && b.g != 0.0 {
                    (left, right) = self.plateau_end(right, b, g)?;
                }
            } else if forward {
                (left, right) = brent(probe.time, b.time, |t| g(self, t))?;
            } else {
                (right, left) = brent(b.time, probe.time, |t| g(self, t))?;
            }
            if left.time == right.time {
                let after = end_bounded(next(right.time));
                if after == right.time && right.g == 0.0 {
                    return Ok(false);
                }
                right = g(self, after)?;
            }
            if !before(left.time, right.time) {
                return Err(failure("root bracket does not advance"));
            }
            probe = right;
        }
        if right.g == 0.0 || (right.g > 0.0) == self.positive {
            Ok(false)
        } else {
            let increasing = !self.positive;
            if left.time.is_nan()
                || left.g.is_nan()
                || right.time.is_nan()
                || right.g.is_nan()
                || (right.g > 0.0) != increasing
                || increasing != (b.g >= a.g)
            {
                return Err(failure("inconsistent root crossing"));
            }
            self.pending = Some((left.time, right));
            Ok(true)
        }
    }

    fn advance(
        &mut self,
        at: Point,
        forward: bool,
        end: f64,
        g: &mut impl FnMut(&mut Self, f64) -> Result<Point, PropagationError>,
    ) -> Result<bool, PropagationError> {
        let before = |a, b| if forward { a < b } else { a > b };
        if !self.sign_known || (self.start.g == 0.0 && at.g == 0.0) {
            self.start = at;
            if at.g != 0.0 {
                self.sign_known = true;
                self.positive = at.g > 0.0;
            }
            return Ok(false);
        }
        if let Some((pending_time, _)) = self.pending {
            if before(pending_time, at.time) {
                return Err(failure("event state advanced past pending event"));
            }
        }
        if (at.g > 0.0) == self.positive {
            self.start.g = at.g;
        } else {
            let pending = self.pending.map(|(time, _)| time);
            if self.find_crossing(self.start, at, forward, end, g)?
                && pending != self.pending.map(|(time, _)| time)
            {
                return Ok(true);
            }
        }
        self.start.time = at.time;
        Ok(false)
    }
}

impl<'a> EclipseEvents<'a> {
    pub(crate) fn new(
        count: usize,
        evaluate: &'a mut Evaluator<'a>,
        reset: &'a mut Reset<'a>,
    ) -> Self {
        let unset = Point {
            time: f64::NAN,
            g: f64::NAN,
        };
        let detectors = (0..count)
            .map(|_| Detector {
                start: unset,
                positive: true,
                sign_known: false,
                pending: None,
                earliest: f64::NAN,
                cached: unset,
            })
            .collect();
        Self {
            detectors,
            evaluate,
            reset,
        }
    }

    pub(super) fn first_crossing(
        &mut self,
        start: f64,
        state: &[f64],
        end: f64,
        candidate: &[f64],
        interpolate: impl Fn(f64) -> Result<Vec<f64>, PropagationError>,
    ) -> Result<Option<(usize, f64)>, PropagationError> {
        let forward = end > start;
        let before = |a, b| if forward { a < b } else { a > b };
        for (index, detector) in self.detectors.iter_mut().enumerate() {
            let mut evaluate = |time, y: &[f64]| (self.evaluate)(index, time, y);
            let mut at = |d: &mut Detector, time, state: Option<&[f64]>| {
                if let Some(state) = state {
                    d.value(time, state, &mut evaluate)
                } else {
                    d.value(time, &interpolate(time)?, &mut evaluate)
                }
            };
            if detector.start.time.is_nan() {
                detector.start = at(detector, start, Some(state))?;
                if detector.start.g == 0.0 {
                    let t = detector.start.time;
                    let mut next = t + if forward {
                        0.5 * ECLIPSE_THRESHOLD
                    } else {
                        -0.5 * ECLIPSE_THRESHOLD
                    };
                    if next == t {
                        next = if forward { t.next_up() } else { t.next_down() };
                    }
                    detector.start = if before(next, end) {
                        at(detector, next, None)?
                    } else {
                        at(detector, end, Some(candidate))?
                    };
                }
                if detector.start.g != 0.0 {
                    detector.sign_known = true;
                    detector.positive = detector.start.g > 0.0;
                }
            }
            detector.pending = None;
            if (end - detector.start.time).abs() < ECLIPSE_THRESHOLD {
                continue;
            }
            let mut a = detector.start;
            let mut checked = start;
            while checked != end {
                let dt = end - checked;
                let n = ((dt.abs() / MAX_CHECK).ceil() as i32).max(1);
                let b = if n == 1 {
                    at(detector, end, Some(candidate))?
                } else {
                    at(detector, checked + dt / f64::from(n), None)?
                };
                if !detector.sign_known && b.g != 0.0 {
                    let (_, first_nonzero) =
                        detector.plateau_end(a, b, &mut |d, t| at(d, t, None))?;
                    detector.sign_known = true;
                    detector.positive = first_nonzero.g > 0.0;
                    detector.start = first_nonzero;
                    a = first_nonzero;
                }
                if !detector.sign_known || (a.g == 0.0 && b.g == 0.0) {
                    a = b;
                } else if b.g == 0.0 || detector.positive != (b.g > 0.0) {
                    if detector.find_crossing(a, b, forward, end, &mut |d, t| at(d, t, None))? {
                        break;
                    }
                } else {
                    a = b;
                }
                checked = b.time;
            }
        }

        // Accept the earliest event only after every other detector can advance
        // to it. A change of bracket can expose an earlier crossing.
        loop {
            let first = self
                .detectors
                .iter()
                .enumerate()
                .filter_map(|(i, detector)| detector.pending.map(|(time, _)| (i, time)))
                .reduce(|a, b| if before(b.1, a.1) { b } else { a });
            let time = first.map_or(end, |(_, time)| time);
            let event_state;
            let at = if first.is_some() {
                event_state = interpolate(time)?;
                &event_state
            } else {
                candidate
            };
            let mut retry = false;
            for (index, detector) in self.detectors.iter_mut().enumerate() {
                if first.is_some_and(|(current, _)| index == current) {
                    continue;
                }
                if before(time, detector.earliest) {
                    detector.start.time = time;
                    continue;
                }
                let mut evaluate = |t, y: &[f64]| (self.evaluate)(index, t, y);
                let point = detector.value(time, at, &mut evaluate)?;
                if detector.earliest.is_nan() && before(time, detector.start.time) {
                    detector.sign_known = false;
                }
                if detector.advance(point, forward, end, &mut |d, t| {
                    d.value(t, &interpolate(t)?, &mut evaluate)
                })? {
                    retry = true;
                    if first.is_some() {
                        break;
                    }
                }
            }
            if retry {
                continue;
            }
            if let Some((index, time)) = first {
                let detector = &mut self.detectors[index];
                let (_, after) = detector.pending.take().unwrap();
                let increasing = !detector.positive;
                detector.start = after;
                detector.earliest = after.time;
                detector.positive = increasing;
                if !(after.g == 0.0 || detector.positive == (after.g > 0.0)) {
                    return Err(failure("inconsistent post-event sign"));
                }
                return Ok(Some((index, time)));
            }
            return Ok(None);
        }
    }
}

// Hipparchus 4.0.3 fifth-order bracketing Brent solver, with zero relative
// and function-value tolerances and an absolute time threshold.
fn brent(
    min: f64,
    max: f64,
    mut g: impl FnMut(f64) -> Result<Point, PropagationError>,
) -> Result<(Point, Point), PropagationError> {
    if min >= max {
        return Err(failure("endpoints do not form an interval"));
    }
    let start = min + 0.5 * (max - min);
    if start < min || max < start {
        return Err(failure("start point not in interval"));
    }
    let mut remaining = MAX_EVALUATIONS;
    let mut evaluate = |t| {
        if remaining == 0 {
            return Err(failure("root evaluation limit"));
        }
        remaining -= 1;
        g(t)
    };
    let middle = evaluate(start)?;
    if middle.g == 0.0 {
        return Ok((middle, middle));
    }
    let low = evaluate(min)?;
    if low.g == 0.0 {
        return Ok((low, low));
    }
    let mut points = Vec::with_capacity(6);
    let mut sign;
    if low.g * middle.g < 0.0 {
        points.extend([low, middle]);
        sign = 1;
    } else {
        let high = evaluate(max)?;
        if high.g == 0.0 {
            return Ok((high, high));
        }
        if middle.g * high.g < 0.0 {
            points.extend([low, middle, high]);
            sign = 2;
        } else {
            return Err(failure("root is not bracketed"));
        }
    }
    let (mut a, mut b) = (points[sign - 1], points[sign]);
    let (mut age_a, mut age_b) = (0_u32, 0_u32);
    loop {
        if b.time - a.time <= ECLIPSE_THRESHOLD || precision_equals_1ulp(a.time, b.time) {
            return Ok((a, b));
        }
        let target = if age_a >= 2 {
            aged_target(age_a, a.g, b.g)
        } else if age_b >= 2 {
            aged_target(age_b, b.g, a.g)
        } else {
            0.0
        };
        let mut start = 0;
        let mut end = points.len();
        let time = loop {
            let trial = inverse_interpolation(target, &points[start..end]);
            if a.time < trial && trial < b.time {
                break trial;
            }
            if sign - start >= end - sign {
                start += 1;
            } else {
                end -= 1;
            }
            if end - start <= 1 {
                start = sign - 1;
                end = sign;
                break a.time + 0.5 * (b.time - a.time);
            }
        };
        let trial = evaluate(time)?;
        if trial.g == 0.0 {
            return Ok((trial, trial));
        }
        if points.len() > 2 && end - start != points.len() {
            points.truncate(end);
            points.drain(..start);
            sign -= start;
        } else if points.len() == 6 {
            if sign >= 3 {
                points.remove(0);
                sign -= 1;
            } else {
                points.pop();
            }
        }
        points.insert(sign, trial);
        if trial.g * a.g <= 0.0 {
            b = trial;
            age_a += 1;
            age_b = 0;
        } else {
            a = trial;
            age_b += 1;
            age_a = 0;
            sign += 1;
        }
    }
}

fn aged_target(age: u32, held: f64, moved: f64) -> f64 {
    let p = age - 2;
    let fixed = f64::from(1_i32.wrapping_shl(p).wrapping_sub(1));
    let changing = f64::from(p + 1);
    (fixed * held - changing * 0.0625 * moved) / (fixed + changing)
}

fn inverse_interpolation(y: f64, points: &[Point]) -> f64 {
    let mut x = [0.0; 6];
    for (value, point) in x.iter_mut().zip(points) {
        *value = point.time;
    }
    for delta in 1..points.len() {
        for j in (delta..points.len()).rev() {
            x[j] = (x[j] - x[j - 1]) / (points[j].g - points[j - delta].g);
        }
    }
    x.iter()
        .zip(points)
        .rev()
        .fold(0.0, |value, (&x, point)| x + value * (y - point.g))
}

fn failure(detail: &str) -> PropagationError {
    PropagationError::NumericalFailure(format!("eclipse event: {detail}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_plateau_can_span_an_entire_step() {
        for direction in [1.0, -1.0] {
            let bound = std::cell::Cell::new(1.0);
            let mut eval = |_: usize, time: f64, _: &[f64]| {
                let t = direction * time;
                assert!((0.0..=bound.get()).contains(&t));
                Ok(if t <= 1.0 { 0.0 } else { t - 2.5 })
            };
            let mut reset = |_: usize, t: f64, _: &mut [f64], _: [f64; 3], _: bool| Ok(t);
            let mut events = EclipseEvents::new(1, &mut eval, &mut reset);
            let mut step = |start, end| {
                bound.set(end);
                events
                    .first_crossing(direction * start, &[], direction * end, &[], |_| Ok(vec![]))
                    .unwrap()
            };
            assert_eq!(step(0.0, 1.0), None);
            assert_eq!(step(1.0, 2.0), None);
            assert_eq!(
                step(2.0, 3.0).unwrap().1.to_bits(),
                (direction * 2.5).to_bits()
            );
        }
    }

    #[test]
    fn a_crossing_can_follow_an_initial_plateau_within_one_step() {
        let mut eval = |_: usize, time: f64, _: &[f64]| {
            assert!((0.0..=1.0).contains(&time));
            Ok(if time <= 0.5 { 0.0 } else { time - 0.75 })
        };
        let mut reset = |_: usize, t: f64, _: &mut [f64], _: [f64; 3], _: bool| Ok(t);
        let mut events = EclipseEvents::new(1, &mut eval, &mut reset);
        let crossing = events
            .first_crossing(0.0, &[], 1.0, &[], |_| Ok(vec![]))
            .unwrap()
            .unwrap();
        assert_eq!(crossing.1.to_bits(), 0.75_f64.to_bits());
    }

    #[test]
    fn brent_rejects_nan_and_invalid_intervals() {
        // NaN at midpoint must fail instead of falling through to a finite root.
        let err = brent(0.0, 2.0, |t| {
            let g = if t == 1.0 {
                f64::NAN
            } else if t < 1.0 {
                -1.0
            } else {
                1.0
            };
            Ok(Point { time: t, g })
        });
        assert!(matches!(err, Err(PropagationError::NumericalFailure(_))));

        // NaN at low endpoint with same-sign middle/high must fail.
        let err = brent(0.0, 2.0, |t| {
            let g = if t == 0.0 { f64::NAN } else { 1.0 };
            Ok(Point { time: t, g })
        });
        assert!(matches!(err, Err(PropagationError::NumericalFailure(_))));

        // NaN at high endpoint with same-sign low/middle must fail.
        let err = brent(0.0, 2.0, |t| {
            let g = if t == 2.0 { f64::NAN } else { 1.0 };
            Ok(Point { time: t, g })
        });
        assert!(matches!(err, Err(PropagationError::NumericalFailure(_))));

        // Inverted or degenerate interval must fail.
        let err = brent(2.0, 1.0, |t| Ok(Point { time: t, g: t }));
        assert!(matches!(err, Err(PropagationError::NumericalFailure(_))));
        let err = brent(1.0, 1.0, |t| Ok(Point { time: t, g: t }));
        assert!(matches!(err, Err(PropagationError::NumericalFailure(_))));
    }

    #[test]
    fn first_crossing_rejects_nan_switching_function() {
        let mut eval = |_: usize, t: f64, _: &[f64]| Ok(if t >= 1.0 { f64::NAN } else { 1.0 });
        let mut reset = |_: usize, t: f64, _: &mut [f64], _: [f64; 3], _: bool| Ok(t);
        let mut events = EclipseEvents::new(1, &mut eval, &mut reset);
        let err = events.first_crossing(0.0, &[0.0], 2.0, &[2.0], |t| Ok(vec![t]));
        assert!(matches!(err, Err(PropagationError::NumericalFailure(_))));
    }

    #[test]
    fn brent_converges_on_one_ulp_bracket_across_zero() {
        let min = -f64::from_bits(1);
        let max = 0.0_f64;
        let (a, b) = brent(min, max, |t| {
            let g = if t < 0.0 { -1.0 } else { 1.0 };
            Ok(Point { time: t, g })
        })
        .unwrap();
        assert_eq!(a.time.to_bits(), min.to_bits());
        assert_eq!(b.time.to_bits(), max.to_bits());
    }
}
