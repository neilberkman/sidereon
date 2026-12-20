use crate::astro::math::{f64_cmp_nan_last, f64_max};

pub(crate) fn linspace(start: f64, end: f64, count: usize) -> Vec<f64> {
    linspace_points(start, end, count as u64).collect()
}

pub(crate) fn linspace_points(start: f64, end: f64, count: u64) -> impl Iterator<Item = f64> {
    let step = (end - start) / (count - 1) as f64;
    (0..count - 1)
        .map(move |i| i as f64 * step + start)
        .chain(std::iter::once(end))
}

fn subdivide(points: &[f64], brackets: impl Iterator<Item = usize>, num: usize) -> Vec<f64> {
    let weights = linspace(0.0, 1.0, num);
    brackets
        .flat_map(|i| {
            weights
                .iter()
                .rev()
                .zip(&weights)
                .map(move |(&a, &b)| points[i] * a + points[i + 1] * b)
        })
        .collect()
}

pub(crate) fn transitions<T: Copy + PartialEq, E>(
    mut points: Vec<f64>,
    epsilon: f64,
    num: usize,
    mut evaluate: impl FnMut(f64) -> Result<T, E>,
) -> Result<Vec<(f64, T, T)>, E> {
    loop {
        let states = points
            .iter()
            .copied()
            .map(&mut evaluate)
            .collect::<Result<Vec<_>, _>>()?;
        let changes: Vec<_> = states
            .windows(2)
            .enumerate()
            .filter_map(|(i, pair)| (pair[0] != pair[1]).then_some(i))
            .collect();
        if changes
            .iter()
            .all(|&i| points[i + 1] - points[i] <= epsilon)
        {
            return Ok(changes
                .into_iter()
                .map(|i| (points[i + 1], states[i], states[i + 1]))
                .collect());
        }
        let next = subdivide(&points, changes.iter().copied(), num);
        if next == points {
            return Ok(changes
                .into_iter()
                .map(|i| (points[i + 1], states[i], states[i + 1]))
                .collect());
        }
        points = next;
    }
}

/// Skyfield 1.54's `searchlib.find_maxima` for a function with a
/// `step_days` attribute, on TT Julian dates: the maxima of `evaluate` in
/// `[start, end]` as `(tt, value)` pairs in ascending time.
///
/// The grid holds `int((end - start) / step_days) + 3` equal steps and one
/// more beyond each end. Every bracket around a descending slope change is
/// cut into `num` points, the whole sampled sequence (brackets included that
/// are not adjacent) is searched again, and the search stops once its first
/// two samples, as a split Skyfield `Time`, lie within `epsilon`. A point
/// above both neighbours is a maximum, as is the midpoint of the samples
/// either side of a flat top; maxima outside the window are dropped, and of
/// maxima closer than `epsilon` only the first is kept.
///
/// `epsilon` is raised to the unit roundoff of the grid's largest date, at
/// which Skyfield's search would not end.
///
/// `defined` tells whether `evaluate` can be read at each of the two samples
/// one step beyond the window. A sample beyond the window that it rejects is
/// left out, and every other sample stays on the grid. Without it a maximum
/// between that window end and the second sample in from it has no bracket,
/// so where the sample nearest the end lies above the second one, a
/// golden-section search between the window end and the second sample
/// narrows to `epsilon` and reports its highest sample as a maximum when
/// that rises strictly above both ends of the search.
pub(crate) fn find_maxima<E>(
    start: f64,
    end: f64,
    step_days: f64,
    epsilon: f64,
    num: usize,
    defined: impl FnMut(f64) -> Result<bool, E>,
    mut evaluate: impl FnMut(f64) -> Result<f64, E>,
) -> Result<Vec<(f64, f64)>, E> {
    let maxima = find_maxima_with_state(
        start,
        end,
        step_days,
        epsilon,
        num,
        defined,
        |_coarse_idx, point| evaluate(point).map(|v| (v, ())),
    )?;
    Ok(maxima.into_iter().map(|(t, v, _)| (t, v)).collect())
}

/// [`find_maxima`] carrying an optional caller payload per sampled point.
///
/// The first (coarse) grid passes `Some(orig_index)` to `evaluate` so a batch
/// caller can reuse precomputed per-satellite samples on the exact coarse grid;
/// refinement points and edge crests pass `None`. Subsequent refinement
/// iterations reuse already-evaluated bracket endpoints whenever
/// `from * a + to * b` reproduces `from` or `to` bit for bit, and return
/// `Some(payload)` for strict peaks (`None` for flat-top midpoints and edge
/// crests).
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_maxima_with_state<P: Copy, E>(
    start: f64,
    end: f64,
    step_days: f64,
    epsilon: f64,
    num: usize,
    mut defined: impl FnMut(f64) -> Result<bool, E>,
    mut evaluate: impl FnMut(Option<usize>, f64) -> Result<(f64, P), E>,
) -> Result<Vec<(f64, f64, Option<P>)>, E> {
    if start >= end {
        return Ok(Vec::new());
    }
    let steps = ((end - start) / step_days) as u64 + 3;
    let real_step = (end - start) / steps as f64;
    let points = linspace(start - real_step, end + real_step, steps as usize + 2);
    let mut indexed_points: Vec<(usize, f64)> = points.into_iter().enumerate().collect();
    let epsilon = f64_max(
        epsilon,
        f64::EPSILON * f64_max((start - real_step).abs(), (end + real_step).abs()),
    );
    let mut edges = Vec::new();
    let last = indexed_points.len() - 1;
    if !defined(indexed_points[last].1)? {
        edges.push(Edge {
            end,
            nearest: indexed_points[last - 1].1,
            next: indexed_points[last - 2].1,
        });
        indexed_points.pop();
    }
    if !defined(indexed_points[0].1)? {
        edges.push(Edge {
            end: start,
            nearest: indexed_points[1].1,
            next: indexed_points[2].1,
        });
        indexed_points.remove(0);
    }
    let mut maxima = grid_maxima_with_state(indexed_points, epsilon, num, &mut evaluate)?;
    for edge in edges {
        if let Some((time, value)) =
            edge.crest(epsilon, &mut |pt| evaluate(None, pt).map(|(v, _)| v))?
        {
            maxima.push((time, value, None));
        }
    }
    maxima.sort_by(|a, b| f64_cmp_nan_last(a.0, b.0));
    maxima.retain(|&(time, _, _)| time >= start && time <= end);
    let mut previous = None;
    maxima.retain(|&(time, _, _)| {
        let keep = previous.is_none_or(|previous: f64| time - previous > epsilon);
        previous = Some(time);
        keep
    });
    Ok(maxima)
}

/// The search of [`find_maxima_with_state`] from a first grid, before the
/// maxima outside the window are dropped.
fn grid_maxima_with_state<P: Copy, E>(
    initial_points: Vec<(usize, f64)>,
    epsilon: f64,
    num: usize,
    evaluate: &mut impl FnMut(Option<usize>, f64) -> Result<(f64, P), E>,
) -> Result<Vec<(f64, f64, Option<P>)>, E> {
    let end_alpha = linspace(0.0, 1.0, num);
    let mut points: Vec<f64> = Vec::with_capacity(initial_points.len());
    let mut values: Vec<f64> = Vec::with_capacity(initial_points.len());
    let mut payloads: Vec<P> = Vec::with_capacity(initial_points.len());
    for (orig_idx, point) in initial_points {
        let (value, payload) = evaluate(Some(orig_idx), point)?;
        points.push(point);
        values.push(value);
        payloads.push(payload);
    }

    loop {
        let (first, second) = (split_tt(points[0]), split_tt(points[1]));
        if second.0 - first.0 + (second.1 - first.1) <= epsilon {
            return Ok(identify_maxima_with_state(&points, &values, &payloads));
        }
        let left = maxima_brackets(&values);
        if left.is_empty() {
            return Ok(Vec::new());
        }
        let mut next: Vec<(f64, Option<(f64, P)>)> = Vec::with_capacity(left.len() * num);
        for &i in &left {
            let (from, to) = (points[i], points[i + 1]);
            let from_bits = from.to_bits();
            let to_bits = to.to_bits();
            for (&a, &b) in end_alpha.iter().rev().zip(&end_alpha) {
                let pt = from * a + to * b;
                let pt_bits = pt.to_bits();
                let cached = if pt_bits == from_bits {
                    Some((values[i], payloads[i]))
                } else if pt_bits == to_bits {
                    Some((values[i + 1], payloads[i + 1]))
                } else {
                    None
                };
                next.push((pt, cached));
            }
        }
        next.dedup_by(|later, earlier| {
            if later.0 == earlier.0 {
                if earlier.1.is_none() {
                    earlier.1 = later.1;
                }
                true
            } else {
                false
            }
        });

        points.clear();
        values.clear();
        payloads.clear();
        points.reserve(next.len());
        values.reserve(next.len());
        payloads.reserve(next.len());
        for (pt, cached) in next {
            let (val, payload) = match cached {
                Some(pair) => pair,
                None => evaluate(None, pt)?,
            };
            points.push(pt);
            values.push(val);
            payloads.push(payload);
        }
    }
}

/// A window end whose sample one step beyond it was left out, with the two
/// grid samples nearest it.
#[derive(Clone, Copy)]
struct Edge {
    end: f64,
    nearest: f64,
    next: f64,
}

impl Edge {
    /// The maximum strictly between the window end and the second-nearest
    /// sample, where the nearest sample lies above that one.
    fn crest<E>(
        self,
        epsilon: f64,
        evaluate: &mut impl FnMut(f64) -> Result<f64, E>,
    ) -> Result<Option<(f64, f64)>, E> {
        let (nearest, next) = (evaluate(self.nearest)?, evaluate(self.next)?);
        if nearest <= next {
            return Ok(None);
        }
        let end_value = evaluate(self.end)?;
        let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
        let (span_low, span_high) = (self.end.min(self.next), self.end.max(self.next));
        let (mut low, mut high) = (span_low, span_high);
        let mut left = high - (high - low) * ratio;
        let mut right = low + (high - low) * ratio;
        let mut left_value = evaluate(left)?;
        let mut right_value = evaluate(right)?;
        while high - low > epsilon {
            let width = high - low;
            if left_value > right_value {
                high = right;
                (right, right_value) = (left, left_value);
                left = high - (high - low) * ratio;
                left_value = evaluate(left)?;
            } else {
                low = left;
                (left, left_value) = (right, right_value);
                right = low + (high - low) * ratio;
                right_value = evaluate(right)?;
            }
            if high - low >= width {
                break;
            }
        }
        let time = (low + high) / 2.0;
        let value = evaluate(time)?;
        let (time, value) = (self.nearest > span_low && self.nearest < span_high)
            .then_some((self.nearest, nearest))
            .into_iter()
            .chain([(left, left_value), (right, right_value)])
            .fold((time, value), |best, candidate| {
                if candidate.1 > best.1 {
                    candidate
                } else {
                    best
                }
            });
        Ok((value > end_value && value > next).then_some((time, value)))
    }
}

/// `divmod(tt, 1.0)`, the split `ts.tt_jd` gives a TT Julian date.
fn split_tt(tt: f64) -> (f64, f64) {
    let whole = tt.floor();
    (whole, tt - whole)
}

/// `diff(sign(diff(values)))`.
fn slope_changes(values: &[f64]) -> Vec<i8> {
    let slopes: Vec<i8> = values
        .windows(2)
        .map(|pair| slope(pair[0], pair[1]))
        .collect();
    slopes.windows(2).map(|pair| pair[1] - pair[0]).collect()
}

/// Skyfield's `_choose_brackets`: the left index of every interval either
/// side of a descending slope change, once each.
fn maxima_brackets(values: &[f64]) -> Vec<usize> {
    let mut left: Vec<usize> = slope_changes(values)
        .into_iter()
        .enumerate()
        .filter(|&(_, change)| change < 0)
        .flat_map(|(i, _)| [i, i + 1])
        .collect();
    left.dedup();
    left
}

/// Skyfield's `_identify_maxima`, sorted by time, carrying the evaluated
/// payload for strict peaks and `None` for flat-top midpoints.
fn identify_maxima_with_state<P: Copy>(
    points: &[f64],
    values: &[f64],
    payloads: &[P],
) -> Vec<(f64, f64, Option<P>)> {
    let changes = slope_changes(values);
    let mut maxima: Vec<(f64, f64, Option<P>)> = changes
        .iter()
        .enumerate()
        .filter(|&(_, &change)| change == -2)
        .map(|(i, _)| (points[i + 1], values[i + 1], Some(payloads[i + 1])))
        .collect();
    let nonzero: Vec<usize> = (0..changes.len()).filter(|&i| changes[i] != 0).collect();
    for pair in nonzero.windows(2) {
        if changes[pair[0]] == -1 && changes[pair[1]] == -1 {
            let (left, right) = (pair[0], pair[1] + 2);
            maxima.push(((points[left] + points[right]) / 2.0, values[left + 1], None));
        }
    }
    maxima.sort_by(|a, b| f64_cmp_nan_last(a.0, b.0));
    maxima
}

#[derive(Default)]
pub(crate) struct Maxima {
    pub(crate) peaks: Vec<(f64, f64)>,
    pub(crate) gaps: Vec<(f64, f64)>,
}

pub(crate) fn maxima<E>(
    points: impl Iterator<Item = f64>,
    start: f64,
    end: f64,
    epsilon: f64,
    mut evaluate: impl FnMut(f64) -> Result<Option<f64>, E>,
) -> Result<Maxima, E> {
    let mut result = Maxima::default();
    let mut brackets = scan_maxima(points.map(Some), epsilon, &mut evaluate, &mut result)?;
    let weights = linspace(0.0, 1.0, 12);
    while !brackets.is_empty() {
        let mut previous = None;
        let points = brackets
            .into_iter()
            .flat_map(|bracket| {
                weights
                    .iter()
                    .rev()
                    .zip(&weights)
                    .map(move |(&a, &b)| bracket.map(|(left, right)| left * a + right * b))
            })
            .filter(|&point| {
                let keep = point.is_none() || point != previous;
                previous = point;
                keep
            });
        brackets = scan_maxima(points, epsilon, &mut evaluate, &mut result)?;
    }
    result.peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
    result.gaps.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut gaps = result.gaps.iter().peekable();
    let mut previous = f64::NEG_INFINITY;
    result.peaks.retain(|&(time, _)| {
        if time < start || time > end {
            return false;
        }
        while let Some(&&(first, last)) = gaps.peek() {
            if first > time {
                break;
            }
            if last >= previous {
                previous = f64::NEG_INFINITY;
            }
            gaps.next();
        }
        let keep = time - previous > epsilon;
        previous = time;
        keep
    });
    Ok(result)
}

type Bracket = Option<(f64, f64)>;

fn scan_maxima<E>(
    points: impl Iterator<Item = Option<f64>>,
    epsilon: f64,
    evaluate: &mut impl FnMut(f64) -> Result<Option<f64>, E>,
    result: &mut Maxima,
) -> Result<Vec<Bracket>, E> {
    let mut brackets = Vec::new();
    let mut refined = None;
    let mut left = None;
    let mut center = None;
    let mut previous_change = None;
    let mut previous_bracket = false;
    let mut gap = None;
    for point in points {
        let sample = match point {
            Some(time) => match evaluate(time)? {
                Some(height) => {
                    if let Some(gap) = gap.take() {
                        result.gaps.push(gap);
                    }
                    Some((time, height))
                }
                None => {
                    let bounds = gap.get_or_insert((time, time));
                    bounds.1 = time;
                    None
                }
            },
            None => None,
        };
        let Some((time, height)) = sample else {
            left = None;
            center = None;
            previous_change = None;
            previous_bracket = false;
            if brackets.last().is_some_and(Option::is_some) {
                brackets.push(None);
            }
            continue;
        };
        if let Some((mid_time, mid_height)) = center {
            let refined = *refined.get_or_insert(time - mid_time <= epsilon);
            if let Some((left_time, left_height)) = left {
                let change = slope(mid_height, height) - slope(left_height, mid_height);
                if refined {
                    if change == -2 {
                        result.peaks.push((mid_time, mid_height));
                    } else if let (Some((plateau_start, plateau_height)), -1) =
                        (previous_change, change)
                    {
                        result
                            .peaks
                            .push(((plateau_start + time) / 2.0, plateau_height));
                    }
                    if change != 0 {
                        previous_change = (change == -1).then_some((left_time, mid_height));
                    }
                } else {
                    if change < 0 {
                        if !previous_bracket {
                            brackets.push(Some((left_time, mid_time)));
                        }
                        brackets.push(Some((mid_time, time)));
                    }
                    previous_bracket = change < 0;
                }
            }
        }
        left = center;
        center = sample;
    }
    if let Some(gap) = gap {
        result.gaps.push(gap);
    }
    if brackets.last() == Some(&None) {
        brackets.pop();
    }
    Ok(brackets)
}

fn slope(left: f64, right: f64) -> i8 {
    i8::from(right > left) - i8::from(right < left)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    #[test]
    fn maxima_streams_a_long_grid_by_global_index() {
        let start = 2_451_545.0;
        let end = start + 200.0;
        let count = 34_560_001;
        let mut points = linspace_points(start, end, count);
        for index in [0, 1, 2] {
            let expected = index as f64 * ((end - start) / (count - 1) as f64) + start;
            assert_eq!(points.next().unwrap().to_bits(), expected.to_bits());
        }
        assert_eq!(
            points.nth((count - 4) as usize).unwrap().to_bits(),
            end.to_bits()
        );

        let mut sampled = 0;
        let result = maxima(
            linspace_points(start, end, u64::MAX),
            start,
            end,
            0.5,
            |_| {
                sampled += 1;
                Err::<Option<f64>, _>("first sample failed")
            },
        );
        assert_eq!(result.err(), Some("first sample failed"));
        assert_eq!(sampled, 1);
    }

    #[test]
    fn a_gap_cannot_supply_a_slope_to_a_peak() {
        let heights = [Some(0.0), Some(1.0), Some(2.0), None, Some(1.0), Some(0.0)];
        for epsilon in [0.5, 1.0] {
            let found = maxima(
                linspace_points(0.0, 5.0, heights.len() as u64),
                0.0,
                5.0,
                epsilon,
                |x| Ok::<_, Infallible>(heights[x as usize]),
            )
            .unwrap();
            assert!(found.peaks.is_empty());
            assert_eq!(found.gaps, [(3.0, 3.0)]);
        }
    }

    #[test]
    fn find_maxima_with_state_caches_endpoints_and_preserves_peaks() {
        let f = |x: f64| libm::sin(2.0 * core::f64::consts::PI * (x - 2_460_000.0) * 3.0);
        let mut eval_count = 0usize;
        let with_state = find_maxima_with_state(
            2_460_000.0,
            2_460_001.0,
            0.05,
            1.0 / 86_400.0,
            12,
            |_| Ok::<_, Infallible>(true),
            |_, pt| {
                eval_count += 1;
                Ok((f(pt), pt.to_bits()))
            },
        )
        .unwrap();
        let plain = find_maxima(
            2_460_000.0,
            2_460_001.0,
            0.05,
            1.0 / 86_400.0,
            12,
            |_| Ok::<_, Infallible>(true),
            |pt| Ok::<_, Infallible>(f(pt)),
        )
        .unwrap();
        assert_eq!(with_state.len(), plain.len());
        assert!(!with_state.is_empty());
        for ((t1, v1, payload), (t2, v2)) in with_state.iter().zip(&plain) {
            assert_eq!(t1.to_bits(), t2.to_bits());
            assert_eq!(v1.to_bits(), v2.to_bits());
            if let Some(bits) = payload {
                assert_eq!(*bits, t1.to_bits());
            }
        }
        assert!(eval_count > 0);
    }
}
