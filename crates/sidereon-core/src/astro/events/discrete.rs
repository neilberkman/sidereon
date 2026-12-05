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
}
