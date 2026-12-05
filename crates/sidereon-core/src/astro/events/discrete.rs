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
