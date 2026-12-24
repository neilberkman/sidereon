use super::{GroundStation, PassError, Satellite, SatellitePass, UtcInstant};
use crate::astro::constants::{
    astro::{AU_KM, AU_M},
    time::SECONDS_PER_DAY,
};
use crate::astro::events::discrete::{linspace, linspace_points, maxima, transitions};
use crate::astro::frames::transforms::{
    compute_theta_gmst1982, mat3_vec3_mul_unchecked, north_east_up, station_itrs_with_elevation_au,
    Ut1Gate,
};
use crate::astro::math::mat3::inline_tr;
use crate::astro::time::eop::ut1_coverage_departure;
use crate::astro::time::scales::{interpolate_delta_t, ut1_coverage};
use crate::astro::time::{Instant, ValidityMode};
use core::cell::Cell;
use core::f64::consts::TAU;

pub(super) const MAX_STEP_SECONDS: i64 = 4_320;
const TOLERANCE_SECONDS: f64 = 0.5;

pub(super) struct ExactEventPass {
    pub(super) aos: Instant,
    pub(super) los: Instant,
    pub(super) culmination: Instant,
    pub(super) aos_utc: UtcInstant,
    pub(super) los_utc: UtcInstant,
    pub(super) culmination_utc: UtcInstant,
    pub(super) max_elevation_deg: f64,
}

impl ExactEventPass {
    pub(super) fn into_satellite_pass(self) -> SatellitePass {
        SatellitePass {
            aos: self.aos_utc,
            los: self.los_utc,
            culmination: self.culmination_utc,
            max_elevation_deg: self.max_elevation_deg,
        }
    }

    pub(super) fn into_exact_satellite_pass(self) -> super::ExactSatellitePass {
        super::ExactSatellitePass {
            aos: self.aos,
            los: self.los,
            culmination: self.culmination,
            max_elevation_deg: self.max_elevation_deg,
        }
    }
}

pub(super) fn find(
    satellite: &Satellite,
    station: GroundStation,
    start: UtcInstant,
    end: UtcInstant,
    mask: f64,
    max_step_seconds: f64,
    gate: &Ut1Gate,
) -> Result<Vec<SatellitePass>, PassError> {
    find_exact(satellite, station, start, end, mask, max_step_seconds, gate).map(|passes| {
        passes
            .into_iter()
            .map(ExactEventPass::into_satellite_pass)
            .collect()
    })
}

pub(super) fn find_exact(
    satellite: &Satellite,
    station: GroundStation,
    start: UtcInstant,
    end: UtcInstant,
    mask: f64,
    max_step_seconds: f64,
    gate: &Ut1Gate,
) -> Result<Vec<ExactEventPass>, PassError> {
    let start_tt = start.event_tt();
    let end_tt = end.event_tt();
    if end_tt <= start_tt {
        return Ok(Vec::new());
    }
    let (observer, horizon) = station_frame(station);
    let coverage = ut1_coverage();
    let strict = gate.mode() == ValidityMode::Strict;
    // Rounding can put a window endpoint's TT a unit in the last place
    // outside the table that admitted the window; under strict mode such an
    // instant is evaluated at the table's limit.
    let within_coverage = |tt: f64| tt.clamp(coverage.first_jd_tt, coverage.last_jd_tt);
    let elevation = |tt| {
        let tt = if strict { within_coverage(tt) } else { tt };
        gate.note(ut1_coverage_departure(&coverage, tt))
            .map_err(super::pass_frame_error)?;
        let time = super::EventTime::new(tt);
        let Ok(state) = satellite.propagate_jd_checked_decay(time.sgp4_julian_date()) else {
            return Ok(None);
        };
        let ut1_fraction = time.fraction - interpolate_delta_t(tt) / SECONDS_PER_DAY;
        let theta = compute_theta_gmst1982(time.whole, ut1_fraction);
        let (sin, cos) = (libm::sin(theta), libm::cos(theta));
        let rotation = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]];
        let position = state.position.map(|x| x / AU_KM);
        let mut relative = mat3_vec3_mul_unchecked(&inline_tr(&rotation), &position);
        for (coordinate, site) in relative.iter_mut().zip(observer) {
            *coordinate -= site;
        }
        let [north, east, up] = mat3_vec3_mul_unchecked(&horizon, &relative);
        if !north.is_finite()
            || !east.is_finite()
            || !up.is_finite()
            || (north == 0.0 && east == 0.0 && up == 0.0)
        {
            return Err(super::invalid_pass_input("elevation", "undefined"));
        }
        Ok(Some(
            libm::atan2(up, libm::hypot(north, east)) * 360.0 / TAU,
        ))
    };

    let step_days = super::event_step_days(satellite).min(max_step_seconds / SECONDS_PER_DAY);
    let steps = (end_tt - start_tt) / step_days;
    super::check_pass_search_steps(steps, || {
        let window_days = end_tt - start_tt;
        let orbit_steps = window_days / super::event_step_days(satellite);
        super::excess_steps_field(
            satellite,
            window_days * SECONDS_PER_DAY / max_step_seconds,
            orbit_steps,
            super::mean_motion_rev_per_day(satellite),
        )
    })?;
    let steps = steps as u64 + 3;
    let step = (end_tt - start_tt) / steps as f64;
    let count = steps + 2;
    let (first, last) = (start_tt - step, end_tt + step);
    // Under strict mode the window lies inside UT1 coverage, so only the
    // exterior samples one step beyond each end can fall outside it. Such a
    // sample is left out; every other sample stays on the reference grid.
    let covered_range = coverage.first_jd_tt..=coverage.last_jd_tt;
    let covered = move |tt: f64| covered_range.contains(&tt);
    let spacing = (last - first) / (count - 1) as f64;
    let sample = |i: u64| i as f64 * spacing + first;
    let mut edges = [None, None];
    if strict {
        if !covered(first) {
            edges[0] = Some(Edge {
                end: start_tt,
                nearest: sample(1),
                next: sample(2),
            });
        }
        if !covered(last) {
            edges[1] = Some(Edge {
                end: end_tt,
                nearest: sample(count - 2),
                next: sample(count - 3),
            });
        }
    }
    let points = linspace_points(first, last, count).filter(move |&tt| !strict || covered(tt));
    let step = Step {
        days: spacing,
        turns_between: turns_between_samples(satellite),
    };
    search_exact(points, step, edges, start, end, mask, elevation)
}

/// The spacing of the samples.
#[derive(Clone, Copy)]
struct Step {
    days: f64,
    /// Whether a minimum and a crest can lie between two samples.
    turns_between: bool,
}

/// Whether a minimum and a crest of the elevation can lie less than one sampling
/// interval apart. They do where the turning Earth moves the station fast enough
/// against the satellite's own motion, which its lowest angular rate, that at
/// apogee, decides. Most such pairs in random orbits of 0.2 to 16 revolutions per day
/// were found below 3 revolutions per day at apogee, rare ones near the horizon up to
/// 4.82, and none from 5 to 8.
fn turns_between_samples(satellite: &Satellite) -> bool {
    const FASTEST_APOGEE_REV_PER_DAY: f64 = 6.0;
    let e = satellite.eccentricity();
    let rate =
        super::mean_motion_rev_per_day(satellite) * (1.0 - e * e).sqrt() / (1.0 + e) / (1.0 + e);
    rate.is_nan() || rate <= FASTEST_APOGEE_REV_PER_DAY
}

/// A window end whose exterior sample was left out, with the two grid
/// samples nearest it.
#[derive(Clone, Copy)]
struct Edge {
    end: f64,
    nearest: f64,
    next: f64,
}

impl Edge {
    /// An interior crest strictly between the window end and the second-nearest
    /// sample when the nearest sample lies above that one, which leaves a
    /// crest the sampled maxima cannot bracket without the exterior sample.
    /// A golden-section search narrows the interval to `epsilon` and accepts
    /// the highest interior sample only when it rises strictly above both
    /// interval endpoints; an elevation that cannot be computed is recorded as
    /// a gap instead.
    fn crest(
        self,
        epsilon: f64,
        elevation: &mut impl FnMut(f64) -> Result<Option<f64>, PassError>,
        gaps: &mut Vec<(f64, f64)>,
    ) -> Result<Option<(f64, f64)>, PassError> {
        let (Some(nearest), Some(next)) = (elevation(self.nearest)?, elevation(self.next)?) else {
            return Ok(None);
        };
        if nearest <= next {
            return Ok(None);
        }
        let mut probe = |time: f64, gaps: &mut Vec<(f64, f64)>| {
            let height = elevation(time)?;
            if height.is_none() {
                gaps.push((time, time));
            }
            Ok::<_, PassError>(height)
        };
        let Some(end_height) = probe(self.end, gaps)? else {
            return Ok(None);
        };
        let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
        let (span_low, span_high) = (self.end.min(self.next), self.end.max(self.next));
        let (mut low, mut high) = (span_low, span_high);
        let mut left = high - (high - low) * ratio;
        let mut right = low + (high - low) * ratio;
        let Some(mut left_height) = probe(left, gaps)? else {
            return Ok(None);
        };
        let Some(mut right_height) = probe(right, gaps)? else {
            return Ok(None);
        };
        while high - low > epsilon {
            if left_height > right_height {
                high = right;
                (right, right_height) = (left, left_height);
                left = high - (high - low) * ratio;
                let Some(height) = probe(left, gaps)? else {
                    return Ok(None);
                };
                left_height = height;
            } else {
                low = left;
                (left, left_height) = (right, right_height);
                right = low + (high - low) * ratio;
                let Some(height) = probe(right, gaps)? else {
                    return Ok(None);
                };
                right_height = height;
            }
        }
        let time = (low + high) / 2.0;
        let Some(height) = probe(time, gaps)? else {
            return Ok(None);
        };
        let (time, height) = (self.nearest > span_low && self.nearest < span_high)
            .then_some((self.nearest, nearest))
            .into_iter()
            .chain([(left, left_height), (right, right_height), (time, height)])
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        Ok((height > end_height && height > next).then_some((time, height)))
    }
}

fn station_frame(station: GroundStation) -> ([f64; 3], [[f64; 3]; 3]) {
    let latitude = station.latitude_deg / 360.0 * TAU;
    let longitude = station.longitude_deg / 360.0 * TAU;
    (
        station_itrs_with_elevation_au(latitude, longitude, station.altitude_m / AU_M),
        north_east_up(latitude, longitude),
    )
}

#[cfg(test)]
fn search(
    points: impl Iterator<Item = f64>,
    edges: [Option<Edge>; 2],
    start: UtcInstant,
    end: UtcInstant,
    mask: f64,
    elevation: impl FnMut(f64) -> Result<Option<f64>, PassError>,
) -> Result<Vec<SatellitePass>, PassError> {
    // Without the search between samples, as for fast orbits. The samples of these
    // tests are 2 s apart.
    let step = Step {
        days: 2.0 / SECONDS_PER_DAY,
        turns_between: false,
    };
    search_exact(points, step, edges, start, end, mask, elevation).map(|passes| {
        passes
            .into_iter()
            .map(ExactEventPass::into_satellite_pass)
            .collect()
    })
}

/// Skyfield 1.54's `EarthSatellite.find_events` over the samples `points`, with the
/// dips below the mask and the rises above it that its sampling does not see.
fn search_exact(
    points: impl Iterator<Item = f64>,
    step: Step,
    edges: [Option<Edge>; 2],
    start: UtcInstant,
    end: UtcInstant,
    mask: f64,
    mut elevation: impl FnMut(f64) -> Result<Option<f64>, PassError>,
) -> Result<Vec<ExactEventPass>, PassError> {
    let start_tt = start.event_tt();
    let end_tt = end.event_tt();
    let epsilon = TOLERANCE_SECONDS / SECONDS_PER_DAY;
    // The first round of the maxima search evaluates every sample as it is drawn.
    let drawn = Cell::new(f64::NAN);
    let mut turns = Turns::new([start_tt, end_tt], mask);
    let points = points.inspect(|&tt| drawn.set(tt));
    let mut maxima = maxima(points, start_tt, end_tt, epsilon, |tt| {
        let height = elevation(tt)?;
        if step.turns_between && tt == drawn.get() {
            drawn.set(f64::NAN);
            turns.push(tt, height);
        }
        Ok::<_, PassError>(height)
    })?;
    for edge in edges.into_iter().flatten() {
        if let Some(peak) = edge.crest(epsilon, &mut elevation, &mut maxima.gaps)? {
            maxima.peaks.push(peak);
        }
    }
    maxima.peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
    maxima.peaks.retain(|&(_, height)| height >= mask);
    // A plateau's reported midpoint can lie between the sampled elevations.
    for (time, _) in &maxima.peaks {
        if elevation(*time)?.is_none() {
            maxima.gaps.push((*time, *time));
        }
    }

    let anchors = std::iter::once(start_tt)
        .chain(maxima.peaks.iter().map(|&(tt, _)| tt))
        .chain(std::iter::once(end_tt));
    let mut grid = vec![start_tt];
    for tt in anchors.skip(1) {
        grid.push((grid[grid.len() - 1] + tt) / 2.0);
        grid.push(tt);
    }
    let mut gaps: Vec<_> = maxima
        .gaps
        .into_iter()
        .flat_map(|(first, last)| [first, last])
        .filter(|tt| (start_tt..=end_tt).contains(tt))
        .collect();
    // A satellite at the mask at the window start opens a pass only when
    // rising, and one that falls to the mask at the window end closes its
    // pass there.
    let before_end = grid[grid.len() - 2];
    let opening = elevation(start_tt)?;
    let starts_inside = match opening {
        Some(height) if height == mask => {
            above_nearest(start_tt, grid[1], mask, &mut elevation, &mut gaps)?
        }
        Some(height) => height > mask,
        None => false,
    };
    let closes_at_end = elevation(end_tt)? == Some(mask)
        && above_nearest(end_tt, before_end, mask, &mut elevation, &mut gaps)?;
    if !gaps.is_empty() {
        grid.extend(gaps.iter().copied());
        grid.sort_by(f64::total_cmp);
        grid.dedup();
    }
    let mut crossings = transitions(grid, epsilon, 8, |tt| {
        below(tt, mask, &mut elevation, &mut gaps)
    })?;
    let opens_above = opening.is_some_and(|height| height >= mask);
    for [from, to] in stretches_above([start_tt, end_tt], opens_above, &maxima.peaks, &crossings) {
        let Some(tt) = dip(
            [from, to],
            (step.days, epsilon, mask),
            &mut elevation,
            &mut gaps,
        )?
        else {
            continue;
        };
        crossings.extend(transitions(vec![from, tt, to], epsilon, 8, |tt| {
            below(tt, mask, &mut elevation, &mut gaps)
        })?);
    }
    unsampled_crossings(
        [start_tt, end_tt],
        opening.map(|height| height < mask),
        turns.finish(),
        &mut crossings,
        (step.days, epsilon, mask),
        &mut elevation,
        &mut gaps,
    )?;
    add_unsampled_crests(
        &mut maxima.peaks,
        &crossings,
        (starts_inside && step.turns_between).then_some(start_tt),
        closes_at_end.then_some(end_tt),
        epsilon,
        &mut elevation,
        &mut gaps,
    )?;
    let mut events: Vec<_> = maxima
        .peaks
        .into_iter()
        .map(|(tt, height)| (tt, Event::Peak(height)))
        .collect();
    events.extend(crossings.into_iter().filter_map(|(tt, before, after)| {
        let event = match (before, after) {
            (Some(false), Some(true)) => Event::Set,
            (Some(true), Some(false)) => Event::Rise,
            _ => return None,
        };
        Some((tt, event))
    }));
    events.extend(gaps.into_iter().map(|tt| (tt, Event::PropagationGap)));
    if closes_at_end {
        events.push((end_tt, Event::Close));
    }
    events.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.order().cmp(&b.1.order()))
    });

    let start_event = super::utc_instant_to_exact_instant(start);
    let end_event = super::utc_instant_to_exact_instant(end);
    let mut passes = Vec::new();
    let mut pass = opening
        .filter(|_| starts_inside)
        .map(|height| ((start_event, start), Some(((start_event, start), height))));
    for (tt, event) in events {
        let (event_time, utc) = match event {
            Event::Close => (end_event, end),
            _ => {
                let exact = super::EventTime::new(tt);
                (exact.to_tt_instant(), exact.utc().clamp(start, end))
            }
        };
        match event {
            Event::PropagationGap => pass = None,
            Event::Rise => pass = Some(((event_time, utc), None)),
            Event::Peak(elevation) => {
                if let Some((_, peak)) = &mut pass {
                    if peak.is_none_or(|(_, height)| elevation > height) {
                        *peak = Some(((event_time, utc), elevation));
                    }
                }
            }
            Event::Set | Event::Close => {
                if let Some((
                    (aos, aos_utc),
                    Some(((culmination, culmination_utc), max_elevation_deg)),
                )) = pass.take()
                {
                    passes.push(ExactEventPass {
                        aos,
                        los: event_time,
                        culmination,
                        aos_utc,
                        los_utc: utc,
                        culmination_utc,
                        max_elevation_deg,
                    });
                }
            }
        }
    }
    Ok(passes)
}

/// The elevation at `tt`. A time at which it cannot be computed is added to `gaps`.
fn probe(
    tt: f64,
    elevation: &mut impl FnMut(f64) -> Result<Option<f64>, PassError>,
    gaps: &mut Vec<f64>,
) -> Result<Option<f64>, PassError> {
    let height = elevation(tt)?;
    if height.is_none() {
        gaps.push(tt);
    }
    Ok(height)
}

/// Whether the elevation at `tt` lies below the mask, by [`probe`].
fn below(
    tt: f64,
    mask: f64,
    elevation: &mut impl FnMut(f64) -> Result<Option<f64>, PassError>,
    gaps: &mut Vec<f64>,
) -> Result<Option<bool>, PassError> {
    Ok(probe(tt, elevation, gaps)?.map(|height| height < mask))
}

/// The stretches of the window in which `crossings` leave the satellite at or
/// above the mask from one crest, window end or edge of a propagation gap to the
/// next. A dip below the mask in such a stretch was not sampled.
///
/// From a rise to the next crest and from a crest to the next set, the elevation
/// cannot dip below the mask without another crest between. `peaks` holds the
/// sampled ones, so these stretches are left to [`unsampled_crossings`].
fn stretches_above(
    [start, end]: [f64; 2],
    opens_above: bool,
    peaks: &[(f64, f64)],
    crossings: &[Crossing],
) -> Vec<[f64; 2]> {
    const ABOVE: Option<bool> = Some(false);
    let mut stretches = Vec::new();
    // The last crest, window start or gap edge, while the satellite stays above.
    let mut from = opens_above.then_some(start);
    let mut crossings = crossings.iter().peekable();
    let crests = peaks.iter().map(|&(tt, _)| tt);
    for tt in crests.chain(std::iter::once(end)) {
        while let Some(&(at, before, after)) = crossings.next_if(|crossing| crossing.0 <= tt) {
            if (before, after) == (ABOVE, None) {
                stretches.extend(from.map(|from| [from, at]));
            }
            from = (before.is_none() && after == ABOVE).then_some(at);
        }
        stretches.extend(from.map(|from| [from, tt]));
        from = Some(tt);
    }
    stretches.retain(|[from, to]| from < to);
    stretches
}

/// A time from `first` to `last` at which the elevation lies below `mask`. The
/// samples are at most `step` apart. Every sampled minimum, also one at either
/// end, is narrowed to `epsilon` with twelve samples at a time, as the maxima are.
fn dip(
    [first, last]: [f64; 2],
    (step, epsilon, mask): (f64, f64, f64),
    elevation: &mut impl FnMut(f64) -> Result<Option<f64>, PassError>,
    gaps: &mut Vec<f64>,
) -> Result<Option<f64>, PassError> {
    let mut brackets = vec![(first, last, ((last - first) / step).ceil() as usize + 2)];
    while !brackets.is_empty() {
        let mut next = Vec::new();
        for (from, to, count) in brackets {
            let points = linspace(from, to, count);
            let mut heights = Vec::with_capacity(count);
            for &tt in &points {
                heights.push(probe(tt, elevation, gaps)?);
            }
            let lowest = points
                .iter()
                .zip(&heights)
                .filter_map(|(&tt, &height)| Some((tt, height?)))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((tt, _)) = lowest.filter(|&(_, height)| height < mask) {
                return Ok(Some(tt));
            }
            if points[1] - points[0] <= epsilon {
                continue;
            }
            for i in (0..count).filter(|&i| may_dip(&heights, i, mask)) {
                let bracket = (points[i.saturating_sub(1)], points[(i + 1).min(count - 1)]);
                next.push((bracket.0, bracket.1, 12));
            }
        }
        brackets = next;
    }
    Ok(None)
}

/// Whether sample `i` is a sampled minimum beside which the elevation can fall
/// below the mask. `heights` holds at least three samples.
///
/// On a parabola the fall beside the lowest of three samples is at most a quarter
/// of the larger rise to its neighbors, and beside a lowest sample at an end at
/// most an eighth of the rise to the second sample from it. The minimum is passed
/// over where it lies above the mask by the whole rise or more.
fn may_dip(heights: &[Option<f64>], i: usize, mask: f64) -> bool {
    let Some(height) = heights[i] else {
        return false;
    };
    let last = heights.len() - 1;
    let neighbors = match i {
        0 => [heights[1], heights[2]],
        _ if i == last => [heights[last - 1], heights[last - 2]],
        _ => [heights[i - 1], heights[i + 1]],
    };
    let adjacent = if i == 0 || i == last { 1 } else { 2 };
    if neighbors[..adjacent]
        .iter()
        .flatten()
        .any(|&neighbor| neighbor < height)
    {
        return false;
    }
    match neighbors {
        [Some(a), Some(b)] => height - mask < a.max(b) - height,
        _ => true,
    }
}

/// A time and whether the satellite is below the mask before and from it, `None`
/// in a propagation gap.
type Crossing = (f64, Option<bool>, Option<bool>);

/// The sampling intervals in which the elevation can turn and pass the mask twice
/// between two samples, found while the samples are drawn.
struct Turns {
    window: [f64; 2],
    mask: f64,
    recent: [Option<(f64, Option<f64>)>; 4],
    intervals: Vec<[f64; 2]>,
}

impl Turns {
    fn new(window: [f64; 2], mask: f64) -> Self {
        Self {
            window,
            mask,
            recent: [None; 4],
            intervals: Vec::new(),
        }
    }

    fn push(&mut self, tt: f64, height: Option<f64>) {
        // A left-out exterior sample leaves the window end without an interval.
        if self.recent[3].is_none() && tt > self.window[0] {
            self.intervals.push([self.window[0], tt]);
        }
        self.advance(Some((tt, height)));
    }

    fn advance(&mut self, sample: Option<(f64, Option<f64>)>) {
        self.recent.rotate_left(1);
        self.recent[3] = sample;
        let heights = self
            .recent
            .map(|sample| sample.and_then(|(_, height)| height));
        if let (Some((left, _)), Some((right, _))) = (self.recent[1], self.recent[2]) {
            let [start, end] = self.window;
            let (from, to) = (left.max(start), right.min(end));
            if from < to && may_turn(heights, self.mask) {
                self.intervals.push([from, to]);
            }
        }
    }

    fn finish(mut self) -> Vec<[f64; 2]> {
        let last = self.recent[3].map(|(tt, _)| tt);
        self.advance(None);
        if let Some(last) = last.filter(|&last| last < self.window[1]) {
            self.intervals.push([last, self.window[1]]);
        }
        self.intervals
    }
}

/// Whether the elevation can turn between the middle two of four equally spaced
/// samples and reach the mask there. An end sample may be missing.
///
/// With `bend` the larger second difference, a parabola turns between the two
/// where they differ by less than `bend`, and it leaves their range by at most an
/// eighth of it. The margins are 2 and 8 times that.
fn may_turn([before, left, right, after]: [Option<f64>; 4], mask: f64) -> bool {
    let (Some(left), Some(right)) = (left, right) else {
        return false;
    };
    let slope = right - left;
    let bend = [
        before.map(|before| slope - (left - before)),
        after.map(|after| (after - right) - slope),
    ]
    .into_iter()
    .flatten()
    .fold(0.0_f64, |bend, change| bend.max(change.abs()));
    slope.abs() < 2.0 * bend && left.min(right) - bend < mask && mask < left.max(right) + bend
}

/// Adds to `crossings` those of dips and rises that lie between two samples of the
/// search, beside a crest or a minimum that it did not sample. `intervals` are
/// the ones [`Turns`] gives, and `opening` tells whether the satellite is below
/// the mask at the window start.
///
/// Every interval is sampled eight times as finely, and again where the elevation
/// can still turn at the mask, down to `epsilon`. Samples on the other side of
/// the mask than `crossings` tell are bracketed by their neighbors. The crossings
/// already found stay as they are.
fn unsampled_crossings(
    window: [f64; 2],
    opening: Option<bool>,
    intervals: Vec<[f64; 2]>,
    crossings: &mut Vec<Crossing>,
    (step, epsilon, mask): (f64, f64, f64),
    elevation: &mut impl FnMut(f64) -> Result<Option<f64>, PassError>,
    gaps: &mut Vec<f64>,
) -> Result<(), PassError> {
    crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut added = Vec::new();
    let mut intervals = intervals.into_iter().peekable();
    while let Some(interval) = intervals.next() {
        let mut samples = finer_samples(interval, (epsilon, mask), elevation, gaps)?;
        let mut last = interval[1];
        while let Some(next) = intervals.next_if(|next| next[0] <= last) {
            samples.extend(finer_samples(next, (epsilon, mask), elevation, gaps)?);
            last = next[1];
        }
        samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        samples.dedup_by(|a, b| a.0 == b.0);

        let mut rest = samples.as_slice();
        while let Some(&(tt, _)) = rest.first() {
            // The samples up to the next crossing. A crossing is given up to
            // `epsilon` late.
            let index = crossings.partition_point(|crossing| crossing.0 <= tt);
            let told = index.checked_sub(1).map_or(opening, |i| crossings[i].2);
            let from = index.checked_sub(1).map_or(window[0], |i| crossings[i].0);
            let next = crossings.get(index).map(|crossing| crossing.0);
            let to = next.map_or(window[1], |next| next - epsilon);
            let count = rest.partition_point(|&(tt, _)| next.is_none_or(|next| tt < next));
            let (here, after) = rest.split_at(count);
            rest = after;
            if told.is_none() {
                continue;
            }
            let here = &here[..here.partition_point(|&(tt, _)| tt <= to)];
            let differs = |&(_, state): &(f64, Option<bool>)| state.is_some() && state != told;
            let mut at = 0;
            while let Some(first) = here[at..].iter().position(differs).map(|i| at + i) {
                let count = here[first..]
                    .iter()
                    .take_while(|sample| differs(sample))
                    .count();
                at = first + count;
                let run = here[first..at].iter().map(|&(tt, _)| tt);
                // Where the samples end inside the stretch, it goes on in steps.
                let mut left = first.checked_sub(1).map(|i| here[i].0);
                let mut reach = here[first].0;
                while left.is_none() && reach > from {
                    reach = (reach - step).max(from);
                    left = (below(reach, mask, elevation, gaps)? == told).then_some(reach);
                }
                let mut right = here.get(at).map(|&(tt, _)| tt);
                let mut reach = here[at - 1].0;
                while right.is_none() && reach < to {
                    reach = (reach + step).min(to);
                    right = (below(reach, mask, elevation, gaps)? == told).then_some(reach);
                }
                if let (Some(left), Some(right)) = (left, right) {
                    let points = std::iter::once(left).chain(run).chain([right]).collect();
                    added.extend(transitions(points, epsilon, 8, |tt| {
                        below(tt, mask, elevation, gaps)
                    })?);
                }
            }
        }
    }
    crossings.extend(added);
    crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(())
}

/// Nine samples of an interval, and of each part of it in which the elevation can
/// turn at the mask, down to `epsilon`: times and whether they lie below the mask.
fn finer_samples(
    interval: [f64; 2],
    (epsilon, mask): (f64, f64),
    elevation: &mut impl FnMut(f64) -> Result<Option<f64>, PassError>,
    gaps: &mut Vec<f64>,
) -> Result<Vec<(f64, Option<bool>)>, PassError> {
    let mut samples = Vec::new();
    let mut intervals = vec![interval];
    while let Some([from, to]) = intervals.pop() {
        let points = linspace(from, to, 9);
        let mut heights = [None; 9];
        for (height, &tt) in heights.iter_mut().zip(&points) {
            *height = probe(tt, elevation, gaps)?;
            samples.push((tt, height.map(|height| height < mask)));
        }
        if points[1] - points[0] <= epsilon {
            continue;
        }
        for i in 0..8_usize {
            let before = i.checked_sub(1).and_then(|i| heights[i]);
            let after = heights.get(i + 2).copied().flatten();
            if may_turn([before, heights[i], heights[i + 1], after], mask) {
                intervals.push([points[i], points[i + 1]]);
            }
        }
    }
    Ok(samples)
}

/// Adds the crest of every pass from a rise to the next set in which no crest was
/// sampled. `start` is given where a pass is open at the window start and may rise
/// further, `end` where one closes at the window end.
fn add_unsampled_crests(
    peaks: &mut Vec<(f64, f64)>,
    crossings: &[Crossing],
    start: Option<f64>,
    end: Option<f64>,
    epsilon: f64,
    elevation: &mut impl FnMut(f64) -> Result<Option<f64>, PassError>,
    gaps: &mut Vec<f64>,
) -> Result<(), PassError> {
    let mut rise = start;
    let mut added = Vec::new();
    let sampled = peaks.len();
    let closing = end.map(|end| (end, Some(false), Some(true)));
    for (tt, before, after) in crossings.iter().copied().chain(closing) {
        if let (Some(from), (Some(false), Some(true))) = (rise, (before, after)) {
            let next = peaks[..sampled].partition_point(|peak| peak.0 < from);
            if peaks.get(next).is_none_or(|peak| peak.0 > tt) {
                added.extend(crest([from, tt], epsilon, elevation, gaps)?);
            }
        }
        rise = ((before, after) == (Some(true), Some(false))).then_some(tt);
    }
    peaks.extend(added);
    Ok(())
}

/// The highest sample from `first` to `last`, narrowed to `epsilon` with twelve
/// samples at a time.
fn crest(
    [mut first, mut last]: [f64; 2],
    epsilon: f64,
    elevation: &mut impl FnMut(f64) -> Result<Option<f64>, PassError>,
    gaps: &mut Vec<f64>,
) -> Result<Option<(f64, f64)>, PassError> {
    loop {
        let points = linspace(first, last, 12);
        let mut highest: Option<(usize, f64)> = None;
        for (i, &tt) in points.iter().enumerate() {
            if let Some(height) = probe(tt, elevation, gaps)? {
                if highest.is_none_or(|(_, highest)| height > highest) {
                    highest = Some((i, height));
                }
            }
        }
        let Some((i, height)) = highest else {
            return Ok(None);
        };
        if points[1] - points[0] <= epsilon {
            return Ok(Some((points[i], height)));
        }
        (first, last) = (points[i.saturating_sub(1)], points[(i + 1).min(11)]);
    }
}

/// Whether the elevation nearest `endpoint` that differs from the mask lies
/// above it, sampling successive midpoints from `inner` toward `endpoint`.
/// Elevations equal to the mask are passed over.
fn above_nearest(
    endpoint: f64,
    mut inner: f64,
    mask: f64,
    elevation: &mut impl FnMut(f64) -> Result<Option<f64>, PassError>,
    gaps: &mut Vec<f64>,
) -> Result<bool, PassError> {
    let mut above = false;
    loop {
        let time = (endpoint + inner) / 2.0;
        if time == endpoint || time == inner {
            return Ok(above);
        }
        match elevation(time)? {
            Some(height) if height != mask => above = height > mask,
            Some(_) => {}
            None => gaps.push(time),
        }
        inner = time;
    }
}

enum Event {
    PropagationGap,
    Rise,
    Peak(f64),
    Set,
    Close,
}

impl Event {
    fn order(&self) -> u8 {
        match self {
            Self::PropagationGap => 0,
            Self::Rise => 1,
            Self::Peak(_) => 2,
            Self::Set => 3,
            Self::Close => 4,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(sidereon_repo_tests)]
    fn fixture() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../tests/fixtures/skyfield_events.json")).unwrap()
    }

    #[test]
    fn a_pass_cannot_span_a_failure_seen_only_by_the_maxima_scan() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = start.add_microseconds(16_000_000);
        let tt = start.event_tt();
        let day = |seconds| tt + seconds / SECONDS_PER_DAY;
        let points = || (-1..=9).map(|i| day(f64::from(i) * 2.0));
        let failure = day(6.0);
        #[allow(clippy::disallowed_methods)] // literal exponent
        let height = |time: f64| {
            let seconds = (time - tt) * SECONDS_PER_DAY;
            36.0 - (seconds - 8.0_f64).powi(2)
        };
        let reference = search(points(), [None, None], start, end, 0.0, |time| {
            Ok(Some(height(time)))
        })
        .unwrap();
        assert_eq!(reference.len(), 1);
        assert!(reference[0].aos.event_tt() < failure);
        assert!(reference[0].los.event_tt() > failure);
        let mut failed = false;
        let interrupted = search(points(), [None, None], start, end, 0.0, |time| {
            if time == failure {
                failed = true;
                Ok(None)
            } else {
                Ok(Some(height(time)))
            }
        })
        .unwrap();
        assert!(failed);
        assert!(interrupted.is_empty());
    }

    /// A grid every 2 s from -1.5 s to 16.5 s around a 16 s window whose
    /// exterior samples are left out, as a strict search leaves out samples
    /// beyond UT1 coverage. One pass is up at the window start and
    /// culminates at 1 s, nearer the first interior sample (0.5 s) than the
    /// second (2.5 s); another culminates at 15 s and sets at 15.71 s,
    /// nearer the last interior sample (14.5 s) than the one before it.
    /// Neither crest is a sampled maximum without the exterior samples.
    fn edge_case() -> (
        UtcInstant,
        UtcInstant,
        impl Fn(f64) -> f64,
        [Edge; 2],
        Vec<f64>,
    ) {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = start.add_microseconds(16_000_000);
        let tt = start.event_tt();
        let day = move |seconds: f64| tt + seconds / SECONDS_PER_DAY;
        #[allow(clippy::disallowed_methods)] // literal exponents
        let height = move |time: f64| {
            let seconds = (time - tt) * SECONDS_PER_DAY;
            if seconds < 8.0 {
                10.0 - (seconds - 1.0).powi(2)
            } else {
                0.5 - (seconds - 15.0).powi(2)
            }
        };
        let points: Vec<_> = (1..=8).map(|i| day(-1.5 + 2.0 * f64::from(i))).collect();
        let edges = [
            Edge {
                end: start.event_tt(),
                nearest: day(0.5),
                next: day(2.5),
            },
            Edge {
                end: end.event_tt(),
                nearest: day(14.5),
                next: day(12.5),
            },
        ];
        (start, end, height, edges, points)
    }

    #[test]
    fn crests_beside_left_out_exterior_samples_are_found() {
        let (start, end, height, edges, points) = edge_case();
        let seconds = |utc: UtcInstant| (utc.event_tt() - start.event_tt()) * SECONDS_PER_DAY;
        let passes = search(
            points.iter().copied(),
            edges.map(Some),
            start,
            end,
            0.0,
            |time| Ok(Some(height(time))),
        )
        .unwrap();
        assert_eq!(passes.len(), 2);
        // The golden-section interval ends within 0.5 s, so its midpoint is
        // within 0.25 s of each crest, plus the microsecond rounding of the
        // returned instants. A parabola of unit curvature then lies within
        // 0.0625 deg of the crest height.
        let bound = TOLERANCE_SECONDS / 2.0 + 1.0e-6;
        assert_eq!(passes[0].aos, start);
        assert!((seconds(passes[0].culmination) - 1.0).abs() <= bound);
        assert!(passes[0].max_elevation_deg > 10.0 - bound * bound);
        assert!((seconds(passes[0].los) - (1.0 + 10.0_f64.sqrt())).abs() <= bound);
        assert!((seconds(passes[1].culmination) - 15.0).abs() <= bound);
        assert!(passes[1].max_elevation_deg > 0.5 - bound * bound);
        assert!((seconds(passes[1].aos) - (15.0 - 0.5_f64.sqrt())).abs() <= bound);
        assert!((seconds(passes[1].los) - (15.0 + 0.5_f64.sqrt())).abs() <= bound);

        // Without the edge searches the first pass would culminate at the
        // window start and the second would be missed.
        let unsearched = search(
            points.iter().copied(),
            [None, None],
            start,
            end,
            0.0,
            |time| Ok(Some(height(time))),
        )
        .unwrap();
        assert_eq!(unsearched.len(), 1);
        assert_eq!(unsearched[0].culmination, start);
    }

    /// Window of `seconds` with samples every 2 s and one beyond each end.
    fn sampled(seconds: i32) -> (UtcInstant, UtcInstant, impl Fn() -> Vec<f64>) {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = start.add_microseconds(i64::from(seconds) * 1_000_000);
        let tt = start.event_tt();
        let points = move || {
            (-1..=seconds / 2 + 1)
                .map(|i| tt + f64::from(i) * 2.0 / SECONDS_PER_DAY)
                .collect()
        };
        (start, end, points)
    }

    /// Passes as `(rise, set)` seconds after the window start.
    fn rise_and_set(
        (start, end, points): &(UtcInstant, UtcInstant, impl Fn() -> Vec<f64>),
        mask: f64,
        height: impl Fn(f64) -> Option<f64>,
    ) -> Vec<(f64, f64)> {
        let tt = start.event_tt();
        let seconds = |time: f64| (time - tt) * SECONDS_PER_DAY;
        search(
            points().into_iter(),
            [None, None],
            *start,
            *end,
            mask,
            |time| Ok(height(seconds(time))),
        )
        .unwrap()
        .into_iter()
        .map(|pass| (seconds(pass.aos.event_tt()), seconds(pass.los.event_tt())))
        .collect()
    }

    fn assert_near(passes: &[(f64, f64)], expected: &[(f64, f64)]) {
        assert_eq!(passes.len(), expected.len(), "{passes:?} {expected:?}");
        for (pass, expected) in passes.iter().zip(expected) {
            assert!(
                (pass.0 - expected.0).abs() <= TOLERANCE_SECONDS,
                "{passes:?}"
            );
            assert!(
                (pass.1 - expected.1).abs() <= TOLERANCE_SECONDS,
                "{passes:?}"
            );
        }
    }

    /// Straight lines through `(seconds, elevation)` corners.
    fn polyline(corners: &[(f64, f64)]) -> impl Fn(f64) -> Option<f64> + '_ {
        move |at| {
            let last = corners.len() - 2;
            let i = corners[1..=last]
                .iter()
                .position(|corner| at < corner.0)
                .unwrap_or(last);
            let ((x0, y0), (x1, y1)) = (corners[i], corners[i + 1]);
            Some(y0 + (y1 - y0) * (at - x0) / (x1 - x0))
        }
    }

    #[test]
    fn a_dip_between_two_samples_above_the_mask_ends_a_pass() {
        let window = sampled(400);
        // One crest at 100 s, and a dip from 330 to 350 s, which the samples at
        // 250 s and 400 s lie beside.
        let end = [(-10.0, -11.0), (100.0, 99.0), (340.0, -5.0), (410.0, 30.0)];
        let line = polyline(&end);
        assert!(line(250.0) > Some(0.0) && line(400.0) > Some(0.0));
        let set = 100.0 + 240.0 * 99.0 / 104.0;
        assert_near(&rise_and_set(&window, 0.0, line), &[(1.0, set)]);
        // Mirrored: the pass that is open at the window start is as long.
        let start = [(-10.0, 30.0), (60.0, -5.0), (300.0, 99.0), (410.0, -11.0)];
        let rise = 60.0 + 240.0 * 5.0 / 104.0;
        assert_near(
            &rise_and_set(&window, 0.0, polyline(&start)),
            &[(0.0, 50.0), (rise, 399.0)],
        );
        // Between two crests, away from the midpoint at 200 s.
        let between = [
            (-10.0, -11.0),
            (100.0, 99.0),
            (130.0, -1.0),
            (300.0, 169.0),
            (410.0, -51.0),
        ];
        assert_near(
            &rise_and_set(&window, 0.0, polyline(&between)),
            &[(1.0, 129.7), (131.0, 384.5)],
        );
    }

    #[test]
    fn a_dip_beside_the_window_ends_is_found() {
        // The window ends lie above the mask and the minimum within a sample of
        // them, at every offset from the samples.
        for tenth in 11..40 {
            let at = f64::from(tenth) / 10.0;
            let height = |seconds: f64| Some((seconds.min(400.0 - seconds) - at).abs() - 1.0);
            let passes = rise_and_set(&sampled(400), 0.0, height);
            assert_near(&passes, &[(0.0, at - 1.0), (at + 1.0, 399.0 - at)]);
        }
    }

    #[test]
    fn a_minimum_that_does_not_fall_below_the_mask_leaves_the_pass_whole() {
        let window = sampled(400);
        for lowest in [0.0, 1.0e-9, 5.0, 50.0] {
            let corners = [
                (-10.0, lowest - 11.0),
                (100.0, 99.0),
                (130.0, lowest),
                (300.0, 169.0),
                (410.0, -51.0),
            ];
            assert_eq!(
                rise_and_set(&window, 0.0, polyline(&corners)).len(),
                1,
                "{lowest}"
            );
        }
    }

    /// A dip of 3 s that the samples at crests, window ends and halves miss, with
    /// a gap in the elevation before or after it.
    #[test]
    fn a_dip_beside_a_propagation_gap_is_found() {
        let window = sampled(400);
        // Above the mask from the end of the gap at 210 s to 251 s, and from 254 s
        // over the crest at 300 s.
        let corners = [
            (-10.0, -11.0),
            (100.0, 99.0),
            (252.5, -1.5),
            (300.0, 46.0),
            (410.0, -64.0),
        ];
        let line = polyline(&corners);
        let after = |at: f64| line(at).filter(|_| !(150.0..=210.0).contains(&at));
        assert_near(&rise_and_set(&window, 0.0, after), &[(254.0, 346.0)]);
        // The same backwards in time: the pass ends before the gap.
        let before = |at: f64| after(400.0 - at);
        assert_near(&rise_and_set(&window, 0.0, before), &[(54.0, 146.0)]);
    }

    #[test]
    fn stretches_run_between_crests_window_ends_and_gaps() {
        let (above, below) = (Some(false), Some(true));
        let stretches = |opens, peaks: &[f64], crossings: &[Crossing]| {
            let peaks: Vec<_> = peaks.iter().map(|&tt| (tt, 1.0)).collect();
            stretches_above([0.0, 10.0], opens, &peaks, crossings)
        };
        assert_eq!(stretches(true, &[], &[]), [[0.0, 10.0]]);
        assert_eq!(
            stretches(true, &[4.0], &[(8.0, above, below)]),
            [[0.0, 4.0]]
        );
        assert_eq!(
            stretches(false, &[4.0], &[(2.0, below, above)]),
            [[4.0, 10.0]]
        );
        assert_eq!(
            stretches(true, &[2.0, 8.0], &[(4.0, above, None), (6.0, None, above)]),
            [[0.0, 2.0], [2.0, 4.0], [6.0, 8.0], [8.0, 10.0]]
        );
        assert_eq!(
            stretches(false, &[8.0], &[(4.0, None, below), (6.0, below, above)]),
            [[8.0, 10.0]]
        );
    }

    #[test]
    fn a_dip_beside_an_end_of_a_stretch_is_found() {
        // Below the mask from 0.2 to 0.4 of the first of ten steps, where the
        // samples rise from the end on, and mirrored.
        let step = 0.1;
        let height = |at: f64| Some((at - 0.03).abs() - 0.01);
        for mirrored in [false, true] {
            let mut gaps = Vec::new();
            let found = dip(
                [0.0, 1.0],
                (step, 1.0e-4, 0.0),
                &mut |at| Ok(height(if mirrored { 1.0 - at } else { at })),
                &mut gaps,
            )
            .unwrap()
            .expect("dip");
            assert!(height(if mirrored { 1.0 - found } else { found }) < Some(0.0));
            assert!(gaps.is_empty());
        }
    }

    /// Samples 20 s apart, and an elevation `t^3 - 3 w^2 t` about a time between
    /// two of them. It passes the mask at 0 and `sqrt(3) w` on both sides, and
    /// turns at `-w` and `w`.
    #[test]
    fn dips_and_rises_between_two_samples_are_found() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = start.add_microseconds(400_000_000);
        let (tt, end_tt) = (start.event_tt(), end.event_tt());
        let find = |turns_between, samples: [i32; 2], [center, width, sign]: [f64; 3]| {
            let passes = search_exact(
                (samples[0]..=samples[1]).map(|i| tt + 20.0 * f64::from(i) / SECONDS_PER_DAY),
                Step {
                    days: 20.0 / SECONDS_PER_DAY,
                    turns_between,
                },
                [None, None],
                start,
                end,
                0.0,
                |time| {
                    // Exactly at the mask at the window end when centered there.
                    let t = if time == end_tt {
                        400.0 - center
                    } else {
                        (time - tt) * SECONDS_PER_DAY - center
                    };
                    Ok(Some(sign * t * (t * t - 3.0 * width * width) / 1.0e6))
                },
            );
            let seconds = |utc: UtcInstant| (utc.event_tt() - tt) * SECONDS_PER_DAY;
            passes
                .unwrap()
                .iter()
                .map(|pass| [pass.aos_utc, pass.culmination_utc, pass.los_utc].map(seconds))
                .collect::<Vec<_>>()
        };
        let all = [-1, 21];
        let zero = 48.0_f64.sqrt();
        let narrow = 0.6 * 3.0_f64.sqrt();
        for (samples, shape, expected) in [
            // The pass open at the start ends, and a short one follows.
            (
                all,
                [110.0, 4.0, -1.0],
                vec![[0.0, 0.0, 110.0 - zero], [110.0, 114.0, 110.0 + zero]],
            ),
            // A short pass before the one still open at the end.
            (all, [110.0, 4.0, 1.0], vec![[110.0 - zero, 106.0, 110.0]]),
            // Shorter than an eighth of the interval.
            (
                all,
                [101.25, 0.6, 1.0],
                vec![[101.25 - narrow, 100.65, 101.25]],
            ),
            // A crest and a set soon after the start.
            (all, [5.0, 4.0, 1.0], vec![[0.0, 1.0, 5.0]]),
            // A pass that falls to the mask at the end.
            (all, [400.0, 4.0, 1.0], vec![[400.0 - zero, 396.0, 400.0]]),
            // Between a window end and the first sample inside.
            (
                [1, 19],
                [11.75, 0.6, 1.0],
                vec![[11.75 - narrow, 11.15, 11.75]],
            ),
            (
                [1, 19],
                [388.25, 0.6, -1.0],
                vec![
                    [0.0, 0.0, 388.25 - narrow],
                    [388.25, 388.85, 388.25 + narrow],
                ],
            ),
        ] {
            let found = find(true, samples, shape);
            assert_eq!(found.len(), expected.len(), "{shape:?} {found:?}");
            for (a, b) in found.iter().flatten().zip(expected.iter().flatten()) {
                assert!((a - b).abs() <= TOLERANCE_SECONDS, "{shape:?} {found:?}");
            }
        }
        assert_eq!(find(false, all, [110.0, 4.0, -1.0]).len(), 1);
    }

    /// The samples of an interval can begin or end inside a pass or a dip that no
    /// crossing told of.
    #[test]
    fn a_rise_beyond_the_samples_of_an_interval_is_found() {
        // Above the mask from 98 s, below it from 103.33 to 106 s.
        let line = polyline(&[
            (0.0, -98.0),
            (102.0, 4.0),
            (104.0, -2.0),
            (120.0, 14.0),
            (200.0, 94.0),
        ]);
        let (below, above) = (Some(true), Some(false));
        for mirrored in [false, true] {
            let turn = |at: f64| if mirrored { 200.0 - at } else { at };
            let (interval, mut crossings, opening) = if mirrored {
                ([80.0, 100.0], vec![(94.0, above, below)], above)
            } else {
                ([100.0, 120.0], vec![(106.0, below, above)], below)
            };
            unsampled_crossings(
                [0.0, 200.0],
                opening,
                vec![interval],
                &mut crossings,
                (20.0, 0.01, 0.0),
                &mut |at| Ok(line(turn(at))),
                &mut Vec::new(),
            )
            .unwrap();
            let mut times: Vec<_> = crossings.iter().map(|crossing| turn(crossing.0)).collect();
            times.sort_by(f64::total_cmp);
            assert_eq!(times.len(), 3, "{times:?}");
            for (a, b) in times.iter().zip([98.0, 310.0 / 3.0, 106.0]) {
                assert!((a - b).abs() <= 0.01, "{times:?}");
            }
        }
    }

    #[test]
    fn an_edge_search_records_a_failure_instead_of_a_crest() {
        let (_, _, height, edges, _) = edge_case();
        let epsilon = TOLERANCE_SECONDS / SECONDS_PER_DAY;
        let window = edges[0].end..=edges[0].next;
        let mut gaps = Vec::new();
        let found = edges[0]
            .crest(epsilon, &mut |time| Ok(Some(height(time))), &mut gaps)
            .unwrap();
        assert!(found.is_some_and(|(time, _)| window.contains(&time)));
        assert!(gaps.is_empty());

        // Fail every probe strictly between the two samples.
        let failing = |time: f64| {
            let inside = time > edges[0].nearest && time < edges[0].next;
            Ok((!inside).then_some(height(time)))
        };
        let found = edges[0]
            .crest(epsilon, &mut { failing }, &mut gaps)
            .unwrap();
        assert_eq!(found, None);
        assert_eq!(gaps.len(), 1);
        assert!(window.contains(&gaps[0].0));

        // A nearest sample at or below the next one leaves no edge crest.
        let mut probes = 0;
        let found = edges[0]
            .crest(
                epsilon,
                &mut |time| {
                    probes += 1;
                    Ok(Some(time))
                },
                &mut gaps,
            )
            .unwrap();
        assert_eq!((found, probes), (None, 2));
    }

    #[test]
    fn monotonic_boundary_slopes_emit_no_edge_crest() {
        let (start, end, _, edges, points) = edge_case();
        let tt = start.event_tt();
        let seconds = |time: f64| (time - tt) * SECONDS_PER_DAY;
        let epsilon = TOLERANCE_SECONDS / SECONDS_PER_DAY;
        let mut gaps = Vec::new();

        // Strictly descending from the opening boundary and strictly ascending
        // into the closing boundary have nearest > next, yet no interior crest.
        let descending = |time: f64| Ok(Some(20.0 - seconds(time)));
        let ascending = |time: f64| Ok(Some(seconds(time) - 4.0));
        let plateau = |time: f64| {
            let s = seconds(time);
            Ok(Some(if s <= 0.5 { 10.0 } else { 10.0 - (s - 0.5) }))
        };
        assert_eq!(
            edges[0]
                .crest(epsilon, &mut { descending }, &mut gaps)
                .unwrap(),
            None
        );
        assert_eq!(
            edges[1]
                .crest(epsilon, &mut { ascending }, &mut gaps)
                .unwrap(),
            None
        );
        assert_eq!(
            edges[0]
                .crest(epsilon, &mut { plateau }, &mut gaps)
                .unwrap(),
            None
        );
        assert!(gaps.is_empty());

        // Dropping the exterior samples on a curve descending at the start and
        // ascending at the end leaves every pass unchanged.
        #[allow(clippy::disallowed_methods)] // literal exponent
        let curve = |time: f64| {
            let s = seconds(time);
            Ok(Some(if s < 3.0 {
                3.0 - s
            } else if s <= 13.0 {
                2.0 - (s - 8.0).powi(2)
            } else {
                s - 13.0
            }))
        };
        let full_points = (0..=9).map(|i| tt + (-1.5 + 2.0 * f64::from(i)) / SECONDS_PER_DAY);
        let expected = search(full_points, [None, None], start, end, 0.0, curve).unwrap();
        let trimmed = search(points.into_iter(), edges.map(Some), start, end, 0.0, curve).unwrap();
        assert_eq!(expected.len(), 2);
        assert_eq!(trimmed, expected);
    }

    #[test]
    fn interior_crest_closer_to_window_end_than_nearest_sample_is_found() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let tt = start.event_tt();
        let day = |seconds: f64| tt + seconds / SECONDS_PER_DAY;
        let edge = Edge {
            end: tt,
            nearest: day(20.0),
            next: day(160.0),
        };
        #[allow(clippy::disallowed_methods)] // literal exponent
        let height = |time: f64| {
            let s = (time - tt) * SECONDS_PER_DAY;
            10.0 - 0.002 * (s - 5.0).powi(2)
        };
        assert!(height(edge.end) > height(edge.nearest));
        assert!(height(edge.nearest) > height(edge.next));

        let epsilon = TOLERANCE_SECONDS / SECONDS_PER_DAY;
        let mut gaps = Vec::new();
        let (peak_tt, peak_height) = edge
            .crest(epsilon, &mut |time| Ok(Some(height(time))), &mut gaps)
            .unwrap()
            .expect("interior crest between window end and nearest sample");
        assert!(gaps.is_empty());
        let peak_s = (peak_tt - tt) * SECONDS_PER_DAY;
        assert!((peak_s - 5.0).abs() <= TOLERANCE_SECONDS / 2.0);
        assert!(peak_height > height(edge.end));
        assert!(peak_height > height(edge.next));
    }

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn pass_station_positions_match_skyfield_bits() {
        for (name, row) in fixture()["stations"].as_object().unwrap() {
            let point = &row["coordinates"];
            let (itrs, _) = station_frame(GroundStation {
                latitude_deg: point["latitude_deg"].as_f64().unwrap(),
                longitude_deg: point["longitude_deg"].as_f64().unwrap(),
                altitude_m: point["altitude_m"].as_f64().unwrap(),
            });
            for (actual, expected) in itrs.into_iter().zip(row["itrs_au"].as_array().unwrap()) {
                assert_eq!(
                    actual.to_bits(),
                    u64::from_str_radix(expected.as_str().unwrap(), 16).unwrap(),
                    "{name}"
                );
            }
        }
    }
}
