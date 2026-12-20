//! All-against-all SGP4 catalog screening for times of closest approach.
//!
//! [`screen_tca_catalog_serial`] and [`screen_tca_catalog_parallel`] screen
//! every unordered pair `(i, j)` (`i < j`) in a catalog of SGP4 element sets
//! over a time window and return every approach whose miss distance is at or
//! below a caller-supplied threshold, with exact bit identity to calling
//! [`super::find_tca_candidates`] on every pair.
//!
//! ## Four-stage lossless prefilter
//!
//! Every discard rule is derived directly from the Vallado SGP4/SDP4
//! propagation equations in [`crate::astro::sgp4::vallado`]:
//!
//! 1. **Geocentric-distance envelope (radial shell)**: exact polynomial
//!    enclosures of the drag terms (`tempa`, `tempe`), piecewise-quadratic
//!    enclosures of 12 h / 24 h deep-space resonance (`dspace`), lunisolar
//!    periodic bounds (`dpper`), the J3 long-period equinoctial shift
//!    (`aycof`), and the J2 short-period radial terms bound
//!    `||r(t)|| in [r_min, r_max]` over the window. Bounded satellites are
//!    sorted by `r_min` so sweep-and-prune skips disjoint shells in `O(1)`.
//! 2. **Orbit distance near mutual nodes**: each pair is analyzed in its
//!    co-precessing Z-rotation frame rotating at the mean secular nodal rate
//!    (which preserves Euclidean separation identically while cancelling common
//!    J2 nodal precession). Exact spherical-triangle bounds on the plane
//!    normal deviation `delta_W` and cross-track separation
//!    `y_max = (D + h_B + |cos I| h_A) / sin I` restrict any approach `<= D`
//!    to narrow angular cones around the mutual nodes `+K` and `-K`, where the
//!    exact equinoctial polar radius `rl = pl / (1 + axnl cos u + aynl sin u)`
//!    with short-period J2 margins bounds each orbit's radius near each node.
//! 3. **Mutual-node time windows (Hoots, Crawford & Roehrich 1984)**: the
//!    angular node cones map monotonically through Kepler's equation to
//!    linearized mean-argument-of-latitude intervals (with exact bounds on
//!    nonlinear drag `templ`, deep-space resonance, lunisolar periodics, and
//!    the J3 `xlcof` term), yielding two periodic sequences of node-passage
//!    windows checked by a zero-allocation two-pointer overlap sweep.
//! 4. **Shared-grid position filter**: every valid satellite is propagated
//!    once on a shared time grid sized to stay within
//!    [`TcaCatalogScreeningOptions::max_grid_memory_bytes`] (tiling the window
//!    in time whenever the full grid would exceed the budget). Surviving
//!    intervals are screened using analytically derived upper bounds on
//!    `||dr/dt||` (first-order Lipschitz jumping and two-endpoint distance
//!    bounds) and `||d^2 r/dt^2||` (second-order linear-chord distance bounds
//!    with `0.125 * A_rel * dt^2` curvature margin), followed by exact
//!    binary64 midpoint bisection on intervals that pass the coarse grid.
//!
//! Satellites for which no analytical bound holds (for example, extreme
//! eccentricity `el >= 0.95`, inclinations crossing the `0.2` rad Lyddane
//! branch boundary, retrograde equatorial inclinations near `pi`, or windows
//! requiring excessive resonance steps) skip the affected filters and are
//! never dropped. Satellites refused by SGP4 initialization or decaying inside
//! the search window are reported by name in
//! [`TcaCatalogScreeningReport::errors`] and do not stop the screen.

use super::bounds::{
    both_node_radial_bounds_km, compute_satellite_bounds, node_mean_angle_window,
    window_span_seconds, MarginControls, SatelliteWindowBounds,
};
use super::{
    add_seconds_to_julian_date, find_tca_candidates, find_tca_candidates_default_checked,
    map_input, split_date_sum, validate_miss_distance_threshold, validate_options, validate_window,
    BatchMode, CachedSatGrid, CoarseCache, TcaCandidate, TcaError, TcaFinderOptions, TcaObject,
    TcaWindow, FIXED_STEP_DEFAULTS,
};
use crate::astro::events::discrete::linspace_points;
use crate::astro::events::{EventFinder, EventFinderError};
use crate::astro::math::{f64_min, vec3};
use crate::astro::passes::{event_step_days, EventTime};
use crate::astro::sgp4::{
    ElementSet, Error as Sgp4Error, JulianDate, NamedSatellite, OpsMode, Satellite,
};
use crate::constants::SECONDS_PER_DAY;
use crate::validate;
use core::f64::consts::{PI, TAU};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::ops::RangeInclusive;

/// Default memory budget for the shared per-satellite sample grid (64 MiB).
pub const DEFAULT_CATALOG_GRID_MEMORY_BYTES: usize = 64 * 1024 * 1024;

const MIN_GRID_STEP_SECONDS: f64 = 180.0;
const MAX_GRID_STEP_SECONDS: f64 = 255.0;
const MAX_TOTAL_GRID_INTERVALS: usize = 8_192;
const MAX_SKYFIELD_STEPS: f64 = 1_000_000.0;
const MAX_FIXED_STEP_PERIGEE_SCAN_SAMPLES: f64 = 50_000.0;
const MAX_BISECT_DEPTH: usize = 5;
const BISECT_STOP_MARGIN_KM: f64 = 0.25;
const BYTES_PER_GRID_SAMPLE: usize = 12; // [f32; 3]

/// One named element set in an all-against-all TCA catalog screen.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TcaCatalogEntry {
    /// Caller-supplied satellite name, reported in hits and errors.
    pub name: String,
    /// Pre-parsed SGP4 element set.
    pub elements: ElementSet,
    /// Vallado SGP4 operation mode (defaults to [`OpsMode::Improved`]).
    pub opsmode: OpsMode,
}

impl TcaCatalogEntry {
    /// Build a named catalog entry using [`OpsMode::Improved`].
    pub fn new(name: impl Into<String>, elements: ElementSet) -> Self {
        Self {
            name: name.into(),
            elements,
            opsmode: OpsMode::Improved,
        }
    }

    /// Replace the SGP4 operation mode.
    pub fn with_opsmode(mut self, opsmode: OpsMode) -> Self {
        self.opsmode = opsmode;
        self
    }

    /// Build a catalog entry from a [`NamedSatellite`] returned by
    /// [`crate::astro::sgp4::parse_tle_file`].
    pub fn from_named_satellite(named: &NamedSatellite) -> Self {
        Self {
            name: named.name.clone(),
            elements: named.satellite.elements().clone(),
            opsmode: named.satellite.opsmode(),
        }
    }
}

/// Configuration for [`screen_tca_catalog_serial`] and
/// [`screen_tca_catalog_parallel`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct TcaCatalogScreeningOptions {
    /// Per-pair TCA finder options forwarded to [`find_tca_candidates`].
    pub finder: TcaFinderOptions,
    /// Memory budget in bytes for the shared per-satellite position sample
    /// grid. When the full window exceeds this budget, the screen tiles the
    /// window in time so peak working memory stays bounded.
    pub max_grid_memory_bytes: usize,
}

impl Default for TcaCatalogScreeningOptions {
    fn default() -> Self {
        Self {
            finder: TcaFinderOptions::default(),
            max_grid_memory_bytes: DEFAULT_CATALOG_GRID_MEMORY_BYTES,
        }
    }
}

impl TcaCatalogScreeningOptions {
    /// Build default catalog screening options (Skyfield default search and a
    /// 64 MiB shared-grid memory budget).
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the per-pair TCA finder options.
    pub fn with_finder(mut self, finder: TcaFinderOptions) -> Self {
        self.finder = finder;
        self
    }

    /// Replace the shared-grid memory budget in bytes.
    pub fn with_max_grid_memory_bytes(mut self, max_grid_memory_bytes: usize) -> Self {
        self.max_grid_memory_bytes = max_grid_memory_bytes;
        self
    }
}

/// One close approach reported by an all-against-all catalog screen.
///
/// `primary_index < secondary_index` always holds, and `candidate` is bit for
/// bit identical to calling [`find_tca_candidates`] with the `primary_index`
/// satellite first and the `secondary_index` satellite second.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TcaCatalogHit {
    /// Catalog index of the primary satellite (`primary_index < secondary_index`).
    pub primary_index: usize,
    /// Name of the primary satellite.
    pub primary_name: String,
    /// Catalog index of the secondary satellite.
    pub secondary_index: usize,
    /// Name of the secondary satellite.
    pub secondary_name: String,
    /// Refined TCA candidate whose miss distance is at or below the threshold.
    pub candidate: TcaCandidate,
}

/// A catalog satellite refused by SGP4 initialization or failing inside the
/// search window.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TcaCatalogSatelliteError {
    /// Catalog index of the failed satellite.
    pub index: usize,
    /// Name of the failed satellite.
    pub name: String,
    /// SGP4 initialization or propagation error.
    pub error: Sgp4Error,
}

/// Per-stage pair discard and search counts from an all-against-all catalog
/// screen.
///
/// When [`Self::time_tiles`] is `1`, every unordered pair among valid
/// satellites is accounted for once and
/// `pairs_total == discarded_radial + discarded_orbit_geometry + discarded_time_window + discarded_grid + searched_pairs`.
/// When [`Self::time_tiles`] is greater than `1`, the per-stage discard counts
/// sum over the individual time tiles while [`Self::searched_pairs`] counts
/// distinct pairs passed to [`find_tca_candidates`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TcaCatalogStageCounts {
    /// Total unordered pairs among satellites valid across the window.
    pub pairs_total: u64,
    /// Pairs discarded by Stage 1 (geocentric-distance envelopes).
    pub discarded_radial: u64,
    /// Pairs discarded by Stage 2 (orbit separation near mutual nodes).
    pub discarded_orbit_geometry: u64,
    /// Pairs discarded by Stage 3 (mutual-node time-window overlaps).
    pub discarded_time_window: u64,
    /// Pairs discarded by Stage 4 (shared-grid position and motion bounds).
    pub discarded_grid: u64,
    /// Distinct pairs passed to [`find_tca_candidates`].
    pub searched_pairs: u64,
    /// Valid satellites that skipped one or more geometric filters because no
    /// analytical bound held over the window.
    pub unbounded_satellites: usize,
    /// Number of time tiles used to stay within the grid memory budget.
    pub time_tiles: usize,
}

/// Output of [`screen_tca_catalog_serial`] and [`screen_tca_catalog_parallel`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TcaCatalogScreeningReport {
    /// Close approaches within the threshold, ordered by `primary_index`
    /// ascending, `secondary_index` ascending, and the TCA order returned by
    /// [`find_tca_candidates`].
    pub hits: Vec<TcaCatalogHit>,
    /// Satellites refused by SGP4 or decaying inside the window, ordered by
    /// `index` ascending.
    pub errors: Vec<TcaCatalogSatelliteError>,
    /// Per-stage discard and search counts.
    pub stats: TcaCatalogStageCounts,
}

/// Serially screen every unordered pair in an element-set catalog for close
/// approaches within `miss_distance_threshold_km` over `window`.
///
/// Every pair that could come within `miss_distance_threshold_km` reaches
/// [`find_tca_candidates`] in canonical `(i, j)` order (`i < j`), so every
/// emitted [`TcaCandidate`] matches the pairwise search bit for bit.
/// Satellites that SGP4 refuses or that decay inside `window` are reported by
/// name in [`TcaCatalogScreeningReport::errors`] and do not abort the screen.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::sgp4::Satellite;
/// use sidereon_core::astro::tca::{
///     screen_tca_catalog_serial, TcaCatalogEntry, TcaCatalogScreeningOptions, TcaWindow,
/// };
///
/// let sat_a = Satellite::from_tle(
///     "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
///     "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106",
/// ).unwrap();
/// let sat_b = Satellite::from_tle(
///     "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
///     "2 25544  51.6414 295.8524 0003435 262.6267 202.7868 15.64005638121100",
/// ).unwrap();
/// let sat_far = Satellite::from_tle(
///     "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
///     "2 25544  51.6414 295.8524 0003435 262.6267  24.2868 15.54005638121106",
/// ).unwrap();
///
/// let catalog = [
///     TcaCatalogEntry::new("ISS", sat_a.elements().clone()),
///     TcaCatalogEntry::new("CHASER", sat_b.elements().clone()),
///     TcaCatalogEntry::new("OPPOSITE", sat_far.elements().clone()),
/// ];
/// let window = TcaWindow::from_start_and_duration_seconds(sat_a.epoch_jd(), 12_000.0).unwrap();
/// let report = screen_tca_catalog_serial(
///     &catalog,
///     window,
///     30.0,
///     TcaCatalogScreeningOptions::default(),
/// ).unwrap();
///
/// assert!(report.errors.is_empty());
/// assert_eq!(report.hits.len(), 1);
/// assert_eq!(report.hits[0].primary_name, "ISS");
/// assert_eq!(report.hits[0].secondary_name, "CHASER");
/// assert!(report.hits[0].candidate.miss_distance_km <= 30.0);
/// ```
pub fn screen_tca_catalog_serial(
    catalog: &[TcaCatalogEntry],
    window: TcaWindow,
    miss_distance_threshold_km: f64,
    options: TcaCatalogScreeningOptions,
) -> Result<TcaCatalogScreeningReport, TcaError> {
    screen_tca_catalog_impl(
        catalog,
        window,
        miss_distance_threshold_km,
        options,
        BatchMode::Serial,
        MarginControls::EXACT,
    )
}

/// Parallel-screen every unordered pair in an element-set catalog for close
/// approaches within `miss_distance_threshold_km` over `window`.
///
/// Produces bit-for-bit identical [`TcaCatalogScreeningReport`] hits, errors,
/// and stage counts as [`screen_tca_catalog_serial`]. When the `parallel`
/// feature is disabled, runs the serial path.
pub fn screen_tca_catalog_parallel(
    catalog: &[TcaCatalogEntry],
    window: TcaWindow,
    miss_distance_threshold_km: f64,
    options: TcaCatalogScreeningOptions,
) -> Result<TcaCatalogScreeningReport, TcaError> {
    screen_tca_catalog_impl(
        catalog,
        window,
        miss_distance_threshold_km,
        options,
        BatchMode::Parallel,
        MarginControls::EXACT,
    )
}

#[cfg(test)]
pub(crate) fn screen_tca_catalog_with_margins(
    catalog: &[TcaCatalogEntry],
    window: TcaWindow,
    miss_distance_threshold_km: f64,
    options: TcaCatalogScreeningOptions,
    controls: MarginControls,
) -> Result<TcaCatalogScreeningReport, TcaError> {
    screen_tca_catalog_impl(
        catalog,
        window,
        miss_distance_threshold_km,
        options,
        BatchMode::Serial,
        controls,
    )
}

struct ActiveSatellite {
    orig_index: usize,
    satellite: Satellite,
}

#[derive(Clone, Copy)]
enum PairTileOutcome {
    DiscardedOrbitGeometry,
    DiscardedTimeWindow,
    DiscardedGrid,
    NeedsSearch,
}

struct HitRecord {
    primary_index: usize,
    secondary_index: usize,
    seq_in_pair: usize,
    candidate: TcaCandidate,
}

struct LateErrorRecord {
    failed_index: usize,
    partner_index: usize,
    error: Sgp4Error,
}

#[derive(Default)]
struct WorkerAccumulator {
    hits: Vec<HitRecord>,
    late_errors: Vec<LateErrorRecord>,
    searched_pairs: Vec<(usize, usize)>,
    discarded_radial: u64,
    discarded_orbit_geometry: u64,
    discarded_time_window: u64,
    discarded_grid: u64,
    searched_count: u64,
    fatal: Option<TcaError>,
}

impl WorkerAccumulator {
    fn merge(mut self, other: Self) -> Self {
        if self.fatal.is_none() {
            self.fatal = other.fatal;
        }
        self.hits.extend(other.hits);
        self.late_errors.extend(other.late_errors);
        self.searched_pairs.extend(other.searched_pairs);
        self.discarded_radial += other.discarded_radial;
        self.discarded_orbit_geometry += other.discarded_orbit_geometry;
        self.discarded_time_window += other.discarded_time_window;
        self.discarded_grid += other.discarded_grid;
        self.searched_count += other.searched_count;
        self
    }
}

struct DefaultSearchContext {
    span_seconds: f64,
    start: EventTime,
    end: EventTime,
    bounds: RangeInclusive<(f64, f64)>,
    start_tt: f64,
    end_tt: f64,
    grid_valid: bool,
    max_coarse_cache_bytes: usize,
}

struct TileContext<'a> {
    bounded: &'a [SortedSat],
    satellites: &'a [Satellite],
    grid: &'a [[f32; 3]],
    num_samples: usize,
    tile_jds: &'a [JulianDate],
    tile_t_sec: &'a [f64],
    tile_dt_sec: &'a [f64],
    tile_span_sec: f64,
    nominal_dt_sec: f64,
    max_tile_dt_sec: f64,
    full_window: TcaWindow,
    threshold: f64,
    finder: TcaFinderOptions,
    default_search: Option<&'a DefaultSearchContext>,
    already_searched: Option<&'a HashSet<(usize, usize)>>,
    plane_margin_scale: f64,
}

struct PreparedSat {
    slot: usize,
    bounds: SatelliteWindowBounds,
    positions: Vec<[f32; 3]>,
}

struct SortedSat {
    /// Index into `satellites` (which is indexed by `orig_index` via a lookup).
    sat_slot: usize,
    orig_index: usize,
    bounds: SatelliteWindowBounds,
}

#[cfg(test)]
fn should_skip_stage0b_decay_verify(controls: MarginControls) -> bool {
    controls.skip_stage0b_decay_verify
}

#[cfg(not(test))]
fn should_skip_stage0b_decay_verify(_controls: MarginControls) -> bool {
    false
}

fn bisect_perigee_propagation(
    sat: &Satellite,
    t_a: JulianDate,
    t_b: JulianDate,
    bounds: &RangeInclusive<(f64, f64)>,
) -> Result<(), Sgp4Error> {
    let span = window_span_seconds(t_a, t_b);
    if !span.is_finite() || span <= 0.0 {
        return Ok(());
    }
    let mut lo = 0.0_f64;
    let mut hi = span;
    for _ in 0..24 {
        if hi - lo <= 1.0e-3 {
            break;
        }
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        let jd = add_seconds_to_julian_date(t_a, mid);
        if !bounds.contains(&split_date_sum(jd)) {
            break;
        }
        let pred = sat.propagate_jd_checked_decay(jd)?;
        if vec3::dot3(pred.position, pred.velocity) <= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(())
}

fn golden_min_radius_propagation(
    sat: &Satellite,
    t_a: JulianDate,
    t_b: JulianDate,
    bounds: &RangeInclusive<(f64, f64)>,
) -> Result<(), Sgp4Error> {
    let span = window_span_seconds(t_a, t_b);
    if !span.is_finite() || span <= 0.0 {
        return Ok(());
    }
    const RESPHI: f64 = 0.381_966_011_250_105_1;
    let mut lo = 0.0_f64;
    let mut hi = span;
    let mut x1 = lo + RESPHI * (hi - lo);
    let mut x2 = hi - RESPHI * (hi - lo);
    let eval = |dt: f64| -> Result<Option<f64>, Sgp4Error> {
        let jd = add_seconds_to_julian_date(t_a, dt);
        if !bounds.contains(&split_date_sum(jd)) {
            return Ok(None);
        }
        let pred = sat.propagate_jd_checked_decay(jd)?;
        Ok(Some(vec3::dot3(pred.position, pred.position)))
    };
    let (Some(mut f1), Some(mut f2)) = (eval(x1)?, eval(x2)?) else {
        return Ok(());
    };
    for _ in 0..24 {
        if hi - lo <= 1.0e-3 {
            break;
        }
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = lo + RESPHI * (hi - lo);
            let Some(v) = eval(x1)? else {
                break;
            };
            f1 = v;
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = hi - RESPHI * (hi - lo);
            let Some(v) = eval(x2)? else {
                break;
            };
            f2 = v;
        }
    }
    Ok(())
}

fn verify_fixed_step_sequence(
    window: TcaWindow,
    span_seconds: f64,
    step_seconds: f64,
    check_sequence: &mut impl FnMut(&mut dyn Iterator<Item = JulianDate>) -> Result<(), Sgp4Error>,
) -> Result<(), Sgp4Error> {
    let mut offset = step_seconds;
    let mut yielded_any = false;
    let mut emitted_mid = false;
    let mut iter = std::iter::from_fn(move || {
        if offset < span_seconds {
            let current = offset;
            yielded_any = true;
            let next = offset + step_seconds;
            offset = if next > offset { next } else { span_seconds };
            return Some(add_seconds_to_julian_date(window.start, current));
        }
        if !yielded_any && !emitted_mid {
            emitted_mid = true;
            let midpoint = 0.5 * span_seconds;
            if midpoint > 0.0 && midpoint < span_seconds {
                return Some(add_seconds_to_julian_date(window.start, midpoint));
            }
        }
        None
    });
    check_sequence(&mut iter)
}

/// Verify in-window propagation for a satellite whose analytical bounds cannot
/// rule out an SGP4 failure inside `window`.
///
/// Samples at the active search cadence inside `[window.start, window.end]`
/// and refines every perigee bracket (`dot(r, v)` crossing from `<= 0` to
/// `>= 0`) and low-altitude radial minimum so sub-grid decays are detected
/// deterministically before forming pairs.
fn verify_in_window_propagation(
    sat: &Satellite,
    window: TcaWindow,
    span_seconds: f64,
    finder: TcaFinderOptions,
    skyfield_tt: Option<(f64, f64)>,
) -> Result<(), Sgp4Error> {
    let bounds = split_date_sum(window.start)..=split_date_sum(window.end);
    let earth_r = sat.satrec().radiusearthkm;
    let pred_start = sat.propagate_jd_checked_decay(window.start)?;
    let pred_end = sat.propagate_jd_checked_decay(window.end)?;

    let mut check_sequence = |iter: &mut dyn Iterator<Item = JulianDate>| -> Result<(), Sgp4Error> {
        let mut prev2: Option<(JulianDate, f64)> = None;
        let mut prev1 = (
            window.start,
            vec3::norm3(pred_start.position),
            vec3::dot3(pred_start.position, pred_start.velocity),
        );

        for jd in iter {
            if !bounds.contains(&split_date_sum(jd)) {
                continue;
            }
            let pred = sat.propagate_jd_checked_decay(jd)?;
            let r = vec3::norm3(pred.position);
            let rv = vec3::dot3(pred.position, pred.velocity);
            if prev1.2 <= 0.0 && rv >= 0.0 {
                bisect_perigee_propagation(sat, prev1.0, jd, &bounds)?;
            }
            if let Some((t_p2, r_p2)) = prev2 {
                if r_p2 >= prev1.1 && prev1.1 <= r && prev1.1 < earth_r + 50.0 {
                    golden_min_radius_propagation(sat, t_p2, jd, &bounds)?;
                }
            }
            prev2 = Some((prev1.0, prev1.1));
            prev1 = (jd, r, rv);
        }

        let r_end = vec3::norm3(pred_end.position);
        let rv_end = vec3::dot3(pred_end.position, pred_end.velocity);
        if prev1.2 <= 0.0 && rv_end >= 0.0 {
            bisect_perigee_propagation(sat, prev1.0, window.end, &bounds)?;
        }
        if let Some((t_p2, r_p2)) = prev2 {
            if r_p2 >= prev1.1 && prev1.1 <= r_end && prev1.1 < earth_r + 50.0 {
                golden_min_radius_propagation(sat, t_p2, window.end, &bounds)?;
            }
        }
        Ok(())
    };

    if finder != TcaFinderOptions::default() {
        verify_fixed_step_sequence(
            window,
            span_seconds,
            finder.coarse_step_seconds,
            &mut check_sequence,
        )?;
        let perigee_step = event_step_days(sat) * SECONDS_PER_DAY;
        if finder.coarse_step_seconds > 2.0 * perigee_step
            && span_seconds / perigee_step <= MAX_FIXED_STEP_PERIGEE_SCAN_SAMPLES
        {
            verify_fixed_step_sequence(window, span_seconds, perigee_step, &mut check_sequence)?;
        }
        return Ok(());
    }

    let (start_tt, end_tt) = skyfield_tt.unwrap_or((0.0, 0.0));
    if end_tt <= start_tt {
        let mid_jd = add_seconds_to_julian_date(window.start, 0.5 * span_seconds);
        let mut iter = std::iter::once(mid_jd);
        return check_sequence(&mut iter);
    }

    let step_days = event_step_days(sat);
    let steps = ((end_tt - start_tt) / step_days) as u64 + 3;
    let real_step = (end_tt - start_tt) / steps as f64;

    let mut exterior_failed = false;
    for ext_tt in [start_tt - real_step, end_tt + real_step] {
        let ext_jd = EventTime::new(ext_tt).sgp4_julian_date();
        if !bounds.contains(&split_date_sum(ext_jd))
            && sat.propagate_jd_checked_decay(ext_jd).is_err()
        {
            exterior_failed = true;
        }
    }

    let mut skyfield_iter = linspace_points(start_tt - real_step, end_tt + real_step, steps + 2)
        .map(|tt| EventTime::new(tt).sgp4_julian_date());
    check_sequence(&mut skyfield_iter)?;

    if exterior_failed
        && span_seconds / FIXED_STEP_DEFAULTS.coarse_step_seconds <= MAX_SKYFIELD_STEPS
    {
        verify_fixed_step_sequence(
            window,
            span_seconds,
            FIXED_STEP_DEFAULTS.coarse_step_seconds,
            &mut check_sequence,
        )?;
    }

    Ok(())
}

fn screen_tca_catalog_impl(
    catalog: &[TcaCatalogEntry],
    window: TcaWindow,
    miss_distance_threshold_km: f64,
    options: TcaCatalogScreeningOptions,
    mode: BatchMode,
    controls: MarginControls,
) -> Result<TcaCatalogScreeningReport, TcaError> {
    let span_seconds = validate_window(window.start, window.end)?;
    let finder = validate_options(options.finder)?;
    let threshold = validate_miss_distance_threshold(miss_distance_threshold_km)?;
    if options.max_grid_memory_bytes == 0 {
        return Err(TcaError::InvalidInput {
            field: "max_grid_memory_bytes",
            reason: "not positive",
        });
    }

    // Validate explicit fixed-step event finder limits (including sample-count
    // and step-advancement checks) up front so invalid step configurations fail
    // even when the catalog is small or prefilters discard all pairs.
    let (skyfield_tt, default_search) = if span_seconds > 0.0 {
        if finder != TcaFinderOptions::default() {
            EventFinder::new(
                0.0,
                span_seconds,
                finder.coarse_step_seconds,
                finder.time_tolerance_seconds,
            )
            .and_then(EventFinder::validate_coarse_sampling)
            .map_err(TcaError::EventFinder)?;
            (None, None)
        } else {
            let start = EventTime::from_utc_jd(window.start);
            let end = EventTime::from_utc_jd(window.end);
            let start_tt = validate::finite(start.whole + start.fraction, "window_start")
                .map_err(map_input)?;
            let end_tt =
                validate::finite(end.whole + end.fraction, "window_end").map_err(map_input)?;
            let max_coarse_cache_bytes = (options.max_grid_memory_bytes / 16).min(8 * 1024 * 1024);
            let ctx = DefaultSearchContext {
                span_seconds,
                start,
                end,
                bounds: split_date_sum(window.start)..=split_date_sum(window.end),
                start_tt,
                end_tt,
                grid_valid: end_tt > start_tt,
                max_coarse_cache_bytes,
            };
            (Some((start_tt, end_tt)), Some(ctx))
        }
    } else {
        (None, None)
    };

    // Stage 0a: initialize every element set and verify endpoint propagation.
    let init_one = |(index, entry): (usize, &TcaCatalogEntry)| -> Result<ActiveSatellite, TcaCatalogSatelliteError> {
        let satellite = Satellite::from_elements_with_opsmode(&entry.elements, entry.opsmode)
            .map_err(|error| TcaCatalogSatelliteError {
                index,
                name: entry.name.clone(),
                error,
            })?;
        satellite
            .propagate_jd_checked_decay(window.start)
            .map_err(|error| TcaCatalogSatelliteError {
                index,
                name: entry.name.clone(),
                error,
            })?;
        if span_seconds > 0.0 {
            satellite
                .propagate_jd_checked_decay(window.end)
                .map_err(|error| TcaCatalogSatelliteError {
                    index,
                    name: entry.name.clone(),
                    error,
                })?;
        }
        Ok(ActiveSatellite {
            orig_index: index,
            satellite,
        })
    };

    let init_results: Vec<_> = match mode {
        #[cfg(feature = "parallel")]
        BatchMode::Parallel => catalog.par_iter().enumerate().map(init_one).collect(),
        _ => catalog.iter().enumerate().map(init_one).collect(),
    };

    let mut active = Vec::with_capacity(catalog.len());
    let mut error_map: HashMap<usize, Sgp4Error> = HashMap::new();
    for result in init_results {
        match result {
            Ok(sat) => active.push(sat),
            Err(err) => {
                error_map.insert(err.index, err.error);
            }
        }
    }

    if span_seconds <= 0.0 || active.is_empty() {
        return Ok(TcaCatalogScreeningReport {
            hits: Vec::new(),
            errors: collect_sorted_errors(catalog, &error_map),
            stats: TcaCatalogStageCounts::default(),
        });
    }

    // Validate Skyfield's 1,000,000-step limit up front against the active
    // catalog's fastest `event_step_days` before allocating any shared grid.
    if let Some((start_tt, end_tt)) = skyfield_tt {
        if end_tt > start_tt {
            let min_step_days = active
                .iter()
                .map(|a| event_step_days(&a.satellite))
                .fold(f64::INFINITY, f64::min);
            let skyfield_steps = (end_tt - start_tt) / min_step_days;
            if !skyfield_steps.is_finite() || skyfield_steps > MAX_SKYFIELD_STEPS {
                return Err(TcaError::EventFinder(EventFinderError::InvalidInput {
                    field: "step_seconds",
                    reason: "too many samples",
                }));
            }
        }
    }

    // Compute full-window analytical bounds once per active satellite and
    // verify in-window propagation for any satellite whose bounds cannot rule
    // out an in-window SGP4 failure before forming any pairs.
    let skip_decay_verify = should_skip_stage0b_decay_verify(controls);
    let verify_one = |sat_entry: ActiveSatellite| -> Result<(ActiveSatellite, SatelliteWindowBounds), (usize, Sgp4Error)> {
        let full_bounds = compute_satellite_bounds(
            &sat_entry.satellite,
            window.start,
            window.end,
            controls,
        );
        if !skip_decay_verify && (!full_bounds.radial_valid || !full_bounds.propagation_safe) {
            verify_in_window_propagation(
                &sat_entry.satellite,
                window,
                span_seconds,
                finder,
                skyfield_tt,
            )
            .map_err(|err| (sat_entry.orig_index, err))?;
        }
        Ok((sat_entry, full_bounds))
    };

    let verified_results: Vec<_> = match mode {
        #[cfg(feature = "parallel")]
        BatchMode::Parallel => active.into_par_iter().map(verify_one).collect(),
        _ => active.into_iter().map(verify_one).collect(),
    };

    let mut orig_indices: Vec<usize> = Vec::with_capacity(verified_results.len());
    let mut satellites: Vec<Satellite> = Vec::with_capacity(verified_results.len());
    let mut full_window_bounds: Vec<SatelliteWindowBounds> =
        Vec::with_capacity(verified_results.len());
    for result in verified_results {
        match result {
            Ok((sat_entry, bounds)) => {
                orig_indices.push(sat_entry.orig_index);
                satellites.push(sat_entry.satellite);
                full_window_bounds.push(bounds);
            }
            Err((orig_index, err)) => {
                error_map.entry(orig_index).or_insert(err);
            }
        }
    }

    let n_active = satellites.len();
    if n_active < 2 {
        return Ok(TcaCatalogScreeningReport {
            hits: Vec::new(),
            errors: collect_sorted_errors(catalog, &error_map),
            stats: TcaCatalogStageCounts::default(),
        });
    }

    // Keep satellite array indexed by active slot; `slot_alive[slot]` tracks
    // satellites that remain valid across the window.
    let mut slot_alive = vec![true; n_active];

    let (mut all_hits, mut stats, unbounded_orig_set) = loop {
        let n_alive = slot_alive.iter().filter(|&&alive| alive).count();
        if n_alive < 2 {
            return Ok(TcaCatalogScreeningReport {
                hits: Vec::new(),
                errors: collect_sorted_errors(catalog, &error_map),
                stats: TcaCatalogStageCounts::default(),
            });
        }

        // Plan bounded-memory time tiling for the shared grid, clamping total
        // grid intervals in f64 before casting so very long finite windows
        // cannot overflow `usize` or stall the tile loop.
        let bytes_per_step = n_alive
            .saturating_mul(BYTES_PER_GRID_SAMPLE)
            .max(BYTES_PER_GRID_SAMPLE);
        let max_samples_per_tile = (options.max_grid_memory_bytes / bytes_per_step).max(2);
        let max_intervals_per_tile = max_samples_per_tile - 1;

        let raw_min_intervals = (span_seconds / MAX_GRID_STEP_SECONDS).ceil();
        let min_intervals_full = if raw_min_intervals.is_finite()
            && raw_min_intervals <= MAX_TOTAL_GRID_INTERVALS as f64
        {
            raw_min_intervals.max(1.0) as usize
        } else {
            MAX_TOTAL_GRID_INTERVALS
        };
        let (time_tiles, total_intervals) = if min_intervals_full <= max_intervals_per_tile {
            let raw_desired = (span_seconds / MIN_GRID_STEP_SECONDS).ceil();
            let desired_intervals =
                if raw_desired.is_finite() && raw_desired <= MAX_TOTAL_GRID_INTERVALS as f64 {
                    raw_desired.max(1.0) as usize
                } else {
                    MAX_TOTAL_GRID_INTERVALS
                };
            (1usize, desired_intervals.min(max_intervals_per_tile).max(1))
        } else {
            let tiles = min_intervals_full.div_ceil(max_intervals_per_tile);
            (tiles, min_intervals_full)
        };

        let mut all_hits: Vec<HitRecord> = Vec::new();
        let mut all_late_errors: Vec<LateErrorRecord> = Vec::new();
        let mut already_searched: HashSet<(usize, usize)> = HashSet::new();
        let mut stats = TcaCatalogStageCounts {
            time_tiles,
            ..TcaCatalogStageCounts::default()
        };

        let nominal_dt_sec = span_seconds / total_intervals as f64;
        let mut unbounded_orig_set: HashSet<usize> = HashSet::new();
        let mut had_late_stage0b_failure = false;

        for tile_idx in 0..time_tiles {
            let interval_lo = tile_idx * max_intervals_per_tile;
            let interval_hi = ((tile_idx + 1) * max_intervals_per_tile).min(total_intervals);
            let tile_intervals = interval_hi - interval_lo;
            let num_samples = tile_intervals + 1;

            let mut tile_jds = Vec::with_capacity(num_samples);
            for local_s in 0..num_samples {
                let global_s = interval_lo + local_s;
                let jd = if global_s == 0 {
                    window.start
                } else if global_s == total_intervals {
                    window.end
                } else {
                    add_seconds_to_julian_date(window.start, global_s as f64 * nominal_dt_sec)
                };
                tile_jds.push(jd);
            }
            let tile_start_jd = tile_jds[0];
            let tile_end_jd = tile_jds[num_samples - 1];
            let tile_span_sec = window_span_seconds(tile_start_jd, tile_end_jd).max(0.0);

            let mut tile_t_sec = Vec::with_capacity(num_samples);
            tile_t_sec.push(0.0);
            for s in 1..num_samples {
                tile_t_sec.push(window_span_seconds(tile_start_jd, tile_jds[s]).max(0.0));
            }
            let mut tile_dt_sec = Vec::with_capacity(tile_intervals);
            let mut max_tile_dt_sec = 0.0_f64;
            for s in 0..tile_intervals {
                let dt = window_span_seconds(tile_jds[s], tile_jds[s + 1]).max(0.0);
                max_tile_dt_sec = max_tile_dt_sec.max(dt);
                tile_dt_sec.push(dt);
            }

            // Stage 0b: propagate each still-alive satellite once on this tile's grid
            // and obtain its analytical SGP4 bounds on `[tile_start_jd, tile_end_jd]`.
            let alive_slots: Vec<usize> = (0..n_active).filter(|&slot| slot_alive[slot]).collect();
            let prep_one = |&slot: &usize| -> Result<PreparedSat, (usize, Sgp4Error)> {
                let sat = &satellites[slot];
                let mut positions = Vec::with_capacity(num_samples);
                for &jd in &tile_jds {
                    match sat.propagate_jd_checked_decay(jd) {
                        Ok(pred) => positions.push([
                            pred.position[0] as f32,
                            pred.position[1] as f32,
                            pred.position[2] as f32,
                        ]),
                        Err(err) => return Err((slot, err)),
                    }
                }
                let bounds = if time_tiles == 1 {
                    full_window_bounds[slot].clone()
                } else {
                    compute_satellite_bounds(sat, tile_start_jd, tile_end_jd, controls)
                };
                Ok(PreparedSat {
                    slot,
                    bounds,
                    positions,
                })
            };

            let prep_results: Vec<_> = match mode {
                #[cfg(feature = "parallel")]
                BatchMode::Parallel => alive_slots.par_iter().map(prep_one).collect(),
                _ => alive_slots.iter().map(prep_one).collect(),
            };

            let mut bounded_pre: Vec<(SortedSat, Vec<[f32; 3]>)> =
                Vec::with_capacity(alive_slots.len());
            let mut unbounded_slots: Vec<usize> = Vec::new();

            for result in prep_results {
                match result {
                    Ok(PreparedSat {
                        slot,
                        bounds,
                        positions,
                    }) => {
                        let orig_index = orig_indices[slot];
                        if !bounds.radial_valid || !bounds.plane_valid || !bounds.grid_valid {
                            unbounded_orig_set.insert(orig_index);
                        }
                        if bounds.radial_valid {
                            bounded_pre.push((
                                SortedSat {
                                    sat_slot: slot,
                                    orig_index,
                                    bounds,
                                },
                                positions,
                            ));
                        } else {
                            unbounded_slots.push(slot);
                        }
                    }
                    Err((slot, err)) => {
                        slot_alive[slot] = false;
                        error_map.entry(orig_indices[slot]).or_insert(err);
                        if tile_idx > 0 {
                            had_late_stage0b_failure = true;
                        }
                    }
                }
            }

            if had_late_stage0b_failure {
                break;
            }

            // Sort bounded satellites deterministically by `r_min_km`, then `orig_index`.
            bounded_pre.sort_by(|(a, _), (b, _)| {
                a.bounds
                    .r_min_km
                    .total_cmp(&b.bounds.r_min_km)
                    .then(a.orig_index.cmp(&b.orig_index))
            });

            let n_bounded = bounded_pre.len();
            let mut bounded: Vec<SortedSat> = Vec::with_capacity(n_bounded);
            let mut grid: Vec<[f32; 3]> = Vec::with_capacity(n_bounded * num_samples);
            for (sat_info, positions) in bounded_pre {
                bounded.push(sat_info);
                grid.extend_from_slice(&positions);
            }

            let ctx = TileContext {
                bounded: &bounded,
                satellites: &satellites,
                grid: &grid,
                num_samples,
                tile_jds: &tile_jds,
                tile_t_sec: &tile_t_sec,
                tile_dt_sec: &tile_dt_sec,
                tile_span_sec,
                nominal_dt_sec,
                max_tile_dt_sec,
                full_window: window,
                threshold,
                finder,
                default_search: default_search.as_ref(),
                already_searched: (time_tiles > 1).then_some(&already_searched),
                plane_margin_scale: controls.plane_margin_scale,
            };

            // Screen bounded-vs-bounded pairs via Stages 1 -> 2 -> 3 -> 4 -> 5.
            let acc = match mode {
                #[cfg(feature = "parallel")]
                BatchMode::Parallel => (0..n_bounded)
                    .into_par_iter()
                    .fold(WorkerAccumulator::default, |mut acc, u| {
                        screen_bounded_row(&ctx, u, &mut acc);
                        acc
                    })
                    .reduce(WorkerAccumulator::default, WorkerAccumulator::merge),
                _ => {
                    let mut acc = WorkerAccumulator::default();
                    for u in 0..n_bounded {
                        screen_bounded_row(&ctx, u, &mut acc);
                        if acc.fatal.is_some() {
                            break;
                        }
                    }
                    acc
                }
            };

            if let Some(fatal) = acc.fatal {
                return Err(fatal);
            }

            // Screen unbounded satellites against every other alive satellite
            // (skipping all filters so an unbounded satellite is never dropped).
            let mut acc_unbounded = WorkerAccumulator::default();
            if !unbounded_slots.is_empty() {
                let mut unbounded_pairs: Vec<(usize, usize)> = Vec::new();
                for (idx_a, &slot_a) in unbounded_slots.iter().enumerate() {
                    for &slot_b in &unbounded_slots[(idx_a + 1)..] {
                        unbounded_pairs.push((slot_a, slot_b));
                    }
                    for b in &bounded {
                        unbounded_pairs.push((slot_a, b.sat_slot));
                    }
                }
                for (slot_a, slot_b) in unbounded_pairs {
                    let (orig_i, slot_i, orig_j, slot_j) =
                        canonical_pair(orig_indices[slot_a], slot_a, orig_indices[slot_b], slot_b);
                    if ctx
                        .already_searched
                        .is_some_and(|seen| seen.contains(&(orig_i, orig_j)))
                    {
                        continue;
                    }
                    run_exact_search(
                        &ctx,
                        orig_i,
                        slot_i,
                        orig_j,
                        slot_j,
                        CoarseCache::None,
                        &mut acc_unbounded,
                    );
                    if let Some(fatal) = acc_unbounded.fatal {
                        return Err(fatal);
                    }
                }
            }

            let tile_acc = acc.merge(acc_unbounded);
            stats.discarded_radial += tile_acc.discarded_radial;
            stats.discarded_orbit_geometry += tile_acc.discarded_orbit_geometry;
            stats.discarded_time_window += tile_acc.discarded_time_window;
            stats.discarded_grid += tile_acc.discarded_grid;
            stats.searched_pairs += tile_acc.searched_count;
            if time_tiles > 1 {
                for pair in tile_acc.searched_pairs {
                    already_searched.insert(pair);
                }
            }
            all_hits.extend(tile_acc.hits);
            all_late_errors.extend(tile_acc.late_errors);
        }

        // If any satellite failed late in Stage 5 or on a later tile in Stage 0b,
        // exclude it and re-screen the surviving satellites so `stats` and `hits`
        // account exclusively for valid satellites.
        if !all_late_errors.is_empty() || had_late_stage0b_failure {
            all_late_errors.sort_by_key(|e| (e.failed_index, e.partner_index));
            let orig_to_slot: HashMap<usize, usize> = orig_indices
                .iter()
                .enumerate()
                .map(|(slot, &orig)| (orig, slot))
                .collect();
            for late in all_late_errors {
                error_map.entry(late.failed_index).or_insert(late.error);
                if let Some(&slot) = orig_to_slot.get(&late.failed_index) {
                    slot_alive[slot] = false;
                }
            }
            continue;
        }

        break (all_hits, stats, unbounded_orig_set);
    };

    // Sort hits deterministically in canonical `(primary_index, secondary_index, seq)` order.
    all_hits.sort_by_key(|h| (h.primary_index, h.secondary_index, h.seq_in_pair));

    let hits: Vec<TcaCatalogHit> = all_hits
        .into_iter()
        .map(|h| TcaCatalogHit {
            primary_index: h.primary_index,
            primary_name: catalog[h.primary_index].name.clone(),
            secondary_index: h.secondary_index,
            secondary_name: catalog[h.secondary_index].name.clone(),
            candidate: h.candidate,
        })
        .collect();

    let errors = collect_sorted_errors(catalog, &error_map);
    let n_valid_final = catalog.len().saturating_sub(errors.len()) as u64;
    stats.pairs_total = n_valid_final * n_valid_final.saturating_sub(1) / 2;
    stats.unbounded_satellites = unbounded_orig_set
        .into_iter()
        .filter(|idx| !error_map.contains_key(idx))
        .count();

    Ok(TcaCatalogScreeningReport {
        hits,
        errors,
        stats,
    })
}

fn collect_sorted_errors(
    catalog: &[TcaCatalogEntry],
    error_map: &HashMap<usize, Sgp4Error>,
) -> Vec<TcaCatalogSatelliteError> {
    let mut errors: Vec<_> = error_map
        .iter()
        .map(|(&index, error)| TcaCatalogSatelliteError {
            index,
            name: catalog[index].name.clone(),
            error: error.clone(),
        })
        .collect();
    errors.sort_by_key(|e| e.index);
    errors
}

#[inline]
fn canonical_pair(
    orig_a: usize,
    slot_a: usize,
    orig_b: usize,
    slot_b: usize,
) -> (usize, usize, usize, usize) {
    if orig_a < orig_b {
        (orig_a, slot_a, orig_b, slot_b)
    } else {
        (orig_b, slot_b, orig_a, slot_a)
    }
}

fn screen_bounded_row(ctx: &TileContext<'_>, u: usize, acc: &mut WorkerAccumulator) {
    if acc.fatal.is_some() {
        return;
    }
    let su = &ctx.bounded[u];
    let r_max_u_plus_d = su.bounds.r_max_km + ctx.threshold;
    let n_bounded = ctx.bounded.len();
    let step_u = ctx
        .default_search
        .as_ref()
        .map(|_| event_step_days(&ctx.satellites[su.sat_slot]));
    let mut u_grid: Option<CachedSatGrid> = None;

    for v in (u + 1)..n_bounded {
        let sv = &ctx.bounded[v];
        // Stage 1: sorted `r_min_km` sweep-and-prune.
        if sv.bounds.r_min_km > r_max_u_plus_d {
            acc.discarded_radial += (n_bounded - v) as u64;
            break;
        }

        let (orig_i, slot_i, orig_j, slot_j) =
            canonical_pair(su.orig_index, su.sat_slot, sv.orig_index, sv.sat_slot);
        if ctx
            .already_searched
            .is_some_and(|seen| seen.contains(&(orig_i, orig_j)))
        {
            continue;
        }

        match filter_pair_stages_2_to_4(ctx, u, v, slot_i, slot_j) {
            PairTileOutcome::DiscardedOrbitGeometry => acc.discarded_orbit_geometry += 1,
            PairTileOutcome::DiscardedTimeWindow => acc.discarded_time_window += 1,
            PairTileOutcome::DiscardedGrid => acc.discarded_grid += 1,
            PairTileOutcome::NeedsSearch => {
                let cache = if let (Some(ds), Some(step_u)) = (ctx.default_search, step_u) {
                    let step_v = event_step_days(&ctx.satellites[sv.sat_slot]);
                    let step_days = f64_min(step_u, step_v);
                    if step_days.to_bits() == step_u.to_bits() && ds.grid_valid {
                        if u_grid.is_none()
                            && v + 1 < n_bounded
                            && ctx.bounded[v + 1].bounds.r_min_km <= r_max_u_plus_d
                            && (ds.end_tt - ds.start_tt) / step_u <= MAX_SKYFIELD_STEPS
                            && CachedSatGrid::estimated_bytes(ds.start_tt, ds.end_tt, step_u)
                                <= ds.max_coarse_cache_bytes
                        {
                            u_grid = Some(CachedSatGrid::build(
                                &ctx.satellites[su.sat_slot],
                                ds.start_tt,
                                ds.end_tt,
                                step_u,
                            ));
                        }
                        match &u_grid {
                            Some(grid) => {
                                if slot_i == su.sat_slot {
                                    CoarseCache::Primary(grid)
                                } else {
                                    CoarseCache::Secondary(grid)
                                }
                            }
                            None => CoarseCache::None,
                        }
                    } else {
                        CoarseCache::None
                    }
                } else {
                    CoarseCache::None
                };
                run_exact_search(ctx, orig_i, slot_i, orig_j, slot_j, cache, acc);
                if acc.fatal.is_some() {
                    return;
                }
            }
        }
    }
}

fn run_exact_search(
    ctx: &TileContext<'_>,
    orig_i: usize,
    slot_i: usize,
    orig_j: usize,
    slot_j: usize,
    coarse_cache: CoarseCache<'_>,
    acc: &mut WorkerAccumulator,
) {
    acc.searched_count += 1;
    if ctx.already_searched.is_some() {
        acc.searched_pairs.push((orig_i, orig_j));
    }
    let result = match ctx.default_search {
        Some(ds) => find_tca_candidates_default_checked(
            &ctx.satellites[slot_i],
            &ctx.satellites[slot_j],
            ctx.full_window,
            ds.span_seconds,
            ds.start,
            ds.end,
            ds.bounds.clone(),
            coarse_cache,
        ),
        None => find_tca_candidates(
            &ctx.satellites[slot_i],
            &ctx.satellites[slot_j],
            ctx.full_window.start,
            ctx.full_window.end,
            ctx.finder,
        ),
    };
    match result {
        Ok(candidates) => {
            for (seq_in_pair, candidate) in candidates.into_iter().enumerate() {
                if candidate.miss_distance_km <= ctx.threshold {
                    acc.hits.push(HitRecord {
                        primary_index: orig_i,
                        secondary_index: orig_j,
                        seq_in_pair,
                        candidate,
                    });
                }
            }
        }
        Err(TcaError::Propagate { object, source }) => {
            let (failed_index, partner_index) = match object {
                TcaObject::Primary => (orig_i, orig_j),
                TcaObject::Secondary => (orig_j, orig_i),
            };
            acc.late_errors.push(LateErrorRecord {
                failed_index,
                partner_index,
                error: source,
            });
        }
        Err(other) => {
            acc.fatal = Some(other);
        }
    }
}

fn filter_pair_stages_2_to_4(
    ctx: &TileContext<'_>,
    u: usize,
    v: usize,
    slot_i: usize,
    slot_j: usize,
) -> PairTileOutcome {
    let bu = &ctx.bounded[u].bounds;
    let bv = &ctx.bounded[v].bounds;
    let d = ctx.threshold;

    // If either satellite lacks a reference plane bound, skip Stages 2 and 3.
    if !bu.plane_valid || !bv.plane_valid {
        return if stage4_may_approach(ctx, u, v, slot_i, slot_j, 0.0, ctx.tile_span_sec) {
            PairTileOutcome::NeedsSearch
        } else {
            PairTileOutcome::DiscardedGrid
        };
    }

    // Stage 2: mutual-node geometry in the pair's co-precessing frame.
    let k_raw = vec3::cross3(bu.w_ref, bv.w_ref);
    let sin2_i = vec3::dot3(k_raw, k_raw);
    if sin2_i < 1.0e-8 {
        // Nearly coplanar reference planes: mutual line of nodes is degenerate.
        return if stage4_may_approach(ctx, u, v, slot_i, slot_j, 0.0, ctx.tile_span_sec) {
            PairTileOutcome::NeedsSearch
        } else {
            PairTileOutcome::DiscardedGrid
        };
    }

    let cos_i_abs = vec3::dot3(bu.w_ref, bv.w_ref).abs();
    let inv_sin_i = 1.0 / sin2_i.sqrt();
    let k_vec = [
        k_raw[0] * inv_sin_i,
        k_raw[1] * inv_sin_i,
        k_raw[2] * inv_sin_i,
    ];

    // Co-precessing Z-rotation rate cancels common secular nodal precession.
    let omega_z = if bu.sin_inc_ref_abs == 0.0 {
        bv.node_rate_rad_per_min
    } else if bv.sin_inc_ref_abs == 0.0 {
        bu.node_rate_rad_per_min
    } else {
        0.5 * (bu.node_rate_rad_per_min + bv.node_rate_rad_per_min)
    };
    let delta_node_u = bu.node_nonlin_rad
        + (bu.node_rate_rad_per_min - omega_z).abs() * bu.dt_half_min * ctx.plane_margin_scale;
    let delta_node_v = bv.node_nonlin_rad
        + (bv.node_rate_rad_per_min - omega_z).abs() * bv.dt_half_min * ctx.plane_margin_scale;

    let h_u =
        (bu.delta_inc_rad + bu.sin_inc_ref_abs * delta_node_u) * bu.r_max_km + 1.0e-9 * bu.r_max_km;
    let h_v =
        (bv.delta_inc_rad + bv.sin_inc_ref_abs * delta_node_v) * bv.r_max_km + 1.0e-9 * bv.r_max_km;

    // Exact cross-track bound perpendicular to `K` in each reference plane.
    let y_max_u = (d + h_v + cos_i_abs * h_u) * inv_sin_i;
    let y_max_v = (d + h_u + cos_i_abs * h_v) * inv_sin_i;

    let x_sq_u = bu.r_min_km * bu.r_min_km - y_max_u * y_max_u - h_u * h_u;
    let x_sq_v = bv.r_min_km * bv.r_min_km - y_max_v * y_max_v - h_v * h_v;
    if x_sq_u <= 0.0 || x_sq_v <= 0.0 || x_sq_u.sqrt() + x_sq_v.sqrt() <= d {
        // Node bands span the full orbit or allow cross-node approach.
        return if stage4_may_approach(ctx, u, v, slot_i, slot_j, 0.0, ctx.tile_span_sec) {
            PairTileOutcome::NeedsSearch
        } else {
            PairTileOutcome::DiscardedGrid
        };
    }

    if !bu.node_angle_valid || !bv.node_angle_valid {
        return if stage4_may_approach(ctx, u, v, slot_i, slot_j, 0.0, ctx.tile_span_sec) {
            PairTileOutcome::NeedsSearch
        } else {
            PairTileOutcome::DiscardedGrid
        };
    }

    // Spherical-triangle bound on true argument of latitude `su_0` near `+K`/`-K`.
    let phi_k_u = libm::asin((libm::hypot(y_max_u, h_u) / bu.r_min_km).min(1.0));
    let alpha_0_u = phi_k_u + bu.delta_inc_rad + delta_node_u + bu.delta_su_sp_rad;
    let phi_k_v = libm::asin((libm::hypot(y_max_v, h_v) / bv.r_min_km).min(1.0));
    let alpha_0_v = phi_k_v + bv.delta_inc_rad + delta_node_v + bv.delta_su_sp_rad;

    let u_k_u = libm::atan2(vec3::dot3(k_vec, bu.q_ref), vec3::dot3(k_vec, bu.p_ref));
    let u_k_v = libm::atan2(vec3::dot3(k_vec, bv.q_ref), vec3::dot3(k_vec, bv.p_ref));

    // Check radial separation at `+K` (index 0) and `-K` (index 1).
    let ru_nodes = both_node_radial_bounds_km(bu, u_k_u, alpha_0_u);
    let rv_nodes = both_node_radial_bounds_km(bv, u_k_v, alpha_0_v);
    let node_ok = [
        ru_nodes[0].0 <= rv_nodes[0].1 + d && rv_nodes[0].0 <= ru_nodes[0].1 + d,
        ru_nodes[1].0 <= rv_nodes[1].1 + d && rv_nodes[1].0 <= ru_nodes[1].1 + d,
    ];

    if !node_ok[0] && !node_ok[1] {
        return PairTileOutcome::DiscardedOrbitGeometry;
    }

    // Stage 3 (Hoots mutual-node time windows) fused with Stage 4 on overlaps.
    let mut had_time_overlap = false;
    let span = ctx.tile_span_sec;

    for (idx, shift) in [0.0_f64, PI].into_iter().enumerate() {
        if !node_ok[idx] {
            continue;
        }
        let win_u = node_mean_angle_window(bu, u_k_u + shift, alpha_0_u);
        let win_v = node_mean_angle_window(bv, u_k_v + shift, alpha_0_v);

        match (win_u, win_v) {
            (Some((cu, hu)), Some((cv, hv))) => {
                let wu = hu * bu.inv_n_eff_sec_per_rad;
                let wv = hv * bv.inv_n_eff_sec_per_rad;
                let pu = bu.period_sec;
                let pv = bv.period_sec;
                let mut tu = first_passage_time(
                    bu.l_start_rad,
                    bu.n_eff_rad_per_sec,
                    bu.inv_n_eff_sec_per_rad,
                    cu,
                    wu,
                );
                let mut tv = first_passage_time(
                    bv.l_start_rad,
                    bv.n_eff_rad_per_sec,
                    bv.inv_n_eff_sec_per_rad,
                    cv,
                    wv,
                );
                let w_sum = wu + wv;
                let end_u = span + wu;
                let end_v = span + wv;

                while tu <= end_u && tv <= end_v {
                    let diff = tu - tv;
                    if diff.abs() <= w_sum {
                        let lo = (tu - wu).max(tv - wv).max(0.0);
                        let hi = (tu + wu).min(tv + wv).min(span);
                        if lo <= hi {
                            had_time_overlap = true;
                            if stage4_may_approach(ctx, u, v, slot_i, slot_j, lo, hi) {
                                return PairTileOutcome::NeedsSearch;
                            }
                        }
                        if tu + wu < tv + wv {
                            tu += pu;
                        } else {
                            tv += pv;
                        }
                    } else if diff < 0.0 {
                        tu += pu;
                    } else {
                        tv += pv;
                    }
                }
            }
            (Some((cu, hu)), None) => {
                let wu = hu * bu.inv_n_eff_sec_per_rad;
                let pu = bu.period_sec;
                let mut tu = first_passage_time(
                    bu.l_start_rad,
                    bu.n_eff_rad_per_sec,
                    bu.inv_n_eff_sec_per_rad,
                    cu,
                    wu,
                );
                let end_u = span + wu;
                while tu <= end_u {
                    let lo = (tu - wu).max(0.0);
                    let hi = (tu + wu).min(span);
                    if lo <= hi {
                        had_time_overlap = true;
                        if stage4_may_approach(ctx, u, v, slot_i, slot_j, lo, hi) {
                            return PairTileOutcome::NeedsSearch;
                        }
                    }
                    tu += pu;
                }
            }
            (None, Some((cv, hv))) => {
                let wv = hv * bv.inv_n_eff_sec_per_rad;
                let pv = bv.period_sec;
                let mut tv = first_passage_time(
                    bv.l_start_rad,
                    bv.n_eff_rad_per_sec,
                    bv.inv_n_eff_sec_per_rad,
                    cv,
                    wv,
                );
                let end_v = span + wv;
                while tv <= end_v {
                    let lo = (tv - wv).max(0.0);
                    let hi = (tv + wv).min(span);
                    if lo <= hi {
                        had_time_overlap = true;
                        if stage4_may_approach(ctx, u, v, slot_i, slot_j, lo, hi) {
                            return PairTileOutcome::NeedsSearch;
                        }
                    }
                    tv += pv;
                }
            }
            (None, None) => {
                had_time_overlap = true;
                if stage4_may_approach(ctx, u, v, slot_i, slot_j, 0.0, span) {
                    return PairTileOutcome::NeedsSearch;
                }
            }
        }
    }

    if had_time_overlap {
        PairTileOutcome::DiscardedGrid
    } else {
        PairTileOutcome::DiscardedTimeWindow
    }
}

/// Earliest passage center `t_0 >= -w` such that `L_start + n_eff * t_0 == u_center (mod 2*pi)`.
#[inline]
fn first_passage_time(l_start: f64, n_eff: f64, inv_n_eff: f64, u_center: f64, w: f64) -> f64 {
    let angle_at_neg_w = l_start - n_eff * w;
    let delta = (u_center - angle_at_neg_w).rem_euclid(TAU);
    -w + delta * inv_n_eff
}

/// Stage 4: check whether pair `(u, v)` can come within `ctx.threshold` on
/// `[lo_sec, hi_sec]` using the shared pre-sampled grid plus recursive
/// binary64 chord bisection.
fn stage4_may_approach(
    ctx: &TileContext<'_>,
    u: usize,
    v: usize,
    slot_i: usize,
    slot_j: usize,
    lo_sec: f64,
    hi_sec: f64,
) -> bool {
    let bu = &ctx.bounded[u].bounds;
    let bv = &ctx.bounded[v].bounds;
    if !bu.grid_valid || !bv.grid_valid {
        return true;
    }

    let num_intervals = ctx.tile_dt_sec.len();
    if num_intervals == 0 {
        return true;
    }

    // Locate the minimal grid-interval range `s_start..s_end` covering `[lo_sec, hi_sec]`.
    let mut s_start = if ctx.nominal_dt_sec > 0.0 {
        ((lo_sec / ctx.nominal_dt_sec).floor() as isize).clamp(0, (num_intervals - 1) as isize)
            as usize
    } else {
        0
    };
    while s_start > 0 && ctx.tile_t_sec[s_start] > lo_sec {
        s_start -= 1;
    }
    let mut s_end = if ctx.nominal_dt_sec > 0.0 {
        ((hi_sec / ctx.nominal_dt_sec).ceil() as usize).clamp(s_start + 1, num_intervals)
    } else {
        num_intervals
    };
    while s_end < num_intervals && ctx.tile_t_sec[s_end] < hi_sec {
        s_end += 1;
    }

    let v_rel = bu.v_max_km_s + bv.v_max_km_s;
    let j_exact = bu.grid_jump_km + bv.grid_jump_km;
    let j_grid = j_exact + bu.f32_quant_km + bv.f32_quant_km;
    let thresh_grid = ctx.threshold + j_grid;
    let use_chord = bu.c2_smooth && bv.c2_smooth;
    let a_rel = if use_chord {
        bu.a_max_km_s2 + bv.a_max_km_s2
    } else {
        0.0
    };

    let v_dt_max = v_rel * ctx.max_tile_dt_sec * (1.0 + 1.0e-12);
    let safe_one_step = thresh_grid + v_dt_max;
    let safe_one_step_sq = safe_one_step * safe_one_step;
    let inv_v_dt_max = if v_dt_max > 0.0 { 1.0 / v_dt_max } else { 0.0 };
    let direct_hit_limit = (ctx.threshold - j_grid).max(0.0);
    let direct_hit_sq = direct_hit_limit * direct_hit_limit;

    let gu = &ctx.grid[u * ctx.num_samples..(u + 1) * ctx.num_samples];
    let gv = &ctx.grid[v * ctx.num_samples..(v + 1) * ctx.num_samples];

    let mut s = s_start;
    while s < s_end {
        let p0 = sub_f32_to_f64(gu[s], gv[s]);
        let d0_sq = vec3::dot3(p0, p0);

        // Fast Lipschitz jump when `d0` exceeds `threshold + j_grid + v_rel * dt`.
        if d0_sq > safe_one_step_sq {
            let d0 = d0_sq.sqrt();
            let skip = ((d0 - thresh_grid) * inv_v_dt_max) as usize;
            s += skip.max(1);
            continue;
        }

        // Instant accept if the sample itself is already strictly inside threshold.
        if direct_hit_limit > 0.0 && d0_sq <= direct_hit_sq {
            return true;
        }

        let p1 = sub_f32_to_f64(gu[s + 1], gv[s + 1]);
        let d1_sq = vec3::dot3(p1, p1);
        if direct_hit_limit > 0.0 && d1_sq <= direct_hit_sq {
            return true;
        }

        let dt_s = ctx.tile_dt_sec[s];

        // Second-order chord bound (no square roots):
        // `||p(t)|| >= d_chord_min - 0.125*a_rel*dt^2 - j_grid`.
        if use_chord {
            let chord_limit = thresh_grid + 0.125 * a_rel * dt_s * dt_s;
            if chord_min_dist_sq(p0, p1) > chord_limit * chord_limit {
                s += 1;
                continue;
            }
        }

        // First-order two-endpoint bound: `||p(t)|| >= 0.5*(d0 + d1 - v_rel*dt) - j_grid`.
        let d0 = d0_sq.sqrt();
        let d1 = d1_sq.sqrt();
        if d0 + d1 > 2.0 * thresh_grid + v_rel * dt_s {
            s += 1;
            continue;
        }

        // Stage 4b: exact binary64 recursive chord bisection on `[tile_jds[s], tile_jds[s+1]]`.
        if bisect_interval_may_approach(
            &ctx.satellites[slot_i],
            &ctx.satellites[slot_j],
            ctx.tile_jds[s],
            ctx.tile_jds[s + 1],
            dt_s,
            ctx.threshold,
            j_exact,
            v_rel,
            use_chord,
            a_rel,
        ) {
            return true;
        }

        s += 1;
    }

    false
}

#[inline]
fn sub_f32_to_f64(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [
        f64::from(a[0]) - f64::from(b[0]),
        f64::from(a[1]) - f64::from(b[1]),
        f64::from(a[2]) - f64::from(b[2]),
    ]
}

/// Squared minimum Euclidean distance from the origin to the line segment `[p0, p1]`.
#[inline]
fn chord_min_dist_sq(p0: [f64; 3], p1: [f64; 3]) -> f64 {
    let dp = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let dp_sq = vec3::dot3(dp, dp);
    let u = if dp_sq > 0.0 {
        (-vec3::dot3(p0, dp) / dp_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let c = [p0[0] + u * dp[0], p0[1] + u * dp[1], p0[2] + u * dp[2]];
    vec3::dot3(c, c)
}

#[allow(clippy::too_many_arguments)]
fn bisect_interval_may_approach(
    sat_i: &Satellite,
    sat_j: &Satellite,
    t0: JulianDate,
    t1: JulianDate,
    dt_sec: f64,
    threshold: f64,
    j_exact: f64,
    v_rel: f64,
    use_chord: bool,
    a_rel: f64,
) -> bool {
    let (Ok(pi0), Ok(pj0), Ok(pi1), Ok(pj1)) = (
        sat_i.propagate_jd_checked_decay(t0),
        sat_j.propagate_jd_checked_decay(t0),
        sat_i.propagate_jd_checked_decay(t1),
        sat_j.propagate_jd_checked_decay(t1),
    ) else {
        return true;
    };
    let p0 = vec3::sub3(pi0.position, pj0.position);
    let p1 = vec3::sub3(pi1.position, pj1.position);
    bisect_recursive(
        sat_i, sat_j, t0, p0, t1, p1, dt_sec, threshold, j_exact, v_rel, use_chord, a_rel, 0,
    )
}

#[allow(clippy::too_many_arguments)]
fn bisect_recursive(
    sat_i: &Satellite,
    sat_j: &Satellite,
    t0: JulianDate,
    p0: [f64; 3],
    t1: JulianDate,
    p1: [f64; 3],
    dt_sec: f64,
    threshold: f64,
    j_exact: f64,
    v_rel: f64,
    use_chord: bool,
    a_rel: f64,
    depth: usize,
) -> bool {
    let d0_sq = vec3::dot3(p0, p0);
    let d1_sq = vec3::dot3(p1, p1);
    let thresh_sq = threshold * threshold;
    if d0_sq <= thresh_sq || d1_sq <= thresh_sq {
        return true;
    }

    let thresh_eff = threshold + j_exact;
    let d0 = d0_sq.sqrt();
    let d1 = d1_sq.sqrt();
    if d0 + d1 > 2.0 * thresh_eff + v_rel * dt_sec {
        return false;
    }

    let chord_margin = if use_chord {
        let m = 0.125 * a_rel * dt_sec * dt_sec;
        let lim = thresh_eff + m;
        if chord_min_dist_sq(p0, p1) > lim * lim {
            return false;
        }
        m
    } else {
        0.5 * v_rel * dt_sec
    };

    if depth >= MAX_BISECT_DEPTH || chord_margin <= BISECT_STOP_MARGIN_KM || dt_sec <= 1.0e-3 {
        return true;
    }

    let half_dt = 0.5 * dt_sec;
    let tm = add_seconds_to_julian_date(t0, half_dt);
    let (Ok(pim), Ok(pjm)) = (
        sat_i.propagate_jd_checked_decay(tm),
        sat_j.propagate_jd_checked_decay(tm),
    ) else {
        return true;
    };
    let pm = vec3::sub3(pim.position, pjm.position);
    let dt_left = window_span_seconds(t0, tm).max(0.0);
    let dt_right = window_span_seconds(tm, t1).max(0.0);

    bisect_recursive(
        sat_i,
        sat_j,
        t0,
        p0,
        tm,
        pm,
        dt_left,
        threshold,
        j_exact,
        v_rel,
        use_chord,
        a_rel,
        depth + 1,
    ) || bisect_recursive(
        sat_i,
        sat_j,
        tm,
        pm,
        t1,
        p1,
        dt_right,
        threshold,
        j_exact,
        v_rel,
        use_chord,
        a_rel,
        depth + 1,
    )
}

#[cfg(test)]
mod tests {
    use super::super::bounds::{max_equation_of_center_rad, true_to_mean_unwrapped};
    use super::*;
    use crate::astro::sgp4::{ElementSet, MinutesSinceEpoch};

    #[allow(clippy::too_many_arguments)]
    fn make_elements(
        epoch: JulianDate,
        inclination_deg: f64,
        raan_deg: f64,
        eccentricity: f64,
        argp_deg: f64,
        mean_anomaly_deg: f64,
        mean_motion: f64,
        bstar: f64,
    ) -> ElementSet {
        ElementSet {
            epoch,
            bstar,
            mean_motion_dot: Some(0.0),
            mean_motion_double_dot: Some(0.0),
            eccentricity,
            argument_of_perigee_deg: argp_deg,
            inclination_deg,
            mean_anomaly_deg,
            mean_motion_rev_per_day: mean_motion,
            right_ascension_deg: raan_deg,
            catalog_number: None,
            omm_epoch_days: None,
        }
    }

    fn assert_candidates_bit_identical(actual: &[TcaCandidate], expected: &[TcaCandidate]) {
        assert_eq!(actual.len(), expected.len(), "candidate count mismatch");
        for (a, e) in actual.iter().zip(expected) {
            assert_eq!(a.tca_time.0.to_bits(), e.tca_time.0.to_bits());
            assert_eq!(a.tca_time.1.to_bits(), e.tca_time.1.to_bits());
            assert_eq!(
                a.tca_seconds_since_window_start.to_bits(),
                e.tca_seconds_since_window_start.to_bits()
            );
            assert_eq!(a.miss_distance_km.to_bits(), e.miss_distance_km.to_bits());
            for k in 0..3 {
                assert_eq!(
                    a.relative_position_km[k].to_bits(),
                    e.relative_position_km[k].to_bits()
                );
                assert_eq!(
                    a.relative_velocity_km_s[k].to_bits(),
                    e.relative_velocity_km_s[k].to_bits()
                );
            }
        }
    }

    #[test]
    fn analytical_sgp4_bounds_enclose_dense_trajectories_across_regimes() {
        let epoch = JulianDate(2_461_016.5, 0.0);
        let window = TcaWindow::from_start_and_duration_seconds(epoch, 86_400.0).unwrap();

        let cases = [
            (
                "leo_circular",
                make_elements(epoch, 53.2, 45.0, 0.0002, 90.0, 12.0, 15.06, 2.0e-4),
            ),
            (
                "leo_high_pos_drag",
                make_elements(epoch, 70.0, 110.0, 0.0005, 40.0, 200.0, 15.22, 0.05),
            ),
            (
                "leo_neg_drag",
                make_elements(epoch, 89.0, 10.0, 0.003, 120.0, 5.0, 13.49, -3.5),
            ),
            (
                "leo_low_isimp",
                make_elements(epoch, 51.6, 200.0, 0.0003, 250.0, 80.0, 16.25, 1.0e-3),
            ),
            (
                "molniya_12h_res",
                make_elements(epoch, 63.4, 30.0, 0.74, 270.0, 45.0, 2.006, 0.0),
            ),
            (
                "geo_equatorial_lyddane",
                make_elements(epoch, 0.002, 15.0, 0.0001, 40.0, 120.0, 1.0027, 0.0),
            ),
            (
                "geo_inclined_lyddane",
                make_elements(epoch, 8.5, 220.0, 0.001, 10.0, 300.0, 1.0027, 0.0),
            ),
            (
                "geo_direct_24h_res",
                make_elements(epoch, 15.0, 60.0, 0.002, 180.0, 90.0, 1.0027, 0.0),
            ),
            (
                "heo_themis_lyddane",
                make_elements(epoch, 7.5, 140.0, 0.84, 30.0, 15.0, 0.878, 0.0),
            ),
            (
                "heo_mms_direct",
                make_elements(epoch, 73.4, 260.0, 0.82, 190.0, 270.0, 0.285, 0.0),
            ),
            (
                "retrograde_leo",
                make_elements(epoch, 142.0, 75.0, 0.001, 20.0, 100.0, 13.83, 1.0e-4),
            ),
        ];

        for (label, elems) in cases {
            let sat = Satellite::from_elements(&elems).expect(label);
            let b = compute_satellite_bounds(&sat, window.start, window.end, MarginControls::EXACT);
            assert!(b.radial_valid, "{label} should have radial bounds");
            assert!(b.grid_valid, "{label} should have grid motion bounds");

            let n_steps = 720usize;
            let dt_s = 86_400.0 / n_steps as f64;
            let h_fd = 0.5; // finite-difference step, seconds
            for k in 0..=n_steps {
                let t_sec = k as f64 * dt_s;
                let jd = add_seconds_to_julian_date(window.start, t_sec);
                let p = sat.propagate_jd(jd).expect(label).position;
                let r = vec3::norm3(p);
                assert!(
                    r >= b.r_min_km && r <= b.r_max_km,
                    "{label} step {k}: r={r} outside [{}, {}]",
                    b.r_min_km,
                    b.r_max_km
                );

                // Check plane-normal bound in inertial frame (`omega_z = 0`).
                if b.plane_valid {
                    let h_plane = (b.delta_inc_rad
                        + b.sin_inc_ref_abs
                            * (b.node_nonlin_rad + b.node_rate_rad_per_min.abs() * b.dt_half_min))
                        * b.r_max_km
                        + 1.0e-9 * b.r_max_km;
                    let out_of_plane = vec3::dot3(p, b.w_ref).abs();
                    assert!(
                        out_of_plane <= h_plane,
                        "{label} step {k}: |W.r|={out_of_plane} > h_plane={h_plane}"
                    );
                }

                // Check numerical speed and acceleration against `v_max_km_s` and `a_max_km_s2`.
                if k > 0 && k < n_steps {
                    let pm = sat
                        .propagate_jd(add_seconds_to_julian_date(jd, -h_fd))
                        .expect(label)
                        .position;
                    let pp = sat
                        .propagate_jd(add_seconds_to_julian_date(jd, h_fd))
                        .expect(label)
                        .position;
                    let v_fd = [
                        (pp[0] - pm[0]) / (2.0 * h_fd),
                        (pp[1] - pm[1]) / (2.0 * h_fd),
                        (pp[2] - pm[2]) / (2.0 * h_fd),
                    ];
                    let speed = vec3::norm3(v_fd);
                    assert!(
                        speed <= b.v_max_km_s + b.grid_jump_km / (2.0 * h_fd),
                        "{label} step {k}: speed={speed} > v_max={} (jump={})",
                        b.v_max_km_s,
                        b.grid_jump_km
                    );

                    if b.c2_smooth {
                        let a_fd = [
                            (pp[0] - 2.0 * p[0] + pm[0]) / (h_fd * h_fd),
                            (pp[1] - 2.0 * p[1] + pm[1]) / (h_fd * h_fd),
                            (pp[2] - 2.0 * p[2] + pm[2]) / (h_fd * h_fd),
                        ];
                        let accel = vec3::norm3(a_fd);
                        assert!(
                            accel <= b.a_max_km_s2 * 1.001 + 1.0e-5,
                            "{label} step {k}: accel={accel} > a_max={}",
                            b.a_max_km_s2
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn shrinking_radial_margin_misses_j2_short_period_approach() {
        // An equatorial orbit (`con41 = +2`, J2 shrinks radius by ~9.8 km) and
        // a polar orbit (`con41 = -1`, J2 expands radius by ~4.9 km) whose
        // unperturbed `am` shells are > 12 km apart yet physically cross within
        // 1 km near the equator (`u = 0`).
        let epoch = JulianDate(2_461_016.5, 0.0);
        let sat_eq = make_elements(epoch, 0.1, 0.0, 0.00001, 0.0, 0.0, 15.50, 0.0);
        let s_eq = Satellite::from_elements(&sat_eq).unwrap();
        // Tune `n_pol` and `ma_pol` so the polar orbit meets the equatorial orbit at `epoch` (`z = 0`, `r = r_eq0`).
        let p_eq0 = s_eq.propagate_jd(epoch).unwrap().position;
        let r_eq0 = vec3::norm3(p_eq0);
        let mut ma_pol = 0.0_f64;
        let mut n_pol = 15.52_f64;
        for _ in 0..3 {
            let mut lo_ma = -0.5_f64;
            let mut hi_ma = 0.5_f64;
            for _ in 0..30 {
                let mid_ma = 0.5 * (lo_ma + hi_ma);
                let probe = Satellite::from_elements(&make_elements(
                    epoch,
                    90.0,
                    0.0,
                    0.00001,
                    0.0,
                    mid_ma.rem_euclid(360.0),
                    n_pol,
                    0.0,
                ))
                .unwrap();
                let z = probe.propagate_jd(epoch).unwrap().position[2];
                if z < p_eq0[2] {
                    lo_ma = mid_ma;
                } else {
                    hi_ma = mid_ma;
                }
            }
            ma_pol = 0.5 * (lo_ma + hi_ma);

            let mut lo_n = 15.40_f64;
            let mut hi_n = 15.65_f64;
            for _ in 0..35 {
                let mid_n = 0.5 * (lo_n + hi_n);
                let probe = Satellite::from_elements(&make_elements(
                    epoch,
                    90.0,
                    0.0,
                    0.00001,
                    0.0,
                    ma_pol.rem_euclid(360.0),
                    mid_n,
                    0.0,
                ))
                .unwrap();
                let r_pol0 = vec3::norm3(probe.propagate_jd(epoch).unwrap().position);
                if r_pol0 > r_eq0 {
                    lo_n = mid_n;
                } else {
                    hi_n = mid_n;
                }
            }
            n_pol = 0.5 * (lo_n + hi_n);
        }
        let sat_pol = make_elements(
            epoch,
            90.0,
            0.0,
            0.00001,
            0.0,
            ma_pol.rem_euclid(360.0),
            n_pol,
            0.0,
        );
        let s_pol = Satellite::from_elements(&sat_pol).unwrap();
        let window_start = add_seconds_to_julian_date(epoch, -600.0);
        let window = TcaWindow::from_start_and_duration_seconds(window_start, 1_200.0).unwrap();
        let direct = find_tca_candidates(
            &s_eq,
            &s_pol,
            window.start,
            window.end,
            TcaFinderOptions::default(),
        )
        .unwrap();
        let best_miss = direct
            .iter()
            .map(|c| c.miss_distance_km)
            .fold(f64::INFINITY, f64::min);
        assert!(
            best_miss < 5.0,
            "expected a close approach < 5 km, got {best_miss}"
        );

        let threshold = best_miss + 1.0;
        let catalog = [
            TcaCatalogEntry::new("EQ", sat_eq),
            TcaCatalogEntry::new("POL", sat_pol),
        ];

        let exact = screen_tca_catalog_serial(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert!(
            !exact.hits.is_empty(),
            "exact margins must capture the approach"
        );

        let shrunk = screen_tca_catalog_with_margins(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
            MarginControls {
                radial_margin_scale: 0.0,
                ..MarginControls::EXACT
            },
        )
        .unwrap();
        assert!(
            shrunk.hits.is_empty() && shrunk.stats.discarded_radial == 1,
            "zero radial margin must fail by discarding the pair at Stage 1: {:?}",
            shrunk.stats
        );
    }

    #[test]
    fn shrinking_plane_margin_misses_differential_precession_approach() {
        // Two orbits with opposite nodal precession (`i=53°` vs `i=97.6°`),
        // one eccentric (`e=0.08`), timed so their actual mutual node near the
        // end of a 24 h window has equal radii while the midpoint's stale
        // mutual node is separated radially by > 50 km.
        let epoch = JulianDate(2_461_016.5, 0.0);
        let t_hit_s = 82_000.0;
        let hit_jd = add_seconds_to_julian_date(epoch, t_hit_s);
        let sat_a_el = make_elements(epoch, 53.0, 20.0, 0.08, 45.0, 10.0, 14.2, 0.0);
        let sat_a = Satellite::from_elements(&sat_a_el).unwrap();
        let pos_a = sat_a.propagate_jd(hit_jd).unwrap().position;
        let r_hit = vec3::norm3(pos_a);

        // Construct a circular sun-synchronous orbit passing through `pos_a` at `hit_jd`.
        let mu = 398_600.8_f64;
        let n_rad_s = (mu / (r_hit * r_hit * r_hit)).sqrt();
        let n_rev_day = n_rad_s * 86_400.0 / TAU;
        let inc_b = 97.6_f64.to_radians();
        // Solve `sin(u_b) = pos_a.z / (r_hit * sin(inc_b))` and matching RAAN at `hit_jd`.
        let sin_ub = (pos_a[2] / (r_hit * libm::sin(inc_b))).clamp(-1.0, 1.0);
        let ub = libm::asin(sin_ub);
        let cos_ub = libm::cos(ub);
        let phi_pos = libm::atan2(pos_a[1], pos_a[0]);
        let raan_at_hit = phi_pos - libm::atan2(libm::cos(inc_b) * sin_ub, cos_ub);
        // Back-propagate mean anomaly and RAAN to epoch (approximate J2 nodal rate ~+1 deg/day).
        let probe = Satellite::from_elements(&make_elements(
            epoch,
            97.6,
            raan_at_hit.to_degrees(),
            0.0001,
            0.0,
            ub.to_degrees(),
            n_rev_day,
            0.0,
        ))
        .unwrap();
        let sr = probe.satrec();
        let dt_min = t_hit_s / 60.0;
        let raan0 = (raan_at_hit - sr.nodedot * dt_min)
            .to_degrees()
            .rem_euclid(360.0);
        let m0 = (ub - (sr.mdot + sr.argpdot) * dt_min)
            .to_degrees()
            .rem_euclid(360.0);
        let sat_b_el = make_elements(epoch, 97.6, raan0, 0.0001, 0.0, m0, n_rev_day, 0.0);
        let sat_b = Satellite::from_elements(&sat_b_el).unwrap();

        let window = TcaWindow::from_start_and_duration_seconds(epoch, 86_400.0).unwrap();
        let direct = find_tca_candidates(
            &sat_a,
            &sat_b,
            window.start,
            window.end,
            TcaFinderOptions::default(),
        )
        .unwrap();
        let best_miss = direct
            .iter()
            .map(|c| c.miss_distance_km)
            .fold(f64::INFINITY, f64::min);
        assert!(
            best_miss < 30.0,
            "expected close approach near t_hit, got {best_miss}"
        );

        let threshold = best_miss + 2.0;
        let catalog = [
            TcaCatalogEntry::new("ECC_53", sat_a_el),
            TcaCatalogEntry::new("CIRC_SSO", sat_b_el),
        ];

        let exact = screen_tca_catalog_serial(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert!(
            !exact.hits.is_empty(),
            "exact plane margin must capture the approach"
        );

        let shrunk = screen_tca_catalog_with_margins(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
            MarginControls {
                plane_margin_scale: 0.0,
                ..MarginControls::EXACT
            },
        )
        .unwrap();
        assert!(
            shrunk.hits.is_empty(),
            "zero plane margin must miss the precessed approach: {:?}",
            shrunk.stats
        );
    }

    #[test]
    fn shrinking_time_margin_misses_drag_shifted_node_approach() {
        // Two crossing orbits (orthogonal planes at the same height) where one
        // experiences strong atmospheric drag (`bstar = 0.04`) shifting its
        // node arrival time quadratically over 24 h.
        let epoch = JulianDate(2_461_016.5, 0.0);
        let t_hit_s = 82_800.0;
        let hit_jd = add_seconds_to_julian_date(epoch, t_hit_s);
        let sat_a_el = make_elements(epoch, 90.0, 0.0, 0.0002, 0.0, 0.0, 15.20, 0.04);
        let sat_a = Satellite::from_elements(&sat_a_el).unwrap();
        let pos_a = sat_a.propagate_jd(hit_jd).unwrap().position;
        let r_hit = vec3::norm3(pos_a);
        // Sat A is at RAAN=0, inc=90 (x-z plane). Meet it with Sat B in y-z plane (RAAN=90, inc=90)
        // at a polar crossing, so pick a time when Sat A crosses the North Pole (`z ≈ +r`).
        let mut best_t = t_hit_s;
        let mut best_z = f64::NEG_INFINITY;
        for step in 0..600 {
            let t = 80_000.0 + step as f64 * 10.0;
            let p = sat_a
                .propagate_jd(add_seconds_to_julian_date(epoch, t))
                .unwrap()
                .position;
            if p[2] > best_z {
                best_z = p[2];
                best_t = t;
            }
        }
        let pole_jd = add_seconds_to_julian_date(epoch, best_t);
        let p_pole = sat_a.propagate_jd(pole_jd).unwrap().position;
        let r_pole = vec3::norm3(p_pole);
        let _ = r_hit;
        let mu = 398_600.8_f64;
        let n_b = (mu / (r_pole * r_pole * r_pole)).sqrt() * 86_400.0 / TAU;
        let probe = Satellite::from_elements(&make_elements(
            epoch, 90.0, 90.0, 0.0002, 0.0, 0.0, n_b, 0.0,
        ))
        .unwrap();
        let sr = probe.satrec();
        // At `pole_jd`, want `u = pi/2` (North Pole).
        let m0 = (0.5 * PI - (sr.mdot + sr.argpdot) * (best_t / 60.0))
            .to_degrees()
            .rem_euclid(360.0);
        let sat_b_el = make_elements(epoch, 90.0, 90.0, 0.0002, 0.0, m0, n_b, 0.0);
        let sat_b = Satellite::from_elements(&sat_b_el).unwrap();

        let window = TcaWindow::from_start_and_duration_seconds(epoch, 86_400.0).unwrap();
        let direct = find_tca_candidates(
            &sat_a,
            &sat_b,
            window.start,
            window.end,
            TcaFinderOptions::default(),
        )
        .unwrap();
        let best_miss = direct
            .iter()
            .map(|c| c.miss_distance_km)
            .fold(f64::INFINITY, f64::min);
        assert!(
            best_miss < 15.0,
            "expected polar close approach < 15 km, got {best_miss}"
        );

        let threshold = best_miss + 1.0;
        let catalog = [
            TcaCatalogEntry::new("DRAG_POLAR", sat_a_el),
            TcaCatalogEntry::new("CLEAN_POLAR", sat_b_el),
        ];

        let exact = screen_tca_catalog_serial(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert!(
            !exact.hits.is_empty(),
            "exact time margin must capture drag-shifted approach"
        );

        let shrunk = screen_tca_catalog_with_margins(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
            MarginControls {
                time_margin_scale: 0.0,
                ..MarginControls::EXACT
            },
        )
        .unwrap();
        assert!(
            shrunk.hits.is_empty(),
            "zero time margin must miss drag-shifted approach at Stage 3: {:?}",
            shrunk.stats
        );
    }

    #[test]
    fn shrinking_grid_motion_margin_misses_midpoint_chord_approach() {
        // Two coplanar circular LEO satellites moving in opposite directions
        // (`i = 51.6°` vs `i = 128.4°`, `RAAN = 0°` vs `180°`, identical plane)
        // that pass head-on right at `t = 30 s`, the exact midpoint between
        // shared-grid samples at `t = 0 s` and `t = 60 s`.
        let epoch = JulianDate(2_461_016.5, 0.0);
        let sat_a_el = make_elements(epoch, 51.6, 0.0, 0.0001, 0.0, 0.0, 15.5, 0.0);
        let sat_a = Satellite::from_elements(&sat_a_el).unwrap();
        let mid_jd = add_seconds_to_julian_date(epoch, 30.0);
        let p_mid = sat_a.propagate_jd(mid_jd).unwrap().position;
        // Build retrograde satellite in the same plane (`i = 180 - 51.6`, `RAAN = 180`)
        // reaching `u_b = pi - u_a` at `t = 30 s`.
        let n_deg_s: f64 = 15.5 * 360.0 / 86_400.0;
        let u_a_mid: f64 = 30.0 * n_deg_s;
        let m0_b = (180.0_f64 - u_a_mid - 30.0 * n_deg_s).rem_euclid(360.0);
        let sat_b_el = make_elements(epoch, 180.0 - 51.6, 180.0, 0.0001, 0.0, m0_b, 15.5, 0.0);
        let sat_b = Satellite::from_elements(&sat_b_el).unwrap();
        let p_b_mid = sat_b.propagate_jd(mid_jd).unwrap().position;
        let _ = vec3::norm3(vec3::sub3(p_mid, p_b_mid));

        let window = TcaWindow::from_start_and_duration_seconds(epoch, 60.0).unwrap();
        let direct = find_tca_candidates(
            &sat_a,
            &sat_b,
            window.start,
            window.end,
            TcaFinderOptions::default(),
        )
        .unwrap();
        assert_eq!(direct.len(), 1);
        let miss = direct[0].miss_distance_km;
        assert!(miss < 2.0, "expected head-on approach < 2 km, got {miss}");

        let threshold = miss + 0.5;
        let catalog = [
            TcaCatalogEntry::new("PROGRADE", sat_a_el),
            TcaCatalogEntry::new("RETROGRADE", sat_b_el),
        ];

        let exact = screen_tca_catalog_serial(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert_eq!(exact.hits.len(), 1);
        assert_candidates_bit_identical(&[exact.hits[0].candidate], &direct);

        let shrunk = screen_tca_catalog_with_margins(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
            MarginControls {
                grid_motion_scale: 0.01,
                ..MarginControls::EXACT
            },
        )
        .unwrap();
        assert!(
            shrunk.hits.is_empty() && shrunk.stats.discarded_grid == 1,
            "undersized grid motion margin must miss midpoint curved-chord approach at Stage 4: {:?}",
            shrunk.stats
        );
    }

    #[test]
    fn errors_and_decay_are_reported_by_name_without_stopping_screen() {
        let iss = Satellite::from_tle(
            "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
            "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106",
        )
        .unwrap();
        let fast = Satellite::from_tle(
            "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
            "2 25544  51.6414 295.8524 0003435 262.6267 202.7868 15.64005638121100",
        )
        .unwrap();
        let decaying_in_window = Satellite::from_tle(
            "1 28872U 05037B   05333.02012661  .25992681  00000-0  24476-3 0  1534",
            "2 28872  96.4736 157.9986 0303955 244.0492 110.6523 16.46015938 10708",
        )
        .unwrap();

        let mut bad_ecc = iss.elements().clone();
        bad_ecc.eccentricity = 1.25;
        let mut bad_motion = iss.elements().clone();
        bad_motion.mean_motion_rev_per_day = 0.0;

        // Place window over the decaying satellite's epoch `[0, 3100 s]` where it
        // decays (SGP4 error code 6), and shift ISS + FAST epochs to the same JD.
        let epoch = decaying_in_window.epoch_jd();
        let mut iss_el = iss.elements().clone();
        iss_el.epoch = epoch;
        let mut fast_el = fast.elements().clone();
        fast_el.epoch = epoch;

        let catalog = [
            TcaCatalogEntry::new("BAD_ECC", bad_ecc),
            TcaCatalogEntry::new("ISS", iss_el.clone()),
            TcaCatalogEntry::new("DECAYING", decaying_in_window.elements().clone()),
            TcaCatalogEntry::new("BAD_N", bad_motion),
            TcaCatalogEntry::new("FAST", fast_el.clone()),
        ];

        let window = TcaWindow::from_start_and_duration_seconds(epoch, 4_000.0).unwrap();
        let serial = screen_tca_catalog_serial(
            &catalog,
            window,
            40.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        let parallel = screen_tca_catalog_parallel(
            &catalog,
            window,
            40.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert_eq!(serial, parallel);

        assert_eq!(serial.errors.len(), 3);
        assert_eq!(serial.errors[0].index, 0);
        assert_eq!(serial.errors[0].name, "BAD_ECC");
        assert_eq!(serial.errors[1].index, 2);
        assert_eq!(serial.errors[1].name, "DECAYING");
        assert_eq!(serial.errors[1].error, Sgp4Error::Sgp4 { code: 6 });
        assert_eq!(serial.errors[2].index, 3);
        assert_eq!(serial.errors[2].name, "BAD_N");

        // The two healthy satellites (indices 1 and 4) are still screened cleanly.
        let s1 = Satellite::from_elements(&iss_el).unwrap();
        let s4 = Satellite::from_elements(&fast_el).unwrap();
        let expected = find_tca_candidates(
            &s1,
            &s4,
            window.start,
            window.end,
            TcaFinderOptions::default(),
        )
        .unwrap();
        assert_eq!(serial.hits.len(), expected.len());
        assert_eq!(serial.hits[0].primary_index, 1);
        assert_eq!(serial.hits[0].primary_name, "ISS");
        assert_eq!(serial.hits[0].secondary_index, 4);
        assert_eq!(serial.hits[0].secondary_name, "FAST");
        assert_candidates_bit_identical(
            &serial.hits.iter().map(|h| h.candidate).collect::<Vec<_>>(),
            &expected,
        );
    }

    #[test]
    fn exterior_decay_and_unbounded_satellites_are_never_dropped() {
        // Decays right after `3000 s` (still valid throughout `[0, 3000 s]`),
        // triggering `find_tca_candidates`'s fixed-step fallback.
        let decaying = Satellite::from_tle(
            "1 28872U 05037B   05333.02012661  .25992681  00000-0  24476-3 0  1534",
            "2 28872  96.4736 157.9986 0303955 244.0492 110.6523 16.46015938 10708",
        )
        .unwrap();
        let epoch = decaying.epoch_jd();
        // Extreme eccentricity (`0.96 >= MAX_BOUNDED_EL`) -> unbounded, skips filters.
        let extreme_ecc = make_elements(epoch, 63.4, 150.0, 0.96, 240.0, 10.0, 0.25, 0.0);
        // Retrograde near 180° (`179.9°`) -> unbounded, skips filters.
        let near_180 = make_elements(epoch, 179.9, 10.0, 0.001, 20.0, 30.0, 15.0, 0.0);
        let healthy = make_elements(epoch, 51.6, 120.0, 0.001, 40.0, 200.0, 15.5, 1.0e-4);

        let catalog = [
            TcaCatalogEntry::new("DECAY_AFTER_END", decaying.elements().clone()),
            TcaCatalogEntry::new("EXTREME_ECC", extreme_ecc.clone()),
            TcaCatalogEntry::new("NEAR_180", near_180.clone()),
            TcaCatalogEntry::new("HEALTHY", healthy.clone()),
        ];

        // Verify extreme_ecc and near_180 propagate cleanly across [0, 3000s].
        let s_ext = Satellite::from_elements(&extreme_ecc).unwrap();
        let s_180 = Satellite::from_elements(&near_180).unwrap();
        assert!(s_ext.propagate(MinutesSinceEpoch(0.0)).is_ok());
        assert!(s_180.propagate(MinutesSinceEpoch(0.0)).is_ok());

        let window = TcaWindow::from_start_and_duration_seconds(epoch, 3_000.0).unwrap();
        let threshold = 50_000.0;
        let report = screen_tca_catalog_serial(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert!(
            report.errors.is_empty(),
            "none decayed inside window: {:?}",
            report.errors
        );
        assert!(report.stats.unbounded_satellites >= 2);

        // Compare bit-for-bit against brute-force `find_tca_candidates`.
        let sats: Vec<_> = catalog
            .iter()
            .map(|e| Satellite::from_elements(&e.elements).unwrap())
            .collect();
        let mut expected = Vec::new();
        for i in 0..sats.len() {
            for j in (i + 1)..sats.len() {
                for cand in find_tca_candidates(
                    &sats[i],
                    &sats[j],
                    window.start,
                    window.end,
                    TcaFinderOptions::default(),
                )
                .unwrap()
                {
                    if cand.miss_distance_km <= threshold {
                        expected.push((i, j, cand));
                    }
                }
            }
        }
        assert_eq!(report.hits.len(), expected.len());
        for (hit, (ei, ej, ec)) in report.hits.iter().zip(&expected) {
            assert_eq!((hit.primary_index, hit.secondary_index), (*ei, *ej));
            assert_candidates_bit_identical(&[hit.candidate], &[*ec]);
        }
    }

    #[test]
    fn time_tiled_memory_bound_matches_single_tile_and_parallel_bit_for_bit() {
        let epoch = JulianDate(2_461_016.5, 0.0);
        let mut catalog = Vec::new();
        for k in 0..24usize {
            let raan = (k as f64 * 15.0) % 360.0;
            let ma = (k as f64 * 37.0) % 360.0;
            let n = 15.05 + (k % 3) as f64 * 0.002;
            catalog.push(TcaCatalogEntry::new(
                format!("SAT-{k:02}"),
                make_elements(epoch, 53.2, raan, 0.0003, 90.0, ma, n, 2.0e-4),
            ));
        }
        let window = TcaWindow::from_start_and_duration_seconds(epoch, 21_600.0).unwrap();

        let single_serial = screen_tca_catalog_serial(
            &catalog,
            window,
            150.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        let single_parallel = screen_tca_catalog_parallel(
            &catalog,
            window,
            150.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert_eq!(single_serial, single_parallel);
        assert_eq!(single_serial.stats.time_tiles, 1);

        // Force tiny memory budget so many time tiles are used.
        let tiled_opts = TcaCatalogScreeningOptions::default().with_max_grid_memory_bytes(2_048);
        let tiled_serial = screen_tca_catalog_serial(&catalog, window, 150.0, tiled_opts).unwrap();
        let tiled_parallel =
            screen_tca_catalog_parallel(&catalog, window, 150.0, tiled_opts).unwrap();
        assert!(tiled_serial.stats.time_tiles > 4);
        assert_eq!(tiled_serial, tiled_parallel);
        assert_eq!(tiled_serial.errors, single_serial.errors);
        assert_eq!(tiled_serial.hits.len(), single_serial.hits.len());
        for (a, b) in tiled_serial.hits.iter().zip(&single_serial.hits) {
            assert_eq!(
                (
                    a.primary_index,
                    a.secondary_index,
                    &a.primary_name,
                    &a.secondary_name
                ),
                (
                    b.primary_index,
                    b.secondary_index,
                    &b.primary_name,
                    &b.secondary_name
                )
            );
            assert_candidates_bit_identical(&[a.candidate], &[b.candidate]);
        }
    }

    #[test]
    fn invalid_inputs_return_typed_errors() {
        let start = JulianDate(2_461_016.5, 0.0);
        let end = add_seconds_to_julian_date(start, 3_600.0);
        let window = TcaWindow::new(start, end);

        assert!(matches!(
            screen_tca_catalog_serial(&[], window, -1.0, TcaCatalogScreeningOptions::default()),
            Err(TcaError::InvalidInput {
                field: "miss_distance_threshold_km",
                ..
            })
        ));
        assert!(matches!(
            screen_tca_catalog_serial(
                &[],
                window,
                10.0,
                TcaCatalogScreeningOptions::default().with_max_grid_memory_bytes(0)
            ),
            Err(TcaError::InvalidInput {
                field: "max_grid_memory_bytes",
                ..
            })
        ));
        assert!(matches!(
            screen_tca_catalog_serial(
                &[],
                TcaWindow::new(end, start),
                10.0,
                TcaCatalogScreeningOptions::default()
            ),
            Err(TcaError::InvalidInput {
                field: "window_end",
                ..
            })
        ));
    }

    #[test]
    fn true_to_mean_unwrapped_is_continuous_across_odd_pi_boundaries() {
        let eccentricities = [0.0, 1.0e-4, 0.35, 0.7, 0.94];
        let mut odd_multiples: Vec<f64> = (-5..=5).map(|k| (2 * k + 1) as f64 * PI).collect();
        odd_multiples.push(3.0 * TAU - PI);
        odd_multiples.push(-(3.0 * TAU - PI));

        for &e in &eccentricities {
            let max_eoc = max_equation_of_center_rad(e);
            for &odd_pi in &odd_multiples {
                let lo = odd_pi.next_down();
                let hi = odd_pi.next_up();
                let m_lo = true_to_mean_unwrapped(lo, e);
                let m_mid = true_to_mean_unwrapped(odd_pi, e);
                let m_hi = true_to_mean_unwrapped(hi, e);

                assert!(
                    m_lo <= m_mid && m_mid <= m_hi,
                    "monotonicity failed at odd_pi={odd_pi}, e={e}: {m_lo}, {m_mid}, {m_hi}"
                );
                assert!(
                    (m_hi - m_lo).abs() < 1.0e-11,
                    "discontinuity at odd_pi={odd_pi}, e={e}: span={}",
                    m_hi - m_lo
                );
                assert!(
                    (m_mid - odd_pi).abs() < 1.0e-12,
                    "odd multiple fixed point drifted at odd_pi={odd_pi}, e={e}: diff={}",
                    m_mid - odd_pi
                );
                for (nu, m) in [(lo, m_lo), (odd_pi, m_mid), (hi, m_hi)] {
                    assert!(
                        (m - nu).abs() <= max_eoc + 1.0e-12,
                        "equation of center exceeded bound at nu={nu}, e={e}"
                    );
                }
            }
        }

        // Verify `node_mean_angle_window` when `nu_lo` lands directly on
        // `next_down(PI)` and `next_down(3*TAU - PI)` for an eccentric orbit.
        let epoch = JulianDate(2_461_016.5, 0.0);
        let sat_el = make_elements(epoch, 51.6, 0.0, 0.35, 0.0, 180.0, 4.0, 0.0);
        let sat = Satellite::from_elements(&sat_el).unwrap();
        let window = TcaWindow::from_start_and_duration_seconds(epoch, 3_600.0).unwrap();
        let bounds =
            compute_satellite_bounds(&sat, window.start, window.end, MarginControls::EXACT);
        assert!(bounds.time_valid && !bounds.is_near_circular);

        let alpha_0 = 0.05_f64;
        let half_nu = alpha_0 + bounds.delta_phi_rad;
        for target_nu_lo in [PI.next_down(), (3.0 * TAU - PI).next_down()] {
            let u_center = target_nu_lo + bounds.argp_ref_rad + half_nu;
            let (center, half) = node_mean_angle_window(&bounds, u_center, alpha_0)
                .expect("window at odd-pi boundary must stay valid");
            assert!(
                half > 0.0 && half < PI,
                "half-width must lie in (0, pi), got {half}"
            );
            let nu_mid = u_center - bounds.argp_ref_rad;
            let m_mid = true_to_mean_unwrapped(nu_mid, 0.5 * (bounds.el_min + bounds.el_max));
            let expected_u_mean = bounds.argp_ref_rad + m_mid;
            let phase_err = (center - expected_u_mean + PI).rem_euclid(TAU) - PI;
            assert!(
                phase_err.abs() < half,
                "window center {center} missed expected mean angle {expected_u_mean} (half={half})"
            );
        }
    }

    #[test]
    fn stage3_preserves_approach_when_node_cone_boundary_hits_odd_pi() {
        let epoch = JulianDate(2_461_016.5, 0.0);
        let window = TcaWindow::from_start_and_duration_seconds(epoch, 7_200.0).unwrap();
        let threshold = 15.0;
        let mu = 398_600.8_f64;

        // Helper that evaluates the exact Stage 3 `nu_lo` for `ecc` at `-K`.
        let compute_nu_lo = |ecc_el: &ElementSet, par_el: &ElementSet| -> f64 {
            let s_ecc = Satellite::from_elements(ecc_el).unwrap();
            let s_par = Satellite::from_elements(par_el).unwrap();
            let bu =
                compute_satellite_bounds(&s_ecc, window.start, window.end, MarginControls::EXACT);
            let bv =
                compute_satellite_bounds(&s_par, window.start, window.end, MarginControls::EXACT);
            let k_raw = vec3::cross3(bu.w_ref, bv.w_ref);
            let sin2_i = vec3::dot3(k_raw, k_raw);
            let cos_i_abs = vec3::dot3(bu.w_ref, bv.w_ref).abs();
            let inv_sin_i = 1.0 / sin2_i.sqrt();
            let k_vec = [
                k_raw[0] * inv_sin_i,
                k_raw[1] * inv_sin_i,
                k_raw[2] * inv_sin_i,
            ];
            let omega_z = 0.5 * (bu.node_rate_rad_per_min + bv.node_rate_rad_per_min);
            let delta_node_u =
                bu.node_nonlin_rad + (bu.node_rate_rad_per_min - omega_z).abs() * bu.dt_half_min;
            let delta_node_v =
                bv.node_nonlin_rad + (bv.node_rate_rad_per_min - omega_z).abs() * bv.dt_half_min;
            let h_u = (bu.delta_inc_rad + bu.sin_inc_ref_abs * delta_node_u) * bu.r_max_km
                + 1.0e-9 * bu.r_max_km;
            let h_v = (bv.delta_inc_rad + bv.sin_inc_ref_abs * delta_node_v) * bv.r_max_km
                + 1.0e-9 * bv.r_max_km;
            let y_max_u = (threshold + h_v + cos_i_abs * h_u) * inv_sin_i;
            let phi_k_u = libm::asin((libm::hypot(y_max_u, h_u) / bu.r_min_km).min(1.0));
            let alpha_0_u = phi_k_u + bu.delta_inc_rad + delta_node_u + bu.delta_su_sp_rad;
            let u_k_u = libm::atan2(vec3::dot3(k_vec, bu.q_ref), vec3::dot3(k_vec, bu.p_ref));
            (u_k_u + PI) - bu.argp_ref_rad - (alpha_0_u + bu.delta_phi_rad)
        };

        // Construct an eccentric orbit (`e = 0.35`, `inc = 60 deg`, `RAAN = 0 deg`)
        // crossing the `x = 0, z < 0` mutual node `-K` inside `[0, 7200 s]`, paired
        // with an orthogonal circular orbit (`inc = 90 deg`, `RAAN = 90 deg`).
        let ecc_ma0 = 155.0_f64;
        let mut argp_deg = 85.0_f64;
        let mut par_el = make_elements(epoch, 90.0, 90.0, 0.0001, 0.0, 0.0, 2.5, 0.0);

        // Iteratively match the circular partner radius at the `-K` crossing and
        // steer `argp_deg` so `nu_lo` lands on `PI.next_down()`.
        for _ in 0..3 {
            let ecc_probe = make_elements(epoch, 60.0, 0.0, 0.35, argp_deg, ecc_ma0, 4.0, 0.0);
            let s_ecc = Satellite::from_elements(&ecc_probe).unwrap();
            let mut best_t = 3_600.0_f64;
            let mut best_x = f64::INFINITY;
            for step in 10..710 {
                let t = step as f64 * 10.0;
                let p = s_ecc
                    .propagate_jd(add_seconds_to_julian_date(epoch, t))
                    .unwrap()
                    .position;
                if p[2] < 0.0 && p[0].abs() < best_x {
                    best_x = p[0].abs();
                    best_t = t;
                }
            }
            // Refine crossing time `x(t) = 0` to sub-second accuracy.
            let mut lo = (best_t - 10.0).max(0.0);
            let mut hi = (best_t + 10.0).min(7_200.0);
            let x_lo = s_ecc
                .propagate_jd(add_seconds_to_julian_date(epoch, lo))
                .unwrap()
                .position[0];
            for _ in 0..30 {
                let mid = 0.5 * (lo + hi);
                let x_mid = s_ecc
                    .propagate_jd(add_seconds_to_julian_date(epoch, mid))
                    .unwrap()
                    .position[0];
                if (x_lo <= 0.0 && x_mid <= 0.0) || (x_lo >= 0.0 && x_mid >= 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let t_cross = 0.5 * (lo + hi);
            let p_hit = s_ecc
                .propagate_jd(add_seconds_to_julian_date(epoch, t_cross))
                .unwrap()
                .position;
            let r_node = vec3::norm3(p_hit);
            let n_par = (mu / (r_node * r_node * r_node)).sqrt() * 86_400.0 / TAU;
            let u_par_at_hit = libm::atan2(p_hit[2], p_hit[1]);
            let probe_par = Satellite::from_elements(&make_elements(
                epoch, 90.0, 90.0, 0.0001, 0.0, 0.0, n_par, 0.0,
            ))
            .unwrap();
            let sr_par = probe_par.satrec();
            let m0_par = (u_par_at_hit - (sr_par.mdot + sr_par.argpdot) * (t_cross / 60.0))
                .to_degrees()
                .rem_euclid(360.0);
            par_el = make_elements(epoch, 90.0, 90.0, 0.0001, 0.0, m0_par, n_par, 0.0);

            for _ in 0..30 {
                let ecc_el = make_elements(epoch, 60.0, 0.0, 0.35, argp_deg, ecc_ma0, 4.0, 0.0);
                let nu_lo = compute_nu_lo(&ecc_el, &par_el);
                let delta_rad = nu_lo - PI.next_down();
                if delta_rad.abs() < 1.0e-15 {
                    break;
                }
                argp_deg = (argp_deg + delta_rad.to_degrees()).rem_euclid(360.0);
            }
        }

        // Fine-search a few ULPs around `argp_deg` so the final `(ecc_el, par_el)`
        // pair lands on an exact bit where `floor((nu_lo + PI) / TAU)` produces
        // `nu_w < -PI`.
        let mut best_argp = argp_deg;
        let mut found_trigger = false;
        for step in -20_i64..=20_i64 {
            let cand_argp = f64::from_bits((argp_deg.to_bits() as i64 + step) as u64);
            let ecc_el = make_elements(epoch, 60.0, 0.0, 0.35, cand_argp, ecc_ma0, 4.0, 0.0);
            let nu_lo = compute_nu_lo(&ecc_el, &par_el);
            let turns = libm::floor((nu_lo + PI) / TAU);
            if nu_lo - turns * TAU < -PI {
                best_argp = cand_argp;
                found_trigger = true;
                break;
            }
        }
        assert!(found_trigger, "failed to hit odd-pi branch-cut trigger bit");

        let ecc_el = make_elements(epoch, 60.0, 0.0, 0.35, best_argp, ecc_ma0, 4.0, 0.0);
        let final_nu_lo = compute_nu_lo(&ecc_el, &par_el);
        let turns = libm::floor((final_nu_lo + PI) / TAU);
        assert!(
            final_nu_lo - turns * TAU < -PI,
            "final pair must sit on the odd-pi trigger bit"
        );

        let s_ecc = Satellite::from_elements(&ecc_el).unwrap();
        let s_par = Satellite::from_elements(&par_el).unwrap();
        let direct: Vec<_> = find_tca_candidates(
            &s_ecc,
            &s_par,
            window.start,
            window.end,
            TcaFinderOptions::default(),
        )
        .unwrap()
        .into_iter()
        .filter(|c| c.miss_distance_km <= threshold)
        .collect();
        assert!(
            !direct.is_empty(),
            "expected a close approach <= {threshold} km"
        );

        let catalog = [
            TcaCatalogEntry::new("ECC_ODD_PI", ecc_el),
            TcaCatalogEntry::new("CROSS_PARTNER", par_el),
        ];
        let serial = screen_tca_catalog_serial(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        let parallel = screen_tca_catalog_parallel(
            &catalog,
            window,
            threshold,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert_eq!(serial, parallel);
        assert!(serial.errors.is_empty());
        assert_eq!(serial.hits.len(), direct.len());
        assert_candidates_bit_identical(
            &serial.hits.iter().map(|h| h.candidate).collect::<Vec<_>>(),
            &direct,
        );
    }

    #[test]
    fn subgrid_perigee_decay_is_reported_and_preserves_stage_counts() {
        let epoch = JulianDate(2_461_016.5, 0.0);
        let window = TcaWindow::from_start_and_duration_seconds(epoch, 3_600.0).unwrap();

        // Eccentric orbit (`inc = 51.6 deg`, `e = 0.25`, `n = 11.091383 rev/day`)
        // timed so perigee dips below `1.0 R_E` (`mrt < 1.0`, SGP4 code 6) at
        // `t = 90 s` while every 180 s shared-grid sample succeeds.
        let n_rev_day = 11.091_383_f64;
        let ma_at_start_deg = (360.0 - 90.0 * (n_rev_day * 360.0 / 86_400.0)).rem_euclid(360.0);
        let subgrid_el =
            make_elements(epoch, 51.6, 0.0, 0.25, 0.0, ma_at_start_deg, n_rev_day, 0.0);
        let subgrid_sat = Satellite::from_elements(&subgrid_el).unwrap();

        // Confirm every 180 s shared-grid sample succeeds while `t = 90 s` fails with code 6.
        for k in 0..=20usize {
            let jd = add_seconds_to_julian_date(epoch, k as f64 * 180.0);
            assert!(
                subgrid_sat.propagate_jd(jd).is_ok(),
                "expected 180 s sample k={k} to succeed"
            );
        }
        assert_eq!(
            subgrid_sat.propagate_jd(add_seconds_to_julian_date(epoch, 90.0)),
            Err(Sgp4Error::Sgp4 { code: 6 })
        );

        let geo_el = make_elements(epoch, 0.05, 45.0, 0.0002, 0.0, 120.0, 1.0027, 0.0);
        let close_partner_el = make_elements(
            epoch,
            51.6,
            0.0,
            0.22,
            0.0,
            (ma_at_start_deg + 1.0).rem_euclid(360.0),
            10.5,
            0.0,
        );

        // Case 1: paired only with disjoint GEO (Stage 1 would discard the pair).
        // Must still report `SUBGRID_DECAY` regardless of threshold, memory budget,
        // or search options.
        let disjoint_cat = [
            TcaCatalogEntry::new("SUBGRID_DECAY", subgrid_el.clone()),
            TcaCatalogEntry::new("GEO", geo_el.clone()),
        ];
        for (threshold, opts) in [
            (50.0, TcaCatalogScreeningOptions::default()),
            (500.0, TcaCatalogScreeningOptions::default()),
            (
                50.0,
                TcaCatalogScreeningOptions::default().with_max_grid_memory_bytes(256),
            ),
            (
                50.0,
                TcaCatalogScreeningOptions::default().with_finder(TcaFinderOptions {
                    coarse_step_seconds: 60.0,
                    time_tolerance_seconds: 0.001,
                }),
            ),
            (
                50.0,
                TcaCatalogScreeningOptions::default().with_finder(TcaFinderOptions {
                    coarse_step_seconds: 600.0,
                    time_tolerance_seconds: 1.0,
                }),
            ),
        ] {
            let serial = screen_tca_catalog_serial(&disjoint_cat, window, threshold, opts).unwrap();
            let parallel =
                screen_tca_catalog_parallel(&disjoint_cat, window, threshold, opts).unwrap();
            assert_eq!(serial, parallel);
            assert!(serial.hits.is_empty());
            assert_eq!(serial.errors.len(), 1);
            assert_eq!(serial.errors[0].index, 0);
            assert_eq!(serial.errors[0].name, "SUBGRID_DECAY");
            assert_eq!(serial.errors[0].error, Sgp4Error::Sgp4 { code: 6 });
            assert_eq!(serial.stats.pairs_total, 0);
            assert_eq!(
                serial.stats.discarded_radial
                    + serial.stats.discarded_orbit_geometry
                    + serial.stats.discarded_time_window
                    + serial.stats.discarded_grid
                    + serial.stats.searched_pairs,
                0
            );
        }

        // Case 2: paired with one close partner and one disjoint GEO (`time_tiles = 1`).
        // Single-tile stage-count conservation must hold strictly.
        let triple_cat = [
            TcaCatalogEntry::new("SUBGRID_DECAY", subgrid_el),
            TcaCatalogEntry::new("CLOSE_PARTNER", close_partner_el),
            TcaCatalogEntry::new("GEO", geo_el),
        ];
        let serial = screen_tca_catalog_serial(
            &triple_cat,
            window,
            500.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        let parallel = screen_tca_catalog_parallel(
            &triple_cat,
            window,
            500.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert_eq!(serial, parallel);
        assert_eq!(serial.errors.len(), 1);
        assert_eq!(serial.errors[0].name, "SUBGRID_DECAY");
        assert_eq!(serial.errors[0].error, Sgp4Error::Sgp4 { code: 6 });
        assert_eq!(serial.stats.time_tiles, 1);
        assert_eq!(serial.stats.pairs_total, 1);
        let stage_sum = serial.stats.discarded_radial
            + serial.stats.discarded_orbit_geometry
            + serial.stats.discarded_time_window
            + serial.stats.discarded_grid
            + serial.stats.searched_pairs;
        assert_eq!(
            stage_sum, serial.stats.pairs_total,
            "single-tile stage counts must conserve pairs_total: {:?}",
            serial.stats
        );

        // Case 3: force a late Stage 5 failure (skipping Stage 0b decay verification)
        // and verify the retry path still conserves single-tile stage counts.
        let late_report = screen_tca_catalog_with_margins(
            &triple_cat,
            window,
            500.0,
            TcaCatalogScreeningOptions::default(),
            MarginControls {
                skip_stage0b_decay_verify: true,
                ..MarginControls::EXACT
            },
        )
        .unwrap();
        assert_eq!(late_report.errors, serial.errors);
        assert_eq!(late_report.hits, serial.hits);
        assert_eq!(late_report.stats.time_tiles, 1);
        assert_eq!(late_report.stats.pairs_total, 1);
        let late_sum = late_report.stats.discarded_radial
            + late_report.stats.discarded_orbit_geometry
            + late_report.stats.discarded_time_window
            + late_report.stats.discarded_grid
            + late_report.stats.searched_pairs;
        assert_eq!(
            late_sum, late_report.stats.pairs_total,
            "late-error retry must preserve single-tile stage conservation: {:?}",
            late_report.stats
        );
    }

    #[test]
    fn upfront_sample_count_validation_rejects_excessive_fixed_step_and_skyfield_windows() {
        let epoch = JulianDate(2_461_016.5, 0.0);
        let leo_el = make_elements(epoch, 51.64, 10.0, 0.0003, 90.0, 20.0, 15.54, 0.0);
        let geo_el = make_elements(epoch, 0.05, 40.0, 0.0002, 0.0, 10.0, 1.0027, 0.0);
        let leo_sat = Satellite::from_elements(&leo_el).unwrap();
        let geo1_sat = Satellite::from_elements(&geo_el).unwrap();

        let disjoint_leo_geo = [
            TcaCatalogEntry::new("LEO", leo_el.clone()),
            TcaCatalogEntry::new("GEO", geo_el),
        ];

        // 1. Explicit fixed-step `too many samples` must fail up front even when
        // Stage 1 would discard all pairs or the catalog is empty.
        let day_window = TcaWindow::from_start_and_duration_seconds(epoch, 86_400.0).unwrap();
        let bad_fixed = TcaFinderOptions {
            coarse_step_seconds: 1.0e-5,
            time_tolerance_seconds: 1.0e-6,
        };
        let expected_fixed_err = find_tca_candidates(
            &leo_sat,
            &geo1_sat,
            day_window.start,
            day_window.end,
            bad_fixed,
        )
        .unwrap_err();
        let fixed_opts = TcaCatalogScreeningOptions::default().with_finder(bad_fixed);
        for cat in [&disjoint_leo_geo[..], &disjoint_leo_geo[..1], &[][..]] {
            let err_s = screen_tca_catalog_serial(cat, day_window, 50.0, fixed_opts).unwrap_err();
            let err_p = screen_tca_catalog_parallel(cat, day_window, 50.0, fixed_opts).unwrap_err();
            assert_eq!(err_s.to_string(), expected_fixed_err.to_string());
            assert_eq!(err_p.to_string(), expected_fixed_err.to_string());
            assert!(matches!(
                err_s,
                TcaError::EventFinder(EventFinderError::InvalidInput {
                    field: "step_seconds",
                    reason: "too many samples",
                })
            ));
        }

        // 2. Default Skyfield search over 9-year and 10-year windows (> 1,000,000
        // Skyfield steps for LEO) must fail immediately before grid allocation.
        for years in [9.0_f64, 10.0_f64] {
            let long_window =
                TcaWindow::from_start_and_duration_seconds(epoch, years * 365.25 * 86_400.0)
                    .unwrap();
            let expected_err = find_tca_candidates(
                &leo_sat,
                &geo1_sat,
                long_window.start,
                long_window.end,
                TcaFinderOptions::default(),
            )
            .unwrap_err();
            let err_s = screen_tca_catalog_serial(
                &disjoint_leo_geo,
                long_window,
                50.0,
                TcaCatalogScreeningOptions::default(),
            )
            .unwrap_err();
            let err_p = screen_tca_catalog_parallel(
                &disjoint_leo_geo,
                long_window,
                50.0,
                TcaCatalogScreeningOptions::default(),
            )
            .unwrap_err();
            assert_eq!(err_s.to_string(), expected_err.to_string());
            assert_eq!(err_p.to_string(), expected_err.to_string());
            assert!(matches!(
                err_s,
                TcaError::EventFinder(EventFinderError::InvalidInput {
                    field: "step_seconds",
                    reason: "too many samples",
                })
            ));
        }

        // 3. Valid long finite windows stay bounded in grid size and complete
        // promptly without stalling the tile loop.
        let meo1_el = make_elements(epoch, 55.0, 40.0, 0.0005, 0.0, 10.0, 1.40, 0.0);
        let meo2_el = make_elements(epoch, 55.0, 220.0, 0.0005, 0.0, 190.0, 1.75, 0.0);
        let meo_pair = [
            TcaCatalogEntry::new("MEO1", meo1_el),
            TcaCatalogEntry::new("MEO2", meo2_el),
        ];
        let ten_year_window =
            TcaWindow::from_start_and_duration_seconds(epoch, 10.0 * 365.25 * 86_400.0).unwrap();
        let meo_report = screen_tca_catalog_serial(
            &meo_pair,
            ten_year_window,
            50.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert!(meo_report.errors.is_empty());
        assert!(meo_report.hits.is_empty());

        let leo_high_el = make_elements(epoch, 55.0, 220.0, 0.0005, 0.0, 190.0, 11.0, 0.0);
        let disjoint_leo_pair = [
            TcaCatalogEntry::new("LEO_LOW", leo_el),
            TcaCatalogEntry::new("LEO_HIGH", leo_high_el),
        ];
        let long_fixed_window =
            TcaWindow::from_start_and_duration_seconds(epoch, 50.0 * 365.25 * 86_400.0).unwrap();
        let long_fixed_opts = TcaCatalogScreeningOptions::default().with_finder(TcaFinderOptions {
            coarse_step_seconds: 86_400.0,
            time_tolerance_seconds: 10.0,
        });
        let long_fixed_report =
            screen_tca_catalog_serial(&disjoint_leo_pair, long_fixed_window, 50.0, long_fixed_opts)
                .unwrap();
        assert!(long_fixed_report.errors.is_empty());
        assert!(long_fixed_report.hits.is_empty());
        assert_eq!(long_fixed_report.stats.discarded_radial, 1);
    }

    fn find_rebound_mid_jd(sat: &Satellite, direction: f64) -> JulianDate {
        // Exponentially scan in `direction` (`+1.0` forward, `-1.0` backward)
        // for an epoch far past decay where plain SGP4 rebounds to a normal
        // Earth-orbit radius (`~8,500 km`) while `propagate_jd_checked_decay`
        // refuses it with code 6.
        let epoch = sat.epoch_jd();
        let mut t_prev = 0.0_f64;
        let mut t_cur = 60.0 * direction;
        let mut bracket = None;
        for _ in 0..160 {
            let jd = add_seconds_to_julian_date(epoch, t_cur * 60.0);
            if sat.propagate_jd_checked_decay(jd) == Err(Sgp4Error::Sgp4 { code: 6 }) {
                if let Ok(pred) = sat.propagate_jd(jd) {
                    let r = vec3::norm3(pred.position);
                    if r >= 8_500.0 && r.is_finite() {
                        bracket = Some((t_prev, t_cur));
                        break;
                    }
                }
            }
            t_prev = t_cur;
            t_cur *= 1.15;
        }
        let (mut lo, mut hi) = bracket.expect("satellite must rebound past decay in plain SGP4");
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            let jd = add_seconds_to_julian_date(epoch, mid * 60.0);
            let above = sat.propagate_jd_checked_decay(jd) == Err(Sgp4Error::Sgp4 { code: 6 })
                && sat
                    .propagate_jd(jd)
                    .is_ok_and(|p| vec3::norm3(p.position) >= 8_500.0);
            if above {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        add_seconds_to_julian_date(epoch, hi * 60.0)
    }

    fn make_circular_partner_at_position(epoch: JulianDate, target_pos: [f64; 3]) -> ElementSet {
        let mu = 398_600.8_f64;
        let r_target = vec3::norm3(target_pos);
        let phi_target = libm::atan2(target_pos[2], libm::hypot(target_pos[0], target_pos[1]));
        let lam_target = libm::atan2(target_pos[1], target_pos[0]);
        let inc_rad = (phi_target.abs() + 0.25).min(0.5 * PI);
        let sin_inc = libm::sin(inc_rad);
        let cos_inc = libm::cos(inc_rad);
        let u_target = libm::asin((target_pos[2] / (r_target * sin_inc)).clamp(-1.0, 1.0));
        let alpha_target = libm::atan2(libm::sin(u_target) * cos_inc, libm::cos(u_target));

        let mut a_km = r_target;
        let mut u_cur = u_target;
        let mut raan_cur = lam_target - alpha_target;
        let mut best = make_elements(epoch, 51.6, 0.0, 0.0001, 0.0, 0.0, 15.0, 0.0);
        for _ in 0..8 {
            let n = (mu / (a_km * a_km * a_km)).sqrt() * 86_400.0 / TAU;
            let el = make_elements(
                epoch,
                inc_rad.to_degrees(),
                raan_cur.to_degrees().rem_euclid(360.0),
                0.0001,
                0.0,
                u_cur.to_degrees().rem_euclid(360.0),
                n,
                0.0,
            );
            let q = Satellite::from_elements(&el)
                .unwrap()
                .propagate_jd(epoch)
                .unwrap()
                .position;
            best = el;
            let r_q = vec3::norm3(q);
            let u_q = libm::asin((q[2] / (r_q * sin_inc)).clamp(-1.0, 1.0));
            let lam_q = libm::atan2(q[1], q[0]);
            a_km *= r_target / r_q;
            u_cur += u_target - u_q;
            raan_cur += ((lam_target - lam_q) + PI).rem_euclid(TAU) - PI;
        }
        best
    }

    #[test]
    fn post_decay_rebound_and_am_decay_rejected_across_branches_and_directions() {
        // 1. Full drag (isimp = 0), Space-Track SATCAT 55897 (perigee ~284 km).
        let sat_isimp0 = Satellite::from_tle(
            "1 55897U 22151AAV 25058.12407234  .09435527  24934+0  44853-1 0  9999",
            "2 55897  98.5849 110.9278 0014449 269.2407  90.7207 15.92146194 26688",
        )
        .unwrap();
        assert_eq!(sat_isimp0.satrec().isimp, 0);

        // 2. Simplified drag (isimp = 1, perigee < 220 km), positive and negative B*.
        // Inclination 60 deg (con41 < 0) with small eccentricity keeps `em` inside
        // (0, 1) past `tempa = 0`, so plain SGP4 rebounds cleanly to `Ok`.
        let base_epoch = sat_isimp0.epoch_jd();
        let el_isimp1_pos = make_elements(base_epoch, 60.0, 20.0, 0.0001, 90.0, 15.0, 16.3, 0.05);
        let sat_isimp1_pos = Satellite::from_elements(&el_isimp1_pos).unwrap();
        assert_eq!(sat_isimp1_pos.satrec().isimp, 1);

        let mut el_isimp1_neg = el_isimp1_pos.clone();
        el_isimp1_neg.bstar = -0.05;
        let sat_isimp1_neg = Satellite::from_elements(&el_isimp1_neg).unwrap();
        assert_eq!(sat_isimp1_neg.satrec().isimp, 1);

        let cases = [
            (
                "isimp0_forward",
                sat_isimp0.elements().clone(),
                1.0_f64,
                0i32,
            ),
            (
                "isimp0_backward",
                sat_isimp0.elements().clone(),
                -1.0_f64,
                0i32,
            ),
            ("isimp1_forward", el_isimp1_pos, 1.0_f64, 1i32),
            ("isimp1_backward", el_isimp1_neg, -1.0_f64, 1i32),
        ];

        for (label, decayed_el, direction, expected_isimp) in cases {
            let decayed_sat = Satellite::from_elements(&decayed_el).unwrap();
            assert_eq!(decayed_sat.satrec().isimp, expected_isimp, "{label}");

            let t_mid = find_rebound_mid_jd(&decayed_sat, direction);
            let t_mid_offset = window_span_seconds(decayed_sat.epoch_jd(), t_mid);
            assert!(
                t_mid_offset * direction > 0.0,
                "{label}: rebound epoch must be in requested time direction"
            );

            let win_start = add_seconds_to_julian_date(t_mid, -600.0);
            let win_end = add_seconds_to_julian_date(t_mid, 600.0);
            let window = TcaWindow::new(win_start, win_end);

            // Plain SGP4 looks normal across the entire window, while checked decay refuses it.
            for k in 0..=20usize {
                let jd = add_seconds_to_julian_date(win_start, k as f64 * 60.0);
                let raw = decayed_sat.propagate_jd(jd).expect(label);
                let r = vec3::norm3(raw.position);
                assert!(
                    (6_800.0..=16_000.0).contains(&r),
                    "{label}: expected normal-looking rebound radius, got {r} km"
                );
                assert_eq!(
                    decayed_sat.propagate_jd_checked_decay(jd),
                    Err(Sgp4Error::Sgp4 { code: 6 }),
                    "{label}: checked decay must fail with code 6"
                );
            }

            // Analytical bounds must not claim propagation safety, and Stage 0b
            // verification must reject the decayed satellite directly.
            let bounds = compute_satellite_bounds(
                &decayed_sat,
                window.start,
                window.end,
                MarginControls::EXACT,
            );
            assert!(
                !bounds.propagation_safe,
                "{label}: bounds must not claim propagation_safe after decay"
            );
            assert_eq!(
                verify_in_window_propagation(
                    &decayed_sat,
                    window,
                    1_200.0,
                    TcaFinderOptions::default(),
                    None,
                ),
                Err(Sgp4Error::Sgp4 { code: 6 }),
                "{label}: verify_in_window_propagation must reject post-decay rebound"
            );

            // Place a healthy partner right at the false rebound position at `t_mid`.
            let false_pos = decayed_sat.propagate_jd(t_mid).unwrap().position;
            let false_partner_el = make_circular_partner_at_position(t_mid, false_pos);
            let false_partner_sat = Satellite::from_elements(&false_partner_el).unwrap();
            let false_sep = vec3::norm3(vec3::sub3(
                false_pos,
                false_partner_sat.propagate_jd(t_mid).unwrap().position,
            ));
            assert!(
                false_sep < 1.0,
                "{label}: partner must lie near false rebound position (got {false_sep} km)"
            );

            // Pairwise search must fail with code 6 in both argument orders.
            assert_eq!(
                find_tca_candidates(
                    &decayed_sat,
                    &false_partner_sat,
                    window.start,
                    window.end,
                    TcaFinderOptions::default(),
                ),
                Err(TcaError::Propagate {
                    object: TcaObject::Primary,
                    source: Sgp4Error::Sgp4 { code: 6 },
                }),
                "{label}: pairwise primary"
            );
            assert_eq!(
                find_tca_candidates(
                    &false_partner_sat,
                    &decayed_sat,
                    window.start,
                    window.end,
                    TcaFinderOptions::default(),
                ),
                Err(TcaError::Propagate {
                    object: TcaObject::Secondary,
                    source: Sgp4Error::Sgp4 { code: 6 },
                }),
                "{label}: pairwise secondary"
            );

            // Stage 0a must reject the satellite even alone or on a zero-length window.
            let single_cat = [TcaCatalogEntry::new(label, decayed_el.clone())];
            let single_rep = screen_tca_catalog_serial(
                &single_cat,
                window,
                25.0,
                TcaCatalogScreeningOptions::default(),
            )
            .unwrap();
            assert_eq!(single_rep.errors.len(), 1, "{label}: single-sat error");
            assert_eq!(single_rep.errors[0].name, label);
            assert_eq!(single_rep.errors[0].error, Sgp4Error::Sgp4 { code: 6 });

            let zero_window = TcaWindow::new(t_mid, t_mid);
            let pair_cat = [
                TcaCatalogEntry::new(label, decayed_el.clone()),
                TcaCatalogEntry::new("FALSE_PARTNER", false_partner_el.clone()),
            ];
            let zero_rep = screen_tca_catalog_serial(
                &pair_cat,
                zero_window,
                25.0,
                TcaCatalogScreeningOptions::default(),
            )
            .unwrap();
            assert_eq!(zero_rep.errors.len(), 1, "{label}: zero-span error");
            assert_eq!(zero_rep.errors[0].name, label);
            assert_eq!(zero_rep.errors[0].error, Sgp4Error::Sgp4 { code: 6 });

            // Healthy background pair with a real close approach inside `window`.
            let healthy_a = make_elements(t_mid, 51.64, 100.0, 0.0003, 90.0, 45.0, 15.54, 1.0e-4);
            let healthy_b = make_elements(t_mid, 51.64, 100.0, 0.0003, 90.0, 45.01, 15.545, 1.0e-4);

            let baseline_cat = [
                TcaCatalogEntry::new("FALSE_PARTNER", false_partner_el.clone()),
                TcaCatalogEntry::new("HEALTHY_A", healthy_a.clone()),
                TcaCatalogEntry::new("HEALTHY_B", healthy_b.clone()),
            ];
            let baseline = screen_tca_catalog_serial(
                &baseline_cat,
                window,
                25.0,
                TcaCatalogScreeningOptions::default(),
            )
            .unwrap();
            assert!(baseline.errors.is_empty(), "{label}: baseline errors");
            assert!(!baseline.hits.is_empty(), "{label}: baseline must have hit");

            let full_cat = [
                TcaCatalogEntry::new(label, decayed_el),
                TcaCatalogEntry::new("FALSE_PARTNER", false_partner_el),
                TcaCatalogEntry::new("HEALTHY_A", healthy_a),
                TcaCatalogEntry::new("HEALTHY_B", healthy_b),
            ];
            let serial = screen_tca_catalog_serial(
                &full_cat,
                window,
                25.0,
                TcaCatalogScreeningOptions::default(),
            )
            .unwrap();
            let parallel = screen_tca_catalog_parallel(
                &full_cat,
                window,
                25.0,
                TcaCatalogScreeningOptions::default(),
            )
            .unwrap();
            assert_eq!(serial, parallel, "{label}: serial vs parallel");
            assert_eq!(serial.errors.len(), 1, "{label}: full catalog error count");
            assert_eq!(serial.errors[0].index, 0);
            assert_eq!(serial.errors[0].name, label);
            assert_eq!(serial.errors[0].error, Sgp4Error::Sgp4 { code: 6 });
            assert_eq!(serial.hits.len(), baseline.hits.len(), "{label}: hit count");
            for (got, exp) in serial.hits.iter().zip(&baseline.hits) {
                assert_eq!(got.primary_index, exp.primary_index + 1);
                assert_eq!(got.secondary_index, exp.secondary_index + 1);
                assert_eq!(got.primary_name, exp.primary_name);
                assert_eq!(got.secondary_name, exp.secondary_name);
                assert_candidates_bit_identical(&[got.candidate], &[exp.candidate]);
            }
            assert_eq!(serial.stats.pairs_total, 3);
            assert_eq!(
                serial.stats.discarded_radial
                    + serial.stats.discarded_orbit_geometry
                    + serial.stats.discarded_time_window
                    + serial.stats.discarded_grid
                    + serial.stats.searched_pairs,
                serial.stats.pairs_total
            );
        }

        // Polar near-circular orbit with `am < 1.0` whose J2 short-period uplift
        // keeps `mrt > 1.0` everywhere: plain SGP4 succeeds and `radial_valid` is
        // true, yet `propagate_jd_checked_decay` refuses it and `propagation_safe`
        // must be false. Paired with a disjoint GEO, Stage 0a must still report it.
        let epoch = JulianDate(2_461_016.5, 0.0);
        let polar_window = TcaWindow::from_start_and_duration_seconds(epoch, 3_600.0).unwrap();
        let polar_am_decay_el = make_elements(epoch, 90.0, 30.0, 0.00117, 270.0, 0.0, 17.038, 0.0);
        let polar_sat = Satellite::from_elements(&polar_am_decay_el).unwrap();
        for k in 0..=20usize {
            let jd = add_seconds_to_julian_date(epoch, k as f64 * 180.0);
            assert!(
                polar_sat.propagate_jd(jd).is_ok(),
                "plain SGP4 must keep mrt > 1.0 at step {k}"
            );
            assert_eq!(
                polar_sat.propagate_jd_checked_decay(jd),
                Err(Sgp4Error::Sgp4 { code: 6 }),
                "checked decay must refuse am < 1.0 at step {k}"
            );
        }
        let polar_bounds = compute_satellite_bounds(
            &polar_sat,
            polar_window.start,
            polar_window.end,
            MarginControls::EXACT,
        );
        assert!(polar_bounds.radial_valid);
        assert!(
            !polar_bounds.propagation_safe,
            "am < 1.0 orbit must not be marked propagation_safe"
        );
        let geo_el = make_elements(epoch, 0.05, 45.0, 0.0002, 0.0, 120.0, 1.0027, 0.0);
        let geo_sat = Satellite::from_elements(&geo_el).unwrap();
        assert_eq!(
            find_tca_candidates(
                &polar_sat,
                &geo_sat,
                polar_window.start,
                polar_window.end,
                TcaFinderOptions::default(),
            ),
            Err(TcaError::Propagate {
                object: TcaObject::Primary,
                source: Sgp4Error::Sgp4 { code: 6 },
            })
        );
        let polar_geo_cat = [
            TcaCatalogEntry::new("POLAR_AM_LT_1", polar_am_decay_el),
            TcaCatalogEntry::new("DISJOINT_GEO", geo_el),
        ];
        let polar_serial = screen_tca_catalog_serial(
            &polar_geo_cat,
            polar_window,
            50.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        let polar_parallel = screen_tca_catalog_parallel(
            &polar_geo_cat,
            polar_window,
            50.0,
            TcaCatalogScreeningOptions::default(),
        )
        .unwrap();
        assert_eq!(polar_serial, polar_parallel);
        assert!(polar_serial.hits.is_empty());
        assert_eq!(polar_serial.errors.len(), 1);
        assert_eq!(polar_serial.errors[0].name, "POLAR_AM_LT_1");
        assert_eq!(polar_serial.errors[0].error, Sgp4Error::Sgp4 { code: 6 });
        assert_eq!(polar_serial.stats.pairs_total, 0);
    }

    #[test]
    fn catalog_row_coarse_grid_cache_matches_pairwise_bits_as_primary_and_secondary() {
        // Place slower satellites at earlier catalog indices and a faster
        // satellite in the middle so when sorted by `r_min_km`, row `u` is
        // paired both as canonical primary (`orig_i == su`) and as canonical
        // secondary (`orig_j == su`), exercising both `CoarseCache::Primary`
        // and `CoarseCache::Secondary`.
        let epoch = JulianDate(2_460_389.5, 0.0);
        let window = TcaWindow::from_start_and_duration_seconds(epoch, 21_600.0).unwrap();
        let catalog = [
            TcaCatalogEntry::new(
                "SLOW_0",
                make_elements(epoch, 51.6, 10.0, 0.001, 40.0, 15.0, 15.10, 1.0e-4),
            ),
            TcaCatalogEntry::new(
                "SLOW_1",
                make_elements(epoch, 51.6, 15.0, 0.001, 45.0, 25.0, 15.12, 1.0e-4),
            ),
            TcaCatalogEntry::new(
                "FAST_MID",
                make_elements(epoch, 51.6, 12.0, 0.001, 42.0, 20.0, 15.55, 1.0e-4),
            ),
            TcaCatalogEntry::new(
                "SLOW_2",
                make_elements(epoch, 51.6, 18.0, 0.001, 48.0, 30.0, 15.15, 1.0e-4),
            ),
            TcaCatalogEntry::new(
                "SLOW_3",
                make_elements(epoch, 51.6, 22.0, 0.001, 50.0, 35.0, 15.20, 1.0e-4),
            ),
        ];
        let opts = TcaCatalogScreeningOptions::default();
        let threshold = 1.0e9;
        let serial = screen_tca_catalog_serial(&catalog, window, threshold, opts).unwrap();
        let parallel = screen_tca_catalog_parallel(&catalog, window, threshold, opts).unwrap();
        assert_eq!(serial, parallel);
        assert!(serial.errors.is_empty());
        assert_eq!(serial.stats.searched_pairs, 10);

        let sats: Vec<Satellite> = catalog
            .iter()
            .map(|e| Satellite::from_elements(&e.elements).unwrap())
            .collect();
        let mut expected = Vec::new();
        for i in 0..sats.len() {
            for j in (i + 1)..sats.len() {
                for cand in find_tca_candidates(
                    &sats[i],
                    &sats[j],
                    window.start,
                    window.end,
                    TcaFinderOptions::default(),
                )
                .unwrap()
                {
                    expected.push((i, j, cand));
                }
            }
        }
        assert_eq!(serial.hits.len(), expected.len());
        for (hit, (i, j, cand)) in serial.hits.iter().zip(&expected) {
            assert_eq!(hit.primary_index, *i);
            assert_eq!(hit.secondary_index, *j);
            assert_candidates_bit_identical(&[hit.candidate], &[*cand]);
        }
    }
}
