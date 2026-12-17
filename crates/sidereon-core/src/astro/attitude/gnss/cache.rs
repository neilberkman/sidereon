//! Turn and half-orbit caches for [`super::GnssAttitudeProvider`].
//!
//! Each cache stores only results already determined solely by the law and the
//! trajectory (never errors), guarded against ULP-scale boundary flicker while
//! keeping per-epoch orbit-shape domain validation intact so defined attitudes
//! match the uncached geometric path bit for bit and error behaviour matches on
//! trajectories satisfying the coverage contract in [`super::AttitudeTrajectory`].

use super::geometry::{wrap_pi, Context};
use super::laws::{
    least_abs_beta, BetaPart, Gap, TurnEvent, BETA_SAMPLE_INTERVALS, ECCENTRICITY_ALLOWANCE,
    STEPPING_MAX_ECCENTRICITY,
};
use super::search::{away_from, conic_fit, passed, HalfOrbit, Search};
use super::{AttitudeTrajectory, GnssAttitudeError};
use crate::astro::math::vec3::norm3;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// Minimum separation in representable binary64 values between a queried epoch
/// and a cached crossing boundary before the cached entry is reused or stored.
pub(super) const BOUNDARY_GUARD_ULPS: u64 = 16;

/// Factor bounding the orbital angular rate ratio `((1 + e) / (1 - e))^2` for
/// orbits with eccentricity at most `0.45` (`(1.45 / 0.55)^2 < 8.0`).
pub(super) const SAFE_RATE_RATIO_BOUND: f64 = 8.0;

/// Combined cache owned by [`super::GnssAttitudeProvider`].
#[derive(Debug, Default)]
pub(super) struct GeometricCache {
    pub(super) halves: HalfOrbitCache,
    pub(super) iov: Vec<IovRegionCache>,
    pub(super) quarters: QuarterTracker,
}

impl GeometricCache {
    pub(super) fn clear(&mut self) {
        self.halves.clear();
        self.iov.clear();
        self.quarters.clear();
    }
}

/// Result of resolving a [`HalfOrbit`] against [`HalfOrbitCache`].
pub(super) enum HalfLookup {
    /// Stable index into [`HalfOrbitCache::entries`].
    Cached(usize),
    /// Resolved on the trajectory but not stored in the cache (for example,
    /// near a boundary or outside the stepping eccentricity limit).
    Uncached(HalfOrbit),
}

/// Cached half orbits for GPS IIA, IIR, IIF and GLONASS-M laws.
///
/// Entries live in an append-only `Vec` so indices remain valid across
/// insertions; `by_start` maintains non-overlapping intervals sorted by
/// `half.start`.
#[derive(Debug, Default)]
pub(super) struct HalfOrbitCache {
    pub(super) entries: Vec<CachedHalfOrbit>,
    by_start: Vec<(f64, usize)>,
    last_idx: Option<usize>,
}

/// Cached geometry, domain status and solved turn data for one half orbit.
#[derive(Debug, Clone)]
pub(super) struct CachedHalfOrbit {
    pub(super) half: HalfOrbit,
    pub(super) start_ctx: Context,
    pub(super) centre_ctx: Context,
    pub(super) last_ctx: Context,
    /// `(a, spread, norm3(start.position))` from [`conic_fit`] across
    /// `start`, `centre` and `end`.
    conic: Option<(f64, f64, f64)>,
    pub(super) least_beta: f64,
    pub(super) beta_samples: Option<[(f64, f64); BETA_SAMPLE_INTERVALS as usize + 2]>,
    /// Cached `beta_parts` keyed by the turn speed's bit pattern.
    pub(super) beta_parts: Option<(u64, [Option<BetaPart>; 2])>,
    pub(super) gps_turn: Option<Option<CachedGpsTurn>>,
    pub(super) glonass_outcome: Option<GlonassHalfOutcome>,
}

/// A solved GPS turn together with its incremental post-zone gap walk.
#[derive(Debug, Clone)]
pub(super) struct CachedGpsTurn {
    pub(super) turn: TurnEvent,
    pub(super) after_zone: Option<AfterZoneState>,
}

impl CachedGpsTurn {
    pub(super) fn new(turn: TurnEvent) -> Self {
        Self {
            turn,
            after_zone: None,
        }
    }
}

/// Incremental state of `after_zone` after a GPS turn's zone ends.
#[derive(Debug, Clone)]
pub(super) struct AfterZoneState {
    pub(super) exit_yaw: f64,
    /// Post-zone yaw rate, or `None` when the yaw met nominal at the zone end.
    pub(super) rate_after: Option<f64>,
    /// First instant after the zone end at which the gap is no longer positive,
    /// once located.
    pub(super) meeting: Option<f64>,
    /// True once the walk reached the exact 1800 s limit without meeting
    /// nominal yaw.
    pub(super) reached_limit: bool,
    /// Furthest visited instant without a meeting.
    pub(super) cursor: Gap,
    /// Current half-orbit index in `0..GPS_HALF_ORBITS`.
    pub(super) half_index: u32,
    /// Current half orbit of the forward walk.
    pub(super) walk_half: HalfOrbit,
    /// Stable cache index for `walk_half`, if present in [`HalfOrbitCache`].
    pub(super) walk_half_idx: Option<usize>,
    /// Stops for `walk_half` once computed.
    pub(super) stops: Option<([(f64, f64); 7], usize)>,
    /// Next stop index in `stops`.
    pub(super) stop_index: usize,
}

/// Cached GLONASS-M outcome over one half orbit.
#[derive(Debug, Clone)]
pub(super) enum GlonassHalfOutcome {
    Nominal,
    Turn(Box<TurnEvent>),
    FromStartRefused(f64),
    ToEndRefused(f64),
    WholeRefused,
}

impl CachedHalfOrbit {
    fn build<T: AttitudeTrajectory + ?Sized>(
        search: &Search<'_, T>,
        half: HalfOrbit,
    ) -> Result<Self, GnssAttitudeError> {
        let start_ctx = search.at(half.start)?;
        let centre_ctx = search.at(half.centre)?;
        let end_ctx = search.at(half.end)?;
        let last_ctx = search.at(half.last())?;
        let conic = conic_fit(&start_ctx, &centre_ctx, &end_ctx)
            .map(|(a, spread)| (a, spread, norm3(start_ctx.position)));
        let least_beta = least_abs_beta(&[start_ctx.beta, centre_ctx.beta, last_ctx.beta]);
        Ok(Self {
            half,
            start_ctx,
            centre_ctx,
            last_ctx,
            conic,
            least_beta,
            beta_samples: None,
            beta_parts: None,
            gps_turn: None,
            glonass_outcome: None,
        })
    }

    fn is_valid_orbit(&self) -> bool {
        if !(self.half.start.is_finite()
            && self.half.centre.is_finite()
            && self.half.end.is_finite()
            && self.half.start < self.half.centre
            && self.half.centre < self.half.end)
        {
            return false;
        }
        matches!(
            self.conic,
            Some((a, spread, _)) if spread / a <= STEPPING_MAX_ECCENTRICITY + ECCENTRICITY_ALLOWANCE
        )
    }

    fn contains_away(&self, t: f64, is_noon: bool) -> bool {
        self.half.noon == is_noon
            && self.half.start <= t
            && t < self.half.end
            && away_from(t, self.half.start, BOUNDARY_GUARD_ULPS)
            && away_from(t, self.half.centre, BOUNDARY_GUARD_ULPS)
            && away_from(t, self.half.end, BOUNDARY_GUARD_ULPS)
    }

    /// Peak orbital rate from the cached conic fit at `ctx`'s angular momentum,
    /// identical to `orbit_peak_rate`.
    pub(super) fn peak_rate(&self, ctx: &Context) -> f64 {
        let Some((a, spread, r_start_norm)) = self.conic else {
            return f64::INFINITY;
        };
        let eccentricity = spread / a;
        if eccentricity <= STEPPING_MAX_ECCENTRICITY + ECCENTRICITY_ALLOWANCE {
            let ratio = norm3(ctx.position) * (a + spread) / r_start_norm;
            let peak = ctx.mu_rate * ratio * ratio;
            if peak.is_finite() {
                peak
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        }
    }
}

impl HalfOrbitCache {
    fn clear(&mut self) {
        self.entries.clear();
        self.by_start.clear();
        self.last_idx = None;
    }

    fn find_containing(&mut self, t: f64, is_noon: bool) -> Option<usize> {
        if let Some(idx) = self.last_idx {
            if self.entries[idx].contains_away(t, is_noon) {
                return Some(idx);
            }
        }
        let pos = self.by_start.partition_point(|&(start, _)| start <= t);
        if pos > 0 {
            let idx = self.by_start[pos - 1].1;
            if self.entries[idx].contains_away(t, is_noon) {
                self.last_idx = Some(idx);
                return Some(idx);
            }
        }
        None
    }

    fn insert_if_disjoint(&mut self, entry: CachedHalfOrbit) -> Option<usize> {
        if !entry.is_valid_orbit() {
            return None;
        }
        let start = entry.half.start;
        let end = entry.half.end;
        let pos = self.by_start.partition_point(|&(s, _)| s < start);
        if pos < self.by_start.len() {
            let existing_idx = self.by_start[pos].1;
            let existing = &self.entries[existing_idx].half;
            if existing.start.to_bits() == start.to_bits()
                && existing.end.to_bits() == end.to_bits()
                && existing.centre.to_bits() == entry.half.centre.to_bits()
                && existing.noon == entry.half.noon
            {
                return Some(existing_idx);
            }
            if end > existing.start {
                return None;
            }
        }
        if pos > 0 {
            let prev = &self.entries[self.by_start[pos - 1].1].half;
            if prev.end > start {
                return None;
            }
        }
        let idx = self.entries.len();
        self.entries.push(entry);
        self.by_start.insert(pos, (start, idx));
        Some(idx)
    }

    /// Resolve the half orbit containing `ctx`, reusing a cached entry when
    /// `ctx.t_s` is safely away from its boundaries.
    pub(super) fn containing<T: AttitudeTrajectory + ?Sized>(
        &mut self,
        search: &Search<'_, T>,
        ctx: &Context,
    ) -> Result<HalfLookup, GnssAttitudeError> {
        let t = ctx.t_s;
        let is_noon = HalfOrbit::is_noon(ctx);
        if let Some(idx) = self.find_containing(t, is_noon) {
            return Ok(HalfLookup::Cached(idx));
        }
        let half = HalfOrbit::containing(search, ctx)?;
        if !(away_from(t, half.start, BOUNDARY_GUARD_ULPS)
            && away_from(t, half.centre, BOUNDARY_GUARD_ULPS)
            && away_from(t, half.end, BOUNDARY_GUARD_ULPS))
        {
            return Ok(HalfLookup::Uncached(half));
        }
        let entry = CachedHalfOrbit::build(search, half)?;
        if let Some(idx) = self.insert_if_disjoint(entry) {
            self.last_idx = Some(idx);
            Ok(HalfLookup::Cached(idx))
        } else {
            Ok(HalfLookup::Uncached(half))
        }
    }

    /// Resolve the half orbit immediately preceding `idx`.
    pub(super) fn previous_of<T: AttitudeTrajectory + ?Sized>(
        &mut self,
        idx: usize,
        search: &Search<'_, T>,
    ) -> Result<HalfLookup, GnssAttitudeError> {
        let half = self.entries[idx].half;
        let pos = self.by_start.partition_point(|&(s, _)| s < half.start);
        if pos > 0 {
            let prev_idx = self.by_start[pos - 1].1;
            let prev = self.entries[prev_idx].half;
            if prev.end.to_bits() == half.start.to_bits() && prev.noon == !half.noon {
                return Ok(HalfLookup::Cached(prev_idx));
            }
        }
        let prev_half = half.previous(search)?;
        let entry = CachedHalfOrbit::build(search, prev_half)?;
        if let Some(prev_idx) = self.insert_if_disjoint(entry) {
            Ok(HalfLookup::Cached(prev_idx))
        } else {
            Ok(HalfLookup::Uncached(prev_half))
        }
    }

    /// Resolve the half orbit immediately following `half`.
    pub(super) fn next_of<T: AttitudeTrajectory + ?Sized>(
        &mut self,
        half: HalfOrbit,
        search: &Search<'_, T>,
    ) -> Result<HalfLookup, GnssAttitudeError> {
        let pos = self.by_start.partition_point(|&(s, _)| s < half.end);
        if pos < self.by_start.len() {
            let next_idx = self.by_start[pos].1;
            let next = self.entries[next_idx].half;
            if next.start.to_bits() == half.end.to_bits() && next.noon == !half.noon {
                return Ok(HalfLookup::Cached(next_idx));
            }
        }
        let next_half = half.next(search)?;
        let entry = CachedHalfOrbit::build(search, next_half)?;
        if let Some(next_idx) = self.insert_if_disjoint(entry) {
            Ok(HalfLookup::Cached(next_idx))
        } else {
            Ok(HalfLookup::Uncached(next_half))
        }
    }
}

/// Verified Galileo IOV / GPS III region pass whose entry sign `gamma` stays
/// constant over `[safe_lo, safe_hi]` within one half orbit.
#[derive(Debug, Clone, Copy)]
pub(super) struct IovRegionCache {
    pub(super) noon: bool,
    pub(super) entry: f64,
    pub(super) gamma: f64,
    /// Number of quarter-orbit sides back from this half orbit's recession side
    /// (`quad 0` for noon, `quad 2` for midnight) to `entry`. Approach-side
    /// epochs in the same half orbit sit `recession_sides - 1` sides after
    /// `entry`.
    pub(super) recession_sides: u32,
    pub(super) safe_lo: f64,
    pub(super) safe_hi: f64,
    pub(super) lo_angle: f64,
    pub(super) lo_mu_rate: f64,
    pub(super) hi_angle: f64,
    pub(super) hi_mu_rate: f64,
}

/// Solved cosine turn start window and start instant for one noon or midnight
/// pass.
#[derive(Debug, Clone, Copy)]
pub(super) struct CachedCosinePass {
    pub(super) window: f64,
    pub(super) start: Option<f64>,
    pub(super) start_ctx: Option<Context>,
}

/// Backward-only tracker of quarter-orbit crossings (`0`, `+pi/2`, `pi`,
/// `-pi/2`) for laws that must not read the trajectory after `ctx.t_s`.
#[derive(Debug, Default)]
pub(super) struct QuarterTracker {
    pub(super) entries: Vec<QuarterEntry>,
    by_t: Vec<(f64, usize)>,
    last_idx: Option<usize>,
}

/// Result of stepping back to the previous quarter crossing with a time floor.
pub(super) enum PrevSince {
    /// Preceding quarter crossing is present in [`QuarterTracker::entries`].
    Cached(usize),
    /// No crossing of the preceding quarter angle lies in `[earliest, curr_t]`.
    NoneInWindow,
    /// Crossing landed too close to `earliest` (within ULP guard) or could not
    /// be linked safely; caller should run the uncached floor check.
    NearBoundary,
}

/// One solved quarter-orbit crossing and the verified forward extent within
/// that quarter.
#[derive(Debug, Clone)]
pub(super) struct QuarterEntry {
    pub(super) quad: u8,
    pub(super) t: f64,
    pub(super) beta: f64,
    verified_t: f64,
    verified_u: f64,
    verified_mu_rate: f64,
    prev_idx: Option<usize>,
    /// `Some(true)` when every epoch verified in this quarter passed
    /// `orbit_shape` with wide margin below the eccentricity and plane-motion
    /// bounds, permitting bounded-step quarter tracking via
    /// [`SAFE_RATE_RATIO_BOUND`]. Never used to skip per-epoch `orbit_shape`.
    low_eccentricity: Option<bool>,
    pub(super) cosine_pass: Option<CachedCosinePass>,
}

pub(super) fn quad_angle(quad: u8) -> f64 {
    match quad & 3 {
        0 => 0.0,
        1 => FRAC_PI_2,
        2 => PI,
        _ => -FRAC_PI_2,
    }
}

pub(super) fn quad_of(ctx: &Context) -> Option<u8> {
    (0..4).find(|&q| passed(ctx, quad_angle(q)) && !passed(ctx, quad_angle((q + 1) & 3)))
}

impl QuarterTracker {
    fn clear(&mut self) {
        self.entries.clear();
        self.by_t.clear();
        self.last_idx = None;
    }

    fn insert_entry(&mut self, entry: QuarterEntry) -> usize {
        let t = entry.t;
        let pos = self.by_t.partition_point(|&(et, _)| et < t);
        if pos < self.by_t.len() {
            let existing_idx = self.by_t[pos].1;
            let existing = &mut self.entries[existing_idx];
            if existing.t == t && existing.quad == entry.quad {
                if entry.verified_t > existing.verified_t {
                    existing.verified_t = entry.verified_t;
                    existing.verified_u = entry.verified_u;
                    existing.verified_mu_rate = entry.verified_mu_rate;
                }
                if existing.prev_idx.is_none() {
                    existing.prev_idx = entry.prev_idx;
                }
                existing.low_eccentricity =
                    match (existing.low_eccentricity, entry.low_eccentricity) {
                        (Some(a), Some(b)) => Some(a && b),
                        (Some(a), None) => Some(a),
                        (None, b) => b,
                    };
                return existing_idx;
            }
        }
        let idx = self.entries.len();
        self.entries.push(entry);
        self.by_t.insert(pos, (t, idx));
        idx
    }

    pub(super) fn set_low_eccentricity(&mut self, idx: usize, low_eccentricity: bool) {
        let slot = &mut self.entries[idx].low_eccentricity;
        *slot = Some(slot.unwrap_or(true) && low_eccentricity);
    }

    fn candidate_at_or_before(&self, t: f64) -> Option<usize> {
        if let Some(idx) = self.last_idx {
            let e = &self.entries[idx];
            if e.t <= t {
                // Confirm no newer entry starts in (e.t, t].
                let pos = self.by_t.partition_point(|&(et, _)| et <= t);
                if pos > 0 && self.by_t[pos - 1].1 == idx {
                    return Some(idx);
                }
            }
        }
        let pos = self.by_t.partition_point(|&(et, _)| et <= t);
        (pos > 0).then(|| self.by_t[pos - 1].1)
    }

    /// Look up the quarter containing `ctx` using only already-verified spans
    /// (zero trajectory reads, no mutation).
    pub(super) fn locate_verified(&self, ctx: &Context) -> Option<usize> {
        let q = quad_of(ctx)?;
        let t = ctx.t_s;
        let idx = self.candidate_at_or_before(t)?;
        let entry = &self.entries[idx];
        if entry.low_eccentricity != Some(true)
            || entry.quad != q
            || !away_from(t, entry.t, BOUNDARY_GUARD_ULPS)
        {
            return None;
        }
        if t <= entry.verified_t {
            return Some(idx);
        }
        let dt = t - entry.verified_t;
        let max_rate = ctx.mu_rate.max(entry.verified_mu_rate);
        if dt > 0.0 && SAFE_RATE_RATIO_BOUND * max_rate * dt < FRAC_PI_4 {
            let u = ctx.argument_from_noon();
            let du = wrap_pi(u - entry.verified_u);
            if du >= 0.0 {
                return Some(idx);
            }
        }
        None
    }

    /// Record the result of `orbit_shape(ctx)` for a located quarter entry,
    /// extending `verified_t` forward only when `ctx` also has wide domain margin.
    pub(super) fn record_verified(&mut self, idx: usize, ctx: &Context, low_eccentricity: bool) {
        self.set_low_eccentricity(idx, low_eccentricity);
        let entry = &mut self.entries[idx];
        if low_eccentricity && ctx.t_s > entry.verified_t {
            entry.verified_t = ctx.t_s;
            entry.verified_u = ctx.argument_from_noon();
            entry.verified_mu_rate = ctx.mu_rate;
        }
        self.last_idx = Some(idx);
    }

    /// Locate or solve (backward-only) the quarter-orbit crossing preceding `ctx`.
    pub(super) fn locate_or_insert<T: AttitudeTrajectory + ?Sized>(
        &mut self,
        ctx: &Context,
        search: &Search<'_, T>,
        low_eccentricity: bool,
    ) -> Result<Option<usize>, GnssAttitudeError> {
        if low_eccentricity {
            if let Some(idx) = self.locate_verified(ctx) {
                self.record_verified(idx, ctx, true);
                return Ok(Some(idx));
            }
        }
        let Some(q) = quad_of(ctx) else {
            return Ok(None);
        };
        let t = ctx.t_s;
        let linked_prev = if low_eccentricity {
            self.candidate_at_or_before(t).and_then(|prev_idx| {
                let prev = &self.entries[prev_idx];
                if prev.quad == ((q + 3) & 3)
                    && prev.low_eccentricity == Some(true)
                    && t > prev.verified_t
                {
                    let dt = t - prev.verified_t;
                    let max_rate = ctx.mu_rate.max(prev.verified_mu_rate);
                    if SAFE_RATE_RATIO_BOUND * max_rate * dt < FRAC_PI_4 {
                        return Some((prev_idx, prev.verified_t));
                    }
                }
                None
            })
        } else {
            None
        };

        let Some(cross_t) = search.crossing(ctx, quad_angle(q), false)? else {
            return Ok(None);
        };
        if !away_from(t, cross_t, BOUNDARY_GUARD_ULPS) || cross_t > t {
            return Ok(None);
        }
        let cross_ctx = search.at(cross_t)?;
        let prev_idx = linked_prev
            .filter(|&(_, prev_verified)| cross_t > prev_verified)
            .map(|(idx, _)| idx);
        let idx = self.insert_entry(QuarterEntry {
            quad: q,
            t: cross_t,
            beta: cross_ctx.beta,
            verified_t: t,
            verified_u: ctx.argument_from_noon(),
            verified_mu_rate: ctx.mu_rate,
            prev_idx,
            low_eccentricity: Some(low_eccentricity),
            cosine_pass: None,
        });
        self.last_idx = Some(idx);
        Ok(Some(idx))
    }

    /// Follow or solve (backward-only) the quarter crossing immediately before
    /// `idx` without reading the trajectory before `earliest`.
    pub(super) fn previous_of_since<T: AttitudeTrajectory + ?Sized>(
        &mut self,
        idx: usize,
        earliest: f64,
        search: &Search<'_, T>,
    ) -> Result<PrevSince, GnssAttitudeError> {
        if let Some(prev) = self.entries[idx].prev_idx {
            return Ok(PrevSince::Cached(prev));
        }
        let curr_t = self.entries[idx].t;
        let prev_q = (self.entries[idx].quad + 3) & 3;
        let curr_ctx = search.at(curr_t)?;
        let Some(prev_t) = search.crossing_since(&curr_ctx, quad_angle(prev_q), earliest)? else {
            return Ok(PrevSince::NoneInWindow);
        };
        if prev_t >= curr_t || !away_from(earliest, prev_t, BOUNDARY_GUARD_ULPS) {
            return Ok(PrevSince::NearBoundary);
        }
        let prev_ctx = search.at(prev_t)?;
        let prev_idx = self.insert_entry(QuarterEntry {
            quad: prev_q,
            t: prev_t,
            beta: prev_ctx.beta,
            verified_t: prev_t,
            verified_u: prev_ctx.argument_from_noon(),
            verified_mu_rate: prev_ctx.mu_rate,
            prev_idx: None,
            low_eccentricity: None,
            cosine_pass: None,
        });
        self.entries[idx].prev_idx = Some(prev_idx);
        Ok(PrevSince::Cached(prev_idx))
    }

    /// Follow or solve (backward-only) the quarter crossing immediately before `idx`.
    pub(super) fn previous_of<T: AttitudeTrajectory + ?Sized>(
        &mut self,
        idx: usize,
        search: &Search<'_, T>,
    ) -> Result<Option<usize>, GnssAttitudeError> {
        if let Some(prev) = self.entries[idx].prev_idx {
            return Ok(Some(prev));
        }
        let curr_t = self.entries[idx].t;
        let prev_q = (self.entries[idx].quad + 3) & 3;
        let curr_ctx = search.at(curr_t)?;
        let Some(prev_t) = search.crossing(&curr_ctx, quad_angle(prev_q), false)? else {
            return Ok(None);
        };
        if prev_t >= curr_t {
            return Ok(None);
        }
        let prev_ctx = search.at(prev_t)?;
        let prev_idx = self.insert_entry(QuarterEntry {
            quad: prev_q,
            t: prev_t,
            beta: prev_ctx.beta,
            verified_t: prev_t,
            verified_u: prev_ctx.argument_from_noon(),
            verified_mu_rate: prev_ctx.mu_rate,
            prev_idx: None,
            low_eccentricity: None,
            cosine_pass: None,
        });
        self.entries[idx].prev_idx = Some(prev_idx);
        Ok(Some(prev_idx))
    }
}
