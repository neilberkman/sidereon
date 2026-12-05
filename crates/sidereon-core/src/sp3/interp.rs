//! SP3 arbitrary-epoch position/clock interpolation.
//!
//! For a consumer-facing summary of the interpolation contract, a utility to
//! verify sidereon's interpolation against a supplied reference series
//! ([`compare_position_series`](crate::sp3::compare_position_series)), and the
//! recommendation on configurable interpolation modes, see that function's
//! module documentation.
//!
//! Two channels with different recipes, each validated against its correct
//! external reference (the two-bars doctrine: capability vs the deployed
//! reference, not a bit-exact port of a convenient primitive):
//!
//! # Position channel: sliding-window Lagrange/Neville (RTKLIB recipe)
//!
//! The satellite position is interpolated with a sliding-window high-degree
//! Lagrange (Neville) polynomial matching RTKLIB `preceph.c` pephpos/interppol:
//! the contiguous run of nodes bracketing the query, the RTKLIB window of up to
//! 11 nodes (degree 10) centred on the query, an `OMEGA_E_DOT` per-node
//! earth-rotation correction into the query-epoch frame, then Neville evaluation
//! per axis. This is the IGS-standard orbit interpolation. It replaced a global
//! not-a-knot cubic spline, which is only degree 3 over the whole day and erred
//! ~200 m at the day boundary and across coverage gaps (a query deep inside a
//! coverage gap is now rejected, never interpolated across). Validated against
//! the RTKLIB reference (`interp_tests`) and end-to-end against ZIM2 PPP truth.
//!
//! # Clock channel: not-a-knot cubic spline (gnssanalysis recipe)
//!
//! The clock is locally smooth, so it keeps the not-a-knot cubic spline matching
//! `scipy.interpolate.CubicSpline(x, y)` with gnssanalysis defaults
//! (`bc_type="not-a-knot"`, `extrapolate=true`), evaluated at the query, with
//! clock-event (`E`) arc splitting. BLAS-free (the not-a-knot solve dispatches
//! to LAPACK `dgtsv`), a legitimate 0-ULP target against scipy.
//!
//! # Node substrate (load-bearing for 0-ULP)
//!
//! Nodes are **integer seconds since J2000** (2000-01-01 12:00:00 in the file's
//! own time scale), exactly as gnssanalysis builds them in `datetime2j2000`
//! (`gn_datetime.py:286-288`): epochs quantized to whole seconds, differenced
//! against the J2000 origin, kept as `i64`, then promoted to `f64` on entry to
//! the spline. The parser stores that seconds axis from the epoch record's civil
//! fields with integer whole-second arithmetic, so node bucketing does not
//! depend on a split-Julian floating round trip. If a caller mutates the public
//! [`Sp3::epochs`] vector, interpolation falls back to the public epoch when it
//! no longer matches the parsed axis within the shared whole-second tolerance.
//!
//! J2000 = JD 2451545.0. Query seconds from [`Sp3::position`] are computed from
//! the supplied [`Instant`] in a cancellation-safe way and are never quantized.
//!
//! # Units
//!
//! The spline is fit in the SP3-native units the reference carries -
//! **kilometers** for position, **microseconds** for clock - and the evaluated
//! result is converted to the public API boundary (**meters**, **seconds**) by a
//! **single final multiply** (`* 1000.0`, `* 1e-6`). The conversion happens
//! AFTER evaluation, never before the fit; this operation order is pinned.
//!
//! # Clock interpolation near gaps / discontinuities
//!
//! gnssanalysis defines none, so the policy is authored in the canonical recipe
//! and matched here:
//!
//! - Clock uses the **same** `CubicSpline` construction over the nodes that have
//!   a clock estimate (the bad-clock sentinel yields no clock node).
//! - Position and clock node sets are independent.
//! - Position is never split (orbits are continuous through clock resets).
//! - Clock interpolation does **not** cross a clock-event (`E`) epoch: the arc
//!   is split at each `E`-flagged epoch and the clock spline is fit on the
//!   contiguous sub-arc containing the query epoch.

use crate::astro::frames::iers2010::date::Offset;
use crate::astro::time::model::{Instant, InstantRepr, JulianDateSplit};

use crate::astro::time::civil::j2000_seconds_from_split;
use crate::astro::time::{ExactEpoch, ExactEpochQuery};
use crate::constants::{J2000_JD, KM_TO_M, OMEGA_E_DOT_RAD_S, SECONDS_PER_DAY, US_TO_S};
use crate::frame::ItrfPositionM;
use crate::id::GnssSatelliteId;
use crate::sp3::{record_epoch_tt, Sp3, Sp3AccuracyValue, Sp3State};
use crate::tolerances::WHOLE_SECOND_EPS_S;
use crate::validate;
use crate::{Error, Result};

/// A position query instant held as whole seconds plus a fraction of a second, as RTKLIB's
/// `gtime_t` holds it, so a node offset `node - query` is formed exactly as RTKLIB
/// `pephpos` forms `timediff(node, time)`.
///
/// For a query made from one J2000 double the offsets equal `node - query` bit for bit,
/// since a whole-second node minus that double is exact. [`Self::ephpos_step`] moves the
/// instant 1 ms later as RTKLIB `timeadd` does, adding the step to the fraction and
/// carrying the whole second, which one J2000 double near 8e8 s could only hold to 2^-23 s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PreciseQuery {
    whole_s: f64,
    fraction_s: f64,
}

impl PreciseQuery {
    /// The instant `t_j2000_s`.
    pub(crate) fn at(t_j2000_s: f64) -> Self {
        let whole_s = t_j2000_s.floor();
        Self {
            whole_s,
            fraction_s: t_j2000_s - whole_s,
        }
    }

    /// The instant 1 ms ([`crate::rinex_nav::EPHPOS_STEP_S`]) later, as RTKLIB `peph2pos`
    /// forms `timeadd(time, 1E-3)`.
    pub(crate) fn ephpos_step(self) -> Self {
        let fraction_s = self.fraction_s + crate::rinex_nav::EPHPOS_STEP_S;
        let carry_s = fraction_s.floor();
        Self {
            whole_s: self.whole_s + carry_s,
            fraction_s: fraction_s - carry_s,
        }
    }

    /// The instant as one J2000 double, for node selection and coverage checks.
    pub(crate) fn j2000_s(self) -> f64 {
        self.whole_s + self.fraction_s
    }

    /// `node - query`, whole seconds first, as RTKLIB `timediff` forms it.
    pub(crate) fn offset_from(self, node_s: f64) -> f64 {
        (node_s - self.whole_s) - self.fraction_s
    }
}

/// Per-satellite precise node series in native fit units.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PreciseSatSeries {
    /// Whole-second J2000 node axis.
    pub(super) x: Vec<f64>,
    /// X position nodes in SP3-native kilometers.
    pub(super) kx: Vec<f64>,
    /// Y position nodes in SP3-native kilometers.
    pub(super) ky: Vec<f64>,
    /// Z position nodes in SP3-native kilometers.
    pub(super) kz: Vec<f64>,
    /// Per-axis orbit variance outcomes aligned with position nodes.
    pub(super) position_variance_m2: Vec<[Sp3AccuracyValue; 3]>,
    /// Clock nodes as `(x_seconds, clock_us, clock_event)`.
    pub(super) clk: Vec<(f64, f64, bool)>,
    /// Clock variance outcomes aligned with clock nodes.
    pub(super) clock_variance_m2: Vec<Sp3AccuracyValue>,
}

impl PreciseSatSeries {
    pub(super) fn new() -> Self {
        Self {
            x: Vec::new(),
            kx: Vec::new(),
            ky: Vec::new(),
            kz: Vec::new(),
            position_variance_m2: Vec::new(),
            clk: Vec::new(),
            clock_variance_m2: Vec::new(),
        }
    }
}

/// One clock sub-arc with precomputed not-a-knot cubic coefficients.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ClockSplineArc {
    /// Clock node axis for this sub-arc.
    pub(super) x: Vec<f64>,
    /// Cubic coefficient for `(query - x[i])^3`, in native microseconds.
    pub(super) c0: Vec<f64>,
    /// Cubic coefficient for `(query - x[i])^2`, in native microseconds.
    pub(super) c1: Vec<f64>,
    /// Cubic coefficient for `(query - x[i])`, in native microseconds.
    pub(super) c2: Vec<f64>,
    /// Constant coefficient, in native microseconds.
    pub(super) c3: Vec<f64>,
}

impl ClockSplineArc {
    pub(super) fn from_nodes(nodes: &[(f64, f64, bool)]) -> Self {
        let x: Vec<_> = nodes.iter().map(|node| node.0).collect();
        if nodes.len() < 2 {
            return Self {
                x,
                c0: Vec::new(),
                c1: Vec::new(),
                c2: Vec::new(),
                c3: Vec::new(),
            };
        }

        let y: Vec<_> = nodes.iter().map(|node| node.1).collect();
        let dydx = solve_not_a_knot_slopes(&x, &y);
        let (c0, c1, c2, c3) = hermite_segment_coeffs(&x, &y, &dydx);
        Self { x, c0, c1, c2, c3 }
    }
}

impl Sp3 {
    /// The product's parsed epochs as seconds since J2000, in the file's own time
    /// scale, ascending.
    ///
    /// This is the exact query axis [`Sp3::position_at_j2000_seconds`] uses for
    /// parsed record nodes, so a caller can read the grid here, form query times
    /// on it, and feed them straight back without a Julian-date round trip. An
    /// unmodified parsed product returns one value per epoch.
    pub fn epochs_j2000_seconds(&self) -> Vec<f64> {
        self.epochs
            .iter()
            .enumerate()
            .filter_map(|(idx, epoch)| sp3_epoch_j2000_seconds(self, idx, epoch))
            .collect()
    }

    /// Interpolate the state of `sat` at an arbitrary `epoch`.
    ///
    /// Reproduces the pinned `scipy.interpolate.CubicSpline` recipe (see module
    /// docs) bit-for-bit: a per-axis not-a-knot cubic spline over the
    /// J2000-integer-second node axis, evaluated at `epoch`, with the unit
    /// conversion as a single final multiply.
    ///
    /// - `position` is always returned (interpolated from all position nodes of
    ///   `sat`), in meters, ITRF/IGS ECEF.
    /// - `clock_s` is `Some` when `sat` has at least two clock nodes in the
    ///   clock sub-arc containing `epoch` (after clock-event splitting); `None`
    ///   otherwise.
    /// - `velocity` / `clock_rate_s_s` are `None` (this API interpolates the
    ///   position/clock product; velocity products are a separate concern).
    /// - `flags` are defaulted (an interpolated state is synthetic, not a record).
    ///
    /// Errors:
    /// - [`Error::UnknownSatellite`] if `sat` has no position nodes.
    /// - [`Error::EpochOutOfRange`] if the epoch lies more than one nominal
    ///   spacing outside the position nodes or inside a coverage gap, or is not
    ///   representable.
    /// - [`Error::InsufficientPreciseNodes`] if the contiguous run serving the
    ///   epoch holds fewer than the eleven nodes the interpolator takes.
    /// - [`Error::InvalidInput`] if `epoch` is tagged with a different time
    ///   scale than the SP3 product.
    pub fn position(&self, sat: GnssSatelliteId, epoch: Instant) -> Result<Sp3State> {
        if epoch.scale != self.header.time_scale {
            return Err(Error::InvalidInput(format!(
                "SP3 query time scale {} does not match product time scale {}",
                epoch.scale.abbrev(),
                self.header.time_scale.abbrev()
            )));
        }
        let query = instant_to_j2000_seconds(&epoch).ok_or(Error::EpochOutOfRange)?;
        self.position_at_j2000_seconds(sat, query)
    }

    /// Interpolate the state of `sat` at an arbitrary J2000-second epoch
    /// supplied directly as an `f64`.
    ///
    /// Identical to [`Sp3::position`] except the query is the seconds-since-J2000
    /// value as already computed by the caller, rather than derived from an
    /// [`Instant`]. The transmit-time iteration of the SPP residual carries the
    /// epoch as a J2000-second `f64` (`t_tx = t_rx - rho/c`) and must feed that
    /// exact value to the spline, with no Julian-date round-trip in the loop, so
    /// the interpolated position/clock match the reference recipe bit-for-bit.
    /// The real-product decimation hold-out oracle pins the parsed-text versus
    /// sample-backed 3D difference at no more than `4.020965667248365e-8` m
    /// over interior held-out 5-minute records bracketed by 15-minute nodes.
    ///
    /// Errors:
    /// - [`Error::InvalidInput`] if `query` is NaN or infinite.
    pub fn position_at_j2000_seconds(&self, sat: GnssSatelliteId, query: f64) -> Result<Sp3State> {
        let series = gather_sp3_precise_series(self, sat);
        interpolate_precise_state(
            sat,
            &series.x,
            &series.kx,
            &series.ky,
            &series.kz,
            &series.clk,
            query,
            self.interpolation.gap_threshold_factor(),
        )
    }

    pub(crate) fn position_at_continuous_offset(
        &self,
        sat: GnssSatelliteId,
        query: Offset,
    ) -> Result<Sp3State> {
        let series = gather_sp3_precise_series_on_axis(self, sat, |idx, epoch| {
            let seconds = sp3_epoch_j2000_seconds(self, idx, epoch)?;
            let offset = record_epoch_tt(*epoch, self.header.time_system, seconds)
                .or_else(|| Offset::tt_from_instant(*epoch, seconds))?;
            Some(offset.minus(query).as_seconds())
        });
        interpolate_precise_state(
            sat,
            &series.x,
            &series.kx,
            &series.ky,
            &series.kz,
            &series.clk,
            0.0,
            self.interpolation.gap_threshold_factor(),
        )
    }

    pub(crate) fn clock_at_continuous_offset(
        &self,
        sat: GnssSatelliteId,
        query: Offset,
        epochs: &[Offset],
    ) -> Option<f64> {
        let origin = *epochs.first()?;
        let nodes: Vec<_> = self
            .interp_raw
            .iter()
            .zip(epochs)
            .filter_map(|(raw, &epoch)| {
                let raw = raw.get(&sat)?;
                Some((
                    epoch.minus(origin).as_seconds(),
                    raw.clock_us?,
                    raw.clock_event,
                ))
            })
            .collect();
        interpolate_clock(&nodes, query.minus(origin).as_seconds())
    }

    /// Interpolate `sat` at an exact query in the product header's time system.
    /// Unlike the scalar entry point, all node and coverage decisions retain
    /// the query's exact epoch until each local interpolation offset is formed.
    pub fn position_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<Sp3State> {
        let series = gather_sp3_precise_series(self, sat);
        interpolate_precise_state_at_epoch_query(
            sat,
            &series.x,
            &series.kx,
            &series.ky,
            &series.kz,
            &series.clk,
            query,
            self.interpolation.gap_threshold_factor(),
        )
    }

    pub(crate) fn accuracy_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> f64 {
        let series = gather_sp3_precise_series(self, sat);
        precise_accuracy_variance_m2(
            &series.x,
            &series.position_variance_m2,
            &series.clk,
            &series.clock_variance_m2,
            query,
            self.interpolation.gap_threshold_factor(),
        )
    }
}

impl Sp3 {
    /// Position of `sat` 1 ms after `t_j2000_s`, the second position RTKLIB `peph2pos`
    /// interpolates to form the satellite velocity; see [`PreciseQuery::ephpos_step`].
    pub(crate) fn position_after_ephpos_step(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<[f64; 3]> {
        let series = gather_sp3_precise_series(self, sat);
        interpolate_precise_position(
            sat,
            &series.x,
            &series.kx,
            &series.ky,
            &series.kz,
            PreciseQuery::at(t_j2000_s).ephpos_step(),
            self.interpolation.gap_threshold_factor(),
        )
        .map(|(x, y, z)| [x, y, z])
    }

    pub(crate) fn position_after_ephpos_step_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<[f64; 3]> {
        let stepped = query
            .clone()
            .checked_add_binary_seconds(crate::rinex_nav::EPHPOS_STEP_S)
            .ok_or(Error::EpochOutOfRange)?;
        let series = gather_sp3_precise_series(self, sat);
        interpolate_precise_position_at_epoch_query(
            sat,
            &series.x,
            &series.kx,
            &series.ky,
            &series.kz,
            &stepped,
            self.interpolation.gap_threshold_factor(),
        )
        .map(|(x_m, y_m, z_m)| [x_m, y_m, z_m])
    }
}

/// The relativistic clock term RTKLIB `peph2pos` applies to a precise product's clock,
/// `-2 r·v / c / c`, with no satellite antenna offset (`peph2pos` with `opt = 0`, or with
/// no ANTEX loaded, where the offset is zero), `r` the interpolated position and `v` the
/// difference of the positions at the epoch and 1 ms later over 1 ms (`preceph.c`:
/// "relativistic effect correction", `dts[0]=dtss[0]-2.0*dot3(rs,rs+3)/CLIGHT/CLIGHT`). SP3 and RINEX CLK
/// clocks leave the periodic relativistic term to the user. Adding the returned term to
/// the product clock gives `peph2pos`'s clock bit for bit.
///
/// `None` when the position 1 ms later cannot be interpolated (the epoch is within 1 ms
/// of the end of coverage), where `peph2pos` returns no state.
pub(crate) fn peph2pos_relativity_s(
    position_m: [f64; 3],
    position_after_step_m: impl FnOnce() -> Result<[f64; 3]>,
) -> Option<f64> {
    let end = position_after_step_m().ok()?;
    let step = crate::rinex_nav::EPHPOS_STEP_S;
    let velocity = [
        (end[0] - position_m[0]) / step,
        (end[1] - position_m[1]) / step,
        (end[2] - position_m[2]) / step,
    ];
    let r_dot_v =
        position_m[0] * velocity[0] + position_m[1] * velocity[1] + position_m[2] * velocity[2];
    Some(-(2.0 * r_dot_v / crate::constants::C_M_S / crate::constants::C_M_S))
}

/// The relativistic term a positioning model applies to a precise source's clock at one
/// epoch, from the source's state there and its position 1 ms later: `Term` with the
/// `peph2pos` term, or `Unavailable` where either is missing (no state, no product clock,
/// or no position 1 ms later), where `peph2pos` returns no state.
pub(crate) fn peph2pos_clock_relativity(
    state: Result<Sp3State>,
    position_after_step_m: impl FnOnce() -> Result<[f64; 3]>,
) -> crate::spp::ClockRelativity {
    let Ok(state) = state else {
        return crate::spp::ClockRelativity::Unavailable;
    };
    if state.clock_s.is_none() {
        return crate::spp::ClockRelativity::Unavailable;
    }
    peph2pos_state_clock_relativity(state.position.as_array(), position_after_step_m)
}

/// [`peph2pos_clock_relativity`] for a state the source has already interpolated, with a
/// product clock: `position_m` is its position. Only the position 1 ms later is
/// interpolated; the term is the one `peph2pos_clock_relativity` returns for that state,
/// bit for bit.
pub(crate) fn peph2pos_state_clock_relativity(
    position_m: [f64; 3],
    position_after_step_m: impl FnOnce() -> Result<[f64; 3]>,
) -> crate::spp::ClockRelativity {
    peph2pos_relativity_s(position_m, position_after_step_m).map_or(
        crate::spp::ClockRelativity::Unavailable,
        crate::spp::ClockRelativity::Term,
    )
}

/// Gather one satellite's SP3-native node series in ascending epoch order.
pub(super) fn gather_sp3_precise_series(source: &Sp3, sat: GnssSatelliteId) -> PreciseSatSeries {
    gather_sp3_precise_series_on_axis(source, sat, |idx, epoch| {
        sp3_epoch_j2000_seconds(source, idx, epoch).map(precise_node_j2000_seconds)
    })
}

fn gather_sp3_precise_series_on_axis(
    source: &Sp3,
    sat: GnssSatelliteId,
    node_seconds: impl Fn(usize, &Instant) -> Option<f64>,
) -> PreciseSatSeries {
    let mut series = PreciseSatSeries::new();

    for (idx, ep) in source.epochs.iter().enumerate() {
        let Some(xi) = node_seconds(idx, ep) else {
            continue;
        };
        // Use the parser's native km/us node values. Reconstructing km from the
        // public meters can drift by 1 ULP; unit conversion stays after eval.
        let Some(raw) = source.interp_raw[idx].get(&sat) else {
            continue;
        };
        series.x.push(xi);
        series.kx.push(raw.km[0]);
        series.ky.push(raw.km[1]);
        series.kz.push(raw.km[2]);
        let accuracy = source
            .record_accuracy(sat, idx)
            .ok()
            .and_then(|record| record.p);
        series.position_variance_m2.push(
            accuracy.map_or([Sp3AccuracyValue::Unknown; 3], |record| {
                record.position_variance_m2()
            }),
        );

        if let Some(clk_us) = raw.clock_us {
            series.clk.push((xi, clk_us, raw.clock_event));
            series
                .clock_variance_m2
                .push(accuracy.map_or(Sp3AccuracyValue::Unknown, |record| {
                    record.clock_variance_m2()
                }));
        }
    }

    series
}

pub(super) fn sp3_epoch_j2000_seconds(source: &Sp3, idx: usize, epoch: &Instant) -> Option<f64> {
    let public_seconds = instant_to_j2000_seconds(epoch)?;
    let parsed_seconds = *source.epoch_j2000_s.get(idx)?;
    // A `23:59:60.xx` label is held on the next day's boundary less the time
    // remaining to it, one second before the J2000 seconds its line states
    // (`j2000_seconds` counts the label as the next day's `00:00:00.xx`).
    let leap_label = epoch.julian_date().is_some_and(|split| {
        (split.jd_whole + 0.5).fract() == 0.0
            && (-1.0 / SECONDS_PER_DAY..0.0).contains(&split.fraction)
    }) && (public_seconds + 1.0 - parsed_seconds).abs() <= WHOLE_SECOND_EPS_S;
    if leap_label || (public_seconds - parsed_seconds).abs() <= WHOLE_SECOND_EPS_S {
        Some(parsed_seconds)
    } else {
        Some(public_seconds)
    }
}

/// Convert already-reduced J2000 seconds onto the SP3 interpolation node axis.
///
/// This keeps the gnssanalysis truncation policy for genuinely fractional node
/// epochs. Callers that still have a split-Julian instant should use
/// [`precise_node_j2000_seconds_from_instant`] so whole-second record nodes can
/// be reconstructed before reducing the epoch to one large `f64`.
pub(super) fn precise_node_j2000_seconds(seconds: f64) -> f64 {
    seconds.floor()
}

/// Convert a split-aware instant onto the SP3 interpolation node axis.
///
/// SP3 record epochs are whole-second in normal products. A split-Julian sample
/// can reduce to the adjacent `f64` below an integer J2000 second when the day
/// term is large. Recover the whole-second candidate from the day term and
/// within-day second first, then accept it only when the residual is within two
/// ULPs at the candidate epoch. Genuinely fractional epochs still use the
/// truncating policy.
pub(super) fn precise_node_j2000_seconds_from_instant(instant: &Instant) -> Option<f64> {
    match instant.repr {
        InstantRepr::JulianDate(split) => Some(precise_node_j2000_seconds_from_split(split)),
        InstantRepr::Nanos(ns) => Some(precise_node_j2000_seconds_from_nanos(ns)),
    }
}

/// The node second of an integer-nanosecond instant, by the rule
/// [`precise_node_j2000_seconds_from_split`] applies to a split Julian date:
/// the nearest whole second when the instant lies within two units in the
/// last place of that second's `f64`, otherwise the whole second at or before
/// it. One instant held either way therefore lands on one node. Both steps are
/// taken on the exact count in `i128`.
fn precise_node_j2000_seconds_from_nanos(ns: i128) -> f64 {
    const NANOS_PER_SECOND: i128 = 1_000_000_000;
    let floor = ns.div_euclid(NANOS_PER_SECOND);
    let nearest = if ns.rem_euclid(NANOS_PER_SECOND) * 2 >= NANOS_PER_SECOND {
        floor + 1
    } else {
        floor
    };
    let candidate = nearest as f64;
    let residual_s = (ns - nearest * NANOS_PER_SECOND) as f64 / 1.0e9;
    if candidate.is_finite() && residual_s.abs() <= 2.0 * epoch_ulp(candidate) {
        candidate
    } else {
        floor as f64
    }
}

fn precise_node_j2000_seconds_from_split(split: JulianDateSplit) -> f64 {
    let seconds = j2000_seconds_from_split(split.jd_whole, split.fraction);
    let day_seconds = (split.jd_whole - J2000_JD) * SECONDS_PER_DAY;
    let within_day_seconds = split.fraction * SECONDS_PER_DAY;
    let nearest_within_day = within_day_seconds.round();
    let candidate = day_seconds + nearest_within_day;
    if candidate.is_finite()
        && (within_day_seconds - nearest_within_day).abs() <= 2.0 * epoch_ulp(candidate)
    {
        candidate
    } else {
        precise_node_j2000_seconds(seconds)
    }
}

fn epoch_ulp(value: f64) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    (next_up(value) - value)
        .abs()
        .max((value - next_down(value)).abs())
}

fn next_up(value: f64) -> f64 {
    if value.is_nan() || value == f64::INFINITY {
        return value;
    }
    if value == -0.0 {
        return f64::from_bits(1);
    }
    let bits = value.to_bits();
    if value.is_sign_negative() {
        f64::from_bits(bits - 1)
    } else {
        f64::from_bits(bits + 1)
    }
}

fn next_down(value: f64) -> f64 {
    if value.is_nan() || value == f64::NEG_INFINITY {
        return value;
    }
    if value == 0.0 {
        return -f64::from_bits(1);
    }
    let bits = value.to_bits();
    if value.is_sign_negative() {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}

/// Interpolate a satellite state from already-gathered native-unit nodes.
///
/// This is the shared interpolation substrate. Both the SP3-parsed source
/// ([`Sp3::position_at_j2000_seconds`]) and the sample-backed source
/// ([`crate::sp3::PreciseEphemerisSamples`]) gather the same node vectors
/// (ascending whole-second J2000 seconds `x`; native km `kx/ky/kz`; native
/// `(x, clock_us, clock_event)` clock nodes) and drive this one function, so a
/// source built from samples produces byte-identical states to the SP3 source
/// those samples serialize to.
///
/// Inputs are the file-native units the reference recipes consume (km for
/// position, microseconds for clock); the single final unit multiply to meters /
/// seconds happens inside the position/clock evaluators, exactly as the SP3 path
/// requires for 0-ULP parity.
// invariant: the interpolation path validates finite, in-range coordinates.
#[allow(clippy::expect_used)]
// Four parallel node slices, the clock series, the query and the policy: the
// slices are the SP3 gather's native shape and are not repacked on the hot path.
#[allow(clippy::too_many_arguments)]
pub(super) fn interpolate_precise_state(
    sat: GnssSatelliteId,
    pos_x: &[f64],
    pos_kx: &[f64],
    pos_ky: &[f64],
    pos_kz: &[f64],
    clk_nodes: &[(f64, f64, bool)],
    query: f64,
    gap_threshold_factor: f64,
) -> Result<Sp3State> {
    let (x_m, y_m, z_m) = interpolate_precise_position(
        sat,
        pos_x,
        pos_kx,
        pos_ky,
        pos_kz,
        PreciseQuery::at(query),
        gap_threshold_factor,
    )?;
    let clock_s = interpolate_clock(clk_nodes, query);

    Ok(Sp3State {
        position: ItrfPositionM::new(x_m, y_m, z_m).expect("valid ITRF position"),
        clock_s,
        velocity: None,
        clock_rate_s_s: None,
        flags: crate::sp3::Sp3Flags::default(),
    })
}

// invariant: the interpolation path validates finite, in-range coordinates.
#[allow(clippy::expect_used)]
// Four parallel node slices, the clock series, the query and the policy: the
// slices are the SP3 gather's native shape and are not repacked on the hot path.
#[allow(clippy::too_many_arguments)]
pub(super) fn interpolate_precise_state_with_clock_arcs(
    sat: GnssSatelliteId,
    pos_x: &[f64],
    pos_kx: &[f64],
    pos_ky: &[f64],
    pos_kz: &[f64],
    clock_arcs: &[ClockSplineArc],
    query: f64,
    gap_threshold_factor: f64,
) -> Result<Sp3State> {
    let (x_m, y_m, z_m) = interpolate_precise_position(
        sat,
        pos_x,
        pos_kx,
        pos_ky,
        pos_kz,
        PreciseQuery::at(query),
        gap_threshold_factor,
    )?;
    let clock_s = interpolate_fitted_clock(clock_arcs, query);

    Ok(Sp3State {
        position: ItrfPositionM::new(x_m, y_m, z_m).expect("valid ITRF position"),
        clock_s,
        velocity: None,
        clock_rate_s_s: None,
        flags: crate::sp3::Sp3Flags::default(),
    })
}

#[allow(clippy::expect_used)]
#[allow(clippy::too_many_arguments)]
pub(super) fn interpolate_precise_state_at_epoch_query(
    sat: GnssSatelliteId,
    pos_x: &[f64],
    pos_kx: &[f64],
    pos_ky: &[f64],
    pos_kz: &[f64],
    clk_nodes: &[(f64, f64, bool)],
    query: &ExactEpochQuery,
    gap_threshold_factor: f64,
) -> Result<Sp3State> {
    let (x_m, y_m, z_m) = interpolate_precise_position_at_epoch_query(
        sat,
        pos_x,
        pos_kx,
        pos_ky,
        pos_kz,
        query,
        gap_threshold_factor,
    )?;
    let clock_arcs = fit_clock_spline_arcs(clk_nodes);
    let clock_s = interpolate_fitted_clock_at_epoch_query(&clock_arcs, query);
    Ok(Sp3State {
        position: ItrfPositionM::new(x_m, y_m, z_m).expect("valid ITRF position"),
        clock_s,
        velocity: None,
        clock_rate_s_s: None,
        flags: crate::sp3::Sp3Flags::default(),
    })
}

#[allow(clippy::expect_used)]
#[allow(clippy::too_many_arguments)]
pub(super) fn interpolate_precise_state_with_clock_arcs_at_epoch_query(
    sat: GnssSatelliteId,
    pos_x: &[f64],
    pos_kx: &[f64],
    pos_ky: &[f64],
    pos_kz: &[f64],
    clock_arcs: &[ClockSplineArc],
    query: &ExactEpochQuery,
    gap_threshold_factor: f64,
) -> Result<Sp3State> {
    let (x_m, y_m, z_m) = interpolate_precise_position_at_epoch_query(
        sat,
        pos_x,
        pos_kx,
        pos_ky,
        pos_kz,
        query,
        gap_threshold_factor,
    )?;
    let clock_s = interpolate_fitted_clock_at_epoch_query(clock_arcs, query);
    Ok(Sp3State {
        position: ItrfPositionM::new(x_m, y_m, z_m).expect("valid ITRF position"),
        clock_s,
        velocity: None,
        clock_rate_s_s: None,
        flags: crate::sp3::Sp3Flags::default(),
    })
}

pub(super) fn interpolate_precise_position(
    sat: GnssSatelliteId,
    pos_x: &[f64],
    pos_kx: &[f64],
    pos_ky: &[f64],
    pos_kz: &[f64],
    precise_query: PreciseQuery,
    gap_threshold_factor: f64,
) -> Result<(f64, f64, f64)> {
    let query =
        validate::finite(precise_query.j2000_s(), "query_j2000_s").map_err(map_query_input)?;

    if pos_x.is_empty() {
        return Err(Error::UnknownSatellite(sat));
    }
    validate_strictly_increasing_nodes(pos_x)?;
    select_position_nodes(pos_x.len(), query, gap_threshold_factor, |i| pos_x[i])
        .map_err(|refusal| refusal.into_error(sat))?;

    let (x_m, y_m, z_m) = interpolate_position_neville(
        pos_x,
        pos_kx,
        pos_ky,
        pos_kz,
        precise_query,
        gap_threshold_factor,
    );
    if !(x_m.is_finite() && y_m.is_finite() && z_m.is_finite()) {
        // Neville divides by node-minus-node offsets measured from the query;
        // nodes admitted far from the query can coincide at its precision.
        return Err(Error::InvalidInput(format!(
            "{sat}: non-finite interpolated position at query {query}: the selected nodes \
             are not distinct at its precision, or the coordinates overflow"
        )));
    }
    Ok((x_m, y_m, z_m))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn interpolate_precise_position_at_epoch_query(
    sat: GnssSatelliteId,
    pos_x: &[f64],
    pos_kx: &[f64],
    pos_ky: &[f64],
    pos_kz: &[f64],
    query: &ExactEpochQuery,
    gap_threshold_factor: f64,
) -> Result<(f64, f64, f64)> {
    let rounded_query = query.j2000_seconds();
    if pos_x.is_empty() {
        return Err(Error::UnknownSatellite(sat));
    }
    validate_strictly_increasing_nodes(pos_x)?;
    select_position_nodes_at_epoch_query(pos_x.len(), query, gap_threshold_factor, |index| {
        pos_x[index]
    })
    .map_err(|refusal| refusal.into_error(sat))?;

    let (x_m, y_m, z_m) = interpolate_position_neville_at_epoch_query(
        pos_x,
        pos_kx,
        pos_ky,
        pos_kz,
        query,
        gap_threshold_factor,
    )?;
    if !(x_m.is_finite() && y_m.is_finite() && z_m.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{sat}: non-finite interpolated position at query {rounded_query}: the selected nodes \
             are not distinct at its precision, or the coordinates overflow"
        )));
    }
    Ok((x_m, y_m, z_m))
}

/// Why the position interpolator serves no value at a query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NodeRefusal {
    /// The query lies more than one nominal spacing outside the node span, or
    /// more than one nominal spacing inside a coverage gap.
    OutOfRange,
    /// The contiguous run serving the query holds fewer than
    /// [`NEVILLE_POINTS`] nodes.
    Insufficient {
        /// Nodes the serving run holds.
        nodes: usize,
    },
}

impl NodeRefusal {
    pub(super) fn into_error(self, sat: GnssSatelliteId) -> Error {
        match self {
            Self::OutOfRange => Error::EpochOutOfRange,
            Self::Insufficient { nodes } => Error::InsufficientPreciseNodes {
                sat,
                nodes,
                required: NEVILLE_POINTS,
            },
        }
    }
}

/// The nodes the position interpolator uses at `query`, or why it serves no
/// value there.
///
/// This is the one serving rule. The in-memory interpolator, the mapped store,
/// the continuity hold-out check and window-scoped node queries all call it.
/// `node(i)` is the `i`-th of `n` strictly increasing node epochs.
///
/// A query is refused more than one nominal spacing outside the node span, and
/// more than one nominal spacing inside a coverage gap (a consecutive spacing
/// wider than `gap_threshold_factor` times nominal); a single node has no
/// spacing and serves nothing. A query that passes is still refused when the
/// run serving it holds fewer than [`NEVILLE_POINTS`] nodes, as RTKLIB
/// `preceph.c` pephpos refuses a product with fewer than `NMAX + 1` epochs and
/// a window that reaches an outage: a shorter window is a lower-degree
/// polynomial, and a one-node window is that node's value, stale by up to a
/// spacing. Otherwise the nodes are [`neville_window`]'s.
pub(super) fn select_position_nodes(
    n: usize,
    query: f64,
    gap_threshold_factor: f64,
    node: impl Fn(usize) -> f64,
) -> core::result::Result<core::ops::Range<usize>, NodeRefusal> {
    let nominal = (1..n)
        .map(|i| node(i) - node(i - 1))
        .filter(|&d| d > 0.0)
        .fold(f64::INFINITY, f64::min);
    if !nominal.is_finite() {
        return Err(NodeRefusal::OutOfRange);
    }
    if query < node(0) - nominal || query > node(n - 1) + nominal {
        return Err(NodeRefusal::OutOfRange);
    }

    let gap_thresh = gap_threshold_factor * nominal;
    let mut bi = 0usize;
    while bi + 1 < n && node(bi + 1) <= query {
        bi += 1;
    }
    if bi + 1 < n {
        let (lo, hi) = (node(bi), node(bi + 1));
        if hi - lo > gap_thresh && query > lo + nominal && query < hi - nominal {
            return Err(NodeRefusal::OutOfRange);
        }
    }

    let window = neville_window(n, nominal, gap_threshold_factor, query, &node);
    if window.len() < NEVILLE_POINTS {
        return Err(NodeRefusal::Insufficient {
            nodes: window.len(),
        });
    }
    Ok(window)
}

pub(super) fn query_minus_node_cmp(
    query: &ExactEpochQuery,
    node_s: f64,
    offset_s: f64,
) -> Option<core::cmp::Ordering> {
    query.compare_interval_binary_j2000_seconds(node_s, offset_s)
}

pub(crate) fn accuracy_node_indices(
    position_nodes: &[f64],
    clock_nodes: &[(f64, f64, bool)],
    query: &ExactEpochQuery,
) -> (Option<usize>, Option<usize>) {
    let position_index = if position_nodes.is_empty() {
        None
    } else {
        let mut lower = 0usize;
        let mut upper = position_nodes.len();
        while lower < upper {
            let middle = lower + (upper - lower) / 2;
            let Some(ordering) = query_minus_node_cmp(query, position_nodes[middle], 0.0) else {
                return (None, None);
            };
            if ordering != core::cmp::Ordering::Greater {
                upper = middle;
            } else {
                lower = middle + 1;
            }
        }
        Some(lower.min(position_nodes.len() - 1).saturating_sub(1))
    };
    let clock_index = if clock_nodes.is_empty() {
        None
    } else {
        let mut lower = 0usize;
        let mut upper = clock_nodes.len();
        while lower < upper {
            let middle = lower + (upper - lower) / 2;
            let Some(ordering) = query_minus_node_cmp(query, clock_nodes[middle].0, 0.0) else {
                return (None, None);
            };
            if ordering != core::cmp::Ordering::Greater {
                upper = middle;
            } else {
                lower = middle + 1;
            }
        }
        let later = lower.min(clock_nodes.len() - 1);
        let earlier = later.saturating_sub(1);
        let selected = if earlier == later {
            later
        } else {
            let earlier_epoch = ExactEpoch::from_binary_j2000_seconds(clock_nodes[earlier].0);
            let later_epoch = ExactEpoch::from_binary_j2000_seconds(clock_nodes[later].0);
            match (earlier_epoch, later_epoch) {
                (Some(earlier_epoch), Some(later_epoch)) => {
                    if query.compare_distance_to(&earlier_epoch, &later_epoch)
                        == core::cmp::Ordering::Less
                    {
                        earlier
                    } else {
                        later
                    }
                }
                _ => later,
            }
        };
        Some(selected)
    };
    (position_index, clock_index)
}

/// Evaluate retained SP3 orbit and clock variance at the same record indices
/// used by RTKLIB's precise-ephemeris error model. Orbit variance combines the
/// selected node's three axis variances; endpoint extrapolation adds
/// `5e-7 m/s² * dt² / 2` to orbit sigma. Clock accuracy is retained in metres,
/// and its node age uses RTKLIB's `1e-3 m/s` growth term.
pub(crate) fn precise_accuracy_variance_m2(
    position_nodes: &[f64],
    position_variances_m2: &[[Sp3AccuracyValue; 3]],
    clock_nodes: &[(f64, f64, bool)],
    clock_variances_m2: &[Sp3AccuracyValue],
    query: &ExactEpochQuery,
    gap_threshold_factor: f64,
) -> f64 {
    let (position_index, clock_index) = accuracy_node_indices(position_nodes, clock_nodes, query);
    let mut orbit_variance_m2 = 0.0;
    let mut orbit_variance_known = false;
    if let Some(index) = position_index {
        if let Some(variances) = position_variances_m2.get(index) {
            for variance in variances {
                match variance {
                    Sp3AccuracyValue::Known(value) if value.is_finite() && *value >= 0.0 => {
                        orbit_variance_m2 += *value;
                        orbit_variance_known = true;
                    }
                    Sp3AccuracyValue::TooLarge
                    | Sp3AccuracyValue::Overflow
                    | Sp3AccuracyValue::InvalidBase => return f64::INFINITY,
                    Sp3AccuracyValue::Known(_) => return f64::INFINITY,
                    Sp3AccuracyValue::Unknown => {}
                }
            }
        }
    }

    if orbit_variance_known {
        let mut extrapolation_s = 0.0_f64;
        if let Ok(window) = select_position_nodes_at_epoch_query(
            position_nodes.len(),
            query,
            gap_threshold_factor,
            |index| position_nodes[index],
        ) {
            if let Some(first) = position_nodes.get(window.start) {
                if query_minus_node_cmp(query, *first, 0.0) == Some(core::cmp::Ordering::Less) {
                    if let Some(node_epoch) = ExactEpoch::from_binary_j2000_seconds(*first) {
                        extrapolation_s =
                            extrapolation_s.max(query.seconds_since_query(&node_epoch).abs());
                    }
                }
            }
            if let Some(last) = position_nodes.get(window.end.saturating_sub(1)) {
                if query_minus_node_cmp(query, *last, 0.0) == Some(core::cmp::Ordering::Greater) {
                    if let Some(node_epoch) = ExactEpoch::from_binary_j2000_seconds(*last) {
                        extrapolation_s =
                            extrapolation_s.max(query.seconds_since_query(&node_epoch).abs());
                    }
                }
            }
        }
        if extrapolation_s > 0.0 {
            let orbit_sigma_m =
                orbit_variance_m2.sqrt() + 5.0e-7 * extrapolation_s * extrapolation_s / 2.0;
            orbit_variance_m2 = orbit_sigma_m * orbit_sigma_m;
        }
    }

    let clock_variance_m2 = clock_index
        .and_then(|index| {
            clock_variances_m2
                .get(index)
                .copied()
                .map(|value| (index, value))
        })
        .map_or(0.0, |(index, value)| match value {
            Sp3AccuracyValue::Known(variance) if variance.is_finite() && variance >= 0.0 => {
                let node_epoch = ExactEpoch::from_binary_j2000_seconds(clock_nodes[index].0);
                let elapsed_s =
                    node_epoch.map_or(0.0, |node| query.seconds_since_query(&node).abs());
                if elapsed_s > 0.0 {
                    let sigma_m = variance.sqrt() + 1.0e-3 * elapsed_s;
                    sigma_m * sigma_m
                } else {
                    variance
                }
            }
            Sp3AccuracyValue::Unknown => 0.0,
            Sp3AccuracyValue::TooLarge
            | Sp3AccuracyValue::InvalidBase
            | Sp3AccuracyValue::Overflow
            | Sp3AccuracyValue::Known(_) => f64::INFINITY,
        });
    orbit_variance_m2 + clock_variance_m2
}

pub(super) fn select_position_nodes_at_epoch_query(
    node_count: usize,
    query: &ExactEpochQuery,
    gap_threshold_factor: f64,
    node_seconds: impl Fn(usize) -> f64,
) -> core::result::Result<core::ops::Range<usize>, NodeRefusal> {
    let nominal = (1..node_count)
        .map(|index| node_seconds(index) - node_seconds(index - 1))
        .filter(|spacing| *spacing > 0.0)
        .fold(f64::INFINITY, f64::min);
    if !nominal.is_finite() {
        return Err(NodeRefusal::OutOfRange);
    }
    let before_first = query_minus_node_cmp(query, node_seconds(0), -nominal);
    let after_last = query_minus_node_cmp(query, node_seconds(node_count - 1), nominal);
    if before_first.is_none()
        || after_last.is_none()
        || before_first == Some(core::cmp::Ordering::Less)
        || after_last == Some(core::cmp::Ordering::Greater)
    {
        return Err(NodeRefusal::OutOfRange);
    }

    let gap_threshold_s = gap_threshold_factor * nominal;
    let mut bracket_index = 0usize;
    while bracket_index + 1 < node_count
        && query_minus_node_cmp(query, node_seconds(bracket_index + 1), 0.0)
            .is_some_and(|ordering| ordering != core::cmp::Ordering::Less)
    {
        bracket_index += 1;
    }
    if bracket_index + 1 < node_count {
        let lower_node_s = node_seconds(bracket_index);
        let upper_node_s = node_seconds(bracket_index + 1);
        if upper_node_s - lower_node_s > gap_threshold_s
            && query_minus_node_cmp(query, lower_node_s, nominal)
                == Some(core::cmp::Ordering::Greater)
            && query_minus_node_cmp(query, upper_node_s, -nominal)
                == Some(core::cmp::Ordering::Less)
        {
            return Err(NodeRefusal::OutOfRange);
        }
    }

    let window = neville_window_at_epoch_query(
        node_count,
        nominal,
        gap_threshold_factor,
        query,
        &node_seconds,
    );
    if window.len() < NEVILLE_POINTS {
        return Err(NodeRefusal::Insufficient {
            nodes: window.len(),
        });
    }
    Ok(window)
}

fn map_query_input(error: validate::FieldError) -> Error {
    Error::InvalidInput(format!("{} {}", error.field(), error.reason()))
}

/// Farthest a selected node can sit from any query this series serves.
///
/// Derived from the same rules the position interpolator applies to `x`, so
/// the two cannot disagree: nodes split into contiguous runs at gaps wider than
/// `gap_threshold_factor` times the nominal spacing; a run of fewer than
/// `NEVILLE_POINTS` nodes serves no query; within a longer run the window holds
/// `NEVILLE_POINTS` consecutive nodes and slides inward at the run edges; and a
/// query is served up to one nominal spacing outside the
/// node span or across a gap, anchored to the nearer run. The farthest node is
/// therefore at most one window span plus one nominal spacing from the query.
///
/// The span is measured from the actual nodes, not from the nominal spacing
/// times the node count, because a run admits gaps up to 1.5 times nominal:
/// eleven nodes at 0, 600, 1500, 2400, ..., 8700 s have nominal spacing 600 s
/// and a window span of 8,700 s, not 6,000 s. Returns `None` for fewer than two
/// nodes, which the interpolator refuses to serve.
pub(super) fn selectable_reach_s(x: &[f64], gap_threshold_factor: f64) -> Option<f64> {
    let nominal = nominal_positive_spacing(x)?;
    let gap_thresh = gap_threshold_factor * nominal;
    let mut widest_span = 0.0_f64;
    let mut run_lo = 0usize;
    for i in 1..=x.len() {
        let run_ends = i == x.len() || (x[i] - x[i - 1]) > gap_thresh;
        if run_ends {
            let run = &x[run_lo..i];
            // A run shorter than the window serves no query.
            if run.len() >= NEVILLE_POINTS {
                for start in 0..=run.len() - NEVILLE_POINTS {
                    widest_span = widest_span.max(run[start + NEVILLE_POINTS - 1] - run[start]);
                }
            }
            run_lo = i;
        }
    }
    Some(widest_span + nominal)
}

pub(super) fn nominal_positive_spacing(x: &[f64]) -> Option<f64> {
    let nominal = x
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| d > 0.0)
        .fold(f64::INFINITY, f64::min);
    if nominal.is_finite() {
        Some(nominal)
    } else {
        None
    }
}

fn validate_strictly_increasing_nodes(x: &[f64]) -> Result<()> {
    for window in x.windows(2) {
        if window[1] <= window[0] {
            return Err(Error::InvalidInput(
                "SP3 interpolation epochs must be strictly increasing".to_string(),
            ));
        }
    }
    Ok(())
}

/// Interpolate the clock channel with the clock-event-split policy.
///
/// Splits the clock node arc at each clock-event (`E`) epoch and fits the
/// not-a-knot spline on the contiguous sub-arc containing `query`. Returns
/// `None` if that sub-arc has fewer than two nodes.
fn interpolate_clock(clk_nodes: &[(f64, f64, bool)], query: f64) -> Option<f64> {
    let arcs = fit_clock_spline_arcs(clk_nodes);
    interpolate_fitted_clock(&arcs, query)
}

pub(super) fn fit_clock_spline_arcs(clk_nodes: &[(f64, f64, bool)]) -> Vec<ClockSplineArc> {
    if clk_nodes.is_empty() {
        return Vec::new();
    }

    // Partition into contiguous sub-arcs split at clock-event epochs. A
    // clock-event epoch marks a discontinuity *at* that epoch, so it ends the
    // sub-arc before it and starts a new one (the flagged node belongs to the
    // new sub-arc, since the reset takes effect there).
    let mut sub_start = 0usize;
    let mut arcs = Vec::new();
    for i in 0..clk_nodes.len() {
        let is_break = clk_nodes[i].2 && i > sub_start;
        if is_break {
            // Sub-arc [sub_start, i) ends here.
            arcs.push(ClockSplineArc::from_nodes(&clk_nodes[sub_start..i]));
            sub_start = i;
        }
    }
    // Trailing sub-arc [sub_start, len).
    arcs.push(ClockSplineArc::from_nodes(&clk_nodes[sub_start..]));
    arcs
}

/// Interpolate the clock channel from precomputed clock spline sub-arcs.
pub(super) fn interpolate_fitted_clock(arcs: &[ClockSplineArc], query: f64) -> Option<f64> {
    let mut chosen: Option<usize> = None;
    for (idx, arc) in arcs.iter().enumerate() {
        if arc_contains_query(arc, query) {
            chosen = Some(idx);
            break;
        }
    }
    // If the query is outside every sub-arc span (extrapolation), use the
    // sub-arc nearest the query so the default extrapolate=True behavior holds
    // within the contiguous piece on that side.
    let arc = match chosen {
        Some(idx) => &arcs[idx],
        None => nearest_fitted_subarc(arcs, query)?,
    };

    if arc.x.len() < 2 {
        return None;
    }
    Some(evaluate_ppoly(&arc.x, &arc.c0, &arc.c1, &arc.c2, &arc.c3, query) * US_TO_S)
}

pub(super) fn interpolate_fitted_clock_at_epoch_query(
    arcs: &[ClockSplineArc],
    query: &ExactEpochQuery,
) -> Option<f64> {
    let mut chosen = None;
    for (arc_index, arc) in arcs.iter().enumerate() {
        if arc_contains_epoch_query(arc, query)? {
            chosen = Some(arc_index);
            break;
        }
    }
    let arc = match chosen {
        Some(index) => &arcs[index],
        None => nearest_fitted_subarc_at_epoch_query(arcs, query)?,
    };
    if arc.x.len() < 2 {
        return None;
    }
    Some(evaluate_ppoly_at_epoch_query(arc, query)? * US_TO_S)
}

fn arc_contains_epoch_query(arc: &ClockSplineArc, query: &ExactEpochQuery) -> Option<bool> {
    if arc.x.is_empty() {
        return Some(false);
    }
    Some(
        query_minus_node_cmp(query, arc.x[0], 0.0)? != core::cmp::Ordering::Less
            && query_minus_node_cmp(query, *arc.x.last()?, 0.0)? != core::cmp::Ordering::Greater,
    )
}

fn nearest_fitted_subarc_at_epoch_query<'a>(
    arcs: &'a [ClockSplineArc],
    query: &ExactEpochQuery,
) -> Option<&'a ClockSplineArc> {
    let mut chosen: Option<(&ClockSplineArc, ExactEpochQuery)> = None;
    for arc in arcs.iter().filter(|arc| arc.x.len() >= 2) {
        let first = ExactEpoch::from_binary_j2000_seconds(arc.x[0])?;
        let last = ExactEpoch::from_binary_j2000_seconds(*arc.x.last()?)?;
        let boundary = if query_minus_node_cmp(query, arc.x[0], 0.0)? == core::cmp::Ordering::Less {
            first
        } else {
            last
        };
        let replace = chosen.as_ref().is_none_or(|(_, current_boundary)| {
            query.compare_distance_to(&boundary, current_boundary) == core::cmp::Ordering::Less
        });
        if replace {
            chosen = Some((arc, boundary));
        }
    }
    chosen.map(|(arc, _)| arc)
}

fn evaluate_ppoly_at_epoch_query(arc: &ClockSplineArc, query: &ExactEpochQuery) -> Option<f64> {
    let node_count = arc.x.len();
    let last = node_count - 2;
    let first_order = query_minus_node_cmp(query, arc.x[0], 0.0)?;
    let end_order = query_minus_node_cmp(query, arc.x[node_count - 1], 0.0)?;
    let interval = if first_order == core::cmp::Ordering::Less {
        0
    } else if end_order != core::cmp::Ordering::Less {
        last
    } else {
        let mut lo = 0usize;
        let mut hi = node_count - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if query_minus_node_cmp(query, arc.x[mid], 0.0)? != core::cmp::Ordering::Less {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let node_query = ExactEpoch::from_binary_j2000_seconds(arc.x[interval])?;
    let local_s = query.seconds_since_query(&node_query);
    let mut result = 0.0;
    let mut power = 1.0;
    result += arc.c3[interval] * power;
    power *= local_s;
    result += arc.c2[interval] * power;
    power *= local_s;
    result += arc.c1[interval] * power;
    power *= local_s;
    result += arc.c0[interval] * power;
    Some(result)
}

/// Whether `query` lies within the closed node-span of a fitted sub-arc.
fn arc_contains_query(arc: &ClockSplineArc, query: f64) -> bool {
    if arc.x.is_empty() {
        return false;
    }
    let lo = arc.x[0];
    let hi = arc.x[arc.x.len() - 1];
    query >= lo && query <= hi
}

/// Find the sub-arc (split at clock-event epochs) whose node-span is nearest to
/// `query` for extrapolation. Returns `[start, end)` or `None` if empty.
fn nearest_fitted_subarc(arcs: &[ClockSplineArc], query: f64) -> Option<&ClockSplineArc> {
    arcs.iter()
        .filter(|arc| arc.x.len() >= 2)
        .min_by(|arc1, arc2| {
            let d1 = fitted_span_distance(arc1, query);
            let d2 = fitted_span_distance(arc2, query);
            d1.partial_cmp(&d2).unwrap_or(core::cmp::Ordering::Equal)
        })
}

fn fitted_span_distance(arc: &ClockSplineArc, query: f64) -> f64 {
    let lo = arc.x[0];
    let hi = arc.x[arc.x.len() - 1];
    if query < lo {
        lo - query
    } else if query > hi {
        query - hi
    } else {
        0.0
    }
}

/// Convert a parser [`Instant`] to seconds since J2000, as `f64`, **exact**
/// (not quantized).
///
/// An [`InstantRepr::Nanos`] count is read from the J2000 origin in the
/// instant's own scale, so an epoch assigned as nanoseconds sits on the same
/// axis as the parser's split Julian dates.
///
/// The split-JD difference is taken whole-part first to avoid cancellation.
/// This returns the precise instant; whole-second quantization belongs to the
/// *node axis* only:
///
/// - **Node epochs** are quantized to whole seconds at the call site to mirror
///   gnssanalysis `datetime2j2000` (`datetime64[s]` truncation). Parsed SP3
///   nodes use the parser's exact civil-second axis, and sample nodes with a
///   split-Julian representation reconstruct whole-second candidates before
///   reducing the epoch to this continuous `f64` value.
/// - The **query** is evaluated at this exact value, never quantized: truncating
///   a sub-second query epoch would discard up to ~1 s, a kilometre-scale
///   position error at orbital speed (this was a real bug - the node and query
///   conversions must NOT share quantization).
pub(crate) fn instant_to_j2000_seconds(instant: &Instant) -> Option<f64> {
    match instant.repr {
        InstantRepr::JulianDate(split) => {
            // (jd - J2000_JD) days -> seconds, whole/fraction kept separate to
            // avoid cancellation (canonical split-to-J2000-seconds reduction).
            Some(j2000_seconds_from_split(split.jd_whole, split.fraction))
        }
        InstantRepr::Nanos(ns) => {
            // Integer nanoseconds from the J2000 origin in the instant's own
            // scale, the convention `julian_date_from_instant` documents and
            // the SP3 writer states records from. The whole seconds and the
            // sub-second remainder are split in `i128` so a count past the
            // 53-bit integers an `f64` holds keeps its seconds up to the one
            // final rounding.
            const NANOS_PER_SECOND: i128 = 1_000_000_000;
            let whole_s = ns.div_euclid(NANOS_PER_SECOND) as f64;
            let fraction_s = ns.rem_euclid(NANOS_PER_SECOND) as f64 / 1.0e9;
            Some(whole_s + fraction_s)
        }
    }
}

/// Number of nodes in the sliding interpolation window (RTKLIB `NMAX`=10 ->
/// degree-10 polynomial, 11 nodes).
pub(super) const NEVILLE_POINTS: usize = 11;

/// Default multiple of the nominal spacing above which a consecutive node gap
/// is a coverage gap. See [`Sp3InterpolationOptions::gap_threshold_factor`].
pub const DEFAULT_GAP_THRESHOLD_FACTOR: f64 = 1.5;

/// Interpretation policy for a product's node series.
///
/// Carried by [`Sp3`] and read by everything that selects nodes from it: the
/// position interpolator, the continuity hold-out replay, the window-scoped
/// reach, and a mapped store written from the product. It is not part of the
/// SP3 text, so it does not survive `to_sp3_string` and does not take part in
/// product equality.
///
/// The field is private so that every value in circulation passed [`new`]:
/// the mapped store encodes the default as all-zero header bytes, and a
/// factor of zero or NaN reaching the writer would come back as a different
/// policy or an unreadable artifact.
///
/// [`new`]: Sp3InterpolationOptions::new
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sp3InterpolationOptions {
    gap_threshold_factor: f64,
}

impl Default for Sp3InterpolationOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl Sp3InterpolationOptions {
    /// The default policy: a gap threshold factor of
    /// [`DEFAULT_GAP_THRESHOLD_FACTOR`].
    pub const DEFAULT: Self = Self {
        gap_threshold_factor: DEFAULT_GAP_THRESHOLD_FACTOR,
    };

    /// Build a policy with an explicit gap threshold factor.
    ///
    /// A consecutive node gap larger than `gap_threshold_factor` times the
    /// satellite's nominal (smallest) spacing is a coverage gap: the
    /// interpolation window never spans it, and a query inside it is served
    /// only within one nominal spacing of either edge.
    ///
    /// The default of 1.5 is the midpoint between one nominal step and one
    /// missing node. It is a policy choice, not a published rule; a product
    /// with deliberately irregular sampling can raise it so that its runs are
    /// not split. The factor must be finite and greater than 1.0: at or below
    /// 1.0 every step would be a gap, and the comparison is strict so exactly
    /// 1.0 would still admit nominal steps, which is not a policy anyone
    /// intends. A very large factor admits any finite gap; if the admitted
    /// nodes are then so far from the query that they are no longer distinct
    /// at the query's precision, interpolation reports
    /// [`Error::InvalidInput`] rather than a position.
    pub fn new(gap_threshold_factor: f64) -> Result<Self> {
        if !gap_threshold_factor.is_finite() || gap_threshold_factor <= 1.0 {
            return Err(Error::InvalidInput(
                "gap_threshold_factor must be finite and greater than 1.0".to_string(),
            ));
        }
        Ok(Self {
            gap_threshold_factor,
        })
    }

    /// The multiple of the nominal spacing above which a gap splits a run.
    pub fn gap_threshold_factor(&self) -> f64 {
        self.gap_threshold_factor
    }
}

/// Indices of the nodes the position interpolator selects for `query`.
///
/// This is the one node-selection rule. The position interpolator
/// ([`interpolate_position_neville`]), the mapped store's interpolator and the
/// continuity hold-out attribution all call it, so the nodes a finding is
/// attributed to are the nodes the prediction actually used.
///
/// `node(i)` is the `i`-th of `n` ascending node epochs (J2000 seconds) and
/// `nominal` their nominal spacing (the smallest positive consecutive gap). The
/// rule, after RTKLIB `preceph.c` pephpos: take the last node strictly before
/// the query as the pivot (the first node when none is), as pephpos's binary
/// search does, moving it to the next run when the query sits within one
/// nominal spacing of a run beyond a coverage gap; extend the pivot's
/// contiguous run while consecutive gaps stay within `gap_threshold_factor`
/// times `nominal`; and take `min(NEVILLE_POINTS, run_len)` consecutive nodes
/// starting five before the pivot, shifted inward at the run edges. A window
/// shorter than [`NEVILLE_POINTS`] is not served; see
/// [`select_position_nodes`]. No nodes select an empty range.
pub(super) fn neville_window(
    n: usize,
    nominal: f64,
    gap_threshold_factor: f64,
    query: f64,
    node: impl Fn(usize) -> f64,
) -> core::ops::Range<usize> {
    if n == 0 {
        return 0..0;
    }
    let gap_thresh = gap_threshold_factor * nominal;

    // Last node strictly before the query, or the first node (RTKLIB pephpos:
    // `index = i <= 0 ? 0 : i - 1` after its search for the first node at or
    // after the query).
    let mut pivot = 0usize;
    while pivot + 1 < n && node(pivot + 1) < query {
        pivot += 1;
    }
    // The gap policy admits one nominal spacing of extrapolation from either
    // arc. Near the next arc, anchor the window there instead of extrapolating
    // the previous arc across the whole gap.
    if pivot + 1 < n
        && (node(pivot + 1) - node(pivot)) > gap_thresh
        && query >= node(pivot + 1) - nominal
    {
        pivot += 1;
    }

    // Contiguous run [run_lo, run_hi) around the pivot: extend while the
    // neighbour gap stays within the threshold (do not cross a coverage gap).
    let mut run_lo = pivot;
    while run_lo > 0 && (node(run_lo) - node(run_lo - 1)) <= gap_thresh {
        run_lo -= 1;
    }
    let mut run_hi = pivot + 1;
    while run_hi < n && (node(run_hi) - node(run_hi - 1)) <= gap_thresh {
        run_hi += 1;
    }
    let run_len = run_hi - run_lo;

    // RTKLIB window: start (NMAX + 1) / 2 = 5 nodes before the pivot, width =
    // min(NEVILLE_POINTS, run_len), clamped to the run.
    let win = NEVILLE_POINTS.min(run_len);
    let half = (NEVILLE_POINTS / 2) as isize;
    let mut start = pivot as isize - half;
    if start < run_lo as isize {
        start = run_lo as isize;
    }
    if start + win as isize > run_hi as isize {
        start = run_hi as isize - win as isize;
    }
    let start = start as usize;
    start..start + win
}

pub(super) fn neville_window_at_epoch_query(
    node_count: usize,
    nominal: f64,
    gap_threshold_factor: f64,
    query: &ExactEpochQuery,
    node_seconds: impl Fn(usize) -> f64,
) -> core::ops::Range<usize> {
    if node_count == 0 {
        return 0..0;
    }
    let gap_threshold_s = gap_threshold_factor * nominal;
    let mut pivot_index = 0usize;
    while pivot_index + 1 < node_count
        && query_minus_node_cmp(query, node_seconds(pivot_index + 1), 0.0)
            == Some(core::cmp::Ordering::Greater)
    {
        pivot_index += 1;
    }
    if pivot_index + 1 < node_count
        && node_seconds(pivot_index + 1) - node_seconds(pivot_index) > gap_threshold_s
        && query_minus_node_cmp(query, node_seconds(pivot_index + 1), -nominal)
            .is_some_and(|ordering| ordering != core::cmp::Ordering::Less)
    {
        pivot_index += 1;
    }

    let mut run_start = pivot_index;
    while run_start > 0 && node_seconds(run_start) - node_seconds(run_start - 1) <= gap_threshold_s
    {
        run_start -= 1;
    }
    let mut run_end = pivot_index + 1;
    while run_end < node_count
        && node_seconds(run_end) - node_seconds(run_end - 1) <= gap_threshold_s
    {
        run_end += 1;
    }
    let run_length = run_end - run_start;
    let window_length = NEVILLE_POINTS.min(run_length);
    let half_window = (NEVILLE_POINTS / 2) as isize;
    let mut window_start = pivot_index as isize - half_window;
    if window_start < run_start as isize {
        window_start = run_start as isize;
    }
    if window_start + window_length as isize > run_end as isize {
        window_start = run_end as isize - window_length as isize;
    }
    let window_start = window_start as usize;
    window_start..window_start + window_length
}

/// Sliding-window Lagrange (Neville) satellite-POSITION interpolation, matching
/// RTKLIB `preceph.c` pephpos/interppol. Replaces the global not-a-knot cubic
/// spline, which is degree-3 over the whole day and errs ~200 m at the day
/// boundary and across coverage gaps; SP3 15-minute orbit nodes need local
/// ~degree-10 interpolation for sub-cm accuracy. Validated against the external
/// RTKLIB reference and the ZIM2 PPP truth (two-bars doctrine: this channel is a
/// capability gated on the deployed reference, not a bit-exact port of a scipy
/// primitive). The CLOCK channel keeps its cubic spline (locally smooth, matched
/// to the 30 s clock product at the cm level).
///
/// Recipe: restrict to the contiguous run of nodes bracketing `query` (never
/// interpolate across a coverage gap), take the RTKLIB window of up to
/// `NEVILLE_POINTS` nodes centred on the query (shifted inward at run edges),
/// rotate each node's ECEF position about +z by `OMEGA_E_DOT * (t_node - query)`
/// into the query-epoch earth-fixed frame, then Neville-interpolate each axis at
/// the query. Inputs are ascending J2000 seconds (`x`) and km (`kx/ky/kz`).
fn interpolate_position_neville(
    x: &[f64],
    kx: &[f64],
    ky: &[f64],
    kz: &[f64],
    precise_query: PreciseQuery,
    gap_threshold_factor: f64,
) -> (f64, f64, f64) {
    let query = precise_query.j2000_s();
    let nominal = nominal_positive_spacing(x).unwrap_or(1.0);
    let window = neville_window(x.len(), nominal, gap_threshold_factor, query, |i| x[i]);
    let start = window.start;
    let win = window.len();

    // Windowed nodes on the (t = node - query) abscissa, earth-rotation-corrected
    // into the query-epoch frame; query is t = 0.
    let mut t = [0.0f64; NEVILLE_POINTS];
    let mut px = [0.0f64; NEVILLE_POINTS];
    let mut py = [0.0f64; NEVILLE_POINTS];
    let mut pz = [0.0f64; NEVILLE_POINTS];
    for j in 0..win {
        let k = start + j;
        let tj = precise_query.offset_from(x[k]);
        let theta = OMEGA_E_DOT_RAD_S * tj;
        let s = libm::sin(theta);
        let c = libm::cos(theta);
        t[j] = tj;
        px[j] = c * kx[k] - s * ky[k];
        py[j] = s * kx[k] + c * ky[k];
        pz[j] = kz[k];
    }

    let x_km = neville(&t[..win], &px[..win]);
    let y_km = neville(&t[..win], &py[..win]);
    let z_km = neville(&t[..win], &pz[..win]);
    (x_km * KM_TO_M, y_km * KM_TO_M, z_km * KM_TO_M)
}

fn interpolate_position_neville_at_epoch_query(
    node_seconds: &[f64],
    position_x_km: &[f64],
    position_y_km: &[f64],
    position_z_km: &[f64],
    query: &ExactEpochQuery,
    gap_threshold_factor: f64,
) -> Result<(f64, f64, f64)> {
    let nominal = nominal_positive_spacing(node_seconds).unwrap_or(1.0);
    let window = neville_window_at_epoch_query(
        node_seconds.len(),
        nominal,
        gap_threshold_factor,
        query,
        |index| node_seconds[index],
    );
    let window_start = window.start;
    let window_length = window.len();
    let mut offsets_s = [0.0f64; NEVILLE_POINTS];
    let mut positions_x_km = [0.0f64; NEVILLE_POINTS];
    let mut positions_y_km = [0.0f64; NEVILLE_POINTS];
    let mut positions_z_km = [0.0f64; NEVILLE_POINTS];
    for local_index in 0..window_length {
        let node_index = window_start + local_index;
        let node_query = ExactEpoch::from_binary_j2000_seconds(node_seconds[node_index])
            .ok_or(Error::EpochOutOfRange)?;
        let offset_s = query.seconds_since_query(&node_query);
        let theta = OMEGA_E_DOT_RAD_S * -offset_s;
        let sine = libm::sin(theta);
        let cosine = libm::cos(theta);
        offsets_s[local_index] = -offset_s;
        positions_x_km[local_index] =
            cosine * position_x_km[node_index] - sine * position_y_km[node_index];
        positions_y_km[local_index] =
            sine * position_x_km[node_index] + cosine * position_y_km[node_index];
        positions_z_km[local_index] = position_z_km[node_index];
    }

    let interpolated_x_km = neville(
        &offsets_s[..window_length],
        &positions_x_km[..window_length],
    );
    let interpolated_y_km = neville(
        &offsets_s[..window_length],
        &positions_y_km[..window_length],
    );
    let interpolated_z_km = neville(
        &offsets_s[..window_length],
        &positions_z_km[..window_length],
    );
    Ok((
        interpolated_x_km * KM_TO_M,
        interpolated_y_km * KM_TO_M,
        interpolated_z_km * KM_TO_M,
    ))
}

/// Neville's algorithm evaluated at 0, reproducing RTKLIB `rtkcmn.c` interppol
/// (the abscissa `x` carries node-minus-query offsets, so the query is 0).
pub(super) fn neville(x: &[f64], y: &[f64]) -> f64 {
    let n = y.len();
    let mut c: [f64; NEVILLE_POINTS] = [0.0; NEVILLE_POINTS];
    c[..n].copy_from_slice(&y[..n]);
    for j in 1..n {
        for i in 0..(n - j) {
            c[i] = (x[i + j] * c[i] - x[i] * c[i + 1]) / (x[i + j] - x[i]);
        }
    }
    c[0]
}

/// Evaluate a not-a-knot cubic spline at `query`, reproducing
/// `scipy.interpolate.CubicSpline(x, y)(query)` bit-for-bit.
///
/// `x` must be strictly increasing with `x.len() == y.len() >= 2`.
#[cfg(all(test, sidereon_repo_tests))]
fn eval_cubic_spline(x: &[f64], y: &[f64], query: f64) -> f64 {
    let n = x.len();
    debug_assert_eq!(n, y.len());
    debug_assert!(n >= 2);

    let dydx = solve_not_a_knot_slopes(x, y);
    let (c0, c1, c2, c3) = hermite_segment_coeffs(x, y, &dydx);
    evaluate_ppoly(x, &c0, &c1, &c2, &c3, query)
}

/// Solve the not-a-knot tridiagonal system for the derivative values `s[i]` at
/// each node, exactly as `scipy.interpolate.CubicSpline.__init__` assembles it
/// (`_cubic.py`, scipy 1.17.1) and `scipy.linalg.solve_banded((1,1), ...)`
/// solves it via LAPACK `dgtsv`.
///
/// Banded layout mirrors scipy's `A` of shape `(3, n)`:
/// - `A[1, :]` diagonal `d`
/// - `A[0, 1:]` upper diagonal `du` (i.e. `du[j]` couples row `j` to `j+1`)
/// - `A[2, :-1]` lower diagonal `dl` (i.e. `dl[j]` couples row `j+1` to `j`)
fn solve_not_a_knot_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();

    // dx[i] = x[i+1]-x[i]; slope[i] = (y[i+1]-y[i])/dx[i]. (scipy: np.diff / dxr)
    let mut dx = vec![0.0; n - 1];
    let mut slope = vec![0.0; n - 1];
    for i in 0..n - 1 {
        dx[i] = x[i + 1] - x[i];
        slope[i] = (y[i + 1] - y[i]) / dx[i];
    }

    // Special case n == 2: not-a-knot is replaced by clamped to the secant
    // slope on both ends (scipy `_cubic.py`: bc -> (1, slope[0])), giving the
    // straight-line Hermite - both derivatives equal slope[0].
    if n == 2 {
        return vec![slope[0], slope[0]];
    }

    // Special case n == 3 with not-a-knot on both ends: scipy builds a 3x3 dense
    // system (a parabola through the points) and solves it with
    // `scipy.linalg.solve`.
    if n == 3 {
        return solve_n3_parabola(&dx, &slope);
    }

    // General n >= 4: tridiagonal banded system.
    // Diagonal/off-diagonals as scipy fills them.
    // Interior rows i=1..n-2:
    //   d[i]   = 2*(dx[i-1]+dx[i])
    //   du[i]  (A[0, i+1]) = dx[i-1]
    //   dl[i-1](A[2, i-1]) = dx[i]
    //   b[i]   = 3*(dx[i]*slope[i-1] + dx[i-1]*slope[i])
    let mut d = vec![0.0; n];
    // upper diagonal du[j] for j in 0..n-1 couples row j -> j+1 (A[0, j+1]).
    let mut du = vec![0.0; n - 1];
    // lower diagonal dl[j] for j in 0..n-1 couples row j+1 -> j (A[2, j]).
    let mut dl = vec![0.0; n - 1];
    let mut b = vec![0.0; n];

    for i in 1..n - 1 {
        d[i] = 2.0 * (dx[i - 1] + dx[i]); // A[1, i]
        du[i] = dx[i - 1]; // A[0, i+1] -> our du index i (couples i->i+1)
        dl[i - 1] = dx[i]; // A[2, i-1] -> our dl index i-1 (couples i->i-1)
        b[i] = 3.0 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i]);
    }

    // not-a-knot start (scipy):
    //   A[1,0]=dx[1]; A[0,1]=x[2]-x[0]; d=x[2]-x[0];
    //   b[0]=((dx[0]+2*d)*dx[1]*slope[0] + dx[0]^2*slope[1]) / d
    {
        let dd = x[2] - x[0];
        d[0] = dx[1]; // A[1,0]
        du[0] = dd; // A[0,1] couples row 0->1
        b[0] = ((dx[0] + 2.0 * dd) * dx[1] * slope[0] + dx[0] * dx[0] * slope[1]) / dd;
    }
    // not-a-knot end (scipy):
    //   A[1,-1]=dx[-2]; A[-1,-2]=x[-1]-x[-3]; d=x[-1]-x[-3];
    //   b[-1]=(dx[-1]^2*slope[-2] + (2*d+dx[-1])*dx[-2]*slope[-1]) / d
    // scipy's dx[-2] is the next-to-last interval, dx[n-3]; dx[-1] is dx[n-2].
    {
        let dd = x[n - 1] - x[n - 3];
        d[n - 1] = dx[n - 3]; // A[1,-1]
        dl[n - 2] = dd; // A[-1,-2] couples row n-1 -> n-2
        b[n - 1] = (dx[n - 2] * dx[n - 2] * slope[n - 3]
            + (2.0 * dd + dx[n - 2]) * dx[n - 3] * slope[n - 2])
            / dd;
    }

    dgtsv(dl, d, du, b)
}

/// n == 3 not-a-knot special case: scipy solves the dense 3x3 parabola system
/// `A s = b` with `scipy.linalg.solve`, which looks at the matrix first. A
/// symmetric matrix is solved by Cholesky (LAPACK `potrf`/`potrs`, upper
/// triangle), any other by LU (`getrf`/`getrs`). This `A` is symmetric exactly
/// when both spacings are 1.
fn solve_n3_parabola(dx: &[f64], slope: &[f64]) -> Vec<f64> {
    // A (scipy `_cubic.py` n==3 branch):
    //   A[0,0]=1 A[0,1]=1
    //   A[1,0]=dx[1] A[1,1]=2*(dx[0]+dx[1]) A[1,2]=dx[0]
    //   A[2,1]=1 A[2,2]=1
    // b:
    //   b[0]=2*slope[0]
    //   b[1]=3*(dx[0]*slope[1] + dx[1]*slope[0])
    //   b[2]=2*slope[1]
    let mut a = [
        [1.0, 1.0, 0.0],
        [dx[1], 2.0 * (dx[0] + dx[1]), dx[0]],
        [0.0, 1.0, 1.0],
    ];
    let mut b = [
        2.0 * slope[0],
        3.0 * (dx[0] * slope[1] + dx[1] * slope[0]),
        2.0 * slope[1],
    ];
    let symmetric = a[1][0] == a[0][1] && a[1][2] == a[2][1];
    if symmetric {
        potrf_potrs_upper3(&mut a, &mut b);
    } else {
        getrf_getrs3(&mut a, &mut b);
    }
    b.to_vec()
}

/// LAPACK `dgtsv`-equivalent tridiagonal solve (scipy `solve_banded((1,1),...)`
/// dispatch). Partial pivoting, scalar arithmetic, NRHS=1.
///
/// `dl[i]` = sub-diagonal coupling row `i+1`->`i`; `d[i]` = diagonal; `du[i]` =
/// super-diagonal coupling row `i`->`i+1`. Reproduces the Reference-LAPACK
/// `dgtsv.f` operation order as the pinned SciPy build runs it: netlib
/// Reference LAPACK 3.12.1, whose compiled `dgtsv` fuses each `acc - fact*x`
/// update into one multiply-add. So every `y - a*x` elimination and
/// back-substitution update here uses [`libm::fma`] (`libm::fma(-a, x, y)`),
/// not a separate multiply then subtract.
fn dgtsv(mut dl: Vec<f64>, mut d: Vec<f64>, mut du: Vec<f64>, mut b: Vec<f64>) -> Vec<f64> {
    let n = d.len();

    if n == 1 {
        b[0] /= d[0];
        return b;
    }

    // Forward elimination, rows i = 0 .. n-3 (Fortran 1..N-2). On a pivot, the
    // fill-in second super-diagonal is stored back into `dl[i]` (NOT a separate
    // du2 array) - exactly as Reference-LAPACK dgtsv.f does; the back
    // substitution reads it as the B(I+2) coefficient.
    for i in 0..n.saturating_sub(2) {
        if d[i].abs() >= dl[i].abs() {
            // No pivot.
            let fact = dl[i] / d[i];
            d[i + 1] = libm::fma(-fact, du[i], d[i + 1]);
            b[i + 1] = libm::fma(-fact, b[i], b[i + 1]);
            dl[i] = 0.0;
        } else {
            // Pivot (swap rows i and i+1). Note `dl[i] = du[i+1]` happens
            // BEFORE `du[i+1] = -fact*dl[i]`, so the latter uses the new dl[i]
            // (= old du[i+1]).
            let fact = d[i] / dl[i];
            d[i] = dl[i];
            let temp = d[i + 1];
            d[i + 1] = libm::fma(-fact, temp, du[i]);
            dl[i] = du[i + 1];
            du[i + 1] = -fact * dl[i];
            du[i] = temp;
            let tb = b[i];
            b[i] = b[i + 1];
            b[i + 1] = libm::fma(-fact, b[i + 1], tb);
        }
    }

    // Row i = n-2 (Fortran I = N-1) - no du2 fill-in.
    if n > 1 {
        let i = n - 2;
        if d[i].abs() >= dl[i].abs() {
            let fact = dl[i] / d[i];
            d[i + 1] = libm::fma(-fact, du[i], d[i + 1]);
            b[i + 1] = libm::fma(-fact, b[i], b[i + 1]);
        } else {
            let fact = d[i] / dl[i];
            d[i] = dl[i];
            let temp = d[i + 1];
            d[i + 1] = libm::fma(-fact, temp, du[i]);
            du[i] = temp;
            let tb = b[i];
            b[i] = b[i + 1];
            b[i + 1] = libm::fma(-fact, b[i + 1], tb);
        }
    }

    // Back substitution (dgtsv), FMA-contracted as above.
    b[n - 1] /= d[n - 1];
    if n > 1 {
        b[n - 2] = libm::fma(-du[n - 2], b[n - 1], b[n - 2]) / d[n - 2];
    }
    for i in (0..n.saturating_sub(2)).rev() {
        // (b[i] - du[i]*b[i+1] - dl[i]*b[i+2]) / d[i], each subtraction fused.
        let t = libm::fma(-du[i], b[i + 1], b[i]);
        b[i] = libm::fma(-dl[i], b[i + 2], t) / d[i];
    }

    b
}

/// Reference LAPACK `dgetrf` and `dgetrs` on a 3x3 system, NRHS=1, in the
/// operation order of the pinned build (netlib 3.12.1, whose compiled updates
/// are fused multiply-adds). At this size `dgetrf` runs the recursive
/// `dgetrf2`: the first column is pivoted and scaled by the pivot's
/// reciprocal, `dgemm` updates the trailing 2x2 block, and the block is
/// factored the same way. `dgetrs` applies the row interchanges to `b`, then
/// solves with `dtrsm` column by column, unit lower triangle then upper.
/// The factors overwrite `a`; the solution overwrites `b`.
fn getrf_getrs3(a: &mut [[f64; 3]; 3], b: &mut [f64; 3]) {
    let mut pivots = [0usize, 1, 2];
    getrf2_column3(a, &mut pivots, 0);
    let pivot = pivots[0];
    if pivot != 0 {
        for column in 1..3 {
            let swapped = a[0][column];
            a[0][column] = a[pivot][column];
            a[pivot][column] = swapped;
        }
    }
    // dgemm: A22 = A22 + (-A12) * A21, one multiplier per column.
    for column in 1..3 {
        let multiplier = -a[0][column];
        for row in 1..3 {
            a[row][column] = libm::fma(multiplier, a[row][0], a[row][column]);
        }
    }
    getrf2_column3(a, &mut pivots, 1);
    let pivot = pivots[1];
    if pivot != 1 {
        for column in [0, 2] {
            let swapped = a[1][column];
            a[1][column] = a[pivot][column];
            a[pivot][column] = swapped;
        }
    }
    a[2][2] = libm::fma(-a[1][2], a[2][1], a[2][2]);

    for (row, &pivot) in pivots.iter().enumerate() {
        if pivot != row {
            b.swap(row, pivot);
        }
    }
    for column in 0..3 {
        if b[column] != 0.0 {
            for row in column + 1..3 {
                b[row] = libm::fma(-b[column], a[row][column], b[row]);
            }
        }
    }
    dtrsm_upper_no_transpose3(a, b);
}

/// One column step of `dgetrf2` on rows `column..3`: `idamax` picks the first
/// row of largest magnitude, the pivot is swapped into place, and the entries
/// below it are multiplied by its reciprocal (divided when the pivot is below
/// the smallest normal number).
fn getrf2_column3(a: &mut [[f64; 3]; 3], pivots: &mut [usize; 3], column: usize) {
    let mut pivot = column;
    for row in column + 1..3 {
        if a[row][column].abs() > a[pivot][column].abs() {
            pivot = row;
        }
    }
    pivots[column] = pivot;
    if a[pivot][column] == 0.0 {
        return;
    }
    if pivot != column {
        let swapped = a[column][column];
        a[column][column] = a[pivot][column];
        a[pivot][column] = swapped;
    }
    if a[column][column].abs() >= f64::MIN_POSITIVE {
        let reciprocal = 1.0 / a[column][column];
        for row in column + 1..3 {
            a[row][column] *= reciprocal;
        }
    } else {
        for row in column + 1..3 {
            a[row][column] /= a[column][column];
        }
    }
}

/// Reference LAPACK `dpotrf` and `dpotrs` with the upper triangle on a 3x3
/// symmetric positive definite system, NRHS=1, in the operation order of the
/// pinned build. At this size `dpotrf` runs the recursive `dpotrf2`: the
/// square root of the first diagonal entry, the first row divided by it
/// (`dtrsm`), the trailing 2x2 block less the products of that row, each
/// formed on its own (`dsyrk`), and the block factored the same way. `dpotrs`
/// solves `U^T z = b` row by row, then `U s = z` column by column.
fn potrf_potrs_upper3(a: &mut [[f64; 3]; 3], b: &mut [f64; 3]) {
    a[0][0] = libm::sqrt(a[0][0]);
    a[0][1] /= a[0][0];
    a[0][2] /= a[0][0];
    for column in 1..3 {
        for row in 1..=column {
            // dsyrk: C = alpha*TEMP + beta*C with alpha = -1, beta = 1.
            let product = a[0][row] * a[0][column];
            a[row][column] -= product;
        }
    }
    a[1][1] = libm::sqrt(a[1][1]);
    a[1][2] /= a[1][1];
    let product = a[1][2] * a[1][2];
    a[2][2] -= product;
    a[2][2] = libm::sqrt(a[2][2]);

    for row in 0..3 {
        let mut value = b[row];
        for earlier in 0..row {
            value = libm::fma(-a[earlier][row], b[earlier], value);
        }
        b[row] = value / a[row][row];
    }
    dtrsm_upper_no_transpose3(a, b);
}

/// Reference BLAS `dtrsm` (left, upper, no transpose, non-unit diagonal) on a
/// 3x3 triangle and one right-hand side: from the last row up, a nonzero entry
/// is divided by its diagonal and then removed from the rows above it.
fn dtrsm_upper_no_transpose3(a: &[[f64; 3]; 3], b: &mut [f64; 3]) {
    for column in (0..3).rev() {
        if b[column] != 0.0 {
            b[column] /= a[column][column];
            for row in 0..column {
                b[row] = libm::fma(-b[column], a[row][column], b[row]);
            }
        }
    }
}

/// Build the per-segment PPoly coefficients exactly as
/// `scipy.interpolate.CubicHermiteSpline.__init__` (scipy 1.17.1):
///
/// ```text
/// dxr   = x[i+1]-x[i]
/// slope = (y[i+1]-y[i])/dxr
/// t     = (dydx[i] + dydx[i+1] - 2*slope)/dxr
/// c0 = t/dxr
/// c1 = (slope - dydx[i])/dxr - t
/// c2 = dydx[i]
/// c3 = y[i]
/// ```
///
/// for segment `i` between `x[i]` and `x[i+1]`, with local variable
/// `s = xval - x[i]`.
fn hermite_segment_coeffs(
    x: &[f64],
    y: &[f64],
    dydx: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut c0 = vec![0.0; n - 1];
    let mut c1 = vec![0.0; n - 1];
    let mut c2 = vec![0.0; n - 1];
    let mut c3 = vec![0.0; n - 1];
    for i in 0..n - 1 {
        let dxr = x[i + 1] - x[i];
        let slope = (y[i + 1] - y[i]) / dxr;
        let t = (dydx[i] + dydx[i + 1] - 2.0 * slope) / dxr;
        c0[i] = t / dxr;
        c1[i] = (slope - dydx[i]) / dxr - t;
        c2[i] = dydx[i];
        c3[i] = y[i];
    }
    (c0, c1, c2, c3)
}

/// Evaluate the PPoly at `query`, reproducing scipy `_ppoly.evaluate` /
/// `find_interval_ascending` (extrapolate=True) and `evaluate_poly1` (dx=0).
///
/// Interval selection: the largest `i` with `x[i] <= query`, clamped to
/// `[0, n-2]`; `query == x[n-1]` maps to interval `n-2` (right-closed); out of
/// bounds extrapolates from interval 0 (below) or `n-2` (above).
///
/// Evaluation order (`evaluate_poly1`, dx=0): with `s = query - x[i]` and
/// `z` accumulating powers via repeated `z *= s`,
/// `res = c3 + c2*s + c1*s^2 + c0*s^3` summed low-power-first.
fn evaluate_ppoly(x: &[f64], c0: &[f64], c1: &[f64], c2: &[f64], c3: &[f64], query: f64) -> f64 {
    let n = x.len();
    let last = n - 2; // last interval index

    // find_interval_ascending with extrapolate=True.
    let interval = if query.is_nan() {
        // scipy returns -1 -> NaN out; propagate NaN.
        return f64::NAN;
    } else if query < x[0] {
        0
    } else if query > x[n - 1] {
        last
    } else {
        // x[0] <= query <= x[n-1]: binary search for i with x[i] <= query < x[i+1];
        // query == x[n-1] -> n-2.
        if query == x[n - 1] {
            last
        } else {
            let mut lo = 0usize;
            let mut hi = n - 1;
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if x[mid] <= query {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        }
    };

    // evaluate_poly1 (dx=0): res = sum_{kp} c[K-kp-1] * z, z = s^kp built by *=.
    let s = query - x[interval];
    let mut res = 0.0;
    let mut z = 1.0;
    // kp = 0 -> coefficient c3 (lowest power), kp=1 -> c2, kp=2 -> c1, kp=3 -> c0.
    res += c3[interval] * z;
    z *= s;
    res += c2[interval] * z;
    z *= s;
    res += c1[interval] * z;
    z *= s;
    res += c0[interval] * z;
    res
}

/// Test-only re-export of the core spline evaluator so the parity test can
/// drive it directly against the scipy golden fixture.
#[cfg(all(test, sidereon_repo_tests))]
pub(super) fn eval_cubic_spline_for_test(x: &[f64], y: &[f64], query: f64) -> f64 {
    eval_cubic_spline(x, y, query)
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used)]
mod exact_query_tests {
    use super::*;

    fn query_with_offset(epoch_s: f64, offset_s: f64) -> ExactEpochQuery {
        ExactEpoch::from_binary_j2000_seconds(epoch_s)
            .expect("test epoch is representable")
            .checked_add_binary_seconds(offset_s)
            .expect("test offset is representable")
    }

    #[test]
    fn exact_position_stencil_distinguishes_equal_rounded_node_queries() {
        let base_s = 800_000_000.0;
        let nodes: Vec<f64> = (0..20).map(|index| base_s + index as f64 * 60.0).collect();
        let center_query =
            ExactEpoch::from_binary_j2000_seconds(nodes[10]).expect("test node is representable");
        let before = center_query
            .clone()
            .checked_sub_binary_seconds(1.0e-10)
            .expect("test offset is representable");
        let after = center_query
            .clone()
            .checked_add_binary_seconds(1.0e-10)
            .expect("test offset is representable");

        assert_eq!(before.j2000_seconds(), after.j2000_seconds());
        assert_eq!(before.seconds_since_query(&center_query), -1.0e-10);
        assert_eq!(after.seconds_since_query(&center_query), 1.0e-10);
        assert_eq!(
            select_position_nodes_at_epoch_query(nodes.len(), &before, 1.5, |index| nodes[index]),
            Ok(4..15)
        );
        assert_eq!(
            select_position_nodes_at_epoch_query(nodes.len(), &after, 1.5, |index| nodes[index]),
            Ok(5..16)
        );
    }

    #[test]
    fn exact_position_coverage_edges_use_exact_threshold_side() {
        let base_s = 800_000_000.0;
        let nodes: Vec<f64> = (0..20).map(|index| base_s + index as f64 * 60.0).collect();
        let first_node =
            ExactEpoch::from_binary_j2000_seconds(nodes[0]).expect("test node is representable");
        let before_lower_edge = first_node
            .clone()
            .checked_sub_binary_seconds(60.0 + 1.0e-10)
            .expect("test offset is representable");
        let inside_lower_edge = first_node
            .checked_sub_binary_seconds(60.0 - 1.0e-10)
            .expect("test offset is representable");
        let last_node = ExactEpoch::from_binary_j2000_seconds(*nodes.last().expect("nodes exist"))
            .expect("test node is representable");
        let inside_upper_edge = last_node
            .clone()
            .checked_add_binary_seconds(60.0 - 1.0e-10)
            .expect("test offset is representable");
        let after_upper_edge = last_node
            .checked_add_binary_seconds(60.0 + 1.0e-10)
            .expect("test offset is representable");

        assert_eq!(
            before_lower_edge.j2000_seconds(),
            inside_lower_edge.j2000_seconds()
        );
        assert_eq!(
            inside_upper_edge.j2000_seconds(),
            after_upper_edge.j2000_seconds()
        );
        assert_eq!(
            select_position_nodes_at_epoch_query(nodes.len(), &before_lower_edge, 1.5, |index| {
                nodes[index]
            }),
            Err(NodeRefusal::OutOfRange)
        );
        assert!(select_position_nodes_at_epoch_query(
            nodes.len(),
            &inside_lower_edge,
            1.5,
            |index| { nodes[index] }
        )
        .is_ok());
        assert!(select_position_nodes_at_epoch_query(
            nodes.len(),
            &inside_upper_edge,
            1.5,
            |index| { nodes[index] }
        )
        .is_ok());
        assert_eq!(
            select_position_nodes_at_epoch_query(nodes.len(), &after_upper_edge, 1.5, |index| {
                nodes[index]
            }),
            Err(NodeRefusal::OutOfRange)
        );
    }

    #[test]
    fn exact_position_gap_refusal_uses_exact_threshold_side() {
        let base_s = 800_000_000.0;
        let nodes: Vec<f64> = (0..11)
            .chain(15..26)
            .map(|index| base_s + index as f64 * 60.0)
            .collect();
        let edge_query = ExactEpoch::from_binary_j2000_seconds(base_s + 10.0 * 60.0)
            .expect("test node is representable");
        let before_edge = edge_query
            .clone()
            .checked_add_binary_seconds(60.0 - 1.0e-10)
            .expect("test offset is representable");
        let after_edge = edge_query
            .checked_add_binary_seconds(60.0 + 1.0e-10)
            .expect("test offset is representable");

        assert_eq!(before_edge.j2000_seconds(), after_edge.j2000_seconds());
        assert!(
            select_position_nodes_at_epoch_query(nodes.len(), &before_edge, 1.5, |index| {
                nodes[index]
            })
            .is_ok()
        );
        assert_eq!(
            select_position_nodes_at_epoch_query(nodes.len(), &after_edge, 1.5, |index| nodes
                [index]),
            Err(NodeRefusal::OutOfRange)
        );
    }

    #[test]
    fn exact_clock_uses_exact_interval_event_and_nearest_arc_ties() {
        let base_s = 800_000_000.0;
        let arc = ClockSplineArc {
            x: vec![base_s, base_s + 1.0, base_s + 2.0],
            c0: vec![0.0, 0.0],
            c1: vec![0.0, 0.0],
            c2: vec![1.0, 2.0],
            c3: vec![0.0, 100.0],
        };
        let node_query = ExactEpoch::from_binary_j2000_seconds(base_s + 1.0)
            .expect("test node is representable");
        let before = node_query
            .clone()
            .checked_sub_binary_seconds(1.0e-10)
            .expect("test offset is representable");
        let after = node_query
            .checked_add_binary_seconds(1.0e-10)
            .expect("test offset is representable");
        let before_value = evaluate_ppoly_at_epoch_query(&arc, &before)
            .expect("test clock nodes are representable");
        let after_value = evaluate_ppoly_at_epoch_query(&arc, &after)
            .expect("test clock nodes are representable");
        assert!(after_value - before_value > 99.0);

        let event_arcs = [
            ClockSplineArc {
                x: vec![base_s, base_s + 1.0],
                c0: vec![0.0],
                c1: vec![0.0],
                c2: vec![0.0],
                c3: vec![11.0],
            },
            ClockSplineArc {
                x: vec![base_s + 4.0, base_s + 5.0],
                c0: vec![0.0],
                c1: vec![0.0],
                c2: vec![0.0],
                c3: vec![22.0],
            },
        ];
        let event_query = ExactEpoch::from_binary_j2000_seconds(base_s + 4.0)
            .expect("test event is representable");
        assert_eq!(
            interpolate_fitted_clock_at_epoch_query(&event_arcs, &event_query),
            Some(22.0 * US_TO_S)
        );
        let tie_query = query_with_offset(base_s, 2.5);
        assert_eq!(
            interpolate_fitted_clock_at_epoch_query(&event_arcs, &tie_query),
            Some(11.0 * US_TO_S)
        );
        let before_tie = query_with_offset(base_s, 2.5 - 1.0e-10);
        let after_tie = query_with_offset(base_s, 2.5 + 1.0e-10);
        assert_eq!(before_tie.j2000_seconds(), after_tie.j2000_seconds());
        assert_eq!(
            interpolate_fitted_clock_at_epoch_query(&event_arcs, &before_tie),
            Some(11.0 * US_TO_S)
        );
        assert_eq!(
            interpolate_fitted_clock_at_epoch_query(&event_arcs, &after_tie),
            Some(22.0 * US_TO_S)
        );
    }
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod interp_tests;
