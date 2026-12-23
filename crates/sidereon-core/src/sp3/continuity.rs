//! Continuity attestation for precise-ephemeris sample series.
//!
//! A merged orbit product is assembled per `(epoch, satellite)` cell from
//! several analysis centers. That is exactly the operation that can splice two
//! physically inconsistent arcs together while every input remains individually
//! well-formed. This module attests against that: it takes an ordered sample
//! series and either attests that it is continuous or reports each violation
//! with the epochs, the interval, and the magnitude that exceeded its bound.
//!
//! # Two checks, two jobs
//!
//! A single displacement-per-interval gate cannot do this work alone, and the
//! reason is quantitative rather than stylistic. Measured on a real GFZ ultra
//! product (satellite G01, 576 epochs at 300 s), adjacent-epoch ECEF chord
//! distances run 827-956 km, so the implied chord speed is 2757-3187 m/s. A
//! defensible upper bound for the class sits near 6 km/s (see [`OrbitClass`]),
//! which leaves several hundred kilometres of displacement per epoch pair
//! underneath the bound. A 500 m splice - a serious defect - moves the implied
//! speed by under 2 m/s, roughly 0.05% of the observed chord speed. It is
//! invisible to a speed gate by four orders of magnitude.
//!
//! So the two checks are deliberately separated:
//!
//! - [`ContinuityCheck::SpeedBound`] is a *gross corruption* gate. Its bound is
//!   a true physical upper bound for the orbit class (see [`OrbitClass`]), so it
//!   cannot false-positive on real data; it catches a record from the wrong
//!   satellite, the wrong day, or a corrupt field. It is insensitive by
//!   construction and is not asked to be otherwise.
//! - [`ContinuityCheck::HoldOutResidual`] supplies the sensitivity. Each interior
//!   sample is held out, predicted from its neighbours through the same
//!   sliding-window Lagrange substrate the product's own interpolator uses
//!   ([`super::interp::interpolate_precise_state`]), and compared against the
//!   stored record. On a clean arc the residual is the interpolator's own
//!   error (see "Size of the residual" below). At a splice it jumps to the
//!   magnitude of the splice, which is what localizes the offending epoch pair.
//!
//! Run both. The bound gate is nearly free and rules out nonsense; the residual
//! check is the one that finds a spliced arc.
//!
//! # Size of the residual
//!
//! The interpolator's error grows with the eleventh power of the spacing and,
//! at one spacing, is 67 times larger for the first and last sample held out in
//! a run than for one with five or six nodes on each side.
//!
//! Largest residuals of unperturbed orbits in final, rapid and ultra-rapid GNSS
//! products of 1996 to 2026, with the products thinned to the spacing:
//!
//! | Spacing | Five or six nodes on each side | First and last sample held out |
//! | --- | --- | --- |
//! | 300 s | 0.06 m | 0.06 m |
//! | 900 s | 0.11 m | GPS 6.7 m, GLONASS 1.0 m, BeiDou MEO 0.4 m, Galileo 0.3 m, QZSS 0.2 m |
//! | 1800 s | geosynchronous BeiDou 0.1 m, Galileo 1.9 m, QZSS 2.6 m, BeiDou MEO 4.2 m, GLONASS 22 m, GPS 114 m | 0.5 m to 6.5 km |
//!
//! Galileo E14 and E18, with an eccentricity of 0.16, are not in the table. They
//! reach 0.4 m and 21 m at 600 s, and 20 m and 1 km at 900 s.
//!
//! The first or last sample of a run beside a gap can lie outside the nodes of its
//! prediction: the hold-out can keep a lone sample, or a few, across the gap, and
//! the nodes come from one side. The check judges such a sample from that
//! extrapolation. With gaps of one to nine samples cut into the same products, the
//! largest residual was 1.3 m at 300 s; at 900 s 500 m for GPS, 18 m for GLONASS
//! and 5.4 m for the other nearly circular orbits; at 1800 s 129 km for GPS. A
//! residual over the flat tolerance beside a gap is therefore no sign of a splice
//! by itself: compare the epoch with
//! [`ContinuityDefect::HoldOutResidual::node_epochs_j2000_s`]. With
//! [`ContinuityOptions::orbit_residual_tolerance`] the sample is skipped and
//! counted.
//!
//! One bound for all samples therefore either flags unperturbed samples at the
//! ends of a run or is far above the error in its middle.
//! [`OrbitResidualTolerance`] is the tolerance that follows the error of each
//! prediction, from orbit limits the caller supplies.
//!
//! # Frame
//!
//! Samples are ITRF/IGS ECEF, matching [`PreciseEphemerisSample`]. The bound is
//! therefore an *earth-fixed* bound, and [`OrbitClass`] derives it as such. Using
//! an inertial orbital speed here would be a category error: for a prograde MEO
//! satellite the earth-fixed speed is materially lower than the inertial speed
//! (the measurement above versus an inertial 3874 m/s for GPS), and for a
//! geostationary satellite it is near zero.
//!
//! # Ordering is this module's responsibility
//!
//! [`check_continuity`] sorts internally. A caller-ordered sequence that is
//! trusted is the failure this module exists to prevent, so shuffled input and
//! sorted input produce the identical verdict - there is a test that pins
//! exactly that. One ordered structure ([`OrderedSeries`]) feeds every check, and
//! it is built so that a zero or negative interval is *unrepresentable* in the
//! comparison path rather than merely rejected: duplicate epochs are split out
//! into [`ContinuityDefect::DuplicateEpoch`] during construction, after which
//! adjacent pairs are strictly increasing by construction and the pair iterator
//! is the only way to reach a comparison.
//!
//! Duplicates are reported, never silently deduplicated: two records for one
//! epoch is a real defect of the data, and which of them is "the" sample is not
//! this module's call to make.
//!
//! # This reports; it does not refuse
//!
//! [`check_continuity`] returns a [`ContinuityReport`] whether or not the series
//! is continuous. A caller may legitimately want the product together with its
//! defects - refusing is the caller's decision, made by consulting
//! [`ContinuityReport::attested`]. The bounds themselves are physical and are
//! never inferred from the data being validated: a check that can be widened
//! until it passes is not a check. That holds for [`OrbitResidualTolerance`] too:
//! its orbit limits come from the caller, and only the epochs of the samples
//! enter it.
//!
//! The options are refused, though, when a bound is not a finite non-negative
//! number ([`ContinuityOptionsError`]). No sample exceeds a NaN or infinite
//! bound, so such a check would find nothing and report the series attested
//! without having tested it.

use core::fmt;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::astro::constants::earth::OMEGA_E_DOT_RAD_S;
use crate::astro::constants::MU_EARTH;
use crate::astro::time::civil::{
    civil_from_julian_day_number, j2000_seconds, stored_leap_label, StoredLeapLabel,
};
use crate::astro::time::model::{Instant, InstantRepr, TimeScale};
use crate::astro::time::scales::julian_day_number;
use crate::astro::time::RtklibEpoch;
use crate::constants::KM_TO_M;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::sp3::grid::inserted_microseconds;
use crate::sp3::interp::{
    instant_to_j2000_seconds, interpolate_precise_state, select_position_nodes, selectable_reach_s,
    sp3_epoch_j2000_seconds, PreciseQuery, Sp3InterpolationOptions, NEVILLE_POINTS,
};
use crate::sp3::rtklib::{before_epoch_by, MAX_EXTRAPOLATION_S};
use crate::sp3::samples::PreciseEphemerisSample;
use crate::sp3::write::record_epoch_j2000_seconds;
use crate::sp3::{Sp3, Sp3TimeSystem};
use crate::{Error, Result};

/// Inclusive evaluation window on the SP3 seconds-since-J2000 axis.
///
/// This identifies epochs the caller intends to evaluate. Continuity findings
/// outside the window can still influence it through the interpolation
/// neighbourhood, which is why queries also require a [`StencilExtent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpochWindow {
    from_j2000_s: f64,
    through_j2000_s: f64,
}

impl EpochWindow {
    /// Construct an inclusive evaluation window.
    ///
    /// Both endpoints must be finite and `from_j2000_s` must not be later than
    /// `through_j2000_s`.
    pub fn new(from_j2000_s: f64, through_j2000_s: f64) -> Result<Self> {
        if !from_j2000_s.is_finite() || !through_j2000_s.is_finite() {
            return Err(Error::InvalidInput(
                "SP3 continuity window endpoints must be finite".to_string(),
            ));
        }
        if from_j2000_s > through_j2000_s {
            return Err(Error::InvalidInput(
                "SP3 continuity window start must not follow its end".to_string(),
            ));
        }
        Ok(Self {
            from_j2000_s,
            through_j2000_s,
        })
    }

    /// Inclusive first evaluation epoch, seconds since J2000.
    pub fn from_j2000_s(self) -> f64 {
        self.from_j2000_s
    }

    /// Inclusive last evaluation epoch, seconds since J2000.
    pub fn through_j2000_s(self) -> f64 {
        self.through_j2000_s
    }
}

/// Time reach of the SP3 position interpolator's sliding node stencil.
///
/// Construct this with [`StencilExtent::for_sp3`]. The extent is derived from
/// the product interval and the same 11-node constant used by the position
/// interpolator, rather than accepted as a caller-supplied duration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StencilExtent {
    before_s: f64,
    after_s: f64,
}

impl StencilExtent {
    /// Derive the interpolation reach for an SP3 product.
    ///
    /// Under the default interpolation policy, a parsed SP3 product selects 11
    /// consecutive epochs from the product's epoch axis whenever the satellite
    /// has valid orbit records at all 11 epochs, spans whole-product gaps in
    /// that axis, and extrapolates up to 900 s outside the retained product
    /// span. Beside a satellite outage, or under a non-default
    /// [`Sp3InterpolationOptions`] policy, the interpolator falls back to the
    /// satellite's own contiguous arc and serves queries up to one nominal
    /// spacing outside that arc.
    ///
    /// The reach reported here is the largest distance from a served query to a
    /// selected node in either direction (`before_s` behind the query,
    /// `after_s` ahead of it) across every satellite under the product's active
    /// rule, with a floor of eleven header intervals when no satellite serves a
    /// stencil. Across an interior whole-product gap the reach is wider than
    /// eleven nominal spacings and can be asymmetric because the 11-node pivot
    /// is the last epoch strictly before the query. Understating the reach errs
    /// in the unsafe direction: a window-scoped verdict such as
    /// [`ContinuityReport::verdict_for_window`] would accept a window whose
    /// interpolation selects a node the defect sits on.
    ///
    /// A non-finite or non-positive declared interval is rejected. The interval
    /// is used here only as a length for the reach floor, not as a grid step,
    /// so it need not be a whole number of ticks.
    pub fn for_sp3(sp3: &Sp3) -> Result<Self> {
        let interval_s = sp3.header.epoch_interval_s;
        if !interval_s.is_finite() || interval_s <= 0.0 {
            return Err(Error::InvalidInput(
                "SP3 stencil extent requires a positive finite epoch interval".to_string(),
            ));
        }
        if !sp3
            .epochs_j2000_seconds()
            .first()
            .is_some_and(|epoch| epoch.is_finite())
        {
            return Err(Error::InvalidInput(
                "SP3 stencil extent requires at least one representable epoch".to_string(),
            ));
        }

        let floor_s = NEVILLE_POINTS as f64 * interval_s;
        let mut before_s = floor_s;
        let mut after_s = floor_s;

        let Ok(grid) = ProductNodeGrid::from_sp3(sp3) else {
            return Ok(Self { before_s, after_s });
        };

        let m = grid.product_epochs.len();
        if grid.use_product_window {
            let mut window_used = vec![false; m - NEVILLE_POINTS + 1];
            for slots in grid.sat_slots.values() {
                if slots.len() >= NEVILLE_POINTS {
                    for i in 0..=slots.len() - NEVILLE_POINTS {
                        if slots[i + NEVILLE_POINTS - 1] == slots[i] + NEVILLE_POINTS - 1 {
                            window_used[slots[i]] = true;
                        }
                    }
                }
            }
            for before in 0..m - 1 {
                let start = before
                    .saturating_sub(NEVILLE_POINTS / 2)
                    .min(m - NEVILLE_POINTS);
                if !window_used[start] {
                    continue;
                }
                let first_node = grid.product_epochs[start].0;
                let last_node = grid.product_epochs[start + NEVILLE_POINTS - 1].0;
                let first_pub = grid.product_epochs[start].1;
                let last_pub = grid.product_epochs[start + NEVILLE_POINTS - 1].1;
                let reach_before = if before == m - 2 {
                    (grid.product_epochs[m - 1].0.seconds_since(first_node) + MAX_EXTRAPOLATION_S)
                        .max((grid.product_epochs[m - 1].1 + MAX_EXTRAPOLATION_S) - first_pub)
                } else {
                    grid.product_epochs[before + 1]
                        .0
                        .seconds_since(first_node)
                        .max(grid.product_epochs[before + 1].1 - first_pub)
                };
                let reach_after = if before == 0 {
                    (last_node.seconds_since(grid.product_epochs[0].0) + MAX_EXTRAPOLATION_S)
                        .max(last_pub - (grid.product_epochs[0].1 - MAX_EXTRAPOLATION_S))
                } else {
                    last_node
                        .seconds_since(grid.product_epochs[before].0)
                        .max(last_pub - grid.product_epochs[before].1)
                };
                before_s = before_s.max(reach_before);
                after_s = after_s.max(reach_after);
            }
        }

        if let Some(&(origin, _)) = grid.product_epochs.first() {
            let gap_threshold_factor = sp3.interpolation.gap_threshold_factor();
            for slots in grid.sat_slots.values() {
                // Satellites present at every product epoch never fall through
                // from the default product-epoch stencil to the per-satellite arc.
                if grid.use_product_window && slots.len() == m {
                    continue;
                }
                let sat_times: Vec<f64> = slots
                    .iter()
                    .map(|&slot| grid.product_epochs[slot].0.seconds_since(origin))
                    .collect();
                if let Some(reach) = selectable_reach_s(&sat_times, gap_threshold_factor) {
                    before_s = before_s.max(reach);
                    after_s = after_s.max(reach);
                }
                let sat_pub_times: Vec<f64> = slots
                    .iter()
                    .map(|&slot| grid.product_epochs[slot].1)
                    .collect();
                if let Some(reach) = selectable_reach_s(&sat_pub_times, gap_threshold_factor) {
                    before_s = before_s.max(reach);
                    after_s = after_s.max(reach);
                }
            }
        }

        Ok(Self { before_s, after_s })
    }

    /// Reach before an evaluated epoch, seconds.
    ///
    /// The farthest a selected node can sit behind a served query under the
    /// product's active interpolation rule.
    pub fn before_s(self) -> f64 {
        self.before_s
    }

    /// Reach after an evaluated epoch, seconds.
    ///
    /// The farthest a selected node can sit ahead of a served query under the
    /// product's active interpolation rule.
    pub fn after_s(self) -> f64 {
        self.after_s
    }

    /// Time span that can contain a node selected for any query in `window`.
    ///
    /// Measured from the window bounds themselves. An earlier version snapped
    /// each bound to the header grid first; on the upper side that snap moved
    /// the bound earlier and let a selected node fall outside it.
    fn influence_bounds(self, window: EpochWindow) -> (f64, f64) {
        (
            window.from_j2000_s - self.before_s,
            window.through_j2000_s + self.after_s,
        )
    }
}

/// Product epoch axis and per-satellite valid orbit slots shared by
/// [`StencilExtent`] and [`InterpolationNodes`].
#[derive(Debug, Clone, PartialEq)]
struct ProductNodeGrid {
    time_scale: crate::astro::time::model::TimeScale,
    /// `(eval_epoch, public_j2000_s)` for each retained product epoch.
    product_epochs: Vec<(RtklibEpoch, f64)>,
    /// Sorted indices into `product_epochs` where the satellite has a valid
    /// default-path orbit node.
    sat_slots: BTreeMap<GnssSatelliteId, Vec<usize>>,
    use_product_window: bool,
}

impl ProductNodeGrid {
    fn from_sp3(sp3: &Sp3) -> Result<Self> {
        let epochs = sp3.product_epochs()?;
        let mut product_epochs = Vec::with_capacity(epochs.len());
        let mut sat_slots: BTreeMap<GnssSatelliteId, Vec<usize>> = BTreeMap::new();
        for &(eval_epoch, raw_idx) in epochs.iter() {
            let Some(public_s) = sp3
                .epochs
                .get(raw_idx)
                .and_then(|instant| sp3_epoch_j2000_seconds(sp3, raw_idx, instant))
            else {
                continue;
            };
            let slot = product_epochs.len();
            product_epochs.push((eval_epoch, public_s));
            let Some(nodes_at_epoch) = sp3.interp_raw.get(raw_idx) else {
                continue;
            };
            for &sat in nodes_at_epoch.keys() {
                if sp3.orbit_node(raw_idx, sat, false).is_some() {
                    sat_slots.entry(sat).or_default().push(slot);
                }
            }
        }
        let use_product_window = sp3.interpolation == Sp3InterpolationOptions::DEFAULT
            && product_epochs.len() >= NEVILLE_POINTS;
        Ok(Self {
            time_scale: sp3.header.time_scale,
            product_epochs,
            sat_slots,
            use_product_window,
        })
    }
}

/// Each satellite's position nodes in a product, for asking exactly which of
/// them an evaluation window's interpolations select.
///
/// [`StencilExtent`] bounds that reach by the widest window the product can
/// select, which is safe but wide: near an edge or across a whole-product gap
/// a query reaches farther than in a uniform interior, so the bound reaches
/// that far from every query in every window. This answers exactly, by applying
/// the parsed SP3 position interpolator's own serving and node-selection rule
/// (including product-epoch windowing across whole-product gaps, 900 s
/// extrapolation under the default policy, and per-satellite outage fallback).
/// Merge continuity verdicts
/// ([`super::combine::MergeContinuityReport::verdict_for_window`]) use it.
#[derive(Debug, Clone, PartialEq)]
pub struct InterpolationNodes {
    grid: ProductNodeGrid,
    gap_threshold_factor: f64,
}

impl InterpolationNodes {
    /// The position node series of every satellite in `sp3`, read under the
    /// product's own interpolation options, as its interpolator reads them.
    pub fn for_sp3(sp3: &Sp3) -> Self {
        let grid = ProductNodeGrid::from_sp3(sp3).unwrap_or_else(|_| ProductNodeGrid {
            time_scale: sp3.header.time_scale,
            product_epochs: Vec::new(),
            sat_slots: BTreeMap::new(),
            use_product_window: false,
        });
        Self {
            grid,
            gap_threshold_factor: sp3.interpolation.gap_threshold_factor(),
        }
    }

    /// Epochs of the nodes that some position query of `sat` in `window`
    /// selects, ascending and seconds since J2000; empty when no query in the
    /// window is served for it.
    ///
    /// The selection changes only where a query crosses a product epoch, a
    /// product extrapolation boundary (900 s under the default policy), or one
    /// satellite nominal spacing either side of a satellite node for outage or
    /// custom-policy fallback. The rule is evaluated at each such point inside
    /// the window, at the window's ends, and between each consecutive pair of
    /// them, which covers every query.
    pub fn selected_nodes(&self, sat: GnssSatelliteId, window: EpochWindow) -> Vec<f64> {
        let Some(sat_slots) = self.grid.sat_slots.get(&sat) else {
            return Vec::new();
        };
        if sat_slots.is_empty() || self.grid.product_epochs.is_empty() {
            return Vec::new();
        }
        let m = self.grid.product_epochs.len();
        let (from, through) = (window.from_j2000_s(), window.through_j2000_s());
        let mut points = vec![from, through];
        let mut push_in_window = |point: f64| {
            if point > from && point < through {
                points.push(point);
            }
        };

        if self.grid.use_product_window {
            let first_pub = self.grid.product_epochs[0].1;
            let last_pub = self.grid.product_epochs[m - 1].1;
            push_in_window(first_pub - MAX_EXTRAPOLATION_S);
            push_in_window(last_pub + MAX_EXTRAPOLATION_S);
            if super::rtklib::uses_civil_leap_labels(self.grid.time_scale) {
                for delta in [-1.0, 1.0] {
                    push_in_window(first_pub - MAX_EXTRAPOLATION_S + delta);
                    push_in_window(last_pub + MAX_EXTRAPOLATION_S + delta);
                }
            }
            for &(_, public_s) in &self.grid.product_epochs {
                push_in_window(public_s);
            }
        }

        if !self.grid.use_product_window || sat_slots.len() < m {
            let nominal = sat_slots
                .windows(2)
                .map(|pair| {
                    self.grid.product_epochs[pair[1]]
                        .0
                        .seconds_since(self.grid.product_epochs[pair[0]].0)
                })
                .filter(|&spacing| spacing > 0.0)
                .fold(f64::INFINITY, f64::min);
            if nominal.is_finite() {
                for &slot in sat_slots {
                    let node = self.grid.product_epochs[slot].1;
                    push_in_window(node - nominal);
                    push_in_window(node);
                    push_in_window(node + nominal);
                }
            }
        }

        points.sort_by(f64::total_cmp);
        points.dedup();
        let midpoints: Vec<f64> = points
            .windows(2)
            .map(|pair| pair[0] + (pair[1] - pair[0]) / 2.0)
            .collect();

        let mut selected: BTreeSet<usize> = BTreeSet::new();
        for query in points.into_iter().chain(midpoints) {
            self.collect_selected_slots(sat_slots, query, &mut selected);
        }
        selected
            .into_iter()
            .map(|slot| self.grid.product_epochs[slot].1)
            .collect()
    }

    fn collect_selected_slots(
        &self,
        sat_slots: &[usize],
        query_s: f64,
        selected: &mut BTreeSet<usize>,
    ) {
        let Some(raw_epoch) = RtklibEpoch::from_binary_seconds(query_s) else {
            return;
        };
        let eval_epoch =
            super::rtklib::continuous_civil_epoch(self.grid.time_scale, raw_epoch, false);
        let m = self.grid.product_epochs.len();

        if self.grid.use_product_window {
            if eval_epoch.seconds_since(self.grid.product_epochs[0].0) < -MAX_EXTRAPOLATION_S
                || eval_epoch.seconds_since(self.grid.product_epochs[m - 1].0) > MAX_EXTRAPOLATION_S
            {
                return;
            }
            let before = before_epoch_by(m, |i| self.grid.product_epochs[i].0, eval_epoch);
            let start = before
                .saturating_sub(NEVILLE_POINTS / 2)
                .min(m - NEVILLE_POINTS);
            let complete = sat_slots.binary_search(&start).ok().is_some_and(|pos| {
                pos + NEVILLE_POINTS <= sat_slots.len()
                    && sat_slots[pos + NEVILLE_POINTS - 1] == start + NEVILLE_POINTS - 1
            });
            if complete {
                selected.extend(start..start + NEVILLE_POINTS);
                return;
            }
        }

        if let Ok(window) =
            select_position_nodes(sat_slots.len(), 0.0, self.gap_threshold_factor, |i| {
                self.grid.product_epochs[sat_slots[i]]
                    .0
                    .seconds_since(eval_epoch)
            })
        {
            selected.extend(sat_slots[window].iter().copied());
        }
    }
}

/// Window-scoped continuity decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowContinuityDecision {
    /// No recorded finding can enter an interpolation stencil for the window.
    Accept,
    /// At least one recorded finding can enter an interpolation stencil.
    Refuse,
}

/// A window-scoped decision that retains both influencing and global findings.
///
/// `all_defects` remains available for logging findings the caller accepted
/// around. Merge reports additionally populate `influencing_splices` and
/// `all_splices` through their own verdict helper.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowContinuityVerdict<'a> {
    /// Accept or refuse the requested evaluation window.
    pub decision: WindowContinuityDecision,
    /// Defects whose time support intersects a stencil used by the window.
    pub influencing_defects: Vec<&'a ContinuityDefect>,
    /// Contributor-changing violations influencing the window.
    pub influencing_splices: Vec<&'a super::combine::MergeContinuityViolation>,
    /// Every defect in the underlying continuity report.
    pub all_defects: &'a [ContinuityDefect],
    /// Every contributor-changing violation in the merge report.
    pub all_splices: Vec<&'a super::combine::MergeContinuityViolation>,
}

impl WindowContinuityVerdict<'_> {
    /// Whether the requested window is accepted.
    pub fn accepted(&self) -> bool {
        self.decision == WindowContinuityDecision::Accept
    }
}

/// Orbit class supplying a physical earth-fixed displacement bound.
///
/// Each bound is `sqrt(mu / a_min) + omega_earth * r_max`, the inertial speed at
/// the class's tightest published semi-major axis plus the largest possible
/// earth-rotation transport term at its widest radius. That sum is a true upper
/// bound on earth-fixed speed for any geometry in the class, so the gate cannot
/// false-positive on physically real data. It is correspondingly loose - see the
/// module docs for why that is the correct trade for this check and where the
/// sensitivity actually comes from.
///
/// Bounds are constants of the orbit class. None of them is derived from the
/// series being validated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitClass {
    /// GNSS MEO: GLONASS (a ~ 25 510 km) through Galileo (a ~ 29 600 km),
    /// covering GPS, BeiDou MEO, NavIC MEO, and QZSS's MEO-like arcs.
    MeoGnss,
    /// Geostationary and inclined-geosynchronous (a ~ 42 164 km), including
    /// BeiDou GEO/IGSO and QZSS.
    Geosynchronous,
    /// Low earth orbit from a ~ 6 678 km (300 km altitude) upward.
    Leo,
}

impl OrbitClass {
    /// Tightest published semi-major axis for the class, meters.
    const fn min_semi_major_axis_m(self) -> f64 {
        match self {
            Self::MeoGnss => 25_510_000.0,
            Self::Geosynchronous => 42_164_000.0,
            Self::Leo => 6_678_000.0,
        }
    }

    /// Widest radius for the class, meters, for the earth-rotation term.
    const fn max_radius_m(self) -> f64 {
        match self {
            Self::MeoGnss => 29_600_000.0,
            Self::Geosynchronous => 42_164_000.0,
            Self::Leo => 8_378_000.0,
        }
    }

    /// Physical earth-fixed speed bound for the class, meters per second.
    pub fn max_earth_fixed_speed_m_s(self) -> f64 {
        let mu_m3_s2 = MU_EARTH * KM_TO_M * KM_TO_M * KM_TO_M;
        (mu_m3_s2 / self.min_semi_major_axis_m()).sqrt() + OMEGA_E_DOT_RAD_S * self.max_radius_m()
    }
}

/// Which checks to run, and with what bounds.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ContinuityOptions {
    /// Earth-fixed speed bound for the adjacent-pair gate. `None` disables the
    /// gate.
    pub speed_bound: Option<SpeedBound>,
    /// Hold-out interpolation residual tolerance in meters. `None` disables the
    /// residual check.
    ///
    /// This is the sensitive check. A tolerance well above the interpolator's own
    /// error at the product's sampling and well below the smallest splice worth
    /// reporting is the useful range. The default of
    /// [`ContinuityOptions::for_orbit_class`], 1.0 m, is above that error at 300 s
    /// for the GNSS orbits measured, and at 900 s in the middle of a run of
    /// near-circular orbits. It is not at 900 s at the ends of a run, where the
    /// error of a GPS orbit reaches metres, nor at 1800 s: see the "Size of the
    /// residual" section of the module and [`ContinuityOptions::orbit_residual_tolerance`].
    ///
    /// The first or last sample of a run beside a gap can be judged from an
    /// extrapolation, which misses an unperturbed orbit by up to 1.3 m at 300 s and
    /// 500 m at 900 s. Setting [`ContinuityOptions::orbit_residual_tolerance`]
    /// skips it.
    pub residual_tolerance_m: Option<f64>,
    /// A tolerance that follows the interpolation error of each prediction, for
    /// the satellites it holds orbit limits for. Default `None`.
    ///
    /// It takes the place of [`ContinuityOptions::residual_tolerance_m`] for those
    /// satellites. The others keep that flat tolerance, and when it is `None`
    /// their samples are counted in [`ContinuityReport::residuals_skipped`].
    ///
    /// While it is set, a sample outside the nodes of its prediction, as the first
    /// or last sample of a run beside a gap can be, is skipped and counted for
    /// every satellite, also for one judged with the flat tolerance.
    pub orbit_residual_tolerance: Option<OrbitResidualTolerance>,
    /// How the hold-out replay reads the retained node series.
    ///
    /// Nothing sets this from a product: [`check_continuity`] sees samples,
    /// not the product they came from, so it defaults to the default policy
    /// however the product was configured. A product read with a non-default
    /// gap threshold is checked under that threshold only if the caller
    /// copies `product.interpolation_options()` here; otherwise the replay
    /// splits runs at 1.5 nominal spacings while the interpolator in use
    /// does not, and the two disagree about which nodes a prediction uses.
    pub interpolation: Sp3InterpolationOptions,
}

/// Nodes of one hold-out prediction, and the order of the derivative its error
/// depends on.
const PREDICTION_NODES: usize = NEVILLE_POINTS;
/// `11!`, exact.
const PREDICTION_NODES_FACTORIAL: f64 = 39_916_800.0;
const _: () = assert!(PREDICTION_NODES == 11);

/// Limits of a satellite's orbit, as the caller knows them from another source
/// than the samples under test: an interface document, an almanac, or a
/// constellation's published design with a margin.
///
/// The interpolation error falls with the semi-major axis and grows with the
/// eccentricity, so the smallest axis and the largest eccentricity bound it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct OrbitLimits {
    /// Smallest semi-major axis, meters. Positive.
    pub min_semi_major_axis_m: f64,
    /// Largest eccentricity, at least zero and below one.
    ///
    /// The bound is that of a Kepler orbit. The short-period terms of the Earth's
    /// flattening add to the error about what an eccentricity of 0.002 does at a
    /// GNSS MEO, so a limit of 0.005 or more covers them for an orbit that is
    /// nearly circular; a limit of zero does not.
    pub max_eccentricity: f64,
}

impl OrbitLimits {
    /// Limits from the smallest semi-major axis in meters and the largest
    /// eccentricity.
    pub fn new(
        min_semi_major_axis_m: f64,
        max_eccentricity: f64,
    ) -> core::result::Result<Self, ContinuityOptionsError> {
        let limits = Self {
            min_semi_major_axis_m,
            max_eccentricity,
        };
        limits.validate()?;
        Ok(limits)
    }

    fn validate(&self) -> core::result::Result<(), ContinuityOptionsError> {
        let (axis, eccentricity) = (self.min_semi_major_axis_m, self.max_eccentricity);
        checked_bound("min_semi_major_axis_m", axis)?;
        checked_range("min_semi_major_axis_m", axis, axis > 0.0)?;
        checked_bound("max_eccentricity", eccentricity)?;
        checked_range("max_eccentricity", eccentricity, eccentricity < 1.0)
    }

    /// Bound on the 3D error, in meters, of the polynomial through the eleven
    /// `nodes` at `query`, for a Kepler orbit within these limits.
    ///
    /// The nodes are turned into the Earth-fixed axes of the query epoch before
    /// they are interpolated, which is an inertial frame, so the polynomial
    /// follows the inertial orbit `r(t)`. The component of its error along any
    /// fixed unit vector `u` is `(u . r)^(11)(s) / 11! * prod (t - t_i)` for some
    /// `s` between the nodes and the query. With `u` along the error,
    ///
    /// `|error| <= max |r^(11)| / 11! * prod |t - t_i|`.
    ///
    /// With `M` the mean anomaly, `n` the mean motion and `J_k` Bessel's
    /// functions, the Fourier series of the ellipse has the harmonics
    ///
    /// `x_k = 2/k J_k'(k e) cos kM`, `y_k = sqrt(1 - e^2) 2/(k e) J_k(k e) sin kM`
    ///
    /// in units of `a`. For `0 < z <= k`, `z J_k'(z) = k J_k(z) - z J_{k+1}(z)`
    /// with both functions positive, so `J_k'(k e) <= J_k(k e) / e` and both
    /// amplitudes are at most `2/(k e) J_k(k e)`. A harmonic with amplitudes
    /// `X cos`, `Y sin` is nowhere longer than the larger one, hence
    ///
    /// `max |r^(11)| <= a n^11 F(e)`, `F(e) = sum_k k^11 2/(k e) J_k(k e)`.
    ///
    /// The eccentric anomaly is `E = M + sum_k 2/k J_k(k e) sin kM`, so `e F(e)`
    /// is `|d^11 E / dM^11|` at `M = 0`. Reverting `M = E - e sin E` there gives
    /// the closed form
    ///
    /// `F(e) = (1 + 1008 e + 50166 e^2 + 457200 e^3 + 893025 e^4) / (1 - e)^16`.
    ///
    /// `F` grows with `e`, and `a n^11 = GM^(11/2) a^(-31/2)` falls with `a`. The
    /// `y` component at perigee reaches `sqrt(1 - e^2) F(e)`, so the bound on the
    /// derivative is no more than `1 / sqrt(1 - e^2)` above its maximum.
    ///
    /// Every term is positive. Fewer than a hundred operations, each within
    /// `2^-53` of its result, leave a relative error below `2e-14`, which the
    /// last factor covers.
    fn interpolation_error_bound_m(&self, nodes: &[f64], query: f64) -> f64 {
        let e = self.max_eccentricity;
        let a = self.min_semi_major_axis_m;
        let mu_m3_s2 = MU_EARTH * KM_TO_M * KM_TO_M * KM_TO_M;
        let mean_motion_rad_s = (mu_m3_s2 / a / a / a).sqrt();
        let numerator = 1.0 + e * (1_008.0 + e * (50_166.0 + e * (457_200.0 + e * 893_025.0)));
        let square = (1.0 - e) * (1.0 - e);
        let fourth = square * square;
        let eighth = fourth * fourth;
        let largest_derivative = a * (numerator / (eighth * eighth));
        let turned: f64 = nodes
            .iter()
            .map(|node| mean_motion_rad_s * (query - node).abs())
            .product();
        largest_derivative * turned / PREDICTION_NODES_FACTORIAL * (1.0 + 1.0e-13)
    }
}

/// Hold-out tolerance that follows the interpolation error of each prediction:
/// `base_m + bound_factor * bound`.
///
/// `bound` is the largest error a Kepler orbit within the satellite's
/// [`OrbitLimits`] can leave at the held-out epoch, given the epochs of the
/// eleven nodes the prediction used. It grows with the eleventh power of the
/// spacing and towards the ends of a run. Nothing in it is taken from the
/// positions under test.
///
/// A sample whose tolerance is above `maximum_m` is not judged. It is counted
/// in [`ContinuityReport::residuals_skipped`], [`untested_continuity_samples`]
/// names it with that tolerance, and it is a
/// [`ContinuityDefect::UnusableSample`] with the reason
/// [`UnusableSampleReason::ToleranceAboveMaximum`]: the series is not
/// [attested](ContinuityReport::attested), and a window that rests on the sample
/// is refused. With the default constants and an eccentricity limit of 0.03 that
/// holds for the first and last samples of a GPS run at 900 s.
///
/// A window verdict covers every satellite of the series or product. One
/// satellite without a sample that can be judged therefore refuses every window:
/// Galileo E14 or E18 at 900 s with a limit of 0.17, and most satellites at
/// 1800 s. Check such satellites apart from the others, or set a larger
/// `maximum_m`. It is only a limit: the samples it adds are judged with the wider
/// tolerance they need, and the tolerance of the others stays as it is.
///
/// The defaults were chosen on GNSS products of 1996 to 2026 and then tried on
/// products of nine other dates, 2020 to 2026, with eccentricity limits for whole
/// systems (GPS 0.03, GLONASS and BeiDou MEO 0.01, Galileo 0.005, geosynchronous
/// BeiDou 0.015, QZSS 0.09, and 0.17 for Galileo E14 and E18). At 300, 600 and
/// 900 s they flagged only discontinuities that the products contain, and found
/// every step of 1 m that lies more than ten samples from the ends of a run, except for E14 and
/// E18 at 600 s and more. With 0.1 m for `base_m` they flagged some unperturbed
/// Galileo samples; with a factor of 2 they missed nearly every 1 m step in a
/// GPS orbit at 900 s. At 1800 s most samples are not judged.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OrbitResidualTolerance {
    /// Tolerance on top of the interpolation error, meters: noise of the
    /// product and rounding of its records. Default 0.2 m.
    pub base_m: f64,
    /// Factor on the interpolation error bound. Default 1.
    pub bound_factor: f64,
    /// Largest tolerance a sample is judged with, meters. Default 1 m. At least
    /// `base_m`.
    pub maximum_m: f64,
    /// Orbit limits of every satellite of a system.
    pub systems: BTreeMap<GnssSystem, OrbitLimits>,
    /// Orbit limits of single satellites, used before those of their system.
    pub satellites: BTreeMap<GnssSatelliteId, OrbitLimits>,
}

impl Default for OrbitResidualTolerance {
    fn default() -> Self {
        Self {
            base_m: 0.2,
            bound_factor: 1.0,
            maximum_m: 1.0,
            systems: BTreeMap::new(),
            satellites: BTreeMap::new(),
        }
    }
}

impl OrbitResidualTolerance {
    /// The default constants, and limits for no satellite.
    pub fn new() -> Self {
        Self::default()
    }

    /// The same tolerance with `limits` for every satellite of `system`.
    #[must_use]
    pub fn with_system(mut self, system: GnssSystem, limits: OrbitLimits) -> Self {
        self.systems.insert(system, limits);
        self
    }

    /// The same tolerance with `limits` for `satellite`, before those of its
    /// system.
    #[must_use]
    pub fn with_satellite(mut self, satellite: GnssSatelliteId, limits: OrbitLimits) -> Self {
        self.satellites.insert(satellite, limits);
        self
    }

    fn validate(&self) -> core::result::Result<(), ContinuityOptionsError> {
        checked_bound("base_m", self.base_m)?;
        checked_bound("bound_factor", self.bound_factor)?;
        checked_bound("maximum_m", self.maximum_m)?;
        checked_range("maximum_m", self.maximum_m, self.maximum_m >= self.base_m)?;
        self.systems
            .values()
            .chain(self.satellites.values())
            .try_for_each(OrbitLimits::validate)
    }

    fn limits(&self, sat: GnssSatelliteId) -> Option<&OrbitLimits> {
        self.satellites
            .get(&sat)
            .or_else(|| self.systems.get(&sat.system))
    }
}

/// Source of the adjacent-pair speed bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpeedBound {
    /// Derive the bound from the orbit class.
    OrbitClass(OrbitClass),
    /// An explicit caller-supplied earth-fixed bound, meters per second.
    ExplicitMaxSpeed(f64),
}

/// Why a [`ContinuityOptions`] bound is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContinuityOptionRejection {
    /// The bound is NaN or an infinity. No implied speed or residual exceeds
    /// it, so the check would find nothing and attest a series it never
    /// tested.
    NotFinite,
    /// The bound is below zero. A speed or a distance bound is a magnitude,
    /// and every sample would exceed a negative one.
    Negative,
    /// The value is outside the range its field states: a semi-major axis of
    /// zero, an eccentricity of one or more, or a largest tolerance below
    /// [`OrbitResidualTolerance::base_m`].
    OutOfRange,
}

impl fmt::Display for ContinuityOptionRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFinite => write!(f, "it is not finite"),
            Self::Negative => write!(f, "it is negative"),
            Self::OutOfRange => write!(f, "it is outside the range of the field"),
        }
    }
}

/// A [`ContinuityOptions`] bound refused: the field that held it, the value as
/// supplied, and why.
///
/// A bound must be a finite number at least zero. `None` is how a check is
/// disabled; a NaN or infinite bound is not.
#[derive(Debug, Clone, Copy)]
pub struct ContinuityOptionsError {
    /// The field that held the value: `"speed_bound"` for
    /// [`SpeedBound::ExplicitMaxSpeed`], `"residual_tolerance_m"`, or the name of
    /// a field of [`OrbitResidualTolerance`] or [`OrbitLimits`].
    pub field: &'static str,
    /// The value as supplied.
    pub value: f64,
    /// Why it is refused.
    pub reason: ContinuityOptionRejection,
}

/// Values compare by their bits, so a refused NaN equals itself and the error
/// can sit in `Eq` error enums.
impl PartialEq for ContinuityOptionsError {
    fn eq(&self, other: &Self) -> bool {
        self.field == other.field
            && self.value.to_bits() == other.value.to_bits()
            && self.reason == other.reason
    }
}

impl Eq for ContinuityOptionsError {}

impl fmt::Display for ContinuityOptionsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "continuity {} {} is refused: {}",
            self.field, self.value, self.reason
        )
    }
}

impl std::error::Error for ContinuityOptionsError {}

/// The continuity bound rule: a finite number at least zero.
fn checked_bound(
    field: &'static str,
    value: f64,
) -> core::result::Result<(), ContinuityOptionsError> {
    let reason = if !value.is_finite() {
        ContinuityOptionRejection::NotFinite
    } else if value < 0.0 {
        ContinuityOptionRejection::Negative
    } else {
        return Ok(());
    };
    Err(ContinuityOptionsError {
        field,
        value,
        reason,
    })
}

fn checked_range(
    field: &'static str,
    value: f64,
    in_range: bool,
) -> core::result::Result<(), ContinuityOptionsError> {
    if in_range {
        return Ok(());
    }
    Err(ContinuityOptionsError {
        field,
        value,
        reason: ContinuityOptionRejection::OutOfRange,
    })
}

impl SpeedBound {
    fn value_m_s(self) -> f64 {
        match self {
            Self::OrbitClass(class) => class.max_earth_fixed_speed_m_s(),
            Self::ExplicitMaxSpeed(bound) => bound,
        }
    }
}

impl ContinuityOptions {
    /// Build continuity settings from the optional speed and residual checks.
    ///
    /// `None` disables the corresponding check; assign `Some` bounds when the
    /// check is required. An explicit speed bound or a residual tolerance that
    /// is not a finite number at least zero is refused
    /// ([`ContinuityOptions::validate`]).
    pub fn new(
        speed_bound: Option<SpeedBound>,
        residual_tolerance_m: Option<f64>,
    ) -> core::result::Result<Self, ContinuityOptionsError> {
        let options = Self {
            speed_bound,
            residual_tolerance_m,
            orbit_residual_tolerance: None,
            interpolation: Sp3InterpolationOptions::DEFAULT,
        };
        options.validate()?;
        Ok(options)
    }

    /// Check every bound these options hold: an explicit speed bound and the
    /// residual tolerance must each be a finite number at least zero, and an
    /// [`OrbitResidualTolerance`] must hold values within the range its fields
    /// state.
    ///
    /// The fields are public, so a value set after construction is checked
    /// again wherever the options are used: [`check_continuity`] and a merge
    /// with [`MergeOptions::verify_continuity`](crate::ephemeris::MergeOptions::verify_continuity)
    /// refuse options this refuses. A class-derived bound is always finite, and
    /// [`Sp3InterpolationOptions`] is validated when it is built.
    pub fn validate(&self) -> core::result::Result<(), ContinuityOptionsError> {
        if let Some(SpeedBound::ExplicitMaxSpeed(bound_m_s)) = self.speed_bound {
            checked_bound("speed_bound", bound_m_s)?;
        }
        if let Some(tolerance_m) = self.residual_tolerance_m {
            checked_bound("residual_tolerance_m", tolerance_m)?;
        }
        if let Some(tolerance) = &self.orbit_residual_tolerance {
            tolerance.validate()?;
        }
        Ok(())
    }

    /// Both checks, with the class bound and a 1 m residual tolerance.
    pub fn for_orbit_class(class: OrbitClass) -> Self {
        Self {
            speed_bound: Some(SpeedBound::OrbitClass(class)),
            residual_tolerance_m: Some(1.0),
            orbit_residual_tolerance: None,
            interpolation: Sp3InterpolationOptions::default(),
        }
    }

    /// The same settings, with `tolerance` for the satellites it holds orbit
    /// limits for.
    #[must_use]
    pub fn with_orbit_residual_tolerance(mut self, tolerance: OrbitResidualTolerance) -> Self {
        self.orbit_residual_tolerance = Some(tolerance);
        self
    }

    /// The same settings, with the hold-out replay reading node series under
    /// `interpolation`.
    #[must_use]
    pub fn with_interpolation_options(mut self, interpolation: Sp3InterpolationOptions) -> Self {
        self.interpolation = interpolation;
        self
    }
}

/// One continuity defect. Every variant names the satellite, and each locates
/// itself in time where it has an epoch.
#[derive(Debug, Clone, PartialEq)]
pub enum ContinuityDefect {
    /// Two or more samples share one epoch. Reported, never deduplicated: which
    /// record is authoritative is not this module's decision.
    DuplicateEpoch {
        /// The satellite.
        sat: GnssSatelliteId,
        /// The repeated epoch, seconds since J2000.
        epoch_j2000_s: f64,
        /// How many samples carried this epoch (>= 2).
        occurrences: usize,
    },
    /// A satellite carried a single usable sample, so no adjacent pair and no
    /// hold-out prediction exist. Not a pass.
    SingleSampleSeries {
        /// The satellite.
        sat: GnssSatelliteId,
    },
    /// A sample no check can use: its epoch names no finite J2000 second, or
    /// its position is not finite. It takes no part in any comparison, and its
    /// neighbours are compared across the hole it leaves, so it is reported
    /// rather than dropped. Not a pass, even when every sample of a satellite
    /// is unusable.
    ///
    /// Also a sample the hold-out residual check alone could not judge, with the
    /// reason [`UnusableSampleReason::ToleranceAboveMaximum`]. The other checks and
    /// predictions use that sample.
    UnusableSample {
        /// The satellite.
        sat: GnssSatelliteId,
        /// Index of the sample in the slice given to [`check_continuity`].
        sample_index: usize,
        /// The sample's epoch, seconds since J2000, when it names one.
        epoch_j2000_s: Option<f64>,
        /// Why no check can use it.
        reason: UnusableSampleReason,
    },
    /// An adjacent pair implies an earth-fixed speed above the physical bound.
    SpeedBound {
        /// The satellite.
        sat: GnssSatelliteId,
        /// Earlier epoch of the pair, seconds since J2000.
        from_j2000_s: f64,
        /// Later epoch of the pair, seconds since J2000.
        to_j2000_s: f64,
        /// Elapsed interval, seconds. Strictly positive by construction.
        interval_s: f64,
        /// 3D chord displacement over the interval, meters.
        displacement_m: f64,
        /// Implied earth-fixed chord speed, meters per second.
        implied_speed_m_s: f64,
        /// The bound it exceeded, meters per second.
        bound_m_s: f64,
    },
    /// A sample disagrees with the arc its neighbours describe. This is the
    /// splice detector: `preceding_j2000_s` and `epoch_j2000_s` bracket the
    /// offending pair, and `node_epochs_j2000_s` names every node the
    /// prediction was formed from.
    HoldOutResidual {
        /// The satellite.
        sat: GnssSatelliteId,
        /// Epoch of the held-out sample, seconds since J2000.
        epoch_j2000_s: f64,
        /// Epoch of the preceding sample, seconds since J2000 - the other side
        /// of the offending pair.
        preceding_j2000_s: f64,
        /// 3D distance between the stored record and the value predicted from
        /// its neighbours, meters.
        residual_m: f64,
        /// The tolerance it exceeded, meters.
        tolerance_m: f64,
        /// Epochs of the retained nodes the prediction used, seconds since
        /// J2000, ascending.
        ///
        /// The replay keeps every other sample, so these sit on twice the
        /// product spacing, and near a run end the window slides inward to the
        /// run's last eleven retained nodes, twenty product spacings long. A
        /// residual can therefore come from a node far from the bracketing
        /// pair, and these are the records it rests on besides the held-out
        /// sample itself. They are selected by the same rule the position
        /// interpolator applies.
        node_epochs_j2000_s: Vec<f64>,
    },
}

impl ContinuityDefect {
    /// The satellite this defect concerns.
    pub fn satellite(&self) -> GnssSatelliteId {
        match self {
            Self::DuplicateEpoch { sat, .. }
            | Self::SingleSampleSeries { sat }
            | Self::UnusableSample { sat, .. }
            | Self::SpeedBound { sat, .. }
            | Self::HoldOutResidual { sat, .. } => *sat,
        }
    }

    /// Whether this finding can enter any interpolation stencil used by the
    /// evaluation window.
    ///
    /// A hold-out residual is placed on its offending pair, the held-out sample
    /// and its predecessor. The nodes its prediction used stay in
    /// `node_epochs_j2000_s` for attribution, but a window whose stencil reaches
    /// only those nodes interpolates records the check did not find at fault,
    /// and is not refused for them.
    pub(super) fn influences(&self, window: EpochWindow, stencil: StencilExtent) -> bool {
        let (needed_from, needed_through) = stencil.influence_bounds(window);
        let support = match self {
            Self::DuplicateEpoch { epoch_j2000_s, .. } => Some((*epoch_j2000_s, *epoch_j2000_s)),
            Self::SingleSampleSeries { .. } => None,
            Self::UnusableSample { epoch_j2000_s, .. } => {
                epoch_j2000_s.map(|epoch_j2000_s| (epoch_j2000_s, epoch_j2000_s))
            }
            Self::SpeedBound {
                from_j2000_s,
                to_j2000_s,
                ..
            } => Some((from_j2000_s.min(*to_j2000_s), from_j2000_s.max(*to_j2000_s))),
            Self::HoldOutResidual {
                epoch_j2000_s,
                preceding_j2000_s,
                ..
            } => Some((
                epoch_j2000_s.min(*preceding_j2000_s),
                epoch_j2000_s.max(*preceding_j2000_s),
            )),
        };

        match support {
            Some((from, through)) => from <= needed_through && through >= needed_from,
            // A single-sample series, or a sample whose epoch names no second,
            // has no epoch. Querying the existing report must therefore treat
            // it conservatively rather than invent a location or hide an
            // unresolved input defect.
            None => true,
        }
    }
}

/// Why [`ContinuityDefect::UnusableSample`] took no part in a check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnusableSampleReason {
    /// The epoch names no finite second on the J2000 axis.
    EpochNotPlaced,
    /// A position coordinate is NaN or infinite.
    NonFinitePosition,
    /// The hold-out residual check could not judge the sample: its tolerance
    /// would exceed [`OrbitResidualTolerance::maximum_m`]. Only with
    /// [`ContinuityOptions::orbit_residual_tolerance`]. The sample is also counted
    /// in [`ContinuityReport::residuals_skipped`], and the other checks and the
    /// predictions of its neighbours use it.
    ToleranceAboveMaximum,
}

/// Which check produced a defect, for callers filtering a report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContinuityCheck {
    /// Input well-formedness: duplicate epochs, single-sample series,
    /// unusable samples.
    Input,
    /// The physical earth-fixed speed gate.
    SpeedBound,
    /// The hold-out interpolation residual check, including the samples it could
    /// not judge ([`UnusableSampleReason::ToleranceAboveMaximum`]).
    HoldOutResidual,
}

/// Why the hold-out residual check did not judge a sample.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum UntestedSampleReason {
    /// No prediction could be formed: too few samples, a run too short, or a
    /// coverage gap.
    NoPrediction,
    /// The sample lies before the first or after the last node of its
    /// prediction, as the first or last sample of a run can. The prediction is
    /// an extrapolation. Only with [`ContinuityOptions::orbit_residual_tolerance`];
    /// without it the sample is judged.
    OutsideNodes,
    /// The tolerance of [`OrbitResidualTolerance`] is above its largest value.
    ToleranceAboveMaximum {
        /// The tolerance the sample would have been judged with, meters.
        tolerance_m: f64,
    },
    /// [`OrbitResidualTolerance`] holds no limits for the satellite, and there
    /// is no flat tolerance.
    NoOrbitLimits,
}

/// A sample the hold-out residual check did not judge.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct UntestedContinuitySample {
    /// The satellite.
    pub sat: GnssSatelliteId,
    /// Epoch of the sample, seconds since J2000.
    pub epoch_j2000_s: f64,
    /// Why it was not judged.
    pub reason: UntestedSampleReason,
}

/// Result of a continuity check.
///
/// Absence of defects is the attestation; presence of defects is the structured
/// report. Both are the same type so a caller cannot accidentally handle only
/// one.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ContinuityReport {
    /// Every defect found, ordered by satellite then epoch.
    pub defects: Vec<ContinuityDefect>,
    /// Adjacent pairs the speed gate examined.
    pub pairs_checked: usize,
    /// Samples the hold-out residual check examined.
    pub residuals_checked: usize,
    /// Samples the residual check could not judge because the held-out
    /// neighbourhood was not interpolatable (a coverage gap, or too few
    /// neighbours) or, with [`ContinuityOptions::orbit_residual_tolerance`], for
    /// one of the other reasons in [`UntestedSampleReason`].
    /// Reported rather than silently dropped: a caller must be able
    /// to tell "checked and clean" from "not checked".
    /// [`untested_continuity_samples`] names each of them.
    pub residuals_skipped: usize,
}

impl ContinuityReport {
    /// The report with every epoch at the seconds it is reported at, from one
    /// with the epochs at their places on `axis`.
    pub(super) fn stated(mut self, axis: &ContinuityAxis) -> Self {
        for defect in &mut self.defects {
            match defect {
                ContinuityDefect::DuplicateEpoch { epoch_j2000_s, .. } => {
                    *epoch_j2000_s = axis.stated(*epoch_j2000_s);
                }
                ContinuityDefect::SingleSampleSeries { .. } => {}
                ContinuityDefect::UnusableSample { epoch_j2000_s, .. } => {
                    *epoch_j2000_s = epoch_j2000_s.map(|place| axis.stated(place));
                }
                ContinuityDefect::SpeedBound {
                    from_j2000_s,
                    to_j2000_s,
                    ..
                } => {
                    *from_j2000_s = axis.stated(*from_j2000_s);
                    *to_j2000_s = axis.stated(*to_j2000_s);
                }
                ContinuityDefect::HoldOutResidual {
                    epoch_j2000_s,
                    preceding_j2000_s,
                    node_epochs_j2000_s,
                    ..
                } => {
                    *epoch_j2000_s = axis.stated(*epoch_j2000_s);
                    *preceding_j2000_s = axis.stated(*preceding_j2000_s);
                    for node in node_epochs_j2000_s {
                        *node = axis.stated(*node);
                    }
                }
            }
        }
        self
    }

    /// Whether the series is attested continuous: no defects of any class.
    ///
    /// With [`ContinuityOptions::orbit_residual_tolerance`] a sample whose
    /// tolerance would exceed [`OrbitResidualTolerance::maximum_m`] is a defect
    /// ([`UnusableSampleReason::ToleranceAboveMaximum`]), so a series too coarse
    /// for the check is not attested. The other samples in
    /// [`Self::residuals_skipped`] do not enter: those without a prediction, those
    /// outside the nodes of their prediction, and those of a satellite without
    /// limits when there is no flat tolerance.
    pub fn attested(&self) -> bool {
        self.defects.is_empty()
    }

    /// Defects produced by one check.
    pub fn defects_from(&self, check: ContinuityCheck) -> impl Iterator<Item = &ContinuityDefect> {
        self.defects.iter().filter(move |defect| {
            let source = match defect {
                ContinuityDefect::UnusableSample {
                    reason: UnusableSampleReason::ToleranceAboveMaximum,
                    ..
                } => ContinuityCheck::HoldOutResidual,
                ContinuityDefect::DuplicateEpoch { .. }
                | ContinuityDefect::SingleSampleSeries { .. }
                | ContinuityDefect::UnusableSample { .. } => ContinuityCheck::Input,
                ContinuityDefect::SpeedBound { .. } => ContinuityCheck::SpeedBound,
                ContinuityDefect::HoldOutResidual { .. } => ContinuityCheck::HoldOutResidual,
            };
            source == check
        })
    }

    /// Findings that can influence evaluation in `window` through `stencil`.
    ///
    /// This filters the existing report. It does not rerun continuity checks or
    /// alter their defaults. A [`ContinuityDefect::SingleSampleSeries`] has no
    /// stored epoch, so it conservatively influences every window, as does a
    /// [`ContinuityDefect::UnusableSample`] whose epoch names no second.
    pub fn defects_influencing(
        &self,
        window: EpochWindow,
        stencil: StencilExtent,
    ) -> Vec<&ContinuityDefect> {
        self.defects
            .iter()
            .filter(|defect| defect.influences(window, stencil))
            .collect()
    }

    /// Decide whether recorded defects can influence an evaluation window.
    ///
    /// A sample left unjudged because its tolerance would exceed
    /// [`OrbitResidualTolerance::maximum_m`] is one of them: a window that can use
    /// it is refused. The other samples in [`Self::residuals_skipped`] do not enter,
    /// as for [`Self::attested`].
    ///
    /// The full report remains available in [`WindowContinuityVerdict::all_defects`]
    /// whether the result accepts or refuses the window.
    pub fn verdict_for_window(
        &self,
        window: EpochWindow,
        stencil: StencilExtent,
    ) -> WindowContinuityVerdict<'_> {
        let influencing_defects = self.defects_influencing(window, stencil);
        let decision = if influencing_defects.is_empty() {
            WindowContinuityDecision::Accept
        } else {
            WindowContinuityDecision::Refuse
        };
        WindowContinuityVerdict {
            decision,
            influencing_defects,
            influencing_splices: Vec::new(),
            all_defects: &self.defects,
            all_splices: Vec::new(),
        }
    }
}

/// One satellite's samples, sorted by epoch with duplicates already extracted.
///
/// Construction is the only way to obtain one, and construction sorts. After it,
/// `x` is strictly increasing, so every adjacent pair has a strictly positive
/// interval *by construction* - a zero or negative interval is unrepresentable
/// in the comparison path rather than checked for at each use.
struct OrderedSeries {
    /// Node epochs, seconds since J2000, strictly increasing.
    x: Vec<f64>,
    /// Node positions in file-native kilometres, matching the interpolation
    /// substrate's fit units.
    kx: Vec<f64>,
    ky: Vec<f64>,
    kz: Vec<f64>,
    /// Node positions in SI meters, for displacement arithmetic.
    pos_m: Vec<[f64; 3]>,
    /// Index of each node's sample in the slice given to the check.
    sample_index: Vec<usize>,
}

fn sp3_time_system_for_scale(scale: TimeScale) -> Option<Sp3TimeSystem> {
    match scale {
        TimeScale::Gpst => Some(Sp3TimeSystem::Gps),
        TimeScale::Glonasst => Some(Sp3TimeSystem::Glonass),
        TimeScale::Gst => Some(Sp3TimeSystem::Galileo),
        TimeScale::Tai => Some(Sp3TimeSystem::Tai),
        TimeScale::Utc => Some(Sp3TimeSystem::Utc),
        TimeScale::Qzsst => Some(Sp3TimeSystem::Qzss),
        TimeScale::Bdt => Some(Sp3TimeSystem::Beidou),
        _ => None,
    }
}

/// Seconds since J2000 of an instant on the unfloored SP3 product epoch axis.
///
/// An instant an SP3 epoch record states exactly is placed where [`Sp3::parse`]
/// places that record on [`Sp3::epochs_j2000_seconds`], preserving fractional
/// seconds without split-Julian drift. Any other finite instant uses
/// [`instant_to_j2000_seconds`].
pub(super) fn continuity_epoch_j2000_seconds(instant: &Instant) -> Option<f64> {
    let seconds = sp3_time_system_for_scale(instant.scale)
        .and_then(|system| record_epoch_j2000_seconds(instant, system))
        .or_else(|| instant_to_j2000_seconds(instant))?;
    seconds.is_finite().then_some(seconds)
}

/// The time the checks measure a series on, seconds.
///
/// [`continuity_epoch_j2000_seconds`] counts a `:60` label as the `:00` after
/// it. When there is a `:60` epoch among the epochs of a check, their elapsed
/// time is used instead, equal to that count up to the first `:60` epoch, so
/// that `:59`, `:60` and `:00` are one second apart. A finding is reported at
/// the count ([`Self::stated`]). Without a `:60` epoch both are the same.
pub(super) struct ContinuityAxis(Option<ElapsedEpochs>);

struct ElapsedEpochs {
    /// Seconds inserted before the first `:60` epoch, microseconds.
    origin_us: i64,
    /// The counted seconds of each elapsed second, by bits.
    stated: HashMap<u64, f64>,
}

impl ContinuityAxis {
    pub(super) fn for_epochs<'a>(epochs: impl Iterator<Item = &'a Instant> + Clone) -> Self {
        let origin_us = epochs
            .clone()
            .filter_map(|epoch| {
                let seconds = leap_label_j2000_seconds(epoch)?;
                Some(inserted_microseconds(
                    epoch.scale,
                    seconds.floor() as i128,
                    true,
                ))
            })
            .min();
        let Some(origin_us) = origin_us else {
            return Self(None);
        };
        let mut axis = Self(Some(ElapsedEpochs {
            origin_us,
            stated: HashMap::new(),
        }));
        let stated = epochs
            .filter_map(|epoch| {
                let (seconds, _) = counted_seconds(epoch)?;
                Some((axis.place(epoch)?.to_bits(), seconds))
            })
            .collect();
        if let Some(elapsed) = axis.0.as_mut() {
            elapsed.stated = stated;
        }
        axis
    }

    /// The place of an epoch, or `None` when it names no finite second.
    pub(super) fn place(&self, epoch: &Instant) -> Option<f64> {
        let Some(elapsed) = &self.0 else {
            return continuity_epoch_j2000_seconds(epoch);
        };
        let (seconds, leap) = counted_seconds(epoch)?;
        let inserted_us =
            inserted_microseconds(epoch.scale, seconds.floor() as i128, leap) - elapsed.origin_us;
        Some(seconds + inserted_us as f64 / 1.0e6)
    }

    /// The seconds since J2000 an epoch at `place` is reported at.
    pub(super) fn stated(&self, place: f64) -> f64 {
        self.0
            .as_ref()
            .and_then(|elapsed| elapsed.stated.get(&place.to_bits()).copied())
            .unwrap_or(place)
    }
}

/// [`continuity_epoch_j2000_seconds`] and whether the epoch is a `:60` label.
fn counted_seconds(epoch: &Instant) -> Option<(f64, bool)> {
    match leap_label_j2000_seconds(epoch) {
        Some(seconds) => Some((seconds, true)),
        None => Some((continuity_epoch_j2000_seconds(epoch)?, false)),
    }
}

/// The seconds of a `:60` label counted as those of the `:00` after it; `None`
/// for any other epoch.
fn leap_label_j2000_seconds(epoch: &Instant) -> Option<f64> {
    let StoredLeapLabel::Label((year, month, day, second)) =
        stored_leap_label(epoch.scale, epoch.julian_date()?)?
    else {
        return None;
    };
    let (jdn, hour) = if epoch.scale == TimeScale::Glonasst {
        (julian_day_number(year, month, day) + 1, 2)
    } else {
        (julian_day_number(year, month, day), 23)
    };
    let (year, month, day) = civil_from_julian_day_number(jdn);
    Some(j2000_seconds(
        i32::try_from(year).ok()?,
        month as i32,
        day as i32,
        hour,
        59,
        second,
    ))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum InstantEpochKey {
    Nanos(TimeScale, i128),
    JulianDate(TimeScale, u64, u64),
}

impl InstantEpochKey {
    fn from_instant(instant: &Instant) -> Self {
        match instant.repr {
            InstantRepr::Nanos(ns) => Self::Nanos(instant.scale, ns),
            InstantRepr::JulianDate(split) => Self::JulianDate(
                instant.scale,
                split.jd_whole.to_bits(),
                split.fraction.to_bits(),
            ),
        }
    }
}

impl OrderedSeries {
    /// Sort `samples` by epoch and split out duplicates as defects.
    ///
    /// A sample whose epoch names no finite J2000 second, or whose position is
    /// not finite, cannot be placed on the comparison path. It is withheld from
    /// every check and reported as [`ContinuityDefect::UnusableSample`], so a
    /// series left short by it is never attested silently.
    fn build(
        sat: GnssSatelliteId,
        samples: &[(usize, &PreciseEphemerisSample)],
        axis: &ContinuityAxis,
        epoch_cache: &mut HashMap<InstantEpochKey, Option<f64>>,
        defects: &mut Vec<ContinuityDefect>,
    ) -> Option<Self> {
        let mut placed: Vec<(f64, [f64; 3], usize)> = Vec::with_capacity(samples.len());
        for &(sample_index, sample) in samples {
            let key = InstantEpochKey::from_instant(&sample.epoch);
            let node = *epoch_cache
                .entry(key)
                .or_insert_with(|| axis.place(&sample.epoch));
            let unusable = |epoch_j2000_s, reason| ContinuityDefect::UnusableSample {
                sat,
                sample_index,
                epoch_j2000_s,
                reason,
            };
            let Some(node) = node else {
                defects.push(unusable(None, UnusableSampleReason::EpochNotPlaced));
                continue;
            };
            if !sample.position_ecef_m.iter().all(|c| c.is_finite()) {
                defects.push(unusable(
                    Some(node),
                    UnusableSampleReason::NonFinitePosition,
                ));
                continue;
            }
            placed.push((node, sample.position_ecef_m, sample_index));
        }

        // The sort is this module's job, not the caller's: a shuffled input must
        // reach the checks in the identical order a sorted one does.
        placed.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut series = Self {
            x: Vec::with_capacity(placed.len()),
            kx: Vec::with_capacity(placed.len()),
            ky: Vec::with_capacity(placed.len()),
            kz: Vec::with_capacity(placed.len()),
            pos_m: Vec::with_capacity(placed.len()),
            sample_index: Vec::with_capacity(placed.len()),
        };

        let mut index = 0usize;
        while index < placed.len() {
            let epoch = placed[index].0;
            let mut run = 1usize;
            while index + run < placed.len() && placed[index + run].0 == epoch {
                run += 1;
            }
            if run > 1 {
                // Duplicates are a defect of the data and are not resolved here.
                // Every record for the epoch is withheld from the comparison
                // path: silently keeping one would be picking an authoritative
                // sample, which is the caller's decision.
                defects.push(ContinuityDefect::DuplicateEpoch {
                    sat,
                    epoch_j2000_s: epoch,
                    occurrences: run,
                });
            } else {
                let (node, pos_m, sample_index) = placed[index];
                series.x.push(node);
                series.kx.push(pos_m[0] / KM_TO_M);
                series.ky.push(pos_m[1] / KM_TO_M);
                series.kz.push(pos_m[2] / KM_TO_M);
                series.pos_m.push(pos_m);
                series.sample_index.push(sample_index);
            }
            index += run;
        }

        if series.x.is_empty() {
            return None;
        }
        Some(series)
    }

    fn len(&self) -> usize {
        self.x.len()
    }

    /// Every adjacent pair, in time order. The only path to a comparison, and
    /// every interval it yields is strictly positive.
    fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (1..self.x.len()).map(|index| (index - 1, index))
    }
}

/// Check an ordered ephemeris sample sequence for continuity.
///
/// Samples for any number of satellites may be supplied in any order; they are
/// grouped by satellite and sorted by epoch internally. The verdict is
/// independent of the order they arrive in.
///
/// This never refuses a series. Every finding lands in
/// [`ContinuityReport::defects`], and whether a product with defects is
/// acceptable is the caller's decision.
///
/// When a sample in UTC or GLONASS time is at a `:60` epoch, the times between
/// samples are elapsed time, one second from `:59` to `:60` and one more to
/// `:00`. A finding names a `:60` epoch by the seconds
/// [`Sp3::epochs_j2000_seconds`] has for it, which are those of the `:00` after
/// it. Without such a sample the times between samples are those between their
/// labels.
///
/// It refuses options whose bounds
/// [`ContinuityOptions::validate`] refuses, before reading any sample: a NaN
/// or infinite bound would find nothing and attest the series untested.
pub fn check_continuity(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
) -> core::result::Result<ContinuityReport, ContinuityOptionsError> {
    options.validate()?;
    Ok(check_validated_continuity(samples, options))
}

/// The samples [`check_continuity`] counts in
/// [`ContinuityReport::residuals_skipped`] under the same options, ordered by
/// satellite then epoch, each with the reason.
///
/// Not among them are the first and last sample of each satellite's series,
/// which are never held out and not counted there either, and the samples
/// reported as [`ContinuityDefect::UnusableSample`],
/// [`ContinuityDefect::DuplicateEpoch`] or [`ContinuityDefect::SingleSampleSeries`].
/// The exception is an unusable sample with the reason
/// [`UnusableSampleReason::ToleranceAboveMaximum`], which is in both lists.
/// Empty when the options hold no residual tolerance.
pub fn untested_continuity_samples(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
) -> core::result::Result<Vec<UntestedContinuitySample>, ContinuityOptionsError> {
    options.validate()?;
    let axis = ContinuityAxis::for_epochs(samples.iter().map(|sample| &sample.epoch));
    let mut untested = run_checks(samples, options, &axis).1;
    for sample in &mut untested {
        sample.epoch_j2000_s = axis.stated(sample.epoch_j2000_s);
    }
    Ok(untested)
}

/// [`check_continuity`] over options already validated.
fn check_validated_continuity(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
) -> ContinuityReport {
    let axis = ContinuityAxis::for_epochs(samples.iter().map(|sample| &sample.epoch));
    continuity_on_axis(samples, options, &axis).stated(&axis)
}

/// [`check_continuity`] over options already validated, with every epoch of
/// the report at its place on `axis`.
pub(super) fn continuity_on_axis(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
    axis: &ContinuityAxis,
) -> ContinuityReport {
    run_checks(samples, options, axis).0
}

fn run_checks(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
    axis: &ContinuityAxis,
) -> (ContinuityReport, Vec<UntestedContinuitySample>) {
    let mut by_sat: BTreeMap<GnssSatelliteId, Vec<(usize, &PreciseEphemerisSample)>> =
        BTreeMap::new();
    for (sample_index, sample) in samples.iter().enumerate() {
        by_sat
            .entry(sample.sat)
            .or_default()
            .push((sample_index, sample));
    }

    let mut report = ContinuityReport::default();
    let mut untested = Vec::new();
    let mut epoch_cache: HashMap<InstantEpochKey, Option<f64>> = HashMap::new();
    for (sat, sat_samples) in by_sat {
        // Each satellite's defects are collected and ordered on their own before
        // joining the report, so the report reads as one timeline per satellite
        // rather than interleaving satellites or check passes.
        let mut sat_defects = Vec::new();
        let Some(series) =
            OrderedSeries::build(sat, &sat_samples, axis, &mut epoch_cache, &mut sat_defects)
        else {
            report.defects.append(&mut sat_defects);
            continue;
        };
        if series.len() < 2 {
            sat_defects.push(ContinuityDefect::SingleSampleSeries { sat });
            report.defects.append(&mut sat_defects);
            continue;
        }

        if let Some(bound) = options.speed_bound {
            check_speed_bound(sat, &series, bound, &mut sat_defects, &mut report);
        }
        if let Some(tolerance) = SampleTolerance::of(sat, options) {
            let first = untested.len();
            check_hold_out_residual(
                sat,
                &series,
                tolerance,
                options,
                &mut sat_defects,
                &mut report,
                &mut untested,
            );
            report.residuals_skipped += untested.len() - first;
            untested[first..].sort_by(|a, b| a.epoch_j2000_s.total_cmp(&b.epoch_j2000_s));
        }

        sat_defects.sort_by(|a, b| defect_sort_key(a).total_cmp(&defect_sort_key(b)));
        report.defects.append(&mut sat_defects);
    }
    (report, untested)
}

/// The rule one satellite's hold-out residuals are judged by.
#[derive(Clone, Copy)]
enum SampleTolerance<'a> {
    Flat(f64),
    Orbit(&'a OrbitResidualTolerance, &'a OrbitLimits),
    NoLimits,
}

impl<'a> SampleTolerance<'a> {
    /// `None` when the check is disabled.
    fn of(sat: GnssSatelliteId, options: &'a ContinuityOptions) -> Option<Self> {
        let orbit = options.orbit_residual_tolerance.as_ref();
        if let Some((tolerance, limits)) = orbit.and_then(|t| Some((t, t.limits(sat)?))) {
            return Some(Self::Orbit(tolerance, limits));
        }
        options
            .residual_tolerance_m
            .map(Self::Flat)
            .or(orbit.map(|_| Self::NoLimits))
    }

    /// The tolerance for a prediction at `query` from `nodes`, meters.
    fn at(self, nodes: &[f64], query: f64) -> core::result::Result<f64, UntestedSampleReason> {
        match self {
            Self::Flat(tolerance_m) => Ok(tolerance_m),
            Self::NoLimits => Err(UntestedSampleReason::NoOrbitLimits),
            Self::Orbit(tolerance, limits) => {
                let bound_m = limits.interpolation_error_bound_m(nodes, query);
                // A factor of zero leaves no error term, also for a bound that
                // overflows.
                let scaled_m = if tolerance.bound_factor == 0.0 {
                    0.0
                } else {
                    tolerance.bound_factor * bound_m
                };
                let tolerance_m = tolerance.base_m + scaled_m;
                if tolerance_m <= tolerance.maximum_m {
                    Ok(tolerance_m)
                } else {
                    Err(UntestedSampleReason::ToleranceAboveMaximum { tolerance_m })
                }
            }
        }
    }
}

/// One prediction of the hold-out residual check.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HoldOutPrediction {
    /// Epoch of the held-out sample, seconds since J2000.
    pub(crate) epoch_j2000_s: f64,
    /// 3D distance between the stored record and the prediction, meters.
    pub(crate) residual_m: f64,
    /// Epochs of the retained nodes the prediction used, seconds since J2000,
    /// ascending.
    pub(crate) node_epochs_j2000_s: Vec<f64>,
}

/// Every prediction the hold-out residual check forms over `samples`, whatever
/// its residual, ordered by satellite then epoch.
///
/// [`check_continuity`] reports the predictions that exceed its tolerance. A
/// caller that has to tell a sample the check predicted and passed from one it
/// could not predict reads all of them here. They are the predictions of
/// [`check_continuity`] under `interpolation`: the same check runs with a
/// bound below zero, which every distance exceeds.
pub(crate) fn hold_out_predictions(
    samples: &[PreciseEphemerisSample],
    interpolation: Sp3InterpolationOptions,
) -> Vec<HoldOutPrediction> {
    let options = ContinuityOptions {
        speed_bound: None,
        residual_tolerance_m: Some(-1.0),
        orbit_residual_tolerance: None,
        interpolation,
    };
    check_validated_continuity(samples, &options)
        .defects
        .into_iter()
        .filter_map(|defect| match defect {
            ContinuityDefect::HoldOutResidual {
                epoch_j2000_s,
                residual_m,
                node_epochs_j2000_s,
                ..
            } => Some(HoldOutPrediction {
                epoch_j2000_s,
                residual_m,
                node_epochs_j2000_s,
            }),
            _ => None,
        })
        .collect()
}

fn check_speed_bound(
    sat: GnssSatelliteId,
    series: &OrderedSeries,
    bound: SpeedBound,
    defects: &mut Vec<ContinuityDefect>,
    report: &mut ContinuityReport,
) {
    let bound_m_s = bound.value_m_s();
    for (lo, hi) in series.pairs() {
        let interval_s = series.x[hi] - series.x[lo];
        let displacement_m = distance_m(series.pos_m[lo], series.pos_m[hi]);
        report.pairs_checked += 1;

        let implied_speed_m_s = displacement_m / interval_s;
        if implied_speed_m_s > bound_m_s {
            defects.push(ContinuityDefect::SpeedBound {
                sat,
                from_j2000_s: series.x[lo],
                to_j2000_s: series.x[hi],
                interval_s,
                displacement_m,
                implied_speed_m_s,
                bound_m_s,
            });
        }
    }
}

/// Hold out each interior sample and compare it against the arc its neighbours
/// describe.
///
/// The prediction runs through the same sliding-window Lagrange substrate the
/// product's own interpolator uses, so the residual on a clean arc is the
/// interpolator's own error rather than a second, differently-wrong model of the
/// orbit.
///
/// # Why the hold-out is by parity, not one node at a time
///
/// Deleting a single node from an otherwise uniform series does not leave a
/// series that is merely one sample shorter: it leaves one interval of twice the
/// nominal spacing, which the substrate correctly classifies as a *coverage gap*
/// and refuses to interpolate across. The evaluation then degrades to a
/// one-sided extrapolation, whose error grows with the polynomial degree and
/// reaches hundreds of kilometres at the arc's end - it would measure the
/// extrapolation, not the data.
///
/// Holding out every other sample instead keeps the retained series uniform (at
/// twice the spacing), so the substrate sees no gap and each held-out epoch is a
/// genuine interpolation bracketed by real neighbours. Two passes of opposite
/// parity cover every interior sample exactly once. This is the same decimation
/// hold-out the sample-source parity oracle uses.
///
/// Endpoints are never held out: with no neighbour on one side any evaluation
/// there is an extrapolation regardless of scheme. The first or last sample of a
/// run beside a gap is held out like any other, and can lie outside the nodes
/// its prediction selects. It is judged from that extrapolation, unless
/// [`ContinuityOptions::orbit_residual_tolerance`] is set: the sample is then
/// counted as skipped.
fn check_hold_out_residual(
    sat: GnssSatelliteId,
    series: &OrderedSeries,
    tolerance: SampleTolerance<'_>,
    options: &ContinuityOptions,
    defects: &mut Vec<ContinuityDefect>,
    report: &mut ContinuityReport,
    untested: &mut Vec<UntestedContinuitySample>,
) {
    let gap_threshold_factor = options.interpolation.gap_threshold_factor();
    let skip_outside_nodes = options.orbit_residual_tolerance.is_some();
    let mut skip = |epoch_j2000_s: f64, reason| {
        untested.push(UntestedContinuitySample {
            sat,
            epoch_j2000_s,
            reason,
        });
    };
    let interior = series.len().saturating_sub(2);
    if interior == 0 {
        // Only endpoints exist; nothing can be held out with a neighbour on both
        // sides. Counted as skipped so the caller can see the check did not run.
        for &epoch in &series.x {
            skip(epoch, UntestedSampleReason::NoPrediction);
        }
        return;
    }

    for parity in [0usize, 1usize] {
        // Retained nodes: every sample whose index shares this parity. Held-out
        // nodes are the interior samples of the opposite parity.
        let keep: Vec<usize> = (0..series.len())
            .filter(|index| index % 2 == parity)
            .collect();
        let held: Vec<usize> = (1..series.len() - 1)
            .filter(|index| index % 2 != parity)
            .collect();
        if held.is_empty() {
            continue;
        }
        if keep.len() < 2 {
            // Too few retained nodes to define any fit for this parity.
            for index in held {
                skip(series.x[index], UntestedSampleReason::NoPrediction);
            }
            continue;
        }

        let x: Vec<f64> = keep.iter().map(|&i| series.x[i]).collect();
        let kx: Vec<f64> = keep.iter().map(|&i| series.kx[i]).collect();
        let ky: Vec<f64> = keep.iter().map(|&i| series.ky[i]).collect();
        let kz: Vec<f64> = keep.iter().map(|&i| series.kz[i]).collect();

        for index in held {
            let query = series.x[index];
            match interpolate_precise_state(
                sat,
                &x,
                &kx,
                &ky,
                &kz,
                &[],
                query,
                gap_threshold_factor,
            ) {
                Ok(state) => {
                    let nodes = selected_nodes(&x, query, gap_threshold_factor);
                    let inside = nodes.first().is_some_and(|&first| first <= query)
                        && nodes.last().is_some_and(|&last| query <= last);
                    if !inside && skip_outside_nodes {
                        skip(query, UntestedSampleReason::OutsideNodes);
                        continue;
                    }
                    let tolerance_m = match tolerance.at(nodes, query) {
                        Ok(tolerance_m) => tolerance_m,
                        Err(reason) => {
                            // Not a pass: the caller asked for this satellite to
                            // be judged, and the spacing does not allow it.
                            if matches!(reason, UntestedSampleReason::ToleranceAboveMaximum { .. })
                            {
                                defects.push(ContinuityDefect::UnusableSample {
                                    sat,
                                    sample_index: series.sample_index[index],
                                    epoch_j2000_s: Some(query),
                                    reason: UnusableSampleReason::ToleranceAboveMaximum,
                                });
                            }
                            skip(query, reason);
                            continue;
                        }
                    };
                    report.residuals_checked += 1;
                    let predicted = [state.position.x_m, state.position.y_m, state.position.z_m];
                    let residual_m = distance_m(predicted, series.pos_m[index]);
                    if residual_m > tolerance_m {
                        defects.push(ContinuityDefect::HoldOutResidual {
                            sat,
                            epoch_j2000_s: query,
                            preceding_j2000_s: series.x[index - 1],
                            residual_m,
                            tolerance_m,
                            node_epochs_j2000_s: nodes.to_vec(),
                        });
                    }
                }
                Err(_) => {
                    // The retained neighbourhood is not interpolatable at this
                    // epoch - a real coverage gap in the product, not an artifact
                    // of the hold-out. Not a defect of the data, but not a pass
                    // either, so it is counted rather than dropped.
                    skip(query, UntestedSampleReason::NoPrediction);
                }
            }
        }
    }
}

/// Epochs of the retained nodes the interpolator selected for `query`.
///
/// Called only after the interpolation succeeded; the selection is the
/// interpolator's own [`select_position_nodes`] over the same nodes, query and
/// policy.
fn selected_nodes(x: &[f64], query: f64, gap_threshold_factor: f64) -> &[f64] {
    // The interpolator selects with the query as `PreciseQuery` restates it.
    let query = PreciseQuery::at(query).j2000_s();
    select_position_nodes(x.len(), query, gap_threshold_factor, |i| x[i])
        .map(|window| &x[window])
        .unwrap_or_default()
}

/// Epoch a defect is anchored at, for ordering a report as a timeline.
fn defect_sort_key(defect: &ContinuityDefect) -> f64 {
    match defect {
        ContinuityDefect::DuplicateEpoch { epoch_j2000_s, .. } => *epoch_j2000_s,
        ContinuityDefect::SingleSampleSeries { .. } => f64::NEG_INFINITY,
        ContinuityDefect::UnusableSample { epoch_j2000_s, .. } => {
            epoch_j2000_s.unwrap_or(f64::NEG_INFINITY)
        }
        ContinuityDefect::SpeedBound { from_j2000_s, .. } => *from_j2000_s,
        ContinuityDefect::HoldOutResidual { epoch_j2000_s, .. } => *epoch_j2000_s,
    }
}

fn distance_m(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}
