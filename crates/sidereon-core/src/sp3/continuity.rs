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
//! Galileo E14 and E18, with an eccentricity of 0.16 to 0.17 in these products, are
//! not in the table. They reach 0.4 m and 21 m at 600 s, and 20 m and 1 km at 900 s.
//!
//! The first or last sample of a run beside a gap can lie outside the nodes of its
//! prediction: the hold-out can keep a lone sample, or a few, across the gap, and
//! the nodes come from one side. With gaps of one to nine samples cut into the same
//! products, the largest residual of such an extrapolation was 1.3 m at 300 s; at
//! 900 s 500 m for GPS, 18 m for GLONASS and 5.4 m for the other nearly circular
//! orbits; at 1800 s 129 km for GPS. It says nothing about the sample, so the check
//! does not judge it: it is counted as skipped, whatever the tolerance.
//!
//! One bound for all samples either flags unperturbed samples at the ends of a run
//! or is far above the error in its middle. [`OrbitResidualTolerance`], the default,
//! follows the error of each prediction, from limits of the satellite's orbit.
//!
//! # Samples that are not judged
//!
//! The residual check cannot judge a sample without a prediction, a sample outside
//! the nodes of its prediction, a sample whose interpolation error can exceed both
//! its residual and the largest tolerance, and a sample of a satellite without
//! orbit limits. None of
//! that is a defect of the data and none is a pass. Such samples are counted in
//! [`ContinuityReport::residuals_skipped`], a report with any of them is not
//! [attested](ContinuityReport::attested), and [`assess_continuity`] names each
//! with its reason and refuses the windows that rest on it.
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
//! its orbit limits come from the caller or from the published designs of the
//! constellations ([`OrbitLimits::built_in`]). Of the samples only the epochs enter
//! it, except that the positions of a Galileo satellite say which of the published
//! Galileo orbits it is on: see "Which satellite a Galileo number is".
//!
//! The options are refused, though, when a bound is not a finite non-negative
//! number ([`ContinuityOptionsError`]). No sample exceeds a NaN or infinite
//! bound, so such a check would find nothing and report the series attested
//! without having tested it.
//!
//! # Which satellite a Galileo number is
//!
//! Orbit limits hold for a satellite, and a number can pass to another one. GSAT0201
//! (E18) and GSAT0202 (E14) are on eccentric orbits, all other Galileo satellites on
//! nearly circular ones, and no limits judge both well: those of the eccentric
//! orbits leave a circular one unjudged at 900 s, and those of the circular orbits
//! would report undisturbed samples of an eccentric one.
//!
//! For a Galileo satellite without limits from the caller the check therefore puts
//! an ellipse through each sample and two others, and looks at the ellipses around a
//! prediction. If the middle half of them agree, their median semi-major axis and
//! eccentricity say which orbit it is:
//!
//! | Orbit in the samples | E14, E18 | Other numbers |
//! | --- | --- | --- |
//! | nearly circular: from 29 550 km, up to 0.005 | circular limits | circular limits |
//! | eccentric: within the limits of the date | eccentric limits | eccentric limits |
//! | any other, and all the ellipses agree | no pass | circular limits |
//! | not known: the ellipses disagree | eccentric limits | circular limits |
//!
//! Ellipses agree if their eccentricities, and their axes relative to the median, lie
//! within 0.0005. On an undisturbed orbit those around a prediction lie within about
//! 0.0002: so much do the Earth's flattening, the Moon and the Sun change them. Those
//! of samples with independent errors disagree, so such a series keeps the limits of
//! its number and its findings. An error common to all samples, such as a wrong scale,
//! can leave ellipses that agree and look like another orbit. Then the samples of E14
//! and E18 are not judged by the limits of the number, and they do not pass.
//!
//! The eccentricity of the two eccentric orbits grows, and their limits go by the
//! date of the prediction: 27 900 km with 0.17 until the end of 2026, with 0.176 until
//! the end of November 2027, and with 0.21 after it, which holds until October 2058.
//! With their axes of 27 978 km these orbits leave no larger error than the limits
//! allow until their eccentricity is 0.0011 above the limit, and are recognized until
//! then. Under another number such an orbit is known by an axis up to 28 050 km and an
//! eccentricity from 0.15 on.
//!
//! No sample on "any other" orbit passes, as no published limits hold for it. A
//! residual that the orbit in the samples cannot leave either, with a margin, is
//! reported, and the rest are [`UntestedSampleReason::NoOrbitLimits`]. Only here do
//! the positions enter a tolerance, and only to report.

use core::fmt;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::astro::constants::earth::OMEGA_E_DOT_RAD_S;
use crate::astro::constants::MU_EARTH;
use crate::astro::math::vec3::cross3;
use crate::astro::time::model::{Instant, InstantRepr, TimeScale};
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
        let use_product_window =
            sp3.interpolation.has_default_gaps() && product_epochs.len() >= NEVILLE_POINTS;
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
    /// The samples a merge's continuity check did not judge; empty outside a
    /// merge report.
    untested: Vec<UntestedContinuitySample>,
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
            untested: Vec::new(),
        }
    }

    /// The nodes with the samples of the same product that were not judged.
    pub(super) fn with_untested(mut self, untested: Vec<UntestedContinuitySample>) -> Self {
        self.untested = untested;
        self
    }

    pub(super) fn untested(&self) -> &[UntestedContinuitySample] {
        &self.untested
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
    /// No recorded finding, and no sample the residual check could not judge,
    /// can enter an interpolation stencil for the window.
    Accept,
    /// At least one recorded finding or sample that was not judged can enter an
    /// interpolation stencil. With no influencing defect the data are not known to
    /// be at fault: they were not verified.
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
    /// One hold-out residual tolerance for every prediction, meters. Default of
    /// [`ContinuityOptions::for_orbit_class`]: `None`.
    ///
    /// When stated, it judges every satellite, and
    /// [`ContinuityOptions::orbit_residual_tolerance`] is not used. A useful value is
    /// above the interpolator's own error at the product's sampling and below the
    /// smallest splice worth reporting. There is one for all samples at 300 s, about
    /// 1 m; at 900 s the error of a GPS orbit reaches metres at the ends of a run, and
    /// 1 m misses most steps of 1 m in its middle: see "Size of the residual" in the
    /// module documentation.
    ///
    /// The residual check is off when this and
    /// [`ContinuityOptions::orbit_residual_tolerance`] are both `None`.
    pub residual_tolerance_m: Option<f64>,
    /// The tolerance that follows the interpolation error of each prediction, used
    /// when [`ContinuityOptions::residual_tolerance_m`] is `None`. Default of
    /// [`ContinuityOptions::for_orbit_class`]: [`OrbitResidualTolerance::default`].
    ///
    /// The samples of a satellite it has no limits for are counted in
    /// [`ContinuityReport::residuals_skipped`].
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

/// Orbit of the Galileo satellites in their slots.
const GALILEO_CIRCULAR: OrbitLimits = OrbitLimits {
    min_semi_major_axis_m: 29.55e6,
    max_eccentricity: 0.005,
};
/// Orbit of GSAT0201 (E18) and GSAT0202 (E14): the limits, and the time in seconds
/// since J2000 from which they hold.
///
/// The European GNSS Service Centre states 27 977.6 km and 0.162 for both, with the
/// reference date 2016-11-21 ("Reference Constellation Orbital and Technical
/// Parameters",
/// <https://www.gsc-europa.eu/system-service-status/orbital-and-technical-parameters>).
/// Products of that day show 0.161. The axis stays within 5 km, but the Moon, the Sun
/// and the Earth's flattening change the eccentricity. A propagation with the zonal
/// harmonics up to degree four and both bodies as point masses, from the positions of
/// October 2026, agrees with the products of 2016 to 2026 within 0.0005, and reaches
/// 0.2075 in 2034. From the elements of the Service Centre that value is 0.205.
///
/// The axis of these orbits is 72 km or more above the limit. So they leave an error
/// as large as the limits allow only with an eccentricity 0.0011 above the limit. The
/// products pass 0.17 between 5 and 11 December 2026, but the propagation 0.1711 only
/// on 20 January 2027; it passes 0.1771 on 26 December 2027 and 0.21 in October 2058.
/// Each limit ends some weeks before.
///
/// 0.176 is the largest eccentricity in steps of 0.001 at which the default tolerance
/// in the middle of a run at 600 s, 0.99 m, is not above its maximum of 1 m.
const GALILEO_ECCENTRIC: [(f64, OrbitLimits); 3] = [
    (f64::NEG_INFINITY, galileo_eccentric(0.17)),
    // 2027-01-01 00:00.
    (852_033_600.0, galileo_eccentric(0.176)),
    // 2027-12-01 00:00.
    (880_891_200.0, galileo_eccentric(0.21)),
];

const fn galileo_eccentric(max_eccentricity: f64) -> OrbitLimits {
    OrbitLimits {
        min_semi_major_axis_m: 27.9e6,
        max_eccentricity,
    }
}

/// The limits of [`GALILEO_ECCENTRIC`] at a time in seconds since J2000.
fn galileo_eccentric_at(j2000_s: f64) -> OrbitLimits {
    let [first, later @ ..] = GALILEO_ECCENTRIC;
    later
        .into_iter()
        .take_while(|(from_s, _)| *from_s <= j2000_s)
        .last()
        .unwrap_or(first)
        .1
}

/// Largest semi-major axis, meters, and smallest eccentricity by which the orbit of
/// GSAT0201 and GSAT0202 is recognized under another number.
const GALILEO_ECCENTRIC_MAX_SEMI_MAJOR_AXIS_M: f64 = 28.05e6;
const GALILEO_ECCENTRIC_MIN_ECCENTRICITY: f64 = 0.15;

/// Limits of a satellite's orbit, known from another source than the samples
/// under test: an interface document, an almanac, or a constellation's published
/// design with a margin. [`OrbitLimits::built_in`] has them for the GNSS
/// constellations.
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

    /// The limits the default tolerance has for a satellite, or `None` when there
    /// are none.
    ///
    /// | Satellites | Smallest semi-major axis | Largest eccentricity | Design |
    /// | --- | --- | --- | --- |
    /// | GPS | 26 500 km | 0.03 | 26 560 km; 0.02, and 0.03 as the largest broadcast value |
    /// | GLONASS | 25 450 km | 0.01 | 25 510 km; 0.01 |
    /// | Galileo | 29 550 km | 0.005 | 29 600 km; circular |
    /// | Galileo E14, E18 | 27 900 km | 0.21 | 27 978 km; 0.16 to 0.17 until 2026, at most 0.21 until October 2058 |
    /// | BeiDou C01 to C05, C59 to C63 | 42 100 km | 0.015 | geostationary, 42 164 km |
    /// | BeiDou, all others | 27 850 km | 0.01 | MEO, 27 906 km |
    /// | QZSS | 42 100 km | 0.09 | 42 164 km; 0.075 with a tolerance of 0.015 |
    ///
    /// The axes are the designs less about 50 km, a margin for the short-period
    /// terms and for station keeping. The eccentricity limits of nearly circular
    /// orbits also cover the terms of the Earth's flattening
    /// ([`OrbitLimits::max_eccentricity`]).
    ///
    /// Those of E14 and E18 hold for GSAT0202 and GSAT0201 on their orbits since March
    /// 2015. The continuity check finds out from the samples on which of the published
    /// orbits a Galileo satellite is, whatever its number. For E14 and E18 it uses an
    /// eccentricity of 0.17 until the end of 2026 and of 0.176 until the end of November
    /// 2027, and the limits of the other Galileo satellites if one of those has the number.
    /// See "Which satellite a Galileo number is" in the documentation of the module.
    ///
    /// This function has no date and gives the largest value for E14 and E18. A caller
    /// who states it, as with [`OrbitResidualTolerance::with_satellite`], gets 0.21 at
    /// every date, and with the default tolerance no sample passes at 600 s, also where
    /// the check without stated limits judges samples.
    ///
    /// BeiDou reserves C01 to C05 and C59 to C63 for geostationary satellites. The
    /// other numbers have moved between MEO and inclined geosynchronous satellites,
    /// so they all have the MEO limits. Those hold for both: the bound at
    /// 27 850 km is several hundred times that at 42 164 km.
    ///
    /// The limits are those of satellites in service. One that drifts to its slot,
    /// or that has left it, can be outside. SBAS and NavIC satellites have none.
    pub fn built_in(satellite: GnssSatelliteId) -> Option<Self> {
        let (min_semi_major_axis_m, max_eccentricity) = match (satellite.system, satellite.prn) {
            (GnssSystem::Gps, _) => (26.5e6, 0.03),
            (GnssSystem::Glonass, _) => (25.45e6, 0.01),
            (GnssSystem::Galileo, 14 | 18) => return Some(galileo_eccentric(0.21)),
            (GnssSystem::Galileo, _) => return Some(GALILEO_CIRCULAR),
            (GnssSystem::BeiDou, 1..=5 | 59..=63) => (42.1e6, 0.015),
            (GnssSystem::BeiDou, _) => (27.85e6, 0.01),
            (GnssSystem::Qzss, _) => (42.1e6, 0.09),
            _ => return None,
        };
        Some(Self {
            min_semi_major_axis_m,
            max_eccentricity,
        })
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

/// Largest range of the eccentricities, and of the semi-major axes relative to their
/// median, of ellipses that show one orbit.
///
/// On undisturbed orbits the range over the ellipses around a prediction is the
/// periodic change of the orbit. The largest one in 13,000 series of the GNSS
/// products of 2016 to 2026, at 300, 600, 900 and 1800 s, is 0.00021. An error `d` of
/// the positions changes an ellipse through samples an angle `w` apart by about
/// `2.4 d / (r w^2)`, at 300 s 6e-5 per meter. To bring the median of about twenty
/// ellipses 0.0005 off, independent errors have to scatter the single ones by about
/// 0.002 and spread them over 0.007.
const ONE_ORBIT_RANGE: f64 = 0.0005;

/// Margins on the orbit in the samples when it only serves to report a residual: those
/// of the table of [`OrbitLimits::built_in`].
const SAMPLED_AXIS_MARGIN_M: f64 = 50.0e3;
const SAMPLED_ECCENTRICITY_MARGIN: f64 = 0.01;

/// Least time between the middle one of three samples and each of the others for the
/// ellipse through them, seconds. A satellite of a GNSS moves two degrees in it, and
/// an error of 1 cm in a position changes the semi-major axis by some tens of meters.
const ORBIT_ARC_S: f64 = 300.0;

/// Size and shape of the orbit a run of samples shows.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SampledOrbit {
    semi_major_axis_m: f64,
    eccentricity: f64,
}

impl SampledOrbit {
    /// The ellipse around the Earth's center through three Earth-fixed positions,
    /// each with its time from the middle one, seconds.
    ///
    /// The positions are turned into the axes of the middle epoch, as the nodes of a
    /// prediction are. Gibbs' vectors of the three then give the semi-latus rectum
    /// `|N| / |D|` and the eccentricity `|S| / |D|` without the speed. Both are
    /// infinite when the positions are not on an ellipse, so that they agree with none.
    fn through(positions: [([f64; 3], f64); 3]) -> Self {
        let turned = positions.map(|([x, y, z], elapsed_s)| {
            let angle = OMEGA_E_DOT_RAD_S * elapsed_s;
            let (sin, cos) = (libm::sin(angle), libm::cos(angle));
            [cos * x - sin * y, sin * x + cos * y, z]
        });
        let radius = turned.map(|position| distance_m([0.0; 3], position));
        let (mut d, mut n, mut s) = ([0.0; 3], [0.0; 3], [0.0; 3]);
        for first in 0..3 {
            let (second, third) = ((first + 1) % 3, (first + 2) % 3);
            let normal = cross3(turned[second], turned[third]);
            for axis in 0..3 {
                d[axis] += normal[axis];
                n[axis] += radius[first] * normal[axis];
                s[axis] += (radius[second] - radius[third]) * turned[first][axis];
            }
        }
        let [d, n, s] = [d, n, s].map(|vector| distance_m([0.0; 3], vector));
        let eccentricity = s / d;
        let semi_major_axis_m = n / d / (1.0 - eccentricity * eccentricity);
        if eccentricity < 1.0 && semi_major_axis_m.is_finite() {
            Self {
                semi_major_axis_m,
                eccentricity,
            }
        } else {
            Self {
                semi_major_axis_m: f64::INFINITY,
                eccentricity: f64::INFINITY,
            }
        }
    }
}

/// The orbit at each sample of one series.
#[derive(Debug, Clone, PartialEq)]
struct SampledOrbits {
    x: Vec<f64>,
    orbits: Vec<Option<SampledOrbit>>,
}

impl SampledOrbits {
    /// The ellipse through each sample and the nearest ones at least
    /// [`ORBIT_ARC_S`] before and after it.
    fn of(series: &OrderedSeries) -> Self {
        let x = series.x.clone();
        let orbits = (0..x.len())
            .map(|middle| {
                let before = x.partition_point(|&t| t <= x[middle] - ORBIT_ARC_S);
                let after = x.partition_point(|&t| t < x[middle] + ORBIT_ARC_S);
                if before == 0 || after == x.len() {
                    return None;
                }
                Some(SampledOrbit::through(
                    [before - 1, middle, after]
                        .map(|index| (series.pos_m[index], x[index] - x[middle])),
                ))
            })
            .collect();
        Self { x, orbits }
    }

    /// The limits for a prediction of a Galileo satellite from `nodes` at `query`; see
    /// "Which satellite a Galileo number is" in the documentation of the module.
    fn galileo_limits(&self, prn: u8, nodes: &[f64], query: f64) -> GalileoLimits {
        let eccentric = galileo_eccentric_at(query);
        let eccentric_number = matches!(prn, 14 | 18);
        let of_number = if eccentric_number {
            eccentric
        } else {
            GALILEO_CIRCULAR
        };
        let Some((axes, eccentricities)) = self.between(nodes) else {
            return GalileoLimits::Published(of_number);
        };
        let (axis, eccentricity) = (axes[axes.len() / 2], eccentricities[axes.len() / 2]);
        // The ranges without `cut` values at each end. Infinite values give no range
        // that is small enough.
        let agree = |cut: usize| {
            let range = |values: &[f64]| values[values.len() - 1 - cut] - values[cut];
            range(&eccentricities) <= ONE_ORBIT_RANGE && range(&axes) <= ONE_ORBIT_RANGE * axis
        };
        if !agree(axes.len() / 4) {
            return GalileoLimits::Published(of_number);
        }
        if axis >= GALILEO_CIRCULAR.min_semi_major_axis_m
            && eccentricity <= GALILEO_CIRCULAR.max_eccentricity
        {
            return GalileoLimits::Published(GALILEO_CIRCULAR);
        }
        let known = eccentric_number
            || (axis <= GALILEO_ECCENTRIC_MAX_SEMI_MAJOR_AXIS_M
                && eccentricity >= GALILEO_ECCENTRIC_MIN_ECCENTRICITY);
        let sampled = OrbitLimits {
            min_semi_major_axis_m: axis,
            max_eccentricity: eccentricity,
        };
        // Whether the limits hold for the error of the orbit in the samples.
        if known
            && axis >= eccentric.min_semi_major_axis_m
            && sampled.interpolation_error_bound_m(nodes, query)
                <= eccentric.interpolation_error_bound_m(nodes, query)
        {
            return GalileoLimits::Published(eccentric);
        }
        if eccentric_number && agree(0) {
            // All values are finite, and the largest eccentricity is below one.
            let largest = eccentricities[eccentricities.len() - 1];
            return GalileoLimits::OtherOrbit(OrbitLimits {
                min_semi_major_axis_m: axes[0] - SAMPLED_AXIS_MARGIN_M,
                max_eccentricity: (largest + SAMPLED_ECCENTRICITY_MARGIN).min(0.5 + 0.5 * largest),
            });
        }
        GalileoLimits::Published(of_number)
    }

    /// The semi-major axes and the eccentricities at the samples between the first and
    /// the last of `nodes`, each in ascending order, `None` with fewer than three.
    fn between(&self, nodes: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let (&first, &last) = (nodes.first()?, nodes.last()?);
        let window = self.x.partition_point(|&t| t < first)..self.x.partition_point(|&t| t <= last);
        let found: Vec<SampledOrbit> = self.orbits[window].iter().copied().flatten().collect();
        let sorted = |value: fn(&SampledOrbit) -> f64| {
            let mut values: Vec<f64> = found.iter().map(value).collect();
            values.sort_by(f64::total_cmp);
            values
        };
        (found.len() >= 3).then(|| {
            (
                sorted(|orbit| orbit.semi_major_axis_m),
                sorted(|orbit| orbit.eccentricity),
            )
        })
    }
}

/// The limits that hold for one prediction of a Galileo satellite.
#[derive(Debug, Clone, Copy, PartialEq)]
enum GalileoLimits {
    /// Limits of a published orbit.
    Published(OrbitLimits),
    /// Limits of the orbit in the samples, which is none of the published ones: a
    /// residual above their tolerance is a finding, one below it no pass.
    OtherOrbit(OrbitLimits),
}

/// Hold-out tolerance that follows the interpolation error of each prediction:
/// `base_m + bound_factor * bound`.
///
/// `bound` is the largest error a Kepler orbit within the satellite's
/// [`OrbitLimits`] can leave at the held-out epoch, given the epochs of the
/// eleven nodes the prediction used. It grows with the eleventh power of the
/// spacing and towards the ends of a run. Nothing in it is taken from the positions
/// under test, except where Galileo E14 or E18 is on an orbit that is not a published
/// one: there it serves to report and passes nothing.
///
/// The limits of a satellite are those of [`Self::satellites`], else those of its
/// system in [`Self::systems`], else [`OrbitLimits::built_in`] unless
/// [`Self::built_in_limits`] is off. Which built-in limits a Galileo satellite has
/// follows from its orbit and not from its number alone: see "Which satellite a
/// Galileo number is" in the documentation of the module. The samples of a satellite
/// without limits are not judged.
///
/// A residual above its tolerance is reported, however large the tolerance is: no
/// orbit within the limits leaves it. A residual below a tolerance above
/// `maximum_m` says too little for a pass, and the sample is not judged
/// ([`UntestedSampleReason::ToleranceAboveMaximum`]). With the defaults that holds
/// for the first and last samples of a GPS, GLONASS or BeiDou MEO run at 900 s, for
/// Galileo E14 and E18 at 900 s and from December 2027 on also at 600 s, and at
/// 1800 s for nearly every sample except those of the geostationary BeiDou satellites.
///
/// The defaults were chosen on GNSS products of 1996 to 2026 and then tried on
/// products of nine other dates, 2020 to 2026. At 300, 600 and 900 s they flagged
/// only discontinuities that the products contain, and found every step of 1 m that
/// lies more than ten samples from the ends of a run, except for E14 and E18 at
/// 600 s and more. With 0.1 m for `base_m` they flagged some unperturbed Galileo
/// samples; with a factor of 2 they missed nearly every 1 m step in a GPS orbit at
/// 900 s.
///
/// # Products that alternate between sources
///
/// [`ephemeris::merge`](crate::ephemeris::merge) with per-cell precedence takes each
/// cell from the first source that has it. If a 900 s source is listed before a
/// 300 s one, every third cell comes from the first and the rest from the second.
/// The difference between the two solutions is then a residual, and where it is
/// large enough a finding. There are two ways to deal with it:
///
/// - List the source with the finer spacing first. No setting is needed.
/// - State a larger [`Self::base_m`]. As a rule of thumb take 1.3
///   times the largest difference between the sources.
///   [`MergeReport::position_agreement_max_m`](crate::ephemeris::MergeReport::position_agreement_max_m)
///   gives it only among the cells whose sources agree within
///   [`MergeOptions::position_tolerance_m`](crate::ephemeris::MergeOptions::position_tolerance_m),
///   0.5 m by default; sources can differ by more in the cells listed as position
///   outliers. The factor follows from the interpolation in the middle of a run, with
///   every third sample from the other source and a steady difference. It is no
///   guarantee: the first and last nine samples of a run can show up to about twice
///   the difference, and a difference that changes quickly can leave more.
///   [`Self::base_m`] has to stay at or below [`Self::maximum_m`], 1 m by default,
///   so for differences above about 0.77 m state both, or change the order.
///
/// The larger tolerance has a price. A lasting step leaves at most 0.53 of its size
/// as a residual in the middle of a run. With 0.2 m the check finds such steps from
/// about 0.38 m, with 0.41 m, for sources that differ by up to 0.32 m, from about
/// 0.78 m. A flat [`ContinuityOptions::residual_tolerance_m`] does not serve where a
/// satellite has only 900 s samples: below the error at the ends of its run it flags
/// unperturbed samples, above it misses most steps.
///
/// Such a product can stay unattested with any tolerance, because the check does not
/// judge the stretches that only the coarser source covers. Windows that do not rest
/// on them can still be accepted
/// ([`MergeContinuityReport::verdict_for_window`](crate::ephemeris::MergeContinuityReport::verdict_for_window)).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OrbitResidualTolerance {
    /// Tolerance on top of the interpolation error, meters: noise of the
    /// product and rounding of its records. Default 0.2 m.
    ///
    /// In a product that alternates between sources it also has to cover their
    /// difference: see "Products that alternate between sources" above.
    pub base_m: f64,
    /// Factor on the interpolation error bound. Default 1.
    pub bound_factor: f64,
    /// Largest tolerance a sample passes with, meters. Default 1 m. At least
    /// `base_m`.
    pub maximum_m: f64,
    /// Orbit limits of every satellite of a system.
    pub systems: BTreeMap<GnssSystem, OrbitLimits>,
    /// Orbit limits of single satellites, used before those of their system.
    pub satellites: BTreeMap<GnssSatelliteId, OrbitLimits>,
    /// Whether [`OrbitLimits::built_in`] is used for a satellite that neither map
    /// has limits for. Default true.
    pub built_in_limits: bool,
}

impl Default for OrbitResidualTolerance {
    fn default() -> Self {
        Self {
            base_m: 0.2,
            bound_factor: 1.0,
            maximum_m: 1.0,
            systems: BTreeMap::new(),
            satellites: BTreeMap::new(),
            built_in_limits: true,
        }
    }
}

impl OrbitResidualTolerance {
    /// The default constants and the built-in limits.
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

    /// The same tolerance without the built-in limits: only satellites with
    /// limits stated here are judged.
    #[must_use]
    pub fn without_built_in_limits(mut self) -> Self {
        self.built_in_limits = false;
        self
    }

    /// The limits the caller stated for a satellite.
    fn stated_limits(&self, sat: GnssSatelliteId) -> Option<OrbitLimits> {
        self.satellites
            .get(&sat)
            .or_else(|| self.systems.get(&sat.system))
            .copied()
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

    /// Both checks, with the class bound and the residual tolerance that follows
    /// the orbit, [`OrbitResidualTolerance::default`].
    pub fn for_orbit_class(class: OrbitClass) -> Self {
        Self {
            speed_bound: Some(SpeedBound::OrbitClass(class)),
            residual_tolerance_m: None,
            orbit_residual_tolerance: Some(OrbitResidualTolerance::default()),
            interpolation: Sp3InterpolationOptions::default(),
        }
    }

    /// The same settings with the residual judged by `tolerance` and by no flat
    /// tolerance.
    #[must_use]
    pub fn with_orbit_residual_tolerance(mut self, tolerance: OrbitResidualTolerance) -> Self {
        self.residual_tolerance_m = None;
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
}

/// Which check produced a defect, for callers filtering a report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContinuityCheck {
    /// Input well-formedness: duplicate epochs, single-sample series,
    /// unusable samples.
    Input,
    /// The physical earth-fixed speed gate.
    SpeedBound,
    /// The hold-out interpolation residual check.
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
    /// prediction, as the first or last sample of a run beside a gap can. The
    /// prediction is an extrapolation.
    OutsideNodes,
    /// The tolerance of [`OrbitResidualTolerance`] is above its largest value and
    /// the residual is not above the tolerance.
    ToleranceAboveMaximum {
        /// The tolerance of the sample, meters.
        tolerance_m: f64,
    },
    /// [`OrbitResidualTolerance`] has no limits for the satellite, or the samples of
    /// Galileo E14 or E18 show one orbit, but none that has published limits, as after
    /// a change of the satellite that has the number.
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

/// A continuity report with the samples the residual check did not judge, from
/// [`assess_continuity`].
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct ContinuityAssessment {
    /// The report [`check_continuity`] gives.
    pub report: ContinuityReport,
    /// Every sample counted in [`ContinuityReport::residuals_skipped`], ordered by
    /// satellite then epoch.
    pub untested: Vec<UntestedContinuitySample>,
}

impl ContinuityAssessment {
    /// The assessment with every epoch at the seconds it is reported at, from one
    /// with the epochs at their places on `axis`.
    pub(super) fn stated(mut self, axis: &ContinuityAxis) -> Self {
        self.report = self.report.stated(axis);
        for sample in &mut self.untested {
            sample.epoch_j2000_s = axis.stated(sample.epoch_j2000_s);
        }
        self
    }

    /// Whether the series is attested continuous; see
    /// [`ContinuityReport::attested`].
    pub fn attested(&self) -> bool {
        self.report.attested()
    }

    /// The samples not judged that can enter an interpolation stencil of `window`.
    pub fn untested_influencing(
        &self,
        window: EpochWindow,
        stencil: StencilExtent,
    ) -> Vec<&UntestedContinuitySample> {
        let (from, through) = stencil.influence_bounds(window);
        self.untested
            .iter()
            .filter(|sample| (from..=through).contains(&sample.epoch_j2000_s))
            .collect()
    }

    /// Decide whether a defect or a sample that was not judged can influence an
    /// evaluation window.
    ///
    /// The window is refused in both cases. When
    /// [`WindowContinuityVerdict::influencing_defects`] is empty, nothing was found
    /// against the samples it rests on, but not all of them were verified:
    /// [`Self::untested_influencing`] names those.
    pub fn verdict_for_window(
        &self,
        window: EpochWindow,
        stencil: StencilExtent,
    ) -> WindowContinuityVerdict<'_> {
        let verified = self.untested_influencing(window, stencil).is_empty();
        self.report.window_verdict(window, stencil, verified)
    }
}

/// Result of a continuity check.
///
/// Absence of defects and of samples that were not judged is the attestation;
/// presence of defects is the structured report. Both are the same type so a
/// caller cannot accidentally handle only one.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ContinuityReport {
    /// Every defect found, ordered by satellite then epoch.
    pub defects: Vec<ContinuityDefect>,
    /// Adjacent pairs the speed gate examined.
    pub pairs_checked: usize,
    /// Samples the hold-out residual check examined.
    pub residuals_checked: usize,
    /// Samples the residual check could not judge, for one of the reasons in
    /// [`UntestedSampleReason`]. No defects of the data, and no pass either: a
    /// caller must be able to tell "checked and clean" from "not checked", so a
    /// report with any is not [attested](Self::attested). [`assess_continuity`]
    /// names each of them.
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

    /// Whether the series is attested continuous: no defects of any class, and no
    /// sample the residual check could not judge.
    ///
    /// Without defects and with [`Self::residuals_skipped`] above zero nothing was
    /// found against the series, but part of it was not verified: all of it for most
    /// GNSS satellites at 1800 s, the first and last samples of a run for GPS at
    /// 900 s, and samples beside a gap. The first and the last sample of each series
    /// are never held out and are not counted. A check that is switched off in the
    /// options counts nothing.
    pub fn attested(&self) -> bool {
        self.defects.is_empty() && self.residuals_skipped == 0
    }

    /// Defects produced by one check.
    pub fn defects_from(&self, check: ContinuityCheck) -> impl Iterator<Item = &ContinuityDefect> {
        self.defects.iter().filter(move |defect| {
            let source = match defect {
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
    /// This report counts the samples that were not judged and does not say where
    /// they are, so with [`Self::residuals_skipped`] above zero every window is
    /// refused. [`ContinuityAssessment::verdict_for_window`] refuses only the windows
    /// that such a sample can influence.
    ///
    /// The full report remains available in [`WindowContinuityVerdict::all_defects`]
    /// whether the result accepts or refuses the window.
    pub fn verdict_for_window(
        &self,
        window: EpochWindow,
        stencil: StencilExtent,
    ) -> WindowContinuityVerdict<'_> {
        self.window_verdict(window, stencil, self.residuals_skipped == 0)
    }

    /// The verdict on `window`, given whether every sample it rests on was
    /// judged.
    fn window_verdict(
        &self,
        window: EpochWindow,
        stencil: StencilExtent,
        verified: bool,
    ) -> WindowContinuityVerdict<'_> {
        let influencing_defects = self.defects_influencing(window, stencil);
        let decision = if influencing_defects.is_empty() && verified {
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
/// [`continuity_epoch_j2000_seconds`] counts the seconds of the labels, and a
/// `:60` label as the `:00` after it. When a leap second of UTC or GLONASS time
/// lies between the epochs of a check, their elapsed time is used instead, equal
/// to that count up to the first leap second. A finding is reported at the count
/// ([`Self::stated`]). Without a leap second between them both are the same.
pub(super) struct ContinuityAxis(Option<ElapsedEpochs>);

struct ElapsedEpochs {
    /// Seconds inserted up to the first epoch, microseconds.
    origin_us: i64,
    /// The counted seconds of each elapsed second, by bits.
    stated: HashMap<u64, f64>,
}

impl ContinuityAxis {
    pub(super) fn for_epochs<'a>(epochs: impl Iterator<Item = &'a Instant> + Clone) -> Self {
        let mut inserted = epochs
            .clone()
            .filter(|epoch| matches!(epoch.scale, TimeScale::Utc | TimeScale::Glonasst))
            .filter_map(|epoch| {
                let (seconds, leap) = counted_seconds(epoch)?;
                let us = inserted_microseconds(epoch.scale, seconds.floor() as i128, leap);
                Some((us, leap))
            });
        let Some(first) = inserted.next() else {
            return Self(None);
        };
        let (origin_us, last_us, leap) = inserted.fold(
            (first.0, first.0, first.1),
            |(min, max, any), (us, leap)| (min.min(us), max.max(us), any || leap),
        );
        if origin_us == last_us && !leap {
            return Self(None);
        }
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
    let seconds = continuity_epoch_j2000_seconds(epoch)?;
    Some((seconds, epoch.leap_second().is_some()))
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
        let mut placed: Vec<(f64, [f64; 3])> = Vec::with_capacity(samples.len());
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
            placed.push((node, sample.position_ecef_m));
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
                let (node, pos_m) = placed[index];
                series.x.push(node);
                series.kx.push(pos_m[0] / KM_TO_M);
                series.ky.push(pos_m[1] / KM_TO_M);
                series.kz.push(pos_m[2] / KM_TO_M);
                series.pos_m.push(pos_m);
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
/// The times between samples are elapsed time: over a leap second, samples in UTC
/// or GLONASS time are one second farther apart than their labels, and `:59`,
/// `:60` and `:00` are one second apart. A finding names an epoch by the seconds
/// [`Sp3::epochs_j2000_seconds`] has for it, a `:60` epoch by those of the `:00`
/// after it.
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
/// satellite then epoch, each with the reason. [`assess_continuity`] gives them
/// together with the report.
///
/// Not among them are the first and last sample of each satellite's series,
/// which are never held out and not counted there either, and the samples
/// reported as [`ContinuityDefect::UnusableSample`],
/// [`ContinuityDefect::DuplicateEpoch`] or [`ContinuityDefect::SingleSampleSeries`].
/// Empty when the options hold no residual tolerance.
pub fn untested_continuity_samples(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
) -> core::result::Result<Vec<UntestedContinuitySample>, ContinuityOptionsError> {
    Ok(assess_continuity(samples, options)?.untested)
}

/// [`check_continuity`], with every sample the residual check could not judge.
pub fn assess_continuity(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
) -> core::result::Result<ContinuityAssessment, ContinuityOptionsError> {
    options.validate()?;
    let axis = ContinuityAxis::for_epochs(samples.iter().map(|sample| &sample.epoch));
    Ok(assess_on_axis(samples, options, &axis).stated(&axis))
}

/// [`check_continuity`] over options already validated.
fn check_validated_continuity(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
) -> ContinuityReport {
    let axis = ContinuityAxis::for_epochs(samples.iter().map(|sample| &sample.epoch));
    assess_on_axis(samples, options, &axis).report.stated(&axis)
}

/// [`assess_continuity`] over options already validated, with every epoch at
/// its place on `axis`.
pub(super) fn assess_on_axis(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
    axis: &ContinuityAxis,
) -> ContinuityAssessment {
    let (report, untested) = run_checks(samples, options, axis);
    ContinuityAssessment { report, untested }
}

/// The samples of each satellite with their places in `samples`.
fn samples_by_satellite(
    samples: &[PreciseEphemerisSample],
) -> BTreeMap<GnssSatelliteId, Vec<(usize, &PreciseEphemerisSample)>> {
    let mut by_sat: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for (sample_index, sample) in samples.iter().enumerate() {
        by_sat
            .entry(sample.sat)
            .or_default()
            .push((sample_index, sample));
    }
    by_sat
}

fn run_checks(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
    axis: &ContinuityAxis,
) -> (ContinuityReport, Vec<UntestedContinuitySample>) {
    let mut report = ContinuityReport::default();
    let mut untested = Vec::new();
    let mut epoch_cache: HashMap<InstantEpochKey, Option<f64>> = HashMap::new();
    for (sat, sat_samples) in samples_by_satellite(samples) {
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
        if let Some(tolerance) = SampleTolerance::of(sat, &series, options) {
            let first = untested.len();
            check_hold_out_residual(
                sat,
                &series,
                &tolerance,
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
enum SampleTolerance<'a> {
    Flat(f64),
    Orbit(&'a OrbitResidualTolerance, OrbitLimits),
    /// Built-in limits by the orbit the samples show.
    Galileo(&'a OrbitResidualTolerance, GnssSatelliteId, SampledOrbits),
    NoLimits,
}

impl<'a> SampleTolerance<'a> {
    /// `None` when the check is disabled.
    fn of(
        sat: GnssSatelliteId,
        series: &OrderedSeries,
        options: &'a ContinuityOptions,
    ) -> Option<Self> {
        if let Some(tolerance_m) = options.residual_tolerance_m {
            return Some(Self::Flat(tolerance_m));
        }
        let tolerance = options.orbit_residual_tolerance.as_ref()?;
        if let Some(limits) = tolerance.stated_limits(sat) {
            return Some(Self::Orbit(tolerance, limits));
        }
        if !tolerance.built_in_limits {
            return Some(Self::NoLimits);
        }
        Some(match OrbitLimits::built_in(sat) {
            Some(_) if sat.system == GnssSystem::Galileo => {
                Self::Galileo(tolerance, sat, SampledOrbits::of(series))
            }
            Some(limits) => Self::Orbit(tolerance, limits),
            None => Self::NoLimits,
        })
    }

    /// How a residual at `query` is judged, predicted from `nodes`. `None` without
    /// limits.
    fn at(&self, nodes: &[f64], query: f64) -> Option<Judgment> {
        let (tolerance, limits, passes) = match self {
            Self::Flat(tolerance_m) => {
                return Some(Judgment {
                    tolerance_m: *tolerance_m,
                    maximum_m: *tolerance_m,
                    passes: true,
                })
            }
            Self::NoLimits => return None,
            Self::Orbit(tolerance, limits) => (tolerance, *limits, true),
            Self::Galileo(tolerance, sat, orbits) => {
                match orbits.galileo_limits(sat.prn, nodes, query) {
                    GalileoLimits::Published(limits) => (tolerance, limits, true),
                    GalileoLimits::OtherOrbit(limits) => (tolerance, limits, false),
                }
            }
        };
        let bound_m = limits.interpolation_error_bound_m(nodes, query);
        // A factor of zero leaves no error term, also for a bound that overflows.
        let scaled_m = if tolerance.bound_factor == 0.0 {
            0.0
        } else {
            tolerance.bound_factor * bound_m
        };
        Some(Judgment {
            tolerance_m: tolerance.base_m + scaled_m,
            maximum_m: tolerance.maximum_m,
            passes,
        })
    }
}

/// How one residual is judged.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Judgment {
    /// A residual above it is a finding.
    tolerance_m: f64,
    /// Largest tolerance a residual passes with.
    maximum_m: f64,
    /// Whether a residual that is no finding can pass at all.
    passes: bool,
}

/// What the hold-out residual check says about one residual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum HoldOutVerdict {
    /// The residual is within the tolerance.
    Passed,
    /// The residual is above the tolerance of the sample.
    Exceeds {
        /// The tolerance of the sample, meters.
        tolerance_m: f64,
    },
    /// The residual says nothing about the sample.
    NotJudged(UntestedSampleReason),
}

impl HoldOutVerdict {
    fn of(judgment: Option<Judgment>, residual_m: f64) -> Self {
        let Some(Judgment {
            tolerance_m,
            maximum_m,
            passes,
        }) = judgment
        else {
            return Self::NotJudged(UntestedSampleReason::NoOrbitLimits);
        };
        if residual_m > tolerance_m {
            Self::Exceeds { tolerance_m }
        } else if !passes {
            Self::NotJudged(UntestedSampleReason::NoOrbitLimits)
        } else if tolerance_m > maximum_m {
            Self::NotJudged(UntestedSampleReason::ToleranceAboveMaximum { tolerance_m })
        } else {
            Self::Passed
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
    /// What the check says about the residual.
    pub(crate) verdict: HoldOutVerdict,
}

/// Every prediction the hold-out residual check of `options` forms over
/// `samples`, whatever its residual, ordered by satellite then epoch.
///
/// [`check_continuity`] reports the predictions that exceed its tolerance. A
/// caller that has to tell a sample the check predicted and passed from one it
/// could not predict or judge reads all of them here. `options` are already
/// validated. Empty when they switch the check off.
pub(crate) fn hold_out_predictions(
    samples: &[PreciseEphemerisSample],
    options: &ContinuityOptions,
) -> Vec<HoldOutPrediction> {
    let axis = ContinuityAxis::for_epochs(samples.iter().map(|sample| &sample.epoch));
    let mut epoch_cache = HashMap::new();
    let mut predictions = Vec::new();
    for (sat, sat_samples) in samples_by_satellite(samples) {
        let Some(series) =
            OrderedSeries::build(sat, &sat_samples, &axis, &mut epoch_cache, &mut Vec::new())
        else {
            continue;
        };
        let Some(tolerance) = SampleTolerance::of(sat, &series, options) else {
            continue;
        };
        let first = predictions.len();
        hold_outs(sat, &series, &tolerance, options, |index, hold_out| {
            if let HoldOut::Predicted {
                nodes,
                residual_m,
                verdict,
            } = hold_out
            {
                predictions.push(HoldOutPrediction {
                    epoch_j2000_s: series.x[index],
                    residual_m,
                    node_epochs_j2000_s: nodes.to_vec(),
                    verdict,
                });
            }
        });
        predictions[first..].sort_by(|a, b| a.epoch_j2000_s.total_cmp(&b.epoch_j2000_s));
    }
    for prediction in &mut predictions {
        prediction.epoch_j2000_s = axis.stated(prediction.epoch_j2000_s);
        for node in &mut prediction.node_epochs_j2000_s {
            *node = axis.stated(*node);
        }
    }
    predictions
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

/// What becomes of one sample in the hold-out residual check.
enum HoldOut<'a> {
    /// There is no prediction to compare the sample with.
    Skipped(UntestedSampleReason),
    /// The sample was predicted from `nodes`.
    Predicted {
        nodes: &'a [f64],
        residual_m: f64,
        verdict: HoldOutVerdict,
    },
}

fn check_hold_out_residual(
    sat: GnssSatelliteId,
    series: &OrderedSeries,
    tolerance: &SampleTolerance<'_>,
    options: &ContinuityOptions,
    defects: &mut Vec<ContinuityDefect>,
    report: &mut ContinuityReport,
    untested: &mut Vec<UntestedContinuitySample>,
) {
    hold_outs(sat, series, tolerance, options, |index, hold_out| {
        let epoch_j2000_s = series.x[index];
        match hold_out {
            HoldOut::Skipped(reason)
            | HoldOut::Predicted {
                verdict: HoldOutVerdict::NotJudged(reason),
                ..
            } => untested.push(UntestedContinuitySample {
                sat,
                epoch_j2000_s,
                reason,
            }),
            HoldOut::Predicted {
                verdict: HoldOutVerdict::Passed,
                ..
            } => report.residuals_checked += 1,
            HoldOut::Predicted {
                nodes,
                residual_m,
                verdict: HoldOutVerdict::Exceeds { tolerance_m },
            } => {
                report.residuals_checked += 1;
                defects.push(ContinuityDefect::HoldOutResidual {
                    sat,
                    epoch_j2000_s,
                    preceding_j2000_s: series.x[index - 1],
                    residual_m,
                    tolerance_m,
                    node_epochs_j2000_s: nodes.to_vec(),
                });
            }
        }
    });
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
/// its prediction selects. Such an extrapolation misses an unperturbed orbit by
/// up to hundreds of metres at 900 s, so the sample is counted as skipped.
///
/// `visit` gets the index of each sample in `series` and what becomes of it.
fn hold_outs(
    sat: GnssSatelliteId,
    series: &OrderedSeries,
    tolerance: &SampleTolerance<'_>,
    options: &ContinuityOptions,
    mut visit: impl FnMut(usize, HoldOut<'_>),
) {
    let gap_threshold_factor = options.interpolation.gap_threshold_factor();
    let interior = series.len().saturating_sub(2);
    if interior == 0 {
        // Only endpoints exist; nothing can be held out with a neighbour on both
        // sides. Counted as skipped so the caller can see the check did not run.
        for index in 0..series.len() {
            visit(index, HoldOut::Skipped(UntestedSampleReason::NoPrediction));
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
                visit(index, HoldOut::Skipped(UntestedSampleReason::NoPrediction));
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
                    if !inside {
                        visit(index, HoldOut::Skipped(UntestedSampleReason::OutsideNodes));
                        continue;
                    }
                    let predicted = [state.position.x_m, state.position.y_m, state.position.z_m];
                    let residual_m = distance_m(predicted, series.pos_m[index]);
                    visit(
                        index,
                        HoldOut::Predicted {
                            nodes,
                            residual_m,
                            verdict: HoldOutVerdict::of(tolerance.at(nodes, query), residual_m),
                        },
                    );
                }
                Err(_) => {
                    // The retained neighbourhood is not interpolatable at this
                    // epoch - a real coverage gap in the product, not an artifact
                    // of the hold-out. Not a defect of the data, but not a pass
                    // either, so it is counted rather than dropped.
                    visit(index, HoldOut::Skipped(UntestedSampleReason::NoPrediction));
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
