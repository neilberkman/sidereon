//! All-in-view and fault-tolerant subset weighted least-squares solutions.
//!
//! Computes the ENU gain matrices $S^{(k)}$, integrity standard deviations
//! $\sigma_q^{(k)}$, worst-case nominal bias bounds $b_q^{(k)}$, solution
//! separation standard deviations $\sigma_{\text{ss},q}^{(k)}$, and all-in-view
//! accuracy standard deviations $\sigma_{\text{acc},q}$ defined by:
//! - EU-US Working Group C, ARAIM Technical Subgroup, *WG-C Advanced RAIM
//!   Technical Subgroup Reference Airborne Algorithm Description Document*
//!   (ADD), Version 3.1, June 20, 2019:
//!   Section 4.5 Eqs. (11)–(13) (pp. 10–11), Section 4.6 "Filtering the
//!   subsets" Eq. (20) (pp. 12–13), Section 4.7 Eqs. (21)–(26) (pp. 13–14),
//!   and Section 4.10 Eq. (40) (p. 17).
//! - EU-U.S. Cooperation on Satellite Navigation, Working Group C – ARAIM
//!   Technical Subgroup, *Milestone 3 Report*, Final Version, February 25,
//!   2016, Annex A Sections A.III.7.1 & A.III.8 Eqs. (11)–(17) (pp. 81–82).
//!
//! ## Position solution
//!
//! Every row has one clock column, so the clocks are eliminated first. With
//! `w_i` the weight and `g_i` the ENU part of row `i`, and `m_c` the weighted
//! mean of `g_i` over the kept rows of clock `c`, the position part of the
//! normal equations and its gain are
//!
//! ```text
//! N = sum_c sum_{i in c} w_i (g_i - m_c) (g_i - m_c)^T
//! S_i = N^-1 w_i (g_i - m_c)
//! ```
//!
//! and `N^-1` is the ENU block of `(G^T W G)^-1`. Each subset is solved from its
//! own rows; the sums of a clock that loses no satellite are those of the
//! all-in-view solution.
//!
//! The change of a gain is `S_i^(k) - S_i`. Where a mode removes satellites of
//! little weight, the two terms agree in many digits. With `E` the removed rows,
//! `u_j = (N^(k))^-1 w_j (g_j - m_c^(k))` and `R` the matrix that takes the
//! ranges to their residuals in the all-in-view solution, it is also
//!
//! ```text
//! S_i^(k) - S_i = -sum_{j in E} u_j R_ji
//! R_ji = [i = j] - [i, j on one clock c] w_i / W_c - (g_j - m_c) S_i
//! ```
//!
//! because the normal equations of the subset are those of all rows minus those
//! of `E`. Here `m_c^(k)` is the mean over the kept rows of the clock of `j`, or
//! any vector if none is kept: the residuals of a whole clock have the weighted
//! sum zero.
//!
//! Very uneven weights and subsets close to one cone cost these forms many
//! digits. Where their bounds are wide, the numbers come from the form in
//! `graded` instead.
//!
//! ## Modes with the same position solution
//!
//! When all kept satellites of a clock have the same line of sight, and so
//! always when only one is left, they determine this clock and nothing else:
//! their `g_i - m_c` and gains are zero. The position solution therefore depends
//! only on the other kept rows, the position rows, and so does the separation,
//! where a gain of zero and a removed row enter alike. Modes with the same
//! position rows form one class with one set of numbers. Examples are a mode
//! with and without a satellite that is alone on its clock, and the loss of
//! either or both satellites of a constellation of two. The class of the
//! fault-free mode has a separation of exactly zero.
//!
//! ## Which subsets give a position
//!
//! A subset gives no position when a direction exists along which all lines of
//! sight of each clock have the same component. With `e_i` the line-of-sight
//! vectors of the kept rows and `n_c` their unweighted mean over clock `c`, the
//! test is on the smallest eigenvalue of
//!
//! ```text
//! M = sum_c sum_{i in c} (e_i - n_c) (e_i - n_c)^T
//! ```
//!
//! which is the smallest sum of squared deviations over all directions. The
//! subset is rank deficient when that eigenvalue is at most the square of
//! `RANK_DEVIATION`, `2^-46`. The comparison is that of the exact numbers for
//! the given doubles, so it depends neither on rounding nor on the order or the
//! weights of the satellites.

use std::cell::{Cell, OnceCell, RefCell};
use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

use smallvec::SmallVec;

use crate::id::GnssSystem;
use crate::quality::{DEFAULT_VARIANCE_A_M, DEFAULT_VARIANCE_B_M};

use super::exact::{Arithmetic, Digits, Enclosure, Interval, Real, Undecided};
use super::fault_modes::{no_memory, EnumeratedMode};
use super::graded::{Graded, GradedRow};
use super::ism::{EffectiveIsm, Ism};
use super::residue::Residue;
use super::{clock_system_for_row, listed, AraimError, AraimGeometry, Stop, MAX_SIGMA_RATIO};

/// Root sum square of the deviations of the line-of-sight components along one
/// direction, up to which these components count as equal: `2^-46`, about
/// `1.4e-14`. Unit vectors in doubles carry errors of a few `1e-16` per
/// component, so satellites on one cone stay below this value after rounding.
const RANK_DEVIATION: f64 = 1.0 / 70_368_744_177_664.0;

/// Relative half width of a separation variance above which the residuals are
/// tried as well. A rounding of the root needs `2^-53`.
const LOOSE_VARIANCE: f64 = 1.0 / 1_208_925_819_614_629_174_706_176.0;

/// Geometry metrics of the modes with one position solution, per ENU axis.
#[derive(Debug, Clone)]
pub(super) struct SubsetMetric<T> {
    pub sigma_int: [T; 3],
    pub bias: [T; 3],
    pub sigma_ss: [T; 3],
}

/// Which rows of the geometry belong to which clock. The numbers are those of
/// the input, so every question about them has an exact answer.
#[derive(Debug, Clone)]
pub(super) struct Layout {
    /// Per row its clock and its line of sight.
    rows: SmallVec<[(usize, [f64; 3]); 32]>,
    clocks: usize,
}

/// The rows that a class of modes keeps.
type Kept = SmallVec<[bool; 32]>;

/// The classes of the enumerated fault modes.
#[derive(Debug, Clone)]
pub(super) struct Classes {
    /// The class of each mode: an index into `kept`. The fault-free mode is in
    /// class 0.
    pub of_modes: Vec<usize>,
    /// Per class the kept rows of its first mode; `None` where they give no
    /// position.
    kept: Vec<Option<Kept>>,
}

impl Classes {
    /// Assign the enumerated modes to classes.
    pub(super) fn new<T>(
        geometry: &AraimGeometry,
        layout: &Layout,
        modes: &[EnumeratedMode<T>],
    ) -> Result<Self, Stop> {
        let mut kept: Kept = SmallVec::from_elem(true, layout.rows.len());
        if !has_position(layout, &kept)? {
            return Err(AraimError::InsufficientGeometry.into());
        }
        let position_rows = PositionRows::new(layout);
        let mut classes = Self {
            of_modes: Vec::new(),
            kept: vec![Some(kept.clone())],
        };
        classes
            .of_modes
            .try_reserve_exact(modes.len())
            .map_err(no_memory)?;
        classes.of_modes.push(0);
        let mut known = HashMap::new();
        known.try_reserve(modes.len()).map_err(no_memory)?;
        known.insert(position_rows.of(&kept), 0);
        for mode in modes.iter().skip(1) {
            for (kept, row) in kept.iter_mut().zip(&geometry.rows) {
                *kept = !mode.excludes_row(row.id, row.system);
            }
            let class = match known.entry(position_rows.of(&kept)) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let has_position = has_position(layout, &kept)?;
                    classes.kept.try_reserve(1).map_err(no_memory)?;
                    classes.kept.push(has_position.then(|| kept.clone()));
                    *entry.insert(classes.kept.len() - 1)
                }
            };
            classes.of_modes.push(class);
        }
        Ok(classes)
    }

    pub(super) fn len(&self) -> usize {
        self.kept.len()
    }

    /// Whether the kept rows of a class give a position.
    pub(super) fn has_position(&self, class: usize) -> bool {
        self.kept[class].is_some()
    }
}

/// Relative half width above which the form for uneven weights is tried, and the
/// size of a separation variance relative to `sigma_int^2` below which it is not.
const OPEN_NUMBER: f64 = 1.0 / 1_180_591_620_717_411_303_424.0;
const NO_VARIANCE: f64 = 1.0e-55;

/// The rows in the form for uneven weights, with the all-in-view solution.
struct GradedModel<T> {
    rows: Vec<GradedRow<T>>,
    full: FullGraded<T>,
}

struct FullGraded<T> {
    solution: Graded<T>,
    gains: Vec<[T; 3]>,
    /// Per removed row `j` all `R_ji`, computed when first needed.
    residuals: Vec<OnceCell<Vec<T>>>,
}

/// The rows in one number type, with the all-in-view solution.
struct Model<T: Arithmetic> {
    /// Minus the ENU unit vectors in ECEF coordinates.
    axes: [[T; 3]; 3],
    graded: OnceCell<Option<GradedModel<T>>>,
    context: T::Context,
    rows: Rows<T>,
    clocks: usize,
    full: Solution<T>,
}

impl<T: Arithmetic> Model<T> {
    /// From already-validated geometry and effective ISM rows.
    fn new(
        context: T::Context,
        geometry: &AraimGeometry,
        layout: &Layout,
        effective: &[EffectiveIsm],
    ) -> Self {
        let axes = enu_axes(context, geometry);
        let rows = design_rows::<T>(context, &axes, layout, effective);
        let kept: Kept = SmallVec::from_elem(true, rows.len());
        let full = Solution::new(context, &rows, &kept, layout.clocks, None);
        Self {
            axes,
            graded: OnceCell::new(),
            context,
            rows,
            clocks: layout.clocks,
            full,
        }
    }

    fn solution(&self, kept: &[bool]) -> Solution<T> {
        let full = Some(&self.full);
        Solution::new(self.context, &self.rows, kept, self.clocks, full)
    }

    /// The accuracy variances per axis with the gains of the all-in-view
    /// solution.
    fn accuracy_variances(&self, gains: &[[T; 3]]) -> [T; 3] {
        let mut variances = zeros::<T>(self.context);
        for (row, gain) in self.rows.iter().zip(gains) {
            add_variance(&mut variances, gain, &row.variance_acc);
        }
        variances
    }

    /// The variances of the separation of a subset from the all-in-view
    /// solution.
    fn separation_variances(&self, subset: &Solution<T>) -> [T; 3] {
        let mut variances = zeros::<T>(self.context);
        let gains = subset.gains.iter().zip(&self.full.gains);
        for (row, (gain, full_gain)) in self.rows.iter().zip(gains) {
            let separation = std::array::from_fn(|axis| gain[axis].sub(&full_gain[axis]));
            add_variance(&mut variances, &separation, &row.variance_acc);
        }
        variances
    }
}

impl<T: Real> Model<T> {
    fn graded(&self) -> Option<&GradedModel<T>> {
        let new = || {
            let rows: Vec<GradedRow<T>> = self
                .rows
                .iter()
                .map(|row| GradedRow {
                    clock: row.clock,
                    line_of_sight: row.line_of_sight,
                    root_weight: row.weight.sqrt(),
                })
                .collect();
            let all: Kept = SmallVec::from_elem(true, rows.len());
            let solution = Graded::new(self.context, &rows, &all, self.clocks, &self.axes)?;
            let gains = (0..rows.len())
                .map(|index| solution.gain(self.context, &rows, index))
                .collect();
            let full = FullGraded {
                solution,
                gains,
                residuals: vec![OnceCell::new(); rows.len()],
            };
            Some(GradedModel { rows, full })
        };
        self.graded.get_or_init(new).as_ref()
    }
}

/// The geometry in one number type with bounds.
pub(super) struct View<T: Real> {
    model: Model<T>,
    all_in_view: SubsetMetric<T>,
    pub sigma_acc_h: T,
    pub sigma_acc_v: T,
}

impl<T: Real> View<T> {
    fn new(
        context: T::Context,
        geometry: &AraimGeometry,
        layout: &Layout,
        effective: &[EffectiveIsm],
    ) -> Self {
        let model = Model::<T>::new(context, geometry, layout, effective);
        let all: Kept = SmallVec::from_elem(true, model.rows.len());
        let all_in_view = SubsetMetric {
            sigma_ss: zeros(context),
            ..subset_metric(&model, &all, &model.full)
        };
        let mut accuracy = model.accuracy_variances(&model.full.gains);
        if accuracy.iter().any(is_open) {
            if let Some(graded) = model.graded() {
                keep_closer(&mut accuracy, model.accuracy_variances(&graded.full.gains));
            }
        }
        let [east, north, up] = accuracy;
        Self {
            all_in_view,
            model,
            sigma_acc_h: east.add(&north).sqrt(),
            sigma_acc_v: up.sqrt(),
        }
    }

    /// The numbers of one class, or `None` if it gives no position.
    pub(super) fn metric(&self, classes: &Classes, class: usize) -> Option<SubsetMetric<T>> {
        let kept = classes.kept[class].as_ref()?;
        Some(if class == 0 {
            self.all_in_view.clone()
        } else {
            subset_metric(&self.model, kept, &self.model.solution(kept))
        })
    }

    /// The signs of the gains of one class, `None` where they stay open.
    fn gain_signs(&self, kept: &[bool]) -> Vec<[Option<Ordering>; 3]> {
        let gains = self.model.solution(kept).gains;
        gains
            .iter()
            .map(|gain| [0, 1, 2].map(|axis| gain[axis].sign().ok()))
            .collect()
    }
}

/// One of the numbers of [`SubsetMetric`], or an accuracy sigma of the
/// all-in-view solution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Quantity {
    SigmaInt(usize),
    Bias(usize),
    SigmaSs(usize),
    SigmaAccH,
    SigmaAccV,
}

/// The residues of the numbers of one class: of the squares of the sigmas, and of
/// the bias, whose terms take their signs from the types with bounds.
#[derive(Debug, Clone)]
struct ClassResidues {
    variance_int: [Residue; 3],
    variance_ss: [Residue; 3],
    gains: Vec<[Residue; 3]>,
    /// Computed when it is needed, because it takes the signs of the gains.
    bias: OnceCell<Result<[Residue; 3], Undecided>>,
}

/// The numbers of single classes by the index of the precision and the class.
type FineMetrics = HashMap<(usize, usize), Rc<SubsetMetric<Interval>>>;

/// The geometry in every number type. All but the first are computed when they
/// are needed.
pub(super) struct Views<'a> {
    geometry: &'a AraimGeometry,
    layout: &'a Layout,
    effective: &'a [EffectiveIsm],
    pub classes: &'a Classes,
    pub precisions: &'a [Digits],
    pub narrow: View<Enclosure>,
    wide: Vec<OnceCell<View<Interval>>>,
    /// In [`Digits::FINEST`].
    finest: OnceCell<View<Interval>>,
    fine_metrics: RefCell<FineMetrics>,
    /// Set when two different jumps are found that only [`Digits::WIDEST`] or more
    /// digits separate.
    has_close_jumps: Cell<bool>,
    residues: OnceCell<Model<Residue>>,
    of_classes: OnceCell<Vec<OnceCell<ClassResidues>>>,
}

impl<'a> Views<'a> {
    pub(super) fn new(
        geometry: &'a AraimGeometry,
        layout: &'a Layout,
        effective: &'a [EffectiveIsm],
        classes: &'a Classes,
        precisions: &'a [Digits],
    ) -> Self {
        Self {
            geometry,
            layout,
            effective,
            classes,
            precisions,
            narrow: View::new((), geometry, layout, effective),
            wide: precisions.iter().map(|_| OnceCell::new()).collect(),
            finest: OnceCell::new(),
            fine_metrics: RefCell::default(),
            has_close_jumps: Cell::new(false),
            residues: OnceCell::new(),
            of_classes: OnceCell::new(),
        }
    }

    /// The geometry in `self.precisions[index]`.
    pub(super) fn wide(&self, index: usize) -> &View<Interval> {
        self.wide[index].get_or_init(|| {
            let digits = self.precisions[index];
            View::new(digits, self.geometry, self.layout, self.effective)
        })
    }

    /// The numbers of a class in `self.precisions[index]`, or in
    /// [`Digits::FINEST`] after the last of them.
    fn fine_metric(
        &self,
        index: usize,
        class: usize,
    ) -> Result<Rc<SubsetMetric<Interval>>, Undecided> {
        if let Some(metric) = self.fine_metrics.borrow().get(&(index, class)) {
            return Ok(Rc::clone(metric));
        }
        let view = if index < self.precisions.len() {
            self.wide(index)
        } else {
            self.finest.get_or_init(|| {
                View::new(Digits::FINEST, self.geometry, self.layout, self.effective)
            })
        };
        let metric = Rc::new(view.metric(self.classes, class).ok_or(Undecided)?);
        let mut known = self.fine_metrics.borrow_mut();
        known.insert((index, class), Rc::clone(&metric));
        Ok(metric)
    }

    /// Whether different jumps were met that 4096 bits do not separate. An answer
    /// that may take them as equal does not hold then.
    pub(super) fn has_close_jumps(&self) -> bool {
        self.has_close_jumps.get()
    }

    fn residues(&self) -> &Model<Residue> {
        self.residues
            .get_or_init(|| Model::new((), self.geometry, self.layout, self.effective))
    }

    /// The residues of a class with a position.
    fn of_class(&self, class: usize) -> Result<&ClassResidues, Undecided> {
        let kept = self.classes.kept[class].as_ref().ok_or(Undecided)?;
        let known = match self.of_classes.get() {
            Some(known) => known,
            None => {
                let none_known = listed((0..self.classes.len()).map(|_| OnceCell::new()));
                let none_known = none_known.map_err(|_| Undecided)?;
                self.of_classes.get_or_init(|| none_known)
            }
        };
        Ok(known[class].get_or_init(|| {
            let model = self.residues();
            let subset = model.solution(kept);
            ClassResidues {
                variance_int: [0, 3, 5].map(|diagonal| subset.covariance[diagonal]),
                variance_ss: model.separation_variances(&subset),
                gains: subset.gains,
                bias: OnceCell::new(),
            }
        }))
    }

    fn bias_residue(&self, class: usize, axis: usize) -> Result<Residue, Undecided> {
        let residues = self.of_class(class)?;
        let kept = self.classes.kept[class].as_ref().ok_or(Undecided)?;
        let new = || self.new_bias_residues(kept, &residues.gains);
        residues.bias.get_or_init(new).map(|bias| bias[axis])
    }

    fn new_bias_residues(
        &self,
        kept: &[bool],
        gains: &[[Residue; 3]],
    ) -> Result<[Residue; 3], Undecided> {
        let mut known = self.narrow.gain_signs(kept);
        let mut next = 0;
        let mut bias = zeros::<Residue>(());
        for (index, row) in self.effective.iter().enumerate() {
            if row.b_nom_m == 0.0 || !kept[index] {
                continue;
            }
            let range_bias = Residue::from_f64((), row.b_nom_m);
            for axis in 0..3 {
                let gain = &gains[index][axis];
                if gain.is_zero()? {
                    continue;
                }
                // The gain is not zero, so enough digits show its sign.
                let sign = loop {
                    if let Some(sign) = known[index][axis] {
                        break sign;
                    }
                    if next == self.precisions.len() {
                        return Err(Undecided);
                    }
                    known = self.wide(next).gain_signs(kept);
                    next += 1;
                };
                let term = gain.mul(&range_bias);
                bias[axis] = if sign == Ordering::Less {
                    bias[axis].sub(&term)
                } else {
                    bias[axis].add(&term)
                };
            }
        }
        Ok(bias)
    }

    /// Whether two classes have the same separation and the same bias on an axis,
    /// and so the same jump `K sigma_ss + b`.
    ///
    /// The factor `K` is the quantile of a rational probability. Different pairs
    /// can only give one jump if `K` is the quotient of two numbers of the
    /// geometry, which no digits would show; they are not taken as equal here.
    pub(super) fn is_same_jump(&self, axis: usize, a: usize, b: usize) -> Result<bool, Undecided> {
        if a == b {
            return Ok(true);
        }
        let separation = |class| Ok(&self.of_class(class)?.variance_ss[axis]);
        if !separation(a)?.is_same(separation(b)?)? {
            return Ok(false);
        }
        self.bias_residue(a, axis)?
            .is_same(&self.bias_residue(b, axis)?)
    }

    /// `K (sigma_ss - sigma_ss') + b - b'` for two classes with different jumps,
    /// where `factor` is `K`, or `None` for thresholds of zero.
    ///
    /// The geometry gets as many digits as the differences take, and `K` keeps
    /// those that it has. This leaves the sum open only if the two differences
    /// have opposite signs and nearly cancel.
    pub(super) fn difference_of_jumps(
        &self,
        axis: usize,
        a: usize,
        b: usize,
        factor: Option<&Interval>,
    ) -> Result<Interval, Undecided> {
        if self.precisions.is_empty() {
            return Err(Undecided);
        }
        let separations = (
            &self.of_class(a)?.variance_ss[axis],
            &self.of_class(b)?.variance_ss[axis],
        );
        let factor = factor.filter(|_| separations.0.is_same(separations.1) != Ok(true));
        let has_one_bias = self
            .bias_residue(a, axis)
            .and_then(|bias| bias.is_same(&self.bias_residue(b, axis)?))
            == Ok(true);
        for index in 0..=self.precisions.len() {
            let digits = self
                .precisions
                .get(index)
                .copied()
                .unwrap_or(Digits::FINEST);
            if digits.may_equate_too_early() {
                // As many digits have just left it open.
                self.has_close_jumps.set(true);
                continue;
            }
            let (a, b) = (self.fine_metric(index, a)?, self.fine_metric(index, b)?);
            let mut parts: SmallVec<[Interval; 2]> = SmallVec::new();
            if let Some(factor) = factor {
                let difference = a.sigma_ss[axis].sub(&b.sigma_ss[axis]);
                if !difference.has_bits(60) {
                    continue;
                }
                parts.push(difference.mul(&factor.in_context(digits)));
            }
            if !has_one_bias {
                let difference = a.bias[axis].sub(&b.bias[axis]);
                if !difference.has_bits(60) {
                    continue;
                }
                parts.push(difference);
            }
            let sum = match &parts[..] {
                [] => return Err(Undecided),
                [part] => part.clone(),
                [first, second, ..] => first.add(second),
            };
            return sum.sign().map(|_| sum);
        }
        Err(Undecided)
    }

    /// Whether the jump of `class` is as many sigmas above the offset of `other` as
    /// the quantile `K` of the thresholds, provided that the digits do not exclude
    /// it. With equal biases this is `sigma_ss = sigma_ss' + sigma_int'`, where the
    /// fault-free mode has a separation of zero.
    pub(super) fn is_quantile_above(
        &self,
        axis: usize,
        class: usize,
        other: usize,
    ) -> Result<bool, Undecided> {
        let (jump, term) = (self.of_class(class)?, self.of_class(other)?);
        // a = b + c for square roots means (a^2 - b^2 - c^2)^2 = 4 b^2 c^2.
        let (b, c) = (&term.variance_ss[axis], &term.variance_int[axis]);
        let left = jump.variance_ss[axis].sub(b).sub(c).square();
        if !left.is_same(&b.mul(c).mul_f64(4.0))? {
            return Ok(false);
        }
        self.bias_residue(class, axis)?
            .is_same(&self.bias_residue(other, axis)?)
    }

    /// Whether a number of a class is exactly `high + low`. It is taken as not
    /// negative.
    pub(super) fn is_exactly(
        &self,
        class: usize,
        quantity: Quantity,
        (high, low): (f64, f64),
    ) -> Result<bool, Undecided> {
        let value = Residue::from_f64((), high).add(&Residue::from_f64((), low));
        let square = value.square();
        match quantity {
            Quantity::SigmaInt(axis) => self.of_class(class)?.variance_int[axis].is_same(&square),
            Quantity::SigmaSs(axis) => self.of_class(class)?.variance_ss[axis].is_same(&square),
            Quantity::Bias(axis) => self.bias_residue(class, axis)?.is_same(&value),
            Quantity::SigmaAccH => {
                let model = self.residues();
                let [east, north, _] = model.accuracy_variances(&model.full.gains);
                east.add(&north).is_same(&square)
            }
            Quantity::SigmaAccV => {
                let model = self.residues();
                model.accuracy_variances(&model.full.gains)[2].is_same(&square)
            }
        }
    }

    /// The residue of the jump of a class whose separation is zero, which is its
    /// bias; `None` for all others.
    pub(super) fn plain_jump(
        &self,
        axis: usize,
        class: usize,
    ) -> Result<Option<Residue>, Undecided> {
        if !self.of_class(class)?.variance_ss[axis].is_zero()? {
            return Ok(None);
        }
        self.bias_residue(class, axis).map(Some)
    }
}

/// The numbers of all classes in one number type.
///
/// They may start as the sets of double-double arithmetic. Such a set holds for
/// every type, and [`Metrics::refine`] replaces it by a narrower one where the
/// solver asks for it.
pub(super) struct Metrics<'a, T: Real> {
    view: &'a View<T>,
    classes: &'a Classes,
    values: Vec<Option<SubsetMetric<T>>>,
    is_refined: Vec<bool>,
    /// See [`Metrics::refine_to`]. `None` when all classes are refined.
    refined_to: Option<f64>,
}

impl<'a, T: Real> Metrics<'a, T> {
    /// All numbers from `view`.
    pub(super) fn new(view: &'a View<T>, classes: &'a Classes) -> Result<Self, Stop> {
        Ok(Self {
            view,
            classes,
            values: listed((0..classes.len()).map(|class| view.metric(classes, class)))?,
            is_refined: listed((0..classes.len()).map(|_| true))?,
            refined_to: None,
        })
    }

    pub(super) fn get(&self, class: usize) -> Option<&SubsetMetric<T>> {
        self.values[class].as_ref()
    }

    /// Take the numbers of a class from `view`. Returns whether this changes
    /// them.
    pub(super) fn refine(&mut self, class: usize) -> bool {
        if self.is_refined[class] {
            return false;
        }
        self.values[class] = self.view.metric(self.classes, class);
        self.is_refined[class] = true;
        true
    }

    /// From now on the solver refines the classes that change the risk by more
    /// than `2^-bits` of the target; `None` refines all of them here.
    pub(super) fn refine_to(&mut self, bits: Option<f64>) {
        self.refined_to = bits;
        if bits.is_none() {
            for class in 0..self.values.len() {
                self.refine(class);
            }
        }
    }

    pub(super) fn refined_to(&self) -> Option<f64> {
        self.refined_to
    }
}

impl<'a> Metrics<'a, Interval> {
    /// The sets of `narrow`, to be refined from `view`. A class with a number that
    /// has no bounds in `narrow` is refined here.
    pub(super) fn from_enclosures(
        digits: Digits,
        view: &'a View<Interval>,
        narrow: &Metrics<'a, Enclosure>,
    ) -> Result<Self, Stop> {
        let wide =
            |values: &[Enclosure; 3]| values.map(|value| Interval::from_enclosure(digits, value));
        let values = listed(narrow.values.iter().map(|metric| {
            metric.as_ref().map(|metric| SubsetMetric {
                sigma_int: wide(&metric.sigma_int),
                bias: wide(&metric.bias),
                sigma_ss: wide(&metric.sigma_ss),
            })
        }))?;
        let mut metrics = Self {
            view,
            classes: narrow.classes,
            is_refined: listed(values.iter().map(|_| false))?,
            refined_to: Some(0.0),
            values,
        };
        for class in 0..metrics.values.len() {
            let has_bounds = |metric: &SubsetMetric<Interval>| {
                let numbers = metric.sigma_int.iter().chain(&metric.bias);
                let mut numbers = numbers.chain(&metric.sigma_ss);
                numbers.all(|number| number.radius().is_finite())
                    && metric.sigma_int.iter().all(|sigma| sigma.approx() > 0.0)
            };
            if !metrics.values[class].as_ref().is_none_or(has_bounds) {
                metrics.refine(class);
            }
        }
        Ok(metrics)
    }
}

#[derive(Debug, Clone)]
struct Row<T> {
    clock: usize,
    line_of_sight: [f64; 3],
    /// ENU part of the design row.
    enu: [T; 3],
    /// `1 / sigma_int^2`.
    weight: T,
    /// `sigma_acc^2`.
    variance_acc: T,
    bias: f64,
}

type Rows<T> = SmallVec<[Row<T>; 32]>;

/// Upper triangle `[ee, en, eu, nn, nu, uu]` of a symmetric matrix.
type Symmetric<T> = [T; 6];

/// Finds the position rows of a subset.
struct PositionRows {
    clocks: usize,
    /// Per row its clock and the first row of this clock with the same line of
    /// sight.
    rows: SmallVec<[(usize, usize); 32]>,
}

impl PositionRows {
    fn new(layout: &Layout) -> Self {
        let rows = &layout.rows;
        let first = |row| rows.iter().position(|other| other == row).unwrap_or(0);
        Self {
            clocks: layout.clocks,
            rows: rows.iter().map(|row| (row.0, first(row))).collect(),
        }
    }

    /// One bit per row: the kept rows without those of the clocks on which all
    /// kept rows have one line of sight.
    fn of(&self, kept: &[bool]) -> SmallVec<[u64; 2]> {
        let kept_rows = || (0..kept.len()).filter(|&index| kept[index]);
        // Per clock the line of sight of its first kept row, and whether there
        // is another one.
        let mut sights: SmallVec<[(Option<usize>, bool); 8]> =
            SmallVec::from_elem((None, false), self.clocks);
        for index in kept_rows() {
            let (clock, sight) = self.rows[index];
            let (first, differs) = &mut sights[clock];
            *differs |= *first.get_or_insert(sight) != sight;
        }
        let mut bits = SmallVec::from_elem(0, kept.len().div_ceil(64));
        for index in kept_rows().filter(|&index| sights[self.rows[index].0].1) {
            bits[index / 64] |= 1 << (index % 64);
        }
        bits
    }
}

/// The sums of one clock over its kept rows.
#[derive(Debug, Clone)]
struct ClockSums<T> {
    /// The terms of `N`.
    block: Symmetric<T>,
    /// The sum of the weights and the weighted mean of `g_i`; `None` where no
    /// row is kept.
    weight_and_mean: Option<(T, [T; 3])>,
}

/// The position solution of the kept rows.
///
/// Not inline: it is moved, and mostly holds far fewer rows than a buffer for all.
struct Solution<T> {
    clocks: Vec<ClockSums<T>>,
    /// `w_i (g_i - m_c)` of the kept rows.
    weighted: Vec<[T; 3]>,
    covariance: Symmetric<T>,
    /// Zero for the rows that are not kept.
    gains: Vec<[T; 3]>,
}

impl<T: Arithmetic> Solution<T> {
    /// With the sums of `full`, the all-in-view solution, for the clocks that
    /// lose no row.
    fn new(
        context: T::Context,
        rows: &Rows<T>,
        kept: &[bool],
        clocks: usize,
        full: Option<&Self>,
    ) -> Self {
        let mut changed: SmallVec<[bool; 8]> = SmallVec::from_elem(full.is_none(), clocks);
        for (row, &kept) in rows.iter().zip(kept) {
            changed[row.clock] |= !kept;
        }
        let zeros = zeros::<T>(context);
        let mut weighted = match full {
            Some(full) => full.weighted.clone(),
            None => vec![zeros.clone(); rows.len()],
        };
        let clocks: Vec<ClockSums<T>> = (0..clocks)
            .map(|clock| match full {
                Some(full) if !changed[clock] => full.clocks[clock].clone(),
                _ => clock_sums(context, rows, kept, clock, &mut weighted),
            })
            .collect();
        let covariance = inverse_of_sum(clocks.iter().map(|sums| &sums.block));
        let gains = weighted
            .iter()
            .zip(kept)
            .map(|(vector, &kept)| {
                if kept {
                    product(&covariance, vector)
                } else {
                    zeros.clone()
                }
            })
            .collect();
        Self {
            clocks,
            weighted,
            covariance,
            gains,
        }
    }
}

fn subset_metric<T: Real>(
    model: &Model<T>,
    kept: &[bool],
    subset: &Solution<T>,
) -> SubsetMetric<T> {
    let mut bias = zeros::<T>(model.context);
    for (row, gain) in model.rows.iter().zip(&subset.gains) {
        add_bias(&mut bias, gain, row.bias);
    }
    let mut variance_ss = model.separation_variances(subset);
    let is_loose = |variance: &T| variance.radius() > LOOSE_VARIANCE * variance.approx();
    let has_open_covariance = [0, 3, 5]
        .iter()
        .any(|&diagonal| is_open(&subset.covariance[diagonal]));
    if !has_open_covariance && variance_ss.iter().any(is_loose) {
        let other = variances_from_residuals(model, kept, subset);
        keep_closer(&mut variance_ss, other);
    }
    let mut variance_int = [0, 3, 5].map(|diagonal| subset.covariance[diagonal].clone());

    let largest = variance_int
        .iter()
        .fold(0.0_f64, |largest, variance| largest.max(variance.approx()));
    // A separation this small is zero with double-double arithmetic.
    if !largest.is_finite()
        || has_open_covariance
        || variance_ss
            .iter()
            .any(|variance| is_open(variance) && variance.magnitude() > NO_VARIANCE * largest)
    {
        if let Some(numbers) = graded_metric(model, kept) {
            keep_closer(&mut variance_int, numbers.variance_int);
            keep_closer(&mut variance_ss, numbers.variance_ss);
            keep_closer(&mut bias, numbers.bias);
        }
    }
    SubsetMetric {
        sigma_int: variance_int.map(|variance| variance.sqrt()),
        bias,
        sigma_ss: variance_ss.map(|variance| variance.sqrt()),
    }
}

/// Whether the bounds of a number are so wide that a better form may help.
fn is_open<T: Real>(value: &T) -> bool {
    value.radius() > OPEN_NUMBER * value.approx()
}

/// Replace the numbers for which `other` has closer bounds.
fn keep_closer<T: Real>(known: &mut [T; 3], other: [T; 3]) {
    for (known, other) in known.iter_mut().zip(other) {
        if other.radius() < known.radius() {
            *known = other;
        }
    }
}

/// The numbers of a class from the form for uneven weights.
struct GradedMetric<T> {
    variance_int: [T; 3],
    bias: [T; 3],
    variance_ss: [T; 3],
}

fn graded_metric<T: Real>(model: &Model<T>, kept: &[bool]) -> Option<GradedMetric<T>> {
    let context = model.context;
    let GradedModel { rows, full } = model.graded()?;
    let subset = Graded::new(context, rows, kept, model.clocks, &model.axes)?;

    let mut bias = zeros::<T>(context);
    let mut variance_ss = zeros::<T>(context);
    let gains: Vec<[T; 3]> = (0..rows.len())
        .map(|index| subset.gain(context, rows, index))
        .collect();
    for (index, row) in model.rows.iter().enumerate() {
        let separation: [T; 3] = std::array::from_fn(|axis| {
            if kept[index] {
                gains[index][axis].sub(&full.gains[index][axis])
            } else {
                full.gains[index][axis].neg()
            }
        });
        add_variance(&mut variance_ss, &separation, &row.variance_acc);
        if kept[index] {
            add_bias(&mut bias, &gains[index], row.bias);
        }
    }

    if variance_ss.iter().any(is_open) {
        let removed: SmallVec<[(usize, &Vec<T>); 16]> = (0..rows.len())
            .filter(|&index| !kept[index])
            .map(|index| {
                let new = || full.solution.residuals(context, rows, index);
                (index, full.residuals[index].get_or_init(new))
            })
            .collect();
        let mut other = zeros::<T>(context);
        for (index, row) in model.rows.iter().enumerate() {
            let separation = std::array::from_fn(|axis| {
                removed
                    .iter()
                    .fold(T::from_f64(context, 0.0), |sum, (lost, residuals)| {
                        sum.sub(&gains[*lost][axis].mul(&residuals[index]))
                    })
            });
            add_variance(&mut other, &separation, &row.variance_acc);
        }
        keep_closer(&mut variance_ss, other);
    }
    Some(GradedMetric {
        variance_int: subset.variances.clone(),
        bias,
        variance_ss,
    })
}

/// The separation variances from the residuals of the removed rows (module
/// documentation).
fn variances_from_residuals<T: Real>(
    model: &Model<T>,
    kept: &[bool],
    subset: &Solution<T>,
) -> [T; 3] {
    let Model {
        context,
        rows,
        full,
        ..
    } = model;
    let context = *context;
    let zeros = zeros::<T>(context);
    struct Removed<T> {
        index: usize,
        /// `g_j - m_c` of the all-in-view solution.
        deviation: [T; 3],
        /// `u_j`.
        influence: [T; 3],
    }
    let mut removed: SmallVec<[Removed<T>; 8]> = SmallVec::new();
    for (index, row) in rows.iter().enumerate().filter(|&(index, _)| !kept[index]) {
        let deviation_from = |sums: &ClockSums<T>| -> Option<[T; 3]> {
            let (_, mean) = sums.weight_and_mean.as_ref()?;
            Some(std::array::from_fn(|axis| row.enu[axis].sub(&mean[axis])))
        };
        let deviation = deviation_from(&full.clocks[row.clock]).expect("the clock has this row");
        // Without kept rows the mean of all rows is the vector to subtract.
        let after = deviation_from(&subset.clocks[row.clock]).unwrap_or_else(|| deviation.clone());
        let weighted = after.map(|component| component.mul(&row.weight));
        removed.push(Removed {
            index,
            deviation,
            influence: product(&subset.covariance, &weighted),
        });
    }

    let mut variances = zeros.clone();
    for (index, (row, gain)) in rows.iter().zip(&full.gains).enumerate() {
        let mut separation = zeros.clone();
        for lost in &removed {
            let mut residual = lost
                .deviation
                .iter()
                .zip(gain)
                .fold(T::from_f64(context, 0.0), |sum, (component, gain)| {
                    sum.sub(&component.mul(gain))
                });
            if rows[lost.index].clock == row.clock {
                if let Some((weight, _)) = &full.clocks[row.clock].weight_and_mean {
                    residual = residual.sub(&row.weight.div(weight));
                }
            }
            if lost.index == index {
                residual = residual.add(&T::from_f64(context, 1.0));
            }
            for (sum, component) in separation.iter_mut().zip(&lost.influence) {
                *sum = sum.sub(&component.mul(&residual));
            }
        }
        add_variance(&mut variances, &separation, &row.variance_acc);
    }
    variances
}

impl Layout {
    pub(super) fn new(geometry: &AraimGeometry) -> Self {
        let mut clocks: SmallVec<[GnssSystem; 8]> = SmallVec::new();
        let rows = geometry
            .rows
            .iter()
            .map(|row| {
                let system = clock_system_for_row(row.system, &geometry.clock_systems);
                let clock = clocks.iter().position(|&known| known == system);
                let clock = clock.unwrap_or_else(|| {
                    clocks.push(system);
                    clocks.len() - 1
                });
                let los = row.line_of_sight;
                (clock, [los.e_x, los.e_y, los.e_z])
            })
            .collect();
        Self {
            rows,
            clocks: clocks.len(),
        }
    }
}

/// Minus the east, north and up unit vectors in ECEF coordinates.
fn enu_axes<T: Arithmetic>(context: T::Context, geometry: &AraimGeometry) -> [[T; 3]; 3] {
    let (sin_lat, cos_lat) = T::sin_cos(context, geometry.receiver.lat_rad);
    let (sin_lon, cos_lon) = T::sin_cos(context, geometry.receiver.lon_rad);
    [
        [sin_lon.clone(), cos_lon.neg(), T::from_f64(context, 0.0)],
        [sin_lat.mul(&cos_lon), sin_lat.mul(&sin_lon), cos_lat.neg()],
        [
            cos_lat.mul(&cos_lon).neg(),
            cos_lat.mul(&sin_lon).neg(),
            sin_lat.neg(),
        ],
    ]
}

/// The rows of `G`, `W` and `C_acc` in ENU coordinates (ADD v3.1 Eqs. (12)–(13)).
/// The rows of `G` hold minus the line of sight, as the axes do.
fn design_rows<T: Arithmetic>(
    context: T::Context,
    axes: &[[T; 3]; 3],
    layout: &Layout,
    effective: &[EffectiveIsm],
) -> Rows<T> {
    let mut rows = Rows::with_capacity(layout.rows.len());
    for (&(clock, line_of_sight), model) in layout.rows.iter().zip(effective) {
        let (variance_int, variance_acc) = range_variances(context, model);
        rows.push(Row {
            clock,
            line_of_sight,
            enu: std::array::from_fn(|axis| {
                let [x, y, z] = &axes[axis];
                x.mul_f64(line_of_sight[0])
                    .add(&y.mul_f64(line_of_sight[1]))
                    .add(&z.mul_f64(line_of_sight[2]))
            }),
            weight: T::from_f64(context, 1.0).div(&variance_int),
            variance_acc,
            bias: model.b_nom_m,
        });
    }
    rows
}

/// The integrity and accuracy variances of one range: the squares of the given
/// effective sigmas, or the URA and URE variances plus the default local
/// variance `a^2 + b^2 / sin^2(elevation)`.
fn range_variances<T: Arithmetic>(context: T::Context, model: &EffectiveIsm) -> (T, T) {
    let squared = |value: f64| T::from_f64(context, value).square();
    match model.local {
        None => (squared(model.sigma_int_m), squared(model.sigma_acc_m)),
        Some(local) => {
            let (sine, _) = T::sin_cos(context, local.elevation_rad);
            let variance = squared(DEFAULT_VARIANCE_A_M)
                .add(&squared(DEFAULT_VARIANCE_B_M).div(&sine.square()));
            (
                squared(local.sigma_ura_m).add(&variance),
                squared(local.sigma_ure_m).add(&variance),
            )
        }
    }
}

/// Whether the kept rows determine a position: the test of the module
/// documentation.
fn has_position(layout: &Layout, kept: &[bool]) -> Result<bool, Undecided> {
    // Per clock: the number of kept rows and the sum of their lines of sight.
    let mut sums: SmallVec<[(f64, [f64; 3]); 8]> =
        SmallVec::from_elem((0.0, [0.0; 3]), layout.clocks);
    let kept_rows = layout.rows.iter().zip(kept).filter(|(_, &kept)| kept);
    let mut moment = [0.0; 6];
    let mut kept_count = 0;
    for (&(clock, [x, y, z]), _) in kept_rows {
        let (count, sum) = &mut sums[clock];
        *count += 1.0;
        kept_count += 1;
        sum[0] += x;
        sum[1] += y;
        sum[2] += z;
        for (entry, value) in moment
            .iter_mut()
            .zip([x * x, x * y, x * z, y * y, y * z, z * z])
        {
            *entry += value;
        }
    }
    let active = sums.iter().filter(|(count, _)| *count > 0.0).count();
    if kept_count < 3 + active {
        return Ok(false);
    }

    // In doubles first. The smallest eigenvalue is at least `4 det / trace^2`,
    // so a determinant this large is far above the threshold and above the
    // rounding of its terms.
    for &(count, [x, y, z]) in sums.iter().filter(|(count, _)| *count > 0.0) {
        for (entry, value) in moment
            .iter_mut()
            .zip([x * x, x * y, x * z, y * y, y * z, z * z])
        {
            *entry -= value / count;
        }
    }
    let [xx, xy, xz, yy, yz, zz] = moment;
    let trace = xx + yy + zz;
    let determinant =
        xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz);
    if trace > 1.0e-3 && determinant > 1.0e-9 * trace * trace * trace {
        return Ok(true);
    }

    let counts: SmallVec<[f64; 8]> = sums.iter().map(|(count, _)| *count).collect();
    is_above_rank_threshold::<Enclosure>((), layout, kept, &counts).or_else(|Undecided| {
        is_above_rank_threshold::<Interval>(Digits::ALL, layout, kept, &counts)
    })
}

/// Is `M - RANK_DEVIATION^2 I` positive definite? Its leading minors tell. Times
/// the product of all `counts` of kept rows per clock, the matrix only holds
/// sums and products of doubles, so the answer with all digits is exact.
fn is_above_rank_threshold<T: Real>(
    exact: T::Context,
    layout: &Layout,
    kept: &[bool],
    counts: &[f64],
) -> Result<bool, Undecided> {
    let times_counts = |value: &T, without: Option<usize>| {
        (0..layout.clocks)
            .filter(|&clock| counts[clock] > 0.0 && Some(clock) != without)
            .fold(value.clone(), |value, clock| value.mul_f64(counts[clock]))
    };
    let mut moment: Symmetric<T> = std::array::from_fn(|_| T::from_f64(exact, 0.0));
    for clock in (0..layout.clocks).filter(|&clock| counts[clock] > 0.0) {
        let mut sum = zeros::<T>(exact);
        let kept_rows = layout.rows.iter().zip(kept);
        for ((_, sight), _) in kept_rows.filter(|((of_row, _), &kept)| kept && *of_row == clock) {
            let sight = sight.map(|value| T::from_f64(exact, value));
            let scaled = std::array::from_fn(|axis| times_counts(&sight[axis], None));
            add_outer(&mut moment, &sight, &scaled);
            for (total, component) in sum.iter_mut().zip(&sight) {
                *total = total.add(component);
            }
        }
        let scaled = std::array::from_fn(|axis| times_counts(&sum[axis], Some(clock)).neg());
        add_outer(&mut moment, &sum, &scaled);
    }
    let threshold = T::from_f64(exact, RANK_DEVIATION * RANK_DEVIATION);
    let threshold = times_counts(&threshold, None);
    for diagonal in [0, 3, 5] {
        moment[diagonal] = moment[diagonal].sub(&threshold);
    }
    let (cofactors, determinant) = cofactors(&moment);
    for minor in [&moment[0], &cofactors[5], &determinant] {
        if minor.sign()? != Ordering::Greater {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Add `a b^T`, which is symmetric, to `total`.
fn add_outer<T: Arithmetic>(total: &mut Symmetric<T>, a: &[T; 3], b: &[T; 3]) {
    for (entry, (row, column)) in
        total
            .iter_mut()
            .zip([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)])
    {
        *entry = entry.add(&a[row].mul(&b[column]));
    }
}

/// The sums over the kept rows of one clock. Writes `w_i (g_i - m_c)` of these
/// rows to `weighted`.
fn clock_sums<T: Arithmetic>(
    context: T::Context,
    rows: &Rows<T>,
    kept: &[bool],
    clock: usize,
    weighted: &mut [[T; 3]],
) -> ClockSums<T> {
    let selected = || (0..rows.len()).filter(|&index| rows[index].clock == clock && kept[index]);
    let zero = T::from_f64(context, 0.0);
    let mut block: Symmetric<T> = std::array::from_fn(|_| zero.clone());
    let Some(first) = selected().next() else {
        return ClockSums {
            block,
            weight_and_mean: None,
        };
    };
    let mut weight = zero;
    for index in selected() {
        weight = weight.add(&rows[index].weight);
    }
    // Rows with one line of sight only determine their clock.
    let sight = rows[first].line_of_sight;
    if selected().all(|index| rows[index].line_of_sight == sight) {
        for index in selected() {
            weighted[index] = zeros(context);
        }
        return ClockSums {
            block,
            weight_and_mean: Some((weight, rows[first].enu.clone())),
        };
    }

    let mut mean = zeros::<T>(context);
    for index in selected() {
        let row = &rows[index];
        for (total, component) in mean.iter_mut().zip(&row.enu) {
            *total = total.add(&row.weight.mul(component));
        }
    }
    let mean = T::quotients(mean, &weight);
    for index in selected() {
        let row = &rows[index];
        let deviation: [T; 3] = std::array::from_fn(|axis| row.enu[axis].sub(&mean[axis]));
        weighted[index] = std::array::from_fn(|axis| row.weight.mul(&deviation[axis]));
        add_outer(&mut block, &weighted[index], &deviation);
    }
    ClockSums {
        block,
        weight_and_mean: Some((weight, mean)),
    }
}

/// The cofactors and the determinant of a symmetric matrix.
fn cofactors<T: Arithmetic>(matrix: &Symmetric<T>) -> (Symmetric<T>, T) {
    let [a, b, c, d, e, f] = matrix;
    let minor = |p: &T, q: &T, r: &T, s: &T| p.mul(q).sub(&r.mul(s));
    let cofactors = [
        minor(d, f, e, e),
        minor(c, e, b, f),
        minor(b, e, c, d),
        minor(a, f, c, c),
        minor(b, c, a, e),
        minor(a, d, b, b),
    ];
    let determinant = a
        .mul(&cofactors[0])
        .add(&b.mul(&cofactors[1]))
        .add(&c.mul(&cofactors[2]));
    (cofactors, determinant)
}

/// `N^-1` from the terms of at least one clock.
fn inverse_of_sum<'a, T: Arithmetic + 'a>(
    mut blocks: impl Iterator<Item = &'a Symmetric<T>>,
) -> Symmetric<T> {
    let mut sum = blocks.next().expect("a clock").clone();
    for block in blocks {
        for (total, term) in sum.iter_mut().zip(block) {
            *total = total.add(term);
        }
    }
    let (cofactors, determinant) = cofactors(&sum);
    T::quotients(cofactors, &determinant)
}

fn zeros<T: Arithmetic>(context: T::Context) -> [T; 3] {
    std::array::from_fn(|_| T::from_f64(context, 0.0))
}

fn product<T: Arithmetic>(matrix: &Symmetric<T>, vector: &[T; 3]) -> [T; 3] {
    let [ee, en, eu, nn, nu, uu] = matrix;
    let row = |a: &T, b: &T, c: &T| {
        a.mul(&vector[0])
            .add(&b.mul(&vector[1]))
            .add(&c.mul(&vector[2]))
    };
    [row(ee, en, eu), row(en, nn, nu), row(eu, nu, uu)]
}

/// One term of the worst-case bias bound, ADD v3.1 Section 4.7 Eq. (25).
fn add_bias<T: Real>(total: &mut [T; 3], gain: &[T; 3], bias: f64) {
    if bias > 0.0 {
        for (sum, gain) in total.iter_mut().zip(gain) {
            *sum = sum.add(&gain.abs().mul_f64(bias));
        }
    }
}

/// One term of the accuracy and separation variances, ADD v3.1 Section 4.7
/// Eq. (26) and Section 4.10 Eq. (40).
fn add_variance<T: Arithmetic>(total: &mut [T; 3], gain: &[T; 3], variance: &T) {
    for (sum, gain) in total.iter_mut().zip(gain) {
        *sum = sum.add(&gain.square().mul(variance));
    }
}

/// Validate geometry dimensions, receiver geodetic coordinates, unit
/// line-of-sight vectors, elevation bounds, satellite/constellation tagging,
/// and clock-system uniqueness before ISM evaluation.
/// Whether two rows of `geometry` are of one satellite.
pub(crate) fn names_a_satellite_twice(geometry: &AraimGeometry) -> bool {
    let mut seen = BTreeSet::new();
    !geometry.rows.iter().all(|row| seen.insert(row.id))
}

pub(crate) fn validate_geometry(geometry: &AraimGeometry) -> Result<(), AraimError> {
    if geometry.clock_systems.is_empty() {
        return Err(AraimError::InsufficientGeometry);
    }
    for (idx, system) in geometry.clock_systems.iter().enumerate() {
        if geometry.clock_systems[..idx].contains(system) {
            return Err(AraimError::InsufficientGeometry);
        }
    }
    if geometry.rows.len() < 3 + geometry.clock_systems.len() {
        return Err(AraimError::InsufficientGeometry);
    }
    if !geometry.receiver.lat_rad.is_finite()
        || !geometry.receiver.lon_rad.is_finite()
        || !geometry.receiver.height_m.is_finite()
    {
        return Err(AraimError::InsufficientGeometry);
    }

    if geometry.rows.len() <= 64 {
        for (idx, row) in geometry.rows.iter().enumerate() {
            if row.id.system != row.system
                || geometry.rows[..idx].iter().any(|prev| prev.id == row.id)
            {
                return Err(AraimError::InsufficientGeometry);
            }
            validate_geometry_row(geometry, row)?;
        }
    } else {
        let mut seen_sats = BTreeSet::new();
        for row in &geometry.rows {
            if row.id.system != row.system || !seen_sats.insert(row.id) {
                return Err(AraimError::InsufficientGeometry);
            }
            validate_geometry_row(geometry, row)?;
        }
    }
    Ok(())
}

fn validate_geometry_row(
    geometry: &AraimGeometry,
    row: &super::AraimRow,
) -> Result<(), AraimError> {
    let los = row.line_of_sight;
    if !los.e_x.is_finite() || !los.e_y.is_finite() || !los.e_z.is_finite() {
        return Err(AraimError::InsufficientGeometry);
    }
    let norm = libm::hypot(libm::hypot(los.e_x, los.e_y), los.e_z);
    if !norm.is_finite() || (norm - 1.0).abs() > 1.0e-3 {
        return Err(AraimError::InsufficientGeometry);
    }
    if !row.elevation_rad.is_finite() || row.elevation_rad.abs() > core::f64::consts::FRAC_PI_2 {
        return Err(AraimError::InsufficientGeometry);
    }
    let clock_system = clock_system_for_row(row.system, &geometry.clock_systems);
    if !geometry.clock_systems.contains(&clock_system) {
        return Err(AraimError::InsufficientGeometry);
    }
    Ok(())
}

/// Resolve per-row effective range sigmas and enforce the geometry-wide
/// largest-to-smallest sigma ratio limit (`MAX_SIGMA_RATIO`) once at entry.
pub(crate) fn collect_effective_ism(
    geometry: &AraimGeometry,
    ism: &Ism,
) -> Result<SmallVec<[EffectiveIsm; 64]>, AraimError> {
    let mut effective: SmallVec<[EffectiveIsm; 64]> = SmallVec::with_capacity(geometry.rows.len());
    let mut min_int = f64::INFINITY;
    let mut max_int = 0.0_f64;
    let mut min_acc = f64::INFINITY;
    let mut max_acc = 0.0_f64;
    for row in &geometry.rows {
        let eff = ism.effective_for(row)?;
        min_int = min_int.min(eff.sigma_int_m);
        max_int = max_int.max(eff.sigma_int_m);
        min_acc = min_acc.min(eff.sigma_acc_m);
        max_acc = max_acc.max(eff.sigma_acc_m);
        effective.push(eff);
    }
    if max_int / min_int > MAX_SIGMA_RATIO || max_acc / min_acc > MAX_SIGMA_RATIO {
        return Err(AraimError::InvalidIsm);
    }
    Ok(effective)
}
