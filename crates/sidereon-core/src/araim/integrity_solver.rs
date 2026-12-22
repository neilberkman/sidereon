//! ARAIM monitor thresholds, two-pass integrity-risk allocation, protection
//! levels, and effective monitor threshold.
//!
//! Implements:
//! - EU-US Working Group C, ARAIM Technical Subgroup, *WG-C Advanced RAIM
//!   Technical Subgroup Reference Airborne Algorithm Description Document*
//!   (ADD), Version 3.1, June 20, 2019:
//!   Section 4.1 Eqs. (7)–(8) (p. 8), Section 4.8 Eqs. (27)–(29) (p. 14),
//!   Section 4.9 Eqs. (33)–(39) (pp. 15–17), Section 4.10 Eq. (44) (p. 18),
//!   and Appendix B Eqs. (71)–(72) (p. 28).
//! - EU-U.S. Cooperation on Satellite Navigation, Working Group C – ARAIM
//!   Technical Subgroup, *Milestone 3 Report*, Final Version, February 25,
//!   2016, Annex A Sections A.III.9–A.III.11 & A.VII Eqs. (18)–(34), (41)–(48)
//!   (pp. 83–86, 91–93).
//!
//! ## Protection level of one axis
//!
//! The left-hand side of Eqs. (33)–(34), the risk, decreases with the level, so
//! the level is the largest lower bound of all values at which the risk is at
//! most the target. The modified `Q` of a fault mode drops from 1 to 1/2 at
//! `J = T + b` (Eq. (8)), so the risk has jumps and is smooth between them.
//!
//! At any point some modes count with their full prior, or half of it just above
//! a jump, and the other terms with a normal tail. Let the rest be the target
//! minus the priors, or halves of them, that count as such. A normal tail is
//! never zero, and the fault-free term always is one. So:
//!
//! - If the rest is negative or zero, the risk is above the target, however
//!   small the tails are.
//! - If the rest is positive, the risk is above the target when the sum of the
//!   tails is above the rest, however small the rest is.
//!
//! The rest only takes sums and products of the given doubles, times the budget
//! that the target is a share of. It is computed with all digits, so its sign is
//! always known, and the tails are compared with the rest itself instead of with
//! the target.
//!
//! This decides at a jump `J`, which one or several modes may have: the level is
//! above `J` if the risk just above `J`, where these modes count 1/2, is above
//! the target. If not, the level is `J` if the risk at `J`, where they count 1,
//! is above the target, and otherwise below `J`. In particular the level is `J`
//! when the modes with a jump at or above `J` have together exactly the target.
//! Between two jumps the rest is positive, and the level is the root of
//! `sum of the tails = rest`.
//!
//! 1. A safeguarded Newton iteration in doubles on the logarithm of the risk,
//!    in the coordinate relative to the largest single-term root
//!    (Appendix B Eq. (71)), gives a starting point and says on which side of
//!    each jump the level lies.
//! 2. With these sides fixed the risk is smooth. With `S` the sum of the tails,
//!    `y` a point and `D` bounds of `-S'` over an interval around `y`, the root
//!    is in `y + (S(y) - rest) / D` by the mean value theorem, provided that
//!    this set lies in the interval.
//! 3. The risk decreases, so a root on the assumed side of every jump is the
//!    level.
//!
//! Where a jump is next to the starting point, or a side turns out wrong, the
//! rule above finds, by bisection over the jumps, the jump that is the level or
//! the two between which it lies. The first two steps then solve the equation
//! between those two.
//!
//! The level can also lie above a jump by less than any number of digits shows,
//! when half the prior of the modes that jump is exactly the rest there. The
//! solution says so, and how far above it lies in terms of the other tails.
//!
//! The order of two jumps is that of their digits, or they are equal by their
//! residues (see `mhss`). A tail at a jump can be a rational number: that of a
//! mode which the jump lies `K` sigmas above, with `K = Q^-1(p)`, is `p`. It then
//! belongs to the rest, because no digits would show that the risk is exactly the
//! target there.
//!
//! At a level that is a jump `J` the equation holds above `J` only, because the
//! modified `Q` is 1 at `J`; rounding such a level up takes the next double
//! above `J`.
//!
//! Modes of one class (see `subset_solutions`) have the same jump and the same
//! tail on every axis. They enter as one term with the sum of their priors.
//!
//! ## Second pass
//!
//! Eq. (37) is evaluated at the exact levels of the first pass. A mode whose
//! own jump is the level of an axis counts there with its limit from above,
//! 1/2, because every level that satisfies the equation lies above the jump. A
//! mode is removed when the sum is at least 1; a sum of exactly 1 removes it.
//!
//! Tails close to 1/2 enter as 1/2 minus what they lack. Two of them make the sum
//! 1 minus what both lack, plus the third tail. Each of these terms is a positive
//! number `m exp(-e)` with its own `e`, so their order is known also where a tail
//! is far below the last digit of 1.

use std::cmp::Ordering;

use smallvec::SmallVec;

use crate::astro::math::cephes;

use super::exact::{Real, Undecided};
use super::fault_modes::{no_memory, EnumeratedMode, FaultEnumeration};
use super::mhss::FaultModeStatus;
use super::subset_solutions::{Metrics, SubsetMetric, Views};
use super::{listed, listed_inline, AraimError, IntegrityAllocation, Stop};

/// Maximum steps of a root search, in doubles or in the working precision. Far
/// fewer are enough, because every second step at least halves the bracket.
const MAX_SEARCH_STEPS: usize = 4000;

/// Maximum refinements of an enclosed root. Each one about doubles the number
/// of correct digits.
const MAX_REFINEMENTS: usize = 16;

/// `0.5 * ln(2 * pi)` in binary64.
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Up to this argument the tail in doubles does not underflow.
const NORMAL_Q_UNDERFLOW_X: f64 = 37.0;

/// Correct bits of the tails in a first attempt, relative to their sum. Up to
/// this number double-double arithmetic is enough.
const FIRST_BITS: f64 = 80.0;

/// Levels and dispositions after the last pass.
#[derive(Debug, Clone)]
pub(super) struct IntegritySolution<T> {
    /// `None` when the unmonitored probability uses up the budget.
    pub levels: Option<ProtectionLevels<T>>,
    /// The numbers of monitored fault modes in the first and in the last pass,
    /// which the monitor thresholds depend on.
    pub monitored: [usize; 2],
    /// The threshold factors of the first pass and, if it removes modes, of the
    /// second.
    pub quantiles: [Option<Quantiles<T>>; 2],
    /// Per mode.
    pub statuses: Vec<FaultModeStatus>,
}

/// Exact protection levels; `None` for an axis without an allocation.
#[derive(Debug, Clone)]
pub(super) struct ProtectionLevels<T> {
    pub horizontal: Option<[AxisLevel<T>; 2]>,
    pub vertical: Option<AxisLevel<T>>,
}

impl<T: Real> ProtectionLevels<T> {
    /// `HPL = sqrt(HPL_1^2 + HPL_2^2)` (ADD v3.1 Eq. (35)).
    pub(super) fn hpl(&self) -> Option<T> {
        let [east, north] = self.horizontal.as_ref()?;
        Some(east.value.square().add(&north.value.square()).sqrt())
    }

    fn active(&self) -> impl Iterator<Item = usize> + '_ {
        (0..3).filter(|&axis| self.axis(axis).is_some())
    }

    pub(super) fn axis(&self, axis: usize) -> Option<&AxisLevel<T>> {
        match axis {
            2 => self.vertical.as_ref(),
            _ => self.horizontal.as_ref().map(|levels| &levels[axis]),
        }
    }
}

/// The level of one axis.
#[derive(Debug, Clone)]
pub(super) struct AxisLevel<T> {
    pub value: T,
    /// The classes whose jump is this level. The integrity equation then holds
    /// only above it.
    pub at_jump: SmallVec<[usize; 2]>,
    /// Set if the level lies above a jump by so little that the digits do not
    /// separate them.
    pub just_above: Option<JustAbove<T>>,
    /// The classes whose jump is known to be above the level although the digits
    /// do not separate them.
    pub just_below: SmallVec<[usize; 2]>,
}

impl<T> AxisLevel<T> {
    /// A level that the digits separate from every jump.
    fn between_jumps(value: T) -> Self {
        Self {
            value,
            at_jump: SmallVec::new(),
            just_above: None,
            just_below: SmallVec::new(),
        }
    }
}

/// A level a little above the jumps of some classes.
#[derive(Debug, Clone)]
pub(super) struct JustAbove<T> {
    pub classes: SmallVec<[usize; 2]>,
    /// `None` where the digits do not show how many sigmas it is above them. The
    /// tails of these classes are then only known to be below 1/2.
    distance: Option<Distance<T>>,
}

impl<T> JustAbove<T> {
    /// Whether these classes have one jump, and the level is above it by much
    /// less than a sigma.
    pub(super) fn is_at_limit(&self) -> bool {
        self.distance.is_some()
    }
}

/// How far a level `L` is above the common jump `J` of some classes.
///
/// There `sum W (1/2 - Q((L - J) / sigma))` over these classes is the
/// [`excess`](Self::excess) of the other terms over what the halves leave of the
/// target. So close to the jump `1/2 - Q(x)` is proportional to `x`, so the tail
/// of one class lacks `excess / (sigma density)` from 1/2.
#[derive(Debug, Clone)]
struct Distance<T> {
    excess: Vec<Scaled<T>>,
    /// `sum W / sigma` over these classes.
    density: T,
    /// Bound of the relative deviation from the proportionality.
    deviation: f64,
}

impl<T: Real> Distance<T> {
    /// What the tail of a class with this jump lacks from 1/2.
    fn lack(&self, sigma: &T) -> impl Iterator<Item = Scaled<T>> + '_ {
        let divisor = sigma.mul(&self.density);
        self.excess.iter().map(move |term| Scaled {
            mantissa: term.mantissa.div(&divisor).widened(self.deviation),
            exponent: term.exponent.clone(),
        })
    }
}

/// The positive number `mantissa exp(-exponent)`. Tails far beyond every range
/// of exponents can be compared in this form.
#[derive(Debug, Clone)]
struct Scaled<T> {
    mantissa: T,
    exponent: T,
}

impl<T: Real> Scaled<T> {
    fn plain(context: T::Context, value: T) -> Self {
        Self {
            mantissa: value,
            exponent: T::from_f64(context, 0.0),
        }
    }

    /// `Q(x)`.
    fn tail(x: &T) -> Self {
        let (mantissa, exponent) = x.scaled_tail();
        Self { mantissa, exponent }
    }

    /// The sum of the terms times `exp(scale)`.
    fn sum(context: T::Context, terms: &[Self], scale: &T) -> T {
        terms.iter().fold(T::from_f64(context, 0.0), |sum, term| {
            let factor = term.exponent.sub(scale).exp_of_negative();
            sum.add(&term.mantissa.mul(&factor))
        })
    }

    /// The order of two sums, each relative to the largest term of both.
    fn compare_sums(
        context: T::Context,
        left: &[Self],
        right: &[Self],
    ) -> Result<Ordering, Undecided> {
        let all = left.iter().chain(right);
        let Some(largest) = all.min_by(|a, b| a.exponent.approx().total_cmp(&b.exponent.approx()))
        else {
            return Ok(Ordering::Equal);
        };
        let sum = |terms| Self::sum(context, terms, &largest.exponent);
        sum(left).compare(&sum(right))
    }
}

/// One term `weight * Q((y - offset) / sigma)` of the integrity risk.
#[derive(Debug, Clone)]
pub(super) struct RiskTerm<T> {
    pub weight: T,
    /// The weight with all digits.
    pub exact_weight: T,
    pub sigma: T,
    pub offset: T,
    /// The class of monitored faults, whose tail is the modified `Q` of
    /// Eq. (8). `None` for a plain `Q`.
    pub class: Option<usize>,
}

/// A target risk: the quotient of two positive numbers with all digits.
#[derive(Debug, Clone)]
pub(super) struct Target<T> {
    pub dividend: T,
    pub divisor: T,
}

/// What is known about the jumps and tails of one axis beyond their digits.
pub(super) trait Identities<T> {
    /// Whether two classes have the same jump.
    fn is_same_jump(&self, a: usize, b: usize) -> Result<bool, Undecided>;
    /// How far the jump of `a` is above that of `b`, which is another one, with
    /// small relative bounds.
    fn difference_of_jumps(&self, _a: usize, _b: usize) -> Result<T, Undecided> {
        Err(Undecided)
    }
    /// The tail of a term at the jump of a class, where that is a rational
    /// number.
    ///
    /// The jump is `K sigma_ss + b` with the quantile `K = Q^-1(p)` of a rational
    /// `p`. If it is `K` sigmas above the offset of the term, the tail is `p`.
    fn known_tail(&self, term: &RiskTerm<T>, class: usize, argument: &T) -> Option<&Target<T>>;
}

/// For an equation without jumps.
struct NoGeometry;

impl<T> Identities<T> for NoGeometry {
    fn is_same_jump(&self, _: usize, _: usize) -> Result<bool, Undecided> {
        Ok(false)
    }

    fn known_tail(&self, _: &RiskTerm<T>, _: usize, _: &T) -> Option<&Target<T>> {
        None
    }
}

/// The identities that the residues of the geometry show.
struct AxisIdentities<'a, T: Real> {
    context: T::Context,
    views: &'a Views<'a>,
    axis: usize,
    quantile: Option<&'a Quantile<T>>,
}

impl<T: Real> Identities<T> for AxisIdentities<'_, T> {
    fn is_same_jump(&self, a: usize, b: usize) -> Result<bool, Undecided> {
        self.views.is_same_jump(self.axis, a, b)
    }

    fn difference_of_jumps(&self, a: usize, b: usize) -> Result<T, Undecided> {
        let factor = match self.quantile {
            Some(quantile) => Some(quantile.value.as_interval().ok_or(Undecided)?),
            None => None,
        };
        let difference = self.views.difference_of_jumps(self.axis, a, b, factor)?;
        T::from_interval(self.context, &difference).ok_or(Undecided)
    }

    fn known_tail(&self, term: &RiskTerm<T>, class: usize, argument: &T) -> Option<&Target<T>> {
        let quantile = self.quantile?;
        let is_open = argument.compare(&quantile.value) != Ok(Ordering::Greater)
            && argument.compare(&quantile.value) != Ok(Ordering::Less);
        let other = term.class.unwrap_or(0);
        (is_open && self.views.is_quantile_above(self.axis, class, other) == Ok(true))
            .then_some(&quantile.p)
    }
}

/// The order of a value that is the jump of `class`, and of the offset of a term
/// with a modified `Q`. Where the digits do not show it, residues tell whether the
/// jumps are equal, and the order of different ones comes from the geometry with
/// as many digits as that takes.
fn order_of_jumps<T: Real>(
    jump: &T,
    class: usize,
    term: &RiskTerm<T>,
    identities: &impl Identities<T>,
) -> Result<Ordering, Undecided> {
    if term.class == Some(class) {
        return Ok(Ordering::Equal);
    }
    jump.sub(&term.offset).sign().or_else(|Undecided| {
        let other = term.class.ok_or(Undecided)?;
        if identities.is_same_jump(class, other) == Ok(true) {
            return Ok(Ordering::Equal);
        }
        identities
            .difference_of_jumps(class, other)
            .and_then(|difference| difference.sign())
            .or_else(|Undecided| jump.compare(&term.offset))
    })
}

impl<T: Real> Target<T> {
    fn value(&self, context: T::Context) -> T {
        self.dividend
            .in_context(context)
            .div(&self.divisor.in_context(context))
    }
}

/// Solve the equations of one pass over the monitorable modes and, with
/// `second_pass`, repeat it without the modes of ADD v3.1 Eq. (37).
///
/// `p_unmonitored` has all digits. It is what the enumeration leaves out, and
/// the priors of the modes without a position are added to it here.
pub(super) fn solve_integrity<T: Real>(
    context: T::Context,
    enumeration: &FaultEnumeration<T>,
    views: &Views,
    metrics: &mut Metrics<T>,
    allocation: &IntegrityAllocation,
    second_pass: bool,
) -> Result<IntegritySolution<T>, Stop> {
    let modes = &enumeration.modes;
    let classes = views.classes;
    let status_of = |&class: &usize| {
        if classes.has_position(class) {
            FaultModeStatus::Monitored
        } else {
            FaultModeStatus::Unmonitorable
        }
    };
    let mut statuses = listed(classes.of_modes.iter().map(status_of))?;
    let mut p_unmonitored = p_unmonitored(enumeration, &statuses);
    let mut priors = monitored_priors(modes, &classes.of_modes, &statuses, classes.len())?;
    let first_count = monitored_count(&statuses);
    let quantiles = Quantiles::new(context, first_count, allocation)?;
    let levels = protection_levels(
        context,
        &priors,
        views,
        metrics,
        &quantiles,
        &p_unmonitored,
        allocation,
    )?;
    let mut first = IntegritySolution {
        levels,
        monitored: [first_count; 2],
        quantiles: [None, None],
        statuses: listed(statuses.iter().copied())?,
    };
    let Some(levels) = first.levels.as_ref().filter(|_| second_pass) else {
        first.quantiles[0] = Some(quantiles);
        return Ok(first);
    };

    // ADD v3.1 Section 4.9 Eqs. (37)-(39), p. 17; Milestone 3 Report Annex A
    // Section A.III.10.3 Eq. (28), p. 85.
    let mut is_removed = listed((0..classes.len()).map(|_| false))?;
    for (class, prior) in priors.iter_mut().enumerate() {
        let Some(mass) = &*prior else {
            continue;
        };
        if is_counted_too_often(context, class, views, metrics, &quantiles, levels)? {
            p_unmonitored = p_unmonitored.add(mass);
            *prior = None;
            is_removed[class] = true;
        }
    }
    for (status, &class) in statuses.iter_mut().zip(&classes.of_modes).skip(1) {
        if is_removed[class] {
            *status = FaultModeStatus::RemovedInAllocation;
        }
    }
    if !statuses.contains(&FaultModeStatus::RemovedInAllocation) {
        first.quantiles[0] = Some(quantiles);
        return Ok(first);
    }

    let last_count = monitored_count(&statuses);
    let first_quantiles = quantiles;
    let quantiles = Quantiles::new(context, last_count, allocation)?;
    let levels = protection_levels(
        context,
        &priors,
        views,
        metrics,
        &quantiles,
        &p_unmonitored,
        allocation,
    )?;
    Ok(IntegritySolution {
        levels,
        monitored: [first_count, last_count],
        quantiles: [Some(first_quantiles), Some(quantiles)],
        statuses,
    })
}

fn monitored_count(statuses: &[FaultModeStatus]) -> usize {
    let is_monitored = |status: &&FaultModeStatus| **status == FaultModeStatus::Monitored;
    statuses.iter().skip(1).filter(is_monitored).count()
}

/// The probability of all faults that no monitored mode covers, with all digits.
pub(super) fn p_unmonitored<T: Real>(
    enumeration: &FaultEnumeration<T>,
    statuses: &[FaultModeStatus],
) -> T {
    let modes = enumeration.modes.iter().zip(statuses).skip(1);
    modes
        .filter(|(_, &status)| status != FaultModeStatus::Monitored)
        .fold(enumeration.p_unenumerated.clone(), |sum, (mode, _)| {
            sum.add(&mode.prior)
        })
}

/// The sum of the priors of the monitored fault modes of each class, or `None`
/// for a class without any.
fn monitored_priors<T: Real>(
    modes: &[EnumeratedMode<T>],
    classes: &[usize],
    statuses: &[FaultModeStatus],
    count: usize,
) -> Result<Vec<Option<T>>, Stop> {
    let mut priors: Vec<Option<T>> = listed((0..count).map(|_| None))?;
    for ((mode, &class), status) in modes.iter().zip(classes).zip(statuses).skip(1) {
        if *status == FaultModeStatus::Monitored {
            let sum = &mut priors[class];
            *sum = Some(match sum {
                Some(sum) => sum.add(&mode.prior),
                None => mode.prior.clone(),
            });
        }
    }
    Ok(priors)
}

/// Whether the tails of a monitored mode at the levels of the three axes add up
/// to at least 1 (ADD v3.1 Eq. (37)).
fn is_counted_too_often<T: Real>(
    context: T::Context,
    class: usize,
    views: &Views,
    metrics: &mut Metrics<T>,
    quantiles: &Quantiles<T>,
    levels: &ProtectionLevels<T>,
) -> Result<bool, Stop> {
    loop {
        let Some(metric) = metrics.get(class) else {
            return Ok(false);
        };
        match tails_reach_one(context, class, views, metric, quantiles, levels) {
            Err(Undecided) if metrics.refine(class) => {}
            answer => return Ok(answer?),
        }
    }
}

fn tails_reach_one<T: Real>(
    context: T::Context,
    class: usize,
    views: &Views,
    metric: &SubsetMetric<T>,
    quantiles: &Quantiles<T>,
    levels: &ProtectionLevels<T>,
) -> Result<bool, Undecided> {
    // The tail on an axis, relative to the jump of the mode there.
    enum Place<'a, T> {
        At,
        JustAbove(Option<&'a Distance<T>>),
        /// By so many sigmas.
        Above(T),
    }
    let mut places: SmallVec<[Place<T>; 3]> = SmallVec::new();
    for axis in 0..3 {
        let Some(level) = levels.axis(axis) else {
            continue;
        };
        if level.just_below.contains(&class) {
            return Ok(true);
        }
        let above = level.just_above.as_ref();
        places.push(if level.at_jump.contains(&class) {
            Place::At
        } else if let Some(above) = above.filter(|above| above.classes.contains(&class)) {
            Place::JustAbove(above.distance.as_ref())
        } else {
            let jump = quantiles
                .threshold(context, metric, axis)
                .add(&metric.bias[axis]);
            let mut distance = level.value.sub(&jump);
            if let (Err(Undecided), Some(&at)) = (distance.sign(), level.at_jump.first()) {
                // The level is the jump of another mode.
                let identities = AxisIdentities {
                    context,
                    views,
                    axis,
                    quantile: quantiles.of_axis(axis),
                };
                if let Ok(known) = identities.difference_of_jumps(at, class) {
                    distance = known;
                }
            }
            let order = distance.sign();
            if order.or_else(|Undecided| level.value.compare(&jump))? != Ordering::Greater {
                return Ok(true);
            }
            Place::Above(distance.div(&metric.sigma_int[axis]))
        });
    }

    // Q(1/2) < 1/3, so three arguments above 1/2 settle it.
    let half = T::from_f64(context, 0.5);
    let is_far = |place: &Place<T>| matches!(place, Place::Above(x) if x.compare(&half) == Ok(Ordering::Greater));
    if places.iter().all(is_far) {
        return Ok(false);
    }
    // Few digits are enough unless the sum is next to 1.
    let one = T::from_f64(context, 1.0);
    let about = places.iter().fold(T::from_f64(context, 0.0), |sum, place| {
        sum.add(&match place {
            Place::At => half.clone(),
            Place::JustAbove(Some(_)) => half.widened(1.0e-5),
            Place::JustAbove(None) => half.mul_f64(0.5).widened(1.0),
            Place::Above(x) => x.normal_tail(30.0).0,
        })
    });
    if let Ok(order @ (Ordering::Less | Ordering::Greater)) = about.compare(&one) {
        return Ok(order == Ordering::Greater);
    }

    // Tails close to 1/2 count as 1/2 minus what they lack. Then nothing cancels:
    // the halves are compared with 1 by their number, and the other tails with
    // what the halves lack, however small both are.
    let mut others: Vec<Scaled<T>> = Vec::new();
    let mut lacks: Vec<Scaled<T>> = Vec::new();
    let mut halves = 0;
    for (place, axis) in places.iter().zip(levels.active()) {
        match place {
            Place::Above(x) if x.approx() > 1.0 => {
                others.push(Scaled::tail(x));
                continue;
            }
            Place::Above(x) => lacks.push(Scaled::plain(context, x.half_minus_tail())),
            Place::JustAbove(distance) => {
                let distance = distance.ok_or(Undecided)?;
                lacks.extend(distance.lack(&metric.sigma_int[axis]));
            }
            Place::At => {}
        }
        halves += 1;
    }
    match halves {
        0 => lacks.push(Scaled::plain(context, one)),
        1 => lacks.push(Scaled::plain(context, half)),
        3 => others.push(Scaled::plain(context, half)),
        _ => {}
    }
    // Every term is positive.
    if lacks.is_empty() || others.is_empty() {
        return Ok(lacks.is_empty());
    }
    Ok(Scaled::compare_sums(context, &others, &lacks)? != Ordering::Less)
}

/// The factors `K_fa` of the solution-separation thresholds
/// `T_{k,q} = K_{fa,q} * sigma_{ss,q}^(k)` per ADD v3.1 Section 4.8 Eqs.
/// (27)–(29) (p. 14); `None` for an axis without an allocation and without
/// monitored fault modes, whose thresholds are zero.
#[derive(Debug, Clone)]
pub(super) struct Quantiles<T> {
    horizontal: Option<Quantile<T>>,
    vertical: Option<Quantile<T>>,
}

/// `Q^-1(p)`.
#[derive(Debug, Clone)]
struct Quantile<T> {
    p: Target<T>,
    value: T,
}

impl<T: Real> Quantiles<T> {
    /// For a number of monitored fault modes. When it is not zero, every active
    /// axis (`phmi > 0`) requires a strictly positive false-alert allocation
    /// (`pfa > 0`).
    pub(super) fn new(
        context: T::Context,
        monitored: usize,
        allocation: &IntegrityAllocation,
    ) -> Result<Self, Stop> {
        let quantile = |phmi: f64, pfa: f64, sides: f64| -> Result<Option<Quantile<T>>, Stop> {
            if monitored == 0 || phmi <= 0.0 {
                return Ok(None);
            }
            if pfa <= 0.0 {
                return Err(AraimError::InvalidAllocation.into());
            }
            let exact = T::all_digits(context);
            let share = Target {
                dividend: T::from_f64(exact, pfa),
                divisor: T::from_f64(exact, sides * monitored as f64),
            };
            let value = normal_quantile(context, &share)?;
            Ok(Some(Quantile { p: share, value }))
        };
        Ok(Self {
            horizontal: quantile(allocation.phmi_hor, allocation.pfa_hor, 4.0)?,
            vertical: quantile(allocation.phmi_vert, allocation.pfa_vert, 2.0)?,
        })
    }

    /// The threshold of one ENU axis.
    pub(super) fn threshold(
        &self,
        context: T::Context,
        metric: &SubsetMetric<T>,
        axis: usize,
    ) -> T {
        match self.of_axis(axis) {
            Some(quantile) => quantile.value.mul(&metric.sigma_ss[axis]),
            None => T::from_f64(context, 0.0),
        }
    }

    fn of_axis(&self, axis: usize) -> Option<&Quantile<T>> {
        if axis == 2 {
            self.vertical.as_ref()
        } else {
            self.horizontal.as_ref()
        }
    }
}

/// `Q^-1(p)`: the root of `Q(x) = p`.
fn normal_quantile<T: Real>(context: T::Context, p: &Target<T>) -> Result<T, Stop> {
    let term = RiskTerm {
        weight: T::from_f64(context, 1.0),
        exact_weight: T::from_f64(T::all_digits(context), 1.0),
        sigma: T::from_f64(context, 1.0),
        offset: T::from_f64(context, 0.0),
        class: None,
    };
    Ok(solve_axis(context, &[term], p, f64::INFINITY, &NoGeometry)?.value)
}

/// The levels of ADD v3.1 Section 4.9 Eqs. (33)–(34) (pp. 15–16) with the
/// given priors per class, or `None` when nothing is left of the budget.
fn protection_levels<T: Real>(
    context: T::Context,
    priors: &[Option<T>],
    views: &Views,
    metrics: &mut Metrics<T>,
    quantiles: &Quantiles<T>,
    p_unmonitored: &T,
    allocation: &IntegrityAllocation,
) -> Result<Option<ProtectionLevels<T>>, Stop> {
    let exact = T::all_digits(context);
    let budget =
        T::from_f64(exact, allocation.phmi_vert).add(&T::from_f64(exact, allocation.phmi_hor));
    let remaining = budget.sub(p_unmonitored);
    if remaining.sign()? != Ordering::Greater {
        return Ok(None);
    }

    let mut level = |axis: usize, dividend: T| -> Result<AxisLevel<T>, Stop> {
        let target = Target {
            dividend,
            divisor: budget.clone(),
        };
        let mut terms = axis_terms(context, axis, priors, metrics, quantiles)?;
        // A rounding needs about 53 bits and rarely more than 20 beyond the
        // effect of the modes that are not refined.
        let accuracy = metrics
            .refined_to()
            .map_or(f64::INFINITY, |bits| bits + 20.0);
        if let Some(bits) = metrics.refined_to() {
            let mut has_changed = false;
            for class in classes_that_count(context, &terms, &target, bits)? {
                has_changed |= metrics.refine(class);
            }
            if has_changed {
                terms = axis_terms(context, axis, priors, metrics, quantiles)?;
            }
        }
        let identities = AxisIdentities {
            context,
            views,
            axis,
            quantile: quantiles.of_axis(axis),
        };
        solve_axis(context, &terms, &target, accuracy, &identities)
    };

    let horizontal = if allocation.phmi_hor > 0.0 {
        let share = remaining.mul_f64(allocation.phmi_hor).mul_f64(0.5);
        Some([level(0, share.clone())?, level(1, share)?])
    } else {
        None
    };
    let vertical = if allocation.phmi_vert > 0.0 {
        Some(level(2, remaining.mul_f64(allocation.phmi_vert))?)
    } else {
        None
    };
    Ok(Some(ProtectionLevels {
        horizontal,
        vertical,
    }))
}

/// The terms of the integrity risk on one axis: the fault-free one and one per
/// class with a prior.
fn axis_terms<T: Real>(
    context: T::Context,
    axis: usize,
    priors: &[Option<T>],
    metrics: &Metrics<T>,
    quantiles: &Quantiles<T>,
) -> Result<Vec<RiskTerm<T>>, Stop> {
    let mut terms: Vec<RiskTerm<T>> = Vec::new();
    terms
        .try_reserve_exact(priors.len() + 1)
        .map_err(no_memory)?;
    if let Some(metric) = metrics.get(0) {
        // The fault-free term is two-sided and has unit probability.
        terms.push(RiskTerm {
            weight: T::from_f64(context, 2.0),
            exact_weight: T::from_f64(T::all_digits(context), 2.0),
            sigma: metric.sigma_int[axis].clone(),
            offset: metric.bias[axis].clone(),
            class: None,
        });
    }
    for (class, prior) in priors.iter().enumerate() {
        let (Some(metric), Some(prior)) = (metrics.get(class), prior) else {
            continue;
        };
        terms.push(RiskTerm {
            weight: prior.in_context(context),
            exact_weight: prior.clone(),
            sigma: metric.sigma_int[axis].clone(),
            offset: quantiles
                .threshold(context, metric, axis)
                .add(&metric.bias[axis]),
            class: Some(class),
        });
    }
    Ok(terms)
}

/// The classes whose numbers decide the level of an axis: those that jump next
/// to it, and those whose half widths may change the risk there by more than
/// `2^-bits` of what the full weights leave of the target.
///
/// This is an estimate in doubles, and no result relies on it. Where a class
/// that counts is missing, the wider sets leave the level open.
fn classes_that_count<T: Real>(
    context: T::Context,
    terms: &[RiskTerm<T>],
    target: &Target<T>,
    bits: f64,
) -> Result<SmallVec<[usize; 16]>, Stop> {
    let whole = target.value(context);
    let search = search_terms(terms, &whole)?;
    let start = search_root(&search.terms).ok_or(Undecided)?;
    let is_full = |term: &&SearchTerm| term.modified && term.offset >= start;
    let full: f64 = search
        .terms
        .iter()
        .filter(is_full)
        .map(|term| term.ratio)
        .sum();
    let share = (1.0 - full).max(1.0e-16) * libm::exp2(-bits);
    let counts = |(term, search): (&RiskTerm<T>, &SearchTerm)| {
        let distance = start - search.offset;
        let width = term.offset.radius();
        if search.modified && distance.abs() <= search.slack_at(start) + 4.0 * width {
            return true;
        }
        if search.modified && distance < 0.0 {
            return false;
        }
        let x = distance / search.sigma;
        let change = (width + x.abs() * term.sigma.radius()) / search.sigma;
        let effect = search.ratio * normal_density((x - change).max(0.0)) * change;
        // Also where the numbers are not finite.
        !(change.is_finite() && effect <= share)
    };
    let pairs = terms.iter().zip(&search.terms);
    let counting = pairs.filter(|&pair| counts(pair));
    listed_inline(counting.map(|(term, _)| term.class.unwrap_or(0)))
}

/// How a term enters the risk near the level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    /// Above its offset, or a plain `Q`: the normal tail.
    Tail,
    /// At or below its offset: the modified `Q` is 1.
    Full,
    /// Just above its offset: 1/2.
    Half,
    /// Not known: between 0 and 1.
    Open,
}

type Sides = SmallVec<[Side; 64]>;

/// A term in doubles, relative to the target risk and to the anchor.
#[derive(Debug, Clone, Copy)]
struct SearchTerm {
    ln_ratio: f64,
    ratio: f64,
    sigma: f64,
    offset: f64,
    modified: bool,
}

impl SearchTerm {
    /// Up to this distance from the offset the doubles do not tell on which side
    /// of it `at` lies.
    fn slack_at(&self, at: f64) -> f64 {
        1.0e-9 * self.sigma + 1.0e-13 * (at.abs() + self.offset.abs())
    }
}

/// The terms in doubles.
struct Search<T> {
    /// The largest single-term root.
    anchor: T,
    terms: SmallVec<[SearchTerm; 64]>,
    ln_target: f64,
}

/// What the terms that count with their weight, or a known share of it, leave of
/// the target, or `None` if they leave nothing. The weight of a term with
/// [`Side::Open`] counts `open` times.
fn rest_of_target<T: Real>(
    context: T::Context,
    terms: &[RiskTerm<T>],
    sides: &[Side],
    target: &Target<T>,
    open: f64,
) -> Result<Option<T>, Undecided> {
    let rest = remainder(context, terms, sides, target, open);
    let is_positive = rest.dividend.sign()? == Ordering::Greater;
    Ok(is_positive.then(|| rest.value(context)))
}

/// The target minus the shares of the terms that count with a known one, with
/// all digits.
fn remainder<T: Real>(
    context: T::Context,
    terms: &[RiskTerm<T>],
    sides: &[Side],
    target: &Target<T>,
    open: f64,
) -> Target<T> {
    let mut taken = T::from_f64(T::all_digits(context), 0.0);
    for (term, side) in terms.iter().zip(sides) {
        let share = match side {
            Side::Tail => 0.0,
            Side::Full => 1.0,
            Side::Half => 0.5,
            Side::Open => open,
        };
        if share == 1.0 {
            taken = taken.add(&term.exact_weight);
        } else if share > 0.0 {
            taken = taken.add(&term.exact_weight.mul_f64(share));
        }
    }
    Target {
        dividend: target.dividend.sub(&target.divisor.mul(&taken)),
        divisor: target.divisor.clone(),
    }
}

/// The largest lower bound of the values at which the sum of the terms is at
/// most `target`. At least one term is a plain `Q` whose weight exceeds the
/// target. A root of the smooth equation need not have more than `accuracy`
/// correct bits.
pub(super) fn solve_axis<T: Real>(
    context: T::Context,
    terms: &[RiskTerm<T>],
    target: &Target<T>,
    accuracy: f64,
    identities: &impl Identities<T>,
) -> Result<AxisLevel<T>, Stop> {
    let no_sides: Sides = listed_inline(terms.iter().map(|_| Side::Tail))?;
    let whole = rest_of_target(context, terms, &no_sides, target, 0.0)?.ok_or(Undecided)?;
    let search = search_terms(terms, &whole)?;
    let start = search_root(&search.terms);
    if let Some(start) = start {
        // Next to a jump the starting point does not tell the side.
        let is_close = |term: &SearchTerm| {
            term.modified && (term.offset - start).abs() <= term.slack_at(start)
        };
        if !search.terms.iter().any(is_close) {
            let side = |term: &SearchTerm| {
                if term.modified && term.offset > start {
                    Side::Full
                } else {
                    Side::Tail
                }
            };
            let sides: Sides = listed_inline(search.terms.iter().map(side))?;
            let rest = rest_of_target(context, terms, &sides, target, 0.0);
            let point = search.anchor.add(&T::from_f64(context, start)).midpoint();
            if let Ok(Some(rest)) = rest {
                if let Ok(value) =
                    enclose_root(context, terms, &search, &sides, &rest, point, accuracy)
                {
                    if sides_hold(terms, &sides, &value) {
                        return Ok(AxisLevel::between_jumps(value));
                    }
                }
            }
        }
    }

    let start = start.unwrap_or(0.0);
    let location = locate_among_jumps(context, terms, &search, target, start, identities)?;
    let sides = match location {
        Location::Jump(level) => return Ok(level),
        Location::Between(sides) => sides,
    };
    // The search between two jumps, relative to the rest. The rest is positive,
    // because the risk at the lowest jump above the level is not above the
    // target; only double-double numbers may leave its sign open.
    let rest = rest_of_target(context, terms, &sides, target, 0.0)?.ok_or(Undecided)?;
    let below = || {
        let pairs = terms.iter().zip(&sides);
        pairs.filter_map(|(term, side)| (*side == Side::Tail).then_some(term))
    };
    let tails: Vec<RiskTerm<T>> = listed(below().map(|term| RiskTerm {
        class: None,
        ..term.clone()
    }))?;
    let search = search_terms(&tails, &rest)?;
    let start = search_root(&search.terms).ok_or(Undecided)?;
    let point = search.anchor.add(&T::from_f64(context, start)).midpoint();
    let all: Sides = listed_inline(tails.iter().map(|_| Side::Tail))?;
    let value = enclose_root(context, &tails, &search, &all, &rest, point, accuracy)?;
    let just_above = just_above(context, terms, &sides, target, &value, identities)?;
    let just_below = terms
        .iter()
        .zip(&sides)
        .filter(|(term, &side)| side == Side::Full && value.compare(&term.offset).is_err())
        .filter_map(|(term, _)| term.class)
        .collect();
    Ok(AxisLevel {
        value,
        at_jump: SmallVec::new(),
        just_above,
        just_below,
    })
}

/// The jump just below a level that is known to be above it, if the digits do
/// not separate the two. The target then leaves about half the weight of the
/// modes that jump there, and the level is above the jump by about the tails of
/// the other terms, which may be too little for any number of digits.
fn just_above<T: Real>(
    context: T::Context,
    terms: &[RiskTerm<T>],
    sides: &[Side],
    target: &Target<T>,
    level: &T,
    identities: &impl Identities<T>,
) -> Result<Option<JustAbove<T>>, Stop> {
    let is_close = |term: &RiskTerm<T>| level.compare(&term.offset) != Ok(Ordering::Greater);
    let mut classes: SmallVec<[usize; 2]> = SmallVec::new();
    let mut sides: Sides = listed_inline(sides.iter().copied())?;
    let mut density = T::from_f64(context, 0.0);
    let mut largest = 0.0_f64;
    let mut is_one_jump = true;
    for (term, side) in terms.iter().zip(sides.iter_mut()) {
        let Some(class) = term.class.filter(|_| *side == Side::Tail && is_close(term)) else {
            continue;
        };
        if let Some(&first) = classes.first() {
            is_one_jump = is_one_jump && identities.is_same_jump(first, class) == Ok(true);
        }
        classes.push(class);
        *side = Side::Half;
        density = density.add(&term.weight.div(&term.sigma));
        largest = largest.max(level.sub(&term.offset).div(&term.sigma).magnitude());
    }
    if classes.is_empty() {
        return Ok(None);
    }
    // 1/2 - Q(x) = density(0) x (1 - r) with 0 <= r <= x^2 / 6.
    if !(is_one_jump && largest < 1.0e-6) {
        return Ok(Some(JustAbove {
            classes,
            distance: None,
        }));
    }
    let deviation = largest * largest;

    let tails = terms.iter().zip(&sides);
    let tails = tails.filter(|(_, &side)| side == Side::Tail);
    let mut excess: Vec<Scaled<T>> = listed(tails.map(|(term, _)| {
        let tail = Scaled::tail(&level.sub(&term.offset).div(&term.sigma));
        Scaled {
            mantissa: tail.mantissa.mul(&term.weight),
            ..tail
        }
    }))?;
    let left = remainder(context, terms, &sides, target, 0.0);
    let order = left.dividend.sign()?;
    let left = left.value(context);
    match order {
        Ordering::Equal => {}
        Ordering::Less => excess.push(Scaled::plain(context, left.neg())),
        Ordering::Greater => {
            let nothing = T::from_f64(context, 0.0);
            let difference = Scaled::sum(context, &excess, &nothing).sub(&left);
            if difference.sign()? != Ordering::Greater {
                return Err(Stop::Undecided);
            }
            excess = vec![Scaled::plain(context, difference)];
        }
    }
    Ok(Some(JustAbove {
        classes,
        distance: Some(Distance {
            excess,
            density,
            deviation,
        }),
    }))
}

/// Whether a root lies on the assumed side of every jump.
fn sides_hold<T: Real>(terms: &[RiskTerm<T>], sides: &[Side], value: &T) -> bool {
    terms.iter().zip(sides).all(|(term, side)| {
        let expected = match side {
            Side::Full => Ordering::Less,
            _ => Ordering::Greater,
        };
        term.class.is_none() || value.compare(&term.offset) == Ok(expected)
    })
}

/// Whether the risk at the jump of `class`, `jump`, is above the target, by the
/// rule of the module documentation.
#[allow(clippy::too_many_arguments)]
fn risk_is_above<T: Real>(
    context: T::Context,
    terms: &[RiskTerm<T>],
    search: &Search<T>,
    sides: &[Side],
    target: &Target<T>,
    (class, jump): (usize, &T),
    identities: &impl Identities<T>,
) -> Result<bool, Stop> {
    let compare = |sides: &[Side], rest: &T, bits: f64| {
        let sum = Evaluation::new(context, terms, search, sides, rest, jump, bits);
        sum.tails.compare(rest)
    };
    let with_open = |open: f64| -> Result<bool, Stop> {
        let Some(rest) = rest_of_target(context, terms, sides, target, open)? else {
            return Ok(true);
        };
        let all = T::precision(context);
        if let Ok(order) = compare(sides, &rest, FIRST_BITS.min(all)) {
            return Ok(order == Ordering::Greater);
        }
        // Tails that are rational numbers belong to the rest. No number of digits
        // would show that the others are exactly what is left, if none are.
        let mut left = remainder(context, terms, sides, target, open);
        let mut others: Sides = listed_inline(sides.iter().copied())?;
        for (term, side) in terms.iter().zip(others.iter_mut()) {
            if *side != Side::Tail {
                continue;
            }
            let argument = jump.sub(&term.offset).div(&term.sigma);
            if let Some(p) = identities.known_tail(term, class, &argument) {
                *side = Side::Open;
                let part = left.divisor.mul(&term.exact_weight).mul(&p.dividend);
                left = Target {
                    dividend: left.dividend.mul(&p.divisor).sub(&part),
                    divisor: left.divisor.mul(&p.divisor),
                };
            }
        }
        if left.dividend.sign()? != Ordering::Greater {
            // The other tails are above zero.
            return Ok(others.contains(&Side::Tail) || left.dividend.sign()? == Ordering::Less);
        }
        Ok(compare(&others, &left.value(context), all)? == Ordering::Greater)
    };
    let least = with_open(0.0);
    if !sides.contains(&Side::Open) || least == Ok(true) {
        return least;
    }
    match with_open(1.0) {
        Ok(true) => Err(Stop::Undecided),
        answer => answer,
    }
}

/// Where the level lies.
enum Location<T> {
    /// At the jump of at least one term.
    Jump(AxisLevel<T>),
    /// Above the offsets of all terms with [`Side::Tail`] and at or below those
    /// of all terms with [`Side::Full`].
    Between(Sides),
}

/// Bisection over the jumps with the exact risk at each. It begins with the
/// neighbors of `start`; the order of the offsets in doubles only serves to
/// choose the jumps.
fn locate_among_jumps<T: Real>(
    context: T::Context,
    terms: &[RiskTerm<T>],
    search: &Search<T>,
    target: &Target<T>,
    start: f64,
    identities: &impl Identities<T>,
) -> Result<Location<T>, Stop> {
    let offset = |index: usize| search.terms[index].offset;
    let mut known: Sides = listed_inline(terms.iter().map(|_| Side::Tail))?;
    let jumps = (0..terms.len()).filter(|&index| terms[index].class.is_some());
    let mut pending: SmallVec<[usize; 64]> = listed_inline(jumps)?;
    pending.sort_by(|&a, &b| offset(a).total_cmp(&offset(b)));
    let above_start = pending.partition_point(|&index| offset(index) < start);

    let mut position = above_start.min(pending.len().saturating_sub(1));
    let mut is_first = true;
    while !pending.is_empty() {
        let index = pending[position];
        let jump = &terms[index].offset;
        let class = terms[index].class.ok_or(Undecided)?;
        // The sides just above the jump, where the modes that jump count 1/2.
        let mut sides: Sides = listed_inline(terms.iter().map(|term| {
            if term.class.is_none() {
                return Side::Tail;
            }
            match order_of_jumps(jump, class, term, identities) {
                Ok(Ordering::Less) => Side::Full,
                Ok(Ordering::Equal) => Side::Half,
                Ok(Ordering::Greater) => Side::Tail,
                Err(Undecided) => Side::Open,
            }
        }))?;
        let is_above = |sides: &[Side]| {
            let at = (class, jump);
            risk_is_above(context, terms, search, sides, target, at, identities)
        };
        let level_is_above = is_above(&sides)?;
        if !level_is_above {
            // The risk at the jump, where they count 1.
            let mut at_jump = SmallVec::new();
            for (side, term) in sides.iter_mut().zip(terms) {
                if *side == Side::Half {
                    *side = Side::Full;
                    at_jump.extend(term.class);
                }
            }
            if is_above(&sides)? {
                if sides.contains(&Side::Open) {
                    return Err(Stop::Undecided);
                }
                return Ok(Location::Jump(AxisLevel {
                    value: jump.clone(),
                    at_jump,
                    just_above: None,
                    just_below: SmallVec::new(),
                }));
            }
        }
        pending.retain(|other| {
            let is_settled = match sides[*other] {
                Side::Half => true,
                Side::Tail => level_is_above,
                Side::Full => !level_is_above,
                Side::Open => false,
            };
            if is_settled {
                known[*other] = if level_is_above {
                    Side::Tail
                } else {
                    Side::Full
                };
            }
            !is_settled
        });
        position = match (is_first, level_is_above) {
            (true, true) => 0,
            (true, false) => pending.len().saturating_sub(1),
            (false, _) => pending.len() / 2,
        };
        is_first = false;
    }
    Ok(Location::Between(known))
}

/// The anchor, which is the largest single-term root in doubles added to the
/// exact offset of its term, and all terms relative to it.
fn search_terms<T: Real>(terms: &[RiskTerm<T>], target: &T) -> Result<Search<T>, Stop> {
    let ln_target = target.approx_ln();
    let mut search: SmallVec<[SearchTerm; 64]> = SmallVec::new();
    let reserved = search.try_reserve_exact(terms.len());
    reserved.map_err(|_| AraimError::NumericalFailure)?;
    let mut anchor: Option<T> = None;
    let mut previous = (f64::NAN, None);
    for term in terms {
        let ln_ratio = term.weight.approx_ln() - ln_target;
        search.push(SearchTerm {
            ln_ratio,
            ratio: libm::exp(ln_ratio),
            sigma: term.sigma.approx(),
            offset: 0.0,
            modified: term.class.is_some(),
        });
        if previous.0 != ln_ratio {
            // A modified Q jumps to 1/2, so a weight up to twice the target
            // still puts the root at or above the offset.
            let quantile = if ln_ratio >= core::f64::consts::LN_2 {
                quantile_from_ln(-ln_ratio)
            } else if ln_ratio > 0.0 {
                term.class
                    .map(|_| 0.0)
                    .or_else(|| cephes::normal_isf(libm::exp(-ln_ratio)))
            } else {
                None
            };
            previous = (ln_ratio, quantile);
        }
        if let Some(quantile) = previous.1 {
            let root = term.offset.add(&term.sigma.mul_f64(quantile));
            let is_larger = |known: &T| root.sub(known).approx() > 0.0;
            if anchor.as_ref().is_none_or(is_larger) {
                anchor = Some(root);
            }
        }
    }
    let anchor = anchor.ok_or(Undecided)?.midpoint();
    for (term, exact) in search.iter_mut().zip(terms) {
        term.offset = exact.offset.sub(&anchor).approx();
        let usable = term.offset.is_finite() && term.sigma.is_finite() && term.sigma > 0.0;
        if !usable || term.ln_ratio.is_nan() {
            return Err(Stop::Undecided);
        }
    }
    Ok(Search {
        anchor,
        terms: search,
        ln_target,
    })
}

/// `(ln(R / target), d/dt ln R)` at `t` in doubles.
fn search_risk(t: f64, terms: &[SearchTerm]) -> (f64, f64) {
    let mut sum = 0.0_f64;
    let mut slope = 0.0_f64;
    let mut use_logarithms = false;
    for term in terms {
        let x = (t - term.offset) / term.sigma;
        if term.modified && x <= 0.0 {
            sum += term.ratio;
        } else if x <= NORMAL_Q_UNDERFLOW_X {
            sum += term.ratio * cephes::normal_cdf(-x);
            slope -= term.ratio * normal_density(x) / term.sigma;
        } else {
            use_logarithms |= term.ln_ratio > 600.0;
        }
    }
    if sum.is_finite() && sum > 0.0 && !use_logarithms {
        return (libm::log(sum), slope / sum);
    }

    // The same sum relative to its largest term.
    let logarithms = terms.iter().map(|term| {
        let x = (t - term.offset) / term.sigma;
        if term.modified && x <= 0.0 {
            (term.ln_ratio, 0.0)
        } else {
            let (ln_tail, hazard) = ln_normal_tail(x);
            (term.ln_ratio + ln_tail, -hazard / term.sigma)
        }
    });
    let largest = logarithms
        .clone()
        .fold(f64::NEG_INFINITY, |largest, term| largest.max(term.0));
    if largest == f64::NEG_INFINITY {
        return (largest, 0.0);
    }
    let (mut sum, mut slope) = (0.0, 0.0);
    for (logarithm, derivative) in logarithms {
        let share = libm::exp(logarithm - largest);
        sum += share;
        if share > 0.0 {
            slope += share * derivative;
        }
    }
    (largest + libm::log(sum), slope / sum)
}

fn normal_density(x: f64) -> f64 {
    libm::exp(-0.5 * x * x - HALF_LN_2PI)
}

/// `(ln Q(x), density(x) / Q(x))` over the full range of doubles.
fn ln_normal_tail(x: f64) -> (f64, f64) {
    if x <= 30.0 {
        let tail = cephes::normal_cdf(-x);
        return (libm::log(tail), normal_density(x) / tail);
    }
    if x > 1.0e150 {
        return (f64::NEG_INFINITY, x);
    }
    let hazard = (1..=16).rev().fold(x, |rest, k| x + k as f64 / rest);
    (-0.5 * x * x - HALF_LN_2PI - libm::log(hazard), hazard)
}

/// About `Q^-1(exp(ln_p))` for `ln_p <= -ln 2`.
fn quantile_from_ln(ln_p: f64) -> Option<f64> {
    if ln_p > -690.0 {
        return cephes::normal_isf(libm::exp(ln_p));
    }
    let depth = -ln_p - HALF_LN_2PI;
    let mut x = (2.0 * (depth - 0.5 * libm::log(2.0 * depth))).sqrt();
    for _ in 0..4 {
        let (ln_tail, hazard) = ln_normal_tail(x);
        x += (ln_tail - ln_p) / hazard;
    }
    x.is_finite().then_some(x)
}

/// The level relative to the anchor in doubles: Newton steps on `ln R` inside a
/// bracket, and bisection where a step leaves the bracket or stalls.
fn search_root(terms: &[SearchTerm]) -> Option<f64> {
    // With the equal share of the target per term as the upper end
    // (ADD v3.1 Appendix B Eq. (72)).
    let ln_count = libm::log(terms.len() as f64);
    let mut high = 0.0_f64;
    let mut previous = (f64::NAN, 0.0);
    for term in terms {
        if previous.0 != term.ln_ratio {
            let ln_share = -term.ln_ratio - ln_count;
            let quantile = if ln_share <= -core::f64::consts::LN_2 {
                quantile_from_ln(ln_share)?
            } else {
                0.0
            };
            previous = (term.ln_ratio, quantile);
        }
        // A term whose whole weight fits into its share sets no bound.
        if -term.ln_ratio < ln_count {
            high = high.max(term.offset + previous.1 * term.sigma);
        }
    }

    let smallest_sigma = terms
        .iter()
        .fold(f64::MAX, |smallest, term| smallest.min(term.sigma));
    let mut at = 0.0;
    let (mut value, mut slope) = search_risk(at, terms);
    let mut low = 0.0;
    if value <= 0.0 {
        // Rounding of the anchor; the root is just below it.
        high = 0.0;
        let mut step = smallest_sigma * 1.0e-12;
        loop {
            low -= step;
            step *= 16.0;
            let next = search_risk(low, terms).0;
            if next > 0.0 {
                break;
            }
            if !low.is_finite() || next.is_nan() {
                return None;
            }
        }
    } else {
        let mut step = high.max(smallest_sigma * 1.0e-12);
        while search_risk(high, terms).0 > 0.0 {
            low = high;
            high += step;
            step *= 2.0;
            if !high.is_finite() {
                return None;
            }
        }
    }

    let mut bisect = false;
    for _ in 0..MAX_SEARCH_STEPS {
        if value.abs() <= 2.0e-14 {
            return Some(at);
        }
        let newton = at - value / slope;
        let next = if !bisect && newton > low && newton < high {
            newton
        } else if low > 0.0 && high > 16.0 * low {
            low.sqrt() * high.sqrt()
        } else if low == 0.0 && high > 1.0e-280 {
            // Unknown magnitude: the middle of the exponents down to 1e-60 of
            // the upper end, then zero itself.
            let floor = high * 1.0e-60;
            if search_risk(floor, terms).0 <= 0.0 {
                return Some(floor);
            }
            low = floor;
            low.sqrt() * high.sqrt()
        } else {
            low + 0.5 * (high - low)
        };
        if next <= low || next >= high {
            // The bracket holds no other double.
            return Some(high);
        }
        let last = value;
        at = next;
        (value, slope) = search_risk(at, terms);
        if value.is_nan() {
            return None;
        }
        if value > 0.0 {
            low = at;
        } else {
            high = at;
        }
        bisect = !bisect && value.abs() > 0.5 * last.abs();
    }
    None
}

/// The sum of the tails at one point, with the slope and what bounds its change.
struct Evaluation<T> {
    tails: T,
    /// Minus the derivative of the sum.
    slope: T,
    /// The largest `|x| / sigma` and `1 / sigma` over the evaluated tails.
    steepness: (f64, f64),
    /// Half width around the point over which the negligible terms stay so.
    reach: f64,
}

impl<T: Real> Evaluation<T> {
    /// The terms with [`Side::Tail`] with about `bits` correct bits relative to
    /// `rest`.
    fn new(
        context: T::Context,
        terms: &[RiskTerm<T>],
        search: &Search<T>,
        sides: &[Side],
        rest: &T,
        point: &T,
        bits: f64,
    ) -> Self {
        let log2_e = core::f64::consts::LOG2_E;
        // Terms below this fraction of the rest are only bounded.
        let negligible = -bits - 40.0;
        let ln_rest = rest.approx_ln();
        let mut tails = T::from_f64(context, 0.0);
        let mut slope = T::from_f64(context, 0.0);
        let mut steepness = (0.0_f64, 0.0_f64);
        let mut reach = f64::INFINITY;
        for ((term, search_term), side) in terms.iter().zip(&search.terms).zip(sides) {
            if *side != Side::Tail {
                continue;
            }
            let x = point.sub(&term.offset).div(&term.sigma);
            let about = x.approx();
            // An upper bound of log2 of the term relative to the rest. It is
            // taken a little below `x`, so that it holds around it.
            let share = if about > 2.0 && x.radius() < 1.0e-7 * about {
                let below = about * (1.0 - 1.0e-6);
                let ln_ratio = search_term.ln_ratio + (search.ln_target - ln_rest);
                (ln_ratio - 0.5 * below * below) * log2_e
            } else {
                f64::INFINITY
            };
            let sigma = search_term.sigma;
            if share < negligible {
                let bound = share + ln_rest * log2_e + 1.0;
                let hazard = libm::log2((about + 1.0) / sigma) + 1.0;
                tails = tails.add(&T::zero_to_exp2(context, bound));
                slope = slope.add(&T::zero_to_exp2(context, bound + hazard));
                reach = reach.min(1.0e-7 * about * sigma);
                continue;
            }
            let (tail, density) = x.normal_tail(bits + share.min(0.0));
            tails = tails.add(&term.weight.mul(&tail));
            slope = slope.add(&term.weight.mul(&density).div(&term.sigma));
            let inverse = 1.001 / sigma;
            steepness.0 = steepness.0.max(x.magnitude() * inverse);
            steepness.1 = steepness.1.max(inverse);
        }
        Self {
            tails,
            slope,
            steepness,
            reach,
        }
    }

    /// Bounds of minus the derivative within `half_width` of the point, or
    /// `None` where it is not known to stay within a factor of about 5/4.
    ///
    /// `ln density((y - offset) / sigma)` changes by at most
    /// `(|x| + d) d` for a change `d` of its argument.
    fn slope_within(&self, half_width: f64) -> Option<T> {
        let change = (self.steepness.0 + self.steepness.1 * self.steepness.1 * half_width)
            * half_width
            * 1.001;
        (change < 0.25 && half_width <= self.reach).then(|| self.slope.widened(1.2 * change))
    }
}

/// An interval around `point` at whose ends the order of a decreasing sum and
/// its target is known, which `has_order` tells.
///
/// The terms may be far steeper than the digits of a large level resolve. Their
/// sum is then open next to the root, but the root itself is known well.
fn bracket<T: Real>(
    context: T::Context,
    point: &T,
    has_order: impl Fn(&T, Ordering) -> bool,
) -> Result<T, Undecided> {
    let scale = libm::log2(point.magnitude()).ceil();
    let finest = -10.0 - T::precision(context);
    let mut width = finest;
    while width <= finest + 40.0 {
        let step = T::from_f64(context, libm::exp2(scale + width));
        let (low, high) = (point.sub(&step), point.add(&step));
        if has_order(&low, Ordering::Greater) && has_order(&high, Ordering::Less) {
            return Ok(low.add(&T::zero_to_exp2(context, scale + width + 1.0)));
        }
        width += 5.0;
    }
    Err(Undecided)
}

/// The point at which the terms with [`Side::Tail`] add up to `rest`, from a
/// point close to it.
fn enclose_root<T: Real>(
    context: T::Context,
    terms: &[RiskTerm<T>],
    search: &Search<T>,
    sides: &[Side],
    rest: &T,
    start: T,
    accuracy: f64,
) -> Result<T, Undecided> {
    let accuracy = accuracy.min(T::precision(context));
    let mut point = start;
    let mut best: Option<T> = None;
    // The number of correct bits about doubles with each refinement.
    let all = T::precision(context).min(20.0 + accuracy);
    let mut bits = FIRST_BITS.min(all);
    let mut refinements = 0;
    // Points below and above the root, for a start that is not close to it.
    let (mut low, mut high): (Option<T>, Option<T>) = (None, None);
    let mut last = f64::INFINITY;
    for _ in 0..MAX_SEARCH_STEPS {
        let evaluation = Evaluation::new(context, terms, search, sides, rest, &point, bits);
        let excess = evaluation.tails.sub(rest);
        let step = excess.div(&evaluation.slope);
        let half_width = 2.0 * step.magnitude();
        let enclosed = evaluation.slope_within(half_width).and_then(|slope| {
            let step = excess.div(&slope);
            (step.magnitude() <= half_width).then(|| point.add(&step))
        });
        let Some(root) = enclosed else {
            let Ok(side) = excess.sign() else {
                // The point is as close as these digits can tell.
                if bits == all {
                    let is_above = |point: &T, expected: Ordering| {
                        let at = Evaluation::new(context, terms, search, sides, rest, point, bits);
                        at.tails.compare(rest) == Ok(expected)
                    };
                    return bracket(context, &point, is_above);
                }
                bits = all;
                continue;
            };
            // Newton steps on the logarithm of the sum, which is nearly linear
            // where one tail dominates, and bisection where they do not serve.
            // Close to the root the logarithms in doubles do not differ.
            let relative = excess.div(rest).approx();
            let ratio = if relative.abs() < 0.5 {
                libm::log1p(relative)
            } else {
                evaluation.tails.approx_ln() - rest.approx_ln()
            };
            let step = evaluation.tails.div(&evaluation.slope).mul_f64(ratio);
            let usable = step.magnitude().is_finite() && ratio.abs() <= 0.5 * last;
            last = if usable { ratio.abs() } else { f64::INFINITY };
            let next = point.add(&step).midpoint();
            if side == Ordering::Greater {
                low = Some(point.clone());
            } else {
                high = Some(point.clone());
            }
            let is_inside = |next: &T| {
                low.as_ref().is_none_or(|low| next.sub(low).approx() > 0.0)
                    && high
                        .as_ref()
                        .is_none_or(|high| high.sub(next).approx() > 0.0)
            };
            point = match (&low, &high) {
                (Some(low), Some(high)) if !usable || !is_inside(&next) => {
                    low.add(high).mul_f64(0.5).midpoint()
                }
                _ if step.magnitude().is_finite() => next,
                _ => return Err(Undecided),
            };
            continue;
        };
        refinements += 1;
        let radius = root.ln2_radius();
        if radius <= libm::log2(root.approx().abs()) - accuracy {
            return Ok(root);
        }
        let is_better = |best: &T| radius <= best.ln2_radius() - 1.0;
        if (bits == all && !best.as_ref().is_none_or(is_better)) || refinements >= MAX_REFINEMENTS {
            // Further steps do not help at this precision.
            break;
        }
        point = root.midpoint();
        bits = (2.0 * bits).min(all);
        best = Some(root);
    }
    best.ok_or(Undecided)
}
