//! First-class broadcast-ephemeris positioning and a precise-with-broadcast
//! fallback entry that carries source and staleness provenance.
//!
//! Precise products (SP3 orbit and clock) deliver the most accurate satellite
//! positions, but they publish with latency and require a network fetch, so the
//! product for the exact requested epoch is not always on hand. Broadcast
//! ephemeris, decoded from the navigation message a receiver already tracks, is
//! always available and needs no network, which is what enables real-time and
//! offline positioning. The accuracy gap between the two is bounded and well
//! characterized (see the accuracy-delta note below), so a system that prefers
//! precise when it is fresh and degrades to broadcast otherwise gets the best
//! available fix at every epoch without ever stalling.
//!
//! This module wires those two paths into the public surface:
//!
//! - [`solve_broadcast`] is the explicit broadcast-only SPP entry. A
//!   [`BroadcastEphemeris`] is an [`EphemerisSource`], so feeding it to the
//!   generic [`solve`](crate::positioning::solve) already works; this is the
//!   supported, named real-time/offline mode rather than that fact left implicit.
//!   The decode-to-source half of the pipeline is
//!   [`BroadcastRecord::from_lnav`](crate::ephemeris::BroadcastRecord::from_lnav),
//!   which turns decoded GPS LNAV subframes into a record a
//!   [`BroadcastEphemeris`] can hold, so the full chain is
//!   `lnav::decode -> BroadcastRecord::from_lnav -> BroadcastStore -> solve_broadcast`.
//! - [`solve_with_fallback`] is the unified entry: try the precise path through
//!   the product-staleness selection layer ([`select_sp3`]); if no precise
//!   product covers the epoch or the nearest one is beyond the staleness cap,
//!   fall back to the broadcast path. The result is a [`SourcedSolution`] whose
//!   [`FixSource`] names which source produced the fix (precise-exact,
//!   precise-degraded, or broadcast) and carries the [`StalenessMetadata`] /
//!   rejection reason, so a degraded or substituted answer is never silent.
//! - [`solve_with_fallback_with_options`] is the same entry with
//!   [`FallbackOptions`]: the validation limits and coarse search of a
//!   [`SolvePolicy`], and separate inputs for the broadcast solve. A fix the policy
//!   refuses is an error of the source that gave it and never a reason to change
//!   the source.
//!
//! # Correctness
//!
//! When a precise product covers the requested epoch, the selection layer returns
//! the caller's product untouched and the fallback solve is bit-for-bit identical
//! to calling [`solve`](crate::positioning::solve) on that SP3 directly: the
//! broadcast path is purely additive and changes no precise-present output bit. A
//! solve failure on a product that covers the exact epoch is a genuine error,
//! surfaced as [`FallbackError::Precise`] rather than masked by silently
//! re-solving on broadcast. Broadcast is used when the staleness selection
//! declines outright, or when a stale-but-within-cap product is selected and then
//! cannot serve the epoch; in both cases the result's [`FixSource::Broadcast`]
//! records the reason ([`BroadcastReason`]), so the source is never substituted
//! silently.
//!
//! # Expected broadcast-vs-precise accuracy delta
//!
//! The broadcast and precise SPP solutions differ by the broadcast signal-in-space
//! range error (SISRE): the broadcast orbit and clock are a least-squares fit and
//! a polynomial extrapolation, where the precise product is a post-processed
//! estimate. For healthy GPS the broadcast orbit error is roughly 1-2 m RMS (3D),
//! dominated by the along-track and radial components, and the broadcast clock
//! differs from the precise clock by 0.69 m RMS (0.64 m with each epoch's common
//! datum removed) on the committed reference day (see
//! [`crate::broadcast_comparison`], which measures exactly this). A common
//! per-epoch clock offset absorbs into the estimated receiver clock, but the
//! per-satellite orbit error and clock scatter do not. The remaining difference
//! between the two sources is the group delay: on single-frequency code the model
//! subtracts the broadcast TGD from the broadcast clock (RTKLIB `pntpos`), and a
//! precise source, whose clock is the ionosphere-free clock, carries no delay to
//! subtract, a further per-satellite amount. Both models apply the relativistic
//! clock term, the broadcast one within its clock and the precise one as RTKLIB
//! `peph2pos` adds it. Mapped through the geometry, the *position* difference
//! between a broadcast-only and a precise SPP fix on the same pseudoranges is a
//! few metres at a single epoch. The reference-arc integration test
//! `broadcast_spp_fallback_arc` measures 5.66 m and 5.73 m at the arc's two
//! epochs and asserts agreement within a labeled 8 m bound, 40% above the larger;
//! that bound is the documented accuracy delta, not a bit-exact claim (two
//! orbit/clock sources legitimately differ at the metre level).
//!
//! # Network
//!
//! This module is pure and no-network, like the rest of `sidereon-core`: it
//! selects among products the caller has already parsed and solves in memory.
//! Fetching SP3/clock products or collecting the navigation message is a
//! per-binding concern.

use crate::estimation::recipe::StrategyId;
use crate::rinex_nav::BroadcastEphemeris;
use crate::sp3::Sp3;
use crate::staleness::{select_sp3, SelectionError, StalenessMetadata, StalenessPolicy};

use super::ionosphere::receive_gpst_j2000_s;
use super::{
    run_reporting_fix, solve, EphemerisSource, EstimationRecipe, NequickGArithmeticSource,
    ReceiverSolution, SolveFailure, SolveInputs, SolvePolicy, SolvePolicyError, SppError,
};

/// Which ephemeris source produced a [`SourcedSolution`], with its provenance.
///
/// A fallback solve never substitutes a source silently: this enum is always
/// present on the result and records both which source was used and how it
/// related to the requested epoch.
///
/// This is not [`PartialEq`] because its broadcast reason can carry an
/// [`SppError`], which is not comparable; classify with the `is_*` accessors or
/// match on the variant.
#[derive(Debug, Clone)]
pub enum FixSource {
    /// A precise SP3 product produced the fix. The carried [`StalenessMetadata`]
    /// distinguishes a precise-exact result
    /// ([`DegradationKind::Exact`](crate::staleness::DegradationKind::Exact),
    /// zero staleness) from a precise-degraded one
    /// ([`DegradationKind::NearestPrior`](crate::staleness::DegradationKind::NearestPrior),
    /// nonzero staleness) and reports the source epoch and staleness.
    Precise(StalenessMetadata),
    /// The broadcast ephemeris path produced the fix because the precise path was
    /// not used. The carried [`BroadcastReason`] explains why, so the substitution
    /// is always explicit.
    Broadcast(BroadcastReason),
}

/// Why [`solve_with_fallback`] produced a fix from broadcast ephemeris.
///
/// A broadcast fix is never substituted silently: the result records whether the
/// precise selection was declined outright, or a stale-but-within-cap precise
/// product was selected and then turned out unusable for the requested epoch.
#[derive(Debug, Clone)]
pub enum BroadcastReason {
    /// The precise product staleness selection declined: there was no precise
    /// product set, none covering or preceding the epoch, or the nearest product
    /// was beyond the staleness cap. The selection layer's [`SelectionError`] is
    /// the exact reason.
    PreciseUnavailable(SelectionError),
    /// A stale (within-cap) precise product was selected, but it could not produce
    /// a fix for the requested epoch -- typically its coverage does not reach the
    /// epoch (an SP3 nearest-prior product ends before it). This is the
    /// "precise unavailable for this epoch" condition the fallback exists for, so
    /// broadcast was used; the selected product's staleness and the precise solve
    /// error are carried so the degraded-then-fell-back path is explicit. A solve
    /// failure on a product that DOES cover the epoch is a genuine error and is
    /// returned as [`FallbackError::Precise`] instead, not turned into this.
    PreciseDegradedUnusable {
        /// Staleness of the degraded precise product that was tried.
        staleness: StalenessMetadata,
        /// The precise solve error that triggered the fallback.
        error: SppError,
    },
}

impl BroadcastReason {
    /// The precise selection's staleness for the degraded-then-fell-back case, or
    /// `None` when the precise selection was declined outright. This is the
    /// staleness of the precise product that was *not* used; the broadcast fix
    /// itself carries no precise staleness.
    pub fn attempted_staleness(&self) -> Option<StalenessMetadata> {
        match self {
            BroadcastReason::PreciseUnavailable(_) => None,
            BroadcastReason::PreciseDegradedUnusable { staleness, .. } => Some(*staleness),
        }
    }
}

impl FixSource {
    /// Whether a precise SP3 product produced the fix (exact or degraded).
    pub fn is_precise(&self) -> bool {
        matches!(self, FixSource::Precise(_))
    }

    /// Whether the broadcast path produced the fix.
    pub fn is_broadcast(&self) -> bool {
        matches!(self, FixSource::Broadcast(_))
    }

    /// Whether a precise product covering the exact epoch produced the fix (no
    /// degradation, zero staleness).
    pub fn is_precise_exact(&self) -> bool {
        matches!(self, FixSource::Precise(meta) if meta.kind.is_exact())
    }

    /// The staleness metadata of the source that produced the fix: the precise
    /// product's staleness for a precise fix, or `None` for a broadcast fix (the
    /// broadcast fix is not backed by a precise product). For the
    /// degraded-then-fell-back case, the staleness of the precise product that was
    /// *tried* is available via
    /// [`BroadcastReason::attempted_staleness`].
    pub fn staleness(&self) -> Option<StalenessMetadata> {
        match self {
            FixSource::Precise(meta) => Some(*meta),
            FixSource::Broadcast(_) => None,
        }
    }
}

/// A receiver solution paired with the provenance of the ephemeris that produced
/// it.
///
/// Returned by [`solve_with_fallback`]. The public language bindings wrap this as
/// the real-time positioning result so callers always see which source and how
/// stale the fix is. [`solve_with_fallback_with_options`] returns it too.
#[derive(Debug, Clone)]
pub struct SourcedSolution {
    /// The solved receiver position/clock with its geometry diagnostics.
    pub solution: ReceiverSolution,
    /// Which ephemeris source produced the fix, with its staleness/rejection
    /// provenance.
    pub source: FixSource,
}

/// Error from [`solve_with_fallback`], tagged with which path failed.
#[derive(Debug, Clone)]
pub enum FallbackError {
    /// A usable precise product was selected but its SPP solve failed. The
    /// fallback does not silently re-solve on broadcast in this case, since the
    /// precise product was fresh enough to use; the underlying solve error is
    /// surfaced.
    Precise(SppError),
    /// The broadcast fallback path was taken (the precise selection was declined)
    /// and its SPP solve failed.
    Broadcast(SppError),
}

impl core::fmt::Display for FallbackError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FallbackError::Precise(error) => write!(f, "precise SPP solve failed: {error}"),
            FallbackError::Broadcast(error) => {
                write!(f, "broadcast-fallback SPP solve failed: {error}")
            }
        }
    }
}

impl std::error::Error for FallbackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            FallbackError::Precise(error) | FallbackError::Broadcast(error) => Some(error),
        }
    }
}

/// Options for [`solve_with_fallback_with_options`].
///
/// The default is a call of [`solve_with_fallback`] with
/// [`StalenessPolicy::default`] and with geodetic coordinates.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct FallbackOptions<'a> {
    /// How stale a precise product may be before broadcast is preferred.
    pub staleness: StalenessPolicy,
    /// Whether to return the position in geodetic coordinates too.
    pub with_geodetic: bool,
    /// The validation limits and coarse search for the solve on either source.
    /// `None` is [`SolvePolicy::default`]: the limits of
    /// [`SolutionValidationOptions::default`](crate::quality::SolutionValidationOptions)
    /// and no coarse search. A policy with
    /// [`SolutionValidationOptions::none`](crate::quality::SolutionValidationOptions::none)
    /// accepts every fix.
    pub policy: Option<SolvePolicy>,
    /// Inputs for the solve on broadcast. `None` uses those of the precise solve.
    ///
    /// They are for models that depend on the source, such as ionosphere
    /// coefficients of the navigation product. The fields that state the
    /// measurement have to be the same bit for bit, or the call is refused with
    /// [`FallbackPolicyError::BroadcastInputs`] before any solve:
    /// `observations` (rows and their order), `pseudorange_code`, `t_rx_j2000_s`,
    /// `t_rx_second_of_day_s` and `day_of_year`. Every other field may differ. It
    /// is read, and its validity checked, only when broadcast is solved on.
    pub broadcast_inputs: Option<&'a SolveInputs>,
}

impl Default for FallbackOptions<'_> {
    fn default() -> Self {
        Self {
            staleness: StalenessPolicy::default(),
            with_geodetic: super::DEFAULT_WITH_GEODETIC,
            policy: None,
            broadcast_inputs: None,
        }
    }
}

impl<'a> FallbackOptions<'a> {
    /// Set [`Self::staleness`].
    #[must_use]
    pub const fn with_staleness(mut self, staleness: StalenessPolicy) -> Self {
        self.staleness = staleness;
        self
    }

    /// Set [`Self::with_geodetic`](field@Self::with_geodetic).
    #[must_use]
    pub const fn with_geodetic(mut self, with_geodetic: bool) -> Self {
        self.with_geodetic = with_geodetic;
        self
    }

    /// Set [`Self::policy`].
    #[must_use]
    pub const fn with_policy(mut self, policy: Option<SolvePolicy>) -> Self {
        self.policy = policy;
        self
    }

    /// Set [`Self::broadcast_inputs`].
    #[must_use]
    pub const fn with_broadcast_inputs(
        mut self,
        broadcast_inputs: Option<&'a SolveInputs>,
    ) -> Self {
        self.broadcast_inputs = broadcast_inputs;
        self
    }
}

/// Error from [`solve_with_fallback_with_options`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum FallbackPolicyError {
    /// The precise solve failed on a product covering the epoch, or the policy
    /// refused the fix of the selected product, covering or stale. Broadcast was
    /// not tried.
    Precise(SolvePolicyError),
    /// Broadcast was used, and its solve failed or the policy refused its fix.
    Broadcast(SolvePolicyError),
    /// [`FallbackOptions::broadcast_inputs`] state another measurement than the
    /// inputs of the precise solve. Neither source was tried.
    BroadcastInputs {
        /// The first field of [`SolveInputs`] found to differ.
        field: &'static str,
    },
}

impl core::fmt::Display for FallbackPolicyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Precise(error) => write!(f, "precise solve: {error}"),
            Self::Broadcast(error) => write!(f, "broadcast-fallback solve: {error}"),
            Self::BroadcastInputs { field } => write!(
                f,
                "the broadcast inputs differ from the precise inputs in {field}"
            ),
        }
    }
}

impl std::error::Error for FallbackPolicyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Precise(error) | Self::Broadcast(error) => Some(error),
            Self::BroadcastInputs { .. } => None,
        }
    }
}

/// Solve a receiver position from broadcast ephemeris ALONE: the supported
/// real-time / offline single-point-positioning mode.
///
/// This is the explicit broadcast-only entry point. Broadcast ephemeris decoded
/// from the navigation message is always available and needs no network, so this
/// is the path a receiver uses when no precise product is on hand. It is a thin,
/// named wrapper over the generic [`solve`](crate::positioning::solve): a
/// [`BroadcastEphemeris`] is an [`EphemerisSource`], so the result is bit-for-bit
/// identical to calling `solve(&broadcast, inputs, with_geodetic)`. Taking the
/// concrete [`BroadcastEphemeris`] makes the broadcast-only contract explicit in
/// the type system rather than relying on the caller to pass the right source.
///
/// The store can come from a parsed RINEX navigation file
/// (`BroadcastEphemeris::from_nav`)
/// or from records decoded straight off the air via
/// [`BroadcastRecord::from_lnav`](crate::ephemeris::BroadcastRecord::from_lnav)
/// and `BroadcastEphemeris::new`,
/// which closes the `lnav::decode -> broadcast source` half of the real-time
/// pipeline.
///
/// For other validation limits or a coarse search, pass the store to
/// [`solve_with_policy`](crate::positioning::solve_with_policy).
pub fn solve_broadcast(
    broadcast: &BroadcastEphemeris,
    inputs: &SolveInputs,
    with_geodetic: bool,
) -> Result<ReceiverSolution, SppError> {
    solve(broadcast, inputs, with_geodetic)
}

/// Solve a receiver position, preferring precise products and falling back to
/// broadcast ephemeris, reporting which source was used and how stale it is.
///
/// The precise path is tried first through the product-staleness selection layer
/// ([`select_sp3`]) at the receive epoch (`inputs.t_rx_j2000_s`):
///
/// - If a precise product covers the epoch
///   ([`crate::staleness::DegradationKind::Exact`]) it is
///   used. The solve is bit-for-bit identical to
///   [`solve`](crate::positioning::solve) on that SP3 (the selection layer borrows
///   the caller's product untouched), and the result is
///   [`FixSource::Precise`] with zero staleness. A solve failure here is a genuine
///   error (the data covers the epoch), returned as [`FallbackError::Precise`],
///   never masked by a silent broadcast re-solve.
/// - If a stale-but-within-cap precise product is selected
///   ([`crate::staleness::DegradationKind::NearestPrior`]) and it actually produces a fix, the
///   result is [`FixSource::Precise`] carrying the nonzero
///   [`StalenessMetadata`]. If instead it cannot serve the requested epoch (its
///   coverage ends before it, so the solve fails on missing ephemeris), broadcast
///   produces the fix and the result is
///   [`FixSource::Broadcast`]`(`[`BroadcastReason::PreciseDegradedUnusable`]`)`,
///   carrying the tried product's staleness and the precise solve error. This is
///   the "precise unavailable for this epoch" condition the fallback exists for.
/// - If the precise selection is declined outright (no product set, none covering
///   or preceding the epoch, or the nearest beyond the staleness cap), broadcast
///   produces the fix and the result is
///   [`FixSource::Broadcast`]`(`[`BroadcastReason::PreciseUnavailable`]`)` carrying
///   the selection layer's [`SelectionError`].
///
/// A broadcast fix is therefore never substituted silently: its [`BroadcastReason`]
/// always records why precise was not used.
///
/// Both solves take the ionosphere coefficients `broadcast` states for the receive
/// epoch where the inputs state none
/// ([`EphemerisSource::broadcast_ionosphere_at_gpst_j2000_s`]), and evaluate NeQuick-G
/// with its arithmetic ([`EphemerisSource::nequick_g_arithmetic`]). An SBAS ionosphere
/// grid of `broadcast` ([`EphemerisSource::sbas_iono_grid_at_gpst_j2000_s`]) is taken by
/// the solve on broadcast alone where the inputs state none. An epoch assembled from
/// RINEX or RTCM over an SBAS-corrected source states the grid in `inputs.sbas_iono`,
/// and then both solves take it. To solve on precise orbits without it, set `sbas_iono`
/// to `None` there, and give the assembled inputs as the broadcast inputs of
/// [`solve_with_fallback_with_options`].
///
/// Both solves apply the limits of
/// [`SolutionValidationOptions::default`](crate::quality::SolutionValidationOptions),
/// as [`solve`](crate::positioning::solve) does. A fix outside them is an error of the
/// source it was solved on, also on a stale product: broadcast is not tried in its
/// place. [`solve_with_fallback_with_options`] takes other limits.
///
/// `policy` bounds how stale a precise product may be before broadcast is
/// preferred; a generous cap keeps precise in use across normal product latency,
/// a zero cap forces broadcast whenever no product covers the exact epoch.
pub fn solve_with_fallback(
    precise: &[Sp3],
    broadcast: &dyn EphemerisSource,
    inputs: &SolveInputs,
    policy: StalenessPolicy,
    with_geodetic: bool,
) -> Result<SourcedSolution, FallbackError> {
    let limits = SolvePolicy::default();
    solve_precise_first(
        precise,
        broadcast,
        [inputs; 2],
        policy,
        with_geodetic,
        limits,
    )
    .map_err(|failed| match failed {
        SourceFailure::Precise(failure) => FallbackError::Precise(failure.into_spp_error()),
        SourceFailure::Broadcast(failure) => FallbackError::Broadcast(failure.into_spp_error()),
    })
}

/// [`solve_with_fallback`] with [`FallbackOptions`]: a [`SolvePolicy`] for the
/// solve on either source, and separate inputs for the solve on broadcast.
///
/// A policy is applied as
/// [`solve_with_policy`](crate::positioning::solve_with_policy) applies it. The
/// source is chosen by whether a product can give a fix, not by whether the policy
/// accepts it:
///
/// - A fix from the selected product that the policy refuses is
///   [`FallbackPolicyError::Precise`], also when the product is stale. Broadcast
///   is not tried in its place.
/// - A stale product that gives no fix at all leads to broadcast, with
///   [`BroadcastReason::PreciseDegradedUnusable`] carrying the solve error. With
///   a coarse search this means that no start reached a fix, and the error is the one
///   [`solve_with_policy`](crate::positioning::solve_with_policy) gives.
/// - If a start of the coarse search reached a fix on the selected product and
///   none was accepted, the result is [`FallbackPolicyError::Precise`] with the
///   error [`solve_with_policy`](crate::positioning::solve_with_policy) gives for
///   that product.
/// - A refused broadcast fix is [`FallbackPolicyError::Broadcast`].
///
/// Without a coarse search and without broadcast inputs, solution and source are
/// those of [`solve_with_fallback`] bit for bit where a fix is inside the limits of
/// both, and so is the [`SppError`] of a failed solve, in [`SolvePolicyError::Solve`].
/// A coarse search solves from several starts and returns the best accepted fix,
/// which can differ from the fix reached from the initial guess, in its last digits
/// or by more, and can exist where the solve from the initial guess fails, so the
/// source can differ as well. A fix without redundancy is not a candidate and gives
/// [`SolvePolicyError::NoCoarseSolution`].
///
/// As in [`solve_with_fallback`], both solves evaluate NeQuick-G with the
/// arithmetic of `broadcast`.
pub fn solve_with_fallback_with_options(
    precise: &[Sp3],
    broadcast: &dyn EphemerisSource,
    inputs: &SolveInputs,
    options: FallbackOptions<'_>,
) -> Result<SourcedSolution, FallbackPolicyError> {
    let broadcast_inputs = options.broadcast_inputs.unwrap_or(inputs);
    if let Some(field) = differing_measurement(inputs, broadcast_inputs) {
        return Err(FallbackPolicyError::BroadcastInputs { field });
    }
    solve_precise_first(
        precise,
        broadcast,
        [inputs, broadcast_inputs],
        options.staleness,
        options.with_geodetic,
        options.policy.unwrap_or_default(),
    )
    .map_err(|failed| match failed {
        SourceFailure::Precise(failure) => FallbackPolicyError::Precise(failure.into()),
        SourceFailure::Broadcast(failure) => FallbackPolicyError::Broadcast(failure.into()),
    })
}

/// The first field in which `a` and `b` state another measurement, by bits.
fn differing_measurement(a: &SolveInputs, b: &SolveInputs) -> Option<&'static str> {
    let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
    let rows = a.observations.len() == b.observations.len()
        && a.observations.iter().zip(&b.observations).all(|(a, b)| {
            a.satellite_id == b.satellite_id && same(a.pseudorange_m, b.pseudorange_m)
        });
    [
        ("observations", rows),
        ("pseudorange_code", a.pseudorange_code == b.pseudorange_code),
        ("t_rx_j2000_s", same(a.t_rx_j2000_s, b.t_rx_j2000_s)),
        (
            "t_rx_second_of_day_s",
            same(a.t_rx_second_of_day_s, b.t_rx_second_of_day_s),
        ),
        ("day_of_year", same(a.day_of_year, b.day_of_year)),
    ]
    .into_iter()
    .find_map(|(field, same)| (!same).then_some(field))
}

/// A failed solve and the source it ran on.
enum SourceFailure {
    Precise(SolveFailure),
    Broadcast(SolveFailure),
}

/// The choice of source shared by [`solve_with_fallback`] and
/// [`solve_with_fallback_with_options`].
fn solve_precise_first(
    precise: &[Sp3],
    broadcast: &dyn EphemerisSource,
    [precise_inputs, broadcast_inputs]: [&SolveInputs; 2],
    staleness: StalenessPolicy,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<SourcedSolution, SourceFailure> {
    let recipe = EstimationRecipe::spp();
    let solve_on = |eph: &dyn EphemerisSource, inputs: &SolveInputs| {
        run_reporting_fix(
            StrategyId::spp_reference(),
            &recipe,
            eph,
            inputs,
            with_geodetic,
            policy,
        )
    };
    let reason = match select_sp3(precise, precise_inputs.t_rx_j2000_s, staleness) {
        Ok(selection) => {
            let metadata = selection.metadata();
            let t_gpst_j2000_s = receive_gpst_j2000_s(&selection, precise_inputs);
            let precise =
                NequickGArithmeticSource::new(&selection, broadcast.nequick_g_arithmetic())
                    .with_broadcast_ionosphere(
                        broadcast.broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s),
                    );
            match solve_on(&precise, precise_inputs) {
                Ok(solution) => {
                    return Ok(SourcedSolution {
                        solution,
                        source: FixSource::Precise(metadata),
                    });
                }
                // A degraded (stale, within-cap) product was selected but could
                // not produce a fix for the requested epoch. That is exactly the
                // condition the fallback exists for, so use broadcast and record
                // the degraded-then-fell-back provenance.
                Err(SolveFailure::NoFix(error)) if !metadata.kind.is_exact() => {
                    BroadcastReason::PreciseDegradedUnusable {
                        staleness: metadata,
                        error,
                    }
                }
                // Either the product covers the exact epoch, so a solve failure is
                // a genuine error (geometry, inputs, or a real ephemeris gap), or
                // the product served the epoch and its fix was refused. Surface it
                // rather than masking it on broadcast.
                Err(failure) => return Err(SourceFailure::Precise(failure)),
            }
        }
        Err(rejection) => BroadcastReason::PreciseUnavailable(rejection),
    };
    let solution = solve_on(broadcast, broadcast_inputs).map_err(SourceFailure::Broadcast)?;
    Ok(SourcedSolution {
        solution,
        source: FixSource::Broadcast(reason),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{SECONDS_PER_DAY, SECONDS_PER_HOUR};
    use crate::staleness::DegradationKind;

    fn meta(kind: DegradationKind, staleness_s: f64) -> StalenessMetadata {
        StalenessMetadata {
            kind,
            requested_epoch_j2000_s: 1000.0,
            source_epoch_j2000_s: 1000.0 - staleness_s,
            staleness_s,
            staleness_days: staleness_s / SECONDS_PER_DAY,
        }
    }

    #[test]
    fn fix_source_precise_exact_classification() {
        let exact = FixSource::Precise(meta(DegradationKind::Exact, 0.0));
        assert!(exact.is_precise());
        assert!(exact.is_precise_exact());
        assert!(!exact.is_broadcast());
        assert_eq!(exact.staleness().map(|m| m.staleness_s), Some(0.0));
    }

    #[test]
    fn fix_source_precise_degraded_is_not_exact() {
        let degraded = FixSource::Precise(meta(DegradationKind::NearestPrior, SECONDS_PER_HOUR));
        assert!(degraded.is_precise());
        assert!(!degraded.is_precise_exact());
        assert_eq!(
            degraded.staleness().map(|m| m.staleness_s),
            Some(SECONDS_PER_HOUR)
        );
    }

    #[test]
    fn fix_source_broadcast_unavailable_has_no_staleness_and_carries_reason() {
        let broadcast = FixSource::Broadcast(BroadcastReason::PreciseUnavailable(
            SelectionError::EmptyProductSet,
        ));
        assert!(broadcast.is_broadcast());
        assert!(!broadcast.is_precise());
        assert!(!broadcast.is_precise_exact());
        assert_eq!(broadcast.staleness(), None);
        assert!(matches!(
            broadcast,
            FixSource::Broadcast(BroadcastReason::PreciseUnavailable(
                SelectionError::EmptyProductSet
            ))
        ));
    }

    #[test]
    fn broadcast_degraded_reason_exposes_attempted_staleness() {
        let staleness = meta(DegradationKind::NearestPrior, 7200.0);
        let reason = BroadcastReason::PreciseDegradedUnusable {
            staleness,
            error: SppError::TooFewSatellites {
                used: 0,
                required: 4,
            },
        };
        // The broadcast fix carries no precise staleness of its own, but the
        // reason exposes the staleness of the precise product that was tried.
        assert_eq!(
            reason.attempted_staleness().map(|m| m.staleness_s),
            Some(7200.0)
        );
        let unavailable = BroadcastReason::PreciseUnavailable(SelectionError::EmptyProductSet);
        assert_eq!(unavailable.attempted_staleness(), None);
        assert_eq!(FixSource::Broadcast(reason).staleness(), None);
    }
}
