//! Ephemeris-source abstraction for SPP.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

use crate::astro::time::{DegradeReason, ExactEpoch, ExactEpochQuery, RtklibEpoch, Validated};
use crate::id::GnssSatelliteId;
use crate::ionex::NequickGArithmetic;
use crate::observables::{ObservableEphemerisSource, ObservableState, ObservablesError};
use crate::sbas::SbasIonoGrid;
use crate::sp3::{MmapPreciseEphemerisInterpolant, PreciseEphemerisInterpolant, Sp3};
use crate::spp::{BroadcastIonosphere, KlobucharCoeffs};

/// The relativistic clock term a positioning model applies to a source's satellite clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClockRelativity {
    /// The clock needs no term here: it carries one already (broadcast, SSR- and
    /// SBAS-corrected clocks) or the source defines none.
    NotApplicable,
    /// Add this term, seconds, to the clock: `-2 r·v / c²` for a precise product clock,
    /// as RTKLIB `peph2pos` forms it.
    Term(f64),
    /// The clock needs the term and it cannot be formed: the position 1 ms later, or the
    /// state itself, is outside the product's coverage. RTKLIB `peph2pos` returns no state
    /// there, and the positioning models decline the satellite.
    Unavailable,
}

impl ClockRelativity {
    /// The term, seconds, when there is one to add.
    pub const fn term(self) -> Option<f64> {
        match self {
            Self::Term(term_s) => Some(term_s),
            Self::NotApplicable | Self::Unavailable => None,
        }
    }
}

/// ECEF position (m) and satellite clock offset (s) at one transmit epoch.
pub type PositionClock = ([f64; 3], f64);

/// ECEF position (m), satellite clock offset (s) and single-frequency group delay (s,
/// `None` for none) at one transmit epoch, from one evaluation.
pub type PositionClockGroupDelay = ([f64; 3], f64, Option<f64>);

/// ECEF position (m) at one epoch with the satellite clock offset (s) where the
/// source has one, `None` for a position stated without a clock.
pub type PositionOptionalClock = ([f64; 3], Option<f64>);

/// A satellite as RTKLIB `satposs` places it for one first-frequency pseudorange,
/// with the delay RTKLIB `prange` subtracts from that code. Built by sources that
/// reproduce RTKLIB's broadcast selection, health and group-delay rules themselves.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtklibPlacedSatellite {
    pub(crate) position_m: [f64; 3],
    pub(crate) clock_s: f64,
    pub(crate) used_fallback_clock: bool,
    pub(crate) variance_m2: f64,
    pub(crate) unhealthy: bool,
    pub(crate) code_delay_m: f64,
    pub(crate) beidou_if_code_delay_m: f64,
    pub(crate) carrier_hz: f64,
}

/// A satellite state from RTKLIB `peph2pos` at the GPST transmission epoch.
#[doc(hidden)]
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtklibPreciseState {
    pub(crate) position_m: [f64; 3],
    /// Relativity-corrected product clock, or zero when the clock is absent.
    pub(crate) clock_s: f64,
    pub(crate) variance_m2: f64,
}

/// A source of satellite position and clock at a transmit epoch.
///
/// The SPP pipeline is written against this trait rather than a concrete product
/// so it can run on either a precise SP3 ephemeris or a broadcast navigation
/// message. The contract is exactly what the transmit-time iteration needs: the
/// ECEF position (meters) and the satellite clock offset (seconds) at a given
/// J2000 second, or `None` if the source has no usable ephemeris for that
/// satellite at that instant.
pub trait EphemerisSource {
    /// ECEF position (m) and satellite clock offset (s) for `sat` at `t_j2000_s`.
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)>;

    /// Whether the state this source returns for `sat` at `t_j2000_s` is extrapolated:
    /// the source interpolates records, and the epoch lies before the first or after
    /// the last of those of `sat`. `false` by default, for a source whose states are
    /// not interpolated. A source that wraps another returns the wrapped source's
    /// answer.
    fn extrapolates_at_j2000_s(&self, _sat: GnssSatelliteId, _t_j2000_s: f64) -> bool {
        false
    }

    /// ECEF position, clock and group delay at an exact transmission epoch,
    /// using the record selected at the exact binary value of
    /// `selection_j2000_s`. This scalar cannot preserve a civil label's
    /// sub-`f64` precision; use the epoch-query method for that.
    ///
    /// The default keeps existing sources compatible by rounding the epoch
    /// once to their J2000-seconds interface. Sources with split-epoch native
    /// arithmetic can override this method to retain its fractional second.
    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        match ExactEpoch::from_binary_j2000_seconds(selection_j2000_s) {
            Some(selection_epoch) => self.try_position_clock_group_delay_selected_at_epoch_query(
                sat,
                &epoch.query(),
                &selection_epoch,
            ),
            None => self.try_position_clock_group_delay_selected_at_j2000_s(
                sat,
                epoch.j2000_seconds(),
                selection_j2000_s,
            ),
        }
    }

    /// Clock used to place a transmission epoch, queried at an exact clock epoch.
    /// The default rounds once to the existing J2000-seconds interface; sources
    /// with exact native time arithmetic override it.
    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        match ExactEpoch::from_binary_j2000_seconds(selection_j2000_s) {
            Some(selection_epoch) => {
                self.try_transmit_epoch_clock_at_epoch_query(sat, &epoch.query(), &selection_epoch)
            }
            None => Ok(self
                .try_transmit_epoch_clock_s(sat, epoch.j2000_seconds(), selection_j2000_s)?
                .map(|clock| Validated {
                    value: clock.value,
                    degraded: clock.degraded,
                })),
        }
    }

    /// Selected state at an exact transmit query using an exact selection query.
    /// The default is an explicit compatibility adapter through the existing `f64`
    /// J2000-seconds method for both queries; native-time sources override it to preserve
    /// both epochs' precision.
    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.try_position_clock_group_delay_selected_at_j2000_s(
            sat,
            epoch.j2000_seconds(),
            selection_epoch.j2000_seconds(),
        )
    }

    /// Transmit clock at an exact query using an exact selection query. The default is an
    /// explicit compatibility adapter through the existing `f64` J2000-seconds method
    /// for both queries; native-time sources override it to preserve both epochs' precision.
    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        self.try_transmit_epoch_clock_s(sat, epoch.j2000_seconds(), selection_epoch.j2000_seconds())
    }

    /// Group delay, seconds, the single-frequency pseudorange model subtracts from the
    /// satellite clock of `sat` at `t_j2000_s`, or `None` for none.
    ///
    /// The clock [`Self::position_clock_at_j2000_s`] returns is the one RTKLIB
    /// `satposs` returns, without a group delay. BeiDou's clock refers to B3I,
    /// and its B1I/B3I ionosphere-free model uses the weighted B1I delay.
    /// RTKLIB `pntpos` applies the broadcast TGD or BGD to a single-frequency
    /// pseudorange (`prange`: `P1 - TGD`); the SPP model here subtracts this delay from
    /// the satellite clock instead, the same term on the other side of the equation.
    /// `None` by default: a precise clock carries no broadcast group delay.
    fn single_frequency_group_delay_s(
        &self,
        _sat: GnssSatelliteId,
        _t_j2000_s: f64,
    ) -> Option<f64> {
        None
    }

    /// Group delay for a BeiDou pseudorange relative to the source clock.
    /// The default interprets the supplied nominal delay as B1I and uses
    /// B1I/B3I for ionosphere-free code. Sources with another configured pair
    /// can resolve its delays from the selected broadcast record.
    fn beidou_spp_group_delay_s(
        &self,
        _sat: GnssSatelliteId,
        _selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        code.group_delay(crate::GnssSystem::BeiDou, nominal_delay_s)
    }

    /// BeiDou group delay for a state already read at `state_j2000_s`.
    /// `state_epoch` is the exact query when the state was selected at
    /// `selection_epoch`, or `None` for a scalar state selected at its own epoch.
    /// The default uses [`Self::beidou_spp_group_delay_s`]. Sources whose
    /// navigation record also depends on the state epoch use both epochs.
    fn beidou_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        _state_j2000_s: f64,
        _state_epoch: Option<&ExactEpochQuery>,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.beidou_spp_group_delay_s(sat, selection_epoch, code, nominal_delay_s)
    }

    /// Resolve the positioning group delay in seconds for `sat`, returning
    /// [`crate::Error::MissingBroadcastGroupDelay`] when the selected record
    /// cannot supply a correction for `code` rather than treating it as zero.
    #[doc(hidden)]
    fn try_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&ExactEpochQuery>,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Result<Option<f64>, crate::Error> {
        if sat.system == crate::GnssSystem::BeiDou {
            let resolved = self.beidou_spp_group_delay_for_state_s(
                sat,
                state_j2000_s,
                state_epoch,
                selection_epoch,
                code,
                nominal_delay_s,
            );
            if (nominal_delay_s.is_some() && resolved.is_none())
                || resolved.is_some_and(f64::is_nan)
            {
                return Err(crate::Error::MissingBroadcastGroupDelay(format!(
                    "{sat} lacks a broadcast group delay for {code:?}"
                )));
            }
            Ok(resolved)
        } else {
            Ok(code.group_delay(sat.system, nominal_delay_s))
        }
    }

    /// Code-aware transmit-epoch placement clock. Defaults to
    /// [`Self::try_transmit_epoch_clock_at_epoch_query`].
    #[doc(hidden)]
    fn try_transmit_epoch_clock_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        _code: super::PseudorangeCode,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        self.try_transmit_epoch_clock_at_epoch_query(sat, epoch, selection_epoch)
    }

    /// Code-aware position, clock, and resolved code group delay at `epoch`
    /// from the record selected at `selection_epoch` for `code`.
    #[doc(hidden)]
    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let Some(state) = self.try_position_clock_group_delay_selected_at_epoch_query(
            sat,
            epoch,
            selection_epoch,
        )?
        else {
            return Ok(None);
        };
        let (pos, clk, nominal_delay_s) = state.value;
        let delay = self.try_spp_group_delay_for_state_s(
            sat,
            epoch.j2000_seconds(),
            Some(epoch),
            selection_epoch,
            code,
            nominal_delay_s,
        )?;
        Ok(Some(Validated {
            value: (pos, clk, delay),
            degraded: state.degraded,
        }))
    }

    /// Code-aware position, clock, and resolved code group delay at scalar
    /// `t_j2000_s` (selected at `t_j2000_s`) for `code`, used by light-time
    /// recipes.
    #[doc(hidden)]
    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let Some(selection_epoch) = ExactEpoch::from_binary_j2000_seconds(t_j2000_s) else {
            return Ok(None);
        };
        let Some(state) = self.try_position_clock_group_delay_selected_at_epoch_query(
            sat,
            &selection_epoch,
            &selection_epoch,
        )?
        else {
            return Ok(None);
        };
        let (pos, clk, nominal_delay_s) = state.value;
        let delay = self.try_spp_group_delay_for_state_s(
            sat,
            t_j2000_s,
            None,
            &selection_epoch,
            code,
            nominal_delay_s,
        )?;
        Ok(Some(Validated {
            value: (pos, clk, delay),
            degraded: state.degraded,
        }))
    }

    /// Code-aware ephemeris variance (m²) at `state_epoch` from the record
    /// selected at `selection_epoch` for `code`.
    #[doc(hidden)]
    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        _code: super::PseudorangeCode,
    ) -> f64 {
        self.ephemeris_variance_at_epoch_query(sat, state_epoch, selection_epoch)
    }

    /// First BeiDou SPP carrier, in hertz, for ionosphere scaling.
    fn beidou_spp_carrier_hz(&self) -> f64 {
        crate::constants::F_B1I_HZ
    }

    /// The BeiDou Klobuchar coefficients (`BDSA`/`BDSB`) the source's navigation
    /// product states for reception at `t_gpst_j2000_s` (GPS time, seconds since
    /// J2000). A solve that corrects the ionosphere takes them for BeiDou satellites
    /// where [`SolveInputs::beidou_klobuchar`](crate::spp::SolveInputs::beidou_klobuchar)
    /// is `None`; with `None` here as well it takes the GPS coefficients.
    ///
    /// `None` by default, for a source without a navigation product. A source that
    /// wraps another returns the wrapped source's answer.
    ///
    /// The solves read
    /// [`broadcast_ionosphere_at_gpst_j2000_s`](Self::broadcast_ionosphere_at_gpst_j2000_s),
    /// whose default takes the BeiDou set from here.
    fn beidou_klobuchar_at_gpst_j2000_s(&self, _t_gpst_j2000_s: f64) -> Option<KlobucharCoeffs> {
        None
    }

    /// The ionosphere coefficients the source's navigation product states for reception
    /// at `t_gpst_j2000_s` (GPS time, seconds since J2000). A solve that corrects the
    /// ionosphere without an SBAS grid takes each set where its inputs state none.
    ///
    /// The default states no set but that of
    /// [`beidou_klobuchar_at_gpst_j2000_s`](Self::beidou_klobuchar_at_gpst_j2000_s). A
    /// source that wraps another returns the wrapped source's answer.
    fn broadcast_ionosphere_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> BroadcastIonosphere {
        BroadcastIonosphere {
            beidou: self.beidou_klobuchar_at_gpst_j2000_s(t_gpst_j2000_s),
            ..BroadcastIonosphere::default()
        }
    }

    /// The SBAS ionosphere grid of the source for reception at `t_gpst_j2000_s` (GPS
    /// time, seconds since J2000). A solve that corrects the ionosphere takes it for
    /// every satellite where its inputs state neither a grid nor coefficients of any
    /// system ([`SolveInputs::sbas_iono`](crate::spp::SolveInputs::sbas_iono)), before the
    /// sets of
    /// [`broadcast_ionosphere_at_gpst_j2000_s`](Self::broadcast_ionosphere_at_gpst_j2000_s).
    ///
    /// `None` by default, for a source without a grid. A grid that is too old for the
    /// time is `None` too. A source that wraps another returns the wrapped source's
    /// answer.
    fn sbas_iono_grid_at_gpst_j2000_s(&self, _t_gpst_j2000_s: f64) -> Option<SbasIonoGrid> {
        None
    }

    /// The arithmetic a solve with this source evaluates NeQuick-G with, where the
    /// inputs supply Galileo coefficients ([`super::SolveInputs::galileo_nequick`]).
    ///
    /// [`NequickGArithmetic::Exact`] by default.
    /// [`super::NequickGArithmeticSource`] sets it for any source. A source that
    /// wraps another returns the inner source's.
    fn nequick_g_arithmetic(&self) -> NequickGArithmetic {
        NequickGArithmetic::Exact
    }

    /// Relativistic clock term, seconds, the SPP model adds to the clock of
    /// [`Self::position_clock_at_j2000_s`] for `sat` at `t_j2000_s`, where that clock is a
    /// product clock that leaves it to the user.
    ///
    /// [`ClockRelativity::NotApplicable`] by default: the clock needs no term, because it
    /// carries one already (broadcast, SSR- and SBAS-corrected sources) or the source
    /// defines none. SP3 and precise-interpolant sources return `-2 r·v / c²` as RTKLIB
    /// `peph2pos` forms it, or [`ClockRelativity::Unavailable`] where it cannot be formed: the
    /// SP3 and RINEX CLK clock conventions leave the periodic relativistic term to the
    /// user, and `peph2pos` applies it for positioning. The clock itself stays the
    /// product's, so data access returns it as written.
    fn clock_relativity_s(&self, _sat: GnssSatelliteId, _t_j2000_s: f64) -> ClockRelativity {
        ClockRelativity::NotApplicable
    }

    /// [`Self::clock_relativity_s`] for a state this source has just returned:
    /// `position_m` is the position [`Self::position_clock_at_j2000_s`] (or
    /// [`Self::position_clock_group_delay_at_j2000_s`]) returned, with a clock, for `sat`
    /// at `t_j2000_s`. The answer is the one [`Self::clock_relativity_s`] gives there, bit
    /// for bit.
    ///
    /// The default calls [`Self::clock_relativity_s`]. A precise source overrides it to
    /// take the position it already interpolated and interpolate only the position 1 ms
    /// later, where [`Self::clock_relativity_s`] interpolates the state again.
    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _position_m: [f64; 3],
    ) -> ClockRelativity {
        self.clock_relativity_s(sat, t_j2000_s)
    }

    /// [`Self::clock_relativity_for_state_s`] for an exact transmit-time query.
    /// Existing sources remain compatible through the scalar epoch adapter; sources
    /// with native exact-time arithmetic can override this method.
    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        self.clock_relativity_for_state_s(sat, epoch.j2000_seconds(), position_m)
    }

    /// [`Self::position_clock_at_j2000_s`] and [`Self::single_frequency_group_delay_s`]
    /// from one evaluation: the position, the clock and the group delay of the record
    /// they come from.
    ///
    /// The default calls the two methods; a source that selects a record or forms a
    /// corrected state overrides it to do that once. The solves read through
    /// [`Self::try_position_clock_group_delay_at_j2000_s`], so a source that overrides
    /// this read overrides that one too: a source that never refuses wraps this read
    /// in it, as the broadcast store and the SBAS-corrected sources do.
    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        let (position, clock) = self.position_clock_at_j2000_s(sat, t_j2000_s)?;
        Some((
            position,
            clock,
            self.single_frequency_group_delay_s(sat, t_j2000_s),
        ))
    }

    /// [`Self::position_clock_at_j2000_s`] with the reason a source refused
    /// a state it could otherwise produce.
    ///
    /// `Ok(None)` means the source has no usable ephemeris, exactly as `None`
    /// from [`Self::position_clock_at_j2000_s`]. `Err` means the source
    /// refused the state under a policy, such as
    /// [`crate::Error::Ut1OutsideCoverage`] from an SSR source whose
    /// centre-of-mass to antenna-phase-centre conversion reads UT1 outside
    /// the table under [`crate::astro::time::ValidityMode::Strict`]; a solve
    /// reports that refusal instead of dropping the satellite. A state
    /// produced under a permissive policy carries its departure in
    /// [`Validated::degraded`].
    ///
    /// The default implementation wraps [`Self::position_clock_at_j2000_s`]
    /// and never refuses; sources with such a policy override it.
    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClock>>, crate::Error> {
        Ok(self
            .position_clock_at_j2000_s(sat, t_j2000_s)
            .map(Validated::ok))
    }

    /// [`Self::position_clock_group_delay_at_j2000_s`] with the reason a source refused
    /// a state it could otherwise produce, as [`Self::try_position_clock_at_j2000_s`]
    /// reports it. The SPP transmit-time iteration calls this once per step, and the
    /// solves read every state through it.
    ///
    /// The default calls [`Self::try_position_clock_at_j2000_s`] and
    /// [`Self::single_frequency_group_delay_s`], so a source that states its refusals
    /// through [`Self::try_position_clock_at_j2000_s`] keeps them here too. A source
    /// that never refuses and forms the state and delay in one evaluation overrides it
    /// to wrap [`Self::position_clock_group_delay_at_j2000_s`].
    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let Some(state) = self.try_position_clock_at_j2000_s(sat, t_j2000_s)? else {
            return Ok(None);
        };
        let (position, clock) = state.value;
        Ok(Some(Validated {
            value: (
                position,
                clock,
                self.single_frequency_group_delay_s(sat, t_j2000_s),
            ),
            degraded: state.degraded,
        }))
    }

    /// [`Self::try_position_clock_group_delay_at_j2000_s`] at `t_j2000_s` of the record
    /// the source selects at `selection_j2000_s`.
    ///
    /// RTKLIB `satposs` selects each satellite's broadcast record by the observation epoch
    /// (`seleph(teph, ...)`, `teph` the reception epoch) and evaluates it at the
    /// transmission epoch; the positioning models pass the reception epoch here. A source
    /// that chooses among records by epoch, as a broadcast store does, chooses at
    /// `selection_j2000_s`, and the SSR- and SBAS-corrected sources choose their broadcast
    /// records there. A continuous product, such as SP3 or a precise interpolant, has no
    /// record to choose, and the default reads the state at `t_j2000_s`.
    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    /// The position of [`Self::try_position_clock_group_delay_selected_at_j2000_s`] for
    /// `sat` at `t_j2000_s`, from the record selected at `selection_j2000_s`, with the
    /// clock where the source has one.
    ///
    /// A precise product can state a position for a satellite and no clock: an SP3
    /// record whose clock field is the missing-value marker, or every record of an
    /// orbit-only product. The reads that return a position and a clock together have
    /// no state there, as a positioning model has no use for one. This read returns the
    /// position with `None` for the clock, so a comparison of orbits keeps the epoch.
    /// Where the source has a clock, the position and the clock are those of
    /// [`Self::try_position_clock_group_delay_selected_at_j2000_s`], bit for bit, and
    /// `Ok(None)` and `Err` mean what they mean there.
    ///
    /// The default returns the state of that read, which suits a source whose every
    /// state has a clock, as a broadcast store's has. SP3 and precise-interpolant
    /// sources override it. A source that wraps another returns the inner source's
    /// positions without a clock only where it forwards this read, as
    /// [`crate::positioning::RinexSppSource`],
    /// [`crate::scenario::DeclaredScenarioSource`] and
    /// [`crate::staleness::Sp3Selection`] do.
    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionOptionalClock>>, crate::Error> {
        Ok(self
            .try_position_clock_group_delay_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)?
            .map(|state| Validated {
                value: (state.value.0, Some(state.value.1)),
                degraded: state.degraded,
            }))
    }

    /// Satellite clock offset, seconds, that places the transmission epoch of a
    /// pseudorange received at `t_rx`: RTKLIB `satposs` reads the clock with `ephclk` at
    /// `t_j2000_s = t_rx - P / c`, from the record selected at the reception epoch
    /// `selection_j2000_s`, and the transmission epoch is that epoch less the clock
    /// ([`crate::observables::pseudorange_transmit_epoch_j2000_s`]).
    ///
    /// `Ok(None)` where the source has no clock for `sat` at `t_j2000_s`, and `Err` for a
    /// refusal, as [`Self::try_position_clock_at_j2000_s`] reports them. The default is
    /// the clock [`Self::try_position_clock_group_delay_selected_at_j2000_s`] returns
    /// there: a precise product's clock as written, without the `peph2pos` relativistic
    /// term, which RTKLIB reads only for the state at the transmission epoch. A broadcast
    /// store returns its clock polynomial alone, as `ephclk` does (`eph2clk`, `geph2clk`),
    /// and the SSR- and SBAS-corrected sources return that of the broadcast store they
    /// correct, as `satposs` calls `ephclk` whatever the ephemeris option. RTKLIB reads
    /// the broadcast clock for a precise ephemeris too; a precise source here has no
    /// broadcast store, and its own clock is the one it has. The two differ by
    /// nanoseconds, which move the transmission epoch by as much and the satellite by
    /// micrometres.
    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        Ok(self
            .try_position_clock_group_delay_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)?
            .map(|state| Validated {
                value: state.value.1,
                degraded: state.degraded,
            }))
    }

    /// The SSR corrections this source applies, which a solve asks why the source has no
    /// state for a satellite ([`crate::ssr::SsrCorrectionSource::correction_size_refusal`]).
    /// `None`, the default, for a source that applies no SSR corrections; the SSR-corrected
    /// sources return themselves, and a source that wraps another returns the inner
    /// source's.
    fn ssr_correction_source(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        None
    }

    /// The time scale of the epochs this source is queried at, where the source
    /// declares one: the product time scale of an SP3 product or precise interpolant
    /// ([`crate::sp3::Sp3Header::time_scale`], so a `GLO` product is GLONASS time,
    /// UTC + 3 h), and GPS time for broadcast navigation records and the sources
    /// corrected from them. RINEX single-point assembly converts each observation
    /// epoch to this scale. `None`, the default, declares no scale; a source that
    /// wraps another returns the inner source's.
    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        None
    }

    /// Variance (m²) of the satellite position and clock error of the state
    /// [`Self::try_position_clock_group_delay_selected_at_j2000_s`] returns for `sat` at
    /// `t_j2000_s` from the record selected at `selection_j2000_s`: the `var` RTKLIB
    /// `satposs` returns with each satellite, which `rescode` adds to the pseudorange
    /// variance a single-point solve weights the satellite by.
    ///
    /// A broadcast store returns RTKLIB `var_uraeph` of the selected record's accuracy
    /// (the URA, or the Galileo SISA), the GLONASS `ERREPH_GLO` variance, or the SBAS
    /// URA variance; an SSR-corrected source RTKLIB `var_urassr` of the satellite's SSR
    /// URA; an SBAS-corrected source the variance of the fast correction it applies.
    /// `0.0` by default: the source states no error. SP3 and precise-interpolant
    /// sources return RTKLIB `peph2pos`'s `var` at the state epoch, `pephpos`'s orbit
    /// and clock variances from the record accuracy deviations as `readsp3b` stores
    /// them, with its extrapolation growth. A product without accuracy codes has zero
    /// deviations, and still has the clock growth `pephpos` adds away from a node.
    fn ephemeris_variance_m2(
        &self,
        _sat: GnssSatelliteId,
        _t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> f64 {
        0.0
    }

    /// Variance for exact state and selection epochs. The compatibility adapter
    /// rounds both queries once to the scalar API; native precise sources override
    /// this to select retained record accuracy exactly.
    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> f64 {
        self.ephemeris_variance_m2(
            sat,
            state_epoch.j2000_seconds(),
            selection_epoch.j2000_seconds(),
        )
    }

    /// Whether this source places satellites as RTKLIB `satposs` with `EPHOPT_BRDC`.
    #[doc(hidden)]
    fn supports_rtklib_broadcast_spp(&self) -> bool {
        false
    }

    /// Whether the product supplies native RTKLIB precise states.
    #[doc(hidden)]
    fn supports_rtklib_precise_state(&self) -> bool {
        false
    }

    /// Read an RTKLIB precise state at the GPST transmission epoch.
    #[doc(hidden)]
    fn rtklib_precise_state(
        &self,
        _sat: GnssSatelliteId,
        _epoch: RtklibEpoch,
    ) -> Result<Option<RtklibPreciseState>, super::SppError> {
        Ok(None)
    }

    /// Whether this source places satellites as RTKLIB `satposs` with `EPHOPT_PREC`.
    #[doc(hidden)]
    fn supports_rtklib_precise_spp(&self) -> bool {
        false
    }

    /// Place one broadcast satellite and apply RTKLIB's code-delay selection.
    #[doc(hidden)]
    fn rtklib_placed_satellite(
        &self,
        _sat: GnssSatelliteId,
        _receive_epoch: RtklibEpoch,
        _pseudorange_m: f64,
    ) -> Option<RtklibPlacedSatellite> {
        None
    }

    /// Place one satellite, propagating any refusal from the ephemeris source.
    #[doc(hidden)]
    fn try_rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
    ) -> Result<Option<RtklibPlacedSatellite>, super::SppError> {
        Ok(self.rtklib_placed_satellite(sat, receive_epoch, pseudorange_m))
    }

    /// Place one satellite for `code`, propagating any refusal from the
    /// ephemeris source.
    #[doc(hidden)]
    fn try_rtklib_placed_satellite_for_code(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
        _code: super::PseudorangeCode,
    ) -> Result<Option<RtklibPlacedSatellite>, super::SppError> {
        self.try_rtklib_placed_satellite(sat, receive_epoch, pseudorange_m)
    }
}

/// A view of an ephemeris source that reads it through its fallible methods
/// ([`EphemerisSource::try_position_clock_at_j2000_s`],
/// [`ObservableEphemerisSource::try_observable_state_at_j2000_s`]) and
/// remembers what it saw: the first UT1 refusal, which a solve returns as its
/// error, and the first accepted UT1 departure, which a solve reports on its
/// result. A refused satellite still reads as unavailable inside the solve, so
/// the solve never uses a state that was not produced, and the caller never
/// receives a result that silently lacks it.
pub(crate) struct Ut1Tracked<'a, S: ?Sized> {
    inner: &'a S,
    refusal: Cell<Option<DegradeReason>>,
    departure: Cell<Option<DegradeReason>>,
    /// The ionosphere sets already looked up, by the bits of the epoch.
    ionosphere: RefCell<BTreeMap<u64, BroadcastIonosphere>>,
}

/// [`Ut1Tracked`] over a type-erased [`EphemerisSource`].
pub(crate) type Ut1TrackedSource<'a> = Ut1Tracked<'a, dyn EphemerisSource + 'a>;

impl<'a, S: ?Sized> Ut1Tracked<'a, S> {
    pub(crate) fn new(inner: &'a S) -> Self {
        Self {
            inner,
            refusal: Cell::new(None),
            departure: Cell::new(None),
            ionosphere: RefCell::default(),
        }
    }

    /// The first UT1 refusal seen, if any.
    pub(crate) fn refusal(&self) -> Option<DegradeReason> {
        self.refusal.get()
    }

    /// The first accepted UT1 departure seen, if any.
    pub(crate) fn departure(&self) -> Option<DegradeReason> {
        self.departure.get()
    }

    fn note_departure(&self, degraded: Option<DegradeReason>) {
        if self.departure.get().is_none() {
            self.departure.set(degraded);
        }
    }

    fn note_error(&self, error: &crate::Error) {
        if let crate::Error::Ut1OutsideCoverage(reason) = error {
            if self.refusal.get().is_none() {
                self.refusal.set(Some(*reason));
            }
        }
    }

    fn note_observables_error(&self, error: &ObservablesError) {
        if let ObservablesError::Ephemeris(error) = error {
            self.note_error(error);
        }
    }
}

impl<S: ?Sized> Ut1Tracked<'_, S> {
    fn note<T>(&self, result: &Result<Option<Validated<T>>, crate::Error>) {
        match result {
            Ok(Some(state)) => self.note_departure(state.degraded),
            Ok(None) => {}
            Err(error) => self.note_error(error),
        }
    }
}

impl<S: EphemerisSource + ?Sized> EphemerisSource for Ut1Tracked<'_, S> {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        EphemerisSource::extrapolates_at_j2000_s(self.inner, sat, t_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.inner
            .beidou_spp_group_delay_s(sat, selection_epoch, code, nominal_delay_s)
    }

    fn beidou_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&ExactEpochQuery>,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.inner.beidou_spp_group_delay_for_state_s(
            sat,
            state_j2000_s,
            state_epoch,
            selection_epoch,
            code,
            nominal_delay_s,
        )
    }

    fn try_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&ExactEpochQuery>,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Result<Option<f64>, crate::Error> {
        let result = self.inner.try_spp_group_delay_for_state_s(
            sat,
            state_j2000_s,
            state_epoch,
            selection_epoch,
            code,
            nominal_delay_s,
        );
        if let Err(error) = &result {
            self.note_error(error);
        }
        result
    }

    fn try_transmit_epoch_clock_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        let result = self.inner.try_transmit_epoch_clock_for_code_at_epoch_query(
            sat,
            epoch,
            selection_epoch,
            code,
        );
        self.note(&result);
        result
    }

    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let result = self
            .inner
            .try_position_clock_code_delay_selected_at_epoch_query(
                sat,
                epoch,
                selection_epoch,
                code,
            );
        self.note(&result);
        result
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let result = self
            .inner
            .try_position_clock_code_delay_at_j2000_s(sat, t_j2000_s, code);
        self.note(&result);
        result
    }

    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
    ) -> f64 {
        self.inner.ephemeris_variance_for_code_at_epoch_query(
            sat,
            state_epoch,
            selection_epoch,
            code,
        )
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        self.inner.beidou_spp_carrier_hz()
    }

    fn beidou_klobuchar_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> Option<KlobucharCoeffs> {
        self.inner.beidou_klobuchar_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn broadcast_ionosphere_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> BroadcastIonosphere {
        *self
            .ionosphere
            .borrow_mut()
            .entry(t_gpst_j2000_s.to_bits())
            .or_insert_with(|| {
                self.inner
                    .broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s)
            })
    }

    fn sbas_iono_grid_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> Option<SbasIonoGrid> {
        self.inner.sbas_iono_grid_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn nequick_g_arithmetic(&self) -> NequickGArithmetic {
        self.inner.nequick_g_arithmetic()
    }

    fn supports_rtklib_precise_state(&self) -> bool {
        self.inner.supports_rtklib_precise_state()
    }

    fn rtklib_precise_state(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::RtklibEpoch,
    ) -> Result<Option<crate::spp::RtklibPreciseState>, crate::spp::SppError> {
        self.inner.rtklib_precise_state(sat, epoch)
    }

    fn supports_rtklib_precise_spp(&self) -> bool {
        self.inner.supports_rtklib_precise_spp()
    }

    fn try_rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: crate::astro::time::RtklibEpoch,
        pseudorange_m: f64,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.inner
            .try_rtklib_placed_satellite(sat, receive_epoch, pseudorange_m)
    }

    fn try_rtklib_placed_satellite_for_code(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: crate::astro::time::RtklibEpoch,
        pseudorange_m: f64,
        code: super::PseudorangeCode,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.inner
            .try_rtklib_placed_satellite_for_code(sat, receive_epoch, pseudorange_m, code)
    }

    fn ssr_correction_source(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        self.inner.ssr_correction_source()
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        self.inner.query_time_scale()
    }

    fn supports_rtklib_broadcast_spp(&self) -> bool {
        self.inner.supports_rtklib_broadcast_spp()
    }

    fn rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
    ) -> Option<RtklibPlacedSatellite> {
        self.inner
            .rtklib_placed_satellite(sat, receive_epoch, pseudorange_m)
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let result = self.inner.try_position_clock_at_j2000_s(sat, t_j2000_s);
        self.note(&result);
        result.ok().flatten().map(|state| state.value)
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClock>>, crate::Error> {
        let result = self.inner.try_position_clock_at_j2000_s(sat, t_j2000_s);
        self.note(&result);
        result
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let result = self
            .inner
            .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch);
        self.note(&result);
        result
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        self.inner.single_frequency_group_delay_s(sat, t_j2000_s)
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        self.inner.clock_relativity_s(sat, t_j2000_s)
    }

    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        self.inner
            .clock_relativity_for_state_s(sat, t_j2000_s, position_m)
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        self.inner
            .clock_relativity_for_state_at_epoch_query(sat, epoch, position_m)
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<PositionClockGroupDelay> {
        self.try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
            .map(|state| state.value)
    }

    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let result = self
            .inner
            .try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s);
        self.note(&result);
        result
    }

    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let result = self
            .inner
            .try_position_clock_group_delay_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s);
        self.note(&result);
        result
    }

    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionOptionalClock>>, crate::Error> {
        let result = self.inner.try_position_optional_clock_selected_at_j2000_s(
            sat,
            t_j2000_s,
            selection_j2000_s,
        );
        self.note(&result);
        result
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let result = self
            .inner
            .try_position_clock_group_delay_selected_at_exact_epoch(sat, epoch, selection_j2000_s);
        self.note(&result);
        result
    }

    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        let result = self
            .inner
            .try_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s);
        self.note(&result);
        result
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        self.inner
            .ephemeris_variance_m2(sat, t_j2000_s, selection_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> f64 {
        self.inner
            .ephemeris_variance_at_epoch_query(sat, state_epoch, selection_epoch)
    }
    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        let result =
            self.inner
                .try_transmit_epoch_clock_at_exact_epoch(sat, epoch, selection_j2000_s);
        self.note(&result);
        result
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        let result =
            self.inner
                .try_transmit_epoch_clock_at_epoch_query(sat, epoch, selection_epoch);
        self.note(&result);
        result
    }
}

impl<S: ObservableEphemerisSource + ?Sized> ObservableEphemerisSource for Ut1Tracked<'_, S> {
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        self.inner.observable_time_scale()
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        ObservableEphemerisSource::extrapolates_at_j2000_s(self.inner, sat, t_j2000_s)
    }

    fn allows_extrapolation(&self) -> bool {
        ObservableEphemerisSource::allows_extrapolation(self.inner)
    }

    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        self.try_observable_state_at_j2000_s(sat, t_j2000_s)
            .map(|state| state.value)
    }

    fn try_observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Validated<ObservableState>, ObservablesError> {
        let result = self.inner.try_observable_state_at_j2000_s(sat, t_j2000_s);
        match &result {
            Ok(state) => self.note_departure(state.degraded),
            Err(error) => self.note_observables_error(error),
        }
        result
    }

    fn ssr_corrections(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        self.inner.ssr_corrections()
    }

    fn clock_includes_relativity(&self) -> bool {
        self.inner.clock_includes_relativity()
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        ObservableEphemerisSource::single_frequency_group_delay_s(self.inner, sat, t_j2000_s)
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        ObservableEphemerisSource::clock_relativity_s(self.inner, sat, t_j2000_s)
    }

    fn observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<(ObservableState, Option<f64>), ObservablesError> {
        self.try_observable_state_group_delay_at_j2000_s(sat, t_j2000_s)
            .map(|state| state.value)
    }

    fn try_observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Validated<(ObservableState, Option<f64>)>, ObservablesError> {
        let result = self
            .inner
            .try_observable_state_group_delay_at_j2000_s(sat, t_j2000_s);
        match &result {
            Ok(state) => self.note_departure(state.degraded),
            Err(error) => self.note_observables_error(error),
        }
        result
    }

    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        let result = self.inner.velocity_at_j2000_s(sat, t_j2000_s);
        if let Some(Err(error)) = &result {
            self.note_observables_error(error);
        }
        result
    }

    fn try_observable_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Validated<Option<f64>>, ObservablesError> {
        let result =
            self.inner
                .try_observable_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s);
        match &result {
            Ok(clock) => self.note_departure(clock.degraded),
            Err(error) => self.note_observables_error(error),
        }
        result
    }

    fn try_observable_state_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Validated<(ObservableState, Option<f64>)>, ObservablesError> {
        let result = self
            .inner
            .try_observable_state_group_delay_selected_at_j2000_s(
                sat,
                t_j2000_s,
                selection_j2000_s,
            );
        match &result {
            Ok(state) => self.note_departure(state.degraded),
            Err(error) => self.note_observables_error(error),
        }
        result
    }

    fn velocity_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        let result = self
            .inner
            .velocity_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s);
        if let Some(Err(error)) = &result {
            self.note_observables_error(error);
        }
        result
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_j2000_s: f64,
    ) -> Result<[f64; 3], ObservablesError> {
        let result = self
            .inner
            .velocity_selected_at_epoch_query(sat, epoch, selection_j2000_s)
            .and_then(crate::observables::validated_velocity);
        if let Err(error) = &result {
            self.note_observables_error(error);
        }
        result
    }

    fn velocity_selected_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_j2000_s: f64,
        code: super::PseudorangeCode,
    ) -> Result<[f64; 3], ObservablesError> {
        let result = self
            .inner
            .velocity_selected_for_code_at_epoch_query(sat, epoch, selection_j2000_s, code)
            .and_then(crate::observables::validated_velocity);
        if let Err(error) = &result {
            self.note_observables_error(error);
        }
        result
    }
}

impl<S: crate::positioning::RinexSppAssemblySource + ?Sized>
    crate::positioning::RinexSppAssemblySource for Ut1Tracked<'_, S>
{
    fn rinex_spp_broadcast_corrections(&self) -> crate::positioning::RinexSppBroadcastCorrections {
        self.inner.rinex_spp_broadcast_corrections()
    }

    fn rinex_spp_ionosphere_at(
        &self,
        t_j2000_s: f64,
        corrections: &mut crate::positioning::RinexSppBroadcastCorrections,
    ) {
        self.inner.rinex_spp_ionosphere_at(t_j2000_s, corrections);
    }

    fn rinex_spp_sbas_iono_grid_at(&self, t_j2000_s: f64) -> Option<SbasIonoGrid> {
        self.inner.rinex_spp_sbas_iono_grid_at(t_j2000_s)
    }

    fn rinex_spp_receive_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        self.inner.rinex_spp_receive_time_scale()
    }
}

impl EphemerisSource for Sp3 {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        self.is_extrapolated_at_j2000_seconds(sat, t_j2000_s)
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(self.header.time_scale)
    }

    fn supports_rtklib_precise_state(&self) -> bool {
        self.supports_spp_rtklib_state()
    }

    fn rtklib_precise_state(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Result<Option<RtklibPreciseState>, super::SppError> {
        Ok(self.spp_rtklib_state(sat, epoch))
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let state = self.state_at_j2000_seconds(sat, t_j2000_s).ok()?;
        let clk = state.clock_s?;
        Some((state.position.as_array(), clk))
    }

    /// The interpolated position with the product clock where the records have one.
    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionOptionalClock>>, crate::Error> {
        Ok(self
            .state_at_j2000_seconds(sat, t_j2000_s)
            .ok()
            .map(|state| Validated::ok((state.position.as_array(), state.clock_s))))
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> f64 {
        self.accuracy_variance_at_j2000_seconds(sat, state_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        _selection_epoch: &ExactEpochQuery,
    ) -> f64 {
        self.accuracy_variance_at_epoch_query(sat, state_epoch)
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let query = epoch.query();
        self.try_position_clock_group_delay_selected_at_epoch_query(sat, &query, &query)
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        let query = epoch.query();
        self.try_transmit_epoch_clock_at_epoch_query(sat, &query, &query)
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        _selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let state = self.state_at_epoch_query(sat, epoch)?;
        let Some(clock_s) = state.clock_s else {
            return Ok(None);
        };
        Ok(Some(Validated::ok((
            state.position.as_array(),
            clock_s,
            None,
        ))))
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        Ok(self
            .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch)?
            .map(|state| Validated {
                value: state.value.1,
                degraded: state.degraded,
            }))
    }

    /// The `peph2pos` relativistic term for the product clock this source returns.
    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        crate::sp3::peph2pos_clock_relativity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
            self.position_after_ephpos_step(sat, t_j2000_s)
        })
    }

    /// The `peph2pos` relativistic term for a state this source returned, from its
    /// position and the position 1 ms later.
    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        crate::sp3::peph2pos_state_clock_relativity(position_m, || {
            self.position_after_ephpos_step(sat, t_j2000_s)
        })
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        crate::sp3::peph2pos_state_clock_relativity(position_m, || {
            self.position_after_ephpos_step_at_epoch_query(sat, epoch)
        })
    }
}

impl EphemerisSource for PreciseEphemerisInterpolant {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        self.is_extrapolated_at_j2000_seconds(sat, t_j2000_s)
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(self.time_scale())
    }

    fn supports_rtklib_precise_state(&self) -> bool {
        self.supports_spp_rtklib_state()
    }

    fn rtklib_precise_state(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Result<Option<RtklibPreciseState>, super::SppError> {
        Ok(self.spp_rtklib_state(sat, epoch))
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let state = self.state_at_j2000_seconds(sat, t_j2000_s).ok()?;
        let clk = state.clock_s?;
        Some((state.position.as_array(), clk))
    }

    /// The interpolated position with the product clock where the records have one.
    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionOptionalClock>>, crate::Error> {
        Ok(self
            .state_at_j2000_seconds(sat, t_j2000_s)
            .ok()
            .map(|state| Validated::ok((state.position.as_array(), state.clock_s))))
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> f64 {
        self.accuracy_variance_at_j2000_seconds(sat, state_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        _selection_epoch: &ExactEpochQuery,
    ) -> f64 {
        self.accuracy_variance_at_epoch_query(sat, state_epoch)
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let query = epoch.query();
        self.try_position_clock_group_delay_selected_at_epoch_query(sat, &query, &query)
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        let query = epoch.query();
        self.try_transmit_epoch_clock_at_epoch_query(sat, &query, &query)
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        _selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let state = self.state_at_epoch_query(sat, epoch)?;
        let Some(clock_s) = state.clock_s else {
            return Ok(None);
        };
        Ok(Some(Validated::ok((
            state.position.as_array(),
            clock_s,
            None,
        ))))
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        Ok(self
            .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch)?
            .map(|state| Validated {
                value: state.value.1,
                degraded: state.degraded,
            }))
    }

    /// The `peph2pos` relativistic term for the product clock this source returns.
    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        crate::sp3::peph2pos_clock_relativity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
            self.position_after_ephpos_step(sat, t_j2000_s)
        })
    }

    /// The `peph2pos` relativistic term for a state this source returned, from its
    /// position and the position 1 ms later.
    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        crate::sp3::peph2pos_state_clock_relativity(position_m, || {
            self.position_after_ephpos_step(sat, t_j2000_s)
        })
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        crate::sp3::peph2pos_state_clock_relativity(position_m, || {
            self.position_after_ephpos_step_at_epoch_query(sat, epoch)
        })
    }
}

impl EphemerisSource for MmapPreciseEphemerisInterpolant<'_> {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        self.is_extrapolated_at_j2000_seconds(sat, t_j2000_s)
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(self.time_scale())
    }

    fn supports_rtklib_precise_state(&self) -> bool {
        self.supports_spp_rtklib_state()
    }

    fn rtklib_precise_state(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Result<Option<RtklibPreciseState>, super::SppError> {
        Ok(self.spp_rtklib_state(sat, epoch))
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let state = self.state_at_j2000_seconds(sat, t_j2000_s).ok()?;
        let clk = state.clock_s?;
        Some((state.position.as_array(), clk))
    }

    /// The interpolated position with the product clock where the records have one.
    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionOptionalClock>>, crate::Error> {
        Ok(self
            .state_at_j2000_seconds(sat, t_j2000_s)
            .ok()
            .map(|state| Validated::ok((state.position.as_array(), state.clock_s))))
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> f64 {
        self.accuracy_variance_at_j2000_seconds(sat, state_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        _selection_epoch: &ExactEpochQuery,
    ) -> f64 {
        self.accuracy_variance_at_epoch_query(sat, state_epoch)
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let query = epoch.query();
        self.try_position_clock_group_delay_selected_at_epoch_query(sat, &query, &query)
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        let query = epoch.query();
        self.try_transmit_epoch_clock_at_epoch_query(sat, &query, &query)
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        _selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        let state = self.state_at_epoch_query(sat, epoch)?;
        let Some(clock_s) = state.clock_s else {
            return Ok(None);
        };
        Ok(Some(Validated::ok((
            state.position.as_array(),
            clock_s,
            None,
        ))))
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        Ok(self
            .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch)?
            .map(|state| Validated {
                value: state.value.1,
                degraded: state.degraded,
            }))
    }

    /// The `peph2pos` relativistic term for the product clock this source returns.
    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        crate::sp3::peph2pos_clock_relativity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
            self.position_after_ephpos_step(sat, t_j2000_s)
        })
    }

    /// The `peph2pos` relativistic term for a state this source returned, from its
    /// position and the position 1 ms later.
    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        crate::sp3::peph2pos_state_clock_relativity(position_m, || {
            self.position_after_ephpos_step(sat, t_j2000_s)
        })
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        crate::sp3::peph2pos_state_clock_relativity(position_m, || {
            self.position_after_ephpos_step_at_epoch_query(sat, epoch)
        })
    }
}

/// Entries remembered per satellite by [`TransmitStateMemo`], each keyed by a query epoch
/// and the epoch the record is selected at. The RTKLIB placement asks for three per
/// satellite whatever the receiver state: the clock at `t_rx - P / c` and the state at the
/// transmission epoch, both from the record selected at `t_rx`, and the relativistic term
/// of that state. The geometric light-time recipes ask for the seed
/// epoch, the epoch at the current receiver state, and one for each of the three
/// position probes of a finite-difference Jacobian, so the state at the current epoch is
/// still held when the receiver-clock probe asks for it again; one more is spare.
const MEMO_EPOCHS_PER_SATELLITE: usize = 6;

/// Memo of the transmit-epoch states one SPP solve asks its source for.
///
/// A solve evaluates each satellite's model at many receiver states: in selection, at
/// every residual and finite-difference probe of the trust-region solve, and for the
/// final residuals and geometry. The RTKLIB placement reads the clock at `t_rx - P / c`
/// and the state at the transmission epoch it gives, both fixed by the pseudorange and
/// selected at `t_rx`, so every evaluation after the first asks the same epochs. The memo
/// answers a repeated scalar query using the exact scalar argument bits, or an epoch-query
/// read using the exact mathematical values of both query epochs. Exact keys never round
/// either epoch to an `f64`. The cached answer is the one the source gave before; every
/// other query goes to the source.
pub(crate) struct TransmitStateMemo<'a> {
    source: &'a dyn EphemerisSource,
    satellites: RefCell<Vec<SatelliteMemo>>,
}

/// State of one satellite at one epoch, as the source returned it, with the UT1
/// departure it was produced under. A refusal is not held: it is asked for again, so
/// it reaches the caller as the error every time.
type MemoState = Option<Validated<PositionClockGroupDelay>>;

#[derive(Clone, PartialEq, Eq)]
enum MemoKey {
    Scalar(u64, u64),
    Exact(ExactEpochQuery, ExactEpochQuery),
}

#[derive(Clone)]
struct MemoEntry {
    key: MemoKey,
    state: Option<MemoState>,
    code_state: Option<(super::PseudorangeCode, MemoState)>,
    transmit_epoch_clock: Option<Option<Validated<f64>>>,
    code_transmit_epoch_clock: Option<(super::PseudorangeCode, Option<Validated<f64>>)>,
    variance_m2: Option<f64>,
    code_variance_m2: Option<(super::PseudorangeCode, f64)>,
    relativity: Option<([u64; 3], ClockRelativity)>,
}

struct SatelliteMemo {
    sat: GnssSatelliteId,
    entries: [Option<MemoEntry>; MEMO_EPOCHS_PER_SATELLITE],
    most_recent_first: [usize; MEMO_EPOCHS_PER_SATELLITE],
    len: usize,
}

impl<'a> TransmitStateMemo<'a> {
    /// A memo over `source`, sized for `satellites` satellites.
    pub(crate) fn new(source: &'a dyn EphemerisSource, satellites: usize) -> Self {
        Self {
            source,
            satellites: RefCell::new(Vec::with_capacity(satellites)),
        }
    }

    /// Run `f` on the entry for `sat` at `t_j2000_s` with the record selected at
    /// `selection_j2000_s`, made empty if absent (replacing the least recently used), and
    /// mark it most recently used.
    fn with_entry<R>(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
        f: impl FnOnce(&mut MemoEntry) -> R,
    ) -> R {
        self.with_entry_key(
            sat,
            MemoKey::Scalar(t_j2000_s.to_bits(), selection_j2000_s.to_bits()),
            f,
        )
    }

    fn with_exact_entry<R>(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        f: impl FnOnce(&mut MemoEntry) -> R,
    ) -> R {
        self.with_entry_key_matching(
            sat,
            true,
            |key| match key {
                MemoKey::Exact(cached_state, cached_selection) => {
                    cached_state.shares_representation(state_epoch)
                        && cached_selection.shares_representation(selection_epoch)
                }
                MemoKey::Scalar(_, _) => false,
            },
            |key| match key {
                MemoKey::Exact(cached_state, cached_selection) => {
                    cached_state == state_epoch && cached_selection == selection_epoch
                }
                MemoKey::Scalar(_, _) => false,
            },
            || MemoKey::Exact(state_epoch.clone(), selection_epoch.clone()),
            f,
        )
    }

    fn with_entry_key<R>(
        &self,
        sat: GnssSatelliteId,
        key: MemoKey,
        f: impl FnOnce(&mut MemoEntry) -> R,
    ) -> R {
        self.with_entry_key_matching(
            sat,
            false,
            |_| false,
            |candidate| candidate == &key,
            || key.clone(),
            f,
        )
    }

    fn with_entry_key_matching<R>(
        &self,
        sat: GnssSatelliteId,
        try_fast_match: bool,
        mut fast_matches: impl FnMut(&MemoKey) -> bool,
        mut matches: impl FnMut(&MemoKey) -> bool,
        make_key: impl FnOnce() -> MemoKey,
        f: impl FnOnce(&mut MemoEntry) -> R,
    ) -> R {
        let mut satellites = self.satellites.borrow_mut();
        let index = match satellites.iter().position(|memo| memo.sat == sat) {
            Some(index) => index,
            None => {
                satellites.push(SatelliteMemo {
                    sat,
                    entries: std::array::from_fn(|_| None),
                    most_recent_first: std::array::from_fn(|index| index),
                    len: 0,
                });
                satellites.len() - 1
            }
        };
        let memo = &mut satellites[index];
        let mut found = None;
        if try_fast_match {
            for (position, &slot) in memo.most_recent_first[..memo.len].iter().enumerate() {
                if memo.entries[slot]
                    .as_ref()
                    .is_some_and(|entry| fast_matches(&entry.key))
                {
                    found = Some((slot, position));
                    break;
                }
            }
        }
        if found.is_none() {
            for (position, &slot) in memo.most_recent_first[..memo.len].iter().enumerate() {
                if memo.entries[slot]
                    .as_ref()
                    .is_some_and(|entry| matches(&entry.key))
                {
                    found = Some((slot, position));
                    break;
                }
            }
        }
        let (slot, position) = match found {
            Some(found) => found,
            None => {
                let position = memo.len.min(MEMO_EPOCHS_PER_SATELLITE - 1);
                let slot = memo.most_recent_first[position];
                memo.entries[slot] = Some(MemoEntry {
                    key: make_key(),
                    state: None,
                    code_state: None,
                    transmit_epoch_clock: None,
                    code_transmit_epoch_clock: None,
                    variance_m2: None,
                    code_variance_m2: None,
                    relativity: None,
                });
                memo.len = (memo.len + 1).min(MEMO_EPOCHS_PER_SATELLITE);
                (slot, position)
            }
        };
        memo.most_recent_first[..=position].rotate_right(1);
        let entry = memo.entries[slot]
            .as_mut()
            .expect("the selected entry is populated");
        f(entry)
    }
}

impl EphemerisSource for TransmitStateMemo<'_> {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        EphemerisSource::extrapolates_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.source
            .beidou_spp_group_delay_s(sat, selection_epoch, code, nominal_delay_s)
    }

    fn beidou_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&ExactEpochQuery>,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.source.beidou_spp_group_delay_for_state_s(
            sat,
            state_j2000_s,
            state_epoch,
            selection_epoch,
            code,
            nominal_delay_s,
        )
    }

    fn try_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&ExactEpochQuery>,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Result<Option<f64>, crate::Error> {
        self.source.try_spp_group_delay_for_state_s(
            sat,
            state_j2000_s,
            state_epoch,
            selection_epoch,
            code,
            nominal_delay_s,
        )
    }

    fn try_transmit_epoch_clock_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        if let Some(clock) = self.with_exact_entry(sat, epoch, selection_epoch, |entry| {
            entry
                .code_transmit_epoch_clock
                .filter(|(cached, _)| *cached == code)
                .map(|(_, clock)| clock)
        }) {
            return Ok(clock);
        }
        let result = self
            .source
            .try_transmit_epoch_clock_for_code_at_epoch_query(sat, epoch, selection_epoch, code);
        if let Ok(clock) = &result {
            let clock = *clock;
            self.with_exact_entry(sat, epoch, selection_epoch, |entry| {
                entry.code_transmit_epoch_clock = Some((code, clock))
            });
        }
        result
    }

    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        if let Some(state) = self.with_exact_entry(sat, epoch, selection_epoch, |entry| {
            entry
                .code_state
                .filter(|(cached, _)| *cached == code)
                .map(|(_, state)| state)
        }) {
            return Ok(state);
        }
        let result = self
            .source
            .try_position_clock_code_delay_selected_at_epoch_query(
                sat,
                epoch,
                selection_epoch,
                code,
            );
        if let Ok(state) = &result {
            let state = *state;
            self.with_exact_entry(sat, epoch, selection_epoch, |entry| {
                entry.code_state = Some((code, state))
            });
        }
        result
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        if let Some(state) = self.with_entry(sat, t_j2000_s, t_j2000_s, |entry| {
            entry
                .code_state
                .filter(|(cached, _)| *cached == code)
                .map(|(_, state)| state)
        }) {
            return Ok(state);
        }
        let result = self
            .source
            .try_position_clock_code_delay_at_j2000_s(sat, t_j2000_s, code);
        if let Ok(state) = &result {
            let state = *state;
            self.with_entry(sat, t_j2000_s, t_j2000_s, |entry| {
                entry.code_state = Some((code, state))
            });
        }
        result
    }

    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
    ) -> f64 {
        self.with_exact_entry(sat, state_epoch, selection_epoch, |entry| {
            if let Some((cached, variance_m2)) = entry.code_variance_m2 {
                if cached == code {
                    return variance_m2;
                }
            }
            let variance_m2 = self.source.ephemeris_variance_for_code_at_epoch_query(
                sat,
                state_epoch,
                selection_epoch,
                code,
            );
            entry.code_variance_m2 = Some((code, variance_m2));
            variance_m2
        })
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        self.source.beidou_spp_carrier_hz()
    }

    fn beidou_klobuchar_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> Option<KlobucharCoeffs> {
        self.source.beidou_klobuchar_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn broadcast_ionosphere_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> BroadcastIonosphere {
        self.source
            .broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn sbas_iono_grid_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> Option<SbasIonoGrid> {
        self.source.sbas_iono_grid_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn nequick_g_arithmetic(&self) -> NequickGArithmetic {
        self.source.nequick_g_arithmetic()
    }

    fn supports_rtklib_precise_state(&self) -> bool {
        self.source.supports_rtklib_precise_state()
    }

    fn rtklib_precise_state(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::RtklibEpoch,
    ) -> Result<Option<crate::spp::RtklibPreciseState>, crate::spp::SppError> {
        self.source.rtklib_precise_state(sat, epoch)
    }

    fn supports_rtklib_precise_spp(&self) -> bool {
        self.source.supports_rtklib_precise_spp()
    }

    fn try_rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: crate::astro::time::RtklibEpoch,
        pseudorange_m: f64,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.source
            .try_rtklib_placed_satellite(sat, receive_epoch, pseudorange_m)
    }

    fn try_rtklib_placed_satellite_for_code(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: crate::astro::time::RtklibEpoch,
        pseudorange_m: f64,
        code: super::PseudorangeCode,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.source
            .try_rtklib_placed_satellite_for_code(sat, receive_epoch, pseudorange_m, code)
    }

    fn ssr_correction_source(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        self.source.ssr_correction_source()
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        self.source.query_time_scale()
    }

    fn supports_rtklib_broadcast_spp(&self) -> bool {
        self.source.supports_rtklib_broadcast_spp()
    }

    fn rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
    ) -> Option<RtklibPlacedSatellite> {
        self.source
            .rtklib_placed_satellite(sat, receive_epoch, pseudorange_m)
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.source.position_clock_at_j2000_s(sat, t_j2000_s)
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClock>>, crate::Error> {
        self.source.try_position_clock_at_j2000_s(sat, t_j2000_s)
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        self.source.single_frequency_group_delay_s(sat, t_j2000_s)
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        self.source.clock_relativity_s(sat, t_j2000_s)
    }

    /// The source's term for its state at `t_j2000_s`; `position_m` is that state's
    /// position, so the epoch keys the term.
    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        let position_bits = position_m.map(f64::to_bits);
        self.with_entry(sat, t_j2000_s, t_j2000_s, |entry| {
            if let Some((cached_position_bits, relativity)) = entry.relativity {
                if cached_position_bits == position_bits {
                    return relativity;
                }
            }
            let relativity = self
                .source
                .clock_relativity_for_state_s(sat, t_j2000_s, position_m);
            entry.relativity = Some((position_bits, relativity));
            relativity
        })
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        let position_bits = position_m.map(f64::to_bits);
        self.with_exact_entry(sat, epoch, epoch, |entry| {
            if let Some((cached_position_bits, relativity)) = entry.relativity {
                if cached_position_bits == position_bits {
                    return relativity;
                }
            }
            let relativity = self
                .source
                .clock_relativity_for_state_at_epoch_query(sat, epoch, position_m);
            entry.relativity = Some((position_bits, relativity));
            relativity
        })
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
            .map(|state| state.value)
    }

    /// The source's fallible read, remembered when it gives a state or none; a
    /// refusal is asked for again, so every caller receives it.
    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.remembered_state(sat, t_j2000_s, t_j2000_s, || {
            self.source
                .try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
        })
    }

    /// The source's selected read, remembered as [`Self::try_position_clock_group_delay_at_j2000_s`]
    /// remembers its read, keyed by both epochs.
    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.remembered_state(sat, t_j2000_s, selection_j2000_s, || {
            self.source
                .try_position_clock_group_delay_selected_at_j2000_s(
                    sat,
                    t_j2000_s,
                    selection_j2000_s,
                )
        })
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.source
            .try_position_clock_group_delay_selected_at_exact_epoch(sat, epoch, selection_j2000_s)
    }

    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionOptionalClock>>, crate::Error> {
        self.source.try_position_optional_clock_selected_at_j2000_s(
            sat,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.remembered_exact_state(sat, epoch, selection_epoch, || {
            self.source
                .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch)
        })
    }

    /// The source's clock, remembered when it gives one or none; a refusal is asked for
    /// again, so every caller receives it.
    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        if let Some(clock) = self.with_entry(sat, t_j2000_s, selection_j2000_s, |entry| {
            entry.transmit_epoch_clock
        }) {
            return Ok(clock);
        }
        let result = self
            .source
            .try_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s);
        if let Ok(clock) = &result {
            let clock = *clock;
            self.with_entry(sat, t_j2000_s, selection_j2000_s, |entry| {
                entry.transmit_epoch_clock = Some(clock)
            });
        }
        result
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        self.source
            .ephemeris_variance_m2(sat, t_j2000_s, selection_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> f64 {
        self.with_exact_entry(sat, state_epoch, selection_epoch, |entry| {
            *entry.variance_m2.get_or_insert_with(|| {
                self.source
                    .ephemeris_variance_at_epoch_query(sat, state_epoch, selection_epoch)
            })
        })
    }
    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        self.source
            .try_transmit_epoch_clock_at_exact_epoch(sat, epoch, selection_j2000_s)
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        if let Some(clock) = self.with_exact_entry(sat, epoch, selection_epoch, |entry| {
            entry.transmit_epoch_clock
        }) {
            return Ok(clock);
        }
        let result =
            self.source
                .try_transmit_epoch_clock_at_epoch_query(sat, epoch, selection_epoch);
        if let Ok(clock) = &result {
            let clock = *clock;
            self.with_exact_entry(sat, epoch, selection_epoch, |entry| {
                entry.transmit_epoch_clock = Some(clock)
            });
        }
        result
    }
}

impl TransmitStateMemo<'_> {
    /// The state remembered for `sat` at `t_j2000_s` with the record selected at
    /// `selection_j2000_s`, or `read`'s answer, remembered when it gives a state or none.
    fn remembered_state(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
        read: impl FnOnce() -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error>,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        if let Some(state) = self.with_entry(sat, t_j2000_s, selection_j2000_s, |entry| entry.state)
        {
            return Ok(state);
        }
        let result = read();
        if let Ok(state) = &result {
            let state = *state;
            self.with_entry(sat, t_j2000_s, selection_j2000_s, |entry| {
                entry.state = Some(state)
            });
        }
        result
    }

    fn remembered_exact_state(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        read: impl FnOnce() -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error>,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        if let Some(state) =
            self.with_exact_entry(sat, state_epoch, selection_epoch, |entry| entry.state)
        {
            return Ok(state);
        }
        let result = read();
        if let Ok(state) = &result {
            let state = *state;
            self.with_exact_entry(sat, state_epoch, selection_epoch, |entry| {
                entry.state = Some(state)
            });
        }
        result
    }
}

#[cfg(test)]
mod memo_tests {
    use super::*;

    struct CountingSource {
        state_queries: Cell<usize>,
        variance_queries: Cell<usize>,
    }

    impl EphemerisSource for CountingSource {
        fn position_clock_at_j2000_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            None
        }

        fn try_position_clock_group_delay_selected_at_epoch_query(
            &self,
            _sat: GnssSatelliteId,
            _state_epoch: &ExactEpochQuery,
            _selection_epoch: &ExactEpochQuery,
        ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
            self.state_queries
                .set(self.state_queries.get().saturating_add(1));
            Ok(Some(Validated {
                value: ([1.0, 2.0, 3.0], 4.0, None),
                degraded: None,
            }))
        }

        fn ephemeris_variance_at_epoch_query(
            &self,
            _sat: GnssSatelliteId,
            _state_epoch: &ExactEpochQuery,
            _selection_epoch: &ExactEpochQuery,
        ) -> f64 {
            self.variance_queries
                .set(self.variance_queries.get().saturating_add(1));
            5.0
        }
    }

    #[test]
    fn exact_query_memo_keys_retain_sub_f64_selection_precision() {
        let source = CountingSource {
            state_queries: Cell::new(0),
            variance_queries: Cell::new(0),
        };
        let memo = TransmitStateMemo::new(&source, 1);
        let satellite =
            GnssSatelliteId::new(crate::id::GnssSystem::Gps, 1).expect("valid GPS satellite");
        let state_epoch = ExactEpoch::new(90, 0).expect("valid exact epoch").query();
        let selection_epoch = state_epoch
            .clone()
            .checked_add_binary_seconds(1.0e-30)
            .expect("finite exact selection offset");

        for _ in 0..2 {
            memo.try_position_clock_group_delay_selected_at_epoch_query(
                satellite,
                &state_epoch,
                &selection_epoch,
            )
            .expect("memoized exact state query");
            assert_eq!(
                memo.ephemeris_variance_at_epoch_query(satellite, &state_epoch, &selection_epoch,),
                5.0
            );
        }
        assert_eq!(source.state_queries.get(), 1);
        assert_eq!(source.variance_queries.get(), 1);

        let distinct_selection = state_epoch
            .clone()
            .checked_add_binary_seconds(2.0e-30)
            .expect("finite distinct selection offset");
        memo.try_position_clock_group_delay_selected_at_epoch_query(
            satellite,
            &state_epoch,
            &distinct_selection,
        )
        .expect("distinct exact selection query");
        assert_eq!(source.state_queries.get(), 2);
    }

    #[test]
    fn exact_query_memo_representation_match_scans_past_newer_entries() {
        let source = CountingSource {
            state_queries: Cell::new(0),
            variance_queries: Cell::new(0),
        };
        let memo = TransmitStateMemo::new(&source, 1);
        let satellite =
            GnssSatelliteId::new(crate::id::GnssSystem::Gps, 1).expect("valid GPS satellite");
        let first_state = ExactEpoch::new(90, 0).expect("valid exact epoch").query();
        let first_selection = first_state
            .clone()
            .checked_add_binary_seconds(0.25)
            .expect("finite exact selection offset");
        let second_state = first_state
            .clone()
            .checked_add_binary_seconds(0.5)
            .expect("finite distinct state offset");
        let second_selection = first_selection
            .clone()
            .checked_add_binary_seconds(0.5)
            .expect("finite distinct selection offset");

        memo.try_position_clock_group_delay_selected_at_epoch_query(
            satellite,
            &first_state,
            &first_selection,
        )
        .expect("first exact state query");
        memo.try_position_clock_group_delay_selected_at_epoch_query(
            satellite,
            &second_state,
            &second_selection,
        )
        .expect("second exact state query");
        memo.try_position_clock_group_delay_selected_at_epoch_query(
            satellite,
            &first_state.clone(),
            &first_selection.clone(),
        )
        .expect("older shared-representation query hits memo");

        assert_eq!(source.state_queries.get(), 2);
    }

    #[test]
    fn exact_query_memo_hits_equivalent_epoch_offset_representations() {
        let source = CountingSource {
            state_queries: Cell::new(0),
            variance_queries: Cell::new(0),
        };
        let memo = TransmitStateMemo::new(&source, 1);
        let satellite =
            GnssSatelliteId::new(crate::id::GnssSystem::Gps, 1).expect("valid GPS satellite");
        let state_with_offset = ExactEpoch::new(90, 0)
            .expect("valid exact epoch")
            .query()
            .checked_add_binary_seconds(1.0)
            .expect("finite state offset");
        let state_as_epoch = ExactEpoch::new(91, 0).expect("valid exact epoch").query();
        let selection_with_offset = ExactEpoch::new(99, 0)
            .expect("valid exact epoch")
            .query()
            .checked_add_binary_seconds(1.0)
            .expect("finite selection offset");
        let selection_as_epoch = ExactEpoch::new(100, 0).expect("valid exact epoch").query();
        assert_eq!(state_with_offset, state_as_epoch);
        assert_eq!(selection_with_offset, selection_as_epoch);

        memo.try_position_clock_group_delay_selected_at_epoch_query(
            satellite,
            &state_with_offset,
            &selection_with_offset,
        )
        .expect("first exact state query");
        memo.try_position_clock_group_delay_selected_at_epoch_query(
            satellite,
            &state_as_epoch,
            &selection_as_epoch,
        )
        .expect("equivalent exact state query hits memo");
        assert_eq!(source.state_queries.get(), 1);

        assert_eq!(
            memo.ephemeris_variance_at_epoch_query(
                satellite,
                &state_with_offset,
                &selection_with_offset,
            ),
            5.0
        );
        assert_eq!(
            memo.ephemeris_variance_at_epoch_query(
                satellite,
                &state_as_epoch,
                &selection_as_epoch,
            ),
            5.0
        );
        assert_eq!(source.variance_queries.get(), 1);
    }

    #[test]
    fn memo_preserves_six_entry_lru_eviction_after_promotion() {
        let source = CountingSource {
            state_queries: Cell::new(0),
            variance_queries: Cell::new(0),
        };
        let memo = TransmitStateMemo::new(&source, 1);
        let satellite =
            GnssSatelliteId::new(crate::id::GnssSystem::Gps, 1).expect("valid GPS satellite");
        let query_at = |seconds| ExactEpoch::new(seconds, 0).expect("valid epoch").query();
        let read = |query: &ExactEpochQuery| {
            memo.try_position_clock_group_delay_selected_at_epoch_query(satellite, query, query)
                .expect("state query")
                .expect("source state");
        };

        for seconds in 100..100 + MEMO_EPOCHS_PER_SATELLITE as i64 {
            read(&query_at(seconds));
        }
        assert_eq!(source.state_queries.get(), MEMO_EPOCHS_PER_SATELLITE);

        let least_recent = query_at(100);
        read(&least_recent);
        assert_eq!(source.state_queries.get(), MEMO_EPOCHS_PER_SATELLITE);

        read(&query_at(100 + MEMO_EPOCHS_PER_SATELLITE as i64));
        assert_eq!(source.state_queries.get(), MEMO_EPOCHS_PER_SATELLITE + 1);

        read(&query_at(101));
        assert_eq!(
            source.state_queries.get(),
            MEMO_EPOCHS_PER_SATELLITE + 2,
            "the unpromoted least-recent entry was evicted"
        );
        read(&least_recent);
        assert_eq!(
            source.state_queries.get(),
            MEMO_EPOCHS_PER_SATELLITE + 2,
            "the promoted entry remained cached"
        );
    }

    struct RelativityCapturingSource {
        queries: RefCell<Vec<ExactEpochQuery>>,
        calls: Cell<usize>,
    }

    impl EphemerisSource for RelativityCapturingSource {
        fn position_clock_at_j2000_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            Some(([20_000_000.0, 10_000_000.0, 15_000_000.0], 0.0))
        }

        fn clock_relativity_for_state_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
            position_m: [f64; 3],
        ) -> ClockRelativity {
            self.calls.set(self.calls.get().saturating_add(1));
            ClockRelativity::Term(position_m[0])
        }

        fn clock_relativity_for_state_at_epoch_query(
            &self,
            _sat: GnssSatelliteId,
            epoch: &ExactEpochQuery,
            position_m: [f64; 3],
        ) -> ClockRelativity {
            self.calls.set(self.calls.get().saturating_add(1));
            self.queries.borrow_mut().push(epoch.clone());
            ClockRelativity::Term(position_m[0])
        }
    }

    #[test]
    fn memo_forwards_distinct_exact_relativity_queries() {
        let source = RelativityCapturingSource {
            queries: RefCell::new(Vec::new()),
            calls: Cell::new(0),
        };
        let memo = TransmitStateMemo::new(&source, 1);
        let satellite =
            GnssSatelliteId::new(crate::id::GnssSystem::Gps, 1).expect("valid GPS satellite");
        let epoch = ExactEpoch::new(90, 0).expect("valid exact epoch").query();
        let first_query = epoch
            .clone()
            .checked_add_binary_seconds(1.0e-30)
            .expect("finite exact query");
        let second_query = epoch
            .checked_add_binary_seconds(2.0e-30)
            .expect("finite exact query");

        assert_eq!(
            first_query.j2000_seconds().to_bits(),
            second_query.j2000_seconds().to_bits()
        );
        assert_eq!(
            memo.clock_relativity_for_state_at_epoch_query(
                satellite,
                &first_query,
                [1.0, 0.0, 0.0]
            ),
            ClockRelativity::Term(1.0)
        );
        assert_eq!(
            memo.clock_relativity_for_state_at_epoch_query(
                satellite,
                &second_query,
                [2.0, 0.0, 0.0]
            ),
            ClockRelativity::Term(2.0)
        );
        assert_eq!(*source.queries.borrow(), vec![first_query, second_query]);
    }

    #[test]
    fn memo_recomputes_relativity_when_the_state_position_changes() {
        let source = RelativityCapturingSource {
            queries: RefCell::new(Vec::new()),
            calls: Cell::new(0),
        };
        let memo = TransmitStateMemo::new(&source, 1);
        let satellite =
            GnssSatelliteId::new(crate::id::GnssSystem::Gps, 1).expect("valid GPS satellite");
        let epoch = ExactEpoch::new(90, 0).expect("valid exact epoch").query();

        assert_eq!(
            memo.clock_relativity_for_state_at_epoch_query(satellite, &epoch, [1.0, 0.0, 0.0]),
            ClockRelativity::Term(1.0)
        );
        assert_eq!(
            memo.clock_relativity_for_state_at_epoch_query(satellite, &epoch, [1.0, 0.0, 0.0]),
            ClockRelativity::Term(1.0)
        );
        assert_eq!(
            memo.clock_relativity_for_state_at_epoch_query(satellite, &epoch, [2.0, 0.0, 0.0]),
            ClockRelativity::Term(2.0)
        );
        assert_eq!(
            memo.clock_relativity_for_state_at_epoch_query(satellite, &epoch, [2.0, 0.0, 0.0]),
            ClockRelativity::Term(2.0)
        );
        assert_eq!(source.calls.get(), 2);
        assert_eq!(source.queries.borrow().len(), 2);

        assert_eq!(
            memo.clock_relativity_for_state_s(satellite, 90.0, [3.0, 0.0, 0.0]),
            ClockRelativity::Term(3.0)
        );
        assert_eq!(
            memo.clock_relativity_for_state_s(satellite, 90.0, [3.0, 0.0, 0.0]),
            ClockRelativity::Term(3.0)
        );
        assert_eq!(
            memo.clock_relativity_for_state_s(satellite, 90.0, [4.0, 0.0, 0.0]),
            ClockRelativity::Term(4.0)
        );
        assert_eq!(
            memo.clock_relativity_for_state_s(satellite, 90.0, [4.0, 0.0, 0.0]),
            ClockRelativity::Term(4.0)
        );
        assert_eq!(source.calls.get(), 4);
    }

    #[test]
    fn sat_model_forwards_exact_transmit_query_to_relativity() {
        let source = RelativityCapturingSource {
            queries: RefCell::new(Vec::new()),
            calls: Cell::new(0),
        };
        let satellite =
            GnssSatelliteId::new(crate::id::GnssSystem::Gps, 1).expect("valid GPS satellite");
        let receive_epoch = ExactEpoch::new(90, 0)
            .expect("valid exact epoch")
            .query()
            .checked_add_binary_seconds(1.0e-30)
            .expect("finite exact receive epoch");
        let receive_j2000_s = receive_epoch.j2000_seconds();
        let glonass_channels = std::collections::BTreeMap::new();
        let met = crate::spp::SurfaceMet::default();
        let env = crate::spp::SatModelEnv {
            eph: &source,
            t_rx_j2000_s: receive_j2000_s,
            receive_epoch: Some(receive_epoch.clone()),
            t_rx_second_of_day_s: 0.0,
            day_of_year: 1.0,
            corrections: crate::spp::Corrections::NONE,
            met: met.for_solve(),
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
            glonass_channels: &glonass_channels,
            model: crate::spp::SppModelRecipe::reference(),
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            placement_pseudoranges_m: None,
        };
        let pseudorange_m = 20_000_000.0;

        crate::spp::sat_model(
            &env,
            satellite,
            [0.0; 3],
            0.0,
            pseudorange_m,
            crate::spp::SppIonosphere::Klobuchar(crate::spp::KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [0.0; 4],
            }),
        )
        .expect("RTKLIB sat model");

        let expected_transmit_epoch = crate::spp::RtklibPlacementClockEpoch::new(
            &receive_epoch,
            pseudorange_m / crate::spp::C_M_S,
        )
        .and_then(|clock_epoch| clock_epoch.transmit_epoch(0.0))
        .expect("split transmit query");
        let scalar_query =
            ExactEpoch::from_binary_j2000_seconds(expected_transmit_epoch.j2000_seconds())
                .expect("scalar transmit query");
        assert_ne!(expected_transmit_epoch, scalar_query);
        assert_eq!(*source.queries.borrow(), vec![expected_transmit_epoch]);
    }

    #[test]
    fn parsed_cached_mapped_and_relativity_routes_keep_exact_query() {
        let product = Sp3::parse(include_bytes!(
            "../../tests/fixtures/sp3/trimmed_go_static.sp3"
        ))
        .expect("valid SP3 fixture");
        let satellite =
            GnssSatelliteId::new(crate::id::GnssSystem::Gps, 8).expect("valid GPS satellite");
        let base_epoch_s = product.epochs_j2000_seconds()[6];
        let query = ExactEpoch::from_binary_j2000_seconds(base_epoch_s)
            .expect("fixture epoch is representable")
            .checked_add_binary_seconds(1.0e-10)
            .expect("query offset is representable");
        let parsed_state = product
            .position_at_epoch_query(satellite, &query)
            .expect("parsed exact state");
        assert_eq!(query.j2000_seconds().to_bits(), base_epoch_s.to_bits());
        let rounded_state = product
            .position_at_j2000_seconds(satellite, base_epoch_s)
            .expect("parsed scalar state");
        assert_ne!(
            parsed_state.position.as_array().map(f64::to_bits),
            rounded_state.position.as_array().map(f64::to_bits)
        );

        let cached = PreciseEphemerisInterpolant::from_sp3(&product);
        let cached_state = cached
            .position_at_epoch_query(satellite, &query)
            .expect("cached exact state");
        assert_eq!(
            parsed_state.position.as_array().map(f64::to_bits),
            cached_state.position.as_array().map(f64::to_bits)
        );
        assert_eq!(
            parsed_state.clock_s.map(f64::to_bits),
            cached_state.clock_s.map(f64::to_bits)
        );

        let store_bytes = cached.to_mmap_store_bytes().expect("mapped store bytes");
        let mapped =
            MmapPreciseEphemerisInterpolant::from_bytes(&store_bytes).expect("valid mapped store");
        let mapped_state = mapped
            .position_at_epoch_query(satellite, &query)
            .expect("mapped exact state");
        assert_eq!(
            parsed_state.position.as_array().map(f64::to_bits),
            mapped_state.position.as_array().map(f64::to_bits)
        );
        assert_eq!(
            parsed_state.clock_s.map(f64::to_bits),
            mapped_state.clock_s.map(f64::to_bits)
        );

        let stepped_query = query
            .clone()
            .checked_add_binary_seconds(crate::rinex_nav::EPHPOS_STEP_S)
            .expect("relativity step is representable");
        let stepped_position = product
            .position_at_epoch_query(satellite, &stepped_query)
            .expect("exact stepped state")
            .position
            .as_array();
        // Regression lock using the parsed product's split-epoch positions.
        let start = parsed_state.position.as_array();
        let expected: [u64; 3] = std::array::from_fn(|i| {
            ((stepped_position[i] - start[i]) / crate::rinex_nav::EPHPOS_STEP_S).to_bits()
        });
        let sources: [&dyn ObservableEphemerisSource; 3] = [&product, &cached, &mapped];
        for source in sources {
            let velocity = source
                .velocity_selected_at_epoch_query(satellite, &query, base_epoch_s)
                .unwrap();
            assert_eq!(velocity.map(f64::to_bits), expected);
        }
        let samples = crate::sp3::PreciseEphemerisSamples::from_samples(
            product
                .precise_ephemeris_samples()
                .into_iter()
                .filter(|s| s.sat == satellite),
        )
        .unwrap();
        let fitted = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples);
        let sample_position = |q| {
            fitted
                .position_at_epoch_query(satellite, q)
                .unwrap()
                .position
                .as_array()
        };
        // Regression lock using the sample interpolant's split-epoch positions.
        let start = sample_position(&query);
        let end = sample_position(&stepped_query);
        let expected = std::array::from_fn(|i| {
            ((end[i] - start[i]) / crate::rinex_nav::EPHPOS_STEP_S).to_bits()
        });
        let velocity = samples
            .velocity_selected_at_epoch_query(satellite, &query, base_epoch_s)
            .unwrap();
        assert_eq!(velocity.map(f64::to_bits), expected);
        // Regression lock for the relativity route's exact epoch.
        let expected_relativity =
            crate::sp3::peph2pos_state_clock_relativity(parsed_state.position.as_array(), || {
                Ok(stepped_position)
            });
        assert_eq!(
            product.clock_relativity_for_state_at_epoch_query(
                satellite,
                &query,
                parsed_state.position.as_array(),
            ),
            expected_relativity
        );
    }
}
