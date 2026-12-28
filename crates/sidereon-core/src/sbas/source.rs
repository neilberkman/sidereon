use std::sync::Arc;

use crate::astro::time::ExactEpochQuery;
use crate::constants::C_M_S;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::observables::{
    centered_position_velocity_selected, validated_velocity, ObservableEphemerisSource,
    ObservableState, ObservablesError, ObservablesInputErrorKind,
};
use crate::spp::{EphemerisSource, SolveInputs};

use super::store::{
    SbasCorrectionStore, SbasFastCorrection, SbasGeoState, SbasIonoGrid, SbasLongTermCorrection,
};

enum SbasSelection<'a> {
    Unavailable,
    Geo {
        geo: &'a SbasGeoState,
        fast_delta_s: Option<f64>,
    },
    IodeCorrected {
        long: &'a SbasLongTermCorrection,
        fast: Option<&'a SbasFastCorrection>,
    },
    Broadcast {
        fast: Option<&'a SbasFastCorrection>,
    },
}

/// An [`EphemerisSource`] that can select a broadcast state by issue of data.
///
/// [`SbasCorrectedEphemeris`] calls the issue-specific lookup when a fresh GPS
/// long-term correction supplies the broadcast IODE. A failed lookup prevents
/// that correction branch from producing a state.
pub trait IssueAwareBroadcast: EphemerisSource {
    /// Return the ECEF position in meters and satellite clock offset in seconds
    /// for the requested broadcast IODE at seconds since J2000.
    ///
    /// Return `None` when no usable record for `sat` has the requested IODE at
    /// the query epoch.
    fn state_by_iode_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)>;

    /// [`Self::state_by_iode_at`] with the single-frequency group delay of the same
    /// record (see [`EphemerisSource::single_frequency_group_delay_s`]). The default takes
    /// the delay of the record the source selects by time at `t_j2000_s`, which is the IODE
    /// record wherever the two coincide; a source that can select by IODE overrides it.
    fn state_group_delay_by_iode_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        let (position, clock) = self.state_by_iode_at(sat, iode, t_j2000_s)?;
        Some((
            position,
            clock,
            self.single_frequency_group_delay_s(sat, t_j2000_s),
        ))
    }

    /// Velocity, metres per second, of the record with broadcast IODE `iode` at
    /// `t_j2000_s`, when the source defines one. `None` by default.
    fn velocity_by_iode_at(
        &self,
        _sat: GnssSatelliteId,
        _iode: u8,
        _t_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        None
    }

    /// Velocity, metres per second, of the record [`EphemerisSource::position_clock_at_j2000_s`]
    /// uses at `t_j2000_s`, when the source defines one. `None` by default.
    fn broadcast_velocity_at(&self, _sat: GnssSatelliteId, _t_j2000_s: f64) -> Option<[f64; 3]> {
        None
    }

    /// [`Self::state_group_delay_by_iode_at`] at `t_j2000_s` of the record with IODE `iode`
    /// selected at `selection_j2000_s`, the observation epoch RTKLIB `satpos_sbas` selects
    /// at (`ephpos(time, teph, ...)`). The default selects at `t_j2000_s`; a source that
    /// selects records by epoch overrides it.
    fn state_group_delay_by_iode_selected_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.state_group_delay_by_iode_at(sat, iode, t_j2000_s)
    }

    /// [`Self::state_group_delay_by_iode_selected_at`] at an exact query. The default
    /// adapts custom sources through their existing `f64` interface.
    fn state_group_delay_by_iode_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.state_group_delay_by_iode_selected_at(
            sat,
            iode,
            epoch.j2000_seconds(),
            selection_epoch.j2000_seconds(),
        )
    }

    /// [`Self::velocity_by_iode_at`] of the record selected at `selection_j2000_s`. The
    /// default selects at `t_j2000_s`.
    fn velocity_by_iode_selected_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        self.velocity_by_iode_at(sat, iode, t_j2000_s)
    }

    /// [`Self::broadcast_velocity_at`] of the record selected at `selection_j2000_s`. The
    /// default selects at `t_j2000_s`.
    fn broadcast_velocity_selected_at(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        self.broadcast_velocity_at(sat, t_j2000_s)
    }

    /// Broadcast velocity in m/s at transmission, for the record selected at
    /// reception and, when specified, by GPS IODE. The default uses the
    /// source's selected velocity. If the source supplies only positions,
    /// it samples its scalar interface about 1 ms apart with the same selection
    /// and IODE, and divides by the actual interval. If the later sample reports
    /// missing ephemeris or an out-of-range epoch, it uses a sample before
    /// transmission. Sources with native split epochs can override this method
    /// to use them for both samples.
    fn record_velocity_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        iode: Option<u8>,
        epoch: &ExactEpochQuery,
        selection: &ExactEpochQuery,
    ) -> Result<[f64; 3], ObservablesError> {
        let t = epoch.j2000_seconds();
        let rx = selection.j2000_seconds();
        let velocity = match iode {
            Some(issue) => self.velocity_by_iode_selected_at(sat, issue, t, rx),
            None => self.broadcast_velocity_selected_at(sat, t, rx),
        };
        if let Some(v) = velocity {
            return validated_velocity(v);
        }
        let position = |sample| {
            let state = match iode {
                Some(issue) => self.state_group_delay_by_iode_selected_at(sat, issue, sample, rx),
                None => self
                    .try_position_clock_group_delay_selected_at_j2000_s(sat, sample, rx)
                    .map_err(ObservablesError::Ephemeris)?
                    .map(|s| s.value),
            };
            state.map(|s| s.0).ok_or(ObservablesError::NoEphemeris)
        };
        let next =
            crate::rinex_nav::ephpos_stepped_query(epoch).ok_or(ObservablesError::NoEphemeris)?;
        let next = next.j2000_seconds();
        let start = position(t)?;
        if next == t {
            return Err(ObservablesError::InvalidInput {
                field: "satellite velocity_m_s",
                kind: ObservablesInputErrorKind::NonFinite,
            });
        }
        let (start, end, interval) = match position(next) {
            Err(
                ObservablesError::NoEphemeris
                | ObservablesError::Ephemeris(crate::Error::EpochOutOfRange),
            ) => {
                let previous = epoch
                    .clone()
                    .checked_sub_binary_seconds(crate::rinex_nav::EPHPOS_STEP_S)
                    .ok_or(ObservablesError::NoEphemeris)?
                    .j2000_seconds();
                (position(previous)?, start, t - previous)
            }
            end => (start, end?, next - t),
        };
        validated_velocity(std::array::from_fn(|i| (end[i] - start[i]) / interval))
    }

    /// Code-aware broadcast velocity in m/s at `epoch` for the record selected
    /// at `selection` for `code`.
    #[doc(hidden)]
    fn record_velocity_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        iode: Option<u8>,
        epoch: &ExactEpochQuery,
        selection: &ExactEpochQuery,
        _code: crate::spp::PseudorangeCode,
    ) -> Result<[f64; 3], ObservablesError> {
        self.record_velocity_at_epoch_query(sat, iode, epoch, selection)
    }
}

/// Selects the branch used when no complete or permitted partial SBAS
/// correction is available.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SbasSolveMode {
    /// Use the underlying broadcast state when correction data cannot be applied.
    #[default]
    MixedAugmentation,
    /// Return no state when correction data cannot be applied.
    SbasOnly,
}

/// Borrowed SBAS correction inputs and the resulting fallback behavior for one
/// source GEO.
///
/// `corrected_state` rejects a disabled source GEO or withdrawn satellite. GPS
/// states use fast and long-term corrections when both are fresh, or one
/// correction when the store permits partial use. A satellite the GEO's active
/// PRN mask does not list has neither correction, as RTKLIB `sbssatcorr` finds
/// none, and is not withdrawn. A satellite a new mask moves to another slot is
/// corrected with its own corrections until corrections under the new IODP
/// arrive; RTKLIB keeps corrections by slot and is defective there, applying
/// the ones the slot carried for another satellite. The selected GEO uses fresh
/// GEO navigation plus its fast clock delta; without a fresh fast correction
/// it, like every other unresolved query, follows [`SbasSolveMode`]: the
/// uncorrected navigation state under
/// [`SbasSolveMode::MixedAugmentation`], no state under
/// [`SbasSolveMode::SbasOnly`].
pub struct SbasCorrectedEphemeris<'a> {
    broadcast: &'a dyn IssueAwareBroadcast,
    store: &'a SbasCorrectionStore,
    geo: GnssSatelliteId,
    mode: SbasSolveMode,
}

impl<'a> SbasCorrectedEphemeris<'a> {
    /// Retain `broadcast`, `store`, and `geo` by reference and initialize the
    /// fallback mode to [`SbasSolveMode::MixedAugmentation`].
    pub fn new(
        broadcast: &'a dyn IssueAwareBroadcast,
        store: &'a SbasCorrectionStore,
        geo: GnssSatelliteId,
    ) -> Self {
        Self {
            broadcast,
            store,
            geo,
            mode: SbasSolveMode::MixedAugmentation,
        }
    }

    /// Call [`SbasCorrectionStore::ready_geos`] at `t_j2000_s` and select its
    /// first GEO.
    ///
    /// The store orders ready GEOs by newest partition update, so this returns
    /// the newest eligible source or `None` when no GEO is ready.
    pub fn with_preferred_geo(
        broadcast: &'a dyn IssueAwareBroadcast,
        store: &'a SbasCorrectionStore,
        t_j2000_s: f64,
    ) -> Option<Self> {
        let geo = store.ready_geos(t_j2000_s).first().copied()?;
        Some(Self::new(broadcast, store, geo))
    }

    /// Replace the fallback mode used when a complete or permitted partial
    /// correction is unavailable.
    pub fn with_mode(mut self, mode: SbasSolveMode) -> Self {
        self.mode = mode;
        self
    }

    /// Delegate to [`SbasCorrectionStore::iono_grid`] for the selected GEO.
    ///
    /// `None` indicates that the GEO partition is absent or that its latest
    /// update has disabled the grid.
    ///
    /// A solve with this source that corrects the ionosphere takes this grid, while it is
    /// fresh, where its inputs state neither a grid nor coefficients of any system.
    pub fn iono_grid(&self) -> Option<&SbasIonoGrid> {
        self.store.iono_grid(self.geo)
    }

    /// Set the ionosphere of a single-point solve with this source at
    /// [`SolveInputs::t_rx_j2000_s`], which has to be set before.
    ///
    /// `inputs` receive the grid of the GEO where
    /// [`SbasCorrectionStore::has_usable_iono_grid`] holds, and none otherwise, so that a
    /// solve does not use an expired or withdrawn grid. `ionosphere` states whether the
    /// solve corrects the ionosphere. `None` corrects it where there is such a grid,
    /// which is part of the corrections the GEO broadcasts, and leaves
    /// [`Corrections::ionosphere`](crate::spp::Corrections::ionosphere) as it is where
    /// there is none.
    ///
    /// A solve that corrects the ionosphere takes the grid without this call where its
    /// inputs state neither a grid nor coefficients of any system. This call puts it
    /// before coefficients the inputs state, and sets the switch.
    pub fn apply_ionosphere(&self, inputs: &mut SolveInputs, ionosphere: Option<bool>) {
        inputs.sbas_iono = self
            .store
            .usable_iono_grid(self.geo, inputs.t_rx_j2000_s)
            .cloned();
        if let Some(ionosphere) = ionosphere.or(inputs.sbas_iono.is_some().then_some(true)) {
            inputs.corrections.ionosphere = ionosphere;
        }
    }

    fn selection_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> SbasSelection<'_> {
        if self.store.is_disabled(self.geo, t_j2000_s) || self.store.is_withdrawn(self.geo, sat) {
            return SbasSelection::Unavailable;
        }
        if sat == self.geo {
            let Some(geo) = self.store.fresh_geo_nav(self.geo, t_j2000_s) else {
                return SbasSelection::Unavailable;
            };
            let fast_delta_s = self.fast_clock_delta_s(sat, t_j2000_s);
            if fast_delta_s.is_none() && self.mode == SbasSolveMode::SbasOnly {
                return SbasSelection::Unavailable;
            }
            return SbasSelection::Geo { geo, fast_delta_s };
        }
        let fast = self.store.fresh_fast(self.geo, sat, t_j2000_s);
        let long = (sat.system == GnssSystem::Gps)
            .then(|| self.store.fresh_long_term(self.geo, sat, t_j2000_s))
            .flatten();
        match (fast, long) {
            (Some(fast), Some(long)) => SbasSelection::IodeCorrected {
                long,
                fast: Some(fast),
            },
            (Some(fast), None) if self.store.allow_partial_corrections() => {
                SbasSelection::Broadcast { fast: Some(fast) }
            }
            (None, Some(long)) if self.store.allow_partial_corrections() => {
                SbasSelection::IodeCorrected { long, fast: None }
            }
            _ => match self.mode {
                SbasSolveMode::MixedAugmentation => SbasSelection::Broadcast { fast: None },
                SbasSolveMode::SbasOnly => SbasSelection::Unavailable,
            },
        }
    }

    fn selection_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
    ) -> SbasSelection<'_> {
        if self.store.is_disabled_at_epoch_query(self.geo, epoch)
            || self.store.is_withdrawn(self.geo, sat)
        {
            return SbasSelection::Unavailable;
        }
        if sat == self.geo {
            let Some(geo) = self.store.fresh_geo_nav_at_epoch_query(self.geo, epoch) else {
                return SbasSelection::Unavailable;
            };
            let fast_delta_s = self.fast_clock_delta_at_epoch_query(sat, epoch);
            if fast_delta_s.is_none() && self.mode == SbasSolveMode::SbasOnly {
                return SbasSelection::Unavailable;
            }
            return SbasSelection::Geo { geo, fast_delta_s };
        }
        let fast = self.store.fresh_fast_at_epoch_query(self.geo, sat, epoch);
        let long = (sat.system == GnssSystem::Gps)
            .then(|| {
                self.store
                    .fresh_long_term_at_epoch_query(self.geo, sat, epoch)
            })
            .flatten();
        match (fast, long) {
            (Some(fast), Some(long)) => SbasSelection::IodeCorrected {
                long,
                fast: Some(fast),
            },
            (Some(fast), None) if self.store.allow_partial_corrections() => {
                SbasSelection::Broadcast { fast: Some(fast) }
            }
            (None, Some(long)) if self.store.allow_partial_corrections() => {
                SbasSelection::IodeCorrected { long, fast: None }
            }
            _ => match self.mode {
                SbasSolveMode::MixedAugmentation => SbasSelection::Broadcast { fast: None },
                SbasSolveMode::SbasOnly => SbasSelection::Unavailable,
            },
        }
    }

    fn try_corrected_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClock>>> {
        match self.selection_at_j2000_s(sat, t_j2000_s) {
            SbasSelection::Unavailable => Ok(None),
            SbasSelection::Geo { geo, fast_delta_s } => {
                let (position, clock) = geo.state_at(t_j2000_s);
                Ok(Some(crate::astro::time::Validated::ok((
                    position,
                    clock + fast_delta_s.unwrap_or(0.0),
                ))))
            }
            SbasSelection::IodeCorrected { long, fast } => {
                let Some((mut position, mut clock, _)) = self
                    .broadcast
                    .state_group_delay_by_iode_selected_at(sat, long.iode, t_j2000_s, t_j2000_s)
                else {
                    return Ok(None);
                };
                let dt = t_j2000_s - long.t0_j2000_s;
                for (i, component) in position.iter_mut().enumerate() {
                    *component += long.delta_ecef_m[i] + long.delta_ecef_rate_m_s[i] * dt;
                }
                clock += (long.delta_af0_s + long.delta_af1_s_s * dt)
                    + fast.map_or(0.0, |fast| fast.prc_m / C_M_S);
                Ok(Some(crate::astro::time::Validated::ok((position, clock))))
            }
            SbasSelection::Broadcast { fast } => {
                let Some(mut state) = self
                    .broadcast
                    .try_position_clock_at_j2000_s(sat, t_j2000_s)?
                else {
                    return Ok(None);
                };
                if let Some(fast) = fast {
                    state.value.1 += fast.prc_m / C_M_S;
                }
                Ok(Some(state))
            }
        }
    }

    fn corrected_state(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<([f64; 3], f64)> {
        self.try_corrected_position_clock_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
            .map(|state| state.value)
    }

    /// [`Self::corrected_state`] with the single-frequency group delay of the broadcast
    /// record the state starts from: the record the long-term correction's IODE selects,
    /// or the one the broadcast state uses. RTKLIB `pntpos` applies that record's TGD to an
    /// SBAS-corrected solution, as `satpos_sbas` builds on `ephpos`, whose clock has none.
    /// `None` for the SBAS GEO, whose navigation clock carries no group delay.
    fn corrected_state_with_group_delay(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.corrected_state_with_group_delay_selected(sat, t_j2000_s, t_j2000_s)
    }

    /// [`Self::corrected_state_with_group_delay`] with the broadcast record selected at
    /// `selection_j2000_s`, the observation epoch RTKLIB `satpos_sbas` selects at; the
    /// corrections are applied at `t_j2000_s`.
    fn corrected_state_with_group_delay_selected(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.try_corrected_state_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s, None)
            .ok()
            .flatten()
            .map(|state| state.value)
    }

    fn try_broadcast_state_selected(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
        code: Option<crate::spp::PseudorangeCode>,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        match code {
            Some(code) => {
                if t_j2000_s.to_bits() == selection_j2000_s.to_bits() {
                    self.broadcast
                        .try_position_clock_code_delay_at_j2000_s(sat, t_j2000_s, code)
                } else {
                    let (Some(epoch), Some(selection)) = (
                        crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t_j2000_s),
                        crate::astro::time::ExactEpoch::from_binary_j2000_seconds(
                            selection_j2000_s,
                        ),
                    ) else {
                        return Ok(None);
                    };
                    self.broadcast
                        .try_position_clock_code_delay_selected_at_epoch_query(
                            sat, &epoch, &selection, code,
                        )
                }
            }
            None => self
                .broadcast
                .try_position_clock_group_delay_selected_at_j2000_s(
                    sat,
                    t_j2000_s,
                    selection_j2000_s,
                ),
        }
    }

    fn try_corrected_state_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
        code: Option<crate::spp::PseudorangeCode>,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        match self.selection_at_j2000_s(sat, t_j2000_s) {
            SbasSelection::Unavailable => Ok(None),
            SbasSelection::Geo { geo, fast_delta_s } => {
                let (position, clock) = geo.state_at(t_j2000_s);
                Ok(Some(crate::astro::time::Validated::ok((
                    position,
                    clock + fast_delta_s.unwrap_or(0.0),
                    None,
                ))))
            }
            SbasSelection::IodeCorrected { long, fast } => {
                let Some((mut position, mut clock, group_delay)) =
                    self.broadcast.state_group_delay_by_iode_selected_at(
                        sat,
                        long.iode,
                        t_j2000_s,
                        selection_j2000_s,
                    )
                else {
                    return Ok(None);
                };
                let dt = t_j2000_s - long.t0_j2000_s;
                for (i, component) in position.iter_mut().enumerate() {
                    *component += long.delta_ecef_m[i] + long.delta_ecef_rate_m_s[i] * dt;
                }
                clock += (long.delta_af0_s + long.delta_af1_s_s * dt)
                    + fast.map_or(0.0, |fast| fast.prc_m / C_M_S);
                let group_delay =
                    code.map_or(group_delay, |c| c.group_delay(sat.system, group_delay));
                Ok(Some(crate::astro::time::Validated::ok((
                    position,
                    clock,
                    group_delay,
                ))))
            }
            SbasSelection::Broadcast { fast } => {
                let Some(mut state) =
                    self.try_broadcast_state_selected(sat, t_j2000_s, selection_j2000_s, code)?
                else {
                    return Ok(None);
                };
                if let Some(fast) = fast {
                    state.value.1 += fast.prc_m / C_M_S;
                }
                Ok(Some(state))
            }
        }
    }

    /// Velocity of the state [`Self::corrected_state`] returns, as RTKLIB `satpos_sbas`
    /// takes it: the broadcast velocity of the record the state starts from (by the
    /// long-term correction's IODE, or the one the broadcast state uses), with no
    /// long-term velocity correction added, and for the GEO the difference of its
    /// navigation state at `t_j2000_s` and 1 ms later. `None` inside the result when the
    /// source returns no state; `None` outside it when the broadcast source defines no
    /// record velocity.
    fn corrected_velocity(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        const STEP_S: f64 = crate::rinex_nav::EPHPOS_STEP_S;
        match self.selection_at_j2000_s(sat, t_j2000_s) {
            SbasSelection::Unavailable => Some(Err(ObservablesError::NoEphemeris)),
            SbasSelection::Geo { geo, .. } => {
                // The step is added to the time from the navigation reference epoch, as
                // RTKLIB `seph2pos` takes it from its exact `gtime_t`.
                let dt = t_j2000_s - geo.t0_j2000_s;
                let (start, _) = geo.state_after(dt);
                let (end, _) = geo.state_after(dt + STEP_S);
                Some(Ok([
                    (end[0] - start[0]) / STEP_S,
                    (end[1] - start[1]) / STEP_S,
                    (end[2] - start[2]) / STEP_S,
                ]))
            }
            SbasSelection::IodeCorrected { long, .. } => {
                if self
                    .broadcast
                    .state_group_delay_by_iode_selected_at(
                        sat,
                        long.iode,
                        t_j2000_s,
                        selection_j2000_s,
                    )
                    .is_none()
                {
                    return Some(Err(ObservablesError::NoEphemeris));
                }
                self.broadcast
                    .velocity_by_iode_selected_at(sat, long.iode, t_j2000_s, selection_j2000_s)
                    .map(Ok)
            }
            SbasSelection::Broadcast { .. } => self
                .broadcast
                .broadcast_velocity_selected_at(sat, t_j2000_s, selection_j2000_s)
                .map(Ok),
        }
    }

    /// Group delay a single-frequency model subtracts from the clock of the state
    /// [`EphemerisSource::position_clock_at_j2000_s`] returns: the broadcast group delay
    /// of the record that state starts from. `None` for the SBAS GEO and where no state is
    /// returned.
    pub fn single_frequency_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<f64> {
        match self.selection_at_j2000_s(sat, t_j2000_s) {
            SbasSelection::Unavailable | SbasSelection::Geo { .. } => None,
            SbasSelection::IodeCorrected { long, .. } => {
                self.broadcast
                    .state_group_delay_by_iode_selected_at(sat, long.iode, t_j2000_s, t_j2000_s)?
                    .2
            }
            SbasSelection::Broadcast { .. } => self
                .broadcast
                .single_frequency_group_delay_s(sat, t_j2000_s),
        }
    }

    fn try_broadcast_state_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: Option<crate::spp::PseudorangeCode>,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        match code {
            Some(code) => self
                .broadcast
                .try_position_clock_code_delay_selected_at_epoch_query(
                    sat,
                    epoch,
                    selection_epoch,
                    code,
                ),
            None => self
                .broadcast
                .try_position_clock_group_delay_selected_at_epoch_query(
                    sat,
                    epoch,
                    selection_epoch,
                ),
        }
    }

    fn try_corrected_state_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: Option<crate::spp::PseudorangeCode>,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        match self.selection_at_epoch_query(sat, epoch) {
            SbasSelection::Unavailable => Ok(None),
            SbasSelection::Geo { geo, fast_delta_s } => {
                let Some((position, clock)) = geo.state_at_epoch_query(epoch) else {
                    return Ok(None);
                };
                Ok(Some(crate::astro::time::Validated::ok((
                    position,
                    clock + fast_delta_s.unwrap_or(0.0),
                    None,
                ))))
            }
            SbasSelection::IodeCorrected { long, fast } => {
                let Some((mut position, mut clock, group_delay)) = self
                    .broadcast
                    .state_group_delay_by_iode_selected_at_epoch_query(
                        sat,
                        long.iode,
                        epoch,
                        selection_epoch,
                    )
                else {
                    return Ok(None);
                };
                let Some(reference) =
                    crate::astro::time::ExactEpoch::from_binary_j2000_seconds(long.t0_j2000_s)
                else {
                    return Ok(None);
                };
                let dt = epoch.seconds_since_query(&reference);
                for (axis_index, component) in position.iter_mut().enumerate() {
                    *component +=
                        long.delta_ecef_m[axis_index] + long.delta_ecef_rate_m_s[axis_index] * dt;
                }
                let fast_delta = if fast.is_some() {
                    let Some(delta) = self.fast_clock_delta_at_epoch_query(sat, epoch) else {
                        return Ok(None);
                    };
                    delta
                } else {
                    0.0
                };
                clock += (long.delta_af0_s + long.delta_af1_s_s * dt) + fast_delta;
                let group_delay =
                    code.map_or(group_delay, |c| c.group_delay(sat.system, group_delay));
                Ok(Some(crate::astro::time::Validated::ok((
                    position,
                    clock,
                    group_delay,
                ))))
            }
            SbasSelection::Broadcast { fast } => {
                let Some(mut state) = self.try_broadcast_state_selected_at_epoch_query(
                    sat,
                    epoch,
                    selection_epoch,
                    code,
                )?
                else {
                    return Ok(None);
                };
                if fast.is_some() {
                    let Some(fast_delta) = self.fast_clock_delta_at_epoch_query(sat, epoch) else {
                        return Ok(None);
                    };
                    state.value.1 += fast_delta;
                }
                Ok(Some(state))
            }
        }
    }

    /// Satellite clock that places a pseudorange's transmission epoch, as RTKLIB `satposs`
    /// reads it with `ephclk` for the SBAS ephemeris option: the broadcast clock
    /// polynomial of the underlying store, uncorrected, and for the GEO its navigation
    /// clock (`seph2clk`).
    fn transmit_epoch_clock(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        match self.selection_at_j2000_s(sat, t_j2000_s) {
            SbasSelection::Unavailable => Ok(None),
            SbasSelection::Geo { geo, .. } => Ok(Some(crate::astro::time::Validated::ok(
                geo.state_at(t_j2000_s).1,
            ))),
            SbasSelection::IodeCorrected { .. } | SbasSelection::Broadcast { .. } => self
                .broadcast
                .try_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s),
        }
    }

    /// Variance (m²) of the state [`Self::corrected_state_with_group_delay_selected`]
    /// returns: RTKLIB `satpos_sbas` replaces the broadcast variance with the fast
    /// correction's (`sbsfastcorr`), so a state with a fast correction applied takes that,
    /// and a broadcast state (a long-term-only partial correction, or the mixed-mode
    /// fallback) the broadcast record's variance. The GEO without a fast correction is
    /// read from its message type 9 navigation state as a broadcast state, and takes the
    /// variance RTKLIB `seph2pos` gives that state, `var_uraeph` of the message's URA
    /// index. `0.0` where no state is returned.
    fn state_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        match self.selection_at_j2000_s(sat, t_j2000_s) {
            SbasSelection::Unavailable => 0.0,
            SbasSelection::Geo { geo, fast_delta_s } => {
                if fast_delta_s.is_some() {
                    if let Some(variance_m2) = self
                        .store
                        .fast_correction_variance_m2(self.geo, sat, t_j2000_s)
                    {
                        return variance_m2;
                    }
                }
                crate::rinex_nav::ura_variance_m2(usize::from(geo.ura_index))
            }
            SbasSelection::IodeCorrected { long, fast } => {
                if self
                    .broadcast
                    .state_group_delay_by_iode_selected_at(
                        sat,
                        long.iode,
                        t_j2000_s,
                        selection_j2000_s,
                    )
                    .is_none()
                {
                    return 0.0;
                }
                if fast.is_some() {
                    if let Some(variance_m2) = self
                        .store
                        .fast_correction_variance_m2(self.geo, sat, t_j2000_s)
                    {
                        return variance_m2;
                    }
                }
                self.broadcast
                    .ephemeris_variance_m2(sat, t_j2000_s, selection_j2000_s)
            }
            SbasSelection::Broadcast { fast } => {
                if fast.is_some() {
                    if matches!(
                        self.try_broadcast_state_selected(sat, t_j2000_s, selection_j2000_s, None),
                        Ok(None)
                    ) {
                        return 0.0;
                    }
                    if let Some(variance_m2) = self
                        .store
                        .fast_correction_variance_m2(self.geo, sat, t_j2000_s)
                    {
                        return variance_m2;
                    }
                }
                self.broadcast
                    .ephemeris_variance_m2(sat, t_j2000_s, selection_j2000_s)
            }
        }
    }

    fn state_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> f64 {
        self.state_variance_for_code_at_epoch_query(
            sat,
            state_epoch,
            selection_epoch,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    fn state_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> f64 {
        match self.selection_at_epoch_query(sat, state_epoch) {
            SbasSelection::Unavailable => 0.0,
            SbasSelection::Geo { geo, fast_delta_s } => {
                if geo.state_at_epoch_query(state_epoch).is_none() {
                    return 0.0;
                }
                if fast_delta_s.is_some() {
                    if let Some(variance_m2) = self.store.fast_correction_variance_at_epoch_query(
                        self.geo,
                        sat,
                        state_epoch,
                    ) {
                        return variance_m2;
                    }
                }
                crate::rinex_nav::ura_variance_m2(usize::from(geo.ura_index))
            }
            SbasSelection::IodeCorrected { long, fast } => {
                if self
                    .broadcast
                    .state_group_delay_by_iode_selected_at_epoch_query(
                        sat,
                        long.iode,
                        state_epoch,
                        selection_epoch,
                    )
                    .is_none()
                {
                    return 0.0;
                }
                if fast.is_some() {
                    if let Some(variance_m2) = self.store.fast_correction_variance_at_epoch_query(
                        self.geo,
                        sat,
                        state_epoch,
                    ) {
                        return variance_m2;
                    }
                }
                self.broadcast.ephemeris_variance_for_code_at_epoch_query(
                    sat,
                    state_epoch,
                    selection_epoch,
                    code,
                )
            }
            SbasSelection::Broadcast { fast } => {
                if fast.is_some() {
                    if matches!(
                        self.try_broadcast_state_selected_at_epoch_query(
                            sat,
                            state_epoch,
                            selection_epoch,
                            Some(code),
                        ),
                        Ok(None)
                    ) {
                        return 0.0;
                    }
                    if let Some(variance_m2) = self.store.fast_correction_variance_at_epoch_query(
                        self.geo,
                        sat,
                        state_epoch,
                    ) {
                        return variance_m2;
                    }
                }
                self.broadcast.ephemeris_variance_for_code_at_epoch_query(
                    sat,
                    state_epoch,
                    selection_epoch,
                    code,
                )
            }
        }
    }

    fn transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        let query = epoch.query();
        match self.selection_at_epoch_query(sat, &query) {
            SbasSelection::Unavailable => Ok(None),
            SbasSelection::Geo { geo, .. } => Ok(geo
                .state_at_exact_epoch(epoch)
                .map(|(_, clock)| crate::astro::time::Validated::ok(clock))),
            SbasSelection::IodeCorrected { .. } | SbasSelection::Broadcast { .. } => self
                .broadcast
                .try_transmit_epoch_clock_at_epoch_query(sat, &query, selection_epoch),
        }
    }

    fn transmit_epoch_clock_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        match self.selection_at_epoch_query(sat, epoch) {
            SbasSelection::Unavailable => Ok(None),
            SbasSelection::Geo { geo, .. } => Ok(geo
                .state_at_epoch_query(epoch)
                .map(|(_, clock)| crate::astro::time::Validated::ok(clock))),
            SbasSelection::IodeCorrected { .. } | SbasSelection::Broadcast { .. } => self
                .broadcast
                .try_transmit_epoch_clock_for_code_at_epoch_query(
                    sat,
                    epoch,
                    selection_epoch,
                    code,
                ),
        }
    }

    fn transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        self.transmit_epoch_clock_for_code_at_epoch_query(
            sat,
            epoch,
            selection_epoch,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    /// The fast correction's clock term, `prc / c`. RTKLIB `sbsfastcorr` applies no
    /// range-rate term unless built with `RRCENA`, which demo5 is not, so
    /// [`crate::sbas::SbasFastCorrection::rrc_m_s`] is not applied.
    fn fast_clock_delta_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        let fast = self.store.fresh_fast(self.geo, sat, t_j2000_s)?;
        Some(fast.prc_m / C_M_S)
    }

    /// [`Self::fast_clock_delta_s`] at an exact epoch.
    fn fast_clock_delta_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Option<f64> {
        let fast = self.store.fresh_fast_at_epoch_query(self.geo, sat, epoch)?;
        Some(fast.prc_m / C_M_S)
    }
}

impl EphemerisSource for SbasCorrectedEphemeris<'_> {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        EphemerisSource::extrapolates_at_j2000_s(self.broadcast, sat, t_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        match self.selection_at_epoch_query(sat, selection_epoch) {
            SbasSelection::Unavailable | SbasSelection::Geo { .. } => None,
            SbasSelection::IodeCorrected { .. } | SbasSelection::Broadcast { .. } => self
                .broadcast
                .beidou_spp_group_delay_s(sat, selection_epoch, code, nominal_delay_s),
        }
    }

    fn beidou_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&crate::astro::time::ExactEpochQuery>,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        let selection = match state_epoch {
            Some(epoch) => self.selection_at_epoch_query(sat, epoch),
            None => self.selection_at_j2000_s(sat, state_j2000_s),
        };
        match selection {
            SbasSelection::Unavailable | SbasSelection::Geo { .. } => None,
            SbasSelection::IodeCorrected { .. } | SbasSelection::Broadcast { .. } => {
                self.broadcast.beidou_spp_group_delay_for_state_s(
                    sat,
                    state_j2000_s,
                    state_epoch,
                    selection_epoch,
                    code,
                    nominal_delay_s,
                )
            }
        }
    }

    fn try_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&crate::astro::time::ExactEpochQuery>,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> crate::Result<Option<f64>> {
        let selection = match state_epoch {
            Some(epoch) => self.selection_at_epoch_query(sat, epoch),
            None => self.selection_at_j2000_s(sat, state_j2000_s),
        };
        match selection {
            SbasSelection::Unavailable | SbasSelection::Geo { .. } => Ok(None),
            SbasSelection::IodeCorrected { .. } | SbasSelection::Broadcast { .. } => {
                self.broadcast.try_spp_group_delay_for_state_s(
                    sat,
                    state_j2000_s,
                    state_epoch,
                    selection_epoch,
                    code,
                    nominal_delay_s,
                )
            }
        }
    }

    fn try_transmit_epoch_clock_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        self.transmit_epoch_clock_for_code_at_epoch_query(sat, epoch, selection_epoch, code)
    }

    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        self.try_corrected_state_selected_at_epoch_query(sat, epoch, selection_epoch, Some(code))
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        self.try_corrected_state_selected_at_j2000_s(sat, t_j2000_s, t_j2000_s, Some(code))
    }

    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> f64 {
        self.state_variance_for_code_at_epoch_query(sat, state_epoch, selection_epoch, code)
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        self.broadcast.beidou_spp_carrier_hz()
    }

    fn beidou_klobuchar_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> Option<crate::spp::KlobucharCoeffs> {
        self.broadcast
            .beidou_klobuchar_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn broadcast_ionosphere_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> crate::spp::BroadcastIonosphere {
        self.broadcast
            .broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    /// The grid of the GEO where [`SbasCorrectionStore::has_usable_iono_grid`] holds.
    fn sbas_iono_grid_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> Option<SbasIonoGrid> {
        self.store
            .usable_iono_grid(self.geo, t_gpst_j2000_s)
            .cloned()
    }

    fn nequick_g_arithmetic(&self) -> crate::ionex::NequickGArithmetic {
        self.broadcast.nequick_g_arithmetic()
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(crate::astro::time::TimeScale::Gpst)
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.corrected_state(sat, t_j2000_s)
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClock>>> {
        self.try_corrected_position_clock_at_j2000_s(sat, t_j2000_s)
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        SbasCorrectedEphemeris::single_frequency_group_delay_s(self, sat, t_j2000_s)
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.corrected_state_with_group_delay(sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        self.try_corrected_state_selected_at_j2000_s(sat, t_j2000_s, t_j2000_s, None)
    }

    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        self.try_corrected_state_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s, None)
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        let selection_epoch =
            crate::astro::time::ExactEpoch::from_binary_j2000_seconds(selection_j2000_s)
                .ok_or(crate::Error::EpochOutOfRange)?;
        let query = epoch.query();
        match self.selection_at_epoch_query(sat, &query) {
            SbasSelection::Unavailable => Ok(None),
            SbasSelection::Geo { geo, fast_delta_s } => {
                Ok(geo.state_at_exact_epoch(epoch).map(|(position, clock)| {
                    crate::astro::time::Validated::ok((
                        position,
                        clock + fast_delta_s.unwrap_or(0.0),
                        None,
                    ))
                }))
            }
            SbasSelection::IodeCorrected { .. } | SbasSelection::Broadcast { .. } => self
                .try_corrected_state_selected_at_epoch_query(sat, &query, &selection_epoch, None),
        }
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        self.try_corrected_state_selected_at_epoch_query(sat, epoch, selection_epoch, None)
    }

    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        self.transmit_epoch_clock(sat, t_j2000_s, selection_j2000_s)
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        self.state_variance_m2(sat, t_j2000_s, selection_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> f64 {
        self.state_variance_at_epoch_query(sat, state_epoch, selection_epoch)
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        let selection_epoch =
            crate::astro::time::ExactEpoch::from_binary_j2000_seconds(selection_j2000_s)
                .ok_or(crate::Error::EpochOutOfRange)?;
        self.transmit_epoch_clock_at_exact_epoch(sat, epoch, &selection_epoch)
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        self.transmit_epoch_clock_at_epoch_query(sat, epoch, selection_epoch)
    }
}

impl ObservableEphemerisSource for SbasCorrectedEphemeris<'_> {
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(crate::astro::time::TimeScale::Gpst)
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        EphemerisSource::extrapolates_at_j2000_s(self.broadcast, sat, t_j2000_s)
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
    ) -> Result<crate::astro::time::Validated<ObservableState>, ObservablesError> {
        let state = self
            .try_corrected_position_clock_at_j2000_s(sat, t_j2000_s)
            .map_err(ObservablesError::Ephemeris)?
            .ok_or(ObservablesError::NoEphemeris)?;
        let (position_ecef_m, clock_s) = state.value;
        Ok(crate::astro::time::Validated {
            value: ObservableState {
                position_ecef_m,
                clock_s: Some(clock_s),
            },
            degraded: state.degraded,
        })
    }

    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        self.corrected_velocity(sat, t_j2000_s, t_j2000_s)
    }

    fn velocity_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        self.corrected_velocity(sat, t_j2000_s, selection_j2000_s)
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
    ) -> Result<[f64; 3], ObservablesError> {
        self.velocity_selected_for_code_at_epoch_query(
            sat,
            epoch,
            selection_j2000_s,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    fn velocity_selected_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Result<[f64; 3], ObservablesError> {
        let selection =
            crate::astro::time::ExactEpoch::from_binary_j2000_seconds(selection_j2000_s)
                .ok_or(ObservablesError::Ephemeris(crate::Error::EpochOutOfRange))?;
        let iode = match self.selection_at_epoch_query(sat, epoch) {
            SbasSelection::Unavailable => return Err(ObservablesError::NoEphemeris),
            SbasSelection::Geo { geo, .. } => {
                let next = crate::rinex_nav::ephpos_stepped_query(epoch)
                    .ok_or(ObservablesError::NoEphemeris)?;
                let reference =
                    crate::astro::time::ExactEpoch::from_binary_j2000_seconds(geo.t0_j2000_s)
                        .ok_or(ObservablesError::NoEphemeris)?;
                let position = |sample: &ExactEpochQuery| {
                    crate::rinex_nav::sbas_position_at(
                        geo.position_ecef_m,
                        geo.velocity_ecef_m_s,
                        geo.acceleration_ecef_m_s2,
                        sample.seconds_since_query(&reference),
                    )
                };
                let start = position(epoch);
                let end = position(&next);
                return validated_velocity(std::array::from_fn(|i| {
                    (end[i] - start[i]) / crate::rinex_nav::EPHPOS_STEP_S
                }));
            }
            SbasSelection::IodeCorrected { long, .. } => {
                if self
                    .broadcast
                    .state_group_delay_by_iode_selected_at_epoch_query(
                        sat, long.iode, epoch, &selection,
                    )
                    .is_none()
                {
                    return Err(ObservablesError::NoEphemeris);
                }
                Some(long.iode)
            }
            SbasSelection::Broadcast { .. } => None,
        };
        // satpos_sbas retains the broadcast velocity without adding a
        // long-term rate. Use the same issue as the corrected position.
        self.broadcast
            .record_velocity_for_code_at_epoch_query(sat, iode, epoch, &selection, code)
            .and_then(validated_velocity)
            .or_else(|error| match error {
                ObservablesError::NoEphemeris
                | ObservablesError::Ephemeris(crate::Error::EpochOutOfRange) => {
                    centered_position_velocity_selected(
                        self,
                        sat,
                        epoch.j2000_seconds(),
                        selection_j2000_s,
                    )
                    .or(Err(error))
                }
                _ => Err(error),
            })
    }

    /// True: an SBAS-corrected clock is the broadcast clock, which carries the broadcast
    /// relativistic term, plus the SBAS clock corrections, as RTKLIB `satpos_sbas` builds
    /// it on `ephpos`.
    fn clock_includes_relativity(&self) -> bool {
        true
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        SbasCorrectedEphemeris::single_frequency_group_delay_s(self, sat, t_j2000_s)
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
    ) -> Result<crate::astro::time::Validated<(ObservableState, Option<f64>)>, ObservablesError>
    {
        self.try_observable_state_group_delay_selected_at_j2000_s(sat, t_j2000_s, t_j2000_s)
    }

    fn try_observable_state_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<(ObservableState, Option<f64>)>, ObservablesError>
    {
        let state = self
            .try_corrected_state_selected_at_j2000_s(
                sat,
                t_j2000_s,
                selection_j2000_s,
                Some(crate::spp::PseudorangeCode::SingleFrequency),
            )
            .map_err(ObservablesError::Ephemeris)?
            .ok_or(ObservablesError::NoEphemeris)?;
        let (position_ecef_m, clock_s, group_delay) = state.value;
        Ok(crate::astro::time::Validated {
            value: (
                ObservableState {
                    position_ecef_m,
                    clock_s: Some(clock_s),
                },
                group_delay,
            ),
            degraded: state.degraded,
        })
    }

    fn try_observable_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<Option<f64>>, ObservablesError> {
        match self.transmit_epoch_clock(sat, t_j2000_s, selection_j2000_s) {
            Ok(Some(clock)) => Ok(crate::astro::time::Validated {
                value: Some(clock.value),
                degraded: clock.degraded,
            }),
            Ok(None) => Err(ObservablesError::NoEphemeris),
            Err(error) => Err(ObservablesError::Ephemeris(error)),
        }
    }
}

/// Owns thread-safe SBAS correction inputs for one source GEO.
///
/// The [`EphemerisSource`] and [`ObservableEphemerisSource`] implementations
/// delegate to a borrowed [`SbasCorrectedEphemeris`] with the same GEO and
/// fallback mode.
pub struct SbasCorrectedEphemerisOwned {
    broadcast: Arc<dyn IssueAwareBroadcast + Send + Sync>,
    store: Arc<SbasCorrectionStore>,
    geo: GnssSatelliteId,
    mode: SbasSolveMode,
}

impl SbasCorrectedEphemerisOwned {
    /// Store the supplied reference-counted inputs and `geo`, initializing the
    /// fallback mode to [`SbasSolveMode::MixedAugmentation`].
    pub fn new(
        broadcast: Arc<dyn IssueAwareBroadcast + Send + Sync>,
        store: Arc<SbasCorrectionStore>,
        geo: GnssSatelliteId,
    ) -> Self {
        Self {
            broadcast,
            store,
            geo,
            mode: SbasSolveMode::MixedAugmentation,
        }
    }

    /// Replace the fallback mode used when a complete or permitted partial
    /// correction is unavailable.
    pub fn with_mode(mut self, mode: SbasSolveMode) -> Self {
        self.mode = mode;
        self
    }

    /// Delegate to the owned correction store's [`SbasCorrectionStore::iono_grid`]
    /// lookup for the selected GEO.
    ///
    /// A solve with this source that corrects the ionosphere takes this grid, while it is
    /// fresh, where its inputs state neither a grid nor coefficients of any system.
    pub fn iono_grid(&self) -> Option<&SbasIonoGrid> {
        self.store.iono_grid(self.geo)
    }

    /// Set the ionosphere of a single-point solve with this source; see
    /// [`SbasCorrectedEphemeris::apply_ionosphere`].
    pub fn apply_ionosphere(&self, inputs: &mut SolveInputs, ionosphere: Option<bool>) {
        self.borrowed().apply_ionosphere(inputs, ionosphere);
    }

    fn borrowed(&self) -> SbasCorrectedEphemeris<'_> {
        SbasCorrectedEphemeris::new(self.broadcast.as_ref(), self.store.as_ref(), self.geo)
            .with_mode(self.mode)
    }
}

impl EphemerisSource for SbasCorrectedEphemerisOwned {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        EphemerisSource::extrapolates_at_j2000_s(self.broadcast.as_ref(), sat, t_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        EphemerisSource::beidou_spp_group_delay_s(
            &self.borrowed(),
            sat,
            selection_epoch,
            code,
            nominal_delay_s,
        )
    }

    fn beidou_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&crate::astro::time::ExactEpochQuery>,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        EphemerisSource::beidou_spp_group_delay_for_state_s(
            &self.borrowed(),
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
        state_epoch: Option<&crate::astro::time::ExactEpochQuery>,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> crate::Result<Option<f64>> {
        EphemerisSource::try_spp_group_delay_for_state_s(
            &self.borrowed(),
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
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        EphemerisSource::try_transmit_epoch_clock_for_code_at_epoch_query(
            &self.borrowed(),
            sat,
            epoch,
            selection_epoch,
            code,
        )
    }

    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        EphemerisSource::try_position_clock_code_delay_selected_at_epoch_query(
            &self.borrowed(),
            sat,
            epoch,
            selection_epoch,
            code,
        )
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        EphemerisSource::try_position_clock_code_delay_at_j2000_s(
            &self.borrowed(),
            sat,
            t_j2000_s,
            code,
        )
    }

    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> f64 {
        EphemerisSource::ephemeris_variance_for_code_at_epoch_query(
            &self.borrowed(),
            sat,
            state_epoch,
            selection_epoch,
            code,
        )
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        EphemerisSource::beidou_spp_carrier_hz(&self.borrowed())
    }

    fn beidou_klobuchar_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> Option<crate::spp::KlobucharCoeffs> {
        self.broadcast
            .beidou_klobuchar_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn broadcast_ionosphere_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> crate::spp::BroadcastIonosphere {
        self.broadcast
            .broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    /// The grid of the GEO where [`SbasCorrectionStore::has_usable_iono_grid`] holds.
    fn sbas_iono_grid_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> Option<SbasIonoGrid> {
        self.store
            .usable_iono_grid(self.geo, t_gpst_j2000_s)
            .cloned()
    }

    fn nequick_g_arithmetic(&self) -> crate::ionex::NequickGArithmetic {
        EphemerisSource::nequick_g_arithmetic(&self.borrowed())
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(crate::astro::time::TimeScale::Gpst)
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        EphemerisSource::position_clock_at_j2000_s(&self.borrowed(), sat, t_j2000_s)
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClock>>> {
        EphemerisSource::try_position_clock_at_j2000_s(&self.borrowed(), sat, t_j2000_s)
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        EphemerisSource::single_frequency_group_delay_s(&self.borrowed(), sat, t_j2000_s)
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        EphemerisSource::position_clock_group_delay_at_j2000_s(&self.borrowed(), sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        EphemerisSource::try_position_clock_group_delay_at_j2000_s(&self.borrowed(), sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        EphemerisSource::try_position_clock_group_delay_selected_at_j2000_s(
            &self.borrowed(),
            sat,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        EphemerisSource::try_position_clock_group_delay_selected_at_exact_epoch(
            &self.borrowed(),
            sat,
            epoch,
            selection_j2000_s,
        )
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> crate::Result<Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>>
    {
        EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
            &self.borrowed(),
            sat,
            epoch,
            selection_epoch,
        )
    }

    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        EphemerisSource::try_transmit_epoch_clock_s(
            &self.borrowed(),
            sat,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        EphemerisSource::ephemeris_variance_m2(&self.borrowed(), sat, t_j2000_s, selection_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> f64 {
        EphemerisSource::ephemeris_variance_at_epoch_query(
            &self.borrowed(),
            sat,
            state_epoch,
            selection_epoch,
        )
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        EphemerisSource::try_transmit_epoch_clock_at_exact_epoch(
            &self.borrowed(),
            sat,
            epoch,
            selection_j2000_s,
        )
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
            &self.borrowed(),
            sat,
            epoch,
            selection_epoch,
        )
    }
}

impl ObservableEphemerisSource for SbasCorrectedEphemerisOwned {
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(crate::astro::time::TimeScale::Gpst)
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        EphemerisSource::extrapolates_at_j2000_s(self.broadcast.as_ref(), sat, t_j2000_s)
    }

    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        ObservableEphemerisSource::observable_state_at_j2000_s(&self.borrowed(), sat, t_j2000_s)
    }

    fn try_observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<ObservableState>, ObservablesError> {
        ObservableEphemerisSource::try_observable_state_at_j2000_s(&self.borrowed(), sat, t_j2000_s)
    }

    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        self.borrowed().velocity_at_j2000_s(sat, t_j2000_s)
    }

    fn clock_includes_relativity(&self) -> bool {
        self.borrowed().clock_includes_relativity()
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        self.borrowed()
            .single_frequency_group_delay_s(sat, t_j2000_s)
    }

    fn observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<(ObservableState, Option<f64>), ObservablesError> {
        ObservableEphemerisSource::observable_state_group_delay_at_j2000_s(
            &self.borrowed(),
            sat,
            t_j2000_s,
        )
    }

    fn try_observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<(ObservableState, Option<f64>)>, ObservablesError>
    {
        self.borrowed()
            .try_observable_state_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    fn try_observable_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<Option<f64>>, ObservablesError> {
        self.borrowed()
            .try_observable_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn try_observable_state_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<(ObservableState, Option<f64>)>, ObservablesError>
    {
        self.borrowed()
            .try_observable_state_group_delay_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn velocity_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        self.borrowed()
            .velocity_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
    ) -> Result<[f64; 3], ObservablesError> {
        self.borrowed()
            .velocity_selected_at_epoch_query(sat, epoch, selection_j2000_s)
    }

    fn velocity_selected_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Result<[f64; 3], ObservablesError> {
        self.borrowed().velocity_selected_for_code_at_epoch_query(
            sat,
            epoch,
            selection_j2000_s,
            code,
        )
    }
}

impl IssueAwareBroadcast for crate::rinex_nav::BroadcastStore {
    fn state_by_iode_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        crate::rinex_nav::BroadcastStore::state_by_iode_at(self, sat, iode, t_j2000_s)
    }

    fn state_group_delay_by_iode_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        crate::rinex_nav::BroadcastStore::state_group_delay_by_iode_at(self, sat, iode, t_j2000_s)
    }

    fn velocity_by_iode_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        self.iode_record_velocity(sat, iode, t_j2000_s)
    }

    fn broadcast_velocity_at(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<[f64; 3]> {
        self.selected_record_velocity(sat, t_j2000_s)
    }

    fn state_group_delay_by_iode_selected_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        crate::rinex_nav::BroadcastStore::state_group_delay_by_iode_selected_at(
            self,
            sat,
            iode,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn state_group_delay_by_iode_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        crate::rinex_nav::BroadcastStore::state_group_delay_by_iode_selected_at_epoch_query(
            self,
            sat,
            iode,
            epoch,
            selection_epoch,
        )
    }

    fn velocity_by_iode_selected_at(
        &self,
        sat: GnssSatelliteId,
        iode: u8,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        self.iode_record_velocity_at(sat, iode, t_j2000_s, selection_j2000_s)
    }

    fn broadcast_velocity_selected_at(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<[f64; 3]> {
        self.selected_record_velocity_at(sat, t_j2000_s, selection_j2000_s)
    }

    fn record_velocity_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        iode: Option<u8>,
        epoch: &ExactEpochQuery,
        selection: &ExactEpochQuery,
    ) -> Result<[f64; 3], ObservablesError> {
        self.record_velocity_at_query(sat, iode, epoch, selection)
            .ok_or(ObservablesError::NoEphemeris)
            .and_then(validated_velocity)
    }

    fn record_velocity_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        iode: Option<u8>,
        epoch: &ExactEpochQuery,
        selection: &ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> Result<[f64; 3], ObservablesError> {
        self.record_velocity_for_code_at_query(sat, iode, epoch, selection, code)
            .ok_or(ObservablesError::NoEphemeris)
            .and_then(validated_velocity)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::astro::time::model::{GnssWeekTow, TimeScale};
    use crate::astro::time::Validated;
    use crate::ionex::NequickGArithmetic;
    use crate::sbas::message::{
        SbasBlock, SbasDoNotUse, SbasFastCorrections, SbasGeoNav, SbasIgpDelay, SbasIgpMask,
        SbasIonoDelays, SbasMessage, SbasPrnMask, SbasWireForm, SpareBits,
    };
    use crate::sbas::store::{sbas_prn_to_sat, SbasLongTermCorrection};
    use crate::spp::PositionClock;

    struct StaticBroadcast {
        sat: GnssSatelliteId,
        state: ([f64; 3], f64),
        iode: u8,
    }

    impl EphemerisSource for StaticBroadcast {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            (sat == self.sat).then_some(self.state)
        }

        fn nequick_g_arithmetic(&self) -> NequickGArithmetic {
            NequickGArithmetic::Fast
        }
    }

    impl IssueAwareBroadcast for StaticBroadcast {
        fn state_by_iode_at(
            &self,
            sat: GnssSatelliteId,
            iode: u8,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            (iode == self.iode)
                .then(|| self.position_clock_at_j2000_s(sat, t_j2000_s))
                .flatten()
        }

        fn velocity_by_iode_at(
            &self,
            sat: GnssSatelliteId,
            iode: u8,
            t_j2000_s: f64,
        ) -> Option<[f64; 3]> {
            self.state_by_iode_at(sat, iode, t_j2000_s)?;
            Some([4000.0, 0.0, 0.0])
        }
    }

    fn epoch(tow_s: f64) -> GnssWeekTow {
        GnssWeekTow::new(TimeScale::Gpst, 2400, tow_s).expect("valid epoch")
    }

    #[test]
    fn nequick_g_arithmetic_is_that_of_the_broadcast_source() {
        let geo = sbas_prn_to_sat(120).unwrap();
        let broadcast = StaticBroadcast {
            sat: geo,
            state: ([1.0, 2.0, 3.0], 4.0),
            iode: 7,
        };
        let store = SbasCorrectionStore::new();
        let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        assert_eq!(source.nequick_g_arithmetic(), NequickGArithmetic::Fast);
        let owned = SbasCorrectedEphemerisOwned::new(Arc::new(broadcast), Arc::new(store), geo);
        assert_eq!(owned.nequick_g_arithmetic(), NequickGArithmetic::Fast);
    }

    #[test]
    fn mixed_mode_falls_back_to_broadcast_without_complete_correction() {
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid GPS PRN");
        let geo = sbas_prn_to_sat(120).unwrap();
        let broadcast = StaticBroadcast {
            sat,
            state: ([1.0, 2.0, 3.0], 4.0),
            iode: 7,
        };
        let store = SbasCorrectionStore::new();
        let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        assert_eq!(
            source.position_clock_at_j2000_s(sat, 0.0),
            Some(([1.0, 2.0, 3.0], 4.0))
        );
        assert_eq!(
            source
                .with_mode(SbasSolveMode::SbasOnly)
                .position_clock_at_j2000_s(sat, 0.0),
            None
        );
    }

    #[test]
    fn estvel_sbas_fallback_keeps_the_transmission_epoch() {
        let nav = crate::rinex_nav::BroadcastStore::from_nav(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ssr/BRDC00WRD_S_20261820000_G30_G31.rnx"
        )))
        .unwrap();
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 31).unwrap();
        let geo = sbas_prn_to_sat(120).unwrap();
        let store = SbasCorrectionStore::new();
        let t = 836_222_400.0;
        let tx = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t)
            .unwrap()
            .checked_sub_binary_seconds(0.071_234_567)
            .unwrap();
        let velocity = |source: &dyn ObservableEphemerisSource| {
            source
                .velocity_selected_at_epoch_query(sat, &tx, t)
                .unwrap()
                .map(f64::to_bits)
        };
        // Regression lock. SBAS retains the selected broadcast velocity bits.
        let expected = velocity(&nav);
        assert_eq!(
            velocity(&SbasCorrectedEphemeris::new(&nav, &store, geo)),
            expected
        );
        let owned = SbasCorrectedEphemerisOwned::new(Arc::new(nav), Arc::new(store), geo);
        assert_eq!(velocity(&owned), expected);
    }

    #[test]
    fn estvel_sbas_differences_geo_positions_in_seph2pos_order() {
        #[derive(serde::Deserialize)]
        struct Fixture {
            gps_week: u32,
            tow_s: f64,
            prn: u16,
            offset_bits: String,
            light_time_bits: String,
            message: [u8; 29],
            velocity_bits: [String; 3],
        }

        // RTKLIB demo5 sbsupdatecorr and ephpos on the same type 9 message and query.
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../tests/fixtures/rtk/rtklib_ephpos_sbas_geo_cancellation.json"
        ))
        .unwrap();
        let bits = |hex: &str| u64::from_str_radix(hex, 16).unwrap();
        let geo = sbas_prn_to_sat(fixture.prn).unwrap();
        let broadcast = crate::rinex_nav::BroadcastStore::new(vec![]).unwrap();
        let mut store = SbasCorrectionStore::new();
        let block = SbasBlock::decode(&fixture.message, SbasWireForm::Body226).unwrap();
        let received = GnssWeekTow::new(TimeScale::Gpst, fixture.gps_week, fixture.tow_s).unwrap();
        store.ingest(&block.message, geo, received).unwrap();
        let t0 = store.geo_nav(geo).unwrap().t0_j2000_s;
        let tx = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t0)
            .unwrap()
            .checked_add_binary_seconds(f64::from_bits(bits(&fixture.offset_bits)))
            .unwrap();
        let rx = tx.j2000_seconds() + f64::from_bits(bits(&fixture.light_time_bits));
        let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        let velocity = source
            .velocity_selected_at_epoch_query(geo, &tx, rx)
            .unwrap();
        assert_eq!(
            velocity.map(f64::to_bits),
            fixture.velocity_bits.map(|s| bits(&s))
        );
    }

    #[test]
    fn estvel_sbas_uses_backward_sample_at_iode_coverage_end() {
        const END_S: f64 = 836_222_400.0;
        const IODE: u8 = 9;

        struct PositionOnly(GnssSatelliteId);

        impl EphemerisSource for PositionOnly {
            fn position_clock_at_j2000_s(
                &self,
                sat: GnssSatelliteId,
                t: f64,
            ) -> Option<([f64; 3], f64)> {
                (sat == self.0).then_some(([20_000_000.0 + 4000.0 * (t - END_S), 0.0, 0.0], 0.0))
            }
        }

        impl IssueAwareBroadcast for PositionOnly {
            fn state_by_iode_at(
                &self,
                sat: GnssSatelliteId,
                iode: u8,
                t: f64,
            ) -> Option<([f64; 3], f64)> {
                if iode == IODE && t <= END_S {
                    self.position_clock_at_j2000_s(sat, t)
                } else {
                    None
                }
            }
        }

        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let geo = sbas_prn_to_sat(120).unwrap();
        let broadcast = PositionOnly(sat);
        let mut store = SbasCorrectionStore::new().allow_partial(true);
        let correction_epoch = END_S - 1800.0;
        store.insert_long_term_for_test(
            geo,
            sat,
            SbasLongTermCorrection {
                iode: IODE,
                delta_ecef_m: [0.0; 3],
                delta_ecef_rate_m_s: [0.0; 3],
                delta_af0_s: 0.0,
                delta_af1_s_s: 0.0,
                t0_j2000_s: correction_epoch,
            },
            correction_epoch,
        );
        let tx = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(END_S).unwrap();
        let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        let velocity = source
            .velocity_selected_at_epoch_query(sat, &tx, END_S + 0.07)
            .unwrap();
        // Regression lock. The linear record remains available before the endpoint.
        assert_eq!(
            velocity.map(f64::to_bits),
            [4000.0_f64, 0.0, 0.0].map(f64::to_bits)
        );
    }

    #[test]
    fn estvel_sbas_uses_backward_sample_after_epoch_out_of_range() {
        const END_S: f64 = 836_222_400.0;

        struct PositionOnly(GnssSatelliteId);

        impl EphemerisSource for PositionOnly {
            fn position_clock_at_j2000_s(
                &self,
                sat: GnssSatelliteId,
                t: f64,
            ) -> Option<([f64; 3], f64)> {
                (sat == self.0 && t <= END_S)
                    .then_some(([20_000_000.0 + 4000.0 * (t - END_S), 0.0, 0.0], 0.0))
            }

            fn try_position_clock_at_j2000_s(
                &self,
                sat: GnssSatelliteId,
                t: f64,
            ) -> Result<Option<Validated<PositionClock>>, crate::Error> {
                if sat == self.0 && t > END_S {
                    return Err(crate::Error::EpochOutOfRange);
                }
                Ok(self.position_clock_at_j2000_s(sat, t).map(Validated::ok))
            }
        }

        impl IssueAwareBroadcast for PositionOnly {
            fn state_by_iode_at(
                &self,
                _sat: GnssSatelliteId,
                _iode: u8,
                _t: f64,
            ) -> Option<([f64; 3], f64)> {
                None
            }
        }

        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let geo = sbas_prn_to_sat(120).unwrap();
        let broadcast = PositionOnly(sat);
        let store = SbasCorrectionStore::new();
        let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        let tx = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(END_S).unwrap();
        let velocity = source
            .velocity_selected_at_epoch_query(sat, &tx, END_S + 0.07)
            .unwrap();
        // Regression lock for one-sided sampling of a scalar position source.
        assert_eq!(
            velocity.map(f64::to_bits),
            [4000.0_f64, 0.0, 0.0].map(f64::to_bits)
        );
    }

    /// With no correction, the mixed-mode source returns the broadcast state, and its
    /// velocity is RTKLIB `ephpos`'s for that record: the positions at `tk` and `tk` + 1 ms,
    /// the step added to the reduced time. Added to the 2026 J2000 epoch instead, the step
    /// would not even be 1 ms.
    #[test]
    fn catch_all_velocity_is_the_broadcast_record_ephpos_velocity() {
        let nav = crate::rinex_nav::BroadcastStore::from_nav(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ssr/BRDC00WRD_S_20261820000_G30_G31.rnx"
        )))
        .expect("parse NAV fixture");
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 31).expect("valid GPS PRN");
        let geo = sbas_prn_to_sat(120).unwrap();
        let store = SbasCorrectionStore::new();
        let source = SbasCorrectedEphemeris::new(&nav, &store, geo);
        let t = 836_222_417.0;
        assert_ne!((t + 1.0e-3) - t, 1.0e-3, "the absolute step is inexact");

        let velocity = source
            .velocity_at_j2000_s(sat, t)
            .expect("the source defines its velocity")
            .expect("broadcast velocity");
        let record = nav.select_record_at(sat, t).expect("broadcast record");
        let sow = (t + crate::constants::GPS_EPOCH_TO_J2000_S)
            .rem_euclid(crate::constants::SECONDS_PER_WEEK);
        let tk = sow - record.elements.toe_sow;
        let position = |tk_s: f64| {
            crate::broadcast::satellite_position_ecef_at_tk_unchecked(
                &record.elements,
                &record.constants(),
                tk_s,
                false,
            )
            .position()
            .expect("finite position")
            .as_array()
        };
        let (start, end) = (position(tk), position(tk + 1.0e-3));
        for axis in 0..3 {
            let expected = (end[axis] - start[axis]) / 1.0e-3;
            assert_eq!(velocity[axis].to_bits(), expected.to_bits(), "axis {axis}");
        }
    }

    #[test]
    fn withdrawn_satellite_returns_no_state() {
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid GPS PRN");
        let geo = sbas_prn_to_sat(120).unwrap();
        let mut store = SbasCorrectionStore::new();
        let mut mask = [false; 210];
        mask[0] = true;
        store
            .ingest(
                &SbasMessage::PrnMask(SbasPrnMask {
                    preamble: 0x53,
                    iodp: 1,
                    mask,
                    reserved: SpareBits::new(),
                }),
                geo,
                epoch(10.0),
            )
            .unwrap();
        let mut udrei = [0u8; 13];
        udrei[0] = 15;
        store
            .ingest(
                &SbasMessage::FastCorrections(SbasFastCorrections {
                    preamble: 0x53,
                    message_type: 2,
                    iodf: 1,
                    iodp: 1,
                    prc: [0; 13],
                    udrei,
                    reserved: SpareBits::new(),
                }),
                geo,
                epoch(20.0),
            )
            .unwrap();
        let broadcast = StaticBroadcast {
            sat,
            state: ([1.0, 2.0, 3.0], 4.0),
            iode: 7,
        };
        let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        assert_eq!(source.position_clock_at_j2000_s(sat, 0.0), None);
    }

    /// A satellite a PRN mask under a new IODP leaves out has no correction and is
    /// not withdrawn, as RTKLIB `sbssatcorr` finds no slot for it, so it takes its
    /// broadcast state under [`SbasSolveMode::MixedAugmentation`] and none under
    /// [`SbasSolveMode::SbasOnly`], like any satellite without a correction,
    /// whether its last fast correction withdrew it or not. Before that mask the
    /// same corrections give the corrected state, or no state when withdrawn.
    #[test]
    fn a_satellite_the_active_prn_mask_leaves_out_follows_the_mode() {
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid GPS PRN");
        let geo = sbas_prn_to_sat(120).unwrap();
        let broadcast = StaticBroadcast {
            sat,
            state: ([1.0, 2.0, 3.0], 4.0),
            iode: 9,
        };
        let prn_mask = |iodp, position: usize| {
            let mut mask = [false; 210];
            mask[position] = true;
            SbasMessage::PrnMask(SbasPrnMask {
                preamble: 0x53,
                iodp,
                mask,
                reserved: SpareBits::new(),
            })
        };
        for udrei0 in [0, 15] {
            let mut store = SbasCorrectionStore::new().allow_partial(true);
            store.ingest(&prn_mask(1, 0), geo, epoch(10.0)).unwrap();
            let mut prc = [0i16; 13];
            prc[0] = 8;
            let mut udrei = [0u8; 13];
            udrei[0] = udrei0;
            store
                .ingest(
                    &SbasMessage::FastCorrections(SbasFastCorrections {
                        preamble: 0x53,
                        message_type: 2,
                        iodf: 1,
                        iodp: 1,
                        prc,
                        udrei,
                        reserved: SpareBits::new(),
                    }),
                    geo,
                    epoch(20.0),
                )
                .unwrap();
            store.insert_long_term_for_test(
                geo,
                sat,
                SbasLongTermCorrection {
                    iode: 9,
                    delta_ecef_m: [10.0, 20.0, 30.0],
                    delta_ecef_rate_m_s: [0.0; 3],
                    delta_af0_s: 0.5,
                    delta_af1_s_s: 0.0,
                    t0_j2000_s: epoch_to_j2000_s_for_test(epoch(20.0)),
                },
                epoch_to_j2000_s_for_test(epoch(20.0)),
            );
            let t = epoch_to_j2000_s_for_test(epoch(26.0));
            let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
            let corrected =
                (udrei0 == 0).then_some(([11.0, 22.0, 33.0], 4.0 + (0.5 + 1.0 / C_M_S)));
            assert_eq!(source.position_clock_at_j2000_s(sat, t), corrected);

            store.ingest(&prn_mask(2, 1), geo, epoch(25.0)).unwrap();
            let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
            assert_eq!(
                source.position_clock_at_j2000_s(sat, t),
                Some(([1.0, 2.0, 3.0], 4.0)),
                "UDREI {udrei0}"
            );
            assert_eq!(
                source
                    .with_mode(SbasSolveMode::SbasOnly)
                    .position_clock_at_j2000_s(sat, t),
                None,
                "UDREI {udrei0}"
            );
        }
    }

    #[test]
    fn complete_correction_adds_position_and_clock_terms() {
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid GPS PRN");
        let geo = sbas_prn_to_sat(120).unwrap();
        let broadcast = StaticBroadcast {
            sat,
            state: ([1.0, 2.0, 3.0], 4.0),
            iode: 9,
        };
        let mut store = SbasCorrectionStore::new();
        let mut mask = [false; 210];
        mask[0] = true;
        store
            .ingest(
                &SbasMessage::PrnMask(SbasPrnMask {
                    preamble: 0x53,
                    iodp: 1,
                    mask,
                    reserved: SpareBits::new(),
                }),
                geo,
                epoch(10.0),
            )
            .unwrap();
        let mut prc = [0i16; 13];
        prc[0] = 8;
        store
            .ingest(
                &SbasMessage::FastCorrections(SbasFastCorrections {
                    preamble: 0x53,
                    message_type: 2,
                    iodf: 1,
                    iodp: 1,
                    prc,
                    udrei: [0; 13],
                    reserved: SpareBits::new(),
                }),
                geo,
                epoch(20.0),
            )
            .unwrap();
        store.insert_long_term_for_test(
            geo,
            sat,
            SbasLongTermCorrection {
                iode: 9,
                delta_ecef_m: [10.0, 20.0, 30.0],
                delta_ecef_rate_m_s: [1.0, 0.0, 0.0],
                delta_af0_s: 0.5,
                delta_af1_s_s: 0.0,
                t0_j2000_s: epoch_to_j2000_s_for_test(epoch(20.0)),
            },
            epoch_to_j2000_s_for_test(epoch(20.0)),
        );
        let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        let t = epoch_to_j2000_s_for_test(epoch(21.0));
        let (pos, clock) = source.position_clock_at_j2000_s(sat, t).unwrap();
        assert_eq!(pos, [12.0, 22.0, 33.0]);
        assert!((clock - (4.5 + 1.0 / C_M_S)).abs() < 1.0e-15);
        let tx = crate::astro::time::ExactEpoch::from_binary_j2000_seconds(t).unwrap();
        let velocity = source
            .velocity_selected_at_epoch_query(sat, &tx, t + 0.07)
            .unwrap();
        // Regression lock. SBAS retains the velocity of the IODE-selected record.
        assert_eq!(
            velocity.map(f64::to_bits),
            [4000.0_f64, 0.0, 0.0].map(f64::to_bits)
        );
    }

    #[test]
    fn fresh_mt0_withholds_iono_grid_from_corrected_source() {
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid GPS PRN");
        let geo = sbas_prn_to_sat(120).unwrap();
        let broadcast = StaticBroadcast {
            sat,
            state: ([1.0, 2.0, 3.0], 4.0),
            iode: 7,
        };
        let mut store = SbasCorrectionStore::new();
        let mut mask = [false; 201];
        mask[0] = true;
        store
            .ingest(
                &SbasMessage::IgpMask(SbasIgpMask {
                    preamble: 0x53,
                    band_number: 0,
                    iodi: 1,
                    mask,
                    reserved: SpareBits(vec![(0, 4), (0, 1)]),
                }),
                geo,
                epoch(1.0),
            )
            .unwrap();
        let mut entries: [SbasIgpDelay; 15] = core::array::from_fn(|_| SbasIgpDelay::default());
        entries[0] = SbasIgpDelay {
            vertical_delay: 8,
            givei: 0,
        };
        store
            .ingest(
                &SbasMessage::IonoDelays(SbasIonoDelays {
                    preamble: 0x53,
                    band_number: 0,
                    block_id: 0,
                    iodi: 1,
                    entries,
                    reserved: SpareBits(vec![(0, 7)]),
                }),
                geo,
                epoch(2.0),
            )
            .unwrap();
        let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        assert!(source.iono_grid().is_some());
        let grid_t = epoch_to_j2000_s_for_test(epoch(2.0));
        assert!(store.has_usable_iono_grid(geo, grid_t + 360.0));
        assert!(!store.has_usable_iono_grid(geo, f64::NAN));
        assert!(!store.has_usable_iono_grid(sbas_prn_to_sat(121).unwrap(), grid_t));
        // An expired grid is not handed to a solve, also where the correction is stated.
        assert!(!store.has_usable_iono_grid(geo, grid_t + 361.0));
        for (stated, held, expected) in [
            (None, false, false),
            (None, true, true),
            (Some(true), false, true),
        ] {
            let mut inputs = SolveInputs {
                t_rx_j2000_s: grid_t + 361.0,
                ..SolveInputs::default()
            };
            inputs.corrections.ionosphere = held;
            source.apply_ionosphere(&mut inputs, stated);
            assert!(inputs.sbas_iono.is_none());
            assert_eq!(inputs.corrections.ionosphere, expected);
        }
        for (stated, held, expected) in [
            (None, false, true),
            (Some(false), true, false),
            (Some(true), false, true),
        ] {
            let mut inputs = SolveInputs {
                t_rx_j2000_s: grid_t + 360.0,
                ..SolveInputs::default()
            };
            inputs.corrections.ionosphere = held;
            source.apply_ionosphere(&mut inputs, stated);
            assert_eq!(inputs.sbas_iono.as_ref(), source.iono_grid());
            assert_eq!(inputs.corrections.ionosphere, expected);
        }

        store
            .ingest(
                &SbasMessage::DoNotUse(SbasDoNotUse {
                    preamble: 0x53,
                    data: vec![0; 27],
                }),
                geo,
                epoch(3.0),
            )
            .unwrap();
        let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        assert!(source.iono_grid().is_none());
        assert!(!store.has_usable_iono_grid(geo, grid_t + 2.0));
        for held in [false, true] {
            let mut inputs = SolveInputs {
                t_rx_j2000_s: grid_t + 2.0,
                ..SolveInputs::default()
            };
            inputs.corrections.ionosphere = held;
            source.apply_ionosphere(&mut inputs, None);
            assert!(inputs.sbas_iono.is_none());
            assert_eq!(inputs.corrections.ionosphere, held);
        }
    }

    /// A GEO without a fresh fast correction has only its broadcast
    /// navigation state, which the mode decides on as for any other satellite,
    /// rather than that state with a zero fast correction added.
    #[test]
    fn geo_without_fast_correction_follows_the_mode() {
        let geo = sbas_prn_to_sat(120).unwrap();
        let other = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid GPS PRN");
        let broadcast = StaticBroadcast {
            sat: other,
            state: ([1.0, 2.0, 3.0], 4.0),
            iode: 7,
        };
        let mut store = SbasCorrectionStore::new();
        store
            .ingest(
                &SbasMessage::GeoNav(SbasGeoNav {
                    preamble: 0x9A,
                    time_of_day_s: 1,
                    ura: 3,
                    x_m: 100,
                    y_m: 200,
                    z_m: 300,
                    x_rate_m_s: 0,
                    y_rate_m_s: 0,
                    z_rate_m_s: 0,
                    x_accel_m_s2: 0,
                    y_accel_m_s2: 0,
                    z_accel_m_s2: 0,
                    a_gf0_s: 64,
                    a_gf1_s_s: 0,
                    reserved: SpareBits(vec![(0, 8)]),
                }),
                geo,
                epoch(16.0),
            )
            .unwrap();
        let t = epoch_to_j2000_s_for_test(epoch(16.0));
        let expected = store.geo_nav(geo).expect("GEO nav").state_at(t);
        let source = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        assert_eq!(source.position_clock_at_j2000_s(geo, t), Some(expected));
        // That state takes the variance RTKLIB `seph2pos` gives the message's URA
        // index 3: `var_uraeph`, 6.85 m squared.
        assert_eq!(store.geo_nav(geo).expect("GEO nav").ura_index, 3);
        assert_eq!(source.ephemeris_variance_m2(geo, t, t), 6.85 * 6.85);
        let sbas_only = source.with_mode(SbasSolveMode::SbasOnly);
        assert_eq!(sbas_only.ephemeris_variance_m2(geo, t, t), 0.0);
        assert_eq!(sbas_only.position_clock_at_j2000_s(geo, t), None);
        assert!(matches!(
            sbas_only.velocity_at_j2000_s(geo, t),
            Some(Err(ObservablesError::NoEphemeris))
        ));
    }

    fn epoch_to_j2000_s_for_test(epoch: GnssWeekTow) -> f64 {
        f64::from(epoch.week) * crate::constants::SECONDS_PER_WEEK + epoch.tow_s
            - crate::constants::GPS_EPOCH_TO_J2000_S
    }
}
