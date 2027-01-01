//! Broadcast ephemeris selection and placement for single-point positioning.
use super::EphemerisSource;
use crate::astro::time::{ExactEpoch, ExactEpochQuery, RtklibEpoch};
use crate::rinex_nav::{
    exact_selection_epoch, BroadcastSelectionError, BroadcastSelectionRequest, BroadcastStore,
    SelectionEpoch,
};
use crate::{Error, GnssSatelliteId, GnssSystem, Result as CoreResult};

impl EphemerisSource for BroadcastStore {
    /// The set [`BroadcastStore::iono_corrections_at`] gives for the epoch.
    fn beidou_klobuchar_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> Option<crate::ephemeris_types::KlobucharCoeffs> {
        self.broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s)
            .beidou
    }

    /// The sets [`BroadcastStore::iono_corrections_at`] gives for the epoch. A QZSS set
    /// is the latest one transmitted for its area, which the region code of a RINEX 4
    /// frame states; a header row states no area, and its set is not used.
    fn broadcast_ionosphere_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> crate::ephemeris_types::BroadcastIonosphere {
        self.ionosphere_sets_at(t_gpst_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
        code: crate::ephemeris_types::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        // Evaluate `code` on the single-frequency record selected by the
        // code-unaware 4.6.0 EphemerisSource methods, so a wrapper inheriting
        // the default code-aware methods can never mix orbit/clock from one
        // record with a group delay from another.
        let selected = self
            .select_broadcast_record(
                sat,
                SelectionEpoch::Exact(selection_epoch),
                BroadcastSelectionRequest::single_frequency(),
            )
            .ok()?;
        selected
            .delay_for_code_with_nominal(code, nominal_delay_s)
            .ok()
            .flatten()
    }

    fn try_spp_group_delay_for_state_s(
        &self,
        sat: GnssSatelliteId,
        _state_j2000_s: f64,
        _state_epoch: Option<&ExactEpochQuery>,
        selection_epoch: &ExactEpochQuery,
        code: crate::ephemeris_types::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> CoreResult<Option<f64>> {
        let selected = match self.select_broadcast_record(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        ) {
            Ok(selected) => selected,
            Err(BroadcastSelectionError::NoEphemeris) => {
                if sat.system == GnssSystem::BeiDou && self.beidou_spp_uses_nominal_delay(code) {
                    return Ok(code.group_delay(sat.system, nominal_delay_s));
                }
                return Ok(None);
            }
            Err(error) => return error.into_core_result(),
        };
        selected.delay_for_code_with_nominal(code, nominal_delay_s)
    }

    fn try_transmit_epoch_clock_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: crate::ephemeris_types::PseudorangeCode,
    ) -> CoreResult<Option<crate::astro::time::Validated<f64>>> {
        let (selected, _delay) = match self.select_broadcast_for_positioning(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let clock = selected.transmit_epoch_clock_at_epoch_query(epoch)?;
        Ok(Some(crate::astro::time::Validated::ok(clock)))
    }

    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: crate::ephemeris_types::PseudorangeCode,
    ) -> CoreResult<
        Option<crate::astro::time::Validated<crate::ephemeris_types::PositionClockGroupDelay>>,
    > {
        let (selected, delay) = match self.select_broadcast_for_positioning(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let Some((position, clock)) = selected.position_clock_at_epoch_query(sat, epoch)? else {
            return Ok(None);
        };
        Ok(Some(crate::astro::time::Validated::ok((
            position, clock, delay,
        ))))
    }

    fn try_position_clock_code_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        code: crate::ephemeris_types::PseudorangeCode,
    ) -> CoreResult<
        Option<crate::astro::time::Validated<crate::ephemeris_types::PositionClockGroupDelay>>,
    > {
        let Some(selection_epoch) = exact_selection_epoch(t_j2000_s) else {
            return Ok(None);
        };
        let (selected, delay) = match self.select_broadcast_for_positioning(
            sat,
            SelectionEpoch::Scalar(t_j2000_s, &selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let Some((position, clock)) = selected.position_clock_at_j2000_s(sat, t_j2000_s)? else {
            return Ok(None);
        };
        Ok(Some(crate::astro::time::Validated::ok((
            position, clock, delay,
        ))))
    }

    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        _state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: crate::ephemeris_types::PseudorangeCode,
    ) -> f64 {
        self.select_broadcast_record(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::for_code(code),
        )
        .map_or(0.0, |selected| selected.variance_m2())
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        self.beidou_spp_signals().0.frequency_hz()
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(crate::astro::time::TimeScale::Gpst)
    }

    fn supports_rtklib_broadcast_spp(&self) -> bool {
        true
    }

    fn rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
    ) -> Option<crate::ephemeris_types::RtklibPlacedSatellite> {
        self.try_rtklib_placed_satellite_for_code(
            sat,
            receive_epoch,
            pseudorange_m,
            crate::ephemeris_types::PseudorangeCode::SingleFrequency,
        )
        .ok()
        .flatten()
    }

    fn try_rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
    ) -> Result<Option<crate::ephemeris_types::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.try_rtklib_placed_satellite_for_code(
            sat,
            receive_epoch,
            pseudorange_m,
            crate::ephemeris_types::PseudorangeCode::SingleFrequency,
        )
    }

    fn try_rtklib_placed_satellite_for_code(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
        code: crate::ephemeris_types::PseudorangeCode,
    ) -> Result<Option<crate::ephemeris_types::RtklibPlacedSatellite>, crate::spp::SppError> {
        self.try_spp_satellite_for_code(sat, receive_epoch, pseudorange_m, true, code)
            .map(|opt| {
                opt.map(|satellite| crate::ephemeris_types::RtklibPlacedSatellite {
                    position_m: satellite.position,
                    clock_s: satellite.clock.bias_s,
                    used_fallback_clock: satellite.clock.used_fallback,
                    variance_m2: satellite.variance,
                    unhealthy: satellite.unhealthy,
                    code_delay_m: satellite.code_delay_m,
                    beidou_if_code_delay_m: satellite.beidou_if_code_delay_m,
                    carrier_hz: satellite.carrier_hz,
                })
            })
            .map_err(|error| match error {
                Error::MissingBroadcastGroupDelay(_) => crate::spp::SppError::InvalidInput {
                    field: "broadcast group delay for the selected code",
                    kind: crate::spp::SppInputErrorKind::Missing,
                },
                Error::Ut1OutsideCoverage(reason) => {
                    crate::spp::SppError::Ut1OutsideCoverage(reason)
                }
                _ => crate::spp::SppError::InvalidInput {
                    field: "broadcast ephemeris",
                    kind: crate::spp::SppInputErrorKind::OutOfRange,
                },
            })
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.position_clock_selected(sat, t_j2000_s, t_j2000_s)
    }

    /// The broadcast group delay of the record [`Self::position_clock_at_j2000_s`] uses:
    /// GPS, QZSS and NavIC TGD, Galileo BGD E5b/E1 for I/NAV and E5a/E1 for F/NAV, BeiDou
    /// TGD1, TGD less ISC L1C/A for CNAV, and `-ΔτN / (γ - 1)` for a GLONASS record that
    /// states `ΔτN`. `None` for SBAS and a GLONASS record without `ΔτN`.
    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        BroadcastStore::single_frequency_group_delay_s(self, sat, t_j2000_s)
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.try_state_with_nominal_group_delay_selected(sat, t_j2000_s, t_j2000_s)
            .ok()
            .flatten()
    }

    /// The one-evaluation read above, with no state for an invalid CNAV orbit.
    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::Result<
        Option<crate::astro::time::Validated<crate::ephemeris_types::PositionClockGroupDelay>>,
    > {
        Ok(self
            .try_state_with_nominal_group_delay_selected(sat, t_j2000_s, t_j2000_s)?
            .map(crate::astro::time::Validated::ok))
    }

    /// The record selected at `selection_j2000_s`, evaluated at `t_j2000_s`, as RTKLIB
    /// `satposs` selects it by the observation epoch.
    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<
        Option<crate::astro::time::Validated<crate::ephemeris_types::PositionClockGroupDelay>>,
    > {
        Ok(self
            .try_state_with_nominal_group_delay_selected(sat, t_j2000_s, selection_j2000_s)?
            .map(crate::astro::time::Validated::ok))
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> crate::Result<
        Option<crate::astro::time::Validated<crate::ephemeris_types::PositionClockGroupDelay>>,
    > {
        let selection_epoch =
            exact_selection_epoch(selection_j2000_s).ok_or(Error::EpochOutOfRange)?;
        self.try_position_clock_group_delay_selected_at_epoch_query(
            sat,
            &epoch.query(),
            &selection_epoch,
        )
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> crate::Result<
        Option<crate::astro::time::Validated<crate::ephemeris_types::PositionClockGroupDelay>>,
    > {
        let selected = match self.select_broadcast_record(
            sat,
            SelectionEpoch::Exact(selection_epoch),
            BroadcastSelectionRequest::single_frequency(),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        let delay = selected.nominal_single_frequency_delay_s()?;
        let Some((position, clock)) = selected.position_clock_at_epoch_query(sat, epoch)? else {
            return Ok(None);
        };
        Ok(Some(crate::astro::time::Validated::ok((
            position, clock, delay,
        ))))
    }

    /// [`BroadcastStore::transmit_epoch_clock_s`]: the clock polynomial alone, as RTKLIB
    /// `ephclk` reads it.
    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        let Some(selection_epoch) = exact_selection_epoch(selection_j2000_s) else {
            return Ok(None);
        };
        let (selected, _delay) = match self.select_broadcast_for_positioning(
            sat,
            SelectionEpoch::Scalar(selection_j2000_s, &selection_epoch),
            BroadcastSelectionRequest::single_frequency(),
        ) {
            Ok(selected) => selected,
            Err(error) => return error.into_core_result(),
        };
        Ok(selected
            .transmit_epoch_clock_at_j2000_s(sat, t_j2000_s)?
            .map(crate::astro::time::Validated::ok))
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        let selection_epoch =
            exact_selection_epoch(selection_j2000_s).ok_or(Error::EpochOutOfRange)?;
        self.try_transmit_epoch_clock_at_epoch_query(sat, &epoch.query(), &selection_epoch)
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> crate::Result<Option<crate::astro::time::Validated<f64>>> {
        self.try_transmit_epoch_clock_for_code_at_epoch_query(
            sat,
            epoch,
            selection_epoch,
            crate::ephemeris_types::PseudorangeCode::SingleFrequency,
        )
    }

    /// [`BroadcastStore::ephemeris_variance_m2`] of the record selected at
    /// `selection_j2000_s`, or `0.0` where no record is selected.
    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        _t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        BroadcastStore::ephemeris_variance_m2(self, sat, selection_j2000_s).unwrap_or(0.0)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> f64 {
        self.ephemeris_variance_for_code_at_epoch_query(
            sat,
            state_epoch,
            selection_epoch,
            crate::ephemeris_types::PseudorangeCode::SingleFrequency,
        )
    }
}
