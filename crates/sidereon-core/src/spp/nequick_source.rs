//! An ephemeris source with a chosen NeQuick-G arithmetic.

use super::source::EphemerisSource;
use crate::astro::time::{ExactEpoch, ExactEpochQuery, RtklibEpoch, Validated};
use crate::ephemeris_types::{
    BroadcastIonosphere, ClockRelativity, PositionClock, PositionClockGroupDelay,
    PositionOptionalClock, RtklibPlacedSatellite, RtklibPreciseState,
};
use crate::id::GnssSatelliteId;
use crate::ionex::NequickGArithmetic;
use crate::observables::{ObservableEphemerisSource, ObservableState, ObservablesError};
use crate::positioning::{RinexSppAssemblySource, RinexSppBroadcastCorrections};

/// An ephemeris source that answers as the wrapped one, except for the arithmetic
/// that a solve evaluates NeQuick-G with.
///
/// Every solve that takes an [`EphemerisSource`] accepts it:
///
/// ```
/// use sidereon_core::atmosphere::NequickGArithmetic;
/// use sidereon_core::positioning::{
///     solve, EphemerisSource, NequickGArithmeticSource, ReceiverSolution, SolveInputs, SppError,
/// };
///
/// fn solve_fast(
///     source: &dyn EphemerisSource,
///     inputs: &SolveInputs,
/// ) -> Result<ReceiverSolution, SppError> {
///     let source = NequickGArithmeticSource::new(source, NequickGArithmetic::Fast);
///     solve(&source, inputs, true)
/// }
/// ```
///
/// # Where the choice applies
///
/// NeQuick-G is evaluated where the inputs supply Galileo coefficients, correct the
/// ionosphere and bind no augmentation grid: in the single-point solves
/// ([`solve`](super::solve) and its variants with a policy, an exact epoch, placement
/// codes, a solver, a fallback or a batch), in
/// [`solve_with_doppler_velocity`](super::solve_with_doppler_velocity), in
/// [`fde_spp`](crate::quality::fde_spp), in
/// [`solve_static`](crate::static_positioning::solve_static) and in the RINEX solves.
/// For these, [`GalileoIonosphereModel::NequickGFast`](super::GalileoIonosphereModel::NequickGFast)
/// makes the same choice in the options. [`solve_broadcast`](super::solve_broadcast)
/// takes the broadcast store itself and is exact.
///
/// The differential solve [`dgnss::solve_position`](crate::dgnss::solve_position)
/// corrects no atmosphere, tightly coupled fusion takes the ionosphere delay of each
/// observation from the caller, and loosely coupled fusion takes finished positions.
/// These do not evaluate NeQuick-G.
#[derive(Debug, Clone, Copy)]
pub struct NequickGArithmeticSource<'a, S: ?Sized> {
    source: &'a S,
    arithmetic: NequickGArithmetic,
    ionosphere: Option<BroadcastIonosphere>,
}

impl<'a, S: ?Sized> NequickGArithmeticSource<'a, S> {
    /// `source` with `arithmetic` for NeQuick-G.
    #[must_use]
    pub const fn new(source: &'a S, arithmetic: NequickGArithmetic) -> Self {
        Self {
            source,
            arithmetic,
            ionosphere: None,
        }
    }

    /// Solves take the ionosphere coefficients `sets` instead of those of the source, at
    /// every epoch, where their inputs state none. RINEX and RTCM assembly puts them in
    /// the inputs. A stated set also goes before the SBAS ionosphere grid of the source.
    ///
    /// These are the coefficients of a product the source does not hold, or the QZSS and
    /// NavIC sets, which [`SolveInputs`](super::SolveInputs) has no field for: without
    /// them, these satellites take the GPS set.
    #[must_use]
    pub const fn with_broadcast_ionosphere(mut self, sets: BroadcastIonosphere) -> Self {
        self.ionosphere = Some(sets);
        self
    }

    /// Whether [`Self::with_broadcast_ionosphere`] stated a set, which goes before the
    /// SBAS grid of the source.
    fn states_ionosphere(&self) -> bool {
        self.ionosphere.is_some_and(|sets| sets.states_any())
    }

    /// Put the stated ionosphere coefficients in `corrections`.
    fn put_ionosphere(&self, corrections: &mut RinexSppBroadcastCorrections) {
        if let Some(sets) = self.ionosphere {
            corrections.klobuchar = sets.gps.unwrap_or(super::KlobucharCoeffs::UNSTATED);
            corrections.beidou_klobuchar = sets.beidou;
            corrections.galileo_nequick = sets.galileo;
        }
    }

    /// The wrapped source.
    #[must_use]
    pub const fn source(&self) -> &'a S {
        self.source
    }
}

impl<S: EphemerisSource + ?Sized> EphemerisSource for NequickGArithmeticSource<'_, S> {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        EphemerisSource::extrapolates_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        EphemerisSource::position_clock_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        EphemerisSource::try_position_clock_group_delay_selected_at_exact_epoch(
            self.source,
            sat,
            epoch,
            selection_j2000_s,
        )
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        EphemerisSource::try_transmit_epoch_clock_at_exact_epoch(
            self.source,
            sat,
            epoch,
            selection_j2000_s,
        )
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
            self.source,
            sat,
            epoch,
            selection_epoch,
        )
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
            self.source,
            sat,
            epoch,
            selection_epoch,
        )
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        EphemerisSource::single_frequency_group_delay_s(self.source, sat, t_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        EphemerisSource::beidou_spp_group_delay_s(
            self.source,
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
        state_epoch: Option<&ExactEpochQuery>,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        EphemerisSource::beidou_spp_group_delay_for_state_s(
            self.source,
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
        EphemerisSource::try_spp_group_delay_for_state_s(
            self.source,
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
        EphemerisSource::try_transmit_epoch_clock_for_code_at_epoch_query(
            self.source,
            sat,
            epoch,
            selection_epoch,
            code,
        )
    }

    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        EphemerisSource::try_position_clock_code_delay_selected_at_epoch_query(
            self.source,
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
        code: super::PseudorangeCode,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        EphemerisSource::try_position_clock_code_delay_at_j2000_s(self.source, sat, t_j2000_s, code)
    }

    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
        code: super::PseudorangeCode,
    ) -> f64 {
        EphemerisSource::ephemeris_variance_for_code_at_epoch_query(
            self.source,
            sat,
            state_epoch,
            selection_epoch,
            code,
        )
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        EphemerisSource::beidou_spp_carrier_hz(self.source)
    }

    fn beidou_klobuchar_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> Option<crate::spp::KlobucharCoeffs> {
        match self.ionosphere {
            Some(sets) => sets.beidou,
            None => EphemerisSource::beidou_klobuchar_at_gpst_j2000_s(self.source, t_gpst_j2000_s),
        }
    }

    fn broadcast_ionosphere_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> crate::spp::BroadcastIonosphere {
        self.ionosphere.unwrap_or_else(|| {
            EphemerisSource::broadcast_ionosphere_at_gpst_j2000_s(self.source, t_gpst_j2000_s)
        })
    }

    fn sbas_iono_grid_at_gpst_j2000_s(
        &self,
        t_gpst_j2000_s: f64,
    ) -> Option<crate::sbas::SbasIonoGrid> {
        if self.states_ionosphere() {
            return None;
        }
        EphemerisSource::sbas_iono_grid_at_gpst_j2000_s(self.source, t_gpst_j2000_s)
    }

    fn nequick_g_arithmetic(&self) -> NequickGArithmetic {
        self.arithmetic
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        EphemerisSource::clock_relativity_s(self.source, sat, t_j2000_s)
    }

    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        EphemerisSource::clock_relativity_for_state_s(self.source, sat, t_j2000_s, position_m)
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        EphemerisSource::clock_relativity_for_state_at_epoch_query(
            self.source,
            sat,
            epoch,
            position_m,
        )
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        EphemerisSource::position_clock_group_delay_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClock>>, crate::Error> {
        EphemerisSource::try_position_clock_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        EphemerisSource::try_position_clock_group_delay_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        EphemerisSource::try_position_clock_group_delay_selected_at_j2000_s(
            self.source,
            sat,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionOptionalClock>>, crate::Error> {
        EphemerisSource::try_position_optional_clock_selected_at_j2000_s(
            self.source,
            sat,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        EphemerisSource::try_transmit_epoch_clock_s(self.source, sat, t_j2000_s, selection_j2000_s)
    }

    fn ssr_correction_source(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        EphemerisSource::ssr_correction_source(self.source)
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        EphemerisSource::query_time_scale(self.source)
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        EphemerisSource::ephemeris_variance_m2(self.source, sat, t_j2000_s, selection_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> f64 {
        EphemerisSource::ephemeris_variance_at_epoch_query(
            self.source,
            sat,
            state_epoch,
            selection_epoch,
        )
    }

    fn supports_rtklib_broadcast_spp(&self) -> bool {
        EphemerisSource::supports_rtklib_broadcast_spp(self.source)
    }

    fn supports_rtklib_precise_state(&self) -> bool {
        EphemerisSource::supports_rtklib_precise_state(self.source)
    }

    fn rtklib_precise_state(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Result<Option<RtklibPreciseState>, super::SppError> {
        EphemerisSource::rtklib_precise_state(self.source, sat, epoch)
    }

    fn supports_rtklib_precise_spp(&self) -> bool {
        EphemerisSource::supports_rtklib_precise_spp(self.source)
    }

    fn rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
    ) -> Option<RtklibPlacedSatellite> {
        EphemerisSource::rtklib_placed_satellite(self.source, sat, receive_epoch, pseudorange_m)
    }

    fn try_rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
    ) -> Result<Option<RtklibPlacedSatellite>, super::SppError> {
        EphemerisSource::try_rtklib_placed_satellite(self.source, sat, receive_epoch, pseudorange_m)
    }

    fn try_rtklib_placed_satellite_for_code(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
        code: super::PseudorangeCode,
    ) -> Result<Option<RtklibPlacedSatellite>, super::SppError> {
        EphemerisSource::try_rtklib_placed_satellite_for_code(
            self.source,
            sat,
            receive_epoch,
            pseudorange_m,
            code,
        )
    }
}

impl<S: ObservableEphemerisSource + ?Sized> ObservableEphemerisSource
    for NequickGArithmeticSource<'_, S>
{
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        ObservableEphemerisSource::observable_time_scale(self.source)
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        ObservableEphemerisSource::extrapolates_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn allows_extrapolation(&self) -> bool {
        ObservableEphemerisSource::allows_extrapolation(self.source)
    }

    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        ObservableEphemerisSource::observable_state_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn try_observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<ObservableState>, ObservablesError> {
        ObservableEphemerisSource::try_observable_state_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn ssr_corrections(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        ObservableEphemerisSource::ssr_corrections(self.source)
    }

    fn clock_includes_relativity(&self) -> bool {
        ObservableEphemerisSource::clock_includes_relativity(self.source)
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        ObservableEphemerisSource::single_frequency_group_delay_s(self.source, sat, t_j2000_s)
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> super::ClockRelativity {
        ObservableEphemerisSource::clock_relativity_s(self.source, sat, t_j2000_s)
    }

    fn observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<(ObservableState, Option<f64>), ObservablesError> {
        ObservableEphemerisSource::observable_state_group_delay_at_j2000_s(
            self.source,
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
        ObservableEphemerisSource::try_observable_state_group_delay_at_j2000_s(
            self.source,
            sat,
            t_j2000_s,
        )
    }

    fn try_observable_state_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<(ObservableState, Option<f64>)>, ObservablesError>
    {
        ObservableEphemerisSource::try_observable_state_group_delay_selected_at_j2000_s(
            self.source,
            sat,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn velocity_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        ObservableEphemerisSource::velocity_selected_at_j2000_s(
            self.source,
            sat,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
    ) -> Result<[f64; 3], ObservablesError> {
        ObservableEphemerisSource::velocity_selected_at_epoch_query(
            self.source,
            sat,
            epoch,
            selection_j2000_s,
        )
    }

    fn velocity_selected_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
        code: super::PseudorangeCode,
    ) -> Result<[f64; 3], ObservablesError> {
        ObservableEphemerisSource::velocity_selected_for_code_at_epoch_query(
            self.source,
            sat,
            epoch,
            selection_j2000_s,
            code,
        )
    }

    fn try_observable_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<Option<f64>>, ObservablesError> {
        ObservableEphemerisSource::try_observable_transmit_epoch_clock_s(
            self.source,
            sat,
            t_j2000_s,
            selection_j2000_s,
        )
    }

    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        ObservableEphemerisSource::velocity_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn observable_states_at_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epochs_j2000_s: &[f64],
    ) -> Result<crate::observables::ObservableStateBatch, ObservablesError> {
        ObservableEphemerisSource::observable_states_at_j2000_s(
            self.source,
            satellites,
            epochs_j2000_s,
        )
    }

    fn observable_states_at_shared_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epoch_j2000_s: f64,
    ) -> crate::observables::ObservableStateBatch {
        ObservableEphemerisSource::observable_states_at_shared_j2000_s(
            self.source,
            satellites,
            epoch_j2000_s,
        )
    }

    fn predict_batch(
        &self,
        requests: &[crate::observables::PredictRequest],
        options: crate::observables::PredictOptions,
    ) -> Vec<Result<crate::observables::PredictedObservables, ObservablesError>> {
        ObservableEphemerisSource::predict_batch(self.source, requests, options)
    }

    fn predict_batch_with_media(
        &self,
        requests: &[crate::observables::PredictRequest],
        options: crate::observables::MediaPredictOptions<'_>,
    ) -> Vec<Result<crate::observables::MediaPredictedObservables, ObservablesError>> {
        ObservableEphemerisSource::predict_batch_with_media(self.source, requests, options)
    }
}

impl<S: RinexSppAssemblySource + ?Sized> RinexSppAssemblySource
    for NequickGArithmeticSource<'_, S>
{
    fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
        let mut corrections = RinexSppAssemblySource::rinex_spp_broadcast_corrections(self.source);
        self.put_ionosphere(&mut corrections);
        corrections
    }

    fn rinex_spp_ionosphere_at(
        &self,
        t_j2000_s: f64,
        corrections: &mut RinexSppBroadcastCorrections,
    ) {
        RinexSppAssemblySource::rinex_spp_ionosphere_at(self.source, t_j2000_s, corrections);
        self.put_ionosphere(corrections);
    }

    fn rinex_spp_sbas_iono_grid_at(&self, t_j2000_s: f64) -> Option<crate::sbas::SbasIonoGrid> {
        if self.states_ionosphere() {
            return None;
        }
        RinexSppAssemblySource::rinex_spp_sbas_iono_grid_at(self.source, t_j2000_s)
    }

    fn rinex_spp_receive_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        RinexSppAssemblySource::rinex_spp_receive_time_scale(self.source)
    }
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests {
    /// The bodies of the methods in the block that starts with `head`, by name.
    /// Methods without a body have an empty one.
    fn methods<'a>(text: &'a str, head: &str) -> Vec<(&'a str, &'a str)> {
        let start = text.find(head).expect("block") + head.len();
        let block = &text[start..];
        let block = &block[..block.find("\n}\n").expect("end of block")];
        block
            .split("\n    fn ")
            .skip(1)
            .map(|method| {
                let name = &method[..method.find('(').expect("parameters")];
                (name, method)
            })
            .collect()
    }

    /// Every method of each trait, those with a default included, is passed on to the
    /// wrapped source, whose answer would otherwise be replaced by the default.
    #[test]
    fn every_method_reaches_the_wrapped_source() {
        let own = include_str!("nequick_source.rs");
        let wrapper = own;
        let positioning = include_str!("../positioning.rs");
        for (text, name, wrapper, head) in [
            (
                include_str!("source.rs"),
                "EphemerisSource",
                wrapper,
                "\nimpl<S: EphemerisSource + ?Sized> EphemerisSource for",
            ),
            (
                include_str!("../observables.rs"),
                "ObservableEphemerisSource",
                wrapper,
                "\nimpl<S: ObservableEphemerisSource + ?Sized> ObservableEphemerisSource\n",
            ),
            (
                positioning,
                "RinexSppAssemblySource",
                wrapper,
                "\nimpl<S: RinexSppAssemblySource + ?Sized> RinexSppAssemblySource\n",
            ),
            (
                include_str!("../observables.rs"),
                "ObservableEphemerisSource",
                positioning,
                "\nimpl<E: EphemerisSource + ObservableEphemerisSource + ?Sized> ObservableEphemerisSource\n",
            ),
        ] {
            let required = methods(text, &format!("\npub trait {name} {{"));
            let written = methods(wrapper, head);
            assert!(required.len() > 2, "{name}");
            assert_eq!(required.len(), written.len(), "{name}");
            for (method, _) in &required {
                let (_, body) = written
                    .iter()
                    .find(|(written, _)| written == method)
                    .unwrap_or_else(|| panic!("{name}::{method} is not passed on"));
                let body: String = body.split_whitespace().collect();
                // The stated ionosphere sets go before those of the wrapped source.
                let states_ionosphere = std::ptr::eq(wrapper, own)
                    && [
                        "beidou_klobuchar_at_gpst_j2000_s",
                        "broadcast_ionosphere_at_gpst_j2000_s",
                        "rinex_spp_broadcast_corrections",
                        "rinex_spp_ionosphere_at",
                        "sbas_iono_grid_at_gpst_j2000_s",
                        "rinex_spp_sbas_iono_grid_at",
                    ]
                    .contains(method);
                if states_ionosphere {
                    assert!(body.contains("ionosphere"), "{name}::{method}");
                    assert!(body.contains("(self.source"), "{name}::{method}");
                    continue;
                }
                let call = if *method == "nequick_g_arithmetic" {
                    "{self.arithmetic}".to_owned()
                } else {
                    format!("{{{name}::{method}(self.source")
                };
                let body = body.replace("self.ephemeris", "self.source");
                assert!(body.contains(&call), "{name}::{method}");
            }
        }
    }
}
