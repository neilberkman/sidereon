//! Observable states, clock corrections and velocities from precise products.
use super::{
    refuses_extrapolation, ObservableEphemerisSource, ObservableState, ObservableStateBatch,
    ObservablesError,
};
use crate::sp3::{
    InterpolationComparison, InterpolationDivergence, MmapPreciseEphemerisInterpolant,
    PreciseEphemerisInterpolant, PreciseEphemerisSamples, ReferenceState,
};
use crate::GnssSatelliteId;

impl PreciseEphemerisInterpolant {
    /// ECEF states for parallel satellite and epoch arrays.
    ///
    /// This is the same output contract as
    /// [`crate::observables::observable_states_at_j2000_s`].
    pub fn observable_states_at_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epochs_j2000_s: &[f64],
    ) -> core::result::Result<ObservableStateBatch, ObservablesError> {
        crate::observables::observable_states_at_j2000_s(self, satellites, epochs_j2000_s)
    }

    /// ECEF states for many satellites at one shared epoch.
    ///
    /// This is the same output contract as
    /// [`ObservableEphemerisSource::observable_states_at_shared_j2000_s`].
    pub fn observable_states_at_shared_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epoch_j2000_s: f64,
    ) -> ObservableStateBatch {
        crate::observables::observable_states_at_shared_j2000_s(self, satellites, epoch_j2000_s)
    }
}

impl ObservableEphemerisSource for PreciseEphemerisInterpolant {
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(self.time_scale())
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        self.is_extrapolated_at_j2000_seconds(sat, t_j2000_s)
    }

    fn allows_extrapolation(&self) -> bool {
        self.interpolation_options().extrapolate()
    }

    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> core::result::Result<ObservableState, ObservablesError> {
        let state = self
            .state_at_j2000_seconds(sat, t_j2000_s)
            .map_err(ObservablesError::Ephemeris)?;
        Ok(ObservableState {
            position_ecef_m: state.position.as_array(),
            clock_s: state.clock_s,
        })
    }

    /// The `peph2pos` relativistic term for the product clock this source returns.
    fn clock_relativity_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::ephemeris_types::ClockRelativity {
        crate::sp3::peph2pos_clock_relativity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
            self.position_after_ephpos_step(sat, t_j2000_s)
        })
    }

    /// The `peph2pos` satellite velocity: the positions at `t_j2000_s` and 1 ms later,
    /// differenced over 1 ms.
    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<core::result::Result<[f64; 3], ObservablesError>> {
        Some(
            crate::sp3::peph2pos_velocity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
                self.position_after_ephpos_step(sat, t_j2000_s)
            })
            .map_err(ObservablesError::Ephemeris),
        )
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        _selection_j2000_s: f64,
    ) -> core::result::Result<[f64; 3], ObservablesError> {
        crate::sp3::peph2pos_velocity(self.state_at_epoch_query(sat, epoch), || {
            self.position_after_ephpos_step_at_epoch_query(sat, epoch)
        })
        .map_err(ObservablesError::Ephemeris)
        .and_then(crate::observables::validated_velocity)
    }
}

impl MmapPreciseEphemerisInterpolant<'_> {
    /// ECEF states for parallel satellite and epoch arrays.
    pub fn observable_states_at_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epochs_j2000_s: &[f64],
    ) -> core::result::Result<ObservableStateBatch, ObservablesError> {
        crate::observables::observable_states_at_j2000_s(self, satellites, epochs_j2000_s)
    }

    /// ECEF states for many satellites at one shared epoch.
    pub fn observable_states_at_shared_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epoch_j2000_s: f64,
    ) -> ObservableStateBatch {
        crate::observables::observable_states_at_shared_j2000_s(self, satellites, epoch_j2000_s)
    }
}

impl ObservableEphemerisSource for MmapPreciseEphemerisInterpolant<'_> {
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(self.time_scale())
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        self.is_extrapolated_at_j2000_seconds(sat, t_j2000_s)
    }

    fn allows_extrapolation(&self) -> bool {
        self.interpolation_options().extrapolate()
    }

    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> core::result::Result<ObservableState, ObservablesError> {
        let state = self
            .state_at_j2000_seconds(sat, t_j2000_s)
            .map_err(ObservablesError::Ephemeris)?;
        Ok(ObservableState {
            position_ecef_m: state.position.as_array(),
            clock_s: state.clock_s,
        })
    }

    /// The `peph2pos` relativistic term for the product clock this source returns.
    fn clock_relativity_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::ephemeris_types::ClockRelativity {
        crate::sp3::peph2pos_clock_relativity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
            self.position_after_ephpos_step(sat, t_j2000_s)
        })
    }

    /// The `peph2pos` satellite velocity: the positions at `t_j2000_s` and 1 ms later,
    /// differenced over 1 ms.
    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<core::result::Result<[f64; 3], ObservablesError>> {
        Some(
            crate::sp3::peph2pos_velocity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
                self.position_after_ephpos_step(sat, t_j2000_s)
            })
            .map_err(ObservablesError::Ephemeris),
        )
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        _selection_j2000_s: f64,
    ) -> core::result::Result<[f64; 3], ObservablesError> {
        crate::sp3::peph2pos_velocity(self.state_at_epoch_query(sat, epoch), || {
            self.position_after_ephpos_step_at_epoch_query(sat, epoch)
        })
        .map_err(ObservablesError::Ephemeris)
        .and_then(crate::observables::validated_velocity)
    }
}

impl ObservableEphemerisSource for PreciseEphemerisSamples {
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(self.time_scale())
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        self.interpolant()
            .is_extrapolated_at_j2000_seconds(sat, t_j2000_s)
    }

    fn allows_extrapolation(&self) -> bool {
        self.interpolation_options().extrapolate()
    }

    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> core::result::Result<ObservableState, ObservablesError> {
        let state = self
            .state_at_j2000_seconds(sat, t_j2000_s)
            .map_err(ObservablesError::Ephemeris)?;
        Ok(ObservableState {
            position_ecef_m: state.position.as_array(),
            clock_s: state.clock_s,
        })
    }

    /// The `peph2pos` relativistic term for the product clock this source returns.
    fn clock_relativity_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::ephemeris_types::ClockRelativity {
        crate::sp3::peph2pos_clock_relativity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
            self.position_after_ephpos_step(sat, t_j2000_s)
        })
    }

    /// The `peph2pos` satellite velocity: the positions at `t_j2000_s` and 1 ms later,
    /// differenced over 1 ms.
    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<core::result::Result<[f64; 3], ObservablesError>> {
        Some(
            crate::sp3::peph2pos_velocity(self.state_at_j2000_seconds(sat, t_j2000_s), || {
                self.position_after_ephpos_step(sat, t_j2000_s)
            })
            .map_err(ObservablesError::Ephemeris),
        )
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_j2000_s: f64,
    ) -> core::result::Result<[f64; 3], ObservablesError> {
        self.interpolant()
            .velocity_selected_at_epoch_query(sat, epoch, selection_j2000_s)
    }
}

/// Compare sidereon's interpolation of `sat` against a supplied `reference`
/// series, reporting per-epoch and aggregate divergence.
///
/// The source is any [`ObservableEphemerisSource`] (a parsed [`crate::sp3::Sp3`]
/// or a sample-backed [`crate::sp3::PreciseEphemerisSamples`]); it is evaluated
/// at each `reference[i].query_j2000_s` and differenced against
/// `reference[i]`. This lets a consumer migrating from another SP3 interpolator
/// validate the divergence per epoch (largest mid-interval, ~0 at nodes) instead
/// of guessing it.
///
/// The first epoch the source cannot evaluate (out of coverage, unknown
/// satellite, non-finite query) aborts with that [`ObservablesError`]; supply
/// in-coverage epochs. An epoch before the first or after the last record of `sat` is
/// out of coverage ([`crate::Error::EpochOutOfRange`]), unless the options of the
/// source state that it extrapolates
/// ([`ObservableEphemerisSource::allows_extrapolation`]). An empty `reference` yields an empty, zero-valued report.
pub fn compare_position_series(
    source: &dyn ObservableEphemerisSource,
    sat: GnssSatelliteId,
    reference: &[ReferenceState],
) -> Result<InterpolationComparison, ObservablesError> {
    let mut per_epoch = Vec::with_capacity(reference.len());
    let mut max_position_norm_m = 0.0f64;
    let mut sum_sq_norm = 0.0f64;
    let mut max_abs_clock_diff_s: Option<f64> = None;

    for reference_state in reference {
        if refuses_extrapolation(source, sat, reference_state.query_j2000_s) {
            return Err(ObservablesError::Ephemeris(crate::Error::EpochOutOfRange));
        }
        let state = source.observable_state_at_j2000_s(sat, reference_state.query_j2000_s)?;
        let interpolated_position_m = state.position_ecef_m;
        let reference_position_m = reference_state.position_ecef_m;
        let position_diff_m = [
            interpolated_position_m[0] - reference_position_m[0],
            interpolated_position_m[1] - reference_position_m[1],
            interpolated_position_m[2] - reference_position_m[2],
        ];
        let position_norm_m = (position_diff_m[0] * position_diff_m[0]
            + position_diff_m[1] * position_diff_m[1]
            + position_diff_m[2] * position_diff_m[2])
            .sqrt();

        let clock_diff_s = match (state.clock_s, reference_state.clock_s) {
            (Some(a), Some(b)) => {
                let diff = a - b;
                let abs = diff.abs();
                max_abs_clock_diff_s = Some(max_abs_clock_diff_s.map_or(abs, |m| m.max(abs)));
                Some(diff)
            }
            _ => None,
        };

        max_position_norm_m = max_position_norm_m.max(position_norm_m);
        sum_sq_norm += position_norm_m * position_norm_m;

        per_epoch.push(InterpolationDivergence {
            query_j2000_s: reference_state.query_j2000_s,
            interpolated_position_m,
            reference_position_m,
            position_diff_m,
            position_norm_m,
            interpolated_clock_s: state.clock_s,
            reference_clock_s: reference_state.clock_s,
            clock_diff_s,
        });
    }

    let rms_position_norm_m = if per_epoch.is_empty() {
        0.0
    } else {
        (sum_sq_norm / per_epoch.len() as f64).sqrt()
    };

    Ok(InterpolationComparison {
        per_epoch,
        max_position_norm_m,
        rms_position_norm_m,
        max_abs_clock_diff_s,
    })
}
