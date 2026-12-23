//! Tightly coupled raw GNSS updates for the INS error-state filter.
//!
//! The update consumes one epoch of satellite pseudorange and optional
//! range-rate observations. It keeps the INS layout unchanged and carries the
//! receiver clock bias and drift in a private two-state augmentation.

use std::collections::BTreeSet;

use crate::astro::math::mat3::{inline_rxr, mul_vec3, Mat3};
use crate::astro::math::vec3::{add3, cross3, norm3, sub3};
use crate::constants::C_M_S;
use crate::estimation::recipe::{FrameRecipe, RangeRecipe, SagnacRecipe};
use crate::inertial::state::{skew, validate_dcm_orthonormal};
use crate::inertial::{non_finite, validate_vec3};
use crate::observables::{
    pseudorange_transmit_epoch_j2000_s, pseudorange_transmit_satellite_state_for_solve,
    transmit_time_satellite_state, ObservableEphemerisSource, ObservablesError,
    TransmitTimeOptions,
};
use crate::precise_positioning::{
    predict_range_rate_m_s, ReceiverVelocityState, VelocityObservation,
};
use crate::spp::{
    Corrections, EphemerisSource, KlobucharCoeffs, SatModelEnv, SppIonosphere, SppModelRecipe,
    SurfaceMet,
};
use crate::validate;

use super::ekf::{
    apply_closed_loop_navigation_error, apply_closed_loop_scale_error, coasted_report,
    innovation_covariance, joint_gate, joseph_covariance_update, normalized_innovation_squared,
    screen_correction, validate_gate_options, EkfCorrection, EkfCorrectionReport, EkfUpdateOptions,
};
use super::loose::{FusionUpdate, InertialFilter};
use super::state::FusionFilterKind;
use super::state::{
    identity, invalid_input, matmul, matrix_add, reproject_covariance_psd, symmetrize_in_place,
    validate_covariance_matrix, validate_finite_slice, validate_nonnegative, validate_positive,
    validate_square_matrix, FusionError, InsFilterState, ERROR_ATTITUDE_INDEX,
    ERROR_GYRO_BIAS_INDEX, ERROR_POSITION_INDEX, ERROR_VELOCITY_INDEX,
};
use super::ukf::{ukf_measurement_update, UkfUpdateOptions};

/// Receiver-clock bias index in the tight augmented covariance.
pub const TIGHT_CLOCK_BIAS_OFFSET: usize = 0;
/// Receiver-clock drift index in the tight augmented covariance.
pub const TIGHT_CLOCK_DRIFT_OFFSET: usize = 1;
/// Number of receiver-clock states appended to the INS error state.
pub const TIGHT_CLOCK_STATE_COUNT: usize = 2;

/// Doppler-derived range-rate measurement for one satellite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TightRangeRateObservation {
    /// Measured pseudorange rate in meters per second.
    pub measured_range_rate_m_s: f64,
    /// One-sigma range-rate uncertainty in meters per second.
    pub sigma_m_s: f64,
    /// Satellite clock drift as an equivalent range-rate bias in meters per second.
    pub satellite_clock_drift_m_s: f64,
}

impl TightRangeRateObservation {
    /// Validate finite range-rate fields and positive sigma.
    pub fn validate(&self) -> Result<(), FusionError> {
        validate::finite(self.measured_range_rate_m_s, "measured_range_rate_m_s")
            .map_err(non_finite)?;
        validate_positive(self.sigma_m_s, "range_rate_sigma_m_s")?;
        validate::finite(self.satellite_clock_drift_m_s, "satellite_clock_drift_m_s")
            .map_err(non_finite)?;
        Ok(())
    }
}

/// Carrier-phase range row with a caller-supplied float ambiguity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TightCarrierPhaseObservation {
    /// Carrier phase converted to range units in meters.
    pub phase_range_m: f64,
    /// One-sigma carrier-phase range uncertainty in meters.
    pub sigma_m: f64,
    /// Current float ambiguity estimate for this continuous arc, in meters.
    pub float_ambiguity_m: f64,
}

impl TightCarrierPhaseObservation {
    /// Validate finite carrier fields and positive sigma.
    pub fn validate(&self) -> Result<(), FusionError> {
        validate::finite(self.phase_range_m, "phase_range_m").map_err(non_finite)?;
        validate_positive(self.sigma_m, "carrier_sigma_m")?;
        validate::finite(self.float_ambiguity_m, "float_ambiguity_m").map_err(non_finite)?;
        Ok(())
    }
}

/// Raw GNSS observation for one satellite in a tight update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TightGnssObservation {
    /// Satellite identifier.
    pub satellite_id: crate::GnssSatelliteId,
    /// Measured code pseudorange in meters.
    pub pseudorange_m: f64,
    /// One-sigma pseudorange uncertainty in meters.
    pub pseudorange_sigma_m: f64,
    /// Optional Doppler-derived range-rate row.
    pub range_rate: Option<TightRangeRateObservation>,
    /// Optional carrier-phase row using a supplied float ambiguity.
    pub carrier_phase: Option<TightCarrierPhaseObservation>,
    /// Ionospheric group delay correction for code, in meters.
    pub ionosphere_delay_m: f64,
    /// Tropospheric delay correction, in meters.
    pub troposphere_delay_m: f64,
}

impl TightGnssObservation {
    /// Build a pseudorange-only observation.
    pub fn pseudorange(
        satellite_id: crate::GnssSatelliteId,
        pseudorange_m: f64,
        pseudorange_sigma_m: f64,
    ) -> Result<Self, FusionError> {
        let observation = Self {
            satellite_id,
            pseudorange_m,
            pseudorange_sigma_m,
            range_rate: None,
            carrier_phase: None,
            ionosphere_delay_m: 0.0,
            troposphere_delay_m: 0.0,
        };
        observation.validate()?;
        Ok(observation)
    }

    /// Validate finite measurement values, positive sigmas, and optional rows.
    pub fn validate(&self) -> Result<(), FusionError> {
        validate::finite(self.pseudorange_m, "pseudorange_m").map_err(non_finite)?;
        validate_positive(self.pseudorange_sigma_m, "pseudorange_sigma_m")?;
        validate::finite(self.ionosphere_delay_m, "ionosphere_delay_m").map_err(non_finite)?;
        validate::finite(self.troposphere_delay_m, "troposphere_delay_m").map_err(non_finite)?;
        if let Some(range_rate) = self.range_rate {
            range_rate.validate()?;
        }
        if let Some(carrier_phase) = self.carrier_phase {
            carrier_phase.validate()?;
        }
        Ok(())
    }
}

/// One receiver epoch of raw GNSS observations for a tight update.
#[derive(Debug, Clone, PartialEq)]
pub struct TightGnssEpoch {
    /// Measurement epoch in seconds since J2000 on the caller's GNSS time scale.
    pub t_j2000_s: f64,
    /// One or more satellite observations.
    pub observations: Vec<TightGnssObservation>,
}

impl TightGnssEpoch {
    /// Build and validate an epoch from raw observations.
    pub fn new(
        t_j2000_s: f64,
        observations: Vec<TightGnssObservation>,
    ) -> Result<Self, FusionError> {
        let epoch = Self {
            t_j2000_s,
            observations,
        };
        epoch.validate()?;
        Ok(epoch)
    }

    /// Validate epoch time, row count, duplicate satellites, and observations.
    pub fn validate(&self) -> Result<(), FusionError> {
        validate::finite(self.t_j2000_s, "t_j2000_s").map_err(non_finite)?;
        if self.observations.is_empty() {
            return Err(invalid_input("tight_observations", "must not be empty"));
        }
        let mut seen = BTreeSet::new();
        for observation in &self.observations {
            observation.validate()?;
            if !seen.insert(observation.satellite_id) {
                return Err(invalid_input(
                    "tight_observations",
                    "satellites must be unique",
                ));
            }
        }
        Ok(())
    }
}

/// Configuration for tightly coupled raw GNSS updates.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct TightCouplingConfig {
    /// Body-frame vector from IMU origin to GNSS antenna phase center, in meters.
    pub lever_arm_body_m: [f64; 3],
    /// Place each satellite at its signal's transmission epoch, from the measured
    /// pseudorange as RTKLIB `satposs` places it, for the code, carrier-phase and
    /// range-rate rows. Off, every row reads the satellite at the reception epoch.
    pub light_time: bool,
    /// Apply Earth-rotation Sagnac correction: RTKLIB's first-order `geodist` term
    /// where the rows place the satellite at its transmission epoch.
    pub sagnac: bool,
    /// Initial receiver-clock bias variance in square meters.
    pub initial_clock_bias_variance_m2: f64,
    /// Initial receiver-clock drift variance in `(m/s)^2`.
    pub initial_clock_drift_variance_m2_s2: f64,
    /// Receiver-clock bias random-walk spectral density in `m^2/s`.
    pub clock_bias_random_walk_m2_s: f64,
    /// Receiver-clock drift random-walk spectral density in `m^2/s^3`.
    pub clock_drift_random_walk_m2_s3: f64,
    /// EKF correction options applied to each tight EKF update, including
    /// per-row or whole-block joint innovation gating. These must remain
    /// default for a UKF filter; use `InertialFilterConfig::ukf_update_options`
    /// for tight UKF updates instead.
    pub update_options: EkfUpdateOptions,
}

impl Default for TightCouplingConfig {
    fn default() -> Self {
        Self {
            lever_arm_body_m: [0.0; 3],
            light_time: true,
            sagnac: true,
            initial_clock_bias_variance_m2: 1.0e12,
            initial_clock_drift_variance_m2_s2: 1.0e6,
            clock_bias_random_walk_m2_s: 1.0,
            clock_drift_random_walk_m2_s3: 1.0e-2,
            update_options: EkfUpdateOptions::default(),
        }
    }
}

impl TightCouplingConfig {
    /// Set [`Self::lever_arm_body_m`].
    #[must_use]
    pub const fn with_lever_arm_body_m(mut self, lever_arm_body_m: [f64; 3]) -> Self {
        self.lever_arm_body_m = lever_arm_body_m;
        self
    }

    /// Set [`Self::light_time`].
    #[must_use]
    pub const fn with_light_time(mut self, light_time: bool) -> Self {
        self.light_time = light_time;
        self
    }

    /// Set [`Self::sagnac`].
    #[must_use]
    pub const fn with_sagnac(mut self, sagnac: bool) -> Self {
        self.sagnac = sagnac;
        self
    }

    /// Set [`Self::initial_clock_bias_variance_m2`].
    #[must_use]
    pub const fn with_initial_clock_bias_variance_m2(
        mut self,
        initial_clock_bias_variance_m2: f64,
    ) -> Self {
        self.initial_clock_bias_variance_m2 = initial_clock_bias_variance_m2;
        self
    }

    /// Set [`Self::initial_clock_drift_variance_m2_s2`].
    #[must_use]
    pub const fn with_initial_clock_drift_variance_m2_s2(
        mut self,
        initial_clock_drift_variance_m2_s2: f64,
    ) -> Self {
        self.initial_clock_drift_variance_m2_s2 = initial_clock_drift_variance_m2_s2;
        self
    }

    /// Set [`Self::clock_bias_random_walk_m2_s`].
    #[must_use]
    pub const fn with_clock_bias_random_walk_m2_s(
        mut self,
        clock_bias_random_walk_m2_s: f64,
    ) -> Self {
        self.clock_bias_random_walk_m2_s = clock_bias_random_walk_m2_s;
        self
    }

    /// Set [`Self::clock_drift_random_walk_m2_s3`].
    #[must_use]
    pub const fn with_clock_drift_random_walk_m2_s3(
        mut self,
        clock_drift_random_walk_m2_s3: f64,
    ) -> Self {
        self.clock_drift_random_walk_m2_s3 = clock_drift_random_walk_m2_s3;
        self
    }

    /// Set [`Self::update_options`].
    #[must_use]
    pub const fn with_update_options(mut self, update_options: EkfUpdateOptions) -> Self {
        self.update_options = update_options;
        self
    }

    /// Validate lever arm, clock covariance, clock process noise, and update options.
    pub fn validate(&self) -> Result<(), FusionError> {
        validate_vec3(self.lever_arm_body_m, "tight_lever_arm_body_m")
            .map_err(FusionError::from)?;
        validate_nonnegative(
            self.initial_clock_bias_variance_m2,
            "initial_clock_bias_variance_m2",
        )?;
        validate_nonnegative(
            self.initial_clock_drift_variance_m2_s2,
            "initial_clock_drift_variance_m2_s2",
        )?;
        validate_nonnegative(
            self.clock_bias_random_walk_m2_s,
            "clock_bias_random_walk_m2_s",
        )?;
        validate_nonnegative(
            self.clock_drift_random_walk_m2_s3,
            "clock_drift_random_walk_m2_s3",
        )?;
        validate_gate_options(
            self.update_options.innovation_gate,
            self.update_options.joint_innovation_gate_probability,
        )
    }
}

/// Receiver-clock state reported by the tight filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TightClockState {
    /// Receiver-clock range bias in meters.
    pub bias_m: f64,
    /// Receiver-clock drift in meters per second.
    pub drift_m_s: f64,
    /// Two-by-two clock covariance ordered as `[bias_m, drift_m_s]`.
    pub covariance: [[f64; TIGHT_CLOCK_STATE_COUNT]; TIGHT_CLOCK_STATE_COUNT],
}

/// Snapshot of the tight clock augmentation for replay and restore.
#[derive(Debug, Clone, PartialEq)]
pub struct TightFilterSnapshot {
    /// Receiver-clock range bias in meters.
    pub clock_bias_m: f64,
    /// Receiver-clock drift in meters per second.
    pub clock_drift_m_s: f64,
    /// Full augmented covariance ordered as `[INS error state, clock bias, clock drift]`.
    pub augmented_covariance: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct TightFusionState {
    clock_bias_m: f64,
    clock_drift_m_s: f64,
    augmented_covariance: Vec<Vec<f64>>,
}

impl TightFusionState {
    pub(super) fn from_filter_state(
        state: &InsFilterState,
        config: TightCouplingConfig,
    ) -> Result<Self, FusionError> {
        config.validate()?;
        let base_dim = state.dimension();
        let aug_dim = augmented_dimension(base_dim);
        let mut augmented_covariance = vec![vec![0.0; aug_dim]; aug_dim];
        for (row, base_row) in state.covariance.iter().enumerate().take(base_dim) {
            augmented_covariance[row][..base_dim].copy_from_slice(&base_row[..base_dim]);
        }
        let clock_bias_index = clock_bias_index(base_dim);
        let clock_drift_index = clock_drift_index(base_dim);
        augmented_covariance[clock_bias_index][clock_bias_index] =
            config.initial_clock_bias_variance_m2;
        augmented_covariance[clock_drift_index][clock_drift_index] =
            config.initial_clock_drift_variance_m2_s2;
        let tight = Self {
            clock_bias_m: 0.0,
            clock_drift_m_s: 0.0,
            augmented_covariance,
        };
        tight.validate(base_dim)?;
        Ok(tight)
    }

    pub(super) fn snapshot(&self) -> TightFilterSnapshot {
        TightFilterSnapshot {
            clock_bias_m: self.clock_bias_m,
            clock_drift_m_s: self.clock_drift_m_s,
            augmented_covariance: self.augmented_covariance.clone(),
        }
    }

    pub(super) fn restore(
        &mut self,
        snapshot: &TightFilterSnapshot,
        base_dim: usize,
    ) -> Result<(), FusionError> {
        validate::finite(snapshot.clock_bias_m, "clock_bias_m").map_err(non_finite)?;
        validate::finite(snapshot.clock_drift_m_s, "clock_drift_m_s").map_err(non_finite)?;
        validate_covariance_matrix(
            &snapshot.augmented_covariance,
            augmented_dimension(base_dim),
            "tight_augmented_covariance",
        )?;
        self.clock_bias_m = snapshot.clock_bias_m;
        self.clock_drift_m_s = snapshot.clock_drift_m_s;
        self.augmented_covariance = snapshot.augmented_covariance.clone();
        self.validate(base_dim)
    }

    pub(super) fn clock_state(&self, base_dim: usize) -> Result<TightClockState, FusionError> {
        self.validate(base_dim)?;
        let bias = clock_bias_index(base_dim);
        let drift = clock_drift_index(base_dim);
        Ok(TightClockState {
            bias_m: self.clock_bias_m,
            drift_m_s: self.clock_drift_m_s,
            covariance: [
                [
                    self.augmented_covariance[bias][bias],
                    self.augmented_covariance[bias][drift],
                ],
                [
                    self.augmented_covariance[drift][bias],
                    self.augmented_covariance[drift][drift],
                ],
            ],
        })
    }

    pub(super) fn validate(&self, base_dim: usize) -> Result<(), FusionError> {
        validate::finite(self.clock_bias_m, "clock_bias_m").map_err(non_finite)?;
        validate::finite(self.clock_drift_m_s, "clock_drift_m_s").map_err(non_finite)?;
        validate_covariance_matrix(
            &self.augmented_covariance,
            augmented_dimension(base_dim),
            "tight_augmented_covariance",
        )
    }

    pub(super) fn align_with_filter_state(
        &mut self,
        state: &InsFilterState,
    ) -> Result<(), FusionError> {
        state.validate()?;
        let base_dim = state.dimension();
        self.validate(base_dim)?;
        let mut differs = false;
        'outer: for row in 0..base_dim {
            for col in 0..base_dim {
                if self.augmented_covariance[row][col].to_bits()
                    != state.covariance[row][col].to_bits()
                {
                    differs = true;
                    break 'outer;
                }
            }
        }
        if differs {
            self.replace_base_covariance_and_clear_cross(&state.covariance)?;
        }
        Ok(())
    }

    pub(super) fn replace_base_covariance_and_clear_cross(
        &mut self,
        base_covariance: &[Vec<f64>],
    ) -> Result<(), FusionError> {
        let base_dim = base_covariance.len();
        validate_covariance_matrix(base_covariance, base_dim, "covariance")?;
        self.validate(base_dim)?;
        let aug_dim = augmented_dimension(base_dim);
        for (row, base_row) in base_covariance.iter().enumerate().take(base_dim) {
            self.augmented_covariance[row][..base_dim].copy_from_slice(&base_row[..base_dim]);
        }
        for idx in 0..base_dim {
            for clock in base_dim..aug_dim {
                self.augmented_covariance[idx][clock] = 0.0;
                self.augmented_covariance[clock][idx] = 0.0;
            }
        }
        self.validate(base_dim)
    }

    pub(super) fn predict_covariance(
        &mut self,
        phi_base: &[Vec<f64>],
        q_base: &[Vec<f64>],
        dt_s: f64,
        config: TightCouplingConfig,
    ) -> Result<(), FusionError> {
        config.validate()?;
        validate_nonnegative(dt_s, "dt_s")?;
        let base_dim = phi_base.len();
        validate_square_matrix(phi_base, base_dim, "phi")?;
        validate_covariance_matrix(q_base, base_dim, "q_d")?;
        self.validate(base_dim)?;

        let aug_dim = augmented_dimension(base_dim);
        let mut phi = identity(aug_dim);
        for row in 0..base_dim {
            for col in 0..base_dim {
                phi[row][col] = phi_base[row][col];
            }
        }
        let bias = clock_bias_index(base_dim);
        let drift = clock_drift_index(base_dim);
        phi[bias][drift] = dt_s;

        let mut q = vec![vec![0.0; aug_dim]; aug_dim];
        for row in 0..base_dim {
            for col in 0..base_dim {
                q[row][col] = q_base[row][col];
            }
        }
        let dt2 = dt_s * dt_s;
        let dt3 = dt2 * dt_s;
        q[bias][bias] += config.clock_bias_random_walk_m2_s * dt_s
            + config.clock_drift_random_walk_m2_s3 * dt3 / 3.0;
        q[bias][drift] += config.clock_drift_random_walk_m2_s3 * dt2 / 2.0;
        q[drift][bias] = q[bias][drift];
        q[drift][drift] += config.clock_drift_random_walk_m2_s3 * dt_s;
        reproject_covariance_psd(&mut q, "tight_process_noise")?;

        let left = matmul(&phi, &self.augmented_covariance)?;
        let phi_t = super::state::transpose(&phi)?;
        let propagated = matmul(&left, &phi_t)?;
        let mut next = matrix_add(&propagated, &q)?;
        symmetrize_in_place(&mut next);
        reproject_covariance_psd(&mut next, "tight_augmented_covariance")?;
        self.clock_bias_m += self.clock_drift_m_s * dt_s;
        self.augmented_covariance = next;
        self.validate(base_dim)
    }

    pub(super) fn copy_base_covariance_to_state(
        &self,
        state: &mut InsFilterState,
    ) -> Result<(), FusionError> {
        let base_dim = state.dimension();
        self.validate(base_dim)?;
        for row in 0..base_dim {
            for col in 0..base_dim {
                state.covariance[row][col] = self.augmented_covariance[row][col];
            }
        }
        state.validate()
    }
}

impl InertialFilter {
    /// Borrow the current receiver-clock state carried by tight coupling.
    pub fn tight_clock_state(&self) -> Result<TightClockState, FusionError> {
        self.tight.clock_state(self.state.dimension())
    }

    /// Apply a tight raw GNSS update at the current propagated epoch.
    ///
    /// GNSS epochs must be strictly increasing across the filter's stateful
    /// update surface. One satellite is a valid update.
    /// Per-row and joint gates use the selected filter's correction options.
    /// A joint rejection preserves the navigation and receiver-clock states
    /// and their full covariance, and returns joint-gate diagnostics.
    ///
    /// A satellite state the source refuses because producing it reads UT1
    /// outside the UT1 table under a strict UT1 policy fails the update with
    /// [`FusionError::Ut1OutsideCoverage`] and leaves the filter unchanged; a
    /// departure accepted under a permissive policy is reported in
    /// [`FusionUpdate::ut1_degraded`].
    ///
    /// A precise product is taken up to 900 seconds past the records of a satellite,
    /// where the orbit error can reach decimetres.
    /// [`ObservableEphemerisSource::extrapolates_at_j2000_s`] tells whether it is.
    pub fn update_tight(
        &mut self,
        source: &dyn ObservableEphemerisSource,
        epoch: &TightGnssEpoch,
    ) -> Result<FusionUpdate, FusionError> {
        if let Some(last) = self.time_sync.last_measurement_t_j2000_s() {
            if epoch.t_j2000_s <= last {
                return Err(invalid_input(
                    "t_j2000_s",
                    "GNSS measurement epochs must be strictly increasing",
                ));
            }
        }
        let update = self.update_tight_core(source, epoch)?;
        let snapshot = self.snapshot();
        self.time_sync
            .push_tight_measurement_and_checkpoint(epoch.clone(), snapshot);
        Ok(update)
    }

    pub(super) fn update_tight_core(
        &mut self,
        source: &dyn ObservableEphemerisSource,
        epoch: &TightGnssEpoch,
    ) -> Result<FusionUpdate, FusionError> {
        // Read the source through a tracker so a UT1 refusal fails the update
        // even where a prediction path reads it as a missing state, and so an
        // accepted departure reaches the caller. On a refusal the filter is
        // restored, as for any other failed update.
        let tracked = crate::spp::Ut1Tracked::new(source);
        let before = (self.state.clone(), self.tight.clone());
        let result = self.update_tight_tracked(&tracked, epoch);
        if let Some(reason) = tracked.refusal() {
            (self.state, self.tight) = before;
            return Err(FusionError::Ut1OutsideCoverage(reason));
        }
        let mut update = result?;
        update.ut1_degraded = tracked.departure();
        Ok(update)
    }

    fn update_tight_tracked(
        &mut self,
        source: &dyn ObservableEphemerisSource,
        epoch: &TightGnssEpoch,
    ) -> Result<FusionUpdate, FusionError> {
        self.tight.align_with_filter_state(&self.state)?;
        let correction = tight_coupling_correction(
            source,
            &self.state,
            &self.tight,
            epoch,
            self.config.tight,
            self.config.imu_to_body_dcm,
            self.last_body_rate_wrt_ecef_rps,
        )?;
        let rows = correction.row_count();
        let filter_kind = self.config.filter_kind;
        let ekf_options = self.config.tight.update_options;
        let ukf_options = self.config.ukf_update_options;
        let report = match filter_kind {
            FusionFilterKind::Ekf => apply_tight_correction(self, &correction, ekf_options)?,
            FusionFilterKind::Ukf => {
                apply_tight_ukf_correction(self, source, epoch, &correction, ukf_options)?
            }
        };
        Ok(FusionUpdate {
            applied: report.applied,
            nis: report.normalized_innovation_squared,
            rows,
            accepted_rows: report.accepted_rows,
            rejected_rows: report.rejected_rows,
            ekf: report,
            ut1_degraded: None,
        })
    }
}

pub(super) fn tight_coupling_correction(
    source: &dyn ObservableEphemerisSource,
    state: &InsFilterState,
    tight_state: &TightFusionState,
    epoch: &TightGnssEpoch,
    config: TightCouplingConfig,
    imu_to_body_dcm: Mat3,
    body_rate_wrt_ecef_rps: [f64; 3],
) -> Result<EkfCorrection, FusionError> {
    state.validate()?;
    tight_state.validate(state.dimension())?;
    epoch.validate()?;
    config.validate()?;
    validate_dcm_orthonormal(&imu_to_body_dcm, "imu_to_body_dcm").map_err(FusionError::from)?;
    validate_vec3(body_rate_wrt_ecef_rps, "body_rate_wrt_ecef_rps").map_err(FusionError::from)?;
    if epoch.t_j2000_s != state.nominal.t_j2000_s {
        return Err(invalid_input("t_j2000_s", "must equal nominal state epoch"));
    }

    let base_dim = state.dimension();
    let aug_dim = augmented_dimension(base_dim);
    let clock_bias = clock_bias_index(base_dim);
    let clock_drift = clock_drift_index(base_dim);
    let kinematics = antenna_kinematics(
        state,
        config.lever_arm_body_m,
        body_rate_wrt_ecef_rps,
        imu_to_body_dcm,
    );
    let options = TransmitTimeOptions {
        light_time: config.light_time,
        sagnac: config.sagnac,
        extrapolate: true,
    };

    let mut innovation = Vec::new();
    let mut design = Vec::new();
    let mut variances = Vec::new();

    for observation in &epoch.observations {
        let code_satellite = tight_code_satellite_prediction(
            source,
            observation.satellite_id,
            kinematics.antenna_position_ecef_m,
            epoch.t_j2000_s,
            observation.pseudorange_m,
            options,
        )
        .map_err(map_observables_error)?;

        let code_prediction_m = code_satellite.clock_corrected_range_m
            + tight_state.clock_bias_m
            + observation.ionosphere_delay_m
            + observation.troposphere_delay_m;
        let mut row = pseudorange_design_row(
            aug_dim,
            clock_bias,
            code_satellite.los_unit,
            kinematics.lever_arm_ecef_m,
        );
        innovation.push(observation.pseudorange_m - code_prediction_m);
        design.push(row);
        variances.push(observation.pseudorange_sigma_m * observation.pseudorange_sigma_m);

        if let Some(carrier_phase) = observation.carrier_phase {
            let phase_prediction_m = code_satellite.clock_corrected_range_m
                + tight_state.clock_bias_m
                - observation.ionosphere_delay_m
                + observation.troposphere_delay_m
                + carrier_phase.float_ambiguity_m;
            row = pseudorange_design_row(
                aug_dim,
                clock_bias,
                code_satellite.los_unit,
                kinematics.lever_arm_ecef_m,
            );
            innovation.push(carrier_phase.phase_range_m - phase_prediction_m);
            design.push(row);
            variances.push(carrier_phase.sigma_m * carrier_phase.sigma_m);
        }

        if let Some(range_rate) = observation.range_rate {
            let satellite = tight_range_rate_satellite(
                source,
                observation.satellite_id,
                kinematics.antenna_position_ecef_m,
                epoch.t_j2000_s,
                observation.pseudorange_m,
                options,
            )
            .map_err(map_observables_error)?;
            let velocity_observation = VelocityObservation {
                sat: observation.satellite_id,
                satellite_position_m: satellite.position_ecef_m,
                satellite_velocity_m_s: satellite.velocity_m_s,
                measured_range_rate_m_s: range_rate.measured_range_rate_m_s,
                sigma_m_s: range_rate.sigma_m_s,
                satellite_clock_drift_m_s: range_rate.satellite_clock_drift_m_s,
            };
            let receiver = ReceiverVelocityState {
                position_m: kinematics.antenna_position_ecef_m,
                velocity_m_s: kinematics.antenna_velocity_ecef_mps,
                clock_drift_m_s: tight_state.clock_drift_m_s,
            };
            let prediction = predict_range_rate_m_s(&velocity_observation, receiver)
                .ok_or_else(|| invalid_input("range_rate", "line of sight must be nonzero"))?;
            let predicted_range_rate_m_s = prediction.range_rate_m_s
                + tight_sagnac_range_rate_m_s(&satellite, receiver, options);
            let row = range_rate_design_row(
                aug_dim,
                clock_drift,
                prediction.los_unit,
                kinematics.lever_velocity_ecef_mps,
                kinematics.gyro_bias_velocity_block,
            );
            innovation.push(range_rate.measured_range_rate_m_s - predicted_range_rate_m_s);
            design.push(row);
            variances.push(range_rate.sigma_m_s * range_rate.sigma_m_s);
        }
    }

    validate_finite_slice(&innovation, "tight_innovation")?;
    let measurement_covariance = diagonal_covariance(&variances)?;
    EkfCorrection::new(innovation, design, measurement_covariance)
}

fn apply_tight_correction(
    filter: &mut InertialFilter,
    correction: &EkfCorrection,
    options: EkfUpdateOptions,
) -> Result<EkfCorrectionReport, FusionError> {
    filter.state.validate()?;
    let base_dim = filter.state.dimension();
    filter.tight.validate(base_dim)?;
    correction.validate_for_dimension(augmented_dimension(base_dim))?;
    validate_gate_options(
        options.innovation_gate,
        options.joint_innovation_gate_probability,
    )?;

    if let Some(probability) = options.joint_innovation_gate_probability {
        let full_s = innovation_covariance(&filter.tight.augmented_covariance, correction)?;
        let (accepted, gate_report) = joint_gate(correction, &full_s, probability)?;
        if !accepted {
            return coasted_report(
                augmented_dimension(base_dim),
                correction,
                full_s,
                gate_report,
            );
        }
        let mut report = apply_tight_correction_inner(filter, correction)?;
        report.joint_innovation_gate = Some(gate_report);
        return Ok(report);
    }

    if let Some(gate) = options.innovation_gate {
        gate.validate()?;
        let full_s = innovation_covariance(&filter.tight.augmented_covariance, correction)?;
        let (screened, gate_report) = screen_correction(correction, &full_s, gate)?;
        let full_nis = normalized_innovation_squared(&full_s, &correction.innovation)?;
        if gate_report.coasted {
            return Ok(EkfCorrectionReport {
                applied: false,
                normalized_innovation_squared: full_nis,
                accepted_rows: gate_report.accepted_rows,
                rejected_rows: gate_report.rejected_rows,
                innovation_gate: Some(gate_report),
                joint_innovation_gate: None,
                innovation_covariance: full_s,
                kalman_gain: vec![vec![0.0; correction.row_count()]; augmented_dimension(base_dim)],
                dx: vec![0.0; augmented_dimension(base_dim)],
            });
        }
        let accepted_rows = gate_report.accepted_rows;
        let rejected_rows = gate_report.rejected_rows;
        let mut report = apply_tight_correction_inner(filter, &screened)?;
        report.accepted_rows = accepted_rows;
        report.rejected_rows = rejected_rows;
        report.innovation_gate = Some(gate_report);
        return Ok(report);
    }

    apply_tight_correction_inner(filter, correction)
}

fn apply_tight_correction_inner(
    filter: &mut InertialFilter,
    correction: &EkfCorrection,
) -> Result<EkfCorrectionReport, FusionError> {
    let base_dim = filter.state.dimension();
    let aug_dim = augmented_dimension(base_dim);
    let s = innovation_covariance(&filter.tight.augmented_covariance, correction)?;
    let h_t = super::state::transpose(&correction.design)?;
    let p_h_t = matmul(&filter.tight.augmented_covariance, &h_t)?;
    let mut kalman_gain = vec![vec![0.0; correction.row_count()]; aug_dim];
    let mut scratch = crate::astro::math::linear::FlatCholeskySolveScratch::default();
    for row in 0..aug_dim {
        kalman_gain[row] = super::state::solve_spd(&s, &p_h_t[row], &mut scratch)?;
    }
    let dx = super::state::matvec(&kalman_gain, &correction.innovation)?;
    let nis = normalized_innovation_squared(&s, &correction.innovation)?;
    let covariance = joseph_covariance_update(
        &filter.tight.augmented_covariance,
        &correction.design,
        &kalman_gain,
        &correction.measurement_covariance,
    )?;

    apply_closed_loop_navigation_error(&mut filter.state.nominal, &dx[..base_dim])?;
    apply_closed_loop_scale_error(&mut filter.state, &dx[..base_dim]);
    filter.tight.clock_bias_m += dx[clock_bias_index(base_dim)];
    filter.tight.clock_drift_m_s += dx[clock_drift_index(base_dim)];
    filter.tight.augmented_covariance = covariance;
    filter
        .tight
        .copy_base_covariance_to_state(&mut filter.state)?;
    filter.state.reset_error_state();
    filter.state.validate()?;
    filter.tight.validate(base_dim)?;

    Ok(EkfCorrectionReport {
        applied: true,
        normalized_innovation_squared: nis,
        accepted_rows: correction.row_count(),
        rejected_rows: 0,
        innovation_gate: None,
        joint_innovation_gate: None,
        innovation_covariance: s,
        kalman_gain,
        dx,
    })
}

fn apply_tight_ukf_correction(
    filter: &mut InertialFilter,
    source: &dyn ObservableEphemerisSource,
    epoch: &TightGnssEpoch,
    correction: &EkfCorrection,
    options: UkfUpdateOptions,
) -> Result<EkfCorrectionReport, FusionError> {
    filter.state.validate()?;
    let base_dim = filter.state.dimension();
    filter.tight.validate(base_dim)?;
    correction.validate_for_dimension(augmented_dimension(base_dim))?;
    options.validate_for_dimension(augmented_dimension(base_dim))?;

    let reference_state = filter.state.clone();
    let reference_tight = filter.tight.clone();
    let config = filter.config.tight;
    let body_rate_wrt_ecef_rps = filter.last_body_rate_wrt_ecef_rps;
    let reference_prediction = tight_measurement_predictions(
        source,
        &reference_state,
        reference_tight.clock_bias_m,
        reference_tight.clock_drift_m_s,
        epoch,
        config,
        body_rate_wrt_ecef_rps,
    )?;

    let report = ukf_measurement_update(
        &filter.tight.augmented_covariance,
        &correction.innovation,
        &correction.measurement_covariance,
        options,
        None,
        |dx| {
            tight_sigma_measurement_residual(
                source,
                &reference_state,
                &reference_tight,
                epoch,
                config,
                body_rate_wrt_ecef_rps,
                &reference_prediction,
                dx,
            )
        },
    )?;
    if !report.applied {
        return Ok(report.into_public_report());
    }

    let dx = report.dx.clone();
    let posterior_covariance = report.posterior_covariance.clone();
    apply_closed_loop_navigation_error(&mut filter.state.nominal, &dx[..base_dim])?;
    apply_closed_loop_scale_error(&mut filter.state, &dx[..base_dim]);
    filter.tight.clock_bias_m += dx[clock_bias_index(base_dim)];
    filter.tight.clock_drift_m_s += dx[clock_drift_index(base_dim)];
    filter.tight.augmented_covariance = posterior_covariance;
    filter
        .tight
        .copy_base_covariance_to_state(&mut filter.state)?;
    filter.state.reset_error_state();
    filter.state.validate()?;
    filter.tight.validate(base_dim)?;
    Ok(report.into_public_report())
}

#[allow(clippy::too_many_arguments)]
fn tight_sigma_measurement_residual(
    source: &dyn ObservableEphemerisSource,
    reference_state: &InsFilterState,
    reference_tight: &TightFusionState,
    epoch: &TightGnssEpoch,
    config: TightCouplingConfig,
    body_rate_wrt_ecef_rps: [f64; 3],
    reference_prediction: &[f64],
    dx: &[f64],
) -> Result<Vec<f64>, FusionError> {
    let base_dim = reference_state.dimension();
    if dx.len() != augmented_dimension(base_dim) {
        return Err(FusionError::DimensionMismatch {
            field: "ukf_sigma_point",
            expected: augmented_dimension(base_dim),
            actual: dx.len(),
        });
    }

    let mut candidate_state = reference_state.clone();
    apply_closed_loop_navigation_error(&mut candidate_state.nominal, &dx[..base_dim])?;
    apply_closed_loop_scale_error(&mut candidate_state, &dx[..base_dim]);
    candidate_state.validate()?;
    let mut candidate_body_rate_wrt_ecef_rps = body_rate_wrt_ecef_rps;
    for axis in 0..3 {
        candidate_body_rate_wrt_ecef_rps[axis] -= dx[ERROR_GYRO_BIAS_INDEX + axis];
    }
    let clock_bias_m = reference_tight.clock_bias_m + dx[clock_bias_index(base_dim)];
    let clock_drift_m_s = reference_tight.clock_drift_m_s + dx[clock_drift_index(base_dim)];
    let candidate_prediction = tight_measurement_predictions(
        source,
        &candidate_state,
        clock_bias_m,
        clock_drift_m_s,
        epoch,
        config,
        candidate_body_rate_wrt_ecef_rps,
    )?;
    if candidate_prediction.len() != reference_prediction.len() {
        return Err(FusionError::DimensionMismatch {
            field: "tight_prediction",
            expected: reference_prediction.len(),
            actual: candidate_prediction.len(),
        });
    }
    Ok(candidate_prediction
        .iter()
        .zip(reference_prediction.iter())
        .map(|(candidate, reference)| candidate - reference)
        .collect())
}

fn tight_measurement_predictions(
    source: &dyn ObservableEphemerisSource,
    state: &InsFilterState,
    clock_bias_m: f64,
    clock_drift_m_s: f64,
    epoch: &TightGnssEpoch,
    config: TightCouplingConfig,
    body_rate_wrt_ecef_rps: [f64; 3],
) -> Result<Vec<f64>, FusionError> {
    state.validate()?;
    epoch.validate()?;
    config.validate()?;
    validate_finite_slice(&[clock_bias_m, clock_drift_m_s], "tight_clock")?;
    validate_vec3(body_rate_wrt_ecef_rps, "body_rate_wrt_ecef_rps").map_err(FusionError::from)?;
    if epoch.t_j2000_s != state.nominal.t_j2000_s {
        return Err(invalid_input("t_j2000_s", "must equal nominal state epoch"));
    }

    let kinematics = antenna_kinematics(
        state,
        config.lever_arm_body_m,
        body_rate_wrt_ecef_rps,
        crate::inertial::state::mat3_identity(),
    );
    let options = TransmitTimeOptions {
        light_time: config.light_time,
        sagnac: config.sagnac,
        extrapolate: true,
    };
    let mut predictions = Vec::new();
    for observation in &epoch.observations {
        let code_satellite = tight_code_satellite_prediction(
            source,
            observation.satellite_id,
            kinematics.antenna_position_ecef_m,
            epoch.t_j2000_s,
            observation.pseudorange_m,
            options,
        )
        .map_err(map_observables_error)?;
        predictions.push(
            code_satellite.clock_corrected_range_m
                + clock_bias_m
                + observation.ionosphere_delay_m
                + observation.troposphere_delay_m,
        );

        if let Some(carrier_phase) = observation.carrier_phase {
            predictions.push(
                code_satellite.clock_corrected_range_m + clock_bias_m
                    - observation.ionosphere_delay_m
                    + observation.troposphere_delay_m
                    + carrier_phase.float_ambiguity_m,
            );
        }

        if let Some(range_rate) = observation.range_rate {
            let satellite = tight_range_rate_satellite(
                source,
                observation.satellite_id,
                kinematics.antenna_position_ecef_m,
                epoch.t_j2000_s,
                observation.pseudorange_m,
                options,
            )
            .map_err(map_observables_error)?;
            let velocity_observation = VelocityObservation {
                sat: observation.satellite_id,
                satellite_position_m: satellite.position_ecef_m,
                satellite_velocity_m_s: satellite.velocity_m_s,
                measured_range_rate_m_s: range_rate.measured_range_rate_m_s,
                sigma_m_s: range_rate.sigma_m_s,
                satellite_clock_drift_m_s: range_rate.satellite_clock_drift_m_s,
            };
            let receiver = ReceiverVelocityState {
                position_m: kinematics.antenna_position_ecef_m,
                velocity_m_s: kinematics.antenna_velocity_ecef_mps,
                clock_drift_m_s,
            };
            let prediction = predict_range_rate_m_s(&velocity_observation, receiver)
                .ok_or_else(|| invalid_input("range_rate", "line of sight must be nonzero"))?;
            predictions.push(
                prediction.range_rate_m_s
                    + tight_sagnac_range_rate_m_s(&satellite, receiver, options),
            );
        }
    }
    validate_finite_slice(&predictions, "tight_prediction")?;
    Ok(predictions)
}

/// Satellite state for a range-rate row, at the transmission epoch of the same
/// satellite's pseudorange, as the code row places it: RTKLIB `satposs` placement from
/// the pseudorange, position and velocity unrotated. With light time off, the state at
/// the reception epoch.
fn tight_range_rate_satellite(
    source: &dyn ObservableEphemerisSource,
    sat: crate::GnssSatelliteId,
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
    pseudorange_m: f64,
    options: TransmitTimeOptions,
) -> Result<crate::observables::TransmitTimeSatelliteState, ObservablesError> {
    if !options.light_time {
        return transmit_time_satellite_state(source, sat, receiver_ecef_m, t_rx_j2000_s, options);
    }
    let t_tx = pseudorange_transmit_epoch_j2000_s(source, sat, t_rx_j2000_s, pseudorange_m)?;
    pseudorange_transmit_satellite_state_for_solve(
        source,
        sat,
        receiver_ecef_m,
        t_rx_j2000_s,
        t_tx,
        options.sagnac,
    )
}

/// First-order Sagnac term of a range-rate row, m/s, where `options.sagnac` is on: the
/// rate of the Sagnac term the code row's range carries
/// ([`crate::geometry::range::sagnac_range_rate_first_order`]), from the placed satellite
/// position and velocity and the receiver position and velocity.
fn tight_sagnac_range_rate_m_s(
    satellite: &crate::observables::TransmitTimeSatelliteState,
    receiver: ReceiverVelocityState,
    options: TransmitTimeOptions,
) -> f64 {
    if !options.sagnac {
        return 0.0;
    }
    crate::geometry::range::sagnac_range_rate_first_order(
        satellite.position_ecef_m,
        satellite.velocity_m_s,
        receiver.position_m,
        receiver.velocity_m_s,
        crate::constants::OMEGA_E_DOT_RAD_S,
        crate::constants::C_M_S,
    )
}

#[derive(Debug, Clone, Copy)]
struct CodeSatellitePrediction {
    clock_corrected_range_m: f64,
    los_unit: [f64; 3],
}

fn tight_code_satellite_prediction(
    source: &dyn ObservableEphemerisSource,
    sat: crate::GnssSatelliteId,
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
    pseudorange_m: f64,
    options: TransmitTimeOptions,
) -> Result<CodeSatellitePrediction, ObservablesError> {
    if options.light_time {
        return spp_code_satellite_prediction(
            source,
            sat,
            receiver_ecef_m,
            t_rx_j2000_s,
            pseudorange_m,
            options.sagnac,
        );
    }

    let satellite =
        transmit_time_satellite_state(source, sat, receiver_ecef_m, t_rx_j2000_s, options)?;
    let (state, group_delay) = source
        .try_observable_state_group_delay_at_j2000_s(sat, satellite.transmit_time_j2000_s)?
        .value;
    let sat_clock_s = state.clock_s.ok_or(ObservablesError::NoEphemeris)?;
    // The source's clock is the RTKLIB `satposs` one, without the broadcast group
    // delay; the code measurement here is single-frequency, so the delay is taken from
    // the clock as the SPP model takes it (RTKLIB `pntpos` `prange`: `P1 - TGD`).
    let sat_clock_s = match source.clock_relativity_s(sat, satellite.transmit_time_j2000_s) {
        crate::spp::ClockRelativity::NotApplicable => sat_clock_s,
        crate::spp::ClockRelativity::Term(relativity_s) => sat_clock_s + relativity_s,
        crate::spp::ClockRelativity::Unavailable => return Err(ObservablesError::NoEphemeris),
    };
    let sat_clock_s = match group_delay {
        Some(group_delay_s) => sat_clock_s - group_delay_s,
        None => sat_clock_s,
    };
    Ok(CodeSatellitePrediction {
        clock_corrected_range_m: satellite.geometric_range_m - C_M_S * sat_clock_s,
        los_unit: satellite.los_unit,
    })
}

fn spp_code_satellite_prediction(
    source: &dyn ObservableEphemerisSource,
    sat: crate::GnssSatelliteId,
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
    pseudorange_m: f64,
    sagnac: bool,
) -> Result<CodeSatellitePrediction, ObservablesError> {
    let source = ObservableClockSource { source };
    let tracked = crate::spp::Ut1TrackedSource::new(&source);
    let glonass_channels = std::collections::BTreeMap::new();
    let env = SatModelEnv {
        eph: &tracked,
        t_rx_j2000_s,
        receive_epoch: None,
        t_rx_second_of_day_s: 0.0,
        day_of_year: 1.0,
        corrections: Corrections::NONE,
        met: SurfaceMet::default().for_solve(),
        troposphere_model: crate::spp::TroposphereModel::default(),
        glonass_channels: &glonass_channels,
        model: SppModelRecipe {
            range: RangeRecipe::RtklibSatpossPseudorange,
            sagnac: if sagnac {
                SagnacRecipe::RtklibFirstOrderScalar
            } else {
                SagnacRecipe::Off
            },
            frame: FrameRecipe::SppSkyfieldAuThreeIter,
            limited_troposphere_heights: false,
        },
        pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
        placement_pseudoranges_m: None,
    };
    let model = crate::spp::sat_model_checked(
        &env,
        sat,
        receiver_ecef_m,
        0.0,
        pseudorange_m,
        SppIonosphere::Klobuchar(KlobucharCoeffs {
            alpha: [0.0; 4],
            beta: [0.0; 4],
        }),
    );
    if let Some(reason) = tracked.refusal() {
        return Err(ObservablesError::Ephemeris(
            crate::Error::Ut1OutsideCoverage(reason),
        ));
    }
    let model = match model {
        Ok(model) => model,
        Err(crate::spp::SatModelGap::MissingGroupDelay) => {
            return Err(ObservablesError::Ephemeris(
                crate::Error::MissingBroadcastGroupDelay(format!(
                    "{sat} lacks a broadcast group delay for SingleFrequency"
                )),
            ));
        }
        Err(_) => return Err(ObservablesError::NoEphemeris),
    };
    let line_of_sight = sub3(model.sat_rot_ecef_m, receiver_ecef_m);
    let range = norm3(line_of_sight);
    if !range.is_finite() || range <= 0.0 {
        return Err(ObservablesError::InvalidInput {
            field: "receiver_ecef_m",
            kind: crate::observables::ObservablesInputErrorKind::OutOfRange,
        });
    }
    let los_unit = [
        line_of_sight[0] / range,
        line_of_sight[1] / range,
        line_of_sight[2] / range,
    ];
    crate::validate::finite_vec3(los_unit, "los_unit").map_err(|_| {
        ObservablesError::InvalidInput {
            field: "receiver_ecef_m",
            kind: crate::observables::ObservablesInputErrorKind::OutOfRange,
        }
    })?;
    Ok(CodeSatellitePrediction {
        clock_corrected_range_m: model.p_hat_m,
        los_unit,
    })
}

pub(crate) struct ObservableClockSource<'a> {
    source: &'a dyn ObservableEphemerisSource,
}

impl<'a> ObservableClockSource<'a> {
    #[cfg(test)]
    pub(crate) const fn new(source: &'a dyn ObservableEphemerisSource) -> Self {
        Self { source }
    }
}

impl EphemerisSource for ObservableClockSource<'_> {
    fn extrapolates_at_j2000_s(&self, sat: crate::GnssSatelliteId, t_j2000_s: f64) -> bool {
        ObservableEphemerisSource::extrapolates_at_j2000_s(self.source, sat, t_j2000_s)
    }

    fn ssr_correction_source(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        self.source.ssr_corrections()
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: crate::GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.try_position_clock_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
            .map(|state| state.value)
    }

    /// A UT1 refusal from the observable source is kept as
    /// [`crate::Error::Ut1OutsideCoverage`] rather than read as an
    /// unavailable satellite; any other failure reads as unavailable.
    fn try_position_clock_at_j2000_s(
        &self,
        sat: crate::GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<crate::spp::PositionClock>>, crate::Error>
    {
        match self.source.try_observable_state_at_j2000_s(sat, t_j2000_s) {
            Ok(state) => Ok(state
                .value
                .clock_s
                .map(|clock_s| crate::astro::time::Validated {
                    value: (state.value.position_ecef_m, clock_s),
                    degraded: state.degraded,
                })),
            Err(ObservablesError::Ephemeris(
                err @ (crate::Error::Ut1OutsideCoverage(_)
                | crate::Error::MissingBroadcastGroupDelay(_)),
            )) => Err(err),
            Err(_) => Ok(None),
        }
    }

    fn single_frequency_group_delay_s(
        &self,
        sat: crate::GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<f64> {
        self.source.single_frequency_group_delay_s(sat, t_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: crate::GnssSatelliteId,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        let t = selection_epoch.j2000_seconds();
        self.try_spp_group_delay_for_state_s(sat, t, None, selection_epoch, code, nominal_delay_s)
            .ok()
            .flatten()
    }

    fn beidou_spp_group_delay_for_state_s(
        &self,
        sat: crate::GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&crate::astro::time::ExactEpochQuery>,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.try_spp_group_delay_for_state_s(
            sat,
            state_j2000_s,
            state_epoch,
            selection_epoch,
            code,
            nominal_delay_s,
        )
        .ok()
        .flatten()
    }

    fn try_spp_group_delay_for_state_s(
        &self,
        sat: crate::GnssSatelliteId,
        state_j2000_s: f64,
        state_epoch: Option<&crate::astro::time::ExactEpochQuery>,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Result<Option<f64>, crate::Error> {
        let t_state = state_epoch.map_or(state_j2000_s, |e| e.j2000_seconds());
        let t_sel = if state_epoch.is_some() {
            selection_epoch.j2000_seconds()
        } else {
            t_state
        };
        match self
            .source
            .try_observable_state_group_delay_selected_at_j2000_s(sat, t_state, t_sel)
        {
            Ok(state) => {
                let (_, delay) = state.value;
                match code {
                    crate::spp::PseudorangeCode::SingleFrequency => Ok(delay),
                    crate::spp::PseudorangeCode::IonosphereFree => {
                        Ok(code.group_delay(sat.system, delay.or(nominal_delay_s)))
                    }
                }
            }
            Err(ObservablesError::Ephemeris(
                err @ (crate::Error::Ut1OutsideCoverage(_)
                | crate::Error::MissingBroadcastGroupDelay(_)),
            )) => Err(err),
            Err(_) => Ok(None),
        }
    }

    fn clock_relativity_s(
        &self,
        sat: crate::GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::spp::ClockRelativity {
        self.source.clock_relativity_s(sat, t_j2000_s)
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: crate::GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
            .ok()
            .flatten()
            .map(|state| state.value)
    }

    /// As [`Self::try_position_clock_at_j2000_s`], with the group delay from the same
    /// evaluation.
    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: crate::GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        match self
            .source
            .try_observable_state_group_delay_at_j2000_s(sat, t_j2000_s)
        {
            Ok(state) => {
                let (observable, group_delay) = state.value;
                Ok(observable
                    .clock_s
                    .map(|clock_s| crate::astro::time::Validated {
                        value: (observable.position_ecef_m, clock_s, group_delay),
                        degraded: state.degraded,
                    }))
            }
            Err(ObservablesError::Ephemeris(
                err @ (crate::Error::Ut1OutsideCoverage(_)
                | crate::Error::MissingBroadcastGroupDelay(_)),
            )) => Err(err),
            Err(_) => Ok(None),
        }
    }

    /// The observable source's selected read, with a UT1 refusal kept as
    /// [`crate::Error::Ut1OutsideCoverage`] and any other failure read as no state.
    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: crate::GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        match self
            .source
            .try_observable_state_group_delay_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
        {
            Ok(state) => {
                let (observable, group_delay) = state.value;
                Ok(observable
                    .clock_s
                    .map(|clock_s| crate::astro::time::Validated {
                        value: (observable.position_ecef_m, clock_s, group_delay),
                        degraded: state.degraded,
                    }))
            }
            Err(ObservablesError::Ephemeris(
                err @ (crate::Error::Ut1OutsideCoverage(_)
                | crate::Error::MissingBroadcastGroupDelay(_)),
            )) => Err(err),
            Err(_) => Ok(None),
        }
    }

    /// The observable source's transmit-epoch clock, with a UT1 refusal kept as
    /// [`crate::Error::Ut1OutsideCoverage`] and any other failure read as no clock.
    fn try_transmit_epoch_clock_s(
        &self,
        sat: crate::GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        match self
            .source
            .try_observable_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s)
        {
            Ok(clock) => Ok(clock.transpose()),
            Err(ObservablesError::Ephemeris(
                err @ (crate::Error::Ut1OutsideCoverage(_)
                | crate::Error::MissingBroadcastGroupDelay(_)),
            )) => Err(err),
            Err(_) => Ok(None),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AntennaKinematics {
    antenna_position_ecef_m: [f64; 3],
    antenna_velocity_ecef_mps: [f64; 3],
    lever_arm_ecef_m: [f64; 3],
    lever_velocity_ecef_mps: [f64; 3],
    gyro_bias_velocity_block: [[f64; 3]; 3],
}

fn antenna_kinematics(
    state: &InsFilterState,
    lever_arm_body_m: [f64; 3],
    body_rate_wrt_ecef_rps: [f64; 3],
    imu_to_body_dcm: Mat3,
) -> AntennaKinematics {
    let c_b_e = state.nominal.attitude_body_to_ecef;
    let lever_arm_ecef_m = mul_vec3(&c_b_e, lever_arm_body_m);
    let antenna_position_ecef_m = add3(state.nominal.position_ecef_m, lever_arm_ecef_m);
    let lever_velocity_body_mps = cross3(body_rate_wrt_ecef_rps, lever_arm_body_m);
    let lever_velocity_ecef_mps = mul_vec3(&c_b_e, lever_velocity_body_mps);
    let antenna_velocity_ecef_mps = add3(state.nominal.velocity_ecef_mps, lever_velocity_ecef_mps);
    let gyro_bias_velocity_block = inline_rxr(
        &inline_rxr(&c_b_e, &skew(lever_arm_body_m)),
        &imu_to_body_dcm,
    );
    AntennaKinematics {
        antenna_position_ecef_m,
        antenna_velocity_ecef_mps,
        lever_arm_ecef_m,
        lever_velocity_ecef_mps,
        gyro_bias_velocity_block,
    }
}

fn pseudorange_design_row(
    aug_dim: usize,
    clock_bias: usize,
    los_unit: [f64; 3],
    lever_arm_ecef_m: [f64; 3],
) -> Vec<f64> {
    let mut row = vec![0.0; aug_dim];
    row[ERROR_POSITION_INDEX..ERROR_POSITION_INDEX + 3].copy_from_slice(&los_unit);
    let lever_skew = skew(lever_arm_ecef_m);
    for col in 0..3 {
        row[ERROR_ATTITUDE_INDEX + col] = -(los_unit[0] * lever_skew[0][col]
            + los_unit[1] * lever_skew[1][col]
            + los_unit[2] * lever_skew[2][col]);
    }
    row[clock_bias] = 1.0;
    row
}

fn range_rate_design_row(
    aug_dim: usize,
    clock_drift: usize,
    los_unit: [f64; 3],
    lever_velocity_ecef_mps: [f64; 3],
    gyro_bias_velocity_block: [[f64; 3]; 3],
) -> Vec<f64> {
    let mut row = vec![0.0; aug_dim];
    row[ERROR_VELOCITY_INDEX..ERROR_VELOCITY_INDEX + 3].copy_from_slice(&los_unit);
    let lever_velocity_skew = skew(lever_velocity_ecef_mps);
    for col in 0..3 {
        row[ERROR_ATTITUDE_INDEX + col] = -(los_unit[0] * lever_velocity_skew[0][col]
            + los_unit[1] * lever_velocity_skew[1][col]
            + los_unit[2] * lever_velocity_skew[2][col]);
        row[ERROR_GYRO_BIAS_INDEX + col] = -(los_unit[0] * gyro_bias_velocity_block[0][col]
            + los_unit[1] * gyro_bias_velocity_block[1][col]
            + los_unit[2] * gyro_bias_velocity_block[2][col]);
    }
    row[clock_drift] = 1.0;
    row
}

fn diagonal_covariance(variances: &[f64]) -> Result<Vec<Vec<f64>>, FusionError> {
    if variances.is_empty() {
        return Err(invalid_input("measurement_covariance", "must not be empty"));
    }
    let mut covariance = vec![vec![0.0; variances.len()]; variances.len()];
    for (idx, variance) in variances.iter().enumerate() {
        validate_positive(*variance, "measurement_variance")?;
        covariance[idx][idx] = *variance;
    }
    Ok(covariance)
}

fn map_observables_error(error: ObservablesError) -> FusionError {
    match error {
        ObservablesError::NoEphemeris => invalid_input("ephemeris", "no usable satellite state"),
        ObservablesError::InvalidInput { .. } => {
            invalid_input("observable_state", "must be finite and in range")
        }
        ObservablesError::Ephemeris(crate::Error::Ut1OutsideCoverage(reason)) => {
            FusionError::Ut1OutsideCoverage(reason)
        }
        ObservablesError::Ephemeris(_) => invalid_input("ephemeris", "satellite state failed"),
        ObservablesError::Media(_) => invalid_input("media", "correction failed"),
    }
}

pub(super) const fn augmented_dimension(base_dim: usize) -> usize {
    base_dim + TIGHT_CLOCK_STATE_COUNT
}

pub(super) const fn clock_bias_index(base_dim: usize) -> usize {
    base_dim + TIGHT_CLOCK_BIAS_OFFSET
}

pub(super) const fn clock_drift_index(base_dim: usize) -> usize {
    base_dim + TIGHT_CLOCK_DRIFT_OFFSET
}

#[cfg(test)]
mod tests {
    //! Provenance: tight-coupled GNSS/INS rows follow Groves, Principles of
    //! GNSS, Inertial, and Multisensor Integrated Navigation Systems, 2nd ed.,
    //! Chapter 14.2. Pseudorange-only convergence is checked against the
    //! in-crate SPP solver as an independent snapshot oracle. Doppler rows are
    //! checked against the existing `predict_range_rate_m_s` primitive. The
    //! weak-geometry properties check the information-form identity
    //! `P_plus^-1 = P_minus^-1 + H' R^-1 H`.

    use super::*;
    use crate::astro::constants::earth::WGS84_A_M;
    use crate::fusion::state::{
        covariance_is_positive_semidefinite, ErrorStateLayout, ERROR_STATE_DIMENSION_15,
    };
    use crate::inertial::config::RANDOM_WALK_BIAS_TAU_S;
    use crate::inertial::state::mat3_identity;
    use crate::inertial::{ImuSample, ImuSpec, NavState};
    use crate::observables::pseudorange_transmit_satellite_state;
    use crate::observables::{ObservableState, ObservablesError};
    use crate::spp::{
        Corrections, KlobucharCoeffs, Observation, SolveInputs, SppError, SurfaceMet,
    };
    use crate::{GnssSatelliteId, GnssSystem};
    use nalgebra::{DMatrix, DVector};

    const T0: f64 = 646_229_000.0;
    const SOD: f64 = 200.0;
    const DOY: f64 = 176.0;

    #[derive(Debug, Clone)]
    struct LinearSource {
        t0_j2000_s: f64,
        states: Vec<(GnssSatelliteId, [f64; 3], [f64; 3], f64)>,
    }

    impl LinearSource {
        fn new(t0_j2000_s: f64, states: Vec<(GnssSatelliteId, [f64; 3], [f64; 3], f64)>) -> Self {
            Self { t0_j2000_s, states }
        }
    }

    impl ObservableEphemerisSource for LinearSource {
        fn observable_state_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Result<ObservableState, ObservablesError> {
            let (_, position, velocity, clock_s) = self
                .states
                .iter()
                .find(|(id, _, _, _)| *id == sat)
                .ok_or(ObservablesError::NoEphemeris)?;
            let dt_s = t_j2000_s - self.t0_j2000_s;
            Ok(ObservableState {
                position_ecef_m: [
                    position[0] + velocity[0] * dt_s,
                    position[1] + velocity[1] * dt_s,
                    position[2] + velocity[2] * dt_s,
                ],
                clock_s: Some(*clock_s),
            })
        }
    }

    impl crate::spp::EphemerisSource for LinearSource {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            let (_, position, velocity, clock_s) =
                self.states.iter().find(|(id, _, _, _)| *id == sat)?;
            let dt_s = t_j2000_s - self.t0_j2000_s;
            Some((
                [
                    position[0] + velocity[0] * dt_s,
                    position[1] + velocity[1] * dt_s,
                    position[2] + velocity[2] * dt_s,
                ],
                *clock_s,
            ))
        }
    }

    fn sat(prn: u8) -> GnssSatelliteId {
        GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite id")
    }

    fn normalized(v: [f64; 3]) -> [f64; 3] {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    }

    fn source_from_directions(receiver: [f64; 3], directions: &[[f64; 3]]) -> LinearSource {
        source_from_directions_at_range(receiver, directions, 22_000_000.0)
    }

    fn source_from_directions_at_range(
        receiver: [f64; 3],
        directions: &[[f64; 3]],
        range_m: f64,
    ) -> LinearSource {
        let states = directions
            .iter()
            .enumerate()
            .map(|(idx, direction)| {
                let unit = normalized(*direction);
                (
                    sat((idx + 1) as u8),
                    [
                        receiver[0] + range_m * unit[0],
                        receiver[1] + range_m * unit[1],
                        receiver[2] + range_m * unit[2],
                    ],
                    [0.0; 3],
                    0.0,
                )
            })
            .collect();
        LinearSource::new(T0, states)
    }

    fn tight_epoch_from_source(
        source: &LinearSource,
        receiver: [f64; 3],
        clock_m: f64,
        sigma_m: f64,
    ) -> TightGnssEpoch {
        let observations = source
            .states
            .iter()
            .map(|(satellite_id, _, _, _)| {
                let prediction = transmit_time_satellite_state(
                    source,
                    *satellite_id,
                    receiver,
                    T0,
                    TransmitTimeOptions::default(),
                )
                .expect("satellite state");
                TightGnssObservation::pseudorange(
                    *satellite_id,
                    prediction.geometric_range_m + clock_m,
                    sigma_m,
                )
                .expect("observation")
            })
            .collect();
        TightGnssEpoch::new(T0, observations).expect("tight epoch")
    }

    fn solve_inputs_from_epoch(epoch: &TightGnssEpoch, initial_guess: [f64; 4]) -> SolveInputs {
        SolveInputs {
            observations: epoch
                .observations
                .iter()
                .map(|observation| Observation {
                    satellite_id: observation.satellite_id,
                    pseudorange_m: observation.pseudorange_m,
                })
                .collect(),
            t_rx_j2000_s: epoch.t_j2000_s,
            t_rx_second_of_day_s: SOD,
            day_of_year: DOY,
            initial_guess,
            corrections: Corrections::NONE,
            klobuchar: KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [0.0; 4],
            },
            beidou_klobuchar: None,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: std::collections::BTreeMap::new(),
            met: SurfaceMet::default(),
            robust: None,
            pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
            qzss_clock: crate::spp::QzssClock::Gps,
            troposphere_model: crate::spp::TroposphereModel::Rtklib,
        }
    }

    fn zero_noise_spec() -> ImuSpec {
        ImuSpec::datasheet(
            0.0,
            0.0,
            0.0,
            0.0,
            RANDOM_WALK_BIAS_TAU_S,
            RANDOM_WALK_BIAS_TAU_S,
            None,
            None,
        )
    }

    fn filter_with_config(
        nominal: NavState,
        diagonal: &[f64],
        tight: TightCouplingConfig,
    ) -> InertialFilter {
        filter_with_kind(nominal, diagonal, tight, FusionFilterKind::Ekf)
    }

    fn filter_with_kind(
        nominal: NavState,
        diagonal: &[f64],
        tight: TightCouplingConfig,
        filter_kind: FusionFilterKind,
    ) -> InertialFilter {
        let state = InsFilterState::from_diagonal(nominal, ErrorStateLayout::Fifteen, diagonal)
            .expect("state");
        let mut config =
            super::super::loose::InertialFilterConfig::new(zero_noise_spec()).expect("config");
        config.tight = tight;
        config.filter_kind = filter_kind;
        InertialFilter::with_config(state, config).expect("filter")
    }

    fn tight_config_for_test() -> TightCouplingConfig {
        TightCouplingConfig {
            initial_clock_bias_variance_m2: 1.0e12,
            initial_clock_drift_variance_m2_s2: 1.0e6,
            clock_bias_random_walk_m2_s: 0.0,
            clock_drift_random_walk_m2_s3: 0.0,
            ..TightCouplingConfig::default()
        }
    }

    #[test]
    fn joint_gate_tight_clock_rows_match_literal_linear_model() {
        // SciPy 1.18.1: chi2.ppf(0.99, 2), false-alarm probability 0.01.
        let threshold = 9.210_340_371_976_18;
        for kind in [FusionFilterKind::Ekf, FusionFilterKind::Ukf] {
            for (innovation, accepted) in [([1.0, 2.0], true), ([8.0, 9.0], false)] {
                let nominal =
                    NavState::new(T0, [WGS84_A_M, 0.0, 0.0], [0.0; 3], mat3_identity()).unwrap();
                let mut tight = TightCouplingConfig {
                    light_time: false,
                    sagnac: false,
                    initial_clock_bias_variance_m2: 2.0,
                    initial_clock_drift_variance_m2_s2: 3.0,
                    ..TightCouplingConfig::default()
                };
                if kind == FusionFilterKind::Ekf {
                    tight.update_options.joint_innovation_gate_probability = Some(0.01);
                }
                let mut filter =
                    filter_with_kind(nominal, &[0.0; ERROR_STATE_DIMENSION_15], tight, kind);
                if kind == FusionFilterKind::Ukf {
                    filter
                        .config
                        .ukf_update_options
                        .joint_innovation_gate_probability = Some(0.01);
                }
                // All navigation variances are exactly zero. The only random
                // coordinates are [clock bias, clock drift], with literal
                // H=I, P=diag(2,3), R=diag(1,4), so S=diag(3,7).
                let source = LinearSource::new(
                    T0,
                    vec![(sat(1), [WGS84_A_M + 32.0, 0.0, 0.0], [0.0; 3], 0.0)],
                );
                let mut observation =
                    TightGnssObservation::pseudorange(sat(1), 32.0 + innovation[0], 1.0).unwrap();
                observation.range_rate = Some(TightRangeRateObservation {
                    measured_range_rate_m_s: innovation[1],
                    sigma_m_s: 2.0,
                    satellite_clock_drift_m_s: 0.0,
                });
                let epoch = TightGnssEpoch::new(T0, vec![observation]).unwrap();
                let before_state = filter.state.clone();
                let before_tight = filter.tight.clone();
                let row_gate = Some(super::super::ekf::InnovationGate {
                    threshold_sigma: 3.0,
                    min_rows: 1,
                });
                if kind == FusionFilterKind::Ekf {
                    filter.config.tight.update_options.innovation_gate = row_gate;
                } else {
                    filter.config.ukf_update_options.innovation_gate = row_gate;
                }
                assert_eq!(
                    filter.update_tight(&source, &epoch),
                    Err(invalid_input(
                        "innovation_gate",
                        "per-row and joint gates are mutually exclusive"
                    ))
                );
                assert_eq!(filter.state, before_state);
                assert_eq!(filter.tight, before_tight);
                filter.config.tight.update_options.innovation_gate = None;
                filter.config.ukf_update_options.innovation_gate = None;
                let report = filter.update_tight(&source, &epoch).unwrap();
                let gate = report
                    .ekf
                    .joint_innovation_gate
                    .expect("joint tight report");
                let expected = innovation[0] * innovation[0] / (2.0 + 1.0)
                    + innovation[1] * innovation[1] / (3.0 + 4.0);
                // Clock sigma points subtract predictions at 32 m. Bound
                // their cancellation, weighted covariance and SPD solve by
                // 512 eps times the squared innovation scale.
                let tolerance = 512.0 * f64::EPSILON * expected.max(1.0);
                assert_close(gate.statistic, expected, tolerance);
                assert_close(gate.threshold, threshold, 8.0 * f64::EPSILON * threshold);
                assert_eq!(gate.degrees_of_freedom, 2);
                assert_eq!(gate.false_alarm_probability, 0.01);
                assert_eq!(gate.accepted, accepted);
                assert_eq!(report.applied, accepted);
                assert_eq!(
                    (report.accepted_rows, report.rejected_rows),
                    if accepted { (2, 0) } else { (0, 2) }
                );
                assert_close(report.ekf.innovation_covariance[0][0], 3.0, tolerance);
                assert_close(report.ekf.innovation_covariance[1][1], 7.0, tolerance);
                if !accepted {
                    assert_eq!(filter.state, before_state);
                    assert_eq!(filter.tight, before_tight);
                    assert!(report.ekf.dx.iter().all(|&value| value == 0.0));
                } else {
                    let clock = filter.tight_clock_state().unwrap();
                    assert_close(clock.bias_m, 2.0 * innovation[0] / 3.0, tolerance);
                    assert_close(clock.drift_m_s, 3.0 * innovation[1] / 7.0, tolerance);
                    assert_close(clock.covariance[0][0], 2.0 / 3.0, tolerance);
                    assert_close(clock.covariance[1][1], 12.0 / 7.0, tolerance);
                }
            }
        }
    }

    #[test]
    fn joint_gate_tight_options_validate_probability_and_exclusivity() {
        let gate = super::super::ekf::InnovationGate {
            threshold_sigma: 3.0,
            min_rows: 1,
        };
        let mut tight = TightCouplingConfig::default();
        tight.update_options.innovation_gate = Some(gate);
        tight.update_options.joint_innovation_gate_probability = Some(0.01);
        let expected = invalid_input(
            "innovation_gate",
            "per-row and joint gates are mutually exclusive",
        );
        assert_eq!(tight.validate(), Err(expected.clone()));
        let mut ukf = UkfUpdateOptions {
            innovation_gate: Some(gate),
            joint_innovation_gate_probability: Some(0.01),
            ..UkfUpdateOptions::default()
        };
        assert_eq!(ukf.validate_for_dimension(17), Err(expected));
        tight.update_options.innovation_gate = None;
        ukf.innovation_gate = None;
        for probability in [f64::NAN, f64::INFINITY, -0.01, 0.0, 1.0, 1.01] {
            tight.update_options.joint_innovation_gate_probability = Some(probability);
            ukf.joint_innovation_gate_probability = Some(probability);
            let expected = invalid_input(
                "joint_innovation_gate_probability",
                "must be finite and in (0, 1)",
            );
            assert_eq!(tight.validate(), Err(expected.clone()));
            assert_eq!(ukf.validate_for_dimension(17), Err(expected));
        }
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual:.17e}, expected {expected:.17e}, tolerance {tolerance:.17e}"
        );
    }

    #[test]
    fn range_rate_gyro_bias_row_rotates_imu_to_body_dcm() {
        let nominal = NavState::new(
            T0,
            [WGS84_A_M + 10.0, 20.0, -30.0],
            [0.0; 3],
            mat3_identity(),
        )
        .expect("nominal");
        let state = InsFilterState::from_diagonal(
            nominal,
            ErrorStateLayout::Fifteen,
            &[1.0; ERROR_STATE_DIMENSION_15],
        )
        .expect("state");
        let lever_arm_body_m = [2.0, -3.0, 5.0];
        let imu_to_body = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let kinematics =
            antenna_kinematics(&state, lever_arm_body_m, [0.01, -0.02, 0.03], imu_to_body);
        let los_unit = normalized([0.25, -0.5, 0.75]);
        let row = range_rate_design_row(
            augmented_dimension(ERROR_STATE_DIMENSION_15),
            clock_drift_index(ERROR_STATE_DIMENSION_15),
            los_unit,
            kinematics.lever_velocity_ecef_mps,
            kinematics.gyro_bias_velocity_block,
        );
        let expected_block = inline_rxr(&skew(lever_arm_body_m), &imu_to_body);
        let unrotated_block = skew(lever_arm_body_m);

        for col in 0..3 {
            let expected = -(los_unit[0] * expected_block[0][col]
                + los_unit[1] * expected_block[1][col]
                + los_unit[2] * expected_block[2][col]);
            assert_eq!(
                row[ERROR_GYRO_BIAS_INDEX + col].to_bits(),
                expected.to_bits()
            );
        }
        let unrotated_col0 = -(los_unit[0] * unrotated_block[0][0]
            + los_unit[1] * unrotated_block[1][0]
            + los_unit[2] * unrotated_block[2][0]);
        assert_ne!(
            row[ERROR_GYRO_BIAS_INDEX].to_bits(),
            unrotated_col0.to_bits()
        );
    }

    fn logdet_spd(matrix: &[Vec<f64>]) -> f64 {
        let n = matrix.len();
        let flat = matrix.iter().flatten().copied().collect::<Vec<_>>();
        let dmatrix = DMatrix::from_row_slice(n, n, &flat);
        let cholesky = dmatrix.cholesky().expect("SPD matrix");
        2.0 * cholesky
            .l()
            .diagonal()
            .iter()
            .map(|value| libm::log(*value))
            .sum::<f64>()
    }

    fn position_clock_block(filter: &InertialFilter) -> Vec<Vec<f64>> {
        let base_dim = filter.state.dimension();
        let clock = clock_bias_index(base_dim);
        let indices = [0usize, 1, 2, clock];
        indices
            .iter()
            .map(|row| {
                indices
                    .iter()
                    .map(|col| filter.tight.augmented_covariance[*row][*col])
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    fn position_clock_nees(
        filter: &InertialFilter,
        truth_position_m: [f64; 3],
        truth_clock_m: f64,
    ) -> f64 {
        let block = position_clock_block(filter);
        let flat = block.iter().flatten().copied().collect::<Vec<_>>();
        let covariance = DMatrix::from_row_slice(4, 4, &flat);
        let clock = filter.tight_clock_state().expect("clock");
        let error = DVector::from_vec(vec![
            filter.state().nominal.position_ecef_m[0] - truth_position_m[0],
            filter.state().nominal.position_ecef_m[1] - truth_position_m[1],
            filter.state().nominal.position_ecef_m[2] - truth_position_m[2],
            clock.bias_m - truth_clock_m,
        ]);
        let solved = covariance
            .cholesky()
            .expect("posterior covariance SPD")
            .solve(&error);
        error.dot(&solved)
    }

    fn snapshot_position_clock_covariance(
        source: &LinearSource,
        receiver: [f64; 3],
        epoch: &TightGnssEpoch,
    ) -> Vec<Vec<f64>> {
        let mut normal = DMatrix::<f64>::zeros(4, 4);
        for observation in &epoch.observations {
            let prediction = transmit_time_satellite_state(
                source,
                observation.satellite_id,
                receiver,
                epoch.t_j2000_s,
                TransmitTimeOptions::default(),
            )
            .expect("satellite state");
            let h = [
                prediction.los_unit[0],
                prediction.los_unit[1],
                prediction.los_unit[2],
                1.0,
            ];
            let inv_var = 1.0 / (observation.pseudorange_sigma_m * observation.pseudorange_sigma_m);
            for row in 0..4 {
                for col in 0..4 {
                    normal[(row, col)] += h[row] * h[col] * inv_var;
                }
            }
        }
        let covariance = normal.try_inverse().expect("full-rank snapshot");
        (0..4)
            .map(|row| (0..4).map(|col| covariance[(row, col)]).collect())
            .collect()
    }

    #[test]
    fn pseudorange_only_update_matches_spp_clock_oracle_with_frozen_ins_prior() {
        let receiver = [WGS84_A_M, 0.0, 0.0];
        let directions = [
            [1.0, 0.0, 0.0],
            [0.82, 0.42, 0.39],
            [0.83, -0.46, 0.31],
            [0.90, 0.18, -0.40],
            [0.78, -0.25, -0.58],
        ];
        let clock_m = 12.5;
        let source = source_from_directions(receiver, &directions);
        let epoch = tight_epoch_from_source(&source, receiver, clock_m, 1.0);
        let inputs = solve_inputs_from_epoch(&epoch, [receiver[0], receiver[1], receiver[2], 0.0]);
        let spp = crate::spp::solve(&source, &inputs, false).expect("SPP solution");

        let spp_position = spp.position.as_array();
        let nominal = NavState::new(T0, spp_position, [0.0; 3], mat3_identity()).expect("nominal");
        let diagonal = vec![0.0; ERROR_STATE_DIMENSION_15];
        let mut filter = filter_with_config(nominal, &diagonal, tight_config_for_test());

        let update = filter.update_tight(&source, &epoch).expect("tight update");

        assert!(update.applied);
        for (got, expected) in filter
            .state()
            .nominal
            .position_ecef_m
            .iter()
            .zip(spp_position)
        {
            assert_close(*got, expected, 1.0e-6);
        }
        let clock = filter.tight_clock_state().expect("clock");
        assert_close(clock.bias_m, spp.rx_clock_s * C_M_S, 1.0e-5);
    }

    #[test]
    fn doppler_row_uses_range_rate_predictor_geometry_bits() {
        let receiver = [WGS84_A_M, 0.0, 0.0];
        let satellite_id = sat(1);
        let source = LinearSource::new(
            T0,
            vec![(
                satellite_id,
                [WGS84_A_M + 22_000_000.0, 1_000_000.0, 2_000_000.0],
                [120.0, -40.0, 30.0],
                0.0,
            )],
        );
        // The rows read the satellite at the transmission epoch of its pseudorange, placed
        // as RTKLIB `satposs` places it, unrotated.
        let pseudorange_m = transmit_time_satellite_state(
            &source,
            satellite_id,
            receiver,
            T0,
            TransmitTimeOptions::default(),
        )
        .expect("satellite state")
        .geometric_range_m;
        let t_tx = pseudorange_transmit_epoch_j2000_s(&source, satellite_id, T0, pseudorange_m)
            .expect("placed transmission epoch");
        let sat_state =
            pseudorange_transmit_satellite_state(&source, satellite_id, receiver, T0, t_tx, true)
                .expect("placed satellite state");
        let measured_receiver = ReceiverVelocityState {
            position_m: receiver,
            velocity_m_s: [5.0, -2.0, 1.0],
            clock_drift_m_s: 0.25,
        };
        let velocity_observation = VelocityObservation {
            sat: satellite_id,
            satellite_position_m: sat_state.position_ecef_m,
            satellite_velocity_m_s: sat_state.velocity_m_s,
            measured_range_rate_m_s: 0.0,
            sigma_m_s: 0.05,
            satellite_clock_drift_m_s: 0.01,
        };
        let measured = predict_range_rate_m_s(&velocity_observation, measured_receiver)
            .expect("measured range rate")
            .range_rate_m_s;
        let observation = TightGnssObservation {
            satellite_id,
            pseudorange_m,
            pseudorange_sigma_m: 2.0,
            range_rate: Some(TightRangeRateObservation {
                measured_range_rate_m_s: measured,
                sigma_m_s: 0.05,
                satellite_clock_drift_m_s: 0.01,
            }),
            carrier_phase: None,
            ionosphere_delay_m: 0.0,
            troposphere_delay_m: 0.0,
        };
        let epoch = TightGnssEpoch::new(T0, vec![observation]).expect("epoch");
        let nominal = NavState::new(T0, receiver, [0.0; 3], mat3_identity()).expect("nominal");
        let filter = filter_with_config(
            nominal,
            &[1.0; ERROR_STATE_DIMENSION_15],
            tight_config_for_test(),
        );
        let correction = tight_coupling_correction(
            &source,
            filter.state(),
            &filter.tight,
            &epoch,
            filter.config.tight,
            filter.config.imu_to_body_dcm,
            [0.0; 3],
        )
        .expect("correction");
        let predicted_at_nominal = predict_range_rate_m_s(
            &VelocityObservation {
                measured_range_rate_m_s: measured,
                ..velocity_observation
            },
            ReceiverVelocityState {
                position_m: receiver,
                velocity_m_s: [0.0; 3],
                clock_drift_m_s: 0.0,
            },
        )
        .expect("nominal range rate");

        let doppler_row = &correction.design[1];
        for axis in 0..3 {
            assert_eq!(
                doppler_row[ERROR_VELOCITY_INDEX + axis].to_bits(),
                predicted_at_nominal.los_unit[axis].to_bits()
            );
        }
        assert_eq!(
            doppler_row[clock_drift_index(filter.state.dimension())].to_bits(),
            1.0_f64.to_bits()
        );
        // The row adds the rate of the code row's first-order Sagnac term, worked here by
        // hand for the nominal receiver, which does not move:
        // omega / c * (vs_x rr_y - vs_y rr_x).
        let sv = sat_state.velocity_m_s;
        let sagnac_rate_m_s = crate::constants::OMEGA_E_DOT_RAD_S / crate::constants::C_M_S
            * (sv[0] * receiver[1] - sv[1] * receiver[0]);
        assert!(sagnac_rate_m_s.abs() > 1.0e-6, "{sagnac_rate_m_s}");
        assert_eq!(
            correction.innovation[1].to_bits(),
            (measured - (predicted_at_nominal.range_rate_m_s + sagnac_rate_m_s)).to_bits()
        );
    }

    #[derive(Debug, Clone)]
    struct MovingClockSource {
        t0_j2000_s: f64,
        states: Vec<MovingClockState>,
    }

    #[derive(Debug, Clone, Copy)]
    struct MovingClockState {
        satellite_id: GnssSatelliteId,
        position_ecef_m: [f64; 3],
        velocity_ecef_m_s: [f64; 3],
        clock_s: f64,
        clock_drift_s_s: f64,
    }

    impl ObservableEphemerisSource for MovingClockSource {
        fn observable_state_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Result<ObservableState, ObservablesError> {
            let state = self
                .states
                .iter()
                .find(|state| state.satellite_id == sat)
                .ok_or(ObservablesError::NoEphemeris)?;
            let dt_s = t_j2000_s - self.t0_j2000_s;
            Ok(ObservableState {
                position_ecef_m: [
                    state.position_ecef_m[0] + state.velocity_ecef_m_s[0] * dt_s,
                    state.position_ecef_m[1] + state.velocity_ecef_m_s[1] * dt_s,
                    state.position_ecef_m[2] + state.velocity_ecef_m_s[2] * dt_s,
                ],
                clock_s: Some(state.clock_s + state.clock_drift_s_s * dt_s),
            })
        }
    }

    impl crate::spp::EphemerisSource for MovingClockSource {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            let state = self.states.iter().find(|state| state.satellite_id == sat)?;
            let dt_s = t_j2000_s - self.t0_j2000_s;
            Some((
                [
                    state.position_ecef_m[0] + state.velocity_ecef_m_s[0] * dt_s,
                    state.position_ecef_m[1] + state.velocity_ecef_m_s[1] * dt_s,
                    state.position_ecef_m[2] + state.velocity_ecef_m_s[2] * dt_s,
                ],
                state.clock_s + state.clock_drift_s_s * dt_s,
            ))
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct CodeOracleTerms {
        geometric_m: f64,
        satellite_clock_m: f64,
        ionosphere_m: f64,
        troposphere_m: f64,
        total_m: f64,
    }

    impl CodeOracleTerms {
        fn from_spp_model(
            source: &MovingClockSource,
            sat: GnssSatelliteId,
            receiver: [f64; 3],
            pseudorange_m: f64,
            ionosphere_m: f64,
            troposphere_m: f64,
            receiver_clock_m: f64,
        ) -> Self {
            let glonass_channels = std::collections::BTreeMap::new();
            let met = SurfaceMet::default();
            let env = SatModelEnv {
                eph: source,
                t_rx_j2000_s: T0,
                receive_epoch: None,
                t_rx_second_of_day_s: SOD,
                day_of_year: DOY,
                corrections: Corrections::NONE,
                met: met.for_solve(),
                troposphere_model: crate::spp::TroposphereModel::Rtklib,
                glonass_channels: &glonass_channels,
                model: SppModelRecipe::reference(),
                pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
                placement_pseudoranges_m: None,
            };
            let model = crate::spp::sat_model(
                &env,
                sat,
                receiver,
                0.0,
                pseudorange_m,
                SppIonosphere::Klobuchar(KlobucharCoeffs {
                    alpha: [0.0; 4],
                    beta: [0.0; 4],
                }),
            )
            .expect("SPP model");
            let geometric_m = norm3(sub3(model.sat_rot_ecef_m, receiver));
            let satellite_clock_m = model.p_hat_m - geometric_m;
            let total_m = model.p_hat_m + receiver_clock_m + ionosphere_m + troposphere_m;
            Self {
                geometric_m,
                satellite_clock_m,
                ionosphere_m,
                troposphere_m,
                total_m,
            }
        }

        fn from_observable_model(
            source: &MovingClockSource,
            sat: GnssSatelliteId,
            receiver: [f64; 3],
            ionosphere_m: f64,
            troposphere_m: f64,
            receiver_clock_m: f64,
        ) -> Self {
            let prediction = transmit_time_satellite_state(
                source,
                sat,
                receiver,
                T0,
                TransmitTimeOptions::default(),
            )
            .expect("observable model");
            let satellite_clock_m = -C_M_S * prediction.clock_s.expect("satellite clock");
            let total_m = prediction.geometric_range_m
                + satellite_clock_m
                + receiver_clock_m
                + ionosphere_m
                + troposphere_m;
            Self {
                geometric_m: prediction.geometric_range_m,
                satellite_clock_m,
                ionosphere_m,
                troposphere_m,
                total_m,
            }
        }

        fn tight_total_m(
            source: &MovingClockSource,
            sat: GnssSatelliteId,
            receiver: [f64; 3],
            pseudorange_m: f64,
            ionosphere_m: f64,
            troposphere_m: f64,
            receiver_clock_m: f64,
        ) -> f64 {
            let prediction = tight_code_satellite_prediction(
                source,
                sat,
                receiver,
                T0,
                pseudorange_m,
                TransmitTimeOptions::default(),
            )
            .expect("tight code model");
            prediction.clock_corrected_range_m + receiver_clock_m + ionosphere_m + troposphere_m
        }
    }

    #[test]
    fn synthetic_code_oracle_pins_tight_to_spp_residual_surface() {
        let receiver = [WGS84_A_M, 0.0, 0.0];
        let rows = [
            (
                "high-elevation",
                sat(1),
                20_800_000.0,
                normalized([0.96, 0.17, 0.23]),
                [220.0, -680.0, 120.0],
                2.0e-5,
                2.0e-10,
                1.25,
                2.40,
            ),
            (
                "low-elevation",
                sat(2),
                24_200_000.0,
                normalized([0.09, 0.98, 0.18]),
                [-180.0, 1120.0, -460.0],
                -1.0e-5,
                -4.0e-10,
                5.75,
                8.80,
            ),
            (
                "fast-moving",
                sat(3),
                25_400_000.0,
                normalized([0.34, -0.73, 0.59]),
                [28_400.0, -31_200.0, 16_400.0],
                1.5e-5,
                1.2e-8,
                3.40,
                4.65,
            ),
        ];
        let source = MovingClockSource {
            t0_j2000_s: T0,
            states: rows
                .iter()
                .map(
                    |(
                        _label,
                        satellite_id,
                        range_m,
                        direction,
                        velocity_m_s,
                        clock_s,
                        clock_drift_s_s,
                        _iono_m,
                        _tropo_m,
                    )| {
                        MovingClockState {
                            satellite_id: *satellite_id,
                            position_ecef_m: [
                                receiver[0] + range_m * direction[0],
                                receiver[1] + range_m * direction[1],
                                receiver[2] + range_m * direction[2],
                            ],
                            velocity_ecef_m_s: *velocity_m_s,
                            clock_s: *clock_s,
                            clock_drift_s_s: *clock_drift_s_s,
                        }
                    },
                )
                .collect(),
        };
        let receiver_clock_m = 43.25;
        let mut max_observable_minus_spp_m = 0.0_f64;

        for (
            label,
            satellite_id,
            range_m,
            _direction,
            _velocity_m_s,
            _clock_s,
            _clock_drift_s_s,
            ionosphere_m,
            troposphere_m,
        ) in rows
        {
            let pseudorange_m = range_m + receiver_clock_m + ionosphere_m + troposphere_m + 11.0;
            let spp = CodeOracleTerms::from_spp_model(
                &source,
                satellite_id,
                receiver,
                pseudorange_m,
                ionosphere_m,
                troposphere_m,
                receiver_clock_m,
            );
            let observable = CodeOracleTerms::from_observable_model(
                &source,
                satellite_id,
                receiver,
                ionosphere_m,
                troposphere_m,
                receiver_clock_m,
            );
            let tight_total_m = CodeOracleTerms::tight_total_m(
                &source,
                satellite_id,
                receiver,
                pseudorange_m,
                ionosphere_m,
                troposphere_m,
                receiver_clock_m,
            );
            let geom_delta_m = observable.geometric_m - spp.geometric_m;
            let sat_clock_delta_m = observable.satellite_clock_m - spp.satellite_clock_m;
            let media_delta_m = (observable.ionosphere_m + observable.troposphere_m)
                - (spp.ionosphere_m + spp.troposphere_m);
            let total_delta_m = observable.total_m - spp.total_m;
            eprintln!(
                "tight C1C oracle {label}: geom_delta_m={geom_delta_m:.9e} \
                 sat_clock_delta_m={sat_clock_delta_m:.9e} media_delta_m={media_delta_m:.9e} \
                 total_delta_m={total_delta_m:.9e}"
            );
            max_observable_minus_spp_m = max_observable_minus_spp_m.max(total_delta_m.abs());
            assert_eq!(tight_total_m.to_bits(), spp.total_m.to_bits(), "{label}");
        }

        assert!(
            max_observable_minus_spp_m > 1.0e-3,
            "synthetic oracle should expose the pre-unification discrepancy"
        );
    }

    #[test]
    fn tight_rows_match_closed_loop_finite_difference_signs() {
        let receiver = [WGS84_A_M + 8.0, -3.0, 2.0];
        let satellite_id = sat(1);
        let source = LinearSource::new(
            T0,
            vec![(
                satellite_id,
                [WGS84_A_M + 8_000.0, 900.0, -1_200.0],
                [12.0, -7.0, 3.0],
                0.0,
            )],
        );
        let observation = TightGnssObservation {
            satellite_id,
            pseudorange_m: 8_125.25,
            pseudorange_sigma_m: 0.5,
            range_rate: Some(TightRangeRateObservation {
                measured_range_rate_m_s: -4.25,
                sigma_m_s: 0.125,
                satellite_clock_drift_m_s: 0.03125,
            }),
            carrier_phase: None,
            ionosphere_delay_m: 0.125,
            troposphere_delay_m: -0.0625,
        };
        let epoch = TightGnssEpoch::new(T0, vec![observation]).expect("epoch");
        let nominal =
            NavState::new(T0, receiver, [1.5, -0.75, 0.375], mat3_identity()).expect("nominal");
        let config = TightCouplingConfig {
            lever_arm_body_m: [1.25, -0.5, 0.75],
            light_time: false,
            sagnac: false,
            ..tight_config_for_test()
        };
        let filter = filter_with_config(nominal, &[1.0; ERROR_STATE_DIMENSION_15], config);
        let body_rate_wrt_ecef_rps = [0.01, -0.02, 0.03];
        let correction = tight_coupling_correction(
            &source,
            filter.state(),
            &filter.tight,
            &epoch,
            config,
            filter.config.imu_to_body_dcm,
            body_rate_wrt_ecef_rps,
        )
        .expect("correction");
        let reference_prediction = tight_measurement_predictions(
            &source,
            filter.state(),
            filter.tight.clock_bias_m,
            filter.tight.clock_drift_m_s,
            &epoch,
            config,
            body_rate_wrt_ecef_rps,
        )
        .expect("prediction");
        let base_dim = filter.state.dimension();
        let checks = [
            (0usize, ERROR_POSITION_INDEX, 1.0e-3),
            (0, ERROR_ATTITUDE_INDEX + 2, 1.0e-3),
            (0, clock_bias_index(base_dim), 1.0e-3),
            (1, ERROR_VELOCITY_INDEX + 1, 1.0e-3),
            (1, ERROR_GYRO_BIAS_INDEX + 2, 1.0e-3),
            (1, clock_drift_index(base_dim), 1.0e-3),
        ];

        for (row, column, step) in checks {
            let mut plus_dx = vec![0.0; augmented_dimension(base_dim)];
            plus_dx[column] = step;
            let plus = tight_sigma_measurement_residual(
                &source,
                filter.state(),
                &filter.tight,
                &epoch,
                config,
                body_rate_wrt_ecef_rps,
                &reference_prediction,
                &plus_dx,
            )
            .expect("plus residual");
            let mut minus_dx = vec![0.0; augmented_dimension(base_dim)];
            minus_dx[column] = -step;
            let minus = tight_sigma_measurement_residual(
                &source,
                filter.state(),
                &filter.tight,
                &epoch,
                config,
                body_rate_wrt_ecef_rps,
                &reference_prediction,
                &minus_dx,
            )
            .expect("minus residual");
            let derivative = (plus[row] - minus[row]) / (2.0 * step);
            let expected = correction.design[row][column];
            assert!(
                (derivative - expected).abs() <= 5.0e-7,
                "row {row}, column {column}, derivative {derivative:.17e}, expected {expected:.17e}"
            );
        }
    }

    #[test]
    fn singular_snapshot_geometry_keeps_unobserved_prior_covariance() {
        let receiver = [WGS84_A_M, 0.0, 0.0];
        let directions = [[1.0, 0.0, 0.0]; 5];
        let source = source_from_directions(receiver, &directions);
        let epoch = tight_epoch_from_source(&source, receiver, 0.0, 1.0);
        let inputs = solve_inputs_from_epoch(&epoch, [receiver[0], receiver[1], receiver[2], 0.0]);
        assert!(matches!(
            crate::spp::solve(&source, &inputs, false),
            Err(SppError::Singular(_))
        ));

        let nominal = NavState::new(T0, receiver, [0.0; 3], mat3_identity()).expect("nominal");
        let mut diagonal = vec![1.0e-6; ERROR_STATE_DIMENSION_15];
        diagonal[ERROR_POSITION_INDEX] = 100.0;
        diagonal[ERROR_POSITION_INDEX + 1] = 225.0;
        diagonal[ERROR_POSITION_INDEX + 2] = 400.0;
        let mut filter = filter_with_config(nominal, &diagonal, tight_config_for_test());
        let prior_y = filter.state.covariance[ERROR_POSITION_INDEX + 1][ERROR_POSITION_INDEX + 1];
        let prior_z = filter.state.covariance[ERROR_POSITION_INDEX + 2][ERROR_POSITION_INDEX + 2];

        let update = filter.update_tight(&source, &epoch).expect("tight update");

        assert!(update.applied);
        assert!(covariance_is_positive_semidefinite(&filter.state.covariance).expect("PSD"));
        assert_eq!(
            filter.state.covariance[ERROR_POSITION_INDEX + 1][ERROR_POSITION_INDEX + 1].to_bits(),
            prior_y.to_bits()
        );
        assert_eq!(
            filter.state.covariance[ERROR_POSITION_INDEX + 2][ERROR_POSITION_INDEX + 2].to_bits(),
            prior_z.to_bits()
        );
        assert!(filter
            .state
            .nominal
            .position_ecef_m
            .iter()
            .all(|value| value.is_finite() && value.abs() < 1.0e8));
    }

    /// Like an SSR source outside the UT1 table: one satellite's state is
    /// refused under `Strict` and accepted with a reported departure under
    /// `Permissive`.
    struct Ut1PolicySource {
        inner: LinearSource,
        satellite: GnssSatelliteId,
        mode: crate::astro::time::ValidityMode,
    }

    impl ObservableEphemerisSource for Ut1PolicySource {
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
            use crate::astro::time::{DegradeReason, Validated, ValidityMode};
            let state = self.inner.observable_state_at_j2000_s(sat, t_j2000_s)?;
            if sat != self.satellite {
                return Ok(Validated::ok(state));
            }
            match self.mode {
                ValidityMode::Strict => Err(ObservablesError::Ephemeris(
                    crate::Error::Ut1OutsideCoverage(DegradeReason::AfterCoverage),
                )),
                ValidityMode::Permissive => {
                    Ok(Validated::degraded(state, DegradeReason::AfterCoverage))
                }
            }
        }
    }

    #[test]
    fn tight_update_fails_on_a_ut1_refusal_and_reports_a_departure() {
        use crate::astro::time::{DegradeReason, ValidityMode};
        let receiver = [WGS84_A_M, 0.0, 0.0];
        let directions = [
            [0.85, 0.20, 0.49],
            [0.60, -0.62, 0.50],
            [0.70, 0.62, -0.35],
            [0.92, -0.15, -0.36],
            [0.40, 0.10, 0.91],
        ];
        let source = source_from_directions(receiver, &directions);
        let epoch = tight_epoch_from_source(&source, receiver, 0.0, 1.0);
        let refused = source.states[0].0;
        let policy = |mode| Ut1PolicySource {
            inner: source_from_directions(receiver, &directions),
            satellite: refused,
            mode,
        };
        let nominal = NavState::new(T0, receiver, [0.0; 3], mat3_identity()).expect("nominal");
        let diagonal = vec![1.0; ERROR_STATE_DIMENSION_15];

        for light_time in [true, false] {
            let config = TightCouplingConfig {
                light_time,
                ..tight_config_for_test()
            };
            let fresh = || filter_with_config(nominal, &diagonal, config);

            // Strict: the refusal is its own error and the filter is unchanged.
            let mut strict = fresh();
            let before = strict.clone();
            assert_eq!(
                strict.update_tight(&policy(ValidityMode::Strict), &epoch),
                Err(FusionError::Ut1OutsideCoverage(
                    DegradeReason::AfterCoverage
                ))
            );
            assert_eq!(strict, before);

            // Permissive: the same update as in coverage, with the departure.
            let mut plain = fresh();
            let plain_update = plain
                .update_tight(&source, &epoch)
                .expect("in-table update");
            assert_eq!(plain_update.ut1_degraded, None);
            let mut permissive = fresh();
            let permissive_update = permissive
                .update_tight(&policy(ValidityMode::Permissive), &epoch)
                .expect("permissive update");
            assert_eq!(
                permissive_update.ut1_degraded,
                Some(DegradeReason::AfterCoverage)
            );
            assert_eq!(permissive_update.ekf, plain_update.ekf);
            assert_eq!(permissive.state, plain.state);
        }
    }

    #[test]
    fn high_dop_fused_covariance_has_lower_logdet_than_snapshot() {
        let receiver = [WGS84_A_M, 0.0, 0.0];
        let directions = [
            [0.44974122498328417, -0.8581153514788689, 0.2477314556265159],
            [0.20081904418348107, 0.5332143328087052, 0.8217993591994339],
            [0.43760604888398824, -0.4903647504582244, 0.7536865114145189],
            [
                0.2148508784686108,
                -0.9558725523345635,
                -0.20036657334663732,
            ],
            [0.30949187488876595, 0.3289789392404428, 0.8921813923827763],
        ];
        let source = source_from_directions(receiver, &directions);
        let epoch = tight_epoch_from_source(&source, receiver, 0.0, 1.0);
        let inputs = solve_inputs_from_epoch(&epoch, [receiver[0], receiver[1], receiver[2], 0.0]);
        let spp = crate::spp::solve(&source, &inputs, false).expect("SPP solution");
        assert_eq!(
            spp.geometry_quality.tier,
            crate::geometry_quality::ObservabilityTier::Weak
        );
        let snapshot_covariance = snapshot_position_clock_covariance(&source, receiver, &epoch);
        let snapshot_logdet = logdet_spd(&snapshot_covariance);

        let nominal = NavState::new(T0, receiver, [0.0; 3], mat3_identity()).expect("nominal");
        let mut diagonal = vec![1.0; ERROR_STATE_DIMENSION_15];
        for axis in 0..3 {
            diagonal[ERROR_POSITION_INDEX + axis] = 1.0e8;
        }
        let mut filter = filter_with_config(nominal, &diagonal, tight_config_for_test());

        filter.update_tight(&source, &epoch).expect("tight update");

        let fused_logdet = logdet_spd(&position_clock_block(&filter));
        assert!(
            fused_logdet < snapshot_logdet,
            "fused {fused_logdet:.17e}, snapshot {snapshot_logdet:.17e}"
        );
    }

    #[test]
    fn close_range_tight_ukf_nees_is_no_worse_than_ekf() {
        let truth_position = [WGS84_A_M + 10.0, 20.0, -15.0];
        let nominal_position = [
            truth_position[0] + 8.0,
            truth_position[1] - 6.0,
            truth_position[2] + 5.0,
        ];
        let directions = [
            [1.0, 0.0, 0.0],
            [-0.8, 0.5, 0.2],
            [0.2, 1.0, -0.1],
            [-0.2, -0.9, 0.4],
            [0.1, 0.2, 1.0],
            [-0.3, 0.1, -1.0],
        ];
        let source = source_from_directions_at_range(truth_position, &directions, 80.0);
        let truth_clock_m = 3.0;
        let observations = source
            .states
            .iter()
            .map(|(satellite_id, _, _, _)| {
                let prediction = transmit_time_satellite_state(
                    &source,
                    *satellite_id,
                    truth_position,
                    T0,
                    TransmitTimeOptions {
                        light_time: false,
                        sagnac: false,
                        extrapolate: false,
                    },
                )
                .expect("truth prediction");
                TightGnssObservation::pseudorange(
                    *satellite_id,
                    prediction.geometric_range_m + truth_clock_m,
                    0.25,
                )
                .expect("observation")
            })
            .collect::<Vec<_>>();
        let epoch = TightGnssEpoch::new(T0, observations).expect("epoch");
        let nominal =
            NavState::new(T0, nominal_position, [0.0; 3], mat3_identity()).expect("nominal");
        let mut diagonal = vec![1.0e-6; ERROR_STATE_DIMENSION_15];
        for axis in 0..3 {
            diagonal[ERROR_POSITION_INDEX + axis] = 100.0;
        }
        let tight = TightCouplingConfig {
            light_time: false,
            sagnac: false,
            initial_clock_bias_variance_m2: 100.0,
            initial_clock_drift_variance_m2_s2: 1.0e-6,
            clock_bias_random_walk_m2_s: 0.0,
            clock_drift_random_walk_m2_s3: 0.0,
            ..TightCouplingConfig::default()
        };
        let mut ekf = filter_with_kind(nominal, &diagonal, tight, FusionFilterKind::Ekf);
        let mut ukf = filter_with_kind(nominal, &diagonal, tight, FusionFilterKind::Ukf);

        ekf.update_tight(&source, &epoch).expect("ekf update");
        ukf.update_tight(&source, &epoch).expect("ukf update");

        let ekf_nees = position_clock_nees(&ekf, truth_position, truth_clock_m);
        let ukf_nees = position_clock_nees(&ukf, truth_position, truth_clock_m);
        assert!(
            ukf_nees <= ekf_nees,
            "UKF NEES {ukf_nees:.17e}, EKF NEES {ekf_nees:.17e}"
        );
    }

    #[test]
    fn outage_growth_and_single_satellite_observed_direction_update() {
        let receiver = [WGS84_A_M, 0.0, 0.0];
        let nominal = NavState::new(T0, receiver, [0.0; 3], mat3_identity()).expect("nominal");
        let diagonal = vec![1.0; ERROR_STATE_DIMENSION_15];
        let state = InsFilterState::from_diagonal(nominal, ErrorStateLayout::Fifteen, &diagonal)
            .expect("state");
        let spec = ImuSpec::datasheet(0.02, 0.001, 0.004, 2.0e-4, 300.0, 300.0, None, None);
        let mut config = super::super::loose::InertialFilterConfig::new(spec).expect("config");
        config.tight = TightCouplingConfig {
            light_time: false,
            sagnac: false,
            initial_clock_bias_variance_m2: 100.0,
            initial_clock_drift_variance_m2_s2: 1.0,
            clock_bias_random_walk_m2_s: 4.0,
            clock_drift_random_walk_m2_s3: 0.25,
            ..TightCouplingConfig::default()
        };
        let mut filter = InertialFilter::with_config(state, config).expect("filter");
        let mut previous_logdet = logdet_spd(&filter.tight.augmented_covariance);

        for step in 1..=3 {
            filter
                .propagate(ImuSample::increment(
                    T0 + step as f64,
                    [0.0; 3],
                    [0.0; 3],
                    1.0,
                ))
                .expect("propagate");
            let next_logdet = logdet_spd(&filter.tight.augmented_covariance);
            assert!(
                next_logdet > previous_logdet,
                "step {step} logdet {next_logdet:.17e} <= {previous_logdet:.17e}"
            );
            previous_logdet = next_logdet;
        }

        let current_position = filter.state.nominal.position_ecef_m;
        let satellite_id = sat(1);
        let source = LinearSource::new(
            filter.state.nominal.t_j2000_s,
            vec![(
                satellite_id,
                [
                    current_position[0] + 22_000_000.0,
                    current_position[1],
                    current_position[2],
                ],
                [0.0; 3],
                0.0,
            )],
        );
        let prediction = transmit_time_satellite_state(
            &source,
            satellite_id,
            current_position,
            filter.state.nominal.t_j2000_s,
            TransmitTimeOptions {
                light_time: false,
                sagnac: false,
                extrapolate: false,
            },
        )
        .expect("satellite state");
        let clock = filter.tight_clock_state().expect("clock");
        let epoch = TightGnssEpoch::new(
            filter.state.nominal.t_j2000_s,
            vec![TightGnssObservation::pseudorange(
                satellite_id,
                prediction.geometric_range_m + clock.bias_m,
                0.5,
            )
            .expect("observation")],
        )
        .expect("epoch");
        let pre = filter.state.covariance.clone();

        filter
            .update_tight(&source, &epoch)
            .expect("single-sat update");

        assert!(
            filter.state.covariance[ERROR_POSITION_INDEX][ERROR_POSITION_INDEX]
                < pre[ERROR_POSITION_INDEX][ERROR_POSITION_INDEX]
        );
        for axis in [1usize, 2] {
            assert_eq!(
                filter.state.covariance[ERROR_POSITION_INDEX + axis][ERROR_POSITION_INDEX + axis]
                    .to_bits(),
                pre[ERROR_POSITION_INDEX + axis][ERROR_POSITION_INDEX + axis].to_bits()
            );
        }
    }
}
