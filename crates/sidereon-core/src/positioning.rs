//! Single-point positioning and GNSS geometry diagnostics.

use crate::astro::constants::time::{SECONDS_PER_DAY, SECONDS_PER_DAY_I64, TT_MINUS_TAI_S};
use crate::astro::time::civil::{J2000_JULIAN_DAY_NUMBER, J2000_NOON_OFFSET_S};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::constants::C_M_S;
pub use crate::dop::{dop, Dop, DopError, LineOfSight};
use crate::id::GnssSystem;
use crate::observables::{ObservableEphemerisSource, ObservableState, ObservablesError};
pub use crate::quality::{
    spp_robust_fde_driver, FdeError, FdeOptions, FdeResult, FdeSppError, FdeSppOptions,
    FdeUnresolved, FdeUnresolvedReason,
};
use crate::rinex::observations::{pseudoranges, ObsEpochTime, ObservationFile, SignalPolicy};
use crate::rinex_nav::BroadcastEphemeris;
use crate::rtcm::{self, MsmKind};
use crate::sbas::SbasIonoGrid;
use crate::sp3::Sp3;
pub use crate::spp::rtklib::{
    solve_rtklib, RtklibFaultExclusion, RtklibSppError, RtklibSppOptions, RtklibSppSolution,
};
#[cfg(sidereon_repo_tests)]
#[doc(hidden)]
pub use crate::spp::solve_trust_region_with_doppler_velocity;
pub use crate::spp::NequickGArithmeticSource;
#[doc(hidden)]
pub use crate::spp::RtklibPreciseState;
pub use crate::spp::{
    residual_rms, solve, solve_broadcast, solve_doppler_velocity, solve_spp_batch_parallel,
    solve_spp_batch_serial, solve_with_doppler_velocity, solve_with_doppler_velocity_with_options,
    solve_with_doppler_velocity_with_policy, solve_with_exact_epoch,
    solve_with_exact_epoch_and_policy, solve_with_fallback, solve_with_fallback_with_options,
    solve_with_placement_pseudoranges, solve_with_placement_pseudoranges_and_policy,
    solve_with_policy, solve_with_solver, solve_with_solver_and_policy, AppliedIonosphere,
    BroadcastIonosphere, BroadcastReason, ClockRelativity, Corrections, DopplerEarthRotation,
    DopplerObservation, DopplerVelocityInputs, DopplerVelocityOptions, EphemerisSource,
    ExactSolveInputs, FallbackError, FallbackOptions, FallbackPolicyError, FixSource,
    GalileoIonosphereModel, GalileoNequickCoeffs, KlobucharArea, KlobucharCoeffs, NavicL1Klobuchar,
    Observation, PseudorangeCode, QzssClock, ReceiverSolution, RejectedSat, RejectionReason,
    RobustConfig, SolutionMetadata, SolveInputs, SolvePolicy, SolvePolicyError, SourcedSolution,
    SppDopplerSolution, SppError, SppInputErrorKind, SppPlacementOptions, SurfaceMet,
    TroposphereModel, DEFAULT_HUBER_K, DEFAULT_ROBUST_MAX_OUTER, DEFAULT_ROBUST_OUTER_TOL_M,
    DEFAULT_ROBUST_SCALE_FLOOR_M, DEFAULT_WITH_GEODETIC, ELEVATION_MASK_RAD,
    MAX_COARSE_SEARCH_SEEDS, TRANSMIT_TIME_ITERATIONS,
};
pub use crate::static_positioning::{
    solve_static, StaticClockBias, StaticCovariance, StaticEpoch, StaticEpochInfluence,
    StaticInfluenceStatus, StaticResidual, StaticSatelliteBatchInfluence, StaticSatelliteInfluence,
    StaticSolution, StaticSolutionMetadata, StaticSolveError, StaticSolveOptions,
};
pub use crate::static_reference_station::{
    solve_static_reference_station_rinex, StaticReferenceCarrierRinexOptions,
    StaticReferenceCarrierSolution, StaticReferenceCodeSolution, StaticReferenceEpochDiagnostic,
    StaticReferenceFixStatus, StaticReferenceModeError, StaticReferenceModeReport,
    StaticReferenceModeStatus, StaticReferenceStationCovariance, StaticReferenceStationError,
    StaticReferenceStationMode, StaticReferenceStationRinexOptions, StaticReferenceStationSolution,
};
use crate::{astro::time, Error as CoreError, GnssSatelliteId};

/// Role-oriented alias for a solved receiver state.
pub type Solution = ReceiverSolution;

/// Error type returned by [`solve`].
pub type Error = SppError;

/// Assembly-time error from building SPP inputs out of a parsed RINEX
/// observation file.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum RinexSppError {
    /// A RINEX observation helper rejected malformed or non-finite input.
    Observation(CoreError),
    /// No initial receiver position was supplied and the observation header did
    /// not carry `APPROX POSITION XYZ`.
    MissingApproxPosition,
    /// [`GalileoIonosphereModel::NequickG`] is selected with the ionosphere
    /// corrected, and an assembled epoch with a Galileo pseudorange has no Galileo
    /// NeQuick-G (`GAL`) coefficients in effect at it. `epoch_index` is the index
    /// that epoch's assembled inputs would carry.
    MissingGalileoNequickCoefficients {
        /// Index of the epoch, as [`RinexSppEpochInputs::epoch_index`] or
        /// [`RtcmSppEpochInputs::epoch_index`] gives it.
        epoch_index: usize,
    },
    /// The receive epoch at `epoch_index`, labelled in `observation_scale`, names
    /// no epoch in `target_scale`: GPS time, which the broadcast and model
    /// arguments take, or the time scale of the ephemeris queries. A UTC label
    /// before 1960-01-01, where ERFA `eraDat` defines no UTC, a label UTC skips,
    /// a GPS epoch with no UTC label, a label whose date does not exist where the
    /// scales differ, and an epoch too far from J2000 to hold exactly return it.
    /// Labels and products in TT, TCG, TDB and TCB are converted at every instant.
    UndefinedReceiveTime {
        /// Index of the epoch in [`ObservationFile::epochs`].
        epoch_index: usize,
        /// The time scale of the observation file's epoch labels.
        observation_scale: time::TimeScale,
        /// The time scale the epoch has no label in.
        target_scale: time::TimeScale,
    },
}

impl fmt::Display for RinexSppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Observation(error) => write!(f, "RINEX SPP observation assembly failed: {error}"),
            Self::MissingApproxPosition => {
                f.write_str("RINEX SPP assembly needs APPROX POSITION XYZ or an initial guess")
            }
            Self::MissingGalileoNequickCoefficients { epoch_index } => write!(
                f,
                "SPP assembly with NeQuick-G for Galileo has no GAL coefficients at epoch {epoch_index}"
            ),
            Self::UndefinedReceiveTime {
                epoch_index,
                observation_scale,
                target_scale,
            } => write!(
                f,
                "RINEX SPP receive epoch {epoch_index} labelled in {} has no {} label",
                observation_scale.abbrev(),
                target_scale.abbrev()
            ),
        }
    }
}

impl std::error::Error for RinexSppError {}

impl From<CoreError> for RinexSppError {
    fn from(error: CoreError) -> Self {
        Self::Observation(error)
    }
}

/// Broadcast correction metadata used while converting RINEX observations into
/// SPP [`SolveInputs`].
///
/// A broadcast navigation product supplies ionosphere coefficients and GLONASS
/// FDMA channels. A precise SP3 product does not, so its default assembly
/// context is [`KlobucharCoeffs::UNSTATED`] and no GLONASS channels, and a solve that
/// corrects the ionosphere is refused for lack of a set. When solving precise SP3
/// positions with broadcast atmosphere metadata, wrap the SP3 with
/// [`RinexSppSource::with_broadcast_context`].
#[derive(Debug, Clone, PartialEq)]
pub struct RinexSppBroadcastCorrections {
    /// GPS Klobuchar coefficients, also used as the fallback for systems
    /// without a dedicated correction set.
    pub klobuchar: KlobucharCoeffs,
    /// BeiDou-specific Klobuchar coefficients, when a NAV product provides
    /// `BDSA`/`BDSB`.
    pub beidou_klobuchar: Option<KlobucharCoeffs>,
    /// Galileo NeQuick-G coefficients, when a NAV product provides `GAL`.
    pub galileo_nequick: Option<GalileoNequickCoeffs>,
    /// GLONASS FDMA channel numbers keyed by GLONASS slot.
    pub glonass_channels: BTreeMap<u8, i8>,
}

impl Default for RinexSppBroadcastCorrections {
    fn default() -> Self {
        Self {
            klobuchar: KlobucharCoeffs::UNSTATED,
            beidou_klobuchar: None,
            galileo_nequick: None,
            glonass_channels: BTreeMap::new(),
        }
    }
}

/// Source of non-observation metadata needed during RINEX SPP assembly.
///
/// [`BroadcastEphemeris`] implements this trait with its parsed NAV ionosphere
/// coefficients and GLONASS FDMA channels. [`Sp3`] implements it with empty
/// broadcast metadata so precise-only callers can still assemble
/// troposphere-only or no-correction inputs.
pub trait RinexSppAssemblySource {
    /// Broadcast correction metadata available to RINEX SPP assembly.
    fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections;

    /// Replace the ionosphere coefficients of `corrections` with those in effect at
    /// `t_j2000_s` (GPS time), for a source whose coefficients change through the product
    /// (RINEX 4 `> ION` frames). The GLONASS channels are left as they are. The default
    /// leaves `corrections` unchanged.
    fn rinex_spp_ionosphere_at(
        &self,
        _t_j2000_s: f64,
        _corrections: &mut RinexSppBroadcastCorrections,
    ) {
    }

    /// The SBAS ionosphere grid of the source for reception at `t_j2000_s` (GPS time).
    /// Assembly puts it in [`SolveInputs::sbas_iono`] of an epoch whose ionosphere is
    /// corrected, before the coefficients of the source, unless
    /// [`RinexSppOptions::galileo_ionosphere`] or
    /// [`NequickGArithmeticSource::with_broadcast_ionosphere`] states coefficients.
    ///
    /// `None` by default, for a source without a grid. [`RinexSppSource`] gives that of its
    /// ephemeris ([`EphemerisSource::sbas_iono_grid_at_gpst_j2000_s`]).
    fn rinex_spp_sbas_iono_grid_at(&self, _t_j2000_s: f64) -> Option<SbasIonoGrid> {
        None
    }

    /// The time scale of the receive epochs assembly gives the solve
    /// ([`SolveInputs::t_rx_j2000_s`] and the exact receive label), which is the
    /// scale the source's ephemeris is queried in: GPS time for
    /// [`BroadcastEphemeris`], the product time scale for [`Sp3`], and for
    /// [`RinexSppSource`] the scale its ephemeris declares
    /// ([`EphemerisSource::query_time_scale`]). `None`, the default, keeps each
    /// receive epoch in the observation file's own scale.
    fn rinex_spp_receive_time_scale(&self) -> Option<time::TimeScale> {
        None
    }
}

impl RinexSppAssemblySource for BroadcastEphemeris {
    fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
        let mut corrections = RinexSppBroadcastCorrections {
            glonass_channels: self.glonass_frequency_channels(),
            ..RinexSppBroadcastCorrections::default()
        };
        set_ionosphere(&mut corrections, self.iono_corrections());
        corrections
    }

    /// The ionosphere coefficients [`BroadcastEphemeris::iono_corrections_at`] selects for
    /// the epoch.
    fn rinex_spp_ionosphere_at(
        &self,
        t_j2000_s: f64,
        corrections: &mut RinexSppBroadcastCorrections,
    ) {
        set_ionosphere(corrections, self.iono_corrections_at(t_j2000_s));
    }

    fn rinex_spp_receive_time_scale(&self) -> Option<time::TimeScale> {
        Some(time::TimeScale::Gpst)
    }
}

/// Put a NAV product's ionosphere coefficients in `corrections`.
fn set_ionosphere(
    corrections: &mut RinexSppBroadcastCorrections,
    iono: crate::rinex_nav::IonoCorrections,
) {
    corrections.klobuchar = iono
        .gps
        .map(klobuchar_from_alpha_beta)
        .unwrap_or(KlobucharCoeffs::UNSTATED);
    corrections.beidou_klobuchar = iono.beidou.map(klobuchar_from_alpha_beta);
    corrections.galileo_nequick = iono.galileo;
}

impl RinexSppAssemblySource for Sp3 {
    fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
        RinexSppBroadcastCorrections::default()
    }

    fn rinex_spp_receive_time_scale(&self) -> Option<time::TimeScale> {
        Some(self.header.time_scale)
    }
}

/// Delegating ephemeris source that lets a precise product solve with broadcast
/// NAV metadata during RINEX SPP assembly.
///
/// Use [`Self::with_broadcast_context`] for the common precise-SP3-plus-RINEX-NAV
/// path. The ephemeris supplies satellite states. The navigation product supplies
/// ionosphere coefficients, GLONASS FDMA channels and the broadcast clocks used
/// by RTKLIB precise placement.
pub struct RinexSppSource<'a, E: EphemerisSource + ?Sized> {
    ephemeris: &'a E,
    broadcast: Option<&'a BroadcastEphemeris>,
}

impl<'a, E: EphemerisSource + ?Sized> RinexSppSource<'a, E> {
    /// Build a delegating source with no broadcast assembly context.
    #[must_use]
    pub const fn new(ephemeris: &'a E) -> Self {
        Self {
            ephemeris,
            broadcast: None,
        }
    }

    /// Build a delegating source whose ephemeris is used for the solve and whose
    /// broadcast product is used for RINEX assembly metadata.
    ///
    /// For an SP3 product with native precise states, the
    /// broadcast ephemerides also supply RTKLIB's transmission time and
    /// serve as the clock source where the precise clock is missing. BeiDou
    /// ionosphere-free observations retain the precise product's clock datum
    /// wherever the precise clock is available; broadcast fallback uses B3I.
    #[must_use]
    pub const fn with_broadcast_context(
        ephemeris: &'a E,
        broadcast: &'a BroadcastEphemeris,
    ) -> Self {
        Self {
            ephemeris,
            broadcast: Some(broadcast),
        }
    }

    /// The ephemeris source delegated to during the SPP solve.
    #[must_use]
    pub const fn ephemeris(&self) -> &'a E {
        self.ephemeris
    }

    /// Broadcast metadata source, when one was supplied.
    #[must_use]
    pub const fn broadcast_context(&self) -> Option<&'a BroadcastEphemeris> {
        self.broadcast
    }
}

impl<E: EphemerisSource + ?Sized> EphemerisSource for RinexSppSource<'_, E> {
    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        EphemerisSource::extrapolates_at_j2000_s(self.ephemeris, sat, t_j2000_s)
    }

    fn beidou_spp_group_delay_s(
        &self,
        sat: GnssSatelliteId,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
        nominal_delay_s: Option<f64>,
    ) -> Option<f64> {
        self.ephemeris
            .beidou_spp_group_delay_s(sat, selection_epoch, code, nominal_delay_s)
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
        self.ephemeris.beidou_spp_group_delay_for_state_s(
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
        self.ephemeris.try_spp_group_delay_for_state_s(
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
    ) -> crate::Result<Option<time::Validated<f64>>> {
        self.ephemeris
            .try_transmit_epoch_clock_for_code_at_epoch_query(sat, epoch, selection_epoch, code)
    }

    fn try_position_clock_code_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> crate::Result<Option<time::Validated<crate::spp::PositionClockGroupDelay>>> {
        self.ephemeris
            .try_position_clock_code_delay_selected_at_epoch_query(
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
    ) -> crate::Result<Option<time::Validated<crate::spp::PositionClockGroupDelay>>> {
        self.ephemeris
            .try_position_clock_code_delay_at_j2000_s(sat, t_j2000_s, code)
    }

    fn ephemeris_variance_for_code_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        code: crate::spp::PseudorangeCode,
    ) -> f64 {
        self.ephemeris.ephemeris_variance_for_code_at_epoch_query(
            sat,
            state_epoch,
            selection_epoch,
            code,
        )
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        self.ephemeris.beidou_spp_carrier_hz()
    }

    /// The set of the broadcast context, as in RINEX assembly, or that of the
    /// ephemeris.
    fn beidou_klobuchar_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> Option<KlobucharCoeffs> {
        self.broadcast
            .and_then(|broadcast| broadcast.beidou_klobuchar_at_gpst_j2000_s(t_gpst_j2000_s))
            .or_else(|| {
                self.ephemeris
                    .beidou_klobuchar_at_gpst_j2000_s(t_gpst_j2000_s)
            })
    }

    /// The sets of the broadcast context, as in RINEX assembly, and those of the
    /// ephemeris where it states none.
    fn broadcast_ionosphere_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> BroadcastIonosphere {
        let of_ephemeris = self
            .ephemeris
            .broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s);
        self.broadcast.map_or(of_ephemeris, |broadcast| {
            broadcast
                .broadcast_ionosphere_at_gpst_j2000_s(t_gpst_j2000_s)
                .or(of_ephemeris)
        })
    }

    fn sbas_iono_grid_at_gpst_j2000_s(&self, t_gpst_j2000_s: f64) -> Option<SbasIonoGrid> {
        self.ephemeris
            .sbas_iono_grid_at_gpst_j2000_s(t_gpst_j2000_s)
    }

    fn nequick_g_arithmetic(&self) -> crate::ionex::NequickGArithmetic {
        self.ephemeris.nequick_g_arithmetic()
    }

    fn supports_rtklib_precise_state(&self) -> bool {
        self.ephemeris.supports_rtklib_precise_state()
    }

    fn rtklib_precise_state(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::RtklibEpoch,
    ) -> Result<Option<RtklibPreciseState>, SppError> {
        self.ephemeris.rtklib_precise_state(sat, epoch)
    }

    fn supports_rtklib_precise_spp(&self) -> bool {
        if self.broadcast.is_some() {
            self.supports_rtklib_precise_state()
        } else {
            self.ephemeris.supports_rtklib_precise_spp()
        }
    }

    /// For an SP3 product with native placement, `satposs` takes the transmission epoch
    /// from `ephclk` and uses the broadcast clock when `peph2pos` has none.
    fn try_rtklib_placed_satellite(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: crate::astro::time::RtklibEpoch,
        pseudorange_m: f64,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, SppError> {
        self.try_rtklib_placed_satellite_for_code(
            sat,
            receive_epoch,
            pseudorange_m,
            crate::spp::PseudorangeCode::SingleFrequency,
        )
    }

    fn try_rtklib_placed_satellite_for_code(
        &self,
        sat: GnssSatelliteId,
        receive_epoch: crate::astro::time::RtklibEpoch,
        pseudorange_m: f64,
        code: crate::spp::PseudorangeCode,
    ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, SppError> {
        let Some(broadcast) = self.broadcast else {
            return self.ephemeris.try_rtklib_placed_satellite_for_code(
                sat,
                receive_epoch,
                pseudorange_m,
                code,
            );
        };
        if !self.supports_rtklib_precise_spp() {
            return Ok(None);
        }
        let Some(clock) = broadcast
            .try_precise_spp_clock_for_code(sat, receive_epoch, pseudorange_m, code)
            .map_err(|error| match error {
                crate::Error::MissingBroadcastGroupDelay(_) => SppError::InvalidInput {
                    field: "broadcast group delay for the selected code",
                    kind: crate::spp::SppInputErrorKind::Missing,
                },
                crate::Error::Ut1OutsideCoverage(reason) => SppError::Ut1OutsideCoverage(reason),
                _ => SppError::InvalidInput {
                    field: "broadcast ephemeris",
                    kind: crate::spp::SppInputErrorKind::OutOfRange,
                },
            })?
        else {
            return Ok(None);
        };
        let Some(state) = self.rtklib_precise_state(sat, clock.transmit_epoch)? else {
            return Ok(None);
        };
        let used_fallback_clock = state.clock_s == 0.0;
        let clock_s = if used_fallback_clock {
            clock.broadcast_bias_s
        } else {
            state.clock_s
        };
        Ok(Some(crate::spp::RtklibPlacedSatellite {
            position_m: state.position_m,
            clock_s,
            used_fallback_clock,
            variance_m2: state.variance_m2,
            unhealthy: false,
            code_delay_m: clock.code_delay_m,
            beidou_if_code_delay_m: if used_fallback_clock {
                clock.beidou_if_code_delay_m
            } else {
                0.0
            },
            carrier_hz: clock.carrier_hz,
        }))
    }

    fn ssr_correction_source(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        self.ephemeris.ssr_correction_source()
    }

    fn query_time_scale(&self) -> Option<time::TimeScale> {
        self.ephemeris.query_time_scale()
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.ephemeris.position_clock_at_j2000_s(sat, t_j2000_s)
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        EphemerisSource::single_frequency_group_delay_s(self.ephemeris, sat, t_j2000_s)
    }

    fn clock_relativity_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> crate::spp::ClockRelativity {
        EphemerisSource::clock_relativity_s(self.ephemeris, sat, t_j2000_s)
    }

    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> crate::spp::ClockRelativity {
        EphemerisSource::clock_relativity_for_state_s(self.ephemeris, sat, t_j2000_s, position_m)
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        position_m: [f64; 3],
    ) -> crate::spp::ClockRelativity {
        EphemerisSource::clock_relativity_for_state_at_epoch_query(
            self.ephemeris,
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
        EphemerisSource::position_clock_group_delay_at_j2000_s(self.ephemeris, sat, t_j2000_s)
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<crate::spp::PositionClock>>, crate::Error>
    {
        self.ephemeris.try_position_clock_at_j2000_s(sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        self.ephemeris
            .try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        self.ephemeris
            .try_position_clock_group_delay_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionOptionalClock>>,
        crate::Error,
    > {
        self.ephemeris
            .try_position_optional_clock_selected_at_j2000_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        self.ephemeris
            .try_position_clock_group_delay_selected_at_exact_epoch(sat, epoch, selection_j2000_s)
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Result<
        Option<crate::astro::time::Validated<crate::spp::PositionClockGroupDelay>>,
        crate::Error,
    > {
        self.ephemeris
            .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch)
    }

    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        self.ephemeris
            .try_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s)
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: crate::astro::time::ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        self.ephemeris
            .try_transmit_epoch_clock_at_exact_epoch(sat, epoch, selection_j2000_s)
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> Result<Option<crate::astro::time::Validated<f64>>, crate::Error> {
        self.ephemeris
            .try_transmit_epoch_clock_at_epoch_query(sat, epoch, selection_epoch)
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        self.ephemeris
            .ephemeris_variance_m2(sat, t_j2000_s, selection_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &crate::astro::time::ExactEpochQuery,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
    ) -> f64 {
        self.ephemeris
            .ephemeris_variance_at_epoch_query(sat, state_epoch, selection_epoch)
    }
}

/// The states and clocks of the ephemeris that the source delegates to. The
/// broadcast context has no part in them.
impl<E: EphemerisSource + ObservableEphemerisSource + ?Sized> ObservableEphemerisSource
    for RinexSppSource<'_, E>
{
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        ObservableEphemerisSource::observable_time_scale(self.ephemeris)
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        ObservableEphemerisSource::extrapolates_at_j2000_s(self.ephemeris, sat, t_j2000_s)
    }

    fn allows_extrapolation(&self) -> bool {
        ObservableEphemerisSource::allows_extrapolation(self.ephemeris)
    }

    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        ObservableEphemerisSource::observable_state_at_j2000_s(self.ephemeris, sat, t_j2000_s)
    }

    fn try_observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<crate::astro::time::Validated<ObservableState>, ObservablesError> {
        ObservableEphemerisSource::try_observable_state_at_j2000_s(self.ephemeris, sat, t_j2000_s)
    }

    fn ssr_corrections(&self) -> Option<&dyn crate::ssr::SsrCorrectionSource> {
        ObservableEphemerisSource::ssr_corrections(self.ephemeris)
    }

    fn clock_includes_relativity(&self) -> bool {
        ObservableEphemerisSource::clock_includes_relativity(self.ephemeris)
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        ObservableEphemerisSource::single_frequency_group_delay_s(self.ephemeris, sat, t_j2000_s)
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        ObservableEphemerisSource::clock_relativity_s(self.ephemeris, sat, t_j2000_s)
    }

    fn observable_state_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<(ObservableState, Option<f64>), ObservablesError> {
        ObservableEphemerisSource::observable_state_group_delay_at_j2000_s(
            self.ephemeris,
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
            self.ephemeris,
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
            self.ephemeris,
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
            self.ephemeris,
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
            self.ephemeris,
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
        code: PseudorangeCode,
    ) -> Result<[f64; 3], ObservablesError> {
        ObservableEphemerisSource::velocity_selected_for_code_at_epoch_query(
            self.ephemeris,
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
            self.ephemeris,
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
        ObservableEphemerisSource::velocity_at_j2000_s(self.ephemeris, sat, t_j2000_s)
    }

    fn observable_states_at_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epochs_j2000_s: &[f64],
    ) -> Result<crate::observables::ObservableStateBatch, ObservablesError> {
        ObservableEphemerisSource::observable_states_at_j2000_s(
            self.ephemeris,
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
            self.ephemeris,
            satellites,
            epoch_j2000_s,
        )
    }

    fn predict_batch(
        &self,
        requests: &[crate::observables::PredictRequest],
        options: crate::observables::PredictOptions,
    ) -> Vec<Result<crate::observables::PredictedObservables, ObservablesError>> {
        ObservableEphemerisSource::predict_batch(self.ephemeris, requests, options)
    }

    fn predict_batch_with_media(
        &self,
        requests: &[crate::observables::PredictRequest],
        options: crate::observables::MediaPredictOptions<'_>,
    ) -> Vec<Result<crate::observables::MediaPredictedObservables, ObservablesError>> {
        ObservableEphemerisSource::predict_batch_with_media(self.ephemeris, requests, options)
    }
}

impl<E: EphemerisSource + ?Sized> RinexSppAssemblySource for RinexSppSource<'_, E> {
    fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
        self.broadcast
            .map(RinexSppAssemblySource::rinex_spp_broadcast_corrections)
            .unwrap_or_default()
    }

    fn rinex_spp_ionosphere_at(
        &self,
        t_j2000_s: f64,
        corrections: &mut RinexSppBroadcastCorrections,
    ) {
        if let Some(broadcast) = self.broadcast {
            broadcast.rinex_spp_ionosphere_at(t_j2000_s, corrections);
        }
    }

    /// The grid of the ephemeris, whatever coefficients the broadcast context has.
    fn rinex_spp_sbas_iono_grid_at(&self, t_j2000_s: f64) -> Option<SbasIonoGrid> {
        self.ephemeris.sbas_iono_grid_at_gpst_j2000_s(t_j2000_s)
    }

    /// The scale of the delegated ephemeris, whatever the broadcast context's.
    fn rinex_spp_receive_time_scale(&self) -> Option<time::TimeScale> {
        self.ephemeris.query_time_scale()
    }
}

/// Options for assembling RINEX observation epochs into SPP [`SolveInputs`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RinexSppOptions {
    /// Per-constellation pseudorange-code selection policy.
    pub signal_policy: SignalPolicy,
    /// Correction terms to request in each assembled solve.
    pub corrections: Corrections,
    /// Optional initial guess `[x_m, y_m, z_m, b_m]`. When absent, the RINEX
    /// header's `APPROX POSITION XYZ` provides the position and the clock seed
    /// is zero.
    pub initial_guess: Option<[f64; 4]>,
    /// Optional satellite allow-list. `None` keeps every satellite with a
    /// selected pseudorange. RINEX and RTCM MSM assembly drop every observation
    /// of a satellite the list does not name before an epoch without observations
    /// is skipped and before the NeQuick-G coefficient check. An MSM observation
    /// is matched by the satellite its mask number names, so an SBAS number `n`
    /// is matched as slot `n + 19`.
    pub satellites: Option<BTreeSet<GnssSatelliteId>>,
    /// Weather at the receiver for the troposphere correction; see
    /// [`SolveInputs::met`]. The default states none.
    pub met: SurfaceMet,
    /// Optional robust reweighting for every assembled epoch.
    pub robust: Option<RobustConfig>,
    /// Which receiver clock QZSS pseudoranges are solved on in every assembled
    /// epoch; see [`QzssClock`].
    pub qzss_clock: QzssClock,
    /// The troposphere model every assembled epoch applies when the troposphere is
    /// corrected; see [`TroposphereModel`].
    pub troposphere_model: TroposphereModel,
    /// The broadcast ionosphere model selected for Galileo pseudoranges
    /// at assembly. With the default, an epoch over a source with an SBAS ionosphere grid
    /// carries that grid in [`SolveInputs::sbas_iono`], which corrects every satellite; a
    /// model stated here goes before the grid, for every system. The default is
    /// [`GalileoIonosphereModel::Broadcast`]: NeQuick-G with the `GAL` coefficients in
    /// effect, and the GPS Klobuchar delay in an epoch without any. With
    /// [`GalileoIonosphereModel::NequickG`], an epoch with a
    /// Galileo pseudorange and no `GAL` coefficients in effect at it is refused with
    /// [`RinexSppError::MissingGalileoNequickCoefficients`].
    ///
    /// Inputs assembled with [`GalileoIonosphereModel::NequickGFast`] are those of
    /// [`GalileoIonosphereModel::NequickG`] and do not carry the arithmetic. [`solve`] is
    /// exact for them, unless the source is wrapped in a [`NequickGArithmeticSource`].
    pub galileo_ionosphere: GalileoIonosphereModel,
}

impl RinexSppOptions {
    /// Build options from an explicit signal policy.
    #[must_use]
    pub fn new(signal_policy: SignalPolicy) -> Self {
        Self {
            signal_policy,
            corrections: Corrections::default(),
            initial_guess: None,
            satellites: None,
            met: SurfaceMet::default(),
            robust: None,
            qzss_clock: QzssClock::Gps,
            troposphere_model: TroposphereModel::default(),
            galileo_ionosphere: GalileoIonosphereModel::default(),
        }
    }

    /// Build options using the default single-frequency signal policy for the
    /// observation file's RINEX version.
    pub fn default_for(obs: &ObservationFile) -> Result<Self, RinexSppError> {
        Ok(Self::new(SignalPolicy::default_for(obs.header().version)?))
    }

    /// Replace the correction request.
    #[must_use]
    pub const fn with_corrections(mut self, corrections: Corrections) -> Self {
        self.corrections = corrections;
        self
    }

    /// Replace the initial solve guess.
    #[must_use]
    pub const fn with_initial_guess(mut self, initial_guess: [f64; 4]) -> Self {
        self.initial_guess = Some(initial_guess);
        self
    }

    /// Restrict assembly to the supplied satellites.
    #[must_use]
    pub fn with_satellites<I>(mut self, satellites: I) -> Self
    where
        I: IntoIterator<Item = GnssSatelliteId>,
    {
        self.satellites = Some(satellites.into_iter().collect());
        self
    }

    /// Replace surface meteorology.
    #[must_use]
    pub const fn with_surface_met(mut self, met: SurfaceMet) -> Self {
        self.met = met;
        self
    }

    /// Replace robust-reweighting config.
    #[must_use]
    pub const fn with_robust(mut self, robust: Option<RobustConfig>) -> Self {
        self.robust = robust;
        self
    }

    /// Replace the receiver clock QZSS pseudoranges are solved on.
    #[must_use]
    pub const fn with_qzss_clock(mut self, qzss_clock: QzssClock) -> Self {
        self.qzss_clock = qzss_clock;
        self
    }

    /// Replace the troposphere model.
    #[must_use]
    pub const fn with_troposphere_model(mut self, troposphere_model: TroposphereModel) -> Self {
        self.troposphere_model = troposphere_model;
        self
    }

    /// Replace the ionosphere model applied to Galileo pseudoranges; see
    /// [`RinexSppOptions::galileo_ionosphere`].
    #[must_use]
    pub const fn with_galileo_ionosphere(mut self, model: GalileoIonosphereModel) -> Self {
        self.galileo_ionosphere = model;
        self
    }

    /// `source` with the arithmetic that the ionosphere model sets for NeQuick-G, or
    /// the source's own.
    fn nequick_g_source<'a, S: EphemerisSource + ?Sized>(
        &self,
        source: &'a S,
    ) -> NequickGArithmeticSource<'a, S> {
        let arithmetic = self
            .galileo_ionosphere
            .nequick_g_arithmetic()
            .unwrap_or_else(|| source.nequick_g_arithmetic());
        NequickGArithmeticSource::new(source, arithmetic)
    }
}

/// One assembled RINEX observation epoch and its SPP inputs.
#[derive(Debug, Clone)]
pub struct RinexSppEpochInputs {
    /// Index in [`ObservationFile::epochs`].
    pub epoch_index: usize,
    /// Civil epoch exactly as it appears in the RINEX observation file, in the
    /// file's own time scale.
    pub epoch: ObsEpochTime,
    /// Fully assembled SPP inputs for this epoch. Their receive epoch is in the
    /// time scale of the ephemeris queries and their second and day of year are
    /// GPS time's, as [`spp_inputs_from_rinex_obs`] converts them.
    pub inputs: SolveInputs,
}

impl RinexSppEpochInputs {
    /// Whether [`Self::epoch`] is the instant of [`SolveInputs::t_rx_j2000_s`], by the
    /// rule of [`label_states_time`](crate::astro::time::label_states_time).
    ///
    /// `time_scale` is that of the ephemeris queries
    /// ([`EphemerisSource::query_time_scale`]). Assembled inputs state one instant;
    /// this tells whether inputs changed or put together afterwards still do. A solve
    /// of [`Self::inputs`] alone does not read [`Self::epoch`].
    pub fn epoch_states_receive_time(&self, time_scale: Option<time::TimeScale>) -> bool {
        row_epoch_states_time(self.epoch, self.inputs.t_rx_j2000_s, time_scale)
    }

    /// Pair the assembled inputs with the exact civil receive-time label in the
    /// time scale of [`SolveInputs::t_rx_j2000_s`].
    ///
    /// Where the label of [`Self::epoch`] states `t_rx_j2000_s`, it is the
    /// receive label. Where assembly converted the label to the ephemeris time
    /// scale, which moves a RINEX label by whole seconds for every pair of
    /// RINEX time scales from 1972 on, the label moved by the whole seconds
    /// that give `t_rx_j2000_s` is. `None` for a label that is not a valid date
    /// or second, or a conversion that is not a whole number of seconds, which is
    /// every conversion to or from TT, TDB, TCG or TCB, or a label that is another
    /// instant than `t_rx_j2000_s` in every pair of RINEX time scales;
    /// [`solve_spp_from_rinex_obs_exact`] and
    /// [`solve_spp_from_rinex_obs_exact_with_policy`] carry every conversion
    /// exactly.
    pub fn exact_solve_inputs(&self) -> Option<ExactSolveInputs> {
        let label = crate::rinex_common::obs_exact_epoch(self.epoch)?;
        if !self.epoch_states_receive_time(None) {
            return None;
        }
        let label_j2000_s = crate::rinex_common::obs_epoch_seconds(self.epoch);
        let receive_epoch = if label_j2000_s.to_bits() == self.inputs.t_rx_j2000_s.to_bits() {
            label
        } else {
            // A conversion of less than half a second moves the label by no
            // whole second, and the unmoved label is then checked like any other.
            let shift = (self.inputs.t_rx_j2000_s - label_j2000_s).round();
            let moved = label.checked_add_seconds(shift)?;
            let moved_j2000_s = crate::rinex_common::obs_epoch_seconds(civil_label(moved)?);
            (moved_j2000_s.to_bits() == self.inputs.t_rx_j2000_s.to_bits()).then_some(moved)?
        };
        Some(exact_inputs_at(&self.inputs, receive_epoch))
    }
}

/// Whether a valid label of an observation file states the instant `t_j2000_s`.
fn row_epoch_states_time(
    epoch: ObsEpochTime,
    t_j2000_s: f64,
    time_scale: Option<time::TimeScale>,
) -> bool {
    crate::rinex_common::obs_exact_epoch(epoch).is_some()
        && time::label_states_time(
            crate::rinex_common::obs_epoch_seconds(epoch),
            t_j2000_s,
            time_scale,
        )
}

/// `inputs` with the receive epoch `receive_epoch`.
fn exact_inputs_at(inputs: &SolveInputs, receive_epoch: time::ExactEpoch) -> ExactSolveInputs {
    let mut inputs = inputs.clone();
    inputs.t_rx_j2000_s = receive_epoch.j2000_seconds();
    ExactSolveInputs {
        inputs,
        receive_epoch,
    }
}

/// One RINEX observation epoch paired with its serial SPP solve result.
#[derive(Debug, Clone)]
pub struct RinexSppEpochSolution {
    /// Index in [`ObservationFile::epochs`].
    pub epoch_index: usize,
    /// Civil epoch exactly as it appears in the RINEX observation file.
    pub epoch: ObsEpochTime,
    /// Result from solving the assembled epoch.
    pub solution: Result<ReceiverSolution, SolvePolicyError>,
}

/// One set of assembled RTCM MSM observations and its SPP inputs.
#[derive(Debug, Clone)]
pub struct RtcmSppEpochInputs {
    /// Index in the ordered set of assembled RTCM observation epochs.
    pub epoch_index: usize,
    /// Civil epoch reconstructed from the stream conversion logic.
    pub epoch: ObsEpochTime,
    /// Fully assembled SPP inputs for this epoch.
    pub inputs: SolveInputs,
}

impl RtcmSppEpochInputs {
    /// Whether [`Self::epoch`] is the instant of [`SolveInputs::t_rx_j2000_s`], by the
    /// rule of [`label_states_time`](crate::astro::time::label_states_time).
    ///
    /// `time_scale` is that of the ephemeris queries
    /// ([`EphemerisSource::query_time_scale`]). Assembled inputs state one instant;
    /// this tells whether inputs changed or put together afterwards still do. A solve
    /// of [`Self::inputs`] alone does not read [`Self::epoch`].
    pub fn epoch_states_receive_time(&self, time_scale: Option<time::TimeScale>) -> bool {
        row_epoch_states_time(self.epoch, self.inputs.t_rx_j2000_s, time_scale)
    }
}

/// Offset from an SBAS MSM satellite-mask number to the SBAS broadcast PRN:
/// number `n` is PRN `119 + n`, as RTKLIB `decode_msm7` applies it
/// (`prn += MINPRNSBS - 1`).
const MSM_SBAS_PRN_OFFSET: u16 = 119;

/// Map an MSM satellite-mask number to the satellite it names.
///
/// MSM numbers satellites from 1 within each system. For SBAS, number `n` is
/// broadcast PRN `119 + n`, so it is converted through the SBAS broadcast PRN
/// window (`n` 1..=39 gives `S20`..`S58`) instead of being read as the slot
/// itself. For QZSS, number `n` is PRN `192 + n`, which is already the `Jnn`
/// slot. Every other system uses the number as its PRN or slot. A number that
/// names no satellite in that form returns `None`.
fn msm_satellite_id(system: GnssSystem, number: u8) -> Option<GnssSatelliteId> {
    match system {
        GnssSystem::Sbas => {
            crate::sbas::store::sbas_prn_to_sat(u16::from(number).checked_add(MSM_SBAS_PRN_OFFSET)?)
        }
        _ => GnssSatelliteId::new(system, number).ok(),
    }
}

/// Convert RTCM MSM observation messages into SPP-ready epoch inputs.
///
/// Messages are grouped by reference station, system and epoch time, in order
/// of their first appearance in the stream. A group's
/// [`RtcmSppEpochInputs::epoch_index`] is its place in that order, whether or not
/// the groups before it are assembled. [`RinexSppOptions::satellites`] selects
/// satellites as they are named after MSM number mapping.
/// Mapped civil labels must exist in UTC. A valid leap-second label keeps its
/// receive epoch and uses the last representable clock and seasonal values
/// of the nominal civil day.
///
/// Inputs assembled with [`GalileoIonosphereModel::NequickGFast`] are those of
/// [`GalileoIonosphereModel::NequickG`] and do not carry the arithmetic. [`solve`] is
/// exact for them, unless the source is wrapped in a [`NequickGArithmeticSource`].
pub fn spp_inputs_from_rtcm_msm<S, F>(
    messages: &[rtcm::MsmMessage],
    source: &S,
    options: &RinexSppOptions,
    mut map_epoch: F,
) -> Result<Vec<RtcmSppEpochInputs>, RinexSppError>
where
    S: RinexSppAssemblySource + ?Sized,
    F: FnMut(GnssSystem, u32) -> Option<(f64, ObsEpochTime)>,
{
    if messages.is_empty() {
        return Ok(Vec::new());
    }

    let initial_guess = options.initial_guess.unwrap_or([0.0; 4]);
    let mut groups = Vec::<(GnssSystem, u32, Vec<usize>)>::new();
    let mut group_index = BTreeMap::new();

    for (index, message) in messages.iter().enumerate() {
        let key = (
            message.system,
            message.header.epoch_time,
            message.header.reference_station_id,
        );
        let slot = if let Some(index) = group_index.get(&key) {
            *index
        } else {
            let slot = groups.len();
            groups.push((key.0, key.1, Vec::new()));
            group_index.insert(key, slot);
            slot
        };
        groups[slot].2.push(index);
    }

    // The source's corrections, GLONASS channels included, are built once; only the
    // ionosphere coefficients are selected per epoch.
    let source_corrections = source.rinex_spp_broadcast_corrections();
    let mut out = Vec::new();
    for (epoch_index, (system, epoch_time, group_indexes)) in groups.into_iter().enumerate() {
        let Some((t_rx_j2000_s, epoch)) = map_epoch(system, epoch_time) else {
            continue;
        };
        crate::validate::finite(t_rx_j2000_s, "t_rx_j2000_s")
            .map_err(|err| CoreError::InvalidInput(err.to_string()))?;
        crate::validate::civil_datetime_with_second_policy(
            epoch.year.into(),
            epoch.month.into(),
            epoch.day.into(),
            epoch.hour.into(),
            epoch.minute.into(),
            epoch.second,
            crate::validate::CivilSecondPolicy::Utc,
        )
        .map_err(|err| CoreError::InvalidInput(err.to_string()))?;
        // The broadcast ionosphere coefficients in effect at the epoch.
        let mut epoch_iono = ionosphere_only(&source_corrections);
        source.rinex_spp_ionosphere_at(t_rx_j2000_s, &mut epoch_iono);
        let sbas_iono = sbas_grid_for(options, source, t_rx_j2000_s);
        let Some(preferred_codes) = options.signal_policy.codes.get(&system) else {
            continue;
        };
        let preferred_codes = preferred_codes
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();

        // Each signal is read with the MSM type and satellite data of the
        // message that carries it: an epoch may mix MSM types, whose fine
        // pseudoranges have different scales and invalid values. MSM1, MSM2
        // and MSM3 carry no whole-millisecond rough range, so their ranges are
        // known only modulo one millisecond and give no pseudorange, as RTKLIB
        // `decode_msm0` gives none; their cells are not candidates.
        let mut by_satellite = BTreeMap::<u8, Vec<RtcmCell<'_>>>::new();
        for message in group_indexes
            .iter()
            .copied()
            .filter_map(|index| messages.get(index))
            .filter(|message| message.kind.carries_rough_range_ms())
        {
            for signal in &message.signals {
                let Some(satellite) = message
                    .satellites
                    .iter()
                    .find(|satellite| satellite.id == signal.satellite_id)
                else {
                    continue;
                };
                by_satellite
                    .entry(signal.satellite_id)
                    .or_default()
                    .push(RtcmCell {
                        kind: message.kind,
                        satellite: *satellite,
                        signal,
                    });
            }
        }

        let mut observations = Vec::new();
        for (number, cells) in by_satellite {
            let Some(satellite_id) = msm_satellite_id(system, number) else {
                continue;
            };
            if options
                .satellites
                .as_ref()
                .is_some_and(|allowed| !allowed.contains(&satellite_id))
            {
                continue;
            }
            let Some(pseudorange_m) = rtcm_msm_pseudorange_m(system, &cells, &preferred_codes)
            else {
                continue;
            };
            observations.push(Observation {
                satellite_id,
                pseudorange_m,
            });
        }

        if observations.is_empty() {
            continue;
        }

        let galileo_nequick = galileo_nequick_for(
            options,
            epoch_iono.galileo_nequick,
            &observations,
            epoch_index,
        )?;
        let (t_rx_second_of_day_s, day_of_year) = spp_day_arguments(epoch);

        out.push(RtcmSppEpochInputs {
            epoch_index,
            epoch,
            inputs: SolveInputs {
                observations,
                t_rx_j2000_s,
                t_rx_second_of_day_s,
                day_of_year,
                initial_guess,
                corrections: options.corrections,
                klobuchar: epoch_iono.klobuchar,
                beidou_klobuchar: epoch_iono.beidou_klobuchar,
                galileo_nequick,
                sbas_iono,
                glonass_channels: source_corrections.glonass_channels.clone(),
                met: options.met,
                robust: options.robust,
                pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
                qzss_clock: options.qzss_clock,
                troposphere_model: options.troposphere_model,
            },
        });
    }

    Ok(out)
}

/// One MSM signal cell with the MSM type and satellite data of its message.
#[derive(Clone, Copy)]
struct RtcmCell<'a> {
    kind: MsmKind,
    satellite: rtcm::MsmSatellite,
    signal: &'a rtcm::MsmSignal,
}

/// The pseudorange of the first preferred cell that carries a valid code, or
/// `None` when every cell has an invalid rough range or fine pseudorange
/// (DF397 255; DF400 `-2^14` in MSM4 and MSM5, DF405 `-2^19` in MSM6 and
/// MSM7), as RTKLIB `decode_msm4` through `decode_msm7` leave such a
/// pseudorange unset. A whole-millisecond rough range of 0 also gives `None`:
/// RTKLIB `decode_msm4`..`decode_msm7` leave the satellite range at zero, add
/// no modulo-1-ms remainder to it, and `save_msm_obs` stores a pseudorange
/// only when that range is nonzero.
fn rtcm_msm_pseudorange_m(
    system: GnssSystem,
    cells: &[RtcmCell<'_>],
    preferred_codes: &[&str],
) -> Option<f64> {
    if cells.is_empty() {
        return None;
    }

    if preferred_codes.is_empty() {
        return cells.iter().copied().find_map(rtcm_cell_pseudorange_m);
    }

    preferred_codes
        .iter()
        .find_map(|requested| {
            let normalized = requested
                .strip_prefix('C')
                .or_else(|| requested.strip_prefix('L'))
                .unwrap_or(requested);
            cells.iter().copied().find_map(|cell| {
                let code = rtcm::msm_signal_rinex_code(system, cell.signal.signal_id)?;
                (code == *requested || code == normalized)
                    .then(|| rtcm_cell_pseudorange_m(cell))
                    .flatten()
            })
        })
        .or_else(|| cells.iter().copied().find_map(rtcm_cell_pseudorange_m))
}

fn rtcm_cell_pseudorange_m(cell: RtcmCell<'_>) -> Option<f64> {
    const RANGE_MS: f64 = C_M_S * 0.001;
    const P2_10: f64 = 0.000_976_562_5;
    const P2_24: f64 = 5.960_464_477_539_063e-8;
    const P2_29: f64 = 1.862_645_149_230_957e-9;

    let satellite = cell.satellite;
    let rough_range_ms = satellite.rough_range_ms?;
    if rough_range_ms == rtcm::MSM_ROUGH_RANGE_INVALID || rough_range_ms == 0 {
        return None;
    }
    let fine = cell.signal.fine_pseudorange?;
    let fine_scale = if cell.kind.is_extended_resolution() {
        if fine == rtcm::MSM7_FINE_PSEUDORANGE_INVALID {
            return None;
        }
        P2_29
    } else {
        if fine == rtcm::MSM4_FINE_PSEUDORANGE_INVALID {
            return None;
        }
        P2_24
    };
    let mut range_m = f64::from(rough_range_ms) * RANGE_MS;
    range_m += f64::from(satellite.rough_range_mod1) * P2_10 * RANGE_MS;
    let fine_m = f64::from(fine) * fine_scale * RANGE_MS;
    Some(range_m + fine_m)
}

/// Assemble every non-event RINEX observation epoch with at least one selected
/// pseudorange into SPP [`SolveInputs`].
///
/// The function preserves observation-file epoch order, skips RINEX event and
/// cycle slip epochs (`flag > 1`) and any epoch without an epoch time, selects
/// one single-frequency pseudorange per satellite
/// under [`RinexSppOptions::signal_policy`], and seeds the receiver from the
/// `APPROX POSITION XYZ` in effect at each epoch unless `initial_guess` is
/// supplied. It combines GLONASS channels
/// from the assembly source with the observation `GLONASS SLOT / FRQ #` entries
/// in effect at each epoch. Observation header channels take precedence. A
/// record an event carries is in effect from its epoch, as
/// [`ObservationFile::header_at`] gives it.
///
/// Each epoch label is read in the time scale of the header in effect at it
/// (`TIME OF FIRST OBS`, GPS time when the record or its time system is blank;
/// `GLO` is UTC) and held exactly, its fraction of a second included. It is
/// carried to GPS time for the GPS second of day
/// ([`SolveInputs::t_rx_second_of_day_s`]), the day of year of the GPS receive
/// date ([`SolveInputs::day_of_year`]) and the broadcast ionosphere
/// coefficients in effect, and to the time scale the source's ephemeris is
/// queried in ([`RinexSppAssemblySource::rinex_spp_receive_time_scale`]) for
/// [`SolveInputs::t_rx_j2000_s`]. GPS, QZSS and Galileo time are one scale;
/// BeiDou time is 14 s behind GPS time, TAI 19 s ahead and TT 51.184 s ahead.
/// UTC follows ERFA 2.0.1 `eraUtctai` and `eraTaiutc`, including a `23:59:60`
/// label, which takes the GPS label of the following day, and an SP3 `GLO`
/// product is three hours ahead of UTC. A product in TDB is queried at TT plus
/// [`crate::astro::time::tdb_minus_tt_seconds`], and one in TCG or TCB at the
/// IAU rates from TT and that TDB; an observation label in TDB, TCG or TCB is
/// carried to TT by the inverse relations. A GPS epoch inside an
/// inserted leap second takes the UTC label of the following midnight, as RTKLIB
/// `gpst2utc` gives it and as UTC and GLO SP3 products place their scalar
/// epochs. A label no conversion defines returns
/// [`RinexSppError::UndefinedReceiveTime`]. [`RinexSppEpochInputs::epoch`] keeps
/// the label as the file states it, and an epoch already labelled in the target
/// scale keeps its label's arithmetic unchanged. For UTC, GLONASS, BeiDou, TAI
/// and TT observation labels, the clock and seasonal arguments use the GPS
/// epoch obtained with RTKLIB's split-second arithmetic. Both arguments are
/// bounded by the last representable values of the GPS day.
///
/// Inputs assembled with [`GalileoIonosphereModel::NequickGFast`] are those of
/// [`GalileoIonosphereModel::NequickG`] and do not carry the arithmetic. [`solve`] is
/// exact for them, unless the source is wrapped in a [`NequickGArithmeticSource`].
pub fn spp_inputs_from_rinex_obs<S>(
    obs: &ObservationFile,
    source: &S,
    options: &RinexSppOptions,
) -> Result<Vec<RinexSppEpochInputs>, RinexSppError>
where
    S: RinexSppAssemblySource + ?Sized,
{
    Ok(assemble_rinex_spp(obs, source, options)?
        .into_iter()
        .map(|(epoch, _)| epoch)
        .collect())
}

/// [`spp_inputs_from_rinex_obs`], with each epoch's exact receive label in the
/// time scale of the ephemeris queries.
fn assemble_rinex_spp<S>(
    obs: &ObservationFile,
    source: &S,
    options: &RinexSppOptions,
) -> Result<Vec<(RinexSppEpochInputs, Option<time::ExactEpoch>)>, RinexSppError>
where
    S: RinexSppAssemblySource + ?Sized,
{
    // A position, an antenna or a GLONASS channel an event declares applies to
    // the epochs after it.
    let timeline = obs.header_timeline()?;
    // The source's corrections, merged with the GLONASS channels of each header segment,
    // are built once; only the ionosphere coefficients are selected per epoch.
    let source_corrections = source.rinex_spp_broadcast_corrections();
    let receive_scale = source.rinex_spp_receive_time_scale();
    let segment_corrections: Vec<RinexSppBroadcastCorrections> = timeline
        .segments()
        .map(|(_, header)| merged_broadcast_corrections(header, &source_corrections))
        .collect();
    let mut out = Vec::new();
    for (epoch_index, epoch) in obs.epochs().iter().enumerate() {
        // An event, a cycle slip record, and an epoch with no epoch time hold
        // no measurement a receive time can be derived for.
        let Some(epoch_time) = epoch.epoch.filter(|_| epoch.flag <= 1) else {
            continue;
        };
        let header = timeline.at(epoch_index);
        let initial_guess = initial_guess(header, options)?;
        let mut selected = pseudoranges(obs, epoch, &options.signal_policy)?;
        if let Some(allowed) = &options.satellites {
            selected.retain(|(sat, _)| allowed.contains(sat));
        }
        if selected.is_empty() {
            continue;
        }

        let observation_scale = header
            .time_of_first_obs
            .map_or(time::TimeScale::Gpst, |(_, scale)| scale);
        let receive = receive_times(
            epoch_time,
            observation_scale,
            receive_scale.unwrap_or(observation_scale),
        )
        .map_err(|target_scale| RinexSppError::UndefinedReceiveTime {
            epoch_index,
            observation_scale,
            target_scale,
        })?;
        let (t_rx_second_of_day_s, day_of_year) = receive.model_day_arguments;
        // The corrections of the header segment in effect at the epoch, with the
        // broadcast ionosphere coefficients in effect at its GPS time.
        let Some(base_corrections) = segment_corrections.get(timeline.segment_index(epoch_index))
        else {
            continue;
        };
        let mut epoch_iono = ionosphere_only(base_corrections);
        let t_gps_j2000_s = crate::rinex_common::obs_epoch_seconds(receive.gps);
        source.rinex_spp_ionosphere_at(t_gps_j2000_s, &mut epoch_iono);
        let sbas_iono = sbas_grid_for(options, source, t_gps_j2000_s);
        let observations = selected
            .into_iter()
            .map(|(satellite_id, pseudorange_m)| Observation {
                satellite_id,
                pseudorange_m,
            })
            .collect::<Vec<_>>();
        let galileo_nequick = galileo_nequick_for(
            options,
            epoch_iono.galileo_nequick,
            &observations,
            epoch_index,
        )?;

        let assembled = RinexSppEpochInputs {
            epoch_index,
            epoch: epoch_time,
            inputs: SolveInputs {
                observations,
                t_rx_j2000_s: crate::rinex_common::obs_epoch_seconds(receive.product),
                t_rx_second_of_day_s,
                day_of_year,
                initial_guess,
                corrections: options.corrections,
                klobuchar: epoch_iono.klobuchar,
                beidou_klobuchar: epoch_iono.beidou_klobuchar,
                galileo_nequick,
                sbas_iono,
                glonass_channels: base_corrections.glonass_channels.clone(),
                met: options.met,
                robust: options.robust,
                pseudorange_code: crate::spp::PseudorangeCode::SingleFrequency,
                qzss_clock: options.qzss_clock,
                troposphere_model: options.troposphere_model,
            },
        };
        out.push((assembled, receive.product_exact));
    }

    Ok(out)
}

/// Assemble RINEX SPP epochs and solve them serially against the same source.
///
/// The returned vector has one entry per assembled epoch, not one entry per raw
/// RINEX epoch. Per-epoch solve failures are retained in
/// [`RinexSppEpochSolution::solution`], matching [`solve_spp_batch_serial`].
/// RTKLIB broadcast and precise placement use the preserved civil receive labels.
pub fn solve_spp_from_rinex_obs<S>(
    source: &S,
    obs: &ObservationFile,
    options: &RinexSppOptions,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<Vec<RinexSppEpochSolution>, RinexSppError>
where
    S: EphemerisSource + RinexSppAssemblySource,
{
    if source.supports_rtklib_broadcast_spp() || source.supports_rtklib_precise_spp() {
        return solve_spp_from_rinex_obs_exact_with_policy(
            source,
            obs,
            options,
            with_geodetic,
            policy,
        );
    }
    let source = &options.nequick_g_source(source);
    let epochs = spp_inputs_from_rinex_obs(obs, source, options)?;
    let inputs = epochs
        .iter()
        .map(|epoch| epoch.inputs.clone())
        .collect::<Vec<_>>();
    let results = solve_spp_batch_serial(source, &inputs, with_geodetic, policy);
    Ok(epochs
        .into_iter()
        .zip(results)
        .map(|(epoch, solution)| RinexSppEpochSolution {
            epoch_index: epoch.epoch_index,
            epoch: epoch.epoch,
            solution,
        })
        .collect())
}

/// Assemble and solve RINEX epochs using their preserved civil receive labels,
/// each carried exactly to the time scale of the ephemeris queries as
/// [`spp_inputs_from_rinex_obs`] converts it. The reported
/// [`RinexSppEpochSolution::epoch`] is the label the file states.
/// Each epoch's fix has to be inside the limits of
/// [`SolutionValidationOptions::default`](crate::quality::SolutionValidationOptions).
/// [`solve_spp_from_rinex_obs_exact_with_policy`] takes other limits and a coarse
/// search.
pub fn solve_spp_from_rinex_obs_exact<S>(
    source: &S,
    obs: &ObservationFile,
    options: &RinexSppOptions,
    with_geodetic: bool,
) -> Result<Vec<RinexSppEpochSolution>, RinexSppError>
where
    S: EphemerisSource + RinexSppAssemblySource,
{
    let source = &options.nequick_g_source(source);
    let epochs = assemble_rinex_spp(obs, source, options)?;
    Ok(epochs
        .into_iter()
        .map(|(epoch, receive_epoch)| {
            let solution = receive_epoch
                .map(|receive_epoch| exact_inputs_at(&epoch.inputs, receive_epoch))
                .ok_or(SppError::InvalidInput {
                    field: "receive_epoch",
                    kind: SppInputErrorKind::InvalidCivilTime,
                })
                .and_then(|exact| crate::spp::solve_with_exact_epoch(source, &exact, with_geodetic))
                .map_err(SolvePolicyError::Solve);
            RinexSppEpochSolution {
                epoch_index: epoch.epoch_index,
                epoch: epoch.epoch,
                solution,
            }
        })
        .collect())
}

/// Assemble and solve RINEX epochs using their exact civil receive labels, carried
/// to the time scale of the ephemeris queries as [`solve_spp_from_rinex_obs_exact`]
/// carries them, and the validation/coarse-start policy of
/// [`solve_spp_from_rinex_obs`].
pub fn solve_spp_from_rinex_obs_exact_with_policy<S>(
    source: &S,
    obs: &ObservationFile,
    options: &RinexSppOptions,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<Vec<RinexSppEpochSolution>, RinexSppError>
where
    S: EphemerisSource + RinexSppAssemblySource,
{
    let source = &options.nequick_g_source(source);
    let epochs = assemble_rinex_spp(obs, source, options)?;
    Ok(epochs
        .into_iter()
        .map(|(epoch, receive_epoch)| {
            let solution = receive_epoch
                .map(|receive_epoch| exact_inputs_at(&epoch.inputs, receive_epoch))
                .ok_or(SppError::InvalidInput {
                    field: "receive_epoch",
                    kind: SppInputErrorKind::InvalidCivilTime,
                })
                .map_err(SolvePolicyError::Solve)
                .and_then(|exact| {
                    solve_with_exact_epoch_and_policy(source, &exact, with_geodetic, policy)
                });
            RinexSppEpochSolution {
                epoch_index: epoch.epoch_index,
                epoch: epoch.epoch,
                solution,
            }
        })
        .collect())
}

fn klobuchar_from_alpha_beta(value: crate::rinex_nav::KlobucharAlphaBeta) -> KlobucharCoeffs {
    KlobucharCoeffs {
        alpha: value.alpha,
        beta: value.beta,
    }
}

fn initial_guess(
    header: &crate::rinex::observations::ObsHeader,
    options: &RinexSppOptions,
) -> Result<[f64; 4], RinexSppError> {
    if let Some(initial_guess) = options.initial_guess {
        return Ok(initial_guess);
    }
    let approx = header
        .approx_position_m
        .ok_or(RinexSppError::MissingApproxPosition)?;
    Ok([approx[0], approx[1], approx[2], 0.0])
}

/// The Galileo coefficients an assembled epoch carries: the navigation product's
/// by default, or [`GalileoNequickCoeffs::USE_GPS_KLOBUCHAR`] when `options` select the
/// GPS model. With NeQuick-G selected and the ionosphere corrected, an epoch with a
/// Galileo pseudorange and no coefficients is refused rather than given another model's
/// delay.
fn galileo_nequick_for(
    options: &RinexSppOptions,
    coefficients: Option<GalileoNequickCoeffs>,
    observations: &[Observation],
    epoch_index: usize,
) -> Result<Option<GalileoNequickCoeffs>, RinexSppError> {
    match options.galileo_ionosphere {
        GalileoIonosphereModel::GpsKlobuchar => {
            return Ok(Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR));
        }
        GalileoIonosphereModel::Broadcast => return Ok(coefficients),
        GalileoIonosphereModel::NequickG | GalileoIonosphereModel::NequickGFast => {}
    }
    let has_galileo = observations
        .iter()
        .any(|observation| observation.satellite_id.system == GnssSystem::Galileo);
    match coefficients {
        None if options.corrections.ionosphere && has_galileo => {
            Err(RinexSppError::MissingGalileoNequickCoefficients { epoch_index })
        }
        coefficients => Ok(coefficients),
    }
}

/// The SBAS ionosphere grid an assembled epoch carries: that of the source, where the
/// ionosphere is corrected and `options` state no model for Galileo.
fn sbas_grid_for<S: RinexSppAssemblySource + ?Sized>(
    options: &RinexSppOptions,
    source: &S,
    t_gps_j2000_s: f64,
) -> Option<SbasIonoGrid> {
    (options.corrections.ionosphere
        && options.galileo_ionosphere == GalileoIonosphereModel::Broadcast)
        .then(|| source.rinex_spp_sbas_iono_grid_at(t_gps_j2000_s))
        .flatten()
}

/// The ionosphere coefficients of `corrections`, without its GLONASS channels.
fn ionosphere_only(corrections: &RinexSppBroadcastCorrections) -> RinexSppBroadcastCorrections {
    RinexSppBroadcastCorrections {
        klobuchar: corrections.klobuchar,
        beidou_klobuchar: corrections.beidou_klobuchar,
        galileo_nequick: corrections.galileo_nequick,
        glonass_channels: BTreeMap::new(),
    }
}

fn merged_broadcast_corrections(
    header: &crate::rinex::observations::ObsHeader,
    source_corrections: &RinexSppBroadcastCorrections,
) -> RinexSppBroadcastCorrections {
    let mut corrections = source_corrections.clone();
    corrections.glonass_channels.extend(
        header
            .glonass_slots
            .iter()
            .map(|(&slot, &channel)| (slot, channel)),
    );
    corrections
}

/// One RINEX receive epoch on the clocks the solve reads it on.
struct ReceiveTimes {
    /// The GPS label used to select broadcast ionosphere coefficients.
    gps: ObsEpochTime,
    /// The GPS second of day and day of year used by the correction models.
    model_day_arguments: (f64, f64),
    /// The label of the receive instant in the time scale of the ephemeris
    /// queries.
    product: ObsEpochTime,
    /// `product` held exactly, `None` where the observation label is not a valid
    /// date or second.
    product_exact: Option<time::ExactEpoch>,
}

/// Carry an observation label in `observation` to GPS time and to `product`, the
/// time scale of the ephemeris queries. A label already in the target scale, or
/// in a scale that keeps GPS time's labels (QZSS and Galileo time), is kept as
/// the file states it. Otherwise the label is held exactly and moved by the
/// offset between the scales at the instant, read as a decimal number of seconds;
/// a TCG, TDB or TCB label reaches GPS time through its TT epoch
/// ([`coordinate_label_tt`]). `Err` names the scale an epoch has no label in.
fn receive_times(
    label: ObsEpochTime,
    observation: time::TimeScale,
    product: time::TimeScale,
) -> Result<ReceiveTimes, time::TimeScale> {
    let exact = crate::rinex_common::obs_exact_epoch(label);
    // A TCG, TDB or TCB label is carried to TT at its own rate and then to GPS
    // time; every other scale differs from GPS time by an offset fixed on the
    // label's day.
    let to_gps = if matches!(
        observation,
        time::TimeScale::Tcg | time::TimeScale::Tdb | time::TimeScale::Tcb
    ) {
        None
    } else {
        Some(offset_to_gps_s(label, observation).ok_or(time::TimeScale::Gpst)?)
    };
    let gps_exact = match to_gps {
        Some(0.0) => exact,
        Some(to_gps) => Some(
            exact
                .and_then(|epoch| epoch.checked_add_seconds(to_gps))
                .ok_or(time::TimeScale::Gpst)?,
        ),
        None => Some(
            exact
                .and_then(|epoch| coordinate_label_tt(epoch, observation))
                .and_then(|tt| tt.checked_sub_seconds(TT_MINUS_GPS_S))
                .ok_or(time::TimeScale::Gpst)?,
        ),
    };
    // An inserted leap second takes the next GPS day even when the offset is
    // zero, as it was at the end of 1981-06-30.
    let leap_label = label.second >= 60.0
        && matches!(
            observation,
            time::TimeScale::Utc | time::TimeScale::Glonasst
        );
    let gps = if to_gps == Some(0.0) && !leap_label {
        label
    } else {
        gps_exact
            .and_then(civil_label)
            .ok_or(time::TimeScale::Gpst)?
    };
    let model_day_arguments = match to_gps {
        Some(offset) => {
            gps_model_day_arguments(label, observation, offset, gps).ok_or(time::TimeScale::Gpst)?
        }
        None => spp_day_arguments(gps),
    };
    if same_labels(observation, product) {
        return Ok(ReceiveTimes {
            gps,
            model_day_arguments,
            product: label,
            product_exact: exact,
        });
    }
    if same_labels(product, time::TimeScale::Gpst) {
        return Ok(ReceiveTimes {
            gps,
            model_day_arguments,
            product: gps,
            product_exact: gps_exact,
        });
    }
    let product_exact = gps_exact
        .and_then(|epoch| product_epoch(epoch, product))
        .ok_or(product)?;
    let product_label = civil_label(product_exact).ok_or(product)?;
    if matches!(product, time::TimeScale::Utc | time::TimeScale::Glonasst) {
        time::scales::validate_scale_label(
            product,
            product_label.year,
            i32::from(product_label.month),
            i32::from(product_label.day),
            i32::from(product_label.hour),
            i32::from(product_label.minute),
            product_label.second,
        )
        .map_err(|_| product)?;
    }
    Ok(ReceiveTimes {
        gps,
        model_day_arguments,
        product: product_label,
        product_exact: Some(product_exact),
    })
}

/// Whether two time scales label every instant alike: equal scales, or GPS,
/// QZSS and Galileo time, which RINEX and SP3 hold synchronous.
fn same_labels(a: time::TimeScale, b: time::TimeScale) -> bool {
    let gps_like = |scale| {
        matches!(
            scale,
            time::TimeScale::Gpst | time::TimeScale::Qzsst | time::TimeScale::Gst
        )
    };
    a == b || (gps_like(a) && gps_like(b))
}

/// Seconds from a label in `scale` to the GPS-time label of the same instant: zero
/// for GPS, QZSS and Galileo time, 14 s from BeiDou time, -19 s from TAI and
/// -51.184 s from TT. A UTC label takes ERFA `eraDat`'s TAI - UTC on its day, so
/// `23:59:60.5` on a leap-second day is 0.5 s past the next midnight plus the
/// day's count, and a GLONASS-time label is the UTC label three hours earlier.
/// `None` for a UTC or GLONASS-time label UTC does not define and for the
/// coordinate time scales, whose labels [`coordinate_label_tt`] converts.
fn offset_to_gps_s(label: ObsEpochTime, scale: time::TimeScale) -> Option<f64> {
    match scale {
        time::TimeScale::Gpst | time::TimeScale::Qzsst | time::TimeScale::Gst => Some(0.0),
        time::TimeScale::Bdt => Some(14.0),
        time::TimeScale::Tai => Some(-19.0),
        time::TimeScale::Tt => Some(-TT_MINUS_GPS_S),
        time::TimeScale::Utc | time::TimeScale::Glonasst => {
            let fields = (
                label.year,
                i32::from(label.month),
                i32::from(label.day),
                i32::from(label.hour),
                i32::from(label.minute),
                label.second,
            );
            time::scales::validate_scale_label(
                scale, fields.0, fields.1, fields.2, fields.3, fields.4, fields.5,
            )
            .ok()?;
            let tai_minus_utc = time::scales::label_tai_minus_utc(
                scale, fields.0, fields.1, fields.2, fields.3, fields.4, fields.5,
            )?;
            let glonass_s = if scale == time::TimeScale::Glonasst {
                time::GLONASST_MINUS_UTC_S
            } else {
                0.0
            };
            Some(tai_minus_utc - 19.0 - glonass_s)
        }
        time::TimeScale::Tcg | time::TimeScale::Tdb | time::TimeScale::Tcb => None,
    }
}

/// TT - GPS time, seconds: TAI - GPS time (19 s) plus TT - TAI (32.184 s).
const TT_MINUS_GPS_S: f64 = 51.184;

/// The label in `scale` of the GPS-time epoch `gps`: moved by
/// [`offset_from_gps_s`], or for TCG, TDB and TCB carried to TT and then by
/// [`coordinate_epoch`].
pub(crate) fn product_epoch(
    gps: time::ExactEpoch,
    scale: time::TimeScale,
) -> Option<time::ExactEpoch> {
    match scale {
        time::TimeScale::Tcg | time::TimeScale::Tdb | time::TimeScale::Tcb => {
            coordinate_epoch(gps.checked_add_seconds(TT_MINUS_GPS_S)?, scale)
        }
        _ => gps.checked_add_seconds(offset_from_gps_s(gps, scale)?),
    }
}

/// The TCG, TDB or TCB label of the TT epoch `tt`; `None` for any other scale.
///
/// TDB is TT plus [`time::tdb_minus_tt_seconds`] at `tt`, the series every
/// [`time::TimeScales`] applies. TCG and TCB run at the IAU 2000 Resolution B1.9
/// and IAU 2006 Resolution B3 rates from 1977-01-01 00:00:32.184 TT, in the form
/// ERFA `eraTttcg` and `eraTdbtcb` evaluate:
/// TCG - TT = (TT - T₀) L_G / (1 - L_G) and
/// TCB - TDB = (TDB - T₀ - TDB₀) L_B / (1 - L_B) - TDB₀.
/// Each offset is computed in `f64` from the exact epoch and added once.
fn coordinate_epoch(tt: time::ExactEpoch, scale: time::TimeScale) -> Option<time::ExactEpoch> {
    let reference = time::ExactEpoch::from_civil(1977, 1, 1, 0, 0, TT_MINUS_TAI_S)?;
    let tdb = || tt.checked_add_seconds(time::tdb_minus_tt_seconds(tt.j2000_seconds()));
    match scale {
        time::TimeScale::Tcg => {
            let rate = time::scales::TT_TCG_RATE_L_G / (1.0 - time::scales::TT_TCG_RATE_L_G);
            tt.checked_add_seconds(tt.seconds_since(reference) * rate)
        }
        time::TimeScale::Tdb => tdb(),
        time::TimeScale::Tcb => {
            let tdb = tdb()?;
            let rate = time::scales::TDB_TCB_RATE_L_B / (1.0 - time::scales::TDB_TCB_RATE_L_B);
            let tdb0 = time::scales::TDB_TCB_OFFSET_TDB0_S;
            tdb.checked_add_seconds((tdb.seconds_since(reference) - tdb0) * rate - tdb0)
        }
        _ => None,
    }
}

/// The TT epoch of the TCG, TDB or TCB label `label`, the inverse of
/// [`coordinate_epoch`]; `None` for any other scale.
///
/// TCG and TCB follow the same resolutions in the form ERFA `eraTcgtt` and
/// `eraTcbtdb` evaluate: TT = TCG - (TCG - T₀) L_G and
/// TDB = TCB - (TCB - T₀) L_B + TDB₀. The TT of a TDB epoch is the epoch whose
/// TT plus [`time::tdb_minus_tt_seconds`] is that TDB. The series changes by less
/// than 3.4e-10 s per second, so each iteration of the fixed point shrinks its
/// error by that factor, and three take it from the 1.7 ms of the series to below
/// the rounding of its value. Each offset is computed in `f64` from the exact
/// epoch and subtracted once; TDB₀ is added as the decimal it is.
fn coordinate_label_tt(
    label: time::ExactEpoch,
    scale: time::TimeScale,
) -> Option<time::ExactEpoch> {
    let reference = time::ExactEpoch::from_civil(1977, 1, 1, 0, 0, TT_MINUS_TAI_S)?;
    let tt_of_tdb = |tdb: time::ExactEpoch| {
        let tdb_s = tdb.j2000_seconds();
        let mut tdb_minus_tt = 0.0;
        for _ in 0..3 {
            tdb_minus_tt = time::tdb_minus_tt_seconds(tdb_s - tdb_minus_tt);
        }
        tdb.checked_sub_seconds(tdb_minus_tt)
    };
    match scale {
        time::TimeScale::Tcg => label
            .checked_sub_seconds(label.seconds_since(reference) * time::scales::TT_TCG_RATE_L_G),
        time::TimeScale::Tdb => tt_of_tdb(label),
        time::TimeScale::Tcb => tt_of_tdb(
            label
                .checked_sub_seconds(
                    label.seconds_since(reference) * time::scales::TDB_TCB_RATE_L_B,
                )?
                .checked_add_seconds(time::scales::TDB_TCB_OFFSET_TDB0_S)?,
        ),
        _ => None,
    }
}

/// Seconds from the GPS-time epoch `gps` to the label of the same instant in
/// `scale`, the inverse of [`offset_to_gps_s`]. UTC takes the TAI - UTC of the UTC
/// day the instant falls on, found as ERFA `eraTaiutc` finds it; an instant inside
/// an inserted leap second takes the count of the day that ends, which places it
/// at the next midnight's label as RTKLIB `gpst2utc` does. `None` for a coordinate
/// time scale, which [`coordinate_epoch`] converts.
fn offset_from_gps_s(gps: time::ExactEpoch, scale: time::TimeScale) -> Option<f64> {
    match scale {
        time::TimeScale::Gpst | time::TimeScale::Qzsst | time::TimeScale::Gst => Some(0.0),
        time::TimeScale::Bdt => Some(-14.0),
        time::TimeScale::Tai => Some(19.0),
        time::TimeScale::Tt => Some(TT_MINUS_GPS_S),
        time::TimeScale::Utc => utc_minus_gps_s(gps),
        time::TimeScale::Glonasst => Some(utc_minus_gps_s(gps)? + time::GLONASST_MINUS_UTC_S),
        time::TimeScale::Tcg | time::TimeScale::Tdb | time::TimeScale::Tcb => None,
    }
}

/// UTC - GPS time at the GPS-time epoch `gps`, seconds. TAI is `gps` plus 19 s, and
/// UTC is TAI less the TAI - UTC of the UTC day it lands on. From 1972 the count is
/// a whole number of seconds and one correction settles it: where the first guess
/// lands on a day with another count, that day's count is taken. Before 1972 the
/// rubber-second offset drifts within the day and is iterated three times, as
/// `eraTaiutc` iterates it.
fn utc_minus_gps_s(gps: time::ExactEpoch) -> Option<f64> {
    let tai = gps.checked_add_seconds(19.0)?;
    let tai_minus_utc_at = |utc: time::ExactEpoch| {
        let (midnight_jd, day_fraction) = utc.split_julian_date();
        time::scales::tai_minus_utc_on_day(midnight_jd, day_fraction)
    };
    let mut tai_minus_utc = tai_minus_utc_at(tai);
    for _ in 0..3 {
        let next = tai_minus_utc_at(tai.checked_sub_seconds(tai_minus_utc)?);
        if !next.is_finite() {
            return None;
        }
        if next == tai_minus_utc {
            break;
        }
        let whole_seconds = tai_minus_utc.fract() == 0.0 && next.fract() == 0.0;
        tai_minus_utc = next;
        if whole_seconds {
            break;
        }
    }
    Some(19.0 - tai_minus_utc)
}

/// The civil label of an exact epoch, in the epoch's own time scale, with the
/// second of the minute the `f64` nearest the exact second. `None` for a date
/// before Julian day number 0 or a year outside `i32`.
fn civil_label(epoch: time::ExactEpoch) -> Option<ObsEpochTime> {
    // An epoch just below a whole second, held as that second less a remainder,
    // belongs to the second before it.
    let before_whole_second = epoch.attoseconds() == 0 && epoch.sub_attosecond().0 < 0;
    let whole = i128::from(epoch.whole_seconds()) - i128::from(before_whole_second);
    let mut from_midnight = whole + i128::from(J2000_NOON_OFFSET_S);
    let mut second = epoch.seconds_modulo(60)?;
    if second >= 60.0 {
        // Rounding to nearest binary64 carried a sub-half-ULP remainder below
        // 60 s onto the start of the next minute.
        from_midnight += 60 - from_midnight.rem_euclid(60);
        second = 0.0;
    }
    let day = from_midnight.div_euclid(i128::from(SECONDS_PER_DAY_I64));
    let second_of_day = from_midnight.rem_euclid(i128::from(SECONDS_PER_DAY_I64));
    let julian_day_number = i64::try_from(i128::from(J2000_JULIAN_DAY_NUMBER) + day).ok()?;
    if julian_day_number < 0 {
        return None;
    }
    let (year, month, day_of_month) = time::civil_from_julian_day_number(julian_day_number);
    Some(ObsEpochTime {
        year: i32::try_from(year).ok()?,
        month: u8::try_from(month).ok()?,
        day: u8::try_from(day_of_month).ok()?,
        hour: u8::try_from(second_of_day / 3_600).ok()?,
        minute: u8::try_from(second_of_day % 3_600 / 60).ok()?,
        second,
    })
}

/// GPS model arguments using the offset already applied to the receive epoch.
/// UTC and GLONASS labels with a negative GPS - UTC offset use the converted
/// GPS label. The other offsets use RTKLIB `timeadd` split-second arithmetic.
fn gps_model_day_arguments(
    label: ObsEpochTime,
    scale: time::TimeScale,
    offset: f64,
    gps_label: ObsEpochTime,
) -> Option<(f64, f64)> {
    if same_labels(scale, time::TimeScale::Gpst) {
        return Some(spp_day_arguments(label));
    }
    let glonass_shift = if scale == time::TimeScale::Glonasst {
        time::GLONASST_MINUS_UTC_S
    } else {
        0.0
    };
    if matches!(scale, time::TimeScale::Utc | time::TimeScale::Glonasst) && offset < -glonass_shift
    {
        return Some(spp_day_arguments(gps_label));
    }
    let epoch = time::RtklibEpoch::from_valid_civil(
        label.year,
        label.month.into(),
        label.day.into(),
        label.hour.into(),
        label.minute.into(),
        label.second,
    )?;
    let gps = if scale == time::TimeScale::Glonasst {
        let (whole, fraction) = epoch.parts();
        let utc_whole = whole.checked_sub(glonass_shift as i64)?;
        time::RtklibEpoch::new(utc_whole, fraction)?.checked_add_seconds(offset + glonass_shift)?
    } else {
        epoch.checked_add_seconds(offset)?
    };
    let (day, second) = gps.whole_day_of_year_and_second();
    let (_, fraction) = gps.parts();
    let next_day = (day + 1) as f64;
    Some((
        (second as f64 + fraction).min(SECONDS_PER_DAY.next_down()),
        time::civil::days_from_seconds(day * SECONDS_PER_DAY_I64 + second, fraction)
            .min(next_day.next_down()),
    ))
}

fn spp_day_arguments(epoch: ObsEpochTime) -> (f64, f64) {
    let month = i32::from(epoch.month);
    let day = i32::from(epoch.day);
    let hour = i32::from(epoch.hour);
    let minute = i32::from(epoch.minute);
    let next_day = (time::day_of_year_int(epoch.year, month, day) + 1) as f64;
    (
        time::second_of_day(hour, minute, epoch.second).min(SECONDS_PER_DAY.next_down()),
        time::day_of_year(epoch.year, month, day, hour, minute, epoch.second)
            .min(next_day.next_down()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::time::{RtklibEpoch, TimeScale};
    use crate::rinex_obs::SignalPolicy;
    use crate::rtcm::{MsmHeader, MsmKind, MsmMessage, MsmSatellite, MsmSignal};

    #[derive(Default)]
    struct NoCorrections;

    impl RinexSppAssemblySource for NoCorrections {
        fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
            RinexSppBroadcastCorrections::default()
        }
    }

    #[cfg(sidereon_repo_tests)]
    fn bdt_rinex_test_context() -> (Sp3, BroadcastEphemeris, ObservationFile, RinexSppOptions) {
        let product = Sp3::parse(include_bytes!(
            "../tests/fixtures/sp3/made_up_day_20201770000_01D_05M.sp3"
        ))
        .unwrap();
        let mut broadcast = BroadcastEphemeris::from_nav(include_str!(
            "../tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
        ))
        .unwrap();
        broadcast.set_selection_policy(
            crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference,
        );
        let rinex =
            include_str!("../tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx");
        let (header, body) = rinex.split_once("\n> ").unwrap();
        let epoch = body.split("\n> ").nth(1).unwrap();
        let bdt_header = header
            .replace(
                "25     0     0    0.0000000     GPS",
                "25     0     0   16.0000000     BDT",
            )
            .replace(
                "25     0    59   30.0000000     GPS",
                "25     0     0   16.0000000     BDT",
            );
        let bdt_epoch = epoch.replacen("00 00 30.0000000", "00 00 16.0000000", 1);
        let obs = ObservationFile::parse(&format!("{bdt_header}\n> {bdt_epoch}\n")).unwrap();
        let options = RinexSppOptions::new(SignalPolicy {
            codes: [(GnssSystem::Gps, vec!["C1C".to_owned()])].into(),
        })
        .with_corrections(Corrections {
            ionosphere: false,
            troposphere: true,
        })
        .with_troposphere_model(TroposphereModel::Rtklib);
        (product, broadcast, obs, options)
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn precise_beidou_clock_keeps_its_ionosphere_free_datum() {
        struct MissingClock;
        impl EphemerisSource for MissingClock {
            fn position_clock_at_j2000_s(
                &self,
                _: GnssSatelliteId,
                _: f64,
            ) -> Option<([f64; 3], f64)> {
                None
            }

            fn supports_rtklib_precise_state(&self) -> bool {
                true
            }

            fn rtklib_precise_state(
                &self,
                _: GnssSatelliteId,
                _: RtklibEpoch,
            ) -> Result<Option<crate::spp::RtklibPreciseState>, SppError> {
                Ok(Some(crate::spp::RtklibPreciseState {
                    position_m: [20e6, 10e6, 10e6],
                    clock_s: 0.0,
                    variance_m2: 1.0,
                }))
            }
        }

        let (product, broadcast, obs, options) = bdt_rinex_test_context();
        let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
        let fallback = RinexSppSource::with_broadcast_context(&MissingClock, &broadcast);
        let epochs = spp_inputs_from_rinex_obs(&obs, &broadcast, &options).unwrap();
        let t = epochs[0].inputs.t_rx_j2000_s;
        let epoch = crate::astro::time::RtklibEpoch::new(t as i64, t.fract()).unwrap();
        let mut checked = 0;
        for prn in 1..=46 {
            let sat = crate::GnssSatelliteId {
                system: GnssSystem::BeiDou,
                prn,
            };
            let Some(clock) = broadcast.precise_spp_clock(sat, epoch, 23e6) else {
                continue;
            };
            let Some(placed) = source
                .try_rtklib_placed_satellite(sat, epoch, 23e6)
                .unwrap()
            else {
                continue;
            };
            if !placed.used_fallback_clock && clock.beidou_if_code_delay_m != 0.0 {
                assert_eq!(placed.beidou_if_code_delay_m, 0.0);
                let fallback = fallback
                    .try_rtklib_placed_satellite(sat, epoch, 23e6)
                    .unwrap()
                    .unwrap();
                assert!(fallback.used_fallback_clock);
                assert_eq!(
                    fallback.beidou_if_code_delay_m.to_bits(),
                    clock.beidou_if_code_delay_m.to_bits()
                );
                checked += 1;
            }
        }
        assert!(checked > 0);
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn precise_rinex_spp_converts_bdt_observations_through_ut1_tracking() {
        use crate::spp::Ut1Tracked;

        let (product, broadcast, obs, options) = bdt_rinex_test_context();
        let source = RinexSppSource::with_broadcast_context(&product, &broadcast);
        let tracked = Ut1Tracked::new(&source);
        let policy = SolvePolicy::default();
        let reference = solve_spp_from_rinex_obs_exact(&source, &obs, &options, false)
            .unwrap()
            .remove(0)
            .solution
            .unwrap();
        assert_eq!(
            reference.position.as_array()[0].to_bits(),
            0x414b_544c_a703_a5e7
        );
        for results in [
            solve_spp_from_rinex_obs(&tracked, &obs, &options, false, policy),
            solve_spp_from_rinex_obs_exact(&tracked, &obs, &options, false),
            solve_spp_from_rinex_obs_exact_with_policy(&tracked, &obs, &options, false, policy),
        ] {
            let mut results = results.unwrap();
            assert_eq!(results.len(), 1);
            let result = results.remove(0);
            assert_eq!(result.epoch.second, 16.0);
            let solution = result.solution.unwrap();
            assert_eq!(
                solution.position.as_array().map(f64::to_bits),
                reference.position.as_array().map(f64::to_bits)
            );
            assert_eq!(
                solution.rx_clock_s.to_bits(),
                reference.rx_clock_s.to_bits()
            );
            assert_eq!(solution.used_sats, reference.used_sats);
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn standalone_rinex_spp_assembly_converts_bdt_through_source_wrapper() {
        struct Wrapped<'a>(RinexSppSource<'a, Sp3>);

        impl RinexSppAssemblySource for Wrapped<'_> {
            fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
                self.0.rinex_spp_broadcast_corrections()
            }

            fn rinex_spp_ionosphere_at(
                &self,
                t_j2000_s: f64,
                corrections: &mut RinexSppBroadcastCorrections,
            ) {
                self.0.rinex_spp_ionosphere_at(t_j2000_s, corrections);
            }
        }

        impl EphemerisSource for Wrapped<'_> {
            fn query_time_scale(&self) -> Option<time::TimeScale> {
                self.0.query_time_scale()
            }

            fn position_clock_at_j2000_s(
                &self,
                sat: GnssSatelliteId,
                t_j2000_s: f64,
            ) -> Option<([f64; 3], f64)> {
                self.0.position_clock_at_j2000_s(sat, t_j2000_s)
            }

            fn supports_rtklib_precise_spp(&self) -> bool {
                self.0.supports_rtklib_precise_spp()
            }

            fn try_rtklib_placed_satellite(
                &self,
                sat: GnssSatelliteId,
                epoch: time::RtklibEpoch,
                pseudorange_m: f64,
            ) -> Result<Option<crate::spp::RtklibPlacedSatellite>, SppError> {
                self.0
                    .try_rtklib_placed_satellite(sat, epoch, pseudorange_m)
            }
        }

        let (product, broadcast, obs, options) = bdt_rinex_test_context();
        let source = Wrapped(RinexSppSource::with_broadcast_context(&product, &broadcast));
        let assembled = spp_inputs_from_rinex_obs(&obs, &source, &options)
            .unwrap()
            .remove(0);
        let exact = assembled.exact_solve_inputs().unwrap();
        let solution = solve_with_exact_epoch(&source, &exact, false).unwrap();
        assert_eq!(
            solution.position.as_array()[0].to_bits(),
            0x414b_544c_a703_a5e7
        );
        assert_eq!(assembled.epoch.second, 16.0);
        assert_eq!(exact.inputs.t_rx_second_of_day_s, 30.0);
    }

    #[test]
    fn assembled_exact_spp_preserves_the_tt_receive_fraction() {
        use std::cell::Cell;

        #[derive(Default)]
        struct PreciseSource(Cell<Option<RtklibEpoch>>);

        impl RinexSppAssemblySource for PreciseSource {
            fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
                RinexSppBroadcastCorrections::default()
            }
        }

        impl EphemerisSource for PreciseSource {
            fn position_clock_at_j2000_s(
                &self,
                _: GnssSatelliteId,
                _: f64,
            ) -> Option<([f64; 3], f64)> {
                None
            }

            fn supports_rtklib_precise_spp(&self) -> bool {
                true
            }

            fn rtklib_placed_satellite(
                &self,
                _: GnssSatelliteId,
                epoch: RtklibEpoch,
                _: f64,
            ) -> Option<crate::spp::RtklibPlacedSatellite> {
                self.0.set(Some(epoch));
                None
            }
        }

        let source = PreciseSource::default();
        for second in [51.25, 51.234_567_8, 12.25] {
            let mut obs = relabelled_esbc(
                Some("GPS"),
                ObsEpochTime {
                    year: 2020,
                    month: 6,
                    day: 25,
                    hour: 23,
                    minute: 59,
                    second,
                },
            );
            obs.header.time_of_first_obs.as_mut().unwrap().1 = TimeScale::Tt;
            let options = RinexSppOptions::default_for(&obs)
                .unwrap()
                .with_corrections(Corrections::NONE);
            let direct = solve_spp_from_rinex_obs_exact(&source, &obs, &options, false).unwrap();
            assert!(matches!(
                direct[0].solution,
                Err(SolvePolicyError::Solve(SppError::TooFewSatellites { .. }))
            ));
            let expected = source.0.take().unwrap().parts();

            let assembled = spp_inputs_from_rinex_obs(&obs, &source, &options).unwrap();
            let exact = assembled[0].exact_solve_inputs().unwrap();
            assert!(matches!(
                solve_with_exact_epoch(&source, &exact, false),
                Err(SppError::TooFewSatellites { .. })
            ));
            let actual = source.0.take().unwrap().parts();
            assert_eq!(actual.0, expected.0);
            assert_eq!(actual.1.to_bits(), expected.1.to_bits(), "{second} TT");
        }
    }

    fn synthetic_rtcm_messages() -> Vec<MsmMessage> {
        vec![MsmMessage {
            message_number: 1074,
            system: GnssSystem::Gps,
            kind: MsmKind::Msm4,
            header: MsmHeader {
                reference_station_id: 0,
                epoch_time: 12_345,
                multiple_message: false,
                iods: 1,
                reserved: 0,
                clock_steering: 0,
                external_clock: 0,
                divergence_free_smoothing: false,
                smoothing_interval: 0,
            },
            signal_mask: 0xC000_0000,
            satellites: vec![MsmSatellite {
                id: 1,
                rough_range_ms: Some(100),
                rough_range_mod1: 512,
                extended_info: None,
                rough_phase_range_rate_m_s: None,
            }],
            signals: vec![
                MsmSignal {
                    satellite_id: 1,
                    signal_id: 1,
                    fine_pseudorange: Some(1 << 24),
                    lock_time_indicator: Some(0),
                    half_cycle_ambiguity: Some(false),
                    cnr: Some(0),
                    fine_phase_range: Some(0),
                    fine_phase_range_rate: None,
                },
                MsmSignal {
                    satellite_id: 1,
                    signal_id: 2,
                    fine_pseudorange: Some(0),
                    lock_time_indicator: Some(0),
                    half_cycle_ambiguity: Some(false),
                    cnr: Some(0),
                    fine_phase_range: Some(0),
                    fine_phase_range_rate: None,
                },
            ],
            trailing_bits: Vec::new(),
        }]
    }

    #[test]
    fn rtcm_msm_helper_assembles_single_epoch_with_signal_selection() {
        let messages = synthetic_rtcm_messages();
        let options = RinexSppOptions::new(SignalPolicy::default_for(3.03).expect("policy"));
        let inputs =
            spp_inputs_from_rtcm_msm(&messages, &NoCorrections, &options, |_system, _raw| {
                Some((
                    1_234_567.0,
                    ObsEpochTime {
                        year: 2026,
                        month: 7,
                        day: 7,
                        hour: 0,
                        minute: 0,
                        second: 0.0,
                    },
                ))
            })
            .expect("convert");

        assert_eq!(inputs.len(), 1);
        let epoch = &inputs[0];
        assert_eq!(epoch.inputs.observations.len(), 1);
        assert_eq!(epoch.inputs.observations[0].satellite_id.to_string(), "G01");
        assert_eq!(
            epoch.inputs.observations[0].pseudorange_m as i64,
            30_129_142
        );
    }

    #[test]
    fn exact_rinex_policy_route_preserves_coarse_start_and_reporting() {
        let nav = crate::ephemeris::BroadcastEphemeris::from_nav(include_str!(
            "../tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
        ))
        .expect("parse NAV fixture");
        let observation_text =
            include_str!("../tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx");
        let first_epoch_end = observation_text
            .match_indices("\n>")
            .nth(1)
            .map_or(observation_text.len(), |(index, _)| index + 1);
        let obs = ObservationFile::parse(&observation_text[..first_epoch_end])
            .expect("parse first observation epoch");
        let signal_policy = SignalPolicy {
            codes: [(GnssSystem::Gps, vec!["C1C".to_string()])]
                .into_iter()
                .collect(),
        };
        let options = RinexSppOptions::new(signal_policy);
        let assembled =
            spp_inputs_from_rinex_obs(&obs, &nav, &options).expect("assemble exact receive label");
        assert_eq!(assembled.len(), 1);
        let exact_inputs = assembled[0]
            .exact_solve_inputs()
            .expect("construct exact solve inputs");
        let policy = SolvePolicy {
            coarse_search_seeds: Some(2),
            ..SolvePolicy::default()
        };
        let direct =
            crate::spp::solve_with_exact_epoch_and_policy(&nav, &exact_inputs, false, policy)
                .expect("direct exact policy solve");
        let via_rinex =
            solve_spp_from_rinex_obs_exact_with_policy(&nav, &obs, &options, false, policy)
                .expect("public exact RINEX policy route");
        assert_eq!(via_rinex.len(), 1);
        assert_eq!(via_rinex[0].epoch_index, assembled[0].epoch_index);
        assert_eq!(via_rinex[0].epoch, assembled[0].epoch);
        let reported = via_rinex[0]
            .solution
            .as_ref()
            .expect("RINEX route reports its solution");
        assert_eq!(reported.metadata, direct.metadata);
        assert_eq!(reported.used_sats, direct.used_sats);
        assert_eq!(
            reported.position.as_array().map(f64::to_bits),
            direct.position.as_array().map(f64::to_bits)
        );
        assert_eq!(reported.rx_clock_s.to_bits(), direct.rx_clock_s.to_bits());
    }

    /// NeQuick-G selected for Galileo, with the ionosphere corrected, refuses an epoch
    /// with a Galileo pseudorange and no `GAL` coefficients rather than give Galileo
    /// the GPS Klobuchar delay. An epoch the coefficients cannot reach, with the
    /// ionosphere left uncorrected or no Galileo pseudorange, assembles without them.
    #[test]
    fn nequick_g_assembly_refuses_an_epoch_without_gal_coefficients() {
        let nav = crate::ephemeris::BroadcastEphemeris::from_nav(include_str!(
            "../tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
        ))
        .expect("parse NAV fixture");
        let gal = nav.iono_corrections().galileo.expect("GAL coefficients");
        let without_gal = crate::ephemeris::BroadcastEphemeris::new(nav.records().to_vec())
            .expect("records without a header");
        assert_eq!(without_gal.iono_corrections().galileo, None);
        let observation_text =
            include_str!("../tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx");
        let first_epoch_end = observation_text
            .match_indices("\n>")
            .nth(1)
            .map_or(observation_text.len(), |(index, _)| index + 1);
        let obs = ObservationFile::parse(&observation_text[..first_epoch_end])
            .expect("parse first observation epoch");
        let default = RinexSppOptions::default_for(&obs).expect("policy");
        let nequick = default
            .clone()
            .with_galileo_ionosphere(GalileoIonosphereModel::NequickG);

        let assembled = spp_inputs_from_rinex_obs(&obs, &nav, &nequick).expect("assemble");
        assert!(assembled[0]
            .inputs
            .observations
            .iter()
            .any(|observation| observation.satellite_id.system == GnssSystem::Galileo));
        assert_eq!(assembled[0].inputs.galileo_nequick, Some(gal));

        assert_eq!(
            spp_inputs_from_rinex_obs(&obs, &without_gal, &nequick).unwrap_err(),
            RinexSppError::MissingGalileoNequickCoefficients {
                epoch_index: assembled[0].epoch_index
            }
        );
        assert_eq!(
            solve_spp_from_rinex_obs(&without_gal, &obs, &nequick, false, SolvePolicy::default())
                .unwrap_err(),
            RinexSppError::MissingGalileoNequickCoefficients {
                epoch_index: assembled[0].epoch_index
            }
        );

        let mut uncorrected = nequick.clone();
        uncorrected.corrections = Corrections {
            ionosphere: false,
            troposphere: true,
        };
        let mut no_galileo = nequick.clone();
        no_galileo.satellites = Some(
            assembled[0]
                .inputs
                .observations
                .iter()
                .map(|observation| observation.satellite_id)
                .filter(|satellite| satellite.system != GnssSystem::Galileo)
                .collect(),
        );
        for options in [&default, &uncorrected, &no_galileo] {
            let epochs = spp_inputs_from_rinex_obs(&obs, &without_gal, options).expect("assemble");
            assert_eq!(epochs[0].inputs.galileo_nequick, None);
        }
    }

    fn single_signal_msm(kind: MsmKind, satellite_id: u8, fine_pseudorange: i32) -> MsmMessage {
        let rate = kind.carries_phase_range_rate();
        let phase = kind.carries_phase_range();
        let mut message = synthetic_rtcm_messages().remove(0);
        message.message_number = 1070 + u16::from(kind.number());
        message.kind = kind;
        message.signal_mask = 1 << (32 - 2);
        message.satellites[0].id = satellite_id;
        message.satellites[0].rough_range_ms = kind.carries_rough_range_ms().then_some(100);
        message.satellites[0].extended_info = rate.then_some(0);
        message.signals = vec![MsmSignal {
            satellite_id,
            signal_id: 2,
            fine_pseudorange: kind.carries_pseudorange().then_some(fine_pseudorange),
            lock_time_indicator: phase.then_some(0),
            half_cycle_ambiguity: phase.then_some(false),
            cnr: kind.carries_cnr().then_some(0),
            fine_phase_range: phase.then_some(0),
            fine_phase_range_rate: rate.then_some(0),
        }];
        message
    }

    fn solve_inputs(messages: &[MsmMessage]) -> Vec<RtcmSppEpochInputs> {
        let options = RinexSppOptions::new(SignalPolicy::default_for(3.03).expect("policy"));
        spp_inputs_from_rtcm_msm(messages, &NoCorrections, &options, |_system, _raw| {
            Some((
                1_234_567.0,
                ObsEpochTime {
                    year: 2026,
                    month: 7,
                    day: 7,
                    hour: 0,
                    minute: 0,
                    second: 0.0,
                },
            ))
        })
        .expect("convert")
    }

    #[test]
    fn msm_does_not_mix_receivers_at_the_same_epoch() {
        let first = single_signal_msm(MsmKind::Msm4, 1, 0);
        let mut second = single_signal_msm(MsmKind::Msm4, 2, 0);
        second.header.reference_station_id = first.header.reference_station_id + 1;
        let epochs = solve_inputs(&[first, second]);
        assert_eq!(epochs.len(), 2);
        for (index, row) in epochs.iter().enumerate() {
            assert_eq!(row.epoch_index, index);
            assert_eq!(row.inputs.observations.len(), 1);
        }
    }

    #[test]
    fn msm_retains_valid_seconds_immediately_before_midnight() {
        let messages = [single_signal_msm(MsmKind::Msm4, 1, 0)];
        let options = RinexSppOptions::new(SignalPolicy::default_for(3.03).expect("policy"));
        for (year, month, day, second, next_day) in [
            (2020, 12, 31, 59.999_999_999_999_99, 367.0_f64),
            (2020, 6, 24, 59.999_999_999_999_99, 177.0),
            (2016, 12, 31, 60.0, 367.0),
            (2016, 12, 31, 60.5, 367.0),
        ] {
            let epoch = ObsEpochTime {
                year,
                month,
                day,
                hour: 23,
                minute: 59,
                second,
            };
            let receive = time::j2000_seconds(year, month.into(), day.into(), 23, 59, second);
            let rows = spp_inputs_from_rtcm_msm(&messages, &NoCorrections, &options, |_, _| {
                Some((receive, epoch))
            })
            .unwrap();
            let row = &rows[0];
            crate::spp::validate_solve_inputs(&row.inputs).unwrap();
            assert_eq!(row.inputs.t_rx_j2000_s.to_bits(), receive.to_bits());
            assert_eq!(row.epoch.second.to_bits(), second.to_bits());
            assert_eq!(
                row.inputs.t_rx_second_of_day_s.to_bits(),
                86_400.0_f64.to_bits() - 1
            );
            assert_eq!(row.inputs.day_of_year.to_bits(), next_day.to_bits() - 1);
        }
    }

    #[test]
    fn msm_rejects_nonfinite_receive_seconds() {
        let messages = [single_signal_msm(MsmKind::Msm4, 1, 0)];
        let options = RinexSppOptions::new(SignalPolicy::default_for(3.03).expect("policy"));
        let epoch = ObsEpochTime {
            year: 2020,
            month: 6,
            day: 24,
            hour: 0,
            minute: 0,
            second: 0.0,
        };
        for receive in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let result = spp_inputs_from_rtcm_msm(&messages, &NoCorrections, &options, |_, _| {
                Some((receive, epoch))
            });
            assert!(matches!(
                result,
                Err(RinexSppError::Observation(CoreError::InvalidInput(_)))
            ));
        }
    }

    #[test]
    fn msm_rejects_an_invalid_receive_calendar() {
        let messages = [single_signal_msm(MsmKind::Msm4, 1, 0)];
        let options = RinexSppOptions::new(SignalPolicy::default_for(3.03).expect("policy"));
        for (month, day, hour, minute, second) in [
            (12, 31, 23, 59, 60.0),
            (6, 31, 0, 0, 0.0),
            (6, 24, 25, 0, 0.0),
        ] {
            let epoch = ObsEpochTime {
                year: 2020,
                month,
                day,
                hour,
                minute,
                second,
            };
            let result = spp_inputs_from_rtcm_msm(&messages, &NoCorrections, &options, |_, _| {
                Some((1.0, epoch))
            });
            assert!(matches!(
                result,
                Err(RinexSppError::Observation(CoreError::InvalidInput(_)))
            ));
        }
    }

    #[test]
    fn msm_rejects_a_skipped_utc_label() {
        let messages = [single_signal_msm(MsmKind::Msm4, 1, 0)];
        let options = RinexSppOptions::new(SignalPolicy::default_for(3.03).expect("policy"));
        let assemble = |second| {
            spp_inputs_from_rtcm_msm(&messages, &NoCorrections, &options, |_, _| {
                Some((
                    1.0,
                    ObsEpochTime {
                        year: 1961,
                        month: 7,
                        day: 31,
                        hour: 23,
                        minute: 59,
                        second,
                    },
                ))
            })
        };
        assert!(matches!(
            assemble(59.97),
            Err(RinexSppError::Observation(CoreError::InvalidInput(_)))
        ));
        assert_eq!(assemble(59.94).unwrap()[0].epoch.second, 59.94);
    }

    #[test]
    fn msm_checks_the_extent_of_a_historical_leap_label() {
        let messages = [single_signal_msm(MsmKind::Msm4, 1, 0)];
        let options = RinexSppOptions::new(SignalPolicy::default_for(3.03).expect("policy"));
        let assemble = |second| {
            let epoch = ObsEpochTime {
                year: 1971,
                month: 12,
                day: 31,
                hour: 23,
                minute: 59,
                second,
            };
            spp_inputs_from_rtcm_msm(&messages, &NoCorrections, &options, |_, _| {
                Some((1.0, epoch))
            })
        };
        let rows = assemble(60.05).unwrap();
        crate::spp::validate_solve_inputs(&rows[0].inputs).unwrap();
        assert!(matches!(
            assemble(60.5),
            Err(RinexSppError::Observation(CoreError::InvalidInput(_)))
        ));
    }

    /// A UTC leap-second label keeps its label and receive seconds; its clock and
    /// seasonal arguments are those of 2017-01-01 00:00:17 GPS, the offset in force
    /// before midnight (17 s) added to it.
    #[test]
    fn rinex_utc_leap_second_assembles_solver_ready_fields() {
        let label = ObsEpochTime {
            year: 2016,
            month: 12,
            day: 31,
            hour: 23,
            minute: 59,
            second: 60.0,
        };
        let obs = relabelled_esbc(Some("UTC"), label);
        let options = RinexSppOptions::default_for(&obs).unwrap();
        let rows = spp_inputs_from_rinex_obs(&obs, &NoCorrections, &options).unwrap();
        let [row] = rows.as_slice() else {
            panic!("expected one observation epoch");
        };
        crate::spp::validate_solve_inputs(&row.inputs).unwrap();
        assert_eq!(row.epoch.second.to_bits(), 60.0_f64.to_bits());
        // The leap second is 2017-01-01 00:00:17 GPS time. A source that declares
        // no time scale keeps the UTC label for the receive epoch.
        assert_eq!(
            row.inputs.t_rx_j2000_s.to_bits(),
            time::j2000_seconds(2016, 12, 31, 23, 59, 60.0).to_bits()
        );
        assert_eq!(
            row.inputs.t_rx_second_of_day_s.to_bits(),
            17.0_f64.to_bits()
        );
        assert_eq!(
            row.inputs.day_of_year.to_bits(),
            time::day_of_year(2017, 1, 1, 0, 0, 17.0).to_bits()
        );
        let exact = row.exact_solve_inputs().unwrap();
        assert_eq!(
            exact.receive_epoch,
            time::ExactEpoch::from_civil(2017, 1, 1, 0, 0, 0.0).unwrap()
        );
    }

    /// The first epoch of the ESBC observation fixture, relabelled: its epoch line
    /// carries `label` and `TIME OF FIRST OBS` names `time_system`, or is left out
    /// with `None`.
    fn relabelled_esbc(time_system: Option<&str>, label: ObsEpochTime) -> ObservationFile {
        ObservationFile::parse(&relabelled_esbc_text(time_system, &[label])).unwrap()
    }

    /// The text of [`relabelled_esbc`], with the observations of the first epoch
    /// repeated at each label.
    fn relabelled_esbc_text(time_system: Option<&str>, labels: &[ObsEpochTime]) -> String {
        let source =
            include_str!("../tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx");
        let first_epoch = source.find("\n>").unwrap() + 1;
        let first_epoch_end = source.match_indices("\n>").nth(1).unwrap().0 + 1;
        let first_label = labels[0];
        let time_of_first_obs = time_system.map_or_else(String::new, |system| {
            format!(
                "{:6}{:6}{:6}{:6}{:6}{:13.7}     {system:<3}         TIME OF FIRST OBS\n",
                first_label.year,
                first_label.month,
                first_label.day,
                first_label.hour,
                first_label.minute,
                first_label.second
            )
        });
        let header = source[..first_epoch]
            .lines()
            .filter(|line| !line.ends_with("TIME OF FIRST OBS") && !line.ends_with("OF LAST OBS"))
            .map(|line| {
                if line.ends_with("END OF HEADER") {
                    format!("{time_of_first_obs}{line}\n")
                } else {
                    format!("{line}\n")
                }
            })
            .collect::<String>();
        let block = &source[first_epoch..first_epoch_end];
        let (epoch_line, observations) = block.split_once('\n').unwrap();
        let mut text = header;
        for label in labels {
            text.push_str(&format!(
                "> {:04} {:02} {:02} {:02} {:02} {:010.7}{}\n{observations}",
                label.year,
                label.month,
                label.day,
                label.hour,
                label.minute,
                label.second,
                &epoch_line[29..]
            ));
        }
        text
    }

    const MODEL_TIME: &str = include_str!("../tests/fixtures/rinex_model_time.tsv");

    /// The fixture row of `kind` named `name`, split into fields.
    fn model_time_row(kind: &str, name: &str) -> Vec<&'static str> {
        MODEL_TIME
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| line.split_whitespace().collect::<Vec<_>>())
            .find(|fields| fields[0] == kind && (name.is_empty() || fields[1] == name))
            .unwrap_or_else(|| panic!("no {kind} {name} row"))
    }

    fn hex_bits(field: &str) -> u64 {
        u64::from_str_radix(field, 16).expect("hexadecimal bits")
    }

    fn number(field: &str) -> f64 {
        field.parse().expect("decimal input")
    }

    fn model_time_label(fields: &[&str]) -> ObsEpochTime {
        ObsEpochTime {
            year: fields[2].parse().unwrap(),
            month: fields[3].parse().unwrap(),
            day: fields[4].parse().unwrap(),
            hour: fields[5].parse().unwrap(),
            minute: fields[6].parse().unwrap(),
            second: number(fields[7]),
        }
    }

    /// Paired RINEX labels of one instant, in UTC and in GPS time: 00:00:10.25 UTC
    /// on 2020-07-01, a UTC label 9.75 s before GPS midnight, and the inserted
    /// second 2016-12-31 23:59:60.5 UTC.
    ///
    /// Each label is kept as written and counted in its own time system for the
    /// source query, through both the ordinary and the exact inputs. The clock and
    /// seasonal arguments are those of the GPS instant. From them the solve's GPS
    /// epoch, its seconds of week and the NeQuick-G UTC month and hour are those
    /// of RTKLIB `time2gpst` and `gpst2utc`, and the Klobuchar delay and variance
    /// those of RTKLIB `ionocorr`. The Galileo Issue 1.2 NeQuick-G model gives
    /// the slant TEC and E1 group delay on that month and hour for a fixed ray.
    /// `fixtures-generators/rinex_model_time/generate.sh` writes the reference
    /// values.
    #[test]
    fn rinex_model_time_matches_rtklib_and_nequick_g() {
        let klobuchar = model_time_row("klobuchar", "");
        let klobuchar = |index: usize| number(klobuchar[index]);
        let params = crate::ionex::KlobucharParams {
            alpha: [klobuchar(1), klobuchar(2), klobuchar(3), klobuchar(4)],
            beta: [klobuchar(5), klobuchar(6), klobuchar(7), klobuchar(8)],
        };
        let receiver = crate::frame::Wgs84Geodetic {
            lat_rad: klobuchar(9),
            lon_rad: klobuchar(10),
            height_m: klobuchar(11),
        };
        let (az_rad, el_rad) = (klobuchar(12), klobuchar(13));
        let nequick = model_time_row("nequick", "");
        let nequick = |index: usize| number(nequick[index]);
        let coeffs = GalileoNequickCoeffs {
            ai0: nequick(1),
            ai1: nequick(2),
            ai2: nequick(3),
        };

        for (utc_name, gps_name, gps_second_of_day) in [
            ("july_utc", "july_gps", 28.25),
            ("midnight_utc", "midnight_gps", 8.25),
            ("leap_utc", "leap_gps", 17.5),
        ] {
            let utc = model_time_row("utc", utc_name);
            let gps = model_time_row("gps", gps_name);
            let tec = model_time_row("tec", gps_name);
            let delay = model_time_row("delay", gps_name);
            let utc_label = model_time_label(&utc);
            let gps_label = model_time_label(&gps);
            let gps_epoch = (gps[8].parse::<i64>().unwrap(), hex_bits(gps[9]));
            let tow = hex_bits(gps[11]);

            // RTKLIB `utc2gpst` carries the UTC label to the GPS label's epoch. An
            // inserted second is held in the first second of the next day and moved
            // by the next day's offset, one second late; it takes the offset in force
            // before midnight here.
            let inserted = utc_label.second >= 60.0;
            let rtklib_utc2gpst = (utc[8].parse::<i64>().unwrap(), hex_bits(utc[9]));
            assert_eq!(
                rtklib_utc2gpst,
                (gps_epoch.0 + i64::from(inserted), gps_epoch.1),
                "{utc_name}"
            );
            let held = RtklibEpoch::from_valid_civil(
                utc_label.year,
                utc_label.month.into(),
                utc_label.day.into(),
                utc_label.hour.into(),
                utc_label.minute.into(),
                utc_label.second,
            )
            .unwrap()
            .utc_label_to_gps(inserted);
            assert_eq!(
                (held.parts().0, held.parts().1.to_bits()),
                gps_epoch,
                "{utc_name}"
            );
            assert_eq!(
                (f64::from_bits(tow) % 86_400.0).to_bits(),
                f64::to_bits(gps_second_of_day),
                "{gps_name}"
            );

            for (system, label) in [("UTC", utc_label), ("GPS", gps_label)] {
                let case = format!("{gps_name} as {system}");
                let obs = relabelled_esbc(Some(system), label);
                let options = RinexSppOptions::default_for(&obs).unwrap();
                let rows = spp_inputs_from_rinex_obs(&obs, &NoCorrections, &options).unwrap();
                let [row] = rows.as_slice() else {
                    panic!("{case}: expected one observation epoch");
                };
                let exact = row.exact_solve_inputs().unwrap();

                // The label as written, and the source query in its own time system.
                assert_eq!(row.epoch, label, "{case}");
                assert_eq!(row.epoch.second.to_bits(), label.second.to_bits(), "{case}");
                let (year, month, day) = (label.year, label.month.into(), label.day.into());
                let (hour, minute) = (label.hour.into(), label.minute.into());
                let receive_s = time::j2000_seconds(year, month, day, hour, minute, label.second);
                let receive_epoch =
                    time::ExactEpoch::from_civil(year, month, day, hour, minute, label.second)
                        .unwrap();
                assert_eq!(
                    row.inputs.t_rx_j2000_s.to_bits(),
                    receive_s.to_bits(),
                    "{case}"
                );
                assert_eq!(exact.receive_epoch, receive_epoch, "{case}");
                assert_eq!(
                    exact.inputs.t_rx_j2000_s.to_bits(),
                    receive_epoch.j2000_seconds().to_bits(),
                    "{case}"
                );

                // The clock and seasonal arguments of the GPS instant, in their domains.
                let seasonal = time::day_of_year(
                    gps_label.year,
                    gps_label.month.into(),
                    gps_label.day.into(),
                    gps_label.hour.into(),
                    gps_label.minute.into(),
                    gps_label.second,
                );
                for inputs in [&row.inputs, &exact.inputs] {
                    crate::spp::validate_solve_inputs(inputs).unwrap();
                    assert_eq!(
                        inputs.t_rx_second_of_day_s.to_bits(),
                        f64::to_bits(gps_second_of_day),
                        "{case}"
                    );
                    assert_eq!(inputs.day_of_year.to_bits(), seasonal.to_bits(), "{case}");
                }

                for (path, query, t_rx_j2000_s) in [
                    ("ordinary", None, row.inputs.t_rx_j2000_s),
                    (
                        "exact",
                        Some(exact.receive_epoch.query()),
                        exact.inputs.t_rx_j2000_s,
                    ),
                ] {
                    let case = format!("{case}, {path}");
                    let second_of_day = row.inputs.t_rx_second_of_day_s;
                    let solve_gps = crate::spp::receive_epoch_gps_epoch(
                        query.as_ref(),
                        t_rx_j2000_s,
                        second_of_day,
                    )
                    .unwrap();
                    assert_eq!(
                        (solve_gps.parts().0, solve_gps.parts().1.to_bits()),
                        gps_epoch,
                        "{case}"
                    );
                    let solve_tow = crate::spp::receive_epoch_gps_time_of_week_s(
                        query.as_ref(),
                        t_rx_j2000_s,
                        second_of_day,
                    );
                    assert_eq!(solve_tow.to_bits(), tow, "{case}: time2gpst");
                    let (month, utc_hours) =
                        crate::spp::nequick_g_month_and_utc_hours(solve_gps).unwrap();
                    assert_eq!(month, gps[14].parse::<u8>().unwrap(), "{case}: gpst2utc");
                    assert_eq!(utc_hours.to_bits(), hex_bits(gps[15]), "{case}: gpst2utc");

                    let ion = crate::ionex::klobuchar_unchecked(
                        &params,
                        receiver,
                        az_rad,
                        el_rad,
                        solve_tow,
                        crate::constants::F_L1_HZ,
                    );
                    let std = ion * crate::spp::BROADCAST_IONOSPHERE_ERROR_FACTOR;
                    assert_eq!(ion.to_bits(), hex_bits(gps[16]), "{case}: ionocorr");
                    assert_eq!((std * std).to_bits(), hex_bits(gps[17]), "{case}: ionocorr");

                    let ray = crate::ionex::NequickGRayEval {
                        month,
                        utc_hours,
                        station_lon_deg: nequick(4),
                        station_lat_deg: nequick(5),
                        station_height_m: nequick(6),
                        satellite_lon_deg: nequick(7),
                        satellite_lat_deg: nequick(8),
                        satellite_height_m: nequick(9),
                    };
                    assert_eq!(tec[5].parse::<u8>().unwrap(), month, "{case}");
                    assert_eq!(number(tec[6]).to_bits(), utc_hours.to_bits(), "{case}");
                    let stec = crate::ionex::nequick_g_stec_tecu(&coeffs, &ray).unwrap();
                    let expected_stec = number(tec[13]);
                    assert_eq!(
                        stec.to_bits(),
                        expected_stec.to_bits(),
                        "{case}: NeQuick-G STEC {stec:e} vs {expected_stec:e}"
                    );
                    let delay_m =
                        crate::ionex::nequick_g_delay_m(&coeffs, &ray, crate::constants::F_L1_HZ)
                            .unwrap();
                    let expected_delay = number(delay[3]);
                    assert_eq!(
                        delay_m.to_bits(),
                        expected_delay.to_bits(),
                        "{case}: NeQuick-G delay {delay_m:e} vs {expected_delay:e}"
                    );
                }
            }
        }
    }

    /// A GLO SP3 query uses UTC + 3 h across the GPS month boundary and an
    /// inserted UTC leap second. Klobuchar and NeQuick-G still use the RTKLIB
    /// GPS seconds of week and UTC month and hour in both solve paths.
    #[test]
    fn rinex_model_time_with_glonass_sp3_receive_queries() {
        let text = include_str!("../tests/fixtures/sp3/made_up_day_20201770000_01D_05M.sp3")
            .replacen("%c M  cc GPS", "%c M  cc GLO", 1);
        let sp3 = Sp3::parse(text.as_bytes()).unwrap();
        for (utc_name, gps_name) in [("midnight_utc", "midnight_gps"), ("leap_utc", "leap_gps")] {
            let utc = model_time_row("utc", utc_name);
            let gps = model_time_row("gps", gps_name);
            let label = model_time_label(&utc);
            let obs = relabelled_esbc(Some("UTC"), label);
            let options = RinexSppOptions::default_for(&obs).unwrap();
            let rows = spp_inputs_from_rinex_obs(&obs, &sp3, &options).unwrap();
            let [row] = rows.as_slice() else {
                panic!("{utc_name}: expected one observation epoch");
            };
            assert_eq!(row.epoch, label, "{utc_name}");
            // The GLO label is three hours beyond the UTC label from gpst2utc.
            let glo_whole = gps[12].parse::<i64>().unwrap() + 3 * 3_600;
            let glo_fraction = f64::from_bits(hex_bits(gps[13]));
            let glo_s = glo_whole as f64 + glo_fraction;
            let exact = row.exact_solve_inputs().unwrap();
            for (query, inputs) in [
                (None, &row.inputs),
                (Some(exact.receive_epoch.query()), &exact.inputs),
            ] {
                assert_eq!(inputs.t_rx_j2000_s.to_bits(), glo_s.to_bits(), "{utc_name}");
                let solve_gps = crate::spp::receive_epoch_gps_epoch(
                    query.as_ref(),
                    inputs.t_rx_j2000_s,
                    inputs.t_rx_second_of_day_s,
                )
                .unwrap();
                assert_eq!(solve_gps.gps_time_of_week().to_bits(), hex_bits(gps[11]));
                let (month, utc_hours) =
                    crate::spp::nequick_g_month_and_utc_hours(solve_gps).unwrap();
                assert_eq!(month, gps[14].parse::<u8>().unwrap(), "{utc_name}");
                assert_eq!(utc_hours.to_bits(), hex_bits(gps[15]), "{utc_name}");
            }
        }
    }

    /// GPS, Galileo and QZSS labels, and a header without a time system, give the
    /// arguments of the label. UTC and `GLO` labels are moved by GPS - UTC, BeiDou
    /// labels by 14 s and TAI labels by -19 s, onto the same GPS instant. A header
    /// built with GLONASS time or TT uses its offset, and a TDB label is carried
    /// through TT to GPS time.
    #[test]
    fn rinex_model_time_follows_the_header_time_system() {
        let at = |minute: u8, second: f64| ObsEpochTime {
            year: 2020,
            month: 7,
            day: 1,
            hour: 0,
            minute,
            second,
        };
        let assemble = |obs: &ObservationFile| {
            let options = RinexSppOptions::default_for(obs).unwrap();
            spp_inputs_from_rinex_obs(obs, &NoCorrections, &options)
        };
        let gps_label = at(0, 28.25);
        let gps_row = assemble(&relabelled_esbc(Some("GPS"), gps_label)).unwrap();
        let gps_arguments = (
            gps_row[0].inputs.t_rx_second_of_day_s,
            gps_row[0].inputs.day_of_year,
        );
        // GPS labels keep the bits of the label's own arguments.
        let (second_of_day, day_of_year) = spp_day_arguments(gps_label);
        assert_eq!(gps_arguments.0.to_bits(), second_of_day.to_bits());
        assert_eq!(gps_arguments.1.to_bits(), day_of_year.to_bits());
        assert_eq!(second_of_day.to_bits(), 28.25_f64.to_bits());

        let mut cases = vec![
            ("QZS".to_string(), relabelled_esbc(Some("QZS"), gps_label)),
            ("GAL".to_string(), relabelled_esbc(Some("GAL"), gps_label)),
            ("blank".to_string(), relabelled_esbc(Some(""), gps_label)),
            ("absent".to_string(), relabelled_esbc(None, gps_label)),
            (
                "UTC".to_string(),
                relabelled_esbc(Some("UTC"), at(0, 10.25)),
            ),
            (
                "GLO".to_string(),
                relabelled_esbc(Some("GLO"), at(0, 10.25)),
            ),
            (
                "BDT".to_string(),
                relabelled_esbc(Some("BDT"), at(0, 14.25)),
            ),
            (
                "TAI".to_string(),
                relabelled_esbc(Some("TAI"), at(0, 47.25)),
            ),
        ];
        let mut glonass = relabelled_esbc(
            Some("UTC"),
            ObsEpochTime {
                hour: 3,
                ..at(0, 10.25)
            },
        );
        if let Some((_, scale)) = glonass.header.time_of_first_obs.as_mut() {
            *scale = TimeScale::Glonasst;
        }
        cases.push(("GLONASS time".to_string(), glonass));
        for (case, obs) in &cases {
            let rows = assemble(obs).unwrap();
            assert_eq!(
                (
                    rows[0].inputs.t_rx_second_of_day_s.to_bits(),
                    rows[0].inputs.day_of_year.to_bits()
                ),
                (gps_arguments.0.to_bits(), gps_arguments.1.to_bits()),
                "{case}"
            );
            let label = rows[0].epoch;
            assert_eq!(
                rows[0].inputs.t_rx_j2000_s.to_bits(),
                time::j2000_seconds(
                    label.year,
                    label.month.into(),
                    label.day.into(),
                    label.hour.into(),
                    label.minute.into(),
                    label.second
                )
                .to_bits(),
                "{case}"
            );
        }

        // TT is GPS time + 51.184 s; 00:01:19.25 TT moves by RTKLIB `timeadd`.
        let mut tt = relabelled_esbc(Some("GPS"), at(1, 19.25));
        if let Some((_, scale)) = tt.header.time_of_first_obs.as_mut() {
            *scale = TimeScale::Tt;
        }
        let rows = assemble(&tt).unwrap();
        assert_eq!(
            rows[0].inputs.t_rx_second_of_day_s.to_bits(),
            (79.25 - 51.184_f64).to_bits()
        );
        let mut tdb = relabelled_esbc(Some("GPS"), gps_label);
        if let Some((_, scale)) = tdb.header.time_of_first_obs.as_mut() {
            *scale = TimeScale::Tdb;
        }
        let rows = assemble(&tdb).unwrap();
        assert_eq!(rows[0].epoch, gps_label);
        // Subtracting 51.184 s and the TDB - TT offset (less than 2 ms)
        // puts the GPS label in the second at 23:59:37 on June 30.
        assert_eq!(
            rows[0].inputs.t_rx_second_of_day_s.floor().to_bits(),
            86_377.0_f64.to_bits()
        );
        assert_eq!(
            rows[0].inputs.day_of_year.floor().to_bits(),
            182.0_f64.to_bits()
        );
    }

    /// The time system of every epoch is that of the header in effect at it: an
    /// event that changes the approximate position leaves the UTC labels after it
    /// moved by GPS - UTC.
    #[test]
    fn rinex_model_time_reads_the_header_after_an_event() {
        let first = ObsEpochTime {
            year: 2020,
            month: 7,
            day: 1,
            hour: 0,
            minute: 0,
            second: 10.25,
        };
        let second = ObsEpochTime {
            second: 40.25,
            ..first
        };
        let text = relabelled_esbc_text(Some("UTC"), &[first, second]);
        let split = text.rfind("\n>").unwrap() + 1;
        let event = "> 2020 07 01 00 00 20.2500000  3  1\n  3582205.2910   532589.7313  5232754.8054                  APPROX POSITION XYZ\n";
        let text = format!("{}{event}{}", &text[..split], &text[split..]);
        let obs = ObservationFile::parse(&text).unwrap();
        let options = RinexSppOptions::default_for(&obs).unwrap();
        let rows = spp_inputs_from_rinex_obs(&obs, &NoCorrections, &options).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].epoch_index, 2);
        assert_eq!(
            rows[0].inputs.initial_guess[0].to_bits(),
            3_582_105.291_f64.to_bits()
        );
        assert_eq!(
            rows[1].inputs.initial_guess[0].to_bits(),
            3_582_205.291_f64.to_bits()
        );
        assert_eq!(
            rows[0].inputs.t_rx_second_of_day_s.to_bits(),
            28.25_f64.to_bits()
        );
        assert_eq!(
            rows[1].inputs.t_rx_second_of_day_s.to_bits(),
            58.25_f64.to_bits()
        );
    }

    /// An assembly source whose navigation product carries Galileo `GAL`
    /// coefficients.
    struct GalCorrections;

    const GAL: GalileoNequickCoeffs = GalileoNequickCoeffs {
        ai0: 28.25,
        ai1: 7.8125e-3,
        ai2: 1.0071e-2,
    };

    impl RinexSppAssemblySource for GalCorrections {
        fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
            RinexSppBroadcastCorrections {
                galileo_nequick: Some(GAL),
                ..RinexSppBroadcastCorrections::default()
            }
        }
    }

    /// An MSM4 message of `system` with one satellite numbered `number`: signal 2
    /// (`1C` for GPS and Galileo), a valid rough range and zero fine correction.
    fn msm4_cell(system: GnssSystem, message_number: u16, number: u8) -> MsmMessage {
        let mut message = single_signal_msm(MsmKind::Msm4, number, 0);
        message.system = system;
        message.message_number = message_number;
        message
    }

    fn msm_rows(
        messages: &[MsmMessage],
        source: &dyn RinexSppAssemblySource,
        satellites: Option<&[&str]>,
    ) -> Result<Vec<RtcmSppEpochInputs>, RinexSppError> {
        let mut options = RinexSppOptions::new(SignalPolicy::default_for(3.03).expect("policy"))
            .with_galileo_ionosphere(GalileoIonosphereModel::NequickG);
        options
            .signal_policy
            .codes
            .insert(GnssSystem::Sbas, vec!["C1C".to_string()]);
        if let Some(satellites) = satellites {
            options = options.with_satellites(
                satellites
                    .iter()
                    .map(|token| token.parse::<GnssSatelliteId>().expect("satellite")),
            );
        }
        spp_inputs_from_rtcm_msm(messages, source, &options, |_, _| {
            Some((
                646_833_628.25,
                ObsEpochTime {
                    year: 2020,
                    month: 7,
                    day: 1,
                    hour: 0,
                    minute: 0,
                    second: 28.25,
                },
            ))
        })
    }

    fn msm_selection(rows: &[RtcmSppEpochInputs]) -> Vec<(usize, String, u64)> {
        rows.iter()
            .flat_map(|row| {
                row.inputs.observations.iter().map(|observation| {
                    (
                        row.epoch_index,
                        observation.satellite_id.to_string(),
                        observation.pseudorange_m.to_bits(),
                    )
                })
            })
            .collect()
    }

    /// Epochs from RTCM carry the SBAS grid of the source, before the coefficients of its
    /// navigation product. A model stated for Galileo goes before the grid.
    #[test]
    fn msm_rows_carry_the_grid_of_the_source() {
        struct WithGrid;
        let grid = || SbasIonoGrid::new(Vec::new(), 2);
        impl RinexSppAssemblySource for WithGrid {
            fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
                GalCorrections.rinex_spp_broadcast_corrections()
            }

            fn rinex_spp_sbas_iono_grid_at(&self, t_j2000_s: f64) -> Option<SbasIonoGrid> {
                (t_j2000_s == 646_833_628.25).then(|| SbasIonoGrid::new(Vec::new(), 2))
            }
        }
        let messages = [msm4_cell(GnssSystem::Gps, 1074, 1)];
        let epoch = ObsEpochTime {
            year: 2020,
            month: 7,
            day: 1,
            hour: 0,
            minute: 0,
            second: 28.25,
        };
        let options = RinexSppOptions::new(SignalPolicy::rtcm_default());
        let assembled = |options: &RinexSppOptions| {
            spp_inputs_from_rtcm_msm(&messages, &WithGrid, options, |_, _| {
                Some((646_833_628.25, epoch))
            })
            .unwrap()
            .remove(0)
            .inputs
        };
        let inputs = assembled(&options);
        assert_eq!(inputs.sbas_iono, Some(grid()));
        assert_eq!(inputs.galileo_nequick, Some(GAL));
        let stated = options
            .clone()
            .with_galileo_ionosphere(GalileoIonosphereModel::NequickG);
        assert_eq!(assembled(&stated).sbas_iono, None);
        let off = options.with_corrections(Corrections::NONE);
        assert_eq!(assembled(&off).sbas_iono, None);
    }

    /// The allow-list applies to the satellite an MSM cell names before an empty
    /// epoch is skipped and before the NeQuick-G coefficient check: with NeQuick-G
    /// selected and no `GAL` coefficients, an empty list or a list without the
    /// Galileo satellite assembles no Galileo observation and reports no missing
    /// coefficients. A listed Galileo satellite still needs them, and the error
    /// keeps the epoch's index in stream order. Retained ranges keep their bits.
    #[test]
    fn msm_allow_list_selects_before_the_coefficient_check() {
        let gps = msm4_cell(GnssSystem::Gps, 1074, 1);
        let galileo = msm4_cell(GnssSystem::Galileo, 1094, 1);
        let sbas = msm4_cell(GnssSystem::Sbas, 1104, 1);
        let messages = [gps, galileo.clone(), sbas.clone()];

        // Unrestricted assembly: all three, the Galileo epoch needing GAL.
        let all = msm_rows(&messages, &GalCorrections, None).unwrap();
        let all = msm_selection(&all);
        assert_eq!(
            all.iter()
                .map(|(index, sat, _)| (*index, sat.as_str()))
                .collect::<Vec<_>>(),
            [(0, "G01"), (1, "E01"), (2, "S20")]
        );
        assert_eq!(
            msm_rows(&messages, &NoCorrections, None).unwrap_err(),
            RinexSppError::MissingGalileoNequickCoefficients { epoch_index: 1 }
        );
        let bits = |satellite: &str| {
            all.iter()
                .find(|(_, sat, _)| sat == satellite)
                .map(|(index, sat, bits)| (*index, sat.clone(), *bits))
                .unwrap()
        };

        // No Galileo satellite listed: no Galileo observation and no missing GAL.
        assert!(
            msm_rows(std::slice::from_ref(&galileo), &NoCorrections, Some(&[]))
                .unwrap()
                .is_empty()
        );
        assert!(msm_rows(
            std::slice::from_ref(&galileo),
            &NoCorrections,
            Some(&["G01"])
        )
        .unwrap()
        .is_empty());
        assert_eq!(
            msm_selection(&msm_rows(&messages, &NoCorrections, Some(&["G01"])).unwrap()),
            [bits("G01")]
        );

        // A listed Galileo satellite, with and without GAL; the excluded GPS
        // epoch before it keeps its place in the error and the row index.
        let row = msm_rows(&messages, &GalCorrections, Some(&["E01"])).unwrap();
        assert_eq!(row.len(), 1);
        assert_eq!(row[0].inputs.galileo_nequick, Some(GAL));
        assert_eq!(msm_selection(&row), [bits("E01")]);
        assert_eq!(
            msm_rows(&messages, &NoCorrections, Some(&["E01"])).unwrap_err(),
            RinexSppError::MissingGalileoNequickCoefficients { epoch_index: 1 }
        );

        // SBAS number 1 is slot S20, which the list names as such.
        assert_eq!(
            msm_selection(&msm_rows(&messages, &NoCorrections, Some(&["S20"])).unwrap()),
            [bits("S20")]
        );
        assert!(
            msm_rows(std::slice::from_ref(&sbas), &NoCorrections, Some(&["S01"]))
                .unwrap()
                .is_empty()
        );
    }

    /// An MSM7 fine pseudorange of `-2^19` (DF405) is the invalid value, as
    /// RTKLIB `decode_msm7` tests it, and yields no pseudorange. It was read as
    /// a range about 293 km short of the rough range.
    #[test]
    fn msm7_invalid_fine_pseudorange_yields_no_observation() {
        let invalid =
            single_signal_msm(MsmKind::Msm7, 1, crate::rtcm::MSM7_FINE_PSEUDORANGE_INVALID);
        assert!(solve_inputs(&[invalid]).is_empty());
        let valid = single_signal_msm(MsmKind::Msm7, 1, 0);
        assert_eq!(solve_inputs(&[valid])[0].inputs.observations.len(), 1);
    }

    /// A rough range of 0 whole milliseconds gives no pseudorange, as RTKLIB
    /// `save_msm_obs` stores none while the satellite range is zero.
    #[test]
    fn msm_zero_rough_range_yields_no_observation() {
        let mut zero = single_signal_msm(MsmKind::Msm7, 1, 0);
        zero.satellites[0].rough_range_ms = Some(0);
        assert!(solve_inputs(&[zero]).is_empty());
    }

    /// MSM5 fine pseudoranges have the MSM4 scale and invalid value (DF400),
    /// MSM6 ones the MSM7 scale and invalid value (DF405), as RTKLIB
    /// `decode_msm5` and `decode_msm6` read them.
    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn msm5_and_msm6_pseudoranges_have_the_msm4_and_msm7_scales() {
        let rough_ms = 100.0 + 512.0 / 1024.0;
        for (kind, fine_ms, invalid) in [
            (
                MsmKind::Msm5,
                2_f64.powi(-11),
                crate::rtcm::MSM4_FINE_PSEUDORANGE_INVALID,
            ),
            (
                MsmKind::Msm6,
                2_f64.powi(-16),
                crate::rtcm::MSM7_FINE_PSEUDORANGE_INVALID,
            ),
        ] {
            let inputs = solve_inputs(&[single_signal_msm(kind, 1, 1 << 13)]);
            let observation = &inputs[0].inputs.observations[0];
            let expected = (rough_ms + fine_ms) * 1.0e-3 * C_M_S;
            assert!(
                (observation.pseudorange_m - expected).abs() < 1.0e-6,
                "{kind:?}: {} vs {expected}",
                observation.pseudorange_m
            );
            assert!(
                solve_inputs(&[single_signal_msm(kind, 1, invalid)]).is_empty(),
                "{kind:?}"
            );
        }
    }

    /// MSM1, MSM2 and MSM3 carry no whole-millisecond rough range, so they give
    /// no pseudorange (RTKLIB `decode_msm0` gives none). An MSM3 cell of the
    /// signal an MSM4 message also carries at that epoch does not take the
    /// MSM4 cell's place.
    #[test]
    fn msm1_to_msm3_give_no_pseudorange_and_do_not_displace_msm4() {
        for kind in [MsmKind::Msm1, MsmKind::Msm2, MsmKind::Msm3] {
            assert!(
                solve_inputs(&[single_signal_msm(kind, 1, 0)]).is_empty(),
                "{kind:?}"
            );
        }
        let msm3 = single_signal_msm(MsmKind::Msm3, 1, 0);
        let msm4 = single_signal_msm(MsmKind::Msm4, 1, 1 << 13);
        let inputs = solve_inputs(&[msm3, msm4]);
        let observations = &inputs[0].inputs.observations;
        assert_eq!(observations.len(), 1);
        #[allow(clippy::disallowed_methods)] // literal exponent
        let expected = (100.0 + 512.0 / 1024.0 + 2_f64.powi(-11)) * 1.0e-3 * C_M_S;
        assert!((observations[0].pseudorange_m - expected).abs() < 1.0e-6);
    }

    /// Each signal is scaled by the MSM type of the message that carries it.
    /// An epoch whose first message was MSM4 read an MSM7 fine pseudorange at
    /// the MSM4 scale, 2^5 times too large.
    #[test]
    fn mixed_msm4_and_msm7_epoch_scales_each_signal_by_its_own_message() {
        // The same raw value, 2^13, is 2^-11 ms at the MSM4 scale (DF400,
        // 2^-24 ms) and 2^-16 ms at the MSM7 scale (DF405, 2^-29 ms).
        let msm4 = single_signal_msm(MsmKind::Msm4, 1, 1 << 13);
        let msm7 = single_signal_msm(MsmKind::Msm7, 2, 1 << 13);
        let inputs = solve_inputs(&[msm4, msm7]);
        assert_eq!(inputs.len(), 1);
        let observations = &inputs[0].inputs.observations;
        assert_eq!(observations.len(), 2);
        let rough_ms = 100.0 + 512.0 / 1024.0;
        #[allow(clippy::disallowed_methods)] // literal exponents
        for (observation, fine_ms) in observations.iter().zip([2_f64.powi(-11), 2_f64.powi(-16)]) {
            let expected = (rough_ms + fine_ms) * 1.0e-3 * C_M_S;
            assert!(
                (observation.pseudorange_m - expected).abs() < 1.0e-6,
                "{} {} vs {expected}",
                observation.satellite_id,
                observation.pseudorange_m
            );
        }
    }

    /// SBAS MSM number `n` is broadcast PRN `119 + n` (RTKLIB `decode_msm7`),
    /// so it names slot `n + 19`, not slot `n`. Numbers past the broadcast
    /// window name no SBAS satellite.
    #[test]
    fn msm_sbas_numbers_map_through_the_broadcast_prn_window() {
        assert_eq!(
            msm_satellite_id(GnssSystem::Sbas, 1).map(|sat| sat.to_string()),
            Some("S20".to_string())
        );
        assert_eq!(
            msm_satellite_id(GnssSystem::Sbas, 39).map(|sat| sat.to_string()),
            Some("S58".to_string())
        );
        for number in [0u8, 40, 64, 255] {
            assert_eq!(msm_satellite_id(GnssSystem::Sbas, number), None, "{number}");
        }
    }

    /// QZSS MSM number `n` is PRN `192 + n`, which is already the `Jnn` slot;
    /// the other systems use the number directly, across the whole 64-wide mask.
    #[test]
    fn msm_numbers_of_other_systems_are_the_satellite_number() {
        for system in [
            GnssSystem::Gps,
            GnssSystem::Glonass,
            GnssSystem::Galileo,
            GnssSystem::Qzss,
            GnssSystem::BeiDou,
            GnssSystem::Navic,
        ] {
            for number in 1..=64u8 {
                let sat = msm_satellite_id(system, number)
                    .unwrap_or_else(|| panic!("{system:?} MSM number {number}"));
                assert_eq!(sat.system, system);
                assert_eq!(sat.prn, number);
            }
            assert_eq!(msm_satellite_id(system, 0), None, "{system:?} 0");
        }
    }

    #[test]
    fn rtcm_msm_falls_back_to_next_preferred_signal_when_first_fine_code_is_invalid() {
        let mut message = single_signal_msm(MsmKind::Msm4, 1, 500);
        message.signal_mask = (1_u32 << 30) | (1_u32 << 28); // GPS sig 2 (C1C) and sig 4 (C1W)
        message.signals = vec![
            rtcm::MsmSignal {
                satellite_id: 1,
                signal_id: 2, // C1C: invalid fine pseudorange (phase-only cell)
                fine_pseudorange: Some(rtcm::MSM4_FINE_PSEUDORANGE_INVALID),
                fine_phase_range: Some(100),
                lock_time_indicator: Some(5),
                half_cycle_ambiguity: Some(false),
                cnr: Some(40),
                fine_phase_range_rate: None,
            },
            rtcm::MsmSignal {
                satellite_id: 1,
                signal_id: 4, // C1W: valid fine pseudorange
                fine_pseudorange: Some(512),
                fine_phase_range: Some(100),
                lock_time_indicator: Some(5),
                half_cycle_ambiguity: Some(false),
                cnr: Some(40),
                fine_phase_range_rate: None,
            },
        ];
        let inputs = solve_inputs(&[message]);
        assert_eq!(inputs.len(), 1);
        assert_eq!(inputs[0].inputs.observations.len(), 1);
        assert_eq!(
            inputs[0].inputs.observations[0].satellite_id.to_string(),
            "G01"
        );
        // RTKLIB decode_msm4: rough_ms = 100 + 512 / 1024, fine_ms = 512 * 2^-24.
        // Expected value matches the same C1W cell alone bit for bit and the
        // RTCM DF397/DF398/DF400 formula to sub-nanometre rounding.
        let mut c1w_only = single_signal_msm(MsmKind::Msm4, 1, 512);
        c1w_only.signal_mask = 1_u32 << 28;
        c1w_only.signals[0].signal_id = 4;
        let expected_inputs = solve_inputs(&[c1w_only]);
        assert_eq!(
            inputs[0].inputs.observations[0].pseudorange_m.to_bits(),
            expected_inputs[0].inputs.observations[0]
                .pseudorange_m
                .to_bits()
        );
        let expected_m = (100.5 + 512.0 / 16_777_216.0) * 1.0e-3 * C_M_S;
        assert!(
            (inputs[0].inputs.observations[0].pseudorange_m - expected_m).abs() < 1.0e-6,
            "{} vs {expected_m}",
            inputs[0].inputs.observations[0].pseudorange_m
        );
    }

    #[test]
    fn receive_times_keeps_valid_bdt_epoch_within_half_ulp_of_utc_minute_boundary() {
        // BDT 2020-06-25 00:01:04.0 - 2^-50 s is 400 as before 2020-06-25
        // 00:01:00 UTC in shortest-decimal representation (since TAI - UTC = 37 s,
        // TAI - BDT = 33 s, BDT - UTC = 4 s). ExactEpoch::seconds_modulo(60)
        // rounds 59.9999999999999996 to 60.0; civil_label must roll it to
        // 00:01:00.0 instead of emitting 00:00:60.0 and failing UTC validation.
        let label = ObsEpochTime {
            year: 2020,
            month: 6,
            day: 25,
            hour: 0,
            minute: 1,
            second: 4.0_f64.next_down(),
        };
        let resolved = receive_times(label, time::TimeScale::Bdt, time::TimeScale::Utc)
            .expect("valid BDT epoch near UTC minute boundary");
        assert_eq!(
            resolved.product,
            ObsEpochTime {
                year: 2020,
                month: 6,
                day: 25,
                hour: 0,
                minute: 1,
                second: 0.0,
            }
        );
        let expected_utc = time::ExactEpoch::from_civil(2020, 6, 25, 0, 1, 4.0_f64.next_down())
            .unwrap()
            .checked_sub_seconds(4.0)
            .unwrap();
        assert_eq!(resolved.product_exact, Some(expected_utc));
    }
}
