//! Single-point positioning (SPP).
//!
//! Recovers a receiver ECEF position and clock bias from a set of pseudoranges,
//! a satellite ephemeris source (a precise SP3 product or a broadcast navigation
//! message, via the [`EphemerisSource`] trait), and broadcast ionosphere and
//! troposphere correction models: Saastamoinen with Niell mapping by default, or
//! RTKLIB `tropmodel` ([`TroposphereModel`]). GPS L1 C/A, Galileo E1,
//! BeiDou B1I, and GLONASS G1 are supported. BeiDou carriers can also be selected
//! through [`crate::rinex_nav::BroadcastStore::set_beidou_spp_signals`]. GPS, BeiDou, and GLONASS use
//! broadcast Klobuchar coefficients with carrier-frequency scaling, while
//! Galileo can use its broadcast NeQuick-G `ai0`/`ai1`/`ai2` coefficients when
//! supplied. GLONASS is FDMA, so its per-satellite carrier is resolved from the
//! broadcast/observation channel number ([`SolveInputs::glonass_channels`]) and
//! the Klobuchar L1 delay is scaled to it by `(f_L1 / f_k)^2`, matching
//! RTKLIB-demo5, which applies no per-satellite inter-frequency bias and carries
//! the single GLO-GPS offset on the per-system receiver clock. A satellite whose
//! carrier cannot be resolved is rejected when ionosphere correction is requested.
//!
//! The state vector is `[x_m, y_m, z_m, clk_0, clk_1, ...]`: three ECEF position
//! components (meters) followed by one receiver clock per distinct GNSS in the
//! solve, expressed as a length (meters). A single-system solve reduces to the
//! classic `[x_m, y_m, z_m, b_m]`; a multi-system solve adds an inter-system
//! bias parameter for each additional constellation. The seconds value
//! `rx_clock_s = clk_0 / c` (the reference system) and the per-system clocks are
//! reported only at the API boundary.
//!
//! The per-satellite predicted pseudorange is built in a pinned operation order,
//! as RTKLIB `pntpos` builds it: the transmission epoch is placed from the
//! measured pseudorange as RTKLIB `satposs` places it (`t_rx - P / c`, less the
//! satellite clock read there), the satellite ephemeris is read at that epoch,
//! with the pseudorange and clock offsets subtracted from an [`ExactEpoch`];
//! broadcast Keplerian states form seconds of week from its whole and fractional
//! seconds before any absolute J2000 conversion,
//! the geometric range is RTKLIB `geodist` (the Euclidean range from the
//! unrotated position plus the first-order Sagnac term), the line-of-sight
//! azimuth/elevation follow, then the ionosphere and troposphere delays are added
//! to the predicted range left-to-right. The residual the solver sees is
//! `sqrt(w) * (P_meas - P_hat)` with the weight `w` the inverse of the pseudorange
//! variance RTKLIB `rescode` forms with the `prcopt_default` options: the ephemeris
//! variance of the satellite's state, the code bias, ionosphere and troposphere model
//! variances, and the `varerr` code error.
//!
//! The default solve follows RTKLIB `estpos`. Every iteration
//! evaluates `rescode` at the current state using the `ecef2pos` receiver frame,
//! selects satellites, whitens each pseudorange by its standard deviation and
//! applies `lsq`. It keeps the first step below [`SELECTION_STEP_TOL_M`] and
//! fails after [`MAX_SELECTION_PASSES`] updates. The final selection supplies
//! the reported variances and covariance and the pre-update residuals for
//! `valsol`. The public residuals are evaluated at the returned position and
//! clocks. A receiver at the geocentre sees every satellite at the zenith in
//! RTKLIB's `satazel`.
//!
//! Robust reweighting and recovery after an SBAS grid row shortage on a source
//! without native placement use SciPy's unbounded trust-region reflective
//! formulation, with the step of MINPACK's `lmpar` and portable netlib arithmetic
//! that multiplies and adds separately.
//! It solves each new selection and takes a weighted least-squares step when
//! selection holds. [`solve_with_solver`] selects this estimator explicitly.

use crate::astro::math::least_squares::{
    self, singular_value_diagnostics, LeastSquaresProblem, SolveOptions, Status, TrustRegionSolve,
};
use crate::astro::math::linear::{invert_symmetric_pd, rtklib_lsq_result, RtklibInverseError};
use crate::astro::math::portable;
use crate::astro::time::{ExactEpoch, RtklibEpoch};
use crate::geometry_quality::{classify, GeometryQuality, GeometryQualityThresholds};
use nalgebra::{DMatrix, DVector};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(all(test, sidereon_repo_tests))]
mod atmosphere_certificate;
#[cfg(all(test, sidereon_repo_tests))]
mod broadcast_certificate;
#[cfg(all(test, sidereon_repo_tests))]
mod centre_certificate;
mod config;
#[cfg(all(test, sidereon_repo_tests))]
mod covariance_certificate;
#[cfg(all(test, sidereon_repo_tests))]
mod endpoint_certificate;
mod estpos;
mod fallback;
#[cfg(all(test, sidereon_repo_tests))]
mod interval_certificate;
mod ionosphere;
mod nequick_memo;
mod nequick_source;
#[cfg(all(test, sidereon_repo_tests))]
mod oracle_certificate;
#[cfg(all(test, sidereon_repo_tests))]
mod regional_certificate;
pub(crate) mod rtklib;
mod source;
mod stiff_lsq;
use crate::astro::math::robust::{huber_weight, mad_scale, RobustError};
pub use config::{
    BROADCAST_IONOSPHERE_ERROR_FACTOR, CODE_BIAS_ERROR_M, CODE_PHASE_ERROR_RATIO, DEFAULT_HUBER_K,
    DEFAULT_ROBUST_MAX_OUTER, DEFAULT_ROBUST_OUTER_TOL_M, DEFAULT_ROBUST_SCALE_FLOOR_M,
    DEFAULT_WITH_GEODETIC, ELEVATION_MASK_RAD, ERROR_MODEL_MIN_ELEVATION_RAD, MAX_SELECTION_PASSES,
    PHASE_ERROR_BASE_M, PHASE_ERROR_ELEVATION_M, RTKLIB_TROPOSPHERE_RELATIVE_HUMIDITY,
    SELECTION_STEP_TOL_M, TRANSMIT_TIME_ITERATIONS, TROPOSPHERE_MODEL_ERROR_M,
    UNCORRECTED_IONOSPHERE_ERROR_M, UNCORRECTED_TROPOSPHERE_ERROR_M,
};
pub use fallback::{
    solve_broadcast, solve_with_fallback, solve_with_fallback_with_options, BroadcastReason,
    FallbackError, FallbackOptions, FallbackPolicyError, FixSource, SourcedSolution,
};
#[cfg(test)]
pub(crate) use ionosphere::MISSING_GPS_SET;
pub(crate) use ionosphere::{ionosphere_for, is_missing_gps_set, Prepared, SppIonosphere};
pub use ionosphere::{AppliedIonosphere, BroadcastIonosphere, KlobucharArea, NavicL1Klobuchar};
pub(crate) use nequick_memo::KeepDelays;
pub use nequick_source::NequickGArithmeticSource;
pub use source::{
    ClockRelativity, EphemerisSource, PositionClock, PositionClockGroupDelay,
    PositionOptionalClock, RtklibPlacedSatellite, RtklibPreciseState,
};
pub(crate) use source::{TransmitStateMemo, Ut1Tracked, Ut1TrackedSource};

pub use crate::constants::{C_M_S, F_L1_HZ, OMEGA_E_DOT_RAD_S};
use crate::dop::{dop, dop_multi, Dop, LineOfSight, PositionCovariance};
use crate::estimation::recipe::{
    EstimationRecipe, FrameRecipe, RangeRecipe, SagnacRecipe, SolverRecipe,
};
use crate::estimation::substrate::frames::{
    az_el_from_ecef, geodetic_from_ecef, rtklib_range_and_los, ReceiverFrameMemo,
};
use crate::estimation::substrate::parameters::ParameterLayout;
use crate::estimation::substrate::range::{geometric_range, rotate_transmit_satellite};
use crate::frame::{ItrfPositionM, Wgs84Geodetic};
use crate::frequencies;
use crate::id::{GnssSatelliteId, GnssSystem};
pub use crate::ionex::GalileoNequickCoeffs;
use crate::ionex::{NequickGArithmetic, NequickGRayEval};
use crate::observables::ObservableEphemerisSource;
use crate::quality::{
    validate_receiver_solution, SolutionValidationError, SolutionValidationOptions,
};
use crate::sbas::SbasIonoGrid;
use crate::tropo::{extended_atmosphere, extended_slant_m, rtklib_tropmodel_m, StandardAtmosphere};
use crate::validate;
use crate::velocity::{
    self, VelocityError, VelocityObservable, VelocityObservation, VelocitySolution,
    VelocitySolveOptions,
};

/// The single-frequency carrier (Hz) the ionosphere correction is reported on
/// for a constellation with one fixed single-frequency carrier, or `None` for a
/// system that has none (GLONASS, whose FDMA carrier is per-satellite). GPS,
/// QZSS and SBAS L1 and Galileo E1 are all at [`F_L1_HZ`]; BeiDou uses B1I and
/// NavIC L5. Klobuchar and Galileo broadcast delays are reported on this
/// carrier. GLONASS is resolved per satellite by [`spp_iono_frequency_hz`] from
/// its FDMA channel instead.
pub(crate) const fn carrier_frequency_hz(system: GnssSystem) -> Option<f64> {
    match system {
        GnssSystem::Sbas => Some(F_L1_HZ),
        _ => frequencies::default_spp_frequency_hz(system),
    }
}

/// The carrier frequency (Hz) the broadcast ionosphere delay is scaled to for a
/// single satellite, or `None` if the satellite's system has no carrier the
/// model can resolve.
///
/// For the fixed-carrier systems (GPS, QZSS and SBAS L1, Galileo E1, BeiDou
/// B1I, NavIC L5) this is the system carrier from [`carrier_frequency_hz`]. GLONASS is FDMA, so its carrier
/// is per-satellite: it is resolved from `glonass_channels` (the broadcast /
/// observation FDMA channel `k` keyed by GLONASS slot number) as the G1
/// frequency `1602.0 MHz + k * 562.5 kHz`. A GLONASS satellite whose channel is
/// not in the map, or whose channel is outside the FDMA allocation
/// `[-7, +6]` ([`crate::rinex_nav::valid_glonass_frequency_channel`]; the RINEX
/// nav/obs readers keep a stated channel outside it), has no resolvable
/// carrier and returns `None` -- `glonass_g1_frequency_hz` is a pure
/// `1602.0 MHz + k * 562.5 kHz` evaluation that would otherwise return a
/// bogus-but-positive carrier for an out-of-domain `k`. Mirroring RTKLIB-demo5,
/// the single GLO-GPS inter-system offset is carried by the existing per-system
/// receiver clock (see [`clock_systems`]) rather than a separate
/// inter-frequency-bias parameter, and the only GLONASS-specific term in the
/// measurement model is this per-satellite `(f_L1 / f_k)^2` ionosphere scaling.
pub(crate) fn spp_iono_frequency_hz(
    sat: GnssSatelliteId,
    glonass_channels: &BTreeMap<u8, i8>,
) -> Option<f64> {
    match sat.system {
        GnssSystem::Glonass => glonass_channels
            .get(&sat.prn)
            .copied()
            .filter(|&k| crate::rinex_nav::valid_glonass_frequency_channel(i32::from(k)))
            .map(frequencies::glonass_g1_frequency_hz),
        _ => carrier_frequency_hz(sat.system),
    }
}
use crate::constants::{MEAN_EARTH_RADIUS_M, WGS84_A_M, WGS84_F};
const PI: f64 = std::f64::consts::PI;

/// Canonical light-time convergence tolerance (s). The canonical range recipe
/// ([`RangeRecipe::CanonicalLightTimeClosedFormSagnac`]) iterates the
/// transmit-epoch light-time loop until the signal travel time changes by less
/// than this between iterations, instead of the reference recipe's fixed
/// [`TRANSMIT_TIME_ITERATIONS`] truncation. `1e-13 s` is ~30 microns of range
/// (`tol * C_M_S`), far below the pseudorange noise floor; the loop is
/// quadratically convergent so it reaches this in ~3 iterations.
const CANONICAL_LIGHT_TIME_TOL_S: f64 = 1.0e-13;
/// Iteration cap for the canonical light-time loop, a safety bound the
/// quadratically convergent iteration never reaches in practice (it converges in
/// ~3 iterations); present so a pathological geometry cannot spin forever.
const CANONICAL_LIGHT_TIME_MAX_ITERS: usize = 10;
/// First-order optimality tolerance on `||J^T r||_inf`.
const SPP_SOLVER_GTOL: f64 = 1e-14;
/// Relative-cost-reduction tolerance.
const SPP_SOLVER_FTOL: f64 = 1e-15;
/// Relative-step tolerance.
const SPP_SOLVER_XTOL: f64 = 1e-14;
/// Maximum number of residual evaluations.
const SPP_SOLVER_MAX_NFEV: usize = 400;

/// A single GPS L1 pseudorange observation.
///
/// The input boundary of the pipeline is the pseudorange; raw observation
/// formation (RINEX decoding, code tracking) is out of scope. The receive epoch
/// and the time-of-day / day-of-year arguments are common to all observations
/// in one solve and are carried on [`SolveInputs`], not here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observation {
    /// The transmitting satellite.
    pub satellite_id: GnssSatelliteId,
    /// Measured pseudorange in meters.
    pub pseudorange_m: f64,
}

/// Shared pseudorange boundary for selection, duplicate validation, and
/// downstream consumers of the selected observations. Invalid rows remain
/// available to selection solely to produce their typed rejection records.
pub(crate) fn usable_observations(
    observations: &[Observation],
) -> impl Iterator<Item = &Observation> {
    observations.iter().filter(|observation| {
        observation.pseudorange_m.is_finite() && observation.pseudorange_m > 0.0
    })
}

/// Why a satellite was excluded from the solve.
///
/// SPP selection tests a satellite in the order RTKLIB `rescode` does and
/// reports the first reason that applies: [`Self::NoEphemeris`] (or, for a
/// state an SSR-corrected source refuses for the size of its corrections,
/// [`Self::SsrCorrectionExceedsLimit`]), then [`Self::LowElevation`], then
/// [`Self::SbasIonoUncovered`], then [`Self::IonosphereCarrierUnresolved`].
/// [`Self::SbasWithdrawn`] is not reported by SPP selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RejectionReason {
    /// The caller supplied a NaN or infinite pseudorange. RTKLIB `prange`
    /// passes these values into `rescode`'s residual; this library deliberately
    /// removes and reports them before solving.
    NonFinitePseudorange,
    /// The caller supplied a zero or negative pseudorange. RTKLIB `rescode`
    /// skips exactly zero as unavailable, but passes a negative value into the
    /// residual. This library deliberately removes and reports both classes.
    NonPositivePseudorange,
    /// The SP3 product has no usable position or clock for the satellite at the
    /// transmit epoch.
    NoEphemeris,
    /// The SSR-corrected source refuses the satellite's state at the transmission
    /// epoch because its SSR orbit or clock correction there is larger than RTKLIB
    /// `satpos_ssr` applies, under [`crate::ssr::SsrCorrectionSizePolicy::Strict`]
    /// ([`crate::ssr::SsrStateUnavailable::CorrectionExceedsLimit`]). RTKLIB marks
    /// the satellite unhealthy and `rescode` leaves it out; the rest of the epoch is
    /// solved. Carries the size of the corrections at that epoch.
    SsrCorrectionExceedsLimit(crate::ssr::SsrCorrectionSize),
    /// The satellite is below the elevation mask at the state the reported
    /// selection was made at.
    LowElevation,
    /// The bound augmentation source withdrew the satellite.
    SbasWithdrawn,
    /// The augmentation ionosphere grid does not cover the satellite line of sight
    /// or yields no valid ionospheric variance (for example a missing or invalid
    /// GIVE variance under [`crate::sbas::SbasIonoVarianceModel::Do229`]).
    SbasIonoUncovered,
    /// The ionosphere correction was requested and the satellite has no
    /// resolvable carrier frequency, so the L1 delay cannot be scaled to it.
    /// GPS, QZSS, SBAS, Galileo, BeiDou and NavIC have fixed carriers and never
    /// land here. A GLONASS satellite does when it has no channel in
    /// [`SolveInputs::glonass_channels`], or when its channel is outside the
    /// `-7..=6` FDMA allocation (the `7` real IGS headers give the extended
    /// slot `R28`, say). The satellite is left out of the solve, as RTKLIB
    /// `rescode` leaves out a satellite whose `sat2freq` is zero, and the rest
    /// of the epoch is solved.
    IonosphereCarrierUnresolved,
}

impl RejectionReason {
    pub(crate) const fn rank(self) -> u8 {
        match self {
            Self::NonFinitePseudorange => 0,
            Self::NonPositivePseudorange => 1,
            Self::NoEphemeris => 2,
            Self::SsrCorrectionExceedsLimit(_) => 3,
            Self::LowElevation => 4,
            Self::SbasWithdrawn => 5,
            Self::SbasIonoUncovered => 6,
            Self::IonosphereCarrierUnresolved => 7,
        }
    }
}

/// Canonical observation order also fixes the order of repeated invalid rows.
pub(crate) fn observation_order(observation: &Observation) -> (GnssSatelliteId, u8, u64) {
    let reason = if !observation.pseudorange_m.is_finite() {
        RejectionReason::NonFinitePseudorange.rank()
    } else if observation.pseudorange_m <= 0.0 {
        RejectionReason::NonPositivePseudorange.rank()
    } else {
        u8::MAX
    };
    (
        observation.satellite_id,
        reason,
        observation.pseudorange_m.to_bits(),
    )
}

/// A rejected satellite paired with its rejection reason.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RejectedSat {
    /// The excluded satellite.
    pub satellite_id: GnssSatelliteId,
    /// The first matching rejection reason.
    pub reason: RejectionReason,
}

/// Models and convergence detail describing how a solution was produced.
#[derive(Debug, Clone, PartialEq)]
pub struct SolutionMetadata {
    /// Number of accepted iterations: the trust-region iterations of every solve
    /// the selection passes and the robust reweighting ran, plus one for each
    /// RTKLIB least-squares step taken between them.
    pub iterations: usize,
    /// Whether the solve converged: it ended with [`Status::SelectionSettled`],
    /// not with a robust budget spent ([`Status::OuterBudgetExhausted`]), a
    /// robust reweighting that cycled ([`Status::OuterOscillation`]) or a robust
    /// solve whose last trust-region solve spent its evaluations.
    pub converged: bool,
    /// How the solve ended: [`Status::SelectionSettled`] when its last
    /// least-squares step fell below `1e-4` m at a selection that
    /// held (and, on the robust path, its keyed position-and-clock state and
    /// selection then settled);
    /// [`Status::OuterBudgetExhausted`] when the robust budget ran out first;
    /// [`Status::OuterOscillation`] when the robust reweighting cycled; the
    /// last trust-region solve's own status when that solve spent its evaluations.
    pub status: Status,
    /// Whether the ionosphere correction was applied.
    pub ionosphere_applied: bool,
    /// Whether the troposphere correction was applied.
    pub troposphere_applied: bool,
    /// Number of outer robust-reweighting iterations performed. `0` on the
    /// static path (`robust = None`); on the robust path this counts the
    /// reweighted resolves beyond the warm-start solve.
    pub outer_iterations: usize,
    /// The final MAD robust scale (m) of the last outer iteration, or `None` on
    /// the static path.
    pub final_robust_scale_m: Option<f64>,
    /// Number of satellites used in the final solve.
    pub used_count: usize,
    /// Distinct GNSS systems present in the final solve, in ascending order.
    pub systems: Vec<GnssSystem>,
    /// Degrees of freedom, `used_count - (3 + systems.len())`.
    pub redundancy: isize,
    /// Whether residual-based RAIM can test the final solve (`redundancy >= 1`).
    pub raim_checkable: bool,
    /// The first UT1 departure the ephemeris source accepted while producing
    /// a satellite state for this solve, under a permissive UT1 policy (for
    /// example an SSR source's centre-of-mass to antenna-phase-centre
    /// conversion outside the UT1 table). `None` when every state was
    /// produced inside UT1 coverage or did not read UT1.
    pub ut1_degraded: Option<crate::astro::time::DegradeReason>,
}

/// A receiver position/clock solution with its geometry diagnostics.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ReceiverSolution {
    /// Converged receiver position, ITRF/IGS ECEF meters.
    pub position: ItrfPositionM,
    /// The geodetic form of the position, if the conversion was requested.
    pub geodetic: Option<Wgs84Geodetic>,
    /// Receiver clock bias in seconds (`clk_0 / c`) for the reference GNSS - the
    /// first entry of `system_clocks_s`. For a single-system solve this is the
    /// only clock; for a multi-system solve the other systems' absolute clocks
    /// are in `system_clocks_s`.
    pub rx_clock_s: f64,
    /// Receiver clock drift in seconds per second when a Doppler/range-rate
    /// velocity solve was run with this receiver position. Pseudorange-only
    /// solves leave this as `None`.
    pub rx_clock_drift_s_s: Option<f64>,
    /// The absolute receiver clock for each GNSS in the solve, in ascending
    /// system order, in seconds. One entry for a single-system solve; one per
    /// constellation for a multi-system solve. The first entry equals
    /// `rx_clock_s`; the inter-system bias for any other system is *its clock
    /// minus that reference* (these are absolute per-system clocks, not biases).
    pub system_clocks_s: Vec<(GnssSystem, f64)>,
    /// Dilution-of-precision scalars with every line of sight at unit weight.
    /// The RTKLIB `estpos` estimator uses the angles and lines of sight of
    /// its last iterate, before the final receiver update, as in RTKLIB's GDOP
    /// check. The trust-region estimator uses the converged geometry. The
    /// multi-clock normal matrix has one clock column per constellation and
    /// is inverted as NumPy's `linalg.inv` does with Reference LAPACK `DGESV`.
    /// `None` indicates rank-deficient geometry or no finite DOP. An
    /// ill-conditioned full-rank geometry can have finite values.
    ///
    /// [`Dop::system_tdops`] has one entry per clock, tagged with its system.
    /// For a single-system solve the tagged entry's value is `tdop`.
    pub dop: Option<Dop>,
    /// Single-clock DOP for the same used satellites with one receiver clock
    /// shared by every system. The RTKLIB `estpos` estimator uses
    /// [`crate::dop::dop_rtklib`] on the last iterate's azimuth and elevation.
    /// The trust-region estimator uses [`crate::dop::dop`] at unit weight on
    /// the converged ECEF line-of-sight rows `[-e_x, -e_y, -e_z, 1]`.
    /// The normal matrix is inverted as NumPy's
    /// `linalg.inv` does, and the ECEF position block of the inverse is rotated
    /// into ENU at the solved position. Its [`Dop::system_tdops`] is empty;
    /// `tdop` holds the shared clock.
    ///
    /// For a single-system solve its GDOP, PDOP, HDOP, VDOP and TDOP equal
    /// those of `dop` bit for bit. The two values still compare unequal with
    /// `==`, because only `dop` tags its clock in [`Dop::system_tdops`];
    /// compare the five scalar fields for numerical equality. For a
    /// multi-system solve it retains the shared clock alongside the
    /// multi-clock `dop`.
    ///
    /// [`crate::dop::dop_rtklib`] reproduces RTKLIB `dops` itself. It forms
    /// the design rows directly in ENU from azimuth and elevation, applies
    /// the elevation mask and inverts with RTKLIB's `matinv`. The trust-region
    /// calculation can differ for the same satellites because it rotates the
    /// position block after inversion.
    pub rtklib_single_clock_dop: Option<Dop>,
    /// Per-constellation time (clock) DOP, one entry per GNSS in the solve, in
    /// the same ascending system order as `system_clocks_s`: the square root of
    /// that system's clock cofactor variance. The first entry's value equals
    /// `dop.tdop` (the reference clock). One entry for a single-system solve,
    /// its lone clock tagged with the solve's system. Empty only when `dop` is
    /// `None` (rank-deficient geometry).
    ///
    /// This is exactly `dop.system_tdops`. `rtklib_single_clock_dop` has no
    /// per-system entries.
    pub system_tdops: Vec<(GnssSystem, f64)>,
    /// Position covariance in square metres: the position block of
    /// `(H^T W H)^-1` with the weights the solve used, the inverse pseudorange
    /// variances, as RTKLIB `estpos` forms `Q`.
    ///
    /// `ecef_m2` is the ITRF/IGS ECEF covariance. `enu_m2` is the same block
    /// rotated into the local geodetic east-north-up frame at the solved
    /// receiver position.
    pub position_covariance: PositionCovariance,
    /// Post-fit residuals in meters, in `used_sats` order (unweighted
    /// `P_meas - P_hat`).
    pub residuals_m: Vec<f64>,
    /// The pseudorange error variance of each used satellite, square metres, in
    /// `used_sats` order: the RTKLIB `rescode` variance the solve weighted the
    /// satellite by (ephemeris, code-bias, ionosphere, troposphere and code-error
    /// terms), taken at the selection the solution reports. For the default `estpos`
    /// estimator RAIM standardizes the last pre-update residuals by these
    /// variances, as RTKLIB `valsol` forms `sum (v / sigma)^2`.
    pub pseudorange_variances_m2: Vec<f64>,
    /// The weight each used satellite carried in the reported solve, in
    /// `used_sats` order, inverse square metres: `1 / pseudorange_variances_m2`
    /// on the least-squares path, and that inverse variance times the final Huber
    /// factor on the robust path. `position_covariance` is `(H^T W H)^-1` with
    /// these weights.
    pub weights: Vec<f64>,
    /// The satellites that contributed to the solve, ascending id order.
    pub used_sats: Vec<GnssSatelliteId>,
    /// The excluded satellites, ordered by satellite, rejection reason in enum
    /// declaration order, and then the rejected pseudorange's raw bits.
    pub rejected_sats: Vec<RejectedSat>,
    /// The satellites of `used_sats` whose state is extrapolated from an interpolated
    /// product: the receive epoch and the transmission epoch, which is the receive epoch
    /// less the pseudorange, both lie outside the records of the satellite. A solve
    /// takes a product up to 900 seconds past its end, where the orbit error can reach
    /// decimetres.
    pub extrapolated_sats: Vec<GnssSatelliteId>,
    /// Geometry observability and covariance-validation diagnostics for the
    /// converged design. Snapshot SPP has no propagated prior, so
    /// `ZeroRedundancy` marks unvalidated covariance bounds, `Weak` leaves large
    /// bounds unclamped, and `RankDeficient` is routed through [`SppError::Singular`]
    /// instead of returning a solution.
    pub geometry_quality: GeometryQuality,
    /// The ionosphere model each system of `used_sats` was corrected with, in the order
    /// of `used_sats`. Empty where [`SolutionMetadata::ionosphere_applied`] is `false`.
    pub ionosphere_models: Vec<(GnssSystem, AppliedIonosphere)>,
    /// Iteration / convergence / model metadata.
    pub metadata: SolutionMetadata,
    pub(crate) estpos_diagnostics: Option<EstposDiagnostics>,
}

#[derive(Debug, Clone)]
pub(crate) struct EstposDiagnostics {
    pub used_sats: Vec<GnssSatelliteId>,
    pub residuals_m: Vec<f64>,
    pub chi_square: f64,
    covariance: Box<[[f64; estpos::NX]; estpos::NX]>,
}

impl EstposDiagnostics {
    /// Position and absolute-clock covariance in the reported clock order.
    /// Returns `None` when any transformed entry is non-finite.
    pub(crate) fn state_covariance(
        &self,
        systems: &[GnssSystem],
        qzss_clock: QzssClock,
    ) -> Option<Vec<Vec<f64>>> {
        let columns: Vec<_> = (0..3)
            .map(|column| (column, None))
            .chain(systems.iter().map(|&system| {
                let column = estpos::clock_column(system, qzss_clock);
                (3, (column != 3).then_some(column))
            }))
            .collect();
        columns
            .iter()
            .map(|&(row, row_offset)| {
                columns
                    .iter()
                    .map(|&(column, column_offset)| {
                        let covariance = |column| match row_offset {
                            Some(offset) => {
                                self.covariance[row][column] + self.covariance[offset][column]
                            }
                            None => self.covariance[row][column],
                        };
                        let value = match column_offset {
                            Some(offset) => covariance(column) + covariance(offset),
                            None => covariance(column),
                        };
                        let value = if value.is_finite() {
                            value
                        } else {
                            // Scale by an exact power of two so intermediate overflow
                            // with opposite-sign cancellation does not drop a finite entry.
                            let scaled = |column| match row_offset {
                                Some(offset) => {
                                    self.covariance[row][column] * 0.125
                                        + self.covariance[offset][column] * 0.125
                                }
                                None => self.covariance[row][column] * 0.125,
                            };
                            (match column_offset {
                                Some(offset) => scaled(column) + scaled(offset),
                                None => scaled(column),
                            }) * 8.0
                        };
                        value.is_finite().then_some(value)
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .collect()
    }
}

/// One Doppler row for an SPP-family receiver velocity solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DopplerObservation {
    /// Satellite identifier.
    pub satellite_id: GnssSatelliteId,
    /// Doppler shift in hertz.
    pub doppler_hz: f64,
    /// Carrier frequency in hertz.
    pub carrier_hz: f64,
    /// Satellite clock drift in seconds per second.
    pub sat_clock_drift_s_s: f64,
}

/// Inputs for the SPP-family Doppler velocity solve.
#[derive(Debug, Clone, PartialEq)]
pub struct DopplerVelocityInputs {
    /// Doppler observations for one epoch.
    pub observations: Vec<DopplerObservation>,
    /// Receiver ECEF/ITRF position in metres.
    pub receiver_ecef_m: [f64; 3],
    /// Receive epoch, seconds since J2000.
    pub t_rx_j2000_s: f64,
    /// Apply fixed-point light-time correction in the geometry substrate.
    pub light_time: bool,
    /// Apply Earth-rotation Sagnac correction in the geometry substrate.
    pub sagnac: bool,
}

impl DopplerVelocityInputs {
    /// Build Doppler velocity inputs from a receiver position solution.
    pub fn from_receiver_solution(
        solution: &ReceiverSolution,
        observations: Vec<DopplerObservation>,
        t_rx_j2000_s: f64,
    ) -> Self {
        Self {
            observations,
            receiver_ecef_m: solution.position.as_array(),
            t_rx_j2000_s,
            light_time: true,
            sagnac: true,
        }
    }
}

pub use crate::velocity::DopplerEarthRotation;

/// Options for [`solve_with_doppler_velocity_with_options`] and
/// [`solve_with_doppler_velocity_with_policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct DopplerVelocityOptions {
    /// Earth-rotation (Sagnac) range-rate sign convention used by the Doppler
    /// velocity solve.
    pub earth_rotation: DopplerEarthRotation,
}

impl DopplerVelocityOptions {
    /// Select the Earth-rotation range-rate convention for the Doppler solve.
    pub const fn with_earth_rotation(mut self, earth_rotation: DopplerEarthRotation) -> Self {
        self.earth_rotation = earth_rotation;
        self
    }
}

/// Result from solving position and, when possible, Doppler velocity together.
#[derive(Debug, Clone)]
pub struct SppDopplerSolution {
    /// Receiver position solution. `rx_clock_drift_s_s` is populated when
    /// `velocity` is `Some`.
    pub receiver: ReceiverSolution,
    /// Solved ECEF velocity and clock drift. `None` when no Doppler rows were
    /// supplied or the velocity system was not solvable.
    pub velocity: Option<VelocitySolution>,
    /// Velocity-solve failure when Doppler rows were present but not solvable.
    pub velocity_error: Option<VelocityError>,
}

impl ReceiverSolution {
    /// Root-mean-square of the post-fit pseudorange residuals over the used satellites (0.0 when empty).
    pub fn residual_rms_m(&self) -> f64 {
        residual_rms(&self.residuals_m)
    }
}

/// Which correction terms a solve applies, building up incrementally. The default
/// applies both; a solve without them states [`Corrections::NONE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Corrections {
    /// Apply the ionosphere delay of the broadcast coefficients or of
    /// [`SolveInputs::sbas_iono`]. The ionosphere-free code has none: a solve of
    /// [`PseudorangeCode::IonosphereFree`] with it is refused.
    pub ionosphere: bool,
    /// Apply the troposphere delay of [`SolveInputs::troposphere_model`].
    pub troposphere: bool,
}

impl Corrections {
    /// No atmospheric corrections (geometry + clock + Sagnac only).
    pub const NONE: Self = Self {
        ionosphere: false,
        troposphere: false,
    };
    /// Ionosphere only.
    pub const IONO: Self = Self {
        ionosphere: true,
        troposphere: false,
    };
    /// Ionosphere and troposphere.
    pub const IONO_TROPO: Self = Self {
        ionosphere: true,
        troposphere: true,
    };
}

impl Default for Corrections {
    /// [`Self::IONO_TROPO`].
    fn default() -> Self {
        Self::IONO_TROPO
    }
}

/// Broadcast Klobuchar coefficients for the ionosphere term.
///
/// Eight zeros state no set: a solve then takes that of the navigation product.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlobucharCoeffs {
    /// Cosine-amplitude polynomial coefficients (a0..a3).
    pub alpha: [f64; 4],
    /// Period polynomial coefficients (b0..b3).
    pub beta: [f64; 4],
}

impl KlobucharCoeffs {
    /// No set: eight zeros, as in [`SolveInputs::default`].
    pub const UNSTATED: Self = Self {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    };

    /// The GPS coefficients of 2004-01-01, which RTKLIB `ionmodel` uses where it has no
    /// set. For a solve without a navigation product they are an average ionosphere,
    /// not that of the day: at three stations they moved the position by up to 7.2 m
    /// from the solve with the broadcast set.
    pub const GPS_2004_01_01: Self = Self {
        alpha: crate::ionex::GPS_KLOBUCHAR_2004_01_01.alpha,
        beta: crate::ionex::GPS_KLOBUCHAR_2004_01_01.beta,
    };

    /// Whether this is no set: eight zeros, or values whose squares are all zero.
    pub(crate) fn is_unstated(&self) -> bool {
        crate::ionex::is_zero_klobuchar(&self.alpha, &self.beta)
    }
}

/// Surface meteorology for the troposphere term. [`SurfaceMet::default`] states none.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceMet {
    /// Total pressure (hPa).
    pub pressure_hpa: f64,
    /// Temperature (K).
    pub temperature_k: f64,
    /// Relative humidity, fraction in `[0, 1]`.
    pub relative_humidity: f64,
}

impl SurfaceMet {
    /// No weather stated: zero in all three fields, which no weather has. It is
    /// [`SurfaceMet::default`]. A receiver solve takes the standard atmosphere at the
    /// receiver's height for it, with a relative humidity of 0.5.
    pub const UNSTATED: Self = Self {
        pressure_hpa: 0.0,
        temperature_k: 0.0,
        relative_humidity: 0.0,
    };

    /// The standard atmosphere at sea level: 1013.25 hPa, 288.15 K and a relative
    /// humidity of 0.5. A solve uses these values at the receiver, whatever its height.
    pub const STANDARD_SEA_LEVEL: Self = {
        let met = crate::tropo::Met::STANDARD_SEA_LEVEL;
        Self {
            pressure_hpa: met.pressure_hpa,
            temperature_k: met.temperature_k,
            relative_humidity: met.relative_humidity,
        }
    };

    /// Whether the values are those of [`SurfaceMet::UNSTATED`].
    fn is_unstated(&self) -> bool {
        *self == Self::UNSTATED
    }

    /// The weather a receiver solve uses: `self` where it states one, otherwise the
    /// standard atmosphere at the receiver.
    pub(crate) fn for_solve(self) -> ModelMet {
        if self.is_unstated() {
            ModelMet::StandardAtmosphere
        } else {
            ModelMet::Stated(self)
        }
    }
}

/// Weather of the Saastamoinen zenith delays.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ModelMet {
    /// These values at the receiver.
    Stated(SurfaceMet),
    /// The standard atmosphere at the receiver's height, with the relative humidity of
    /// [`SurfaceMet::STANDARD_SEA_LEVEL`].
    StandardAtmosphere,
}

/// The Saastamoinen delays of `met` with the Niell mapping, metres along the ray; zero
/// outside the heights of [`extended_atmosphere`].
fn saastamoinen_niell_m(
    elevation_rad: f64,
    receiver: Wgs84Geodetic,
    met: ModelMet,
    day_of_year: f64,
) -> f64 {
    let met = match met {
        ModelMet::Stated(met) => StandardAtmosphere {
            pressure_hpa: met.pressure_hpa,
            temperature_k: met.temperature_k,
            relative_humidity: met.relative_humidity,
        },
        ModelMet::StandardAtmosphere => extended_atmosphere(
            receiver.height_m,
            SurfaceMet::STANDARD_SEA_LEVEL.relative_humidity,
        ),
    };
    extended_slant_m(elevation_rad, receiver, met, day_of_year)
}

impl Default for SurfaceMet {
    /// [`SurfaceMet::UNSTATED`].
    fn default() -> Self {
        Self::UNSTATED
    }
}

/// Opt-in Huber/IRLS robust-reweighting configuration.
///
/// When a [`SolveInputs::robust`] is `Some(_)`, the solve runs an outer
/// iteratively-reweighted least-squares loop on top of the static variance
/// weighting: a warm start from the settled static solve (identical to the
/// static path), then re-solves that each take the selection at the current
/// state and weight it as `weight * huber(r_i / s)`, where `weight` is the inverse
/// pseudorange variance, `r_i` is the
/// unweighted residual at that state and `s` is a floored MAD scale. The loop
/// settles when the keyed position and receiver clocks move less than
/// `outer_tol_m` in their combined Euclidean norm and the selection at the new
/// state is the one solved with; after `max_outer` total solves without
/// settling it ends with [`Status::OuterBudgetExhausted`] and has not converged; one
/// whose selection, MAD scale and effective weights repeat while its position
/// and clocks return within tolerance, with non-shrinking parameter motion,
/// ends early with [`Status::OuterOscillation`] and
/// has not converged. With
/// `robust = None` the solve is byte-identical to the static variance-weighted
/// solve. `Default` matches the `DEFAULT_*` config constants.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RobustConfig {
    /// Huber tuning constant `k`; residuals scaled below this keep full weight.
    pub huber_k: f64,
    /// Floor (m) on the MAD scale, preventing a near-perfect fit from
    /// down-weighting every satellite.
    pub scale_floor_m: f64,
    /// Maximum total outer solves (the warm start plus reweighted resolves).
    pub max_outer: usize,
    /// Outer-loop combined position-and-clock parameter-step tolerance (m).
    pub outer_tol_m: f64,
}

impl Default for RobustConfig {
    fn default() -> Self {
        Self {
            huber_k: DEFAULT_HUBER_K,
            scale_floor_m: DEFAULT_ROBUST_SCALE_FLOOR_M,
            max_outer: DEFAULT_ROBUST_MAX_OUTER,
            outer_tol_m: DEFAULT_ROBUST_OUTER_TOL_M,
        }
    }
}

impl RobustConfig {
    /// Set [`Self::huber_k`].
    #[must_use]
    pub const fn with_huber_k(mut self, huber_k: f64) -> Self {
        self.huber_k = huber_k;
        self
    }

    /// Set [`Self::scale_floor_m`].
    #[must_use]
    pub const fn with_scale_floor_m(mut self, scale_floor_m: f64) -> Self {
        self.scale_floor_m = scale_floor_m;
        self
    }

    /// Set [`Self::max_outer`].
    #[must_use]
    pub const fn with_max_outer(mut self, max_outer: usize) -> Self {
        self.max_outer = max_outer;
        self
    }

    /// Set [`Self::outer_tol_m`].
    #[must_use]
    pub const fn with_outer_tol_m(mut self, outer_tol_m: f64) -> Self {
        self.outer_tol_m = outer_tol_m;
        self
    }
}

/// A robust configuration for each setting and each value it refuses, with the
/// field and the reason of the refusal.
#[cfg(test)]
pub(crate) fn invalid_robust_configs() -> Vec<(RobustConfig, &'static str, SppInputErrorKind)> {
    let mut configs = Vec::new();
    for (value, kind) in [
        (f64::NAN, SppInputErrorKind::NonFinite),
        (f64::INFINITY, SppInputErrorKind::NonFinite),
        (f64::NEG_INFINITY, SppInputErrorKind::NonFinite),
        (0.0, SppInputErrorKind::NotPositive),
        (-1.0, SppInputErrorKind::NotPositive),
    ] {
        let robust = RobustConfig {
            huber_k: value,
            ..RobustConfig::default()
        };
        configs.push((robust, "robust.huber_k", kind));
        let robust = RobustConfig {
            scale_floor_m: value,
            ..RobustConfig::default()
        };
        configs.push((robust, "robust.scale_floor_m", kind));
        let robust = RobustConfig {
            outer_tol_m: value,
            ..RobustConfig::default()
        };
        configs.push((robust, "robust.outer_tol_m", kind));
    }
    let robust = RobustConfig {
        max_outer: 0,
        ..RobustConfig::default()
    };
    configs.push((robust, "robust.max_outer", SppInputErrorKind::NotPositive));
    configs
}

/// Everything one SPP solve needs besides the SP3 product itself.
///
/// The receive epoch is carried as seconds-since-J2000 (`t_rx_j2000_s`), the
/// argument the transmit-time iteration differences against the geometric range
/// to land the satellite ephemeris at transmission, with no Julian-date
/// round-trip inside the loop. The GPS second of day (`t_rx_second_of_day_s`) and
/// the Niell seasonal argument (`day_of_year`) are supplied directly so the
/// correction kernels run in their native units. The broadcast Klobuchar delay
/// takes the GPS seconds of week of the receive epoch carried to that GPS second
/// of day, as RTKLIB `ionmodel` takes them at the GPST observation time.
#[derive(Debug, Clone)]
pub struct SolveInputs {
    /// The pseudorange observations (any order; the solve sorts them).
    pub observations: Vec<Observation>,
    /// Receive epoch, seconds since J2000. Both [`solve`] and
    /// [`crate::quality::fde_spp`] place satellites and select broadcast records
    /// at this epoch. With native precise placement this can be a GPST or
    /// observation civil label paired with the GPS second of day. A source that
    /// places its own states uses its product time scale.
    pub t_rx_j2000_s: f64,
    /// GPS second-of-day of the receive epoch (Klobuchar and Galileo NeQuick-G
    /// diurnal argument). With broadcast sources, both [`solve`] and
    /// [`crate::quality::fde_spp`] use this field for the atmospheric arguments
    /// only, keeping placement and record selection at `t_rx_j2000_s` (while
    /// retaining this field's finer sub-second fraction when it names the exact
    /// same binary64 instant as `t_rx_j2000_s`, matching RTKLIB `epoch2time` on
    /// consistent fractional-second GPST epochs). With native precise placement,
    /// it also identifies the whole-second shift from the receive label to GPST.
    /// The Klobuchar delay takes the GPS seconds of week of the epoch nearest
    /// `t_rx_j2000_s` with this second of day; where it is the second of day of
    /// `t_rx_j2000_s` moved by whole seconds, as in a UTC or GLONASS-time
    /// product, that epoch keeps the receive epoch's fraction of a second. The
    /// NeQuick-G delay takes that GPS epoch carried to UTC.
    pub t_rx_second_of_day_s: f64,
    /// Fractional day-of-year of the receive epoch (Niell seasonal argument).
    pub day_of_year: f64,
    /// Initial guess `[x_m, y_m, z_m, b_m]`.
    /// The default estimator starts its receiver clock states at zero.
    pub initial_guess: [f64; 4],
    /// The correction terms to apply.
    pub corrections: Corrections,
    /// The GPS broadcast Klobuchar coefficients, read where `corrections.ionosphere` is
    /// set and the solve takes no SBAS grid ([`sbas_iono`](Self::sbas_iono)).
    ///
    /// They correct GPS, GLONASS and SBAS satellites, and those of a system without
    /// coefficients of its own: BeiDou without
    /// [`beidou_klobuchar`](Self::beidou_klobuchar), Galileo without
    /// [`galileo_nequick`](Self::galileo_nequick), and QZSS and NavIC outside the area
    /// their set is for ([`BroadcastIonosphere`]).
    /// [`ReceiverSolution::ionosphere_models`] states which each system took.
    ///
    /// [`KlobucharCoeffs::UNSTATED`], eight zeros, takes the set the navigation product
    /// states for the receive epoch
    /// ([`EphemerisSource::broadcast_ionosphere_at_gpst_j2000_s`]). Where there is none
    /// and a system needs it, the solve is refused with [`SppError::InvalidInput`] for
    /// `klobuchar`, kind [`SppInputErrorKind::Missing`]. QZSS and NavIC with a set of
    /// their own need it for a position outside the area of that set.
    /// [`KlobucharCoeffs::GPS_2004_01_01`] is a set to state then.
    pub klobuchar: KlobucharCoeffs,
    /// Optional BeiDou-specific Klobuchar coefficients (the broadcast `BDSA`/
    /// `BDSB` set). When present, BeiDou satellites use these instead of
    /// [`klobuchar`](Self::klobuchar). They feed the model of BDS-SIS-ICD-B1I-3.0,
    /// 5.2.4.7, which has its own geometry and gives the delay on B1I; it is scaled
    /// from there to the carrier of the code, where the delay of `klobuchar` is scaled
    /// from L1. A GPS set stated here is evaluated as a BeiDou set.
    ///
    /// With `None` or eight zeros, a solve over a broadcast product, corrected by SBAS or
    /// SSR or not, uses the set that product states for the receive epoch
    /// ([`EphemerisSource::broadcast_ionosphere_at_gpst_j2000_s`]); without one there, it
    /// falls back to `klobuchar` for BeiDou too.
    pub beidou_klobuchar: Option<KlobucharCoeffs>,
    /// Optional Galileo NeQuick-G coefficients (the broadcast `GAL`
    /// `ai0`/`ai1`/`ai2` set). With ionosphere correction enabled, a supplied
    /// [`sbas_iono`](Self::sbas_iono) grid takes precedence. A Galileo satellite
    /// can be excluded if its ray lies outside the grid's coverage.
    /// With no SBAS grid and these coefficients present, Sidereon integrates the
    /// [NeQuick-G slant TEC](crate::ionex::nequick_g_stec_tecu) along the ray
    /// from the receiver to the Galileo satellite's position at transmission,
    /// then uses Galileo Issue 1.2, Section 1.2, equation 1 to compute the
    /// group delay in metres ([`nequick_g_delay_m`](crate::ionex::nequick_g_delay_m)),
    /// with the arithmetic of the ephemeris source
    /// ([`EphemerisSource::nequick_g_arithmetic`]). The ray uses the month
    /// and UT hour of the GPS
    /// receive epoch carried to UTC as RTKLIB `gpst2utc` carries it.
    ///
    /// `None` takes the coefficients the navigation product states for the receive epoch
    /// ([`EphemerisSource::broadcast_ionosphere_at_gpst_j2000_s`]), and without any there
    /// [`klobuchar`](Self::klobuchar). [`GalileoNequickCoeffs::USE_GPS_KLOBUCHAR`] states
    /// `klobuchar` for Galileo whatever the product has, as RTKLIB `ionocorr` takes it for
    /// every system with `IONOOPT_BRDC`.
    ///
    /// The integration takes most of the time of a solve that evaluates it: about 4 ms
    /// for one epoch with 7 Galileo satellites, against 0.1 ms with the Klobuchar model.
    pub galileo_nequick: Option<GalileoNequickCoeffs>,
    /// Optional augmentation ionosphere grid. With `corrections.ionosphere` set it
    /// corrects every satellite, whatever coefficients are stated beside it.
    ///
    /// With `None`, a solve over a source with a grid
    /// ([`EphemerisSource::sbas_iono_grid_at_gpst_j2000_s`]), such as
    /// [`SbasCorrectedEphemeris`](crate::sbas::SbasCorrectedEphemeris), takes that grid
    /// where these inputs state no coefficients either: `klobuchar` and
    /// `beidou_klobuchar` with a value other than zero, or any `galileo_nequick`, keep the
    /// broadcast models. A satellite outside of the grid is rejected with
    /// [`RejectionReason::SbasIonoUncovered`], as with a grid stated here. A grid older
    /// than the limit of its store is not taken, and the solve reads the coefficients.
    ///
    /// SBAS-corrected pseudoranges are weighted with the RTCA DO-229D GIVE variance
    /// ([`crate::sbas::SbasIonoVarianceModel::Do229`], the default of the grid); a
    /// satellite whose covering cell has no finite non-negative GIVE variance is
    /// rejected with [`RejectionReason::SbasIonoUncovered`].
    /// [`crate::sbas::SbasIonoVarianceModel::RtklibAgeScaled`], set with
    /// [`SbasIonoGrid::with_variance_model`], multiplies that variance by
    /// `9e-8 |t - t0|` as RTKLIB `sbsioncorr` does (known defect RTKLIB#370).
    pub sbas_iono: Option<SbasIonoGrid>,
    /// GLONASS FDMA channel numbers keyed by GLONASS slot (PRN), from the
    /// broadcast nav `freq_channel` field or the observation header's
    /// `GLONASS SLOT / FRQ #` records. Used only to resolve the per-satellite
    /// GLONASS carrier for the ionosphere `(f_L1 / f_k)^2` scaling; an empty map
    /// is correct for any solve with no GLONASS observation and leaves every
    /// other constellation bit-identical. A GLONASS observation with the
    /// ionosphere correction requested but no channel here, or a channel outside
    /// the FDMA allocation, is excluded from the solve and reported with
    /// [`RejectionReason::IonosphereCarrierUnresolved`].
    pub glonass_channels: BTreeMap<u8, i8>,
    /// Weather at the receiver, read by [`TroposphereModel::SaastamoinenNiell`] when
    /// `corrections.troposphere` is set. [`SurfaceMet::UNSTATED`], the default, states no
    /// weather: the solve then takes the standard atmosphere at the receiver's height with
    /// a relative humidity of 0.5. All other values are used as they stand.
    pub met: SurfaceMet,
    /// The troposphere model `corrections.troposphere` applies: the Saastamoinen zenith
    /// delays of [`Self::met`] mapped by the Niell functions
    /// ([`TroposphereModel::SaastamoinenNiell`], the default) or RTKLIB `tropmodel`.
    pub troposphere_model: TroposphereModel,
    /// Opt-in Huber/IRLS robust reweighting. `None` (the default behavior)
    /// runs the static variance-weighted solve byte-identically; `Some(_)`
    /// adds the outer reweighting loop described on [`RobustConfig`].
    pub robust: Option<RobustConfig>,
    /// Which code the pseudoranges are: single-frequency, which takes the broadcast
    /// group delay, or ionosphere-free, which takes the residual BeiDou delay.
    pub pseudorange_code: PseudorangeCode,
    /// Which receiver clock QZSS pseudoranges are solved on: the GPS clock
    /// ([`QzssClock::Gps`], the default) or a clock of their own.
    pub qzss_clock: QzssClock,
}

/// Existing SPP inputs paired with a receive epoch that retains its civil label.
///
/// `inputs.t_rx_j2000_s` must be the nearest `f64` to `receive_epoch`, and the
/// second-of-day and day-of-year fields must be derived from the same civil
/// label. Exact solve entry points reject a mismatched J2000-seconds field.
/// Legacy [`solve`] callers can provide only the binary `f64` receive time;
/// transmit-time arithmetic preserves that binary value and its computed binary
/// offsets without recovering a civil label that was not supplied.
#[derive(Debug, Clone)]
pub struct ExactSolveInputs {
    /// All non-time solve inputs, unchanged from the compatibility API.
    pub inputs: SolveInputs,
    /// Exact receive epoch in the source's time scale.
    pub receive_epoch: ExactEpoch,
}

/// The troposphere delay an SPP solve applies to each pseudorange when
/// [`Corrections::troposphere`] is set.
///
/// No specification prescribes a single-point troposphere model. The default maps the
/// hydrostatic and wet delays by the Niell functions, which follow the curvature of the
/// atmosphere; `1 / cos(z)`, which RTKLIB `pntpos` applies with `TROPOPT_SAAS`, does not
/// and is metres too long at low elevations. Both models take the troposphere
/// variance RTKLIB `tropcorr` states for its Saastamoinen model,
/// `(0.3 m / (sin(el) + 0.1))²`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TroposphereModel {
    /// RTKLIB `tropmodel` with the relative humidity
    /// `0.7` that `tropcorr` passes it: the Saastamoinen
    /// hydrostatic and wet zenith delays from the standard atmosphere at the receiver
    /// height, each mapped by `1 / cos(z)`, and zero below -100 m and above 10,000 m.
    /// [`SolveInputs::met`] is not read. For reproducing RTKLIB output.
    Rtklib,
    /// The Saastamoinen zenith delays of the surface meteorology
    /// [`SolveInputs::met`] states, mapped by the Niell (1996) hydrostatic and wet
    /// functions at the solve's day of year. Where it states no weather, those of the
    /// standard atmosphere at the receiver's height. The default.
    ///
    /// It holds from 5000 m below the ellipsoid to 84,852 m above it; outside, the delay
    /// is zero. [`Self::Rtklib`] gives zero below -100 m and above 10,000 m.
    #[default]
    SaastamoinenNiell,
}

/// Which receiver clock an SPP solve puts QZSS pseudoranges on.
///
/// IS-QZSS-PNT defines QZSS system time as aligned with GPS time and states the QZSS
/// broadcast clocks against it, so a QZSS pseudorange carries the receiver's GPS
/// clock offset and, by default, takes the GPS clock parameter: a GPS and QZSS solve
/// estimates one clock. RTKLIB demo5 `pntpos` estimates a QZS-GPS time offset
/// instead when built with `QZSDT`, which the demo5 source has defined since 2024;
/// [`Self::Separate`] solves QZSS on a clock of its own in the same way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QzssClock {
    /// QZSS pseudoranges take the GPS receiver clock.
    #[default]
    Gps,
    /// QZSS pseudoranges take a receiver clock of their own, estimated as the clock
    /// of another system is.
    Separate,
}

/// Which code an SPP solve's pseudoranges are, which decides whether the broadcast
/// single-frequency group delay (TGD, BGD) applies. RTKLIB `pntpos` `prange` subtracts it
/// from a single-frequency pseudorange. For BeiDou the broadcast clock refers
/// to B3I, so the ionosphere-free code also needs its combined group delay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PseudorangeCode {
    /// A single-frequency code (L1 C/A, E1, B1I): the group delay applies.
    #[default]
    SingleFrequency,
    /// The ionosphere-free combination, using B1I/B3I for BeiDou by default.
    IonosphereFree,
}

impl PseudorangeCode {
    /// Delay of the standard code relative to the source clock, in the same
    /// units as its stated first-frequency delay. BeiDou B3I defines the
    /// broadcast clock datum and has zero delay.
    pub(crate) fn group_delay(self, system: GnssSystem, delay: Option<f64>) -> Option<f64> {
        match self {
            Self::SingleFrequency => delay,
            Self::IonosphereFree if system == GnssSystem::BeiDou => delay.map(|b1| {
                let ratio = crate::constants::F_B1I_HZ / crate::constants::F_B3I_HZ;
                let gamma = ratio * ratio;
                gamma * b1 / (gamma - 1.0)
            }),
            Self::IonosphereFree => None,
        }
    }
}

impl Default for SolveInputs {
    fn default() -> Self {
        Self {
            observations: Vec::new(),
            t_rx_j2000_s: 0.0,
            t_rx_second_of_day_s: 0.0,
            day_of_year: 1.0,
            initial_guess: [0.0; 4],
            corrections: Corrections::default(),
            klobuchar: KlobucharCoeffs::UNSTATED,
            beidou_klobuchar: None,
            galileo_nequick: None,
            sbas_iono: None,
            glonass_channels: BTreeMap::new(),
            met: SurfaceMet::default(),
            troposphere_model: TroposphereModel::default(),
            robust: None,
            pseudorange_code: PseudorangeCode::SingleFrequency,
            qzss_clock: QzssClock::Gps,
        }
    }
}

/// Input-validation failure category for SPP public entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SppInputErrorKind {
    /// A floating-point input was NaN or infinite.
    NonFinite,
    /// A positive physical input was zero or negative.
    NotPositive,
    /// A non-negative physical input was negative.
    Negative,
    /// A finite numeric input was outside its accepted range.
    OutOfRange,
    /// A required input field was absent.
    Missing,
    /// A text field could not be parsed as a float.
    FloatParse,
    /// A text field could not be parsed as an integer.
    IntParse,
    /// A civil date field was out of range.
    InvalidCivilDate,
    /// A civil time field was out of range.
    InvalidCivilTime,
}

impl core::fmt::Display for SppInputErrorKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let label = match self {
            Self::NonFinite => "not finite",
            Self::NotPositive => "not positive",
            Self::Negative => "negative",
            Self::OutOfRange => "out of range",
            Self::Missing => "missing",
            Self::FloatParse => "invalid float",
            Self::IntParse => "invalid integer",
            Self::InvalidCivilDate => "invalid civil date",
            Self::InvalidCivilTime => "invalid civil time",
        };
        f.write_str(label)
    }
}

impl From<&validate::FieldError> for SppInputErrorKind {
    fn from(error: &validate::FieldError) -> Self {
        match error {
            validate::FieldError::Missing { .. } => Self::Missing,
            validate::FieldError::NonFinite { .. } => Self::NonFinite,
            validate::FieldError::NotPositive { .. } => Self::NotPositive,
            validate::FieldError::Negative { .. } => Self::Negative,
            validate::FieldError::OutOfRange { .. } => Self::OutOfRange,
            validate::FieldError::FloatParse { .. } => Self::FloatParse,
            validate::FieldError::IntParse { .. } => Self::IntParse,
            validate::FieldError::InvalidCivilDate { .. } => Self::InvalidCivilDate,
            validate::FieldError::InvalidCivilTime { .. } => Self::InvalidCivilTime,
        }
    }
}

/// Error from [`solve`].
#[derive(Debug, Clone)]
pub enum SppError {
    /// A public SPP input was malformed, non-finite, or outside its physical
    /// domain. Boundary validation rejects this before satellite selection or
    /// least-squares evaluation.
    InvalidInput {
        /// The invalid input field.
        field: &'static str,
        /// The validation failure category.
        kind: SppInputErrorKind,
    },
    /// Fewer usable satellites survived rejection than the solve has parameters
    /// (`3 + n_systems`: three position components plus one receiver clock per
    /// GNSS), so the solve is underdetermined.
    TooFewSatellites {
        /// The number of satellites that survived rejection.
        used: usize,
        /// The number of satellites required (`3 + n_systems`).
        required: usize,
    },
    /// The solve found degenerate geometry, failed the broadcast GDOP check, or gave a
    /// fix outside the limits of [`SolutionValidationOptions::default`]. A refused fix
    /// names the limit in [`least_squares::SolveError::InvalidInput`], for example
    /// `solution geocentric radius`; [`solve_with_policy`] reports its value.
    Singular(least_squares::SolveError),
    /// The same satellite appears in more than one observation. One pseudorange
    /// per satellite is required, so the input is rejected rather than silently
    /// picking one (which would make the result depend on observation order).
    DuplicateObservation {
        /// The satellite that was observed more than once.
        satellite: GnssSatelliteId,
    },
    /// A selected satellite had no usable position/clock at a state reached
    /// during the solve. Returned instead of panicking; normally precluded by the
    /// selection step.
    EphemerisLost {
        /// The satellite whose ephemeris became unavailable during the solve.
        satellite: GnssSatelliteId,
    },
    /// The satellite selection did not settle: after 10 passes, each
    /// trust-region solve over a new selection and each least-squares step
    /// counting as one, no step at a selection that held had fallen below
    /// `1e-4` m. RTKLIB `estpos` fails the epoch the same way after `MAXITR`
    /// iterations. A satellite that each solve moves back across the elevation
    /// mask never settles.
    SelectionUnsettled {
        /// The number of passes run.
        passes: usize,
    },
    /// The ephemeris source refused a satellite state because producing it
    /// reads UT1 outside the UT1 table under a strict UT1 policy. The solve
    /// fails rather than dropping that satellite.
    Ut1OutsideCoverage(crate::astro::time::DegradeReason),
}

impl core::fmt::Display for SppError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SppError::InvalidInput { field, kind } => {
                write!(f, "invalid SPP input {field}: {kind}")
            }
            SppError::TooFewSatellites { used, required } => write!(
                f,
                "only {used} usable satellites; need at least {required} \
                 (3 position + 1 clock per GNSS)"
            ),
            SppError::Singular(least_squares::SolveError::InvalidInput { field, reason })
                if field.starts_with("solution ") =>
            {
                write!(f, "implausible fix: {field} is {reason}")
            }
            SppError::Singular(e) => write!(f, "degenerate geometry: {e}"),
            SppError::DuplicateObservation { satellite } => {
                write!(f, "satellite {satellite} observed more than once")
            }
            SppError::EphemerisLost { satellite } => {
                write!(f, "satellite {satellite} lost ephemeris during the solve")
            }
            SppError::SelectionUnsettled { passes } => {
                write!(
                    f,
                    "the satellite selection did not settle in {passes} passes"
                )
            }
            SppError::Ut1OutsideCoverage(reason) => {
                write!(
                    f,
                    "the ephemeris source refused a satellite state: {reason}"
                )
            }
        }
    }
}

impl std::error::Error for SppError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SppError::Singular(error) => Some(error),
            _ => None,
        }
    }
}

impl From<least_squares::SolveError> for SppError {
    fn from(e: least_squares::SolveError) -> Self {
        SppError::Singular(e)
    }
}

/// Most seeds a coarse search takes. They then lie about 230 km apart on the Earth, much
/// closer than a solve needs to converge, and each seed is a full solve.
pub const MAX_COARSE_SEARCH_SEEDS: usize = 10_000;

/// Language-independent SPP solve policy used by the public API boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SolvePolicy {
    /// Limits the solution has to meet. [`SolutionValidationOptions::none`] accepts
    /// every fix.
    pub validation: SolutionValidationOptions,
    /// Optional count of near-surface golden-spiral seeds for cold starts, at most
    /// [`MAX_COARSE_SEARCH_SEEDS`]. A larger count is [`SppError::InvalidInput`].
    pub coarse_search_seeds: Option<usize>,
}

impl SolvePolicy {
    /// The value of [`Default`], for the constructors that are `const`.
    pub(crate) const DEFAULT: Self = Self {
        validation: SolutionValidationOptions::DEFAULT,
        coarse_search_seeds: None,
    };

    /// Set [`Self::validation`].
    #[must_use]
    pub const fn with_validation(mut self, validation: SolutionValidationOptions) -> Self {
        self.validation = validation;
        self
    }

    /// Set [`Self::coarse_search_seeds`]. `None` solves from the initial guess alone.
    #[must_use]
    pub const fn with_coarse_search_seeds(mut self, coarse_search_seeds: Option<usize>) -> Self {
        self.coarse_search_seeds = coarse_search_seeds;
        self
    }
}

/// Error from [`solve_with_policy`].
#[derive(Debug, Clone)]
pub enum SolvePolicyError {
    /// The underlying SPP solver failed.
    Solve(SppError),
    /// The solved receiver state failed a business-level validation gate.
    Validation(SolutionValidationError),
    /// Coarse search found no converged redundant candidate.
    NoCoarseSolution,
}

impl SolvePolicyError {
    /// The error for the solves that report an [`SppError`].
    pub(crate) fn into_spp_error(self) -> SppError {
        match self {
            Self::Solve(error) => error,
            Self::Validation(error) => refused_fix(error),
            Self::NoCoarseSolution => {
                SppError::Singular(least_squares::SolveError::SingularJacobian)
            }
        }
    }
}

impl From<SppError> for SolvePolicyError {
    fn from(error: SppError) -> Self {
        Self::Solve(error)
    }
}

impl From<SolutionValidationError> for SolvePolicyError {
    fn from(error: SolutionValidationError) -> Self {
        Self::Validation(error)
    }
}

impl core::fmt::Display for SolvePolicyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Solve(error) => write!(f, "SPP solve failed: {error}"),
            Self::Validation(error) => write!(f, "SPP validation failed: {error}"),
            Self::NoCoarseSolution => write!(f, "coarse search found no converged SPP solution"),
        }
    }
}

impl std::error::Error for SolvePolicyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Solve(error) => Some(error),
            Self::Validation(error) => Some(error),
            Self::NoCoarseSolution => None,
        }
    }
}

/// The SPP measurement-model operation-order selections, resolved from a
/// strategy's [`EstimationRecipe`]: the transmit-time range recipe, the Sagnac
/// recipe, and the receiver-frame (geodetic / az-el) recipe.
///
/// Threading these into [`sat_model`] is what makes SPP consume its
/// `recipe.range` / `recipe.sagnac` / `recipe.frame` rather than hard-coding a
/// single op-order. [`Self::reference`] is the SPP reference selection: the RTKLIB
/// transmit-time placement and range with the Skyfield geodetic frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SppModelRecipe {
    pub range: RangeRecipe,
    pub sagnac: SagnacRecipe,
    pub frame: FrameRecipe,
    /// Apply [`TroposphereModel::SaastamoinenNiell`] only from -100 m to 10,000 m, as the
    /// recipe of the recorded traces does. The solves apply it at every height the
    /// standard atmosphere covers.
    pub limited_troposphere_heights: bool,
}

impl SppModelRecipe {
    /// The model selections carried by `recipe` (its range/sagnac/frame stages).
    pub(crate) const fn from_recipe(recipe: &EstimationRecipe) -> Self {
        Self {
            range: recipe.range,
            sagnac: recipe.sagnac,
            frame: recipe.frame,
            limited_troposphere_heights: false,
        }
    }

    /// The SPP reference model selections (the [`EstimationRecipe::spp`]
    /// range/sagnac/frame stages).
    pub(crate) const fn reference() -> Self {
        Self::from_recipe(&EstimationRecipe::spp())
    }

    /// The SPP reference model iterates the transmission epoch a fixed number
    /// of times from the receiver's time tag and applies the closed-form
    /// Sagnac rotation. The receiver clock offset is omitted, and so is the troposphere
    /// below -100 m and above 10,000 m.
    #[cfg(feature = "test-replays")]
    pub(crate) const fn geometric_light_time_replay() -> Self {
        Self {
            range: RangeRecipe::SppMeasuredPseudorangeFixedIter,
            sagnac: SagnacRecipe::ClosedFormZRotation,
            frame: FrameRecipe::SppSkyfieldAuThreeIter,
            limited_troposphere_heights: true,
        }
    }
}

/// Per-satellite model used by the solve path: the satellite position the range
/// is formed from (in the transmission-epoch frame under RTKLIB's first-order
/// Sagnac term, rotated into the reception-epoch frame under the closed-form
/// rotation), the topocentric az/el, and the predicted pseudorange.
///
/// The scenario simulator also reads the range, satellite-clock, ionosphere,
/// and troposphere intermediates to build its ground-truth term ledger. Test
/// builds also carry transmit-time and Sagnac details for bitwise comparisons.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SatModel {
    pub sat_rot_ecef_m: [f64; 3],
    /// Unit vector from the receiver to `sat_rot_ecef_m`, divided by the norm the
    /// range is formed from.
    pub line_of_sight: LineOfSight,
    pub el_rad: f64,
    pub p_hat_m: f64,
    pub dt_sat_s: f64,
    pub rho_m: f64,
    pub iono_m: f64,
    pub tropo_m: f64,
    /// Variance (m²) of `iono_m` as RTKLIB `ionocorr` states it, scaled to the
    /// satellite's carrier as `rescode` scales it; see [`ionosphere_variance_m2`].
    pub iono_variance_m2: f64,
    pub ephemeris_variance_m2: f64,
    #[cfg(all(test, sidereon_repo_tests))]
    pub az_rad: f64,
    #[cfg(all(test, sidereon_repo_tests))]
    pub tau_s: f64,
    #[cfg(all(test, sidereon_repo_tests))]
    pub t_tx_j2000_s: f64,
    #[cfg(all(test, sidereon_repo_tests))]
    pub sat_ecef_m: [f64; 3],
    #[cfg(all(test, sidereon_repo_tests))]
    pub theta_rad: f64,
    /// Epoch the final satellite clock was evaluated at.
    #[cfg(all(test, sidereon_repo_tests))]
    pub clock_epoch_j2000_s: f64,
}

/// The broadcast ionosphere model selected for Galileo pseudoranges during
/// single-point epoch assembly. An SBAS ionosphere grid of the source goes before
/// [`Self::Broadcast`], the default; every other model goes before the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum GalileoIonosphereModel {
    /// The GPS broadcast Klobuchar delay, as RTKLIB `ionocorr` applies it to every
    /// system with `IONOOPT_BRDC`. The assembled [`SolveInputs::galileo_nequick`] is
    /// [`GalileoNequickCoeffs::USE_GPS_KLOBUCHAR`].
    GpsKlobuchar,
    /// The NeQuick-G slant TEC converted to group delay in metres by
    /// [`nequick_g_delay_m`](crate::ionex::nequick_g_delay_m) using Galileo Issue 1.2,
    /// Section 1.2, equation 1.
    /// The navigation
    /// product supplies the `GAL` coefficients for
    /// [`SolveInputs::galileo_nequick`]. With the ionosphere corrected,
    /// assembly refuses an epoch with a Galileo pseudorange and no `GAL`
    /// coefficients in effect at it with
    /// [`RinexSppError::MissingGalileoNequickCoefficients`](crate::positioning::RinexSppError::MissingGalileoNequickCoefficients).
    ///
    /// The arithmetic is that of the source
    /// ([`EphemerisSource::nequick_g_arithmetic`]), exact by default.
    NequickG,
    /// [`Self::NequickG`] in double arithmetic ([`NequickGArithmetic::Fast`]).
    ///
    /// The RINEX solves apply it whatever the source says. The assembled inputs are
    /// those of [`Self::NequickG`] and do not carry the arithmetic: to solve them
    /// apart from the assembly, wrap the source in a [`NequickGArithmeticSource`].
    NequickGFast,
    /// [`Self::NequickG`] in an epoch with `GAL` coefficients of the navigation product
    /// in effect, and the GPS Klobuchar delay in one without.
    ///
    /// NeQuick-G takes most of the time of a solve: about 4 ms for one epoch with 7
    /// Galileo satellites, against 0.1 ms with the GPS set. [`Self::GpsKlobuchar`] states
    /// that set, and [`Self::NequickGFast`] takes about a fifth less time.
    #[default]
    Broadcast,
}

impl GalileoIonosphereModel {
    /// The arithmetic this model sets for NeQuick-G instead of the source's.
    pub(crate) const fn nequick_g_arithmetic(self) -> Option<NequickGArithmetic> {
        match self {
            Self::NequickGFast => Some(NequickGArithmetic::Fast),
            Self::Broadcast | Self::GpsKlobuchar | Self::NequickG => None,
        }
    }
}

/// Per-epoch inputs shared by every satellite's [`sat_model`] evaluation in a
/// solve: the ephemeris source plus the epoch and correction arguments that do
/// not vary between satellites. Bundling them lets [`sat_model`] take only the
/// per-satellite arguments (id, receiver state, measurement, system Klobuchar)
/// instead of a long positional parameter list.
pub(crate) struct SatModelEnv<'a> {
    pub eph: &'a dyn EphemerisSource,
    /// Receive epoch, seconds since J2000 in the SP3 product's time scale.
    pub t_rx_j2000_s: f64,
    /// Civil receive label when available. With `None`, the binary value of
    /// `t_rx_j2000_s` is the exact receive instant for transmit-time arithmetic.
    pub receive_epoch: Option<crate::astro::time::ExactEpochQuery>,
    /// GPS second-of-day of the receive epoch (Klobuchar and Galileo NeQuick-G
    /// diurnal argument).
    pub t_rx_second_of_day_s: f64,
    /// Fractional day-of-year of the receive epoch (Niell seasonal argument).
    pub day_of_year: f64,
    /// The correction terms to apply.
    pub corrections: Corrections,
    /// Surface meteorology, read by the Saastamoinen-Niell troposphere model.
    pub met: ModelMet,
    /// The troposphere model `corrections.troposphere` applies.
    pub troposphere_model: TroposphereModel,
    /// GLONASS FDMA channel numbers keyed by slot (PRN), used to resolve the
    /// per-satellite GLONASS carrier for the ionosphere scaling.
    pub glonass_channels: &'a BTreeMap<u8, i8>,
    /// The range/sagnac/frame operation-order selections [`sat_model`] consumes,
    /// resolved from the strategy's recipe.
    pub model: SppModelRecipe,
    /// Which code the pseudoranges are; the group delay applies to single-frequency code.
    pub pseudorange_code: PseudorangeCode,
    /// Pseudorange, metres, that places each listed satellite's transmission epoch, where it
    /// differs from the one the residual is formed from; `None`, or a satellite not listed,
    /// places from the residual's pseudorange. A differential rover's satellites are placed
    /// from its raw code while the residual uses the corrected code, as RTKLIB `rtkpos`
    /// calls `satposs` with the rover's own observations.
    pub placement_pseudoranges_m: Option<&'a BTreeMap<GnssSatelliteId, f64>>,
}

/// GPS seconds of week of the receive epoch, as RTKLIB `time2gpst` forms them from
/// the GPST observation time `rescode` passes to `ionmodel`.
///
/// The receive epoch is the civil receive label when there is one, otherwise the
/// binary `t_rx_j2000_s`, both in the ephemeris time scale. It is carried to GPS
/// time as the epoch nearest it whose second of day is the GPS second of day
/// `t_rx_second_of_day_s` (every SP3 time scale is within a few hours of GPS
/// time). Where that second of day is the receive epoch's own moved by whole
/// seconds, as between UTC, GLONASS, BeiDou or TAI time and GPS time, the epoch
/// moves by those seconds and keeps its fraction. Otherwise it takes the whole
/// and fractional parts of `t_rx_second_of_day_s`. An epoch too far from J2000
/// for whole seconds takes `t_rx_second_of_day_s` as the seconds of week.
pub(crate) fn receive_gps_time_of_week_s(env: &SatModelEnv<'_>) -> f64 {
    receive_epoch_gps_time_of_week_s(
        env.receive_epoch.as_ref(),
        env.t_rx_j2000_s,
        env.t_rx_second_of_day_s,
    )
}

/// [`receive_gps_time_of_week_s`] from the receive-epoch fields themselves.
pub(crate) fn receive_epoch_gps_time_of_week_s(
    receive_epoch: Option<&crate::astro::time::ExactEpochQuery>,
    t_rx_j2000_s: f64,
    t_rx_second_of_day_s: f64,
) -> f64 {
    receive_epoch_gps_epoch(receive_epoch, t_rx_j2000_s, t_rx_second_of_day_s).map_or(
        t_rx_second_of_day_s,
        crate::astro::time::RtklibEpoch::gps_time_of_week,
    )
}

/// The receive epoch carried to GPS time as [`receive_gps_time_of_week_s`] carries it,
/// or `None` where that epoch is too far from J2000 for whole seconds.
fn receive_gps_epoch(env: &SatModelEnv<'_>) -> Option<crate::astro::time::RtklibEpoch> {
    receive_epoch_gps_epoch(
        env.receive_epoch.as_ref(),
        env.t_rx_j2000_s,
        env.t_rx_second_of_day_s,
    )
}

/// [`receive_gps_epoch`] from the receive-epoch fields themselves.
pub(crate) fn receive_epoch_gps_epoch(
    receive_epoch: Option<&crate::astro::time::ExactEpochQuery>,
    t_rx_j2000_s: f64,
    t_rx_second_of_day_s: f64,
) -> Option<crate::astro::time::RtklibEpoch> {
    receive_epoch
        .and_then(crate::astro::time::RtklibEpoch::from_epoch_query)
        .or_else(|| crate::astro::time::RtklibEpoch::from_binary_seconds(t_rx_j2000_s))
        .and_then(|epoch| epoch.at_second_of_day(t_rx_second_of_day_s))
}

/// The NeQuick-G time inputs of a GPS receive epoch: the month of the epoch
/// carried to UTC as RTKLIB `gpst2utc` carries it, and that UTC epoch's second
/// of day over 3600 as the UT hour. `None` where the UTC epoch leaves the
/// whole-second range.
pub(crate) fn nequick_g_month_and_utc_hours(
    gps: crate::astro::time::RtklibEpoch,
) -> Option<(u8, f64)> {
    let utc = gps.gps_to_utc()?;
    Some((utc.month(), utc.second_of_day() / 3600.0))
}

/// The NeQuick-G group delay (m) on `freq_hz` along the ray from the receiver at
/// `receiver` to the satellite at `sat_ecef_m`, its position at transmission in the
/// receive epoch's Earth-fixed frame, both geodetic in the model's frame recipe. The
/// GPS receive epoch is carried to UTC as RTKLIB `gpst2utc` carries it, and NeQuick-G
/// takes the month of that UTC date and its second of day over 3600 as the UT hour.
/// `None` where the receive epoch has no UTC calendar date or NeQuick-G refuses the
/// ray.
fn nequick_g_slant_delay_m(
    env: &SatModelEnv<'_>,
    coeffs: &GalileoNequickCoeffs,
    frame: FrameRecipe,
    receiver: Wgs84Geodetic,
    sat_ecef_m: [f64; 3],
    freq_hz: f64,
) -> Option<f64> {
    let (month, utc_hours) = nequick_g_month_and_utc_hours(receive_gps_epoch(env)?)?;
    let satellite = geodetic_from_ecef(frame, sat_ecef_m);
    let ray = NequickGRayEval {
        month,
        utc_hours,
        station_lon_deg: receiver.lon_rad.to_degrees(),
        station_lat_deg: receiver.lat_rad.to_degrees(),
        station_height_m: receiver.height_m,
        satellite_lon_deg: satellite.lon_rad.to_degrees(),
        satellite_lat_deg: satellite.lat_rad.to_degrees(),
        satellite_height_m: satellite.height_m,
    };
    let arithmetic = env.eph.nequick_g_arithmetic();
    nequick_memo::delay_m(coeffs, &ray, freq_hz, arithmetic)
}

struct RtklibPlacementQueryEntry {
    satellite: GnssSatelliteId,
    selection_epoch: std::rc::Rc<crate::astro::time::ExactEpochQuery>,
    placement_pseudorange_bits: u64,
    clock_epoch: RtklibPlacementClockEpoch,
    transmit_epoch: Option<(u64, std::rc::Rc<crate::astro::time::ExactEpochQuery>)>,
}

struct RtklibPlacementQueryMemo {
    selection_epoch: Option<std::rc::Rc<crate::astro::time::ExactEpochQuery>>,
    entries: std::cell::RefCell<Vec<RtklibPlacementQueryEntry>>,
}

/// The clock epoch RTKLIB `satposs` reads a code's placement clock at, `timeadd` of the
/// flight time `-P / c` to the receive epoch, rounding the fraction of a second.
#[derive(Clone)]
pub(crate) struct RtklibPlacementClockEpoch {
    split: crate::astro::time::RtklibEpoch,
    pub(crate) query: std::rc::Rc<crate::astro::time::ExactEpochQuery>,
}

impl RtklibPlacementClockEpoch {
    pub(crate) fn new(
        epoch: &crate::astro::time::ExactEpochQuery,
        flight_time_s: f64,
    ) -> Option<Self> {
        let split = crate::astro::time::RtklibEpoch::from_epoch_query(epoch)?
            .checked_add_seconds(-flight_time_s)?;
        Some(Self {
            split,
            query: std::rc::Rc::new(split.into_epoch_query()?),
        })
    }

    /// The transmission epoch, `timeadd` of `-clock_s` to the clock epoch.
    pub(crate) fn transmit_epoch(
        &self,
        clock_s: f64,
    ) -> Option<crate::astro::time::ExactEpochQuery> {
        self.split.checked_add_seconds(-clock_s)?.into_epoch_query()
    }
}

impl RtklibPlacementQueryMemo {
    fn new(receive_epoch: Option<&crate::astro::time::ExactEpochQuery>, t_rx_j2000_s: f64) -> Self {
        Self {
            selection_epoch: receive_epoch
                .cloned()
                .or_else(|| ExactEpoch::from_binary_j2000_seconds(t_rx_j2000_s))
                .map(std::rc::Rc::new),
            entries: std::cell::RefCell::new(Vec::new()),
        }
    }

    fn entry_matches(
        entry: &RtklibPlacementQueryEntry,
        satellite: GnssSatelliteId,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        placement_pseudorange_bits: u64,
    ) -> bool {
        entry.satellite == satellite
            && (std::ptr::eq(entry.selection_epoch.as_ref(), selection_epoch)
                || entry.selection_epoch.as_ref() == selection_epoch)
            && entry.placement_pseudorange_bits == placement_pseudorange_bits
    }

    fn clock_epoch(
        &self,
        satellite: GnssSatelliteId,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        placement_pseudorange_bits: u64,
        placement_pseudorange_s: f64,
    ) -> Option<RtklibPlacementClockEpoch> {
        let mut entries = self.entries.borrow_mut();
        if let Some(entry) = entries.iter().find(|entry| {
            Self::entry_matches(
                entry,
                satellite,
                selection_epoch,
                placement_pseudorange_bits,
            )
        }) {
            return Some(entry.clock_epoch.clone());
        }
        let clock_epoch = RtklibPlacementClockEpoch::new(selection_epoch, placement_pseudorange_s)?;
        let entry_selection_epoch = self
            .selection_epoch
            .as_ref()
            .filter(|memo_epoch| std::ptr::eq(memo_epoch.as_ref(), selection_epoch))
            .cloned()
            .unwrap_or_else(|| std::rc::Rc::new(selection_epoch.clone()));
        entries.push(RtklibPlacementQueryEntry {
            satellite,
            selection_epoch: entry_selection_epoch,
            placement_pseudorange_bits,
            clock_epoch: clock_epoch.clone(),
            transmit_epoch: None,
        });
        Some(clock_epoch)
    }

    fn transmit_epoch(
        &self,
        satellite: GnssSatelliteId,
        selection_epoch: &crate::astro::time::ExactEpochQuery,
        placement_pseudorange_bits: u64,
        clock_epoch: &crate::astro::time::ExactEpochQuery,
        placement_clock_bits: u64,
        placement_clock_s: f64,
    ) -> Option<std::rc::Rc<crate::astro::time::ExactEpochQuery>> {
        let mut entries = self.entries.borrow_mut();
        let entry = entries.iter_mut().find(|entry| {
            Self::entry_matches(
                entry,
                satellite,
                selection_epoch,
                placement_pseudorange_bits,
            ) && (std::ptr::eq(entry.clock_epoch.query.as_ref(), clock_epoch)
                || entry.clock_epoch.query.as_ref() == clock_epoch)
        })?;
        if let Some((clock_bits, transmit_epoch)) = &entry.transmit_epoch {
            if *clock_bits == placement_clock_bits {
                return Some(transmit_epoch.clone());
            }
        }
        let transmit_epoch = std::rc::Rc::new(entry.clock_epoch.transmit_epoch(placement_clock_s)?);
        entry.transmit_epoch = Some((placement_clock_bits, transmit_epoch.clone()));
        Some(transmit_epoch)
    }
}

/// Whether RTKLIB `satazel` puts every satellite at the zenith for a receiver at
/// `rx_ecef_m`: it does where the RTKLIB `ecef2pos` height is at or below
/// `-RE_WGS84`, taking azimuth `0` and elevation `pi / 2`, so a solve started from
/// the all-zero initial guess keeps every satellite through the elevation mask on
/// its first pass.
///
/// That height reaches `-RE_WGS84` only at the geocentre itself. Where
/// `|z| < 1e-4 m` the `ecef2pos` loop does not run, `v` stays `RE_WGS84` and the
/// height is `sqrt(x^2 + y^2 + z^2) - RE_WGS84`, which rounds to `-RE_WGS84` only
/// for a distance below half an ulp of `RE_WGS84`, about `4.7e-10 m`. Where
/// `|z| >= 1e-4 m` near the geocentre the loop runs to `sin(lat) = +-1`,
/// `v = RE_WGS84 / sqrt(1 - e2)` and `|z| = |z_0| + v e2`, a height of about
/// `|z_0| - b`, near `-6_356_752 m`. Any position more than 1 m from the geocentre
/// is therefore outside, and within 1 m the `ecef2pos` arithmetic is run as
/// written.
pub(crate) fn rtklib_sees_every_satellite_overhead(rx_ecef_m: [f64; 3]) -> bool {
    let r2 = rx_ecef_m[0] * rx_ecef_m[0] + rx_ecef_m[1] * rx_ecef_m[1];
    if r2 + rx_ecef_m[2] * rx_ecef_m[2] > 1.0 {
        return false;
    }
    // RTKLIB `ecef2pos`, height only, in its operation order.
    let e2 = WGS84_F * (2.0 - WGS84_F);
    let mut z = rx_ecef_m[2];
    let mut zk = 0.0_f64;
    let mut v = WGS84_A_M;
    while (z - zk).abs() >= 1.0e-4 {
        zk = z;
        let sinp = z / (r2 + z * z).sqrt();
        v = WGS84_A_M / (1.0 - e2 * sinp * sinp).sqrt();
        z = rx_ecef_m[2] + v * e2 * sinp;
    }
    let height_m = (r2 + z * z).sqrt() - v;
    // RTKLIB `satazel` computes the angles only where `pos[2] > -RE_WGS84`, which
    // a NaN height fails as well.
    height_m.is_nan() || height_m <= -WGS84_A_M
}

/// Build the per-satellite predicted pseudorange using the operation order
/// selected by the recipe on [`SatModelEnv::model`].
///
/// The three model stages are read from the recipe rather than hard-coded:
/// - **range** (`env.model.range`): the transmission epoch.
///   [`RangeRecipe::RtklibSatpossPseudorange`] (the SPP reference) places it from
///   the measured pseudorange as RTKLIB `satposs` does, with no iteration.
///   [`RangeRecipe::CanonicalLightTimeClosedFormSagnac`] (the canonical strategy)
///   iterates the geometric light time to convergence from the reception epoch
///   corrected by the state's receiver clock (the IERS-rigorous op-order).
///   [`RangeRecipe::SppMeasuredPseudorangeFixedIter`] is the geometric light time
///   from the receiver's time tag that the external references were computed
///   with, which only their replay selects. The observable rounded-microsecond and
///   RTK provided-transmit recipes are other strategies' range models and never
///   reach here.
/// - **sagnac** (`env.model.sagnac`): RTKLIB's first-order scalar Sagnac term (the
///   reference), or the closed-form Z-rotation and the pre/post-rotation geometric
///   range, route through [`crate::estimation::substrate::range`] under the
///   selected recipe.
/// - **frame** (`env.model.frame`): the receiver geodetic conversion and the
///   geodetic ENU azimuth/elevation route through
///   [`crate::estimation::substrate::frames`] under the selected recipe (the SPP
///   reference selects [`FrameRecipe::SppSkyfieldAuThreeIter`], the Skyfield AU
///   three-iteration solve).
///
/// The raw residual ([`residual_unweighted_placed`], `P_meas - P_hat`) the trust-region
/// finite-difference solver differences carries no design rows of its own; the
/// substrate [`crate::estimation::substrate::rows`] `ResidualRow` assembly serves
/// the RTK/PPP normal-equation stacks.
///
/// Returns `None` if the ephemeris source has no usable position/clock for the
/// satellite at the transmit epoch.
#[cfg(test)]
pub(crate) fn sat_model(
    env: &SatModelEnv,
    sat: GnssSatelliteId,
    rx_ecef_m: [f64; 3],
    b_m: f64,
    p_meas_m: f64,
    ionosphere: SppIonosphere<'_>,
) -> Option<SatModel> {
    sat_model_checked(env, sat, rx_ecef_m, b_m, p_meas_m, ionosphere).ok()
}

/// Why [`sat_model_checked`] gives no model for a satellite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SatModelGap {
    /// The source withholds the satellite's state at the epoch the model reads it
    /// because an SSR correction there is larger than RTKLIB `satpos_ssr` applies
    /// ([`crate::ssr::SsrCorrectionSource::correction_size_refusal`]).
    SsrCorrectionExceedsLimit(crate::ssr::SsrCorrectionSize),
    /// The selected broadcast ephemeris lacks a group-delay correction for the
    /// configured code.
    MissingGroupDelay,
    /// Any other gap: no state or clock, a code that places no transmission epoch, no
    /// relativistic term for a product clock, or no augmentation-grid delay.
    Other,
}

fn missing_group_delay_error() -> SppError {
    SppError::InvalidInput {
        field: "broadcast group delay for the selected code",
        kind: SppInputErrorKind::Missing,
    }
}

/// The gap for a state the source gave none for at `t_j2000_s`, the record selected at
/// `selection_j2000_s`.
fn state_gap(
    env: &SatModelEnv,
    sat: GnssSatelliteId,
    t_j2000_s: f64,
    selection_j2000_s: f64,
) -> SatModelGap {
    env.eph
        .ssr_correction_source()
        .and_then(|ssr| ssr.correction_size_refusal(sat, t_j2000_s, selection_j2000_s))
        .map_or(SatModelGap::Other, SatModelGap::SsrCorrectionExceedsLimit)
}

fn state_gap_at_epoch_query(
    env: &SatModelEnv,
    sat: GnssSatelliteId,
    epoch: &crate::astro::time::ExactEpochQuery,
    selection_epoch: &crate::astro::time::ExactEpochQuery,
) -> SatModelGap {
    env.eph
        .ssr_correction_source()
        .and_then(|ssr| ssr.correction_size_refusal_at_epoch_query(sat, epoch, selection_epoch))
        .map_or(SatModelGap::Other, SatModelGap::SsrCorrectionExceedsLimit)
}

/// [`sat_model`] with the reason it gives no model: the size of the SSR corrections for
/// which the source refuses the state it reads, asked at the same epoch and record
/// selection as the state, or [`SatModelGap::Other`].
pub(crate) fn sat_model_checked(
    env: &SatModelEnv,
    sat: GnssSatelliteId,
    rx_ecef_m: [f64; 3],
    b_m: f64,
    p_meas_m: f64,
    ionosphere: SppIonosphere<'_>,
) -> Result<SatModel, SatModelGap> {
    sat_model_checked_with_query_memo(env, sat, rx_ecef_m, b_m, p_meas_m, ionosphere, None)
}

fn sat_model_checked_with_query_memo(
    env: &SatModelEnv,
    sat: GnssSatelliteId,
    rx_ecef_m: [f64; 3],
    b_m: f64,
    p_meas_m: f64,
    ionosphere: SppIonosphere<'_>,
    query_memo: Option<&RtklibPlacementQueryMemo>,
) -> Result<SatModel, SatModelGap> {
    sat_model_checked_with_memos(
        env, sat, rx_ecef_m, b_m, p_meas_m, ionosphere, query_memo, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn sat_model_checked_with_memos(
    env: &SatModelEnv,
    sat: GnssSatelliteId,
    rx_ecef_m: [f64; 3],
    b_m: f64,
    p_meas_m: f64,
    ionosphere: SppIonosphere<'_>,
    query_memo: Option<&RtklibPlacementQueryMemo>,
    receiver_frame_memo: Option<&ReceiverFrameMemo>,
) -> Result<SatModel, SatModelGap> {
    let sagnac = env.model.sagnac;
    let frame = env.model.frame;
    let owned_selection_epoch;
    let selection_epoch = if matches!(env.model.range, RangeRecipe::RtklibSatpossPseudorange) {
        if let Some(query_memo) = query_memo {
            query_memo
                .selection_epoch
                .as_deref()
                .ok_or(SatModelGap::Other)?
        } else {
            owned_selection_epoch = env
                .receive_epoch
                .clone()
                .or_else(|| ExactEpoch::from_binary_j2000_seconds(env.t_rx_j2000_s))
                .ok_or(SatModelGap::Other)?;
            &owned_selection_epoch
        }
    } else {
        owned_selection_epoch = env
            .receive_epoch
            .clone()
            .or_else(|| ExactEpoch::from_binary_j2000_seconds(env.t_rx_j2000_s))
            .ok_or(SatModelGap::Other)?;
        &owned_selection_epoch
    };

    // Transmission epoch, selected by the range recipe.
    // `_t_tx` is read only by the test-build trace fields below.
    let (
        sat_pos,
        dt_sat,
        tau,
        group_delay,
        group_delay_resolved,
        t_state,
        _t_tx,
        ephemeris_variance,
        relativity_epoch,
    ) = match env.model.range {
        RangeRecipe::RtklibSatpossPseudorange => {
            // RTKLIB `satposs`: the clock read at `t_rx - P / c` (`ephclk`) places the
            // transmission epoch `t_rx - P / c - dts`, and the state is read there. No
            // light-time iteration: the pseudorange carries the flight time and the
            // receiver clock offset, so the epoch does not depend on the receiver state
            // and every evaluation of a solve reads the same two epochs. RTKLIB reads a
            // zero pseudorange as none and places no satellite for it.
            let p_place_m = env
                .placement_pseudoranges_m
                .and_then(|placement| placement.get(&sat).copied())
                .unwrap_or(p_meas_m);
            if !p_place_m.is_finite() || p_place_m <= 0.0 {
                return Err(SatModelGap::Other);
            }
            let placement_pseudorange_bits = p_place_m.to_bits();
            let clock_epoch = if let Some(query_memo) = query_memo {
                query_memo.clock_epoch(
                    sat,
                    selection_epoch,
                    placement_pseudorange_bits,
                    p_place_m / C_M_S,
                )
            } else {
                RtklibPlacementClockEpoch::new(selection_epoch, p_place_m / C_M_S)
            }
            .ok_or(SatModelGap::Other)?;
            let placement_clock_s = match env
                .eph
                .try_transmit_epoch_clock_for_code_at_epoch_query(
                    sat,
                    &clock_epoch.query,
                    selection_epoch,
                    env.pseudorange_code,
                ) {
                Ok(Some(clock)) => clock.value,
                Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
                    return Err(SatModelGap::MissingGroupDelay);
                }
                Ok(None) | Err(_) => return Err(SatModelGap::Other),
            };
            let t_tx_query = if let Some(query_memo) = query_memo {
                query_memo.transmit_epoch(
                    sat,
                    selection_epoch,
                    placement_pseudorange_bits,
                    &clock_epoch.query,
                    placement_clock_s.to_bits(),
                    placement_clock_s,
                )
            } else {
                clock_epoch
                    .transmit_epoch(placement_clock_s)
                    .map(std::rc::Rc::new)
            }
            .ok_or(SatModelGap::Other)?;
            let t_tx = t_tx_query.as_ref();
            let (pos, clk, gd) = match env
                .eph
                .try_position_clock_code_delay_selected_at_epoch_query(
                    sat,
                    t_tx,
                    selection_epoch,
                    env.pseudorange_code,
                ) {
                Ok(Some(state)) => state.value,
                Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
                    return Err(SatModelGap::MissingGroupDelay);
                }
                Ok(None) | Err(_) => {
                    return Err(state_gap_at_epoch_query(env, sat, t_tx, selection_epoch));
                }
            };
            let t_tx_j2000_s = t_tx.j2000_seconds();
            let ephemeris_variance = env.eph.ephemeris_variance_for_code_at_epoch_query(
                sat,
                t_tx,
                selection_epoch,
                env.pseudorange_code,
            );
            // The flight time a closed-form rotation turns the satellite through, when a
            // recipe pairs one with this placement: the geometric range over `c`. RTKLIB
            // `geodist` rotates nothing and takes the first-order Sagnac term instead.
            let tau =
                geometric_range(SagnacRecipe::Off, pos, rx_ecef_m, OMEGA_E_DOT_RAD_S, C_M_S)
                    / C_M_S;
            (
                pos,
                clk,
                tau,
                gd,
                true,
                t_tx_j2000_s,
                t_tx_j2000_s,
                Some(ephemeris_variance),
                Some(t_tx_query),
            )
        }
        RangeRecipe::SppMeasuredPseudorangeFixedIter => {
            // Geometric light time from the receiver's time tag: fixed iteration count,
            // no inner convergence test; seed tau from the measured pseudorange. The
            // external SPP references were computed this way; it misses the receiver
            // clock offset.
            let mut tau = p_meas_m / C_M_S;
            let mut t_tx = env.t_rx_j2000_s - tau;
            let mut sat_pos = [0.0f64; 3];
            let mut dt_sat = 0.0f64;
            let mut group_delay = None;
            let mut t_state = t_tx;
            for _ in 0..TRANSMIT_TIME_ITERATIONS {
                let (pos, clk, gd) = match env.eph.try_position_clock_code_delay_at_j2000_s(
                    sat,
                    t_tx,
                    env.pseudorange_code,
                ) {
                    Ok(Some(state)) => state.value,
                    Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
                        return Err(SatModelGap::MissingGroupDelay);
                    }
                    Ok(None) | Err(_) => return Err(state_gap(env, sat, t_tx, t_tx)),
                };
                sat_pos = pos;
                dt_sat = clk;
                group_delay = gd;
                t_state = t_tx;
                // Pre-rotation geometric range through the shared substrate (the
                // closed-form recipe = plain `norm3(sub3(sat, recv))`).
                let rho0 = geometric_range(sagnac, sat_pos, rx_ecef_m, OMEGA_E_DOT_RAD_S, C_M_S);
                tau = rho0 / C_M_S;
                t_tx = env.t_rx_j2000_s - tau;
            }
            (
                sat_pos,
                dt_sat,
                tau,
                group_delay,
                true,
                t_state,
                t_tx,
                None,
                None,
            )
        }
        RangeRecipe::CanonicalLightTimeClosedFormSagnac => {
            // Full iterative light-time (the IERS-rigorous op-order): iterate the
            // transmit epoch until the signal travel time stops changing, rather
            // than a fixed truncation. The reception epoch is the receiver's time tag
            // less the receiver clock offset of the state, `b / c`, so the fixed point
            // `t_tx = (t_rx - b / c) - rho(t_tx) / c` is the true transmission epoch;
            // the receiver's time tag alone would move each satellite by `v · b / c`.
            // Seeded, like the reference, from the measured pseudorange; the range is
            // the closed-form Sagnac range (never a first-order scalar Sagnac). The
            // satellite clock's relativistic periodic term is applied once, after the
            // iteration: a broadcast clock carries it (`F*e*sqrt(A)*sin(E)`), and a
            // precise product clock takes the `peph2pos` term the source returns.
            let t_rx_true = env.t_rx_j2000_s - b_m / C_M_S;
            let mut tau = p_meas_m / C_M_S;
            let mut t_tx = env.t_rx_j2000_s - tau;
            let mut sat_pos = [0.0f64; 3];
            let mut dt_sat = 0.0f64;
            let mut group_delay = None;
            let mut t_state = t_tx;
            let mut prev_tau = f64::INFINITY;
            for _ in 0..CANONICAL_LIGHT_TIME_MAX_ITERS {
                let (pos, clk, gd) = match env.eph.try_position_clock_code_delay_at_j2000_s(
                    sat,
                    t_tx,
                    env.pseudorange_code,
                ) {
                    Ok(Some(state)) => state.value,
                    Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
                        return Err(SatModelGap::MissingGroupDelay);
                    }
                    Ok(None) | Err(_) => return Err(state_gap(env, sat, t_tx, t_tx)),
                };
                sat_pos = pos;
                dt_sat = clk;
                group_delay = gd;
                t_state = t_tx;
                let rho0 = geometric_range(sagnac, sat_pos, rx_ecef_m, OMEGA_E_DOT_RAD_S, C_M_S);
                tau = rho0 / C_M_S;
                t_tx = t_rx_true - tau;
                if (tau - prev_tau).abs() <= CANONICAL_LIGHT_TIME_TOL_S {
                    break;
                }
                prev_tau = tau;
            }
            (
                sat_pos,
                dt_sat,
                tau,
                group_delay,
                true,
                t_state,
                t_tx,
                None,
                None,
            )
        }
        RangeRecipe::ObservableRoundedMicrosecondFixedIter
        | RangeRecipe::RtkProvidedTxFirstOrderSagnac => unreachable!(
            "the SPP measurement model runs only the RTKLIB placement or a geometric light-time recipe"
        ),
    };

    // Single-frequency group delay. The source's clock is the one RTKLIB `satposs`
    // returns, without TGD or BGD; RTKLIB `pntpos` applies the delay to the
    // single-frequency pseudorange (`prange`: `P1 - TGD`). It is taken here from the
    // clock, for the record the clock came from, as the final transmit-time step returns
    // it: `(poly + rel) - TGD`, which is the broadcast `dt_clock_total_s` bit for bit.
    // Relativistic clock term for a product clock that leaves it to the user (SP3 and
    // RINEX CLK), as RTKLIB `peph2pos` applies it for positioning: `dts - 2 r·v / c²`,
    // at the epoch the clock came from. A broadcast, SSR- or SBAS-corrected clock carries
    // its own term and the source returns none. The source is handed the position it
    // returned at that epoch, so a precise source interpolates only the position 1 ms
    // later.
    let relativity = match relativity_epoch.as_ref() {
        Some(epoch) => env
            .eph
            .clock_relativity_for_state_at_epoch_query(sat, epoch, sat_pos),
        None => env.eph.clock_relativity_for_state_s(sat, t_state, sat_pos),
    };
    let dt_sat = match relativity {
        ClockRelativity::NotApplicable => dt_sat,
        ClockRelativity::Term(relativity_s) => dt_sat + relativity_s,
        ClockRelativity::Unavailable => return Err(SatModelGap::Other),
    };

    let group_delay = if group_delay_resolved {
        group_delay
    } else {
        match env.eph.try_spp_group_delay_for_state_s(
            sat,
            t_state,
            relativity_epoch.as_deref(),
            selection_epoch,
            env.pseudorange_code,
            group_delay,
        ) {
            Ok(delay) => delay,
            Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
                return Err(SatModelGap::MissingGroupDelay);
            }
            Err(_) => return Err(SatModelGap::Other),
        }
    };
    if group_delay.is_some_and(f64::is_nan) {
        return Err(SatModelGap::MissingGroupDelay);
    }
    let dt_sat = match group_delay {
        Some(group_delay_s) => dt_sat - group_delay_s,
        None => dt_sat,
    };

    // Sagnac / Earth-rotation correction, selected by recipe: the closed-form rotation
    // over the flight time turns the satellite into the reception-epoch frame, and
    // RTKLIB's first-order term leaves it in the transmission-epoch frame.
    let sat_rot = rotate_transmit_satellite(sagnac, sat_pos, tau, OMEGA_E_DOT_RAD_S);

    // Geometric range and unit line of sight: RTKLIB `geodist` under the first-order
    // term (the norm summed `z² + y² + x²`, as `norm` and `dot` sum, and the line of
    // sight divided by that norm before the Sagnac term is added), the Euclidean range
    // from the rotated position otherwise.
    let (rho, line_of_sight) = match sagnac {
        SagnacRecipe::RtklibFirstOrderScalar => {
            let (range, [e_x, e_y, e_z]) = rtklib_range_and_los(rx_ecef_m, sat_rot);
            (range, LineOfSight::new(e_x, e_y, e_z))
        }
        SagnacRecipe::ClosedFormZRotation | SagnacRecipe::Off => (
            geometric_range(sagnac, sat_rot, rx_ecef_m, OMEGA_E_DOT_RAD_S, C_M_S),
            euclidean_line_of_sight(sat_rot, rx_ecef_m),
        ),
    };

    // Geometry for corrections: az/el from rx and that satellite position, as RTKLIB
    // `satazel` takes it from the `geodist` line of sight, through the
    // recipe-selected frame substrate. A receiver RTKLIB places at or below the
    // geocentre sees every satellite overhead (`satazel`).
    let mut g = if let Some(receiver_frame_memo) = receiver_frame_memo {
        receiver_frame_memo.az_el(frame, rx_ecef_m, sat_rot)
    } else {
        az_el_from_ecef(frame, rx_ecef_m, sat_rot)
    };
    if rtklib_sees_every_satellite_overhead(rx_ecef_m) {
        g.az_rad = 0.0;
        g.el_rad = PI / 2.0;
    }

    let mut iono_m = 0.0;
    let mut tropo_m = 0.0;
    // The carrier the ionosphere delay and its variance are scaled to. A used satellite
    // always has a resolvable carrier when the correction is applied: selection
    // excludes, from an ionosphere-corrected solve, any satellite that does not,
    // GLONASS included via its FDMA channel. Selection evaluates such a satellite with
    // the L1 fallback only to classify it and then discards that model, so no solved
    // measurement uses the fallback.
    let freq_hz = if sat.system == GnssSystem::BeiDou {
        env.eph.beidou_spp_carrier_hz()
    } else {
        spp_iono_frequency_hz(sat, env.glonass_channels).unwrap_or(F_L1_HZ)
    };
    // RTKLIB evaluates no broadcast ionosphere delay for a receiver more than 1 km
    // below the ellipsoid or a satellite at or below its horizon (`ionmodel`), and
    // no augmentation-grid delay more than 100 m below it or at or below the
    // horizon (`sbsioncorr`); the delay there is zero. The troposphere model gates
    // the same way itself.
    let ionosphere_gated = match ionosphere {
        SppIonosphere::SbasGrid(_) => g.geodetic.height_m < -100.0 || g.el_rad <= 0.0,
        _ => g.geodetic.height_m < -1.0e3 || g.el_rad <= 0.0,
    };
    // The delay of a broadcast Klobuchar set on the carrier the set is for, with that
    // carrier. The variance is formed from it before both are carried to the
    // satellite's carrier.
    let mut klobuchar_reference = None;
    let mut grid_variance_m2 = None;
    if env.corrections.ionosphere && !ionosphere_gated {
        // The GLONASS per-satellite carrier makes the Klobuchar delay scale by
        // `(f_L1 / f_k)^2`, exactly as RTKLIB-demo5 does.
        iono_m = match ionosphere {
            SppIonosphere::NequickG(coeffs) => {
                nequick_g_slant_delay_m(env, &coeffs, frame, g.geodetic, sat_rot, freq_hz)
                    .ok_or(SatModelGap::Other)?
            }
            SppIonosphere::SbasGrid(grid) => {
                let (delay_m, variance_m2) = grid
                    .slant_delay_and_variance(
                        g.geodetic,
                        g.el_rad,
                        g.az_rad,
                        freq_hz,
                        env.t_rx_j2000_s,
                    )
                    .ok_or(SatModelGap::Other)?;
                grid_variance_m2 = Some(variance_m2);
                delay_m
            }
            // RTKLIB `ionmodel`, or the BeiDou model for its set, at the receiver's
            // geodetic position and the radian look angles, at the GPS seconds of week
            // of the receive epoch, on the carrier the set is for, carried to the
            // satellite's by `(f_set / f)²`, as `rescode` carries it from L1.
            _ => {
                let (reference_m, reference_hz) = ionosphere
                    .klobuchar_delay_m(
                        g.geodetic,
                        g.az_rad,
                        g.el_rad,
                        receive_gps_time_of_week_s(env),
                    )
                    .ok_or(SatModelGap::Other)?;
                klobuchar_reference = Some((reference_m, reference_hz));
                let ratio = reference_hz / freq_hz;
                reference_m * (ratio * ratio)
            }
        };
    }
    if env.corrections.troposphere {
        tropo_m = match env.troposphere_model {
            TroposphereModel::Rtklib => {
                rtklib_tropmodel_m(g.el_rad, g.geodetic, RTKLIB_TROPOSPHERE_RELATIVE_HUMIDITY)
            }
            TroposphereModel::SaastamoinenNiell
                if env.model.limited_troposphere_heights
                    && !(-100.0..=10_000.0).contains(&g.geodetic.height_m) =>
            {
                0.0
            }
            TroposphereModel::SaastamoinenNiell => {
                saastamoinen_niell_m(g.el_rad, g.geodetic, env.met, env.day_of_year)
            }
        };
    }

    let iono_variance_m2 = ionosphere_variance_m2(
        env,
        ionosphere,
        ionosphere_gated,
        klobuchar_reference.unwrap_or((iono_m, freq_hz)),
        grid_variance_m2,
        freq_hz,
    )
    .ok_or(SatModelGap::Other)?;

    // Predicted pseudorange, left-to-right; c*dt_sat is a single multiply.
    let p_hat = rho + b_m - C_M_S * dt_sat + iono_m + tropo_m;

    let ephemeris_variance_m2 = match ephemeris_variance {
        Some(variance_m2) => variance_m2,
        None => {
            let state_epoch =
                ExactEpoch::from_binary_j2000_seconds(t_state).ok_or(SatModelGap::Other)?;
            env.eph.ephemeris_variance_for_code_at_epoch_query(
                sat,
                &state_epoch,
                &state_epoch,
                env.pseudorange_code,
            )
        }
    };

    Ok(SatModel {
        sat_rot_ecef_m: sat_rot,
        line_of_sight,
        el_rad: g.el_rad,
        p_hat_m: p_hat,
        dt_sat_s: dt_sat,
        rho_m: rho,
        iono_m,
        tropo_m,
        iono_variance_m2,
        ephemeris_variance_m2,
        #[cfg(all(test, sidereon_repo_tests))]
        az_rad: g.az_rad,
        #[cfg(all(test, sidereon_repo_tests))]
        tau_s: tau,
        // The RTKLIB placement's transmission epoch, or a light-time loop's final
        // `t_tx = t_rx - tau` (the geometric reference) or `t_rx - b / c - tau` (canonical).
        #[cfg(all(test, sidereon_repo_tests))]
        t_tx_j2000_s: _t_tx,
        #[cfg(all(test, sidereon_repo_tests))]
        sat_ecef_m: sat_pos,
        #[cfg(all(test, sidereon_repo_tests))]
        theta_rad: OMEGA_E_DOT_RAD_S * tau,
        #[cfg(all(test, sidereon_repo_tests))]
        clock_epoch_j2000_s: t_state,
    })
}

/// Variance (m²) of the ionosphere delay a satellite model took, as RTKLIB
/// `ionocorr` states it and `rescode` scales it to the satellite's carrier `freq_hz`:
///
/// - the broadcast Klobuchar correction: the square of
///   [`BROADCAST_IONOSPHERE_ERROR_FACTOR`] times its delay `iono_m` on the carrier
///   `reference_hz` of its set, times `((f_set / f)²)²`, `0` where the model gives no
///   delay (a receiver more than 1 km below the ellipsoid, a satellite at or below its
///   horizon);
/// - the NeQuick-G correction: the square of [`BROADCAST_IONOSPHERE_ERROR_FACTOR`]
///   times its delay `iono_m` on the carrier, `0` where it gives none;
/// - the correction applied from an augmentation grid: `grid_variance_m2`, its slant variance
///   ([`SbasIonoGrid::slant_variance_m2`], by the grid's
///   [`crate::sbas::SbasIonoVarianceModel`]),
///   which the caller forms with the delay; where the grid yields no valid one, the
///   satellite is rejected as [`RejectionReason::SbasIonoUncovered`];
/// - no correction, on a single-frequency code: [`UNCORRECTED_IONOSPHERE_ERROR_M`]
///   squared, scaled from L1 to the carrier by `(f_L1 / f)⁴`;
/// - no correction, on the ionosphere-free code: `0`, as `ionocorr` gives for
///   `IONOOPT_IFLC`.
fn ionosphere_variance_m2(
    env: &SatModelEnv,
    ionosphere: SppIonosphere<'_>,
    gated: bool,
    (iono_m, reference_hz): (f64, f64),
    grid_variance_m2: Option<f64>,
    freq_hz: f64,
) -> Option<f64> {
    if env.corrections.ionosphere {
        if gated {
            return Some(0.0);
        }
        return match ionosphere {
            SppIonosphere::NequickG(_) => {
                let std_m = iono_m * BROADCAST_IONOSPHERE_ERROR_FACTOR;
                Some(std_m * std_m)
            }
            SppIonosphere::SbasGrid(_) => grid_variance_m2,
            _ => {
                let std_m = iono_m * BROADCAST_IONOSPHERE_ERROR_FACTOR;
                let ratio = reference_hz / freq_hz;
                let ratio_squared = ratio * ratio;
                Some(std_m * std_m * (ratio_squared * ratio_squared))
            }
        };
    }
    Some(match env.pseudorange_code {
        PseudorangeCode::IonosphereFree => 0.0,
        PseudorangeCode::SingleFrequency => {
            let ratio = F_L1_HZ / freq_hz;
            UNCORRECTED_IONOSPHERE_ERROR_M
                * UNCORRECTED_IONOSPHERE_ERROR_M
                * ((ratio * ratio) * (ratio * ratio))
        }
    })
}

/// RTKLIB `varerr` with the `prcopt_default` options, m²: the code error of a satellite
/// of `system` at elevation `el_rad`,
/// `EFACT² · eratio² · (err[1]² + err[2]² / sin(el))`, with `el` no lower than
/// [`ERROR_MODEL_MIN_ELEVATION_RAD`], `eratio = `[`CODE_PHASE_ERROR_RATIO`],
/// `err[1] = `[`PHASE_ERROR_BASE_M`], `err[2] = `[`PHASE_ERROR_ELEVATION_M`], and the
/// system error factor `EFACT` 1.5 for GLONASS and NavIC, 3 for SBAS and 1 otherwise
/// (RTKLIB's switch has no Galileo case, so Galileo takes the GPS factor, 1). The
/// ionosphere-free code takes it three times over (`varr *= 3²`). The signal-strength
/// and receiver-noise terms of `varerr` are off by default and are not formed.
pub(crate) fn code_error_variance_m2(
    system: GnssSystem,
    el_rad: f64,
    code: PseudorangeCode,
) -> f64 {
    let fact = match system {
        GnssSystem::Glonass | GnssSystem::Navic => 1.5,
        GnssSystem::Sbas => 3.0,
        GnssSystem::Gps | GnssSystem::Galileo | GnssSystem::BeiDou | GnssSystem::Qzss => 1.0,
    };
    let el = if el_rad < ERROR_MODEL_MIN_ELEVATION_RAD {
        ERROR_MODEL_MIN_ELEVATION_RAD
    } else {
        el_rad
    };
    let mut varr = PHASE_ERROR_BASE_M * PHASE_ERROR_BASE_M
        + PHASE_ERROR_ELEVATION_M * PHASE_ERROR_ELEVATION_M / libm::sin(el);
    varr *= CODE_PHASE_ERROR_RATIO * CODE_PHASE_ERROR_RATIO;
    if code == PseudorangeCode::IonosphereFree {
        varr *= 3.0 * 3.0;
    }
    fact * fact * varr
}

/// Variance (m²) of a satellite's pseudorange as RTKLIB `rescode` forms it, the weight
/// a single-point solve gives the satellite being its inverse:
/// `vare + vmeas + vion + vtrp + varerr`, in that order, with
///
/// - `vare` the ephemeris variance of the satellite's state
///   ([`EphemerisSource::ephemeris_variance_m2`]);
/// - `vmeas` [`CODE_BIAS_ERROR_M`] squared for a single-frequency code, `0` for the
///   ionosphere-free code (`prange`);
/// - `vion` the ionosphere variance of the model ([`SatModel::iono_variance_m2`]);
/// - `vtrp` `(`[`TROPOSPHERE_MODEL_ERROR_M`]` / (sin(el) + 0.1))²` with the troposphere
///   corrected, [`UNCORRECTED_TROPOSPHERE_ERROR_M`] squared without (`tropcorr`);
/// - `varerr` the code error ([`code_error_variance_m2`]).
pub(crate) fn pseudorange_variance_m2(
    sat: GnssSatelliteId,
    model: &SatModel,
    ephemeris_variance_m2: f64,
    corrections: Corrections,
    code: PseudorangeCode,
) -> f64 {
    let code_bias_m2 = match code {
        PseudorangeCode::SingleFrequency => CODE_BIAS_ERROR_M * CODE_BIAS_ERROR_M,
        PseudorangeCode::IonosphereFree => 0.0,
    };
    let troposphere_m2 = if corrections.troposphere {
        let std_m = TROPOSPHERE_MODEL_ERROR_M / (libm::sin(model.el_rad) + 0.1);
        std_m * std_m
    } else {
        UNCORRECTED_TROPOSPHERE_ERROR_M * UNCORRECTED_TROPOSPHERE_ERROR_M
    };
    ephemeris_variance_m2
        + code_bias_m2
        + model.iono_variance_m2
        + troposphere_m2
        + code_error_variance_m2(sat.system, model.el_rad, code)
}

/// The satellite selection at one receiver state, as RTKLIB `rescode` makes it:
/// used satellites (ascending id), rejected satellites with reason, and for each
/// used satellite its weight, line of sight and residual at that state.
pub(crate) struct Selection {
    pub used: Vec<GnssSatelliteId>,
    pub rejected: Vec<RejectedSat>,
    /// `weight` per used satellite, index-aligned to `used`: the inverse of the
    /// pseudorange variance ([`pseudorange_variance_m2`]) at the state the selection was
    /// made at.
    pub weights: Vec<f64>,
    /// The pseudorange variance ([`pseudorange_variance_m2`]) per used satellite,
    /// index-aligned to `used`, square metres: the value `weights` inverts, kept
    /// as computed.
    pub variances_m2: Vec<f64>,
    /// Unit line of sight from the receiver to the satellite position the range
    /// is formed from, per used satellite, index-aligned to `used`.
    pub lines_of_sight: Vec<LineOfSight>,
    /// `P_meas - P_hat` per used satellite, index-aligned to `used`, each with the
    /// clock of its own system.
    pub residuals_m: Vec<f64>,
}

/// The clock a satellite's residual takes: SBAS ranges on the GPS clock, and QZSS
/// ranges on the GPS clock unless `qzss_clock` gives QZSS its own.
pub(crate) const fn clock_system(system: GnssSystem, qzss_clock: QzssClock) -> GnssSystem {
    match (system, qzss_clock) {
        (GnssSystem::Sbas, _) | (GnssSystem::Qzss, QzssClock::Gps) => GnssSystem::Gps,
        (system, _) => system,
    }
}

/// The selection at the receiver state `rx_ecef_m` with the clock `clock_m` gives
/// each system, the satellites of `placement` placed from its pseudoranges
/// ([`SatModelEnv::placement_pseudoranges_m`]).
///
/// Reasons are tested in RTKLIB `rescode` order and the first that applies is
/// reported: no ephemeris, the elevation mask, augmentation-grid coverage, then
/// the carrier the ionosphere delay is scaled to. Returns an error when a
/// selected broadcast ephemeris lacks a group-delay correction for the
/// configured code.
pub(crate) fn select_at(
    eph: &dyn EphemerisSource,
    inputs: &Prepared<'_>,
    model: SppModelRecipe,
    placement: Option<&BTreeMap<GnssSatelliteId, f64>>,
    rx_ecef_m: [f64; 3],
    clock_m: &dyn Fn(GnssSystem) -> f64,
) -> Result<Selection, SppError> {
    select_at_with_epoch(eph, inputs, model, placement, rx_ecef_m, clock_m, None)
}

fn select_at_with_epoch(
    eph: &dyn EphemerisSource,
    inputs: &Prepared<'_>,
    model: SppModelRecipe,
    placement: Option<&BTreeMap<GnssSatelliteId, f64>>,
    rx_ecef_m: [f64; 3],
    clock_m: &dyn Fn(GnssSystem) -> f64,
    receive_epoch: Option<crate::astro::time::ExactEpochQuery>,
) -> Result<Selection, SppError> {
    select_at_with_query_memo(
        eph,
        inputs,
        model,
        placement,
        rx_ecef_m,
        clock_m,
        receive_epoch,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn select_at_with_query_memo(
    eph: &dyn EphemerisSource,
    inputs: &Prepared<'_>,
    model: SppModelRecipe,
    placement: Option<&BTreeMap<GnssSatelliteId, f64>>,
    rx_ecef_m: [f64; 3],
    clock_m: &dyn Fn(GnssSystem) -> f64,
    receive_epoch: Option<crate::astro::time::ExactEpochQuery>,
    query_memo: Option<&RtklibPlacementQueryMemo>,
) -> Result<Selection, SppError> {
    // Satellite, rejection rank, then raw pseudorange bits; never input order.
    let mut obs: Vec<&Observation> = inputs.observations.iter().collect();
    obs.sort_by_key(|o| observation_order(o));

    let mut used = Vec::new();
    let mut rejected = Vec::new();
    let mut weights = Vec::new();
    let mut variances_m2 = Vec::new();
    let mut lines_of_sight = Vec::new();
    let mut residuals_m = Vec::new();

    let env = SatModelEnv {
        eph,
        t_rx_j2000_s: inputs.t_rx_j2000_s,
        receive_epoch,
        t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
        day_of_year: inputs.day_of_year,
        corrections: inputs.corrections,
        met: inputs.met.for_solve(),
        troposphere_model: inputs.troposphere_model,
        glonass_channels: &inputs.glonass_channels,
        model,
        pseudorange_code: inputs.pseudorange_code,
        placement_pseudoranges_m: placement,
    };
    let receiver_frame_memo = ReceiverFrameMemo::new();
    for ob in obs {
        let sat = ob.satellite_id;
        if !ob.pseudorange_m.is_finite() {
            rejected.push(RejectedSat {
                satellite_id: sat,
                reason: RejectionReason::NonFinitePseudorange,
            });
            continue;
        }
        if ob.pseudorange_m <= 0.0 {
            rejected.push(RejectedSat {
                satellite_id: sat,
                reason: RejectionReason::NonPositivePseudorange,
            });
            continue;
        }
        let b = clock_m(clock_system(sat.system, inputs.qzss_clock));
        let ionosphere = ionosphere_for(sat.system, inputs);
        let model = match sat_model_checked_with_memos(
            &env,
            sat,
            rx_ecef_m,
            b,
            ob.pseudorange_m,
            ionosphere,
            query_memo,
            Some(&receiver_frame_memo),
        ) {
            Ok(model) => model,
            Err(SatModelGap::MissingGroupDelay) => {
                return Err(missing_group_delay_error());
            }
            Err(gap) => {
                // A state the source refuses for the size of its SSR corrections is
                // reported by that name. With an augmentation grid bound, a line of
                // sight the grid does not cover leaves no model either. The
                // grid-free model tells an ephemeris gap from that, and gives the
                // elevation, which is tested before coverage.
                let reason = match (gap, ionosphere) {
                    (SatModelGap::SsrCorrectionExceedsLimit(size), _) => {
                        RejectionReason::SsrCorrectionExceedsLimit(size)
                    }
                    (SatModelGap::MissingGroupDelay, _) => unreachable!(),
                    (SatModelGap::Other, SppIonosphere::SbasGrid(_)) => {
                        let grid_free = SppIonosphere::Klobuchar(KlobucharCoeffs {
                            alpha: [0.0; 4],
                            beta: [0.0; 4],
                        });
                        match sat_model_checked(
                            &env,
                            sat,
                            rx_ecef_m,
                            b,
                            ob.pseudorange_m,
                            grid_free,
                        ) {
                            Err(SatModelGap::MissingGroupDelay) => {
                                return Err(missing_group_delay_error());
                            }
                            Err(_) => RejectionReason::NoEphemeris,
                            Ok(geometry) if geometry.el_rad < ELEVATION_MASK_RAD => {
                                RejectionReason::LowElevation
                            }
                            Ok(_) => RejectionReason::SbasIonoUncovered,
                        }
                    }
                    (SatModelGap::Other, _) => RejectionReason::NoEphemeris,
                };
                rejected.push(RejectedSat {
                    satellite_id: sat,
                    reason,
                });
                continue;
            }
        };
        if model.el_rad < ELEVATION_MASK_RAD {
            rejected.push(RejectedSat {
                satellite_id: sat,
                reason: RejectionReason::LowElevation,
            });
            continue;
        }
        // The ionosphere delay is the one term of the model that reads the
        // carrier: it is computed on L1 and scaled to each satellite's carrier by
        // `(f_L1 / f)^2` (the group delay and every other term are taken as the
        // source gives them). GPS, QZSS and SBAS L1, Galileo E1, BeiDou B1I and
        // NavIC L5 are fixed carriers; GLONASS is FDMA, so its carrier is resolved
        // per satellite from `glonass_channels`. A satellite whose carrier cannot
        // be resolved (a GLONASS observation with no channel in the map, or a
        // channel outside the `-7..=6` FDMA allocation) cannot take the
        // correction, so with it applied it is excluded and reported, and the
        // other satellites are solved without it, as RTKLIB `rescode` skips a
        // satellite whose `sat2freq` is zero. Without the correction nothing in
        // the model reads the carrier and the satellite is used, where `rescode`
        // skips it whatever the ionosphere option. Its model above was evaluated
        // with the L1 fallback only to classify it, and is discarded.
        if inputs.corrections.ionosphere
            && spp_iono_frequency_hz(sat, &inputs.glonass_channels).is_none()
        {
            rejected.push(RejectedSat {
                satellite_id: sat,
                reason: RejectionReason::IonosphereCarrierUnresolved,
            });
            continue;
        }
        let variance_m2 = pseudorange_variance_m2(
            sat,
            &model,
            model.ephemeris_variance_m2,
            inputs.corrections,
            inputs.pseudorange_code,
        );
        used.push(sat);
        weights.push(1.0 / variance_m2);
        variances_m2.push(variance_m2);
        lines_of_sight.push(model.line_of_sight);
        residuals_m.push(ob.pseudorange_m - model.p_hat_m);
    }

    Ok(Selection {
        used,
        rejected,
        weights,
        variances_m2,
        lines_of_sight,
        residuals_m,
    })
}

/// The unit vector from the receiver to a satellite position, divided by the
/// Euclidean norm summed `x² + y² + z²`: the line of sight of the closed-form and
/// uncorrected range recipes.
fn euclidean_line_of_sight(sat_ecef_m: [f64; 3], rx_ecef_m: [f64; 3]) -> LineOfSight {
    let dx = sat_ecef_m[0] - rx_ecef_m[0];
    let dy = sat_ecef_m[1] - rx_ecef_m[1];
    let dz = sat_ecef_m[2] - rx_ecef_m[2];
    let n = (dx * dx + dy * dy + dz * dz).sqrt();
    LineOfSight::new(dx / n, dy / n, dz / n)
}

/// The distinct GNSS present in `used`, in ascending system order.
///
/// The receiver-clock part of the state has one entry per system, each the
/// *absolute* receiver clock for that system (not a bias); the first is the
/// reference clock and a system's inter-system bias is its clock minus that
/// reference. For a single-system solve this is one element and the state is the
/// classic `[x, y, z, b]`.
pub(crate) fn clock_systems(used: &[GnssSatelliteId], qzss_clock: QzssClock) -> Vec<GnssSystem> {
    let mut systems: Vec<GnssSystem> = used
        .iter()
        .map(|s| clock_system(s.system, qzss_clock))
        .collect();
    systems.sort_unstable();
    systems.dedup();
    systems
}

/// [`residual_unweighted_placed`] with every satellite placed from its own
/// measurement.
#[cfg(all(test, sidereon_repo_tests))]
pub(crate) fn residual_unweighted(
    eph: &dyn EphemerisSource,
    used: &[GnssSatelliteId],
    obs_by_id: &[(GnssSatelliteId, f64)],
    x: &[f64],
    inputs: &Prepared<'_>,
    model: SppModelRecipe,
) -> Result<Vec<f64>, GnssSatelliteId> {
    residual_unweighted_placed(eph, used, obs_by_id, x, inputs, model, None, None)
        .map_err(|(sat, _)| sat)
}

/// The unweighted residual vector `P_meas - P_hat` at state `x`, in `used` order,
/// with the satellites of `placement` placed from its pseudoranges
/// ([`SatModelEnv::placement_pseudoranges_m`]).
///
/// The state is `[x, y, z, clk_0, clk_1, ...]` where `clk_i` is the absolute
/// receiver clock for the i-th system returned by [`clock_systems`] (in meters).
/// Each satellite's residual uses its own system's clock, so a multi-GNSS set is
/// solved with one absolute receiver clock per system (a system's inter-system
/// bias is its clock minus the reference `clk_0`). A single-system set reduces to
/// `[x, y, z, b]` and `clk_0 = x[3]`.
///
/// Returns `Err((satellite, gap))` if a used satellite has no observation or no
/// usable ephemeris at `x` (the used set is fixed for one solve, but a
/// finite-difference probe could in principle reach an epoch off the ephemeris
/// coverage). The caller turns that into an [`SppError`] rather than panicking.
#[allow(clippy::too_many_arguments)]
pub(crate) fn residual_unweighted_placed(
    eph: &dyn EphemerisSource,
    used: &[GnssSatelliteId],
    obs_by_id: &[(GnssSatelliteId, f64)],
    x: &[f64],
    inputs: &Prepared<'_>,
    model: SppModelRecipe,
    placement: Option<&BTreeMap<GnssSatelliteId, f64>>,
    receive_epoch: Option<crate::astro::time::ExactEpochQuery>,
) -> Result<Vec<f64>, (GnssSatelliteId, SatModelGap)> {
    residual_unweighted_placed_with_query_memo(
        eph,
        used,
        obs_by_id,
        x,
        inputs,
        model,
        placement,
        receive_epoch,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn residual_unweighted_placed_with_query_memo(
    eph: &dyn EphemerisSource,
    used: &[GnssSatelliteId],
    obs_by_id: &[(GnssSatelliteId, f64)],
    x: &[f64],
    inputs: &Prepared<'_>,
    model: SppModelRecipe,
    placement: Option<&BTreeMap<GnssSatelliteId, f64>>,
    receive_epoch: Option<crate::astro::time::ExactEpochQuery>,
    query_memo: Option<&RtklibPlacementQueryMemo>,
) -> Result<Vec<f64>, (GnssSatelliteId, SatModelGap)> {
    let rx = [x[0], x[1], x[2]];
    let systems = clock_systems(used, inputs.qzss_clock);
    let env = SatModelEnv {
        eph,
        t_rx_j2000_s: inputs.t_rx_j2000_s,
        receive_epoch,
        t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
        day_of_year: inputs.day_of_year,
        corrections: inputs.corrections,
        met: inputs.met.for_solve(),
        troposphere_model: inputs.troposphere_model,
        glonass_channels: &inputs.glonass_channels,
        model,
        pseudorange_code: inputs.pseudorange_code,
        placement_pseudoranges_m: placement,
    };
    let receiver_frame_memo = ReceiverFrameMemo::new();
    let mut out = Vec::with_capacity(used.len());
    for &sat in used {
        let p_meas = obs_by_id
            .iter()
            .find(|(id, _)| *id == sat)
            .map(|(_, p)| *p)
            .ok_or((sat, SatModelGap::Other))?;
        // The clock for this satellite's system (index 0 = reference clock).
        let sys_idx = systems
            .iter()
            .position(|s| *s == clock_system(sat.system, inputs.qzss_clock))
            .unwrap_or(0);
        let b = x[3 + sys_idx];
        let m = sat_model_checked_with_memos(
            &env,
            sat,
            rx,
            b,
            p_meas,
            ionosphere_for(sat.system, inputs),
            query_memo,
            Some(&receiver_frame_memo),
        )
        .map_err(|gap| (sat, gap))?;
        out.push(p_meas - m.p_hat_m);
    }
    Ok(out)
}

/// Run the SPP solve from synthesized/measured pseudoranges.
///
/// Every source uses RTKLIB `pntpos`'s `estpos` iteration. Broadcast ephemerides
/// use `satposs` placement at [`SolveInputs::t_rx_j2000_s`] and use
/// [`SolveInputs::t_rx_second_of_day_s`] for the atmospheric arguments only
/// (retaining its finer sub-second fraction for placement when it rounds back
/// identically to `t_rx_j2000_s`). Native RTKLIB placement validates all
/// observations and considers the first 96 input rows for solving and reporting.
/// Other sources can place satellites from their own clock and state at
/// transmission. With native RTKLIB placement, `valsol` requires the last
/// iterate's single-clock GDOP to be in `(0, 30]`.
///
/// The fix has to be inside the limits of [`SolutionValidationOptions::default`]: a
/// geocentric radius from 6344752 m to 8378137 m and a residual RMS up to 10 km. A
/// refused fix is [`SppError::Singular`] naming the limit. [`solve_with_policy`] takes
/// other limits, or none with [`SolutionValidationOptions::none`].
///
/// SP3 with native precise states and a [`crate::positioning::RinexSppSource`]
/// broadcast context uses `EPHOPT_PREC`. Receive time and broadcast time are
/// GPST, and the product is read on a GPST axis.
/// [`SolveInputs::t_rx_second_of_day_s`] identifies the whole-second shift from
/// the receive label to GPST, including a zero shift for a GPST label. Placement
/// retains the receive epoch's fraction. GPS nodes already lie on the GPST axis.
/// Robust precise solves retain those placed states, including fallback clocks.
/// A source without native placement can recover from an SBAS grid row shortage
/// after a receiver update using the trust-region solve.
///
/// | SP3 label | Reading on the GPST axis |
/// | --- | --- |
/// | UTC | Convert with `utc2gpst`, as `readsp3b` does. |
/// | GAL | Read as GPST, as `readsp3b` does. |
/// | QZS | Read as GPST, as `readsp3b` does. |
/// | IRN | Read as GPST, as `readsp3b` does. |
/// | BDT | Add 14 s. The reference reads the labels 14 s early. |
/// | TAI | Subtract 19 s. The reference reads the labels 19 s late. |
/// | GLO | Remove the three-hour civil offset and apply the GPS–UTC offset. The reference reads the labels about three hours late. |
pub fn solve(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
) -> Result<ReceiverSolution, SppError> {
    let solution = solve_without_limits(eph, inputs, with_geodetic)?;
    within_limits(solution, SolutionValidationOptions::default())
}

/// [`solve`] without the limits.
pub(crate) fn solve_without_limits(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
) -> Result<ReceiverSolution, SppError> {
    validate_solve_inputs(inputs)?;
    solve_inner(
        eph,
        inputs,
        with_geodetic,
        SppModelRecipe::reference(),
        SppTrustRegion::RtklibEstpos,
    )
}

/// `solution` where it passes `limits`, for the solves whose error is [`SppError`].
pub(crate) fn within_limits(
    solution: ReceiverSolution,
    limits: SolutionValidationOptions,
) -> Result<ReceiverSolution, SppError> {
    match validate_receiver_solution(&solution, limits) {
        Ok(()) => Ok(solution),
        Err(error) => Err(refused_fix(error)),
    }
}

/// The [`SppError`] of a fix that a limit refuses, as [`SppError::Singular`] is that of
/// one the GDOP check of `valsol` refuses.
pub(crate) fn refused_fix(error: SolutionValidationError) -> SppError {
    use least_squares::SolveError;
    let refused = |field, reason| SppError::Singular(SolveError::InvalidInput { field, reason });
    match error {
        SolutionValidationError::InvalidOptions { field, .. } => SppError::InvalidInput {
            field,
            kind: SppInputErrorKind::OutOfRange,
        },
        SolutionValidationError::DegenerateGeometryRankDeficient => {
            SppError::Singular(SolveError::SingularJacobian)
        }
        SolutionValidationError::DegenerateGeometryPdop(_) => {
            refused("solution PDOP", "above the limit")
        }
        SolutionValidationError::DegenerateGeometryGdop(_) => {
            refused("solution GDOP", "above the limit")
        }
        SolutionValidationError::ImplausiblePosition(_) => {
            refused("solution geocentric radius", "outside the plausible range")
        }
        SolutionValidationError::InvalidResiduals => refused("solution residuals", "not finite"),
        SolutionValidationError::NoConvergence(_) => {
            refused("solution residual RMS", "implausibly large")
        }
    }
}

/// Raw codes used for satellite placement, independent of the fitted codes.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct SppPlacementOptions<'a> {
    /// First nonzero raw pseudorange, in metres, per satellite.
    pub pseudoranges_m: &'a BTreeMap<GnssSatelliteId, f64>,
    /// The BeiDou ionosphere-free observations already account for broadcast
    /// group delays, e.g. from
    /// `beidou_ionosphere_free_code_at` of
    /// [`BroadcastEphemeris`](crate::ephemeris::BroadcastEphemeris).
    /// Applies to native broadcast, ionosphere-free solves only.
    pub beidou_if_bias_corrected: bool,
}

impl<'a> SppPlacementOptions<'a> {
    /// Place from raw codes and apply the usual code bias corrections.
    pub fn new(pseudoranges_m: &'a BTreeMap<GnssSatelliteId, f64>) -> Self {
        Self {
            pseudoranges_m,
            beidou_if_bias_corrected: false,
        }
    }

    /// Set [`Self::beidou_if_bias_corrected`].
    #[must_use]
    pub const fn with_beidou_if_bias_corrected(mut self, beidou_if_bias_corrected: bool) -> Self {
        self.beidou_if_bias_corrected = beidou_if_bias_corrected;
        self
    }
}

/// Solve with independently supplied code pseudoranges for satellite placement.
///
/// RTKLIB `satposs` places a satellite using its first nonzero raw code even
/// when the residual uses an ionosphere-free combination. Supply those raw
/// codes in `placement` and the combined codes in `inputs.observations`.
/// A satellite without an entry uses its observation's pseudorange, as in
/// [`solve`]. The displacement of the satellite is approximately its velocity
/// times the difference between the two codes divided by the speed of light.
/// On 120 ESBC epochs of 2020-06-25 at a 10-degree elevation mask, raw code
/// placement changed the fitted position by at most 5.7 µm for GPS/BeiDou
/// B1I/B2I, 7.6 µm for GPS L1/L2 and 29.7 µm for Galileo E1/E5b.
///
/// The fix has the limits of [`solve`];
/// [`solve_with_placement_pseudoranges_and_policy`] takes others.
pub fn solve_with_placement_pseudoranges(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    placement: SppPlacementOptions<'_>,
    with_geodetic: bool,
) -> Result<ReceiverSolution, SppError> {
    solve_with_placement_pseudoranges_and_policy(
        eph,
        inputs,
        placement,
        with_geodetic,
        SolvePolicy::default(),
    )
    .map_err(SolvePolicyError::into_spp_error)
}

/// [`solve_with_placement_pseudoranges`] with the validation limits and coarse search
/// of a [`SolvePolicy`], applied as [`solve_with_policy`] applies them.
pub fn solve_with_placement_pseudoranges_and_policy(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    placement: SppPlacementOptions<'_>,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<ReceiverSolution, SolvePolicyError> {
    validate_solve_inputs(inputs)?;
    for &code in placement.pseudoranges_m.values() {
        validate::finite_positive(code, "placement_pseudorange_m").map_err(map_input_error)?;
    }
    if placement.beidou_if_bias_corrected
        && (inputs.pseudorange_code != PseudorangeCode::IonosphereFree
            || !eph.supports_rtklib_broadcast_spp())
    {
        return Err(SppError::InvalidInput {
            field: "beidou_if_bias_corrected",
            kind: SppInputErrorKind::OutOfRange,
        }
        .into());
    }
    solve_under_policy(inputs, policy, |inputs| {
        solve_inner_placed_at_exact_epoch(
            eph,
            inputs,
            with_geodetic,
            SppModelRecipe::reference(),
            SppTrustRegion::RtklibEstpos,
            Some(placement),
            None,
        )
    })
    .map_err(SolvePolicyError::from)
}

/// Solve with portable Netlib TRF and the weighted least-squares selection steps.
pub(crate) fn solve_trust_region(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
) -> Result<ReceiverSolution, SppError> {
    validate_solve_inputs(inputs)?;
    solve_inner(
        eph,
        inputs,
        with_geodetic,
        SppModelRecipe::reference(),
        SppTrustRegion::Netlib,
    )
}

/// Solve using an exact receive epoch. The embedded J2000-seconds field must
/// equal the receive epoch's binary64 value; RINEX exact-input construction
/// sets that mirror from the civil label.
///
/// Placement from a source's own clock starts from that binary64 estimate and
/// requires signed 64-bit whole seconds through both subtractions. An exact
/// receive epoch at `i64::MAX` seconds is outside the initial binary64 bound.
/// At `i64::MIN` seconds, a positive pseudorange can require a carry below
/// the limit on the first subtraction. Both cases reject the row before
/// querying the placement clock.
///
/// ```
/// use std::cell::Cell;
/// use sidereon_core::astro::time::{ExactEpoch, ExactEpochQuery, Validated};
/// use sidereon_core::positioning::{
///     solve_with_exact_epoch, Corrections, EphemerisSource, ExactSolveInputs, Observation,
///     SolveInputs, SppError,
/// };
/// use sidereon_core::{Error, GnssSatelliteId};
///
/// # #[derive(Default)]
/// # struct Source(Cell<usize>);
/// # impl EphemerisSource for Source {
/// #     fn position_clock_at_j2000_s(&self, _: GnssSatelliteId, _: f64) -> Option<([f64; 3], f64)> {
/// #         Some(([26_378_137.0, 0.0, 0.0], 0.0))
/// #     }
/// #     fn try_transmit_epoch_clock_at_epoch_query(
/// #         &self, _: GnssSatelliteId, _: &ExactEpochQuery, _: &ExactEpochQuery,
/// #     ) -> Result<Option<Validated<f64>>, Error> {
/// #         self.0.set(self.0.get() + 1);
/// #         Ok(Some(Validated::ok(0.0)))
/// #     }
/// # }
/// let solve = |seconds| {
///     let receive_epoch = ExactEpoch::new(seconds, 0).unwrap();
///     let inputs = SolveInputs {
///         t_rx_j2000_s: receive_epoch.j2000_seconds(),
///         observations: vec![Observation {
///             satellite_id: "G01".parse().unwrap(),
///             pseudorange_m: 20_000_000.0,
///         }],
///         initial_guess: [6_378_137.0, 0.0, 0.0, 0.0],
///         corrections: Corrections::NONE,
///         ..SolveInputs::default()
///     };
///     let source = Source::default();
///     let result = solve_with_exact_epoch(&source, &ExactSolveInputs { inputs, receive_epoch }, false);
///     (result, source.0.get())
/// };
/// for seconds in [i64::MIN, i64::MAX] {
///     let (result, reads) = solve(seconds);
///     assert!(matches!(result, Err(SppError::TooFewSatellites { used: 0, required: 4 })));
///     assert_eq!(reads, 0);
/// }
/// let (result, reads) = solve(0);
/// assert!(matches!(result, Err(SppError::TooFewSatellites { used: 1, required: 4 })));
/// assert!(reads > 0);
/// ```
pub fn solve_with_exact_epoch(
    eph: &dyn EphemerisSource,
    inputs: &ExactSolveInputs,
    with_geodetic: bool,
) -> Result<ReceiverSolution, SppError> {
    let solution = solve_at_exact_receive_epoch(
        eph,
        &inputs.inputs,
        with_geodetic,
        inputs.receive_epoch.query(),
    )?;
    within_limits(solution, SolutionValidationOptions::default())
}

fn solve_at_exact_receive_epoch(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    receive_epoch: crate::astro::time::ExactEpochQuery,
) -> Result<ReceiverSolution, SppError> {
    validate_exact_solve_inputs(inputs, &receive_epoch)?;
    solve_inner_at_exact_epoch(
        eph,
        inputs,
        with_geodetic,
        SppModelRecipe::reference(),
        SppTrustRegion::RtklibEstpos,
        receive_epoch,
    )
}

/// Solve at the exact receive epoch with the same validation and coarse-start
/// policy as [`solve_with_policy`]. Its errors use the same solve, validation,
/// and no-coarse-solution variants as the legacy policy entry point.
pub fn solve_with_exact_epoch_and_policy(
    eph: &dyn EphemerisSource,
    inputs: &ExactSolveInputs,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<ReceiverSolution, SolvePolicyError> {
    solve_at_exact_receive_epoch_with_policy(
        eph,
        &inputs.inputs,
        with_geodetic,
        inputs.receive_epoch.query(),
        policy,
    )
}

fn solve_at_exact_receive_epoch_with_policy(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    receive_epoch: crate::astro::time::ExactEpochQuery,
    policy: SolvePolicy,
) -> Result<ReceiverSolution, SolvePolicyError> {
    validate_exact_solve_inputs(inputs, &receive_epoch).map_err(SolvePolicyError::Solve)?;
    solve_under_policy(inputs, policy, |inputs| {
        solve_inner_at_exact_epoch(
            eph,
            inputs,
            with_geodetic,
            SppModelRecipe::reference(),
            SppTrustRegion::RtklibEstpos,
            receive_epoch.clone(),
        )
    })
    .map_err(SolvePolicyError::from)
}

fn validate_exact_solve_inputs(
    inputs: &SolveInputs,
    receive_epoch: &crate::astro::time::ExactEpochQuery,
) -> Result<(), SppError> {
    validate_solve_inputs(inputs)?;
    if receive_epoch.j2000_seconds().to_bits() != inputs.t_rx_j2000_s.to_bits() {
        return Err(SppError::InvalidInput {
            field: "receive_epoch",
            kind: SppInputErrorKind::OutOfRange,
        });
    }
    Ok(())
}

/// Trust-region SPP with the satellites of `placement` placed from its pseudoranges while the
/// residuals use the observations' ([`SatModelEnv::placement_pseudoranges_m`]): a
/// differential rover is placed from its raw code and solved from its corrected code.
pub(crate) fn solve_placed(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    placement: &BTreeMap<GnssSatelliteId, f64>,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<ReceiverSolution, SolvePolicyError> {
    validate_solve_inputs(inputs)?;
    solve_under_policy(inputs, policy, |inputs| {
        solve_inner_placed(
            eph,
            inputs,
            with_geodetic,
            SppModelRecipe::reference(),
            SppTrustRegion::Netlib,
            Some(placement),
        )
    })
    .map_err(SolvePolicyError::from)
}

fn velocity_observations(rows: &[DopplerObservation]) -> Vec<VelocityObservation> {
    rows.iter()
        .map(|obs| VelocityObservation {
            satellite_id: obs.satellite_id,
            value: obs.doppler_hz,
            carrier_hz: obs.carrier_hz,
            sat_clock_drift_s_s: obs.sat_clock_drift_s_s,
        })
        .collect()
}

/// Solve receiver ECEF velocity and clock drift from Doppler rows using SPP
/// position geometry.
///
/// With no pseudoranges to place the satellites by, each satellite is read from the
/// geometric light-time prediction at the reception epoch ([`velocity::solve`]), a
/// prediction from a known position. [`solve_with_doppler_velocity`] places them from
/// the epoch's pseudoranges instead.
pub fn solve_doppler_velocity(
    source: &dyn ObservableEphemerisSource,
    inputs: &DopplerVelocityInputs,
) -> Result<VelocitySolution, VelocityError> {
    velocity::solve(
        source,
        &velocity_observations(&inputs.observations),
        inputs.receiver_ecef_m,
        inputs.t_rx_j2000_s,
        VelocitySolveOptions {
            observable: VelocityObservable::Doppler,
            light_time: inputs.light_time,
            sagnac: inputs.sagnac,
        },
    )
}

/// Solve SPP position and attach a Doppler velocity/clock-drift estimate when
/// the Doppler rows are usable.
///
/// RTKLIB demo5 `estvel` uses the satellites selected by the position solve
/// and their states at the transmission epochs of the pseudoranges. The
/// azimuth and elevation here are RTKLIB `satazel` at the returned position.
/// RTKLIB `pntpos` itself passes the angles from before its last position
/// step. Doppler is stored at single precision as in `obsd_t`. A zero
/// Doppler, carrier frequency or satellite speed contributes no row.
/// The supplied clock drifts are in seconds per second and the Doppler
/// error is 1 Hz. The unit range-rate covariance propagates the Earth
/// rotation derivative through each velocity update.
///
/// The Earth-rotation term is the time derivative of the `geodist` Sagnac range
/// correction ([`DopplerEarthRotation::RangeDerivative`]). RTKLIB `resdop` has the
/// opposite sign (RTKLIB#764), which biases each Doppler residual by twice the
/// Sagnac rate (typically 2–12 mm/s at terrestrial speeds, and ~10 mm/s in solved
/// velocity for a receiver moving at ~224 m/s, growing linearly with rover speed).
/// Call [`solve_with_doppler_velocity_with_options`] with
/// [`DopplerEarthRotation::RtklibResdop`] to reproduce it.
///
/// An overflowing Doppler conversion returns [`VelocityError::InvalidObservation`].
/// With at least four usable Doppler rows, the solve returns
/// [`VelocityError::SingularGeometry`] if either the directions rebuilt from
/// azimuth and elevation or the original RTKLIB unit directions give a design
/// of exact rank below four, including the constant clock column. It also
/// returns this error if the exact satellite-minus-receiver position differences
/// span fewer than three dimensions. When the rank checks pass and the iteration
/// converges, velocity and clock drift retain RTKLIB's bits regardless of variance.
/// A failed least-squares step or ten steps with norms at least 1e-6 m/s
/// returns [`VelocityError::InvalidInput`] for `velocity solution` with reason
/// `out of range`.
///
/// A pseudorange-only or underdetermined Doppler epoch still returns the
/// receiver position; in that case `receiver.rx_clock_drift_s_s` and `velocity`
/// are `None`, with the velocity failure retained in `velocity_error`.
///
/// The position has the limits of [`solve`]; [`solve_with_doppler_velocity_with_policy`]
/// takes others.
pub fn solve_with_doppler_velocity<E>(
    eph: &E,
    inputs: &SolveInputs,
    doppler_observations: &[DopplerObservation],
    with_geodetic: bool,
) -> Result<SppDopplerSolution, SppError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    solve_with_doppler_velocity_with_options(
        eph,
        inputs,
        doppler_observations,
        with_geodetic,
        DopplerVelocityOptions::default(),
    )
}

/// Solve SPP position and attach a Doppler velocity/clock-drift estimate with
/// explicit [`DopplerVelocityOptions`].
///
/// With [`DopplerVelocityOptions::default`], this matches
/// [`solve_with_doppler_velocity`] bit for bit. Setting
/// [`DopplerEarthRotation::RtklibResdop`] selects the sign of RTKLIB `resdop` in
/// the first-order Sagnac range rate and in the covariance feedback.
pub fn solve_with_doppler_velocity_with_options<E>(
    eph: &E,
    inputs: &SolveInputs,
    doppler_observations: &[DopplerObservation],
    with_geodetic: bool,
    options: DopplerVelocityOptions,
) -> Result<SppDopplerSolution, SppError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    let receiver = solve(eph, inputs, with_geodetic)?;
    doppler_at_spp_solution(
        eph,
        inputs,
        doppler_observations,
        receiver,
        options.earth_rotation,
    )
}

/// [`solve_with_doppler_velocity_with_options`] with the validation limits and
/// coarse search of a [`SolvePolicy`], applied to the position solve as
/// [`solve_with_policy`] applies them.
///
/// The Doppler solve runs at the accepted position only, so a refused position
/// is returned as its [`SolvePolicyError`] without a velocity. The policy sets no
/// limit on the velocity: a Doppler failure stays in
/// [`SppDopplerSolution::velocity_error`].
///
/// With [`SolvePolicy::default`] the result is that of
/// [`solve_with_doppler_velocity_with_options`] bit for bit, which applies the same
/// limits, and a refused position keeps its [`SolutionValidationError`]. With a
/// coarse search the position can come from another start than the initial guess and
/// differ from that result.
pub fn solve_with_doppler_velocity_with_policy<E>(
    eph: &E,
    inputs: &SolveInputs,
    doppler_observations: &[DopplerObservation],
    with_geodetic: bool,
    options: DopplerVelocityOptions,
    policy: SolvePolicy,
) -> Result<SppDopplerSolution, SolvePolicyError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    let receiver = solve_with_policy(eph, inputs, with_geodetic, policy)?;
    Ok(doppler_at_spp_solution(
        eph,
        inputs,
        doppler_observations,
        receiver,
        options.earth_rotation,
    )?)
}

/// Attach Doppler velocity at the SPP receiver position of
/// [`SolverRecipe::ScipyHostLapackReference`], where the reference velocities
/// are computed.
#[cfg(sidereon_repo_tests)]
pub fn solve_trust_region_with_doppler_velocity<E>(
    eph: &E,
    inputs: &SolveInputs,
    doppler_observations: &[DopplerObservation],
    with_geodetic: bool,
) -> Result<SppDopplerSolution, SppError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    let receiver = solve_with_solver(
        eph,
        inputs,
        with_geodetic,
        SolverRecipe::ScipyHostLapackReference,
    )?;
    doppler_at_spp_solution(
        eph,
        inputs,
        doppler_observations,
        receiver,
        DopplerEarthRotation::RtklibResdop,
    )
}

fn doppler_at_spp_solution<E>(
    eph: &E,
    inputs: &SolveInputs,
    doppler_observations: &[DopplerObservation],
    mut receiver: ReceiverSolution,
    earth_rotation: DopplerEarthRotation,
) -> Result<SppDopplerSolution, SppError>
where
    E: EphemerisSource + ObservableEphemerisSource,
{
    if doppler_observations.is_empty() {
        return Ok(SppDopplerSolution {
            receiver,
            velocity: None,
            velocity_error: None,
        });
    }

    let pseudoranges: BTreeMap<_, _> = usable_observations(&inputs.observations)
        .filter(|obs| receiver.used_sats.contains(&obs.satellite_id))
        .map(|obs| (obs.satellite_id, obs.pseudorange_m))
        .collect();
    let receive = ExactEpoch::from_binary_j2000_seconds(inputs.t_rx_j2000_s);
    let missing_group_delay = std::cell::Cell::new(false);
    let placed = velocity::solve_placed_with_earth_rotation(
        &velocity_observations(doppler_observations),
        receiver.position.as_array(),
        earth_rotation,
        |sat| {
            let receive = receive.as_ref()?;
            let clock = RtklibPlacementClockEpoch::new(receive, *pseudoranges.get(&sat)? / C_M_S)?;
            let offset = match eph.try_transmit_epoch_clock_for_code_at_epoch_query(
                sat,
                &clock.query,
                receive,
                inputs.pseudorange_code,
            ) {
                Ok(Some(v)) => v.value,
                Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
                    missing_group_delay.set(true);
                    return None;
                }
                Ok(None) | Err(_) => return None,
            };
            let transmit = clock.transmit_epoch(offset)?;
            let (position, _, _) = match eph.try_position_clock_code_delay_selected_at_epoch_query(
                sat,
                &transmit,
                receive,
                inputs.pseudorange_code,
            ) {
                Ok(Some(v)) => v.value,
                Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
                    missing_group_delay.set(true);
                    return None;
                }
                Ok(None) | Err(_) => return None,
            };
            let velocity = match eph.velocity_selected_for_code_at_epoch_query(
                sat,
                &transmit,
                inputs.t_rx_j2000_s,
                inputs.pseudorange_code,
            ) {
                Ok(v) => v,
                Err(crate::observables::ObservablesError::Ephemeris(
                    crate::Error::MissingBroadcastGroupDelay(_),
                )) => {
                    missing_group_delay.set(true);
                    return None;
                }
                Err(_) => return None,
            };
            Some((position, velocity))
        },
    );
    if missing_group_delay.get() {
        return Err(missing_group_delay_error());
    }
    Ok(match placed {
        Ok(velocity) => {
            receiver.rx_clock_drift_s_s = Some(velocity.clock_drift_s_s);
            SppDopplerSolution {
                receiver,
                velocity: Some(velocity),
                velocity_error: None,
            }
        }
        Err(error) => SppDopplerSolution {
            receiver,
            velocity: None,
            velocity_error: Some(error),
        },
    })
}

#[derive(Clone, Copy)]
enum SppTrustRegion {
    /// RTKLIB `estpos` for the unweighted solve.
    RtklibEstpos,
    Netlib,
    /// [`Self::Netlib`] with the trust-region step of SciPy.
    NetlibScipy,
    Portable(TrustRegionSolve),
}

const fn trust_region_solve(solver: SolverRecipe) -> SppTrustRegion {
    match solver {
        SolverRecipe::OwnedDeterministicTrf => {
            SppTrustRegion::Portable(TrustRegionSolve::OwnedGaussianFirstTie)
        }
        SolverRecipe::NalgebraTrfLegacy => SppTrustRegion::Portable(TrustRegionSolve::NalgebraLu),
        SolverRecipe::ScipyHostLapackReference => SppTrustRegion::NetlibScipy,
        _ => SppTrustRegion::Netlib,
    }
}

/// SPP solve with an explicit [`SolverRecipe`] for its trust-region stage.
///
/// Each new selection is solved by the trust-region stage, and a selection that
/// holds takes RTKLIB's weighted least-squares step, until a step falls below
/// 1e-4 m. [`SolverRecipe::NalgebraTrfLegacy`] selects the 4.2.0 nalgebra LU
/// solver. [`SolverRecipe::OwnedDeterministicTrf`] selects fixed-order scalar
/// assembly and Gaussian elimination for the trust-region subproblem. Other
/// recipes select SciPy's unbounded TRF formulation with portable Netlib numerics
/// and the trust-region step of MINPACK's `lmpar`;
/// [`SolverRecipe::ScipyHostLapackReference`] takes SciPy's step.
/// The fix has the limits of [`solve`]; [`solve_with_solver_and_policy`] takes others.
pub fn solve_with_solver(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    solver: SolverRecipe,
) -> Result<ReceiverSolution, SppError> {
    solve_with_solver_and_policy(eph, inputs, with_geodetic, solver, SolvePolicy::default())
        .map_err(SolvePolicyError::into_spp_error)
}

/// [`solve_with_solver`] with the validation limits and coarse search of a
/// [`SolvePolicy`], applied as [`solve_with_policy`] applies them.
pub fn solve_with_solver_and_policy(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    solver: SolverRecipe,
    policy: SolvePolicy,
) -> Result<ReceiverSolution, SolvePolicyError> {
    validate_solve_inputs(inputs)?;
    solve_under_policy(inputs, policy, |inputs| {
        solve_inner(
            eph,
            inputs,
            with_geodetic,
            SppModelRecipe::reference(),
            trust_region_solve(solver),
        )
    })
    .map_err(SolvePolicyError::from)
}

/// [`solve_tracked`] reading `eph` through a [`Ut1TrackedSource`]: a UT1
/// refusal anywhere in the solve fails it with [`SppError::Ut1OutsideCoverage`]
/// (taking precedence over the error or the reduced solution the missing state
/// led to), and an accepted departure is reported in
/// [`SolutionMetadata::ut1_degraded`].
fn solve_inner(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    model: SppModelRecipe,
    linear_solve: SppTrustRegion,
) -> Result<ReceiverSolution, SppError> {
    solve_inner_placed_at_exact_epoch(eph, inputs, with_geodetic, model, linear_solve, None, None)
}

fn solve_inner_at_exact_epoch(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    model: SppModelRecipe,
    linear_solve: SppTrustRegion,
    receive_epoch: crate::astro::time::ExactEpochQuery,
) -> Result<ReceiverSolution, SppError> {
    solve_inner_placed_at_exact_epoch(
        eph,
        inputs,
        with_geodetic,
        model,
        linear_solve,
        None,
        Some(receive_epoch),
    )
}

/// [`solve_inner`] with the satellites of `placement` placed from its pseudoranges
/// ([`SatModelEnv::placement_pseudoranges_m`]).
fn solve_inner_placed(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    model: SppModelRecipe,
    linear_solve: SppTrustRegion,
    placement: Option<&BTreeMap<GnssSatelliteId, f64>>,
) -> Result<ReceiverSolution, SppError> {
    solve_inner_placed_at_exact_epoch(
        eph,
        inputs,
        with_geodetic,
        model,
        linear_solve,
        placement.map(SppPlacementOptions::new),
        None,
    )
}

fn solve_inner_placed_at_exact_epoch(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    model: SppModelRecipe,
    linear_solve: SppTrustRegion,
    placement: Option<SppPlacementOptions<'_>>,
    receive_epoch: Option<crate::astro::time::ExactEpochQuery>,
) -> Result<ReceiverSolution, SppError> {
    let _delays = KeepDelays::new();
    let tracked = Ut1TrackedSource::new(eph);
    let result = solve_tracked(
        &tracked,
        inputs,
        with_geodetic,
        model,
        linear_solve,
        placement,
        receive_epoch,
    );
    if let Some(reason) = tracked.refusal() {
        return Err(SppError::Ut1OutsideCoverage(reason));
    }
    let mut solution = result?;
    solution.metadata.ut1_degraded = tracked.departure();
    solution.extrapolated_sats = extrapolated_sats(
        eph,
        inputs.t_rx_j2000_s,
        &inputs.observations,
        placement.map(|placement| placement.pseudoranges_m),
        &solution.used_sats,
    );
    Ok(solution)
}

/// Those of `used` whose state `eph` extrapolates at the receive epoch and at the
/// receive epoch less the pseudorange that places the satellite.
pub(crate) fn extrapolated_sats(
    eph: &dyn EphemerisSource,
    t_rx_j2000_s: f64,
    observations: &[Observation],
    placement_m: Option<&BTreeMap<GnssSatelliteId, f64>>,
    used: &[GnssSatelliteId],
) -> Vec<GnssSatelliteId> {
    used.iter()
        .copied()
        .filter(|&sat| {
            placement_m
                .and_then(|codes| codes.get(&sat).copied())
                .or_else(|| {
                    usable_observations(observations)
                        .find(|observation| observation.satellite_id == sat)
                        .map(|observation| observation.pseudorange_m)
                })
                .is_some_and(|code_m| {
                    eph.extrapolates_at_j2000_s(sat, t_rx_j2000_s)
                        && eph.extrapolates_at_j2000_s(sat, t_rx_j2000_s - code_m / C_M_S)
                })
        })
        .collect()
}

/// The receiver state an SPP solve iterates on: the position and one absolute
/// clock per system the last pass solved for.
pub(crate) struct IterateState {
    pub(crate) rx_ecef_m: [f64; 3],
    clocks_m: Vec<(GnssSystem, f64)>,
    /// The clock a system with no estimate yet starts from: the reference clock of
    /// the last pass, or the initial guess's clock before the first. A system
    /// joins at zero inter-system bias, as RTKLIB starts its offsets at zero.
    reference_clock_m: f64,
}

impl IterateState {
    pub(crate) fn from_initial_guess(initial_guess: [f64; 4]) -> Self {
        Self {
            rx_ecef_m: [initial_guess[0], initial_guess[1], initial_guess[2]],
            clocks_m: Vec::new(),
            reference_clock_m: initial_guess[3],
        }
    }

    /// The state `estpos` reached: its position, and the absolute clock of each of
    /// the clock `systems` it solved.
    fn from_estpos(x: &[f64; estpos::NX], systems: &[GnssSystem], qzss_clock: QzssClock) -> Self {
        let clocks_m: Vec<_> = systems
            .iter()
            .map(|&system| (system, estpos::system_clock_m(x, system, qzss_clock)))
            .collect();
        Self {
            rx_ecef_m: [x[0], x[1], x[2]],
            reference_clock_m: clocks_m.first().map_or(x[3], |&(_, clock_m)| clock_m),
            clocks_m,
        }
    }

    pub(crate) fn clock_m(&self, system: GnssSystem) -> f64 {
        self.clocks_m
            .iter()
            .find(|(s, _)| *s == system)
            .map_or(self.reference_clock_m, |&(_, clock)| clock)
    }

    pub(crate) fn explicit_clock_values(&self) -> &[(GnssSystem, f64)] {
        &self.clocks_m
    }

    pub(crate) fn reference_clock_value_m(&self) -> f64 {
        self.reference_clock_m
    }

    /// The parameter vector `[x, y, z, clk_0, clk_1, ...]` for `systems`.
    pub(crate) fn parameters(&self, systems: &[GnssSystem]) -> DVector<f64> {
        let mut x = self.rx_ecef_m.to_vec();
        x.extend(systems.iter().map(|&system| self.clock_m(system)));
        DVector::from_vec(x)
    }

    pub(crate) fn update(&mut self, systems: &[GnssSystem], x: &DVector<f64>) {
        self.rx_ecef_m = [x[0], x[1], x[2]];
        self.clocks_m = systems
            .iter()
            .enumerate()
            .map(|(i, &system)| (system, x[3 + i]))
            .collect();
        self.reference_clock_m = x[3];
    }
}

/// The selection at `state`, refused with [`SppError::TooFewSatellites`] when it
/// keeps fewer satellites than the solve has parameters, as RTKLIB `estpos` stops
/// when `rescode` returns fewer rows than unknowns.
fn select_at_state(
    eph: &dyn EphemerisSource,
    inputs: &Prepared<'_>,
    model: SppModelRecipe,
    placement: Option<&BTreeMap<GnssSatelliteId, f64>>,
    state: &IterateState,
    receive_epoch: Option<crate::astro::time::ExactEpochQuery>,
    query_memo: Option<&RtklibPlacementQueryMemo>,
) -> Result<(Selection, Vec<GnssSystem>), SppError> {
    let sel = select_at_with_query_memo(
        eph,
        inputs,
        model,
        placement,
        state.rx_ecef_m,
        &|system| state.clock_m(system),
        receive_epoch,
        query_memo,
    )?;
    // One receiver-clock parameter per distinct GNSS (a reference clock plus an
    // inter-system bias for each additional system), so the state has
    // `3 + n_systems` parameters and needs at least that many usable satellites.
    // Floor the clock count at one: the minimum solve is the four-parameter
    // single-system form even when no satellite survives selection.
    let systems = clock_systems(&sel.used, inputs.qzss_clock);
    // SPP's weighted-residual rows feed the trust-region solver, which owns the
    // normal-equation factorization (NormalRecipe::SppWeightedResidualFiniteDifference
    // via the solver of the call); only the parameter stack is named here.
    let n_params = ParameterLayout::spp(systems.len().max(1)).dim();
    if sel.used.len() < n_params {
        return Err(SppError::TooFewSatellites {
            used: sel.used.len(),
            required: n_params,
        });
    }
    Ok((sel, systems))
}

/// The state column of each used satellite's clock: `3 +` the index of its clock
/// system in `systems`.
fn clock_columns(
    used: &[GnssSatelliteId],
    systems: &[GnssSystem],
    qzss_clock: QzssClock,
) -> Vec<usize> {
    used.iter()
        .map(|sat| {
            3 + systems
                .iter()
                .position(|s| *s == clock_system(sat.system, qzss_clock))
                .unwrap_or(0)
        })
        .collect()
}

/// The weighted normal matrix `H^T W H` of a pseudorange design whose row `k` is
/// `[-e_k, 0, .., 1, .., 0]` with the one in state column `clock_columns[k]`, over
/// `n_params` state parameters. `None` when the rows do not form a design with at
/// least as many rows as parameters.
pub(crate) fn weighted_normal_matrix(
    los: &[LineOfSight],
    clock_columns: &[usize],
    n_params: usize,
    weights: &[f64],
) -> Option<Vec<Vec<f64>>> {
    if los.len() != clock_columns.len() || los.len() != weights.len() || n_params <= 3 {
        return None;
    }
    if los.len() < n_params {
        return None;
    }
    let mut normal = vec![vec![0.0_f64; n_params]; n_params];
    for k in 0..los.len() {
        let row = design_row(los[k], clock_columns[k], n_params)?;
        let weight = weights[k];
        for i in 0..n_params {
            for j in 0..n_params {
                normal[i][j] += row[i] * weight * row[j];
            }
        }
    }
    Some(normal)
}

/// One design row `[-e_x, -e_y, -e_z, 0, .., 1, .., 0]`, the one in state column
/// `clock_column`.
fn design_row(los: LineOfSight, clock_column: usize, n_params: usize) -> Option<Vec<f64>> {
    if clock_column < 3 || clock_column >= n_params {
        return None;
    }
    let mut row = vec![0.0_f64; n_params];
    row[0] = -los.e_x;
    row[1] = -los.e_y;
    row[2] = -los.e_z;
    row[clock_column] = 1.0;
    Some(row)
}

/// Weighted normal-equation step with a Cholesky inverse.
pub(crate) fn weighted_normal_step(
    los: &[LineOfSight],
    clock_columns: &[usize],
    n_params: usize,
    weights: &[f64],
    residuals_m: &[f64],
) -> Option<Vec<f64>> {
    if residuals_m.len() != los.len() {
        return None;
    }
    let normal = weighted_normal_matrix(los, clock_columns, n_params, weights)?;
    let q = invert_symmetric_pd(&normal)?;
    let mut rhs = vec![0.0_f64; n_params];
    for k in 0..los.len() {
        let row = design_row(los[k], clock_columns[k], n_params)?;
        for i in 0..n_params {
            rhs[i] += row[i] * weights[k] * residuals_m[k];
        }
    }
    let dx: Vec<f64> = q
        .iter()
        .map(|q_row| {
            let mut sum = 0.0_f64;
            for j in 0..n_params {
                sum += q_row[j] * rhs[j];
            }
            sum
        })
        .collect();
    dx.iter().all(|v| v.is_finite()).then_some(dx)
}

/// Solve the settled design as RTKLIB `estpos` does, dividing each row and
/// residual by its standard deviation before passing them to `lsq`.
fn selection_step(sel: &Selection, columns: &[usize], n_params: usize) -> Option<Vec<f64>> {
    whitened_step(
        &sel.lines_of_sight,
        columns,
        n_params,
        sel.variances_m2.iter().map(|variance| variance.sqrt()),
        &sel.residuals_m,
    )
}

pub(crate) fn whitened_step(
    lines_of_sight: &[LineOfSight],
    columns: &[usize],
    n_params: usize,
    sigmas_m: impl Iterator<Item = f64>,
    residuals_m: &[f64],
) -> Option<Vec<f64>> {
    // Three position coordinates and up to six clocks (SBAS uses GPS time).
    const MAX_PARAMS: usize = 9;
    if n_params == 0
        || n_params > MAX_PARAMS
        || lines_of_sight.len() != columns.len()
        || lines_of_sight.len() != residuals_m.len()
        || lines_of_sight.len() < n_params
    {
        return None;
    }
    let mut sigmas = Vec::with_capacity(lines_of_sight.len());
    let mut rows = Vec::with_capacity(lines_of_sight.len());
    let mut unscaled_finite = true;
    let mut unscaled_extreme = false;
    let mut sigmas_m = sigmas_m;
    for ((los, &clock), &residual) in lines_of_sight.iter().zip(columns).zip(residuals_m) {
        let sigma = sigmas_m.next()?;
        if clock < 3
            || clock >= n_params
            || !sigma.is_finite()
            || sigma <= 0.0
            || !residual.is_finite()
            || ![los.e_x, los.e_y, los.e_z].into_iter().all(f64::is_finite)
        {
            return None;
        }
        sigmas.push(sigma);
        let mut row = [0.0; MAX_PARAMS];
        row[..3].copy_from_slice(&[-los.e_x, -los.e_y, -los.e_z]);
        row[clock] = 1.0;
        let whitened_row = row.map(|value| value / sigma);
        let whitened_residual = residual / sigma;
        if !whitened_residual.is_finite() || !whitened_row[..n_params].iter().all(|v| v.is_finite())
        {
            unscaled_finite = false;
            unscaled_extreme = true;
        } else {
            if whitened_residual != 0.0 && libm::frexp(whitened_residual).1.abs() >= 480 {
                unscaled_extreme = true;
            }
            if whitened_row[..n_params]
                .iter()
                .any(|&v| v != 0.0 && libm::frexp(v).1.abs() >= 480)
            {
                unscaled_extreme = true;
            }
        }
        rows.push((whitened_row, whitened_residual));
    }
    if sigmas_m.next().is_some() {
        return None;
    }
    if unscaled_finite {
        match rtklib_lsq_result(&rows, n_params) {
            Ok(step) => return Some(step[..n_params].to_vec()),
            Err(RtklibInverseError::Singular) if !unscaled_extreme => return None,
            Err(_) => {}
        }
    }

    // Power-of-two scaling of sigmas and residuals leaves the weighted least-squares
    // solution invariant while preventing intermediate overflow or underflow.
    let mut a_max_exp = i32::MIN;
    let mut a_min_exp = i32::MAX;
    for (los, &sigma) in lines_of_sight.iter().zip(&sigmas) {
        let h_max = los.e_x.abs().max(los.e_y.abs()).max(los.e_z.abs()).max(1.0);
        let a_exp = libm::frexp(h_max).1 - libm::frexp(sigma).1;
        a_max_exp = a_max_exp.max(a_exp);
        a_min_exp = a_min_exp.min(a_exp);
    }
    let mut clock_max_res = [0.0_f64; MAX_PARAMS];
    for (&clock, &residual) in columns.iter().zip(residuals_m) {
        clock_max_res[clock] = clock_max_res[clock].max(residual.abs());
    }
    let max_residual = clock_max_res[3..n_params]
        .iter()
        .copied()
        .fold(0.0, f64::max);
    let residual_shift = if max_residual > 0.0 {
        -libm::frexp(max_residual).1
    } else {
        0
    };
    let clock_res_compatible = if n_params <= 4 || max_residual == 0.0 {
        true
    } else {
        let max_res_exp = libm::frexp(max_residual).1;
        let min_nonzero_exp = clock_max_res[3..n_params]
            .iter()
            .filter(|&&v| v > 0.0)
            .map(|&v| libm::frexp(v).1)
            .min()
            .unwrap_or(max_res_exp);
        max_res_exp.saturating_sub(min_nonzero_exp) <= 12
    };

    // Only use normal equations when the whitened row scales stay within a
    // modest dynamic range and clock residual scales are compatible; wider
    // spreads belong on the extended-exponent clock-elimination step.
    if a_max_exp.saturating_sub(a_min_exp) <= 12 && clock_res_compatible {
        let sigma_shift = (a_max_exp + a_min_exp) / 2;
        let mut scaled_rows = Vec::with_capacity(lines_of_sight.len());
        let mut scaled_extreme = false;
        // A residual the common shift pushes below 2^-960 would lose bits to
        // underflow in the normal equations; such spreads take the
        // extended-exponent step instead.
        let mut residual_lost = false;
        for (((los, &clock), &sigma), &residual) in lines_of_sight
            .iter()
            .zip(columns)
            .zip(&sigmas)
            .zip(residuals_m)
        {
            let (sigma_norm, sigma_exp) = libm::frexp(sigma);
            let mut row = [0.0; MAX_PARAMS];
            row[..3].copy_from_slice(&[-los.e_x, -los.e_y, -los.e_z]);
            row[clock] = 1.0;
            let whitened_row =
                row.map(|value| scaled_quotient(value, sigma_norm, sigma_exp, sigma_shift));
            if whitened_row[..n_params]
                .iter()
                .any(|&v| v != 0.0 && (!v.is_finite() || libm::frexp(v).1.abs() >= 480))
            {
                scaled_extreme = true;
            }
            let whitened_residual = scaled_quotient(
                residual,
                sigma_norm,
                sigma_exp,
                sigma_shift - residual_shift,
            );
            if residual != 0.0
                && (whitened_residual == 0.0 || libm::frexp(whitened_residual).1 < -960)
            {
                residual_lost = true;
            }
            scaled_rows.push((whitened_row, whitened_residual));
        }
        if !residual_lost {
            match rtklib_lsq_result(&scaled_rows, n_params) {
                Ok(step) => {
                    let unscaled: Vec<f64> = step[..n_params]
                        .iter()
                        .map(|&value| libm::scalbn(value, -residual_shift))
                        .collect();
                    return unscaled.iter().all(|v| v.is_finite()).then_some(unscaled);
                }
                Err(RtklibInverseError::Singular) if !scaled_extreme => return None,
                Err(_) => {}
            }
        }
    }

    // Eliminate each receiver clock through its weighted mean and solve the
    // position in extended exponents, so sigma or residual spreads of any
    // width keep every row's contribution.
    stiff_lsq::whitened_step(lines_of_sight, columns, n_params, &sigmas, residuals_m)
}

fn scaled_quotient(value: f64, sigma_norm: f64, sigma_exp: i32, shift: i32) -> f64 {
    if value == 0.0 {
        return value;
    }
    let (value_norm, value_exp) = libm::frexp(value);
    libm::scalbn(value_norm / sigma_norm, value_exp - sigma_exp - shift)
}

/// `norm(dx)` as RTKLIB `estpos` takes it, over its own parameters: the position,
/// the GPS receiver clock and one inter-system bias per other system, each the
/// system's clock less the GPS clock. `clock_groups` gives, for each receiver
/// (one for SPP, one per epoch for the static solve), the state column of its
/// first clock and its clock systems in column order; each absolute clock step
/// `d_s` is taken to RTKLIB's parameters as `d_GPS` and `d_s - d_GPS`. The step
/// is the same step in either parametrization, so the solve stops on the iterate
/// `estpos` stops on. Without a GPS clock RTKLIB holds its GPS clock parameter by
/// a pseudo-observation, and its step there is taken as zero.
pub(crate) fn rtklib_step_norm(dx: &[f64], clock_groups: &[(usize, &[GnssSystem])]) -> f64 {
    let mut norm2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
    for &(offset, systems) in clock_groups {
        let gps = systems.iter().position(|&s| s == GnssSystem::Gps);
        let d_gps = gps.map_or(0.0, |i| dx[offset + i]);
        if gps.is_some() {
            norm2 += d_gps * d_gps;
        }
        for (i, _) in systems.iter().enumerate() {
            if Some(i) == gps {
                continue;
            }
            let bias = dx[offset + i] - d_gps;
            norm2 += bias * bias;
        }
    }
    norm2.sqrt()
}

/// Whether a positioning solve that ended with `status` converged: a
/// trust-region convergence criterion, or a settled selection.
pub(crate) const fn solve_converged(status: Status) -> bool {
    matches!(
        status,
        Status::GradientTolerance
            | Status::CostTolerance
            | Status::StepTolerance
            | Status::SelectionSettled
    )
}

/// How one trust-region pass over a selection ended.
pub(crate) enum PassEnd {
    /// The solve over the selection ran to its end.
    Solved(least_squares::LeastSquaresReport),
    /// A satellite's line of sight left the augmentation ionosphere grid at a
    /// state the solve evaluated, a finite-difference probe or a trial point
    /// perhaps. The pass ends at the last iterate the solve accepted, the given
    /// state; the next pass selects there, and when the selection there is the
    /// same, takes RTKLIB's step, which evaluates no probe, so the next selection
    /// finds the crossing where `rescode` would.
    CoverageLost(DVector<f64>),
}

/// Whether `sat`, which has no model at `rx_ecef_m`, has one there with the
/// augmentation grid set aside: its line of sight left the grid, not its
/// ephemeris.
pub(crate) fn lost_grid_coverage(
    env: &SatModelEnv,
    inputs: &Prepared<'_>,
    sat: GnssSatelliteId,
    rx_ecef_m: [f64; 3],
    b_m: f64,
    p_meas_m: f64,
) -> bool {
    if !matches!(
        ionosphere_for(sat.system, inputs),
        SppIonosphere::SbasGrid(_)
    ) {
        return false;
    }
    let grid_free = SppIonosphere::Klobuchar(KlobucharCoeffs {
        alpha: [0.0; 4],
        beta: [0.0; 4],
    });
    sat_model_checked(env, sat, rx_ecef_m, b_m, p_meas_m, grid_free).is_ok()
}

/// The environment the SPP model reads for `inputs`.
pub(crate) fn model_env<'a>(
    eph: &'a dyn EphemerisSource,
    inputs: &'a SolveInputs,
    model: SppModelRecipe,
    placement: Option<&'a BTreeMap<GnssSatelliteId, f64>>,
) -> SatModelEnv<'a> {
    SatModelEnv {
        eph,
        t_rx_j2000_s: inputs.t_rx_j2000_s,
        receive_epoch: None,
        t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
        day_of_year: inputs.day_of_year,
        corrections: inputs.corrections,
        met: inputs.met.for_solve(),
        troposphere_model: inputs.troposphere_model,
        glonass_channels: &inputs.glonass_channels,
        model,
        pseudorange_code: inputs.pseudorange_code,
        placement_pseudoranges_m: placement,
    }
}

/// One trust-region solve over the satellites `used` with the fixed `weights`,
/// from `x0`. A used satellite whose line of sight leaves the augmentation grid
/// at a state the solve reaches ends the pass there; a used satellite whose
/// ephemeris is lost fails the solve.
#[allow(clippy::too_many_arguments)]
fn solve_selected(
    eph: &dyn EphemerisSource,
    inputs: &Prepared<'_>,
    model: SppModelRecipe,
    placement: Option<&BTreeMap<GnssSatelliteId, f64>>,
    linear_solve: SppTrustRegion,
    obs_by_id: &[(GnssSatelliteId, f64)],
    used: &[GnssSatelliteId],
    systems: &[GnssSystem],
    x0: DVector<f64>,
    weights: &[f64],
    receive_epoch: Option<crate::astro::time::ExactEpochQuery>,
    query_memo: Option<&RtklibPlacementQueryMemo>,
) -> Result<PassEnd, SppError> {
    // Agreement-track stopping thresholds (see the SPP_SOLVER_* constants).
    let opts = SolveOptions {
        gtol: SPP_SOLVER_GTOL,
        ftol: SPP_SOLVER_FTOL,
        xtol: SPP_SOLVER_XTOL,
        max_nfev: SPP_SOLVER_MAX_NFEV,
    };
    let n_used = used.len();
    let n_params = x0.len();
    // The least-squares solver's residual closure cannot return an error, so the
    // first satellite that has no model, and the state it had none at, are
    // recorded here, and the closure returns a non-finite residual, which stops
    // the solve at once.
    let lost = std::cell::RefCell::new(None::<(GnssSatelliteId, SatModelGap, DVector<f64>)>);
    let mut last_accepted: Option<DVector<f64>> = None;
    let result: Result<least_squares::LeastSquaresReport, least_squares::SolveError> =
        if let SppTrustRegion::Portable(linear_solve) = linear_solve {
            let residual = |x: &DVector<f64>| -> DVector<f64> {
                match residual_unweighted_placed_with_query_memo(
                    eph,
                    used,
                    obs_by_id,
                    x.as_slice(),
                    inputs,
                    model,
                    placement,
                    receive_epoch.clone(),
                    query_memo,
                ) {
                    Ok(r) => DVector::from_vec(r),
                    Err((sat, gap)) => {
                        let mut lost = lost.borrow_mut();
                        if lost.is_none() {
                            *lost = Some((sat, gap, x.clone()));
                        }
                        DVector::from_element(n_used, f64::NAN)
                    }
                }
            };
            let problem =
                LeastSquaresProblem::with_weights(&residual, x0, DVector::from_row_slice(weights));
            least_squares::solve_trf_observed(&problem, &opts, linear_solve, &mut |x| {
                last_accepted = Some(x.clone());
            })
        } else {
            use trust_region_least_squares::trf::{
                jacobian_2point, trf_no_bounds_with_options, JacobianLayout, TrfOptions,
                TrustRegionSubproblem,
            };

            let sqrt_weights: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();
            let eval_weighted = |x: &[f64], out: &mut Vec<f64>| {
                out.clear();
                match residual_unweighted_placed_with_query_memo(
                    eph,
                    used,
                    obs_by_id,
                    x,
                    inputs,
                    model,
                    placement,
                    receive_epoch.clone(),
                    query_memo,
                ) {
                    Ok(r) => {
                        out.extend(r.into_iter().zip(&sqrt_weights).map(|(v, &sw)| v * sw));
                    }
                    Err((sat, gap)) => {
                        let mut lost = lost.borrow_mut();
                        if lost.is_none() {
                            *lost = Some((sat, gap, DVector::from_row_slice(x)));
                        }
                        out.resize(n_used, f64::NAN);
                    }
                }
            };
            let mut fun = |x: &[f64], out: &mut Vec<f64>| eval_weighted(x, out);
            let mut scratch = Vec::new();
            let mut jac = |x: &[f64], f: &[f64], j: &mut Vec<f64>| {
                last_accepted = Some(DVector::from_row_slice(x));
                if jacobian_2point(&mut |p, out| eval_weighted(p, out), x, f, j, &mut scratch)
                    .is_err()
                {
                    j.clear();
                }
            };
            let trf_opts = TrfOptions {
                ftol: opts.ftol,
                xtol: opts.xtol,
                gtol: opts.gtol,
                max_nfev: Some(opts.max_nfev),
                ..TrfOptions::default()
            }
            .with_subproblem(match linear_solve {
                SppTrustRegion::NetlibScipy => TrustRegionSubproblem::SciPy,
                _ => TrustRegionSubproblem::default(),
            });
            trf_no_bounds_with_options(
                &mut fun,
                &mut jac,
                x0.as_slice(),
                &trust_region_least_squares::NetlibNumerics::without_contraction(),
                &trf_opts,
                JacobianLayout::RowMajor,
            )
            .map(|report| least_squares::LeastSquaresReport {
                x: DVector::from_vec(report.x),
                residual: DVector::from_vec(report.fun),
                cost: report.cost,
                jacobian: DMatrix::from_row_slice(n_used, n_params, &report.jac),
                optimality_inf: report.optimality,
                iterations: report.njev.saturating_sub(1),
                status: match report.status {
                    1 => Status::GradientTolerance,
                    2 => Status::CostTolerance,
                    3 | 4 => Status::StepTolerance,
                    _ => Status::MaxEvaluations,
                },
            })
            .map_err(|_| least_squares::SolveError::SingularJacobian)
        };
    // The recorded loss is the cause of the error the non-finite residual raised.
    if let Some((satellite, gap, x)) = lost.into_inner() {
        if matches!(gap, SatModelGap::MissingGroupDelay) {
            return Err(missing_group_delay_error());
        }
        let p_meas = obs_by_id
            .iter()
            .find(|(id, _)| *id == satellite)
            .map(|(_, p)| *p)
            .ok_or(SppError::EphemerisLost { satellite })?;
        let column = 3 + systems
            .iter()
            .position(|s| *s == clock_system(satellite.system, inputs.qzss_clock))
            .unwrap_or(0);
        let env = model_env(eph, inputs, model, placement);
        let rx = [x[0], x[1], x[2]];
        if lost_grid_coverage(&env, inputs, satellite, rx, x[column], p_meas) {
            if let Some(accepted) = last_accepted {
                return Ok(PassEnd::CoverageLost(accepted));
            }
        }
        return Err(SppError::EphemerisLost { satellite });
    }
    Ok(PassEnd::Solved(result?))
}

/// The weighted design `sqrt(W) H` of [`weighted_normal_matrix`], whose rank,
/// singular values and condition number are the geometry diagnostics of a
/// solution: the design RTKLIB `estpos` solves with, and the one the DOP and
/// covariance are formed from.
pub(crate) fn weighted_design(
    los: &[LineOfSight],
    clock_columns: &[usize],
    n_params: usize,
    weights: &[f64],
) -> Option<DMatrix<f64>> {
    if los.len() != clock_columns.len() || los.len() != weights.len() {
        return None;
    }
    let mut design = DMatrix::zeros(los.len(), n_params);
    for k in 0..los.len() {
        let row = design_row(los[k], clock_columns[k], n_params)?;
        let sqrt_weight = weights[k].sqrt();
        for (j, value) in row.iter().enumerate() {
            design[(k, j)] = sqrt_weight * value;
        }
    }
    Some(design)
}

/// Lines of sight and residuals, index-aligned to a set of used satellites.
type UsedGeometry = (Vec<LineOfSight>, Vec<f64>);

/// The lines of sight and residuals of the satellites `used` at `state`, for a
/// set the selection at `state` was not made for. `None` when a satellite's line
/// of sight has left the augmentation grid there.
fn evaluate_used(
    eph: &dyn EphemerisSource,
    inputs: &Prepared<'_>,
    model: SppModelRecipe,
    placement: Option<&BTreeMap<GnssSatelliteId, f64>>,
    used: &[GnssSatelliteId],
    state: &IterateState,
) -> Result<Option<UsedGeometry>, SppError> {
    let env = model_env(eph, inputs, model, placement);
    let mut los = Vec::with_capacity(used.len());
    let mut residuals_m = Vec::with_capacity(used.len());
    for &sat in used {
        let p_meas = usable_observations(&inputs.observations)
            .find(|o| o.satellite_id == sat)
            .map(|o| o.pseudorange_m)
            .ok_or(SppError::EphemerisLost { satellite: sat })?;
        let b = state.clock_m(clock_system(sat.system, inputs.qzss_clock));
        let ionosphere = ionosphere_for(sat.system, inputs);
        let m = match sat_model_checked(&env, sat, state.rx_ecef_m, b, p_meas, ionosphere) {
            Ok(m) => m,
            Err(SatModelGap::MissingGroupDelay) => return Err(missing_group_delay_error()),
            Err(_) => {
                if lost_grid_coverage(&env, inputs, sat, state.rx_ecef_m, b, p_meas) {
                    return Ok(None);
                }
                return Err(SppError::EphemerisLost { satellite: sat });
            }
        };
        los.push(m.line_of_sight);
        residuals_m.push(p_meas - m.p_hat_m);
    }
    Ok(Some((los, residuals_m)))
}

/// The satellite set a solution reports and the geometry it reports it with.
struct FinalSet {
    used: Vec<GnssSatelliteId>,
    rejected: Vec<RejectedSat>,
    weights: Vec<f64>,
    variances_m2: Vec<f64>,
    lines_of_sight: Vec<LineOfSight>,
    residuals_m: Vec<f64>,
}

/// Detects a repeated robust reweighting state with non-shrinking motion.
/// Position and clock coordinates must return within the configured outer
/// tolerance, while the selected observations, MAD scale, and effective
/// weights must repeat exactly. The latter are the inputs that determine the
/// next IRLS solve; position alone is not enough to establish a repeated state.
pub(crate) struct OuterCycleDetector<K> {
    states: Vec<OuterState<K>>,
}

pub(crate) struct OuterCycleSample<K> {
    pub(crate) position_m: [f64; 3],
    pub(crate) clocks_m: Vec<(OuterClockKey, f64)>,
    pub(crate) selection: K,
    pub(crate) scale_m: f64,
    pub(crate) weights: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OuterClockKey {
    Reference,
    System(GnssSystem),
    EpochReference {
        epoch_index: usize,
    },
    EpochSystem {
        epoch_index: usize,
        system: GnssSystem,
    },
}

struct OuterState<K> {
    sample: OuterCycleSample<K>,
    /// The step that led here; `None` for the warm start.
    step_m: Option<f64>,
}

impl<K: PartialEq> OuterCycleDetector<K> {
    /// Start from the warm-started state the reweighting begins at.
    pub(crate) fn new(sample: OuterCycleSample<K>) -> Self {
        Self {
            states: vec![OuterState {
                sample,
                step_m: None,
            }],
        }
    }

    /// Record the state an outer solve reached, by a step of `step_m`, and
    /// report whether it closes a cycle.
    pub(crate) fn closes_cycle(
        &mut self,
        sample: OuterCycleSample<K>,
        step_m: f64,
        tol_m: f64,
    ) -> bool {
        let closes = step_m.is_finite()
            && self.states.iter().rev().skip(1).any(|earlier| {
                let d = [
                    sample.position_m[0] - earlier.sample.position_m[0],
                    sample.position_m[1] - earlier.sample.position_m[1],
                    sample.position_m[2] - earlier.sample.position_m[2],
                ];
                let clock_distance = if earlier.sample.clocks_m.len() == sample.clocks_m.len()
                    && earlier
                        .sample
                        .clocks_m
                        .iter()
                        .zip(&sample.clocks_m)
                        .all(|((left_key, _), (right_key, _))| left_key == right_key)
                {
                    earlier
                        .sample
                        .clocks_m
                        .iter()
                        .zip(&sample.clocks_m)
                        .map(|((_, a), (_, b))| (a - b) * (a - b))
                        .sum::<f64>()
                        .sqrt()
                } else {
                    f64::INFINITY
                };
                earlier.sample.selection == sample.selection
                    && earlier.sample.scale_m.to_bits() == sample.scale_m.to_bits()
                    && earlier.sample.weights.len() == sample.weights.len()
                    && earlier
                        .sample
                        .weights
                        .iter()
                        .zip(&sample.weights)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                    && (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + clock_distance * clock_distance)
                        .sqrt()
                        < tol_m
                    && earlier
                        .step_m
                        .is_some_and(|earlier_step| step_m >= earlier_step)
            });
        self.states.push(OuterState {
            sample,
            step_m: Some(step_m),
        });
        closes
    }
}

pub(crate) fn outer_state_step_m(
    previous_position_m: [f64; 3],
    previous_clocks_m: &[(OuterClockKey, f64)],
    position_m: [f64; 3],
    clocks_m: &[(OuterClockKey, f64)],
) -> f64 {
    if previous_clocks_m.len() != clocks_m.len()
        || previous_clocks_m
            .iter()
            .zip(clocks_m)
            .any(|((left_key, _), (right_key, _))| left_key != right_key)
    {
        return f64::INFINITY;
    }
    let position_sq = (0..3)
        .map(|axis| {
            let delta = position_m[axis] - previous_position_m[axis];
            delta * delta
        })
        .sum::<f64>();
    let clocks_sq = previous_clocks_m
        .iter()
        .zip(clocks_m)
        .map(|((_, before), (_, after))| {
            let delta = after - before;
            delta * delta
        })
        .sum::<f64>();
    (position_sq + clocks_sq).sqrt()
}

pub(crate) fn outer_state_settled(
    state_step_m: f64,
    selection_stable: bool,
    tolerance_m: f64,
) -> bool {
    selection_stable && state_step_m < tolerance_m
}

pub(crate) fn spp_cycle_clocks(state: &IterateState) -> Vec<(OuterClockKey, f64)> {
    if state.clocks_m.is_empty() {
        vec![(OuterClockKey::Reference, state.reference_clock_m)]
    } else {
        state
            .clocks_m
            .iter()
            .map(|&(system, clock_m)| (OuterClockKey::System(system), clock_m))
            .collect()
    }
}

/// Invalid observations are reported by selection, before duplicate
/// validation. Only usable pseudoranges count toward distinct satellites,
/// consistently with the FDE entry point.
/// One pseudorange per satellite. Reject duplicates deterministically (by
/// the smallest repeated id) so the result can never depend on observation
/// order and the parameter-count check (`used < n_params`, where
/// `n_params = 3 + n_clocks`) counts distinct satellites.
fn reject_duplicate_observations(inputs: &SolveInputs) -> Result<(), SppError> {
    let mut ids: Vec<GnssSatelliteId> = usable_observations(&inputs.observations)
        .map(|o| o.satellite_id)
        .collect();
    ids.sort_unstable();
    if let Some(w) = ids.windows(2).find(|w| w[0] == w[1]) {
        return Err(SppError::DuplicateObservation { satellite: w[0] });
    }
    Ok(())
}

fn solve_tracked(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    model: SppModelRecipe,
    linear_solve: SppTrustRegion,
    placement_options: Option<SppPlacementOptions<'_>>,
    mut receive_epoch: Option<crate::astro::time::ExactEpochQuery>,
) -> Result<ReceiverSolution, SppError> {
    reject_duplicate_observations(inputs)?;
    let inputs = &Prepared::new(eph, inputs)?;
    let placement = placement_options.map(|options| options.pseudoranges_m);
    let beidou_if_bias_corrected =
        placement_options.is_some_and(|options| options.beidou_if_bias_corrected);

    // The default estimator, RTKLIB `estpos`. A robust solve reweights from its
    // solution with the trust-region estimator.
    let mut warm_start = None;
    let mut precise_fit = None;
    let mut capped_inputs = None;
    if matches!(linear_solve, SppTrustRegion::RtklibEstpos) {
        let precise = eph.supports_rtklib_precise_spp();
        let native = precise || eph.supports_rtklib_broadcast_spp();
        let (observations, gps_epoch) =
            estpos_observations(eph, inputs, receive_epoch.as_ref(), placement_options)?;
        let mut env = model_env(eph, inputs, model, placement);
        env.receive_epoch = receive_epoch.clone();
        let mut receive_j2000_s = inputs.t_rx_j2000_s;
        if let Some(epoch) = gps_epoch.filter(|_| precise) {
            env.receive_epoch = epoch.into_epoch_query();
            if let Some(query) = &env.receive_epoch {
                receive_j2000_s = query.j2000_seconds();
            }
            env.t_rx_second_of_day_s = epoch.second_of_day();
        }
        let config = estpos::EstposConfig {
            inputs,
            gps_time_of_week_s: if precise {
                gps_epoch.map_or(inputs.t_rx_second_of_day_s, RtklibEpoch::gps_time_of_week)
            } else {
                receive_gps_time_of_week_s(&env)
            },
            sbas_epoch_s: receive_j2000_s,
            atmosphere: estpos::Atmosphere::Inputs(&env),
            native_placement: native,
            qzss_clock: inputs.qzss_clock,
            elevation_mask_rad: ELEVATION_MASK_RAD,
            code: inputs.pseudorange_code,
        };
        let mut seed = [
            inputs.initial_guess[0],
            inputs.initial_guess[1],
            inputs.initial_guess[2],
        ];
        match estpos::estimate(&observations, None, &config, &mut seed) {
            Ok(end) => {
                if config.native_placement {
                    validate_estpos_dop(&end, config.elevation_mask_rad)?;
                }
                if !inputs.robust.is_some_and(|robust| robust.max_outer > 1) {
                    return estpos_solution(&end, &observations, &config, with_geodetic);
                }
                let used: Vec<_> = end.rows.iter().map(|row| row.id).collect();
                let systems = clock_systems(&used, inputs.qzss_clock);
                if !systems.iter().all(|&system| {
                    estpos::system_clock_m(&end.x, system, inputs.qzss_clock).is_finite()
                }) {
                    return Err(SppError::Singular(
                        least_squares::SolveError::SingularJacobian,
                    ));
                }
                warm_start = Some((end.x, systems, end.iterations));
                if precise || beidou_if_bias_corrected {
                    let source = PlacedPreciseSource::new(observations, eph.nequick_g_arithmetic());
                    let mut fit_inputs = inputs.clone();
                    fit_inputs.observations.truncate(rtklib::MAX_OBSERVATIONS);
                    for ob in &mut fit_inputs.observations {
                        if ob.pseudorange_m.is_finite() && ob.pseudorange_m > 0.0 {
                            if let Some(satellite) = source.satellites.get(&ob.satellite_id) {
                                ob.pseudorange_m = satellite.code_m;
                            }
                        }
                    }
                    fit_inputs.t_rx_j2000_s = receive_j2000_s;
                    fit_inputs.t_rx_second_of_day_s = env.t_rx_second_of_day_s;
                    receive_epoch = env.receive_epoch;
                    precise_fit = Some((source, fit_inputs));
                } else if native && inputs.observations.len() > rtklib::MAX_OBSERVATIONS {
                    let mut fit_inputs = inputs.clone();
                    fit_inputs.observations.truncate(rtklib::MAX_OBSERVATIONS);
                    capped_inputs = Some(fit_inputs);
                }
            }
            // The SBAS grid can lose coverage after a large position update.
            // The trust-region passes can reselect from their last accepted state.
            Err(estpos::EstposError::TooFewSatellites { iteration: 1.., .. })
                if !native && inputs.corrections.ionosphere && inputs.sbas_iono.is_some() => {}
            Err(error) => return Err(estpos_error(error)),
        }
    }
    let linear_solve = match linear_solve {
        SppTrustRegion::RtklibEstpos => SppTrustRegion::Netlib,
        solver => solver,
    };

    let (eph, inputs): (&dyn EphemerisSource, _) = match (&precise_fit, &capped_inputs) {
        (Some((source, fit_inputs)), _) => (source, fit_inputs),
        (None, Some(fit_inputs)) => (eph, fit_inputs),
        (None, None) => (eph, inputs),
    };
    let memo = TransmitStateMemo::new(eph, inputs.observations.len());
    let eph: &dyn EphemerisSource = &memo;
    let placement_query_memo = matches!(model.range, RangeRecipe::RtklibSatpossPseudorange)
        .then(|| RtklibPlacementQueryMemo::new(receive_epoch.as_ref(), inputs.t_rx_j2000_s));
    let placement_query_memo = placement_query_memo.as_ref();
    let receive_epoch_for_models = || {
        if placement_query_memo.is_some() && precise_fit.is_none() {
            None
        } else {
            receive_epoch.clone()
        }
    };
    let obs_by_id: Vec<(GnssSatelliteId, f64)> = usable_observations(&inputs.observations)
        .map(|o| (o.satellite_id, o.pseudorange_m))
        .collect();

    // RTKLIB `estpos` iterates `rescode` and a least-squares step: at each iterate
    // `rescode` selects the satellites (ephemeris, elevation mask, ionosphere
    // coverage, carrier), evaluates the corrections and the elevation variances,
    // and `estpos` takes the weighted least-squares step over the design
    // `[-e, 1]`, stopping once the step is below 1e-4 m and failing after `MAXITR`
    // iterations. Here every iterate is selected and weighted the same way. An
    // iterate whose selection is new runs the trust-region solve over it to that
    // selection's optimum, which brings a far or cold start close; an iterate whose
    // selection is the last one takes RTKLIB's step. The solve stops after the
    // first step below 1e-4 m, which it keeps, as `estpos` does.
    let mut state = IterateState::from_initial_guess(inputs.initial_guess);
    let mut iterations = 0usize;
    let mut passes = 0usize;
    // The satellites of the last pass, when its selection can end the solve.
    let mut last_used: Option<Vec<GnssSatelliteId>> = None;
    let settled = if let Some((x, systems, estpos_iterations)) = warm_start {
        state = IterateState::from_estpos(&x, &systems, inputs.qzss_clock);
        iterations = estpos_iterations;
        select_at_state(
            eph,
            inputs,
            model,
            placement,
            &state,
            receive_epoch_for_models(),
            placement_query_memo,
        )?
        .0
    } else {
        loop {
            let (sel, systems) = select_at_state(
                eph,
                inputs,
                model,
                placement,
                &state,
                receive_epoch_for_models(),
                placement_query_memo,
            )?;
            if last_used.as_ref() == Some(&sel.used) {
                // The selection holds: the step RTKLIB takes here, from this
                // iterate's residuals and weights.
                let columns = clock_columns(&sel.used, &systems, inputs.qzss_clock);
                let dx = selection_step(&sel, &columns, 3 + systems.len()).ok_or(
                    SppError::Singular(least_squares::SolveError::SingularJacobian),
                )?;
                if passes == MAX_SELECTION_PASSES {
                    return Err(SppError::SelectionUnsettled { passes });
                }
                let x = state.parameters(&systems) + DVector::from_row_slice(&dx);
                state.update(&systems, &x);
                passes += 1;
                iterations += 1;
                if rtklib_step_norm(&dx, &[(3, &systems)]) < SELECTION_STEP_TOL_M {
                    // `estpos` ends here and reports the selection it stepped with.
                    // The reported geometry is taken at the position reached: the
                    // selection there when it is the same one, else that selection's
                    // satellites evaluated there.
                    let post = select_at_with_query_memo(
                        eph,
                        inputs,
                        model,
                        placement,
                        state.rx_ecef_m,
                        &|system| state.clock_m(system),
                        receive_epoch_for_models(),
                        placement_query_memo,
                    )?;
                    if post.used == sel.used {
                        break post;
                    }
                    if let Some((lines_of_sight, residuals_m)) =
                        evaluate_used(eph, inputs, model, placement, &sel.used, &state)?
                    {
                        break Selection {
                            lines_of_sight,
                            residuals_m,
                            ..sel
                        };
                    }
                    // A satellite left the augmentation grid with the last step: the
                    // selection changed.
                    last_used = None;
                    continue;
                }
                last_used = Some(sel.used);
                continue;
            }
            if passes == MAX_SELECTION_PASSES {
                return Err(SppError::SelectionUnsettled { passes });
            }
            // A new selection: the trust-region solve over it, from this iterate. Its
            // pass cannot end the solve; the next iterate is selected again.
            let end = solve_selected(
                eph,
                inputs,
                model,
                placement,
                linear_solve,
                &obs_by_id,
                &sel.used,
                &systems,
                state.parameters(&systems),
                &sel.weights,
                receive_epoch_for_models(),
                placement_query_memo,
            )?;
            passes += 1;
            match end {
                PassEnd::Solved(report) => {
                    iterations += report.iterations;
                    state.update(&systems, &report.x);
                    last_used = Some(sel.used);
                }
                PassEnd::CoverageLost(x) => {
                    // The last accepted iterate: its selection, if the same, is stepped
                    // from rather than solved again.
                    state.update(&systems, &x);
                    last_used = Some(sel.used);
                }
            }
        }
    };

    let mut status = Status::SelectionSettled;
    let mut outer_iterations = 0usize;
    let mut final_robust_scale_m: Option<f64> = None;
    let mut final_set = FinalSet {
        used: settled.used,
        rejected: settled.rejected,
        weights: settled.weights,
        variances_m2: settled.variances_m2,
        lines_of_sight: settled.lines_of_sight,
        residuals_m: settled.residuals_m,
    };

    // Outer Huber/IRLS reweighting loop, ONLY on the robust path, warm-started
    // from the settled solve above. Each iteration takes the selection at the
    // current state, derives a floored MAD scale from its residuals, builds the
    // effective weight vector `weight * huber(r_i / s)` index-aligned
    // to that selection, and re-solves from the current state. It settles when the
    // keyed position-and-clock step drops below `outer_tol_m` and the selection
    // at the new state is the one solved with; a solve whose budget runs out
    // first ends with [`Status::OuterBudgetExhausted`] and has not converged. The reported set is
    // the one the last solve used, at the state it reached, with its effective
    // weights.
    if let Some(rc) = inputs.robust {
        let (mut sel, mut systems) = select_at_state(
            eph,
            inputs,
            model,
            placement,
            &state,
            receive_epoch_for_models(),
            placement_query_memo,
        )?;
        let mut settled = false;
        let mut oscillated = false;
        let initial_scale =
            mad_scale(&sel.residuals_m, rc.scale_floor_m).map_err(map_robust_error)?;
        let initial_weights: Vec<f64> = sel
            .residuals_m
            .iter()
            .zip(sel.weights.iter())
            .map(|(&r, &base)| base * huber_weight(r / initial_scale, rc.huber_k))
            .collect();
        let initial_clocks = spp_cycle_clocks(&state);
        let mut cycles = OuterCycleDetector::new(OuterCycleSample {
            position_m: state.rx_ecef_m,
            clocks_m: initial_clocks,
            selection: sel.used.clone(),
            scale_m: initial_scale,
            weights: initial_weights,
        });
        // How the last solve ended; a least-squares step ends at its own target.
        let mut last_inner = Status::SelectionSettled;
        // After a coverage loss the selection at the last accepted iterate, when it
        // is the one solved over, is stepped from rather than solved again.
        let mut step_next = false;
        for _ in 0..rc.max_outer.saturating_sub(1) {
            let scale = mad_scale(&sel.residuals_m, rc.scale_floor_m).map_err(map_robust_error)?;
            let eff: Vec<f64> = sel
                .residuals_m
                .iter()
                .zip(sel.weights.iter())
                .map(|(&r, &bw)| bw * huber_weight(r / scale, rc.huber_k))
                .collect();
            let prev_rx = state.rx_ecef_m;
            let prev_clocks = spp_cycle_clocks(&state);
            outer_iterations += 1;
            if step_next {
                step_next = false;
                let columns = clock_columns(&sel.used, &systems, inputs.qzss_clock);
                let dx = weighted_normal_step(
                    &sel.lines_of_sight,
                    &columns,
                    3 + systems.len(),
                    &eff,
                    &sel.residuals_m,
                )
                .ok_or(SppError::Singular(
                    least_squares::SolveError::SingularJacobian,
                ))?;
                let x = state.parameters(&systems) + DVector::from_row_slice(&dx);
                state.update(&systems, &x);
                iterations += 1;
                last_inner = Status::SelectionSettled;
            } else {
                match solve_selected(
                    eph,
                    inputs,
                    model,
                    placement,
                    linear_solve,
                    &obs_by_id,
                    &sel.used,
                    &systems,
                    state.parameters(&systems),
                    &eff,
                    receive_epoch_for_models(),
                    placement_query_memo,
                )? {
                    PassEnd::Solved(report) => {
                        iterations += report.iterations;
                        last_inner = report.status;
                        state.update(&systems, &report.x);
                    }
                    PassEnd::CoverageLost(x) => {
                        // The last accepted iterate, reported with the selection and
                        // weights there until a reweighted solve or step
                        // replaces them.
                        state.update(&systems, &x);
                        let (next, next_systems) = select_at_state(
                            eph,
                            inputs,
                            model,
                            placement,
                            &state,
                            receive_epoch_for_models(),
                            placement_query_memo,
                        )?;
                        step_next = next.used == sel.used;
                        final_set = FinalSet {
                            used: next.used.clone(),
                            rejected: next.rejected.clone(),
                            weights: next.weights.clone(),
                            variances_m2: next.variances_m2.clone(),
                            lines_of_sight: next.lines_of_sight.clone(),
                            residuals_m: next.residuals_m.clone(),
                        };
                        final_robust_scale_m = None;
                        sel = next;
                        systems = next_systems;
                        continue;
                    }
                }
            }
            // Full keyed position-and-clock step between outer solves.
            let solved_clocks = spp_cycle_clocks(&state);
            let state_step =
                outer_state_step_m(prev_rx, &prev_clocks, state.rx_ecef_m, &solved_clocks);
            let (next, next_systems) = select_at_state(
                eph,
                inputs,
                model,
                placement,
                &state,
                receive_epoch_for_models(),
                placement_query_memo,
            )?;
            let same_set = next.used == sel.used;
            let solved_geometry = if same_set {
                Some((next.lines_of_sight.clone(), next.residuals_m.clone()))
            } else {
                evaluate_used(eph, inputs, model, placement, &sel.used, &state)?
            };
            (final_set, final_robust_scale_m) = match solved_geometry {
                Some((lines_of_sight, residuals_m)) => (
                    FinalSet {
                        used: sel.used,
                        rejected: sel.rejected,
                        weights: eff,
                        variances_m2: sel.variances_m2,
                        lines_of_sight,
                        residuals_m,
                    },
                    Some(scale),
                ),
                // A satellite left the augmentation grid: report the selection and
                // weights at the state reached.
                None => (
                    FinalSet {
                        used: next.used.clone(),
                        rejected: next.rejected.clone(),
                        weights: next.weights.clone(),
                        variances_m2: next.variances_m2.clone(),
                        lines_of_sight: next.lines_of_sight.clone(),
                        residuals_m: next.residuals_m.clone(),
                    },
                    None,
                ),
            };
            sel = next;
            systems = next_systems;
            if outer_state_settled(state_step, same_set, rc.outer_tol_m) {
                settled = true;
                break;
            }
            let scale = mad_scale(&sel.residuals_m, rc.scale_floor_m).map_err(map_robust_error)?;
            let weights: Vec<f64> = sel
                .residuals_m
                .iter()
                .zip(sel.weights.iter())
                .map(|(&r, &base)| base * huber_weight(r / scale, rc.huber_k))
                .collect();
            if cycles.closes_cycle(
                OuterCycleSample {
                    position_m: state.rx_ecef_m,
                    clocks_m: solved_clocks,
                    selection: sel.used.clone(),
                    scale_m: scale,
                    weights,
                },
                state_step,
                rc.outer_tol_m,
            ) {
                oscillated = true;
                break;
            }
        }
        status = if outer_iterations == 0 {
            Status::SelectionSettled
        } else if !solve_converged(last_inner) {
            last_inner
        } else if settled {
            Status::SelectionSettled
        } else if oscillated {
            Status::OuterOscillation
        } else {
            Status::OuterBudgetExhausted
        };
    }

    assemble_solution(
        inputs,
        with_geodetic,
        model,
        final_set,
        state.rx_ecef_m,
        &|system| state.clock_m(system),
        None,
        status,
        iterations,
        outer_iterations,
        final_robust_scale_m,
    )
}

/// The reported solution for the satellite set `final_set` at `position_m`, with
/// the clock `clock_m` gives each system. The position covariance is `covariance`
/// where the estimator formed it, and `(H^T W H)^-1` of the reported set otherwise.
#[allow(clippy::too_many_arguments)]
fn assemble_solution(
    inputs: &Prepared<'_>,
    with_geodetic: bool,
    model: SppModelRecipe,
    final_set: FinalSet,
    position_m: [f64; 3],
    clock_m: &dyn Fn(GnssSystem) -> f64,
    estpos: Option<&estpos::EstposEnd>,
    status: Status,
    iterations: usize,
    outer_iterations: usize,
    final_robust_scale_m: Option<f64>,
) -> Result<ReceiverSolution, SppError> {
    // The clock columns of the reported set: the systems it was solved with.
    let systems = clock_systems(&final_set.used, inputs.qzss_clock);
    let n_clocks = systems.len();
    let mut xs = position_m.to_vec();
    xs.extend(systems.iter().map(|&system| clock_m(system)));
    if !xs.iter().all(|v| v.is_finite()) {
        return Err(SppError::Singular(
            least_squares::SolveError::SingularJacobian,
        ));
    }
    let position = ItrfPositionM::new(xs[0], xs[1], xs[2]).expect("valid ITRF position");
    let rx_clock_s = xs[3] / C_M_S;
    // One receiver clock (seconds) per system, in the same order as the state's
    // clock parameters. The first equals `rx_clock_s` (the reference system).
    let system_clocks_s: Vec<(GnssSystem, f64)> = systems
        .iter()
        .enumerate()
        .map(|(i, &sys)| (sys, xs[3 + i] / C_M_S))
        .collect();
    let geo = if estpos.is_some() {
        crate::estimation::substrate::frames::rtklib_ecef2pos(position_m)
    } else {
        geodetic_from_ecef(model.frame, position_m)
    };
    let geodetic = with_geodetic.then_some(geo);

    // DOP and covariance from the reported geometry: the line-of-sight unit
    // vectors to the satellite positions the ranges were formed from. The DOP is the
    // geometry's alone, every row at unit weight, as RTKLIB `dops` forms it; the
    // covariance is `(H^T W H)^-1` with the reported weights, the inverse
    // pseudorange variances, which is RTKLIB `estpos`'s `Q` in square metres. The
    // DOP inverts the (3 + n_systems) normal matrix, one clock column per GNSS, as
    // NumPy's `linalg.inv` does; a single-system solve has one clock column.
    let columns = clock_columns(&final_set.used, &systems, inputs.qzss_clock);
    let clock_index: Vec<usize> = columns.iter().map(|column| column - 3).collect();
    let los = &final_set.lines_of_sight;
    let unit_weights = vec![1.0_f64; los.len()];
    // `systems` is the clock-column ordering: `clock_index[k] ==
    // systems.position(clock system of sat k)`, so `systems[c]` owns clock column
    // `c` (the same ordering `system_clocks_s` uses). The multi-system path is
    // handed that mapping and returns `Dop::system_tdops` already GNSS-tagged; the
    // single-system `dop` carries no constellation identity, so tag its lone
    // clock here with the one system in the solve.
    let rtklib_single_clock_dop = if let Some(end) = estpos {
        crate::dop::try_dop_rtklib_iter(end.rows.iter().map(|row| row.azel_rad), ELEVATION_MASK_RAD)
            .ok()
    } else {
        dop(los, &unit_weights, geo).ok()
    };
    let dop_result = if n_clocks == 1 {
        rtklib_single_clock_dop.clone().map(|mut d| {
            d.system_tdops = vec![(systems[0], d.tdop)];
            d
        })
    } else {
        dop_multi(los, &clock_index, &systems, n_clocks, &unit_weights, geo).ok()
    };
    let n_params = xs.len();
    // The geometry diagnostics of the reported design, `sqrt(W) [-e, 1]` at the
    // reported position with the reported weights.
    let jacobian = weighted_design(los, &columns, n_params, &final_set.weights).ok_or(
        SppError::Singular(least_squares::SolveError::SingularJacobian),
    )?;
    let jacobian_svd = portable::svd(&jacobian, false, false);
    let singular_values: Vec<f64> = jacobian_svd
        .singular_values
        .iter()
        .map(|value| value.0)
        .collect();
    let diagnostics =
        singular_value_diagnostics(&singular_values, jacobian.nrows(), jacobian.ncols());
    if diagnostics.rank < n_params || dop_result.is_none() {
        return Err(SppError::Singular(
            least_squares::SolveError::SingularJacobian,
        ));
    }
    let gdop = dop_result
        .as_ref()
        .expect("full-rank SPP geometry has DOP")
        .gdop;
    // The solution's per-system TDOPs come straight from the now-tagged
    // `Dop::system_tdops`; empty when the converged geometry is rank-deficient.
    let system_tdops: Vec<(GnssSystem, f64)> = dop_result
        .as_ref()
        .map(|d| d.system_tdops.clone())
        .unwrap_or_default();
    let position_covariance = match estpos {
        Some(end) => {
            let ecef_m2 = core::array::from_fn(|i| core::array::from_fn(|j| end.covariance[i][j]));
            crate::dop::rotate_covariance_ecef_to_enu_m2(ecef_m2, geo)
                .ok()
                .map(|enu_m2| PositionCovariance { ecef_m2, enu_m2 })
        }
        None => spp_position_covariance(los, &columns, n_params, &final_set.weights, geo),
    }
    .ok_or(SppError::Singular(
        least_squares::SolveError::SingularJacobian,
    ))?;

    let converged = solve_converged(status);
    let metadata_used_count = final_set.used.len();
    let metadata_redundancy = redundancy(&systems, metadata_used_count);
    let geometry_quality = classify(
        diagnostics.rank,
        n_params,
        metadata_redundancy as i32,
        diagnostics.condition_number,
        gdop,
        false,
        GeometryQualityThresholds::default(),
    );

    let ionosphere_models = inputs.applied_at(&final_set.used, geo)?;

    Ok(ReceiverSolution {
        position,
        geodetic,
        rx_clock_s,
        rx_clock_drift_s_s: None,
        system_clocks_s,
        dop: dop_result,
        rtklib_single_clock_dop,
        system_tdops,
        position_covariance,
        residuals_m: final_set.residuals_m,
        pseudorange_variances_m2: final_set.variances_m2,
        weights: final_set.weights,
        used_sats: final_set.used,
        rejected_sats: final_set.rejected,
        extrapolated_sats: Vec::new(),
        geometry_quality,
        ionosphere_models,
        metadata: SolutionMetadata {
            iterations,
            converged,
            status,
            ionosphere_applied: inputs.corrections.ionosphere,
            troposphere_applied: inputs.corrections.troposphere,
            outer_iterations,
            final_robust_scale_m,
            used_count: metadata_used_count,
            systems,
            redundancy: metadata_redundancy,
            raim_checkable: metadata_redundancy >= 1,
            ut1_degraded: None,
        },
        estpos_diagnostics: None,
    })
}

/// RTKLIB's satellite-number order: GPS, GLONASS, Galileo, QZSS, BeiDou, NavIC,
/// SBAS, then PRN, the order RTKLIB `sortobs` leaves an epoch's observations in.
pub(crate) fn rtklib_satellite_order(satellite: GnssSatelliteId) -> (u8, u8) {
    let system = match satellite.system {
        GnssSystem::Gps => 0,
        GnssSystem::Glonass => 1,
        GnssSystem::Galileo => 2,
        GnssSystem::Qzss => 3,
        GnssSystem::BeiDou => 4,
        GnssSystem::Navic => 5,
        GnssSystem::Sbas => 6,
    };
    (system, satellite.prn)
}

/// Rows for broadcast `satposs`. A standalone zero keeps its slot, but
/// a usable code takes precedence over a zero for the same satellite.
/// Duplicate usable codes are an input error checked before placement.
pub(crate) fn estpos_rows(observations: &[Observation]) -> Vec<Observation> {
    let mut ordered: Vec<_> = observations
        .iter()
        .copied()
        .filter(|ob| ob.pseudorange_m.is_finite() && ob.pseudorange_m >= 0.0)
        .collect();
    ordered.sort_by_key(|ob| {
        (
            rtklib_satellite_order(ob.satellite_id),
            ob.pseudorange_m == 0.0,
        )
    });
    ordered.dedup_by(|later, first| {
        later.satellite_id == first.satellite_id && later.pseudorange_m == 0.0
    });
    ordered
}

/// Observations in RTKLIB's satellite order, placed at transmission.
fn estpos_observations(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    receive_epoch: Option<&crate::astro::time::ExactEpochQuery>,
    placement: Option<SppPlacementOptions<'_>>,
) -> Result<(Vec<estpos::EstposObservation>, Option<RtklibEpoch>), SppError> {
    let selection_epoch = receive_epoch
        .cloned()
        .or_else(|| ExactEpoch::from_binary_j2000_seconds(inputs.t_rx_j2000_s));
    let gps_epoch = selection_epoch
        .as_ref()
        .and_then(RtklibEpoch::from_epoch_query)
        .and_then(|epoch| {
            if eph.supports_rtklib_precise_spp() {
                epoch.at_second_of_day_preserving_fraction(
                    inputs.t_rx_second_of_day_s,
                    receive_epoch,
                )
            } else if receive_epoch.is_none() && eph.supports_rtklib_broadcast_spp() {
                // Keep placement and record selection at `t_rx_j2000_s` when
                // `t_rx_second_of_day_s` disagrees (such as its default `0.0`).
                // When both fields name the exact same binary64 instant, retain
                // `t_rx_second_of_day_s`'s finer sub-second fraction so
                // consistent fractional-second GPST epochs match RTKLIB.
                Some(
                    epoch
                        .at_second_of_day(inputs.t_rx_second_of_day_s)
                        .filter(|candidate| {
                            let (whole, frac) = candidate.parts();
                            whole as f64 + frac == inputs.t_rx_j2000_s
                        })
                        .unwrap_or(epoch),
                )
            } else {
                Some(epoch)
            }
        });
    let observations =
        estpos_observations_at_epoch(eph, inputs, selection_epoch.as_ref(), gps_epoch, placement)?;
    Ok((observations, gps_epoch))
}

fn estpos_observations_at_epoch(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    selection_epoch: Option<&crate::astro::time::ExactEpochQuery>,
    gps_epoch: Option<RtklibEpoch>,
    placement: Option<SppPlacementOptions<'_>>,
) -> Result<Vec<estpos::EstposObservation>, SppError> {
    let precise = eph.supports_rtklib_precise_spp();
    let native = precise || eph.supports_rtklib_broadcast_spp();
    let rows = if native {
        &inputs.observations[..inputs.observations.len().min(rtklib::MAX_OBSERVATIONS)]
    } else {
        &inputs.observations
    };
    let ordered = estpos_rows(rows);
    // satposs writes a fallback clock's variance to the first row of the epoch,
    // which rescode drops when it has no usable code.
    let first_row_usable = ordered.first().is_some_and(|ob| ob.pseudorange_m > 0.0);
    let mut observations: Vec<estpos::EstposObservation> = Vec::with_capacity(ordered.len());
    for observation in ordered.into_iter().filter(|ob| ob.pseudorange_m > 0.0) {
        let sat = observation.satellite_id;
        let placement_m = placement
            .and_then(|options| options.pseudoranges_m.get(&sat).copied())
            .unwrap_or(observation.pseudorange_m);
        if !native {
            let satellite =
                placed_from_source(eph, inputs, &observation, selection_epoch, placement_m)?;
            observations.push(estpos::EstposObservation { id: sat, satellite });
            continue;
        }
        let placed = match gps_epoch {
            Some(epoch) => eph.try_rtklib_placed_satellite_for_code(
                sat,
                epoch,
                placement_m,
                inputs.pseudorange_code,
            )?,
            None => None,
        };
        let missing_delay = placed.is_some_and(|state| match inputs.pseudorange_code {
            PseudorangeCode::SingleFrequency => state.code_delay_m.is_nan(),
            PseudorangeCode::IonosphereFree => {
                sat.system == GnssSystem::BeiDou
                    && !placement.is_some_and(|options| options.beidou_if_bias_corrected)
                    && state.beidou_if_code_delay_m.is_nan()
            }
        });
        if missing_delay {
            return Err(missing_group_delay_error());
        }
        let satellite = placed
            .map(|placed| estpos::EstposSatellite {
                position_m: placed.position_m,
                clock_s: placed.clock_s,
                variance_m2: placed.variance_m2,
                unhealthy: placed.unhealthy,
                code_m: match inputs.pseudorange_code {
                    PseudorangeCode::SingleFrequency => {
                        observation.pseudorange_m - placed.code_delay_m
                    }
                    PseudorangeCode::IonosphereFree
                        if sat.system == GnssSystem::BeiDou
                            && !placement
                                .is_some_and(|options| options.beidou_if_bias_corrected) =>
                    {
                        observation.pseudorange_m - placed.beidou_if_code_delay_m
                    }
                    PseudorangeCode::IonosphereFree => observation.pseudorange_m,
                },
                carrier_hz: if sat.system == GnssSystem::Glonass
                    && (inputs.corrections.ionosphere || placed.carrier_hz == 0.0)
                {
                    estpos_iono_frequency_hz(sat, inputs)
                } else {
                    placed.carrier_hz
                },
            })
            .ok_or(RejectionReason::NoEphemeris);
        observations.push(estpos::EstposObservation { id: sat, satellite });
        if first_row_usable && placed.is_some_and(|placed| placed.used_fallback_clock) {
            if let Ok(first) = observations[0].satellite.as_mut() {
                first.variance_m2 = 900.0;
            }
        }
    }
    Ok(observations)
}

fn placed_from_source(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    observation: &Observation,
    selection_epoch: Option<&crate::astro::time::ExactEpochQuery>,
    placement_m: f64,
) -> Result<Result<estpos::EstposSatellite, RejectionReason>, SppError> {
    let sat = observation.satellite_id;
    let Some(selection_epoch) = selection_epoch else {
        return Ok(Err(RejectionReason::NoEphemeris));
    };
    let Some(clock_epoch) = RtklibPlacementClockEpoch::new(selection_epoch, placement_m / C_M_S)
    else {
        return Ok(Err(RejectionReason::NoEphemeris));
    };
    let placement_clock_s = match eph.try_transmit_epoch_clock_for_code_at_epoch_query(
        sat,
        &clock_epoch.query,
        selection_epoch,
        inputs.pseudorange_code,
    ) {
        Ok(Some(clock)) => clock.value,
        Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
            return Err(missing_group_delay_error());
        }
        Ok(None) | Err(_) => return Ok(Err(RejectionReason::NoEphemeris)),
    };
    let Some(transmit) = clock_epoch.transmit_epoch(placement_clock_s) else {
        return Ok(Err(RejectionReason::NoEphemeris));
    };
    let (position_m, clock_s, group_delay_s) = match eph
        .try_position_clock_code_delay_selected_at_epoch_query(
            sat,
            &transmit,
            selection_epoch,
            inputs.pseudorange_code,
        ) {
        Ok(Some(state)) => state.value,
        Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
            return Err(missing_group_delay_error());
        }
        _ => {
            return Ok(Err(eph
                .ssr_correction_source()
                .and_then(|ssr| {
                    ssr.correction_size_refusal_at_epoch_query(sat, &transmit, selection_epoch)
                })
                .map_or(
                    RejectionReason::NoEphemeris,
                    RejectionReason::SsrCorrectionExceedsLimit,
                )));
        }
    };
    let clock_s = match eph.clock_relativity_for_state_at_epoch_query(sat, &transmit, position_m) {
        ClockRelativity::NotApplicable => clock_s,
        ClockRelativity::Term(relativity_s) => clock_s + relativity_s,
        ClockRelativity::Unavailable => return Ok(Err(RejectionReason::NoEphemeris)),
    };
    if group_delay_s.is_some_and(f64::is_nan) {
        return Err(missing_group_delay_error());
    }
    let code_m = match group_delay_s {
        Some(group_delay_s) => observation.pseudorange_m - group_delay_s * C_M_S,
        _ => observation.pseudorange_m,
    };
    Ok(Ok(estpos::EstposSatellite {
        position_m,
        clock_s,
        variance_m2: eph.ephemeris_variance_for_code_at_epoch_query(
            sat,
            &transmit,
            selection_epoch,
            inputs.pseudorange_code,
        ),
        unhealthy: false,
        code_m,
        carrier_hz: if sat.system == GnssSystem::BeiDou {
            eph.beidou_spp_carrier_hz()
        } else {
            estpos_iono_frequency_hz(sat, inputs)
        },
    }))
}

/// States and corrected codes placed once for a robust precise fit.
struct PlacedPreciseSource {
    satellites: BTreeMap<GnssSatelliteId, estpos::EstposSatellite>,
    nequick_g_arithmetic: NequickGArithmetic,
}

impl PlacedPreciseSource {
    fn new(
        observations: Vec<estpos::EstposObservation>,
        nequick_g_arithmetic: NequickGArithmetic,
    ) -> Self {
        Self {
            satellites: observations
                .into_iter()
                .filter_map(|observation| {
                    let satellite = observation.satellite.ok()?;
                    (!satellite.rtklib_excluded() && satellite.variance_m2 >= 0.0)
                        .then_some((observation.id, satellite))
                })
                .collect(),
            nequick_g_arithmetic,
        }
    }
}

impl EphemerisSource for PlacedPreciseSource {
    fn nequick_g_arithmetic(&self) -> NequickGArithmetic {
        self.nequick_g_arithmetic
    }

    fn beidou_spp_carrier_hz(&self) -> f64 {
        self.satellites
            .iter()
            .find_map(|(sat, state)| (sat.system == GnssSystem::BeiDou).then_some(state.carrier_hz))
            .unwrap_or(crate::constants::F_B1I_HZ)
    }

    fn query_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(crate::astro::time::TimeScale::Gpst)
    }

    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        _t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let state = self.satellites.get(&sat)?;
        Some((state.position_m, state.clock_s))
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        _t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> f64 {
        self.satellites
            .get(&sat)
            .map_or(0.0, |state| state.variance_m2)
    }
}

fn estpos_iono_frequency_hz(sat: GnssSatelliteId, inputs: &SolveInputs) -> f64 {
    // Without correction, an unresolved channel uses the L1 variance.
    let fallback_hz = if inputs.corrections.ionosphere {
        0.0
    } else {
        F_L1_HZ
    };
    spp_iono_frequency_hz(sat, &inputs.glonass_channels).unwrap_or(fallback_hz)
}

fn estpos_error(error: estpos::EstposError) -> SppError {
    match error {
        estpos::EstposError::TooFewSatellites { used, required, .. } => {
            SppError::TooFewSatellites { used, required }
        }
        estpos::EstposError::Singular => {
            SppError::Singular(least_squares::SolveError::SingularJacobian)
        }
        estpos::EstposError::IterationLimit => SppError::SelectionUnsettled {
            passes: MAX_SELECTION_PASSES,
        },
    }
}

fn validate_estpos_dop(end: &estpos::EstposEnd, elevation_mask_rad: f64) -> Result<(), SppError> {
    end.validated_dop(elevation_mask_rad)
        .map(|_| ())
        .ok_or(SppError::Singular(
            least_squares::SolveError::InvalidInput {
                field: "SPP GDOP",
                reason: "outside RTKLIB's accepted range",
            },
        ))
}

/// An epoch placed once by `satposs`. Every `raim_fde` candidate
/// keeps the original placement and variance of the rows it still contains.
pub(crate) struct EstposEpoch<'a> {
    eph: &'a dyn EphemerisSource,
    observations: Vec<estpos::EstposObservation>,
    gps_time_of_week_s: f64,
    sbas_epoch_s: f64,
    precise_env_epoch: Option<RtklibEpoch>,
    /// The ionosphere the solves of the epoch take from the source.
    ionosphere: ionosphere::ProductIonosphere,
    ut1_departure: Option<crate::astro::time::DegradeReason>,
}

impl<'a> EstposEpoch<'a> {
    pub(crate) fn place(
        eph: &'a dyn EphemerisSource,
        inputs: &SolveInputs,
    ) -> Result<Self, SppError> {
        validate_solve_inputs(inputs)?;
        reject_duplicate_observations(inputs)?;
        let ionosphere = ionosphere::product_ionosphere(eph, inputs);
        Prepared::with_product(inputs, &ionosphere)?;
        let tracked = Ut1TrackedSource::new(eph);
        let precise = eph.supports_rtklib_precise_spp();
        let (observations, gps_epoch) = estpos_observations(&tracked, inputs, None, None)?;
        let mut env = model_env(eph, inputs, SppModelRecipe::reference(), None);
        let mut sbas_epoch_s = inputs.t_rx_j2000_s;
        let precise_env_epoch = gps_epoch.filter(|_| precise);
        if let Some(epoch) = precise_env_epoch {
            env.receive_epoch = epoch.into_epoch_query();
            if let Some(query) = &env.receive_epoch {
                sbas_epoch_s = query.j2000_seconds();
            }
            env.t_rx_second_of_day_s = epoch.second_of_day();
        }
        if let Some(reason) = tracked.refusal() {
            return Err(SppError::Ut1OutsideCoverage(reason));
        }
        Ok(Self {
            eph,
            observations,
            gps_time_of_week_s: if precise {
                gps_epoch.map_or(inputs.t_rx_second_of_day_s, RtklibEpoch::gps_time_of_week)
            } else {
                receive_gps_time_of_week_s(&env)
            },
            sbas_epoch_s,
            precise_env_epoch,
            ionosphere,
            ut1_departure: tracked.departure(),
        })
    }

    /// Solve the placed subset from `seed`. On convergence `estpos` updates
    /// the seed before checking GDOP. The error flag admits exclusion after
    /// an estimator failure, including a row shortage that depends on `seed`.
    pub(crate) fn solve(
        &self,
        inputs: &SolveInputs,
        with_geodetic: bool,
        seed: &mut [f64; 3],
    ) -> Result<ReceiverSolution, (SppError, bool)> {
        let inputs =
            &Prepared::with_product(inputs, &self.ionosphere).map_err(|error| (error, false))?;
        let kept: BTreeSet<_> = usable_observations(&inputs.observations)
            .map(|observation| observation.satellite_id)
            .collect();
        let observations: Vec<_> = self
            .observations
            .iter()
            .filter(|observation| kept.contains(&observation.id))
            .copied()
            .collect();
        let mut env = model_env(self.eph, inputs, SppModelRecipe::reference(), None);
        if let Some(epoch) = self.precise_env_epoch {
            env.receive_epoch = epoch.into_epoch_query();
            env.t_rx_second_of_day_s = epoch.second_of_day();
        }
        let config = estpos::EstposConfig {
            inputs,
            gps_time_of_week_s: self.gps_time_of_week_s,
            sbas_epoch_s: self.sbas_epoch_s,
            atmosphere: estpos::Atmosphere::Inputs(&env),
            native_placement: true,
            qzss_clock: inputs.qzss_clock,
            elevation_mask_rad: ELEVATION_MASK_RAD,
            code: inputs.pseudorange_code,
        };
        let end = estpos::estimate(&observations, None, &config, seed).map_err(|error| {
            let search = !matches!(
                error,
                estpos::EstposError::TooFewSatellites { iteration: 0, .. }
            ) || estpos::can_start_at_geocentre(&observations, &config);
            (estpos_error(error), search)
        })?;
        validate_estpos_dop(&end, config.elevation_mask_rad).map_err(|error| (error, true))?;
        let mut solution = estpos_solution(&end, &observations, &config, with_geodetic)
            .map_err(|error| (error, false))?;
        solution.metadata.ut1_degraded = self.ut1_departure;
        solution.extrapolated_sats = extrapolated_sats(
            self.eph,
            inputs.t_rx_j2000_s,
            &inputs.observations,
            None,
            &solution.used_sats,
        );
        Ok(solution)
    }
}

/// The solution RTKLIB `estpos` reached: the position and clocks after its last
/// update, and the satellites, residuals, variances and covariance of its last
/// iterate, as `pntpos` reports them.
fn estpos_solution(
    end: &estpos::EstposEnd,
    observations: &[estpos::EstposObservation],
    config: &estpos::EstposConfig<'_>,
    with_geodetic: bool,
) -> Result<ReceiverSolution, SppError> {
    let inputs = config.inputs;
    let considered = if config.native_placement {
        &inputs.observations[..inputs.observations.len().min(rtklib::MAX_OBSERVATIONS)]
    } else {
        &inputs.observations
    };
    let mut rows = end.rows.clone();
    rows.sort_by_key(|row| row.id);
    let mut rejected: Vec<(RejectedSat, u64)> = end
        .rejected
        .iter()
        .map(|&(index, reason)| {
            let id = observations[index].id;
            let bits = usable_observations(considered)
                .find(|observation| observation.satellite_id == id)
                .map_or(0, |observation| observation.pseudorange_m.to_bits());
            (
                RejectedSat {
                    satellite_id: id,
                    reason,
                },
                bits,
            )
        })
        .collect();
    for observation in considered {
        let reason = if !observation.pseudorange_m.is_finite() {
            RejectionReason::NonFinitePseudorange
        } else if observation.pseudorange_m <= 0.0 {
            RejectionReason::NonPositivePseudorange
        } else {
            continue;
        };
        rejected.push((
            RejectedSat {
                satellite_id: observation.satellite_id,
                reason,
            },
            observation.pseudorange_m.to_bits(),
        ));
    }
    rejected.sort_by_key(|(rejected, bits)| (rejected.satellite_id, rejected.reason.rank(), *bits));
    let residuals_m = rows
        .iter()
        .map(|row| end.postfit_residual(&observations[row.index], config))
        .collect::<Option<Vec<_>>>()
        .ok_or(SppError::Singular(
            least_squares::SolveError::InvalidInput {
                field: "SPP residual",
                reason: "unavailable at solved position",
            },
        ))?;
    let weights: Vec<f64> = rows.iter().map(|row| 1.0 / row.variance_m2).collect();
    if !weights
        .iter()
        .all(|weight| weight.is_finite() && *weight > 0.0)
    {
        return Err(SppError::Singular(
            least_squares::SolveError::SingularJacobian,
        ));
    }
    let final_set = FinalSet {
        used: rows.iter().map(|row| row.id).collect(),
        rejected: rejected.into_iter().map(|(rejected, _)| rejected).collect(),
        weights,
        variances_m2: rows.iter().map(|row| row.variance_m2).collect(),
        lines_of_sight: rows
            .iter()
            .map(|row| {
                let [e_x, e_y, e_z] = row.line_of_sight;
                LineOfSight::new(e_x, e_y, e_z)
            })
            .collect(),
        residuals_m,
    };
    let mut solution = assemble_solution(
        inputs,
        with_geodetic,
        SppModelRecipe::reference(),
        final_set,
        [end.x[0], end.x[1], end.x[2]],
        &|system| estpos::system_clock_m(&end.x, system, inputs.qzss_clock),
        Some(end),
        Status::SelectionSettled,
        end.iterations,
        0,
        None,
    )?;
    if end.iterations == 1 {
        solution.metadata.ionosphere_applied = false;
        solution.ionosphere_models.clear();
        solution.metadata.troposphere_applied = false;
    }
    solution.estpos_diagnostics = Some(EstposDiagnostics {
        used_sats: solution.used_sats.clone(),
        residuals_m: rows.iter().map(|row| row.residual_m).collect(),
        chi_square: end.chi_square,
        covariance: Box::new(end.covariance),
    });
    Ok(solution)
}

fn spp_position_covariance(
    los: &[LineOfSight],
    clock_columns: &[usize],
    n_params: usize,
    weights: &[f64],
    receiver: Wgs84Geodetic,
) -> Option<PositionCovariance> {
    let normal = weighted_normal_matrix(los, clock_columns, n_params, weights)?;
    let q = invert_symmetric_pd(&normal)?;
    let ecef_m2 = [
        [q[0][0], q[0][1], q[0][2]],
        [q[1][0], q[1][1], q[1][2]],
        [q[2][0], q[2][1], q[2][2]],
    ];
    let enu_m2 = crate::dop::rotate_covariance_ecef_to_enu_m2(ecef_m2, receiver).ok()?;
    Some(PositionCovariance { ecef_m2, enu_m2 })
}

/// Run SPP under the public API's language-independent validation/orchestration
/// policy.
///
/// Thin compatibility wrapper over the runtime strategy selector
/// ([`crate::estimation::strategies::estimate`]): it drives the shared
/// per-technique implementation `run` under the SPP reference strategy, which
/// resolves to the SPP reference recipe. The reference strategy always yields an
/// SPP solution or an SPP error, so the result is bit-identical to the recipe
/// driving `run` directly.
///
/// If a coarse search accepts no start, the error is the limit that refused the first
/// fix a limit refused, starting with that of the initial guess. If no limit refused
/// one, it is [`SolvePolicyError::NoCoarseSolution`] where a start reached a fix that
/// is no candidate, for lack of convergence or redundancy. Where none reached a fix, it
/// is the solve error of the last start, or the missing GPS ionosphere set
/// ([`SppError::InvalidInput`] for `klobuchar`) where a start was refused for it.
pub fn solve_with_policy(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<ReceiverSolution, SolvePolicyError> {
    use crate::estimation::recipe::StrategyId;
    use crate::estimation::strategies::{
        estimate, EstimateError, EstimateInput, EstimateOptions, EstimateOutput,
    };
    match estimate(
        EstimateInput::Spp {
            eph,
            inputs,
            with_geodetic,
            policy,
        },
        EstimateOptions::new(StrategyId::spp_reference()),
    ) {
        Ok(EstimateOutput::Spp(solution)) => Ok(*solution),
        Err(EstimateError::Spp(error)) => Err(error),
        Ok(_) | Err(_) => {
            unreachable!("the SPP reference strategy yields an SPP solution or an SPP error")
        }
    }
}

/// Solve a batch of independent SPP epochs against a shared ephemeris, serially.
///
/// Element `i` of the result is [`solve_with_policy`] applied to `epochs[i]`,
/// with the shared `eph`, `with_geodetic`, and `policy` (every epoch is one
/// receive instant's [`SolveInputs`]; the receiver's clock and position are
/// re-estimated per epoch, so the epochs are independent). The first solve error
/// for an epoch becomes that element's `Err`. The epochs are solved in order on
/// the calling thread.
///
/// [`solve_spp_batch_parallel`] returns the same solutions and errors, every
/// float bit for bit and every variant, count and vector order exactly, when
/// `eph` is stable: it gives the same answer or error to the same query on
/// every thread, whatever it was asked before. A source whose answers depend on
/// the thread or on the order of its queries can make the two batches differ.
/// Without the `parallel` feature, [`solve_spp_batch_parallel`] is this serial
/// iterator.
pub fn solve_spp_batch_serial(
    eph: &dyn EphemerisSource,
    epochs: &[SolveInputs],
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Vec<Result<ReceiverSolution, SolvePolicyError>> {
    epochs
        .iter()
        .map(|inputs| solve_with_policy(eph, inputs, with_geodetic, policy))
        .collect()
}

/// Solve a batch of independent SPP epochs against a shared ephemeris, fanning
/// the independent per-epoch solves across a rayon thread pool.
///
/// Element `i` of the result is [`solve_with_policy`] applied to `epochs[i]`
/// with the shared `eph`, `with_geodetic`, and `policy`, on whichever pool
/// thread takes the epoch. The indexed collect keeps the input order whatever
/// order the epochs finish in. The epochs share nothing but `eph` and the
/// arguments, and nothing is reduced across them. The call uses the rayon pool
/// it is made from, or the global pool when made from outside one.
///
/// The results equal those of [`solve_spp_batch_serial`], every float bit for
/// bit and every variant, count and vector order exactly, when `eph` is stable:
/// it gives the same answer or error to the same query on every thread,
/// whatever it was asked before. [`EphemerisSource`] does not require this, and
/// a [`Sync`] source can hold shared or thread-local state. A source whose
/// answers depend on the thread or on the order of its queries can give this
/// batch different values or errors than the serial batch, each still at its
/// epoch's position. `eph` must be [`Sync`] to be shared across the pool.
///
/// Without the `parallel` feature this is the serial iterator: the epochs are
/// solved in order on the calling thread, as [`solve_spp_batch_serial`] solves
/// them.
pub fn solve_spp_batch_parallel(
    eph: &(dyn EphemerisSource + Sync),
    epochs: &[SolveInputs],
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Vec<Result<ReceiverSolution, SolvePolicyError>> {
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    #[cfg(feature = "parallel")]
    let epochs = epochs.par_iter();
    #[cfg(not(feature = "parallel"))]
    let epochs = epochs.iter();
    epochs
        .map(|inputs| solve_with_policy(eph, inputs, with_geodetic, policy))
        .collect()
}

/// Drive SPP from a resolved [`EstimationRecipe`]: the shared per-technique
/// implementation that [`crate::estimation::strategies::estimate`] dispatches to.
/// The recipe selects the order of the measurement model and the
/// trust-region factorization for the strategy, which solves as RTKLIB `estpos`
/// does if it is the SPP reference.
/// The SPP reference strategy uses the same measurement and solver arithmetic
/// as [`solve`], with the requested validation and coarse search policy.
pub(crate) fn run(
    strategy: crate::estimation::recipe::StrategyId,
    recipe: &EstimationRecipe,
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<ReceiverSolution, SolvePolicyError> {
    run_reporting_fix(strategy, recipe, eph, inputs, with_geodetic, policy)
        .map_err(SolvePolicyError::from)
}

/// Why a solve under a [`SolvePolicy`] returned no solution.
pub(crate) enum SolveFailure {
    /// No start reached a fix. The error is that of the last start, or the missing GPS
    /// ionosphere set where a start was refused for it.
    NoFix(SppError),
    /// At least one start reached a fix, and none was accepted.
    Refused(SolvePolicyError),
}

impl SolveFailure {
    /// The error for the solves that report an [`SppError`].
    fn into_spp_error(self) -> SppError {
        SolvePolicyError::from(self).into_spp_error()
    }
}

impl From<SolveFailure> for SolvePolicyError {
    fn from(failure: SolveFailure) -> Self {
        match failure {
            SolveFailure::NoFix(error) => Self::Solve(error),
            SolveFailure::Refused(error) => error,
        }
    }
}

/// [`run`], telling a source that gives no fix from a fix the policy refuses.
fn run_reporting_fix(
    strategy: crate::estimation::recipe::StrategyId,
    recipe: &EstimationRecipe,
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<ReceiverSolution, SolveFailure> {
    validate_solve_inputs(inputs).map_err(SolveFailure::NoFix)?;
    let model = SppModelRecipe::from_recipe(recipe);
    let solver = if strategy == crate::estimation::recipe::StrategyId::spp_reference() {
        SppTrustRegion::RtklibEstpos
    } else {
        trust_region_solve(recipe.solver)
    };
    solve_under_policy(inputs, policy, |inputs| {
        solve_inner(eph, inputs, with_geodetic, model, solver)
    })
}

/// `solve_from` at the initial guess, or at each start of the coarse search, under the
/// limits of `policy`.
///
/// Without an accepted solution the failure is, in this order, the refusal of the first
/// start whose fix a limit refused, [`SolvePolicyError::NoCoarseSolution`] where a fix
/// passed the limits and is no candidate, the missing GPS ionosphere set where a start
/// was refused for it, and the solve error of the last start.
pub(crate) fn solve_under_policy(
    inputs: &SolveInputs,
    policy: SolvePolicy,
    solve_from: impl Fn(&SolveInputs) -> Result<ReceiverSolution, SppError>,
) -> Result<ReceiverSolution, SolveFailure> {
    let within = |solution: &ReceiverSolution| {
        validate_receiver_solution(solution, policy.validation)
            .map_err(|error| SolveFailure::Refused(error.into()))
    };
    let Some(seed_count) = policy.coarse_search_seeds else {
        let solution = solve_from(inputs).map_err(SolveFailure::NoFix)?;
        within(&solution)?;
        return Ok(solution);
    };

    let seeds = coarse_seeds(seed_count).ok_or(SolveFailure::NoFix(SppError::InvalidInput {
        field: COARSE_SEEDS_FIELD,
        kind: SppInputErrorKind::OutOfRange,
    }))?;

    let mut best: Option<ReceiverSolution> = None;
    let mut reached_fix = false;
    let mut refusal = None;
    let mut last_error = None;
    let mut missing_set = None;
    for seed in std::iter::once(inputs.initial_guess).chain(seeds) {
        let mut seeded = inputs.clone();
        seeded.initial_guess = seed;
        match solve_from(&seeded) {
            Ok(solution) => match within(&solution) {
                Ok(()) => {
                    reached_fix = true;
                    if is_coarse_candidate(&solution)
                        && best
                            .as_ref()
                            .is_none_or(|held| compare_coarse_candidates(&solution, held).is_lt())
                    {
                        best = Some(solution);
                    }
                }
                Err(refused) => {
                    refusal.get_or_insert(refused);
                }
            },
            // The position a seed reached can lie outside the area of the only
            // ionosphere set, and that of another seed inside it.
            Err(error) if is_missing_gps_set(&error) => missing_set = Some(error),
            // A UT1 refusal or other invalid input is a property of the source or
            // inputs at this epoch, not of the seed, so no other seed can avoid it.
            Err(error @ (SppError::Ut1OutsideCoverage(_) | SppError::InvalidInput { .. })) => {
                return Err(SolveFailure::NoFix(error));
            }
            Err(error) => last_error = Some(error),
        }
    }
    if let Some(solution) = best {
        return Ok(solution);
    }
    Err(match (refusal, missing_set.or(last_error)) {
        (Some(refusal), _) => refusal,
        (None, Some(error)) if !reached_fix => SolveFailure::NoFix(error),
        (None, _) => SolveFailure::Refused(SolvePolicyError::NoCoarseSolution),
    })
}

/// The input field a count above [`MAX_COARSE_SEARCH_SEEDS`] is reported under.
pub(crate) const COARSE_SEEDS_FIELD: &str = "coarse_search_seeds";

/// `n` near-surface seeds, or `None` above [`MAX_COARSE_SEARCH_SEEDS`].
pub(crate) fn coarse_seeds(n: usize) -> Option<impl Iterator<Item = [f64; 4]>> {
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    (n <= MAX_COARSE_SEARCH_SEEDS).then(|| {
        (0..n).map(move |i| {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let theta = golden * i as f64;
            [
                MEAN_EARTH_RADIUS_M * r * libm::cos(theta),
                MEAN_EARTH_RADIUS_M * r * libm::sin(theta),
                MEAN_EARTH_RADIUS_M * z,
                0.0,
            ]
        })
    })
}

/// A seed's solution is a candidate when its solve converged, or when it is a
/// robust solve whose reweighting spent its budget or stopped cycling: the reweighting starts only
/// from a settled solve, which converged, so the seed reached the solution's
/// basin, and the position is where the reweighting left it. Every seed shares the
/// robust configuration, so refusing these would leave a robust coarse search
/// with no candidate where the plain solve returns one.
pub(crate) fn coarse_candidate_ended_well(status: Status) -> bool {
    solve_converged(status)
        || matches!(
            status,
            Status::OuterBudgetExhausted | Status::OuterOscillation
        )
}

fn is_coarse_candidate(solution: &ReceiverSolution) -> bool {
    coarse_candidate_ended_well(solution.metadata.status) && solution.metadata.redundancy >= 1
}

fn compare_coarse_candidates(a: &ReceiverSolution, b: &ReceiverSolution) -> core::cmp::Ordering {
    b.used_sats
        .len()
        .cmp(&a.used_sats.len())
        .then_with(|| residual_rms(&a.residuals_m).total_cmp(&residual_rms(&b.residuals_m)))
        .then_with(|| candidate_gdop(a).total_cmp(&candidate_gdop(b)))
}

fn candidate_gdop(solution: &ReceiverSolution) -> f64 {
    solution
        .dop
        .as_ref()
        .map(|dop| dop.gdop)
        .unwrap_or(f64::INFINITY)
}

/// Root-mean-square of post-fit pseudorange residuals (0.0 when empty).
///
/// Uses the plain sum of squares whenever the mean square is normal (or every
/// residual is zero), and scales by a power of two when intermediate squares
/// overflow, underflow, or become subnormal so finite residuals yield a finite
/// representable RMS without subnormal precision loss.
pub fn residual_rms(residuals: &[f64]) -> f64 {
    if residuals.is_empty() {
        return 0.0;
    }
    let sum_sq = residuals.iter().map(|r| r * r).sum::<f64>();
    let mean = sum_sq / residuals.len() as f64;
    if mean.is_normal() || (mean == 0.0 && residuals.iter().all(|&r| r == 0.0)) {
        return mean.sqrt();
    }
    if residuals.iter().any(|r| !r.is_finite()) {
        return mean.sqrt();
    }
    let max_abs = residuals.iter().fold(0.0_f64, |acc, r| acc.max(r.abs()));
    let (_, exponent) = libm::frexp(max_abs);
    let scaled_sum_sq: f64 = residuals
        .iter()
        .map(|&r| {
            let s = libm::scalbn(r, -exponent);
            s * s
        })
        .sum();
    libm::scalbn((scaled_sum_sq / residuals.len() as f64).sqrt(), exponent)
}

fn redundancy(systems: &[GnssSystem], used_count: usize) -> isize {
    used_count as isize - (3 + systems.len() as isize)
}

pub(crate) fn validate_solve_inputs(inputs: &SolveInputs) -> Result<(), SppError> {
    validate::finite(inputs.t_rx_j2000_s, "t_rx_j2000_s").map_err(map_input_error)?;
    validate::second_of_day(inputs.t_rx_second_of_day_s, "t_rx_second_of_day_s")
        .map_err(map_input_error)?;
    validate::finite_in_range_exclusive_upper(inputs.day_of_year, 1.0, 367.0, "day_of_year")
        .map_err(map_input_error)?;
    validate::finite_slice(&inputs.initial_guess, "initial_guess").map_err(map_input_error)?;
    validate_klobuchar(&inputs.klobuchar, "klobuchar")?;
    if let Some(klobuchar) = &inputs.beidou_klobuchar {
        validate_klobuchar(klobuchar, "beidou_klobuchar")?;
    }
    if inputs.corrections.ionosphere && inputs.pseudorange_code == PseudorangeCode::IonosphereFree {
        return Err(SppError::InvalidInput {
            field: "corrections.ionosphere",
            kind: SppInputErrorKind::OutOfRange,
        });
    }
    if let Some(nequick) = inputs
        .galileo_nequick
        .as_ref()
        .filter(|coeffs| **coeffs != GalileoNequickCoeffs::USE_GPS_KLOBUCHAR)
    {
        validate_galileo_nequick(nequick)?;
    }
    if inputs.corrections.troposphere
        && inputs.troposphere_model == TroposphereModel::SaastamoinenNiell
    {
        validate_met(&inputs.met)?;
    }
    if let Some(robust) = inputs.robust {
        if robust.max_outer == 0 {
            return Err(SppError::InvalidInput {
                field: "robust.max_outer",
                kind: SppInputErrorKind::NotPositive,
            });
        }
        validate::finite_positive(robust.huber_k, "robust.huber_k").map_err(map_input_error)?;
        validate::finite_positive(robust.scale_floor_m, "robust.scale_floor_m")
            .map_err(map_input_error)?;
        validate::finite_positive(robust.outer_tol_m, "robust.outer_tol_m")
            .map_err(map_input_error)?;
    }
    Ok(())
}

fn validate_klobuchar(coeffs: &KlobucharCoeffs, field: &'static str) -> Result<(), SppError> {
    validate::finite_slice(&coeffs.alpha, field).map_err(map_input_error)?;
    validate::finite_slice(&coeffs.beta, field).map_err(map_input_error)
}

fn validate_galileo_nequick(coeffs: &GalileoNequickCoeffs) -> Result<(), SppError> {
    validate::finite(coeffs.ai0, "galileo_nequick").map_err(map_input_error)?;
    validate::finite(coeffs.ai1, "galileo_nequick").map_err(map_input_error)?;
    validate::finite(coeffs.ai2, "galileo_nequick").map_err(map_input_error)?;
    Ok(())
}

fn validate_met(met: &SurfaceMet) -> Result<(), SppError> {
    if met.is_unstated() {
        return Ok(());
    }
    validate::finite_positive(met.pressure_hpa, "met.pressure_hpa").map_err(map_input_error)?;
    validate::finite_positive(met.temperature_k, "met.temperature_k").map_err(map_input_error)?;
    validate::fraction(met.relative_humidity, "met.relative_humidity").map_err(map_input_error)?;
    Ok(())
}

fn map_input_error(error: validate::FieldError) -> SppError {
    SppError::InvalidInput {
        field: error.field(),
        kind: SppInputErrorKind::from(&error),
    }
}

fn map_robust_error(error: RobustError) -> SppError {
    let field = match error.field() {
        "scale_floor" => "robust.scale_floor_m",
        "residuals" | "values" => "robust.residuals",
        other => other,
    };
    let kind = match error.reason() {
        "not finite" => SppInputErrorKind::NonFinite,
        "not positive" => SppInputErrorKind::NotPositive,
        "negative" => SppInputErrorKind::Negative,
        "out of range" => SppInputErrorKind::OutOfRange,
        _ => SppInputErrorKind::OutOfRange,
    };
    SppError::InvalidInput { field, kind }
}

/// The core km/deg geodetic recipe, for the boundary cross-check against the
/// meters-native helper.
#[cfg(all(test, sidereon_repo_tests))]
pub(crate) mod test_support {
    use super::*;

    /// `inputs`' observations with each pseudorange replaced by the one the default
    /// `estpos` iteration predicts at the receiver `rx` and the clock `clock_m` gives
    /// its system, with the media delays `rescode` adds from its second iteration, so
    /// that the default solve's residuals vanish there.
    pub fn estpos_consistent_observations_for_test(
        eph: &dyn EphemerisSource,
        inputs: &SolveInputs,
        rx: [f64; 3],
        clock_m: &dyn Fn(GnssSystem) -> f64,
    ) -> Vec<Observation> {
        let inputs = &Prepared::new(eph, inputs).expect("a GPS set");
        inputs
            .observations
            .iter()
            .map(|observation| {
                let satellite_id = observation.satellite_id;
                let mut single = inputs.clone();
                let mut pseudorange_m = observation.pseudorange_m;
                for _ in 0..8 {
                    single.observations = vec![Observation {
                        satellite_id,
                        pseudorange_m,
                    }];
                    let (observations, _) =
                        estpos_observations(eph, &single, None, None).expect("satellite placement");
                    let env = model_env(eph, &single, SppModelRecipe::reference(), None);
                    let config = estpos::EstposConfig {
                        inputs: &single,
                        gps_time_of_week_s: receive_gps_time_of_week_s(&env),
                        sbas_epoch_s: single.t_rx_j2000_s,
                        atmosphere: estpos::Atmosphere::Inputs(&env),
                        native_placement: eph.supports_rtklib_broadcast_spp()
                            || eph.supports_rtklib_precise_spp(),
                        qzss_clock: single.qzss_clock,
                        elevation_mask_rad: ELEVATION_MASK_RAD,
                        code: single.pseudorange_code,
                    };
                    let mut x = [0.0; estpos::NX];
                    x[..3].copy_from_slice(&rx);
                    x[3] = clock_m(satellite_id.system);
                    let residual = estpos::residual_at(&observations[0], &config, &x, true)
                        .expect("a placed satellite");
                    if residual == 0.0 {
                        break;
                    }
                    pseudorange_m -= residual;
                }
                Observation {
                    satellite_id,
                    pseudorange_m,
                }
            })
            .collect()
    }

    pub fn geodetic_from_ecef_m_for_test(x_m: f64, y_m: f64, z_m: f64) -> Wgs84Geodetic {
        geodetic_from_ecef(FrameRecipe::SppSkyfieldAuThreeIter, [x_m, y_m, z_m])
    }

    /// The selection at the position and clocks of `solution`, the one it reports.
    pub fn selection_at_solution_for_test(
        eph: &dyn EphemerisSource,
        inputs: &SolveInputs,
        solution: &ReceiverSolution,
        model: SppModelRecipe,
    ) -> Result<Selection, SppError> {
        let clocks: Vec<(GnssSystem, f64)> = solution
            .system_clocks_s
            .iter()
            .map(|&(system, clock_s)| (system, clock_s * C_M_S))
            .collect();
        let reference = clocks[0].1;
        let inputs = &Prepared::new(eph, inputs).expect("a GPS set");
        select_at(
            eph,
            inputs,
            model,
            None,
            solution.position.as_array(),
            &|system| {
                clocks
                    .iter()
                    .find(|(s, _)| *s == system)
                    .map_or(reference, |&(_, clock)| clock)
            },
        )
    }

    pub fn sat_model_for_test(
        env: &SatModelEnv,
        sat: GnssSatelliteId,
        rx: [f64; 3],
        b_m: f64,
        p_meas: f64,
        klobuchar: &KlobucharCoeffs,
    ) -> Option<SatModel> {
        sat_model(
            env,
            sat,
            rx,
            b_m,
            p_meas,
            SppIonosphere::Klobuchar(*klobuchar),
        )
    }

    /// The model of the pseudorange a receiver at `rx` with clock `b_m` measures from `sat`:
    /// the fixed point `P = p_hat(P)`. The reference model places the transmission epoch
    /// from the pseudorange itself (`t_rx - P / c - dts`, RTKLIB `satposs`), so a synthetic
    /// observation is self-consistent only where the pseudorange that places the satellite
    /// is the one the model predicts. Each pass changes `P` by the range rate over `c`
    /// times the previous change, about `1e-5`, so a few passes reach it; a model whose
    /// transmission epoch does not depend on `P` returns after one.
    pub fn self_consistent_model_for_test(
        env: &SatModelEnv,
        sat: GnssSatelliteId,
        rx: [f64; 3],
        b_m: f64,
        klobuchar: &KlobucharCoeffs,
    ) -> Option<SatModel> {
        let ionosphere = SppIonosphere::Klobuchar(*klobuchar);
        self_consistent_model_with_for_test(env, sat, rx, b_m, ionosphere)
    }

    /// [`self_consistent_model_for_test`] with the ionosphere model `ionosphere`.
    pub(crate) fn self_consistent_model_with_for_test(
        env: &SatModelEnv,
        sat: GnssSatelliteId,
        rx: [f64; 3],
        b_m: f64,
        ionosphere: SppIonosphere,
    ) -> Option<SatModel> {
        let mut p_meas = 22_000_000.0 + b_m;
        let mut model = sat_model(env, sat, rx, b_m, p_meas, ionosphere)?;
        for _ in 0..8 {
            if model.p_hat_m.to_bits() == p_meas.to_bits() {
                break;
            }
            p_meas = model.p_hat_m;
            model = sat_model(env, sat, rx, b_m, p_meas, ionosphere)?;
        }
        assert!(
            (model.p_hat_m - p_meas).abs() < 1.0e-6,
            "{sat}: synthetic pseudorange did not settle: {} m from its own placement",
            model.p_hat_m - p_meas
        );
        Some(model)
    }

    /// [`solve`] with the measurement model `model` in place of the reference one.
    pub fn solve_with_model_for_test(
        eph: &dyn EphemerisSource,
        inputs: &SolveInputs,
        with_geodetic: bool,
        model: SppModelRecipe,
    ) -> Result<ReceiverSolution, SppError> {
        validate_solve_inputs(inputs)?;
        solve_inner(eph, inputs, with_geodetic, model, SppTrustRegion::Netlib)
    }

    /// At one state, the SPP model, which places the transmission epoch from the pseudorange
    /// as RTKLIB `satposs` does and ranges it with `geodist`, differs from the geometric
    /// light-time model the reference recipe was computed with (`replay_env`) only through
    /// the transmission epoch:
    ///
    /// - its epoch is `satposs`'s, `(t_rx - P / c) - dts` with `dts` the source's clock at
    ///   `t_rx - P / c`, bit for bit, and its state and clock are read there;
    /// - its satellite position is the source's at that epoch, not rotated, and its range is
    ///   `geodist` of it, `|r_s - r_r| + ω (x_s y_r - y_s x_r) / c`, bit for bit;
    /// - the geometric model read its state at `t_rx - |r_s - r_r| / c`, so the RTKLIB epoch
    ///   is that one moved by `(|r_s - r_r| - P) / c - dts`: the receiver clock, the media
    ///   delays and the Sagnac range the geometric light time leaves out. The two epochs are
    ///   doubles near 6.5e8 s, whose step is 2^-23 s, and the geometric iteration's first
    ///   step carries a further `rdot · b / c²`; three steps bound both;
    /// - the range moves by the range rate times the epoch difference, within 0.5 mm: for a
    ///   GPS orbit RTKLIB's first-order Sagnac term and the closed-form rotation differ by
    ///   about 0.1 mm;
    /// - the clock moves by its drift over that time, far below a millimetre;
    /// - the line of sight turns by at most the Earth's rotation over the flight time
    ///   applied to the satellite (the replay rotates the satellite into the reception
    ///   frame, RTKLIB takes elevation and azimuth from the unrotated vector) plus the
    ///   satellite's motion over the epoch difference, about 6 µrad, and the media delays
    ///   move with it, within 5 mm down to a few degrees of elevation.
    // The state is the model's own argument list plus a label.
    #[allow(clippy::too_many_arguments)]
    pub fn assert_only_the_transmit_epoch_differs(
        source: &dyn EphemerisSource,
        replay_env: &SatModelEnv<'_>,
        sat: GnssSatelliteId,
        rx: [f64; 3],
        b: f64,
        p_meas: f64,
        klobuchar: &KlobucharCoeffs,
        label: &str,
    ) {
        let rtklib_env = SatModelEnv {
            model: SppModelRecipe {
                limited_troposphere_heights: replay_env.model.limited_troposphere_heights,
                ..SppModelRecipe::reference()
            },
            receive_epoch: replay_env.receive_epoch.clone(),
            ..*replay_env
        };
        let g = sat_model_for_test(replay_env, sat, rx, b, p_meas, klobuchar)
            .expect("geometric light-time model");
        let r = sat_model_for_test(&rtklib_env, sat, rx, b, p_meas, klobuchar)
            .expect("RTKLIB placement model");

        let selection_epoch = replay_env
            .receive_epoch
            .clone()
            .or_else(|| ExactEpoch::from_binary_j2000_seconds(replay_env.t_rx_j2000_s))
            .expect("finite receive epoch");
        let clock_epoch = RtklibPlacementClockEpoch::new(&selection_epoch, p_meas / C_M_S)
            .expect("finite placement offset");
        let dts = EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
            source,
            sat,
            &clock_epoch.query,
            &selection_epoch,
        )
        .expect("no refusal")
        .expect("a clock at t_rx - P / c")
        .value;
        let t_tx = clock_epoch
            .transmit_epoch(dts)
            .expect("finite transmit clock offset");
        let t_tx_j2000_s = t_tx.j2000_seconds();
        assert_eq!(
            r.t_tx_j2000_s.to_bits(),
            t_tx_j2000_s.to_bits(),
            "{label}: satposs epoch"
        );
        assert_eq!(
            r.clock_epoch_j2000_s.to_bits(),
            t_tx_j2000_s.to_bits(),
            "{label}: state epoch"
        );
        let pos = EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
            source,
            sat,
            &t_tx,
            &selection_epoch,
        )
        .expect("no refusal")
        .expect("state at the transmission epoch")
        .value
        .0;
        assert_eq!(
            r.sat_ecef_m.map(f64::to_bits),
            pos.map(f64::to_bits),
            "{label}: position"
        );
        assert_eq!(
            r.sat_rot_ecef_m.map(f64::to_bits),
            pos.map(f64::to_bits),
            "{label}: not rotated"
        );
        let d = [pos[0] - rx[0], pos[1] - rx[1], pos[2] - rx[2]];
        let distance = (d[2] * d[2] + d[1] * d[1] + d[0] * d[0]).sqrt();
        let geodist = distance + OMEGA_E_DOT_RAD_S * (pos[0] * rx[1] - pos[1] * rx[0]) / C_M_S;
        assert_eq!(r.rho_m.to_bits(), geodist.to_bits(), "{label}: geodist");
        assert_eq!(
            [
                r.line_of_sight.e_x.to_bits(),
                r.line_of_sight.e_y.to_bits(),
                r.line_of_sight.e_z.to_bits(),
            ],
            d.map(|v| (v / distance).to_bits()),
            "{label}: geodist line of sight"
        );

        let g_d = [
            g.sat_ecef_m[0] - rx[0],
            g.sat_ecef_m[1] - rx[1],
            g.sat_ecef_m[2] - rx[2],
        ];
        let g_distance = (g_d[0] * g_d[0] + g_d[1] * g_d[1] + g_d[2] * g_d[2]).sqrt();
        let dt = r.clock_epoch_j2000_s - g.clock_epoch_j2000_s;
        let expected_dt = (g_distance - p_meas) / C_M_S - dts;
        #[allow(clippy::disallowed_methods)] // literal exponent
        let epoch_step = 2.0_f64.powi(-23);
        assert!(
            (dt - expected_dt).abs() <= 3.0 * epoch_step,
            "{label}: epochs {dt} s apart where the pseudorange puts them {expected_dt} s apart"
        );

        let selected_position = |epoch: &crate::astro::time::ExactEpochQuery| {
            EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
                source,
                sat,
                epoch,
                &selection_epoch,
            )
            .expect("no refusal")
            .expect("state near the transmission epoch")
            .value
            .0
        };
        let plus_query = t_tx
            .clone()
            .checked_add_binary_seconds(0.5)
            .expect("finite positive probe offset");
        let minus_query = t_tx
            .clone()
            .checked_sub_binary_seconds(0.5)
            .expect("finite negative probe offset");
        let plus = selected_position(&plus_query);
        let minus = selected_position(&minus_query);
        let velocity = [plus[0] - minus[0], plus[1] - minus[1], plus[2] - minus[2]];
        let range_rate = (d[0] * velocity[0] + d[1] * velocity[1] + d[2] * velocity[2]) / distance;
        let moved = (r.rho_m - g.rho_m) - range_rate * dt;
        assert!(
            moved.abs() <= 5.0e-4,
            "{label}: range moved {} m beyond rdot·dt = {} m",
            moved,
            range_rate * dt
        );
        assert!(
            (C_M_S * (r.dt_sat_s - g.dt_sat_s)).abs() <= 1.0e-5,
            "{label}: clock"
        );
        let speed =
            (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2])
                .sqrt();
        let tau = g_distance / C_M_S;
        let turn_rad = (OMEGA_E_DOT_RAD_S * tau * libm::hypot(pos[0], pos[1]) + speed * dt.abs())
            / distance
            * 1.01
            + 1.0e-9;
        assert!(
            (r.el_rad - g.el_rad).abs() <= turn_rad,
            "{label}: elevation moved {} rad beyond the {turn_rad} rad the line of sight turns",
            r.el_rad - g.el_rad
        );
        let az_diff = (r.az_rad - g.az_rad + std::f64::consts::PI)
            .rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI;
        assert!(
            (az_diff * libm::cos(g.el_rad)).abs() <= turn_rad,
            "{label}: azimuth moved {az_diff} rad beyond the {turn_rad} rad the line of sight turns"
        );
        let media_tolerance_m = 5.0e-3;
        assert!(
            (r.iono_m - g.iono_m).abs() <= media_tolerance_m,
            "{label}: iono moved {} m",
            r.iono_m - g.iono_m
        );
        assert!(
            (r.tropo_m - g.tropo_m).abs() <= media_tolerance_m,
            "{label}: tropo moved {} m",
            r.tropo_m - g.tropo_m
        );
        let p_hat_moved = (r.p_hat_m - g.p_hat_m) - range_rate * dt;
        let media_moved = (r.iono_m - g.iono_m) + (r.tropo_m - g.tropo_m);
        assert!(
            (p_hat_moved - media_moved).abs() <= 6.0e-4,
            "{label}: p_hat moved {} m beyond rdot·dt and the media delays",
            p_hat_moved - media_moved
        );
    }

    pub fn sat_model_with_ionosphere_for_test(
        env: &SatModelEnv,
        sat: GnssSatelliteId,
        rx: [f64; 3],
        b_m: f64,
        p_meas: f64,
        ionosphere: SppIonosphere<'_>,
    ) -> Option<SatModel> {
        sat_model(env, sat, rx, b_m, p_meas, ionosphere)
    }

    /// The core km/deg geodetic recipe (Skyfield AU-internal), returning the
    /// public `(lat_deg, lon_deg, alt_km)`, for the boundary cross-check.
    pub fn itrs_to_geodetic_core_km(x_km: f64, y_km: f64, z_km: f64) -> (f64, f64, f64) {
        crate::astro::frames::transforms::itrs_to_geodetic_compute(x_km, y_km, z_km)
            .expect("valid ITRS coordinates")
    }
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests;

#[cfg(test)]
mod rtklib_placement_query_memo_tests {
    use super::RtklibPlacementQueryMemo;
    use crate::astro::time::ExactEpoch;
    use crate::GnssSatelliteId;

    #[test]
    fn memo_reuses_its_selection_query_allocation_for_clock_entries() {
        let selection_epoch =
            ExactEpoch::from_binary_j2000_seconds(0.25).expect("finite exact selection epoch");
        let memo = RtklibPlacementQueryMemo::new(Some(&selection_epoch), 0.25);
        let memo_selection_epoch = memo
            .selection_epoch
            .as_ref()
            .expect("memo selection epoch")
            .clone();
        let satellite = "G01".parse::<GnssSatelliteId>().expect("valid satellite");

        memo.clock_epoch(satellite, &memo_selection_epoch, 1, 0.5)
            .expect("representable clock epoch");

        let entries = memo.entries.borrow();
        assert!(std::rc::Rc::ptr_eq(
            &memo_selection_epoch,
            &entries[0].selection_epoch
        ));
    }
}
