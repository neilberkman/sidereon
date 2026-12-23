//! Fit GPS broadcast ephemeris and clock parameter sets to a precise orbit and clock.
//!
//! [`fit_broadcast_ephemeris`] finds the LNAV or CNAV parameter set whose
//! IS-GPS-200 user algorithm reproduces the positions and clocks of an
//! [`EphemerisSource`] over a fit interval. It returns the set twice: as solved in
//! binary64, and with every transmitted field at the nearest multiple of its
//! scale factor within its bit width. Each comes with its differences from the
//! source over the fit samples, so the cost of the broadcast representation is
//! the difference between the two [`BroadcastFitAccuracy`] values.
//!
//! # Reference
//!
//! IS-GPS-200 section 20.3.3.4.3 states that the ephemeris parameters are produced
//! by a least squares curve fit of time-position quadruples (`t, x, y, z` in
//! Earth-fixed coordinates) and gives the user algorithm (Table 20-IV); it does not
//! state the estimator. Orekit 13.1.10 has no fit of a navigation message to a
//! trajectory: `GNSSPropagator.resetInitialState` solves the six Keplerian elements
//! from one position and velocity with the other parameters held, and no propagator
//! builder gives its converters or its batch estimator a GNSS propagator. RTKLIB has
//! none either. The formulation below is this library's own, and the tests pin it
//! with public SP3 and broadcast products.
//!
//! # Parameters
//!
//! LNAV (IS-GPS-200 Table 20-III) has fifteen orbit parameters about the reference
//! time `toe`: `√A`, `e`, `M0`, `Δn`, `Ω0`, `i0`, `ω`, `Ω̇`, `IDOT` and the six
//! harmonic corrections `Cuc`, `Cus`, `Crc`, `Crs`, `Cic`, `Cis`. CNAV (Table 30-I)
//! adds `Ȧ` and `Δṅ0`. The clock has `af0`, `af1` and `af2` about `toc`, which is
//! set equal to `toe` (Tables 20-I and 30-III).
//!
//! # Least-squares formulation
//!
//! The samples are at `toe + tk`, with `tk` from minus half the fit interval to
//! plus half of it in steps of [`BroadcastFitOptions::sample_step_s`], the last one
//! at the end of the interval. The residuals are the three Earth-fixed coordinates,
//! in metres and unweighted, of the fitted position less the source position at
//! each sample. The fitted position comes from the evaluator a receiver of the
//! record uses: [`satellite_position_ecef`](crate::ephemeris::satellite_position_ecef)
//! for LNAV and
//! [`satellite_position_ecef_cnav`](crate::ephemeris::satellite_position_ecef_cnav)
//! for CNAV.
//!
//! The sample epochs are GPS time. A source that states its epochs in another
//! time scale ([`EphemerisSource::query_time_scale`]) is queried at the label of
//! each sample epoch in that scale: the same label for GPS, QZSS and Galileo time,
//! 14 s less for BeiDou time, 19 s more for TAI, 51.184 s more for TT, the UTC
//! label with the leap seconds of its day for UTC and three hours past it for
//! GLONASS time, and the TCG, TDB or TCB label of the instant. A source that
//! declares no scale is read in GPS time.
//!
//! The unknowns are `√A`, `e·cos ω`, `e·sin ω`, `M0 + ω`, `Δn`, `Ω0`, `i0`, `Ω̇`,
//! `IDOT`, the six harmonic corrections and, for CNAV, `Ȧ` and `Δṅ0`. The
//! eccentricity enters through `e·cos ω` and `e·sin ω`, so a nearly circular orbit
//! has no singular direction. Each unknown is divided by a constant so that one
//! unit moves the satellite by about a metre: `1 / (2·√A_ref)` for `√A`, `1 / A_ref`
//! for the angles, the eccentricity components and the angular harmonics,
//! `1 / (A_ref·τ)` for the angular rates, `1` for `Crc` and `Crs`, `1 / τ` for `Ȧ` and
//! `2 / (A_ref·τ²)` for `Δṅ0`, with `A_ref` [`GPS_CNAV_A_REF_M`] and `τ` half the fit
//! interval. The Jacobian is the central difference of the evaluator over 256 of
//! these units on either side.
//!
//! The iteration is the trust-region reflective method of SciPy `least_squares`
//! with Jacobian column scaling, as the `trust-region-least-squares` crate
//! implements it with the netlib thin singular value decomposition. A trial point
//! with `√A ≤ 0`, `e ≥ 1` or no finite state is refused by shrinking the trust
//! region. The step in the region is that of MINPACK's `lmpar`, or SciPy's with
//! [`BroadcastFitOptions::subproblem`].
//!
//! # Initial guess
//!
//! The osculating Keplerian elements of the source state at `toe`: the position
//! there, and the velocity from the central difference of the source positions 30 s
//! either side (or half the fit interval, if that is shorter) plus the Earth
//! rotation term `ω_e × r`. `Ω0` is the node longitude at `toe` plus `ω_e·toe`. Every
//! other parameter starts at zero.
//!
//! # Convergence test
//!
//! SciPy's, on the scaled unknowns `u` with cost `F = ½·Σ r²`: the iteration stops
//! when an accepted step lowers the cost by less than `ftol·F` with the ratio of
//! actual to predicted reduction above 0.25, when a step has norm below
//! `xtol·(xtol + ‖u‖)`, or when `‖Jᵀr‖∞` falls below `gtol`. The defaults are
//! `ftol = 1e-10`, `xtol = 1e-12` and `gtol = 1e-10`; `‖u‖` is near `1e8`, so the
//! step test is a tenth of a millimetre of satellite position. A fit that spends
//! [`BroadcastFitOptions::max_nfev`] evaluations first is returned inside
//! [`BroadcastFitError::DidNotConverge`].
//!
//! # Clock
//!
//! The clock polynomial is the unweighted least-squares quadratic through the
//! source clock as a user of the source reads it, that is with the relativistic
//! term [`EphemerisSource::clock_relativity_for_state_s`] gives, less the
//! relativistic term of the fitted orbit. The user algorithm adds that term back,
//! so the fitted set reproduces the clock a user of the source applies. A broadcast
//! polynomial states the clock of the dual-frequency user; the group delay of a
//! fitted record is left unstated.
//!
//! # Broadcast representation
//!
//! [`quantize_broadcast_record`] moves each ephemeris and clock field to the
//! nearest multiple of its scale factor and refuses a value outside its bit width.
//! Angles and their rates are transmitted in semicircles. A field holds an integer,
//! so a value within half a scale factor of zero comes back as positive zero from
//! either side.
//!
//! | Field | LNAV scale, bits | CNAV scale, bits |
//! |---|---|---|
//! | `√A` (LNAV), `ΔA = A - A_ref` (CNAV) | 2⁻¹⁹ √m, 32 unsigned | 2⁻⁹ m, 26 |
//! | `Ȧ` | | 2⁻²¹ m/s, 25 |
//! | `e` | 2⁻³³, 32 unsigned | 2⁻³⁴, 33 unsigned |
//! | `M0`, `Ω0`, `i0`, `ω` | 2⁻³¹ semicircles, 32 | 2⁻³² semicircles, 33 |
//! | `Δn` | 2⁻⁴³ semicircles/s, 16 | 2⁻⁴⁴ semicircles/s, 17 |
//! | `Δṅ0` | | 2⁻⁵⁷ semicircles/s², 23 |
//! | `Ω̇` (LNAV), `ΔΩ̇ = Ω̇ - Ω̇_ref` (CNAV) | 2⁻⁴³ semicircles/s, 24 | 2⁻⁴⁴ semicircles/s, 17 |
//! | `IDOT` | 2⁻⁴³ semicircles/s, 14 | 2⁻⁴⁴ semicircles/s, 15 |
//! | `Cuc`, `Cus` | 2⁻²⁹ rad, 16 | 2⁻³⁰ rad, 21 |
//! | `Cic`, `Cis` | 2⁻²⁹ rad, 16 | 2⁻³⁰ rad, 16 |
//! | `Crc`, `Crs` | 2⁻⁵ m, 16 | 2⁻⁸ m, 24 |
//! | `toe`, `toc` | 16 s, 16 unsigned | 300 s, 11 unsigned |
//! | `af0` | 2⁻³¹ s, 22 | 2⁻³⁵ s, 26 |
//! | `af1` | 2⁻⁴³ s/s, 16 | 2⁻⁴⁸ s/s, 20 |
//! | `af2` | 2⁻⁵⁵ s/s², 8 | 2⁻⁶⁰ s/s², 10 |
//!
//! Fields are two's complement unless marked unsigned; an unsigned field holds no
//! negative value, however small. `A_ref` is
//! [`GPS_CNAV_A_REF_M`] and `Ω̇_ref` is [`GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S`].
//! The reference time is a transmitted field too, so a fit takes a `toe` on its
//! grid.
//!
//! # Fit error
//!
//! [`BroadcastFitAccuracy`] holds, over the fit samples, the maximum and RMS of the
//! 3D position difference, of the clock difference in metres, and of the user range
//! error without and with the clock:
//!
//! ```text
//! URE(orbit) = sqrt( w_R² R² + w_AC² (A² + C²) )
//! URE        = sqrt( (w_R R - c Δt)² + w_AC² (A² + C²) )
//! ```
//!
//! with `R` the radial part of the position difference, `A² + C²` the rest of it,
//! and the GPS global-average weights `w_R = 0.98` and `w_AC² = 1/49` of
//! [`SisreWeights::montenbruck_2018`].
//!
//! # Reference point
//!
//! The fitted set describes the point the source describes. An SP3 product states
//! the centre of mass, and a transmitted GPS record the antenna phase centre; no
//! antenna offset is applied here.

use thiserror::Error;
use trust_region_least_squares::model::{solve_model_with_host_and_options, ResidualModel};
use trust_region_least_squares::trf::{
    JacobianLayout, TrfError, TrfOptions, TrustRegionSubproblem, XScale,
};

use crate::astro::math::least_squares::NetlibNumerics;
use crate::astro::math::vec3::{dot3, norm3};
use crate::astro::time::model::{GnssWeekTow, TimeScale};
use crate::astro::time::ExactEpoch;
use crate::broadcast::{
    satellite_state_at_deltas, satellite_state_cnav_at_deltas, ClockPolynomial, CnavRates,
    ConstellationConstants, KeplerianElements, SatelliteState,
};
use crate::constants::{C_M_S, GPS_EPOCH_TO_J2000_S, SECONDS_PER_WEEK};
use crate::orbit_scoring::{
    exponent_split, rms, scaled_norm3, OrbitRegime, RtnComponents, SisreWeights,
};
use crate::positioning::product_epoch;
use crate::rinex_nav::{
    BroadcastGroupDelays, BroadcastIssue, BroadcastRecord, CnavParameters, NavMessage,
    StatedNavFields,
};
use crate::spp::{ClockRelativity, EphemerisSource};
use crate::{GnssSatelliteId, GnssSystem};

/// Semi-major axis the CNAV `ΔA` field is stated against, metres (IS-GPS-200
/// Table 30-I).
pub const GPS_CNAV_A_REF_M: f64 = 26_559_710.0;
/// Rate of right ascension the CNAV `ΔΩ̇` field is stated against, semicircles per
/// second (IS-GPS-200 Table 30-I).
pub const GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S: f64 = -2.6e-9;

/// LNAV curve fit interval of normal operations, seconds (IS-GPS-200 20.3.4.4).
const LNAV_NOMINAL_FIT_INTERVAL_S: f64 = 14_400.0;
/// CNAV curve fit interval of normal operations, seconds (IS-GPS-200 30.3.4.4).
const CNAV_NOMINAL_FIT_INTERVAL_S: f64 = 10_800.0;
/// Scale factor of the LNAV `toe` and `toc` fields, seconds.
const LNAV_REFERENCE_TIME_STEP_S: f64 = 16.0;
/// Scale factor of the CNAV `toe` and `toc` fields, seconds.
const CNAV_REFERENCE_TIME_STEP_S: f64 = 300.0;
const DEFAULT_SAMPLE_STEP_S: f64 = 300.0;
const DEFAULT_FTOL: f64 = 1.0e-10;
const DEFAULT_XTOL: f64 = 1.0e-12;
const DEFAULT_GTOL: f64 = 1.0e-10;
const DEFAULT_MAX_NFEV: usize = 200;
/// Half the span of the central difference that gives the seed velocity, seconds.
const SEED_VELOCITY_HALF_STEP_S: f64 = 30.0;
/// Half the span of the central-difference Jacobian, in scaled units (about a
/// metre of satellite position each). A power of two, so the two shifted points
/// are exact.
const JACOBIAN_STEP: f64 = 256.0;
const LNAV_PARAMETERS: usize = 15;
const CNAV_PARAMETERS: usize = 17;
/// Fewest samples a fit takes: eighteen residuals for at most seventeen unknowns.
const MIN_SAMPLES: usize = 6;
const MAX_SAMPLES: usize = 100_000;

/// The GPS navigation message whose parameter set is fitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BroadcastFitMessage {
    /// The legacy message: IS-GPS-200 Tables 20-I and 20-III.
    GpsLnav,
    /// The civil message: IS-GPS-200 Tables 30-I and 30-III.
    GpsCnav,
}

impl BroadcastFitMessage {
    /// The curve fit interval of normal operations, seconds: four hours for LNAV
    /// (IS-GPS-200 20.3.4.4) and three hours for CNAV (30.3.4.4).
    pub const fn nominal_fit_interval_s(self) -> f64 {
        match self {
            Self::GpsLnav => LNAV_NOMINAL_FIT_INTERVAL_S,
            Self::GpsCnav => CNAV_NOMINAL_FIT_INTERVAL_S,
        }
    }

    /// Scale factor of the reference time fields `toe` and `toc`, seconds: 16 for
    /// LNAV and 300 for CNAV.
    pub const fn reference_time_step_s(self) -> f64 {
        match self {
            Self::GpsLnav => LNAV_REFERENCE_TIME_STEP_S,
            Self::GpsCnav => CNAV_REFERENCE_TIME_STEP_S,
        }
    }

    /// The navigation message a fitted record carries.
    pub const fn nav_message(self) -> NavMessage {
        match self {
            Self::GpsLnav => NavMessage::GpsLnav,
            Self::GpsCnav => NavMessage::GpsCnav,
        }
    }

    const fn parameter_count(self) -> usize {
        match self {
            Self::GpsLnav => LNAV_PARAMETERS,
            Self::GpsCnav => CNAV_PARAMETERS,
        }
    }
}

/// Configuration of [`fit_broadcast_ephemeris`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BroadcastFitOptions {
    /// The message whose parameter set is fitted.
    pub message: BroadcastFitMessage,
    /// Length of the fit interval, seconds, centred on `toe`. At most one week.
    pub fit_interval_s: f64,
    /// Spacing of the samples across the fit interval, seconds.
    pub sample_step_s: f64,
    /// Relative cost reduction below which the iteration stops.
    pub ftol: f64,
    /// Relative step norm, on the scaled unknowns, below which the iteration stops.
    pub xtol: f64,
    /// Gradient infinity norm, on the scaled unknowns, below which the iteration
    /// stops.
    pub gtol: f64,
    /// Most residual evaluations the iteration spends.
    pub max_nfev: usize,
    /// Method of the trust-region step. [`TrustRegionSubproblem::SciPy`] gives
    /// the steps of SciPy's `least_squares(method="trf")`.
    pub subproblem: TrustRegionSubproblem,
}

impl BroadcastFitOptions {
    /// The defaults for `message`, with its nominal curve fit interval
    /// ([`BroadcastFitMessage::nominal_fit_interval_s`]). No setter changes the
    /// message afterwards, since the interval would stay that of the first one.
    pub const fn for_message(message: BroadcastFitMessage) -> Self {
        Self {
            message,
            fit_interval_s: message.nominal_fit_interval_s(),
            sample_step_s: DEFAULT_SAMPLE_STEP_S,
            ftol: DEFAULT_FTOL,
            xtol: DEFAULT_XTOL,
            gtol: DEFAULT_GTOL,
            max_nfev: DEFAULT_MAX_NFEV,
            subproblem: TrustRegionSubproblem::MinpackLmpar,
        }
    }

    /// Set [`Self::fit_interval_s`].
    #[must_use]
    pub const fn with_fit_interval_s(mut self, fit_interval_s: f64) -> Self {
        self.fit_interval_s = fit_interval_s;
        self
    }

    /// Set [`Self::sample_step_s`].
    #[must_use]
    pub const fn with_sample_step_s(mut self, sample_step_s: f64) -> Self {
        self.sample_step_s = sample_step_s;
        self
    }

    /// Set [`Self::ftol`].
    #[must_use]
    pub const fn with_ftol(mut self, ftol: f64) -> Self {
        self.ftol = ftol;
        self
    }

    /// Set [`Self::xtol`].
    #[must_use]
    pub const fn with_xtol(mut self, xtol: f64) -> Self {
        self.xtol = xtol;
        self
    }

    /// Set [`Self::gtol`].
    #[must_use]
    pub const fn with_gtol(mut self, gtol: f64) -> Self {
        self.gtol = gtol;
        self
    }

    /// Set [`Self::max_nfev`].
    #[must_use]
    pub const fn with_max_nfev(mut self, max_nfev: usize) -> Self {
        self.max_nfev = max_nfev;
        self
    }

    /// Set [`Self::subproblem`].
    #[must_use]
    pub const fn with_subproblem(mut self, subproblem: TrustRegionSubproblem) -> Self {
        self.subproblem = subproblem;
        self
    }
}

impl Default for BroadcastFitOptions {
    /// An LNAV fit over four hours sampled every 300 s.
    fn default() -> Self {
        Self::for_message(BroadcastFitMessage::GpsLnav)
    }
}

/// Differences between a parameter set and the source over the fit samples, the
/// set less the source. See the [module documentation](self) for the user range
/// error.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BroadcastFitAccuracy {
    /// Largest 3D position difference, metres.
    pub position_max_m: f64,
    /// RMS of the 3D position difference, metres.
    pub position_rms_m: f64,
    /// Largest orbit-only user range error, metres.
    pub orbit_ure_max_m: f64,
    /// RMS of the orbit-only user range error, metres.
    pub orbit_ure_rms_m: f64,
    /// Largest absolute clock difference, metres.
    pub clock_max_m: f64,
    /// RMS of the clock difference, metres.
    pub clock_rms_m: f64,
    /// Largest user range error with the clock, metres.
    pub ure_max_m: f64,
    /// RMS of the user range error with the clock, metres.
    pub ure_rms_m: f64,
}

/// One parameter set and its differences from the source.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BroadcastFitSolution {
    /// The parameter set as a broadcast record, which the broadcast evaluators and
    /// [`BroadcastEphemeris`](crate::ephemeris::BroadcastEphemeris) read. Its
    /// elements, clock polynomial and, for CNAV, rate terms are fitted. The rest
    /// states nothing the fit did not estimate: health zero, no accuracy, no group
    /// delay, issue of data zero for LNAV, and for CNAV a `top` equal to `toe` with
    /// the URA indices that carry no prediction. A store takes such a CNAV record once
    /// the caller states its URA index, or with
    /// [`BroadcastSelectionPolicy::RtklibNearestReference`](crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference).
    pub record: BroadcastRecord,
    /// Differences of [`Self::record`] from the source over the fit samples.
    pub accuracy: BroadcastFitAccuracy,
}

/// Result of [`fit_broadcast_ephemeris`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BroadcastFit {
    /// The set as solved in binary64.
    pub float: BroadcastFitSolution,
    /// The set with every ephemeris and clock field at the nearest multiple of its
    /// scale factor ([`quantize_broadcast_record`]).
    pub quantized: BroadcastFitSolution,
    /// Number of samples across the fit interval.
    pub sample_count: usize,
    /// Why the orbit iteration stopped: 1 the gradient test, 2 the cost test, 3 the
    /// step test, 4 both the cost and the step test. A fit that spent its
    /// evaluations (0) is returned inside [`BroadcastFitError::DidNotConverge`].
    pub status: i32,
    /// Residual evaluations of the orbit iteration, Jacobians not counted.
    pub nfev: usize,
    /// Jacobian evaluations of the orbit iteration.
    pub njev: usize,
    /// Final cost of the orbit iteration, half the sum of squared position
    /// residuals, square metres.
    pub cost: f64,
    /// Final gradient infinity norm on the scaled unknowns.
    pub optimality: f64,
}

/// Why a record has no broadcast representation.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
#[non_exhaustive]
pub enum BroadcastQuantizeError {
    /// The record is not a GPS LNAV or CNAV record.
    #[error("{satellite} {message:?} is not a GPS LNAV or CNAV record")]
    UnsupportedRecord {
        /// The record's satellite.
        satellite: GnssSatelliteId,
        /// The record's message.
        message: NavMessage,
    },
    /// A reference time is not a multiple of its scale factor within the week.
    #[error("{field} = {tow_s} s of week is not a multiple of {step_s} s within the week")]
    ReferenceTime {
        /// The field: `toe` or `toc`.
        field: &'static str,
        /// Its value, seconds of week.
        tow_s: f64,
        /// The scale factor of the field, seconds.
        step_s: f64,
    },
    /// A value does not fit the bit width of its field.
    #[error("{field} = {value} does not fit its field")]
    OutOfRange {
        /// The field, by its IS-GPS-200 name.
        field: &'static str,
        /// The value, in the units of the record.
        value: f64,
    },
}

/// Why [`fit_broadcast_ephemeris`] or [`broadcast_record_fit_accuracy`] has no
/// result.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum BroadcastFitError {
    /// An option or the reference time is outside its domain.
    #[error("broadcast fit input invalid: {field}: {reason}")]
    InvalidInput {
        /// The rejected input.
        field: &'static str,
        /// The rejected condition.
        reason: &'static str,
    },
    /// The satellite is not a GPS satellite.
    #[error("{0} is not a GPS satellite")]
    NotGps(GnssSatelliteId),
    /// The reference time is not a multiple of the message's scale factor, so no
    /// record of that message can state it.
    #[error("reference time {tow_s} s of week is not a multiple of {step_s} s within the week")]
    ReferenceTimeNotRepresentable {
        /// The reference time, seconds of week.
        tow_s: f64,
        /// The scale factor of the message's reference time, seconds.
        step_s: f64,
    },
    /// An epoch of the fit has no label in the time scale the source states its
    /// epochs in.
    #[error(
        "{t_j2000_s} s past J2000 in GPS time has no label in {time_scale:?}, the time scale \
         of the source"
    )]
    SourceTimeUndefined {
        /// The time scale the source is queried in.
        time_scale: TimeScale,
        /// The epoch, seconds past J2000 in GPS time.
        t_j2000_s: f64,
    },
    /// The fit interval holds too few samples.
    #[error("the fit interval holds {samples} samples; {needed} are needed")]
    TooFewSamples {
        /// Samples the interval and step give.
        samples: usize,
        /// Fewest samples a fit takes.
        needed: usize,
    },
    /// The source has no state for the satellite at an epoch of the fit.
    #[error("the source has no state for {satellite} at {t_j2000_s} s past J2000")]
    SourceGap {
        /// The satellite.
        satellite: GnssSatelliteId,
        /// The epoch, seconds past J2000 in GPS time.
        t_j2000_s: f64,
    },
    /// The source refused a state.
    #[error("the source refused a state: {0}")]
    Source(crate::Error),
    /// The relativistic term of the source clock cannot be formed at a sample.
    #[error(
        "the source clock of {satellite} at {t_j2000_s} s past J2000 has no relativistic term"
    )]
    ClockRelativityUnavailable {
        /// The satellite.
        satellite: GnssSatelliteId,
        /// The epoch, seconds past J2000 in GPS time.
        t_j2000_s: f64,
    },
    /// The source state at the reference time is not on a bound orbit.
    #[error("the source state at the reference time is not an elliptical orbit")]
    NotElliptical,
    /// The broadcast evaluator of the record's message has no state for the record
    /// at a sample of the fit interval: it refuses the record's elements, rate terms
    /// or clock, or the state is not finite.
    #[error("the record has no state {tk_s} s from its reference time: {source}")]
    RecordState {
        /// Time from the record's reference time, seconds.
        tk_s: f64,
        /// The refusal of the evaluator.
        source: crate::Error,
    },
    /// The length of the position difference between the record and the source at
    /// a sample, the clock difference in metres there, or the user range error
    /// formed from the two, is outside the binary64 range. Squares and sums of
    /// squares are formed scaled by a power of two and are not tested: a difference
    /// whose length is within the range has a finite maximum and RMS.
    #[error(
        "the difference between the record and the source {tk_s} s from the reference time is \
         outside the binary64 range"
    )]
    DifferenceNotFinite {
        /// Time from the record's reference time, seconds.
        tk_s: f64,
    },
    /// The trust-region solver returned an error.
    #[error("solver error: {0}")]
    Solver(TrfError),
    /// The iteration spent its evaluations before a convergence test passed.
    #[error("the fit spent its evaluations before converging (the result so far is attached)")]
    DidNotConverge {
        /// The fit as it stood.
        result: Box<BroadcastFit>,
    },
    /// The solved set has a value outside the range of its transmitted field.
    #[error("the fitted set has no broadcast representation: {source}")]
    NotRepresentable {
        /// The field that does not fit.
        source: BroadcastQuantizeError,
        /// The set as solved in binary64.
        float: Box<BroadcastFitSolution>,
    },
}

/// Fit a GPS broadcast ephemeris and clock parameter set to `source` over the fit
/// interval centred on `toe`.
///
/// `toe` is the reference time of the set, in GPS time, and `toc` is set equal to
/// it. It has to be a multiple of the message's reference time scale factor
/// ([`BroadcastFitMessage::reference_time_step_s`]). The source is read through
/// [`EphemerisSource::try_position_clock_at_j2000_s`] at every sample, so it has to
/// give a position and a clock across the whole interval. A source in any time
/// scale is read: each sample epoch is converted to the scale
/// [`EphemerisSource::query_time_scale`] declares, and a source that declares none
/// is read in GPS time.
///
/// See the [module documentation](self) for the formulation, the initial guess and
/// the convergence test.
///
/// A CNAV record of the fit states no accuracy prediction (URA indices 15), so a
/// [`BroadcastEphemeris`](crate::ephemeris::BroadcastEphemeris) gives no state from it under its
/// default policy. State the indices in the record, or select
/// [`BroadcastSelectionPolicy::RtklibNearestReference`](crate::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference).
///
/// # Errors
///
/// - [`BroadcastFitError::InvalidInput`], [`BroadcastFitError::NotGps`],
///   [`BroadcastFitError::ReferenceTimeNotRepresentable`],
///   [`BroadcastFitError::TooFewSamples`]: an input outside its domain, including
///   a source state that is not finite or is at the geocentre, where the user
///   range error has no radial direction.
/// - [`BroadcastFitError::SourceTimeUndefined`], [`BroadcastFitError::SourceGap`],
///   [`BroadcastFitError::Source`],
///   [`BroadcastFitError::ClockRelativityUnavailable`]: the source does not cover
///   the fit.
/// - [`BroadcastFitError::NotElliptical`], [`BroadcastFitError::Solver`],
///   [`BroadcastFitError::DidNotConverge`]: the iteration has no converged result.
/// - [`BroadcastFitError::RecordState`], [`BroadcastFitError::DifferenceNotFinite`]:
///   the solved set has no state at a sample, or a difference from the source
///   there has a length outside the binary64 range.
/// - [`BroadcastFitError::NotRepresentable`]: a solved value is outside the range
///   of its field; the binary64 solution is attached.
pub fn fit_broadcast_ephemeris(
    source: &dyn EphemerisSource,
    satellite: GnssSatelliteId,
    toe: GnssWeekTow,
    options: &BroadcastFitOptions,
) -> Result<BroadcastFit, BroadcastFitError> {
    validate_options(options)?;
    if satellite.system != GnssSystem::Gps {
        return Err(BroadcastFitError::NotGps(satellite));
    }
    validate_reference_time(toe, options.message)?;
    let toe = GnssWeekTow {
        tow_s: canonical_zero(toe.tow_s),
        ..toe
    };

    let reader = SourceReader::new(source, satellite);
    let toe_j2000_s = week_tow_j2000_s(toe);
    let times = sample_times(toe_j2000_s, options.fit_interval_s, options.sample_step_s)?;
    let samples = read_samples(&reader, &times)?;
    let half_interval_s = 0.5 * options.fit_interval_s;
    let cnav = options.message == BroadcastFitMessage::GpsCnav;
    let problem = OrbitProblem {
        parameter_count: options.message.parameter_count(),
        scale: parameter_scales(half_interval_s),
        toe_sow: toe.tow_s,
        tk_s: &samples.tk_s,
        target_m: &samples.position_m,
        clock: ClockPolynomial {
            af0: 0.0,
            af1: 0.0,
            af2: 0.0,
            toc_sow: toe.tow_s,
        },
    };
    let seed = seed_parameters(&reader, toe_j2000_s, toe.tow_s, half_interval_s, cnav)?;
    let u0 = problem.scaled(&seed);

    let solver_options = TrfOptions {
        ftol: options.ftol,
        xtol: options.xtol,
        gtol: options.gtol,
        max_nfev: Some(options.max_nfev),
        x_scale: XScale::Jac,
        ..TrfOptions::default()
    }
    .with_subproblem(options.subproblem);
    let solved = solve_model_with_host_and_options(&problem, &u0, &NetlibNumerics, &solver_options)
        .map_err(BroadcastFitError::Solver)?;
    let mut parameters = problem
        .parameters(&solved.x)
        .ok_or(BroadcastFitError::NotElliptical)?;
    parameters.elements.m0 = wrap_to_pi(parameters.elements.m0);
    parameters.elements.omega0 = wrap_to_pi(parameters.elements.omega0);

    let clock = fit_clock(&parameters, &problem.clock, &samples, half_interval_s)?;
    let float_record = fitted_record(
        options.message,
        satellite,
        toe,
        &parameters,
        clock,
        options.fit_interval_s,
    );
    let float = BroadcastFitSolution {
        record: float_record,
        accuracy: record_accuracy(&float_record, &samples)?,
    };
    let quantized_record = match quantize_broadcast_record(&float_record) {
        Ok(record) => record,
        Err(source) => {
            return Err(BroadcastFitError::NotRepresentable {
                source,
                float: Box::new(float),
            })
        }
    };
    let quantized = BroadcastFitSolution {
        record: quantized_record,
        accuracy: record_accuracy(&quantized_record, &samples)?,
    };

    let fit = BroadcastFit {
        float,
        quantized,
        sample_count: samples.tk_s.len(),
        status: solved.status,
        nfev: solved.nfev,
        njev: solved.njev,
        cost: solved.cost,
        optimality: solved.optimality,
    };
    if fit.status > 0 {
        Ok(fit)
    } else {
        Err(BroadcastFitError::DidNotConverge {
            result: Box::new(fit),
        })
    }
}

/// Differences of a GPS LNAV or CNAV record from `source` over the samples of a fit
/// centred on the record's `toe`.
///
/// The samples are those [`fit_broadcast_ephemeris`] takes for
/// [`BroadcastFitOptions::fit_interval_s`] and
/// [`BroadcastFitOptions::sample_step_s`]; the other options are not read. The
/// record's clock is the polynomial plus the relativistic term, without a group
/// delay, against the source clock with the relativistic term a user of the source
/// applies.
///
/// The record is evaluated as [`BroadcastEphemeris`](crate::ephemeris::BroadcastEphemeris)
/// evaluates it: at the time from its `toe` and from its `toc`, by
/// [`satellite_state`](crate::ephemeris::satellite_state) for LNAV and
/// [`satellite_state_cnav`](crate::ephemeris::satellite_state_cnav) for CNAV, with
/// the validation those run. A record either of them refuses (`√A` not positive,
/// `e` outside `[0, 1)`, `toe_sow` or `toc_sow` outside the week, a field that is
/// not finite) has no accuracy.
///
/// # Errors
///
/// [`BroadcastFitError::NotGps`] and [`BroadcastFitError::InvalidInput`] for a
/// record that is not GPS LNAV or CNAV in GPS time,
/// [`BroadcastFitError::RecordState`], carrying the refusal, where the evaluator
/// has no state for the record, [`BroadcastFitError::DifferenceNotFinite`] where
/// the length of a difference from the source is outside the binary64 range, and
/// the source errors of [`fit_broadcast_ephemeris`]: a source state at the
/// geocentre is [`BroadcastFitError::InvalidInput`].
pub fn broadcast_record_fit_accuracy(
    source: &dyn EphemerisSource,
    record: &BroadcastRecord,
    options: &BroadcastFitOptions,
) -> Result<BroadcastFitAccuracy, BroadcastFitError> {
    validate_sample_options(options)?;
    if record.satellite_id.system != GnssSystem::Gps {
        return Err(BroadcastFitError::NotGps(record.satellite_id));
    }
    if record_message(record).is_none() {
        return Err(invalid_input("record.message", "not GPS LNAV or CNAV"));
    }
    if record.toe.system != TimeScale::Gpst || record.toc.system != TimeScale::Gpst {
        return Err(invalid_input("record.toe", "not GPS time"));
    }
    let toe_j2000_s = week_tow_j2000_s(record.toe);
    if !toe_j2000_s.is_finite() {
        return Err(invalid_input("record.toe", "not finite"));
    }
    let times = sample_times(toe_j2000_s, options.fit_interval_s, options.sample_step_s)?;
    let toe_minus_toc_s = toe_j2000_s - week_tow_j2000_s(record.toc);
    // The record is an argument: what its evaluator refuses is reported before the
    // source is read.
    let states = record_states(record, times.iter().map(|time| time.tk_s), toe_minus_toc_s)?;
    let samples = read_samples(&SourceReader::new(source, record.satellite_id), &times)?;
    state_accuracy(&states, &samples)
}

/// A GPS LNAV or CNAV record with every ephemeris and clock field at the nearest
/// multiple of its IS-GPS-200 scale factor, as a receiver decodes the transmitted
/// message.
///
/// The table in the [module documentation](self) lists the fields. A halfway value
/// goes away from zero, and a value that goes to zero is positive zero, the value
/// of the integer zero a field holds. `M0`, `Ω0` and `ω` are first brought within
/// half a turn of zero. CNAV states the semi-major axis as `ΔA` and the node rate
/// as `ΔΩ̇`; the record's `√A` is the square root of `A_ref + ΔA`. The reference
/// times have to be on their grid already. Every other field of the record is kept.
///
/// # Errors
///
/// [`BroadcastQuantizeError::UnsupportedRecord`] for a record that is not GPS LNAV
/// or CNAV, [`BroadcastQuantizeError::ReferenceTime`] for a `toe` or `toc` off its
/// grid, and [`BroadcastQuantizeError::OutOfRange`] for a value, including a
/// non-finite one, outside the bit width of its field. A negative `√A` or `e`,
/// however near zero, is outside its field for either message, as
/// [`navigation::lnav::encode`](crate::navigation::lnav::encode) refuses it: an
/// unsigned field holds no negative value, and the CNAV `ΔA = (√A)² - A_ref` would
/// hand a negative `√A` back as a positive one.
pub fn quantize_broadcast_record(
    record: &BroadcastRecord,
) -> Result<BroadcastRecord, BroadcastQuantizeError> {
    let message = match record_message(record) {
        Some(message) if record.satellite_id.system == GnssSystem::Gps => message,
        _ => {
            return Err(BroadcastQuantizeError::UnsupportedRecord {
                satellite: record.satellite_id,
                message: record.message,
            })
        }
    };
    let step_s = message.reference_time_step_s();
    reference_time_on_grid("toe", record.elements.toe_sow, step_s)?;
    reference_time_on_grid("toc", record.clock.toc_sow, step_s)?;

    let source = &record.elements;
    let mut quantized = *record;
    quantized.toe.tow_s = canonical_zero(record.toe.tow_s);
    quantized.toc.tow_s = canonical_zero(record.toc.tow_s);
    match (message, record.cnav) {
        (BroadcastFitMessage::GpsCnav, Some(cnav)) => {
            // The square below has no sign: a negative `√A` is refused here, as the
            // unsigned LNAV `√A` field refuses it.
            if source.sqrt_a < 0.0 {
                return Err(BroadcastQuantizeError::OutOfRange {
                    field: "sqrt_a",
                    value: source.sqrt_a,
                });
            }
            let a = source.sqrt_a * source.sqrt_a;
            let delta_a = CNAV_DELTA_A.quantize(a - GPS_CNAV_A_REF_M, source.sqrt_a)?;
            let delta_omega_dot = CNAV_DELTA_OMEGA_DOT.quantize(
                source.omega_dot / core::f64::consts::PI - GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S,
                source.omega_dot,
            )?;
            quantized.elements = KeplerianElements {
                sqrt_a: (GPS_CNAV_A_REF_M + delta_a).sqrt(),
                e: CNAV_E.quantize(source.e, source.e)?,
                m0: CNAV_M0.quantize_angle(source.m0)?,
                delta_n: CNAV_DELTA_N0.quantize_semicircles(source.delta_n)?,
                omega0: CNAV_OMEGA0.quantize_angle(source.omega0)?,
                i0: CNAV_I0.quantize_semicircles(source.i0)?,
                omega: CNAV_OMEGA.quantize_angle(source.omega)?,
                omega_dot: (GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S + delta_omega_dot)
                    * core::f64::consts::PI,
                idot: CNAV_IDOT.quantize_semicircles(source.idot)?,
                cuc: CNAV_CUC.quantize(source.cuc, source.cuc)?,
                cus: CNAV_CUS.quantize(source.cus, source.cus)?,
                crc: CNAV_CRC.quantize(source.crc, source.crc)?,
                crs: CNAV_CRS.quantize(source.crs, source.crs)?,
                cic: CNAV_CIC.quantize(source.cic, source.cic)?,
                cis: CNAV_CIS.quantize(source.cis, source.cis)?,
                toe_sow: canonical_zero(source.toe_sow),
            };
            quantized.cnav = Some(CnavParameters {
                adot_m_s: CNAV_ADOT.quantize(cnav.adot_m_s, cnav.adot_m_s)?,
                delta_n0_dot_rad_s2: CNAV_DELTA_N0_DOT
                    .quantize_semicircles(cnav.delta_n0_dot_rad_s2)?,
                ..cnav
            });
            quantized.clock = ClockPolynomial {
                af0: CNAV_AF0.quantize(record.clock.af0, record.clock.af0)?,
                af1: CNAV_AF1.quantize(record.clock.af1, record.clock.af1)?,
                af2: CNAV_AF2.quantize(record.clock.af2, record.clock.af2)?,
                toc_sow: canonical_zero(record.clock.toc_sow),
            };
        }
        _ => {
            quantized.elements = KeplerianElements {
                sqrt_a: LNAV_SQRT_A.quantize(source.sqrt_a, source.sqrt_a)?,
                e: LNAV_E.quantize(source.e, source.e)?,
                m0: LNAV_M0.quantize_angle(source.m0)?,
                delta_n: LNAV_DELTA_N.quantize_semicircles(source.delta_n)?,
                omega0: LNAV_OMEGA0.quantize_angle(source.omega0)?,
                i0: LNAV_I0.quantize_semicircles(source.i0)?,
                omega: LNAV_OMEGA.quantize_angle(source.omega)?,
                omega_dot: LNAV_OMEGA_DOT.quantize_semicircles(source.omega_dot)?,
                idot: LNAV_IDOT.quantize_semicircles(source.idot)?,
                cuc: LNAV_CUC.quantize(source.cuc, source.cuc)?,
                cus: LNAV_CUS.quantize(source.cus, source.cus)?,
                crc: LNAV_CRC.quantize(source.crc, source.crc)?,
                crs: LNAV_CRS.quantize(source.crs, source.crs)?,
                cic: LNAV_CIC.quantize(source.cic, source.cic)?,
                cis: LNAV_CIS.quantize(source.cis, source.cis)?,
                toe_sow: canonical_zero(source.toe_sow),
            };
            quantized.clock = ClockPolynomial {
                af0: LNAV_AF0.quantize(record.clock.af0, record.clock.af0)?,
                af1: LNAV_AF1.quantize(record.clock.af1, record.clock.af1)?,
                af2: LNAV_AF2.quantize(record.clock.af2, record.clock.af2)?,
                toc_sow: canonical_zero(record.clock.toc_sow),
            };
        }
    }
    Ok(quantized)
}

/// One transmitted field: its name, scale factor and bit width.
#[derive(Debug, Clone, Copy)]
struct Field {
    name: &'static str,
    lsb: f64,
    bits: u32,
    signed: bool,
}

/// `2^exponent` for an exponent within `-62..=62`, exactly.
const fn two_pow(exponent: i32) -> f64 {
    if exponent >= 0 {
        (1_u64 << exponent) as f64
    } else {
        1.0 / (1_u64 << -exponent) as f64
    }
}

const fn signed(name: &'static str, lsb_exponent: i32, bits: u32) -> Field {
    Field {
        name,
        lsb: two_pow(lsb_exponent),
        bits,
        signed: true,
    }
}

const fn unsigned(name: &'static str, lsb_exponent: i32, bits: u32) -> Field {
    Field {
        name,
        lsb: two_pow(lsb_exponent),
        bits,
        signed: false,
    }
}

// IS-GPS-200 Tables 20-I and 20-III.
const LNAV_SQRT_A: Field = unsigned("sqrt_a", -19, 32);
const LNAV_E: Field = unsigned("e", -33, 32);
const LNAV_M0: Field = signed("m0", -31, 32);
const LNAV_DELTA_N: Field = signed("delta_n", -43, 16);
const LNAV_OMEGA0: Field = signed("omega0", -31, 32);
const LNAV_I0: Field = signed("i0", -31, 32);
const LNAV_OMEGA: Field = signed("omega", -31, 32);
const LNAV_OMEGA_DOT: Field = signed("omega_dot", -43, 24);
const LNAV_IDOT: Field = signed("idot", -43, 14);
const LNAV_CUC: Field = signed("cuc", -29, 16);
const LNAV_CUS: Field = signed("cus", -29, 16);
const LNAV_CRC: Field = signed("crc", -5, 16);
const LNAV_CRS: Field = signed("crs", -5, 16);
const LNAV_CIC: Field = signed("cic", -29, 16);
const LNAV_CIS: Field = signed("cis", -29, 16);
const LNAV_AF0: Field = signed("af0", -31, 22);
const LNAV_AF1: Field = signed("af1", -43, 16);
const LNAV_AF2: Field = signed("af2", -55, 8);

// IS-GPS-200 Tables 30-I and 30-III.
const CNAV_DELTA_A: Field = signed("delta_a", -9, 26);
const CNAV_ADOT: Field = signed("adot", -21, 25);
const CNAV_E: Field = unsigned("e", -34, 33);
const CNAV_M0: Field = signed("m0", -32, 33);
const CNAV_DELTA_N0: Field = signed("delta_n0", -44, 17);
const CNAV_DELTA_N0_DOT: Field = signed("delta_n0_dot", -57, 23);
const CNAV_OMEGA0: Field = signed("omega0", -32, 33);
const CNAV_I0: Field = signed("i0", -32, 33);
const CNAV_OMEGA: Field = signed("omega", -32, 33);
const CNAV_DELTA_OMEGA_DOT: Field = signed("delta_omega_dot", -44, 17);
const CNAV_IDOT: Field = signed("idot", -44, 15);
const CNAV_CUC: Field = signed("cuc", -30, 21);
const CNAV_CUS: Field = signed("cus", -30, 21);
const CNAV_CRC: Field = signed("crc", -8, 24);
const CNAV_CRS: Field = signed("crs", -8, 24);
const CNAV_CIC: Field = signed("cic", -30, 16);
const CNAV_CIS: Field = signed("cis", -30, 16);
const CNAV_AF0: Field = signed("af0", -35, 26);
const CNAV_AF1: Field = signed("af1", -48, 20);
const CNAV_AF2: Field = signed("af2", -60, 10);

impl Field {
    /// Smallest and largest transmitted integer.
    fn range(self) -> (f64, f64) {
        if self.signed {
            let half = (1_u64 << (self.bits - 1)) as f64;
            (-half, half - 1.0)
        } else {
            (0.0, ((1_u64 << self.bits) - 1) as f64)
        }
    }

    /// The integer nearest `value / lsb`, a halfway value away from zero. An
    /// integer has one zero: a value within half a scale factor below zero gives
    /// positive zero, as a value within half a scale factor above it does.
    fn nearest(self, value: f64) -> f64 {
        let count = (value / self.lsb).round();
        if count == 0.0 {
            0.0
        } else {
            count
        }
    }

    /// The transmitted integer for `value` in the field's own units, or the error
    /// naming `stated`, the value as the record states it. An unsigned field refuses
    /// every negative value, one nearer zero than half a scale factor included, as
    /// the subframe codec does.
    fn count(self, value: f64, stated: f64) -> Result<f64, BroadcastQuantizeError> {
        let count = self.nearest(value);
        let (least, most) = self.range();
        if (least..=most).contains(&count) && (self.signed || value >= 0.0) {
            Ok(count)
        } else {
            Err(BroadcastQuantizeError::OutOfRange {
                field: self.name,
                value: stated,
            })
        }
    }

    /// `value`, in the field's own units, at the nearest multiple of the scale
    /// factor.
    fn quantize(self, value: f64, stated: f64) -> Result<f64, BroadcastQuantizeError> {
        Ok(self.count(value, stated)? * self.lsb)
    }

    /// An angle or angular rate in radians, transmitted in semicircles.
    fn quantize_semicircles(self, value_rad: f64) -> Result<f64, BroadcastQuantizeError> {
        Ok(self.quantize(value_rad / core::f64::consts::PI, value_rad)? * core::f64::consts::PI)
    }

    /// An angle in radians that is the same angle a whole turn away: brought within
    /// half a turn of zero, and a value at plus half a turn stated as minus half a
    /// turn, the one end of the range the field holds.
    fn quantize_angle(self, value_rad: f64) -> Result<f64, BroadcastQuantizeError> {
        let wrapped = wrap_to_pi(value_rad);
        let (least, most) = self.range();
        let mut count = self.nearest(wrapped / core::f64::consts::PI);
        if count == most + 1.0 {
            count = least;
        }
        if (least..=most).contains(&count) {
            Ok(count * self.lsb * core::f64::consts::PI)
        } else {
            Err(BroadcastQuantizeError::OutOfRange {
                field: self.name,
                value: value_rad,
            })
        }
    }
}

fn reference_time_on_grid(
    field: &'static str,
    tow_s: f64,
    step_s: f64,
) -> Result<(), BroadcastQuantizeError> {
    if (0.0..SECONDS_PER_WEEK).contains(&tow_s) && tow_s % step_s == 0.0 {
        Ok(())
    } else {
        Err(BroadcastQuantizeError::ReferenceTime {
            field,
            tow_s,
            step_s,
        })
    }
}

/// The message of a GPS LNAV or CNAV record whose CNAV extension matches it.
fn record_message(record: &BroadcastRecord) -> Option<BroadcastFitMessage> {
    match (record.message, record.cnav.is_some()) {
        (NavMessage::GpsLnav, false) => Some(BroadcastFitMessage::GpsLnav),
        (NavMessage::GpsCnav, true) => Some(BroadcastFitMessage::GpsCnav),
        _ => None,
    }
}

fn invalid_input(field: &'static str, reason: &'static str) -> BroadcastFitError {
    BroadcastFitError::InvalidInput { field, reason }
}

fn canonical_zero(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

fn validate_sample_options(options: &BroadcastFitOptions) -> Result<(), BroadcastFitError> {
    if !(options.fit_interval_s.is_finite() && options.fit_interval_s > 0.0) {
        return Err(invalid_input("fit_interval_s", "not finite and positive"));
    }
    if options.fit_interval_s > SECONDS_PER_WEEK {
        return Err(invalid_input("fit_interval_s", "longer than a week"));
    }
    if !(options.sample_step_s.is_finite() && options.sample_step_s > 0.0) {
        return Err(invalid_input("sample_step_s", "not finite and positive"));
    }
    Ok(())
}

fn validate_options(options: &BroadcastFitOptions) -> Result<(), BroadcastFitError> {
    validate_sample_options(options)?;
    for (field, value) in [
        ("ftol", options.ftol),
        ("xtol", options.xtol),
        ("gtol", options.gtol),
    ] {
        if !(value.is_finite() && value >= 0.0) {
            return Err(invalid_input(field, "not finite and non-negative"));
        }
    }
    if options.max_nfev == 0 {
        return Err(invalid_input("max_nfev", "zero"));
    }
    Ok(())
}

fn validate_reference_time(
    toe: GnssWeekTow,
    message: BroadcastFitMessage,
) -> Result<(), BroadcastFitError> {
    if toe.system != TimeScale::Gpst {
        return Err(invalid_input("toe.system", "not GPS time"));
    }
    let step_s = message.reference_time_step_s();
    if reference_time_on_grid("toe", toe.tow_s, step_s).is_err() {
        return Err(BroadcastFitError::ReferenceTimeNotRepresentable {
            tow_s: toe.tow_s,
            step_s,
        });
    }
    Ok(())
}

/// The epoch a source that states its epochs in `time_scale` is queried at for the
/// GPS-time epoch `t_j2000_s`: the label of that instant in the scale, in seconds
/// past J2000, by the conversion RINEX single-point assembly applies to a receive
/// epoch. GPS, QZSS and Galileo time share their labels, and a source that declares
/// no scale is read in GPS time.
fn source_epoch_j2000_s(
    time_scale: Option<TimeScale>,
    t_j2000_s: f64,
) -> Result<f64, BroadcastFitError> {
    let time_scale = match time_scale {
        None | Some(TimeScale::Gpst | TimeScale::Qzsst | TimeScale::Gst) => return Ok(t_j2000_s),
        Some(time_scale) => time_scale,
    };
    ExactEpoch::from_j2000_seconds(t_j2000_s)
        .and_then(|epoch| product_epoch(epoch, time_scale))
        .map(ExactEpoch::j2000_seconds)
        .ok_or(BroadcastFitError::SourceTimeUndefined {
            time_scale,
            t_j2000_s,
        })
}

/// Seconds past J2000, in GPS time, of a GPS week and time of week.
fn week_tow_j2000_s(time: GnssWeekTow) -> f64 {
    f64::from(time.week) * SECONDS_PER_WEEK + time.tow_s - GPS_EPOCH_TO_J2000_S
}

/// The source over the fit interval.
struct Samples {
    /// Time of each sample from the reference time, seconds.
    tk_s: Vec<f64>,
    /// Source position at each sample, Earth-fixed metres.
    position_m: Vec<[f64; 3]>,
    /// Source clock at each sample with the relativistic term a user of the source
    /// applies, seconds.
    clock_s: Vec<f64>,
}

/// Sample times from the reference time: from minus half the interval in steps of
/// `sample_step_s`, with the last at plus half the interval.
fn sample_offsets(fit_interval_s: f64, sample_step_s: f64) -> Result<Vec<f64>, BroadcastFitError> {
    let half_interval_s = 0.5 * fit_interval_s;
    let steps = (fit_interval_s / sample_step_s).floor();
    if steps >= MAX_SAMPLES as f64 {
        return Err(invalid_input("sample_step_s", "gives too many samples"));
    }
    let mut offsets: Vec<f64> = (0..=steps as usize)
        .map(|index| (sample_step_s * index as f64 - half_interval_s).min(half_interval_s))
        .collect();
    if offsets.last().is_some_and(|&last| last < half_interval_s) {
        offsets.push(half_interval_s);
    }
    if offsets.len() < MIN_SAMPLES {
        return Err(BroadcastFitError::TooFewSamples {
            samples: offsets.len(),
            needed: MIN_SAMPLES,
        });
    }
    Ok(offsets)
}

/// One satellite of a source, read at GPS-time epochs.
struct SourceReader<'a> {
    source: &'a dyn EphemerisSource,
    satellite: GnssSatelliteId,
    /// The time scale the source states its epochs in, where it declares one.
    time_scale: Option<TimeScale>,
}

impl<'a> SourceReader<'a> {
    fn new(source: &'a dyn EphemerisSource, satellite: GnssSatelliteId) -> Self {
        Self {
            source,
            satellite,
            time_scale: source.query_time_scale(),
        }
    }

    /// Position and clock at the GPS-time epoch `t_j2000_s`, which the source
    /// states as `query_j2000_s`.
    fn position_clock_at(
        &self,
        t_j2000_s: f64,
        query_j2000_s: f64,
    ) -> Result<([f64; 3], f64), BroadcastFitError> {
        match self
            .source
            .try_position_clock_at_j2000_s(self.satellite, query_j2000_s)
        {
            Ok(Some(state)) => {
                let (position_m, clock_s) = state.value;
                if position_m.iter().all(|value| value.is_finite()) && clock_s.is_finite() {
                    Ok((position_m, clock_s))
                } else {
                    Err(invalid_input("source", "state is not finite"))
                }
            }
            Ok(None) => Err(BroadcastFitError::SourceGap {
                satellite: self.satellite,
                t_j2000_s,
            }),
            Err(error) => Err(BroadcastFitError::Source(error)),
        }
    }

    /// Position and clock at the GPS-time epoch `t_j2000_s`.
    fn position_clock(&self, t_j2000_s: f64) -> Result<([f64; 3], f64), BroadcastFitError> {
        let query_j2000_s = source_epoch_j2000_s(self.time_scale, t_j2000_s)?;
        self.position_clock_at(t_j2000_s, query_j2000_s)
    }

    /// Position at the GPS-time epoch `t_j2000_s`, and the clock there with the
    /// relativistic term a user of the source applies.
    fn position_user_clock(&self, t_j2000_s: f64) -> Result<([f64; 3], f64), BroadcastFitError> {
        let query_j2000_s = source_epoch_j2000_s(self.time_scale, t_j2000_s)?;
        let (position_m, clock_s) = self.position_clock_at(t_j2000_s, query_j2000_s)?;
        let relativity_s = match self.source.clock_relativity_for_state_s(
            self.satellite,
            query_j2000_s,
            position_m,
        ) {
            ClockRelativity::NotApplicable => 0.0,
            ClockRelativity::Term(term_s) if term_s.is_finite() => term_s,
            ClockRelativity::Term(_) | ClockRelativity::Unavailable => {
                return Err(BroadcastFitError::ClockRelativityUnavailable {
                    satellite: self.satellite,
                    t_j2000_s,
                })
            }
        };
        let user_clock_s = clock_s + relativity_s;
        if !user_clock_s.is_finite() {
            return Err(invalid_input("source", "state is not finite"));
        }
        Ok((position_m, user_clock_s))
    }
}

/// One sample of the fit interval.
#[derive(Debug, Clone, Copy)]
struct SampleTime {
    /// The epoch, seconds past J2000 in GPS time.
    t_j2000_s: f64,
    /// The epoch less the reference time, seconds: the time a record is evaluated
    /// at.
    tk_s: f64,
}

/// The samples of a fit interval centred on `toe_j2000_s`, at [`sample_offsets`].
fn sample_times(
    toe_j2000_s: f64,
    fit_interval_s: f64,
    sample_step_s: f64,
) -> Result<Vec<SampleTime>, BroadcastFitError> {
    Ok(sample_offsets(fit_interval_s, sample_step_s)?
        .into_iter()
        .map(|offset_s| {
            let t_j2000_s = toe_j2000_s + offset_s;
            SampleTime {
                t_j2000_s,
                tk_s: t_j2000_s - toe_j2000_s,
            }
        })
        .collect())
}

fn read_samples(
    reader: &SourceReader<'_>,
    times: &[SampleTime],
) -> Result<Samples, BroadcastFitError> {
    let mut samples = Samples {
        tk_s: Vec::with_capacity(times.len()),
        position_m: Vec::with_capacity(times.len()),
        clock_s: Vec::with_capacity(times.len()),
    };
    for time in times {
        let (position_m, clock_s) = reader.position_user_clock(time.t_j2000_s)?;
        samples.tk_s.push(time.tk_s);
        samples.position_m.push(position_m);
        samples.clock_s.push(clock_s);
    }
    Ok(samples)
}

/// The orbit parameters of one set.
#[derive(Debug, Clone, Copy)]
struct OrbitParameters {
    elements: KeplerianElements,
    /// The CNAV rate terms; `None` for LNAV.
    rates: Option<CnavRates>,
}

/// Orbit and clock of a parameter set `tk_s` from its `toe` and `clock_dt_s` from
/// its `toc`, by the evaluator of its message with the validation of the public
/// entry point: [`satellite_state`](crate::ephemeris::satellite_state) for LNAV and
/// [`satellite_state_cnav`](crate::ephemeris::satellite_state_cnav) for CNAV. The
/// error is the evaluator's refusal of the set or of its state.
fn evaluate(
    elements: &KeplerianElements,
    rates: Option<&CnavRates>,
    clock: &ClockPolynomial,
    tk_s: f64,
    clock_dt_s: f64,
) -> Result<SatelliteState, crate::Error> {
    let constants = ConstellationConstants::GPS;
    match rates {
        Some(rates) => satellite_state_cnav_at_deltas(
            elements, rates, clock, &constants, tk_s, clock_dt_s, 0.0,
        ),
        None => {
            satellite_state_at_deltas(elements, clock, &constants, tk_s, clock_dt_s, 0.0, false)
        }
    }
}

/// Divisors that turn the unknowns into units of about a metre of satellite
/// position, in the order of [`OrbitProblem::parameters`].
fn parameter_scales(half_interval_s: f64) -> [f64; CNAV_PARAMETERS] {
    let angle = 1.0 / GPS_CNAV_A_REF_M;
    let rate = angle / half_interval_s;
    [
        0.5 / GPS_CNAV_A_REF_M.sqrt(),
        angle,
        angle,
        angle,
        rate,
        angle,
        angle,
        rate,
        rate,
        angle,
        angle,
        1.0,
        1.0,
        angle,
        angle,
        1.0 / half_interval_s,
        2.0 * angle / (half_interval_s * half_interval_s),
    ]
}

/// The position residuals of a parameter set against the source samples.
struct OrbitProblem<'a> {
    parameter_count: usize,
    scale: [f64; CNAV_PARAMETERS],
    toe_sow: f64,
    tk_s: &'a [f64],
    target_m: &'a [[f64; 3]],
    /// A zero polynomial about `toe`: the orbit iteration reads no clock.
    clock: ClockPolynomial,
}

impl OrbitProblem<'_> {
    fn is_cnav(&self) -> bool {
        self.parameter_count == CNAV_PARAMETERS
    }

    /// The parameter set of scaled unknowns `u`: `√A`, `e·cos ω`, `e·sin ω`,
    /// `M0 + ω`, `Δn`, `Ω0`, `i0`, `Ω̇`, `IDOT`, `Cuc`, `Cus`, `Crc`, `Crs`, `Cic`,
    /// `Cis` and, for CNAV, `Ȧ` and `Δṅ0`. `None` outside the model's domain.
    fn parameters(&self, u: &[f64]) -> Option<OrbitParameters> {
        let value = |index: usize| u[index] * self.scale[index];
        let sqrt_a = value(0);
        let e_cos_omega = value(1);
        let e_sin_omega = value(2);
        let e = (e_cos_omega * e_cos_omega + e_sin_omega * e_sin_omega).sqrt();
        if !(sqrt_a.is_finite() && sqrt_a > 0.0 && e < 1.0) {
            return None;
        }
        let omega = if e == 0.0 {
            0.0
        } else {
            libm::atan2(e_sin_omega, e_cos_omega)
        };
        let elements = KeplerianElements {
            sqrt_a,
            e,
            m0: value(3) - omega,
            delta_n: value(4),
            omega0: value(5),
            i0: value(6),
            omega,
            omega_dot: value(7),
            idot: value(8),
            cuc: value(9),
            cus: value(10),
            crc: value(11),
            crs: value(12),
            cic: value(13),
            cis: value(14),
            toe_sow: self.toe_sow,
        };
        let rates = self.is_cnav().then(|| CnavRates {
            adot_m_s: value(15),
            delta_n0_dot_rad_s2: value(16),
        });
        Some(OrbitParameters { elements, rates })
    }

    /// The scaled unknowns of a parameter set, the inverse of [`Self::parameters`].
    fn scaled(&self, parameters: &OrbitParameters) -> Vec<f64> {
        let elements = &parameters.elements;
        let rates = parameters.rates.unwrap_or(CnavRates {
            adot_m_s: 0.0,
            delta_n0_dot_rad_s2: 0.0,
        });
        let values = [
            elements.sqrt_a,
            elements.e * libm::cos(elements.omega),
            elements.e * libm::sin(elements.omega),
            elements.m0 + elements.omega,
            elements.delta_n,
            elements.omega0,
            elements.i0,
            elements.omega_dot,
            elements.idot,
            elements.cuc,
            elements.cus,
            elements.crc,
            elements.crs,
            elements.cic,
            elements.cis,
            rates.adot_m_s,
            rates.delta_n0_dot_rad_s2,
        ];
        (0..self.parameter_count)
            .map(|index| values[index] / self.scale[index])
            .collect()
    }

    fn rows(&self) -> usize {
        3 * self.tk_s.len()
    }

    /// Residuals that make the solver refuse a trial point.
    fn refuse(&self, out: &mut Vec<f64>) {
        out.clear();
        out.resize(self.rows(), f64::NAN);
    }
}

impl ResidualModel for OrbitProblem<'_> {
    fn residual(&self, u: &[f64], out: &mut Vec<f64>) {
        out.clear();
        let Some(parameters) = self.parameters(u) else {
            self.refuse(out);
            return;
        };
        for (&tk_s, target_m) in self.tk_s.iter().zip(self.target_m) {
            let Ok(state) = evaluate(
                &parameters.elements,
                parameters.rates.as_ref(),
                &self.clock,
                tk_s,
                tk_s,
            ) else {
                self.refuse(out);
                return;
            };
            out.push(state.orbit.x_m - target_m[0]);
            out.push(state.orbit.y_m - target_m[1]);
            out.push(state.orbit.z_m - target_m[2]);
        }
    }

    /// Central differences over [`JACOBIAN_STEP`] either side, row-major.
    fn jacobian(&self, u: &[f64], _f0: &[f64], out: &mut Vec<f64>) {
        let rows = self.rows();
        let columns = u.len();
        out.clear();
        out.resize(rows * columns, 0.0);
        let mut shifted = u.to_vec();
        let mut above = Vec::with_capacity(rows);
        let mut below = Vec::with_capacity(rows);
        for column in 0..columns {
            let upper = u[column] + JACOBIAN_STEP;
            let lower = u[column] - JACOBIAN_STEP;
            shifted[column] = upper;
            self.residual(&shifted, &mut above);
            shifted[column] = lower;
            self.residual(&shifted, &mut below);
            shifted[column] = u[column];
            let span = upper - lower;
            for row in 0..rows {
                out[row * columns + column] = (above[row] - below[row]) / span;
            }
        }
    }

    fn jacobian_layout(&self) -> JacobianLayout {
        JacobianLayout::RowMajor
    }
}

/// The remainder of `angle_rad` on division by a turn, within half a turn of zero.
fn wrap_to_pi(angle_rad: f64) -> f64 {
    libm::remainder(angle_rad, core::f64::consts::TAU)
}

/// The osculating Keplerian elements of the source state at the reference time, as
/// the initial guess: the remaining parameters are zero.
fn seed_parameters(
    reader: &SourceReader<'_>,
    toe_j2000_s: f64,
    toe_sow: f64,
    half_interval_s: f64,
    cnav: bool,
) -> Result<OrbitParameters, BroadcastFitError> {
    let constants = ConstellationConstants::GPS;
    let mu = constants.gm_m3_s2;
    let omega_e = constants.omega_e_rad_s;
    let half_step_s = SEED_VELOCITY_HALF_STEP_S.min(half_interval_s);

    let (r, _) = reader.position_clock(toe_j2000_s)?;
    let (before, _) = reader.position_clock(toe_j2000_s - half_step_s)?;
    let (after, _) = reader.position_clock(toe_j2000_s + half_step_s)?;
    // Inertial velocity in the frame the Earth-fixed axes occupy at the reference
    // time: the Earth-fixed velocity plus `ω_e × r`.
    let span_s = 2.0 * half_step_s;
    let v = [
        (after[0] - before[0]) / span_s - omega_e * r[1],
        (after[1] - before[1]) / span_s + omega_e * r[0],
        (after[2] - before[2]) / span_s,
    ];

    let radius = norm3(r);
    let speed_squared = dot3(v, v);
    let a = 1.0 / (2.0 / radius - speed_squared / mu);
    let angular_momentum = [
        r[1] * v[2] - r[2] * v[1],
        r[2] * v[0] - r[0] * v[2],
        r[0] * v[1] - r[1] * v[0],
    ];
    let equatorial = (angular_momentum[0] * angular_momentum[0]
        + angular_momentum[1] * angular_momentum[1])
        .sqrt();
    if !(a.is_finite() && a > 0.0 && norm3(angular_momentum) > 0.0) {
        return Err(BroadcastFitError::NotElliptical);
    }
    let inclination = libm::atan2(equatorial, angular_momentum[2]);
    let node = if equatorial > 0.0 {
        libm::atan2(angular_momentum[0], -angular_momentum[1])
    } else {
        0.0
    };
    let (sin_node, cos_node) = (libm::sin(node), libm::cos(node));
    let (sin_i, cos_i) = (libm::sin(inclination), libm::cos(inclination));
    // In-plane axes: towards the ascending node, and a quarter turn on from it.
    let node_axis = [cos_node, sin_node, 0.0];
    let quarter_axis = [-cos_i * sin_node, cos_i * cos_node, sin_i];

    let r_dot_v = dot3(r, v);
    let energy_term = speed_squared - mu / radius;
    let eccentricity_vector = [
        (energy_term * r[0] - r_dot_v * v[0]) / mu,
        (energy_term * r[1] - r_dot_v * v[1]) / mu,
        (energy_term * r[2] - r_dot_v * v[2]) / mu,
    ];
    let e_cos_omega = dot3(eccentricity_vector, node_axis);
    let e_sin_omega = dot3(eccentricity_vector, quarter_axis);
    let e = (e_cos_omega * e_cos_omega + e_sin_omega * e_sin_omega).sqrt();
    if !e.is_finite() || e >= 1.0 {
        return Err(BroadcastFitError::NotElliptical);
    }
    let omega = if e == 0.0 {
        0.0
    } else {
        libm::atan2(e_sin_omega, e_cos_omega)
    };
    let latitude_argument = libm::atan2(dot3(r, quarter_axis), dot3(r, node_axis));
    let true_anomaly = latitude_argument - omega;
    let eccentric_anomaly = libm::atan2(
        (1.0 - e * e).sqrt() * libm::sin(true_anomaly),
        e + libm::cos(true_anomaly),
    );
    let mean_anomaly = eccentric_anomaly - e * libm::sin(eccentric_anomaly);

    Ok(OrbitParameters {
        elements: KeplerianElements {
            sqrt_a: a.sqrt(),
            e,
            m0: mean_anomaly,
            delta_n: 0.0,
            omega0: node + omega_e * toe_sow,
            i0: inclination,
            omega,
            omega_dot: 0.0,
            idot: 0.0,
            cuc: 0.0,
            cus: 0.0,
            crc: 0.0,
            crs: 0.0,
            cic: 0.0,
            cis: 0.0,
            toe_sow,
        },
        rates: cnav.then_some(CnavRates {
            adot_m_s: 0.0,
            delta_n0_dot_rad_s2: 0.0,
        }),
    })
}

/// The least-squares quadratic about `toe` through the source clock less the
/// relativistic term of the fitted orbit.
fn fit_clock(
    parameters: &OrbitParameters,
    zero_clock: &ClockPolynomial,
    samples: &Samples,
    half_interval_s: f64,
) -> Result<ClockPolynomial, BroadcastFitError> {
    let mut targets = Vec::with_capacity(samples.tk_s.len());
    for (&tk_s, &clock_s) in samples.tk_s.iter().zip(&samples.clock_s) {
        let state = evaluate(
            &parameters.elements,
            parameters.rates.as_ref(),
            zero_clock,
            tk_s,
            tk_s,
        )
        .map_err(|source| BroadcastFitError::RecordState { tk_s, source })?;
        targets.push(clock_s - state.clock.dt_rel_s);
    }
    // Normal equations in `s = tk / τ` about a central value of the targets, so the
    // three columns and the right-hand side are of order one.
    let offset = targets[targets.len() / 2];
    let mut moments = [0.0_f64; 5];
    let mut rhs = [0.0_f64; 3];
    for (&tk_s, &target) in samples.tk_s.iter().zip(&targets) {
        let s = tk_s / half_interval_s;
        let y = target - offset;
        let mut power = 1.0;
        for (order, moment) in moments.iter_mut().enumerate() {
            *moment += power;
            if order < 3 {
                rhs[order] += power * y;
            }
            power *= s;
        }
    }
    let coefficients = solve_quadratic_normal_equations(moments, rhs)
        .ok_or_else(|| invalid_input("sample_step_s", "samples do not determine the clock"))?;
    Ok(ClockPolynomial {
        af0: offset + coefficients[0],
        af1: coefficients[1] / half_interval_s,
        af2: coefficients[2] / (half_interval_s * half_interval_s),
        toc_sow: zero_clock.toc_sow,
    })
}

/// Solve the 3 by 3 normal equations of a quadratic fit, whose matrix entry
/// `(i, j)` is the moment `Σ s^(i+j)`, by Cholesky factorization.
fn solve_quadratic_normal_equations(moments: [f64; 5], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let l00 = moments[0].sqrt();
    let l10 = moments[1] / l00;
    let l20 = moments[2] / l00;
    let l11 = (moments[2] - l10 * l10).sqrt();
    let l21 = (moments[3] - l20 * l10) / l11;
    let l22 = (moments[4] - l20 * l20 - l21 * l21).sqrt();
    let z0 = rhs[0] / l00;
    let z1 = (rhs[1] - l10 * z0) / l11;
    let z2 = (rhs[2] - l20 * z0 - l21 * z1) / l22;
    let c2 = z2 / l22;
    let c1 = (z1 - l21 * c2) / l11;
    let c0 = (z0 - l10 * c1 - l20 * c2) / l00;
    [c0, c1, c2]
        .iter()
        .all(|value| value.is_finite())
        .then_some([c0, c1, c2])
}

/// The broadcast record of a fitted parameter set.
fn fitted_record(
    message: BroadcastFitMessage,
    satellite: GnssSatelliteId,
    toe: GnssWeekTow,
    parameters: &OrbitParameters,
    clock: ClockPolynomial,
    fit_interval_s: f64,
) -> BroadcastRecord {
    let cnav = parameters.rates.map(|rates| CnavParameters {
        adot_m_s: rates.adot_m_s,
        delta_n0_dot_rad_s2: rates.delta_n0_dot_rad_s2,
        top: toe,
        ura_ed_index: 15,
        ura_ned0_index: 15,
        ura_ned1_index: 0,
        ura_ned2_index: 0,
        transmission_time_sow: toe.tow_s,
        flags: None,
    });
    let lnav = cnav.is_none();
    BroadcastRecord {
        satellite_id: satellite,
        message: message.nav_message(),
        issue_of_data: lnav.then_some(BroadcastIssue {
            issue: 0,
            message: NavMessage::GpsLnav,
        }),
        week: toe.week,
        toe,
        toc: toe,
        elements: parameters.elements,
        clock,
        group_delays: BroadcastGroupDelays::default(),
        cnav,
        sv_health: 0.0,
        sv_accuracy_m: None,
        fit_interval_s: lnav.then_some(fit_interval_s),
        stated: if lnav {
            StatedNavFields {
                orbit6_field4: Some(0.0),
                orbit7_field2: Some(fit_interval_s / 3600.0),
                ..StatedNavFields::default()
            }
        } else {
            StatedNavFields::default()
        },
    }
}

/// The state of `record` at each time `tk_s` from its `toe`; `toe_minus_toc_s` is
/// the time from the record's clock reference time to its ephemeris reference
/// time.
fn record_states(
    record: &BroadcastRecord,
    tk_s: impl Iterator<Item = f64>,
    toe_minus_toc_s: f64,
) -> Result<Vec<SatelliteState>, BroadcastFitError> {
    let rates = record.cnav.map(|cnav| CnavRates {
        adot_m_s: cnav.adot_m_s,
        delta_n0_dot_rad_s2: cnav.delta_n0_dot_rad_s2,
    });
    tk_s.map(|tk_s| {
        evaluate(
            &record.elements,
            rates.as_ref(),
            &record.clock,
            tk_s,
            tk_s + toe_minus_toc_s,
        )
        .map_err(|source| BroadcastFitError::RecordState { tk_s, source })
    })
    .collect()
}

/// Differences of `record` from the samples of a fit about its `toe`, with its
/// `toc` equal to its `toe`.
fn record_accuracy(
    record: &BroadcastRecord,
    samples: &Samples,
) -> Result<BroadcastFitAccuracy, BroadcastFitError> {
    let states = record_states(record, samples.tk_s.iter().copied(), 0.0)?;
    state_accuracy(&states, samples)
}

/// The part of `difference` along the direction of `position`, `R = d·r / |r|`,
/// and the length of the rest, `|d - R r / |r||`; `None` for a position at the
/// geocentre, which has no radial direction.
///
/// Each vector is scaled first by the power of two that brings its largest
/// component into `[1, 2)` ([`exponent_split`]), and both results are scaled back
/// by the exponent of `difference`. Scaling by a power of two is exact, so the two
/// equal the plain arithmetic on the vectors as given bit for bit wherever that
/// neither overflows nor underflows, and no product or square overflows however
/// far from the origin the two vectors are: both results are at most the length of
/// `difference`, and finite where it is.
fn radial_and_transverse(difference: [f64; 3], position: [f64; 3]) -> Option<(f64, f64)> {
    let (position, _) = exponent_split(position)?;
    // A zero difference has no exponent and needs no scaling.
    let (difference, exponent) = exponent_split(difference).unwrap_or((difference, 0));
    let radius = norm3(position);
    let radial = dot3(difference, position) / radius;
    let across = [
        difference[0] - radial * position[0] / radius,
        difference[1] - radial * position[1] / radius,
        difference[2] - radial * position[2] / radius,
    ];
    let mut radial_m = libm::scalbn(radial, exponent);
    let mut transverse_m = libm::scalbn(scaled_norm3(across), exponent);
    if !radial_m.is_finite() || !transverse_m.is_finite() {
        let length_m = libm::scalbn(norm3(difference), exponent);
        if length_m.is_finite() {
            if !radial_m.is_finite() {
                radial_m = length_m.copysign(radial);
            }
            if !transverse_m.is_finite() {
                transverse_m = length_m;
            }
        }
    }
    Some((radial_m, transverse_m))
}

/// Differences of the record states `states` from the samples they were evaluated
/// at.
///
/// Every length and RMS is formed with its terms scaled by a power of two
/// ([`scaled_norm3`], [`rms`]), so a difference whose length is within the binary64
/// range has a finite maximum and RMS however large its squares are. Where nothing
/// overflows or underflows the scaling is exact and the results are those of the
/// plain sums of squares bit for bit.
fn state_accuracy(
    states: &[SatelliteState],
    samples: &Samples,
) -> Result<BroadcastFitAccuracy, BroadcastFitError> {
    let weights = SisreWeights::montenbruck_2018(GnssSystem::Gps, OrbitRegime::Meo)
        .ok_or_else(|| invalid_input("satellite", "no user range error weights"))?;
    // Position, orbit-only user range error, clock, user range error.
    let mut values: [Vec<f64>; 4] = core::array::from_fn(|_| Vec::with_capacity(states.len()));
    let mut maxima = [0.0_f64; 4];
    for (index, state) in states.iter().enumerate() {
        let tk_s = samples.tk_s[index];
        let not_finite = || BroadcastFitError::DifferenceNotFinite { tk_s };
        let source = samples.position_m[index];
        let difference = [
            state.orbit.x_m - source[0],
            state.orbit.y_m - source[1],
            state.orbit.z_m - source[2],
        ];
        let position_m = scaled_norm3(difference);
        if !position_m.is_finite() {
            return Err(not_finite());
        }
        // The user range error reads the along-track and cross-track parts only
        // through the sum of their squares.
        let (radial_m, transverse_m) = radial_and_transverse(difference, source)
            .ok_or_else(|| invalid_input("source", "state at the geocentre"))?;
        let components = RtnComponents {
            radial_m,
            transverse_m,
            normal_m: 0.0,
        };
        // A clock difference past the largest binary64 value has no length in
        // metres, and the user range error with it none either.
        let clock_m =
            C_M_S * (state.clock.dt_clock_poly_s + state.clock.dt_rel_s - samples.clock_s[index]);
        let orbit_ure_m = weights.orbit_only_m(components).map_err(|_| not_finite())?;
        let ure_m = weights
            .with_clock_m(components, clock_m)
            .map_err(|_| not_finite())?;
        let sample = [position_m, orbit_ure_m, clock_m.abs(), ure_m];
        for slot in 0..4 {
            values[slot].push(sample[slot]);
            maxima[slot] = maxima[slot].max(sample[slot]);
        }
    }
    let [position_rms_m, orbit_ure_rms_m, clock_rms_m, ure_rms_m] = values.map(|slot| rms(&slot));
    Ok(BroadcastFitAccuracy {
        position_max_m: maxima[0],
        position_rms_m,
        orbit_ure_max_m: maxima[1],
        orbit_ure_rms_m,
        clock_max_m: maxima[2],
        clock_rms_m,
        ure_max_m: maxima[3],
        ure_rms_m,
    })
}

#[cfg(test)]
mod tests;
