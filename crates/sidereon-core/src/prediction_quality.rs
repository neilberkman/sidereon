//! Quality of a predicted orbit and clock against truth, in receiver terms.
//!
//! [`assess_prediction`] differences a predicted ephemeris against a truth
//! ephemeris for a set of satellites over a time span and states the
//! differences three ways: on the orbit frame of the truth orbit, as the
//! signal-in-space range error, and as the range and range-rate errors of the
//! receivers of a grid over the Earth that see the satellite, with the same
//! errors as code phase in chips and as Doppler in hertz.
//! [`prediction_continuity`] differences two predictions over the epochs both
//! cover and reports the largest differences.
//!
//! Both sides are anything that implements
//! [`EphemerisSource`]: an SP3 product
//! against a broadcast ephemeris, two SP3 products, a precise interpolant, an
//! SSR- or SBAS-corrected source. [`crate::orbit_scoring::score_orbit`] bins
//! the same orbit and clock differences by prediction horizon against an SP3
//! reference; this module takes any source as truth and adds the receiver
//! grid.
//!
//! # Sources and time
//!
//! The epochs of a [`PredictionSpan`] are seconds since J2000 on the time axis
//! both sources are queried on. Two sources that declare different time scales
//! ([`EphemerisSource::query_time_scale`])
//! are refused; a source that declares none is read on the other's axis.
//!
//! Each source is read at an epoch `t` and at `t - h` and `t + h`, with `h`
//! the [`PredictionQualityOptions::velocity_half_step_s`], through
//! [`EphemerisSource::try_position_optional_clock_selected_at_j2000_s`].
//! An epoch is scored where both sources return a position at `t` and both
//! return one at `t - h`, or both at `t + h`.
//!
//! A product can state a position for a satellite and no clock: an SP3 record
//! whose clock is the missing-value marker, or every record of an orbit-only
//! product. Such an epoch is scored on its orbit. It has the orbit
//! differences, the orbit-only signal-in-space range error and the
//! line-of-sight errors of the orbit, and no clock difference, as
//! [`crate::broadcast_comparison::compare`] and
//! [`crate::orbit_scoring::score_orbit`] count it.
//!
//! - The velocity the orbit frame is built from is the difference of the
//!   truth positions alone: centered over `2 h`, one-sided where the truth
//!   source has one neighbour, as [`crate::orbit_scoring`] forms its
//!   Earth-fixed reference velocity.
//! - The velocities and clock rates of the range-rate error are differences
//!   over the same instants in both sources: centered where both have both
//!   neighbours, one-sided on the shared side otherwise. A one-sided
//!   difference of a navigation orbit over half a second is 0.03 m/s from the
//!   velocity, the same in both sources to parts in 1e7, so it cancels in the
//!   error only where both are formed alike.
//! - Those rates rest on instants inside the span: at the first epoch they
//!   are differences of `t` and `t + h`, and at the last of `t - h` and `t`.
//!   A neighbour outside the span is used only where the two sources share
//!   none inside it, as in a span of one epoch.
//!
//! The neighbours are read from the record the source selects at `t`, so a
//! broadcast ephemeris that changes records inside `t - h ..= t + h`
//! contributes no step to its own rates.
//!
//! A source is read wherever it returns a state. An SP3 product returns one
//! up to 900 s beyond its first and last records, extrapolated from its
//! interpolant with the clock held at the end record, and a span that reaches
//! past the records of either source scores those epochs as well; keep the
//! span within the records of both. Inside its records the velocity of an SP3
//! source is the derivative of its eleven-node interpolant, which is least
//! accurate beside the first and last records, where the nodes lie to one
//! side. The relativistic term of an SP3 clock is formed from a velocity over
//! 1 ms, as RTKLIB forms it, and the rounding of the interpolated positions
//! leaves a few 1e-6 m/s in the rate of that clock.
//!
//! The clocks compared are the clocks a positioning model applies: a product
//! clock that leaves the periodic relativistic term to the user (SP3, RINEX
//! clock) has the term
//! [`EphemerisSource::clock_relativity_for_state_s`]
//! reports added, as RTKLIB `peph2pos` adds it, and a broadcast clock carries
//! its own. No group delay is applied to either side. Where the term cannot
//! be formed the epoch has no clock difference.
//!
//! The positions are differenced as the sources state them. No frame
//! transformation and no antenna offset is applied: an SP3 position is the
//! centre of mass and a broadcast position the antenna phase centre, so a
//! comparison of one against the other carries that offset in its radial
//! mean.
//!
//! # Orbit and clock differences
//!
//! Each position difference `predicted - truth` is resolved into radial,
//! along-track and cross-track components of the truth orbit
//! ([`RtnComponents`]: radial `R` along the position, normal `N` along
//! `r x v`, transverse `T = N x R`).
//!
//! - [`TriadVelocity::Inertial`] (the default) builds the frame from the
//!   inertial velocity `v + omega x r` of the truth state
//!   ([`crate::orbit_scoring::inertial_velocity_from_earth_fixed`]) and
//!   projects with [`crate::orbit_scoring::rtn_components`], the Orekit
//!   13.1.10 `LOFType.QSW` projection.
//! - [`TriadVelocity::EarthFixed`] builds it from the Earth-fixed velocity as
//!   it stands, the frame of [`crate::broadcast_comparison`] and the
//!   Earth-fixed frame of [`crate::orbit_scoring::score_orbit`]. `T` and `N`
//!   are then aligned with the ground track. What is reproduced bit for bit
//!   is listed under [Reference implementations](#reference-implementations).
//!
//! The radial component and the length of the difference are the same on
//! either frame. The clock difference is `c (dt_predicted - dt_truth)` in
//! meters, and its rate in meters per second.
//!
//! With [`ClockDatum::EpochSystemMedian`] (the default) the median clock
//! difference of the requested satellites of a constellation at an epoch is
//! removed from each of them, and the median clock-rate difference from each
//! rate: a receiver clock absorbs an offset common to the satellites it
//! tracks, and its drift a common rate. An epoch with one clocked satellite of
//! a constellation then has no clock error, so an assessment of a single
//! satellite reports clock terms only under [`ClockDatum::Unadjusted`].
//!
//! # Signal-in-space range error
//!
//! The orbit-only and combined signal-in-space range errors are
//! [`SisreWeights::orbit_only_m`] and [`SisreWeights::with_clock_m`], with the
//! global-average weights of Montenbruck, Steigenberger and Hauschild (2015)
//! for the constellation and orbit regime of the truth state
//! ([`SisreWeights::montenbruck_2018`]) or caller-supplied weights.
//!
//! # Line of sight over a receiver grid
//!
//! A [`ReceiverGrid`] is a set of receivers fixed to the Earth. At each epoch
//! the receivers that see the truth position of the satellite at or above
//! [`PredictionQualityOptions::elevation_mask_deg`] each contribute one range
//! error and one range-rate error, and the statistics are the largest
//! magnitude and the root mean square over those receivers
//! ([`LineOfSightErrorStats`]). Over the span the largest magnitude is the
//! largest of the epochs, and the root mean square pools every receiver and
//! epoch pair: `sqrt(sum_e n_e rms_e^2 / sum_e n_e)` with `n_e` the receivers
//! that see the satellite at epoch `e`.
//!
//! The geometry, for a receiver at `u` with zero Earth-fixed velocity and a
//! satellite at `r` with Earth-fixed velocity `v`:
//!
//! ```text
//! rho(r)       = |r - u| + omega_e (r_x u_y - r_y u_x) / c
//! rho_dot(r,v) = e . v   + omega_e (v_x u_y - v_y u_x) / c,   e = (r - u) / |r - u|
//!
//! range error      = rho(r_p) - rho(r_t)             - c (dt_p - dt_t)
//! range-rate error = rho_dot(r_p, v_p) - rho_dot(r_t, v_t) - c (dt_dot_p - dt_dot_t)
//! ```
//!
//! `rho` is the range of RTKLIB `geodist`, the geometric distance with the
//! first-order Earth-rotation term for a satellite position at the
//! transmission epoch, and `rho_dot` is its time derivative. RTKLIB `resdop`
//! forms a range rate too, with the Earth-rotation term
//! `omega_e (v_y u_x - v_x u_y) / c` for a receiver at rest: the same
//! magnitude with the opposite sign, which is not the derivative of the
//! `geodist` term. `rho_dot` follows `geodist`, so that the range-rate error
//! is the rate of the range error, and departs from `resdop` by
//! `2 omega_e (dv_x u_y - dv_y u_x) / c` for a velocity difference `dv`: at
//! most 3.2e-10 m/s for 1e-4 m/s. Each epoch of the span is taken as a
//! transmission epoch. The elevation is that of RTKLIB
//! `satazel`: the angle of `e` above the plane normal to the ellipsoid at the
//! receiver, the value [`crate::geometry::azimuth_elevation_rtklib`] returns.
//! `line_of_sight_orbit` leaves the clock terms out and `line_of_sight`
//! includes them under the selected [`ClockDatum`].
//!
//! [`ReceiverGrid::equal_area`] places receivers on the WGS 84 ellipsoid at
//! zero height where `sin(latitude)` and the longitude are each evenly
//! spaced, at the middle of each cell. On a sphere those cells have equal
//! areas, so an unweighted mean over the receivers is a mean by area; on the
//! ellipsoid the areas agree within 1.4 percent. With a 0 degree mask that
//! mean is the average the SISRE weights are defined by: on the default grid
//! the root mean square of the range error of a GPS satellite is within 3
//! percent of its SISRE, orbit only and with the clock.
//!
//! # Code phase and Doppler
//!
//! A range error `d` is a code-phase error of `d f_chip / c` chips and a
//! range-rate error `d_dot` a Doppler error of magnitude `d_dot f / c` hertz,
//! for the chip rate and carrier frequency of
//! [`PredictionQualityOptions`]: GPS L1 C/A by default, 1.023 Mchip/s and
//! 1575.42 MHz. The statistics are magnitudes, so the sign of the Doppler
//! convention ([`crate::velocity::range_rate_to_doppler`]) does not enter.
//!
//! # Reference implementations
//!
//! The statements below are about an epoch this module scores, one where both
//! sources have a position at the epoch and at a shared neighbour instant. A
//! statistic over a span agrees with that of another function where the two
//! score the same epochs.
//!
//! - Orbit differences under [`TriadVelocity::EarthFixed`]: the radial,
//!   along-track and cross-track components, the length of the difference and
//!   the orbit-only SISRE are those of
//!   [`crate::broadcast_comparison::compare`] and of the Earth-fixed frame of
//!   [`crate::orbit_scoring::score_orbit`], bit for bit, for any two sources
//!   those functions accept.
//! - Orbit differences under [`TriadVelocity::Inertial`]: Orekit 13.1.10
//!   `LOFType.QSW` through [`crate::orbit_scoring::rtn_components`].
//! - Clock differences and the SISRE with the clock, for a broadcast
//!   ephemeris against an SP3 product: those of `score_orbit` under either
//!   [`ClockDatum`], bit for bit, and under [`ClockDatum::Unadjusted`] the
//!   raw clock differences of `compare`. All three add the `peph2pos`
//!   relativistic term to the SP3 clock.
//! - Clock differences of two SP3 products: no bit-for-bit reference.
//!   `score_orbit` adds the relativistic term to neither clock and this
//!   module adds each product's own to it, so the two differ by
//!   `2 (r_p . v_p - r_t . v_t) / c` meters: below 2e-4 m for orbits within a
//!   meter and a millimeter per second of each other.
//! - Clock datum: [`ClockDatum::EpochSystemMedian`] is the datum of
//!   `score_orbit`, one median per constellation taken where two or more of
//!   its satellites have a clock difference. The datum-removed clock of
//!   `compare` is one median over every satellite at the epoch whatever its
//!   constellation, taken from one satellite upward. The two are the same
//!   number, and the datum-removed clock of `compare` is reproduced bit for
//!   bit, where the satellites are of one constellation and two or more of
//!   them have a clock difference at the epoch.
//! - SISRE: [`SisreWeights`], the weights of Montenbruck et al. (2015).
//! - Range and elevation of one receiver: RTKLIB `geodist` and `satazel`.
//! - Range rate of one receiver: the time derivative of the `geodist` range.
//!   RTKLIB `resdop` is not reproduced; see
//!   [the geometry](#line-of-sight-over-a-receiver-grid).
//! - The grid statistics and the continuity measure have no reference
//!   implementation. They follow the geometry above; the tests check them
//!   against the same quantities formed from
//!   [`crate::geometry::azimuth_elevation_rtklib`] and the linearized
//!   projection with a derived bound, and against the SISRE.
//!
//! The velocity and the clock rate of each source over the half step, its
//! range and range rate at each receiver, every difference of the two sources
//! and every statistic are `f64` quantities. One larger than the largest
//! `f64` is refused with [`PredictionQualityError::NonFiniteResult`]. One
//! that is not is returned: where a product or a partial sum of the usual
//! arithmetic is beyond the largest `f64` on the way to it, the quantity is
//! formed again in scaled arithmetic. That arithmetic has no reference
//! implementation, and the tests check it against exact rational arithmetic.
//!
//! # References
//!
//! - O. Montenbruck, P. Steigenberger, A. Hauschild, "Broadcast versus precise
//!   ephemerides: a multi-GNSS perspective", GPS Solutions 19, 2015, 321-333,
//!   doi:10.1007/s10291-014-0390-8.
//! - O. Montenbruck, P. Steigenberger, A. Hauschild, "Multi-GNSS signal-in-space
//!   range error assessment - Methodology and results", Advances in Space
//!   Research 61(12), 2018, 3020-3038, doi:10.1016/j.asr.2018.03.041.
//! - T. Takasu, RTKLIB: `geodist` and `satazel` in `rtkcmn.c`, `peph2pos` in
//!   `preceph.c`, `resdop` in `pntpos.c`.
//! - IS-GPS-200, the GPS L1 carrier frequency and C/A chipping rate.

use std::collections::BTreeMap;

use crate::astro::math::ad::ScaledF64;
use crate::astro::math::vec3::{dot3, sub3};
use crate::astro::time::model::TimeScale;
use crate::constants::{C_M_S, F_L1_HZ, OMEGA_E_DOT_RAD_S};
use crate::dop::ecef_to_enu_rotation;
use crate::estimation::substrate::frames::{
    rtklib_ecef2pos, rtklib_local_frame_defined, rtklib_range_and_los, rtklib_satazel_in_frame,
};
use crate::frame::{geodetic_to_itrf, Wgs84Geodetic};
use crate::geometry::range::sagnac_range_rate_first_order;
use crate::geometry::visible_at_elevation_mask_rad;
use crate::orbit_scoring::{
    add_earth_rotation, binary_exponent, error_stats, finite3, largest_magnitude, max_abs,
    median_by_epoch, orbit_difference, reference_velocity, resolve_weights, rms, rtn_components,
    scaled_norm3, triad_is_defined, validate_velocity_half_step, velocity_instants,
    velocity_instants_are_valid, ClockDatum, ErrorStats, OrbitRegime, OrbitScoreError,
    RtnComponents, SisreWeightSelection, SisreWeights, TriadVelocity, DEFAULT_VELOCITY_HALF_STEP_S,
};
use crate::signal::CA_CHIP_RATE_HZ;
use crate::spp::{ClockRelativity, EphemerisSource};
use crate::velocity::signed_velocity_ratio;
use crate::{Error, GnssSatelliteId, GnssSystem};

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

/// Which of the two compared sources a finding concerns.
///
/// [`prediction_continuity`] names its later prediction
/// [`ComparedSource::Predicted`] and its earlier one [`ComparedSource::Truth`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ComparedSource {
    /// The predicted source.
    Predicted,
    /// The truth source.
    Truth,
}

impl core::fmt::Display for ComparedSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            ComparedSource::Predicted => "predicted source",
            ComparedSource::Truth => "truth source",
        })
    }
}

/// Why a prediction could not be assessed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PredictionQualityError {
    /// An argument is non-finite or outside its domain.
    #[error("invalid prediction quality {field}: {reason}")]
    InvalidInput {
        /// The rejected argument.
        field: &'static str,
        /// Why it was rejected.
        reason: &'static str,
    },
    /// The two sources declare different query time scales.
    #[error(
        "predicted source time scale {} does not match truth time scale {}",
        .predicted.abbrev(),
        .truth.abbrev()
    )]
    TimeScaleMismatch {
        /// Time scale the predicted source is queried in.
        predicted: TimeScale,
        /// Time scale the truth source is queried in.
        truth: TimeScale,
    },
    /// A source refused a state it could otherwise produce, such as a
    /// corrected source that reads UT1 outside its table under a strict
    /// policy.
    #[error("the {product} refused a state for {satellite} at epoch {epoch_index}: {error}")]
    SourceRefused {
        /// The source that refused.
        product: ComparedSource,
        /// The satellite.
        satellite: GnssSatelliteId,
        /// Index of the epoch in the span.
        epoch_index: usize,
        /// What the source reported.
        error: Error,
    },
    /// A source returned a non-finite position or clock, or a clock that is
    /// not finite with its relativistic term.
    #[error("the {product} state of {satellite} at epoch {epoch_index} is not finite")]
    NonFiniteState {
        /// The source that returned the state.
        product: ComparedSource,
        /// The satellite.
        satellite: GnssSatelliteId,
        /// Index of the epoch in the span.
        epoch_index: usize,
    },
    /// The truth position and velocity of a satellite define no orbit frame
    /// (a zero position, or a velocity parallel to it).
    #[error("the truth state of {satellite} at epoch {epoch_index} defines no orbit frame")]
    DegenerateTruthState {
        /// The satellite.
        satellite: GnssSatelliteId,
        /// Index of the epoch in the span.
        epoch_index: usize,
    },
    /// The published weight table has no row for a satellite's constellation
    /// and orbit regime.
    #[error("no published SISRE weights for satellite {satellite} in a {regime} orbit")]
    NoSisreWeights {
        /// The satellite.
        satellite: GnssSatelliteId,
        /// The orbit regime found for it.
        regime: OrbitRegime,
    },
    /// The truth state of a satellite is not a bound orbit, so it has no orbit
    /// regime.
    #[error("the truth state of satellite {satellite} gives no orbit regime")]
    UndeterminedOrbitRegime {
        /// The satellite.
        satellite: GnssSatelliteId,
    },
    /// A velocity, a rate, a difference or a statistic is larger than the
    /// largest `f64`, or the predicted position of a satellite is at a
    /// receiver of the grid that sees it, where the range rate has no line of
    /// sight to be taken along.
    #[error("a difference or statistic of {satellite} is not finite")]
    NonFiniteResult {
        /// The satellite whose differences are not finite.
        satellite: GnssSatelliteId,
    },
}

fn invalid_input(field: &'static str, reason: &'static str) -> PredictionQualityError {
    PredictionQualityError::InvalidInput { field, reason }
}

// ---------------------------------------------------------------------------
// Span.
// ---------------------------------------------------------------------------

/// Largest number of epochs a [`PredictionSpan`] holds.
pub const MAX_SPAN_EPOCHS: usize = 1_000_000;

/// A regularly sampled time span: the epochs `start, start + step, ...` up to
/// and including `end`, with a last epoch at `end` where the steps fall short
/// of it, as the window of [`crate::broadcast_comparison::compare_window`] is
/// sampled. A span whose end is its start is that one epoch, whatever the
/// step.
///
/// The instants are seconds since J2000 on the time axis the compared sources
/// are queried on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredictionSpan {
    start_j2000_s: f64,
    end_j2000_s: f64,
    step_s: f64,
}

impl PredictionSpan {
    /// The span from `start_j2000_s` through `end_j2000_s` at `step_s`.
    ///
    /// Errors with [`PredictionQualityError::InvalidInput`] for a non-finite
    /// argument, a step that is not positive, a start after the end, more than
    /// [`MAX_SPAN_EPOCHS`] epochs, or a step so short that two consecutive
    /// epochs are the same `f64`. The epochs are walked until the first that
    /// repeats, and no more than [`MAX_SPAN_EPOCHS`] of them are formed.
    pub fn new(
        start_j2000_s: f64,
        end_j2000_s: f64,
        step_s: f64,
    ) -> Result<Self, PredictionQualityError> {
        if !start_j2000_s.is_finite() {
            return Err(invalid_input("span.start_j2000_s", "not finite"));
        }
        if !end_j2000_s.is_finite() {
            return Err(invalid_input("span.end_j2000_s", "not finite"));
        }
        if !(step_s.is_finite() && step_s > 0.0) {
            return Err(invalid_input("span.step_s", "not positive and finite"));
        }
        if start_j2000_s > end_j2000_s {
            return Err(invalid_input("span.start_j2000_s", "after the end"));
        }
        let span = Self {
            start_j2000_s,
            end_j2000_s,
            step_s,
        };
        span.sample()?;
        Ok(span)
    }

    /// The epochs of the span, or why its arguments make none: the sums
    /// `start + step k` for `k = 0, 1, ...` that do not pass `end`, formed as
    /// [`crate::sample_grid::regular_times`] forms them, then `end`
    /// where the last falls short of it.
    ///
    /// The walk stops at the first sum that does not advance, so it forms at
    /// most [`MAX_SPAN_EPOCHS`] epochs whatever the step.
    fn sample(&self) -> Result<Vec<f64>, PredictionQualityError> {
        let (start, end, step) = (self.start_j2000_s, self.end_j2000_s, self.step_s);
        let too_many = invalid_input("span.step_s", "more than 1000000 epochs");
        // A span of at least `MAX_SPAN_EPOCHS` whole steps has the epochs
        // `start + step k` for `k` below `MAX_SPAN_EPOCHS` and a later one, so
        // it is refused before the walk. Below that the walk counts them, as
        // it does where `end - start` is beyond the largest `f64`: there the
        // sums can still be a few finite epochs, and the walk stops after
        // `MAX_SPAN_EPOCHS` of them whatever the step.
        let width = end - start;
        if width.is_finite() && width / step >= MAX_SPAN_EPOCHS as f64 {
            return Err(too_many);
        }
        let mut epochs: Vec<f64> = Vec::new();
        for step_index in 0_usize.. {
            let epoch = start + step * step_index as f64;
            if epoch > end {
                break;
            }
            if epochs.last().is_some_and(|&previous| epoch <= previous) {
                return Err(invalid_input(
                    "span.step_s",
                    "rounds away between two epochs",
                ));
            }
            if epochs.len() == MAX_SPAN_EPOCHS {
                return Err(too_many);
            }
            epochs.push(epoch);
            // No step fits in a span whose end is its start. A step below the
            // spacing of `f64` there would round back onto the one epoch.
            if start == end {
                break;
            }
        }
        if epochs.last().is_some_and(|&last| last < end) {
            if epochs.len() == MAX_SPAN_EPOCHS {
                return Err(too_many);
            }
            epochs.push(end);
        }
        Ok(epochs)
    }

    /// The span of the single epoch `t_j2000_s`.
    pub fn instant(t_j2000_s: f64) -> Result<Self, PredictionQualityError> {
        Self::new(t_j2000_s, t_j2000_s, 1.0)
    }

    /// The first epoch, seconds since J2000.
    pub fn start_j2000_s(&self) -> f64 {
        self.start_j2000_s
    }

    /// The last epoch, seconds since J2000.
    pub fn end_j2000_s(&self) -> f64 {
        self.end_j2000_s
    }

    /// The step between epochs, seconds.
    pub fn step_s(&self) -> f64 {
        self.step_s
    }

    /// The epochs of the span, seconds since J2000, strictly increasing.
    pub fn epochs_j2000_s(&self) -> Vec<f64> {
        self.sample()
            .expect("a span is sampled when it is constructed")
    }
}

// ---------------------------------------------------------------------------
// Receiver grid.
// ---------------------------------------------------------------------------

/// Latitude bands of the default [`ReceiverGrid`].
pub const DEFAULT_GRID_LATITUDE_BANDS: usize = 36;

/// Longitudes of each latitude band of the default [`ReceiverGrid`].
pub const DEFAULT_GRID_LONGITUDES: usize = 72;

/// Largest number of receivers a [`ReceiverGrid`] holds.
pub const MAX_GRID_RECEIVERS: usize = 1_000_000;

/// One receiver of a grid: its position and the rows of RTKLIB `xyz2enu` at
/// the RTKLIB `ecef2pos` latitude and longitude of that position.
#[derive(Debug, Clone, Copy, PartialEq)]
struct GridReceiver {
    position_ecef_m: [f64; 3],
    enu_rotation: [[f64; 3]; 3],
}

impl GridReceiver {
    fn new(position_ecef_m: [f64; 3]) -> Result<Self, PredictionQualityError> {
        if !finite3(position_ecef_m) {
            return Err(invalid_input("grid.position_ecef_m", "not finite"));
        }
        let geodetic = rtklib_ecef2pos(position_ecef_m);
        if !(rtklib_local_frame_defined(geodetic)
            && geodetic.lat_rad.is_finite()
            && geodetic.lon_rad.is_finite())
        {
            return Err(invalid_input(
                "grid.position_ecef_m",
                "no local horizon at the geocentre",
            ));
        }
        Ok(Self {
            position_ecef_m,
            enu_rotation: ecef_to_enu_rotation(geodetic.lat_rad, geodetic.lon_rad),
        })
    }
}

/// Receivers fixed to the Earth that the line-of-sight errors are taken over.
///
/// The default is [`ReceiverGrid::equal_area`] with
/// [`DEFAULT_GRID_LATITUDE_BANDS`] bands of [`DEFAULT_GRID_LONGITUDES`]
/// receivers: 2592 receivers, 5 degrees apart in longitude, of which a GPS
/// satellite sees about 985 above the horizon.
#[derive(Debug, Clone, PartialEq)]
pub struct ReceiverGrid {
    receivers: Vec<GridReceiver>,
}

impl ReceiverGrid {
    /// Receivers on the WGS 84 ellipsoid at zero height, one at the middle of
    /// each cell of `latitude_bands` bands evenly spaced in `sin(latitude)`
    /// by `longitudes` sectors evenly spaced in longitude: band `i` is at the
    /// geodetic latitude `asin((2 i + 1) / latitude_bands - 1)` and sector `j`
    /// at the longitude `((2 j + 1) / longitudes - 1) pi`. The receivers are
    /// ordered south to north and, within a band, west to east.
    ///
    /// Errors with [`PredictionQualityError::InvalidInput`] for a zero count
    /// or more than [`MAX_GRID_RECEIVERS`] receivers.
    pub fn equal_area(
        latitude_bands: usize,
        longitudes: usize,
    ) -> Result<Self, PredictionQualityError> {
        if latitude_bands == 0 {
            return Err(invalid_input("grid.latitude_bands", "zero"));
        }
        if longitudes == 0 {
            return Err(invalid_input("grid.longitudes", "zero"));
        }
        let count = latitude_bands
            .checked_mul(longitudes)
            .filter(|&count| count <= MAX_GRID_RECEIVERS)
            .ok_or_else(|| invalid_input("grid.latitude_bands", "more than 1000000 receivers"))?;
        let mut receivers = Vec::with_capacity(count);
        for band in 0..latitude_bands {
            let sin_latitude = (2 * band + 1) as f64 / latitude_bands as f64 - 1.0;
            let lat_rad = libm::asin(sin_latitude);
            for sector in 0..longitudes {
                let lon_rad =
                    ((2 * sector + 1) as f64 / longitudes as f64 - 1.0) * core::f64::consts::PI;
                let geodetic = Wgs84Geodetic::new(lat_rad, lon_rad, 0.0)
                    .map_err(|_| invalid_input("grid.latitude_bands", "not a geodetic position"))?;
                let position = geodetic_to_itrf(geodetic)
                    .map_err(|_| invalid_input("grid.latitude_bands", "not a geodetic position"))?;
                receivers.push(GridReceiver::new(position.as_array())?);
            }
        }
        Ok(Self { receivers })
    }

    /// Receivers at the given Earth-fixed positions, meters, in the order
    /// given.
    ///
    /// Errors with [`PredictionQualityError::InvalidInput`] for no position,
    /// more than [`MAX_GRID_RECEIVERS`], a non-finite position, or one at the
    /// geocentre, where RTKLIB `satazel` has no local horizon.
    pub fn from_ecef_m(
        positions_ecef_m: impl IntoIterator<Item = [f64; 3]>,
    ) -> Result<Self, PredictionQualityError> {
        let mut receivers = Vec::new();
        for position in positions_ecef_m {
            if receivers.len() == MAX_GRID_RECEIVERS {
                return Err(invalid_input(
                    "grid.positions_ecef_m",
                    "more than 1000000 receivers",
                ));
            }
            receivers.push(GridReceiver::new(position)?);
        }
        if receivers.is_empty() {
            return Err(invalid_input("grid.positions_ecef_m", "empty"));
        }
        Ok(Self { receivers })
    }

    /// The number of receivers. A grid has at least one.
    pub fn receiver_count(&self) -> usize {
        self.receivers.len()
    }

    /// The Earth-fixed positions of the receivers, meters, in grid order.
    pub fn positions_ecef_m(&self) -> impl Iterator<Item = [f64; 3]> + '_ {
        self.receivers
            .iter()
            .map(|receiver| receiver.position_ecef_m)
    }
}

impl Default for ReceiverGrid {
    fn default() -> Self {
        Self::equal_area(DEFAULT_GRID_LATITUDE_BANDS, DEFAULT_GRID_LONGITUDES)
            .expect("the default grid counts are valid")
    }
}

// ---------------------------------------------------------------------------
// Options.
// ---------------------------------------------------------------------------

/// Options of [`assess_prediction`] and [`prediction_continuity`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PredictionQualityOptions {
    /// The velocity the radial/transverse/normal frame is built from.
    /// [`TriadVelocity::Inertial`], the default, is `v + omega x r` of the
    /// truth state; [`TriadVelocity::EarthFixed`] is the frame of
    /// [`crate::broadcast_comparison`].
    pub triad: TriadVelocity,
    /// Half step of the velocity and clock-rate differences, seconds
    /// ([`DEFAULT_VELOCITY_HALF_STEP_S`] by default). At least
    /// [`crate::orbit_scoring::MIN_VELOCITY_HALF_STEP_S`], and long enough
    /// that `t - h` and `t + h` differ from `t` at every epoch.
    pub velocity_half_step_s: f64,
    /// The SISRE weights ([`SisreWeightSelection::Montenbruck2018`] by
    /// default). [`prediction_continuity`] does not read them.
    pub sisre_weights: SisreWeightSelection,
    /// The clock datum ([`ClockDatum::EpochSystemMedian`] by default).
    pub clock_datum: ClockDatum,
    /// The receivers the line-of-sight errors are taken over.
    pub grid: ReceiverGrid,
    /// Elevation at or above which a receiver sees the satellite, degrees,
    /// within `-90..=90` (0 by default, the mask the SISRE weights average
    /// over).
    pub elevation_mask_deg: f64,
    /// Chip rate the code-phase errors are stated for, chips per second
    /// ([`crate::signal::CA_CHIP_RATE_HZ`] by default).
    pub chip_rate_hz: f64,
    /// Carrier frequency the Doppler errors are stated for, hertz
    /// ([`crate::constants::F_L1_HZ`] by default).
    pub carrier_hz: f64,
}

impl Default for PredictionQualityOptions {
    fn default() -> Self {
        Self {
            triad: TriadVelocity::Inertial,
            velocity_half_step_s: DEFAULT_VELOCITY_HALF_STEP_S,
            sisre_weights: SisreWeightSelection::Montenbruck2018,
            clock_datum: ClockDatum::EpochSystemMedian,
            grid: ReceiverGrid::default(),
            elevation_mask_deg: 0.0,
            chip_rate_hz: CA_CHIP_RATE_HZ,
            carrier_hz: F_L1_HZ,
        }
    }
}

// ---------------------------------------------------------------------------
// Reports.
// ---------------------------------------------------------------------------

/// Largest magnitude and root mean square of the range and range-rate errors
/// over the receivers that see a satellite: at one epoch, or pooled over the
/// receiver and epoch pairs of a span.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LineOfSightErrorStats {
    /// Receivers that see the satellite at the epoch, or receiver and epoch
    /// pairs over the span.
    pub count: usize,
    /// Largest magnitude of the range error, meters.
    pub range_max_abs_m: f64,
    /// Root mean square of the range error, meters.
    pub range_rms_m: f64,
    /// Largest magnitude of the range-rate error, meters per second.
    pub range_rate_max_abs_m_s: f64,
    /// Root mean square of the range-rate error, meters per second.
    pub range_rate_rms_m_s: f64,
    /// [`Self::range_max_abs_m`] as code phase, chips.
    pub code_phase_max_abs_chips: f64,
    /// [`Self::range_rms_m`] as code phase, chips.
    pub code_phase_rms_chips: f64,
    /// [`Self::range_rate_max_abs_m_s`] as Doppler, hertz.
    pub doppler_max_abs_hz: f64,
    /// [`Self::range_rate_rms_m_s`] as Doppler, hertz.
    pub doppler_rms_hz: f64,
}

/// The differences of one satellite at one epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PredictionEpochQuality {
    /// Index of the epoch in [`PredictionQualityReport::epochs_j2000_s`].
    pub epoch_index: usize,
    /// The epoch, seconds since J2000.
    pub t_j2000_s: f64,
    /// Position difference `predicted - truth` on the truth orbit frame.
    pub components: RtnComponents,
    /// Length of the position difference, meters.
    pub orbit_3d_m: f64,
    /// Clock difference `c (dt_predicted - dt_truth)` under the selected
    /// [`ClockDatum`], meters; `None` where either clock or the datum is
    /// missing.
    pub clock_m: Option<f64>,
    /// Rate of the clock difference under the selected [`ClockDatum`], meters
    /// per second; `None` where either rate or the datum is missing.
    pub clock_rate_m_s: Option<f64>,
    /// Orbit-only signal-in-space range error, meters.
    pub sisre_orbit_m: f64,
    /// Signal-in-space range error with the clock, meters; `None` without
    /// [`Self::clock_m`].
    pub sisre_m: Option<f64>,
    /// Line-of-sight errors of the orbit difference alone; `None` where no
    /// receiver of the grid sees the satellite.
    pub line_of_sight_orbit: Option<LineOfSightErrorStats>,
    /// Line-of-sight errors with the clock and clock-rate differences; `None`
    /// without [`Self::clock_m`] and [`Self::clock_rate_m_s`], or where no
    /// receiver sees the satellite.
    pub line_of_sight: Option<LineOfSightErrorStats>,
}

/// What became of the epochs asked for one satellite.
///
/// `epochs` equals `scored` plus the two missing counts; an epoch both
/// sources lack is counted under `truth_missing`. A source has an epoch where
/// it has a position there, with or without a clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct PredictionCoverage {
    /// Epochs of the span.
    pub epochs: usize,
    /// Epochs with a position from both sources.
    pub scored: usize,
    /// Scored epochs that also have a clock difference.
    pub clocked: usize,
    /// Epochs the truth source has no position for, or none at either
    /// neighbour instant.
    pub truth_missing: usize,
    /// Epochs the truth source has a position for and the predicted source
    /// has none, or none at a neighbour instant the truth source has one at.
    pub predicted_missing: usize,
}

/// The assessment of one satellite over the span.
///
/// The orbit statistics are `None` when no epoch was scored and the clock
/// statistics when none has a clock difference.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SatellitePredictionQuality {
    /// The satellite.
    pub satellite: GnssSatelliteId,
    /// The orbit regime found for the satellite, where the weights were
    /// looked up by regime and an epoch was scored.
    pub orbit_regime: Option<OrbitRegime>,
    /// The SISRE weights of the satellite, where an epoch was scored.
    pub sisre_weights: Option<SisreWeights>,
    /// The scored epochs, ascending.
    pub epochs: Vec<PredictionEpochQuality>,
    /// Radial difference over the span.
    pub radial: Option<ErrorStats>,
    /// Transverse (along-track) difference over the span.
    pub transverse: Option<ErrorStats>,
    /// Normal (cross-track) difference over the span.
    pub normal: Option<ErrorStats>,
    /// Length of the position difference over the span.
    pub orbit_3d: Option<ErrorStats>,
    /// Orbit-only signal-in-space range error over the span.
    pub sisre_orbit: Option<ErrorStats>,
    /// Clock difference over the span, under the selected [`ClockDatum`].
    pub clock: Option<ErrorStats>,
    /// Signal-in-space range error with the clock over the span.
    pub sisre: Option<ErrorStats>,
    /// Line-of-sight errors of the orbit difference alone over the span.
    pub line_of_sight_orbit: Option<LineOfSightErrorStats>,
    /// Line-of-sight errors with the clock over the span.
    pub line_of_sight: Option<LineOfSightErrorStats>,
    /// What became of the satellite's epochs.
    pub coverage: PredictionCoverage,
}

/// The result of [`assess_prediction`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PredictionQualityReport {
    /// The epochs of the span, seconds since J2000.
    pub epochs_j2000_s: Vec<f64>,
    /// One assessment per satellite, in the requested order.
    pub per_satellite: Vec<SatellitePredictionQuality>,
}

/// The largest differences between two predictions of one satellite over the
/// epochs both have a state for.
///
/// Every difference is `None` when the two share no epoch, and the clock
/// differences where no shared epoch has both clocks.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PredictionContinuity {
    /// The satellite.
    pub satellite: GnssSatelliteId,
    /// Epochs of the span both predictions have a state for.
    pub overlap_epochs: usize,
    /// First such epoch, seconds since J2000.
    pub overlap_start_j2000_s: Option<f64>,
    /// Last such epoch, seconds since J2000.
    pub overlap_end_j2000_s: Option<f64>,
    /// Largest length of the position difference, meters.
    pub orbit_3d_max_m: Option<f64>,
    /// Largest magnitude of the clock difference under the selected
    /// [`ClockDatum`], meters.
    pub clock_max_abs_m: Option<f64>,
    /// Line-of-sight differences of the orbits alone over the overlap. The
    /// `max_abs` fields are the largest differences a receiver of the grid
    /// sees.
    pub line_of_sight_orbit: Option<LineOfSightErrorStats>,
    /// Line-of-sight differences with the clocks over the overlap.
    pub line_of_sight: Option<LineOfSightErrorStats>,
}

/// The result of [`prediction_continuity`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PredictionContinuityReport {
    /// The epochs of the span, seconds since J2000.
    pub epochs_j2000_s: Vec<f64>,
    /// One entry per satellite, in the requested order.
    pub per_satellite: Vec<PredictionContinuity>,
}

// ---------------------------------------------------------------------------
// Source states.
// ---------------------------------------------------------------------------

/// Position and clock of one source at one instant, the clock with the
/// relativistic term the source leaves to the user and `None` where the source
/// states no clock or that term cannot be formed.
type PositionClockReading = ([f64; 3], Option<f64>);

/// The readings of one source about one epoch: at the epoch and at the two
/// instants of [`velocity_instants`], each neighbour `None` where the source
/// has no state there.
#[derive(Debug, Clone, Copy)]
struct Readings {
    at_epoch: PositionClockReading,
    plus: Option<PositionClockReading>,
    minus: Option<PositionClockReading>,
}

/// The state of one source at one epoch as a receiver model uses it: the
/// position and the Earth-fixed velocity.
#[derive(Debug, Clone, Copy)]
struct SourceState {
    position_m: [f64; 3],
    velocity_m_s: [f64; 3],
}

/// Position and clock of `satellite` at `t_j2000_s` from the record `source`
/// selects at `selection_j2000_s`; `None` where the source has no position.
fn position_clock(
    source: &dyn EphemerisSource,
    product: ComparedSource,
    satellite: GnssSatelliteId,
    epoch_index: usize,
    t_j2000_s: f64,
    selection_j2000_s: f64,
) -> Result<Option<PositionClockReading>, PredictionQualityError> {
    let state = source
        .try_position_optional_clock_selected_at_j2000_s(satellite, t_j2000_s, selection_j2000_s)
        .map_err(|error| PredictionQualityError::SourceRefused {
            product,
            satellite,
            epoch_index,
            error,
        })?;
    let Some(state) = state else {
        return Ok(None);
    };
    let (position_m, clock_s) = state.value;
    let non_finite = PredictionQualityError::NonFiniteState {
        product,
        satellite,
        epoch_index,
    };
    if !(finite3(position_m) && clock_s.is_none_or(f64::is_finite)) {
        return Err(non_finite);
    }
    // A position stated without a clock has no relativistic term to add.
    let clock_s = clock_s.and_then(|clock_s| {
        match source.clock_relativity_for_state_s(satellite, t_j2000_s, position_m) {
            ClockRelativity::Term(term_s) => Some(clock_s + term_s),
            ClockRelativity::NotApplicable => Some(clock_s),
            ClockRelativity::Unavailable => None,
        }
    });
    if clock_s.is_some_and(|clock_s| !clock_s.is_finite()) {
        return Err(non_finite);
    }
    Ok(Some((position_m, clock_s)))
}

/// The readings of `source` about `t_j2000_s`, or `None` where it has no
/// position at the epoch itself.
fn readings(
    source: &dyn EphemerisSource,
    product: ComparedSource,
    satellite: GnssSatelliteId,
    epoch_index: usize,
    t_j2000_s: f64,
    (t_minus, t_plus): (f64, f64),
) -> Result<Option<Readings>, PredictionQualityError> {
    let read = |at: f64| position_clock(source, product, satellite, epoch_index, at, t_j2000_s);
    let Some(at_epoch) = read(t_j2000_s)? else {
        return Ok(None);
    };
    Ok(Some(Readings {
        at_epoch,
        plus: read(t_plus)?,
        minus: read(t_minus)?,
    }))
}

/// The two values a rate is differenced from and their instants, the later
/// before the earlier, as [`reference_velocity`] chooses them from the instants
/// of [`velocity_instants`]: the two neighbours where both exist, one neighbour
/// and the value at the epoch where one does.
fn difference_operands<T>(
    plus: Option<T>,
    minus: Option<T>,
    at_epoch: T,
    t_j2000_s: f64,
    (t_minus, t_plus): (f64, f64),
) -> Option<(T, T, (f64, f64))> {
    match (plus, minus) {
        (Some(plus), Some(minus)) => Some((plus, minus, (t_plus, t_minus))),
        (Some(plus), None) => Some((plus, at_epoch, (t_plus, t_j2000_s))),
        (None, Some(minus)) => Some((at_epoch, minus, (t_j2000_s, t_minus))),
        (None, None) => None,
    }
}

/// `(later - earlier) / (t_later - t_earlier)` in scaled arithmetic: the rate
/// where a difference alone is beyond the largest `f64` and the quotient is
/// not.
fn scaled_quotient(later: f64, earlier: f64, (t_later, t_earlier): (f64, f64)) -> f64 {
    let difference = |a: f64, b: f64| ScaledF64::from_f64(a).sub(ScaledF64::from_f64(b));
    difference(later, earlier)
        .div(difference(t_later, t_earlier))
        .to_f64()
}

/// The rate of a scalar from its values at the instants of
/// [`velocity_instants`], as [`reference_velocity`] forms a velocity: centered
/// where both neighbours exist, one-sided from the value at the epoch where
/// one does. Where the difference of the two values, or of their instants, is
/// beyond the largest `f64` the rate is [`scaled_quotient`].
fn scalar_rate(
    plus: Option<f64>,
    minus: Option<f64>,
    at_epoch: f64,
    t_j2000_s: f64,
    instants: (f64, f64),
) -> Option<f64> {
    let (later, earlier, at) = difference_operands(plus, minus, at_epoch, t_j2000_s, instants)?;
    let step_s = at.0 - at.1;
    let rate = (later - earlier) * (1.0 / step_s);
    // An infinite step leaves a finite difference a rate of zero.
    Some(if step_s.is_finite() && rate.is_finite() {
        rate
    } else {
        scaled_quotient(later, earlier, at)
    })
}

/// [`reference_velocity`], with [`scaled_quotient`] for a component whose
/// difference of two positions is beyond the largest `f64`, and for every
/// component where the difference of the instants is.
fn difference_velocity(
    plus: Option<[f64; 3]>,
    minus: Option<[f64; 3]>,
    at_epoch: [f64; 3],
    t_j2000_s: f64,
    instants: (f64, f64),
) -> Option<[f64; 3]> {
    let velocity = reference_velocity(plus, minus, at_epoch, t_j2000_s, instants)?;
    let (later, earlier, at) = difference_operands(plus, minus, at_epoch, t_j2000_s, instants)?;
    let step_is_finite = (at.0 - at.1).is_finite();
    Some(core::array::from_fn(|axis| {
        if step_is_finite && velocity[axis].is_finite() {
            velocity[axis]
        } else {
            scaled_quotient(later[axis], earlier[axis], at)
        }
    }))
}

/// The inertial velocity `v + omega x r` the default frame is built from. The
/// frame takes its direction alone, so where a component of it is beyond the
/// largest `f64` this is half of it, formed from half the state.
fn frame_velocity(position_m: [f64; 3], velocity_m_s: [f64; 3]) -> [f64; 3] {
    let inertial = add_earth_rotation(position_m, velocity_m_s);
    if finite3(inertial) {
        inertial
    } else {
        add_earth_rotation(position_m.map(|c| 0.5 * c), velocity_m_s.map(|c| 0.5 * c))
    }
}

// ---------------------------------------------------------------------------
// Line of sight.
// ---------------------------------------------------------------------------

/// The range rate `e . v + omega_e (v_x u_y - v_y u_x) / c` of a satellite
/// state seen along `los` from a receiver fixed to the Earth.
///
/// It is the sum of [`dot3`] and [`sagnac_range_rate_first_order`]. Where a
/// product or a partial sum of those is beyond the largest `f64` the same
/// expression is formed in scaled arithmetic, so the rate is finite wherever
/// it is no larger than the largest `f64`.
fn range_rate(los: [f64; 3], state: &SourceState, receiver_ecef_m: [f64; 3]) -> f64 {
    let rate = dot3(los, state.velocity_m_s)
        + sagnac_range_rate_first_order(
            state.position_m,
            state.velocity_m_s,
            receiver_ecef_m,
            [0.0; 3],
            OMEGA_E_DOT_RAD_S,
            C_M_S,
        );
    if rate.is_finite() {
        return rate;
    }
    let scaled = |vector: [f64; 3]| vector.map(ScaledF64::from_f64);
    let (los, velocity, receiver) = (
        scaled(los),
        scaled(state.velocity_m_s),
        scaled(receiver_ecef_m),
    );
    let along = (0..3).fold(ScaledF64::ZERO, |sum, axis| {
        sum.add(los[axis].mul(velocity[axis]))
    });
    let rotation = ScaledF64::lincomb2(velocity[0], receiver[1], velocity[1].negate(), receiver[0])
        .mul(ScaledF64::from_f64(OMEGA_E_DOT_RAD_S))
        .div(ScaledF64::from_f64(C_M_S));
    along.add(rotation).to_f64()
}

/// The orbit-only range and range-rate errors `predicted - truth` of every
/// receiver of `grid` that sees the truth position at or above `mask_rad`, in
/// grid order.
fn line_of_sight_errors(
    grid: &ReceiverGrid,
    mask_rad: f64,
    truth: &SourceState,
    predicted: &SourceState,
) -> (Vec<f64>, Vec<f64>) {
    let mut range_errors = Vec::new();
    let mut rate_errors = Vec::new();
    for receiver in &grid.receivers {
        let (truth_range, truth_los) =
            rtklib_range_and_los(receiver.position_ecef_m, truth.position_m);
        let [_, elevation_rad] = rtklib_satazel_in_frame(receiver.enu_rotation, truth_los);
        if !visible_at_elevation_mask_rad(elevation_rad, mask_rad) {
            continue;
        }
        let (predicted_range, predicted_los) =
            rtklib_range_and_los(receiver.position_ecef_m, predicted.position_m);
        range_errors.push(predicted_range - truth_range);
        rate_errors.push(
            range_rate(predicted_los, predicted, receiver.position_ecef_m)
                - range_rate(truth_los, truth, receiver.position_ecef_m),
        );
    }
    (range_errors, rate_errors)
}

/// The chip rate and carrier frequency the errors are also stated for.
#[derive(Debug, Clone, Copy)]
struct Signal {
    chip_rate_hz: f64,
    carrier_hz: f64,
}

/// `value` times `frequency_hz / c`: a range as code phase for a chip rate, a
/// range rate as Doppler for a carrier frequency. It is the magnitude
/// [`crate::velocity::range_rate_to_doppler`] returns, from the same
/// arithmetic: the product first, then the quotient, and both in scaled
/// arithmetic where the product is beyond the largest `f64`.
fn per_light_second(value: f64, frequency_hz: f64) -> f64 {
    signed_velocity_ratio(-value, frequency_hz, C_M_S)
}

fn stats_from(
    count: usize,
    (range_max_abs_m, range_rms_m): (f64, f64),
    (range_rate_max_abs_m_s, range_rate_rms_m_s): (f64, f64),
    signal: Signal,
) -> LineOfSightErrorStats {
    LineOfSightErrorStats {
        count,
        range_max_abs_m,
        range_rms_m,
        range_rate_max_abs_m_s,
        range_rate_rms_m_s,
        code_phase_max_abs_chips: per_light_second(range_max_abs_m, signal.chip_rate_hz),
        code_phase_rms_chips: per_light_second(range_rms_m, signal.chip_rate_hz),
        doppler_max_abs_hz: per_light_second(range_rate_max_abs_m_s, signal.carrier_hz),
        doppler_rms_hz: per_light_second(range_rate_rms_m_s, signal.carrier_hz),
    }
}

/// The statistics of the errors of one epoch; `None` for no receiver.
fn epoch_stats(
    range_errors: &[f64],
    rate_errors: &[f64],
    signal: Signal,
) -> Option<LineOfSightErrorStats> {
    if range_errors.is_empty() {
        return None;
    }
    Some(stats_from(
        range_errors.len(),
        (max_abs(range_errors), rms(range_errors)),
        (max_abs(rate_errors), rms(rate_errors)),
        signal,
    ))
}

/// `sqrt(sum n rms^2 / sum n)` over `(n, rms)` parts with at least one
/// receiver between them, the values scaled by the power of two of the
/// largest before they are squared, as [`rms`] scales a series.
fn pooled_rms(parts: impl Iterator<Item = (usize, f64)> + Clone) -> f64 {
    let largest = largest_magnitude(&parts.clone().map(|(_, value)| value).collect::<Vec<_>>());
    let exponent = binary_exponent(largest).unwrap_or(0);
    let (sum_sq, count) = parts.fold((0.0, 0usize), |(sum_sq, count), (n, value)| {
        let scaled = libm::scalbn(value, -exponent);
        (sum_sq + n as f64 * (scaled * scaled), count + n)
    });
    libm::scalbn((sum_sq / count as f64).sqrt(), exponent)
}

/// The statistics of a span from those of its epochs: the largest of the
/// largest magnitudes and the pooled root mean squares; `None` for no epoch.
fn span_stats(epochs: &[LineOfSightErrorStats], signal: Signal) -> Option<LineOfSightErrorStats> {
    if epochs.is_empty() {
        return None;
    }
    let largest =
        |value: fn(&LineOfSightErrorStats) -> f64| epochs.iter().map(value).fold(0.0_f64, f64::max);
    let pooled = |value: fn(&LineOfSightErrorStats) -> f64| {
        pooled_rms(epochs.iter().map(move |stats| (stats.count, value(stats))))
    };
    Some(stats_from(
        epochs.iter().map(|stats| stats.count).sum(),
        (
            largest(|stats| stats.range_max_abs_m),
            pooled(|stats| stats.range_rms_m),
        ),
        (
            largest(|stats| stats.range_rate_max_abs_m_s),
            pooled(|stats| stats.range_rate_rms_m_s),
        ),
        signal,
    ))
}

fn stats_are_finite(stats: &LineOfSightErrorStats) -> bool {
    [
        stats.range_max_abs_m,
        stats.range_rms_m,
        stats.range_rate_max_abs_m_s,
        stats.range_rate_rms_m_s,
        stats.code_phase_max_abs_chips,
        stats.code_phase_rms_chips,
        stats.doppler_max_abs_hz,
        stats.doppler_rms_hz,
    ]
    .iter()
    .all(|value| value.is_finite())
}

// ---------------------------------------------------------------------------
// Comparison.
// ---------------------------------------------------------------------------

/// One satellite and epoch with a state from both sources, before the clock
/// datum is applied. The velocities of `truth` and `predicted` are differences
/// over the same instants; `triad_velocity_m_s` is the difference of the truth
/// positions alone.
#[derive(Debug, Clone, Copy)]
struct Sample {
    epoch_index: usize,
    truth: SourceState,
    predicted: SourceState,
    triad_velocity_m_s: [f64; 3],
    components: RtnComponents,
    orbit_3d_m: f64,
    clock_m: Option<f64>,
    clock_rate_m_s: Option<f64>,
}

/// One satellite and epoch with the clock datum applied and the line-of-sight
/// statistics formed.
#[derive(Debug, Clone, Copy)]
struct ComparedEpoch {
    epoch_index: usize,
    t_j2000_s: f64,
    truth_position_m: [f64; 3],
    triad_velocity_m_s: [f64; 3],
    components: RtnComponents,
    orbit_3d_m: f64,
    clock_m: Option<f64>,
    clock_rate_m_s: Option<f64>,
    line_of_sight_orbit: Option<LineOfSightErrorStats>,
    line_of_sight: Option<LineOfSightErrorStats>,
}

/// The compared epochs of one satellite.
struct ComparedSatellite {
    satellite: GnssSatelliteId,
    epochs: Vec<ComparedEpoch>,
    line_of_sight_orbit: Option<LineOfSightErrorStats>,
    line_of_sight: Option<LineOfSightErrorStats>,
    coverage: PredictionCoverage,
}

fn validate(
    predicted: &dyn EphemerisSource,
    truth: &dyn EphemerisSource,
    satellites: &[GnssSatelliteId],
    epochs_j2000_s: &[f64],
    options: &PredictionQualityOptions,
) -> Result<(), PredictionQualityError> {
    validate_velocity_half_step(options.velocity_half_step_s).map_err(|error| match error {
        OrbitScoreError::InvalidInput { field, reason } => invalid_input(field, reason),
        _ => invalid_input("velocity_half_step_s", "not a valid half step"),
    })?;
    if !(options.elevation_mask_deg.is_finite()
        && (-90.0..=90.0).contains(&options.elevation_mask_deg))
    {
        return Err(invalid_input("elevation_mask_deg", "not within -90..=90"));
    }
    if !(options.chip_rate_hz.is_finite() && options.chip_rate_hz > 0.0) {
        return Err(invalid_input("chip_rate_hz", "not positive and finite"));
    }
    if !(options.carrier_hz.is_finite() && options.carrier_hz > 0.0) {
        return Err(invalid_input("carrier_hz", "not positive and finite"));
    }
    for (index, satellite) in satellites.iter().enumerate() {
        if satellites[..index].contains(satellite) {
            return Err(invalid_input("satellites", "a satellite is listed twice"));
        }
    }
    if let (Some(predicted), Some(truth)) = (predicted.query_time_scale(), truth.query_time_scale())
    {
        if predicted != truth {
            return Err(PredictionQualityError::TimeScaleMismatch { predicted, truth });
        }
    }
    for &t_j2000_s in epochs_j2000_s {
        let instants = velocity_instants(t_j2000_s, options.velocity_half_step_s);
        if !velocity_instants_are_valid(t_j2000_s, instants) {
            return Err(invalid_input(
                "velocity_half_step_s",
                "rounds away at an epoch of the span",
            ));
        }
    }
    Ok(())
}

/// The samples of one satellite: every epoch of the span both sources have a
/// state for, differenced on the truth orbit frame.
fn sample_satellite(
    predicted: &dyn EphemerisSource,
    truth: &dyn EphemerisSource,
    satellite: GnssSatelliteId,
    epochs_j2000_s: &[f64],
    options: &PredictionQualityOptions,
) -> Result<(Vec<Sample>, PredictionCoverage), PredictionQualityError> {
    let mut samples = Vec::new();
    let mut coverage = PredictionCoverage {
        epochs: epochs_j2000_s.len(),
        ..PredictionCoverage::default()
    };
    let (Some(&span_start), Some(&span_end)) = (epochs_j2000_s.first(), epochs_j2000_s.last())
    else {
        return Ok((samples, coverage));
    };
    let span = (span_start, span_end);
    for (epoch_index, &t_j2000_s) in epochs_j2000_s.iter().enumerate() {
        let instants = velocity_instants(t_j2000_s, options.velocity_half_step_s);
        let truth_readings = readings(
            truth,
            ComparedSource::Truth,
            satellite,
            epoch_index,
            t_j2000_s,
            instants,
        )?;
        // The frame velocity is the truth's own: centered where it has both
        // neighbours, whatever the predicted source has.
        let Some((truth_readings, triad_velocity_m_s)) = truth_readings.and_then(|readings| {
            difference_velocity(
                readings.plus.map(|reading| reading.0),
                readings.minus.map(|reading| reading.0),
                readings.at_epoch.0,
                t_j2000_s,
                instants,
            )
            .map(|velocity| (readings, velocity))
        }) else {
            coverage.truth_missing += 1;
            continue;
        };
        let predicted_readings = readings(
            predicted,
            ComparedSource::Predicted,
            satellite,
            epoch_index,
            t_j2000_s,
            instants,
        )?;
        // The rates of the two sources are differences over the same
        // instants: the neighbours both have (`shared`), and of those the
        // ones inside the span wherever there is one.
        let stencil = |shared: (bool, bool)| {
            let inside = (
                shared.0 && span.0 <= instants.0,
                shared.1 && instants.1 <= span.1,
            );
            if inside.0 || inside.1 {
                inside
            } else {
                shared
            }
        };
        let velocity = |readings: &Readings, (use_minus, use_plus): (bool, bool)| {
            difference_velocity(
                readings.plus.filter(|_| use_plus).map(|reading| reading.0),
                readings
                    .minus
                    .filter(|_| use_minus)
                    .map(|reading| reading.0),
                readings.at_epoch.0,
                t_j2000_s,
                instants,
            )
        };
        let Some((predicted_readings, truth_velocity_m_s, predicted_velocity_m_s)) =
            predicted_readings.and_then(|predicted_readings| {
                let used = stencil((
                    truth_readings.minus.is_some() && predicted_readings.minus.is_some(),
                    truth_readings.plus.is_some() && predicted_readings.plus.is_some(),
                ));
                let truth_velocity = velocity(&truth_readings, used)?;
                let predicted_velocity = velocity(&predicted_readings, used)?;
                Some((predicted_readings, truth_velocity, predicted_velocity))
            })
        else {
            coverage.predicted_missing += 1;
            continue;
        };
        let truth_state = SourceState {
            position_m: truth_readings.at_epoch.0,
            velocity_m_s: truth_velocity_m_s,
        };
        let predicted_state = SourceState {
            position_m: predicted_readings.at_epoch.0,
            velocity_m_s: predicted_velocity_m_s,
        };
        let (truth_clock_s, predicted_clock_s) =
            (truth_readings.at_epoch.1, predicted_readings.at_epoch.1);

        let degenerate = PredictionQualityError::DegenerateTruthState {
            satellite,
            epoch_index,
        };
        let non_finite = PredictionQualityError::NonFiniteResult { satellite };
        if !(finite3(triad_velocity_m_s)
            && finite3(truth_velocity_m_s)
            && finite3(predicted_velocity_m_s))
        {
            return Err(non_finite);
        }
        let (components, orbit_3d_m, clock_m) = match options.triad {
            TriadVelocity::EarthFixed => {
                if !triad_is_defined(truth_state.position_m, triad_velocity_m_s) {
                    return Err(degenerate);
                }
                let difference = orbit_difference(
                    predicted_state.position_m,
                    predicted_clock_s,
                    truth_state.position_m,
                    truth_clock_s,
                    triad_velocity_m_s,
                );
                (
                    RtnComponents {
                        radial_m: difference.radial,
                        transverse_m: difference.along,
                        normal_m: difference.cross,
                    },
                    difference.orbit_3d,
                    difference.clock_m,
                )
            }
            TriadVelocity::Inertial => {
                let inertial_velocity_m_s =
                    frame_velocity(truth_state.position_m, triad_velocity_m_s);
                if !triad_is_defined(truth_state.position_m, inertial_velocity_m_s) {
                    return Err(degenerate);
                }
                let difference_m = sub3(predicted_state.position_m, truth_state.position_m);
                if !finite3(difference_m) {
                    return Err(non_finite);
                }
                let components =
                    rtn_components(difference_m, truth_state.position_m, inertial_velocity_m_s)
                        .map_err(|_| non_finite.clone())?;
                (
                    components,
                    scaled_norm3(difference_m),
                    predicted_clock_s
                        .zip(truth_clock_s)
                        .map(|(predicted, truth)| (predicted - truth) * C_M_S),
                )
            }
        };
        // The clock rates are differences over the instants both sources have
        // a clock at, by the same rule.
        let clock_of =
            |reading: Option<PositionClockReading>| reading.and_then(|reading| reading.1);
        let (use_minus, use_plus) = stencil((
            clock_of(truth_readings.minus).is_some()
                && clock_of(predicted_readings.minus).is_some(),
            clock_of(truth_readings.plus).is_some() && clock_of(predicted_readings.plus).is_some(),
        ));
        let clock_rate = |readings: &Readings| {
            scalar_rate(
                clock_of(readings.plus).filter(|_| use_plus),
                clock_of(readings.minus).filter(|_| use_minus),
                readings.at_epoch.1?,
                t_j2000_s,
                instants,
            )
        };
        let clock_rate_m_s = clock_rate(&predicted_readings)
            .zip(clock_rate(&truth_readings))
            .map(|(predicted, truth)| (predicted - truth) * C_M_S);
        let finite = finite3([
            components.radial_m,
            components.transverse_m,
            components.normal_m,
        ]) && orbit_3d_m.is_finite()
            && clock_m.is_none_or(f64::is_finite)
            && clock_rate_m_s.is_none_or(f64::is_finite);
        if !finite {
            return Err(non_finite);
        }
        coverage.scored += 1;
        samples.push(Sample {
            epoch_index,
            truth: truth_state,
            predicted: predicted_state,
            triad_velocity_m_s,
            components,
            orbit_3d_m,
            clock_m,
            clock_rate_m_s,
        });
    }
    Ok((samples, coverage))
}

/// Per constellation, the median over its satellites at each epoch of the
/// values `value` picks, for an epoch with at least two of them.
fn datum_by_system(
    sampled: &[(GnssSatelliteId, Vec<Sample>, PredictionCoverage)],
    epoch_count: usize,
    value: fn(&Sample) -> Option<f64>,
) -> BTreeMap<GnssSystem, Vec<Option<f64>>> {
    let mut datum = BTreeMap::new();
    for (satellite, _, _) in sampled {
        let system = satellite.system;
        if datum.contains_key(&system) {
            continue;
        }
        let entries = sampled
            .iter()
            .filter(|(satellite, _, _)| satellite.system == system)
            .flat_map(|(_, samples, _)| samples.iter())
            .filter_map(|sample| value(sample).map(|value| (sample.epoch_index, value)));
        datum.insert(system, median_by_epoch(entries, epoch_count, 2));
    }
    datum
}

/// Difference `predicted` against `truth` for every satellite over the span.
fn compare_sources(
    predicted: &dyn EphemerisSource,
    truth: &dyn EphemerisSource,
    satellites: &[GnssSatelliteId],
    epochs_j2000_s: &[f64],
    options: &PredictionQualityOptions,
) -> Result<Vec<ComparedSatellite>, PredictionQualityError> {
    validate(predicted, truth, satellites, epochs_j2000_s, options)?;
    let signal = Signal {
        chip_rate_hz: options.chip_rate_hz,
        carrier_hz: options.carrier_hz,
    };
    let mask_rad = options.elevation_mask_deg * (core::f64::consts::PI / 180.0);

    let mut sampled = Vec::with_capacity(satellites.len());
    for &satellite in satellites {
        let (samples, coverage) =
            sample_satellite(predicted, truth, satellite, epochs_j2000_s, options)?;
        sampled.push((satellite, samples, coverage));
    }

    // Clock datum: per constellation, the median over its satellites at each
    // epoch of the clock differences, and of their rates.
    let (clock_datum, rate_datum) = match options.clock_datum {
        ClockDatum::EpochSystemMedian => (
            datum_by_system(&sampled, epochs_j2000_s.len(), |sample| sample.clock_m),
            datum_by_system(&sampled, epochs_j2000_s.len(), |sample| {
                sample.clock_rate_m_s
            }),
        ),
        ClockDatum::Unadjusted => (BTreeMap::new(), BTreeMap::new()),
    };
    let adjusted = |value: Option<f64>,
                    datum: &BTreeMap<GnssSystem, Vec<Option<f64>>>,
                    system: GnssSystem,
                    epoch_index: usize| match options.clock_datum {
        ClockDatum::Unadjusted => value,
        ClockDatum::EpochSystemMedian => value.and_then(|value| {
            datum
                .get(&system)
                .and_then(|datum| datum[epoch_index])
                .map(|datum| value - datum)
        }),
    };

    let mut compared = Vec::with_capacity(sampled.len());
    for (satellite, samples, mut coverage) in sampled {
        let non_finite = PredictionQualityError::NonFiniteResult { satellite };
        let mut epochs = Vec::with_capacity(samples.len());
        for sample in &samples {
            let clock_m = adjusted(
                sample.clock_m,
                &clock_datum,
                satellite.system,
                sample.epoch_index,
            );
            let clock_rate_m_s = adjusted(
                sample.clock_rate_m_s,
                &rate_datum,
                satellite.system,
                sample.epoch_index,
            );
            let (range_errors, rate_errors) =
                line_of_sight_errors(&options.grid, mask_rad, &sample.truth, &sample.predicted);
            let line_of_sight_orbit = epoch_stats(&range_errors, &rate_errors, signal);
            let line_of_sight = clock_m.zip(clock_rate_m_s).and_then(|(clock, rate)| {
                let with_clock = |errors: &[f64], offset: f64| -> Vec<f64> {
                    errors.iter().map(|error| error - offset).collect()
                };
                epoch_stats(
                    &with_clock(&range_errors, clock),
                    &with_clock(&rate_errors, rate),
                    signal,
                )
            });
            let finite = clock_m.is_none_or(f64::is_finite)
                && clock_rate_m_s.is_none_or(f64::is_finite)
                && line_of_sight_orbit.as_ref().is_none_or(stats_are_finite)
                && line_of_sight.as_ref().is_none_or(stats_are_finite);
            if !finite {
                return Err(non_finite);
            }
            if clock_m.is_some() {
                coverage.clocked += 1;
            }
            epochs.push(ComparedEpoch {
                epoch_index: sample.epoch_index,
                t_j2000_s: epochs_j2000_s[sample.epoch_index],
                truth_position_m: sample.truth.position_m,
                triad_velocity_m_s: sample.triad_velocity_m_s,
                components: sample.components,
                orbit_3d_m: sample.orbit_3d_m,
                clock_m,
                clock_rate_m_s,
                line_of_sight_orbit,
                line_of_sight,
            });
        }
        let over_span = |value: fn(&ComparedEpoch) -> Option<LineOfSightErrorStats>| {
            let stats = span_stats(&epochs.iter().filter_map(value).collect::<Vec<_>>(), signal);
            if stats.as_ref().is_none_or(stats_are_finite) {
                Ok(stats)
            } else {
                Err(non_finite.clone())
            }
        };
        compared.push(ComparedSatellite {
            satellite,
            line_of_sight_orbit: over_span(|epoch| epoch.line_of_sight_orbit)?,
            line_of_sight: over_span(|epoch| epoch.line_of_sight)?,
            epochs,
            coverage,
        });
    }
    Ok(compared)
}

/// Assess a predicted ephemeris against a truth ephemeris for `satellites`
/// over `span`.
///
/// At each epoch both sources have a state for, the position difference
/// `predicted - truth` is resolved on the truth orbit frame, the clock
/// difference is referred to the selected datum, the signal-in-space range
/// error is formed with the selected weights, and the range and range-rate
/// errors are taken over the receivers of the grid that see the satellite.
/// See the [module documentation](self) for each quantity.
///
/// With the default [`ClockDatum::EpochSystemMedian`] an epoch has a clock
/// error for a constellation only where two or more of its requested
/// satellites have one; assess a single satellite with
/// [`ClockDatum::Unadjusted`] to keep its clock terms.
///
/// # Example
///
/// ```
/// use sidereon_core::ephemeris::EphemerisSource;
/// use sidereon_core::orbit_scoring::ClockDatum;
/// use sidereon_core::prediction_quality::{
///     assess_prediction, PredictionQualityOptions, PredictionSpan,
/// };
/// use sidereon_core::{GnssSatelliteId, GnssSystem};
///
/// /// A satellite on a circle of the Earth-fixed frame, `radial_m` above the
/// /// GPS orbit radius, with a clock `clock_s` fast.
/// struct Circular {
///     radial_m: f64,
///     clock_s: f64,
/// }
///
/// impl EphemerisSource for Circular {
///     fn position_clock_at_j2000_s(
///         &self,
///         _sat: GnssSatelliteId,
///         t_j2000_s: f64,
///     ) -> Option<([f64; 3], f64)> {
///         let radius = 26_560_000.0 + self.radial_m;
///         let (sin, cos) = (7.29e-5 * t_j2000_s).sin_cos();
///         Some(([radius * cos, radius * sin, 0.0], self.clock_s))
///     }
/// }
///
/// let truth = Circular { radial_m: 0.0, clock_s: 0.0 };
/// let predicted = Circular { radial_m: 1.0, clock_s: 1.0e-9 };
/// let satellite = GnssSatelliteId::new(GnssSystem::Gps, 5)?;
/// let span = PredictionSpan::new(0.0, 3_600.0, 900.0)?;
/// let mut options = PredictionQualityOptions::default();
/// options.clock_datum = ClockDatum::Unadjusted;
///
/// let report = assess_prediction(&predicted, &truth, &[satellite], &span, &options)?;
/// let score = &report.per_satellite[0];
/// assert_eq!(score.epochs.len(), 5);
/// // One meter of radial error is seen within 14 degrees of the line of
/// // sight, less the 0.30 m of a clock 1 ns fast.
/// let stats = score.line_of_sight.expect("receivers see the satellite");
/// assert!((0.66..0.71).contains(&stats.range_max_abs_m));
/// assert!((0.0022..0.0025).contains(&stats.code_phase_max_abs_chips));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// - [`PredictionQualityError::InvalidInput`]: a velocity half step that is
///   not finite, is below [`crate::orbit_scoring::MIN_VELOCITY_HALF_STEP_S`]
///   or rounds away at an epoch; an elevation mask outside `-90..=90`
///   degrees; a chip rate or carrier frequency that is not positive and
///   finite; a satellite listed twice.
/// - [`PredictionQualityError::TimeScaleMismatch`]: the sources declare
///   different query time scales.
/// - [`PredictionQualityError::SourceRefused`]: a source refused a state under
///   its own policy.
/// - [`PredictionQualityError::NonFiniteState`],
///   [`PredictionQualityError::DegenerateTruthState`]: a state that cannot be
///   differenced.
/// - [`PredictionQualityError::NonFiniteResult`]: a rate, a difference or a
///   statistic larger than the largest `f64`.
/// - [`PredictionQualityError::NoSisreWeights`],
///   [`PredictionQualityError::UndeterminedOrbitRegime`]: no SISRE weights for
///   a scored satellite.
pub fn assess_prediction(
    predicted: &dyn EphemerisSource,
    truth: &dyn EphemerisSource,
    satellites: &[GnssSatelliteId],
    span: &PredictionSpan,
    options: &PredictionQualityOptions,
) -> Result<PredictionQualityReport, PredictionQualityError> {
    let epochs_j2000_s = span.epochs_j2000_s();
    let compared = compare_sources(predicted, truth, satellites, &epochs_j2000_s, options)?;

    let mut per_satellite = Vec::with_capacity(compared.len());
    for satellite in compared {
        let sat = satellite.satellite;
        let non_finite = PredictionQualityError::NonFiniteResult { satellite: sat };
        // The weights are resolved at the satellite's first scored epoch.
        let weights = satellite
            .epochs
            .first()
            .map(|epoch| {
                resolve_weights(
                    sat,
                    options.sisre_weights,
                    epoch.truth_position_m,
                    add_earth_rotation(epoch.truth_position_m, epoch.triad_velocity_m_s),
                )
                .map_err(|error| match error {
                    OrbitScoreError::NoSisreWeights { satellite, regime } => {
                        PredictionQualityError::NoSisreWeights { satellite, regime }
                    }
                    _ => PredictionQualityError::UndeterminedOrbitRegime { satellite: sat },
                })
            })
            .transpose()?;

        let mut epochs = Vec::with_capacity(satellite.epochs.len());
        if let Some((_, weights)) = weights {
            for epoch in &satellite.epochs {
                let sisre_orbit_m = weights
                    .orbit_only_m(epoch.components)
                    .map_err(|_| non_finite.clone())?;
                let sisre_m = epoch
                    .clock_m
                    .map(|clock_m| weights.with_clock_m(epoch.components, clock_m))
                    .transpose()
                    .map_err(|_| non_finite.clone())?;
                epochs.push(PredictionEpochQuality {
                    epoch_index: epoch.epoch_index,
                    t_j2000_s: epoch.t_j2000_s,
                    components: epoch.components,
                    orbit_3d_m: epoch.orbit_3d_m,
                    clock_m: epoch.clock_m,
                    clock_rate_m_s: epoch.clock_rate_m_s,
                    sisre_orbit_m,
                    sisre_m,
                    line_of_sight_orbit: epoch.line_of_sight_orbit,
                    line_of_sight: epoch.line_of_sight,
                });
            }
        }

        let series = |value: fn(&PredictionEpochQuality) -> Option<f64>| {
            let stats = error_stats(&epochs.iter().filter_map(value).collect::<Vec<_>>());
            let finite = stats.is_none_or(|stats| {
                stats.rms_m.is_finite() && stats.mean_m.is_finite() && stats.max_abs_m.is_finite()
            });
            if finite {
                Ok(stats)
            } else {
                Err(non_finite.clone())
            }
        };
        per_satellite.push(SatellitePredictionQuality {
            satellite: sat,
            orbit_regime: weights.and_then(|(regime, _)| regime),
            sisre_weights: weights.map(|(_, weights)| weights),
            radial: series(|epoch| Some(epoch.components.radial_m))?,
            transverse: series(|epoch| Some(epoch.components.transverse_m))?,
            normal: series(|epoch| Some(epoch.components.normal_m))?,
            orbit_3d: series(|epoch| Some(epoch.orbit_3d_m))?,
            sisre_orbit: series(|epoch| Some(epoch.sisre_orbit_m))?,
            clock: series(|epoch| epoch.clock_m)?,
            sisre: series(|epoch| epoch.sisre_m)?,
            line_of_sight_orbit: satellite.line_of_sight_orbit,
            line_of_sight: satellite.line_of_sight,
            epochs,
            coverage: satellite.coverage,
        });
    }
    Ok(PredictionQualityReport {
        epochs_j2000_s,
        per_satellite,
    })
}

/// The largest differences between two predictions over the epochs of `span`
/// both have a state for.
///
/// `later` is differenced against `earlier` as [`assess_prediction`]
/// differences a prediction against truth, with the same options: the
/// receivers that see a satellite are those that see its `earlier` position,
/// and the clock differences are referred to the selected [`ClockDatum`]. The
/// position and clock measures are the same whichever prediction is named
/// first. Under [`ClockDatum::Unadjusted`], a receiver of the grid that sees
/// the satellite and changes from one prediction to the other at an epoch of
/// the overlap sees a step in its predicted range, range rate, code phase and
/// Doppler no larger than the `max_abs` fields of
/// [`PredictionContinuity::line_of_sight`]. Under
/// [`ClockDatum::EpochSystemMedian`] those fields have the median clock and
/// clock-rate differences of the constellation removed, and the step can
/// exceed them by those medians.
///
/// The report has no SISRE, so [`PredictionQualityOptions::sisre_weights`] other
/// than the default is refused with [`PredictionQualityError::InvalidInput`].
///
/// # Errors
///
/// As [`assess_prediction`], without the errors of a missing SISRE weight; a finding about
/// `later` names [`ComparedSource::Predicted`] and one about `earlier`
/// [`ComparedSource::Truth`].
pub fn prediction_continuity(
    earlier: &dyn EphemerisSource,
    later: &dyn EphemerisSource,
    satellites: &[GnssSatelliteId],
    span: &PredictionSpan,
    options: &PredictionQualityOptions,
) -> Result<PredictionContinuityReport, PredictionQualityError> {
    if options.sisre_weights != PredictionQualityOptions::default().sisre_weights {
        return Err(PredictionQualityError::InvalidInput {
            field: "sisre_weights",
            reason: "not read for the continuity of two predictions",
        });
    }
    let epochs_j2000_s = span.epochs_j2000_s();
    let compared = compare_sources(later, earlier, satellites, &epochs_j2000_s, options)?;
    let per_satellite = compared
        .into_iter()
        .map(|satellite| {
            let largest = |value: fn(&ComparedEpoch) -> Option<f64>| {
                satellite
                    .epochs
                    .iter()
                    .filter_map(value)
                    .map(f64::abs)
                    .reduce(f64::max)
            };
            PredictionContinuity {
                satellite: satellite.satellite,
                overlap_epochs: satellite.epochs.len(),
                overlap_start_j2000_s: satellite.epochs.first().map(|epoch| epoch.t_j2000_s),
                overlap_end_j2000_s: satellite.epochs.last().map(|epoch| epoch.t_j2000_s),
                orbit_3d_max_m: largest(|epoch| Some(epoch.orbit_3d_m)),
                clock_max_abs_m: largest(|epoch| epoch.clock_m),
                line_of_sight_orbit: satellite.line_of_sight_orbit,
                line_of_sight: satellite.line_of_sight,
            }
        })
        .collect();
    Ok(PredictionContinuityReport {
        epochs_j2000_s,
        per_satellite,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::math::vec3::norm3;
    use crate::astro::time::Validated;
    use crate::broadcast_comparison::sample_times;
    use crate::geometry::azimuth_elevation_rtklib;
    use crate::orbit_scoring::inertial_velocity_from_earth_fixed;
    use crate::spp::{PositionClockGroupDelay, PositionOptionalClock};
    use crate::velocity::range_rate_to_doppler;
    use num_rational::BigRational;
    use num_traits::ToPrimitive;

    /// 2026-05-13 00:00 GPST, seconds since J2000.
    const T0: f64 = 831_902_400.0;
    /// Orbit radius of a GPS satellite, meters.
    const RADIUS_M: f64 = 26_560_000.0;
    /// Angular rate of a GPS satellite in the Earth-fixed frame, rad/s: the
    /// mean motion less the Earth rotation rate.
    const RATE_RAD_S: f64 = 7.29e-5;
    /// Inclination of the synthetic orbit, 55 degrees.
    const INCLINATION_RAD: f64 = 0.959_931_088_596_881_3;

    type StateFn = Box<dyn Fn(GnssSatelliteId, f64, f64) -> Option<([f64; 3], f64)>>;

    /// A source whose state is a function of the satellite, the instant and
    /// the instant its record is selected at. Where `has_clock` is false it
    /// states the position without the clock, as an SP3 product does for a
    /// record whose clock is missing.
    struct Synthetic {
        state: StateFn,
        has_clock: fn(GnssSatelliteId, f64) -> bool,
        relativity: fn(f64) -> ClockRelativity,
        scale: Option<TimeScale>,
        refuses_at: Option<f64>,
    }

    impl Synthetic {
        fn new(
            state: impl Fn(GnssSatelliteId, f64, f64) -> Option<([f64; 3], f64)> + 'static,
        ) -> Self {
            Self {
                state: Box::new(state),
                has_clock: |_, _| true,
                relativity: |_| ClockRelativity::NotApplicable,
                scale: Some(TimeScale::Gpst),
                refuses_at: None,
            }
        }
    }

    impl EphemerisSource for Synthetic {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            (self.state)(sat, t_j2000_s, t_j2000_s).filter(|_| (self.has_clock)(sat, t_j2000_s))
        }

        fn try_position_clock_group_delay_selected_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
            selection_j2000_s: f64,
        ) -> Result<Option<Validated<PositionClockGroupDelay>>, Error> {
            let state = self.try_position_optional_clock_selected_at_j2000_s(
                sat,
                t_j2000_s,
                selection_j2000_s,
            )?;
            Ok(state.and_then(|state| {
                let (position, clock) = state.value;
                clock.map(|clock| Validated::ok((position, clock, None)))
            }))
        }

        fn try_position_optional_clock_selected_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
            selection_j2000_s: f64,
        ) -> Result<Option<Validated<PositionOptionalClock>>, Error> {
            if self.refuses_at == Some(t_j2000_s) {
                return Err(Error::EpochOutOfRange);
            }
            Ok(
                (self.state)(sat, t_j2000_s, selection_j2000_s).map(|(position, clock)| {
                    Validated::ok((position, (self.has_clock)(sat, t_j2000_s).then_some(clock)))
                }),
            )
        }

        fn clock_relativity_s(&self, _sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
            (self.relativity)(t_j2000_s)
        }

        fn query_time_scale(&self) -> Option<TimeScale> {
            self.scale
        }
    }

    /// Position and velocity at `t` on a circle of the Earth-fixed frame whose
    /// radius is `radius_m + radial_rate_m_s (t - T0)`, at the angle
    /// `phase_rad + RATE_RAD_S (t - T0)` along an orbit inclined by
    /// [`INCLINATION_RAD`].
    fn circular(
        t: f64,
        radius_m: f64,
        radial_rate_m_s: f64,
        phase_rad: f64,
    ) -> ([f64; 3], [f64; 3]) {
        let elapsed = t - T0;
        let radius = radius_m + radial_rate_m_s * elapsed;
        let angle = phase_rad + RATE_RAD_S * elapsed;
        let (sin, cos) = (libm::sin(angle), libm::cos(angle));
        let (sin_i, cos_i) = (libm::sin(INCLINATION_RAD), libm::cos(INCLINATION_RAD));
        let along = [-sin, cos * cos_i, cos * sin_i];
        let radial = [cos, sin * cos_i, sin * sin_i];
        (
            radial.map(|c| radius * c),
            std::array::from_fn(|i| radial_rate_m_s * radial[i] + radius * RATE_RAD_S * along[i]),
        )
    }

    /// The truth orbit: the circle of radius [`RADIUS_M`], with a zero clock.
    fn truth() -> Synthetic {
        Synthetic::new(|_, t, _| Some((circular(t, RADIUS_M, 0.0, 0.3).0, 0.0)))
    }

    fn gps(prn: u8) -> GnssSatelliteId {
        GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite id")
    }

    fn unadjusted() -> PredictionQualityOptions {
        PredictionQualityOptions {
            clock_datum: ClockDatum::Unadjusted,
            ..PredictionQualityOptions::default()
        }
    }

    fn assess_one(
        predicted: &Synthetic,
        truth: &Synthetic,
        span: &PredictionSpan,
        options: &PredictionQualityOptions,
    ) -> SatellitePredictionQuality {
        assess_prediction(predicted, truth, &[gps(5)], span, options)
            .expect("assessment")
            .per_satellite
            .remove(0)
    }

    fn close(value: f64, expected: f64, tolerance: f64, label: &str) {
        assert!(
            (value - expected).abs() <= tolerance,
            "{label}: {value:e} against {expected:e}, tolerance {tolerance:e}"
        );
    }

    // A clock offset alone is the range error of every receiver, and a clock
    // rate alone the range-rate error: `-c dt` and `-c dt_dot`, whatever the
    // geometry. The positions are identical, so the orbit terms are exactly
    // zero.
    #[test]
    fn a_clock_offset_is_the_range_error_of_every_receiver() {
        let (bias_s, drift_s_s) = (1.0e-8, 1.0e-12);
        let predicted = Synthetic::new(move |_, t, _| {
            Some((
                circular(t, RADIUS_M, 0.0, 0.3).0,
                bias_s + drift_s_s * (t - T0),
            ))
        });
        let options = unadjusted();
        let score = assess_one(
            &predicted,
            &truth(),
            &PredictionSpan::instant(T0).expect("span"),
            &options,
        );
        let epoch = score.epochs[0];
        assert_eq!(epoch.orbit_3d_m, 0.0);
        assert_eq!(epoch.components.radial_m, 0.0);
        assert_eq!(epoch.sisre_orbit_m, 0.0);
        let orbit = epoch.line_of_sight_orbit.expect("visible");
        assert_eq!(orbit.range_max_abs_m, 0.0);
        assert_eq!(orbit.range_rate_max_abs_m_s, 0.0);

        // At `T0` the predicted clock is the bias exactly.
        let clock_m = bias_s * C_M_S;
        assert_eq!(epoch.clock_m.map(f64::to_bits), Some(clock_m.to_bits()));
        assert_eq!(epoch.sisre_m.map(f64::to_bits), Some(clock_m.to_bits()));
        let stats = epoch.line_of_sight.expect("clocked");
        assert_eq!(stats.count, orbit.count);
        assert_eq!(stats.range_max_abs_m.to_bits(), clock_m.to_bits());
        // The root mean square of `n` equal values is a left fold of `n`
        // squares, within `n` units in the last place of the value.
        let fold = stats.count as f64 * f64::EPSILON;
        close(stats.range_rms_m, clock_m, fold * clock_m, "range RMS");
        // 1e-8 s of clock is 0.01023 chips of C/A code.
        close(
            stats.code_phase_max_abs_chips,
            1.0e-8 * 1.023e6,
            1.0e-17,
            "chips",
        );
        // The clock values at `T0 -+ 0.5 s` are within 1e-24 s of the line, so
        // their difference over one second is within 2e-24 s/s of the rate.
        let rate_m_s = drift_s_s * C_M_S;
        close(
            stats.range_rate_max_abs_m_s,
            rate_m_s,
            1.0e-14,
            "range rate",
        );
        close(
            stats.range_rate_rms_m_s,
            rate_m_s,
            1.0e-14 + fold * rate_m_s,
            "range-rate RMS",
        );
        // 1e-12 s/s is 1.57542e-3 Hz at L1.
        close(stats.doppler_max_abs_hz, 1.575_42e-3, 1.0e-13, "Doppler");
    }

    // The code-phase and Doppler fields are the range and range-rate fields
    // times `f / c`, the Doppler as `range_rate_to_doppler` forms it.
    #[test]
    fn chips_and_hertz_scale_the_range_statistics() {
        let predicted = Synthetic::new(|_, t, _| {
            Some((
                circular(t, RADIUS_M + 3.0, 2.0e-3, 0.3 + 2.0e-7).0,
                4.0e-9 + 3.0e-12 * (t - T0),
            ))
        });
        let mut options = unadjusted();
        options.chip_rate_hz = 10.23e6;
        options.carrier_hz = 1_176.45e6;
        let score = assess_one(
            &predicted,
            &truth(),
            &PredictionSpan::new(T0, T0 + 600.0, 300.0).expect("span"),
            &options,
        );
        let mut all = vec![
            score.line_of_sight.expect("span"),
            score.line_of_sight_orbit.expect("span"),
        ];
        for epoch in &score.epochs {
            all.push(epoch.line_of_sight.expect("clocked"));
            all.push(epoch.line_of_sight_orbit.expect("visible"));
        }
        for stats in all {
            for (range_m, chips) in [
                (stats.range_max_abs_m, stats.code_phase_max_abs_chips),
                (stats.range_rms_m, stats.code_phase_rms_chips),
            ] {
                assert!(range_m > 0.0);
                assert_eq!(chips.to_bits(), (range_m * 10.23e6 / C_M_S).to_bits());
            }
            for (rate_m_s, hertz) in [
                (stats.range_rate_max_abs_m_s, stats.doppler_max_abs_hz),
                (stats.range_rate_rms_m_s, stats.doppler_rms_hz),
            ] {
                assert!(rate_m_s > 0.0);
                let doppler = range_rate_to_doppler(-rate_m_s, 1_176.45e6).expect("Doppler");
                assert_eq!(hertz.to_bits(), doppler.to_bits());
            }
        }
    }

    /// The range and range-rate errors of every receiver of `grid` that sees
    /// the truth position, from the analytic states and a second formulation:
    /// the elevation from `azimuth_elevation_rtklib`, the range difference as
    /// `(a - b) . (a + b) / (|a| + |b|)`, which does not cancel, and the
    /// velocities from the analytic derivative, not a difference.
    ///
    /// The states and the errors are in units of `2^unit_exponent` meters,
    /// with the receivers and the speed of light brought to that unit, which
    /// is exact. No intermediate is then larger than the states are in that
    /// unit, whatever they are in meters.
    fn expected_errors(
        grid: &ReceiverGrid,
        mask_rad: f64,
        (truth_r, truth_v): ([f64; 3], [f64; 3]),
        (predicted_r, predicted_v): ([f64; 3], [f64; 3]),
        unit_exponent: i32,
    ) -> (Vec<f64>, Vec<f64>) {
        let earth = OMEGA_E_DOT_RAD_S / libm::scalbn(C_M_S, -unit_exponent);
        let truth_m = truth_r.map(|c| libm::scalbn(c, unit_exponent));
        let mut ranges = Vec::new();
        let mut rates = Vec::new();
        for receiver_m in grid.positions_ecef_m() {
            let [_, elevation] = azimuth_elevation_rtklib(receiver_m, truth_m);
            if elevation < mask_rad {
                continue;
            }
            let receiver = receiver_m.map(|c| libm::scalbn(c, -unit_exponent));
            let a = sub3(predicted_r, receiver);
            let b = sub3(truth_r, receiver);
            let d = sub3(predicted_r, truth_r);
            let sum: [f64; 3] = std::array::from_fn(|i| a[i] + b[i]);
            ranges.push(
                dot3(d, sum) / (norm3(a) + norm3(b))
                    + earth * (d[0] * receiver[1] - d[1] * receiver[0]),
            );
            let dv = sub3(predicted_v, truth_v);
            rates.push(
                dot3(a, predicted_v) / norm3(a) - dot3(b, truth_v) / norm3(b)
                    + earth * (dv[0] * receiver[1] - dv[1] * receiver[0]),
            );
        }
        (ranges, rates)
    }

    fn plain_rms(values: &[f64]) -> f64 {
        (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
    }

    fn plain_max(values: &[f64]) -> f64 {
        values.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    // The grid statistics against the same statistics formed receiver by
    // receiver from the analytic states (`expected_errors`).
    //
    // Range: each `geodist` range is within one unit in the last place of
    // 2.7e7 m (3.7e-9 m) of the exact one, so the difference of two is within
    // 1e-8 m. Range rate: the velocities are centered differences over one
    // second of positions that each carry up to 3.7e-9 m of rounding per
    // component, so each is within 1.3e-8 m/s of the analytic velocity, and
    // the truncation of the difference, `h^2 / 6` times the third derivative,
    // is the same in both orbits to 1e-12 m/s; the difference of two range
    // rates is within 5e-8 m/s.
    #[test]
    fn grid_statistics_match_the_analytic_geometry() {
        let (radial_m, radial_rate_m_s, phase) = (2.0, 1.0e-3, 1.0e-7);
        let (bias_s, drift_s_s) = (1.0e-8, 2.0e-12);
        let predicted = Synthetic::new(move |_, t, _| {
            Some((
                circular(t, RADIUS_M + radial_m, radial_rate_m_s, 0.3 + phase).0,
                bias_s + drift_s_s * (t - T0),
            ))
        });
        let mut options = unadjusted();
        for (mask_deg, t) in [(0.0, T0), (5.0, T0 + 1234.0), (15.0, T0 + 7200.0)] {
            options.elevation_mask_deg = mask_deg;
            let score = assess_one(
                &predicted,
                &truth(),
                &PredictionSpan::instant(t).expect("span"),
                &options,
            );
            let epoch = score.epochs[0];
            let (ranges, rates) = expected_errors(
                &options.grid,
                mask_deg * (core::f64::consts::PI / 180.0),
                circular(t, RADIUS_M, 0.0, 0.3),
                circular(t, RADIUS_M + radial_m, radial_rate_m_s, 0.3 + phase),
                0,
            );
            let orbit = epoch.line_of_sight_orbit.expect("visible");
            assert_eq!(orbit.count, ranges.len(), "mask {mask_deg}");
            close(orbit.range_max_abs_m, plain_max(&ranges), 1.0e-8, "range");
            close(orbit.range_rms_m, plain_rms(&ranges), 1.0e-8, "range RMS");
            close(
                orbit.range_rate_max_abs_m_s,
                plain_max(&rates),
                5.0e-8,
                "rate",
            );
            close(
                orbit.range_rate_rms_m_s,
                plain_rms(&rates),
                5.0e-8,
                "rate RMS",
            );
            // The errors are far above the tolerances.
            assert!(orbit.range_max_abs_m > 1.9 && orbit.range_rate_max_abs_m_s > 9.0e-4);

            let clock_m = (bias_s + drift_s_s * (t - T0)) * C_M_S;
            let rate_m_s = drift_s_s * C_M_S;
            let with_clock = |values: &[f64], offset: f64| -> Vec<f64> {
                values.iter().map(|v| v - offset).collect()
            };
            let stats = epoch.line_of_sight.expect("clocked");
            assert_eq!(stats.count, ranges.len());
            let ranges = with_clock(&ranges, clock_m);
            let rates = with_clock(&rates, rate_m_s);
            close(stats.range_max_abs_m, plain_max(&ranges), 1.0e-8, "range");
            close(stats.range_rms_m, plain_rms(&ranges), 1.0e-8, "range RMS");
            close(
                stats.range_rate_max_abs_m_s,
                plain_max(&rates),
                5.0e-8,
                "rate",
            );
            close(
                stats.range_rate_rms_m_s,
                plain_rms(&rates),
                5.0e-8,
                "rate RMS",
            );
        }
    }

    // A radial error and an along-track error average over the default grid
    // at a 0 degree mask to the published global-average weights of the GPS
    // row, 0.98 and sqrt(1/49), each to the two decimals it is published to.
    // The largest radial projection is at the receiver under the satellite.
    #[test]
    fn the_grid_average_is_the_published_sisre_weights() {
        let options = unadjusted();
        let span = PredictionSpan::instant(T0).expect("span");
        let radial = Synthetic::new(|_, t, _| Some((circular(t, RADIUS_M + 1.0, 0.0, 0.3).0, 0.0)));
        let score = assess_one(&radial, &truth(), &span, &options);
        let stats = score.line_of_sight_orbit.expect("visible");
        close(score.epochs[0].components.radial_m, 1.0, 1.0e-8, "radial");
        assert!((stats.range_rms_m - 0.98).abs() < 0.005, "{stats:?}");
        assert!(
            stats.range_max_abs_m <= 1.0 + 1.0e-8 && stats.range_max_abs_m > 0.999,
            "{stats:?}"
        );
        close(
            score.epochs[0].sisre_orbit_m,
            0.98 * score.epochs[0].components.radial_m,
            1.0e-15,
            "SISRE",
        );

        // One meter along the track: a phase of `1 / RADIUS_M` radians.
        let along = Synthetic::new(|_, t, _| {
            Some((circular(t, RADIUS_M, 0.0, 0.3 + 1.0 / RADIUS_M).0, 0.0))
        });
        let score = assess_one(&along, &truth(), &span, &options);
        let stats = score.line_of_sight_orbit.expect("visible");
        let weight = (1.0_f64 / 49.0).sqrt();
        assert!((stats.range_rms_m - weight).abs() < 0.005, "{stats:?}");
        // No receiver sees the satellite more than 13.9 degrees off its
        // nadir: sin = 6378 / 26560.
        assert!(stats.range_max_abs_m < 0.2402, "{stats:?}");
        // The default grid has 2592 receivers and a GPS satellite sees the
        // fraction (1 - 6371 / 26560) / 2 = 0.380 of the Earth.
        assert_eq!(options.grid.receiver_count(), 2592);
        assert!((stats.count as f64 - 985.0).abs() < 15.0, "{stats:?}");
    }

    // Over a span the largest magnitude is the largest of the epochs and the
    // root mean square pools the epochs by their receiver counts.
    #[test]
    fn span_statistics_pool_the_epochs() {
        let predicted = Synthetic::new(|_, t, _| {
            Some((
                circular(t, RADIUS_M + 3.0, 2.0e-3, 0.3 + 2.0e-7).0,
                4.0e-9 + 3.0e-12 * (t - T0),
            ))
        });
        let mut options = unadjusted();
        options.elevation_mask_deg = 10.0;
        let score = assess_one(
            &predicted,
            &truth(),
            &PredictionSpan::new(T0, T0 + 5_400.0, 900.0).expect("span"),
            &options,
        );
        assert_eq!(score.epochs.len(), 7);
        for (span, per_epoch) in [
            (
                score.line_of_sight.expect("span"),
                score
                    .epochs
                    .iter()
                    .map(|e| e.line_of_sight.expect("clocked"))
                    .collect::<Vec<_>>(),
            ),
            (
                score.line_of_sight_orbit.expect("span"),
                score
                    .epochs
                    .iter()
                    .map(|e| e.line_of_sight_orbit.expect("visible"))
                    .collect::<Vec<_>>(),
            ),
        ] {
            let count: usize = per_epoch.iter().map(|s| s.count).sum();
            assert_eq!(span.count, count);
            let largest = |value: fn(&LineOfSightErrorStats) -> f64| {
                per_epoch.iter().map(value).fold(0.0_f64, f64::max)
            };
            let pooled = |value: fn(&LineOfSightErrorStats) -> f64| {
                (per_epoch
                    .iter()
                    .map(|s| s.count as f64 * value(s) * value(s))
                    .sum::<f64>()
                    / count as f64)
                    .sqrt()
            };
            assert_eq!(span.range_max_abs_m, largest(|s| s.range_max_abs_m));
            assert_eq!(
                span.range_rate_max_abs_m_s,
                largest(|s| s.range_rate_max_abs_m_s)
            );
            // Seven terms: within a few units in the last place.
            let rms = pooled(|s| s.range_rms_m);
            close(span.range_rms_m, rms, 8.0 * f64::EPSILON * rms, "range RMS");
            let rms = pooled(|s| s.range_rate_rms_m_s);
            close(
                span.range_rate_rms_m_s,
                rms,
                8.0 * f64::EPSILON * rms,
                "rate RMS",
            );
            // The radial offset grows over the span, so the epochs differ.
            assert!(per_epoch[6].range_max_abs_m > per_epoch[0].range_max_abs_m + 5.0);
        }
        // The span statistics of the orbit series fold the epochs in order.
        let radial: Vec<f64> = score.epochs.iter().map(|e| e.components.radial_m).collect();
        assert_eq!(score.radial, error_stats(&radial));
        assert_eq!(score.coverage.scored, 7);
        assert_eq!(score.coverage.clocked, 7);
    }

    // Statistics whose squares overflow keep their root mean square.
    #[test]
    fn pooled_rms_does_not_overflow() {
        let pooled = pooled_rms([(3_usize, 1.0e200), (1, 2.0e200)].into_iter());
        close(pooled, 1.0e200 * (7.0_f64 / 4.0).sqrt(), 1.0e185, "pooled");
        assert_eq!(pooled_rms([(5_usize, 0.0)].into_iter()), 0.0);
    }

    /// A finite `f64` as an exact rational.
    fn exact(value: f64) -> BigRational {
        BigRational::from_float(value).expect("finite")
    }

    /// The `f64` nearest an exact rational.
    fn nearest(value: BigRational) -> f64 {
        value.to_f64().expect("a rational has a nearest f64")
    }

    // Where a product or a partial sum of the usual range-rate arithmetic is
    // beyond the largest `f64`, the rate is formed in scaled arithmetic, which
    // has no reference implementation. It is checked against the same
    // expression, `e . v + omega_e (v_x u_y - v_y u_x) / c`, in exact rational
    // arithmetic on the same `f64` inputs.
    //
    // Bound: with `|e_i| <= 1` and `V` the largest velocity component, each of
    // the three products rounds by at most `2^-53 V`, the partial sums by
    // `2^-53` of `2 V` and of `3 V`, and the last sum by `2^-53` of `3 V` and
    // the rotation term, which is below `4e-6 V` and whose own three
    // roundings are `2^-53` of that each: 11.00002 * 2^-53 V. The nearest
    // `f64` of the exact value is within another `2^-53` of `3 V`. Together
    // 14.00002 * 2^-53 V, below 7.1 EPSILON V.
    #[test]
    fn the_range_rate_is_finite_wherever_it_is_no_larger_than_the_largest_f64() {
        let receiver = [4_027_894.0, 307_046.0, 4_919_474.0];
        let position = [1.5e7, -2.0e7, 9.8e6];
        for (los, velocity) in [
            // The velocity of a GPS orbit 1e300 times its size: the product
            // `v u` of the rotation term is 1e310.
            ([0.6, -0.64, 0.48], [1.2e303, 0.9e303, -1.1e303]),
            // A partial sum of `e . v` is 1.86e308 and the sum 1.1e308.
            ([0.6, 0.64, -0.48], [1.5e308, 1.5e308, 1.6e308]),
            // Both: components at the largest `f64`.
            ([0.6, -0.64, 0.48], [f64::MAX, f64::MAX, -1.0e308]),
            ([-0.8, 0.0, 0.6], [f64::MAX, -f64::MAX, f64::MAX]),
        ] {
            let state = SourceState {
                position_m: position,
                velocity_m_s: velocity,
            };
            let usual = dot3(los, velocity)
                + sagnac_range_rate_first_order(
                    position,
                    velocity,
                    receiver,
                    [0.0; 3],
                    OMEGA_E_DOT_RAD_S,
                    C_M_S,
                );
            assert!(!usual.is_finite(), "{velocity:?}");

            let along = (0..3)
                .map(|axis| exact(los[axis]) * exact(velocity[axis]))
                .sum::<BigRational>();
            let rotation = exact(OMEGA_E_DOT_RAD_S)
                * (exact(velocity[0]) * exact(receiver[1])
                    - exact(velocity[1]) * exact(receiver[0]))
                / exact(C_M_S);
            let expected = nearest(along + rotation);
            assert!(expected.is_finite(), "{velocity:?}");
            let largest = largest_magnitude(&velocity);
            let rate = range_rate(los, &state, receiver);
            // The difference of two values of one sign does not overflow, and
            // these are far from zero.
            assert!(rate.is_finite() && rate.signum() == expected.signum());
            assert!(
                (rate - expected).abs() <= 7.1 * f64::EPSILON * largest,
                "{velocity:?}: {rate:e} against {expected:e}"
            );
            assert!(expected.abs() > 1.0e-3 * largest);
        }

        // A rate that is itself beyond the largest `f64` is an infinity here,
        // which the assessment refuses.
        let state = SourceState {
            position_m: position,
            velocity_m_s: [f64::MAX, f64::MAX, f64::MAX],
        };
        assert_eq!(
            range_rate([0.6, 0.64, 0.48], &state, receiver),
            f64::INFINITY
        );
        // The usual arithmetic is kept wherever it is finite.
        let state = SourceState {
            position_m: position,
            velocity_m_s: [1_200.0, 900.0, -2_800.0],
        };
        let los = [0.6, -0.64, 0.48];
        assert_eq!(
            range_rate(los, &state, receiver).to_bits(),
            (dot3(los, state.velocity_m_s)
                + sagnac_range_rate_first_order(
                    position,
                    state.velocity_m_s,
                    receiver,
                    [0.0; 3],
                    OMEGA_E_DOT_RAD_S,
                    C_M_S
                ))
            .to_bits()
        );
    }

    // A code phase or a Doppler whose product `value * frequency` is beyond
    // the largest `f64` is the one `range_rate_to_doppler` returns there, bit
    // for bit, and within a unit in the last place of the exact quotient: the
    // product and the quotient each round once.
    #[test]
    fn chips_and_hertz_are_finite_wherever_they_are_no_larger_than_the_largest_f64() {
        for (value, frequency_hz) in [
            (6.7e299, F_L1_HZ),
            (1.0e305, 1.023e6),
            (f64::MAX, 2.0e8),
            (3.0e306, 2.5e9),
        ] {
            assert!(!(value * frequency_hz).is_finite());
            let scaled = per_light_second(value, frequency_hz);
            let doppler = range_rate_to_doppler(-value, frequency_hz).expect("Doppler");
            assert_eq!(scaled.to_bits(), doppler.to_bits(), "{value:e}");
            let expected = nearest(exact(value) * exact(frequency_hz) / exact(C_M_S));
            assert!(
                (scaled - expected).abs() <= 2.0 * f64::EPSILON * expected,
                "{value:e}: {scaled:e} against {expected:e}"
            );
        }
        // A quotient beyond the largest `f64` is an infinity here, which the
        // assessment refuses.
        assert_eq!(per_light_second(1.0e305, 1.0e12), f64::INFINITY);
    }

    // A rate whose difference of two values is beyond the largest `f64` and
    // whose quotient by the step is not: the quotient, exactly where the step
    // is a power of two, and within a unit in the last place of the exact
    // quotient elsewhere (the difference and the quotient each round once).
    #[test]
    fn rates_are_finite_wherever_they_are_no_larger_than_the_largest_f64() {
        let instants = (T0 - 2.0, T0 + 2.0);
        // (MAX - -MAX) / 4 s.
        assert_eq!(
            scalar_rate(Some(f64::MAX), Some(-f64::MAX), 0.0, T0, instants),
            Some(f64::MAX / 2.0)
        );
        // One-sided: (0.5 MAX - -MAX) / 2 s and (-MAX - 0.5 MAX) / 2 s.
        assert_eq!(
            scalar_rate(Some(f64::MAX / 2.0), None, -f64::MAX, T0, instants),
            Some(nearest(
                (exact(f64::MAX / 2.0) + exact(f64::MAX)) / exact(2.0)
            ))
        );
        assert_eq!(
            scalar_rate(None, Some(f64::MAX / 2.0), -f64::MAX, T0, instants),
            Some(-nearest(
                (exact(f64::MAX / 2.0) + exact(f64::MAX)) / exact(2.0)
            ))
        );
        // A step that is no power of two: (1.5e308 - -1.5e308) / 3 s.
        let rate = scalar_rate(Some(1.5e308), Some(-1.5e308), 0.0, T0, (T0 - 1.5, T0 + 1.5))
            .expect("rate");
        let expected = nearest(exact(1.5e308) * exact(2.0) / exact(3.0));
        assert!((rate - expected).abs() <= f64::EPSILON * expected);
        // The usual arithmetic is kept wherever it is finite.
        assert_eq!(
            scalar_rate(Some(7.0), Some(1.0), 0.0, T0, instants).map(f64::to_bits),
            Some(((7.0_f64 - 1.0) * (1.0 / 4.0)).to_bits())
        );
        // A quotient beyond the largest `f64` stays an infinity.
        assert_eq!(
            scalar_rate(
                Some(f64::MAX),
                Some(-f64::MAX),
                0.0,
                T0,
                (T0 - 0.5, T0 + 0.5)
            ),
            Some(f64::INFINITY)
        );

        // A velocity, component by component.
        let plus = [f64::MAX, 3.0, -f64::MAX];
        let minus = [-f64::MAX, 1.0, f64::MAX];
        assert!(!finite3(
            reference_velocity(Some(plus), Some(minus), [0.0; 3], T0, instants).unwrap()
        ));
        assert_eq!(
            difference_velocity(Some(plus), Some(minus), [0.0; 3], T0, instants),
            Some([f64::MAX / 2.0, 0.5, -f64::MAX / 2.0])
        );
        assert_eq!(
            difference_velocity(Some(plus), None, minus, T0, instants),
            Some([f64::MAX, 1.0, -f64::MAX])
        );
        assert_eq!(difference_velocity(None, None, minus, T0, instants), None);
        let (plus, minus) = ([26_560_100.0, 3.0, -5.0], [26_560_000.0, 1.0, 7.0]);
        assert_eq!(
            difference_velocity(Some(plus), Some(minus), [0.0; 3], T0, instants),
            reference_velocity(Some(plus), Some(minus), [0.0; 3], T0, instants)
        );
    }

    // Instants whose difference is beyond the largest `f64`: the rate is the
    // quotient of the two differences, whether or not the difference of the
    // values is beyond it too. It is exact where the values are the instants
    // times a power of two. Elsewhere the two differences, the quotient and
    // the nearest `f64` of the exact value each round by at most `2^-53` of it,
    // together 2 EPSILON.
    #[test]
    fn rates_over_a_step_beyond_the_largest_f64_are_the_quotients() {
        let instants = (-1.0e308, 1.0e308);
        assert_eq!(instants.1 - instants.0, f64::INFINITY);
        // The difference of the values is beyond the largest `f64`, then not.
        for (slope, value) in [(1.0, 1.0e308), (-0.5, -5.0e307), (0.25, 2.5e307)] {
            assert_eq!(value, slope * 1.0e308);
            assert_eq!(
                scalar_rate(Some(value), Some(-value), 0.0, 0.0, instants),
                Some(slope)
            );
        }
        let rate = scalar_rate(Some(3.0e300), Some(-4.0e300), 0.0, 0.0, instants).expect("rate");
        let expected =
            nearest((exact(3.0e300) + exact(4.0e300)) / (exact(instants.1) - exact(instants.0)));
        assert!((rate - expected).abs() <= 2.0 * f64::EPSILON * expected);
        assert_eq!(
            scalar_rate(Some(2.0), Some(2.0), 2.0, 0.0, instants),
            Some(0.0)
        );
        assert_eq!(
            difference_velocity(
                Some([1.0e308, 5.0e307, 7.0]),
                Some([-1.0e308, -5.0e307, 7.0]),
                [0.0; 3],
                0.0,
                instants
            ),
            Some([1.0, 0.5, 0.0])
        );
    }

    // A satellite whose position and clock are linear in time has the same
    // rates over any step. The slopes are powers of two, so every value and
    // every quotient is exact at a half step of 1 s and at one of 2^1023 s,
    // where the two instants are `2^1024` s apart, and the assessments are
    // equal in every field.
    #[test]
    fn the_assessment_does_not_depend_on_a_step_beyond_the_largest_f64() {
        // 2^-27 s/s.
        let clock_slope = 1.0 / 134_217_728.0;
        let truth = Synthetic::new(|_, t, _| Some(([RADIUS_M, 0.5 * t, 0.0], 0.0)));
        let predicted = Synthetic::new(move |_, t, _| Some(([RADIUS_M, t, 0.0], clock_slope * t)));
        for triad in [TriadVelocity::EarthFixed, TriadVelocity::Inertial] {
            let over = |velocity_half_step_s: f64| {
                let options = PredictionQualityOptions {
                    velocity_half_step_s,
                    triad,
                    sisre_weights: SisreWeightSelection::Fixed(
                        SisreWeights::new(0.98, 1.0 / 49.0).expect("weights"),
                    ),
                    ..unadjusted()
                };
                assess_one(
                    &predicted,
                    &truth,
                    &PredictionSpan::instant(0.0).expect("span"),
                    &options,
                )
            };
            // 2^1023 s.
            let half_step = f64::from_bits(0x7FE0_0000_0000_0000);
            assert_eq!(half_step - -half_step, f64::INFINITY);
            let wide = over(half_step);
            assert_eq!(wide, over(1.0), "{triad:?}");
            assert_eq!(wide.coverage.scored, 1);
            assert_eq!(wide.epochs[0].clock_rate_m_s, Some(C_M_S * clock_slope));
            let orbit = wide.line_of_sight_orbit.expect("orbit statistics");
            let whole = wide.line_of_sight.expect("statistics");
            assert!(orbit.range_rate_max_abs_m_s > 0.05);
            assert!(whole.range_rate_max_abs_m_s > C_M_S * clock_slope - 0.5);
        }
    }

    // The default frame takes the direction of the inertial velocity alone.
    // Where `v + omega x r` is beyond the largest `f64` the frame is built
    // from half of it, within 1.5 EPSILON of the exact half (the product, the
    // sum and the nearest `f64` of the exact value each round by at most
    // `2^-53` of the sum), and the components are those of the same state a
    // quarter the size.
    #[test]
    fn the_frame_is_defined_where_the_inertial_velocity_overflows() {
        let position = [1.0e308, -1.0e308, 2.0e307];
        let velocity = [f64::MAX, 1.0e300, 3.0e305];
        // `v_x - omega r_y` is the largest `f64` and 7.3e303 more.
        assert!(inertial_velocity_from_earth_fixed(position, velocity).is_err());
        let half = frame_velocity(position, velocity);
        let expected = [
            nearest(
                (exact(velocity[0]) - exact(OMEGA_E_DOT_RAD_S) * exact(position[1])) / exact(2.0),
            ),
            nearest(
                (exact(velocity[1]) + exact(OMEGA_E_DOT_RAD_S) * exact(position[0])) / exact(2.0),
            ),
            velocity[2] / 2.0,
        ];
        for axis in 0..3 {
            assert!(
                (half[axis] - expected[axis]).abs() <= 1.5 * f64::EPSILON * expected[axis].abs(),
                "{axis}: {:e} against {:e}",
                half[axis],
                expected[axis]
            );
        }
        assert!(triad_is_defined(position, half));
        let quarter = inertial_velocity_from_earth_fixed(
            position.map(|c| 0.25 * c),
            velocity.map(|c| 0.25 * c),
        )
        .expect("a quarter of the state is finite");
        let difference = [3.0e300, -4.0e300, 5.0e300];
        assert_eq!(
            rtn_components(difference, position, half).expect("components"),
            rtn_components(difference, position.map(|c| 0.25 * c), quarter).expect("components")
        );
        // A finite inertial velocity is used as it stands.
        let (position, velocity) = ([2.0e7, 1.0e7, 1.4e7], [1.0e3, -2.0e3, 3.0e3]);
        assert_eq!(
            frame_velocity(position, velocity),
            inertial_velocity_from_earth_fixed(position, velocity).expect("finite")
        );
    }

    // The clock datum is the median over the requested satellites of a
    // constellation at each epoch, of the clock differences and of their
    // rates; one satellite alone has no clock error under it.
    #[test]
    fn the_clock_datum_is_the_constellation_median() {
        // Biases of 1, 2 and 10 ns and rates of 1, 2 and 10 ps/s by PRN.
        let scale = |prn: u8| [0.0, 1.0, 2.0, 10.0][usize::from(prn)];
        let predicted = Synthetic::new(move |sat, t, _| {
            Some((
                circular(t, RADIUS_M, 0.0, 0.3).0,
                scale(sat.prn) * (1.0e-9 + 1.0e-12 * (t - T0)),
            ))
        });
        let satellites = [gps(1), gps(2), gps(3)];
        let span = PredictionSpan::instant(T0).expect("span");
        let report = assess_prediction(
            &predicted,
            &truth(),
            &satellites,
            &span,
            &PredictionQualityOptions::default(),
        )
        .expect("assessment");
        for (score, offset) in report.per_satellite.iter().zip([-1.0, 0.0, 8.0]) {
            let epoch = score.epochs[0];
            let clock_m = offset * 1.0e-9 * C_M_S;
            close(epoch.clock_m.expect("clock"), clock_m, 1.0e-9, "clock");
            close(
                epoch.clock_rate_m_s.expect("rate"),
                offset * 1.0e-12 * C_M_S,
                1.0e-9,
                "rate",
            );
            let stats = epoch.line_of_sight.expect("clocked");
            close(stats.range_max_abs_m, clock_m.abs(), 1.0e-9, "range");
            close(
                epoch.sisre_m.expect("SISRE"),
                clock_m.abs(),
                1.0e-9,
                "SISRE",
            );
            assert_eq!(score.coverage.clocked, 1);
        }

        // Unadjusted, each satellite keeps its own difference.
        let report = assess_prediction(&predicted, &truth(), &satellites, &span, &unadjusted())
            .expect("assessment");
        for (score, bias) in report.per_satellite.iter().zip([1.0, 2.0, 10.0]) {
            close(
                score.epochs[0].clock_m.expect("clock"),
                bias * 1.0e-9 * C_M_S,
                1.0e-9,
                "clock",
            );
        }

        // One satellite: the orbit terms without a clock error.
        let score = assess_prediction(
            &predicted,
            &truth(),
            &satellites[..1],
            &span,
            &PredictionQualityOptions::default(),
        )
        .expect("assessment")
        .per_satellite
        .remove(0);
        let epoch = score.epochs[0];
        assert_eq!(epoch.clock_m, None);
        assert_eq!(epoch.clock_rate_m_s, None);
        assert_eq!(epoch.sisre_m, None);
        assert_eq!(epoch.line_of_sight, None);
        assert!(epoch.line_of_sight_orbit.is_some());
        assert_eq!(score.clock, None);
        assert_eq!(score.sisre, None);
        assert_eq!(score.line_of_sight, None);
        assert_eq!(score.coverage.scored, 1);
        assert_eq!(score.coverage.clocked, 0);
    }

    // A source that states a position and no clock is scored on its orbit:
    // the orbit differences, the orbit-only SISRE and the line-of-sight errors
    // of the orbit are those of the same source with a clock, and the clock
    // terms are absent.
    #[test]
    fn a_position_without_a_clock_is_scored_on_its_orbit() {
        let predicted = || {
            Synthetic::new(|_, t, _| {
                Some((
                    circular(t, RADIUS_M + 3.0, 2.0e-3, 0.3 + 2.0e-7).0,
                    4.0e-9 + 3.0e-12 * (t - T0),
                ))
            })
        };
        let span = PredictionSpan::new(T0, T0 + 1_800.0, 900.0).expect("span");
        let options = unadjusted();
        let clocked = assess_one(&predicted(), &truth(), &span, &options);
        assert_eq!(clocked.coverage.clocked, 3);

        let mut orbit_only = predicted();
        orbit_only.has_clock = |_, _| false;
        let mut clockless_truth = truth();
        clockless_truth.has_clock = |_, _| false;
        for score in [
            assess_one(&orbit_only, &truth(), &span, &options),
            assess_one(&predicted(), &clockless_truth, &span, &options),
            assess_one(&orbit_only, &clockless_truth, &span, &options),
        ] {
            assert_eq!(
                score.coverage,
                PredictionCoverage {
                    epochs: 3,
                    scored: 3,
                    clocked: 0,
                    truth_missing: 0,
                    predicted_missing: 0,
                }
            );
            assert_eq!(score.radial, clocked.radial);
            assert_eq!(score.transverse, clocked.transverse);
            assert_eq!(score.normal, clocked.normal);
            assert_eq!(score.orbit_3d, clocked.orbit_3d);
            assert_eq!(score.sisre_orbit, clocked.sisre_orbit);
            assert_eq!(score.line_of_sight_orbit, clocked.line_of_sight_orbit);
            assert_eq!(score.sisre_weights, clocked.sisre_weights);
            assert_eq!(score.clock, None);
            assert_eq!(score.sisre, None);
            assert_eq!(score.line_of_sight, None);
            for (epoch, with_clock) in score.epochs.iter().zip(&clocked.epochs) {
                assert_eq!(epoch.components, with_clock.components);
                assert_eq!(epoch.sisre_orbit_m, with_clock.sisre_orbit_m);
                assert_eq!(epoch.line_of_sight_orbit, with_clock.line_of_sight_orbit);
                assert!(epoch.line_of_sight_orbit.is_some());
                assert_eq!(epoch.clock_m, None);
                assert_eq!(epoch.clock_rate_m_s, None);
                assert_eq!(epoch.sisre_m, None);
                assert_eq!(epoch.line_of_sight, None);
            }
        }

        // A clock missing at the middle epoch alone: that epoch keeps its
        // orbit, and its neighbours their clocks.
        let mut gap = predicted();
        gap.has_clock = |_, t| t != T0 + 900.0;
        let score = assess_one(&gap, &truth(), &span, &options);
        assert_eq!(score.coverage.scored, 3);
        assert_eq!(score.coverage.clocked, 2);
        assert_eq!(score.orbit_3d, clocked.orbit_3d);
        assert_eq!(score.epochs[1].clock_m, None);
        assert_eq!(score.epochs[1].line_of_sight, None);
        assert_eq!(score.epochs[0], clocked.epochs[0]);
        assert_eq!(score.epochs[2], clocked.epochs[2]);

        // A clock missing after `T0` alone: the clock rate at `T0` has no
        // instant to be differenced to inside the span, and is taken from
        // the instant before it.
        let mut ends = predicted();
        ends.has_clock = |_, t| t <= T0;
        let score = assess_one(&ends, &truth(), &span, &options);
        assert_eq!(score.coverage.scored, 3);
        assert_eq!(score.coverage.clocked, 1);
        assert_eq!(score.epochs[0].clock_m, clocked.epochs[0].clock_m);
        // The clock is within 1e-24 s of its line at each instant.
        close(
            score.epochs[0].clock_rate_m_s.expect("rate"),
            3.0e-12 * C_M_S,
            1.0e-11,
            "clock rate",
        );
        assert_eq!(
            score.epochs[0].line_of_sight_orbit,
            clocked.epochs[0].line_of_sight_orbit
        );

        // Under the constellation datum a satellite without a clock takes no
        // part in the median and keeps its orbit.
        let scale = |prn: u8| [0.0, 1.0, 2.0, 10.0][usize::from(prn)];
        let mut three = Synthetic::new(move |sat, t, _| {
            Some((
                circular(t, RADIUS_M + 1.0, 0.0, 0.3).0,
                scale(sat.prn) * 1.0e-9,
            ))
        });
        three.has_clock = |sat, _| sat.prn != 2;
        let report = assess_prediction(
            &three,
            &truth(),
            &[gps(1), gps(2), gps(3)],
            &PredictionSpan::instant(T0).expect("span"),
            &PredictionQualityOptions::default(),
        )
        .expect("assessment");
        // The median of 1 ns and 10 ns is 5.5 ns.
        for (score, offset_ns) in report
            .per_satellite
            .iter()
            .zip([Some(-4.5), None, Some(4.5)])
        {
            let epoch = score.epochs[0];
            close(epoch.components.radial_m, 1.0, 1.0e-8, "radial");
            assert_eq!(score.coverage.scored, 1);
            match offset_ns {
                Some(offset_ns) => close(
                    epoch.clock_m.expect("clock"),
                    offset_ns * 1.0e-9 * C_M_S,
                    1.0e-9,
                    "clock",
                ),
                None => {
                    assert_eq!(epoch.clock_m, None);
                    assert_eq!(score.coverage.clocked, 0);
                    assert!(epoch.line_of_sight_orbit.is_some());
                }
            }
        }

        // The reads that return a position and a clock together have no state
        // for such a record, and a source that implements those alone is read
        // through them.
        let satellite = gps(5);
        assert!(orbit_only
            .try_position_clock_group_delay_selected_at_j2000_s(satellite, T0, T0)
            .expect("read")
            .is_none());
        assert_eq!(orbit_only.position_clock_at_j2000_s(satellite, T0), None);
        struct ClockedOnly;
        impl EphemerisSource for ClockedOnly {
            fn position_clock_at_j2000_s(
                &self,
                _sat: GnssSatelliteId,
                t_j2000_s: f64,
            ) -> Option<([f64; 3], f64)> {
                (t_j2000_s >= T0).then(|| (circular(t_j2000_s, RADIUS_M, 0.0, 0.3).0, 7.0e-9))
            }
        }
        let read = |t: f64| {
            ClockedOnly
                .try_position_optional_clock_selected_at_j2000_s(satellite, t, t)
                .expect("read")
                .map(|state| state.value)
        };
        assert_eq!(
            read(T0),
            Some((circular(T0, RADIUS_M, 0.0, 0.3).0, Some(7.0e-9)))
        );
        assert_eq!(read(T0 - 1.0), None);
    }

    // A product clock has the relativistic term the source reports added, and
    // has no clock difference where the term cannot be formed.
    #[test]
    fn the_relativistic_term_is_added_to_a_product_clock() {
        let mut predicted =
            Synthetic::new(|_, t, _| Some((circular(t, RADIUS_M, 0.0, 0.3).0, 0.0)));
        predicted.relativity = |_| ClockRelativity::Term(2.0e-9);
        let span = PredictionSpan::instant(T0).expect("span");
        let score = assess_one(&predicted, &truth(), &span, &unadjusted());
        assert_eq!(
            score.epochs[0].clock_m.map(f64::to_bits),
            Some((2.0e-9 * C_M_S).to_bits())
        );
        assert_eq!(score.epochs[0].clock_rate_m_s, Some(0.0));

        predicted.relativity = |_| ClockRelativity::Unavailable;
        let score = assess_one(&predicted, &truth(), &span, &unadjusted());
        assert_eq!(score.epochs[0].clock_m, None);
        assert_eq!(score.epochs[0].line_of_sight, None);
        assert!(score.epochs[0].line_of_sight_orbit.is_some());
        assert_eq!(score.coverage.clocked, 0);

        // Without the term at one neighbour the rate is one-sided.
        predicted.relativity = |t| {
            if t > T0 {
                ClockRelativity::Unavailable
            } else {
                ClockRelativity::Term(1.0e-9 * (t - T0))
            }
        };
        let score = assess_one(&predicted, &truth(), &span, &unadjusted());
        assert_eq!(score.epochs[0].clock_m, Some(0.0));
        close(
            score.epochs[0].clock_rate_m_s.expect("rate"),
            1.0e-9 * C_M_S,
            1.0e-9,
            "rate",
        );
    }

    // The neighbours of an epoch are read from the record selected at the
    // epoch, so a record change within the half step puts no step into the
    // velocity.
    #[test]
    fn rates_come_from_the_record_selected_at_the_epoch() {
        let change = T0 + 100.0;
        // The second record is 5 m higher and 20 ns later than the first.
        let predicted = Synthetic::new(move |_, t, selection| {
            let (radial, clock) = if selection < change {
                (0.0, 0.0)
            } else {
                (5.0, 2.0e-8)
            };
            Some((circular(t, RADIUS_M + radial, 0.0, 0.3).0, clock))
        });
        let options = unadjusted();
        for (t, radial_m) in [(change - 0.25, 0.0), (change + 0.25, 5.0)] {
            let score = assess_one(
                &predicted,
                &truth(),
                &PredictionSpan::instant(t).expect("span"),
                &options,
            );
            let epoch = score.epochs[0];
            close(epoch.components.radial_m, radial_m, 1.0e-8, "radial");
            let stats = epoch.line_of_sight.expect("clocked");
            // A fixed radial offset turns with the line of sight: at most
            // 5 m times the 1e-4 rad/s the line of sight turns at, plus the
            // 3.6e-4 m/s the offset itself moves at. Differencing across the
            // change would give 5 m/s of orbit and 6 m/s of clock.
            assert!(stats.range_rate_max_abs_m_s < 1.0e-3, "{stats:?}");
            assert_eq!(epoch.clock_rate_m_s, Some(0.0));
        }
    }

    // The rates rest on instants inside the span. A source that returns states
    // beyond its records with the clock held at the end record, as an SP3
    // product does, keeps its clock rate at the first and last epoch of a span
    // that ends at its records; a centered difference there would halve it.
    #[test]
    fn rates_rest_on_instants_inside_the_span() {
        let (first, last) = (T0, T0 + 1_800.0);
        let drift_s_s = 4.0e-12;
        let predicted = Synthetic::new(move |_, t, _| {
            Some((
                circular(t, RADIUS_M, 0.0, 0.3).0,
                drift_s_s * (t.clamp(first, last) - first),
            ))
        });
        let options = unadjusted();
        let score = assess_one(
            &predicted,
            &truth(),
            &PredictionSpan::new(first, last, 900.0).expect("span"),
            &options,
        );
        assert_eq!(score.epochs.len(), 3);
        let rate_m_s = drift_s_s * C_M_S;
        for epoch in &score.epochs {
            // The clock is within 1e-24 s of the line at each instant.
            close(
                epoch.clock_rate_m_s.expect("rate"),
                rate_m_s,
                1.0e-11,
                "clock rate",
            );
            let stats = epoch.line_of_sight.expect("clocked");
            close(
                stats.range_rate_max_abs_m_s,
                rate_m_s,
                1.0e-11,
                "range rate",
            );
        }

        // A span of one epoch holds neither neighbour, and the difference is
        // centered across the end record.
        let score = assess_one(
            &predicted,
            &truth(),
            &PredictionSpan::instant(first).expect("span"),
            &options,
        );
        close(
            score.epochs[0].clock_rate_m_s.expect("rate"),
            0.5 * rate_m_s,
            1.0e-11,
            "centered clock rate",
        );
    }

    // An epoch is scored where both sources have a state at it and at a
    // neighbour instant; the others are counted against the source that lacks
    // one, the truth first.
    #[test]
    fn coverage_accounts_for_every_epoch() {
        let window = |from: f64, to: f64| {
            Synthetic::new(move |_, t, _| {
                (from..=to)
                    .contains(&t)
                    .then(|| (circular(t, RADIUS_M, 0.0, 0.3).0, 0.0))
            })
        };
        // Truth from T0 + 100 on; predicted until T0 + 300.
        let truth = window(T0 + 100.0, T0 + 1.0e6);
        let predicted = window(T0 - 1.0e6, T0 + 300.0);
        let span = PredictionSpan::new(T0, T0 + 500.0, 100.0).expect("span");
        let score = assess_one(&predicted, &truth, &span, &unadjusted());
        assert_eq!(
            score.coverage,
            PredictionCoverage {
                epochs: 6,
                scored: 3,
                clocked: 3,
                truth_missing: 1,
                predicted_missing: 2,
            }
        );
        // The edges are scored from one-sided differences, the same in both
        // sources: the range rates of identical orbits stay zero there.
        let indices: Vec<usize> = score.epochs.iter().map(|e| e.epoch_index).collect();
        assert_eq!(indices, [1, 2, 3]);
        assert_eq!(score.epochs[0].t_j2000_s, T0 + 100.0);
        for epoch in &score.epochs {
            let stats = epoch.line_of_sight.expect("clocked");
            assert_eq!(stats.range_max_abs_m, 0.0);
            assert_eq!(stats.range_rate_max_abs_m_s, 0.0);
        }

        // The two share no neighbour instant where one ends as the other
        // starts.
        let score = assess_one(
            &window(T0 - 1.0e6, T0 + 100.0),
            &truth,
            &span,
            &unadjusted(),
        );
        assert_eq!(score.coverage.scored, 0);
        assert_eq!(score.coverage.truth_missing, 1);
        assert_eq!(score.coverage.predicted_missing, 5);

        // A source with a state at the epoch alone has no velocity there.
        let isolated = Synthetic::new(|_, t, _| {
            (t == T0 + 200.0).then(|| (circular(t, RADIUS_M, 0.0, 0.3).0, 0.0))
        });
        let score = assess_one(&isolated, &truth, &span, &unadjusted());
        assert_eq!(score.coverage.scored, 0);
        assert_eq!(score.coverage.truth_missing, 1);
        assert_eq!(score.coverage.predicted_missing, 5);
        assert!(score.epochs.is_empty());
        assert_eq!(score.radial, None);
        assert_eq!(score.line_of_sight_orbit, None);
        assert_eq!(score.sisre_weights, None);
    }

    // The two frames share the radial axis and the length of the difference;
    // the Earth-fixed frame is turned about the radial axis.
    #[test]
    fn the_two_frames_share_the_radial_component() {
        let predicted =
            Synthetic::new(|_, t, _| Some((circular(t, RADIUS_M + 3.0, 0.0, 0.3 + 2.0e-7).0, 0.0)));
        let span = PredictionSpan::instant(T0 + 600.0).expect("span");
        let mut options = unadjusted();
        let inertial = assess_one(&predicted, &truth(), &span, &options).epochs[0];
        options.triad = TriadVelocity::EarthFixed;
        let earth_fixed = assess_one(&predicted, &truth(), &span, &options).epochs[0];
        assert_eq!(inertial.orbit_3d_m, earth_fixed.orbit_3d_m);
        close(
            inertial.components.radial_m,
            earth_fixed.components.radial_m,
            1.0e-12,
            "radial",
        );
        close(inertial.components.radial_m, 3.0, 1.0e-6, "radial");
        // The offset is along the Earth-fixed track, 2e-7 rad of 26 560 003 m.
        close(earth_fixed.components.transverse_m, 5.312, 1.0e-3, "along");
        close(earth_fixed.components.normal_m, 0.0, 1.0e-6, "cross");
        let in_plane =
            |c: RtnComponents| (c.transverse_m * c.transverse_m + c.normal_m * c.normal_m).sqrt();
        close(
            in_plane(inertial.components),
            in_plane(earth_fixed.components),
            1.0e-9,
            "in-plane",
        );
        assert!(inertial.components.normal_m.abs() > 0.1);
        close(
            inertial.sisre_orbit_m,
            earth_fixed.sisre_orbit_m,
            1.0e-9,
            "SISRE",
        );
    }

    // Two predictions differ by the largest difference over the epochs both
    // cover, whichever is named first.
    #[test]
    fn continuity_is_the_largest_difference_over_the_overlap() {
        let prediction = |from: f64, to: f64, radial: f64, clock: f64| {
            Synthetic::new(move |_, t, _| {
                (from..=to).contains(&t).then(|| {
                    (
                        // The offset grows by 1 mm/s from `T0`.
                        circular(t, RADIUS_M + radial, radial * 1.0e-3, 0.3).0,
                        clock,
                    )
                })
            })
        };
        let earlier = prediction(T0 - 3_600.0, T0 + 1_800.0, 0.0, 0.0);
        let later = prediction(T0 + 600.0, T0 + 7_200.0, 2.0, 1.0e-8);
        let span = PredictionSpan::new(T0, T0 + 3_600.0, 300.0).expect("span");
        let options = unadjusted();
        let forward = prediction_continuity(&earlier, &later, &[gps(5)], &span, &options)
            .expect("continuity");
        assert_eq!(forward.epochs_j2000_s.len(), 13);
        let continuity = forward.per_satellite[0];
        assert_eq!(continuity.satellite, gps(5));
        assert_eq!(continuity.overlap_epochs, 5);
        assert_eq!(continuity.overlap_start_j2000_s, Some(T0 + 600.0));
        assert_eq!(continuity.overlap_end_j2000_s, Some(T0 + 1_800.0));
        // 2 m + 2 mm/s * 1800 s at the last shared epoch.
        close(
            continuity.orbit_3d_max_m.expect("orbit"),
            5.6,
            1.0e-7,
            "orbit",
        );
        close(
            continuity.clock_max_abs_m.expect("clock"),
            1.0e-8 * C_M_S,
            1.0e-12,
            "clock",
        );
        let orbit = continuity.line_of_sight_orbit.expect("visible");
        assert!(
            orbit.range_max_abs_m <= 5.6 + 1.0e-7 && orbit.range_max_abs_m > 5.59,
            "{orbit:?}"
        );
        // The range differences run from 0.97 * 3.2 m to 5.6 m, less 3.0 m of
        // clock.
        let stats = continuity.line_of_sight.expect("clocked");
        assert!(
            stats.range_max_abs_m < 5.6 - 2.99 && stats.range_max_abs_m > 5.59 - 3.0,
            "{stats:?}"
        );
        // 2 mm/s of radial rate, seen within 14 degrees of the nadir, and the
        // turning of the 5.6 m offset with the line of sight, below 2e-5 m/s.
        // The earlier prediction ends at the last shared epoch and the later
        // one starts at the first, so both are differenced one-sidedly there;
        // a one-sided difference in one source alone would add 0.035 m/s.
        assert!(
            stats.range_rate_max_abs_m_s < 2.02e-3 && stats.range_rate_max_abs_m_s > 1.99e-3,
            "{stats:?}"
        );

        // It equals the assessment of the later against the earlier.
        let assessed = assess_one(&later, &earlier, &span, &options);
        assert_eq!(continuity.line_of_sight, assessed.line_of_sight);
        assert_eq!(continuity.line_of_sight_orbit, assessed.line_of_sight_orbit);
        assert_eq!(
            continuity.orbit_3d_max_m,
            assessed.orbit_3d.map(|stats| stats.max_abs_m)
        );

        let backward = prediction_continuity(&later, &earlier, &[gps(5)], &span, &options)
            .expect("continuity")
            .per_satellite[0];
        assert_eq!(backward.overlap_epochs, 5);
        assert_eq!(backward.orbit_3d_max_m, continuity.orbit_3d_max_m);
        assert_eq!(backward.clock_max_abs_m, continuity.clock_max_abs_m);

        // No shared epoch: nothing to report.
        let apart = prediction(T0 + 5_000.0, T0 + 7_200.0, 2.0, 1.0e-8);
        let none = prediction_continuity(&earlier, &apart, &[gps(5)], &span, &options)
            .expect("continuity")
            .per_satellite[0];
        assert_eq!(none.overlap_epochs, 0);
        assert_eq!(none.overlap_start_j2000_s, None);
        assert_eq!(none.orbit_3d_max_m, None);
        assert_eq!(none.clock_max_abs_m, None);
        assert_eq!(none.line_of_sight, None);

        // Continuity reads no SISRE weights: a satellite the table has no row
        // for is compared, and assessed with caller-supplied weights.
        let sbas = GnssSatelliteId::new(GnssSystem::Sbas, 20).expect("valid satellite id");
        let low = prediction_continuity(&earlier, &later, &[sbas], &span, &options)
            .expect("continuity")
            .per_satellite[0];
        assert_eq!(low.overlap_epochs, 5);
        assert_eq!(
            assess_prediction(&later, &earlier, &[sbas], &span, &options),
            Err(PredictionQualityError::NoSisreWeights {
                satellite: sbas,
                regime: OrbitRegime::Meo,
            })
        );
        let mut fixed = options.clone();
        fixed.sisre_weights =
            SisreWeightSelection::Fixed(SisreWeights::new(0.98, 1.0 / 49.0).expect("weights"));
        let assessed = assess_prediction(&later, &earlier, &[sbas], &span, &fixed)
            .expect("assessment")
            .per_satellite
            .remove(0);
        assert!(matches!(
            prediction_continuity(&earlier, &later, &[sbas], &span, &fixed),
            Err(PredictionQualityError::InvalidInput {
                field: "sisre_weights",
                ..
            })
        ));
        assert_eq!(assessed.orbit_regime, None);
        assert_eq!(assessed.epochs.len(), 5);
    }

    #[test]
    fn spans_sample_from_the_start_and_end_at_the_end() {
        let span = PredictionSpan::new(100.0, 400.0, 100.0).expect("span");
        assert_eq!(span.epochs_j2000_s(), [100.0, 200.0, 300.0, 400.0]);
        assert_eq!(
            (span.start_j2000_s(), span.end_j2000_s(), span.step_s()),
            (100.0, 400.0, 100.0)
        );
        let span = PredictionSpan::new(100.0, 350.0, 100.0).expect("span");
        assert_eq!(span.epochs_j2000_s(), [100.0, 200.0, 300.0, 350.0]);
        assert_eq!(
            PredictionSpan::instant(T0).expect("span").epochs_j2000_s(),
            [T0]
        );

        let invalid = |start: f64, end: f64, step: f64, field: &'static str| {
            assert!(
                matches!(
                    PredictionSpan::new(start, end, step),
                    Err(PredictionQualityError::InvalidInput { field: found, .. }) if found == field
                ),
                "{start} {end} {step}"
            );
        };
        invalid(f64::NAN, 1.0, 1.0, "span.start_j2000_s");
        invalid(0.0, f64::INFINITY, 1.0, "span.end_j2000_s");
        invalid(0.0, 1.0, 0.0, "span.step_s");
        invalid(0.0, 1.0, -1.0, "span.step_s");
        invalid(0.0, 1.0, f64::NAN, "span.step_s");
        invalid(2.0, 1.0, 1.0, "span.start_j2000_s");
        // More than a million epochs.
        invalid(0.0, 1.0e6, 0.5, "span.step_s");
        // A step below the spacing of `f64` at the start.
        invalid(T0, T0 + 1.0e-6, 1.0e-8, "span.step_s");
        invalid(-f64::MAX, f64::MAX, 1.0, "span.step_s");
        let span = PredictionSpan::new(0.0, 999_997.0, 1.0).expect("span");
        assert_eq!(span.epochs_j2000_s().len(), 999_998);
    }

    // A span holds up to `MAX_SPAN_EPOCHS` epochs, its end included where the
    // steps fall short of it, and refuses one more.
    #[test]
    fn a_span_holds_up_to_max_span_epochs() {
        assert_eq!(MAX_SPAN_EPOCHS, 1_000_000);
        // Whole seconds from 0 through the end, then the end where it is not
        // a whole second.
        for (end, count) in [
            (999_998.0, 999_999),
            (999_998.5, 1_000_000),
            (999_999.0, 1_000_000),
        ] {
            let epochs = PredictionSpan::new(0.0, end, 1.0)
                .expect("span")
                .epochs_j2000_s();
            assert_eq!(epochs.len(), count, "{end}");
            assert_eq!(epochs[count - 1].to_bits(), end.to_bits(), "{end}");
        }
        for end in [999_999.5, 1_000_000.0, 1_000_000.5] {
            assert!(
                matches!(
                    PredictionSpan::new(0.0, end, 1.0),
                    Err(PredictionQualityError::InvalidInput {
                        field: "span.step_s",
                        ..
                    })
                ),
                "{end}"
            );
        }
    }

    // A span whose end is its start is that one epoch whatever the step: no
    // step fits in it. A step below the spacing of `f64` at the epoch, which
    // would round every later sum back onto it, forms no second epoch.
    #[test]
    fn a_span_of_one_instant_is_one_epoch_whatever_the_step() {
        // The spacing of `f64` at `T0` is 1.2e-7 s.
        for step in [1.0e-15, 1.0e-18, f64::MIN_POSITIVE, 1.0, 900.0, f64::MAX] {
            let span = PredictionSpan::new(T0, T0, step).expect("span");
            assert_eq!(span.epochs_j2000_s(), [T0], "step {step:e}");
            assert_eq!(span.step_s(), step);
        }
        // An instant so large that one second is below its spacing.
        for t in [1.0e300, -1.0e300, f64::MAX, -f64::MAX, 0.0] {
            let span = PredictionSpan::instant(t).expect("span");
            assert_eq!(span.epochs_j2000_s(), [t], "instant {t:e}");
        }
        // The half step of the rates rounds away at such an instant, which
        // the assessment refuses.
        assert!(matches!(
            assess_prediction(
                &truth(),
                &truth(),
                &[gps(5)],
                &PredictionSpan::instant(1.0e300).expect("span"),
                &unadjusted(),
            ),
            Err(PredictionQualityError::InvalidInput {
                field: "velocity_half_step_s",
                ..
            })
        ));
    }

    // The epochs of a span are those of the comparison window sampling, bit
    // for bit, and never more than `MAX_SPAN_EPOCHS`.
    #[test]
    fn span_epochs_are_the_window_sampling() {
        for (start, end, step) in [
            (100.0, 400.0, 100.0),
            (100.0, 350.0, 100.0),
            (-0.0, 1.0, 0.25),
            (-1.0e3, 1.0e3, 0.3),
            (T0, T0 + 1.0, 0.1),
            (T0, T0 + 86_400.0, 900.0),
            (T0, T0 + 86_399.0, 900.0),
            (0.0, 999_997.0, 1.0),
            (0.0, 999_998.5, 1.0),
            (0.0, 999_999.0, 1.0),
        ] {
            let span = PredictionSpan::new(start, end, step).expect("span");
            let epochs = span.epochs_j2000_s();
            let expected = sample_times((start, end), step);
            assert_eq!(
                epochs.iter().map(|t| t.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|t| t.to_bits()).collect::<Vec<_>>(),
                "{start} {end} {step}"
            );
            assert!(epochs.len() <= MAX_SPAN_EPOCHS);
            assert!(epochs.windows(2).all(|pair| pair[0] < pair[1]));
        }
        // The spacing of `f64` at `T0` is 2^-23 s. A span of 100 spacings
        // holds 101 values, so a shorter step repeats one of them, and the
        // walk ends at the first sum that does not advance.
        let spacing = libm::scalbn(1.0, -23);
        assert!(T0 + spacing > T0 && T0 + 0.4 * spacing == T0);
        for step in [0.4 * spacing, 0.9 * spacing, 1.0e-3 * spacing] {
            assert!(matches!(
                PredictionSpan::new(T0, T0 + 100.0 * spacing, step),
                Err(PredictionQualityError::InvalidInput {
                    field: "span.step_s",
                    ..
                })
            ));
        }
    }

    // Where `end - start` is beyond the largest `f64`, the span is still the
    // window sampling. The sum `start + step k` is past `end` once `step k`
    // is beyond the largest `f64`, so the walk stops there and the end
    // follows: a few finite epochs, which the assessment scores.
    #[test]
    fn a_span_wider_than_the_largest_f64_is_the_window_sampling() {
        for (start, end, step, count) in [
            (-1.0e308, 1.0e308, 1.0e308, 3),
            (-f64::MAX, f64::MAX, f64::MAX, 3),
            (-1.0e308, 1.0e308, 1.0e307, 19),
        ] {
            let label = format!("{start:e} {end:e} {step:e}");
            assert_eq!(end - start, f64::INFINITY, "{label}");
            let epochs = PredictionSpan::new(start, end, step)
                .expect("span")
                .epochs_j2000_s();
            let expected = sample_times((start, end), step);
            assert_eq!(epochs.len(), count, "{label}");
            assert_eq!(
                epochs.iter().map(|t| t.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|t| t.to_bits()).collect::<Vec<_>>(),
                "{label}"
            );
            assert!(epochs.windows(2).all(|pair| pair[0] < pair[1]), "{label}");
        }
        let span = PredictionSpan::new(-1.0e308, 1.0e308, 1.0e308).expect("span");
        assert_eq!(
            span.epochs_j2000_s()
                .iter()
                .map(|t| t.to_bits())
                .collect::<Vec<_>>(),
            [-1.0e308_f64, 0.0, 1.0e308].map(f64::to_bits)
        );
        // Every `t - h` and `t + h` at a half step of 1e307 s is finite and
        // apart from `t`, so a source that answers there is scored at all
        // three epochs. The velocity over such a step places the satellite in
        // no orbit regime, so the SISRE weights are fixed.
        let options = PredictionQualityOptions {
            velocity_half_step_s: 1.0e307,
            sisre_weights: SisreWeightSelection::Fixed(
                SisreWeights::new(0.98, 1.0 / 49.0).expect("weights"),
            ),
            ..unadjusted()
        };
        let score = assess_one(&truth(), &truth(), &span, &options);
        assert_eq!(score.coverage.epochs, 3);
        assert_eq!(score.coverage.scored, 3);
    }

    #[test]
    fn the_equal_area_grid_is_on_the_ellipsoid_at_cell_centres() {
        let grid = ReceiverGrid::equal_area(4, 6).expect("grid");
        assert_eq!(grid.receiver_count(), 24);
        let positions: Vec<[f64; 3]> = grid.positions_ecef_m().collect();
        for (index, &position) in positions.iter().enumerate() {
            let geodetic = rtklib_ecef2pos(position);
            let (band, sector) = (index / 6, index % 6);
            let sin_latitude = [-0.75, -0.25, 0.25, 0.75][band];
            let longitude_deg = [-150.0, -90.0, -30.0, 30.0, 90.0, 150.0][sector];
            close(
                libm::sin(geodetic.lat_rad),
                sin_latitude,
                1.0e-12,
                "latitude",
            );
            close(
                geodetic.lon_rad.to_degrees(),
                longitude_deg,
                1.0e-10,
                "longitude",
            );
            close(geodetic.height_m, 0.0, 1.0e-6, "height");
        }
        // The default grid is symmetric about the equator and the axis.
        let default = ReceiverGrid::default();
        assert_eq!(default.receiver_count(), 36 * 72);
        let sum = default.positions_ecef_m().fold([0.0; 3], |sum, p| {
            [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]]
        });
        assert!(sum.iter().all(|c| c.abs() < 1.0e-3), "{sum:?}");

        let listed = ReceiverGrid::from_ecef_m(positions.clone()).expect("grid");
        assert_eq!(listed, grid);

        let invalid = |grid: Result<ReceiverGrid, PredictionQualityError>, field: &'static str| {
            assert!(
                matches!(
                    grid,
                    Err(PredictionQualityError::InvalidInput { field: found, .. }) if found == field
                ),
                "{field}"
            );
        };
        invalid(ReceiverGrid::equal_area(0, 6), "grid.latitude_bands");
        invalid(ReceiverGrid::equal_area(4, 0), "grid.longitudes");
        invalid(
            ReceiverGrid::equal_area(1_001, 1_000),
            "grid.latitude_bands",
        );
        invalid(
            ReceiverGrid::equal_area(usize::MAX, 2),
            "grid.latitude_bands",
        );
        invalid(ReceiverGrid::from_ecef_m([]), "grid.positions_ecef_m");
        invalid(
            ReceiverGrid::from_ecef_m([[f64::NAN, 0.0, 0.0]]),
            "grid.position_ecef_m",
        );
        invalid(
            ReceiverGrid::from_ecef_m([[0.0, 0.0, 0.0]]),
            "grid.position_ecef_m",
        );
    }

    #[test]
    fn invalid_inputs_are_refused() {
        let span = PredictionSpan::instant(T0).expect("span");
        let run = |options: &PredictionQualityOptions, satellites: &[GnssSatelliteId]| {
            assess_prediction(&truth(), &truth(), satellites, &span, options)
        };
        let invalid = |edit: fn(&mut PredictionQualityOptions), field: &'static str| {
            let mut options = unadjusted();
            edit(&mut options);
            assert!(
                matches!(
                    run(&options, &[gps(5)]),
                    Err(PredictionQualityError::InvalidInput { field: found, .. }) if found == field
                ),
                "{field}"
            );
            assert!(prediction_continuity(&truth(), &truth(), &[gps(5)], &span, &options).is_err());
        };
        invalid(|o| o.velocity_half_step_s = 0.0, "velocity_half_step_s");
        invalid(
            |o| o.velocity_half_step_s = f64::NAN,
            "velocity_half_step_s",
        );
        invalid(|o| o.velocity_half_step_s = 1.0e-9, "velocity_half_step_s");
        // 1e-8 s is below the spacing of `f64` at `T0`.
        invalid(|o| o.velocity_half_step_s = 1.0e-8, "velocity_half_step_s");
        invalid(|o| o.elevation_mask_deg = 90.5, "elevation_mask_deg");
        invalid(|o| o.elevation_mask_deg = f64::NAN, "elevation_mask_deg");
        invalid(|o| o.chip_rate_hz = 0.0, "chip_rate_hz");
        invalid(|o| o.chip_rate_hz = f64::INFINITY, "chip_rate_hz");
        invalid(|o| o.carrier_hz = -1.0, "carrier_hz");
        assert!(matches!(
            run(&unadjusted(), &[gps(5), gps(6), gps(5)]),
            Err(PredictionQualityError::InvalidInput {
                field: "satellites",
                ..
            })
        ));
        // No satellite: an empty report.
        let report = run(&unadjusted(), &[]).expect("assessment");
        assert!(report.per_satellite.is_empty());
        assert_eq!(report.epochs_j2000_s, [T0]);

        // A mask of 90 degrees leaves no receiver of the grid.
        let mut options = unadjusted();
        options.elevation_mask_deg = 90.0;
        let score = &run(&options, &[gps(5)]).expect("assessment").per_satellite[0];
        assert_eq!(score.epochs[0].line_of_sight_orbit, None);
        assert_eq!(score.line_of_sight, None);
        assert_eq!(score.coverage.clocked, 1);
    }

    #[test]
    fn source_faults_are_typed_errors() {
        let span = PredictionSpan::instant(T0).expect("span");
        let satellite = gps(5);
        let assess = |predicted: &Synthetic, truth: &Synthetic| {
            assess_prediction(predicted, truth, &[satellite], &span, &unadjusted())
        };

        let mut other = truth();
        other.scale = Some(TimeScale::Utc);
        assert_eq!(
            assess(&other, &truth()),
            Err(PredictionQualityError::TimeScaleMismatch {
                predicted: TimeScale::Utc,
                truth: TimeScale::Gpst,
            })
        );
        // A source that declares no scale is read on the other's axis.
        other.scale = None;
        assert!(assess(&other, &truth()).is_ok());
        assert!(assess(&truth(), &other).is_ok());

        // A refusal at a neighbour instant is reported, not counted as a gap.
        let mut refusing = truth();
        refusing.refuses_at = Some(T0 + 0.5);
        assert_eq!(
            assess(&truth(), &refusing),
            Err(PredictionQualityError::SourceRefused {
                product: ComparedSource::Truth,
                satellite,
                epoch_index: 0,
                error: Error::EpochOutOfRange,
            })
        );
        assert_eq!(
            assess(&refusing, &truth()),
            Err(PredictionQualityError::SourceRefused {
                product: ComparedSource::Predicted,
                satellite,
                epoch_index: 0,
                error: Error::EpochOutOfRange,
            })
        );

        let non_finite = Synthetic::new(|_, t, _| {
            let clock = if t > T0 { f64::NAN } else { 0.0 };
            Some((circular(t, RADIUS_M, 0.0, 0.3).0, clock))
        });
        assert_eq!(
            assess(&non_finite, &truth()),
            Err(PredictionQualityError::NonFiniteState {
                product: ComparedSource::Predicted,
                satellite,
                epoch_index: 0,
            })
        );
        let infinite = Synthetic::new(|_, _, _| Some(([f64::INFINITY, 0.0, 0.0], 0.0)));
        assert_eq!(
            assess(&truth(), &infinite),
            Err(PredictionQualityError::NonFiniteState {
                product: ComparedSource::Truth,
                satellite,
                epoch_index: 0,
            })
        );

        // A truth state moving along the Earth's axis has no orbit normal on
        // either frame.
        let axial = Synthetic::new(|_, t, _| Some(([0.0, 0.0, RADIUS_M + 10.0 * (t - T0)], 0.0)));
        for triad in [TriadVelocity::Inertial, TriadVelocity::EarthFixed] {
            let mut options = unadjusted();
            options.triad = triad;
            assert_eq!(
                assess_prediction(&truth(), &axial, &[satellite], &span, &options),
                Err(PredictionQualityError::DegenerateTruthState {
                    satellite,
                    epoch_index: 0,
                })
            );
        }

        // A truth state at rest in the Earth-fixed frame is on a circular
        // geosynchronous-rate orbit at the wrong radius: bound, above the
        // Earth, and a GPS satellite has a row for it only as MEO.
        let slow = Synthetic::new(|_, _, _| Some(([5.0e7, 0.0, 0.0], 0.0)));
        assert!(matches!(
            assess(&slow, &slow),
            Err(PredictionQualityError::NoSisreWeights { .. })
                | Err(PredictionQualityError::UndeterminedOrbitRegime { .. })
                | Err(PredictionQualityError::DegenerateTruthState { .. })
        ));

        // A predicted position at a receiver has no line of sight from it,
        // so no range rate: the receiver under the truth position, on a grid
        // of that receiver alone.
        let below = circular(T0, 6_400_000.0, 0.0, 0.3).0;
        let landed = Synthetic::new(move |_, _, _| Some((below, 0.0)));
        let mut options = unadjusted();
        options.grid = ReceiverGrid::from_ecef_m([below]).expect("grid");
        assert_eq!(
            assess_prediction(&landed, &truth(), &[satellite], &span, &options),
            Err(PredictionQualityError::NonFiniteResult { satellite })
        );
    }

    /// `position` times `2^exponent`, which is exact.
    fn scaled_up(position: [f64; 3], exponent: i32) -> [f64; 3] {
        position.map(|c| libm::scalbn(c, exponent))
    }

    // Orbits 2^996 (6.7e299) times the size of a GPS orbit. Every difference,
    // rate and statistic is below the largest `f64` and is returned, though
    // the usual arithmetic passes it on the way: the velocity is 1.3e303 m/s,
    // so the product `v u` of the Earth-rotation term of the range rate is
    // 8e309, and a range-rate error of 6.7e299 m/s times the L1 frequency is
    // 1e309.
    //
    // Expected values: the scaling is by a power of two, so the same states
    // in units of 2^996 m are the ordinary analytic states exactly, and
    // `expected_errors` forms the errors in that unit with nothing beyond the
    // size of a GPS orbit.
    //
    // Range: each range rounds in its three squares, their two sums, the root
    // and the sum with the Earth-rotation term, within two units in the last
    // place of 2.7e7 units (7.5e-9), so the difference of two is within 2e-8
    // units. Range rate: the bound of
    // `grid_statistics_match_the_analytic_geometry`, 5e-8 units/s; the radial
    // rate here is 1 unit/s, whose truncation in the differenced velocity,
    // `h^2 / 6` of `3 rho_dot omega^2`, is 7e-10 units/s, and the scaled
    // arithmetic of the rate rounds by 7.1 EPSILON of 1.9e3 units/s, 3e-12.
    #[test]
    fn statistics_below_the_largest_f64_are_returned() {
        const EXPONENT: i32 = 996;
        let (radial, radial_rate, phase) = (2.0, 1.0, 1.0e-7);
        let truth = Synthetic::new(|_, t, _| {
            Some((scaled_up(circular(t, RADIUS_M, 0.0, 0.3).0, EXPONENT), 0.0))
        });
        let predicted = Synthetic::new(move |_, t, _| {
            Some((
                scaled_up(
                    circular(t, RADIUS_M + radial, radial_rate, 0.3 + phase).0,
                    EXPONENT,
                ),
                0.0,
            ))
        });
        let mut options = unadjusted();
        // A state of this size is no bound orbit and has no orbit regime to
        // look weights up by.
        let span = PredictionSpan::instant(T0).expect("span");
        assert_eq!(
            assess_prediction(&predicted, &truth, &[gps(5)], &span, &options),
            Err(PredictionQualityError::UndeterminedOrbitRegime { satellite: gps(5) })
        );
        options.sisre_weights =
            SisreWeightSelection::Fixed(SisreWeights::new(0.98, 1.0 / 49.0).expect("weights"));
        let in_units = |value: f64| libm::scalbn(value, -EXPONENT);
        for mask_deg in [0.0, 10.0] {
            options.elevation_mask_deg = mask_deg;
            let score = assess_one(&predicted, &truth, &span, &options);
            let epoch = score.epochs[0];
            let (ranges, rates) = expected_errors(
                &options.grid,
                mask_deg * (core::f64::consts::PI / 180.0),
                circular(T0, RADIUS_M, 0.0, 0.3),
                circular(T0, RADIUS_M + radial, radial_rate, 0.3 + phase),
                EXPONENT,
            );
            for stats in [
                epoch.line_of_sight_orbit.expect("visible"),
                epoch.line_of_sight.expect("clocked"),
                score.line_of_sight.expect("span"),
            ] {
                assert_eq!(stats.count, ranges.len(), "mask {mask_deg}");
                assert!(stats.count > 500);
                close(
                    in_units(stats.range_max_abs_m),
                    plain_max(&ranges),
                    2.0e-8,
                    "range",
                );
                close(
                    in_units(stats.range_rms_m),
                    plain_rms(&ranges),
                    2.0e-8,
                    "range RMS",
                );
                close(
                    in_units(stats.range_rate_max_abs_m_s),
                    plain_max(&rates),
                    5.0e-8,
                    "rate",
                );
                close(
                    in_units(stats.range_rate_rms_m_s),
                    plain_rms(&rates),
                    5.0e-8,
                    "rate RMS",
                );
                // The errors are far above the bounds: 2 units of range and
                // 1 unit/s of rate.
                assert!(in_units(stats.range_max_abs_m) > 1.9);
                assert!(in_units(stats.range_rate_max_abs_m_s) > 0.9);

                // The code phase and the Doppler of those statistics, the
                // Doppler as `range_rate_to_doppler` forms it where the
                // product with the frequency is beyond the largest `f64`.
                assert!(!(stats.range_rate_max_abs_m_s * F_L1_HZ).is_finite());
                for (rate_m_s, hertz) in [
                    (stats.range_rate_max_abs_m_s, stats.doppler_max_abs_hz),
                    (stats.range_rate_rms_m_s, stats.doppler_rms_hz),
                ] {
                    let doppler = range_rate_to_doppler(-rate_m_s, F_L1_HZ).expect("Doppler");
                    assert_eq!(hertz.to_bits(), doppler.to_bits());
                }
                for (range_m, chips) in [
                    (stats.range_max_abs_m, stats.code_phase_max_abs_chips),
                    (stats.range_rms_m, stats.code_phase_rms_chips),
                ] {
                    assert_eq!(
                        chips.to_bits(),
                        (range_m * CA_CHIP_RATE_HZ / C_M_S).to_bits()
                    );
                }
            }

            // The orbit differences: 2 units of radius, and 1e-7 rad of
            // 26 560 002 units along the track.
            close(in_units(epoch.components.radial_m), 2.0, 1.0e-6, "radial");
            close(in_units(epoch.orbit_3d_m), 3.3248, 1.0e-3, "orbit");
            assert_eq!(epoch.clock_m, Some(0.0));
            assert_eq!(epoch.clock_rate_m_s, Some(0.0));
            close(
                in_units(epoch.sisre_orbit_m),
                (0.98_f64 * 0.98 * 4.0 + 2.656 * 2.656 / 49.0).sqrt(),
                1.0e-3,
                "SISRE",
            );
            assert_eq!(epoch.sisre_m, Some(epoch.sisre_orbit_m));
        }
    }

    // A difference larger than the largest `f64` is refused: orbits 2^999
    // times the size of a GPS orbit on opposite sides of the Earth are 2.8e308
    // m apart. Half that size, 1.4e308 m apart, they are assessed.
    #[test]
    fn a_difference_beyond_the_largest_f64_is_refused() {
        let satellite = gps(5);
        let span = PredictionSpan::instant(T0).expect("span");
        let side = |sign: f64, exponent: i32| {
            Synthetic::new(move |_, t, _| {
                Some((
                    scaled_up(circular(t, sign * RADIUS_M, 0.0, 0.3).0, exponent),
                    0.0,
                ))
            })
        };
        let mut options = unadjusted();
        options.sisre_weights =
            SisreWeightSelection::Fixed(SisreWeights::new(0.98, 1.0 / 49.0).expect("weights"));
        for triad in [TriadVelocity::Inertial, TriadVelocity::EarthFixed] {
            options.triad = triad;
            assert_eq!(
                assess_prediction(
                    &side(1.0, 999),
                    &side(-1.0, 999),
                    &[satellite],
                    &span,
                    &options
                ),
                Err(PredictionQualityError::NonFiniteResult { satellite }),
                "{triad:?}"
            );
            let score = assess_one(&side(1.0, 998), &side(-1.0, 998), &span, &options);
            let epoch = score.epochs[0];
            // Twice the orbit radius, along the truth position reversed. The
            // three components of a position, the length and the projection
            // each round.
            let apart = libm::scalbn(2.0 * RADIUS_M, 998);
            close(epoch.orbit_3d_m, apart, 8.0 * f64::EPSILON * apart, "orbit");
            close(
                epoch.components.radial_m,
                -apart,
                8.0 * f64::EPSILON * apart,
                "radial",
            );
            let stats = epoch.line_of_sight.expect("clocked");
            assert!(stats_are_finite(&stats), "{stats:?}");
            // The two ranges of a receiver differ by the Earth-rotation term
            // of each, `omega_e |r| |u| / c` at most.
            let rotation = OMEGA_E_DOT_RAD_S / C_M_S * 6.4e6 * apart;
            assert!(
                stats.range_max_abs_m <= rotation && stats.range_max_abs_m > 0.5 * rotation,
                "{stats:?}"
            );
        }
    }
}
