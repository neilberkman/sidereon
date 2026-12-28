//! Sample-backed precise-ephemeris source.
//!
//! Samples carry ECEF positions in metres and optional clocks in seconds.
//! [`PreciseEphemerisSamples::from_samples`] uses the same product epoch axis,
//! metre-valued Neville orbit interpolation and linear clocks as parsed SP3.
//! Extracted samples reproduce positions and clocks when they include the
//! relevant product epochs and records. They omit clock-only records and
//! epochs without positions. Accuracy requires the corresponding sidecars.
//!
//! [`PreciseEphemerisSamples::from_cubic_clock_samples`] uses orbit nodes
//! at the epochs of the samples and cubic clock splines, as do the mapped stores
//! written from it.

use std::collections::BTreeMap;

use crate::astro::frames::orientation::EarthOrientation;
use crate::astro::frames::transforms::FrameTransformError;
use crate::astro::state::CartesianState;
use crate::astro::time::civil::j2000_seconds_from_split;
use crate::astro::time::model::{Instant, TimeScale};
use crate::constants::{KM_TO_M, US_TO_S};
use crate::id::GnssSatelliteId;
use crate::observables::{ObservableEphemerisSource, ObservableState, ObservablesError};
use crate::sp3::interp::{instant_to_j2000_seconds, PreciseSatSeries, Sp3InterpolationOptions};
use crate::sp3::sample_axis::SampleAxis;
use crate::sp3::{PreciseEphemerisInterpolant, Sp3, Sp3AccuracyValue, Sp3State};
use crate::Result;

/// One precise-ephemeris sample: a satellite's ECEF position (and optional
/// clock) at one epoch, in SI units.
///
/// This is the canonical serialization-independent IR element. `position_ecef_m`
/// is the ITRF/IGS ECEF position in meters; `clock_s` is the satellite clock
/// offset in seconds, `None` when the source carried no clock estimate.
///
/// `clock_event` mirrors the SP3 `E` clock-event flag: when `true` this epoch
/// marks a clock discontinuity, and the interpolator splits the clock arc there
/// (it never interpolates a clock across a reset). The common case carries no
/// event; use [`PreciseEphemerisSample::new`] for it and set the field directly
/// when reconstructing a flagged epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreciseEphemerisSample {
    /// The satellite this sample describes.
    pub sat: GnssSatelliteId,
    /// The sample epoch, tagged with its time scale. A split Julian date keeps
    /// the time of day in its fraction: one with the time of day in the whole
    /// part is rounded by up to 20 microseconds in this century.
    pub epoch: Instant,
    /// Satellite position in the ITRF/IGS ECEF frame, meters.
    pub position_ecef_m: [f64; 3],
    /// Satellite clock offset in seconds (`None` when no clock estimate exists).
    pub clock_s: Option<f64>,
    /// Whether this epoch carries the SP3 `E` clock-event flag: `true` splits
    /// the clock interpolation arc here (a clock reset takes effect at this
    /// epoch), matching [`super::Sp3Flags::clock_event`]. Defaults to `false`.
    pub clock_event: bool,
}

/// Accuracy metadata paired with one [`PreciseEphemerisSample`].
///
/// This sidecar keeps existing sample constructors source-compatible. Position
/// variances are aligned with position nodes; clock variance is used only when
/// the paired sample carries a clock. User-created samples without a sidecar
/// have unknown accuracy.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PreciseEphemerisAccuracySample {
    /// Satellite and epoch identity paired with the corresponding sample.
    pub sat: GnssSatelliteId,
    /// Epoch identity paired with the corresponding sample.
    pub epoch: Instant,
    /// ECEF position variances in square meters, one per axis.
    pub position_variance_m2: [Sp3AccuracyValue; 3],
    /// Clock variance in square meters, unknown when unavailable.
    pub clock_variance_m2: Sp3AccuracyValue,
}

impl PreciseEphemerisAccuracySample {
    /// Pair explicit variance outcomes with one sample identity.
    pub fn new(
        sat: GnssSatelliteId,
        epoch: Instant,
        position_variance_m2: [Sp3AccuracyValue; 3],
        clock_variance_m2: Sp3AccuracyValue,
    ) -> Self {
        Self {
            sat,
            epoch,
            position_variance_m2,
            clock_variance_m2,
        }
    }
}

impl PreciseEphemerisSample {
    /// Build a sample with no clock-event flag (the common, no-reset case).
    ///
    /// `clock_event` defaults to `false`. For an epoch that carries an SP3 `E`
    /// clock reset, construct with this and then set `clock_event = true`.
    pub fn new(
        sat: GnssSatelliteId,
        epoch: Instant,
        position_ecef_m: [f64; 3],
        clock_s: Option<f64>,
    ) -> Self {
        Self {
            sat,
            epoch,
            position_ecef_m,
            clock_s,
            clock_event: false,
        }
    }
}

/// One precise-ephemeris state sample with ECEF position and velocity.
///
/// This is the state-bearing companion to [`PreciseEphemerisSample`]. It is
/// emitted only when a source carries a real SP3 velocity record. Positions are
/// ITRF/IGS ECEF meters and velocities are ITRF/IGS ECEF meters per second.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreciseEphemerisStateSample {
    /// The satellite this sample describes.
    pub sat: GnssSatelliteId,
    /// The sample epoch, tagged with its time scale.
    pub epoch: Instant,
    /// Satellite position in the ITRF/IGS ECEF frame, meters.
    pub position_ecef_m: [f64; 3],
    /// Satellite velocity in the ITRF/IGS ECEF frame, meters per second.
    pub velocity_ecef_m_s: [f64; 3],
    /// Satellite clock offset in seconds (`None` when no clock estimate exists).
    pub clock_s: Option<f64>,
    /// Satellite clock-rate in seconds per second, when supplied by the source.
    pub clock_rate_s_s: Option<f64>,
    /// Whether this epoch carries the SP3 `E` clock-event flag.
    pub clock_event: bool,
}

impl PreciseEphemerisStateSample {
    /// Build a state sample with no clock-event flag.
    pub fn new(
        sat: GnssSatelliteId,
        epoch: Instant,
        position_ecef_m: [f64; 3],
        velocity_ecef_m_s: [f64; 3],
        clock_s: Option<f64>,
        clock_rate_s_s: Option<f64>,
    ) -> Self {
        Self {
            sat,
            epoch,
            position_ecef_m,
            velocity_ecef_m_s,
            clock_s,
            clock_rate_s_s,
            clock_event: false,
        }
    }
}

/// Convert one SP3 ECEF state sample into the propagator's inertial state.
///
/// The supplied [`EarthOrientation`] is the single evaluated frame state for the
/// sample epoch. The velocity uses the full rotating-frame transport
/// `v_gcrf = R^T (v_itrf + omega_itrf x r_itrf)`. The state's epoch is the TDB
/// of the orientation's resolved time scales, seconds past J2000, as every
/// propagated state's is; the sample's own time scale (GPS time for most SP3
/// products) is converted, not relabelled.
pub fn sp3_ecef_state_to_eci(
    sample: &PreciseEphemerisStateSample,
    orientation: &EarthOrientation,
) -> core::result::Result<CartesianState, FrameTransformError> {
    validate_state_sample(sample)?;
    let sample_j2000_s = instant_to_j2000_seconds(&sample.epoch)
        .ok_or_else(|| frame_error("epoch", "must be a split Julian date"))?;
    if !sample_j2000_s.is_finite() {
        return Err(frame_error("epoch", "J2000 seconds must be finite"));
    }
    let scales = orientation.time_scales();
    let epoch_j2000_s = j2000_seconds_from_split(scales.jd_whole, scales.tdb_fraction);
    if !epoch_j2000_s.is_finite() {
        return Err(frame_error(
            "orientation",
            "TDB J2000 seconds must be finite",
        ));
    }
    let position_itrf_km = [
        sample.position_ecef_m[0] / KM_TO_M,
        sample.position_ecef_m[1] / KM_TO_M,
        sample.position_ecef_m[2] / KM_TO_M,
    ];
    let velocity_itrf_km_s = [
        sample.velocity_ecef_m_s[0] / KM_TO_M,
        sample.velocity_ecef_m_s[1] / KM_TO_M,
        sample.velocity_ecef_m_s[2] / KM_TO_M,
    ];
    let (position_gcrf_km, velocity_gcrf_km_s) =
        orientation.itrf_to_gcrf_state_km(position_itrf_km, velocity_itrf_km_s)?;
    Ok(CartesianState::new(
        epoch_j2000_s,
        position_gcrf_km,
        velocity_gcrf_km_s,
    ))
}

/// Validation failure building a [`PreciseEphemerisSamples`] source.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreciseSamplesError {
    /// No samples were supplied.
    Empty,
    /// A satellite has only a single sample; interpolation needs at least two.
    SingleSampleSatellite(GnssSatelliteId),
    /// A satellite's sample epochs are not strictly increasing in time.
    NonMonotonicEpochs(GnssSatelliteId),
    /// Samples carry more than one time scale; a source is a single time axis.
    MixedTimeScales,
    /// A sample epoch cannot be expressed as seconds since J2000.
    EpochNotRepresentable(GnssSatelliteId),
    /// A sample position or clock value was not finite.
    NonFiniteSample(GnssSatelliteId),
    /// Accuracy sidecars do not have one matching identity per sample.
    AccuracySamplesMismatch,
    /// A known accuracy variance is negative or non-finite.
    InvalidAccuracyValue(GnssSatelliteId),
}

impl core::fmt::Display for PreciseSamplesError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Empty => write!(f, "no precise-ephemeris samples supplied"),
            Self::SingleSampleSatellite(sat) => {
                write!(f, "satellite {sat} has a single sample; need at least two")
            }
            Self::NonMonotonicEpochs(sat) => {
                write!(
                    f,
                    "satellite {sat} sample epochs are not strictly increasing"
                )
            }
            Self::MixedTimeScales => write!(f, "samples carry more than one time scale"),
            Self::EpochNotRepresentable(sat) => {
                write!(
                    f,
                    "satellite {sat} sample epoch is not representable as J2000 seconds"
                )
            }
            Self::NonFiniteSample(sat) => write!(f, "satellite {sat} has a non-finite sample"),
            Self::AccuracySamplesMismatch => {
                write!(
                    f,
                    "accuracy sidecars do not match the precise-ephemeris samples"
                )
            }
            Self::InvalidAccuracyValue(sat) => {
                write!(
                    f,
                    "satellite {sat} has a negative or non-finite accuracy variance"
                )
            }
        }
    }
}

impl std::error::Error for PreciseSamplesError {}

/// A precise-ephemeris source built from samples rather than parsed text.
///
/// Implements [`crate::observables::ObservableEphemerisSource`].
#[derive(Debug, Clone, PartialEq)]
pub struct PreciseEphemerisSamples {
    interpolant: PreciseEphemerisInterpolant,
}

impl PreciseEphemerisSamples {
    /// Build a source from an iterator of samples.
    ///
    /// Samples are grouped by satellite, keeping their supplied order. Each
    /// satellite's series must be strictly increasing in epoch. At least one
    /// satellite must carry two or more samples. Single-record satellites
    /// contribute to the shared epoch axis and have insufficient orbit data
    /// for queries of their own. All samples must share one time scale.
    /// Positions and clocks follow the parsed SP3 interpolation rules.
    /// Between nodes, a linear clock estimate requires clocks at both ends of
    /// the selected interval and no clock event at the later node.
    ///
    /// At the ends of the shared epoch series, a complete product stencil
    /// supports up to 900 s of extrapolation. If the stencil lacks a satellite's
    /// orbit nodes or a non-default gap policy selects its own arc, extrapolation
    /// from that arc is limited to one nominal spacing.
    pub fn from_samples(
        samples: impl IntoIterator<Item = PreciseEphemerisSample>,
    ) -> core::result::Result<Self, PreciseSamplesError> {
        let interpolant = PreciseEphemerisInterpolant::from_product_samples(
            samples.into_iter().map(|sample| (sample, None)),
            true,
        )?;
        Ok(Self { interpolant })
    }

    /// Build a source with per-arc cubic clock splines.
    ///
    /// Orbit and clock nodes are at the epochs of the samples, held as `f64`
    /// seconds since J2000: a whole second exactly, a fractional one to 0.06
    /// microseconds in this decade. An epoch within twice the spacing of these
    /// numbers of a whole second is on it. Each satellite's nodes must be
    /// strictly increasing.
    pub fn from_cubic_clock_samples(
        samples: impl IntoIterator<Item = PreciseEphemerisSample>,
    ) -> core::result::Result<Self, PreciseSamplesError> {
        let (axis, time_scale, nodes) = Self::cubic_clock_series(samples)?;
        let interpolant = PreciseEphemerisInterpolant::from_cubic_series(axis, time_scale, nodes);
        Ok(Self { interpolant })
    }

    fn cubic_clock_series(
        samples: impl IntoIterator<Item = PreciseEphemerisSample>,
    ) -> core::result::Result<
        (
            SampleAxis,
            TimeScale,
            BTreeMap<GnssSatelliteId, PreciseSatSeries>,
        ),
        PreciseSamplesError,
    > {
        let samples: Vec<_> = samples.into_iter().collect();
        let axis = SampleAxis::starting_at_first(
            samples
                .first()
                .ok_or(PreciseSamplesError::Empty)?
                .epoch
                .scale,
            samples.iter().map(|sample| sample.epoch),
        );
        let mut time_scale: Option<TimeScale> = None;
        let mut grouped: BTreeMap<GnssSatelliteId, PreciseSatSeries> = BTreeMap::new();

        for sample in samples {
            match time_scale {
                None => time_scale = Some(sample.epoch.scale),
                Some(scale) if scale == sample.epoch.scale => {}
                Some(_) => return Err(PreciseSamplesError::MixedTimeScales),
            }

            if !sample.position_ecef_m.iter().all(|c| c.is_finite())
                || sample.clock_s.is_some_and(|c| !c.is_finite())
            {
                return Err(PreciseSamplesError::NonFiniteSample(sample.sat));
            }

            // A finite `Instant` can still map to a non-finite J2000
            // second (an extreme Julian date overflowing the difference), which
            // would poison the node axis and slip past the `w[1] <= w[0]`
            // monotonicity check (NaN comparisons are false); reject it as
            // unrepresentable.
            let seconds = instant_to_j2000_seconds(&sample.epoch)
                .ok_or(PreciseSamplesError::EpochNotRepresentable(sample.sat))?;
            if !seconds.is_finite() {
                return Err(PreciseSamplesError::EpochNotRepresentable(sample.sat));
            }
            let xi = axis
                .node(&sample.epoch)
                .ok_or(PreciseSamplesError::EpochNotRepresentable(sample.sat))?;

            let series = grouped
                .entry(sample.sat)
                .or_insert_with(PreciseSatSeries::new);
            series.x.push(xi);
            series.positions_m.push(sample.position_ecef_m);
            series
                .position_variance_m2
                .push([Sp3AccuracyValue::Unknown; 3]);
            if let Some(clock_s) = sample.clock_s {
                // A finite `clock_s` can still overflow to a non-finite value in
                // native microseconds (`clock_s / US_TO_S`); the shared clock
                // interpolator returns that value unvalidated, so reject it here
                // rather than emit `Some(inf)`/`Some(NaN)` downstream.
                let clock_us = clock_s / US_TO_S;
                if !clock_us.is_finite() {
                    return Err(PreciseSamplesError::NonFiniteSample(sample.sat));
                }
                // Carry the clock-event flag onto the node so the shared
                // interpolator splits the clock arc at an `E` reset exactly as
                // the SP3 path does (see `interp::interpolate_clock`).
                series.clk.push((xi, clock_us, sample.clock_event));
                series.clock_variance_m2.push(Sp3AccuracyValue::Unknown);
            }
        }

        let time_scale = time_scale.ok_or(PreciseSamplesError::Empty)?;
        for (&sat, series) in &grouped {
            if series.x.len() < 2 {
                return Err(PreciseSamplesError::SingleSampleSatellite(sat));
            }
            if series.x.windows(2).any(|w| w[1] <= w[0]) {
                return Err(PreciseSamplesError::NonMonotonicEpochs(sat));
            }
        }

        Ok((axis, time_scale, grouped))
    }

    /// Build a source from samples and identity-aligned accuracy sidecars.
    ///
    /// The sidecar sequence must have the same length and `(sat, epoch)` order
    /// as `samples`. Positions and clocks follow [`Self::from_samples`].
    pub fn from_samples_with_accuracy(
        samples: impl IntoIterator<Item = PreciseEphemerisSample>,
        accuracy: impl IntoIterator<Item = PreciseEphemerisAccuracySample>,
    ) -> core::result::Result<Self, PreciseSamplesError> {
        let (samples, accuracy) = validate_accuracy_samples(samples, accuracy)?;
        let interpolant = PreciseEphemerisInterpolant::from_product_samples(
            samples.into_iter().zip(accuracy.into_iter().map(Some)),
            true,
        )?;
        Ok(Self { interpolant })
    }

    /// Build a source with cubic clocks and identity-aligned accuracy sidecars.
    pub fn from_cubic_clock_samples_with_accuracy(
        samples: impl IntoIterator<Item = PreciseEphemerisSample>,
        accuracy: impl IntoIterator<Item = PreciseEphemerisAccuracySample>,
    ) -> core::result::Result<Self, PreciseSamplesError> {
        let (samples, accuracy) = validate_accuracy_samples(samples, accuracy)?;
        let (axis, time_scale, mut nodes) = Self::cubic_clock_series(samples.iter().copied())?;
        let mut position_indices = BTreeMap::<GnssSatelliteId, usize>::new();
        let mut clock_indices = BTreeMap::<GnssSatelliteId, usize>::new();
        for (sample, sidecar) in samples.iter().zip(accuracy) {
            let series = nodes
                .get_mut(&sample.sat)
                .ok_or(PreciseSamplesError::AccuracySamplesMismatch)?;
            let position_index = position_indices.entry(sample.sat).or_default();
            series.position_variance_m2[*position_index] = sidecar.position_variance_m2;
            *position_index += 1;
            if sample.clock_s.is_some() {
                let clock_index = clock_indices.entry(sample.sat).or_default();
                series.clock_variance_m2[*clock_index] = sidecar.clock_variance_m2;
                *clock_index += 1;
            }
        }
        let interpolant = PreciseEphemerisInterpolant::from_cubic_series(axis, time_scale, nodes);
        Ok(Self { interpolant })
    }

    /// The time scale every sample epoch is expressed in.
    pub fn time_scale(&self) -> TimeScale {
        self.interpolant.time_scale()
    }

    /// The interpretation policy this source reads its node series with.
    pub fn interpolation_options(&self) -> Sp3InterpolationOptions {
        self.interpolant.interpolation_options()
    }

    /// Return the source with a different interpretation policy.
    #[must_use]
    pub fn with_interpolation_options(mut self, options: Sp3InterpolationOptions) -> Self {
        self.interpolant = self.interpolant.with_interpolation_options(options);
        self
    }

    /// The satellites this source can interpolate, in ascending order.
    pub fn satellites(&self) -> impl Iterator<Item = GnssSatelliteId> + '_ {
        self.interpolant.satellites()
    }

    pub(super) fn interpolant(&self) -> &PreciseEphemerisInterpolant {
        &self.interpolant
    }

    pub(super) fn into_interpolant(self) -> PreciseEphemerisInterpolant {
        self.interpolant
    }

    /// Interpolate the state of `sat` at an arbitrary J2000-second epoch.
    ///
    /// Errors follow the same categories as
    /// [`Sp3::position_at_j2000_seconds`]: [`crate::Error::UnknownSatellite`] for
    /// a satellite with no nodes, [`crate::Error::EpochOutOfRange`] for an
    /// out-of-coverage query, [`crate::Error::InvalidInput`] for a non-finite query.
    /// An epoch outside the samples of `sat` is refused unless
    /// [`Sp3InterpolationOptions::with_extrapolate`] states extrapolation.
    pub fn position_at_j2000_seconds(&self, sat: GnssSatelliteId, query: f64) -> Result<Sp3State> {
        self.interpolant.position_at_j2000_seconds(sat, query)
    }

    /// [`Self::position_at_j2000_seconds`], extrapolating in any case, for the solves.
    pub(crate) fn state_at_j2000_seconds(
        &self,
        sat: GnssSatelliteId,
        query: f64,
    ) -> Result<Sp3State> {
        self.interpolant.state_at_j2000_seconds(sat, query)
    }

    /// Position of `sat` 1 ms after `t_j2000_s`, the second position RTKLIB `peph2pos`
    /// interpolates to form the satellite velocity.
    pub(crate) fn position_after_ephpos_step(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<[f64; 3]> {
        self.interpolant.position_after_ephpos_step(sat, t_j2000_s)
    }

    /// Interpolate the state of `sat` at an arbitrary [`Instant`].
    ///
    /// The query instant must be tagged with the same time scale as the samples.
    pub fn position(&self, sat: GnssSatelliteId, epoch: Instant) -> Result<Sp3State> {
        self.interpolant.position(sat, epoch)
    }
}

fn validate_accuracy_samples(
    samples: impl IntoIterator<Item = PreciseEphemerisSample>,
    accuracy: impl IntoIterator<Item = PreciseEphemerisAccuracySample>,
) -> core::result::Result<
    (
        Vec<PreciseEphemerisSample>,
        Vec<PreciseEphemerisAccuracySample>,
    ),
    PreciseSamplesError,
> {
    let samples: Vec<_> = samples.into_iter().collect();
    let accuracy: Vec<_> = accuracy.into_iter().collect();
    if samples.len() != accuracy.len()
        || samples
            .iter()
            .zip(&accuracy)
            .any(|(sample, sidecar)| sample.sat != sidecar.sat || sample.epoch != sidecar.epoch)
    {
        return Err(PreciseSamplesError::AccuracySamplesMismatch);
    }
    for sidecar in &accuracy {
        if sidecar
                .position_variance_m2
                .iter()
                .chain(std::iter::once(&sidecar.clock_variance_m2))
                .any(|value| matches!(value, Sp3AccuracyValue::Known(value) if !value.is_finite() || *value < 0.0))
            {
                return Err(PreciseSamplesError::InvalidAccuracyValue(sidecar.sat));
            }
    }

    Ok((samples, accuracy))
}

impl ObservableEphemerisSource for PreciseEphemerisSamples {
    fn observable_time_scale(&self) -> Option<crate::astro::time::TimeScale> {
        Some(self.time_scale())
    }

    fn extrapolates_at_j2000_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> bool {
        self.interpolant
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
    ) -> crate::spp::ClockRelativity {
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
        self.interpolant
            .velocity_selected_at_epoch_query(sat, epoch, selection_j2000_s)
    }
}

impl Sp3 {
    /// Extract this product as precise-ephemeris samples, in SI units, one per
    /// real position record in ascending epoch order.
    ///
    /// [`PreciseEphemerisSamples::from_samples`] reproduces positions, clocks
    /// and predicted ranges when these samples include the contributing product
    /// epochs and satellite records. Supply the same interpolation options as
    /// the product for a custom gap policy. Clock-only records, records with
    /// text position sentinels, and epochs without position samples are omitted.
    /// These omissions can affect the clock interval, orbit stencil or scalar
    /// epoch lookup. To retain that information, use
    /// [`super::PreciseEphemerisInterpolant::from_sp3`] or
    /// [`Sp3::precise_interpolant_store_bytes`]. The variances used in positioning
    /// are available from [`Self::precise_ephemeris_positioning_accuracy_samples`].
    pub fn precise_ephemeris_samples(&self) -> Vec<PreciseEphemerisSample> {
        self.position_sample_records()
            .map(|(_, sample)| sample)
            .collect()
    }

    /// Extract record accuracy paired with [`Sp3::precise_ephemeris_samples`].
    ///
    /// The sequence has the same `(sat, epoch)` order. The variances use the
    /// SP3-format P-record deviations from [`Self::record_accuracy`], preserving
    /// typed outcomes for missing codes, sentinels and invalid bases. Use
    /// [`Self::precise_ephemeris_positioning_accuracy_samples`] to reproduce
    /// parsed-product positioning weights.
    pub fn precise_ephemeris_accuracy_samples(&self) -> Vec<PreciseEphemerisAccuracySample> {
        self.position_sample_records()
            .map(|(epoch_index, sample)| {
                let accuracy = self
                    .record_accuracy(sample.sat, epoch_index)
                    .ok()
                    .and_then(|record| record.p);
                PreciseEphemerisAccuracySample::new(
                    sample.sat,
                    sample.epoch,
                    accuracy.map_or([Sp3AccuracyValue::Unknown; 3], |a| a.position_variance_m2()),
                    accuracy.map_or(Sp3AccuracyValue::Unknown, |a| a.clock_variance_m2()),
                )
            })
            .collect()
    }

    /// Extract positioning accuracy paired with [`Sp3::precise_ephemeris_samples`].
    ///
    /// The sequence has the same `(sat, epoch)` order. Each sidecar contains
    /// the squares of the single-precision deviations used by RTKLIB
    /// `readsp3b`, with clock deviation converted to metres. Blank codes remain
    /// unknown. Nonpositive exponents or bases give zero variance. Positive
    /// SP3 sentinel codes are interpreted as exponents by RTKLIB.
    pub fn precise_ephemeris_positioning_accuracy_samples(
        &self,
    ) -> Vec<PreciseEphemerisAccuracySample> {
        self.position_sample_records()
            .map(|(epoch_index, sample)| {
                let (position_variance_m2, clock_variance_m2) =
                    self.product_record_variances(sample.sat, epoch_index);
                PreciseEphemerisAccuracySample::new(
                    sample.sat,
                    sample.epoch,
                    position_variance_m2,
                    clock_variance_m2,
                )
            })
            .collect()
    }

    fn position_sample_records(
        &self,
    ) -> impl Iterator<Item = (usize, PreciseEphemerisSample)> + '_ {
        self.epochs.iter().zip(&self.states).enumerate().flat_map(
            move |(epoch_index, (&epoch, states))| {
                states.iter().filter_map(move |(&sat, state)| {
                    let position_ecef_m = self.orbit_node(epoch_index, sat, false)?;
                    Some((
                        epoch_index,
                        PreciseEphemerisSample {
                            sat,
                            epoch,
                            position_ecef_m,
                            clock_s: state.clock_s,
                            clock_event: state.flags.clock_event,
                        },
                    ))
                })
            },
        )
    }

    /// Extract this product as ECEF position and velocity samples.
    ///
    /// Samples are emitted only for epochs where the parsed product carries a
    /// real velocity record. Position-only SP3 products therefore return an
    /// empty vector rather than fabricating zero velocity.
    pub fn precise_ephemeris_state_samples(&self) -> Vec<PreciseEphemerisStateSample> {
        let mut out = Vec::new();
        for (idx, &epoch) in self.epochs.iter().enumerate() {
            if let Ok(states) = self.states_at(idx) {
                for (&sat, state) in states {
                    if let Some(velocity) = state.velocity {
                        out.push(PreciseEphemerisStateSample {
                            sat,
                            epoch,
                            position_ecef_m: state.position.as_array(),
                            velocity_ecef_m_s: velocity.as_array(),
                            clock_s: state.clock_s,
                            clock_rate_s_s: state.clock_rate_s_s,
                            clock_event: state.flags.clock_event,
                        });
                    }
                }
            }
        }
        out
    }
}

fn validate_state_sample(
    sample: &PreciseEphemerisStateSample,
) -> core::result::Result<(), FrameTransformError> {
    if !sample.position_ecef_m.iter().all(|value| value.is_finite()) {
        return Err(frame_error("position_ecef_m", "components must be finite"));
    }
    if !sample
        .velocity_ecef_m_s
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(frame_error(
            "velocity_ecef_m_s",
            "components must be finite",
        ));
    }
    if sample.clock_s.is_some_and(|value| !value.is_finite()) {
        return Err(frame_error("clock_s", "must be finite"));
    }
    if sample
        .clock_rate_s_s
        .is_some_and(|value| !value.is_finite())
    {
        return Err(frame_error("clock_rate_s_s", "must be finite"));
    }
    Ok(())
}

fn frame_error(field: &'static str, reason: &'static str) -> FrameTransformError {
    FrameTransformError::InvalidInput { field, reason }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::astro::time::model::{InstantRepr, JulianDateSplit};
    use crate::constants::SECONDS_PER_DAY;
    use crate::{Error, GnssSystem};

    const J2000_JD_WHOLE: f64 = 2_451_545.0;

    fn gps(prn: u8) -> GnssSatelliteId {
        GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite id")
    }

    fn sample(
        scale: TimeScale,
        j2000_s: f64,
        prn: u8,
        pos: [f64; 3],
        clk: Option<f64>,
    ) -> PreciseEphemerisSample {
        let split =
            JulianDateSplit::new(J2000_JD_WHOLE, j2000_s / SECONDS_PER_DAY).expect("valid split");
        PreciseEphemerisSample::new(
            gps(prn),
            Instant {
                scale,
                repr: InstantRepr::JulianDate(split),
            },
            pos,
            clk,
        )
    }

    #[test]
    fn from_samples_rejects_empty() {
        let err = PreciseEphemerisSamples::from_samples(std::iter::empty())
            .expect_err("empty sample set must fail");
        assert_eq!(err, PreciseSamplesError::Empty);
    }

    #[test]
    fn from_samples_rejects_single_sample_satellite() {
        let samples = vec![sample(
            TimeScale::Gpst,
            0.0,
            21,
            [20_000_000.0, 14_000_000.0, 21_000_000.0],
            Some(1.0e-6),
        )];
        let err =
            PreciseEphemerisSamples::from_samples(samples).expect_err("single sample must fail");
        assert_eq!(err, PreciseSamplesError::SingleSampleSatellite(gps(21)));
    }

    #[test]
    fn from_samples_rejects_non_monotonic_epochs() {
        let samples = vec![
            sample(TimeScale::Gpst, 900.0, 21, [1.0e7, 2.0e7, 3.0e7], None),
            sample(TimeScale::Gpst, 900.0, 21, [1.0e7, 2.0e7, 3.0e7], None),
        ];
        let err = PreciseEphemerisSamples::from_samples(samples)
            .expect_err("repeated epoch must fail as non-monotonic");
        assert_eq!(err, PreciseSamplesError::NonMonotonicEpochs(gps(21)));

        let descending = vec![
            sample(TimeScale::Gpst, 1_800.0, 7, [1.0e7, 2.0e7, 3.0e7], None),
            sample(TimeScale::Gpst, 900.0, 7, [1.1e7, 2.1e7, 3.1e7], None),
        ];
        let err = PreciseEphemerisSamples::from_samples(descending)
            .expect_err("descending epochs must fail");
        assert_eq!(err, PreciseSamplesError::NonMonotonicEpochs(gps(7)));
    }

    #[test]
    fn from_samples_rejects_mixed_time_scales() {
        let samples = vec![
            sample(TimeScale::Gpst, 0.0, 21, [1.0e7, 2.0e7, 3.0e7], None),
            sample(TimeScale::Utc, 900.0, 21, [1.0e7, 2.0e7, 3.0e7], None),
        ];
        let err = PreciseEphemerisSamples::from_samples(samples)
            .expect_err("mixed time scales must fail");
        assert_eq!(err, PreciseSamplesError::MixedTimeScales);
    }

    #[test]
    fn from_samples_rejects_non_finite_sample() {
        let samples = vec![
            sample(TimeScale::Gpst, 0.0, 21, [f64::NAN, 2.0e7, 3.0e7], None),
            sample(TimeScale::Gpst, 900.0, 21, [1.0e7, 2.0e7, 3.0e7], None),
        ];
        let err = PreciseEphemerisSamples::from_samples(samples).expect_err("non-finite must fail");
        assert_eq!(err, PreciseSamplesError::NonFiniteSample(gps(21)));
    }

    #[test]
    fn from_samples_rejects_epoch_with_non_finite_j2000_seconds() {
        let split = JulianDateSplit::new(f64::MAX, 0.0).expect("finite split Julian date");
        let samples = vec![PreciseEphemerisSample::new(
            gps(21),
            Instant {
                scale: TimeScale::Gpst,
                repr: InstantRepr::JulianDate(split),
            },
            [1.0e7, 2.0e7, 3.0e7],
            None,
        )];
        let err = PreciseEphemerisSamples::from_samples(samples)
            .expect_err("non-finite J2000 seconds must fail");
        assert_eq!(err, PreciseSamplesError::EpochNotRepresentable(gps(21)));
    }

    #[test]
    fn cubic_clock_samples_reject_clocks_outside_the_native_microsecond_range() {
        let samples = vec![
            sample(
                TimeScale::Gpst,
                0.0,
                21,
                [1.0e7, 2.0e7, 3.0e7],
                Some(f64::MAX),
            ),
            sample(TimeScale::Gpst, 900.0, 21, [1.1e7, 2.1e7, 3.1e7], None),
        ];
        let err = PreciseEphemerisSamples::from_cubic_clock_samples(samples)
            .expect_err("overflowed native clock must fail");
        assert_eq!(err, PreciseSamplesError::NonFiniteSample(gps(21)));
    }

    #[test]
    fn from_samples_out_of_range_query_errors() {
        let samples = vec![
            sample(
                TimeScale::Gpst,
                0.0,
                21,
                [2.0e7, 1.4e7, 2.1e7],
                Some(1.0e-6),
            ),
            sample(
                TimeScale::Gpst,
                900.0,
                21,
                [2.0e7, 1.4e7, 2.1e7],
                Some(1.0e-6),
            ),
        ];
        let source = PreciseEphemerisSamples::from_samples(samples).expect("valid source");
        // A query far past the node span (many node spacings) is refused, exactly
        // like the SP3 path.
        let err = source
            .position_at_j2000_seconds(gps(21), 1_000_000.0)
            .expect_err("out-of-coverage query must fail");
        assert_eq!(err, Error::EpochOutOfRange);
    }

    #[test]
    fn default_sample_clocks_leave_gaps_at_missing_estimates() {
        let clock = 1.0e-6_f64;
        let samples = (0..11).map(|i| {
            sample(
                TimeScale::Gpst,
                f64::from(i * 10),
                1,
                [1.5e7, 2.0e7, 3.0e7],
                (i != 1).then_some(clock),
            )
        });
        let source = PreciseEphemerisSamples::from_samples(samples.clone()).unwrap();
        let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(samples).unwrap();
        let clock_at = |source: &PreciseEphemerisSamples, query| {
            source
                .position_at_j2000_seconds(gps(1), query)
                .unwrap()
                .clock_s
        };
        assert_eq!(clock_at(&source, 5.0), None);
        assert_eq!(
            clock_at(&cubic, 5.0).map(f64::to_bits),
            Some(clock.to_bits())
        );
        assert!(clock_at(&source, 25.0).is_some());
    }

    #[test]
    fn default_sample_extrapolation_uses_the_selected_orbit_arc() {
        let arc = |prn, start_ns: i128| {
            (0..11_i128).map(move |i| {
                PreciseEphemerisSample::new(
                    gps(prn),
                    Instant::from_nanos(TimeScale::Gpst, start_ns + i * 10_000_000_000),
                    [1.5e7, 2.0e7, 3.0e7],
                    None,
                )
            })
        };
        let first_arc = arc(1, 0);
        let later_arc = arc(2, 1_000_000_000_000);
        let single = PreciseEphemerisSamples::from_samples(first_arc.clone()).unwrap();
        assert_eq!(
            single.position_at_j2000_seconds(gps(1), 1000.0),
            Err(Error::EpochOutOfRange),
            "the extrapolation has to be stated"
        );
        let options = Sp3InterpolationOptions::default().with_extrapolate(true);
        let single = single.with_interpolation_options(options);
        let samples = first_arc.chain(later_arc);
        let shared = PreciseEphemerisSamples::from_samples(samples.clone())
            .unwrap()
            .with_interpolation_options(options);
        let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(samples)
            .unwrap()
            .with_interpolation_options(options);
        assert!(single.position_at_j2000_seconds(gps(1), 1000.0).is_ok());
        assert!(matches!(
            single.position_at_j2000_seconds(gps(1), 1000.001),
            Err(Error::EpochOutOfRange)
        ));
        assert!(shared.position_at_j2000_seconds(gps(1), 110.0).is_ok());
        assert!(matches!(
            shared.position_at_j2000_seconds(gps(1), 120.0),
            Err(Error::EpochOutOfRange)
        ));
        assert!(cubic.position_at_j2000_seconds(gps(1), 120.0).is_ok());
    }

    #[test]
    fn unknown_sat_with_non_finite_query_is_invalid_input() {
        let samples = vec![
            sample(
                TimeScale::Gpst,
                0.0,
                21,
                [2.0e7, 1.4e7, 2.1e7],
                Some(1.0e-6),
            ),
            sample(
                TimeScale::Gpst,
                900.0,
                21,
                [2.0e7, 1.4e7, 2.1e7],
                Some(1.0e-6),
            ),
        ];
        let source = PreciseEphemerisSamples::from_samples(samples).expect("valid source");

        // The query is validated (finite) BEFORE the satellite-map lookup, so a
        // non-finite query on a missing satellite returns InvalidInput, matching
        // the SP3 path (not UnknownSatellite).
        let err = source
            .position_at_j2000_seconds(gps(7), f64::NAN)
            .expect_err("non-finite query on unknown sat must fail");
        assert!(
            matches!(err, Error::InvalidInput(_)),
            "expected InvalidInput, got {err:?}"
        );

        // A finite query on a missing satellite still reports UnknownSatellite.
        let err = source
            .position_at_j2000_seconds(gps(7), 0.0)
            .expect_err("finite query on unknown sat must fail");
        assert_eq!(err, Error::UnknownSatellite(gps(7)));
    }
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod interpolation_tests {
    use super::*;
    use crate::observables::{
        predict, predict_ranges, PredictOptions, RangePrediction, RangePredictionRequest,
    };
    use crate::GnssSystem;

    fn gps(prn: u8) -> GnssSatelliteId {
        GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite id")
    }

    fn round_trip_safe_km(km: f64) -> bool {
        (km * KM_TO_M) / KM_TO_M == km
    }
    fn round_trip_safe_us(us: f64) -> bool {
        (us * US_TO_S) / US_TO_S == us
    }

    /// Author an SP3-c product from lossless km/us values, reusing a real
    /// fixture's header. Parsed `Sp3` and `PreciseEphemerisInterpolant::from_sp3`
    /// agree bit for bit, and `PreciseEphemerisSamples` agrees bit for bit with
    /// `PreciseEphemerisInterpolant::from_precise_ephemeris_samples`.
    fn authored_sp3() -> Sp3 {
        let header_src = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/sp3/GAP_G01_20201760000_15M.sp3"
        );
        let gap = std::fs::read_to_string(header_src).expect("read header fixture");
        let epoch_start = gap.find("\n*  ").expect("first epoch line") + 1;
        let header = &gap[..epoch_start];

        // A gentle, non-collinear integer-km path (radius ~26000 km), integer-us
        // clock; every value is round-trip-safe, asserted below.
        let xs = [
            26_000.0, 25_990.0, 25_960.0, 25_910.0, 25_840.0, 25_750.0, 25_640.0, 25_510.0,
            25_360.0, 25_190.0, 25_000.0, 24_790.0,
        ];
        let ys = [
            1_000.0, 2_000.0, 2_990.0, 3_960.0, 4_910.0, 5_840.0, 6_750.0, 7_640.0, 8_510.0,
            9_360.0, 10_190.0, 11_000.0,
        ];
        let zs = [
            -3_000.0, -3_050.0, -3_120.0, -3_210.0, -3_320.0, -3_450.0, -3_600.0, -3_770.0,
            -3_960.0, -4_170.0, -4_400.0, -4_650.0,
        ];
        let cs = [
            100.0, 142.0, -313.0, 6_159.0, 1_234.0, -884.0, 401.0, 862.0, -606.0, 10.0, -369.0,
            3_654.0,
        ];

        let mut text = String::from(header);
        for i in 0..xs.len() {
            assert!(round_trip_safe_km(xs[i]), "xs[{i}] not round-trip-safe");
            assert!(round_trip_safe_km(ys[i]), "ys[{i}] not round-trip-safe");
            assert!(round_trip_safe_km(zs[i]), "zs[{i}] not round-trip-safe");
            assert!(round_trip_safe_us(cs[i]), "cs[{i}] not round-trip-safe");
            let total_min = i * 15;
            let hour = total_min / 60;
            let minute = total_min % 60;
            text.push_str(&format!("*  2020  6 24 {hour:2} {minute:2}  0.00000000\n"));
            text.push_str(&format!(
                "PG01{:14.6}{:14.6}{:14.6}{:14.6}\n",
                xs[i], ys[i], zs[i], cs[i]
            ));
        }
        text.push_str("EOF\n");
        Sp3::parse(text.as_bytes()).expect("parse authored SP3")
    }

    /// Author an SP3-c product whose epoch at index `event_idx` carries the `E`
    /// clock-event flag on PG01's position record, so the clock arc is split
    /// there. Values are round-trip-safe (asserted), so the parsed samples are
    /// the faithful image of the fit nodes.
    fn authored_sp3_with_clock_event(event_idx: usize) -> Sp3 {
        let header_src = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/sp3/GAP_G01_20201760000_15M.sp3"
        );
        let gap = std::fs::read_to_string(header_src).expect("read header fixture");
        let epoch_start = gap.find("\n*  ").expect("first epoch line") + 1;
        let header = &gap[..epoch_start];

        let xs = [
            26_000.0, 25_990.0, 25_960.0, 25_910.0, 25_840.0, 25_750.0, 25_640.0, 25_510.0,
            25_360.0, 25_190.0, 25_000.0, 24_790.0,
        ];
        let ys = [
            1_000.0, 2_000.0, 2_990.0, 3_960.0, 4_910.0, 5_840.0, 6_750.0, 7_640.0, 8_510.0,
            9_360.0, 10_190.0, 11_000.0,
        ];
        let zs = [
            -3_000.0, -3_050.0, -3_120.0, -3_210.0, -3_320.0, -3_450.0, -3_600.0, -3_770.0,
            -3_960.0, -4_170.0, -4_400.0, -4_650.0,
        ];
        // A clock series with a hard reset at the event epoch, so the split
        // (vs a spline fit across it) actually moves the interpolated value.
        let cs = [
            100.0, 142.0, 180.0, 210.0, 235.0, 260.0, -7_500.0, -7_550.0, -7_680.0, -7_790.0,
            -7_880.0, -7_000.0,
        ];

        let mut text = String::from(header);
        for i in 0..xs.len() {
            assert!(round_trip_safe_km(xs[i]), "xs[{i}] not round-trip-safe");
            assert!(round_trip_safe_km(ys[i]), "ys[{i}] not round-trip-safe");
            assert!(round_trip_safe_km(zs[i]), "zs[{i}] not round-trip-safe");
            assert!(round_trip_safe_us(cs[i]), "cs[{i}] not round-trip-safe");
            let total_min = i * 15;
            let hour = total_min / 60;
            let minute = total_min % 60;
            text.push_str(&format!("*  2020  6 24 {hour:2} {minute:2}  0.00000000\n"));
            // Position record: PG01 + 4 fixed-width fields (through column 60).
            let mut record = format!(
                "PG01{:14.6}{:14.6}{:14.6}{:14.6}",
                xs[i], ys[i], zs[i], cs[i]
            );
            if i == event_idx {
                // The clock-event `E` flag lives at column 74 (see
                // `sp3::parse_flags`). Pad out to it, then place `E`.
                while record.len() < 74 {
                    record.push(' ');
                }
                record.push('E');
            }
            record.push('\n');
            text.push_str(&record);
        }
        text.push_str("EOF\n");
        let sp3 = Sp3::parse(text.as_bytes()).expect("parse authored SP3");
        // Confirm the flag actually parsed onto the intended epoch.
        let state = sp3.state(gps(1), event_idx).expect("event-epoch state");
        assert!(
            state.flags.clock_event,
            "authored E flag did not parse at epoch {event_idx}"
        );
        sp3
    }

    #[test]
    fn samples_preserve_clock_events_and_cached_arc_splits() {
        let event_idx = 6usize;
        let sp3 = authored_sp3_with_clock_event(event_idx);
        let extracted = sp3.precise_ephemeris_samples();
        // The flag must be carried on the extracted sample at the event epoch.
        assert!(
            extracted.iter().any(|s| s.sat == gps(1) && s.clock_event),
            "extracted samples dropped the clock-event flag"
        );
        let samples = PreciseEphemerisSamples::from_cubic_clock_samples(extracted).expect("source");

        let cached_sp3 = super::super::PreciseEphemerisInterpolant::from_sp3(&sp3);
        let mapped_sp3 = super::super::MmapPreciseEphemerisInterpolant::from_vec(
            cached_sp3
                .to_mmap_store_bytes()
                .expect("serialize v3 store"),
        )
        .expect("open v3 store");
        let cached_samples =
            super::super::PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples);
        let mapped_samples = super::super::MmapPreciseEphemerisInterpolant::from_vec(
            cached_samples
                .to_mmap_store_bytes()
                .expect("serialize v2 store"),
        )
        .expect("open v2 store");
        let epochs = sp3.epochs_j2000_seconds();
        let before_event = 0.5 * (epochs[event_idx - 1] + epochs[event_idx]);
        let across_event = sp3.position_at_j2000_seconds(gps(1), before_event).unwrap();
        assert_eq!(across_event.clock_s, None);
        assert_state_bits_eq(
            &across_event,
            &cached_sp3
                .position_at_j2000_seconds(gps(1), before_event)
                .unwrap(),
        );
        assert_state_bits_eq(
            &across_event,
            &mapped_sp3
                .position_at_j2000_seconds(gps(1), before_event)
                .unwrap(),
        );
        assert!(sp3
            .position_rtklib(
                gps(1),
                crate::astro::time::RtklibEpoch::new(before_event as i64, 0.0).unwrap(),
            )
            .unwrap()
            .clock_s
            .is_some());

        // A grid spanning the reset: nodes and interior midpoints on both sides.
        let mut queries = Vec::new();
        for w in epochs.windows(2) {
            queries.push(w[0]);
            queries.push(0.5 * (w[0] + w[1]));
        }
        queries.push(*epochs.last().unwrap());

        let mut saw_some_clock = false;
        for &q in &queries {
            // Parsed Sp3 == cached from_sp3 == V3 mapped store.
            let p = sp3.position_at_j2000_seconds(gps(1), q).expect("sp3 state");
            let c = cached_sp3
                .position_at_j2000_seconds(gps(1), q)
                .expect("cached sp3 state");
            let m = mapped_sp3
                .position_at_j2000_seconds(gps(1), q)
                .expect("mapped sp3 state");
            assert_state_bits_eq(&p, &c);
            assert_state_bits_eq(&p, &m);

            // Sample-backed source == cached from_samples == V2 mapped store.
            let s = samples
                .position_at_j2000_seconds(gps(1), q)
                .expect("samples state");
            let sc = cached_samples
                .position_at_j2000_seconds(gps(1), q)
                .expect("cached samples state");
            let sm = mapped_samples
                .position_at_j2000_seconds(gps(1), q)
                .expect("mapped samples state");
            assert_state_bits_eq(&s, &sc);
            assert_state_bits_eq(&s, &sm);
            if s.clock_s.is_some() {
                saw_some_clock = true;
            }
        }
        assert!(saw_some_clock, "expected clock estimates across the grid");

        // Sanity: the split genuinely changes the sample-backed clock spline
        // near the reset. Fitting one spline across the reset (ignoring the
        // event) would give a very different value; assert the arc-split clock
        // stays near the local sub-arc data rather than being pulled across the
        // discontinuity.
        let just_after = 0.5 * (epochs[event_idx] + epochs[event_idx + 1]);
        let clk_after = cached_samples
            .position_at_j2000_seconds(gps(1), just_after)
            .expect("state after reset")
            .clock_s
            .expect("clock after reset");
        // The post-reset sub-arc clocks are around -7500 to -8000 us
        // (-7.5e-3 to -8.0e-3 s); a spline crossing the reset would land far
        // from that. This confirms the split is in force on both paths.
        assert!(
            clk_after < -1.0e-3,
            "post-reset clock {clk_after:e} s is not on the post-reset sub-arc; \
             the arc split was not applied"
        );
    }

    fn assert_state_bits_eq(a: &Sp3State, b: &Sp3State) {
        assert_eq!(
            a.position.as_array().map(f64::to_bits),
            b.position.as_array().map(f64::to_bits),
            "position bits differ"
        );
        assert_eq!(
            a.clock_s.map(f64::to_bits),
            b.clock_s.map(f64::to_bits),
            "clock bits differ"
        );
    }

    #[test]
    fn sample_and_cached_sp3_results_match_bitwise() {
        let sp3 = authored_sp3();
        let samples =
            PreciseEphemerisSamples::from_samples(sp3.precise_ephemeris_samples()).expect("source");

        let cached_sp3 = super::super::PreciseEphemerisInterpolant::from_sp3(&sp3);
        let mapped_sp3 = super::super::MmapPreciseEphemerisInterpolant::from_vec(
            cached_sp3.to_mmap_store_bytes().expect("v3 store"),
        )
        .expect("open v3 store");
        let cached_samples =
            super::super::PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples);
        let mapped_samples = super::super::MmapPreciseEphemerisInterpolant::from_vec(
            cached_samples.to_mmap_store_bytes().expect("v2 store"),
        )
        .expect("open v2 store");
        let epochs = sp3.epochs_j2000_seconds();
        assert!(epochs.len() >= 4);

        // Query grid: nodes, interior midpoints, quarter points.
        let mut queries = Vec::new();
        for w in epochs.windows(2) {
            queries.push(w[0]);
            queries.push(0.5 * (w[0] + w[1]));
            queries.push(0.75 * w[0] + 0.25 * w[1]);
        }
        queries.push(*epochs.last().unwrap());

        // Interpolated states across the query grid: both families are
        // bit-identical across their direct, cached, and mapped forms.
        for &q in &queries {
            let p = sp3.position_at_j2000_seconds(gps(1), q).expect("sp3 state");
            let c = cached_sp3
                .position_at_j2000_seconds(gps(1), q)
                .expect("cached sp3 state");
            let m = mapped_sp3
                .position_at_j2000_seconds(gps(1), q)
                .expect("mapped sp3 state");
            assert_state_bits_eq(&p, &c);
            assert_state_bits_eq(&p, &m);

            let s = samples
                .position_at_j2000_seconds(gps(1), q)
                .expect("samples state");
            let sc = cached_samples
                .position_at_j2000_seconds(gps(1), q)
                .expect("cached samples state");
            let sm = mapped_samples
                .position_at_j2000_seconds(gps(1), q)
                .expect("mapped samples state");
            assert_state_bits_eq(&s, &sc);
            assert_state_bits_eq(&s, &sm);
        }

        // Batched range predictions over a receiver grid.
        let receivers = [
            [4_027_894.0, 307_046.0, 4_919_474.0],
            [1_130_000.0, -4_830_000.0, 3_994_000.0],
            [-2_700_000.0, -4_290_000.0, 3_855_000.0],
        ];
        let options = PredictOptions::default();
        for &q in &queries {
            for rx in receivers {
                let requests = [RangePredictionRequest {
                    sat: gps(1),
                    receiver_ecef_m: rx,
                    t_rx_j2000_s: q,
                }];
                let empty = [RangePrediction {
                    geometric_range_m: 0.0,
                    sat_clock_s: None,
                    transmit_time_j2000_s: 0.0,
                    sat_pos_ecef_m: [0.0; 3],
                }; 1];
                let (mut p_out, mut c_out, mut m_out) = (empty, empty, empty);
                predict_ranges(&sp3, &requests, options, &mut p_out).expect("sp3 ranges");
                predict_ranges(&cached_sp3, &requests, options, &mut c_out)
                    .expect("cached sp3 ranges");
                predict_ranges(&mapped_sp3, &requests, options, &mut m_out)
                    .expect("mapped sp3 ranges");
                for other in [&c_out, &m_out] {
                    assert_eq!(
                        p_out[0].geometric_range_m.to_bits(),
                        other[0].geometric_range_m.to_bits()
                    );
                    assert_eq!(
                        p_out[0].transmit_time_j2000_s.to_bits(),
                        other[0].transmit_time_j2000_s.to_bits()
                    );
                    assert_eq!(
                        p_out[0].sat_clock_s.map(f64::to_bits),
                        other[0].sat_clock_s.map(f64::to_bits)
                    );
                    assert_eq!(
                        p_out[0].sat_pos_ecef_m.map(f64::to_bits),
                        other[0].sat_pos_ecef_m.map(f64::to_bits)
                    );
                }

                let (mut s_out, mut sc_out) = (empty, empty);
                predict_ranges(&samples, &requests, options, &mut s_out).expect("sample ranges");
                predict_ranges(&cached_samples, &requests, options, &mut sc_out)
                    .expect("cached sample ranges");
                assert_eq!(
                    s_out[0].geometric_range_m.to_bits(),
                    sc_out[0].geometric_range_m.to_bits()
                );
                assert_eq!(
                    s_out[0].transmit_time_j2000_s.to_bits(),
                    sc_out[0].transmit_time_j2000_s.to_bits()
                );
                assert_eq!(
                    s_out[0].sat_clock_s.map(f64::to_bits),
                    sc_out[0].sat_clock_s.map(f64::to_bits)
                );
                assert_eq!(
                    s_out[0].sat_pos_ecef_m.map(f64::to_bits),
                    sc_out[0].sat_pos_ecef_m.map(f64::to_bits)
                );

                // Full forward observables agree too.
                let op = predict(&sp3, gps(1), rx, q, options).expect("sp3 predict");
                let oc = predict(&cached_sp3, gps(1), rx, q, options).expect("cached sp3 predict");
                assert_eq!(
                    op.geometric_range_m.to_bits(),
                    oc.geometric_range_m.to_bits()
                );
                assert_eq!(op.doppler_hz.to_bits(), oc.doppler_hz.to_bits());

                let os = predict(&samples, gps(1), rx, q, options).expect("samples predict");
                let osc = predict(&cached_samples, gps(1), rx, q, options).expect("cached samples");
                assert_eq!(
                    os.geometric_range_m.to_bits(),
                    osc.geometric_range_m.to_bits()
                );
                assert_eq!(os.doppler_hz.to_bits(), osc.doppler_hz.to_bits());
            }
        }
    }

    #[test]
    fn extracted_e01_samples_reproduce_product_midpoint_clock_and_range() {
        let bytes =
            include_bytes!("../../tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3");
        let sp3 = Sp3::parse(bytes).unwrap();
        let sat = GnssSatelliteId::new(crate::id::GnssSystem::Galileo, 1).unwrap();
        let epochs = sp3.epochs_j2000_seconds();
        let q = (epochs[0] + epochs[1]) * 0.5;
        let records = sp3.precise_ephemeris_samples();
        let rebuilt = PreciseEphemerisSamples::from_samples(records.iter().copied()).unwrap();
        let cached = PreciseEphemerisInterpolant::from_samples(records).unwrap();
        let mapped = super::super::MmapPreciseEphemerisInterpolant::from_vec(
            cached.to_mmap_store_bytes().unwrap(),
        )
        .unwrap();
        let expected = sp3.position_at_j2000_seconds(sat, q).unwrap();
        assert_state_bits_eq(
            &rebuilt.position_at_j2000_seconds(sat, q).unwrap(),
            &expected,
        );
        assert_state_bits_eq(
            &mapped.position_at_j2000_seconds(sat, q).unwrap(),
            &expected,
        );

        let request = [RangePredictionRequest {
            sat,
            receiver_ecef_m: [4_027_894.0, 307_046.0, 4_919_474.0],
            t_rx_j2000_s: q,
        }];
        let mut expected = [RangePrediction {
            geometric_range_m: 0.0,
            sat_clock_s: None,
            transmit_time_j2000_s: 0.0,
            sat_pos_ecef_m: [0.0; 3],
        }];
        let mut actual = expected;
        predict_ranges(&sp3, &request, PredictOptions::default(), &mut expected).unwrap();
        predict_ranges(&rebuilt, &request, PredictOptions::default(), &mut actual).unwrap();
        assert_eq!(
            actual[0].geometric_range_m.to_bits(),
            expected[0].geometric_range_m.to_bits()
        );
        assert_eq!(
            actual[0].sat_clock_s.map(f64::to_bits),
            expected[0].sat_clock_s.map(f64::to_bits)
        );
    }

    #[test]
    fn complete_sample_series_and_parsed_product_use_the_same_orbit_nodes() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
        );
        let bytes = std::fs::read(path).expect("read fixture");
        let sp3 = Sp3::parse(&bytes).expect("parse fixture");
        let records = sp3.precise_ephemeris_samples();
        let samples =
            PreciseEphemerisSamples::from_samples(records.iter().copied()).expect("source");

        let cached_sp3 = super::super::PreciseEphemerisInterpolant::from_sp3(&sp3);
        let cached_samples =
            super::super::PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples);
        let epochs = sp3.epochs_j2000_seconds();
        let sats: Vec<_> = sp3.satellites().to_vec();
        let mut compared = 0;

        for &sat in sats.iter().take(20) {
            if records.iter().filter(|sample| sample.sat == sat).count() != epochs.len() {
                continue;
            }
            for w in epochs.windows(2) {
                for q in [w[0], 0.5 * (w[0] + w[1])] {
                    let (Ok(p), Ok(c), Ok(s), Ok(sc)) = (
                        sp3.position_at_j2000_seconds(sat, q),
                        cached_sp3.position_at_j2000_seconds(sat, q),
                        samples.position_at_j2000_seconds(sat, q),
                        cached_samples.position_at_j2000_seconds(sat, q),
                    ) else {
                        continue;
                    };
                    assert_state_bits_eq(&p, &c);
                    assert_state_bits_eq(&s, &sc);
                    assert_eq!(
                        p.position.as_array().map(f64::to_bits),
                        s.position.as_array().map(f64::to_bits),
                        "{sat} at {q}"
                    );
                    compared += 1;
                }
            }
        }

        assert!(compared > 0);
    }
}
