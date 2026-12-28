//! Cached precise-ephemeris interpolant.

use std::collections::{btree_map, BTreeMap};

use crate::astro::time::model::{Instant, TimeScale};
use crate::astro::time::{ExactEpoch, ExactEpochQuery, RtklibEpoch};
use crate::constants::US_TO_S;
use crate::frame::ItrfPositionM;
use crate::id::GnssSatelliteId;
use crate::observables::{
    ObservableEphemerisSource, ObservableState, ObservableStateBatch, ObservablesError,
};
use crate::sp3::interp::{
    fit_clock_spline_arcs, interpolate_fitted_clock, interpolate_fitted_clock_at_epoch_query,
    sample_query, sample_state, sample_variance_m2, sp3_epoch_j2000_seconds, ClockSplineArc,
    PreciseSatSeries, Sp3InterpolationOptions,
};
use crate::sp3::rtklib::{
    civil_grid_epoch, continuous_civil_epoch, eval_product_orbit_clock, is_leap_label,
    non_increasing_epochs, peph_orbit_std_m, product_civil_label_epoch, product_clock_std_s,
    product_instant_epoch, product_variance_m2, unique_civil_grid_nodes, uses_civil_leap_labels,
    ProductClockRecord, SppProductNodes,
};
use crate::sp3::sample_axis::SampleAxis;
use crate::sp3::{
    PreciseEphemerisAccuracySample, PreciseEphemerisSample, PreciseEphemerisSamples,
    PreciseSamplesError, Sp3, Sp3AccuracyValue, Sp3State,
};
use crate::{validate, Error, Result};

/// Error returned while building a [`PreciseEphemerisInterpolant`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreciseInterpolantError {
    /// A sample-backed build failed sample validation.
    Samples(PreciseSamplesError),
}

impl core::fmt::Display for PreciseInterpolantError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Samples(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for PreciseInterpolantError {}

impl From<PreciseSamplesError> for PreciseInterpolantError {
    fn from(error: PreciseSamplesError) -> Self {
        Self::Samples(error)
    }
}

/// A reusable precise-ephemeris interpolant with cached per-satellite nodes.
///
/// Handles built from a parsed [`Sp3`] via [`Self::from_sp3`] retain the
/// product's epoch axis, metre-scaled orbit nodes, and linear clock records so
/// that evaluation reproduces the parsed [`Sp3`] default bit for bit. Handles
/// built from [`PreciseEphemerisSample`] inputs via [`Self::from_samples`],
/// [`Self::from_samples_with_accuracy`] also use the product interpolation
/// rules. [`Self::from_precise_ephemeris_samples`] keeps the supplied source's
/// clock model and interpolation options.
#[derive(Debug, Clone, PartialEq)]
pub struct PreciseEphemerisInterpolant {
    time_scale: TimeScale,
    pub(super) backing: InterpolantBacking,
    pub(super) interpolation: Sp3InterpolationOptions,
    /// The node axis of [`InterpolantBacking::Samples`].
    pub(super) sample_axis: SampleAxis,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum InterpolantBacking {
    Product(ProductInterpolantData),
    Samples(BTreeMap<GnssSatelliteId, FittedPreciseSatSeries>),
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ProductInterpolantData {
    pub(super) gps_label: bool,
    pub(super) epochs_increasing: bool,
    pub(super) epochs: Vec<RtklibEpoch>,
    pub(super) accuracy_epochs_s: Vec<f64>,
    pub(super) civil_grid: Vec<(f64, usize)>,
    pub(super) satellites: BTreeMap<GnssSatelliteId, ProductSatData>,
    pub(super) spp_nodes: SppProductNodes,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct ProductSatData {
    pub(super) orbit_epoch_indices: Vec<u32>,
    pub(super) pos_x_m: Vec<f64>,
    pub(super) pos_y_m: Vec<f64>,
    pub(super) pos_z_m: Vec<f64>,
    pub(super) position_variance_m2: Vec<[Sp3AccuracyValue; 3]>,
    pub(super) clock_records: Vec<ProductClockRecord>,
    pub(super) acc_clock_nodes: Vec<(f64, f64, bool)>,
    pub(super) clock_variance_m2: Vec<Sp3AccuracyValue>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct FittedPreciseSatSeries {
    pub(super) series: PreciseSatSeries,
    pub(super) clock_arcs: Vec<ClockSplineArc>,
}

impl FittedPreciseSatSeries {
    pub(super) fn new(series: PreciseSatSeries) -> Self {
        let clock_arcs = fit_clock_spline_arcs(&series.clk);
        Self { series, clock_arcs }
    }
}

enum SatKeyIter<'a> {
    Product(btree_map::Keys<'a, GnssSatelliteId, ProductSatData>),
    Samples(btree_map::Keys<'a, GnssSatelliteId, FittedPreciseSatSeries>),
}

impl Iterator for SatKeyIter<'_> {
    type Item = GnssSatelliteId;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Product(iter) => iter.next().copied(),
            Self::Samples(iter) => iter.next().copied(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Product(iter) => iter.size_hint(),
            Self::Samples(iter) => iter.size_hint(),
        }
    }
}

impl ExactSizeIterator for SatKeyIter<'_> {}

impl ProductInterpolantData {
    fn from_sp3(source: &Sp3) -> Self {
        let Ok(product_epochs) = source.product_epochs() else {
            return Self {
                gps_label: false,
                epochs_increasing: false,
                epochs: Vec::new(),
                accuracy_epochs_s: Vec::new(),
                civil_grid: Vec::new(),
                satellites: BTreeMap::new(),
                spp_nodes: BTreeMap::new(),
            };
        };

        let mut epochs = Vec::with_capacity(product_epochs.len());
        let mut accuracy_epochs_s: Vec<f64> = Vec::with_capacity(product_epochs.len());
        let mut raw_indices = Vec::with_capacity(product_epochs.len());
        let mut satellites: BTreeMap<GnssSatelliteId, ProductSatData> = BTreeMap::new();
        let mut spp_nodes = BTreeMap::new();
        let gps_label = source.header.time_system == super::Sp3TimeSystem::Gps;

        for &(eval_epoch, raw_idx) in product_epochs.iter() {
            let Some(public_s) = source
                .epochs
                .get(raw_idx)
                .and_then(|instant| sp3_epoch_j2000_seconds(source, raw_idx, instant))
            else {
                continue;
            };
            let slot = epochs.len();
            // The store's accuracy table keys identify product epochs even if
            // two exact epochs share the same scalar J2000 second.
            let acc_s = accuracy_epochs_s
                .last()
                .map_or(public_s, |previous| public_s.max(previous.next_up()));
            epochs.push(eval_epoch);
            accuracy_epochs_s.push(acc_s);
            raw_indices.push(raw_idx);
            let Some(nodes_at_epoch) = source.interp_raw.get(raw_idx) else {
                continue;
            };
            for (&sat, raw) in nodes_at_epoch {
                let orbit = source.orbit_node(raw_idx, sat, false);
                if gps_label {
                    if let Some(node) = source.spp_node_override(raw_idx, sat, orbit) {
                        spp_nodes.insert((sat, slot as u32), node);
                    }
                }
                let Some([x_m, y_m, z_m]) = orbit else {
                    continue;
                };
                let entry = satellites.entry(sat).or_default();
                entry.orbit_epoch_indices.push(slot as u32);
                entry.pos_x_m.push(x_m);
                entry.pos_y_m.push(y_m);
                entry.pos_z_m.push(z_m);

                let (orbit_variance, clock_variance) =
                    source.product_record_variances(sat, raw_idx);
                entry.position_variance_m2.push(orbit_variance);
                if let Some(clk_us) = raw.clock_us {
                    entry.acc_clock_nodes.push((acc_s, clk_us, raw.clock_event));
                    entry.clock_variance_m2.push(clock_variance);
                }
            }
        }

        for (slot, &raw_idx) in raw_indices.iter().enumerate() {
            for (&sat, entry) in &mut satellites {
                if let Some(record) = source.product_clock_record(raw_idx, slot as u32, sat) {
                    entry.clock_records.push(record);
                }
            }
        }

        let civil_grid = if uses_civil_leap_labels(source.header.time_scale) {
            let labels = source
                .epochs
                .iter()
                .enumerate()
                .filter_map(|(raw_idx, instant)| {
                    let scalar = source.epoch_grid_second(raw_idx, instant)?;
                    let slot = raw_indices.binary_search(&raw_idx).ok();
                    Some((scalar, slot.filter(|_| !is_leap_label(*instant))))
                })
                .collect();
            unique_civil_grid_nodes(labels)
        } else {
            Vec::new()
        };
        Self {
            gps_label,
            epochs_increasing: true,
            epochs,
            accuracy_epochs_s,
            civil_grid,
            satellites,
            spp_nodes,
        }
    }

    fn from_samples(
        time_scale: TimeScale,
        samples: impl IntoIterator<
            Item = (
                PreciseEphemerisSample,
                Option<PreciseEphemerisAccuracySample>,
            ),
        >,
        require_sample_series: bool,
    ) -> core::result::Result<Self, PreciseSamplesError> {
        let mut last = BTreeMap::<GnssSatelliteId, RtklibEpoch>::new();
        let mut rows = Vec::new();
        let mut has_sample_series = false;
        for (sample, accuracy) in samples {
            if sample.epoch.scale != time_scale {
                return Err(PreciseSamplesError::MixedTimeScales);
            }
            if sample
                .position_ecef_m
                .iter()
                .any(|value| !value.is_finite())
                || sample.clock_s.is_some_and(|value| !value.is_finite())
            {
                return Err(PreciseSamplesError::NonFiniteSample(sample.sat));
            }
            let (label, leap) = product_civil_label_epoch(time_scale, sample.epoch)
                .map_err(|_| PreciseSamplesError::EpochNotRepresentable(sample.sat))?;
            let epoch = continuous_civil_epoch(time_scale, label, leap);
            if let Some(previous) = last.insert(sample.sat, epoch) {
                if epoch.seconds_since(previous) <= 0.0 {
                    return Err(PreciseSamplesError::NonMonotonicEpochs(sample.sat));
                }
                has_sample_series = true;
            }
            rows.push((epoch, label, leap, sample, accuracy));
        }
        if require_sample_series && !has_sample_series {
            if let Some((&sat, _)) = last.first_key_value() {
                return Err(PreciseSamplesError::SingleSampleSatellite(sat));
            }
        }
        rows.sort_by(|a, b| (a.0.seconds_since(b.0) + 0.0).total_cmp(&0.0));
        let mut product = Self {
            gps_label: false,
            epochs_increasing: true,
            epochs: Vec::new(),
            accuracy_epochs_s: Vec::new(),
            civil_grid: Vec::new(),
            satellites: BTreeMap::new(),
            spp_nodes: BTreeMap::new(),
        };
        let mut civil_labels = Vec::new();
        for group in rows.chunk_by(|a, b| a.0.seconds_since(b.0) == 0.0) {
            let (epoch, label, leap, first, _) = group[0];
            let (whole, fraction) = label.parts();
            let seconds = whole as f64 + fraction;
            let slot = product.epochs.len();
            let epoch_index = u32::try_from(slot)
                .map_err(|_| PreciseSamplesError::EpochNotRepresentable(first.sat))?;
            product.epochs.push(epoch);
            let accuracy_epoch = product
                .accuracy_epochs_s
                .last()
                .map_or(seconds, |previous| seconds.max(previous.next_up()));
            product.accuracy_epochs_s.push(accuracy_epoch);
            if uses_civil_leap_labels(time_scale) {
                let grid_s = if leap { whole as f64 } else { seconds };
                civil_labels.push((grid_s, (!leap).then_some(slot)));
            }
            for (_, _, _, sample, accuracy) in group {
                let entry = product.satellites.entry(sample.sat).or_default();
                let [x, y, z] = sample.position_ecef_m;
                if sample.position_ecef_m != [0.0; 3] {
                    entry.orbit_epoch_indices.push(epoch_index);
                    entry.pos_x_m.push(x);
                    entry.pos_y_m.push(y);
                    entry.pos_z_m.push(z);
                    entry.position_variance_m2.push(
                        accuracy.map_or([Sp3AccuracyValue::Unknown; 3], |a| a.position_variance_m2),
                    );
                }
                entry.clock_records.push(ProductClockRecord {
                    epoch_index,
                    clock_s: sample.clock_s,
                    clock_event: sample.clock_event,
                });
                if let (Some(clock_s), Some(accuracy)) = (sample.clock_s, accuracy) {
                    // The variance table uses the node key. The clock evaluator reads seconds
                    // from the separate clock record, including clocks outside the microsecond range.
                    let clock_us = (clock_s / US_TO_S).clamp(-f64::MAX, f64::MAX);
                    entry
                        .acc_clock_nodes
                        .push((accuracy_epoch, clock_us, sample.clock_event));
                    entry.clock_variance_m2.push(accuracy.clock_variance_m2);
                }
            }
        }
        product
            .satellites
            .retain(|_, entry| !entry.orbit_epoch_indices.is_empty());
        product.civil_grid = unique_civil_grid_nodes(civil_labels);
        Ok(product)
    }

    fn scalar_epoch(&self, time_scale: TimeScale, query: f64) -> Result<RtklibEpoch> {
        validate::finite(query, "query_j2000_s").map_err(super::interp::map_query_input)?;
        if let Some(epoch) = civil_grid_epoch(&self.civil_grid, &self.epochs, query) {
            return Ok(epoch);
        }
        let epoch = RtklibEpoch::from_binary_seconds(query).ok_or(Error::EpochOutOfRange)?;
        super::rtklib::product_query_epoch(time_scale, epoch)
    }

    fn eval_orbit_clock(
        &self,
        interpolation: Sp3InterpolationOptions,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        step_s: Option<f64>,
    ) -> Result<([f64; 3], Option<f64>)> {
        if !self.epochs_increasing {
            return Err(non_increasing_epochs());
        }
        let sat_data = self.satellites.get(&sat);
        let orbit_count = sat_data.map_or(0, |d| d.orbit_epoch_indices.len());
        let clock_count = sat_data.map_or(0, |d| d.clock_records.len());
        eval_product_orbit_clock(
            self.epochs.len(),
            |i| self.epochs[i],
            interpolation,
            sat,
            epoch,
            step_s,
            orbit_count,
            |i| sat_data.map_or(0, |d| d.orbit_epoch_indices[i] as usize),
            |i| sat_data.map_or([0.0; 3], |d| [d.pos_x_m[i], d.pos_y_m[i], d.pos_z_m[i]]),
            clock_count,
            |i| {
                sat_data.map_or(
                    ProductClockRecord {
                        epoch_index: 0,
                        clock_s: None,
                        clock_event: false,
                    },
                    |d| d.clock_records[i],
                )
            },
        )
    }

    fn eval_state(
        &self,
        interpolation: Sp3InterpolationOptions,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Result<Sp3State> {
        let ([x, y, z], clock_s) = self.eval_orbit_clock(interpolation, sat, epoch, None)?;
        let position =
            ItrfPositionM::new(x, y, z).map_err(|error| Error::InvalidInput(error.to_string()))?;
        Ok(Sp3State {
            position,
            clock_s,
            velocity: None,
            clock_rate_s_s: None,
            flags: Default::default(),
        })
    }
}

impl PreciseEphemerisInterpolant {
    pub(crate) fn supports_spp_rtklib_state(&self) -> bool {
        self.interpolation.has_default_gaps()
            && matches!(&self.backing, InterpolantBacking::Product(product)
                if product.gps_label && product.epochs_increasing)
    }

    pub(crate) fn spp_rtklib_state(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Option<crate::spp::RtklibPreciseState> {
        let InterpolantBacking::Product(product) = &self.backing else {
            return None;
        };
        if !self.supports_spp_rtklib_state() {
            return None;
        }
        let empty = ProductSatData::default();
        let data = product.satellites.get(&sat).unwrap_or(&empty);
        super::rtklib::CachedSppSatellite {
            epochs: &product.epochs,
            accuracy_epochs_s: &product.accuracy_epochs_s,
            orbit_indices: &data.orbit_epoch_indices,
            clocks: &data.clock_records,
            position_variance_m2: &data.position_variance_m2,
            clock_variance_m2: &data.clock_variance_m2,
            clock_nodes: &data.acc_clock_nodes,
            spp_nodes: &product.spp_nodes,
        }
        .state(sat, epoch, |i| {
            [data.pos_x_m[i], data.pos_y_m[i], data.pos_z_m[i]]
        })
    }

    /// Build a cached interpolant from a parsed SP3 product.
    ///
    /// Retains the product's epoch axis, metre-scaled orbit nodes, linear clock
    /// records, and record accuracy so that evaluation reproduces the parsed
    /// [`Sp3`] default bit for bit.
    pub fn from_sp3(source: &Sp3) -> Self {
        Self {
            time_scale: source.header.time_scale,
            backing: InterpolantBacking::Product(ProductInterpolantData::from_sp3(source)),
            interpolation: source.interpolation_options(),
            sample_axis: SampleAxis::plain(source.header.time_scale),
        }
    }

    /// Rebuild the product orbit and linear clock interpolant from SP3 samples.
    ///
    /// Samples must share a time scale and arrive in epoch order within each
    /// satellite. Split civil labels retain their fractions and leap seconds.
    /// With all product epochs and satellite records represented, this
    /// reproduces the parsed product's default positions and clocks. Extracted
    /// samples omit clock-only records, epochs without positions and record
    /// accuracy, so those products require [`Self::from_sp3`] for full fidelity.
    pub fn from_sp3_samples(
        samples: impl IntoIterator<Item = PreciseEphemerisSample>,
    ) -> core::result::Result<Self, PreciseInterpolantError> {
        Ok(Self::from_product_samples(
            samples.into_iter().map(|sample| (sample, None)),
            false,
        )?)
    }

    pub(super) fn from_product_samples(
        samples: impl IntoIterator<
            Item = (
                PreciseEphemerisSample,
                Option<PreciseEphemerisAccuracySample>,
            ),
        >,
        require_sample_series: bool,
    ) -> core::result::Result<Self, PreciseSamplesError> {
        let mut samples = samples.into_iter().peekable();
        let time_scale = samples
            .peek()
            .ok_or(PreciseSamplesError::Empty)?
            .0
            .epoch
            .scale;
        Ok(Self {
            time_scale,
            backing: InterpolantBacking::Product(ProductInterpolantData::from_samples(
                time_scale,
                samples,
                require_sample_series,
            )?),
            interpolation: Sp3InterpolationOptions::default(),
            sample_axis: SampleAxis::plain(time_scale),
        })
    }

    /// Build a cached interpolant from precise samples.
    ///
    /// Uses the product orbit and linear clock interpolation rules of
    /// [`PreciseEphemerisSamples::from_samples`].
    pub fn from_samples(
        samples: impl IntoIterator<Item = PreciseEphemerisSample>,
    ) -> core::result::Result<Self, PreciseInterpolantError> {
        Ok(PreciseEphemerisSamples::from_samples(samples)?.into_interpolant())
    }

    /// Build a cached interpolant from samples and aligned accuracy sidecars.
    pub fn from_samples_with_accuracy(
        samples: impl IntoIterator<Item = PreciseEphemerisSample>,
        accuracy: impl IntoIterator<Item = PreciseEphemerisAccuracySample>,
    ) -> core::result::Result<Self, PreciseInterpolantError> {
        Ok(
            PreciseEphemerisSamples::from_samples_with_accuracy(samples, accuracy)?
                .into_interpolant(),
        )
    }

    /// Build a cached interpolant from an existing sample-backed source.
    ///
    /// Preserves the source's interpolation options and clock model.
    pub fn from_precise_ephemeris_samples(source: &PreciseEphemerisSamples) -> Self {
        source.interpolant().clone()
    }

    pub(super) fn from_cubic_series(
        sample_axis: SampleAxis,
        time_scale: TimeScale,
        nodes: BTreeMap<GnssSatelliteId, PreciseSatSeries>,
    ) -> Self {
        Self {
            time_scale,
            backing: InterpolantBacking::Samples(
                nodes
                    .into_iter()
                    .map(|(sat, series)| (sat, FittedPreciseSatSeries::new(series)))
                    .collect(),
            ),
            interpolation: Sp3InterpolationOptions::default(),
            sample_axis,
        }
    }

    /// The time scale of the source epochs used to build this handle.
    pub fn time_scale(&self) -> TimeScale {
        self.time_scale
    }

    /// The interpretation policy this handle reads its node series with.
    ///
    /// Copied from the source product or samples at build time, and written
    /// into a store built from this handle.
    pub fn interpolation_options(&self) -> Sp3InterpolationOptions {
        self.interpolation
    }

    pub(crate) fn accuracy_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> f64 {
        self.accuracy_variance(sat, query, None)
    }

    pub(crate) fn accuracy_variance_at_j2000_seconds(
        &self,
        sat: GnssSatelliteId,
        query: f64,
    ) -> f64 {
        ExactEpoch::from_binary_j2000_seconds(query).map_or(0.0, |epoch| {
            self.accuracy_variance(sat, &epoch, Some(query))
        })
    }

    fn accuracy_variance(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
        scalar: Option<f64>,
    ) -> f64 {
        match &self.backing {
            InterpolantBacking::Product(product) => {
                let Some(sat_data) = product.satellites.get(&sat) else {
                    return 0.0;
                };
                let epoch = match scalar {
                    Some(seconds) => product.scalar_epoch(self.time_scale, seconds),
                    None => RtklibEpoch::from_epoch_query(query)
                        .ok_or(Error::EpochOutOfRange)
                        .and_then(|epoch| self.product_query_epoch(epoch)),
                };
                let Ok(epoch) = epoch else {
                    return 0.0;
                };
                if !product.epochs_increasing {
                    return 0.0;
                }
                product_variance_m2(
                    product.epochs.len(),
                    |slot| product.epochs[slot],
                    self.interpolation,
                    epoch,
                    sat_data.orbit_epoch_indices.len(),
                    |node| sat_data.orbit_epoch_indices[node] as usize,
                    |node| sat_data.position_variance_m2[node].map(peph_orbit_std_m),
                    |slot| {
                        product_clock_std_s(
                            slot,
                            &sat_data.clock_records,
                            &product.accuracy_epochs_s,
                            &sat_data.acc_clock_nodes,
                            &sat_data.clock_variance_m2,
                        )
                    },
                )
            }
            InterpolantBacking::Samples(nodes) => {
                let Some(fitted) = nodes.get(&sat) else {
                    return 0.0;
                };
                let Ok(query) = self.sample_axis.epoch_query(query) else {
                    return 0.0;
                };
                sample_variance_m2(
                    sat,
                    &fitted.series.x,
                    |index| fitted.series.positions_m[index],
                    &fitted.series.position_variance_m2,
                    &fitted.series.clk,
                    &fitted.series.clock_variance_m2,
                    &query,
                    self.interpolation,
                )
            }
        }
    }

    /// Return the handle with a different interpretation policy.
    #[must_use]
    pub fn with_interpolation_options(mut self, options: Sp3InterpolationOptions) -> Self {
        self.interpolation = options;
        self
    }

    pub(super) fn backing(&self) -> &InterpolantBacking {
        &self.backing
    }

    /// The satellites this handle can interpolate, in ascending order.
    pub fn satellites(&self) -> impl Iterator<Item = GnssSatelliteId> + '_ {
        match &self.backing {
            InterpolantBacking::Product(product) => SatKeyIter::Product(product.satellites.keys()),
            InterpolantBacking::Samples(nodes) => SatKeyIter::Samples(nodes.keys()),
        }
    }

    fn product_query_epoch(&self, epoch: RtklibEpoch) -> Result<RtklibEpoch> {
        super::rtklib::product_query_epoch(self.time_scale, epoch)
    }

    /// Interpolate the state of `sat` at an arbitrary J2000-second epoch.
    ///
    /// For handles built from a parsed [`Sp3`], values and errors match
    /// [`Sp3::position_at_j2000_seconds`] bit for bit. For sample-backed
    /// handles, values and errors match
    /// [`PreciseEphemerisSamples::position_at_j2000_seconds`].
    ///
    /// An epoch before the first or after the last position record of `sat` is refused
    /// with [`Error::EpochOutOfRange`] unless
    /// [`Sp3InterpolationOptions::with_extrapolate`] states extrapolation.
    pub fn position_at_j2000_seconds(&self, sat: GnssSatelliteId, query: f64) -> Result<Sp3State> {
        let state = self.state_at_j2000_seconds(sat, query)?;
        if !self.interpolation.extrapolate() && self.is_extrapolated_at_j2000_seconds(sat, query) {
            return Err(Error::EpochOutOfRange);
        }
        Ok(state)
    }

    /// Whether `sat` has position records and `query` lies before the first or after the
    /// last of them.
    pub(crate) fn is_extrapolated_at_j2000_seconds(
        &self,
        sat: GnssSatelliteId,
        query: f64,
    ) -> bool {
        match &self.backing {
            InterpolantBacking::Product(product) => product
                .scalar_epoch(self.time_scale, query)
                .is_ok_and(|epoch| self.is_outside_records(sat, epoch, 0.0)),
            InterpolantBacking::Samples(_) => {
                RtklibEpoch::from_binary_seconds(self.sample_axis.scalar(query))
                    .is_some_and(|epoch| self.is_outside_records(sat, epoch, 0.0))
            }
        }
    }

    /// `state`, or the refusal of a query outside the records of `sat` where the options
    /// do not state extrapolation.
    fn within_records(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        split_rounding_s: f64,
        state: Sp3State,
    ) -> Result<Sp3State> {
        if !self.interpolation.extrapolate()
            && self.is_outside_records(sat, epoch, split_rounding_s)
        {
            return Err(Error::EpochOutOfRange);
        }
        Ok(state)
    }

    /// Whether `sat` has position records and `epoch`, on the axis of the records, lies
    /// before the first or after the last of them by more than the rounding of the query
    /// ([`super::interp::is_outside_span`]).
    fn is_outside_records(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        split_rounding_s: f64,
    ) -> bool {
        let span = || match &self.backing {
            InterpolantBacking::Product(product) => {
                let indices = &product.satellites.get(&sat)?.orbit_epoch_indices;
                let node = |index: &u32| product.epochs.get(*index as usize).copied();
                indices
                    .first()
                    .and_then(node)
                    .zip(indices.last().and_then(node))
            }
            InterpolantBacking::Samples(series) => {
                let nodes = &series.get(&sat)?.series.x;
                let node = |second: &f64| RtklibEpoch::from_binary_seconds(*second);
                nodes
                    .first()
                    .and_then(node)
                    .zip(nodes.last().and_then(node))
            }
        };
        span().is_some_and(|(first, last)| {
            super::interp::is_outside_span(epoch, first, last, split_rounding_s)
        })
    }

    /// [`Self::position_at_j2000_seconds`], extrapolating outside the records of `sat`
    /// in any case, for the solves.
    pub(crate) fn state_at_j2000_seconds(
        &self,
        sat: GnssSatelliteId,
        query: f64,
    ) -> Result<Sp3State> {
        match &self.backing {
            InterpolantBacking::Product(product) => product.eval_state(
                self.interpolation,
                sat,
                product.scalar_epoch(self.time_scale, query)?,
            ),
            InterpolantBacking::Samples(nodes) => {
                let query = self.sample_axis.scalar(query);
                let epoch = sample_query(query)?;
                let fitted = nodes.get(&sat).ok_or(Error::UnknownSatellite(sat))?;
                let position = fitted.series.position(sat, epoch, self.interpolation)?;
                sample_state(
                    position,
                    interpolate_fitted_clock(&fitted.clock_arcs, query),
                )
            }
        }
    }

    /// Interpolate `sat` at an exact query in this interpolant's source time system.
    ///
    /// An epoch before the first or after the last position record of `sat` is refused
    /// with [`Error::EpochOutOfRange`] unless
    /// [`Sp3InterpolationOptions::with_extrapolate`] states extrapolation.
    pub fn position_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<Sp3State> {
        let state = self.state_at_epoch_query(sat, query)?;
        let on_axis = |query: &ExactEpochQuery| {
            RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)
        };
        let epoch = match &self.backing {
            InterpolantBacking::Product(_) => self.product_query_epoch(on_axis(query)?)?,
            InterpolantBacking::Samples(_) => {
                on_axis(self.sample_axis.epoch_query(query)?.as_ref())?
            }
        };
        self.within_records(sat, epoch, 0.0, state)
    }

    /// [`Self::position_at_epoch_query`], extrapolating outside the records of `sat` in
    /// any case, for the solves.
    pub(crate) fn state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<Sp3State> {
        match &self.backing {
            InterpolantBacking::Product(product) => {
                let epoch = RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)?;
                product.eval_state(self.interpolation, sat, self.product_query_epoch(epoch)?)
            }
            InterpolantBacking::Samples(nodes) => {
                let fitted = nodes.get(&sat).ok_or(Error::UnknownSatellite(sat))?;
                let query = self.sample_axis.epoch_query(query)?;
                let epoch = RtklibEpoch::from_epoch_query(&query).ok_or(Error::EpochOutOfRange)?;
                let position = fitted.series.position(sat, epoch, self.interpolation)?;
                sample_state(
                    position,
                    interpolate_fitted_clock_at_epoch_query(&fitted.clock_arcs, &query),
                )
            }
        }
    }

    /// Position of `sat` 1 ms after `t_j2000_s`, the second position RTKLIB `peph2pos`
    /// interpolates to form the satellite velocity.
    pub(crate) fn position_after_ephpos_step(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<[f64; 3]> {
        match &self.backing {
            InterpolantBacking::Product(product) => product
                .eval_orbit_clock(
                    self.interpolation,
                    sat,
                    product.scalar_epoch(self.time_scale, t_j2000_s)?,
                    Some(crate::rinex_nav::EPHPOS_STEP_S),
                )
                .map(|(position, _)| position),
            InterpolantBacking::Samples(nodes) => {
                let fitted = nodes.get(&sat).ok_or(Error::UnknownSatellite(sat))?;
                let epoch = sample_query(self.sample_axis.scalar(t_j2000_s))?
                    .checked_add_seconds(crate::rinex_nav::EPHPOS_STEP_S)
                    .ok_or(Error::EpochOutOfRange)?;
                fitted.series.position(sat, epoch, self.interpolation)
            }
        }
    }

    pub(crate) fn position_after_ephpos_step_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<[f64; 3]> {
        match &self.backing {
            InterpolantBacking::Product(product) => {
                let epoch = RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)?;
                product
                    .eval_orbit_clock(
                        self.interpolation,
                        sat,
                        self.product_query_epoch(epoch)?,
                        Some(crate::rinex_nav::EPHPOS_STEP_S),
                    )
                    .map(|(position, _)| position)
            }
            InterpolantBacking::Samples(nodes) => {
                let epoch =
                    RtklibEpoch::from_epoch_query(self.sample_axis.epoch_query(query)?.as_ref())
                        .ok_or(Error::EpochOutOfRange)?
                        .checked_add_seconds(crate::rinex_nav::EPHPOS_STEP_S)
                        .ok_or(Error::EpochOutOfRange)?;
                let fitted = nodes.get(&sat).ok_or(Error::UnknownSatellite(sat))?;
                fitted.series.position(sat, epoch, self.interpolation)
            }
        }
    }

    /// Interpolate the state of `sat` at an arbitrary [`Instant`].
    ///
    /// The query instant must use the same time scale as the source used to
    /// build this handle.
    pub fn position(&self, sat: GnssSatelliteId, epoch: Instant) -> Result<Sp3State> {
        if epoch.scale != self.time_scale {
            return Err(Error::InvalidInput(format!(
                "precise-interpolant query time scale {} does not match source time scale {}",
                epoch.scale.abbrev(),
                self.time_scale.abbrev()
            )));
        }
        let split_rounding_s = super::interp::split_rounding_s(&epoch);
        let (query, state) = match &self.backing {
            InterpolantBacking::Product(product) => {
                let query = product_instant_epoch(self.time_scale, epoch)?;
                (query, product.eval_state(self.interpolation, sat, query)?)
            }
            InterpolantBacking::Samples(nodes) => {
                let (epoch, query) = self.sample_axis.instant(epoch)?;
                let fitted = nodes.get(&sat).ok_or(Error::UnknownSatellite(sat))?;
                let position = fitted.series.position(sat, epoch, self.interpolation)?;
                let clock = interpolate_fitted_clock(&fitted.clock_arcs, query);
                (epoch, sample_state(position, clock)?)
            }
        };
        self.within_records(sat, query, split_rounding_s, state)
    }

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
        _selection_j2000_s: f64,
    ) -> core::result::Result<[f64; 3], ObservablesError> {
        crate::sp3::peph2pos_velocity(self.state_at_epoch_query(sat, epoch), || {
            self.position_after_ephpos_step_at_epoch_query(sat, epoch)
        })
        .map_err(ObservablesError::Ephemeris)
        .and_then(crate::observables::validated_velocity)
    }
}
