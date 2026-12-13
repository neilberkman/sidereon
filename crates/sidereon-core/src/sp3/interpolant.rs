//! Cached precise-ephemeris interpolant.

use std::collections::{btree_map, BTreeMap};

use crate::astro::time::model::{Instant, TimeScale};
use crate::astro::time::{ExactEpochQuery, RtklibEpoch};
use crate::frame::ItrfPositionM;
use crate::id::GnssSatelliteId;
use crate::observables::{
    ObservableEphemerisSource, ObservableState, ObservableStateBatch, ObservablesError,
};
use crate::sp3::interp::{
    fit_clock_spline_arcs, instant_to_j2000_seconds, interpolate_fitted_clock,
    interpolate_fitted_clock_at_epoch_query, sample_query, sample_state, sample_variance_m2,
    sp3_epoch_j2000_seconds, ClockSplineArc, PreciseSatSeries, Sp3InterpolationOptions,
};
use crate::sp3::rtklib::{
    eval_product_orbit_clock, non_increasing_epochs, peph_orbit_std_m, product_clock_std_s,
    product_instant_epoch, product_variance_m2, readsp3b_clock_variance, readsp3b_orbit_variance,
    ProductClockRecord,
};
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
/// [`Self::from_samples_with_accuracy`], or
/// [`Self::from_precise_ephemeris_samples`] keep the sample-backed recipe
/// (whole-second metre Neville orbit interpolation and per-arc cubic clock
/// splines), matching [`PreciseEphemerisSamples`] bit for bit.
#[derive(Debug, Clone, PartialEq)]
pub struct PreciseEphemerisInterpolant {
    time_scale: TimeScale,
    pub(super) backing: InterpolantBacking,
    pub(super) interpolation: Sp3InterpolationOptions,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum InterpolantBacking {
    Product(ProductInterpolantData),
    Samples(BTreeMap<GnssSatelliteId, FittedPreciseSatSeries>),
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ProductInterpolantData {
    pub(super) epochs_increasing: bool,
    pub(super) epochs: Vec<RtklibEpoch>,
    pub(super) accuracy_epochs_s: Vec<f64>,
    pub(super) satellites: BTreeMap<GnssSatelliteId, ProductSatData>,
}

#[derive(Debug, Clone, PartialEq)]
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
                epochs_increasing: false,
                epochs: Vec::new(),
                accuracy_epochs_s: Vec::new(),
                satellites: BTreeMap::new(),
            };
        };

        let mut epochs = Vec::with_capacity(product_epochs.len());
        let mut accuracy_epochs_s: Vec<f64> = Vec::with_capacity(product_epochs.len());
        let mut raw_indices = Vec::with_capacity(product_epochs.len());
        let mut satellites: BTreeMap<GnssSatelliteId, ProductSatData> = BTreeMap::new();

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
                let Some([x_m, y_m, z_m]) = source.orbit_node(raw_idx, sat, false) else {
                    continue;
                };
                let entry = satellites.entry(sat).or_insert_with(|| ProductSatData {
                    orbit_epoch_indices: Vec::new(),
                    pos_x_m: Vec::new(),
                    pos_y_m: Vec::new(),
                    pos_z_m: Vec::new(),
                    position_variance_m2: Vec::new(),
                    clock_records: Vec::new(),
                    acc_clock_nodes: Vec::new(),
                    clock_variance_m2: Vec::new(),
                });
                entry.orbit_epoch_indices.push(slot as u32);
                entry.pos_x_m.push(x_m);
                entry.pos_y_m.push(y_m);
                entry.pos_z_m.push(z_m);

                // The variances of the deviations RTKLIB `readsp3b` stores
                // for the record's codes, which evaluation recovers exactly.
                let codes = source
                    .record_accuracy_codes(sat, raw_idx)
                    .ok()
                    .and_then(|record| record.p);
                entry.position_variance_m2.push(codes.map_or(
                    [Sp3AccuracyValue::Unknown; 3],
                    |group| {
                        group.axis_exponents.map(|exponent| {
                            readsp3b_orbit_variance(exponent, group.position_velocity_base)
                        })
                    },
                ));
                if let Some(clk_us) = raw.clock_us {
                    entry.acc_clock_nodes.push((acc_s, clk_us, raw.clock_event));
                    entry.clock_variance_m2.push(codes.map_or(
                        Sp3AccuracyValue::Unknown,
                        |group| {
                            readsp3b_clock_variance(group.clock_exponent, group.clock_rate_base)
                        },
                    ));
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

        Self {
            epochs_increasing: true,
            epochs,
            accuracy_epochs_s,
            satellites,
        }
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

fn map_query_input(error: validate::FieldError) -> Error {
    Error::InvalidInput(format!("{} {}", error.field(), error.reason()))
}

impl PreciseEphemerisInterpolant {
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
        }
    }

    /// Build a cached interpolant from precise samples.
    ///
    /// This validates samples through [`PreciseEphemerisSamples::from_samples`]
    /// and uses the sample-backed whole-second metre Neville and per-arc
    /// cubic clock spline recipe.
    pub fn from_samples(
        samples: impl IntoIterator<Item = PreciseEphemerisSample>,
    ) -> core::result::Result<Self, PreciseInterpolantError> {
        let source = PreciseEphemerisSamples::from_samples(samples)?;
        Ok(Self::from_precise_ephemeris_samples(&source))
    }

    /// Build a cached interpolant from samples and aligned accuracy sidecars.
    pub fn from_samples_with_accuracy(
        samples: impl IntoIterator<Item = PreciseEphemerisSample>,
        accuracy: impl IntoIterator<Item = PreciseEphemerisAccuracySample>,
    ) -> core::result::Result<Self, PreciseInterpolantError> {
        let source = PreciseEphemerisSamples::from_samples_with_accuracy(samples, accuracy)?;
        Ok(Self::from_precise_ephemeris_samples(&source))
    }

    /// Build a cached interpolant from an existing sample-backed source.
    ///
    /// Keeps the sample-backed whole-second metre Neville orbit and per-arc
    /// cubic clock spline recipe, matching [`PreciseEphemerisSamples`] bit for
    /// bit.
    pub fn from_precise_ephemeris_samples(source: &PreciseEphemerisSamples) -> Self {
        Self {
            time_scale: source.time_scale(),
            backing: InterpolantBacking::Samples(
                source
                    .node_series()
                    .iter()
                    .map(|(&sat, series)| (sat, FittedPreciseSatSeries::new(series.clone())))
                    .collect(),
            ),
            interpolation: source.interpolation_options(),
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
        match &self.backing {
            InterpolantBacking::Product(product) => {
                let Some(sat_data) = product.satellites.get(&sat) else {
                    return 0.0;
                };
                let Some(epoch) = RtklibEpoch::from_epoch_query(query) else {
                    return 0.0;
                };
                let Ok(epoch) = self.product_query_epoch(epoch) else {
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
                sample_variance_m2(
                    sat,
                    &fitted.series.x,
                    |index| fitted.series.positions_m[index],
                    &fitted.series.position_variance_m2,
                    &fitted.series.clk,
                    &fitted.series.clock_variance_m2,
                    query,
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
    pub fn position_at_j2000_seconds(&self, sat: GnssSatelliteId, query: f64) -> Result<Sp3State> {
        match &self.backing {
            InterpolantBacking::Product(product) => {
                validate::finite(query, "query_j2000_s").map_err(map_query_input)?;
                let epoch =
                    RtklibEpoch::from_binary_seconds(query).ok_or(Error::EpochOutOfRange)?;
                product.eval_state(self.interpolation, sat, self.product_query_epoch(epoch)?)
            }
            InterpolantBacking::Samples(nodes) => {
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
    pub fn position_at_epoch_query(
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
                let epoch = RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)?;
                let position = fitted.series.position(sat, epoch, self.interpolation)?;
                sample_state(
                    position,
                    interpolate_fitted_clock_at_epoch_query(&fitted.clock_arcs, query),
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
            InterpolantBacking::Product(product) => {
                let epoch =
                    RtklibEpoch::from_binary_seconds(t_j2000_s).ok_or(Error::EpochOutOfRange)?;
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
                let fitted = nodes.get(&sat).ok_or(Error::UnknownSatellite(sat))?;
                let epoch = sample_query(t_j2000_s)?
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
                let epoch = RtklibEpoch::from_epoch_query(query)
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
        if let InterpolantBacking::Product(product) = &self.backing {
            let query = product_instant_epoch(self.time_scale, epoch)?;
            return product.eval_state(self.interpolation, sat, query);
        }
        let query = instant_to_j2000_seconds(&epoch).ok_or(Error::EpochOutOfRange)?;
        if let InterpolantBacking::Samples(nodes) = &self.backing {
            let fitted = nodes.get(&sat).ok_or(Error::UnknownSatellite(sat))?;
            let epoch = RtklibEpoch::from_instant(epoch).ok_or(Error::EpochOutOfRange)?;
            let position = fitted.series.position(sat, epoch, self.interpolation)?;
            return sample_state(
                position,
                interpolate_fitted_clock(&fitted.clock_arcs, query),
            );
        }
        self.position_at_j2000_seconds(sat, query)
    }

    /// ECEF states for parallel satellite and epoch arrays.
    ///
    /// This is the same output contract as
    /// [`ObservableEphemerisSource::observable_states_at_j2000_s`].
    pub fn observable_states_at_j2000_s(
        &self,
        satellites: &[GnssSatelliteId],
        epochs_j2000_s: &[f64],
    ) -> core::result::Result<ObservableStateBatch, ObservablesError> {
        <Self as ObservableEphemerisSource>::observable_states_at_j2000_s(
            self,
            satellites,
            epochs_j2000_s,
        )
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
        <Self as ObservableEphemerisSource>::observable_states_at_shared_j2000_s(
            self,
            satellites,
            epoch_j2000_s,
        )
    }
}

impl ObservableEphemerisSource for PreciseEphemerisInterpolant {
    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> core::result::Result<ObservableState, ObservablesError> {
        let state = self
            .position_at_j2000_seconds(sat, t_j2000_s)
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
        crate::sp3::peph2pos_clock_relativity(
            self.position_at_j2000_seconds(sat, t_j2000_s),
            || self.position_after_ephpos_step(sat, t_j2000_s),
        )
    }

    /// The `peph2pos` satellite velocity: the positions at `t_j2000_s` and 1 ms later,
    /// differenced over 1 ms.
    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<core::result::Result<[f64; 3], ObservablesError>> {
        Some(
            crate::sp3::peph2pos_velocity(self.position_at_j2000_seconds(sat, t_j2000_s), || {
                self.position_after_ephpos_step(sat, t_j2000_s)
            })
            .map_err(ObservablesError::Ephemeris),
        )
    }
}
