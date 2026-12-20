//! One satellite's records gathered from a series of SP3 products.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::astro::time::model::{Instant, TimeScale};
use crate::id::GnssSatelliteId;
use crate::sp3::{Sp3, Sp3Flags};

use super::{SatelliteEventError, SatelliteSelection};

/// One record of one satellite in one product of the series.
#[derive(Debug, Clone, Copy)]
pub(super) struct SeriesRecord {
    /// Epoch, seconds since J2000 in the series time scale.
    pub(super) epoch_s: f64,
    /// The same epoch as the product holds it.
    pub(super) instant: Instant,
    /// ECEF position, meters, when the record carries an orbit.
    pub(super) position_m: Option<[f64; 3]>,
    /// Clock, seconds, when the record carries one.
    pub(super) clock_s: Option<f64>,
    /// The record's flags.
    pub(super) flags: Sp3Flags,
    /// Rank of the product in the series, in order of first epoch.
    pub(super) product: usize,
}

/// The epochs of one product and the interval its header states.
#[derive(Debug, Clone)]
pub(super) struct ProductAxis {
    /// Distinct finite epochs in ascending order, seconds since J2000.
    pub(super) epochs_s: Vec<f64>,
    /// Header epoch interval, seconds, when it is a positive finite number.
    pub(super) interval_s: Option<f64>,
}

/// Every selected satellite's records over the series.
#[derive(Debug, Clone)]
pub(super) struct ProductSeries {
    pub(super) time_scale: TimeScale,
    /// One axis per product, in series order.
    pub(super) axes: Vec<ProductAxis>,
    /// Records by satellite, ordered by epoch and then by product rank.
    pub(super) satellites: BTreeMap<GnssSatelliteId, Vec<SeriesRecord>>,
}

fn cmp_option_f64(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => x.total_cmp(&y),
    }
}

fn cmp_option_vec3(a: Option<[f64; 3]>, b: Option<[f64; 3]>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(x), Some(y)) => x[0]
            .total_cmp(&y[0])
            .then_with(|| x[1].total_cmp(&y[1]))
            .then_with(|| x[2].total_cmp(&y[2])),
    }
}

fn flags_key(flags: Sp3Flags) -> (bool, bool, bool, bool) {
    (
        flags.clock_event,
        flags.clock_predicted,
        flags.maneuver,
        flags.orbit_predicted,
    )
}

fn cmp_collected_record(
    a: &(GnssSatelliteId, SeriesRecord),
    b: &(GnssSatelliteId, SeriesRecord),
) -> Ordering {
    a.1.epoch_s
        .total_cmp(&b.1.epoch_s)
        .then_with(|| a.0.cmp(&b.0))
        .then_with(|| cmp_option_vec3(a.1.position_m, b.1.position_m))
        .then_with(|| cmp_option_f64(a.1.clock_s, b.1.clock_s))
        .then_with(|| flags_key(a.1.flags).cmp(&flags_key(b.1.flags)))
}

struct CollectedProduct<'a> {
    first_epoch: f64,
    last_epoch: f64,
    product: &'a Sp3,
    axis: ProductAxis,
    records: Vec<(GnssSatelliteId, SeriesRecord)>,
}

fn cmp_collected_product(a: &CollectedProduct<'_>, b: &CollectedProduct<'_>) -> Ordering {
    a.first_epoch
        .total_cmp(&b.first_epoch)
        .then_with(|| a.last_epoch.total_cmp(&b.last_epoch))
        .then_with(|| a.product.epoch_count().cmp(&b.product.epoch_count()))
        .then_with(|| {
            a.product
                .header
                .epoch_interval_s
                .total_cmp(&b.product.header.epoch_interval_s)
        })
        .then_with(|| a.product.header.agency.cmp(&b.product.header.agency))
        .then_with(|| {
            a.product
                .header
                .orbit_type
                .cmp(&b.product.header.orbit_type)
        })
        .then_with(|| {
            a.product
                .header
                .coordinate_system
                .cmp(&b.product.header.coordinate_system)
        })
        .then_with(|| a.product.header.data_used.cmp(&b.product.header.data_used))
        .then_with(|| a.product.header.file_type.cmp(&b.product.header.file_type))
        .then_with(|| a.axis.epochs_s.len().cmp(&b.axis.epochs_s.len()))
        .then_with(|| {
            for (ea, eb) in a.axis.epochs_s.iter().zip(&b.axis.epochs_s) {
                let ord = ea.total_cmp(eb);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        })
        .then_with(|| a.records.len().cmp(&b.records.len()))
        .then_with(|| {
            for (ra, rb) in a.records.iter().zip(&b.records) {
                let ord = cmp_collected_record(ra, rb);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        })
}

/// Gather the records of the selected satellites from `products`.
///
/// The products are ranked by their first epoch (and deterministically by span,
/// header and content on ties), so the series order does not depend on the
/// order of the slice. All of them must share one header time scale.
pub(super) fn collect(
    products: &[&Sp3],
    selection: &SatelliteSelection,
) -> Result<ProductSeries, SatelliteEventError> {
    let first = products.first().ok_or(SatelliteEventError::NoProducts)?;
    let time_scale = first.header.time_scale;
    for product in products {
        if product.header.time_scale != time_scale {
            return Err(SatelliteEventError::MixedTimeScales {
                first: time_scale,
                other: product.header.time_scale,
            });
        }
    }

    let mut collected: Vec<CollectedProduct<'_>> = Vec::with_capacity(products.len());
    for &product in products {
        let interval = product.header.epoch_interval_s;
        let mut epochs_s = Vec::with_capacity(product.epoch_count());
        let mut records = Vec::new();
        for idx in 0..product.epoch_count() {
            let epoch = product.epoch_j2000_second_at(idx).filter(|s| s.is_finite());
            let (Some(epoch_s), Some(&instant)) = (epoch, product.epochs.get(idx)) else {
                continue;
            };
            epochs_s.push(epoch_s);
            if let Ok(states) = product.states_at(idx) {
                for (&satellite, state) in states {
                    if selection.contains(satellite) {
                        let position = state.position.as_array();
                        let position_m = position.iter().all(|v| v.is_finite()).then_some(position);
                        records.push((
                            satellite,
                            SeriesRecord {
                                epoch_s,
                                instant,
                                position_m,
                                clock_s: state.clock_s.filter(|clock_s| clock_s.is_finite()),
                                flags: state.flags,
                                product: 0,
                            },
                        ));
                    }
                }
            }
            if let Ok(clocks) = product.clock_records_at(idx) {
                for (&satellite, record) in clocks {
                    if selection.contains(satellite) {
                        records.push((
                            satellite,
                            SeriesRecord {
                                epoch_s,
                                instant,
                                position_m: None,
                                clock_s: record.clock_s.is_finite().then_some(record.clock_s),
                                flags: record.flags,
                                product: 0,
                            },
                        ));
                    }
                }
            }
        }
        epochs_s.sort_by(f64::total_cmp);
        epochs_s.dedup();
        records.sort_by(cmp_collected_record);
        let first_epoch = epochs_s.first().copied().unwrap_or(f64::INFINITY);
        let last_epoch = epochs_s.last().copied().unwrap_or(f64::NEG_INFINITY);
        collected.push(CollectedProduct {
            first_epoch,
            last_epoch,
            product,
            axis: ProductAxis {
                epochs_s,
                interval_s: (interval.is_finite() && interval > 0.0).then_some(interval),
            },
            records,
        });
    }
    collected.sort_by(cmp_collected_product);

    let mut axes = Vec::with_capacity(collected.len());
    let mut satellites: BTreeMap<GnssSatelliteId, Vec<SeriesRecord>> = BTreeMap::new();
    for (rank, product_data) in collected.into_iter().enumerate() {
        axes.push(product_data.axis);
        for (satellite, mut record) in product_data.records {
            record.product = rank;
            satellites.entry(satellite).or_default().push(record);
        }
    }
    for records in satellites.values_mut() {
        records.sort_by(|a, b| {
            a.epoch_s
                .total_cmp(&b.epoch_s)
                .then(a.product.cmp(&b.product))
        });
    }
    Ok(ProductSeries {
        time_scale,
        axes,
        satellites,
    })
}

/// Runs of consecutive flagged epochs of one satellite in each product, as
/// `(epoch before the run, last flagged epoch, flagged records)`.
///
/// A flag at an epoch places the event after the previous epoch of the product
/// and at or before the flagged one. For the first epoch of a product the
/// previous epoch is one header interval earlier, the last epoch of the
/// product before it in a continuous series.
pub(super) fn flag_runs(
    series: &ProductSeries,
    records: &[SeriesRecord],
    flagged: impl Fn(&Sp3Flags) -> bool,
) -> Vec<(f64, f64, usize)> {
    let mut runs = Vec::new();
    for (rank, axis) in series.axes.iter().enumerate() {
        let mut flagged_epochs: Vec<f64> = records
            .iter()
            .filter(|record| record.product == rank && flagged(&record.flags))
            .map(|record| record.epoch_s)
            .collect();
        if flagged_epochs.is_empty() {
            continue;
        }
        flagged_epochs.sort_by(f64::total_cmp);
        flagged_epochs.dedup();
        let mut run: Option<(f64, f64, usize)> = None;
        let mut previous: Option<f64> = None;
        for &epoch_s in &axis.epochs_s {
            let is_flagged = flagged_epochs
                .binary_search_by(|candidate| candidate.total_cmp(&epoch_s))
                .is_ok();
            match (&mut run, is_flagged) {
                (Some((_, last, count)), true) => {
                    *last = epoch_s;
                    *count += 1;
                }
                (None, true) => {
                    let before = previous
                        .or_else(|| {
                            axis.interval_s
                                .map(|interval| epoch_s - interval)
                                .filter(|before| before.is_finite())
                        })
                        .unwrap_or(epoch_s);
                    run = Some((before, epoch_s, 1));
                }
                (Some(_), false) => runs.extend(run.take()),
                (None, false) => {}
            }
            previous = Some(epoch_s);
        }
        runs.extend(run);
    }
    runs
}

/// The position record to keep at each epoch: an observed orbit before a
/// predicted one, then the later product.
pub(super) fn preferred_positions(records: &[SeriesRecord]) -> Vec<SeriesRecord> {
    preferred(
        records,
        |record| record.position_m.is_some(),
        |record| record.flags.orbit_predicted,
    )
}

/// The clock record to keep at each epoch: an observed clock before a
/// predicted one, then the later product.
pub(super) fn preferred_clocks(records: &[SeriesRecord]) -> Vec<SeriesRecord> {
    preferred(
        records,
        |record| record.clock_s.is_some(),
        |record| record.flags.clock_predicted,
    )
}

fn preferred(
    records: &[SeriesRecord],
    usable: impl Fn(&SeriesRecord) -> bool,
    predicted: impl Fn(&SeriesRecord) -> bool,
) -> Vec<SeriesRecord> {
    let mut kept: Vec<SeriesRecord> = Vec::new();
    for record in records.iter().filter(|record| usable(record)) {
        match kept.last_mut() {
            Some(held) if held.epoch_s == record.epoch_s => {
                // Records arrive in product order, so an equal candidate is
                // the later product.
                if !(predicted(record) && !predicted(held)) {
                    *held = *record;
                }
            }
            _ => kept.push(*record),
        }
    }
    kept
}

/// Earliest and latest epoch among the records matching `include`.
/// `records` is ascending by `epoch_s`.
pub(super) fn epoch_bounds(
    records: &[SeriesRecord],
    include: impl Fn(&SeriesRecord) -> bool,
) -> Option<(f64, f64)> {
    let mut epochs = records
        .iter()
        .filter(|record| include(record))
        .map(|record| record.epoch_s);
    let first = epochs.next()?;
    let last = epochs.next_back().unwrap_or(first);
    Some((first, last))
}

/// Smallest positive spacing of an ascending epoch list, seconds.
pub(super) fn nominal_spacing_s(epochs_s: &[f64]) -> Option<f64> {
    let spacing = epochs_s
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .filter(|spacing| *spacing > 0.0)
        .fold(f64::INFINITY, f64::min);
    spacing.is_finite().then_some(spacing)
}
