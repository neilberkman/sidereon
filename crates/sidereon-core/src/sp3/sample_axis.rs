//! The continuous node axis of a sample source with cubic clocks.

use std::borrow::Cow;

use crate::astro::time::civil::{gps_minus_utc_at, StatedEpoch};
use crate::astro::time::model::{Instant, TimeScale};
use crate::astro::time::{ExactEpochQuery, RtklibEpoch};
use crate::sp3::interp::{instant_to_j2000_seconds, precise_node_j2000_seconds_from_instant};
use crate::sp3::rtklib::uses_civil_leap_labels;
use crate::{Error, Result};

/// Seconds of the source's own scale from J2000, moved by the leap seconds since
/// the first node in UTC and GLONASST, so that `23:59:59`, `23:59:60` and
/// `00:00:00` are one second apart each. A source without a leap second among
/// its nodes and queries has the plain count of its scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct SampleAxis {
    scale: TimeScale,
    /// GPS - UTC in whole seconds at the first node; `None` for the plain count.
    base_s: Option<i64>,
}

impl SampleAxis {
    pub(super) const fn plain(scale: TimeScale) -> Self {
        Self {
            scale,
            base_s: None,
        }
    }

    /// The axis that `base_s` of a store header names.
    pub(super) const fn with_base(scale: TimeScale, base_s: i64) -> Self {
        Self {
            scale,
            base_s: Some(base_s),
        }
    }

    /// The axis that starts at the earliest of `epochs`.
    pub(super) fn starting_at_first(
        scale: TimeScale,
        epochs: impl Iterator<Item = Instant>,
    ) -> Self {
        if !uses_civil_leap_labels(scale) {
            return Self::plain(scale);
        }
        let first = epochs
            .filter_map(|epoch| {
                let count = RtklibEpoch::from_instant(epoch)?.parts().0;
                let label = epoch.leap_second().is_some();
                Some((count, !label))
            })
            .min();
        Self {
            scale,
            base_s: first.and_then(|(count, ordinary)| gps_minus_utc_at(scale, count, !ordinary)),
        }
    }

    /// The axis of a store that holds plain counts from `first` to `last`: one
    /// written before the axis was continuous has a leap second between them and
    /// keeps its plain count.
    pub(super) fn of_plain_nodes(scale: TimeScale, first: f64, last: f64) -> Self {
        let count = |node: f64| {
            let whole = RtklibEpoch::from_binary_seconds(node)?.parts().0;
            gps_minus_utc_at(scale, whole, false)
        };
        let (first, last) = (count(first), count(last));
        Self {
            scale,
            base_s: first.filter(|_| uses_civil_leap_labels(scale) && first == last),
        }
    }

    /// The header value of a store whose nodes a plain count cannot give back.
    pub(super) fn store_base(&self, first: f64, last: f64) -> Option<i64> {
        self.base_s
            .filter(|_| *self != Self::of_plain_nodes(self.scale, first, last))
    }

    /// Seconds to add to the count `whole` of the scale.
    fn shift_s(&self, whole: i64, label: bool) -> i64 {
        self.base_s
            .and_then(|base| Some(gps_minus_utc_at(self.scale, whole, label)? - base))
            .unwrap_or(0)
    }

    /// The node of a sample at `epoch`. The leap seconds are those before the second it
    /// states, as in [`Self::instant`]: the `f64` count of the last tenth of a
    /// microsecond before a leap second is that of the boundary after it.
    pub(super) fn node(&self, epoch: &Instant) -> Option<f64> {
        let count = precise_node_j2000_seconds_from_instant(epoch)?;
        let whole = RtklibEpoch::from_instant(*epoch)?.parts().0;
        Some(self.moved(count, self.shift_s(whole, epoch.leap_second().is_some())))
    }

    fn moved(&self, seconds: f64, shift_s: i64) -> f64 {
        if shift_s == 0 {
            seconds
        } else {
            seconds + shift_s as f64
        }
    }

    /// A query in plain seconds of the scale, which cannot name a `:60` label.
    pub(super) fn scalar(&self, query: f64) -> f64 {
        match RtklibEpoch::from_binary_seconds(query) {
            Some(epoch) => self.moved(query, self.shift_s(epoch.parts().0, false)),
            None => query,
        }
    }

    pub(super) fn epoch_query<'a>(
        &self,
        query: &'a ExactEpochQuery,
    ) -> Result<Cow<'a, ExactEpochQuery>> {
        if self.base_s.is_none() {
            return Ok(Cow::Borrowed(query));
        }
        let epoch = RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)?;
        match self.shift_s(epoch.parts().0, false) {
            0 => Ok(Cow::Borrowed(query)),
            shift_s => query
                .clone()
                .checked_add_binary_seconds(shift_s as f64)
                .map(Cow::Owned)
                .ok_or(Error::EpochOutOfRange),
        }
    }

    /// The position epoch and the clock query of an instant.
    pub(super) fn instant(&self, epoch: Instant) -> Result<(RtklibEpoch, f64)> {
        let query = instant_to_j2000_seconds(&epoch).ok_or(Error::EpochOutOfRange)?;
        let held = RtklibEpoch::from_instant(epoch).ok_or(Error::EpochOutOfRange)?;
        let label = matches!(epoch.stated(), StatedEpoch::LeapSecond(_));
        match self.shift_s(held.parts().0, label) {
            0 => Ok((held, query)),
            shift_s => Ok((
                held.checked_shift_seconds(shift_s)
                    .ok_or(Error::EpochOutOfRange)?,
                query + shift_s as f64,
            )),
        }
    }
}
