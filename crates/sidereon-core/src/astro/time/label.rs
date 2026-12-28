//! Whether a civil label and a count of seconds state one instant.

use super::civil::j2000_seconds_from_split;
use super::model::TimeScale;
use super::scales::timescale_offset_at_s;
use crate::constants::{J2000_JD, SECONDS_PER_DAY};

/// The time scales of the epoch labels in observation files.
const LABEL_SCALES: [TimeScale; 4] = [
    TimeScale::Gpst,
    TimeScale::Utc,
    TimeScale::Bdt,
    TimeScale::Tai,
];

/// Largest difference of two counts of seconds since J2000 that state one instant.
/// A label is often made of a Julian date in one double, whose spacing is 4.7e-5 s, and
/// a time scale offset applied to it rounds once more.
const SAME_INSTANT_S: f64 = 1.0e-4;

/// Whether an epoch label states the instant `t_j2000_s`.
///
/// `label_j2000_s` is the label counted in seconds since J2000 in its own time
/// scale, as [`j2000_seconds`](super::civil::j2000_seconds) counts a civil time.
/// `t_j2000_s` counts in `time_scale`. An epoch often carries both: the label of an
/// observation file, in GPS time, UTC, BeiDou time or TAI, and the receive time in
/// the time scale of the ephemeris. They agree if the label is `t_j2000_s` itself,
/// or if it is that instant in one of those four time scales. With `None` for a time
/// scale that is not known, `t_j2000_s` can be in any of the four or in GLONASS time.
///
/// Two counts within 1e-4 s are one instant, because a label made of a Julian date in
/// one double is rounded by up to 5e-5 s. TDB, TCG and TCB have no fixed offset to
/// the other scales, and agree within 0.01 s, 2 s and 45 s, by which they differ from
/// TT at most until the year 2060. Beside a leap second the offsets before and after
/// it are both accepted. `false` for a value that is not finite.
#[must_use]
pub fn label_states_time(
    label_j2000_s: f64,
    t_j2000_s: f64,
    time_scale: Option<TimeScale>,
) -> bool {
    states_within(label_j2000_s, t_j2000_s, time_scale, SAME_INSTANT_S)
}

/// [`label_states_time`] for a split Julian date, whose parts are rounded in days.
pub(crate) fn split_label_states_time(
    jd_whole: f64,
    jd_fraction: f64,
    t_j2000_s: f64,
    time_scale: Option<TimeScale>,
) -> bool {
    let label_j2000_s = j2000_seconds_from_split(jd_whole, jd_fraction);
    // A part on a half day is exact.
    let rounding_s = |part: f64| {
        if (2.0 * part).fract() == 0.0 {
            0.0
        } else {
            part.abs() * f64::EPSILON * SECONDS_PER_DAY
        }
    };
    let tolerance_s = SAME_INSTANT_S + rounding_s(jd_whole) + rounding_s(jd_fraction);
    states_within(label_j2000_s, t_j2000_s, time_scale, tolerance_s)
}

fn states_within(label_s: f64, t_s: f64, time_scale: Option<TimeScale>, tolerance_s: f64) -> bool {
    if !(label_s.is_finite() && t_s.is_finite()) {
        return false;
    }
    if (label_s - t_s).abs() <= tolerance_s {
        return true;
    }
    match time_scale {
        Some(scale) => states_in(label_s, t_s, scale, tolerance_s),
        None => LABEL_SCALES
            .into_iter()
            .chain([TimeScale::Glonasst])
            .any(|scale| states_in(label_s, t_s, scale, tolerance_s)),
    }
}

fn states_in(label_s: f64, t_s: f64, scale: TimeScale, tolerance_s: f64) -> bool {
    let (scale, drift_s) = match scale {
        TimeScale::Tdb => (TimeScale::Tt, 0.01),
        TimeScale::Tcg => (TimeScale::Tt, 2.0),
        TimeScale::Tcb => (TimeScale::Tt, 45.0),
        scale => (scale, 0.0),
    };
    // The leap seconds are those of the day of a UTC label. For a UTC receive time
    // they can be those before the label too, which is ahead of UTC, and a label with
    // the second 60 counts as the next day.
    let days = |seconds: f64| seconds / SECONDS_PER_DAY;
    let noon_of_label = (days(label_s) + 0.5).floor();
    [noon_of_label, days(label_s - 60.0)]
        .into_iter()
        .any(|day| {
            LABEL_SCALES.into_iter().any(|from| {
                timescale_offset_at_s(from, scale, J2000_JD + day)
                    .is_ok_and(|offset_s| (label_s + offset_s - t_s).abs() <= tolerance_s + drift_s)
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::time::civil::{j2000_seconds, split_julian_date};

    #[test]
    fn a_label_states_its_instant_in_the_scales_of_observation_files() {
        let t = j2000_seconds(2020, 6, 24, 12, 0, 30.0);
        let gpst = Some(TimeScale::Gpst);
        // GPST is 18 s ahead of UTC, 14 s ahead of BDT and 19 s behind TAI.
        for label in [t, t - 18.0, t - 14.0, t + 19.0] {
            assert!(label_states_time(label, t, gpst), "{}", label - t);
            assert!(label_states_time(label, t, None), "{}", label - t);
        }
        for label in [t - 1.0, t + 18.0, t + 14.0, t - 19.0, t + 3600.0] {
            assert!(!label_states_time(label, t, gpst), "{}", label - t);
        }
        // With no scale stated the time itself can be UTC, BDT, TAI or GLONASS time,
        // which is 3 h ahead of UTC.
        let glonasst = t - 10_800.0;
        for label in [t + 18.0, t + 14.0, t - 19.0, t + 37.0, glonasst] {
            assert!(label_states_time(label, t, None), "{}", label - t);
        }
        for label in [t - 1.0, t + 3600.0, 0.0] {
            assert!(!label_states_time(label, t, None), "{}", label - t);
        }
        // GPS time was 1 s behind UTC in 1979, counted back, and 2 s behind before.
        let midnight = j2000_seconds(1979, 1, 1, 0, 0, 0.0);
        assert!(label_states_time(midnight, midnight - 1.0, gpst));
        assert!(!label_states_time(midnight, midnight - 3.0, gpst));
        // The rounding of a Julian date in one double, and more than that.
        assert!(label_states_time(t + 4.7e-5, t, gpst));
        assert!(!label_states_time(t + 2.0e-4, t, gpst));
        // TT is 51.184 s ahead of GPST; TDB is within 0.01 s of TT.
        assert!(label_states_time(t, t + 51.184, Some(TimeScale::Tt)));
        assert!(!label_states_time(t, t + 51.186, Some(TimeScale::Tt)));
        assert!(label_states_time(t, t + 51.186, Some(TimeScale::Tdb)));
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(!label_states_time(bad, t, gpst));
            assert!(!label_states_time(t, bad, gpst));
        }
    }

    #[test]
    fn a_label_beside_a_leap_second_takes_the_offset_of_its_instant() {
        // 2016-12-31T23:59:60 UTC, counted as the next midnight, is
        // 2017-01-01T00:00:17 GPST; the second after it is 00:00:18.
        let midnight = j2000_seconds(2017, 1, 1, 0, 0, 0.0);
        let gpst = Some(TimeScale::Gpst);
        assert!(label_states_time(midnight, midnight + 17.0, gpst));
        assert!(label_states_time(midnight, midnight + 18.0, gpst));
        assert!(!label_states_time(midnight + 120.0, midnight + 137.0, gpst));
        // A GPST label for a receive time in UTC, 5 s before that leap second.
        assert!(label_states_time(
            midnight + 12.0,
            midnight - 5.0,
            Some(TimeScale::Utc)
        ));
    }

    #[test]
    fn a_split_julian_date_is_compared_to_its_own_rounding() {
        let t = j2000_seconds(2020, 6, 24, 12, 7, 30.0);
        let gpst = Some(TimeScale::Gpst);
        let (whole, fraction) = split_julian_date(2020, 6, 24, 12, 7, 30.0);
        assert!(split_label_states_time(whole, fraction, t, gpst));
        assert!(!split_label_states_time(whole, fraction, t + 2.0e-4, gpst));
        // The whole date in one double is rounded to 4e-5 s.
        assert!(split_label_states_time(whole + fraction, 0.0, t, gpst));
        assert!(!split_label_states_time(
            whole + fraction,
            0.0,
            t + 1.0e-3,
            gpst
        ));
        assert!(!split_label_states_time(whole, f64::NAN, t, gpst));
    }
}
