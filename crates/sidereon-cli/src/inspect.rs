//! The RINEX NAV summary shared by the `inspect` command and the MCP
//! `inspect_file` tool.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use serde_json::{json, Map, Value};
use sidereon::ephemeris::BroadcastEphemeris;
use sidereon_core::astro::time::{GnssWeekTow, TimeScale};

/// A RINEX NAV file as the broadcast store holds it: the records of each family,
/// what the reader reported while keeping them, and the reference times each family
/// covers in its own time scale.
#[derive(Debug)]
pub(crate) struct NavSummary {
    /// Keplerian records the store holds (`BroadcastEphemeris::records`).
    pub(crate) records: usize,
    /// GLONASS records the store holds.
    pub(crate) glonass_records: usize,
    /// SBAS records the store holds.
    pub(crate) sbas_records: usize,
    /// Distinct satellites of every family, sorted.
    pub(crate) satellites: Vec<String>,
    /// Distinct systems of every family, sorted.
    pub(crate) systems: Vec<String>,
    /// Blocks the reader could not read and left out (`BroadcastEphemeris::skipped`).
    pub(crate) skipped_records: usize,
    /// Departures from the format the reader read through
    /// (`BroadcastEphemeris::departures`).
    pub(crate) departures: usize,
    /// Reference-time coverage: one entry per Keplerian `toe` time scale, then
    /// GLONASS, then SBAS.
    pub(crate) coverage: Vec<NavCoverage>,
}

/// The record family a coverage entry describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NavFamily {
    /// Keplerian records, by `toe`.
    Keplerian,
    /// GLONASS records, by `toe_utc_j2000_s`.
    Glonass,
    /// SBAS records, by `t0_j2000_s`.
    Sbas,
}

/// One reference time of a coverage entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum CoverageTime {
    /// Week and seconds of week, the week counted from the scale's week-zero origin.
    WeekTow {
        /// Week number.
        week: u32,
        /// Seconds of week.
        tow_s: f64,
    },
    /// Seconds since J2000 (2000-01-01 12:00:00) in the scale.
    J2000 {
        /// Seconds since J2000.
        seconds: f64,
    },
}

/// The first and last reference times of one family in one time scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct NavCoverage {
    /// The record family.
    pub(crate) family: NavFamily,
    /// The time scale both reference times are stated in.
    pub(crate) scale: TimeScale,
    /// Records the entry covers.
    pub(crate) records: usize,
    /// Earliest reference time.
    pub(crate) first: CoverageTime,
    /// Latest reference time.
    pub(crate) last: CoverageTime,
}

impl NavSummary {
    pub(crate) fn new(nav: &BroadcastEphemeris) -> Self {
        let mut satellites = BTreeSet::new();
        let mut systems = BTreeSet::new();
        let mut toe_by_scale: Vec<(TimeScale, usize, GnssWeekTow, GnssWeekTow)> = Vec::new();
        for record in nav.records() {
            satellites.insert(record.satellite_id.to_string());
            systems.insert(record.satellite_id.system.to_string());
            // `toe` carries the week moved to within half a week of `toc`, in the
            // record's own scale, so each scale is ordered on its own week count.
            let toe = record.toe;
            match toe_by_scale
                .iter_mut()
                .find(|(scale, ..)| *scale == toe.system)
            {
                Some((_, count, first, last)) => {
                    *count += 1;
                    if week_tow_cmp(toe, *first) == Ordering::Less {
                        *first = toe;
                    }
                    if week_tow_cmp(toe, *last) == Ordering::Greater {
                        *last = toe;
                    }
                }
                None => toe_by_scale.push((toe.system, 1, toe, toe)),
            }
        }
        toe_by_scale.sort_by_key(|(scale, ..)| scale_rank(*scale));
        let mut coverage: Vec<NavCoverage> = toe_by_scale
            .into_iter()
            .map(|(scale, records, first, last)| NavCoverage {
                family: NavFamily::Keplerian,
                scale,
                records,
                first: CoverageTime::WeekTow {
                    week: first.week,
                    tow_s: first.tow_s,
                },
                last: CoverageTime::WeekTow {
                    week: last.week,
                    tow_s: last.tow_s,
                },
            })
            .collect();

        for record in nav.glonass_records() {
            satellites.insert(record.satellite_id.to_string());
            systems.insert(record.satellite_id.system.to_string());
        }
        coverage.extend(j2000_coverage(
            NavFamily::Glonass,
            TimeScale::Utc,
            nav.glonass_records()
                .iter()
                .map(|record| record.toe_utc_j2000_s),
        ));

        for record in nav.sbas_records() {
            satellites.insert(record.satellite_id.to_string());
            systems.insert(record.satellite_id.system.to_string());
        }
        coverage.extend(j2000_coverage(
            NavFamily::Sbas,
            TimeScale::Gpst,
            nav.sbas_records().iter().map(|record| record.t0_j2000_s()),
        ));

        Self {
            records: nav.records().len(),
            glonass_records: nav.glonass_records().len(),
            sbas_records: nav.sbas_records().len(),
            satellites: satellites.into_iter().collect(),
            systems: systems.into_iter().collect(),
            skipped_records: nav.skipped().len(),
            departures: nav.departures().len(),
            coverage,
        }
    }

    /// The coverage entries as one `span` text, `None` for a file with no record.
    pub(crate) fn span(&self) -> Option<String> {
        (!self.coverage.is_empty()).then(|| {
            self.coverage
                .iter()
                .map(NavCoverage::describe)
                .collect::<Vec<_>>()
                .join("; ")
        })
    }

    /// The summary as JSON object fields.
    pub(crate) fn json_fields(&self) -> Map<String, Value> {
        let mut fields = Map::new();
        fields.insert("records".into(), json!(self.records));
        fields.insert("glonass_records".into(), json!(self.glonass_records));
        fields.insert("sbas_records".into(), json!(self.sbas_records));
        fields.insert("satellite_count".into(), json!(self.satellites.len()));
        fields.insert("systems".into(), json!(self.systems));
        fields.insert("satellites".into(), json!(self.satellites));
        fields.insert("skipped_records".into(), json!(self.skipped_records));
        fields.insert("departures".into(), json!(self.departures));
        fields.insert(
            "coverage".into(),
            Value::Array(self.coverage.iter().map(NavCoverage::json).collect()),
        );
        fields
    }
}

impl NavFamily {
    fn name(self) -> &'static str {
        match self {
            NavFamily::Keplerian => "keplerian",
            NavFamily::Glonass => "glonass",
            NavFamily::Sbas => "sbas",
        }
    }
}

impl NavCoverage {
    /// Where the entry's times count from: the scale's week-zero date for a week and
    /// time of week, `J2000` for seconds since J2000.
    fn origin(&self) -> &'static str {
        match self.first {
            CoverageTime::WeekTow { .. } => week_origin(self.scale),
            CoverageTime::J2000 { .. } => "J2000",
        }
    }

    /// The entry as text naming its scale, its reference time and the origin its
    /// numbers count from, such as `BDT toe 857:295186.000 to 857:302386.000
    /// week:tow from 2006-01-01` or `SBAS GPST t0 707954400.000 to 707954528.000
    /// j2000_s`.
    pub(crate) fn describe(&self) -> String {
        let scale = self.scale.abbrev();
        let label = match self.family {
            NavFamily::Keplerian => format!("{scale} toe"),
            NavFamily::Glonass => format!("GLONASS {scale} toe"),
            NavFamily::Sbas => format!("SBAS {scale} t0"),
        };
        let unit = match self.first {
            CoverageTime::WeekTow { .. } => format!("week:tow from {}", self.origin()),
            CoverageTime::J2000 { .. } => "j2000_s".to_string(),
        };
        format!(
            "{label} {} to {} {unit}",
            describe_time(self.first),
            describe_time(self.last)
        )
    }

    fn json(&self) -> Value {
        json!({
            "family": self.family.name(),
            "scale": self.scale.abbrev(),
            "origin": self.origin(),
            "records": self.records,
            "first": time_json(self.first),
            "last": time_json(self.last),
        })
    }
}

fn j2000_coverage(
    family: NavFamily,
    scale: TimeScale,
    times: impl Iterator<Item = f64>,
) -> Option<NavCoverage> {
    let mut span: Option<(usize, f64, f64)> = None;
    for time in times {
        span = Some(match span {
            None => (1, time, time),
            Some((count, first, last)) => (
                count + 1,
                if time.total_cmp(&first) == Ordering::Less {
                    time
                } else {
                    first
                },
                if time.total_cmp(&last) == Ordering::Greater {
                    time
                } else {
                    last
                },
            ),
        });
    }
    span.map(|(records, first, last)| NavCoverage {
        family,
        scale,
        records,
        first: CoverageTime::J2000 { seconds: first },
        last: CoverageTime::J2000 { seconds: last },
    })
}

/// Order two normalized week/TOW values of one scale: by week, then by seconds of
/// week, which lie in `[0, 604800)`.
fn week_tow_cmp(a: GnssWeekTow, b: GnssWeekTow) -> Ordering {
    a.week.cmp(&b.week).then(a.tow_s.total_cmp(&b.tow_s))
}

fn scale_rank(scale: TimeScale) -> u8 {
    match scale {
        TimeScale::Gpst => 0,
        TimeScale::Gst => 1,
        TimeScale::Bdt => 2,
        TimeScale::Qzsst => 3,
        _ => 4,
    }
}

/// The date of week zero of a broadcast record's week count: 2006-01-01 for BeiDou
/// Time, and the GPS week origin for every other scale, as RINEX states the Galileo
/// and QZSS weeks on the GPS week count.
fn week_origin(scale: TimeScale) -> &'static str {
    match scale {
        TimeScale::Bdt => "2006-01-01",
        _ => "1980-01-06",
    }
}

fn describe_time(time: CoverageTime) -> String {
    match time {
        CoverageTime::WeekTow { week, tow_s } => format!("{week}:{tow_s:.3}"),
        CoverageTime::J2000 { seconds } => format!("{seconds:.3}"),
    }
}

fn time_json(time: CoverageTime) -> Value {
    match time {
        CoverageTime::WeekTow { week, tow_s } => json!({"week": week, "tow_s": tow_s}),
        CoverageTime::J2000 { seconds } => json!({"j2000_s": seconds}),
    }
}
