//! `:60` labels in the functions that take an instant, at the leap seconds of
//! 2015-06-30 and 2016-12-31, in UTC and GLONASST and in both stored forms.
//!
//! The expected values come from GPST, which counts the inserted second like any
//! other: an instant `x` seconds after `23:59:60` UTC is one GPST instant.

use sidereon_core::astro::frames::transforms::PolarMotion;
use sidereon_core::astro::passes::{
    find_exact_passes, look_angle_arc_at_instants, look_angle_at_instant,
    pass_instant_to_utc_epoch, GroundStation, UtcInstant,
};
use sidereon_core::astro::sgp4::Satellite;
use sidereon_core::astro::time::civil::{
    j2000_seconds_from_split, julian_date_from_instant, second_of_day_from_instant,
};
use sidereon_core::astro::time::{
    instant_from_calendar, instant_from_whole_j2000_seconds, instant_to_calendar, CdsDayWidth,
    CdsEpoch, CdsSubmillisResolution, ExactEpoch, Instant, InstantRepr, Iso8601Options,
    JulianDateSplit, ModifiedJulianDateSplit, TimeScale,
};
use sidereon_core::atmosphere::{
    ionex_slant_delay, ionex_slant_delays, ionosphere_delay, klobuchar, tropo_mapping, tropo_slant,
    GalileoNequickCoeffs, Ionex, IonexHeader, IonexMappingFunction, IonexSlantRequest, IonoModel,
    KlobucharParams, MappingModel, Met, TecGridSamples,
};
use sidereon_core::bias::{BiasLookup, BiasSet};
use sidereon_core::broadcast_comparison::{compare_window, CompareWindow};
use sidereon_core::ephemeris::{
    fit_precise_ephemeris_sample_orbit, fit_sp3_precise_orbit, BroadcastEphemeris,
    MmapPreciseEphemerisInterpolant, OrbitFitOptions, PreciseEphemerisInterpolant,
    PreciseEphemerisSample, PreciseEphemerisSamples, Sp3,
};
use sidereon_core::gnss_almanac::GnssAlmanac;
use sidereon_core::igs_erp::{ErpEvalOptions, ErpOutOfRangePolicy, IgsErpFile};
use sidereon_core::orbit_scoring::{
    score_orbit, ClockDatum, ErrorStats, OrbitScoreOptions, OrbitTrajectory, ScoreEpochs,
    SisreWeightSelection, SisreWeights, TrajectorySample, TriadVelocity,
};
use sidereon_core::rinex::clock::RinexClock;
use sidereon_core::staleness::{select_ionex, select_sp3, DegradationKind};
use sidereon_core::{EarthOrientation, GnssSatelliteId, GnssSystem, Wgs84Geodetic};

/// A leap second: the UTC date that ends with it, the Julian date of the
/// midnight after it, and GPS - UTC from that midnight on.
struct Leap {
    date: (i32, u8, u8),
    next: (i32, u8, u8),
    midnight_jd: f64,
    gps_minus_utc_s: i64,
}

const LEAPS: [Leap; 2] = [
    Leap {
        date: (2015, 6, 30),
        next: (2015, 7, 1),
        midnight_jd: 2_457_204.5,
        gps_minus_utc_s: 17,
    },
    Leap {
        date: (2016, 12, 31),
        next: (2017, 1, 1),
        midnight_jd: 2_457_754.5,
        gps_minus_utc_s: 18,
    },
];

const SCALES: [TimeScale; 2] = [TimeScale::Utc, TimeScale::Glonasst];

impl Leap {
    fn boundary_jd(&self, scale: TimeScale) -> f64 {
        self.midnight_jd
            + if scale == TimeScale::Glonasst {
                0.125
            } else {
                0.0
            }
    }

    /// The civil label `x` seconds after `23:59:60` UTC.
    fn civil(&self, scale: TimeScale, x: f64) -> ((i32, u8, u8), u8, u8, f64) {
        let glonasst = scale == TimeScale::Glonasst;
        let date = if glonasst || x >= 1.0 {
            self.next
        } else {
            self.date
        };
        if x >= 1.0 {
            let since = x - 1.0;
            let minute = (since / 60.0).floor();
            let hour = if glonasst { 3 } else { 0 };
            (date, hour, minute as u8, since - 60.0 * minute)
        } else {
            let back = (-x / 60.0).ceil().max(0.0);
            let back = if x < 0.0 { back } else { 0.0 };
            let hour = if glonasst { 2 } else { 23 };
            if back == 0.0 {
                (date, hour, 59, 60.0 + x)
            } else {
                (date, hour, 60 - back as u8, x + 60.0 * back)
            }
        }
    }

    /// The instant in the form of the calendar functions.
    fn calendar_form(&self, scale: TimeScale, x: f64) -> Instant {
        let ((y, m, d), hour, minute, second) = self.civil(scale, x);
        instant_from_calendar(scale, y, m, d, hour, minute, second).expect("civil label")
    }

    /// The instant in the form of SP3 and RINEX clock epochs.
    fn record_form(&self, scale: TimeScale, x: f64) -> Instant {
        if !(0.0..1.0).contains(&x) {
            return self.calendar_form(scale, x);
        }
        Instant::from_julian_date(
            scale,
            JulianDateSplit::new(self.boundary_jd(scale), (x - 1.0) / 86_400.0).unwrap(),
        )
    }

    fn gpst(&self, x: f64) -> Instant {
        let midnight_s = (self.midnight_jd - 2_451_545.0) * 86_400.0;
        let label_s = midnight_s as i128 + i128::from(self.gps_minus_utc_s) - 1;
        Instant::from_nanos(
            TimeScale::Gpst,
            label_s * 1_000_000_000 + (x * 1.0e9).round() as i128,
        )
    }

    /// The same instant as a split Julian date.
    fn gpst_split(&self, x: f64) -> Instant {
        let seconds = self.gps_minus_utc_s as f64 - 1.0 + x;
        let split = if seconds < 0.0 {
            JulianDateSplit::new(self.midnight_jd - 1.0, (86_400.0 + seconds) / 86_400.0)
        } else {
            JulianDateSplit::new(self.midnight_jd, seconds / 86_400.0)
        };
        Instant::from_julian_date(TimeScale::Gpst, split.unwrap())
    }

    /// The GPST record of the same instant.
    fn gpst_record(&self, x: f64) -> String {
        let label = instant_to_calendar(self.gpst(x)).unwrap();
        let (y, m, d) = (label.year, label.month, label.day);
        let (hour, minute, second) = (label.hour, label.minute, label.second);
        format!("{y:4} {m:2} {d:2} {hour:2} {minute:2} {second:11.8}")
    }

    /// `*  2016 12 31 23 59 60.00000000`, or a RINEX clock epoch.
    fn record(&self, scale: TimeScale, x: f64) -> String {
        let ((y, m, d), hour, minute, second) = self.civil(scale, x);
        format!("{y:4} {m:2} {d:2} {hour:2} {minute:2} {second:11.8}")
    }
}

/// Every leap second, scale and stored form.
fn for_each_form(mut check: impl FnMut(&Leap, TimeScale, &dyn Fn(f64) -> Instant)) {
    for leap in &LEAPS {
        for scale in SCALES {
            check(leap, scale, &|x| leap.calendar_form(scale, x));
            check(leap, scale, &|x| leap.record_form(scale, x));
        }
    }
}

const LABELS: [f64; 4] = [0.0, 0.25, 0.5, 0.875];

fn sat() -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap()
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3)
        .map(|k| (a[k] - b[k]) * (a[k] - b[k]))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn both_forms_state_one_label() {
    for_each_form(|leap, scale, at| {
        for x in LABELS {
            let label = instant_to_calendar(at(x)).unwrap();
            assert_eq!((label.minute, label.second), (59, 60.0 + x));
            let text = at(x).to_iso8601(3).unwrap();
            assert!(text.contains(&format!(":59:{:06.3}", 60.0 + x)), "{text}");
            if scale == TimeScale::Utc {
                let cds = |epoch: Instant| {
                    epoch
                        .to_ccsds_cds(
                            CdsEpoch::Standard1958,
                            CdsDayWidth::Bits16,
                            CdsSubmillisResolution::Picoseconds,
                        )
                        .unwrap()
                };
                assert_eq!(cds(at(x)), cds(leap.calendar_form(scale, x)));
            }
        }
    });
}

const STATION: GroundStation = GroundStation {
    latitude_deg: 10.0,
    longitude_deg: 20.0,
    altitude_m: 0.0,
};

fn station_satellite() -> Satellite {
    Satellite::from_tle(
        "1 25544U 98067A   16366.52609954  .00002088  00000-0  37042-4 0  9990",
        "2 25544  51.6393 213.2584 0006955  37.7614  87.9783 15.49970085000007",
    )
    .unwrap()
}

#[test]
fn look_angles_and_orientation_take_elapsed_time() {
    let satellite = station_satellite();
    for_each_form(|leap, scale, at| {
        // Skyfield propagates SGP4 at the UTC count of days, which steps back at
        // 00:00:00 itself, where the two scales can round to either side.
        for x in [-1.0, -0.5, 0.0, 0.25, 0.5, 0.875, 1.25, 1.5] {
            let angles = |epoch| look_angle_at_instant(satellite.elements(), STATION, epoch);
            let look = angles(at(x)).unwrap();
            let expected = angles(leap.gpst_split(x)).unwrap();
            let range_m = |a: f64, b: f64| (a - b).abs() * 1.0e3;
            let off = range_m(look.range_km, expected.range_km);
            assert!(
                off < 1.0e-3,
                "{scale:?} {} at {x}: {off} m",
                leap.midnight_jd
            );
            assert!((look.elevation_deg - expected.elevation_deg).abs() < 1.0e-8);
            // The range changes by more than 100 m in a second.
            let later = angles(leap.gpst_split(x + 1.0)).unwrap();
            assert!(range_m(later.range_km, expected.range_km) > 100.0);
            let arc = look_angle_arc_at_instants(&satellite, STATION, &[at(x)]).unwrap();
            assert_eq!(arc[0], look);

            let orientation = EarthOrientation::from_instant(at(x)).unwrap().time_scales();
            let expected = EarthOrientation::from_instant(leap.gpst_split(x))
                .unwrap()
                .time_scales();
            let tt_s = |a: &sidereon_core::astro::time::TimeScales| {
                (a.jd_whole - 2_457_000.0) * 86_400.0 + a.tt_fraction * 86_400.0
            };
            assert!((tt_s(&orientation) - tt_s(&expected)).abs() < 1.0e-6, "{x}");
            let moved =
                EarthOrientation::from_instant_with_polar_motion(at(x), PolarMotion::default())
                    .unwrap();
            assert_eq!(moved.time_scales(), orientation);
        }
    });
}

/// Position of the built orbit, meters, `x` seconds after `23:59:60` UTC.
fn position_m(x: f64) -> [f64; 3] {
    [
        15_000_000.0 + 2_000.0 * x,
        -20_000_000.0 + 1_000.0 * x,
        5_000_000.0 - 3_000.0 * x,
    ]
}

/// Clock of the built product, seconds.
fn clock_s(x: f64) -> f64 {
    1.0e-6 * (100.0 + x)
}

/// A product with one record every `step` seconds, 20 before the label and 20
/// after it.
fn product(leap: &Leap, system: &str, scale: TimeScale, step: f64) -> Sp3 {
    let epochs: Vec<f64> = (-20..=20).map(|k| f64::from(k) * step).collect();
    product_at(leap, system, scale, step, &epochs)
}

/// A product with a record at each of `epochs`, seconds after `23:59:60` UTC.
fn product_at(leap: &Leap, system: &str, scale: TimeScale, step: f64, epochs: &[f64]) -> Sp3 {
    let label = |x: f64| {
        if scale != TimeScale::Gpst {
            return leap.record(scale, x);
        }
        let label = instant_to_calendar(leap.gpst(x)).unwrap();
        format!(
            "{:4} {:2} {:2} {:2} {:2} {:11.8}",
            label.year, label.month, label.day, label.hour, label.minute, label.second
        )
    };
    let mut text = format!(
        "#cP{} {:7} ORBIT IGS14 FIT  TST\n\
         ## 1930 000000.00000000 {step:14.8} 57753 0.9583333333333\n\
         +    1   G01{}\n++         0{}\n\
         %c G  cc {system} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n\
         %f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         %i    0    0    0    0      0      0      0      0         0\n",
        label(epochs[0]),
        epochs.len(),
        "  0".repeat(16),
        "  0".repeat(16),
    );
    for &x in epochs {
        let epoch = label(x);
        let p = position_m(x).map(|v| v / 1_000.0);
        let clock = clock_s(x) * 1.0e6;
        text += &format!(
            "*  {epoch}\nPG01{:14.6}{:14.6}{:14.6}{clock:14.6}\n",
            p[0], p[1], p[2]
        );
    }
    text += "EOF\n";
    Sp3::parse(text.as_bytes()).unwrap()
}

/// Positions and clocks of `state` against those of a GPST product.
fn check_states(
    what: &str,
    at: &dyn Fn(f64) -> Instant,
    state: impl Fn(Instant) -> sidereon_core::Result<sidereon_core::ephemeris::Sp3State>,
) {
    for quarter in -18..=18 {
        let x = f64::from(quarter) * 0.25;
        let state = state(at(x)).unwrap_or_else(|error| panic!("{what} at {x}: {error}"));
        let from = distance(state.position.as_array(), position_m(x));
        // The stencil turns with the Earth, a few micrometers over ten seconds.
        assert!(from < 0.01, "{what} at {x}: {from} m");
        let clock = state.clock_s.expect("clock");
        assert!(
            (clock - clock_s(x)).abs() < 1.0e-12,
            "{what} at {x}: {clock}"
        );
    }
}

#[test]
fn precise_products_interpolate_on_elapsed_time() {
    for step in [1.0, 0.5] {
        for_each_form(|leap, scale, at| {
            let system = if scale == TimeScale::Utc {
                "UTC"
            } else {
                "GLO"
            };
            let sp3 = product(leap, system, scale, step);
            check_states("Sp3", at, |epoch| sp3.position(sat(), epoch));

            let interpolant = PreciseEphemerisInterpolant::from_sp3(&sp3);
            check_states("interpolant", at, |epoch| {
                interpolant.position(sat(), epoch)
            });
            let bytes = interpolant.to_mmap_store_bytes().unwrap();
            let store = MmapPreciseEphemerisInterpolant::from_bytes(&bytes).unwrap();
            check_states("product store", at, |epoch| store.position(sat(), epoch));

            // Nodes in the form under test.
            let nodes = || {
                (-20..=20).map(|k| {
                    let x = f64::from(k) * step;
                    PreciseEphemerisSample::new(sat(), at(x), position_m(x), Some(clock_s(x)))
                })
            };
            let samples = PreciseEphemerisSamples::from_samples(nodes()).unwrap();
            check_states("samples", at, |epoch| samples.position(sat(), epoch));
            let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(nodes()).unwrap();
            check_states("cubic samples", at, |epoch| cubic.position(sat(), epoch));
            let cubic = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&cubic);
            let bytes = cubic.to_mmap_store_bytes().unwrap();
            assert_eq!(bytes[8], 7);
            let store = MmapPreciseEphemerisInterpolant::from_bytes(&bytes).unwrap();
            check_states("cubic store", at, |epoch| store.position(sat(), epoch));

            if step != 1.0 {
                return;
            }
            // A count of seconds names the ordinary second at or after midnight.
            let midnight = j2000_seconds_from_split(leap.boundary_jd(scale), 0.0);
            for (count, x) in [
                (midnight, 1.0),
                (midnight - 1.0, -1.0),
                (midnight + 2.0, 3.0),
            ] {
                for state in [
                    cubic.position_at_j2000_seconds(sat(), count),
                    store.position_at_j2000_seconds(sat(), count),
                ] {
                    let state = state.unwrap();
                    assert!(distance(state.position.as_array(), position_m(x)) < 0.01);
                    assert!((state.clock_s.unwrap() - clock_s(x)).abs() < 1.0e-12);
                }
            }
        });
    }
}

/// The last record is the last epoch served without stated extrapolation, also where a
/// leap second lies between the first record and the last.
#[test]
fn records_that_span_a_leap_second_end_at_the_last_one() {
    for_each_form(|leap, scale, at| {
        let system = if scale == TimeScale::Utc {
            "UTC"
        } else {
            "GLO"
        };
        let nodes = (-20..=20).map(|k| {
            let x = f64::from(k);
            PreciseEphemerisSample::new(sat(), at(x), position_m(x), Some(clock_s(x)))
        });
        let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(nodes).unwrap();
        let sources = [
            PreciseEphemerisInterpolant::from_sp3(&product(leap, system, scale, 1.0)),
            PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&cubic),
        ];
        let midnight = j2000_seconds_from_split(leap.boundary_jd(scale), 0.0);
        for interpolant in sources {
            let bytes = interpolant.to_mmap_store_bytes().unwrap();
            let store = MmapPreciseEphemerisInterpolant::from_bytes(&bytes).unwrap();
            // The count of the scale leaves out the inserted second.
            for (x, count, inside) in [
                (-20.25, midnight - 20.25, false),
                (-20.0, midnight - 20.0, true),
                (20.0, midnight + 19.0, true),
                (20.25, midnight + 19.25, false),
                (21.0, midnight + 20.0, false),
            ] {
                let query = ExactEpoch::from_binary_j2000_seconds(count).unwrap();
                for state in [
                    interpolant.position(sat(), at(x)),
                    interpolant.position_at_j2000_seconds(sat(), count),
                    interpolant.position_at_epoch_query(sat(), &query),
                    store.position(sat(), at(x)),
                    store.position_at_j2000_seconds(sat(), count),
                    store.position_at_epoch_query(sat(), &query),
                ] {
                    assert_eq!(state.is_ok(), inside, "{scale:?} {x}: {state:?}");
                }
            }
        }
    });
}

/// The split Julian date of a record need not reduce to exactly its whole second. The
/// first and the last record are inside their own span all the same.
#[test]
fn the_epochs_of_the_first_and_last_sample_are_inside_the_records() {
    let at = |second: f64| {
        let split = JulianDateSplit::new(2_457_754.5, second / 86_400.0).unwrap();
        Instant::from_julian_date(TimeScale::Gpst, split)
    };
    for start in 0..600 {
        let first = f64::from(start) * 131.0;
        let last = first + 11.0 * 60.0;
        let nodes = (0..12).map(|k| {
            let x = f64::from(k) * 60.0;
            PreciseEphemerisSample::new(sat(), at(first + x), position_m(x), Some(1.0e-6))
        });
        let samples = PreciseEphemerisSamples::from_cubic_clock_samples(nodes).unwrap();
        let interpolant = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples);
        let bytes = interpolant.to_mmap_store_bytes().unwrap();
        let store = MmapPreciseEphemerisInterpolant::from_bytes(&bytes).unwrap();
        for (second, inside) in [
            (first - 0.001, false),
            (first, true),
            (last, true),
            (last + 0.001, false),
        ] {
            for state in [
                interpolant.position(sat(), at(second)),
                store.position(sat(), at(second)),
            ] {
                assert_eq!(state.is_ok(), inside, "{second}: {state:?}");
            }
        }
    }
}

/// The split Julian dates of the epoch `second` after the midnight `day`: counted from the
/// midnight or noon before it and after it, and with the time of day in the whole part.
fn splits(scale: TimeScale, day: f64, second: f64) -> Vec<Instant> {
    let after_noon = second - 43_200.0;
    let noon = if after_noon < 0.0 { -0.5 } else { 0.5 };
    let since_noon = second - 86_400.0 * noon;
    let hours = (second / 3_600.0).floor();
    let rest = second - 3_600.0 * hours;
    [
        (day, second / 86_400.0),
        (day, hours / 24.0 + rest / 86_400.0),
        (day + 1.0, (second - 86_400.0) / 86_400.0),
        (day + noon, since_noon / 86_400.0),
        (day + noon + 1.0, (since_noon - 86_400.0) / 86_400.0),
        (day + second / 86_400.0, 0.0),
        (day + hours / 24.0, rest / 86_400.0),
    ]
    .map(|(whole, fraction)| {
        Instant::from_julian_date(scale, JulianDateSplit::new(whole, fraction).unwrap())
    })
    .to_vec()
}

/// Every source of position records serves its first and last record, however the epoch
/// is written, and refuses an epoch a millisecond outside.
#[test]
fn the_first_and_last_records_are_inside_in_every_form_of_the_epoch() {
    const STEP_S: f64 = 300.0;
    /// The first forms of [`splits`], whose whole part is a noon or a midnight.
    const HALF_DAY_FORMS: usize = 5;
    let days = [
        2_451_544.5,
        2_451_545.5,
        2_444_300.5,
        2_455_197.5,
        2_457_754.5,
        2_459_025.5,
        2_461_397.5,
    ];
    for (index, last_step) in (11..288).flat_map(|k| [(k, k), (k + 3, k)]) {
        let day = days[index % days.len()];
        let part = [0.0, 0.0, 0.5, 0.123, 0.9, 0.99999999][index % 6];
        let start = Leap {
            date: (2000, 1, 1),
            next: (2000, 1, 1),
            midnight_jd: day,
            gps_minus_utc_s: 1,
        };
        let seconds: Vec<f64> = (last_step - 11..=last_step)
            .map(|k| k as f64 * STEP_S + part)
            .collect();
        let sp3 = product_at(&start, "GPS", TimeScale::Gpst, STEP_S, &seconds);
        let mut sources = vec![(None, PreciseEphemerisInterpolant::from_sp3(&sp3))];
        // The samples hold their epochs in one of the forms too. The time of day in the
        // whole part rounds the epoch of the record itself by up to 20 microseconds,
        // so that only the same form names it.
        for form in 0..splits(TimeScale::Gpst, day, seconds[0]).len() {
            let samples = || {
                seconds.iter().map(|&x| {
                    let epoch = splits(TimeScale::Gpst, day, x)[form];
                    PreciseEphemerisSample::new(sat(), epoch, position_m(x), Some(1.0e-6))
                })
            };
            let plain = PreciseEphemerisSamples::from_samples(samples()).unwrap();
            let rounded = (form >= HALF_DAY_FORMS).then_some(form);
            sources.push((
                rounded,
                PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&plain),
            ));
            let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(samples()).unwrap();
            sources.push((
                rounded,
                PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&cubic),
            ));
        }
        let midnight = j2000_seconds_from_split(day, 0.0);
        let (first, last) = (seconds[0], seconds[11]);
        for (second, inside) in [
            (first - 0.001, false),
            (first, true),
            (last, true),
            (last + 0.001, false),
        ] {
            let mut epochs = splits(TimeScale::Gpst, day, second);
            epochs.push(start.gpst(second));
            epochs.push(start.gpst_split(second));
            if second.fract() == 0.0 {
                let count = (midnight + second) as i64;
                epochs.push(instant_from_whole_j2000_seconds(TimeScale::Gpst, count));
            }
            let count = midnight + second;
            let query = ExactEpoch::from_binary_j2000_seconds(count).unwrap();
            let what = |state| format!("day {day}, second {second}: {state:?}");
            for &epoch in &epochs {
                let state = sp3.position(sat(), epoch);
                assert_eq!(state.is_ok(), inside, "{epoch:?}, {}", what(state));
            }
            for state in [
                sp3.position_at_j2000_seconds(sat(), count),
                sp3.position_at_epoch_query(sat(), &query),
            ] {
                assert_eq!(state.is_ok(), inside, "{}", what(state));
            }
            for (rounded, interpolant) in &sources {
                let bytes = interpolant.to_mmap_store_bytes().unwrap();
                let store = MmapPreciseEphemerisInterpolant::from_bytes(&bytes).unwrap();
                let epochs = match *rounded {
                    Some(form) => &epochs[form..=form],
                    None => &epochs[..],
                };
                for &epoch in epochs {
                    for state in [
                        interpolant.position(sat(), epoch),
                        store.position(sat(), epoch),
                    ] {
                        assert_eq!(state.is_ok(), inside, "{epoch:?}, {}", what(state));
                    }
                }
                if rounded.is_some() {
                    continue;
                }
                for state in [
                    interpolant.position_at_j2000_seconds(sat(), count),
                    interpolant.position_at_epoch_query(sat(), &query),
                    store.position_at_j2000_seconds(sat(), count),
                    store.position_at_epoch_query(sat(), &query),
                ] {
                    assert_eq!(state.is_ok(), inside, "{}", what(state));
                }
                let batch = interpolant
                    .observable_states_at_j2000_s(&[sat()], &[count])
                    .unwrap();
                assert_eq!(batch.element_results[0].is_ok(), inside);
            }
        }
    }
}

/// The same where a leap second lies between the first record and the last. The second
/// after the last record is outside.
#[test]
fn records_around_a_leap_second_are_inside_in_every_split() {
    for leap in &LEAPS {
        for (scale, system) in [(TimeScale::Utc, "UTC"), (TimeScale::Glonasst, "GLO")] {
            // Midnight UTC is 03:00 in GLONASST.
            let boundary_s = if scale == TimeScale::Utc {
                0.0
            } else {
                10_800.0
            };
            let at = |x: f64| {
                let label_s = boundary_s + if x < 0.0 { x } else { x - 1.0 };
                let days = (label_s / 86_400.0).floor();
                splits(scale, leap.midnight_jd + days, label_s - 86_400.0 * days)
            };
            let nodes = (-20_i32..=20).map(|k| {
                // The split that ends at the next midnight would state `:60` for -1 s.
                let (x, form) = (f64::from(k), [0, 1, 3, 4][k.unsigned_abs() as usize % 4]);
                let epoch = if k == 0 {
                    leap.record_form(scale, x)
                } else {
                    at(x)[form]
                };
                PreciseEphemerisSample::new(sat(), epoch, position_m(x), Some(clock_s(x)))
            });
            let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(nodes).unwrap();
            for interpolant in [
                PreciseEphemerisInterpolant::from_sp3(&product(leap, system, scale, 1.0)),
                PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&cubic),
            ] {
                let bytes = interpolant.to_mmap_store_bytes().unwrap();
                let store = MmapPreciseEphemerisInterpolant::from_bytes(&bytes).unwrap();
                for (x, inside) in [
                    (-21.0, false),
                    (-20.001, false),
                    (-20.0, true),
                    (20.0, true),
                    (20.001, false),
                    (21.0, false),
                ] {
                    for epoch in at(x) {
                        for state in [
                            interpolant.position(sat(), epoch),
                            store.position(sat(), epoch),
                        ] {
                            assert_eq!(state.is_ok(), inside, "{epoch:?} {x}: {state:?}");
                        }
                    }
                }
            }
        }
    }
}

/// The last nanosecond before a leap second has the `f64` count of the boundary after it
/// and is still a second before that boundary.
#[test]
fn a_cubic_sample_just_before_a_leap_second_stays_before_it() {
    for leap in &LEAPS {
        for scale in SCALES {
            let boundary_s = (leap.boundary_jd(scale) - 2_451_545.0) * 86_400.0;
            let before = Instant::from_nanos(scale, boundary_s as i128 * 1_000_000_000 - 1);
            let nodes = (-20..=20).map(|k| {
                let x = f64::from(k);
                let epoch = if k == 0 {
                    before
                } else {
                    leap.calendar_form(scale, x)
                };
                PreciseEphemerisSample::new(sat(), epoch, position_m(x), Some(clock_s(x)))
            });
            let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(nodes).unwrap();
            let bytes = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&cubic)
                .to_mmap_store_bytes()
                .unwrap();
            let store = MmapPreciseEphemerisInterpolant::from_bytes(&bytes).unwrap();
            let at = |x| leap.calendar_form(scale, x);
            check_states("cubic samples", &at, |epoch| cubic.position(sat(), epoch));
            check_states("cubic store", &at, |epoch| store.position(sat(), epoch));
            let state = cubic.position(sat(), before).unwrap();
            assert!(distance(state.position.as_array(), position_m(0.0)) < 0.01);
        }
    }
}

/// A clock in seconds with a period of 2 hours.
fn periodic_clock_s(x: f64) -> f64 {
    1.0e-4 + 1.0e-8 * libm::sin(core::f64::consts::TAU * x / 7_200.0)
}

/// Compares cubic sources of the smooth orbit, sampled at the seconds `at` of a day, with
/// the orbit: the samples, the interpolant and a store read again.
fn check_smooth_orbit(what: &str, day: f64, at: &[f64], queries: &[f64]) {
    let epoch = |x: f64| {
        let split = JulianDateSplit::new(day, x / 86_400.0).unwrap();
        Instant::from_julian_date(TimeScale::Gpst, split)
    };
    let nodes: Vec<_> = at
        .iter()
        .map(|&x| {
            let position = circular_orbit_m(x);
            PreciseEphemerisSample::new(sat(), epoch(x), position, Some(periodic_clock_s(x)))
        })
        .collect();
    let samples = PreciseEphemerisSamples::from_cubic_clock_samples(nodes.iter().copied()).unwrap();
    let interpolant = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples);
    let bytes = interpolant.to_mmap_store_bytes().unwrap();
    assert_eq!(bytes[8], 2);
    let store = MmapPreciseEphemerisInterpolant::from_bytes(&bytes).unwrap();
    let midnight = j2000_seconds_from_split(day, 0.0);
    // At a node the state is that of the sample, up to 0.06 microseconds of flight.
    let queries = at
        .iter()
        .map(|&x| (x, 3.0e-4, 1.0e-15))
        .chain(queries.iter().map(|&x| (x, 2.0e-3, 1.0e-11)));
    for (x, position_limit_m, clock_limit_s) in queries {
        for state in [
            samples.position(sat(), epoch(x)),
            samples.position_at_j2000_seconds(sat(), midnight + x),
            interpolant.position(sat(), epoch(x)),
            store.position(sat(), epoch(x)),
            store.position_at_j2000_seconds(sat(), midnight + x),
        ] {
            let state = state.unwrap_or_else(|error| panic!("{what}, {x}: {error}"));
            let off_m = distance(state.position.as_array(), circular_orbit_m(x));
            assert!(off_m < position_limit_m, "{what}, {x}: {off_m} m");
            let off_s = (state.clock_s.unwrap() - periodic_clock_s(x)).abs();
            assert!(off_s < clock_limit_s, "{what}, {x}: {off_s} s");
        }
    }
    assert!(samples.position(sat(), epoch(at[0] - 0.001)).is_err());
    assert!(samples
        .position(sat(), epoch(at[at.len() - 1] + 0.001))
        .is_err());
}

#[test]
fn cubic_sources_keep_the_fraction_of_the_sample_epochs() {
    for day in [2_451_544.5, 2_457_754.5, 2_461_397.5] {
        for part in [0.0, 0.5, 0.123, 0.9] {
            let at: Vec<f64> = (0..40).map(|k| f64::from(k) * 300.0 + part).collect();
            // Away from the ends, where the polynomial and the spline are less accurate.
            let between: Vec<f64> = (15..100).map(|k| f64::from(k) * 100.0 + 50.25).collect();
            check_smooth_orbit(&format!("part {part}"), day, &at, &between);
        }
        // A fraction that changes from one sample to the next.
        let at: Vec<f64> = (0..40)
            .map(|k| f64::from(k) * 300.0 + f64::from(k * 7 % 16) / 16.0)
            .collect();
        let between: Vec<f64> = (15..100).map(|k| f64::from(k) * 100.0 + 50.25).collect();
        check_smooth_orbit("changing part", day, &at, &between);
    }
}

#[test]
fn cubic_sources_keep_every_sample_of_one_second() {
    let day = 2_457_754.5;
    let mut at: Vec<f64> = (0..40).map(|k| f64::from(k) * 300.0).collect();
    at.insert(21, 6_000.75);
    at.insert(21, 6_000.25);
    check_smooth_orbit("three samples of a second", day, &at, &[6_000.5, 5_999.75]);
    // Ten samples a second.
    let at: Vec<f64> = (0..60).map(|k| 100.0 + f64::from(k) / 10.0).collect();
    let between: Vec<f64> = (5..50).map(|k| 100.05 + f64::from(k) / 10.0).collect();
    check_smooth_orbit("ten samples a second", day, &at, &between);
}

/// A sample at a whole second has its integer as the node, in every form of the epoch.
#[test]
fn cubic_nodes_at_whole_seconds_are_integers() {
    for day in [2_451_544.5, 2_457_754.5, 2_461_397.5] {
        let midnight = j2000_seconds_from_split(day, 0.0) as i64;
        for start in (0..85_000).step_by(1_237) {
            let bytes = |epoch: &dyn Fn(i64) -> Instant| {
                let nodes = (0..12).map(|k| {
                    let x = start + 60 * k;
                    let position = circular_orbit_m(x as f64);
                    PreciseEphemerisSample::new(sat(), epoch(x), position, Some(1.0e-6))
                });
                let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(nodes).unwrap();
                PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&cubic)
                    .to_mmap_store_bytes()
                    .unwrap()
            };
            let nanos = |x: i64| {
                Instant::from_nanos(TimeScale::Gpst, i128::from(midnight + x) * 1_000_000_000)
            };
            let expected = bytes(&nanos);
            let whole = |x| instant_from_whole_j2000_seconds(TimeScale::Gpst, midnight + x);
            assert!(bytes(&whole) == expected);
            // The forms whose whole part is a noon or a midnight.
            for form in 0..5 {
                let split = |x: i64| splits(TimeScale::Gpst, day, x as f64)[form];
                assert!(bytes(&split) == expected, "form {form}, {start}");
            }
        }
    }
}

#[test]
fn a_cubic_store_without_a_leap_second_keeps_version_2() {
    let nodes = (0..12).map(|k| {
        let epoch = Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit::new(2_457_754.5, f64::from(k) / 1_440.0).unwrap(),
        );
        PreciseEphemerisSample::new(sat(), epoch, position_m(f64::from(k)), Some(1.0e-6))
    });
    let cubic = PreciseEphemerisSamples::from_cubic_clock_samples(nodes).unwrap();
    let bytes = PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&cubic)
        .to_mmap_store_bytes()
        .unwrap();
    assert_eq!(bytes[8], 2);
}

#[test]
fn rinex_clocks_interpolate_on_elapsed_time() {
    for leap in &LEAPS {
        let mut text = String::from(
            "     3.00           C                   G                   RINEX VERSION / TYPE\n   \
             UTC                                                      TIME SYSTEM ID\n",
        );
        text += &format!("{:60}END OF HEADER\n", "");
        for k in -8..=8 {
            let x = f64::from(k) * 0.5;
            let ((y, m, d), hour, minute, second) = leap.civil(TimeScale::Utc, x);
            text += &format!(
                "AS G01  {y:4} {m:02} {d:02} {hour:02} {minute:02} {second:9.6}  1    {:.12E}\n",
                clock_s(x)
            )
            .replace("E-4\n", "E-04\n")
            .replace("E-5\n", "E-05\n");
        }
        let clock = RinexClock::parse(&text).unwrap();
        for form in [Leap::calendar_form, Leap::record_form] {
            for quarter in -16..=16 {
                let x = f64::from(quarter) * 0.25;
                let value = clock
                    .clock_s_at_instant("G01", form(leap, TimeScale::Utc, x))
                    .unwrap()
                    .unwrap();
                assert!((value - clock_s(x)).abs() < 1.0e-15, "{x}: {value}");
            }
        }
    }
}

#[test]
fn built_clock_series_interpolate_on_elapsed_time() {
    for_each_form(|_, scale, at| {
        let points = (-8..=8)
            .map(|k| f64::from(k) * 0.5)
            .map(|x| (at(x), clock_s(x)))
            .collect();
        let clock =
            RinexClock::from_instant_series_rows(scale, vec![("G01".to_string(), points)]).unwrap();
        for quarter in -16..=16 {
            let x = f64::from(quarter) * 0.25;
            let value = clock.clock_s_at_instant("G01", at(x)).unwrap().unwrap();
            assert!(
                (value - clock_s(x)).abs() < 1.0e-15,
                "{scale:?} {x}: {value}"
            );
        }
    });
}

#[test]
fn orbit_fits_take_a_label_at_its_elapsed_time() {
    for leap in &LEAPS {
        let fit = |at: &dyn Fn(f64) -> Instant| {
            let samples: Vec<_> = (-12..=6)
                .map(|k| {
                    let x = f64::from(k) * 300.0;
                    PreciseEphemerisSample::new(sat(), at(x), circular_orbit_m(x), None)
                })
                .collect();
            let report =
                fit_precise_ephemeris_sample_orbit(&samples, sat(), &OrbitFitOptions::default())
                    .unwrap();
            report.fits[&sat()].initial_state.position_array()
        };
        let expected = fit(&|x| leap.gpst_split(x));
        for scale in SCALES {
            let first = fit(&|x| leap.calendar_form(scale, x));
            let second = fit(&|x| leap.record_form(scale, x));
            for fitted in [first, second] {
                // Kilometers; the satellite moves 3.9 km in a second.
                let from = distance(fitted, expected) * 1_000.0;
                assert!(from < 0.05, "{scale:?}: {from} m");
            }
        }
    }
}

#[test]
fn orbit_scores_read_the_reference_at_the_label() {
    for leap in &LEAPS {
        for scale in SCALES {
            let system = if scale == TimeScale::Utc {
                "UTC"
            } else {
                "GLO"
            };
            let reference = product(leap, system, scale, 1.0);
            for form in [Leap::calendar_form, Leap::record_form] {
                let states = (-5..=5).map(f64::from).map(|x| TrajectorySample {
                    satellite: sat(),
                    epoch: form(leap, scale, x),
                    position_ecef_m: position_m(x),
                    clock_s: Some(clock_s(x)),
                });
                let source =
                    OrbitTrajectory::new("IGS14", form(leap, scale, -6.0), states).unwrap();
                let mut options = OrbitScoreOptions::new(vec![0.0, 30.0]);
                options.triad = TriadVelocity::EarthFixed;
                options.velocity_half_step_s = 0.5;
                options.clock_datum = ClockDatum::Unadjusted;
                options.sisre_weights =
                    SisreWeightSelection::Fixed(SisreWeights::new(1.0, 1.0).unwrap());
                let score = score_orbit(&source, &reference, &[sat()], &options).unwrap();
                let bin = &score.per_satellite[0].bins[0];
                assert_eq!(bin.count, 11, "{scale:?}");
                assert!(bin.orbit_3d.unwrap().max_abs_m < 0.01, "{scale:?}");
                assert!(bin.clock.unwrap().max_abs_m < 1.0e-3, "{scale:?}");
            }
        }
    }
}

#[test]
fn trajectory_epochs_stay_in_order_and_score() {
    let sets: [&[f64]; 4] = [
        &[-30.0, 1.0, 31.0],
        &[-1.0, 0.0, 1.0, 2.0, 3.0],
        &[-0.5, 0.0, 0.25, 0.75, 1.0, 1.25, 1.75, 2.0],
        &[0.0, 1.0],
    ];
    for_each_form(|leap, scale, at| {
        let system = if scale == TimeScale::Utc {
            "UTC"
        } else {
            "GLO"
        };
        let reference = product(leap, system, scale, 2.0);
        for set in sets {
            // Given in reverse order.
            let samples = set.iter().rev().map(|&x| TrajectorySample {
                satellite: sat(),
                epoch: at(x),
                position_ecef_m: position_m(x),
                clock_s: Some(clock_s(x)),
            });
            let source = OrbitTrajectory::new("IGS14", at(-35.0), samples).unwrap();
            let expected: Vec<_> = set.iter().map(|&x| at(x)).collect();
            assert_eq!(source.epochs(), expected, "{scale:?}");
            let mut options = OrbitScoreOptions::new(vec![0.0, 100.0]);
            options.epochs = ScoreEpochs::Instants(source.epochs());
            options.triad = TriadVelocity::EarthFixed;
            options.clock_datum = ClockDatum::Unadjusted;
            options.sisre_weights =
                SisreWeightSelection::Fixed(SisreWeights::new(1.0, 1.0).unwrap());
            let score = score_orbit(&source, &reference, &[sat()], &options).unwrap();
            let bin = &score.per_satellite[0].bins[0];
            assert_eq!(bin.count, set.len(), "{scale:?} {set:?}");
            assert!(bin.orbit_3d.unwrap().max_abs_m < 0.01, "{scale:?}");
            assert!(bin.clock.unwrap().max_abs_m < 1.0e-3, "{scale:?}");
        }
    });
}

/// The reference velocity beside a leap second, seen in the axes of the
/// difference and in the orbit regime, is that of the same orbit in GPST.
#[test]
fn score_velocities_beside_a_leap_second_take_elapsed_time() {
    let score = |reference: &Sp3, origin: Instant, epoch: Instant, x: f64| {
        let mut position = circular_orbit_m(x);
        for (axis, offset) in position.iter_mut().zip([3.0, 5.0, -7.0]) {
            *axis += offset;
        }
        let sample = TrajectorySample {
            satellite: sat(),
            epoch,
            position_ecef_m: position,
            clock_s: None,
        };
        let source = OrbitTrajectory::new("IGS14", origin, [sample]).unwrap();
        let mut options = OrbitScoreOptions::new(vec![0.0, 100.0]);
        options.epochs = ScoreEpochs::Instants(vec![epoch]);
        options.triad = TriadVelocity::EarthFixed;
        let report = score_orbit(&source, reference, &[sat()], &options).unwrap();
        let bin = report.per_satellite[0].bins[0];
        assert_eq!(bin.count, 1, "{x}");
        let mean = |stats: Option<ErrorStats>| stats.unwrap().mean_m;
        (
            report.per_satellite[0].orbit_regime,
            [bin.radial, bin.transverse, bin.normal, bin.sisre_orbit].map(mean),
        )
    };
    for_each_form(|leap, scale, at| {
        let system = if scale == TimeScale::Utc {
            "UTC"
        } else {
            "GLO"
        };
        let own = orbit_product(system, 1.0, |x| leap.record(scale, x));
        let gpst = orbit_product("GPS", 1.0, |x| leap.gpst_record(x));
        for x in [-1.0, -0.5, -0.25, 0.0, 0.25, 0.75, 1.0, 1.25, 1.5, 2.0] {
            let (regime, errors) = score(&own, at(-10.0), at(x), x);
            let (expected_regime, expected) = score(&gpst, leap.gpst(-10.0), leap.gpst(x), x);
            assert!(regime.is_some());
            assert_eq!(regime, expected_regime, "{scale:?} {x}");
            for (error, expected) in errors.into_iter().zip(expected) {
                assert!(
                    (error - expected).abs() < 1.0e-4,
                    "{scale:?} {x}: {error} {expected}"
                );
            }
        }
    });
}

#[test]
fn sp3_epoch_seconds_keep_the_fraction_of_a_label() {
    for_each_form(|leap, scale, at| {
        let system = if scale == TimeScale::Utc {
            "UTC"
        } else {
            "GLO"
        };
        let boundary_s = (leap.boundary_jd(scale) - 2_451_545.0) * 86_400.0;
        let mut sp3 = product(leap, system, scale, 0.25);
        for stored in [false, true] {
            if stored {
                for (k, epoch) in sp3.epochs.iter_mut().enumerate() {
                    *epoch = at((k as f64 - 20.0) * 0.25);
                }
            }
            let seconds = sp3.epochs_j2000_seconds();
            assert_eq!(seconds.len(), 41);
            for (k, seconds) in seconds.into_iter().enumerate() {
                let x = (k as f64 - 20.0) * 0.25;
                // The label has the count of the second after it.
                let expected = boundary_s + if x < 1.0 { x } else { x - 1.0 };
                assert_eq!(seconds, expected, "{scale:?} {x} {stored}");
            }
        }
    });
}

/// The list of a product that starts or ends at a fractional label is not
/// ascending, and its span is still that of the records.
#[test]
fn a_product_is_selected_beside_a_fractional_label() {
    for leap in &LEAPS {
        for (system, scale) in [("UTC", TimeScale::Utc), ("GLO", TimeScale::Glonasst)] {
            let boundary_s = (leap.boundary_jd(scale) - 2_451_545.0) * 86_400.0;
            let select = |product: &Sp3, at_s: f64| {
                let products = std::slice::from_ref(product);
                select_sp3(products, boundary_s + at_s, Default::default())
                    .map(|selection| selection.metadata())
            };

            let after: Vec<f64> = (1..=20).map(|k| f64::from(k) * 0.5).collect();
            let starting = product_at(leap, system, scale, 0.5, &after);
            assert_eq!(starting.epochs_j2000_seconds()[0], boundary_s + 0.5);
            for at_s in [0.0, 0.25, 0.5, 5.0] {
                let found = select(&starting, at_s).unwrap();
                assert_eq!(found.kind, DegradationKind::Exact, "{system} {at_s}");
                assert_eq!(found.staleness_s, 0.0);
            }
            assert!(select(&starting, -0.5).is_err());

            let before: Vec<f64> = (-20..=1).map(|k| f64::from(k) * 0.5).collect();
            let ending = product_at(leap, system, scale, 0.5, &before);
            for at_s in [0.25, 1.0] {
                let found = select(&ending, at_s).unwrap();
                assert_eq!(found.kind, DegradationKind::NearestPrior, "{system}");
                assert_eq!(found.staleness_s, at_s);
            }
        }
    }
}

#[test]
fn the_sp3_writer_takes_both_forms() {
    for_each_form(|leap, scale, at| {
        let system = if scale == TimeScale::Utc {
            "UTC"
        } else {
            "GLO"
        };
        let mut sp3 = product(leap, system, scale, 0.5);
        let text = sp3.to_sp3_string().unwrap();
        for (k, epoch) in sp3.epochs.iter_mut().enumerate() {
            *epoch = at((k as f64 - 20.0) * 0.5);
        }
        assert_eq!(sp3.to_sp3_string().unwrap(), text);
        assert!(text.contains(&format!("*  {}", leap.record(scale, 0.5))));
    });
}

/// A bias product in the time system `system` whose first value ends and whose
/// second one starts at `boundary`, all with
/// one slope in ns/s.
fn bias_product(system: &str, boundary: (i32, u32, u32), slope: f64) -> BiasSet {
    let (year, day, second) = boundary;
    let split = format!("{year}:{day:03}:{second:05}");
    let mut records = String::new();
    for (kind, svn, prn, station, obs1, obs2) in [
        ("OSB", "G063", "G01", "    ", "C1C", "   "),
        ("OSB", "G063", "G01", "    ", "C1W", "   "),
        ("OSB", "G063", "G01", "    ", "C2W", "   "),
        ("OSB", "G063", "G01", "    ", "L1C", "   "),
        ("OSB", "    ", "G  ", "ALGO", "C1C", "   "),
        ("OSB", "G063", "G01", "ALGO", "C1C", "   "),
        ("DSB", "G063", "G02", "    ", "C1C", "C1W"),
        ("DSB", "    ", "G  ", "ALGO", "C1C", "C1W"),
        ("DSB", "G063", "G01", "ALGO", "C1C", "C1W"),
    ] {
        for (start, end, value) in [
            ("2015:001:00000", split.as_str(), 1.0),
            (&split, "2018:001:00000", 2.0),
        ] {
            // The clock's own observable pair moves by another amount.
            let value = if obs1 == "C1W" { 5.0 * value } else { value };
            records += &format!(
                " {kind}  {svn} {prn} {station:9} {obs1:4} {obs2:4} {start} {end} ns   {value:21.14E} 2.00000E-02 {slope:21.14E} 1.00000E-02\n"
            );
        }
    }
    let text = format!(
        "%=BIA 1.00 TST 2017:001:00000 TST 2015:001:00000 2018:001:00000 A 00000018\n\
         +FILE/REFERENCE\n DESCRIPTION T\n-FILE/REFERENCE\n+BIAS/DESCRIPTION\n \
         BIAS_MODE ABSOLUTE\n TIME_SYSTEM {system}\n \
         SATELLITE_CLOCK_REFERENCE_OBSERVABLES G C1W C2W\n-BIAS/DESCRIPTION\n+BIAS/SOLUTION\n\
         *BIAS SVN_ PRN STATION__ OBS1 OBS2 BIAS_START____ BIAS_END______ UNIT \
         __ESTIMATED_VALUE____ _STD_DEV___ __ESTIMATED_SLOPE____ _STD_DEV___\n{records}-BIAS/SOLUTION\n%=ENDBIA\n"
    );
    BiasSet::parse_bias_sinex(text.as_bytes()).unwrap().value
}

/// Every bias query at one epoch.
fn bias_values(biases: &BiasSet, epoch: Instant) -> Vec<String> {
    let gps = GnssSystem::Gps;
    let second = GnssSatelliteId::new(gps, 2).unwrap();
    let (l1, l2) = (1.575_42e9, 1.2276e9);
    vec![
        format!("{:?}", biases.code_osb_seconds(sat(), "C1C", epoch)),
        format!(
            "{:?}",
            biases.phase_osb_cycles(sat(), "L1C", epoch, Some(l1))
        ),
        format!("{:?}", biases.code_dsb_seconds(second, "C1C", "C1W", epoch)),
        format!(
            "{:?}",
            biases.receiver_code_osb_seconds(gps, "ALGO", "C1C", epoch)
        ),
        format!(
            "{:?}",
            biases.receiver_code_dsb_seconds(gps, "ALGO", "C1C", "C1W", epoch)
        ),
        format!(
            "{:?}",
            biases.sat_receiver_code_osb_seconds(sat(), "ALGO", "C1C", epoch)
        ),
        format!(
            "{:?}",
            biases.sat_receiver_code_dsb_seconds(sat(), "ALGO", "C1C", "C1W", epoch)
        ),
        format!(
            "{:?}",
            biases.code_bias_model_m(sat(), ("C1C", "C2W"), (l1, l2), None, ("C1W", "C2W"), epoch)
        ),
    ]
}

#[test]
fn bias_queries_take_elapsed_time() {
    for leap in &LEAPS {
        let day_of_year = if leap.next.1 == 7 { 182 } else { 1 };
        // UTC: the boundary is the midnight after the label.
        let utc = bias_product("UTC", (leap.next.0, day_of_year, 0), 0.0);
        let before = bias_values(&utc, leap.calendar_form(TimeScale::Utc, -30.0));
        let after = bias_values(&utc, leap.calendar_form(TimeScale::Utc, 30.0));
        for (old, new) in before.iter().zip(&after) {
            assert!(old.contains("Available") || old.starts_with("Ok("), "{old}");
            assert_ne!(old, new);
        }
        for form in [Leap::calendar_form, Leap::record_form] {
            for x in [-0.5, 0.0, 0.25, 0.5, 0.875] {
                let label = form(leap, TimeScale::Utc, x);
                assert_eq!(bias_values(&utc, label), before, "{x}");
            }
            let midnight = form(leap, TimeScale::Utc, 1.0);
            assert_eq!(bias_values(&utc, midnight), after);
        }
        // A slope of 1 ns in a second of elapsed time.
        let sloped = bias_product("UTC", (leap.next.0, day_of_year, 0), 1.0);
        let value_ns = |epoch| match sloped.code_osb_seconds(sat(), "C1C", epoch) {
            BiasLookup::Available { value, .. } => value * 1.0e9,
            other => panic!("{other:?}"),
        };
        for form in [Leap::calendar_form, Leap::record_form] {
            let start = value_ns(form(leap, TimeScale::Utc, -30.0));
            for x in [-0.5, 0.0, 0.25, 0.5, 0.875] {
                let moved = value_ns(form(leap, TimeScale::Utc, x)) - start;
                assert!((moved - (x + 30.0)).abs() < 1.0e-6, "{x}: {moved} ns");
            }
        }
    }
}

#[test]
fn an_almanac_orbit_takes_elapsed_time() {
    let text = include_str!("fixtures/gnss_almanac/navcen_2026_w402.alm");
    for_each_form(|leap, scale, at| {
        let almanac = |reference| GnssAlmanac::parse_yuma(text, reference).unwrap();
        let expected = almanac(leap.gpst_split(0.0));
        for x in LABELS {
            let read = almanac(at(x));
            assert_eq!(
                format!("{:?}", read.records),
                format!("{:?}", expected.records)
            );
            let place = |epoch| {
                let state = read.records[0].satellite_state_at(epoch).unwrap();
                state.position_ecef_m.as_array()
            };
            let off = distance(place(at(x)), place(leap.gpst_split(x)));
            assert!(off < 0.01, "{scale:?} at {x}: {off} m");
            let second = distance(place(at(x)), place(leap.gpst_split(x + 1.0)));
            assert!(second > 1_000.0, "{second} m");
        }
    });
}

#[test]
fn atmosphere_models_take_the_civil_clock() {
    let receiver = Wgs84Geodetic::new(0.8, 0.3, 100.0).unwrap();
    let met = Met::standard(100.0, 0.5).unwrap();
    let klobuchar_params = KlobucharParams {
        alpha: [1e-8, 2e-8, -6e-8, -1e-7],
        beta: [9e4, 1e5, -6e4, -6e5],
    };
    let galileo = GalileoNequickCoeffs {
        ai0: 90.0,
        ai1: 0.1,
        ai2: 0.01,
    };
    let l1 = 1.575_42e9;
    for_each_form(|leap, scale, at| {
        let values = |epoch: Instant| {
            [
                format!(
                    "{:?}",
                    tropo_mapping(MappingModel::Niell, 0.3, receiver, epoch)
                ),
                format!("{:?}", tropo_slant(0.3, receiver, met, epoch)),
                format!(
                    "{:?}",
                    klobuchar(&klobuchar_params, receiver, 0.7, 0.5, epoch, l1)
                ),
                format!(
                    "{:?}",
                    ionosphere_delay(
                        receiver,
                        0.7,
                        0.5,
                        epoch,
                        l1,
                        &IonoModel::Klobuchar(klobuchar_params)
                    )
                ),
            ]
        };
        for x in LABELS {
            let label = values(at(x));
            assert_eq!(
                label,
                values(leap.calendar_form(scale, x + 1.0)),
                "{scale:?} {x}"
            );
            let nequick = |epoch| {
                let model = IonoModel::GalileoNequickG(galileo);
                ionosphere_delay(receiver, 0.7, 0.5, epoch, l1, &model).unwrap()
            };
            let next = nequick(leap.calendar_form(scale, x + 1.0));
            assert!((nequick(at(x)) - next).abs() < 1.0e-12, "{scale:?} {x}");
            // The second before the label is another value of each model that
            // resolves one second.
            let early = values(leap.calendar_form(scale, x - 1.0));
            assert_ne!(label[0], early[0], "{scale:?} {x}");
        }
    });
}

/// UT1 - UTC steps with the end of the inserted second, from -0.408 s to 0.592 s
/// here, while UT1 - TAI goes on.
#[test]
fn ut1_minus_utc_steps_after_the_label() {
    for leap in &LEAPS {
        let midnight_mjd = leap.midnight_jd - 2_400_000.5;
        let ut1_minus_tai_s = -0.408 - (leap.gps_minus_utc_s as f64 - 1.0 + 19.0);
        // Records at midnight, the first or last one on the step, and at noon.
        for days in [
            [-1.0, 0.0, 1.0],
            [-2.0, -1.0, 0.0],
            [0.0, 1.0, 2.0],
            [-1.5, -0.5, 0.5],
            // The 10 microseconds before it, whose Julian date rounds onto midnight.
            [-1.0, -1.0e-5 / 86_400.0, 1.0],
            [-2.0, -1.0, -1.0e-5 / 86_400.0],
        ] {
            let mut text = String::from(
                "version 2\n  MJD Xpole Ypole UT1-UTC LOD Xsig Ysig UTsig LODsig Nr Nf Nt Xrt Yrt \
                 Xrtsig Yrtsig\n",
            );
            for day in days {
                let ut1 = if day < 0.0 { -4_080_000 } else { 5_920_000 };
                let mjd = midnight_mjd + day;
                text += &format!("{mjd} 100 200 {ut1} 0 0 0 0 0 0 0 0 0 0 0 0\n");
            }
            let erp = IgsErpFile::parse(&text).unwrap();
            let check = |epoch: Instant, x: f64| {
                let mut options = ErpEvalOptions::new();
                options.out_of_range_policy = ErpOutOfRangePolicy::ExtrapolateRtklib;
                let value = erp.evaluate_with_options(epoch, options).unwrap();
                let expected = if x < 1.0 { -0.408 } else { 0.592 };
                let off = (value.ut1_minus_utc_s - expected).abs();
                assert!(off < 1.0e-9, "{epoch:?} at {x}: {}", value.ut1_minus_utc_s);
                assert!((value.ut1_minus_tai_s - ut1_minus_tai_s).abs() < 1.0e-9);
                let day_s = if x < 0.0 {
                    x
                } else {
                    x.fract() + (x - 1.0).trunc().max(0.0)
                };
                let mjd = midnight_mjd + day_s / 86_400.0;
                assert!((value.mjd_utc - mjd).abs() < 1.0e-10, "{epoch:?} at {x}");
            };
            // A Julian date in one `f64` rounds the last 20 microseconds before the
            // label onto the midnight, and a Modified one the last 0.3.
            for x in [
                -1.0, -0.5, -1.0e-5, -1.0e-7, 0.0, 0.25, 0.5, 0.875, 1.0, 1.25, 2.5,
            ] {
                for scale in SCALES {
                    check(leap.calendar_form(scale, x), x);
                    check(leap.record_form(scale, x), x);
                }
                check(leap.gpst(x), x);
                check(leap.gpst_split(x), x);
                let gpst_ns = match leap.gpst(x).repr {
                    InstantRepr::Nanos(nanos) => nanos,
                    InstantRepr::JulianDate(_) => unreachable!(),
                };
                for (scale, minus_gpst_ns) in [
                    (TimeScale::Tai, 19_000_000_000),
                    (TimeScale::Tt, 51_184_000_000),
                    (TimeScale::Bdt, -14_000_000_000),
                    (TimeScale::Gst, 0),
                ] {
                    check(Instant::from_nanos(scale, gpst_ns + minus_gpst_ns), x);
                }
            }
            for (mjd, expected) in [
                (midnight_mjd - 1.0e-5 / 86_400.0, -0.408),
                (midnight_mjd.next_down(), -0.408),
                (midnight_mjd, 0.592),
            ] {
                let options = ErpEvalOptions::new()
                    .with_out_of_range_policy(ErpOutOfRangePolicy::ExtrapolateRtklib);
                let value = erp.evaluate_at_utc_mjd(mjd, options).unwrap();
                assert!((value.ut1_minus_utc_s - expected).abs() < 1.0e-9, "{mjd}");
                assert!((value.ut1_minus_tai_s - ut1_minus_tai_s).abs() < 1.0e-9);
            }
        }
    }
}

#[test]
fn ionosphere_maps_and_passes_refuse_a_label() {
    let found = find_exact_passes(
        station_satellite().elements(),
        STATION,
        UtcInstant::from_utc(2016, 12, 31, 0, 0, 0, 0).unwrap(),
        UtcInstant::from_utc(2016, 12, 31, 20, 0, 0, 0).unwrap(),
        Default::default(),
    )
    .unwrap()[0];
    let receiver = Wgs84Geodetic::new(0.8, 0.3, 100.0).unwrap();
    let l1 = 1.575_42e9;
    for_each_form(|leap, _, at| {
        let utc = |x| leap.calendar_form(TimeScale::Utc, x);
        let grid = |first: Instant, last: Instant| TecGridSamples {
            map_epochs: vec![first, last],
            lat_nodes_deg: vec![60.0, 40.0],
            lon_nodes_deg: vec![0.0, 20.0],
            dlat_deg: -20.0,
            dlon_deg: 20.0,
            shell_height_km: 450.0,
            base_radius_km: 6371.0,
            exponent: -1,
            tec_maps: vec![vec![vec![Some(10.0); 2]; 2], vec![vec![Some(99.0); 2]; 2]],
            rms_maps: vec![],
            height_maps: vec![],
            header: IonexHeader::new(IonexMappingFunction::CosZ),
        };
        let maps = Ionex::from_samples(grid(utc(-1_800.0), utc(1_801.0))).unwrap();
        assert!(ionex_slant_delay(&maps, receiver, 0.8, 0.0, utc(-1.0), l1).is_ok());
        let selected =
            select_ionex(std::slice::from_ref(&maps), utc(-1.0), Default::default()).unwrap();
        for x in LABELS {
            let label = at(x);
            assert!(ionex_slant_delay(&maps, receiver, 0.8, 0.0, label, l1).is_err());
            assert!(selected.slant_delay(receiver, 0.8, 0.0, label, l1).is_err());
            let request = [IonexSlantRequest::new(receiver, 0.8, 0.0, label, l1)];
            assert!(ionex_slant_delays(&maps, &request, &mut [0.0]).is_err());
            assert!(maps.slant_delays_batch(&request, &mut [0.0]).is_err());
            assert!(Ionex::from_samples(grid(utc(-1_800.0), label)).is_err());
            assert!(select_ionex(std::slice::from_ref(&maps), label, Default::default()).is_err());

            let pass = |event| {
                let mut pass = found;
                pass.culmination = event;
                pass
            };
            assert!(pass(utc(-1.0)).to_utc_pass().is_some());
            assert!(pass(label).to_utc_pass().is_none());
        }
    });
}

#[test]
fn sp3_fits_take_a_label_at_its_elapsed_time() {
    for leap in &LEAPS {
        for scale in SCALES {
            let system = if scale == TimeScale::Utc {
                "UTC"
            } else {
                "GLO"
            };
            // Records on the label, and the same orbit in GPST.
            let own = orbit_product(system, 300.0, |x| leap.record(scale, x));
            let gpst = orbit_product("GPS", 300.0, |x| leap.gpst_record(x));
            assert_eq!(own.epochs[12], leap.record_form(scale, 0.0));
            let options = OrbitFitOptions::default();
            let fit = |product: &Sp3| {
                let report = fit_sp3_precise_orbit(product, sat(), &options).unwrap();
                report.fits[&sat()].initial_state.position_array()
            };
            // Kilometers; the satellite moves 3.9 km in a second.
            let from = distance(fit(&own), fit(&gpst)) * 1_000.0;
            assert!(from < 0.05, "{scale:?}: {from} m");
        }
    }
}

/// The orbit of [`circular_orbit_m`], a record each `step` seconds from twelve
/// steps before the label to twelve after it.
fn orbit_product(system: &str, step: f64, record: impl Fn(f64) -> String) -> Sp3 {
    let mut text = format!(
        "#cP{} {:7} ORBIT IGS14 FIT  TST\n\
         ## 1930 000000.00000000 {:14.8} 57753 0.9583333333333\n\
         +    1   G01{}\n++         0{}\n\
         %c G  cc {system} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n\
         %f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         %i    0    0    0    0      0      0      0      0         0\n/* TEST\n",
        record(-12.0 * step),
        25,
        step,
        "  0".repeat(16),
        "  0".repeat(16),
    );
    for k in -12..=12 {
        let x = f64::from(k) * step;
        let [px, py, pz] = circular_orbit_m(x).map(|v| v / 1_000.0);
        text += &format!(
            "*  {}\nPG01{px:14.6}{py:14.6}{pz:14.6}{:14.6}\n",
            record(x),
            1.0
        );
    }
    text += "EOF\n";
    Sp3::parse(text.as_bytes()).unwrap()
}

/// The Earth-fixed position on a circular orbit, meters, `t` seconds after its
/// ascending node, for the leap second tests after `23:59:60` UTC.
fn circular_orbit_m(t: f64) -> [f64; 3] {
    let (r, a) = (26_560_000.0, 1.4585e-4 * t);
    let (x, y) = (r * libm::cos(a), r * libm::sin(a) * 0.57);
    let turned = 7.292_115e-5 * t;
    let (sin, cos) = (libm::sin(turned), libm::cos(turned));
    [
        cos * x + sin * y,
        cos * y - sin * x,
        r * libm::sin(a) * 0.82,
    ]
}

#[test]
fn a_comparison_window_counts_the_leap_second() {
    let nav = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
    ))
    .unwrap();
    let broadcast = BroadcastEphemeris::from_nav(&nav).unwrap();
    for leap in &LEAPS {
        let report = |product: &Sp3, precise_start: JulianDateSplit| {
            let window = CompareWindow {
                broadcast_window_j2000_s: (646_329_600.0, 646_329_606.0),
                precise_start,
                step_s: 0.5,
                velocity_half_s: 0.75,
            };
            compare_window(&broadcast, product, &[sat()], &window).unwrap()
        };
        let pair = |epoch: Instant| epoch.julian_date().unwrap();
        for start in [-3.0, 0.0, 0.25, -5.0] {
            let gps = product(leap, "GPS", TimeScale::Gpst, 1.0);
            let expected = report(&gps, pair(leap.gpst_split(start)));
            assert_eq!(expected.overall.count, 13);
            for scale in SCALES {
                let system = if scale == TimeScale::Utc {
                    "UTC"
                } else {
                    "GLO"
                };
                let civil = product(leap, system, scale, 1.0);
                for epoch in [
                    leap.calendar_form(scale, start),
                    leap.record_form(scale, start),
                ] {
                    let found = report(&civil, pair(epoch));
                    assert_eq!(found.overall.count, 13);
                    for (a, b) in [
                        (found.overall.radial_rms_m, expected.overall.radial_rms_m),
                        (found.overall.along_rms_m, expected.overall.along_rms_m),
                        (found.overall.cross_max_m, expected.overall.cross_max_m),
                        (found.overall.clock_rms_m, expected.overall.clock_rms_m),
                    ] {
                        let (a, b) = (a.unwrap(), b.unwrap());
                        assert!((a - b).abs() < 0.01, "{scale:?} {start}: {a} {b}");
                    }
                }
            }
        }
    }
}

#[test]
fn counts_without_leap_seconds_map_or_refuse_a_label() {
    for_each_form(|leap, scale, at| {
        let hour_s = if scale == TimeScale::Glonasst {
            10_800.0
        } else {
            0.0
        };
        for x in LABELS {
            let epoch = at(x);
            // The civil clock: the same fraction of the second after the label.
            let second = second_of_day_from_instant(epoch);
            assert!((second - hour_s - x).abs() < 1.0e-9, "{second}");
            let date = julian_date_from_instant(epoch);
            assert!((date - leap.boundary_jd(scale)).abs() < 1.1e-5, "{date}");
            assert!(date >= leap.boundary_jd(scale));

            assert!(ModifiedJulianDateSplit::from_instant(epoch).is_err());
            assert!(epoch.gps_coord_seconds().is_err());
            assert_eq!(pass_instant_to_utc_epoch(epoch), None);
        }
    });
}

#[test]
fn a_time_just_before_the_leap_second_is_no_label() {
    for leap in &LEAPS {
        let (y, m, d) = leap.date;
        for digits in ["99999999999999", "9999999999999999", "99999999999999999999"] {
            let text = format!("{y}-{m:02}-{d:02}T23:59:59.{digits}Z");
            let parsed =
                Instant::parse_iso8601(&text, TimeScale::Utc, Iso8601Options::default()).unwrap();
            let label = instant_to_calendar(parsed).unwrap();
            assert_eq!((label.hour, label.minute), (23, 59), "{text}");
            assert!((59.999..60.0).contains(&label.second), "{text}");
        }
        // One `f64` Julian date 40 microseconds after the midnight.
        let date = JulianDateSplit::new(leap.midnight_jd.next_up(), 0.0).unwrap();
        let label = instant_to_calendar(Instant::from_julian_date(TimeScale::Utc, date)).unwrap();
        assert_eq!((label.hour, label.minute), (0, 0));

        // The second before midnight, from a Modified Julian Date and from a
        // clock field below zero.
        let half_s = 0.5 / 86_400.0;
        let mjd =
            ModifiedJulianDateSplit::new(TimeScale::Utc, leap.midnight_jd - 2_400_000.5, -half_s);
        let (y, m, d) = leap.next;
        let civil = Instant::from_utc_civil(y, i32::from(m), i32::from(d), 0, 0, -0.5).unwrap();
        for epoch in mjd
            .ok()
            .and_then(|mjd| mjd.to_instant().ok())
            .into_iter()
            .chain([civil])
        {
            let label = instant_to_calendar(epoch).unwrap();
            assert_eq!((label.hour, label.minute), (23, 59));
            assert!((label.second - 59.5).abs() < 1.0e-9, "{}", label.second);
        }
    }
}
