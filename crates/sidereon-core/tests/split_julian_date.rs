//! A split Julian date stands for the sum of its two parts. The functions called
//! here give the same result for each split of a time.

use std::fmt::Debug;

use sidereon_core::astro::almanac::{moon_phase_deg_jd, AlmanacTimeScale, EphemerisSource};
use sidereon_core::astro::frames::EarthOrientation;
use sidereon_core::astro::passes::{
    look_angle_arc_at_instants, look_angle_at_instant, pass_instant_to_utc_epoch, GroundStation,
};
use sidereon_core::astro::sgp4::{fit_tle, FitConfig, FitEpoch, FitSample, JulianDate, Satellite};
use sidereon_core::astro::tca::{
    find_tca_candidates, teme_to_gcrs_position_covariance, TcaFinderOptions,
};
use sidereon_core::astro::time::{
    civil_from_split_julian_date, fractional_day_of_year_from_instant, instant_to_calendar,
    instant_to_day_of_year, instant_to_gnss_week_tow, instant_to_gps_week_tow,
    instant_to_j2000_seconds, instant_to_rounded_unix_microseconds,
    instant_to_rounded_utc_unix_microseconds, instant_to_rounded_whole_j2000_seconds,
    instant_to_unix_nanoseconds, julian_date_from_instant, second_of_day_from_instant,
    split_julian_date, CdsDayWidth, CdsEpoch, CdsSubmillisResolution, CucEpoch, GpsCoordDays,
    GpsCoordSeconds, Instant, JulianDateSplit, LeapSecondHandling, TimeRounding, TimeScale,
    TimeScales,
};
use sidereon_core::atmosphere::{ionex_slant_delay, klobuchar, Ionex, KlobucharParams};
use sidereon_core::atmosphere::{tropo_mapping, tropo_slant, MappingModel, Met};
use sidereon_core::bias::BiasSet;
use sidereon_core::ephemeris::Sp3;
use sidereon_core::frame::Wgs84Geodetic;
use sidereon_core::gnss_almanac::GnssAlmanac;
use sidereon_core::igs_erp::IgsErpFile;
use sidereon_core::rinex::clock::{ClockWritePolicy, RinexClock};

const ISS_L1: &str = "1 25544U 98067A   26168.18949189  .00009113  00000+0  17172-3 0  9996";
const ISS_L2: &str = "2 25544  51.6332 300.0813 0004737 195.1146 164.9702 15.49273435571752";

const SCALES: [TimeScale; 11] = [
    TimeScale::Utc,
    TimeScale::Tai,
    TimeScale::Tt,
    TimeScale::Tcg,
    TimeScale::Tdb,
    TimeScale::Tcb,
    TimeScale::Gpst,
    TimeScale::Gst,
    TimeScale::Bdt,
    TimeScale::Glonasst,
    TimeScale::Qzsst,
];

/// Splits of `midnight + part/1024` days. All parts are exact, so all splits
/// hold the same time.
fn splits(midnight: f64, part: i32) -> Vec<(f64, f64)> {
    let fraction = f64::from(part) / 1024.0;
    [
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
        -0.25,
        fraction,
        0.375,
        1.0 / 1024.0,
    ]
    .into_iter()
    .map(|shift| (midnight + shift, fraction - shift))
    .filter(|(_, rest)| (-1.0..=1.0).contains(rest))
    .collect()
}

fn differences<T: Debug>(
    found: &mut Vec<String>,
    name: &str,
    splits: &[(f64, f64)],
    f: impl Fn(f64, f64) -> T,
) {
    let expected = format!("{:?}", f(splits[0].0, splits[0].1));
    for &(whole, fraction) in &splits[1..] {
        let actual = format!("{:?}", f(whole, fraction));
        if actual != expected {
            found.push(format!(
                "{name} ({whole}, {fraction}): {actual:.300} instead of {expected:.300}"
            ));
        }
    }
}

#[test]
fn every_split_of_a_time_gives_the_same_result() {
    let mut found = Vec::new();
    let tle = Satellite::from_tle(ISS_L1, ISS_L2).unwrap();
    let station = GroundStation {
        latitude_deg: 45.0,
        longitude_deg: 10.0,
        altitude_m: 100.0,
    };
    let receiver = Wgs84Geodetic::new(0.7, 0.2, 100.0).unwrap();
    let met = Met {
        pressure_hpa: 1013.0,
        temperature_k: 290.0,
        relative_humidity: 0.5,
    };
    let iono = KlobucharParams {
        alpha: [1.1e-8, 1.5e-8, -5.9e-8, -1.2e-7],
        beta: [92160.0, 131072.0, -131072.0, -458752.0],
    };
    let bias = BiasSet::parse_bias_sinex(include_bytes!("fixtures/bias/made_up_osb_202606.bia"))
        .unwrap()
        .value;
    let erp = IgsErpFile::parse(include_str!(
        "fixtures/igs_erp/IGS0OPSFIN_20240350000_07D_01D_ERP.ERP"
    ))
    .unwrap();
    let ionex = Ionex::parse(include_bytes!(
        "fixtures/ionex/COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX"
    ))
    .unwrap();
    for (midnight, part) in [
        (2_461_208.5, 321),
        (2_461_208.5, 769),
        (2_461_208.5, 0),
        // The last and the first day beside an inserted second.
        (2_457_753.5, 1023),
        (2_457_754.5, 1),
        (2_460_347.5, 200),
        (2_460_310.5, 127),
        (2_460_310.5, 640),
        (2_440_000.5, 512),
        (1_721_100.5, 700),
    ] {
        let splits = splits(midnight, part);
        differences(
            &mut found,
            "civil_from_split",
            &splits,
            civil_from_split_julian_date,
        );
        differences(&mut found, "from_tt_split", &splits, |w, f| {
            TimeScales::from_tt_split(w, f).map(|t| (t.jd_tt, t.jd_ut1, t.jd_tdb))
        });
        differences(&mut found, "moon_phase_deg_jd", &splits, |w, f| {
            moon_phase_deg_jd(
                EphemerisSource::Analytic,
                AlmanacTimeScale::Tt,
                JulianDateSplit::new(w, f).unwrap(),
            )
        });
        // python-sgp4's subtraction takes each part on its own, so only the last
        // digits depend on the split.
        let position = |(w, f): (f64, f64)| tle.propagate_jd(JulianDate(w, f)).map(|p| p.position);
        if let Ok(expected) = position(splits[0]) {
            for &split in &splits {
                let actual = position(split).unwrap();
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() < 1.0e-9, "propagate_jd {split:?}: {a} {b}");
                }
            }
        }
        differences(
            &mut found,
            "teme_to_gcrs_position_covariance",
            &splits,
            |w, f| {
                teme_to_gcrs_position_covariance(
                    [[1.0, 0.2, 0.1], [0.2, 2.0, 0.3], [0.1, 0.3, 3.0]],
                    JulianDate(w, f),
                )
            },
        );
        for scale in SCALES {
            let mut check = |name: &str, f: &dyn Fn(Instant) -> String| {
                differences(&mut found, &format!("{name} {scale:?}"), &splits, |w, r| {
                    f(Instant::from_julian_date(
                        scale,
                        JulianDateSplit::new(w, r).unwrap(),
                    ))
                });
            };
            check("julian_date", &|t| {
                format!("{:?}", julian_date_from_instant(t))
            });
            check("day_of_year", &|t| {
                format!("{:?}", fractional_day_of_year_from_instant(t))
            });
            check("second_of_day", &|t| {
                format!("{:?}", second_of_day_from_instant(t))
            });
            check("calendar", &|t| format!("{:?}", instant_to_calendar(t)));
            check("day_of_year_label", &|t| {
                format!("{:?}", instant_to_day_of_year(t))
            });
            check("j2000", &|t| format!("{:?}", instant_to_j2000_seconds(t)));
            check("unix_ns", &|t| {
                format!("{:?}", instant_to_unix_nanoseconds(t))
            });
            check("gnss_week", &|t| {
                format!("{:?}", instant_to_gnss_week_tow(t))
            });
            check("gps_week", &|t| format!("{:?}", instant_to_gps_week_tow(t)));
            check("rounded", &|t| {
                let (r, l) = (TimeRounding::Nearest, LeapSecondHandling::FollowingSecond);
                format!(
                    "{:?} {:?} {:?}",
                    instant_to_rounded_unix_microseconds(t, r, l),
                    instant_to_rounded_utc_unix_microseconds(t, r, l),
                    instant_to_rounded_whole_j2000_seconds(t, r, l)
                )
            });
            check("iso8601", &|t| {
                format!("{:?} {:?}", t.to_iso8601(9), t.to_iso8601_full_precision())
            });
            check("cds", &|t| {
                format!(
                    "{:?}",
                    t.to_ccsds_cds(
                        CdsEpoch::Standard1958,
                        CdsDayWidth::Bits16,
                        CdsSubmillisResolution::Picoseconds
                    )
                )
            });
            check("cuc", &|t| {
                format!("{:?}", t.to_ccsds_cuc(CucEpoch::Standard1958Tai, 4, 3))
            });
            check("gps_coord", &|t| {
                format!(
                    "{:?} {:?} {:?}",
                    GpsCoordSeconds::from_instant(t),
                    GpsCoordDays::from_instant(t),
                    t.gps_coord_seconds()
                )
            });
            // A TT split on noon keeps Skyfield's own last digits.
            if scale != TimeScale::Tt {
                check("utc_epoch", &|t| {
                    format!("{:?}", pass_instant_to_utc_epoch(t))
                });
            }
            check("frames", &|t| {
                format!("{:?}", EarthOrientation::from_instant(t))
            });
            check("erp", &|t| format!("{:?}", erp.evaluate(t)));
            check("look_angle", &|t| {
                format!("{:?}", look_angle_at_instant(tle.elements(), station, t))
            });
            check("look_arc", &|t| {
                format!("{:?}", look_angle_arc_at_instants(&tle, station, &[t]))
            });
            check("mapping", &|t| {
                format!(
                    "{:?} {:?}",
                    tropo_mapping(MappingModel::Niell, 0.5, receiver, t),
                    tropo_mapping(
                        MappingModel::Vmf1 {
                            ah: 0.00121,
                            aw: 0.00061
                        },
                        0.5,
                        receiver,
                        t
                    )
                )
            });
            check("slant", &|t| {
                format!("{:?}", tropo_slant(0.5, receiver, met, t))
            });
            check("klobuchar", &|t| {
                format!("{:?}", klobuchar(&iono, receiver, 0.5, 1.0, t, 1_575.42e6))
            });
            check("ionex", &|t| {
                format!(
                    "{:?}",
                    ionex_slant_delay(&ionex, receiver, 0.5, 1.0, t, 1_575.42e6)
                )
            });
            check("bias", &|t| {
                format!(
                    "{:?}",
                    bias.code_osb_seconds("G01".parse().unwrap(), "C1W", t)
                )
            });
        }
    }
    let count = found.len();
    assert!(
        found.is_empty(),
        "{count} differences\n{}",
        found.join("\n")
    );
}

#[test]
fn an_orbit_product_takes_every_split_of_a_time() {
    let product = Sp3::parse(include_bytes!(
        "fixtures/sp3/COD0OPSFIN_20250151030_03H_15M_ORB_G04.SP3"
    ))
    .unwrap();
    let satellite = "G04".parse().unwrap();
    let text = product.to_sp3_string().unwrap();
    let mut found = Vec::new();
    // 2025-01-15 10:30 to 13:15.
    for part in [448, 460, 512, 517, 560] {
        differences(&mut found, "sp3", &splits(2_460_690.5, part), |w, f| {
            product
                .position(
                    satellite,
                    Instant::from_julian_date(
                        product.header.time_scale,
                        JulianDateSplit::new(w, f).unwrap(),
                    ),
                )
                .unwrap()
        });
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
    // Shifts that leave every fraction exact, so that the times stay the same.
    for shift in [0.25, 0.4375, 0.5] {
        let mut moved = product.clone();
        for epoch in &mut moved.epochs {
            let split = epoch.julian_date().unwrap();
            *epoch = Instant::from_julian_date(
                epoch.scale,
                JulianDateSplit::new(split.jd_whole + shift, split.fraction - shift).unwrap(),
            );
        }
        assert_eq!(moved.to_sp3_string().unwrap(), text, "{shift}");
    }
}

#[test]
fn a_close_approach_does_not_depend_on_the_split_of_the_window() {
    let first = Satellite::from_tle(ISS_L1, ISS_L2).unwrap();
    let mut elements = first.elements().clone();
    elements.inclination_deg = 98.0;
    let second = Satellite::from_elements(&elements).unwrap();
    let find = |shift: f64| {
        find_tca_candidates(
            &first,
            &second,
            JulianDate(2_461_208.5 + shift, 0.25 - shift),
            JulianDate(2_461_208.5 + shift, 0.375 - shift),
            TcaFinderOptions::default(),
        )
        .unwrap()
    };
    let expected = find(0.0);
    assert!(!expected.is_empty());
    for shift in [0.25, 0.5, -0.25, 1.0] {
        let actual = find(shift);
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(&expected) {
            let days = (a.tca_time.0 - b.tca_time.0) + (a.tca_time.1 - b.tca_time.1);
            assert!((days * 86_400.0).abs() < 2.0e-3, "{shift}: {days}");
            assert!((a.miss_distance_km - b.miss_distance_km).abs() < 1.0e-6);
        }
    }
}

fn arc(shift: f64) -> Vec<FitSample> {
    let truth = Satellite::from_tle(ISS_L1, ISS_L2).unwrap();
    (0..=24)
        .map(|index| {
            let fraction = f64::from(index) / 256.0;
            let state = truth
                .propagate_jd(JulianDate(2_461_208.5, fraction))
                .unwrap();
            FitSample {
                epoch: JulianDate(2_461_208.5 + shift, fraction - shift),
                position_teme_km: state.position,
                velocity_teme_km_s: Some(state.velocity),
            }
        })
        .collect()
}

#[test]
fn the_epoch_of_a_fitted_element_set_does_not_depend_on_the_split() {
    for index in [0_i32, 5, 12, 24] {
        let fraction = f64::from(index) / 256.0;
        let config = |shift: f64| {
            let mut config = FitConfig::default();
            config.epoch = FitEpoch::Jd(JulianDate(2_461_208.5 + shift, fraction - shift));
            config
        };
        let expected = fit_tle(&arc(0.0), &config(0.0)).unwrap();
        for shift in [0.25, 0.5, -0.25, 0.375, 1.0, fraction] {
            let fit = fit_tle(&arc(shift), &config(shift)).unwrap();
            assert_eq!(fit.line1[18..32], expected.line1[18..32], "{index} {shift}");
            assert_eq!(fit.omm.epoch, expected.omm.epoch, "{index} {shift}");
        }
    }
}

#[test]
fn civil_time_of_a_split_beside_midnight() {
    for (whole, fraction, expected) in [
        (2_461_208.25, 0.0, (2026, 6, 16, 18, 0, 0.0)),
        (2_461_208.25, 0.5, (2026, 6, 17, 6, 0, 0.0)),
        (2_461_208.0, 0.5, (2026, 6, 17, 0, 0, 0.0)),
        (2_461_208.5, -0.25, (2026, 6, 16, 18, 0, 0.0)),
        (2_461_208.5, 1.0, (2026, 6, 18, 0, 0, 0.0)),
        (0.0, 0.0, (-4713, 11, 24, 12, 0, 0.0)),
        (-0.25, 0.0, (-4713, 11, 24, 6, 0, 0.0)),
    ] {
        assert_eq!(
            civil_from_split_julian_date(whole, fraction),
            expected,
            "({whole}, {fraction})"
        );
    }
    // One bit below noon and to the rounding of the fraction, the next midnight.
    assert_eq!(
        civil_from_split_julian_date(2_461_209.0, 0.499_999_999_999_999_94),
        (2026, 6, 18, 0, 0, 0.0)
    );
    let covariance = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
    assert_eq!(
        teme_to_gcrs_position_covariance(
            covariance,
            JulianDate(2_461_209.0, 0.499_999_999_999_999_94)
        ),
        teme_to_gcrs_position_covariance(covariance, JulianDate(2_461_209.5, 0.0))
    );
    assert!(civil_from_split_julian_date(f64::NAN, 0.0).5.is_nan());
    assert!(civil_from_split_julian_date(2_461_208.5, f64::INFINITY)
        .5
        .is_nan());
    // The nearest fraction of the day before is 1, so the time is the midnight.
    assert_eq!(
        civil_from_split_julian_date(2_461_208.5, -1.0e-20),
        (2026, 6, 17, 0, 0, 0.0)
    );
    for second in [0.0, 0.1, 59.999_999] {
        let (whole, fraction) = split_julian_date(2026, 6, 17, 23, 59, second);
        let civil = civil_from_split_julian_date(whole, fraction);
        assert_eq!((civil.3, civil.4), (23, 59));
        assert!((civil.5 - second).abs() < 2.0e-11, "{civil:?}");
    }
}

#[test]
fn clock_fields_stay_in_range_beside_every_second() {
    for second in 0..=86_400_u32 {
        let fraction = f64::from(second) / 86_400.0;
        for fraction in [fraction.next_down(), fraction, fraction.next_up()] {
            for (whole, fraction) in [(2_461_208.5, fraction), (2_461_209.0, fraction - 0.5)] {
                let civil = civil_from_split_julian_date(whole, fraction);
                assert!(
                    (0..24).contains(&civil.3)
                        && (0..60).contains(&civil.4)
                        && (0.0..60.0).contains(&civil.5),
                    "({whole}, {fraction}): {civil:?}"
                );
            }
        }
    }
}

#[test]
fn a_split_is_carried_to_its_day_without_loss() {
    // The seconds are those of the exact sums; one `f64` sum of the two parts is
    // up to 20 microseconds beside them.
    for (whole, fraction, civil) in [
        (
            2_461_209.0,
            0.123_456_789_012_345,
            (2026, 6, 17, 14, 57, 46.666_570_666_607_77),
        ),
        (
            2_461_208.3,
            0.4,
            (2026, 6, 17, 4, 47, 59.999_983_906_747_83),
        ),
        (
            2_461_209.5,
            -0.123_456_789_012_345,
            (2026, 6, 17, 21, 2, 13.333_429_333_392_228),
        ),
        (
            2_461_208.75,
            0.987_654_321_098_765_4,
            (2026, 6, 18, 5, 42, 13.333_342_933_329_39),
        ),
    ] {
        let actual = civil_from_split_julian_date(whole, fraction);
        assert_eq!(
            (actual.0, actual.1, actual.2, actual.3, actual.4),
            (civil.0, civil.1, civil.2, civil.3, civil.4),
            "({whole}, {fraction})"
        );
        assert!(
            (actual.5 - civil.5).abs() < 1.0e-10,
            "({whole}, {fraction}): {actual:?}"
        );
    }
}

fn instant(scale: TimeScale, whole: f64, fraction: f64) -> Instant {
    Instant::from_julian_date(scale, JulianDateSplit::new(whole, fraction).unwrap())
}

#[test]
fn a_clock_file_takes_every_split_of_a_time_beside_an_inserted_second() {
    // The midnights after the inserted seconds of 2016 and June 1972, one without,
    // and two of the years with a drifting offset.
    for midnight in [
        2_457_754.5,
        2_441_499.5,
        2_461_208.5,
        2_439_887.5,
        2_439_000.5,
    ] {
        for scale in [TimeScale::Utc, TimeScale::Glonasst, TimeScale::Gpst] {
            let clock = RinexClock::from_instant_series_rows(
                scale,
                vec![(
                    "G01".to_owned(),
                    vec![
                        (instant(scale, midnight - 1.0, 0.25), 0.0),
                        (instant(scale, midnight, 0.75), 129_600.0),
                    ],
                )],
            )
            .unwrap();
            let mut found = Vec::new();
            for part in [-512, -256, -128, -1, 0, 1, 127, 128, 129, 256, 512] {
                let day = if part < 0 { midnight - 1.0 } else { midnight };
                let part = if part < 0 { part + 1024 } else { part };
                differences(&mut found, "clock", &splits(day, part), |w, f| {
                    clock
                        .clock_s_at_instant("G01", instant(scale, w, f))
                        .unwrap()
                });
            }
            assert!(found.is_empty(), "{scale:?} {}", found.join("\n"));
        }
    }
}

#[test]
fn clock_rows_beside_an_inserted_second_are_in_time_order() {
    let utc = |whole, fraction| instant(TimeScale::Utc, whole, fraction);
    let row = |first, second| {
        RinexClock::from_instant_series_rows(
            TimeScale::Utc,
            vec![("G01".to_owned(), vec![(first, 0.0), (second, 1.0)])],
        )
    };
    // 23:59:58.5, 23:59:59, 23:59:60.5 and midnight, the third in the stored form
    // of a label within the inserted second.
    let times = [
        utc(2_457_754.5, -1.5 / 86_400.0),
        utc(2_457_753.5, 86_399.0 / 86_400.0),
        utc(2_457_754.5, -0.5 / 86_400.0),
        utc(2_457_754.5, 0.0),
    ];
    for (i, &first) in times.iter().enumerate() {
        for &second in &times[i + 1..] {
            assert!(row(first, second).is_ok(), "{first:?} {second:?}");
            assert!(row(second, first).is_err(), "{second:?} {first:?}");
        }
    }
    // The last bias is held for the same time from either split.
    let clock = row(utc(2_457_753.5, 0.5), utc(2_457_753.5, 0.75)).unwrap();
    for query in [
        utc(2_457_753.5, 0.75 + 1.0 / 128.0),
        utc(2_457_754.5, -0.25 + 1.0 / 128.0),
    ] {
        assert!(clock.clock_s_at_instant("G01", query).unwrap().is_some());
    }
}

#[test]
fn an_almanac_reference_does_not_depend_on_its_split() {
    let text = include_str!("fixtures/gnss_almanac/navcen_2026_w402.alm");
    let mut found = Vec::new();
    for scale in [
        TimeScale::Utc,
        TimeScale::Glonasst,
        TimeScale::Gpst,
        TimeScale::Bdt,
    ] {
        for part in [0, 321, 1023] {
            differences(&mut found, "yuma", &splits(2_461_208.5, part), |w, f| {
                let almanac = GnssAlmanac::parse_yuma(text, instant(scale, w, f)).unwrap();
                let entry = &almanac.records[0];
                (
                    entry.toa_instant(),
                    entry.position_ecef_at(instant(scale, w, f)),
                )
            });
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

#[test]
fn a_clock_file_is_written_with_the_same_epoch_for_every_split() {
    let text = |scale, whole, fraction| {
        RinexClock::from_instant_series_rows(
            scale,
            vec![(
                "G01".to_owned(),
                vec![(instant(scale, whole, fraction), 1.0e-6)],
            )],
        )
        .unwrap()
        .to_rinex_string_with_policy(ClockWritePolicy::lenient())
        .unwrap()
        .0
    };
    for scale in [TimeScale::Utc, TimeScale::Gpst] {
        for midnight in [2_457_754.5, 2_461_208.5, 2_439_004.5] {
            for part in [-256, -1, 0, 1, 256] {
                let day = if part < 0 { midnight - 1.0 } else { midnight };
                let part = if part < 0 { part + 1024 } else { part };
                let mut found = Vec::new();
                differences(&mut found, "text", &splits(day, part), |w, f| {
                    text(scale, w, f)
                });
                assert!(found.is_empty(), "{scale:?} {}", found.join("\n"));
            }
        }
    }
    // Half a second before the midnight after the step of 0.1 s in 1965.
    let written = text(TimeScale::Utc, 2_439_004.5, -0.5 / 86_400.0);
    assert_eq!(
        written,
        text(TimeScale::Utc, 2_439_003.5, 1.0 - 0.5 / 86_400.0)
    );
    assert!(written.contains("1965 08 31 23 59 59.500000"), "{written}");
}
