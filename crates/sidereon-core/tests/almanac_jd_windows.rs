use core::f64::consts::{PI, TAU};

use sidereon_core::astro::almanac::{
    lunar_solar_eclipses, lunar_solar_eclipses_jd, moon_phase_deg, moon_phase_deg_jd, moon_phases,
    moon_phases_jd, seasons, seasons_jd, AlmanacError, AlmanacTimeScale, EclipseKind,
    EphemerisSource, MoonPhaseKind, SeasonKind,
};
use sidereon_core::astro::constants::astro::AU_KM;
use sidereon_core::astro::constants::time::{J2000_JD, SECONDS_PER_DAY};
use sidereon_core::astro::passes::UtcInstant;
use sidereon_core::astro::spk::Spk;
use sidereon_core::astro::time::JulianDateSplit;

/// Build a small little-endian DAF/SPK Type 2 binary kernel containing the four
/// DE-style segments (`0 -> 3`, `3 -> 399`, `3 -> 301`, `0 -> 10`) over
/// `[jd_start, jd_end]` TDB.
///
/// The Sun sits at the SSB, the Earth–Moon barycentre follows a circular 1 AU
/// orbit in the J2000 ecliptic plane, and the Moon and Earth orbit their
/// barycentre in the same plane with a 29.53-day synodic period and 365,000 km
/// separation so every new moon produces a total solar eclipse and every full
/// moon produces a total lunar eclipse.
fn build_synthetic_de_spk(jd_start: f64, jd_end: f64, initial_earth_lon_rad: f64) -> Spk {
    const DAF_RECORD_BYTES: usize = 1024;
    const BINARY_FORMAT_OFFSET: usize = 88;
    const CHEB_TERMS: usize = 9;
    const RSIZE: usize = 2 + 3 * CHEB_TERMS;
    const OBLIQUITY_J2000_RAD: f64 = 23.439_291_1_f64 * PI / 180.0;
    const EARTH_PERIOD_DAYS: f64 = 365.25;
    const SYNODIC_PERIOD_DAYS: f64 = 29.53;
    const MOON_EARTH_KM: f64 = 365_000.0;
    const MOON_MASS_FRACTION: f64 = 1.0 / 82.300_567;

    let et_start = (jd_start - J2000_JD) * SECONDS_PER_DAY;
    let et_end = (jd_end - J2000_JD) * SECONDS_PER_DAY;
    let total_days = jd_end - jd_start;
    let n_records = ((total_days / 4.0).ceil() as usize).max(1);
    let intlen = (et_end - et_start) / n_records as f64;
    let seg_doubles = n_records * RSIZE + 4;

    let cos_eps = libm::cos(OBLIQUITY_J2000_RAD);
    let sin_eps = libm::sin(OBLIQUITY_J2000_RAD);
    let ecliptic_to_icrf =
        |x_ecl: f64, y_ecl: f64| -> [f64; 3] { [x_ecl, y_ecl * cos_eps, y_ecl * sin_eps] };

    let omega_earth = TAU / (EARTH_PERIOD_DAYS * SECONDS_PER_DAY);
    let omega_synodic = TAU / (SYNODIC_PERIOD_DAYS * SECONDS_PER_DAY);
    // Start 2 days before a new moon so a solar eclipse falls near jd_start + 2d
    // and a lunar eclipse near jd_start + 16.765d.
    let phi_new_offset = -2.0 * SECONDS_PER_DAY * omega_synodic;

    let eval_emb = |et: f64| -> [f64; 3] {
        let theta = initial_earth_lon_rad + omega_earth * (et - et_start);
        ecliptic_to_icrf(AU_KM * libm::cos(theta), AU_KM * libm::sin(theta))
    };
    let eval_moon_rel_earth = |et: f64| -> [f64; 3] {
        let theta_earth = initial_earth_lon_rad + omega_earth * (et - et_start);
        // Sun direction from Earth is theta_earth + PI; Moon aligns with it when synodic phase == 0.
        let phi = theta_earth + PI + phi_new_offset + omega_synodic * (et - et_start);
        ecliptic_to_icrf(
            MOON_EARTH_KM * libm::cos(phi),
            MOON_EARTH_KM * libm::sin(phi),
        )
    };
    let eval_earth_from_emb = |et: f64| -> [f64; 3] {
        let m = eval_moon_rel_earth(et);
        [
            -MOON_MASS_FRACTION * m[0],
            -MOON_MASS_FRACTION * m[1],
            -MOON_MASS_FRACTION * m[2],
        ]
    };
    let eval_moon_from_emb = |et: f64| -> [f64; 3] {
        let m = eval_moon_rel_earth(et);
        let f = 1.0 - MOON_MASS_FRACTION;
        [f * m[0], f * m[1], f * m[2]]
    };
    let eval_sun = |_et: f64| -> [f64; 3] { [0.0, 0.0, 0.0] };

    type SegmentSpec<'a> = (i32, i32, &'a str, &'a dyn Fn(f64) -> [f64; 3]);
    let segments: &[SegmentSpec<'_>] = &[
        (3, 0, "EARTH-MOON BARYCENTER", &eval_emb),
        (399, 3, "EARTH", &eval_earth_from_emb),
        (301, 3, "MOON", &eval_moon_from_emb),
        (10, 0, "SUN", &eval_sun),
    ];

    // Record 1: file record; Record 2: comment (empty); Record 3: summary; Record 4: names;
    // Data starts at DAF double address 513 (record 5, byte offset 4096).
    let first_data_addr = 513usize;
    let total_doubles = first_data_addr - 1 + segments.len() * seg_doubles;
    let mut bytes = vec![0u8; total_doubles * 8];

    let write_i32 = |buf: &mut [u8], offset: usize, value: i32| {
        buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    };
    let write_f64 = |buf: &mut [u8], offset: usize, value: f64| {
        buf[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    };
    let write_addr = |buf: &mut [u8], addr_1based: usize, value: f64| {
        write_f64(buf, (addr_1based - 1) * 8, value);
    };
    let write_ascii = |buf: &mut [u8], offset: usize, len: usize, text: &str| {
        buf[offset..offset + len].fill(b' ');
        let raw = text.as_bytes();
        let n = raw.len().min(len);
        buf[offset..offset + n].copy_from_slice(&raw[..n]);
    };

    bytes[0..8].copy_from_slice(b"DAF/SPK ");
    write_i32(&mut bytes, 8, 2); // ND = 2
    write_i32(&mut bytes, 12, 6); // NI = 6
    write_ascii(&mut bytes, 16, 60, "SYNTHETIC BCE SPK");
    write_i32(&mut bytes, 76, 3); // FWARD
    write_i32(&mut bytes, 80, 3); // BWARD
    write_i32(&mut bytes, 84, (total_doubles + 1) as i32); // FREE
    bytes[BINARY_FORMAT_OFFSET..BINARY_FORMAT_OFFSET + 8].copy_from_slice(b"LTL-IEEE");

    let summary_offset = DAF_RECORD_BYTES * 2;
    let name_offset = DAF_RECORD_BYTES * 3;
    write_f64(&mut bytes, summary_offset, 0.0);
    write_f64(&mut bytes, summary_offset + 8, 0.0);
    write_f64(&mut bytes, summary_offset + 16, segments.len() as f64);

    // Precompute Chebyshev nodes and cosine matrix for degree CHEB_TERMS - 1.
    let nodes: [f64; CHEB_TERMS] =
        core::array::from_fn(|k| libm::cos((2 * k + 1) as f64 * PI / (2 * CHEB_TERMS) as f64));

    for (idx, &(target, center, name, eval)) in segments.iter().enumerate() {
        let start_addr = first_data_addr + idx * seg_doubles;
        let end_addr = start_addr + seg_doubles - 1;

        let s_off = summary_offset + 24 + idx * 40;
        write_f64(&mut bytes, s_off, et_start);
        write_f64(&mut bytes, s_off + 8, et_end);
        let ints = [target, center, 1, 2, start_addr as i32, end_addr as i32];
        for (j, val) in ints.into_iter().enumerate() {
            write_i32(&mut bytes, s_off + 16 + j * 4, val);
        }
        write_ascii(&mut bytes, name_offset + idx * 40, 40, name);

        for rec in 0..n_records {
            let t0 = et_start + rec as f64 * intlen;
            let radius = 0.5 * intlen;
            let mid = t0 + radius;
            let samples: [[f64; 3]; CHEB_TERMS] =
                core::array::from_fn(|k| eval(mid + radius * nodes[k]));

            let rec_addr = start_addr + rec * RSIZE;
            write_addr(&mut bytes, rec_addr, mid);
            write_addr(&mut bytes, rec_addr + 1, radius);
            for axis in 0..3 {
                for j in 0..CHEB_TERMS {
                    let mut sum = 0.0;
                    for (k, sample) in samples.iter().enumerate() {
                        let angle = j as f64 * (2 * k + 1) as f64 * PI / (2 * CHEB_TERMS) as f64;
                        sum += sample[axis] * libm::cos(angle);
                    }
                    let coeff = if j == 0 {
                        sum / CHEB_TERMS as f64
                    } else {
                        2.0 * sum / CHEB_TERMS as f64
                    };
                    write_addr(&mut bytes, rec_addr + 2 + axis * CHEB_TERMS + j, coeff);
                }
            }
        }

        let footer_addr = start_addr + n_records * RSIZE;
        write_addr(&mut bytes, footer_addr, et_start);
        write_addr(&mut bytes, footer_addr + 1, intlen);
        write_addr(&mut bytes, footer_addr + 2, RSIZE as f64);
        write_addr(&mut bytes, footer_addr + 3, n_records as f64);
    }

    Spk::from_bytes(&bytes).expect("valid synthetic SPK Type 2 kernel")
}

#[test]
fn bce_2477_synthetic_spk_eclipses_phases_and_seasons_work_in_tt_and_tdb() {
    // 2477 BCE (astronomical year -2476): JDN 816_719 corresponds to -2476-01-01.
    // Build a synthetic SPK covering 400 days so we can test eclipses, moon
    // phases, and all four seasons over a BCE year.
    let jd_kernel_start = 816_710.0;
    let jd_kernel_end = 817_110.0;
    let spk = build_synthetic_de_spk(jd_kernel_start, jd_kernel_end, 0.0);

    // Existing UTC entry point must remain unchanged and still reject BCE instants.
    assert!(UtcInstant::from_utc(-2476, 1, 1, 0, 0, 0, 0).is_none());
    let utc_start = UtcInstant::from_unix_microseconds(-140_302_281_600_000_000);
    let utc_end = UtcInstant::from_unix_microseconds(-140_270_745_600_000_000);
    assert!(matches!(
        lunar_solar_eclipses(EphemerisSource::Spk(&spk), utc_start, utc_end, 3600.0, 1.0),
        Err(AlmanacError::InvalidInput {
            field: "datetime",
            ..
        })
    ));

    // Eclipse and moon-phase window (35 days in 2477 BCE) in both TT and TDB.
    let start_win = JulianDateSplit::new(816_718.0, 0.5).unwrap();
    let end_win = JulianDateSplit::new(816_753.0, 0.5).unwrap();

    for scale in [AlmanacTimeScale::Tt, AlmanacTimeScale::Tdb] {
        let eclipses = lunar_solar_eclipses_jd(
            EphemerisSource::Spk(&spk),
            scale,
            start_win,
            end_win,
            3600.0,
            1.0,
        )
        .expect("BCE SPK eclipses should succeed");

        assert!(
            eclipses.iter().any(|e| e.kind == EclipseKind::SolarTotal),
            "expected a synthetic SolarTotal eclipse in 2477 BCE ({scale:?}), got {eclipses:?}"
        );
        assert!(
            eclipses.iter().any(|e| e.kind == EclipseKind::LunarTotal),
            "expected a synthetic LunarTotal eclipse in 2477 BCE ({scale:?}), got {eclipses:?}"
        );
        for event in &eclipses {
            assert_eq!(event.scale, scale);
            let jd = event.time_maximum.to_jd();
            assert!(
                jd >= start_win.to_jd() && jd <= end_win.to_jd(),
                "eclipse maximum {jd} outside window"
            );
            assert!(event.magnitude > 1.0);
        }

        let phases = moon_phases_jd(
            EphemerisSource::Spk(&spk),
            scale,
            start_win,
            end_win,
            21_600.0,
            1.0,
        )
        .expect("BCE SPK moon phases should succeed");
        assert!(
            phases.len() >= 4,
            "expected at least 4 phases, got {phases:?}"
        );
        for expected_kind in [
            MoonPhaseKind::New,
            MoonPhaseKind::FirstQuarter,
            MoonPhaseKind::Full,
            MoonPhaseKind::LastQuarter,
        ] {
            assert!(phases.iter().any(|p| p.kind == expected_kind));
        }
        for phase in &phases {
            assert_eq!(phase.scale, scale);
        }

        let deg = moon_phase_deg_jd(EphemerisSource::Spk(&spk), scale, start_win)
            .expect("BCE SPK moon_phase_deg_jd");
        assert!((0.0..360.0).contains(&deg));
    }

    // Full BCE year window for all four seasons in TT and TDB.
    let year_start = JulianDateSplit::new(816_719.0, 0.5).unwrap();
    let year_end = JulianDateSplit::new(817_090.0, 0.5).unwrap();
    let seasons_tt = seasons_jd(
        EphemerisSource::Spk(&spk),
        AlmanacTimeScale::Tt,
        year_start,
        year_end,
        21_600.0,
        1.0,
    )
    .expect("BCE SPK seasons TT");
    let seasons_tdb = seasons_jd(
        EphemerisSource::Spk(&spk),
        AlmanacTimeScale::Tdb,
        year_start,
        year_end,
        21_600.0,
        1.0,
    )
    .expect("BCE SPK seasons TDB");
    assert_eq!(seasons_tt.len(), 4);
    assert_eq!(seasons_tdb.len(), 4);
    for expected_kind in [
        SeasonKind::MarchEquinox,
        SeasonKind::JuneSolstice,
        SeasonKind::SeptemberEquinox,
        SeasonKind::DecemberSolstice,
    ] {
        assert!(seasons_tt.iter().any(|s| s.kind == expected_kind));
        assert!(seasons_tdb.iter().any(|s| s.kind == expected_kind));
    }
    // TT and TDB instants for the same equinox must agree within a few milliseconds
    // (|TDB - TT| < 4 ms over multi-millennium spans).
    for (a, b) in seasons_tt.iter().zip(seasons_tdb.iter()) {
        assert_eq!(a.kind, b.kind);
        let diff_s = ((a.time.jd_whole - b.time.jd_whole) + (a.time.fraction - b.time.fraction))
            .abs()
            * SECONDS_PER_DAY;
        assert!(diff_s < 0.05, "TT vs TDB season diff {diff_s} s");
    }
}

#[test]
fn negative_julian_date_5000_bce_synthetic_spk_works() {
    // 5000 BCE (astronomical year -4999) lies before JD 0 (4713 BCE Jan 1 noon),
    // exercising negative Julian dates end-to-end.
    let jd_kernel_start = -105_000.0;
    let jd_kernel_end = -104_940.0;
    let spk = build_synthetic_de_spk(jd_kernel_start, jd_kernel_end, 0.5);

    let start = JulianDateSplit::new(-104_992.0, 0.0).unwrap();
    let end = JulianDateSplit::new(-104_952.0, 0.0).unwrap();
    let eclipses = lunar_solar_eclipses_jd(
        EphemerisSource::Spk(&spk),
        AlmanacTimeScale::Tdb,
        start,
        end,
        3600.0,
        1.0,
    )
    .expect("negative-JD SPK eclipses should succeed");

    assert!(eclipses.iter().any(|e| e.kind == EclipseKind::SolarTotal));
    assert!(eclipses.iter().any(|e| e.kind == EclipseKind::LunarTotal));
    for event in &eclipses {
        assert_eq!(event.scale, AlmanacTimeScale::Tdb);
        assert!(event.time_maximum.jd_whole < 0.0);
        assert!((0.0..1.0).contains(&event.time_maximum.fraction));
        assert!(event.time_maximum.to_jd() >= start.to_jd());
        assert!(event.time_maximum.to_jd() <= end.to_jd());
    }

    let phases = moon_phases_jd(
        EphemerisSource::Spk(&spk),
        AlmanacTimeScale::Tt,
        start,
        end,
        21_600.0,
        1.0,
    )
    .expect("negative-JD SPK moon phases should succeed");
    assert!(phases.len() >= 4);
}

/// The first and the last TT Julian date the analytic series is taken at.
const ANALYTIC_SPAN: [f64; 2] = [2_378_495.0, 2_524_595.0];

#[test]
fn analytic_events_hold_to_the_ends_of_the_published_span() {
    let window = |first: f64, last: f64| {
        [first, last].map(|jd| JulianDateSplit::new(jd.floor(), jd.fract()).unwrap())
    };
    // The March equinox of 1800 in Meeus, "Astronomical Algorithms", chapter 27:
    // JDE 2378575.337 before periodic terms below 0.02 d.
    let [start, end] = window(ANALYTIC_SPAN[0], ANALYTIC_SPAN[0] + 366.0);
    let seasons_1800 = seasons_jd(
        EphemerisSource::Analytic,
        AlmanacTimeScale::Tt,
        start,
        end,
        21_600.0,
        1.0,
    )
    .unwrap();
    assert_eq!(seasons_1800.len(), 4);
    assert_eq!(seasons_1800[0].kind, SeasonKind::MarchEquinox);
    let error = seasons_1800[0].time.to_jd() - 2_378_575.337;
    assert!(error.abs() < 0.04, "equinox of 1800 off by {error} d");

    // Total solar eclipses of 1806 June 16 and 2186 July 16, greatest at about
    // 16.4 h and 15.25 h TT.
    for greatest in [2_380_854.183, 2_519_677.135] {
        let [start, end] = window(greatest - 5.0, greatest + 5.0);
        let eclipses = lunar_solar_eclipses_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tdb,
            start,
            end,
            21_600.0,
            10.0,
        )
        .unwrap();
        assert_eq!(eclipses.len(), 1, "{eclipses:?}");
        assert_eq!(eclipses[0].kind, EclipseKind::SolarTotal);
        let error = eclipses[0].time_maximum.to_jd() - greatest;
        assert!(error.abs() < 0.04, "eclipse off by {error} d");
    }

    let [start, end] = window(ANALYTIC_SPAN[1] - 60.0, ANALYTIC_SPAN[1]);
    let phases = moon_phases_jd(
        EphemerisSource::Analytic,
        AlmanacTimeScale::Tt,
        start,
        end,
        21_600.0,
        10.0,
    )
    .unwrap();
    assert_eq!(phases.len(), 8);
}

#[test]
fn analytic_dates_outside_the_published_span_are_refused() {
    let split = |jd: f64, fraction: f64| JulianDateSplit::new(jd, fraction).unwrap();
    let refused = |field: &'static str| AlmanacError::InvalidInput {
        field,
        reason: "outside the span of the analytic series",
    };
    let analytic = EphemerisSource::Analytic;
    let tt = AlmanacTimeScale::Tt;
    let [first, last] = ANALYTIC_SPAN;
    let errors = |start, end| {
        [
            seasons_jd(analytic, tt, start, end, 21_600.0, 10.0).err(),
            moon_phases_jd(analytic, tt, start, end, 21_600.0, 10.0).err(),
            lunar_solar_eclipses_jd(analytic, tt, start, end, 21_600.0, 10.0).err(),
        ]
    };
    for jd in [
        -1.0e9,
        -1.0e6,
        0.0,
        816_719.0,
        2_378_494.0,
        2_524_596.0,
        1.0e7,
        1.0e8,
        9.9e8,
    ] {
        assert_eq!(
            errors(split(jd, 0.0), split(jd + 60.0, 0.0)),
            [0; 3].map(|_| Some(refused("start"))),
            "{jd}"
        );
        assert_eq!(
            moon_phase_deg_jd(analytic, tt, split(jd, 0.0)),
            Err(refused("at"))
        );
    }
    assert_eq!(
        errors(split(last, -0.5), split(last, 1.0e-9)),
        [0; 3].map(|_| Some(refused("end")))
    );
    assert_eq!(
        errors(split(first, -1.0e-9), split(first, 0.5)),
        [0; 3].map(|_| Some(refused("start")))
    );
    for jd in ANALYTIC_SPAN {
        assert!(moon_phase_deg_jd(analytic, tt, split(jd, 0.0)).is_ok());
    }
}

#[test]
fn utc_functions_keep_the_analytic_source_at_every_date() {
    let start = UtcInstant::from_utc(1066, 1, 1, 0, 0, 0, 0).unwrap();
    let end = UtcInstant::from_utc(1067, 1, 1, 0, 0, 0, 0).unwrap();
    let analytic = EphemerisSource::Analytic;
    assert_eq!(
        seasons(analytic, start, end, 21_600.0, 10.0).unwrap().len(),
        4
    );
    assert!(
        moon_phases(analytic, start, end, 21_600.0, 10.0)
            .unwrap()
            .len()
            >= 48
    );
    assert!(lunar_solar_eclipses(analytic, start, end, 21_600.0, 10.0).is_ok());
    assert!(moon_phase_deg(analytic, start).is_ok());
}

#[test]
fn jd_entry_points_reject_invalid_split_inputs_and_empty_windows() {
    let valid = JulianDateSplit::new(2_416_719.0, 0.5).unwrap();
    let earlier = JulianDateSplit::new(2_416_718.0, 0.5).unwrap();
    let nan_whole = JulianDateSplit {
        jd_whole: f64::NAN,
        fraction: 0.0,
    };
    let bad_frac = JulianDateSplit {
        jd_whole: 2_416_719.0,
        fraction: 2.5,
    };

    assert!(matches!(
        lunar_solar_eclipses_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tt,
            nan_whole,
            valid,
            3600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        moon_phases_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tdb,
            valid,
            bad_frac,
            3600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "end", .. })
    ));
    assert!(matches!(
        seasons_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tt,
            valid,
            earlier,
            3600.0,
            1.0
        ),
        Err(AlmanacError::Finder(_))
    ));
    assert!(matches!(
        moon_phase_deg_jd(EphemerisSource::Analytic, AlmanacTimeScale::Tt, bad_frac),
        Err(AlmanacError::InvalidInput { field: "at", .. })
    ));

    // Zero-length window returns empty Ok.
    assert!(lunar_solar_eclipses_jd(
        EphemerisSource::Analytic,
        AlmanacTimeScale::Tt,
        valid,
        valid,
        3600.0,
        1.0
    )
    .unwrap()
    .is_empty());
    assert!(moon_phases_jd(
        EphemerisSource::Analytic,
        AlmanacTimeScale::Tdb,
        valid,
        valid,
        3600.0,
        1.0
    )
    .unwrap()
    .is_empty());
    assert!(seasons_jd(
        EphemerisSource::Analytic,
        AlmanacTimeScale::Tt,
        valid,
        valid,
        3600.0,
        1.0
    )
    .unwrap()
    .is_empty());
}

#[cfg(sidereon_repo_tests)]
#[test]
fn modern_2025_jd_entry_points_agree_with_utc_entry_points_on_de421() {
    let spk = Spk::from_bytes(include_bytes!("fixtures/almanac/almanac_de421.spk"))
        .expect("almanac DE421 SPK");

    let start_utc = UtcInstant::from_utc(2025, 1, 1, 0, 0, 0, 0).unwrap();
    let end_utc = UtcInstant::from_utc(2026, 1, 1, 0, 0, 0, 0).unwrap();
    let ts_start = start_utc.try_time_scales().unwrap();
    let ts_end = end_utc.try_time_scales().unwrap();
    let start_tt = JulianDateSplit::new(ts_start.jd_whole, ts_start.tt_fraction).unwrap();
    let end_tt = JulianDateSplit::new(ts_end.jd_whole, ts_end.tt_fraction).unwrap();

    // Eclipses: 2025 lunar + solar eclipses match in kind, count, and time within 1 s.
    let ecl_utc = lunar_solar_eclipses(
        EphemerisSource::Spk(&spk),
        start_utc,
        end_utc,
        21_600.0,
        1.0,
    )
    .unwrap();
    let ecl_jd = lunar_solar_eclipses_jd(
        EphemerisSource::Spk(&spk),
        AlmanacTimeScale::Tt,
        start_tt,
        end_tt,
        21_600.0,
        1.0,
    )
    .unwrap();
    assert_eq!(ecl_utc.len(), ecl_jd.len());
    for (u, j) in ecl_utc.iter().zip(ecl_jd.iter()) {
        assert_eq!(u.kind, j.kind);
        let u_ts = u.time_maximum.try_time_scales().unwrap();
        let dt_s = ((u_ts.jd_whole - j.time_maximum.jd_whole)
            + (u_ts.tt_fraction - j.time_maximum.fraction))
            .abs()
            * SECONDS_PER_DAY;
        assert!(dt_s < 1.0, "eclipse {:?} UTC vs JD diff {dt_s} s", u.kind);
    }

    // Seasons: 2025 equinoxes and solstices match in kind and within 0.01 s.
    let sea_utc = seasons(
        EphemerisSource::Spk(&spk),
        start_utc,
        end_utc,
        21_600.0,
        0.001,
    )
    .unwrap();
    let sea_jd = seasons_jd(
        EphemerisSource::Spk(&spk),
        AlmanacTimeScale::Tt,
        start_tt,
        end_tt,
        21_600.0,
        0.001,
    )
    .unwrap();
    assert_eq!(sea_utc.len(), sea_jd.len());
    for (u, j) in sea_utc.iter().zip(sea_jd.iter()) {
        assert_eq!(u.kind, j.kind);
        let u_ts = u.time.try_time_scales().unwrap();
        let dt_s = ((u_ts.jd_whole - j.time.jd_whole) + (u_ts.tt_fraction - j.time.fraction)).abs()
            * SECONDS_PER_DAY;
        assert!(dt_s < 0.01, "season {:?} UTC vs JD diff {dt_s} s", u.kind);
    }

    // Moon phases over January 2025 match in kind and within 0.01 s.
    let end_jan_utc = UtcInstant::from_utc(2025, 2, 1, 0, 0, 0, 0).unwrap();
    let ts_end_jan = end_jan_utc.try_time_scales().unwrap();
    let end_jan_tt = JulianDateSplit::new(ts_end_jan.jd_whole, ts_end_jan.tt_fraction).unwrap();
    let ph_utc = moon_phases(
        EphemerisSource::Spk(&spk),
        start_utc,
        end_jan_utc,
        21_600.0,
        0.001,
    )
    .unwrap();
    let ph_jd = moon_phases_jd(
        EphemerisSource::Spk(&spk),
        AlmanacTimeScale::Tt,
        start_tt,
        end_jan_tt,
        21_600.0,
        0.001,
    )
    .unwrap();
    assert_eq!(ph_utc.len(), ph_jd.len());
    for (u, j) in ph_utc.iter().zip(ph_jd.iter()) {
        assert_eq!(u.kind, j.kind);
        let u_ts = u.time.try_time_scales().unwrap();
        let dt_s = ((u_ts.jd_whole - j.time.jd_whole) + (u_ts.tt_fraction - j.time.fraction)).abs()
            * SECONDS_PER_DAY;
        assert!(dt_s < 0.01, "phase {:?} UTC vs JD diff {dt_s} s", u.kind);
    }

    // Continuous phase angle agrees bit-for-bit at the exact same TT instant.
    let deg_utc = moon_phase_deg(EphemerisSource::Spk(&spk), start_utc).unwrap();
    let deg_jd =
        moon_phase_deg_jd(EphemerisSource::Spk(&spk), AlmanacTimeScale::Tt, start_tt).unwrap();
    assert!((deg_utc - deg_jd).abs() < 1.0e-12);
}

#[test]
fn out_of_domain_jd_splits_are_rejected_without_carry_corruption() {
    // At |jd_whole| >= 2^53 (for example 1.0e16, ULP = 2.0), integer carry
    // arithmetic in split normalization loses +-1 day. Both ordered and
    // reversed windows and single-instant queries must be rejected as invalid
    // input rather than silently shifting by 1 day or flipping order.
    let a = JulianDateSplit::new(1.0e16, -0.5).unwrap();
    let b = JulianDateSplit::new(1.0e16, 0.0).unwrap();

    // Ordered window (a < b by 12 hours): must fail with InvalidInput on start,
    // NOT a spurious Finder "end must be >= start" error.
    assert!(matches!(
        lunar_solar_eclipses_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tt,
            a,
            b,
            3600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        moon_phases_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tt,
            a,
            b,
            3600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        seasons_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tt,
            a,
            b,
            3600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));

    // Reversed window (b > a by 12 hours): must be rejected, NEVER accepted as
    // a forward window.
    assert!(matches!(
        lunar_solar_eclipses_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tt,
            b,
            a,
            3600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        moon_phases_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tt,
            b,
            a,
            3600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        seasons_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tt,
            b,
            a,
            3600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));

    // Single-instant phase evaluation must reject out-of-domain splits rather
    // than returning a 1-day-shifted finite angle inside Ok.
    assert!(matches!(
        moon_phase_deg_jd(EphemerisSource::Analytic, AlmanacTimeScale::Tt, a),
        Err(AlmanacError::InvalidInput { field: "at", .. })
    ));
    assert!(matches!(
        moon_phase_deg_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tdb,
            JulianDateSplit::new(-1.0e16, 0.5).unwrap(),
        ),
        Err(AlmanacError::InvalidInput { field: "at", .. })
    ));
    assert!(matches!(
        moon_phase_deg_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tdb,
            JulianDateSplit::new(f64::MAX, 0.0).unwrap(),
        ),
        Err(AlmanacError::InvalidInput { field: "at", .. })
    ));

    // The sign of the fraction does not change the instant.
    let before = JulianDateSplit::new(2_460_000.0, -0.5).unwrap();
    let after = JulianDateSplit::new(2_459_999.0, 0.5).unwrap();
    let [before, after] = [before, after]
        .map(|at| moon_phase_deg_jd(EphemerisSource::Analytic, AlmanacTimeScale::Tt, at).unwrap());
    assert_eq!(before.to_bits(), after.to_bits());

    // Beyond +-1.0e9 days every source is refused.
    for outside in [
        JulianDateSplit::new(1.0e9, 1.0e-12).unwrap(),
        JulianDateSplit::new(1.0e9, 0.5).unwrap(),
        JulianDateSplit::new(1.0e9 + 1.0, 0.0).unwrap(),
        JulianDateSplit::new(-1.0e9, -1.0e-12).unwrap(),
        JulianDateSplit::new(-1.0e9 - 1.0, 0.0).unwrap(),
    ] {
        assert!(matches!(
            moon_phase_deg_jd(EphemerisSource::Analytic, AlmanacTimeScale::Tt, outside),
            Err(AlmanacError::InvalidInput {
                field: "at",
                reason: "out of range"
            })
        ));
    }
}

#[test]
fn out_of_domain_tdb_window_does_not_invert_or_return_empty_on_spk() {
    // At jd ~ 1.0e17, the secular term in tdb_minus_tt_series has
    // |d(delta_days)/d(jd)| > 1, so tdb_split_to_tt_split becomes non-monotonic.
    // Pick a 16-day ordered TDB window at 1.0e17 where cos(628.3076 * t + 4.2490) > 0.5
    // so the unbounded series would invert start_tt > end_tt by tens of days.
    let base_jd = (0..1000)
        .map(|k| 1.0e17 + k as f64 * 16.0)
        .find(|&jd| {
            let t = (jd - J2000_JD) / 36_525.0;
            libm::cos(628.3076 * t + 4.2490) > 0.5
        })
        .expect("phase with positive cosine near 1e17");
    let start = JulianDateSplit::new(base_jd, 0.0).unwrap();
    let end = JulianDateSplit::new(base_jd + 16.0, 0.0).unwrap();

    // Small synthetic SPK covering only 60 days from J2000.
    let spk = build_synthetic_de_spk(J2000_JD, J2000_JD + 60.0, 0.0);

    // Must return a typed InvalidInput error, NEVER Ok(vec![]) for an
    // out-of-coverage SPK and NEVER a spurious "end must be >= start" error.
    assert!(matches!(
        seasons_jd(
            EphemerisSource::Spk(&spk),
            AlmanacTimeScale::Tdb,
            start,
            end,
            21_600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        moon_phases_jd(
            EphemerisSource::Spk(&spk),
            AlmanacTimeScale::Tdb,
            start,
            end,
            21_600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        lunar_solar_eclipses_jd(
            EphemerisSource::Spk(&spk),
            AlmanacTimeScale::Tdb,
            start,
            end,
            21_600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        lunar_solar_eclipses_jd(
            EphemerisSource::Analytic,
            AlmanacTimeScale::Tdb,
            start,
            end,
            21_600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));

    // Also verify a positive sub-ULP window inside the validated domain against
    // an out-of-coverage SPK reports SPK coverage failure instead of Ok(vec![]).
    let sub_ulp_start = JulianDateSplit::new(9.99e8, 0.0).unwrap();
    let sub_ulp_end = JulianDateSplit::new(9.99e8, 1.0e-10).unwrap();
    assert_eq!(sub_ulp_start.to_jd(), sub_ulp_end.to_jd());
    assert!(matches!(
        seasons_jd(
            EphemerisSource::Spk(&spk),
            AlmanacTimeScale::Tt,
            sub_ulp_start,
            sub_ulp_end,
            21_600.0,
            1.0
        ),
        Err(AlmanacError::Spk(_))
    ));
    assert!(matches!(
        moon_phases_jd(
            EphemerisSource::Spk(&spk),
            AlmanacTimeScale::Tt,
            sub_ulp_start,
            sub_ulp_end,
            21_600.0,
            1.0
        ),
        Err(AlmanacError::Spk(_))
    ));
}

#[cfg(sidereon_repo_tests)]
#[test]
fn out_of_domain_tdb_window_at_1e17_rejected_on_de421() {
    let spk = Spk::from_bytes(include_bytes!("fixtures/almanac/almanac_de421.spk"))
        .expect("almanac DE421 SPK");
    let base_jd = (0..1000)
        .map(|k| 1.0e17 + k as f64 * 16.0)
        .find(|&jd| {
            let t = (jd - J2000_JD) / 36_525.0;
            libm::cos(628.3076 * t + 4.2490) > 0.5
        })
        .expect("phase with positive cosine near 1e17");
    let start = JulianDateSplit::new(base_jd, 0.0).unwrap();
    let end = JulianDateSplit::new(base_jd + 16.0, 0.0).unwrap();

    assert!(matches!(
        seasons_jd(
            EphemerisSource::Spk(&spk),
            AlmanacTimeScale::Tdb,
            start,
            end,
            21_600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
    assert!(matches!(
        moon_phases_jd(
            EphemerisSource::Spk(&spk),
            AlmanacTimeScale::Tdb,
            start,
            end,
            21_600.0,
            1.0
        ),
        Err(AlmanacError::InvalidInput { field: "start", .. })
    ));
}
