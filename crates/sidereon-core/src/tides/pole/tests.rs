//! IERS 2018 mean pole and geocentric station displacement.

use super::solid_earth_pole_tide;
use crate::astro::math::vec3::norm3_ref as norm;
use crate::tides::{TideError, TideInputErrorKind};

/// ZIM2 (Zimmerwald) ITRF2020 ECEF position from `tests/ppp_decimeter_arc.rs`.
const ZIM2_ECEF_M: [f64; 3] = [
    4_331_299.584_071_246,
    567_537.707_032_023_1,
    4_633_133.964_520_6,
];

#[cfg(sidereon_repo_tests)]
#[test]
fn pole_tide_matches_rtklib_with_supplied_mean_pole() {
    #[derive(serde::Deserialize)]
    struct Station {
        ecef_m: [f64; 3],
        displacement_bits: [String; 3],
    }
    #[derive(serde::Deserialize)]
    struct Epoch {
        date: [i32; 3],
        hour: f64,
        polar_arcsec: [f64; 2],
        mean_mas: [f64; 2],
        stations: Vec<Station>,
    }
    #[derive(serde::Deserialize)]
    struct Fixture {
        epochs: Vec<Epoch>,
    }

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tides/rtklib_pole_tide.json");
    let fixture: Fixture = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(fixture.epochs.len(), 4);
    for epoch in fixture.epochs {
        let [year, month, day] = epoch.date;
        let [xp, yp] = epoch.polar_arcsec;
        // RTKLIB iers_secular_pole at the same elapsed UTC day count.
        assert_eq!(
            super::mean_pole_mas(year, month, day, epoch.hour).map(f64::to_bits),
            epoch.mean_mas.map(f64::to_bits),
            "mean pole at {:?}",
            epoch.date
        );
        assert_eq!(epoch.stations.len(), 9);
        for station in epoch.stations {
            let r = station.ecef_m;
            let got = solid_earth_pole_tide(&r, year, month, day, epoch.hour, xp, yp).unwrap();
            let expected = station
                .displacement_bits
                .map(|s| u64::from_str_radix(&s, 16).unwrap());
            assert_eq!(got.map(f64::to_bits), expected, "{:?} at {r:?}", epoch.date);
        }
    }
}

#[test]
fn pole_tide_preserves_direction_at_extreme_station_scales() {
    // rtklib_pole_tide.json, [1, 0, 1] at noon on 2000-01-01. Only the
    // direction enters tide_pole, so each station has the same displacement.
    let expected = [
        0xbf5c_ac68_0f32_3a96,
        0xbf6d_388a_a0b5_4841,
        0xbf5c_ac68_0f32_3a94,
    ];
    for x in [1e-200, f64::from_bits(1), 1e-161, 1e200, f64::MAX] {
        let d = solid_earth_pole_tide(&[x, 0.0, x], 2000, 1, 1, 12.0, 0.13, -0.24).unwrap();
        assert_eq!(d.map(f64::to_bits), expected, "x = z = {x:e}");
    }
}

#[test]
fn pole_tide_zim2_real_eop_has_few_mm_magnitude() {
    // Polar motion from IERS Bulletin A for MJD 61173.
    let d = solid_earth_pole_tide(&ZIM2_ECEF_M, 2026, 5, 13, 12.5, 0.169_051, 0.411_760)
        .expect("valid ZIM2 pole tide input");
    let mag = norm(&d);
    let radial = crate::astro::math::vec3::dot3_ref(&ZIM2_ECEF_M, &d) / norm(&ZIM2_ECEF_M);
    assert!((0.5e-3..5.0e-3).contains(&mag), "ZIM2 magnitude {mag} m");
    assert!(radial < 0.0 && radial > -3.0e-3, "radial {radial}");
}

#[test]
fn pole_tide_wobble_overflow_regression_lock() {
    // RTKLIB overflows the radial projection for negative yp and the east
    // projection for positive yp. Both displacements fit in metres.
    let displacement = |yp| {
        solid_earth_pole_tide(&ZIM2_ECEF_M, 2000, 1, 1, 12.0, f64::MAX, yp)
            .unwrap()
            .map(f64::to_bits)
    };
    assert_eq!(
        displacement(-f64::MAX),
        [
            0xff99_6b6e_c4a4_0fd8,
            0xff82_50b8_1e76_dcb4,
            0xff9b_1bbc_1b0e_3cc1,
        ]
    );
    assert_eq!(
        displacement(f64::MAX),
        [
            0xff95_1562_706f_1d35,
            0x7f73_493e_ec19_eed5,
            0xff94_d3c6_fa01_06af,
        ]
    );
}

#[test]
fn pole_tide_rejects_degenerate_geometry() {
    assert_invalid(
        solid_earth_pole_tide(&[0.0, 0.0, 0.0], 2026, 5, 13, 12.0, 0.1, 0.4),
        "station radius",
        TideInputErrorKind::NotPositive,
    );
    assert_invalid(
        solid_earth_pole_tide(&[0.0, 0.0, 6_378_136.6], 2026, 5, 13, 12.0, 0.1, 0.4),
        "station horizontal radius",
        TideInputErrorKind::NotPositive,
    );
}

#[test]
fn pole_tide_rejects_invalid_date_hour_and_nonfinite_pole() {
    assert_invalid(
        solid_earth_pole_tide(&ZIM2_ECEF_M, 2026, 13, 13, 12.0, 0.1, 0.4),
        "civil datetime",
        TideInputErrorKind::InvalidCivilDate,
    );
    assert_invalid(
        solid_earth_pole_tide(&ZIM2_ECEF_M, 2026, 5, 13, 24.0, 0.1, 0.4),
        "fractional hour",
        TideInputErrorKind::OutOfRange,
    );
    assert_invalid(
        solid_earth_pole_tide(&ZIM2_ECEF_M, 2026, 5, 13, 12.0, f64::NAN, 0.4),
        "polar motion xp",
        TideInputErrorKind::NonFinite,
    );
    assert_invalid(
        solid_earth_pole_tide(&ZIM2_ECEF_M, 2026, 5, 13, 12.0, 0.1, f64::INFINITY),
        "polar motion yp",
        TideInputErrorKind::NonFinite,
    );
}

fn assert_invalid(got: Result<[f64; 3], TideError>, field: &'static str, kind: TideInputErrorKind) {
    assert_eq!(
        got.expect_err("invalid pole tide input must error"),
        TideError::InvalidInput { field, kind }
    );
}
