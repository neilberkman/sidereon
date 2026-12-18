//! Checks of the ocean loading models against the
//! IERS `ARG2` / HARDISP-BLQ convention.
//!
//! These checks cover the astronomical arguments, ECEF displacement and
//! input validation.

use super::{arg2_angles, day_of_year, ocean_tide_loading, OceanLoadingBlq};
use crate::tides::{TideError, TideInputErrorKind};

/// ZIM2 (Zimmerwald) ITRF2020 ECEF position, from `tests/ppp_decimeter_arc.rs`.
const ZIM2_ECEF_M: [f64; 3] = [
    4_331_299.584_071_246,
    567_537.707_032_023_1,
    4_633_133.964_520_6,
];

// ZIM2 ocean-loading BLQ coefficients (ocean tide model GOT4.7, long-period
// tides from FES99), computed by OLFG/OLMPP of H.-G. Scherneck, Onsala Space
// Observatory (holt.oso.chalmers.se ocean tide loading provider), 2020-Jun-25;
// obtained from the published BLQ block for ZIM2 (lon/lat 7.4650 46.8771,
// 956.425 m). BLQ column order M2 S2 N2 K2 K1 O1 P1 Q1 Mf Mm Ssa; row order
// amplitude radial/EW/NS (m) then phase radial/EW/NS (deg). Real provider
// values, not fabricated.
const ZIM2_BLQ: OceanLoadingBlq = OceanLoadingBlq {
    amplitude_m: [
        [
            0.00693, 0.00228, 0.00148, 0.00061, 0.00220, 0.00094, 0.00070, 0.00001, 0.00047,
            0.00025, 0.00019,
        ],
        [
            0.00272, 0.00076, 0.00061, 0.00020, 0.00036, 0.00025, 0.00011, 0.00005, 0.00004,
            0.00001, 0.00002,
        ],
        [
            0.00061, 0.00026, 0.00010, 0.00009, 0.00025, 0.00002, 0.00008, 0.00003, 0.00002,
            0.00000, 0.00001,
        ],
    ],
    phase_deg: [
        [
            -72.3, -44.2, -90.8, -44.1, -62.9, -94.5, -64.3, 171.0, 3.4, 3.6, 1.1,
        ],
        [
            84.3, 115.4, 63.3, 113.7, 98.6, 20.7, 94.2, -44.5, -170.0, -162.7, -177.8,
        ],
        [
            -29.3, 1.7, -44.0, -4.2, 44.2, -39.1, 43.7, 170.1, -93.3, -118.3, -176.4,
        ],
    ],
};

#[test]
fn day_of_year_matches_calendar() {
    assert_eq!(day_of_year(2026, 1, 1), 1);
    assert_eq!(day_of_year(2026, 5, 13), 133); // DOY 133 (the ZIM2 arc day).
    assert_eq!(day_of_year(2026, 12, 31), 365);
    // 2024 is a leap year, so DOY of Mar 1 is 61 (not 60).
    assert_eq!(day_of_year(2024, 3, 1), 61);
    assert_eq!(day_of_year(2024, 12, 31), 366);
}

#[test]
fn arg2_s2_advances_with_solar_time() {
    // S2 has zero ANGFAC, so its argument is purely SPEED_S2 * FDAY and must
    // advance by exactly the solar-semidiurnal rate (30 deg/hr = pi/6 rad/hr).
    let a0 = arg2_angles(2026, 5, 13, 0.0)[1];
    let a6 = arg2_angles(2026, 5, 13, 6.0)[1];
    let advance = (a6 - a0).rem_euclid(2.0 * std::f64::consts::PI);
    // 6 hours of S2 -> pi (180 deg). The residual ~2e-6 rad reflects ARG2's
    // truncated SPEED constant (1.45444e-4 rad/s), not a code error.
    assert!(
        (advance - std::f64::consts::PI).abs() < 1.0e-5,
        "S2 6 h advance {advance} rad"
    );
}

#[test]
fn arg2_angles_are_normalized() {
    let angles = arg2_angles(2026, 5, 13, 12.5);
    for a in angles {
        assert!(
            (0.0..2.0 * std::f64::consts::PI).contains(&a),
            "argument {a} outside [0, 2pi)"
        );
    }
}

#[test]
fn ocean_loading_zim2_real_blq_has_few_mm_magnitude() {
    let d = ocean_tide_loading(&ZIM2_ECEF_M, 2026, 5, 13, 12.5, &ZIM2_BLQ)
        .expect("valid ZIM2 ocean loading input");
    let mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    // ZIM2 is deep inland (Switzerland); the OTL signal is at the few-mm level
    // and never exceeds ~1 cm even at the tidal extreme.
    assert!(
        mag < 1.0e-2,
        "ZIM2 ocean loading magnitude {mag:.4e} m exceeds the expected few-mm band"
    );
    assert!(d.iter().all(|c| c.is_finite()));
}

#[test]
fn ocean_loading_varies_over_the_day() {
    // The displacement is dominated by the semidiurnal M2/S2 band, so it must
    // change materially between epochs hours apart.
    let d0 = ocean_tide_loading(&ZIM2_ECEF_M, 2026, 5, 13, 0.0, &ZIM2_BLQ).expect("valid");
    let d6 = ocean_tide_loading(&ZIM2_ECEF_M, 2026, 5, 13, 6.0, &ZIM2_BLQ).expect("valid");
    #[allow(clippy::disallowed_methods)] // literal exponents
    let delta =
        ((d0[0] - d6[0]).powi(2) + (d0[1] - d6[1]).powi(2) + (d0[2] - d6[2]).powi(2)).sqrt();
    assert!(
        delta > 1.0e-3,
        "6 h displacement change {delta:.4e} m too small"
    );
}

#[test]
fn ocean_loading_rejects_degenerate_geometry() {
    assert_invalid(
        ocean_tide_loading(&[0.0, 0.0, 0.0], 2026, 5, 13, 12.0, &ZIM2_BLQ),
        "station radius",
        TideInputErrorKind::NotPositive,
    );
    for z in [6_356_752.0, -6_356_752.0] {
        for displacement in [
            ocean_tide_loading(&[0.0, 0.0, z], 2026, 5, 13, 12.0, &ZIM2_BLQ),
            super::ocean_tide_loading_arg2(&[0.0, 0.0, z], 2026, 5, 13, 12.0, &ZIM2_BLQ),
        ] {
            assert!(matches!(
                displacement,
                Err(TideError::FrameTransform(
                    crate::astro::frames::transforms::FrameTransformError::InvalidInput {
                        field: "geodetic",
                        reason: "undefined longitude",
                    }
                ))
            ));
        }
    }
}

#[test]
fn ocean_loading_rejects_invalid_date_hour_and_nonfinite_blq() {
    assert_invalid(
        ocean_tide_loading(&ZIM2_ECEF_M, 2026, 13, 13, 12.0, &ZIM2_BLQ),
        "civil datetime",
        TideInputErrorKind::InvalidCivilDate,
    );
    assert_invalid(
        ocean_tide_loading(&ZIM2_ECEF_M, 2026, 5, 13, 24.0, &ZIM2_BLQ),
        "fractional hour",
        TideInputErrorKind::OutOfRange,
    );

    let mut bad_amp = ZIM2_BLQ;
    bad_amp.amplitude_m[0][0] = f64::NAN;
    assert_invalid(
        ocean_tide_loading(&ZIM2_ECEF_M, 2026, 5, 13, 12.0, &bad_amp),
        "ocean loading amplitude",
        TideInputErrorKind::NonFinite,
    );

    let mut bad_phase = ZIM2_BLQ;
    bad_phase.phase_deg[2][5] = f64::INFINITY;
    assert_invalid(
        ocean_tide_loading(&ZIM2_ECEF_M, 2026, 5, 13, 12.0, &bad_phase),
        "ocean loading phase",
        TideInputErrorKind::NonFinite,
    );
}

#[test]
fn ocean_loading_rejects_an_unrepresentable_displacement() {
    // ARG2's S2 argument is zero at 00:00 UTC, so radial and westward S2
    // amplitudes of f64::MAX each sum to f64::MAX. At longitude 45 degrees on
    // the equator the ECEF x component is MAX * (cos 45 + sin 45), which
    // overflows.
    let mut blq = OceanLoadingBlq {
        amplitude_m: [[0.0; 11]; 3],
        phase_deg: [[0.0; 11]; 3],
    };
    blq.amplitude_m[0][1] = f64::MAX;
    blq.amplitude_m[1][1] = f64::MAX;
    let r = 6_378_137.0 * core::f64::consts::FRAC_1_SQRT_2;
    let station = [r, r, 0.0];
    assert_invalid(
        super::ocean_tide_loading_arg2(&station, 2026, 5, 13, 0.0, &blq),
        "ocean loading displacement",
        TideInputErrorKind::NonFinite,
    );
    assert_invalid(
        ocean_tide_loading(&station, 2026, 5, 13, 0.0, &blq),
        "displacement",
        TideInputErrorKind::NonFinite,
    );
}

#[test]
fn arg2_accepts_a_station_whose_squared_radius_overflows() {
    let evaluate = |x| {
        super::ocean_tide_loading_arg2(&[x, 0.0, 0.0], 2024, 6, 15, 12.5, &ZIM2_BLQ)
            .unwrap()
            .map(f64::to_bits)
    };
    assert_eq!(evaluate(1.4e154), evaluate(6_378_137.0));
}

#[test]
fn hardisp_accepts_a_station_whose_squared_radius_overflows() {
    let zero = OceanLoadingBlq {
        amplitude_m: [[0.0; 11]; 3],
        phase_deg: [[0.0; 11]; 3],
    };
    let station = [0.0, 1e155, 0.0];
    assert_eq!(
        ocean_tide_loading(&station, 2024, 6, 15, 12.5, &zero)
            .unwrap()
            .map(f64::to_bits),
        [0; 3]
    );
    assert_eq!(
        crate::tides::ocean_tide_loading_rtklib(&station, 2024, 6, 15, 12.5, &zero)
            .unwrap()
            .map(f64::to_bits),
        [0; 3]
    );
}

#[test]
fn hardisp_keeps_west_aligned_near_the_axis() {
    let mut blq = OceanLoadingBlq {
        amplitude_m: [[0.0; 11]; 3],
        phase_deg: [[0.0; 11]; 3],
    };
    blq.amplitude_m[1][0] = 1.0;
    let displacement =
        ocean_tide_loading(&[0.0, 1e-7, 4_801_568.0], 2024, 6, 15, 12.5, &blq).unwrap();
    // Regression lock for a pure west M2 term at longitude π/2.
    assert_eq!(
        displacement.map(f64::to_bits),
        [0xbfed_f1ff_845c_a558, 0x3c90_840a_dafc_0237, 0]
    );
}

#[test]
fn arg2_keeps_west_aligned_for_a_subnormal_horizontal_coordinate() {
    let mut blq = OceanLoadingBlq {
        amplitude_m: [[0.0; 11]; 3],
        phase_deg: [[0.0; 11]; 3],
    };
    blq.amplitude_m[1][0] = 1.0;
    let station = [0.0, f64::from_bits(1), 6_356_752.0];
    let displacement = super::ocean_tide_loading_arg2(&station, 2024, 6, 15, 12.5, &blq).unwrap();
    // Regression lock for a pure west M2 term at longitude π/2.
    assert_eq!(
        displacement.map(f64::to_bits),
        [0xbfee_a33b_d98c_b8f7, 0x3c90_e5cb_24ca_041e, 0]
    );
}

#[test]
fn arg2_recovery_retains_the_small_terms_of_every_component() {
    let large = f64::from_bits(0x7fe8_0000_0000_0000);
    let tiny = f64::from_bits(1);
    let mut blq = OceanLoadingBlq {
        amplitude_m: [[0.0; 11]; 3],
        phase_deg: [[0.0; 11]; 3],
    };
    let amplitudes = [large, large, large, large, tiny];
    let phases = [163.221_125_2, 14.999_731, 151.453_693_1, 3.578_699_9, 0.0];
    blq.amplitude_m[0][..5].copy_from_slice(&amplitudes);
    blq.phase_deg[0][..5].copy_from_slice(&phases);
    blq.amplitude_m[1][..4].copy_from_slice(&amplitudes[..4]);
    blq.phase_deg[1][..4].copy_from_slice(&phases[..4]);
    blq.amplitude_m[2][..3].copy_from_slice(&[large, tiny, large]);
    blq.phase_deg[2][..3].copy_from_slice(&phases[..3]);
    // The first four terms in up and west have factors +1, +1, −1, −1.
    // Their exact sum is zero. The south terms are large, tiny, and −large.
    // At this equatorial station one subnormal unit remains up and south.
    let result =
        super::ocean_tide_loading_arg2(&[6_378_137.0, 0.0, 0.0], 2024, 6, 15, 12.5, &blq).unwrap();
    assert_eq!(result.map(f64::to_bits), [1, 0, (-tiny).to_bits()]);
}

fn assert_invalid(got: Result<[f64; 3], TideError>, field: &'static str, kind: TideInputErrorKind) {
    assert_eq!(
        got.expect_err("invalid ocean loading input must error"),
        TideError::InvalidInput { field, kind }
    );
}
