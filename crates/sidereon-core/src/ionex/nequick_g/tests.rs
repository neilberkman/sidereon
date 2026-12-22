//! Verification of Galileo NeQuick-G against:
//! 1. All 108 published validation cases in European Commission, *European GNSS
//!    (Galileo) Open Service: Ionospheric Correction Algorithm for Galileo
//!    Single Frequency Users*, Issue 1.2 (September 2016), Annex E (Sections
//!    E.1, E.2, E.3, pp. 49–51).
//! 2. The exact slant TEC and group delay, rounded once, from `mpmath` evaluations
//!    of the Galileo Issue 1.2 equations (`tests/fixtures/nequick_g_exact.tsv`),
//!    by bits.
//! 3. 60-digit `mpmath` evaluations of MODIP and of the electron density for the
//!    double arithmetic (`tests/fixtures/nequick_g_mpmath.tsv`).
//! 4. Exact rational single-rounded `Az` polynomial and dispersive group delay
//!    checks (`to_bits`).
//! 5. Geometry, longitude-reduction, numerical overflow/underflow, and
//!    typed-error edge cases.

use std::str::SplitWhitespace;

use super::{
    compute_modip, dispersive_delay_m, effective_ionisation_level, electron_density_at_point,
    nequick_g_delay_m, nequick_g_delay_m_with_arithmetic, nequick_g_stec_tecu,
    nequick_g_stec_tecu_with_arithmetic, NequickGArithmetic, NequickGRayEval,
};
use crate::constants::F_L1_HZ;
use crate::error::Error;
use crate::ionex::{
    galileo_nequick_g_native, klobuchar_native, GalileoNequickCoeffs, GalileoNequickEval,
    KlobucharParams,
};

const ANNEX_E: &str = include_str!("../../../tests/fixtures/nequick_g_galileo_annex_e.tsv");
const MPMATH: &str = include_str!("../../../tests/fixtures/nequick_g_mpmath.tsv");
const EXACT: &str = include_str!("../../../tests/fixtures/nequick_g_exact.tsv");

fn fixture_rows(content: &str) -> impl Iterator<Item = SplitWhitespace<'_>> {
    content
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(str::split_whitespace)
}

fn next_parse<T: std::str::FromStr>(fields: &mut SplitWhitespace<'_>) -> T {
    let token = fields.next().expect("missing fixture field");
    token
        .parse()
        .unwrap_or_else(|_| panic!("invalid fixture field: {token}"))
}

fn next_hex_f64(fields: &mut SplitWhitespace<'_>) -> f64 {
    let token = fields.next().expect("missing hex field");
    f64::from_bits(u64::from_str_radix(token, 16).expect("valid hex u64"))
}

/// A row of `nequick_g_exact.tsv`: the ray and the bits of its slant TEC and delay,
/// `None` where the ray is refused.
struct ExactRow {
    name: &'static str,
    coeffs: GalileoNequickCoeffs,
    ray: NequickGRayEval,
    frequency_hz: f64,
    expected: Option<[f64; 2]>,
}

fn exact_rows() -> impl Iterator<Item = ExactRow> {
    fixture_rows(EXACT).map(|mut fields| ExactRow {
        name: fields.next().expect("name"),
        coeffs: GalileoNequickCoeffs {
            ai0: next_hex_f64(&mut fields),
            ai1: next_hex_f64(&mut fields),
            ai2: next_hex_f64(&mut fields),
        },
        ray: NequickGRayEval {
            month: next_parse(&mut fields),
            utc_hours: next_hex_f64(&mut fields),
            station_lon_deg: next_hex_f64(&mut fields),
            station_lat_deg: next_hex_f64(&mut fields),
            station_height_m: next_hex_f64(&mut fields),
            satellite_lon_deg: next_hex_f64(&mut fields),
            satellite_lat_deg: next_hex_f64(&mut fields),
            satellite_height_m: next_hex_f64(&mut fields),
        },
        frequency_hz: next_hex_f64(&mut fields),
        expected: (!fields.clone().any(|field| field == "refused"))
            .then(|| [next_hex_f64(&mut fields), next_hex_f64(&mut fields)]),
    })
}

/// Rays of every kind: the published validation rays, ordinary rays in every month,
/// vertical and descending rays, rays with a second leg, rays along the lines of the
/// MODIP grid, over and from the poles, from below the sphere and refused ones, and
/// the ends of the ranges of time, activity, height and frequency. Slant TEC and
/// delay are the exact values of the specification's equations, each rounded once.
#[test]
fn stec_and_delay_are_the_exact_values_rounded_once() {
    let mut refused = 0;
    let mut accepted = 0;
    for row in exact_rows() {
        let stec = nequick_g_stec_tecu(&row.coeffs, &row.ray);
        let delay = nequick_g_delay_m(&row.coeffs, &row.ray, row.frequency_hz);
        let Some([expected_stec, expected_delay]) = row.expected else {
            assert!(matches!(stec, Err(Error::InvalidInput(_))), "{}", row.name);
            assert!(matches!(delay, Err(Error::InvalidInput(_))), "{}", row.name);
            refused += 1;
            continue;
        };
        let stec = stec.unwrap_or_else(|error| panic!("{}: {error}", row.name));
        assert_eq!(
            stec.to_bits(),
            expected_stec.to_bits(),
            "{}: got {stec:e} TECU, expected {expected_stec:e}",
            row.name
        );
        if expected_delay.is_infinite() {
            assert!(matches!(delay, Err(Error::InvalidInput(_))), "{}", row.name);
        } else {
            let delay = delay.unwrap_or_else(|error| panic!("{}: {error}", row.name));
            assert_eq!(
                delay.to_bits(),
                expected_delay.to_bits(),
                "{}: got {delay:e} m, expected {expected_delay:e}",
                row.name
            );
        }
        accepted += 1;
    }
    assert_eq!((accepted, refused), (398, 6));
}

/// The double arithmetic keeps its bits, a regression lock over the rays of the
/// exact fixture. It refuses the same rays, except that a ray which touches the
/// sphere may count as obstructed. It is off by less than `1e-12` of the slant TEC,
/// except where a ray touches a height that splits the integration.
#[test]
fn fast_arithmetic_keeps_its_bits() {
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
    for row in exact_rows() {
        let fast = NequickGArithmetic::Fast;
        let stec = nequick_g_stec_tecu_with_arithmetic(&row.coeffs, &row.ray, fast);
        let delay =
            nequick_g_delay_m_with_arithmetic(&row.coeffs, &row.ray, row.frequency_hz, fast);
        let bits = |value: &crate::Result<f64>| value.as_ref().map_or(u64::MAX, |v| v.to_bits());
        for byte in [bits(&stec), bits(&delay)].map(u64::to_le_bytes).concat() {
            digest = (digest ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let refused = row.expected.is_none() || row.name == "tangent";
        assert_eq!(stec.is_err(), refused, "{}", row.name);
        if let (Ok(stec), Some([expected, _])) = (stec, row.expected) {
            let limit = if row.name == "tangent_1000_km" {
                2.0e-10
            } else {
                1.0e-12
            };
            assert!(
                (stec - expected).abs() <= limit * expected,
                "{}: got {stec:e}, exact {expected:e}",
                row.name
            );
        }
    }
    assert_eq!(digest, 0xdec7_116f_a7ce_9c50);
}

/// The two functions without a choice use the default one.
#[test]
fn exact_arithmetic_is_the_default() {
    assert_eq!(NequickGArithmetic::default(), NequickGArithmetic::Exact);
    let row = exact_rows().next().expect("a row");
    let exact = NequickGArithmetic::Exact;
    let stec = nequick_g_stec_tecu_with_arithmetic(&row.coeffs, &row.ray, exact);
    let delay = nequick_g_delay_m_with_arithmetic(&row.coeffs, &row.ray, row.frequency_hz, exact);
    let [expected_stec, expected_delay] = row.expected.expect("an accepted ray");
    assert_eq!(stec.expect("STEC").to_bits(), expected_stec.to_bits());
    assert_eq!(delay.expect("delay").to_bits(), expected_delay.to_bits());
}

/// All 108 published validation rays in Galileo Issue 1.2 Annex E
/// (Sections E.1 High, E.2 Medium, E.3 Low solar activity, pp. 49–51).
///
/// The published Annex E validation datasets print station/satellite
/// coordinates and STEC to two decimal places (0.01 deg / 0.01 TECU).
/// Sensitivity analysis shows that +/-0.005 deg coordinate quantization shifts
/// low-elevation equatorial STEC by up to ~0.045 TECU. Every row must agree
/// within 0.045 TECU absolute and the RMS across all 108 cases must stay below
/// 0.01 TECU.
#[test]
fn galileo_issue_1_2_annex_e_validation_tables() {
    let mut count = 0usize;
    let mut max_abs_diff = 0.0_f64;
    let mut sum_sq_diff = 0.0_f64;

    for mut fields in fixture_rows(ANNEX_E) {
        let dataset = fields.next().expect("dataset");
        let case_index: usize = next_parse(&mut fields);
        let coeffs = GalileoNequickCoeffs {
            ai0: next_parse(&mut fields),
            ai1: next_parse(&mut fields),
            ai2: next_parse(&mut fields),
        };
        let ray = NequickGRayEval {
            month: next_parse(&mut fields),
            utc_hours: next_parse(&mut fields),
            station_lon_deg: next_parse(&mut fields),
            station_lat_deg: next_parse(&mut fields),
            station_height_m: next_parse(&mut fields),
            satellite_lon_deg: next_parse(&mut fields),
            satellite_lat_deg: next_parse(&mut fields),
            satellite_height_m: next_parse(&mut fields),
        };
        let published_stec: f64 = next_parse(&mut fields);
        assert!(
            fields.next().is_none(),
            "extra columns on Annex E row {case_index}"
        );

        let got_stec = nequick_g_stec_tecu(&coeffs, &ray)
            .unwrap_or_else(|err| panic!("Annex E {dataset} #{case_index} failed: {err}"));
        let diff = (got_stec - published_stec).abs();
        assert!(
            diff <= 0.045,
            "Annex E {dataset} #{case_index}: got {got_stec:.6}, published {published_stec:.2}, diff {diff:.6}"
        );

        max_abs_diff = max_abs_diff.max(diff);
        sum_sq_diff += diff * diff;
        count += 1;
    }

    assert_eq!(
        count, 108,
        "expected all 108 Galileo Issue 1.2 Annex E cases"
    );
    let rms = (sum_sq_diff / count as f64).sqrt();
    assert!(
        rms < 0.01,
        "Annex E RMS {rms:.6} TECU exceeds 0.01 TECU (max_abs={max_abs_diff:.6})"
    );
}

#[test]
fn modip_matches_mpmath_specification() {
    let mut count = 0usize;
    for mut fields in fixture_rows(MPMATH) {
        if fields.next() != Some("modip") {
            continue;
        }
        let name = fields.next().expect("name");
        let lat_deg: f64 = next_parse(&mut fields);
        let lon_deg: f64 = next_parse(&mut fields);
        let expected: f64 = next_parse(&mut fields);
        let got = compute_modip(lat_deg, lon_deg);
        assert!(
            (got - expected).abs() <= 1.0e-12,
            "modip {name}: got {got:.16}, expected {expected:.16}"
        );
        count += 1;
    }
    assert_eq!(count, 16);
    assert_eq!(compute_modip(-90.0, 12.0).to_bits(), (-90.0_f64).to_bits());
    assert_eq!(compute_modip(90.0, -34.0).to_bits(), 90.0_f64.to_bits());

    // Large exact multiple of 360 deg must reduce before shifting by +180 deg,
    // agreeing bit for bit with lon = 0.0.
    let huge_turn = 360.0 * libm::ldexp(1.0, 50);
    assert_eq!(
        compute_modip(45.0, huge_turn).to_bits(),
        compute_modip(45.0, 0.0).to_bits()
    );
}

/// Cross-check MODIP interpolation against Orekit 13.1.10
/// `NeQuickGalileo.computeMODIP`, which uses the same Annex C
/// `modipNeQG_wrapped` grid. Exact grid nodes and poles agree bit for bit;
/// interior points agree within 5e-14 deg (the radian-to-degree conversion
/// in Orekit's radian API).
#[test]
fn modip_cross_checks_orekit_13_1_10() {
    // Exact bit-for-bit matches on grid nodes and poles (Orekit 13.1.10).
    let exact_bits: [(f64, f64, u64); 3] = [
        (0.0, 0.0, 0xc038_51eb_851e_b852),
        (-90.0, 12.0, 0xc056_8000_0000_0000),
        (90.0, -34.0, 0x4056_8000_0000_0000),
    ];
    for (lat, lon, want_bits) in exact_bits {
        assert_eq!(
            compute_modip(lat, lon).to_bits(),
            want_bits,
            "Orekit MODIP exact node ({lat}, {lon})"
        );
    }

    let interior: [(f64, f64, u64); 10] = [
        (-3.0, 40.19, 0xc037_5337_43c7_3e2f),
        (82.49, 297.66, 0x4053_11f1_b716_640f),
        (5.25, 307.19, 0x4033_8754_65cb_c004),
        (-31.80, 115.89, 0xc049_b077_84e5_6235),
        (39.14, 141.13, 0x4047_3eee_9962_68b5),
        (19.80, 204.54, 0x4040_86be_754f_331d),
        (12.5, -179.9, 0x4032_6570_8389_e2c1),
        (12.5, 179.9, 0x4032_553a_de87_0975),
        (-89.999_999, 45.0, 0xc056_7fff_fb12_ccda),
        (89.999_999, -120.0, 0x4056_7fff_fc3d_3608),
    ];
    for (lat, lon, orekit_bits) in interior {
        let got = compute_modip(lat, lon);
        let orekit = f64::from_bits(orekit_bits);
        assert!(
            (got - orekit).abs() <= 5.0e-14,
            "Orekit MODIP ({lat}, {lon}): got {got:.17}, orekit {orekit:.17}"
        );
    }
}

#[test]
fn effective_ionisation_level_matches_exact_rational_rounding_by_bits() {
    let mut count = 0usize;
    for mut fields in fixture_rows(MPMATH) {
        if fields.next() != Some("az") {
            continue;
        }
        let name = fields.next().expect("name");
        let coeffs = GalileoNequickCoeffs {
            ai0: next_hex_f64(&mut fields),
            ai1: next_hex_f64(&mut fields),
            ai2: next_hex_f64(&mut fields),
        };
        let mu = next_hex_f64(&mut fields);
        let expected = next_hex_f64(&mut fields);
        let got = effective_ionisation_level(&coeffs, mu);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "az {name}: got {got:.17e} ({:#018x}), expected {expected:.17e} ({:#018x})",
            got.to_bits(),
            expected.to_bits()
        );
        count += 1;
    }
    assert_eq!(count, 12);
}

#[test]
fn single_point_electron_density_matches_mpmath_across_regimes() {
    let mut count = 0usize;
    for mut fields in fixture_rows(MPMATH) {
        if fields.next() != Some("ne") {
            continue;
        }
        let name = fields.next().expect("name");
        let coeffs = GalileoNequickCoeffs {
            ai0: next_parse(&mut fields),
            ai1: next_parse(&mut fields),
            ai2: next_parse(&mut fields),
        };
        let month: u8 = next_parse(&mut fields);
        let utc_hours: f64 = next_parse(&mut fields);
        let lat_deg: f64 = next_parse(&mut fields);
        let lon_deg: f64 = next_parse(&mut fields);
        let h_km: f64 = next_parse(&mut fields);
        let expected: f64 = next_parse(&mut fields);

        let got = electron_density_at_point(&coeffs, month, utc_hours, lat_deg, lon_deg, h_km)
            .unwrap_or_else(|err| panic!("ne {name} failed: {err}"));
        let rel = (got - expected).abs() / expected.abs().max(1.0);
        assert!(
            rel <= 1.0e-12,
            "ne {name}: got {got:.15e}, expected {expected:.15e}, rel={rel:.3e}"
        );
        count += 1;
    }
    assert_eq!(count, 9);
}

#[test]
fn ray_stec_is_that_of_mpmath_and_the_same_in_both_directions() {
    let mut count = 0usize;
    let mut vert_asc = None;
    let mut vert_desc = None;
    let mut slant_asc = None;
    let mut slant_desc = None;

    for mut fields in fixture_rows(MPMATH) {
        if fields.next() != Some("ray") {
            continue;
        }
        let name = fields.next().expect("name");
        let coeffs = GalileoNequickCoeffs {
            ai0: next_parse(&mut fields),
            ai1: next_parse(&mut fields),
            ai2: next_parse(&mut fields),
        };
        let ray = NequickGRayEval {
            month: next_parse(&mut fields),
            utc_hours: next_parse(&mut fields),
            station_lon_deg: next_parse(&mut fields),
            station_lat_deg: next_parse(&mut fields),
            station_height_m: next_parse(&mut fields),
            satellite_lon_deg: next_parse(&mut fields),
            satellite_lat_deg: next_parse(&mut fields),
            satellite_height_m: next_parse(&mut fields),
        };
        let gk_mpmath: f64 = next_parse(&mut fields);
        let tight_mpmath: f64 = next_parse(&mut fields);

        let got = nequick_g_stec_tecu(&coeffs, &ray)
            .unwrap_or_else(|err| panic!("ray {name} failed: {err}"));

        assert_eq!(
            got.to_bits(),
            gk_mpmath.to_bits(),
            "ray {name}: got {got:e}, expected {gk_mpmath:e}"
        );

        // Must also agree with the tighter 1e-4-tolerance mpmath integral within
        // the specification's quadrature tolerances (0.001 below 1000 km, 0.01 above).
        let rel_tight = (got - tight_mpmath).abs() / tight_mpmath.abs().max(f64::MIN_POSITIVE);
        assert!(
            rel_tight <= 0.01,
            "ray {name} vs tight mpmath: got {got:.15e}, tight {tight_mpmath:.15e}, rel={rel_tight:.3e}"
        );

        match name {
            "vertical_ascending" => vert_asc = Some(got),
            "vertical_descending" => vert_desc = Some(got),
            "slant_ascending_same_ray" => slant_asc = Some(got),
            "slant_descending_cross_bands" => slant_desc = Some(got),
            _ => {}
        }
        count += 1;
    }

    assert_eq!(count, 22);

    // Descending vertical ray must equal ascending vertical ray bit for bit.
    assert_eq!(
        vert_asc.expect("vert_asc").to_bits(),
        vert_desc.expect("vert_desc").to_bits()
    );

    // With a constant Az (ai1 = ai2 = 0) the reverse ray has the same panels.
    assert_eq!(
        slant_asc.expect("slant_asc").to_bits(),
        slant_desc.expect("slant_desc").to_bits()
    );
}

#[test]
fn dispersive_delay_matches_exact_rational_rounding_by_bits() {
    let mut count = 0usize;
    for mut fields in fixture_rows(MPMATH) {
        if fields.next() != Some("delay") {
            continue;
        }
        let name = fields.next().expect("name");
        let stec = next_hex_f64(&mut fields);
        let freq = next_hex_f64(&mut fields);
        let expected = next_hex_f64(&mut fields);
        let got = dispersive_delay_m(stec, freq)
            .unwrap_or_else(|err| panic!("delay {name} failed: {err}"));
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "delay {name}: got {:#018x}, expected {:#018x}",
            got.to_bits(),
            expected.to_bits()
        );
        count += 1;
    }
    assert_eq!(count, 10);

    // Underflow to signed zero and overflow to InvalidInput.
    let underflow = dispersive_delay_m(1.0e-200, 1.0e100).expect("underflow to +0.0");
    assert_eq!(underflow.to_bits(), 0.0_f64.to_bits());

    let overflow = dispersive_delay_m(1.0, 1.0e-200);
    assert!(matches!(overflow, Err(Error::InvalidInput(_))));
}

#[test]
fn edge_cases_and_invalid_inputs_return_typed_errors() {
    let coeffs = GalileoNequickCoeffs {
        ai0: 90.0,
        ai1: 0.1,
        ai2: 0.005,
    };
    let base_ray = NequickGRayEval {
        month: 4,
        utc_hours: 12.0,
        station_lon_deg: 10.0,
        station_lat_deg: 45.0,
        station_height_m: 100.0,
        satellite_lon_deg: 25.0,
        satellite_lat_deg: 35.0,
        satellite_height_m: 20_200_000.0,
    };

    // Boundary UTC hours 0.0 and 24.0 are valid.
    assert!(nequick_g_stec_tecu(
        &coeffs,
        &NequickGRayEval {
            utc_hours: 0.0,
            ..base_ray
        }
    )
    .is_ok());
    assert!(nequick_g_stec_tecu(
        &coeffs,
        &NequickGRayEval {
            utc_hours: 24.0,
            ..base_ray
        }
    )
    .is_ok());

    // Coincident endpoints on/above surface give exact 0.0 TEC and 0.0 m delay.
    let coincident = NequickGRayEval {
        satellite_lon_deg: base_ray.station_lon_deg,
        satellite_lat_deg: base_ray.station_lat_deg,
        satellite_height_m: base_ray.station_height_m,
        ..base_ray
    };
    assert_eq!(
        nequick_g_stec_tecu(&coeffs, &coincident)
            .expect("coincident")
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        nequick_g_delay_m(&coeffs, &coincident, F_L1_HZ)
            .expect("coincident delay")
            .to_bits(),
        0.0_f64.to_bits()
    );

    // Huge satellite height whose squared distance overflows f64 still gives finite STEC.
    let huge_ray = NequickGRayEval {
        satellite_height_m: 1.0e200,
        ..base_ray
    };
    let huge_stec = nequick_g_stec_tecu(&coeffs, &huge_ray).expect("huge ray finite");
    assert!(huge_stec.is_finite() && huge_stec > 0.0);

    // Invalid broadcast coefficients.
    for bad_coeffs in [
        GalileoNequickCoeffs {
            ai0: f64::NAN,
            ..coeffs
        },
        GalileoNequickCoeffs {
            ai1: f64::INFINITY,
            ..coeffs
        },
        GalileoNequickCoeffs {
            ai2: f64::NEG_INFINITY,
            ..coeffs
        },
    ] {
        assert!(matches!(
            nequick_g_stec_tecu(&bad_coeffs, &base_ray),
            Err(Error::InvalidInput(_))
        ));
    }

    // Invalid domain fields.
    for bad_ray in [
        NequickGRayEval {
            month: 0,
            ..base_ray
        },
        NequickGRayEval {
            month: 13,
            ..base_ray
        },
        NequickGRayEval {
            utc_hours: -1.0e-12,
            ..base_ray
        },
        NequickGRayEval {
            utc_hours: 24.001,
            ..base_ray
        },
        NequickGRayEval {
            utc_hours: f64::NAN,
            ..base_ray
        },
        NequickGRayEval {
            station_lat_deg: -90.001,
            ..base_ray
        },
        NequickGRayEval {
            station_lat_deg: 90.001,
            ..base_ray
        },
        NequickGRayEval {
            satellite_lat_deg: -91.0,
            ..base_ray
        },
        NequickGRayEval {
            satellite_lat_deg: f64::NAN,
            ..base_ray
        },
        NequickGRayEval {
            station_lon_deg: f64::INFINITY,
            ..base_ray
        },
        NequickGRayEval {
            satellite_lon_deg: f64::NAN,
            ..base_ray
        },
        NequickGRayEval {
            station_height_m: f64::NAN,
            ..base_ray
        },
        NequickGRayEval {
            satellite_height_m: f64::INFINITY,
            ..base_ray
        },
        // Non-positive endpoint radii (r <= 0).
        NequickGRayEval {
            station_height_m: -6_371_200.0,
            ..base_ray
        },
        NequickGRayEval {
            station_height_m: -7_000_000.0,
            ..base_ray
        },
        NequickGRayEval {
            satellite_height_m: -6_371_200.0,
            ..base_ray
        },
        // Satellite below the reference sphere (vertical and slant).
        NequickGRayEval {
            satellite_lon_deg: base_ray.station_lon_deg,
            satellite_lat_deg: base_ray.station_lat_deg,
            satellite_height_m: -50.0,
            ..base_ray
        },
        NequickGRayEval {
            satellite_height_m: -1.0,
            ..base_ray
        },
        // Both endpoints below surface.
        NequickGRayEval {
            station_height_m: -50.0,
            satellite_height_m: -10.0,
            ..base_ray
        },
        // Antipodal ray passing through Earth's centre.
        NequickGRayEval {
            station_lon_deg: 0.0,
            station_lat_deg: 0.0,
            station_height_m: 1_000_000.0,
            satellite_lon_deg: 180.0,
            satellite_lat_deg: 0.0,
            satellite_height_m: 20_000_000.0,
            ..base_ray
        },
        // Slant chord dipping below Earth's surface between endpoints.
        NequickGRayEval {
            station_lon_deg: 0.0,
            station_lat_deg: 0.0,
            station_height_m: 100_000.0,
            satellite_lon_deg: 60.0,
            satellite_lat_deg: 0.0,
            satellite_height_m: 100_000.0,
            ..base_ray
        },
        // Sub-horizon ray from surface station.
        NequickGRayEval {
            station_lon_deg: 0.0,
            station_lat_deg: 0.0,
            station_height_m: 0.0,
            satellite_lon_deg: 100.0,
            satellite_lat_deg: 0.0,
            satellite_height_m: 20_000_000.0,
            ..base_ray
        },
        // Descending from below surface.
        NequickGRayEval {
            station_lon_deg: 0.0,
            station_lat_deg: 0.0,
            station_height_m: -20.0,
            satellite_lon_deg: 95.0,
            satellite_lat_deg: 0.0,
            satellite_height_m: 20_000_000.0,
            ..base_ray
        },
    ] {
        assert!(
            matches!(
                nequick_g_stec_tecu(&coeffs, &bad_ray),
                Err(Error::InvalidInput(_))
            ),
            "expected InvalidInput for {bad_ray:?}"
        );
    }

    // Invalid frequencies and overflowing delay.
    for bad_freq in [0.0, -1.0, f64::NAN, f64::INFINITY, 1.0e-200] {
        assert!(
            matches!(
                nequick_g_delay_m(&coeffs, &base_ray, bad_freq),
                Err(Error::InvalidInput(_))
            ),
            "expected InvalidInput for freq={bad_freq:e}"
        );
    }
}

#[test]
fn short_surface_chords_are_rejected_and_subsurface_to_surface_gives_zero() {
    let coeffs = GalileoNequickCoeffs {
        ai0: 90.0,
        ai1: 0.1,
        ai2: 0.005,
    };

    // Distinct points on the reference sphere (h1 = h2 = 0) connect through a
    // straight chord dipping strictly inside the sphere, even when
    // RE * cos(theta / 2) rounds to RE in binary64.
    for dlon in [1.0e-12, 1.0e-9, 1.0e-6, 1.0e-4, 1.0e-2] {
        let chord = NequickGRayEval {
            month: 4,
            utc_hours: 12.0,
            station_lon_deg: 0.0,
            station_lat_deg: 0.0,
            station_height_m: 0.0,
            satellite_lon_deg: dlon,
            satellite_lat_deg: 0.0,
            satellite_height_m: 0.0,
        };
        assert!(
            matches!(
                nequick_g_stec_tecu(&coeffs, &chord),
                Err(Error::InvalidInput(_))
            ),
            "short equatorial surface chord dlon={dlon:e} must be rejected"
        );
    }
    for dlat in [1.0e-12, 1.0e-6] {
        let chord = NequickGRayEval {
            month: 4,
            utc_hours: 12.0,
            station_lon_deg: 10.0,
            station_lat_deg: 0.0,
            station_height_m: 0.0,
            satellite_lon_deg: 10.0,
            satellite_lat_deg: dlat,
            satellite_height_m: 0.0,
        };
        assert!(
            matches!(
                nequick_g_stec_tecu(&coeffs, &chord),
                Err(Error::InvalidInput(_))
            ),
            "short meridional surface chord dlat={dlat:e} must be rejected"
        );
    }

    // Slightly elevated short chord that still dips below RE is rejected;
    // slightly higher chord that stays above RE is accepted.
    let dips_below = NequickGRayEval {
        month: 4,
        utc_hours: 12.0,
        station_lon_deg: 0.0,
        station_lat_deg: 0.0,
        station_height_m: 1.0e-10,
        satellite_lon_deg: 1.0e-6,
        satellite_lat_deg: 0.0,
        satellite_height_m: 1.0e-10,
    };
    assert!(matches!(
        nequick_g_stec_tecu(&coeffs, &dips_below),
        Err(Error::InvalidInput(_))
    ));
    let stays_above = NequickGRayEval {
        station_height_m: 1.0e-6,
        satellite_height_m: 1.0e-6,
        ..dips_below
    };
    assert!(nequick_g_stec_tecu(&coeffs, &stays_above).is_ok());

    // Ascending slant rays from h1 = -100 m to h2 = 0 m lie entirely below the
    // reference sphere and reach h = 0 only at P2, so STEC is exact +0.0.
    for dlon in [1.0e-6, 0.1, 0.32] {
        let subsurface = NequickGRayEval {
            month: 4,
            utc_hours: 12.0,
            station_lon_deg: 0.0,
            station_lat_deg: 0.0,
            station_height_m: -100.0,
            satellite_lon_deg: dlon,
            satellite_lat_deg: 0.0,
            satellite_height_m: 0.0,
        };
        let got = nequick_g_stec_tecu(&coeffs, &subsurface)
            .unwrap_or_else(|err| panic!("h1=-100m, h2=0m, dlon={dlon} failed: {err}"));
        assert_eq!(
            got.to_bits(),
            0.0_f64.to_bits(),
            "h1=-100m, h2=0m, dlon={dlon} returned {got:e}"
        );
    }

    // Past the -100 m local horizon (~0.321 deg), the ray descends deeper inside
    // the sphere and must return InvalidInput.
    let descending_subsurface = NequickGRayEval {
        month: 4,
        utc_hours: 12.0,
        station_lon_deg: 0.0,
        station_lat_deg: 0.0,
        station_height_m: -100.0,
        satellite_lon_deg: 0.5,
        satellite_lat_deg: 0.0,
        satellite_height_m: 0.0,
    };
    assert!(matches!(
        nequick_g_stec_tecu(&coeffs, &descending_subsurface),
        Err(Error::InvalidInput(_))
    ));
}

/// Coefficients, heights and a frequency at the largest double have exact values
/// too. A coefficient of that size puts `Az` at a limit, 400 or 0, and the values
/// are those of the rows `largest_coefficient` of `nequick_g_exact.tsv`.
#[test]
fn arguments_at_the_largest_double_have_exact_values() {
    let coeffs = |ai0, ai1, ai2| GalileoNequickCoeffs { ai0, ai1, ai2 };
    let ray = NequickGRayEval {
        month: 4,
        utc_hours: 12.0,
        station_lon_deg: 10.0,
        station_lat_deg: 45.0,
        station_height_m: 100.0,
        satellite_lon_deg: 25.0,
        satellite_lat_deg: 30.0,
        satellite_height_m: 23_222_000.0,
    };
    let bits = |coeffs: &GalileoNequickCoeffs| {
        nequick_g_stec_tecu(coeffs, &ray)
            .map(f64::to_bits)
            .map_err(|error| error.to_string())
    };
    let highest = Ok(0x4074_2813_17f1_5e59);
    let lowest = Ok(0x3fe2_71d9_04b3_451d);
    assert_eq!(bits(&coeffs(400.0, 0.0, 0.0)), highest);
    assert_eq!(bits(&coeffs(-1.0, 0.0, 0.0)), lowest);
    for largest in [f64::MAX, f64::MAX.next_down(), f64::MAX / 2.0] {
        assert_eq!(bits(&coeffs(0.0, 0.0, largest)), highest);
        assert_eq!(bits(&coeffs(0.0, 0.0, -largest)), lowest);
        // MODIP is more than one degree, so its square times `ai2` decides.
        assert_eq!(bits(&coeffs(-largest, 0.0, largest)), highest);
        assert_eq!(bits(&coeffs(0.0, largest, -largest)), lowest);
    }

    let usual = coeffs(90.0, 0.1, 0.005);
    let far = NequickGRayEval {
        satellite_height_m: f64::MAX,
        ..ray
    };
    let stec = nequick_g_stec_tecu(&usual, &far).expect("a far satellite");
    assert!(stec > 0.0 && stec.is_finite());
    let delay = nequick_g_delay_m(&usual, &ray, f64::MAX).expect("a high frequency");
    assert_eq!(delay.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn longitude_modulo_360_preserves_coincident_and_large_turn_rays() {
    let coeffs = GalileoNequickCoeffs {
        ai0: 90.0,
        ai1: 0.1,
        ai2: 0.005,
    };

    // Coincident endpoints differing by 360 deg (or arbitrary longitude at a
    // pole) must give exact +0.0, not nonzero STEC or Earth obstruction.
    for (lon1, lat1, h1, lon2, lat2, h2) in [
        (0.0, 0.0, 0.0, 360.0, 0.0, 0.0),
        (0.0, 0.0, 100_000.0, 360.0, 0.0, 100_000.0),
        (-180.0, 0.0, 0.0, 180.0, 0.0, 0.0),
        (0.0, 90.0, 0.0, 137.0, 90.0, 0.0),
        (-12.5, -90.0, 0.0, 145.0, -90.0, 0.0),
    ] {
        let ray = NequickGRayEval {
            month: 4,
            utc_hours: 12.0,
            station_lon_deg: lon1,
            station_lat_deg: lat1,
            station_height_m: h1,
            satellite_lon_deg: lon2,
            satellite_lat_deg: lat2,
            satellite_height_m: h2,
        };
        let got = nequick_g_stec_tecu(&coeffs, &ray).unwrap_or_else(|err| {
            panic!("coincident ({lon1},{lat1})->({lon2},{lat2}) failed: {err}")
        });
        assert_eq!(got.to_bits(), 0.0_f64.to_bits());
    }

    // Large exact integer multiples of 360 deg must match lon = 0.0 bit for bit
    // on both vertical and slant rays.
    let base_vert = NequickGRayEval {
        month: 4,
        utc_hours: 12.0,
        station_lon_deg: 0.0,
        station_lat_deg: 45.0,
        station_height_m: 100.0,
        satellite_lon_deg: 0.0,
        satellite_lat_deg: 45.0,
        satellite_height_m: 20_200_000.0,
    };
    let base_slant = NequickGRayEval {
        satellite_lon_deg: 20.0,
        satellite_lat_deg: 30.0,
        ..base_vert
    };
    let ref_vert = nequick_g_stec_tecu(&coeffs, &base_vert).expect("base vertical");
    let ref_slant = nequick_g_stec_tecu(&coeffs, &base_slant).expect("base slant");

    for big_lon in [360.0 * libm::ldexp(1.0, 40), 3.6e15, 3.6e18] {
        let v_ray = NequickGRayEval {
            station_lon_deg: big_lon,
            satellite_lon_deg: big_lon,
            ..base_vert
        };
        let s_ray = NequickGRayEval {
            station_lon_deg: big_lon,
            ..base_slant
        };
        assert_eq!(
            nequick_g_stec_tecu(&coeffs, &v_ray)
                .expect("big vertical")
                .to_bits(),
            ref_vert.to_bits(),
            "vertical ray at lon={big_lon:e}"
        );
        assert_eq!(
            nequick_g_stec_tecu(&coeffs, &s_ray)
                .expect("big slant")
                .to_bits(),
            ref_slant.to_bits(),
            "slant ray at lon={big_lon:e}"
        );
    }
}

#[test]
fn high_altitude_two_leg_rays_and_sub_ulp_height_edges() {
    let coeffs = GalileoNequickCoeffs {
        ai0: 90.0,
        ai1: 0.1,
        ai2: 0.005,
    };

    // Unobstructed high-altitude two-leg limb rays whose perigee lies strictly
    // above RE must be accepted rather than rejected by O(r^2) cancellation in
    // the near-surface quadratic obstruction check.
    let unobstructed_high_alt = [
        // exact rp = 6372.20 km (+1.00 km above RE)
        (
            "h1e13_rp6372",
            19.5,
            17.3,
            1.0e13,
            199.49992352012487,
            -17.3,
            1.0e13,
        ),
        // exact rp = 7000.0 km (+628.8 km above RE)
        (
            "h1e15_rp7000",
            19.5,
            17.3,
            1.0e15,
            199.49999915985146,
            -17.3,
            1.0e15,
        ),
        // exact rp = 40450.85 km (+34079.65 km above RE)
        (
            "h1e16_rp40450",
            20.8,
            -36.0,
            1.0e16,
            200.79999942704222,
            36.0,
            1.0e16,
        ),
        // exact rp = 83318.57 km (+76947.37 km above RE)
        (
            "h1e18_rp83318",
            13.7,
            17.3,
            1.0e18,
            -166.29999999,
            -17.3,
            1.0e18,
        ),
    ];
    for (name, lon1, lat1, h1, lon2, lat2, h2) in unobstructed_high_alt {
        let ray = NequickGRayEval {
            month: 4,
            utc_hours: 12.0,
            station_lon_deg: lon1,
            station_lat_deg: lat1,
            station_height_m: h1,
            satellite_lon_deg: lon2,
            satellite_lat_deg: lat2,
            satellite_height_m: h2,
        };
        let got = nequick_g_stec_tecu(&coeffs, &ray)
            .unwrap_or_else(|err| panic!("unobstructed high-altitude ray {name} rejected: {err}"));
        assert!(
            got.is_finite() && got > 0.0,
            "unobstructed high-altitude ray {name} returned {got:e}"
        );
    }

    // Longitude sweep at h = 1e15 m, lat = +/-17.3 deg, exact rp = 7000 km:
    // none of the 50 longitudes may be falsely rejected as obstructed.
    let dlon_rp7000 = 179.99999915985146;
    for k in 0..50 {
        let lon1 = -175.3 + 7.2 * f64::from(k);
        let ray = NequickGRayEval {
            month: 4,
            utc_hours: 12.0,
            station_lon_deg: lon1,
            station_lat_deg: 17.3,
            station_height_m: 1.0e15,
            satellite_lon_deg: lon1 + dlon_rp7000,
            satellite_lat_deg: -17.3,
            satellite_height_m: 1.0e15,
        };
        let got = nequick_g_stec_tecu(&coeffs, &ray)
            .unwrap_or_else(|err| panic!("h=1e15 sweep k={k} lon1={lon1} rejected: {err}"));
        assert!(
            got.is_finite() && got > 0.0,
            "h=1e15 sweep k={k} lon1={lon1} returned {got:e}"
        );
    }

    // Genuinely obstructed high-altitude two-leg rays (rp < RE) must still be
    // rejected with Error::InvalidInput.
    let obstructed_high_alt = [
        (19.5, 17.3, 1.0e13, 199.4999236, -17.3, 1.0e13),
        (19.5, 17.3, 1.0e15, 199.4999993, -17.3, 1.0e15),
        (13.7, 17.3, 1.0e18, -166.2999999995, -17.3, 1.0e18),
    ];
    for (lon1, lat1, h1, lon2, lat2, h2) in obstructed_high_alt {
        let ray = NequickGRayEval {
            month: 4,
            utc_hours: 12.0,
            station_lon_deg: lon1,
            station_lat_deg: lat1,
            station_height_m: h1,
            satellite_lon_deg: lon2,
            satellite_lat_deg: lat2,
            satellite_height_m: h2,
        };
        assert!(
            matches!(
                nequick_g_stec_tecu(&coeffs, &ray),
                Err(Error::InvalidInput(_))
            ),
            "obstructed high-altitude ray h={h1:e} must be rejected"
        );
    }

    // When h2 == 0 and 0 < h1 < 0.5 * ulp(RE), r1 == r2 == RE in binary64, so
    // choosing the lower endpoint by height rather than radius is required to
    // detect a chord dipping strictly below RE just past P1's local horizon.
    let sub_ulp_obstructed = NequickGRayEval {
        month: 4,
        utc_hours: 12.0,
        station_lon_deg: 0.0,
        station_lat_deg: 0.0,
        station_height_m: 4.0e-10,
        satellite_lon_deg: 6.420_324_916_338_587e-7,
        satellite_lat_deg: 0.0,
        satellite_height_m: 0.0,
    };
    assert!(
        matches!(
            nequick_g_stec_tecu(&coeffs, &sub_ulp_obstructed),
            Err(Error::InvalidInput(_))
        ),
        "chord with h1 < 0.5*ulp(RE) and h2 == 0 past horizon must be rejected"
    );
    let sub_ulp_clear = NequickGRayEval {
        satellite_lon_deg: 6.42e-7,
        ..sub_ulp_obstructed
    };
    assert!(
        nequick_g_stec_tecu(&coeffs, &sub_ulp_clear).is_ok(),
        "chord with h1 < 0.5*ulp(RE) and h2 == 0 inside horizon must be accepted"
    );

    // Vertical ascending segment from subnormal negative receiver height to
    // h2 == 0 has zero above-surface length even when (h2 - h1) / RE underflows
    // to 0.0, returning exact +0.0 matching h1 = -1e-300 m.
    for h1_m in [-1.0e-320, -1.0e-300] {
        let vertical_sub = NequickGRayEval {
            month: 4,
            utc_hours: 12.0,
            station_lon_deg: 10.0,
            station_lat_deg: 45.0,
            station_height_m: h1_m,
            satellite_lon_deg: 10.0,
            satellite_lat_deg: 45.0,
            satellite_height_m: 0.0,
        };
        let got = nequick_g_stec_tecu(&coeffs, &vertical_sub)
            .unwrap_or_else(|err| panic!("vertical h1={h1_m:e}, h2=0 failed: {err}"));
        assert_eq!(got.to_bits(), 0.0_f64.to_bits());
    }
    let vertical_sub_cross = NequickGRayEval {
        month: 4,
        utc_hours: 12.0,
        station_lon_deg: 10.0,
        station_lat_deg: 45.0,
        station_height_m: -1.0e-320,
        satellite_lon_deg: 10.0,
        satellite_lat_deg: 45.0,
        satellite_height_m: 1.0e-320,
    };
    let got_cross =
        nequick_g_stec_tecu(&coeffs, &vertical_sub_cross).expect("subnormal vertical crossing");
    assert!(got_cross.is_finite() && got_cross >= 0.0);
}

#[test]
fn galileo_nequick_g_is_distinct_from_klobuchar() {
    let coeffs = GalileoNequickCoeffs {
        ai0: 90.0,
        ai1: 0.1,
        ai2: 0.005,
    };
    let ray = NequickGRayEval {
        month: 4,
        utc_hours: 12.0,
        station_lon_deg: 10.0,
        station_lat_deg: 45.0,
        station_height_m: 100.0,
        satellite_lon_deg: 10.0,
        satellite_lat_deg: 45.0,
        satellite_height_m: 20_200_000.0,
    };
    let nequick_delay = nequick_g_delay_m(&coeffs, &ray, F_L1_HZ).expect("valid NeQuick-G delay");
    let compact_delay = galileo_nequick_g_native(
        &coeffs,
        GalileoNequickEval {
            lat_deg: 45.0,
            lon_deg: 10.0,
            el_deg: 90.0,
            t_gal_s: 43_200.0,
            day_of_year: 105.0,
            frequency_hz: F_L1_HZ,
        },
    )
    .expect("valid compact delay");
    let klobuchar_delay = klobuchar_native(
        &KlobucharParams {
            alpha: [0.0; 4],
            beta: [0.0; 4],
        },
        45.0,
        10.0,
        0.0,
        90.0,
        43_200.0,
        F_L1_HZ,
    )
    .expect("valid Klobuchar delay");

    assert!(nequick_delay > 0.0 && compact_delay > 0.0 && klobuchar_delay > 0.0);
    assert_ne!(nequick_delay.to_bits(), klobuchar_delay.to_bits());
}
