//! NeQuick-G checks against the European Commission JRC NeQuick-G reference
//! implementation. `fixtures-generators/generate_nequick_g.sh` builds the
//! reference and writes the expected bits with their provenance.

use std::str::SplitWhitespace;

use super::*;
use crate::atmosphere::ionosphere::{galileo_nequick_g_native, klobuchar_native};
use crate::constants::SECONDS_PER_HOUR;

const GALILEO_E1_HZ: f64 = 1_575_420_000.0;

const JRC: &str = include_str!("../../../tests/fixtures/nequick_g_jrc.tsv");
const DELAYS: &str = include_str!("../../../tests/fixtures/nequick_g_delay.tsv");
const FLUX: &str = include_str!("../../../tests/fixtures/nequick_g_flux.tsv");

fn rows(fixture: &str) -> impl Iterator<Item = SplitWhitespace<'_>> {
    let mut rows = fixture
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
        .map(str::split_whitespace)
        .peekable();
    assert!(rows.peek().is_some(), "fixture has no data");
    rows
}

fn jrc_cases(kind: &str) -> impl Iterator<Item = (&'static str, SplitWhitespace<'static>)> + '_ {
    let mut cases = rows(JRC)
        .filter_map(move |mut fields| {
            (fields.next() == Some(kind)).then(|| (fields.next().expect("case name"), fields))
        })
        .peekable();
    assert!(cases.peek().is_some(), "no {kind} cases");
    cases
}

fn number<T: std::str::FromStr>(fields: &mut SplitWhitespace<'_>) -> T {
    fields
        .next()
        .expect("case input")
        .parse()
        .ok()
        .expect("valid case input")
}

fn bits(fields: &mut SplitWhitespace<'_>) -> u64 {
    u64::from_str_radix(fields.next().expect("expected bits"), 16).expect("hexadecimal bits")
}

fn coefficients(fields: &mut SplitWhitespace<'_>) -> GalileoNequickCoeffs {
    GalileoNequickCoeffs {
        ai0: number(fields),
        ai1: number(fields),
        ai2: number(fields),
    }
}

fn ray_eval(fields: &mut SplitWhitespace<'_>) -> NequickGRayEval {
    NequickGRayEval {
        month: number(fields),
        utc_hours: number(fields),
        station_lon_deg: number(fields),
        station_lat_deg: number(fields),
        station_height_m: number(fields),
        satellite_lon_deg: number(fields),
        satellite_lat_deg: number(fields),
        satellite_height_m: number(fields),
    }
}

#[test]
fn modip_matches_jrc() {
    for (name, mut fields) in jrc_cases("modip") {
        let station = Position::new(number(&mut fields), number(&mut fields), 0.0);
        let actual = modip_degree(station.lon.deg, station.lat.deg);
        assert_eq!(actual.to_bits(), bits(&mut fields), "{name}");
    }
}

#[test]
fn effective_ionisation_level_matches_jrc() {
    for (name, mut fields) in jrc_cases("az") {
        let coeffs = coefficients(&mut fields);
        let actual = effective_ionisation_level_sfu(&coeffs, number(&mut fields));
        assert_eq!(actual.to_bits(), bits(&mut fields), "{name}");
    }
}

#[test]
fn overflowing_ionisation_polynomial_preserves_cancellation() {
    for mut fields in rows(FLUX) {
        let name = fields.next().expect("case name");
        let coeffs = coefficients(&mut fields);
        let actual = effective_ionisation_level_sfu(&coeffs, number(&mut fields));
        assert_eq!(actual.to_bits(), bits(&mut fields), "{name}");
    }
}

#[test]
fn ray_perigee_and_azimuth_match_jrc() {
    for (name, mut fields) in jrc_cases("ray") {
        let mut position = || {
            Position::new(
                number(&mut fields),
                number(&mut fields),
                number(&mut fields),
            )
        };
        let ray = RayGeometry::new(&position(), &position()).expect("valid ray");
        assert!(!ray.is_vertical, "{name}");
        for (component, actual) in [
            ("perigee radius", ray.perigee_radius_km),
            ("azimuth sine", ray.azimuth_sin),
            ("azimuth cosine", ray.azimuth_cos),
            ("perigee latitude", ray.perigee_lat.deg),
            ("perigee longitude", ray.perigee_lon.deg),
            ("receiver distance", ray.receiver_distance_km),
            ("satellite distance", ray.satellite_distance_km),
        ] {
            assert_eq!(actual.to_bits(), bits(&mut fields), "{name}: {component}");
        }
    }
}

#[test]
fn slant_tec_matches_jrc() {
    for (name, mut fields) in jrc_cases("tec") {
        let coeffs = coefficients(&mut fields);
        let ray = ray_eval(&mut fields);
        let actual = nequick_g_stec_tecu(&coeffs, &ray).expect("valid ray");
        assert_eq!(actual.to_bits(), bits(&mut fields), "{name}");
    }
}

#[test]
fn descending_tec_is_the_negated_jrc_integral() {
    // Each ray descends from the receiver to a satellite short of the closest
    // point to the Earth's centre, with both heights in one integration band.
    // JRC's positive slant distances, or heights on a vertical ray, sample
    // exactly this path, and JRC integrates it in the segment and tolerance it
    // gives the reverse ray. Integrating from the receiver down to the
    // satellite leaves the sign as the only defect of JRC's result.
    for (name, mut fields) in jrc_cases("tec_descending") {
        let coeffs = coefficients(&mut fields);
        let ray = ray_eval(&mut fields);
        let jrc = f64::from_bits(bits(&mut fields));
        assert!(jrc < 0.0, "{name}: JRC {jrc}");
        let actual = nequick_g_stec_tecu(&coeffs, &ray).expect("valid ray");
        assert_eq!(actual.to_bits(), (-jrc).to_bits(), "{name}: {actual}");
    }
}

#[test]
fn inbound_tec_matches_cartesian_chord_integral() {
    // JRC's unsigned slant distances drop the leg before the closest point,
    // and JRC integrates a descending ray that crosses a breakpoint as one
    // segment at the tolerance it picks for the satellite height. The
    // reference integrates JRC's electron density along the chord with
    // composite Simpson's rule, converged within 1e-8 relative. The adaptive
    // Gauss-Kronrod integrator accepts a panel once |K15 - G7| is within the
    // segment tolerance relative to K15, or absolutely; the absolute test adds
    // under 1e-15 relative per panel at these electron contents. Taking |K15 - G7|
    // as each panel's error bounds the relative error of the sum by the
    // largest segment tolerance on the path: TOLERANCE_LOW below 1000 km and
    // TOLERANCE_HIGH above.
    for (name, mut fields) in jrc_cases("tec_chord") {
        let coeffs = coefficients(&mut fields);
        let ray = ray_eval(&mut fields);
        let expected = f64::from_bits(bits(&mut fields));
        let actual = nequick_g_stec_tecu(&coeffs, &ray).expect("valid ray");
        let highest_km = 1e-3 * ray.station_height_m.max(ray.satellite_height_m);
        let tolerance = if highest_km > FIRST_POINT_KM {
            TOLERANCE_HIGH
        } else {
            TOLERANCE_LOW
        };
        let relative_error = (actual / expected - 1.0).abs();
        assert!(
            relative_error <= tolerance + 1e-8,
            "{name}: actual {actual}, expected {expected}, relative error {relative_error}"
        );
    }
}

#[test]
fn inbound_tec_regression_lock() {
    // Regression lock: bits of this implementation for the chord cases. JRC
    // drops the leg before the closest point and splits no descending ray at
    // the breakpoints it crosses; a satellite at 2000 km below a receiver
    // above it is one JRC segment at the tolerance below that breakpoint.
    let locked = [
        ("equatorial", 0x4013_38f7_7555_b5e7_u64),
        ("across_breakpoints", 0x4036_3376_c3ef_4d2e),
        ("descending", 0x400f_6426_26c3_c701),
        ("over_pole", 0x400d_c0bc_848c_a47d),
        ("descending_across_bands", 0x4007_190c_0336_24c8),
        ("descending_to_2000", 0x3ff0_a732_3f77_6cc6),
    ];
    let cases: Vec<_> = jrc_cases("tec_chord").collect();
    assert_eq!(cases.len(), locked.len());
    for ((name, mut fields), (locked_name, expected)) in cases.into_iter().zip(locked) {
        assert_eq!(name, locked_name);
        let coeffs = coefficients(&mut fields);
        let ray = ray_eval(&mut fields);
        let actual = nequick_g_stec_tecu(&coeffs, &ray).expect("valid ray");
        assert_eq!(actual.to_bits(), expected, "{name}");
    }
}

#[test]
fn delay_matches_the_rounded_dispersive_relation() {
    for mut fields in rows(DELAYS) {
        let name = fields.next().expect("case name");
        let frequency = number(&mut fields);
        let mut inputs = ray_inputs(name);
        let coeffs = coefficients(&mut inputs);
        let ray = ray_eval(&mut inputs);
        let actual = nequick_g_delay_m(&coeffs, &ray, frequency).expect("valid delay");
        assert_eq!(
            actual.to_bits(),
            bits(&mut fields),
            "{name} at {frequency} Hz"
        );
    }
}

fn ray_inputs(name: &str) -> SplitWhitespace<'static> {
    jrc_cases("tec")
        .find_map(|(label, fields)| (label == name).then_some(fields))
        .expect("named ray")
}

#[test]
fn sub_surface_ray_is_rejected() {
    let mut inputs = ray_inputs("colocated");
    let coeffs = coefficients(&mut inputs);
    let origin = ray_eval(&mut inputs);
    for ray in [
        NequickGRayEval {
            station_height_m: -3_000_000.0,
            satellite_lat_deg: 90.0,
            satellite_height_m: 2_000_000.0,
            ..origin
        },
        NequickGRayEval {
            station_height_m: 1.0e200,
            satellite_lon_deg: 180.0,
            satellite_height_m: 1.0e200,
            ..origin
        },
    ] {
        assert!(matches!(
            nequick_g_stec_tecu(&coeffs, &ray),
            Err(Error::InvalidInput(_))
        ));
    }
}

#[test]
fn nonpositive_endpoint_radius_is_rejected() {
    let mut inputs = ray_inputs("short_low_flux");
    let coeffs = coefficients(&mut inputs);
    let ray = ray_eval(&mut inputs);
    for station_height_m in [-EARTH_RADIUS_KM * 1e3, -7.0e6] {
        let ray = NequickGRayEval {
            station_height_m,
            ..ray
        };
        assert!(matches!(
            nequick_g_stec_tecu(&coeffs, &ray),
            Err(Error::InvalidInput(_))
        ));
    }
}

#[test]
fn vertical_and_near_vertical_obstruction_is_rejected() {
    let mut inputs = ray_inputs("negative_zero");
    let coeffs = coefficients(&mut inputs);
    let surface = ray_eval(&mut inputs);
    for ray in [
        NequickGRayEval {
            satellite_height_m: -500.0,
            ..surface
        },
        NequickGRayEval {
            satellite_lon_deg: 1e-6,
            ..surface
        },
    ] {
        assert!(matches!(
            nequick_g_stec_tecu(&coeffs, &ray),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            nequick_g_delay_m(&coeffs, &ray, GALILEO_E1_HZ),
            Err(Error::InvalidInput(_))
        ));
    }
}

#[test]
fn descending_vertical_tec_across_bands_matches_the_reverse_ray() {
    // JRC integrates a descending vertical ray downwards in one segment and
    // returns negative TEC. When the path crosses a breakpoint, the reverse JRC
    // ray covers it with the same profile and splits it at that breakpoint.
    let mut reversed = 0;
    for (name, mut fields) in jrc_cases("tec") {
        let coeffs = coefficients(&mut fields);
        let ascending = ray_eval(&mut fields);
        let same_column = ascending.station_lon_deg == ascending.satellite_lon_deg
            && ascending.station_lat_deg == ascending.satellite_lat_deg;
        if !same_column
            || ascending.station_height_m < 0.0
            || ascending.station_height_m >= ascending.satellite_height_m
        {
            continue;
        }
        let descending = NequickGRayEval {
            station_height_m: ascending.satellite_height_m,
            satellite_height_m: ascending.station_height_m,
            ..ascending
        };
        if descent_integrates_as_reverse(
            1e-3 * descending.station_height_m,
            1e-3 * descending.satellite_height_m,
        ) {
            continue;
        }
        let actual = nequick_g_stec_tecu(&coeffs, &descending).expect("valid ray");
        assert_eq!(actual.to_bits(), bits(&mut fields), "{name}");
        reversed += 1;
    }
    assert!(reversed >= 2, "only {reversed} vertical cases");
}

#[test]
fn slant_ray_with_overflowing_squared_distance_has_finite_tec() {
    // JRC's squared slant distances overflow to infinity here. Regression
    // lock: bits of this implementation, dominated by the topside density
    // floor 4 * 1.8049e-35 * NmF2 over a path of about 1e197 km.
    let mut inputs = ray_inputs("high_1");
    let coeffs = coefficients(&mut inputs);
    let ray = NequickGRayEval {
        satellite_height_m: 1.0e200,
        ..ray_eval(&mut inputs)
    };
    let actual = nequick_g_stec_tecu(&coeffs, &ray).expect("valid ray");
    assert_eq!(actual.to_bits(), 0x6180_8ca5_620f_090e, "{actual}");
}

#[test]
fn rejects_invalid_inputs_and_overflowing_delay() {
    let mut inputs = ray_inputs("high_1");
    let coeffs = coefficients(&mut inputs);
    let ray = ray_eval(&mut inputs);

    for invalid in [
        NequickGRayEval { month: 13, ..ray },
        NequickGRayEval {
            utc_hours: 25.0,
            ..ray
        },
        NequickGRayEval {
            station_lat_deg: 91.0,
            ..ray
        },
        NequickGRayEval {
            satellite_height_m: f64::NAN,
            ..ray
        },
        NequickGRayEval {
            satellite_height_m: -7_000_000.0,
            ..ray
        },
    ] {
        assert!(nequick_g_stec_tecu(&coeffs, &invalid).is_err());
    }
    for frequency in [-1.0, 0.0, f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        assert!(nequick_g_delay_m(&coeffs, &ray, frequency).is_err());
    }
}

/// The Galileo single-frequency correction uses NeQuick-G and never falls back
/// to the GPS Klobuchar model.
#[test]
fn galileo_single_frequency_path_uses_nequick_g_not_klobuchar() {
    let mut inputs = ray_inputs("high_1");
    let coeffs = coefficients(&mut inputs);
    let ray = ray_eval(&mut inputs);
    let nequick_delay = nequick_g_delay_m(&coeffs, &ray, GALILEO_E1_HZ).expect("valid ray");

    // The compact broadcast-driven Galileo entry also consumes the Galileo
    // coefficients (not GPS alpha/beta).
    let galileo_compact = galileo_nequick_g_native(
        &coeffs,
        super::super::GalileoNequickEval {
            lat_deg: ray.station_lat_deg,
            // the compact helper takes longitude in [-180, 180]
            lon_deg: ray.station_lon_deg - 360.0,
            el_deg: 40.0,
            t_gal_s: SECONDS_PER_HOUR * ray.utc_hours,
            day_of_year: 101.0,
            frequency_hz: GALILEO_E1_HZ,
        },
    )
    .expect("valid compact Galileo eval");

    // A GPS Klobuchar delay for a comparable observation uses entirely different
    // coefficients; the Galileo correction must not collapse onto it.
    let klobuchar = klobuchar_native(
        &super::super::KlobucharParams {
            alpha: [1.0e-8, 0.0, 0.0, 0.0],
            beta: [90_000.0, 0.0, 0.0, 0.0],
        },
        ray.station_lat_deg,
        ray.station_lon_deg - 360.0,
        0.0,
        40.0,
        SECONDS_PER_HOUR * ray.utc_hours,
        GALILEO_E1_HZ,
    )
    .expect("valid Klobuchar eval");

    assert!(galileo_compact > 0.0);
    assert!(
        (nequick_delay - klobuchar).abs() > 1.0e-3,
        "NeQuick-G delay {nequick_delay} must differ from Klobuchar {klobuchar}"
    );
}
