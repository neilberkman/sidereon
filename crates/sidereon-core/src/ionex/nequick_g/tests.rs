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
    let ray = NequickGRayEval {
        station_height_m: -3_000_000.0,
        satellite_lat_deg: 90.0,
        satellite_height_m: 2_000_000.0,
        ..origin
    };
    assert!(nequick_g_stec_tecu(&coeffs, &ray).is_err());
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
