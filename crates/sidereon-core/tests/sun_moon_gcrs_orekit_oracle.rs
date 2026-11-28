#![cfg(sidereon_repo_tests)]
//! IERS 2010 mean-of-date rotations and analytic Sun and Moon accuracy.

//! The bodies. The analytic series are the low-precision formulae of the
//! Astronomical Almanac (sections C and D) in the form Montenbruck & Gill,
//! "Satellite Orbits" (2000), 3.3.2 and 3.3.3, present them. Their published
//! accuracy is the bound:
//!
//! - Sun: 0.01 deg from 1950 to 2050 for the apparent place the formula's mean
//!   longitude (corrected for aberration) describes. DE440 positions are
//!   geometric, so the bound adds the 20.5 arcsec annual aberration:
//!   `0.01 deg + 20.5 arcsec = 0.0157 deg`. The largest error here is 0.0102 deg
//!   (2041-10-02).
//! - Moon: errors "rarely exceed" 0.3 deg in ecliptic longitude and 0.2 deg in
//!   latitude, and 0.2 Earth radii in distance. The angle bound combines the
//!   two directions, `hypot(0.3, 0.2) = 0.3606 deg`; the distance bound is
//!   `0.2 * 6378.137 km`. The largest angle here is 0.346 deg (2026-11-27,
//!   where the longitude error alone is 0.335 deg), the largest distance error
//!   1087 km.
//!
//! Interpreting the mean-of-date vectors as GCRS puts the Sun 0.367 to 0.372 deg off
//! through November 2026, more than twenty times the Sun bound, and the Moon
//! outside its bound on six of the fifteen days sampled that month.

use serde::Deserialize;
use sidereon_core::astro::bodies::sun_moon::{
    sun_moon_eci, sun_moon_gcrs, sun_moon_gcrs_at, sun_moon_gcrs_at_tdb_seconds, SunMoon,
};
use sidereon_core::astro::constants::time::{DAYS_PER_JULIAN_CENTURY, SECONDS_PER_DAY};
use sidereon_core::astro::frames::transforms::{
    gcrs_to_mean_of_date_matrix, gcrs_to_mean_of_date_vector, mean_of_date_to_gcrs_matrix,
    mean_of_date_to_gcrs_vector,
};
use sidereon_core::astro::time::{TimeScale, TimeScales};

const FIXTURE_JSON: &str = include_str!("fixtures/bodies/sun_moon_gcrs_orekit.json");

/// Sun: Astronomical Almanac low-precision accuracy plus the annual aberration
/// the geometric DE440 position does not contain (see the module docs).
const SUN_BOUND_DEG: f64 = 0.01 + 20.5 / 3600.0;
/// Moon: Astronomical Almanac 0.3 deg in longitude and 0.2 deg in latitude.
const MOON_BOUND_DEG: f64 = 0.360_555_127_546_398_9;
/// Moon: Astronomical Almanac 0.2 Earth radii in distance.
const MOON_DISTANCE_BOUND_M: f64 = 0.2 * 6_378_137.0;

#[derive(Debug, Deserialize)]
struct FixtureSource {
    generator: String,
    java: String,
    orekit: String,
    hipparchus: String,
    orekit_data_commit: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    #[serde(rename = "_source")]
    source: FixtureSource,
    vectors: [[Bits; 3]; 4],
    epochs: Vec<Epoch>,
}

#[derive(Debug, Deserialize)]
struct Epoch {
    set: String,
    tt: (i32, i32, i32, i32, i32, f64),
    tt_seconds: Bits,
    tdb_seconds: Bits,
    mod_to_gcrf: [[Bits; 3]; 4],
    gcrf_to_mod: [[Bits; 3]; 4],
    mod_to_gcrf_matrix: [[Bits; 3]; 3],
    gcrf_to_mod_matrix: [[Bits; 3]; 3],
    sun_gcrf_rotated_m: [Bits; 3],
    moon_gcrf_rotated_m: [Bits; 3],
    sun_mod_rotated_m: [Bits; 3],
    moon_mod_rotated_m: [Bits; 3],
    sun_gcrf_m: [Bits; 3],
    moon_gcrf_m: [Bits; 3],
    sun_mod_m: [Bits; 3],
    moon_mod_m: [Bits; 3],
}

impl Epoch {
    fn time_scales(&self) -> TimeScales {
        let (year, month, day, hour, minute, second) = self.tt;
        TimeScales::from_scale(TimeScale::Tt, year, month, day, hour, minute, second)
            .expect("TT calendar epoch")
    }

    fn tt_centuries(&self) -> f64 {
        self.tt_seconds.0 * (1.0 / (DAYS_PER_JULIAN_CENTURY * SECONDS_PER_DAY))
    }
}

fn fixture() -> Fixture {
    serde_json::from_str(FIXTURE_JSON).expect("Sun/Moon GCRS Orekit fixture")
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn angle_deg(a: [f64; 3], b: [f64; 3]) -> f64 {
    let cross = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    libm::atan2(norm(cross), dot(a, b)).to_degrees()
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(try_from = "&str")]
struct Bits(f64);

impl TryFrom<&str> for Bits {
    type Error = std::num::ParseIntError;

    fn try_from(hex: &str) -> Result<Self, Self::Error> {
        u64::from_str_radix(hex.trim_start_matches("0x"), 16).map(|bits| Self(f64::from_bits(bits)))
    }
}

fn assert_bits(actual: [f64; 3], expected: [Bits; 3], label: impl std::fmt::Debug) {
    assert_eq!(
        actual.map(f64::to_bits),
        expected.map(|x| x.0.to_bits()),
        "{label:?}"
    );
}

#[test]
fn fixture_records_the_pinned_oracle_and_spans_1990_to_2050() {
    let fixture = fixture();
    assert_eq!(fixture.source.orekit, "13.1.10");
    assert_eq!(fixture.source.hipparchus, "4.0.3");
    assert_eq!(
        fixture.source.generator,
        "crates/sidereon-core/fixtures-generators/orekit_sun_moon_gcrs_oracle/generate.sh"
    );
    assert!(!fixture.source.java.is_empty());
    assert_eq!(
        fixture.source.orekit_data_commit,
        "2d6edc9118983d95c51303df05db16ada90b7ee2"
    );
    assert_eq!(fixture.epochs.len(), 76);
    let years: Vec<i32> = fixture.epochs.iter().map(|e| e.tt.0).collect();
    assert_eq!(years.iter().min(), Some(&1990));
    assert_eq!(years.iter().max(), Some(&2050));
    assert_eq!(
        fixture
            .epochs
            .iter()
            .filter(|e| e.set == "month_2026")
            .count(),
        15
    );
}

#[test]
fn mean_of_date_rotations_match_orekit_in_both_directions() {
    let fixture = fixture();
    for epoch in &fixture.epochs {
        let ts = epoch.time_scales();
        let to_gcrs = mean_of_date_to_gcrs_matrix(&ts).unwrap();
        let to_mod = gcrs_to_mean_of_date_matrix(&ts).unwrap();
        for i in 0..3 {
            assert_bits(
                to_gcrs[i],
                epoch.mod_to_gcrf_matrix[i],
                (epoch.tt, "MOD to GCRF matrix", i),
            );
            assert_bits(
                to_mod[i],
                epoch.gcrf_to_mod_matrix[i],
                (epoch.tt, "GCRF to MOD matrix", i),
            );
        }
        for (i, vector) in fixture.vectors.iter().enumerate() {
            let v = vector.map(|x| x.0);
            assert_bits(
                mean_of_date_to_gcrs_vector(v, &ts).unwrap(),
                epoch.mod_to_gcrf[i],
                (epoch.tt, "MOD to GCRF", i),
            );
            assert_bits(
                gcrs_to_mean_of_date_vector(v, &ts).unwrap(),
                epoch.gcrf_to_mod[i],
                (epoch.tt, "GCRF to MOD", i),
            );
        }
        for (mod_m, gcrf_m, mod_rotated, gcrf_rotated) in [
            (
                epoch.sun_mod_m,
                epoch.sun_gcrf_m,
                epoch.sun_mod_rotated_m,
                epoch.sun_gcrf_rotated_m,
            ),
            (
                epoch.moon_mod_m,
                epoch.moon_gcrf_m,
                epoch.moon_mod_rotated_m,
                epoch.moon_gcrf_rotated_m,
            ),
        ] {
            assert_bits(
                mean_of_date_to_gcrs_vector(mod_m.map(|x| x.0), &ts).unwrap(),
                gcrf_rotated,
                epoch.tt,
            );
            assert_bits(
                gcrs_to_mean_of_date_vector(gcrf_m.map(|x| x.0), &ts).unwrap(),
                mod_rotated,
                epoch.tt,
            );
        }
    }
}

fn assert_within_series_accuracy(epoch: &Epoch, label: &str, bodies: SunMoon) {
    let sun_deg = angle_deg(bodies.sun, epoch.sun_gcrf_m.map(|x| x.0));
    assert!(
        sun_deg <= SUN_BOUND_DEG,
        "{:?} {label}: Sun {sun_deg} deg from DE440 (bound {SUN_BOUND_DEG})",
        epoch.tt
    );
    let moon_deg = angle_deg(bodies.moon, epoch.moon_gcrf_m.map(|x| x.0));
    assert!(
        moon_deg <= MOON_BOUND_DEG,
        "{:?} {label}: Moon {moon_deg} deg from DE440 (bound {MOON_BOUND_DEG})",
        epoch.tt
    );
    let moon_distance_m = (norm(bodies.moon) - norm(epoch.moon_gcrf_m.map(|x| x.0))).abs();
    assert!(
        moon_distance_m <= MOON_DISTANCE_BOUND_M,
        "{:?} {label}: Moon distance off by {moon_distance_m} m",
        epoch.tt
    );
}

#[test]
fn gcrs_sun_and_moon_stay_within_the_series_accuracy_against_de440() {
    let fixture = fixture();
    let (mut sun_max, mut moon_max) = (0.0_f64, 0.0_f64);
    for epoch in &fixture.epochs {
        let gcrs = sun_moon_gcrs(epoch.tt_centuries()).expect("sun_moon_gcrs");
        assert_within_series_accuracy(epoch, "sun_moon_gcrs", gcrs);
        let calendar_gcrs = sun_moon_gcrs_at(&epoch.time_scales()).expect("sun_moon_gcrs_at");
        assert_bits(calendar_gcrs.sun, gcrs.sun.map(Bits), epoch.tt);
        assert_bits(calendar_gcrs.moon, gcrs.moon.map(Bits), epoch.tt);
        assert_within_series_accuracy(
            epoch,
            "sun_moon_gcrs_at_tdb_seconds",
            sun_moon_gcrs_at_tdb_seconds(epoch.tdb_seconds.0)
                .expect("sun_moon_gcrs_at_tdb_seconds"),
        );
        sun_max = sun_max.max(angle_deg(gcrs.sun, epoch.sun_gcrf_m.map(|x| x.0)));
        moon_max = moon_max.max(angle_deg(gcrs.moon, epoch.moon_gcrf_m.map(|x| x.0)));

        let mean = sun_moon_eci(epoch.tt_centuries()).expect("sun_moon_eci");
        for (mod_error, gcrs_error, bound) in [
            (
                angle_deg(mean.sun, epoch.sun_mod_m.map(|x| x.0)),
                angle_deg(gcrs.sun, epoch.sun_gcrf_m.map(|x| x.0)),
                SUN_BOUND_DEG,
            ),
            (
                angle_deg(mean.moon, epoch.moon_mod_m.map(|x| x.0)),
                angle_deg(gcrs.moon, epoch.moon_gcrf_m.map(|x| x.0)),
                MOON_BOUND_DEG,
            ),
        ] {
            assert!(mod_error <= bound);
            // Rotating both vectors preserves their angular separation.
            assert!(
                (mod_error - gcrs_error).abs() <= 1.0e-10,
                "{:?}: MOD {mod_error} deg vs GCRS {gcrs_error} deg",
                epoch.tt
            );
        }
    }
    // The largest errors, as the module docs state them.
    assert!((sun_max - 0.0102).abs() < 0.0001, "Sun {sun_max} deg");
    assert!((moon_max - 0.346).abs() < 0.001, "Moon {moon_max} deg");
}

#[test]
fn mean_of_date_vectors_read_as_gcrs_break_the_bound_at_2026() {
    let fixture = fixture();
    let mut moon_outside = 0;
    for epoch in fixture.epochs.iter().filter(|e| e.set == "month_2026") {
        let mean = sun_moon_eci(epoch.tt_centuries()).expect("sun_moon_eci");
        let sun_deg = angle_deg(mean.sun, epoch.sun_gcrf_m.map(|x| x.0));
        assert!(
            sun_deg > SUN_BOUND_DEG && (0.36..0.38).contains(&sun_deg),
            "{:?}: mean-of-date Sun read as GCRS is {sun_deg} deg from DE440",
            epoch.tt
        );
        if angle_deg(mean.moon, epoch.moon_gcrf_m.map(|x| x.0)) > MOON_BOUND_DEG {
            moon_outside += 1;
        }
        // The GCRS vectors at the same epoch are inside both bounds.
        let gcrs = sun_moon_gcrs(epoch.tt_centuries()).expect("sun_moon_gcrs");
        assert!(angle_deg(gcrs.sun, epoch.sun_gcrf_m.map(|x| x.0)) <= SUN_BOUND_DEG);
        assert!(angle_deg(gcrs.moon, epoch.moon_gcrf_m.map(|x| x.0)) <= MOON_BOUND_DEG);
    }
    assert_eq!(moon_outside, 6, "2026 days with the Moon outside its bound");
}
