#![cfg(sidereon_repo_tests)]
//! Earth and Moon apparent-disc occultation and radiation pressure.

use nalgebra::Vector3;
use serde::Deserialize;
use sidereon_core::astro::bodies::sun_moon::sun_moon_gcrs_at_tdb_seconds;
use sidereon_core::astro::constants::{
    astro::{IAU_2015_SOLAR_RADIUS_KM, MOON_RADIUS_KM},
    earth::MEAN_EARTH_RADIUS_KM,
    units::M_PER_KM,
};
use sidereon_core::astro::events::eclipse::{
    moon_shadow_fraction, orekit_earth_lighting_ratio_m, orekit_earth_moon_lighting_ratio_m,
    orekit_earth_moon_shadow_fraction_m, orekit_moon_lighting_ratio_m,
    shadow_fraction_with_model_and_moon, EarthShadowModel, WGS84_FLATTENING,
};
use sidereon_core::astro::forces::{EarthRadiationPressure, ForceModel, SolarRadiationPressure};
use sidereon_core::astro::propagator::api::PropagationContext;
use sidereon_core::astro::state::CartesianState;
use sidereon_core::astro::time::civil::j2000_seconds;

const FIXTURE_JSON: &str = include_str!("fixtures/eclipse/moon_eclipse_orekit.json");

#[derive(Debug, Deserialize)]
struct FixtureSource {
    generator: String,
    java: String,
    orekit: String,
    hipparchus: String,
    orekit_data_commit: String,
}

#[derive(Debug, Deserialize)]
struct EclipseCase {
    name: String,
    kind: String,
    earth_flattening: Bits,
    sat_m: [Bits; 3],
    sun_m: [Bits; 3],
    moon_m: [Bits; 3],
    lighting_earth: Bits,
    lighting_moon: Bits,
    shadow_moon: Bits,
    lighting_earth_and_moon: Bits,
    shadow_earth_and_moon: Bits,
    acceleration_m_s2: [Bits; 3],
    acceleration_km_s2: [Bits; 3],
    clear_moon_m: [Bits; 3],
    lighting_earth_with_clear_moon: Bits,
    shadow_earth_with_clear_moon: Bits,
    acceleration_with_clear_moon_m_s2: [Bits; 3],
    acceleration_with_clear_moon_km_s2: [Bits; 3],
    earth_angles: [Bits; 3],
    moon_angles: [Bits; 3],
    mutual_angles: [Bits; 3],
    reference_lighting_earth: String,
    reference_lighting_moon: String,
}

#[derive(Debug, Deserialize)]
struct EclipseFixture {
    _source: FixtureSource,
    sun_radius_m: Bits,
    earth_radius_m: Bits,
    moon_radius_m: Bits,
    wgs84_flattening: Bits,
    d_ref_m: Bits,
    p_ref_n_m2: Bits,
    cr: Bits,
    area_m2: Bits,
    mass_kg: Bits,
    constructed: Vec<EclipseCase>,
    de440: Vec<EclipseCase>,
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

impl EclipseCase {
    fn positions_m(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        (
            self.sat_m.map(|v| v.0),
            self.sun_m.map(|v| v.0),
            self.moon_m.map(|v| v.0),
        )
    }

    fn positions_km(&self) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let (sat, sun, moon) = self.positions_m();
        (to_km(sat), to_km(sun), to_km(moon))
    }

    fn model(&self) -> EarthShadowModel {
        earth_model(self.earth_flattening.0)
    }

    fn has_mutual_occultation(&self) -> bool {
        let [sep, limb, occ] = self.mutual_angles.map(|v| v.0);
        self.lighting_earth.0 != 0.0
            && self.lighting_moon.0 != 0.0
            && self.lighting_moon.0 != 1.0
            && sep - limb - occ < -1.0e-10
    }
}

fn load_fixture() -> EclipseFixture {
    serde_json::from_str(FIXTURE_JSON).expect("parse Orekit moon eclipse fixture")
}

fn to_km(v_m: [f64; 3]) -> [f64; 3] {
    [v_m[0] / M_PER_KM, v_m[1] / M_PER_KM, v_m[2] / M_PER_KM]
}

fn earth_model(flattening: f64) -> EarthShadowModel {
    if flattening == 0.0 {
        EarthShadowModel::Spherical
    } else {
        EarthShadowModel::Wgs84Oblate
    }
}

/// 16-point Gauss-Legendre nodes and weights on `[-1, 1]`.
const GL16_NODES: [f64; 8] = [
    0.095_012_509_837_637_44,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_37,
    0.617_876_244_402_643_8,
    0.755_404_408_355_003,
    0.865_631_202_387_831_8,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];

const GL16_WEIGHTS: [f64; 8] = [
    0.189_450_610_455_068_5,
    0.182_603_415_044_923_58,
    0.169_156_519_395_002_54,
    0.149_595_988_816_576_73,
    0.124_628_971_255_533_87,
    0.095_158_511_682_492_78,
    0.062_253_523_938_647_89,
    0.027_152_459_411_754_095,
];

/// Independent high-precision numerical quadrature of
/// `Area(D_S ∩ (D_E ∪ D_M)) / (pi * a^2)` using piecewise 16-point
/// Gauss-Legendre integration in `x ∈ [-a, a]` with a `sin^2` endpoint
/// substitution on every subinterval to remove `sqrt(r^2 - (x - cx)^2)`
/// derivative singularities at circle edges.
fn independent_union_shadow_quadrature(
    a: f64,
    b_e: f64,
    c_e: f64,
    b_m: f64,
    c_m: f64,
    cos_psi: f64,
    sin_psi: f64,
) -> f64 {
    let mx = c_m * cos_psi;
    let my = c_m * sin_psi;

    let mut breaks = vec![-a, a];
    for &(cx, r) in &[(c_e, b_e), (mx, b_m)] {
        for x in [cx - r, cx + r] {
            if x > -a && x < a {
                breaks.push(x);
            }
        }
    }
    // Pairwise circle-circle intersection x-coordinates (cancellation-free
    // when one radius is much larger than the other, e.g. Earth vs Sun/Moon).
    let circles = [(0.0, 0.0, a), (c_e, 0.0, b_e), (mx, my, b_m)];
    for i in 0..3 {
        for j in (i + 1)..3 {
            // Put the smaller circle first so `x1` and `along` stay small and
            // `x1 + along * ux` never cancels against a large Earth disc.
            let ((x1, y1, r1), (x2, y2, r2)) = if circles[i].2 <= circles[j].2 {
                (circles[i], circles[j])
            } else {
                (circles[j], circles[i])
            };
            let dx = x2 - x1;
            let dy = y2 - y1;
            let d = libm::hypot(dx, dy);
            if d > 0.0 && d < r1 + r2 && d > (r1 - r2).abs() {
                let along = ((d - r2) * (d + r2) + r1 * r1) / (2.0 * d);
                let h = ((r1 - along) * (r1 + along)).max(0.0).sqrt();
                let ux = dx / d;
                let uy = dy / d;
                let px = x1 + along * ux;
                for sign in [-1.0, 1.0] {
                    let ix = px - sign * h * uy;
                    if ix > -a && ix < a {
                        breaks.push(ix);
                    }
                }
            }
        }
    }
    breaks.sort_by(|u, v| u.total_cmp(v));
    breaks.dedup_by(|u, v| (*u - *v).abs() <= 1.0e-15 * a);

    let slice_len = |x: f64| -> f64 {
        let ys = ((a - x) * (a + x)).max(0.0).sqrt();
        let mut segs = [(0.0, 0.0); 2];
        let mut count = 0;

        let de = (x - c_e).abs();
        if de < b_e {
            let ye = ((b_e - de) * (b_e + de)).max(0.0).sqrt();
            let lo = (-ys).max(-ye);
            let hi = ys.min(ye);
            if hi > lo {
                segs[count] = (lo, hi);
                count += 1;
            }
        }
        let dm = (x - mx).abs();
        if dm < b_m {
            let ym = ((b_m - dm) * (b_m + dm)).max(0.0).sqrt();
            let lo = (-ys).max(my - ym);
            let hi = ys.min(my + ym);
            if hi > lo {
                segs[count] = (lo, hi);
                count += 1;
            }
        }
        match count {
            0 => 0.0,
            1 => segs[0].1 - segs[0].0,
            _ => {
                if segs[0].0 > segs[1].0 {
                    segs.swap(0, 1);
                }
                if segs[1].0 <= segs[0].1 {
                    segs[0].1.max(segs[1].1) - segs[0].0
                } else {
                    (segs[0].1 - segs[0].0) + (segs[1].1 - segs[1].0)
                }
            }
        }
    };

    // Map x-breakpoints to theta = acos(-x / a) in [0, pi], so x = -a cos(theta)
    // and sqrt(a^2 - x^2) = a sin(theta) has no branch point at x = ±a.
    // Integrate each smooth subinterval [ta, tb] split into 16 sub-panels using
    // u in [0, pi/2], theta = t0 + (t1 - t0) * sin^2(u), which also regularizes
    // Earth/Moon edge square-root singularities.
    let theta_breaks: Vec<f64> = breaks
        .iter()
        .map(|&x| libm::acos((-x / a).clamp(-1.0, 1.0)))
        .collect();
    const SUB_PANELS: usize = 16;
    let mut area = 0.0;
    for pair in theta_breaks.windows(2) {
        let ta = pair[0];
        let tb = pair[1];
        if tb <= ta {
            continue;
        }
        let half_u = std::f64::consts::FRAC_PI_4;
        for panel in 0..SUB_PANELS {
            let t0 = ta + (tb - ta) * (panel as f64) / (SUB_PANELS as f64);
            let t1 = ta + (tb - ta) * ((panel + 1) as f64) / (SUB_PANELS as f64);
            let span = t1 - t0;
            if span <= 0.0 {
                continue;
            }
            let mut sub = 0.0;
            for (&node, &weight) in GL16_NODES.iter().zip(GL16_WEIGHTS.iter()) {
                for sign in [-1.0, 1.0] {
                    let u = half_u * (1.0 + sign * node);
                    let s = libm::sin(u);
                    let theta = t0 + span * s * s;
                    let (sin_th, cos_th) = libm::sincos(theta);
                    let x = -a * cos_th;
                    let dx_du = a * sin_th * span * libm::sin(2.0 * u);
                    sub += weight * slice_len(x) * dx_du;
                }
            }
            area += half_u * sub;
        }
    }

    (area / (std::f64::consts::PI * a * a)).clamp(0.0, 1.0)
}

fn psi_cos_sin(sat: [f64; 3], sun: [f64; 3], moon: [f64; 3]) -> (f64, f64) {
    let to_sun = Vector3::from(sun) - Vector3::from(sat);
    let to_earth = -Vector3::from(sat);
    let to_moon = Vector3::from(moon) - Vector3::from(sat);
    let us = to_sun.normalize();
    let ue = to_earth.normalize();
    let um = to_moon.normalize();
    let de = ue - us * ue.dot(&us);
    let dm = um - us * um.dot(&us);
    if de.norm() > 0.0 && dm.norm() > 0.0 {
        let deu = de.normalize();
        let dmu = dm.normalize();
        (
            deu.dot(&dmu).clamp(-1.0, 1.0),
            deu.cross(&dmu).norm().min(1.0),
        )
    } else {
        (1.0, 0.0)
    }
}

#[test]
fn orekit_fixture_metadata_and_constants_match() {
    let fixture = load_fixture();
    assert_eq!(fixture._source.orekit, "13.1.10");
    assert_eq!(fixture._source.hipparchus, "4.0.3");
    assert_eq!(
        fixture._source.generator,
        "crates/sidereon-core/fixtures-generators/orekit_moon_eclipse_oracle/generate.sh"
    );
    assert!(!fixture._source.java.is_empty());
    assert!(
        fixture._source.orekit_data_commit.len() == 40
            && fixture
                ._source
                .orekit_data_commit
                .chars()
                .all(|c| c.is_ascii_hexdigit()),
        "orekit_data_commit must be a 40-char git SHA"
    );
    assert_eq!(
        fixture.sun_radius_m.0.to_bits(),
        (IAU_2015_SOLAR_RADIUS_KM * M_PER_KM).to_bits()
    );
    assert_eq!(
        fixture.earth_radius_m.0.to_bits(),
        (MEAN_EARTH_RADIUS_KM * M_PER_KM).to_bits()
    );
    assert_eq!(
        fixture.moon_radius_m.0.to_bits(),
        (MOON_RADIUS_KM * M_PER_KM).to_bits()
    );
    assert_eq!(
        fixture.wgs84_flattening.0.to_bits(),
        WGS84_FLATTENING.to_bits()
    );
    assert_eq!(fixture.constructed.len(), 169);
    assert_eq!(fixture.de440.len(), 38);
}

#[test]
fn masking_ratios_match_orekit() {
    // Independent 40-digit Montenbruck & Gill apparent-disc fractions.
    // With the cancellation-free Heron/atan2 lens area, single-body ratios
    // match the 40-digit reference to rounding (~1e-14, down from Orekit's
    // 1.17e-9 Earth / 8.41e-10 Moon error) and match Orekit bit-for-bit on
    // every sunlit (1.0) and umbra (0.0) case.
    const REF_TOL: f64 = 1.0e-13;
    const MOON_REF_TOL: f64 = 1.0e-13;

    let fixture = load_fixture();
    let mut exact_bits = 0usize;
    for case in fixture.constructed.iter().chain(&fixture.de440) {
        let (sat, sun, moon) = case.positions_m();
        let earth = orekit_earth_lighting_ratio_m(sat, sun, case.model()).unwrap();
        let lunar = orekit_moon_lighting_ratio_m(sat, sun, moon).unwrap();
        for (body, actual, expected, reference, tolerance) in [
            (
                "Earth",
                earth,
                case.lighting_earth,
                &case.reference_lighting_earth,
                REF_TOL,
            ),
            (
                "Moon",
                lunar,
                case.lighting_moon,
                &case.reference_lighting_moon,
                MOON_REF_TOL,
            ),
        ] {
            assert!(
                (0.0..=1.0).contains(&actual),
                "{} ({}): {body} ratio {actual} outside [0, 1]",
                case.name,
                case.kind
            );
            if expected.0 == 0.0 || expected.0 == 1.0 {
                exact_bits += 1;
                assert_eq!(
                    actual.to_bits(),
                    expected.0.to_bits(),
                    "{} ({}): {body}",
                    case.name,
                    case.kind
                );
            }
            let reference: f64 = reference.parse().unwrap();
            assert!(
                (actual - reference).abs() <= tolerance,
                "{} ({}): {body} reference {reference:.16} vs {actual:.16} (diff={:.3e})",
                case.name,
                case.kind,
                actual - reference
            );
        }
    }
    assert!(
        exact_bits > 150,
        "too few exact sunlit/umbra cases: {exact_bits}"
    );
}

#[test]
fn combined_shadow_and_acceleration_match_orekit() {
    let fixture = load_fixture();
    let base_srp = SolarRadiationPressure::with_pressure_and_spacecraft(
        fixture.cr.0,
        fixture.area_m2.0,
        fixture.mass_kg.0,
        fixture.p_ref_n_m2.0,
        fixture.d_ref_m.0,
    )
    .unwrap();

    let mut negative = 0;
    let mut overlap = 0;
    let mut exact_bits = 0usize;
    for case in fixture.constructed.iter().chain(&fixture.de440) {
        let (sat, sun, moon) = case.positions_m();
        let model = case.model();
        let srp = base_srp.with_earth_shadow_model(model);
        for (label, moon, lighting, shadow, acceleration) in [
            (
                "Moon",
                moon,
                case.lighting_earth_and_moon,
                case.shadow_earth_and_moon,
                case.acceleration_m_s2,
            ),
            (
                "clear Moon",
                case.clear_moon_m.map(|v| v.0),
                case.lighting_earth_with_clear_moon,
                case.shadow_earth_with_clear_moon,
                case.acceleration_with_clear_moon_m_s2,
            ),
        ] {
            let actual_lighting =
                orekit_earth_moon_lighting_ratio_m(sat, sun, moon, model).unwrap();
            let actual_shadow = orekit_earth_moon_shadow_fraction_m(sat, sun, moon, model).unwrap();
            let actual_accel = srp
                .acceleration_with_orekit_eclipse_m(sat.into(), sun.into(), moon.into())
                .unwrap();
            let actual = [actual_accel.x, actual_accel.y, actual_accel.z];
            assert_eq!(
                actual_shadow.to_bits(),
                (1.0 - actual_lighting).to_bits(),
                "{} ({}): {label} shadow identity",
                case.name,
                case.kind
            );
            if lighting.0 < 0.0 {
                // Orekit's mutual term exceeds the lit area; the ratio is bounded at 0.
                assert_eq!(
                    actual_lighting.to_bits(),
                    0.0_f64.to_bits(),
                    "{}",
                    case.name
                );
                assert_eq!(actual, [0.0; 3], "{}", case.name);
            } else if lighting.0 == 0.0 || lighting.0 == 1.0 {
                exact_bits += 1;
                assert_eq!(
                    actual_lighting.to_bits(),
                    lighting.0.to_bits(),
                    "{} ({}): {label} lighting",
                    case.name,
                    case.kind
                );
                assert_eq!(
                    actual_shadow.to_bits(),
                    shadow.0.to_bits(),
                    "{} ({}): {label} shadow",
                    case.name,
                    case.kind
                );
                assert_eq!(
                    actual.map(f64::to_bits),
                    acceleration.map(|v| v.0.to_bits()),
                    "{} ({}): {label} SRP",
                    case.name,
                    case.kind
                );
            } else {
                // Differs from Orekit only by Orekit's maskingRatio cancellation
                // (amplified by (alpha_earth/alpha_sun)^2 ~ 6e4 on LEO mutual-overlap cases).
                let rel_tol = if case.has_mutual_occultation() {
                    5.0e-4
                } else {
                    2.0e-9
                };
                assert!(
                    (actual_lighting - lighting.0).abs() <= rel_tol * lighting.0.abs().max(1.0),
                    "{} ({}): {label} lighting {actual_lighting:.17e} vs {:.17e}",
                    case.name,
                    case.kind,
                    lighting.0
                );
            }
        }
        overlap += usize::from(case.has_mutual_occultation());
        negative += usize::from(case.lighting_earth_and_moon.0 < 0.0);
    }
    assert_eq!(overlap, 62);
    assert_eq!(negative, 53);
    assert!(exact_bits > 100);
}

#[test]
fn default_shadow_and_srp_match_orekit_without_mutual_subtraction() {
    let fixture = load_fixture();
    let base_srp = SolarRadiationPressure::with_pressure_and_spacecraft(
        fixture.cr.0,
        fixture.area_m2.0,
        fixture.mass_kg.0,
        fixture.p_ref_n_m2.0,
        fixture.d_ref_m.0,
    )
    .unwrap();

    let mut overlaps = 0;
    let mut disjoint = 0;
    let mut exact_bits = 0usize;
    for case in fixture.constructed.iter().chain(&fixture.de440) {
        let (sat, sun, moon) = case.positions_km();
        let (sat_m, sun_m, moon_m) = case.positions_m();
        let clear_moon_m = case.clear_moon_m.map(|v| v.0);
        let clear_moon = to_km(clear_moon_m);
        for (km, m) in [
            (sat, sat_m),
            (sun, sun_m),
            (moon, moon_m),
            (clear_moon, clear_moon_m),
        ] {
            assert_eq!(km.map(|x| (x * M_PER_KM).to_bits()), m.map(f64::to_bits));
        }
        let model = case.model();
        let srp = base_srp.with_earth_shadow_model(model);
        let mutual_subtraction = case.has_mutual_occultation();
        disjoint += usize::from(!mutual_subtraction);
        let moon_shadow = moon_shadow_fraction(sat, sun, moon).unwrap();
        assert!((0.0..=1.0).contains(&moon_shadow));
        if case.shadow_moon.0 == 0.0 || case.shadow_moon.0 == 1.0 {
            assert_eq!(
                moon_shadow.to_bits(),
                case.shadow_moon.0.to_bits(),
                "{} ({}): Moon-only shadow",
                case.name,
                case.kind
            );
        }

        for (label, moon, shadow, acceleration, subtraction) in [
            (
                "Moon",
                moon,
                case.shadow_earth_and_moon,
                case.acceleration_km_s2,
                mutual_subtraction,
            ),
            (
                "clear Moon",
                clear_moon,
                case.shadow_earth_with_clear_moon,
                case.acceleration_with_clear_moon_km_s2,
                false,
            ),
        ] {
            let union = shadow_fraction_with_model_and_moon(sat, sun, moon, model).unwrap();
            assert!((0.0..=1.0).contains(&union));
            if subtraction {
                assert!(
                    case.lighting_earth_and_moon.0 < 1.0 - union,
                    "{} ({}): Orekit lighting must be below the physical disc union's lighting",
                    case.name,
                    case.kind
                );
                overlaps += 1;
            } else if shadow.0 == 0.0 || shadow.0 == 1.0 {
                exact_bits += 1;
                assert_eq!(
                    union.to_bits(),
                    shadow.0.to_bits(),
                    "{} ({}): {label} shadow",
                    case.name,
                    case.kind
                );
                let actual = srp
                    .acceleration_with_sun_moon(sat.into(), sun.into(), moon.into())
                    .unwrap();
                assert_eq!(
                    [actual.x, actual.y, actual.z].map(f64::to_bits),
                    acceleration.map(|v| v.0.to_bits()),
                    "{} ({}): {label} acceleration",
                    case.name,
                    case.kind
                );
            } else {
                assert!(
                    (union - shadow.0).abs() <= 2.0e-9,
                    "{} ({}): {label} shadow {union:.17e} vs Orekit {:.17e}",
                    case.name,
                    case.kind,
                    shadow.0
                );
            }
        }
    }
    assert_eq!(overlaps, 62);
    assert_eq!(disjoint, 145);
    assert!(exact_bits > 100);
}

#[test]
fn disc_union_matches_quadrature_and_shadow_properties() {
    // Independent piecewise quadrature of the disc union.
    const QUAD_TOL: f64 = 1.0e-12;
    // Strict [0, 1] range and rounding-level monotonicity/subadditivity bounds.
    const MONO_TOL: f64 = 1.0e-14;
    const SUBADD_TOL: f64 = 1.0e-14;
    // Independent quadrature propagated through the force scale.
    const QUAD_SRP_TOL: f64 = 1.0e-12;

    let fixture = load_fixture();
    let d_ref_km = fixture.d_ref_m.0 / M_PER_KM;
    let area_to_mass = fixture.area_m2.0 / fixture.mass_kg.0;
    let base_srp = SolarRadiationPressure::with_pressure(
        fixture.cr.0,
        area_to_mass,
        fixture.p_ref_n_m2.0,
        d_ref_km,
    )
    .unwrap();

    let mut checked_srp = 0;
    for case in fixture.constructed.iter().chain(&fixture.de440) {
        let (sat, sun, moon) = case.positions_km();
        let model = case.model();
        let shadow = shadow_fraction_with_model_and_moon(sat, sun, moon, model).unwrap();
        let f_moon = moon_shadow_fraction(sat, sun, moon).unwrap();
        let far_moon = sun.map(|x| -x * 0.01);
        let f_earth = shadow_fraction_with_model_and_moon(sat, sun, far_moon, model).unwrap();
        assert!(
            (0.0..=1.0).contains(&shadow),
            "{}: shadow range {shadow}",
            case.name
        );
        assert!(
            shadow + MONO_TOL >= f_earth.max(f_moon),
            "{}: shadow {shadow} < max({f_earth}, {f_moon})",
            case.name
        );
        assert!(
            shadow - SUBADD_TOL <= (f_earth + f_moon).min(1.0),
            "{}: shadow {shadow} > min(1, {f_earth} + {f_moon})",
            case.name
        );

        let [c_e, b_e, a] = case.earth_angles.map(|v| v.0);
        let [c_m, b_m, _] = case.moon_angles.map(|v| v.0);
        let (cos_psi, sin_psi) = psi_cos_sin(sat, sun, moon);
        let f_quad = independent_union_shadow_quadrature(a, b_e, c_e, b_m, c_m, cos_psi, sin_psi);
        assert!(
            (shadow - f_quad).abs() <= QUAD_TOL,
            "{} ({}): shadow {shadow:.16} vs quadrature {f_quad:.16}",
            case.name,
            case.kind
        );
        if case.has_mutual_occultation() {
            let srp = base_srp.with_earth_shadow_model(model);
            let acceleration = srp
                .acceleration_with_sun_moon(sat.into(), sun.into(), moon.into())
                .unwrap()
                * M_PER_KM;
            let sat_to_sun = Vector3::from(sun) - Vector3::from(sat);
            let full_srp = fixture.p_ref_n_m2.0
                * (d_ref_km * d_ref_km / sat_to_sun.norm_squared())
                * fixture.cr.0
                * area_to_mass;
            let expected = -full_srp * (1.0 - f_quad) * sat_to_sun.normalize();
            let error = (acceleration - expected).norm() / full_srp;
            assert!(
                error <= QUAD_SRP_TOL,
                "{} ({}): normalized SRP error {error:.3e}",
                case.name,
                case.kind
            );
            checked_srp += 1;
        }
    }

    assert_eq!(checked_srp, 62);
}

#[test]
fn force_models_use_crate_sun_moon_ephemeris_during_2024_solar_eclipse() {
    // 2024-04-08 18:17:00 TDB (near greatest solar eclipse).
    // The force models take the Sun and Moon in GCRS from
    // `sun_moon_gcrs_at_tdb_seconds` at the state epoch; build the shadow axis
    // from the same vectors.
    let epoch_tdb_s = j2000_seconds(2024, 4, 8, 18, 17, 0.0);
    let bodies = sun_moon_gcrs_at_tdb_seconds(epoch_tdb_s).expect("sun_moon_gcrs_at_tdb_seconds");
    let sun_km = Vector3::from(to_km(bodies.sun));
    let moon_km = Vector3::from(to_km(bodies.moon));

    // Place a LEO satellite directly on the Moon-Sun line above Earth's sunlit
    // side so it sits inside the Moon's umbra/antumbra computed from the
    // crate's own Sun/Moon ephemeris.
    let axis = (moon_km - sun_km).normalize();
    // Point on the shadow axis at r = 7000 km on the dayside of Earth.
    let dot_m = moon_km.dot(&axis);
    let closest = moon_km - axis * dot_m;
    let perp2 = closest.norm_squared();
    assert!(
        perp2 < 6_371.0 * 6_371.0,
        "2024-04-08 eclipse shadow axis must intersect Earth (closest = {:.1} km)",
        perp2.sqrt()
    );
    let sat_pos_km = closest - axis * (7_000.0_f64 * 7_000.0 - perp2).sqrt();
    let state = CartesianState::new(epoch_tdb_s, sat_pos_km.into(), [0.0, 7.5, 0.0]);
    let ctx = PropagationContext::default();

    let srp_with_moon = SolarRadiationPressure::new(1.3, 0.02).expect("valid SRP");
    let srp_earth_only = srp_with_moon.with_moon_eclipse(false);
    let a_srp_earth = srp_earth_only
        .acceleration(&state, &ctx)
        .expect("earth-only SRP");
    let a_srp_moon = srp_with_moon
        .acceleration(&state, &ctx)
        .expect("moon-enabled SRP");
    assert!(a_srp_earth.norm() > 0.0);
    assert_eq!(a_srp_moon, Vector3::zeros());

    let erp_earth_only = EarthRadiationPressure::new(1.2, 0.011).expect("valid ERP");
    let erp_with_moon = erp_earth_only.with_moon_eclipse(true);
    let a_erp_earth = erp_earth_only
        .acceleration(&state, &ctx)
        .expect("earth-only ERP");
    let a_erp_moon = erp_with_moon
        .acceleration(&state, &ctx)
        .expect("moon-enabled ERP");
    assert!(a_erp_moon.norm() > 0.0);
    assert!(
        a_erp_moon.norm() < a_erp_earth.norm(),
        "lunar eclipse on Earth's surface must reduce dayside albedo acceleration"
    );
}
