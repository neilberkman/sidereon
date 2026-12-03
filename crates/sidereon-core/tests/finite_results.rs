use nalgebra::Vector3;
use sidereon_core::astro::bodies::sun_moon::{sun_moon_eci, sun_moon_gcrs};
use sidereon_core::astro::events::eclipse::{
    orekit_earth_lighting_ratio_m, orekit_earth_moon_lighting_ratio_m,
    orekit_moon_lighting_ratio_m, EarthShadowModel, EclipseError,
};
use sidereon_core::astro::forces::{
    SolarRadiationPressure, SolidEarthTideGravity, SphericalHarmonicCoefficient,
    SphericalHarmonicGravity, TideSystem,
};
use sidereon_core::astro::frames::transforms::{
    gcrs_to_mean_of_date_vector, mean_of_date_to_gcrs_vector,
};
use sidereon_core::astro::time::{model::TimeScale, TimeScales};

fn assert_ulps<const N: usize>(values: [f64; N], expected: [u64; N], limit: u64) {
    for (index, (value, bits)) in values.into_iter().zip(expected).enumerate() {
        let distance = value.to_bits().abs_diff(bits);
        assert!(
            value.is_finite() && distance <= limit,
            "component {index}: {:#018x}, expected {bits:#018x}, {distance} ULP",
            value.to_bits()
        );
    }
}

#[test]
fn mean_of_date_rotates_vectors_whose_quaternion_doubling_overflows() {
    let ts = TimeScales {
        jd_whole: 2_451_545.0,
        tt_fraction: 0.0,
        ..TimeScales::from_scale(TimeScale::Tt, 2000, 1, 1, 12, 0, 0.0).unwrap()
    };
    let vector = [1e308, 0.0, 0.0];
    // Exact evaluation of the rotation using Orekit's J2000 quaternion.
    assert_eq!(
        gcrs_to_mean_of_date_vector(vector, &ts)
            .unwrap()
            .map(f64::to_bits),
        [
            0x7fe1_ccf3_85eb_c884,
            0x7e65_238d_ca52_1066,
            0xfe68_0f37_5f68_8084
        ]
    );
    assert_eq!(
        mean_of_date_to_gcrs_vector(vector, &ts)
            .unwrap()
            .map(f64::to_bits),
        [
            0x7fe1_ccf3_85eb_c884,
            0xfe65_238d_d7aa_585f,
            0x7e68_0f37_53ae_eba4
        ]
    );
}

#[test]
fn sun_and_moon_reduce_overflowing_angles() {
    let bodies = sun_moon_gcrs(1e80).unwrap();
    // The binary64 series coefficients evaluated in their native angular
    // units, with full turns removed before evaluating the trigonometry.
    assert_ulps(
        bodies.sun,
        [
            0xc234_e753_ba0d_d9b9,
            0x423b_3fef_e90c_4ea1,
            0x420c_ebc9_c9b3_a7b5,
        ],
        11,
    );
    assert_ulps(
        bodies.moon,
        [
            0xc18e_61b7_157c_9002,
            0xc1b1_fb8b_c976_34a1,
            0xc1aa_f6e6_2b56_f443,
        ],
        6,
    );
}

#[test]
fn sun_and_moon_reduce_angles_at_the_largest_finite_tt_argument() {
    let mean = sun_moon_eci(f64::MAX).unwrap();
    let gcrs = sun_moon_gcrs(f64::MAX).unwrap();
    for (values, expected) in [
        (
            mean.sun,
            [
                0xc240_ef44_9e39_e70e,
                0x421b_cb6c_e4f4_11f8,
                0xc214_9cd0_79cb_222a,
            ],
        ),
        (
            mean.moon,
            [
                0x4180_d90d_7977_7568,
                0xc1b2_9e86_8928_ebae,
                0x41ad_b82b_d746_34a2,
            ],
        ),
        (
            gcrs.sun,
            [
                0x423b_7045_1b5a_3a32,
                0x422c_7524_cc9e_2238,
                0xc230_5434_d803_79a6,
            ],
        ),
        (
            gcrs.moon,
            [
                0x419a_bf13_4177_2e3f,
                0xc19d_d8cf_8456_c472,
                0x41b5_b6ff_bb37_c964,
            ],
        ),
    ] {
        assert_ulps(values, expected, 9);
    }
}

fn degree_two_gravity(mu: f64, radius: f64, c20: f64) -> SphericalHarmonicGravity {
    SphericalHarmonicGravity::from_normalized_coefficients(
        mu,
        radius,
        2,
        0,
        &[SphericalHarmonicCoefficient {
            degree: 2,
            order: 0,
            c: c20,
            s: 0.0,
        }],
        TideSystem::TideFree,
    )
    .unwrap()
}

#[test]
fn spherical_harmonic_gradient_retains_the_polar_term() {
    let gravity = degree_two_gravity(1e201, 1e100, 1e80);
    let (potential, [x, y, z]) = gravity
        .body_fixed_perturbation_at_si([1e103, 0.0, 1e103], 0.0)
        .unwrap();
    // V = mu a² C20 sqrt(5) (3z² - r²) / (2r⁵), with its three partials.
    assert_ulps(
        [potential, x, y, z],
        [
            0x669d_1238_f024_38f5,
            0xd15d_4ce7_c40a_c25e,
            0,
            0x5143_889a_82b1_d6e9,
        ],
        8,
    );
}

#[test]
fn si_gravity_uses_the_original_gm_when_conversion_overflows() {
    let gravity = degree_two_gravity(1e300, 1.0, 1.0);
    let (potential, [x, y, z]) = gravity
        .body_fixed_perturbation_at_si([1e100, 0.0, 0.0], 0.0)
        .unwrap();
    // On the equator V = -mu a² C20 sqrt(5) / (2r³).
    assert_ulps(
        [potential, x, y, z],
        [0xc30f_c6c4_95f8_5237, 0x2e64_d9d5_4653_53b6, 0, 0],
        1,
    );
}

#[test]
fn solid_tide_odd_degree_cancels_before_rounding() {
    let tide = SolidEarthTideGravity {
        mu_earth_km3_s2: 1.0,
        reference_radius_km: 1000.0,
        gm_sun_km3_s2: 1e298,
        gm_moon_km3_s2: 1e298,
        frequency_dependent: false,
        tide_system: TideSystem::TideFree,
    };
    let coefficients = tide
        .coefficient_corrections_for_body_fixed_bodies([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0])
        .unwrap();
    // At the equator P20 = -sqrt(5)/2, P22 = sqrt(15)/2, and P21 = 0.
    let [c20, _, c22, .., c40, _, c42] = coefficients;
    assert_ulps(
        [c20.c, c22.c, c22.s, c40.c, c42.c],
        [
            0xff7e_c337_3fb4_75e3,
            0x7f8a_9041_d318_1565,
            0x7f0d_5e30_a7cb_4c05,
            0x7ef7_3752_a6f6_305d,
            0xfef9_c0df_d618_ad01,
        ],
        1,
    );
    for (index, row) in coefficients.iter().enumerate() {
        if ![0, 2, 7, 9].contains(&index) {
            assert_eq!(row.c.to_bits(), 0);
        }
        if index != 2 {
            assert_eq!(row.s.to_bits(), 0);
        }
    }
}

#[test]
fn earth_lighting_accepts_a_sun_with_an_overflowing_squared_norm() {
    let sun = [1e155, 0.0, 0.0];
    for figure in [EarthShadowModel::Spherical, EarthShadowModel::Wgs84Oblate] {
        for (sat, lighting) in [(7e6, 1.0_f64), (-7e6, 0.0)] {
            assert_eq!(
                orekit_earth_lighting_ratio_m([sat, 0.0, 0.0], sun, figure)
                    .unwrap()
                    .to_bits(),
                lighting.to_bits(),
            );
        }
    }
}

#[test]
fn earth_lighting_validates_the_observer_on_the_daylight_path() {
    let sun = [1e9, 0.0, 0.0];
    for figure in [EarthShadowModel::Spherical, EarthShadowModel::Wgs84Oblate] {
        assert!(matches!(
            orekit_earth_lighting_ratio_m([1.0, 0.0, 0.0], sun, figure),
            Err(EclipseError::InvalidInput {
                field: "sat_pos",
                ..
            })
        ));
        assert_eq!(
            orekit_earth_lighting_ratio_m([7e6, 0.0, 0.0], sun, figure)
                .unwrap()
                .to_bits(),
            1.0_f64.to_bits(),
        );
    }
}

#[test]
fn apparent_disc_lighting_rejects_a_coincident_satellite_and_sun() {
    let sat = [7e6, 0.0, 0.0];
    let moon = [0.0, 384_400_000.0, 0.0];
    let figure = EarthShadowModel::Spherical;
    for result in [
        orekit_earth_lighting_ratio_m(sat, sat, figure),
        orekit_moon_lighting_ratio_m(sat, sat, moon),
        orekit_earth_moon_lighting_ratio_m(sat, sat, moon, figure),
    ] {
        assert!(matches!(
            result,
            Err(EclipseError::InvalidInput {
                field: "sun_pos",
                ..
            })
        ));
    }
}

#[test]
fn si_radiation_pressure_recovers_when_reference_flux_overflows() {
    let model = SolarRadiationPressure::with_pressure_and_spacecraft(1.0, 1.0, 1.0, 1e308, 1.5e11)
        .unwrap()
        .with_moon_eclipse(false);
    let acceleration = model
        .acceleration_with_orekit_eclipse_m(
            Vector3::new(7e6, 0.0, 0.0),
            Vector3::new(1.5e11, 0.0, 0.0),
            Vector3::zeros(),
        )
        .unwrap();
    // The full-light X acceleration is -P (d_ref / (x_sun - x_sat))².
    let components: [f64; 3] = acceleration.into();
    assert_eq!(components.map(f64::to_bits), [0xffe1_cd60_6958_7fd5, 0, 0]);
}

#[test]
fn radiation_pressure_accepts_an_overflowing_area_to_mass_ratio() {
    let model =
        SolarRadiationPressure::with_pressure_and_spacecraft(1.0, 1e308, 0.01, 1e-308, 1.5e11)
            .unwrap()
            .with_moon_eclipse(false);
    assert_eq!(
        model.area_to_mass_m2_kg().to_bits(),
        f64::INFINITY.to_bits()
    );
    let acceleration = model
        .acceleration_with_orekit_eclipse_m(
            Vector3::new(7e6, 0.0, 0.0),
            Vector3::new(1.50007e11, 0.0, 0.0),
            Vector3::zeros(),
        )
        .unwrap();
    // At the reference distance the full-light X acceleration is -P A / m.
    let components: [f64; 3] = acceleration.into();
    assert_eq!(components.map(f64::to_bits), [0xc058_ffff_ffff_ffff, 0, 0]);
}
