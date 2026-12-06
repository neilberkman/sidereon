#![cfg(sidereon_repo_tests)]

#[path = "common/skyfield.rs"]
mod skyfield;

use serde_json::Value;

use sidereon_core::astro::bodies::{
    moon_az_el, observe, observe_spk_body, sun_az_el, ObserveError, ObserveOptions, Refraction,
    Target,
};
use sidereon_core::astro::constants::earth::OMEGA_E_DOT_RAD_S;
use sidereon_core::astro::constants::physics::SPEED_OF_LIGHT_M_S;
use sidereon_core::astro::constants::time::{J2000_JD, SECONDS_PER_DAY};
use sidereon_core::astro::constants::units::M_PER_KM;
use sidereon_core::astro::frames::transforms::{
    gcrs_to_itrs_matrix, geodetic_to_itrs, greenwich_apparent_sidereal_time_radians,
    itrs_to_gcrs_matrix, mat3_vec3_mul, GeodeticStationKm,
};
use sidereon_core::astro::math::vec3::{add3, dot3, norm3, scale3, sub3};
use sidereon_core::astro::passes::UtcInstant;
use sidereon_core::astro::spk::Spk;
use sidereon_core::astro::time::TimeScales;

const ARCSEC_PER_RADIAN: f64 = 206_264.806_247_096_36;
const C_KM_S: f64 = SPEED_OF_LIGHT_M_S / M_PER_KM;

#[test]
fn spk_observe_matches_skyfield_bits() {
    let kernel = observe_kernel();
    let fixture = skyfield::fixture();
    for case in fixture["observations"].as_array().unwrap() {
        let station = match case["site"].as_str().unwrap() {
            "greenwich" => station_greenwich(),
            "sydney" => station_sydney(),
            site => panic!("unexpected station {site}"),
        };
        let time = skyfield::instant(case);
        let target = i32::try_from(case["target"].as_i64().unwrap()).unwrap();
        let got = observe_spk_body(&station, time, &kernel, target).unwrap();
        for (key, equatorial) in [
            ("astrometric", got.astrometric),
            ("apparent_icrs", got.apparent_icrs),
            ("apparent", got.apparent),
        ] {
            skyfield::assert_bits(
                [
                    equatorial.right_ascension_deg,
                    equatorial.right_ascension_hours,
                    equatorial.declination_deg,
                    equatorial.distance_km,
                ],
                &case[key],
            );
        }
        assert_horizontal_bits(got.horizontal, &case["horizontal"]);
        skyfield::assert_bits(
            [got.hour_angle_deg, got.hour_angle_hours],
            &case["hour_angle"],
        );
        skyfield::assert_bits(
            [
                got.ecliptic.longitude_deg,
                got.ecliptic.latitude_deg,
                got.ecliptic.distance_km,
            ],
            &case["ecliptic"],
        );
        assert!(!got.reduced);

        let check_refraction = |pressure_mbar, expected: &Value| {
            let mut options = ObserveOptions::default();
            options.refraction = Some(Refraction {
                pressure_mbar,
                temperature_c: 10.0,
            });
            let refracted = observe(
                &station,
                time,
                Target::Spk {
                    kernel: &kernel,
                    naif_id: target,
                },
                options,
            )
            .unwrap();
            assert_horizontal_bits(refracted.horizontal, expected);
        };
        check_refraction(1013.25, &case["refracted"]);
        if let Some(slow) = case.get("slow_refraction") {
            check_refraction(slow["pressure_mbar"].as_f64().unwrap(), &slow["horizontal"]);
        }
    }
}

fn assert_horizontal_bits(horizontal: sidereon_core::astro::bodies::Horizontal, expected: &Value) {
    skyfield::assert_bits(
        [
            horizontal.azimuth_deg,
            horizontal.elevation_deg,
            horizontal.range_km,
        ],
        expected,
    );
}

#[test]
fn geodetic_to_itrs_preserves_skyfield_signed_zeros() {
    let fixture = skyfield::fixture();
    let (x, y, z) = geodetic_to_itrs(-0.0, -0.0, 0.0).unwrap();
    skyfield::assert_bits([x, y, z], &fixture["station_signed_zero"]);
}

#[test]
fn hour_angle_reconstructs_altaz_without_polar_motion() {
    let kernel = observe_kernel();
    let station = station_sydney();
    let time = UtcInstant::from_utc(2024, 1, 1, 0, 0, 0, 0).unwrap();
    let got = observe_spk_body(&station, time, &kernel, 4).unwrap();

    let lat = station.latitude_deg.to_radians();
    let dec = got.apparent.declination_deg.to_radians();
    let h = got.hour_angle_deg.to_radians();
    let sin_alt = libm::sin(lat) * libm::sin(dec) + libm::cos(lat) * libm::cos(dec) * libm::cos(h);
    let alt = libm::asin(sin_alt.clamp(-1.0, 1.0));
    let east = -libm::cos(dec) * libm::sin(h);
    let north = libm::sin(dec) * libm::cos(lat) - libm::cos(dec) * libm::sin(lat) * libm::cos(h);
    let az = wrap_360(libm::atan2(east, north).to_degrees());

    assert!(
        (alt.to_degrees() - got.horizontal.elevation_deg).abs() < 1.0e-6,
        "alt {} vs {}",
        alt.to_degrees(),
        got.horizontal.elevation_deg
    );
    assert!(
        angle_diff_deg(az, got.horizontal.azimuth_deg).abs() < 1.0e-6,
        "az {az} vs {}",
        got.horizontal.azimuth_deg
    );
}

#[test]
fn itrs_and_sidereal_time_match_skyfield_bits() {
    let fixture = skyfield::fixture();
    for case in fixture["frames"].as_array().unwrap() {
        let ts = skyfield::instant(case).try_time_scales().unwrap();
        let itrs = gcrs_to_itrs_matrix(&ts).unwrap();
        let gast = greenwich_apparent_sidereal_time_radians(&ts).unwrap();
        assert_eq!(gast.to_bits(), skyfield::bits(&case["gast"]));
        for i in 0..3 {
            skyfield::assert_bits(itrs[i], &case["itrs"][i]);
        }
    }

    let ts = TimeScales::from_utc(2024, 1, 1, 0, 0, 0.0).expect("valid UTC");
    let unit = unit_from_radec(267.0545293733468, -23.96185179890772);
    let itrs = mat3_vec3_mul(&gcrs_to_itrs_matrix(&ts).expect("valid matrix"), &unit)
        .expect("GCRS to ITRS");
    let roundtrip = mat3_vec3_mul(&itrs_to_gcrs_matrix(&ts).expect("valid matrix"), &itrs)
        .expect("ITRS to GCRS");
    for i in 0..3 {
        assert!((roundtrip[i] - unit[i]).abs() < 1.0e-12);
    }
}

#[test]
fn nutation_and_complementary_terms_match_skyfield_bits() {
    use sidereon_core::astro::frames::nutation::{
        skyfield_equation_of_the_equinoxes_complimentary_terms, skyfield_iau2000a_radians,
    };

    let fixture = skyfield::fixture();
    let rows = fixture["nutation"].as_array().unwrap();
    assert_eq!(rows.len(), 98);
    for row in rows {
        let jd_tt = f64::from_bits(skyfield::bits(&row["jd_tt"]));
        let (dpsi, deps) = skyfield_iau2000a_radians(jd_tt).unwrap();
        let terms = skyfield_equation_of_the_equinoxes_complimentary_terms(jd_tt).unwrap();
        skyfield::assert_bits([dpsi, deps, terms], &row["dpsi_deps_terms"]);
    }
}

#[test]
fn analytic_sun_matches_the_montenbruck_series() {
    let station = GeodeticStationKm {
        latitude_deg: 51.4769,
        longitude_deg: 0.0,
        altitude_km: 0.046,
    };
    let time = UtcInstant::from_utc(2024, 6, 20, 12, 1, 42, 0).unwrap();
    let sun = sun_az_el(&station, time).unwrap();
    let fixture = skyfield::fixture();
    let expected = &fixture["analytic_sun"]["az_el_range"];
    let [azimuth, elevation, range] =
        [0, 1, 2].map(|i| f64::from_bits(skyfield::bits(&expected[i])));

    // The two harmonic arguments are bounded by 2 (360 + 36001 |T|) degrees.
    // Propagating the phase and rotation roundoff through the Cartesian
    // series and station subtraction gives a displacement bound. The angular
    // bounds divide that displacement by the range and horizontal range.
    let tt = time.try_time_scales().unwrap().jd_tt;
    let centuries = (tt - J2000_JD) / 36_525.0;
    let max_argument = (2.0 * (360.0 + 36_001.0 * centuries.abs())).to_radians();
    let displacement = 32.0 * (f64::EPSILON / 2.0) * (1.0 + max_argument) * range;
    let angle = libm::asin(displacement / range).to_degrees();
    let azimuth_angle = libm::asin(displacement / (range * libm::cos(elevation.to_radians())));
    assert!(angle_diff_deg(sun.azimuth_deg, azimuth).abs() <= azimuth_angle.to_degrees());
    assert!((sun.elevation_deg - elevation).abs() <= angle);
    assert!((sun.range_km - range).abs() <= displacement);

    // Regression lock on binary64 evaluation of the analytic series.
    assert_eq!(
        [sun.azimuth_deg, sun.elevation_deg, sun.range_km].map(f64::to_bits),
        [
            0x4066_7fd6_8928_88f6,
            0x404e_fade_ca76_d263,
            0x41a2_1f3c_a924_32c5
        ],
    );
}

#[test]
fn reduced_sun_observation_reproduces_existing_sun_az_el() {
    let station = station_greenwich();
    let time = UtcInstant::from_utc(2024, 6, 20, 12, 1, 42, 0).expect("valid UTC");
    let legacy = sun_az_el(&station, time).expect("sun look angle");
    let full = observe(&station, time, Target::Sun, ObserveOptions::default())
        .expect("reduced sun observation");

    assert_eq!(
        full.horizontal.azimuth_deg.to_bits(),
        legacy.azimuth_deg.to_bits()
    );
    assert_eq!(
        full.horizontal.elevation_deg.to_bits(),
        legacy.elevation_deg.to_bits()
    );
    assert_eq!(
        full.horizontal.range_km.to_bits(),
        legacy.range_km.to_bits()
    );
    assert!(full.reduced);

    let moon = observe(&station, time, Target::Moon, ObserveOptions::default())
        .expect("reduced moon observation");
    let legacy_moon = moon_az_el(&station, time).expect("moon look angle");
    assert_eq!(
        moon.horizontal.azimuth_deg.to_bits(),
        legacy_moon.azimuth_deg.to_bits()
    );
    assert_eq!(
        moon.horizontal.elevation_deg.to_bits(),
        legacy_moon.elevation_deg.to_bits()
    );
    assert_eq!(
        moon.horizontal.range_km.to_bits(),
        legacy_moon.range_km.to_bits()
    );
    assert!(moon.reduced);
}

#[test]
fn reduced_observation_places_the_analytic_series_on_gcrs_axes() {
    use sidereon_core::astro::bodies::observe_with_time_scales;
    use sidereon_core::astro::bodies::sun_moon::{sun_moon_eci_at, sun_moon_gcrs_at};
    use sidereon_core::astro::frames::nutation::{
        build_skyfield_nutation_matrix, skyfield_iau2000a_radians, skyfield_mean_obliquity_radians,
    };

    let station = station_greenwich();
    let ts = TimeScales::from_utc(2026, 11, 23, 6, 0, 0.0).expect("valid UTC");
    let gcrs = sun_moon_gcrs_at(&ts).expect("GCRS Sun/Moon");
    let mean = sun_moon_eci_at(&ts).expect("mean-of-date Sun/Moon");
    let (dpsi, deps) = skyfield_iau2000a_radians(ts.jd_tt).expect("nutation angles");
    let mean_ob = skyfield_mean_obliquity_radians(ts.jd_tdb).expect("mean obliquity");
    let nutation =
        build_skyfield_nutation_matrix(mean_ob, mean_ob + deps, dpsi).expect("nutation matrix");
    for (target, gcrs_m, mean_m) in [
        (Target::Sun, gcrs.sun, mean.sun),
        (Target::Moon, gcrs.moon, mean.moon),
    ] {
        let obs = observe_with_time_scales(&station, &ts, target, ObserveOptions::default())
            .expect("reduced observation");
        assert!(obs.reduced);
        // Astrometric and apparent ICRS places: the series rotated to GCRS.
        let ra = libm::atan2(gcrs_m[1], gcrs_m[0])
            .to_degrees()
            .rem_euclid(360.0);
        let dec = libm::asin(gcrs_m[2] / norm3(gcrs_m)).to_degrees();
        assert!((obs.astrometric.right_ascension_deg - ra).abs() < 1.0e-12);
        assert!((obs.astrometric.declination_deg - dec).abs() < 1.0e-12);
        assert!((obs.astrometric.distance_km - norm3(gcrs_m) / M_PER_KM).abs() < 1.0e-6);
        assert_eq!(obs.apparent_icrs, obs.astrometric);
        // The apparent place uses the mean-of-date series evaluated at jd_tt.
        // Compare the frame rotations on that same vector.
        let true_m = mat3_vec3_mul(&nutation, &mean_m).expect("true of date");
        let ra_true = libm::atan2(true_m[1], true_m[0])
            .to_degrees()
            .rem_euclid(360.0);
        assert!((obs.apparent.right_ascension_deg - ra_true).abs() < 1.0e-12);
        // Mean of date and GCRS are 0.37 deg apart at 2026.
        let mean_ra = libm::atan2(mean_m[1], mean_m[0])
            .to_degrees()
            .rem_euclid(360.0);
        assert!((obs.astrometric.right_ascension_deg - mean_ra).abs() > 0.1);
    }
}

#[test]
fn correction_toggles_have_expected_scales() {
    let kernel = observe_kernel();
    let station = station_greenwich();
    let time = UtcInstant::from_utc(2024, 1, 1, 0, 0, 0, 0).expect("valid UTC");

    let full = observe_spk_body(&station, time, &kernel, 4).expect("full observation");
    let no_aberration = observe(
        &station,
        time,
        Target::Spk {
            kernel: &kernel,
            naif_id: 4,
        },
        {
            let mut options = ObserveOptions::default();
            options.aberration = false;
            options
        },
    )
    .expect("observation without aberration");
    let shift = equatorial_sep_arcsec_between(full.apparent_icrs, no_aberration.apparent_icrs);
    let estimate = aberration_estimate_arcsec(&station, time, &kernel, no_aberration.apparent_icrs);
    assert!(shift > 1.0 && shift < 30.0, "aberration shift {shift}");
    assert!(
        (shift - estimate).abs() < 0.5,
        "aberration shift {shift} estimate {estimate}"
    );

    let conjunction_time = UtcInstant::from_utc(2023, 11, 18, 0, 0, 0, 0).expect("valid UTC");
    let with_deflection =
        observe_spk_body(&station, conjunction_time, &kernel, 4).expect("full conjunction");
    let without_deflection = observe(
        &station,
        conjunction_time,
        Target::Spk {
            kernel: &kernel,
            naif_id: 4,
        },
        {
            let mut options = ObserveOptions::default();
            options.deflection = false;
            options
        },
    )
    .expect("conjunction without deflection");
    let deflection_shift = equatorial_sep_arcsec_between(
        with_deflection.apparent_icrs,
        without_deflection.apparent_icrs,
    );
    let elongation = equatorial_sep_arcsec_between(
        without_deflection.apparent_icrs,
        observe_spk_body(&station, conjunction_time, &kernel, 10)
            .expect("sun SPK observation")
            .apparent_icrs,
    ) / ARCSEC_PER_RADIAN;
    let bound_arcsec = 4.0 * 132_712_440_041.939_38
        / (C_KM_S * C_KM_S * 149_597_870.700 * elongation)
        * ARCSEC_PER_RADIAN;
    assert!(
        deflection_shift > 0.01 && deflection_shift < bound_arcsec * 2.0,
        "deflection shift {deflection_shift}, bound {bound_arcsec}"
    );
}

#[test]
fn non_finite_inputs_return_typed_errors() {
    let kernel = observe_kernel();
    let station = station_greenwich();
    let time = UtcInstant::from_utc(2024, 1, 1, 0, 0, 0, 0).expect("valid UTC");
    let err = observe(
        &station,
        time,
        Target::BarycentricState {
            kernel: &kernel,
            position_km: [f64::NAN, 0.0, 0.0],
            velocity_km_s: [0.0, 0.0, 0.0],
        },
        ObserveOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(err, ObserveError::NonFinite));
}

fn observe_kernel() -> Spk {
    Spk::from_bytes(include_bytes!("fixtures/bodies/observe_de.bsp")).expect("fixture SPK")
}

fn station_greenwich() -> GeodeticStationKm {
    GeodeticStationKm {
        latitude_deg: 51.4779,
        longitude_deg: -0.0015,
        altitude_km: 0.046,
    }
}

fn station_sydney() -> GeodeticStationKm {
    GeodeticStationKm {
        latitude_deg: -33.8568,
        longitude_deg: 151.2153,
        altitude_km: 0.040,
    }
}

fn equatorial_sep_arcsec_between(
    a: sidereon_core::astro::bodies::Equatorial,
    b: sidereon_core::astro::bodies::Equatorial,
) -> f64 {
    let a = unit_from_radec(a.right_ascension_deg, a.declination_deg);
    let b = unit_from_radec(b.right_ascension_deg, b.declination_deg);
    libm::acos(dot3(a, b).clamp(-1.0, 1.0)) * ARCSEC_PER_RADIAN
}

fn unit_from_radec(ra_deg: f64, dec_deg: f64) -> [f64; 3] {
    let ra = ra_deg.to_radians();
    let dec = dec_deg.to_radians();
    [
        libm::cos(dec) * libm::cos(ra),
        libm::cos(dec) * libm::sin(ra),
        libm::sin(dec),
    ]
}

fn angle_diff_deg(actual: f64, expected: f64) -> f64 {
    let diff = (actual - expected + 180.0).rem_euclid(360.0) - 180.0;
    if diff <= -180.0 {
        diff + 360.0
    } else {
        diff
    }
}

fn wrap_360(deg: f64) -> f64 {
    deg.rem_euclid(360.0)
}

fn aberration_estimate_arcsec(
    station: &GeodeticStationKm,
    time: UtcInstant,
    kernel: &Spk,
    direction: sidereon_core::astro::bodies::Equatorial,
) -> f64 {
    let ts = time.try_time_scales().unwrap();
    let et = (ts.jd_tdb - J2000_JD) * SECONDS_PER_DAY;
    let (x, y, z) = geodetic_to_itrs(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    )
    .expect("station ITRS");
    let station_itrs = [x, y, z];
    let v_itrs = [
        -OMEGA_E_DOT_RAD_S * station_itrs[1],
        OMEGA_E_DOT_RAD_S * station_itrs[0],
        0.0,
    ];
    let v_geo = mat3_vec3_mul(
        &itrs_to_gcrs_matrix(&ts).expect("ITRS to GCRS matrix"),
        &v_itrs,
    )
    .expect("station velocity");
    let v_earth = spk_velocity(kernel, 399, 0, et);
    let beta = scale3(add3(v_earth, v_geo), 1.0 / C_KM_S);
    let p = unit_from_radec(direction.right_ascension_deg, direction.declination_deg);
    let beta_parallel = scale3(p, dot3(p, beta));
    norm3(sub3(beta, beta_parallel)) * ARCSEC_PER_RADIAN
}

fn spk_velocity(kernel: &Spk, target: i32, center: i32, et: f64) -> [f64; 3] {
    kernel
        .spk_state_in_frame(target, center, et, 1)
        .expect("SPK state for velocity")
        .velocity_km_s
}
