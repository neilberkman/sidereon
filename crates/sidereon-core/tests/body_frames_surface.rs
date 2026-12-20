#![cfg(sidereon_repo_tests)]
//! Body-fixed coordinates, triaxial ellipsoid geometry, sub-observer points,
//! surface illumination, and surface-observer look angles verified against
//! CSPICE N0067.
//!
//! Reference values were evaluated by CSPICE N0067 (`latrec`, `reclat`,
//! `srfrec`, `pgrrec`, `recpgr`, `nearpt`, `surfnm`, `surfpt`, `edpnt`,
//! `subpnt`, `ilumin`, `azlcpo`) built with `-O2 -ffp-contract=off -fno-fast-math`
//! and linked against `libm 0.2.16`, on NAIF's full `de440s.bsp`,
//! `pck00011.tpc`, `moon_pa_de440_200625.bpc`, and `moon_de440_250416.tf`.
//! Regenerate with `fixtures-generators/generate_body_frames_surface.py`.

use sha2::{Digest, Sha256};
use sidereon_core::astro::bodies::observe::{observe, ObserveOptions, Target};
use sidereon_core::astro::body_frames::{
    body_fixed_to_planetocentric, body_fixed_to_planetographic, iau_orientation,
    moon_me_orientation_from_pck, observe_from_body_surface, planetocentric_surface_to_body_fixed,
    planetocentric_to_body_fixed, planetographic_to_body_fixed, sub_observer_point_on_body,
    surface_illumination_angles, BinaryPck, BodyEllipsoid, BodyFixedFrame, BodyFixedPositionKm,
    BodyFrameError, BodyObserveError, BodyObserveOptions, BodyOrientation, BodySurfaceObservation,
    BodySurfaceObserver, BodyTarget, IauBody, MoonFrameSeries, PlanetocentricPosition,
    PlanetographicPosition, PositiveLongitudeSense, SubPointMethod,
};
use sidereon_core::astro::frames::transforms::{geodetic_to_itrs, GeodeticStationKm};
use sidereon_core::astro::passes::UtcInstant;
use sidereon_core::astro::spk::{Spk, SpkKernels};

const ORACLE_JSON: &str = include_str!("fixtures/body_frames/surface_cspice.json");
const DE440S_EXCERPT: &[u8] = include_bytes!("fixtures/body_frames/moon_mars_de440s_excerpt.bsp");
const MOON_DE440_BPC: &[u8] = include_bytes!("fixtures/body_frames/moon_pa_de440_excerpt.bpc");
const EARTH_ITRF93_BPC: &[u8] = include_bytes!("fixtures/body_frames/earth_itrf93_excerpt.bpc");

fn bits(value: &serde_json::Value) -> u64 {
    let text = value.as_str().expect("hex bit string");
    u64::from_str_radix(text.trim_start_matches("0x"), 16).expect("valid hex u64")
}

fn f64_from_bits(value: &serde_json::Value) -> f64 {
    f64::from_bits(bits(value))
}

fn vec3_from_bits(value: &serde_json::Value) -> [f64; 3] {
    let arr = value.as_array().expect("vec3 array");
    [
        f64_from_bits(&arr[0]),
        f64_from_bits(&arr[1]),
        f64_from_bits(&arr[2]),
    ]
}

fn assert_vec3_bits(label: &str, actual: [f64; 3], expected: &serde_json::Value) {
    let arr = expected.as_array().expect("vec3 array");
    for i in 0..3 {
        let exp = bits(&arr[i]);
        let act = actual[i].to_bits();
        assert_eq!(act, exp, "{label}[{i}]: {act:#018x} != {exp:#018x}");
    }
}

fn iau_body_from_naif_id(id: i32) -> IauBody {
    IauBody::from_naif_id(id).expect("known IAU body")
}

fn frame_from_name(name: &str) -> BodyFixedFrame {
    match name {
        "MOON_ME_DE440_ME421" => MoonFrameSeries::De440.me_frame(),
        "IAU_MOON" => IauBody::Moon.frame(),
        "IAU_EARTH" => IauBody::Earth.frame(),
        other => panic!("unexpected fixture frame {other}"),
    }
}

fn ang_diff_deg(a: f64, b: f64) -> f64 {
    let mut d = (a - b) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d.abs()
}

#[test]
fn planetocentric_latrec_reclat_srfrec_match_cspice_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");

    for case in oracle["latrec_cases"].as_array().expect("latrec_cases") {
        let body = iau_body_from_naif_id(case["naif_id"].as_i64().unwrap() as i32);
        let radius = f64_from_bits(&case["radius_bits"]);
        let lon = f64_from_bits(&case["lon_bits"]);
        let lat = f64_from_bits(&case["lat_bits"]);

        let pc = PlanetocentricPosition::from_radians(lon, lat, radius).unwrap();
        let rect = planetocentric_to_body_fixed(body.frame(), pc).unwrap();
        assert_vec3_bits("latrec", rect.position_km, &case["rect_bits"]);

        let back = body_fixed_to_planetocentric(rect).unwrap();
        assert_eq!(
            back.radius_km.to_bits(),
            bits(&case["reclat_radius_bits"]),
            "reclat radius mismatch"
        );
        assert_eq!(
            back.longitude_east_rad.to_bits(),
            bits(&case["reclat_lon_bits"]),
            "reclat lon mismatch"
        );
        assert_eq!(
            back.latitude_rad.to_bits(),
            bits(&case["reclat_lat_bits"]),
            "reclat lat mismatch"
        );
    }

    for case in oracle["srfrec_cases"].as_array().expect("srfrec_cases") {
        let body = iau_body_from_naif_id(case["naif_id"].as_i64().unwrap() as i32);
        let radii = vec3_from_bits(&case["radii_bits"]);
        let ell = BodyEllipsoid::triaxial(radii[0], radii[1], radii[2]).unwrap();
        let lon = f64_from_bits(&case["lon_bits"]);
        let lat = f64_from_bits(&case["lat_bits"]);

        let srf = planetocentric_surface_to_body_fixed(body.frame(), ell, lon, lat).unwrap();
        assert_vec3_bits("srfrec", srf.position_km, &case["rect_bits"]);
    }
}

#[test]
fn planetographic_pgrrec_and_recpgr_match_cspice_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");

    for case in oracle["pgrrec_cases"].as_array().expect("pgrrec_cases") {
        let body = iau_body_from_naif_id(case["naif_id"].as_i64().unwrap() as i32);
        let sense = PositiveLongitudeSense::for_iau_body(body);
        let expected_sense = match case["sense"].as_str().unwrap() {
            "EAST" => PositiveLongitudeSense::East,
            "WEST" => PositiveLongitudeSense::West,
            other => panic!("unexpected sense {other}"),
        };
        assert_eq!(sense, expected_sense, "longitude sense for {body:?}");

        let re = f64_from_bits(&case["re_bits"]);
        let f = f64_from_bits(&case["f_bits"]);
        let lon = f64_from_bits(&case["lon_bits"]);
        let lat = f64_from_bits(&case["lat_bits"]);
        let alt = f64_from_bits(&case["alt_bits"]);

        let ell = BodyEllipsoid::from_flattening(re, f).unwrap();
        let pgr = PlanetographicPosition::from_radians(lon, lat, alt, sense).unwrap();
        let rect = planetographic_to_body_fixed(body.frame(), ell, pgr).unwrap();
        assert_vec3_bits(
            &format!("pgrrec({body:?})"),
            rect.position_km,
            &case["rect_bits"],
        );
    }

    for case in oracle["recpgr_cases"].as_array().expect("recpgr_cases") {
        let body = iau_body_from_naif_id(case["naif_id"].as_i64().unwrap() as i32);
        let sense = PositiveLongitudeSense::for_iau_body(body);
        let re = f64_from_bits(&case["re_bits"]);
        let f = f64_from_bits(&case["f_bits"]);
        let rect = vec3_from_bits(&case["rect_bits"]);

        let ell = BodyEllipsoid::from_flattening(re, f).unwrap();
        let pos = BodyFixedPositionKm::new(body.frame(), rect).unwrap();
        let got = body_fixed_to_planetographic(pos, ell, sense).unwrap();

        assert_eq!(
            got.longitude_rad.to_bits(),
            bits(&case["lon_bits"]),
            "recpgr({body:?}) lon bit mismatch"
        );
        assert_eq!(
            got.latitude_rad.to_bits(),
            bits(&case["lat_bits"]),
            "recpgr({body:?}) lat bit mismatch"
        );
        assert_eq!(
            got.altitude_km.to_bits(),
            bits(&case["alt_bits"]),
            "recpgr({body:?}) alt bit mismatch"
        );
    }
}

#[test]
fn ellipsoid_nearpt_surfnm_surfpt_edpnt_match_cspice_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");

    for (idx, case) in oracle["ellipsoid_cases"]
        .as_array()
        .expect("ellipsoid_cases")
        .iter()
        .enumerate()
    {
        let name = case["name"].as_str().unwrap();
        let radii = vec3_from_bits(&case["radii_bits"]);
        let ell = BodyEllipsoid::triaxial(radii[0], radii[1], radii[2]).unwrap();
        let p = vec3_from_bits(&case["point_bits"]);

        let (np, alt) = ell.nearest_point(p).unwrap();
        assert_vec3_bits(&format!("{name}[{idx}].nearpt"), np, &case["nearpt_bits"]);
        assert_eq!(
            alt.to_bits(),
            bits(&case["alt_bits"]),
            "{name}[{idx}].alt bit mismatch"
        );

        let nm = ell.surface_normal(np).unwrap();
        assert_vec3_bits(&format!("{name}[{idx}].surfnm"), nm, &case["surfnm_bits"]);

        let ed = ell.surface_point_at_direction(p).unwrap();
        assert_vec3_bits(&format!("{name}[{idx}].edpnt"), ed, &case["edpnt_bits"]);

        let ray_origin = vec3_from_bits(&case["ray_origin_bits"]);
        let ray_dir = vec3_from_bits(&case["ray_dir_bits"]);
        let sp = ell
            .surface_intercept(ray_origin, ray_dir)
            .unwrap()
            .expect("ray hits ellipsoid");
        assert_vec3_bits(&format!("{name}[{idx}].surfpt"), sp, &case["surfpt_bits"]);
    }
}

#[test]
fn sub_observer_point_matches_cspice_subpnt_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");
    let mut earth_moon_near: Option<[f64; 3]> = None;
    let mut earth_moon_int: Option<[f64; 3]> = None;

    for case in oracle["subpnt_cases"].as_array().expect("subpnt_cases") {
        let target = case["target"].as_str().unwrap();
        let fixref = frame_from_name(case["fixref"].as_str().unwrap());
        let ell = match target {
            "MOON" => BodyEllipsoid::from_iau_body(IauBody::Moon),
            "EARTH" => BodyEllipsoid::from_iau_body(IauBody::Earth),
            other => panic!("unexpected target {other}"),
        };
        let obs =
            BodyFixedPositionKm::new(fixref, vec3_from_bits(&case["obs_fixed_bits"])).unwrap();
        let method = match case["method"].as_str().unwrap() {
            "NEAR POINT/ELLIPSOID" => SubPointMethod::NearPoint,
            "INTERCEPT/ELLIPSOID" => SubPointMethod::Intercept,
            other => panic!("unexpected method {other}"),
        };

        let res = sub_observer_point_on_body(ell, obs, method).unwrap();
        assert_eq!(res.surface_point.frame, fixref);
        assert_vec3_bits(
            &format!("subpnt({target},{method:?}).spoint"),
            res.surface_point.position_km,
            &case["spoint_bits"],
        );
        assert_vec3_bits(
            &format!("subpnt({target},{method:?}).srfvec"),
            res.observer_to_surface_km,
            &case["srfvec_bits"],
        );

        if target == "EARTH" && case["observer"].as_str().unwrap() == "MOON" {
            match method {
                SubPointMethod::NearPoint => earth_moon_near = Some(res.surface_point.position_km),
                SubPointMethod::Intercept => earth_moon_int = Some(res.surface_point.position_km),
                _ => {}
            }
        }
    }

    // Confirm oblate NearPoint and Intercept genuinely differ on Earth.
    let a = earth_moon_near.expect("Earth/Moon NearPoint");
    let b = earth_moon_int.expect("Earth/Moon Intercept");
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    let sep_km = (dx * dx + dy * dy + dz * dz).sqrt();
    assert!(
        sep_km > 1.0,
        "expected distinct oblate NearPoint and Intercept sub-points, got {sep_km} km"
    );
}

#[test]
fn surface_illumination_matches_cspice_ilumin_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");

    for case in oracle["ilumin_cases"].as_array().expect("ilumin_cases") {
        let body = case["body"].as_str().unwrap();
        let fixref = frame_from_name(case["fixref"].as_str().unwrap());
        let ell = match body {
            "MOON" => BodyEllipsoid::from_iau_body(IauBody::Moon),
            "EARTH" => BodyEllipsoid::from_iau_body(IauBody::Earth),
            other => panic!("unexpected body {other}"),
        };
        let spoint =
            BodyFixedPositionKm::new(fixref, vec3_from_bits(&case["spoint_bits"])).unwrap();
        let obs =
            BodyFixedPositionKm::new(fixref, vec3_from_bits(&case["observer_fixed_bits"])).unwrap();
        let illum =
            BodyFixedPositionKm::new(fixref, vec3_from_bits(&case["illuminator_fixed_bits"]))
                .unwrap();

        let ang = surface_illumination_angles(ell, spoint, obs, illum).unwrap();
        let site = case["site"].as_str().unwrap();
        assert_eq!(
            ang.phase_rad.to_bits(),
            bits(&case["phase_bits"]),
            "{site} phase mismatch"
        );
        assert_eq!(
            ang.incidence_rad.to_bits(),
            bits(&case["incidence_bits"]),
            "{site} incidence mismatch"
        );
        assert_eq!(
            ang.emission_rad.to_bits(),
            bits(&case["emission_bits"]),
            "{site} emission mismatch"
        );
        assert!((ang.illuminator_elevation_deg() - (90.0 - ang.incidence_deg())).abs() < 1.0e-12);
    }
}

#[test]
fn look_angle_from_body_fixed_matches_cspice_azlcpo_none_bit_for_bit() {
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");
    let mut checked = 0usize;

    for case in oracle["azlcpo_cases"].as_array().expect("azlcpo_cases") {
        if case["abcorr"].as_str().unwrap() != "NONE" {
            continue;
        }
        let body = case["body"].as_str().unwrap();
        let fixref = frame_from_name(case["fixref"].as_str().unwrap());
        let site = case["site"].as_str().unwrap();
        let target_id = case["target_id"].as_i64().unwrap() as i32;
        let ell = match body {
            "MOON" => BodyEllipsoid::from_iau_body(IauBody::Moon),
            "EARTH" => BodyEllipsoid::from_iau_body(IauBody::Earth),
            other => panic!("unexpected body {other}"),
        };
        let obs_pos =
            BodyFixedPositionKm::new(fixref, vec3_from_bits(&case["obs_fixed_bits"])).unwrap();
        let target_pos =
            BodyFixedPositionKm::new(fixref, vec3_from_bits(&case["target_fixed_bits"])).unwrap();
        let observer = BodySurfaceObserver::from_body_fixed(obs_pos, ell).unwrap();
        let look = observer.look_angle_from_body_fixed(target_pos).unwrap();

        assert_eq!(
            look.range_km.to_bits(),
            bits(&case["range_km_bits"]),
            "{body}/{site}/{target_id} range_km bit mismatch vs CSPICE azlcpo(NONE)"
        );
        assert_eq!(
            look.azimuth_rad.to_bits(),
            bits(&case["azimuth_rad_bits"]),
            "{body}/{site}/{target_id} azimuth_rad bit mismatch vs CSPICE azlcpo(NONE)"
        );
        assert_eq!(
            look.elevation_rad.to_bits(),
            bits(&case["elevation_rad_bits"]),
            "{body}/{site}/{target_id} elevation_rad bit mismatch vs CSPICE azlcpo(NONE)"
        );
        checked += 1;
    }
    assert_eq!(checked, 8);
}

#[test]
fn surface_observer_look_angles_and_aberration_match_cspice_azlcpo() {
    // Tolerances against CSPICE `azlcpo` below reflect model/unit differences:
    // `observe_from_body_surface` evaluates SSB-barycentric states in AU and
    // special-relativistic Lorentz aberration matching `astro::bodies::observe`
    // (Reference B, verified in `observe_from_body_surface_solar_deflection_matches_reference`),
    // while CSPICE `azlcpo` uses body-centered km arithmetic and linear `v/c`
    // `stelab`. Exact output bits of `observe_from_body_surface` are pinned by
    // the labelled regression lock in `observe_from_body_surface_regression_lock_bits`,
    // and geometric topocentric reduction is pinned bit-for-bit against CSPICE
    // `azlcpo("NONE")` in `look_angle_from_body_fixed_matches_cspice_azlcpo_none_bit_for_bit`.
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");

    let digest = format!("{:x}", Sha256::digest(DE440S_EXCERPT));
    assert_eq!(
        digest,
        oracle["excerpts"]["moon_mars_de440s_excerpt.bsp"]
            .as_str()
            .unwrap()
    );

    let spk = Spk::from_bytes(DE440S_EXCERPT).expect("parse SPK excerpt");
    let mut spk_pool = SpkKernels::new();
    spk_pool.push(spk.clone());
    let moon_pck = BinaryPck::from_bytes(MOON_DE440_BPC).expect("parse Moon DE440 PCK");

    for case in oracle["azlcpo_cases"].as_array().expect("azlcpo_cases") {
        let body = case["body"].as_str().unwrap();
        let fixref = frame_from_name(case["fixref"].as_str().unwrap());
        let site = case["site"].as_str().unwrap();
        let target_id = case["target_id"].as_i64().unwrap() as i32;
        let abcorr = case["abcorr"].as_str().unwrap();
        let et = f64_from_bits(&case["et_bits"]);

        let (ell, orientation) = match body {
            "MOON" => (
                BodyEllipsoid::from_iau_body(IauBody::Moon),
                moon_me_orientation_from_pck(&moon_pck, MoonFrameSeries::De440, et).unwrap(),
            ),
            "EARTH" => (
                BodyEllipsoid::from_iau_body(IauBody::Earth),
                iau_orientation(IauBody::Earth, et).unwrap(),
            ),
            other => panic!("unexpected body {other}"),
        };

        let obs_pos =
            BodyFixedPositionKm::new(fixref, vec3_from_bits(&case["obs_fixed_bits"])).unwrap();
        let observer = BodySurfaceObserver::from_body_fixed(obs_pos, ell).unwrap();

        let exp_range = f64_from_bits(&case["range_km_bits"]);
        let exp_az_deg = f64_from_bits(&case["azimuth_deg_bits"]);
        let exp_el_deg = f64_from_bits(&case["elevation_deg_bits"]);
        let exp_lt = f64_from_bits(&case["lt_s_bits"]);

        let (options, max_ang_deg, max_range_km, check_lt) = match abcorr {
            "NONE" => (BodyObserveOptions::geometric(), 1.0e-11, 1.0e-6, false),
            "CN" => (BodyObserveOptions::astrometric(), 1.0e-10, 1.0e-4, true),
            // CSPICE `CN+S` uses linear `v/c` `stelab` while `observe.rs` uses
            // special-relativistic Lorentz aberration; directions differ by
            // O((v/c)^2) (~1e-8 rad ≈ 6e-7 deg), while range is preserved.
            "CN+S" => (
                BodyObserveOptions::default().with_deflection(false),
                5.0e-6,
                1.0e-4,
                true,
            ),
            other => panic!("unexpected abcorr {other}"),
        };

        let obs = observe_from_body_surface(
            &observer,
            &orientation,
            BodyTarget::Spk {
                kernel: &spk,
                naif_id: target_id,
            },
            options,
        )
        .unwrap();

        let az_err = ang_diff_deg(obs.look_angle.azimuth_deg, exp_az_deg);
        let el_err = (obs.look_angle.elevation_deg - exp_el_deg).abs();
        let range_err = (obs.look_angle.range_km - exp_range).abs();

        assert!(
            az_err <= max_ang_deg,
            "{body}/{site}/{target_id}/{abcorr}: az err {az_err} deg (got {}, exp {exp_az_deg})",
            obs.look_angle.azimuth_deg
        );
        assert!(
            el_err <= max_ang_deg,
            "{body}/{site}/{target_id}/{abcorr}: el err {el_err} deg (got {}, exp {exp_el_deg})",
            obs.look_angle.elevation_deg
        );
        assert!(
            range_err <= max_range_km,
            "{body}/{site}/{target_id}/{abcorr}: range err {range_err} km (got {}, exp {exp_range})",
            obs.look_angle.range_km
        );
        if check_lt {
            assert!(
                (obs.light_time_s - exp_lt).abs() < 1.0e-8,
                "{body}/{site}/{target_id}/{abcorr}: lt err {}",
                (obs.light_time_s - exp_lt).abs()
            );
        }

        // Cross-check SpkKernels and DirectBarycentricStates on Tranquility Base observing Sun.
        if site == "Apollo11_Tranquility" && target_id == 10 && abcorr == "CN+S" {
            let obs_pool = observe_from_body_surface(
                &observer,
                &orientation,
                BodyTarget::SpkKernels {
                    kernels: &spk_pool,
                    naif_id: target_id,
                },
                options,
            )
            .unwrap();
            assert_eq!(obs, obs_pool);

            let moon_ssb = spk.spk_state_in_frame(301, 0, et, 1).unwrap();
            let sun_ssb = spk.spk_state_in_frame(10, 0, et, 1).unwrap();
            let obs_direct = observe_from_body_surface(
                &observer,
                &orientation,
                BodyTarget::DirectBarycentricStates {
                    observer_body_position_km: moon_ssb.position_km,
                    observer_body_velocity_km_s: moon_ssb.velocity_km_s,
                    target_position_km: sun_ssb.position_km,
                    target_velocity_km_s: sun_ssb.velocity_km_s,
                    sun_position_km: Some(sun_ssb.position_km),
                },
                BodyObserveOptions::default(),
            )
            .unwrap();
            let obs_deflect = observe_from_body_surface(
                &observer,
                &orientation,
                BodyTarget::Spk {
                    kernel: &spk,
                    naif_id: target_id,
                },
                BodyObserveOptions::default(),
            )
            .unwrap();
            assert!(
                ang_diff_deg(
                    obs_direct.look_angle.azimuth_deg,
                    obs_deflect.look_angle.azimuth_deg
                ) < 1.0e-7
            );
            assert!(
                (obs_direct.look_angle.elevation_deg - obs_deflect.look_angle.elevation_deg).abs()
                    < 1.0e-7
            );

            // Also verify BarycentricState target variant.
            let obs_bary = observe_from_body_surface(
                &observer,
                &orientation,
                BodyTarget::BarycentricState {
                    kernel: &spk,
                    position_km: sun_ssb.position_km,
                    velocity_km_s: sun_ssb.velocity_km_s,
                },
                BodyObserveOptions::default(),
            )
            .unwrap();
            assert!(
                ang_diff_deg(
                    obs_bary.look_angle.azimuth_deg,
                    obs_deflect.look_angle.azimuth_deg
                ) < 1.0e-7
            );
        }
    }
}

#[test]
fn triaxial_planetographic_inverse_on_phobos_and_io() {
    // CSPICE `pgrrec`/`recpgr` only supports biaxial ellipsoids (a == b).
    // Verify triaxial Gauss-map forward and NEARPT+SURFNM inverse against
    // independent 50-digit `mpmath` solutions with derived error bounds:
    // - Forward: trig + 3 products/sums + sqrt on O(a + |alt|) => <= 16*eps*(a + |alt|).
    // - Inverse: NEARPT bisection at 1e-16 on unit-scaled semi-axes + SURFNM/RECLAT
    //   => <= 1e-12 rad in lon/lat (away from poles) and <= 1e-11 km in alt.
    let oracle: serde_json::Value = serde_json::from_str(ORACLE_JSON).expect("oracle JSON");
    let cases = oracle["triaxial_pgr_mpmath_cases"]
        .as_array()
        .expect("triaxial_pgr_mpmath_cases");
    assert_eq!(cases.len(), 28);

    for case in cases {
        let body = iau_body_from_naif_id(case["naif_id"].as_i64().unwrap() as i32);
        let radii = vec3_from_bits(&case["radii_bits"]);
        let ell = BodyEllipsoid::triaxial(radii[0], radii[1], radii[2]).unwrap();
        assert!(!ell.is_biaxial());
        let sense = match case["sense"].as_str().unwrap() {
            "EAST" => PositiveLongitudeSense::East,
            "WEST" => PositiveLongitudeSense::West,
            other => panic!("unexpected sense {other}"),
        };
        let lon_rad = f64_from_bits(&case["lon_rad_bits"]);
        let lat_rad = f64_from_bits(&case["lat_rad_bits"]);
        let alt_km = f64_from_bits(&case["alt_km_bits"]);
        let rect_ref = vec3_from_bits(&case["rect_mpmath_bits"]);
        let inv_lon_ref = f64_from_bits(&case["inv_lon_mpmath_bits"]);
        let inv_lat_ref = f64_from_bits(&case["inv_lat_mpmath_bits"]);
        let inv_alt_ref = f64_from_bits(&case["inv_alt_mpmath_bits"]);

        let pgr = PlanetographicPosition::from_radians(lon_rad, lat_rad, alt_km, sense).unwrap();
        let rect = planetographic_to_body_fixed(body.frame(), ell, pgr).unwrap();
        let fwd_bound_km = 16.0 * f64::EPSILON * (ell.a_km + alt_km.abs());
        for i in 0..3 {
            let err = (rect.position_km[i] - rect_ref[i]).abs();
            assert!(
                err <= fwd_bound_km,
                "{body:?} {sense:?} fwd[{i}] err {err:e} > bound {fwd_bound_km:e}"
            );
        }

        let back = body_fixed_to_planetographic(rect, ell, sense).unwrap();
        assert!(
            (back.latitude_rad - inv_lat_ref).abs() <= 1.0e-12,
            "{body:?} {sense:?} inv lat err {:e}",
            (back.latitude_rad - inv_lat_ref).abs()
        );
        assert!(
            (back.altitude_km - inv_alt_ref).abs() <= 1.0e-11,
            "{body:?} {sense:?} inv alt err {:e}",
            (back.altitude_km - inv_alt_ref).abs()
        );
        if lat_rad.abs() < 1.57 {
            let lon_err = ang_diff_deg(back.longitude_deg(), inv_lon_ref.to_degrees()).to_radians();
            assert!(
                lon_err <= 1.0e-12,
                "{body:?} {sense:?} inv lon err {lon_err:e}"
            );
        }

        // Verify outward normal at nearest surface point matches input latitude.
        let (base, _) = ell.nearest_point(rect.position_km).unwrap();
        let normal = ell.surface_normal(base).unwrap();
        assert!((normal[2] - libm::sin(lat_rad)).abs() < 1.0e-12);
    }
}

#[test]
fn observe_from_body_surface_solar_deflection_matches_reference() {
    let spk = Spk::from_bytes(DE440S_EXCERPT).expect("parse SPK excerpt");
    let earth_pck = BinaryPck::from_bytes(EARTH_ITRF93_BPC).expect("parse Earth ITRF93 PCK");
    let moon_pck = BinaryPck::from_bytes(MOON_DE440_BPC).expect("parse Moon DE440 PCK");

    // 2023-12-05 00:00:00 UTC: Mars Barycenter (4) lies ~5.0 deg from the Sun,
    // giving ~93 mas of solar gravitational light deflection. At Greenwich at
    // midnight UTC Mars is well below the horizon (nadir < 0.8), so
    // `astro::bodies::observe` applies solar deflection without terrestrial
    // limb deflection, giving a direct Reference B check.
    let utc = UtcInstant::from_utc(2023, 12, 5, 0, 0, 0, 0).expect("valid UTC");
    let ts = utc.try_time_scales().expect("valid time scales");
    let et = (ts.jd_whole - 2_451_545.0 + ts.tdb_fraction) * 86_400.0;

    let station = GeodeticStationKm {
        latitude_deg: 51.476_852,
        longitude_deg: -0.000_5,
        altitude_km: 0.046,
    };
    let (sx, sy, sz) = geodetic_to_itrs(
        station.latitude_deg,
        station.longitude_deg,
        station.altitude_km,
    )
    .unwrap();
    let earth_orient = earth_pck.orientation(3000, 399, et).unwrap();
    let wgs84_ell = BodyEllipsoid::from_flattening(6378.137, 1.0 / 298.257_223_563).unwrap();
    let earth_obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(earth_orient.frame, [sx, sy, sz]).unwrap(),
        wgs84_ell,
    )
    .unwrap();

    // Compare solar deflection shift against Reference B (`astro::bodies::observe`).
    let mut ref_no_def = ObserveOptions::default();
    ref_no_def.deflection = false;
    ref_no_def.aberration = false;
    let mut ref_with_def = ObserveOptions::default();
    ref_with_def.deflection = true;
    ref_with_def.aberration = false;

    let obs_ref_no_def = observe(
        &station,
        utc,
        Target::Spk {
            kernel: &spk,
            naif_id: 4,
        },
        ref_no_def,
    )
    .unwrap();
    let obs_ref_with_def = observe(
        &station,
        utc,
        Target::Spk {
            kernel: &spk,
            naif_id: 4,
        },
        ref_with_def,
    )
    .unwrap();
    assert!(
        obs_ref_with_def.horizontal.elevation_deg < -30.0,
        "expected Mars well below Greenwich horizon so Earth deflection is inactive, got {}",
        obs_ref_with_def.horizontal.elevation_deg
    );

    let body_no_def = observe_from_body_surface(
        &earth_obs,
        &earth_orient,
        BodyTarget::Spk {
            kernel: &spk,
            naif_id: 4,
        },
        BodyObserveOptions::astrometric(),
    )
    .unwrap();
    let body_with_def = observe_from_body_surface(
        &earth_obs,
        &earth_orient,
        BodyTarget::Spk {
            kernel: &spk,
            naif_id: 4,
        },
        BodyObserveOptions::astrometric().with_deflection(true),
    )
    .unwrap();

    let vec_to_radec_deg = |v: [f64; 3]| -> (f64, f64) {
        let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let dec = libm::asin(v[2] / r).to_degrees();
        let mut ra = libm::atan2(v[1], v[0]).to_degrees();
        if ra < 0.0 {
            ra += 360.0;
        }
        (ra, dec)
    };
    let ang_sep_arcsec = |a: [f64; 3], b: [f64; 3]| -> f64 {
        let na = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        let nb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
        let ua = [a[0] / na, a[1] / na, a[2] / na];
        let ub = [b[0] / nb, b[1] / nb, b[2] / nb];
        let dx = ua[0] - ub[0];
        let dy = ua[1] - ub[1];
        let dz = ua[2] - ub[2];
        2.0 * libm::asin(0.5 * (dx * dx + dy * dy + dz * dz).sqrt())
            * (180.0 / std::f64::consts::PI)
            * 3600.0
    };

    let signed_ang_diff_deg = |a: f64, b: f64| -> f64 {
        let mut d = (a - b) % 360.0;
        if d > 180.0 {
            d -= 360.0;
        } else if d < -180.0 {
            d += 360.0;
        }
        d
    };

    let (body_ra_def, body_dec_def) = vec_to_radec_deg(body_with_def.apparent_icrf_km);
    let (body_ra_no, body_dec_no) = vec_to_radec_deg(body_no_def.apparent_icrf_km);

    let ref_dra_arcsec = signed_ang_diff_deg(
        obs_ref_with_def.apparent_icrs.right_ascension_deg,
        obs_ref_no_def.apparent_icrs.right_ascension_deg,
    ) * 3600.0;
    let body_dra_arcsec = signed_ang_diff_deg(body_ra_def, body_ra_no) * 3600.0;
    let ref_ddec_arcsec = (obs_ref_with_def.apparent_icrs.declination_deg
        - obs_ref_no_def.apparent_icrs.declination_deg)
        * 3600.0;
    let body_ddec_arcsec = (body_dec_def - body_dec_no) * 3600.0;

    let earth_shift_arcsec =
        ang_sep_arcsec(body_with_def.apparent_icrf_km, body_no_def.apparent_icrf_km);
    assert!(
        earth_shift_arcsec > 0.03 && earth_shift_arcsec < 0.15,
        "expected ~0.056 arcsec solar deflection for Mars near conjunction, got {earth_shift_arcsec}"
    );
    assert!(
        (body_dra_arcsec - ref_dra_arcsec).abs() < 1.0e-7,
        "dRA mismatch vs observe.rs: {body_dra_arcsec} vs {ref_dra_arcsec} arcsec"
    );
    assert!(
        (body_ddec_arcsec - ref_ddec_arcsec).abs() < 1.0e-7,
        "dDec mismatch vs observe.rs: {body_ddec_arcsec} vs {ref_ddec_arcsec} arcsec"
    );
    assert!(
        ang_diff_deg(
            body_ra_def,
            obs_ref_with_def.apparent_icrs.right_ascension_deg
        ) < 1.0e-8,
        "apparent ICRS RA mismatch vs observe.rs"
    );
    assert!(
        (body_dec_def - obs_ref_with_def.apparent_icrs.declination_deg).abs() < 1.0e-8,
        "apparent ICRS Dec mismatch vs observe.rs"
    );

    // Also verify non-zero solar deflection from Apollo 11 Tranquility Base on the Moon
    // observing Mars Barycenter (4) at ET = 755_000_000.5 against the PPN GR formula.
    let et_moon = 755_000_000.5;
    let moon_ell = BodyEllipsoid::from_iau_body(IauBody::Moon);
    let moon_orient =
        moon_me_orientation_from_pck(&moon_pck, MoonFrameSeries::De440, et_moon).unwrap();
    let site =
        PlanetographicPosition::from_degrees(23.47315, 0.67416, 0.0, PositiveLongitudeSense::East)
            .unwrap();
    let moon_obs =
        BodySurfaceObserver::from_planetographic(MoonFrameSeries::De440.me_frame(), moon_ell, site)
            .unwrap();
    let moon_no_def = observe_from_body_surface(
        &moon_obs,
        &moon_orient,
        BodyTarget::Spk {
            kernel: &spk,
            naif_id: 4,
        },
        BodyObserveOptions::astrometric(),
    )
    .unwrap();
    let moon_with_def = observe_from_body_surface(
        &moon_obs,
        &moon_orient,
        BodyTarget::Spk {
            kernel: &spk,
            naif_id: 4,
        },
        BodyObserveOptions::astrometric().with_deflection(true),
    )
    .unwrap();
    let moon_shift_arcsec =
        ang_sep_arcsec(moon_with_def.apparent_icrf_km, moon_no_def.apparent_icrf_km);

    // Independent analytical GR light deflection for a finite-distance target:
    // delta_theta = (2 * GM_sun / (c^2 * r_obs)) * (sin(phi) / (1 + cos(phi)))
    // where phi = angle(Sun->observer, Sun->target).
    let sun_from_moon = observe_from_body_surface(
        &moon_obs,
        &moon_orient,
        BodyTarget::Spk {
            kernel: &spk,
            naif_id: 10,
        },
        BodyObserveOptions::astrometric(),
    )
    .unwrap();
    let p_vec = moon_no_def.astrometric_icrf_km;
    let s_vec = sun_from_moon.astrometric_icrf_km; // observer -> Sun
    let e_vec = [-s_vec[0], -s_vec[1], -s_vec[2]]; // Sun -> observer
    let q_vec = [
        p_vec[0] + e_vec[0],
        p_vec[1] + e_vec[1],
        p_vec[2] + e_vec[2],
    ]; // Sun -> target
    let norm3 = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let r_obs_m = norm3(e_vec) * 1_000.0;
    let cos_phi = dot3(e_vec, q_vec) / (norm3(e_vec) * norm3(q_vec));
    let sin_phi = (1.0 - cos_phi * cos_phi).sqrt();
    let gm_sun = 1.327_124_400_179_87e20;
    let c = 299_792_458.0;
    let gr_rad = (2.0 * gm_sun / (c * c * r_obs_m)) * (sin_phi / (1.0 + cos_phi));
    let gr_arcsec = gr_rad * (180.0 / std::f64::consts::PI) * 3600.0;
    assert!(
        moon_shift_arcsec > 0.03 && moon_shift_arcsec < 0.15,
        "expected ~0.055 arcsec lunar solar deflection, got {moon_shift_arcsec}"
    );
    assert!(
        (moon_shift_arcsec - gr_arcsec).abs() < 1.0e-5,
        "lunar solar deflection {moon_shift_arcsec} arcsec disagrees with GR formula {gr_arcsec} arcsec"
    );
}

#[test]
fn observe_from_body_surface_regression_lock_bits() {
    // Regression lock (not an external oracle): pins the exact IEEE 754
    // binary64 outputs of `observe_from_body_surface` (SSB-barycentric AU
    // light-time, solar gravitational deflection, and special-relativistic
    // Lorentz aberration) and triaxial planetographic conversions, where
    // CSPICE uses linear `v/c` aberration or has no triaxial counterpart.
    let spk = Spk::from_bytes(DE440S_EXCERPT).expect("parse SPK excerpt");
    let moon_pck = BinaryPck::from_bytes(MOON_DE440_BPC).expect("parse Moon DE440 PCK");
    let et = 755_000_000.5;
    let moon_ell = BodyEllipsoid::from_iau_body(IauBody::Moon);
    let moon_orient = moon_me_orientation_from_pck(&moon_pck, MoonFrameSeries::De440, et).unwrap();
    let site =
        PlanetographicPosition::from_degrees(23.47315, 0.67416, 0.0, PositiveLongitudeSense::East)
            .unwrap();
    let observer =
        BodySurfaceObserver::from_planetographic(MoonFrameSeries::De440.me_frame(), moon_ell, site)
            .unwrap();

    struct ObserveLockCase {
        label: &'static str,
        target_id: i32,
        opts: BodyObserveOptions,
        range: u64,
        az: u64,
        el: u64,
        lt: u64,
        app: [u64; 3],
    }

    let expected = [
        ObserveLockCase {
            label: "moon_sun_none",
            target_id: 10,
            opts: BodyObserveOptions::geometric(),
            range: 0x41a1945ecb0157bc,
            az: 0x4012c6d03bd6b657,
            el: 0xbfd677abe7622f7e,
            lt: 0x0000000000000000,
            app: [0xc1855b28dc6d8aab, 0xc19ebb8a7033f3ee, 0xc18aa845ce8e1d43],
        },
        ObserveLockCase {
            label: "moon_sun_cn",
            target_id: 10,
            opts: BodyObserveOptions::astrometric(),
            range: 0x41a1945ec18f5e81,
            az: 0x4012c6d03beaddfb,
            el: 0xbfd677ac10abc5db,
            lt: 0x407ebe69634e3408,
            app: [0xc1855b28fc30fa3e, 0xc19ebb8a596c8208, 0xc18aa845ba7e5d28],
        },
        ObserveLockCase {
            label: "moon_sun_cns",
            target_id: 10,
            opts: BodyObserveOptions::default().with_deflection(false),
            range: 0x41a1945ec18f5e80,
            az: 0x4012c6d0cf7ebff0,
            el: 0xbfd679537265c376,
            lt: 0x407ebe69634e3408,
            app: [0xc1855ce446d68b83, 0xc19ebb495409b203, 0xc18aa80e6009a8af],
        },
        ObserveLockCase {
            label: "moon_mars_full",
            target_id: 4,
            opts: BodyObserveOptions::default(),
            range: 0x41b63fb71d253507,
            az: 0x4012c39a82ecd5e8,
            el: 0xbfdc245e6d9551da,
            lt: 0x4093746ffd7eb7ff,
            app: [0xc1a1362e995827b2, 0xc1b2c7b478e6880f, 0xc1a0862596d13b4c],
        },
    ];

    for case in expected {
        let obs = observe_from_body_surface(
            &observer,
            &moon_orient,
            BodyTarget::Spk {
                kernel: &spk,
                naif_id: case.target_id,
            },
            case.opts,
        )
        .unwrap();
        assert_eq!(
            obs.look_angle.range_km.to_bits(),
            case.range,
            "{} range_km",
            case.label
        );
        assert_eq!(
            obs.look_angle.azimuth_rad.to_bits(),
            case.az,
            "{} azimuth_rad",
            case.label
        );
        assert_eq!(
            obs.look_angle.elevation_rad.to_bits(),
            case.el,
            "{} elevation_rad",
            case.label
        );
        assert_eq!(
            obs.light_time_s.to_bits(),
            case.lt,
            "{} light_time_s",
            case.label
        );
        for i in 0..3 {
            assert_eq!(
                obs.apparent_icrf_km[i].to_bits(),
                case.app[i],
                "{} apparent_icrf_km[{i}]",
                case.label
            );
        }
    }

    // Regression lock for triaxial planetographic forward and inverse on Phobos.
    let phobos_ell = BodyEllipsoid::from_iau_body(IauBody::Phobos);
    let phobos_pgr =
        PlanetographicPosition::from_degrees(142.0, -51.75, 1.5, PositiveLongitudeSense::West)
            .unwrap();
    let phobos_rect =
        planetographic_to_body_fixed(IauBody::Phobos.frame(), phobos_ell, phobos_pgr).unwrap();
    assert_eq!(
        phobos_rect.position_km.map(f64::to_bits),
        [0xc0212c5a34440516, 0xc01529ef4d3ed2de, 0xc01d7ea38590a644],
        "Phobos triaxial planetographic forward regression lock"
    );
    let phobos_back =
        body_fixed_to_planetographic(phobos_rect, phobos_ell, PositiveLongitudeSense::West)
            .unwrap();
    assert_eq!(
        [
            phobos_back.longitude_rad.to_bits(),
            phobos_back.latitude_rad.to_bits(),
            phobos_back.altitude_km.to_bits(),
        ],
        [0x4003d3b25c13a66b, 0xbfece7143a819a42, 0x3ff7ffffffffffff],
        "Phobos triaxial planetographic inverse regression lock"
    );
}

#[test]
fn frame_safety_poles_and_error_validation() {
    let moon_ell = BodyEllipsoid::from_iau_body(IauBody::Moon);
    let mars_ell = BodyEllipsoid::from_iau_body(IauBody::Mars);

    // Invalid ellipsoid parameters
    assert!(matches!(
        BodyEllipsoid::triaxial(0.0, 1.0, 1.0),
        Err(BodyFrameError::InvalidInput { field: "a_km", .. })
    ));
    assert!(matches!(
        BodyEllipsoid::from_flattening(1000.0, 1.0),
        Err(BodyFrameError::InvalidInput {
            field: "flattening",
            ..
        })
    ));
    assert!(matches!(
        BodyEllipsoid::sphere(f64::NAN),
        Err(BodyFrameError::InvalidInput { .. })
    ));

    // Ray miss returns Ok(None); zero direction returns DegenerateGeometry
    assert_eq!(
        moon_ell
            .surface_intercept([5000.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .unwrap(),
        None
    );
    assert!(matches!(
        moon_ell.surface_intercept([5000.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        Err(BodyFrameError::DegenerateGeometry { .. })
    ));
    assert!(matches!(
        moon_ell.surface_normal([0.0, 0.0, 0.0]),
        Err(BodyFrameError::DegenerateGeometry { .. })
    ));

    // Frame mismatch rejected by look_angle_from_body_fixed, illumination, and observe
    let me_frame = MoonFrameSeries::De440.me_frame();
    let pa_frame = MoonFrameSeries::De440.pa_frame();
    let site_me = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(me_frame, [1737.4, 0.0, 0.0]).unwrap(),
        moon_ell,
    )
    .unwrap();
    let target_pa = BodyFixedPositionKm::new(pa_frame, [10_000.0, 0.0, 0.0]).unwrap();
    assert!(matches!(
        site_me.look_angle_from_body_fixed(target_pa),
        Err(BodyFrameError::FrameMismatch {
            expected,
            actual,
        }) if expected == me_frame && actual == pa_frame
    ));

    let mars_pt = BodyFixedPositionKm::new(IauBody::Mars.frame(), [4000.0, 0.0, 0.0]).unwrap();
    assert!(matches!(
        surface_illumination_angles(moon_ell, site_me.position(), mars_pt, site_me.position()),
        Err(BodyFrameError::FrameMismatch { .. })
    ));

    let iau_moon_orient = iau_orientation(IauBody::Moon, 0.0).unwrap();
    let spk = Spk::from_bytes(DE440S_EXCERPT).unwrap();
    assert!(matches!(
        observe_from_body_surface(
            &site_me,
            &iau_moon_orient,
            BodyTarget::Spk {
                kernel: &spk,
                naif_id: 10,
            },
            BodyObserveOptions::default(),
        ),
        Err(BodyObserveError::BodyFrame(
            BodyFrameError::FrameMismatch { .. }
        ))
    ));

    // Polar observers (North and South pole) produce orthonormal ENU bases and valid look angles
    for z in [mars_ell.c_km, -mars_ell.c_km] {
        let pole = BodySurfaceObserver::from_body_fixed(
            BodyFixedPositionKm::new(IauBody::Mars.frame(), [0.0, 0.0, z]).unwrap(),
            mars_ell,
        )
        .unwrap();
        let enu = pole.local_enu_basis().unwrap();
        assert!((enu.up[2] - z.signum()).abs() < 1.0e-15);
        // Target straight overhead has +90 deg elevation
        let overhead =
            BodyFixedPositionKm::new(IauBody::Mars.frame(), [0.0, 0.0, 2.0 * z]).unwrap();
        let look = pole.look_angle_from_body_fixed(overhead).unwrap();
        assert!((look.elevation_deg - 90.0).abs() < 1.0e-12);
    }
}

#[test]
fn sub_observer_point_never_returns_non_finite_in_ok() {
    let frame = IauBody::Moon.frame();

    // Observer inside giant sphere: Intercept shoots through origin so srfvec overflows f64.
    let big_ell = BodyEllipsoid::sphere(1.5e308).unwrap();
    let inside_obs = BodyFixedPositionKm::new(frame, [1.0e308, 0.0, 0.0]).unwrap();
    assert!(matches!(
        sub_observer_point_on_body(big_ell, inside_obs, SubPointMethod::Intercept),
        Err(BodyFrameError::NonFinite)
    ));

    // Observer outside giant sphere where |obs| overflows f64 but true altitude and range are finite.
    let ell = BodyEllipsoid::sphere(1.0e308).unwrap();
    let diag_obs = BodyFixedPositionKm::new(frame, [1.1e308, 1.1e308, 1.1e308]).unwrap();
    let res = sub_observer_point_on_body(ell, diag_obs, SubPointMethod::Intercept).unwrap();
    assert!(res.altitude_km.is_finite());
    assert!(res.range_km.is_finite());
    assert!(res.observer_to_surface_km.iter().all(|v| v.is_finite()));
    let expected_alt = 2.0 * (0.55e308 * 3.0_f64.sqrt() - 0.5e308);
    assert!(
        (res.altitude_km - expected_alt).abs() <= expected_alt * 1.0e-14,
        "altitude_km {} != {expected_alt}",
        res.altitude_km
    );

    // Observer so far outside small sphere that true range and altitude exceed f64::MAX.
    let small_ell = BodyEllipsoid::sphere(1.0).unwrap();
    let far_obs = BodyFixedPositionKm::new(frame, [1.5e308, 1.5e308, 1.5e308]).unwrap();
    assert!(matches!(
        sub_observer_point_on_body(small_ell, far_obs, SubPointMethod::Intercept),
        Err(BodyFrameError::NonFinite)
    ));
}

#[test]
fn surface_illumination_angles_handles_overflowing_vector_differences() {
    let frame = IauBody::Moon.frame();
    let ell = BodyEllipsoid::sphere(1.0e308).unwrap();
    let spoint = BodyFixedPositionKm::new(frame, [-1.0e308, 0.0, 0.0]).unwrap();
    let obs = BodyFixedPositionKm::new(frame, [1.0e308, 0.0, 0.0]).unwrap();
    let illum = BodyFixedPositionKm::new(frame, [0.0, 1.0e308, 0.0]).unwrap();

    let ang = surface_illumination_angles(ell, spoint, obs, illum).unwrap();
    let pi = std::f64::consts::PI;
    assert!(
        (ang.phase_rad - pi / 4.0).abs() < 1.0e-14,
        "phase={}",
        ang.phase_rad
    );
    assert!(
        (ang.incidence_rad - 3.0 * pi / 4.0).abs() < 1.0e-14,
        "incidence={}",
        ang.incidence_rad
    );
    assert!(
        (ang.emission_rad - pi).abs() < 1.0e-14,
        "emission={}",
        ang.emission_rad
    );

    // Difference components finite, but vector norm overflows f64::MAX.
    let obs2 = BodyFixedPositionKm::new(frame, [0.5e308, 1.5e308, 1.5e308]).unwrap();
    let ang2 = surface_illumination_angles(ell, spoint, obs2, illum).unwrap();
    // obs2 - spoint = [1.5e308, 1.5e308, 1.5e308], parallel to [1, 1, 1]; normal = [-1, 0, 0].
    let expected_em2 = libm::acos(-1.0_f64 / 3.0_f64.sqrt());
    assert!(
        (ang2.emission_rad - expected_em2).abs() < 1.0e-14,
        "emission2={} vs {expected_em2}",
        ang2.emission_rad
    );
}

#[test]
fn surface_intercept_handles_subnormal_and_huge_ray_directions() {
    let big = BodyEllipsoid::sphere(1.0e10).unwrap();
    // Interior origin with subnormal ray direction: must hit +X surface, not return interior origin.
    let hit_inside = big
        .surface_intercept([5.0e9, 0.0, 0.0], [1.0e-320, 0.0, 0.0])
        .unwrap()
        .expect("interior ray must intersect sphere");
    assert!((hit_inside[0] - 1.0e10).abs() < 1.0e-5);
    assert!(hit_inside[1].abs() < 1.0e-5 && hit_inside[2].abs() < 1.0e-5);

    // Exterior origin aimed directly at center with subnormal ray direction: must hit, not miss.
    let hit_outside = big
        .surface_intercept([2.0e10, 0.0, 0.0], [-1.0e-320, 0.0, 0.0])
        .unwrap()
        .expect("ray aimed at center must intersect sphere");
    assert!((hit_outside[0] - 1.0e10).abs() < 1.0e-5);

    // Small sphere with huge ray direction: must not overflow u/a into Err(NonFinite).
    let small = BodyEllipsoid::sphere(0.1).unwrap();
    let hit_huge = small
        .surface_intercept([2.0, 0.0, 0.0], [-1.0e308, 0.0, 0.0])
        .unwrap()
        .expect("huge direction ray aimed at center must intersect sphere");
    assert!((hit_huge[0] - 0.1).abs() < 1.0e-15);
    assert!(hit_huge[1].abs() < 1.0e-15 && hit_huge[2].abs() < 1.0e-15);
}

#[test]
fn surface_point_at_direction_handles_extreme_vector_scales() {
    let sph = BodyEllipsoid::sphere(1000.0).unwrap();
    let p_huge = sph.surface_point_at_direction([1.0e200, 0.0, 0.0]).unwrap();
    assert_eq!(p_huge, [1000.0, 0.0, 0.0]);

    let p_tiny = sph
        .surface_point_at_direction([1.0e-200, 0.0, 0.0])
        .unwrap();
    assert_eq!(p_tiny, [1000.0, 0.0, 0.0]);

    let phobos = BodyEllipsoid::from_iau_body(IauBody::Phobos);
    let ref_pt = phobos.surface_point_at_direction([3.0, 4.0, -2.0]).unwrap();
    let scaled_huge = phobos
        .surface_point_at_direction([3.0e250, 4.0e250, -2.0e250])
        .unwrap();
    let scaled_tiny = phobos
        .surface_point_at_direction([3.0e-250, 4.0e-250, -2.0e-250])
        .unwrap();
    for i in 0..3 {
        assert!((scaled_huge[i] - ref_pt[i]).abs() < 1.0e-13);
        assert!((scaled_tiny[i] - ref_pt[i]).abs() < 1.0e-13);
    }
}

#[test]
fn high_aspect_ratio_ellipsoid_surface_normal_and_planetographic_altitude() {
    let ell = BodyEllipsoid::oblate(1.0e170, 1.0).unwrap();
    let n = ell.surface_normal([1.0e170, 0.0, 0.0]).unwrap();
    assert_eq!(n, [1.0, 0.0, 0.0]);

    // When a1*a1 underflows while point[2] is tiny non-zero, normal must still point along +X.
    let n_mixed = ell.surface_normal([1.0e170, 0.0, 1.0e-200]).unwrap();
    assert!((n_mixed[0] - 1.0).abs() < 1.0e-15);
    assert!(n_mixed[2].abs() < 1.0e-20);

    // planetographic_to_body_fixed must preserve altitude along the outward normal.
    let pgr = PlanetographicPosition::from_degrees(0.0, 0.0, 1.0e169, PositiveLongitudeSense::East)
        .unwrap();
    let pos = planetographic_to_body_fixed(IauBody::Mars.frame(), ell, pgr).unwrap();
    assert!(
        (pos.position_km[0] - 1.1e170).abs() <= 1.0e155,
        "altitude was dropped: got {:?}",
        pos.position_km
    );
}

#[test]
fn observer_rejects_body_center_and_uses_true_normal_inside_prolate_ellipsoid() {
    let moon_ell = BodyEllipsoid::from_iau_body(IauBody::Moon);
    let center = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(IauBody::Moon.frame(), [0.0, 0.0, 0.0]).unwrap(),
        moon_ell,
    )
    .unwrap();
    assert!(matches!(
        center.surface_normal(),
        Err(BodyFrameError::DegenerateGeometry { .. })
    ));
    assert!(matches!(
        center.local_enu_basis(),
        Err(BodyFrameError::DegenerateGeometry { .. })
    ));
    let target = BodyFixedPositionKm::new(IauBody::Moon.frame(), [5000.0, 0.0, 0.0]).unwrap();
    assert!(matches!(
        center.look_angle_from_body_fixed(target),
        Err(BodyFrameError::DegenerateGeometry { .. })
    ));

    // Inside a prolate ellipsoid on the Z-axis, the nearest surface point is near the equator,
    // so local Up must agree with surface_normal(), not be forced to +Z.
    let prolate = BodyEllipsoid::oblate(10.0, 20.0).unwrap();
    let obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(IauBody::Mars.frame(), [0.0, 0.0, 1.0]).unwrap(),
        prolate,
    )
    .unwrap();
    let normal = obs.surface_normal().unwrap();
    let enu = obs.local_enu_basis().unwrap();
    assert!(
        normal[2].abs() < 0.5,
        "expected non-polar normal, got {normal:?}"
    );
    for i in 0..3 {
        assert!(
            (enu.up[i] - normal[i]).abs() < 1.0e-15,
            "enu.up {:?} disagrees with surface_normal {:?}",
            enu.up,
            normal
        );
    }
}

#[test]
fn surface_intercept_handles_subnormal_outgoing_rays_and_overflowing_origin() {
    // Strictly outside the unit sphere with a subnormal ray directed away in +X:
    // must miss rather than returning a point behind the ray origin (t < 0).
    let unit = BodyEllipsoid::sphere(1.0).unwrap();
    let origin = [1.0e-6, 0.999_999_999_999_9, 0.0];
    assert_eq!(
        unit.surface_intercept(origin, [1.0e-320, 0.0, 0.0])
            .unwrap(),
        None
    );

    // Reversing the subnormal ray points into the sphere and must hit on the +X hemisphere.
    let inward = unit
        .surface_intercept(origin, [-1.0e-320, 0.0, 0.0])
        .unwrap()
        .expect("inward subnormal ray must intersect unit sphere");
    assert!(inward[0] > 0.0 && inward[0] < origin[0]);
    assert!((inward[1] - origin[1]).abs() < 1.0e-15);
    assert!(
        ((inward[0] * inward[0] + inward[1] * inward[1] + inward[2] * inward[2]).sqrt() - 1.0)
            .abs()
            < 1.0e-15
    );

    // Small sphere with huge origin where `origin / a` overflows f64:
    // aimed at the center must return [0.1, 0, 0], clear miss must return None.
    let small = BodyEllipsoid::sphere(0.1).unwrap();
    let hit = small
        .surface_intercept([1.0e308, 0.0, 0.0], [-1.0, 0.0, 0.0])
        .unwrap()
        .expect("ray aimed at center must hit small sphere");
    assert_eq!(hit, [0.1, 0.0, 0.0]);
    assert_eq!(
        small
            .surface_intercept([1.0e308, 1.0, 0.0], [-1.0, 0.0, 0.0])
            .unwrap(),
        None
    );
    assert_eq!(
        small
            .surface_intercept([1.0e308, 0.0, 0.0], [1.0, 0.0, 0.0])
            .unwrap(),
        None
    );

    // Extreme scale ratio where `origin_x / a` overflows while perpendicular offset `origin_y / a = 0.5`:
    // the small perpendicular offset must be preserved rather than underflowing to 0.
    let tiny = BodyEllipsoid::sphere(1.0e-50).unwrap();
    let off_axis = tiny
        .surface_intercept([1.0e300, 5.0e-51, 0.0], [-1.0, 0.0, 0.0])
        .unwrap()
        .expect("off-axis ray at impact parameter 0.5*R must intersect sphere");
    let expected_x = 0.75_f64.sqrt() * 1.0e-50;
    assert!(((off_axis[0] - expected_x) / expected_x).abs() < 1.0e-14);
    assert!(((off_axis[1] - 5.0e-51) / 5.0e-51).abs() < 1.0e-14);
    assert_eq!(off_axis[2], 0.0);

    // Finite `origin / a` whose perpendicular component overflows f64 inside `vperp`: must miss cleanly.
    assert_eq!(
        unit.surface_intercept([1.5e308, 1.5e308, 0.0], [1.0, -0.5, 0.0])
            .unwrap(),
        None
    );

    // Intercept sub-observer point when `observer / a` overflows but the full result is finite.
    let frame = IauBody::Moon.frame();
    let obs = BodyFixedPositionKm::new(frame, [1.0e308, 0.0, 0.0]).unwrap();
    let sub = sub_observer_point_on_body(small, obs, SubPointMethod::Intercept).unwrap();
    assert_eq!(sub.surface_point.position_km, [0.1, 0.0, 0.0]);
    assert_eq!(sub.range_km, 1.0e308);
    assert_eq!(sub.altitude_km, 1.0e308);
    assert_eq!(sub.surface_normal, [1.0, 0.0, 0.0]);

    // Diagonal observer where `observer / a` overflows: exact `y x x = 0` must still hit the surface.
    let diag = BodyFixedPositionKm::new(frame, [0.3e308, 0.7e308, 0.0]).unwrap();
    let sub_diag = sub_observer_point_on_body(small, diag, SubPointMethod::Intercept).unwrap();
    let norm = (0.09_f64 + 0.49_f64).sqrt();
    assert!((sub_diag.surface_point.position_km[0] - 0.1 * 0.3 / norm).abs() < 1.0e-15);
    assert!((sub_diag.surface_point.position_km[1] - 0.1 * 0.7 / norm).abs() < 1.0e-15);
    assert_eq!(sub_diag.surface_point.position_km[2], 0.0);
    assert!(sub_diag.range_km.is_finite() && sub_diag.altitude_km.is_finite());
}

#[test]
fn planetographic_to_body_fixed_handles_prolate_triaxial_and_tiny_ellipsoids() {
    let frame = IauBody::Mars.frame();

    // Extreme prolate biaxial ellipsoid at equator (lat = 0):
    // must return [1, 0, 0], not fail from `(+inf) * 0.0 = NaN`.
    let prolate = BodyEllipsoid::oblate(1.0, 1.0e200).unwrap();
    let pgr_eq =
        PlanetographicPosition::from_radians(0.0, 0.0, 0.0, PositiveLongitudeSense::East).unwrap();
    let pos_eq = planetographic_to_body_fixed(frame, prolate, pgr_eq).unwrap();
    assert_eq!(pos_eq.position_km, [1.0, 0.0, 0.0]);
    let obs_eq = BodySurfaceObserver::from_planetographic(frame, prolate, pgr_eq).unwrap();
    assert_eq!(obs_eq.position().position_km, [1.0, 0.0, 0.0]);

    // Non-zero altitude at equator on the same prolate ellipsoid.
    let pgr_eq_alt =
        PlanetographicPosition::from_radians(0.0, 0.0, 5.0, PositiveLongitudeSense::East).unwrap();
    let pos_eq_alt = planetographic_to_body_fixed(frame, prolate, pgr_eq_alt).unwrap();
    assert_eq!(pos_eq_alt.position_km, [6.0, 0.0, 0.0]);

    // Tiny latitude on extreme prolate ellipsoid:
    // `(a cos(lat), c sin(lat)) ≈ (1, 1e50)`, so surface point is `[1e-50, 0, 1e200]`.
    let pgr_tiny_lat =
        PlanetographicPosition::from_radians(0.0, 1.0e-150, 0.0, PositiveLongitudeSense::East)
            .unwrap();
    let pos_tiny_lat = planetographic_to_body_fixed(frame, prolate, pgr_tiny_lat).unwrap();
    assert!(((pos_tiny_lat.position_km[0] - 1.0e-50) / 1.0e-50).abs() < 1.0e-14);
    assert_eq!(pos_tiny_lat.position_km[1], 0.0);
    assert!(((pos_tiny_lat.position_km[2] - 1.0e200) / 1.0e200).abs() < 1.0e-14);

    // Extreme triaxial ellipsoid at lat = 0, lon = 0 and at tiny lon = 1e-150 rad.
    let triaxial = BodyEllipsoid::triaxial(1.0, 1.0e200, 1.0).unwrap();
    let pos_tri = planetographic_to_body_fixed(frame, triaxial, pgr_eq).unwrap();
    assert_eq!(pos_tri.position_km, [1.0, 0.0, 0.0]);
    let pgr_tiny_lon =
        PlanetographicPosition::from_radians(1.0e-150, 0.0, 0.0, PositiveLongitudeSense::East)
            .unwrap();
    let pos_tri_lon = planetographic_to_body_fixed(frame, triaxial, pgr_tiny_lon).unwrap();
    assert!(((pos_tri_lon.position_km[0] - 1.0e-50) / 1.0e-50).abs() < 1.0e-14);
    assert!(((pos_tri_lon.position_km[1] - 1.0e200) / 1.0e200).abs() < 1.0e-14);
    assert_eq!(pos_tri_lon.position_km[2], 0.0);

    // Subnormal-radius sphere where `1 / big` overflows in the fast path.
    let tiny_sphere = BodyEllipsoid::sphere(1.0e-310).unwrap();
    let pos_tiny = planetographic_to_body_fixed(frame, tiny_sphere, pgr_eq).unwrap();
    assert_eq!(pos_tiny.position_km, [1.0e-310, 0.0, 0.0]);
    let obs_tiny = BodySurfaceObserver::from_planetographic(frame, tiny_sphere, pgr_eq).unwrap();
    assert_eq!(obs_tiny.position().position_km, [1.0e-310, 0.0, 0.0]);
}

#[test]
fn high_aspect_ratio_surface_projection_and_intercept_preserve_direction() {
    let frame = IauBody::Mars.frame();
    let prolate = BodyEllipsoid::oblate(1.0e-165, 1.0e165).unwrap();
    let oblate = BodyEllipsoid::oblate(1.0e165, 1.0e-165).unwrap();

    // Exact radial projection of [1, 0, 1] onto both ellipsoids is
    // [1e-165, 0, 1e-165] (since (1e-165 / 1e165)^2 = 1e-660 << 1).
    // ScaledF64 arithmetic introduces at most 4 ULP (~1e-15 relative).
    for ell in [prolate, oblate] {
        let ep = ell.surface_point_at_direction([1.0, 0.0, 1.0]).unwrap();
        assert!(((ep[0] - 1.0e-165) / 1.0e-165).abs() < 1.0e-14, "ep={ep:?}");
        assert_eq!(ep[1], 0.0);
        assert!(((ep[2] - 1.0e-165) / 1.0e-165).abs() < 1.0e-14, "ep={ep:?}");

        let srf =
            planetocentric_surface_to_body_fixed(frame, ell, 0.0, std::f64::consts::FRAC_PI_4)
                .unwrap();
        assert!(
            ((srf.position_km[0] - 1.0e-165) / 1.0e-165).abs() < 1.0e-14,
            "srf={:?}",
            srf.position_km
        );
        assert_eq!(srf.position_km[1], 0.0);
        assert!(
            ((srf.position_km[2] - 1.0e-165) / 1.0e-165).abs() < 1.0e-14,
            "srf={:?}",
            srf.position_km
        );

        let hit = ell
            .surface_intercept([1.0e200, 0.0, 1.0e200], [-1.0, 0.0, -1.0])
            .unwrap()
            .expect("ray aimed along [-1, 0, -1] through origin must hit surface");
        assert!(
            ((hit[0] - 1.0e-165) / 1.0e-165).abs() < 1.0e-14,
            "hit={hit:?}"
        );
        assert_eq!(hit[1], 0.0);
        assert!(
            ((hit[2] - 1.0e-165) / 1.0e-165).abs() < 1.0e-14,
            "hit={hit:?}"
        );

        let obs = BodyFixedPositionKm::new(frame, [1.0e200, 0.0, 1.0e200]).unwrap();
        let sub = sub_observer_point_on_body(ell, obs, SubPointMethod::Intercept).unwrap();
        assert!(
            ((sub.surface_point.position_km[0] - 1.0e-165) / 1.0e-165).abs() < 1.0e-14,
            "sub={:?}",
            sub.surface_point.position_km
        );
        assert_eq!(sub.surface_point.position_km[1], 0.0);
        assert!(
            ((sub.surface_point.position_km[2] - 1.0e-165) / 1.0e-165).abs() < 1.0e-14,
            "sub={:?}",
            sub.surface_point.position_km
        );
    }

    // Off-axis ray with a tiny perpendicular component on a high-aspect-ratio
    // prolate ellipsoid must preserve z = 1e-165 rather than dropping p_s[2].
    let off_z = prolate
        .surface_intercept([1.0e200, 0.0, 1.0e-165], [-1.0, 0.0, 0.0])
        .unwrap()
        .expect("off-axis horizontal ray must intersect prolate surface");
    assert!(((off_z[0] - 1.0e-165) / 1.0e-165).abs() < 1.0e-14);
    assert_eq!(off_z[1], 0.0);
    assert!(((off_z[2] - 1.0e-165) / 1.0e-165).abs() < 1.0e-14);
}

#[test]
fn nearest_point_and_callers_handle_subnormal_distant_and_high_aspect_ellipsoids() {
    let frame = IauBody::Mars.frame();
    let pgr_eq =
        PlanetographicPosition::from_radians(0.0, 0.0, 0.0, PositiveLongitudeSense::East).unwrap();

    // 1. Subnormal-radius sphere and triaxial ellipsoid where `1 / min_axis` overflows f64.
    let tiny_sphere = BodyEllipsoid::sphere(1.0e-310).unwrap();
    let pos_tiny = planetographic_to_body_fixed(frame, tiny_sphere, pgr_eq).unwrap();
    let obs_tiny = BodySurfaceObserver::from_planetographic(frame, tiny_sphere, pgr_eq).unwrap();
    let (np_tiny, alt_tiny) = tiny_sphere.nearest_point(pos_tiny.position_km).unwrap();
    assert_eq!(np_tiny, [1.0e-310, 0.0, 0.0]);
    assert_eq!(alt_tiny, 0.0);
    let pgr_tiny_back =
        body_fixed_to_planetographic(pos_tiny, tiny_sphere, PositiveLongitudeSense::East).unwrap();
    assert_eq!(pgr_tiny_back.longitude_rad, 0.0);
    assert_eq!(pgr_tiny_back.latitude_rad, 0.0);
    assert_eq!(pgr_tiny_back.altitude_km, 0.0);
    let sub_tiny =
        sub_observer_point_on_body(tiny_sphere, pos_tiny, SubPointMethod::NearPoint).unwrap();
    assert_eq!(sub_tiny.surface_point.position_km, [1.0e-310, 0.0, 0.0]);
    assert_eq!(sub_tiny.altitude_km, 0.0);
    assert_eq!(sub_tiny.surface_normal, [1.0, 0.0, 0.0]);
    assert_eq!(obs_tiny.surface_normal().unwrap(), [1.0, 0.0, 0.0]);
    let enu_tiny = obs_tiny.local_enu_basis().unwrap();
    assert_eq!(enu_tiny.up, [1.0, 0.0, 0.0]);
    assert_eq!(enu_tiny.north, [0.0, 0.0, 1.0]);
    assert_eq!(enu_tiny.east, [0.0, 1.0, 0.0]);
    let target_zenith = BodyFixedPositionKm::new(frame, [1.0, 0.0, 0.0]).unwrap();
    let look_tiny = obs_tiny.look_angle_from_body_fixed(target_zenith).unwrap();
    assert!((look_tiny.elevation_deg - 90.0).abs() < 1.0e-12);

    // Subnormal triaxial ellipsoid checked against 1000-digit Decimal reference.
    // Subnormal quantization at 1e-310 has ~47 bits of significand (~1e-13 relative).
    let tiny_tri = BodyEllipsoid::triaxial(1.0e-310, 2.0e-310, 3.0e-310).unwrap();
    let (np_tt, alt_tt) = tiny_tri
        .nearest_point([5.0e-310, -4.0e-310, 3.0e-310])
        .unwrap();
    let ref_tt = [
        5.4377717969444e-311,
        -1.3120192865992e-310,
        1.57022913635987e-310,
    ];
    let ref_alt_tt = 5.3969812731138e-310;
    for i in 0..3 {
        assert!(
            ((np_tt[i] - ref_tt[i]) / ref_tt[i]).abs() < 1.0e-11,
            "tiny_tri[{i}]={} vs {}",
            np_tt[i],
            ref_tt[i]
        );
    }
    assert!(((alt_tt - ref_alt_tt) / ref_alt_tt).abs() < 1.0e-11);

    // 2. Distant observers where `point / min_axis` or `sqrt(axis * |point|)` exceeds SPICELIB guard.
    let small_sph = BodyEllipsoid::sphere(0.1).unwrap();
    let small_obl = BodyEllipsoid::oblate(0.1, 0.05).unwrap();
    let far_x = BodyFixedPositionKm::new(frame, [1.0e308, 0.0, 0.0]).unwrap();
    for ell in [small_sph, small_obl] {
        let (np, alt) = ell.nearest_point(far_x.position_km).unwrap();
        assert_eq!(np, [0.1, 0.0, 0.0]);
        assert_eq!(alt, 1.0e308);
        let pgr = body_fixed_to_planetographic(far_x, ell, PositiveLongitudeSense::East).unwrap();
        assert_eq!(pgr.longitude_rad, 0.0);
        assert_eq!(pgr.latitude_rad, 0.0);
        assert_eq!(pgr.altitude_km, 1.0e308);
        let sub = sub_observer_point_on_body(ell, far_x, SubPointMethod::NearPoint).unwrap();
        assert_eq!(sub.surface_point.position_km, [0.1, 0.0, 0.0]);
        assert_eq!(sub.altitude_km, 1.0e308);
        assert_eq!(sub.surface_normal, [1.0, 0.0, 0.0]);
        let obs = BodySurfaceObserver::from_body_fixed(far_x, ell).unwrap();
        assert_eq!(obs.surface_normal().unwrap(), [1.0, 0.0, 0.0]);
        assert_eq!(obs.local_enu_basis().unwrap().up, [1.0, 0.0, 0.0]);
    }

    let unit = BodyEllipsoid::sphere(1.0).unwrap();
    let (np_u, alt_u) = unit.nearest_point([1.0e307, 0.0, 0.0]).unwrap();
    assert_eq!(np_u, [1.0, 0.0, 0.0]);
    assert_eq!(alt_u, 1.0e307);

    // Off-axis distant points checked against 1000-digit Decimal solutions of the
    // exact secular equation (bound: 52-bit ScaledF64 root convergence <= 1e-13 relative).
    let tri123 = BodyEllipsoid::triaxial(1.0, 2.0, 3.0).unwrap();
    let (np_d1, alt_d1) = tri123.nearest_point([1.0e307, 2.0e307, 3.0e307]).unwrap();
    let ref_d1 = [0.10101525445522108, 0.8081220356417687, 2.727411870290969];
    let ref_alt_d1 = 3.7416573867739415e307;
    for i in 0..3 {
        assert!(((np_d1[i] - ref_d1[i]) / ref_d1[i]).abs() < 1.0e-13);
    }
    assert!(((alt_d1 - ref_alt_d1) / ref_alt_d1).abs() < 1.0e-13);

    let (np_d2, alt_d2) = small_obl
        .nearest_point([3.0e307, 4.0e307, 5.0e307])
        .unwrap();
    let ref_d2 = [0.05366563145999496, 0.07155417527999328, 0.0223606797749979];
    let ref_alt_d2 = 7.071067811865476e307;
    for i in 0..3 {
        assert!(((np_d2[i] - ref_d2[i]) / ref_d2[i]).abs() < 1.0e-13);
    }
    assert!(((alt_d2 - ref_alt_d2) / ref_alt_d2).abs() < 1.0e-13);

    // True nearest-point altitude exceeding f64::MAX must return Err(NonFinite)
    // from nearest_point, while surface_normal / local_enu_basis still succeed.
    let overflow_pos = BodyFixedPositionKm::new(frame, [1.5e308, 1.5e308, 1.5e308]).unwrap();
    assert!(matches!(
        unit.nearest_point(overflow_pos.position_km),
        Err(BodyFrameError::NonFinite)
    ));
    let obs_over = BodySurfaceObserver::from_body_fixed(overflow_pos, unit).unwrap();
    let n_over = obs_over.surface_normal().unwrap();
    let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();
    for c in n_over {
        assert!((c - inv_sqrt3).abs() < 1.0e-15);
    }
    assert_eq!(obs_over.local_enu_basis().unwrap().up, n_over);

    // Sphere of radius f64::MAX where `1 / (1 / f64::MAX)` overflows to +inf.
    let max_sph = BodyEllipsoid::sphere(f64::MAX).unwrap();
    let (np_max, alt_max) = max_sph.nearest_point([f64::MAX, 0.0, 0.0]).unwrap();
    assert_eq!(np_max, [f64::MAX, 0.0, 0.0]);
    assert_eq!(alt_max, 0.0);

    // 3. High-aspect-ratio prolate and oblate ellipsoids across all callers.
    let prolate = BodyEllipsoid::oblate(1.0, 1.0e200).unwrap();
    let pos_pro_eq = planetographic_to_body_fixed(frame, prolate, pgr_eq).unwrap();
    let obs_pro_eq = BodySurfaceObserver::from_planetographic(frame, prolate, pgr_eq).unwrap();
    assert_eq!(
        prolate.nearest_point(pos_pro_eq.position_km).unwrap(),
        ([1.0, 0.0, 0.0], 0.0)
    );
    let pgr_pro_back =
        body_fixed_to_planetographic(pos_pro_eq, prolate, PositiveLongitudeSense::East).unwrap();
    assert_eq!(pgr_pro_back.longitude_rad, 0.0);
    assert_eq!(pgr_pro_back.latitude_rad, 0.0);
    assert_eq!(pgr_pro_back.altitude_km, 0.0);
    let sub_pro =
        sub_observer_point_on_body(prolate, pos_pro_eq, SubPointMethod::NearPoint).unwrap();
    assert_eq!(sub_pro.surface_point.position_km, [1.0, 0.0, 0.0]);
    assert_eq!(sub_pro.altitude_km, 0.0);
    assert_eq!(sub_pro.surface_normal, [1.0, 0.0, 0.0]);
    assert_eq!(obs_pro_eq.surface_normal().unwrap(), [1.0, 0.0, 0.0]);
    assert_eq!(obs_pro_eq.local_enu_basis().unwrap().up, [1.0, 0.0, 0.0]);
    let look_pro = obs_pro_eq
        .look_angle_from_body_fixed(BodyFixedPositionKm::new(frame, [10.0, 0.0, 0.0]).unwrap())
        .unwrap();
    assert!((look_pro.elevation_deg - 90.0).abs() < 1.0e-12);
    assert!((look_pro.range_km - 9.0).abs() < 1.0e-14);

    let oblate = BodyEllipsoid::oblate(1.0e170, 1.0).unwrap();
    let pos_obl_eq = planetographic_to_body_fixed(frame, oblate, pgr_eq).unwrap();
    let obs_obl_eq = BodySurfaceObserver::from_planetographic(frame, oblate, pgr_eq).unwrap();
    assert_eq!(
        oblate.nearest_point(pos_obl_eq.position_km).unwrap(),
        ([1.0e170, 0.0, 0.0], 0.0)
    );
    let pgr_obl_back =
        body_fixed_to_planetographic(pos_obl_eq, oblate, PositiveLongitudeSense::East).unwrap();
    assert_eq!(pgr_obl_back.longitude_rad, 0.0);
    assert_eq!(pgr_obl_back.latitude_rad, 0.0);
    assert_eq!(pgr_obl_back.altitude_km, 0.0);
    let sub_obl =
        sub_observer_point_on_body(oblate, pos_obl_eq, SubPointMethod::NearPoint).unwrap();
    assert_eq!(sub_obl.surface_point.position_km, [1.0e170, 0.0, 0.0]);
    assert_eq!(sub_obl.altitude_km, 0.0);
    assert_eq!(sub_obl.surface_normal, [1.0, 0.0, 0.0]);
    assert_eq!(obs_obl_eq.surface_normal().unwrap(), [1.0, 0.0, 0.0]);
    assert_eq!(obs_obl_eq.local_enu_basis().unwrap().up, [1.0, 0.0, 0.0]);

    // Non-trivial exterior, interior, and evolute cases on high-aspect-ratio ellipsoids
    // checked against 1000-digit Decimal solutions (relative bound <= 1e-13).
    let (np_po, alt_po) = prolate.nearest_point([1.0, 0.0, 1.0e200]).unwrap();
    assert!(((np_po[0] - 5.848035476425732e-134) / 5.848035476425732e-134).abs() < 1.0e-13);
    assert_eq!(np_po[1], 0.0);
    assert_eq!(np_po[2], 1.0e200);
    assert!((alt_po - 1.0).abs() < 1.0e-13);

    let (np_pe, alt_pe) = prolate
        .nearest_point([0.0, 0.0, 1.0e200 * (1.0 - 1.0e-15)])
        .unwrap();
    assert!(((np_pe[0] - 4.516159754056963e-8) / 4.516159754056963e-8).abs() < 1.0e-13);
    assert_eq!(np_pe[1], 0.0);
    assert!(((np_pe[2] - 9.99999999999999e199) / 9.99999999999999e199).abs() < 1.0e-14);
    assert!(((alt_pe - (-4.516159754056963e-8)) / 4.516159754056963e-8).abs() < 1.0e-13);

    let (np_oo, alt_oo) = oblate.nearest_point([1.0e170, 0.0, 1.0e170]).unwrap();
    assert_eq!(np_oo[0], 1.0e170);
    assert_eq!(np_oo[1], 0.0);
    assert!(((np_oo[2] - 2.7144176165949063e-57) / 2.7144176165949063e-57).abs() < 1.0e-13);
    assert!(((alt_oo - 1.0e170) / 1.0e170).abs() < 1.0e-14);

    let (np_of, alt_of) = oblate.nearest_point([1.0e169, 0.0, 1.0e-20]).unwrap();
    assert!(((np_of[0] - 1.0e169) / 1.0e169).abs() < 1.0e-14);
    assert_eq!(np_of[1], 0.0);
    assert!(((np_of[2] - 0.99498743710662) / 0.99498743710662).abs() < 1.0e-13);
    assert!(((alt_of - (-0.99498743710662)) / 0.99498743710662).abs() < 1.0e-13);

    let (np_oe, alt_oe) = oblate.nearest_point([1.0e169, 0.0, 0.0]).unwrap();
    assert!(((np_oe[0] - 1.0e169) / 1.0e169).abs() < 1.0e-14);
    assert_eq!(np_oe[1], 0.0);
    assert!(((np_oe[2] - 0.99498743710662) / 0.99498743710662).abs() < 1.0e-13);
    assert!(((alt_oe - (-0.99498743710662)) / 0.99498743710662).abs() < 1.0e-13);
}

#[test]
fn high_aspect_ratio_near_point_and_intercept_preserve_scaled_outward_normal() {
    let frame = IauBody::Mars.frame();
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

    // 1. Oblate and triaxial flat ellipsoids where base[2] underflows to 0.0 in f64
    //    while the exact outward normal is nearly vertical or 45 deg.
    //    500-digit Decimal reference at [1 + 1e-10, 0, 100]:
    //    base = [1, 0, 0], alt = 100, normal = [1.000000082740371e-12, 0, 1],
    //    lat_deg = 89.99999999994272.
    let flat_oblate = BodyEllipsoid::oblate(1.0, 1.0e-200).unwrap();
    let flat_triaxial = BodyEllipsoid::triaxial(1.0, 2.0, 1.0e-200).unwrap();
    for ell in [flat_oblate, flat_triaxial] {
        let near_rim = BodyFixedPositionKm::new(frame, [1.0 + 1.0e-10, 0.0, 100.0]).unwrap();
        let pgr_rim =
            body_fixed_to_planetographic(near_rim, ell, PositiveLongitudeSense::East).unwrap();
        assert_eq!(pgr_rim.longitude_rad, 0.0);
        assert!(
            (pgr_rim.latitude_deg() - 89.99999999994272).abs() < 1.0e-9,
            "lat_deg={}",
            pgr_rim.latitude_deg()
        );
        assert!((pgr_rim.altitude_km - 100.0).abs() < 1.0e-12);

        let obs_rim = BodySurfaceObserver::from_body_fixed(near_rim, ell).unwrap();
        let n_rim = obs_rim.surface_normal().unwrap();
        assert!(
            (n_rim[0] - 1.000000082740371e-12).abs() < 1.0e-14,
            "n={n_rim:?}"
        );
        assert_eq!(n_rim[1], 0.0);
        assert!((n_rim[2] - 1.0).abs() < 1.0e-14, "n={n_rim:?}");
        assert_eq!(obs_rim.local_enu_basis().unwrap().up, n_rim);

        let overhead = BodyFixedPositionKm::new(frame, [1.0 + 1.0e-10, 0.0, 200.0]).unwrap();
        let look_rim = obs_rim.look_angle_from_body_fixed(overhead).unwrap();
        assert!(
            (look_rim.elevation_deg - 90.0).abs() < 1.0e-8,
            "el_deg={}",
            look_rim.elevation_deg
        );
        assert!((look_rim.range_km - 100.0).abs() < 1.0e-12);

        let sub_rim = sub_observer_point_on_body(ell, near_rim, SubPointMethod::NearPoint).unwrap();
        assert_eq!(sub_rim.surface_point.position_km, [1.0, 0.0, 0.0]);
        assert!((sub_rim.altitude_km - 100.0).abs() < 1.0e-12);
        assert!(
            (sub_rim.surface_normal[0] - 1.000000082740371e-12).abs() < 1.0e-14,
            "sub_n={:?}",
            sub_rim.surface_normal
        );
        assert_eq!(sub_rim.surface_normal[1], 0.0);
        assert!((sub_rim.surface_normal[2] - 1.0).abs() < 1.0e-14);

        // 45-degree site at 100 km altitude: exact normal is [1/sqrt(2), 0, 1/sqrt(2)].
        let pos_45 =
            BodyFixedPositionKm::new(frame, [71.71067811865476, 0.0, 70.71067811865476]).unwrap();
        let pgr_45 =
            body_fixed_to_planetographic(pos_45, ell, PositiveLongitudeSense::East).unwrap();
        assert_eq!(pgr_45.longitude_rad, 0.0);
        assert!(
            (pgr_45.latitude_rad - std::f64::consts::FRAC_PI_4).abs() < 1.0e-13,
            "lat={}",
            pgr_45.latitude_rad
        );
        assert!((pgr_45.altitude_km - 100.0).abs() < 1.0e-12);

        let obs_45 = BodySurfaceObserver::from_body_fixed(pos_45, ell).unwrap();
        let n_45 = obs_45.surface_normal().unwrap();
        assert!((n_45[0] - inv_sqrt2).abs() < 1.0e-14, "n_45={n_45:?}");
        assert_eq!(n_45[1], 0.0);
        assert!((n_45[2] - inv_sqrt2).abs() < 1.0e-14, "n_45={n_45:?}");
        assert_eq!(obs_45.local_enu_basis().unwrap().up, n_45);

        let zenith_45 = BodyFixedPositionKm::new(
            frame,
            [
                71.71067811865476 + 100.0 * inv_sqrt2,
                0.0,
                70.71067811865476 + 100.0 * inv_sqrt2,
            ],
        )
        .unwrap();
        let look_45 = obs_45.look_angle_from_body_fixed(zenith_45).unwrap();
        assert!(
            (look_45.elevation_deg - 90.0).abs() < 1.0e-11,
            "el45={}",
            look_45.elevation_deg
        );

        let sub_45 = sub_observer_point_on_body(ell, pos_45, SubPointMethod::NearPoint).unwrap();
        assert_eq!(sub_45.surface_point.position_km, [1.0, 0.0, 0.0]);
        assert!((sub_45.surface_normal[0] - inv_sqrt2).abs() < 1.0e-14);
        assert_eq!(sub_45.surface_normal[1], 0.0);
        assert!((sub_45.surface_normal[2] - inv_sqrt2).abs() < 1.0e-14);
    }

    // 2. High-aspect-ratio prolate ellipsoid where base[0] (~1e-495) underflows to 0.0.
    let prolate = BodyEllipsoid::oblate(1.0e-165, 1.0e165).unwrap();
    let pos_pro =
        BodyFixedPositionKm::new(frame, [7.071067811865476e164, 0.0, 1.7071067811865476e165])
            .unwrap();
    let pgr_pro =
        body_fixed_to_planetographic(pos_pro, prolate, PositiveLongitudeSense::East).unwrap();
    assert_eq!(pgr_pro.longitude_rad, 0.0);
    assert!(
        (pgr_pro.latitude_rad - std::f64::consts::FRAC_PI_4).abs() < 1.0e-13,
        "lat_pro={}",
        pgr_pro.latitude_rad
    );
    assert!(((pgr_pro.altitude_km - 1.0e165) / 1.0e165).abs() < 1.0e-13);

    let obs_pro = BodySurfaceObserver::from_body_fixed(pos_pro, prolate).unwrap();
    let n_pro = obs_pro.surface_normal().unwrap();
    assert!((n_pro[0] - inv_sqrt2).abs() < 1.0e-14, "n_pro={n_pro:?}");
    assert_eq!(n_pro[1], 0.0);
    assert!((n_pro[2] - inv_sqrt2).abs() < 1.0e-14, "n_pro={n_pro:?}");
    assert_eq!(obs_pro.local_enu_basis().unwrap().up, n_pro);

    let sub_pro = sub_observer_point_on_body(prolate, pos_pro, SubPointMethod::NearPoint).unwrap();
    assert_eq!(sub_pro.surface_point.position_km, [0.0, 0.0, 1.0e165]);
    assert!((sub_pro.surface_normal[0] - inv_sqrt2).abs() < 1.0e-14);
    assert_eq!(sub_pro.surface_normal[1], 0.0);
    assert!((sub_pro.surface_normal[2] - inv_sqrt2).abs() < 1.0e-14);

    // 3. Subnormal semi-axis and extreme prolate ellipsoids in nearpt_scaled (500-digit Decimal).
    let subnormal_flat = BodyEllipsoid::oblate(1.0e-200, 1.0e-310).unwrap();
    let pos_sub =
        BodyFixedPositionKm::new(frame, [7.071067811865476e-151, 0.0, 7.071067811865476e-151])
            .unwrap();
    let pgr_sub =
        body_fixed_to_planetographic(pos_sub, subnormal_flat, PositiveLongitudeSense::East)
            .unwrap();
    assert!((pgr_sub.latitude_rad - std::f64::consts::FRAC_PI_4).abs() < 1.0e-13);
    let sub_sn =
        sub_observer_point_on_body(subnormal_flat, pos_sub, SubPointMethod::NearPoint).unwrap();
    assert!((sub_sn.surface_normal[0] - inv_sqrt2).abs() < 1.0e-14);
    assert!((sub_sn.surface_normal[2] - inv_sqrt2).abs() < 1.0e-14);

    let tall_prolate = BodyEllipsoid::oblate(1.0e-100, 1.0e200).unwrap();
    let pos_tp =
        BodyFixedPositionKm::new(frame, [7.071067811865475e199, 0.0, 1.7071067811865475e200])
            .unwrap();
    let pgr_tp =
        body_fixed_to_planetographic(pos_tp, tall_prolate, PositiveLongitudeSense::East).unwrap();
    assert!((pgr_tp.latitude_rad - std::f64::consts::FRAC_PI_4).abs() < 1.0e-13);
    let obs_tp = BodySurfaceObserver::from_body_fixed(pos_tp, tall_prolate).unwrap();
    let n_tp = obs_tp.surface_normal().unwrap();
    assert!((n_tp[0] - inv_sqrt2).abs() < 1.0e-14);
    assert!((n_tp[2] - inv_sqrt2).abs() < 1.0e-14);

    // 4. Origin, on-surface (g_surf == 0), and evolute interior (s == 0) paths in nearpt_scaled.
    let origin = BodyFixedPositionKm::new(frame, [0.0, 0.0, 0.0]).unwrap();
    let pgr_orig =
        body_fixed_to_planetographic(origin, flat_oblate, PositiveLongitudeSense::East).unwrap();
    assert!((pgr_orig.latitude_deg() - 90.0).abs() < 1.0e-12);
    assert_eq!(pgr_orig.altitude_km, -1.0e-200);
    let sub_orig =
        sub_observer_point_on_body(flat_oblate, origin, SubPointMethod::NearPoint).unwrap();
    assert_eq!(sub_orig.surface_normal, [0.0, 0.0, 1.0]);

    // On-surface and near-surface points on a power-of-two flat oblate ellipsoid.
    // For [0.6, 0, 0.8 * 2^-664], exact binary64 0.6^2 + 0.8^2 = 1 + 4.44089e-17,
    // giving exact 500-digit altitude +3.6260443998244473e-217 km.
    let c_pow2 = f64::from_bits((1023_u64 - 664) << 52); // exact 2^-664
    let pow2_flat = BodyEllipsoid::oblate(1.0, c_pow2).unwrap();
    let on_surf = BodyFixedPositionKm::new(frame, [0.6, 0.0, 0.8 * c_pow2]).unwrap();
    let pgr_surf =
        body_fixed_to_planetographic(on_surf, pow2_flat, PositiveLongitudeSense::East).unwrap();
    assert!((pgr_surf.latitude_deg() - 90.0).abs() < 1.0e-12);
    assert!(
        ((pgr_surf.altitude_km - 3.6260443998244473e-217) / 3.6260443998244473e-217).abs()
            < 1.0e-13,
        "alt={}",
        pgr_surf.altitude_km
    );
    let n_surf = BodySurfaceObserver::from_body_fixed(on_surf, pow2_flat)
        .unwrap()
        .surface_normal()
        .unwrap();
    let expected_nx = 0.75 * c_pow2;
    assert!(((n_surf[0] - expected_nx) / expected_nx).abs() < 1.0e-14);
    assert_eq!(n_surf[1], 0.0);
    assert_eq!(n_surf[2], 1.0);

    // Exact g_surf == 0.0 axial surface points on the same ellipsoid.
    for (pt, exp_lat, exp_n) in [
        ([0.0, 0.0, c_pow2], 90.0, [0.0, 0.0, 1.0]),
        ([1.0, 0.0, 0.0], 0.0, [1.0, 0.0, 0.0]),
    ] {
        let p_exact = BodyFixedPositionKm::new(frame, pt).unwrap();
        let pgr_exact =
            body_fixed_to_planetographic(p_exact, pow2_flat, PositiveLongitudeSense::East).unwrap();
        assert!((pgr_exact.latitude_deg() - exp_lat).abs() < 1.0e-12);
        assert_eq!(pgr_exact.altitude_km, 0.0);
        let n_exact = BodySurfaceObserver::from_body_fixed(p_exact, pow2_flat)
            .unwrap()
            .surface_normal()
            .unwrap();
        assert_eq!(n_exact, exp_n);
    }

    let pos_ev = BodyFixedPositionKm::new(frame, [1.0 - 1.0e-15, 0.0, 0.0]).unwrap();
    let pgr_ev =
        body_fixed_to_planetographic(pos_ev, flat_oblate, PositiveLongitudeSense::East).unwrap();
    assert!((pgr_ev.latitude_deg() - 90.0).abs() < 1.0e-12);
    let n_ev = BodySurfaceObserver::from_body_fixed(pos_ev, flat_oblate)
        .unwrap()
        .surface_normal()
        .unwrap();
    assert!(n_ev[0].abs() < 1.0e-15);
    assert_eq!(n_ev[1], 0.0);
    assert!((n_ev[2] - 1.0).abs() < 1.0e-14);

    // 5. Intercept sub-point where the intercept x-coordinate underflows to 0.0
    //    while the exact surface normal is [1/sqrt(2), 0, 1/sqrt(2)].
    let int_ell_a = BodyEllipsoid::oblate(1.0e-250, 1.0e-50).unwrap();
    let int_obs_a = BodyFixedPositionKm::new(frame, [1.0e-100, 0.0, 1.0e300]).unwrap();
    let sub_int_a =
        sub_observer_point_on_body(int_ell_a, int_obs_a, SubPointMethod::Intercept).unwrap();
    assert!((sub_int_a.surface_normal[0] - inv_sqrt2).abs() < 1.0e-14);
    assert_eq!(sub_int_a.surface_normal[1], 0.0);
    assert!((sub_int_a.surface_normal[2] - inv_sqrt2).abs() < 1.0e-14);

    let int_ell_b = BodyEllipsoid::oblate(1.0e-200, 1.0).unwrap();
    let int_obs_b = BodyFixedPositionKm::new(frame, [1.0e-200, 0.0, 1.0e200]).unwrap();
    let sub_int_b =
        sub_observer_point_on_body(int_ell_b, int_obs_b, SubPointMethod::Intercept).unwrap();
    assert!((sub_int_b.surface_normal[0] - inv_sqrt2).abs() < 1.0e-14);
    assert_eq!(sub_int_b.surface_normal[1], 0.0);
    assert!((sub_int_b.surface_normal[2] - inv_sqrt2).abs() < 1.0e-14);
}

#[test]
fn planetographic_to_body_fixed_uses_exact_normal_when_base_underflows() {
    let frame = IauBody::Mars.frame();
    let pgr_45_100 = PlanetographicPosition::from_radians(
        0.0,
        std::f64::consts::FRAC_PI_4,
        100.0,
        PositiveLongitudeSense::East,
    )
    .unwrap();
    let expected_45_100 = [
        1.0 + 100.0 * std::f64::consts::FRAC_1_SQRT_2,
        0.0,
        100.0 * std::f64::consts::FRAC_1_SQRT_2,
    ];

    // Triaxial, oblate, and subnormal-base high-aspect ellipsoids at lat = 45 deg, alt = 100 km.
    for ell in [
        BodyEllipsoid::triaxial(1.0, 2.0, 1.0e-200).unwrap(),
        BodyEllipsoid::oblate(1.0, 1.0e-200).unwrap(),
        BodyEllipsoid::oblate(1.0, 1.59e-162).unwrap(),
    ] {
        let pos = planetographic_to_body_fixed(frame, ell, pgr_45_100).unwrap();
        for i in 0..3 {
            assert!(
                (pos.position_km[i] - expected_45_100[i]).abs() < 1.0e-13,
                "pos[{i}]={} vs {}",
                pos.position_km[i],
                expected_45_100[i]
            );
        }
        let obs = BodySurfaceObserver::from_planetographic(frame, ell, pgr_45_100).unwrap();
        assert_eq!(obs.position().position_km, pos.position_km);

        let back = body_fixed_to_planetographic(pos, ell, PositiveLongitudeSense::East).unwrap();
        assert_eq!(back.longitude_rad, 0.0);
        assert!((back.latitude_rad - std::f64::consts::FRAC_PI_4).abs() < 1.0e-13);
        assert!((back.altitude_km - 100.0).abs() < 1.0e-12);
    }

    // Triaxial with non-zero longitude: forward and inverse recover both lon and lat.
    let flat_tri = BodyEllipsoid::triaxial(1.0, 2.0, 1.0e-200).unwrap();
    let pgr_30_45 =
        PlanetographicPosition::from_degrees(30.0, 45.0, 100.0, PositiveLongitudeSense::East)
            .unwrap();
    let pos_30_45 = planetographic_to_body_fixed(frame, flat_tri, pgr_30_45).unwrap();
    let back_30_45 =
        body_fixed_to_planetographic(pos_30_45, flat_tri, PositiveLongitudeSense::East).unwrap();
    assert!(
        (back_30_45.longitude_deg() - 30.0).abs() < 1.0e-12,
        "lon_deg={}",
        back_30_45.longitude_deg()
    );
    assert!(
        (back_30_45.latitude_deg() - 45.0).abs() < 1.0e-12,
        "lat_deg={}",
        back_30_45.latitude_deg()
    );
    assert!((back_30_45.altitude_km - 100.0).abs() < 1.0e-12);

    // Extreme prolate ellipsoids where fast[0] underflows to 0.0 while fast[2] stays finite.
    let pro_cases = [
        (
            BodyEllipsoid::oblate(1.0e-165, 1.0e165).unwrap(),
            1.0e165,
            [
                1.0e165 * std::f64::consts::FRAC_1_SQRT_2,
                0.0,
                1.0e165 * (1.0 + std::f64::consts::FRAC_1_SQRT_2),
            ],
        ),
        (
            BodyEllipsoid::oblate(1.0e-100, 1.0e200).unwrap(),
            1.0e200,
            [
                1.0e200 * std::f64::consts::FRAC_1_SQRT_2,
                0.0,
                1.0e200 * (1.0 + std::f64::consts::FRAC_1_SQRT_2),
            ],
        ),
    ];
    for (ell, alt, expected) in pro_cases {
        let pgr = PlanetographicPosition::from_radians(
            0.0,
            std::f64::consts::FRAC_PI_4,
            alt,
            PositiveLongitudeSense::East,
        )
        .unwrap();
        let pos = planetographic_to_body_fixed(frame, ell, pgr).unwrap();
        assert!(((pos.position_km[0] - expected[0]) / expected[0]).abs() < 1.0e-14);
        assert_eq!(pos.position_km[1], 0.0);
        assert!(((pos.position_km[2] - expected[2]) / expected[2]).abs() < 1.0e-14);

        let obs = BodySurfaceObserver::from_planetographic(frame, ell, pgr).unwrap();
        assert_eq!(obs.position().position_km, pos.position_km);

        let back = body_fixed_to_planetographic(pos, ell, PositiveLongitudeSense::East).unwrap();
        assert_eq!(back.longitude_rad, 0.0);
        assert!((back.latitude_rad - std::f64::consts::FRAC_PI_4).abs() < 1.0e-13);
        assert!(((back.altitude_km - alt) / alt).abs() < 1.0e-13);
    }
}

#[test]
fn planetographic_and_surface_geometry_preserve_precision_for_subnormal_aspect_squares() {
    let frame = IauBody::Mars.frame();
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

    // 1. High-aspect-ratio ellipsoids where base stays normal (>= f64::MIN_POSITIVE)
    //    while (min_axis / max_axis)^2 is subnormal.
    let cases = [
        (BodyEllipsoid::oblate(1.0e200, 1.58e38).unwrap(), 1.0e200),
        (
            BodyEllipsoid::triaxial(1.0e200, 2.0e200, 1.58e38).unwrap(),
            1.0e200,
        ),
        (BodyEllipsoid::oblate(1.0e20, 1.58e-142).unwrap(), 1.0e20),
        (
            BodyEllipsoid::triaxial(1.0e20, 2.0e20, 1.58e-142).unwrap(),
            1.0e20,
        ),
        (BodyEllipsoid::oblate(1.0e200, 1.0e40).unwrap(), 1.0e200),
    ];
    for (ell, alt) in cases {
        let pgr = PlanetographicPosition::from_radians(
            0.0,
            std::f64::consts::FRAC_PI_4,
            alt,
            PositiveLongitudeSense::East,
        )
        .unwrap();
        let expected_x = ell.a_km + alt * inv_sqrt2;
        let expected_z = alt * inv_sqrt2;
        let pos = planetographic_to_body_fixed(frame, ell, pgr).unwrap();
        assert!(
            ((pos.position_km[0] - expected_x) / expected_x).abs() < 1.0e-14,
            "ell={ell:?} x={} expected={expected_x}",
            pos.position_km[0]
        );
        assert_eq!(pos.position_km[1], 0.0);
        assert!(
            ((pos.position_km[2] - expected_z) / expected_z).abs() < 1.0e-14,
            "ell={ell:?} z={} expected={expected_z}",
            pos.position_km[2]
        );

        let obs = BodySurfaceObserver::from_planetographic(frame, ell, pgr).unwrap();
        assert_eq!(obs.position().position_km, pos.position_km);

        let back = body_fixed_to_planetographic(pos, ell, PositiveLongitudeSense::East).unwrap();
        assert_eq!(back.longitude_rad, 0.0);
        assert!(
            (back.latitude_rad - std::f64::consts::FRAC_PI_4).abs() < 1.0e-13,
            "ell={ell:?} lat_deg={}",
            back.latitude_deg()
        );
        assert!(((back.altitude_km - alt) / alt).abs() < 1.0e-13);
    }

    // 2. Direct surface_normal on an oblate ellipsoid whose (c/a)^2 is subnormal
    //    while the surface point coordinates are normal.
    let ell_nm = BodyEllipsoid::oblate(1.0e200, 1.58e38).unwrap();
    let z_45 = (1.58e38_f64 / 1.0e200) * 1.58e38; // c^2 / a = 2.4964e-124 (normal)
    let n = ell_nm.surface_normal([1.0e200, 0.0, z_45]).unwrap();
    assert!((n[0] - inv_sqrt2).abs() < 1.0e-14, "n={n:?}");
    assert_eq!(n[1], 0.0);
    assert!((n[2] - inv_sqrt2).abs() < 1.0e-14, "n={n:?}");

    // 3. surface_point_at_direction when (p_i / r_i)^2 is subnormal.
    let huge_sphere = BodyEllipsoid::sphere(1.0e162).unwrap();
    let ep = huge_sphere
        .surface_point_at_direction([1.58, 0.0, 1.58])
        .unwrap();
    let exp_ep = 1.0e162 * inv_sqrt2;
    assert!(
        ((ep[0] - exp_ep) / exp_ep).abs() < 1.0e-14,
        "ep={ep:?} expected={exp_ep}"
    );
    assert_eq!(ep[1], 0.0);
    assert!(((ep[2] - exp_ep) / exp_ep).abs() < 1.0e-14, "ep={ep:?}");

    // 4. surface_intercept when one component of u / axis underflows or is subnormal.
    let thin = BodyEllipsoid::oblate(1.0e200, 1.0e-150).unwrap();
    let hit = thin
        .surface_intercept([0.0, 0.0, 0.0], [1.0e-130, 0.0, 1.0e-150])
        .unwrap()
        .expect("interior ray intersects ellipsoid");
    assert!(
        ((hit[0] - 1.0e-130) / 1.0e-130).abs() < 1.0e-14,
        "hit={hit:?}"
    );
    assert_eq!(hit[1], 0.0);
    assert!(
        ((hit[2] - 1.0e-150) / 1.0e-150).abs() < 1.0e-14,
        "hit={hit:?}"
    );

    let big_sphere = BodyEllipsoid::sphere(1.0e200).unwrap();
    let hit_sub = big_sphere
        .surface_intercept([0.0, 0.0, 0.0], [4.94e-124, 4.94e-124, 0.0])
        .unwrap()
        .expect("interior ray intersects sphere");
    let exp_big = 1.0e200 * inv_sqrt2;
    assert!(
        ((hit_sub[0] - exp_big) / exp_big).abs() < 1.0e-14,
        "hit_sub={hit_sub:?}"
    );
    assert!(
        ((hit_sub[1] - exp_big) / exp_big).abs() < 1.0e-14,
        "hit_sub={hit_sub:?}"
    );
    assert_eq!(hit_sub[2], 0.0);
}

#[test]
fn observer_enu_basis_look_angle_and_illumination_handle_subnormal_normals() {
    let frame = IauBody::Mars.frame();
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let min_sub = f64::from_bits(1);
    let orientation = iau_orientation(IauBody::Mars, 755_000_000.5).unwrap();

    let sub_cases = [
        (
            "subnormal_sphere",
            BodyEllipsoid::sphere(1.0e-310).unwrap(),
            [min_sub, min_sub, 0.75],
            min_sub,
            100.0,
        ),
        (
            "distant_unit_sphere",
            BodyEllipsoid::sphere(1.0).unwrap(),
            [3.705492343809349e-17, 3.705492343809349e-17, 7.5e306],
            min_sub,
            1.0e305,
        ),
        (
            "high_aspect_oblate",
            BodyEllipsoid::oblate(1.0, 1.0e-200).unwrap(),
            [4.0e-124, 4.0e-124, 100.0],
            // Exact outward normal has n_x = n_y = 4.0e-324, whose nearest
            // binary64 value is 1 * 2^-1074 (`f64::from_bits(1)`).
            min_sub,
            100.0,
        ),
    ];

    for (label, ell, pos, expected_nxy, dist) in sub_cases {
        let obs_pos = BodyFixedPositionKm::new(frame, pos).unwrap();
        let obs = BodySurfaceObserver::from_body_fixed(obs_pos, ell).unwrap();
        let normal = obs.surface_normal().unwrap();
        assert_eq!(normal[0], expected_nxy, "{label} normal[0]");
        assert_eq!(normal[1], expected_nxy, "{label} normal[1]");
        assert_eq!(normal[2], 1.0, "{label} normal[2]");

        let basis = obs.local_enu_basis().unwrap();
        let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let norm = |u: [f64; 3]| dot(u, u).sqrt();
        assert!(
            (norm(basis.east) - 1.0).abs() < 1.0e-14,
            "{label} ||east||={}",
            norm(basis.east)
        );
        assert!(
            (norm(basis.north) - 1.0).abs() < 1.0e-14,
            "{label} ||north||={}",
            norm(basis.north)
        );
        assert!(
            (norm(basis.up) - 1.0).abs() < 1.0e-14,
            "{label} ||up||={}",
            norm(basis.up)
        );
        assert!(dot(basis.east, basis.north).abs() < 1.0e-14);
        assert!(dot(basis.east, basis.up).abs() < 1.0e-14);
        assert!(dot(basis.north, basis.up).abs() < 1.0e-14);
        assert!((basis.east[0] + inv_sqrt2).abs() < 1.0e-14);
        assert!((basis.east[1] - inv_sqrt2).abs() < 1.0e-14);
        assert_eq!(basis.east[2], 0.0);
        assert_eq!(basis.up, normal);

        // Target due East on the local horizon at slant range `dist`.
        let east_target = BodyFixedPositionKm::new(
            frame,
            [
                pos[0] + dist * basis.east[0],
                pos[1] + dist * basis.east[1],
                pos[2] + dist * basis.east[2],
            ],
        )
        .unwrap();
        let look_e = obs.look_angle_from_body_fixed(east_target).unwrap();
        assert!(
            ((look_e.range_km - dist) / dist).abs() < 1.0e-13,
            "{label} east range={} expected={dist}",
            look_e.range_km
        );
        assert!(
            (look_e.azimuth_deg - 90.0).abs() < 1.0e-11,
            "{label} east az={}",
            look_e.azimuth_deg
        );
        assert!(
            look_e.elevation_deg.abs() < 1.0e-11,
            "{label} east el={}",
            look_e.elevation_deg
        );

        // Target due East at 45 degrees elevation.
        let el45_target = BodyFixedPositionKm::new(
            frame,
            [
                pos[0] + dist * basis.east[0] + dist * basis.up[0],
                pos[1] + dist * basis.east[1] + dist * basis.up[1],
                pos[2] + dist * basis.east[2] + dist * basis.up[2],
            ],
        )
        .unwrap();
        let look_45 = obs.look_angle_from_body_fixed(el45_target).unwrap();
        let exp_range = dist * std::f64::consts::SQRT_2;
        assert!(
            ((look_45.range_km - exp_range) / exp_range).abs() < 1.0e-13,
            "{label} 45deg range={} expected={exp_range}",
            look_45.range_km
        );
        assert!(
            (look_45.elevation_deg - 45.0).abs() < 1.0e-11,
            "{label} 45deg el={}",
            look_45.elevation_deg
        );

        // Verify observe_from_body_surface (geometric) reproduces the same look angle.
        if dist < 1.0e100 {
            let target_icrf = orientation
                .body_fixed_to_icrf_position(el45_target)
                .unwrap()
                .position_km;
            let obs_res = observe_from_body_surface(
                &obs,
                &orientation,
                BodyTarget::DirectBarycentricStates {
                    observer_body_position_km: [0.0; 3],
                    observer_body_velocity_km_s: [0.0; 3],
                    target_position_km: target_icrf,
                    target_velocity_km_s: [0.0; 3],
                    sun_position_km: None,
                },
                BodyObserveOptions::geometric(),
            )
            .unwrap();
            assert!(
                ((obs_res.look_angle.range_km - exp_range) / exp_range).abs() < 1.0e-12,
                "{label} observe range={}",
                obs_res.look_angle.range_km
            );
            assert!(
                (obs_res.look_angle.elevation_deg - 45.0).abs() < 1.0e-10,
                "{label} observe el={}",
                obs_res.look_angle.elevation_deg
            );
        }
    }

    // Illumination angles with subnormal displacements.
    let tiny_sphere = BodyEllipsoid::sphere(1.0e-315).unwrap();
    let sp = BodyFixedPositionKm::new(frame, [1.0e-315, 0.0, 0.0]).unwrap();
    let ob = BodyFixedPositionKm::new(frame, [1.0e-315 + min_sub, min_sub, 0.0]).unwrap();
    let il = BodyFixedPositionKm::new(frame, [1.0e-315 + min_sub, 0.0, 0.0]).unwrap();
    let ang = surface_illumination_angles(tiny_sphere, sp, ob, il).unwrap();
    assert!(
        (ang.phase_deg() - 45.0).abs() < 1.0e-12,
        "phase={}",
        ang.phase_deg()
    );
    assert!(
        ang.incidence_deg().abs() < 1.0e-12,
        "inc={}",
        ang.incidence_deg()
    );
    assert!(
        (ang.emission_deg() - 45.0).abs() < 1.0e-12,
        "em={}",
        ang.emission_deg()
    );
}

// ============================================================================
// Independent 128-bit floating-point arithmetic for full binary64-range sweep
// ============================================================================

/// 128-bit binary floating-point number `(-1)^neg * mant * 2^exp` where either
/// `mant == 0` (representing zero) or `mant >= (1 << 127)` (normalized).
/// Exponent range `i64` avoids overflow/underflow across all binary64 scales
/// and provides ~38.5 decimal digits (75 extra bits beyond binary64).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Hp {
    neg: bool,
    mant: u128,
    exp: i64,
}

fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let a_lo = a as u64 as u128;
    let a_hi = a >> 64;
    let b_lo = b as u64 as u128;
    let b_hi = b >> 64;

    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;

    let (mid1, c1) = (p0 >> 64).overflowing_add(p1 as u64 as u128);
    let (mid2, c2) = mid1.overflowing_add(p2 as u64 as u128);
    let lo = (p0 & 0xffff_ffff_ffff_ffff) | (mid2 << 64);
    let carry = (mid2 >> 64) + u128::from(c1) + u128::from(c2);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + carry;
    (hi, lo)
}

impl Hp {
    const ZERO: Self = Self {
        neg: false,
        mant: 0,
        exp: 0,
    };
    const ONE: Self = Self {
        neg: false,
        mant: 1u128 << 127,
        exp: -127,
    };

    fn from_f64(x: f64) -> Self {
        assert!(x.is_finite(), "Hp::from_f64 requires finite f64, got {x}");
        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let bexp = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & ((1u64 << 52) - 1);
        if bexp == 0 {
            if frac == 0 {
                Self::ZERO
            } else {
                let v = u128::from(frac);
                let lz = v.leading_zeros();
                Self {
                    neg,
                    mant: v << lz,
                    exp: -1074 - i64::from(lz),
                }
            }
        } else {
            let sig = u128::from((1u64 << 52) | frac);
            Self {
                neg,
                mant: sig << 75,
                exp: bexp - 1150,
            }
        }
    }

    fn from_vec3(v: [f64; 3]) -> [Self; 3] {
        [
            Self::from_f64(v[0]),
            Self::from_f64(v[1]),
            Self::from_f64(v[2]),
        ]
    }

    fn is_zero(self) -> bool {
        self.mant == 0
    }

    fn abs(self) -> Self {
        Self { neg: false, ..self }
    }

    fn neg(self) -> Self {
        if self.mant == 0 {
            Self::ZERO
        } else {
            Self {
                neg: !self.neg,
                ..self
            }
        }
    }

    fn half(self) -> Self {
        if self.mant == 0 {
            Self::ZERO
        } else {
            Self {
                exp: self.exp - 1,
                ..self
            }
        }
    }

    fn double(self) -> Self {
        if self.mant == 0 {
            Self::ZERO
        } else {
            Self {
                exp: self.exp + 1,
                ..self
            }
        }
    }

    fn cmp_abs(self, other: Self) -> std::cmp::Ordering {
        match (self.mant == 0, other.mant == 0) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (false, false) => self.exp.cmp(&other.exp).then(self.mant.cmp(&other.mant)),
        }
    }

    fn add(self, other: Self) -> Self {
        if self.mant == 0 {
            return other;
        }
        if other.mant == 0 {
            return self;
        }
        let (hi, lo) = if self.cmp_abs(other) != std::cmp::Ordering::Less {
            (self, other)
        } else {
            (other, self)
        };
        let diff = hi.exp - lo.exp;
        if diff >= 128 {
            return hi;
        }
        let shifted = lo.mant >> (diff as u32);
        if hi.neg == lo.neg {
            let (sum, carry) = hi.mant.overflowing_add(shifted);
            if carry {
                Self {
                    neg: hi.neg,
                    mant: (1u128 << 127) | (sum >> 1),
                    exp: hi.exp + 1,
                }
            } else {
                Self {
                    neg: hi.neg,
                    mant: sum,
                    exp: hi.exp,
                }
            }
        } else {
            let diff_m = hi.mant - shifted;
            if diff_m == 0 {
                Self::ZERO
            } else {
                let lz = diff_m.leading_zeros();
                Self {
                    neg: hi.neg,
                    mant: diff_m << lz,
                    exp: hi.exp - i64::from(lz),
                }
            }
        }
    }

    fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }

    fn mul(self, other: Self) -> Self {
        if self.mant == 0 || other.mant == 0 {
            return Self::ZERO;
        }
        let (hi, lo) = mul_u128_wide(self.mant, other.mant);
        let neg = self.neg ^ other.neg;
        if hi >= (1u128 << 127) {
            Self {
                neg,
                mant: hi,
                exp: self.exp + other.exp + 128,
            }
        } else {
            Self {
                neg,
                mant: (hi << 1) | (lo >> 127),
                exp: self.exp + other.exp + 127,
            }
        }
    }

    fn div(self, other: Self) -> Self {
        assert!(other.mant != 0, "Hp division by zero");
        if self.mant == 0 {
            return Self::ZERO;
        }
        if self.mant == other.mant {
            return Self {
                neg: self.neg ^ other.neg,
                mant: 1u128 << 127,
                exp: self.exp - other.exp - 127,
            };
        }
        if other.mant == (1u128 << 127) {
            return Self {
                neg: self.neg ^ other.neg,
                mant: self.mant,
                exp: self.exp - other.exp - 127,
            };
        }
        let two = Self {
            neg: false,
            mant: 1u128 << 127,
            exp: -126,
        };
        let b_norm = Self {
            neg: false,
            mant: other.mant,
            exp: -127,
        };
        let b_f64 = libm::ldexp((other.mant >> 75) as f64, -52);
        let r0 = Self::from_f64(1.0 / b_f64);
        let r1 = r0.mul(two.sub(b_norm.mul(r0)));
        let r2 = r1.mul(two.sub(b_norm.mul(r1)));
        let a_norm = Self {
            neg: false,
            mant: self.mant,
            exp: -127,
        };
        let q = a_norm.mul(r2);
        Self {
            neg: self.neg ^ other.neg,
            mant: q.mant,
            exp: q.exp + (self.exp - other.exp),
        }
    }

    fn sqrt(self) -> Self {
        if self.mant == 0 || self.neg {
            return Self::ZERO;
        }
        let (x, half_exp) = if (self.exp & 1) != 0 {
            (
                Self {
                    neg: false,
                    mant: self.mant,
                    exp: -127,
                },
                (self.exp + 127) / 2,
            )
        } else {
            (
                Self {
                    neg: false,
                    mant: self.mant,
                    exp: -126,
                },
                (self.exp + 126) / 2,
            )
        };
        let s0 = Self::from_f64(x.to_f64().sqrt());
        let s0_sq = s0.mul(s0);
        if s0_sq.mant == x.mant && s0_sq.exp == x.exp {
            return Self {
                neg: false,
                mant: s0.mant,
                exp: s0.exp + half_exp,
            };
        }
        let s1 = s0.add(x.div(s0)).half();
        let s2 = s1.add(x.div(s1)).half();
        Self {
            neg: false,
            mant: s2.mant,
            exp: s2.exp + half_exp,
        }
    }

    fn to_f64(self) -> f64 {
        if self.mant == 0 {
            return 0.0;
        }
        let mut ue = self.exp + 127;
        if ue > 1023 {
            return if self.neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if ue < -1075 {
            return 0.0;
        }
        let sign_bit = u64::from(self.neg) << 63;
        if ue >= -1022 {
            let mut sig = (self.mant >> 75) as u64;
            let rem = self.mant & ((1u128 << 75) - 1);
            let half = 1u128 << 74;
            if rem > half || (rem == half && (sig & 1) != 0) {
                sig += 1;
                if sig == (1u64 << 53) {
                    sig >>= 1;
                    ue += 1;
                    if ue > 1023 {
                        return if self.neg {
                            f64::NEG_INFINITY
                        } else {
                            f64::INFINITY
                        };
                    }
                }
            }
            let bits = sign_bit | (((ue + 1023) as u64) << 52) | (sig & ((1u64 << 52) - 1));
            f64::from_bits(bits)
        } else {
            let shift = (-1074 - self.exp) as u32;
            let sig = if shift >= 128 {
                u64::from(self.mant > (1u128 << 127))
            } else {
                let mut s = (self.mant >> shift) as u64;
                let rem = self.mant & ((1u128 << shift) - 1);
                let half = 1u128 << (shift - 1);
                if rem > half || (rem == half && (s & 1) != 0) {
                    s += 1;
                }
                s
            };
            if sig == (1u64 << 52) {
                f64::from_bits(sign_bit | (1u64 << 52))
            } else {
                f64::from_bits(sign_bit | sig)
            }
        }
    }

    fn overflows_f64(self) -> bool {
        !self.to_f64().is_finite()
    }
}

fn hp_dot(a: [Hp; 3], b: [Hp; 3]) -> Hp {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

fn hp_cross(a: [Hp; 3], b: [Hp; 3]) -> [Hp; 3] {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

fn hp_norm3(v: [Hp; 3]) -> Hp {
    v[0].mul(v[0])
        .add(v[1].mul(v[1]))
        .add(v[2].mul(v[2]))
        .sqrt()
}

fn hp_vhat(v: [Hp; 3]) -> Option<[Hp; 3]> {
    let n = hp_norm3(v);
    if n.is_zero() {
        None
    } else {
        Some([v[0].div(n), v[1].div(n), v[2].div(n)])
    }
}

fn hp_atan2(y: Hp, x: Hp) -> f64 {
    if y.is_zero() && x.is_zero() {
        return 0.0;
    }
    if y.is_zero() {
        return if x.neg { std::f64::consts::PI } else { 0.0 };
    }
    if x.is_zero() {
        return if y.neg {
            -std::f64::consts::FRAC_PI_2
        } else {
            std::f64::consts::FRAC_PI_2
        };
    }
    let diff = y.exp - x.exp;
    if diff < -60 {
        if !x.neg {
            return y.div(x).to_f64();
        }
        return if y.neg {
            -std::f64::consts::PI
        } else {
            std::f64::consts::PI
        };
    }
    if diff > 60 {
        return if y.neg {
            -std::f64::consts::FRAC_PI_2
        } else {
            std::f64::consts::FRAC_PI_2
        };
    }
    let max_e = y.exp.max(x.exp);
    let yf = Hp {
        exp: y.exp - max_e - 127,
        ..y
    }
    .to_f64();
    let xf = Hp {
        exp: x.exp - max_e - 127,
        ..x
    }
    .to_f64();
    libm::atan2(yf, xf)
}

fn hp_vsep(u: [Hp; 3], v: [Hp; 3]) -> f64 {
    hp_atan2(hp_norm3(hp_cross(u, v)), hp_dot(u, v))
}

fn hp_rel_close_with_floor(got: f64, expected: Hp, rel_tol: f64, abs_floor: Hp) -> bool {
    let got_hp = Hp::from_f64(got);
    let err = got_hp.sub(expected).abs();
    // Derived bound: `rel_tol * |expected| + abs_floor + 4 * 2^-1074` accounts
    // for normal relative error, cancellation at scale `abs_floor`, and
    // binary64 subnormal quantization spacing (2^-1074).
    let bound = expected
        .abs()
        .mul(Hp::from_f64(rel_tol))
        .add(abs_floor)
        .add(Hp::from_f64(4.0 * f64::from_bits(1)));
    err.cmp_abs(bound) != std::cmp::Ordering::Greater
}

fn hp_rel_close(got: f64, expected: Hp, rel_tol: f64) -> bool {
    hp_rel_close_with_floor(got, expected, rel_tol, Hp::ZERO)
}

fn hp_assert_unit_normal(label: &str, n: [f64; 3], tol: f64) {
    let n_hp = Hp::from_vec3(n);
    let len = hp_norm3(n_hp);
    let err = len.sub(Hp::ONE).abs().to_f64();
    assert!(err <= tol, "{label}: ||n|| error {err} > {tol}, n={n:?}");
}

fn hp_assert_orthonormal_basis(
    label: &str,
    east: [f64; 3],
    north: [f64; 3],
    up: [f64; 3],
    tol: f64,
) {
    hp_assert_unit_normal(&format!("{label}.east"), east, tol);
    hp_assert_unit_normal(&format!("{label}.north"), north, tol);
    hp_assert_unit_normal(&format!("{label}.up"), up, tol);
    let e = Hp::from_vec3(east);
    let n = Hp::from_vec3(north);
    let u = Hp::from_vec3(up);
    let en = hp_dot(e, n).abs().to_f64();
    let eu = hp_dot(e, u).abs().to_f64();
    let nu = hp_dot(n, u).abs().to_f64();
    let det = hp_dot(hp_cross(e, n), u).sub(Hp::ONE).abs().to_f64();
    assert!(
        en <= tol && eu <= tol && nu <= tol && det <= tol,
        "{label}: non-orthonormal en={en} eu={eu} nu={nu} det_err={det}"
    );
}

fn hp_ellipsoid_normal(axes: [Hp; 3], pt: [Hp; 3]) -> [Hp; 3] {
    let g = [
        pt[0].div(axes[0].mul(axes[0])),
        pt[1].div(axes[1].mul(axes[1])),
        pt[2].div(axes[2].mul(axes[2])),
    ];
    hp_vhat(g).expect("non-zero normal")
}

fn hp_edpnt(axes: [Hp; 3], dir: [Hp; 3]) -> [Hp; 3] {
    let q = [
        dir[0].div(axes[0]),
        dir[1].div(axes[1]),
        dir[2].div(axes[2]),
    ];
    let s = hp_norm3(q);
    [dir[0].div(s), dir[1].div(s), dir[2].div(s)]
}

/// Independent quadratic-equation ray-ellipsoid intercept in 128-bit `Hp`.
fn hp_surfpt(axes: [Hp; 3], origin: [Hp; 3], dir: [Hp; 3]) -> Option<[Hp; 3]> {
    let y = [
        origin[0].div(axes[0]),
        origin[1].div(axes[1]),
        origin[2].div(axes[2]),
    ];
    let x = [
        dir[0].div(axes[0]),
        dir[1].div(axes[1]),
        dir[2].div(axes[2]),
    ];
    let a = hp_dot(x, x);
    let b = hp_dot(x, y);
    let c = hp_dot(y, y).sub(Hp::ONE);
    if c.is_zero() {
        return Some(origin);
    }
    let disc = b.mul(b).sub(a.mul(c));
    if disc.neg && !disc.is_zero() {
        return None;
    }
    let root = disc.sqrt();
    let t = if !c.neg {
        // Outside ellipsoid (c > 0): requires b < 0 for a forward hit, smallest positive root.
        if !b.neg || b.is_zero() {
            return None;
        }
        let neg_b = b.neg();
        let numer = neg_b.sub(root);
        if numer.neg {
            return None;
        }
        // Use stable Citardauq form c / (-b + root) for small root.
        c.div(neg_b.add(root))
    } else {
        // Inside ellipsoid (c < 0): unique positive root.
        if b.neg {
            b.neg().add(root).div(a)
        } else {
            c.neg().div(b.add(root))
        }
    };
    Some([
        origin[0].add(t.mul(dir[0])),
        origin[1].add(t.mul(dir[1])),
        origin[2].add(t.mul(dir[2])),
    ])
}

fn hp_nearpt(axes: [Hp; 3], pos: [Hp; 3]) -> ([Hp; 3], Hp, [Hp; 3]) {
    let mut ord = [0usize, 1, 2];
    if axes[ord[0]].cmp_abs(axes[ord[1]]) == std::cmp::Ordering::Greater {
        ord.swap(0, 1);
    }
    if axes[ord[1]].cmp_abs(axes[ord[2]]) == std::cmp::Ordering::Greater {
        ord.swap(1, 2);
    }
    if axes[ord[0]].cmp_abs(axes[ord[1]]) == std::cmp::Ordering::Greater {
        ord.swap(0, 1);
    }
    let e = [axes[ord[0]], axes[ord[1]], axes[ord[2]]];
    let signs = [pos[ord[0]].neg, pos[ord[1]].neg, pos[ord[2]].neg];
    let p = [pos[ord[0]].abs(), pos[ord[1]].abs(), pos[ord[2]].abs()];

    let unpermute = |x_abs: [Hp; 3], n_abs: [Hp; 3], alt: Hp| -> ([Hp; 3], Hp, [Hp; 3]) {
        let mut x_out = [Hp::ZERO; 3];
        let mut n_out = [Hp::ZERO; 3];
        for i in 0..3 {
            x_out[ord[i]] = if signs[i] { x_abs[i].neg() } else { x_abs[i] };
            n_out[ord[i]] = if signs[i] { n_abs[i].neg() } else { n_abs[i] };
        }
        (x_out, alt, hp_vhat(n_out).expect("non-zero hp normal"))
    };

    if p[0].is_zero() && p[1].is_zero() && p[2].is_zero() {
        return unpermute(
            [e[0], Hp::ZERO, Hp::ZERO],
            [Hp::ONE, Hp::ZERO, Hp::ZERO],
            e[0].neg(),
        );
    }
    if e[0] == e[2] {
        let r = hp_norm3(p);
        let x = [
            p[0].mul(e[0]).div(r),
            p[1].mul(e[0]).div(r),
            p[2].mul(e[0]).div(r),
        ];
        return unpermute(x, p, r.sub(e[0]));
    }

    let e0_sq = e[0].mul(e[0]);
    let d = [
        Hp::ZERO,
        e[1].sub(e[0]).mul(e[1].add(e[0])),
        e[2].sub(e[0]).mul(e[2].add(e[0])),
    ];
    let ep = [e[0].mul(p[0]), e[1].mul(p[1]), e[2].mul(p[2])];
    let e_p_minus_e = [
        e[0].mul(p[0].sub(e[0])),
        e[1].mul(p[1].sub(e[1])),
        e[2].mul(p[2].sub(e[2])),
    ];
    let in_sterbenz = |i: usize| -> bool {
        p[i].cmp_abs(e[i].half()) != std::cmp::Ordering::Less
            && p[i].cmp_abs(e[i].double()) != std::cmp::Ordering::Greater
    };
    let hp_sum3 = |a: Hp, b: Hp, c: Hp| -> Hp {
        let mut t = [a, b, c];
        let key = |x: Hp| if x.is_zero() { i64::MIN } else { x.exp };
        if key(t[0]) < key(t[1]) {
            t.swap(0, 1);
        }
        if key(t[1]) < key(t[2]) {
            t.swap(1, 2);
        }
        if key(t[0]) < key(t[1]) {
            t.swap(0, 1);
        }
        t[0].add(t[1]).add(t[2])
    };

    let eval_g = |s: Hp| -> Hp {
        let mut w = [Hp::ZERO; 3];
        let mut den = [Hp::ZERO; 3];
        for i in 0..3 {
            den[i] = s.add(d[i]);
            if !p[i].is_zero() {
                w[i] = ep[i].div(den[i]);
            }
        }
        let mut k = 0usize;
        if w[1].cmp_abs(w[k]) == std::cmp::Ordering::Greater {
            k = 1;
        }
        if w[2].cmp_abs(w[k]) == std::cmp::Ordering::Greater {
            k = 2;
        }
        if w[k].is_zero() {
            return Hp::ONE.neg();
        }
        let mut terms = [Hp::ZERO; 3];
        for i in 0..3 {
            terms[i] = if i == k {
                let near_one = w[k].cmp_abs(Hp::ONE.half()) != std::cmp::Ordering::Less
                    && w[k].cmp_abs(Hp::ONE.double()) != std::cmp::Ordering::Greater;
                if !near_one {
                    w[k].mul(w[k]).sub(Hp::ONE)
                } else {
                    let num = if d[k].is_zero() {
                        ep[k].sub(s)
                    } else if in_sterbenz(k) {
                        hp_sum3(e_p_minus_e[k], e0_sq, s.neg())
                    } else {
                        hp_sum3(ep[k], d[k].neg(), s.neg())
                    };
                    num.div(den[k]).mul(w[k].add(Hp::ONE))
                }
            } else {
                w[i].mul(w[i])
            };
        }
        hp_sum3(terms[0], terms[1], terms[2])
    };

    let g_surf = eval_g(e0_sq);
    if g_surf.is_zero() {
        let n = [
            p[0].div(e[0].mul(e[0])),
            p[1].div(e[1].mul(e[1])),
            p[2].div(e[2].mul(e[2])),
        ];
        return unpermute(p, n, Hp::ZERO);
    }

    let (inside, mut lo, mut hi) = if !g_surf.neg {
        let mut max_ep = ep[0];
        if ep[1].cmp_abs(max_ep) == std::cmp::Ordering::Greater {
            max_ep = ep[1];
        }
        if ep[2].cmp_abs(max_ep) == std::cmp::Ordering::Greater {
            max_ep = ep[2];
        }
        let mut hi = max_ep.double();
        if hi.cmp_abs(e0_sq) != std::cmp::Ordering::Greater {
            hi = e0_sq.double();
        }
        while !eval_g(hi).neg && !eval_g(hi).is_zero() {
            hi = hi.double();
        }
        (false, e0_sq, hi)
    } else {
        let in_sing = p[0].is_zero() && (e[0] != e[1] || p[1].is_zero());
        if in_sing {
            let g0 = eval_g(Hp::ZERO);
            if g0.neg || g0.is_zero() {
                let w1 = if p[1].is_zero() {
                    Hp::ZERO
                } else {
                    ep[1].div(d[1])
                };
                let w2 = if p[2].is_zero() {
                    Hp::ZERO
                } else {
                    ep[2].div(d[2])
                };
                let w0 = if g0.neg { g0.neg().sqrt() } else { Hp::ZERO };
                let x = [e[0].mul(w0), e[1].mul(w1), e[2].mul(w2)];
                let n = [w0.div(e[0]), w1.div(e[1]), w2.div(e[2])];
                let diff = [
                    x[0],
                    if p[1].is_zero() {
                        Hp::ZERO
                    } else {
                        e0_sq.mul(p[1]).div(d[1])
                    },
                    if p[2].is_zero() {
                        Hp::ZERO
                    } else {
                        e0_sq.mul(p[2]).div(d[2])
                    },
                ];
                return unpermute(x, n, hp_norm3(diff).neg());
            }
            (true, Hp::ZERO, e0_sq)
        } else {
            let mut lo = e0_sq.half();
            for i in 0..3 {
                if !p[i].is_zero() {
                    let cand = ep[i].sub(d[i]);
                    if !cand.neg
                        && !cand.is_zero()
                        && cand.cmp_abs(e0_sq) == std::cmp::Ordering::Less
                    {
                        lo = cand;
                    }
                }
            }
            while eval_g(lo).neg {
                lo = lo.half();
            }
            (true, lo, e0_sq)
        }
    };

    for _ in 0..180 {
        let span = hi.sub(lo);
        if span.is_zero() || span.exp <= hi.exp - 108 {
            break;
        }
        let mid = if !lo.is_zero() && hi.exp - lo.exp > 2 {
            lo.mul(hi).sqrt()
        } else {
            lo.add(hi).half()
        };
        if mid == lo || mid == hi {
            break;
        }
        let gm = eval_g(mid);
        if gm.is_zero() {
            lo = mid;
            hi = mid;
            break;
        } else if gm.neg {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let s = lo.add(hi).half();
    let t = s.sub(e0_sq);
    let mut x = [Hp::ZERO; 3];
    let mut n = [Hp::ZERO; 3];
    let mut diff = [Hp::ZERO; 3];
    for i in 0..3 {
        if !p[i].is_zero() {
            let den = s.add(d[i]);
            x[i] = e[i].mul(ep[i].div(den));
            n[i] = p[i].div(den);
            diff[i] = t.mul(p[i]).div(den);
        }
    }
    let dist = hp_norm3(diff);
    let alt = if inside { dist.neg() } else { dist };
    unpermute(x, n, alt)
}

struct HpObserveResult {
    astrometric_icrf_km: [Hp; 3],
    apparent_icrf_km: [Hp; 3],
    apparent_body_fixed_km: [Hp; 3],
    light_time_s: Hp,
    range_km: Hp,
    azimuth_rad: f64,
    elevation_rad: f64,
}

fn hp_sum3(a: Hp, b: Hp, c: Hp) -> Hp {
    let mut terms = [a, b, c];
    let key = |x: Hp| if x.is_zero() { i64::MIN } else { x.exp };
    if key(terms[0]) < key(terms[1]) {
        terms.swap(0, 1);
    }
    if key(terms[1]) < key(terms[2]) {
        terms.swap(1, 2);
    }
    if key(terms[0]) < key(terms[1]) {
        terms.swap(0, 1);
    }
    terms[0].add(terms[1]).add(terms[2])
}

fn hp_mxv(m: &[[f64; 3]; 3], v: [Hp; 3]) -> [Hp; 3] {
    [
        hp_sum3(
            Hp::from_f64(m[0][0]).mul(v[0]),
            Hp::from_f64(m[0][1]).mul(v[1]),
            Hp::from_f64(m[0][2]).mul(v[2]),
        ),
        hp_sum3(
            Hp::from_f64(m[1][0]).mul(v[0]),
            Hp::from_f64(m[1][1]).mul(v[1]),
            Hp::from_f64(m[1][2]).mul(v[2]),
        ),
        hp_sum3(
            Hp::from_f64(m[2][0]).mul(v[0]),
            Hp::from_f64(m[2][1]).mul(v[1]),
            Hp::from_f64(m[2][2]).mul(v[2]),
        ),
    ]
}

fn hp_mtxv(m: &[[f64; 3]; 3], v: [Hp; 3]) -> [Hp; 3] {
    [
        hp_sum3(
            Hp::from_f64(m[0][0]).mul(v[0]),
            Hp::from_f64(m[1][0]).mul(v[1]),
            Hp::from_f64(m[2][0]).mul(v[2]),
        ),
        hp_sum3(
            Hp::from_f64(m[0][1]).mul(v[0]),
            Hp::from_f64(m[1][1]).mul(v[1]),
            Hp::from_f64(m[2][1]).mul(v[2]),
        ),
        hp_sum3(
            Hp::from_f64(m[0][2]).mul(v[0]),
            Hp::from_f64(m[1][2]).mul(v[1]),
            Hp::from_f64(m[2][2]).mul(v[2]),
        ),
    ]
}

const C_KM_S_REF: f64 = 299_792_458.0 / 1_000.0;
const C_HALF_KM_S_REF: f64 = C_KM_S_REF * 0.5;

fn hp_sum4(a: Hp, b: Hp, c: Hp, d: Hp) -> Hp {
    let mut t = [a, b, c, d];
    for i in 1..4 {
        let mut j = i;
        while j > 0 && t[j - 1].cmp_abs(t[j]) == std::cmp::Ordering::Less {
            t.swap(j - 1, j);
            j -= 1;
        }
    }
    t[0].add(t[1]).add(t[2]).add(t[3])
}

/// Computes exact `c^2 - |v|^2` in 128-bit `Hp` by subtracting sorted
/// components so no precision is lost when `|v|` approaches `c`.
fn hp_c_sq_minus_v_sq(v: [Hp; 3], c_km_s: Hp) -> Hp {
    let mut m = [v[0].abs(), v[1].abs(), v[2].abs()];
    if m[0].cmp_abs(m[1]) == std::cmp::Ordering::Less {
        m.swap(0, 1);
    }
    if m[1].cmp_abs(m[2]) == std::cmp::Ordering::Less {
        m.swap(1, 2);
    }
    if m[0].cmp_abs(m[1]) == std::cmp::Ordering::Less {
        m.swap(0, 1);
    }
    let d1 = c_km_s.sub(m[0]).mul(c_km_s.add(m[0]));
    let d2 = d1.sub(m[1].mul(m[1]));
    d2.sub(m[2].mul(m[2]))
}

/// Composes the solar-system-barycentric observer state from rigid-body frame
/// kinematics: for a site fixed to a rotating body (`r_fixed = R * r_icrf`,
/// `v_fixed = (dR/dt) * r_icrf + R * v_icrf = 0`, orthogonal `R`),
///   `r_obs = r_body + R^T * r_site`
///   `v_obs = v_body + (dR/dt)^T * r_site`.
fn hp_obs_state(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    body_pos_km: [f64; 3],
    body_vel_km_s: [f64; 3],
) -> ([Hp; 3], [Hp; 3], [Hp; 3]) {
    let site_fixed = Hp::from_vec3(observer.position_km);
    let site_pos = hp_mtxv(&orientation.rotation_icrf_to_fixed, site_fixed);
    let body_pos = Hp::from_vec3(body_pos_km);
    let body_vel = Hp::from_vec3(body_vel_km_s);
    let rdot = &orientation.rotation_rate_icrf_to_fixed;
    let obs_vel = core::array::from_fn(|i| {
        hp_sum4(
            body_vel[i],
            Hp::from_f64(rdot[0][i]).mul(site_fixed[0]),
            Hp::from_f64(rdot[1][i]).mul(site_fixed[1]),
            Hp::from_f64(rdot[2][i]).mul(site_fixed[2]),
        )
    });
    (body_pos, site_pos, obs_vel)
}

/// Solves the null light-cone equation for a target moving at constant
/// velocity `v_t` (`|v_t| < c`), emitted at `t_em = t_obs - tau` (`tau > 0`):
///   `|p - v_t * tau|^2 = (c * tau)^2`,  where `p = r_target(t_obs) - r_obs(t_obs)`.
/// Expanding yields the quadratic in `tau`:
///   `(c^2 - |v_t|^2) * tau^2 + 2 * (p . v_t) * tau - |p|^2 = 0`,
/// with unique positive root `tau > 0` and retarded vector `offset = p - v_t * tau`.
fn hp_solve_light_cone_const_vel(p: [Hp; 3], v_t: [Hp; 3], c_km_s: Hp) -> ([Hp; 3], Hp) {
    let a = hp_c_sq_minus_v_sq(v_t, c_km_s);
    let b = hp_dot(p, v_t);
    let p_sq = hp_dot(p, p);
    let disc = b.mul(b).add(a.mul(p_sq)).sqrt();
    let tau = if b.neg {
        disc.sub(b).div(a)
    } else {
        p_sq.div(b.add(disc))
    };
    let offset = [
        p[0].sub(v_t[0].mul(tau)),
        p[1].sub(v_t[1].mul(tau)),
        p[2].sub(v_t[2].mul(tau)),
    ];
    // Independent self-check: retarded offset lies on the null light cone |offset| == c * tau.
    let off_norm = hp_norm3(offset);
    let c_tau = c_km_s.mul(tau);
    let residual = off_norm.sub(c_tau).abs().div(off_norm);
    assert!(
        residual.to_f64() < 1.0e-30,
        "Hp light-cone residual too large: {}",
        residual.to_f64()
    );
    (offset, tau)
}

#[allow(clippy::too_many_arguments)]
fn hp_finalize_observe(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    body_pos: [Hp; 3],
    site_pos: [Hp; 3],
    obs_vel: [Hp; 3],
    offset: [Hp; 3],
    lt_s: Hp,
    sun_position_km: Option<[f64; 3]>,
    options: BodyObserveOptions,
) -> HpObserveResult {
    const C_M_S: f64 = 299_792_458.0;
    const SOLAR_GM: f64 = 1.327_124_400_179_87e20;
    let c_km_s = Hp::from_f64(C_KM_S_REF);
    // Schwarzschild radius of the Sun in km: r_s = 2 * G * M_sun / c^2.
    let r_s_km = Hp::from_f64(2.0 * SOLAR_GM).div(
        Hp::from_f64(C_M_S)
            .mul(Hp::from_f64(C_M_S))
            .mul(Hp::from_f64(1_000.0)),
    );

    let mut apparent = offset;
    if options.deflection {
        // Weak-field general-relativistic (PPN gamma = 1, Klioner / IAU SOFA iauLd)
        // light deflection of a photon from a finite-distance target past the Sun:
        //   e = r_obs - r_sun,  p = r_target(t_em) - r_obs,  q = e + p = r_target(t_em) - r_sun
        //   delta_p = (r_s / |e|) * ((p_hat . q_hat) * e_hat - (e_hat . p_hat) * q_hat)
        //             / (1 + q_hat . e_hat) * |p|
        // with collinear cutoff delta_p = 0 for |e_hat . p_hat| > 0.999_999_999_99.
        if let Some(sun_km) = sun_position_km {
            let sun = Hp::from_vec3(sun_km);
            let obs_wrt_sun = [
                hp_sum3(body_pos[0], site_pos[0], sun[0].neg()),
                hp_sum3(body_pos[1], site_pos[1], sun[1].neg()),
                hp_sum3(body_pos[2], site_pos[2], sun[2].neg()),
            ];
            let p_n = hp_norm3(apparent);
            let e_n = hp_norm3(obs_wrt_sun);
            if !p_n.is_zero() && !e_n.is_zero() {
                let p_hat = [
                    apparent[0].div(p_n),
                    apparent[1].div(p_n),
                    apparent[2].div(p_n),
                ];
                let e_hat = [
                    obs_wrt_sun[0].div(e_n),
                    obs_wrt_sun[1].div(e_n),
                    obs_wrt_sun[2].div(e_n),
                ];
                let q_vec = [
                    apparent[0].add(obs_wrt_sun[0]),
                    apparent[1].add(obs_wrt_sun[1]),
                    apparent[2].add(obs_wrt_sun[2]),
                ];
                let q_n = hp_norm3(q_vec);
                if !q_n.is_zero() {
                    let q_hat = [q_vec[0].div(q_n), q_vec[1].div(q_n), q_vec[2].div(q_n)];
                    let ep = hp_dot(e_hat, p_hat);
                    // 1 - |e_hat . p_hat| = |e_hat +/- p_hat|^2 / 2.
                    let diff_ep = if ep.neg {
                        [
                            e_hat[0].add(p_hat[0]),
                            e_hat[1].add(p_hat[1]),
                            e_hat[2].add(p_hat[2]),
                        ]
                    } else {
                        [
                            e_hat[0].sub(p_hat[0]),
                            e_hat[1].sub(p_hat[1]),
                            e_hat[2].sub(p_hat[2]),
                        ]
                    };
                    let one_minus_abs_ep = hp_dot(diff_ep, diff_ep).half();
                    let cutoff = Hp::ONE.sub(Hp::from_f64(0.999_999_999_99));
                    let qe = hp_dot(q_hat, e_hat);
                    // 1 + q_hat . e_hat = |q_hat + e_hat|^2 / 2 when q_hat . e_hat < 0.
                    let denom = if qe.neg {
                        let sum_qe = [
                            q_hat[0].add(e_hat[0]),
                            q_hat[1].add(e_hat[1]),
                            q_hat[2].add(e_hat[2]),
                        ];
                        hp_dot(sum_qe, sum_qe).half()
                    } else {
                        Hp::ONE.add(qe)
                    };
                    if one_minus_abs_ep.cmp_abs(cutoff) != std::cmp::Ordering::Less
                        && !denom.neg
                        && !denom.is_zero()
                    {
                        let pq = hp_dot(p_hat, q_hat);
                        let scale = r_s_km.div(e_n).div(denom).mul(p_n);
                        for i in 0..3 {
                            let dir_i = pq.mul(e_hat[i]).sub(ep.mul(q_hat[i]));
                            apparent[i] = apparent[i].add(scale.mul(dir_i));
                        }
                    }
                }
            }
        }
    }

    if options.aberration {
        // Special-relativistic Lorentz transformation of a photon's null
        // 4-momentum (1, -n) arriving from unit direction n = p / |p| into an
        // observer frame moving at velocity v = c * beta (|beta| < 1/2):
        //   gamma = (1 - |beta|^2)^(-1/2)
        //   t'    = gamma * (1 + n . beta)
        //   -x'   = n + gamma * beta + ((gamma - 1) / |beta|^2) * (n . beta) * beta
        //         = n + gamma * beta + (gamma^2 / (gamma + 1)) * (n . beta) * beta
        //   n'    = (-x') / t'   (|n'| == 1 identically)
        //   p'    = |p| * n'     (rotates direction and preserves Euclidean length).
        let p_n = hp_norm3(apparent);
        let speed = hp_norm3(obs_vel);
        if !speed.is_zero() {
            let n = [
                apparent[0].div(p_n),
                apparent[1].div(p_n),
                apparent[2].div(p_n),
            ];
            let beta = [
                obs_vel[0].div(c_km_s),
                obs_vel[1].div(c_km_s),
                obs_vel[2].div(c_km_s),
            ];
            let beta_sq = hp_dot(beta, beta);
            let gamma = Hp::ONE.div(Hp::ONE.sub(beta_sq).sqrt());
            let n_dot_beta = hp_dot(n, beta);
            let t_prime = gamma.mul(Hp::ONE.add(n_dot_beta));
            // (gamma - 1) / |beta|^2 == gamma^2 / (gamma + 1) avoids 0/0 at beta -> 0.
            let boost_coeff = gamma.mul(gamma).div(gamma.add(Hp::ONE)).mul(n_dot_beta);
            let n_prime: [Hp; 3] = core::array::from_fn(|i| {
                hp_sum3(n[i], gamma.mul(beta[i]), boost_coeff.mul(beta[i])).div(t_prime)
            });
            // Independent self-check: Lorentz boost preserves null unit norm |n'| == 1.
            let n_prime_norm = hp_norm3(n_prime);
            assert!(
                n_prime_norm.sub(Hp::ONE).abs().to_f64() < 1.0e-30,
                "Hp Lorentz boost unit-norm residual: {}",
                n_prime_norm.sub(Hp::ONE).abs().to_f64()
            );
            apparent = [
                p_n.mul(n_prime[0]),
                p_n.mul(n_prime[1]),
                p_n.mul(n_prime[2]),
            ];
        }
    }

    // Body-fixed transformation r_fixed = R * r_icrf and projection onto the
    // local topocentric East-North-Up basis (E, N, U):
    //   range = |p_fixed|,  elevation = atan2(U . p_fixed, hypot(E . p_fixed, N . p_fixed)),
    //   azimuth = atan2(E . p_fixed, N . p_fixed) mod 2*pi.
    let apparent_fixed = hp_mxv(&orientation.rotation_icrf_to_fixed, apparent);
    let basis = observer.local_enu_basis().expect("valid local ENU basis");
    let east = Hp::from_vec3(basis.east);
    let north = Hp::from_vec3(basis.north);
    let up = Hp::from_vec3(basis.up);
    let e_c = hp_dot(east, apparent_fixed);
    let n_c = hp_dot(north, apparent_fixed);
    let u_c = hp_dot(up, apparent_fixed);
    let range_km = hp_norm3([e_c, n_c, u_c]);
    let horiz = e_c.mul(e_c).add(n_c.mul(n_c)).sqrt();
    let elevation_rad = hp_atan2(u_c, horiz);
    let mut azimuth_rad = hp_atan2(e_c, n_c);
    let twopi = 2.0 * std::f64::consts::PI;
    if azimuth_rad < 0.0 {
        azimuth_rad += twopi;
    }
    if azimuth_rad >= twopi {
        azimuth_rad = 0.0;
    }

    HpObserveResult {
        astrometric_icrf_km: offset,
        apparent_icrf_km: apparent,
        apparent_body_fixed_km: apparent_fixed,
        light_time_s: lt_s,
        range_km,
        azimuth_rad,
        elevation_rad,
    }
}

#[allow(clippy::too_many_arguments)]
fn hp_observe_direct(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    observer_body_position_km: [f64; 3],
    observer_body_velocity_km_s: [f64; 3],
    target_position_km: [f64; 3],
    target_velocity_km_s: [f64; 3],
    sun_position_km: Option<[f64; 3]>,
    options: BodyObserveOptions,
) -> HpObserveResult {
    let c_km_s = Hp::from_f64(C_KM_S_REF);
    let (body_pos, site_pos, obs_vel) = hp_obs_state(
        observer,
        orientation,
        observer_body_position_km,
        observer_body_velocity_km_s,
    );
    let target_pos = Hp::from_vec3(target_position_km);
    let target_vel = Hp::from_vec3(target_velocity_km_s);

    let p = [
        hp_sum3(target_pos[0], body_pos[0].neg(), site_pos[0].neg()),
        hp_sum3(target_pos[1], body_pos[1].neg(), site_pos[1].neg()),
        hp_sum3(target_pos[2], body_pos[2].neg(), site_pos[2].neg()),
    ];

    let (offset, lt_s) = if options.light_time {
        hp_solve_light_cone_const_vel(p, target_vel, c_km_s)
    } else {
        (p, Hp::ZERO)
    };

    hp_finalize_observe(
        observer,
        orientation,
        body_pos,
        site_pos,
        obs_vel,
        offset,
        lt_s,
        sun_position_km,
        options,
    )
}

/// Evaluates the Sun's position at the epoch of closest approach of the photon
/// ray: `t_sun = t_obs - clamp((p_hat . (r_sun(t_obs) - r_obs)) / c, 0, tau)`.
fn hp_sun_at_closest(
    spk: &Spk,
    et: f64,
    body_pos: [Hp; 3],
    site_pos: [Hp; 3],
    offset: [Hp; 3],
    lt_s: Hp,
    light_time: bool,
) -> [f64; 3] {
    let sun0_km = spk.spk_state_in_frame(10, 0, et, 1).unwrap().position_km;
    if !light_time || lt_s.is_zero() {
        return sun0_km;
    }
    let c_km_s = Hp::from_f64(C_KM_S_REF);
    let sun0 = Hp::from_vec3(sun0_km);
    let sun_minus_obs = [
        hp_sum3(sun0[0], body_pos[0].neg(), site_pos[0].neg()),
        hp_sum3(sun0[1], body_pos[1].neg(), site_pos[1].neg()),
        hp_sum3(sun0[2], body_pos[2].neg(), site_pos[2].neg()),
    ];
    let dist = hp_norm3(offset);
    let raw_delay = hp_dot(offset, sun_minus_obs).div(dist.mul(c_km_s));
    let delay_s = if raw_delay.neg || raw_delay.is_zero() {
        0.0
    } else if raw_delay.cmp_abs(lt_s) == std::cmp::Ordering::Greater {
        lt_s.to_f64()
    } else {
        raw_delay.to_f64()
    };
    spk.spk_state_in_frame(10, 0, et - delay_s, 1)
        .unwrap()
        .position_km
}

fn hp_observe_barycentric(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    spk: &Spk,
    target_position_km: [f64; 3],
    target_velocity_km_s: [f64; 3],
    options: BodyObserveOptions,
) -> HpObserveResult {
    let body_id = observer.frame.center_body_id();
    let et = orientation.et_tdb_s;
    let body_state = spk.spk_state_in_frame(body_id, 0, et, 1).unwrap();
    let c_km_s = Hp::from_f64(C_KM_S_REF);
    let (body_pos, site_pos, obs_vel) = hp_obs_state(
        observer,
        orientation,
        body_state.position_km,
        body_state.velocity_km_s,
    );
    let target_pos = Hp::from_vec3(target_position_km);
    let target_vel = Hp::from_vec3(target_velocity_km_s);
    let p = [
        hp_sum3(target_pos[0], body_pos[0].neg(), site_pos[0].neg()),
        hp_sum3(target_pos[1], body_pos[1].neg(), site_pos[1].neg()),
        hp_sum3(target_pos[2], body_pos[2].neg(), site_pos[2].neg()),
    ];
    let (offset, lt_s) = if options.light_time {
        hp_solve_light_cone_const_vel(p, target_vel, c_km_s)
    } else {
        (p, Hp::ZERO)
    };
    let sun_km = if options.deflection {
        Some(hp_sun_at_closest(
            spk,
            et,
            body_pos,
            site_pos,
            offset,
            lt_s,
            options.light_time,
        ))
    } else {
        None
    };
    hp_finalize_observe(
        observer,
        orientation,
        body_pos,
        site_pos,
        obs_vel,
        offset,
        lt_s,
        sun_km,
        options,
    )
}

fn hp_observe_spk(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    spk: &Spk,
    target_naif_id: i32,
    options: BodyObserveOptions,
) -> HpObserveResult {
    let body_id = observer.frame.center_body_id();
    let et = orientation.et_tdb_s;
    let body_state = spk.spk_state_in_frame(body_id, 0, et, 1).unwrap();
    let c_km_s = Hp::from_f64(C_KM_S_REF);
    let (body_pos, site_pos, obs_vel) = hp_obs_state(
        observer,
        orientation,
        body_state.position_km,
        body_state.velocity_km_s,
    );
    // Retarded-time fixed-point equation:
    //   tau = |r_target(t_obs - tau) - r_obs(t_obs)| / c.
    let (offset, lt_s) = if options.light_time {
        let mut lt_s = Hp::ZERO;
        let mut prev_t = f64::NAN;
        let mut offset = [Hp::ZERO; 3];
        for iter in 0..20 {
            let t = et - lt_s.to_f64();
            let t_km = spk
                .spk_state_in_frame(target_naif_id, 0, t, 1)
                .unwrap()
                .position_km;
            let t_hp = Hp::from_vec3(t_km);
            offset = [
                hp_sum3(t_hp[0], body_pos[0].neg(), site_pos[0].neg()),
                hp_sum3(t_hp[1], body_pos[1].neg(), site_pos[1].neg()),
                hp_sum3(t_hp[2], body_pos[2].neg(), site_pos[2].neg()),
            ];
            let next = hp_norm3(offset).div(c_km_s);
            let diff = next.sub(lt_s).abs();
            lt_s = next;
            if iter > 0 && (t == prev_t || diff.to_f64() < 1.0e-15 * lt_s.to_f64()) {
                break;
            }
            prev_t = t;
        }
        (offset, lt_s)
    } else {
        let t_km = spk
            .spk_state_in_frame(target_naif_id, 0, et, 1)
            .unwrap()
            .position_km;
        let t_hp = Hp::from_vec3(t_km);
        (
            [
                hp_sum3(t_hp[0], body_pos[0].neg(), site_pos[0].neg()),
                hp_sum3(t_hp[1], body_pos[1].neg(), site_pos[1].neg()),
                hp_sum3(t_hp[2], body_pos[2].neg(), site_pos[2].neg()),
            ],
            Hp::ZERO,
        )
    };
    let sun_km = if options.deflection {
        Some(hp_sun_at_closest(
            spk,
            et,
            body_pos,
            site_pos,
            offset,
            lt_s,
            options.light_time,
        ))
    } else {
        None
    };
    hp_finalize_observe(
        observer,
        orientation,
        body_pos,
        site_pos,
        obs_vel,
        offset,
        lt_s,
        sun_km,
        options,
    )
}

fn assert_observe_matches_hp(
    label: &str,
    got: &BodySurfaceObservation,
    expected: &HpObserveResult,
    rel_tol: f64,
    ang_tol: f64,
) {
    assert!(
        hp_rel_close(got.light_time_s, expected.light_time_s, rel_tol),
        "{label}: light_time_s={} vs {}",
        got.light_time_s,
        expected.light_time_s.to_f64()
    );
    assert!(
        hp_rel_close(got.look_angle.range_km, expected.range_km, rel_tol),
        "{label}: range_km={} vs {}",
        got.look_angle.range_km,
        expected.range_km.to_f64()
    );
    assert!(
        (got.look_angle.elevation_rad - expected.elevation_rad).abs() <= ang_tol,
        "{label}: elevation_rad={} vs {} (err={})",
        got.look_angle.elevation_rad,
        expected.elevation_rad,
        (got.look_angle.elevation_rad - expected.elevation_rad).abs()
    );
    if expected.elevation_rad.abs() < 89.99_f64.to_radians() {
        let twopi = 2.0 * std::f64::consts::PI;
        let mut daz = (got.look_angle.azimuth_rad - expected.azimuth_rad).abs();
        if daz > std::f64::consts::PI {
            daz = twopi - daz;
        }
        assert!(
            daz <= ang_tol,
            "{label}: azimuth_rad={} vs {} (err={daz})",
            got.look_angle.azimuth_rad,
            expected.azimuth_rad
        );
    }
    let astro_scale = hp_norm3(expected.astrometric_icrf_km).mul(Hp::from_f64(rel_tol));
    let app_scale = hp_norm3(expected.apparent_icrf_km).mul(Hp::from_f64(rel_tol));
    for i in 0..3 {
        assert!(
            hp_rel_close_with_floor(
                got.astrometric_icrf_km[i],
                expected.astrometric_icrf_km[i],
                rel_tol,
                astro_scale,
            ),
            "{label}: astrometric_icrf_km[{i}]={} vs {}",
            got.astrometric_icrf_km[i],
            expected.astrometric_icrf_km[i].to_f64()
        );
        assert!(
            hp_rel_close_with_floor(
                got.apparent_icrf_km[i],
                expected.apparent_icrf_km[i],
                rel_tol,
                app_scale,
            ),
            "{label}: apparent_icrf_km[{i}]={} vs {}",
            got.apparent_icrf_km[i],
            expected.apparent_icrf_km[i].to_f64()
        );
        assert!(
            hp_rel_close_with_floor(
                got.apparent_body_fixed_km[i],
                expected.apparent_body_fixed_km[i],
                rel_tol,
                app_scale,
            ),
            "{label}: apparent_body_fixed_km[{i}]={} vs {}",
            got.apparent_body_fixed_km[i],
            expected.apparent_body_fixed_km[i].to_f64()
        );
    }
}

#[test]
fn full_binary64_range_sweep_across_surface_module() {
    // Verify the independent 128-bit Hp arithmetic itself first.
    let one_third = Hp::ONE.div(Hp::from_f64(3.0));
    assert!(one_third.mul(Hp::from_f64(3.0)).sub(Hp::ONE).abs().to_f64() < 1.0e-35);
    let sqrt2 = Hp::from_f64(2.0).sqrt();
    assert!(sqrt2.mul(sqrt2).sub(Hp::from_f64(2.0)).abs().to_f64() < 1.0e-35);
    assert_eq!(Hp::from_f64(f64::from_bits(1)).to_f64(), f64::from_bits(1));
    assert_eq!(Hp::from_f64(f64::MAX).to_f64(), f64::MAX);

    let pow2 = |e: i32| -> f64 { libm::ldexp(1.0, e) };
    let frame = IauBody::Mars.frame();
    let orientation = iau_orientation(IauBody::Mars, 755_000_000.5).unwrap();

    // Derived bounds (binary64 machine epsilon eps = 2^-52 ~= 2.22e-16):
    // - Algebraic outputs (<= ~20 ops in 53-bit arithmetic): <= 1e-12 relative + 4 * 2^-1074.
    // - Iterative secular-root / angle outputs (root span <= 2^-52): <= 1e-11 rad or rel.
    // - Unit normals and orthonormal basis rows: <= 1e-13 in 128-bit Hp norm and dot products.
    const REL_TOL: f64 = 1.0e-12;
    const ANG_TOL: f64 = 1.0e-11;
    const ORTHO_TOL: f64 = 1.0e-13;

    // 1. Sweep BodyEllipsoid::from_flattening and BodyEllipsoid::flattening across binary64.
    let flat_exps = [-1060, -1030, -1000, -515, -100, 0, 100, 515, 1000, 1020];
    let flat_vals = [0.0, 0.25, 0.999_999, -0.5, -1024.0, -1.0e200];
    let mut flat_cases = 0usize;
    for &ea in &flat_exps {
        let a = pow2(ea);
        for &f in &flat_vals {
            flat_cases += 1;
            let a_hp = Hp::from_f64(a);
            let f_hp = Hp::from_f64(f);
            let c_hp = a_hp.sub(f_hp.mul(a_hp));
            let res = BodyEllipsoid::from_flattening(a, f);
            if c_hp.overflows_f64() || c_hp.to_f64() == 0.0 || c_hp.neg {
                assert!(res.is_err(), "expected error for a=2^{ea}, f={f}");
            } else {
                let ell =
                    res.unwrap_or_else(|e| panic!("from_flattening(2^{ea}, {f}) failed: {e}"));
                assert!(hp_rel_close(ell.c_km, c_hp, REL_TOL));
                let f_back = ell.flattening();
                let f_exact = a_hp.sub(Hp::from_f64(ell.c_km)).div(a_hp);
                if f_exact.overflows_f64() {
                    assert!(f_back.is_infinite());
                } else {
                    assert!(hp_rel_close(f_back, f_exact, REL_TOL));
                }
            }
        }
    }
    assert!(flat_cases >= 60);

    // 2. Sweep planetocentric_to_body_fixed and body_fixed_to_planetocentric over binary64.
    let pc_exps = [-1060, -1035, -1022, -600, -100, 0, 100, 600, 1000, 1022];
    let sweep_lats_deg: [f64; 6] = [0.0, 1.0e-5, 45.0, -45.0, 89.9999, 90.0];
    let sweep_lons_deg: [f64; 2] = [0.0, 37.0];
    for &er in &pc_exps {
        let r = pow2(er);
        for &lat_deg in &sweep_lats_deg {
            for &lon_deg in &sweep_lons_deg {
                let lat = lat_deg.to_radians();
                let lon = lon_deg.to_radians();
                let pc = PlanetocentricPosition::from_radians(lon, lat, r).unwrap();
                let rect = planetocentric_to_body_fixed(frame, pc).unwrap();
                let r_hp = Hp::from_f64(r);
                let exp_rect = [
                    r_hp.mul(Hp::from_f64(libm::cos(lon)))
                        .mul(Hp::from_f64(libm::cos(lat))),
                    r_hp.mul(Hp::from_f64(libm::sin(lon)))
                        .mul(Hp::from_f64(libm::cos(lat))),
                    r_hp.mul(Hp::from_f64(libm::sin(lat))),
                ];
                for i in 0..3 {
                    assert!(hp_rel_close(rect.position_km[i], exp_rect[i], REL_TOL));
                }
                let back = body_fixed_to_planetocentric(rect).unwrap();
                let rect_hp = Hp::from_vec3(rect.position_km);
                let back_r_hp = hp_norm3(rect_hp);
                let back_lat_hp = hp_atan2(
                    rect_hp[2],
                    rect_hp[0]
                        .mul(rect_hp[0])
                        .add(rect_hp[1].mul(rect_hp[1]))
                        .sqrt(),
                );
                assert!(hp_rel_close(back.radius_km, back_r_hp, REL_TOL));
                assert!((back.latitude_rad - back_lat_hp).abs() <= ANG_TOL);
                if er >= -1000 {
                    assert!((back.latitude_rad - lat).abs() <= ANG_TOL);
                }
            }
        }
    }
    // Overflow outside binary64 returns typed error in body_fixed_to_planetocentric.
    let overflow_pos = BodyFixedPositionKm::new(frame, [1.5e308, 1.5e308, 0.0]).unwrap();
    assert!(matches!(
        body_fixed_to_planetocentric(overflow_pos),
        Err(BodyFrameError::NonFinite)
    ));

    // 3. Build ellipsoid grid covering spheres, oblate, prolate, and triaxial across binary64.
    let mut ellipsoids: Vec<(&'static str, BodyEllipsoid)> = Vec::new();
    // Spheres across subnormal, tiny, moderate, huge, and near-MAX.
    for e in [-1060, -1030, -1000, -520, -100, 0, 100, 520, 1000, 1020] {
        ellipsoids.push(("sphere", BodyEllipsoid::sphere(pow2(e)).unwrap()));
    }
    // Oblate (a = b > c): mild, boundary near aspect^2 ~ MIN_POSITIVE (510..525), and extreme.
    for &(ea, ec) in &[
        (-1030, -1060),
        (-600, -1050),
        (-100, -615),
        (-100, -1050),
        (0, -2),
        (0, -510),
        (0, -520),
        (0, -1050),
        (500, -15),
        (500, -500),
        (665, 126), // ~1e200 vs ~1e38
        (1000, 480),
        (1000, -1000),
        (1020, 1018),
    ] {
        ellipsoids.push(("oblate", BodyEllipsoid::oblate(pow2(ea), pow2(ec)).unwrap()));
    }
    // Prolate (a = b < c): mild, boundary, and extreme.
    for &(ea, ec) in &[
        (-1060, -1030),
        (-1050, -600),
        (-615, -100),
        (-1050, -100),
        (-2, 0),
        (-510, 0),
        (-520, 0),
        (-1050, 0),
        (-15, 500),
        (-500, 500),
        (-550, 550),
        (480, 1000),
        (-1000, 1000),
        (1018, 1020),
    ] {
        ellipsoids.push((
            "prolate",
            BodyEllipsoid::oblate(pow2(ea), pow2(ec)).unwrap(),
        ));
    }
    // Triaxial (a != b != c) in multiple orderings across subnormal, boundary, and extreme.
    for &(ea, eb, ec) in &[
        (-1055, -1040, -1028),
        (-1040, -600, -100),
        (-600, -100, 400),
        (0, 1, -2),
        (0, 1, -520),
        (0, 1, -1040),
        (-520, 0, 1),
        (-1040, 0, 1000),
        (665, 666, 126),
        (1018, 1019, 1020),
        (1020, 500, -500),
        (500, 1000, -1000),
    ] {
        ellipsoids.push((
            "triaxial",
            BodyEllipsoid::triaxial(pow2(ea), pow2(eb), pow2(ec)).unwrap(),
        ));
    }

    let alt_exps = [-1060, -520, 0, 520, 1020];
    let mut total_cases = 0usize;
    let mut verified_lat_inverses = 0usize;
    let mut verified_overflow_errors = 0usize;

    for &(kind, ell) in &ellipsoids {
        let axes = ell.radii_km();
        let axes_hp = Hp::from_vec3(axes);
        let max_axis = axes[0].max(axes[1]).max(axes[2]);
        let min_axis = axes[0].min(axes[1]).min(axes[2]);

        // Flattening and from_flattening across all ellipsoid scales.
        let flat_hp = axes_hp[0].sub(axes_hp[2]).div(axes_hp[0]);
        let flat = ell.flattening();
        if flat_hp.overflows_f64() {
            assert!(!flat.is_finite());
        } else {
            assert!(
                hp_rel_close(flat, flat_hp, REL_TOL),
                "{kind} {axes:?} flattening={flat} vs {}",
                flat_hp.to_f64()
            );
            if ell.is_biaxial() && flat < 1.0 && ell.c_km > 0.0 {
                let rebuilt = BodyEllipsoid::from_flattening(ell.a_km, flat).unwrap();
                assert_eq!(rebuilt.a_km, ell.a_km);
                assert!(hp_rel_close(
                    rebuilt.c_km,
                    axes_hp[0].sub(Hp::from_f64(flat).mul(axes_hp[0])),
                    1.0e-12
                ));
            }
        }

        let mut static_orientation = orientation;
        static_orientation.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];

        // Typed NonFinite error when true altitude / radius exceeds f64::MAX.
        let over_pos = BodyFixedPositionKm::new(frame, [1.5e308, 1.5e308, 1.5e308]).unwrap();
        assert!(matches!(
            body_fixed_to_planetocentric(over_pos),
            Err(BodyFrameError::NonFinite)
        ));
        verified_overflow_errors += 1;
        if max_axis < 1.0e307 {
            assert!(matches!(
                ell.nearest_point(over_pos.position_km),
                Err(BodyFrameError::NonFinite)
            ));
            assert!(matches!(
                body_fixed_to_planetographic(over_pos, ell, PositiveLongitudeSense::East),
                Err(BodyFrameError::NonFinite)
            ));
            let obs_over = BodySurfaceObserver::from_body_fixed(over_pos, ell).unwrap();
            let n_over = obs_over.surface_normal().unwrap();
            hp_assert_unit_normal("obs_over.surface_normal", n_over, ORTHO_TOL);
            let b_over = obs_over.local_enu_basis().unwrap();
            hp_assert_orthonormal_basis(
                "obs_over.local_enu_basis",
                b_over.east,
                b_over.north,
                b_over.up,
                ORTHO_TOL,
            );
            assert!(matches!(
                observe_from_body_surface(
                    &obs_over,
                    &static_orientation,
                    BodyTarget::DirectBarycentricStates {
                        observer_body_position_km: [0.0; 3],
                        observer_body_velocity_km_s: [0.0; 3],
                        target_position_km: [-1.5e308, 0.0, 0.0],
                        target_velocity_km_s: [0.0; 3],
                        sun_position_km: None,
                    },
                    BodyObserveOptions::geometric(),
                ),
                Err(BodyObserveError::NonFinite
                    | BodyObserveError::BodyFrame(BodyFrameError::NonFinite))
            ));
            // Rotating Mars orientation at r = 1.5e308 km gives |v| >> c / 2.
            assert!(matches!(
                observe_from_body_surface(
                    &obs_over,
                    &orientation,
                    BodyTarget::DirectBarycentricStates {
                        observer_body_position_km: [0.0; 3],
                        observer_body_velocity_km_s: [0.0; 3],
                        target_position_km: [-1.5e308, 0.0, 0.0],
                        target_velocity_km_s: [0.0; 3],
                        sun_position_km: None,
                    },
                    BodyObserveOptions::geometric(),
                ),
                Err(BodyObserveError::ObserverSpeedExceedsLimit { .. })
            ));
            verified_overflow_errors += 3;
        }

        // Apparent observation (light_time + deflection + aberration) at ellipsoid scale
        // using a non-rotating body orientation so site velocity stays within |v| < c / 2.
        let pgr_45 =
            PlanetographicPosition::from_degrees(37.0, 45.0, 0.0, PositiveLongitudeSense::East)
                .unwrap();
        let obs_app = BodySurfaceObserver::from_planetographic(frame, ell, pgr_45).unwrap();
        let basis_app = obs_app.local_enu_basis().unwrap();
        let app_step = if max_axis < 1.0e-100 {
            pow2(-1040)
        } else if max_axis > 1.0e280 {
            pow2(960)
        } else {
            max_axis.max(1.0e6)
        };
        let app_tgt_fixed = [
            obs_app.position_km[0] + app_step * basis_app.up[0],
            obs_app.position_km[1] + app_step * basis_app.up[1],
            obs_app.position_km[2] + app_step * basis_app.up[2],
        ];
        if app_tgt_fixed.iter().all(|v| v.is_finite()) {
            let app_obs_body_pos = [0.0; 3];
            let app_obs_body_vel = [10.0, 0.0, 0.0];
            let app_tgt_vel = [0.0, 5.0, 0.0];
            let app_sun_pos = Some([0.0, app_step, 0.0]);
            let app_opts = BodyObserveOptions::default();
            let app_obs = observe_from_body_surface(
                &obs_app,
                &static_orientation,
                BodyTarget::DirectBarycentricStates {
                    observer_body_position_km: app_obs_body_pos,
                    observer_body_velocity_km_s: app_obs_body_vel,
                    target_position_km: app_tgt_fixed,
                    target_velocity_km_s: app_tgt_vel,
                    sun_position_km: app_sun_pos,
                },
                app_opts,
            )
            .unwrap_or_else(|e| panic!("{kind} {axes:?} apparent observe failed: {e}"));
            let app_ref = hp_observe_direct(
                &obs_app,
                &static_orientation,
                app_obs_body_pos,
                app_obs_body_vel,
                app_tgt_fixed,
                app_tgt_vel,
                app_sun_pos,
                app_opts,
            );
            assert_observe_matches_hp(
                &format!("{kind} {axes:?} apparent"),
                &app_obs,
                &app_ref,
                1.0e-11,
                1.0e-11,
            );
        }

        for &lat_deg in &sweep_lats_deg {
            let lat_rad = lat_deg.to_radians();
            for &lon_deg in &sweep_lons_deg {
                let lon_rad = lon_deg.to_radians();
                let sense = PositiveLongitudeSense::East;

                // A. planetocentric_surface_to_body_fixed & surface_point_at_direction & surface_normal.
                let srf = planetocentric_surface_to_body_fixed(frame, ell, lon_rad, lat_rad)
                    .unwrap_or_else(|e| panic!("{kind} {axes:?} srfrec failed: {e}"));
                let dir = [
                    libm::cos(lon_rad) * libm::cos(lat_rad),
                    libm::sin(lon_rad) * libm::cos(lat_rad),
                    libm::sin(lat_rad),
                ];
                let ed = ell.surface_point_at_direction(dir).unwrap();
                let ed_hp = hp_edpnt(axes_hp, Hp::from_vec3(dir));
                for i in 0..3 {
                    assert!(
                        hp_rel_close(srf.position_km[i], ed_hp[i], REL_TOL),
                        "{kind} {axes:?} srfrec[{i}]={} vs {}",
                        srf.position_km[i],
                        ed_hp[i].to_f64()
                    );
                    assert!(hp_rel_close(ed[i], ed_hp[i], REL_TOL));
                }
                let sn = ell.surface_normal(srf.position_km).unwrap();
                hp_assert_unit_normal("surface_normal", sn, ORTHO_TOL);
                let sn_hp = hp_ellipsoid_normal(axes_hp, Hp::from_vec3(srf.position_km));
                assert!(
                    hp_vsep(Hp::from_vec3(sn), sn_hp) <= ANG_TOL,
                    "{kind} {axes:?} surface_normal angle mismatch"
                );

                // Planetocentric forward/inverse and BodySurfaceObserver::from_planetocentric.
                let pc_r = max_axis;
                let pc = PlanetocentricPosition::from_radians(lon_rad, lat_rad, pc_r).unwrap();
                let pc_pos = planetocentric_to_body_fixed(frame, pc).unwrap();
                let pc_back = body_fixed_to_planetocentric(pc_pos).unwrap();
                let pc_pos_hp = Hp::from_vec3(pc_pos.position_km);
                let pc_r_hp = hp_norm3(pc_pos_hp);
                let pc_xy_hp = pc_pos_hp[0]
                    .mul(pc_pos_hp[0])
                    .add(pc_pos_hp[1].mul(pc_pos_hp[1]))
                    .sqrt();
                let pc_lat_hp = hp_atan2(pc_pos_hp[2], pc_xy_hp);
                assert!(hp_rel_close(pc_back.radius_km, pc_r_hp, REL_TOL));
                assert!((pc_back.latitude_rad - pc_lat_hp).abs() <= ANG_TOL);
                if pc_r >= pow2(-960) {
                    assert!((pc_back.latitude_rad - lat_rad).abs() <= ANG_TOL);
                }
                let obs_pc = BodySurfaceObserver::from_planetocentric(frame, ell, pc).unwrap();
                assert_eq!(obs_pc.position(), pc_pos);

                // B. Sweep altitudes (surface, body-scale, interior, full binary64 exponents, and overflow).
                let alts = [
                    0.0,
                    max_axis,
                    -0.3 * min_axis,
                    pow2(alt_exps[0]),
                    pow2(alt_exps[1]),
                    pow2(alt_exps[2]),
                    pow2(alt_exps[3]),
                    pow2(alt_exps[4]),
                    f64::MAX,
                ];
                let cphi = Hp::from_f64(libm::cos(lat_rad));
                let sphi = Hp::from_f64(libm::sin(lat_rad));
                let clmbda = Hp::from_f64(libm::cos(lon_rad));
                let slmbda = Hp::from_f64(libm::sin(lon_rad));
                let n_req_hp = [cphi.mul(clmbda), cphi.mul(slmbda), sphi];
                let an_hp = [
                    axes_hp[0].mul(n_req_hp[0]),
                    axes_hp[1].mul(n_req_hp[1]),
                    axes_hp[2].mul(n_req_hp[2]),
                ];
                let an_norm = hp_norm3(an_hp);
                let base_hp = [
                    axes_hp[0].mul(an_hp[0]).div(an_norm),
                    axes_hp[1].mul(an_hp[1]).div(an_norm),
                    axes_hp[2].mul(an_hp[2]).div(an_norm),
                ];

                for (alt_idx, &alt) in alts.iter().enumerate() {
                    total_cases += 1;
                    let pgr =
                        PlanetographicPosition::from_radians(lon_rad, lat_rad, alt, sense).unwrap();
                    let alt_hp = Hp::from_f64(alt);
                    let pos_hp = [
                        base_hp[0].add(alt_hp.mul(n_req_hp[0])),
                        base_hp[1].add(alt_hp.mul(n_req_hp[1])),
                        base_hp[2].add(alt_hp.mul(n_req_hp[2])),
                    ];
                    let pos_overflows = pos_hp.iter().any(|c| c.overflows_f64());

                    let pgr_res = planetographic_to_body_fixed(frame, ell, pgr);
                    if pos_overflows {
                        assert!(
                            matches!(pgr_res, Err(BodyFrameError::NonFinite)),
                            "{kind} {axes:?} alt={alt} expected NonFinite, got {pgr_res:?}"
                        );
                        verified_overflow_errors += 1;
                        continue;
                    }
                    let pos = pgr_res.unwrap_or_else(|e| {
                        panic!("{kind} {axes:?} lat={lat_deg} lon={lon_deg} alt={alt} pgrrec failed: {e}")
                    });
                    for i in 0..3 {
                        // Exact addition cancellation floor for `base[i] + alt * n[i]`
                        // (active only when alt < 0 cancels base[i], e.g. at the evolute).
                        let term_floor = base_hp[i]
                            .abs()
                            .add(alt_hp.mul(n_req_hp[i]).abs())
                            .mul(Hp::from_f64(16.0 * f64::EPSILON));
                        assert!(
                            hp_rel_close_with_floor(
                                pos.position_km[i],
                                pos_hp[i],
                                REL_TOL,
                                term_floor
                            ),
                            "{kind} {axes:?} lat={lat_deg} alt={alt} pos[{i}]={} vs {}",
                            pos.position_km[i],
                            pos_hp[i].to_f64()
                        );
                    }

                    // Independent 128-bit nearest point at the exact binary64 position `pos`.
                    let pos_f_hp = Hp::from_vec3(pos.position_km);
                    let (np_hp, alt_back_hp, n_back_hp) = hp_nearpt(axes_hp, pos_f_hp);
                    let alt_overflows = alt_back_hp.overflows_f64();

                    // Inside the evolute, points within SPICELIB's zero-snap tolerance
                    // (|point[k]| <= 2 * eps * axis[k]) of a shortest-axis symmetry
                    // subspace have equidistant mirror/rotational global minima (so
                    // SPICELIB's zero-snap tie-breaker picks +x_k while 128-bit Hp
                    // follows the sign of cos(pi/2) or tiny residual).
                    let on_prolate_evolute_axis = ell.a_km == ell.b_km
                        && ell.a_km < ell.c_km
                        && alt < 0.0
                        && pos.position_km[0].abs().max(pos.position_km[1].abs())
                            <= 1.0e-14 * ell.a_km;
                    let evolute_plane_axis: Option<usize> = if alt < 0.0 && min_axis < max_axis {
                        let mut min_axes = [false; 3];
                        let mut min_count = 0usize;
                        let mut unique_idx = 0usize;
                        for i in 0..3 {
                            if axes[i] == min_axis {
                                min_axes[i] = true;
                                min_count += 1;
                                unique_idx = i;
                            }
                        }
                        if min_count == 1
                            && min_axes[unique_idx]
                            && pos.position_km[unique_idx].abs() <= 1.0e-14 * min_axis
                        {
                            Some(unique_idx)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    // C. nearest_point & body_fixed_to_planetographic.
                    let np_res = ell.nearest_point(pos.position_km);
                    let back_res = body_fixed_to_planetographic(pos, ell, sense);
                    if alt_overflows {
                        assert!(matches!(np_res, Err(BodyFrameError::NonFinite)));
                        assert!(matches!(back_res, Err(BodyFrameError::NonFinite)));
                        verified_overflow_errors += 1;
                    } else {
                        let (np, np_alt) = np_res.unwrap_or_else(|e| {
                            panic!("{kind} {axes:?} nearpt({:?}) failed: {e}", pos.position_km)
                        });
                        let back = back_res.unwrap_or_else(|e| {
                            panic!("{kind} {axes:?} recpgr({:?}) failed: {e}", pos.position_km)
                        });
                        let nearpt_tol = if alt < 0.0 { 1.0e-8 } else { 1.0e-11 };
                        if on_prolate_evolute_axis {
                            let rho_got = Hp::from_f64(np[0])
                                .mul(Hp::from_f64(np[0]))
                                .add(Hp::from_f64(np[1]).mul(Hp::from_f64(np[1])))
                                .sqrt();
                            let rho_hp = np_hp[0].mul(np_hp[0]).add(np_hp[1].mul(np_hp[1])).sqrt();
                            let rho_floor = axes_hp[0].mul(Hp::from_f64(4.0 * f64::EPSILON));
                            assert!(hp_rel_close_with_floor(
                                rho_got.to_f64(),
                                rho_hp,
                                nearpt_tol,
                                rho_floor
                            ));
                            let z_floor = axes_hp[2].mul(Hp::from_f64(4.0 * f64::EPSILON));
                            assert!(hp_rel_close_with_floor(
                                np[2], np_hp[2], nearpt_tol, z_floor
                            ));
                        } else {
                            for i in 0..3 {
                                // SPICELIB NEARPT zeroes normalized coordinates with
                                // |point[i]| <= 2 * eps * axis[i] (such as cos(pi/2) at
                                // the poles), so the derived coordinate bound includes
                                // 4 * eps * axes[i].
                                let coord_floor = axes_hp[i].mul(Hp::from_f64(4.0 * f64::EPSILON));
                                let (got_c, ref_c) = if evolute_plane_axis == Some(i) {
                                    (np[i].abs(), np_hp[i].abs())
                                } else {
                                    (np[i], np_hp[i])
                                };
                                assert!(
                                    hp_rel_close_with_floor(got_c, ref_c, nearpt_tol, coord_floor),
                                    "{kind} {axes:?} nearpt[{i}]={} vs {}",
                                    np[i],
                                    np_hp[i].to_f64()
                                );
                            }
                        }
                        let alt_floor = hp_norm3(pos_f_hp).mul(Hp::from_f64(64.0 * f64::EPSILON));
                        assert!(
                            hp_rel_close_with_floor(np_alt, alt_back_hp, nearpt_tol, alt_floor),
                            "{kind} {axes:?} nearpt alt={np_alt} vs {}",
                            alt_back_hp.to_f64()
                        );
                        assert!(hp_rel_close_with_floor(
                            back.altitude_km,
                            alt_back_hp,
                            nearpt_tol,
                            alt_floor
                        ));

                        let hp_lat_back = hp_atan2(
                            n_back_hp[2],
                            n_back_hp[0]
                                .mul(n_back_hp[0])
                                .add(n_back_hp[1].mul(n_back_hp[1]))
                                .sqrt(),
                        );
                        let lat_tol = if alt < 0.0 { 1.0e-8 } else { ANG_TOL };
                        assert!(
                            (back.latitude_rad - hp_lat_back).abs() <= lat_tol,
                            "{kind} {axes:?} lat={lat_deg} alt={alt} back_lat={} hp_lat={}",
                            back.latitude_rad,
                            hp_lat_back
                        );
                        // Forward-and-back latitude check whenever binary64 `pos` preserves latitude.
                        if alt >= 0.0 && (hp_lat_back - lat_rad).abs() <= 1.0e-12 {
                            assert!(
                                (back.latitude_rad - lat_rad).abs() <= ANG_TOL,
                                "{kind} {axes:?} forward/inverse lat mismatch: got {} vs {}",
                                back.latitude_deg(),
                                lat_deg
                            );
                            verified_lat_inverses += 1;
                        }
                    }

                    // D. BodySurfaceObserver: surface_normal, local_enu_basis, look_angle_from_body_fixed.
                    if pos.position_km != [0.0; 3] {
                        let obs =
                            BodySurfaceObserver::from_planetographic(frame, ell, pgr).unwrap();
                        assert_eq!(obs.position(), pos);
                        let obs_n = obs.surface_normal().unwrap();
                        hp_assert_unit_normal("observer.surface_normal", obs_n, ORTHO_TOL);
                        let obs_ang_tol = if alt < 0.0 { 1.0e-8 } else { ANG_TOL };
                        if on_prolate_evolute_axis {
                            let lat_obs = hp_atan2(
                                Hp::from_f64(obs_n[2]),
                                Hp::from_f64(obs_n[0])
                                    .mul(Hp::from_f64(obs_n[0]))
                                    .add(Hp::from_f64(obs_n[1]).mul(Hp::from_f64(obs_n[1])))
                                    .sqrt(),
                            );
                            let lat_hp = hp_atan2(
                                n_back_hp[2],
                                n_back_hp[0]
                                    .mul(n_back_hp[0])
                                    .add(n_back_hp[1].mul(n_back_hp[1]))
                                    .sqrt(),
                            );
                            assert!((lat_obs - lat_hp).abs() <= obs_ang_tol);
                        } else if let Some(k) = evolute_plane_axis {
                            let mut flipped = n_back_hp;
                            flipped[k] = flipped[k].neg();
                            let err = hp_vsep(Hp::from_vec3(obs_n), n_back_hp)
                                .min(hp_vsep(Hp::from_vec3(obs_n), flipped));
                            assert!(
                                err <= obs_ang_tol,
                                "{kind} {axes:?} obs.surface_normal mismatch ({err})"
                            );
                        } else {
                            assert!(
                                hp_vsep(Hp::from_vec3(obs_n), n_back_hp) <= obs_ang_tol,
                                "{kind} {axes:?} obs.surface_normal mismatch"
                            );
                        }
                        // Solver-independent KKT check: pos - np == alt * obs_n in 128-bit Hp.
                        if let Ok((np_kkt, alt_kkt)) = np_res {
                            let np_kkt_hp = Hp::from_vec3(np_kkt);
                            let alt_kkt_hp = Hp::from_f64(alt_kkt);
                            let obs_n_hp = Hp::from_vec3(obs_n);
                            let resid = [
                                pos_f_hp[0]
                                    .sub(np_kkt_hp[0])
                                    .sub(alt_kkt_hp.mul(obs_n_hp[0])),
                                pos_f_hp[1]
                                    .sub(np_kkt_hp[1])
                                    .sub(alt_kkt_hp.mul(obs_n_hp[1])),
                                pos_f_hp[2]
                                    .sub(np_kkt_hp[2])
                                    .sub(alt_kkt_hp.mul(obs_n_hp[2])),
                            ];
                            let resid_norm = hp_norm3(resid);
                            let scale_kkt = hp_norm3(pos_f_hp)
                                .add(alt_kkt_hp.abs())
                                .add(Hp::from_f64(max_axis));
                            let kkt_bound = scale_kkt
                                .mul(Hp::from_f64(1.0e-10))
                                .add(Hp::from_f64(8.0 * f64::from_bits(1)));
                            assert!(
                                resid_norm.cmp_abs(kkt_bound) != std::cmp::Ordering::Greater,
                                "{kind} {axes:?} KKT residual {} > {}",
                                resid_norm.to_f64(),
                                kkt_bound.to_f64()
                            );
                        }
                        let basis = obs.local_enu_basis().unwrap();
                        hp_assert_orthonormal_basis(
                            "observer.local_enu_basis",
                            basis.east,
                            basis.north,
                            basis.up,
                            ORTHO_TOL,
                        );
                        assert!(
                            hp_vsep(Hp::from_vec3(basis.up), Hp::from_vec3(obs_n)) <= ORTHO_TOL,
                            "{kind} {axes:?} basis.up != obs_n"
                        );

                        // Check look_angle_from_body_fixed and observe_from_body_surface on representative altitudes.
                        if alt_idx <= 2 {
                            let step = if max_axis < 1.0e-100 {
                                pow2(-1040)
                            } else if max_axis > 1.0e290 {
                                pow2(1015)
                            } else {
                                max_axis
                            };
                            let tgt_hp = [
                                pos_f_hp[0]
                                    .add(Hp::from_f64(step).mul(Hp::from_f64(basis.east[0])))
                                    .add(Hp::from_f64(step).mul(Hp::from_f64(basis.up[0]))),
                                pos_f_hp[1]
                                    .add(Hp::from_f64(step).mul(Hp::from_f64(basis.east[1])))
                                    .add(Hp::from_f64(step).mul(Hp::from_f64(basis.up[1]))),
                                pos_f_hp[2]
                                    .add(Hp::from_f64(step).mul(Hp::from_f64(basis.east[2])))
                                    .add(Hp::from_f64(step).mul(Hp::from_f64(basis.up[2]))),
                            ];
                            if !tgt_hp.iter().any(|c| c.overflows_f64()) {
                                let tgt = BodyFixedPositionKm::new(
                                    frame,
                                    [tgt_hp[0].to_f64(), tgt_hp[1].to_f64(), tgt_hp[2].to_f64()],
                                )
                                .unwrap();
                                let rel_hp = [
                                    Hp::from_f64(tgt.position_km[0]).sub(pos_f_hp[0]),
                                    Hp::from_f64(tgt.position_km[1]).sub(pos_f_hp[1]),
                                    Hp::from_f64(tgt.position_km[2]).sub(pos_f_hp[2]),
                                ];
                                let rel_range_hp = hp_norm3(rel_hp);
                                if !rel_range_hp.is_zero() {
                                    let look_res = obs.look_angle_from_body_fixed(tgt);
                                    if rel_range_hp.overflows_f64()
                                        || rel_hp.iter().any(|c| c.overflows_f64())
                                    {
                                        assert!(matches!(look_res, Err(BodyFrameError::NonFinite)));
                                        verified_overflow_errors += 1;
                                    } else {
                                        let look = look_res.unwrap();
                                        let e_hp = Hp::from_vec3(basis.east);
                                        let n_hp = Hp::from_vec3(basis.north);
                                        let u_hp = Hp::from_vec3(basis.up);
                                        let enu_hp = [
                                            hp_dot(e_hp, rel_hp),
                                            hp_dot(n_hp, rel_hp),
                                            hp_dot(u_hp, rel_hp),
                                        ];
                                        let exp_el = hp_atan2(
                                            enu_hp[2],
                                            enu_hp[0]
                                                .mul(enu_hp[0])
                                                .add(enu_hp[1].mul(enu_hp[1]))
                                                .sqrt(),
                                        );
                                        assert!(hp_rel_close(look.range_km, rel_range_hp, 1.0e-11));
                                        assert!((look.elevation_rad - exp_el).abs() <= ANG_TOL);

                                        // Check observe_from_body_surface (geometric) on the same geometry.
                                        if let Ok(tgt_icrf) =
                                            orientation.body_fixed_to_icrf_position(tgt)
                                        {
                                            if let Ok(site_icrf) =
                                                orientation.body_fixed_to_icrf_position(pos)
                                            {
                                                let diff_icrf_hp = [
                                                    Hp::from_f64(tgt_icrf.position_km[0]).sub(
                                                        Hp::from_f64(site_icrf.position_km[0]),
                                                    ),
                                                    Hp::from_f64(tgt_icrf.position_km[1]).sub(
                                                        Hp::from_f64(site_icrf.position_km[1]),
                                                    ),
                                                    Hp::from_f64(tgt_icrf.position_km[2]).sub(
                                                        Hp::from_f64(site_icrf.position_km[2]),
                                                    ),
                                                ];
                                                if !diff_icrf_hp.iter().any(|c| c.overflows_f64())
                                                    && !hp_norm3(diff_icrf_hp).overflows_f64()
                                                    && !hp_norm3(diff_icrf_hp).is_zero()
                                                    && !rel_range_hp
                                                        .div(Hp::from_f64(step))
                                                        .sub(Hp::from_f64(std::f64::consts::SQRT_2))
                                                        .abs()
                                                        .to_f64()
                                                        .is_nan()
                                                {
                                                    let obs_res = observe_from_body_surface(
                                                        &obs,
                                                        &static_orientation,
                                                        BodyTarget::DirectBarycentricStates {
                                                            observer_body_position_km: [0.0; 3],
                                                            observer_body_velocity_km_s: [0.0; 3],
                                                            target_position_km: tgt_icrf
                                                                .position_km,
                                                            target_velocity_km_s: [0.0; 3],
                                                            sun_position_km: None,
                                                        },
                                                        BodyObserveOptions::geometric(),
                                                    );
                                                    if let Ok(ob) = obs_res {
                                                        // Allow cancellation when ||pos|| >> step.
                                                        let pos_scale = hp_norm3(pos_f_hp);
                                                        if pos_scale.cmp_abs(
                                                            rel_range_hp.mul(Hp::from_f64(1.0e4)),
                                                        ) != std::cmp::Ordering::Greater
                                                        {
                                                            assert!(
                                                                hp_rel_close(
                                                                    ob.look_angle.range_km,
                                                                    rel_range_hp,
                                                                    1.0e-9
                                                                ),
                                                                "{kind} {axes:?} observe range={} vs {}",
                                                                ob.look_angle.range_km,
                                                                rel_range_hp.to_f64()
                                                            );
                                                            assert!(
                                                                (ob.look_angle.elevation_rad
                                                                    - exp_el)
                                                                    .abs()
                                                                    <= 1.0e-8
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // E. sub_observer_point_on_body (NearPoint & Intercept), surface_intercept,
                    //    and surface_illumination_angles on representative altitudes.
                    if alt_idx <= 2 && pos.position_km != [0.0; 3] {
                        // SubPointMethod::NearPoint
                        let sub_np =
                            sub_observer_point_on_body(ell, pos, SubPointMethod::NearPoint);
                        let srfvec_hp = [
                            np_hp[0].sub(pos_f_hp[0]),
                            np_hp[1].sub(pos_f_hp[1]),
                            np_hp[2].sub(pos_f_hp[2]),
                        ];
                        let np_range_hp = hp_norm3(srfvec_hp);
                        if alt_overflows
                            || np_range_hp.overflows_f64()
                            || srfvec_hp.iter().any(|c| c.overflows_f64())
                        {
                            assert!(matches!(sub_np, Err(BodyFrameError::NonFinite)));
                            verified_overflow_errors += 1;
                        } else {
                            let sr = sub_np.unwrap();
                            hp_assert_unit_normal(
                                "subpnt.near.normal",
                                sr.surface_normal,
                                ORTHO_TOL,
                            );
                            let sub_ang_tol = if alt < 0.0 { 1.0e-8 } else { ANG_TOL };
                            let sub_tol = if alt < 0.0 { 1.0e-8 } else { 1.0e-11 };
                            if let Some(k) = evolute_plane_axis {
                                let mut flipped = n_back_hp;
                                flipped[k] = flipped[k].neg();
                                let err = hp_vsep(Hp::from_vec3(sr.surface_normal), n_back_hp)
                                    .min(hp_vsep(Hp::from_vec3(sr.surface_normal), flipped));
                                assert!(err <= sub_ang_tol);
                            } else if !on_prolate_evolute_axis {
                                assert!(
                                    hp_vsep(Hp::from_vec3(sr.surface_normal), n_back_hp)
                                        <= sub_ang_tol
                                );
                            }
                            let sub_floor =
                                hp_norm3(pos_f_hp).mul(Hp::from_f64(64.0 * f64::EPSILON));
                            assert!(hp_rel_close_with_floor(
                                sr.range_km,
                                np_range_hp,
                                sub_tol,
                                sub_floor
                            ));
                            assert!(hp_rel_close_with_floor(
                                sr.altitude_km,
                                alt_back_hp,
                                sub_tol,
                                sub_floor
                            ));
                        }

                        // surface_intercept & SubPointMethod::Intercept toward body center.
                        // Whenever ||pos/axes|| lies within 2^-48 of 1.0 (e.g. alt == 0 or
                        // |alt| << max_axis so binary64 pos sits on the surface discontinuity),
                        // a center-pointing ray can legitimately hit either +ed or -ed.
                        let dir_in = [
                            -pos.position_km[0],
                            -pos.position_km[1],
                            -pos.position_km[2],
                        ];
                        let hit = ell
                            .surface_intercept(pos.position_km, dir_in)
                            .unwrap()
                            .expect("surface_intercept hits");
                        let y_norm_hp = hp_norm3([
                            pos_f_hp[0].div(axes_hp[0]),
                            pos_f_hp[1].div(axes_hp[1]),
                            pos_f_hp[2].div(axes_hp[2]),
                        ]);
                        let near_surface_boundary =
                            y_norm_hp.sub(Hp::ONE).abs().cmp_abs(Hp::from_f64(1.0e-13))
                                != std::cmp::Ordering::Greater;
                        if near_surface_boundary {
                            let ed_pos_hp = hp_edpnt(axes_hp, pos_f_hp);
                            let matches_pos =
                                (0..3).all(|i| hp_rel_close(hit[i], ed_pos_hp[i], 1.0e-11));
                            let matches_neg =
                                (0..3).all(|i| hp_rel_close(hit[i], ed_pos_hp[i].neg(), 1.0e-11));
                            assert!(
                                matches_pos || matches_neg,
                                "{kind} {axes:?} near-surface intercept hit={hit:?} vs ±{:?}",
                                ed_pos_hp.map(Hp::to_f64)
                            );
                        } else {
                            // For a ray from `pos` straight toward the origin (`dir = -pos`),
                            // the exact geometric intercept is closed-form `+edpnt(pos)` when
                            // strictly outside (`||y|| > 1`) and `-edpnt(pos)` when strictly
                            // inside (`||y|| < 1`), avoiding `1 - (1 - 2^-450)` cancellation.
                            let ed_pos_hp = hp_edpnt(axes_hp, pos_f_hp);
                            let hit_hp =
                                if y_norm_hp.cmp_abs(Hp::ONE) == std::cmp::Ordering::Greater {
                                    ed_pos_hp
                                } else {
                                    ed_pos_hp.map(Hp::neg)
                                };
                            for i in 0..3 {
                                assert!(
                                    hp_rel_close(hit[i], hit_hp[i], 1.0e-11),
                                    "{kind} {axes:?} alt_idx={alt_idx} surfpt[{i}]={} vs {}",
                                    hit[i],
                                    hit_hp[i].to_f64()
                                );
                            }
                            let int_srfvec_hp = [
                                hit_hp[0].sub(pos_f_hp[0]),
                                hit_hp[1].sub(pos_f_hp[1]),
                                hit_hp[2].sub(pos_f_hp[2]),
                            ];
                            let int_range_hp = hp_norm3(int_srfvec_hp);
                            let int_alt_hp = hp_norm3(pos_f_hp).sub(hp_norm3(hit_hp));
                            let sub_int =
                                sub_observer_point_on_body(ell, pos, SubPointMethod::Intercept);
                            if int_range_hp.overflows_f64()
                                || int_alt_hp.overflows_f64()
                                || int_srfvec_hp.iter().any(|c| c.overflows_f64())
                            {
                                assert!(matches!(sub_int, Err(BodyFrameError::NonFinite)));
                                verified_overflow_errors += 1;
                            } else {
                                let si = sub_int.unwrap();
                                hp_assert_unit_normal(
                                    "subpnt.int.normal",
                                    si.surface_normal,
                                    ORTHO_TOL,
                                );
                                let hit_norm_hp = hp_ellipsoid_normal(axes_hp, hit_hp);
                                assert!(
                                    hp_vsep(Hp::from_vec3(si.surface_normal), hit_norm_hp)
                                        <= ANG_TOL
                                );
                                let int_floor =
                                    hp_norm3(pos_f_hp).mul(Hp::from_f64(64.0 * f64::EPSILON));
                                assert!(hp_rel_close_with_floor(
                                    si.range_km,
                                    int_range_hp,
                                    1.0e-11,
                                    int_floor
                                ));
                            }
                        }

                        // Off-center non-collinear ray intercept and miss check against quadratic hp_surfpt.
                        if alt_idx == 1 && lat_deg == 45.0 && lon_deg == 37.0 {
                            let off_orig = [axes[0] * 1.5, axes[1] * 0.5, axes[2] * 0.25];
                            if off_orig.iter().all(|v| v.is_finite()) {
                                let off_dir = [-axes[0] * 1.25, -axes[1] * 0.25, axes[2] * 0.125];
                                if off_dir.iter().all(|v| v.is_finite()) {
                                    let q_hit = hp_surfpt(
                                        axes_hp,
                                        Hp::from_vec3(off_orig),
                                        Hp::from_vec3(off_dir),
                                    )
                                    .expect("off-center ray hits");
                                    let got_hit = ell
                                        .surface_intercept(off_orig, off_dir)
                                        .unwrap()
                                        .expect("off-center intercept hits");
                                    for i in 0..3 {
                                        assert!(
                                            hp_rel_close(got_hit[i], q_hit[i], 1.0e-11),
                                            "{kind} {axes:?} off-center surfpt[{i}]={} vs {}",
                                            got_hit[i],
                                            q_hit[i].to_f64()
                                        );
                                    }
                                }
                                let miss_dir = [0.0, axes[1], 0.0];
                                assert_eq!(
                                    ell.surface_intercept([axes[0] * 1.5, 0.0, 0.0], miss_dir)
                                        .unwrap(),
                                    None
                                );
                            }
                        }

                        // surface_illumination_angles with extreme-scale observer and illuminator.
                        if alt_idx == 1 {
                            let obs_illum =
                                BodyFixedPositionKm::new(frame, [1.5e308, 0.0, 0.0]).unwrap();
                            let sun_illum =
                                BodyFixedPositionKm::new(frame, [-1.5e308, 1.5e308, 0.0]).unwrap();
                            if obs_illum.position_km != srf.position_km
                                && sun_illum.position_km != srf.position_km
                            {
                                let il_ang =
                                    surface_illumination_angles(ell, srf, obs_illum, sun_illum)
                                        .unwrap();
                                let sp_hp = Hp::from_vec3(srf.position_km);
                                let o_hp = Hp::from_vec3(obs_illum.position_km);
                                let s_hp = Hp::from_vec3(sun_illum.position_km);
                                let ov_hp = [
                                    o_hp[0].sub(sp_hp[0]),
                                    o_hp[1].sub(sp_hp[1]),
                                    o_hp[2].sub(sp_hp[2]),
                                ];
                                let sv_hp = [
                                    s_hp[0].sub(sp_hp[0]),
                                    s_hp[1].sub(sp_hp[1]),
                                    s_hp[2].sub(sp_hp[2]),
                                ];
                                assert!(
                                    (il_ang.phase_rad - hp_vsep(sv_hp, ov_hp)).abs() <= ANG_TOL
                                );
                                assert!(
                                    (il_ang.incidence_rad - hp_vsep(sn_hp, sv_hp)).abs() <= ANG_TOL
                                );
                                assert!(
                                    (il_ang.emission_rad - hp_vsep(sn_hp, ov_hp)).abs() <= ANG_TOL
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Sweep the km -> AU and AU / C_AU_DAY normal-range boundaries in
    //    `observe_from_body_surface` (DirectBarycentricStates) against 128-bit Hp.
    let mut id_orient = orientation;
    id_orient.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    id_orient.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];
    let boundary_scales = [
        1.0e-305,
        3.5e-300,
        4.0e-300,
        8.063_397_663_867_812e-300,
        2.0e-299,
        6.0e-298,
        1.0e-296,
        1.0e-294,
    ];
    let boundary_option_sets = [
        BodyObserveOptions::geometric(),
        BodyObserveOptions::astrometric(),
        BodyObserveOptions::default().with_light_time(false),
        BodyObserveOptions::default(),
    ];
    for &scale in &boundary_scales {
        let ell_b = BodyEllipsoid::sphere(scale).unwrap();
        let obs_b = BodySurfaceObserver::from_body_fixed(
            BodyFixedPositionKm::new(frame, [scale, 0.0, 0.0]).unwrap(),
            ell_b,
        )
        .unwrap();
        let next1 = f64::from_bits(scale.to_bits() + 1);
        let next2 = f64::from_bits(scale.to_bits() + 2);
        let targets = [
            [next1, 0.0, 0.0],
            [next1, next2 - scale, 0.0],
            [2.0 * scale, scale, 0.0],
        ];
        for (ti, &tgt_km) in targets.iter().enumerate() {
            for (oi, &opts) in boundary_option_sets.iter().enumerate() {
                total_cases += 1;
                let obs_vel = [1.0e4, 0.0, 0.0];
                let tgt_vel = [0.0, 2.0e4, 0.0];
                let sun_pos = Some([0.0, 2.0 * scale, 0.0]);
                let got = observe_from_body_surface(
                    &obs_b,
                    &id_orient,
                    BodyTarget::DirectBarycentricStates {
                        observer_body_position_km: [0.0; 3],
                        observer_body_velocity_km_s: obs_vel,
                        target_position_km: tgt_km,
                        target_velocity_km_s: tgt_vel,
                        sun_position_km: sun_pos,
                    },
                    opts,
                )
                .unwrap_or_else(|e| {
                    panic!("boundary scale={scale:e} ti={ti} oi={oi} observe failed: {e}")
                });
                let expected = hp_observe_direct(
                    &obs_b, &id_orient, [0.0; 3], obs_vel, tgt_km, tgt_vel, sun_pos, opts,
                );
                assert_observe_matches_hp(
                    &format!("boundary scale={scale:e} ti={ti} oi={oi}"),
                    &got,
                    &expected,
                    1.0e-11,
                    1.0e-11,
                );
            }
        }
    }

    // 5. Sweep observer speeds inside the stated domain (|v_obs| < c / 2) and
    //    constant-velocity target speeds inside [0, c), across alignments
    //    (parallel, antiparallel, 1 ULP beside both, perpendicular, approaching
    //    and receding), all 8 combinations of (light_time, deflection, aberration),
    //    and all four BodyTarget paths (DirectBarycentricStates, BarycentricState,
    //    Spk, SpkKernels), plus uniform Err(ObserverSpeedExceedsLimit) for all
    //    |v_obs| >= c / 2 and Err(NonFinite) for all |v_target| >= c.
    let all_options: [BodyObserveOptions; 8] = [
        BodyObserveOptions::geometric(),
        BodyObserveOptions::geometric().with_aberration(true),
        BodyObserveOptions::geometric().with_deflection(true),
        BodyObserveOptions::geometric()
            .with_deflection(true)
            .with_aberration(true),
        BodyObserveOptions::astrometric(),
        BodyObserveOptions::astrometric().with_aberration(true),
        BodyObserveOptions::astrometric().with_deflection(true),
        BodyObserveOptions::default(),
    ];

    let c_km_s = C_KM_S_REF;
    let c_half = C_HALF_KM_S_REF;
    let c_half_down_1 = f64::from_bits(c_half.to_bits() - 1);
    let c_half_up_1 = f64::from_bits(c_half.to_bits() + 1);
    let c_down_1 = f64::from_bits(c_km_s.to_bits() - 1);
    let c_up_1 = f64::from_bits(c_km_s.to_bits() + 1);
    let diag2_sub: [f64; 3] = [211_985.28, 211_985.280_000_766_45, 0.0];
    let diag2_sup: [f64; 3] = [
        211_985.28,
        f64::from_bits(211_985.280_000_766_45_f64.to_bits() + 1),
        0.0,
    ];
    let diag3_sub: [f64; 3] = [173_085.256_327_319_54; 3];
    let diag3_sup: [f64; 3] = [f64::from_bits(173_085.256_327_319_54_f64.to_bits() + 1); 3];
    // Exact halving keeps all 53 significand bits, so 4 * |diag_half|^2 == |diag|^2.
    let diag2_half_sub: [f64; 3] = [diag2_sub[0] * 0.5, diag2_sub[1] * 0.5, 0.0];
    let diag2_half_sup: [f64; 3] = [
        diag2_half_sub[0],
        f64::from_bits(diag2_half_sub[1].to_bits() + 1),
        0.0,
    ];
    let diag3_half_sub: [f64; 3] = [diag3_sub[0] * 0.5; 3];
    let diag3_half_sup: [f64; 3] = [f64::from_bits(diag3_half_sub[0].to_bits() + 1); 3];

    let axis_obs_speeds: [(&str, f64); 10] = [
        ("zero", 0.0),
        ("subnormal_min", f64::from_bits(1)),
        ("subnormal_mid", 1.0e-315),
        ("subnormal_beta", 1.0e-305),
        ("tiny_1e-100", 1.0e-100 * c_km_s),
        ("small_1e-10", 1.0e-10 * c_km_s),
        ("planetary_1e-4", 1.0e-4 * c_km_s),
        ("moderate_0.1", 0.1 * c_km_s),
        ("below_half_0.49", 0.49 * c_km_s),
        ("axis_half_minus_1ulp", c_half_down_1),
    ];

    let axis_tgt_speeds: [(&str, f64); 10] = [
        ("zero", 0.0),
        ("subnormal_min", f64::from_bits(1)),
        ("subnormal_beta", 1.0e-305),
        ("planetary_1e-4", 1.0e-4 * c_km_s),
        ("moderate_0.1", 0.1 * c_km_s),
        ("below_half_0.49", 0.49 * c_km_s),
        ("exact_half_0.5", 0.5 * c_km_s),
        ("rel_0.9", 0.9 * c_km_s),
        ("near_c_1e-8", (1.0 - 1.0e-8) * c_km_s),
        ("axis_c_minus_1ulp", c_down_1),
    ];

    // Derived speed-sweep bounds:
    // - Fast path (beta < 0.5): fixed-point light-time stops at tol <= 1e-13 * t with
    //   Lipschitz factor L = beta < 0.5 => |t - t*| <= (L / (1 - L)) * tol < 1e-13 * t;
    //   all remaining binary64 ops have condition <= 2 => <= 1e-11 rel / rad.
    // - WideFloat path (fast-path fallback or target beta >= 0.5): 128-bit arithmetic
    //   retains >= 120 bits through light-cone, deflection, and aberration => <= 1e-11 rel / rad.
    const SPEED_REL_TOL: f64 = 1.0e-11;
    const SPEED_ANG_TOL: f64 = 1.0e-11;

    let speed_ell = BodyEllipsoid::sphere(1_000.0).unwrap();
    let speed_obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [1_000.0, 0.0, 0.0]).unwrap(),
        speed_ell,
    )
    .unwrap();
    let r_sep = 1.0e6_f64;
    let r_sep_plus1 = f64::from_bits(r_sep.to_bits() + 1);
    let r_sep_neg_plus1 = f64::from_bits((-r_sep).to_bits() + 1);
    let axis_rel_vecs: [(&str, [f64; 3]); 6] = [
        ("parallel", [r_sep, 0.0, 0.0]),
        ("parallel_1ulp", [r_sep, r_sep_plus1 - r_sep, 0.0]),
        ("antiparallel", [-r_sep, 0.0, 0.0]),
        (
            "antiparallel_1ulp",
            [-r_sep, (-r_sep) - r_sep_neg_plus1, 0.0],
        ),
        ("antiparallel_near", [-r_sep, 1.0e-2, 0.0]),
        ("perpendicular", [0.0, r_sep, 0.0]),
    ];

    let obs_body_pos_1au = [149_597_870.7, 0.0, 0.0];
    let sun_origin = Some([0.0, 0.0, 0.0]);
    let mut speed_cases = 0usize;
    let mut verified_speed_limit_errors = 0usize;

    // 5a. DirectBarycentricStates: observer velocity sweep (< c / 2) and target velocity sweep (< c).
    type DirectVelCase<'a> = (&'a str, [f64; 3], Vec<(&'a str, [f64; 3])>);
    let d2_par = [r_sep, r_sep, 0.0];
    let d2_par_1ulp = [r_sep, f64::from_bits(r_sep.to_bits() + 1), 0.0];
    let d2_anti = [-r_sep, -r_sep, 0.0];
    let d2_anti_1ulp = [-r_sep, f64::from_bits((-r_sep).to_bits() + 1), 0.0];
    let d2_perp = [-r_sep, r_sep, 0.0];
    let d2_rels = vec![
        ("parallel", d2_par),
        ("parallel_1ulp", d2_par_1ulp),
        ("antiparallel", d2_anti),
        ("antiparallel_1ulp", d2_anti_1ulp),
        ("perpendicular", d2_perp),
    ];
    let d3_par = [r_sep, r_sep, r_sep];
    let d3_par_1ulp = [r_sep, r_sep, f64::from_bits(r_sep.to_bits() + 1)];
    let d3_anti = [-r_sep, -r_sep, -r_sep];
    let d3_anti_1ulp = [-r_sep, -r_sep, f64::from_bits((-r_sep).to_bits() + 1)];
    let d3_perp = [r_sep, -r_sep, 0.0];
    let d3_rels = vec![
        ("parallel", d3_par),
        ("parallel_1ulp", d3_par_1ulp),
        ("antiparallel", d3_anti),
        ("antiparallel_1ulp", d3_anti_1ulp),
        ("perpendicular", d3_perp),
    ];

    let mut direct_obs_vectors: Vec<DirectVelCase<'_>> = Vec::new();
    for &(label, spd) in &axis_obs_speeds {
        direct_obs_vectors.push((label, [spd, 0.0, 0.0], axis_rel_vecs.to_vec()));
    }
    direct_obs_vectors.push(("diag2_below_half", diag2_half_sub, d2_rels.clone()));
    direct_obs_vectors.push(("diag3_below_half", diag3_half_sub, d3_rels.clone()));

    for (vlabel, vel, rels) in &direct_obs_vectors {
        for &(alabel, rel) in rels {
            let tgt_pos = [
                obs_body_pos_1au[0] + speed_obs.position_km[0] + rel[0],
                obs_body_pos_1au[1] + speed_obs.position_km[1] + rel[1],
                obs_body_pos_1au[2] + speed_obs.position_km[2] + rel[2],
            ];
            for (oi, &opts) in all_options.iter().enumerate() {
                speed_cases += 1;
                total_cases += 1;
                let got_obs = observe_from_body_surface(
                    &speed_obs,
                    &id_orient,
                    BodyTarget::DirectBarycentricStates {
                        observer_body_position_km: obs_body_pos_1au,
                        observer_body_velocity_km_s: *vel,
                        target_position_km: tgt_pos,
                        target_velocity_km_s: [0.0; 3],
                        sun_position_km: sun_origin,
                    },
                    opts,
                )
                .unwrap_or_else(|e| panic!("direct obs_vel {vlabel}/{alabel}/opt{oi} failed: {e}"));
                let exp_obs = hp_observe_direct(
                    &speed_obs,
                    &id_orient,
                    obs_body_pos_1au,
                    *vel,
                    tgt_pos,
                    [0.0; 3],
                    sun_origin,
                    opts,
                );
                assert_observe_matches_hp(
                    &format!("direct obs_vel {vlabel}/{alabel}/opt{oi}"),
                    &got_obs,
                    &exp_obs,
                    SPEED_REL_TOL,
                    SPEED_ANG_TOL,
                );
            }
        }
    }

    let mut direct_tgt_vectors: Vec<DirectVelCase<'_>> = Vec::new();
    for &(label, spd) in &axis_tgt_speeds {
        direct_tgt_vectors.push((label, [spd, 0.0, 0.0], axis_rel_vecs.to_vec()));
    }
    direct_tgt_vectors.push(("diag2_below_c", diag2_sub, d2_rels.clone()));
    direct_tgt_vectors.push(("diag3_below_c", diag3_sub, d3_rels));

    for (vlabel, vel, rels) in &direct_tgt_vectors {
        for &(alabel, rel) in rels {
            let tgt_pos = [
                obs_body_pos_1au[0] + speed_obs.position_km[0] + rel[0],
                obs_body_pos_1au[1] + speed_obs.position_km[1] + rel[1],
                obs_body_pos_1au[2] + speed_obs.position_km[2] + rel[2],
            ];
            for (oi, &opts) in all_options.iter().enumerate() {
                speed_cases += 1;
                total_cases += 1;
                let got_tgt = observe_from_body_surface(
                    &speed_obs,
                    &id_orient,
                    BodyTarget::DirectBarycentricStates {
                        observer_body_position_km: obs_body_pos_1au,
                        observer_body_velocity_km_s: [0.0; 3],
                        target_position_km: tgt_pos,
                        target_velocity_km_s: *vel,
                        sun_position_km: sun_origin,
                    },
                    opts,
                )
                .unwrap_or_else(|e| panic!("direct tgt_vel {vlabel}/{alabel}/opt{oi} failed: {e}"));
                let exp_tgt = hp_observe_direct(
                    &speed_obs,
                    &id_orient,
                    obs_body_pos_1au,
                    [0.0; 3],
                    tgt_pos,
                    *vel,
                    sun_origin,
                    opts,
                );
                assert_observe_matches_hp(
                    &format!("direct tgt_vel {vlabel}/{alabel}/opt{oi}"),
                    &got_tgt,
                    &exp_tgt,
                    SPEED_REL_TOL,
                    SPEED_ANG_TOL,
                );
            }
        }
    }

    // Simultaneous in-domain observer + target velocities and frame-conversion
    // site velocity composition (body_vel + (dR/dt)^T * r_site, including cancellation).
    for (label, body_v, rdot_row0, tgt_v) in [
        (
            "split_sum_below_half_c",
            [100_000.0, 0.0, 0.0],
            [(c_half_down_1 - 100_000.0) / 1_000.0, 0.0, 0.0],
            [-0.9 * c_km_s, 0.0, 0.0],
        ),
        (
            "cancel_to_small_subluminal",
            [1.0e12, 0.0, 0.0],
            [-(1.0e12 - 100.0) / 1_000.0, 0.0, 0.0],
            [0.5 * c_km_s, 0.0, 0.0],
        ),
        (
            "obs_below_half_tgt_near_c",
            [c_half_down_1, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [c_down_1, 0.0, 0.0],
        ),
    ] {
        let mut rot_orient = id_orient;
        rot_orient.rotation_rate_icrf_to_fixed[0] = rdot_row0;
        let tgt_pos = [
            obs_body_pos_1au[0] + 1_000.0 - r_sep,
            obs_body_pos_1au[1] + 50.0,
            0.0,
        ];
        for (oi, &opts) in all_options.iter().enumerate() {
            speed_cases += 1;
            total_cases += 1;
            let got = observe_from_body_surface(
                &speed_obs,
                &rot_orient,
                BodyTarget::DirectBarycentricStates {
                    observer_body_position_km: obs_body_pos_1au,
                    observer_body_velocity_km_s: body_v,
                    target_position_km: tgt_pos,
                    target_velocity_km_s: tgt_v,
                    sun_position_km: sun_origin,
                },
                opts,
            )
            .unwrap_or_else(|e| panic!("direct combined {label}/opt{oi} failed: {e}"));
            let exp = hp_observe_direct(
                &speed_obs,
                &rot_orient,
                obs_body_pos_1au,
                body_v,
                tgt_pos,
                tgt_v,
                sun_origin,
                opts,
            );
            assert_observe_matches_hp(
                &format!("direct combined {label}/opt{oi}"),
                &got,
                &exp,
                SPEED_REL_TOL,
                SPEED_ANG_TOL,
            );
        }
    }

    // 5b. BodyTarget::BarycentricState (SPK observer body + Sun, caller-supplied target state).
    let spk = Spk::from_bytes(DE440S_EXCERPT).unwrap();
    let mut spk_pool = SpkKernels::new();
    spk_pool.push(spk.clone());
    let et_spk = 755_000_000.5;
    let moon_ssb = spk.spk_state_in_frame(301, 0, et_spk, 1).unwrap();
    let moon_frame = IauBody::Moon.frame();
    let moon_unit_ell = BodyEllipsoid::from_iau_body(IauBody::Moon);
    // Site at [1.0, 1.0, 0.0] so row 0 of dR/dt cancels moon_ssb.velocity_km_s
    // bit-exactly and row 1 injects any desired observer velocity bit-exactly.
    let moon_site_obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(moon_frame, [1.0, 1.0, 0.0]).unwrap(),
        moon_unit_ell,
    )
    .unwrap();
    let mut moon_id_orient = iau_orientation(IauBody::Moon, et_spk).unwrap();
    moon_id_orient.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    moon_id_orient.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];
    let make_exact_obs_orient = |desired_vel: [f64; 3]| -> BodyOrientation {
        let mut o = moon_id_orient;
        o.rotation_rate_icrf_to_fixed = [
            [
                -moon_ssb.velocity_km_s[0],
                -moon_ssb.velocity_km_s[1],
                -moon_ssb.velocity_km_s[2],
            ],
            desired_vel,
            [0.0; 3],
        ];
        o
    };

    let bary_tgt_speeds: [(&str, [f64; 3]); 8] = [
        ("zero", [0.0; 3]),
        ("subnormal_min", [f64::from_bits(1), 0.0, 0.0]),
        ("planetary_1e-4", [1.0e-4 * c_km_s, 0.0, 0.0]),
        ("below_half_0.49", [0.49 * c_km_s, 0.0, 0.0]),
        ("exact_half_0.5", [0.5 * c_km_s, 0.0, 0.0]),
        ("rel_0.9", [0.9 * c_km_s, 0.0, 0.0]),
        ("axis_c_minus_1ulp", [c_down_1, 0.0, 0.0]),
        ("diag2_below_c", diag2_sub),
    ];
    for &(vlabel, vel) in &bary_tgt_speeds {
        let rels: &[(&str, [f64; 3])] = if vlabel == "diag2_below_c" {
            &d2_rels
        } else {
            &axis_rel_vecs
        };
        for &(alabel, rel) in rels {
            let tgt_pos = [
                moon_ssb.position_km[0] + moon_site_obs.position_km[0] + rel[0],
                moon_ssb.position_km[1] + moon_site_obs.position_km[1] + rel[1],
                moon_ssb.position_km[2] + moon_site_obs.position_km[2] + rel[2],
            ];
            for (oi, &opts) in all_options.iter().enumerate() {
                speed_cases += 1;
                total_cases += 1;
                let got_t = observe_from_body_surface(
                    &moon_site_obs,
                    &moon_id_orient,
                    BodyTarget::BarycentricState {
                        kernel: &spk,
                        position_km: tgt_pos,
                        velocity_km_s: vel,
                    },
                    opts,
                )
                .unwrap_or_else(|e| panic!("bary tgt_vel {vlabel}/{alabel}/opt{oi} failed: {e}"));
                let exp_t = hp_observe_barycentric(
                    &moon_site_obs,
                    &moon_id_orient,
                    &spk,
                    tgt_pos,
                    vel,
                    opts,
                );
                assert_observe_matches_hp(
                    &format!("bary tgt_vel {vlabel}/{alabel}/opt{oi}"),
                    &got_t,
                    &exp_t,
                    SPEED_REL_TOL,
                    SPEED_ANG_TOL,
                );
            }
        }
    }

    let bary_obs_speeds: [(&str, [f64; 3]); 7] = [
        ("zero", [0.0; 3]),
        ("subnormal_min", [f64::from_bits(1), 0.0, 0.0]),
        ("subnormal_beta", [1.0e-305, 0.0, 0.0]),
        ("planetary_1e-4", [1.0e-4 * c_km_s, 0.0, 0.0]),
        ("below_half_0.49", [0.49 * c_km_s, 0.0, 0.0]),
        ("axis_half_minus_1ulp", [c_half_down_1, 0.0, 0.0]),
        ("diag2_below_half", diag2_half_sub),
    ];
    for &(vlabel, vel) in &bary_obs_speeds {
        let rels: &[(&str, [f64; 3])] = if vlabel == "diag2_below_half" {
            &d2_rels
        } else {
            &axis_rel_vecs
        };
        let orient_v = make_exact_obs_orient(vel);
        for &(alabel, rel) in rels {
            let tgt_pos = [
                moon_ssb.position_km[0] + moon_site_obs.position_km[0] + rel[0],
                moon_ssb.position_km[1] + moon_site_obs.position_km[1] + rel[1],
                moon_ssb.position_km[2] + moon_site_obs.position_km[2] + rel[2],
            ];
            for (oi, &opts) in all_options.iter().enumerate() {
                speed_cases += 1;
                total_cases += 1;
                let got_o = observe_from_body_surface(
                    &moon_site_obs,
                    &orient_v,
                    BodyTarget::BarycentricState {
                        kernel: &spk,
                        position_km: tgt_pos,
                        velocity_km_s: [0.0; 3],
                    },
                    opts,
                )
                .unwrap_or_else(|e| panic!("bary obs_vel {vlabel}/{alabel}/opt{oi} failed: {e}"));
                let exp_o = hp_observe_barycentric(
                    &moon_site_obs,
                    &orient_v,
                    &spk,
                    tgt_pos,
                    [0.0; 3],
                    opts,
                );
                assert_observe_matches_hp(
                    &format!("bary obs_vel {vlabel}/{alabel}/opt{oi}"),
                    &got_o,
                    &exp_o,
                    SPEED_REL_TOL,
                    SPEED_ANG_TOL,
                );
            }
        }
    }

    // 5c. BodyTarget::Spk and BodyTarget::SpkKernels (body-target paths) across observer speeds
    //     in [0, c / 2) aligned parallel, 1 ULP beside parallel, antiparallel, 1 ULP beside
    //     antiparallel, and perpendicular to Mars (NAIF 4) and Sun (NAIF 10).
    for &target_id in &[4_i32, 10_i32] {
        let tgt_km = spk
            .spk_state_in_frame(target_id, 0, et_spk, 1)
            .unwrap()
            .position_km;
        let los = [
            tgt_km[0] - (moon_ssb.position_km[0] + moon_site_obs.position_km[0]),
            tgt_km[1] - (moon_ssb.position_km[1] + moon_site_obs.position_km[1]),
            tgt_km[2] - (moon_ssb.position_km[2] + moon_site_obs.position_km[2]),
        ];
        let los_norm = (los[0] * los[0] + los[1] * los[1] + los[2] * los[2]).sqrt();
        let u_par = [los[0] / los_norm, los[1] / los_norm, los[2] / los_norm];
        let u_anti = [-u_par[0], -u_par[1], -u_par[2]];
        let perp_raw = [-u_par[1], u_par[0], 0.0];
        let perp_norm = (perp_raw[0] * perp_raw[0] + perp_raw[1] * perp_raw[1]).sqrt();
        let u_perp = [perp_raw[0] / perp_norm, perp_raw[1] / perp_norm, 0.0];
        let nudge_1ulp = |v: [f64; 3]| -> [f64; 3] {
            // Shrink dominant component by 4 ULPs so adding 1 ULP to another stays < c / 2.
            let mut out = v;
            let mut imax = 0usize;
            if out[1].abs() > out[imax].abs() {
                imax = 1;
            }
            if out[2].abs() > out[imax].abs() {
                imax = 2;
            }
            let alt = (imax + 1) % 3;
            let b = out[imax].to_bits();
            if b > 4 {
                out[imax] = f64::from_bits(b - 4);
            }
            let a = out[alt].to_bits();
            out[alt] = f64::from_bits(a.saturating_add(1));
            out
        };

        let spk_speed_mags: [(&str, f64); 6] = [
            ("zero", 0.0),
            ("subnormal_min", f64::from_bits(1)),
            ("planetary_1e-4", 1.0e-4 * c_km_s),
            ("moderate_0.1", 0.1 * c_km_s),
            ("below_half_0.49", 0.49 * c_km_s),
            ("near_half_4ulp", f64::from_bits(c_half.to_bits() - 4)),
        ];
        for &(slabel, mag) in &spk_speed_mags {
            let dirs: [(&str, [f64; 3]); 5] = if mag == 0.0 || mag == f64::from_bits(1) {
                [
                    ("parallel", [mag, 0.0, 0.0]),
                    ("parallel_1ulp", [mag, 0.0, 0.0]),
                    ("antiparallel", [-mag, 0.0, 0.0]),
                    ("antiparallel_1ulp", [-mag, 0.0, 0.0]),
                    ("perpendicular", [0.0, mag, 0.0]),
                ]
            } else {
                let vp = [u_par[0] * mag, u_par[1] * mag, u_par[2] * mag];
                let va = [u_anti[0] * mag, u_anti[1] * mag, u_anti[2] * mag];
                let vperp = [u_perp[0] * mag, u_perp[1] * mag, u_perp[2] * mag];
                [
                    ("parallel", vp),
                    ("parallel_1ulp", nudge_1ulp(vp)),
                    ("antiparallel", va),
                    ("antiparallel_1ulp", nudge_1ulp(va)),
                    ("perpendicular", vperp),
                ]
            };
            for &(dlabel, vel) in &dirs {
                let orient_v = make_exact_obs_orient(vel);
                for (oi, &opts) in all_options.iter().enumerate() {
                    speed_cases += 1;
                    total_cases += 1;
                    let got_spk = observe_from_body_surface(
                        &moon_site_obs,
                        &orient_v,
                        BodyTarget::Spk {
                            kernel: &spk,
                            naif_id: target_id,
                        },
                        opts,
                    )
                    .unwrap_or_else(|e| {
                        panic!("spk({target_id}) {slabel}/{dlabel}/opt{oi} failed: {e}")
                    });
                    if oi == 7 {
                        let got_pool = observe_from_body_surface(
                            &moon_site_obs,
                            &orient_v,
                            BodyTarget::SpkKernels {
                                kernels: &spk_pool,
                                naif_id: target_id,
                            },
                            opts,
                        )
                        .unwrap();
                        assert_eq!(got_spk, got_pool);
                    }
                    let exp_spk = hp_observe_spk(&moon_site_obs, &orient_v, &spk, target_id, opts);
                    // SPK light-time tolerance is 1e-12 days (~8.6e-8 s => ~1.7e-10 rel on 500 s).
                    assert_observe_matches_hp(
                        &format!("spk({target_id}) {slabel}/{dlabel}/opt{oi}"),
                        &got_spk,
                        &exp_spk,
                        1.0e-9,
                        1.0e-11,
                    );
                }
            }
        }
    }

    // 5d. Observer speeds >= c / 2 MUST return Err(BodyObserveError::ObserverSpeedExceedsLimit)
    //     on EVERY path (DirectBarycentricStates, BarycentricState, Spk, SpkKernels) and EVERY
    //     BodyObserveOptions combination; constant-velocity target speeds >= c MUST return
    //     Err(BodyObserveError::NonFinite) whenever light time is enabled.
    let over_limit_obs_vels: [(&str, [f64; 3]); 10] = [
        ("exact_half_pos", [c_half, 0.0, 0.0]),
        ("exact_half_neg", [-c_half, 0.0, 0.0]),
        ("exact_half_perp", [0.0, c_half, 0.0]),
        ("half_plus_1ulp", [c_half_up_1, 0.0, 0.0]),
        ("diag2_above_half", diag2_half_sup),
        ("diag3_above_half", diag3_half_sup),
        ("exact_c", [c_km_s, 0.0, 0.0]),
        ("two_c", [2.0 * c_km_s, 0.0, 0.0]),
        ("f64_max", [f64::MAX, 0.0, 0.0]),
        ("overflow_norm", [f64::MAX, f64::MAX, 0.0]),
    ];
    let sup_tgt_direct = [obs_body_pos_1au[0] + 1_000.0 + r_sep, 0.0, 0.0];
    let sup_tgt_bary = [
        moon_ssb.position_km[0] + 1.0 + r_sep,
        moon_ssb.position_km[1] + 1.0,
        moon_ssb.position_km[2],
    ];
    let assert_obs_speed_limit_err =
        |label: &str, res: Result<BodySurfaceObservation, BodyObserveError>| match res {
            Err(BodyObserveError::ObserverSpeedExceedsLimit {
                speed_km_s,
                limit_km_s,
            }) => {
                assert_eq!(limit_km_s, c_half, "{label}: unexpected limit_km_s");
                assert!(
                    !speed_km_s.is_nan() && speed_km_s >= limit_km_s,
                    "{label}: invalid speed_km_s={speed_km_s}"
                );
            }
            other => panic!("{label}: expected ObserverSpeedExceedsLimit, got {other:?}"),
        };
    for &(vlabel, svel) in &over_limit_obs_vels {
        let orient_over = make_exact_obs_orient(svel);
        for &opts in &all_options {
            assert_obs_speed_limit_err(
                &format!("direct obs_vel {vlabel} {opts:?}"),
                observe_from_body_surface(
                    &speed_obs,
                    &id_orient,
                    BodyTarget::DirectBarycentricStates {
                        observer_body_position_km: obs_body_pos_1au,
                        observer_body_velocity_km_s: svel,
                        target_position_km: sup_tgt_direct,
                        target_velocity_km_s: [0.0; 3],
                        sun_position_km: sun_origin,
                    },
                    opts,
                ),
            );
            assert_obs_speed_limit_err(
                &format!("bary obs_vel {vlabel} {opts:?}"),
                observe_from_body_surface(
                    &moon_site_obs,
                    &orient_over,
                    BodyTarget::BarycentricState {
                        kernel: &spk,
                        position_km: sup_tgt_bary,
                        velocity_km_s: [0.0; 3],
                    },
                    opts,
                ),
            );
            assert_obs_speed_limit_err(
                &format!("spk obs_vel {vlabel} {opts:?}"),
                observe_from_body_surface(
                    &moon_site_obs,
                    &orient_over,
                    BodyTarget::Spk {
                        kernel: &spk,
                        naif_id: 4,
                    },
                    opts,
                ),
            );
            assert_obs_speed_limit_err(
                &format!("spk_pool obs_vel {vlabel} {opts:?}"),
                observe_from_body_surface(
                    &moon_site_obs,
                    &orient_over,
                    BodyTarget::SpkKernels {
                        kernels: &spk_pool,
                        naif_id: 4,
                    },
                    opts,
                ),
            );
            verified_speed_limit_errors += 4;
        }
    }

    let superluminal_tgt_vels: [(&str, [f64; 3]); 7] = [
        ("exact_c_pos", [c_km_s, 0.0, 0.0]),
        ("exact_c_neg", [-c_km_s, 0.0, 0.0]),
        ("c_plus_1ulp", [c_up_1, 0.0, 0.0]),
        ("diag2_above_c", diag2_sup),
        ("diag3_above_c", diag3_sup),
        ("two_c", [2.0 * c_km_s, 0.0, 0.0]),
        ("f64_max", [f64::MAX, 0.0, 0.0]),
    ];
    for &(vlabel, svel) in &superluminal_tgt_vels {
        for &opts in &all_options {
            if opts.light_time {
                let r_dir_t = observe_from_body_surface(
                    &speed_obs,
                    &id_orient,
                    BodyTarget::DirectBarycentricStates {
                        observer_body_position_km: obs_body_pos_1au,
                        observer_body_velocity_km_s: [0.0; 3],
                        target_position_km: sup_tgt_direct,
                        target_velocity_km_s: svel,
                        sun_position_km: sun_origin,
                    },
                    opts,
                );
                assert!(
                    matches!(r_dir_t, Err(BodyObserveError::NonFinite)),
                    "direct tgt_vel {vlabel} {opts:?} expected NonFinite, got {r_dir_t:?}"
                );
                let r_bary_t = observe_from_body_surface(
                    &moon_site_obs,
                    &moon_id_orient,
                    BodyTarget::BarycentricState {
                        kernel: &spk,
                        position_km: sup_tgt_bary,
                        velocity_km_s: svel,
                    },
                    opts,
                );
                assert!(
                    matches!(r_bary_t, Err(BodyObserveError::NonFinite)),
                    "bary tgt_vel {vlabel} {opts:?} expected NonFinite, got {r_bary_t:?}"
                );
                verified_speed_limit_errors += 2;
            }
        }
    }

    // 6. Deflection geometry sweep inside the stated physical domain: observer and
    //    light path lie outside the deflecting body (Sun, R_sun = 696_340 km), and
    //    observer speed satisfies |v_obs| < c / 2.
    const R_SUN_KM: f64 = 696_340.0;
    let au_km = 149_597_870.7_f64;
    // Observer at [au_km, 0, 0]; cutoff boundary 1 - |ep| = 1e-11 => theta_cut ~= 4.4721e-6 rad.
    let obs_at_1au = [au_km - 1_000.0, 0.0, 0.0];
    let theta_in = 4.2e-6_f64; // strictly inside collinear cutoff (delta == 0)
    let theta_out = 4.8e-6_f64; // strictly outside collinear cutoff (delta active)
    let theta_limb = R_SUN_KM / au_km; // solar limb grazing angle (~0.004655 rad)
    let theta_5deg = 5.0_f64.to_radians();

    let deflection_targets: Vec<(&str, [f64; 3], bool)> = vec![
        // In front of the Sun (between observer at +1 AU and Sun at origin; ray outside Sun).
        ("front_collinear", [0.5 * au_km, 0.0, 0.0], false),
        (
            "front_1ulp_off",
            [0.5 * au_km, f64::from_bits(1), 0.0],
            false,
        ),
        (
            "front_inside_cutoff",
            [0.5 * au_km, 0.5 * au_km * theta_in, 0.0],
            false,
        ),
        (
            "front_outside_cutoff",
            [0.5 * au_km, 0.5 * au_km * theta_out, 0.0],
            true,
        ),
        (
            "front_limb_angle",
            [0.5 * au_km, 0.5 * au_km * theta_limb, 0.0],
            true,
        ),
        (
            "front_5deg",
            [0.5 * au_km, 0.5 * au_km * theta_5deg, 0.0],
            true,
        ),
        // At the front surface and grazing limb of the Sun (ray strictly outside Sun interior).
        ("edge_front", [R_SUN_KM, 0.0, 0.0], false),
        ("edge_limb_y", [0.0, R_SUN_KM, 0.0], true),
        (
            "edge_limb_y_plus_1ulp",
            [0.0, f64::from_bits(R_SUN_KM.to_bits() + 1), 0.0],
            true,
        ),
        (
            "edge_limb_diag",
            [
                0.0,
                R_SUN_KM * std::f64::consts::FRAC_1_SQRT_2,
                R_SUN_KM * std::f64::consts::FRAC_1_SQRT_2,
            ],
            true,
        ),
        // Behind the Sun with light path grazing or clearing the solar limb.
        (
            "behind_1au_grazing_limb",
            [-au_km, 2.0 * R_SUN_KM, 0.0],
            true,
        ),
        (
            "behind_1au_grazing_limb_plus_1ulp",
            [-au_km, f64::from_bits((2.0 * R_SUN_KM).to_bits() + 1), 0.0],
            true,
        ),
        (
            "behind_100au_grazing_limb",
            [-100.0 * au_km, 101.0 * R_SUN_KM, 0.0],
            true,
        ),
        (
            "behind_1e6au_grazing_limb",
            [-1.0e6 * au_km, (1.0e6 + 1.0) * R_SUN_KM, 0.0],
            true,
        ),
        (
            "behind_1au_5deg",
            [-au_km, 2.0 * au_km * theta_5deg, 0.0],
            true,
        ),
    ];

    let def_speeds: [(&str, [f64; 3], [f64; 3]); 5] = [
        ("static", [0.0; 3], [0.0; 3]),
        ("planetary", [0.0, 30.0, 0.0], [0.0, -24.0, 0.0]),
        (
            "obs_0.25c",
            [0.25 * c_km_s, 0.0, 0.0],
            [0.0, 0.25 * c_km_s, 0.0],
        ),
        (
            "obs_0.49c",
            [0.49 * c_km_s, 0.0, 0.0],
            [0.0, 0.49 * c_km_s, 0.0],
        ),
        (
            "obs_half_minus_1ulp",
            [c_half_down_1, 0.0, 0.0],
            [0.0, 0.0, c_down_1],
        ),
    ];
    let def_options = [
        BodyObserveOptions::geometric().with_deflection(true),
        BodyObserveOptions::geometric()
            .with_deflection(true)
            .with_aberration(true),
        BodyObserveOptions::astrometric().with_deflection(true),
        BodyObserveOptions::default(),
    ];

    let mut deflection_cases = 0usize;
    for &(dlabel, tgt_km, expect_nonzero_static_def) in &deflection_targets {
        for &(slabel, obs_v, tgt_v) in &def_speeds {
            for (oi, &opts) in def_options.iter().enumerate() {
                deflection_cases += 1;
                total_cases += 1;
                let got = observe_from_body_surface(
                    &speed_obs,
                    &id_orient,
                    BodyTarget::DirectBarycentricStates {
                        observer_body_position_km: obs_at_1au,
                        observer_body_velocity_km_s: obs_v,
                        target_position_km: tgt_km,
                        target_velocity_km_s: tgt_v,
                        sun_position_km: Some([0.0; 3]),
                    },
                    opts,
                )
                .unwrap_or_else(|e| panic!("deflection {dlabel}/{slabel}/opt{oi} failed: {e}"));
                let exp = hp_observe_direct(
                    &speed_obs,
                    &id_orient,
                    obs_at_1au,
                    obs_v,
                    tgt_km,
                    tgt_v,
                    Some([0.0; 3]),
                    opts,
                );
                assert_observe_matches_hp(
                    &format!("deflection {dlabel}/{slabel}/opt{oi}"),
                    &got,
                    &exp,
                    SPEED_REL_TOL,
                    SPEED_ANG_TOL,
                );
                // Verify active/inactive deflection and Einstein ~1.75" solar-limb angle.
                if slabel == "static" && oi == 0 {
                    let delta = [
                        got.apparent_icrf_km[0] - got.astrometric_icrf_km[0],
                        got.apparent_icrf_km[1] - got.astrometric_icrf_km[1],
                        got.apparent_icrf_km[2] - got.astrometric_icrf_km[2],
                    ];
                    let dnorm =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    if expect_nonzero_static_def {
                        assert!(dnorm > 0.0, "{dlabel}: expected active deflection");
                    } else {
                        assert_eq!(dnorm, 0.0, "{dlabel}: expected zero collinear deflection");
                    }
                    if dlabel == "behind_1e6au_grazing_limb" {
                        let pnorm = got.look_angle.range_km;
                        let shift_arcsec = (dnorm / pnorm).to_degrees() * 3600.0;
                        // 4 * GM_sun / (c^2 * R_sun) = 1.7501... arcsec.
                        assert!(
                            (shift_arcsec - 1.7501).abs() < 0.002,
                            "solar-limb Einstein deflection={shift_arcsec} arcsec"
                        );
                    }
                }
            }
        }
    }

    // Deflection geometry sweep on BodyTarget::BarycentricState using real SPK Sun
    // at ET = 755_000_000.5 (observer on Moon, light paths strictly outside the Sun).
    let sun_ssb = spk
        .spk_state_in_frame(10, 0, et_spk, 1)
        .unwrap()
        .position_km;
    let obs_moon_ssb = [
        moon_ssb.position_km[0] + moon_site_obs.position_km[0],
        moon_ssb.position_km[1] + moon_site_obs.position_km[1],
        moon_ssb.position_km[2] + moon_site_obs.position_km[2],
    ];
    let e_moon = [
        obs_moon_ssb[0] - sun_ssb[0],
        obs_moon_ssb[1] - sun_ssb[1],
        obs_moon_ssb[2] - sun_ssb[2],
    ];
    let e_moon_n = (e_moon[0] * e_moon[0] + e_moon[1] * e_moon[1] + e_moon[2] * e_moon[2]).sqrt();
    let eh = [
        e_moon[0] / e_moon_n,
        e_moon[1] / e_moon_n,
        e_moon[2] / e_moon_n,
    ];
    let perp_m_raw = [-eh[1], eh[0], 0.0];
    let perp_m_n = (perp_m_raw[0] * perp_m_raw[0] + perp_m_raw[1] * perp_m_raw[1]).sqrt();
    let ph_m = [perp_m_raw[0] / perp_m_n, perp_m_raw[1] / perp_m_n, 0.0];
    let pt_sun_frame = |axial_km: f64, trans_km: f64| -> [f64; 3] {
        [
            sun_ssb[0] + axial_km * eh[0] + trans_km * ph_m[0],
            sun_ssb[1] + axial_km * eh[1] + trans_km * ph_m[1],
            sun_ssb[2] + axial_km * eh[2] + trans_km * ph_m[2],
        ]
    };
    let bary_def_targets: [(&str, [f64; 3]); 6] = [
        ("bary_front_collinear", pt_sun_frame(0.5 * e_moon_n, 0.0)),
        (
            "bary_front_outside_cutoff",
            pt_sun_frame(0.5 * e_moon_n, 0.5 * e_moon_n * theta_out),
        ),
        (
            "bary_front_limb_angle",
            pt_sun_frame(0.5 * e_moon_n, 0.5 * R_SUN_KM),
        ),
        ("bary_edge_front", pt_sun_frame(R_SUN_KM, 0.0)),
        ("bary_edge_limb", pt_sun_frame(0.0, R_SUN_KM)),
        (
            "bary_behind_grazing_limb",
            pt_sun_frame(-e_moon_n, 2.0 * R_SUN_KM),
        ),
    ];
    for &(dlabel, tgt_km) in &bary_def_targets {
        for &(slabel, obs_v, tgt_v) in &[
            ("static", [0.0; 3], [0.0; 3]),
            (
                "obs_0.49c",
                [0.49 * c_km_s, 0.0, 0.0],
                [0.0, 0.49 * c_km_s, 0.0],
            ),
            (
                "obs_half_minus_1ulp",
                [c_half_down_1, 0.0, 0.0],
                [0.0, 0.0, c_down_1],
            ),
        ] {
            let orient_v = make_exact_obs_orient(obs_v);
            for (oi, &opts) in def_options.iter().enumerate() {
                deflection_cases += 1;
                total_cases += 1;
                let got = observe_from_body_surface(
                    &moon_site_obs,
                    &orient_v,
                    BodyTarget::BarycentricState {
                        kernel: &spk,
                        position_km: tgt_km,
                        velocity_km_s: tgt_v,
                    },
                    opts,
                )
                .unwrap_or_else(|e| panic!("{dlabel}/{slabel}/opt{oi} failed: {e}"));
                let exp =
                    hp_observe_barycentric(&moon_site_obs, &orient_v, &spk, tgt_km, tgt_v, opts);
                assert_observe_matches_hp(
                    &format!("{dlabel}/{slabel}/opt{oi}"),
                    &got,
                    &exp,
                    SPEED_REL_TOL,
                    SPEED_ANG_TOL,
                );
            }
        }
    }

    assert!(
        total_cases >= 7_000,
        "expected >= 7000 total sweep cases, ran {total_cases}"
    );
    assert!(
        speed_cases >= 2_000,
        "expected >= 2000 speed sweep cases, ran {speed_cases}"
    );
    assert!(
        deflection_cases >= 350,
        "expected >= 350 deflection sweep cases, ran {deflection_cases}"
    );
    assert!(
        verified_speed_limit_errors >= 350,
        "expected >= 350 verified speed-limit/superluminal errors, got {verified_speed_limit_errors}"
    );
    assert!(
        verified_lat_inverses >= 2_000,
        "expected >= 2000 verified forward/inverse latitude checks, got {verified_lat_inverses}"
    );
    assert!(
        verified_overflow_errors >= 100,
        "expected >= 100 verified out-of-range NonFinite errors, got {verified_overflow_errors}"
    );
}

#[test]
fn observe_from_body_surface_guards_derived_au_intermediates() {
    let frame = IauBody::Mars.frame();
    let mut id_orient = iau_orientation(IauBody::Mars, 755_000_000.5).unwrap();
    id_orient.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    id_orient.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];

    // 1. Target separated by 1 ULP in km whose AU difference collapses to exact [0, 0, 0].
    let base: f64 = 8.063_397_663_867_812e-300;
    let x1 = f64::from_bits(base.to_bits() + 1);
    let y2 = f64::from_bits(base.to_bits() + 2);
    let ell1 = BodyEllipsoid::sphere(base).unwrap();
    let obs1 = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [base, 0.0, 0.0]).unwrap(),
        ell1,
    )
    .unwrap();
    let direct_look1 = obs1
        .look_angle_from_body_fixed(BodyFixedPositionKm::new(frame, [x1, 0.0, 0.0]).unwrap())
        .unwrap();
    for opts in [
        BodyObserveOptions::geometric(),
        BodyObserveOptions::astrometric(),
        BodyObserveOptions::default(),
        BodyObserveOptions::default().with_light_time(false),
    ] {
        let got = observe_from_body_surface(
            &obs1,
            &id_orient,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: [0.0; 3],
                observer_body_velocity_km_s: [0.0; 3],
                target_position_km: [x1, 0.0, 0.0],
                target_velocity_km_s: [0.0; 3],
                sun_position_km: None,
            },
            opts,
        )
        .expect("distinct 1-ULP target near km->AU boundary must not fail with DegenerateGeometry");
        let expected = hp_observe_direct(
            &obs1,
            &id_orient,
            [0.0; 3],
            [0.0; 3],
            [x1, 0.0, 0.0],
            [0.0; 3],
            None,
            opts,
        );
        assert_observe_matches_hp("case1_1ulp_collapse", &got, &expected, 1.0e-12, 1.0e-12);
        assert!((got.look_angle.elevation_deg - 90.0).abs() < 1.0e-12);
        assert!((got.look_angle.range_km - direct_look1.range_km).abs() <= 4.0 * f64::from_bits(1));
    }

    // 2. Two-axis ULP separation where X collapses to 0 in AU and Y becomes subnormal.
    let obs2 = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [base, base, 0.0]).unwrap(),
        ell1,
    )
    .unwrap();
    let got2 = observe_from_body_surface(
        &obs2,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0; 3],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [x1, y2, 0.0],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: None,
        },
        BodyObserveOptions::geometric(),
    )
    .unwrap();
    let exp2 = hp_observe_direct(
        &obs2,
        &id_orient,
        [0.0; 3],
        [0.0; 3],
        [x1, y2, 0.0],
        [0.0; 3],
        None,
        BodyObserveOptions::geometric(),
    );
    assert_observe_matches_hp("case2_subnormal_offset_au", &got2, &exp2, 1.0e-12, 1.0e-12);

    // 3. Light-time underflow in AU/day dropping Lorentz stellar aberration and retardation.
    let s3: f64 = 4.0e-300;
    let ell3 = BodyEllipsoid::sphere(s3).unwrap();
    let obs3 = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [s3, s3, 0.0]).unwrap(),
        ell3,
    )
    .unwrap();
    let tgt3 = [s3, s3 + 2.0e-315, 0.0];
    let vel3 = [1.0e5, 0.0, 0.0];
    for (label, opts, tgt_vel) in [
        ("case3_default", BodyObserveOptions::default(), [0.0; 3]),
        (
            "case3_aberration_only",
            BodyObserveOptions::default().with_light_time(false),
            [0.0; 3],
        ),
        (
            "case3_moving_target",
            BodyObserveOptions::default(),
            [0.0, 0.0, 1.0e5],
        ),
    ] {
        let got = observe_from_body_surface(
            &obs3,
            &id_orient,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: [0.0; 3],
                observer_body_velocity_km_s: vel3,
                target_position_km: tgt3,
                target_velocity_km_s: tgt_vel,
                sun_position_km: None,
            },
            opts,
        )
        .unwrap();
        let expected =
            hp_observe_direct(&obs3, &id_orient, [0.0; 3], vel3, tgt3, tgt_vel, None, opts);
        assert_observe_matches_hp(label, &got, &expected, 1.0e-12, 1.0e-12);
        if opts.light_time {
            assert!(got.light_time_s > 0.0, "{label}: light_time_s underflowed");
        }
    }

    // 4. Factor-of-2 separation with normal offset_au but subnormal light_time_days / ab_days.
    let obs4 = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [4.0e-300, 0.0, 0.0]).unwrap(),
        ell3,
    )
    .unwrap();
    for (label, opts) in [
        ("case4_astrometric", BodyObserveOptions::astrometric()),
        ("case4_default", BodyObserveOptions::default()),
        (
            "case4_aberration_only",
            BodyObserveOptions::default().with_light_time(false),
        ),
    ] {
        let got = observe_from_body_surface(
            &obs4,
            &id_orient,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: [0.0; 3],
                observer_body_velocity_km_s: [1.0e5, 0.0, 0.0],
                target_position_km: [8.0e-300, 0.0, 0.0],
                target_velocity_km_s: [0.0; 3],
                sun_position_km: None,
            },
            opts,
        )
        .unwrap();
        let expected = hp_observe_direct(
            &obs4,
            &id_orient,
            [0.0; 3],
            [1.0e5, 0.0, 0.0],
            [8.0e-300, 0.0, 0.0],
            [0.0; 3],
            None,
            opts,
        );
        assert_observe_matches_hp(label, &got, &expected, 1.0e-12, 1.0e-12);
    }

    // 5. Normal light_time_days where denom_cos + f64::MIN_POSITIVE perturbs cos_angle.
    let s5: f64 = 6.0e-298;
    let obs5 = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [s5, 0.0, 0.0]).unwrap(),
        BodyEllipsoid::sphere(s5).unwrap(),
    )
    .unwrap();
    let got5 = observe_from_body_surface(
        &obs5,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0; 3],
            observer_body_velocity_km_s: [17.3, 0.0, 0.0],
            target_position_km: [2.0 * s5, s5, 0.0],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: None,
        },
        BodyObserveOptions::default(),
    )
    .unwrap();
    let exp5 = hp_observe_direct(
        &obs5,
        &id_orient,
        [0.0; 3],
        [17.3, 0.0, 0.0],
        [2.0 * s5, s5, 0.0],
        [0.0; 3],
        None,
        BodyObserveOptions::default(),
    );
    assert_observe_matches_hp(
        "case5_aberration_denom_guard",
        &got5,
        &exp5,
        1.0e-12,
        1.0e-12,
    );

    // 6. Subnormal obs_wrt_sun in solar deflection with normal inputs.
    let got6 = observe_from_body_surface(
        &obs1,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0; 3],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [base, 2.0 * base, 0.0],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: Some([x1, 0.0, 0.0]),
        },
        BodyObserveOptions::default()
            .with_light_time(false)
            .with_aberration(false),
    )
    .unwrap();
    let exp6 = hp_observe_direct(
        &obs1,
        &id_orient,
        [0.0; 3],
        [0.0; 3],
        [base, 2.0 * base, 0.0],
        [0.0; 3],
        Some([x1, 0.0, 0.0]),
        BodyObserveOptions::default()
            .with_light_time(false)
            .with_aberration(false),
    );
    assert_observe_matches_hp(
        "case6_subnormal_obs_wrt_sun",
        &got6,
        &exp6,
        1.0e-12,
        1.0e-12,
    );

    // 7. Short-range relativistic moving target (light_time < 1e-12 days).
    let moon_ell = BodyEllipsoid::from_iau_body(IauBody::Moon);
    let moon_obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(IauBody::Moon.frame(), [1737.4, 0.0, 0.0]).unwrap(),
        moon_ell,
    )
    .unwrap();
    let mut moon_id = iau_orientation(IauBody::Moon, 0.0).unwrap();
    moon_id.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    moon_id.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];
    let got7 = observe_from_body_surface(
        &moon_obs,
        &moon_id,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0; 3],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [1737.401, 0.0, 0.0],
            target_velocity_km_s: [0.0, 1.0e5, 0.0],
            sun_position_km: None,
        },
        BodyObserveOptions::astrometric(),
    )
    .unwrap();
    let exp7 = hp_observe_direct(
        &moon_obs,
        &moon_id,
        [0.0; 3],
        [0.0; 3],
        [1737.401, 0.0, 0.0],
        [0.0, 1.0e5, 0.0],
        None,
        BodyObserveOptions::astrometric(),
    );
    assert_observe_matches_hp("case7_short_range_moving", &got7, &exp7, 1.0e-12, 1.0e-12);

    // 8. Tiny site radius with target at host body center (large body_pos cancels target).
    let tiny_obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [1.0e-20, 0.0, 0.0]).unwrap(),
        BodyEllipsoid::sphere(1.0e-20).unwrap(),
    )
    .unwrap();
    let got8 = observe_from_body_surface(
        &tiny_obs,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [1.5e8, 0.0, 0.0],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [1.5e8, 0.0, 0.0],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: None,
        },
        BodyObserveOptions::geometric(),
    )
    .unwrap();
    let exp8 = hp_observe_direct(
        &tiny_obs,
        &id_orient,
        [1.5e8, 0.0, 0.0],
        [0.0; 3],
        [1.5e8, 0.0, 0.0],
        [0.0; 3],
        None,
        BodyObserveOptions::geometric(),
    );
    assert_observe_matches_hp("case8_body_target_cancel", &got8, &exp8, 1.0e-12, 1.0e-12);

    // 9. Tiny site radius with target offset transversely from host body center at 1 AU.
    let tiny_obs9 = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [1.0e-12, 0.0, 0.0]).unwrap(),
        BodyEllipsoid::sphere(1.0e-12).unwrap(),
    )
    .unwrap();
    let got9 = observe_from_body_surface(
        &tiny_obs9,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [1.5e8, 0.0, 0.0],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [1.5e8, 1.0e-12, 0.0],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: None,
        },
        BodyObserveOptions::geometric(),
    )
    .unwrap();
    let exp9 = hp_observe_direct(
        &tiny_obs9,
        &id_orient,
        [1.5e8, 0.0, 0.0],
        [0.0; 3],
        [1.5e8, 1.0e-12, 0.0],
        [0.0; 3],
        None,
        BodyObserveOptions::geometric(),
    );
    assert_observe_matches_hp(
        "case9_body_target_transverse",
        &got9,
        &exp9,
        1.0e-12,
        1.0e-12,
    );

    // 10. Strong-field tiny-scale deflection where p << e would cancel in naive pq*e_hat - ep*q_hat.
    let s10: f64 = 1.0e-92;
    let x10 = f64::from_bits(s10.to_bits() + 1);
    let obs10 = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [s10, 0.0, 0.0]).unwrap(),
        BodyEllipsoid::sphere(s10).unwrap(),
    )
    .unwrap();
    let got10 = observe_from_body_surface(
        &obs10,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0; 3],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [x10, 0.0, 0.0],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: Some([0.0, 2.0 * s10, 0.0]),
        },
        BodyObserveOptions::default(),
    )
    .unwrap();
    let exp10 = hp_observe_direct(
        &obs10,
        &id_orient,
        [0.0; 3],
        [0.0; 3],
        [x10, 0.0, 0.0],
        [0.0; 3],
        Some([0.0, 2.0 * s10, 0.0]),
        BodyObserveOptions::default(),
    );
    assert_observe_matches_hp("case10_deflection_p_ll_e", &got10, &exp10, 1.0e-12, 1.0e-12);
}

#[test]
fn observe_from_body_surface_rejects_non_finite_orientation_matrices() {
    let moon_frame = IauBody::Moon.frame();
    let moon_ell = BodyEllipsoid::from_iau_body(IauBody::Moon);
    let moon_obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(moon_frame, [1737.4, 0.0, 0.0]).unwrap(),
        moon_ell,
    )
    .unwrap();
    let base_orient = iau_orientation(IauBody::Moon, 755_000_000.5).unwrap();

    // 1. Non-finite rotation_rate_icrf_to_fixed on the scaled path with geometric/astrometric/default.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad_rate = base_orient;
        bad_rate.rotation_rate_icrf_to_fixed = [[bad; 3]; 3];
        for opts in [
            BodyObserveOptions::geometric(),
            BodyObserveOptions::astrometric(),
            BodyObserveOptions::default(),
        ] {
            let res = observe_from_body_surface(
                &moon_obs,
                &bad_rate,
                BodyTarget::DirectBarycentricStates {
                    observer_body_position_km: [0.0; 3],
                    observer_body_velocity_km_s: [1.0e-305, 0.0, 0.0],
                    target_position_km: [10_000.0, 0.0, 0.0],
                    target_velocity_km_s: [0.0; 3],
                    sun_position_km: None,
                },
                opts,
            );
            assert!(
                matches!(res, Err(BodyObserveError::NonFinite)),
                "expected NonFinite for bad rate {bad} opts {opts:?}, got {res:?}"
            );
        }

        // Non-finite et_tdb_s.
        let mut bad_et = base_orient;
        bad_et.et_tdb_s = bad;
        assert!(matches!(
            observe_from_body_surface(
                &moon_obs,
                &bad_et,
                BodyTarget::DirectBarycentricStates {
                    observer_body_position_km: [0.0; 3],
                    observer_body_velocity_km_s: [0.0; 3],
                    target_position_km: [10_000.0, 0.0, 0.0],
                    target_velocity_km_s: [0.0; 3],
                    sun_position_km: None,
                },
                BodyObserveOptions::geometric(),
            ),
            Err(BodyObserveError::NonFinite)
        ));
    }

    // 2. Non-finite entries in unused columns of rotation / rotation_rate on the scaled path
    //    where a zero vector component previously masked NaN/Inf via ScaledF64::mul.
    let tiny_ell = BodyEllipsoid::sphere(1.0e-305).unwrap();
    let tiny_obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(moon_frame, [0.0, 1.0e-305, 0.0]).unwrap(),
        tiny_ell,
    )
    .unwrap();
    let mut bad_both = base_orient;
    bad_both.rotation_icrf_to_fixed = [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    bad_both.rotation_rate_icrf_to_fixed =
        [[f64::INFINITY, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    for opts in [
        BodyObserveOptions::geometric(),
        BodyObserveOptions::astrometric(),
        BodyObserveOptions::default(),
    ] {
        let res = observe_from_body_surface(
            &tiny_obs,
            &bad_both,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: [0.0; 3],
                observer_body_velocity_km_s: [0.0; 3],
                target_position_km: [0.0, 2.0e-305, 0.0],
                target_velocity_km_s: [0.0; 3],
                sun_position_km: None,
            },
            opts,
        );
        assert!(
            matches!(res, Err(BodyObserveError::NonFinite)),
            "expected NonFinite for masked NaN/Inf orientation, got {res:?}"
        );
    }

    // 3. Non-finite rotation or rate on BodyTarget::Spk is rejected consistently.
    let spk = Spk::from_bytes(DE440S_EXCERPT).unwrap();
    let mut bad_rot = base_orient;
    bad_rot.rotation_icrf_to_fixed[2][1] = f64::NAN;
    assert!(matches!(
        observe_from_body_surface(
            &moon_obs,
            &bad_rot,
            BodyTarget::Spk {
                kernel: &spk,
                naif_id: 10,
            },
            BodyObserveOptions::default(),
        ),
        Err(BodyObserveError::NonFinite)
    ));
    let mut bad_rate_spk = base_orient;
    bad_rate_spk.rotation_rate_icrf_to_fixed[0][2] = f64::INFINITY;
    assert!(matches!(
        observe_from_body_surface(
            &moon_obs,
            &bad_rate_spk,
            BodyTarget::Spk {
                kernel: &spk,
                naif_id: 10,
            },
            BodyObserveOptions::geometric(),
        ),
        Err(BodyObserveError::NonFinite)
    ));

    // 4. Mutated non-finite observer fields are rejected on the scaled path as well.
    let mut bad_obs_pos = tiny_obs;
    bad_obs_pos.position_km = [f64::NAN, 1.0e-305, 0.0];
    assert!(matches!(
        observe_from_body_surface(
            &bad_obs_pos,
            &base_orient,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: [0.0; 3],
                observer_body_velocity_km_s: [0.0; 3],
                target_position_km: [0.0, 2.0e-305, 0.0],
                target_velocity_km_s: [0.0; 3],
                sun_position_km: None,
            },
            BodyObserveOptions::geometric(),
        ),
        Err(BodyObserveError::BodyFrame(BodyFrameError::InvalidInput {
            field: "position_km",
            ..
        }))
    ));
}

#[test]
fn observe_from_body_surface_enforces_half_light_speed_limit_and_subluminal_target_light_time() {
    let frame = IauBody::Mars.frame();
    let ell = BodyEllipsoid::sphere(1_000.0).unwrap();
    let observer = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [1_000.0, 0.0, 0.0]).unwrap(),
        ell,
    )
    .unwrap();
    let mut id_orient = iau_orientation(IauBody::Mars, 755_000_000.5).unwrap();
    id_orient.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    id_orient.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];

    let spk = Spk::from_bytes(DE440S_EXCERPT).unwrap();
    let mut spk_pool = SpkKernels::new();
    spk_pool.push(spk.clone());
    let et_spk = 755_000_000.5;
    let moon_ssb = spk.spk_state_in_frame(301, 0, et_spk, 1).unwrap();
    let moon_obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(IauBody::Moon.frame(), [1.0, 1.0, 0.0]).unwrap(),
        BodyEllipsoid::from_iau_body(IauBody::Moon),
    )
    .unwrap();
    let mut moon_id = iau_orientation(IauBody::Moon, et_spk).unwrap();
    moon_id.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    moon_id.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];
    let make_moon_orient = |desired_vel: [f64; 3]| -> BodyOrientation {
        let mut o = moon_id;
        o.rotation_rate_icrf_to_fixed = [
            [
                -moon_ssb.velocity_km_s[0],
                -moon_ssb.velocity_km_s[1],
                -moon_ssb.velocity_km_s[2],
            ],
            desired_vel,
            [0.0; 3],
        ];
        o
    };

    let c_half = C_HALF_KM_S_REF;
    let c_half_down_1 = f64::from_bits(c_half.to_bits() - 1);
    let c_half_up_1 = f64::from_bits(c_half.to_bits() + 1);
    let diag2_sub: [f64; 3] = [211_985.28, 211_985.280_000_766_45, 0.0];
    let diag2_sup: [f64; 3] = [
        211_985.28,
        f64::from_bits(211_985.280_000_766_45_f64.to_bits() + 1),
        0.0,
    ];
    let diag2_half_sub: [f64; 3] = [diag2_sub[0] * 0.5, diag2_sub[1] * 0.5, 0.0];
    let diag2_half_sup: [f64; 3] = [
        diag2_half_sub[0],
        f64::from_bits(diag2_half_sub[1].to_bits() + 1),
        0.0,
    ];
    let diag3_half_sub: [f64; 3] = [173_085.256_327_319_54_f64 * 0.5; 3];
    let diag3_half_sup: [f64; 3] = [f64::from_bits(diag3_half_sub[0].to_bits() + 1); 3];

    let check_opts = [
        BodyObserveOptions::geometric(),
        BodyObserveOptions::astrometric(),
        BodyObserveOptions::default()
            .with_light_time(false)
            .with_deflection(false),
        BodyObserveOptions::default(),
    ];

    // 1. One ULP below c / 2 (exact 4 |v|^2 < c^2) succeeds on all four paths
    //    and matches the independent 128-bit Lorentz-boost oracle.
    let bary_tgt = [
        moon_ssb.position_km[0] + 1_001.0,
        moon_ssb.position_km[1] + 501.0,
        moon_ssb.position_km[2] + 250.0,
    ];
    for (label, vel) in [
        ("axis_half_minus_1ulp", [c_half_down_1, 0.0, 0.0]),
        ("diag2_half_minus_1ulp", diag2_half_sub),
        ("diag3_half_minus_1ulp", diag3_half_sub),
    ] {
        let m_orient = make_moon_orient(vel);
        for opts in check_opts {
            let got_dir = observe_from_body_surface(
                &observer,
                &id_orient,
                BodyTarget::DirectBarycentricStates {
                    observer_body_position_km: [149_597_870.7, 0.0, 0.0],
                    observer_body_velocity_km_s: vel,
                    target_position_km: [149_597_870.7 + 2_000.0, 1_000.0, 500.0],
                    target_velocity_km_s: [0.0; 3],
                    sun_position_km: Some([0.0; 3]),
                },
                opts,
            )
            .unwrap_or_else(|e| panic!("direct {label} {opts:?} must succeed below c/2: {e}"));
            let exp_dir = hp_observe_direct(
                &observer,
                &id_orient,
                [149_597_870.7, 0.0, 0.0],
                vel,
                [149_597_870.7 + 2_000.0, 1_000.0, 500.0],
                [0.0; 3],
                Some([0.0; 3]),
                opts,
            );
            assert_observe_matches_hp(
                &format!("direct_{label}"),
                &got_dir,
                &exp_dir,
                1.0e-12,
                1.0e-12,
            );

            let got_bary = observe_from_body_surface(
                &moon_obs,
                &m_orient,
                BodyTarget::BarycentricState {
                    kernel: &spk,
                    position_km: bary_tgt,
                    velocity_km_s: [0.0; 3],
                },
                opts,
            )
            .unwrap_or_else(|e| panic!("bary {label} {opts:?} must succeed below c/2: {e}"));
            let exp_bary =
                hp_observe_barycentric(&moon_obs, &m_orient, &spk, bary_tgt, [0.0; 3], opts);
            assert_observe_matches_hp(
                &format!("bary_{label}"),
                &got_bary,
                &exp_bary,
                1.0e-12,
                1.0e-12,
            );

            let got_spk = observe_from_body_surface(
                &moon_obs,
                &m_orient,
                BodyTarget::Spk {
                    kernel: &spk,
                    naif_id: 4,
                },
                opts,
            )
            .unwrap_or_else(|e| panic!("spk {label} {opts:?} must succeed below c/2: {e}"));
            let got_pool = observe_from_body_surface(
                &moon_obs,
                &m_orient,
                BodyTarget::SpkKernels {
                    kernels: &spk_pool,
                    naif_id: 4,
                },
                opts,
            )
            .unwrap();
            assert_eq!(got_spk, got_pool);
            let exp_spk = hp_observe_spk(&moon_obs, &m_orient, &spk, 4, opts);
            assert_observe_matches_hp(&format!("spk_{label}"), &got_spk, &exp_spk, 1.0e-9, 1.0e-11);
        }
    }

    // 2. Exact c / 2 and 1 ULP above c / 2 (axis, 2D diagonal, 3D diagonal, and
    //    composed v_body + (dR/dt)^T * r_site) are refused with
    //    Err(BodyObserveError::ObserverSpeedExceedsLimit) on every path and every option set.
    let assert_limit_refusal = |label: &str,
                                res: Result<BodySurfaceObservation, BodyObserveError>,
                                min_spd: f64| match res {
        Err(BodyObserveError::ObserverSpeedExceedsLimit {
            speed_km_s,
            limit_km_s,
        }) => {
            assert_eq!(limit_km_s, c_half, "{label}: limit_km_s mismatch");
            assert!(
                !speed_km_s.is_nan() && speed_km_s >= min_spd,
                "{label}: speed_km_s={speed_km_s} < {min_spd}"
            );
        }
        other => panic!("{label}: expected ObserverSpeedExceedsLimit, got {other:?}"),
    };

    for (label, vel, min_spd) in [
        ("axis_exact_half", [c_half, 0.0, 0.0], c_half),
        ("axis_exact_half_neg", [-c_half, 0.0, 0.0], c_half),
        ("axis_half_plus_1ulp", [c_half_up_1, 0.0, 0.0], c_half_up_1),
        ("diag2_half_plus_1ulp", diag2_half_sup, c_half),
        ("diag3_half_plus_1ulp", diag3_half_sup, c_half),
        ("exact_c", [C_KM_S_REF, 0.0, 0.0], C_KM_S_REF),
        ("overflow_norm", [f64::MAX, f64::MAX, 0.0], f64::MAX),
    ] {
        let m_orient = make_moon_orient(vel);
        for opts in check_opts {
            assert_limit_refusal(
                &format!("direct {label} {opts:?}"),
                observe_from_body_surface(
                    &observer,
                    &id_orient,
                    BodyTarget::DirectBarycentricStates {
                        observer_body_position_km: [149_597_870.7, 0.0, 0.0],
                        observer_body_velocity_km_s: vel,
                        target_position_km: [149_597_870.7 + 2_000.0, 0.0, 0.0],
                        target_velocity_km_s: [0.0; 3],
                        sun_position_km: Some([0.0; 3]),
                    },
                    opts,
                ),
                min_spd,
            );
            assert_limit_refusal(
                &format!("bary {label} {opts:?}"),
                observe_from_body_surface(
                    &moon_obs,
                    &m_orient,
                    BodyTarget::BarycentricState {
                        kernel: &spk,
                        position_km: bary_tgt,
                        velocity_km_s: [0.0; 3],
                    },
                    opts,
                ),
                min_spd,
            );
            assert_limit_refusal(
                &format!("spk {label} {opts:?}"),
                observe_from_body_surface(
                    &moon_obs,
                    &m_orient,
                    BodyTarget::Spk {
                        kernel: &spk,
                        naif_id: 4,
                    },
                    opts,
                ),
                min_spd,
            );
            assert_limit_refusal(
                &format!("spk_pool {label} {opts:?}"),
                observe_from_body_surface(
                    &moon_obs,
                    &m_orient,
                    BodyTarget::SpkKernels {
                        kernels: &spk_pool,
                        naif_id: 4,
                    },
                    opts,
                ),
                min_spd,
            );
        }
    }

    // Composed observer velocity v_body + (dR/dt)^T * r_site straddling c / 2 by 1 ULP.
    let v_body_split = [100_000.0, 0.0, 0.0];
    let site_unit_obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [1.0, 0.0, 0.0]).unwrap(),
        BodyEllipsoid::sphere(1.0).unwrap(),
    )
    .unwrap();
    let rem_exact = c_half - v_body_split[0];
    let rem_down_1 = f64::from_bits(rem_exact.to_bits() - 1);
    let rem_up_1 = f64::from_bits(rem_exact.to_bits() + 1);
    let mut comp_below = id_orient;
    comp_below.rotation_rate_icrf_to_fixed[0][0] = rem_down_1;
    let mut comp_at = id_orient;
    comp_at.rotation_rate_icrf_to_fixed[0][0] = rem_exact;
    let mut comp_above = id_orient;
    comp_above.rotation_rate_icrf_to_fixed[0][0] = rem_up_1;

    observe_from_body_surface(
        &site_unit_obs,
        &comp_below,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0; 3],
            observer_body_velocity_km_s: v_body_split,
            target_position_km: [1_000.0, 500.0, 0.0],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: None,
        },
        BodyObserveOptions::default(),
    )
    .expect("composed speed 1 ULP below c / 2 must succeed");
    assert_limit_refusal(
        "composed_exact_half",
        observe_from_body_surface(
            &site_unit_obs,
            &comp_at,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: [0.0; 3],
                observer_body_velocity_km_s: v_body_split,
                target_position_km: [1_000.0, 500.0, 0.0],
                target_velocity_km_s: [0.0; 3],
                sun_position_km: None,
            },
            BodyObserveOptions::geometric(),
        ),
        c_half,
    );
    assert_limit_refusal(
        "composed_above_half",
        observe_from_body_surface(
            &site_unit_obs,
            &comp_above,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: [0.0; 3],
                observer_body_velocity_km_s: v_body_split,
                target_position_km: [1_000.0, 500.0, 0.0],
                target_velocity_km_s: [0.0; 3],
                sun_position_km: None,
            },
            BodyObserveOptions::geometric(),
        ),
        c_half,
    );

    // 3. Constant-velocity approaching target light time near c (observer in domain)
    //    and uniform Err(NonFinite) for target speed >= c.
    let lt_only = BodyObserveOptions::astrometric();
    let v_axis_1ulp = [f64::from_bits(C_KM_S_REF.to_bits() - 1), 0.0, 0.0];
    let got_lt_d2 = observe_from_body_surface(
        &observer,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0; 3],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [0.0, -1_000.0, 0.0],
            target_velocity_km_s: diag2_sub,
            sun_position_km: None,
        },
        lt_only,
    )
    .unwrap();
    let exp_lt_d2 = hp_observe_direct(
        &observer,
        &id_orient,
        [0.0; 3],
        [0.0; 3],
        [0.0, -1_000.0, 0.0],
        diag2_sub,
        None,
        lt_only,
    );
    assert_observe_matches_hp("lt_diag2", &got_lt_d2, &exp_lt_d2, 1.0e-13, 1.0e-13);

    let got_lt_axis = observe_from_body_surface(
        &observer,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0; 3],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [0.0, 0.0, 0.0],
            target_velocity_km_s: v_axis_1ulp,
            sun_position_km: None,
        },
        lt_only,
    )
    .unwrap();
    let exp_lt_axis = hp_observe_direct(
        &observer,
        &id_orient,
        [0.0; 3],
        [0.0; 3],
        [0.0, 0.0, 0.0],
        v_axis_1ulp,
        None,
        lt_only,
    );
    assert_observe_matches_hp("lt_axis_1ulp", &got_lt_axis, &exp_lt_axis, 1.0e-13, 1.0e-13);

    let bary_lt_sub = observe_from_body_surface(
        &moon_obs,
        &moon_id,
        BodyTarget::BarycentricState {
            kernel: &spk,
            position_km: [
                moon_ssb.position_km[0] + 1.0 - 1_000.0,
                moon_ssb.position_km[1] + 1.0 - 1_000.0,
                moon_ssb.position_km[2],
            ],
            velocity_km_s: diag2_sub,
        },
        lt_only,
    )
    .unwrap();
    let exp_bary_lt_sub = hp_observe_barycentric(
        &moon_obs,
        &moon_id,
        &spk,
        [
            moon_ssb.position_km[0] + 1.0 - 1_000.0,
            moon_ssb.position_km[1] + 1.0 - 1_000.0,
            moon_ssb.position_km[2],
        ],
        diag2_sub,
        lt_only,
    );
    assert_observe_matches_hp(
        "bary_lt_diag2_sub",
        &bary_lt_sub,
        &exp_bary_lt_sub,
        1.0e-13,
        1.0e-13,
    );

    for bad_tgt_v in [
        [C_KM_S_REF, 0.0, 0.0],
        [-C_KM_S_REF, 0.0, 0.0],
        [2.0 * C_KM_S_REF, 0.0, 0.0],
        diag2_sup,
    ] {
        assert!(matches!(
            observe_from_body_surface(
                &observer,
                &id_orient,
                BodyTarget::DirectBarycentricStates {
                    observer_body_position_km: [0.0; 3],
                    observer_body_velocity_km_s: [0.0; 3],
                    target_position_km: [2_000.0, 0.0, 0.0],
                    target_velocity_km_s: bad_tgt_v,
                    sun_position_km: None,
                },
                lt_only,
            ),
            Err(BodyObserveError::NonFinite)
        ));
        assert!(matches!(
            observe_from_body_surface(
                &moon_obs,
                &moon_id,
                BodyTarget::BarycentricState {
                    kernel: &spk,
                    position_km: bary_tgt,
                    velocity_km_s: bad_tgt_v,
                },
                lt_only,
            ),
            Err(BodyObserveError::NonFinite)
        ));
    }
}

#[test]
fn observe_from_body_surface_aberration_preserves_length_and_stationary_target_invariance() {
    let frame = IauBody::Mars.frame();
    let ell = BodyEllipsoid::sphere(1_000.0).unwrap();
    let observer = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [1_000.0, 0.0, 0.0]).unwrap(),
        ell,
    )
    .unwrap();
    let mut id_orient = iau_orientation(IauBody::Mars, 755_000_000.5).unwrap();
    id_orient.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    id_orient.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];

    let norm3 = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let au_km = 149_597_870.7_f64;
    let r_sun_km = 696_340.0_f64;
    let c_km_s = C_KM_S_REF;
    let c_half_down_1 = f64::from_bits(C_HALF_KM_S_REF.to_bits() - 1);

    let with_lt = BodyObserveOptions::default();
    let no_lt = BodyObserveOptions::default().with_light_time(false);
    let def_only = BodyObserveOptions::geometric().with_deflection(true);

    // 1. Solar-limb grazing stationary star: light_time=true and light_time=false
    //    must agree on apparent_icrf_km, range_km, and look angles, and Lorentz
    //    aberration must preserve |apparent_icrf_km| == |deflected_icrf_km|.
    let obs_body_1au = [au_km - 1_000.0, 0.0, 0.0];
    let limb_tgt = [-au_km, 2.0 * r_sun_km, 0.0];
    for (vlabel, obs_v) in [
        ("planetary", [0.0, 30.0, 0.0]),
        ("antiparallel_0.45c", [0.45 * c_km_s, 0.0, 0.0]),
        ("oblique_0.49c", [0.49 * c_km_s, 1.0e-3 * c_km_s, 0.0]),
        ("half_minus_1ulp", [c_half_down_1, 0.0, 0.0]),
    ] {
        let obs_lt = observe_from_body_surface(
            &observer,
            &id_orient,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: obs_body_1au,
                observer_body_velocity_km_s: obs_v,
                target_position_km: limb_tgt,
                target_velocity_km_s: [0.0; 3],
                sun_position_km: Some([0.0; 3]),
            },
            with_lt,
        )
        .unwrap();
        let obs_nolt = observe_from_body_surface(
            &observer,
            &id_orient,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: obs_body_1au,
                observer_body_velocity_km_s: obs_v,
                target_position_km: limb_tgt,
                target_velocity_km_s: [0.0; 3],
                sun_position_km: Some([0.0; 3]),
            },
            no_lt,
        )
        .unwrap();
        let obs_def = observe_from_body_surface(
            &observer,
            &id_orient,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: obs_body_1au,
                observer_body_velocity_km_s: obs_v,
                target_position_km: limb_tgt,
                target_velocity_km_s: [0.0; 3],
                sun_position_km: Some([0.0; 3]),
            },
            def_only,
        )
        .unwrap();
        let exp_lt = hp_observe_direct(
            &observer,
            &id_orient,
            obs_body_1au,
            obs_v,
            limb_tgt,
            [0.0; 3],
            Some([0.0; 3]),
            with_lt,
        );
        let exp_nolt = hp_observe_direct(
            &observer,
            &id_orient,
            obs_body_1au,
            obs_v,
            limb_tgt,
            [0.0; 3],
            Some([0.0; 3]),
            no_lt,
        );
        assert_observe_matches_hp(
            &format!("limb_{vlabel}_lt"),
            &obs_lt,
            &exp_lt,
            1.0e-12,
            1.0e-12,
        );
        assert_observe_matches_hp(
            &format!("limb_{vlabel}_nolt"),
            &obs_nolt,
            &exp_nolt,
            1.0e-12,
            1.0e-12,
        );
        // Stationary target invariance with vs without light time.
        for i in 0..3 {
            assert!(
                (obs_lt.apparent_icrf_km[i] - obs_nolt.apparent_icrf_km[i]).abs()
                    <= 1.0e-12 * obs_nolt.look_angle.range_km,
                "limb {vlabel}: apparent_icrf_km[{i}] mismatch with vs without light time"
            );
        }
        assert!(
            (obs_lt.look_angle.range_km - obs_nolt.look_angle.range_km).abs()
                <= 1.0e-12 * obs_nolt.look_angle.range_km,
            "limb {vlabel}: range mismatch with vs without light time"
        );
        assert!(
            (obs_lt.look_angle.elevation_rad - obs_nolt.look_angle.elevation_rad).abs() <= 1.0e-12,
            "limb {vlabel}: elevation mismatch with vs without light time"
        );
        // Lorentz aberration preserves the deflected vector length.
        let def_norm = norm3(obs_def.apparent_icrf_km);
        let app_norm = norm3(obs_lt.apparent_icrf_km);
        assert!(
            (app_norm - def_norm).abs() <= 1.0e-12 * def_norm,
            "limb {vlabel}: aberration changed length ({app_norm} vs {def_norm})"
        );
    }

    // 2. Strong deflection where |offset + delta| exceeds c * lt by > 1e-12:
    //    fast_path_agrees_with_exact routes to the wide path so light_time=true
    //    matches light_time=false with no range blowup and no discontinuity near c / 2.
    let strong_obs = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [3_000.0, 0.0, 0.0]).unwrap(),
        BodyEllipsoid::sphere(3_000.0).unwrap(),
    )
    .unwrap();
    let strong_tgt = [-10_000.0, 600.0, 0.0];
    for beta_frac in [0.1, 0.49, 0.499_999_9] {
        let obs_v = [beta_frac * c_km_s, 0.0, 0.0];
        let got_lt = observe_from_body_surface(
            &strong_obs,
            &id_orient,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: [0.0; 3],
                observer_body_velocity_km_s: obs_v,
                target_position_km: strong_tgt,
                target_velocity_km_s: [0.0; 3],
                sun_position_km: Some([0.0; 3]),
            },
            with_lt,
        )
        .unwrap();
        let got_nolt = observe_from_body_surface(
            &strong_obs,
            &id_orient,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: [0.0; 3],
                observer_body_velocity_km_s: obs_v,
                target_position_km: strong_tgt,
                target_velocity_km_s: [0.0; 3],
                sun_position_km: Some([0.0; 3]),
            },
            no_lt,
        )
        .unwrap();
        let exp = hp_observe_direct(
            &strong_obs,
            &id_orient,
            [0.0; 3],
            obs_v,
            strong_tgt,
            [0.0; 3],
            Some([0.0; 3]),
            with_lt,
        );
        assert_observe_matches_hp(
            &format!("strong_def_beta_{beta_frac}"),
            &got_lt,
            &exp,
            1.0e-12,
            1.0e-12,
        );
        assert!(
            (got_lt.look_angle.range_km - got_nolt.look_angle.range_km).abs()
                <= 1.0e-12 * got_nolt.look_angle.range_km,
            "strong_def beta={beta_frac}: range {} vs {}",
            got_lt.look_angle.range_km,
            got_nolt.look_angle.range_km
        );
        assert!(
            (got_lt.look_angle.elevation_rad - got_nolt.look_angle.elevation_rad).abs() <= 1.0e-12,
            "strong_def beta={beta_frac}: elevation {} vs {}",
            got_lt.look_angle.elevation_rad,
            got_nolt.look_angle.elevation_rad
        );
    }

    // 3. Stationary target without deflection: light_time=true and light_time=false
    //    produce identical apparent vectors and look angles on the fast path too.
    let no_def_lt = BodyObserveOptions::default().with_deflection(false);
    let no_def_nolt = no_def_lt.with_light_time(false);
    let a = observe_from_body_surface(
        &observer,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: obs_body_1au,
            observer_body_velocity_km_s: [0.0, 30.0, 0.0],
            target_position_km: [obs_body_1au[0] + 1.0e7, 2.0e7, 3.0e6],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: None,
        },
        no_def_lt,
    )
    .unwrap();
    let b = observe_from_body_surface(
        &observer,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: obs_body_1au,
            observer_body_velocity_km_s: [0.0, 30.0, 0.0],
            target_position_km: [obs_body_1au[0] + 1.0e7, 2.0e7, 3.0e6],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: None,
        },
        no_def_nolt,
    )
    .unwrap();
    assert_eq!(a.apparent_icrf_km, b.apparent_icrf_km);
    assert_eq!(a.look_angle, b.look_angle);
}

#[test]
fn observe_from_body_surface_guards_composed_observer_velocity_cancellation() {
    let frame = IauBody::Mars.frame();
    let mut id_orient = iau_orientation(IauBody::Mars, 755_000_000.5).unwrap();
    id_orient.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    id_orient.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];

    // 1. Skew-symmetric rigid-body rotation dR/dt = -[omega]_x with large radius
    //    where binary64 mtxv cancels 15 digits of omega x r = [-50_000, +25_000, +25_000] km/s.
    let r_big = [1.0e15, 1.0e15 + 0.125, 1.0e15 - 0.125];
    let obs_big = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, r_big).unwrap(),
        BodyEllipsoid::sphere(1.0e15).unwrap(),
    )
    .unwrap();
    let w = 2.0e5_f64;
    let mut skew_orient = id_orient;
    // R = I, dR/dt = -[omega]_x => (dR/dt)^T * r = [omega]_x * r = omega x r.
    skew_orient.rotation_rate_icrf_to_fixed = [[0.0, w, -w], [-w, 0.0, w], [w, -w, 0.0]];
    let tgt_big = [r_big[0] + 1.0e9, r_big[1] + 2.0e9, r_big[2] + 3.0e9];
    let got_skew = observe_from_body_surface(
        &obs_big,
        &skew_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0; 3],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: tgt_big,
            target_velocity_km_s: [0.0; 3],
            sun_position_km: None,
        },
        BodyObserveOptions::default(),
    )
    .unwrap();
    let exp_skew = hp_observe_direct(
        &obs_big,
        &skew_orient,
        [0.0; 3],
        [0.0; 3],
        tgt_big,
        [0.0; 3],
        None,
        BodyObserveOptions::default(),
    );
    assert_observe_matches_hp("skew_rdot_cancel", &got_skew, &exp_skew, 1.0e-12, 1.0e-12);

    // 2. Three-term cancellation inside (dR/dt)^T * r_site where binary64 mtxv
    //    collapses (1e22 + 140_000) - 1e22 to 0.0, across all four BodyTarget paths.
    let obs_cancel = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [1_000.0, 1_000.0, 1_000.0]).unwrap(),
        BodyEllipsoid::sphere(1_000.0).unwrap(),
    )
    .unwrap();
    let mut cancel_orient = id_orient;
    cancel_orient.rotation_rate_icrf_to_fixed =
        [[1.0e19, 0.0, 0.0], [140.0, 0.0, 0.0], [-1.0e19, 0.0, 0.0]];
    let tgt_cancel = [1_000.0, 1_000.0, 1_000.0 + 1.0e6];
    let got_dir = observe_from_body_surface(
        &obs_cancel,
        &cancel_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [0.0; 3],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: tgt_cancel,
            target_velocity_km_s: [0.0; 3],
            sun_position_km: None,
        },
        BodyObserveOptions::default(),
    )
    .unwrap();
    let exp_dir = hp_observe_direct(
        &obs_cancel,
        &cancel_orient,
        [0.0; 3],
        [0.0; 3],
        tgt_cancel,
        [0.0; 3],
        None,
        BodyObserveOptions::default(),
    );
    assert_observe_matches_hp(
        "direct_rdot_3term_cancel",
        &got_dir,
        &exp_dir,
        1.0e-12,
        1.0e-12,
    );

    let spk = Spk::from_bytes(DE440S_EXCERPT).unwrap();
    let mut spk_pool = SpkKernels::new();
    spk_pool.push(spk.clone());
    let et = 755_000_000.5;
    let moon_obs_cancel = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(IauBody::Moon.frame(), [1_000.0, 1_000.0, 1_000.0]).unwrap(),
        BodyEllipsoid::from_iau_body(IauBody::Moon),
    )
    .unwrap();
    let mut moon_cancel_orient = iau_orientation(IauBody::Moon, et).unwrap();
    moon_cancel_orient.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    moon_cancel_orient.rotation_rate_icrf_to_fixed =
        [[1.0e19, 0.0, 0.0], [140.0, 0.0, 0.0], [-1.0e19, 0.0, 0.0]];

    let got_spk = observe_from_body_surface(
        &moon_obs_cancel,
        &moon_cancel_orient,
        BodyTarget::Spk {
            kernel: &spk,
            naif_id: 4,
        },
        BodyObserveOptions::default(),
    )
    .unwrap();
    let got_pool = observe_from_body_surface(
        &moon_obs_cancel,
        &moon_cancel_orient,
        BodyTarget::SpkKernels {
            kernels: &spk_pool,
            naif_id: 4,
        },
        BodyObserveOptions::default(),
    )
    .unwrap();
    assert_eq!(got_spk, got_pool);
    let exp_spk = hp_observe_spk(
        &moon_obs_cancel,
        &moon_cancel_orient,
        &spk,
        4,
        BodyObserveOptions::default(),
    );
    assert_observe_matches_hp("spk_rdot_3term_cancel", &got_spk, &exp_spk, 1.0e-9, 1.0e-11);

    let moon_ssb = spk.spk_state_in_frame(301, 0, et, 1).unwrap();
    let bary_tgt = [
        moon_ssb.position_km[0] + 1_000.0,
        moon_ssb.position_km[1] + 1_000.0,
        moon_ssb.position_km[2] + 1_000.0 + 1.0e6,
    ];
    let got_bary = observe_from_body_surface(
        &moon_obs_cancel,
        &moon_cancel_orient,
        BodyTarget::BarycentricState {
            kernel: &spk,
            position_km: bary_tgt,
            velocity_km_s: [0.0; 3],
        },
        BodyObserveOptions::default(),
    )
    .unwrap();
    let exp_bary = hp_observe_barycentric(
        &moon_obs_cancel,
        &moon_cancel_orient,
        &spk,
        bary_tgt,
        [0.0; 3],
        BodyObserveOptions::default(),
    );
    assert_observe_matches_hp(
        "bary_rdot_3term_cancel",
        &got_bary,
        &exp_bary,
        1.0e-12,
        1.0e-12,
    );
}

#[test]
fn observe_from_body_surface_short_range_spk_and_body_center_cancellation() {
    let spk = Spk::from_bytes(DE440S_EXCERPT).unwrap();
    let mut spk_pool = SpkKernels::new();
    spk_pool.push(spk.clone());
    let et = 755_000_000.5;
    let moon_frame = IauBody::Moon.frame();
    let mut moon_id = iau_orientation(IauBody::Moon, et).unwrap();
    moon_id.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    moon_id.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];

    // 1. Short-range SPK targets (20 m and 25 m, light time < 1e-12 days):
    //    must iterate light time at least twice and preserve full accuracy
    //    through AU cancellation on both Spk and SpkKernels.
    for dist_km in [0.020_f64, 0.025_f64] {
        let short_obs = BodySurfaceObserver::from_body_fixed(
            BodyFixedPositionKm::new(moon_frame, [dist_km, 0.0, 0.0]).unwrap(),
            BodyEllipsoid::sphere(dist_km).unwrap(),
        )
        .unwrap();
        for opts in [
            BodyObserveOptions::astrometric(),
            BodyObserveOptions::default(),
        ] {
            let got_spk = observe_from_body_surface(
                &short_obs,
                &moon_id,
                BodyTarget::Spk {
                    kernel: &spk,
                    naif_id: 301,
                },
                opts,
            )
            .unwrap();
            let got_pool = observe_from_body_surface(
                &short_obs,
                &moon_id,
                BodyTarget::SpkKernels {
                    kernels: &spk_pool,
                    naif_id: 301,
                },
                opts,
            )
            .unwrap();
            assert_eq!(got_spk, got_pool);
            let exp_spk = hp_observe_spk(&short_obs, &moon_id, &spk, 301, opts);
            assert_observe_matches_hp(
                &format!("short_spk_{dist_km}km_{opts:?}"),
                &got_spk,
                &exp_spk,
                1.0e-12,
                1.0e-12,
            );
            // Must reflect non-zero light-time retardation of the moving Moon (not iter=0 t=et).
            assert!(
                (got_spk.astrometric_icrf_km[0] - (-dist_km)).abs() > 1.0e-7,
                "short SPK {dist_km} km dropped light-time retardation: {:?}",
                got_spk.astrometric_icrf_km
            );
            assert!(
                got_spk.look_angle.elevation_deg > -89.9995,
                "short SPK {dist_km} km dropped retarded look angle: {}",
                got_spk.look_angle.elevation_deg
            );
        }
    }

    // 2. Rover 20 m beside a lunar lander (realistic surface distance on the Moon
    //    at ~1 AU from SSB) on BarycentricState and DirectBarycentricStates.
    let moon_pck = BinaryPck::from_bytes(MOON_DE440_BPC).unwrap();
    let moon_ell = BodyEllipsoid::from_iau_body(IauBody::Moon);
    let moon_orient = moon_me_orientation_from_pck(&moon_pck, MoonFrameSeries::De440, et).unwrap();
    let lander_site =
        PlanetographicPosition::from_degrees(23.47315, 0.67416, 0.0, PositiveLongitudeSense::East)
            .unwrap();
    let lander = BodySurfaceObserver::from_planetographic(
        MoonFrameSeries::De440.me_frame(),
        moon_ell,
        lander_site,
    )
    .unwrap();
    let enu = lander.local_enu_basis().unwrap();
    let rover_rel_fixed = [
        0.012 * enu.east[0] + 0.016 * enu.north[0],
        0.012 * enu.east[1] + 0.016 * enu.north[1],
        0.012 * enu.east[2] + 0.016 * enu.north[2],
    ];
    let rover_fixed = BodyFixedPositionKm::new(
        MoonFrameSeries::De440.me_frame(),
        [
            lander.position_km[0] + rover_rel_fixed[0],
            lander.position_km[1] + rover_rel_fixed[1],
            lander.position_km[2] + rover_rel_fixed[2],
        ],
    )
    .unwrap();
    let rover_icrf = moon_orient
        .body_fixed_to_icrf_position(rover_fixed)
        .unwrap();
    let moon_ssb = spk.spk_state_in_frame(301, 0, et, 1).unwrap();
    let rover_ssb = [
        moon_ssb.position_km[0] + rover_icrf.position_km[0],
        moon_ssb.position_km[1] + rover_icrf.position_km[1],
        moon_ssb.position_km[2] + rover_icrf.position_km[2],
    ];
    for rover_vel in [
        moon_ssb.velocity_km_s,
        [
            moon_ssb.velocity_km_s[0] + 0.005,
            moon_ssb.velocity_km_s[1],
            moon_ssb.velocity_km_s[2],
        ],
    ] {
        let got_rover = observe_from_body_surface(
            &lander,
            &moon_orient,
            BodyTarget::BarycentricState {
                kernel: &spk,
                position_km: rover_ssb,
                velocity_km_s: rover_vel,
            },
            BodyObserveOptions::default(),
        )
        .unwrap();
        let exp_rover = hp_observe_barycentric(
            &lander,
            &moon_orient,
            &spk,
            rover_ssb,
            rover_vel,
            BodyObserveOptions::default(),
        );
        assert_observe_matches_hp("lunar_rover_20m", &got_rover, &exp_rover, 1.0e-12, 1.0e-12);
        assert!((got_rover.look_angle.range_km - 0.020).abs() < 1.0e-6);
    }

    // 3. Catastrophic AU cancellation when target == body_pos and site is ~1-2 ULPs of 1 AU:
    //    fast_path_agrees_with_exact rejects the cancelled AU offset and routes to WideFloat.
    let frame = IauBody::Mars.frame();
    let mut mars_id = iau_orientation(IauBody::Mars, et).unwrap();
    mars_id.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    mars_id.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];
    let tiny_site = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [5.0e-8, 1.0e-7, 0.0]).unwrap(),
        BodyEllipsoid::sphere(1.0e-7).unwrap(),
    )
    .unwrap();
    let got_cancel = observe_from_body_surface(
        &tiny_site,
        &mars_id,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [1.5e8, 0.0, 0.0],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [1.5e8, 0.0, 0.0],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: None,
        },
        BodyObserveOptions::astrometric(),
    )
    .unwrap();
    let exp_cancel = hp_observe_direct(
        &tiny_site,
        &mars_id,
        [1.5e8, 0.0, 0.0],
        [0.0; 3],
        [1.5e8, 0.0, 0.0],
        [0.0; 3],
        None,
        BodyObserveOptions::astrometric(),
    );
    assert_observe_matches_hp(
        "body_center_au_cancel",
        &got_cancel,
        &exp_cancel,
        1.0e-12,
        1.0e-12,
    );
    assert!((got_cancel.astrometric_icrf_km[0] - (-5.0e-8)).abs() < 1.0e-20);
    assert!((got_cancel.astrometric_icrf_km[1] - (-1.0e-7)).abs() < 1.0e-20);
    assert!((got_cancel.look_angle.elevation_deg - (-90.0)).abs() < 1.0e-12);

    // Same target == body_pos cancellation on BodyTarget::BarycentricState.
    let tiny_moon_site = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(moon_frame, [5.0e-8, 1.0e-7, 0.0]).unwrap(),
        BodyEllipsoid::sphere(1.0e-7).unwrap(),
    )
    .unwrap();
    let got_bary_cancel = observe_from_body_surface(
        &tiny_moon_site,
        &moon_id,
        BodyTarget::BarycentricState {
            kernel: &spk,
            position_km: moon_ssb.position_km,
            velocity_km_s: [0.0; 3],
        },
        BodyObserveOptions::astrometric(),
    )
    .unwrap();
    let exp_bary_cancel = hp_observe_barycentric(
        &tiny_moon_site,
        &moon_id,
        &spk,
        moon_ssb.position_km,
        [0.0; 3],
        BodyObserveOptions::astrometric(),
    );
    assert_observe_matches_hp(
        "bary_body_center_au_cancel",
        &got_bary_cancel,
        &exp_bary_cancel,
        1.0e-12,
        1.0e-12,
    );
}

#[test]
fn observe_from_body_surface_out_of_domain_inputs_stay_finite_and_never_panic() {
    let frame = IauBody::Mars.frame();
    let observer = BodySurfaceObserver::from_body_fixed(
        BodyFixedPositionKm::new(frame, [1_000.0, 0.0, 0.0]).unwrap(),
        BodyEllipsoid::sphere(1_000.0).unwrap(),
    )
    .unwrap();
    let mut id_orient = iau_orientation(IauBody::Mars, 755_000_000.5).unwrap();
    id_orient.rotation_icrf_to_fixed = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    id_orient.rotation_rate_icrf_to_fixed = [[0.0; 3]; 3];

    let assert_finite_if_ok =
        |label: &str, res: Result<BodySurfaceObservation, BodyObserveError>| {
            if let Ok(obs) = res {
                assert!(
                    obs.light_time_s.is_finite()
                        && obs.look_angle.range_km.is_finite()
                        && obs.look_angle.azimuth_rad.is_finite()
                        && obs.look_angle.elevation_rad.is_finite()
                        && obs.astrometric_icrf_km.iter().all(|x| x.is_finite())
                        && obs.apparent_icrf_km.iter().all(|x| x.is_finite())
                        && obs.apparent_body_fixed_km.iter().all(|x| x.is_finite()),
                    "{label}: non-finite field inside Ok({obs:?})"
                );
            }
        };

    // Observer at the center of the Sun (outside physical deflection domain).
    let at_sun = observe_from_body_surface(
        &observer,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [-1_000.0, 0.0, 0.0],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [1.0e6, 2.0e6, 0.0],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: Some([0.0; 3]),
        },
        BodyObserveOptions::default(),
    );
    assert_finite_if_ok("obs_at_sun", at_sun.clone());
    let at_sun_ok = at_sun.unwrap();
    assert_eq!(at_sun_ok.apparent_icrf_km, at_sun_ok.astrometric_icrf_km);

    // Target collinear directly behind the Sun (cutoff formula without physical meaning).
    let behind_sun = observe_from_body_surface(
        &observer,
        &id_orient,
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km: [149_597_870.7 - 1_000.0, 0.0, 0.0],
            observer_body_velocity_km_s: [0.0; 3],
            target_position_km: [-149_597_870.7, 0.0, 0.0],
            target_velocity_km_s: [0.0; 3],
            sun_position_km: Some([0.0; 3]),
        },
        BodyObserveOptions::default(),
    );
    assert_finite_if_ok("behind_sun_collinear", behind_sun);

    // Non-orthogonal singular and overflowing orientation matrices never panic or emit non-finite Ok.
    for (label, rot, rate) in [
        ("zero_rot", [[0.0; 3]; 3], [[0.0; 3]; 3]),
        ("huge_rot", [[f64::MAX; 3]; 3], [[0.0; 3]; 3]),
        (
            "huge_rate",
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[f64::MAX; 3]; 3],
        ),
    ] {
        let mut o = id_orient;
        o.rotation_icrf_to_fixed = rot;
        o.rotation_rate_icrf_to_fixed = rate;
        let res = observe_from_body_surface(
            &observer,
            &o,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: [0.0; 3],
                observer_body_velocity_km_s: [0.0; 3],
                target_position_km: [10_000.0, 0.0, 0.0],
                target_velocity_km_s: [0.0; 3],
                sun_position_km: None,
            },
            BodyObserveOptions::default(),
        );
        assert_finite_if_ok(label, res);
    }
}
