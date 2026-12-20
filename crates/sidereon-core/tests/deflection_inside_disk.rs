#![cfg(sidereon_repo_tests)]

use sidereon_core::astro::bodies::{observe, observe_spk_body, ObserveOptions, Target};
use sidereon_core::astro::constants::astro::{AU_KM, SOLAR_RADIUS_KM};
use sidereon_core::astro::constants::time::{J2000_JD, SECONDS_PER_DAY};
use sidereon_core::astro::frames::transforms::GeodeticStationKm;
use sidereon_core::astro::math::vec3::{add3, dot3, norm3, scale3, sub3};
use sidereon_core::astro::passes::UtcInstant;
use sidereon_core::astro::spk::Spk;

fn observe_kernel() -> Spk {
    Spk::from_bytes(include_bytes!("fixtures/bodies/observe_de.bsp")).expect("observe DE SPK")
}

fn greenwich() -> GeodeticStationKm {
    GeodeticStationKm {
        latitude_deg: 51.4779,
        longitude_deg: -0.0015,
        altitude_km: 0.046,
    }
}

fn sep_arcsec(ra1_deg: f64, dec1_deg: f64, ra2_deg: f64, dec2_deg: f64) -> f64 {
    let ra1 = ra1_deg.to_radians();
    let dec1 = dec1_deg.to_radians();
    let ra2 = ra2_deg.to_radians();
    let dec2 = dec2_deg.to_radians();
    let v1 = [
        libm::cos(dec1) * libm::cos(ra1),
        libm::cos(dec1) * libm::sin(ra1),
        libm::sin(dec1),
    ];
    let v2 = [
        libm::cos(dec2) * libm::cos(ra2),
        libm::cos(dec2) * libm::sin(ra2),
        libm::sin(dec2),
    ];
    libm::acos(dot3(v1, v2).clamp(-1.0, 1.0)).to_degrees() * 3600.0
}

struct SweepFrame {
    earth_km: [f64; 3],
    u: [f64; 3],
    perp: [f64; 3],
    dist_km: f64,
}

fn deflection_shift_for_angle(
    spk: &Spk,
    station: &GeodeticStationKm,
    time: UtcInstant,
    frame: &SweepFrame,
    angle_arcsec: f64,
) -> f64 {
    let theta = angle_arcsec.to_radians() / 3600.0;
    let offset = add3(
        scale3(frame.u, frame.dist_km * libm::cos(theta)),
        scale3(frame.perp, frame.dist_km * libm::sin(theta)),
    );
    let target_pos = add3(frame.earth_km, offset);

    let with_def = observe(
        station,
        time,
        Target::BarycentricState {
            kernel: spk,
            position_km: target_pos,
            velocity_km_s: [0.0; 3],
        },
        ObserveOptions::default(),
    )
    .expect("observation with deflection");

    let mut no_def_opts = ObserveOptions::default();
    no_def_opts.deflection = false;
    let without_def = observe(
        station,
        time,
        Target::BarycentricState {
            kernel: spk,
            position_km: target_pos,
            velocity_km_s: [0.0; 3],
        },
        no_def_opts,
    )
    .expect("observation without deflection");

    sep_arcsec(
        with_def.apparent_icrs.right_ascension_deg,
        with_def.apparent_icrs.declination_deg,
        without_def.apparent_icrs.right_ascension_deg,
        without_def.apparent_icrs.declination_deg,
    )
}

#[test]
fn observe_solar_deflection_inside_disk_is_bounded_and_continuous() {
    let spk = observe_kernel();
    let station = greenwich();
    let time = UtcInstant::from_utc(2024, 1, 1, 0, 0, 0, 0).unwrap();
    let ts = time.try_time_scales().unwrap();
    let et = (ts.jd_tdb - J2000_JD) * SECONDS_PER_DAY;
    let earth = spk.spk_state_in_frame(399, 0, et, 1).unwrap().position_km;
    let sun = spk.spk_state_in_frame(10, 0, et, 1).unwrap().position_km;

    // Account for the ~6378 km topocentric offset (~9 arcsec at 1 AU) by placing
    // the reference direction along the geocentric Sun vector and sweeping well
    // across the solar disk, and also check exact topocentric center via the
    // astrometric direction of the Sun from the station.
    let sun_obs = observe_spk_body(&station, time, &spk, 10).unwrap();
    let sun_ra = sun_obs.astrometric.right_ascension_deg.to_radians();
    let sun_dec = sun_obs.astrometric.declination_deg.to_radians();
    let u = [
        libm::cos(sun_dec) * libm::cos(sun_ra),
        libm::cos(sun_dec) * libm::sin(sun_ra),
        libm::sin(sun_dec),
    ];
    let up = if u[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let proj = dot3(up, u);
    let perp_raw = sub3(up, scale3(u, proj));
    let perp = scale3(perp_raw, 1.0 / norm3(perp_raw));
    let d_sun = norm3(sub3(sun, earth));
    let frame = SweepFrame {
        earth_km: earth,
        u,
        perp,
        dist_km: d_sun + AU_KM,
    };

    // Sweep deep inside the solar disk: ERFA eraLdsun/eraLd bounds deflection
    // below ~6 arcsec everywhere (previously up to 910 arcsec at 0.9225").
    for angle in [0.0, 0.5, 0.9224, 0.9225, 1.0, 2.0, 10.0, 100.0, 500.0] {
        let shift = deflection_shift_for_angle(&spk, &station, time, &frame, angle);
        assert!(
            shift < 6.5,
            "solar deflection at {angle}\" behind Sun should be < 6.5\", got {shift:.3}\""
        );
    }

    // Outside the solar limb (~976" at perihelion Jan 1), physical ~0.85"–0.9"
    // deflection at 1 AU behind the Sun is preserved.
    let limb_arcsec = libm::asin(SOLAR_RADIUS_KM / d_sun).to_degrees() * 3600.0;
    let just_outside = deflection_shift_for_angle(&spk, &station, time, &frame, limb_arcsec + 30.0);
    assert!(
        just_outside > 0.7 && just_outside < 1.1,
        "deflection just outside solar limb should be ~0.87\", got {just_outside:.4}\""
    );
}

#[test]
fn observing_the_sun_itself_has_zero_solar_self_deflection() {
    let spk = observe_kernel();
    let station = greenwich();
    let time = UtcInstant::from_utc(2024, 1, 1, 0, 0, 0, 0).unwrap();

    let with_def = observe_spk_body(&station, time, &spk, 10).unwrap();
    let mut opts = ObserveOptions::default();
    opts.deflection = false;
    let without_def = observe(
        &station,
        time,
        Target::Spk {
            kernel: &spk,
            naif_id: 10,
        },
        opts,
    )
    .unwrap();

    // Only terrestrial deflection (tiny, < 0.001") may differ between the two.
    let diff = sep_arcsec(
        with_def.apparent_icrs.right_ascension_deg,
        with_def.apparent_icrs.declination_deg,
        without_def.apparent_icrs.right_ascension_deg,
        without_def.apparent_icrs.declination_deg,
    );
    assert!(
        diff < 0.002,
        "Sun self-observation should not receive spurious solar deflection, diff={diff:.6}\""
    );
}
