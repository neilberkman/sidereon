#![no_main]

mod compute_common;

use arbitrary::Arbitrary;
use compute_common::*;
use libfuzzer_sys::fuzz_target;
use sidereon_core::astro::frames::{
    iau2006::Iau2006Rotation, EarthOrientationProvider, Iers2010EarthOrientationProvider,
    Iers2010EopSample, TerrestrialTimeOffset,
};
use sidereon_core::astro::{
    covariance::{self, Covariance6},
    frames::{nutation, precession, transforms},
    time::TimeScales,
};

#[derive(Debug, Arbitrary)]
struct Input {
    ts: [f64; 7],
    p: [f64; 3],
    v: [f64; 3],
    q: [f64; 3],
    mat3: [[f64; 3]; 3],
    mat6: [[f64; 6]; 6],
    stm6: [[f64; 6]; 6],
    diag6: [f64; 6],
    scalars: [f64; 8],
    compat: bool,
}

fn time_scales(raw: [f64; 7]) -> TimeScales {
    TimeScales {
        jd_whole: raw[0],
        ut1_fraction: raw[1],
        tt_fraction: raw[2],
        tdb_fraction: raw[3],
        jd_ut1: raw[4],
        jd_tt: raw[5],
        jd_tdb: raw[6],
        ut1_degraded: None,
    }
}

fuzz_target!(|data: &[u8]| {
    let Some(input) = fuzz_input::<Input>(data) else {
        return;
    };
    let ts = time_scales(input.ts);

    assert_ok_finite_or_err(
        "frames::nutation::skyfield_fundamental_arguments",
        nutation::skyfield_fundamental_arguments(input.scalars[0]),
    );
    assert_ok_finite_or_err(
        "frames::nutation::skyfield_iau2000a_radians",
        nutation::skyfield_iau2000a_radians(input.scalars[1]),
    );
    assert_ok_finite_or_err(
        "frames::nutation::skyfield_mean_obliquity_radians",
        nutation::skyfield_mean_obliquity_radians(input.scalars[2]),
    );
    assert_ok_finite_or_err(
        "frames::nutation::build_skyfield_nutation_matrix",
        nutation::build_skyfield_nutation_matrix(
            input.scalars[0],
            input.scalars[1],
            input.scalars[2],
        ),
    );
    assert_ok_finite_or_err(
        "frames::nutation::skyfield_equation_of_the_equinoxes_complimentary_terms",
        nutation::skyfield_equation_of_the_equinoxes_complimentary_terms(input.scalars[3]),
    );
    assert_ok_finite_or_err(
        "frames::precession::compute_skyfield_precession_matrix",
        precession::compute_skyfield_precession_matrix(input.scalars[4]),
    );
    assert_success(
        "frames::precession::build_icrs_to_j2000",
        precession::build_icrs_to_j2000(),
    );

    assert_ok_finite_or_err(
        "transforms::greenwich_mean_sidereal_time_radians",
        transforms::greenwich_mean_sidereal_time_radians(&ts),
    );
    assert_ok_finite_or_err(
        "transforms::greenwich_apparent_sidereal_time_radians",
        transforms::greenwich_apparent_sidereal_time_radians(&ts),
    );
    assert_ok_finite_or_err(
        "transforms::mat3_vec3_mul",
        transforms::mat3_vec3_mul(&input.mat3, &input.p),
    );
    let state = transforms::TemeStateKm {
        position_km: input.p,
        velocity_km_s: input.v,
    };
    assert_ok_finite_or_err(
        "transforms::teme_to_gcrs_compute",
        transforms::teme_to_gcrs_compute(&state, &ts, input.compat),
    );
    assert_ok_finite_or_err(
        "transforms::gcrs_to_itrs_matrix",
        transforms::gcrs_to_itrs_matrix(&ts),
    );
    assert_ok_finite_or_err(
        "transforms::mean_of_date_to_itrs_matrix",
        transforms::mean_of_date_to_itrs_matrix(&ts),
    );
    let to_mod = transforms::gcrs_to_mean_of_date_matrix(&ts);
    let to_gcrs = transforms::mean_of_date_to_gcrs_matrix(&ts);
    if let (Ok(to_mod), Ok(to_gcrs)) = (to_mod, to_gcrs) {
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(
                    to_gcrs[i][j].to_bits(),
                    to_mod[j][i].to_bits(),
                    "mean_of_date_to_gcrs_matrix is not the transpose"
                );
            }
        }
    }
    assert_ok_finite_or_err(
        "transforms::gcrs_to_mean_of_date_matrix",
        transforms::gcrs_to_mean_of_date_matrix(&ts),
    );
    assert_ok_finite_or_err(
        "transforms::mean_of_date_to_gcrs_matrix",
        transforms::mean_of_date_to_gcrs_matrix(&ts),
    );
    assert_ok_finite_or_err(
        "transforms::gcrs_to_itrs_compute",
        transforms::gcrs_to_itrs_compute(input.p[0], input.p[1], input.p[2], &ts, input.compat),
    );
    assert_ok_finite_or_err(
        "transforms::itrs_to_gcrs_matrix",
        transforms::itrs_to_gcrs_matrix(&ts),
    );
    assert_ok_finite_or_err(
        "transforms::itrs_to_gcrs_compute",
        transforms::itrs_to_gcrs_compute(input.p[0], input.p[1], input.p[2], &ts),
    );
    assert_ok_finite_or_err(
        "transforms::itrs_to_geodetic_compute",
        transforms::itrs_to_geodetic_compute(input.p[0], input.p[1], input.p[2]),
    );
    assert_ok_finite_or_err(
        "transforms::geodetic_from_ecef_proj",
        transforms::geodetic_from_ecef_proj(input.p[0], input.p[1], input.p[2]),
    );
    assert_ok_finite_or_err(
        "transforms::geodetic_to_itrs",
        transforms::geodetic_to_itrs(input.scalars[5], input.scalars[6], input.scalars[7]),
    );
    let station = transforms::GeodeticStationKm {
        latitude_deg: input.scalars[5],
        longitude_deg: input.scalars[6],
        altitude_km: input.scalars[7],
    };
    for station in [
        &station,
        &transforms::GeodeticStationKm {
            latitude_deg: input.scalars[5] % 90.0,
            longitude_deg: input.scalars[6] % 180.0,
            altitude_km: input.scalars[7] % 100.0,
        },
    ] {
        if let Ok((az, el, range)) = transforms::itrs_to_topocentric_skyfield(input.q, station) {
            assert!((0.0..=360.0).contains(&az));
            assert!((-90.0..=90.0).contains(&el));
            assert!(range.is_finite() && range >= 0.0);
        }
    }
    let mjd = 36_934 + (input.scalars[0].to_bits() % 35_000) as i32;
    let eop = |mjd_utc, values: &[f64]| Iers2010EopSample {
        mjd_utc,
        xp_arcsec: values[0],
        yp_arcsec: values[1],
        ut1_minus_utc_s: values[2],
        lod_s: 0.0,
        dx_arcsec: 0.0,
        dy_arcsec: 0.0,
        pole_rates_rad_s: None,
    };
    let before = eop(mjd, &input.scalars[..3]);
    let after = eop(mjd + 1, &input.scalars[3..6]);
    let midnight = 2_400_000.5 + f64::from(mjd);
    let whole = input.scalars[1] as i64;
    let attoseconds = input.scalars[2].to_bits();
    let tt = TerrestrialTimeOffset::from_parts(whole, attoseconds);
    assert_eq!(tt.is_some(), attoseconds < 1_000_000_000_000_000_000);
    if let Some(tt) = tt {
        assert_eq!(tt.whole_seconds(), Some(whole));
        assert_eq!(tt.subsecond_attoseconds(), attoseconds);
        assert!(tt.as_seconds().is_finite());
    }
    if let Ok(provider) = Iers2010EarthOrientationProvider::new(vec![before, after]) {
        let provider = provider.with_validity(sidereon_core::astro::time::ValidityMode::Permissive);
        let noon_tt = TerrestrialTimeOffset::from_parts(
            i64::from(mjd - 51_544) * 86_400,
            attoseconds % 1_000_000_000_000_000_000,
        );
        for tt in [tt, noon_tt].into_iter().flatten() {
            if let Ok(orientation) = provider.orientation_at_tt(tt, ts.jd_tdb) {
                assert_rotation(
                    "ITRF to GCRF",
                    orientation.itrf_to_gcrf_matrix(),
                    128.0 * f64::EPSILON,
                );
                if let Ok(position) = orientation.itrf_to_gcrf_position_m(input.p) {
                    // The quaternion rotation allows 13.5 subnormal units
                    // per component and hence 24 in the norm.
                    assert_rotation_length("ITRF to GCRF metres", input.p, position, 24.0);
                }
            }
        }
    }
    for rotation in [
        Iau2006Rotation::new(
            [ts.jd_whole, ts.tt_fraction],
            [ts.jd_whole, ts.ut1_fraction],
            [input.scalars[5], input.scalars[6]],
        ),
        Iau2006Rotation::new(
            [midnight, input.scalars[7] % 1.0],
            [midnight, input.scalars[7] % 1.0],
            [input.scalars[5] % 1.0e-5, input.scalars[6] % 1.0e-5],
        ),
        Iau2006Rotation::from_utc([midnight, input.scalars[7]], before, after),
        Iau2006Rotation::from_utc([midnight, 1.0], before, after),
        Iau2006Rotation::from_utc([midnight + 1.0, 0.0], before, after),
    ]
    .into_iter()
    .flatten()
    {
        assert_rotation(
            "GCRS to CIRS",
            *rotation.gcrs_to_cirs_matrix(),
            64.0 * f64::EPSILON,
        );
        assert_rotation(
            "CIRS to ITRS",
            *rotation.cirs_to_itrs_matrix(),
            64.0 * f64::EPSILON,
        );
        // Two matrix products, each with three rounded products and two
        // rounded sums per component. Each row has a 1-norm of at most sqrt(3).
        // The total length error from subnormal rounding is at most
        // sqrt(3) * 2.5 * (sqrt(3) + 1) units of the subnormal spacing.
        let position = if input.p.iter().any(|x| x.abs() > f64::MAX / 8.0) {
            input.p.map(|x| x / 8.0)
        } else {
            input.p
        };
        if position.iter().all(|x| x.is_finite()) {
            assert_rotation_length(
                "IAU 2006 to ITRS",
                position,
                rotation.to_itrs(position),
                12.0,
            );
            assert_rotation_length(
                "IAU 2006 to GCRS",
                position,
                rotation.to_gcrs(position),
                12.0,
            );
        }
    }
    for rotated in [
        transforms::gcrs_to_mean_of_date_vector(input.p, &ts),
        transforms::mean_of_date_to_gcrs_vector(input.p, &ts),
    ]
    .into_iter()
    .flatten()
    {
        // Inner roundings in the quaternion evaluation are doubled, giving
        // at most 13.5 subnormal units per component and 24 in the norm.
        assert_rotation_length("mean of date", input.p, rotated, 24.0);
    }
    assert_ok_finite_or_err(
        "transforms::gcrs_to_topocentric_compute",
        transforms::gcrs_to_topocentric_compute(input.q, &station, &ts, input.compat),
    );

    assert_ok_finite_or_err(
        "Covariance6::try_from_matrix",
        Covariance6::try_from_matrix(input.mat6),
    );
    assert_ok_finite_or_err(
        "Covariance6::from_diagonal",
        Covariance6::from_diagonal(input.diag6),
    );
    if let Ok(cov) = Covariance6::try_from_matrix(input.mat6) {
        assert_success(
            "Covariance6::position_covariance_km2",
            cov.position_covariance_km2(),
        );
        assert_ok_finite_or_err(
            "Covariance6::propagate_with_stm",
            cov.propagate_with_stm(&input.stm6),
        );
    }
    assert_ok_finite_or_err(
        "covariance::rtn_to_eci",
        covariance::rtn_to_eci(&input.mat3, input.p, input.v),
    );
    let _ = covariance::symmetric(&input.mat3);
    let _ = covariance::positive_semidefinite(&input.mat3);
});
