//! Cross-platform bit-exact determinism check.
//!
//! Computes an independent SHA-256 digest over a broad, fixed set of outputs
//! spanning time scales, reference frames, orbit propagation (SGP4, numerical,
//! analytic, IOD, Lambert), broadcast and precise ephemerides, positioning and
//! media models, RTK and LAMBDA integer ambiguity resolution, close-approach
//! screening and pass geometry, and trust-region nonlinear least squares, then
//! hashes those named digests into one committed overall digest.
//!
//! Any target whose outputs diverge fails naming the exact differing output(s).
//! Every input is inline so the same test binary runs unchanged on Linux,
//! macOS, Windows, and WebAssembly (`wasm32-wasip1`).

use std::collections::BTreeMap;

use sha2::{Digest, Sha256};
use sidereon_core::astro::conjunction::PcMethod;
use sidereon_core::astro::coverage::{look_angles_batch, max_elevation};
use sidereon_core::astro::forces::SolarRadiationPressure;
use sidereon_core::astro::frames::nutation::{
    build_skyfield_nutation_matrix, skyfield_iau2000a_radians, skyfield_mean_obliquity_radians,
};
use sidereon_core::astro::frames::precession::compute_skyfield_precession_matrix;
use sidereon_core::astro::frames::transforms::{
    gcrs_to_itrs_compute, geodetic_to_itrs, greenwich_apparent_sidereal_time_radians,
    greenwich_mean_sidereal_time_radians, itrs_to_gcrs_compute, itrs_to_geodetic_compute,
    teme_to_gcrs_compute, TemeStateKm,
};
use sidereon_core::astro::iod::{gauss_angles, gibbs, hgibbs};
use sidereon_core::astro::lambert::{battin, DirectionOfEnergy, DirectionOfMotion};
use sidereon_core::astro::math::portable::Portable;
use sidereon_core::astro::passes::{GroundStation, LookAngle, UtcInstant};
use sidereon_core::astro::propagator::analytic::{
    BrouwerLyddanePropagator, CircularElements, EcksteinHechlerPropagator, EcksteinHechlerTerms,
    KeplerianElements, ZonalHarmonics,
};
use sidereon_core::astro::propagator::api::IntegratorOptions;
use sidereon_core::astro::propagator::{ForceModelKind, IntegratorKind, StatePropagator};
use sidereon_core::astro::relative::mean_motion_circular;
use sidereon_core::astro::sgp4::{JulianDate, MinutesSinceEpoch, Satellite};
use sidereon_core::astro::tca::{
    find_tca_conjunctions_between_tles, TcaFinderOptions, TcaPcOptions, TcaTle, TcaWindow,
};
use sidereon_core::astro::time::{GnssWeekTow, Instant, JulianDateSplit, TimeScale};
use sidereon_core::atmosphere::{klobuchar_native, tropo_slant, KlobucharParams, Met};
use sidereon_core::constants::{C_M_S, F_L1_HZ, F_L2_HZ, SECONDS_PER_DAY};
use sidereon_core::dop::{dop, LineOfSight};
use sidereon_core::ephemeris::{
    BroadcastEphemeris, EphemerisSource, PreciseEphemerisInterpolant, Sp3,
};
use sidereon_core::frame::Wgs84Geodetic;
use sidereon_core::frame_catalog::{transform, TerrestrialFrame, TerrestrialPositionM};
use sidereon_core::geodesic::{geodesic_direct_detailed, geodesic_inverse_detailed};
use sidereon_core::ils::{bounded_ils_search, lambda_ils_search};
use sidereon_core::positioning::{
    solve as solve_spp, Corrections, KlobucharCoeffs, Observation, SolveInputs, SurfaceMet,
    TroposphereModel,
};
use sidereon_core::quality::{chi2_inv_accurate, chi2_isf_accurate};
use sidereon_core::rtk::{
    prepare_ionosphere_free_baseline_epochs, DualIonosphereFreeSetupEpoch, DualObservation,
    DualSatelliteObservation,
};
use sidereon_core::rtk_filter::{
    solve_fixed_baseline, solve_float_baseline, AmbiguityScale, AmbiguitySet, Epoch,
    FixedSolveOpts, FloatPrior, FloatSolveOpts, MeasModel, SatMeas, StochasticModel,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};
use simba::scalar::RealField;
use trust_region_least_squares::loss::{rho_for_loss, Loss};
use trust_region_least_squares::trf::{
    jacobian_2point, trf_no_bounds_with_options, trf_solve, trf_solve_with_options, HostNumerics,
    JacobianLayout, NalgebraThinSvd, TrfOptions, TrustRegionSubproblem,
};

const EXPECTED_OVERALL_DIGEST: &str =
    "769d99b2dc1f6c85b68e7e49dbe9c91b7a1a9bf2ff59271a1c7bec6cfba37652";

const EXPECTED_OUTPUT_DIGESTS: &[(&str, &str)] = &[
    (
        "time_scales",
        "7deab98fa2a44364746d34add36c819d657bad5c8d7cc3fba66dd7505688be78",
    ),
    (
        "frames",
        "7d21601398db3fd01bd43d7ba57eb53b8784c6d78f243b19cacc98b5b1abf30a",
    ),
    (
        "orbit_propagation_sgp4",
        "315749254538a9afa3fa8fb33fc9ca2e380d840abaabfdb8940d727f52e9ca19",
    ),
    (
        "orbit_propagation_numerical",
        "59d9d0e5484c25d51707fd7c1fe302c2c630ce77b02f557d001b964376d96808",
    ),
    (
        "orbit_propagation_analytic",
        "0342d2f6595d0b17803dacab6927bd424ced76b22e16916e6c904dcd871872fc",
    ),
    (
        "broadcast_ephemeris",
        "6113a4e664a08f8955e50a4c3b22df2f94e9ce2008aff197deb3906e772db9b0",
    ),
    (
        "precise_ephemeris",
        "4f556bf8a02f189d871f635081e3d515624e699226daaa1ca4c0e45db8ae3cc7",
    ),
    (
        "positioning_spp_and_media",
        "b081a744bef2e3670925103261ecbf728cb43fd5f91b7e42315ce8dc77fe6cf4",
    ),
    (
        "rtk_and_lambda",
        "46335db4de033249eca87c5f9390c22372a03e2dbfbba12dab39ef5a2fd9c969",
    ),
    (
        "close_approach_and_passes",
        "e86ef35ed3f836e30fff928f3be67353eb035f059fd287bee70abd4ae28869df",
    ),
    (
        "trust_region_least_squares",
        "89cd219233df4311ffb316a535dcdb691e9d05e6fd46fcbbde92b628393a91ce",
    ),
    (
        "bounded_linear_least_squares",
        "f921ea2c24748c6175dfff7381a524a0f5548230a03c3c841e398549a2c00fe0",
    ),
    (
        "non_negative_least_squares",
        "22bbbeb9a2763cf28c90ca97be2fd9ba42f13d7953c83377e940e5b6e72a5210",
    ),
    (
        "dense_quadratic_program",
        "d3522f00fbcb0a97f506cee3ffbdc7294c6089e6455ca9cd9360bad03997f41d",
    ),
    (
        "eckstein_hechler_default_terms",
        "4fd9841b91b0527ebd957758f3178d9b943a422dfdc0c7a212ed815413916bf0",
    ),
    (
        "trust_region_default_step",
        "d69634f08610b9ff0b7f2b68bd04d1cd607347b86ba6339fdc989ab0c23a4332",
    ),
];

struct BitHasher(Sha256);

impl BitHasher {
    fn new() -> Self {
        Self(Sha256::new())
    }

    fn f64(&mut self, value: f64) {
        self.0.update(value.to_bits().to_le_bytes());
    }

    fn f64s(&mut self, values: &[f64]) {
        self.u64(values.len() as u64);
        for &value in values {
            self.f64(value);
        }
    }

    fn i64(&mut self, value: i64) {
        self.0.update(value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.0.update(value.to_le_bytes());
    }

    fn bool(&mut self, value: bool) {
        self.0.update([u8::from(value)]);
    }

    fn str(&mut self, value: &str) {
        self.u64(value.len() as u64);
        self.0.update(value.as_bytes());
    }

    fn finish(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

fn hex_digest(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn hash_time_scales() -> [u8; 32] {
    let mut h = BitHasher::new();
    for &(y, m, d, hh, mm, ss, us) in &[
        (2000, 1, 1, 12, 0, 0, 0),
        (2016, 12, 31, 23, 59, 59, 500_000),
        (2020, 6, 25, 0, 15, 30, 125_000),
        (2024, 3, 20, 18, 42, 11, 750_000),
    ] {
        let utc = UtcInstant::from_utc(y, m, d, hh, mm, ss, us).expect("valid UTC");
        let ts = utc.try_time_scales().expect("time scales");
        h.i64(utc.unix_microseconds());
        h.f64(ts.jd_whole);
        h.f64(ts.ut1_fraction);
        h.f64(ts.tt_fraction);
        h.f64(ts.tdb_fraction);
        h.f64(ts.jd_ut1);
        h.f64(ts.jd_tt);
        h.f64(ts.jd_tdb);
    }
    for (scale, week, tow) in [
        (TimeScale::Gpst, 2111, 345_600.25),
        (TimeScale::Gst, 1087, 345_600.25),
        (TimeScale::Bdt, 755, 345_586.25),
        (TimeScale::Gpst, 100, SECONDS_PER_DAY * 8.0 + 12.5),
    ] {
        let wt = GnssWeekTow::new(scale, week, tow)
            .expect("week/tow")
            .normalized()
            .expect("normalized");
        h.i64(i64::from(wt.week));
        h.f64(wt.tow_s);
    }
    h.finish()
}

fn hash_frames() -> [u8; 32] {
    let mut h = BitHasher::new();
    let ts = UtcInstant::from_utc(2020, 6, 25, 0, 15, 30, 0)
        .expect("utc")
        .try_time_scales()
        .expect("time scales");
    let pos_km = [4_321.125, -5_678.5, 3_210.25];
    let vel_km_s = [-1.234_5, 5.678_25, 7.012_75];

    let (ix, iy, iz) =
        gcrs_to_itrs_compute(pos_km[0], pos_km[1], pos_km[2], &ts, false).expect("gcrs->itrs");
    let (gx, gy, gz) = itrs_to_gcrs_compute(ix, iy, iz, &ts).expect("itrs->gcrs");
    let ((tx, ty, tz), (tvx, tvy, tvz)) = teme_to_gcrs_compute(
        &TemeStateKm {
            position_km: pos_km,
            velocity_km_s: vel_km_s,
        },
        &ts,
        false,
    )
    .expect("teme->gcrs");

    h.f64s(&[ix, iy, iz, gx, gy, gz, tx, ty, tz, tvx, tvy, tvz]);

    h.f64(greenwich_mean_sidereal_time_radians(&ts).expect("gmst"));
    h.f64(greenwich_apparent_sidereal_time_radians(&ts).expect("gast"));
    let (dpsi, deps) = skyfield_iau2000a_radians(ts.jd_tt).expect("nutation");
    let eps0 = skyfield_mean_obliquity_radians(ts.jd_tdb).expect("obliquity");
    h.f64s(&[dpsi, deps, eps0]);
    for row in compute_skyfield_precession_matrix(ts.jd_tdb).expect("precession") {
        h.f64s(&row);
    }
    for row in build_skyfield_nutation_matrix(eps0, eps0 + deps, dpsi).expect("nutation matrix") {
        h.f64s(&row);
    }

    let (x, y, z) = geodetic_to_itrs(55.4761, 8.4594, 0.046).expect("geodetic->itrs");
    let (lat, lon, alt) = itrs_to_geodetic_compute(x, y, z).expect("itrs->geodetic");
    h.f64s(&[x, y, z, lat, lon, alt]);

    let inv =
        geodesic_inverse_detailed(51.4779, -0.0015, 37.7749, -122.4194).expect("geodesic inverse");
    h.f64s(&[
        inv.s12_m,
        inv.azi1_deg,
        inv.azi2_deg,
        inv.a12_deg,
        inv.m12_m,
        inv.scale12,
        inv.scale21,
    ]);
    let dir =
        geodesic_direct_detailed(51.4779, -0.0015, 295.5, 8_620_000.0).expect("geodesic direct");
    h.f64s(&[
        dir.lat2_deg,
        dir.lon2_deg,
        dir.azi2_deg,
        dir.a12_deg,
        dir.m12_m,
        dir.scale12,
        dir.scale21,
    ]);

    let pos_m = TerrestrialPositionM::new(x * 1_000.0, y * 1_000.0, z * 1_000.0)
        .expect("terrestrial position");
    let tr = transform(
        pos_m,
        None,
        TerrestrialFrame::Itrf2020,
        TerrestrialFrame::Itrf2014,
        2020.48,
    )
    .expect("helmert transform");
    h.f64s(&tr.position.as_array());
    h.finish()
}

const ISS_L1: &str = "1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9009";
const ISS_L2: &str = "2 25544  51.6400 208.8657 0002644 250.3037 109.7782 15.49560812999990";
const DEEP_L1: &str = "1 41019U 15062A   24001.50000000 -.00000023  00000-0  00000-0 0  9997";
const DEEP_L2: &str = "2 41019  55.1234 123.4567 0045678 210.1234 149.8765  2.00563580060003";

fn hash_orbit_propagation_sgp4() -> [u8; 32] {
    let mut h = BitHasher::new();
    for (l1, l2, minutes) in [
        (ISS_L1, ISS_L2, &[0.0_f64, 45.0, 360.0, 1440.0][..]),
        (DEEP_L1, DEEP_L2, &[0.0_f64, 180.0, 720.0, 2880.0][..]),
    ] {
        let sat = Satellite::from_tle(l1, l2).expect("parse TLE");
        for &m in minutes {
            let state = sat.propagate(MinutesSinceEpoch(m)).expect("sgp4 propagate");
            h.f64s(&state.position);
            h.f64s(&state.velocity);
        }
    }
    h.finish()
}

fn hash_orbit_propagation_numerical() -> [u8; 32] {
    let mut h = BitHasher::new();
    let r0 = [6_878.137, 0.0, 0.0];
    let v0 = [0.0, 5.2, 5.6];
    let t0 = 646_272_000.0;
    let t1 = t0 + 1_800.0;

    let dp54 = StatePropagator::new(
        t0,
        r0,
        v0,
        ForceModelKind::two_body_j2(),
        IntegratorKind::Dp54,
    )
    .propagate_to(t1)
    .expect("dp54 J2");
    h.f64s(&dp54.final_state.position_array());
    h.f64s(&dp54.final_state.velocity_array());

    let mut rk4_opts = IntegratorOptions::default();
    rk4_opts.initial_step = 30.0;
    let srp = SolarRadiationPressure::new(1.3, 0.015).expect("srp");
    let rk4 = StatePropagator::new(
        t0,
        r0,
        v0,
        ForceModelKind::earth_phase_a(Some(srp)),
        IntegratorKind::Rk4,
    )
    .with_options(rk4_opts)
    .propagate_to(t1)
    .expect("rk4 phase_a");
    h.f64s(&rk4.final_state.position_array());
    h.f64s(&rk4.final_state.velocity_array());
    h.finish()
}

fn hash_eckstein_hechler_default_terms() -> [u8; 32] {
    let mut h = BitHasher::new();
    let gravity = ZonalHarmonics {
        mu_km3_s2: 398_600.441_5,
        re_km: 6_378.136_3,
        c20: -1.082_626_683_55e-3,
        c30: 2.532_656_485_33e-6,
        c40: 1.619_621_591_37e-6,
        c50: 2.272_960_828_69e-7,
        c60: -5.406_812_391_07e-7,
    };
    let mean = CircularElements {
        a_km: 7_178.137,
        ex: 0.001_2,
        ey: -0.000_8,
        i_rad: 0.901_3,
        raan_rad: 1.25,
        mean_latitude_argument_rad: 0.75,
    };
    let propagator =
        EcksteinHechlerPropagator::from_mean_elements(0.0, mean, &gravity).expect("eh");
    let state = propagator.propagate(3_600.0).expect("eh propagate");
    h.f64s(&state.position_array());
    h.f64s(&state.velocity_array());
    h.finish()
}

fn hash_orbit_propagation_analytic() -> [u8; 32] {
    let mut h = BitHasher::new();
    let gravity = ZonalHarmonics {
        mu_km3_s2: 398_600.441_5,
        re_km: 6_378.136_3,
        c20: -1.082_626_683_55e-3,
        c30: 2.532_656_485_33e-6,
        c40: 1.619_621_591_37e-6,
        c50: 2.272_960_828_69e-7,
        c60: -5.406_812_391_07e-7,
    };

    let eh_mean = CircularElements {
        a_km: 7_178.137,
        ex: 0.001_2,
        ey: -0.000_8,
        i_rad: 0.901_3,
        raan_rad: 1.25,
        mean_latitude_argument_rad: 0.75,
    };
    let eh = EcksteinHechlerPropagator::from_mean_elements_with_terms(
        0.0,
        eh_mean,
        &gravity,
        EcksteinHechlerTerms::Orekit,
    )
    .expect("eh");
    let eh_state = eh.propagate(3_600.0).expect("eh propagate");
    h.f64s(&eh_state.position_array());
    h.f64s(&eh_state.velocity_array());

    let bl_mean = KeplerianElements {
        a_km: 8_200.0,
        e: 0.08,
        i_rad: 0.85,
        arg_perigee_rad: 0.45,
        raan_rad: 2.1,
        mean_anomaly_rad: 1.15,
    };
    let bl = BrouwerLyddanePropagator::from_mean_elements(0.0, bl_mean, &gravity, 0.0).expect("bl");
    let bl_state = bl.propagate(3_600.0).expect("bl propagate");
    h.f64s(&bl_state.position_array());
    h.f64s(&bl_state.velocity_array());

    // Gibbs, Herrick-Gibbs, Gauss angles-only IOD, Lambert Battin, and circular mean motion.
    let r1 = [0.0, 0.0, 6_378.137];
    let r2 = [0.0, -4_464.696, -5_102.509];
    let r3 = [0.0, 5_740.323, 3_189.068];
    let (v_gibbs, t12, t23, copa) = gibbs(&r1, &r2, &r3).expect("gibbs");
    h.f64s(&v_gibbs);
    h.f64s(&[t12, t23, copa]);

    let hr1 = [3_419.855_64, 6_019.826_02, 2_784.600_22];
    let hr2 = [2_935.911_95, 6_326.183_24, 2_660.595_84];
    let hr3 = [2_434.952_02, 6_597.386_74, 2_521.523_11];
    let (v_hg, ht12, ht23, hcopa) = hgibbs(
        &hr1,
        &hr2,
        &hr3,
        2_456_159.5,
        2_456_159.5 + 76.48 / SECONDS_PER_DAY,
        2_456_159.5 + 153.04 / SECONDS_PER_DAY,
    )
    .expect("hgibbs");
    h.f64s(&v_hg);
    h.f64s(&[ht12, ht23, hcopa]);

    let (lv1, lv2) = battin(
        &[15_945.34, 0.0, 0.0],
        &[12_214.838_99, 10_249.467_31, 0.0],
        &[0.0, 0.0, 0.0],
        DirectionOfMotion::Short,
        DirectionOfEnergy::Low,
        0,
        4_560.0,
    )
    .expect("lambert battin");
    h.f64s(&lv1);
    h.f64s(&lv2);

    let (gr, gv) = gauss_angles(
        &[
            -7.516_836_f64.to_radians(),
            25.113_977_f64.to_radians(),
            52.912_362_f64.to_radians(),
        ],
        &[
            0.939_913_f64.to_radians(),
            45.025_748_f64.to_radians(),
            78.856_422_f64.to_radians(),
        ],
        &[2_456_159.5, 2_456_159.5, 2_456_159.5],
        &[0.0, 118.104 / SECONDS_PER_DAY, 237.577 / SECONDS_PER_DAY],
        &[
            [1_344.143, 6_068.601, 1_429.311],
            [1_291.773, 6_080.036, 1_429.311],
            [1_238.514, 6_091.119, 1_429.311],
        ],
    )
    .expect("gauss angles");
    h.f64s(&gr);
    h.f64s(&gv);

    h.f64(mean_motion_circular(7_000.0).expect("mean motion"));
    h.finish()
}

const INLINE_MIXED_NAV: &str = concat!(
    "     3.05           NAVIGATION DATA     MIXED               RINEX VERSION / TYPE\n",
    "GPSA   4.6566e-09  1.4901e-08 -5.9605e-08 -1.1921E-07       IONOSPHERIC CORR    \n",
    "GPSB   8.1920e+04  9.8304e+04 -6.5536e+04 -5.2429E+05       IONOSPHERIC CORR    \n",
    "    18                                                      LEAP SECONDS        \n",
    "                                                            END OF HEADER       \n",
    "G05 2020 06 25 00 00 00-1.531792804599e-05-7.958078640513e-13 0.000000000000e+00\n",
    "     1.200000000000e+01-1.046875000000e+02 4.706267463502e-09 1.465137968214e+00\n",
    "    -5.315989255905e-06 5.968198296614e-03 9.898096323013e-06 5.153691232681e+03\n",
    "     3.456000000000e+05-1.285225152969e-07-2.702593756598e+00 1.229345798492e-07\n",
    "     9.531592011466e-01 1.876562500000e+02 8.074291054860e-01-8.116766667340e-09\n",
    "     6.071681481333e-12 1.000000000000e+00 2.111000000000e+03 0.000000000000e+00\n",
    "     2.000000000000e+00 0.000000000000e+00-1.117587089539e-08 1.200000000000e+01\n",
    "     3.384180000000e+05 4.000000000000e+00                                      \n",
    "G07 2020 06 25 00 00 00-3.122114576399e-04-8.753886504564e-12 0.000000000000e+00\n",
    "     9.400000000000e+01-7.937500000000e+00 4.899489797702e-09-2.214078973985e+00\n",
    "    -5.271285772324e-07 1.403116795700e-02 5.928799510002e-06 5.153651306152e+03\n",
    "     3.456000000000e+05 1.396983861923e-07-5.652106518638e-01-1.247972249985e-07\n",
    "     9.530154987037e-01 2.597500000000e+02-2.386183968494e+00-8.019619763639e-09\n",
    "    -1.821504444400e-10 1.000000000000e+00 2.111000000000e+03 0.000000000000e+00\n",
    "     2.000000000000e+00 0.000000000000e+00-1.117587089539e-08 9.400000000000e+01\n",
    "     3.384180000000e+05 4.000000000000e+00                                      \n",
    "G09 2020 06 25 00 00 00-2.422789111733e-04-6.707523425575e-12 0.000000000000e+00\n",
    "     2.100000000000e+01 7.718750000000e+00 4.776984694873e-09 1.036533434795e+00\n",
    "     2.589076757431e-07 1.523817772977e-03 8.760020136833e-06 5.153707492828e+03\n",
    "     3.456000000000e+05-5.774199962616e-08-1.639435803779e+00-5.960464477539e-08\n",
    "     9.523309247256e-01 2.059062500000e+02 1.792922857245e+00-8.046763751438e-09\n",
    "     3.735869899691e-10 1.000000000000e+00 2.111000000000e+03 0.000000000000e+00\n",
    "     2.000000000000e+00 0.000000000000e+00 1.396983861923e-09 2.100000000000e+01\n",
    "     3.384180000000e+05 4.000000000000e+00                                      \n",
    "G13 2020 06 25 00 00 00 2.114707604051e-05 3.183231456205e-12 0.000000000000e+00\n",
    "     7.100000000000e+01 1.912500000000e+01 4.662694219930e-09-2.421117425259e-02\n",
    "     1.093372702599e-06 4.172992892563e-03 7.914379239082e-06 5.153656631470e+03\n",
    "     3.456000000000e+05-2.793967723846e-08-1.496056667211e+00 4.470348358154e-08\n",
    "     9.674106681946e-01 2.268750000000e+02 1.062587313827e+00-8.072479108300e-09\n",
    "     3.403713206889e-10 1.000000000000e+00 2.111000000000e+03 0.000000000000e+00\n",
    "     2.000000000000e+00 0.000000000000e+00-1.117587089539e-08 7.100000000000e+01\n",
    "     3.391080000000e+05 4.000000000000e+00                                      \n",
    "G15 2020 06 25 00 00 00-2.219788730145e-04 2.614797267597e-12 0.000000000000e+00\n",
    "     6.400000000000e+01 9.593750000000e+00 5.518086993329e-09-1.677135675204e-01\n",
    "     6.165355443954e-07 1.236791478004e-02 9.013339877129e-06 5.153701519012e+03\n",
    "     3.456000000000e+05-4.097819328308e-08-1.729716264482e+00 1.676380634308e-07\n",
    "     9.279171275415e-01 1.857812500000e+02 8.854344253950e-01-8.615716022012e-09\n",
    "     3.921591921473e-10 1.000000000000e+00 2.111000000000e+03 0.000000000000e+00\n",
    "     2.000000000000e+00 0.000000000000e+00-1.071020960808e-08 6.400000000000e+01\n",
    "     3.435480000000e+05 4.000000000000e+00                                      \n",
    "G18 2020 06 25 00 00 00 2.293377183378e-04 1.023181539495e-11 0.000000000000e+00\n",
    "     1.320000000000e+02-5.656250000000e+01 4.745911971998e-09-8.881581023671e-01\n",
    "    -3.093853592873e-06 6.417966214940e-04 1.726672053337e-06 5.153720211029e+03\n",
    "     3.456000000000e+05-9.313225746155e-09 2.589765699416e+00 9.313225746155e-09\n",
    "     9.642598454759e-01 3.481875000000e+02 2.569087396254e+00-8.473924401536e-09\n",
    "    -1.678641350722e-11 1.000000000000e+00 2.111000000000e+03 0.000000000000e+00\n",
    "     2.000000000000e+00 0.000000000000e+00-7.916241884232e-09 3.880000000000e+02\n",
    "     3.425880000000e+05 4.000000000000e+00                                      \n",
    "E03 2020 06 25 00 00 00-3.134987782687e-04-4.149569576839e-12 0.000000000000e+00\n",
    "     6.400000000000e+01-8.312500000000e+00 3.322995558960e-09 1.319617163466e+00\n",
    "    -2.421438694000e-07 3.668143181130e-04 1.141242682934e-05 5.440626453400e+03\n",
    "     3.456000000000e+05 3.725290298462e-09-1.884184497104e+00 0.000000000000e+00\n",
    "     9.534278967732e-01 8.875000000000e+01-4.746505514435e-01-5.529158883090e-09\n",
    "     5.168072413817e-10 5.170000000000e+02 2.111000000000e+03                   \n",
    "     3.120000000000e+00 0.000000000000e+00 9.313225746155e-10 1.164153218269e-09\n",
    "     3.462650000000e+05                                                         \n",
    "C05 2020 06 25 00 00 00-5.159442080185e-04-6.710987321412e-11 0.000000000000e+00\n",
    "     1.000000000000e+00-5.662656250000e+02-1.811504027843e-09-5.810297336492e-01\n",
    "    -1.882389187813e-05 3.793594660237e-04 5.378387868404e-07 6.493369304657e+03\n",
    "     3.456000000000e+05-3.911554813385e-08 3.102197701912e+00 6.286427378654e-08\n",
    "     1.114144101831e-01-1.862500000000e+01-1.428005199908e+00 2.799759478363e-09\n",
    "     4.578762152394e-10 0.000000000000e+00 7.550000000000e+02                   \n",
    "     2.000000000000e+00 0.000000000000e+00 1.000000000000e-10-9.300000000000e-09\n",
    "     3.456276000000e+05 0.000000000000e+00                                      \n",
    "R01 2020 06 25 00 15 00 6.356183439493e-05 0.000000000000e+00 3.456000000000e+05\n",
    "     1.682726318359e+04 1.726848602295e+00 0.000000000000e+00 0.000000000000e+00\n",
    "     5.647285644531e+03 1.820017814636e+00 9.313225746155e-10 1.000000000000e+00\n",
    "     1.833408203125e+04-2.144553184509e+00-2.793967723846e-09 0.000000000000e+00\n",
    "                         .999999999999e+09 1.500000000000e+01                   \n",
);

// 2020-06-25 00:00:00 GPST in J2000 seconds.
const EPOCH_2020_06_25_GPST_J2000_S: f64 = 646_315_200.0;

fn sat(system: GnssSystem, prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(system, prn).expect("valid satellite id")
}

fn broadcast_store() -> BroadcastEphemeris {
    BroadcastEphemeris::from_nav(INLINE_MIXED_NAV).expect("parse inline mixed RINEX nav")
}

fn hash_broadcast_ephemeris() -> [u8; 32] {
    let mut h = BitHasher::new();
    let store = broadcast_store();
    let satellites = [
        sat(GnssSystem::Gps, 5),
        sat(GnssSystem::Galileo, 3),
        sat(GnssSystem::BeiDou, 5),
        sat(GnssSystem::Glonass, 1),
    ];
    for s in satellites {
        for dt in [900.0_f64, 1_200.5, 1_500.25] {
            let (pos_m, clk_s, tgd_s) = store
                .position_clock_group_delay_at_j2000_s(s, EPOCH_2020_06_25_GPST_J2000_S + dt)
                .unwrap_or_else(|| panic!("broadcast state missing for {s:?} at dt={dt}"));
            h.f64s(&pos_m);
            h.f64(clk_s);
            h.f64(tgd_s.unwrap_or(0.0));
        }
    }
    h.finish()
}

fn hash_precise_ephemeris() -> [u8; 32] {
    use std::fmt::Write;
    let mut h = BitHasher::new();
    let store = broadcast_store();
    let g05 = sat(GnssSystem::Gps, 5);
    let g07 = sat(GnssSystem::Gps, 7);

    // Synthesize an 11-epoch SP3-c file at 5-minute spacing from the real
    // broadcast orbits, then exercise SP3 parsing, Lagrange interpolation, and
    // cubic clock spline interpolation at off-grid epochs.
    let mut sp3_text = String::from(
        "#cP2020  6 25  0  0  0.00000000      11 ORBIT IGS14 FIT  TST\n\
         ## 2111 345600.00000000   300.00000000 59025 0.0000000000000\n\
         +    2   G05G07  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
         ++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0\n\
         %c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n\
         %f  1.2500000  1.025000000  0.00000000000  0.000000000000000\n\
         %f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         %i    0    0    0    0      0      0      0      0         0\n\
         /* INLINE DETERMINISM SP3\n",
    );
    for idx in 0..11_i64 {
        let total_min = idx * 5;
        let hour = total_min / 60;
        let min = total_min % 60;
        let t = EPOCH_2020_06_25_GPST_J2000_S + (total_min * 60) as f64;
        let _ = writeln!(&mut sp3_text, "*  2020  6 25 {hour:2} {min:2}  0.00000000");
        for (label, s) in [("G05", g05), ("G07", g07)] {
            let (pos_m, clk_s) = store
                .position_clock_at_j2000_s(s, t)
                .expect("broadcast state for sp3");
            let x_km = pos_m[0] / 1_000.0;
            let y_km = pos_m[1] / 1_000.0;
            let z_km = pos_m[2] / 1_000.0;
            let clk_us = clk_s * 1_000_000.0;
            let _ = writeln!(
                &mut sp3_text,
                "P{label}{x_km:14.6}{y_km:14.6}{z_km:14.6}{clk_us:14.6}"
            );
        }
    }
    sp3_text.push_str("EOF\n");

    let sp3 = Sp3::parse(sp3_text.as_bytes()).expect("parse SP3");
    let interpolant = PreciseEphemerisInterpolant::from_sp3(&sp3);
    for s in [g05, g07] {
        for offset_s in [1_237.25_f64, 1_512.75, 1_891.5] {
            let t = EPOCH_2020_06_25_GPST_J2000_S + offset_s;
            let st_sp3 = sp3.position_at_j2000_seconds(s, t).expect("sp3 interp");
            let st_int = interpolant
                .position_at_j2000_seconds(s, t)
                .expect("interpolant interp");
            assert_eq!(
                st_sp3.position.as_array().map(f64::to_bits),
                st_int.position.as_array().map(f64::to_bits)
            );
            h.f64s(&st_sp3.position.as_array());
            h.f64(st_sp3.clock_s.unwrap_or(0.0));
        }
    }
    h.finish()
}

fn hash_positioning_spp_and_media() -> [u8; 32] {
    let mut h = BitHasher::new();
    let store = broadcast_store();
    let true_rx = [3_590_227.5, 533_280.25, 5_231_987.75];
    let true_clk_m = 42.375;
    let t_rx = EPOCH_2020_06_25_GPST_J2000_S + 300.0;

    let gps_prns = [5_u8, 7, 9, 13, 15, 18];
    let mut observations = Vec::new();
    let mut los_rows = Vec::new();
    for prn in gps_prns {
        let s = sat(GnssSystem::Gps, prn);
        let (sat_pos, sat_clk) = store.position_clock_at_j2000_s(s, t_rx).expect("sat pos");
        let dx = sat_pos[0] - true_rx[0];
        let dy = sat_pos[1] - true_rx[1];
        let dz = sat_pos[2] - true_rx[2];
        let range = (dx * dx + dy * dy + dz * dz).sqrt();
        observations.push(Observation {
            satellite_id: s,
            pseudorange_m: range + true_clk_m - C_M_S * sat_clk,
        });
        los_rows.push(LineOfSight::new(dx / range, dy / range, dz / range));
    }

    let inputs = SolveInputs {
        observations,
        t_rx_j2000_s: t_rx,
        t_rx_second_of_day_s: 300.0,
        day_of_year: 177.0,
        initial_guess: [
            true_rx[0] + 150.0,
            true_rx[1] - 120.0,
            true_rx[2] + 90.0,
            0.0,
        ],
        corrections: Corrections::IONO_TROPO,
        klobuchar: KlobucharCoeffs {
            alpha: [4.6566e-9, 1.4901e-8, -5.9605e-8, -1.1921e-7],
            beta: [8.1920e4, 9.8304e4, -6.5536e4, -5.2429e5],
        },
        troposphere_model: TroposphereModel::SaastamoinenNiell,
        // The digest was made with this weather. The least change of the humidity states
        // it and is below the last digit of a range.
        met: SurfaceMet {
            relative_humidity: SurfaceMet::default().relative_humidity.next_up(),
            ..SurfaceMet::default()
        },
        ..SolveInputs::default()
    };

    let sol = solve_spp(&store, &inputs, true).expect("spp solve");
    h.f64s(&sol.position.as_array());
    h.f64(sol.rx_clock_s);
    if let Some(d) = sol.dop {
        h.f64s(&[d.gdop, d.pdop, d.hdop, d.vdop, d.tdop]);
    }
    h.f64s(&sol.residuals_m);

    let receiver = Wgs84Geodetic::new(55.4761_f64.to_radians(), 8.4594_f64.to_radians(), 46.0)
        .expect("receiver geodetic");
    let weights = vec![1.0; los_rows.len()];
    let dop_val = dop(&los_rows, &weights, receiver).expect("dop");
    h.f64s(&[
        dop_val.gdop,
        dop_val.pdop,
        dop_val.hdop,
        dop_val.vdop,
        dop_val.tdop,
    ]);

    let klob = klobuchar_native(
        &KlobucharParams {
            alpha: [4.6566e-9, 1.4901e-8, -5.9605e-8, -1.1921e-7],
            beta: [8.1920e4, 9.8304e4, -6.5536e4, -5.2429e5],
        },
        55.4761,
        8.4594,
        120.0,
        30.0,
        43_200.0,
        F_L1_HZ,
    )
    .expect("klobuchar");
    h.f64(klob);

    let epoch = Instant::from_julian_date(
        TimeScale::Gpst,
        JulianDateSplit::new(2_459_025.5, 0.25).expect("jd split"),
    );
    let met = Met::new(1013.25, 291.15, 0.5).expect("met");
    let tropo = tropo_slant(0.52, receiver, met, epoch).expect("tropo slant");
    h.f64(tropo);

    // Exercise chi-square inverse & survival functions (covers quality.rs powi & f64_min).
    h.f64(chi2_inv_accurate(0.95, 5).expect("chi2 inv"));
    h.f64(chi2_inv_accurate(1.0e-6, 1).expect("chi2 inv k=1"));
    h.f64(chi2_isf_accurate(1.0e-7, 12).expect("chi2 isf"));
    h.finish()
}

fn hash_rtk_and_lambda() -> [u8; 32] {
    let mut h = BitHasher::new();

    // 1. LAMBDA & bounded ILS ambiguity resolution.
    let float_amb = [5.45, 3.10, 2.97];
    let q = vec![
        vec![6.290, 5.978, 0.544],
        vec![5.978, 6.292, 2.340],
        vec![0.544, 2.340, 6.288],
    ];
    let lam = lambda_ils_search(&float_amb, &q, 3.0).expect("lambda search");
    for &c in &lam.fixed {
        h.i64(c);
    }
    h.f64s(&[
        lam.best_score,
        lam.second_best_score.expect("lambda second best"),
        lam.ratio,
    ]);
    h.bool(lam.fixed_status);

    let bnd = bounded_ils_search(&float_amb, &q, 1, 20_000, 3.0).expect("bounded ils");
    for &c in &bnd.fixed {
        h.i64(c);
    }
    h.f64s(&[
        bnd.best_score,
        bnd.second_best_score.expect("bounded second best"),
        bnd.ratio,
    ]);

    // 2. Dual-frequency ionosphere-free setup.
    let base_m = [4_078_500.0, 931_000.0, 4_801_500.0];
    let sat_positions: BTreeMap<String, [f64; 3]> = [
        ("G01", [16_314_000.0, 3_724_000.0, 19_206_000.0]),
        ("G02", [15_682_600.0, 5_351_600.0, 18_285_400.0]),
        ("G03", [17_036_200.0, 1_951_700.0, 19_966_300.0]),
        ("G04", [14_200_000.0, -4_800_000.0, 21_100_000.0]),
        ("G05", [21_100_000.0, 8_200_000.0, 12_500_000.0]),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();

    let if_epoch = DualIonosphereFreeSetupEpoch {
        jd_whole: 2_460_100.5,
        jd_fraction: 0.375,
        observations: ["G01", "G02", "G03"]
            .iter()
            .enumerate()
            .map(|(i, &name)| DualSatelliteObservation {
                satellite_id: name.to_string(),
                base: DualObservation {
                    ambiguity_id: name.to_string(),
                    p1_m: 20_000_000.0 + i as f64 * 1_000_000.0,
                    p2_m: 20_000_002.0 + i as f64 * 1_000_000.0,
                    phi1_cycles: 105_100_000.0 + i as f64 * 5_100_000.0,
                    phi2_cycles: 105_099_996.0 + i as f64 * 5_100_000.0,
                    f1_hz: F_L1_HZ,
                    f2_hz: F_L2_HZ,
                },
                rover: DualObservation {
                    ambiguity_id: name.to_string(),
                    p1_m: 20_000_020.0 + i as f64 * 1_000_015.0,
                    p2_m: 20_000_022.5 + i as f64 * 1_000_015.0,
                    phi1_cycles: 105_100_040.0 + i as f64 * 5_100_050.0,
                    phi2_cycles: 105_100_037.0 + i as f64 * 5_100_050.0,
                    f1_hz: F_L1_HZ,
                    f2_hz: F_L2_HZ,
                },
            })
            .collect(),
        base_satellite_positions_m: sat_positions.clone(),
        rover_satellite_positions_m: sat_positions.clone(),
    };
    let wide_lanes = BTreeMap::from([("G02".to_string(), 3_i64), ("G03".to_string(), -5_i64)]);
    let prepared = prepare_ionosphere_free_baseline_epochs(
        base_m,
        [7.25, -3.5, 1.75],
        &[if_epoch],
        "G01",
        &wide_lanes,
        true,
    )
    .expect("if setup");
    for obs in &prepared.epochs[0].base_observations {
        h.f64s(&[obs.code_m, obs.phase_m]);
    }
    for obs in &prepared.epochs[0].rover_observations {
        h.f64s(&[obs.code_m, obs.phase_m]);
    }

    // 3. Static float + LAMBDA-fixed RTK baseline solve.
    let true_baseline = [12.345, -8.765, 4.321];
    let rover_m = [
        base_m[0] + true_baseline[0],
        base_m[1] + true_baseline[1],
        base_m[2] + true_baseline[2],
    ];
    let wavelength = C_M_S / F_L1_HZ;
    let dist = |a: [f64; 3], b: [f64; 3]| {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let make_sat = |name: &str, integer_cycles: i64, pos: [f64; 3]| {
        let base_r = dist(base_m, pos);
        let rover_r = dist(rover_m, pos);
        SatMeas {
            sat: name.to_string(),
            sd_ambiguity_id: name.to_string(),
            base_code_m: base_r,
            base_phase_m: base_r,
            rover_code_m: rover_r,
            rover_phase_m: rover_r + (integer_cycles as f64) * wavelength,
            base_tx_pos: pos,
            rover_tx_pos: pos,
            pos,
        }
    };
    let epochs: Vec<Epoch> = (0..3)
        .map(|k| {
            let shift = [
                k as f64 * 85_000.0,
                -(k as f64) * 60_000.0,
                k as f64 * 40_000.0,
            ];
            let moved = |name: &str| {
                let p = sat_positions[name];
                [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]]
            };
            Epoch {
                references: vec![make_sat("G01", 0, moved("G01"))],
                nonref: vec![
                    make_sat("G02", 7, moved("G02")),
                    make_sat("G03", -4, moved("G03")),
                    make_sat("G04", 11, moved("G04")),
                    make_sat("G05", -9, moved("G05")),
                ],
                velocity_mps: None,
                dt_s: if k == 0 { 0.0 } else { 30.0 },
            }
        })
        .collect();

    let model = MeasModel {
        code_sigma_m: 0.3,
        phase_sigma_m: 0.003,
        sagnac: false,
        stochastic: StochasticModel::Simple {
            elevation_weighting: false,
        },
    };
    let dd_ids = vec![
        "G02".to_string(),
        "G03".to_string(),
        "G04".to_string(),
        "G05".to_string(),
    ];
    let float_sol = solve_float_baseline(
        &epochs,
        base_m,
        &dd_ids,
        [10.0, -5.0, 2.0],
        &model,
        FloatSolveOpts::default(),
        None,
    )
    .expect("rtk float solve");
    h.f64s(&float_sol.baseline_m);
    for row in &float_sol.baseline_covariance_m2 {
        h.f64s(row);
    }

    let sat_map: BTreeMap<String, String> = ["G02", "G03", "G04", "G05"]
        .into_iter()
        .map(|k| (k.to_string(), k.to_string()))
        .collect();
    let wavelengths: BTreeMap<String, f64> =
        dd_ids.iter().map(|id| (id.clone(), wavelength)).collect();
    let offsets: BTreeMap<String, f64> = dd_ids.iter().map(|id| (id.clone(), 0.0)).collect();
    let fixed_sol = solve_fixed_baseline(
        &epochs,
        base_m,
        AmbiguitySet {
            ids: &dd_ids,
            satellites: &sat_map,
            scale: AmbiguityScale {
                wavelengths_m: &wavelengths,
                offsets_m: &offsets,
            },
            float_only_systems: &[],
        },
        FloatPrior {
            baseline_m: float_sol.baseline_m,
            ambiguities_m: &float_sol.ambiguities_m,
            covariance_m: &float_sol.ambiguity_covariance_m,
        },
        &model,
        FixedSolveOpts::default(),
        None,
    )
    .expect("rtk fixed solve");
    h.f64s(&fixed_sol.baseline_m);
    for row in &fixed_sol.baseline_covariance_m2 {
        h.f64s(row);
    }
    for (id, cycles) in &fixed_sol.fixed_ambiguities_cycles {
        h.str(id);
        h.i64(*cycles);
    }
    h.finish()
}

fn hash_close_approach_and_passes() -> [u8; 32] {
    let mut h = BitHasher::new();
    let primary = TcaTle::new(ISS_L1, ISS_L2);
    let secondary = TcaTle::new(
        "1 99999U 24001A   24001.50000000  .00016717  00000-0  10270-3 0  9001",
        "2 99999  51.6500 208.8657 0002644 250.3037 109.7882 15.49560812999997",
    );
    let window = TcaWindow::new(JulianDate(2_460_311.0, 0.0), JulianDate(2_460_311.0, 0.125));
    for method in [PcMethod::Alfano2005, PcMethod::FosterNumerical] {
        let hits = find_tca_conjunctions_between_tles(
            primary,
            secondary,
            window,
            TcaFinderOptions::default(),
            TcaPcOptions::new(0.02, method),
        )
        .expect("tca conjunctions");
        assert!(!hits.is_empty(), "expected at least one TCA conjunction");
        h.u64(hits.len() as u64);
        for hit in hits {
            h.f64(hit.candidate.tca_time.0);
            h.f64(hit.candidate.tca_time.1);
            h.f64(hit.candidate.miss_distance_km);
            h.f64s(&hit.candidate.relative_position_km);
            h.f64s(&hit.candidate.relative_velocity_km_s);
            h.f64(hit.collision_probability.pc);
            h.f64(hit.collision_probability.sigma_x_km);
            h.f64(hit.collision_probability.sigma_z_km);
        }
    }

    let sats = [
        Satellite::from_tle(ISS_L1, ISS_L2).expect("iss"),
        Satellite::from_tle(DEEP_L1, DEEP_L2).expect("deep"),
    ];
    let stations = [
        GroundStation {
            latitude_deg: 51.5,
            longitude_deg: -0.1,
            altitude_m: 11.0,
        },
        GroundStation {
            latitude_deg: 37.7749,
            longitude_deg: -122.4194,
            altitude_m: 16.0,
        },
    ];
    let epoch = UtcInstant::from_utc(2024, 1, 1, 12, 30, 0, 0).expect("utc");
    let grid = look_angles_batch(&sats, &stations, epoch);
    for row in &grid {
        for cell in row {
            let look = cell.as_ref().expect("look angle");
            h.f64s(&[look.azimuth_deg, look.elevation_deg, look.range_km]);
        }
    }
    for value in max_elevation(&grid) {
        h.f64(value.unwrap_or(f64::NAN));
    }

    // Signed-zero elevation ordering must agree across arm64, x86-64, and wasm32.
    let signed_zero_grid = vec![
        vec![Ok(LookAngle {
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            range_km: 1_000.0,
        })],
        vec![Ok(LookAngle {
            azimuth_deg: 0.0,
            elevation_deg: -0.0,
            range_km: 1_000.0,
        })],
    ];
    h.f64(max_elevation(&signed_zero_grid)[0].expect("signed zero max"));
    h.finish()
}

fn hash_trust_region_default_step() -> [u8; 32] {
    let mut h = BitHasher::new();
    let mut residual = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend((0..8).map(|i| {
            let t = f64::from(i) * 0.25 - 0.75;
            let model = x[0] * libm::exp(x[1] * t) + x[2] * libm::sin(t);
            let target =
                1.5 * libm::exp(-0.4 * t) + 0.3 * libm::sin(t) + if i == 5 { 4.25 } else { 0.0 };
            model - target
        }));
    };
    let mut probe = residual;
    let mut jacobian = |x: &[f64], f: &[f64], out: &mut Vec<f64>| {
        jacobian_2point(&mut probe, x, f, out, &mut Vec::new()).expect("jacobian");
    };
    for loss in [Loss::Linear, Loss::Huber, Loss::Cauchy] {
        let options = TrfOptions {
            loss,
            f_scale: 0.75,
            ..TrfOptions::default()
        };
        let fit = trf_solve(&mut residual, &mut jacobian, &[1.0, -0.1, 0.0], &options)
            .expect("default trf");
        h.f64s(&fit.x);
        h.f64(fit.cost);
    }
    h.finish()
}

fn hash_trust_region_least_squares() -> [u8; 32] {
    fn residual(x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        for i in 0..8 {
            let t = (i as f64) * 0.25 - 0.75;
            let model = x[0] * libm::exp(x[1] * t) + x[2] * libm::sin(t);
            let target =
                1.5 * libm::exp(-0.4 * t) + 0.3 * libm::sin(t) + if i == 5 { 4.25 } else { 0.0 };
            out.push(model - target);
        }
    }
    fn jacobian(x: &[f64], f: &[f64], out: &mut Vec<f64>) {
        let mut eval = residual;
        jacobian_2point(&mut eval, x, f, out, &mut Vec::new()).expect("jacobian");
    }

    let mut h = BitHasher::new();
    let mut res_fn = residual;
    let mut jac_fn = jacobian;

    for loss in [
        Loss::Linear,
        Loss::Huber,
        Loss::SoftL1,
        Loss::Cauchy,
        Loss::Arctan,
    ] {
        let options = TrfOptions {
            loss,
            f_scale: 0.75,
            ..TrfOptions::default()
        }
        .with_subproblem(TrustRegionSubproblem::SciPy);
        let netlib = trf_solve_with_options(&mut res_fn, &mut jac_fn, &[1.0, -0.1, 0.0], &options)
            .expect("netlib trf");
        h.f64s(&netlib.x);
        h.f64(netlib.cost);

        let nalgebra = trf_no_bounds_with_options(
            &mut res_fn,
            &mut jac_fn,
            &[1.0, -0.1, 0.0],
            &NalgebraThinSvd,
            &options,
            JacobianLayout::RowMajor,
        )
        .expect("nalgebra trf");
        h.f64s(&nalgebra.x);
        h.f64(nalgebra.cost);
    }

    let z = [0.25, 1.0, 3.171_171_781_078_096e6, 1.0e12];
    for loss in [Loss::Huber, Loss::SoftL1, Loss::Cauchy, Loss::Arctan] {
        let rho = rho_for_loss(loss, &z, false);
        h.f64s(&rho.rho0);
        h.f64s(&rho.rho1);
        h.f64s(&rho.rho2);
    }

    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut a = Vec::with_capacity(64);
    for _ in 0..64 {
        state = state
            .wrapping_mul(0xd134_2543_de82_ef95)
            .wrapping_add(0xa409_3822_299f_31d0);
        let u = (state >> 11) as f64 * f64::from_bits(0x3ca0_0000_0000_0000);
        a.push(u * 2.0 - 1.0);
    }
    let (u, s, vt) = NalgebraThinSvd.svd(&a, 8, 8).expect("portable svd");
    h.f64s(&u);
    h.f64s(&s);
    h.f64s(&vt);

    h.f64(Portable(0.0).max(Portable(-0.0)).0);
    h.f64(Portable(-0.0).min(Portable(0.0)).0);
    h.finish()
}

fn hash_bounded_linear_least_squares() -> [u8; 32] {
    use sidereon_core::astro::math::least_squares::{lsq_linear_bvls, BvlsOptions};

    let fit = lsq_linear_bvls(
        &[1.0, 2.0, 3.0, -1.0, 1.0, 1.0],
        &[2.0, -3.0, 1.0],
        3,
        2,
        &[0.0, -0.5],
        &[0.75, f64::INFINITY],
        &BvlsOptions::default(),
    )
    .unwrap();
    let mut h = BitHasher::new();
    h.f64s(&fit.x);
    h.f64s(&fit.fun);
    h.f64(fit.cost);
    h.f64(fit.optimality);
    h.u64(fit.nit as u64);
    h.u64(fit.status as u64);
    for side in fit.active_mask {
        h.i64(i64::from(side));
    }
    h.finish()
}

fn hash_non_negative_least_squares() -> [u8; 32] {
    use sidereon_core::astro::math::least_squares::nnls;

    let fit = nnls(
        &[1.0, 2.0, 3.0, -1.0, 1.0, 1.0],
        &[2.0, -3.0, 1.0],
        3,
        2,
        None,
    )
    .unwrap();
    let mut h = BitHasher::new();
    h.f64s(&fit.x);
    h.f64(fit.residual_norm);
    h.finish()
}

fn hash_dense_quadratic_program() -> [u8; 32] {
    use sidereon_core::astro::math::least_squares::{solve_dense_qp, QpOptions};

    let fit = solve_dense_qp(
        &[5.0, 1.0, 1.0, 2.0],
        &[-7.0, -4.0],
        None,
        Some((&[-1.0, -2.0], &[-2.5])),
        &[0.0; 2],
        &[f64::INFINITY; 2],
        &QpOptions::default(),
    )
    .unwrap();
    let mut h = BitHasher::new();
    h.f64s(&fit.x);
    h.f64(fit.objective);
    h.f64s(&fit.equality_multipliers);
    h.f64s(&fit.inequality_multipliers);
    h.f64s(&fit.lower_multipliers);
    h.f64s(&fit.upper_multipliers);
    h.u64(fit.steps as u64);
    h.finish()
}

fn overall_digest(entries: &[(&str, String)]) -> String {
    let mut h = BitHasher::new();
    for (name, digest) in entries {
        h.str(name);
        h.str(digest);
    }
    hex_digest(&h.finish())
}

#[test]
fn cross_platform_output_digest_matches_committed_reference() {
    let outputs: Vec<(&'static str, String)> = vec![
        ("time_scales", hex_digest(&hash_time_scales())),
        ("frames", hex_digest(&hash_frames())),
        (
            "orbit_propagation_sgp4",
            hex_digest(&hash_orbit_propagation_sgp4()),
        ),
        (
            "orbit_propagation_numerical",
            hex_digest(&hash_orbit_propagation_numerical()),
        ),
        (
            "orbit_propagation_analytic",
            hex_digest(&hash_orbit_propagation_analytic()),
        ),
        (
            "broadcast_ephemeris",
            hex_digest(&hash_broadcast_ephemeris()),
        ),
        ("precise_ephemeris", hex_digest(&hash_precise_ephemeris())),
        (
            "positioning_spp_and_media",
            hex_digest(&hash_positioning_spp_and_media()),
        ),
        ("rtk_and_lambda", hex_digest(&hash_rtk_and_lambda())),
        (
            "close_approach_and_passes",
            hex_digest(&hash_close_approach_and_passes()),
        ),
        (
            "trust_region_least_squares",
            hex_digest(&hash_trust_region_least_squares()),
        ),
        (
            "bounded_linear_least_squares",
            hex_digest(&hash_bounded_linear_least_squares()),
        ),
        (
            "non_negative_least_squares",
            hex_digest(&hash_non_negative_least_squares()),
        ),
        (
            "dense_quadratic_program",
            hex_digest(&hash_dense_quadratic_program()),
        ),
        (
            "eckstein_hechler_default_terms",
            hex_digest(&hash_eckstein_hechler_default_terms()),
        ),
        (
            "trust_region_default_step",
            hex_digest(&hash_trust_region_default_step()),
        ),
    ];

    let actual_overall = overall_digest(&outputs);
    let expected_entries: Vec<(&str, String)> = EXPECTED_OUTPUT_DIGESTS
        .iter()
        .map(|&(name, hex)| (name, hex.to_string()))
        .collect();

    assert_eq!(
        outputs.len(),
        EXPECTED_OUTPUT_DIGESTS.len(),
        "output list length mismatch"
    );

    if actual_overall != EXPECTED_OVERALL_DIGEST {
        let mut diffs = Vec::new();
        for ((name, actual), &(exp_name, expected)) in
            outputs.iter().zip(EXPECTED_OUTPUT_DIGESTS.iter())
        {
            assert_eq!(*name, exp_name);
            if actual != expected {
                diffs.push(format!("  {name}: got {actual}, expected {expected}"));
            }
        }
        panic!(
            "cross-platform determinism digest mismatch!\noverall: got {actual_overall}, expected {EXPECTED_OVERALL_DIGEST}\ndiffering outputs:\n{}",
            diffs.join("\n")
        );
    }

    assert_eq!(
        overall_digest(&expected_entries),
        EXPECTED_OVERALL_DIGEST,
        "committed overall digest does not match committed per-output digests"
    );
}

#[test]
fn embedded_egm96_table_has_lf_line_endings() {
    let bytes = sidereon_core::astro::forces::geopotential::EGM96_DEGREE_ORDER_36.as_bytes();
    assert!(
        !bytes.contains(&b'\r'),
        "EGM96_DEGREE_ORDER_36 must keep LF line endings on every checkout"
    );
    assert_eq!(bytes.len(), 56_862);
    assert_eq!(
        hex_digest(&Sha256::digest(bytes).into()),
        "084ffe7911475965bfce9653ae71827ba4b42833fcbbf2df14ad42d7383fc34c"
    );
}

#[cfg(all(sidereon_repo_tests, not(target_arch = "wasm32")))]
#[test]
fn gitattributes_preserves_embedded_and_golden_text_bytes() {
    let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root");
    let gitattributes_path = workspace_root.join(".gitattributes");
    let contents = std::fs::read_to_string(&gitattributes_path).expect("read .gitattributes");
    let rules: Vec<Vec<&str>> = contents
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| line.split_whitespace().collect())
        .collect();

    for pattern in [
        "crates/sidereon-core/src/astro/forces/egm96_to_36.txt",
        "crates/sidereon-core/src/astro/frames/iers2010/data/**",
        "crates/*/golden/**",
        "crates/*/tests/fixtures/**",
        "crates/*/tests/orbit_parameter_fit_oracle_data/**",
        "crates/*/tests/sgp4_verification.json",
        "crates/*/fixtures-generators/**",
        "fuzz/corpus/**",
    ] {
        let covered = rules
            .iter()
            .any(|tokens| tokens.first() == Some(&pattern) && tokens[1..].contains(&"-text"));
        assert!(
            covered,
            ".gitattributes must mark `{pattern}` with `-text` so Windows checkouts keep exact bytes"
        );
    }

    let checked_paths = [
        "crates/sidereon-core/src/astro/forces/egm96_to_36.txt",
        "crates/sidereon-core/src/astro/frames/iers2010/data/tab5.2a.txt",
        "crates/sidereon-core/src/astro/frames/iers2010/data/tab5.2b.txt",
        "crates/sidereon-core/src/astro/frames/iers2010/data/tab5.2d.txt",
        "crates/sidereon-core/src/astro/frames/iers2010/data/tab5.2e.txt",
        "crates/sidereon-core/src/astro/frames/iers2010/data/tab8.2ab.txt",
        "crates/sidereon-core/src/astro/frames/iers2010/data/tab8.3ab.txt",
        "crates/sidereon-core/src/astro/frames/iers2010/data/nutation-arguments.txt",
        "crates/sidereon-core/src/astro/frames/iers2010/data/celestial-order.txt",
        "crates/sidereon-core/src/astro/frames/iers2010/data/tidal-order.txt",
        "crates/sidereon-core/golden/sp3-merge-input-v1.json",
        "crates/sidereon-core/golden/sp3-terminal-record-v1.json",
        "crates/sidereon/golden/sp3-terminal-record-v1.json",
    ];
    for rel in checked_paths {
        let bytes = std::fs::read(workspace_root.join(rel))
            .unwrap_or_else(|err| panic!("read {rel}: {err}"));
        assert!(
            !bytes.contains(&b'\r'),
            "{rel} must preserve LF line endings without CR bytes"
        );
    }

    let in_git_worktree = std::process::Command::new("git")
        .arg("-C")
        .arg(workspace_root)
        .args(["rev-parse", "--is-inside-work-tree"])
        .output()
        .is_ok_and(|output| output.status.success());

    if in_git_worktree {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(workspace_root)
            .args(["check-attr", "text", "--"])
            .args(checked_paths)
            .output()
            .expect("invoke git check-attr");
        assert!(
            output.status.success(),
            "git check-attr failed with status {:?}: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        for path in checked_paths {
            let expected = format!("{path}: text: unset");
            assert!(
                stdout.lines().any(|line| line.trim() == expected),
                "expected `{expected}` from git check-attr, got:\n{stdout}"
            );
        }
    }
}

#[cfg(all(sidereon_repo_tests, not(target_arch = "wasm32")))]
#[test]
fn wasm32_ci_runner_propagates_nonzero_wasi_exit_code() {
    fn encode_uleb128(mut value: usize, out: &mut Vec<u8>) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    fn encode_sleb128(mut value: i32, out: &mut Vec<u8>) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            let done = (value == 0 && (byte & 0x40) == 0) || (value == -1 && (byte & 0x40) != 0);
            if !done {
                byte |= 0x80;
            }
            out.push(byte);
            if done {
                break;
            }
        }
    }

    fn push_str(s: &str, out: &mut Vec<u8>) {
        encode_uleb128(s.len(), out);
        out.extend_from_slice(s.as_bytes());
    }

    fn push_section(id: u8, body: &[u8], out: &mut Vec<u8>) {
        out.push(id);
        encode_uleb128(body.len(), out);
        out.extend_from_slice(body);
    }

    fn wasi_proc_exit_module(exit_code: i32) -> Vec<u8> {
        let mut wasm = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        // Type section: (i32) -> (), () -> ()
        push_section(1, &[2, 0x60, 1, 0x7f, 0, 0x60, 0, 0], &mut wasm);
        // Import section: wasi_snapshot_preview1.proc_exit : func 0
        let mut import_sec = vec![1];
        push_str("wasi_snapshot_preview1", &mut import_sec);
        push_str("proc_exit", &mut import_sec);
        import_sec.extend_from_slice(&[0x00, 0]);
        push_section(2, &import_sec, &mut wasm);
        // Function section: _start has type 1
        push_section(3, &[1, 1], &mut wasm);
        // Memory section: 1 page
        push_section(5, &[1, 0x00, 1], &mut wasm);
        // Export section: memory 0, _start func 1
        let mut export_sec = vec![2];
        push_str("memory", &mut export_sec);
        export_sec.extend_from_slice(&[0x02, 0]);
        push_str("_start", &mut export_sec);
        export_sec.extend_from_slice(&[0x00, 1]);
        push_section(7, &export_sec, &mut wasm);
        // Code section: i32.const exit_code; call 0; end
        let mut func_body = vec![0, 0x41];
        encode_sleb128(exit_code, &mut func_body);
        func_body.extend_from_slice(&[0x10, 0, 0x0b]);
        let mut code_sec = vec![1];
        encode_uleb128(func_body.len(), &mut code_sec);
        code_sec.extend_from_slice(&func_body);
        push_section(10, &code_sec, &mut wasm);
        wasm
    }

    let workspace_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root");
    let ci_yml = std::fs::read_to_string(workspace_root.join(".github/workflows/ci.yml"))
        .expect("read ci.yml");
    let (_, after_run_wasi) = ci_yml
        .split_once("run_wasi() {")
        .expect("run_wasi function in ci.yml");
    let (_, after_eval) = after_run_wasi
        .split_once("node --input-type=module -e '")
        .expect("node -e snippet in run_wasi");
    let (js_script, _) = after_eval
        .split_once("' \"$@\"")
        .expect("closing quote in run_wasi");

    assert!(
        js_script.contains("process.exitCode = wasi.start(instance)")
            || js_script.contains("returnOnExit: false"),
        "run_wasi in ci.yml must propagate the WASI exit code:\n{js_script}"
    );

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system time after epoch")
        .as_nanos();
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("sidereon-wasi-exit-{pid}-{nonce}"));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());

    for expected_code in [0_i32, 101_i32] {
        let wasm_path = dir.join(format!("exit_{expected_code}.wasm"));
        std::fs::write(&wasm_path, wasi_proc_exit_module(expected_code)).expect("write wasm");
        match std::process::Command::new("node")
            .args(["--input-type=module", "-e", js_script])
            .arg(&wasm_path)
            .output()
        {
            Ok(output) => {
                assert_eq!(
                    output.status.code(),
                    Some(expected_code),
                    "run_wasi must exit with {expected_code}, got {:?}\nstderr: {}",
                    output.status.code(),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
            Err(err) => panic!("failed to invoke node: {err}"),
        }
    }
}
