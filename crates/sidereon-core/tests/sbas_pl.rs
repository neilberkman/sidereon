//! SBAS protection-level validation provenance.
//!
//! Tier 1 uses RTCA DO-229D Appendix A UDRE/GIVE tables, Appendix A tropo and
//! obliquity forms, Appendix J airborne multipath, and DO-229 protection-level
//! K constants. Tier 2 uses Walter and Enge, "Weighted RAIM for Precision
//! Approach", ION GPS-95, as the public weighted-projection formulation, with
//! fixed hand-worked normal-matrix outputs for the reference geometry below.

use sidereon_core::araim::{AraimError, ProtectionModel};
use sidereon_core::astro::time::model::{GnssWeekTow, TimeScale};
use sidereon_core::constants::{F_L1_HZ, GPS_EPOCH_TO_J2000_S, SECONDS_PER_WEEK};
use sidereon_core::dop::{error_ellipse_2x2_unit, line_of_sight_from_az_el_deg, LineOfSight};
use sidereon_core::integrity::normal_q_inv;
use sidereon_core::sbas::{
    give_variance_m2_for_givei, sbas_prn_to_sat, udre_variance_m2_for_udrei, SbasCorrectionStore,
    SbasFastCorrections, SbasIgp, SbasIgpDelay, SbasIgpMask, SbasIonoDelays, SbasIonoGrid,
    SbasMessage, SbasPrnMask, SpareBits,
};
use sidereon_core::sbas_pl::{
    sbas_obliquity_factor, sbas_protection_levels, sigma_air_multipath_m, sigma_flt_m_for_udrei,
    sigma_tropo_m, AirborneModel, DegradationParams, ProtectionGeometry, ProtectionRow,
    SbasErrorModel, SbasKMultipliers, SbasPlError, SbasProtection, SbasSisError,
};
use sidereon_core::{GnssSatelliteId, GnssSystem, Wgs84Geodetic};

const UDRE_BITS: [u64; 14] = [
    0x3faa_9fbe_76c8_b439,
    0x3fb7_a786_c226_809d,
    0x3fc2_7bb2_fec5_6d5d,
    0x3fd2_1cac_0831_26e9,
    0x3fdd_f06f_6944_6738,
    0x3fea_9ba5_e353_f7cf,
    0x3ff4_c985_f06f_6944,
    0x3ffd_ef34_d6a1_61e5,
    0x4004_5f3b_645a_1cac,
    0x400a_9ba5_e353_f7cf,
    0x4014_c985_f06f_6944,
    0x4034_c978_d4fd_f3b6,
    0x406c_deea_4a8c_154d,
    0x40a0_3d63_d70a_3d71,
];

const GIVE_BITS: [u64; 15] = [
    0x3f81_3404_ea4a_8c15,
    0x3fa1_0cb2_95e9_e1b1,
    0x3fb3_2ca5_7a78_6c22,
    0x3fc1_096b_b98c_7e28,
    0x3fca_9c77_9a6b_50b1,
    0x3fd3_295e_9e1b_089a,
    0x3fda_147a_e147_ae14,
    0x3fe1_07c8_4b5d_cc64,
    0x3fe5_8d4f_df3b_645a,
    0x3fea_9ba5_e353_f7cf,
    0x3ff3_288c_e703_afb8,
    0x3ffd_ef34_d6a1_61e5,
    0x400a_9ba5_e353_f7cf,
    0x4034_c978_d4fd_f3b6,
    0x4067_62a4_a8c1_54ca,
];

#[test]
fn udre_and_give_tables_are_frozen_bits() {
    for (udrei, &bits) in UDRE_BITS.iter().enumerate() {
        assert_eq!(
            udre_variance_m2_for_udrei(udrei as u8)
                .expect("valid UDREI")
                .to_bits(),
            bits
        );
    }
    assert!(udre_variance_m2_for_udrei(14).is_none());
    assert!(udre_variance_m2_for_udrei(15).is_none());

    for (givei, &bits) in GIVE_BITS.iter().enumerate() {
        assert_eq!(
            give_variance_m2_for_givei(givei as u8)
                .expect("valid GIVEI")
                .to_bits(),
            bits
        );
    }
    assert!(give_variance_m2_for_givei(15).is_none());
}

#[test]
fn closed_form_error_terms_match_do229_oracles() {
    let airborne = AirborneModel::aad_a();
    let cases = [
        (
            5.0_f64,
            1.226_153_329_897_585_7,
            3.040_638_169_509_670_7,
            0.451_461_249_647_695_74,
            0.577_422_947_182_963_2,
        ),
        (
            10.0_f64,
            0.669_874_063_202_278_6,
            2.790_373_003_995_044,
            0.324_976_103_820_864_45,
            0.484_983_987_420_810_9,
        ),
        (
            90.0_f64,
            0.12,
            1.0,
            0.130_065_407_196_165_94,
            0.382_775_404_315_774_3,
        ),
    ];
    for (el_deg, tropo_m, fpp, multipath_m, air_m) in cases {
        let el = el_deg.to_radians();
        assert_abs_diff(sigma_tropo_m(el).expect("tropo"), tropo_m, 2.0e-15);
        assert_abs_diff(sbas_obliquity_factor(el).expect("mapping"), fpp, 2.0e-15);
        assert_abs_diff(
            sigma_air_multipath_m(el).expect("multipath"),
            multipath_m,
            2.0e-15,
        );
        assert_abs_diff(airborne.sigma_air_m(el).expect("air"), air_m, 2.0e-15);
    }

    let degradation = DegradationParams::none();
    assert_eq!(
        sigma_flt_m_for_udrei(0, &degradation)
            .expect("sigma flt")
            .to_bits(),
        udre_variance_m2_for_udrei(0).unwrap().sqrt().to_bits()
    );
}

#[test]
fn store_populates_give_variance_from_givei() {
    let geo = sbas_prn_to_sat(120).expect("valid SBAS source");
    let epoch = GnssWeekTow::new(TimeScale::Gpst, 2400, 0.0).expect("valid epoch");
    let mut store = SbasCorrectionStore::new();
    let mut mask = [false; 201];
    mask[0] = true;
    store
        .ingest(
            &SbasMessage::IgpMask(SbasIgpMask {
                preamble: 0x53,
                band_number: 0,
                iodi: 0,
                mask,
                reserved: SpareBits(vec![(0, 4), (0, 1)]),
            }),
            geo,
            epoch,
        )
        .expect("ingest IGP mask");
    let mut entries: [SbasIgpDelay; 15] = core::array::from_fn(|_| SbasIgpDelay::default());
    entries[0] = SbasIgpDelay {
        vertical_delay: 16,
        givei: 3,
    };
    store
        .ingest(
            &SbasMessage::IonoDelays(SbasIonoDelays {
                preamble: 0x53,
                band_number: 0,
                block_id: 0,
                iodi: 0,
                entries,
                reserved: SpareBits(vec![(0, 7)]),
            }),
            geo,
            epoch,
        )
        .expect("ingest iono");

    let grid = store.iono_grid(geo).expect("grid");
    assert_eq!(grid.igps().len(), 1);
    assert_eq!(
        grid.igps()[0].give_variance_m2.map(f64::to_bits),
        Some(give_variance_m2_for_givei(3).unwrap().to_bits())
    );
}

/// A store with G01 to G04 in its PRN mask, every band 4 grid point at GIVEI 3,
/// and a type 2 message at second 10 of week 2400 that gives G01 the UDREI
/// `g01_udrei` and the others UDREI 1, after one with UDREI 1 for all of them.
fn store_with_fast_corrections(g01_udrei: u8) -> (SbasCorrectionStore, GnssSatelliteId) {
    let geo = sbas_prn_to_sat(120).expect("valid SBAS source");
    let at = |tow_s| GnssWeekTow::new(TimeScale::Gpst, 2400, tow_s).expect("valid epoch");
    let mut store = SbasCorrectionStore::new();
    let mut mask = [false; 210];
    mask[..4].fill(true);
    let messages = [SbasMessage::PrnMask(SbasPrnMask {
        preamble: 0x53,
        iodp: 1,
        mask,
        reserved: SpareBits::new(),
    })]
    .into_iter()
    .chain([SbasMessage::IgpMask(SbasIgpMask {
        preamble: 0x53,
        band_number: 4,
        iodi: 0,
        mask: [true; 201],
        reserved: SpareBits(vec![(0, 4), (0, 1)]),
    })])
    .chain((0..14).map(|block_id| {
        SbasMessage::IonoDelays(SbasIonoDelays {
            preamble: 0x53,
            band_number: 4,
            block_id,
            iodi: 0,
            entries: core::array::from_fn(|_| SbasIgpDelay {
                vertical_delay: 16,
                givei: 3,
            }),
            reserved: SpareBits(vec![(0, 7)]),
        })
    }));
    for message in messages {
        store.ingest(&message, geo, at(10.0)).expect("ingest");
    }
    for (tow_s, udrei0) in [(9.0, 1), (10.0, g01_udrei)] {
        let mut udrei = [1; 13];
        udrei[0] = udrei0;
        let fast = SbasMessage::FastCorrections(SbasFastCorrections {
            preamble: 0x53,
            message_type: 2,
            iodf: 0,
            iodp: 1,
            prc: [0; 13],
            udrei,
            reserved: SpareBits::new(),
        });
        store.ingest(&fast, geo, at(tow_s)).expect("ingest fast");
    }
    (store, geo)
}

/// The protection-level error model follows DO-229, not RTKLIB: a fast
/// correction is fresh under the store's staleness policy, 360 s by default, and
/// not only for the 30 s RTKLIB `MAXSBSAGEF` that the corrected ephemeris applies.
/// A satellite whose latest fast correction carries UDREI 15 is refused.
#[test]
fn error_model_keeps_fast_corrections_to_the_store_policy() {
    let geometry = geometry_from_az_el(&[(90.0, 60.0), (270.0, 60.0), (0.0, 30.0), (180.0, 30.0)]);
    let build = |store: &SbasCorrectionStore, geo, tow_s: f64| {
        SbasErrorModel::from_store(
            store,
            geo,
            &geometry,
            &AirborneModel::aad_a(),
            2400.0 * SECONDS_PER_WEEK + tow_s - GPS_EPOCH_TO_J2000_S,
            &DegradationParams::none(),
        )
    };
    let (store, geo) = store_with_fast_corrections(1);
    for tow_s in [10.0, 40.0, 41.0, 200.0, 370.0] {
        assert!(build(&store, geo, tow_s).is_ok(), "{tow_s} s");
    }
    assert!(build(&store, geo, 370.5).is_err());

    let (withdrawn, geo) = store_with_fast_corrections(15);
    assert!(build(&withdrawn, geo, 11.0).is_err());
}

/// A PRN mask under a new IODP that leaves G04 out: G04 has no fast correction
/// while that mask is active, so a geometry with G04 is refused, and one with
/// G01 to G03, which keep their slots, still has its model. A mask that lists
/// G04 again gives it back its correction.
#[test]
fn error_model_refuses_a_satellite_the_active_prn_mask_leaves_out() {
    let all = geometry_from_az_el(&[(90.0, 60.0), (270.0, 60.0), (0.0, 30.0), (180.0, 30.0)]);
    let kept = geometry_from_az_el(&[(90.0, 60.0), (270.0, 60.0), (0.0, 30.0)]);
    let epoch_j2000_s = 2400.0 * SECONDS_PER_WEEK + 12.0 - GPS_EPOCH_TO_J2000_S;
    let build = |store: &SbasCorrectionStore, geo, geometry: &ProtectionGeometry| {
        SbasErrorModel::from_store(
            store,
            geo,
            geometry,
            &AirborneModel::aad_a(),
            epoch_j2000_s,
            &DegradationParams::none(),
        )
    };
    let prn_mask = |iodp, satellites: usize| {
        let mut mask = [false; 210];
        mask[..satellites].fill(true);
        SbasMessage::PrnMask(SbasPrnMask {
            preamble: 0x53,
            iodp,
            mask,
            reserved: SpareBits::new(),
        })
    };
    let at = |tow_s| GnssWeekTow::new(TimeScale::Gpst, 2400, tow_s).expect("valid epoch");
    let (mut store, geo) = store_with_fast_corrections(1);
    assert!(build(&store, geo, &all).is_ok());
    store
        .ingest(&prn_mask(2, 3), geo, at(11.0))
        .expect("ingest");
    assert!(build(&store, geo, &all).is_err());
    assert!(build(&store, geo, &kept).is_ok());
    store
        .ingest(&prn_mask(3, 4), geo, at(11.5))
        .expect("ingest");
    assert!(build(&store, geo, &all).is_ok());
}

#[test]
fn variance_at_ipp_uses_bilinear_weights() {
    let grid = SbasIonoGrid::new(
        vec![
            igp(-5.0, -5.0, 1.0),
            igp(-5.0, 5.0, 2.0),
            igp(5.0, -5.0, 3.0),
            igp(5.0, 5.0, 4.0),
        ],
        0,
    );
    assert_abs_diff(grid.variance_at_ipp(0.0, 0.0).expect("variance"), 2.5, 0.0);
    assert_abs_diff(
        grid.variance_at_ipp(-2.5, 2.5).expect("variance"),
        2.25,
        0.0,
    );
}

#[test]
fn k_multipliers_are_pinned_to_mops_constants() {
    assert_eq!(
        SbasKMultipliers::PRECISION_APPROACH.k_h.to_bits(),
        6.0_f64.to_bits()
    );
    assert_eq!(
        SbasKMultipliers::PRECISION_APPROACH.k_v.to_bits(),
        5.33_f64.to_bits()
    );
    assert_eq!(
        SbasKMultipliers::EN_ROUTE_NPA.k_h.to_bits(),
        6.18_f64.to_bits()
    );
    assert_eq!(
        SbasKMultipliers::EN_ROUTE_NPA.k_v.to_bits(),
        5.33_f64.to_bits()
    );
    // SciPy 1.18 norm.isf(5e-8), Cephes -ndtri.
    assert_eq!(
        normal_q_inv(5.0e-8).unwrap().to_bits(),
        0x4015_4e90_b4db_5fac
    );
    assert_abs_diff(normal_q_inv(5.0e-8).unwrap(), 5.33, 0.003_28);
    let rayleigh = libm::sqrt(-2.0 * libm::log(5.0e-9_f64));
    assert_abs_diff(rayleigh, 6.182_851_756_998_919, 1.0e-12);
    assert_abs_diff(rayleigh, SbasKMultipliers::EN_ROUTE_NPA.k_h, 0.003);
}

/// The netlib reference of `fixtures-generators/generate_sbas_protection.py`:
/// NumPy's DGESV gain, the DGEMM ENU projection and covariance, and DSYEVD for
/// the horizontal block, with an mpmath value and derived bound per output.
const NETLIB_REFERENCE: &str = include_str!("fixtures/sbas_protection_netlib.json");

const CLOCK_SYSTEMS: [GnssSystem; 3] = [GnssSystem::Gps, GnssSystem::Galileo, GnssSystem::BeiDou];

const K_SETS: [(&str, SbasKMultipliers); 2] = [
    ("precision_approach", SbasKMultipliers::PRECISION_APPROACH),
    ("en_route_npa", SbasKMultipliers::EN_ROUTE_NPA),
];

const OUTPUT_FIELDS: [&str; 7] = [
    "hpl_m",
    "vpl_m",
    "d_major_m",
    "sigma_u_m",
    "d_east_m",
    "d_north_m",
    "d_en_m2",
];

struct ReferenceCase {
    name: String,
    geometry: ProtectionGeometry,
    model: SbasErrorModel,
    sigmas_m: Vec<f64>,
    record: serde_json::Value,
}

impl ReferenceCase {
    /// The seven recorded outputs for one K set.
    fn expected(&self, k_set: &str) -> SbasProtection {
        let outputs = &self.record["outputs"];
        SbasProtection {
            hpl_m: hex_value(&outputs[format!("hpl_m.{k_set}")]),
            vpl_m: hex_value(&outputs[format!("vpl_m.{k_set}")]),
            d_major_m: hex_value(&outputs["d_major_m"]),
            sigma_u_m: hex_value(&outputs["sigma_u_m"]),
            d_east_m: hex_value(&outputs["d_east_m"]),
            d_north_m: hex_value(&outputs["d_north_m"]),
            d_en_m2: hex_value(&outputs["d_en_m2"]),
        }
    }

    /// The mpmath value, rounded once to binary64, and the derived bound of
    /// one recorded output.
    fn independent(&self, output: &str) -> (f64, f64) {
        let check = &self.record["independent"][output];
        let exact = check["exact"]
            .as_str()
            .expect("decimal")
            .parse::<f64>()
            .expect("decimal");
        (exact, hex_value(&check["bound"]))
    }
}

fn hex_value(bits: &serde_json::Value) -> f64 {
    f64::from_bits(u64::from_str_radix(bits.as_str().expect("hex bits"), 16).expect("hex bits"))
}

fn hex_values(row: &serde_json::Value) -> Vec<f64> {
    row.as_array()
        .expect("array")
        .iter()
        .map(hex_value)
        .collect()
}

fn reference_cases(group: &str) -> Vec<ReferenceCase> {
    let doc: serde_json::Value = serde_json::from_str(NETLIB_REFERENCE).expect("fixture");
    for (name, k) in K_SETS {
        let recorded = &doc["provenance"]["k_sets"][name];
        assert_eq!(hex_value(&recorded["k_h"]).to_bits(), k.k_h.to_bits());
        assert_eq!(hex_value(&recorded["k_v"]).to_bits(), k.k_v.to_bits());
    }
    doc[group]
        .as_array()
        .expect("cases")
        .iter()
        .map(|record| {
            let inputs = &record["inputs"];
            let n_clocks = inputs["n_clocks"].as_u64().expect("clock count") as usize;
            let receiver = Wgs84Geodetic::new(
                hex_value(&inputs["lat_rad"]),
                hex_value(&inputs["lon_rad"]),
                0.0,
            )
            .expect("receiver");
            let rows = inputs["los_ecef"]
                .as_array()
                .expect("rows")
                .iter()
                .map(hex_values)
                .zip(inputs["clock_index"].as_array().expect("clock columns"))
                .zip(hex_values(&inputs["elevation_rad"]))
                .enumerate()
                .map(|(idx, ((los, clock), elevation_rad))| ProtectionRow {
                    id: gps((idx + 1) as u8),
                    line_of_sight: LineOfSight::new(los[0], los[1], los[2]),
                    system: CLOCK_SYSTEMS[clock.as_u64().expect("clock column") as usize],
                    elevation_rad,
                })
                .collect();
            let sigmas_m = hex_values(&inputs["sigma_m"]);
            let model = model_from_sigmas(&sigmas_m);
            // The model's root-sum-square sigma is the recorded sigma.
            for (row, sigma_m) in model.rows.iter().zip(&sigmas_m) {
                assert_eq!(row.sigma_m().expect("sigma").to_bits(), sigma_m.to_bits());
            }
            ReferenceCase {
                name: record["name"].as_str().expect("name").to_owned(),
                geometry: ProtectionGeometry {
                    rows,
                    receiver,
                    clock_systems: CLOCK_SYSTEMS[..n_clocks].to_vec(),
                    ut1_degraded: None,
                },
                model,
                sigmas_m,
                record: record.clone(),
            }
        })
        .collect()
}

fn output(pl: &SbasProtection, field: &str) -> f64 {
    match field {
        "hpl_m" => pl.hpl_m,
        "vpl_m" => pl.vpl_m,
        "d_major_m" => pl.d_major_m,
        "sigma_u_m" => pl.sigma_u_m,
        "d_east_m" => pl.d_east_m,
        "d_north_m" => pl.d_north_m,
        "d_en_m2" => pl.d_en_m2,
        _ => unreachable!("unknown output {field}"),
    }
}

/// Every output whose bits differ from the reference.
fn differing_outputs(actual: &SbasProtection, expected: &SbasProtection) -> Vec<&'static str> {
    OUTPUT_FIELDS
        .into_iter()
        .filter(|field| output(actual, field).to_bits() != output(expected, field).to_bits())
        .collect()
}

#[test]
fn ordinary_protection_levels_match_netlib_reference() {
    let cases = reference_cases("ordinary");
    assert_eq!(cases.len(), 6);
    for case in &cases {
        // The recorded rows are the crate's azimuth and elevation rows.
        let az_el = case.record["inputs"]["az_el_deg"]
            .as_array()
            .expect("az/el");
        for (row, az_el) in case.geometry.rows.iter().zip(az_el) {
            let [az_deg, el_deg] = [0, 1].map(|i| {
                az_el[i]
                    .as_str()
                    .expect("degrees")
                    .parse::<f64>()
                    .expect("degrees")
            });
            let los = line_of_sight_from_az_el_deg(az_deg, el_deg, case.geometry.receiver)
                .expect("line of sight");
            assert_eq!(
                [los.e_x, los.e_y, los.e_z].map(f64::to_bits),
                [
                    row.line_of_sight.e_x,
                    row.line_of_sight.e_y,
                    row.line_of_sight.e_z
                ]
                .map(f64::to_bits),
                "{} row at {az_deg}/{el_deg}",
                case.name
            );
        }
        for (k_set, k) in K_SETS {
            let pl = sbas_protection_levels(&case.geometry, &case.model, k)
                .unwrap_or_else(|err| panic!("{} {k_set}: {err:?}", case.name));
            let expected = case.expected(k_set);
            assert!(
                differing_outputs(&pl, &expected).is_empty(),
                "{} {k_set}: {pl:?} != {expected:?}",
                case.name
            );
        }
    }
}

/// Two opposed pairs at 60 and 30 degrees: the binary64 rows leave an
/// east-north covariance of about -2e-16 m^2, and the reference major axis is
/// the north sigma.
#[test]
fn opposed_pairs_major_axis_is_the_north_sigma() {
    let case = reference_cases("ordinary")
        .into_iter()
        .find(|case| case.name == "four_rows_opposed")
        .expect("four-row case");
    let pl = sbas_protection_levels(
        &case.geometry,
        &case.model,
        SbasKMultipliers::PRECISION_APPROACH,
    )
    .expect("protection");
    assert_eq!(pl.d_en_m2.to_bits(), 0xbcad_6a3f_aa77_4408);
    assert!(pl.d_north_m > pl.d_east_m);
    assert_eq!(pl.d_major_m.to_bits(), pl.d_north_m.to_bits());
}

/// The fifty correlated pairs: rows along +-x and +-z with 1e-8 m sigmas and
/// along +-y with sigmas b1 and b2 at 45 degrees latitude and longitude. Each
/// pair and K set is evaluated from its binary64 inputs and compared with its
/// own reference bits; the reference stays within its mpmath bound.
#[test]
fn correlated_axis_pairs_match_netlib_reference() {
    let cases = reference_cases("correlated");
    assert_eq!(cases.len(), 50);
    let axes = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let mut differing = Vec::new();
    let mut negative_det_count = 0usize;
    for (idx, case) in cases.iter().enumerate() {
        let b1 = 10.0 + (idx % 10) as f64;
        let b2 = 17.0 + (idx / 10) as f64 * 2.0;
        assert_eq!(
            case.sigmas_m
                .iter()
                .map(|sigma| sigma.to_bits())
                .collect::<Vec<_>>(),
            [1.0e-8, 1.0e-8, 1.0e-8, 1.0e-8, b1, b2].map(f64::to_bits)
        );
        assert_eq!(
            case.geometry.receiver.lat_rad.to_bits(),
            45.0_f64.to_radians().to_bits()
        );
        assert_eq!(
            case.geometry.receiver.lon_rad.to_bits(),
            45.0_f64.to_radians().to_bits()
        );
        for (row, axis) in case.geometry.rows.iter().zip(axes) {
            let los = row.line_of_sight;
            assert_eq!(
                [los.e_x, los.e_y, los.e_z].map(f64::to_bits),
                axis.map(f64::to_bits)
            );
        }

        for (k_set, k) in K_SETS {
            let pl = sbas_protection_levels(&case.geometry, &case.model, k)
                .unwrap_or_else(|err| panic!("pair ({b1}, {b2}) {k_set} failed: {err:?}"));
            let fields = differing_outputs(&pl, &case.expected(k_set));
            if !fields.is_empty() {
                differing.push(format!("pair ({b1}, {b2}) {k_set}: {fields:?}"));
            }
            for field in OUTPUT_FIELDS {
                let key = match field {
                    "hpl_m" | "vpl_m" => format!("{field}.{k_set}"),
                    _ => field.to_owned(),
                };
                // One unit in the last place covers rounding the mpmath
                // value to binary64.
                let (exact, bound) = case.independent(&key);
                let value = output(&case.expected(k_set), field);
                let slack = f64::from_bits(exact.abs().to_bits() + 1) - exact.abs();
                assert!(
                    (value - exact).abs() <= bound + slack,
                    "pair ({b1}, {b2}) {key}: {value:e} is outside {exact:e} +- {bound:e}"
                );
            }
            if k_set == "precision_approach"
                && error_ellipse_2x2_unit([
                    [pl.d_east_m * pl.d_east_m, pl.d_en_m2],
                    [pl.d_en_m2, pl.d_north_m * pl.d_north_m],
                ])
                .is_err()
            {
                negative_det_count += 1;
            }
        }
    }
    assert!(differing.is_empty(), "{}", differing.join("\n"));
    assert!(
        negative_det_count > 0,
        "test sweep must exercise negative formed 2x2 determinants"
    );
}

/// Scaling the major axis of a pair and its HPL together keeps HPL equal to
/// K_H times the axis, and the per-pair comparison still refuses it.
#[test]
fn correlated_pair_check_refuses_a_scaled_axis_and_hpl() {
    let case = &reference_cases("correlated")[7];
    let k = SbasKMultipliers::PRECISION_APPROACH;
    let pl = sbas_protection_levels(&case.geometry, &case.model, k).expect("protection");
    let expected = case.expected("precision_approach");
    assert!(differing_outputs(&pl, &expected).is_empty());

    let d_major_m = f64::from_bits(pl.d_major_m.to_bits() + 1);
    let scaled = SbasProtection {
        d_major_m,
        hpl_m: k.k_h * d_major_m,
        ..pl
    };
    assert_eq!(scaled.hpl_m.to_bits(), (k.k_h * scaled.d_major_m).to_bits());
    assert_ne!(scaled.hpl_m.to_bits(), pl.hpl_m.to_bits());
    assert_eq!(
        differing_outputs(&scaled, &expected),
        ["hpl_m", "d_major_m"]
    );
}

/// A supplied sigma of 1e200 m squares to infinity, so its weight is zero.
/// The reference forms zero times infinity in the range covariance and has
/// no finite output; the crate leaves the row out. The row's exact weight is
/// 1e-400 m^-2, which moves the exact covariance by less than 1e-390 of
/// itself, so the five-row reference outputs, which lie within their
/// recorded bounds of the five-row exact values, are also the six-row
/// result.
#[test]
fn overflowing_sigma_row_leaves_the_five_row_reference_outputs() {
    let case = reference_cases("ordinary")
        .into_iter()
        .find(|case| case.name == "five_rows_weighted")
        .expect("five-row case");
    let mut geometry = case.geometry.clone();
    geometry.rows.push(ProtectionRow {
        id: gps(6),
        line_of_sight: line_of_sight_from_az_el_deg(200.0, 40.0, geometry.receiver)
            .expect("line of sight"),
        system: GnssSystem::Gps,
        elevation_rad: 40.0_f64.to_radians(),
    });
    let mut sigmas_m = case.sigmas_m.clone();
    sigmas_m.push(1.0e200);
    assert_eq!(1.0e200_f64 * 1.0e200, f64::INFINITY);
    let model = SuppliedSigmas(sigmas_m);
    for (k_set, k) in K_SETS {
        let pl = sbas_protection_levels(&geometry, &model, k).expect("protection");
        assert!(
            differing_outputs(&pl, &case.expected(k_set)).is_empty(),
            "{k_set}: {pl:?}"
        );
    }
}

/// A repeated row leaves four rows of rank three for the four states. The
/// rounded normal matrix of these rows still has four positive Cholesky
/// pivots.
#[test]
fn repeated_row_geometry_is_insufficient() {
    let geometry =
        geometry_from_az_el(&[(10.0, 20.0), (130.0, 40.0), (250.0, 65.0), (250.0, 65.0)]);
    let model = model_from_sigmas(&[1.0, 1.0, 2.0, 2.0]);
    assert_eq!(
        sbas_protection_levels(&geometry, &model, SbasKMultipliers::PRECISION_APPROACH),
        Err(SbasPlError::InsufficientGeometry)
    );
}

fn geometry_from_az_el(az_el_deg: &[(f64, f64)]) -> ProtectionGeometry {
    let receiver = receiver();
    let rows = az_el_deg
        .iter()
        .enumerate()
        .map(|(idx, &(az_deg, el_deg))| ProtectionRow {
            id: gps((idx + 1) as u8),
            line_of_sight: line_of_sight_from_az_el_deg(az_deg, el_deg, receiver)
                .expect("valid az/el"),
            system: GnssSystem::Gps,
            elevation_rad: el_deg.to_radians(),
        })
        .collect();
    ProtectionGeometry {
        rows,
        receiver,
        clock_systems: vec![GnssSystem::Gps],
        ut1_degraded: None,
    }
}

/// Range sigmas supplied directly, one per geometry row in PRN order.
struct SuppliedSigmas(Vec<f64>);

impl ProtectionModel for SuppliedSigmas {
    fn sigma_int_m(&self, row: &ProtectionRow) -> Result<f64, AraimError> {
        self.0
            .get(usize::from(row.id.prn) - 1)
            .copied()
            .ok_or(AraimError::InvalidIsm)
    }

    fn sigma_acc_m(&self, row: &ProtectionRow) -> Result<f64, AraimError> {
        self.sigma_int_m(row)
    }
}

fn model_from_sigmas(sigmas_m: &[f64]) -> SbasErrorModel {
    let rows = sigmas_m
        .iter()
        .enumerate()
        .map(|(idx, &sigma_flt_m)| SbasSisError {
            id: gps((idx + 1) as u8),
            sigma_flt_m,
            sigma_uire_m: 0.0,
            sigma_air_m: 0.0,
            sigma_tropo_m: 0.0,
        })
        .collect();
    SbasErrorModel::new(rows)
}

fn igp(lat_deg: f64, lon_deg: f64, give_variance_m2: f64) -> SbasIgp {
    SbasIgp {
        lat_deg,
        lon_deg,
        vertical_delay_m: 0.0,
        give_variance_m2: Some(give_variance_m2),
        t0_j2000_s: 0.0,
    }
}

fn gps(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS satellite")
}

fn receiver() -> Wgs84Geodetic {
    Wgs84Geodetic::new(0.0, 0.0, 0.0).expect("valid receiver")
}

fn assert_abs_diff(left: f64, right: f64, tol: f64) {
    assert!(
        (left - right).abs() <= tol,
        "left={left:.17e} right={right:.17e} diff={:.17e} tol={tol:.17e}",
        (left - right).abs()
    );
}

/// The terms of DO-229: the factor multiplies the UDRE sigma, and the degradation terms
/// are added to it with `rss_udre` false. UDREI 5 has a variance of 0.8315 m2. The
/// expected values are the decimal sums.
#[test]
fn degradation_terms_are_added_to_the_scaled_udre_sigma() {
    let sigma_udre = 0.8315_f64.sqrt();
    let terms = DegradationParams {
        delta_udre: 3.0,
        eps_fc_m: 0.5,
        eps_rrc_m: 0.25,
        eps_ltc_m: 1.0,
        eps_er_m: 2.0,
        ..DegradationParams::none()
    };
    let sigma = |degradation| sigma_flt_m_for_udrei(5, &degradation).expect("sigma");
    assert_abs_diff(sigma(terms), 3.0 * sigma_udre + 3.75, 1.0e-14);
    let squared = DegradationParams {
        rss_udre: true,
        ..terms
    };
    let expected = (9.0 * 0.8315_f64 + 0.25 + 0.0625 + 1.0 + 4.0).sqrt();
    assert_abs_diff(sigma(squared), expected, 1.0e-14);
    // One term alone is added too: with a root sum square it gave 1.3533 m.
    let one = DegradationParams {
        eps_fc_m: 1.0,
        ..DegradationParams::none()
    };
    assert_abs_diff(sigma(one), 1.911_866_218_257_919_6, 1.0e-14);
    for value in [f64::MAX, f64::INFINITY, f64::NAN, -1.0] {
        let out_of_range = DegradationParams {
            eps_fc_m: value,
            eps_er_m: value,
            ..DegradationParams::none()
        };
        assert_eq!(sigma_flt_m_for_udrei(5, &out_of_range), None, "{value}");
    }
}

/// The ionospheric term is added to the GIVE sigma of the grid points and then takes
/// the obliquity factor. All points have GIVEI 3, so the interpolated sigma is theirs.
#[test]
fn the_ionospheric_term_takes_the_obliquity_factor() {
    let geometry = geometry_from_az_el(&[(90.0, 60.0), (270.0, 60.0), (0.0, 30.0), (180.0, 30.0)]);
    let (store, geo) = store_with_fast_corrections(1);
    let build = |degradation: &DegradationParams| {
        SbasErrorModel::from_store(
            &store,
            geo,
            &geometry,
            &AirborneModel::aad_a(),
            2400.0 * SECONDS_PER_WEEK + 11.0 - GPS_EPOCH_TO_J2000_S,
            degradation,
        )
        .expect("model")
    };
    let none = build(&DegradationParams::none());
    let degraded = build(&DegradationParams {
        eps_iono_m: 1.5,
        ..DegradationParams::none()
    });
    let sigma_give = give_variance_m2_for_givei(3).expect("GIVE").sqrt();
    for ((row, before), after) in geometry.rows.iter().zip(&none.rows).zip(&degraded.rows) {
        let factor = sbas_obliquity_factor(row.elevation_rad).expect("factor");
        assert_abs_diff(before.sigma_uire_m, factor * sigma_give, 1.0e-13);
        assert_abs_diff(after.sigma_uire_m, factor * (sigma_give + 1.5), 1.0e-13);
        assert_eq!(after.sigma_flt_m.to_bits(), before.sigma_flt_m.to_bits());
    }
}

/// A root sum square within the range of binary64 is given where the squares are beyond
/// it. The variance of UDREI 5 is 0.8315 m2, its root 0.911866218257919569... The other
/// terms are too small to count.
#[test]
fn the_root_sum_square_keeps_its_range() {
    let sigma = |delta_udre, eps_fc_m, eps_er_m| {
        sigma_flt_m_for_udrei(
            5,
            &DegradationParams {
                delta_udre,
                eps_fc_m,
                eps_er_m,
                rss_udre: true,
                ..DegradationParams::none()
            },
        )
    };
    for (delta_udre, eps_fc_m, eps_er_m, expected) in [
        (1.0e200, 0.0, 0.0, 9.118_662_182_579_196e199),
        (1.0e-170, 0.0, 0.0, 9.118_662_182_579_196e-171),
        (1.0, 1.0e200, 0.0, 1.0e200),
        (1.0, 3.0e200, 4.0e200, 5.0e200),
        (1.0e-200, 3.0e-170, 4.0e-170, 5.0e-170),
    ] {
        let got = sigma(delta_udre, eps_fc_m, eps_er_m).expect("sigma");
        assert!((got / expected - 1.0).abs() < 1.0e-15, "{got:e}");
    }
    assert_eq!(sigma(1.0, f64::MAX, f64::MAX), None);
}

/// The default is the case without degradation parameters, 8 m on the UDRE sigma. The
/// explicit statement that every term is zero adds nothing.
#[test]
fn the_default_adds_eight_meters_for_missing_degradation_parameters() {
    let default = DegradationParams::default();
    assert_eq!(
        default,
        DegradationParams {
            delta_udre: 1.0,
            eps_fc_m: 8.0,
            eps_rrc_m: 0.0,
            eps_ltc_m: 0.0,
            eps_er_m: 0.0,
            eps_iono_m: 0.0,
            rss_udre: false,
        }
    );
    let sigma = |degradation| sigma_flt_m_for_udrei(5, &degradation).expect("sigma");
    assert_abs_diff(sigma(default), 8.911_866_218_257_92, 1.0e-14);
    assert_abs_diff(
        sigma(DegradationParams::none()),
        0.911_866_218_257_92,
        1.0e-15,
    );
    // The factor of message types 27 and 28 multiplies the UDRE sigma alone.
    let scaled = DegradationParams {
        delta_udre: 3.0,
        ..default
    };
    assert_abs_diff(sigma(scaled), 10.735_598_654_773_76, 1.0e-14);
}

/// The GIVE sigma and the ionospheric term of a GLONASS satellite take the squared ratio
/// of the carriers, (1605.375 / 1575.42)^2 for the highest channel.
#[test]
fn glonass_satellites_take_the_squared_carrier_ratio() {
    let (mut store, geo) = store_with_fast_corrections(1);
    let epoch = GnssWeekTow::new(TimeScale::Gpst, 2400, 11.0).expect("valid epoch");
    let mut mask = [false; 210];
    // G01 and R01.
    mask[0] = true;
    mask[37] = true;
    for message in [
        SbasMessage::PrnMask(SbasPrnMask {
            preamble: 0x53,
            iodp: 2,
            mask,
            reserved: SpareBits::new(),
        }),
        SbasMessage::FastCorrections(SbasFastCorrections {
            preamble: 0x53,
            message_type: 2,
            iodf: 0,
            iodp: 2,
            prc: [0; 13],
            udrei: [1; 13],
            reserved: SpareBits::new(),
        }),
    ] {
        store.ingest(&message, geo, epoch).expect("ingest");
    }
    let mut geometry = geometry_from_az_el(&[(90.0, 60.0), (90.0, 60.0)]);
    geometry.rows[1].id = GnssSatelliteId::new(GnssSystem::Glonass, 1).expect("satellite");
    geometry.rows[1].system = GnssSystem::Glonass;
    for eps_iono_m in [0.0, 1.5] {
        let model = SbasErrorModel::from_store(
            &store,
            geo,
            &geometry,
            &AirborneModel::aad_a(),
            2400.0 * SECONDS_PER_WEEK + 12.0 - GPS_EPOCH_TO_J2000_S,
            &DegradationParams {
                eps_iono_m,
                ..DegradationParams::none()
            },
        )
        .expect("model");
        let ratio = model.rows[1].sigma_uire_m / model.rows[0].sigma_uire_m;
        assert_abs_diff(ratio, 1.038_389_485_780_159_2, 1.0e-15);
        assert_eq!(model.rows[0].sigma_flt_m, model.rows[1].sigma_flt_m);
    }
}

/// Points selected by each rule of ICAO Annex 10, 3.5.5.5.4, and refused, with the exact
/// variances of `fixtures-generators/generate_sbas_grid_points.py`.
const GRID_POINT_REFERENCE: &str = include_str!("fixtures/sbas_grid_points.json");

#[derive(serde::Deserialize)]
struct GridPointReference {
    eps_iono_m: f64,
    cases: Vec<GridPointCase>,
}

#[derive(serde::Deserialize)]
struct GridPointCase {
    name: String,
    /// Whether the points that band 9 or 10 has are in its mask, and not in that of the
    /// other band that has them.
    polar_bands: bool,
    /// Latitude, longitude, GIVEI and nine-bit delay. The GIVEI is 15 for "not monitored",
    /// 511 with a delay "do not use", and -1 for a point of a band whose delays were not
    /// sent.
    points: Vec<(i32, i32, i32, u16)>,
    lat_deg: f64,
    lon_deg: f64,
    delay_m: Option<String>,
    variance_m2: Option<String>,
    degraded_variance_m2: Option<String>,
}

/// A position of a band's mask and its point.
struct IgpLocation {
    band: u8,
    position: usize,
    lat_deg: f64,
    lon_deg: f64,
}

/// The points of every band: those a store lists for a mask of the band with every
/// position up to its last one, whose delay messages carry the position as the delay.
fn igp_locations() -> Vec<IgpLocation> {
    let geo = sbas_prn_to_sat(120).expect("valid SBAS source");
    let epoch = GnssWeekTow::new(TimeScale::Gpst, 2400, 0.0).expect("valid epoch");
    let mut locations = Vec::new();
    for (band, count) in [201, 201, 201, 201, 201, 201, 201, 201, 200, 192, 192]
        .into_iter()
        .enumerate()
    {
        let band = band as u8;
        let mut store = SbasCorrectionStore::new();
        let mask = SbasMessage::IgpMask(SbasIgpMask {
            preamble: 0x53,
            band_number: band,
            iodi: 0,
            mask: core::array::from_fn(|position| position < count),
            reserved: SpareBits(vec![(0, 4), (0, 1)]),
        });
        store.ingest(&mask, geo, epoch).expect("ingest mask");
        for block_id in 0..14_u8 {
            let delays = SbasMessage::IonoDelays(SbasIonoDelays {
                preamble: 0x53,
                band_number: band,
                block_id,
                iodi: 0,
                entries: core::array::from_fn(|index| SbasIgpDelay {
                    vertical_delay: u16::from(block_id) * 15 + index as u16,
                    givei: 3,
                }),
                reserved: SpareBits(vec![(0, 7)]),
            });
            store.ingest(&delays, geo, epoch).expect("ingest delays");
        }
        let grid = store.iono_grid(geo).expect("grid");
        assert_eq!(grid.igps().len(), count, "band {band}");
        locations.extend(grid.igps().iter().map(|point| IgpLocation {
            band,
            position: (point.vertical_delay_m / 0.125) as usize,
            lat_deg: point.lat_deg,
            lon_deg: point.lon_deg,
        }));
    }
    locations
}

/// A store with the mask and the delays of `case`, G01 to G04 in its PRN mask and fast
/// corrections at second 10 of week 2400.
fn store_with_grid(
    case: &GridPointCase,
    locations: &[IgpLocation],
) -> (SbasCorrectionStore, GnssSatelliteId) {
    let (mut store, geo) = store_with_fast_corrections(1);
    ingest_grid(&mut store, geo, case, locations);
    (store, geo)
}

/// Ingest the masks of every band of `case`, then the delays.
fn ingest_grid(
    store: &mut SbasCorrectionStore,
    geo: GnssSatelliteId,
    case: &GridPointCase,
    locations: &[IgpLocation],
) {
    let mut bands = Bands::new();
    for &(lat, lon, givei, delay) in &case.points {
        let location = locations
            .iter()
            .filter(|l| (l.lat_deg, l.lon_deg) == (f64::from(lat), f64::from(lon)))
            .max_by_key(|l| (l.band >= 9) == case.polar_bands)
            .expect("grid point");
        bands
            .entry(location.band)
            .or_default()
            .push((location.position, givei, delay));
    }
    ingest_bands(store, geo, bands);
}

/// The masked positions of each band with GIVEI and delay, as in [`GridPointCase`].
type Bands = std::collections::BTreeMap<u8, Vec<(usize, i32, u16)>>;

/// Ingest the masks of all bands, then the delays. A block of 15 points with a GIVEI of -1
/// is not sent.
fn ingest_bands(store: &mut SbasCorrectionStore, geo: GnssSatelliteId, mut bands: Bands) {
    let at = |tow_s| GnssWeekTow::new(TimeScale::Gpst, 2400, tow_s).expect("valid epoch");
    // No points in band 4 unless stated: `store_with_fast_corrections` has delays there.
    bands.entry(4).or_default();
    for (&band_number, points) in &mut bands {
        points.sort_unstable();
        let mut mask = [false; 201];
        for &(position, _, _) in points.iter() {
            mask[position] = true;
        }
        let message = SbasMessage::IgpMask(SbasIgpMask {
            preamble: 0x53,
            band_number,
            iodi: 1,
            mask,
            reserved: SpareBits(vec![(0, 4), (0, 1)]),
        });
        store.ingest(&message, geo, at(10.0)).expect("ingest mask");
    }
    for (&band_number, points) in &bands {
        for (block, points) in points.chunks(15).enumerate() {
            if points.iter().any(|&(_, givei, _)| givei < 0) {
                assert!(points.iter().all(|&(_, givei, _)| givei < 0));
                continue;
            }
            let entries = core::array::from_fn(|index| match points.get(index) {
                None => SbasIgpDelay::default(),
                Some(&(_, givei, vertical_delay)) => SbasIgpDelay {
                    vertical_delay,
                    givei: if givei == 511 { 3 } else { givei as u8 },
                },
            });
            let message = SbasMessage::IonoDelays(SbasIonoDelays {
                preamble: 0x53,
                band_number,
                block_id: block as u8,
                iodi: 1,
                entries,
                reserved: SpareBits(vec![(0, 7)]),
            });
            store
                .ingest(&message, geo, at(10.0))
                .expect("ingest delays");
        }
    }
}

#[test]
fn grid_points_are_selected_from_the_mask() {
    let reference: GridPointReference =
        serde_json::from_str(GRID_POINT_REFERENCE).expect("fixture");
    let locations = igp_locations();
    assert_eq!(reference.cases.len(), 53);
    for case in &reference.cases {
        let name = &case.name;
        let (store, geo) = store_with_grid(case, &locations);
        let grid = store.iono_grid(geo).expect("grid");
        let expected = |value: &Option<String>| -> Option<f64> {
            value.as_ref().map(|text| text.parse().expect("decimal"))
        };
        let close = |got: Option<f64>, value: &Option<String>| match (got, expected(value)) {
            (Some(got), Some(exact)) => {
                assert!((got / exact - 1.0).abs() < 1.0e-12, "{name}: {got} {exact}");
            }
            (got, exact) => assert_eq!(got, exact, "{name}"),
        };
        for turn in [-360.0, 0.0, 360.0] {
            close(
                grid.variance_at_ipp(case.lat_deg, case.lon_deg + turn),
                &case.variance_m2,
            );
        }

        // A satellite in the zenith has its pierce point above the receiver, and the
        // obliquity factor 1.
        let receiver =
            Wgs84Geodetic::new(case.lat_deg.to_radians(), case.lon_deg.to_radians(), 0.0)
                .expect("receiver");
        let geometry = ProtectionGeometry {
            rows: vec![ProtectionRow {
                id: gps(1),
                line_of_sight: line_of_sight_from_az_el_deg(0.0, 90.0, receiver)
                    .expect("line of sight"),
                system: GnssSystem::Gps,
                elevation_rad: core::f64::consts::FRAC_PI_2,
            }],
            receiver,
            clock_systems: vec![GnssSystem::Gps],
            ut1_degraded: None,
        };
        // The delay and its variance take the same points.
        let zenith = core::f64::consts::FRAC_PI_2;
        close(
            grid.slant_delay_m(receiver, zenith, 0.0, F_L1_HZ),
            &case.delay_m,
        );
        close(
            grid.slant_variance_do229_m2(receiver, zenith, 0.0, F_L1_HZ),
            &case.variance_m2,
        );
        for (eps_iono_m, value) in [
            (0.0, &case.variance_m2),
            (reference.eps_iono_m, &case.degraded_variance_m2),
        ] {
            let model = SbasErrorModel::from_store(
                &store,
                geo,
                &geometry,
                &AirborneModel::aad_a(),
                2400.0 * SECONDS_PER_WEEK + 11.0 - GPS_EPOCH_TO_J2000_S,
                &DegradationParams {
                    eps_iono_m,
                    ..DegradationParams::none()
                },
            );
            if value.is_none() {
                assert_eq!(model, Err(SbasPlError::InvalidErrorModel), "{name}");
            }
            let sigma_m = model.ok().map(|model| model.rows[0].sigma_uire_m);
            close(sigma_m.map(|sigma_m| sigma_m * sigma_m), value);
        }

        // The points of a grid made from its points are its mask. Whether band 9 is used
        // is not visible from points that other bands have too.
        let usable = case
            .points
            .iter()
            .all(|(_, _, givei, _)| (0..15).contains(givei));
        if usable && name != "c2 no point 30 degrees apart" {
            let points = case.points.iter().map(|&(lat, lon, givei, _)| {
                let variance_m2 = give_variance_m2_for_givei(givei as u8).expect("GIVE");
                igp(f64::from(lat), f64::from(lon), variance_m2)
            });
            let listed = SbasIonoGrid::new(points.collect(), 0);
            assert_eq!(
                listed
                    .variance_at_ipp(case.lat_deg, case.lon_deg)
                    .map(f64::to_bits),
                grid.variance_at_ipp(case.lat_deg, case.lon_deg)
                    .map(f64::to_bits),
                "{name}"
            );
        }
    }
}

/// A new mask counts for the selection at once: a point it adds has no delay so far, and a
/// point it takes away is not selected.
#[test]
fn a_new_mask_changes_the_selected_points() {
    let locations = igp_locations();
    let case = |points: Vec<(i32, i32, i32, u16)>| GridPointCase {
        name: "new mask".to_string(),
        polar_bands: false,
        points,
        lat_deg: 21.0,
        lon_deg: 1.0,
        delay_m: None,
        variance_m2: None,
        degraded_variance_m2: None,
    };
    let three = vec![(20, 0, 5, 16), (25, 0, 5, 16), (20, 5, 5, 16)];
    let (mut store, geo) = store_with_grid(&case(three.clone()), &locations);
    let variance = |store: &SbasCorrectionStore| {
        store
            .iono_grid(geo)
            .expect("grid")
            .variance_at_ipp(21.0, 1.0)
    };
    assert_abs_diff(variance(&store).expect("variance"), 0.2994, 1.0e-15);
    let mut set_mask = |points: &[(f64, f64)]| {
        let mut mask = [false; 201];
        for location in locations.iter().filter(|l| l.band == 4) {
            mask[location.position] = points.contains(&(location.lat_deg, location.lon_deg));
        }
        let message = SbasMessage::IgpMask(SbasIgpMask {
            preamble: 0x53,
            band_number: 4,
            iodi: 2,
            mask,
            reserved: SpareBits(vec![(0, 4), (0, 1)]),
        });
        let epoch = GnssWeekTow::new(TimeScale::Gpst, 2400, 11.0).expect("valid epoch");
        store.ingest(&message, geo, epoch).expect("ingest mask");
        variance(&store)
    };
    let points = [(20.0, 0.0), (25.0, 0.0), (20.0, 5.0), (25.0, 5.0)];
    // The added point is the last of the mask, so the others keep their delays.
    assert_eq!(set_mask(&points), None);
    assert!(set_mask(&points[..3]).is_some());
    assert_eq!(set_mask(&points[..2]), None);
}

/// The first delay message makes the grid, which then knows the masks of all bands sent
/// before it. The points at 25 W are in band 3 and those at 20 W in band 4.
#[test]
fn the_first_delays_keep_the_masks_of_the_other_bands() {
    let geo = sbas_prn_to_sat(120).expect("valid SBAS source");
    let mut store = SbasCorrectionStore::new();
    let case = GridPointCase {
        name: "two bands".to_string(),
        polar_bands: false,
        points: vec![
            (20, -25, 5, 16),
            (25, -25, 5, 16),
            (20, -20, 5, 16),
            (25, -20, 5, 16),
        ],
        lat_deg: 22.5,
        lon_deg: -22.5,
        delay_m: None,
        variance_m2: None,
        degraded_variance_m2: None,
    };
    ingest_grid(&mut store, geo, &case, &igp_locations());
    let grid = store.iono_grid(geo).expect("grid");
    let variance_m2 = grid.variance_at_ipp(case.lat_deg, case.lon_deg);
    assert_abs_diff(variance_m2.expect("variance"), 0.2994, 1.0e-15);
}

/// The delay and the protection level take the same grid points and weights. Every point of
/// a store is of one of two kinds, 0 m with GIVEI 0 or 1 m with GIVEI 14, so the delay says
/// which points were taken, and the variance follows from it. Masks, unusable points, blocks
/// not sent, receivers and look directions are random, most of them beyond 55 degrees.
#[test]
fn delays_and_protection_levels_take_the_same_grid_points() {
    let locations = igp_locations();
    let mut state = 88_172_645_463_325_252_u64;
    let mut below = move |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) % bound
    };
    let low = give_variance_m2_for_givei(0).expect("GIVE");
    let high = give_variance_m2_for_givei(14).expect("GIVE");
    let (mut given, mut refused, mut by_latitude) = (0, 0, [0; 4]);
    for round in 0..120 {
        let left_out = [0, 3, 10][round % 3];
        let polar = round % 4 != 3;
        let mut bands = Bands::new();
        for location in &locations {
            if (location.band < 9 || polar) && below(100) >= left_out {
                let kind = below(2);
                let (givei, delay) = match below(60) {
                    0 => (15, 8),
                    1 => (511, 511),
                    _ => (14 * kind as i32, 8 * kind as u16),
                };
                bands
                    .entry(location.band)
                    .or_default()
                    .push((location.position, givei, delay));
            }
        }
        for (&band, points) in &mut bands {
            points.sort_unstable();
            for block in points.chunks_mut(15) {
                // The store holds other delays of band 4.
                if below(40) == 0 && band != 4 {
                    block.iter_mut().for_each(|point| point.1 = -1);
                }
            }
        }
        let (mut store, geo) = store_with_fast_corrections(1);
        ingest_bands(&mut store, geo, bands);
        let grid = store.iono_grid(geo).expect("grid");
        for look in 0..150 {
            let mut degrees = |from: f64, to: f64| {
                from + (to - from) * below(1 << 40) as f64 / (1_u64 << 40) as f64
            };
            let latitude = if look % 3 == 0 {
                degrees(-90.0, 90.0)
            } else {
                degrees(55.0, 90.0) * if look % 2 == 0 { 1.0 } else { -1.0 }
            };
            let receiver = Wgs84Geodetic::new(
                latitude.to_radians(),
                degrees(-180.0, 180.0).to_radians(),
                degrees(0.0, 12_000.0),
            )
            .expect("receiver");
            let (azimuth_deg, elevation_deg) = (degrees(0.0, 360.0), degrees(5.0, 90.0));
            let geometry = ProtectionGeometry {
                rows: vec![ProtectionRow {
                    id: gps(1),
                    line_of_sight: line_of_sight_from_az_el_deg(
                        azimuth_deg,
                        elevation_deg,
                        receiver,
                    )
                    .expect("line of sight"),
                    system: GnssSystem::Gps,
                    elevation_rad: elevation_deg.to_radians(),
                }],
                receiver,
                clock_systems: vec![GnssSystem::Gps],
                ut1_degraded: None,
            };
            let model = SbasErrorModel::from_store(
                &store,
                geo,
                &geometry,
                &AirborneModel::aad_a(),
                2400.0 * SECONDS_PER_WEEK + 11.0 - GPS_EPOCH_TO_J2000_S,
                &DegradationParams::none(),
            );
            let (elevation, azimuth) = (elevation_deg.to_radians(), azimuth_deg.to_radians());
            let delay = grid.slant_delay_m(receiver, elevation, azimuth, F_L1_HZ);
            let variance = grid.slant_variance_do229_m2(receiver, elevation, azimuth, F_L1_HZ);
            let (Some(delay), Some(variance)) = (delay, variance) else {
                assert!(delay.is_none() && variance.is_none() && model.is_err());
                refused += 1;
                continue;
            };
            let sigma_m = model.expect("model").rows[0].sigma_uire_m;
            assert!((sigma_m * sigma_m / variance - 1.0).abs() < 1.0e-9);
            // The factor for the radius of the receiver, 6378.1363 km and its height.
            let ratio =
                (6_378.136_3 + receiver.height_m / 1000.0) / 6_728.136_3 * libm::cos(elevation);
            let factor = 1.0 / (1.0 - ratio * ratio).sqrt();
            let expected = factor * factor * low + factor * delay * (high - low);
            assert!(
                (variance / expected - 1.0).abs() < 1.0e-9,
                "{receiver:?} {azimuth_deg} {elevation_deg}: {variance:e}, delay {delay:e} gives {expected:e}"
            );
            given += 1;
            let zone = [55.0, 75.0, 85.0]
                .iter()
                .filter(|&&row| latitude.abs() > row);
            by_latitude[zone.count()] += 1;
        }
    }
    assert!(given > 5_000 && refused > 1_000, "{given} {refused}");
    assert!(
        by_latitude.iter().all(|&count| count > 300),
        "{by_latitude:?}"
    );
}

/// The error model takes the obliquity factor at the receiver's own height, as the delay
/// does: at 5 degrees and 10 km, 3.0808 where it is 3.0406 on the ground.
#[test]
fn the_receiver_height_enters_the_ionospheric_sigma() {
    let (store, geo) = store_with_fast_corrections(1);
    let sigma_give = give_variance_m2_for_givei(3).expect("GIVE").sqrt();
    for (height_m, factor) in [
        (0.0, 3.040_638_169_509_670_7),
        (10_000.0, 3.080_757_819_374_338_3),
    ] {
        let mut geometry = geometry_from_az_el(&[(0.0, 5.0)]);
        geometry.receiver.height_m = height_m;
        let model = SbasErrorModel::from_store(
            &store,
            geo,
            &geometry,
            &AirborneModel::aad_a(),
            2400.0 * SECONDS_PER_WEEK + 11.0 - GPS_EPOCH_TO_J2000_S,
            &DegradationParams::none(),
        )
        .expect("model");
        assert_abs_diff(model.rows[0].sigma_uire_m, factor * sigma_give, 1.0e-12);
    }
}
