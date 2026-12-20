//! Validation of ITRF2014-PMM and ITRF2020-PMM tectonic plate motion models.
//!
//! Pins:
//! - Published rotation poles, 1-sigma uncertainties, site counts, and WRMS
//!   from Altamimi et al. (2017), Table 1 (ITRF2014-PMM) and Altamimi et al.
//!   (2023), Tables 1 and 2 (ITRF2020-PMM and Origin Rate Bias).
//! - Bit-exact agreement with PROJ (`ITRF2014:<PLATE>`, `ITRF2020:<PLATE>`,
//!   `ITRF2020:<PLATE>_T`) generated via pyproj in
//!   `fixtures/frame_catalog/plate_motion_proj.json`.
//! - Horizontal velocity agreement against official IERS `ITRF2020_GNSS.SSC.txt`
//!   station velocities across all 13 plates of ITRF2020-PMM.

use serde::Deserialize;
use sidereon_core::dop;
use sidereon_core::frame::{itrf_to_geodetic, ItrfPositionM};
use sidereon_core::frame_catalog::{
    plate_displacement, plate_motion_origin_rate_bias, plate_motion_poles, plate_rotation_pole,
    plate_velocity, plate_velocity_enu, propagate_position_on_plate, transform,
    transform_between_epochs, FrameCatalogError, PlateMotionModel, TectonicPlate, TerrestrialFrame,
    TerrestrialPositionM, ITRF2014_PMM_POLES, ITRF2020_PMM_ORIGIN_RATE_BIAS, ITRF2020_PMM_POLES,
};

const PROJ_FIXTURE: &str = include_str!("fixtures/frame_catalog/plate_motion_proj.json");

#[derive(Deserialize)]
struct ProjFixture {
    pyproj_version: String,
    proj_version: String,
    provenance: ProjProvenance,
    cases: Vec<ProjCase>,
}

#[derive(Deserialize)]
struct ProjProvenance {
    generator: String,
    proj_library: ProjLibraryProvenance,
}

#[derive(Deserialize)]
struct ProjLibraryProvenance {
    runtime_version: String,
    compiler_flags: String,
    recorded_switch_objects_verified: usize,
}

#[derive(Deserialize)]
struct ProjCase {
    model: String,
    proj_entry: String,
    plate: String,
    station: String,
    from_epoch_year: f64,
    to_epoch_year: f64,
    input_bits: [String; 3],
    output_bits: [String; 3],
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn norm2(a: f64, b: f64) -> f64 {
    (a * a + b * b).sqrt()
}

fn parse_bits(hex: &str) -> u64 {
    let trimmed = hex.strip_prefix("0x").unwrap_or(hex);
    u64::from_str_radix(trimmed, 16).expect("hex f64 bits")
}

fn model_from_fixture(name: &str) -> PlateMotionModel {
    match name {
        "ITRF2014-PMM" => PlateMotionModel::Itrf2014Pmm,
        "ITRF2020-PMM" => PlateMotionModel::Itrf2020Pmm,
        "ITRF2020-PMM-rotation-only" => PlateMotionModel::Itrf2020PmmRotationOnly,
        other => panic!("unexpected fixture model {other}"),
    }
}

#[test]
fn proj_plate_motion_cases_match_bit_for_bit() {
    let fixture: ProjFixture = serde_json::from_str(PROJ_FIXTURE).expect("valid JSON fixture");
    assert_eq!(fixture.pyproj_version, "3.8.0");
    assert_eq!(fixture.proj_version, "9.8.1");
    assert_eq!(
        fixture.provenance.generator,
        "fixtures-generators/generate_plate_motion_proj.sh"
    );
    assert_eq!(fixture.provenance.proj_library.runtime_version, "9.8.1");
    assert_eq!(
        fixture.provenance.proj_library.compiler_flags,
        "-ffp-contract=off -fno-fast-math"
    );
    assert!(
        fixture
            .provenance
            .proj_library
            .recorded_switch_objects_verified
            > 0
    );
    assert_eq!(fixture.cases.len(), (11 + 13 + 13) * 4);

    for case in &fixture.cases {
        let model = model_from_fixture(&case.model);
        let plate: TectonicPlate = case.plate.parse().expect("valid plate code");
        let input = TerrestrialPositionM::new(
            f64::from_bits(parse_bits(&case.input_bits[0])),
            f64::from_bits(parse_bits(&case.input_bits[1])),
            f64::from_bits(parse_bits(&case.input_bits[2])),
        )
        .expect("finite input");
        let expected_bits = [
            parse_bits(&case.output_bits[0]),
            parse_bits(&case.output_bits[1]),
            parse_bits(&case.output_bits[2]),
        ];

        let moved = propagate_position_on_plate(
            input,
            plate,
            model,
            case.from_epoch_year,
            case.to_epoch_year,
        )
        .expect("propagate on plate");
        assert_eq!(
            moved.as_array().map(f64::to_bits),
            expected_bits,
            "propagate mismatch for {} ({}, {} -> {})",
            case.proj_entry,
            case.station,
            case.from_epoch_year,
            case.to_epoch_year,
        );

        let frame = model.reference_frame();
        let composed = transform_between_epochs(
            input,
            frame,
            case.from_epoch_year,
            frame,
            case.to_epoch_year,
            plate,
            model,
        )
        .expect("same-frame transform_between_epochs");
        assert_eq!(
            composed.position.as_array().map(f64::to_bits),
            expected_bits,
            "same-frame composition mismatch for {}",
            case.proj_entry,
        );
    }
}

#[test]
fn published_tables_are_pinned_and_internally_consistent() {
    // Altamimi et al. (2017), Table 1: 11 plates, 297 sites, no ORB.
    assert_eq!(ITRF2014_PMM_POLES.len(), 11);
    assert_eq!(plate_motion_poles(PlateMotionModel::Itrf2014Pmm).len(), 11);
    let sites_2014: usize = ITRF2014_PMM_POLES.iter().map(|p| p.site_count).sum();
    assert_eq!(sites_2014, 297);
    assert!(plate_motion_origin_rate_bias(PlateMotionModel::Itrf2014Pmm).is_none());
    for pole in ITRF2014_PMM_POLES {
        assert!(pole.provenance.contains("2017"));
        assert!(pole.provenance.contains("Table 1"));
        let mag_deg_per_myr = norm3(pole.omega_mas_per_year) / 3.6;
        assert!(
            (mag_deg_per_myr - pole.angular_rate_deg_per_myr).abs() < 6.0e-4,
            "ITRF2014 {:?}: computed {mag_deg_per_myr:.4} vs table {:.3}",
            pole.plate,
            pole.angular_rate_deg_per_myr,
        );
        assert!(pole.omega_sigma_mas_per_year.iter().all(|&s| s > 0.0));
        assert!(pole.angular_rate_sigma_deg_per_myr > 0.0);
        assert_eq!(pole.helmert_rates().translation_mm_per_year, [0.0; 3]);
    }

    // Altamimi et al. (2023), Tables 1 and 2: 13 plates, 518 sites, ORB present.
    assert_eq!(ITRF2020_PMM_POLES.len(), 13);
    assert_eq!(plate_motion_poles(PlateMotionModel::Itrf2020Pmm).len(), 13);
    let sites_2020: usize = ITRF2020_PMM_POLES.iter().map(|p| p.site_count).sum();
    assert_eq!(sites_2020, 518);
    let orb = plate_motion_origin_rate_bias(PlateMotionModel::Itrf2020Pmm)
        .expect("ITRF2020-PMM carries Table 2 ORB");
    assert_eq!(orb, ITRF2020_PMM_ORIGIN_RATE_BIAS);
    assert_eq!(
        orb.translation_mm_per_year.map(f64::to_bits),
        [0.37_f64, 0.35, 0.74].map(f64::to_bits)
    );
    assert_eq!(
        orb.translation_sigma_mm_per_year.map(f64::to_bits),
        [0.08_f64, 0.10, 0.09].map(f64::to_bits)
    );
    assert!(orb.provenance.contains("2023"));
    assert!(orb.provenance.contains("Table 2"));
    assert!(plate_motion_origin_rate_bias(PlateMotionModel::Itrf2020PmmRotationOnly).is_none());

    for pole in ITRF2020_PMM_POLES {
        assert!(pole.provenance.contains("2023"));
        assert!(pole.provenance.contains("Table 1"));
        let mag_deg_per_myr = norm3(pole.omega_mas_per_year) / 3.6;
        assert!(
            (mag_deg_per_myr - pole.angular_rate_deg_per_myr).abs() < 6.0e-4,
            "ITRF2020 {:?}: computed {mag_deg_per_myr:.4} vs table {:.3}",
            pole.plate,
            pole.angular_rate_deg_per_myr,
        );
        assert!(pole.omega_sigma_mas_per_year.iter().all(|&s| s > 0.0));
        assert!(pole.angular_rate_sigma_deg_per_myr > 0.0);
        assert_eq!(
            pole.helmert_rates().translation_mm_per_year,
            [0.37, 0.35, 0.74]
        );
    }

    // Amuria and Caribbean are only in ITRF2020-PMM.
    assert!(plate_rotation_pole(TectonicPlate::Amuria, PlateMotionModel::Itrf2014Pmm).is_none());
    assert!(plate_rotation_pole(TectonicPlate::Caribbean, PlateMotionModel::Itrf2014Pmm).is_none());
    assert!(plate_rotation_pole(TectonicPlate::Amuria, PlateMotionModel::Itrf2020Pmm).is_some());
    assert!(plate_rotation_pole(TectonicPlate::Caribbean, PlateMotionModel::Itrf2020Pmm).is_some());
}

struct Itrf2020Station {
    id: &'static str,
    plate: TectonicPlate,
    position_m: [f64; 3],
    observed_vel_m_per_yr: [f64; 3],
}

// Official IERS ITRF2020_GNSS.SSC.txt station coordinates (epoch 2015.0) and
// observed velocities (m/yr) for 29 stable plate-interior stations across all
// 13 plates of ITRF2020-PMM.
const STABLE_ITRF2020_STATIONS: &[Itrf2020Station] = &[
    Itrf2020Station {
        id: "DAEJ",
        plate: TectonicPlate::Amuria,
        position_m: [-3_120_042.239_3, 4_084_614.781_3, 3_764_026.814_9],
        observed_vel_m_per_yr: [-0.02630, -0.00968, -0.00983],
    },
    Itrf2020Station {
        id: "DAV1",
        plate: TectonicPlate::Antarctica,
        position_m: [486_854.577_2, 2_285_099.198_7, -5_914_955.717_0],
        observed_vel_m_per_yr: [0.00179, -0.00569, -0.00152],
    },
    Itrf2020Station {
        id: "MAW1",
        plate: TectonicPlate::Antarctica,
        position_m: [1_111_287.202_2, 2_168_911.206_6, -5_874_493.598_1],
        observed_vel_m_per_yr: [0.00224, -0.00370, -0.00041],
    },
    Itrf2020Station {
        id: "BAHR",
        plate: TectonicPlate::Arabia,
        position_m: [3_633_908.466_3, 4_425_275.646_7, 2_799_861.766_1],
        observed_vel_m_per_yr: [-0.03296, 0.00948, 0.02696],
    },
    Itrf2020Station {
        id: "SOLA",
        plate: TectonicPlate::Arabia,
        position_m: [3_992_081.602_4, 4_192_182.293_9, 2_670_424.089_8],
        observed_vel_m_per_yr: [-0.03191, 0.01257, 0.02601],
    },
    Itrf2020Station {
        id: "ALIC",
        plate: TectonicPlate::Australia,
        position_m: [-4_052_052.549_5, 4_212_836.019_6, -2_545_104.866_4],
        observed_vel_m_per_yr: [-0.03932, -0.00534, 0.05413],
    },
    Itrf2020Station {
        id: "DARW",
        plate: TectonicPlate::Australia,
        position_m: [-4_091_359.431_6, 4_684_606.496_9, -1_408_579.422_3],
        observed_vel_m_per_yr: [-0.03510, -0.01418, 0.05784],
    },
    Itrf2020Station {
        id: "TIDB",
        plate: TectonicPlate::Australia,
        position_m: [-4_460_996.783_9, 2_682_557.085_7, -3_674_442.875_2],
        observed_vel_m_per_yr: [-0.03609, 0.00039, 0.04571],
    },
    Itrf2020Station {
        id: "CN00",
        plate: TectonicPlate::Caribbean,
        position_m: [2_874_042.902_5, -5_356_829.415_1, 1_923_453.573_7],
        observed_vel_m_per_yr: [0.00583, 0.00829, 0.01501],
    },
    Itrf2020Station {
        id: "RDON",
        plate: TectonicPlate::Caribbean,
        position_m: [2_832_760.697_1, -5_406_214.605_7, 1_845_897.674_4],
        observed_vel_m_per_yr: [0.00627, 0.00865, 0.01494],
    },
    Itrf2020Station {
        id: "WTZR",
        plate: TectonicPlate::Eurasia,
        position_m: [4_075_580.396_2, 931_853.968_5, 4_801_568.234_2],
        observed_vel_m_per_yr: [-0.01593, 0.01721, 0.01006],
    },
    Itrf2020Station {
        id: "POTS",
        plate: TectonicPlate::Eurasia,
        position_m: [3_800_689.477_1, 882_077.542_7, 5_028_791.409_2],
        observed_vel_m_per_yr: [-0.01591, 0.01606, 0.00944],
    },
    Itrf2020Station {
        id: "GRAS",
        plate: TectonicPlate::Eurasia,
        position_m: [4_581_690.763_6, 556_115.021_0, 4_389_360.902_0],
        observed_vel_m_per_yr: [-0.01364, 0.01893, 0.01130],
    },
    Itrf2020Station {
        id: "IISC",
        plate: TectonicPlate::India,
        position_m: [1_337_936.060_5, 6_070_317.127_8, 1_427_877.138_5],
        observed_vel_m_per_yr: [-0.04196, 0.00177, 0.03452],
    },
    Itrf2020Station {
        id: "HYDE",
        plate: TectonicPlate::India,
        position_m: [1_208_444.171_5, 5_966_805.994_3, 1_897_077.224_4],
        observed_vel_m_per_yr: [-0.04199, -0.00268, 0.03337],
    },
    Itrf2020Station {
        id: "ISPA",
        plate: TectonicPlate::Nazca,
        position_m: [-1_881_703.023_5, -5_359_979.922_4, -2_890_599.293_8],
        observed_vel_m_per_yr: [0.06377, -0.01932, -0.00537],
    },
    Itrf2020Station {
        id: "GLPS",
        plate: TectonicPlate::Nazca,
        position_m: [-33_801.147_0, -6_377_516.528_4, -82_154.288_0],
        observed_vel_m_per_yr: [0.05076, 0.00019, 0.01009],
    },
    Itrf2020Station {
        id: "GODE",
        plate: TectonicPlate::NorthAmerica,
        position_m: [1_130_773.595_0, -4_831_253.576_6, 3_994_200.446_7],
        observed_vel_m_per_yr: [-0.01521, 0.00026, 0.00226],
    },
    Itrf2020Station {
        id: "PIE1",
        plate: TectonicPlate::NorthAmerica,
        position_m: [-1_640_917.045_7, -5_014_781.209_7, 3_575_447.045_0],
        observed_vel_m_per_yr: [-0.01419, -0.00064, -0.00517],
    },
    Itrf2020Station {
        id: "MAS1",
        plate: TectonicPlate::Nubia,
        position_m: [5_439_192.176_2, -1_522_055.301_2, 2_953_454.991_0],
        observed_vel_m_per_yr: [-0.00395, 0.01828, 0.01486],
    },
    Itrf2020Station {
        id: "HARB",
        plate: TectonicPlate::Nubia,
        position_m: [5_084_657.623_5, 2_670_325.304_7, -2_768_480.985_7],
        observed_vel_m_per_yr: [-0.00095, 0.01930, 0.01640],
    },
    Itrf2020Station {
        id: "SUTH",
        plate: TectonicPlate::Nubia,
        position_m: [5_041_274.880_3, 1_916_054.343_0, -3_397_075.785_4],
        observed_vel_m_per_yr: [0.00352, 0.01931, 0.01597],
    },
    Itrf2020Station {
        id: "MKEA",
        plate: TectonicPlate::Pacific,
        position_m: [-5_464_105.334_8, -2_495_165.763_1, 2_148_291.513_1],
        observed_vel_m_per_yr: [-0.01351, 0.06280, 0.03206],
    },
    Itrf2020Station {
        id: "KWJ1",
        plate: TectonicPlate::Pacific,
        position_m: [-6_160_880.628_4, 1_339_884.152_2, 960_810.978_2],
        observed_vel_m_per_yr: [0.02044, 0.06623, 0.02894],
    },
    Itrf2020Station {
        id: "BRAZ",
        plate: TectonicPlate::SouthAmerica,
        position_m: [4_115_014.068_8, -4_550_641.614_8, -1_741_443.835_8],
        observed_vel_m_per_yr: [-0.00106, -0.00480, 0.01218],
    },
    Itrf2020Station {
        id: "CHPI",
        plate: TectonicPlate::SouthAmerica,
        position_m: [4_164_613.892_5, -4_162_456.942_8, -2_445_028.684_4],
        observed_vel_m_per_yr: [0.00098, -0.00630, 0.01143],
    },
    Itrf2020Station {
        id: "KOUR",
        plate: TectonicPlate::SouthAmerica,
        position_m: [3_839_591.329_7, -5_059_567.566_6, 579_957.162_4],
        observed_vel_m_per_yr: [-0.00505, -0.00113, 0.01254],
    },
    Itrf2020Station {
        id: "SEY1",
        plate: TectonicPlate::Somalia,
        position_m: [3_602_870.383_3, 5_238_174.564_2, -516_275.308_3],
        observed_vel_m_per_yr: [-0.02053, 0.01391, 0.01155],
    },
    Itrf2020Station {
        id: "MAL2",
        plate: TectonicPlate::Somalia,
        position_m: [4_865_385.529_4, 4_110_717.397_7, -331_137.469_2],
        observed_vel_m_per_yr: [-0.01683, 0.02017, 0.01595],
    },
];

fn ecef_vel_to_enu(position_m: [f64; 3], velocity_m_per_yr: [f64; 3]) -> [f64; 3] {
    let itrf = ItrfPositionM::new(position_m[0], position_m[1], position_m[2]).unwrap();
    let geo = itrf_to_geodetic(itrf).unwrap();
    let rot = dop::ecef_to_enu_rotation(geo.lat_rad, geo.lon_rad);
    [
        rot[0][0] * velocity_m_per_yr[0]
            + rot[0][1] * velocity_m_per_yr[1]
            + rot[0][2] * velocity_m_per_yr[2],
        rot[1][0] * velocity_m_per_yr[0]
            + rot[1][1] * velocity_m_per_yr[1]
            + rot[1][2] * velocity_m_per_yr[2],
        rot[2][0] * velocity_m_per_yr[0]
            + rot[2][1] * velocity_m_per_yr[1]
            + rot[2][2] * velocity_m_per_yr[2],
    ]
}

#[test]
fn itrf2020_pmm_matches_official_itrf2020_station_velocities_across_all_13_plates() {
    let mut sum_sq_e_orb = 0.0;
    let mut sum_sq_n_orb = 0.0;
    let mut sum_sq_e_noorb = 0.0;
    let mut sum_sq_n_noorb = 0.0;

    for station in STABLE_ITRF2020_STATIONS {
        let pos = TerrestrialPositionM::from_array(station.position_m).unwrap();
        let obs_enu = ecef_vel_to_enu(station.position_m, station.observed_vel_m_per_yr);

        let pred_orb =
            plate_velocity_enu(pos, station.plate, PlateMotionModel::Itrf2020Pmm).unwrap();
        let pred_noorb = plate_velocity_enu(
            pos,
            station.plate,
            PlateMotionModel::Itrf2020PmmRotationOnly,
        )
        .unwrap();

        let de_mm = (obs_enu[0] - pred_orb.east_m_per_year) * 1000.0;
        let dn_mm = (obs_enu[1] - pred_orb.north_m_per_year) * 1000.0;
        // Altamimi et al. (2023) Section 3 condition (e): raw residuals < 1 mm/yr.
        assert!(
            de_mm.abs() < 1.0 && dn_mm.abs() < 1.0,
            "{} ({:?}): residual ({de_mm:+.2}, {dn_mm:+.2}) mm/yr exceeds 1 mm/yr",
            station.id,
            station.plate,
        );
        sum_sq_e_orb += de_mm * de_mm;
        sum_sq_n_orb += dn_mm * dn_mm;

        let de_noorb = (obs_enu[0] - pred_noorb.east_m_per_year) * 1000.0;
        let dn_noorb = (obs_enu[1] - pred_noorb.north_m_per_year) * 1000.0;
        sum_sq_e_noorb += de_noorb * de_noorb;
        sum_sq_n_noorb += dn_noorb * dn_noorb;
    }

    let n = STABLE_ITRF2020_STATIONS.len() as f64;
    let rms_e_orb = (sum_sq_e_orb / n).sqrt();
    let rms_n_orb = (sum_sq_n_orb / n).sqrt();
    let rms_e_noorb = (sum_sq_e_noorb / n).sqrt();
    let rms_n_noorb = (sum_sq_n_noorb / n).sqrt();

    // Matches the ~0.25 mm/yr WRMS reported in Altamimi et al. (2023), Table 1.
    assert!(rms_e_orb < 0.30, "East RMS with ORB {rms_e_orb:.3} mm/yr");
    assert!(rms_n_orb < 0.30, "North RMS with ORB {rms_n_orb:.3} mm/yr");
    // Adding Table 2 ORB significantly improves the horizontal fit (Section 4).
    assert!(rms_n_orb < rms_n_noorb);
    assert!(rms_e_orb < rms_e_noorb);

    // Deforming-zone stations deviate substantially from rigid-plate motion.
    let lhaz_pos =
        TerrestrialPositionM::new(-106_941.895_6, 5_549_269.803_1, 3_139_215.143_8).unwrap();
    let lhaz_obs = ecef_vel_to_enu(lhaz_pos.as_array(), [-0.04587, -0.00773, 0.01400]);
    let lhaz_pred = plate_velocity_enu(
        lhaz_pos,
        TectonicPlate::India,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    let lhaz_horiz_err_mm = norm2(
        lhaz_obs[0] - lhaz_pred.east_m_per_year,
        lhaz_obs[1] - lhaz_pred.north_m_per_year,
    ) * 1000.0;
    assert!(lhaz_horiz_err_mm > 15.0);

    let mate_pos =
        TerrestrialPositionM::new(4_641_949.372_9, 1_393_045.614_8, 4_133_287.607_5).unwrap();
    let mate_obs = ecef_vel_to_enu(mate_pos.as_array(), [-0.01858, 0.01903, 0.01460]);
    let mate_pred = plate_velocity_enu(
        mate_pos,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    let mate_horiz_err_mm = norm2(
        mate_obs[0] - mate_pred.east_m_per_year,
        mate_obs[1] - mate_pred.north_m_per_year,
    ) * 1000.0;
    assert!(mate_horiz_err_mm > 4.0);
}

#[test]
fn composition_with_frame_catalog_and_etrf2020_eurasia_cancellation() {
    let wtzr = TerrestrialPositionM::new(4_075_580.396_2, 931_853.968_5, 4_801_568.234_2).unwrap();

    // 1. ITRF2014@2010.0 -> ITRF2020@2025.0 via ITRF2020-PMM equals explicit 2-step.
    let composed = transform_between_epochs(
        wtzr,
        TerrestrialFrame::Itrf2014,
        2010.0,
        TerrestrialFrame::Itrf2020,
        2025.0,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    let step1 = transform(
        wtzr,
        None,
        TerrestrialFrame::Itrf2014,
        TerrestrialFrame::Itrf2020,
        2010.0,
    )
    .unwrap();
    let step2 = propagate_position_on_plate(
        step1.position,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
        2010.0,
        2025.0,
    )
    .unwrap();
    assert_eq!(
        composed.position.as_array().map(f64::to_bits),
        step2.as_array().map(f64::to_bits),
    );

    // 2. ETRF2020@2015.0 -> ETRF2020@2025.0 on Eurasia keeps WTZR fixed in ETRF2020
    // (EUREF TN1 ETRF2020 rotation rate cancels ITRF2020-PMM Eurasia rotation).
    let wtzr_etrf = transform(
        wtzr,
        None,
        TerrestrialFrame::Itrf2020,
        TerrestrialFrame::Etrf2020,
        2015.0,
    )
    .unwrap()
    .position;
    let moved_etrf_rot = transform_between_epochs(
        wtzr_etrf,
        TerrestrialFrame::Etrf2020,
        2015.0,
        TerrestrialFrame::Etrf2020,
        2025.0,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020PmmRotationOnly,
    )
    .unwrap();
    let drift_etrf_m = norm3([
        moved_etrf_rot.position.x_m - wtzr_etrf.x_m,
        moved_etrf_rot.position.y_m - wtzr_etrf.y_m,
        moved_etrf_rot.position.z_m - wtzr_etrf.z_m,
    ]);
    assert!(
        drift_etrf_m < 5.0e-4,
        "WTZR should remain fixed in ETRF2020; moved {drift_etrf_m:.6} m over 10 yr"
    );
    let etrf_vel = moved_etrf_rot.velocity.unwrap();
    let etrf_speed = norm3(etrf_vel.as_array());
    assert!(
        etrf_speed < 5.0e-5,
        "WTZR ETRF2020 speed should be near zero; got {etrf_speed:.6} m/yr"
    );

    // 3. Forward then reverse across frames and epochs recovers the input tightly.
    let fwd = transform_between_epochs(
        wtzr_etrf,
        TerrestrialFrame::Etrf2020,
        2015.0,
        TerrestrialFrame::Itrf2020,
        2025.0,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    let rev = transform_between_epochs(
        fwd.position,
        TerrestrialFrame::Itrf2020,
        2025.0,
        TerrestrialFrame::Etrf2020,
        2015.0,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    for (a, b) in rev
        .position
        .as_array()
        .into_iter()
        .zip(wtzr_etrf.as_array())
    {
        assert!(
            (a - b).abs() < 1.0e-7,
            "forward-reverse mismatch: {a} vs {b}"
        );
    }
}

#[test]
fn displacement_plate_name_lookup_and_error_handling() {
    // Explicit name lookup accepts 4-letter codes and English names (case-insensitive).
    assert_eq!(
        TectonicPlate::from_name("EURA"),
        Some(TectonicPlate::Eurasia)
    );
    assert_eq!(
        TectonicPlate::from_name(" eurasia "),
        Some(TectonicPlate::Eurasia)
    );
    assert_eq!(
        TectonicPlate::from_name("North America"),
        Some(TectonicPlate::NorthAmerica)
    );
    assert_eq!(
        TectonicPlate::from_name("north_america"),
        Some(TectonicPlate::NorthAmerica)
    );
    assert_eq!(
        TectonicPlate::from_name("AMUR"),
        Some(TectonicPlate::Amuria)
    );
    assert_eq!(
        TectonicPlate::from_name("CARB"),
        Some(TectonicPlate::Caribbean)
    );
    assert_eq!(TectonicPlate::from_name("NUBI"), Some(TectonicPlate::Nubia));
    assert_eq!(TectonicPlate::from_name("unknown"), None);
    assert!("unknown".parse::<TectonicPlate>().is_err());

    // Displacement agrees with velocity * dt and propagated position delta.
    let alic =
        TerrestrialPositionM::new(-4_052_052.549_5, 4_212_836.019_6, -2_545_104.866_4).unwrap();
    let vel = plate_velocity(
        alic,
        TectonicPlate::Australia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    let disp = plate_displacement(
        alic,
        TectonicPlate::Australia,
        PlateMotionModel::Itrf2020Pmm,
        2015.0,
        2025.0,
    )
    .unwrap();
    let moved = propagate_position_on_plate(
        alic,
        TectonicPlate::Australia,
        PlateMotionModel::Itrf2020Pmm,
        2015.0,
        2025.0,
    )
    .unwrap();
    for i in 0..3 {
        assert!((disp.as_array()[i] - vel.as_array()[i] * 10.0).abs() < 1.0e-15);
        assert!(((moved.as_array()[i] - alic.as_array()[i]) - disp.as_array()[i]).abs() < 1.0e-9);
    }

    // Unsupported plates in ITRF2014-PMM are rejected with InvalidInput.
    assert!(matches!(
        plate_velocity(alic, TectonicPlate::Amuria, PlateMotionModel::Itrf2014Pmm),
        Err(FrameCatalogError::InvalidInput { field: "plate", .. })
    ));
    assert!(matches!(
        propagate_position_on_plate(
            alic,
            TectonicPlate::Caribbean,
            PlateMotionModel::Itrf2014Pmm,
            2010.0,
            2020.0,
        ),
        Err(FrameCatalogError::InvalidInput { field: "plate", .. })
    ));

    // Non-finite epochs, true coordinate overflow, and geocenter ENU are rejected.
    assert!(propagate_position_on_plate(
        alic,
        TectonicPlate::Australia,
        PlateMotionModel::Itrf2020Pmm,
        f64::NAN,
        2020.0,
    )
    .is_err());
    let huge_pos = TerrestrialPositionM::new(1.0e10, 0.0, 0.0).unwrap();
    assert!(plate_displacement(
        huge_pos,
        TectonicPlate::Australia,
        PlateMotionModel::Itrf2020Pmm,
        -f64::MAX,
        f64::MAX,
    )
    .is_err());
    assert!(propagate_position_on_plate(
        huge_pos,
        TectonicPlate::Australia,
        PlateMotionModel::Itrf2020Pmm,
        -f64::MAX,
        f64::MAX,
    )
    .is_err());
    let origin = TerrestrialPositionM::new(0.0, 0.0, 0.0).unwrap();
    assert!(plate_velocity_enu(
        origin,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2014Pmm
    )
    .is_err());
    // Stationary origin with zero translation rate survives huge finite epoch span.
    assert_eq!(
        propagate_position_on_plate(
            origin,
            TectonicPlate::Eurasia,
            PlateMotionModel::Itrf2014Pmm,
            -f64::MAX,
            f64::MAX,
        )
        .unwrap(),
        origin
    );
}

#[test]
fn large_epoch_spans_and_subnormal_coordinates_produce_finite_results() {
    // 1. ALIC on Australia under ITRF2020-PMM across (-f64::MAX, f64::MAX):
    // dt = 2 * f64::MAX overflows binary64, yet displacement (~1e307 m) is finite.
    // Exact binary64 bits below are derived by evaluating
    //   (omega x r + T_dot) * (f64::MAX - (-f64::MAX))
    // in exact rational arithmetic (Python fractions.Fraction) with one final
    // IEEE-754 ties-to-even rounding.
    let alic =
        TerrestrialPositionM::new(-4_052_052.549_5, 4_212_836.019_6, -2_545_104.866_4).unwrap();
    let disp = plate_displacement(
        alic,
        TectonicPlate::Australia,
        PlateMotionModel::Itrf2020Pmm,
        -f64::MAX,
        f64::MAX,
    )
    .unwrap();
    let moved = propagate_position_on_plate(
        alic,
        TectonicPlate::Australia,
        PlateMotionModel::Itrf2020Pmm,
        -f64::MAX,
        f64::MAX,
    )
    .unwrap();
    let expected_alic_bits = [
        0xffb4_05e2_55c2_0472_u64,
        0xff85_d265_1576_b814_u64,
        0x7fbb_bf4b_fffe_8b0c_u64,
    ];
    assert_eq!(disp.as_array().map(f64::to_bits), expected_alic_bits);
    assert_eq!(moved.as_array().map(f64::to_bits), expected_alic_bits);

    // 2. Subnormal coordinate where plate_velocity underflows to zero, over an
    // overflowing epoch span (-1e308 -> 1e308, exact dt = 2e308 yr).
    // Exact bits derived in Python fractions.Fraction with one final rounding.
    let tiny = TerrestrialPositionM::new(1.0e-316, 0.0, 0.0).unwrap();
    let eura_pole =
        plate_rotation_pole(TectonicPlate::Eurasia, PlateMotionModel::Itrf2014Pmm).unwrap();
    let tiny_disp = plate_displacement(
        tiny,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2014Pmm,
        -1.0e308,
        1.0e308,
    )
    .unwrap();
    let tiny_moved = propagate_position_on_plate(
        tiny,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2014Pmm,
        -1.0e308,
        1.0e308,
    )
    .unwrap();
    let expected_sub_bits = [
        0x0000_0000_0000_0000_u64,
        0x3c95_8508_309b_4f0c_u64,
        0x3c8d_ae2b_e0a1_02a3_u64,
    ];
    assert_eq!(tiny_disp.as_array().map(f64::to_bits), expected_sub_bits);
    assert_eq!(tiny_moved.x_m.to_bits(), 1.0e-316_f64.to_bits());
    assert_eq!(tiny_moved.y_m.to_bits(), expected_sub_bits[1]);
    assert_eq!(tiny_moved.z_m.to_bits(), expected_sub_bits[2]);

    // 3. Cancelling intermediate overflow with finite dt: r = 2^130 * omega is
    // strictly parallel to omega, so omega x r == 0 identically even though each
    // cross-product term overflows binary64 at dt = 1e308.
    let [wx, wy, wz] = eura_pole.omega_rad_per_year();
    let scale = libm::scalbn(1.0, 130);
    let parallel = TerrestrialPositionM::new(wx * scale, wy * scale, wz * scale).unwrap();
    let cancel_disp = plate_displacement(
        parallel,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2014Pmm,
        0.0,
        1.0e308,
    )
    .unwrap();
    assert_eq!(cancel_disp.as_array(), [0.0, 0.0, 0.0]);
    let cancel_moved = propagate_position_on_plate(
        parallel,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2014Pmm,
        0.0,
        1.0e308,
    )
    .unwrap();
    assert_eq!(cancel_moved, parallel);
}

#[test]
fn plate_velocity_enu_handles_polar_axis_large_radius_and_subnormals() {
    // 1. Geocenter and polar axis (including signed zeros) have undefined ENU basis.
    for pos in [
        TerrestrialPositionM::new(0.0, 0.0, 0.0).unwrap(),
        TerrestrialPositionM::new(0.0, 0.0, 6_356_752.314_2).unwrap(),
        TerrestrialPositionM::new(-0.0, 0.0, 6_356_752.314_2).unwrap(),
        TerrestrialPositionM::new(0.0, -0.0, -6_356_752.314_2).unwrap(),
    ] {
        assert!(matches!(
            plate_velocity_enu(pos, TectonicPlate::Eurasia, PlateMotionModel::Itrf2020Pmm),
            Err(FrameCatalogError::InvalidInput {
                field: "position",
                ..
            })
        ));
    }

    // 2. Large finite radius where unused geodetic altitude in metres overflows f64.
    let far_eq = TerrestrialPositionM::new(1.5e308, 1.5e308, 0.0).unwrap();
    let far_vel = plate_velocity(
        far_eq,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    let far_enu = plate_velocity_enu(
        far_eq,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
    let expected_east = (-far_vel.vx_m_per_year + far_vel.vy_m_per_year) * inv_sqrt2;
    let expected_north = far_vel.vz_m_per_year;
    assert!((far_enu.east_m_per_year - expected_east).abs() / expected_east.abs() < 1.0e-14);
    assert!((far_enu.north_m_per_year - expected_north).abs() / expected_north.abs() < 1.0e-14);
    assert!(far_enu.up_m_per_year.abs() < 1.0e-14 * expected_east.abs());

    // Large finite radius off the equatorial plane.
    let far_diag = TerrestrialPositionM::new(1.5e308, 1.5e308, 1.5e308).unwrap();
    let far_diag_vel = plate_velocity(
        far_diag,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    let far_diag_enu = plate_velocity_enu(
        far_diag,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    let lat_diag = libm::atan2(1.0, 2.0_f64.sqrt());
    let rot_diag = dop::ecef_to_enu_rotation(lat_diag, core::f64::consts::FRAC_PI_4);
    let [vx, vy, vz] = far_diag_vel.as_array();
    let diag_e = rot_diag[0][0] * vx + rot_diag[0][1] * vy + rot_diag[0][2] * vz;
    let diag_n = rot_diag[1][0] * vx + rot_diag[1][1] * vy + rot_diag[1][2] * vz;
    let diag_u = rot_diag[2][0] * vx + rot_diag[2][1] * vy + rot_diag[2][2] * vz;
    assert!((far_diag_enu.east_m_per_year - diag_e).abs() / diag_e.abs() < 1.0e-14);
    assert!((far_diag_enu.north_m_per_year - diag_n).abs() / diag_n.abs() < 1.0e-14);
    assert!(far_diag_enu.up_m_per_year.abs() <= diag_u.abs() + 1.0e-14 * diag_e.abs());

    // 3. Subnormal horizontal coordinates must retain their exact meridian
    // (lon = +90 deg, lat = 0).
    let sub_y = TerrestrialPositionM::new(0.0, f64::from_bits(1), 0.0).unwrap();
    let sub_enu =
        plate_velocity_enu(sub_y, TectonicPlate::Eurasia, PlateMotionModel::Itrf2020Pmm).unwrap();
    let orb = ITRF2020_PMM_ORIGIN_RATE_BIAS.translation_m_per_year();
    assert!((sub_enu.east_m_per_year + orb[0]).abs() < 1.0e-15);
    assert!((sub_enu.north_m_per_year - orb[2]).abs() < 1.0e-15);
    assert!((sub_enu.up_m_per_year - orb[1]).abs() < 1.0e-15);

    // Subnormal coordinate just off the North Pole along +Y (lat = +90 deg, lon = +90 deg).
    let sub_pole = TerrestrialPositionM::new(0.0, f64::from_bits(1), 6_356_752.314_2).unwrap();
    let sub_pole_vel = plate_velocity(
        sub_pole,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    let sub_pole_enu = plate_velocity_enu(
        sub_pole,
        TectonicPlate::Eurasia,
        PlateMotionModel::Itrf2020Pmm,
    )
    .unwrap();
    assert!((sub_pole_enu.east_m_per_year + sub_pole_vel.vx_m_per_year).abs() < 1.0e-12);
    assert!((sub_pole_enu.north_m_per_year + sub_pole_vel.vy_m_per_year).abs() < 1.0e-12);
    assert!((sub_pole_enu.up_m_per_year - sub_pole_vel.vz_m_per_year).abs() < 1.0e-12);
}
