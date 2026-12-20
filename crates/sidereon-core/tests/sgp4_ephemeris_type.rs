#[cfg(sidereon_repo_tests)]
use serde_json::Value;
use sidereon_core::astro::conjunction::PcMethod;
use sidereon_core::astro::covariance::Covariance6;
use sidereon_core::astro::omm::{self, Omm, OmmError};
use sidereon_core::astro::sgp4::{
    parse_tle_file, parse_tle_file_with_opsmode, parse_tle_file_with_policy, Error as Sgp4Error,
    JulianDate, MinutesSinceEpoch, OpsMode, Satellite, Sgp4InputErrorKind, TleRecordIssue,
};
use sidereon_core::astro::tca::{
    find_tca_candidates_between_tles, find_tca_candidates_from_tles,
    find_tca_conjunctions_from_tles, screen_tca_candidates_from_tle_catalog_parallel,
    screen_tca_candidates_from_tle_catalog_serial,
    screen_tca_conjunctions_from_tle_catalog_parallel,
    screen_tca_conjunctions_from_tle_catalog_serial,
    screen_tca_conjunctions_with_propagated_covariance_from_tle_catalog_parallel,
    screen_tca_conjunctions_with_propagated_covariance_from_tle_catalog_serial, TcaError,
    TcaFinderOptions, TcaObject, TcaPcOptions, TcaPropagatedCovarianceOptions, TcaTle,
    TcaTleWithCovariance, TcaWindow,
};
use sidereon_core::astro::tle::{self, TleError, TlePolicy};
use sidereon_core::data::{
    parse_celestrak_gp_response, CelestrakGpFormat, CelestrakGpRejectionReason,
    CelestrakGpStructuralError,
};

const XP_L1: &str = "1 A0000U 26067CY  26195.90649229  .00004770  00000+0  22159-3 4  9998";
const TYPE0_L1: &str = "1 A0000U 26067CY  26195.90649229  .00004770  00000+0  22159-3 0  9994";
const TYPE2_L1: &str = "1 A0000U 26067CY  26195.90649229  .00004770  00000+0  22159-3 2  9996";
const BLANK_L1: &str = "1 A0000U 26067CY  26195.90649229  .00004770  00000+0  22159-3    9994";
const COMMON_L2: &str = "2 A0000  97.4593 154.0970 0005590 270.5113  89.5482 15.20467281 15911";

const ISS_L1: &str = "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993";
const ISS_L2: &str = "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106";

fn with_ephemeris_type_tle(ephtype: Option<i32>) -> (String, String) {
    let mut elements = tle::parse(TYPE0_L1, COMMON_L2).unwrap().elements;
    elements.ephemeris_type = ephtype;
    tle::encode(&elements).unwrap()
}

fn sgp4_xp_gp_omm() -> Omm {
    let json = r#"{
        "EPOCH": "2026-07-14T21:45:20.933856",
        "MEAN_MOTION": 15.20467281,
        "ECCENTRICITY": 0.0005590,
        "INCLINATION": 97.4593,
        "RA_OF_ASC_NODE": 154.0970,
        "ARG_OF_PERICENTER": 270.5113,
        "MEAN_ANOMALY": 89.5482,
        "EPHEMERIS_TYPE": 4,
        "BSTAR": 0.00022159,
        "MEAN_MOTION_DOT": 0.00004770,
        "MEAN_MOTION_DDOT": 0.0
    }"#;
    omm::parse_json(json).expect("type-4 GP JSON parses")
}

#[test]
fn sgp4_xp_tle_parses_and_writes_but_is_refused_on_every_propagator_path() {
    // Parsing and writing must keep working.
    let parsed = tle::parse(XP_L1, COMMON_L2).expect("type-4 TLE parses");
    assert_eq!(parsed.elements.ephemeris_type, Some(4));
    let (enc_l1, enc_l2) = tle::encode(&parsed.elements).expect("type-4 TLE encodes");
    assert_eq!(enc_l1, XP_L1);
    assert_eq!(enc_l2, COMMON_L2);

    // TLE bridge and Omm::from_tle refuse with typed field error.
    let expected_tle_err = TleError::InvalidField {
        field: "ephemeris_type",
        reason: "unsupported ephemeris type for SGP4",
    };
    assert_eq!(
        parsed.elements.to_element_set(),
        Err(expected_tle_err.clone())
    );
    assert_eq!(Omm::from_tle(&parsed.elements, None), Err(expected_tle_err));

    // Single-satellite constructors refuse with typed SGP4 input error.
    let expected_sgp4_err = Sgp4Error::InvalidInput {
        field: "ephemeris_type",
        kind: Sgp4InputErrorKind::OutOfRange,
    };
    assert_eq!(
        Satellite::from_tle(XP_L1, COMMON_L2).unwrap_err(),
        expected_sgp4_err
    );
    assert_eq!(
        Satellite::from_tle_with_opsmode(XP_L1, COMMON_L2, OpsMode::Afspc).unwrap_err(),
        expected_sgp4_err
    );
    assert_eq!(
        Satellite::from_tle_with_policy(XP_L1, COMMON_L2, OpsMode::Improved, TlePolicy::Lenient)
            .unwrap_err(),
        expected_sgp4_err
    );
    let block = format!("XP SAT\n{XP_L1}\n{COMMON_L2}\n");
    assert_eq!(
        Satellite::from_3line(&block).unwrap_err(),
        expected_sgp4_err
    );
    assert_eq!(
        Satellite::from_3line_with_opsmode(&block, OpsMode::Afspc).unwrap_err(),
        expected_sgp4_err
    );

    // Serde deserialization of Satellite from TLE lines also refuses type-4.
    let wire = serde_json::json!({ "line1": XP_L1, "line2": COMMON_L2 }).to_string();
    assert!(serde_json::from_str::<Satellite>(&wire).is_err());

    // Batch TLE file readers reject type-4 while keeping valid records.
    let mixed = format!(
        "XP SAT\n{XP_L1}\n{COMMON_L2}\n\
         TYPE 0\n{TYPE0_L1}\n{COMMON_L2}\n\
         TYPE 2\n{TYPE2_L1}\n{COMMON_L2}\n\
         BLANK\n{BLANK_L1}\n{COMMON_L2}\n"
    );
    for file in [
        parse_tle_file(&mixed),
        parse_tle_file_with_opsmode(&mixed, OpsMode::Improved),
        parse_tle_file_with_policy(&mixed, OpsMode::Improved, TlePolicy::Lenient),
    ] {
        assert_eq!(file.satellites.len(), 3);
        assert_eq!(file.rejected.len(), 1);
        assert_eq!(file.rejected[0].name, "XP SAT");
        assert_eq!(
            file.rejected[0].issue,
            TleRecordIssue::Invalid(expected_sgp4_err.clone())
        );
    }

    // Catalog screening and TCA searches refuse type-4 as primary or secondary.
    let xp = TcaTle::new(XP_L1, COMMON_L2);
    let iss = TcaTle::new(ISS_L1, ISS_L2);
    let start = JulianDate(2_461_235.5, 0.0);
    let end = JulianDate(2_461_236.5, 0.0);
    let window = TcaWindow::new(start, end);
    let opts = TcaFinderOptions::default();
    let pc_opts = TcaPcOptions::with_default_covariance(0.05, PcMethod::Alfano2005);
    let prop_pc_opts = TcaPropagatedCovarianceOptions::new(0.05, PcMethod::Alfano2005);
    let cov = Covariance6::from_diagonal([1.0, 1.0, 1.0, 1e-6, 1e-6, 1e-6]).unwrap();

    assert_eq!(
        find_tca_candidates_from_tles(XP_L1, COMMON_L2, ISS_L1, ISS_L2, start, end, opts)
            .unwrap_err(),
        TcaError::Init {
            object: TcaObject::Primary,
            source: expected_sgp4_err.clone(),
        }
    );
    assert_eq!(
        find_tca_candidates_between_tles(iss, xp, window, opts).unwrap_err(),
        TcaError::Init {
            object: TcaObject::Secondary,
            source: expected_sgp4_err.clone(),
        }
    );
    assert_eq!(
        find_tca_conjunctions_from_tles(xp, iss, start, end, opts, pc_opts).unwrap_err(),
        TcaError::Init {
            object: TcaObject::Primary,
            source: expected_sgp4_err.clone(),
        }
    );
    assert_eq!(
        screen_tca_candidates_from_tle_catalog_serial(iss, &[xp], window, 50.0, opts).unwrap_err(),
        TcaError::Init {
            object: TcaObject::Secondary,
            source: expected_sgp4_err.clone(),
        }
    );
    assert_eq!(
        screen_tca_candidates_from_tle_catalog_parallel(iss, &[xp], window, 50.0, opts)
            .unwrap_err(),
        TcaError::Init {
            object: TcaObject::Secondary,
            source: expected_sgp4_err.clone(),
        }
    );
    assert_eq!(
        screen_tca_conjunctions_from_tle_catalog_serial(iss, &[xp], window, 50.0, opts, pc_opts)
            .unwrap_err(),
        TcaError::Init {
            object: TcaObject::Secondary,
            source: expected_sgp4_err.clone(),
        }
    );
    assert_eq!(
        screen_tca_conjunctions_from_tle_catalog_parallel(iss, &[xp], window, 50.0, opts, pc_opts)
            .unwrap_err(),
        TcaError::Init {
            object: TcaObject::Secondary,
            source: expected_sgp4_err.clone(),
        }
    );
    let xp_cov = TcaTleWithCovariance::from_tle(xp, cov);
    let iss_cov = TcaTleWithCovariance::from_tle(iss, cov);
    assert_eq!(
        screen_tca_conjunctions_with_propagated_covariance_from_tle_catalog_serial(
            iss_cov,
            &[xp_cov],
            window,
            50.0,
            opts,
            prop_pc_opts,
        )
        .unwrap_err(),
        TcaError::Init {
            object: TcaObject::Secondary,
            source: expected_sgp4_err.clone(),
        }
    );
    assert_eq!(
        screen_tca_conjunctions_with_propagated_covariance_from_tle_catalog_parallel(
            iss_cov,
            &[xp_cov],
            window,
            50.0,
            opts,
            prop_pc_opts,
        )
        .unwrap_err(),
        TcaError::Init {
            object: TcaObject::Secondary,
            source: expected_sgp4_err,
        }
    );
}

#[test]
fn sgp4_xp_omm_round_trips_in_all_four_encodings_and_is_refused_by_bridge() {
    let base = sgp4_xp_gp_omm();
    let expected_omm_err = OmmError::IncompatibleMetadata {
        field: "EPHEMERIS_TYPE",
        value: "4".to_string(),
    };
    let expected_sgp4_err = Sgp4Error::InvalidInput {
        field: "EPHEMERIS_TYPE",
        kind: Sgp4InputErrorKind::OutOfRange,
    };

    // JSON
    let json = omm::encode_json(&base).expect("JSON encode");
    let from_json = omm::parse_json(&json).expect("JSON parse");
    assert_eq!(from_json.ephemeris_type, Some(4));
    assert_eq!(from_json.to_element_set(), Err(expected_omm_err.clone()));
    assert_eq!(
        Satellite::from_omm(&from_json).unwrap_err(),
        expected_sgp4_err
    );

    // CSV
    let csv = omm::encode_csv(std::slice::from_ref(&base)).expect("CSV encode");
    let from_csv = omm::parse_csv(&csv).expect("CSV parse");
    assert_eq!(from_csv.ephemeris_type, Some(4));
    assert_eq!(from_csv.to_element_set(), Err(expected_omm_err.clone()));
    assert_eq!(
        Satellite::from_omm(&from_csv).unwrap_err(),
        expected_sgp4_err
    );

    // Full CCSDS record with MEAN_ELEMENT_THEORY = SGP4 and EPHEMERIS_TYPE = 4
    // (still refused by EPHEMERIS_TYPE even when MEAN_ELEMENT_THEORY claims SGP4).
    let mut full = base.clone();
    full.ccsds_omm_vers = Some("3.0".to_string());
    full.creation_date = Some("2026-07-14T22:00:00".to_string());
    full.originator = Some("18 SDS".to_string());
    full.object_name = Some("TEST XP".to_string());
    full.object_id = Some("2026-067CY".to_string());
    full.center_name = Some("EARTH".to_string());
    full.ref_frame = Some("TEME".to_string());
    full.time_system = Some("UTC".to_string());
    full.mean_element_theory = Some("SGP4".to_string());

    // KVN
    let kvn = omm::encode_kvn(&full).expect("KVN encode");
    let from_kvn = omm::parse_kvn(&kvn).expect("KVN parse");
    assert_eq!(from_kvn.ephemeris_type, Some(4));
    assert_eq!(from_kvn.to_element_set(), Err(expected_omm_err.clone()));
    assert_eq!(
        Satellite::from_omm(&from_kvn).unwrap_err(),
        expected_sgp4_err
    );

    // XML
    let xml = omm::encode_xml(&full).expect("XML encode");
    let from_xml = omm::parse_xml(&xml).expect("XML parse");
    assert_eq!(from_xml.ephemeris_type, Some(4));
    assert_eq!(from_xml.to_element_set(), Err(expected_omm_err.clone()));
    assert_eq!(
        Satellite::from_omm(&from_xml).unwrap_err(),
        expected_sgp4_err
    );

    // CelesTrak GP parser refuses type-4 across all formats.
    let gp_json_body = format!("[{json}]");
    let gp_json = parse_celestrak_gp_response(gp_json_body.as_bytes(), CelestrakGpFormat::Json)
        .expect("GP JSON response parses");
    assert!(gp_json.records.is_empty());
    assert_eq!(gp_json.rejected.len(), 1);
    assert_eq!(
        gp_json.rejected[0].reason,
        CelestrakGpRejectionReason::Structural(CelestrakGpStructuralError::InvalidElementSet(
            expected_sgp4_err.clone()
        ))
    );

    let gp_csv = parse_celestrak_gp_response(csv.as_bytes(), CelestrakGpFormat::Csv)
        .expect("GP CSV response parses");
    assert!(gp_csv.records.is_empty());
    assert_eq!(gp_csv.rejected.len(), 1);
    assert_eq!(
        gp_csv.rejected[0].reason,
        CelestrakGpRejectionReason::Structural(CelestrakGpStructuralError::InvalidElementSet(
            expected_sgp4_err.clone()
        ))
    );

    let gp_kvn = parse_celestrak_gp_response(kvn.as_bytes(), CelestrakGpFormat::Kvn)
        .expect("GP KVN response parses");
    assert!(gp_kvn.records.is_empty());
    assert_eq!(gp_kvn.rejected.len(), 1);
    assert_eq!(
        gp_kvn.rejected[0].reason,
        CelestrakGpRejectionReason::Structural(CelestrakGpStructuralError::InvalidElementSet(
            expected_sgp4_err.clone()
        ))
    );

    let gp_xml = parse_celestrak_gp_response(xml.as_bytes(), CelestrakGpFormat::Xml)
        .expect("GP XML response parses");
    assert!(gp_xml.records.is_empty());
    assert_eq!(gp_xml.rejected.len(), 1);
    assert_eq!(
        gp_xml.rejected[0].reason,
        CelestrakGpRejectionReason::Structural(CelestrakGpStructuralError::InvalidElementSet(
            expected_sgp4_err
        ))
    );

    let gp_tle_body = format!("{XP_L1}\n{COMMON_L2}\n");
    let gp_tle = parse_celestrak_gp_response(gp_tle_body.as_bytes(), CelestrakGpFormat::TwoLine)
        .expect("GP 2LE response parses");
    assert!(gp_tle.records.is_empty());
    assert_eq!(gp_tle.rejected.len(), 1);
    assert_eq!(
        gp_tle.rejected[0].reason,
        CelestrakGpRejectionReason::Tle(TleError::InvalidField {
            field: "ephemeris_type",
            reason: "unsupported ephemeris type for SGP4",
        })
    );
}

#[test]
fn accepted_and_refused_ephemeris_types_follow_sgp4_rules() {
    // Blank (None), 0, and 2 are accepted and produce identical SGP4 states.
    let sat0 = Satellite::from_tle(TYPE0_L1, COMMON_L2).expect("type 0 accepted");
    let sat2 = Satellite::from_tle(TYPE2_L1, COMMON_L2).expect("type 2 accepted");
    let sat_blank = Satellite::from_tle(BLANK_L1, COMMON_L2).expect("blank accepted");
    let p0 = sat0.propagate(MinutesSinceEpoch(60.0)).unwrap();
    let p2 = sat2.propagate(MinutesSinceEpoch(60.0)).unwrap();
    let pb = sat_blank.propagate(MinutesSinceEpoch(60.0)).unwrap();
    assert_eq!(p0, p2);
    assert_eq!(p0, pb);

    for accepted in [None, Some(0), Some(2)] {
        let mut omm = sgp4_xp_gp_omm();
        omm.ephemeris_type = accepted;
        Satellite::from_omm(&omm).unwrap_or_else(|e| panic!("OMM {accepted:?}: {e}"));
    }

    // Other values (1=SGP, 3=PPT3, 4=SGP4-XP, 5=SDP8, 6=SP, 9, negative) are refused.
    for rejected in [1, 3, 4, 5, 6, 9] {
        let (l1, l2) = with_ephemeris_type_tle(Some(rejected));
        assert_eq!(
            Satellite::from_tle(&l1, &l2).unwrap_err(),
            Sgp4Error::InvalidInput {
                field: "ephemeris_type",
                kind: Sgp4InputErrorKind::OutOfRange,
            },
            "TLE ephemeris_type={rejected}"
        );
    }
    for rejected in [-1, 1, 3, 4, 5, 6, 9, 42] {
        let mut omm = sgp4_xp_gp_omm();
        omm.ephemeris_type = Some(rejected);
        assert_eq!(
            omm.to_element_set(),
            Err(OmmError::IncompatibleMetadata {
                field: "EPHEMERIS_TYPE",
                value: rejected.to_string(),
            }),
            "OMM EPHEMERIS_TYPE={rejected}"
        );
        assert_eq!(
            Satellite::from_omm(&omm).unwrap_err(),
            Sgp4Error::InvalidInput {
                field: "EPHEMERIS_TYPE",
                kind: Sgp4InputErrorKind::OutOfRange,
            },
            "Satellite::from_omm EPHEMERIS_TYPE={rejected}"
        );
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn every_catalog_fixture_in_repository_is_accepted() {
    // Stations TLE catalog (34 objects)
    let stations = parse_tle_file(include_str!("fixtures/celestrak/stations.tle"));
    assert!(
        stations.rejected.is_empty(),
        "stations.tle rejected: {:?}",
        stations.rejected
    );
    assert!(!stations.satellites.is_empty());

    // Vallado verification catalog (33 objects, including blank ephemeris type)
    let verif: Value = serde_json::from_str(include_str!("sgp4_verification.json")).unwrap();
    for key in ["satellites", "small_drag"] {
        for rec in verif[key].as_array().unwrap() {
            let l1 = rec["line1"].as_str().unwrap();
            let l2 = rec["line2"].as_str().unwrap();
            Satellite::from_tle_with_policy(l1, l2, OpsMode::Improved, TlePolicy::Lenient)
                .unwrap_or_else(|e| panic!("{key} {l1}: {e}"));
        }
    }

    // OMM single-satellite fixtures (TLE, KVN, XML, JSON)
    for text in [
        include_str!("fixtures/omm/25544.kvn"),
        include_str!("fixtures/omm/24876.kvn"),
        include_str!("fixtures/omm/28884.kvn"),
    ] {
        let omm = omm::parse_kvn(text).unwrap();
        Satellite::from_omm(&omm).unwrap();
    }
    for text in [
        include_str!("fixtures/omm/25544.xml"),
        include_str!("fixtures/omm/24876.xml"),
        include_str!("fixtures/omm/28884.xml"),
    ] {
        let omm = omm::parse_xml(text).unwrap();
        Satellite::from_omm(&omm).unwrap();
    }
    for text in [
        include_str!("fixtures/omm/25544.json"),
        include_str!("fixtures/omm/24876.json"),
        include_str!("fixtures/omm/28884.json"),
    ] {
        let omm = omm::parse_json(text).unwrap();
        Satellite::from_omm(&omm).unwrap();
    }

    // Constellation JSON catalogs (GPS, Galileo, GLONASS, BeiDou, QZSS)
    for text in [
        include_str!("fixtures/constellation/gps_ops_sample.json"),
        include_str!("fixtures/constellation/galileo_sample.json"),
        include_str!("fixtures/constellation/glonass_ops_sample.json"),
        include_str!("fixtures/constellation/beidou_sample.json"),
        include_str!("fixtures/constellation/qzss_sample.json"),
    ] {
        let arr = omm::parse_json_array(text).unwrap();
        assert!(arr.skipped.is_empty());
        for omm in &arr.omms {
            Satellite::from_omm(omm).unwrap();
        }
    }
}
