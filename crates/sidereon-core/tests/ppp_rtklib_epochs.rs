#![cfg(sidereon_repo_tests)]

#[path = "common/rtklib_provenance.rs"]
mod rtklib_provenance;

use flate2::read::GzDecoder;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn reference() -> Value {
    let file = File::open(fixtures().join("ppp/zim2_pppos.json.gz")).unwrap();
    serde_json::from_reader(GzDecoder::new(file)).unwrap()
}

fn bits(value: &Value) -> u64 {
    let hex = value.as_str().unwrap();
    assert_eq!(hex.len(), 16);
    u64::from_str_radix(hex, 16).unwrap()
}

#[test]
fn zim2_pppos_reference_covers_both_complete_float_arcs() {
    let document = reference();
    rtklib_provenance::assert_provenance(
        &document,
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74",
        "fixtures-generators/rtklib_ppp_oracle/generate.sh",
        true,
    );
    let inputs = document["inputs"].as_object().unwrap();
    assert_eq!(inputs.len(), 6);
    for (path, expected) in inputs {
        let digest = Sha256::digest(fs::read(fixtures().join(path)).unwrap());
        assert_eq!(expected.as_str().unwrap(), format!("{digest:x}"), "{path}");
    }

    let runs = document["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 2);
    for (mode, run) in [7, 8].into_iter().zip(runs) {
        assert_eq!(run["mode"], mode);
        let epochs = run["epochs"].as_array().unwrap();
        assert_eq!(epochs.len(), 120);
        for (i, epoch) in epochs.iter().enumerate() {
            assert_eq!(epoch["week"], 2418);
            assert_eq!(bits(&epoch["tow"]), (259_200.0 + 30.0 * i as f64).to_bits());
            assert_eq!(epoch["nx"], 214);
            // demo5 75a2e562 ppp_ar returns 0 for every input. The CODE phase
            // OSBs cannot produce a fixed state or a ratio in this revision.
            assert_eq!(epoch["status"], 6); // SOLQ_PPP
            assert_eq!(epoch["ratio"], "00000000");
            assert!(epoch.as_object().unwrap()["fixed"].is_null());
            let used = epoch["used"].as_array().unwrap();
            assert_eq!(used.len() as u64, epoch["ns"].as_u64().unwrap());
            assert!((11..=13).contains(&used.len()));
            let mut last = "";
            for entry in used {
                let sat = entry["sat"].as_str().unwrap();
                assert!(sat.starts_with('G') && sat > last);
                last = sat;
                assert_eq!(entry["fix"], 0);
                assert!(f64::from_bits(bits(&entry["resc"])).is_finite());
                assert!(f64::from_bits(bits(&entry["resp"])).is_finite());
            }
        }
    }
}
