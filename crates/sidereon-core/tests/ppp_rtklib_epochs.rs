#![cfg(sidereon_repo_tests)]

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
    let provenance = &document["provenance"];
    assert_eq!(
        provenance["compiler_flags"],
        "-std=gnu99 -O2 -ffp-contract=off -fno-fast-math -w -I$RTKLIB_SRC \
         -DENAGLO -DENAQZS -DENAGAL -DENACMP -DENAIRN -DNFREQ=4 -DNEXOBS=3 \
         -D_DARWIN_C_SOURCE -DORACLE_MATH_TAN -include portable-math/math.h"
    );
    assert_eq!(provenance["libm"], "0.2.16");
    assert_eq!(
        provenance["revision"],
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74"
    );
    assert_eq!(
        provenance["generator"],
        "fixtures-generators/rtklib_ppp_oracle/generate.sh"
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

fn unpack(array: &Value, len: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(len);
    for entry in array.as_array().unwrap() {
        if let Some(count) = entry.as_u64() {
            let count = usize::try_from(count).unwrap();
            assert!(count > 0 && count <= len - values.len());
            values.resize(values.len() + count, 0.0);
        } else {
            assert!(values.len() < len);
            values.push(f64::from_bits(bits(entry)));
        }
    }
    assert_eq!(values.len(), len);
    values
}

#[test]
fn zim2_measurement_updates_match_every_pppos_state_and_covariance_bit() {
    use sidereon_core::precise_positioning::ppp_filter_update;
    let reference = reference();
    for run in reference["runs"].as_array().unwrap() {
        for (i, epoch) in run["epochs"].as_array().unwrap().iter().enumerate() {
            let n = epoch["nx"].as_u64().unwrap() as usize;
            let mut state = unpack(&epoch["prior_x"], n);
            let mut covariance = unpack(&epoch["prior_P"], n * n);
            let trials = epoch["trials"].as_array().unwrap();
            assert_eq!(trials.len(), 1);
            let trial = &trials[0];
            assert_eq!(trial["info"], 0);
            let m = trial["v"].as_array().unwrap().len();
            assert_eq!(m, 2 * epoch["used"].as_array().unwrap().len());
            ppp_filter_update(
                &mut state,
                &mut covariance,
                &unpack(&trial["H"], n * m),
                &unpack(&trial["v"], m),
                &unpack(&trial["R"], m * m),
            )
            .unwrap();
            for (name, actual) in [("x", &state), ("P", &covariance)] {
                let expected = unpack(&epoch[name], actual.len());
                for (j, (&a, e)) in actual.iter().zip(expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "mode {} epoch {i} {name}[{j}]",
                        run["mode"]
                    );
                }
            }
        }
    }
}

// The return code of one of RTKLIB's direct `filter` calls, and its arrays
// by fixture key.
fn filter_case(name: &str) -> (i64, impl Fn(&str) -> Vec<f64>) {
    let reference = reference();
    let cases = reference["filter_cases"].as_array().unwrap();
    let case = cases.iter().find(|c| c["name"] == name).unwrap().clone();
    let info = case["info"].as_i64().unwrap();
    let values = move |key: &str| -> Vec<f64> {
        let array = case[key].as_array().unwrap();
        array.iter().map(|v| f64::from_bits(bits(v))).collect()
    };
    (info, values)
}

fn to_bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

// Runs one of RTKLIB's direct `filter` calls and compares every posterior bit.
fn check_filter_case(name: &str) {
    use sidereon_core::precise_positioning::ppp_filter_update;
    let (info, values) = filter_case(name);
    let mut x = values("prior_x");
    let mut p = values("prior_P");
    assert_eq!(info, 0);
    ppp_filter_update(&mut x, &mut p, &values("H"), &values("v"), &values("R")).unwrap();
    for (key, actual) in [("x", &x), ("P", &p)] {
        assert_eq!(to_bits(actual), to_bits(&values(key)), "{name} {key}");
    }
}

#[test]
fn ppp_filter_ignores_non_finite_entries_of_inactive_states_as_rtklib_does() {
    // RTKLIB reads no row or column of a state that does not participate.
    // Both cases yield x[0] = 1.5 and P[0] = 0.5, with every other entry,
    // NaN and infinities included, unchanged.
    check_filter_case("inactive_design_nan");
    check_filter_case("inactive_state_and_covariance_non_finite");
}

#[test]
fn ppp_filter_without_measurements_forms_the_identity_product_as_rtklib_does() {
    // P = I P accumulates from positive zero, so the off-diagonal negative
    // zeros come back positive.
    check_filter_case("no_measurements");
}

#[test]
fn ppp_filter_reads_no_innovation_when_no_state_participates_as_rtklib_does() {
    // The gain has one row per participating state. With none (a zero
    // value, or a variance that is not positive), RTKLIB never reads v and
    // returns success with x and P unchanged, here for a NaN and an
    // infinite innovation.
    check_filter_case("no_active_state_innovation_nan");
    check_filter_case("no_active_state_innovation_infinite");
}

#[test]
fn ppp_filter_refuses_a_non_finite_measurement_covariance_without_participating_states() {
    use sidereon_core::precise_positioning::{ppp_filter_update, PppFilterError};
    // RTKLIB is defective for a non-finite R (a non-finite intermediate).
    // With no participating state, `filter` still inverts Q = R + H'F = R.
    // `ludcmp` gives an infinite row the scale 1/inf = 0 and the pivot
    // score 0 * inf = NaN, and finds no entry of a NaN row above zero, so
    // its return code follows those comparisons rather than R: [inf]
    // succeeds, while diag(inf, 1) and [NaN] fail. A non-finite R is not a
    // covariance, so the update refuses all three. Both buffers stay as
    // RTKLIB leaves them, equal to the prior.
    for (name, rtklib_info) in [
        ("no_active_state_noise_infinite", 0),
        ("no_active_state_noise_infinite_and_unit", -1),
        ("no_active_state_noise_nan", -1),
    ] {
        let (info, values) = filter_case(name);
        assert_eq!(info, rtklib_info, "{name}");
        let mut x = values("prior_x");
        let mut p = values("prior_P");
        assert_eq!(
            ppp_filter_update(&mut x, &mut p, &values("H"), &values("v"), &values("R")),
            Err(PppFilterError::NonFiniteInput),
            "{name}",
        );
        for (key, actual) in [("x", &x), ("P", &p)] {
            assert_eq!(to_bits(actual), to_bits(&values(key)), "{name} {key}");
        }
    }
}

#[test]
fn ppp_filter_preserves_inactive_entries_and_rejects_a_singular_epoch_atomically() {
    use sidereon_core::precise_positioning::{ppp_filter_update, PppFilterError};
    let mut x = [2.0, -0.0];
    let mut p = [1.0, 0.25, 0.25, 3.0];
    // The only nonzero design entry belongs to the inactive state. With
    // zero measurement variance the innovation covariance is exactly zero.
    assert_eq!(
        ppp_filter_update(&mut x, &mut p, &[0.0, 1.0], &[1.0], &[0.0]),
        Err(PppFilterError::SingularInnovation),
    );
    assert_eq!(
        x.map(f64::to_bits),
        [2.0_f64.to_bits(), (-0.0_f64).to_bits()]
    );
    assert_eq!(p, [1.0, 0.25, 0.25, 3.0]);
    ppp_filter_update(&mut x, &mut p, &[1.0, 1.0], &[1.0], &[1.0]).unwrap();
    assert_eq!(
        x.map(f64::to_bits),
        [2.5_f64.to_bits(), (-0.0_f64).to_bits()]
    );
    assert_eq!(p, [0.5, 0.25, 0.25, 3.0]);
}

#[test]
fn ppp_filter_recovers_a_finite_gain_when_the_innovation_variance_overflows() {
    use sidereon_core::precise_positioning::ppp_filter_update;
    let mut x = [1.0];
    let mut p = [f64::MAX];
    // RTKLIB forms F = 2P and Q = 4P, both infinite. The exact gain is
    // F/Q = 1/2, giving x + K v = 2 and (1 - 2K)P = 0 (regression lock).
    ppp_filter_update(&mut x, &mut p, &[2.0], &[2.0], &[0.0]).unwrap();
    assert_eq!(x[0].to_bits(), 2.0_f64.to_bits());
    assert_eq!(p[0].to_bits(), 0.0_f64.to_bits());
}

#[test]
fn ppp_filter_reports_invalid_arrays_and_unrepresentable_posteriors() {
    use sidereon_core::precise_positioning::{ppp_filter_update, PppFilterError};
    let mut x = [f64::MAX];
    let mut p = [1.0];
    for (design, v, error) in [
        (&[][..], 1.0, PppFilterError::Dimensions),
        (&[f64::NAN][..], 1.0, PppFilterError::NonFiniteInput),
        (&[1.0][..], f64::MAX, PppFilterError::NonFiniteResult),
    ] {
        assert_eq!(
            ppp_filter_update(&mut x, &mut p, design, &[v], &[0.0]),
            Err(error),
        );
        assert_eq!(x[0].to_bits(), f64::MAX.to_bits());
        assert_eq!(p[0].to_bits(), 1.0_f64.to_bits());
    }
}
#[test]
fn singular_innovations_preserve_priors_with_inactive_states() {
    use sidereon_core::precise_positioning::{ppp_filter_update, PppFilterError};

    let mut state = [1.0, f64::NAN];
    let mut covariance = [1.0, 0.0, 0.0, 0.0];
    assert_eq!(
        ppp_filter_update(
            &mut state,
            &mut covariance,
            &[0.3, 0.0, 0.3, 0.0],
            &[1.0, 2.0],
            &[0.0; 4]
        ),
        Err(PppFilterError::SingularInnovation)
    );
    assert_eq!(state.map(f64::to_bits), [1.0, f64::NAN].map(f64::to_bits));
    assert_eq!(covariance, [1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn negative_posterior_variance_preserves_the_prior() {
    use sidereon_core::precise_positioning::{ppp_filter_update, PppFilterError};

    let mut state = [1.0];
    let mut covariance = [1.0];
    assert_eq!(
        ppp_filter_update(
            &mut state,
            &mut covariance,
            &[3.0, 17.0],
            &[1.0, 1.0],
            &[0.0, 0.0, 0.0, f64::from_bits(1)]
        ),
        Err(PppFilterError::NegativePosteriorVariance { state_index: 0 })
    );
    assert_eq!(state.map(f64::to_bits), [1.0_f64.to_bits()]);
    assert_eq!(covariance.map(f64::to_bits), [1.0_f64.to_bits()]);
}

#[test]
fn singular_noise_is_rejected_without_active_states() {
    use sidereon_core::precise_positioning::{ppp_filter_update, PppFilterError};

    let mut state = [0.0];
    let mut covariance = [1.0];
    assert_eq!(
        ppp_filter_update(
            &mut state,
            &mut covariance,
            &[1.0; 2],
            &[1.0, 2.0],
            &[0.09; 4]
        ),
        Err(PppFilterError::SingularInnovation)
    );
    assert_eq!(state, [0.0]);
    assert_eq!(covariance, [1.0]);
    assert_eq!(
        ppp_filter_update(&mut [], &mut [], &[], &[1.0, 2.0], &[0.09; 4]),
        Err(PppFilterError::SingularInnovation)
    );
}
