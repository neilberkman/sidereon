//! Every epoch of RTKLIB demo5 `pppos` on the ZIM2 arc, modes 7 and 8
//! (`tests/fixtures/ppp/zim2_pppos.json.gz`, written by
//! `fixtures-generators/rtklib_ppp_oracle/generate.sh`).

use super::*;
use flate2::read::GzDecoder;
use serde_json::Value;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const CODE_L1C: u64 = 1;
const CODE_L2W: u64 = 20;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn reference() -> &'static Value {
    static REFERENCE: OnceLock<Value> = OnceLock::new();
    REFERENCE.get_or_init(|| {
        let file = File::open(fixtures().join("ppp/zim2_pppos.json.gz")).unwrap();
        serde_json::from_reader(GzDecoder::new(file)).unwrap()
    })
}

fn code_biases() -> [[[f64; 3]; 2]; NSATGPS] {
    let text = fs::read(fixtures().join("bias/COD0OPSFIN_20261330000_01D_01D_OSB.BIA")).unwrap();
    read_gps_code_biases(&text)
}

pub(super) fn bits(value: &Value) -> u64 {
    let hex = value.as_str().unwrap();
    assert_eq!(hex.len(), 16);
    u64::from_str_radix(hex, 16).unwrap()
}

pub(super) fn float(value: &Value) -> f64 {
    f64::from_bits(bits(value))
}

pub(super) fn floats<const N: usize>(value: &Value) -> [f64; N] {
    let values = value.as_array().unwrap();
    assert_eq!(values.len(), N);
    core::array::from_fn(|i| float(&values[i]))
}

pub(super) fn unpack(array: &Value, len: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(len);
    for entry in array.as_array().unwrap() {
        if let Some(count) = entry.as_u64() {
            let count = usize::try_from(count).unwrap();
            assert!(count > 0 && count <= len - values.len());
            values.resize(values.len() + count, 0.0);
        } else {
            assert!(values.len() < len);
            values.push(float(entry));
        }
    }
    assert_eq!(values.len(), len);
    values
}

pub(super) fn satellite_number(id: &Value) -> usize {
    let id = id.as_str().unwrap();
    assert!(id.starts_with('G'));
    id[1..].parse().unwrap()
}

pub(super) fn point_solution(epoch: &Value) -> PointSolution {
    let time = epoch["sol_time"].as_array().unwrap();
    PointSolution {
        time: GTime {
            time: time[0].as_i64().unwrap(),
            sec: float(&time[1]),
        },
        tt: float(&epoch["tt"]),
        rr: floats(&epoch["rr"]),
        dtr: float(&epoch["dtr"]),
    }
}

pub(super) fn observations(epoch: &Value, cbias: &[[[f64; 3]; 2]; NSATGPS]) -> Vec<PppObservation> {
    epoch["obs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| {
            let sat = satellite_number(&o["sat"]);
            let code: Vec<u64> = o["code"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_u64().unwrap())
                .collect();
            assert_eq!(code, [CODE_L1C, CODE_L2W]);
            let lli = o["LLI"].as_array().unwrap();
            PppObservation {
                sat,
                freq_hz: [crate::constants::F_L1_HZ, crate::constants::F_L2_HZ],
                carrier_cycles: floats(&o["L"]),
                pseudorange_m: floats(&o["P"]),
                lli: core::array::from_fn(|f| u8::try_from(lli[f].as_u64().unwrap()).unwrap()),
                // L1C has code bias index 1; L2W is the reference code.
                code_bias_m: [Some(cbias[sat - 1][0][0]), None],
            }
        })
        .collect()
}

fn runs() -> impl Iterator<Item = (PppMode, &'static [Value])> {
    reference()["runs"].as_array().unwrap().iter().map(|run| {
        let mode = match run["mode"].as_u64().unwrap() {
            7 => PppMode::Kinematic,
            8 => PppMode::Static,
            other => panic!("mode {other}"),
        };
        (mode, run["epochs"].as_array().unwrap().as_slice())
    })
}

fn assert_bits(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (j, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{label}[{j}]: {a:e} != {e:e}");
    }
}

#[test]
fn readbiaf_accumulates_every_gps_code_bias_bit() {
    let cbias = code_biases();
    for run in reference()["runs"].as_array().unwrap() {
        for (id, row) in run["cbias"].as_object().unwrap() {
            let sat = satellite_number(&Value::String(id.clone()));
            let expected: Vec<f64> = row.as_array().unwrap().iter().map(float).collect();
            let actual: Vec<f64> = cbias[sat - 1].iter().flatten().copied().collect();
            assert_bits(&actual, &expected, id);
        }
    }
}

#[test]
fn udstate_ppp_matches_every_prior_state_and_covariance_bit() {
    let cbias = code_biases();
    for (mode, epochs) in runs() {
        let mut ppp = RtklibPpp::new(PppOptions::new(mode));
        for (i, epoch) in epochs.iter().enumerate() {
            if i > 0 {
                // Continue from RTKLIB's posterior; `update_stat` restarts
                // the outage count of each satellite in the solution.
                let previous = &epochs[i - 1];
                ppp.x = unpack(&previous["x"], NX);
                ppp.p = unpack(&previous["P"], NX * NX);
                for used in previous["used"].as_array().unwrap() {
                    ppp.ssat[satellite_number(&used["sat"]) - 1].outc = 0;
                }
            }
            ppp.time_update(&point_solution(epoch), &observations(epoch, &cbias));
            let label = format!("{mode:?} epoch {i}");
            assert_bits(
                &ppp.x,
                &unpack(&epoch["prior_x"], NX),
                &format!("{label} x"),
            );
            assert_bits(
                &ppp.p,
                &unpack(&epoch["prior_P"], NX * NX),
                &format!("{label} P"),
            );
        }
    }
}

#[test]
fn sbstropcorr_day_of_year_counts_from_the_first_of_january() {
    let time = GTime {
        time: 1_778_630_400, // 2026-05-13
        sec: 0.0,
    };
    assert_eq!(time.time2doy(), 133.0);
    let leap = GTime {
        time: 951_782_400, // 2000-02-29
        sec: 0.0,
    };
    assert_eq!(leap.time2doy(), 60.0);
}
