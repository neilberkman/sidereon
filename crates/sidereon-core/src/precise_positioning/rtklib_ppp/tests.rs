//! Every epoch of RTKLIB demo5 `pppos` on the ZIM2 arc, modes 7 and 8
//! (`tests/fixtures/ppp/zim2_pppos.json.gz`, written by
//! `fixtures-generators/rtklib_ppp_oracle/generate.sh`).

use super::antenna::AntennaModels;
use super::residuals::{EpochInputs, PppModels, SatelliteEphemeris, SolutionStatus};
use super::sun::SunModel;
use super::*;
use crate::antex::{Antex, AntexDateTime};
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

fn antex() -> &'static Antex {
    static ANTEX: OnceLock<Antex> = OnceLock::new();
    ANTEX.get_or_init(|| {
        let text = fs::read_to_string(fixtures().join("antex/igs20_zim2_gps_trim.atx")).unwrap();
        Antex::parse(&text).unwrap()
    })
}

/// The antenna parameters `postpos` selects at the first observation time,
/// for the `ANT # / TYPE` and `ANTENNA: DELTA H/E/N` records of the ZIM2
/// observation header.
fn antenna_models() -> AntennaModels<'static> {
    let epoch = AntexDateTime::new(2026, 5, 13, 0, 0, 0).unwrap();
    AntennaModels::new(antex(), epoch, "TRM59800.00     NONE", [0.0; 3])
}

fn model_calls(epoch: &Value) -> Vec<&Value> {
    let mut calls = Vec::new();
    for trial in epoch["trials"].as_array().unwrap() {
        calls.extend(trial["model"].as_array().unwrap());
    }
    calls.extend(epoch["post"]["model"].as_array().unwrap());
    calls
}

#[test]
fn antenna_models_match_every_antmodel_s_and_antmodel_call() {
    let antennas = antenna_models();
    let mut count = 0;
    for (mode, epochs) in runs() {
        for (i, epoch) in epochs.iter().enumerate() {
            for call in model_calls(epoch) {
                let sat = satellite_number(&call["sat"]);
                let label = format!("{mode:?} epoch {i} G{sat:02}");
                let dants = antennas.satellite(sat, float(&call["nadir"]));
                assert_bits(
                    &dants,
                    &floats::<2>(&call["dants"]),
                    &format!("{label} dants"),
                );
                let dantr = antennas.receiver(floats(&call["azel"]));
                assert_bits(
                    &dantr,
                    &floats::<2>(&call["dantr"]),
                    &format!("{label} dantr"),
                );
                count += 1;
            }
        }
    }
    assert!(count > 2 * 2 * 120 * 10);
}

/// The ported antenna and Sun models, called in RTKLIB's order. Each
/// call's arguments must equal RTKLIB's bit for bit.
struct ReplayModels<'a> {
    antennas: &'a AntennaModels<'static>,
    sun: &'a mut SunModel,
    calls: Vec<&'a Value>,
    next: usize,
    label: String,
}

impl<'a> ReplayModels<'a> {
    fn new(
        antennas: &'a AntennaModels<'static>,
        sun: &'a mut SunModel,
        epoch: &'a Value,
        label: String,
    ) -> Self {
        // `tidedisp` forms the frame matrix at the observation time first.
        sun.eci2ecef(utc(&epoch["tide"]["utc"]));
        Self {
            antennas,
            sun,
            calls: model_calls(epoch),
            next: 0,
            label,
        }
    }

    fn current(&self) -> &'a Value {
        self.calls[self.next - 1]
    }

    fn finish(&self) {
        assert_eq!(self.next, self.calls.len(), "{} model calls", self.label);
    }
}

impl PppModels for ReplayModels<'_> {
    fn satellite_antenna(&mut self, sat: usize, nadir_rad: f64) -> [f64; 2] {
        assert!(
            self.next < self.calls.len(),
            "{} extra model call",
            self.label
        );
        self.next += 1;
        let call = self.current();
        assert_eq!(sat, satellite_number(&call["sat"]), "{}", self.label);
        assert_eq!(
            nadir_rad.to_bits(),
            bits(&call["nadir"]),
            "{} G{sat:02} nadir",
            self.label
        );
        self.antennas.satellite(sat, nadir_rad)
    }

    fn receiver_antenna(&mut self, azel: [f64; 2]) -> [f64; 2] {
        let call = self.current();
        assert_bits(
            &azel,
            &floats::<2>(&call["azel"]),
            &format!("{} azel", self.label),
        );
        self.antennas.receiver(azel)
    }

    fn sun_position(&mut self, time: GTime) -> [f64; 3] {
        let call = self.current();
        let expected = utc(&call["utc"]);
        assert_eq!(time.time, expected.time, "{} utc", self.label);
        assert_eq!(
            time.sec.to_bits(),
            expected.sec.to_bits(),
            "{} utc",
            self.label
        );
        self.sun.sun_position(time)
    }
}

fn ephemerides(epoch: &Value) -> Vec<SatelliteEphemeris> {
    let n = epoch["obs"].as_array().unwrap().len();
    let satposs = &epoch["satposs"];
    let rs = unpack(&satposs["rs"], 6 * n);
    let dts = unpack(&satposs["dts"], 2 * n);
    let var = unpack(&satposs["var"], n);
    let svh = satposs["svh"].as_array().unwrap();
    (0..n)
        .map(|i| SatelliteEphemeris {
            rs: core::array::from_fn(|k| rs[6 * i + k]),
            dts: [dts[2 * i], dts[2 * i + 1]],
            var: var[i],
            svh: i32::try_from(svh[i].as_i64().unwrap()).unwrap(),
        })
        .collect()
}

fn observation_time(epoch: &Value) -> GTime {
    const GPST0_TIME_T: i64 = 315_964_800;
    let week = epoch["week"].as_i64().unwrap();
    let tow = float(&epoch["tow"]);
    let whole = tow as i64;
    GTime {
        time: GPST0_TIME_T + 604_800 * week + whole,
        sec: tow - whole as f64,
    }
}

#[test]
fn pppos_matches_every_epoch_of_both_runs_from_its_own_state() {
    let cbias = code_biases();
    let antennas = antenna_models();
    for (mode, epochs) in runs() {
        let mut sun = SunModel::default();
        let mut options = PppOptions::new(mode);
        // The harness sets a 7-degree mask.
        options.elmin_rad = 7.0 * (PI / 180.0);
        let mut ppp = RtklibPpp::new(options);
        for (i, epoch) in epochs.iter().enumerate() {
            let label = format!("{mode:?} epoch {i}");
            let obs = observations(epoch, &cbias);
            let vs: Vec<bool> = epoch["obs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|o| o["vs"].as_u64().unwrap() == 1)
                .collect();
            let eph = ephemerides(epoch);
            let inputs = EpochInputs {
                obs_time: observation_time(epoch),
                sol: point_solution(epoch),
                obs: &obs,
                vs: &vs,
                ephemerides: &eph,
                tide_m: floats(&epoch["tide"]["dr"]),
            };
            let mut models = ReplayModels::new(&antennas, &mut sun, epoch, label.clone());
            let outcome = ppp.epoch(&inputs, &mut models);
            models.finish();

            let trials = epoch["trials"].as_array().unwrap();
            assert_eq!(outcome.trials.len(), trials.len(), "{label} trials");
            for (k, (actual, expected)) in outcome.trials.iter().zip(trials).enumerate() {
                let m = expected["v"].as_array().unwrap().len();
                let label = format!("{label} trial {k}");
                assert_bits(&actual.v, &unpack(&expected["v"], m), &format!("{label} v"));
                assert_bits(
                    &actual.h,
                    &unpack(&expected["H"], NX * m),
                    &format!("{label} H"),
                );
                assert_bits(
                    &actual.r,
                    &unpack(&expected["R"], m * m),
                    &format!("{label} R"),
                );
                let phw: Vec<f64> = expected["phw"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(float)
                    .collect();
                assert_bits(&actual.phw, &phw, &format!("{label} phw"));
            }
            assert_bits(&ppp.x, &unpack(&epoch["x"], NX), &format!("{label} x"));
            assert_bits(&ppp.p, &unpack(&epoch["P"], NX * NX), &format!("{label} P"));
            assert_eq!(epoch["status"], 6, "{label}");
            assert_eq!(outcome.status, SolutionStatus::Ppp, "{label}");
            assert_eq!(
                outcome.ns as u64,
                epoch["ns"].as_u64().unwrap(),
                "{label} ns"
            );
            let used: Vec<&PppObservation> =
                obs.iter().filter(|o| ppp.ssat[o.sat - 1].vsat).collect();
            let expected = epoch["used"].as_array().unwrap();
            assert_eq!(used.len(), expected.len(), "{label} used");
            for (o, e) in used.iter().zip(expected) {
                let ssat = &ppp.ssat[o.sat - 1];
                assert_eq!(o.sat, satellite_number(&e["sat"]), "{label}");
                assert_eq!(
                    ssat.resc.to_bits(),
                    bits(&e["resc"]),
                    "{label} G{:02} resc",
                    o.sat
                );
                assert_eq!(
                    ssat.resp.to_bits(),
                    bits(&e["resp"]),
                    "{label} G{:02} resp",
                    o.sat
                );
            }
            let phw: Vec<f64> = obs.iter().map(|o| ppp.ssat[o.sat - 1].phw).collect();
            let expected: Vec<f64> = epoch["post"]["phw"]
                .as_array()
                .unwrap()
                .iter()
                .map(float)
                .collect();
            assert_bits(&phw, &expected, &format!("{label} phw"));
        }
    }
}

fn utc(value: &Value) -> GTime {
    let time = value.as_array().unwrap();
    GTime {
        time: time[0].as_i64().unwrap(),
        sec: float(&time[1]),
    }
}

/// `tidedisp` forms `eci2ecef` at each epoch's observation time before
/// `sat_yaw` asks for the Sun at the solution time; within 0.01 s the
/// later calls take that cached matrix.
#[test]
fn sun_position_matches_every_sat_yaw_sunmoonpos_call() {
    let mut count = 0;
    for (mode, epochs) in runs() {
        let mut sun = SunModel::default();
        for (i, epoch) in epochs.iter().enumerate() {
            sun.eci2ecef(utc(&epoch["tide"]["utc"]));
            for call in model_calls(epoch) {
                let label = format!("{mode:?} epoch {i} {}", call["sat"]);
                let rsun = sun.sun_position(utc(&call["utc"]));
                assert_bits(&rsun, &floats::<3>(&call["rsun"]), &format!("{label} rsun"));
                count += 1;
            }
        }
    }
    assert!(count > 2 * 2 * 120 * 10);
}
