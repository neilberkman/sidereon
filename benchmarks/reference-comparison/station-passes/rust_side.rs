//! Rust side of the station-passes row: `sidereon_core::astro::passes`
//! exact pass search (`find_exact_passes_batch_serial` and
//! `find_exact_passes_batch_parallel`) with default options and a 10 degree
//! elevation mask over 20 IGS stations.
//!
//! `find_exact_passes_batch_serial` and `find_exact_passes_batch_parallel`
//! accept many element sets for a single `GroundStation`; there is no single
//! public multi-station pass-search batch entry point, so this harness loops
//! over the 20 stations calling the batch function once per station.
//!
//! usage: station-passes <side> <action> <workdir> [case]
//!
//! Sides:
//!   rust           `find_exact_passes_batch_serial` over each station
//!   rust-parallel  `find_exact_passes_batch_parallel` over each station (all cores)
//!
//! Actions:
//!   outcomes       checks candidate element sets in `inputs/candidates.json`
//!   outputs        runs all cases, evaluates look angles at each pass event,
//!                  and writes `outputs/<side>/<case>.json`
//!   warm <case>    in-process warm timing with pre-parsed `ElementSet`s
//!   cold <case>    reads inputs, parses TLEs and runs the pass search once

use std::hint::black_box;
use std::path::Path;
use std::time::Instant as WallInstant;

use reference_comparison::{hex_f64, measure, print_timing, read_json, write_json, Args};
use serde_json::{json, Map, Value};
use sidereon_core::astro::passes::{
    find_exact_passes_batch_parallel, find_exact_passes_batch_serial, look_angle_arc_at_instants,
    propagate_teme_arc, ExactSatellitePass, GroundStation, LookAngle, PassError, PassFinderOptions,
    UtcInstant,
};
use sidereon_core::astro::sgp4::{ElementSet, Error as Sgp4Error, Prediction, Satellite};
use sidereon_core::astro::time::{Instant as AstroInstant, InstantRepr, TimeScale};
use sidereon_core::astro::tle;

const CASES: [&str; 2] = ["passes_20x100", "passes_20x1000"];
const NON_FINITE_RESULT: &str = "non-finite state returned as a result";

struct Case {
    stations: Vec<GroundStation>,
    elements: Vec<ElementSet>,
    start: UtcInstant,
    end: UtcInstant,
    options: PassFinderOptions,
}

fn parse_station(row: &Value) -> GroundStation {
    GroundStation {
        latitude_deg: hex_f64(&row["latitude_deg_bits"]),
        longitude_deg: hex_f64(&row["longitude_deg_bits"]),
        altitude_m: hex_f64(&row["altitude_m_bits"]),
    }
}

fn parse_elements(row: &Value) -> ElementSet {
    let line1 = row[1].as_str().expect("TLE line 1");
    let line2 = row[2].as_str().expect("TLE line 2");
    tle::parse(line1, line2)
        .expect("parse TLE")
        .elements
        .to_element_set()
        .expect("convert TLE to element set")
}

fn load_case(workdir: &Path, case: &str) -> Case {
    let doc = read_json(&workdir.join("inputs").join(format!("{case}.json")));
    let start = UtcInstant::from_unix_microseconds(doc["start_unix_us"].as_i64().unwrap());
    let end = UtcInstant::from_unix_microseconds(doc["end_unix_us"].as_i64().unwrap());
    let mask_deg = hex_f64(&doc["mask_deg_bits"]);
    let mut options = PassFinderOptions::default();
    options.elevation_mask_deg = mask_deg;
    let stations = doc["stations"]
        .as_array()
        .expect("stations")
        .iter()
        .map(parse_station)
        .collect();
    let elements = doc["satellites"]
        .as_array()
        .expect("satellites")
        .iter()
        .map(parse_elements)
        .collect();
    Case {
        stations,
        elements,
        start,
        end,
        options,
    }
}

fn search_all(side: &str, case: &Case) -> Vec<Vec<Vec<ExactSatellitePass>>> {
    let mut per_station = Vec::with_capacity(case.stations.len());
    for &station in &case.stations {
        let batch = match side {
            "rust" => find_exact_passes_batch_serial(
                &case.elements,
                station,
                case.start,
                case.end,
                case.options,
            ),
            "rust-parallel" => find_exact_passes_batch_parallel(
                &case.elements,
                station,
                case.start,
                case.end,
                case.options,
            ),
            other => panic!("unknown side {other}"),
        };
        let mut sat_passes = Vec::with_capacity(batch.len());
        for res in batch {
            sat_passes.push(res.expect("exact pass search"));
        }
        per_station.push(sat_passes);
    }
    per_station
}

fn bits(value: f64) -> Value {
    Value::String(format!("{:016x}", value.to_bits()))
}

fn tt_split_values(instant: AstroInstant) -> (f64, f64, bool) {
    match (instant.scale, instant.repr) {
        (TimeScale::Tt, InstantRepr::JulianDate(split)) => (split.jd_whole, split.fraction, false),
        (TimeScale::Utc, InstantRepr::Nanos(nanos)) => {
            assert_eq!(
                nanos % 1_000,
                0,
                "clipped UTC edge must be whole microseconds"
            );
            const UNIX_J2000_US: i128 = 946_728_000_000_000;
            let utc = UtcInstant::from_unix_microseconds((nanos / 1_000 + UNIX_J2000_US) as i64);
            let ts = utc.try_time_scales().expect("valid UTC edge");
            (ts.jd_whole, ts.tt_fraction, true)
        }
        other => panic!("unexpected pass event instant {other:?}"),
    }
}

fn tt_split_bits(instant: AstroInstant) -> (u64, u64, bool) {
    let (whole, frac, clipped) = tt_split_values(instant);
    assert!(
        whole.is_finite() && frac.is_finite(),
        "non-finite split-JD instant ({whole}, {frac})"
    );
    (whole.to_bits(), frac.to_bits(), clipped)
}

fn instant_finite(instant: AstroInstant) -> bool {
    match (instant.scale, instant.repr) {
        (TimeScale::Tt, InstantRepr::JulianDate(split)) => {
            split.jd_whole.is_finite() && split.fraction.is_finite()
        }
        (TimeScale::Utc, InstantRepr::Nanos(nanos)) => {
            if nanos % 1_000 != 0 {
                return false;
            }
            const UNIX_J2000_US: i128 = 946_728_000_000_000;
            let Some(us) = (nanos / 1_000).checked_add(UNIX_J2000_US) else {
                return false;
            };
            let Ok(us_i64) = i64::try_from(us) else {
                return false;
            };
            let utc = UtcInstant::from_unix_microseconds(us_i64);
            matches!(
                utc.try_time_scales(),
                Some(ts) if ts.jd_whole.is_finite() && ts.tt_fraction.is_finite()
            )
        }
        _ => false,
    }
}

fn pass_finite(pass: &ExactSatellitePass) -> bool {
    pass.max_elevation_deg.is_finite()
        && instant_finite(pass.aos)
        && instant_finite(pass.culmination)
        && instant_finite(pass.los)
}

fn look_finite(look: &LookAngle) -> bool {
    look.elevation_deg.is_finite() && look.azimuth_deg.is_finite() && look.range_km.is_finite()
}

fn hex_u64(word: u64) -> Value {
    Value::String(format!("{word:016x}"))
}

fn sgp4_outcome(error: &Sgp4Error) -> String {
    match error {
        Sgp4Error::Sgp4 { code } => format!("code {code}"),
        Sgp4Error::NonFiniteOutput { .. } => "non-finite".into(),
        _ => "refused".into(),
    }
}

fn teme_arc_outcome(result: &Result<Vec<Prediction>, Sgp4Error>) -> (String, Option<String>) {
    match result {
        Ok(preds)
            if preds.iter().all(|p| {
                p.position.iter().all(|v| v.is_finite()) && p.velocity.iter().all(|v| v.is_finite())
            }) =>
        {
            ("ok".into(), None)
        }
        Ok(_) => (
            NON_FINITE_RESULT.into(),
            Some("Sidereon returned a non-finite TEME state without an error".into()),
        ),
        Err(err) => (sgp4_outcome(err), Some(err.to_string())),
    }
}

fn pass_batch_outcome(
    result: &Result<Vec<ExactSatellitePass>, PassError>,
) -> (String, Option<String>) {
    match result {
        Ok(passes) if passes.iter().all(pass_finite) => ("ok".into(), None),
        Ok(_) => (
            NON_FINITE_RESULT.into(),
            Some("Sidereon returned a non-finite pass without an error".into()),
        ),
        Err(err) => ("refused".into(), Some(err.to_string())),
    }
}

fn encode_pass_row(
    st_idx: usize,
    sat_idx: usize,
    pass: &ExactSatellitePass,
    looks: &[LookAngle],
) -> Value {
    assert!(
        pass_finite(pass),
        "non-finite pass for station {st_idx}, satellite {sat_idx}"
    );
    assert_eq!(
        looks.len(),
        3,
        "expected AOS, culmination, and LOS look angles"
    );
    assert!(
        looks.iter().all(look_finite),
        "non-finite look angle for station {st_idx}, satellite {sat_idx}"
    );
    let (aos_w, aos_f, aos_c) = tt_split_bits(pass.aos);
    let (culm_w, culm_f, culm_c) = tt_split_bits(pass.culmination);
    let (los_w, los_f, los_c) = tt_split_bits(pass.los);
    json!([
        st_idx,
        sat_idx,
        hex_u64(aos_w),
        hex_u64(aos_f),
        aos_c,
        hex_u64(culm_w),
        hex_u64(culm_f),
        culm_c,
        hex_u64(los_w),
        hex_u64(los_f),
        los_c,
        bits(pass.max_elevation_deg),
        bits(looks[0].elevation_deg),
        bits(looks[0].azimuth_deg),
        bits(looks[0].range_km),
        bits(looks[1].elevation_deg),
        bits(looks[1].azimuth_deg),
        bits(looks[1].range_km),
        bits(looks[2].elevation_deg),
        bits(looks[2].azimuth_deg),
        bits(looks[2].range_km),
    ])
}

fn outcomes(workdir: &Path) {
    let doc = read_json(&workdir.join("inputs/candidates.json"));
    let start = UtcInstant::from_unix_microseconds(doc["start_unix_us"].as_i64().unwrap());
    let end = UtcInstant::from_unix_microseconds(doc["end_unix_us"].as_i64().unwrap());
    let mask_deg = hex_f64(&doc["mask_deg_bits"]);
    let mut options = PassFinderOptions::default();
    options.elevation_mask_deg = mask_deg;
    let stations: Vec<GroundStation> = doc["stations"]
        .as_array()
        .expect("stations")
        .iter()
        .map(parse_station)
        .collect();
    let rows = doc["satellites"].as_array().expect("satellites");
    let mut results = vec!["ok".to_string(); rows.len()];
    let mut details = Map::new();

    let start_us = start.unix_microseconds();
    let end_us = end.unix_microseconds();
    let step_us = (end_us - start_us) / 144;
    let grid: Vec<UtcInstant> = (0..=144)
        .map(|k| UtcInstant::from_unix_microseconds(start_us + k * step_us))
        .collect();

    let mut valid_indices = Vec::with_capacity(rows.len());
    let mut elements = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let line1 = row[1].as_str().expect("line 1");
        let line2 = row[2].as_str().expect("line 2");
        match tle::parse(line1, line2).and_then(|parsed| parsed.elements.to_element_set()) {
            Ok(el) => match Satellite::from_elements(&el) {
                Ok(sat) => {
                    let (token, detail) = teme_arc_outcome(&propagate_teme_arc(&sat, &grid));
                    if token == "ok" {
                        valid_indices.push(index);
                        elements.push(el);
                    } else {
                        results[index] = token;
                        if let Some(msg) = detail {
                            details.insert(index.to_string(), json!(msg));
                        }
                    }
                }
                Err(err) => {
                    results[index] = sgp4_outcome(&err);
                    details.insert(index.to_string(), json!(err.to_string()));
                }
            },
            Err(err) => {
                results[index] = "refused".into();
                details.insert(index.to_string(), json!(err.to_string()));
            }
        }
    }

    if !elements.is_empty() && !stations.is_empty() {
        // Verify pass search succeeds on the first station and emits only
        // finite passes.
        let batch = find_exact_passes_batch_serial(&elements, stations[0], start, end, options);
        for (slot, res) in batch.into_iter().enumerate() {
            let (token, detail) = pass_batch_outcome(&res);
            if token != "ok" {
                let orig = valid_indices[slot];
                results[orig] = token;
                if let Some(msg) = detail {
                    details.insert(orig.to_string(), json!(msg));
                }
            }
        }
    }

    let dir = workdir.join("inputs/outcomes");
    std::fs::create_dir_all(&dir).expect("create outcomes");
    write_json(
        &dir.join("rust.json"),
        &json!({ "side": "rust", "outcomes": results, "details": details }),
    );
}

fn run_outputs(side: &str, workdir: &Path) {
    let out_dir = workdir.join("outputs").join(side);
    std::fs::create_dir_all(&out_dir).expect("create outputs");
    for name in CASES {
        let case = load_case(workdir, name);
        let t0 = WallInstant::now();
        let all_passes = search_all(side, &case);
        let elapsed_s = t0.elapsed().as_secs_f64();

        let satellites: Vec<Satellite> = case
            .elements
            .iter()
            .map(|el| Satellite::from_elements(el).expect("valid satellite"))
            .collect();

        let mut rows: Vec<Value> = Vec::new();
        for (st_idx, (&station, sat_list)) in case.stations.iter().zip(&all_passes).enumerate() {
            for (sat_idx, passes) in sat_list.iter().enumerate() {
                let sat = &satellites[sat_idx];
                for pass in passes {
                    let instants = [pass.aos, pass.culmination, pass.los];
                    let looks = look_angle_arc_at_instants(sat, station, &instants)
                        .expect("look angles at pass events");
                    rows.push(encode_pass_row(st_idx, sat_idx, pass, &looks));
                }
            }
        }
        let pairs = case.stations.len() * case.elements.len();
        write_json(
            &out_dir.join(format!("{name}.json")),
            &json!({
                "case": name,
                "stations": case.stations.len(),
                "satellites": case.elements.len(),
                "pairs": pairs,
                "pass_count": rows.len(),
                "elapsed_s": elapsed_s,
                "per_pair_s": if pairs > 0 { elapsed_s / pairs as f64 } else { 0.0 },
                "passes": rows,
            }),
        );
    }
}

fn main() {
    let args = Args::parse();
    assert!(
        args.side == "rust" || args.side == "rust-parallel",
        "unknown side {}",
        args.side
    );
    match args.action.as_str() {
        "outcomes" => {
            assert_eq!(args.side, "rust", "outcomes runs on the serial rust side");
            outcomes(&args.workdir);
        }
        "outputs" => run_outputs(&args.side, &args.workdir),
        "warm" => {
            let case = load_case(&args.workdir, args.case());
            print_timing(args.case(), &measure(|| search_all(&args.side, &case)));
        }
        "cold" => {
            let case = load_case(&args.workdir, args.case());
            black_box(search_all(&args.side, &case));
        }
        other => panic!("unknown action {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sidereon_core::astro::time::JulianDateSplit;

    const ISS_L1: &str = "1 25544U 98067A   26095.55331950  .00008543  00000+0  16420-3 0  9998";
    const ISS_L2: &str = "2 25544  51.6328 299.5432 0006351 274.8255  85.2008 15.48786980560492";

    fn sample_pass_and_looks() -> (ExactSatellitePass, Vec<LookAngle>, Prediction) {
        let elements = tle::parse(ISS_L1, ISS_L2)
            .expect("parse ISS TLE")
            .elements
            .to_element_set()
            .expect("convert TLE");
        let sat = Satellite::from_elements(&elements).expect("init satellite");
        let station = GroundStation {
            latitude_deg: 51.0,
            longitude_deg: 0.0,
            altitude_m: 100.0,
        };
        // 2025-01-09T00:00:00Z to 2025-01-10T00:00:00Z
        let start = UtcInstant::from_unix_microseconds(1_736_380_800_000_000);
        let end = UtcInstant::from_unix_microseconds(1_736_467_200_000_000);
        let mut options = PassFinderOptions::default();
        options.elevation_mask_deg = 10.0;
        let preds = propagate_teme_arc(&sat, &[start]).expect("propagate");
        let batch = find_exact_passes_batch_serial(&[elements], station, start, end, options);
        let passes = batch
            .into_iter()
            .next()
            .expect("batch entry")
            .expect("passes");
        let pass = *passes.first().expect("at least one pass over station");
        let looks =
            look_angle_arc_at_instants(&sat, station, &[pass.aos, pass.culmination, pass.los])
                .expect("look angles");
        let pred = preds.into_iter().next().expect("prediction");
        (pass, looks, pred)
    }

    #[test]
    fn teme_arc_outcome_flags_nan_inside_ok_as_non_finite_result() {
        let (_, _, mut pred) = sample_pass_and_looks();
        assert_eq!(teme_arc_outcome(&Ok(vec![pred.clone()])).0, "ok");

        pred.position[0] = f64::NAN;
        let (token, detail) = teme_arc_outcome(&Ok(vec![pred]));
        assert_eq!(token, NON_FINITE_RESULT);
        assert!(detail.is_some());
    }

    #[test]
    fn pass_batch_outcome_flags_nan_fields_inside_ok_as_non_finite_result() {
        let (pass, _, _) = sample_pass_and_looks();
        assert_eq!(pass_batch_outcome(&Ok(vec![pass])).0, "ok");

        let mut bad_el = pass;
        bad_el.max_elevation_deg = f64::NAN;
        assert_eq!(pass_batch_outcome(&Ok(vec![bad_el])).0, NON_FINITE_RESULT);

        let mut bad_time = pass;
        bad_time.aos = AstroInstant::from_julian_date(
            TimeScale::Tt,
            JulianDateSplit {
                jd_whole: f64::NAN,
                fraction: 0.0,
            },
        );
        assert_eq!(pass_batch_outcome(&Ok(vec![bad_time])).0, NON_FINITE_RESULT);
    }

    #[test]
    #[should_panic(expected = "non-finite pass")]
    fn encode_pass_row_rejects_nan_max_elevation() {
        let (mut pass, looks, _) = sample_pass_and_looks();
        pass.max_elevation_deg = f64::NAN;
        let _ = encode_pass_row(0, 0, &pass, &looks);
    }

    #[test]
    #[should_panic(expected = "non-finite pass")]
    fn encode_pass_row_rejects_nan_event_split_jd() {
        let (mut pass, looks, _) = sample_pass_and_looks();
        pass.los = AstroInstant::from_julian_date(
            TimeScale::Tt,
            JulianDateSplit {
                jd_whole: 2460684.0,
                fraction: f64::NAN,
            },
        );
        let _ = encode_pass_row(0, 0, &pass, &looks);
    }

    #[test]
    #[should_panic(expected = "non-finite look angle")]
    fn encode_pass_row_rejects_nan_look_angle() {
        let (pass, mut looks, _) = sample_pass_and_looks();
        looks[1].azimuth_deg = f64::NAN;
        let _ = encode_pass_row(0, 0, &pass, &looks);
    }
}
