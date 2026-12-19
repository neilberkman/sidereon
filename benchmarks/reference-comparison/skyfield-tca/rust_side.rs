//! Rust side of the skyfield-tca row: `sidereon_core::astro::tca` with its
//! default options, the Skyfield 1.54 minimum search.
//!
//! usage: skyfield-tca rust <action> <workdir> [case]
//!
//! `outcomes` checks every candidate secondary in `inputs/candidates.json` with
//! `Satellite::from_tle` and `find_tca_candidates` and writes
//! `inputs/outcomes/rust.json`. `pair_1day` calls `find_tca_candidates` once;
//! `screen_1000` calls `screen_tca_candidates_serial` with a threshold of
//! `f64::MAX`, so every minimum is returned. Satellites are initialised before
//! timing, as the Skyfield side builds its `EarthSatellite` objects before
//! timing.

use std::hint::black_box;
use std::path::Path;

use reference_comparison::{hex_vec, measure, print_timing, read_json, write_json, Args};
use serde_json::{json, Map, Value};
use sidereon_core::astro::sgp4::{Error as Sgp4Error, JulianDate, Satellite};
use sidereon_core::astro::tca::{
    find_tca_candidates, screen_tca_candidates_serial, TcaCandidate, TcaError, TcaFinderOptions,
};

struct Case {
    primary: Satellite,
    secondaries: Vec<Satellite>,
    start: JulianDate,
    end: JulianDate,
    screen: bool,
}

fn satellite(line1: &Value, line2: &Value) -> Satellite {
    Satellite::from_tle(line1.as_str().unwrap(), line2.as_str().unwrap()).expect("element set")
}

fn load(workdir: &Path, case: &str) -> Case {
    let (file, screen) = match case {
        "pair_1day" => ("pair.json", false),
        "screen_1000" => ("screen.json", true),
        other => panic!("unknown case {other}"),
    };
    let doc = read_json(&workdir.join("inputs").join(file));
    let date = |key: &str| {
        let parts = hex_vec(&doc[key]);
        JulianDate(parts[0], parts[1])
    };
    let secondaries = if screen {
        doc["secondaries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| satellite(&row[1], &row[2]))
            .collect()
    } else {
        vec![satellite(&doc["secondary"][0], &doc["secondary"][1])]
    };
    Case {
        primary: satellite(&doc["primary"][0], &doc["primary"][1]),
        secondaries,
        start: date("start"),
        end: date("end"),
        screen,
    }
}

/// Every minimum, grouped by secondary in catalog order.
fn search(case: &Case) -> Vec<Vec<TcaCandidate>> {
    let options = TcaFinderOptions::default();
    if case.screen {
        let hits = screen_tca_candidates_serial(
            &case.primary,
            &case.secondaries,
            case.start,
            case.end,
            f64::MAX,
            options,
        )
        .expect("screening");
        let mut out = vec![Vec::new(); case.secondaries.len()];
        for hit in hits {
            out[hit.secondary_index].push(hit.candidate);
        }
        out
    } else {
        vec![find_tca_candidates(
            &case.primary,
            &case.secondaries[0],
            case.start,
            case.end,
            options,
        )
        .expect("pair search")]
    }
}

fn bits(value: f64) -> Value {
    Value::String(format!("{:016x}", value.to_bits()))
}

fn event(c: &TcaCandidate) -> Value {
    json!({
        "jd": [bits(c.tca_time.0), bits(c.tca_time.1)],
        "seconds": bits(c.tca_seconds_since_window_start),
        "km": bits(c.miss_distance_km),
        "position": c.relative_position_km.iter().copied().map(bits).collect::<Vec<_>>(),
        "velocity": c.relative_velocity_km_s.iter().copied().map(bits).collect::<Vec<_>>(),
    })
}

fn candidate_finite(c: &TcaCandidate) -> bool {
    c.tca_time.0.is_finite()
        && c.tca_time.1.is_finite()
        && c.tca_seconds_since_window_start.is_finite()
        && c.miss_distance_km.is_finite()
        && c.relative_position_km.iter().all(|v| v.is_finite())
        && c.relative_velocity_km_s.iter().all(|v| v.is_finite())
}

fn sgp4_outcome(error: &Sgp4Error) -> String {
    match error {
        Sgp4Error::Sgp4 { code } => format!("code {code}"),
        Sgp4Error::NonFiniteOutput { .. } => "non-finite".into(),
        _ => "refused".into(),
    }
}

fn tca_outcome(result: &Result<Vec<TcaCandidate>, TcaError>) -> String {
    match result {
        Ok(candidates) if candidates.iter().all(candidate_finite) => "ok".into(),
        Ok(_) => "non-finite state returned as a result".into(),
        Err(TcaError::Init { source, .. } | TcaError::Propagate { source, .. }) => {
            sgp4_outcome(source)
        }
        Err(_) => "refused".into(),
    }
}

fn outcomes(workdir: &Path) {
    let doc = read_json(&workdir.join("inputs/candidates.json"));
    let date = |key: &str| {
        let parts = hex_vec(&doc[key]);
        JulianDate(parts[0], parts[1])
    };
    let start = date("start");
    let end = date("end");
    let primary = Satellite::from_tle(
        doc["primary"][0].as_str().unwrap(),
        doc["primary"][1].as_str().unwrap(),
    );
    let options = TcaFinderOptions::default();
    let mut details = Map::new();
    let results: Vec<String> = doc["secondaries"]
        .as_array()
        .expect("secondaries")
        .iter()
        .enumerate()
        .map(|(index, row)| match &primary {
            Err(error) => {
                details.insert(index.to_string(), json!(error.to_string()));
                sgp4_outcome(error)
            }
            Ok(primary) => {
                match Satellite::from_tle(row[1].as_str().unwrap(), row[2].as_str().unwrap()) {
                    Err(error) => {
                        details.insert(index.to_string(), json!(error.to_string()));
                        sgp4_outcome(&error)
                    }
                    Ok(secondary) => {
                        let result = find_tca_candidates(primary, &secondary, start, end, options);
                        if let Err(error) = &result {
                            details.insert(index.to_string(), json!(error.to_string()));
                        }
                        tca_outcome(&result)
                    }
                }
            }
        })
        .collect();
    let dir = workdir.join("inputs/outcomes");
    std::fs::create_dir_all(&dir).expect("create outcomes");
    write_json(
        &dir.join("rust.json"),
        &json!({ "side": "rust", "outcomes": results, "details": details }),
    );
}

fn main() {
    let args = Args::parse();
    assert_eq!(args.side, "rust", "unknown side {}", args.side);
    match args.action.as_str() {
        "outcomes" => outcomes(&args.workdir),
        "outputs" => {
            let mut document = serde_json::Map::new();
            for name in ["pair_1day", "screen_1000"] {
                let pairs = search(&load(&args.workdir, name));
                let value: Vec<Vec<Value>> = pairs
                    .iter()
                    .map(|events| events.iter().map(event).collect())
                    .collect();
                document.insert(name.to_string(), json!(value));
            }
            let out = args.workdir.join("outputs/rust");
            std::fs::create_dir_all(&out).expect("create outputs");
            write_json(&out.join("results.json"), &Value::Object(document));
        }
        "warm" => {
            let case = load(&args.workdir, args.case());
            print_timing(args.case(), &measure(|| search(&case)));
        }
        "cold" => {
            let case = load(&args.workdir, args.case());
            black_box(search(&case));
        }
        other => panic!("unknown action {other}"),
    }
}
