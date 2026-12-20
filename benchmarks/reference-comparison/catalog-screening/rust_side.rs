//! Rust side of the catalog-screening row: `sidereon_core::astro::tca`
//! all-against-all screening (`screen_tca_catalog_serial` and
//! `screen_tca_catalog_parallel`) with default options and a 10 km threshold.
//!
//! usage: catalog-screening <side> <action> <workdir> [case]
//!
//! Sides:
//!   rust           `screen_tca_catalog_serial` (single-threaded)
//!   rust-parallel  `screen_tca_catalog_parallel` (all cores, reported apart)
//!
//! Actions:
//!   outcomes       checks candidate element sets in `inputs/candidates.json`
//!   outputs        runs all catalog cases and writes `outputs/<side>/results.json`
//!   warm <case>    in-process warm timing with pre-built `TcaCatalogEntry`s
//!   cold <case>    reads inputs, parses TLEs and runs the screen once

use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use reference_comparison::{hex_f64, hex_vec, measure, print_timing, read_json, write_json, Args};
use serde_json::{json, Map, Value};
use sidereon_core::astro::sgp4::{Error as Sgp4Error, JulianDate, Satellite};
use sidereon_core::astro::tca::{
    screen_tca_catalog_parallel, screen_tca_catalog_serial, TcaCandidate, TcaCatalogEntry,
    TcaCatalogHit, TcaCatalogScreeningOptions, TcaCatalogScreeningReport, TcaCatalogStageCounts,
    TcaWindow,
};
use sidereon_core::astro::tle;

const CASES: [&str; 3] = ["catalog_100", "catalog_300", "catalog_1000"];

struct Case {
    entries: Vec<TcaCatalogEntry>,
    window: TcaWindow,
    threshold_km: f64,
}

fn parse_entry(row: &Value) -> TcaCatalogEntry {
    let name = row[0].as_str().expect("satellite name");
    let line1 = row[1].as_str().expect("TLE line 1");
    let line2 = row[2].as_str().expect("TLE line 2");
    let elements = tle::parse(line1, line2)
        .expect("parse TLE")
        .elements
        .to_element_set()
        .expect("convert TLE to element set");
    TcaCatalogEntry::new(name, elements)
}

fn load_case(workdir: &Path, case: &str) -> Case {
    let doc = read_json(&workdir.join("inputs").join(format!("{case}.json")));
    let start_parts = hex_vec(&doc["start"]);
    let end_parts = hex_vec(&doc["end"]);
    let window = TcaWindow::new(
        JulianDate(start_parts[0], start_parts[1]),
        JulianDate(end_parts[0], end_parts[1]),
    );
    let threshold_km = hex_f64(&doc["threshold_km_bits"]);
    let entries = doc["satellites"]
        .as_array()
        .expect("satellites")
        .iter()
        .map(parse_entry)
        .collect();
    Case {
        entries,
        window,
        threshold_km,
    }
}

fn screen(side: &str, case: &Case) -> TcaCatalogScreeningReport {
    let options = TcaCatalogScreeningOptions::default();
    match side {
        "rust" => screen_tca_catalog_serial(&case.entries, case.window, case.threshold_km, options)
            .expect("serial catalog screening"),
        "rust-parallel" => {
            screen_tca_catalog_parallel(&case.entries, case.window, case.threshold_km, options)
                .expect("parallel catalog screening")
        }
        other => panic!("unknown side {other}"),
    }
}

fn bits(value: f64) -> Value {
    Value::String(format!("{:016x}", value.to_bits()))
}

fn candidate_finite(c: &TcaCandidate) -> bool {
    c.tca_time.0.is_finite()
        && c.tca_time.1.is_finite()
        && c.tca_seconds_since_window_start.is_finite()
        && c.miss_distance_km.is_finite()
        && c.relative_position_km.iter().all(|v| v.is_finite())
        && c.relative_velocity_km_s.iter().all(|v| v.is_finite())
}

fn hit_json(hit: &TcaCatalogHit) -> Value {
    let c = &hit.candidate;
    assert!(
        candidate_finite(c),
        "non-finite candidate for pair ({}, {})",
        hit.primary_index,
        hit.secondary_index
    );
    json!({
        "primary_index": hit.primary_index,
        "primary_name": hit.primary_name,
        "secondary_index": hit.secondary_index,
        "secondary_name": hit.secondary_name,
        "jd": [bits(c.tca_time.0), bits(c.tca_time.1)],
        "seconds": bits(c.tca_seconds_since_window_start),
        "km": bits(c.miss_distance_km),
        "position": c.relative_position_km.iter().copied().map(bits).collect::<Vec<_>>(),
        "velocity": c.relative_velocity_km_s.iter().copied().map(bits).collect::<Vec<_>>(),
    })
}

fn stats_json(stats: TcaCatalogStageCounts) -> Value {
    json!({
        "pairs_total": stats.pairs_total,
        "discarded_radial": stats.discarded_radial,
        "discarded_orbit_geometry": stats.discarded_orbit_geometry,
        "discarded_time_window": stats.discarded_time_window,
        "discarded_grid": stats.discarded_grid,
        "searched_pairs": stats.searched_pairs,
        "unbounded_satellites": stats.unbounded_satellites,
        "time_tiles": stats.time_tiles,
    })
}

fn sgp4_outcome(error: &Sgp4Error) -> String {
    match error {
        Sgp4Error::Sgp4 { code } => format!("code {code}"),
        Sgp4Error::NonFiniteOutput { .. } => "non-finite".into(),
        _ => "refused".into(),
    }
}

fn outcomes(workdir: &Path) {
    let doc = read_json(&workdir.join("inputs/candidates.json"));
    let start_parts = hex_vec(&doc["start"]);
    let end_parts = hex_vec(&doc["end"]);
    let window = TcaWindow::new(
        JulianDate(start_parts[0], start_parts[1]),
        JulianDate(end_parts[0], end_parts[1]),
    );
    let threshold_km = hex_f64(&doc["threshold_km_bits"]);
    let rows = doc["satellites"].as_array().expect("satellites");
    let mut results = vec!["ok".to_string(); rows.len()];
    let mut details = Map::new();

    // Parse each TLE first so malformed records report individually, then run
    // `screen_tca_catalog_serial` across the parsed entries so every in-window
    // decay or SGP4 failure is checked identically to the catalog screen.
    let mut valid_indices = Vec::with_capacity(rows.len());
    let mut entries = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let name = row[0].as_str().expect("name");
        let line1 = row[1].as_str().expect("line 1");
        let line2 = row[2].as_str().expect("line 2");
        match tle::parse(line1, line2).and_then(|parsed| parsed.elements.to_element_set()) {
            Ok(elements) => match Satellite::from_elements(&elements) {
                Ok(_) => {
                    valid_indices.push(index);
                    entries.push(TcaCatalogEntry::new(name, elements));
                }
                Err(error) => {
                    results[index] = sgp4_outcome(&error);
                    details.insert(index.to_string(), json!(error.to_string()));
                }
            },
            Err(error) => {
                results[index] = "refused".into();
                details.insert(index.to_string(), json!(error.to_string()));
            }
        }
    }

    if !entries.is_empty() {
        let report = screen_tca_catalog_serial(
            &entries,
            window,
            threshold_km,
            TcaCatalogScreeningOptions::default(),
        )
        .expect("outcomes screening");
        for sat_err in report.errors {
            let orig = valid_indices[sat_err.index];
            results[orig] = sgp4_outcome(&sat_err.error);
            details.insert(orig.to_string(), json!(sat_err.error.to_string()));
        }
        for hit in &report.hits {
            if !candidate_finite(&hit.candidate) {
                for &slot in &[hit.primary_index, hit.secondary_index] {
                    let orig = valid_indices[slot];
                    results[orig] = "non-finite state returned as a result".into();
                    details.insert(
                        orig.to_string(),
                        json!("Sidereon returned a non-finite candidate without an error"),
                    );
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
        "outputs" => {
            let mut document = Map::new();
            for name in CASES {
                let case = load_case(&args.workdir, name);
                let t0 = Instant::now();
                let report = screen(&args.side, &case);
                let elapsed_s = t0.elapsed().as_secs_f64();
                let hits: Vec<Value> = report.hits.iter().map(hit_json).collect();
                let errors: Vec<Value> = report
                    .errors
                    .iter()
                    .map(|e| {
                        json!({
                            "index": e.index,
                            "name": e.name,
                            "error": e.error.to_string(),
                        })
                    })
                    .collect();
                document.insert(
                    name.to_string(),
                    json!({
                        "objects": case.entries.len(),
                        "pairs": (case.entries.len() * case.entries.len().saturating_sub(1)) / 2,
                        "hits": hits,
                        "errors": errors,
                        "stats": stats_json(report.stats),
                        "elapsed_s": elapsed_s,
                    }),
                );
            }
            let out = args.workdir.join("outputs").join(&args.side);
            std::fs::create_dir_all(&out).expect("create outputs");
            write_json(&out.join("results.json"), &Value::Object(document));
        }
        "warm" => {
            let case = load_case(&args.workdir, args.case());
            print_timing(args.case(), &measure(|| screen(&args.side, &case)));
        }
        "cold" => {
            let case = load_case(&args.workdir, args.case());
            black_box(screen(&args.side, &case));
        }
        other => panic!("unknown action {other}"),
    }
}
