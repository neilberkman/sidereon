//! Rust side of the sgp4-batch row: `sidereon_core::astro::sgp4`.
//!
//! usage: sgp4-batch rust <action> <workdir> [case]
//!
//! Actions:
//! * `prepare`: write the split Julian dates of the unix-microsecond epochs
//!   (`JulianDate::from_unix_microseconds`, Skyfield's split, which the Python
//!   package also uses) for python-sgp4, and `inputs/outcomes/rust.json`: what
//!   each catalog candidate returns at each catalog epoch, in the outcome
//!   names of `python_side.py` (`OUTCOMES`);
//! * `outputs`, `warm`, `cold`: as in `common/driver.py`.
//!
//! Satellites are read with `Satellite::from_tle` (WGS72, improved mode, as
//! python-sgp4's `twoline2rv`) and propagated with `Satellite::propagate_jd`.

use std::hint::black_box;
use std::path::Path;

use reference_comparison::{
    measure, print_timing, read_f64, read_i64, read_json, write_f64, write_json, Args,
};
use serde_json::json;
use sidereon_core::astro::sgp4::{Error, JulianDate, Prediction, Satellite};

fn julian_dates(workdir: &Path, name: &str) -> Vec<JulianDate> {
    let whole = read_f64(&workdir.join(format!("inputs/{name}_jd_whole.f64")));
    let fraction = read_f64(&workdir.join(format!("inputs/{name}_jd_fraction.f64")));
    whole
        .into_iter()
        .zip(fraction)
        .map(|(w, f)| JulianDate(w, f))
        .collect()
}

fn tles(workdir: &Path, file: &str) -> Vec<(String, String)> {
    read_json(&workdir.join("inputs").join(file))["tles"]
        .as_array()
        .expect("tles")
        .iter()
        .map(|row| {
            (
                row[1].as_str().unwrap().to_string(),
                row[2].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

fn single(workdir: &Path) -> Satellite {
    let doc = read_json(&workdir.join("inputs/single.json"));
    Satellite::from_tle(
        doc["line1"].as_str().unwrap(),
        doc["line2"].as_str().unwrap(),
    )
    .expect("single satellite")
}

fn init(tles: &[(String, String)]) -> Vec<Satellite> {
    tles.iter()
        .map(|(l1, l2)| Satellite::from_tle(l1, l2).expect("catalog element set"))
        .collect()
}

fn arc(satellite: &Satellite, times: &[JulianDate]) -> Result<Vec<Prediction>, Error> {
    times.iter().map(|&jd| satellite.propagate_jd(jd)).collect()
}

fn catalog(satellites: &[Satellite], times: &[JulianDate]) -> Vec<Vec<Prediction>> {
    satellites
        .iter()
        .map(|satellite| arc(satellite, times).expect("catalog propagation"))
        .collect()
}

/// The outcome name `python_side.py` gives this result.
fn outcome(result: &Result<Prediction, Error>) -> String {
    match result {
        Ok(p) if p.position.iter().chain(&p.velocity).all(|x| x.is_finite()) => "ok".into(),
        Ok(_) => "non-finite state returned as a result".into(),
        Err(Error::Sgp4 { code }) => format!("code {code}"),
        Err(Error::NonFiniteOutput { .. }) => "non-finite".into(),
        Err(_) => "refused".into(),
    }
}

fn prepare(workdir: &Path) {
    for name in ["single", "catalog"] {
        let us = read_i64(&workdir.join(format!("inputs/{name}_unix_us.i64")));
        let jd: Vec<JulianDate> = us
            .iter()
            .map(|&t| JulianDate::from_unix_microseconds(t))
            .collect();
        let whole: Vec<f64> = jd.iter().map(|d| d.0).collect();
        let fraction: Vec<f64> = jd.iter().map(|d| d.1).collect();
        write_f64(&workdir.join(format!("inputs/{name}_jd_whole.f64")), &whole);
        write_f64(
            &workdir.join(format!("inputs/{name}_jd_fraction.f64")),
            &fraction,
        );
    }
    let times = julian_dates(workdir, "catalog");
    let mut details = serde_json::Map::new();
    let outcomes: Vec<serde_json::Value> = tles(workdir, "candidates.json")
        .iter()
        .enumerate()
        .map(|(index, (l1, l2))| {
            let row: Vec<String> = match Satellite::from_tle(l1, l2) {
                Err(error) => {
                    details.insert(index.to_string(), json!(error.to_string()));
                    vec!["refused".to_string(); times.len()]
                }
                Ok(satellite) => times
                    .iter()
                    .map(|&jd| {
                        let result = satellite.propagate_jd(jd);
                        if let Err(error) = &result {
                            details
                                .entry(index.to_string())
                                .or_insert_with(|| json!(error.to_string()));
                        }
                        outcome(&result)
                    })
                    .collect(),
            };
            if row.iter().all(|o| o == "ok") {
                json!("ok")
            } else {
                json!(row)
            }
        })
        .collect();
    let dir = workdir.join("inputs/outcomes");
    std::fs::create_dir_all(&dir).expect("create outcomes");
    write_json(
        &dir.join("rust.json"),
        &json!({ "side": "rust", "outcomes": outcomes, "details": details }),
    );
}

fn flatten(predictions: impl Iterator<Item = Prediction>) -> (Vec<f64>, Vec<f64>) {
    let mut r = Vec::new();
    let mut v = Vec::new();
    for p in predictions {
        r.extend_from_slice(&p.position);
        v.extend_from_slice(&p.velocity);
    }
    (r, v)
}

fn outputs(workdir: &Path) {
    let out = workdir.join("outputs/rust");
    std::fs::create_dir_all(&out).expect("create outputs");
    let (r, v) = flatten(
        arc(&single(workdir), &julian_dates(workdir, "single"))
            .expect("single arc")
            .into_iter(),
    );
    write_f64(&out.join("single_r.f64"), &r);
    write_f64(&out.join("single_v.f64"), &v);
    let satellites = init(&tles(workdir, "catalog.json"));
    let arcs = catalog(&satellites, &julian_dates(workdir, "catalog"));
    let (r, v) = flatten(arcs.into_iter().flatten());
    write_f64(&out.join("catalog_r.f64"), &r);
    write_f64(&out.join("catalog_v.f64"), &v);
}

fn run(workdir: &Path, case: &str, warm: bool) {
    let report = |f: &mut dyn FnMut()| {
        if warm {
            print_timing(case, &measure(f));
        } else {
            f();
        }
    };
    match case {
        "single_1440" => {
            let satellite = single(workdir);
            let times = julian_dates(workdir, "single");
            report(&mut || {
                black_box(arc(&satellite, &times).expect("single arc"));
            });
        }
        "catalog_init" => {
            let tles = tles(workdir, "catalog.json");
            report(&mut || {
                black_box(init(&tles));
            });
        }
        "catalog_1" | "catalog_60" => {
            let satellites = init(&tles(workdir, "catalog.json"));
            let mut times = julian_dates(workdir, "catalog");
            if case == "catalog_1" {
                times.truncate(1);
            }
            report(&mut || {
                black_box(catalog(&satellites, &times));
            });
        }
        other => panic!("unknown case {other}"),
    }
}

fn main() {
    let args = Args::parse();
    assert_eq!(args.side, "rust", "unknown side {}", args.side);
    match args.action.as_str() {
        "prepare" => prepare(&args.workdir),
        "outputs" => outputs(&args.workdir),
        "warm" => run(&args.workdir, args.case(), true),
        "cold" => run(&args.workdir, args.case(), false),
        other => panic!("unknown action {other}"),
    }
}
