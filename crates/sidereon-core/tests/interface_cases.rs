//! Runs every case in `interface/cases` through the public functions of the engine.
//!
//! `interface/cases/CALLS.md` lists the calls with their inputs, options and results. The
//! same files are read by the packages for C, Go, Python, WebAssembly and Elixir, so a
//! case states one behavior for all of them. Floats are compared bit for bit.
//!
//! `interface_cases/checks.tsv` states for every case with results why they are right: a
//! value known from elsewhere with the distance allowed, or the test that compares the
//! same function with a reference. `write_expected_values` fills in the results of the
//! engine, and only for cases whose checks hold.

#[path = "interface_cases/formats.rs"]
mod formats;
#[path = "interface_cases/geometry.rs"]
mod geometry;
#[path = "interface_cases/orbits.rs"]
mod orbits;
#[path = "interface_cases/positioning.rs"]
mod positioning;
#[path = "interface_cases/products.rs"]
mod products;
#[path = "interface_cases/support.rs"]
mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};
use support::{interface_dir, number, Members, Outcome};

/// The kinds of refusal `CALLS.md` defines.
const ERROR_KINDS: &[&str] = &[
    "invalid_input",
    "unsupported",
    "parse",
    "no_solution",
    "not_found",
    "propagation",
];

/// The largest total size of the shared files.
const MAX_FOLDER_BYTES: u64 = 1_500_000;

struct Case {
    path: PathBuf,
    id: String,
    json: Map<String, Value>,
}

impl Case {
    fn member(&self, name: &str) -> &str {
        self.json[name].as_str().expect("a text")
    }

    fn run(&self) -> Outcome {
        let object = |name: &str| {
            self.json
                .get(name)
                .map(|v| v.as_object().expect("an object"))
        };
        let input = Members::new(format!("{} input", self.id), object("input"));
        let options = Members::new(format!("{} options", self.id), object("options"));
        let call = self.member("call");
        let outcome = positioning::run(call, &input, &options)
            .or_else(|| products::run(call, &input, &options))
            .or_else(|| orbits::run(call, &input, &options))
            .or_else(|| geometry::run(call, &input, &options))
            .or_else(|| formats::run(call, &input, &options))
            .unwrap_or_else(|| panic!("{}: no adapter for {call}", self.id));
        if outcome.is_ok() {
            input.finish();
            options.finish();
        }
        outcome
    }
}

fn json_files(folder: &Path, found: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(folder).unwrap_or_else(|e| panic!("{}: {e}", folder.display()));
    for entry in entries {
        let path = entry.expect("a folder entry").path();
        if path.is_dir() {
            json_files(&path, found);
        } else {
            assert_eq!(
                path.extension().and_then(|e| e.to_str()),
                Some("json"),
                "{path:?}"
            );
            found.push(path);
        }
    }
}

fn cases() -> Vec<Case> {
    let root = interface_dir().join("cases");
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(&root).expect("the folder of the cases") {
        let path = entry.expect("a folder entry").path();
        if path.is_dir() {
            json_files(&path, &mut paths);
        }
    }
    paths.sort();
    assert!(!paths.is_empty(), "no cases in {}", root.display());
    paths
        .into_iter()
        .map(|path| {
            let text = std::fs::read_to_string(&path).expect("a case file");
            let json: Map<String, Value> =
                serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path:?}: {e}"));
            let id = json["id"].as_str().expect("an id").to_string();
            Case { path, id, json }
        })
        .collect()
}

/// The names under `### ` in `CALLS.md`.
fn listed_calls() -> BTreeSet<String> {
    let text = std::fs::read_to_string(interface_dir().join("cases/CALLS.md")).expect("CALLS.md");
    text.lines()
        .filter_map(|line| line.strip_prefix("### "))
        .map(str::to_string)
        .collect()
}

#[test]
fn case_files_follow_the_format() {
    let calls = listed_calls();
    let mut ids = BTreeSet::new();
    let mut used = BTreeSet::new();
    for case in cases() {
        let id = &case.id;
        let known = [
            "format", "id", "feature", "title", "call", "input", "options", "expect",
        ];
        for name in case.json.keys() {
            assert!(
                known.contains(&name.as_str()),
                "{id}: unknown member {name}"
            );
        }
        assert_eq!(case.json["format"], json!(1), "{id}");
        assert!(ids.insert(id.clone()), "{id} is there twice");
        let (area, name) = id.split_once('.').expect("area.name");
        assert!(
            case.path.ends_with(format!("cases/{area}/{name}.json")),
            "{id} is in {}",
            case.path.display()
        );
        assert!(
            case.member("title").len() > 10,
            "{id}: the title says what the case pins"
        );
        assert!(case.json["input"].is_object(), "{id}");
        assert!(
            calls.contains(case.member("call")),
            "{id}: the call is not in CALLS.md"
        );
        used.insert(case.member("call").to_string());
        let expect = case.json["expect"].as_object().expect("an object");
        assert_eq!(expect.len(), 1, "{id}: values or an error");
        if let Some(error) = expect.get("error") {
            let kind = error["kind"].as_str().expect("a kind");
            assert!(ERROR_KINDS.contains(&kind), "{id}: unknown kind {kind}");
        } else {
            let values = expect["values"].as_object().expect("an object");
            assert!(!values.is_empty(), "{id}: no values");
        }
    }
    let unused: Vec<_> = calls.difference(&used).collect();
    assert!(unused.is_empty(), "calls without a case: {unused:?}");
}

#[test]
fn every_shared_file_is_used_and_the_folder_stays_small() {
    let root = interface_dir();
    let all: String = cases()
        .iter()
        .map(|case| std::fs::read_to_string(&case.path).expect("a case file"))
        .collect();
    for entry in std::fs::read_dir(root.join("files")).expect("files/") {
        let name = entry.expect("a folder entry").file_name();
        let name = name.to_str().expect("a plain name");
        if name != "README.md" {
            assert!(
                all.contains(&format!("files/{name}\"")),
                "no case reads files/{name}"
            );
        }
    }
    let bytes = folder_bytes(&root);
    assert!(bytes < MAX_FOLDER_BYTES, "interface/ has {bytes} bytes");
}

fn folder_bytes(folder: &Path) -> u64 {
    std::fs::read_dir(folder)
        .expect("a folder")
        .map(|entry| {
            let path = entry.expect("a folder entry").path();
            if path.is_dir() {
                folder_bytes(&path)
            } else {
                path.metadata().expect("a file").len()
            }
        })
        .sum()
}

/// What differs between the expectation of a case and the outcome of its call.
fn difference(expect: &Map<String, Value>, outcome: &Outcome) -> Option<String> {
    match (expect.get("error"), outcome) {
        (Some(error), Err(refusal)) => {
            if error["kind"] != json!(refusal.kind) {
                return Some(format!("expected {error}, got {refusal:?}"));
            }
            match error.get("field") {
                Some(field) if refusal.field.as_deref() != field.as_str() => {
                    Some(format!("expected {error}, got {refusal:?}"))
                }
                _ => None,
            }
        }
        (Some(error), Ok(_)) => Some(format!("expected {error}, got results")),
        (None, Err(refusal)) => Some(format!("expected results, got {refusal:?}")),
        (None, Ok(values)) => {
            let wrong: Vec<String> = expect["values"]
                .as_object()
                .expect("an object")
                .iter()
                .filter(|(name, value)| values.get(*name) != Some(value))
                .map(|(name, value)| {
                    let got = values.get(name).unwrap_or(&Value::Null);
                    format!("{name}: expected {value}, got {got}")
                })
                .collect();
            (!wrong.is_empty()).then(|| wrong.join("\n    "))
        }
    }
}

#[test]
fn every_case_gives_the_stated_result() {
    let cases = cases();
    let wrong: Vec<String> = cases
        .iter()
        .filter_map(|case| {
            let expect = case.json["expect"].as_object().expect("an object");
            difference(expect, &case.run()).map(|text| format!("{}\n    {text}", case.id))
        })
        .collect();
    assert!(
        wrong.is_empty(),
        "{} of {} cases differ:\n{}",
        wrong.len(),
        cases.len(),
        wrong.join("\n")
    );
    println!("{} cases", cases.len());
}

/// One row of `checks.tsv`.
struct Check {
    value: String,
    rule: String,
    reference: String,
}

fn checks() -> BTreeMap<String, Vec<Check>> {
    let mut checks: BTreeMap<String, Vec<Check>> = BTreeMap::new();
    let lines = include_str!("interface_cases/checks.tsv").lines();
    for line in lines.filter(|line| !line.starts_with('#')).skip(1) {
        let cells: Vec<&str> = line.split('\t').collect();
        let [case, value, rule, reference, reason] = cells[..] else {
            panic!("five columns: {line}");
        };
        assert!(!reason.is_empty(), "a reason: {line}");
        checks.entry(case.to_string()).or_default().push(Check {
            value: value.to_string(),
            rule: rule.to_string(),
            reference: reference.to_string(),
        });
    }
    checks
}

/// The value at a path such as `positions_km.0`.
fn at<'a>(values: &'a Map<String, Value>, path: &str) -> &'a Value {
    let mut names = path.split('.');
    let mut value = &values[names.next().expect("a name")];
    for name in names {
        value = match name.parse::<usize>() {
            Ok(index) => &value[index],
            Err(_) => &value[name],
        };
    }
    value
}

fn numbers(value: &Value) -> Vec<f64> {
    match value {
        Value::Array(list) => list.iter().flat_map(numbers).collect(),
        other => vec![number(other).unwrap_or_else(|| panic!("not a number: {other}"))],
    }
}

fn check_fails(check: &Check, values: &Map<String, Value>) -> Option<String> {
    if check.rule == "test" {
        // The named test compares the function with a reference.
        let (file, name) = check.reference.split_once("::").expect("file::test");
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{file}: {e}"));
        return (!text.contains(&format!("fn {name}("))).then(|| format!("no {name} in {file}"));
    }
    let got = at(values, &check.value);
    let wanted: Value = serde_json::from_str(&check.reference).expect("a JSON reference");
    let holds = match check.rule.split_once(' ') {
        None if check.rule == "is" => *got == wanted,
        Some(("within", tolerance)) => {
            let tolerance: f64 = tolerance.parse().expect("a tolerance");
            let (got, wanted) = (numbers(got), numbers(&wanted));
            got.len() == wanted.len()
                && got
                    .iter()
                    .zip(&wanted)
                    .all(|(a, b)| (a - b).abs() <= tolerance)
        }
        _ => panic!("unknown rule {}", check.rule),
    };
    if holds {
        return None;
    }
    let shown = match got {
        Value::String(_) => number(got).map_or_else(|| got.to_string(), |x| x.to_string()),
        Value::Array(list) if list.iter().all(|x| number(x).is_some()) => {
            format!("{:?}", numbers(got))
        }
        other => other.to_string(),
    };
    Some(format!(
        "{} {} {wanted}: got {shown}",
        check.value, check.rule
    ))
}

/// Why the results of a case cannot be taken as right, if so.
fn unchecked(case: &Case, checks: &BTreeMap<String, Vec<Check>>, outcome: &Outcome) -> Vec<String> {
    let Ok(values) = outcome else {
        return Vec::new();
    };
    let Some(rows) = checks.get(&case.id) else {
        return vec![format!("{}: no check in checks.tsv", case.id)];
    };
    rows.iter()
        .filter_map(|row| check_fails(row, values))
        .map(|text| format!("{}: {text}", case.id))
        .collect()
}

#[test]
fn every_result_has_a_check_that_holds() {
    let checks = checks();
    let cases = cases();
    let ids: BTreeSet<&String> = cases.iter().map(|case| &case.id).collect();
    let stray: Vec<_> = checks.keys().filter(|id| !ids.contains(id)).collect();
    assert!(stray.is_empty(), "checks of no case: {stray:?}");
    let failed: Vec<String> = cases
        .iter()
        .filter(|case| case.json["expect"].get("values").is_some())
        .flat_map(|case| unchecked(case, &checks, &case.run()))
        .collect();
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Fills in the results of the engine for the values that stand as `null` in
/// `"expect": {"values": {"<name>": null}}`, and renews the others:
/// `cargo test -p sidereon-core --test interface_cases -- --ignored write_expected_values`.
/// A case whose checks do not hold, or that expects a refusal, is left as it is.
#[test]
#[ignore = "writes the expected values into the case files"]
fn write_expected_values() {
    let checks = checks();
    let mut refused = Vec::new();
    for mut case in cases() {
        if case.json["expect"].get("values").is_none() {
            continue;
        }
        let outcome = case.run();
        let failed = unchecked(&case, &checks, &outcome);
        let values = match outcome {
            Ok(values) if failed.is_empty() => values,
            Ok(_) => {
                refused.extend(failed);
                continue;
            }
            Err(refusal) => {
                refused.push(format!("{}: {refusal:?}", case.id));
                continue;
            }
        };
        let expected = case.json["expect"]["values"]
            .as_object_mut()
            .expect("an object");
        for (name, value) in expected.iter_mut() {
            *value = values
                .get(name)
                .unwrap_or_else(|| panic!("{}: no result {name}", case.id))
                .clone();
        }
        let mut text = serde_json::to_string_pretty(&case.json).expect("JSON");
        text.push('\n');
        std::fs::write(&case.path, text).expect("write the case");
    }
    assert!(refused.is_empty(), "not written:\n{}", refused.join("\n"));
}
