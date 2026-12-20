//! Timing and file helpers shared by the Rust sides of the reference-comparison
//! rows.
//!
//! Every side, in every language, follows the same protocol (see
//! `common/timing.py` for the Python twin of [`measure`]):
//!
//! * warm up for `BENCH_WARMUP_S` seconds (at least three calls);
//! * estimate the per-call time from three further calls;
//! * pick `k` calls per sample so one sample lasts about `BENCH_SAMPLE_S`;
//! * take between `BENCH_MIN_SAMPLES` and `BENCH_SAMPLES` samples, as many as
//!   fit in `BENCH_BUDGET_S`;
//! * report each sample's elapsed time divided by `k`.
//!
//! The driver (`common/driver.py`) reduces the samples to a median and an
//! interquartile range.

use std::fs;
use std::hint::black_box;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use serde_json::{json, Value};

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// Per-call timing samples of one warm measurement.
pub struct Timing {
    /// Elapsed nanoseconds of each sample divided by `calls_per_sample`.
    pub per_call_ns: Vec<f64>,
    /// Calls timed back to back in one sample.
    pub calls_per_sample: u64,
    /// Calls made before sampling started.
    pub warmup_calls: u64,
}

/// Warm up `f`, then sample its per-call time as the module documents.
pub fn measure<T>(mut f: impl FnMut() -> T) -> Timing {
    let warmup_s = env_f64("BENCH_WARMUP_S", 1.0);
    let sample_s = env_f64("BENCH_SAMPLE_S", 0.05);
    let budget_s = env_f64("BENCH_BUDGET_S", 60.0);
    let max_samples = env_f64("BENCH_SAMPLES", 31.0) as u64;
    let min_samples = env_f64("BENCH_MIN_SAMPLES", 7.0) as u64;
    let min_warmup = (env_f64("BENCH_MIN_WARMUP", 3.0) as u64).max(1);
    let probe_calls = (env_f64("BENCH_PROBE_CALLS", 3.0) as u64).max(1);

    let start = Instant::now();
    let mut warmup_calls = 0u64;
    while warmup_calls < min_warmup || start.elapsed().as_secs_f64() < warmup_s {
        black_box(f());
        warmup_calls += 1;
    }
    let probe = Instant::now();
    for _ in 0..probe_calls {
        black_box(f());
    }
    warmup_calls += probe_calls;
    let estimate = probe.elapsed().as_secs_f64() / probe_calls as f64;

    let calls_per_sample = ((sample_s / estimate).ceil() as u64).max(1);
    let samples = ((budget_s / (estimate * calls_per_sample as f64)) as u64)
        .clamp(min_samples, max_samples.max(min_samples));
    let mut per_call_ns = Vec::with_capacity(samples as usize);
    for _ in 0..samples {
        let t0 = Instant::now();
        for _ in 0..calls_per_sample {
            black_box(f());
        }
        per_call_ns.push(t0.elapsed().as_nanos() as f64 / calls_per_sample as f64);
    }
    Timing {
        per_call_ns,
        calls_per_sample,
        warmup_calls,
    }
}

/// Print one warm measurement as the JSON line the driver reads.
pub fn print_timing(case: &str, timing: &Timing) {
    let line = json!({
        "case": case,
        "per_call_ns": timing.per_call_ns,
        "calls_per_sample": timing.calls_per_sample,
        "warmup_calls": timing.warmup_calls,
    });
    println!("{line}");
}

/// Parse a binary64 written as hexadecimal bits, with or without `0x`.
pub fn hex_f64(value: &Value) -> f64 {
    let text = value.as_str().expect("hex-bit string");
    let raw = text.strip_prefix("0x").unwrap_or(text);
    f64::from_bits(u64::from_str_radix(raw, 16).expect("hexadecimal bits"))
}

/// Parse an array of hexadecimal-bit binary64 values.
pub fn hex_vec(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("array of hex bits")
        .iter()
        .map(hex_f64)
        .collect()
}

/// Read a JSON document.
pub fn read_json(path: &Path) -> Value {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

/// Write a JSON document.
pub fn write_json(path: &Path, value: &Value) {
    let text = serde_json::to_string_pretty(value).expect("serialize");
    fs::write(path, text).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

/// Read little-endian binary64 values written by [`write_f64`] or NumPy's
/// `tofile` with dtype `<f8`.
pub fn read_f64(path: &Path) -> Vec<f64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(
        bytes.len() % 8,
        0,
        "{} is not a binary64 array",
        path.display()
    );
    let (chunks, _) = bytes.as_chunks::<8>();
    chunks
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect()
}

/// Read little-endian signed 64-bit integers.
pub fn read_i64(path: &Path) -> Vec<i64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(
        bytes.len() % 8,
        0,
        "{} is not an int64 array",
        path.display()
    );
    let (chunks, _) = bytes.as_chunks::<8>();
    chunks
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect()
}

/// Write binary64 values little-endian, readable with NumPy `fromfile('<f8')`.
pub fn write_f64(path: &Path, values: &[f64]) {
    let mut file =
        fs::File::create(path).unwrap_or_else(|e| panic!("create {}: {e}", path.display()));
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    file.write_all(&bytes)
        .unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

/// Command line shared by the Rust sides: `<side> <action> <workdir> [case]`.
pub struct Args {
    /// Implementation variant, for rows with more than one Rust side.
    pub side: String,
    /// `outputs`, `warm`, `cold` or a row-specific preparation step.
    pub action: String,
    /// Row work directory holding `inputs/` and `outputs/`.
    pub workdir: std::path::PathBuf,
    /// Case name for `warm` and `cold`.
    pub case: Option<String>,
}

impl Args {
    /// Parse the process arguments.
    pub fn parse() -> Self {
        let mut args = std::env::args().skip(1);
        let usage = "usage: <side> <action> <workdir> [case]";
        let side = args.next().expect(usage);
        let action = args.next().expect(usage);
        let workdir = args.next().expect(usage).into();
        let case = args.next();
        Self {
            side,
            action,
            workdir,
            case,
        }
    }

    /// The case argument, required for `warm` and `cold`.
    pub fn case(&self) -> &str {
        self.case.as_deref().expect("case name required")
    }
}
