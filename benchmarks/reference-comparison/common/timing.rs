//! Warm timing loop shared by the Rust harnesses; the counterpart of
//! `common/bench_timing.h`, with the same plan arguments and the same JSON line.

use std::time::Instant;

/// Untimed warm-up calls, then sample bounds and the minimum measured time.
#[derive(Clone, Copy)]
pub struct Plan {
    pub warmup: u64,
    pub min_samples: usize,
    pub max_samples: usize,
    pub min_total_ms: u128,
}

impl Plan {
    /// Read `<warmup> <min_samples> <max_samples> <min_total_ms>`.
    pub fn from_args(args: &[String]) -> Self {
        let number = |i: usize| -> u128 {
            args.get(i)
                .and_then(|value| value.parse().ok())
                .unwrap_or_else(|| panic!("timing plan argument {i}"))
        };
        let plan = Self {
            warmup: number(0) as u64,
            min_samples: number(1) as usize,
            max_samples: number(2) as usize,
            min_total_ms: number(3),
        };
        assert!(plan.min_samples >= 1 && plan.max_samples >= plan.min_samples);
        plan
    }
}

/// Call `f(i)` `plan.warmup` times untimed, then time one call per sample and
/// print `{"name", "calls_per_sample", "warmup", "samples_ns"}`.
pub fn measure<F: FnMut(u64)>(name: &str, calls_per_sample: u64, plan: Plan, mut f: F) {
    for i in 0..plan.warmup {
        f(i);
    }
    let limit = plan.min_total_ms * 1_000_000;
    let mut samples: Vec<u128> = Vec::with_capacity(plan.max_samples);
    let mut total = 0u128;
    let mut i = plan.warmup;
    while samples.len() < plan.max_samples && (samples.len() < plan.min_samples || total < limit) {
        let start = Instant::now();
        f(i);
        let elapsed = start.elapsed().as_nanos();
        samples.push(elapsed);
        total += elapsed;
        i += 1;
    }
    let list = samples
        .iter()
        .map(u128::to_string)
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "{{\"name\":\"{name}\",\"calls_per_sample\":{calls_per_sample},\"warmup\":{},\"samples_ns\":[{list}]}}",
        plan.warmup
    );
}
