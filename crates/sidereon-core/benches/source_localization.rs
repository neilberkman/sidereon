//! Cost of a source localization solve for small sensor arrays: time per call
//! and, printed once per case, heap allocations per call.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use sidereon_core::source_localization::{
    closed_form_initial_guess, locate_source_batch_parallel, locate_source_batch_serial,
    locate_source_with, source_crlb, source_dop, Sensor, SourceLocateConfig, SourceSolveMode,
};
use trust_region_least_squares::loss::Loss;

struct Counting;

thread_local! {
    /// A counter for each thread: one shared by all would slow down the parallel cases.
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.set(ALLOCATIONS.get() + 1);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        System.dealloc(pointer, layout)
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.set(ALLOCATIONS.get() + 1);
        System.realloc(pointer, layout, size)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Metres per second in air.
const SPEED: f64 = 343.0;
const SIGMA_S: f64 = 1.0e-4;
const EVENTS: usize = 64;

/// Uniform numbers in [0, 1) from SplitMix64.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// Where the coordinates of an array lie.
#[derive(Clone, Copy)]
enum Frame {
    /// Around the origin, on whole metres.
    WholeMetres,
    /// Around a map coordinate of several hundred kilometres, with fractions.
    Map,
}

struct Array {
    sensors: Vec<Sensor>,
    source: Vec<f64>,
    /// Arrival times of [`EVENTS`] events inside the array.
    events: Vec<Vec<f64>>,
}

fn array(dimension: usize, count: usize, frame: Frame) -> Array {
    let mut numbers = Numbers((dimension * 100 + count) as u64);
    let offset = [500_123.456, 5_400_321.654, 412.345];
    let half_width = [500.0, 500.0, 60.0];
    let mut point = |scale: f64, whole: bool| -> Vec<f64> {
        (0..dimension)
            .map(|axis| {
                let x = scale * half_width[axis] * (2.0 * numbers.next() - 1.0);
                match frame {
                    Frame::WholeMetres if whole => x.round(),
                    Frame::WholeMetres => x,
                    Frame::Map => offset[axis] + x,
                }
            })
            .collect()
    };
    let sensors: Vec<Sensor> = (0..count).map(|_| Sensor::new(point(1.0, true))).collect();
    let sources: Vec<Vec<f64>> = (0..EVENTS).map(|_| point(0.6, false)).collect();
    let mut noise = Numbers(7);
    let events = sources
        .iter()
        .map(|source| {
            sensors
                .iter()
                .map(|sensor| {
                    let range = sensor
                        .position_m
                        .iter()
                        .zip(source)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>()
                        .sqrt();
                    12.5 + range / SPEED + SIGMA_S * (2.0 * noise.next() - 1.0)
                })
                .collect()
        })
        .collect();
    Array {
        sensors,
        source: sources[0].clone(),
        events,
    }
}

fn config(mode: SourceSolveMode, include_influence: bool) -> SourceLocateConfig {
    let mut config = SourceLocateConfig::default();
    config.options.mode = mode;
    config.options.timing_sigma_s = SIGMA_S;
    config.include_influence = include_influence;
    config
}

/// Solve every event once and return how many have a solution.
fn solve(array: &Array, config: &SourceLocateConfig) -> usize {
    array
        .events
        .iter()
        .filter(|times| {
            black_box(locate_source_with(
                black_box(&array.sensors),
                black_box(times),
                SPEED,
                config,
            ))
            .is_ok()
        })
        .count()
}

fn allocations(run: impl FnOnce()) -> u64 {
    let before = ALLOCATIONS.get();
    run();
    ALLOCATIONS.get() - before
}

const TOA: SourceSolveMode = SourceSolveMode::Toa;
const TDOA: SourceSolveMode = SourceSolveMode::Tdoa {
    reference_sensor: 0,
};

/// One element is one event: the reported time is that of [`EVENTS`] events.
fn bench_locate(c: &mut Criterion) {
    let mut group = c.benchmark_group("source_localization");
    group.throughput(Throughput::Elements(EVENTS as u64));
    let mut case = |name: String, array: &Array, config: &SourceLocateConfig| {
        let mut solved = 0;
        let count = allocations(|| solved = solve(array, config));
        println!(
            "{name}: {solved} of {EVENTS} events solved, {} allocations per event",
            count / EVENTS as u64
        );
        group.bench_function(BenchmarkId::from_parameter(name), |b| {
            b.iter(|| solve(array, config))
        });
    };
    for (mode_name, mode) in [("toa", TOA), ("tdoa", TDOA)] {
        for dimension in [2, 3] {
            for count in [5, 8, 16] {
                let sensors = array(dimension, count, Frame::WholeMetres);
                for (suffix, influence) in [("", false), ("_influence", true)] {
                    let name = format!("{mode_name}{dimension}d_n{count}{suffix}");
                    case(name, &sensors, &config(mode, influence));
                }
            }
        }
    }
    for count in [8, 16] {
        let sensors = array(3, count, Frame::Map);
        for (suffix, influence) in [("", false), ("_influence", true)] {
            let name = format!("toa3d_n{count}_map{suffix}");
            case(name, &sensors, &config(TOA, influence));
        }
    }
    let mut robust = config(TOA, false);
    robust.options.loss = Loss::Cauchy;
    robust.options.f_scale_s = SIGMA_S;
    case(
        "toa3d_n8_cauchy".into(),
        &array(3, 8, Frame::WholeMetres),
        &robust,
    );
    group.finish();
}

fn bench_parts(c: &mut Criterion) {
    let mut group = c.benchmark_group("source_localization_parts");
    for dimension in [2, 3] {
        for (frame_name, frame) in [("", Frame::WholeMetres), ("_map", Frame::Map)] {
            let array = array(dimension, 8, frame);
            let shape = format!("{dimension}d_n8{frame_name}");
            group.bench_function(BenchmarkId::new("seed", &shape), |b| {
                b.iter(|| {
                    closed_form_initial_guess(
                        black_box(&array.sensors),
                        &array.events[0],
                        SPEED,
                        TOA,
                    )
                })
            });
            group.bench_function(BenchmarkId::new("dop", &shape), |b| {
                b.iter(|| source_dop(black_box(&array.sensors), &array.source, SPEED))
            });
            group.bench_function(BenchmarkId::new("crlb", &shape), |b| {
                b.iter(|| source_crlb(black_box(&array.sensors), &array.source, SPEED, SIGMA_S))
            });
        }
    }
    group.finish();
}

/// One element is one event of a batch of 1,024.
fn bench_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("source_localization_batch");
    group.throughput(Throughput::Elements(1024));
    for (dimension, count, influence) in
        [(2, 5, false), (3, 8, false), (3, 16, false), (3, 16, true)]
    {
        let array = array(dimension, count, Frame::WholeMetres);
        let events: Vec<&[f64]> = (0..1024)
            .map(|i| array.events[i % EVENTS].as_slice())
            .collect();
        let config = config(TOA, influence);
        let suffix = if influence { "_influence" } else { "" };
        let shape = format!("toa{dimension}d_n{count}{suffix}");
        group.bench_function(BenchmarkId::new("serial", &shape), |b| {
            b.iter(|| {
                locate_source_batch_serial(black_box(&array.sensors), &events, SPEED, &config)
            })
        });
        group.bench_function(BenchmarkId::new("parallel", &shape), |b| {
            b.iter(|| {
                locate_source_batch_parallel(black_box(&array.sensors), &events, SPEED, &config)
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_locate, bench_parts, bench_batch);
criterion_main!(benches);
