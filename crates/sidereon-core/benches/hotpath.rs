// The `exact_math` rows; see `bench_exact_math`.
#![allow(unexpected_cfgs)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use nalgebra::DMatrix;
use sidereon_core::araim::ism::{ConstellationIsm, Ism, SatelliteIsm, SatelliteIsmModel};
use sidereon_core::araim::{
    araim_with_algorithm, AraimAlgorithm, AraimGeometry, AraimRow, IntegrityAllocation,
};
use sidereon_core::astro::iod::{gauss_angles, gibbs, hgibbs};
use sidereon_core::astro::lambert::{battin, DirectionOfEnergy, DirectionOfMotion, LambertError};
use sidereon_core::astro::math::portable;
use sidereon_core::astro::relative::{cw_propagate, cw_stm};
use sidereon_core::astro::time::{Instant, JulianDateSplit, TimeScale};
use sidereon_core::astro::{
    coe2eq, coe2mee, coe2rv, eccentric_to_mean, eccentric_to_true, eq2coe, eq2mee, eq2rv,
    mean_to_eccentric, mean_to_true, mee2coe, mee2eq, mee2rv, propagate_kepler, rv2coe, rv2eq,
    rv2mee, solve_kepler, true_to_eccentric, true_to_mean, CartesianState, ClassicalElements,
    EquinoctialElements, ModifiedEquinoctialElements, OrbitType, RetrogradeFactor,
};
use sidereon_core::constants::F_L1_HZ;
use sidereon_core::dop::LineOfSight;
use sidereon_core::ephemeris::{ObservableEphemerisSource, PreciseEphemerisInterpolant, Sp3};
use sidereon_core::observables::{
    emission_media_batch_at_j2000_s, emission_media_batch_at_j2000_s_into,
    emission_media_batch_at_j2000_s_with_receiver_context_into, EmissionMediaBatch,
    EmissionMediaBatchOptions, EmissionMediaReceiverContext, EmissionMediaStatus,
    ObservableIonosphereCorrection, ObservableMediaOptions,
};
use sidereon_core::positioning::{spp_inputs_from_rinex_obs, Corrections, RinexSppOptions};
use sidereon_core::quality::normality::shapiro_wilk;
use sidereon_core::rinex::observations::ObservationFile;
use sidereon_core::rtcm::{SsrVtecLayer, SsrVtecMessage};
use sidereon_core::tides::solid_earth_tide;
use sidereon_core::{
    atmosphere::{
        nequick_g_delay_m, nequick_g_stec_tecu, tropo_mapping, GalileoNequickCoeffs, Ionex,
        IonexCoveragePolicy, MappingModel, NequickGRayEval,
    },
    geodetic_to_itrf, GnssSatelliteId, GnssSystem, Wgs84Geodetic,
};

/// The crate-private exact arithmetic, compiled into this benchmark.
#[cfg(exact_math)]
#[allow(dead_code, unused_imports)]
#[path = "../src/astro/math/exact/mod.rs"]
mod exact;

/// `astro::math::fma_exact`, which that module takes from its parent, here this
/// file. On `aarch64` both are one instruction.
#[cfg(all(exact_math, target_arch = "aarch64"))]
#[inline(always)]
fn fma_exact(x: f64, y: f64, z: f64) -> f64 {
    #[allow(clippy::disallowed_methods)]
    x.mul_add(y, z)
}

const SP3_BYTES: &[u8] =
    include_bytes!("../tests/fixtures/sp3/IGS0OPSFIN_20261330000_03H_15M_ORB.SP3");
const IONEX_BYTES: &[u8] = include_bytes!("../tests/fixtures/ionex/esa_2024176_first_map_2row.inx");
const OBS_TEXT: &str =
    include_str!("../tests/fixtures/obs/ZIM200CHE_R_20261330000_01H_30S_MO_120epoch.rnx");

struct CountingAlloc;

static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, old: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        unsafe { System.realloc(ptr, old, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[derive(Clone)]
struct BundleRequest {
    satellites: Vec<sidereon_core::GnssSatelliteId>,
    emission_epochs: Vec<f64>,
}

#[derive(Clone)]
struct SolveRequest {
    inputs: sidereon_core::positioning::SolveInputs,
}

struct HotpathFixture {
    precise: PreciseEphemerisInterpolant,
    ionex: Ionex,
    receiver_ecef_m: [f64; 3],
    receiver_context: EmissionMediaReceiverContext,
    bundle: Vec<(usize, Vec<BundleRequest>)>,
    solve: Vec<(usize, Vec<SolveRequest>)>,
}

fn receiver_ecef_m() -> [f64; 3] {
    geodetic_to_itrf(
        Wgs84Geodetic::new(0.0_f64.to_radians(), 0.0_f64.to_radians(), 0.0)
            .expect("valid receiver"),
    )
    .expect("receiver to ECEF")
    .as_array()
}

fn media_options(ionex: &Ionex) -> ObservableMediaOptions<'_> {
    let mut options = ObservableMediaOptions::default();
    options.troposphere = Some(Default::default());
    options.ionosphere = Some(ObservableIonosphereCorrection::IonexWithPolicy(
        ionex,
        // `into()` so this file also compiles against the merge base, where
        // the variant takes the coverage policy itself.
        IonexCoveragePolicy::Hold.into(),
    ));
    options
}

fn bundle_options(ionex: &Ionex) -> EmissionMediaBatchOptions<'_> {
    let mut options = EmissionMediaBatchOptions::default();
    options.carrier_hz = F_L1_HZ;
    options.media = media_options(ionex);
    options.min_elevation_rad = None;
    options
}

fn next_index(index: &mut usize, len: usize) -> usize {
    let current = *index;
    *index += 1;
    if *index == len {
        *index = 0;
    }
    current
}

fn measured_allocs<F, R>(mut f: F) -> (R, u64, u64)
where
    F: FnMut() -> R,
{
    ALLOC_CALLS.store(0, Ordering::Relaxed);
    ALLOC_BYTES.store(0, Ordering::Relaxed);
    let result = f();
    let calls = ALLOC_CALLS.load(Ordering::Relaxed);
    let bytes = ALLOC_BYTES.load(Ordering::Relaxed);
    (result, calls, bytes)
}

fn build_bundle_requests(
    source: &dyn ObservableEphemerisSource,
    sp3: &Sp3,
    receiver_ecef_m: [f64; 3],
    ionex: &Ionex,
    count: usize,
) -> Vec<BundleRequest> {
    let satellites = sp3.satellites();
    let epochs = sp3.epochs_j2000_seconds();
    let mut requests = Vec::new();
    let mut k = 0usize;
    while requests.len() < 64 && k < 512 {
        let epoch_index = 2 + (k * 7) % (epochs.len() - 4);
        let epoch = if k.is_multiple_of(2) {
            epochs[epoch_index]
        } else {
            0.5 * (epochs[epoch_index] + epochs[epoch_index + 1])
        };
        let rotation = (k * 11) % satellites.len();
        let mut sats = Vec::with_capacity(count);
        for offset in 0..satellites.len() {
            let sat = satellites[(rotation + offset) % satellites.len()];
            let probe_epochs = [epoch];
            let probe = emission_media_batch_at_j2000_s(
                source,
                &[sat],
                &probe_epochs,
                receiver_ecef_m,
                bundle_options(ionex),
            )
            .expect("single-satellite bundle probe");
            if probe.element_status(0) == Some(EmissionMediaStatus::Valid) {
                sats.push(sat);
                if sats.len() == count {
                    break;
                }
            }
        }
        if sats.len() < count {
            k += 1;
            continue;
        }
        let emission_epochs = vec![epoch; sats.len()];
        let probe = emission_media_batch_at_j2000_s(
            source,
            &sats,
            &emission_epochs,
            receiver_ecef_m,
            bundle_options(ionex),
        )
        .expect("bundle probe");
        assert_eq!(probe.len(), count);
        requests.push(BundleRequest {
            satellites: sats,
            emission_epochs,
        });
        k += 1;
    }
    assert_eq!(
        requests.len(),
        64,
        "fixture must build valid {count}-satellite bundles"
    );
    requests
}

fn build_solve_requests(sp3: &Sp3, count: usize) -> Vec<SolveRequest> {
    let obs = ObservationFile::parse(OBS_TEXT).expect("parse hotpath OBS fixture");
    let options = RinexSppOptions::default_for(&obs)
        .expect("default signal policy")
        .with_corrections(Corrections::NONE);
    let assembled = spp_inputs_from_rinex_obs(&obs, sp3, &options).expect("assemble SPP inputs");
    let mut requests = Vec::new();
    for epoch in assembled {
        if epoch.inputs.observations.len() < count {
            continue;
        }
        let mut inputs = epoch.inputs.clone();
        inputs.observations.truncate(count);
        if sidereon_core::positioning::solve(sp3, &inputs, false).is_ok() {
            requests.push(SolveRequest { inputs });
        }
        if requests.len() == 64 {
            break;
        }
    }
    assert!(
        !requests.is_empty(),
        "fixture must produce a solvable {count}-satellite epoch"
    );
    requests
}

fn fixture() -> HotpathFixture {
    let sp3 = Sp3::parse(SP3_BYTES).expect("parse hotpath SP3 fixture");
    let precise = PreciseEphemerisInterpolant::from_sp3(&sp3);
    let ionex = Ionex::parse(IONEX_BYTES).expect("parse hotpath IONEX fixture");
    let receiver_ecef_m = receiver_ecef_m();
    let receiver_context =
        EmissionMediaReceiverContext::new(receiver_ecef_m).expect("receiver context");
    let bundle = [4, 8, 12]
        .into_iter()
        .map(|count| {
            (
                count,
                build_bundle_requests(&precise, &sp3, receiver_ecef_m, &ionex, count),
            )
        })
        .collect();
    let solve = [4, 8, 12]
        .into_iter()
        .map(|count| (count, build_solve_requests(&sp3, count)))
        .collect();
    HotpathFixture {
        precise,
        ionex,
        receiver_ecef_m,
        receiver_context,
        bundle,
        solve,
    }
}

fn print_allocation_snapshot(fx: &HotpathFixture) {
    for (count, requests) in &fx.bundle {
        let request = &requests[0];
        let (result, calls, bytes) = measured_allocs(|| {
            emission_media_batch_at_j2000_s(
                &fx.precise,
                &request.satellites,
                &request.emission_epochs,
                fx.receiver_ecef_m,
                bundle_options(&fx.ionex),
            )
            .expect("bundle alloc probe")
        });
        black_box(result);
        eprintln!("alloc hotpath_bundle/{count}_sat calls={calls} bytes={bytes}");

        let mut output = EmissionMediaBatch::with_capacity(request.satellites.len());
        emission_media_batch_at_j2000_s_into(
            &fx.precise,
            &request.satellites,
            &request.emission_epochs,
            fx.receiver_ecef_m,
            bundle_options(&fx.ionex),
            &mut output,
        )
        .expect("bundle alloc probe warm-up");
        let ((), calls, bytes) = measured_allocs(|| {
            emission_media_batch_at_j2000_s_into(
                &fx.precise,
                &request.satellites,
                &request.emission_epochs,
                fx.receiver_ecef_m,
                bundle_options(&fx.ionex),
                &mut output,
            )
            .expect("in-place bundle alloc probe")
        });
        black_box(output);
        eprintln!("alloc hotpath_bundle_into/{count}_sat calls={calls} bytes={bytes}");

        let mut output = EmissionMediaBatch::with_capacity(request.satellites.len());
        emission_media_batch_at_j2000_s_with_receiver_context_into(
            &fx.precise,
            &request.satellites,
            &request.emission_epochs,
            &fx.receiver_context,
            bundle_options(&fx.ionex),
            &mut output,
        )
        .expect("cached receiver bundle alloc probe warm-up");
        let ((), calls, bytes) = measured_allocs(|| {
            emission_media_batch_at_j2000_s_with_receiver_context_into(
                &fx.precise,
                &request.satellites,
                &request.emission_epochs,
                &fx.receiver_context,
                bundle_options(&fx.ionex),
                &mut output,
            )
            .expect("cached receiver bundle alloc probe")
        });
        black_box(output);
        eprintln!("alloc hotpath_bundle_cached/{count}_sat calls={calls} bytes={bytes}");
    }
    for (count, requests) in &fx.solve {
        let request = &requests[0];
        let (result, calls, bytes) = measured_allocs(|| {
            sidereon_core::positioning::solve(&fx.precise, &request.inputs, false)
                .expect("solve alloc probe")
        });
        black_box(result);
        eprintln!("alloc hotpath_solve/{count}_sat calls={calls} bytes={bytes}");
    }
}

fn bench_hotpath(c: &mut Criterion) {
    let fx = fixture();
    print_allocation_snapshot(&fx);

    let mut group = c.benchmark_group("hotpath_bundle");
    for (count, requests) in &fx.bundle {
        group.throughput(Throughput::Elements(1));
        let mut index = 0usize;
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{count}_sat")),
            count,
            |b, _| {
                b.iter(|| {
                    let request = &requests[next_index(&mut index, requests.len())];
                    let result = emission_media_batch_at_j2000_s(
                        black_box(&fx.precise),
                        black_box(&request.satellites),
                        black_box(&request.emission_epochs),
                        black_box(fx.receiver_ecef_m),
                        black_box(bundle_options(&fx.ionex)),
                    )
                    .expect("bundle benchmark");
                    black_box(result);
                })
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group("hotpath_bundle_into");
    for (count, requests) in &fx.bundle {
        group.throughput(Throughput::Elements(1));
        let mut index = 0usize;
        let mut output = EmissionMediaBatch::with_capacity(*count);
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{count}_sat")),
            count,
            |b, _| {
                b.iter(|| {
                    let request = &requests[next_index(&mut index, requests.len())];
                    emission_media_batch_at_j2000_s_into(
                        black_box(&fx.precise),
                        black_box(&request.satellites),
                        black_box(&request.emission_epochs),
                        black_box(fx.receiver_ecef_m),
                        black_box(bundle_options(&fx.ionex)),
                        black_box(&mut output),
                    )
                    .expect("in-place bundle benchmark");
                    black_box(&output);
                })
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group("hotpath_bundle_cached");
    for (count, requests) in &fx.bundle {
        group.throughput(Throughput::Elements(1));
        let mut index = 0usize;
        let mut output = EmissionMediaBatch::with_capacity(*count);
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{count}_sat")),
            count,
            |b, _| {
                b.iter(|| {
                    let request = &requests[next_index(&mut index, requests.len())];
                    sidereon_core::observables::emission_media_batch_at_j2000_s_with_receiver_context_into(
                        black_box(&fx.precise),
                        black_box(&request.satellites),
                        black_box(&request.emission_epochs),
                        black_box(&fx.receiver_context),
                        black_box(bundle_options(&fx.ionex)),
                        black_box(&mut output),
                    )
                    .expect("cached receiver bundle benchmark");
                    black_box(&output);
                })
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group("hotpath_solve");
    for (count, requests) in &fx.solve {
        group.throughput(Throughput::Elements(1));
        let mut index = 0usize;
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{count}_sat")),
            count,
            |b, _| {
                b.iter(|| {
                    let request = &requests[next_index(&mut index, requests.len())];
                    let result = sidereon_core::positioning::solve(
                        black_box(&fx.precise),
                        black_box(&request.inputs),
                        black_box(false),
                    )
                    .expect("solve benchmark");
                    black_box(result);
                })
            },
        );
    }
    group.finish();
}

fn next_linalg_value(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(0xd1342543de82ef95)
        .wrapping_add(0xa4093822299f31d0);
    let fraction = f64::from_bits(0x3fe0000000000000 | (*state >> 12)) - 0.5;
    if *state & 1 == 0 {
        fraction
    } else {
        -fraction
    }
}

fn linalg_matrix(rows: usize, cols: usize, seed: u64) -> DMatrix<f64> {
    let mut state = seed;
    DMatrix::from_fn(rows, cols, |_, _| next_linalg_value(&mut state))
}

fn normal_matrix(order: usize) -> DMatrix<f64> {
    let factor = linalg_matrix(order, order, order as u64);
    let mut normal = &factor.transpose() * &factor;
    for diagonal in 0..order {
        normal[(diagonal, diagonal)] += order as f64 + 1.0;
    }
    normal
}

fn bench_linalg(c: &mut Criterion) {
    let mut products = c.benchmark_group("hotpath_linalg_product");
    for order in [50, 200, 500] {
        let normal = normal_matrix(order);
        products.throughput(Throughput::Elements(1));
        products.bench_with_input(
            BenchmarkId::new("plain_normal", order),
            &normal,
            |b, matrix| b.iter(|| black_box(black_box(matrix) * black_box(matrix))),
        );
        products.bench_with_input(
            BenchmarkId::new("portable_normal", order),
            &normal,
            |b, matrix| {
                b.iter(|| black_box(portable::product(black_box(matrix), black_box(matrix))))
            },
        );
    }

    let jacobian = linalg_matrix(2_000, 200, 0x517cc1b727220a95);
    let transposed = jacobian.transpose();
    products.throughput(Throughput::Elements(1));
    products.bench_function("plain_jacobian_2000x200", |b| {
        b.iter(|| black_box(black_box(&transposed) * black_box(&jacobian)))
    });
    products.bench_function("portable_jacobian_2000x200", |b| {
        b.iter(|| {
            black_box(portable::product(
                black_box(&transposed),
                black_box(&jacobian),
            ))
        })
    });
    products.finish();

    let mut cholesky = c.benchmark_group("hotpath_linalg_cholesky");
    for order in [50, 200, 500] {
        let normal = normal_matrix(order);
        cholesky.throughput(Throughput::Elements(1));
        cholesky.bench_with_input(
            BenchmarkId::new("plain_normal", order),
            &normal,
            |b, matrix| {
                b.iter(|| black_box(black_box(matrix).clone().cholesky().expect("SPD matrix")))
            },
        );
        cholesky.bench_with_input(
            BenchmarkId::new("portable_normal", order),
            &normal,
            |b, matrix| b.iter(|| black_box(portable::cholesky_lower_dynamic(black_box(matrix)))),
        );
    }
    cholesky.finish();
}

fn next_unit_uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    u.max(1.0e-12)
}

fn gaussian_sample(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_unit_uniform(&mut state);
        let u2 = next_unit_uniform(&mut state);
        let radius = (-2.0 * libm::log(u1)).sqrt();
        let (sin_a, cos_a) = libm::sincos(std::f64::consts::TAU * u2);
        out.push(radius * cos_a);
        if out.len() < len {
            out.push(radius * sin_a);
        }
    }
    out
}

fn satellite_ecef_for_az_el(
    lat_rad: f64,
    lon_rad: f64,
    rx: [f64; 3],
    az_rad: f64,
    el_rad: f64,
    orbit_radius_m: f64,
) -> [f64; 3] {
    let (slat, clat) = libm::sincos(lat_rad);
    let (slon, clon) = libm::sincos(lon_rad);
    let east = [-slon, clon, 0.0];
    let north = [-slat * clon, -slat * slon, clat];
    let up = [clat * clon, clat * slon, slat];
    let (sel, cel) = libm::sincos(el_rad);
    let (saz, caz) = libm::sincos(az_rad);
    let dir = [
        cel * (saz * east[0] + caz * north[0]) + sel * up[0],
        cel * (saz * east[1] + caz * north[1]) + sel * up[1],
        cel * (saz * east[2] + caz * north[2]) + sel * up[2],
    ];
    let rd = rx[0] * dir[0] + rx[1] * dir[1] + rx[2] * dir[2];
    let r2 = rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2];
    let dist = -rd + (rd * rd + orbit_radius_m * orbit_radius_m - r2).sqrt();
    [
        rx[0] + dist * dir[0],
        rx[1] + dist * dir[1],
        rx[2] + dist * dir[2],
    ]
}

fn spherical_lat_lon_height_m(pos: [f64; 3], ref_radius_m: f64) -> (f64, f64, f64) {
    let rho = libm::hypot(pos[0], pos[1]);
    let radius = libm::hypot(rho, pos[2]);
    (
        libm::atan2(pos[2], rho).to_degrees(),
        libm::atan2(pos[1], pos[0]).to_degrees(),
        radius - ref_radius_m,
    )
}

fn model_vtec_layer(height: u8, degree: u8, order: u8, seed: u64) -> SsrVtecLayer {
    let (nc, ns) = SsrVtecLayer::coefficient_counts(degree, order);
    let mut state = seed;
    let mut cosine = Vec::with_capacity(nc);
    let mut sine = Vec::with_capacity(ns);
    for i in 0..nc {
        if i == 0 {
            cosine.push(4_000);
        } else {
            cosine.push((next_unit_uniform(&mut state) * 600.0 - 300.0) as i16);
        }
    }
    for _ in 0..ns {
        sine.push((next_unit_uniform(&mut state) * 600.0 - 300.0) as i16);
    }
    SsrVtecLayer {
        height,
        degree,
        order,
        cosine,
        sine,
    }
}

fn model_vtec_message(layers: Vec<SsrVtecLayer>) -> SsrVtecMessage {
    SsrVtecMessage {
        message_number: 1264,
        igs_ssr_version: None,
        epoch_time_s: 43_200,
        update_interval: 3,
        multiple_message: false,
        iod_ssr: 1,
        provider_id: 256,
        solution_id: 1,
        quality_indicator: 10,
        layers,
        trailing_bits: Vec::new(),
    }
}

fn bench_models(c: &mut Criterion) {
    const STATIONS: &[(f64, f64, f64)] = &[
        (46.877, 7.465, 956.0),
        (37.427, -122.170, 30.0),
        (-33.868, 151.209, 45.0),
        (69.662, 18.940, 100.0),
        (1.352, 103.820, 15.0),
        (-54.801, -68.303, 20.0),
    ];
    const ELEVATIONS_DEG: &[f64] = &[5.0, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0];
    const AZIMUTHS_DEG: &[f64] = &[25.0, 115.0, 205.0, 295.0];

    let vtec_d4 = model_vtec_message(vec![model_vtec_layer(45, 4, 4, 0x104)]);
    let vtec_d12 = model_vtec_message(vec![model_vtec_layer(45, 12, 12, 0x1234_5678)]);
    let vtec_d12_4layer = model_vtec_message(vec![
        model_vtec_layer(25, 12, 12, 0x1111),
        model_vtec_layer(35, 12, 12, 0x2222),
        model_vtec_layer(45, 12, 12, 0x3333),
        model_vtec_layer(55, 12, 12, 0x4444),
    ]);

    let mut vtec_cases = Vec::new();
    let mut vmf_nanos_cases = Vec::new();
    let mut vmf_jd_cases = Vec::new();
    let mut nequick_cases = Vec::new();
    let mut tide_cases = Vec::new();

    for (si, &(lat_deg, lon_deg, height_m)) in STATIONS.iter().enumerate() {
        let geodetic = Wgs84Geodetic::new(lat_deg.to_radians(), lon_deg.to_radians(), height_m)
            .expect("valid ground receiver");
        let rx = geodetic_to_itrf(geodetic)
            .expect("ground receiver ECEF")
            .as_array();
        tide_cases.push((
            rx,
            2020 + si as i32,
            ((si * 2) % 12 + 1) as i32,
            15,
            3.5 + (si as f64) * 2.75,
        ));
        for (ei, &el_deg) in ELEVATIONS_DEG.iter().enumerate() {
            let az_deg = AZIMUTHS_DEG[(si + ei) % AZIMUTHS_DEG.len()];
            let sat_gps = satellite_ecef_for_az_el(
                lat_deg.to_radians(),
                lon_deg.to_radians(),
                rx,
                az_deg.to_radians(),
                el_deg.to_radians(),
                26_560_000.0,
            );
            let sod = ((si * 7 + ei) as f64 * 1_800.0) % 86_400.0;
            vtec_cases.push((rx, sat_gps, sod));

            let day_offset = (si * 53 + ei * 17) as i128;
            let nanos = (26 * 365 + day_offset) * 86_400_000_000_000_i128 + 12_345_678_900_i128;
            vmf_nanos_cases.push((
                el_deg.to_radians(),
                geodetic,
                Instant::from_nanos(TimeScale::Utc, nanos),
            ));
            let jd = JulianDateSplit::new(2_461_000.5 + day_offset as f64, 0.3456)
                .expect("valid split Julian date");
            vmf_jd_cases.push((
                el_deg.to_radians(),
                geodetic,
                Instant::from_julian_date(TimeScale::Utc, jd),
            ));

            let sat_gal = satellite_ecef_for_az_el(
                lat_deg.to_radians(),
                lon_deg.to_radians(),
                rx,
                az_deg.to_radians(),
                el_deg.to_radians(),
                29_600_000.0,
            );
            let (slat, slon, sh) = spherical_lat_lon_height_m(sat_gal, 6_371_200.0);
            nequick_cases.push(NequickGRayEval {
                month: ((si + ei) % 12 + 1) as u8,
                utc_hours: ((si * 3 + ei * 2) % 24) as f64 + 0.5,
                station_lon_deg: lon_deg,
                station_lat_deg: lat_deg,
                station_height_m: height_m,
                satellite_lon_deg: slon,
                satellite_lat_deg: slat,
                satellite_height_m: sh,
            });
        }
    }

    let sw10: Vec<Vec<f64>> = (0..8).map(|k| gaussian_sample(10, 1_000 + k)).collect();
    let sw100: Vec<Vec<f64>> = (0..8).map(|k| gaussian_sample(100, 10_000 + k)).collect();
    let sw1000: Vec<Vec<f64>> = (0..8)
        .map(|k| gaussian_sample(1_000, 100_000 + k))
        .collect();
    let vmf_model = MappingModel::Vmf1 {
        ah: 0.001_234_5,
        aw: 0.000_567_8,
    };
    let nq_coeffs = GalileoNequickCoeffs {
        ai0: 120.5,
        ai1: 0.35,
        ai2: 0.0025,
    };
    let xsun = [1.05e11, -9.8e10, 4.1e10];
    let xmon = [-2.4e8, 2.8e8, -1.1e8];

    // Print allocation snapshots alongside the neighbouring hotpath rows.
    {
        let (rx, sat, sod) = vtec_cases[0];
        let (res, calls, bytes) = measured_allocs(|| {
            vtec_d12
                .evaluate(rx, sat, sod, F_L1_HZ)
                .expect("VTEC alloc probe")
        });
        black_box(res);
        eprintln!("alloc hotpath_models/ssr_vtec_d12 calls={calls} bytes={bytes}");

        for (label, sample) in [
            ("shapiro_wilk_10", &sw10[0]),
            ("shapiro_wilk_100", &sw100[0]),
            ("shapiro_wilk_1000", &sw1000[0]),
        ] {
            let (res, calls, bytes) =
                measured_allocs(|| shapiro_wilk(sample).expect("Shapiro-Wilk alloc probe"));
            black_box(res);
            eprintln!("alloc hotpath_models/{label} calls={calls} bytes={bytes}");
        }

        let (el, g, ep) = vmf_nanos_cases[0];
        let (res, calls, bytes) =
            measured_allocs(|| tropo_mapping(vmf_model, el, g, ep).expect("VMF1 alloc probe"));
        black_box(res);
        eprintln!("alloc hotpath_models/vmf1_mapping calls={calls} bytes={bytes}");

        let (res, calls, bytes) = measured_allocs(|| {
            nequick_g_stec_tecu(&nq_coeffs, &nequick_cases[0]).expect("NeQuick-G alloc probe")
        });
        black_box(res);
        eprintln!("alloc hotpath_models/nequick_g_stec calls={calls} bytes={bytes}");

        let (rx, y, m, d, fhr) = tide_cases[0];
        let (res, calls, bytes) = measured_allocs(|| {
            solid_earth_tide(&rx, y, m, d, fhr, &xsun, &xmon).expect("solid tide alloc probe")
        });
        black_box(res);
        eprintln!("alloc hotpath_models/solid_earth_tide calls={calls} bytes={bytes}");
    }

    let mut group = c.benchmark_group("hotpath_models");
    group.throughput(Throughput::Elements(1));

    for (name, msg) in [
        ("ssr_vtec_d4", &vtec_d4),
        ("ssr_vtec_d12", &vtec_d12),
        ("ssr_vtec_d12_4layer", &vtec_d12_4layer),
    ] {
        let mut index = 0usize;
        group.bench_function(name, |b| {
            b.iter(|| {
                let (rx, sat, sod) = vtec_cases[next_index(&mut index, vtec_cases.len())];
                let result = msg
                    .evaluate(
                        black_box(rx),
                        black_box(sat),
                        black_box(sod),
                        black_box(F_L1_HZ),
                    )
                    .expect("SSR VTEC benchmark");
                black_box(result);
            })
        });
    }

    for (name, samples) in [
        ("shapiro_wilk_10", &sw10),
        ("shapiro_wilk_100", &sw100),
        ("shapiro_wilk_1000", &sw1000),
    ] {
        let mut index = 0usize;
        group.bench_function(name, |b| {
            b.iter(|| {
                let sample = &samples[next_index(&mut index, samples.len())];
                let result = shapiro_wilk(black_box(sample)).expect("Shapiro-Wilk benchmark");
                black_box(result);
            })
        });
    }

    for (name, cases) in [
        ("vmf1_mapping", &vmf_nanos_cases),
        ("vmf1_mapping_jd", &vmf_jd_cases),
    ] {
        let mut index = 0usize;
        group.bench_function(name, |b| {
            b.iter(|| {
                let (el, g, ep) = cases[next_index(&mut index, cases.len())];
                let result = tropo_mapping(
                    black_box(vmf_model),
                    black_box(el),
                    black_box(g),
                    black_box(ep),
                )
                .expect("VMF1 benchmark");
                black_box(result);
            })
        });
    }

    {
        let mut index = 0usize;
        group.bench_function("nequick_g_stec", |b| {
            b.iter(|| {
                let ray = &nequick_cases[next_index(&mut index, nequick_cases.len())];
                let result = nequick_g_stec_tecu(black_box(&nq_coeffs), black_box(ray))
                    .expect("NeQuick-G benchmark");
                black_box(result);
            })
        });
    }

    {
        let mut index = 0usize;
        group.bench_function("solid_earth_tide", |b| {
            b.iter(|| {
                let (rx, y, m, d, fhr) = tide_cases[next_index(&mut index, tide_cases.len())];
                let result = solid_earth_tide(
                    black_box(&rx),
                    black_box(y),
                    black_box(m),
                    black_box(d),
                    black_box(fhr),
                    black_box(&xsun),
                    black_box(&xmon),
                )
                .expect("solid Earth tide benchmark");
                black_box(result);
            })
        });
    }

    group.finish();

    // Cases whose cost differs from that of the rows above.
    let mut group = c.benchmark_group("hotpath_model_cases");
    group.throughput(Throughput::Elements(1));
    {
        let mut index = 0usize;
        group.bench_function("nequick_g_delay", |b| {
            b.iter(|| {
                let ray = &nequick_cases[next_index(&mut index, nequick_cases.len())];
                let result =
                    nequick_g_delay_m(black_box(&nq_coeffs), black_box(ray), black_box(F_L1_HZ))
                        .expect("NeQuick-G benchmark");
                black_box(result);
            })
        });
    }
    let vertical_cases: Vec<NequickGRayEval> = nequick_cases
        .iter()
        .map(|ray| NequickGRayEval {
            satellite_lon_deg: ray.station_lon_deg,
            satellite_lat_deg: ray.station_lat_deg,
            ..*ray
        })
        .collect();
    let orbit_cases: Vec<NequickGRayEval> = nequick_cases
        .iter()
        .map(|ray| NequickGRayEval {
            station_height_m: 700_000.0,
            ..*ray
        })
        .collect();
    for (name, cases) in [
        ("nequick_g_stec_vertical", &vertical_cases),
        ("nequick_g_stec_from_orbit", &orbit_cases),
    ] {
        let mut index = 0usize;
        group.bench_function(name, |b| {
            b.iter(|| {
                let ray = &cases[next_index(&mut index, cases.len())];
                let result = nequick_g_stec_tecu(black_box(&nq_coeffs), black_box(ray))
                    .expect("NeQuick-G benchmark");
                black_box(result);
            })
        });
    }
    // In the zenith the factors are 1 up to the rounding of the angle, and with equal
    // gaps W is 1: results next to a double, which take more digits.
    let (_, geodetic, epoch) = vmf_nanos_cases[0];
    group.bench_function("vmf1_mapping_zenith", |b| {
        b.iter(|| {
            let result = tropo_mapping(
                black_box(vmf_model),
                black_box(std::f64::consts::FRAC_PI_2),
                black_box(geodetic),
                black_box(epoch),
            )
            .expect("VMF1 benchmark");
            black_box(result);
        })
    });
    let sw3: Vec<f64> = gaussian_sample(3, 7);
    let sw5000: Vec<f64> = gaussian_sample(5_000, 9);
    let equal_gaps = vec![-1.0, 0.0, 1.0];
    for (name, sample) in [
        ("shapiro_wilk_3", &sw3),
        ("shapiro_wilk_3_equal_gaps", &equal_gaps),
        ("shapiro_wilk_5000", &sw5000),
    ] {
        group.bench_function(name, |b| {
            b.iter(|| {
                let result = shapiro_wilk(black_box(sample)).expect("Shapiro-Wilk benchmark");
                black_box(result);
            })
        });
    }
    group.finish();

    // The choice of the arithmetic may be missing in a merge base.
    #[cfg(exact_math)]
    {
        use sidereon_core::atmosphere::{nequick_g_stec_tecu_with_arithmetic, NequickGArithmetic};
        let mut index = 0usize;
        c.bench_function("hotpath_exact/nequick_g_stec_fast", |b| {
            b.iter(|| {
                let ray = &nequick_cases[next_index(&mut index, nequick_cases.len())];
                let fast = NequickGArithmetic::Fast;
                let result = nequick_g_stec_tecu_with_arithmetic(
                    black_box(&nq_coeffs),
                    black_box(ray),
                    fast,
                )
                .expect("NeQuick-G benchmark");
                black_box(result);
            })
        });
    }
}

fn next_twobody_uniform(state: &mut u64, lo: f64, hi: f64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    lo + (hi - lo) * ((*state >> 11) as f64 / (1u64 << 53) as f64)
}

fn bench_twobody(c: &mut Criterion) {
    const MU_EARTH: f64 = 398600.4418;
    const COUNT: usize = 400;

    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let coes: Vec<ClassicalElements> = (0..COUNT)
        .map(|_| {
            let a = next_twobody_uniform(&mut state, 6_900.0, 42_000.0);
            let e = next_twobody_uniform(&mut state, 0.0005, 0.05);
            ClassicalElements::new(
                a * (1.0 - e * e),
                e,
                next_twobody_uniform(&mut state, 0.1, 2.8),
                next_twobody_uniform(&mut state, 0.1, 6.2),
                next_twobody_uniform(&mut state, 0.1, 6.2),
                next_twobody_uniform(&mut state, 0.1, 6.2),
            )
        })
        .collect();
    let states: Vec<([f64; 3], [f64; 3])> = coes
        .iter()
        .map(|coe| coe2rv(coe, MU_EARTH).expect("valid orbit state"))
        .collect();
    let eqs: Vec<EquinoctialElements> = coes
        .iter()
        .map(|coe| coe2eq(coe, RetrogradeFactor::Prograde).expect("valid equinoctial"))
        .collect();
    let mees: Vec<ModifiedEquinoctialElements> = coes
        .iter()
        .map(|coe| coe2mee(coe, RetrogradeFactor::Prograde).expect("valid MEE"))
        .collect();
    let mean_anoms: Vec<(f64, f64)> = coes
        .iter()
        .map(|coe| (next_twobody_uniform(&mut state, 0.0, 6.2), coe.ecc))
        .collect();
    let ecc_anoms: Vec<(f64, f64)> = mean_anoms
        .iter()
        .map(|&(m, e)| (mean_to_eccentric(m, e).expect("valid eccentric anomaly"), e))
        .collect();
    let true_anoms: Vec<(f64, f64)> = coes.iter().map(|coe| (coe.nu, coe.ecc)).collect();
    // Circular states to the last bit, whose eccentricity and apsis cancel, and
    // orbits near a parabola.
    let circular_states: Vec<([f64; 3], [f64; 3])> = coes
        .iter()
        .map(|coe| {
            let circle = ClassicalElements {
                ecc: 0.0,
                arglat: coe.nu,
                orbit_type: OrbitType::CircularInclined,
                ..*coe
            };
            coe2rv(&circle, MU_EARTH).expect("valid circular state")
        })
        .collect();
    let eccentric_coes: Vec<ClassicalElements> = coes
        .iter()
        .map(|coe| {
            let e = 0.9 + 2.0 * coe.ecc.min(0.049);
            ClassicalElements::new(coe.p, e, coe.incl, coe.raan, coe.argp, coe.nu)
        })
        .collect();

    let mut group = c.benchmark_group("hotpath_twobody");
    group.throughput(Throughput::Elements(1));

    macro_rules! bench_pool {
        ($name:expr, $pool:expr, |$item:pat_param| $body:expr) => {{
            let mut index = 0usize;
            let pool = &$pool;
            group.bench_function($name, |b| {
                b.iter(|| {
                    let $item = &pool[next_index(&mut index, pool.len())];
                    black_box($body)
                })
            });
        }};
    }

    bench_pool!("rv2coe", states, |(r, v)| {
        rv2coe(black_box(*r), black_box(*v), black_box(MU_EARTH)).expect("rv2coe")
    });
    bench_pool!("coe2rv", coes, |coe| {
        coe2rv(black_box(coe), black_box(MU_EARTH)).expect("coe2rv")
    });
    bench_pool!("solve_kepler", mean_anoms, |&(m, e)| {
        solve_kepler(black_box(m), black_box(e)).expect("solve_kepler")
    });
    bench_pool!("mean_to_eccentric", mean_anoms, |&(m, e)| {
        mean_to_eccentric(black_box(m), black_box(e)).expect("mean_to_eccentric")
    });
    bench_pool!("mean_to_true", mean_anoms, |&(m, e)| {
        mean_to_true(black_box(m), black_box(e)).expect("mean_to_true")
    });
    bench_pool!("eccentric_to_mean", ecc_anoms, |&(ea, e)| {
        eccentric_to_mean(black_box(ea), black_box(e)).expect("eccentric_to_mean")
    });
    bench_pool!("eccentric_to_true", ecc_anoms, |&(ea, e)| {
        eccentric_to_true(black_box(ea), black_box(e)).expect("eccentric_to_true")
    });
    bench_pool!("true_to_eccentric", true_anoms, |&(nu, e)| {
        true_to_eccentric(black_box(nu), black_box(e)).expect("true_to_eccentric")
    });
    bench_pool!("true_to_mean", true_anoms, |&(nu, e)| {
        true_to_mean(black_box(nu), black_box(e)).expect("true_to_mean")
    });
    bench_pool!("propagate_kepler", coes, |coe| {
        propagate_kepler(black_box(coe), black_box(MU_EARTH), black_box(600.0))
            .expect("propagate_kepler")
    });
    bench_pool!("rv2eq", states, |(r, v)| {
        rv2eq(
            black_box(*r),
            black_box(*v),
            black_box(MU_EARTH),
            black_box(RetrogradeFactor::Prograde),
        )
        .expect("rv2eq")
    });
    bench_pool!("eq2rv", eqs, |eq| {
        eq2rv(black_box(eq), black_box(MU_EARTH)).expect("eq2rv")
    });
    bench_pool!("rv2mee", states, |(r, v)| {
        rv2mee(
            black_box(*r),
            black_box(*v),
            black_box(MU_EARTH),
            black_box(RetrogradeFactor::Prograde),
        )
        .expect("rv2mee")
    });
    bench_pool!("mee2rv", mees, |mee| {
        mee2rv(black_box(mee), black_box(MU_EARTH)).expect("mee2rv")
    });
    bench_pool!("coe2eq", coes, |coe| {
        coe2eq(black_box(coe), black_box(RetrogradeFactor::Prograde)).expect("coe2eq")
    });
    bench_pool!("eq2coe", eqs, |eq| eq2coe(black_box(eq)).expect("eq2coe"));
    bench_pool!("coe2mee", coes, |coe| {
        coe2mee(black_box(coe), black_box(RetrogradeFactor::Prograde)).expect("coe2mee")
    });
    bench_pool!("mee2coe", mees, |mee| {
        mee2coe(black_box(mee)).expect("mee2coe")
    });
    bench_pool!("eq2mee", eqs, |eq| eq2mee(black_box(eq)).expect("eq2mee"));
    bench_pool!("mee2eq", mees, |mee| mee2eq(black_box(mee))
        .expect("mee2eq"));
    bench_pool!("classical_elements_new", coes, |coe| {
        ClassicalElements::new(
            black_box(coe.p),
            black_box(coe.ecc),
            black_box(coe.incl),
            black_box(coe.raan),
            black_box(coe.argp),
            black_box(coe.nu),
        )
    });
    bench_pool!("rv2coe_circular", circular_states, |(r, v)| {
        rv2coe(black_box(*r), black_box(*v), black_box(MU_EARTH)).expect("rv2coe")
    });
    bench_pool!("propagate_kepler_eccentric", eccentric_coes, |coe| {
        propagate_kepler(black_box(coe), black_box(MU_EARTH), black_box(600.0))
            .expect("propagate_kepler")
    });

    group.finish();
}

struct IodGaussCase {
    decl: [f64; 3],
    rtasc: [f64; 3],
    site: [[f64; 3]; 3],
}

struct LambertCase {
    r1: [f64; 3],
    r2: [f64; 3],
    v1: [f64; 3],
    dm: DirectionOfMotion,
    de: DirectionOfEnergy,
    nrev: i32,
    dt_s: f64,
}

struct CwCase {
    state: CartesianState,
    mean_motion: f64,
    dt_s: f64,
}

fn next_uniform(state: &mut u64, lo: f64, hi: f64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    let unit = (*state >> 11) as f64 / ((1u64 << 53) as f64);
    lo + (hi - lo) * unit
}

fn solve_lambert(case: &LambertCase) -> Result<([f64; 3], [f64; 3]), LambertError> {
    battin(
        &case.r1, &case.r2, &case.v1, case.dm, case.de, case.nrev, case.dt_s,
    )
}

fn bench_iod_relative(c: &mut Criterion) {
    const MU_KM3_S2: f64 = 398_600.441_5;
    const EARTH_OMEGA_RAD_S: f64 = 7.292_115_9e-5;
    const SECONDS_PER_DAY: f64 = 86_400.0;
    const COUNT: usize = 400;

    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let coes: Vec<ClassicalElements> = (0..COUNT)
        .map(|_| {
            let a = next_uniform(&mut rng, 6_900.0, 42_000.0);
            let e = next_uniform(&mut rng, 0.000_5, 0.05);
            ClassicalElements::new(
                a * (1.0 - e * e),
                e,
                next_uniform(&mut rng, 0.1, 2.8),
                next_uniform(&mut rng, 0.1, 6.2),
                next_uniform(&mut rng, 0.1, 6.2),
                next_uniform(&mut rng, 0.1, 6.2),
            )
        })
        .collect();

    let pos_at = |coe: &ClassicalElements, dt_s: f64| -> [f64; 3] {
        let shifted = propagate_kepler(coe, MU_KM3_S2, dt_s).expect("kepler step");
        coe2rv(&shifted, MU_KM3_S2).expect("coe2rv").0
    };

    let gibbs_triplets: Vec<[[f64; 3]; 3]> = coes
        .iter()
        .map(|coe| [pos_at(coe, -300.0), pos_at(coe, 0.0), pos_at(coe, 300.0)])
        .collect();

    let hgibbs_triplets: Vec<[[f64; 3]; 3]> = coes
        .iter()
        .map(|coe| [pos_at(coe, -60.0), pos_at(coe, 0.0), pos_at(coe, 60.0)])
        .collect();
    let hg_jd1 = 2_460_000.5 - 60.0 / SECONDS_PER_DAY;
    let hg_jd2 = 2_460_000.5;
    let hg_jd3 = 2_460_000.5 + 60.0 / SECONDS_PER_DAY;

    let gauss_cases: Vec<IodGaussCase> = gibbs_triplets
        .iter()
        .map(|tri| {
            let r2_norm =
                (tri[1][0] * tri[1][0] + tri[1][1] * tri[1][1] + tri[1][2] * tri[1][2]).sqrt();
            let scale = 6_378.0 / r2_norm;
            let base = [
                tri[1][0] * scale + 300.0,
                tri[1][1] * scale - 200.0,
                tri[1][2] * scale + 100.0,
            ];
            let mut decl = [0.0; 3];
            let mut rtasc = [0.0; 3];
            let mut site = [[0.0; 3]; 3];
            for k in 0..3 {
                let theta = (k as f64 - 1.0) * 300.0 * EARTH_OMEGA_RAD_S;
                let (sin_t, cos_t) = libm::sincos(theta);
                site[k] = [
                    base[0] * cos_t - base[1] * sin_t,
                    base[0] * sin_t + base[1] * cos_t,
                    base[2],
                ];
                let q = [
                    tri[k][0] - site[k][0],
                    tri[k][1] - site[k][1],
                    tri[k][2] - site[k][2],
                ];
                let q_norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
                rtasc[k] = libm::atan2(q[1], q[0]);
                decl[k] = libm::asin(q[2] / q_norm);
            }
            IodGaussCase { decl, rtasc, site }
        })
        .collect();
    let gauss_jd = [2_460_000.0; 3];
    let gauss_jdf = [
        0.5 - 300.0 / SECONDS_PER_DAY,
        0.5,
        0.5 + 300.0 / SECONDS_PER_DAY,
    ];

    let cw_cases: Vec<CwCase> = (0..COUNT)
        .map(|_| CwCase {
            state: CartesianState::new(
                0.0,
                [
                    next_uniform(&mut rng, -5.0, 5.0),
                    next_uniform(&mut rng, -5.0, 5.0),
                    next_uniform(&mut rng, -2.0, 2.0),
                ],
                [
                    next_uniform(&mut rng, -0.01, 0.01),
                    next_uniform(&mut rng, -0.01, 0.01),
                    next_uniform(&mut rng, -0.005, 0.005),
                ],
            ),
            mean_motion: 0.001_13,
            dt_s: 1_800.0,
        })
        .collect();

    // Ordinary transfers, among them long ways, and transfers with a full
    // revolution on both branches. In `unit`s of the time of flight the least
    // time for `n > 0` revolutions is below `pi (n + 1)`, also the long way.
    let lambert_cases = |rng: &mut u64, nrev: i32| -> Vec<LambertCase> {
        coes.iter()
            .enumerate()
            .map(|(i, coe)| {
                let (r1, r2) = (pos_at(coe, 0.0), pos_at(coe, 1_500.0));
                let raised = next_uniform(rng, 0.95, 1.3);
                let r2 = [r2[0] * raised, r2[1] * raised, r2[2] * raised];
                let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let chord = norm([r2[0] - r1[0], r2[1] - r1[1], r2[2] - r1[2]]);
                let semiperimeter = 0.5 * (norm(r1) + norm(r2) + chord);
                let unit = semiperimeter * (semiperimeter / (2.0 * MU_KM3_S2)).sqrt();
                let least = match nrev {
                    0 => 0.0,
                    n => std::f64::consts::PI * f64::from(n + 1),
                };
                let case = LambertCase {
                    r1,
                    r2,
                    v1: coe2rv(coe, MU_KM3_S2).expect("coe2rv").1,
                    dm: [DirectionOfMotion::Short, DirectionOfMotion::Long]
                        [usize::from(i % 4 == 3)],
                    de: [DirectionOfEnergy::Low, DirectionOfEnergy::High][i % 2],
                    nrev,
                    dt_s: unit * (least + next_uniform(rng, 1.8, 4.0)),
                };
                if let Err(error) = solve_lambert(&case) {
                    panic!("transfer {i} with {nrev} revolutions: {error}");
                }
                case
            })
            .collect()
    };
    let lambert_groups = [("lambert", 0), ("lambert_one_revolution", 1)]
        .map(|(name, nrev)| (name, lambert_cases(&mut rng, nrev)));

    let mut iod_group = c.benchmark_group("hotpath_iod");
    iod_group.throughput(Throughput::Elements(1));
    let mut gibbs_idx = 0usize;
    iod_group.bench_function("gibbs", |b| {
        b.iter(|| {
            let tri = &gibbs_triplets[next_index(&mut gibbs_idx, gibbs_triplets.len())];
            black_box(gibbs(
                black_box(&tri[0]),
                black_box(&tri[1]),
                black_box(&tri[2]),
            ))
        })
    });
    let mut hgibbs_idx = 0usize;
    iod_group.bench_function("hgibbs", |b| {
        b.iter(|| {
            let tri = &hgibbs_triplets[next_index(&mut hgibbs_idx, hgibbs_triplets.len())];
            black_box(hgibbs(
                black_box(&tri[0]),
                black_box(&tri[1]),
                black_box(&tri[2]),
                black_box(hg_jd1),
                black_box(hg_jd2),
                black_box(hg_jd3),
            ))
        })
    });
    let mut gauss_idx = 0usize;
    iod_group.bench_function("gauss_angles", |b| {
        b.iter(|| {
            let case = &gauss_cases[next_index(&mut gauss_idx, gauss_cases.len())];
            black_box(gauss_angles(
                black_box(&case.decl),
                black_box(&case.rtasc),
                black_box(&gauss_jd),
                black_box(&gauss_jdf),
                black_box(&case.site),
            ))
        })
    });
    for (name, cases) in &lambert_groups {
        let mut lambert_idx = 0usize;
        iod_group.bench_function(*name, |b| {
            b.iter(|| {
                let case = &cases[next_index(&mut lambert_idx, cases.len())];
                black_box(solve_lambert(black_box(case)))
            })
        });
    }
    iod_group.finish();

    let mut rel_group = c.benchmark_group("hotpath_relative");
    rel_group.throughput(Throughput::Elements(1));
    let mut stm_idx = 0usize;
    rel_group.bench_function("cw_stm", |b| {
        b.iter(|| {
            let case = &cw_cases[next_index(&mut stm_idx, cw_cases.len())];
            black_box(cw_stm(black_box(case.mean_motion), black_box(case.dt_s)))
        })
    });
    let mut prop_idx = 0usize;
    rel_group.bench_function("cw_propagate", |b| {
        b.iter(|| {
            let case = &cw_cases[next_index(&mut prop_idx, cw_cases.len())];
            black_box(cw_propagate(
                black_box(&case.state),
                black_box(case.mean_motion),
                black_box(case.dt_s),
            ))
        })
    });
    rel_group.finish();
}

const ARAIM_APP_D_V3_1_CINT: [f64; 10] = [
    3.2899, 1.2792, 0.7901, 1.4430, 1.1847, 0.7737, 0.8233, 0.7962, 0.7871, 1.2166,
];
const ARAIM_APP_D_V3_1_CACC: [f64; 10] = [
    2.9774, 0.9667, 0.4776, 1.1305, 0.8722, 0.4612, 0.5108, 0.4837, 0.4746, 0.9041,
];
const ARAIM_APP_D_ROWS: [(GnssSystem, u8, [f64; 3]); 10] = [
    (GnssSystem::Gps, 1, [0.0225, 0.9951, -0.0966]),
    (GnssSystem::Gps, 2, [0.6750, -0.6900, -0.2612]),
    (GnssSystem::Gps, 3, [0.0723, -0.6601, -0.7477]),
    (GnssSystem::Gps, 4, [-0.9398, 0.2553, -0.2269]),
    (GnssSystem::Gps, 5, [-0.5907, -0.7539, -0.2877]),
    (GnssSystem::Galileo, 1, [-0.3236, -0.0354, -0.9455]),
    (GnssSystem::Galileo, 2, [-0.6748, 0.4356, -0.5957]),
    (GnssSystem::Galileo, 3, [0.0938, -0.7004, -0.7075]),
    (GnssSystem::Galileo, 4, [0.5571, 0.3088, -0.7709]),
    (GnssSystem::Galileo, 5, [0.6622, 0.6958, -0.2780]),
];

fn araim_fixture() -> (AraimGeometry, Ism, IntegrityAllocation) {
    let rows = ARAIM_APP_D_ROWS
        .iter()
        .map(|&(system, prn, los)| AraimRow {
            id: GnssSatelliteId::new(system, prn).expect("valid satellite"),
            line_of_sight: LineOfSight::new(-los[2], -los[0], -los[1]),
            system,
            elevation_rad: libm::asin(-los[2]),
        })
        .collect();
    let geometry = AraimGeometry {
        rows,
        receiver: Wgs84Geodetic::new(0.0, 0.0, 0.0).expect("valid receiver"),
        clock_systems: vec![GnssSystem::Gps, GnssSystem::Galileo],
        ut1_degraded: None,
    };
    let constellations = [GnssSystem::Gps, GnssSystem::Galileo]
        .into_iter()
        .map(|system| {
            ConstellationIsm::new(
                system,
                1.0e-4,
                SatelliteIsmModel::new(0.75, 0.5, 0.5, 1.0e-5),
            )
        })
        .collect();
    let satellites = ARAIM_APP_D_ROWS
        .iter()
        .zip(ARAIM_APP_D_V3_1_CINT)
        .zip(ARAIM_APP_D_V3_1_CACC)
        .map(|((&(system, prn, _), cint), cacc)| {
            SatelliteIsm::new_with_effective_sigmas(
                GnssSatelliteId::new(system, prn).expect("valid satellite"),
                0.75,
                0.5,
                0.5,
                1.0e-5,
                cint.sqrt(),
                cacc.sqrt(),
            )
        })
        .collect();
    (
        geometry,
        Ism::new(constellations, satellites),
        IntegrityAllocation::lpv_200(),
    )
}

/// The same geometry with one more satellite, on a clock of its own.
fn araim_with_lone_satellite(geometry: &AraimGeometry, ism: &Ism) -> (AraimGeometry, Ism) {
    let (mut geometry, mut ism) = (geometry.clone(), ism.clone());
    let id = GnssSatelliteId::new(GnssSystem::Glonass, 1).expect("valid satellite");
    let up = 0.644_217_687_237_691;
    geometry.clock_systems.push(id.system);
    geometry.rows.push(AraimRow {
        id,
        line_of_sight: LineOfSight::new(up, 0.643_592_508_556_904_2, 0.413_245_997_415_040_76),
        system: id.system,
        elevation_rad: libm::asin(up),
    });
    ism.constellations.push(ConstellationIsm::new(
        id.system,
        1.0e-4,
        SatelliteIsmModel::new(0.75, 0.5, 0.5, 1.0e-5),
    ));
    ism.satellites.push(SatelliteIsm::new_with_effective_sigmas(
        id,
        0.75,
        0.5,
        0.5,
        1.0e-5,
        ARAIM_APP_D_V3_1_CINT[0].sqrt(),
        ARAIM_APP_D_V3_1_CACC[0].sqrt(),
    ));
    (geometry, ism)
}

fn bench_araim(c: &mut Criterion) {
    let (geometry, ism, allocation) = araim_fixture();
    let (with_lone, ism_with_lone) = araim_with_lone_satellite(&geometry, &ism);
    let cases = [
        (
            "conservative",
            AraimAlgorithm::Conservative,
            &geometry,
            &ism,
        ),
        ("automatic", AraimAlgorithm::MaastAutomatic, &geometry, &ism),
        ("first_pass", AraimAlgorithm::AddFirstPass, &geometry, &ism),
        (
            "lone_satellite",
            AraimAlgorithm::Conservative,
            &with_lone,
            &ism_with_lone,
        ),
    ];
    for &(name, algorithm, geometry, ism) in &cases {
        let (result, calls, bytes) = measured_allocs(|| {
            araim_with_algorithm(geometry, ism, &allocation, algorithm).expect("ARAIM alloc probe")
        });
        black_box(result);
        eprintln!("alloc hotpath_araim/{name} calls={calls} bytes={bytes}");
    }

    let mut group = c.benchmark_group("hotpath_araim");
    for &(name, algorithm, geometry, ism) in &cases {
        group.throughput(Throughput::Elements(1));
        group.bench_with_input(BenchmarkId::from_parameter(name), &algorithm, |b, &alg| {
            b.iter(|| {
                let result = araim_with_algorithm(
                    black_box(geometry),
                    black_box(ism),
                    black_box(&allocation),
                    alg,
                )
                .expect("ARAIM benchmark");
                black_box(result);
            })
        });
    }
    group.finish();
}

/// Double-double functions of the crate-private exact arithmetic, for arguments
/// with a low part. They are built with `RUSTFLAGS="--cfg exact_math"` only,
/// because this file also has to compile against a merge base without that
/// module.
#[cfg(exact_math)]
fn bench_exact_math(c: &mut Criterion) {
    use exact::Dd;

    // 256 arguments spread over an interval by the golden ratio.
    let arguments = |low: f64, high: f64| -> Vec<Dd> {
        (0..256)
            .map(|i| f64::from(i) * 0.618_033_988_749_894_9 % 1.0)
            .map(|part| (Dd::from(3.0 * low) + 3.0 * (high - low) * part) / 3.0)
            .collect()
    };
    let mut group = c.benchmark_group("hotpath_exact");
    group.throughput(Throughput::Elements(1));
    let mut row = |name: &str, low: f64, high: f64, operation: fn(Dd, Dd) -> (Dd, Dd)| {
        let values = arguments(low, high);
        let mut index = 0usize;
        group.bench_function(name, |b| {
            b.iter(|| {
                let i = next_index(&mut index, values.len());
                let (x, y) = (values[i], values[values.len() - 1 - i]);
                black_box(operation(black_box(x), black_box(y)))
            })
        });
    };
    row("product", 1.0, 9.0, |x, y| (x * y, Dd::ZERO));
    row("sin_cos", -7.0, 7.0, |x, _| x.sin_cos());
    row("atan2", -7.0, 7.0, |x, y| (x.atan2(y), Dd::ZERO));
    row("exp", -7.0, 7.0, |x, _| (x.exp(), Dd::ZERO));
    row("ln", 0.1, 70.0, |x, _| (x.ln(), Dd::ZERO));
    row("normal_tail", -7.0, 7.0, |x, _| (x.normal_tail(), Dd::ZERO));
    group.finish();
}

#[cfg(not(exact_math))]
fn bench_exact_math(_: &mut Criterion) {}

criterion_group!(
    benches,
    bench_hotpath,
    bench_linalg,
    bench_models,
    bench_twobody,
    bench_iod_relative,
    bench_araim,
    bench_exact_math
);
criterion_main!(benches);
