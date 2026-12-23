use std::cell::RefCell;
use std::fmt::Write;
use std::ops::RangeInclusive;

use super::*;
use crate::astro::error::PropagationError;
use crate::astro::forces::{ForceModel, SpaceWeather};
use crate::astro::frames::{
    Iers2010EarthOrientationProvider, Iers2010EopSample, PolarMotionSample,
    PolarMotionSeriesEarthOrientationProvider, TdbEarthOrientationProvider,
};
use crate::astro::propagator::ForceModelComponents;
use crate::astro::time::civil::{j2000_seconds, split_julian_date_from_j2000_seconds};
use crate::astro::time::model::JulianDateSplit;
use nalgebra::Vector3;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Phase {
    Seed,
    Iteration,
    Residual,
}

impl Phase {
    const ALL: [Self; 3] = [Self::Seed, Self::Iteration, Self::Residual];
}

#[derive(Debug, Default, PartialEq)]
struct Queries {
    tdb: Vec<f64>,
    tt: Vec<Offset>,
    weather_tt: Vec<Option<Offset>>,
}

struct Recorder {
    phase: Phase,
    queries: [Queries; 3],
}

thread_local! {
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

fn start_recording() {
    RECORDER.with_borrow_mut(|record| {
        *record = Some(Recorder {
            phase: Phase::Seed,
            queries: std::array::from_fn(|_| Queries::default()),
        });
    });
}

fn finish_recording() -> [Queries; 3] {
    RECORDER.with_borrow_mut(|record| record.take().unwrap().queries)
}

fn record(update: impl FnOnce(&mut Queries)) {
    RECORDER.with_borrow_mut(|recorder| {
        if let Some(recorder) = recorder {
            update(&mut recorder.queries[recorder.phase as usize]);
        }
    });
}

pub(crate) fn set_phase(phase: Phase) {
    RECORDER.with_borrow_mut(|recorder| {
        if let Some(recorder) = recorder {
            recorder.phase = phase;
        }
    });
}

pub(crate) fn record_weather(tt: Option<Offset>) {
    record(|queries| queries.weather_tt.push(tt));
}

struct RecordingOrientation<P>(P);

impl<P: EarthOrientationProvider> EarthOrientationProvider for RecordingOrientation<P> {
    fn orientation_at_tdb_seconds(
        &self,
        tdb: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        record(|queries| queries.tdb.push(tdb));
        self.0.orientation_at_tdb_seconds(tdb)
    }

    fn orientation_at_tt(
        &self,
        tt: Offset,
        tdb: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        record(|queries| {
            queries.tdb.push(tdb);
            queries.tt.push(tt);
        });
        self.0.orientation_at_tt(tt, tdb)
    }

    fn ut1_validity(&self) -> ValidityMode {
        self.0.ut1_validity()
    }
}

#[derive(Clone, Copy, Debug)]
enum Entry {
    Sp3,
    Sp3Ecef,
    Samples,
    InertialParameters,
    Sp3EcefParameters,
}

#[derive(Clone, Copy, Debug)]
enum Tag {
    Gpst,
    Tdb,
    SplitJulianSp3,
}

struct Arc {
    product: Sp3,
    inertial: [InertialPositionSample; 3],
    tdb: [f64; 3],
    tt: [Offset; 3],
}

fn sp3_header() -> String {
    let header = include_str!("../../tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    header
        .lines()
        .take_while(|line| !line.starts_with('*'))
        .map(|line| format!("{line}\n"))
        .collect()
}

fn arc(tag: Tag) -> Arc {
    let start = j2000_seconds(2020, 6, 24, 0, 0, 20.0) as i64;
    let mut sp3 = sp3_header();
    let mut tdb = [0.0; 3];
    let mut tt = [Offset::seconds(0); 3];
    let inertial = [0, 12, 13].map(|elapsed| {
        let index = match elapsed {
            0 => 0,
            12 => 1,
            _ => 2,
        };
        let label = start + elapsed;
        let nanos = i128::from(label) * 1_000_000_000;
        let epoch = match tag {
            Tag::Gpst => Instant::from_nanos(TimeScale::Gpst, nanos),
            Tag::Tdb => Instant::from_nanos(TimeScale::Tdb, nanos),
            Tag::SplitJulianSp3 => {
                let (day, fraction) = split_julian_date_from_j2000_seconds(label);
                Instant::from_julian_date(
                    TimeScale::Gpst,
                    JulianDateSplit::new(day, fraction + 3.0e-9 / SECONDS_PER_DAY).unwrap(),
                )
            }
        };
        let scale = epoch.scale;
        let ts = TimeScales::from_scale(scale, 2020, 6, 24, 0, 0, (20 + elapsed) as f64).unwrap();
        tdb[index] = if scale == TimeScale::Tdb {
            label as f64
        } else {
            j2000_seconds_from_split(ts.jd_whole, ts.tdb_fraction)
        };
        tt[index] = if scale == TimeScale::Tdb {
            Offset::from_seconds(crate::astro::time::tt_from_tdb_j2000_seconds(tdb[index])).unwrap()
        } else {
            Offset::tt_from_instant(epoch, 0.0).unwrap()
        };
        let gcrf_km = [7078.0, 7.5 * elapsed as f64, 0.1 * elapsed as f64];
        let frame = EarthOrientation::from_time_scales(&ts).unwrap();
        let [x, y, z] = frame.gcrf_to_itrf_position_km(gcrf_km).unwrap();
        writeln!(sp3, "*  2020  6 24  0  0 {:11.8}", (20 + elapsed) as f64).unwrap();
        writeln!(sp3, "PG03{x:14.6}{y:14.6}{z:14.6}{:14.6}", 0.0).unwrap();
        InertialPositionSample {
            epoch,
            position_gcrf_m: gcrf_km.map(|km| km * M_PER_KM),
        }
    });
    let mut product = Sp3::parse(sp3.as_bytes()).unwrap();
    // The in-memory epochs can carry TDB or split dates between SP3 ticks.
    product.epochs = inertial.iter().map(|sample| sample.epoch).collect();
    Arc {
        product,
        inertial,
        tdb,
        tt,
    }
}

fn assert_query_range<T: PartialOrd + std::fmt::Debug>(
    values: &[T],
    range: RangeInclusive<T>,
    description: &str,
) {
    assert!(!values.is_empty(), "{description}");
    let mut min = &values[0];
    let mut max = min;
    for value in values {
        assert!(
            value >= range.start() && value <= range.end(),
            "{description}: {value:?} outside {range:?}"
        );
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
    }
    assert!(
        range.contains(min) && range.contains(max),
        "{description}: {min:?}..={max:?}"
    );
}

#[test]
fn normalized_qr_queries_stay_inside_the_observed_arc() {
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    for tag in [Tag::Gpst, Tag::Tdb, Tag::SplitJulianSp3] {
        let arc = arc(tag);
        let samples = arc.product.precise_ephemeris_samples();
        assert_eq!(samples.len(), 3);
        for entry in [
            Entry::Sp3,
            Entry::Sp3Ecef,
            Entry::Samples,
            Entry::InertialParameters,
            Entry::Sp3EcefParameters,
        ] {
            for mode in [ValidityMode::Strict, ValidityMode::Permissive] {
                let provider = std::sync::Arc::new(RecordingOrientation(
                    TdbEarthOrientationProvider::new().with_validity(mode),
                ));
                let context =
                    PropagationContext::new().with_body_fixed_frame_provider(provider.clone());
                let drag =
                    DragParameters::from_bc_factor_m2_kg(0.01, SpaceWeather::default(), 100.0)
                        .unwrap();
                let weather = Some(SpaceWeatherSource::Fixed(SpaceWeather::default()));
                let settings = IntegratorOptions {
                    method: Some(IntegrationMethod::DormandPrince853),
                    ..OrbitParameterFitOptions::default().integrator_options
                };
                let state_fit = |estimator| {
                    let options = OrbitFitOptions {
                        estimator,
                        force_model: ForceModelKind::two_body(),
                        integrator_options: settings,
                        drag: Some(drag),
                        space_weather: weather.clone(),
                        propagation_context: context.clone(),
                        ..OrbitFitOptions::default()
                    };
                    match entry {
                        Entry::Sp3 => fit_sp3_precise_orbit_with_validity(
                            &arc.product,
                            satellite,
                            &options,
                            mode,
                        ),
                        Entry::Sp3Ecef => fit_sp3_ecef_precise_orbit_with_validity(
                            &arc.product,
                            satellite,
                            &*provider,
                            &options,
                            mode,
                        ),
                        Entry::Samples => fit_precise_ephemeris_sample_orbit_with_validity(
                            &samples, satellite, &options, mode,
                        ),
                        _ => unreachable!(),
                    }
                    .unwrap_or_else(|error| {
                        panic!("{entry:?}, {tag:?}, {mode:?}, {estimator:?}: {error}")
                    })
                };
                start_recording();
                if matches!(entry, Entry::InertialParameters | Entry::Sp3EcefParameters) {
                    let options = OrbitParameterFitOptions {
                        force_model: ForceModelKind::two_body(),
                        integrator_options: settings,
                        drag: Some(drag),
                        space_weather: weather,
                        propagation_context: context,
                        ..OrbitParameterFitOptions::default()
                    };
                    let result = match entry {
                        Entry::InertialParameters => fit_inertial_orbit_parameters_with_validity(
                            &arc.inertial,
                            satellite,
                            None,
                            &options,
                            mode,
                        ),
                        Entry::Sp3EcefParameters => fit_sp3_ecef_orbit_parameters_with_validity(
                            &arc.product,
                            satellite,
                            &*provider,
                            None,
                            &options,
                            mode,
                        ),
                        _ => unreachable!(),
                    }
                    .unwrap_or_else(|error| panic!("{entry:?}, {tag:?}, {mode:?}: {error}"));
                    assert!(result.degraded.is_none());
                } else {
                    let qr = state_fit(OrbitFitEstimator::NormalizedQr);
                    assert!(qr.degraded.is_none());
                    let qr_queries = finish_recording();
                    start_recording();
                    let auto = state_fit(OrbitFitEstimator::Auto);
                    assert_eq!(auto.value, qr.value, "{entry:?}, {tag:?}, {mode:?}");
                    assert_eq!(auto.degraded, qr.degraded);
                    RECORDER.with_borrow(|record| {
                        assert!(
                            record.as_ref().unwrap().queries == qr_queries,
                            "{entry:?}, {tag:?}, {mode:?}: Auto and QR queried different epochs"
                        );
                    });
                }
                let queries = finish_recording();
                for (phase, queries) in Phase::ALL.into_iter().zip(queries) {
                    let label = format!("{entry:?}, {tag:?}, {phase:?}, {mode:?}");
                    assert_eq!(
                        queries.tdb.len(),
                        queries.tt.len(),
                        "{label} split TT queries"
                    );
                    assert_query_range(
                        &queries.tdb,
                        arc.tdb[0]..=arc.tdb[2],
                        &format!("{label} TDB"),
                    );
                    assert_query_range(&queries.tt, arc.tt[0]..=arc.tt[2], &format!("{label} TT"));
                    assert_query_range(
                        &queries.weather_tt,
                        Some(arc.tt[0])..=Some(arc.tt[2]),
                        &format!("{label} weather TT"),
                    );
                    for endpoint in [0, if matches!(phase, Phase::Seed) { 1 } else { 2 }] {
                        assert!(
                            queries.tdb.iter().zip(&queries.tt).any(|(&tdb, &tt)| {
                                tdb == arc.tdb[endpoint] && tt == arc.tt[endpoint]
                            }),
                            "{label} TDB and TT sample {endpoint}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn sp3_leap_second_force_queries_use_the_record_epoch() {
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    let position = [15_934.0, 21_245.0, 1_200.0];
    let velocity = [-2.235, 1.680, 3.170];
    let mut tdb = [0.0; 3];
    let mut tt = [Offset::seconds(0); 3];
    for (scale, civil_minute) in [("UTC", "2016 12 31 23 59"), ("GLO", "2017  1  1  2 59")] {
        let mut sp3 = sp3_header().replace("%c M  cc GPS", &format!("%c M  cc {scale}"));
        for (i, second) in [59.75, 60.0, 60.5].into_iter().enumerate() {
            let scales = TimeScales::from_utc(2016, 12, 31, 23, 59, second).unwrap();
            tdb[i] = j2000_seconds_from_split(scales.jd_whole, scales.tdb_fraction);
            // The TAI–UTC offset remains 36 s throughout the inserted second.
            let midnight = j2000_seconds(2017, 1, 1, 0, 0, 0.0) as i64;
            tt[i] = Offset::seconds(midnight).plus(Offset::millis(68_184 + [-250, 0, 500][i]));
            let frame = EarthOrientation::from_time_scales(&scales).unwrap();
            let gcrf =
                std::array::from_fn(|axis| position[axis] + velocity[axis] * (second - 59.75));
            let [x, y, z] = frame.gcrf_to_itrf_position_km(gcrf).unwrap();
            writeln!(sp3, "*  {civil_minute} {second:11.8}").unwrap();
            writeln!(sp3, "PG03{x:14.6}{y:14.6}{z:14.6}{:14.6}", 0.0).unwrap();
        }
        let product = Sp3::parse(sp3.as_bytes()).unwrap();
        let provider =
            std::sync::Arc::new(RecordingOrientation(TdbEarthOrientationProvider::new()));
        let seed = CartesianState::new(tdb[0], position, velocity);
        let options = OrbitParameterFitOptions {
            force_model: ForceModelKind::earth_phase_b(4, 4, None).unwrap(),
            // SP3 positions have millimetre ticks and the arc is subsecond.
            convergence_threshold: 1.0,
            propagation_context: PropagationContext::new()
                .with_body_fixed_frame_provider(provider.clone()),
            ..OrbitParameterFitOptions::default()
        };
        start_recording();
        let fit =
            fit_sp3_ecef_orbit_parameters(&product, satellite, &*provider, Some(seed), &options)
                .unwrap_or_else(|error| panic!("{scale}: {error}"));
        assert_eq!(fit.residuals.len(), 3);
        let queries = finish_recording();
        assert_eq!(queries[0].tt, tt);
        assert_eq!(queries[0].tdb, tdb);
        for phase in &queries[1..] {
            assert_query_range(&phase.tdb, tdb[0]..=tdb[2], scale);
        }
    }
}

fn leap_second_tdb(second: f64) -> f64 {
    let scales = TimeScales::from_utc(2016, 12, 31, 23, 59, second).unwrap();
    j2000_seconds_from_split(scales.jd_whole, scales.tdb_fraction)
}

fn polar_coverage(first: f64, last: f64) -> PolarMotionSeriesEarthOrientationProvider {
    let poles = [first, last].map(|tdb| PolarMotionSample::from_radians(tdb, 0.0, 0.0).unwrap());
    PolarMotionSeriesEarthOrientationProvider::new(poles.to_vec()).unwrap()
}

fn fit_at_leap_second(
    epochs: [Instant; 3],
    tdb: [f64; 3],
    elapsed: [f64; 3],
    force_model: ForceModelKind,
    seed_tdb: f64,
) -> Result<OrbitParameterFit, OrbitParameterFitError> {
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    let seed = CartesianState::new(
        seed_tdb,
        [15_934.0, 21_245.0, 1_200.0],
        [-2.235, 1.680, 3.170],
    );
    let samples = std::array::from_fn::<_, 3, _>(|i| InertialPositionSample {
        epoch: epochs[i],
        position_gcrf_m: ((seed.position_km + seed.velocity_km_s * elapsed[i]) * M_PER_KM).into(),
    });
    let options = OrbitParameterFitOptions {
        force_model,
        convergence_threshold: 1.0,
        integrator_options: IntegratorOptions {
            method: Some(IntegrationMethod::RungeKutta4),
            ..IntegratorOptions::default()
        },
        propagation_context: PropagationContext::new()
            .with_body_fixed_frame_provider(std::sync::Arc::new(polar_coverage(tdb[0], tdb[2]))),
        ..OrbitParameterFitOptions::default()
    };
    fit_inertial_orbit_parameters(&samples, satellite, Some(seed), &options)
}

#[test]
fn inertial_utc_nanosecond_before_leap_respects_polar_coverage() {
    let midnight = j2000_seconds(2017, 1, 1, 0, 0, 0.0) as i128 * 1_000_000_000;
    let utc = [
        midnight - 30_000_000_000,
        midnight - 15_000_000_000,
        midnight - 1,
    ]
    .map(|nanos| Instant::from_nanos(TimeScale::Utc, nanos));
    let tdb = [30.0, 45.0, 59.999_999_999].map(leap_second_tdb);
    let fit = fit_at_leap_second(
        utc,
        tdb,
        [0.0, 15.0, 29.999_999_999],
        ForceModelKind::earth_phase_b(4, 4, None).unwrap(),
        tdb[0],
    )
    .unwrap();
    assert_eq!(fit.residuals.len(), 3);
    assert_eq!(
        fit.residuals[2].epoch_tdb_j2000_s.to_bits(),
        tdb[2].to_bits()
    );
}

#[test]
fn inertial_utc_split_before_2017_midnight_respects_polar_coverage() {
    let epochs = [
        Instant::from_utc_civil(2016, 12, 31, 23, 59, 30.0).unwrap(),
        Instant::from_utc_civil(2016, 12, 31, 23, 59, 45.0).unwrap(),
        // The pair (2457754.5, -1e-20) is in the leap second.
        Instant::from_utc_civil(2016, 12, 31, 23, 59, 60.0_f64.next_down()).unwrap(),
    ];
    let tdb = [30.0, 45.0, 60.0_f64.next_down()].map(leap_second_tdb);
    let fit = fit_at_leap_second(
        epochs,
        tdb,
        [0.0, 15.0, 30.0],
        ForceModelKind::earth_phase_b(4, 4, None).unwrap(),
        tdb[0],
    )
    .unwrap();
    assert_eq!(fit.residuals.len(), 3);
    assert_eq!(
        fit.residuals[2].epoch_tdb_j2000_s.to_bits(),
        tdb[2].to_bits()
    );
}

#[test]
fn inertial_civil_leap_labels_respect_observed_arc_coverage() {
    use crate::bias::civil_datetime_instant;
    use crate::ppp_corrections::CivilDateTime;

    let before = 59.999_999_999;
    let after = TimeScales::from_utc(2017, 1, 1, 0, 0, 0.25).unwrap();
    let tdb = [
        leap_second_tdb(before),
        leap_second_tdb(60.5),
        j2000_seconds_from_split(after.jd_whole, after.tdb_fraction),
    ];
    for (scale, labels) in [
        (
            TimeScale::Utc,
            [
                (2016, 12, 31, 23, 59, before),
                (2016, 12, 31, 23, 59, 60.5),
                (2017, 1, 1, 0, 0, 0.25),
            ],
        ),
        (
            TimeScale::Glonasst,
            [
                (2017, 1, 1, 2, 59, before),
                (2017, 1, 1, 2, 59, 60.5),
                (2017, 1, 1, 3, 0, 0.25),
            ],
        ),
    ] {
        let epochs = labels.map(|(year, month, day, hour, minute, second)| {
            civil_datetime_instant(
                CivilDateTime {
                    year,
                    month,
                    day,
                    hour,
                    minute,
                    second,
                },
                scale,
            )
            .unwrap()
        });
        let fit = fit_at_leap_second(
            epochs,
            tdb,
            [0.0, 0.500_000_001, 1.250_000_001],
            ForceModelKind::earth_phase_b(4, 4, None).unwrap(),
            tdb[0],
        )
        .unwrap_or_else(|error| panic!("{scale:?}: {error}"));
        assert_eq!(fit.residuals.len(), 3);
        for (residual, epoch) in fit.residuals.iter().zip(tdb) {
            assert_eq!(residual.epoch_tdb_j2000_s.to_bits(), epoch.to_bits());
        }
    }
}

#[test]
fn inertial_utc_split_before_historical_midnight_respects_polar_coverage() {
    let labels = [
        (1963, 10, 31, 23, 59, 59.999_999_999_999),
        (1963, 11, 1, 0, 0, 15.0),
        (1963, 11, 1, 0, 0, 30.0),
    ];
    let epochs = labels.map(|(year, month, day, hour, minute, second)| {
        Instant::from_utc_civil(year, month, day, hour, minute, second).unwrap()
    });
    let tdb = labels.map(|(year, month, day, hour, minute, second)| {
        let scales = TimeScales::from_utc(year, month, day, hour, minute, second).unwrap();
        j2000_seconds_from_split(scales.jd_whole, scales.tdb_fraction)
    });
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    let label = instant_j2000_seconds(epochs[0], satellite).unwrap();
    let seed_tdb = observation_epoch(epochs[0], label, None, true, None, satellite)
        .unwrap()
        .tdb;
    let seed = CartesianState::new(seed_tdb, [7078.0, 0.0, 0.0], [0.0, 7.5, 0.1]);
    let samples = std::array::from_fn::<_, 3, _>(|i| InertialPositionSample {
        epoch: epochs[i],
        position_gcrf_m: ((seed.position_km + seed.velocity_km_s * (tdb[i] - tdb[0])) * M_PER_KM)
            .into(),
    });
    let mode = ValidityMode::Permissive;
    let provider = polar_coverage(tdb[0], tdb[2]).with_validity(mode);
    let options = OrbitParameterFitOptions {
        force_model: ForceModelKind::earth_phase_b(4, 4, None).unwrap(),
        convergence_threshold: 1.0,
        integrator_options: IntegratorOptions {
            method: Some(IntegrationMethod::RungeKutta4),
            ..IntegratorOptions::default()
        },
        propagation_context: PropagationContext::new()
            .with_body_fixed_frame_provider(std::sync::Arc::new(provider)),
        ..OrbitParameterFitOptions::default()
    };
    let fit = fit_inertial_orbit_parameters_with_validity(
        &samples,
        satellite,
        Some(seed),
        &options,
        mode,
    )
    .unwrap()
    .value;
    assert_eq!(fit.residuals.len(), 3);
    for (residual, epoch) in fit.residuals.iter().zip(tdb) {
        assert_eq!(residual.epoch_tdb_j2000_s.to_bits(), epoch.to_bits());
    }
}

#[test]
fn mixed_utc_and_tdb_arc_spans_the_inserted_leap_second() {
    let midnight_s = j2000_seconds(2017, 1, 1, 0, 0, 0.0);
    let midnight = midnight_s as i128 * 1_000_000_000;
    let tdb = [
        leap_second_tdb(59.999_999_999),
        midnight_s + 68.434,
        midnight_s + 68.934,
    ];
    let epochs = [
        Instant::from_nanos(TimeScale::Utc, midnight - 1),
        Instant::from_nanos(TimeScale::Tdb, midnight + 68_434_000_000),
        Instant::from_nanos(TimeScale::Tdb, midnight + 68_934_000_000),
    ];
    // Use the first sample's resolved epoch so seed validation admits the RK4 fit.
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    let label = instant_j2000_seconds(epochs[0], satellite).unwrap();
    let seed_tdb = observation_epoch(epochs[0], label, None, true, None, satellite)
        .unwrap()
        .tdb;
    let first_tt = Offset::tt_from_instant(epochs[0], 0.0).unwrap();
    let [middle_tt, last_tt] = [tdb[1], tdb[2]].map(|tdb| {
        Offset::from_seconds(crate::astro::time::tt_from_tdb_j2000_seconds(tdb)).unwrap()
    });
    let elapsed = [first_tt, middle_tt, last_tt].map(|tt| tt.minus(first_tt).as_seconds());
    let fit = fit_at_leap_second(
        epochs,
        tdb,
        elapsed,
        ForceModelKind::composite(ForceModelComponents::EMPTY),
        seed_tdb,
    )
    .unwrap();
    assert_eq!(fit.residuals.len(), 3);
    assert_eq!(
        fit.residuals[0].epoch_tdb_j2000_s.to_bits(),
        tdb[0].to_bits()
    );
}

fn iers_boundary_arc() -> (
    [InertialPositionSample; 3],
    CartesianState,
    Iers2010EarthOrientationProvider,
) {
    let start = j2000_seconds(2017, 1, 5, 0, 0, 0.0) as i64;
    let first = TimeScales::from_utc(2017, 1, 5, 0, 0, 0.0).unwrap();
    let tdb = j2000_seconds_from_split(first.jd_whole, first.tdb_fraction);
    let seed = CartesianState::new(tdb, [7078.0, 0.0, 0.0], [0.0, 7.5, 0.1]);
    let samples = [0, 12, 13].map(|dt| InertialPositionSample {
        epoch: Instant::from_nanos(TimeScale::Utc, i128::from(start + dt) * 1_000_000_000),
        position_gcrf_m: ((seed.position_km + seed.velocity_km_s * dt as f64) * M_PER_KM).into(),
    });
    let eop = [57_758, 57_759].map(|mjd_utc| Iers2010EopSample {
        mjd_utc,
        xp_arcsec: 0.0,
        yp_arcsec: 0.0,
        ut1_minus_utc_s: 0.0,
        lod_s: 0.0,
        dx_arcsec: 0.0,
        dy_arcsec: 0.0,
        pole_rates_rad_s: None,
    });
    (
        samples,
        seed,
        Iers2010EarthOrientationProvider::new(eop.to_vec()).unwrap(),
    )
}

#[test]
fn drag_partials_preserve_strict_iers_coverage_at_utc_midnight() {
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    let (samples, seed, provider) = iers_boundary_arc();
    let provider = std::sync::Arc::new(RecordingOrientation(provider));
    let first_tt = Offset::tt_from_instant(samples[0].epoch, 0.0).unwrap();
    let last_tt = Offset::tt_from_instant(samples[2].epoch, 0.0).unwrap();
    let options = OrbitParameterFitOptions {
        force_model: ForceModelKind::two_body(),
        drag: Some(
            DragParameters::from_bc_factor_m2_kg(0.01, SpaceWeather::default(), 100.0).unwrap(),
        ),
        space_weather: Some(SpaceWeatherSource::Fixed(SpaceWeather::default())),
        propagation_context: PropagationContext::new().with_body_fixed_frame_provider(provider),
        ..OrbitParameterFitOptions::default()
    };
    start_recording();
    let fit = fit_inertial_orbit_parameters(&samples, satellite, Some(seed), &options).unwrap();
    assert_eq!(fit.residuals.len(), 3);
    for (phase, queries) in Phase::ALL.into_iter().zip(finish_recording()).skip(1) {
        assert_eq!(queries.tdb.len(), queries.tt.len(), "{phase:?}");
        assert_query_range(
            &queries.weather_tt,
            Some(first_tt)..=Some(last_tt),
            "weather",
        );
    }
}

struct FrameForce;

impl ForceModel for FrameForce {
    fn acceleration(
        &self,
        state: &CartesianState,
        context: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        let orientation = context
            .body_fixed_frame_provider()
            .unwrap()
            .orientation_at_tdb_seconds(state.epoch_tdb_seconds)
            .map_err(|error| PropagationError::InvalidInput(error.to_string()))?;
        context.record_orientation(orientation);
        Ok(Vector3::zeros())
    }
}

#[test]
fn custom_frame_force_retries_buffered_pass_inside_the_arc() {
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    let arc = arc(Tag::Gpst);
    let provider = std::sync::Arc::new(RecordingOrientation(TdbEarthOrientationProvider::new()));
    let seed = CartesianState::new(arc.tdb[0], [7078.0, 0.0, 0.0], [0.0, 7.5, 0.1]);
    let options = OrbitParameterFitOptions {
        force_model: ForceModelKind::two_body(),
        additional_forces: vec![std::sync::Arc::new(FrameForce)],
        propagation_context: PropagationContext::new().with_body_fixed_frame_provider(provider),
        ..OrbitParameterFitOptions::default()
    };
    start_recording();
    let fit =
        fit_inertial_orbit_parameters(&arc.inertial, satellite, Some(seed), &options).unwrap();
    assert_eq!(fit.residuals.len(), 3);
    for (phase, queries) in Phase::ALL.into_iter().zip(finish_recording()).skip(1) {
        assert_query_range(&queries.tdb, arc.tdb[0]..=arc.tdb[2], &format!("{phase:?}"));
    }
}

#[test]
fn custom_frame_force_uses_split_tt_at_the_iers_boundary() {
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    let (samples, seed, provider) = iers_boundary_arc();
    let options = OrbitParameterFitOptions {
        force_model: ForceModelKind::two_body(),
        additional_forces: vec![std::sync::Arc::new(FrameForce)],
        propagation_context: PropagationContext::new()
            .with_body_fixed_frame_provider(std::sync::Arc::new(RecordingOrientation(provider))),
        ..OrbitParameterFitOptions::default()
    };
    let tt = Offset::tt_from_instant(samples[0].epoch, 0.0).unwrap();
    start_recording();
    let fit = fit_inertial_orbit_parameters(&samples, satellite, Some(seed), &options).unwrap();
    assert_eq!(fit.residuals.len(), 3);
    for (phase, queries) in Phase::ALL.into_iter().zip(finish_recording()).skip(1) {
        assert_eq!(queries.tdb.len(), queries.tt.len(), "{phase:?}");
        assert_eq!(queries.tt.iter().min(), Some(&tt), "{phase:?}");
    }
}

struct ShiftedFrameForce {
    coverage: [f64; 2],
}

impl ForceModel for ShiftedFrameForce {
    fn acceleration(
        &self,
        state: &CartesianState,
        context: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        let provider = context.body_fixed_frame_provider().unwrap();
        for shift in [-500, 500] {
            let tdb = state.epoch_tdb_seconds + shift as f64 / 1000.0;
            let tt = Offset::from_seconds(crate::astro::time::tt_from_tdb_j2000_seconds(
                state.epoch_tdb_seconds,
            ))
            .unwrap()
            .plus(Offset::millis(shift));
            let covered = (self.coverage[0]..=self.coverage[1]).contains(&tdb);
            // The series interpolates at the TDB argument, so a request with
            // only its TT outside the arc stays within the series.
            for (covered, query) in [
                (covered, provider.orientation_at_tdb_seconds(tdb)),
                (covered, provider.orientation_at_tt(tt, tdb)),
                (
                    true,
                    provider.orientation_at_tt(tt, state.epoch_tdb_seconds),
                ),
            ] {
                if covered {
                    let orientation =
                        query.map_err(|error| PropagationError::InvalidInput(error.to_string()))?;
                    context.record_orientation(orientation);
                } else {
                    assert!(
                        matches!(
                            query,
                            Err(FrameTransformError::InvalidInput {
                                field: "epoch_tdb_seconds",
                                reason: "outside polar-motion series coverage",
                            })
                        ),
                        "{:?}",
                        query.err()
                    );
                }
            }
        }
        Ok(Vector3::zeros())
    }
}

#[test]
fn custom_frame_force_requests_follow_provider_coverage() {
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    let arc = arc(Tag::Gpst);
    let seed = CartesianState::new(arc.tdb[0], [7078.0, 0.0, 0.0], [0.0, 7.5, 0.1]);
    for margin in [1.0, 0.0] {
        let coverage = [arc.tdb[0] - margin, arc.tdb[2] + margin];
        let provider = polar_coverage(coverage[0], coverage[1]);
        let options = OrbitParameterFitOptions {
            force_model: ForceModelKind::two_body(),
            additional_forces: vec![std::sync::Arc::new(ShiftedFrameForce { coverage })],
            integrator_options: IntegratorOptions {
                method: Some(IntegrationMethod::RungeKutta4),
                ..IntegratorOptions::default()
            },
            propagation_context: PropagationContext::new().with_body_fixed_frame_provider(
                std::sync::Arc::new(RecordingOrientation(provider)),
            ),
            ..OrbitParameterFitOptions::default()
        };
        start_recording();
        let fit =
            fit_inertial_orbit_parameters(&arc.inertial, satellite, Some(seed), &options).unwrap();
        assert_eq!(fit.residuals.len(), 3);
        for phase in &finish_recording()[1..] {
            // Requests half a second outside the arc reach the provider.
            assert_query_range(&phase.tdb, arc.tdb[0] - 0.5..=arc.tdb[2] + 0.5, "TDB");
            for tdb in [arc.tdb[0] - 0.5, arc.tdb[2] + 0.5] {
                assert!(phase.tdb.contains(&tdb), "margin {margin}: {tdb}");
            }
        }
    }
}

struct LeadingFrameForce;

impl ForceModel for LeadingFrameForce {
    fn acceleration(
        &self,
        state: &CartesianState,
        context: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        // For example, the frame half a second ahead for a difference quotient.
        let orientation = context
            .body_fixed_frame_provider()
            .unwrap()
            .orientation_at_tdb_seconds(state.epoch_tdb_seconds + 0.5)
            .map_err(|error| PropagationError::InvalidInput(error.to_string()))?;
        context.record_orientation(orientation);
        Ok(Vector3::zeros())
    }
}

fn fit_bits(fit: &OrbitParameterFit) -> Vec<u64> {
    let state = fit.initial_state;
    let OrbitParameterCovariance::Estimated {
        matrix,
        correlation,
        variance_factor,
        degrees_of_freedom,
    } = &fit.covariance
    else {
        panic!("three samples leave three residual degrees of freedom");
    };
    assert_eq!(*degrees_of_freedom, 3);
    let mut bits = vec![state.epoch_tdb_seconds.to_bits()];
    bits.extend(state.position_array().map(f64::to_bits));
    bits.extend(state.velocity_array().map(f64::to_bits));
    bits.extend(matrix.iter().chain(correlation.iter()).map(|x| x.to_bits()));
    bits.push(variance_factor.to_bits());
    for residual in &fit.residuals {
        bits.extend(
            [
                residual.epoch_tdb_j2000_s,
                residual.elapsed_tt_s,
                residual.radial_m,
                residual.along_m,
                residual.cross_m,
            ]
            .map(f64::to_bits),
        );
    }
    bits
}

#[test]
fn custom_frame_force_reads_provider_coverage_outside_the_arc() {
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    let arc = arc(Tag::Gpst);
    let seed = CartesianState::new(arc.tdb[0], [7078.0, 0.0, 0.0], [0.0, 7.5, 0.1]);
    let fit = |additional_forces: Vec<std::sync::Arc<dyn ForceModel>>| {
        let options = OrbitParameterFitOptions {
            force_model: ForceModelKind::two_body(),
            additional_forces,
            // Runge-Kutta 4 evaluates the force at the last sample, so the
            // custom force requests the frame half a second after the arc.
            integrator_options: IntegratorOptions {
                method: Some(IntegrationMethod::RungeKutta4),
                ..IntegratorOptions::default()
            },
            propagation_context: PropagationContext::new().with_body_fixed_frame_provider(
                std::sync::Arc::new(polar_coverage(arc.tdb[0] - 1.0, arc.tdb[2] + 1.0)),
            ),
            ..OrbitParameterFitOptions::default()
        };
        fit_inertial_orbit_parameters(&arc.inertial, satellite, Some(seed), &options)
    };
    let with_force = fit(vec![std::sync::Arc::new(LeadingFrameForce)])
        .unwrap_or_else(|error| panic!("the series covers every request: {error}"));
    let without_force = fit(Vec::new()).unwrap();
    assert_eq!(with_force.residuals.len(), 3);
    // The custom force adds zero acceleration and zero partials.
    assert_eq!(fit_bits(&with_force), fit_bits(&without_force));
}
