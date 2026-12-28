//! Batch SPP dispatch.
//!
//! Element `i` of either batch is the single-epoch [`solve_with_policy`] of
//! `epochs[i]`, solved on whichever thread ran it. With a source whose answers
//! and errors do not depend on the thread or on query order, both batches
//! equal the single-epoch solves field for field. A `Sync` source that answers
//! differently on different threads gives the serial and the parallel batch
//! different results, each still at its epoch's position.

use std::thread::ThreadId;

use crate::astro::math::least_squares::{SolveError, Status};
use crate::astro::time::{DegradeReason, ExactEpoch, ExactEpochQuery, Validated};
use crate::dop::{Dop, PositionCovariance};
use crate::frame::{ItrfPositionM, Wgs84Geodetic};
use crate::geometry_quality::{GeometryQuality, ObservabilityTier};
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::positioning::{spp_inputs_from_rinex_obs, RinexSppOptions};
use crate::quality::SolutionValidationError;
use crate::rinex::observations::ObservationFile;
use crate::sp3::Sp3;
use crate::spp::{
    solve_spp_batch_parallel, solve_spp_batch_serial, solve_with_policy, ClockRelativity,
    Corrections, EphemerisSource, PositionClock, PositionClockGroupDelay, ReceiverSolution,
    RejectedSat, RejectionReason, RobustConfig, SolutionMetadata, SolveInputs, SolvePolicy,
    SolvePolicyError, SppError, SppInputErrorKind,
};
use crate::ssr::{SsrCorrectionSize, SsrCorrectionSource};

#[path = "../../../tests/common/spp_batch.rs"]
mod spp_batch;

use spp_batch::{mixed_batch, outcome, same_policy_result, same_solution, MIXED_BATCH_OUTCOMES};

fn cod_sp3() -> Sp3 {
    let path = super::fixture_path("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    Sp3::parse(&bytes).expect("parse the COD precise SP3")
}

/// Three ESBC epochs 20 minutes apart, assembled with each system's default
/// signal and both atmosphere corrections. Each solves against `sp3`.
fn good_epochs(sp3: &Sp3) -> Vec<SolveInputs> {
    let path = super::fixture_path("obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let obs = ObservationFile::parse(&text).expect("parse the ESBC observations");
    let options = RinexSppOptions::default_for(&obs)
        .expect("default signal policy")
        .with_corrections(Corrections::IONO_TROPO);
    spp_inputs_from_rinex_obs(&obs, sp3, &options)
        .expect("assemble SPP inputs")
        .into_iter()
        .step_by(40)
        .take(3)
        .map(|epoch| {
            let mut inputs = epoch.inputs;
            inputs.klobuchar = crate::spp::KlobucharCoeffs {
                alpha: [0.0; 4],
                beta: [72_000.0, 0.0, 0.0, 0.0],
            };
            inputs
        })
        .collect()
}

fn outcomes(results: &[Result<ReceiverSolution, SolvePolicyError>]) -> Vec<&'static str> {
    results
        .iter()
        .map(|result| outcome(result.as_ref()))
        .collect()
}

fn assert_same(
    path: &str,
    a: &Result<ReceiverSolution, SolvePolicyError>,
    b: &Result<ReceiverSolution, SolvePolicyError>,
) {
    if let Err(difference) = same_policy_result(path, a.as_ref(), b.as_ref()) {
        panic!("{difference}");
    }
}

/// The SP3 product as one thread sees it: every satellite state, clock and
/// group delay is answered on `owner` and absent on any other thread.
/// Relativity, variance and SSR queries pass through. The source is `Sync`,
/// and on any one thread it gives the same answer to the same query.
struct ThreadBoundSource<'a> {
    sp3: &'a Sp3,
    owner: ThreadId,
}

impl ThreadBoundSource<'_> {
    fn on_owner<T>(&self, answer: impl FnOnce() -> Option<T>) -> Option<T> {
        if std::thread::current().id() == self.owner {
            answer()
        } else {
            None
        }
    }

    fn try_on_owner<T>(
        &self,
        answer: impl FnOnce() -> Result<Option<T>, crate::Error>,
    ) -> Result<Option<T>, crate::Error> {
        if std::thread::current().id() == self.owner {
            answer()
        } else {
            Ok(None)
        }
    }
}

impl EphemerisSource for ThreadBoundSource<'_> {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.on_owner(|| EphemerisSource::position_clock_at_j2000_s(self.sp3, sat, t_j2000_s))
    }

    fn try_position_clock_group_delay_selected_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.try_on_owner(|| {
            self.sp3
                .try_position_clock_group_delay_selected_at_exact_epoch(
                    sat,
                    epoch,
                    selection_j2000_s,
                )
        })
    }

    fn try_transmit_epoch_clock_at_exact_epoch(
        &self,
        sat: GnssSatelliteId,
        epoch: ExactEpoch,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        self.try_on_owner(|| {
            self.sp3
                .try_transmit_epoch_clock_at_exact_epoch(sat, epoch, selection_j2000_s)
        })
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.try_on_owner(|| {
            self.sp3
                .try_position_clock_group_delay_selected_at_epoch_query(sat, epoch, selection_epoch)
        })
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        self.try_on_owner(|| {
            self.sp3
                .try_transmit_epoch_clock_at_epoch_query(sat, epoch, selection_epoch)
        })
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        self.on_owner(|| self.sp3.single_frequency_group_delay_s(sat, t_j2000_s))
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        self.sp3.clock_relativity_s(sat, t_j2000_s)
    }

    fn clock_relativity_for_state_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        self.sp3
            .clock_relativity_for_state_s(sat, t_j2000_s, position_m)
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        position_m: [f64; 3],
    ) -> ClockRelativity {
        self.sp3
            .clock_relativity_for_state_at_epoch_query(sat, epoch, position_m)
    }

    fn position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64, Option<f64>)> {
        self.on_owner(|| {
            self.sp3
                .position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
        })
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClock>>, crate::Error> {
        self.try_on_owner(|| self.sp3.try_position_clock_at_j2000_s(sat, t_j2000_s))
    }

    fn try_position_clock_group_delay_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.try_on_owner(|| {
            self.sp3
                .try_position_clock_group_delay_at_j2000_s(sat, t_j2000_s)
        })
    }

    fn try_position_clock_group_delay_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
        self.try_on_owner(|| {
            self.sp3.try_position_clock_group_delay_selected_at_j2000_s(
                sat,
                t_j2000_s,
                selection_j2000_s,
            )
        })
    }

    fn try_transmit_epoch_clock_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> Result<Option<Validated<f64>>, crate::Error> {
        self.try_on_owner(|| {
            self.sp3
                .try_transmit_epoch_clock_s(sat, t_j2000_s, selection_j2000_s)
        })
    }

    fn ssr_correction_source(&self) -> Option<&dyn SsrCorrectionSource> {
        self.sp3.ssr_correction_source()
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        selection_j2000_s: f64,
    ) -> f64 {
        self.sp3
            .ephemeris_variance_m2(sat, t_j2000_s, selection_j2000_s)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        selection_epoch: &ExactEpochQuery,
    ) -> f64 {
        self.sp3
            .ephemeris_variance_at_epoch_query(sat, state_epoch, selection_epoch)
    }
}

/// Both batch entry points, with and without geodetic output, return at each
/// position the single-epoch solve of that epoch against the same SP3 product,
/// good epochs and failing ones alike.
#[test]
fn batch_spp_against_a_stable_source_equals_each_single_epoch_solve() {
    let sp3 = cod_sp3();
    let epochs = mixed_batch(&good_epochs(&sp3));
    let policy = SolvePolicy::default();
    for with_geodetic in [false, true] {
        let single: Vec<_> = epochs
            .iter()
            .map(|inputs| solve_with_policy(&sp3, inputs, with_geodetic, policy))
            .collect();
        assert_eq!(outcomes(&single), MIXED_BATCH_OUTCOMES);
        for solution in single.iter().flatten() {
            assert_eq!(solution.geodetic.is_some(), with_geodetic);
        }

        let serial = solve_spp_batch_serial(&sp3, &epochs, with_geodetic, policy);
        let parallel = solve_spp_batch_parallel(&sp3, &epochs, with_geodetic, policy);
        assert_eq!(serial.len(), epochs.len());
        assert_eq!(parallel.len(), epochs.len());
        for (i, expected) in single.iter().enumerate() {
            assert_same(&format!("serial[{i}]"), &serial[i], expected);
            assert_same(&format!("parallel[{i}]"), &parallel[i], expected);
        }
    }
}

#[test]
fn batch_spp_of_no_epochs_is_empty() {
    let sp3 = cod_sp3();
    for with_geodetic in [false, true] {
        assert!(
            solve_spp_batch_serial(&sp3, &[], with_geodetic, SolvePolicy::default()).is_empty()
        );
        assert!(
            solve_spp_batch_parallel(&sp3, &[], with_geodetic, SolvePolicy::default()).is_empty()
        );
    }
}

/// A `Sync` source that answers only on the invoking thread. The serial batch
/// runs there and solves the good epochs; the parallel batch, run inside a
/// dedicated pool, solves every epoch on a worker thread, where the source has
/// no ephemeris. Every element is still the single-epoch solve of its own
/// epoch on the thread that solved it, so the order holds while the two
/// batches disagree.
#[cfg(feature = "parallel")]
#[test]
fn parallel_batch_spp_differs_from_serial_for_a_thread_dependent_source() {
    let sp3 = cod_sp3();
    let epochs = mixed_batch(&good_epochs(&sp3));
    let policy = SolvePolicy::default();
    let source = ThreadBoundSource {
        sp3: &sp3,
        owner: std::thread::current().id(),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("build a two-thread pool");
    for with_geodetic in [false, true] {
        let serial = solve_spp_batch_serial(&source, &epochs, with_geodetic, policy);
        let parallel =
            pool.install(|| solve_spp_batch_parallel(&source, &epochs, with_geodetic, policy));
        let on_another_thread: Vec<_> = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    epochs
                        .iter()
                        .map(|inputs| solve_with_policy(&source, inputs, with_geodetic, policy))
                        .collect()
                })
                .join()
                .expect("solve on another thread")
        });
        assert_eq!(serial.len(), epochs.len());
        assert_eq!(parallel.len(), epochs.len());
        for (i, inputs) in epochs.iter().enumerate() {
            let on_sp3 = solve_with_policy(&sp3, inputs, with_geodetic, policy);
            assert_same(&format!("serial[{i}]"), &serial[i], &on_sp3);
            assert_same(
                &format!("parallel[{i}]"),
                &parallel[i],
                &on_another_thread[i],
            );
        }

        assert_eq!(outcomes(&serial), MIXED_BATCH_OUTCOMES);
        assert_eq!(
            outcomes(&parallel),
            [
                "too few satellites",
                "duplicate observation",
                "too few satellites",
                "non-finite receive time",
                "too few satellites",
                "too few satellites",
                "day of year out of range",
            ]
        );
        for (i, expected) in MIXED_BATCH_OUTCOMES.iter().enumerate() {
            if *expected != "solved" {
                continue;
            }
            assert!(serial[i].is_ok(), "serial[{i}] solves on the owner thread");
            assert!(
                matches!(
                    parallel[i],
                    Err(SolvePolicyError::Solve(SppError::TooFewSatellites {
                        used: 0,
                        ..
                    }))
                ),
                "parallel[{i}] has no ephemeris on a worker thread: {:?}",
                parallel[i]
            );
            assert!(
                same_policy_result("epoch", serial[i].as_ref(), parallel[i].as_ref()).is_err(),
                "epoch {i} differs between the batches"
            );
        }
    }
}

/// Without the `parallel` feature the parallel entry point is the serial
/// iterator: every epoch is solved on the calling thread, so even a
/// thread-dependent source gives the serial results.
#[cfg(not(feature = "parallel"))]
#[test]
fn serial_fallback_solves_every_epoch_on_the_calling_thread() {
    let sp3 = cod_sp3();
    let epochs = mixed_batch(&good_epochs(&sp3));
    let policy = SolvePolicy::default();
    let source = ThreadBoundSource {
        sp3: &sp3,
        owner: std::thread::current().id(),
    };
    for with_geodetic in [false, true] {
        let parallel = solve_spp_batch_parallel(&source, &epochs, with_geodetic, policy);
        let serial = solve_spp_batch_serial(&source, &epochs, with_geodetic, policy);
        assert_eq!(parallel.len(), epochs.len());
        assert_eq!(outcomes(&parallel), MIXED_BATCH_OUTCOMES);
        for (i, inputs) in epochs.iter().enumerate() {
            let on_sp3 = solve_with_policy(&sp3, inputs, with_geodetic, policy);
            assert_same(&format!("parallel[{i}]"), &parallel[i], &on_sp3);
            assert_same(&format!("serial[{i}]"), &serial[i], &on_sp3);
        }
    }
}

/// A field path and a change to the value at that path.
type Change = (&'static str, fn(&mut ReceiverSolution));

fn flip(value: &mut f64) {
    *value = f64::from_bits(value.to_bits() ^ 1);
}

fn flip_last(values: &mut [(GnssSystem, f64)]) {
    flip(&mut values.last_mut().expect("a tagged value").1);
}

fn other_system(system: GnssSystem) -> GnssSystem {
    if system == GnssSystem::Gps {
        GnssSystem::Galileo
    } else {
        GnssSystem::Gps
    }
}

fn geodetic(solution: &mut ReceiverSolution) -> &mut Wgs84Geodetic {
    solution.geodetic.as_mut().expect("geodetic output")
}

fn dop(solution: &mut ReceiverSolution) -> &mut Dop {
    solution.dop.as_mut().expect("DOP")
}

fn rtklib_dop(solution: &mut ReceiverSolution) -> &mut Dop {
    solution
        .rtklib_single_clock_dop
        .as_mut()
        .expect("single-clock DOP")
}

/// Changing one value anywhere in a solution, by one bit for a float, makes the
/// comparison fail at that value's path.
#[test]
fn exact_spp_comparison_detects_a_one_bit_change_in_every_field() {
    let sp3 = cod_sp3();
    // Robust reweighting with a rejected satellite: every optional field the
    // pseudorange solve fills is present.
    let inputs = &mixed_batch(&good_epochs(&sp3))[2];
    let reference =
        solve_with_policy(&sp3, inputs, true, SolvePolicy::default()).expect("the epoch solves");
    // Naming every field without `..` stops this test compiling when a field is
    // added, until the comparison and the changes below cover it.
    let ReceiverSolution {
        position: _,
        geodetic: _,
        rx_clock_s: _,
        rx_clock_drift_s_s: _,
        system_clocks_s: _,
        dop: _,
        rtklib_single_clock_dop: _,
        system_tdops: _,
        position_covariance: _,
        residuals_m: _,
        pseudorange_variances_m2: _,
        weights: _,
        used_sats: _,
        rejected_sats: _,
        extrapolated_sats: _,
        geometry_quality: _,
        ionosphere_models: _,
        metadata: _,
        estpos_diagnostics: _, // crate-internal; not part of the public comparison
    } = &reference;
    assert!(reference.geodetic.is_some());
    assert!(reference
        .dop
        .as_ref()
        .is_some_and(|dop| !dop.system_tdops.is_empty()));
    // The single-clock DOP has no per-system entries.
    assert!(reference
        .rtklib_single_clock_dop
        .as_ref()
        .is_some_and(|dop| dop.system_tdops.is_empty()));
    assert!(!reference.system_clocks_s.is_empty());
    assert!(!reference.system_tdops.is_empty());
    assert!(reference.used_sats.len() >= 2);
    assert!(!reference.residuals_m.is_empty());
    assert!(!reference.rejected_sats.is_empty());
    assert!(reference.metadata.final_robust_scale_m.is_some());
    assert!(reference.metadata.systems.len() >= 2);
    if let Err(difference) = same_solution("solution", &reference, &reference.clone()) {
        panic!("a solution equals its copy: {difference}");
    }

    let changes: &[Change] = &[
        ("position.x_m", |s| flip(&mut s.position.x_m)),
        ("position.y_m", |s| flip(&mut s.position.y_m)),
        ("position.z_m", |s| flip(&mut s.position.z_m)),
        ("geodetic.lat_rad", |s| flip(&mut geodetic(s).lat_rad)),
        ("geodetic.lon_rad", |s| flip(&mut geodetic(s).lon_rad)),
        ("geodetic.height_m", |s| flip(&mut geodetic(s).height_m)),
        ("geodetic", |s| s.geodetic = None),
        ("rx_clock_s", |s| flip(&mut s.rx_clock_s)),
        ("rx_clock_drift_s_s", |s| match &mut s.rx_clock_drift_s_s {
            Some(drift) => flip(drift),
            None => s.rx_clock_drift_s_s = Some(0.0),
        }),
        ("system_clocks_s[0].0", |s| {
            s.system_clocks_s[0].0 = other_system(s.system_clocks_s[0].0);
        }),
        ("system_clocks_s[", |s| flip_last(&mut s.system_clocks_s)),
        ("system_clocks_s: length", |s| {
            s.system_clocks_s.pop();
        }),
        ("dop.gdop", |s| flip(&mut dop(s).gdop)),
        ("dop.pdop", |s| flip(&mut dop(s).pdop)),
        ("dop.hdop", |s| flip(&mut dop(s).hdop)),
        ("dop.vdop", |s| flip(&mut dop(s).vdop)),
        ("dop.tdop", |s| flip(&mut dop(s).tdop)),
        ("dop.system_tdops[", |s| flip_last(&mut dop(s).system_tdops)),
        ("dop", |s| s.dop = None),
        ("rtklib_single_clock_dop.gdop", |s| {
            flip(&mut rtklib_dop(s).gdop)
        }),
        ("rtklib_single_clock_dop.pdop", |s| {
            flip(&mut rtklib_dop(s).pdop)
        }),
        ("rtklib_single_clock_dop.hdop", |s| {
            flip(&mut rtklib_dop(s).hdop)
        }),
        ("rtklib_single_clock_dop.vdop", |s| {
            flip(&mut rtklib_dop(s).vdop)
        }),
        ("rtklib_single_clock_dop.tdop", |s| {
            flip(&mut rtklib_dop(s).tdop)
        }),
        ("rtklib_single_clock_dop.system_tdops: length", |s| {
            rtklib_dop(s).system_tdops.push((GnssSystem::Gps, 0.0))
        }),
        ("rtklib_single_clock_dop", |s| {
            s.rtklib_single_clock_dop = None
        }),
        ("system_tdops[", |s| flip_last(&mut s.system_tdops)),
        ("position_covariance.ecef_m2[0][1]", |s| {
            flip(&mut s.position_covariance.ecef_m2[0][1])
        }),
        ("position_covariance.enu_m2[2][2]", |s| {
            flip(&mut s.position_covariance.enu_m2[2][2])
        }),
        ("residuals_m[0]", |s| flip(&mut s.residuals_m[0])),
        ("pseudorange_variances_m2[0]", |s| {
            flip(&mut s.pseudorange_variances_m2[0])
        }),
        ("weights[0]", |s| flip(&mut s.weights[0])),
        ("used_sats[0]", |s| s.used_sats.swap(0, 1)),
        ("used_sats: length", |s| {
            s.used_sats.pop();
        }),
        ("rejected_sats[0].satellite_id", |s| {
            let rejected = s.rejected_sats[0].satellite_id;
            s.rejected_sats[0].satellite_id = s
                .used_sats
                .iter()
                .copied()
                .find(|&sat| sat != rejected)
                .expect("another satellite");
        }),
        ("rejected_sats[0].reason", |s| {
            s.rejected_sats[0].reason = if s.rejected_sats[0].reason == RejectionReason::NoEphemeris
            {
                RejectionReason::LowElevation
            } else {
                RejectionReason::NoEphemeris
            };
        }),
        ("rejected_sats: length", |s| s.rejected_sats.clear()),
        ("geometry_quality.tier", |s| {
            s.geometry_quality.tier = if s.geometry_quality.tier == ObservabilityTier::Weak {
                ObservabilityTier::Nominal
            } else {
                ObservabilityTier::Weak
            };
        }),
        ("geometry_quality.redundancy", |s| {
            s.geometry_quality.redundancy ^= 1
        }),
        ("geometry_quality.rank", |s| s.geometry_quality.rank ^= 1),
        ("geometry_quality.condition_number", |s| {
            flip(&mut s.geometry_quality.condition_number)
        }),
        ("geometry_quality.gdop", |s| {
            flip(&mut s.geometry_quality.gdop)
        }),
        ("geometry_quality.raim_checkable", |s| {
            s.geometry_quality.raim_checkable = !s.geometry_quality.raim_checkable;
        }),
        ("geometry_quality.covariance_validated", |s| {
            s.geometry_quality.covariance_validated = !s.geometry_quality.covariance_validated;
        }),
        ("ionosphere_models[0]", |s| {
            s.ionosphere_models[0].0 = other_system(s.ionosphere_models[0].0);
        }),
        ("ionosphere_models: length", |s| {
            s.ionosphere_models.pop();
        }),
        ("metadata.iterations", |s| s.metadata.iterations ^= 1),
        ("metadata.converged", |s| {
            s.metadata.converged = !s.metadata.converged
        }),
        ("metadata.status", |s| {
            s.metadata.status = if s.metadata.status == Status::SelectionSettled {
                Status::OuterBudgetExhausted
            } else {
                Status::SelectionSettled
            };
        }),
        ("metadata.ionosphere_applied", |s| {
            s.metadata.ionosphere_applied = !s.metadata.ionosphere_applied;
        }),
        ("metadata.troposphere_applied", |s| {
            s.metadata.troposphere_applied = !s.metadata.troposphere_applied;
        }),
        ("metadata.outer_iterations", |s| {
            s.metadata.outer_iterations ^= 1
        }),
        ("metadata.final_robust_scale_m", |s| {
            flip(
                s.metadata
                    .final_robust_scale_m
                    .as_mut()
                    .expect("robust scale"),
            );
        }),
        ("metadata.used_count", |s| s.metadata.used_count ^= 1),
        ("metadata.systems[0]", |s| s.metadata.systems.swap(0, 1)),
        ("metadata.redundancy", |s| s.metadata.redundancy ^= 1),
        ("metadata.raim_checkable", |s| {
            s.metadata.raim_checkable = !s.metadata.raim_checkable;
        }),
        ("metadata.ut1_degraded", |s| {
            s.metadata.ut1_degraded = match s.metadata.ut1_degraded {
                Some(DegradeReason::BeforeCoverage) => Some(DegradeReason::AfterCoverage),
                _ => Some(DegradeReason::BeforeCoverage),
            };
        }),
    ];
    for (field, change) in changes {
        let mut changed = reference.clone();
        change(&mut changed);
        let difference = same_solution("solution", &reference, &changed)
            .expect_err(&format!("changing {field} is detected"));
        let at_field = format!("solution.{}", field.split(':').next().unwrap_or(field));
        assert!(
            difference.starts_with(&at_field),
            "changing {field} is reported at {at_field}: {difference}"
        );
    }
}

/// Error payloads compare by variant, by field and, for floats, by bits.
#[test]
fn exact_spp_comparison_detects_a_changed_error_payload() {
    let too_few = SolvePolicyError::Solve(SppError::TooFewSatellites {
        used: 3,
        required: 4,
    });
    let pdop = SolvePolicyError::Validation(SolutionValidationError::DegenerateGeometryPdop(7.5));
    let singular = SolvePolicyError::Solve(SppError::Singular(SolveError::SingularJacobian));
    for error in [&too_few, &pdop, &singular] {
        if let Err(difference) = same_policy_result("error", Err(error), Err(&error.clone())) {
            panic!("an error equals its copy: {difference}");
        }
    }
    let changed = [
        (
            &too_few,
            SolvePolicyError::Solve(SppError::TooFewSatellites {
                used: 2,
                required: 4,
            }),
            "error.Solve.used",
        ),
        (
            &too_few,
            SolvePolicyError::Solve(SppError::InvalidInput {
                field: "t_rx_j2000_s",
                kind: SppInputErrorKind::NonFinite,
            }),
            "error.Solve: ",
        ),
        (
            &pdop,
            SolvePolicyError::Validation(SolutionValidationError::DegenerateGeometryPdop(
                f64::from_bits(7.5_f64.to_bits() ^ 1),
            )),
            "error.Validation: ",
        ),
        (
            &singular,
            SolvePolicyError::Solve(SppError::Singular(SolveError::InvalidInput {
                field: "jacobian",
                reason: "empty",
            })),
            "error.Solve.Singular: ",
        ),
        (&singular, SolvePolicyError::NoCoarseSolution, "error: "),
    ];
    for (error, other, at) in &changed {
        let difference = same_policy_result("error", Err(error), Err(other))
            .expect_err("a changed payload is detected");
        assert!(difference.starts_with(at), "{at}: {difference}");
    }
}
