#![cfg(sidereon_repo_tests)]
//! The batch SPP entry points against the single-epoch [`solve_spp`].
//!
//! Element `i` of either batch is [`solve_spp`] of `epochs[i]`, failures
//! included: the [`Error::Spp`] payload is compared field by field like a
//! solution.

use sidereon::ephemeris::Sp3;
use sidereon::{
    load_sp3, parse_rinex_obs, solve_spp, solve_spp_batch, solve_spp_batch_serial,
    spp_inputs_from_rinex_obs, Error, RinexSppOptions,
};
use sidereon_core::astro::math::least_squares::SolveError;
use sidereon_core::dop::{Dop, PositionCovariance};
use sidereon_core::frame::{ItrfPositionM, Wgs84Geodetic};
use sidereon_core::geometry_quality::GeometryQuality;
use sidereon_core::positioning::{
    solve_with_policy, Corrections, KlobucharCoeffs, ReceiverSolution, RejectedSat,
    RejectionReason, RobustConfig, SolutionMetadata, SolveInputs, SolvePolicy, SolvePolicyError,
    SppError, SppInputErrorKind,
};
use sidereon_core::quality::SolutionValidationError;
use sidereon_core::ssr::SsrCorrectionSize;

#[path = "../../sidereon-core/tests/common/spp_batch.rs"]
mod spp_batch;

use spp_batch::{mixed_batch, outcome, same_policy_result, MIXED_BATCH_OUTCOMES};

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../sidereon-core/tests/fixtures")
        .join(name)
}

fn sp3() -> Sp3 {
    let path = fixture("sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    load_sp3(&bytes).expect("parse the COD precise SP3")
}

/// Three ESBC epochs 20 minutes apart, assembled with each system's default
/// signal, both atmosphere corrections and a GPS ionosphere set, which the product lacks.
fn good_epochs(sp3: &Sp3) -> Vec<SolveInputs> {
    let path = fixture("obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let obs = parse_rinex_obs(&text).expect("parse the ESBC observations");
    let options = RinexSppOptions::default_for(&obs)
        .expect("default signal policy")
        .with_corrections(Corrections::IONO_TROPO);
    spp_inputs_from_rinex_obs(&obs, sp3, &options)
        .expect("assemble SPP inputs")
        .into_iter()
        .step_by(40)
        .take(3)
        .map(|epoch| SolveInputs {
            klobuchar: KlobucharCoeffs::GPS_2004_01_01,
            ..epoch.inputs
        })
        .collect()
}

/// The solution, or the [`Error::Spp`] payload every SPP failure carries.
fn spp_result(
    result: &sidereon::Result<ReceiverSolution>,
) -> Result<&ReceiverSolution, &SolvePolicyError> {
    match result {
        Ok(solution) => Ok(solution),
        Err(Error::Spp(error)) => Err(error),
        Err(other) => panic!("an SPP failure is Error::Spp, not {other:?}"),
    }
}

fn assert_same(
    path: &str,
    a: Result<&ReceiverSolution, &SolvePolicyError>,
    b: Result<&ReceiverSolution, &SolvePolicyError>,
) {
    if let Err(difference) = same_policy_result(path, a, b) {
        panic!("{difference}");
    }
}

#[test]
fn batch_spp_equals_each_single_epoch_solve_spp() {
    let sp3 = sp3();
    let epochs = mixed_batch(&good_epochs(&sp3));
    let policy = SolvePolicy::default();
    for with_geodetic in [false, true] {
        let single: Vec<_> = epochs
            .iter()
            .map(|inputs| solve_spp(&sp3, inputs, with_geodetic, policy))
            .collect();
        let kinds: Vec<_> = single
            .iter()
            .map(|result| outcome(spp_result(result)))
            .collect();
        assert_eq!(kinds, MIXED_BATCH_OUTCOMES);
        for (i, (inputs, result)) in epochs.iter().zip(&single).enumerate() {
            let core = solve_with_policy(&sp3, inputs, with_geodetic, policy);
            assert_same(
                &format!("solve_spp[{i}]"),
                spp_result(result),
                core.as_ref(),
            );
            if let Ok(solution) = result {
                assert_eq!(solution.geodetic.is_some(), with_geodetic);
            }
        }

        for (name, batch) in [
            (
                "solve_spp_batch_serial",
                solve_spp_batch_serial(&sp3, &epochs, with_geodetic, policy),
            ),
            (
                "solve_spp_batch",
                solve_spp_batch(&sp3, &epochs, with_geodetic, policy),
            ),
        ] {
            assert_eq!(batch.len(), epochs.len(), "{name}");
            for (i, (result, expected)) in batch.iter().zip(&single).enumerate() {
                assert_same(
                    &format!("{name}[{i}]"),
                    spp_result(result),
                    spp_result(expected),
                );
            }
        }
    }
}

#[test]
fn batch_spp_of_no_epochs_is_empty() {
    let sp3 = sp3();
    for with_geodetic in [false, true] {
        assert!(
            solve_spp_batch_serial(&sp3, &[], with_geodetic, SolvePolicy::default()).is_empty()
        );
        assert!(solve_spp_batch(&sp3, &[], with_geodetic, SolvePolicy::default()).is_empty());
    }
}
