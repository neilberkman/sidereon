//! Without stated BeiDou Klobuchar coefficients, a solve over a broadcast product
//! takes the set the product gives for the receive epoch.

use std::sync::Arc;

use sidereon_core::atmosphere::NequickGArithmetic;
use sidereon_core::ephemeris::{BroadcastEphemeris, Sp3};

use sidereon_core::positioning::{
    solve, solve_broadcast, solve_spp_batch_parallel, solve_spp_batch_serial, solve_static,
    solve_with_fallback, solve_with_policy, spp_inputs_from_rinex_obs, Corrections,
    EphemerisSource, KlobucharCoeffs, NequickGArithmeticSource, RinexSppOptions, RinexSppSource,
    RobustConfig, SolveInputs, SolvePolicy, StaticEpoch, StaticSolveOptions,
};
use sidereon_core::quality::{fde_spp, FdeSppOptions};
use sidereon_core::rinex::observations::{ObservationFile, SignalPolicy};
use sidereon_core::sbas::{
    sbas_prn_to_sat, SbasCorrectedEphemeris, SbasCorrectedEphemerisOwned, SbasCorrectionStore,
    SbasSolveMode,
};
use sidereon_core::ssr::{
    MissingCorrectionAction, RegionalPolicy, SsrCorrectedEphemeris, SsrCorrectedEphemerisOwned,
    SsrCorrectionStore, SsrFallbackPolicy,
};
use sidereon_core::staleness::StalenessPolicy;
use sidereon_core::GnssSystem;

/// A set with a period of 4.6 days. The observations are of local midnight, at which
/// every set with a period of about a day gives the same constant delay.
const BEIDOU: KlobucharCoeffs = KlobucharCoeffs {
    alpha: [2.0000e-08, 0.0, 0.0, 0.0],
    beta: [4.0000e+05, 0.0, 0.0, 0.0],
};

const BEIDOU_LINES: &str = "\
BDSA   2.0000e-08  0.0000e+00  0.0000e+00  0.0000e+00       IONOSPHERIC CORR    
BDSB   4.0000e+05  0.0000e+00  0.0000e+00  0.0000e+00       IONOSPHERIC CORR    
";

fn fixture(path: &str) -> String {
    let path = format!("{}/tests/fixtures/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path}: {error}"))
}

/// The ESBC navigation file as it is, without a BeiDou set, and with one in its header.
fn products() -> [BroadcastEphemeris; 2] {
    let text = fixture("nav/ESBC00DNK_R_20201770000_01D_MN.rnx");
    let first = text.find("GPSA ").expect("GPSA line");
    let with_set = format!("{}{BEIDOU_LINES}{}", &text[..first], &text[first..]);
    [text, with_set].map(|text| BroadcastEphemeris::from_nav(&text).expect("navigation file"))
}

/// The first ESBC epoch on GPS and BeiDou satellites, without BeiDou coefficients.
fn epoch(product: &BroadcastEphemeris) -> SolveInputs {
    let observations =
        ObservationFile::parse(&fixture("obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"))
            .expect("observation file");
    let mut options = RinexSppOptions::new(
        SignalPolicy::default_for(observations.header().version).expect("signals"),
    );
    options.corrections = Corrections::default();
    let mut inputs =
        spp_inputs_from_rinex_obs(&observations, &RinexSppSource::new(product), &options)
            .expect("epochs")
            .into_iter()
            .next()
            .expect("one epoch")
            .inputs;
    inputs.observations.retain(|row| {
        matches!(
            row.satellite_id.system,
            GnssSystem::Gps | GnssSystem::BeiDou
        )
    });
    assert!(inputs
        .observations
        .iter()
        .any(|row| row.satellite_id.system == GnssSystem::BeiDou));
    inputs.beidou_klobuchar = None;
    inputs
}

fn stating(inputs: &SolveInputs, set: Option<KlobucharCoeffs>) -> SolveInputs {
    SolveInputs {
        beidou_klobuchar: set,
        ..inputs.clone()
    }
}

type Position = [f64; 3];

/// Compares a solve over the product with the set (`over_set`) and over the one
/// without it (`over_none`), as functions of the inputs.
fn assert_product_set_is_used(
    name: &str,
    inputs: &SolveInputs,
    over_set: impl Fn(&SolveInputs) -> Position,
    over_none: impl Fn(&SolveInputs) -> Position,
) {
    let gps = Some(inputs.klobuchar);
    let unstated = over_set(inputs);
    assert_eq!(unstated, over_set(&stating(inputs, Some(BEIDOU))), "{name}");
    // A stated set wins, here the GPS one.
    let stated = over_set(&stating(inputs, gps));
    assert_ne!(unstated, stated, "{name}");
    // Without a set in the product, BeiDou takes the GPS coefficients.
    let absent = over_none(inputs);
    assert_eq!(absent, over_none(&stating(inputs, gps)), "{name}");
    assert_eq!(absent, stated, "{name}");
}

fn position(solution: &sidereon_core::positioning::ReceiverSolution) -> Position {
    assert!(solution
        .used_sats
        .iter()
        .any(|sat| sat.system == GnssSystem::BeiDou));
    [
        solution.position.x_m,
        solution.position.y_m,
        solution.position.z_m,
    ]
}

#[test]
fn single_batch_fallback_and_fde_solves_take_the_product_set() {
    let [without, with] = products();
    let inputs = epoch(&with);

    let single =
        |product| move |inputs: &SolveInputs| position(&solve(product, inputs, false).unwrap());
    assert_product_set_is_used("solve", &inputs, single(&with), single(&without));

    let broadcast = |product| {
        move |inputs: &SolveInputs| position(&solve_broadcast(product, inputs, false).unwrap())
    };
    assert_product_set_is_used("broadcast", &inputs, broadcast(&with), broadcast(&without));

    let robust = SolveInputs {
        robust: Some(RobustConfig::default()),
        ..inputs.clone()
    };
    assert_product_set_is_used("robust", &robust, single(&with), single(&without));

    for (name, parallel) in [("serial batch", false), ("parallel batch", true)] {
        let batch = |product| {
            move |inputs: &SolveInputs| {
                let epochs = [inputs.clone(), inputs.clone()];
                let policy = SolvePolicy::default();
                let rows = if parallel {
                    solve_spp_batch_parallel(product, &epochs, false, policy)
                } else {
                    solve_spp_batch_serial(product, &epochs, false, policy)
                };
                position(rows[1].as_ref().unwrap())
            }
        };
        assert_product_set_is_used(name, &inputs, batch(&with), batch(&without));
    }

    let coarse = |product| {
        move |inputs: &SolveInputs| {
            let policy = SolvePolicy {
                coarse_search_seeds: Some(4),
                ..SolvePolicy::default()
            };
            position(&solve_with_policy(product, inputs, false, policy).unwrap())
        }
    };
    assert_product_set_is_used("coarse search", &inputs, coarse(&with), coarse(&without));

    let fallback = |product: &'static BroadcastEphemeris| {
        move |inputs: &SolveInputs| {
            let policy = StalenessPolicy::days(0.0);
            let none: &[Sp3] = &[];
            let sourced = solve_with_fallback(none, product, inputs, policy, false).unwrap();
            position(&sourced.solution)
        }
    };
    let [without_static, with_static] = products().map(|product| &*Box::leak(Box::new(product)));
    assert_product_set_is_used(
        "fallback",
        &inputs,
        fallback(with_static),
        fallback(without_static),
    );

    let fde = |product| {
        move |inputs: &SolveInputs| {
            position(
                &fde_spp(product, inputs, false, &FdeSppOptions::default())
                    .unwrap()
                    .solution,
            )
        }
    };
    assert_product_set_is_used("fde", &inputs, fde(&with), fde(&without));
    assert_product_set_is_used("robust fde", &robust, fde(&with), fde(&without));
}

#[test]
fn a_static_solve_takes_the_product_set() {
    let [without, with] = products();
    let inputs = epoch(&with);
    let run = |product| {
        move |inputs: &SolveInputs| {
            let epochs = [
                StaticEpoch::from_solve_inputs(inputs.clone()),
                StaticEpoch::from_solve_inputs(inputs.clone()),
            ];
            let options = StaticSolveOptions::from_solve_inputs(inputs, false);
            let solution = solve_static(product, &epochs, options).unwrap();
            [
                solution.position.x_m,
                solution.position.y_m,
                solution.position.z_m,
            ]
        }
    };
    assert_product_set_is_used("static", &inputs, run(&with), run(&without));
}

#[test]
fn corrected_and_wrapped_sources_give_the_set_of_their_product() {
    let [without, with] = products().map(Arc::new);
    let inputs = epoch(&with);
    let geo = sbas_prn_to_sat(123).expect("SBAS satellite");
    let sbas = Arc::new(SbasCorrectionStore::default());
    let ssr = Arc::new(SsrCorrectionStore::new());
    let broadcast_where_uncorrected = SsrFallbackPolicy {
        on_missing_correction: MissingCorrectionAction::FallBackToBroadcast,
        regional: RegionalPolicy::DeclineRegional,
    };
    let sources = |product: &Arc<BroadcastEphemeris>| -> Vec<(&str, Box<dyn EphemerisSource>)> {
        let leaked: &'static BroadcastEphemeris = Box::leak(Box::new(product.as_ref().clone()));
        let sbas_leaked: &'static SbasCorrectionStore = Box::leak(Box::default());
        let ssr_leaked: &'static SsrCorrectionStore =
            Box::leak(Box::new(SsrCorrectionStore::new()));
        vec![
            (
                "SBAS",
                Box::new(
                    SbasCorrectedEphemeris::new(leaked, sbas_leaked, geo)
                        .with_mode(SbasSolveMode::MixedAugmentation),
                ),
            ),
            (
                "owned SBAS",
                Box::new(SbasCorrectedEphemerisOwned::new(
                    product.clone(),
                    sbas.clone(),
                    geo,
                )),
            ),
            (
                "SSR",
                Box::new(
                    SsrCorrectedEphemeris::new(leaked, ssr_leaked)
                        .with_fallback(broadcast_where_uncorrected.clone()),
                ),
            ),
            (
                "owned SSR",
                Box::new(
                    SsrCorrectedEphemerisOwned::new(product.clone(), ssr.clone())
                        .with_fallback(broadcast_where_uncorrected.clone()),
                ),
            ),
            ("RINEX source", Box::new(RinexSppSource::new(leaked))),
            (
                "NeQuick arithmetic",
                Box::new(NequickGArithmeticSource::new(
                    leaked,
                    NequickGArithmetic::Fast,
                )),
            ),
        ]
    };
    for ((name, over_set), (_, over_none)) in sources(&with).into_iter().zip(sources(&without)) {
        let t = inputs.t_rx_j2000_s;
        assert_eq!(
            over_set.beidou_klobuchar_at_gpst_j2000_s(t),
            Some(BEIDOU),
            "{name}"
        );
        assert_eq!(
            over_none.beidou_klobuchar_at_gpst_j2000_s(t),
            None,
            "{name}"
        );
        assert_product_set_is_used(
            name,
            &inputs,
            |inputs| position(&solve(over_set.as_ref(), inputs, false).unwrap()),
            |inputs| position(&solve(over_none.as_ref(), inputs, false).unwrap()),
        );
    }
}

#[test]
fn a_solve_without_the_ionosphere_ignores_the_product_set() {
    let [without, with] = products();
    let inputs = SolveInputs {
        corrections: Corrections::NONE,
        ..epoch(&with)
    };
    assert_eq!(
        position(&solve(&with, &inputs, false).unwrap()),
        position(&solve(&without, &inputs, false).unwrap())
    );
}
