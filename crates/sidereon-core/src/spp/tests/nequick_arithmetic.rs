//! The arithmetic that a solve evaluates NeQuick-G with is that of its source.

use std::cell::Cell;

use crate::astro::time::ExactEpoch;
use crate::constants::F_E1_HZ;
use crate::dgnss::CodeObservation;
use crate::ephemeris::BroadcastEphemeris;
use crate::estimation::recipe::SolverRecipe;
use crate::ionex::{
    nequick_g_delay_m_with_arithmetic, GalileoNequickCoeffs, NequickGArithmetic, NequickGRayEval,
};
use crate::observables::{ObservableEphemerisSource, ObservableState, ObservablesError};
use crate::positioning::{
    solve_spp_from_rinex_obs, solve_spp_from_rinex_obs_exact, spp_inputs_from_rinex_obs,
    RinexSppAssemblySource, RinexSppBroadcastCorrections, RinexSppOptions, RinexSppSource,
};
use crate::quality::{fde_spp, FdeSppOptions};
use crate::rinex::observations::ObservationFile;
use crate::scenario::{
    DeclaredScenarioSource, ScenarioExternalProduct, ScenarioExternalProductKind,
};
use crate::spp::{
    sat_model, solve, solve_spp_batch_parallel, solve_spp_batch_serial,
    solve_with_doppler_velocity, solve_with_exact_epoch, solve_with_fallback,
    solve_with_placement_pseudoranges, solve_with_policy, solve_with_solver, Corrections,
    EphemerisSource, ExactSolveInputs, GalileoIonosphereModel, NequickGArithmeticSource,
    SatModelEnv, SolveInputs, SolvePolicy, SppIonosphere, SppModelRecipe, SppPlacementOptions,
    TransmitStateMemo, Ut1Tracked,
};
use crate::staleness::StalenessPolicy;
use crate::static_positioning::{solve_static, StaticEpoch, StaticSolveOptions};
use crate::{GnssSatelliteId, GnssSystem};

fn broadcast() -> BroadcastEphemeris {
    BroadcastEphemeris::from_nav(include_str!(
        "../../../tests/fixtures/nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
    ))
    .expect("navigation fixture")
}

/// The first epoch of the ESBC observations.
fn observations() -> ObservationFile {
    let text =
        include_str!("../../../tests/fixtures/obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx");
    let end = text
        .match_indices("\n>")
        .nth(1)
        .map_or(text.len(), |(index, _)| index + 1);
    ObservationFile::parse(&text[..end]).expect("observation fixture")
}

fn options(model: GalileoIonosphereModel) -> RinexSppOptions {
    RinexSppOptions::default_for(&observations())
        .expect("default signals")
        .with_corrections(Corrections::IONO_TROPO)
        .with_galileo_ionosphere(model)
}

/// Inputs with the broadcast NeQuick-G coefficients, six GPS and two Galileo
/// satellites.
fn inputs(store: &BroadcastEphemeris) -> SolveInputs {
    let epochs = spp_inputs_from_rinex_obs(
        &observations(),
        store,
        &options(GalileoIonosphereModel::NequickG),
    )
    .expect("assembled inputs");
    let mut inputs = epochs[0].inputs.clone();
    assert!(inputs.galileo_nequick.is_some());
    let mut kept = [(GnssSystem::Gps, 6), (GnssSystem::Galileo, 2)];
    inputs.observations.retain(|observation| {
        kept.iter_mut().any(|(system, count)| {
            let keep = observation.satellite_id.system == *system && *count > 0;
            *count -= usize::from(keep);
            keep
        })
    });
    assert_eq!(inputs.observations.len(), 8);
    inputs
}

/// Broadcast states that count how often the arithmetic is asked for.
struct Asked {
    store: BroadcastEphemeris,
    count: Cell<usize>,
}

impl EphemerisSource for Asked {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        EphemerisSource::position_clock_at_j2000_s(&self.store, sat, t_j2000_s)
    }

    fn nequick_g_arithmetic(&self) -> NequickGArithmetic {
        self.count.set(self.count.get() + 1);
        NequickGArithmetic::Fast
    }
}

impl ObservableEphemerisSource for Asked {
    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        ObservableEphemerisSource::observable_state_at_j2000_s(&self.store, sat, t_j2000_s)
    }
}

impl RinexSppAssemblySource for Asked {
    fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
        self.store.rinex_spp_broadcast_corrections()
    }
}

/// Every solve that evaluates NeQuick-G asks its source for the arithmetic, and the
/// differential solve, which corrects no atmosphere, does not.
#[test]
fn solves_ask_the_source_for_the_arithmetic() {
    let source = Asked {
        store: broadcast(),
        count: Cell::new(0),
    };
    let inputs = inputs(&source.store);
    let asked = |name: &str, run: &dyn Fn()| {
        source.count.set(0);
        run();
        assert!(source.count.get() > 0, "{name}");
    };
    let policy = SolvePolicy::default();
    asked("solve", &|| {
        solve(&source, &inputs, true).expect("solve");
    });
    asked("solve_with_solver", &|| {
        solve_with_solver(&source, &inputs, true, SolverRecipe::OwnedDeterministicTrf)
            .expect("solve_with_solver");
    });
    asked("solve_with_policy", &|| {
        solve_with_policy(&source, &inputs, true, policy).expect("solve_with_policy");
    });
    asked("solve_spp_batch_serial", &|| {
        let epochs = [inputs.clone()];
        for result in solve_spp_batch_serial(&source, &epochs, true, policy) {
            result.expect("solve_spp_batch_serial");
        }
    });
    asked("solve_with_exact_epoch", &|| {
        let exact = ExactSolveInputs {
            inputs: inputs.clone(),
            receive_epoch: ExactEpoch::new(inputs.t_rx_j2000_s as i64, 0).expect("whole seconds"),
        };
        solve_with_exact_epoch(&source, &exact, true).expect("solve_with_exact_epoch");
    });
    asked("solve_with_placement_pseudoranges", &|| {
        let codes = inputs
            .observations
            .iter()
            .map(|o| (o.satellite_id, o.pseudorange_m))
            .collect();
        let placement = SppPlacementOptions::new(&codes);
        solve_with_placement_pseudoranges(&source, &inputs, placement, true)
            .expect("solve_with_placement_pseudoranges");
    });
    asked("solve_with_fallback", &|| {
        let stale = StalenessPolicy::default();
        solve_with_fallback(&[], &source, &inputs, stale, true).expect("solve_with_fallback");
    });
    asked("solve_with_doppler_velocity", &|| {
        solve_with_doppler_velocity(&source, &inputs, &[], true)
            .expect("solve_with_doppler_velocity");
    });
    asked("fde_spp", &|| {
        fde_spp(&source, &inputs, true, &FdeSppOptions::default()).expect("fde_spp");
    });
    asked("solve_static", &|| {
        let epoch = StaticEpoch::from_solve_inputs(inputs.clone());
        let options = StaticSolveOptions::from_solve_inputs(&inputs, true);
        solve_static(&source, &[epoch], options).expect("solve_static");
    });
    asked("RINEX solves", &|| {
        let options = options(GalileoIonosphereModel::NequickG);
        for epoch in solve_spp_from_rinex_obs_exact(&source, &observations(), &options, true)
            .expect("solve_spp_from_rinex_obs_exact")
        {
            epoch.solution.expect("a solution");
        }
    });

    source.count.set(0);
    let codes: Vec<_> = inputs
        .observations
        .iter()
        .map(|o| CodeObservation::new(o.satellite_id.to_string(), o.pseudorange_m))
        .collect();
    let guess = inputs.initial_guess;
    crate::dgnss::solve_position(
        &source,
        [guess[0], guess[1], guess[2]],
        &codes,
        &codes,
        inputs.clone(),
        true,
    )
    .expect("differential solve");
    assert_eq!(source.count.get(), 0, "dgnss::solve_position");
}

/// The delay of the measurement model has the bits of the arithmetic of the source,
/// through every source in the library that wraps another.
#[test]
fn wrapping_sources_keep_the_arithmetic() {
    let store = broadcast();
    let inputs = inputs(&store);
    let coeffs = inputs.galileo_nequick.expect("coefficients");
    let sat = inputs
        .observations
        .iter()
        .find(|o| o.satellite_id.system == GnssSystem::Galileo)
        .expect("a Galileo satellite");
    let guess = inputs.initial_guess;
    let receiver = [guess[0], guess[1], guess[2]];
    let recipe = SppModelRecipe::reference();
    let delay = |source: &dyn EphemerisSource| {
        let env = SatModelEnv {
            eph: source,
            t_rx_j2000_s: inputs.t_rx_j2000_s,
            receive_epoch: None,
            t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
            day_of_year: inputs.day_of_year,
            corrections: Corrections::IONO,
            met: crate::spp::ModelMet::Stated(inputs.met),
            troposphere_model: inputs.troposphere_model,
            glonass_channels: &inputs.glonass_channels,
            model: recipe,
            pseudorange_code: inputs.pseudorange_code,
            placement_pseudoranges_m: None,
        };
        let model = sat_model(
            &env,
            sat.satellite_id,
            receiver,
            0.0,
            sat.pseudorange_m,
            SppIonosphere::NequickG(coeffs),
        )
        .expect("a model");
        (model.iono_m, model.sat_rot_ecef_m)
    };

    let (exact_m, position) = delay(&store);
    let expected = |arithmetic| {
        let station = crate::spp::geodetic_from_ecef(recipe.frame, receiver);
        let satellite = crate::spp::geodetic_from_ecef(recipe.frame, position);
        // 2020-06-25 00:00:00 GPS time is 18 seconds before midnight UTC.
        let ray = NequickGRayEval {
            month: 6,
            utc_hours: 86_382.0 / 3600.0,
            station_lon_deg: station.lon_rad.to_degrees(),
            station_lat_deg: station.lat_rad.to_degrees(),
            station_height_m: station.height_m,
            satellite_lon_deg: satellite.lon_rad.to_degrees(),
            satellite_lat_deg: satellite.lat_rad.to_degrees(),
            satellite_height_m: satellite.height_m,
        };
        nequick_g_delay_m_with_arithmetic(&coeffs, &ray, F_E1_HZ, arithmetic).expect("a delay")
    };
    let fast_m = expected(NequickGArithmetic::Fast);
    assert_eq!(
        exact_m.to_bits(),
        expected(NequickGArithmetic::Exact).to_bits()
    );
    assert_ne!(exact_m.to_bits(), fast_m.to_bits());

    let fast = NequickGArithmeticSource::new(&store, NequickGArithmetic::Fast);
    let exact = NequickGArithmeticSource::new(&store, NequickGArithmetic::Exact);
    let identity = ScenarioExternalProduct {
        kind: ScenarioExternalProductKind::Broadcast,
        product_id: "broadcast".to_owned(),
        content_digest: "sidereon-fnv64:0".to_owned(),
    };
    let sources: [(&str, &dyn EphemerisSource); 6] = [
        ("NequickGArithmeticSource", &fast),
        ("RinexSppSource", &RinexSppSource::new(&fast)),
        ("Ut1Tracked", &Ut1Tracked::new(&fast)),
        ("TransmitStateMemo", &TransmitStateMemo::new(&fast, 1)),
        (
            "DeclaredScenarioSource",
            &DeclaredScenarioSource::new(&fast, identity),
        ),
        (
            "nested",
            &NequickGArithmeticSource::new(&exact, NequickGArithmetic::Fast),
        ),
    ];
    for (name, source) in sources {
        assert_eq!(source.nequick_g_arithmetic(), NequickGArithmetic::Fast);
        assert_eq!(delay(source).0.to_bits(), fast_m.to_bits(), "{name}");
    }
}

/// The options of the RINEX solves set the fast arithmetic or leave that of the source,
/// and the solutions are those of the assembled inputs with the wrapped source.
#[test]
fn rinex_options_choose_the_fast_arithmetic() {
    let store = broadcast();
    let fast = NequickGArithmeticSource::new(&store, NequickGArithmetic::Fast);
    let observations = observations();
    let assemble = |model| {
        spp_inputs_from_rinex_obs(&observations, &store, &options(model)).expect("assembled")
    };
    let nequick = assemble(GalileoIonosphereModel::NequickG);
    let nequick_fast = assemble(GalileoIonosphereModel::NequickGFast);
    assert_eq!(format!("{nequick:?}"), format!("{nequick_fast:?}"));
    let coeffs: Option<GalileoNequickCoeffs> = nequick[0].inputs.galileo_nequick;
    assert!(coeffs.is_some());

    let policy = SolvePolicy::default();
    let expected = solve_with_policy(&fast, &nequick[0].inputs, true, policy).expect("a solution");
    let solved = solve_spp_from_rinex_obs(
        &store,
        &observations,
        &options(GalileoIonosphereModel::NequickGFast),
        true,
        policy,
    )
    .expect("the RINEX solve");
    let solution = solved[0].solution.as_ref().expect("a solution");
    assert_eq!(format!("{solution:?}"), format!("{expected:?}"));

    let parallel = solve_spp_batch_parallel(&fast, &[nequick[0].inputs.clone()], true, policy);
    let parallel = parallel[0].as_ref().expect("a solution");
    assert_eq!(format!("{parallel:?}"), format!("{expected:?}"));
}
