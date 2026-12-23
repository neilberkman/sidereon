//! Simulated RTK arcs of one to three constellations with cycle slips.

use std::collections::BTreeMap;

use sidereon_core::astro::math::vec3::{dot3, norm3};
use sidereon_core::ephemeris::Sp3;
use sidereon_core::geometry_quality::ObservabilityTier;
use sidereon_core::rtk::{BaselineReferenceSelection, CycleSlipPolicy};
use sidereon_core::rtk_filter::{
    defaults, solve_rtk_arc, solve_static_rtk_arc, MeasModel, RtkArcConfig, RtkArcEpoch,
    RtkArcObservation, RtkArcPreprocessing, RtkStaticArcConfig, StochasticModel, UpdateOpts,
    ValidatedFixedSolveOpts,
};
use sidereon_core::GnssSystem;

const C_M_S: f64 = 299_792_458.0;
const EARTH_RATE_RAD_S: f64 = 7.292_115_146_7e-5;

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Uniform in `[-1, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

fn range_m(satellite: [f64; 3], receiver: [f64; 3]) -> f64 {
    let d = [0, 1, 2].map(|k| satellite[k] - receiver[k]);
    norm3(d) + EARTH_RATE_RAD_S * (satellite[0] * receiver[1] - satellite[1] * receiver[0]) / C_M_S
}

fn sine_of_elevation(satellite: [f64; 3], receiver: [f64; 3]) -> f64 {
    let d = [0, 1, 2].map(|k| satellite[k] - receiver[k]);
    dot3(d, receiver) / (norm3(d) * norm3(receiver))
}

/// One arc, `slipping` of its satellites with one slip each, and its wavelengths.
fn arc(
    product: &Sp3,
    random: &mut Random,
    systems: &[GnssSystem],
    base: [f64; 3],
    epochs: usize,
    slipping: impl Fn(usize) -> usize,
) -> (Vec<RtkArcEpoch>, BTreeMap<String, f64>) {
    let start = product.epochs_j2000_seconds()[0] + 3_600.0 * (1 + random.below(20)) as f64;
    let rover = base.map(|x| x + 300.0 * random.unit());
    let position = |sat, t| {
        let state = product.position_at_j2000_seconds(sat, t).ok()?;
        Some(state.position.as_array())
    };
    let mut satellites: Vec<_> = product
        .satellites()
        .iter()
        .copied()
        .filter(|sat| systems.contains(&sat.system))
        .filter(|&sat| position(sat, start).is_some_and(|p| sine_of_elevation(p, base) > 0.3))
        .collect();
    for last in (1..satellites.len()).rev() {
        satellites.swap(last, random.below(last + 1));
    }
    let slips = slipping(satellites.len());
    // Slip epoch, jump and ambiguity in cycles.
    let plan: Vec<(usize, f64, f64)> = (0..satellites.len())
        .map(|k| {
            let at = 1 + random.below(epochs - 1);
            let jump = if k < slips {
                1.0 + random.below(9) as f64
            } else {
                0.0
            };
            (at, jump, random.below(100) as f64)
        })
        .collect();
    let wavelengths: BTreeMap<String, f64> = satellites
        .iter()
        .map(|sat| {
            let frequency_hz = match sat.system {
                GnssSystem::BeiDou => 1_561.098e6,
                _ => 1_575.42e6,
            };
            (sat.to_string(), C_M_S / frequency_hz)
        })
        .collect();
    let arc = (0..epochs)
        .map(|index| {
            let t = start + 30.0 * index as f64;
            let mut epoch = RtkArcEpoch {
                base: Vec::new(),
                rover: Vec::new(),
                satellite_positions_m: BTreeMap::new(),
                base_satellite_positions_m: BTreeMap::new(),
                rover_satellite_positions_m: BTreeMap::new(),
                velocity_mps: None,
                prediction_time_s: Some(t),
                prediction_epoch: None,
            };
            for (sat, &(at, jump, ambiguity)) in satellites.iter().zip(&plan) {
                let id = sat.to_string();
                let at_t = position(*sat, t).expect("a position");
                let slipped = index >= at && jump != 0.0;
                let cycles = ambiguity + if slipped { jump } else { 0.0 };
                let mut observe = |receiver, cycles: f64, lli| RtkArcObservation {
                    satellite_id: id.clone(),
                    ambiguity_id: id.clone(),
                    code_m: range_m(at_t, receiver) + 0.5 * random.unit(),
                    phase_m: range_m(at_t, receiver)
                        + cycles * wavelengths[&id]
                        + 0.004 * random.unit(),
                    lli,
                };
                epoch.base.push(observe(base, 0.0, None));
                let lli = (slipped && index == at).then_some(1);
                epoch.rover.push(observe(rover, cycles, lli));
                epoch.satellite_positions_m.insert(id, at_t);
            }
            epoch
        })
        .collect();
    (arc, wavelengths)
}

/// No arc that solves without a look for slips fails with the default, whatever its
/// constellations and however many satellites slip.
#[test]
fn every_arc_that_solves_without_slip_handling_solves_with_the_default() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
    );
    let product = Sp3::parse(&std::fs::read(path).expect("read")).expect("parse");
    let sites = [
        [-4_646_678.6, 2_553_206.3, -3_534_378.9],
        [1_202_430.0, 252_626.0, 6_237_767.0],
        [1_130_773.0, -4_831_253.0, 3_994_200.0],
    ];
    use GnssSystem::{BeiDou, Galileo, Gps};
    let mut random = Random(480);
    let mut solved = 0;
    for systems in [&[Gps][..], &[Gps, Galileo], &[Gps, Galileo, BeiDou]] {
        for epochs in [6, 12, 20] {
            for share in 0..3 {
                for site in sites {
                    let slipping = |n: usize| match share {
                        0 => n.div_ceil(3),
                        1 => n.saturating_sub(2),
                        _ => n,
                    };
                    let (arc, wavelengths_m) =
                        arc(&product, &mut random, systems, site, epochs, slipping);
                    let config = |cycle_slip: Option<CycleSlipPolicy>| {
                        let preprocessing = RtkArcPreprocessing {
                            cycle_slip,
                            ..RtkArcPreprocessing::default()
                        };
                        RtkArcConfig::new(
                            site,
                            BaselineReferenceSelection::Auto,
                            MeasModel {
                                code_sigma_m: 0.6,
                                phase_sigma_m: 0.005,
                                sagnac: true,
                                stochastic: StochasticModel::Simple {
                                    elevation_weighting: true,
                                },
                            },
                            30.0,
                            30.0,
                            [0.0; 3],
                            wavelengths_m.clone(),
                            wavelengths_m.keys().map(|id| (id.clone(), 0.0)).collect(),
                            UpdateOpts::default(),
                            preprocessing,
                        )
                    };
                    let batch = |config: RtkArcConfig| {
                        let options = ValidatedFixedSolveOpts::default();
                        solve_static_rtk_arc(&arc, &RtkStaticArcConfig::new(config, options))
                    };
                    let what = format!("{systems:?}, {epochs} epochs, share {share}, {site:?}");
                    let whole = batch(config(None)).is_ok();
                    let sequential = solve_rtk_arc(&arc, &config(None)).is_ok();
                    solved += usize::from(whole) + usize::from(sequential);
                    for least in [defaults::MIN_AMBIGUITY_EPOCHS, 10] {
                        let split = config(RtkArcPreprocessing::default().cycle_slip)
                            .with_min_ambiguity_epochs(least);
                        if whole {
                            let result = batch(split.clone());
                            assert!(result.is_ok(), "{what}, {least}: {:?}", result.err());
                        }
                        if sequential {
                            let result = solve_rtk_arc(&arc, &split);
                            assert!(result.is_ok(), "{what}, {least}: {:?}", result.err());
                        }
                    }
                }
            }
        }
    }
    assert!(solved > 150, "{solved}");
}

/// An epoch with fewer than three double differences does not determine the position by
/// itself. The filter carries on from its state, with a slip and without, and reports
/// the epoch's geometry as deficient.
#[test]
fn epochs_with_few_satellites_do_not_end_a_sequential_arc() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
    );
    let product = Sp3::parse(&std::fs::read(path).expect("read")).expect("parse");
    let site = [1_130_773.0, -4_831_253.0, 3_994_200.0];
    let mut random = Random(77);
    let mut deficient = 0;
    for _ in 0..120 {
        let systems = [GnssSystem::Gps, GnssSystem::Galileo];
        let (mut arc, wavelengths_m) = arc(&product, &mut random, &systems, site, 8, |n| n);
        // The references stay, of the others `kept` at the third and the fifth epoch.
        for (index, kept) in [(2, random.below(3)), (4, random.below(3))] {
            let mut seen = BTreeMap::<String, usize>::new();
            let gone: Vec<String> = arc[index]
                .rover
                .iter()
                .filter(|observation| {
                    let system = observation.satellite_id[..1].to_string();
                    let place = seen.entry(system.clone()).or_default();
                    *place += 1;
                    *place > if system == "G" { 1 + kept } else { 1 }
                })
                .map(|observation| observation.satellite_id.clone())
                .collect();
            let epoch = &mut arc[index];
            epoch.base.retain(|o| !gone.contains(&o.satellite_id));
            epoch.rover.retain(|o| !gone.contains(&o.satellite_id));
        }
        for cycle_slip in [None, Some(CycleSlipPolicy::SplitArc)] {
            let config = RtkArcConfig::new(
                site,
                BaselineReferenceSelection::Auto,
                MeasModel {
                    code_sigma_m: 0.6,
                    phase_sigma_m: 0.005,
                    sagnac: true,
                    stochastic: StochasticModel::Simple {
                        elevation_weighting: true,
                    },
                },
                30.0,
                30.0,
                [0.0; 3],
                wavelengths_m.clone(),
                wavelengths_m.keys().map(|id| (id.clone(), 0.0)).collect(),
                UpdateOpts::default(),
                RtkArcPreprocessing {
                    cycle_slip,
                    ..RtkArcPreprocessing::default()
                },
            );
            let solution = solve_rtk_arc(&arc, &config)
                .unwrap_or_else(|error| panic!("{cycle_slip:?}: {error:?}"));
            for epoch in &solution.epochs {
                let double_differences =
                    epoch.used_satellite_ids.len() - epoch.reference_satellite_ids.len();
                let quality = epoch.geometry_quality;
                if double_differences < 3 {
                    deficient += 1;
                    assert_eq!(quality.tier, ObservabilityTier::RankDeficient);
                    assert!(quality.rank <= 2 * double_differences);
                    assert!(quality.gdop.is_infinite() && quality.condition_number.is_infinite());
                    assert!(!quality.covariance_validated && !quality.raim_checkable);
                }
            }
        }
    }
    assert!(deficient >= 480, "{deficient}");
}
