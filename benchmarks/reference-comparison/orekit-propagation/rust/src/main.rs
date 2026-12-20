//! One day of numerical propagation with Sidereon: the default integrator
//! (Dormand–Prince 8(5,3) for this step selection) and
//! `ForceModelKind::earth_phase_a(None)` with the DE440 Sun and Moon, the
//! force model of the crate's Orekit propagation test case "full_earth".
//!
//! run <inputs> <lnxp1990.440> final|ephemeris <warm-up> <repetitions> <outputs|->

#[path = "../../../common/harness.rs"]
mod harness;

use std::sync::Arc;

use harness::{arg, hex, series, Lines};
use sidereon_core::astro::de::DeEphemeris;
use sidereon_core::astro::propagator::{
    ForceModelKind, IntegratorKind, PropagationContext, StatePropagator,
};
use sidereon_core::astro::state::CartesianState;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[2]).expect("inputs");
    let mut epochs = Vec::new();
    let mut initial = None;
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields[0] {
            "epoch" => epochs.push(hex(fields[1])),
            "initial" => {
                let v: Vec<f64> = fields[1..].iter().map(|value| hex(value)).collect();
                initial = Some(([v[0], v[1], v[2]], [v[3], v[4], v[5]]));
            }
            other => panic!("unexpected input row {other}"),
        }
    }
    let (position_km, velocity_km_s) = initial.expect("initial state");
    let ephemeris =
        DeEphemeris::from_bytes(&std::fs::read(&args[3]).expect("DE440")).expect("DE440");
    let context = PropagationContext::default().with_de_ephemeris(Arc::new(ephemeris));
    let sample = match args[4].as_str() {
        "final" => false,
        "ephemeris" => true,
        other => panic!("unknown case {other}"),
    };
    let end = *epochs.last().unwrap();

    let (states, counts): (Vec<CartesianState>, Option<[u32; 2]>) =
        series(arg(&args, 5), arg(&args, 6), |_| {
            let propagator = StatePropagator::new(
                epochs[0],
                position_km,
                velocity_km_s,
                ForceModelKind::earth_phase_a(None),
                IntegratorKind::Dp54,
            );
            if sample {
                let states = propagator
                    .ephemeris_with_context(&epochs, &context)
                    .expect("ephemeris");
                (states, None)
            } else {
                let result = propagator
                    .propagate_to_with_context(end, &context)
                    .expect("propagation");
                let counts = [result.stats.accepted_steps, result.stats.evaluations];
                (vec![result.final_state], Some(counts))
            }
        });

    let mut out = Lines::new(&args[7]);
    for state in &states {
        out.add("position_km", &state.position_array())
            .add("velocity_km_s", &state.velocity_array());
    }
    if let Some([steps, evaluations]) = counts {
        out.add("accepted_steps", &[f64::from(steps)])
            .add("evaluations", &[f64::from(evaluations)]);
    }
    out.write(&args[7]);
}
