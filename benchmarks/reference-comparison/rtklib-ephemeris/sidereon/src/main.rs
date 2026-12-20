//! Sidereon satellite placement for every listed satellite at every 30 s epoch of
//! 2020-06-25 (GPST), on the inputs `rtklib_ephemeris.c` gives RTKLIB.
//!
//! - `broadcast`: a 22 000 km pseudorange received at the epoch `t` is placed as
//!   RTKLIB `satposs` places it, through the public exact-epoch interface of the
//!   broadcast store: `EphemerisSource::try_transmit_epoch_clock_at_epoch_query`
//!   at `t - P/c`, then
//!   `EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query` and
//!   `ObservableEphemerisSource::velocity_selected_at_epoch_query` at that epoch
//!   less the clock, every record selected at `t`. Epochs are `RtklibEpoch`
//!   values, whole seconds and a fraction, added to as RTKLIB `timeadd` adds.
//! - `sp3`: `Sp3::position_rtklib`, RTKLIB `peph2pos` at the epoch.
//!
//! usage:
//!   sidereon_ephemeris warm broadcast|sp3 epoch|day <product> <sats> <warmup> <min> <max> <min_ms>
//!   sidereon_ephemeris cold broadcast|sp3 <product> <sats>
//!   sidereon_ephemeris dump broadcast|sp3 <product> <sats> <output>
//!
//! `dump` writes the lines `rtklib_ephemeris.c` writes, with `-` for a clock or
//! clock rate the source does not give.

#[path = "../../../common/timing.rs"]
mod timing;

use std::fmt::Write as _;
use std::hint::black_box;

use sidereon_core::astro::time::{ExactEpoch, ExactEpochQuery, RtklibEpoch};
use sidereon_core::constants::C_M_S;
use sidereon_core::ephemeris::{
    BroadcastEphemeris, EphemerisSource, ObservableEphemerisSource, Sp3,
};
use sidereon_core::GnssSatelliteId;

const EPOCHS: usize = 2880;
const STEP_S: f64 = 30.0;
const PSEUDORANGE_M: f64 = 22_000_000.0;

enum Product {
    Broadcast(Box<BroadcastEphemeris>),
    Sp3(Box<Sp3>),
}

struct Placement {
    product: Product,
    satellites: Vec<GnssSatelliteId>,
    epochs: Vec<RtklibEpoch>,
}

/// Position, velocity, clock and clock rate; `None` where nothing is placed, and
/// a `None` clock or clock rate where the source gives none.
type State = Option<([f64; 6], Option<f64>, Option<f64>)>;

fn query(epoch: RtklibEpoch) -> Option<ExactEpochQuery> {
    let (whole, fraction) = epoch.parts();
    ExactEpoch::new(whole, 0)?
        .query()
        .checked_add_binary_seconds(fraction)
}

fn load(kind: &str, product: &str, sats: &str) -> Placement {
    let product = match kind {
        "broadcast" => Product::Broadcast(Box::new(
            BroadcastEphemeris::from_nav(&std::fs::read_to_string(product).expect("read nav"))
                .expect("parse navigation file"),
        )),
        "sp3" => Product::Sp3(Box::new(
            Sp3::parse(&std::fs::read(product).expect("read sp3")).expect("parse SP3"),
        )),
        other => panic!("unknown product {other}"),
    };
    let satellites = std::fs::read_to_string(sats)
        .expect("read satellite list")
        .split_whitespace()
        .map(|token| token.parse().expect("satellite token"))
        .collect();
    let start = RtklibEpoch::from_civil(2020, 6, 25, 0, 0, 0.0).expect("start epoch");
    let epochs = (0..EPOCHS)
        .map(|k| start.checked_add_seconds(STEP_S * k as f64).expect("epoch"))
        .collect();
    Placement {
        product,
        satellites,
        epochs,
    }
}

fn broadcast_state(
    store: &BroadcastEphemeris,
    sat: GnssSatelliteId,
    receive: RtklibEpoch,
    selection: &ExactEpochQuery,
    selection_j2000_s: f64,
) -> State {
    let clock_epoch = receive.checked_add_seconds(-PSEUDORANGE_M / C_M_S)?;
    let clock = EphemerisSource::try_transmit_epoch_clock_at_epoch_query(
        store,
        sat,
        &query(clock_epoch)?,
        selection,
    )
    .ok()??
    .value;
    let transmit = query(clock_epoch.checked_add_seconds(-clock)?)?;
    let (position, clock_s, _) =
        EphemerisSource::try_position_clock_group_delay_selected_at_epoch_query(
            store, sat, &transmit, selection,
        )
        .ok()??
        .value;
    let velocity = ObservableEphemerisSource::velocity_selected_at_epoch_query(
        store,
        sat,
        &transmit,
        selection_j2000_s,
    )
    .ok()?;
    Some((
        [
            position[0],
            position[1],
            position[2],
            velocity[0],
            velocity[1],
            velocity[2],
        ],
        Some(clock_s),
        None,
    ))
}

fn sp3_state(sp3: &Sp3, sat: GnssSatelliteId, epoch: RtklibEpoch) -> State {
    let state = sp3.position_rtklib(sat, epoch).ok()?;
    let position = state.position.as_array();
    let velocity = state.velocity?.as_array();
    Some((
        [
            position[0],
            position[1],
            position[2],
            velocity[0],
            velocity[1],
            velocity[2],
        ],
        state.clock_s,
        state.clock_rate_s_s,
    ))
}

/// Every satellite at one epoch, each result passed to `sink`.
fn place(p: &Placement, epoch: usize, mut sink: impl FnMut(usize, State)) {
    let receive = p.epochs[epoch];
    match &p.product {
        Product::Broadcast(store) => {
            let selection = query(receive).expect("selection epoch");
            let (whole, fraction) = receive.parts();
            let selection_j2000_s = whole as f64 + fraction;
            for (i, &sat) in p.satellites.iter().enumerate() {
                sink(
                    i,
                    broadcast_state(store, sat, receive, &selection, selection_j2000_s),
                );
            }
        }
        Product::Sp3(sp3) => {
            for (i, &sat) in p.satellites.iter().enumerate() {
                sink(i, sp3_state(sp3, sat, receive));
            }
        }
    }
}

fn timed(p: &Placement, epoch: usize) {
    place(p, epoch, |_, state| {
        black_box(state);
    });
}

fn dump(p: &Placement, path: &str) {
    let mut out = String::new();
    let start = p.epochs[0];
    for epoch in 0..EPOCHS {
        let seconds = (STEP_S as usize) * epoch;
        let label = format!(
            "2020-06-25T{:02}:{:02}:{:02}",
            seconds / 3600,
            seconds / 60 % 60,
            seconds % 60
        );
        debug_assert_eq!(p.epochs[epoch].seconds_since(start), seconds as f64);
        place(p, epoch, |i, state| {
            let (ok, values) = match state {
                Some((rs, clock, rate)) => (
                    1,
                    [
                        Some(rs[0]),
                        Some(rs[1]),
                        Some(rs[2]),
                        Some(rs[3]),
                        Some(rs[4]),
                        Some(rs[5]),
                        clock,
                        rate,
                    ],
                ),
                None => (0, [Some(0.0); 8]),
            };
            write!(out, "{label} {} {ok}", p.satellites[i]).unwrap();
            for value in values {
                match value {
                    Some(value) => write!(out, " {:016x}", value.to_bits()).unwrap(),
                    None => out.push_str(" -"),
                }
            }
            out.push('\n');
        });
    }
    std::fs::write(path, out).expect("write dump");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("warm") if args.len() == 10 => {
            let plan = timing::Plan::from_args(&args[6..10]);
            let p = load(&args[2], &args[4], &args[5]);
            match args[3].as_str() {
                "epoch" => timing::measure("epoch", 1, plan, |i| {
                    timed(&p, (i % EPOCHS as u64) as usize)
                }),
                "day" => timing::measure("day", EPOCHS as u64, plan, |_| {
                    for epoch in 0..EPOCHS {
                        timed(&p, epoch);
                    }
                }),
                other => panic!("unknown measurement {other}"),
            }
        }
        Some("cold") if args.len() == 5 => {
            let p = load(&args[2], &args[3], &args[4]);
            timed(&p, 0);
        }
        Some("dump") if args.len() == 6 => {
            let p = load(&args[2], &args[3], &args[4]);
            dump(&p, &args[5]);
        }
        _ => {
            eprintln!("usage: see the header of src/main.rs");
            std::process::exit(2);
        }
    }
}
