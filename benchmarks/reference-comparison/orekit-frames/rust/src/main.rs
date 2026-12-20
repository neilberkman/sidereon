//! GCRF to ITRF (IERS 2010) position and velocity transforms with Sidereon.
//!
//! fixture <iers2010.txt>
//!     Checks the `pv` and `inverse_pv` rows of the committed Orekit frame
//!     fixture bit for bit.
//! run <inputs> <epochs per call> <warm-up> <repetitions> <outputs|->
//!     One call transforms the next epoch (or all epochs) in order.

#[path = "../../../common/harness.rs"]
mod harness;

use harness::{arg, hex, series, Lines};
use sidereon_core::astro::frames::{Iers2010EarthOrientationProvider, Iers2010EopSample};
use sidereon_core::astro::time::ValidityMode;

type State = ([f64; 3], [f64; 3]);

struct Epoch {
    mjd: i32,
    seconds: f64,
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
}

fn three(values: &[f64]) -> [f64; 3] {
    [values[0], values[1], values[2]]
}

fn read_inputs(path: &str) -> (Iers2010EarthOrientationProvider, Vec<Epoch>) {
    let text = std::fs::read_to_string(path).expect("inputs");
    let mut eop = Vec::new();
    let mut epochs = Vec::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let mjd: i32 = fields[1].parse().expect("MJD");
        let v: Vec<f64> = fields[2..].iter().map(|value| hex(value)).collect();
        match fields[0] {
            "eop" => eop.push(Iers2010EopSample {
                mjd_utc: mjd,
                xp_arcsec: v[0],
                yp_arcsec: v[1],
                ut1_minus_utc_s: v[2],
                lod_s: v[3],
                dx_arcsec: v[4],
                dy_arcsec: v[5],
                pole_rates_rad_s: Some([v[6], v[7]]),
            }),
            "epoch" => epochs.push(Epoch {
                mjd,
                seconds: v[0],
                position_km: three(&v[1..4]),
                velocity_km_s: three(&v[4..7]),
            }),
            other => panic!("unexpected input row {other}"),
        }
    }
    let provider = Iers2010EarthOrientationProvider::new(eop).expect("EOP");
    (provider, epochs)
}

fn transform(provider: &Iers2010EarthOrientationProvider, epoch: &Epoch) -> State {
    provider
        .orientation_at_utc_mjd(epoch.mjd, epoch.seconds)
        .expect("orientation")
        .gcrf_to_itrf_state_km(epoch.position_km, epoch.velocity_km_s)
        .expect("transform")
}

/// The `pv` and `inverse_pv` rows of the Orekit fixture, as the crate's own
/// test reads them.
fn check_fixture(path: &str) {
    let text = std::fs::read_to_string(path).expect("fixture");
    let rows: Vec<(&str, Vec<f64>)> = text
        .lines()
        .map(|line| {
            let mut columns = line.split_whitespace();
            let name = columns.next().unwrap();
            (name, columns.map(|value| value.parse().unwrap()).collect())
        })
        .collect();
    let samples = rows
        .iter()
        .filter(|(name, _)| *name == "sample")
        .map(|(_, row)| Iers2010EopSample {
            mjd_utc: row[0] as i32,
            xp_arcsec: row[1],
            yp_arcsec: row[2],
            ut1_minus_utc_s: row[3],
            lod_s: row[4],
            dx_arcsec: row[5],
            dy_arcsec: row[6],
            pole_rates_rad_s: row[7].is_finite().then_some([row[7], row[8]]),
        })
        .collect();
    let provider = Iers2010EarthOrientationProvider::new(samples)
        .expect("EOP")
        .with_validity(ValidityMode::Permissive);
    let states: Vec<State> = rows
        .iter()
        .filter(|(name, _)| *name == "state")
        .map(|(_, row)| (three(&row[..3]), three(&row[3..])))
        .collect();
    let mut epoch = None;
    let (mut pv, mut inverse_pv) = (0, 0);
    let (mut checked, mut differing) = (0, 0);
    for (name, expected) in &rows {
        let actual = match *name {
            "epoch" => {
                let orientation = provider
                    .orientation_at_utc_mjd(expected[0] as i32, expected[1])
                    .expect("orientation");
                epoch = Some(orientation);
                (pv, inverse_pv) = (0, 0);
                continue;
            }
            "pv" => {
                let (p, v) = states[pv];
                pv += 1;
                epoch.as_ref().unwrap().gcrf_to_itrf_state_km(p, v)
            }
            "inverse_pv" => {
                let (p, v) = states[inverse_pv];
                inverse_pv += 1;
                epoch.as_ref().unwrap().itrf_to_gcrf_state_km(p, v)
            }
            _ => continue,
        };
        let (p, v) = actual.expect("transform");
        for (a, b) in p.iter().chain(&v).zip(expected) {
            checked += 1;
            differing += usize::from(a.to_bits() != b.to_bits());
        }
    }
    println!("{checked} {differing}");
    assert!(
        checked > 0 && differing == 0,
        "{differing} of {checked} values differ"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args[1] == "fixture" {
        check_fixture(&args[2]);
        return;
    }
    let (provider, epochs) = read_inputs(&args[2]);
    let per_call: usize = arg(&args, 3);
    let result = series(arg(&args, 4), arg(&args, 5), |index| {
        (0..per_call)
            .map(|k| transform(&provider, &epochs[(index * per_call + k) % epochs.len()]))
            .collect::<Vec<_>>()
    });
    let mut out = Lines::new(&args[6]);
    for (p, v) in result {
        out.add("position_km", &p).add("velocity_km_s", &v);
    }
    out.write(&args[6]);
}
