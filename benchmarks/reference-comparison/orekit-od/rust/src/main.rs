//! Precise orbit fits of GPS SP3 arcs with Sidereon's default options:
//! `fit_sp3_ecef_precise_orbits` with `OrbitFitOptions::default()`, which
//! uses the analytic Sun and Moon, or the same options with the DE440 Sun
//! and Moon attached.
//!
//! run <sp3> <inputs> analytic|de440 <lnxp1990.440> <satellites> <warm-up> <repetitions> <outputs|->
//!     <satellites> is one satellite such as G03, or "all" for every GPS
//!     satellite listed in <inputs>.

#[path = "../../../common/harness.rs"]
mod harness;

use std::sync::Arc;

use harness::{arg, hex, series, Lines};
use sidereon_core::astro::de::DeEphemeris;
use sidereon_core::astro::frames::{Iers2010EarthOrientationProvider, Iers2010EopSample};
use sidereon_core::astro::propagator::PropagationContext;
use sidereon_core::ephemeris::Sp3;
use sidereon_core::orbit_determination::{
    fit_sp3_ecef_precise_orbits, OrbitFitCovariance, OrbitFitOptions,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

fn gps(id: &str) -> GnssSatelliteId {
    assert!(id.starts_with('G'), "GPS satellites only: {id}");
    GnssSatelliteId::new(GnssSystem::Gps, id[1..].parse().expect("PRN")).expect("satellite")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let product = Sp3::parse(&std::fs::read(&args[2]).expect("SP3")).expect("SP3");
    let text = std::fs::read_to_string(&args[3]).expect("inputs");
    let mut all = Vec::new();
    let mut eop = Vec::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields[0] {
            "satellites" => all = fields[1..].iter().map(|id| id.to_string()).collect(),
            "eop" => {
                let v: Vec<f64> = fields[2..].iter().map(|value| hex(value)).collect();
                eop.push(Iers2010EopSample {
                    mjd_utc: fields[1].parse().expect("MJD"),
                    xp_arcsec: v[0],
                    yp_arcsec: v[1],
                    ut1_minus_utc_s: v[2],
                    lod_s: v[3],
                    dx_arcsec: v[4],
                    dy_arcsec: v[5],
                    pole_rates_rad_s: Some([v[6], v[7]]),
                });
            }
            other => panic!("unexpected input row {other}"),
        }
    }
    let provider = Iers2010EarthOrientationProvider::new(eop).expect("EOP");
    let mut options = OrbitFitOptions::default();
    match args[4].as_str() {
        "analytic" => {}
        "de440" => {
            let bytes = std::fs::read(&args[5]).expect("DE440");
            let ephemeris = DeEphemeris::from_bytes(&bytes).expect("DE440");
            options.propagation_context =
                PropagationContext::new().with_de_ephemeris(Arc::new(ephemeris));
        }
        other => panic!("unknown bodies {other}"),
    }
    let names: Vec<String> = if args[6] == "all" {
        all
    } else {
        args[6].split(',').map(str::to_string).collect()
    };
    let satellites: Vec<GnssSatelliteId> = names.iter().map(|id| gps(id)).collect();

    let report = series(arg(&args, 7), arg(&args, 8), |_| {
        fit_sp3_ecef_precise_orbits(&product, &satellites, &provider, &options).expect("fit")
    });

    let mut out = Lines::new(&args[9]);
    for satellite in &satellites {
        let fit = &report.fits[satellite];
        let stats = &report.ledger.per_sat[satellite];
        out.add("position_km", &fit.initial_state.position_array())
            .add("velocity_km_s", &fit.initial_state.velocity_array());
        let OrbitFitCovariance::Estimated { matrix } = &fit.covariance else {
            panic!("no state covariance for {satellite:?}");
        };
        for row in matrix.iter() {
            out.add("covariance", row);
        }
        // Orekit counts the seed evaluation as an iteration.
        out.add("iterations", &[(fit.iterations + 1) as f64])
            .add("seed_rms_3d_m", &[fit.seed_rms_3d_m])
            .add(
                "rtn_rms_m",
                &[stats.radial_rms_m, stats.along_rms_m, stats.cross_rms_m],
            )
            .add("rtn_rms_3d_m", &[stats.rms_3d_m]);
        assert_eq!(fit.fit_rms_3d_m.to_bits(), stats.rms_3d_m.to_bits());
    }
    out.write(&args[9]);
}
