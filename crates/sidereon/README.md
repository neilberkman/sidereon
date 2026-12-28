# sidereon

GNSS and astrodynamics for Rust: propagate satellites, predict passes, solve
precise positions (SPP / RTK / PPP), and convert between coordinate frames and
time scales, checked against the references the field trusts (Vallado, Skyfield,
IGS, IERS).

It's a pure-Rust engine, fast and `#![forbid(unsafe_code)]` at the surface, with
one ergonomic crate that re-exports the whole stack. You just `cargo add
sidereon`.

## Install

```sh
cargo add sidereon
```

## Quickstart: when does the ISS fly over you?

No data files, no setup: give it a two-line element set and a ground station,
and ask when the satellite climbs above 10 degrees of elevation.

```rust,no_run
use std::error::Error;
use std::time::{SystemTime, UNIX_EPOCH};

use sidereon::passes::{
    find_passes_for_satellite, GroundStation, PassError, PassFinderOptions, SatellitePass,
    UtcInstant,
};
use sidereon::sgp4::Satellite;

fn main() -> Result<(), Box<dyn Error>> {
    // Real ISS orbital elements (grab fresh ones from CelesTrak any time).
    let iss = Satellite::from_tle(
        "1 25544U 98067A   26178.50947090  .00006280  00000+0  12016-3 0  9996",
        "2 25544  51.6322 248.9966 0004278 238.4942 121.5629 15.49454046573359",
    )?;

    // A ground station: latitude, longitude in degrees, altitude in metres.
    let berkeley = GroundStation {
        latitude_deg: 37.87,
        longitude_deg: -122.27,
        altitude_m: 52.0,
    };

    // The next 24 hours, as UTC unix microseconds (the time unit everywhere here).
    let now_us = SystemTime::now().duration_since(UNIX_EPOCH)?.as_micros() as i64;
    let start = UtcInstant::from_unix_microseconds(now_us);
    let end = UtcInstant::from_unix_microseconds(now_us + 24 * 3_600 * 1_000_000);

    let passes = passes_above_10_deg(&iss, berkeley, start, end)?;

    for pass in &passes {
        let secs = pass.aos.unix_microseconds() / 1_000_000;
        let (hh, mm) = ((secs % 86_400) / 3_600, (secs % 3_600) / 60);
        let minutes = (pass.los.unix_microseconds() - pass.aos.unix_microseconds()) as f64 / 60.0e6;
        println!("{hh:02}:{mm:02} UTC | {minutes:4.1} min | peak {:2.0} deg", pass.max_elevation_deg);
    }
    Ok(())
}

/// Every pass that climbs above 10 degrees. AOS and LOS are the times the
/// satellite crosses 10 degrees, not the horizon.
fn passes_above_10_deg(
    satellite: &Satellite,
    station: GroundStation,
    start: UtcInstant,
    end: UtcInstant,
) -> Result<Vec<SatellitePass>, PassError> {
    // `PassFinderOptions` is `#[non_exhaustive]`: start from the defaults and
    // set the fields you need.
    let mut options = PassFinderOptions::default();
    options.elevation_mask_deg = 10.0;
    find_passes_for_satellite(satellite, station, start, end, options)
}
```

A typical run prints something like:

```text
08:30 UTC |  6.8 min | peak 88 deg
15:01 UTC |  6.6 min | peak 56 deg
16:39 UTC |  3.5 min | peak 14 deg
```

Each [`SatellitePass`] gives you acquisition (`aos`) and loss (`los`) at the
elevation mask, culmination time, and peak elevation. The same
`sidereon::passes` module has `look_angle` (azimuth / elevation / range to a
satellite at an instant), `ground_track`, and `propagate_teme_arc` for raw state
vectors; `Satellite` from `sidereon::sgp4` is the propagator behind all of it.

The search reads UT1 from the IERS table bundled with the crate. A window that
reaches past the end of the table returns `PassError::Ut1OutsideCoverage`
rather than a shorter list of passes. `find_passes_for_satellite_with_validity`
with `ValidityMode::Permissive` uses long-term UT1 there instead and reports it
in `Validated::degraded`.

## Precise positioning

The positioning engine is the other half of the library: feed it pseudoranges
and a precise-ephemeris (SP3) product and it returns a least-squares fix.

```rust,no_run
use sidereon::positioning::{Corrections, KlobucharCoeffs, Observation, SolveInputs, SolvePolicy};
use sidereon::{load_sp3, solve_spp, GnssSatelliteId, GnssSystem};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sp3 = load_sp3(&std::fs::read("igs_product.sp3")?)?;
    let gps = |prn| GnssSatelliteId::new(GnssSystem::Gps, prn);

    // The measurement model is part of the inputs, including the ionosphere
    // and troposphere corrections. The elevation mask is fixed at 10 degrees.
    let inputs = SolveInputs {
        observations: vec![
            Observation { satellite_id: gps(1)?, pseudorange_m: 21_000_123.4 },
            Observation { satellite_id: gps(8)?, pseudorange_m: 22_517_889.1 },
            // ...more satellites
        ],
        t_rx_j2000_s: 646_315_200.0, // 2020-06-25 00:00:00 in the SP3 time scale
        t_rx_second_of_day_s: 0.0,
        day_of_year: 177.0,
        corrections: Corrections::IONO_TROPO,
        // GPSA and GPSB of the day's navigation file. A source that holds the file
        // gives them itself; without either, the solve is refused.
        klobuchar: KlobucharCoeffs {
            alpha: [4.6566e-9, 1.4901e-8, -5.9605e-8, -1.1921e-7],
            beta: [81_920.0, 98_304.0, -65_536.0, -524_290.0],
        },
        // ...surface met, initial guess
        ..SolveInputs::default()
    };

    // The policy checks the solved state and can widen a cold start. It does
    // not change the measurement model.
    let mut policy = SolvePolicy::default();
    policy.validation.max_pdop = Some(6.0); // reject weak geometry
    policy.coarse_search_seeds = Some(16); // also start from 16 points on the Earth's surface

    // `with_geodetic = true` fills `geodetic`. With `false` it is `None` and
    // every other field is the same.
    let fix = solve_spp(&sp3, &inputs, true, policy)?;
    println!("{}", fix.position); // ItrfPositionM, ECEF metres
    if let Some(geodetic) = fix.geodetic {
        // Wgs84Geodetic: latitude and longitude in radians, height in metres
        println!(
            "{:.6} deg, {:.6} deg, {:.3} m",
            geodetic.lat_rad.to_degrees(),
            geodetic.lon_rad.to_degrees(),
            geodetic.height_m,
        );
    }
    if let Some(dop) = &fix.dop {
        println!("{} satellites, PDOP {:.1}", fix.used_sats.len(), dop.pdop);
    }
    Ok(())
}
```

RTK and PPP take typed configs and each returns its own result type. The
results share no common position, geodetic or DOP field: only SPP reports a
geodetic position, RTK reports a baseline, and PPP reports an ECEF position.

| Solver | Returns | Position |
| --- | --- | --- |
| `solve_spp` | `positioning::ReceiverSolution` | `position`: ECEF `ItrfPositionM`; `geodetic` when `with_geodetic` is `true` |
| `solve_rtk_float_with` | `rtk_filter::FloatBaselineSolution` | `baseline_m`: rover minus base, ECEF metres |
| `solve_rtk_fixed_with` | `rtk_filter::ValidatedFixedBaselineSolution` | `fixed_solution.baseline_m`: rover minus base, ECEF metres |
| `solve_ppp_float_with` | `precise_positioning::FloatSolution` | `position_m`: ECEF metres |
| `solve_ppp_fixed_with` | `precise_positioning::FixedSolution` | `position_m`: ECEF metres |

```rust
use sidereon::precise_positioning::{FixedSolution, FixedSolveConfig, FloatSolution};
use sidereon::rtk_filter::{FloatBaselineSolution, ValidatedFixedBaselineSolution};
use sidereon::{PppFixedConfig, PppFloatConfig, RtkFixedConfig, RtkFloatConfig};

/// Float and integer-fixed rover-minus-base baselines, ECEF metres. The rover
/// is at the configs' `base_ecef_m` plus the baseline.
fn rtk_baselines_m(
    float_config: RtkFloatConfig<'_>,
    fixed_config: RtkFixedConfig<'_>,
) -> sidereon::Result<([f64; 3], [f64; 3])> {
    let float: FloatBaselineSolution = sidereon::solve_rtk_float_with(float_config)?;
    let validated: ValidatedFixedBaselineSolution = sidereon::solve_rtk_fixed_with(fixed_config)?;
    Ok((float.baseline_m, validated.fixed_solution.baseline_m))
}

/// Float and integer-fixed static receiver positions, ECEF metres.
fn ppp_positions_m(
    float_config: PppFloatConfig<'_>,
    fixed_config: FixedSolveConfig,
) -> sidereon::Result<([f64; 3], [f64; 3])> {
    let (source, epochs) = (float_config.source, float_config.epochs);
    let float: FloatSolution = sidereon::solve_ppp_float_with(float_config)?;
    let float_position_m = float.position_m;
    let fixed: FixedSolution =
        sidereon::solve_ppp_fixed_with(PppFixedConfig::new(source, epochs, float, fixed_config))?;
    Ok((float_position_m, fixed.position_m))
}
```

One [`Error`] enum unifies every product-parse and solve failure, and
`solve_spp_batch` fans a fleet of epochs across a rayon pool in input order. It
matches the serial path bit for bit when the ephemeris source gives the same
answer to the same query on every thread and in any order.

## What's in the box

- **Orbits:** SGP4/TLE and OMM, numerical propagation with atmospheric drag and decay/reentry prediction, Kepler and anomaly conversions, classical and equinoctial elements, passes, look angles, ground tracks
- **Frames, time & geodesy:** TEME ↔ GCRS ↔ ITRS, GMST/GAST, geodetic ↔ ECEF, topocentric coordinates, UTC/TT/TDB/UT1, EGM96/EGM2008 geoid grids, PROJ EGM96 GTX loading with explicit fused or separately rounded interpolation, DTED terrain elevation
- **Bodies & almanac:** Sun/Moon/planet apparent places (geocentric or topocentric RA/Dec and az/el), Sun and Moon rise/set, Moon illumination, seasons, moon phases, eclipses, planetary transits, plus JPL SPK (DAF/.bsp) kernels
- **Observation geometry:** angular separation and position angle, phase/beta/parallactic angles, sub-solar and sub-observer points, terminator, satellite visual magnitude
- **Positioning:** SPP, RINEX observation to SPP assembly and solve helpers, RTK (float/fixed), PPP (float/fixed), DOP, velocity, robust fault detection and exclusion
- **Estimation and detection:** scalar alpha-beta and Kalman trackers, NIS innovation gates, EWMA/MAD/CFAR detectors, covariance-weighted `TrackFilter`, and fixed-interval RTS smoothing
- **GNSS/INS fusion:** loose and tight updates, inertial checkpoint serialization, RTS smoothing, outage velocity matching, stationary and non-holonomic pseudo-updates
- **GNSS data:** SP3, RINEX (obs/nav/clock), CRINEX encode/decode, ANTEX, broadcast ephemeris, Bias-SINEX / CODE DCB biases, IGS satellite metadata SINEX (dated SVN/PRN identities), source-agnostic ephemeris sampling
- **Protocol and simulation:** sans-I/O NTRIP requests, handshakes, sourcetables, chunked streams, and GGA formatting (live transport remains caller-owned); deterministic synthetic GNSS scenarios with media/source variants and a typed truth ledger
- **Corrections:** SBAS, RTCM SSR and Galileo HAS orbit/clock/bias correction stores
- **Space situational awareness:** conjunction/TCA screening, collision probability, CDM, covariance, relative motion (RIC/RTN/LVLH, Clohessy-Wiltshire)
- **RF:** link budget (FSPL, EIRP, C/N0, antenna gain)

The product parsers, CRINEX encoder, Sun/Moon sky helpers, look-angle,
ground-track, geodetic/topocentric, Doppler, and propagation shortcuts live at
the crate root (`load_sp3`, `encode_crinex`, `solve_spp`, `passes`, `sgp4`,
`tle`, `tca`, `relative`, `almanac`, `InertialFilter`,
`velocity_match_outage_to_state`); the full astrodynamics tree is under `sidereon::astro`. Lower-level RTK/PPP internals stay
behind the explicit `sidereon::raw` escape hatch so the ergonomic surface stays
small.

The Bias-SINEX and CODE DCB convenience path loaders treat `.gz` files as
complete RFC 1952 member series and validate every member header and trailer.
They cap local archives at 64 MiB and cumulative output at 500 MiB. Consumers
with a different I/O policy can decode bytes externally and pass them to the
existing `parse_bias_sinex*` or `parse_code_dcb*` functions.

## Other languages

sidereon is one validated engine with first-class interfaces in **Rust**,
**Python**, **C**, **Elixir**, and **WebAssembly**: same numbers everywhere.
See the live demo and docs at [sidereon.dev](https://sidereon.dev).

## How it's validated

The SGP4 propagator is a Rust port of David Vallado's reference implementation,
bit-exact to it. Frames and time are checked against Skyfield and IERS; the
positioning stack is checked against IGS products.

MIT licensed. The engine's SGP4 propagation credits David Vallado (AIAA 2006);
see the `sidereon-core` crate for full attribution.
