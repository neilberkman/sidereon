//! SGP4, passes, and state and covariance propagation.

use serde_json::{json, Value};
use sidereon_core::astro::constants::{J2_EARTH, MU_EARTH, RE_EARTH};
use sidereon_core::astro::covariance::Covariance6;
use sidereon_core::astro::error::PropagationError;
use sidereon_core::astro::passes::{
    find_exact_passes_for_satellite, find_passes, look_angle, GroundStation, LookAngleError,
    PassError, PassFinderOptions, SatellitePass, UtcInstant,
};
use sidereon_core::astro::propagator::{
    CovarianceFrame, CovariancePropagationOptions, ForceModelKind, IntegratorKind,
    LabeledCovariance6, ProcessNoise, StatePropagator,
};
use sidereon_core::astro::sgp4::{
    ElementSet, Error as Sgp4Error, JulianDate, MinutesSinceEpoch, OpsMode, Prediction, Satellite,
};

use crate::support::{all_bits, bits, number, Members, Outcome, Refusal, Values};

pub fn run(call: &str, input: &Members<'_>, options: &Members<'_>) -> Option<Outcome> {
    Some(match call {
        "sgp4.propagate" => propagate(input, options),
        "sgp4.propagate_minutes" => propagate_minutes(input, options),
        "passes.find" => passes(input, options),
        "passes.find_elements" => passes_of_elements(input, options),
        "passes.look_angle" => look(input),
        "propagation.state" => state(input, options),
        "propagation.covariance" => covariance(input, options),
        _ => return None,
    })
}

pub fn sgp4_refusal(error: Sgp4Error) -> Refusal {
    match &error {
        Sgp4Error::InvalidInput { field, .. } => Refusal::input(*field, &error),
        Sgp4Error::InvalidTle(_) => Refusal::new("parse", error),
        _ => Refusal::new("propagation", error),
    }
}

fn tle(input: &Members<'_>, options: &Members<'_>) -> Result<Satellite, Refusal> {
    let lines = input.list("tle")?;
    let line = |index: usize| lines[index].as_str().expect("a line of a TLE");
    let mode = match options.try_str("mode") {
        None => OpsMode::default(),
        Some("improved") => OpsMode::Improved,
        Some("afspc") => OpsMode::Afspc,
        Some(mode) => panic!("unknown mode {mode}"),
    };
    Satellite::from_tle_with_opsmode(line(0), line(1), mode).map_err(sgp4_refusal)
}

fn prediction(state: Prediction) -> Values {
    Values::from_iter([
        ("position_km".to_string(), all_bits(&state.position)),
        ("velocity_km_s".to_string(), all_bits(&state.velocity)),
    ])
}

fn propagate(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let time = JulianDate::from_unix_microseconds(input.unix_us("time")?);
    tle(input, options)?
        .propagate_jd(time)
        .map(prediction)
        .map_err(sgp4_refusal)
}

fn propagate_minutes(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let minutes = MinutesSinceEpoch(input.f64("minutes_since_epoch")?);
    tle(input, options)?
        .propagate(minutes)
        .map(prediction)
        .map_err(sgp4_refusal)
}

fn station(input: &Members<'_>) -> Result<GroundStation, Refusal> {
    let stated = input
        .try_object("station")
        .ok_or_else(|| Refusal::input("station", "not stated"))?;
    let station = GroundStation {
        latitude_deg: stated.f64("latitude_deg")?,
        longitude_deg: stated.f64("longitude_deg")?,
        altitude_m: stated.f64("altitude_m")?,
    };
    stated.finish();
    Ok(station)
}

fn window(input: &Members<'_>) -> Result<[UtcInstant; 2], Refusal> {
    Ok([
        UtcInstant::from_unix_microseconds(input.unix_us("start")?),
        UtcInstant::from_unix_microseconds(input.unix_us("end")?),
    ])
}

fn finder(options: &Members<'_>) -> PassFinderOptions {
    let mut finder = PassFinderOptions::default();
    if let Some(value) = options.try_f64("elevation_mask_deg") {
        finder.elevation_mask_deg = value;
    }
    if let Some(value) = options.try_f64("step_s") {
        finder.coarse_step_seconds = value;
    }
    if let Some(value) = options.try_f64("time_tolerance_s") {
        finder.time_tolerance_seconds = value;
    }
    finder
}

fn pass_refusal(error: PassError) -> Refusal {
    match &error {
        PassError::InvalidInput { field, .. } => {
            let field = match *field {
                "coarse_step_seconds" | "step_seconds" => "step_s",
                "time_tolerance_seconds" => "time_tolerance_s",
                "end_time" => "end",
                "start_time" => "start",
                other => other.strip_prefix("element.").unwrap_or(other),
            };
            Refusal::input(field, error)
        }
        PassError::Ut1OutsideCoverage(_) => Refusal::new("unsupported", error),
    }
}

fn pass_values(passes: &[SatellitePass]) -> Values {
    let times = |time: fn(&SatellitePass) -> UtcInstant| -> Value {
        passes
            .iter()
            .map(|pass| time(pass).unix_microseconds())
            .collect()
    };
    let elevations: Vec<f64> = passes.iter().map(|pass| pass.max_elevation_deg).collect();
    Values::from_iter([
        ("count".to_string(), json!(passes.len())),
        ("rise_unix_us".to_string(), times(|pass| pass.aos)),
        (
            "culmination_unix_us".to_string(),
            times(|pass| pass.culmination),
        ),
        ("set_unix_us".to_string(), times(|pass| pass.los)),
        ("max_elevation_deg".to_string(), all_bits(&elevations)),
    ])
}

fn passes(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let satellite = tle(input, options)?;
    let station = station(input)?;
    let [start, end] = window(input)?;
    let found = find_exact_passes_for_satellite(&satellite, station, start, end, finder(options))
        .map_err(pass_refusal)?;
    let found: Vec<SatellitePass> = found
        .into_iter()
        .map(|pass| pass.to_utc_pass().expect("a pass in the range of UTC"))
        .collect();
    Ok(pass_values(&found))
}

fn passes_of_elements(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let stated = input
        .try_object("elements")
        .ok_or_else(|| Refusal::input("elements", "not stated"))?;
    let elements = ElementSet {
        epoch: JulianDate::from_unix_microseconds(stated.unix_us("epoch")?),
        bstar: stated.f64("bstar")?,
        mean_motion_dot: None,
        mean_motion_double_dot: None,
        eccentricity: stated.f64("eccentricity")?,
        argument_of_perigee_deg: stated.f64("argument_of_perigee_deg")?,
        inclination_deg: stated.f64("inclination_deg")?,
        mean_anomaly_deg: stated.f64("mean_anomaly_deg")?,
        mean_motion_rev_per_day: stated.f64("mean_motion_rev_per_day")?,
        right_ascension_deg: stated.f64("right_ascension_deg")?,
        catalog_number: None,
        omm_epoch_days: None,
    };
    stated.finish();
    let station = station(input)?;
    let [start, end] = window(input)?;
    find_passes(&elements, station, start, end, finder(options))
        .map(|found| pass_values(&found))
        .map_err(pass_refusal)
}

fn look(input: &Members<'_>) -> Outcome {
    let satellite = tle(input, &Members::new("options", None))?;
    let angle = look_angle(
        satellite.elements(),
        station(input)?,
        UtcInstant::from_unix_microseconds(input.unix_us("time")?),
    )
    .map_err(|error| match error {
        LookAngleError::InvalidInput { field, reason } => Refusal::input(field, reason),
        LookAngleError::Init(error) | LookAngleError::Propagate(error) => sgp4_refusal(error),
        LookAngleError::FrameTransform(error) => Refusal::new("unsupported", error),
    })?;
    Ok(Values::from_iter([
        ("azimuth_deg".to_string(), bits(angle.azimuth_deg)),
        ("elevation_deg".to_string(), bits(angle.elevation_deg)),
        ("range_km".to_string(), bits(angle.range_km)),
    ]))
}

fn propagation_refusal(error: PropagationError) -> Refusal {
    match error {
        PropagationError::InvalidInput(text) => Refusal::new("invalid_input", text),
        PropagationError::Ut1OutsideCoverage(reason) => {
            Refusal::new("unsupported", format!("{reason:?}"))
        }
        other => Refusal::new("propagation", other),
    }
}

fn propagator(input: &Members<'_>, options: &Members<'_>) -> Result<StatePropagator, Refusal> {
    let mu = options.try_f64("mu_km3_s2").unwrap_or(MU_EARTH);
    let force = match options.try_str("force_model") {
        None | Some("two_body") => ForceModelKind::TwoBody { mu_km3_s2: mu },
        Some("two_body_j2") => ForceModelKind::TwoBodyJ2 {
            mu_km3_s2: mu,
            re_km: RE_EARTH,
            j2: J2_EARTH,
        },
        Some(model) => panic!("unknown force model {model}"),
    };
    Ok(StatePropagator::new(
        input.f64("epoch_tdb_j2000_s")?,
        input.array("position_km")?,
        input.array("velocity_km_s")?,
        force,
        IntegratorKind::Dp54,
    ))
}

fn state(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let propagator = propagator(input, options)?;
    let states = propagator
        .ephemeris(&input.numbers("times_tdb_j2000_s")?)
        .map_err(propagation_refusal)?;
    let positions: Vec<Value> = states
        .iter()
        .map(|state| all_bits(&state.position_array()))
        .collect();
    let velocities: Vec<Value> = states
        .iter()
        .map(|state| all_bits(&state.velocity_array()))
        .collect();
    Ok(Values::from_iter([
        ("positions_km".to_string(), json!(positions)),
        ("velocities_km_s".to_string(), json!(velocities)),
    ]))
}

fn frame(label: &str) -> CovarianceFrame {
    match label {
        "inertial" => CovarianceFrame::Inertial,
        "rtn" => CovarianceFrame::Rtn,
        _ => panic!("unknown covariance frame {label}"),
    }
}

fn covariance(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let propagator = propagator(input, options)?;
    let rows = input.list("covariance")?;
    let mut matrix = [[0.0; 6]; 6];
    assert_eq!(rows.len(), 6, "a covariance has six rows");
    for (row, stated) in matrix.iter_mut().zip(rows) {
        let stated = stated.as_array().expect("a row");
        assert_eq!(stated.len(), 6, "a row has six numbers");
        for (cell, value) in row.iter_mut().zip(stated) {
            *cell = number(value).expect("a number");
        }
    }
    let mut run = CovariancePropagationOptions::default();
    if let Some(noise) = options.try_object("process_noise_km2_s3") {
        run.process_noise = ProcessNoise::RtnAccelerationPsd {
            q_radial_km2_s3: noise.f64("radial")?,
            q_transverse_km2_s3: noise.f64("transverse")?,
            q_normal_km2_s3: noise.f64("normal")?,
        };
        noise.finish();
    }
    if let Some(label) = options.try_str("output_frame") {
        run.output_frame = frame(label);
    }
    let initial = LabeledCovariance6 {
        covariance: Covariance6::try_from_matrix(matrix)
            .map_err(|error| Refusal::input("covariance", format!("{error:?}")))?,
        frame: frame(input.str("covariance_frame")?),
    };
    let nodes = propagator
        .propagate_covariance(initial, &input.numbers("times_tdb_j2000_s")?, &run)
        .map_err(propagation_refusal)?;
    let last = nodes.nodes().last().expect("one time at least");
    let rows: Vec<Value> = last
        .covariance
        .as_matrix()
        .iter()
        .map(|row| all_bits(row))
        .collect();
    Ok(Values::from_iter([
        ("last_covariance".to_string(), json!(rows)),
        (
            "last_position_km".to_string(),
            all_bits(&last.state.position_array()),
        ),
    ]))
}
