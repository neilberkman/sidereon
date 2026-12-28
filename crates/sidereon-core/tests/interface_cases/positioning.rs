//! Positioning, velocity and integrity calls.

use std::collections::BTreeMap;

use serde_json::{json, Value};
use sidereon_core::ephemeris::BroadcastEphemeris;
use sidereon_core::positioning::{
    solve_spp_from_rinex_obs, solve_with_policy, spp_inputs_from_rinex_obs, AppliedIonosphere,
    Corrections, FdeError, FdeOptions, FdeSppError, FdeSppOptions, GalileoIonosphereModel,
    GalileoNequickCoeffs, KlobucharCoeffs, Observation, ReceiverSolution, RinexSppError,
    RinexSppOptions, RobustConfig, SolveInputs, SolvePolicy, SolvePolicyError, SppError,
    SurfaceMet, TroposphereModel,
};
use sidereon_core::quality::{
    chi2_inv, fde_spp, raim, validate_solution_values, QualityError, RaimInput, RaimOptions,
    RaimResult, RaimWeights, SolutionValidationError, SolutionValidationOptions, SolutionValues,
};
use sidereon_core::rinex::observations::ObservationFile;
use sidereon_core::static_positioning::{
    solve_static, StaticEpoch, StaticSolveError, StaticSolveOptions,
};
use sidereon_core::velocity::{
    self, VelocityError, VelocityObservable, VelocityObservation, VelocitySolveOptions,
};

use crate::support::{all_bits, bits, maybe_bits, satellite, Members, Outcome, Refusal, Values};

pub fn run(call: &str, input: &Members<'_>, options: &Members<'_>) -> Option<Outcome> {
    Some(match call {
        "spp.solve_rinex" => solve_rinex(input, options),
        "spp.solve_rows" => solve_rows(input, options),
        "static.solve" => solve_static_rows(input, options),
        "spp.solve_assembled" => solve_assembled(input, options),
        "velocity.solve_doppler" => solve_doppler(input, options),
        "velocity.doppler_to_range_rate" => doppler_to_range_rate(input),
        "raim.check" => raim_check(input, options),
        "raim.chi2_inv" => chi2(input),
        "quality.check_solution" => check_solution(input, options),
        "fde.solve_rows" => fde_rows(input, options),
        _ => return None,
    })
}

pub fn navigation(input: &Members<'_>) -> Result<BroadcastEphemeris, Refusal> {
    BroadcastEphemeris::from_nav(&input.text("navigation")?)
        .map_err(|error| Refusal::new("parse", error))
}

fn observations(input: &Members<'_>) -> Result<ObservationFile, Refusal> {
    ObservationFile::parse(&input.text("observations")?)
        .map_err(|error| Refusal::new("parse", error))
}

fn corrections(options: &Members<'_>) -> Corrections {
    let mut corrections = Corrections::default();
    if let Some(on) = options.try_bool("ionosphere") {
        corrections.ionosphere = on;
    }
    if let Some(on) = options.try_bool("troposphere") {
        corrections.troposphere = on;
    }
    corrections
}

/// The model of `galileo_ionosphere`, which leaves the choice to the product when absent.
fn galileo_ionosphere(options: &Members<'_>) -> GalileoIonosphereModel {
    match options.try_str("galileo_ionosphere") {
        None => GalileoIonosphereModel::default(),
        Some("gps_klobuchar") => GalileoIonosphereModel::GpsKlobuchar,
        Some("nequick_g") => GalileoIonosphereModel::NequickG,
        Some(model) => panic!("unknown Galileo ionosphere model {model}"),
    }
}

fn robust(options: &Members<'_>) -> Result<Option<RobustConfig>, Refusal> {
    let Some(stated) = options.try_object("robust") else {
        return Ok(None);
    };
    let mut robust = RobustConfig::default();
    if let Some(value) = stated.try_f64("huber_k") {
        robust.huber_k = value;
    }
    if let Some(value) = stated.try_f64("scale_floor_m") {
        robust.scale_floor_m = value;
    }
    if let Some(value) = stated.try_usize("max_outer") {
        robust.max_outer = value;
    }
    if let Some(value) = stated.try_f64("outer_tol_m") {
        robust.outer_tol_m = value;
    }
    stated.finish();
    Ok(Some(robust))
}

fn weather(options: &Members<'_>) -> Result<Option<SurfaceMet>, Refusal> {
    let Some(stated) = options.try_object("weather") else {
        return Ok(None);
    };
    let met = SurfaceMet {
        pressure_hpa: stated.f64("pressure_hpa")?,
        temperature_k: stated.f64("temperature_k")?,
        relative_humidity: stated.f64("relative_humidity")?,
    };
    stated.finish();
    Ok(Some(met))
}

fn troposphere_model(options: &Members<'_>) -> Option<TroposphereModel> {
    options
        .try_str("troposphere_model")
        .map(|label| match label {
            "rtklib" => TroposphereModel::Rtklib,
            "saastamoinen_niell" => TroposphereModel::SaastamoinenNiell,
            _ => panic!("unknown troposphere model {label}"),
        })
}

fn klobuchar(options: &Members<'_>, name: &str) -> Result<Option<KlobucharCoeffs>, Refusal> {
    let Some(stated) = options.try_object(name) else {
        return Ok(None);
    };
    let coefficients = KlobucharCoeffs {
        alpha: stated.array("alpha")?,
        beta: stated.array("beta")?,
    };
    stated.finish();
    Ok(Some(coefficients))
}

fn policy(options: &Members<'_>) -> SolvePolicy {
    let mut validation = SolutionValidationOptions::default();
    if let Some(limit) = options.try_f64("max_pdop") {
        validation.max_pdop = Some(limit);
    }
    if let Some(limit) = options.try_f64("max_gdop") {
        validation.max_gdop = Some(limit);
    }
    SolvePolicy {
        validation,
        ..SolvePolicy::default()
    }
}

fn rinex_options(
    file: &ObservationFile,
    options: &Members<'_>,
) -> Result<RinexSppOptions, Refusal> {
    let mut rinex = RinexSppOptions::default_for(file).map_err(rinex_refusal)?;
    rinex.corrections = corrections(options);
    rinex.robust = robust(options)?;
    if let Some(met) = weather(options)? {
        rinex.met = met;
    }
    if let Some(model) = troposphere_model(options) {
        rinex.troposphere_model = model;
    }
    rinex.galileo_ionosphere = galileo_ionosphere(options);
    if let Some(position) = options.try_array::<3>("initial_position_m") {
        rinex.initial_guess = Some([position[0], position[1], position[2], 0.0]);
    }
    if let Some(list) = options.try_list("satellites") {
        let mut wanted = std::collections::BTreeSet::new();
        for token in list {
            wanted.insert(satellite(token.as_str().expect("a satellite"))?);
        }
        rinex.satellites = Some(wanted);
    }
    Ok(rinex)
}

fn solve_rinex(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let file = observations(input)?;
    let store = navigation(input)?;
    let index = input.i64("epoch_index")? as usize;
    let rinex = rinex_options(&file, options)?;
    let rows = solve_spp_from_rinex_obs(&store, &file, &rinex, true, policy(options))
        .map_err(rinex_refusal)?;
    let row = rows
        .into_iter()
        .find(|row| row.epoch_index == index)
        .ok_or_else(|| Refusal::new("not_found", format!("no solution at epoch {index}")))?;
    row.solution.map(solution).map_err(policy_refusal)
}

fn solve_assembled(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let file = observations(input)?;
    let store = navigation(input)?;
    let index = input.i64("epoch_index")? as usize;
    let rinex = rinex_options(&file, options)?;
    let rows = spp_inputs_from_rinex_obs(&file, &store, &rinex).map_err(rinex_refusal)?;
    let row = rows
        .iter()
        .find(|row| row.epoch_index == index)
        .ok_or_else(|| Refusal::new("not_found", format!("no inputs at epoch {index}")))?;
    solve_with_policy(&store, &row.inputs, true, policy(options))
        .map(solution)
        .map_err(policy_refusal)
}

fn row_inputs(input: &Members<'_>, options: &Members<'_>) -> Result<SolveInputs, Refusal> {
    let time = input.instant("time")?;
    let calendar = time
        .to_calendar()
        .map_err(|error| Refusal::input("time", error))?;
    let second_of_day =
        f64::from(calendar.hour) * 3600.0 + f64::from(calendar.minute) * 60.0 + calendar.second;
    let mut inputs = SolveInputs {
        t_rx_j2000_s: time
            .to_j2000_seconds()
            .map_err(|error| Refusal::input("time", error))?,
        t_rx_second_of_day_s: second_of_day,
        day_of_year: time
            .to_day_of_year()
            .map_err(|error| Refusal::input("time", error))?
            .1,
        corrections: corrections(options),
        robust: robust(options)?,
        ..SolveInputs::default()
    };
    for row in input.list("observations")? {
        let row = Members::new("observations", row.as_object());
        inputs.observations.push(Observation {
            satellite_id: row.satellite("satellite")?,
            pseudorange_m: row.f64("pseudorange_m")?,
        });
        row.finish();
    }
    if let Some(position) = options.try_array::<3>("initial_position_m") {
        inputs.initial_guess = [position[0], position[1], position[2], 0.0];
    }
    if let Some(met) = weather(options)? {
        inputs.met = met;
    }
    if let Some(model) = troposphere_model(options) {
        inputs.troposphere_model = model;
    }
    if let Some(set) = klobuchar(options, "klobuchar")? {
        inputs.klobuchar = set;
    }
    inputs.beidou_klobuchar = klobuchar(options, "beidou_klobuchar")?;
    if let Some([ai0, ai1, ai2]) = options.try_array::<3>("galileo_nequick") {
        inputs.galileo_nequick = Some(GalileoNequickCoeffs { ai0, ai1, ai2 });
    }
    if galileo_ionosphere(options) == GalileoIonosphereModel::GpsKlobuchar {
        inputs.galileo_nequick = Some(GalileoNequickCoeffs::USE_GPS_KLOBUCHAR);
    }
    if let Some(channels) = options.try_list("glonass_channels") {
        for channel in channels {
            let channel = Members::new("glonass_channels", channel.as_object());
            inputs
                .glonass_channels
                .insert(channel.i64("slot")? as u8, channel.i64("channel")? as i8);
            channel.finish();
        }
    }
    Ok(inputs)
}

fn solve_rows(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let store = navigation(input)?;
    let inputs = row_inputs(input, options)?;
    solve_with_policy(&store, &inputs, true, policy(options))
        .map(solution)
        .map_err(policy_refusal)
}

fn static_refusal(error: StaticSolveError) -> Refusal {
    match error {
        StaticSolveError::EmptyEpochs => Refusal::input("epochs", error),
        StaticSolveError::InvalidInput { field, .. } => Refusal::input(field, error),
        StaticSolveError::EpochInput { source, .. } => spp_refusal(source),
        StaticSolveError::DuplicateObservation { .. } => Refusal::input("observations", error),
        StaticSolveError::Ut1OutsideCoverage(_) => Refusal::new("unsupported", error),
        _ => Refusal::new("no_solution", error),
    }
}

fn solve_static_rows(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let store = navigation(input)?;
    let mut epochs = Vec::new();
    for epoch in input.list("epochs")? {
        let epoch = Members::new("epochs", epoch.as_object());
        epochs.push(StaticEpoch::from_solve_inputs(row_inputs(&epoch, options)?));
        epoch.finish();
    }
    let mut solve = StaticSolveOptions::default();
    if let Some(position) = options.try_array("initial_position_m") {
        solve.initial_position_m = position;
    }
    solve.robust = robust(options)?;
    if let Some(model) = troposphere_model(options) {
        solve.troposphere_model = model;
    }
    let solved = solve_static(&store, &epochs, solve).map_err(static_refusal)?;
    let clocks: Vec<f64> = solved.per_epoch_clock.iter().map(|c| c.clock_s).collect();
    let used: Vec<Value> = solved.used_sats.iter().map(|list| tokens(list)).collect();
    Ok(Values::from_iter([
        (
            "position_m".to_string(),
            all_bits(&solved.position.as_array()),
        ),
        ("clocks_s".to_string(), all_bits(&clocks)),
        ("used_satellites".to_string(), json!(used)),
    ]))
}

fn fde_rows(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let store = navigation(input)?;
    let inputs = row_inputs(input, options)?;
    let mut fde = FdeOptions::default();
    if let Some(p_fa) = options.try_f64("p_fa") {
        fde.raim.p_fa = p_fa;
    }
    if let Some(count) = options.try_usize("max_exclusions") {
        fde.max_exclusions = count;
    }
    if let Some(rms) = options.try_f64("max_exclusion_rms_m") {
        fde.max_exclusion_rms_m = rms;
    }
    let result = fde_spp(
        &store,
        &inputs,
        true,
        &FdeSppOptions::new(fde, policy(options).validation),
    )
    .map_err(|error| match error {
        FdeError::FaultUnresolved(_) => Refusal::new("no_solution", "the fault stays"),
        FdeError::Solve(FdeSppError::Spp(error)) => spp_refusal(error),
        FdeError::Solve(FdeSppError::Validation(error)) => validation_refusal(error),
        FdeError::Raim(error) => quality_refusal(&error),
    })?;
    let mut values = solution(result.solution);
    values.insert("excluded_satellites".into(), json!(result.excluded));
    values.insert("fault_detected".into(), json!(result.raim.fault_detected));
    Ok(values)
}

fn tokens<T: ToString>(satellites: &[T]) -> Value {
    satellites.iter().map(ToString::to_string).collect()
}

fn solution(solved: ReceiverSolution) -> Values {
    let mut values = Values::new();
    let mut put = |name: &str, value: Value| values.insert(name.to_string(), value);
    put("position_m", all_bits(&solved.position.as_array()));
    put("clock_s", bits(solved.rx_clock_s));
    let geodetic = solved.geodetic.expect("the geodetic position is asked for");
    put(
        "latitude_longitude_rad",
        all_bits(&[geodetic.lat_rad, geodetic.lon_rad]),
    );
    put("height_m", bits(geodetic.height_m));
    put("used_satellites", tokens(&solved.used_sats));
    let rejected: Vec<_> = solved
        .rejected_sats
        .iter()
        .map(|row| row.satellite_id)
        .collect();
    put("rejected_satellites", tokens(&rejected));
    put("residuals_m", all_bits(&solved.residuals_m));
    put("residual_rms_m", bits(solved.residual_rms_m()));
    let dop = solved.dop.as_ref();
    put("gdop", maybe_bits(dop.map(|dop| dop.gdop)));
    put("pdop", maybe_bits(dop.map(|dop| dop.pdop)));
    put("converged", json!(solved.metadata.converged));
    put(
        "ionosphere_applied",
        json!(solved.metadata.ionosphere_applied),
    );
    put(
        "troposphere_applied",
        json!(solved.metadata.troposphere_applied),
    );
    put("redundancy", json!(solved.metadata.redundancy));
    let models: serde_json::Map<String, Value> = solved
        .ionosphere_models
        .iter()
        .map(|&(system, model)| (system.letter().to_string(), json!(ionosphere_name(model))))
        .collect();
    put("ionosphere_models", json!(models));
    values
}

fn ionosphere_name(model: AppliedIonosphere) -> &'static str {
    match model {
        AppliedIonosphere::GpsKlobuchar => "gps_klobuchar",
        AppliedIonosphere::BeidouKlobuchar => "beidou_klobuchar",
        AppliedIonosphere::NequickG => "nequick_g",
        AppliedIonosphere::QzssWideAreaKlobuchar => "qzss_wide_area_klobuchar",
        AppliedIonosphere::QzssJapanAreaKlobuchar => "qzss_japan_area_klobuchar",
        AppliedIonosphere::NavicKlobuchar => "navic_klobuchar",
        AppliedIonosphere::SbasGrid => "sbas_grid",
        _ => panic!("no name for {model:?}"),
    }
}

fn rinex_refusal(error: RinexSppError) -> Refusal {
    match &error {
        RinexSppError::Observation(_) => Refusal::new("invalid_input", error),
        RinexSppError::MissingApproxPosition => Refusal::input("initial_position_m", error),
        RinexSppError::MissingGalileoNequickCoefficients { .. } => {
            Refusal::input("galileo_ionosphere", error)
        }
        _ => Refusal::new("invalid_input", error),
    }
}

fn spp_refusal(error: SppError) -> Refusal {
    match &error {
        SppError::InvalidInput { field, .. } => Refusal::input(*field, &error),
        SppError::DuplicateObservation { .. } => Refusal::input("observations", error),
        SppError::Ut1OutsideCoverage(_) => Refusal::new("unsupported", error),
        _ => Refusal::new("no_solution", error),
    }
}

fn validation_refusal(error: SolutionValidationError) -> Refusal {
    match &error {
        SolutionValidationError::InvalidOptions { field, .. } => Refusal::input(*field, error),
        _ => Refusal::new("no_solution", error),
    }
}

fn policy_refusal(error: SolvePolicyError) -> Refusal {
    match error {
        SolvePolicyError::Solve(error) => spp_refusal(error),
        SolvePolicyError::Validation(error) => validation_refusal(error),
        SolvePolicyError::NoCoarseSolution => Refusal::new("no_solution", "no coarse solution"),
    }
}

fn velocity_refusal(error: VelocityError) -> Refusal {
    match &error {
        VelocityError::InvalidCarrier { .. } => Refusal::input("carrier_hz", error),
        VelocityError::InvalidInput { field, .. } => Refusal::input(*field, error),
        VelocityError::NoObservations
        | VelocityError::DuplicateObservation { .. }
        | VelocityError::InvalidObservation { .. } => Refusal::input("observations", error),
        VelocityError::InvalidReceiverState => Refusal::input("receiver_position_m", error),
        VelocityError::TooFewSatellites { .. } | VelocityError::SingularGeometry => {
            Refusal::new("no_solution", error)
        }
    }
}

fn solve_doppler(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let store = navigation(input)?;
    let time = input
        .instant("time")?
        .to_j2000_seconds()
        .map_err(|error| Refusal::input("time", error))?;
    let mut rows = Vec::new();
    for row in input.list("observations")? {
        let row = Members::new("observations", row.as_object());
        rows.push(VelocityObservation {
            satellite_id: row.satellite("satellite")?,
            value: row.f64("doppler_hz")?,
            carrier_hz: row.f64("carrier_hz")?,
            sat_clock_drift_s_s: row.try_f64("satellite_clock_drift_s_s").unwrap_or(0.0),
        });
        row.finish();
    }
    let mut solve = VelocitySolveOptions::default().with_observable(VelocityObservable::Doppler);
    if let Some(on) = options.try_bool("light_time") {
        solve.light_time = on;
    }
    if let Some(on) = options.try_bool("sagnac") {
        solve.sagnac = on;
    }
    let solved = velocity::solve(
        &store,
        &rows,
        input.array("receiver_position_m")?,
        time,
        solve,
    )
    .map_err(velocity_refusal)?;
    let residuals: Vec<f64> = solved.residuals_m_s.iter().map(|row| row.1).collect();
    Ok(Values::from_iter([
        ("velocity_m_s".to_string(), all_bits(&solved.velocity_m_s)),
        ("speed_m_s".to_string(), bits(solved.speed_m_s)),
        ("clock_drift_s_s".to_string(), bits(solved.clock_drift_s_s)),
        ("used_satellites".to_string(), tokens(&solved.used_sats)),
        ("residuals_m_s".to_string(), all_bits(&residuals)),
    ]))
}

fn doppler_to_range_rate(input: &Members<'_>) -> Outcome {
    let rate = velocity::doppler_to_range_rate(input.f64("doppler_hz")?, input.f64("carrier_hz")?)
        .map_err(velocity_refusal)?;
    Ok(Values::from_iter([(
        "range_rate_m_s".to_string(),
        bits(rate),
    )]))
}

fn quality_refusal(error: &QualityError) -> Refusal {
    let field = match error {
        QualityError::InvalidProbability => "p_fa",
        QualityError::InvalidResiduals => "residuals_m",
        QualityError::MissingVariances | QualityError::InvalidVariance => "variances_m2",
        QualityError::InvalidWeight => "weights",
        QualityError::InvalidSystemCount => "system_count",
        QualityError::InvalidDof => "degrees_of_freedom",
        QualityError::SingularGeometry => return Refusal::new("no_solution", error),
        _ => return Refusal::new("invalid_input", error),
    };
    Refusal::input(field, error)
}

fn raim_check(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let satellites = input.list("satellites")?;
    let test = RaimInput {
        used_sats: satellites
            .iter()
            .map(|token| token.as_str().expect("a satellite").to_string())
            .collect(),
        residuals_m: input.numbers("residuals_m")?,
        variances_m2: input.try_numbers("variances_m2"),
    };
    let mut raim_options = RaimOptions::default();
    if let Some(p_fa) = options.try_f64("p_fa") {
        raim_options.p_fa = p_fa;
    }
    if let Some(count) = options.try_i64("system_count") {
        raim_options.n_systems = Some(count as isize);
    }
    if let Some(weights) = options.try_str("weights") {
        raim_options.weights = match weights {
            "solution" => RaimWeights::Solution,
            "unit" => RaimWeights::Unit,
            _ => panic!("unknown weights {weights}"),
        };
    }
    if let Some(weights) = options.try_object("satellite_weights") {
        let list = options.get("satellite_weights").and_then(Value::as_object);
        let mut by_satellite = BTreeMap::new();
        for token in list.into_iter().flat_map(serde_json::Map::keys) {
            by_satellite.insert(token.clone(), weights.f64(token)?);
        }
        raim_options.weights = RaimWeights::BySatellite(by_satellite);
    }
    raim(&test, &raim_options)
        .map(|result| raim_values(&result))
        .map_err(|error| quality_refusal(&error))
}

fn check_solution(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let residuals = input.numbers("residuals_m")?;
    let values = SolutionValues::new(
        input.array("position_m")?,
        &residuals,
        input.try_f64("pdop"),
    )
    .with_single_clock_gdop(input.try_f64("gdop"));
    validate_solution_values(&values, policy(options).validation).map_err(validation_refusal)?;
    Ok(Values::from_iter([("accepted".to_string(), json!(true))]))
}

fn raim_values(result: &RaimResult) -> Values {
    Values::from_iter([
        ("fault_detected".to_string(), json!(result.fault_detected)),
        ("test_statistic".to_string(), bits(result.test_statistic)),
        ("threshold".to_string(), maybe_bits(result.threshold)),
        ("degrees_of_freedom".to_string(), json!(result.dof)),
        ("testable".to_string(), json!(result.testable)),
        ("worst_satellite".to_string(), json!(result.worst_sat)),
    ])
}

fn chi2(input: &Members<'_>) -> Outcome {
    let dof = input.i64("degrees_of_freedom")? as usize;
    let quantile = chi2_inv(input.f64("probability")?, dof).map_err(|error| match error {
        QualityError::InvalidProbability => Refusal::input("probability", error),
        other => quality_refusal(&other),
    })?;
    Ok(Values::from_iter([(
        "quantile".to_string(),
        bits(quantile),
    )]))
}
