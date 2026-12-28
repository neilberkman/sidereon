//! Precise and broadcast products, biases and the ionosphere.

use std::collections::BTreeSet;

use serde_json::{json, Value};
use sidereon_core::astro::time::{Instant, TimeScale};
use sidereon_core::atmosphere::{
    ionosphere_delay, klobuchar_native, GalileoNequickCoeffs, IonoModel, KlobucharParams,
};
use sidereon_core::bias::{BiasError, BiasLookup, BiasSet, CodeDcbOptions};
use sidereon_core::constants::DEG_TO_RAD;
use sidereon_core::ephemeris::{
    merge, MergeCombine, MergeOptions, MergePrecedenceScope, OutlierRejectOptions, Sp3, Sp3State,
};
use sidereon_core::positioning::EphemerisSource;
use sidereon_core::{Error, GnssSatelliteId, GnssSystem, Wgs84Geodetic};

use crate::positioning::navigation;
use crate::support::{
    all_bits, bits, file_bytes, maybe_bits, time_scale, Civil, Members, Outcome, Refusal, Values,
};

pub fn run(call: &str, input: &Members<'_>, options: &Members<'_>) -> Option<Outcome> {
    Some(match call {
        "sp3.read" => sp3_read(input),
        "sp3.position" => sp3_position(input),
        "sp3.merge" => sp3_merge(input, options),
        "broadcast.read" => broadcast_read(input),
        "broadcast.position" => broadcast_position(input),
        "bias.code_osb" => code_osb(input, options),
        "bias.code_dcb" => code_dcb(input, options),
        "bias.phase_osb" => phase_osb(input, options),
        "ionosphere.klobuchar_delay" => klobuchar_delay(input),
        "ionosphere.galileo_nequick_delay" => nequick_delay(input),
        _ => return None,
    })
}

pub fn engine_refusal(error: Error) -> Refusal {
    match &error {
        Error::Parse(_) => Refusal::new("parse", error),
        Error::UnknownSatellite(_) => Refusal::new("not_found", error),
        Error::EpochOutOfRange => Refusal::new("not_found", error),
        _ => Refusal::new("invalid_input", error),
    }
}

fn sp3(bytes: &[u8]) -> Result<Sp3, Refusal> {
    Sp3::parse(bytes).map_err(engine_refusal)
}

fn state_values(state: &Sp3State) -> Values {
    Values::from_iter([
        (
            "position_m".to_string(),
            all_bits(&state.position.as_array()),
        ),
        ("clock_s".to_string(), maybe_bits(state.clock_s)),
    ])
}

fn sp3_read(input: &Members<'_>) -> Outcome {
    let product = sp3(&input.file("product")?)?;
    let header = &product.header;
    Ok(Values::from_iter([
        ("epoch_count".to_string(), json!(product.epoch_count())),
        ("satellites".to_string(), satellites_with_states(&product)),
        ("time_scale".to_string(), json!(header.time_scale.abbrev())),
        (
            "coordinate_system".to_string(),
            json!(header.coordinate_system),
        ),
        ("agency".to_string(), json!(header.agency)),
        (
            "epoch_interval_s".to_string(),
            bits(header.epoch_interval_s),
        ),
        (
            "skipped_records".to_string(),
            json!(product.skipped_records),
        ),
    ]))
}

fn satellites_with_states(product: &Sp3) -> Value {
    let mut satellites: BTreeSet<GnssSatelliteId> = BTreeSet::new();
    for index in 0..product.epoch_count() {
        satellites.extend(product.states_at(index).expect("an epoch").keys());
    }
    satellites.iter().map(ToString::to_string).collect()
}

fn sp3_position(input: &Members<'_>) -> Outcome {
    let product = sp3(&input.file("product")?)?;
    let state = product
        .position(input.satellite("satellite")?, input.instant("time")?)
        .map_err(engine_refusal)?;
    Ok(state_values(&state))
}

fn merge_options(options: &Members<'_>) -> Result<MergeOptions, Refusal> {
    let mut merge = MergeOptions::default();
    if let Some(value) = options.try_f64("position_tolerance_m") {
        merge.position_tolerance_m = value;
    }
    if let Some(value) = options.try_f64("clock_tolerance_s") {
        merge.clock_tolerance_s = value;
    }
    if let Some(value) = options.try_usize("min_agree") {
        merge.min_agree = value;
    }
    if let Some(value) = options.try_usize("clock_min_common") {
        merge.clock_min_common = value;
    }
    if let Some(mode) = options.try_str("combine") {
        merge.combine = match mode {
            "mean" => MergeCombine::Mean,
            "median" => MergeCombine::Median,
            "precedence" => MergeCombine::Precedence,
            _ => panic!("unknown combine mode {mode}"),
        };
    }
    if let Some(scope) = options.try_str("precedence_scope") {
        merge.precedence_scope = match scope {
            "cell" => MergePrecedenceScope::Cell,
            "satellite_arc" => MergePrecedenceScope::SatelliteArc,
            _ => panic!("unknown precedence scope {scope}"),
        };
    }
    if let Some(stated) = options.try_object("outlier_reject") {
        merge.outlier_reject = Some(OutlierRejectOptions::new(
            stated.f64("position_tolerance_m")?,
            stated.f64("clock_tolerance_s")?,
        ));
        stated.finish();
    }
    merge.target_epoch_interval_s = options.try_f64("target_epoch_interval_s");
    if let Some(list) = options.try_list("systems") {
        let mut systems = BTreeSet::new();
        for letter in list {
            let letter = letter.as_str().expect("a system letter");
            let system = letter.chars().next().and_then(GnssSystem::from_letter);
            systems.insert(system.expect("a known system letter"));
        }
        merge.systems = Some(systems);
    }
    Ok(merge)
}

fn sp3_merge(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let mut products = Vec::new();
    for product in input.list("products")? {
        products.push(sp3(&file_bytes(product)?)?);
    }
    let options = merge_options(options)?;
    let (joined, report) = merge(&products, &options).map_err(|error| {
        let text = error.to_string();
        let mut refusal = Refusal::new("invalid_input", error);
        refusal.field = MERGE_FIELDS
            .iter()
            .find(|(words, _)| text.contains(words))
            .map(|(_, field)| (*field).to_string());
        refusal
    })?;
    let mut values = Values::from_iter([
        ("epoch_count".to_string(), json!(joined.epoch_count())),
        ("satellites".to_string(), satellites_with_states(&joined)),
        (
            "single_source_count".to_string(),
            json!(report.single_source.len()),
        ),
        (
            "quarantined_count".to_string(),
            json!(report.quarantined.len()),
        ),
        (
            "position_outlier_count".to_string(),
            json!(report.position_outliers.len()),
        ),
        (
            "clock_outlier_count".to_string(),
            json!(report.clock_outliers.len()),
        ),
    ]);
    if let Some(sample) = input.try_object("sample") {
        let index = sample.i64("epoch_index")? as usize;
        let state = joined
            .state(sample.satellite("satellite")?, index)
            .map_err(engine_refusal)?;
        values.extend(state_values(&state));
        sample.finish();
    }
    Ok(values)
}

/// The member a merge refusal names, by the words of its text.
const MERGE_FIELDS: &[(&str, &str)] = &[
    ("systems filter", "systems"),
    ("precedence", "precedence_scope"),
    ("outlier", "outlier_reject"),
    ("minimum agreement", "min_agree"),
    ("minimum common clock", "clock_min_common"),
    ("position tolerance", "position_tolerance_m"),
    ("clock tolerance", "clock_tolerance_s"),
    ("target_epoch_interval_s", "target_epoch_interval_s"),
];

fn broadcast_read(input: &Members<'_>) -> Outcome {
    let store = navigation(input)?;
    let header = store.header().expect("a store read from a file");
    let iono = store.iono_corrections();
    let set = |set: Option<sidereon_core::ephemeris::KlobucharAlphaBeta>| match set {
        Some(set) => json!({"alpha": all_bits(&set.alpha), "beta": all_bits(&set.beta)}),
        None => Value::Null,
    };
    Ok(Values::from_iter([
        ("record_count".to_string(), json!(store.records().len())),
        (
            "glonass_record_count".to_string(),
            json!(store.glonass_records().len()),
        ),
        (
            "leap_seconds".to_string(),
            header
                .leap_seconds
                .as_ref()
                .map_or(Value::Null, |leap| json!(leap.current)),
        ),
        ("gps_klobuchar".to_string(), set(iono.gps)),
        ("beidou_klobuchar".to_string(), set(iono.beidou)),
        (
            "galileo_nequick".to_string(),
            iono.galileo
                .map_or(Value::Null, |set| all_bits(&[set.ai0, set.ai1, set.ai2])),
        ),
        (
            "glonass_channels".to_string(),
            store
                .glonass_frequency_channels()
                .iter()
                .map(|(slot, channel)| json!({"slot": slot, "channel": channel}))
                .collect(),
        ),
    ]))
}

fn broadcast_position(input: &Members<'_>) -> Outcome {
    let store = navigation(input)?;
    let satellite = input.satellite("satellite")?;
    let time = input
        .instant("time")?
        .to_j2000_seconds()
        .map_err(|error| Refusal::input("time", error))?;
    let (position, clock) = store
        .position_clock_at_j2000_s(satellite, time)
        .ok_or_else(|| Refusal::new("not_found", format!("no record for {satellite}")))?;
    Ok(Values::from_iter([
        ("position_m".to_string(), all_bits(&position)),
        ("clock_s".to_string(), bits(clock)),
    ]))
}

fn bias_refusal(error: BiasError) -> Refusal {
    match &error {
        BiasError::InvalidInput { field, .. } => Refusal::input(*field, &error),
        BiasError::MissingDcbMetadata => Refusal::input("pair", error),
        BiasError::UnsupportedTimeSystem { .. } => Refusal::input("time_scale", error),
        BiasError::UnknownObservable { .. } => Refusal::new("invalid_input", error),
        _ => Refusal::new("parse", error),
    }
}

/// The query time on the stated scale, or on that of the product.
fn bias_time(
    set: &BiasSet,
    input: &Members<'_>,
    options: &Members<'_>,
) -> Result<Instant, Refusal> {
    let time = input
        .try_object("time")
        .ok_or_else(|| Refusal::input("time", "not stated"))?;
    let civil = Civil::read(&time)?;
    time.finish();
    let scale: TimeScale = match options.try_str("time_scale") {
        Some(label) => time_scale(label),
        None => set
            .time_scale()
            .ok_or_else(|| Refusal::input("time_scale", "the product states no scale"))?,
    };
    Instant::from_calendar(
        scale,
        civil.year,
        civil.month,
        civil.day,
        civil.hour,
        civil.minute,
        civil.second,
    )
    .map_err(|error| Refusal::input("time", error))
}

fn lookup(name: &str, found: BiasLookup) -> Outcome {
    match found {
        BiasLookup::Available { value, .. } => {
            Ok(Values::from_iter([(name.to_string(), bits(value))]))
        }
        BiasLookup::Absent => Err(Refusal::new("not_found", "no bias at this time")),
        BiasLookup::UnsupportedScale { .. } => Err(Refusal::input(
            "time_scale",
            "another scale than the product's",
        )),
        other => Err(Refusal::new("no_solution", format!("{other:?}"))),
    }
}

fn code_osb(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let set = BiasSet::parse_bias_sinex(&input.file("product")?)
        .map_err(bias_refusal)?
        .value;
    let time = bias_time(&set, input, options)?;
    lookup(
        "bias_s",
        set.code_osb_seconds(
            input.satellite("satellite")?,
            input.str("observable")?,
            time,
        ),
    )
}

fn phase_osb(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let set = BiasSet::parse_bias_sinex(&input.file("product")?)
        .map_err(bias_refusal)?
        .value;
    let time = bias_time(&set, input, options)?;
    lookup(
        "bias_cycles",
        set.phase_osb_cycles(
            input.satellite("satellite")?,
            input.str("observable")?,
            time,
            input.try_f64("carrier_hz"),
        ),
    )
}

fn code_dcb(input: &Members<'_>, options: &Members<'_>) -> Outcome {
    let bytes = input.file("product")?;
    let two = |name: &str| -> Result<(String, String), Refusal> {
        let [first, second] = &input.list(name)?[..] else {
            panic!("{name} has two entries");
        };
        let text = |value: &Value| value.as_str().expect("an observable").to_string();
        Ok((text(first), text(second)))
    };
    let read = CodeDcbOptions::new(
        two("pair")?,
        input.i64("year")? as i32,
        u8::try_from(input.i64("month")?).map_err(|error| Refusal::input("month", error))?,
        TimeScale::Gpst,
    );
    let set = BiasSet::parse_code_dcb(&bytes, Some(read))
        .map_err(bias_refusal)?
        .value;
    let time = bias_time(&set, input, options)?;
    let records = set.records().len();
    let (first, second) = two("observables")?;
    let mut values = lookup(
        "bias_s",
        set.code_dsb_seconds(input.satellite("satellite")?, &first, &second, time),
    )?;
    values.insert("record_count".into(), json!(records));
    Ok(values)
}

fn klobuchar_delay(input: &Members<'_>) -> Outcome {
    let set = KlobucharParams {
        alpha: input.array("alpha")?,
        beta: input.array("beta")?,
    };
    klobuchar_native(
        &set,
        input.f64("latitude_deg")?,
        input.f64("longitude_deg")?,
        input.f64("azimuth_deg")?,
        input.f64("elevation_deg")?,
        input.f64("gps_seconds")?,
        input.f64("frequency_hz")?,
    )
    .map(|delay| Values::from_iter([("delay_m".to_string(), bits(delay))]))
    .map_err(engine_refusal)
}

fn nequick_delay(input: &Members<'_>) -> Outcome {
    let [ai0, ai1, ai2] = input.array("coefficients")?;
    let receiver = Wgs84Geodetic::new(
        input.f64("latitude_deg")? * DEG_TO_RAD,
        input.f64("longitude_deg")? * DEG_TO_RAD,
        0.0,
    )
    .map_err(|error| Refusal::new("invalid_input", format!("{error:?}")))?;
    ionosphere_delay(
        receiver,
        input.f64("elevation_deg")? * DEG_TO_RAD,
        input.f64("azimuth_deg")? * DEG_TO_RAD,
        input.instant("time")?,
        input.f64("frequency_hz")?,
        &IonoModel::GalileoNequickG(GalileoNequickCoeffs { ai0, ai1, ai2 }),
    )
    .map(|delay| Values::from_iter([("delay_m".to_string(), bits(delay))]))
    .map_err(engine_refusal)
}
