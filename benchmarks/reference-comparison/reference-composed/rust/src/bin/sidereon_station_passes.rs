//! Sidereon Rust Chain 1: Station and passes (public API only).
//!
//! 1. RINEX obs + nav -> receiver ECEF via `positioning::solve_rtklib`
//! 2. ECEF -> geodetic (lon, lat, alt) via `geodetic_from_ecef_proj`
//! 3. Geodetic (lon, lat) -> DTED bilinear terrain height via `DtedTerrain::height_m`
//! 4. TLE passes + look angles via `find_passes_for_satellite` + `look_angle_arc`
//! 5. Troposphere + IONEX delays via `Met::standard`, `tropo_zenith`, `tropo_mapping`,
//!    `tropo_slant`, and `ionex_slant_delay`
//!
//! Never reads any reference output during a chained run. Optional `--isolated-step`
//! runs a single step on supplied hex inputs for mismatch attribution.

use reference_composed_harness::{f64_to_hex, hex_to_f64, parse_tle_catalog};
use serde_json::{json, Value};
use sidereon_core::astro::frames::transforms::geodetic_from_ecef_proj;
use sidereon_core::astro::passes::{
    find_passes_for_satellite, look_angle_arc, GroundStation, PassFinderOptions, UtcInstant,
};
use sidereon_core::astro::sgp4::Satellite;
use sidereon_core::astro::time::{Instant, RtklibEpoch, TimeScale};
use sidereon_core::atmosphere::{
    ionex_slant_delay, tropo_mapping, tropo_slant, tropo_zenith, Ionex, MappingModel, Met,
    TropoModel,
};
use sidereon_core::constants::{DEG_TO_RAD, RAD_TO_DEG};
use sidereon_core::ephemeris::BroadcastEphemeris;
use sidereon_core::positioning::{
    solve, solve_rtklib, spp_inputs_from_rinex_obs, Corrections, RinexSppOptions, RtklibSppOptions,
};
use sidereon_core::rinex::observations::{ObservationFile, SignalPolicy};
use sidereon_core::terrain::DtedTerrain;
use sidereon_core::{itrf_to_geodetic, GnssSystem, ItrfPositionM, Wgs84Geodetic};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant as Clock;

const UNIX_J2000_S: i128 = 946_728_000;

fn utc_instant_to_j2000_instant(t: UtcInstant) -> Instant {
    let j2000_us = i128::from(t.unix_microseconds()) - UNIX_J2000_S * 1_000_000;
    Instant::from_nanos(TimeScale::Utc, j2000_us * 1_000)
}

fn civil_to_utc_instant(fields: &[Value]) -> Result<UtcInstant, String> {
    if fields.len() != 6 {
        return Err(format!("expected 6 UTC fields, got {}", fields.len()));
    }
    UtcInstant::from_utc(
        fields[0].as_i64().ok_or("year")? as i32,
        fields[1].as_i64().ok_or("month")? as i32,
        fields[2].as_i64().ok_or("day")? as i32,
        fields[3].as_i64().ok_or("hour")? as i32,
        fields[4].as_i64().ok_or("minute")? as i32,
        fields[5].as_i64().ok_or("second")? as i32,
        0,
    )
    .ok_or_else(|| "invalid UTC date".to_owned())
}

fn julian_day_number(year: i32, month: i32, day: i32) -> i64 {
    let a = i64::from(14 - month) / 12;
    let y = i64::from(year) + 4800 - a;
    let m = i64::from(month) + 12 * a - 3;
    i64::from(day) + (153 * m + 2) / 5 + 365 * y + y / 4 - y / 100 + y / 400 - 32045
}

fn utc_civil_sec_to_instant(civil: &[i32; 5], sec: f64) -> Result<Instant, String> {
    let jdn = julian_day_number(civil[0], civil[1], civil[2]);
    let whole_s = sec.floor() as i64;
    let frac_ns = ((sec - whole_s as f64) * 1.0e9 + 0.5).floor() as i128;
    let j2000_s = i128::from(jdn - 2_451_545) * 86_400 - 43_200
        + i128::from(civil[3]) * 3_600
        + i128::from(civil[4]) * 60
        + i128::from(whole_s);
    Ok(Instant::from_nanos(
        TimeScale::Utc,
        j2000_s * 1_000_000_000 + frac_ns,
    ))
}

fn signal_policy_for_mode(mode: &str) -> Result<SignalPolicy, String> {
    let mut codes = BTreeMap::new();
    match mode {
        "gps" => {
            codes.insert(GnssSystem::Gps, vec!["C1C".to_owned()]);
        }
        "multi" => {
            codes.insert(GnssSystem::Gps, vec!["C1C".to_owned()]);
            codes.insert(GnssSystem::Galileo, vec!["C1C".to_owned()]);
            codes.insert(GnssSystem::BeiDou, vec!["C2I".to_owned()]);
        }
        other => return Err(format!("unknown spp_mode {other:?}")),
    }
    Ok(SignalPolicy { codes })
}

struct Args {
    config: PathBuf,
    obs: PathBuf,
    nav: PathBuf,
    dted_dir: PathBuf,
    tle: PathBuf,
    ionex: PathBuf,
    out: PathBuf,
    defaults_out: Option<PathBuf>,
    isolated_step: Option<String>,
    ref_input: Option<PathBuf>,
    ref_station: Option<PathBuf>,
    repeat: usize,
    timings_out: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut iter = std::env::args().skip(1);
    let mut config = None;
    let mut obs = None;
    let mut nav = None;
    let mut dted_dir = None;
    let mut tle = None;
    let mut ionex = None;
    let mut out = None;
    let mut defaults_out = None;
    let mut isolated_step = None;
    let mut ref_input = None;
    let mut ref_station = None;
    let mut repeat = 0usize;
    let mut timings_out = None;

    while let Some(flag) = iter.next() {
        let next = |name: &str, it: &mut dyn Iterator<Item = String>| {
            it.next().ok_or_else(|| format!("missing value for {name}"))
        };
        match flag.as_str() {
            "--config" => config = Some(PathBuf::from(next("--config", &mut iter)?)),
            "--obs" => obs = Some(PathBuf::from(next("--obs", &mut iter)?)),
            "--nav" => nav = Some(PathBuf::from(next("--nav", &mut iter)?)),
            "--dted-dir" => dted_dir = Some(PathBuf::from(next("--dted-dir", &mut iter)?)),
            "--tle" => tle = Some(PathBuf::from(next("--tle", &mut iter)?)),
            "--ionex" => ionex = Some(PathBuf::from(next("--ionex", &mut iter)?)),
            "--out" => out = Some(PathBuf::from(next("--out", &mut iter)?)),
            "--defaults-out" => {
                defaults_out = Some(PathBuf::from(next("--defaults-out", &mut iter)?))
            }
            "--isolated-step" => isolated_step = Some(next("--isolated-step", &mut iter)?),
            "--ref-input" => ref_input = Some(PathBuf::from(next("--ref-input", &mut iter)?)),
            "--ref-station" => ref_station = Some(PathBuf::from(next("--ref-station", &mut iter)?)),
            "--repeat" => {
                repeat = next("--repeat", &mut iter)?
                    .parse()
                    .map_err(|e| format!("bad --repeat: {e}"))?
            }
            "--timings" => timings_out = Some(PathBuf::from(next("--timings", &mut iter)?)),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        config: config.ok_or("--config required")?,
        obs: obs.unwrap_or_default(),
        nav: nav.unwrap_or_default(),
        dted_dir: dted_dir.unwrap_or_default(),
        tle: tle.unwrap_or_default(),
        ionex: ionex.unwrap_or_default(),
        out: out.ok_or("--out required")?,
        defaults_out,
        isolated_step,
        ref_input,
        ref_station,
        repeat,
        timings_out,
    })
}

enum Step1Row {
    Solved {
        epoch_index: usize,
        position_m: [f64; 3],
        gps_clock_s: f64,
        inter_system_clock_s: [f64; 5],
        iterations: usize,
        chi_square: f64,
        used_count: usize,
    },
    Failed {
        epoch_index: usize,
        error: String,
    },
}

enum DefaultStep1Row {
    Solved {
        epoch_index: usize,
        position_m: [f64; 3],
        gps_clock_s: f64,
        iterations: usize,
        used_count: usize,
    },
    Failed {
        epoch_index: usize,
    },
}

struct Step2Row {
    epoch_index: usize,
    lon_deg: f64,
    lat_deg: f64,
    alt_m: f64,
}

struct Step3Row {
    epoch_index: usize,
    terrain_height_m: f64,
}

struct Step4PassRow {
    norad: String,
    name: String,
    pass_index: usize,
    aos_unix_us: i64,
    culmination_unix_us: i64,
    los_unix_us: i64,
    max_elevation_deg: f64,
}

struct Step4EventRow {
    norad: String,
    pass_index: usize,
    kind: &'static str,
    unix_us: i64,
    elevation_deg: f64,
    azimuth_deg: f64,
    range_km: f64,
}

struct Step5EventRow {
    norad: String,
    pass_index: usize,
    kind: String,
    unix_us: i64,
    tropo_zhd_m: f64,
    tropo_ztd_m: f64,
    tropo_map_dry: f64,
    tropo_map_wet: f64,
    tropo_slant_dry_m: f64,
    tropo_slant_total_m: f64,
    iono_l1_m: f64,
}

struct Chain1Computed {
    station_idx: usize,
    station_geo: [f64; 3],
    step1: Vec<Step1Row>,
    step2: Vec<Step2Row>,
    step3: Vec<Step3Row>,
    step4_passes: Vec<Step4PassRow>,
    step4_events: Vec<Step4EventRow>,
    step5_events: Vec<Step5EventRow>,
}

struct DefaultsComputed {
    step1: Vec<DefaultStep1Row>,
    step2: Vec<Step2Row>,
}

struct Chain1Config {
    spp_mode: String,
    elmin_deg: f64,
    mask_deg: f64,
    humi: f64,
    carrier_hz: f64,
    station_idx: usize,
    pass_start: UtcInstant,
    pass_end: UtcInstant,
    satellites: Vec<String>,
}

fn parse_chain1_config(config: &Value) -> Result<Chain1Config, String> {
    let c1 = &config["chain1"];
    let satellites = c1["satellites"]
        .as_array()
        .ok_or("satellites")?
        .iter()
        .map(|v| v.as_str().ok_or("norad").map(str::to_owned))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Chain1Config {
        spp_mode: c1["spp_mode"].as_str().ok_or("spp_mode")?.to_owned(),
        elmin_deg: hex_to_f64(
            c1["spp_elevation_mask_deg_bits"]
                .as_str()
                .ok_or("spp_elmin")?,
        )?,
        mask_deg: hex_to_f64(c1["elevation_mask_deg_bits"].as_str().ok_or("mask")?)?,
        humi: hex_to_f64(c1["relative_humidity_bits"].as_str().ok_or("humi")?)?,
        carrier_hz: hex_to_f64(c1["carrier_hz_bits"].as_str().ok_or("carrier_hz")?)?,
        station_idx: c1["station_epoch_index"]
            .as_u64()
            .ok_or("station_epoch_index")? as usize,
        pass_start: civil_to_utc_instant(
            c1["pass_window_utc"]["start"]
                .as_array()
                .ok_or("pass_window_utc.start")?,
        )?,
        pass_end: civil_to_utc_instant(
            c1["pass_window_utc"]["end"]
                .as_array()
                .ok_or("pass_window_utc.end")?,
        )?,
        satellites,
    })
}

fn compute_step4(
    catalog: &BTreeMap<String, (String, String, String)>,
    cfg: &Chain1Config,
    ground: GroundStation,
) -> Result<(Vec<Step4PassRow>, Vec<Step4EventRow>), String> {
    let mut pass_opts = PassFinderOptions::default();
    pass_opts.elevation_mask_deg = cfg.mask_deg;

    let mut passes_out = Vec::new();
    let mut events_out = Vec::new();
    for norad in &cfg.satellites {
        let (name, l1, l2) = catalog
            .get(norad)
            .ok_or_else(|| format!("satellite {norad} not in TLE file"))?;
        let sat = Satellite::from_tle(l1, l2)
            .map_err(|e| format!("Satellite::from_tle({norad}): {e}"))?;
        let found =
            find_passes_for_satellite(&sat, ground, cfg.pass_start, cfg.pass_end, pass_opts)
                .map_err(|e| format!("find_passes({norad}): {e}"))?;
        for (pass_idx, pass) in found.iter().enumerate() {
            passes_out.push(Step4PassRow {
                norad: norad.clone(),
                name: name.clone(),
                pass_index: pass_idx,
                aos_unix_us: pass.aos.unix_microseconds(),
                culmination_unix_us: pass.culmination.unix_microseconds(),
                los_unix_us: pass.los.unix_microseconds(),
                max_elevation_deg: pass.max_elevation_deg,
            });
            let instants = [pass.aos, pass.culmination, pass.los];
            let looks = look_angle_arc(&sat, ground, &instants)
                .map_err(|e| format!("look_angle_arc({norad}): {e}"))?;
            for ((kind, inst), look) in ["rise", "culmination", "set"]
                .into_iter()
                .zip(instants)
                .zip(looks)
            {
                events_out.push(Step4EventRow {
                    norad: norad.clone(),
                    pass_index: pass_idx,
                    kind,
                    unix_us: inst.unix_microseconds(),
                    elevation_deg: look.elevation_deg,
                    azimuth_deg: look.azimuth_deg,
                    range_km: look.range_km,
                });
            }
        }
    }
    Ok((passes_out, events_out))
}

#[allow(clippy::too_many_arguments)]
fn eval_step5_event(
    ionex: &Ionex,
    receiver: Wgs84Geodetic,
    humi: f64,
    carrier_hz: f64,
    az_deg: f64,
    el_deg: f64,
    epoch: Instant,
    norad: &str,
    pass_index: usize,
    kind: &str,
    unix_us: i64,
) -> Result<Step5EventRow, String> {
    let az_rad = az_deg * DEG_TO_RAD;
    let el_rad = el_deg * DEG_TO_RAD;
    let met_dry =
        Met::standard(receiver.height_m, 0.0).map_err(|e| format!("Met::standard(0): {e}"))?;
    let met_wet =
        Met::standard(receiver.height_m, humi).map_err(|e| format!("Met::standard: {e}"))?;
    let z_dry = tropo_zenith(TropoModel::Saastamoinen, receiver, met_dry)
        .map_err(|e| format!("tropo_zenith(0): {e}"))?;
    let z_wet = tropo_zenith(TropoModel::Saastamoinen, receiver, met_wet)
        .map_err(|e| format!("tropo_zenith: {e}"))?;
    let map = tropo_mapping(MappingModel::Niell, el_rad, receiver, epoch)
        .map_err(|e| format!("tropo_mapping: {e}"))?;
    let slant_dry = tropo_slant(el_rad, receiver, met_dry, epoch)
        .map_err(|e| format!("tropo_slant(0): {e}"))?;
    let slant_total =
        tropo_slant(el_rad, receiver, met_wet, epoch).map_err(|e| format!("tropo_slant: {e}"))?;
    let iono = ionex_slant_delay(ionex, receiver, el_rad, az_rad, epoch, carrier_hz)
        .map_err(|e| format!("ionex_slant_delay: {e}"))?;

    Ok(Step5EventRow {
        norad: norad.to_owned(),
        pass_index,
        kind: kind.to_owned(),
        unix_us,
        tropo_zhd_m: z_dry.dry_m,
        tropo_ztd_m: z_wet.dry_m + z_wet.wet_m,
        tropo_map_dry: map.dry,
        tropo_map_wet: map.wet,
        tropo_slant_dry_m: slant_dry,
        tropo_slant_total_m: slant_total,
        iono_l1_m: iono,
    })
}

fn serialize_step4_passes(passes: &[Step4PassRow]) -> Vec<Value> {
    passes
        .iter()
        .map(|p| {
            json!({
                "norad": p.norad,
                "name": p.name,
                "pass_index": p.pass_index,
                "aos_unix_us": p.aos_unix_us,
                "culmination_unix_us": p.culmination_unix_us,
                "los_unix_us": p.los_unix_us,
                "max_elevation_deg_bits": f64_to_hex(p.max_elevation_deg),
            })
        })
        .collect()
}

fn serialize_step4_events(events: &[Step4EventRow]) -> Vec<Value> {
    events
        .iter()
        .map(|ev| {
            json!({
                "norad": ev.norad,
                "pass_index": ev.pass_index,
                "kind": ev.kind,
                "unix_us": ev.unix_us,
                "elevation_deg_bits": f64_to_hex(ev.elevation_deg),
                "azimuth_deg_bits": f64_to_hex(ev.azimuth_deg),
                "range_km_bits": f64_to_hex(ev.range_km),
            })
        })
        .collect()
}

fn serialize_step5_events(events: &[Step5EventRow]) -> Vec<Value> {
    events
        .iter()
        .map(|ev| {
            json!({
                "norad": ev.norad,
                "pass_index": ev.pass_index,
                "kind": ev.kind,
                "unix_us": ev.unix_us,
                "tropo_zhd_m_bits": f64_to_hex(ev.tropo_zhd_m),
                "tropo_ztd_m_bits": f64_to_hex(ev.tropo_ztd_m),
                "tropo_map_dry_bits": f64_to_hex(ev.tropo_map_dry),
                "tropo_map_wet_bits": f64_to_hex(ev.tropo_map_wet),
                "tropo_slant_dry_m_bits": f64_to_hex(ev.tropo_slant_dry_m),
                "tropo_slant_total_m_bits": f64_to_hex(ev.tropo_slant_total_m),
                "iono_l1_m_bits": f64_to_hex(ev.iono_l1_m),
            })
        })
        .collect()
}

fn serialize_chain1(computed: &Chain1Computed) -> Value {
    let step1_epochs: Vec<Value> = computed
        .step1
        .iter()
        .map(|row| match row {
            Step1Row::Solved {
                epoch_index,
                position_m,
                gps_clock_s,
                inter_system_clock_s,
                iterations,
                chi_square,
                used_count,
            } => json!({
                "epoch_index": epoch_index,
                "status": 1,
                "position_m_bits": position_m.map(f64_to_hex),
                "gps_clock_s_bits": f64_to_hex(*gps_clock_s),
                "inter_system_clock_s_bits": inter_system_clock_s.map(f64_to_hex),
                "iterations": iterations,
                "chi_square_bits": f64_to_hex(*chi_square),
                "used_count": used_count,
            }),
            Step1Row::Failed { epoch_index, error } => json!({
                "epoch_index": epoch_index,
                "status": 0,
                "error": error,
            }),
        })
        .collect();
    let step2_epochs: Vec<Value> = computed
        .step2
        .iter()
        .map(|row| {
            json!({
                "epoch_index": row.epoch_index,
                "lon_deg_bits": f64_to_hex(row.lon_deg),
                "lat_deg_bits": f64_to_hex(row.lat_deg),
                "alt_m_bits": f64_to_hex(row.alt_m),
            })
        })
        .collect();
    let step3_epochs: Vec<Value> = computed
        .step3
        .iter()
        .map(|row| {
            json!({
                "epoch_index": row.epoch_index,
                "terrain_height_m_bits": f64_to_hex(row.terrain_height_m),
            })
        })
        .collect();
    let step4_passes = serialize_step4_passes(&computed.step4_passes);
    let step4_events = serialize_step4_events(&computed.step4_events);
    let step5_events = serialize_step5_events(&computed.step5_events);
    let [lon_deg, lat_deg, alt_m] = computed.station_geo;

    json!({
        "chain": "station_and_passes",
        "implementation": "sidereon_rust",
        "step1_spp": {
            "total_epochs": step1_epochs.len(),
            "solved_epochs": step2_epochs.len(),
            "epochs": step1_epochs,
        },
        "step2_geodetic": {
            "count": step2_epochs.len(),
            "epochs": step2_epochs,
        },
        "step3_terrain": {
            "count": step3_epochs.len(),
            "epochs": step3_epochs,
        },
        "step4_passes": {
            "station": {
                "epoch_index": computed.station_idx,
                "lon_deg_bits": f64_to_hex(lon_deg),
                "lat_deg_bits": f64_to_hex(lat_deg),
                "alt_m_bits": f64_to_hex(alt_m),
            },
            "pass_count": step4_passes.len(),
            "event_count": step4_events.len(),
            "passes": step4_passes,
            "events": step4_events,
        },
        "step5_media": {
            "count": step5_events.len(),
            "events": step5_events,
        },
    })
}

fn serialize_defaults(defaults: &DefaultsComputed) -> Value {
    let default_step1: Vec<Value> = defaults
        .step1
        .iter()
        .map(|row| match row {
            DefaultStep1Row::Solved {
                epoch_index,
                position_m,
                gps_clock_s,
                iterations,
                used_count,
            } => json!({
                "epoch_index": epoch_index,
                "status": 1,
                "position_m_bits": position_m.map(f64_to_hex),
                "gps_clock_s_bits": f64_to_hex(*gps_clock_s),
                "iterations": iterations,
                "used_count": used_count,
            }),
            DefaultStep1Row::Failed { epoch_index } => json!({
                "epoch_index": epoch_index,
                "status": 0,
            }),
        })
        .collect();
    let default_step2: Vec<Value> = defaults
        .step2
        .iter()
        .map(|row| {
            json!({
                "epoch_index": row.epoch_index,
                "lon_deg_bits": f64_to_hex(row.lon_deg),
                "lat_deg_bits": f64_to_hex(row.lat_deg),
                "alt_m_bits": f64_to_hex(row.alt_m),
            })
        })
        .collect();
    json!({
        "chain": "station_and_passes_defaults",
        "step1_default_solve": {
            "note": "sidereon_core::positioning::solve (default SPP) vs solve_rtklib",
            "epochs": default_step1,
        },
        "step2_default_geodetic": {
            "note": "sidereon_core::itrf_to_geodetic (Skyfield 3-iteration) vs geodetic_from_ecef_proj",
            "epochs": default_step2,
        },
    })
}

fn run_isolated(args: &Args, config: &Value) -> Result<(), String> {
    let step = args.isolated_step.as_deref().unwrap();
    let ref_path = args
        .ref_input
        .as_ref()
        .ok_or("--ref-input required for --isolated-step")?;
    let ref_doc: Value = serde_json::from_str(
        &std::fs::read_to_string(ref_path)
            .map_err(|e| format!("read {}: {e}", ref_path.display()))?,
    )
    .map_err(|e| format!("parse ref input: {e}"))?;
    let cfg = parse_chain1_config(config)?;

    let payload = match step {
        "2" => {
            let mut rows = Vec::new();
            for ep in ref_doc["epochs"].as_array().ok_or("epochs")? {
                if ep["status"].as_i64() != Some(1) {
                    continue;
                }
                let pos = ep["position_m_bits"].as_array().ok_or("position_m_bits")?;
                let x = hex_to_f64(pos[0].as_str().ok_or("x")?)?;
                let y = hex_to_f64(pos[1].as_str().ok_or("y")?)?;
                let z = hex_to_f64(pos[2].as_str().ok_or("z")?)?;
                let [lon, lat, alt] =
                    geodetic_from_ecef_proj(x, y, z).map_err(|e| format!("geodetic_proj: {e}"))?;
                rows.push(json!({
                    "epoch_index": ep["epoch_index"],
                    "lon_deg_bits": f64_to_hex(lon),
                    "lat_deg_bits": f64_to_hex(lat),
                    "alt_m_bits": f64_to_hex(alt),
                }));
            }
            json!({ "isolated_step": "2", "count": rows.len(), "epochs": rows })
        }
        "3" => {
            let mut terrain = DtedTerrain::new(&args.dted_dir);
            let mut rows = Vec::new();
            for ep in ref_doc["epochs"].as_array().ok_or("epochs")? {
                let lon = hex_to_f64(ep["lon_deg_bits"].as_str().ok_or("lon")?)?;
                let lat = hex_to_f64(ep["lat_deg_bits"].as_str().ok_or("lat")?)?;
                let h = terrain
                    .height_m(lon, lat)
                    .map_err(|e| format!("dted height: {e}"))?;
                rows.push(json!({
                    "epoch_index": ep["epoch_index"],
                    "terrain_height_m_bits": f64_to_hex(h),
                }));
            }
            json!({ "isolated_step": "3", "count": rows.len(), "epochs": rows })
        }
        "4" => {
            let station_row = ref_doc["epochs"]
                .as_array()
                .ok_or("epochs")?
                .iter()
                .find(|r| r["epoch_index"].as_u64() == Some(cfg.station_idx as u64))
                .ok_or("station epoch not found")?;
            let ground = GroundStation {
                latitude_deg: hex_to_f64(station_row["lat_deg_bits"].as_str().ok_or("lat")?)?,
                longitude_deg: hex_to_f64(station_row["lon_deg_bits"].as_str().ok_or("lon")?)?,
                altitude_m: hex_to_f64(station_row["alt_m_bits"].as_str().ok_or("alt")?)?,
            };
            let catalog = parse_tle_catalog(&args.tle)?;
            let (passes, events) = compute_step4(&catalog, &cfg, ground)?;
            json!({
                "isolated_step": "4",
                "pass_count": passes.len(),
                "event_count": events.len(),
                "passes": serialize_step4_passes(&passes),
                "events": serialize_step4_events(&events),
            })
        }
        "5" | "5_exact_utc" => {
            let station_path = args
                .ref_station
                .as_ref()
                .ok_or("--ref-station required for --isolated-step 5")?;
            let step2_doc: Value = serde_json::from_str(
                &std::fs::read_to_string(station_path)
                    .map_err(|e| format!("read {}: {e}", station_path.display()))?,
            )
            .map_err(|e| format!("parse ref station: {e}"))?;
            let station_row = step2_doc["epochs"]
                .as_array()
                .ok_or("epochs")?
                .iter()
                .find(|r| r["epoch_index"].as_u64() == Some(cfg.station_idx as u64))
                .ok_or("station epoch not found")?;
            let lon_deg = hex_to_f64(station_row["lon_deg_bits"].as_str().ok_or("lon")?)?;
            let lat_deg = hex_to_f64(station_row["lat_deg_bits"].as_str().ok_or("lat")?)?;
            let alt_m = hex_to_f64(station_row["alt_m_bits"].as_str().ok_or("alt")?)?;
            let receiver = Wgs84Geodetic::new(lat_deg * DEG_TO_RAD, lon_deg * DEG_TO_RAD, alt_m)
                .map_err(|e| format!("Wgs84Geodetic: {e}"))?;
            let ionex_raw = std::fs::read_to_string(&args.ionex)
                .map_err(|e| format!("read {}: {e}", args.ionex.display()))?;
            let ionex =
                Ionex::parse_str(&ionex_raw).map_err(|e| format!("Ionex::parse_str: {e}"))?;
            let exact_utc = step == "5_exact_utc";

            let mut rows = Vec::new();
            for ev in ref_doc["events"].as_array().ok_or("events")? {
                let az_deg = hex_to_f64(ev["azimuth_deg_bits"].as_str().ok_or("az")?)?;
                let el_deg = hex_to_f64(ev["elevation_deg_bits"].as_str().ok_or("el")?)?;
                let epoch = if exact_utc {
                    let c = ev["utc_civil"].as_array().ok_or("utc_civil")?;
                    let civil = [
                        c[0].as_i64().ok_or("y")? as i32,
                        c[1].as_i64().ok_or("mo")? as i32,
                        c[2].as_i64().ok_or("d")? as i32,
                        c[3].as_i64().ok_or("h")? as i32,
                        c[4].as_i64().ok_or("mn")? as i32,
                    ];
                    let sec = hex_to_f64(ev["utc_sec_bits"].as_str().ok_or("utc_sec")?)?;
                    utc_civil_sec_to_instant(&civil, sec)?
                } else {
                    let us = ev["unix_us"].as_i64().ok_or("unix_us")?;
                    utc_instant_to_j2000_instant(UtcInstant::from_unix_microseconds(us))
                };
                let row = eval_step5_event(
                    &ionex,
                    receiver,
                    cfg.humi,
                    cfg.carrier_hz,
                    az_deg,
                    el_deg,
                    epoch,
                    ev["norad"].as_str().ok_or("norad")?,
                    ev["pass_index"].as_u64().ok_or("pass_index")? as usize,
                    ev["kind"].as_str().ok_or("kind")?,
                    ev["unix_us"].as_i64().ok_or("unix_us")?,
                )?;
                rows.push(row);
            }
            json!({
                "isolated_step": step,
                "count": rows.len(),
                "events": serialize_step5_events(&rows),
            })
        }
        other => return Err(format!("unknown --isolated-step {other:?}")),
    };

    std::fs::write(
        &args.out,
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("write {}: {e}", args.out.display()))
}

struct Chain1Inputs {
    obs: ObservationFile,
    nav: BroadcastEphemeris,
    ionex: Ionex,
    terrain: DtedTerrain,
    tle_catalog: BTreeMap<String, (String, String, String)>,
}

fn load_inputs(args: &Args) -> Result<Chain1Inputs, String> {
    let obs_raw = std::fs::read_to_string(&args.obs)
        .map_err(|e| format!("read {}: {e}", args.obs.display()))?;
    let obs =
        ObservationFile::parse(&obs_raw).map_err(|e| format!("ObservationFile::parse: {e}"))?;
    let nav_raw = std::fs::read_to_string(&args.nav)
        .map_err(|e| format!("read {}: {e}", args.nav.display()))?;
    let nav = BroadcastEphemeris::from_nav(&nav_raw)
        .map_err(|e| format!("BroadcastEphemeris::from_nav: {e}"))?;
    let ionex_raw = std::fs::read_to_string(&args.ionex)
        .map_err(|e| format!("read {}: {e}", args.ionex.display()))?;
    let ionex = Ionex::parse_str(&ionex_raw).map_err(|e| format!("Ionex::parse_str: {e}"))?;
    let terrain = DtedTerrain::new(&args.dted_dir);
    let tle_catalog = parse_tle_catalog(&args.tle)?;
    Ok(Chain1Inputs {
        obs,
        nav,
        ionex,
        terrain,
        tle_catalog,
    })
}

fn compute_chain1(
    cfg: &Chain1Config,
    loaded: &mut Chain1Inputs,
    want_defaults: bool,
) -> Result<(Chain1Computed, Option<DefaultsComputed>), String> {
    let policy = signal_policy_for_mode(&cfg.spp_mode)?;
    let rinex_opts = RinexSppOptions::new(policy).with_corrections(Corrections::IONO_TROPO);
    let assembled = spp_inputs_from_rinex_obs(&loaded.obs, &loaded.nav, &rinex_opts)
        .map_err(|e| format!("spp_inputs_from_rinex_obs: {e}"))?;

    let mut rtk_opts = RtklibSppOptions::default();
    rtk_opts.elevation_mask_rad = cfg.elmin_deg * DEG_TO_RAD;

    let mut step1 = Vec::with_capacity(assembled.len());
    let mut step2 = Vec::with_capacity(assembled.len());
    let mut step3 = Vec::with_capacity(assembled.len());
    let mut default_step1 = Vec::new();
    let mut default_step2 = Vec::new();
    let mut station_geodetic: Option<[f64; 3]> = None;

    for (out_idx, epoch_in) in assembled.iter().enumerate() {
        let ep = epoch_in.epoch;
        let rtk_epoch = RtklibEpoch::from_civil(
            ep.year,
            i32::from(ep.month),
            i32::from(ep.day),
            i32::from(ep.hour),
            i32::from(ep.minute),
            ep.second,
        )
        .ok_or_else(|| format!("RtklibEpoch::from_civil failed at epoch {out_idx}"))?;

        match solve_rtklib(&loaded.nav, &epoch_in.inputs, rtk_epoch, rtk_opts) {
            Ok(sol) => {
                step1.push(Step1Row::Solved {
                    epoch_index: out_idx,
                    position_m: sol.position_m,
                    gps_clock_s: sol.gps_clock_s,
                    inter_system_clock_s: sol.inter_system_clock_s,
                    iterations: sol.iterations,
                    chi_square: sol.chi_square,
                    used_count: sol.used_satellites.len(),
                });

                // Step 2: PROJ-matched ECEF -> geodetic
                let [lon_deg, lat_deg, alt_m] = geodetic_from_ecef_proj(
                    sol.position_m[0],
                    sol.position_m[1],
                    sol.position_m[2],
                )
                .map_err(|e| format!("geodetic_from_ecef_proj: {e}"))?;
                step2.push(Step2Row {
                    epoch_index: out_idx,
                    lon_deg,
                    lat_deg,
                    alt_m,
                });
                if out_idx == cfg.station_idx {
                    station_geodetic = Some([lon_deg, lat_deg, alt_m]);
                }

                // Step 3: DTED bilinear terrain height
                let terrain_h = loaded
                    .terrain
                    .height_m(lon_deg, lat_deg)
                    .map_err(|e| format!("DtedTerrain::height_m at epoch {out_idx}: {e}"))?;
                step3.push(Step3Row {
                    epoch_index: out_idx,
                    terrain_height_m: terrain_h,
                });

                if want_defaults {
                    if let Ok(def_sol) = solve(&loaded.nav, &epoch_in.inputs, false) {
                        default_step1.push(DefaultStep1Row::Solved {
                            epoch_index: out_idx,
                            position_m: def_sol.position.as_array(),
                            gps_clock_s: def_sol.rx_clock_s,
                            iterations: def_sol.metadata.iterations,
                            used_count: def_sol.used_sats.len(),
                        });
                    } else {
                        default_step1.push(DefaultStep1Row::Failed {
                            epoch_index: out_idx,
                        });
                    }
                    let itrf =
                        ItrfPositionM::new(sol.position_m[0], sol.position_m[1], sol.position_m[2])
                            .map_err(|e| format!("ItrfPositionM: {e}"))?;
                    let def_geo =
                        itrf_to_geodetic(itrf).map_err(|e| format!("itrf_to_geodetic: {e}"))?;
                    default_step2.push(Step2Row {
                        epoch_index: out_idx,
                        lon_deg: def_geo.lon_rad * RAD_TO_DEG,
                        lat_deg: def_geo.lat_rad * RAD_TO_DEG,
                        alt_m: def_geo.height_m,
                    });
                }
            }
            Err(err) => {
                step1.push(Step1Row::Failed {
                    epoch_index: out_idx,
                    error: err.to_string(),
                });
            }
        }
    }

    let station_geo @ [lon_deg, lat_deg, alt_m] =
        station_geodetic.ok_or("station_epoch_index did not produce a solved position")?;

    // Step 4: satellite passes and look angles at rise/culmination/set
    let ground = GroundStation {
        latitude_deg: lat_deg,
        longitude_deg: lon_deg,
        altitude_m: alt_m,
    };
    let (step4_passes, step4_events) = compute_step4(&loaded.tle_catalog, cfg, ground)?;

    // Step 5: troposphere + IONEX delays along each pass event direction
    let receiver = Wgs84Geodetic::new(lat_deg * DEG_TO_RAD, lon_deg * DEG_TO_RAD, alt_m)
        .map_err(|e| format!("Wgs84Geodetic: {e}"))?;
    let mut step5_events = Vec::with_capacity(step4_events.len());
    for ev in &step4_events {
        let epoch = utc_instant_to_j2000_instant(UtcInstant::from_unix_microseconds(ev.unix_us));
        step5_events.push(eval_step5_event(
            &loaded.ionex,
            receiver,
            cfg.humi,
            cfg.carrier_hz,
            ev.azimuth_deg,
            ev.elevation_deg,
            epoch,
            &ev.norad,
            ev.pass_index,
            ev.kind,
            ev.unix_us,
        )?);
    }

    let computed = Chain1Computed {
        station_idx: cfg.station_idx,
        station_geo,
        step1,
        step2,
        step3,
        step4_passes,
        step4_events,
        step5_events,
    };
    let defaults = want_defaults.then_some(DefaultsComputed {
        step1: default_step1,
        step2: default_step2,
    });
    Ok((computed, defaults))
}

fn main() -> Result<(), String> {
    let args = parse_args()?;
    let config: Value = serde_json::from_str(
        &std::fs::read_to_string(&args.config)
            .map_err(|e| format!("read {}: {e}", args.config.display()))?,
    )
    .map_err(|e| format!("parse config: {e}"))?;

    if args.isolated_step.is_some() {
        return run_isolated(&args, &config);
    }

    let cfg = parse_chain1_config(&config)?;
    let load_start = Clock::now();
    let mut loaded = load_inputs(&args)?;
    let load_s = load_start.elapsed().as_secs_f64();

    let (computed, defaults_computed) =
        compute_chain1(&cfg, &mut loaded, args.defaults_out.is_some())?;
    let payload = serialize_chain1(&computed);
    std::fs::write(
        &args.out,
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("write {}: {e}", args.out.display()))?;

    if let (Some(def_path), Some(def_computed)) = (&args.defaults_out, defaults_computed) {
        let def_doc = serialize_defaults(&def_computed);
        std::fs::write(
            def_path,
            serde_json::to_string_pretty(&def_doc).map_err(|e| e.to_string())? + "\n",
        )
        .map_err(|e| format!("write {}: {e}", def_path.display()))?;
    }

    if args.repeat > 0 {
        let mut samples = Vec::with_capacity(args.repeat);
        // Warm up once before timing (DTED tile cache is already warm from the run above).
        let warm = compute_chain1(&cfg, &mut loaded, false)?;
        black_box(&warm);
        for _ in 0..args.repeat {
            let t0 = Clock::now();
            let res = compute_chain1(&cfg, &mut loaded, false)?;
            black_box(&res);
            samples.push(t0.elapsed().as_secs_f64());
        }
        if let Some(tpath) = &args.timings_out {
            let timing_doc = json!({
                "implementation": "sidereon-rust",
                "chain": "station_and_passes",
                "load_s": load_s,
                "samples_s": samples,
            });
            std::fs::write(
                tpath,
                serde_json::to_string_pretty(&timing_doc).map_err(|e| e.to_string())? + "\n",
            )
            .map_err(|e| format!("write {}: {e}", tpath.display()))?;
        }
    }

    Ok(())
}
