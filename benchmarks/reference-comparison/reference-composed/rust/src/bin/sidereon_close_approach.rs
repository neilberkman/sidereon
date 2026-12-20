//! Sidereon Rust Chain 2: Close approach (public API only).
//!
//! 1. TLEs -> TEME states via `Satellite::from_tle` + `Satellite::propagate_jd`
//! 2. Pairwise TCA search via `find_tca_candidates_between_tles` (`TcaFinderOptions::default()`)
//! 3. States at TCA -> collision probability via `collision_probability(..., PcMethod::Alfano2005)`
//!
//! Also evaluates `tca_collision_probability` when `--wrapper-out` is passed, to
//! report how the GCRS relative-state wrapper compares to the two-state Orekit path.

use reference_composed_harness::{f64_to_hex, hex_to_f64, parse_tle_catalog};
use serde_json::{json, Value};
use sidereon_core::astro::conjunction::{collision_probability, ConjunctionState, PcMethod};
use sidereon_core::astro::sgp4::{JulianDate, Satellite};
use sidereon_core::astro::tca::{
    find_tca_candidates_between_tles, tca_collision_probability, TcaFinderOptions, TcaPcOptions,
    TcaTle, TcaWindow,
};
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant as Clock;

const DAY_S: f64 = 86_400.0;

struct Args {
    config: PathBuf,
    tle: PathBuf,
    out: PathBuf,
    wrapper_out: Option<PathBuf>,
    isolated_step: Option<String>,
    ref_input: Option<PathBuf>,
    repeat: usize,
    timings_out: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut iter = std::env::args().skip(1);
    let mut config = None;
    let mut tle = None;
    let mut out = None;
    let mut wrapper_out = None;
    let mut isolated_step = None;
    let mut ref_input = None;
    let mut repeat = 0usize;
    let mut timings_out = None;

    while let Some(flag) = iter.next() {
        let next = |name: &str, it: &mut dyn Iterator<Item = String>| {
            it.next().ok_or_else(|| format!("missing value for {name}"))
        };
        match flag.as_str() {
            "--config" => config = Some(PathBuf::from(next("--config", &mut iter)?)),
            "--tle" => tle = Some(PathBuf::from(next("--tle", &mut iter)?)),
            "--out" => out = Some(PathBuf::from(next("--out", &mut iter)?)),
            "--wrapper-out" => wrapper_out = Some(PathBuf::from(next("--wrapper-out", &mut iter)?)),
            "--isolated-step" => isolated_step = Some(next("--isolated-step", &mut iter)?),
            "--ref-input" => ref_input = Some(PathBuf::from(next("--ref-input", &mut iter)?)),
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
        tle: tle.unwrap_or_default(),
        out: out.ok_or("--out required")?,
        wrapper_out,
        isolated_step,
        ref_input,
        repeat,
        timings_out,
    })
}

fn parse_cov(val: &Value) -> Result<[[f64; 3]; 3], String> {
    let rows = val.as_array().ok_or("covariance rows")?;
    if rows.len() != 3 {
        return Err("covariance must have 3 rows".to_owned());
    }
    let mut out = [[0.0_f64; 3]; 3];
    for (i, row) in rows.iter().enumerate() {
        let cols = row.as_array().ok_or("covariance cols")?;
        if cols.len() != 3 {
            return Err("covariance row must have 3 cols".to_owned());
        }
        for (j, cell) in cols.iter().enumerate() {
            out[i][j] = hex_to_f64(cell.as_str().ok_or("cov hex")?)?;
        }
    }
    Ok(out)
}

fn parse_vec3(val: &Value) -> Result<[f64; 3], String> {
    let arr = val.as_array().ok_or("vec3")?;
    Ok([
        hex_to_f64(arr[0].as_str().ok_or("v0")?)?,
        hex_to_f64(arr[1].as_str().ok_or("v1")?)?,
        hex_to_f64(arr[2].as_str().ok_or("v2")?)?,
    ])
}

struct Chain2Config {
    start_jd: JulianDate,
    end_jd: JulianDate,
    grid_count: usize,
    grid_step_s: f64,
    cov_a: [[f64; 3]; 3],
    cov_b: [[f64; 3]; 3],
    radius_km: f64,
}

fn parse_chain2_config(config: &Value) -> Result<Chain2Config, String> {
    let c2 = &config["chain2"];
    let start_arr = c2["window_utc_jd"]["start"]
        .as_array()
        .ok_or("window start")?;
    let end_arr = c2["window_utc_jd"]["end"].as_array().ok_or("window end")?;
    Ok(Chain2Config {
        start_jd: JulianDate(
            hex_to_f64(start_arr[0].as_str().ok_or("s0")?)?,
            hex_to_f64(start_arr[1].as_str().ok_or("s1")?)?,
        ),
        end_jd: JulianDate(
            hex_to_f64(end_arr[0].as_str().ok_or("e0")?)?,
            hex_to_f64(end_arr[1].as_str().ok_or("e1")?)?,
        ),
        grid_count: c2["state_grid_count"].as_u64().ok_or("state_grid_count")? as usize,
        grid_step_s: c2["state_grid_step_s"]
            .as_f64()
            .ok_or("state_grid_step_s")?,
        cov_a: parse_cov(&c2["covariance_a_km2_bits"])?,
        cov_b: parse_cov(&c2["covariance_b_km2_bits"])?,
        radius_km: hex_to_f64(c2["hard_body_radius_km_bits"].as_str().ok_or("radius")?)?,
    })
}

struct Step1StateRow {
    sat_index: usize,
    grid_index: usize,
    jd: JulianDate,
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
}

struct Step2TcaRow {
    pair: (usize, usize),
    event_index: usize,
    tca_time: JulianDate,
    tca_seconds: f64,
    miss_distance_km: f64,
    rel_pos_km: [f64; 3],
    rel_vel_km_s: [f64; 3],
    pos_a_km: [f64; 3],
    vel_a_km_s: [f64; 3],
    pos_b_km: [f64; 3],
    vel_b_km_s: [f64; 3],
}

struct Step3PcRow {
    pair: (usize, usize),
    event_index: usize,
    miss_km: f64,
    relative_speed_km_s: f64,
    sigma_x_km: f64,
    sigma_z_km: f64,
    pc: f64,
}

struct Chain2Computed {
    satellite_count: usize,
    grid_count: usize,
    pair_count: usize,
    step1_rows: Vec<Step1StateRow>,
    step2_rows: Vec<Step2TcaRow>,
    step3_rows: Vec<Step3PcRow>,
}

fn run_isolated_step3(args: &Args, config: &Value) -> Result<(), String> {
    let ref_path = args
        .ref_input
        .as_ref()
        .ok_or("--ref-input required for --isolated-step 3")?;
    let ref_doc: Value = serde_json::from_str(
        &std::fs::read_to_string(ref_path)
            .map_err(|e| format!("read {}: {e}", ref_path.display()))?,
    )
    .map_err(|e| format!("parse ref step2: {e}"))?;
    let cfg = parse_chain2_config(config)?;

    let mut rows = Vec::new();
    for enc in ref_doc["encounters"].as_array().ok_or("encounters")? {
        let state_a = ConjunctionState {
            position_km: parse_vec3(&enc["pos_a_km_bits"])?,
            velocity_km_s: parse_vec3(&enc["vel_a_km_s_bits"])?,
            covariance_km2: cfg.cov_a,
        };
        let state_b = ConjunctionState {
            position_km: parse_vec3(&enc["pos_b_km_bits"])?,
            velocity_km_s: parse_vec3(&enc["vel_b_km_s_bits"])?,
            covariance_km2: cfg.cov_b,
        };
        let pc = collision_probability(&state_a, &state_b, cfg.radius_km, PcMethod::Alfano2005)
            .map_err(|e| format!("collision_probability: {e}"))?;
        rows.push(json!({
            "pair": enc["pair"],
            "event_index": enc["event_index"],
            "miss_km_bits": f64_to_hex(pc.miss_km),
            "relative_speed_km_s_bits": f64_to_hex(pc.relative_speed_km_s),
            "sigma_x_km_bits": f64_to_hex(pc.sigma_x_km),
            "sigma_z_km_bits": f64_to_hex(pc.sigma_z_km),
            "pc_bits": f64_to_hex(pc.pc),
        }));
    }
    let payload = json!({
        "isolated_step": "3",
        "count": rows.len(),
        "encounters": rows,
    });
    std::fs::write(
        &args.out,
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("write {}: {e}", args.out.display()))
}

fn compute_chain2(
    cfg: &Chain2Config,
    tle_lines: &[(String, String, String)],
    want_wrapper: bool,
) -> Result<(Chain2Computed, Option<Vec<Step3PcRow>>), String> {
    let window = TcaWindow::new(cfg.start_jd, cfg.end_jd);

    // Step 2.1: SGP4 states on the regular grid
    let mut sats = Vec::with_capacity(tle_lines.len());
    let mut step1_rows = Vec::with_capacity(tle_lines.len() * cfg.grid_count);
    for (sat_idx, (norad, l1, l2)) in tle_lines.iter().enumerate() {
        let sat = Satellite::from_tle(l1, l2).map_err(|e| format!("from_tle({norad}): {e}"))?;
        for g_idx in 0..cfg.grid_count {
            let jd = JulianDate(
                cfg.start_jd.0,
                cfg.start_jd.1 + (g_idx as f64 * cfg.grid_step_s) / DAY_S,
            );
            let pred = sat
                .propagate_jd(jd)
                .map_err(|e| format!("propagate_jd({norad}, {g_idx}): {e}"))?;
            step1_rows.push(Step1StateRow {
                sat_index: sat_idx,
                grid_index: g_idx,
                jd,
                position_km: pred.position,
                velocity_km_s: pred.velocity,
            });
        }
        sats.push(sat);
    }

    // Step 2.2 & Step 2.3: pairwise TCA candidates -> states at TCA -> collision probability
    let mut step2_rows = Vec::new();
    let mut step3_rows = Vec::new();
    let mut wrapper_rows = Vec::new();
    let mut pair_count = 0usize;
    let tca_opts = TcaFinderOptions::default();
    let pc_opts =
        TcaPcOptions::with_covariances(cfg.radius_km, PcMethod::Alfano2005, cfg.cov_a, cfg.cov_b);

    for i in 0..tle_lines.len() {
        let (ref id_a, ref l1_a, ref l2_a) = tle_lines[i];
        let tle_a = TcaTle::new(l1_a, l2_a);
        for j in (i + 1)..tle_lines.len() {
            let (ref id_b, ref l1_b, ref l2_b) = tle_lines[j];
            let tle_b = TcaTle::new(l1_b, l2_b);
            pair_count += 1;

            let candidates = find_tca_candidates_between_tles(tle_a, tle_b, window, tca_opts)
                .map_err(|e| format!("find_tca({id_a}, {id_b}): {e}"))?;
            for (k, cand) in candidates.iter().enumerate() {
                let pred_a = sats[i]
                    .propagate_jd(cand.tca_time)
                    .map_err(|e| format!("propagate_jd({id_a} at TCA): {e}"))?;
                let pred_b = sats[j]
                    .propagate_jd(cand.tca_time)
                    .map_err(|e| format!("propagate_jd({id_b} at TCA): {e}"))?;

                step2_rows.push(Step2TcaRow {
                    pair: (i, j),
                    event_index: k,
                    tca_time: cand.tca_time,
                    tca_seconds: cand.tca_seconds_since_window_start,
                    miss_distance_km: cand.miss_distance_km,
                    rel_pos_km: cand.relative_position_km,
                    rel_vel_km_s: cand.relative_velocity_km_s,
                    pos_a_km: pred_a.position,
                    vel_a_km_s: pred_a.velocity,
                    pos_b_km: pred_b.position,
                    vel_b_km_s: pred_b.velocity,
                });

                let state_a = ConjunctionState {
                    position_km: pred_a.position,
                    velocity_km_s: pred_a.velocity,
                    covariance_km2: cfg.cov_a,
                };
                let state_b = ConjunctionState {
                    position_km: pred_b.position,
                    velocity_km_s: pred_b.velocity,
                    covariance_km2: cfg.cov_b,
                };
                let pc =
                    collision_probability(&state_a, &state_b, cfg.radius_km, PcMethod::Alfano2005)
                        .map_err(|e| format!("collision_probability({id_a}, {id_b}, {k}): {e}"))?;
                step3_rows.push(Step3PcRow {
                    pair: (i, j),
                    event_index: k,
                    miss_km: pc.miss_km,
                    relative_speed_km_s: pc.relative_speed_km_s,
                    sigma_x_km: pc.sigma_x_km,
                    sigma_z_km: pc.sigma_z_km,
                    pc: pc.pc,
                });

                if want_wrapper {
                    let wrapped = tca_collision_probability(*cand, pc_opts).map_err(|e| {
                        format!("tca_collision_probability({id_a}, {id_b}, {k}): {e}")
                    })?;
                    let wpc = wrapped.collision_probability;
                    wrapper_rows.push(Step3PcRow {
                        pair: (i, j),
                        event_index: k,
                        miss_km: wpc.miss_km,
                        relative_speed_km_s: wpc.relative_speed_km_s,
                        sigma_x_km: wpc.sigma_x_km,
                        sigma_z_km: wpc.sigma_z_km,
                        pc: wpc.pc,
                    });
                }
            }
        }
    }

    let computed = Chain2Computed {
        satellite_count: tle_lines.len(),
        grid_count: cfg.grid_count,
        pair_count,
        step1_rows,
        step2_rows,
        step3_rows,
    };
    Ok((computed, want_wrapper.then_some(wrapper_rows)))
}

fn serialize_pc_rows(rows: &[Step3PcRow], tle_lines: &[(String, String, String)]) -> Vec<Value> {
    rows.iter()
        .map(|row| {
            json!({
                "pair": [&tle_lines[row.pair.0].0, &tle_lines[row.pair.1].0],
                "event_index": row.event_index,
                "miss_km_bits": f64_to_hex(row.miss_km),
                "relative_speed_km_s_bits": f64_to_hex(row.relative_speed_km_s),
                "sigma_x_km_bits": f64_to_hex(row.sigma_x_km),
                "sigma_z_km_bits": f64_to_hex(row.sigma_z_km),
                "pc_bits": f64_to_hex(row.pc),
            })
        })
        .collect()
}

fn serialize_chain2(computed: &Chain2Computed, tle_lines: &[(String, String, String)]) -> Value {
    let step1_rows: Vec<Value> = computed
        .step1_rows
        .iter()
        .map(|row| {
            json!({
                "norad": &tle_lines[row.sat_index].0,
                "grid_index": row.grid_index,
                "jd_bits": [f64_to_hex(row.jd.0), f64_to_hex(row.jd.1)],
                "position_km_bits": row.position_km.map(f64_to_hex),
                "velocity_km_s_bits": row.velocity_km_s.map(f64_to_hex),
            })
        })
        .collect();
    let step2_rows: Vec<Value> = computed
        .step2_rows
        .iter()
        .map(|row| {
            json!({
                "pair": [&tle_lines[row.pair.0].0, &tle_lines[row.pair.1].0],
                "event_index": row.event_index,
                "jd_bits": [f64_to_hex(row.tca_time.0), f64_to_hex(row.tca_time.1)],
                "seconds_bits": f64_to_hex(row.tca_seconds),
                "miss_distance_km_bits": f64_to_hex(row.miss_distance_km),
                "rel_pos_km_bits": row.rel_pos_km.map(f64_to_hex),
                "rel_vel_km_s_bits": row.rel_vel_km_s.map(f64_to_hex),
                "pos_a_km_bits": row.pos_a_km.map(f64_to_hex),
                "vel_a_km_s_bits": row.vel_a_km_s.map(f64_to_hex),
                "pos_b_km_bits": row.pos_b_km.map(f64_to_hex),
                "vel_b_km_s_bits": row.vel_b_km_s.map(f64_to_hex),
            })
        })
        .collect();
    let step3_rows = serialize_pc_rows(&computed.step3_rows, tle_lines);

    json!({
        "chain": "close_approach",
        "implementation": "sidereon_rust",
        "step1_sgp4": {
            "satellite_count": computed.satellite_count,
            "grid_count": computed.grid_count,
            "state_count": step1_rows.len(),
            "states": step1_rows,
        },
        "step2_tca": {
            "pair_count": computed.pair_count,
            "encounter_count": step2_rows.len(),
            "encounters": step2_rows,
        },
        "step3_pc": {
            "count": step3_rows.len(),
            "encounters": step3_rows,
        },
    })
}

fn serialize_wrapper(rows: &[Step3PcRow], tle_lines: &[(String, String, String)]) -> Value {
    let serialized = serialize_pc_rows(rows, tle_lines);
    json!({
        "chain": "close_approach_tca_wrapper",
        "note": "sidereon_core::astro::tca::tca_collision_probability converts relative TEME state to GCRS with 0.5 s centered finite difference and places secondary at zero",
        "count": serialized.len(),
        "encounters": serialized,
    })
}

fn main() -> Result<(), String> {
    let args = parse_args()?;
    let config: Value = serde_json::from_str(
        &std::fs::read_to_string(&args.config)
            .map_err(|e| format!("read {}: {e}", args.config.display()))?,
    )
    .map_err(|e| format!("parse config: {e}"))?;

    if args.isolated_step.as_deref() == Some("3") {
        return run_isolated_step3(&args, &config);
    }

    let cfg = parse_chain2_config(&config)?;
    let load_start = Clock::now();
    let catalog = parse_tle_catalog(&args.tle)?;
    let mut tle_lines = Vec::new();
    for norad_v in config["chain2"]["satellites"]
        .as_array()
        .ok_or("satellites")?
    {
        let norad = norad_v.as_str().ok_or("norad")?;
        let (_, l1, l2) = catalog
            .get(norad)
            .ok_or_else(|| format!("satellite {norad} not in TLE catalog"))?;
        tle_lines.push((norad.to_owned(), l1.clone(), l2.clone()));
    }
    let load_s = load_start.elapsed().as_secs_f64();

    let (computed, wrapper_rows) = compute_chain2(&cfg, &tle_lines, args.wrapper_out.is_some())?;
    let payload = serialize_chain2(&computed, &tle_lines);
    std::fs::write(
        &args.out,
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("write {}: {e}", args.out.display()))?;

    if let (Some(wpath), Some(wrows)) = (&args.wrapper_out, wrapper_rows) {
        let wdoc = serialize_wrapper(&wrows, &tle_lines);
        std::fs::write(
            wpath,
            serde_json::to_string_pretty(&wdoc).map_err(|e| e.to_string())? + "\n",
        )
        .map_err(|e| format!("write {}: {e}", wpath.display()))?;
    }

    if args.repeat > 0 {
        let mut samples = Vec::with_capacity(args.repeat);
        let warm = compute_chain2(&cfg, &tle_lines, false)?;
        black_box(&warm);
        for _ in 0..args.repeat {
            let t0 = Clock::now();
            let res = compute_chain2(&cfg, &tle_lines, false)?;
            black_box(&res);
            samples.push(t0.elapsed().as_secs_f64());
        }
        if let Some(tpath) = &args.timings_out {
            let timing_doc = json!({
                "implementation": "sidereon-rust",
                "chain": "close_approach",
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
